"""Step 2: assign every illustration to a fixed data split.

Splits (by illustration_id, never by card):
  artist_test  every illustration by a held-out set of artists. Measures whether
               the model generalises to unseen artists' styles, or only learned
               "artist identity" (e.g. for `oil paint` vs `digital painting`).
  train / val / test
               the remaining illustrations, about 80/10/10, made with iterative
               stratification (Sechidis et al., 2011) so that every tag's
               frequency is about the same in all three.

The split does not depend on the training vocabulary. It stratifies on every
non-excluded tag with at least --strat-min-count illustrations, a superset of
any vocabulary we train on, so experiments with 100, 300 or 500 tags all use
the same split. Illustrations with no tags in a given vocabulary are dropped at
training time, not here.

If outputs/duplicate_groups.csv exists (from `python -m src.find_duplicates`),
each group of near-duplicate images is kept within a single split.

Writes:
  outputs/split.csv          illustration_id, artist, group, split
  outputs/split_summary.csv  per vocabulary tag: count and prevalence per split

Usage (from art_tagger/, venv active, after `python -m src.build_labels`):
  python -m src.make_split [--seed 5830] [--artist-frac 0.05]
"""

from __future__ import annotations

import argparse
import json
import re

import numpy as np
import pandas as pd
from iterstrat.ml_stratifiers import IterativeStratification

from src.build_labels import multi_hot
from src.paths import OUTPUTS

SPLITS = ["train", "val", "test"]


def split_artists(name: str | None) -> list[str]:
    """'Jim Cheung & Jay David Ramos' -> ['Jim Cheung', 'Jay David Ramos']."""
    if not name:
        return []
    return [a.strip() for a in re.split(r"\s+(?:&|and)\s+", name) if a.strip()]


def choose_heldout_artists(arts: pd.DataFrame, frac: float, max_works: int,
                           rng: np.random.RandomState) -> set[str]:
    """Random artists until their illustrations make up about `frac` of the data.

    Very prolific artists (> max_works illustrations) are never held out: one
    of them alone would be a large, single-style chunk of the held-out set and
    a big loss from training.
    """
    people = arts["artist"].map(split_artists)
    works = people.explode().value_counts()
    candidates = sorted(works[works <= max_works].index)
    rng.shuffle(candidates)

    target = frac * len(arts)
    chosen: set[str] = set()
    covered = np.zeros(len(arts), dtype=bool)
    for artist in candidates:
        if covered.sum() >= target:
            break
        chosen.add(artist)
        covered |= people.map(lambda ps: artist in ps).to_numpy()
    return chosen


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=5830)
    ap.add_argument("--val-frac", type=float, default=0.10)
    ap.add_argument("--test-frac", type=float, default=0.10)
    ap.add_argument("--artist-frac", type=float, default=0.05,
                    help="share of illustrations in the held-out-artist test set (0 to disable)")
    ap.add_argument("--artist-max-works", type=int, default=150,
                    help="artists with more illustrations than this are never held out")
    ap.add_argument("--strat-min-count", type=int, default=100,
                    help="stratify on non-excluded tags with at least this many illustrations")
    args = ap.parse_args()
    rng = np.random.RandomState(args.seed)

    arts = pd.read_parquet(OUTPUTS / "artworks.parquet", columns=["illustration_id", "artist", "tags"])
    stats = pd.read_csv(OUTPUTS / "tag_stats.csv").fillna("")
    vocab = json.load(open(OUTPUTS / "vocab.json", encoding="utf8"))

    # Near-duplicate images (from `python -m src.find_duplicates`, if it has
    # been run) form a group that must stay within one split. Every other
    # illustration is a group of its own.
    arts["group"] = arts["illustration_id"]
    dup_path = OUTPUTS / "duplicate_groups.csv"
    if dup_path.exists():
        dups = pd.read_csv(dup_path).set_index("illustration_id")["group"]
        arts["group"] = arts["illustration_id"].map(dups).fillna(arts["illustration_id"])
        print(f"Keeping {dups.nunique():,} near-duplicate groups ({len(dups):,} images) within one split each")
    else:
        print("No duplicate_groups.csv: every illustration is split on its own")

    # ---- 1. held-out artists (a group goes to artist_test if any member does)
    split = pd.Series("", index=arts.index, dtype=object)
    heldout: set[str] = set()
    if args.artist_frac > 0:
        heldout = choose_heldout_artists(arts, args.artist_frac, args.artist_max_works, rng)
        is_heldout = arts["artist"].map(lambda a: bool(heldout.intersection(split_artists(a))))
        held_groups = set(arts.loc[is_heldout, "group"])
        split[arts["group"].isin(held_groups)] = "artist_test"

    # ---- 2. iterative stratification of the remaining groups into train / val / test
    strat_tags = stats.loc[(stats.exclude_reason == "") & (stats.n_total >= args.strat_min_count), "tag_id"].tolist()
    rest = arts[split == ""]
    group_tags = rest.groupby("group")["tags"].agg(lambda ts: sorted(set().union(*ts)))
    order = group_tags.index[rng.permutation(len(group_tags))]  # the algorithm walks samples in order; shuffle first
    y = multi_hot(group_tags.loc[order], strat_tags).astype(bool)  # the algorithm indexes with boolean rows
    ratios = np.array([1 - args.val_frac - args.test_frac, args.val_frac, args.test_frac])
    print(f"Stratifying {len(rest):,} illustrations ({len(order):,} groups) on {len(strat_tags)} tags...")
    fold = IterativeStratification(labels=y, r=ratios, random_state=rng)
    group_split = pd.Series(np.array(SPLITS)[fold], index=order)
    split[rest.index] = rest["group"].map(group_split).values

    out = arts[["illustration_id", "artist", "group"]].assign(split=split.values)
    assert (out.split != "").all()
    assert out.groupby("group").split.nunique().max() == 1, "a duplicate group spans two splits"
    out.to_csv(OUTPUTS / "split.csv", index=False, encoding="utf-8")

    # ---- 3. checks and summary
    names = SPLITS + (["artist_test"] if heldout else [])
    print("\nSplit sizes:")
    for s in names:
        n = (out.split == s).sum()
        print(f"  {s:<12} {n:>7,}  ({n / len(out):.1%})")
    if heldout:
        seen = set(out.loc[out.split != "artist_test", "artist"].map(split_artists).explode().dropna())
        assert not heldout & seen, "a held-out artist appears in train/val/test"
        print(f"  {len(heldout)} held-out artists; none of them appear in train/val/test")

    vocab_ids = [t["tag_id"] for t in vocab["tags"]]
    yv = multi_hot(arts["tags"], vocab_ids)
    summary = pd.DataFrame({"tag_id": vocab_ids, "label": [t["label"] for t in vocab["tags"]]})
    for s in names:
        mask = (out.split == s).to_numpy()
        summary[f"n_{s}"] = yv[mask].sum(axis=0)
        summary[f"prev_{s}"] = yv[mask].mean(axis=0)
    summary.to_csv(OUTPUTS / "split_summary.csv", index=False, encoding="utf-8")

    print(f"\nVocabulary tags (min count {vocab['min_count']}): prevalence vs. train, "
          f"as relative difference |p_split - p_train| / p_train")
    for s in names[1:]:
        rel = (summary[f"prev_{s}"] - summary.prev_train).abs() / summary.prev_train
        print(f"  {s:<12} median {rel.median():.1%}   90th pct {rel.quantile(0.9):.1%}   "
              f"max {rel.max():.1%}   fewest positives: {summary[f'n_{s}'].min()}")
    no_label = {s: int((yv[(out.split == s).to_numpy()].sum(axis=1) == 0).sum()) for s in names}
    print(f"  illustrations with no vocabulary tag (dropped at training time): {no_label}")
    print(f"\nWrote {OUTPUTS / 'split.csv'} and split_summary.csv")


if __name__ == "__main__":
    main()
