"""Step 1: build the artwork label table and tag vocabulary.

Reads the two Scryfall bulk files in the shared <repo>/data/ folder and writes:
  outputs/artworks.parquet  one row per illustration: metadata, art_crop URL,
                            direct tags and ancestor-propagated tags (tag ids)
  outputs/tag_stats.csv     every tag with frequencies, hierarchy info and the
                            reason it was excluded from the vocabulary (if any)
  outputs/vocab.json        tags selected for training, most frequent first

Usage (from art_tagger/, venv active):
  python -m src.build_labels [--min-count 300]
"""

from __future__ import annotations

import argparse
import collections
import functools
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import MultiLabelBinarizer

from src.paths import OUTPUTS as OUT, find_raw
from src.tag_curation import (
    EXCLUDE_SUBTREES,
    EXCLUDE_TAGS,
    NEAR_DUPLICATE_JACCARD,
)

def read_jsonl(path: Path):
    with open(path, encoding="utf8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


# ---------------------------------------------------------------- artworks


def _priority(card: dict) -> tuple:
    """Lower is better when several cards share one illustration."""
    return (
        card.get("image_status") != "highres_scan",
        card.get("digital", False),
        card.get("released_at", "9999"),
    )


def load_artworks(path: Path) -> pd.DataFrame:
    """One row per illustration_id, taken from the best card that shows it."""
    best: dict[str, tuple] = {}
    for card in read_jsonl(path):
        if card["layout"] == "art_series":
            continue  # art cards that duplicate illustrations of real cards
        if card["name"] == "Double-Faced Substitute Card":
            continue  # faded copy of another card's art behind a checklist frame

        # Cards with a single image (normal, adventure, split, flip, ...)
        # carry image_uris at the top level; double-faced cards carry them
        # per face.
        if "image_uris" in card and card.get("illustration_id"):
            candidates = [(card["illustration_id"], card["image_uris"], card["name"], 0)]
        else:
            candidates = [
                (f["illustration_id"], f["image_uris"], f.get("name", card["name"]), i)
                for i, f in enumerate(card.get("card_faces") or [])
                if f.get("illustration_id") and "image_uris" in f
            ]

        for ill_id, uris, name, face in candidates:
            if "art_crop" not in uris:
                continue
            row = {
                "illustration_id": ill_id,
                "card_id": card["id"],
                "face": face,
                "name": name,
                "artist": card.get("artist"),
                "set": card["set"],
                "set_type": card["set_type"],
                "layout": card["layout"],
                "released_at": card.get("released_at"),
                "image_status": card.get("image_status"),
                "art_crop_url": uris["art_crop"],
            }
            prio = _priority(card)
            if ill_id not in best or prio < best[ill_id][0]:
                best[ill_id] = (prio, row)

    df = pd.DataFrame([row for _, row in best.values()])
    df = df[df["image_status"] != "placeholder"]
    return df.sort_values("illustration_id").reset_index(drop=True)


# -------------------------------------------------------------------- tags


def multi_hot(tag_lists, tag_ids: list[str]) -> np.ndarray:
    """Multi-hot uint8 matrix (n, len(tag_ids)); tags outside tag_ids are ignored."""
    mlb = MultiLabelBinarizer(classes=tag_ids)
    known = set(tag_ids)
    return mlb.fit_transform([[t for t in ts if t in known] for ts in tag_lists]).astype(np.uint8)



def load_tags(path: Path) -> dict[str, dict]:
    return {t["id"]: t for t in read_jsonl(path)}


def make_ancestor_fn(tags: dict[str, dict]):
    @functools.lru_cache(maxsize=None)
    def ancestors(tag_id: str) -> frozenset[str]:
        out: set[str] = set()
        for p in tags[tag_id]["parent_ids"]:
            if p in tags:
                out.add(p)
                out |= ancestors(p)
        return frozenset(out)

    return ancestors


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--min-count", type=int, default=300,
                    help="minimum number of tagged artworks for a tag to enter the vocabulary")
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)

    art_path, tag_path = find_raw("unique-artwork-*.jsonl"), find_raw("art-tags-*.jsonl")
    print(f"Artwork file: {art_path.name}\nTag file:     {tag_path.name}")

    arts = load_artworks(art_path)
    tags = load_tags(tag_path)
    ancestors = make_ancestor_fn(tags)
    label = {i: t["label"] for i, t in tags.items()}
    by_label = {t["label"]: i for i, t in tags.items()}

    # ---- direct and propagated tags per illustration
    direct: dict[str, set[str]] = collections.defaultdict(set)
    for t in tags.values():
        for tg in t["taggings"]:
            direct[tg["illustration_id"]].add(t["id"])

    known = set(arts["illustration_id"])
    print(f"Illustrations with images: {len(known):,}; "
          f"tagged illustrations missing from artwork file: {len(set(direct) - known):,}")

    arts["direct_tags"] = arts["illustration_id"].map(lambda i: sorted(direct.get(i, ())))
    def propagate(ids):
        s = set(ids)
        for t in ids:
            s |= ancestors(t)
        return sorted(s)
    arts["tags"] = arts["direct_tags"].map(propagate)

    n_before = len(arts)
    arts = arts[arts["tags"].map(len) > 0].reset_index(drop=True)
    print(f"Dropped {n_before - len(arts):,} illustrations with no tags at all; kept {len(arts):,}")

    # ---- per-tag statistics (on the kept illustrations)
    n_direct = collections.Counter(t for ts in arts["direct_tags"] for t in ts)
    n_total = collections.Counter(t for ts in arts["tags"] for t in ts)
    members: dict[str, set[int]] = collections.defaultdict(set)
    for row, ts in enumerate(arts["tags"]):
        for t in ts:
            members[t].add(row)
    children = collections.Counter(p for t in tags.values() for p in t["parent_ids"])

    # ---- exclusion rules (see src/tag_curation.py)
    reason: dict[str, str] = {}
    for name, why in EXCLUDE_SUBTREES.items():
        root = by_label.get(name)
        if root is None:
            print(f"  warning: subtree root '{name}' not found")
            continue
        for tid in tags:
            if tid == root or root in ancestors(tid):
                reason.setdefault(tid, f"{why} (under '{name}')")
    for name, why in EXCLUDE_TAGS.items():
        tid = by_label.get(name)
        if tid is None:
            print(f"  warning: excluded tag '{name}' not found")
            continue
        reason[tid] = why

    # A parent whose artworks are almost exactly one child's artworks adds
    # nothing (e.g. 'signature' vs 'artist signature'): keep only the child.
    for tid, t in tags.items():
        if tid in reason or n_total[tid] == 0:
            continue
        for cid in t["child_ids"]:
            if cid in members and cid not in reason:
                a, b = members[tid], members[cid]
                if len(a & b) / len(a | b) >= NEAR_DUPLICATE_JACCARD:
                    reason[tid] = f"near-duplicate of child '{label[cid]}'"
                    break

    stats = pd.DataFrame({
        "tag_id": list(tags),
        "label": [label[i] for i in tags],
        "n_direct": [n_direct[i] for i in tags],
        "n_total": [n_total[i] for i in tags],
        "n_children": [children[i] for i in tags],
        "depth": [len(ancestors(i)) for i in tags],
        "parents": ["; ".join(sorted(label[p] for p in tags[i]["parent_ids"] if p in tags)) for i in tags],
        "description": [tags[i]["description"] or "" for i in tags],
        "exclude_reason": [reason.get(i, "") for i in tags],
    }).sort_values(["n_total", "label"], ascending=[False, True])

    vocab_df = stats[(stats["exclude_reason"] == "") & (stats["n_total"] >= args.min_count)]
    vocab = [{"tag_id": r.tag_id, "label": r.label, "count": int(r.n_total)} for r in vocab_df.itertuples()]

    arts.to_parquet(OUT / "artworks.parquet", index=False)
    stats.to_csv(OUT / "tag_stats.csv", index=False, encoding="utf-8")
    with open(OUT / "vocab.json", "w", encoding="utf8") as f:
        json.dump({"min_count": args.min_count, "n_artworks": len(arts), "tags": vocab}, f, indent=1)

    vocab_ids = {v["tag_id"] for v in vocab}
    per_art = arts["tags"].map(lambda ts: len(vocab_ids.intersection(ts)))
    print(f"\nTags with >= {args.min_count} artworks: {(stats['n_total'] >= args.min_count).sum():,}; "
          f"excluded among them: {((stats['n_total'] >= args.min_count) & (stats['exclude_reason'] != '')).sum():,}")
    print(f"Vocabulary size: {len(vocab)}")
    print(f"Vocabulary tags per artwork: median {per_art.median():.0f}, mean {per_art.mean():.1f}, "
          f"zero for {(per_art == 0).sum():,} artworks")
    print(f"Wrote {OUT / 'artworks.parquet'}, tag_stats.csv, vocab.json")


if __name__ == "__main__":
    main()
