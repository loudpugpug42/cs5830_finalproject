"""Step 3 (optional): find near-duplicate images with a perceptual hash.

Different illustration_ids sometimes show (nearly) the same picture, e.g. a
reprint whose art was re-scanned or slightly retouched. If one copy lands in
train and the other in test, test scores are inflated. This script groups such
images so that `python -m src.make_split` keeps each group in a single split.

Each image gets a 64-bit DCT perceptual hash (pHash). Two images are
near-duplicates when their hashes differ in at most --max-distance bits.
Groups are the connected components of that relation.

Writes:
  outputs/phash.csv            illustration_id, 16-hex-digit hash (cached; reused on re-runs)
  outputs/duplicate_groups.csv illustration_id, group (only images that have a duplicate)
  outputs/figures/duplicate_examples.png   a sample of pairs, to check the threshold by eye

Usage (from art_tagger/, venv active, after `python -m src.download`):
  python -m src.find_duplicates [--max-distance 6]
  python -m src.make_split        # re-run so the split respects the groups
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor

import imagehash
import numpy as np
import pandas as pd
from PIL import Image
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from sklearn.neighbors import NearestNeighbors

from src.paths import IMAGES, OUTPUTS

def phash_file(ill_id: str) -> str:
    with Image.open(IMAGES / f"{ill_id}.jpg") as im:
        return str(imagehash.phash(im))


def load_hashes(ids: list[str], workers: int) -> pd.Series:
    cache_path = OUTPUTS / "phash.csv"
    cache = (pd.read_csv(cache_path, dtype=str).set_index("illustration_id")["phash"]
             if cache_path.exists() else pd.Series(dtype=str))
    missing = [i for i in ids if i not in cache.index]
    if missing:
        print(f"Hashing {len(missing):,} images...")
        with ProcessPoolExecutor(max_workers=workers) as pool:
            new = list(pool.map(phash_file, missing, chunksize=256))
        cache = pd.concat([cache, pd.Series(new, index=missing)])
        pd.DataFrame({"illustration_id": cache.index, "phash": cache.values}).to_csv(cache_path, index=False)
    return cache.loc[ids]


def near_duplicate_graph(hashes: list[str], max_distance: int):
    """Sparse graph linking images whose 64-bit hashes differ in <= max_distance bits.

    Edge weights are distance + 1, so identical images (distance 0) are not
    stored as zeros, which sparse matrices treat as "no edge".

    Exact radius search with scikit-learn (Hamming metric on the unpacked
    bits). Brute force over ~54k images takes about a minute.
    """
    bits = np.unpackbits(np.array([int(h, 16) for h in hashes], dtype=">u8").view(np.uint8).reshape(-1, 8), axis=1)
    nn = NearestNeighbors(radius=(max_distance + 0.5) / 64, metric="hamming", algorithm="brute", n_jobs=-1)
    graph = nn.fit(bits.astype(bool)).radius_neighbors_graph(mode="distance")  # excludes each point itself
    graph.data = np.rint(graph.data * 64) + 1  # fraction of differing bits -> bits, + 1 (see above)
    return graph


def graph_pairs(graph) -> list[tuple[int, int, int]]:
    """(i, j, distance) for every edge with i < j."""
    upper = sparse.triu(graph, k=1).tocoo()
    return [(int(a), int(b), int(w) - 1) for a, b, w in zip(upper.row, upper.col, upper.data)]


def save_examples(pairs, ids, path, k: int = 12, seed: int = 0) -> None:
    import matplotlib.pyplot as plt

    if not pairs:
        return
    rng = np.random.default_rng(seed)
    # show the most different pairs that still count as duplicates: that is
    # where false matches would appear
    pairs = sorted(pairs, key=lambda p: -p[2])
    pick = pairs[: k // 2] + [pairs[i] for i in rng.choice(len(pairs), min(k - k // 2, len(pairs)), replace=False)]
    fig, axes = plt.subplots(len(pick), 2, figsize=(6, 2.2 * len(pick)))
    axes = np.atleast_2d(axes)
    for row, (a, b, d) in zip(axes, pick):
        for ax, i in zip(row, (a, b)):
            ax.imshow(Image.open(IMAGES / f"{ids[i]}.jpg"))
            ax.set_axis_off()
        row[0].set_title(f"distance {d}", loc="left", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=80)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--max-distance", type=int, default=6, help="max differing hash bits (of 64)")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    arts = pd.read_parquet(OUTPUTS / "artworks.parquet", columns=["illustration_id"])
    have = {p.stem for p in IMAGES.glob("*.jpg")}
    ids = [i for i in arts.illustration_id if i in have]
    if len(ids) < len(arts):
        print(f"warning: {len(arts) - len(ids):,} images not downloaded yet; they are skipped")

    print("Searching for near-duplicate pairs (about a minute)...")
    graph = near_duplicate_graph(load_hashes(ids, args.workers).tolist(), args.max_distance)
    pairs = graph_pairs(graph)
    _, comp = connected_components(graph, directed=False)

    groups = pd.DataFrame({"illustration_id": ids, "root": comp})
    sizes = groups.root.map(groups.root.value_counts())
    groups = groups[sizes > 1].copy()
    groups["group"] = groups.root.map({r: f"dup{k:05d}" for k, r in enumerate(sorted(groups.root.unique()))})
    groups[["illustration_id", "group"]].sort_values("group").to_csv(OUTPUTS / "duplicate_groups.csv", index=False)

    dist_hist = pd.Series([d for *_, d in pairs]).value_counts().sort_index()
    print(f"{len(pairs):,} near-duplicate pairs (distance <= {args.max_distance}) "
          f"-> {groups.group.nunique():,} groups covering {len(groups):,} images")
    print("pairs by distance:", dist_hist.to_dict())
    print(f"largest groups: {groups.group.value_counts().head(5).tolist()}")

    fig_path = OUTPUTS / "figures" / "duplicate_examples.png"
    save_examples(pairs, ids, fig_path)
    print(f"Wrote duplicate_groups.csv, phash.csv and {fig_path.relative_to(OUTPUTS.parent)}")
    print("Now re-run `python -m src.make_split` so each group stays within one split.")


if __name__ == "__main__":
    main()
