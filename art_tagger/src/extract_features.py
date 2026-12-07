"""Step 5: cache frozen ImageNet-pretrained CNN features for every illustration.

Runs a pretrained backbone once over every image (evaluation crop, no
augmentation) and saves the globally pooled feature vector. Training a head on
cached features takes seconds, so it is a fast, strong baseline for step 5.

Features do not depend on the tag vocabulary, so every illustration in the
split file is included; labels are attached later by src/baselines.py.

Writes outputs/features/<backbone>.npz with
  ids       illustration_id per row
  split     split name per row
  features  float16 (n_images, dim)

Usage (from art_tagger/, venv active, after the download):
  python -m src.extract_features [--backbone resnet50]
"""

from __future__ import annotations

import argparse
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.dataset import ArtTagDataset, load_vocab, to_model_input
from src.model import PRETRAINED, PretrainedTagger
from src.paths import OUTPUTS

FEATURES = OUTPUTS / "features"


def feature_model(name: str) -> torch.nn.Module:
    """Pretrained backbone without its classifier: outputs the pooled features."""
    return PretrainedTagger(name, n_tags=1).backbone


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backbone", default="resnet50", choices=sorted(PRETRAINED))
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = feature_model(args.backbone).to(device).eval().to(memory_format=torch.channels_last)

    # Any vocabulary works here: drop_unlabeled=False keeps every illustration.
    ds = ArtTagDataset(["train", "val", "test", "artist_test"], load_vocab(), drop_unlabeled=False)
    dl = DataLoader(ds, batch_size=args.batch_size, num_workers=args.workers, pin_memory=True)

    feats = []
    t0 = time.time()
    for i, (x, _, _) in enumerate(dl):
        with torch.autocast(device_type=device, dtype=torch.float16, enabled=device == "cuda"):
            f = model(to_model_input(x, device))
        feats.append(f.float().cpu().numpy().astype(np.float16))
        if i % 20 == 0:
            print(f"  {min((i + 1) * args.batch_size, len(ds)):>6,} / {len(ds):,}", flush=True)
    feats = np.concatenate(feats)

    FEATURES.mkdir(parents=True, exist_ok=True)
    path = FEATURES / f"{args.backbone}.npz"
    np.savez(path, ids=np.array(ds.ids), split=ds.table.split.to_numpy().astype(str), features=feats)
    print(f"{len(ds):,} images -> {feats.shape[1]}-d features in {time.time() - t0:.0f} s; wrote {path}")


if __name__ == "__main__":
    main()
