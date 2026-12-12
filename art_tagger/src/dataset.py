"""Step 4: Dataset and DataLoader for multi-label art tagging.

Import this module; don't copy its classes into a notebook. On Windows,
DataLoader workers are separate processes that must be able to import the
Dataset class (see README, Troubleshooting).

Each item is a tuple (image, target, mask):
  image   uint8 tensor, 3 x H x W (default 224 x 304, about the 4:3 shape of
          Scryfall art crops). Not yet normalised: call `to_model_input` on
          the batch AFTER moving it to the GPU. Sending uint8 instead of float
          moves 4x less data from the worker processes and to the GPU.
  target  float tensor, n_tags, multi-hot (1 = tagged)
  mask    float tensor, n_tags. 0 where the label is unknown for this sample
          (e.g. `left-handed` on a horizontally flipped image), else 1.
          Multiply the per-element loss by it.

Typical use:
  from src.dataset import load_vocab, make_loader, to_model_input
  vocab = load_vocab(min_count=300)
  train_dl = make_loader("train", vocab, batch_size=64, train=True)
  for x, y, m in train_dl:
      x = to_model_input(x, "cuda"); y, m = y.cuda(non_blocking=True), m.cuda(non_blocking=True)

Self-test (sizes, loader throughput, preview figure of augmented images):
  python -m src.dataset
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import v2
from torchvision.transforms.v2 import functional as TF

from src.build_labels import multi_hot
from src.paths import IMAGES, OUTPUTS
from src.tag_curation import FLIP_IGNORE, FLIP_SWAP

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
DEFAULT_SIZE = (224, 304)  # (height, width)


# ------------------------------------------------------------------ vocabulary


@dataclass(frozen=True)
class Vocab:
    tag_ids: list[str]
    labels: list[str]
    counts: list[int]

    def __len__(self) -> int:
        return len(self.tag_ids)

    def index(self, label: str) -> int:
        return self.labels.index(label)


def load_vocab(min_count: int | None = 300, top_k: int | None = None) -> Vocab:
    """Training labels: non-excluded tags, most frequent first.

    min_count: keep tags on at least this many illustrations.
    top_k:     then keep only the k most frequent (e.g. 100 for a first model).
    Built from outputs/tag_stats.csv, so any threshold works without
    re-running build_labels. Counts are ancestor-propagated (see build_labels).
    """
    s = pd.read_csv(OUTPUTS / "tag_stats.csv", keep_default_na=False)
    s = s[s.exclude_reason == ""].sort_values(["n_total", "label"], ascending=[False, True])
    if min_count is not None:
        s = s[s.n_total >= min_count]
    if top_k is not None:
        s = s.head(top_k)
    return Vocab(s.tag_id.tolist(), s.label.tolist(), s.n_total.astype(int).tolist())


def flip_rules(vocab: Vocab) -> tuple[np.ndarray, np.ndarray]:
    """Column permutation applied on flip, and columns unknown after a flip."""
    perm = np.arange(len(vocab))
    unknown = []
    pos = {label: i for i, label in enumerate(vocab.labels)}
    for a, b in FLIP_SWAP:
        if a in pos and b in pos:
            perm[pos[a]], perm[pos[b]] = pos[b], pos[a]
        else:
            unknown += [pos[t] for t in (a, b) if t in pos]
    unknown += [pos[t] for t in FLIP_IGNORE if t in pos]
    return perm, np.array(sorted(set(unknown)), dtype=int)


# ------------------------------------------------------------------- images


def aspect_crop(img: Image.Image, size: tuple[int, int], scale: tuple[float, float] = (1.0, 1.0),
                random: bool = False) -> Image.Image:
    """Crop a window with the aspect ratio of `size` and resize it to `size`.

    The window is the largest one of that shape that fits in the image, shrunk
    to a share of its area drawn from `scale`, at a random position (random=True,
    using torch's RNG) or centred. For the usual landscape art crop the full
    window is the whole image minus a few pixels; for portrait (full-art) images
    it is a horizontal band. The aspect ratio is never distorted.

    Why not torchvision's RandomResizedCrop / CenterCrop: RandomResizedCrop
    measures `scale` against the whole image, so on portrait images every
    attempt fails and it falls back to one fixed central crop; CenterCrop pads
    with black when the image is narrower than the output. The window choice
    is custom; the crop-and-resize itself is torchvision's `resized_crop`.
    """
    h_out, w_out = size
    w, h = img.size
    target = w_out / h_out
    cw, ch = (h * target, h) if w / h > target else (w, w / target)
    if random:
        f = math.sqrt(torch.empty(1).uniform_(*scale).item())
        cw, ch = cw * f, ch * f
        left, top = torch.rand(1).item() * (w - cw), torch.rand(1).item() * (h - ch)
    else:
        f = math.sqrt(scale[1])
        cw, ch = cw * f, ch * f
        left, top = (w - cw) / 2, (h - ch) / 2
    return TF.resized_crop(img, round(top), round(left), round(ch), round(cw), [h_out, w_out], antialias=True)


def to_model_input(x: torch.Tensor, device: torch.device | str = "cuda",
                   channels_last: bool = True) -> torch.Tensor:
    """uint8 batch (N, 3, H, W) -> ImageNet-normalised float batch on `device`."""
    x = TF.to_dtype(x.to(device, non_blocking=True), torch.float32, scale=True)
    x = TF.normalize(x, IMAGENET_MEAN, IMAGENET_STD)
    return x.contiguous(memory_format=torch.channels_last) if channels_last else x


def denormalize(x: torch.Tensor) -> torch.Tensor:
    """Inverse of the normalisation in to_model_input, for plotting."""
    mean = torch.tensor(IMAGENET_MEAN, device=x.device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=x.device).view(1, 3, 1, 1)
    return (x * std + mean).clamp(0, 1)


# ------------------------------------------------------------------ dataset


def load_split_table(split: str | list[str], vocab: Vocab, drop_unlabeled: bool = True) -> tuple[pd.DataFrame, np.ndarray]:
    """Illustrations in the split(s) and their multi-hot labels (uint8, n x n_tags)."""
    splits = [split] if isinstance(split, str) else list(split)
    arts = pd.read_parquet(OUTPUTS / "artworks.parquet", columns=["illustration_id", "artist", "set", "tags"])
    sp = pd.read_csv(OUTPUTS / "split.csv", usecols=["illustration_id", "split"])
    df = arts.merge(sp, on="illustration_id")
    df = df[df.split.isin(splits)].reset_index(drop=True)

    y = multi_hot(df.tags, vocab.tag_ids)
    if drop_unlabeled:
        keep = y.any(axis=1)
        df, y = df[keep].reset_index(drop=True), y[keep]
    return df.drop(columns="tags"), y


class ArtTagDataset(Dataset):
    """Art crops from images/ with multi-hot tag labels.

    train=True: random aspect-preserving crop (area share in `crop_scale`),
    horizontal flip with label swapping/masking (p = `flip_p`), optional mild
    brightness/contrast jitter (`color_jitter`, e.g. 0.1 for +-10%; no hue or
    saturation changes, which would corrupt colour tags).
    train=False: deterministic centred crop, no augmentation.
    """

    def __init__(self, split: str | list[str], vocab: Vocab, train: bool = False,
                 size: tuple[int, int] = DEFAULT_SIZE, crop_scale: tuple[float, float] = (0.7, 1.0),
                 flip_p: float = 0.5, color_jitter: float = 0.0, drop_unlabeled: bool = True):
        self.table, labels = load_split_table(split, vocab, drop_unlabeled)
        self.labels = torch.from_numpy(labels)
        self.ids = self.table.illustration_id.tolist()
        missing = [i for i in self.ids[:: max(1, len(self.ids) // 500)] if not (IMAGES / f"{i}.jpg").exists()]
        if missing:
            raise FileNotFoundError(f"{IMAGES / (missing[0] + '.jpg')} is missing; run `python -m src.download`")
        self.vocab, self.train, self.size = vocab, train, size
        self.crop_scale, self.flip_p, self.color_jitter = crop_scale, flip_p, color_jitter
        perm, unknown = flip_rules(vocab)
        self.flip_perm = torch.from_numpy(perm)
        self.flip_unknown = torch.from_numpy(unknown)
        # Only brightness/contrast: hue or saturation changes would corrupt colour tags.
        self.jitter = v2.ColorJitter(brightness=color_jitter, contrast=color_jitter) if color_jitter > 0 else None

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, i: int):
        with Image.open(IMAGES / f"{self.ids[i]}.jpg") as im:
            img = im.convert("RGB")
        target = self.labels[i].float()
        mask = torch.ones_like(target)

        # Random numbers come from torch, which DataLoader seeds differently in every worker.
        if self.train:
            img = aspect_crop(img, self.size, self.crop_scale, random=True)
            if torch.rand(1).item() < self.flip_p:
                img = TF.horizontal_flip(img)
                target = target[self.flip_perm]
                mask[self.flip_unknown] = 0
            if self.jitter is not None:
                img = self.jitter(img)
        else:
            img = aspect_crop(img, self.size)

        x = TF.pil_to_tensor(img)  # uint8, 3 x H x W
        return x, target, mask

    def pos_counts(self) -> torch.Tensor:
        return self.labels.sum(dim=0)


def make_loader(split: str | list[str], vocab: Vocab, batch_size: int = 64, train: bool = False,
                num_workers: int = 8, **dataset_kwargs) -> DataLoader:
    """DataLoader for a split ("train", "val", "test", "artist_test" or a list).

    train=True also shuffles and drops the last partial batch. Workers are
    persistent, so Windows does not re-spawn them every epoch.
    """
    ds = ArtTagDataset(split, vocab, train=train, **dataset_kwargs)
    return DataLoader(
        ds, batch_size=batch_size, shuffle=train, drop_last=train,
        num_workers=num_workers, pin_memory=torch.cuda.is_available(),
        persistent_workers=num_workers > 0, prefetch_factor=4 if num_workers > 0 else None,
    )


# ---------------------------------------------------------------- self-test


def _preview(ds: ArtTagDataset, path, n: int = 12, seed: int = 0) -> None:
    import matplotlib.pyplot as plt

    torch.manual_seed(seed)
    idx = torch.randperm(len(ds))[:n].tolist()
    cols = 3
    fig, axes = plt.subplots(math.ceil(n / cols), cols, figsize=(cols * 4.2, math.ceil(n / cols) * 3.6))
    for ax, i in zip(axes.ravel(), idx):
        x, y, m = ds[i]
        ax.imshow(x.permute(1, 2, 0).numpy())
        tags = [ds.vocab.labels[j] for j in torch.nonzero(y).ravel().tolist()]
        flipped = bool((m == 0).any()) or not torch.equal(y, ds.labels[i].float())
        title = ("[flipped] " if flipped else "") + ", ".join(tags[:6]) + (" ..." if len(tags) > 6 else "")
        ax.set_title(title, fontsize=7, loc="left", wrap=True)
        ax.set_axis_off()
    fig.tight_layout()
    fig.savefig(path, dpi=90)
    plt.close(fig)


def main() -> None:
    import time

    vocab = load_vocab(min_count=300)
    perm, unknown = flip_rules(vocab)
    swapped = [(vocab.labels[i], vocab.labels[j]) for i, j in enumerate(perm) if i < j]
    print(f"Vocabulary: {len(vocab)} tags (min count 300)")
    print(f"On flip: swap {swapped}; unknown {[vocab.labels[i] for i in unknown]}")

    for split in ["train", "val", "test", "artist_test"]:
        ds = ArtTagDataset(split, vocab)
        pc = ds.pos_counts()
        print(f"  {split:<12} {len(ds):>6,} images | tags/image {ds.labels.sum(1).float().mean():.1f} "
              f"| tags with 0 positives: {(pc == 0).sum().item()}, < 10: {(pc < 10).sum().item()}")

    train_ds = ArtTagDataset("train", vocab, train=True)
    x, y, m = train_ds[0]
    print(f"\nItem: image {tuple(x.shape)} {x.dtype}, target {tuple(y.shape)}, mask {tuple(m.shape)}")
    fig_path = OUTPUTS / "figures" / "augmentation_preview.png"
    _preview(train_ds, fig_path)
    print(f"Wrote {fig_path.relative_to(OUTPUTS.parent)}")

    dl = make_loader("train", vocab, batch_size=64, train=True, num_workers=8)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"\nLoader throughput (batch 64, 8 workers, to {device}):")
    t0, n = None, 0
    for b, (x, y, m) in enumerate(dl):
        xb = to_model_input(x, device)
        if b == 5:  # skip worker start-up
            if device == "cuda":
                torch.cuda.synchronize()
            t0, n = time.time(), 0
        elif b > 5:
            n += len(x)
        if b == 105:
            break
    if device == "cuda":
        torch.cuda.synchronize()
    print(f"  {n / (time.time() - t0):,.0f} images/s; batch {tuple(xb.shape)} {xb.dtype}, "
          f"mean {xb.mean().item():+.2f}, std {xb.std().item():.2f} (normalised: about 0 and 1)")


if __name__ == "__main__":
    main()
