"""Step 6: fine-tune a pretrained CNN (or train the small CNN from scratch).

Training:
  - loss: binary cross-entropy per tag (default; it beat pos_weight and
    Asymmetric Loss in a quick comparison on frozen features), multiplied by
    the dataset's label mask (labels unknown after a flip are ignored).
    Options: --loss asl (timm's AsymmetricLossMultiLabel), --pos-weight-max.
  - AdamW with a lower learning rate for the pretrained backbone than for the
    new head; linear warm-up, then cosine decay (per step); bfloat16 autocast.
  - optional --freeze-epochs: train only the head first, then everything.
  - after every epoch: validation mAP; the best epoch is checkpointed and
    training stops early after --patience epochs without improvement.

After training, the best checkpoint is evaluated on val, test and
artist_test. Per-tag thresholds are tuned on val (max F1) and applied to the
test sets, exactly as for the baselines.

Writes:
  outputs/checkpoints/<run>/best.pt           weights + config + vocabulary
  outputs/runs/<run>/log.csv, TensorBoard     per-epoch loss, mAP, learning rate
  outputs/runs/<run>/scores.npz               predicted probabilities per split (for step 7)
  outputs/results/models.csv                  one row per run x split (same columns as baselines.csv)
  outputs/results/per_tag_ap_<run>.csv        per-tag test AP and F1

Usage (from art_tagger/, venv active):
  python -m src.train --model resnet50                  # main model, ~1 h on an RTX 3060
  python -m src.train --model small_cnn --lr-head 1e-3 --epochs 40 --patience 6
  python -m src.train --help
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import time
from datetime import datetime

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.tensorboard import SummaryWriter

from src.dataset import load_vocab, make_loader, to_model_input
from src.metrics import evaluate, summary, tune_thresholds
from src.model import MODELS, build_model, param_groups
from src.paths import OUTPUTS

EVAL_SPLITS = ["val", "test", "artist_test"]


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="resnet50", choices=MODELS)
    ap.add_argument("--name", default=None, help="run name (default: <model>_<n>tags_<timestamp>)")
    ap.add_argument("--min-count", type=int, default=300, help="vocabulary: tags on >= this many illustrations")
    ap.add_argument("--top-k", type=int, default=None, help="vocabulary: keep only the k most frequent")
    ap.add_argument("--height", type=int, default=224)
    ap.add_argument("--width", type=int, default=304)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--patience", type=int, default=4, help="early stopping: epochs without val mAP gain")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr-backbone", type=float, default=1e-4)
    ap.add_argument("--lr-head", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-2)
    ap.add_argument("--warmup-epochs", type=float, default=1.0)
    ap.add_argument("--freeze-epochs", type=int, default=0, help="train only the head for this many epochs first")
    ap.add_argument("--loss", default="bce", choices=["bce", "asl"])
    ap.add_argument("--pos-weight-max", type=float, default=0, help="BCE pos_weight = min(neg/pos, this); 0 = off")
    ap.add_argument("--color-jitter", type=float, default=0.0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit-batches", type=int, default=None, help="debug: stop each epoch after N batches")
    return ap.parse_args()


class MaskedLoss(nn.Module):
    """Per-element multi-label loss, averaged over the elements whose mask is 1."""

    def __init__(self, kind: str, pos_weight: torch.Tensor | None):
        super().__init__()
        self.kind = kind
        self.bce = nn.BCEWithLogitsLoss(reduction="none", pos_weight=pos_weight)
        if kind == "asl":
            from timm.loss import AsymmetricLossMultiLabel
            self.asl = AsymmetricLossMultiLabel(gamma_neg=4, gamma_pos=0, clip=0.05)

    def forward(self, logits, target, mask):
        if self.kind == "asl":
            # timm's ASL only returns a sum, so masked elements are excluded by
            # dropping them: rows/cols are flattened and filtered first.
            keep = mask.bool()
            return self.asl(logits[keep].unsqueeze(0), target[keep].unsqueeze(0)) / keep.sum().clamp(min=1)
        return (self.bce(logits, target) * mask).sum() / mask.sum().clamp(min=1)


@torch.no_grad()
def predict(model: nn.Module, loader, device: str, limit: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    probs, labels = [], []
    for i, (x, y, _) in enumerate(loader):
        if limit is not None and i >= limit:
            break
        with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=device == "cuda"):
            logits = model(to_model_input(x, device))
        probs.append(torch.sigmoid(logits.float()).cpu().numpy())
        labels.append(y.numpy())
    return np.concatenate(probs), np.concatenate(labels).astype(np.uint8)


def set_backbone_trainable(model: nn.Module, trainable: bool) -> None:
    head = {id(p) for p in model.head.parameters()}
    for p in model.parameters():
        if id(p) not in head:
            p.requires_grad_(trainable)


def main() -> None:
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(args.seed)
    torch.backends.cudnn.benchmark = True

    vocab = load_vocab(args.min_count, args.top_k)
    run = args.name or f"{args.model}_{len(vocab)}tags_{datetime.now():%Y%m%d-%H%M}"
    ckpt_dir, run_dir = OUTPUTS / "checkpoints" / run, OUTPUTS / "runs" / run
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    run_dir.mkdir(parents=True, exist_ok=True)
    json.dump(vars(args), open(run_dir / "config.json", "w"), indent=1)

    size = (args.height, args.width)
    train_dl = make_loader("train", vocab, args.batch_size, train=True, num_workers=args.workers,
                           size=size, color_jitter=args.color_jitter)
    eval_dl = {s: make_loader(s, vocab, args.batch_size * 2, train=False, num_workers=args.workers, size=size)
               for s in EVAL_SPLITS}

    labels = train_dl.dataset.labels.float()
    prior = labels.mean(0)
    model = build_model(args.model, len(vocab), prior).to(device).to(memory_format=torch.channels_last)
    pos_weight = None
    if args.pos_weight_max > 0:
        pos_weight = ((len(labels) - labels.sum(0)) / labels.sum(0)).clamp(max=args.pos_weight_max).to(device)
    loss_fn = MaskedLoss(args.loss, pos_weight)

    # A scratch model has no "backbone" to protect: everything uses the head learning rate.
    lr_backbone = args.lr_head if args.model == "small_cnn" else args.lr_backbone
    opt = torch.optim.AdamW(param_groups(model, lr_backbone, args.lr_head, args.weight_decay))
    steps_per_epoch = args.limit_batches or len(train_dl)
    total, warmup = args.epochs * steps_per_epoch, max(1, int(args.warmup_epochs * steps_per_epoch))
    sched = torch.optim.lr_scheduler.SequentialLR(opt, [
        torch.optim.lr_scheduler.LinearLR(opt, start_factor=0.01, total_iters=warmup),
        torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total - warmup),
    ], milestones=[warmup])

    n_params = sum(p.numel() for p in model.parameters())
    print(f"Run {run}: {args.model} ({n_params / 1e6:.1f}M params), {len(vocab)} tags, "
          f"{len(train_dl.dataset):,} training images, {steps_per_epoch} steps/epoch, device {device}")

    writer = SummaryWriter(run_dir)
    log_f = open(run_dir / "log.csv", "w", newline="")
    log = csv.writer(log_f)
    log.writerow(["epoch", "train_loss", "val_loss", "val_mAP", "lr_backbone", "lr_head", "seconds"])
    best, best_epoch, step = -1.0, 0, 0
    for epoch in range(1, args.epochs + 1):
        frozen = epoch <= args.freeze_epochs and args.model != "small_cnn"
        set_backbone_trainable(model, not frozen)
        model.train()
        t0, running, n = time.time(), 0.0, 0
        for i, (x, y, m) in enumerate(train_dl):
            if args.limit_batches and i >= args.limit_batches:
                break
            x = to_model_input(x, device)
            y, m = y.to(device, non_blocking=True), m.to(device, non_blocking=True)
            with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=device == "cuda"):
                logits = model(x)
            loss = loss_fn(logits.float(), y, m)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            step += 1
            running, n = running + loss.item(), n + 1
            if i % 100 == 0:
                writer.add_scalar("train/loss_step", loss.item(), step)
                print(f"  epoch {epoch} step {i}/{steps_per_epoch} loss {running / n:.4f}"
                      f"{' (backbone frozen)' if frozen else ''}", flush=True)

        probs, y_val = predict(model, eval_dl["val"], device, args.limit_batches)
        val_loss = float(nn.functional.binary_cross_entropy(torch.from_numpy(probs).clamp(1e-6, 1 - 1e-6),
                                                            torch.from_numpy(y_val).float()))
        val_map = evaluate(probs, y_val)["mAP"]
        lrs = {g["name"]: g["lr"] for g in opt.param_groups}
        secs = time.time() - t0
        log.writerow([epoch, running / n, val_loss, val_map, lrs.get("backbone", math.nan), lrs.get("head"), round(secs)])
        log_f.flush()
        writer.add_scalar("train/loss", running / n, epoch)
        writer.add_scalar("val/loss", val_loss, epoch)
        writer.add_scalar("val/mAP", val_map, epoch)
        improved = val_map > best
        print(f"epoch {epoch}: train loss {running / n:.4f} | val loss {val_loss:.4f} | val mAP {val_map:.4f}"
              f"{' (best)' if improved else ''} | {secs:.0f} s", flush=True)
        if improved:
            best, best_epoch = val_map, epoch
            torch.save({"model": model.state_dict(), "args": vars(args), "tag_ids": vocab.tag_ids,
                        "labels": vocab.labels, "epoch": epoch, "val_mAP": val_map}, ckpt_dir / "best.pt")
        elif epoch - best_epoch >= args.patience:
            print(f"No improvement for {args.patience} epochs: stopping.")
            break
    writer.close()
    log_f.close()

    # ---- final evaluation of the best checkpoint
    model.load_state_dict(torch.load(ckpt_dir / "best.pt", map_location=device)["model"])
    scores = {s: predict(model, eval_dl[s], device, args.limit_batches) for s in EVAL_SPLITS}
    np.savez_compressed(run_dir / "scores.npz", **{f"{s}_probs": p for s, (p, _) in scores.items()},
                        **{f"{s}_labels": y for s, (_, y) in scores.items()},
                        **{f"{s}_ids": np.array(eval_dl[s].dataset.ids) for s in EVAL_SPLITS})
    thr = tune_thresholds(*scores["val"])
    rows, per_tag = [], pd.DataFrame({"tag_id": vocab.tag_ids, "label": vocab.labels, "count": vocab.counts})
    for s in EVAL_SPLITS:
        m = evaluate(*scores[s], thr)
        rows.append({"run": run, "method": args.model, "n_tags": len(vocab), "split": s, **summary(m),
                     "epochs": best_epoch})
        if s == "test":
            per_tag["ap"], per_tag["f1"], per_tag["threshold"] = m["per_tag_ap"], m["per_tag_f1"], thr

    results = OUTPUTS / "results"
    results.mkdir(exist_ok=True)
    path = results / "models.csv"
    res = pd.DataFrame(rows)
    if path.exists():
        old = pd.read_csv(path)
        res = pd.concat([old[old.run != run], res], ignore_index=True)
    res.to_csv(path, index=False, float_format="%.4f")
    per_tag.to_csv(results / f"per_tag_ap_{run}.csv", index=False, float_format="%.4f")

    show = pd.DataFrame(rows).set_index("split")[["mAP", "macro_f1", "micro_f1", "P@5", "R@5"]]
    print(f"\nBest epoch {best_epoch} (val mAP {best:.4f}). Results:\n{show.round(3).to_string()}")
    print(f"Wrote {path}, per_tag_ap_{run}.csv, {run_dir / 'scores.npz'}")


if __name__ == "__main__":
    main()
