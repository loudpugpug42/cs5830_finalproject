"""Step 5: baselines that the fine-tuned CNN (step 6) has to beat.

  prior   frequency prior: every image gets each tag's training-set prevalence
          as its score. The floor: AP equals prevalence, top-5 = 5 commonest tags.
  linear  logistic regression (one linear layer, sigmoid per tag) on frozen
          ImageNet features from `python -m src.extract_features`.
  mlp     the same with one hidden layer (2048 units, dropout).

Default hyperparameters were picked by a small sweep on validation mAP.

Heads are trained on the GPU with BCE loss, AdamW and early stopping on
validation mAP. Per-tag decision thresholds are tuned on validation (max F1)
and applied unchanged to test and artist_test.

Writes (rows/files are replaced for the same method, backbone and vocabulary):
  outputs/results/baselines.csv                  one row per method x split
  outputs/results/per_tag_ap_<n>tags.csv         per-tag test AP for every method

Usage (from art_tagger/, venv active):
  python -m src.baselines [--min-count 300] [--top-k 100] [--backbone resnet50]
"""

from __future__ import annotations

import argparse
import copy
import time

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from torch import nn

from src.dataset import load_split_table, load_vocab
from src.metrics import evaluate, summary, tune_thresholds
from src.paths import OUTPUTS

RESULTS = OUTPUTS / "results"
SPLITS = ["train", "val", "test", "artist_test"]


def load_data(backbone: str, vocab) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """split -> (features float32, labels uint8), unlabeled illustrations dropped."""
    npz = np.load(OUTPUTS / "features" / f"{backbone}.npz")
    row = {i: k for k, i in enumerate(npz["ids"])}
    feats = npz["features"]
    data = {}
    for split in SPLITS:
        table, y = load_split_table(split, vocab)
        idx = np.array([row[i] for i in table.illustration_id])
        data[split] = (feats[idx].astype(np.float32), y)
    return data


def make_head(kind: str, d_in: int, n_tags: int, hidden: int, dropout: float) -> nn.Module:
    if kind == "linear":
        return nn.Linear(d_in, n_tags)
    return nn.Sequential(nn.Dropout(0.2), nn.Linear(d_in, hidden), nn.ReLU(), nn.Dropout(dropout),
                         nn.Linear(hidden, n_tags))


@torch.no_grad()
def predict(model: nn.Module, x: torch.Tensor, batch: int = 4096) -> np.ndarray:
    model.eval()
    return torch.cat([torch.sigmoid(model(x[i:i + batch])) for i in range(0, len(x), batch)]).cpu().numpy()


def train_head(kind: str, data, args, device) -> tuple[nn.Module, StandardScaler, int]:
    xtr, ytr = data["train"]
    scaler = StandardScaler().fit(xtr)
    to_t = lambda a: torch.from_numpy(scaler.transform(a).astype(np.float32)).to(device)  # noqa: E731
    Xtr, Ytr = to_t(xtr), torch.from_numpy(ytr).float().to(device)
    Xva, yva = to_t(data["val"][0]), data["val"][1]

    torch.manual_seed(args.seed)
    model = make_head(kind, Xtr.shape[1], Ytr.shape[1], args.hidden, args.dropout).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    loss_fn = nn.BCEWithLogitsLoss()
    best, best_state, best_epoch, bad = -1.0, None, 0, 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        perm = torch.randperm(len(Xtr), device=device)
        for i in range(0, len(perm), args.batch_size):
            b = perm[i:i + args.batch_size]
            loss = loss_fn(model(Xtr[b]), Ytr[b])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        val_map = evaluate(predict(model, Xva), yva)["mAP"]
        if val_map > best:
            best, best_state, best_epoch, bad = val_map, copy.deepcopy(model.state_dict()), epoch, 0
        else:
            bad += 1
            if bad >= args.patience:
                break
    model.load_state_dict(best_state)
    print(f"  {kind}: best val mAP {best:.4f} at epoch {best_epoch} (stopped at {epoch})")
    return model, scaler, best_epoch


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--min-count", type=int, default=300)
    ap.add_argument("--top-k", type=int, default=None)
    ap.add_argument("--backbone", default="resnet50")
    ap.add_argument("--methods", nargs="+", default=["prior", "linear", "mlp"])
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-2)
    ap.add_argument("--hidden", type=int, default=2048)
    ap.add_argument("--dropout", type=float, default=0.6)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    vocab = load_vocab(args.min_count, args.top_k)
    n = len(vocab)
    data = load_data(args.backbone, vocab)
    print(f"Vocabulary: {n} tags | " + " | ".join(f"{s} {len(data[s][1]):,}" for s in SPLITS))

    rows, per_tag = [], pd.DataFrame({"tag_id": vocab.tag_ids, "label": vocab.labels, "count": vocab.counts})
    per_tag["test_prevalence"] = data["test"][1].mean(0)
    for method in args.methods:
        t0 = time.time()
        if method == "prior":
            prev = data["train"][1].mean(0)
            score = {s: np.tile(prev, (len(data[s][1]), 1)) for s in SPLITS[1:]}
            feat_name, extra = "-", {}
        else:
            model, scaler, best_epoch = train_head(method, data, args, device)
            score = {s: predict(model, torch.from_numpy(scaler.transform(data[s][0]).astype(np.float32)).to(device))
                     for s in SPLITS[1:]}
            feat_name, extra = args.backbone, {"epochs": best_epoch}

        thr = tune_thresholds(score["val"], data["val"][1])
        for s in SPLITS[1:]:
            m = evaluate(score[s], data[s][1], thr)
            rows.append({"method": method, "features": feat_name, "n_tags": n, "split": s,
                         **summary(m), **extra, "seconds": round(time.time() - t0, 1)})
            if s == "test":
                per_tag[f"ap_{method}"] = m["per_tag_ap"]
                per_tag[f"f1_{method}"] = m["per_tag_f1"]

    res = pd.DataFrame(rows)
    RESULTS.mkdir(parents=True, exist_ok=True)
    path = RESULTS / "baselines.csv"
    if path.exists():  # keep other runs' rows, replace this run's
        old = pd.read_csv(path)
        key = ["method", "features", "n_tags"]
        old = old[~old.set_index(key).index.isin(res.set_index(key).index)]
        res = pd.concat([old, res], ignore_index=True)
    res.sort_values(["n_tags", "split", "mAP"]).to_csv(path, index=False, float_format="%.4f")
    per_tag.to_csv(RESULTS / f"per_tag_ap_{n}tags.csv", index=False, float_format="%.4f")

    show = pd.DataFrame(rows).set_index(["split", "method"])[["mAP", "macro_f1", "micro_f1", "P@5", "R@5"]]
    print(f"\n{n} tags:\n{show.round(3).to_string()}")
    print(f"\nWrote {path} and per_tag_ap_{n}tags.csv")


if __name__ == "__main__":
    main()
