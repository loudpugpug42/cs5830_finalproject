"""Step 7: evaluation and error analysis of a trained run.

Works from the probabilities that src/train.py saved in
outputs/runs/<run>/scores.npz, so nothing is re-predicted except for the
optional Grad-CAM heatmaps. Thresholds are tuned on val (max F1 per tag) and
applied unchanged to the evaluated split, as in training.

Writes (results in outputs/results/, figures in outputs/figures/<run>/):
  comparison_<n>tags.csv          every baseline and trained run, test and artist_test
  tag_analysis_<run>.csv          per tag: category, training count, AP and F1 per split, threshold
  category_summary_<run>.csv      mean AP per tag category
  audit_false_positives_<run>.csv the most confident false positives, with an empty
                                  `verdict` column for the missing-label audit
  ap_vs_frequency.png             AP of every tag against its training frequency
  best_worst_tags.png             15 best and 15 worst tags, coloured by category
  confident_false_positives.png   confident "wrong" tags (first page of the audit)
  audit_false_positives_<k>.png   every audit item, numbered as in the CSV
  confident_false_negatives.png   true tags the model was surest were absent
  predictions_grid.png            random images: predicted vs. labelled tags
  gradcam.png                     where the model looks for a few tags (optional)

Usage (from art_tagger/, venv active, after src.train):
  python -m src.evaluate --run resnet50_376tags
  python -m src.evaluate --run resnet50_376tags --split artist_test --no-gradcam
"""

from __future__ import annotations

import argparse
import textwrap
from functools import cache

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr

from src.dataset import ArtTagDataset, Vocab, load_split_table, load_vocab, to_model_input
from src.metrics import average_precision, tune_thresholds
from src.paths import OUTPUTS
from src.tag_curation import DEFAULT_CATEGORY, TAG_CATEGORIES

RESULTS = OUTPUTS / "results"
CATEGORY_COLORS = {
    "creature & figure": "#4C72B0", "object & detail": "#8C8C8C", "setting": "#55A868",
    "composition": "#DD8452", "count": "#C44E52", "media & style": "#8172B3",
}


# ---------------------------------------------------------------------------
# Loading

def load_run(run: str):
    ckpt = torch.load(OUTPUTS / "checkpoints" / run / "best.pt", map_location="cpu", weights_only=True)
    a = ckpt["args"]
    vocab = load_vocab(min_count=a["min_count"], top_k=a["top_k"])
    assert vocab.tag_ids == ckpt["tag_ids"], "vocabulary differs from the one the run was trained on"
    scores = dict(np.load(OUTPUTS / "runs" / run / "scores.npz"))
    return ckpt, vocab, scores


def tag_categories(labels: list[str]) -> list[str]:
    """Reporting category of each tag, from TAG_CATEGORIES (see tag_curation.py)."""
    stats = pd.read_csv(OUTPUTS / "tag_stats.csv").drop_duplicates("label").set_index("label")

    @cache
    def roots(label: str) -> frozenset[str]:
        parents = stats.at[label, "parents"] if label in stats.index else None
        if not isinstance(parents, str):
            return frozenset([label])
        return frozenset().union(*(roots(p) for p in parents.split("; ")))

    out = []
    for label in labels:
        names = {label} | roots(label)
        out.append(next((c for c, members in TAG_CATEGORIES.items() if names & set(members)), DEFAULT_CATEGORY))
    return out


# ---------------------------------------------------------------------------
# Tables

def comparison_table(n_tags: int) -> pd.DataFrame:
    """All baselines and trained runs with this vocabulary size, side by side."""
    frames = []
    if (RESULTS / "baselines.csv").exists():
        b = pd.read_csv(RESULTS / "baselines.csv")
        b["model"] = np.where(b.features == "-", b.method, b.features + " features + " + b.method)
        frames.append(b)
    if (RESULTS / "models.csv").exists():
        m = pd.read_csv(RESULTS / "models.csv")
        m["model"] = m.run
        frames.append(m)
    df = pd.concat(frames)
    df = df[(df.n_tags == n_tags) & df.split.isin(["test", "artist_test"])]
    wide = df.pivot_table(index="model", columns="split", values=["mAP", "macro_f1", "micro_f1", "P@5"], sort=False)
    wide.columns = [f"{split}_{metric}" for metric, split in wide.columns]
    cols = [f"{s}_{m}" for s in ("test", "artist_test") for m in ("mAP", "macro_f1", "micro_f1", "P@5")]
    return wide[cols].sort_values("test_mAP").round(4)


def tag_table(vocab: Vocab, scores: dict, thresholds: np.ndarray) -> pd.DataFrame:
    _, y_train = load_split_table("train", vocab)
    df = pd.DataFrame({"tag": vocab.labels, "category": tag_categories(vocab.labels),
                       "train_count": y_train.sum(0), "train_prevalence": y_train.mean(0),
                       "threshold": thresholds})
    for split in ("val", "test", "artist_test"):
        p, y = scores[f"{split}_probs"], scores[f"{split}_labels"]
        df[f"{split}_ap"] = average_precision(p, y)
        pred = p >= thresholds
        tp, fp, fn = (pred & (y == 1)).sum(0), (pred & (y == 0)).sum(0), (~pred & (y == 1)).sum(0)
        with np.errstate(invalid="ignore", divide="ignore"):
            df[f"{split}_f1"] = np.nan_to_num(2 * tp / (2 * tp + fp + fn))
    return df


# ---------------------------------------------------------------------------
# Plots of per-tag results

def plot_ap_vs_frequency(tags: pd.DataFrame, split: str, path) -> float:
    rho = spearmanr(tags.train_count, tags[f"{split}_ap"], nan_policy="omit").statistic
    fig, ax = plt.subplots(figsize=(11.5, 6.5))
    for cat, g in tags.groupby("category"):
        ax.scatter(g.train_count, g[f"{split}_ap"], s=16, alpha=0.75, color=CATEGORY_COLORS.get(cat), label=cat)
    x = np.geomspace(tags.train_count.min(), tags.train_count.max(), 100)
    ax.plot(x, x / tags.train_count.max() * tags.train_prevalence.max(), "k--", lw=1,
            label="chance (AP = prevalence)")
    ranked = tags.dropna(subset=[f"{split}_ap"]).sort_values(f"{split}_ap")
    for _, r in pd.concat([ranked.head(6), ranked.tail(6)]).iterrows():
        ax.annotate(r.tag, (r.train_count, r[f"{split}_ap"]), fontsize=7, xytext=(3, 2), textcoords="offset points")
    ax.set(xscale="log", xlabel="training images with the tag (log scale)", ylabel=f"{split} AP", ylim=(0, 1),
           title=f"Per-tag AP vs. frequency (Spearman ρ = {rho:.2f})")
    ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1))
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return rho


def plot_best_worst(tags: pd.DataFrame, split: str, path, n: int = 15) -> None:
    ranked = tags.dropna(subset=[f"{split}_ap"]).sort_values(f"{split}_ap", ascending=False)
    fig, axes = plt.subplots(1, 2, figsize=(12, 6.5))
    for ax, part, title in ((axes[0], ranked.head(n), f"Best {n} tags"), (axes[1], ranked.tail(n), f"Worst {n} tags")):
        part = part.iloc[::-1] if title.startswith("Best") else part
        ax.barh([f"{t} ({c:,})" for t, c in zip(part.tag, part.train_count)], part[f"{split}_ap"],
                color=[CATEGORY_COLORS.get(c) for c in part.category])
        ax.set(xlim=(0, 1), xlabel=f"{split} AP", title=title)
        ax.tick_params(axis="y", labelsize=8)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in CATEGORY_COLORS.values()]
    fig.legend(handles, CATEGORY_COLORS, loc="lower center", ncol=len(CATEGORY_COLORS), fontsize=8)
    fig.text(0.5, 0.955, "(training images in brackets)", ha="center", fontsize=8)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(path, dpi=130)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Confident errors

def confident_errors(probs: np.ndarray, y: np.ndarray, kind: str, n: int, max_per_tag: int = 2) -> list[tuple[int, int]]:
    """(image, tag) pairs the model got most confidently wrong.

    kind "fp": tag not in the labels, highest probability.
    kind "fn": tag in the labels, lowest probability.
    At most one error per image and `max_per_tag` per tag, so a single
    systematically confused tag cannot fill the whole list.
    """
    wrong = (y == 0) if kind == "fp" else (y == 1)
    confidence = np.where(wrong, probs if kind == "fp" else 1 - probs, -1.0)
    order = np.argsort(confidence, axis=None)[::-1]
    picked, used_images, per_tag = [], set(), {}
    for flat in order:
        i, j = np.unravel_index(flat, confidence.shape)
        if confidence[i, j] < 0 or len(picked) == n:
            break
        if i in used_images or per_tag.get(j, 0) >= max_per_tag:
            continue
        picked.append((int(i), int(j)))
        used_images.add(i)
        per_tag[j] = per_tag.get(j, 0) + 1
    return picked


class ImageSource:
    """Evaluation crops (exactly what the model saw) and card metadata by illustration id."""

    def __init__(self, split: str, vocab: Vocab):
        self.ds = ArtTagDataset(split, vocab, train=False)
        self.row = {ill: i for i, ill in enumerate(self.ds.ids)}
        self.meta = pd.read_parquet(OUTPUTS / "artworks.parquet",
                                    columns=["illustration_id", "name", "artist", "set", "art_crop_url"]
                                    ).set_index("illustration_id")

    def image(self, ill: str) -> torch.Tensor:
        return self.ds[self.row[ill]][0]

    def show(self, ax, ill: str) -> None:
        ax.imshow(self.image(ill).permute(1, 2, 0).numpy())
        ax.set_xticks([])
        ax.set_yticks([])


def specific_tags(row_labels: np.ndarray, train_count: np.ndarray, labels: list[str], k: int) -> list[str]:
    """The k rarest (most specific) tags in a label row: more informative than `humanoid`."""
    idx = np.flatnonzero(row_labels)
    return [labels[j] for j in idx[np.argsort(train_count[idx])][:k]]


def error_table(pairs, kind, ids, probs, y, vocab, thresholds, train_count, src: ImageSource) -> pd.DataFrame:
    rows = []
    for rank, (i, j) in enumerate(pairs, 1):
        m = src.meta.loc[ids[i]]
        top_pred = [vocab.labels[k] for k in np.argsort(-probs[i])[:5]]
        rows.append({
            "rank": rank, "illustration_id": ids[i], "card": m["name"], "artist": m.artist, "set": m.set,
            "tag": vocab.labels[j], "prob": round(float(probs[i, j]), 4), "threshold": round(float(thresholds[j]), 4),
            "labelled_tags": ", ".join(specific_tags(y[i], train_count, vocab.labels, 8)),
            "top_predictions": ", ".join(top_pred), "art_crop_url": m.art_crop_url,
            **({"verdict": "", "note": ""} if kind == "fp" else {}),
        })
    return pd.DataFrame(rows)


def plot_errors(table: pd.DataFrame, kind: str, src: ImageSource, path, cols: int = 5, title: str = "") -> None:
    rows = int(np.ceil(len(table) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3.4, rows * 3.55), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, r in zip(axes.flat, table.itertuples()):
        src.show(ax, r.illustration_id)
        ax.axis("on")
        head = (f"#{r.rank} predicted: {r.tag}" if kind == "fp" else f"#{r.rank} missed: {r.tag}")
        sub = f"p = {r.prob:.3f} (threshold {r.threshold:.2f})"
        other = (f"labelled: {r.labelled_tags}" if kind == "fp" else f"predicted: {r.top_predictions}")
        other = textwrap.shorten(other, 120, placeholder=" …")
        ax.set_title(f"{head}\n{sub}", fontsize=8.5, fontweight="bold", color="#B22222" if kind == "fp" else "#1F4E99")
        ax.set_xlabel(textwrap.shorten(r.card, 40) + "\n" + "\n".join(textwrap.wrap(other, 46)[:3]), fontsize=7)
    if title:
        fig.suptitle(title, fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def plot_prediction_grid(ids, probs, y, vocab, thresholds, src: ImageSource, path, n: int = 12, seed: int = 0) -> None:
    """Random images with their predicted tags (green = labelled, red = not
    labelled) and the labelled tags the model missed (grey)."""
    picks = np.random.default_rng(seed).choice(len(ids), n, replace=False)
    cols = 3
    fig = plt.figure(figsize=(cols * 6.2, int(np.ceil(n / cols)) * 3.1))
    for k, i in enumerate(picks):
        ax_img = fig.add_subplot(int(np.ceil(n / cols)), cols * 2, 2 * k + 1)
        ax_txt = fig.add_subplot(int(np.ceil(n / cols)), cols * 2, 2 * k + 2)
        src.show(ax_img, ids[i])
        ax_img.set_title(textwrap.shorten(src.meta.at[ids[i], "name"], 32), fontsize=8)
        ax_txt.axis("off")
        pred = [j for j in np.argsort(-probs[i]) if probs[i, j] >= thresholds[j]][:9]
        missed = [j for j in np.argsort(-probs[i]) if y[i, j] and j not in pred][:5]
        lines = [(f"{vocab.labels[j]}  {probs[i, j]:.2f}", "#1A7F37" if y[i, j] else "#C62828") for j in pred]
        if missed:
            lines += [("missed:", "black")] + [(f"{vocab.labels[j]}  {probs[i, j]:.2f}", "#888888") for j in missed]
        for line, (s, color) in enumerate(lines):
            ax_txt.text(0.02, 0.97 - line * 0.068, s, color=color, fontsize=7.5, va="top", transform=ax_txt.transAxes)
    fig.suptitle("Predicted tags: green = in the labels, red = not in the labels; grey = labelled but not predicted",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Grad-CAM

def gradcam_figure(ckpt, vocab, ids, probs, y, src: ImageSource, tags: list[str], path, per_tag: int = 4) -> None:
    """Grad-CAM (pytorch-grad-cam) for the most confident true positives of each tag."""
    from pytorch_grad_cam import GradCAM
    from pytorch_grad_cam.utils.image import show_cam_on_image
    from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

    from src.model import build_model

    name = ckpt["args"]["model"]
    model = build_model(name, len(vocab))
    model.load_state_dict(ckpt["model"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device).eval()
    layer = {"resnet50": lambda m: m.backbone.layer4[-1], "convnext_tiny": lambda m: m.backbone.features[-1],
             "efficientnet_b0": lambda m: m.backbone.features[-1], "small_cnn": lambda m: m.features[-2]}[name](model)

    tags = [t for t in tags if t in vocab.labels]
    fig, axes = plt.subplots(len(tags), per_tag, figsize=(per_tag * 3.4, len(tags) * 2.9), squeeze=False)
    with GradCAM(model=model, target_layers=[layer]) as cam:
        for row, tag in zip(axes, tags):
            j = vocab.index(tag)
            best = [i for i in np.argsort(-probs[:, j]) if y[i, j]][:per_tag]
            imgs = torch.stack([src.image(ids[i]) for i in best])
            heat = cam(input_tensor=to_model_input(imgs, device, channels_last=False),
                       targets=[ClassifierOutputTarget(j)] * len(best))
            for ax, i, img, h in zip(row, best, imgs, heat):
                rgb = img.permute(1, 2, 0).numpy().astype(np.float32) / 255
                ax.imshow(show_cam_on_image(rgb, h, use_rgb=True, image_weight=0.55))
                ax.set_xticks([])
                ax.set_yticks([])
                ax.set_title(f"{tag}  p = {probs[i, j]:.2f}", fontsize=8.5)
                ax.set_xlabel(textwrap.shorten(src.meta.at[ids[i], "name"], 40), fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default="resnet50_376tags")
    ap.add_argument("--split", default="test", choices=["test", "artist_test"])
    ap.add_argument("--n-errors", type=int, default=20, help="images in each confident-error figure")
    ap.add_argument("--audit", type=int, default=50, help="false positives in the missing-label audit sheet")
    ap.add_argument("--gradcam-tags", nargs="*", default=["sword", "fire", "tail", "solo", "oil paint"])
    ap.add_argument("--no-gradcam", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    ckpt, vocab, scores = load_run(args.run)
    figs = OUTPUTS / "figures" / args.run
    figs.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    sfx = "" if args.split == "test" else f"_{args.split}"
    pd.set_option("display.width", 200)

    # 1. every method side by side
    comp = comparison_table(len(vocab))
    comp.to_csv(RESULTS / f"comparison_{len(vocab)}tags.csv")
    print(f"All methods, {len(vocab)} tags:\n{comp[[c for c in comp if 'macro' not in c]].to_string()}\n")

    # 2. per-tag analysis
    thresholds = tune_thresholds(scores["val_probs"], scores["val_labels"])
    tags = tag_table(vocab, scores, thresholds)
    tags.round(4).to_csv(RESULTS / f"tag_analysis_{args.run}.csv", index=False)
    s = args.split
    cats = (tags.groupby("category")
            .agg(n_tags=("tag", "size"), mean_train_count=("train_count", "mean"),
                 **{f"{sp}_mAP": (f"{sp}_ap", "mean") for sp in ("test", "artist_test")})
            .sort_values("test_mAP", ascending=False).round(3))
    cats.to_csv(RESULTS / f"category_summary_{args.run}.csv")
    print(f"mAP by tag category:\n{cats.to_string()}\n")
    rho = plot_ap_vs_frequency(tags, s, figs / f"ap_vs_frequency{sfx}.png")
    plot_best_worst(tags, s, figs / f"best_worst_tags{sfx}.png")
    ranked = tags.sort_values(f"{s}_ap", ascending=False)
    cols = ["tag", "category", "train_count", f"{s}_ap", f"{s}_f1"]
    print(f"Spearman correlation of {s} AP with training frequency: {rho:.2f}")
    print(f"Best 15 tags:\n{ranked[cols].head(15).round(3).to_string(index=False)}\n")
    print(f"Worst 15 tags:\n{ranked[cols].tail(15).round(3).to_string(index=False)}\n")

    # 3. confident errors and the missing-label audit sheet
    ids, probs, y = scores[f"{s}_ids"], scores[f"{s}_probs"], scores[f"{s}_labels"]
    src = ImageSource(s, vocab)
    assert list(ids) == src.ds.ids
    train_count = tags.train_count.to_numpy()
    fp = error_table(confident_errors(probs, y, "fp", max(args.audit, args.n_errors)), "fp",
                     ids, probs, y, vocab, thresholds, train_count, src)
    fn = error_table(confident_errors(probs, y, "fn", args.n_errors), "fn",
                     ids, probs, y, vocab, thresholds, train_count, src)
    audit_path = RESULTS / f"audit_false_positives_{args.run}{sfx}.csv"
    if audit_path.exists():  # keep verdicts already filled in by hand
        old = pd.read_csv(audit_path, keep_default_na=False).set_index(["illustration_id", "tag"])
        for col in ("verdict", "note"):
            if col in old:
                fp[col] = [old[col].get((r.illustration_id, r.tag), "") for r in fp.itertuples()]
    fp.head(args.audit).to_csv(audit_path, index=False)
    plot_errors(fp.head(args.n_errors), "fp", src, figs / f"confident_false_positives{sfx}.png",
                title="Most confident false positives (tag predicted, but not in the labels)")
    plot_errors(fn, "fn", src, figs / f"confident_false_negatives{sfx}.png",
                title="Most confident false negatives (tag in the labels, but predicted absent)")
    for page, start in enumerate(range(0, args.audit, 25), 1):
        plot_errors(fp.iloc[start:start + 25], "fp", src, figs / f"audit_false_positives{sfx}_{page}.png",
                    title=f"Missing-label audit, items {start + 1}-{min(start + 25, args.audit)}")
    show = ["rank", "tag", "prob", "card", "labelled_tags"]
    print(f"Most confident false positives:\n{fp[show].head(args.n_errors).to_string(index=False, max_colwidth=60)}\n")
    show = ["rank", "tag", "prob", "card", "top_predictions"]
    print(f"Most confident false negatives:\n{fn[show].to_string(index=False, max_colwidth=60)}\n")

    # 4. qualitative grid
    plot_prediction_grid(ids, probs, y, vocab, thresholds, src, figs / f"predictions_grid{sfx}.png", seed=args.seed)

    # 5. Grad-CAM
    if not args.no_gradcam:
        gradcam_figure(ckpt, vocab, ids, probs, y, src, args.gradcam_tags, figs / f"gradcam{sfx}.png")

    print(f"Wrote tables to {RESULTS} and figures to {figs}")
    print(f"Fill in the `verdict` column of {audit_path.name} (e.g. correct / wrong / unsure) for the audit.")


if __name__ == "__main__":
    main()
