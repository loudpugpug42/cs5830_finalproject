"""Multi-label evaluation metrics shared by baselines, training and evaluation.

Thin wrappers around scikit-learn, so that every script computes the metrics
the same way. All functions take
  scores  float array (n_images, n_tags): higher = more likely tagged
          (probabilities or logits; only the ordering matters except for thresholds)
  y       0/1 array (n_images, n_tags): ground-truth tags

Headline metric is mAP: the mean over tags of average precision (area under
each tag's precision-recall curve). It needs no threshold and is not fooled by
class imbalance: a constant score gives AP = the tag's prevalence.

F1 needs a decision threshold per tag. Tune them on the validation set with
`tune_thresholds` and apply the same thresholds to the test sets.

Tags with no positives in the evaluated set (possible in the small
artist_test split) are left out of mAP and macro-F1. scikit-learn would score
them as 0 and pull the means down for reasons unrelated to the model.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, f1_score, precision_recall_curve, precision_score, recall_score


def average_precision(scores: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Per-tag AP; NaN for tags with no positives."""
    y = np.asarray(y)
    has_pos = y.sum(0) > 0
    ap = np.full(y.shape[1], np.nan)
    ap[has_pos] = average_precision_score(y[:, has_pos], np.asarray(scores)[:, has_pos], average=None)
    return ap


def tune_thresholds(scores: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Per-tag threshold that maximises F1 on (scores, y). Predict tag if score >= threshold.

    Tags with no positives get +inf (never predicted).
    """
    scores, y = np.asarray(scores), np.asarray(y)
    thr = np.full(y.shape[1], np.inf)
    for j in np.flatnonzero(y.sum(0) > 0):
        precision, recall, cut = precision_recall_curve(y[:, j], scores[:, j])
        # the last (precision, recall) pair has no threshold: it is the "predict nothing" point
        with np.errstate(invalid="ignore", divide="ignore"):
            f1 = np.nan_to_num(2 * precision[:-1] * recall[:-1] / (precision[:-1] + recall[:-1]))
        thr[j] = cut[np.argmax(f1)]
    return thr


def f1_scores(scores: np.ndarray, y: np.ndarray, thresholds: np.ndarray) -> dict:
    y = np.asarray(y)
    pred = (np.asarray(scores) >= thresholds[None, :]).astype(int)
    per_tag = f1_score(y, pred, average=None, zero_division=0)
    has_pos = y.sum(0) > 0
    return {
        "macro_f1": float(per_tag[has_pos].mean()),
        "micro_f1": float(f1_score(y, pred, average="micro", zero_division=0)),
        "micro_precision": float(precision_score(y, pred, average="micro", zero_division=0)),
        "micro_recall": float(recall_score(y, pred, average="micro", zero_division=0)),
        "per_tag_f1": per_tag,
    }


def precision_recall_at_k(scores: np.ndarray, y: np.ndarray, k: int = 5) -> tuple[float, float]:
    """Mean over images of precision and recall of each image's top-k tags.

    (scikit-learn has no multi-label precision@k: `top_k_accuracy_score` is
    for single-label, multi-class problems.)
    """
    y = np.asarray(y).astype(bool)
    topk = np.argpartition(-np.asarray(scores), k - 1, axis=1)[:, :k]
    hits = np.take_along_axis(y, topk, axis=1).sum(1)
    n_true = y.sum(1)
    keep = n_true > 0
    return float((hits[keep] / k).mean()), float((hits[keep] / n_true[keep]).mean())


def evaluate(scores: np.ndarray, y: np.ndarray, thresholds: np.ndarray | None = None, k: int = 5) -> dict:
    """All headline metrics. Thresholds: from `tune_thresholds` on validation data.

    Returns scalars plus per-tag arrays under 'per_tag_ap' and 'per_tag_f1'.
    """
    ap = average_precision(scores, y)
    p_k, r_k = precision_recall_at_k(scores, y, k)
    out = {"mAP": float(np.nanmean(ap)), f"P@{k}": p_k, f"R@{k}": r_k, "per_tag_ap": ap}
    if thresholds is not None:
        out.update(f1_scores(scores, y, thresholds))
    return out


SCALAR_KEYS = ["mAP", "macro_f1", "micro_f1", "micro_precision", "micro_recall", "P@5", "R@5"]


def summary(metrics: dict) -> dict:
    """Only the scalar metrics, for tables and logs."""
    return {k: metrics[k] for k in SCALAR_KEYS if k in metrics}
