"""Model evaluation, leakage-free splitting, Confusion Matrix, ROC-AUC, and K-Fold CV."""

from __future__ import annotations

import random
from typing import Any


def train_val_test_split(
    n: int,
    train_frac: float = 0.6,
    val_frac: float = 0.2,
    seed: int = 42,
) -> dict[str, list[int]]:
    """Disjoint randomized split producing train, val, and holdout test index lists."""
    idxs = list(range(n))
    random.Random(seed).shuffle(idxs)
    t_end = int(n * train_frac)
    v_end = t_end + int(n * val_frac)
    return {"train": idxs[:t_end], "val": idxs[t_end:v_end], "test": idxs[v_end:]}


def kfold_indices(n: int, k: int = 5) -> list[tuple[list[int], list[int]]]:
    """Generate K disjoint (train_indices, val_indices) cross-validation folds."""
    folds: list[tuple[list[int], list[int]]] = []
    fold_size = n // k
    for f in range(k):
        start = f * fold_size
        end = n if f == k - 1 else (f + 1) * fold_size
        val_idx = list(range(start, end))
        train_idx = [i for i in range(n) if i < start or i >= end]
        folds.append((train_idx, val_idx))
    return folds


def confusion_matrix_metrics(y_true: list[int], y_pred: list[int]) -> dict[str, Any]:
    """Compute TP, FP, TN, FN alongside Accuracy, Precision, Recall, and F1."""
    tp = sum(1 for yt, yp in zip(y_true, y_pred, strict=True) if yt == 1 and yp == 1)
    fp = sum(1 for yt, yp in zip(y_true, y_pred, strict=True) if yt == 0 and yp == 1)
    tn = sum(1 for yt, yp in zip(y_true, y_pred, strict=True) if yt == 0 and yp == 0)
    fn = sum(1 for yt, yp in zip(y_true, y_pred, strict=True) if yt == 1 and yp == 0)
    total = tp + fp + tn + fn
    acc = (tp + tn) / total if total else 0.0
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * prec * rec) / (prec + rec) if (prec + rec) else 0.0
    return {
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "accuracy": round(acc, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
    }


def roc_auc_curve(y_true: list[int], y_score: list[float]) -> dict[str, Any]:
    """Compute trapezoidal ROC-AUC and (FPR, TPR) curve points across score thresholds."""
    thresholds = sorted({1.1, *y_score, -0.1}, reverse=True)
    pos = sum(y_true)
    neg = len(y_true) - pos
    points: list[tuple[float, float]] = []
    for thr in thresholds:
        pred = [1 if s >= thr else 0 for s in y_score]
        tp = sum(1 for yt, yp in zip(y_true, pred, strict=True) if yt == 1 and yp == 1)
        fp = sum(1 for yt, yp in zip(y_true, pred, strict=True) if yt == 0 and yp == 1)
        fpr = fp / neg if neg else 0.0
        tpr = tp / pos if pos else 0.0
        points.append((fpr, tpr))
    points.sort()
    auc = 0.0
    for i in range(1, len(points)):
        x0, y0 = points[i - 1]
        x1, y1 = points[i]
        auc += (x1 - x0) * (y0 + y1) / 2.0
    return {"auc": round(auc, 4), "points": points}
