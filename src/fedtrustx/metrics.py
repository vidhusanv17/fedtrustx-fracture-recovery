"""Evaluation measures. Plain NumPy, no scikit-learn needed."""
from __future__ import annotations

import numpy as np


def roc_auc(y_true, score):
    """Area under the ROC curve from ranks; ties get the average rank."""
    y = np.asarray(y_true).astype(bool)
    s = np.asarray(score, dtype=np.float64)
    n_pos, n_neg = int(y.sum()), int((~y).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s), dtype=np.float64)
    ranks[order] = np.arange(1, len(s) + 1)
    _, inverse, counts = np.unique(s, return_inverse=True, return_counts=True)
    sums = np.bincount(inverse, weights=ranks)
    ranks = (sums / counts)[inverse]
    return float((ranks[y].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def binary_metrics(y_true, prob, threshold=0.5):
    """Accuracy, precision, recall, F1 and the share of positives that were missed."""
    y = np.asarray(y_true).astype(bool)
    pred = np.asarray(prob) >= threshold
    tp = int((pred & y).sum())
    fp = int((pred & ~y).sum())
    fn = int((~pred & y).sum())
    tn = int((~pred & ~y).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "accuracy": (tp + tn) / max(len(y), 1),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "miss_rate": fn / (tp + fn) if tp + fn else float("nan"),
        "auc": roc_auc(y, prob),
    }


def regression_metrics(y_true, y_pred):
    """MAE, RMSE, MAPE (percent) and R squared."""
    y = np.asarray(y_true, dtype=np.float64)
    p = np.asarray(y_pred, dtype=np.float64)
    err = p - y
    ss_res = float((err ** 2).sum())
    ss_tot = float(((y - y.mean()) ** 2).sum())
    return {
        "mae": float(np.abs(err).mean()),
        "rmse": float(np.sqrt((err ** 2).mean())),
        "mape": float((np.abs(err) / np.maximum(np.abs(y), 1e-8)).mean() * 100.0),
        "r2": 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan"),
    }


def kendall_tau(a, b):
    """Kendall tau-b rank correlation between two score vectors."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.shape != b.shape or a.ndim != 1:
        raise ValueError("kendall_tau needs two vectors of the same length")
    if len(a) < 2:
        return float("nan")
    upper = np.triu_indices(len(a), 1)
    x = np.sign(a[:, None] - a[None, :])[upper]
    y = np.sign(b[:, None] - b[None, :])[upper]
    denom = np.sqrt(float((x != 0).sum()) * float((y != 0).sum()))
    return float((x * y).sum() / denom) if denom > 0 else float("nan")


def quarantine_metrics(quarantined, faulty, all_clients):
    """How well a quarantine set matches the truly faulty clients."""
    q, f, everyone = set(quarantined), set(faulty), set(all_clients)
    honest = everyone - f
    hits = len(q & f)
    return {
        "precision": hits / len(q) if q else float("nan"),
        "recall": hits / len(f) if f else float("nan"),
        "honest_quarantined_rate": len(q & honest) / len(honest) if honest else float("nan"),
    }


def rounds_to_quarantine(audit, faulty):
    """First round in which each faulty client was quarantined (None if never)."""
    first = {c: None for c in faulty}
    for row in audit:
        c = row["client"]
        if c in first and first[c] is None and row.get("quarantined") and not row.get("skipped"):
            first[c] = row["round"]
    return first


def weight_share(audit, num_examples):
    """Mean aggregation weight of each client next to its share of samples."""
    totals, counts = {}, {}
    for row in audit:
        if row.get("skipped"):
            continue
        c = row["client"]
        totals[c] = totals.get(c, 0.0) + row["weight"]
        counts[c] = counts.get(c, 0) + 1
    n_total = float(sum(num_examples.values()))
    return {c: {"weight_share": totals[c] / counts[c], "sample_share": num_examples[c] / n_total}
            for c in totals}
