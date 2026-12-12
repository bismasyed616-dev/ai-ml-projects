"""Evaluation metrics implemented from scratch (numpy/scipy only) and unit-tested in tests/test_metrics.py."""
import numpy as np
from scipy.stats import rankdata


def roc_auc(y, p) -> float:
    """AUC via the Mann-Whitney U statistic (ties get average rank)."""
    y, p = np.asarray(y), np.asarray(p)
    n_pos, n_neg = int((y == 1).sum()), int((y == 0).sum())
    ranks = rankdata(p)
    return float((ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def average_precision(y, p) -> float:
    y, p = np.asarray(y), np.asarray(p)
    order = np.argsort(-p, kind="stable")
    y_sorted = y[order]
    tp = np.cumsum(y_sorted)
    precision = tp / np.arange(1, len(y) + 1)
    return float((precision * y_sorted).sum() / y.sum())


def brier(y, p) -> float:
    return float(np.mean((np.asarray(p) - np.asarray(y)) ** 2))


def precision_recall(y, pred):
    y, pred = np.asarray(y), np.asarray(pred)
    tp = int(((pred == 1) & (y == 1)).sum())
    prec = tp / max(int((pred == 1).sum()), 1)
    rec = tp / max(int((y == 1).sum()), 1)
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return prec, rec, f1


def calibration_bins(y, p, n_bins=10):
    y, p = np.asarray(y), np.asarray(p)
    edges = np.quantile(p, np.linspace(0, 1, n_bins + 1))
    idx = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, n_bins - 1)
    mean_pred = np.array([p[idx == b].mean() for b in range(n_bins) if (idx == b).any()])
    frac_pos = np.array([y[idx == b].mean() for b in range(n_bins) if (idx == b).any()])
    return frac_pos, mean_pred


def stratified_split(y, test_size, seed):
    rng = np.random.default_rng(seed)
    test_idx = []
    for cls in np.unique(y):
        idx = rng.permutation(np.where(y == cls)[0])
        test_idx.append(idx[: int(round(len(idx) * test_size))])
    test_idx = np.sort(np.concatenate(test_idx))
    train_idx = np.setdiff1d(np.arange(len(y)), test_idx)
    return train_idx, test_idx


def permutation_importance(predict, X, y, metric, n_repeats=5, seed=0):
    rng = np.random.default_rng(seed)
    base = metric(y, predict(X))
    out = {}
    for col in X.columns:
        drops = []
        for _ in range(n_repeats):
            Xp = X.copy()
            Xp[col] = rng.permutation(Xp[col].to_numpy())
            drops.append(base - metric(y, predict(Xp)))
        out[col] = float(np.mean(drops))
    return out
