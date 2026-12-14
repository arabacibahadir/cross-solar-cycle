"""Forecast verification scores and HARP-level bootstrap confidence intervals (numpy only apart from sklearn AUCs).

Every function returns NaN instead of raising or warning on degenerate input (no positives, no negatives, empty
sets, zero denominators), so a bootstrap resample or a rare-event subset never aborts an evaluation.
"""
from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

MAX_THRESHOLD_CANDIDATES = 2000


def _binary(a) -> np.ndarray:
    return np.asarray(a).astype(bool).ravel()


def _ratio(num: float, den: float) -> float:
    return float(num / den) if den > 0 else float("nan")


def confusion(y, yhat) -> tuple[int, int, int, int]:
    """Return (tp, fn, fp, tn) for labels `y` and hard predictions `yhat`."""
    y, yhat = _binary(y), _binary(yhat)
    tp = int(np.sum(y & yhat))
    fn = int(np.sum(y & ~yhat))
    fp = int(np.sum(~y & yhat))
    tn = int(np.sum(~y & ~yhat))
    return tp, fn, fp, tn


def tss(y, yhat) -> float:
    """True skill statistic: recall minus false-alarm rate. NaN without both classes."""
    tp, fn, fp, tn = confusion(y, yhat)
    if tp + fn == 0 or fp + tn == 0:
        return float("nan")
    return tp / (tp + fn) - fp / (fp + tn)


def hss(y, yhat) -> float:
    """Heidke skill score, 2(tp*tn - fn*fp) / ((tp+fn)(fn+tn) + (tp+fp)(fp+tn))."""
    tp, fn, fp, tn = confusion(y, yhat)
    return _ratio(2.0 * (tp * tn - fn * fp), (tp + fn) * (fn + tn) + (tp + fp) * (fp + tn))


def f1(y, yhat) -> float:
    tp, fn, fp, _ = confusion(y, yhat)
    return _ratio(2.0 * tp, 2 * tp + fp + fn)


def brier_skill_score(y, p) -> float:
    """1 - BS / BS_ref, where the reference forecast is the evaluated set's own base rate."""
    y = _binary(y).astype(np.float64)
    p = np.asarray(p, dtype=np.float64).ravel()
    if y.size == 0:
        return float("nan")
    base_rate = y.mean()
    reference = base_rate * (1.0 - base_rate)
    if reference == 0:
        return float("nan")
    return float(1.0 - np.mean((p - y) ** 2) / reference)


def best_tss_threshold(y, p) -> float:
    """Threshold maximising TSS for the rule `p >= t`; ties go to the smallest threshold. NaN without both classes.

    Candidates are the unique values of `p`, or 2,000 quantiles of `p` when there are more unique values.
    """
    y = _binary(y)
    p = np.asarray(p, dtype=np.float64).ravel()
    n_pos = int(y.sum())
    n_neg = int(y.size - n_pos)
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    candidates = np.unique(p)
    if candidates.size > MAX_THRESHOLD_CANDIDATES:
        candidates = np.unique(np.quantile(p, np.linspace(0.0, 1.0, MAX_THRESHOLD_CANDIDATES)))
    pos, neg = np.sort(p[y]), np.sort(p[~y])
    tp = n_pos - np.searchsorted(pos, candidates, side="left").astype(np.int64)  # positives with p >= t
    fp = n_neg - np.searchsorted(neg, candidates, side="left").astype(np.int64)
    # TSS * n_pos * n_neg in exact integers, so exactly tied thresholds resolve to the smallest one.
    return float(candidates[np.argmax(tp * n_neg - fp * n_pos)])


def _auc(score_fn: Callable, y: np.ndarray, p: np.ndarray) -> float:
    if y.min() == y.max():
        return float("nan")
    return float(score_fn(y, p))


def binary_metrics(y, p, threshold: float) -> dict:
    """All scores at a frozen threshold plus threshold-free scores; keys tss, hss, f1, pr_auc, roc_auc, bss, base_rate, n."""
    y = _binary(y)
    p = np.asarray(p, dtype=np.float64).ravel()
    yhat = p >= threshold
    empty = y.size == 0
    return {
        "tss": tss(y, yhat),
        "hss": hss(y, yhat),
        "f1": f1(y, yhat),
        "pr_auc": float("nan") if empty else _auc(average_precision_score, y, p),
        "roc_auc": float("nan") if empty else _auc(roc_auc_score, y, p),
        "bss": brier_skill_score(y, p),
        "base_rate": float("nan") if empty else float(y.mean()),
        "n": int(y.size),
    }


def reliability(y, p, bins: int = 10) -> pd.DataFrame:
    """Reliability table over equal-width probability bins on [0, 1]; empty bins are omitted."""
    y = _binary(y).astype(np.float64)
    p = np.asarray(p, dtype=np.float64).ravel()
    index = np.minimum((p * bins).astype(np.int64), bins - 1).clip(0)
    n = np.bincount(index, minlength=bins)
    sum_p = np.bincount(index, weights=p, minlength=bins)
    sum_y = np.bincount(index, weights=y, minlength=bins)
    keep = n > 0
    edges = np.linspace(0.0, 1.0, bins + 1)
    return pd.DataFrame({
        "bin_low": edges[:-1][keep],
        "bin_high": edges[1:][keep],
        "mean_p": sum_p[keep] / n[keep],
        "frac_pos": sum_y[keep] / n[keep],
        "n": n[keep],
    })


def harp_bootstrap(
    harps: np.ndarray, stat: Callable[[np.ndarray], float], n: int = 1000, seed: int = 0
) -> tuple[float, float]:
    """95 % percentile CI of `stat` over `n` resamples of whole HARPs (never of single rows).

    `stat` receives the row indices of a resample: the concatenated rows of each drawn HARP, duplicates kept.
    NaN statistics are dropped; (nan, nan) is returned when none remain.
    """
    harps = np.asarray(harps).ravel()
    unique, inverse = np.unique(harps, return_inverse=True)
    if unique.size == 0:
        return float("nan"), float("nan")
    order = np.argsort(inverse, kind="stable")
    groups = np.split(order, np.cumsum(np.bincount(inverse))[:-1])
    rng = np.random.default_rng(seed)
    values = np.empty(n)
    for i in range(n):
        drawn = rng.integers(0, unique.size, unique.size)
        values[i] = stat(np.concatenate([groups[k] for k in drawn]))
    values = values[~np.isnan(values)]
    if values.size == 0:
        return float("nan"), float("nan")
    lo, hi = np.percentile(values, [2.5, 97.5])
    return float(lo), float(hi)
