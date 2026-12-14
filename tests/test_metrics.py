import numpy as np
import pytest

from mtfsolarnet.metrics import (
    best_tss_threshold,
    binary_metrics,
    brier_skill_score,
    confusion,
    f1,
    harp_bootstrap,
    hss,
    reliability,
    tss,
)


def test_tss_hss_known_confusion():
    y = np.array([1] * 10 + [0] * 90); yhat = np.array([1] * 8 + [0] * 2 + [1] * 10 + [0] * 80)
    assert tss(y, yhat) == pytest.approx(0.8 - 10 / 90)
    assert hss(y, yhat) == pytest.approx(1240 / 2440)


def test_perfect_and_constant_predictors():
    y = np.array([0, 0, 1, 1])
    assert tss(y, y) == 1.0 and hss(y, y) == 1.0 and tss(y, np.ones(4, int)) == 0.0


def test_confusion_order():
    y = np.array([1, 1, 0, 0, 0]); yhat = np.array([1, 0, 1, 0, 0])
    assert confusion(y, yhat) == (1, 1, 1, 2)


def test_f1_known_value():
    y = np.array([1] * 10 + [0] * 90); yhat = np.array([1] * 8 + [0] * 2 + [1] * 10 + [0] * 80)
    assert f1(y, yhat) == pytest.approx(2 * 8 / (2 * 8 + 10 + 2))
    assert np.isnan(f1(np.zeros(4, int), np.zeros(4, int)))


def test_degenerate_scores_are_nan_without_warnings():
    z = np.zeros(5, int)
    assert np.isnan(tss(z, z)) and np.isnan(hss(z, z)) and np.isnan(tss(np.ones(5, int), np.ones(5, int)))
    assert np.isnan(tss(np.array([], int), np.array([], int)))


def test_best_threshold_separates_classes():
    y = np.array([0, 0, 0, 1, 1]); p = np.array([0.1, 0.2, 0.3, 0.7, 0.9])
    t = best_tss_threshold(y, p)
    assert 0.3 < t <= 0.7 and tss(y, (p >= t).astype(int)) == 1.0


def test_best_threshold_is_python_float_with_smallest_tie():
    y = np.array([0, 0, 1, 1]); p = np.array([0.1, 0.2, 0.8, 0.9])
    t = best_tss_threshold(y, p)
    assert type(t) is float and t == pytest.approx(0.8)


def test_best_threshold_quantile_search_for_many_unique_values():
    rng = np.random.default_rng(0)
    p = rng.random(10_000); y = (p + 0.3 * rng.standard_normal(10_000) > 0.7).astype(int)
    t = best_tss_threshold(y, p)
    assert 0.4 < t < 0.9 and tss(y, (p >= t).astype(int)) > 0.3


def test_best_threshold_exact_tie_picks_smallest_threshold():
    # n_pos=10, n_neg=30: t=0.9 gives tp=5, fp=0; t=0.5 gives tp=8, fp=9. Both have TSS 1/2 exactly,
    # so the smaller threshold must win.
    p = np.array([0.9] * 5 + [0.5] * 3 + [0.1] * 2 + [0.5] * 9 + [0.1] * 21)
    y = np.array([1] * 10 + [0] * 30)
    assert best_tss_threshold(y, p) == 0.5


def test_best_threshold_degenerate_inputs():
    assert np.isnan(best_tss_threshold(np.zeros(5, int), np.linspace(0, 1, 5)))
    assert np.isnan(best_tss_threshold(np.array([], int), np.array([])))


def test_metrics_without_positives_are_nan():
    m = binary_metrics(np.zeros(10, int), np.linspace(0, 1, 10), 0.5)
    assert np.isnan(m["tss"]) and np.isnan(m["roc_auc"]) and np.isnan(m["pr_auc"])
    # With false positives but no positives, HSS and F1 are defined and equal 0.0 (not NaN).
    assert m["hss"] == 0.0 and m["f1"] == 0.0 and m["base_rate"] == 0.0


def test_binary_metrics_keys_and_values():
    y = np.array([0, 0, 0, 1, 1]); p = np.array([0.1, 0.2, 0.3, 0.7, 0.9])
    m = binary_metrics(y, p, 0.5)
    assert set(m) == {"tss", "hss", "f1", "pr_auc", "roc_auc", "bss", "base_rate", "n"}
    assert m["n"] == 5 and m["base_rate"] == pytest.approx(0.4)
    assert m["tss"] == 1.0 and m["roc_auc"] == 1.0 and m["pr_auc"] == 1.0
    bs = np.mean((p - y) ** 2)
    assert m["bss"] == pytest.approx(1 - bs / (0.4 * 0.6))


def test_binary_metrics_empty_input_does_not_raise():
    m = binary_metrics(np.array([], int), np.array([]), 0.5)
    assert m["n"] == 0 and np.isnan(m["tss"]) and np.isnan(m["bss"]) and np.isnan(m["base_rate"])


def test_bss_of_climatology_is_zero():
    y = np.array([0, 0, 0, 1]); assert brier_skill_score(y, np.full(4, 0.25)) == pytest.approx(0.0)


def test_bss_nan_for_single_class():
    assert np.isnan(brier_skill_score(np.zeros(4, int), np.full(4, 0.1)))


def test_reliability_bins():
    y = np.array([0, 0, 1, 1, 1]); p = np.array([0.05, 0.15, 0.55, 0.95, 1.0])
    r = reliability(y, p, bins=10)
    assert list(r.columns) == ["bin_low", "bin_high", "mean_p", "frac_pos", "n"]
    assert r["n"].sum() == 5 and (r["n"] > 0).all()
    last = r.iloc[-1]
    assert last["bin_high"] == pytest.approx(1.0) and last["n"] == 2 and last["frac_pos"] == 1.0
    assert len(r) == 4


def test_reliability_empty_input():
    assert len(reliability(np.array([], int), np.array([]))) == 0


def test_bootstrap_resamples_harps_not_rows():
    harps = np.array([1] * 99 + [2]); seen = []
    harp_bootstrap(harps, lambda idx: seen.append(len(np.unique(harps[idx]))) or 0.0, n=50)
    assert set(seen) <= {1, 2}


def test_bootstrap_ignores_nan_resamples():
    lo, hi = harp_bootstrap(np.arange(10), lambda idx: np.nan if 0 in idx else 1.0, n=200)
    assert lo == hi == 1.0


def test_bootstrap_all_nan_returns_nan_pair():
    lo, hi = harp_bootstrap(np.arange(5), lambda idx: np.nan, n=20)
    assert np.isnan(lo) and np.isnan(hi)


def test_bootstrap_is_deterministic_and_keeps_duplicate_rows():
    harps = np.repeat(np.arange(6), 3)
    values = np.arange(18, dtype=float)
    stat = lambda idx: float(values[idx].mean())  # noqa: E731
    assert harp_bootstrap(harps, stat, n=100, seed=3) == harp_bootstrap(harps, stat, n=100, seed=3)
    sizes = []
    harp_bootstrap(harps, lambda idx: sizes.append(len(idx)) or 0.0, n=20)
    assert all(s % 3 == 0 for s in sizes)


def test_bootstrap_resamples_whole_harps_with_unequal_sizes():
    harps = np.repeat(np.arange(5), [1, 2, 3, 5, 8])
    sizes = dict(zip(*np.unique(harps, return_counts=True)))
    resamples = []
    harp_bootstrap(harps, lambda idx: resamples.append(idx.copy()) or 0.0, n=200)
    assert len(resamples) == 200
    for idx in resamples:
        rows_per_harp = {h: np.bincount(idx, minlength=len(harps))[harps == h] for h in sizes}
        for h, counts in rows_per_harp.items():
            assert (counts == counts[0]).all(), "rows of one HARP must be drawn together"
        assert len(idx) == sum(sizes[h] * rows_per_harp[h][0] for h in sizes)
    assert len({len(idx) for idx in resamples}) > 1  # the resample length varies with the draw
