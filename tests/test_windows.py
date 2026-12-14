import numpy as np
import pandas as pd
import pytest

from mtfsolarnet.windows import build_windows, harp_folds, targets


def _meta(harps, hours):
    return pd.DataFrame({"harpnum": harps, "t_rec": [f"2011.02.15_{h:02d}:00:00_TAI" for h in hours],
                         "label_rank": [0] * len(harps)})


def _meta_t(harps, t_recs):
    return pd.DataFrame({"harpnum": harps, "t_rec": t_recs, "label_rank": [0] * len(harps)})


def test_full_window_indexes_previous_hours():
    w = build_windows(_meta([1] * 12, range(12)), length=12, min_valid=6)
    assert w.shape == (7, 12)                       # anchors at hours 5..11
    assert w[-1].tolist() == list(range(12)) and w[0].tolist() == [-1] * 6 + list(range(6))
    assert w.dtype == np.int64


def test_gap_slots_are_minus_one_and_short_windows_dropped():
    meta = _meta([1] * 8, [0, 1, 2, 3, 4, 5, 9, 10])
    w = build_windows(meta, length=12, min_valid=6)
    anchors = w[:, -1].tolist()
    assert anchors == [5, 6, 7]                     # hours 5, 9 and 10 have 6, 7 and 8 valid slots
    assert w[1].tolist() == [-1, -1, 0, 1, 2, 3, 4, 5, -1, -1, -1, 6]   # anchor hour 9: hours -2, -1, 6, 7, 8 missing


def test_windows_never_cross_harps():
    w = build_windows(_meta([1] * 6 + [2] * 6, list(range(6)) * 2), length=12, min_valid=6)
    assert w.shape == (2, 12) and set(w[1][w[1] >= 0]) == set(range(6, 12))


def test_times_are_rounded_to_the_nearest_hour():
    t_recs = ["2011.02.15_00:10:00_TAI", "2011.02.15_00:59:00_TAI", "2011.02.15_02:20:00_TAI"]   # hours 0, 1, 2
    w = build_windows(_meta_t([1] * 3, t_recs), length=3, min_valid=3)
    assert w.tolist() == [[0, 1, 2]]


def test_duplicate_hour_keeps_first_row_and_is_not_an_anchor():
    t_recs = ["2011.02.15_00:00:00_TAI", "2011.02.15_01:10:00_TAI", "2011.02.15_00:50:00_TAI",
              "2011.02.15_02:00:00_TAI"]            # rows 1 and 2 both round to hour 1
    w = build_windows(_meta_t([1] * 4, t_recs), length=3, min_valid=2)
    assert w.tolist() == [[-1, 0, 1], [0, 1, 3]]    # row 2 is neither a slot nor an anchor


def test_anchor_order_is_meta_order_and_meta_need_not_be_sorted():
    meta = _meta([2, 1, 2, 1], [1, 1, 0, 0])        # HARP 2 hours 1, 0; HARP 1 hours 1, 0
    w = build_windows(meta, length=2, min_valid=1)
    assert w[:, -1].tolist() == [0, 1, 2, 3]
    assert w.tolist() == [[2, 0], [3, 1], [-1, 2], [-1, 3]]


def test_windows_span_midnight_and_month_boundaries():
    t_recs = ["2011.02.28_23:00:00_TAI", "2011.03.01_00:00:00_TAI"]
    assert build_windows(_meta_t([1, 1], t_recs), length=2, min_valid=2).tolist() == [[0, 1]]


def test_empty_or_too_short_meta_gives_empty_windows():
    empty = pd.DataFrame({"harpnum": [], "t_rec": [], "label_rank": []})
    w = build_windows(empty, length=12, min_valid=6)
    assert w.shape == (0, 12) and w.dtype == np.int64
    assert build_windows(_meta([1] * 3, range(3)), length=12, min_valid=6).shape == (0, 12)


def test_targets_per_task():
    meta = pd.DataFrame({"label_rank": [0, 1, 2, 3]})
    rows = np.arange(4)
    assert targets(meta, rows, "m1").tolist() == [0, 0, 1, 1]
    assert targets(meta, rows, "c1").tolist() == [0, 1, 1, 1]
    assert targets(meta, rows, "class4").tolist() == [0, 1, 2, 3]


def test_targets_dtypes_row_selection_and_unknown_task():
    meta = pd.DataFrame({"label_rank": [0, 1, 2, 3]})
    rows = np.array([3, 0, 2])
    assert targets(meta, rows, "m1").dtype == np.float32 and targets(meta, rows, "m1").tolist() == [1, 0, 1]
    assert targets(meta, rows, "c1").dtype == np.float32
    assert targets(meta, rows, "class4").dtype == np.int64 and targets(meta, rows, "class4").tolist() == [3, 0, 2]
    with pytest.raises(ValueError, match="unknown task"):
        targets(meta, rows, "x9")


def test_folds_are_harp_level_and_balanced():
    folds = harp_folds(np.repeat(np.arange(23), 3), k=5)
    assert set(folds) == set(range(23)) and sorted(np.bincount(list(folds.values()))) == [4, 4, 5, 5, 5]


def test_folds_are_deterministic_seeded_and_python_ints():
    harps = np.repeat(np.arange(40), 2)
    a, b = harp_folds(harps), harp_folds(harps[::-1])
    assert a == b and a != harp_folds(harps, seed=1)
    assert all(type(h) is int and type(f) is int for h, f in a.items())
    assert set(a.values()) == set(range(5))
