"""Sample index for the trainer: 12 h windows over a packed split, task targets and HARP-grouped CV folds.

A sample is an anchor record plus the `length` hourly slots ending at it. Slots are looked up by integer hour, so a
window never crosses a HARP and a missing hour is a -1 slot.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from mtfsolarnet.jsoc import t_rec_to_datetime

TASKS = ("m1", "c1", "class4")
_NS_PER_HOUR = 3_600_000_000_000


def _hour_numbers(t_recs: pd.Series) -> np.ndarray:
    """Whole hours since the Unix epoch of each record time, rounded to the nearest hour."""
    stamps = pd.DatetimeIndex([t_rec_to_datetime(t) for t in t_recs]).round("h")
    return stamps.as_unit("ns").asi8 // _NS_PER_HOUR


def _harp_windows(rows: np.ndarray, hours: np.ndarray, length: int, min_valid: int) -> np.ndarray:
    """Windows of one HARP. `rows` are its meta row indices in meta order, `hours` their rounded hour numbers."""
    unique_hours, first = np.unique(hours, return_index=True)    # sorted hours; first occurrence wins a duplicate
    slot_rows = rows[first]
    start = unique_hours[0]
    lookup = np.full(unique_hours[-1] - start + 1, -1, dtype=np.int64)
    lookup[unique_hours - start] = slot_rows
    offsets = (unique_hours - start)[:, None] + np.arange(1 - length, 1)[None, :]
    inside = offsets >= 0                                        # the lookup's upper end is the anchor itself
    windows = np.where(inside, lookup[np.where(inside, offsets, 0)], -1)
    return windows[(windows >= 0).sum(axis=1) >= min_valid]


def build_windows(meta: pd.DataFrame, length: int = 12, min_valid: int = 6) -> np.ndarray:
    """Return int64 [S, length]: row s holds the meta row indices of hours t-length+1 ... t for anchor t.

    The anchor is the last column; a missing hour is -1. Times are rounded to the nearest hour and, on a duplicate
    hour, the first meta row wins (a later duplicate is neither a slot nor an anchor). Anchors are the rows with at
    least `min_valid` valid slots, in meta order.
    """
    if len(meta) == 0:
        return np.empty((0, length), dtype=np.int64)
    harps = meta["harpnum"].to_numpy()
    hours = _hour_numbers(meta["t_rec"])
    order = np.argsort(harps, kind="stable")                     # stable: rows of one HARP stay in meta order
    _, starts = np.unique(harps[order], return_index=True)
    blocks = [_harp_windows(rows, hours[rows], length, min_valid) for rows in np.split(order, starts[1:])]
    windows = np.concatenate(blocks)
    return windows[np.argsort(windows[:, -1], kind="stable")]


def targets(meta: pd.DataFrame, rows: np.ndarray, task: str) -> np.ndarray:
    """Labels of the given meta rows: float32 0/1 for `m1` (rank >= 2) and `c1` (rank >= 1), int64 rank for `class4`."""
    rank = meta["label_rank"].to_numpy()[rows]
    if task == "m1":
        return (rank >= 2).astype(np.float32)
    if task == "c1":
        return (rank >= 1).astype(np.float32)
    if task == "class4":
        return rank.astype(np.int64)
    raise ValueError(f"unknown task {task!r}; expected one of {TASKS}")


def harp_folds(harpnums: np.ndarray, k: int = 5, seed: int = 20261015) -> dict[int, int]:
    """Assign each unique HARP to one of k folds: a seeded shuffle of the sorted HARPs, dealt out round-robin."""
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}")
    unique = np.unique(harpnums)
    shuffled = np.random.default_rng(seed).permutation(unique)
    return {int(h): i % k for i, h in enumerate(shuffled)}
