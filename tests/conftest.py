import os

# On macOS the torch and xgboost wheels each bundle their own libomp, and xgboost segfaults once torch has run
# multi-threaded OpenMP code in the same process. Single-threaded OpenMP avoids it; it must be set before torch loads.
# The tests are tiny and the tiny_data fixture already runs torch on one thread. Colab (Linux) is unaffected.
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import pandas as pd
import pytest

from mtfsolarnet import manifest, store
from mtfsolarnet.features import FeatureStats, descriptor_features
from mtfsolarnet.pack import PackedSplit, pack_split
from mtfsolarnet.resize import PatchGeometry


def gaussian_pole(shape, center, amplitude, sigma):
    yy, xx = np.mgrid[: shape[0], : shape[1]]
    d2 = (yy - center[0]) ** 2 + (xx - center[1]) ** 2
    return amplitude * np.exp(-d2 / (2.0 * sigma**2))


@pytest.fixture
def dipole_field():
    """Bipolar region: +1500 G pole at column 48, -1500 G pole at column 80.

    The polarity inversion line is the vertical line at column 64.
    Gradient at the line is ~100 G/px, so the ±500 G masks are ~10 px apart
    (no RoPI after a 4x4 dilation) while the ±50 G masks nearly touch.
    """
    shape = (128, 128)
    field = gaussian_pole(shape, (64, 48), 1500.0, 8.0) - gaussian_pole(shape, (64, 80), 1500.0, 8.0)
    return field.astype(np.float32)


@pytest.fixture
def payload():
    """Factory of one process_field-style record payload, as accepted by ``store.save_shard``."""

    def make(raw_value=3000.0, height=200):
        return dict(
            membership=np.zeros((3, 128, 128), np.uint8),
            descriptors=np.ones((4, 16), np.float32),
            raw=np.full((128, 128), raw_value, np.float32),
            geometry=PatchGeometry(height, 300, 50, 0, 300 / 128),
            total_unsigned_flux=1.5e5,
            nonnested=(0.01, 0.2, 0.0),
        )

    return make


def _pack_hours(tmp_path, payload, hours, last_rank=2):
    """Pack one train HARP with one hourly record per entry of `hours`; the last record has `last_rank`.

    Every record gets its own random membership, descriptors and raw value, so rows are distinguishable.
    """
    root = tmp_path / "root"
    t_recs = {h: f"2011.02.15_{h:02d}:00:00_TAI" for h in hours}
    rows, records = [], {}
    for h, t_rec in t_recs.items():
        rank = last_rank if h == hours[-1] else 0
        rows.append(dict(harpnum=1, t_rec=t_rec, noaa_ars="11158", noaa_num=1, lon_fwt=0.0, quality=0, segment_path="",
                         year=2011, split="train", label_class=("NF", "C", "M", "X")[rank], label_rank=rank,
                         label_peak_flux=1e-5 * rank, v4_archive=0))
        rng = np.random.default_rng(h)
        record = payload(raw_value=float(rng.uniform(-3000.0, 3000.0)), height=200 + h)
        record["membership"] = rng.integers(0, 16, size=(3, 128, 128), dtype=np.uint8)
        record["descriptors"] = rng.uniform(0.0, 10.0, size=(4, 16)).astype(np.float32)
        records[t_rec] = record
    manifest.write_manifest(pd.DataFrame(rows), root / "manifest" / "records.csv")
    store.save_shard(root, 1, records, {})
    pack_split(root, "train", tmp_path / "pack")
    return PackedSplit.open(tmp_path / "pack")


@pytest.fixture
def packed_split(tmp_path, payload):
    """One HARP with 12 hourly records (hours 0-11); the last record has label_rank 2."""
    return _pack_hours(tmp_path, payload, list(range(12)))


@pytest.fixture
def packed_split_with_gap(tmp_path, payload):
    """One HARP with hourly records at hours 0-9 and 11 (hour 10 is missing); the last record has label_rank 2."""
    return _pack_hours(tmp_path, payload, [*range(10), 11])


TINY_HARPS = (1, 2, 3)
TINY_HOURS = 14


def _save_harps(root, payload, harps, hours):
    """Write a manifest and one shard per HARP with `hours` hourly records (hours 0 .. hours-1) and random masks.

    `harps` holds (harpnum, split, year, label_rank) per HARP; every record of a HARP gets that HARP's rank.
    """
    rows, records = [], {}
    for harpnum, split, year, rank in harps:
        records[harpnum] = {}
        for h in range(hours):
            t_rec = f"{year}.02.15_{h:02d}:00:00_TAI"
            rows.append(dict(harpnum=harpnum, t_rec=t_rec, noaa_ars=str(11157 + harpnum), noaa_num=1, lon_fwt=0.0,
                             quality=0, segment_path="", year=year, split=split,
                             label_class=("NF", "C", "M", "X")[rank], label_rank=rank,
                             label_peak_flux=1e-5 * rank, v4_archive=0))
            rng = np.random.default_rng(100 * harpnum + h)
            record = payload(raw_value=float(rng.uniform(-3000.0, 3000.0)), height=200 + h)
            record["membership"] = rng.integers(0, 16, size=(3, 128, 128), dtype=np.uint8)
            record["descriptors"] = rng.uniform(0.0, 10.0, size=(4, 16)).astype(np.float32)
            records[harpnum][t_rec] = record
    manifest.write_manifest(pd.DataFrame(rows), root / "manifest" / "records.csv")
    for harpnum, harp_records in records.items():
        store.save_shard(root, harpnum, harp_records, {})


def _pack_tiny(directory, payload):
    """Pack 3 train HARPs x 14 hourly records with random masks; label_rank alternates by HARP (0, 2, 0)."""
    root = directory / "root"
    _save_harps(root, payload, [(h, "train", 2011, 2 if i % 2 else 0) for i, h in enumerate(TINY_HARPS)], TINY_HOURS)
    pack_split(root, "train", directory / "pack")
    return PackedSplit.open(directory / "pack")


TRAINVAL_HARPS = tuple(range(1, 11))
TRAINVAL_HOURS = 8


@pytest.fixture
def trainval_cache(tmp_path, payload):
    """A cache holding `trainval/` (10 HARPs x 8 hourly records: 1-5 train, 6-10 val; 3 windows each) and a
    `feature_stats.json` fitted on it. Label ranks alternate by HARP (0, 2, 0, ...)."""
    root, cache = tmp_path / "root", tmp_path / "cache"
    harps = [(h, "train" if h <= 5 else "val", 2011 if h <= 5 else 2015, 2 if i % 2 else 0)
             for i, h in enumerate(TRAINVAL_HARPS)]
    _save_harps(root, payload, harps, TRAINVAL_HOURS)
    pack_split(root, "trainval", cache / "trainval")
    pack = PackedSplit.open(cache / "trainval")
    FeatureStats.fit(descriptor_features(pack.descriptors, pack.meta["scale"].to_numpy())).save(
        cache / "feature_stats.json")
    return cache


@pytest.fixture
def tiny_data(tmp_path, payload):
    """SplitData whose train, val and test are the same tiny packed split (27 samples) on the CPU.

    The split carries 3 frames, raw fields and descriptor sequences, so every neural config can read it.
    Torch runs on one thread for the duration of the test.
    """
    import torch

    from mtfsolarnet.data import DeviceSplit
    from mtfsolarnet.train import SplitData
    from mtfsolarnet.windows import build_windows

    pack = _pack_tiny(tmp_path / "tiny", payload)
    stats = FeatureStats.fit(descriptor_features(pack.descriptors, pack.meta["scale"].to_numpy()))
    windows = build_windows(pack.meta)

    def split():
        return DeviceSplit(pack, windows, "m1", stats, "cpu", frames=3, need_raw=True, need_seq=True)

    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield SplitData(train=split(), val=split(), test=split)
    finally:
        torch.set_num_threads(threads)
