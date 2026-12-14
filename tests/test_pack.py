import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from mtfsolarnet import manifest, pack, store
from mtfsolarnet.features import FeatureStats
from mtfsolarnet.pack import PackedSplit, pack_split

T0 = "2011.02.15_00:00:00_TAI"
T1 = "2011.02.15_01:00:00_TAI"


def _row(harpnum, t_rec, split, rank=0, noaa_num=1):
    return dict(harpnum=harpnum, t_rec=t_rec, noaa_ars="11158", noaa_num=noaa_num, lon_fwt=0.0, quality=0,
                segment_path="", year=2011, split=split, label_class="NF", label_rank=rank,
                label_peak_flux=1e-5 * rank, v4_archive=0)


def _write_manifest(root, rows):
    manifest.write_manifest(pd.DataFrame(rows), root / "manifest" / "records.csv")


def _shard(payload, harpnum, times):
    """Shard payloads whose raw value encodes (harpnum, hour) and whose height encodes the hour."""
    return {t: payload(raw_value=10.0 * harpnum + hour, height=200 + hour)
            for t, hour in times.items()}


@pytest.fixture
def root(tmp_path, payload):
    root = tmp_path / "root"
    _write_manifest(root, [
        _row(1, T0, "train", rank=0, noaa_num=1), _row(1, T1, "train", rank=2, noaa_num=2),
        _row(2, T0, "train", rank=1), _row(3, T0, "val", rank=3),
    ])
    store.save_shard(root, 1, _shard(payload, 1, {T1: 1, T0: 0}), {})
    store.save_shard(root, 2, _shard(payload, 2, {T0: 0}), {})
    return root


def test_pack_split_aligns_arrays_and_meta(root, tmp_path):
    counts = pack_split(root, "train", tmp_path / "cache" / "train")
    assert counts == {"records": 3, "missing": 0, "harps": 2}
    p = PackedSplit.open(tmp_path / "cache" / "train")
    assert p.meta[["harpnum", "t_rec"]].values.tolist() == [[1, T0], [1, T1], [2, T0]]
    assert p.membership.shape == (3, 3, 128, 128) and p.membership.dtype == np.uint8
    assert p.raw.shape == (3, 128, 128) and p.raw.dtype == np.float16
    assert p.descriptors.shape == (3, 4, 16) and p.descriptors.dtype == np.float32
    assert list(p.meta.columns) == ["harpnum", "t_rec", "label_rank", "label_peak_flux", "noaa_num",
                                    "total_unsigned_flux", "height", "width", "pad_top", "pad_left", "scale"]
    assert p.meta.loc[1, "height"] == 201  # geometry of HARP 1 at T1
    assert p.raw[:, 0, 0].tolist() == [10.0, 11.0, 20.0]  # row i of raw is row i of meta
    assert p.meta["label_rank"].tolist() == [0, 2, 1]
    assert p.meta["noaa_num"].tolist() == [1, 2, 1]
    assert p.meta["label_peak_flux"].tolist() == pytest.approx([0.0, 2e-5, 1e-5])
    assert p.meta["total_unsigned_flux"].tolist() == [1.5e5] * 3
    assert p.meta["scale"].tolist() == [300 / 128] * 3


def test_trainval_is_train_plus_val(root, payload, tmp_path):
    store.save_shard(root, 3, _shard(payload, 3, {T0: 0}), {})
    counts = pack_split(root, "trainval", tmp_path / "trainval")
    assert counts == {"records": 4, "missing": 0, "harps": 3}
    assert PackedSplit.open(tmp_path / "trainval").meta["harpnum"].tolist() == [1, 1, 2, 3]


def test_manifest_rows_without_shard_record_are_counted_missing(tmp_path, payload):
    root = tmp_path / "root"
    _write_manifest(root, [
        _row(1, T0, "train"), _row(1, T1, "train"), _row(2, T0, "train"), _row(2, T1, "train"),
        _row(4, T0, "train"),
    ])
    store.save_shard(root, 1, _shard(payload, 1, {T0: 0, T1: 1}), {})
    store.save_shard(root, 2, _shard(payload, 2, {T0: 0}), {T1: "failed:JsocError:HTTP 404"})
    counts = pack_split(root, "train", tmp_path / "out")
    assert counts == {"records": 3, "missing": 2, "harps": 2}
    assert PackedSplit.open(tmp_path / "out").meta["harpnum"].tolist() == [1, 1, 2]


def test_shard_records_outside_the_manifest_are_ignored(root, payload, tmp_path):
    store.save_shard(root, 2, _shard(payload, 2, {T0: 0, T1: 1}), {})  # T1 of HARP 2 is not in the manifest
    assert pack_split(root, "train", tmp_path / "out") == {"records": 3, "missing": 0, "harps": 2}


def test_pack_is_skipped_when_complete(root, tmp_path, monkeypatch):
    out = tmp_path / "out"
    first = pack_split(root, "train", out)

    def boom(*args, **kwargs):
        raise AssertionError("load_harp must not be called")

    monkeypatch.setattr(store, "load_harp", boom)
    assert pack_split(root, "train", out) == first


def test_pack_is_rebuilt_when_the_manifest_changes(root, tmp_path, payload):
    out = tmp_path / "out"
    pack_split(root, "train", out)
    _write_manifest(root, [_row(1, T0, "train", rank=3), _row(2, T0, "train", rank=1)])
    assert pack_split(root, "train", out) == {"records": 2, "missing": 0, "harps": 2}
    assert PackedSplit.open(out).meta["label_rank"].tolist() == [3, 1]


def test_pack_is_rebuilt_when_shards_grew(tmp_path, payload):
    root = tmp_path / "root"
    _write_manifest(root, [_row(1, T0, "train"), _row(1, T1, "train")])
    store.save_shard(root, 1, _shard(payload, 1, {T0: 0}), {})
    out = tmp_path / "out"
    assert pack_split(root, "train", out) == {"records": 1, "missing": 1, "harps": 1}
    store.save_shard(root, 1, _shard(payload, 1, {T0: 0, T1: 1}), {})
    assert pack_split(root, "train", out) == {"records": 2, "missing": 0, "harps": 1}


def test_interrupted_pack_leaves_no_final_directory(root, tmp_path, monkeypatch):
    out = tmp_path / "out"

    def boom(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(store, "load_harp", boom)
    with pytest.raises(OSError, match="disk full"):
        pack_split(root, "train", out)
    assert not out.exists()
    monkeypatch.undo()
    assert pack_split(root, "train", out)["records"] == 3  # a stale .partial directory does not get in the way
    assert not (tmp_path / "out.partial").exists()
    assert all((out / name).exists() for name in pack.PACK_FILES)


def test_empty_split_packs_to_empty_arrays(root, tmp_path):
    assert pack_split(root, "test", tmp_path / "out") == {"records": 0, "missing": 0, "harps": 0}
    p = PackedSplit.open(tmp_path / "out")
    assert p.membership.shape == (0, 3, 128, 128) and len(p.meta) == 0 and p.descriptors.shape == (0, 4, 16)


def test_unknown_split_is_rejected(root, tmp_path):
    with pytest.raises(ValueError, match="split"):
        pack_split(root, "dev", tmp_path / "out")


def test_many_harps_keep_sorted_order_with_several_workers(tmp_path, payload):
    root = tmp_path / "root"
    harps = [30, 7, 12, 5, 21, 3, 18, 9, 40, 2]
    _write_manifest(root, [_row(h, t, "train") for h in harps for t in (T0, T1)])
    for h in harps:
        store.save_shard(root, h, _shard(payload, h, {T0: 0, T1: 1}), {})
    pack_split(root, "train", tmp_path / "out", workers=4)
    meta = PackedSplit.open(tmp_path / "out").meta
    assert meta["harpnum"].tolist() == [h for h in sorted(harps) for _ in (0, 1)]
    p = PackedSplit.open(tmp_path / "out")
    assert p.raw[:, 0, 0].tolist() == [10.0 * h + k for h in sorted(harps) for k in (0, 1)]


def test_pack_splits_script_writes_splits_and_feature_stats(root, tmp_path):
    spec = importlib.util.spec_from_file_location(
        "pack_splits_script", Path(__file__).resolve().parents[1] / "scripts" / "pack_splits.py")
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)

    cache = tmp_path / "cache"
    script.main(["--root", str(root), "--cache", str(cache), "--splits", "train,val", "--workers", "2"])
    assert all((cache / split / name).exists() for split in ("train", "val") for name in pack.PACK_FILES)
    stats = FeatureStats.load(cache / "feature_stats.json")
    assert stats.mean.shape == (112,) and stats.std.shape == (112,)


def test_pack_digest_is_the_manifest_digest_or_a_digest_of_pack_json():
    from mtfsolarnet.pack import pack_digest

    assert pack_digest({"records": 3, "manifest_sha256": "abc"}) == "abc"
    synthetic = {"planted_band": 2, "seed": 1, "split": "train"}
    assert len(pack_digest(synthetic)) == 64
    assert pack_digest(synthetic) == pack_digest(dict(reversed(synthetic.items())))       # key order is irrelevant
    assert pack_digest({**synthetic, "seed": 2}) != pack_digest(synthetic)
    assert pack_digest({}) is None
