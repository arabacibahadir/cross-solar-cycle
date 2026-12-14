import numpy as np
import pytest

from mtfsolarnet import store

T0 = "2011.02.15_00:00:00_TAI"
T1 = "2011.02.15_01:00:00_TAI"


def test_shard_path(tmp_path):
    assert store.shard_path(tmp_path, 377) == tmp_path / "shards" / "377.npz"


def test_save_then_load_record(tmp_path, payload):
    store.save_shard(tmp_path, 377, {T0: payload()}, {})
    rec = store.load_record(tmp_path, 377, T0)
    assert rec["membership"].shape == (3, 128, 128) and rec["membership"].dtype == np.uint8
    assert rec["descriptors"].dtype == np.float32
    assert rec["raw"].dtype == np.float16 and float(rec["raw"].max()) == 2000.0  # clipped
    assert rec["geometry"] == {"height": 200, "width": 300, "pad_top": 50, "pad_left": 0, "scale": 300 / 128}
    assert isinstance(rec["geometry"]["height"], int)
    assert rec["total_unsigned_flux"] == 1.5e5
    assert rec["nonnested"] == pytest.approx([0.01, 0.2, 0.0])


def test_negative_raw_is_clipped(tmp_path, payload):
    store.save_shard(tmp_path, 377, {T0: payload(raw_value=-3000.0)}, {})
    assert float(store.load_record(tmp_path, 377, T0)["raw"].min()) == -2000.0


def test_load_harp_stacks_records_sorted_by_time(tmp_path, payload):
    store.save_shard(tmp_path, 377, {T1: payload(height=201), T0: payload(height=200)}, {})
    shard = store.load_harp(tmp_path, 377)
    assert shard["t_rec"].tolist() == [T0, T1]
    assert shard["membership"].shape == (2, 3, 128, 128)
    assert shard["descriptors"].shape == (2, 4, 16)
    assert shard["raw"].shape == (2, 128, 128)
    assert shard["geometry"][:, 0].tolist() == [200, 201]
    assert shard["total_unsigned_flux"].shape == (2,)
    assert shard["nonnested"].shape == (2, 3)


def test_failures_round_trip(tmp_path, payload):
    store.save_shard(tmp_path, 377, {T0: payload()}, {T1: "failed:JsocError:HTTP 404"})
    shard = store.load_harp(tmp_path, 377)
    assert shard["failed_t_rec"].tolist() == [T1]
    assert shard["failed_status"].tolist() == ["failed:JsocError:HTTP 404"]
    assert store.read_index(tmp_path, 377) == ({T0}, {T1: "failed:JsocError:HTTP 404"})


def test_shard_with_only_failures(tmp_path):
    store.save_shard(tmp_path, 377, {}, {T0: "failed:ValueError:corrupt"})
    shard = store.load_harp(tmp_path, 377)
    assert shard["membership"].shape == (0, 3, 128, 128)
    assert shard["raw"].shape == (0, 128, 128)
    assert store.read_index(tmp_path, 377) == (set(), {T0: "failed:ValueError:corrupt"})


def test_read_index_of_missing_shard_is_none(tmp_path):
    assert store.read_index(tmp_path, 377) is None


def test_shard_records_round_trips_through_save(tmp_path, payload):
    store.save_shard(tmp_path, 377, {T0: payload(), T1: payload(height=201)}, {})
    records = store.shard_records(store.load_harp(tmp_path, 377))
    store.save_shard(tmp_path, 377, records, {})
    assert store.load_record(tmp_path, 377, T1)["geometry"]["height"] == 201


def test_load_record_of_unknown_time_raises(tmp_path, payload):
    store.save_shard(tmp_path, 377, {T0: payload()}, {})
    with pytest.raises(KeyError):
        store.load_record(tmp_path, 377, T1)


def test_failed_writer_leaves_no_temp_or_final_file(tmp_path):
    target = tmp_path / "shards" / "377.npz"

    def failing_writer(fh):
        fh.write(b"partial")
        raise RuntimeError("disk on fire")

    with pytest.raises(RuntimeError, match="disk on fire"):
        store.atomic_write(target, failing_writer)
    assert not target.exists()
    assert not target.with_suffix(".npz.tmp").exists()


def test_failed_save_keeps_previous_shard(tmp_path, monkeypatch, payload):
    store.save_shard(tmp_path, 377, {T0: payload()}, {})

    def boom(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(store.np, "savez_compressed", boom)
    with pytest.raises(OSError, match="disk full"):
        store.save_shard(tmp_path, 377, {T0: payload(), T1: payload()}, {})
    monkeypatch.undo()
    assert store.read_index(tmp_path, 377) == ({T0}, {})
    assert not store.shard_path(tmp_path, 377).with_suffix(".npz.tmp").exists()
