import threading
import time

import numpy as np
import pytest

from mtfsolarnet import jsoc, process, store
from mtfsolarnet.jsoc import SharpRecord


def _rec(hour: int, harpnum: int = 377) -> SharpRecord:
    return SharpRecord(harpnum, f"2011.02.15_{hour:02d}:00:00_TAI", "11158", 1, 12.5, 0, f"/SUM/{harpnum}/{hour}.fits")


R0, R1, R2 = _rec(0), _rec(1), _rec(2)


def test_process_field_produces_all_payload_keys(dipole_field):
    big = np.pad(dipole_field, ((0, 72), (0, 0)))  # 200 x 128 patch
    out = process.process_field(big)
    assert out["membership"].shape == (3, 128, 128)
    assert out["descriptors"].shape == (4, 16)
    assert out["raw"].shape == (128, 128)
    assert out["geometry"].height == 200
    assert out["total_unsigned_flux"] == pytest.approx(float(np.abs(big).sum()))
    assert len(out["nonnested"]) == 3


def _recording_fetch(field, fail=None):
    """A fetch that returns `field`, raises fail[t_rec] for listed records and logs every call."""
    calls = []
    lock = threading.Lock()

    def fetch(record, session=None):
        with lock:
            calls.append(record.t_rec)
        if fail and record.t_rec in fail:
            raise fail[record.t_rec]
        return field

    return fetch, calls


def test_process_harp_writes_shard_then_skips(tmp_path, dipole_field):
    fetch, calls = _recording_fetch(dipole_field)
    assert process.process_harp(tmp_path, 377, [R0, R1], fetch=fetch, workers=2) == {"done": 2}
    assert store.read_index(tmp_path, 377) == ({R0.t_rec, R1.t_rec}, {})
    assert process.process_harp(tmp_path, 377, [R0, R1], fetch=fetch, workers=2) == {"skipped": 2}
    assert sorted(calls) == [R0.t_rec, R1.t_rec]


def test_permanent_failure_is_stored_and_not_retried(tmp_path, dipole_field):
    fetch, calls = _recording_fetch(dipole_field, fail={R1.t_rec: jsoc.JsocError("HTTP 404")})
    assert process.process_harp(tmp_path, 377, [R0, R1], fetch=fetch) == {"done": 1, "failed": 1}
    done, failures = store.read_index(tmp_path, 377)
    assert done == {R0.t_rec}
    assert failures[R1.t_rec].startswith("failed:JsocError:") and "404" in failures[R1.t_rec]
    assert process.process_harp(tmp_path, 377, [R0, R1], fetch=fetch) == {"skipped": 1, "known_failed": 1}
    assert len(calls) == 2


def test_processing_error_is_a_permanent_failure(tmp_path, dipole_field):
    def fetch(record, session=None):
        return np.zeros(5, np.float32) if record is R1 else dipole_field  # 1-D field cannot be resized

    assert process.process_harp(tmp_path, 377, [R0, R1], fetch=fetch) == {"done": 1, "failed": 1}
    assert set(store.read_index(tmp_path, 377)[1]) == {R1.t_rec}


def test_retry_failed_reprocesses_only_failures(tmp_path, dipole_field):
    broken, _ = _recording_fetch(dipole_field, fail={R1.t_rec: ValueError("corrupt")})
    process.process_harp(tmp_path, 377, [R0, R1], fetch=broken)
    fixed, calls = _recording_fetch(dipole_field)
    assert process.process_harp(tmp_path, 377, [R0, R1], fetch=fixed, retry_failed=True) == {"skipped": 1, "done": 1}
    assert calls == [R1.t_rec]
    assert store.read_index(tmp_path, 377) == ({R0.t_rec, R1.t_rec}, {})


def test_repeated_failure_on_retry_keeps_new_status(tmp_path, dipole_field):
    first, _ = _recording_fetch(dipole_field, fail={R0.t_rec: ValueError("old")})
    process.process_harp(tmp_path, 377, [R0], fetch=first)
    second, _ = _recording_fetch(dipole_field, fail={R0.t_rec: ValueError("new")})
    assert process.process_harp(tmp_path, 377, [R0], fetch=second, retry_failed=True) == {"failed": 1}
    assert store.read_index(tmp_path, 377)[1] == {R0.t_rec: "failed:ValueError:new"}


def test_transient_failure_is_left_for_the_next_run(tmp_path, dipole_field):
    flaky, _ = _recording_fetch(dipole_field, fail={R1.t_rec: jsoc.TransientJsocError("HTTP 503")})
    assert process.process_harp(tmp_path, 377, [R0, R1], fetch=flaky) == {"done": 1, "transient": 1}
    assert store.read_index(tmp_path, 377) == ({R0.t_rec}, {})
    fixed, calls = _recording_fetch(dipole_field)
    assert process.process_harp(tmp_path, 377, [R0, R1], fetch=fixed) == {"skipped": 1, "done": 1}
    assert calls == [R1.t_rec]
    assert store.read_index(tmp_path, 377) == ({R0.t_rec, R1.t_rec}, {})


def test_only_transient_failures_write_no_shard(tmp_path, dipole_field):
    flaky, _ = _recording_fetch(dipole_field, fail={R0.t_rec: jsoc.TransientJsocError("HTTP 503")})
    assert process.process_harp(tmp_path, 377, [R0], fetch=flaky) == {"transient": 1}
    assert store.read_index(tmp_path, 377) is None


def test_new_records_top_up_an_existing_shard(tmp_path, dipole_field):
    fetch, calls = _recording_fetch(dipole_field)
    process.process_harp(tmp_path, 377, [R0], fetch=fetch)
    before = store.load_record(tmp_path, 377, R0.t_rec)["raw"].copy()
    assert process.process_harp(tmp_path, 377, [R0, R1, R2], fetch=fetch) == {"skipped": 1, "done": 2}
    assert sorted(calls) == [R0.t_rec, R1.t_rec, R2.t_rec]
    assert store.load_harp(tmp_path, 377)["t_rec"].tolist() == [R0.t_rec, R1.t_rec, R2.t_rec]
    assert np.array_equal(store.load_record(tmp_path, 377, R0.t_rec)["raw"], before)


def test_transient_streak_stops_the_harp_after_saving(tmp_path, dipole_field, monkeypatch):
    monkeypatch.setattr(process, "TRANSIENT_STREAK_LIMIT", 2)
    records = [_rec(h) for h in range(6)]
    calls = []

    def fetch(record, session=None):
        calls.append(record.t_rec)
        if record is records[0]:
            return dipole_field
        if record not in records[:3]:
            time.sleep(0.3)  # keeps the single worker busy while the streak trips, so later downloads stay queued
        raise jsoc.TransientJsocError("HTTP 503")

    with pytest.raises(process.JsocUnavailable):
        process.process_harp(tmp_path, 377, records, fetch=fetch, workers=1)
    assert store.read_index(tmp_path, 377) == ({records[0].t_rec}, {})
    assert len(calls) < len(records)  # queued downloads were cancelled


def test_downloads_run_in_parallel_with_one_session_per_thread(tmp_path, dipole_field):
    workers = 4
    barrier = threading.Barrier(workers, timeout=5)  # only passes if `workers` fetches run at once
    seen: dict[str, set[int]] = {}
    lock = threading.Lock()

    def fetch(record, session=None):
        with lock:
            seen.setdefault(threading.current_thread().name, set()).add(id(session))
        if record.t_rec < "2011.02.15_04":
            barrier.wait()
        return dipole_field

    records = [_rec(h) for h in range(12)]
    counts = process.process_harp(tmp_path, 377, records, fetch=fetch, workers=workers, session_factory=object)
    assert counts == {"done": 12}
    assert len(seen) == workers
    assert all(len(ids) == 1 for ids in seen.values())
    assert len(set().union(*seen.values())) == workers
