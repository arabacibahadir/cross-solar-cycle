import json

import pandas as pd
import pytest

from mtfsolarnet import jsoc, process, store

T1 = "2011.02.15_00:00:00_TAI"
T2 = "2011.02.15_01:00:00_TAI"


def _frame(harps, t_recs, segments, lon=None):
    n = len(harps)
    return pd.DataFrame({
        "harpnum": harps, "t_rec": t_recs,
        "noaa_ars": ["11158"] * n, "noaa_num": [1] * n, "lon_fwt": lon or [0.0] * n, "quality": [0] * n,
        "segment_path": segments,
    })


def test_run_manifest_writes_one_shard_per_harp_and_resumes(tmp_path, dipole_field):
    df = _frame([1, 1, 2], [T1, T2, T1], ["/a", "/b", "/c"])

    def fetch(record, session=None):
        if record.segment_path == "/c":
            raise ValueError("corrupt")
        return dipole_field

    assert process.run_manifest(tmp_path, df, fetch=fetch) == {"done": 2, "failed": 1}
    assert store.read_index(tmp_path, 1) == ({T1, T2}, {})
    assert set(store.read_index(tmp_path, 2)[1]) == {T1}
    assert process.run_manifest(tmp_path, df, fetch=fetch) == {"skipped": 2, "known_failed": 1}
    report = json.loads((tmp_path / "reports" / "generate_last_run.json").read_text())
    assert report["counts"] == {"skipped": 2, "known_failed": 1}
    assert report["harps_processed"] == 0


def test_run_manifest_reports_invalid_rows_and_continues(tmp_path, dipole_field):
    df = _frame([1, 2, 3, 4], [T1, T1, "not-a-time", T1], ["/a", "/b", "/c", "/d"], lon=[0.0, "", 0.0, 0.0])
    counts = process.run_manifest(tmp_path, df, fetch=lambda record, session=None: dipole_field)
    assert counts == {"done": 2, "invalid": 2}
    assert store.read_index(tmp_path, 1) is not None and store.read_index(tmp_path, 4) is not None
    report = json.loads((tmp_path / "reports" / "generate_last_run.json").read_text())
    assert [row["harpnum"] for row in report["invalid_rows"]] == ["2", "3"]


def test_max_harps_counts_harps_with_work_only(tmp_path, dipole_field):
    df = _frame([1, 2, 3], [T1] * 3, ["/a", "/b", "/c"])
    fetch = lambda record, session=None: dipole_field  # noqa: E731
    assert process.run_manifest(tmp_path, df, fetch=fetch, max_harps=2) == {"done": 2}
    assert process.run_manifest(tmp_path, df, fetch=fetch, max_harps=2) == {"skipped": 2, "done": 1}


def test_retry_failed_is_passed_to_each_harp(tmp_path, dipole_field):
    df = _frame([1, 2], [T1] * 2, ["/a", "/b"])

    def broken(record, session=None):
        raise ValueError("gone")

    assert process.run_manifest(tmp_path, df, fetch=broken) == {"failed": 2}
    fixed = lambda record, session=None: dipole_field  # noqa: E731
    assert process.run_manifest(tmp_path, df, fetch=fixed) == {"known_failed": 2}
    assert process.run_manifest(tmp_path, df, fetch=fixed, retry_failed=True) == {"done": 2}


def test_outage_stops_the_run_and_still_writes_the_report(tmp_path, dipole_field, monkeypatch):
    monkeypatch.setattr(process, "TRANSIENT_STREAK_LIMIT", 1)
    df = _frame([1, 2], [T1] * 2, ["/a", "/b"])
    calls = []

    def down(record, session=None):
        calls.append(record.harpnum)
        raise jsoc.TransientJsocError("HTTP 503")

    with pytest.raises(process.JsocUnavailable):
        process.run_manifest(tmp_path, df, fetch=down)
    assert calls == [1]
    report = json.loads((tmp_path / "reports" / "generate_last_run.json").read_text())
    assert report["stopped_on_outage"] is True


def test_collect_failures_lists_every_shard(tmp_path, dipole_field):
    df = _frame([1, 2], [T1, T2], ["/a", "/b"])

    def broken(record, session=None):
        raise ValueError("gone")

    process.run_manifest(tmp_path, df, fetch=broken)
    rows = store.collect_failures(tmp_path)
    assert [(h, t) for h, t, _ in rows] == [(1, T1), (2, T2)]
    assert all(status == "failed:ValueError:gone" for *_, status in rows)
