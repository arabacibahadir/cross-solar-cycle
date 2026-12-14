import importlib.util
from pathlib import Path

import pandas as pd

_SPEC = importlib.util.spec_from_file_location(
    "build_manifest_script", Path(__file__).resolve().parents[1] / "scripts" / "build_manifest.py")
build = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(build)


def test_label_months_cover_spans_plus_following_month():
    months = build.label_months()
    assert months[0] == pd.Timestamp("2011-01-01")
    assert pd.Timestamp("2016-12-01") in months and pd.Timestamp("2017-01-01") in months
    assert pd.Timestamp("2017-02-01") not in months
    assert months[-1] == pd.Timestamp("2026-01-01")
    assert len(months) == len(set(months)) == 6 * 12 + 4 * 12 + 2  # 2015-01 (after train) is already a val month


def test_load_flares_uses_cache_and_drops_events_without_region(tmp_path, monkeypatch):
    calls = []

    def fake_month(year, month, session=None):
        calls.append((year, month))
        return pd.DataFrame({"peak_time": pd.to_datetime([f"{year}-{month:02d}-02 10:00"] * 2),
                             "goes_class": ["M1.0", "C1.0"], "noaa_ar": [11158, 0]})

    monkeypatch.setattr(build.labels, "fetch_swpc_month", fake_month)
    first = build.load_flares(tmp_path, session=None)
    assert len(calls) == len(build.label_months())
    assert len(first) == len(calls) and (first["noaa_ar"] == 11158).all()
    second = build.load_flares(tmp_path, session=None)
    assert len(calls) == len(build.label_months())  # every finished month came from the cache
    assert second.reset_index(drop=True).equals(first.reset_index(drop=True))


def test_split_summary_counts_harps_and_rates():
    df = pd.DataFrame({"split": ["train", "train", "train", "test"], "harpnum": [1, 1, 2, 3],
                       "t_rec": ["a", "b", "c", "d"], "label_rank": [2, 0, 1, 0]})
    out = build.split_summary(df)
    assert out.index.tolist() == ["train", "test"]
    assert out.loc["train", "harps"] == 2 and out.loc["train", "m_harps"] == 1 and out.loc["train", "c_harps"] == 2
    assert out.loc["train", "m_rate"] == 1 / 3 and out.loc["test", "c_rate"] == 0.0
