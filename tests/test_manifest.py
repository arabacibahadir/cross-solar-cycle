import math

import numpy as np
import pandas as pd

from mtfsolarnet import manifest
from mtfsolarnet.jsoc import SharpRecord


def _rec(harp, t_rec, lon=10.0, quality=0, noaa_num=1):
    return SharpRecord(harp, t_rec, "11158", noaa_num, lon, quality, f"/SUM/{harp}/{t_rec}.fits")


def test_filter_records_applies_all_three_rules():
    df = manifest.records_to_frame([
        _rec(1, "2011.02.15_00:00:00_TAI"),
        _rec(2, "2011.02.15_00:00:00_TAI", lon=75.0),
        _rec(3, "2011.02.15_00:00:00_TAI", quality=0x400),
        _rec(4, "2011.02.15_00:00:00_TAI", noaa_num=0),
    ])
    assert manifest.filter_records(df)["harpnum"].tolist() == [1]


def test_filter_records_rejects_nan_longitude():
    df = manifest.records_to_frame([
        _rec(1, "2011.02.15_00:00:00_TAI", lon=float("nan")),
        _rec(2, "2011.02.15_00:00:00_TAI", lon=-70.0),
    ])
    assert manifest.filter_records(df)["harpnum"].tolist() == [2]


def test_assign_split_by_year_and_drops_gap_years():
    df = manifest.records_to_frame([
        _rec(1, "2011.02.15_00:00:00_TAI"), _rec(2, "2016.02.15_00:00:00_TAI"),
        _rec(3, "2019.02.15_00:00:00_TAI"), _rec(4, "2024.02.15_00:00:00_TAI"),
    ])
    out = manifest.assign_split(df)
    assert out.set_index("harpnum")["split"].to_dict() == {1: "train", 2: "val", 4: "test"}


def test_assign_split_is_harp_level():
    df = manifest.records_to_frame([
        _rec(5, "2014.12.30_00:00:00_TAI"), _rec(5, "2015.01.02_00:00:00_TAI"),
        _rec(6, "2016.12.31_00:00:00_TAI"), _rec(6, "2017.01.01_00:00:00_TAI"),
        _rec(7, "2010.12.31_00:00:00_TAI"), _rec(7, "2011.01.02_00:00:00_TAI"),
    ])
    out = manifest.assign_split(df)
    assert out["harpnum"].tolist() == [5, 5, 6, 6]
    assert out["split"].tolist() == ["train", "train", "val", "val"]
    assert out["year"].tolist() == [2014, 2015, 2016, 2017]


def test_assign_split_on_empty_frame():
    out = manifest.assign_split(manifest.records_to_frame([]))
    assert out.empty and {"year", "split"} <= set(out.columns)


def test_sample_harps_keeps_flaring_and_two_times_quiet():
    rows = []
    for harp in range(1, 11):              # 10 train HARPs, 2 flaring
        rows.append({"harpnum": harp, "split": "train", "label_rank": 2 if harp <= 2 else 0})
    for harp in range(11, 21):             # 10 test HARPs, all quiet
        rows.append({"harpnum": harp, "split": "test", "label_rank": 0})
    df = pd.DataFrame(rows)
    out = manifest.sample_harps(df, seed=0, ratio=2)
    train = out[out["split"] == "train"]["harpnum"].tolist()
    assert {1, 2} <= set(train) and len(train) == 6
    assert (out["split"] == "test").sum() == 10
    assert set(train) - {1, 2} <= set(range(3, 11))


def test_sample_harps_keeps_all_rows_of_kept_harps():
    rows = [{"harpnum": h, "split": "train", "label_rank": 2 if h == 1 and k == 1 else 0,
             "t_rec": f"2011.01.0{k}_00:00:00_TAI"} for h in range(1, 9) for k in (1, 2, 3)]
    df = pd.DataFrame(rows)
    out = manifest.sample_harps(df, seed=1, ratio=2)
    assert set(out["harpnum"]) >= {1} and out["harpnum"].nunique() == 3
    assert (out.groupby("harpnum").size() == 3).all()


def test_sample_harps_clamps_quiet_sample_to_available():
    df = pd.DataFrame({"harpnum": range(10), "split": "train", "label_rank": [1] * 6 + [0] * 4})
    out = manifest.sample_harps(df, seed=0, ratio=2)
    assert sorted(out["harpnum"]) == list(range(10))


def test_sample_harps_is_deterministic():
    df = pd.DataFrame({"harpnum": range(20), "split": "val", "label_rank": [1] + [0] * 19})
    a = manifest.sample_harps(df, seed=7)["harpnum"].tolist()
    b = manifest.sample_harps(df, seed=7)["harpnum"].tolist()
    assert a == b


def test_sample_harps_does_not_depend_on_row_order():
    df = pd.DataFrame({"harpnum": range(20), "split": "val", "label_rank": [1] + [0] * 19,
                       "t_rec": "2015.01.01_00:00:00_TAI"})
    shuffled = df.sample(frac=1.0, random_state=3)
    a = manifest.sample_harps(df, seed=7)["harpnum"].tolist()
    b = manifest.sample_harps(shuffled, seed=7)["harpnum"].tolist()
    assert a == b


def test_sample_harps_without_flaring_harps_keeps_no_quiet_ones():
    df = pd.DataFrame({"harpnum": range(5), "split": "train", "label_rank": 0})
    assert manifest.sample_harps(df, seed=0).empty


def test_attach_v4_archive(tmp_path):
    mapping = tmp_path / "folder_mapping_v1.tab"
    mapping.write_text('Folder\tTarFile\n7\t"16.tar.gz"\n377\t"1.tar.gz"\n')
    df = pd.DataFrame({"harpnum": [7, 377, 9999]})
    out = manifest.attach_v4_archive(df, mapping)
    assert out["v4_archive"].tolist() == [16, 1, 0]


def test_manifest_roundtrip(tmp_path):
    df = pd.DataFrame({
        "harpnum": [377, 7],
        "t_rec": ["2011.02.15_00:00:00_TAI", "2011.02.15_00:12:00_TAI"],
        "noaa_ars": ["11158", ""],
        "noaa_num": [11158, 11159],
        "lon_fwt": [12.5, -3.25],
        "quality": [0, 0],
        "segment_path": ["/SUM/377/a.fits", "/SUM/7/b.fits"],
        "year": [2011, 2011],
        "split": ["train", "train"],
        "label_class": ["M", ""],
        "label_rank": [2, 0],
        "label_peak_flux": [1.2e-5, 0.0],
        "v4_archive": [1, 16],
    })
    path = tmp_path / "records.csv"
    manifest.write_manifest(df, path)
    back = manifest.read_manifest(path)
    assert list(back.columns) == list(manifest.MANIFEST_COLUMNS)
    for col in ("harpnum", "noaa_num", "quality", "year", "label_rank", "v4_archive"):
        assert back[col].dtype == "int64", col
    assert back["lon_fwt"].dtype == "float64"
    assert back["label_peak_flux"].dtype == "float64"
    assert back["label_peak_flux"].tolist() == [1.2e-5, 0.0]
    for col in ("t_rec", "noaa_ars", "label_class", "split", "segment_path"):
        assert pd.api.types.is_string_dtype(back[col]), col
    pd.testing.assert_frame_equal(back, df, check_dtype=False)
    assert back["noaa_ars"].tolist() == ["11158", ""]
    assert back["label_class"].tolist() == ["M", ""]


def test_build_manifest_end_to_end(tmp_path):
    mapping = tmp_path / "map.tab"
    mapping.write_text('Folder\tTarFile\n1\t"3.tar.gz"\n')
    # Every HARP also lists a record >= 24 h after its first ones (the series end), which the window rule needs;
    # the late records themselves are dropped, so 2 + 1 + 1 rows survive.
    recs = [_rec(1, "2011.02.15_00:00:00_TAI"), _rec(1, "2011.02.15_01:00:00_TAI"),
            _rec(1, "2011.02.16_02:00:00_TAI"),
            _rec(2, "2011.02.15_00:00:00_TAI"), _rec(2, "2011.02.16_00:00:00_TAI"),
            _rec(3, "2024.02.15_00:00:00_TAI"), _rec(3, "2024.02.16_00:00:00_TAI"),
            _rec(4, "2011.02.15_00:00:00_TAI", noaa_num=0), _rec(4, "2011.02.16_00:00:00_TAI", noaa_num=0)]
    flares = pd.DataFrame({"peak_time": [pd.Timestamp("2011-02-15 05:00")], "goes_class": ["M2.0"], "noaa_ar": [11158]})
    out = manifest.build_manifest(recs, flares, mapping, seed=0)
    assert list(out.columns) == list(manifest.MANIFEST_COLUMNS)
    assert isinstance(out.index, pd.RangeIndex)
    assert len(out) == 4
    assert out["t_rec"].tolist() == ["2011.02.15_00:00:00_TAI", "2011.02.15_01:00:00_TAI",
                                     "2011.02.15_00:00:00_TAI", "2024.02.15_00:00:00_TAI"]
    assert 4 not in set(out["harpnum"])  # noaa_num=0 is dropped by the filter before the split
    assert set(out["split"]) == {"train", "test"}
    harp1 = out[out["harpnum"] == 1]
    assert harp1["label_rank"].max() == 2
    assert (harp1["label_class"] == "M2.0").all()
    assert harp1["v4_archive"].iloc[0] == 3
    assert (out[out["harpnum"].isin([2, 3])]["v4_archive"] == 0).all()


def test_build_manifest_drops_duplicate_records(tmp_path):
    mapping = tmp_path / "map.tab"
    mapping.write_text('Folder\tTarFile\n1\t"3.tar.gz"\n')
    rec = _rec(1, "2011.02.15_00:00:00_TAI")
    # A flaring HARP, so sampling keeps it (a lone quiet HARP would be sampled away).
    flares = pd.DataFrame({"peak_time": [pd.Timestamp("2011-02-15 05:00")], "goes_class": ["M2.0"], "noaa_ar": [11158]})
    end = _rec(1, "2011.02.16_00:00:00_TAI")  # series end, so the first record has a complete 24 h window
    out = manifest.build_manifest([rec, rec, end], flares, mapping, seed=0)
    assert len(out) == 1


def test_listing_cache_float_round_trip_is_exact(tmp_path):
    lon = 0.1 + 0.2  # 0.30000000000000004: needs round-trip float parsing
    path = tmp_path / "c.csv"
    manifest.write_listing_cache([SharpRecord(1, "2011.02.15_00:00:00_TAI", "1", 1, lon, 0, "/p")], path)
    assert manifest.read_listing_cache(path)[0].lon_fwt == lon


def test_cache_and_manifest_writes_are_atomic(tmp_path):
    rec = _rec(1, "2011.02.15_00:00:00_TAI")
    listing = tmp_path / "a" / "listing.csv"
    manifest.write_listing_cache([rec], listing)
    assert not list(tmp_path.rglob("*.tmp"))
    assert manifest.read_listing_cache(listing)[0].harpnum == 1

    df = manifest.assign_split(manifest.records_to_frame([rec])).assign(label_class="", label_rank=0, label_peak_flux=0.0, v4_archive=0)
    out = tmp_path / "b" / "records.csv"
    manifest.write_manifest(df, out)
    assert not list(tmp_path.rglob("*.tmp"))
    assert manifest.read_manifest(out)["harpnum"].tolist() == [1]


def test_listing_cache_round_trips_types_nan_and_empty_strings(tmp_path):
    recs = [
        SharpRecord(7, "2011.02.15_00:00:00_TAI", "11158,11161", 11158, 12.5, 0, "/SUM/7/a.fits"),
        SharpRecord(8, "2011.02.15_01:00:00_TAI", "", 0, float("nan"), 1024, "/SUM/8/b.fits"),
    ]
    path = tmp_path / "cache" / "2011-02.csv"
    manifest.write_listing_cache(recs, path)
    back = manifest.read_listing_cache(path)
    assert len(back) == 2
    for a, b in zip(recs, back):
        assert type(b.harpnum) is int and type(b.noaa_num) is int and type(b.quality) is int
        assert type(b.lon_fwt) is float
        assert type(b.t_rec) is str and type(b.noaa_ars) is str and type(b.segment_path) is str
        assert (a.harpnum, a.t_rec, a.noaa_ars, a.noaa_num, a.quality, a.segment_path) == (
            b.harpnum, b.t_rec, b.noaa_ars, b.noaa_num, b.quality, b.segment_path)
    assert back[0].lon_fwt == 12.5
    assert math.isnan(back[1].lon_fwt)
    assert back[1].noaa_ars == ""


def test_drop_incomplete_windows_keeps_rows_with_full_horizon():
    recs = [_rec(1, f"2011.02.{15 + h // 24:02d}_{h % 24:02d}:00:00_TAI") for h in range(31)]  # 00:00 .. +30 h
    df = manifest.records_to_frame(recs)
    out = manifest.drop_incomplete_windows(df)
    assert len(out) == 7  # t <= last - 24 h
    assert out["t_rec"].iloc[-1] == "2011.02.15_06:00:00_TAI"
    # each HARP is judged against its own last record
    other = manifest.records_to_frame([_rec(2, "2011.02.15_00:00:00_TAI"), _rec(2, "2011.02.16_00:00:00_TAI")])
    both = manifest.drop_incomplete_windows(pd.concat([df, other], ignore_index=True))
    assert both["harpnum"].value_counts().to_dict() == {1: 7, 2: 1}


def test_drop_incomplete_windows_empty_frame():
    out = manifest.drop_incomplete_windows(manifest.records_to_frame([]))
    assert out.empty and list(out.columns) == list(manifest.records_to_frame([]).columns)


def test_build_manifest_logs_rows_dropped_by_window_rule(tmp_path, caplog):
    mapping = tmp_path / "map.tab"
    mapping.write_text('Folder\tTarFile\n1\t"3.tar.gz"\n')
    flares = pd.DataFrame({"peak_time": pd.to_datetime([]), "goes_class": pd.Series([], dtype=str),
                           "noaa_ar": pd.Series([], dtype="int64")})
    recs = [_rec(1, "2011.02.15_00:00:00_TAI"), _rec(1, "2011.02.15_01:00:00_TAI")]
    with caplog.at_level("INFO", logger="mtfsolarnet.manifest"):
        manifest.build_manifest(recs, flares, mapping, seed=0)
    assert any("dropped 2 of 2" in r.getMessage() for r in caplog.records)
