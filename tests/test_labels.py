import pandas as pd
import pytest
import responses

from mtfsolarnet import labels


def test_goes_class_rank():
    assert [labels.goes_class_rank(c) for c in ["", "B5.0", "C1.0", "M1.5", "X2.2"]] == [0, 0, 1, 2, 3]


def test_parse_noaa_ars():
    assert labels.parse_noaa_ars("11158,11161") == frozenset({11158, 11161})
    assert labels.parse_noaa_ars("") == frozenset()


def _records(t_recs, noaa_ars="11158"):
    return pd.DataFrame({"t_rec": t_recs, "noaa_ars": [noaa_ars] * len(t_recs)})


def _flares(rows):
    return pd.DataFrame(rows, columns=["peak_time", "goes_class", "noaa_ar"]).assign(
        peak_time=lambda d: pd.to_datetime(d["peak_time"]))


def test_label_is_max_class_in_window():
    recs = _records(["2011.02.15_00:00:00_TAI"])
    flares = _flares([("2011-02-15 01:44", "X2.2", 11158), ("2011-02-15 10:00", "M1.0", 11158)])
    out = labels.label_records(recs, flares)
    assert out.loc[0, "label_class"] == "X2.2" and out.loc[0, "label_rank"] == 3


def test_window_is_left_open_right_closed():
    recs = _records(["2011.02.15_00:00:00_TAI"])
    at_start = _flares([("2011-02-15 00:00", "M1.0", 11158)])
    at_end = _flares([("2011-02-16 00:00", "M1.0", 11158)])
    assert labels.label_records(recs, at_start).loc[0, "label_rank"] == 0
    assert labels.label_records(recs, at_end).loc[0, "label_rank"] == 2


def test_label_uses_union_of_noaa_numbers():
    recs = _records(["2011.02.15_00:00:00_TAI"], noaa_ars="11158,11161")
    flares = _flares([("2011-02-15 05:00", "C3.0", 11161)])
    assert labels.label_records(recs, flares).loc[0, "label_rank"] == 1


def test_multi_ar_takes_max_across_regions():
    recs = _records(["2011.02.15_00:00:00_TAI"], noaa_ars="11158,11161")
    flares = _flares([("2011-02-15 05:00", "C3.0", 11161), ("2011-02-15 06:00", "M1.0", 11158)])
    out = labels.label_records(recs, flares)
    assert out.loc[0, "label_class"] == "M1.0" and out.loc[0, "label_rank"] == 2


def test_empty_records_keep_label_dtypes():
    recs = _records([])
    flares = _flares([("2011-02-15 05:00", "X1.0", 11158)])
    out = labels.label_records(recs, flares)
    assert len(out) == 0
    assert pd.api.types.is_string_dtype(out["label_class"])
    assert pd.api.types.is_integer_dtype(out["label_rank"])


def test_other_regions_do_not_label():
    recs = _records(["2011.02.15_00:00:00_TAI"])
    flares = _flares([("2011-02-15 05:00", "X1.0", 99999)])
    assert labels.label_records(recs, flares).loc[0, "label_rank"] == 0


def test_flares_cache_round_trip_preserves_dtypes_and_empty_class(tmp_path):
    flares = pd.DataFrame({
        "peak_time": pd.to_datetime(["2011-02-15 01:56:00", "2011-02-15 05:00:00"]),
        "goes_class": ["X2.2", ""],
        "noaa_ar": [11158, 11161],
    })
    path = tmp_path / "labels" / "flares.csv"
    labels.write_flares_cache(flares, path)
    back = labels.read_flares_cache(path)
    assert list(back.columns) == ["peak_time", "goes_class", "noaa_ar"]
    assert str(back["peak_time"].dtype).startswith("datetime64") and back["peak_time"].dt.tz is None
    assert back["noaa_ar"].dtype == "int64"
    assert back["goes_class"].tolist() == ["X2.2", ""]
    assert back["peak_time"].tolist() == flares["peak_time"].tolist()
    assert back["noaa_ar"].tolist() == [11158, 11161]
    assert [labels.goes_class_rank(c) for c in back["goes_class"]] == [3, 0]


def test_flares_cache_empty_frame_round_trip(tmp_path):
    empty = pd.DataFrame({"peak_time": pd.to_datetime([]), "goes_class": pd.Series([], dtype=str),
                          "noaa_ar": pd.Series([], dtype="int64")})
    path = tmp_path / "flares.csv"
    labels.write_flares_cache(empty, path)
    assert not list(tmp_path.glob("*.tmp"))
    back = labels.read_flares_cache(path)
    assert len(back) == 0
    assert str(back["peak_time"].dtype).startswith("datetime64")
    assert back["noaa_ar"].dtype == "int64"
    assert list(back.columns) == ["peak_time", "goes_class", "noaa_ar"]


def test_goes_peak_flux_applies_legacy_scaling_before_goes16():
    ts14, ts23 = pd.Timestamp("2014-06-01"), pd.Timestamp("2023-06-01")
    assert labels.goes_peak_flux("C8.4", ts14) == pytest.approx(1.2e-5)
    assert labels.goes_peak_flux("C8.4", ts23) == pytest.approx(8.4e-6)
    assert labels.goes_peak_flux("X", ts23) == pytest.approx(1e-4)  # bare letter has magnitude 1.0
    assert labels.goes_peak_flux("B2.0", ts23) == pytest.approx(2e-7)
    assert labels.goes_peak_flux("A1.0", ts23) == pytest.approx(1e-8)
    # SWPC switched its primary X-ray sensor to GOES-16 on 2019-12-09; earlier classes carry the 0.7 scaling.
    assert labels.goes_peak_flux("C1.0", pd.Timestamp("2019-12-08 23:59")) == pytest.approx(1e-6 / 0.7)
    assert labels.goes_peak_flux("C1.0", pd.Timestamp("2019-12-09")) == pytest.approx(1e-6)


@pytest.mark.parametrize("bad", ["", "C1.0abc", "Z3.0", "1.0", "M-"])
def test_goes_peak_flux_malformed_never_raises(bad):
    flux = labels.goes_peak_flux(bad, pd.Timestamp("2023-01-01"))
    assert flux == 0.0


def test_flux_rank_thresholds_with_tolerance():
    assert [labels.flux_rank(f) for f in (0.0, 9.9e-7, 1e-6, 9.9e-6, 1e-5, 9.9e-5, 1e-4, 5e-3)] == [0, 0, 1, 1, 2, 2, 3, 3]
    assert labels.flux_rank(labels.goes_peak_flux("M1.0", pd.Timestamp("2023-01-01"))) == 2
    assert labels.flux_rank(labels.goes_peak_flux("X1.0", pd.Timestamp("2023-01-01"))) == 3
    assert labels.flux_rank(labels.goes_peak_flux("C1.0", pd.Timestamp("2023-01-01"))) == 1


def test_label_2014_c84_is_true_m_class():
    recs = _records(["2014.06.01_00:00:00_TAI"])
    out = labels.label_records(recs, _flares([("2014-06-01 05:00", "C8.4", 11158)]))
    assert out.loc[0, "label_rank"] == 2 and out.loc[0, "label_class"] == "C8.4"
    assert out.loc[0, "label_peak_flux"] == pytest.approx(1.2e-5)
    assert out["label_peak_flux"].dtype == "float64"


def test_label_2023_c84_is_c_class():
    recs = _records(["2023.06.01_00:00:00_TAI"])
    out = labels.label_records(recs, _flares([("2023-06-01 05:00", "C8.4", 11158)]))
    assert out.loc[0, "label_rank"] == 1 and out.loc[0, "label_peak_flux"] == pytest.approx(8.4e-6)


def test_label_2023_m10_is_exactly_rank_2():
    recs = _records(["2023.06.01_00:00:00_TAI"])
    out = labels.label_records(recs, _flares([("2023-06-01 05:00", "M1.0", 11158)]))
    assert out.loc[0, "label_rank"] == 2


def test_label_picks_largest_true_flux_in_window():
    recs = _records(["2014.06.01_00:00:00_TAI"])
    flares = _flares([("2014-06-01 03:00", "C9.9", 11158), ("2014-06-01 05:00", "M1.0", 11158)])
    out = labels.label_records(recs, flares)
    assert out.loc[0, "label_class"] == "M1.0" and out.loc[0, "label_rank"] == 2


def test_label_without_flare_has_zero_flux():
    recs = _records(["2014.06.01_00:00:00_TAI"])
    out = labels.label_records(recs, _flares([("2014-06-05 05:00", "M1.0", 11158)]))
    assert out.loc[0, "label_peak_flux"] == 0.0 and out.loc[0, "label_class"] == ""
    assert out["label_peak_flux"].dtype == "float64"


def test_label_malformed_class_does_not_raise():
    recs = _records(["2023.06.01_00:00:00_TAI"])
    out = labels.label_records(recs, _flares([("2023-06-01 05:00", "C1.0abc", 11158)]))
    assert out.loc[0, "label_peak_flux"] == 0.0 and out.loc[0, "label_rank"] == 0


REPORT = """:Product: 20220510events.txt
:Date: 2022 05 10
#Event    Begin    Max       End  Obs  Q  Type  Loc/Frq   Particulars       Reg#
#-------------------------------------------------------------------------------

4600       0006   ////      0006  PAL  C   RSP  025-052   III/1                 
4610 +     0135   0151      0206  G16  5   XRA  1-8A      C1.6    2.7E-03   3007
4690 +     0746   0755      0805  G16  5   XRA  1-8A      C2.9    2.4E-03       
4790 +     1350   1355      1359  G16  5   XRA  1-8A      X1.5    3.1E-02   3006
4791       1350   1355      1359  G16  5   XRS  0.5-4A    ////    ////      3006
8930 +    A1846  U1923     A1945  G16  5   XRA  1-8A      C1.2    3.3E-03   3007
4950 +     2119   ////      2255  G16  5   XRA  1-8A      M2.1    4.7E-03   3007
 260       2354   0025      0107  G16  5   XRA  1-8A      C2.8    1.4E-02   3006
"""


def test_parse_swpc_events_reads_xra_lines_only():
    out = labels.parse_swpc_events(REPORT, pd.Timestamp("2022-05-10"))
    assert list(out.columns) == ["peak_time", "goes_class", "noaa_ar"]
    assert out["goes_class"].tolist() == ["C1.6", "C2.9", "X1.5", "C1.2", "M2.1", "C2.8"]


def test_parse_swpc_events_adds_10000_to_region_and_keeps_missing_as_zero():
    out = labels.parse_swpc_events(REPORT, pd.Timestamp("2022-05-10"))
    assert out["noaa_ar"].tolist() == [13007, 0, 13006, 13007, 13007, 13006]
    assert out["noaa_ar"].dtype == "int64"


def test_parse_swpc_events_peak_time_handles_prefixes_missing_max_and_midnight():
    out = labels.parse_swpc_events(REPORT, pd.Timestamp("2022-05-10")).set_index("goes_class")["peak_time"]
    assert out["C1.6"] == pd.Timestamp("2022-05-10 01:51")
    assert out["C1.2"] == pd.Timestamp("2022-05-10 19:23")  # 'U' (uncertain) prefix stripped
    assert out["M2.1"] == pd.Timestamp("2022-05-10 21:19")  # no maximum: fall back to begin
    assert out["C2.8"] == pd.Timestamp("2022-05-11 00:25")  # maximum after midnight


def test_parse_swpc_events_without_events_has_typed_empty_frame():
    out = labels.parse_swpc_events(":Product: x\n#Event Begin\n", pd.Timestamp("2022-05-10"))
    assert len(out) == 0
    assert str(out["peak_time"].dtype).startswith("datetime64") and out["noaa_ar"].dtype == "int64"


LISTING = '<a href="?C=N;O=D">Name</a> <a href="20220510events.txt">x</a> <a href="20220511events.txt">y</a>'


@responses.activate
def test_fetch_swpc_month_lists_and_parses_every_day():
    base = labels.SWPC_REPORTS_URL + "/2022/05/"
    responses.add(responses.GET, base, body=LISTING)
    responses.add(responses.GET, base + "20220510events.txt", body=REPORT)
    responses.add(responses.GET, base + "20220511events.txt",
                  body="4610 +     0135   0151      0206  G16  5   XRA  1-8A      M1.0    2.7E-03   3007\n")
    out = labels.fetch_swpc_month(2022, 5, workers=2)
    assert len(out) == 7
    assert out["peak_time"].is_monotonic_increasing
    assert out.iloc[-1]["goes_class"] == "M1.0" and out.iloc[-1]["peak_time"] == pd.Timestamp("2022-05-11 01:51")


@responses.activate
def test_fetch_swpc_month_retries_server_errors(monkeypatch):
    monkeypatch.setattr(labels.jsoc.time, "sleep", lambda s: None)
    base = labels.SWPC_REPORTS_URL + "/2022/05/"
    responses.add(responses.GET, base, status=503)
    responses.add(responses.GET, base, body='<a href="20220510events.txt">x</a>')
    responses.add(responses.GET, base + "20220510events.txt", body=REPORT)
    assert len(labels.fetch_swpc_month(2022, 5)) == 6


@responses.activate
def test_fetch_swpc_month_without_files_raises():
    responses.add(responses.GET, labels.SWPC_REPORTS_URL + "/2022/05/", body="<html>empty</html>")
    with pytest.raises(labels.jsoc.JsocError, match="no event reports"):
        labels.fetch_swpc_month(2022, 5)


def test_regional_flares_drops_and_logs_events_without_region(caplog):
    flares = labels.parse_swpc_events(REPORT, pd.Timestamp("2022-05-10"))
    with caplog.at_level("INFO", logger="mtfsolarnet.labels"):
        out = labels.regional_flares(flares)
    assert len(out) == 5 and (out["noaa_ar"] > 0).all()
    assert any("dropped 1 of 6" in r.getMessage() for r in caplog.records)
    assert out.index.tolist() == list(range(5))


def test_swpc_flares_label_records_end_to_end():
    flares = labels.regional_flares(labels.parse_swpc_events(REPORT, pd.Timestamp("2022-05-10")))
    recs = _records(["2022.05.10_13:00:00_TAI"], noaa_ars="13006")
    out = labels.label_records(recs, flares)
    assert out.loc[0, "label_class"] == "X1.5" and out.loc[0, "label_rank"] == 3
