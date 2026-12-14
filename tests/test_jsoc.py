import io
import math

import numpy as np
import pytest
import responses
from astropy.io import fits

from mtfsolarnet import jsoc

RS_LIST_JSON = {
    "status": 0,
    "count": 2,
    "keywords": [
        {"name": "HARPNUM", "values": ["377", "377"]},
        {"name": "T_REC", "values": ["2011.02.15_00:00:00_TAI", "2011.02.15_01:00:00_TAI"]},
        {"name": "NOAA_ARS", "values": ["11158", "11158"]},
        {"name": "NOAA_NUM", "values": ["1", "1"]},
        {"name": "LON_FWT", "values": ["12.5", "13.0"]},
        {"name": "QUALITY", "values": ["0x00000000", "0x00000400"]},
    ],
    "segments": [{"name": "magnetogram", "values": ["/SUM1/D1/S00000/magnetogram.fits", "/SUM1/D1/S00001/magnetogram.fits"]}],
}


def test_record_set_strings():
    assert jsoc.record_set("2011.02.10_00:00:00_TAI", "2011.02.22_00:00:00_TAI", harpnum=377) == \
        "hmi.sharp_cea_720s[377][2011.02.10_00:00:00_TAI-2011.02.22_00:00:00_TAI@1h]"
    assert jsoc.record_set("2011.01.01_00:00:00_TAI", "2011.02.01_00:00:00_TAI").endswith("[? NOAA_NUM > 0 ?]")


@responses.activate
def test_list_records_parses_keywords_and_segments():
    responses.add(responses.GET, jsoc.JSOC_INFO_URL, json=RS_LIST_JSON)
    recs = jsoc.list_records("hmi.sharp_cea_720s[377][2011.02.15_00:00:00_TAI/2h@1h]")
    assert len(recs) == 2
    assert recs[0] == jsoc.SharpRecord(377, "2011.02.15_00:00:00_TAI", "11158", 1, 12.5, 0,
                                        "/SUM1/D1/S00000/magnetogram.fits")
    assert recs[1].quality == 0x400
    assert jsoc.is_good_quality(recs[0].quality) and not jsoc.is_good_quality(recs[1].quality)


@responses.activate
def test_list_records_raises_on_jsoc_error():
    responses.add(responses.GET, jsoc.JSOC_INFO_URL, json={"status": 1, "error": "bad query"})
    with pytest.raises(jsoc.JsocError):
        jsoc.list_records("hmi.sharp_cea_720s[0]")


@responses.activate
def test_fetch_magnetogram_reads_compressed_fits():
    data = np.arange(12, dtype=np.float32).reshape(3, 4) - 5
    buf = io.BytesIO()
    fits.HDUList([fits.PrimaryHDU(), fits.CompImageHDU(data)]).writeto(buf)
    responses.add(responses.GET, jsoc.JSOC_BASE_URL + "/SUM1/D1/S00000/magnetogram.fits", body=buf.getvalue())
    rec = jsoc.SharpRecord(377, "2011.02.15_00:00:00_TAI", "11158", 1, 12.5, 0, "/SUM1/D1/S00000/magnetogram.fits")
    out = jsoc.fetch_magnetogram(rec)
    assert out.dtype == np.float32 and np.allclose(out, data)


def test_t_rec_helpers():
    ts = jsoc.t_rec_to_datetime("2011.02.15_03:00:00_TAI")
    assert (ts.year, ts.month, ts.day, ts.hour) == (2011, 2, 15, 3)
    assert jsoc.t_rec_to_token("2011.02.15_03:00:00_TAI") == "20110215_030000"


@responses.activate
def test_list_records_tolerates_sentinel_keywords():
    payload = {
        "status": 0,
        "count": 3,
        "keywords": [
            {"name": "HARPNUM", "values": ["377", "377", "377"]},
            {"name": "T_REC", "values": ["2011.02.15_00:00:00_TAI", "2011.02.15_01:00:00_TAI",
                                         "2011.02.15_02:00:00_TAI"]},
            {"name": "NOAA_ARS", "values": ["11158", "MISSING", "11158"]},
            {"name": "NOAA_NUM", "values": ["1", "MISSING", "1"]},
            {"name": "LON_FWT", "values": ["12.5", "MISSING", "13.5"]},
            {"name": "QUALITY", "values": ["0x00000000", "*", "0x00000000"]},
        ],
        "segments": [{"name": "magnetogram", "values": ["/a.fits", "/b.fits", "/c.fits"]}],
    }
    responses.add(responses.GET, jsoc.JSOC_INFO_URL, json=payload)
    recs = jsoc.list_records("hmi.sharp_cea_720s[377][2011.02.15_00:00:00_TAI/3h@1h]")
    assert len(recs) == 3
    assert recs[1].noaa_ars == "" and recs[1].noaa_num == 0
    assert math.isnan(recs[1].lon_fwt)
    assert not jsoc.is_good_quality(recs[1].quality)
    for rec, lon in ((recs[0], 12.5), (recs[2], 13.5)):
        assert rec.noaa_ars == "11158" and rec.noaa_num == 1 and rec.lon_fwt == lon
        assert jsoc.is_good_quality(rec.quality)


@responses.activate
def test_list_records_raises_jsoc_error_on_non_json_body():
    responses.add(responses.GET, jsoc.JSOC_INFO_URL, body="<html>maintenance</html>", status=200)
    with pytest.raises(jsoc.JsocError, match="non-JSON"):
        jsoc.list_records("hmi.sharp_cea_720s[377]")


@responses.activate
def test_get_retries_three_times_then_raises(monkeypatch):
    sleep_calls = []
    monkeypatch.setattr(jsoc.time, "sleep", sleep_calls.append)
    responses.add(responses.GET, jsoc.JSOC_INFO_URL, status=503)
    with pytest.raises(jsoc.JsocError):
        jsoc.list_records("hmi.sharp_cea_720s[377]")
    assert len(responses.calls) == 3
    assert sleep_calls == [jsoc.RETRY_SLEEP_S, 2 * jsoc.RETRY_SLEEP_S]


@responses.activate
def test_get_does_not_retry_permanent_4xx(monkeypatch):
    sleep_calls = []
    monkeypatch.setattr(jsoc.time, "sleep", sleep_calls.append)
    responses.add(responses.GET, jsoc.JSOC_INFO_URL, status=404)
    with pytest.raises(jsoc.JsocError, match="404"):
        jsoc.list_records("hmi.sharp_cea_720s[377]")
    assert len(responses.calls) == 1
    assert sleep_calls == []


@responses.activate
def test_get_still_retries_429(monkeypatch):
    sleep_calls = []
    monkeypatch.setattr(jsoc.time, "sleep", sleep_calls.append)
    responses.add(responses.GET, jsoc.JSOC_INFO_URL, status=429)
    with pytest.raises(jsoc.JsocError):
        jsoc.list_records("hmi.sharp_cea_720s[377]")
    assert len(responses.calls) == 3


@responses.activate
def test_exhausted_retries_raise_transient_error(monkeypatch):
    monkeypatch.setattr(jsoc.time, "sleep", lambda s: None)
    responses.add(responses.GET, jsoc.JSOC_INFO_URL, status=503)
    with pytest.raises(jsoc.TransientJsocError):
        jsoc.list_records("hmi.sharp_cea_720s[377]")


@responses.activate
def test_exhausted_429_retries_raise_transient_error(monkeypatch):
    monkeypatch.setattr(jsoc.time, "sleep", lambda s: None)
    responses.add(responses.GET, jsoc.JSOC_INFO_URL, status=429)
    with pytest.raises(jsoc.TransientJsocError):
        jsoc.list_records("hmi.sharp_cea_720s[377]")


@responses.activate
def test_permanent_4xx_is_not_transient(monkeypatch):
    monkeypatch.setattr(jsoc.time, "sleep", lambda s: None)
    responses.add(responses.GET, jsoc.JSOC_INFO_URL, status=404)
    with pytest.raises(jsoc.JsocError) as info:
        jsoc.list_records("hmi.sharp_cea_720s[377]")
    assert not isinstance(info.value, jsoc.TransientJsocError)


def test_read_magnetogram_rejects_fits_without_image():
    buf = io.BytesIO()
    fits.HDUList([fits.PrimaryHDU()]).writeto(buf)
    with pytest.raises(jsoc.JsocError, match="no 2-D image in /x.fits"):
        jsoc.read_magnetogram(buf.getvalue(), "/x.fits")
