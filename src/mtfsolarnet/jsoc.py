"""Read-only access to JSOC SHARP records via jsoc_info and direct FITS download.

No export request (and therefore no registered email) is needed: `rs_list`
returns SUMS paths that are served directly under http://jsoc.stanford.edu.
"""
from __future__ import annotations

import io
import time
from dataclasses import dataclass

import numpy as np
import pandas as pd
import requests
from astropy.io import fits

from mtfsolarnet.constants import JSOC_SEGMENT, JSOC_SERIES

JSOC_BASE_URL = "http://jsoc.stanford.edu"
JSOC_INFO_URL = JSOC_BASE_URL + "/cgi-bin/ajax/jsoc_info"
KEYS = ("HARPNUM", "T_REC", "NOAA_ARS", "NOAA_NUM", "LON_FWT", "QUALITY")
RETRIES = 3
RETRY_SLEEP_S = 5.0


class JsocError(RuntimeError):
    pass


class TransientJsocError(JsocError):
    """Retries ran out on a server error, a 429 or a connection failure; a later run may succeed."""


@dataclass(frozen=True)
class SharpRecord:
    harpnum: int
    t_rec: str
    noaa_ars: str
    noaa_num: int
    lon_fwt: float
    quality: int
    segment_path: str


def record_set(start: str, end: str, harpnum: int | None = None, cadence: str = "1h") -> str:
    prime = "" if harpnum is None else str(harpnum)
    ds = f"{JSOC_SERIES}[{prime}][{start}-{end}@{cadence}]"
    if harpnum is None:
        ds += "[? NOAA_NUM > 0 ?]"
    return ds


def _get(session: requests.Session, url: str, **kwargs) -> requests.Response:
    last: Exception | None = None
    for attempt in range(RETRIES):
        try:
            r = session.get(url, timeout=120, **kwargs)
            r.raise_for_status()
            return r
        except requests.RequestException as exc:  # network hiccups are common on JSOC
            last = exc
            status = exc.response.status_code if isinstance(exc, requests.HTTPError) and exc.response is not None else None
            if status is not None and 400 <= status < 500 and status != 429:
                # Permanent client error (e.g. 404 for a purged segment): retrying only stalls the run.
                raise JsocError(f"GET {url} failed with HTTP {status}: {exc}") from exc
            if attempt < RETRIES - 1:
                time.sleep(RETRY_SLEEP_S * (attempt + 1))
    raise TransientJsocError(f"GET {url} failed after {RETRIES} attempts: {last}")


_SENTINELS = frozenset({"missing", "*", "nan"})


def _parse_int(value: str, default: int) -> int:
    """Parse hex, decimal or float-formatted integers; return `default` for sentinels."""
    value = value.strip()
    try:
        return int(value, 16) if value.lower().startswith("0x") else int(float(value))
    except (ValueError, OverflowError):
        return default


def _parse_float(value: str) -> float:
    try:
        return float(value)
    except ValueError:
        return float("nan")


def _clean_text(value: str) -> str:
    value = value.strip()
    return "" if value.lower() in _SENTINELS else value


def list_records(ds: str, session: requests.Session | None = None) -> list[SharpRecord]:
    session = session or requests.Session()
    params = {"op": "rs_list", "ds": ds, "key": ",".join(KEYS), "seg": JSOC_SEGMENT}
    response = _get(session, JSOC_INFO_URL, params=params)
    try:
        payload = response.json()
    except ValueError as exc:
        raise JsocError(f"jsoc_info returned non-JSON for {ds}: {response.text[:200]}") from exc
    if payload.get("status", 1) != 0:
        raise JsocError(f"jsoc_info error for {ds}: {payload}")
    if payload.get("count", 0) == 0:
        return []
    cols = {k["name"]: k["values"] for k in payload["keywords"]}
    segs = {s["name"]: s["values"] for s in payload["segments"]}[JSOC_SEGMENT]
    out = []
    for i in range(payload["count"]):
        out.append(SharpRecord(
            harpnum=_parse_int(cols["HARPNUM"][i], default=-1),
            t_rec=cols["T_REC"][i],
            noaa_ars=_clean_text(cols["NOAA_ARS"][i]),
            noaa_num=_parse_int(cols["NOAA_NUM"][i], default=0),
            lon_fwt=_parse_float(cols["LON_FWT"][i]),
            quality=_parse_int(cols["QUALITY"][i], default=0xFFFFFFFF),
            segment_path=segs[i],
        ))
    return out


def is_good_quality(quality: int) -> bool:
    return quality == 0


def download_segment(record: SharpRecord, session: requests.Session | None = None) -> bytes:
    """The raw FITS bytes of the record's magnetogram segment; nothing is written to disk."""
    return _get(session or requests.Session(), JSOC_BASE_URL + record.segment_path).content


def read_magnetogram(raw: bytes, source: str = "segment") -> np.ndarray:
    """The last 2-D image HDU of a (possibly tile-compressed) FITS file as float32."""
    with fits.open(io.BytesIO(raw), memmap=False) as hdul:
        image_hdus = [h for h in hdul if h.data is not None and getattr(h.data, "ndim", 0) == 2]
        if not image_hdus:
            raise JsocError(f"no 2-D image in {source}")
        return np.asarray(image_hdus[-1].data, dtype=np.float32)


def fetch_magnetogram(record: SharpRecord, session: requests.Session | None = None) -> np.ndarray:
    return read_magnetogram(download_segment(record, session), record.segment_path)


def t_rec_to_datetime(t_rec: str) -> pd.Timestamp:
    return pd.Timestamp(t_rec.replace("_TAI", "").replace("_", " ").replace(".", "-", 2))


def t_rec_to_token(t_rec: str) -> str:
    return t_rec_to_datetime(t_rec).strftime("%Y%m%d_%H%M%S")
