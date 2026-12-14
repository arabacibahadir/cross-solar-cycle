"""GOES flare catalog (SWPC daily event reports) and 24-hour maximum-class labels."""
from __future__ import annotations

import logging
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import requests

from mtfsolarnet import jsoc
from mtfsolarnet.constants import FORECAST_HORIZON_H, GOES_LEGACY_SCALING, GOES_UNSCALED_FROM
from mtfsolarnet.jsoc import t_rec_to_datetime
from mtfsolarnet.store import atomic_write_text

# NCEI archive of SWPC's daily "edited events" reports (ftp.swpc.noaa.gov times out from some networks).
SWPC_REPORTS_URL = "https://www.ngdc.noaa.gov/stp/space-weather/swpc-products/daily_reports/solar_event_reports"
SWPC_REGION_OFFSET = 10000  # reports give NOAA region numbers modulo 10000 (numbering passed 10000 in 2002)
_REPORT_FILE = re.compile(r'href="(\d{8})events\.txt"')
_TIME = re.compile(r"[ABU]?(\d{2})(\d{2})")
_REGION = re.compile(r"\d{4}")
FLARE_COLUMNS = ["peak_time", "goes_class", "noaa_ar"]
RANKS = {"C": 1, "M": 2, "X": 3}
FLUX_BASE = {"A": 1e-8, "B": 1e-7, "C": 1e-6, "M": 1e-5, "X": 1e-4}  # W/m^2 at magnitude 1.0
_CLASS_PATTERN = re.compile(r"([ABCMX])(\d+(?:\.\d*)?|\.\d+)?")
_RANK_THRESHOLDS = ((1e-4, 3), (1e-5, 2), (1e-6, 1))
_RANK_TOLERANCE = 1e-9

_UNSCALED_FROM = pd.Timestamp(GOES_UNSCALED_FROM)

log = logging.getLogger(__name__)


def goes_class_rank(goes_class: str) -> int:
    return RANKS.get(goes_class.strip()[:1].upper(), 0) if goes_class else 0


def goes_peak_flux(goes_class: str, peak_time: pd.Timestamp) -> float:
    """True peak flux in W/m^2 of a catalog class string; 0.0 when empty or malformed (never raises).

    Classes of flares peaking before GOES_UNSCALED_FROM carry NOAA's 0.7 GOES-13/15 scaling and are
    divided by it (a 2014 "C8.4" is a true 1.2e-5 W/m^2).
    """
    match = _CLASS_PATTERN.fullmatch(goes_class.strip().upper()) if isinstance(goes_class, str) else None
    if match is None:
        return 0.0
    flux = FLUX_BASE[match[1]] * (float(match[2]) if match[2] else 1.0)
    return flux / GOES_LEGACY_SCALING if peak_time < _UNSCALED_FROM else flux


def flux_rank(flux: float) -> int:
    """3 for >= X (1e-4 W/m^2), 2 for >= M, 1 for >= C, else 0; a tiny relative tolerance absorbs float error."""
    for threshold, rank in _RANK_THRESHOLDS:
        if flux >= threshold * (1 - _RANK_TOLERANCE):
            return rank
    return 0


def parse_noaa_ars(noaa_ars: str) -> frozenset[int]:
    if not noaa_ars or not noaa_ars.strip():
        return frozenset()
    return frozenset(int(x) for x in noaa_ars.split(",") if x.strip())


def _hhmm(token: str) -> tuple[int, int] | None:
    match = _TIME.fullmatch(token)
    return (int(match[1]), int(match[2])) if match else None


def _empty_flares() -> pd.DataFrame:
    return pd.DataFrame({"peak_time": pd.to_datetime(pd.Series([], dtype="object")),
                         "goes_class": pd.Series([], dtype=str), "noaa_ar": pd.Series([], dtype="int64")})


def parse_swpc_events(text: str, day: pd.Timestamp) -> pd.DataFrame:
    """GOES 1-8 A X-ray events (XRA) of one daily SWPC events report as peak_time, goes_class, noaa_ar.

    The peak time is the event maximum (the begin time when the maximum is missing), moved to the next day
    when it is earlier than the begin time. Time prefixes (A after, B before, U uncertain) are ignored.
    Events without a region number get noaa_ar 0; see ``regional_flares``.
    """
    rows = []
    for line in text.splitlines():
        tok = line.split()
        if "XRA" not in tok or line.startswith(("#", ":")):
            continue
        i = tok.index("XRA")
        if len(tok) < i + 3 or tok[i + 1] != "1-8A" or not _CLASS_PATTERN.fullmatch(tok[i + 2]):
            continue
        times = tok[2:5] if tok[1] == "+" else tok[1:4]
        begin, peak = _hhmm(times[0]), _hhmm(times[1])
        when = peak or begin
        if when is None:
            continue
        peak_time = day.normalize() + pd.Timedelta(hours=when[0], minutes=when[1])
        if peak is not None and begin is not None and peak < begin:
            peak_time += pd.Timedelta(days=1)
        region = tok[-1] if len(tok) >= i + 5 and _REGION.fullmatch(tok[-1]) else None
        rows.append((peak_time, tok[i + 2], SWPC_REGION_OFFSET + int(region) if region else 0))
    if not rows:
        return _empty_flares()
    out = pd.DataFrame(rows, columns=FLARE_COLUMNS)
    out["noaa_ar"] = out["noaa_ar"].astype("int64")
    return out


def fetch_swpc_month(year: int, month: int, session: requests.Session | None = None, workers: int = 4) -> pd.DataFrame:
    """All XRA events of one month from the NCEI copy of the SWPC daily reports, sorted by peak time.

    Requests go through ``jsoc._get`` (retries on server errors); a month without report files raises JsocError.
    """
    base = f"{SWPC_REPORTS_URL}/{year}/{month:02d}/"
    listing = jsoc._get(session or requests.Session(), base).text
    days = sorted(set(_REPORT_FILE.findall(listing)))
    if not days:
        raise jsoc.JsocError(f"no event reports listed at {base}")
    local = threading.local()

    def one_day(stamp: str) -> pd.DataFrame:
        if not hasattr(local, "session"):
            local.session = requests.Session()
        text = jsoc._get(local.session, f"{base}{stamp}events.txt").text
        return parse_swpc_events(text, pd.Timestamp(stamp))

    with ThreadPoolExecutor(max_workers=workers) as pool:
        frames = [f for f in pool.map(one_day, days) if len(f)]
    if not frames:
        return _empty_flares()
    return pd.concat(frames).sort_values("peak_time", kind="stable").reset_index(drop=True)


def regional_flares(flares: pd.DataFrame) -> pd.DataFrame:
    """Flares with a NOAA region (the only ones that can label a HARP); logs how many were dropped."""
    kept = flares[flares["noaa_ar"] > 0].reset_index(drop=True)
    log.info("SWPC flares: dropped %d of %d without a NOAA region", len(flares) - len(kept), len(flares))
    return kept


def label_records(records: pd.DataFrame, flares: pd.DataFrame, horizon_h: int = FORECAST_HORIZON_H) -> pd.DataFrame:
    """Label each record with the flare of largest true peak flux in (t, t + horizon] over its NOAA ARs.

    `label_class` is that flare's catalog string, `label_peak_flux` its true flux (0.0 without a flare) and
    `label_rank` is derived from the flux (`flux_rank`), never from the catalog letter (see `goes_peak_flux`).
    """
    out = records.copy()
    flares = flares.assign(flux=[goes_peak_flux(c, t) for c, t in zip(flares["goes_class"], flares["peak_time"])])
    flares = flares.sort_values("peak_time")
    by_ar = {ar: g for ar, g in flares.groupby("noaa_ar")}
    horizon = pd.Timedelta(hours=horizon_h)
    classes, fluxes = [], []
    for t_rec, noaa_ars in zip(out["t_rec"], out["noaa_ars"]):
        t0 = t_rec_to_datetime(t_rec)
        best_class, best_flux = "", 0.0
        for ar in parse_noaa_ars(noaa_ars):
            g = by_ar.get(ar)
            if g is None:
                continue
            window = g[(g["peak_time"] > t0) & (g["peak_time"] <= t0 + horizon)]
            for cls, flux in zip(window["goes_class"], window["flux"]):
                if flux > best_flux:
                    best_class, best_flux = cls, float(flux)
        classes.append(best_class)
        fluxes.append(best_flux)
    out["label_class"] = pd.Series(classes, index=out.index, dtype="string")
    out["label_rank"] = pd.Series([flux_rank(f) for f in fluxes], index=out.index, dtype="int64")
    out["label_peak_flux"] = pd.Series(fluxes, index=out.index, dtype="float64")
    return out


def write_flares_cache(flares: pd.DataFrame, path: str | Path) -> None:
    atomic_write_text(path, flares[FLARE_COLUMNS].to_csv(index=False))


def read_flares_cache(path: str | Path) -> pd.DataFrame:
    """Inverse of `write_flares_cache`: naive `peak_time`, `goes_class` as str ("" preserved), int64 `noaa_ar`."""
    df = pd.read_csv(path, dtype={"goes_class": str, "noaa_ar": "int64"}, keep_default_na=False)
    df["peak_time"] = pd.to_datetime(df["peak_time"])  # explicit so a zero-row file still yields datetime64
    return df[["peak_time", "goes_class", "noaa_ar"]]
