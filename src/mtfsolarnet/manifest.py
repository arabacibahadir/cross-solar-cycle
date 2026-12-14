"""records.csv: one row per (HARPNUM, T_REC) with split, label and V4 archive."""
from __future__ import annotations

import logging
from collections.abc import Collection, Mapping
from pathlib import Path

import numpy as np
import pandas as pd

from mtfsolarnet.constants import FORECAST_HORIZON_H, MAX_ABS_LON_DEG, NON_FLARING_SAMPLE_RATIO, SPLIT_YEARS
from mtfsolarnet.jsoc import SharpRecord, is_good_quality, t_rec_to_datetime
from mtfsolarnet.labels import label_records
from mtfsolarnet.store import atomic_write_text

log = logging.getLogger(__name__)

MANIFEST_COLUMNS = (
    "harpnum", "t_rec", "noaa_ars", "noaa_num", "lon_fwt", "quality", "segment_path",
    "year", "split", "label_class", "label_rank", "label_peak_flux", "v4_archive",
)

_RECORD_COLUMNS = ["harpnum", "t_rec", "noaa_ars", "noaa_num", "lon_fwt", "quality", "segment_path"]


def records_to_frame(records: list[SharpRecord]) -> pd.DataFrame:
    return pd.DataFrame([r.__dict__ for r in records], columns=_RECORD_COLUMNS)


def drop_incomplete_windows(df: pd.DataFrame, horizon_h: int = FORECAST_HORIZON_H) -> pd.DataFrame:
    """Keep only rows whose full forecast window lies inside their HARP's listing.

    A record at time t is kept only if t + horizon_h <= the HARP's last listed T_REC. The listing ends at each
    span's end, so this also removes records whose window runs past the end of the flare catalog; their label
    would otherwise be an unobserved "no flare". Call it on the unfiltered listing, before `filter_records`.
    """
    if df.empty:
        return df.reset_index(drop=True)
    times = df["t_rec"].map({t: t_rec_to_datetime(t) for t in df["t_rec"].unique()})
    last = times.groupby(df["harpnum"]).transform("max")
    return df[times + pd.Timedelta(hours=horizon_h) <= last].reset_index(drop=True)


def filter_records(df: pd.DataFrame) -> pd.DataFrame:
    good = df["quality"].map(is_good_quality).astype(bool)
    # NaN longitudes (JSOC sentinel) compare False and are therefore dropped.
    keep = (df["noaa_num"] > 0) & (df["lon_fwt"].abs() <= MAX_ABS_LON_DEG) & good
    return df[keep].reset_index(drop=True)


def _split_of(year: int, spans: Mapping[str, tuple[int, int]]) -> str | None:
    for name, (start, end) in spans.items():
        if start <= year <= end:
            return name
    return None


def assign_split(df: pd.DataFrame, spans: Mapping[str, tuple[int, int]] = SPLIT_YEARS) -> pd.DataFrame:
    """Add per-row `year` and a HARP-level `split` (a HARP belongs to exactly one split).

    The split is the span of `spans` containing the year of the HARP's earliest `t_rec`; all rows of the HARP
    receive it, even rows whose own year spills past the span. HARPs starting outside every span are dropped whole.
    """
    out = df.copy()
    out["year"] = pd.Series([t_rec_to_datetime(t).year for t in out["t_rec"]], index=out.index, dtype="int64")
    first_year = out.groupby("harpnum")["year"].transform("min")
    out["split"] = pd.Series([_split_of(y, spans) for y in first_year], index=out.index, dtype="object")
    return out[out["split"].notna()].reset_index(drop=True)


def sample_harps(df: pd.DataFrame, seed: int, ratio: int = NON_FLARING_SAMPLE_RATIO) -> pd.DataFrame:
    """Keep every flaring HARP and `ratio` times as many sampled quiet HARPs in train/val; test is untouched."""
    rng = np.random.default_rng(seed)
    keep_parts = [df[df["split"] == "test"]]
    for split in ("train", "val"):
        part = df[df["split"] == split]
        if part.empty:
            continue
        max_rank = part.groupby("harpnum")["label_rank"].max()
        # Sorted ids make the draw independent of input row order.
        flaring = np.sort(max_rank[max_rank >= 1].index.to_numpy())
        quiet = np.sort(max_rank[max_rank == 0].index.to_numpy())
        n_quiet = min(len(quiet), ratio * len(flaring))
        chosen = rng.choice(quiet, size=n_quiet, replace=False) if n_quiet > 0 else quiet[:0]
        keep_parts.append(part[part["harpnum"].isin(np.concatenate([flaring, chosen]))])
    keep_parts = [p for p in keep_parts if not p.empty]
    if not keep_parts:
        return df.iloc[0:0].reset_index(drop=True)
    sort_keys = [c for c in ("harpnum", "t_rec") if c in df.columns]
    return pd.concat(keep_parts).sort_values(sort_keys, kind="stable").reset_index(drop=True)


def attach_v4_archive(df: pd.DataFrame, mapping_path: str | Path) -> pd.DataFrame:
    mapping = pd.read_csv(mapping_path, sep="\t")
    archive = mapping["TarFile"].astype(str).str.strip('"').str.replace(".tar.gz", "", regex=False).astype(int)
    lookup = dict(zip(mapping["Folder"].astype(int), archive))
    out = df.copy()
    out["v4_archive"] = out["harpnum"].map(lookup).fillna(0).astype(int)
    return out


def write_manifest(df: pd.DataFrame, path: str | Path) -> None:
    atomic_write_text(path, df[list(MANIFEST_COLUMNS)].to_csv(index=False))


def read_manifest(path: str | Path) -> pd.DataFrame:
    return pd.read_csv(path, dtype={"t_rec": str, "noaa_ars": str, "label_class": str}, keep_default_na=False,
                       float_precision="round_trip")


def build_manifest(records: list[SharpRecord], flares: pd.DataFrame, mapping_path, seed: int,
                   spans: Mapping[str, tuple[int, int]] = SPLIT_YEARS,
                   exclude_harps: Collection[int] = ()) -> pd.DataFrame:
    """`exclude_harps` drops HARPs that another manifest already holds (a HARP crossing a span boundary)."""
    # JSOC [a-b@1h] ranges may include the end point, so adjacent month listings can share a boundary record.
    df = records_to_frame(records).drop_duplicates(["harpnum", "t_rec"]).reset_index(drop=True)
    n_listed = len(df)
    df = drop_incomplete_windows(df)
    log.info("dropped %d of %d listed rows whose %d h window passes the end of the HARP's series",
             n_listed - len(df), n_listed, FORECAST_HORIZON_H)
    df = df[~df["harpnum"].isin(set(exclude_harps))].reset_index(drop=True)
    df = assign_split(filter_records(df), spans)
    df = label_records(df, flares)
    df = sample_harps(df, seed=seed)
    df = attach_v4_archive(df, mapping_path)
    return df[list(MANIFEST_COLUMNS)].reset_index(drop=True)


_LISTING_DTYPES = {
    "harpnum": "int64", "t_rec": str, "noaa_ars": str, "noaa_num": "int64",
    "lon_fwt": "float64", "quality": "int64", "segment_path": str,
}


def write_listing_cache(records: list[SharpRecord], path: str | Path) -> None:
    """Persist one JSOC listing (e.g. one month) as CSV so interrupted runs can resume."""
    atomic_write_text(path, records_to_frame(records).to_csv(index=False))


def read_listing_cache(path: str | Path) -> list[SharpRecord]:
    """Inverse of `write_listing_cache`: exact field types, NaN longitudes kept, empty `noaa_ars` kept as ""."""
    df = pd.read_csv(path, dtype=_LISTING_DTYPES, keep_default_na=False, na_values={"lon_fwt": [""]},
                     float_precision="round_trip")
    return [
        SharpRecord(int(r.harpnum), r.t_rec, r.noaa_ars, int(r.noaa_num), float(r.lon_fwt), int(r.quality), r.segment_path)
        for r in df.itertuples(index=False)
    ]
