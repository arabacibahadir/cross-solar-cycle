"""P1: list JSOC records month by month, fetch SWPC flares month by month, build and write records.csv."""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pandas as pd
import requests

from mtfsolarnet import jsoc, labels, manifest
from mtfsolarnet.constants import MINIMUM_YEARS, SPLIT_YEARS

MAPPING = Path(__file__).resolve().parents[1] / "data_refs" / "folder_mapping_v1.tab"


def month_starts(spans=SPLIT_YEARS) -> list[pd.Timestamp]:
    out = []
    for start, end in spans.values():
        out.extend(pd.date_range(f"{start}-01-01", f"{end}-12-01", freq="MS"))
    return sorted(out)


def label_months(spans=SPLIT_YEARS) -> list[pd.Timestamp]:
    """Months whose flares can label a record: every listed month plus the month after each split span."""
    after = [pd.Timestamp(f"{end + 1}-01-01") for _, end in spans.values()]
    return sorted(set(month_starts(spans)) | set(after))


def load_flares(root: Path, session: requests.Session, spans=SPLIT_YEARS) -> pd.DataFrame:
    """SWPC flares with a NOAA region for all label months, cached per finished month under labels/swpc_events."""
    cache = root / "labels" / "swpc_events"
    cache.mkdir(parents=True, exist_ok=True)
    this_month = pd.Timestamp.now(tz="UTC").tz_localize(None).normalize().replace(day=1)
    parts = []
    for m in label_months(spans):
        path = cache / f"{m:%Y-%m}.csv"
        if path.exists():
            parts.append(labels.read_flares_cache(path))
            continue
        month = labels.fetch_swpc_month(m.year, m.month, session=session)
        if m < this_month:  # a month still in progress must be fetched again next time
            labels.write_flares_cache(month, path)
        logging.info("SWPC %s: %d X-ray events, %d without a region", m.strftime("%Y-%m"), len(month),
                     int((month["noaa_ar"] == 0).sum()))
        parts.append(month)
    flares = pd.concat(parts).drop_duplicates().sort_values("peak_time", kind="stable")
    return labels.regional_flares(flares)


def split_summary(df: pd.DataFrame) -> pd.DataFrame:
    by_harp = df.groupby(["split", "harpnum"])["label_rank"].max()
    g = df.groupby("split")
    out = pd.DataFrame({
        "harps": g["harpnum"].nunique(),
        "records": g.size(),
        "c_harps": (by_harp >= 1).groupby("split").sum(),
        "m_harps": (by_harp >= 2).groupby("split").sum(),
        "m_records": g["label_rank"].apply(lambda r: int((r >= 2).sum())),
        "m_rate": g["label_rank"].apply(lambda r: float((r >= 2).mean())),
        "c_rate": g["label_rank"].apply(lambda r: float((r >= 1).mean())),
    })
    return out.reindex([s for s in ("train", "val", "test") if s in out.index])


def tai(ts: pd.Timestamp) -> str:
    return ts.strftime("%Y.%m.%d_%H:%M:%S_TAI")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--seed", type=int, default=20261015)
    ap.add_argument("--minimum", action="store_true",
                    help="build the 2017-2021 additional test manifest (split name \"test\") in its own --root")
    ap.add_argument("--exclude-manifest", help="records.csv whose HARPs are left out (use with --minimum)")
    ap.add_argument("--months-limit", type=int, default=0, help="debug: only the first N months")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    root = Path(args.root)
    session = requests.Session()

    spans = {"test": MINIMUM_YEARS} if args.minimum else SPLIT_YEARS
    exclude = set(manifest.read_manifest(args.exclude_manifest)["harpnum"]) if args.exclude_manifest else set()
    months = month_starts(spans)
    if args.months_limit:
        months = months[: args.months_limit]
    records: list[jsoc.SharpRecord] = []
    cache = root / "manifest" / "listing_cache"
    cache.mkdir(parents=True, exist_ok=True)
    for m in months:
        path = cache / f"{m:%Y-%m}.csv"
        if path.exists():
            records.extend(manifest.read_listing_cache(path))
            continue
        recs = jsoc.list_records(jsoc.record_set(tai(m), tai(m + pd.offsets.MonthBegin(1))), session=session)
        manifest.write_listing_cache(recs, path)
        logging.info("%s: %d records", m.strftime("%Y-%m"), len(recs))
        records.extend(recs)

    flares = load_flares(root, session, spans)
    labels.write_flares_cache(flares, root / "labels" / "flares.csv")

    if not MAPPING.exists():
        raise SystemExit(f"missing {MAPPING}: download folder_mapping_v1.tab from the dataset at "
                         "https://doi.org/10.7910/DVN/BKP1RH (see README)")
    df = manifest.build_manifest(records, flares, MAPPING, seed=args.seed, spans=spans, exclude_harps=exclude)
    manifest.write_manifest(df, root / "manifest" / "records.csv")
    print(split_summary(df).to_string())


if __name__ == "__main__":
    main()
