"""End-to-end processing of SHARP records, one HARP shard at a time (fetch -> resize -> tiers -> descriptors -> store)."""
from __future__ import annotations

import json
import logging
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from mtfsolarnet import jsoc, store
from mtfsolarnet.descriptors import all_tier_descriptors
from mtfsolarnet.resize import to_model_resolution, total_unsigned_flux
from mtfsolarnet.tiers import compute_all_tiers, membership_stack, nonnested_fraction

log = logging.getLogger(__name__)

DEFAULT_WORKERS = 4
TRANSIENT_STREAK_LIMIT = 20  # consecutive transient errors that mean JSOC is down rather than flaky


class JsocUnavailable(RuntimeError):
    """Too many consecutive transient JSOC errors; the run stops so it can be resumed later."""


def process_field(field: np.ndarray) -> dict:
    flux = total_unsigned_flux(field)
    small, geometry = to_model_resolution(field)
    tier_list = compute_all_tiers(small)
    membership = membership_stack(tier_list)
    return {
        "membership": membership,
        "descriptors": all_tier_descriptors(small, tier_list),
        "raw": small,
        "geometry": geometry,
        "total_unsigned_flux": flux,
        "nonnested": tuple(nonnested_fraction(membership[i]) for i in range(3)),
    }


def _failure_status(exc: BaseException) -> str:
    message = " ".join((str(exc) or type(exc).__name__).splitlines())
    return f"failed:{type(exc).__name__}:{message}"


def process_harp(root, harpnum: int, records: list[jsoc.SharpRecord], fetch=jsoc.fetch_magnetogram,
                 workers: int = DEFAULT_WORKERS, retry_failed: bool = False,
                 session_factory=requests.Session) -> Counter:
    """Bring the shard of one HARP up to date with `records` and return a Counter of statuses.

    Records already in the shard are "skipped"; permanent failures stored in the shard are
    "known_failed" unless ``retry_failed``. The rest are downloaded by ``workers`` threads,
    each with its own session, and processed here as they arrive. A permanent failure
    (HTTP 4xx, unreadable FITS, processing error) is stored in the shard as "failed"; a
    ``TransientJsocError`` is counted as "transient" and left out of the shard, so the next
    run fetches that record again. After ``TRANSIENT_STREAK_LIMIT`` transient errors in a
    row the finished records are saved and ``JsocUnavailable`` is raised.
    """
    counts: Counter = Counter()
    index = store.read_index(root, harpnum)
    done, failures = index if index is not None else (set(), {})
    todo = []
    for record in records:
        if record.t_rec in done:
            counts["skipped"] += 1
        elif record.t_rec in failures and not retry_failed:
            counts["known_failed"] += 1
        else:
            todo.append(record)
    if not todo:
        return counts

    local = threading.local()

    def download(record):
        if not hasattr(local, "session"):
            local.session = session_factory()
        return fetch(record, session=local.session)

    new: dict[str, dict] = {}
    new_failures: dict[str, str] = {}
    streak = 0
    outage = False
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(download, record): record for record in todo}
        for future in as_completed(futures):
            record = futures.pop(future)  # drop the reference so the downloaded field can be freed
            try:
                new[record.t_rec] = process_field(future.result())
            except jsoc.TransientJsocError as exc:
                counts["transient"] += 1
                streak += 1
                log.warning("record %s %s transient failure: %s", harpnum, record.t_rec, exc)
                if streak >= TRANSIENT_STREAK_LIMIT:
                    outage = True
                    pool.shutdown(wait=True, cancel_futures=True)
                    break
                continue
            except Exception as exc:  # one bad record must not stop the HARP
                new_failures[record.t_rec] = _failure_status(exc)
                counts["failed"] += 1
                log.warning("record %s %s failed: %s", harpnum, record.t_rec, exc, exc_info=True)
            else:
                counts["done"] += 1
            streak = 0

    if new or new_failures:
        merged = store.shard_records(store.load_harp(root, harpnum)) if done else {}
        merged.update(new)
        merged_failures = {t: s for t, s in failures.items() if t not in new}
        merged_failures.update(new_failures)
        store.save_shard(root, harpnum, merged, merged_failures)
    if outage:
        raise JsocUnavailable(f"{TRANSIENT_STREAK_LIMIT} transient JSOC errors in a row while processing HARP {harpnum}")
    return counts


def _row_to_record(row) -> jsoc.SharpRecord:
    record = jsoc.SharpRecord(int(row.harpnum), str(row.t_rec), str(row.noaa_ars), int(row.noaa_num),
                              float(row.lon_fwt), int(row.quality), str(row.segment_path))
    jsoc.t_rec_to_datetime(record.t_rec)  # a malformed time must be rejected before anything is stored under it
    return record


def run_manifest(root, df: pd.DataFrame, fetch=jsoc.fetch_magnetogram, workers: int = DEFAULT_WORKERS,
                 max_harps: int | None = None, retry_failed: bool = False,
                 session_factory=requests.Session) -> Counter:
    """Process manifest rows HARP by HARP (in order of first appearance) and return a Counter of statuses.

    ``max_harps`` caps the HARPs that had work to do in this run; fully finished HARPs do
    not count, so a resumed run advances. Rows that cannot be turned into a SharpRecord
    are counted as "invalid" and skipped. A summary of the run is written to
    ``reports/generate_last_run.json``, also when JSOC becomes unavailable and
    ``JsocUnavailable`` propagates.
    """
    root = Path(root)
    counts: Counter = Counter()
    invalid_rows = []
    groups: dict[int, list[jsoc.SharpRecord]] = {}
    for i, row in enumerate(df.itertuples(index=False), start=1):
        try:
            record = _row_to_record(row)
        except Exception as exc:  # a malformed manifest row must not stop the run
            counts["invalid"] += 1
            invalid_rows.append({"row": i, "harpnum": str(row.harpnum), "t_rec": str(row.t_rec),
                                 "status": _failure_status(exc)})
            log.warning("manifest row %d (harpnum %s, t_rec %s) invalid: %s", i, row.harpnum, row.t_rec, exc)
            continue
        groups.setdefault(record.harpnum, []).append(record)

    harps_processed = 0
    outage = False
    try:
        for n, (harpnum, records) in enumerate(groups.items(), start=1):
            if max_harps is not None and harps_processed >= max_harps:
                break
            try:
                harp_counts = process_harp(root, harpnum, records, fetch=fetch, workers=workers,
                                           retry_failed=retry_failed, session_factory=session_factory)
            except JsocUnavailable:
                outage = True
                harps_processed += 1
                raise
            counts.update(harp_counts)
            if harp_counts["done"] or harp_counts["failed"] or harp_counts["transient"]:
                harps_processed += 1
                log.info("HARP %d (%d/%d): %s | run total %s", harpnum, n, len(groups), dict(harp_counts), dict(counts))
    finally:
        report = {"counts": dict(counts), "harps_processed": harps_processed, "harps_in_manifest": len(groups),
                  "stopped_on_outage": outage, "invalid_rows": invalid_rows}
        (root / "reports").mkdir(parents=True, exist_ok=True)
        store.atomic_write_text(root / "reports" / "generate_last_run.json", json.dumps(report, indent=2))
    return counts
