"""P2: resumable tier generation over records.csv, one shard per HARP. Safe to kill and re-run at any time.

Exit code 2 means JSOC became unavailable; finished HARPs are kept and a re-run resumes.
"""
from __future__ import annotations

import argparse
import csv
import io
import logging
import sys
from pathlib import Path

from mtfsolarnet import manifest, process, store


def write_failures_report(root: Path) -> int:
    rows = store.collect_failures(root)
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["harpnum", "t_rec", "status"])
    writer.writerows(rows)
    store.atomic_write_text(root / "reports" / "failures.csv", buf.getvalue())
    return len(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--split", choices=["train", "val", "test"])
    ap.add_argument("--harp", type=int)
    ap.add_argument("--max-harps", type=int, help="stop after this many HARPs that had work to do")
    ap.add_argument("--workers", type=int, default=process.DEFAULT_WORKERS, help="parallel JSOC downloads")
    ap.add_argument("--retry-failed", action="store_true", help="re-attempt records stored as permanent failures")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    root = Path(args.root)
    df = manifest.read_manifest(root / "manifest" / "records.csv")
    if args.split:
        df = df[df["split"] == args.split]
    if args.harp is not None:
        df = df[df["harpnum"] == args.harp]
    try:
        counts = process.run_manifest(root, df, workers=args.workers, max_harps=args.max_harps,
                                      retry_failed=args.retry_failed)
    except process.JsocUnavailable as exc:
        logging.error("%s; finished HARPs are saved, re-run later to resume", exc)
        sys.exit(2)
    finally:
        logging.info("%d permanent failures listed in reports/failures.csv", write_failures_report(root))
    print(dict(counts))


if __name__ == "__main__":
    main()
