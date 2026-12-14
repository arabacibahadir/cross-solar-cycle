"""P2 validation: stream one Dataverse V4 archive and compare its ±100 G masks with ours."""
from __future__ import annotations

import argparse
import io
import logging
import os
import tarfile
from collections import Counter
from functools import lru_cache
from pathlib import Path

import pandas as pd
import requests

from mtfsolarnet import jsoc, manifest, store
from mtfsolarnet import validate_v4 as v4

DATAFILE_IDS = {16: 7655017, 15: 7655016, 17: 7655011, 1: 7655009}
ACCESS_URL = "https://dataverse.harvard.edu/api/access/datafile/{id}"


def download(archive: int, dest: Path) -> Path:
    path = dest / f"HMI_PIL_V1_{archive}.tar.gz"
    if path.exists():
        return path
    part = dest / (path.name + ".part")  # a dropped transfer must not leave a truncated archive behind
    with requests.get(ACCESS_URL.format(id=DATAFILE_IDS[archive]), stream=True, timeout=600) as r:
        r.raise_for_status()
        with open(part, "wb") as fh:
            for chunk in r.iter_content(chunk_size=1 << 20):
                fh.write(chunk)
    os.replace(part, path)
    return path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--archive", type=int, default=16)
    ap.add_argument("--max-records", type=int, default=500)
    ap.add_argument("--per-harp", type=int, default=20, help="records compared per HARP, so the sample spans HARPs")
    ap.add_argument("--tmp", default="/content/v4")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    df = manifest.read_manifest(Path(args.root) / "manifest" / "records.csv")
    df = df[df["v4_archive"] == args.archive]
    token_to_trec = {jsoc.t_rec_to_token(t): t for t in df["t_rec"]}
    wanted = set()
    for harp, t_recs in df.groupby("harpnum")["t_rec"]:
        index = store.read_index(args.root, int(harp))
        if index is not None:
            wanted.update((int(harp), jsoc.t_rec_to_token(t)) for t in set(t_recs) & index[0])
    logging.info("%d finished records fall in archive %d", len(wanted), args.archive)

    tmp = Path(args.tmp)
    tmp.mkdir(parents=True, exist_ok=True)
    archive_path = download(args.archive, tmp)

    @lru_cache(maxsize=4)  # archive members are grouped by HARP, so a few decompressed shards suffice
    def harp_records(harp: int) -> dict[str, dict]:
        return store.shard_records(store.load_harp(args.root, harp))

    rows = []
    per_harp: Counter[int] = Counter()
    with tarfile.open(archive_path, "r:gz") as tar:
        for n, member in enumerate(tar):
            if n < 20:
                logging.info("member: %s", member.name)   # executor: confirm V4_FILENAME_PATTERN matches
            parsed = v4.parse_v4_member(member.name)
            if parsed is None or parsed not in wanted:
                continue
            harp, token = parsed
            if per_harp[harp] >= args.per_harp:
                continue
            per_harp[harp] += 1
            native = v4.load_v4_native(io.BytesIO(tar.extractfile(member).read()))
            rec = harp_records(harp)[token_to_trec[token]]
            height, width = rec["geometry"]["height"], rec["geometry"]["width"]
            if native["pos"].shape != (height, width):
                logging.warning("record %d %s: V4 mask shape %s differs from SHARP patch shape %s",
                                harp, token, native["pos"].shape, (height, width))
            theirs = {kind: v4.resample_v4(mask, line=kind in v4.LINE_MASKS) for kind, mask in native.items()}
            ours = v4.our_polarity(rec["raw"])
            row = v4.compare_record(ours, theirs)
            # Detects a row-order mismatch between the V4 masks and our FITS-derived arrays: if the flipped
            # comparison scores much higher than the plain one, one side has its rows reversed.
            row["union_dice_flipud"] = v4.compare_record(ours, theirs, flip=True)["union_dice"]
            row.update(v4.compare_masks(rec["membership"], theirs))
            rows.append({"harpnum": harp, "token": token, "scale": rec["geometry"]["scale"], **row})
            if len(rows) >= args.max_records:
                break
    out = pd.DataFrame(rows)
    if out.empty:
        logging.warning("no archive member matched a finished record; check V4_FILENAME_PATTERN against the logged names")
        archive_path.unlink()
        return
    report = Path(args.root) / "reports" / "v4_validation.csv"
    report.parent.mkdir(parents=True, exist_ok=True)
    store.atomic_write_text(report, out.to_csv(index=False))
    numeric = out.drop(columns=["harpnum", "token", "scale"]).select_dtypes("number")
    summary = numeric.describe(percentiles=[0.25, 0.5, 0.75])
    print(summary.to_string())
    print(f"records {len(out)} | HARPs {out['harpnum'].nunique()}")
    print("median union_dice:", summary.loc["50%", "union_dice"], "| median union_dice_flipud:",
          summary.loc["50%", "union_dice_flipud"])
    for label in ("ropi", "mpil", "hull"):
        agree = (out[f"{label}_v4"] == out[f"{label}_ours"]).mean()
        print(f"{label}: V4 non-empty in {int(out[f'{label}_v4'].sum())} records, presence agreement {agree:.3f}, "
              f"median dice where V4 non-empty {out[f'{label}_dice'].median():.3f}")
    print(f"mpil median dice with 1-px tolerance {out['mpil_dice_tol1'].median():.3f}")
    archive_path.unlink()


if __name__ == "__main__":
    main()
