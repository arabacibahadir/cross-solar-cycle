"""Native-resolution check of the ±100 G decomposition against the public V4 masks.

The stored tiers are computed at the 128 x 128 model resolution, where the 14-px filter and the 4-px dilation
act on larger physical scales than in V4. This script recomputes the ±100 G tier on the native SHARP patch for
the records of `reports/v4_validation.csv` and compares it with the V4 masks pixel by pixel, without resampling.
"""
from __future__ import annotations

import argparse
import io
import logging
import tarfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from mtfsolarnet import jsoc, manifest, store
from mtfsolarnet import validate_v4 as v4
from mtfsolarnet.tiers import compute_tier, polarity_masks, remove_small_components
from validate_v4 import download

V4_TO_OURS = {"ropi": "ropi", "pil": "mpil", "convexhull": "hull"}


def compare_native(field: np.ndarray, theirs: dict[str, np.ndarray]) -> dict:
    """Dice of our native-resolution ±100 G masks against V4's; NaN where V4 has no such mask."""
    pos, neg = (remove_small_components(m) for m in polarity_masks(field, v4.V4_THRESHOLD_G))
    tier = compute_tier(field, v4.V4_THRESHOLD_G)
    row = {"union_dice": v4.dice(pos | neg, theirs["pos"] | theirs["neg"])}
    for name, label in V4_TO_OURS.items():
        mine, mask = getattr(tier, label), theirs.get(name)
        present = mask is not None and bool(mask.any())
        row[f"{label}_v4"], row[f"{label}_ours"] = present, bool(mine.any())
        row[f"{label}_dice"] = v4.dice(mine, mask) if present else float("nan")
        if name in v4.LINE_MASKS:
            row[f"{label}_dice_tol1"] = v4.tolerant_dice(mine, mask) if present else float("nan")
    return row


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--archive", type=int, default=16)
    ap.add_argument("--tmp", required=True)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    root = Path(args.root)

    done = pd.read_csv(root / "reports" / "v4_validation.csv", dtype={"token": str})
    wanted = {(int(h), t): s for h, t, s in zip(done["harpnum"], done["token"], done["scale"])}
    rows_df = manifest.read_manifest(root / "manifest" / "records.csv")
    rows_df = rows_df[rows_df["harpnum"].isin(done["harpnum"].unique())]
    records = {(int(r.harpnum), jsoc.t_rec_to_token(r.t_rec)):
               jsoc.SharpRecord(int(r.harpnum), r.t_rec, r.noaa_ars, int(r.noaa_num), float(r.lon_fwt), int(r.quality),
                                r.segment_path) for r in rows_df.itertuples(index=False)}

    tmp = Path(args.tmp)
    tmp.mkdir(parents=True, exist_ok=True)
    archive_path = download(args.archive, tmp)
    session = requests.Session()

    def one(item: tuple[tuple[int, str], dict[str, np.ndarray]]) -> dict | None:
        key, theirs = item
        try:
            field = jsoc.fetch_magnetogram(records[key], session)
        except jsoc.JsocError as exc:
            logging.warning("record %s: %s", key, exc)
            return None
        if field.shape != theirs["pos"].shape:
            logging.warning("record %s: V4 shape %s differs from SHARP shape %s", key, theirs["pos"].shape, field.shape)
            return None
        return {"harpnum": key[0], "token": key[1], "scale": wanted[key], **compare_native(field, theirs)}

    rows, batch = [], []
    with tarfile.open(archive_path, "r:gz") as tar, ThreadPoolExecutor(args.workers) as pool:
        def flush() -> None:
            rows.extend(r for r in pool.map(one, batch) if r is not None)
            logging.info("%d of %d records compared", len(rows), len(wanted))
            batch.clear()

        for member in tar:
            key = v4.parse_v4_member(member.name)
            if key is None or key not in wanted or key not in records:
                continue
            batch.append((key, v4.load_v4_native(io.BytesIO(tar.extractfile(member).read()))))
            if len(batch) >= 48:
                flush()
        flush()
    out = pd.DataFrame(rows)
    store.atomic_write_text(root / "reports" / "v4_validation_native.csv", out.to_csv(index=False))
    for label in ("ropi", "mpil", "hull"):
        agree = (out[f"{label}_v4"] == out[f"{label}_ours"]).mean()
        print(f"{label}: V4 non-empty in {int(out[f'{label}_v4'].sum())}, presence agreement {agree:.3f}, "
              f"median dice {out[f'{label}_dice'].median():.3f}")
    print(f"records {len(out)} | union dice {out['union_dice'].median():.3f} | "
          f"mpil tol1 {out['mpil_dice_tol1'].median():.3f}")


if __name__ == "__main__":
    main()
