"""Generate the synthetic planted-threshold datasets as packed splits.

Writes `<cache>/syn_band2/{train,val,test}` and `<cache>/syn_band3/{train,val,test}`, where `load_split_data` reads
them for the configs with `dataset: syn_band2` / `syn_band3`. Chunks of 1,000 fields are written atomically and a
rerun resumes at the first missing chunk; a finished band is skipped.
"""
from __future__ import annotations

import argparse
import logging
import os
from pathlib import Path

from mtfsolarnet.synthetic import SIGNAL_AMPLITUDE, write_synthetic


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True, help="directory holding the packed splits")
    parser.add_argument("--bands", default=",".join(str(b) for b in SIGNAL_AMPLITUDE),
                        help="comma-separated planted bands (default: all)")
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 1, help="processes generating chunks")
    parser.add_argument("--n", type=int, default=20000, help="fields per band")
    parser.add_argument("--seed", type=int, default=20261016)
    parser.add_argument("--chunk-size", type=int, default=1000)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    # 14/3/3 of 20 for the default size; any other n keeps the same proportions
    train, val = round(args.n * 0.7), round(args.n * 0.15)
    sizes = (train, val, args.n - train - val)
    for band in [int(b) for b in args.bands.split(",") if b.strip()]:
        write_synthetic(args.cache / f"syn_band{band}", band, n=args.n, seed=args.seed, split_sizes=sizes,
                        chunk_size=args.chunk_size, workers=args.workers)


if __name__ == "__main__":
    main()
