"""Pack the per-HARP shards of each split into memory-mapped arrays and fit the descriptor feature statistics."""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

from mtfsolarnet.features import FeatureStats, descriptor_features
from mtfsolarnet.pack import SPLITS, PackedSplit, pack_split

log = logging.getLogger("pack_splits")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="data root holding manifest/ and shards/")
    parser.add_argument("--cache", type=Path, required=True, help="output directory; one subdirectory per split")
    parser.add_argument("--splits", default="train,val,test",
                        help=f"comma-separated subset of {','.join(SPLITS)} (default: train,val,test)")
    parser.add_argument("--workers", type=int, default=8, help="shard reader threads")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    for split in [s.strip() for s in args.splits.split(",") if s.strip()]:
        counts = pack_split(args.root, split, args.cache / split, workers=args.workers)
        log.info("%s: %d records from %d HARPs, %d manifest rows missing", split, counts["records"], counts["harps"],
                 counts["missing"])
        if split == "train":
            train = PackedSplit.open(args.cache / "train")
            stats = FeatureStats.fit(descriptor_features(train.descriptors, train.meta["scale"].to_numpy()))
            stats.save(args.cache / "feature_stats.json")
            log.info("wrote %s", args.cache / "feature_stats.json")


if __name__ == "__main__":
    main()
