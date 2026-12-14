"""Train or fit one config for one seed (optionally one CV fold); exit 0 when done, 3 when stopped by the deadline."""
from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path

from mtfsolarnet import queue
from mtfsolarnet.config import load_config

STOPPED_EXIT_CODE = 3
PLACEMENTS = ("auto", "host", "device")

log = logging.getLogger("run_experiment")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="Drive root; runs/ and checkpoints/ live here")
    parser.add_argument("--cache", type=Path, required=True, help="packed splits from scripts/pack_splits.py")
    parser.add_argument("--config", type=Path, required=True, help="experiment config, e.g. configs/A5.yaml")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--fold", type=int, default=None, help="cross-validation fold 0-4 over cache/trainval")
    parser.add_argument("--deadline-hours", type=float, default=None,
                        help="stop after the epoch that ends this many hours from now (resumable)")
    parser.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    parser.add_argument("--no-compile", action="store_true",
                        help="train in eager mode (default: torch.compile on CUDA, eager on the CPU)")
    parser.add_argument("--placement", default="auto", choices=PLACEMENTS,
                        help="where the splits live: auto = on the device unless they need more than 85%% of the "
                             "free GPU memory, host = host memory, device = always on the device")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")

    cfg = load_config(args.config)
    deadline = None if args.deadline_hours is None else time.time() + args.deadline_hours * 3600.0
    status = queue.run_experiment(cfg, args.seed, args.root, args.cache, fold=args.fold, device=args.device,
                                  deadline=deadline, placement=args.placement,
                                  compile=False if args.no_compile else None)
    log.info("%s seed %d%s: %s", cfg.name, args.seed, "" if args.fold is None else f" fold {args.fold}", status)
    return STOPPED_EXIT_CODE if status == "stopped" else 0


if __name__ == "__main__":
    raise SystemExit(main())
