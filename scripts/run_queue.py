"""Run every pending experiment in dependency order within a time budget; rerun to resume.

Exit codes: 0 when nothing is left pending, 3 when runs remain (stopped by the budget or skipped), 1 when a run
failed, 2 for invalid arguments (e.g. neural configs with --device cpu).
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

from mtfsolarnet import queue

STOPPED_EXIT_CODE = 3
PLACEMENTS = ("auto", "host", "device")

log = logging.getLogger("run_queue")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, required=True, help="Drive root; runs/, checkpoints/ and reports/")
    parser.add_argument("--cache", type=Path, required=True, help="packed splits from scripts/pack_splits.py")
    parser.add_argument("--only", default=None,
                        help="comma-separated config names, e.g. A5,B7 (default: the main queue order)")
    parser.add_argument("--budget-hours", type=float, default=11.0, help="session budget (Colab caps at 12 h)")
    parser.add_argument("--device", default="cuda", choices=("cuda", "cpu"),
                        help="cpu runs the tabular configs only")
    parser.add_argument("--folds", type=int, default=None,
                        help=f"also run seed-0 cross-validation folds 0..N-1 (only with --only "
                             f"{','.join(queue.CV_CONFIGS)})")
    parser.add_argument("--placement", default="auto", choices=PLACEMENTS,
                        help="where the splits live: auto = on the device unless they need more than 85%% of the "
                             "free GPU memory, host = host memory, device = always on the device")
    parser.add_argument("--no-compile", action="store_true",
                        help="train in eager mode (default: torch.compile on CUDA, eager on the CPU)")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")

    only = None if args.only is None else [n.strip() for n in args.only.split(",") if n.strip()]
    try:
        names = queue.queue_names(only, args.device)
        queue.pending_runs(args.root, names, folds=args.folds)   # validates names and folds before any work
    except ValueError as exc:
        log.error("%s", exc)
        return 2
    counts = queue.run_queue(args.root, args.cache, names, budget_hours=args.budget_hours, device=args.device,
                             folds=args.folds, placement=args.placement, compile=False if args.no_compile else None)
    log.info("queue finished: %s", counts)
    if counts["failed"]:
        return 1
    return STOPPED_EXIT_CODE if counts["pending"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
