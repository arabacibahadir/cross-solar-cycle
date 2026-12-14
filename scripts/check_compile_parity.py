"""Compare the torch.compile and eager predictions of a finished run on its val split; exit 1 when they differ.

Loads the run's best checkpoint, rebuilds the val split from `--cache`, predicts it with the compiled and with the
eager model (both float32, as every prediction pass is) and prints the maximum absolute difference of
the probabilities and the TSS of each at the run's frozen threshold. Exit codes: 0 when the difference is at most
1e-4, 1 when it is larger, 2 when the run is not finished. On the CPU `torch.compile` is never used in training,
so the "compiled" pass is the eager model there and only the command and its output are exercised.
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import torch

from mtfsolarnet import queue
from mtfsolarnet.config import load_config
from mtfsolarnet.metrics import tss
from mtfsolarnet.models import build_model
from mtfsolarnet.runs import RunPaths, binary_labels, run_id
from mtfsolarnet.train import batches, best_epoch_on_disk, compile_model, predict

TOLERANCE = 1e-4
NOT_FINISHED_EXIT_CODE = 2

log = logging.getLogger("check_compile_parity")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, required=True, help="experiment config, e.g. configs/A5.yaml")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--root", type=Path, required=True, help="root holding runs/ and checkpoints/")
    parser.add_argument("--cache", type=Path, required=True, help="packed splits; the val split is rebuilt from it")
    parser.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    parser.add_argument("--placement", default="auto", choices=("auto", "host", "device"))
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")

    cfg = load_config(args.config)
    paths = RunPaths(args.root, run_id(cfg, args.seed))
    if not paths.final.exists():
        log.error("%s is not finished (%s is missing)", paths.run_id, paths.final)
        return NOT_FINISHED_EXIT_CODE
    threshold = float(json.loads(paths.final.read_text(encoding="utf-8"))["threshold"])
    best_epoch = best_epoch_on_disk(paths, f"the compile parity check of {paths.run_id}")

    dev = torch.device(args.device)
    cuda = dev.type == "cuda"
    if cuda:   # as in train_run: float32 prediction with TF32 matmuls allowed
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    model = build_model(cfg).to(dev)
    state = torch.load(paths.checkpoint_dir / f"epoch_{best_epoch:02d}.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(state["model"])
    if cuda:
        model = model.to(memory_format=torch.channels_last)
        model.channels_last = True
        torch._dynamo.reset()
    val = queue.load_split_data(cfg, args.cache, None, args.device, args.placement).val
    idx = torch.arange(len(val)).to(val.device)

    eager = predict(model, batches(val, idx, cfg.batch_size), args.device)
    compiled = predict(compile_model(model) if cuda else model, batches(val, idx, cfg.batch_size), args.device)
    if not np.array_equal(eager["row"], compiled["row"]):
        raise RuntimeError("the eager and compiled passes predicted different rows")
    diff = float(np.max(np.abs(eager["prob"].astype(np.float64) - compiled["prob"].astype(np.float64)),
                        initial=0.0))
    y = binary_labels(val.meta["label_rank"].to_numpy()[eager["row"]], cfg.task)
    passed = diff <= TOLERANCE
    print(f"run={paths.run_id} best_epoch={best_epoch} val_samples={len(y)} device={args.device} "
          f"compiled={'yes' if cuda else 'no (eager on the CPU)'}")
    print(f"max_abs_prob_diff={diff:.3e} tolerance={TOLERANCE:.0e}")
    print(f"threshold={threshold:.6f} tss_eager={tss(y, eager['prob'] >= threshold):.4f} "
          f"tss_compiled={tss(y, compiled['prob'] >= threshold):.4f}")
    print("PASS" if passed else "FAIL")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
