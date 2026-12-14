"""Resumable trainer of the neural models.

One call of `train_run` trains a config for one seed, checkpointing every epoch atomically, so a session that is
killed at any point resumes from its last complete epoch. Model, optimiser, schedule and RNG states are restored and
the shuffle of epoch e is a pure function of (seed, e), so on the CPU the resumed run equals the uninterrupted one bit
for bit; on CUDA it is the same up to the nondeterminism of GPU kernels.
After the last epoch the best-val-TSS epoch is reloaded, val and test are predicted, `final.json` is written and
every checkpoint but the best one is deleted.

Training runs under bf16 autocast on CUDA; prediction (per-epoch val scores, final val and test) always runs in
float32 (TF32 matmuls allowed on CUDA), because bf16 logits would quantise the probabilities that thresholds, PR-AUC
and model selection are computed from.
"""
from __future__ import annotations

import contextlib
import dataclasses
import json
import logging
import math
import os
import random
import re
import time
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import average_precision_score
from torch import nn

from mtfsolarnet.config import ExperimentConfig
from mtfsolarnet.data import DeviceSplit
from mtfsolarnet.losses import class_balanced_alpha, focal_loss
from mtfsolarnet.metrics import best_tss_threshold, tss
from mtfsolarnet.models import build_model, model_needs
from mtfsolarnet.models.ctaf import cross_tier_kl
from mtfsolarnet.runs import (
    RunPaths,
    atomic_torch_save,
    changed_config_fields,
    finalize_run,
    is_done,
    provenance,
    write_predictions,
)
from mtfsolarnet.store import atomic_write_text

log = logging.getLogger(__name__)

SUBSAMPLE_SEED = 0
KEEP_NEWEST = 2
_CHECKPOINT = re.compile(r"^epoch_(\d+)\.pt$")       # never matches the `.pt.tmp` of an unfinished write


@dataclass
class SplitData:
    """Train and val splits on the device, and a builder of the test split.

    Test is built only after training, so the device never holds all three splits at once.
    """

    train: DeviceSplit
    val: DeviceSplit
    test: Callable[[], DeviceSplit]


def _autocast(device: torch.device):
    """bf16 autocast for the training forward pass on CUDA; never used by `predict`."""
    if device.type == "cuda":
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


def compile_model(model: nn.Module) -> nn.Module:
    """`torch.compile` with static shapes: the smaller last batch gets its own graph instead of a symbolic batch size,
    whose Inductor GroupNorm backward kernel failed with "misaligned address" on an A100."""
    return torch.compile(model, dynamic=False)


def batches(split: DeviceSplit, idx: torch.Tensor, batch_size: int) -> Iterator[dict[str, torch.Tensor]]:
    """Batches of `split` at the sample indices `idx`, in order."""
    for start in range(0, len(idx), batch_size):
        yield split.batch(idx[start:start + batch_size])


def _loss(out, target: torch.Tensor, alpha: torch.Tensor, cfg: ExperimentConfig) -> torch.Tensor:
    loss = focal_loss(out.logits, target, alpha)
    if out.band_logits is not None:
        loss = loss + cfg.lambda_kl * cross_tier_kl(out.band_logits, out.logits)
    return loss


def train_one_epoch(model: nn.Module, loader: Iterable[dict], optimizer: torch.optim.Optimizer,
                    scheduler: torch.optim.lr_scheduler.LRScheduler, alpha: torch.Tensor, cfg: ExperimentConfig,
                    device: str) -> float:
    """One pass over `loader` with a scheduler step per batch; returns the sample-weighted mean training loss."""
    device = torch.device(device)
    model.train()
    total = torch.zeros((), device=device)
    count = 0
    for batch in loader:
        with _autocast(device):
            out = model(batch)
            loss = _loss(out, batch["target"], alpha, cfg)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        scheduler.step()
        n = len(batch["target"])
        total += loss.detach().float() * n
        count += n
    return float(total) / max(count, 1)


@torch.no_grad()
def predict(model: nn.Module, loader: Iterable[dict], device: str) -> dict[str, np.ndarray]:
    """Per-sample outputs over `loader`, computed in float32 without autocast: `row`, `target`, `logits`, `prob`
    (P(event); P(rank >= 2) for class4), plus `p` (class4 softmax), `expected_cutoff` and `weights` when the model
    produces them. `device` is part of the interface only: the batches already live there."""
    model.eval()
    parts: dict[str, list[torch.Tensor]] = {}

    def add(name: str, value: torch.Tensor | None) -> None:
        if value is not None:
            parts.setdefault(name, []).append(value.detach().float().cpu() if value.is_floating_point()
                                              else value.detach().cpu())

    for batch in loader:
        out = model(batch)
        logits = out.logits.float()
        if logits.ndim == 2:
            p = F.softmax(logits, dim=-1)
            add("p", p)
            add("prob", p[:, 2:].sum(dim=-1))
        else:
            add("prob", torch.sigmoid(logits))
        add("row", batch["row"])
        add("target", batch["target"])
        add("logits", logits)
        add("expected_cutoff", out.expected_cutoff)
        add("weights", out.weights)
    return {name: torch.cat(values).numpy() for name, values in parts.items()}


def _prediction_extras(pred: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    extras = {}
    if "p" in pred:
        extras.update({f"p{k}": pred["p"][:, k] for k in range(pred["p"].shape[1])})
    if "expected_cutoff" in pred:
        extras["expected_cutoff"] = pred["expected_cutoff"]
    if "weights" in pred:
        extras.update({f"w{k + 1}": pred["weights"][:, k] for k in range(pred["weights"].shape[1])})
    return extras


def _check_split(name: str, split: DeviceSplit, cfg: ExperimentConfig) -> None:
    needs = model_needs(cfg)
    missing = []
    if split.membership is None:
        missing.append("membership")
    if split.frames < needs["frames"]:
        missing.append(f"{needs['frames']} frames (has {split.frames})")
    if needs["need_raw"] and split.raw is None:
        missing.append("raw")
    if needs["need_seq"] and not split.need_seq:
        missing.append("seq")
    if (cfg.task == "class4") != (split.target.dtype == torch.int64):
        missing.append(f"{cfg.task} targets (has {split.target.dtype})")
    if missing:
        raise ValueError(f"{name} split lacks what config '{cfg.name}' needs: {', '.join(missing)}")


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _rng_state() -> dict:
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }


def _set_rng_state(state: dict) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if state.get("cuda") is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])


def _train_indices(n: int, max_samples: int | None) -> torch.Tensor:
    """All sample indices, or a sorted subsample of `max_samples` drawn with seed 0 (the same for every seed)."""
    if max_samples is None or max_samples >= n:
        return torch.arange(n)
    chosen = np.random.default_rng(SUBSAMPLE_SEED).choice(n, size=max_samples, replace=False)
    return torch.from_numpy(np.sort(chosen))


def _alpha(split: DeviceSplit, idx: torch.Tensor, cfg: ExperimentConfig) -> torch.Tensor:
    target = split.target[idx.to(split.target.device)].long().cpu().numpy()
    counts = np.bincount(target, minlength=4 if cfg.task == "class4" else 2)
    return torch.tensor(class_balanced_alpha(counts), dtype=torch.float32)


def _schedule(steps_per_epoch: int, epochs: int) -> Callable[[int], float]:
    """LR factor per batch step: linear warm-up over the first epoch, then cosine decay to 0 at the last step."""
    warmup = steps_per_epoch
    total = steps_per_epoch * epochs

    def factor(step: int) -> float:
        if step < warmup:
            return (step + 1) / warmup
        progress = min(1.0, (step - warmup) / max(1, total - warmup))
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    return factor


def _checkpoints(directory: Path) -> dict[int, Path]:
    """Complete checkpoints by epoch; unfinished `.tmp` writes are not checkpoints."""
    if not directory.is_dir():
        return {}
    found = {}
    for path in directory.iterdir():
        match = _CHECKPOINT.match(path.name)
        if match:
            found[int(match.group(1))] = path
    return found


def _checkpoint_path(paths: RunPaths, epoch: int) -> Path:
    return paths.checkpoint_dir / f"epoch_{epoch:02d}.pt"


def _prune_checkpoints(paths: RunPaths, best_epoch: int) -> None:
    found = _checkpoints(paths.checkpoint_dir)
    keep = set(sorted(found)[-KEEP_NEWEST:]) | {best_epoch}
    for epoch, path in found.items():
        if epoch not in keep:
            path.unlink(missing_ok=True)


def _prune_to_best(paths: RunPaths, best_epoch: int) -> None:
    for epoch, path in _checkpoints(paths.checkpoint_dir).items():
        if epoch != best_epoch:
            path.unlink(missing_ok=True)


def prune_to_best(paths: RunPaths) -> None:
    """Delete every checkpoint of a done run but its best one (`best_epoch` from `final.json`); idempotent.

    Finishes the pruning of a session killed right after `final.json`. Runs that are not done, or whose
    `final.json` has no `best_epoch` (tabular runs), are left alone.
    """
    if not is_done(paths):
        return
    best_epoch = json.loads(paths.final.read_text()).get("best_epoch")
    if best_epoch is not None:
        _prune_to_best(paths, best_epoch)


def _truncate_metrics(paths: RunPaths, last_epoch: int) -> None:
    """Drop metrics lines past the resumed checkpoint (a crash between the line and its checkpoint leaves one),
    and a torn last line (a crash in the middle of the append)."""
    if not paths.metrics.exists():
        return
    lines = [line for line in paths.metrics.read_text().splitlines() if line.strip()]
    kept = []
    for i, line in enumerate(lines):
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            if i == len(lines) - 1:
                log.warning("%s: dropping a torn last line of %s", paths.run_id, paths.metrics)
                break
            raise ValueError(f"{paths.metrics} line {i + 1} is not JSON: {line!r}") from None
        if record["epoch"] <= last_epoch:
            kept.append(line)
    atomic_write_text(paths.metrics, "".join(f"{line}\n" for line in kept))


def _append_metrics(paths: RunPaths, record: dict) -> None:
    paths.metrics.parent.mkdir(parents=True, exist_ok=True)
    with open(paths.metrics, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(record) + "\n")
        fh.flush()
        os.fsync(fh.fileno())


def _val_scores(pred: dict[str, np.ndarray], alpha: torch.Tensor, cfg: ExperimentConfig) -> dict[str, float]:
    """val_loss (focal with the train alpha), val_tss at the val-optimal threshold and val_pr_auc."""
    logits = torch.from_numpy(pred["logits"])
    target = torch.from_numpy(pred["target"])
    val_loss = float(focal_loss(logits, target, alpha))
    y = pred["target"] >= 2 if cfg.task == "class4" else pred["target"] > 0.5
    p = pred["prob"]
    both = 0 < y.sum() < len(y)
    threshold = best_tss_threshold(y, p)
    return {
        "val_loss": val_loss,
        "val_tss": tss(y, p >= threshold) if both else float("nan"),
        "val_pr_auc": float(average_precision_score(y, p)) if both else float("nan"),
    }


def _write_split_predictions(paths: RunPaths, name: str, model: nn.Module, split: DeviceSplit,
                             cfg: ExperimentConfig, device: str):
    idx = torch.arange(len(split)).to(split.device)
    pred = predict(model, batches(split, idx, cfg.batch_size), device)
    return write_predictions(paths.predictions(name), pred["row"], split.meta, pred["prob"],
                             _prediction_extras(pred))


def _missing_checkpoint(what: str, checkpoint: Path, source: RunPaths) -> FileNotFoundError:
    return FileNotFoundError(
        f"{what} needs {checkpoint}, the best checkpoint of run {source.run_id}, which is missing. If Drive is still "
        f"syncing, wait and rerun; otherwise delete {source.run_dir} and {source.checkpoint_dir} so the queue redoes "
        f"{source.run_id}")


def best_epoch_on_disk(paths: RunPaths, what: str | None = None) -> int:
    """The best epoch of a run whose `final.json` exists: its `best_epoch`, else that of the newest checkpoint.
    Raises a FileNotFoundError naming the checkpoint and the run to redo when the checkpoint is missing; `what`
    says who needs it."""
    best_epoch = json.loads(paths.final.read_text(encoding="utf-8")).get("best_epoch")
    found = _checkpoints(paths.checkpoint_dir)
    if best_epoch is None and found:
        best_epoch = torch.load(found[max(found)], map_location="cpu", weights_only=False)["best_epoch"]
    if best_epoch is None or best_epoch not in found:
        checkpoint = paths.checkpoint_dir / ("epoch_??.pt" if best_epoch is None else f"epoch_{best_epoch:02d}.pt")
        raise _missing_checkpoint(what or paths.run_id, checkpoint, paths)
    return best_epoch


def _check_checkpoint(paths: RunPaths, checkpoint: Path, state: dict, config: dict, current: dict) -> None:
    """Raise unless the checkpoint was written under the same config and from the same packs as the
    `current` provenance (library versions are recorded only, never compared)."""
    changed = changed_config_fields(config, state["config"])
    if changed:
        raise ValueError(f"{paths.run_id}: config field(s) {changed} differ from checkpoint "
                         f"{checkpoint.name}; delete the run's checkpoints to restart it")
    stored = (state.get("provenance") or {}).get("splits")
    if stored is None:
        log.warning("%s: checkpoint %s records no pack digests; resuming without the pack check",
                    paths.run_id, checkpoint.name)
        return
    for name, split in current["splits"].items():
        if name in stored and stored[name]["pack_sha256"] != split["pack_sha256"]:
            raise ValueError(f"{paths.run_id}: the {name} pack differs from the one checkpoint {checkpoint.name} was "
                             f"trained on (pack_sha256 {stored[name]['pack_sha256']} there, {split['pack_sha256']} "
                             "now); pack the original splits again or delete the run's checkpoints to restart it")


def _finish(paths: RunPaths, cfg: ExperimentConfig, model: nn.Module, forward: nn.Module, data: SplitData,
            best_epoch: int, device: str) -> str:
    """Reload the best epoch, predict val and test, write `final.json` and prune to the best checkpoint."""
    best = torch.load(_checkpoint_path(paths, best_epoch), map_location="cpu", weights_only=False)
    _check_checkpoint(paths, _checkpoint_path(paths, best_epoch), best, dataclasses.asdict(cfg),
                      provenance({"train": data.train, "val": data.val}, device))
    model.load_state_dict(best["model"])
    val_pred = _write_split_predictions(paths, "val", forward, data.val, cfg, device)
    if torch.device(device).type == "cuda":   # return cached blocks before the test split is allocated
        torch.cuda.empty_cache()
    test_split = data.test()
    _check_split("test", test_split, cfg)
    test_pred = _write_split_predictions(paths, "test", forward, test_split, cfg, device)
    run_provenance = provenance({"train": data.train, "val": data.val, "test": test_split}, device)
    del test_split
    finalize_run(paths, cfg, val_pred, test_pred, extra={"best_epoch": best_epoch, "epochs": cfg.epochs},
                 provenance=run_provenance)
    _prune_to_best(paths, best_epoch)
    return "done"


def train_run(cfg: ExperimentConfig, seed: int, data: SplitData, paths: RunPaths, device: str,
              deadline: float | None = None, init_paths: dict[str, Path] | None = None,
              compile: bool | None = None) -> str:
    """Train (or resume) one run; return "done", or "stopped" when an epoch ends past `deadline` (Unix time)
    with epochs still to go. `compile=None` uses `torch.compile` on CUDA and eager mode elsewhere.

    A run with `final.json` but without both prediction CSVs (Drive lost one) is not trained again: its best
    checkpoint is reloaded and only the final predictions and `final.json` are redone."""
    if is_done(paths):
        prune_to_best(paths)
        return "done"
    for key, path in (init_paths or {}).items():
        if not Path(path).exists():
            raise _missing_checkpoint(f"{paths.run_id} (init_from {key!r})", Path(path),
                                      RunPaths(Path(path).parents[2], Path(path).parent.name))
    _check_split("train", data.train, cfg)
    _check_split("val", data.val, cfg)
    dev = torch.device(device)
    cuda = dev.type == "cuda"
    use_compile = cuda if compile is None else compile
    if cuda:   # float32 prediction may use TF32; the bf16 training pass is unaffected
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    config = dataclasses.asdict(cfg)
    run_provenance = provenance({"train": data.train, "val": data.val}, device)

    _seed_everything(seed)
    model = build_model(cfg, init_paths).to(dev)
    if cuda:
        model = model.to(memory_format=torch.channels_last)
        model.channels_last = True
    if use_compile and cuda:   # a fresh compile cache per run: old dynamo guards would keep earlier models alive
        torch._dynamo.reset()
    forward = compile_model(model) if use_compile else model   # checkpoints hold the uncompiled `model`
    if paths.final.exists():
        best_epoch = best_epoch_on_disk(paths, f"{paths.run_id} has final.json without both prediction CSVs and")
        log.warning("%s: final.json exists without both prediction CSVs; predicting again from epoch %d",
                    paths.run_id, best_epoch)
        return _finish(paths, cfg, model, forward, data, best_epoch, device)

    train_idx = _train_indices(len(data.train), cfg.max_train_samples)
    steps_per_epoch = math.ceil(len(train_idx) / cfg.batch_size)
    alpha = _alpha(data.train, train_idx, cfg).to(dev)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                  lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _schedule(steps_per_epoch, cfg.epochs))

    best_epoch, best_val_tss, last_epoch = 0, -math.inf, 0
    for stale in paths.checkpoint_dir.glob("*.tmp") if paths.checkpoint_dir.is_dir() else ():
        stale.unlink(missing_ok=True)
    found = _checkpoints(paths.checkpoint_dir)
    if found:
        last_epoch = max(found)
        state = torch.load(found[last_epoch], map_location="cpu", weights_only=False)
        _check_checkpoint(paths, found[last_epoch], state, config, run_provenance)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        best_epoch, best_val_tss = state["best_epoch"], state["best_val_tss"]
        _set_rng_state(state["rng"])
        log.info("%s: resuming after epoch %d (best epoch %d)", paths.run_id, last_epoch, best_epoch)
    _truncate_metrics(paths, last_epoch)

    val_idx = torch.arange(len(data.val)).to(data.val.device)
    for epoch in range(last_epoch + 1, cfg.epochs + 1):
        started = time.time()
        order = torch.randperm(len(train_idx), generator=torch.Generator().manual_seed(seed * 1000 + epoch))
        idx = train_idx[order].to(data.train.device)
        train_loss = train_one_epoch(forward, batches(data.train, idx, cfg.batch_size), optimizer, scheduler,
                                     alpha, cfg, device)
        scores = _val_scores(predict(forward, batches(data.val, val_idx, cfg.batch_size), device), alpha.cpu(), cfg)
        score = scores["val_tss"] if math.isfinite(scores["val_tss"]) else -math.inf
        if best_epoch == 0 or score > best_val_tss:
            best_epoch, best_val_tss = epoch, score
        record = {"epoch": epoch, "train_loss": train_loss, **scores, "seconds": time.time() - started}
        _append_metrics(paths, record)   # line first: a crash before the checkpoint only leaves a line to drop
        atomic_torch_save({
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "epoch": epoch,
            "best_epoch": best_epoch,
            "best_val_tss": best_val_tss,
            "rng": _rng_state(),
            "config": config,
            "provenance": run_provenance,
        }, _checkpoint_path(paths, epoch))
        _prune_checkpoints(paths, best_epoch)
        log.info("%s epoch %d/%d: %s", paths.run_id, epoch, cfg.epochs, json.dumps(record))
        if epoch < cfg.epochs and deadline is not None and time.time() > deadline:
            log.info("%s: deadline passed after epoch %d, stopping", paths.run_id, epoch)
            return "stopped"

    return _finish(paths, cfg, model, forward, data, best_epoch, device)
