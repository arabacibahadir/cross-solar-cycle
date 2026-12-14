"""Experiment configuration: one YAML file per run, validated on load."""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, get_args, get_origin, get_type_hints

import yaml

INPUT_CHOICES = ("bands", "tiers", "concat", "tier1", "tier2", "tier3", "tier4", "raw", "none")


@dataclass(frozen=True)
class ExperimentConfig:
    name: str
    kind: Literal["neural", "tabular"] = "neural"
    task: Literal["m1", "c1", "class4"] = "m1"
    dataset: Literal["real", "syn_band2", "syn_band3"] = "real"
    input: str = "bands"
    gate: Literal["ordinal", "free", "mean", "none"] = "none"
    temporal: Literal["none", "transformer", "gru", "lstm"] = "none"
    fusion: Literal["gated", "lmf", "late", "none"] = "none"
    frames: int = 1
    lambda_kl: float = 0.0
    tabular: Literal["logreg", "xgboost", "size_logreg"] | None = None
    init_from: dict[str, str] = field(default_factory=dict)
    epochs: int = 4
    batch_size: int = 256
    lr: float = 1e-4
    weight_decay: float = 0.05
    seeds: tuple[int, ...] = (0, 1, 2)
    window: int = 12
    min_valid: int = 6
    max_train_samples: int | None = None


def n_outputs(cfg: ExperimentConfig) -> int:
    """Number of output logits: 4 for the 4-class task, otherwise 1."""
    return 4 if cfg.task == "class4" else 1


def _check_choice(name: str, value: Any, choices: tuple) -> None:
    if value not in choices:
        raise ValueError(f"invalid value for field '{name}': {value!r}, expected one of {list(choices)}")


def _validate(cfg: ExperimentConfig) -> None:
    errors: list[str] = []
    hints = get_type_hints(ExperimentConfig)
    for f in dataclasses.fields(ExperimentConfig):
        hint = hints[f.name]
        value = getattr(cfg, f.name)
        if get_origin(hint) is Literal:
            _check_choice(f.name, value, get_args(hint))
        else:  # Optional[Literal[...]]: None is allowed, anything else must be a listed choice
            literals = [a for a in get_args(hint) if get_origin(a) is Literal]
            if literals and value is not None:
                _check_choice(f.name, value, get_args(literals[0]))
    _check_choice("input", cfg.input, INPUT_CHOICES)

    if cfg.kind == "tabular":
        if cfg.tabular is None:
            errors.append("field 'tabular' is required when kind is 'tabular'")
        if cfg.input != "none":
            errors.append("field 'input' must be 'none' when kind is 'tabular'")
    elif cfg.input == "none" and cfg.temporal == "none":
        errors.append("field 'temporal' must not be 'none' when a neural config has input 'none'")
    if cfg.input in ("bands", "tiers") and cfg.gate == "none":
        errors.append(f"field 'gate' must not be 'none' when input is '{cfg.input}'")
    if cfg.gate != "none" and cfg.input not in ("bands", "tiers"):
        errors.append(f"field 'gate' must be 'none' unless input is 'bands' or 'tiers', got input '{cfg.input}'")
    if cfg.lambda_kl != 0.0 and cfg.gate == "none":
        errors.append("field 'lambda_kl' needs per-band tokens, so 'gate' must not be 'none'")
    if cfg.lambda_kl > 0.0 and cfg.task == "class4":
        errors.append("field 'lambda_kl' must be 0 when task is 'class4': the cross-tier KL is the Bernoulli KL "
                      "of the binary task")
    if cfg.fusion == "gated" and cfg.temporal == "none":
        errors.append("field 'fusion' is 'gated' and needs a temporal branch ('temporal' is 'none')")
    if cfg.fusion == "late" and not {"a5", "b7"} <= set(cfg.init_from):
        errors.append("field 'init_from' must name 'a5' and 'b7' sources when fusion is 'late'")
    if cfg.window < 1:
        errors.append(f"field 'window' must be >= 1, got {cfg.window}")
    if not 1 <= cfg.min_valid <= cfg.window:
        errors.append(f"field 'min_valid' must satisfy 1 <= min_valid <= window ({cfg.window}), got {cfg.min_valid}")
    if errors:
        raise ValueError(f"invalid config '{cfg.name}': " + "; ".join(errors))


def load_config(path: str | Path) -> ExperimentConfig:
    """Load and validate a YAML experiment config. Raises ValueError naming the offending field."""
    with open(path) as fh:
        raw = yaml.safe_load(fh)
    if not isinstance(raw, dict):
        raise ValueError(f"config {path} must be a YAML mapping")
    known = {f.name for f in dataclasses.fields(ExperimentConfig)}
    unknown = sorted(set(raw) - known)
    if unknown:
        raise ValueError(f"unknown config field(s) {unknown} in {path}")
    if "name" not in raw:
        raise ValueError(f"missing required field 'name' in {path}")
    hints = get_type_hints(ExperimentConfig)
    for key, value in raw.items():  # YAML 1.1 reads `1e-3` as a string; fail here, not deep in the optimizer
        if hints[key] in (int, float) and (isinstance(value, bool) or not isinstance(value, (int, float))):
            raise ValueError(f"field '{key}' must be a number, got {value!r} in {path} (write 1e-3 as 0.001)")
    if "seeds" in raw:
        raw["seeds"] = tuple(raw["seeds"])
    if raw.get("init_from") is None:
        raw.pop("init_from", None)
    cfg = ExperimentConfig(**raw)
    _validate(cfg)
    return cfg
