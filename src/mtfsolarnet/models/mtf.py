"""Config-driven composition of every neural model: baselines B3-B7 and ablations A1-A9."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

import torch
from torch import nn

from mtfsolarnet.config import ExperimentConfig, load_config, n_outputs
from mtfsolarnet.data import build_input
from mtfsolarnet.models.band_encoder import BandEncoder
from mtfsolarnet.models.ctaf import CutoffGate
from mtfsolarnet.models.fusion import GatedFusion, Head, LowRankFusion
from mtfsolarnet.models.temporal import RecurrentEncoder, TemporalTransformer

CONFIGS_DIR = Path(__file__).resolve().parents[3] / "configs"

N_BANDS = 4
EMBED_DIM = 256          # width of the encoder output and of the band tokens
FEATURE_DIM = 112        # descriptor features per record
HIDDEN_DIM = 128         # width of the temporal vector u and of the fused vector o


@dataclass
class ModelOutput:
    """Result of a model forward pass; every field but `logits` is optional.

    logits: [B] (binary tasks) or [B, 4] (class4).
    weights: [B, 4] band weights of the gate.
    probs: [B, 4] cutoff distribution (ordinal gate only).
    expected_cutoff: [B] expected cutoff band (ordinal gate only).
    band_logits: [B, 4] head applied per band token (only when lambda_kl > 0).
    fused: [B, D] vector the head saw (o for A5, [o; b7 logit] for A9).
    """

    logits: torch.Tensor
    weights: torch.Tensor | None = None
    probs: torch.Tensor | None = None
    expected_cutoff: torch.Tensor | None = None
    band_logits: torch.Tensor | None = None
    fused: torch.Tensor | None = None


def _encoder_channels(cfg: ExperimentConfig) -> int:
    if cfg.input == "raw":
        return 1
    if cfg.input == "concat":
        return 12 * cfg.frames
    return 3 * cfg.frames  # bands, tiers and tier1..tier4: one tier plane per band token


class MTFModel(nn.Module):
    """One model for every neural config except late fusion (A9).

    Spatial branch: per-band tokens through a shared encoder and a cutoff gate (bands, tiers), or a
    single CNN pass (concat, tierK, raw). Temporal branch: transformer, GRU or LSTM over the 12 h
    descriptor sequence. Fusion: gated (temporal + spatial), low-rank (B6) or a linear layer
    (spatial only); B3 uses the temporal vector alone. A head maps the fused vector to the logits.
    """

    def __init__(self, cfg: ExperimentConfig) -> None:
        super().__init__()
        if cfg.kind != "neural":
            raise ValueError(f"MTFModel needs a neural config, got kind {cfg.kind!r}")
        if cfg.fusion == "late":
            raise ValueError("late fusion is built by LateFusion; use build_model for it")
        if cfg.fusion == "lmf" and (cfg.input == "none" or cfg.temporal != "none"):
            raise ValueError("fusion 'lmf' needs a spatial input and no temporal branch")
        self.cfg = cfg
        self.channels_last = False  # the trainer switches this on for CUDA

        self.encoder: BandEncoder | None = None
        self.gate: CutoffGate | None = None
        if cfg.input != "none":
            self.encoder = BandEncoder(_encoder_channels(cfg))
            if cfg.input in ("bands", "tiers"):
                self.gate = CutoffGate(EMBED_DIM, N_BANDS, mode=cfg.gate)

        self.temporal: TemporalTransformer | RecurrentEncoder | None = None
        if cfg.temporal == "transformer":
            self.temporal = TemporalTransformer(in_dim=FEATURE_DIM)
        elif cfg.temporal != "none":
            self.temporal = RecurrentEncoder(in_dim=FEATURE_DIM, d=HIDDEN_DIM, cell=cfg.temporal)

        self.fusion: nn.Module | None = None
        if cfg.input != "none":
            if cfg.temporal != "none":
                self.fusion = GatedFusion(EMBED_DIM, HIDDEN_DIM, HIDDEN_DIM)
            elif cfg.fusion == "lmf":
                self.fusion = LowRankFusion((EMBED_DIM, FEATURE_DIM), out=HIDDEN_DIM, rank=4)
            else:
                self.fusion = nn.Sequential(nn.Linear(EMBED_DIM, HIDDEN_DIM), nn.ReLU())

        self.head = Head(HIDDEN_DIM, n_outputs(cfg))

    def _encode(self, batch: dict) -> torch.Tensor:
        """CNN pass: [B, 4, 256] band embeddings for bands/tiers, otherwise [B, 256]."""
        cfg = self.cfg
        if cfg.input == "raw":
            x = batch["raw"]
        else:
            x = build_input(cfg.input, batch["membership"][:, -cfg.frames:])
        n = x.shape[0]
        if cfg.input in ("bands", "tiers"):
            x = x.flatten(0, 1)  # [B * 4, C, H, W]
        if self.channels_last:
            x = x.contiguous(memory_format=torch.channels_last)
        h = self.encoder(x)
        return h.view(n, N_BANDS, -1) if cfg.input in ("bands", "tiers") else h

    def _combine(self, f: torch.Tensor | None, u: torch.Tensor | None, last: torch.Tensor) -> torch.Tensor:
        """Fused vector o from the spatial vector f and the temporal vector u."""
        if f is None:  # B3: the temporal vector alone
            return u
        if u is not None:
            return self.fusion(f, u.to(f.dtype))
        if self.cfg.fusion == "lmf":
            return self.fusion(f, last)
        return self.fusion(f)

    def forward(self, batch: dict) -> ModelOutput:
        u = self.temporal(batch["seq"], batch["valid"]) if self.temporal is not None else None
        last = batch["last_features"]
        weights = probs = expected_cutoff = band_logits = None
        f = None
        tokens = None
        if self.encoder is not None:
            h = self._encode(batch)
            if self.gate is not None:
                gated = self.gate(h)
                f, tokens = gated.fused, gated.tokens
                weights, probs, expected_cutoff = gated.weights, gated.probs, gated.expected_cutoff
            else:
                f = h
        o = self._combine(f, u, last)
        logits = self.head(o)

        if self.cfg.lambda_kl > 0:
            # Head path per band token, batched over the 4 bands: head(fusion(token_b, u)).
            n = tokens.shape[0]
            flat = tokens.reshape(n * N_BANDS, -1)
            u_b = None if u is None else u.unsqueeze(1).expand(-1, N_BANDS, -1).reshape(n * N_BANDS, -1)
            last_b = last.unsqueeze(1).expand(-1, N_BANDS, -1).reshape(n * N_BANDS, -1)
            band_logits = self.head(self._combine(flat, u_b, last_b)).reshape(n, N_BANDS, *logits.shape[1:])
        return ModelOutput(logits, weights, probs, expected_cutoff, band_logits, o)


class LateFusion(nn.Module):
    """A9: a trainable A5 trunk plus a frozen B7 logit, joined by a new head on [o; b7 logit]."""

    def __init__(self, a5: MTFModel, b7: MTFModel) -> None:
        super().__init__()
        self.a5 = a5
        self.b7 = b7
        self.b7.requires_grad_(False)
        self.b7.eval()
        self.head = Head(HIDDEN_DIM + n_outputs(b7.cfg), n_outputs(a5.cfg))

    @property
    def channels_last(self) -> bool:
        return self.a5.channels_last

    @channels_last.setter
    def channels_last(self, value: bool) -> None:
        self.a5.channels_last = value
        self.b7.channels_last = value

    def train(self, mode: bool = True) -> "LateFusion":
        super().train(mode)
        self.b7.eval()  # frozen: dropout and any other train-time behaviour stay off
        return self

    def forward(self, batch: dict) -> ModelOutput:
        trunk = self.a5(batch)
        with torch.no_grad():
            b7_logit = self.b7(batch).logits
        if b7_logit.ndim == 1:
            b7_logit = b7_logit.unsqueeze(-1)
        fused = torch.cat([trunk.fused, b7_logit.to(trunk.fused.dtype)], dim=-1)
        return ModelOutput(
            self.head(fused),
            weights=trunk.weights,
            probs=trunk.probs,
            expected_cutoff=trunk.expected_cutoff,
            fused=fused,
        )


def _late_fusion_configs(cfg: ExperimentConfig) -> tuple[ExperimentConfig, ExperimentConfig]:
    """Configs of A9's sub-models: the A5 trunk (A9's own fields) and B7 on the same task."""
    trunk = replace(cfg, fusion="gated", init_from={})
    b7 = replace(load_config(CONFIGS_DIR / f"{cfg.init_from['b7']}.yaml"), task=cfg.task)
    return trunk, b7


def build_model(cfg: ExperimentConfig, init_paths: dict[str, Path] | None = None) -> nn.Module:
    """Build the model of a neural config.

    For late fusion, `init_paths["a5"]` and `init_paths["b7"]` name checkpoints whose "model" state
    dicts initialise the two sub-models; without them the sub-models start untrained.
    """
    if cfg.fusion != "late":
        return MTFModel(cfg)
    a5_cfg, b7_cfg = _late_fusion_configs(cfg)
    a5, b7 = MTFModel(a5_cfg), MTFModel(b7_cfg)
    for key, sub in (("a5", a5), ("b7", b7)):
        if init_paths and key in init_paths:
            state = torch.load(init_paths[key], map_location="cpu", weights_only=False)["model"]
            sub.load_state_dict(state)
    return LateFusion(a5, b7)


def model_needs(cfg: ExperimentConfig) -> dict:
    """Batch contents a config requires: `frames`, `need_raw` and `need_seq` (for DeviceSplit)."""
    if cfg.fusion == "late":
        parts = [model_needs(c) for c in _late_fusion_configs(cfg)]
        return {
            "frames": max(p["frames"] for p in parts),
            "need_raw": any(p["need_raw"] for p in parts),
            "need_seq": any(p["need_seq"] for p in parts),
        }
    return {"frames": cfg.frames, "need_raw": cfg.input == "raw", "need_seq": cfg.temporal != "none"}
