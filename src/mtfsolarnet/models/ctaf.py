"""Cross-Tier Adaptive Fusion (CTAF): a learned cutoff gate over per-band embeddings."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch
import torch.nn.functional as F
from torch import nn

GateMode = Literal["ordinal", "free", "mean"]


def ordinal_weights(p: torch.Tensor) -> torch.Tensor:
    """Reverse cumulative sum of a cutoff distribution: w_b = sum_{k >= b} p_k.

    Args:
        p: [B, K] probabilities over the cutoff band k = 1..K.

    Returns:
        [B, K] non-increasing weights with w_1 = sum_k p_k (1 for a distribution).
    """
    return p.flip(1).cumsum(1).flip(1)


@dataclass
class GateOutput:
    """Result of a CutoffGate forward pass.

    fused: [B, D] fused vector.
    weights: [B, K] band weights (1/K each in mean mode).
    probs: [B, K] cutoff distribution (ordinal mode only).
    expected_cutoff: [B] expected cutoff index in [1, K] (ordinal mode only).
    tokens: [B, K, D] band tokens h_b + e_b.
    """

    fused: torch.Tensor
    weights: torch.Tensor
    probs: torch.Tensor | None
    expected_cutoff: torch.Tensor | None
    tokens: torch.Tensor


class CutoffGate(nn.Module):
    """Fuses K band embeddings with a learned gate.

    Tokens are x_b = h_b + e_b with a learned band embedding e. The context is the mean
    of the tokens over bands only, and an MLP maps it to K logits z.

    - ordinal: p = softmax(z), w = ordinal_weights(p), f = sum_b w_b x_b / sum_b w_b.
      Since w_1 = 1 the denominator is never zero.
    - free: w = softmax(z), f = sum_b w_b x_b.
    - mean: w = 1/K, f = mean_b x_b, with no MLP.
    """

    def __init__(
        self,
        dim: int = 256,
        n_bands: int = 4,
        mode: GateMode = "ordinal",
        hidden: int = 128,
    ) -> None:
        super().__init__()
        if mode not in ("ordinal", "free", "mean"):
            raise ValueError(f"Unknown gate mode {mode!r}; expected ordinal, free or mean")
        self.dim = dim
        self.n_bands = n_bands
        self.mode = mode
        self.band_embedding = nn.Parameter(torch.randn(n_bands, dim) * 0.02)
        if mode != "mean":
            self.mlp = nn.Sequential(
                nn.Linear(dim, hidden),
                nn.ReLU(),
                nn.Linear(hidden, n_bands),
            )

    def forward(self, h: torch.Tensor) -> GateOutput:
        """Fuse per-band embeddings h of shape [B, K, D]."""
        if h.ndim != 3 or h.shape[1] != self.n_bands:
            raise ValueError(
                f"Expected h of shape [B, {self.n_bands} bands, {self.dim}], got {tuple(h.shape)}"
            )
        tokens = h + self.band_embedding
        batch = h.shape[0]
        if self.mode == "mean":
            weights = tokens.new_full((batch, self.n_bands), 1.0 / self.n_bands)
            return GateOutput(tokens.mean(dim=1), weights, None, None, tokens)

        logits = self.mlp(tokens.mean(dim=1))
        if self.mode == "free":
            weights = torch.softmax(logits, dim=1)
            fused = (weights.unsqueeze(-1) * tokens).sum(dim=1)
            return GateOutput(fused, weights, None, None, tokens)

        probs = torch.softmax(logits, dim=1)
        weights = ordinal_weights(probs)
        fused = (weights.unsqueeze(-1) * tokens).sum(dim=1) / weights.sum(dim=1, keepdim=True)
        bands = torch.arange(1, self.n_bands + 1, device=probs.device, dtype=probs.dtype)
        expected_cutoff = (probs * bands).sum(dim=1)
        return GateOutput(fused, weights, probs, expected_cutoff, tokens)


def cross_tier_kl(band_logits: torch.Tensor, fused_logits: torch.Tensor) -> torch.Tensor:
    """Mean over the batch of sum_b KL(Bern(sigmoid(band_b)) || Bern(sigmoid(fused))).

    Args:
        band_logits: [B, K] per-band logits.
        fused_logits: [B] logits of the fused prediction.

    Returns:
        Scalar tensor. Computed in float32 from logits via logsigmoid for stability.
    """
    a = band_logits.float()
    b = fused_logits.float().unsqueeze(1)
    log_p, log_not_p = F.logsigmoid(a), F.logsigmoid(-a)
    log_q, log_not_q = F.logsigmoid(b), F.logsigmoid(-b)
    kl = torch.sigmoid(a) * (log_p - log_q) + torch.sigmoid(-a) * (log_not_p - log_not_q)
    return kl.sum(dim=1).mean()
