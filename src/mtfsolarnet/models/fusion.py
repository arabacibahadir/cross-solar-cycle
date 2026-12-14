"""Fusion of the spatial vector f with the temporal vector u, and the prediction head."""

from __future__ import annotations

import math

import torch
from torch import nn


class GatedFusion(nn.Module):
    """o = sigmoid(W_g [f; u]) * W_f f + (1 - sigmoid(W_g [f; u])) * W_u u."""

    def __init__(self, f_dim: int = 256, u_dim: int = 128, out: int = 128) -> None:
        super().__init__()
        self.out_dim = out
        self.gate = nn.Linear(f_dim + u_dim, out)
        self.proj_f = nn.Linear(f_dim, out)
        self.proj_u = nn.Linear(u_dim, out)

    def forward(self, f: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        g = torch.sigmoid(self.gate(torch.cat([f, u], dim=-1)))
        return g * self.proj_f(f) + (1.0 - g) * self.proj_u(u)


class LowRankFusion(nn.Module):
    """Low-rank multimodal fusion (Liu et al., ACL 2018).

    h = sum_{i=1..rank} prod_m (z~_m W_m^(i)) + bias, with z~_m = [z_m; 1].
    """

    def __init__(self, dims: tuple[int, ...], out: int = 128, rank: int = 4) -> None:
        super().__init__()
        self.out_dim = out
        self.dims = tuple(dims)
        self.factors = nn.ParameterList(
            nn.Parameter(torch.randn(rank, d + 1, out) * math.sqrt(2.0 / (d + 1 + out)))
            for d in self.dims
        )
        self.bias = nn.Parameter(torch.zeros(out))

    def forward(self, *zs: torch.Tensor) -> torch.Tensor:
        """Fuse one [B, dim_m] tensor per modality into [B, out]."""
        if len(zs) != len(self.factors):
            raise ValueError(f"expected {len(self.factors)} modalities, got {len(zs)}")
        prod = None
        for z, factor in zip(zs, self.factors):
            z1 = torch.cat([z, torch.ones_like(z[:, :1])], dim=-1)
            proj = torch.einsum("bd,rdo->rbo", z1, factor.to(z1.dtype))
            prod = proj if prod is None else prod * proj
        return prod.sum(0) + self.bias.to(prod.dtype)


class Head(nn.Module):
    """Linear(in, 64) - ReLU - Dropout(0.1) - Linear(64, out); squeezes a single output."""

    def __init__(self, in_dim: int = 128, out_dim: int = 1) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 64), nn.ReLU(), nn.Dropout(0.1), nn.Linear(64, out_dim)
        )
        self.squeeze = out_dim == 1

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.net(x)
        return y.squeeze(-1) if self.squeeze else y
