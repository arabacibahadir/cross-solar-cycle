"""Temporal encoders: a 12 h sequence of descriptor features -> one vector u."""

from __future__ import annotations

from typing import Literal

import torch
from torch import nn


class TemporalTransformer(nn.Module):
    """Small Transformer encoder with a learned positional embedding and a masked mean pool.

    Invalid steps are removed from attention via the key padding mask and from the pool via
    the validity weights. Their input is also zeroed, so their values cannot matter at all.
    """

    def __init__(
        self,
        in_dim: int = 112,
        d: int = 128,
        heads: int = 4,
        layers: int = 2,
        length: int = 12,
        ff: int = 512,
    ) -> None:
        super().__init__()
        self.out_dim = d
        self.proj = nn.Linear(in_dim, d)
        self.pos = nn.Parameter(torch.randn(1, length, d) * 0.02)
        self.layers = nn.ModuleList(
            nn.TransformerEncoderLayer(d, heads, ff, dropout=0.1, batch_first=True)
            for _ in range(layers)
        )

    def forward(self, seq: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        """Encode a window.

        Args:
            seq: [B, T, in_dim] features, zero at invalid steps upstream.
            valid: [B, T] bool, True where the step holds a real record.

        Returns:
            [B, d] masked mean over valid steps.
        """
        seq = torch.where(valid.unsqueeze(-1), seq, torch.zeros_like(seq))
        x = self.proj(seq) + self.pos[:, : seq.size(1)]
        pad = ~valid
        for layer in self.layers:
            x = layer(x, src_key_padding_mask=pad)
        weights = valid.to(x.dtype).unsqueeze(-1)
        count = valid.sum(1, keepdim=True).clamp(min=1).to(x.dtype)
        return (x * weights).sum(1) / count


class RecurrentEncoder(nn.Module):
    """One-layer GRU or LSTM over [seq * valid, valid]; the output is the final hidden state."""

    def __init__(
        self, in_dim: int = 112, d: int = 128, cell: Literal["gru", "lstm"] = "gru"
    ) -> None:
        super().__init__()
        if cell not in ("gru", "lstm"):
            raise ValueError(f"cell must be 'gru' or 'lstm', got {cell!r}")
        self.out_dim = d
        rnn = nn.GRU if cell == "gru" else nn.LSTM
        self.rnn = rnn(in_dim + 1, d, num_layers=1, batch_first=True)

    def forward(self, seq: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        """Encode a window.

        Args:
            seq: [B, T, in_dim] features.
            valid: [B, T] bool, True where the step holds a real record.

        Returns:
            [B, d] final hidden state of the single layer.
        """
        keep = valid.unsqueeze(-1)
        seq = torch.where(keep, seq, torch.zeros_like(seq))
        _, h_n = self.rnn(torch.cat([seq, keep.to(seq.dtype)], dim=-1))
        if isinstance(h_n, tuple):  # LSTM returns (h_n, c_n)
            h_n = h_n[0]
        return h_n[-1]
