"""ResNet-18-style CNN with GroupNorm, shared across magnetic-field band tokens."""

from __future__ import annotations

import torch
from torch import nn


class BasicBlock(nn.Module):
    """Two 3x3 convs with GroupNorm and a residual connection.

    A 1x1 conv with GroupNorm sits on the shortcut when the stride or width changes.
    """

    def __init__(self, in_ch: int, out_ch: int, stride: int, groups: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, stride=stride, padding=1, bias=False)
        self.norm1 = nn.GroupNorm(groups, out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, stride=1, padding=1, bias=False)
        self.norm2 = nn.GroupNorm(groups, out_ch)
        self.act = nn.ReLU(inplace=True)
        self.shortcut: nn.Module
        if stride != 1 or in_ch != out_ch:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 1, stride=stride, bias=False),
                nn.GroupNorm(groups, out_ch),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.act(self.norm1(self.conv1(x)))
        out = self.norm2(self.conv2(out))
        return self.act(out + self.shortcut(x))


class BandEncoder(nn.Module):
    """Maps a [N, C, H, W] field to a [N, widths[-1]] embedding.

    Stem (3x3 conv, stride 2, GroupNorm, ReLU), then four stages of two BasicBlocks
    with strides (1, 2, 2, 2), then global average pooling. There are no BatchNorm
    layers, so the output of a sample does not depend on the rest of the batch.
    """

    STAGE_STRIDES = (1, 2, 2, 2)
    BLOCKS_PER_STAGE = 2

    def __init__(
        self,
        in_channels: int,
        widths: tuple[int, ...] = (32, 64, 128, 256),
        groups: int = 8,
    ) -> None:
        super().__init__()
        if len(widths) != len(self.STAGE_STRIDES):
            raise ValueError(f"widths must have {len(self.STAGE_STRIDES)} entries, got {widths}")
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, widths[0], 3, stride=2, padding=1, bias=False),
            nn.GroupNorm(groups, widths[0]),
            nn.ReLU(inplace=True),
        )
        blocks: list[nn.Module] = []
        in_ch = widths[0]
        for width, stride in zip(widths, self.STAGE_STRIDES):
            for i in range(self.BLOCKS_PER_STAGE):
                blocks.append(BasicBlock(in_ch, width, stride if i == 0 else 1, groups))
                in_ch = width
        self.stages = nn.Sequential(*blocks)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.out_dim = widths[-1]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pool(self.stages(self.stem(x))).flatten(1)
