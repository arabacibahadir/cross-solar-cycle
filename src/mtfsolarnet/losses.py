"""Class-balanced focal loss."""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch
import torch.nn.functional as F


def class_balanced_alpha(counts: Sequence[int], beta: float = 0.999) -> np.ndarray:
    """Class weights from the effective number of samples (Cui et al., 2019), normalised to sum to the class count.

    alpha_c is proportional to (1 - beta) / (1 - beta^n_c). An empty class gets the largest finite weight of the
    other classes, so the result is always finite.
    """
    n = np.asarray(counts, dtype=np.float64)
    present = n > 0
    alpha = np.ones(len(n))
    if present.any():
        effective = (1.0 - np.power(beta, n[present])) / (1.0 - beta)
        alpha[present] = 1.0 / effective
        alpha[~present] = alpha[present].max()
    return alpha * (len(n) / alpha.sum())


def focal_loss(logits: torch.Tensor, targets: torch.Tensor, alpha: torch.Tensor, gamma: float = 2.0) -> torch.Tensor:
    """Mean focal loss, -alpha_y (1 - p_t)^gamma log p_t, computed in float32.

    Binary: `logits` is [B], `targets` is [B] in {0, 1} and `alpha` is [alpha_neg, alpha_pos].
    Multiclass: `logits` is [B, C], `targets` is [B] of class indices and `alpha` is [C].
    """
    logits = logits.float()
    alpha = alpha.to(device=logits.device, dtype=torch.float32)
    if logits.ndim == 1:
        positive = targets > 0.5
        log_pt = torch.where(positive, F.logsigmoid(logits), F.logsigmoid(-logits))
        one_minus_pt = torch.where(positive, torch.sigmoid(-logits), torch.sigmoid(logits))
        weight = alpha[positive.long()]
    else:
        index = targets.long()
        log_pt = F.log_softmax(logits, dim=-1).gather(1, index[:, None])[:, 0]
        one_minus_pt = (1.0 - log_pt.exp()).clamp_min(0.0)
        weight = alpha[index]
    return (-weight * one_minus_pt.pow(gamma) * log_pt).mean()
