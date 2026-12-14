import numpy as np
import pytest
import torch

from mtfsolarnet.losses import class_balanced_alpha, focal_loss


def test_focal_reduces_to_weighted_bce():
    logits, y = torch.tensor([0.3, -1.2, 2.0]), torch.tensor([1.0, 0.0, 1.0])
    ref = torch.nn.functional.binary_cross_entropy_with_logits(logits, y)
    assert focal_loss(logits, y, torch.tensor([1.0, 1.0]), gamma=0.0).item() == pytest.approx(ref.item(), rel=1e-6)


def test_focal_downweights_easy_examples():
    a = torch.tensor([1.0, 1.0])
    easy = focal_loss(torch.tensor([6.0]), torch.tensor([1.0]), a)
    hard = focal_loss(torch.tensor([-1.0]), torch.tensor([1.0]), a)
    assert easy.item() < 1e-4 * hard.item()


def test_alpha_favours_the_rare_class():
    a = class_balanced_alpha([10000, 500])
    assert a.sum() == pytest.approx(2.0) and a[1] > a[0]


def test_alpha_is_finite_for_empty_class():
    a = class_balanced_alpha([1000, 100, 10, 0])
    assert np.isfinite(a).all() and a[3] == pytest.approx(a[2])
    assert a.sum() == pytest.approx(4.0)


def test_multiclass_focal_shape():
    assert focal_loss(torch.randn(5, 4), torch.tensor([0, 1, 2, 3, 0]), torch.ones(4)).ndim == 0


def test_binary_alpha_weights_each_class():
    logits, y = torch.tensor([0.5, 0.5]), torch.tensor([1.0, 0.0])
    plain = focal_loss(logits, y, torch.tensor([1.0, 1.0]), gamma=0.0)
    pos_heavy = focal_loss(logits, y, torch.tensor([1.0, 3.0]), gamma=0.0)
    p = torch.sigmoid(torch.tensor(0.5))
    assert plain.item() == pytest.approx(-0.5 * (torch.log(p) + torch.log(1 - p)).item(), rel=1e-6)
    assert pos_heavy.item() == pytest.approx(-0.5 * (3 * torch.log(p) + torch.log(1 - p)).item(), rel=1e-6)


def test_multiclass_matches_cross_entropy_when_unweighted():
    logits, y = torch.randn(6, 4), torch.tensor([0, 1, 2, 3, 0, 2])
    ref = torch.nn.functional.cross_entropy(logits, y)
    assert focal_loss(logits, y, torch.ones(4), gamma=0.0).item() == pytest.approx(ref.item(), rel=1e-6)


def test_focal_is_finite_and_float32_for_extreme_bf16_logits():
    logits = torch.tensor([80.0, -80.0, 80.0], dtype=torch.bfloat16)
    y = torch.tensor([0.0, 1.0, 1.0])
    out = focal_loss(logits, y, torch.tensor([1.0, 1.0]))
    assert out.dtype == torch.float32 and torch.isfinite(out)


def test_focal_gradient_flows_and_is_finite():
    logits = torch.tensor([30.0, -30.0, 0.2], requires_grad=True)
    focal_loss(logits, torch.tensor([0.0, 1.0, 1.0]), torch.tensor([1.0, 2.0])).backward()
    assert torch.isfinite(logits.grad).all()
