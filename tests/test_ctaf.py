import math

import pytest
import torch

from mtfsolarnet.models.ctaf import CutoffGate, GateOutput, cross_tier_kl, ordinal_weights


def test_ordinal_weights_are_monotone_and_start_at_one():
    p = torch.softmax(torch.randn(64, 4), dim=1)
    w = ordinal_weights(p)
    assert torch.allclose(w[:, 0], torch.ones(64))
    assert (w[:, :-1] >= w[:, 1:] - 1e-7).all() and (w >= 0).all()


def test_one_hot_cutoff_includes_bands_up_to_k():
    assert ordinal_weights(torch.tensor([[0.0, 1.0, 0.0, 0.0]])).tolist() == [[1.0, 1.0, 0.0, 0.0]]


def test_ordinal_weights_equal_reverse_cumulative_sum():
    p = torch.tensor([[0.1, 0.2, 0.3, 0.4], [0.25, 0.25, 0.25, 0.25]])
    expected = torch.tensor([[1.0, 0.9, 0.7, 0.4], [1.0, 0.75, 0.5, 0.25]])
    assert torch.allclose(ordinal_weights(p), expected, atol=1e-6)


def test_fused_is_weighted_mean_of_included_tokens():
    gate = CutoffGate(dim=8, mode="ordinal")
    torch.nn.init.zeros_(gate.band_embedding)
    h = torch.randn(1, 4, 8)
    with torch.no_grad():  # force p = one-hot at k = 2
        gate.mlp[-1].weight.zero_()
        gate.mlp[-1].bias.copy_(torch.tensor([0.0, 50.0, 0.0, 0.0]))
    out = gate(h)
    assert torch.allclose(out.fused, h[:, :2].mean(1), atol=1e-5)
    assert out.expected_cutoff.item() == pytest.approx(2.0, abs=1e-4)


def test_expected_cutoff_range():
    out = CutoffGate(dim=16)(torch.randn(32, 4, 16))
    assert ((out.expected_cutoff >= 1) & (out.expected_cutoff <= 4)).all()


def test_ordinal_output_shapes_and_tokens_include_band_embedding():
    gate = CutoffGate(dim=16)
    h = torch.randn(5, 4, 16)
    out = gate(h)
    assert isinstance(out, GateOutput)
    assert out.fused.shape == (5, 16)
    assert out.weights.shape == (5, 4)
    assert out.probs.shape == (5, 4) and torch.allclose(out.probs.sum(1), torch.ones(5))
    assert out.expected_cutoff.shape == (5,)
    assert torch.allclose(out.tokens, h + gate.band_embedding)


def test_free_gate_sums_to_one_and_has_no_cutoff():
    out = CutoffGate(dim=16, mode="free")(torch.randn(5, 4, 16))
    assert torch.allclose(out.weights.sum(1), torch.ones(5)) and out.expected_cutoff is None


def test_free_gate_fused_is_softmax_weighted_sum_of_tokens():
    out = CutoffGate(dim=16, mode="free")(torch.randn(3, 4, 16))
    expected = (out.weights[..., None] * out.tokens).sum(1)
    assert torch.allclose(out.fused, expected, atol=1e-6)


def test_mean_gate_is_plain_mean():
    gate = CutoffGate(dim=16, mode="mean")
    torch.nn.init.zeros_(gate.band_embedding)
    h = torch.randn(3, 4, 16)
    out = gate(h)
    assert torch.allclose(out.fused, h.mean(1), atol=1e-6)
    assert out.probs is None and out.expected_cutoff is None
    assert torch.allclose(out.weights, torch.full((3, 4), 0.25))
    assert out.tokens.shape == (3, 4, 16)


def test_mean_gate_has_no_mlp():
    assert not hasattr(CutoffGate(dim=16, mode="mean"), "mlp")


def test_gradients_reach_gate_and_embedding():
    gate = CutoffGate(dim=16)
    gate(torch.randn(4, 4, 16)).fused.sum().backward()
    assert gate.band_embedding.grad.abs().sum() > 0 and gate.mlp[0].weight.grad.abs().sum() > 0


def test_band_embedding_is_small_normal_parameter():
    gate = CutoffGate(dim=256)
    assert isinstance(gate.band_embedding, torch.nn.Parameter)
    assert gate.band_embedding.shape == (4, 256)
    assert 0.01 < gate.band_embedding.std().item() < 0.04


def test_wrong_band_count_raises():
    with pytest.raises(ValueError, match="bands"):
        CutoffGate(dim=16)(torch.randn(2, 3, 16))


def test_unknown_mode_raises():
    with pytest.raises(ValueError, match="mode"):
        CutoffGate(dim=16, mode="bogus")


def test_kl_is_zero_when_bands_agree_and_positive_otherwise():
    f = torch.tensor([0.3, -1.0])
    assert cross_tier_kl(f[:, None].repeat(1, 4), f).item() == pytest.approx(0.0, abs=1e-7)
    assert cross_tier_kl(torch.zeros(2, 4), torch.tensor([5.0, 5.0])).item() > 0


def test_kl_matches_direct_bernoulli_formula_in_float64():
    torch.manual_seed(0)
    band = torch.randn(16, 4, dtype=torch.float64) * 2
    fused = torch.randn(16, dtype=torch.float64) * 2
    p = torch.sigmoid(band)
    q = torch.sigmoid(fused)[:, None]
    direct = (p * torch.log(p / q) + (1 - p) * torch.log((1 - p) / (1 - q))).sum(1).mean()
    got = cross_tier_kl(band.float(), fused.float())
    assert got.item() == pytest.approx(direct.item(), rel=1e-4)


def test_kl_is_finite_for_extreme_logits():
    band = torch.tensor([[50.0, -50.0, 50.0, -50.0], [-50.0, 50.0, 0.0, 0.0]], requires_grad=True)
    fused = torch.tensor([-50.0, 50.0], requires_grad=True)
    kl = cross_tier_kl(band, fused)
    kl.backward()
    assert math.isfinite(kl.item()) and kl.item() > 0
    assert torch.isfinite(band.grad).all() and torch.isfinite(fused.grad).all()
