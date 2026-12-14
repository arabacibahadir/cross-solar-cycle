import pytest
import torch

from mtfsolarnet.models.fusion import GatedFusion, Head, LowRankFusion
from mtfsolarnet.models.temporal import RecurrentEncoder, TemporalTransformer


def _invalid_prefix(batch: int, steps: int, n_invalid: int) -> torch.Tensor:
    valid = torch.ones(batch, steps, dtype=torch.bool)
    valid[:, :n_invalid] = False
    return valid


def test_transformer_ignores_values_at_invalid_steps():
    torch.manual_seed(0)
    enc = TemporalTransformer().eval()
    seq = torch.randn(2, 12, 112)
    valid = _invalid_prefix(2, 12, 5)
    other = seq.clone()
    other[:, :5] = 1e3
    assert torch.allclose(enc(seq, valid), enc(other, valid), atol=1e-5)
    with torch.no_grad():
        assert torch.allclose(enc(seq, valid), enc(other, valid), atol=1e-5)


def test_transformer_uses_order():
    torch.manual_seed(0)
    enc = TemporalTransformer().eval()
    seq = torch.randn(1, 12, 112)
    valid = torch.ones(1, 12, dtype=torch.bool)
    assert not torch.allclose(enc(seq, valid), enc(seq.flip(1), valid))


def test_transformer_shape_and_out_dim():
    torch.manual_seed(0)
    enc = TemporalTransformer(d=32, heads=4, layers=1, ff=64).eval()
    out = enc(torch.randn(3, 12, 112), _invalid_prefix(3, 12, 11))
    assert enc.out_dim == 32
    assert out.shape == (3, 32) and torch.isfinite(out).all()


@pytest.mark.parametrize("grad_enabled", [True, False])
def test_transformer_key_padding_mask_equals_shorter_sequence(grad_enabled):
    # With positions zeroed, masked keys must make a left-padded window equal the shorter one.
    torch.manual_seed(0)
    enc = TemporalTransformer(d=16, heads=2, layers=2, ff=32).eval()
    with torch.no_grad():
        enc.pos.zero_()
    seq = torch.randn(2, 12, 112)
    valid = _invalid_prefix(2, 12, 5)
    shorter = torch.ones(2, 7, dtype=torch.bool)
    with torch.set_grad_enabled(grad_enabled):
        padded = enc(seq, valid)
        reference = enc(seq[:, 5:], shorter)
    assert torch.allclose(padded, reference, atol=1e-5)


@pytest.mark.parametrize("module", [TemporalTransformer(), RecurrentEncoder(), RecurrentEncoder(cell="lstm")])
def test_encoders_survive_inf_at_invalid_steps(module):
    torch.manual_seed(0)
    module = module.eval()
    seq = torch.randn(2, 12, 112)
    valid = _invalid_prefix(2, 12, 5)
    zeroed, bad = seq.clone(), seq.clone()
    zeroed[:, :5] = 0.0
    bad[:, :5] = float("inf")
    out = module(bad, valid)
    assert torch.isfinite(out).all()
    assert torch.allclose(out, module(zeroed, valid), atol=1e-5)


@pytest.mark.parametrize("cell", ["gru", "lstm"])
def test_recurrent_shapes(cell):
    torch.manual_seed(0)
    enc = RecurrentEncoder(cell=cell)
    out = enc(torch.randn(3, 12, 112), torch.ones(3, 12, dtype=torch.bool))
    assert enc.out_dim == 128
    assert out.shape == (3, 128) and torch.isfinite(out).all()


@pytest.mark.parametrize("cell", ["gru", "lstm"])
def test_recurrent_ignores_values_at_invalid_steps(cell):
    torch.manual_seed(0)
    enc = RecurrentEncoder(cell=cell).eval()
    seq = torch.randn(2, 12, 112)
    valid = _invalid_prefix(2, 12, 5)
    other = seq.clone()
    other[:, :5] = 1e3
    assert torch.allclose(enc(seq, valid), enc(other, valid), atol=1e-5)


def test_recurrent_rejects_unknown_cell():
    with pytest.raises(ValueError):
        RecurrentEncoder(cell="rnn")  # type: ignore[arg-type]


def test_gated_fusion_saturated_gate_selects_f():
    torch.manual_seed(0)
    fu = GatedFusion(f_dim=8, u_dim=4, out=6)
    with torch.no_grad():
        fu.gate.weight.zero_()
        fu.gate.bias.fill_(50.0)
    f, u = torch.randn(2, 8), torch.randn(2, 4)
    assert torch.allclose(fu(f, u), fu.proj_f(f), atol=1e-5)


def test_gated_fusion_saturated_gate_selects_u():
    torch.manual_seed(0)
    fu = GatedFusion(f_dim=8, u_dim=4, out=6)
    with torch.no_grad():
        fu.gate.weight.zero_()
        fu.gate.bias.fill_(-50.0)
    f, u = torch.randn(2, 8), torch.randn(2, 4)
    assert torch.allclose(fu(f, u), fu.proj_u(u), atol=1e-5)


def test_low_rank_fusion_is_multilinear():
    torch.manual_seed(0)
    lmf = LowRankFusion((5, 3), out=4, rank=2)
    a, b = torch.randn(2, 5), torch.randn(2, 3)
    assert lmf(a, b).shape == (2, 4)
    assert lmf(torch.zeros(2, 5), b).shape == (2, 4)  # the appended 1 keeps unimodal terms
    assert not torch.allclose(lmf(torch.zeros(2, 5), b), lmf(torch.zeros(2, 5), torch.zeros(2, 3)))


def test_low_rank_fusion_matches_explicit_formula():
    torch.manual_seed(0)
    lmf = LowRankFusion((5, 3), out=4, rank=3)
    a, b = torch.randn(2, 5), torch.randn(2, 3)
    ones = torch.ones(2, 1)
    za, zb = torch.cat([a, ones], 1), torch.cat([b, ones], 1)
    expected = lmf.bias.expand(2, 4).clone()
    for r in range(3):
        expected = expected + (za @ lmf.factors[0][r]) * (zb @ lmf.factors[1][r])
    assert torch.allclose(lmf(a, b), expected, atol=1e-5)


def test_low_rank_fusion_output_scale_is_order_one():
    torch.manual_seed(0)
    lmf = LowRankFusion((256, 112), out=128, rank=4)
    out = lmf(torch.randn(512, 256), torch.randn(512, 112))
    assert 0.3 < out.std().item() < 5.0


def test_low_rank_fusion_rejects_wrong_modality_count():
    torch.manual_seed(0)
    lmf = LowRankFusion((5, 3), out=4, rank=2)
    with pytest.raises(ValueError):
        lmf(torch.zeros(2, 5))


def test_head_output_shapes():
    torch.manual_seed(0)
    assert Head(128, 1)(torch.zeros(4, 128)).shape == (4,)
    assert Head(128, 4)(torch.zeros(4, 128)).shape == (4, 4)
