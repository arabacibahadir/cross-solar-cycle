from dataclasses import replace
from pathlib import Path

import pytest
import torch

from mtfsolarnet.config import load_config
from mtfsolarnet.models import LateFusion, MTFModel, build_model, model_needs

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
NEURAL = sorted(
    p for p in CONFIGS.glob("*.yaml")
    if load_config(p).kind == "neural" and load_config(p).fusion != "late"
)


def _cfg(name):
    return load_config(CONFIGS / f"{name}.yaml")


def _batch(cfg, b=2):
    need = model_needs(cfg)
    return {"membership": torch.randint(0, 16, (b, need["frames"], 3, 128, 128), dtype=torch.uint8),
            "raw": torch.randn(b, 1, 128, 128), "seq": torch.randn(b, 12, 112),
            "valid": torch.ones(b, 12, dtype=torch.bool), "last_features": torch.randn(b, 112)}


@pytest.mark.parametrize("path", NEURAL, ids=lambda p: p.stem)
def test_every_config_builds_and_runs(path):
    cfg = load_config(path)
    out = build_model(cfg)(_batch(cfg))
    assert out.logits.shape == ((2, 4) if cfg.task == "class4" else (2,))
    assert torch.isfinite(out.logits).all()


def test_config_names_match_file_stems():
    for path in CONFIGS.glob("*.yaml"):
        assert load_config(path).name == path.stem


def test_a4_reports_cutoff_and_a3_does_not():
    a4, a3 = _cfg("A4"), _cfg("A3")
    assert build_model(a4)(_batch(a4)).expected_cutoff.shape == (2,)
    assert build_model(a3)(_batch(a3)).expected_cutoff is None


def test_a5_exposes_gate_outputs_and_fused_vector():
    cfg = _cfg("A5")
    out = build_model(cfg)(_batch(cfg))
    assert out.weights.shape == (2, 4) and out.probs.shape == (2, 4)
    assert out.fused.shape == (2, 128)
    assert out.band_logits is None


def test_a6_returns_band_logits():
    cfg = _cfg("A6")
    assert build_model(cfg)(_batch(cfg)).band_logits.shape == (2, 4)


def test_band_logits_are_the_head_path_per_band_token():
    cfg = _cfg("A6")
    model = build_model(cfg).eval()
    batch = _batch(cfg)
    out = model(batch)
    # Recompute band 2 by hand: head(fusion(token_2, u)).
    from mtfsolarnet.data import build_input
    x = build_input(cfg.input, batch["membership"])
    tokens = model.gate(model.encoder(x.flatten(0, 1)).view(2, 4, -1)).tokens
    u = model.temporal(batch["seq"], batch["valid"])
    expected = model.head(model.fusion(tokens[:, 2], u))
    assert torch.allclose(out.band_logits[:, 2], expected, atol=1e-5)


def test_a5_parameter_count_is_about_four_million():
    n = sum(p.numel() for p in build_model(_cfg("A5")).parameters())
    assert 3.0e6 < n < 4.5e6                      # about 4 M parameters


def test_a5_forward_under_cpu_bf16_autocast():
    cfg = _cfg("A5")
    model = build_model(cfg).eval()
    with torch.autocast("cpu", dtype=torch.bfloat16):
        out = model(_batch(cfg))
    assert torch.isfinite(out.logits.float()).all()


def test_b6_under_cpu_bf16_autocast():
    cfg = _cfg("B6")
    model = build_model(cfg).eval()
    with torch.autocast("cpu", dtype=torch.bfloat16):
        out = model(_batch(cfg))
    assert torch.isfinite(out.logits.float()).all()


def test_channels_last_does_not_change_the_output():
    cfg = _cfg("A5")
    model = build_model(cfg).eval()
    batch = _batch(cfg)
    base = model(batch).logits
    model.channels_last = True
    assert torch.allclose(model(batch).logits, base, atol=1e-4)


def test_model_ignores_frames_beyond_its_own():
    cfg = _cfg("A7")                                  # frames 3
    model = build_model(cfg).eval()
    batch = _batch(cfg)
    longer = dict(batch, membership=torch.cat(
        [torch.randint(0, 16, (2, 2, 3, 128, 128), dtype=torch.uint8), batch["membership"]], dim=1))
    assert torch.allclose(model(longer).logits, model(batch).logits, atol=1e-6)


def test_model_needs():
    assert model_needs(_cfg("B7")) == {"frames": 1, "need_raw": True, "need_seq": False}
    assert model_needs(_cfg("A7")) == {"frames": 3, "need_raw": False, "need_seq": True}
    assert model_needs(_cfg("B4")) == {"frames": 1, "need_raw": False, "need_seq": False}
    assert model_needs(_cfg("A9")) == {"frames": 1, "need_raw": True, "need_seq": True}
    a9_wide = replace(_cfg("A9"), frames=3)
    assert model_needs(a9_wide)["frames"] == 3


def test_build_model_for_a9_without_checkpoints_builds_untrained_submodels():
    cfg = _cfg("A9")
    model = build_model(cfg)
    assert isinstance(model, LateFusion)
    assert model.a5.cfg.fusion == "gated" and model.a5.cfg.init_from == {}
    assert model.b7.cfg.input == "raw"
    assert model(_batch(cfg)).logits.shape == (2,)


def test_late_fusion_freezes_b7(tmp_path):
    a5c, b7c = _cfg("A5"), _cfg("B7")
    a5_state = build_model(a5c).state_dict()
    b7_state = build_model(b7c).state_dict()
    torch.save({"model": a5_state}, tmp_path / "a5.pt")
    torch.save({"model": b7_state}, tmp_path / "b7.pt")
    m = build_model(_cfg("A9"), {"a5": tmp_path / "a5.pt", "b7": tmp_path / "b7.pt"})
    m.train()
    assert not any(p.requires_grad for p in m.b7.parameters()) and not m.b7.training
    assert any(p.requires_grad for p in m.a5.parameters()) and m.a5.training
    assert any(p.requires_grad for p in m.head.parameters())
    assert all(torch.equal(m.a5.state_dict()[k], v) for k, v in a5_state.items())
    assert all(torch.equal(m.b7.state_dict()[k], v) for k, v in b7_state.items())
    out = m(_batch(a5c))
    assert out.logits.shape == (2,)
    assert out.fused.shape == (2, 129)
    assert out.expected_cutoff.shape == (2,) and out.weights.shape == (2, 4)
    assert out.logits.requires_grad                              # the trunk and head still train
    out.logits.sum().backward()
    assert all(p.grad is None for p in m.b7.parameters())


def test_late_fusion_appends_the_b7_logit():
    cfg = _cfg("A9")
    m = build_model(cfg).eval()
    batch = _batch(cfg)
    out = m(batch)
    assert torch.allclose(out.fused[:, -1], m.b7(batch).logits, atol=1e-6)
    assert torch.allclose(out.fused[:, :-1], m.a5(batch).fused, atol=1e-6)


def test_late_fusion_under_cpu_bf16_autocast():
    cfg = _cfg("A9")
    m = build_model(cfg).eval()
    with torch.autocast("cpu", dtype=torch.bfloat16):
        out = m(_batch(cfg))
    assert torch.isfinite(out.logits.float()).all()


def test_mtfmodel_rejects_late_fusion_configs():
    with pytest.raises(ValueError, match="late"):
        MTFModel(_cfg("A9"))
