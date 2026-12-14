import torch

from mtfsolarnet.models.band_encoder import BandEncoder


def test_output_shape_and_params():
    enc = BandEncoder(3)
    assert enc.out_dim == 256
    assert enc(torch.zeros(2, 3, 128, 128)).shape == (2, 256)
    n = sum(p.numel() for p in enc.parameters())
    assert 2.5e6 < n < 3.1e6  # about 2.8 M parameters


def test_other_input_widths():
    assert BandEncoder(12)(torch.zeros(1, 12, 128, 128)).shape == (1, 256)
    assert BandEncoder(1)(torch.zeros(1, 1, 128, 128)).shape == (1, 256)


def test_no_batchnorm():
    assert not any(isinstance(m, torch.nn.BatchNorm2d) for m in BandEncoder(3).modules())


def test_batch_independent_and_deterministic_in_eval():
    torch.manual_seed(0)
    enc = BandEncoder(3).eval()
    x = torch.randn(4, 3, 128, 128)
    with torch.no_grad():
        full = enc(x)
        single = enc(x[1:2])
    assert torch.allclose(full[1:2], single, atol=1e-5)


def test_gradients_reach_every_parameter():
    enc = BandEncoder(3)
    enc(torch.randn(2, 3, 128, 128)).sum().backward()
    assert all(p.grad is not None for p in enc.parameters())


def test_custom_widths_and_groups():
    enc = BandEncoder(3, widths=(16, 32, 64, 128), groups=4)
    assert enc.out_dim == 128
    assert enc(torch.zeros(1, 3, 128, 128)).shape == (1, 128)
