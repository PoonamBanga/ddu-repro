import pytest

torch = pytest.importorskip("torch")
import torch.nn as nn  # noqa: E402

from ddu.models import ResNet18, conv_operator_norm, make_conv  # noqa: E402


@pytest.mark.parametrize("mod", [False, True])
def test_shapes(mod):
    m = ResNet18(spectral_norm=True, mod=mod).eval()
    x = torch.randn(2, 3, 32, 32)
    assert m(x).shape == (2, 10)
    assert m.features(x).shape == (2, 512)


@pytest.mark.parametrize("stride", [1, 2])
def test_conv_operator_norm_is_bounded(stride):
    torch.manual_seed(0)
    coeff = 0.5  # small, so the constraint is active
    conv = make_conv(3, 4, 3, stride, input_size=8, spectral_norm=True, coeff=coeff, n_power_iterations=1)
    conv.train()
    for _ in range(50):  # each access to .weight in training mode runs one power-iteration step
        _ = conv.weight
    assert conv_operator_norm(conv, 8) <= coeff * 1.02


def test_matrix_norm_for_1x1():
    torch.manual_seed(0)
    conv = make_conv(8, 16, 1, 2, input_size=8, spectral_norm=True, coeff=0.5, n_power_iterations=1)
    conv.train()
    for _ in range(50):
        _ = conv.weight
    sigma = torch.linalg.matrix_norm(conv.weight.detach().flatten(1), ord=2).item()
    assert sigma <= 0.5 * 1.02


def test_no_sn_on_final_layer_or_bn():
    m = ResNet18(spectral_norm=True, mod=True)
    assert not hasattr(m.fc, "parametrizations")
    assert all(not hasattr(b, "parametrizations") for b in m.modules() if isinstance(b, nn.BatchNorm2d))


def test_mod_uses_parameter_free_shortcuts():
    m = ResNet18(spectral_norm=True, mod=True)
    assert not any(isinstance(c, nn.Conv2d) and c.kernel_size == (1, 1) for c in m.modules())


def test_state_dict_round_trip():
    m, m2 = ResNet18(spectral_norm=True, mod=True), ResNet18(spectral_norm=True, mod=True)
    m2.load_state_dict(m.state_dict())
    m.eval(), m2.eval()
    x = torch.randn(1, 3, 32, 32)
    assert torch.allclose(m(x), m2(x))
