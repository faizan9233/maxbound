"""The activation facts used by the analysis: interval images, Lipschitz bounds, error models."""

import math

import pytest
import torch
import torch.nn.functional as F

from maxbound.activations import ACTIVATIONS
from maxbound.values import LIB_UNDERFLOW_FLOOR

FLOAT32_IMPL = {
    "relu": torch.relu,
    "tanh": torch.tanh,
    "sigmoid": torch.sigmoid,
    "silu": F.silu,
    "gelu": F.gelu,
    "gelu_tanh": lambda t: F.gelu(t, approximate="tanh"),
}


def _random_intervals(n=300, seed=0):
    g = torch.Generator().manual_seed(seed)
    centers = (torch.rand(n, generator=g, dtype=torch.float64) - 0.5) * 12
    widths = torch.rand(n, generator=g, dtype=torch.float64) ** 3 * 6
    return centers - widths / 2, centers + widths / 2


@pytest.mark.parametrize("name", list(ACTIVATIONS))
def test_image_encloses_function_values(name):
    act = ACTIVATIONS[name]
    lo, hi = _random_intervals()
    img_lo, img_hi = act.image(lo, hi)
    s = torch.linspace(0, 1, 2001, dtype=torch.float64)
    pts = lo[:, None] + (hi - lo)[:, None] * s[None, :]
    vals = act.f(pts)
    assert (vals >= img_lo[:, None]).all() and (vals <= img_hi[:, None]).all()


@pytest.mark.parametrize("name", list(ACTIVATIONS))
def test_lipschitz_bounds_derivative(name):
    act = ACTIVATIONS[name]
    lo, hi = _random_intervals(seed=1)
    L = act.lipschitz(lo, hi)
    s = torch.linspace(0, 1, 2001, dtype=torch.float64)
    pts = lo[:, None] + (hi - lo)[:, None] * s[None, :]
    assert (act.df(pts).abs() <= L[:, None]).all()


@pytest.mark.parametrize("name", ["tanh", "sigmoid", "silu", "gelu", "gelu_tanh"])
def test_critical_points_are_zeros_of_second_derivative(name):
    act = ACTIVATIONS[name]
    for c in act.df_critical_points:
        t = torch.tensor(c, dtype=torch.float64, requires_grad=True)
        (d1,) = torch.autograd.grad(act.f(t), t, create_graph=True)
        (d2,) = torch.autograd.grad(d1, t)
        assert abs(d2.item()) < 1e-9


@pytest.mark.parametrize("name", ["silu", "gelu", "gelu_tanh"])
def test_minimum_facts(name):
    act = ACTIVATIONS[name]
    t = torch.linspace(-5, 5, 2_000_001, dtype=torch.float64)
    v = act.f(t)
    i = int(v.argmin())
    assert act.argmin_bracket[0] < t[i].item() < act.argmin_bracket[1]
    assert act.min_value_lower_bound <= v.min().item()
    assert act.min_value_lower_bound > v.min().item() - 1e-3  # and not uselessly loose


def _float32_grid() -> torch.Tensor:
    mags = torch.logspace(-30, math.log10(40), 200_001, dtype=torch.float64)
    return torch.cat([torch.linspace(-40, 40, 400_001, dtype=torch.float64), mags, -mags]).float()


@pytest.mark.parametrize("name", list(ACTIVATIONS))
def test_error_model_covers_pytorch_eager_float32(name):
    """The default assumption (4 ULPs) holds for PyTorch's own float32 kernels, with margin."""
    act = ACTIVATIONS[name]
    t32 = _float32_grid()
    t = t32.double()
    observed = (FLOAT32_IMPL[name](t32).double() - act.f(t)).abs()
    allowed = act.impl_error(t, t, 2.0**-24, 4.0) + 2.0**-150 + LIB_UNDERFLOW_FLOOR
    assert (observed <= allowed).all()


@pytest.mark.parametrize("name", ["tanh", "sigmoid", "silu", "gelu", "gelu_tanh"])
def test_error_model_covers_torch_compile_float32(name, requires_compile):
    act = ACTIVATIONS[name]
    t32 = _float32_grid()
    t = t32.double()
    with torch.no_grad():
        observed = (torch.compile(FLOAT32_IMPL[name])(t32).double() - act.f(t)).abs()
    allowed = act.impl_error(t, t, 2.0**-24, 4.0) + 2.0**-150 + LIB_UNDERFLOW_FLOOR
    assert (observed <= allowed).all()
