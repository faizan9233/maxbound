"""Tiny cases whose bound can be worked out with pencil and paper."""

import math

import pytest
import torch
import torch.nn as nn

from maxbound import InputBox, MaxBound, analyze, sanity_check
from maxbound.floats import gamma
from maxbound.zoo import CastWrapper

U32 = 2.0**-24
U16 = 2.0**-11


def _linear(weight, bias=None) -> nn.Linear:
    w = torch.tensor(weight, dtype=torch.float32)
    lin = nn.Linear(w.shape[1], w.shape[0], bias=bias is not None)
    with torch.no_grad():
        lin.weight.copy_(w)
        if bias is not None:
            lin.bias.copy_(torch.tensor(bias))
    return lin.eval()


def test_sum_of_two_inputs():
    """y = x1 + x2 with x in [0, 1]^2, float32 on both sides.

    By hand: the two products 1*x_i plus one addition; Higham's lemma with k = 2 terms
    gives |ŷ - y| <= gamma_2 (|x1| + |x2|) <= 2 gamma_2 for each side, so the bound on
    |model - compiled| is 4 gamma_2 ≈ 8u. (A sharper hand argument: only the addition
    rounds, so each side errs by <= u|x1+x2| <= 2u, i.e. 4u in total; the lemma's
    general bound is within a factor 2 of that.)
    """
    model = _linear([[1.0, 1.0]])
    X = InputBox(torch.zeros(1, 2), torch.ones(1, 2))
    bound = MaxBound(model, model, X)
    assert bound == pytest.approx(4 * gamma(2, U32), rel=1e-8)
    assert bound >= 4 * U32


def test_provably_inactive_relu_gives_zero():
    """relu(-x - 1) with x in [0, 1]: the pre-activation is <= -1 + tiny error, so the output
    is exactly 0 on both sides, whatever the rounding. The bound must be exactly 0."""
    model = nn.Sequential(_linear([[-1.0]], [-1.0]), nn.ReLU()).eval()
    X = InputBox(torch.zeros(1, 1), torch.ones(1, 1))
    assert MaxBound(model, model, X) == 0.0


def test_weight_change_is_bounded_almost_exactly():
    """Model y = x, 'compiled' y = 1.5x, x in [0, 2]: the true max difference is 0.5 * 2 = 1."""
    model = _linear([[1.0]])
    compiled = _linear([[1.5]])
    X = InputBox(torch.zeros(1, 1), torch.full((1, 1), 2.0))
    bound = MaxBound(model, compiled, X)
    assert 1.0 <= bound <= 1.0 + 1e-6
    assert sanity_check(model, compiled, X, bound=bound).max_observed == pytest.approx(1.0)


def test_half_precision_cast():
    """Model = identity, compiled = identity run in float16, x in [0, 1].

    By hand: rounding x to float16 errs by at most u16 * |x| <= 2^-11 (plus half the
    smallest float16 subnormal for underflow); converting back to float32 is exact.
    """
    model = nn.Identity()
    compiled = CastWrapper(nn.Identity(), torch.float16)
    X = InputBox(torch.zeros(1, 64), torch.ones(1, 64))
    bound = MaxBound(model, compiled, X)
    assert bound == pytest.approx(U16 + 2.0**-25, rel=1e-6)
    check = sanity_check(model, compiled, X, bound=bound)
    assert check.passed and check.max_observed > 0


def test_possible_overflow_gives_infinite_bound():
    """2000 * x for x in [40, 60] can reach 120000 > 65504 = largest float16."""
    model = _linear([[2000.0]])
    compiled = CastWrapper(_linear([[2000.0]]).half(), torch.float16)
    X = InputBox(torch.full((1, 1), 40.0), torch.full((1, 1), 60.0))
    report = analyze(model, compiled, X)
    assert report.bound == math.inf
    assert any("float16" in p and "overflow" in p for p in report.problems)


class _RSqrt(nn.Module):
    def forward(self, x):
        return torch.rsqrt(x)


def test_rsqrt_near_zero_gives_infinite_bound():
    model = _RSqrt()
    X = InputBox(torch.zeros(1, 3), torch.ones(1, 3))
    report = analyze(model, model, X)
    assert report.bound == math.inf
    assert any("rsqrt" in p for p in report.problems)
    # away from zero it is finite and holds
    X2 = InputBox(torch.full((1, 3), 0.5), torch.ones(1, 3))
    assert math.isfinite(MaxBound(model, model, X2))
