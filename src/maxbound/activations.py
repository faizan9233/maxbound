"""Facts about each supported activation function that the error analysis relies on.

For an activation ``f`` the analysis needs three things:

* ``image(lo, hi)``: a sound enclosure of ``f([lo, hi])`` (for the exact-value intervals);
* ``lipschitz(a, b)``: a sound upper bound on ``|f'|`` over ``[a, b]``, which bounds how
  much an input deviation can grow: ``|f(x̂) - f(x)| <= L * |x̂ - x|``;
* ``impl_error(a, b, u, ulp)``: an upper bound on ``|f̂(t) - f(t)|`` for ``t`` in ``[a, b]``,
  where ``f̂`` is the floating-point implementation (an *assumption* about the math
  library, see the README).

Float64 evaluations below use cancellation-free formulas (e.g. ``1 + tanh(z) =
2 sigmoid(2z)``, ``1 - tanh(t)^2 = 4 sigmoid(2t) sigmoid(-2t)``), so each value is accurate
to a few float64 ULPs relative; results are then padded by ``EVAL_PAD`` (relative, and
absolute for derivatives) to cover that error with a wide margin.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor

from .floats import TINY

EVAL_PAD = 2.0**-36  # ~1.5e-11 padding, far above the float64 evaluation error

_SQRT2 = math.sqrt(2.0)
_INV_SQRT_2PI = 1.0 / math.sqrt(2.0 * math.pi)
_K_TANH = math.sqrt(2.0 / math.pi)
_C_TANH = 0.044715


def _pad_up(t: Tensor) -> Tensor:
    return t + t.abs() * EVAL_PAD + TINY


def _pad_down(t: Tensor) -> Tensor:
    return t - t.abs() * EVAL_PAD - TINY


class Activation:
    """Base class. Subclasses define ``f``, ``df`` and the class attributes below.

    Attributes:
        name: Canonical name.
        exact: True if the float implementation is exact (no rounding), as for ReLU.
        error_scales_with_input: False: error model ``c*u*|f(t)|`` (relative);
            True: ``c*u*|t|`` (GELU, whose relative error is unbounded near its zeros).
        df_critical_points: Interior points where ``|f'|`` can peak, i.e. the zeros of
            ``f''``. Between them ``f'`` is monotone, so the maximum of ``|f'|`` on an
            interval is attained at an endpoint or at one of these points.
        argmin_bracket: For non-monotone ``f`` (GELU, SiLU), an interval known to contain
            the unique minimizer. ``None`` for monotone ``f``.
        min_value_lower_bound: A number <= the global minimum of ``f`` (non-monotone only).
    """

    name = "base"
    exact = False
    error_scales_with_input = False
    df_critical_points: tuple[float, ...] = ()
    argmin_bracket: tuple[float, float] | None = None
    min_value_lower_bound: float | None = None

    def f(self, t: Tensor) -> Tensor:  # pragma: no cover - abstract
        raise NotImplementedError

    def df(self, t: Tensor) -> Tensor:  # pragma: no cover - abstract
        raise NotImplementedError

    # ------------------------------------------------------------------ interval image
    def image(self, lo: Tensor, hi: Tensor) -> tuple[Tensor, Tensor]:
        """Sound enclosure of ``{f(t) : lo <= t <= hi}``, elementwise.

        Monotone ``f``: the image is ``[f(lo), f(hi)]``. A function with a single
        minimizer (GELU, SiLU) is monotone on any interval that avoids the minimizer, so
        the same holds there; otherwise the lower end is the known global minimum.
        """
        a, b = self.f(lo), self.f(hi)
        out_lo, out_hi = torch.minimum(a, b), torch.maximum(a, b)
        if self.argmin_bracket is not None:
            left, right = self.argmin_bracket
            touches = (hi >= left) & (lo <= right)
            floor = torch.full_like(out_lo, self.min_value_lower_bound)
            out_lo = torch.where(touches, torch.minimum(out_lo, floor), out_lo)
        return _pad_down(out_lo), _pad_up(out_hi)

    # ------------------------------------------------------------------ Lipschitz constant
    def lipschitz(self, a: Tensor, b: Tensor) -> Tensor:
        """Upper bound on ``max |f'(t)|`` for ``t`` in ``[a, b]``, elementwise."""
        L = torch.maximum(self.df(a).abs(), self.df(b).abs())
        for c in self.df_critical_points:
            inside = (a <= c) & (c <= b)
            peak = self.df(torch.tensor(c, dtype=torch.float64)).abs()
            L = torch.where(inside, torch.maximum(L, peak), L)
        # relative pad for evaluation error, absolute pad for derivatives near their zeros
        return _pad_up(L) + EVAL_PAD

    # ------------------------------------------------------------------ implementation error
    def impl_error(self, a: Tensor, b: Tensor, u: float, ulp: float) -> Tensor:
        """Assumed bound on ``|f̂(t) - f(t)|`` for ``t`` in ``[a, b]`` (absolute floor added by caller).

        ``ulp`` is the assumed accuracy of the underlying math-library function (exp,
        tanh, erf) in ULPs. One ULP of ``y`` is at most ``2u|y|``, so ``ulp`` ULPs is a
        relative error of ``2*ulp*u``; ``+2`` accounts for up to two extra correctly
        rounded operations around it (e.g. ``x / (1 + exp(-x))``). The GELU model is
        derived in the README.
        """
        if self.exact:
            return torch.zeros_like(a)
        if self.error_scales_with_input:
            return (2.0 * ulp + 4.0) * u * torch.maximum(a.abs(), b.abs())
        f_lo, f_hi = self.image(a, b)
        return (2.0 * ulp + 2.0) * u * torch.maximum(f_lo.abs(), f_hi.abs())


class ReLU(Activation):
    name = "relu"
    exact = True  # max(x, 0) involves no rounding

    def f(self, t: Tensor) -> Tensor:
        return t.clamp_min(0.0)

    def df(self, t: Tensor) -> Tensor:
        return (t > 0).to(torch.float64)

    def lipschitz(self, a: Tensor, b: Tensor) -> Tensor:
        """Exactly 1 if the interval reaches positive values, else exactly 0 (no padding needed)."""
        return (b > 0).to(torch.float64)


class Tanh(Activation):
    name = "tanh"
    df_critical_points = (0.0,)  # f'' = -2 tanh(t) sech^2(t)

    def f(self, t: Tensor) -> Tensor:
        return torch.tanh(t)

    def df(self, t: Tensor) -> Tensor:
        return 4.0 * torch.sigmoid(2.0 * t) * torch.sigmoid(-2.0 * t)  # = 1 - tanh^2, no cancellation


class Sigmoid(Activation):
    name = "sigmoid"
    df_critical_points = (0.0,)  # f'' = s(1-s)(1-2s)

    def f(self, t: Tensor) -> Tensor:
        return torch.sigmoid(t)

    def df(self, t: Tensor) -> Tensor:
        return torch.sigmoid(t) * torch.sigmoid(-t)  # = s (1 - s), no cancellation


class SiLU(Activation):
    """``f(t) = t * sigmoid(t)``."""

    name = "silu"
    # f'' = s(1-s)(2 - t*tanh(t/2)); zeros where t*tanh(t/2) = 2, i.e. t = ±2.399357...
    df_critical_points = (-2.3993572805154676, 2.3993572805154676)
    argmin_bracket = (-1.29, -1.27)  # minimizer -1.278464542761...
    min_value_lower_bound = -0.2785  # global minimum is -0.278464542761...

    def f(self, t: Tensor) -> Tensor:
        return t * torch.sigmoid(t)

    def df(self, t: Tensor) -> Tensor:
        return torch.sigmoid(t) * (1.0 + t * torch.sigmoid(-t))


class GELU(Activation):
    """Exact GELU, ``f(t) = t * Phi(t)`` with ``Phi`` the standard normal CDF."""

    name = "gelu"
    error_scales_with_input = True
    df_critical_points = (-_SQRT2, _SQRT2)  # f'' = phi(t) (2 - t^2)
    argmin_bracket = (-0.76, -0.74)  # minimizer -0.751791524693...
    min_value_lower_bound = -0.1700  # global minimum is -0.169971292...

    def f(self, t: Tensor) -> Tensor:
        return 0.5 * t * torch.special.erfc(-t / _SQRT2)

    def df(self, t: Tensor) -> Tensor:
        return 0.5 * torch.special.erfc(-t / _SQRT2) + t * torch.exp(-0.5 * t * t) * _INV_SQRT_2PI


class GELUTanh(Activation):
    """GELU with the tanh approximation (``nn.GELU(approximate='tanh')``)."""

    name = "gelu_tanh"
    error_scales_with_input = True
    # zeros of f'' found numerically by bisection (checked in tests/test_activations.py)
    df_critical_points = (-1.418504008790828, 1.418504008790828)
    argmin_bracket = (-0.77, -0.74)  # minimizer -0.752461422071...
    min_value_lower_bound = -0.1701  # global minimum is -0.170040750571...

    def f(self, t: Tensor) -> Tensor:
        # 0.5 t (1 + tanh z) = t sigmoid(2z): avoids the cancellation in 1 + tanh(z) for z << 0
        return t * torch.sigmoid(2.0 * _K_TANH * (t + _C_TANH * t**3))

    def df(self, t: Tensor) -> Tensor:
        z2 = 2.0 * _K_TANH * (t + _C_TANH * t**3)
        s, s_neg = torch.sigmoid(z2), torch.sigmoid(-z2)
        dz = _K_TANH * (1.0 + 3.0 * _C_TANH * t**2)
        # 0.5 (1 + tanh z) = s and 1 - tanh^2 z = 4 s (1 - s)
        return s + 2.0 * t * s * s_neg * dz


ACTIVATIONS: dict[str, Activation] = {
    a.name: a for a in (ReLU(), Tanh(), Sigmoid(), SiLU(), GELU(), GELUTanh())
}


def get_activation(kind: str, attrs: dict) -> Activation:
    """Look up the activation for a canonical node (GELU variant chosen by ``approximate``)."""
    if kind == "gelu" and attrs.get("approximate", "none") == "tanh":
        return ACTIVATIONS["gelu_tanh"]
    return ACTIVATIONS[kind]
