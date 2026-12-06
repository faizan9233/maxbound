"""Floating-point formats, Higham's gamma constant, and outward-rounding helpers.

Two different kinds of floating-point arithmetic appear in this package:

1. The arithmetic of the *networks being analyzed* (usually float32). We never run it
   ourselves; we bound its rounding error with the constants below.
2. The arithmetic of the *analysis itself*, which runs in float64. Its rounding must not
   make our bounds unsound, so every interval endpoint is pushed outward and every
   non-negative error bound is rounded up (see ``outward`` and ``round_up``).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass(frozen=True)
class FloatFormat:
    """An IEEE-754 binary format, described by the numbers the error analysis needs.

    Attributes:
        name: Format name, e.g. ``"float32"``.
        unit_roundoff: ``u = 2**-p`` for a ``p``-bit significand. With round-to-nearest,
            one correctly rounded operation returns ``(x op y) * (1 + d)`` with ``|d| <= u``.
        max_finite: Largest finite value. Larger results overflow to ``inf``.
        min_normal: Smallest positive normal number.
        min_subnormal: Smallest positive subnormal number.
    """

    name: str
    unit_roundoff: float
    max_finite: float
    min_normal: float
    min_subnormal: float

    @property
    def u(self) -> float:
        """Short alias for :attr:`unit_roundoff`."""
        return self.unit_roundoff

    def underflow_error(self, flush_to_zero: bool) -> float:
        """Largest absolute error one operation can add through underflow.

        With IEEE gradual underflow, a result in the subnormal range is rounded to a
        multiple of ``min_subnormal``, so the absolute error is at most half of it.
        With flush-to-zero (FTZ/DAZ), a tiny result may be replaced by 0, so the error
        can reach ``min_normal``.
        """
        return self.min_normal if flush_to_zero else self.min_subnormal / 2


FORMATS: dict[str, FloatFormat] = {
    "float64": FloatFormat("float64", 2.0**-53, float.fromhex("0x1.fffffffffffffp+1023"), 2.0**-1022, 2.0**-1074),
    "float32": FloatFormat("float32", 2.0**-24, float.fromhex("0x1.fffffep+127"), 2.0**-126, 2.0**-149),
    # TensorFloat-32: float32 range with a 10-bit stored significand (used by GPU matmuls).
    "tf32": FloatFormat("tf32", 2.0**-11, float.fromhex("0x1.ffcp+127"), 2.0**-126, 2.0**-136),
    "bfloat16": FloatFormat("bfloat16", 2.0**-8, float.fromhex("0x1.fep+127"), 2.0**-126, 2.0**-133),
    "float16": FloatFormat("float16", 2.0**-11, 65504.0, 2.0**-14, 2.0**-24),
}

_DTYPE_TO_FORMAT = {
    torch.float64: "float64",
    torch.float32: "float32",
    torch.bfloat16: "bfloat16",
    torch.float16: "float16",
}

F64 = FORMATS["float64"]
U64 = F64.unit_roundoff


def format_of(dtype: torch.dtype) -> FloatFormat:
    """Return the :class:`FloatFormat` that stores tensors of ``dtype``."""
    try:
        return FORMATS[_DTYPE_TO_FORMAT[dtype]]
    except KeyError:
        raise TypeError(f"unsupported tensor dtype {dtype}; expected one of {list(_DTYPE_TO_FORMAT)}") from None


def represents_exactly(src: FloatFormat, dst: FloatFormat) -> bool:
    """True if every finite value of ``src`` is also a finite value of ``dst``.

    Then converting ``src -> dst`` is exact (e.g. float16 -> float32).
    """
    return (
        dst.unit_roundoff <= src.unit_roundoff
        and dst.max_finite >= src.max_finite
        and dst.min_subnormal <= src.min_subnormal
    )


def gamma(n: int, u: float) -> float:
    """Higham's constant ``gamma_n = n*u / (1 - n*u)``.

    If each of ``n`` factors satisfies ``|d_i| <= u`` then
    ``|prod (1 + d_i) - 1| <= gamma_n`` (Higham, *Accuracy and Stability of Numerical
    Algorithms*, 2nd ed., Lemma 3.1). Returns ``inf`` when ``n*u >= 1`` (no useful bound).
    """
    if n <= 0:
        return 0.0
    nu = n * u
    if nu >= 1.0:
        return math.inf
    return nu / (1.0 - nu)


# --------------------------------------------------------------------------------------
# Making the float64 analysis itself sound
# --------------------------------------------------------------------------------------

#: Every error bound is a sum/product of non-negative float64 numbers. With fewer than
#: 2**20 rounded operations per element, the computed float64 value is at least
#: ``exact * (1 - 2**-32)``, so multiplying by ``1 + 2**-30`` gives an upper bound again.
ROUND_UP = 1.0 + 2.0**-30

#: Relative padding applied to interval endpoints. It exceeds the float64 rounding of
#: the final subtraction/addition by a wide margin (``2**-50 = 8 * u64``).
_REL_PAD = 2.0**-50

#: Absolute padding that covers float64 underflow in the analysis itself.
TINY = 2.0**-1000


def round_up(t: Tensor) -> Tensor:
    """Turn a float64 computation of a non-negative error bound back into an upper bound."""
    return t * ROUND_UP


def outward(lo: Tensor, hi: Tensor, err: Tensor | float = 0.0) -> tuple[Tensor, Tensor]:
    """Widen ``[lo, hi]`` by ``err`` plus a margin for float64 rounding of the endpoints.

    ``err`` must already be a sound (rounded-up) bound on how far the float64 computation
    of ``lo``/``hi`` can be from the exact endpoints.
    """
    pad = err * (1.0 + _REL_PAD)
    return lo - (pad + lo.abs() * _REL_PAD + TINY), hi + (pad + hi.abs() * _REL_PAD + TINY)


def round_down_value(t: Tensor) -> Tensor:
    """A float64 value guaranteed to be <= the exact result whose computed value is ``t``."""
    return t - (t.abs() * _REL_PAD + TINY)


def round_up_value(t: Tensor) -> Tensor:
    """A float64 value guaranteed to be >= the exact result whose computed value is ``t``."""
    return t + (t.abs() * _REL_PAD + TINY)
