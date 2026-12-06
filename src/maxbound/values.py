"""The abstract value tracked for every tensor, and the per-side analysis context."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import torch
from torch import Tensor

from .floats import FloatFormat, format_of, round_up

#: Absolute error floor for math-library functions: implementations may flush float32
#: subnormal results to zero even when the hardware does gradual underflow.
LIB_UNDERFLOW_FLOOR = 2.0**-126


@dataclass
class AbstractValue:
    """What the analysis knows about one tensor of one side (model or compiled model).

    All three tensors are float64 and have the shape of the real tensor.

    Attributes:
        lo, hi: Bounds on the *exact* value: the value the model would compute in real
            arithmetic, with the model's own parameters, for some input in ``X``.
        dev: Bound on ``|implemented value - exact value|``: how far this side's
            floating-point result can be from the exact value (rounding error,
            plus parameter differences for the compiled side).
        dtype: The dtype the implementation stores this tensor in. ``None`` for Python
            scalars, which adopt the dtype of the tensor they are combined with.
    """

    lo: Tensor
    hi: Tensor
    dev: Tensor
    dtype: torch.dtype | None

    @property
    def mag(self) -> Tensor:
        """Bound on ``|exact value|``."""
        return torch.maximum(self.lo.abs(), self.hi.abs())

    @property
    def impl_mag(self) -> Tensor:
        """Bound on ``|implemented value|`` (= ``mag + dev``, rounded up)."""
        return round_up(self.mag + self.dev)

    def map(self, fn: Callable[[Tensor], Tensor]) -> AbstractValue:
        """Apply a pure data-movement function (reshape, permute, ...) to all three tensors."""
        return AbstractValue(fn(self.lo), fn(self.hi), fn(self.dev), self.dtype)


@dataclass
class SideContext:
    """Settings and accumulated findings for analyzing one side.

    Attributes:
        label: ``"model"`` or ``"compiled"``.
        math_lib_ulp: Assumed math-library accuracy in ULPs.
        flush_to_zero: Whether underflow may flush to zero.
        fmt_override: If set, every arithmetic operation is assumed to round to this
            format instead of the tensor's own dtype (e.g. ``tf32`` matmuls).
        accumulate_in_float32: For formats coarser than float32, whether sums
            (matmul, conv, sum, mean) accumulate in float32 and round once at the end.
        problems: Reasons the bound became infinite (overflow, rsqrt near 0, ...).
    """

    label: str
    math_lib_ulp: float
    flush_to_zero: bool
    fmt_override: FloatFormat | None = None
    accumulate_in_float32: bool = True
    problems: list[str] = field(default_factory=list)

    def arith_format(self, dtype: torch.dtype) -> FloatFormat:
        """Format in which arithmetic producing a ``dtype`` tensor is rounded."""
        return self.fmt_override if self.fmt_override is not None else format_of(dtype)

    def eta(self, fmt: FloatFormat) -> float:
        """Absolute underflow error of one basic operation in ``fmt``."""
        return fmt.underflow_error(self.flush_to_zero)

    def lib_floor(self, fmt: FloatFormat) -> float:
        """Absolute error floor of one math-library call in ``fmt``."""
        return self.eta(fmt) + LIB_UNDERFLOW_FLOOR

    def flag(self, where: str, message: str) -> None:
        self.problems.append(f"[{self.label}] {where}: {message}")
