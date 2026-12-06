"""The input domain ``X``: an axis-aligned box of model inputs."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from typing import Any

import torch
from torch import Tensor


class InputBox:
    """The set ``X = {x : lower <= x <= upper}`` (elementwise) of input tensors.

    ``lower`` and ``upper`` have exactly the shape of the tensor passed to the model,
    batch dimension included, and the dtype the model is fed (usually float32). The
    box is the exact set of values those two stored tensors describe; no further
    rounding happens. An L-infinity ball is the special case
    :meth:`from_center_radius`.
    """

    def __init__(self, lower: Tensor, upper: Tensor) -> None:
        lower = torch.as_tensor(lower).detach().cpu()
        upper = torch.as_tensor(upper).detach().cpu()
        if lower.shape != upper.shape:
            raise ValueError(f"lower and upper must have the same shape (got {tuple(lower.shape)} and {tuple(upper.shape)})")
        if not lower.is_floating_point() or lower.dtype != upper.dtype:
            raise TypeError(f"lower and upper must share one floating dtype (got {lower.dtype} and {upper.dtype})")
        if lower.numel() == 0:
            raise ValueError("the input box is empty")
        if not (torch.isfinite(lower).all() and torch.isfinite(upper).all()):
            raise ValueError("lower and upper must be finite")
        if (lower > upper).any():
            raise ValueError("lower must be <= upper elementwise")
        self.lower = lower
        self.upper = upper

    # ---------------------------------------------------------------- constructors
    @classmethod
    def from_center_radius(cls, center: Tensor, radius: float | Tensor) -> InputBox:
        """The L-infinity ball ``{x : |x - center| <= radius}``, elementwise."""
        center = torch.as_tensor(center).detach().cpu()
        radius_t = torch.as_tensor(radius, dtype=center.dtype)
        if (radius_t < 0).any():
            raise ValueError("radius must be non-negative")
        return cls(center - radius_t, center + radius_t)

    @classmethod
    def from_any(cls, X: Any) -> InputBox:
        """Normalize the accepted spellings of ``X``.

        Accepted: an ``InputBox``; a ``(lower, upper)`` pair; a dict with keys
        ``lower``/``upper``; or a dict with keys ``center``/``radius``.
        """
        if isinstance(X, InputBox):
            return X
        if isinstance(X, Mapping):
            if {"lower", "upper"} <= set(X):
                return cls(X["lower"], X["upper"])
            if {"center", "radius"} <= set(X):
                return cls.from_center_radius(X["center"], X["radius"])
            raise ValueError("a dict X needs keys {'lower', 'upper'} or {'center', 'radius'}")
        if isinstance(X, (tuple, list)) and len(X) == 2:
            return cls(X[0], X[1])
        raise TypeError(
            "X must be an InputBox, a (lower, upper) pair, or a dict with lower/upper or center/radius "
            f"(got {type(X).__name__})"
        )

    # ---------------------------------------------------------------- properties
    @property
    def shape(self) -> torch.Size:
        return self.lower.shape

    @property
    def dtype(self) -> torch.dtype:
        return self.lower.dtype

    @property
    def max_radius(self) -> float:
        return float(((self.upper.double() - self.lower.double()) / 2).max())

    def contains(self, x: Tensor) -> bool:
        x = x.detach().cpu()
        return bool(x.shape == self.shape and (x >= self.lower).all() and (x <= self.upper).all())

    # ---------------------------------------------------------------- sampling
    def sample(self, n: int, generator: torch.Generator | None = None) -> Iterator[Tensor]:
        """Yield ``n`` points of the box (for empirical checks, not for the bound).

        Order: the center, the two extreme corners, random corners (a quarter of the
        budget) and uniform random points. Every point is cast to :attr:`dtype` and
        clamped, so it is guaranteed to lie inside the box.
        """
        lo64, hi64 = self.lower.double(), self.upper.double()

        def finish(x64: Tensor) -> Tensor:
            x = x64.to(self.dtype)
            return torch.maximum(torch.minimum(x, self.upper), self.lower)

        fixed = [finish((lo64 + hi64) / 2), self.lower.clone(), self.upper.clone()]
        for i, x in enumerate(fixed):
            if i >= n:
                return
            yield x
        remaining = n - len(fixed)
        corners = remaining // 4
        for _ in range(corners):
            pick = torch.rand(self.shape, generator=generator, dtype=torch.float64) < 0.5
            yield torch.where(pick, self.upper, self.lower).clone()
        for _ in range(remaining - corners):
            r = torch.rand(self.shape, generator=generator, dtype=torch.float64)
            yield finish(lo64 + (hi64 - lo64) * r)

    def __repr__(self) -> str:
        return f"InputBox(shape={tuple(self.shape)}, dtype={self.dtype}, max_radius={self.max_radius:.3g})"
