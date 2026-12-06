"""Empirical sanity check: sample X, run both models, compare with the bound.

This is a test of the implementation, not part of the proof: sampling can show a bound
is wrong (an observed difference above it) but can never show it is right.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch

from .api import MaxBound
from .domain import InputBox
from .report import norm_of


@dataclass
class SanityResult:
    """Outcome of :func:`sanity_check`.

    Attributes:
        bound: The bound that was checked.
        max_observed: Largest observed ``||model(x) - cl_model(x)||`` over the samples.
        num_samples: Number of inputs evaluated.
        norm: The norm used.
        worst_sample: Index of the sample with the largest observed difference.
        nonzero_samples: Number of samples where the two outputs differed at all.
    """

    bound: float
    max_observed: float
    num_samples: int
    norm: str
    worst_sample: int
    nonzero_samples: int

    @property
    def passed(self) -> bool:
        return self.max_observed <= self.bound

    @property
    def tightness(self) -> float:
        """``max_observed / bound``: 1 means the bound is attained, small means pessimistic."""
        return self.max_observed / self.bound if self.bound > 0 else float("nan")

    def __str__(self) -> str:
        verdict = "PASS" if self.passed else "VIOLATION"
        return (
            f"[{verdict}] max observed {self.norm} difference {self.max_observed:.3e} <= bound {self.bound:.3e} "
            f"over {self.num_samples} samples ({self.nonzero_samples} with a nonzero difference; "
            f"observed/bound = {self.tightness:.2e})"
        )


def sanity_check(
    model: torch.nn.Module,
    cl_model: Any,
    X: Any,
    bound: float | None = None,
    num_samples: int = 200,
    seed: int = 0,
    norm: str = "linf",
) -> SanityResult:
    """Evaluate both models on ``num_samples`` points of ``X`` and compare with ``bound``.

    Points: the center, both extreme corners, random corners and uniform samples
    (see :meth:`InputBox.sample`). Differences are computed in float64, which is exact
    for two float32 (or float16) outputs this close together. If ``bound`` is
    ``None``, it is computed with :func:`MaxBound` using ``norm``.
    """
    box = InputBox.from_any(X)
    if bound is None:
        bound = MaxBound(model, cl_model, box, {"norm": norm})
    try:
        device = next(model.parameters()).device
    except StopIteration:
        device = torch.device("cpu")
    generator = torch.Generator().manual_seed(seed)
    worst, worst_i, nonzero, count = 0.0, -1, 0, 0
    with torch.no_grad():
        for i, x in enumerate(box.sample(num_samples, generator)):
            x = x.to(device)
            diff = (model(x).double() - cl_model(x).double()).abs().cpu()
            value = norm_of(diff, norm)
            nonzero += int(value > 0)
            if value > worst or worst_i < 0:
                worst, worst_i = value, i
            count += 1
    return SanityResult(bound, worst, count, norm, worst_i, nonzero)
