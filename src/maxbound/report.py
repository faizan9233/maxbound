"""The structured result of an analysis."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import torch
from torch import Tensor

from .floats import ROUND_UP


def norm_of(t: Tensor, norm: str) -> float:
    """Norm of a non-negative float64 tensor, rounded up. ``inf``/``NaN`` entries give ``inf``."""
    if t.numel() == 0:
        return 0.0
    if not bool(torch.isfinite(t).all()):
        return math.inf
    if norm == "linf":
        return float(t.max())
    if norm == "l1":
        return float(t.sum()) * ROUND_UP
    if norm == "l2":
        return math.sqrt(float((t * t).sum())) * ROUND_UP
    raise ValueError(f"unknown norm {norm!r}")


@dataclass
class BoundReport:
    """Everything a reviewer needs to see what the analysis did.

    Attributes:
        bound: The sound upper bound on ``||model(x) - cl_model(x)||`` over ``X``.
        norm: Which norm (``linf``, ``l2`` or ``l1``) over the whole output tensor.
        elementwise: Per-output-element bound (float64 tensor of the output's shape).
        model_part: Norm of the model side's deviation from the exact function.
        compiled_part: Norm of the compiled side's deviation from the exact function.
        output_shape: Shape of the model output.
        nodes: One row per operation: kind, origin, ``max|exact value|``, and the largest
            deviation bound on each side at that point.
        assumptions: The conditions under which ``bound`` is sound.
        problems: Why the bound is infinite, if it is.
        compiled_model: How ``cl_model`` was interpreted.
        config: The effective configuration.
        timings: Wall-clock seconds for tracing and analysis.
    """

    bound: float
    norm: str
    elementwise: Tensor
    model_part: float
    compiled_part: float
    output_shape: tuple[int, ...]
    nodes: list[dict[str, Any]]
    assumptions: list[str]
    problems: list[str]
    compiled_model: str
    config: dict[str, Any]
    timings: dict[str, float] = field(default_factory=dict)

    @property
    def is_finite(self) -> bool:
        return math.isfinite(self.bound)

    def to_dict(self, include_elementwise: bool = False) -> dict[str, Any]:
        """JSON-serializable view (the per-element tensor is optional because it can be large)."""
        out = {
            "bound": self.bound,
            "norm": self.norm,
            "model_part": self.model_part,
            "compiled_part": self.compiled_part,
            "output_shape": list(self.output_shape),
            "nodes": self.nodes,
            "assumptions": self.assumptions,
            "problems": self.problems,
            "compiled_model": self.compiled_model,
            "config": self.config,
            "timings": self.timings,
        }
        if include_elementwise:
            out["elementwise"] = self.elementwise.tolist()
        return out

    def summary(self, max_rows: int = 40) -> str:
        """A human-readable multi-line summary, including the per-operation table."""
        lines = [
            f"MaxBound ({self.norm}) = {self.bound:.6e}",
            f"  model rounding part    : {self.model_part:.6e}",
            f"  compiled deviation part: {self.compiled_part:.6e}",
            f"  output shape           : {self.output_shape}",
            f"  compiled model         : {self.compiled_model}",
            "",
            f"  {'#':>3} {'op':<10} {'origin':<38} {'max|exact|':>11} {'dev model':>11} {'dev compiled':>12}",
        ]
        for i, row in enumerate(self.nodes[:max_rows]):
            dm = "-" if row["dev_model"] is None else f"{row['dev_model']:.3e}"
            lines.append(
                f"  {i:>3} {row['op']:<10} {row['origin'][:38]:<38} {row['max_abs_exact']:>11.3e} {dm:>11} {row['dev_compiled']:>12.3e}"
            )
        if len(self.nodes) > max_rows:
            lines.append(f"  ... {len(self.nodes) - max_rows} more rows")
        if self.problems:
            lines += ["", "  Problems:"] + [f"    - {p}" for p in self.problems]
        return "\n".join(lines)
