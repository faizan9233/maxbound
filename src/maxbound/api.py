"""Public entry points."""

from __future__ import annotations

from typing import Any

import torch

from .analyzer import BoundAnalyzer
from .config import BoundConfig
from .report import BoundReport


def MaxBound(  # noqa: N802 - name fixed by the task specification
    model: torch.nn.Module,
    cl_model: Any,
    X: Any,
    config: BoundConfig | dict | str | None = None,
) -> float:
    """Sound upper bound on ``||model(x) - cl_model(x)||`` for every ``x`` in ``X``.

    Args:
        model: The original model, in eval mode. Must be traceable by ``torch.fx`` and
            use only supported operations (see README, "Scope").
        cl_model: Its compiled version, e.g. ``torch.compile(model)``, or any ``nn.Module``
            with the same graph (different parameter values or dtypes are allowed).
        X: The input domain: an :class:`~maxbound.InputBox`, a ``(lower, upper)`` pair,
            or a dict with ``lower``/``upper`` or ``center``/``radius``.
        config: Optional configuration dict or JSON path (see README for every field).

    Returns:
        The bound, as a float, in the norm ``config['norm']`` (default L-infinity) over
        the whole output tensor. ``inf`` if no finite bound can be proven (e.g. possible
        overflow); :func:`analyze` explains why.
    """
    return BoundAnalyzer(config).analyze(model, cl_model, X).bound


def analyze(
    model: torch.nn.Module,
    cl_model: Any,
    X: Any,
    config: BoundConfig | dict | str | None = None,
) -> BoundReport:
    """Like :func:`MaxBound` but returns the full :class:`~maxbound.BoundReport`."""
    return BoundAnalyzer(config).analyze(model, cl_model, X)
