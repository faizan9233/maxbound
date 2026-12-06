"""The abstract interpreter: runs the transfer functions over a traced graph.

``BoundAnalyzer.analyze`` does four things:

1. trace the model and the compiled model into canonical graphs and align them;
2. propagate abstract values through the model's graph (deviation = the model's own
   floating-point error against the exact function);
3. propagate through the compiled graph, using the model's parameters for the exact
   intervals and the compiled side's parameters/precision for the deviation;
4. add the two deviations elementwise (triangle inequality) and take the norm.
"""

from __future__ import annotations

import logging
import time
from typing import Any, Callable

import torch
from torch import Tensor

from .config import BoundConfig
from .domain import InputBox
from .graph import OpGraph, OpNode, Ref, align, resolve_compiled_module, trace_module
from .floats import round_up
from .report import BoundReport, norm_of
from .transfer import TRANSFER, input_value, t_param, t_query
from .values import AbstractValue, SideContext

logger = logging.getLogger("maxbound")


def propagate(graph: OpGraph, box: InputBox, ctx: SideContext, ref_of: dict[str, OpNode] | None = None) -> dict[str, Any]:
    """Run every node's transfer function in topological order.

    Args:
        graph: The graph of the side being analyzed.
        box: The input domain.
        ctx: Settings of this side (precision, math-library assumption, ...).
        ref_of: Maps this graph's node names to the model's corresponding nodes, whose
            parameters define the exact value. ``None`` when ``graph`` *is* the model.

    Returns:
        The abstract value (or concrete query result) of every node, by name.
    """
    env: dict[str, Any] = {}

    def resolve(v: Any) -> Any:
        if isinstance(v, Ref):
            return env[v.name]
        if isinstance(v, tuple):
            return tuple(resolve(x) for x in v)
        return v

    for node in graph.nodes:
        ref = ref_of.get(node.name, node) if ref_of is not None else node
        if node.kind == "input":
            value: Any = input_value(box.lower, box.upper)
        elif node.kind == "param":
            value = t_param(node, ref)
        elif node.kind == "query":
            value = t_query(node, resolve(node.inputs))
        else:
            value = TRANSFER[node.kind](node, ref, resolve(node.inputs), ctx)
            # 0 * inf can produce NaN; an unknown deviation is an unbounded one.
            value.dev = torch.nan_to_num(value.dev, nan=float("inf"), posinf=float("inf"))
        env[node.name] = value
    return env


class BoundAnalyzer:
    """Computes a sound bound on ``||model(x) - cl_model(x)||`` over an input box."""

    def __init__(self, config: BoundConfig | dict | str | None = None) -> None:
        self.config = BoundConfig.from_any(config)

    def analyze(self, model: torch.nn.Module, cl_model: Any, X: Any) -> BoundReport:
        cfg = self.config
        logger.setLevel(cfg.log_level)
        t0 = time.perf_counter()
        box = InputBox.from_any(X)

        # 1) graphs ------------------------------------------------------------------
        model_graph = trace_module(model, "model")
        cl_module, how = resolve_compiled_module(cl_model)
        if cl_module is None:
            if cfg.opaque_compiled_model == "error":
                raise TypeError(
                    f"cl_model is an {how}, so its graph cannot be inspected. Pass an nn.Module (or the result of "
                    "torch.compile), or set config['opaque_compiled_model'] = 'assume_same_graph' to assume it runs "
                    "the model's graph and parameters at config['precision']['compiled']."
                )
            how += "; assumed to run the model's graph and parameters (opaque_compiled_model='assume_same_graph')"
            cl_graph, ref_of = model_graph, None
        elif cl_module is model:
            cl_graph, ref_of = model_graph, None
        else:
            cl_graph = trace_module(cl_module, "compiled model")
            ref_of = align(model_graph, cl_graph)
        logger.info("model graph: %s", model_graph.summary())
        logger.info("compiled model: %s", how)
        t_trace = time.perf_counter()

        # 2) + 3) propagate both sides -------------------------------------------------
        sides = {}
        for label, graph, mapping, precision in (
            ("model", model_graph, None, cfg.model_precision),
            ("compiled", cl_graph, ref_of, cfg.compiled_precision),
        ):
            ctx = SideContext(
                label=label,
                math_lib_ulp=cfg.math_lib_ulp,
                flush_to_zero=cfg.flush_to_zero,
                fmt_override=BoundConfig.precision_override(precision),
                accumulate_in_float32=cfg.low_precision_accumulation == "float32",
            )
            env = propagate(graph, box, ctx, mapping)
            sides[label] = (graph, env, ctx, mapping)
        t_prop = time.perf_counter()

        out_m: AbstractValue = sides["model"][1][model_graph.output.name]
        out_c: AbstractValue = sides["compiled"][1][cl_graph.output.name]
        self._check_output_shape(model, box, out_m)

        # 4) combine --------------------------------------------------------------------
        elementwise = round_up(out_m.dev + out_c.dev)
        elementwise = torch.nan_to_num(elementwise, nan=float("inf"), posinf=float("inf"))
        bound = norm_of(elementwise, cfg.norm)
        problems = sides["model"][2].problems + sides["compiled"][2].problems

        report = BoundReport(
            bound=bound,
            norm=cfg.norm,
            elementwise=elementwise,
            model_part=norm_of(out_m.dev, cfg.norm),
            compiled_part=norm_of(out_c.dev, cfg.norm),
            output_shape=tuple(out_m.lo.shape),
            nodes=self._node_rows(sides),
            assumptions=self._assumptions(box, model_graph, cl_graph, how),
            problems=problems,
            compiled_model=how,
            config=cfg.to_dict(),
            timings={"trace_s": t_trace - t0, "analysis_s": t_prop - t_trace},
        )
        logger.info("MaxBound (%s) = %.6e  [model %.3e + compiled %.3e]", cfg.norm, bound, report.model_part, report.compiled_part)
        for p in problems:
            logger.warning(p)
        return report

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _check_output_shape(model: torch.nn.Module, box: InputBox, out: AbstractValue) -> None:
        """Run the real model once and check the analysis produced the same output shape."""
        try:
            device = next(model.parameters()).device
        except StopIteration:
            device = torch.device("cpu")
        with torch.no_grad():
            y = model(box.lower.to(device))
        if tuple(y.shape) != tuple(out.lo.shape):  # pragma: no cover - internal consistency check
            raise RuntimeError(f"internal error: analysis output shape {tuple(out.lo.shape)} != model output {tuple(y.shape)}")

    @staticmethod
    def _node_rows(sides: dict) -> list[dict[str, Any]]:
        m_graph, m_env, _, _ = sides["model"]
        c_graph, c_env, _, mapping = sides["compiled"]
        rows = []
        for node in c_graph.nodes:
            value = c_env[node.name]
            if not isinstance(value, AbstractValue) or node.kind in ("input", "param", "query"):
                continue
            model_node = (mapping or {}).get(node.name, node if mapping is None else None)
            dev_model = None
            if model_node is not None and isinstance(m_env.get(model_node.name), AbstractValue):
                dev_model = float(m_env[model_node.name].dev.max())
            rows.append({
                "node": node.name,
                "op": node.kind,
                "origin": node.origin,
                "max_abs_exact": float(value.mag.max()),
                "dev_model": dev_model,
                "dev_compiled": float(value.dev.max()),
            })
        return rows

    def _assumptions(self, box: InputBox, model_graph: OpGraph, cl_graph: OpGraph, how: str) -> list[str]:
        cfg = self.config
        n_ops = len(model_graph.core_nodes())
        prec = lambda p: "the dtype of each tensor" if p == "auto" else p  # noqa: E731
        return [
            f"Input domain: x has dtype {box.dtype} and shape {tuple(box.shape)}, with lower <= x <= upper elementwise.",
            f"Same computation: cl_model ({how}) evaluates the same graph of {n_ops} operations as the model "
            "(checked by tracing and alignment, ignoring casts), possibly with different parameter values and precision.",
            "Allowed compiler freedom: inside one reduction (matmul, conv, sum, mean) any summation order, blocking, "
            "split-K or FMA; operator fusion that skips intermediate roundings. Not allowed: algebraic rewrites "
            "across operations (fast-math reassociation, folding normalization into weights).",
            f"Arithmetic: +, -, *, /, sqrt are IEEE-754 round-to-nearest in the working format "
            f"(model: {prec(cfg.model_precision)}; compiled: {prec(cfg.compiled_precision)}); "
            f"16-bit sums accumulate in {cfg.low_precision_accumulation}; underflow is {cfg.underflow.replace('_', '-')}.",
            f"Math library: tanh, sigmoid, SiLU, rsqrt are accurate to {cfg.math_lib_ulp:g} ULPs (relative error "
            f"<= {2 * cfg.math_lib_ulp + 2:g}u); GELU (erf or tanh form) to {2 * cfg.math_lib_ulp + 4:g}u|x|.",
            "The analysis's own float64 arithmetic is rounded outward (intervals widened, error bounds rounded up).",
        ]
