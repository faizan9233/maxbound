"""Turn an ``nn.Module`` into a small, checked operator graph, and align two such graphs.

The analysis does not work on arbitrary Python. It traces the module with
``torch.fx.symbolic_trace`` and maps every traced node onto one of a few canonical
operation kinds (see :data:`SUPPORTED_KINDS`). Anything else raises
:class:`UnsupportedOperationError` naming the offending node, so the user knows exactly
which part of the model is out of scope.

To compare a model with its compiled version, both graphs are traced and *aligned*:
after skipping casts, identities and shape/dtype queries, the two sequences of
operations must match one-to-one (same kinds, shapes and wiring). Parameter values and
precision may differ; that difference is what the bound accounts for.
"""

from __future__ import annotations

import builtins
import itertools
import operator
from dataclasses import dataclass, field
from typing import Any, Callable

import torch
import torch.fx
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


class UnsupportedOperationError(NotImplementedError):
    """The model contains an operation the analysis has no sound transfer function for."""


class GraphMismatchError(ValueError):
    """The compiled model's graph does not correspond to the model's graph."""


@dataclass(frozen=True)
class Ref:
    """A reference to the output of another node, by name."""

    name: str


@dataclass
class OpNode:
    """One canonical operation.

    Attributes:
        name: Unique node name (the fx node name).
        kind: Canonical kind, one of :data:`SUPPORTED_KINDS`.
        inputs: Operands: :class:`Ref` to other nodes, or Python constants.
        attrs: Kind-specific settings (e.g. conv stride, GELU approximation, reduce dims).
        params: Tensors owned by the operation (e.g. ``weight``/``bias`` of a linear layer).
        origin: Human-readable description used in messages and reports.
    """

    name: str
    kind: str
    inputs: tuple = ()
    attrs: dict = field(default_factory=dict)
    params: dict = field(default_factory=dict)
    origin: str = ""


@dataclass
class OpGraph:
    """A traced model: nodes in topological order and the node holding the output."""

    label: str
    nodes: list[OpNode]
    output: Ref

    def __post_init__(self) -> None:
        self._by_name = {n.name: n for n in self.nodes}

    def node(self, name: str) -> OpNode:
        return self._by_name[name]

    def core_nodes(self) -> list[OpNode]:
        """Nodes that do arithmetic or hold data (everything except transparent kinds)."""
        return [n for n in self.nodes if n.kind not in TRANSPARENT_KINDS]

    def summary(self) -> str:
        counts: dict[str, int] = {}
        for n in self.core_nodes():
            counts[n.kind] = counts.get(n.kind, 0) + 1
        return ", ".join(f"{k} x{v}" for k, v in counts.items())


ACTIVATION_KINDS = ("relu", "gelu", "tanh", "sigmoid", "silu")
BINARY_KINDS = ("add", "sub", "mul", "div")
SUPPORTED_KINDS = (
    "input", "param", "linear", "conv2d", *ACTIVATION_KINDS, *BINARY_KINDS,
    "square", "mean", "sum", "rsqrt", "structural", "cast", "identity", "query",
)
#: Kinds that do no arithmetic and are skipped when aligning two graphs.
TRANSPARENT_KINDS = frozenset({"cast", "identity", "query"})

_ACT_MODULES: tuple[tuple[type, str], ...] = (
    (nn.ReLU, "relu"), (nn.GELU, "gelu"), (nn.Tanh, "tanh"), (nn.Sigmoid, "sigmoid"), (nn.SiLU, "silu"),
)
_ACT_FUNCS: dict[Callable, str] = {
    F.relu: "relu", torch.relu: "relu", F.gelu: "gelu", torch.tanh: "tanh", getattr(F, "tanh", torch.tanh): "tanh",
    torch.sigmoid: "sigmoid", getattr(F, "sigmoid", torch.sigmoid): "sigmoid", F.silu: "silu",
}
_ACT_METHODS = {"relu": "relu", "tanh": "tanh", "sigmoid": "sigmoid"}
_BINARY_FUNCS: dict[Callable, str] = {
    operator.add: "add", torch.add: "add", operator.sub: "sub", torch.sub: "sub",
    operator.mul: "mul", torch.mul: "mul", operator.truediv: "div", torch.div: "div",
}
_BINARY_METHODS = {"add": "add", "sub": "sub", "mul": "mul", "div": "div"}
_STRUCT_FUNCS: dict[Callable, str] = {
    torch.flatten: "flatten", torch.reshape: "reshape", torch.permute: "permute",
    torch.transpose: "transpose", torch.unsqueeze: "unsqueeze", torch.squeeze: "squeeze",
}
_STRUCT_METHODS = {"view", "reshape", "flatten", "permute", "transpose", "unsqueeze", "squeeze", "contiguous"}
_CAST_METHODS: dict[str, torch.dtype | None] = {
    "to": None, "type_as": None, "float": torch.float32, "double": torch.float64,
    "half": torch.float16, "bfloat16": torch.bfloat16,
}
_QUERY_METHODS = {"size", "dim"}


# ======================================================================================
# Tracing
# ======================================================================================

def resolve_compiled_module(cl_model: Any) -> tuple[nn.Module | None, str]:
    """Find the analyzable module behind ``cl_model``.

    ``torch.compile(m)`` returns an ``OptimizedModule`` whose ``_orig_mod`` is the
    eager module whose graph the compiled code implements. Other ``nn.Module``
    objects are analyzed as they are. Anything else is an opaque callable.
    """
    orig = getattr(cl_model, "_orig_mod", None)
    if isinstance(orig, nn.Module):
        return orig, "torch.compile wrapper (analyzing OptimizedModule._orig_mod)"
    if isinstance(cl_model, nn.Module):
        return cl_model, f"nn.Module ({type(cl_model).__name__})"
    return None, f"opaque callable ({type(cl_model).__name__})"


def trace_module(module: nn.Module, label: str) -> OpGraph:
    """Trace ``module`` with torch.fx and canonicalize the result."""
    try:
        gm = torch.fx.symbolic_trace(module)
    except Exception as exc:  # fx raises many exception types for untraceable code
        raise UnsupportedOperationError(
            f"{label}: torch.fx could not trace {type(module).__name__} ({type(exc).__name__}: {exc}). "
            "MaxBound analyzes modules whose forward is a static dataflow graph; wrap the slice "
            "you want to bound in a small nn.Module."
        ) from exc
    return _Canonicalizer(gm, label).run()


class _Canonicalizer:
    """Maps the nodes of one fx GraphModule onto canonical :class:`OpNode` objects."""

    def __init__(self, gm: torch.fx.GraphModule, label: str) -> None:
        self.gm = gm
        self.label = label
        self.nodes: list[OpNode] = []
        self.kinds: dict[str, str] = {}

    # ---------------------------------------------------------------- driver
    def run(self) -> OpGraph:
        output: Ref | None = None
        n_inputs = 0
        for node in self.gm.graph.nodes:
            if node.op == "placeholder":
                n_inputs += 1
                if n_inputs > 1:
                    raise UnsupportedOperationError(f"{self.label}: forward() must take exactly one tensor input")
                self._add(OpNode(node.name, "input", origin=f"input '{node.target}'"))
            elif node.op == "output":
                out = node.args[0]
                if not isinstance(out, torch.fx.Node):
                    raise UnsupportedOperationError(f"{self.label}: forward() must return a single tensor")
                output = Ref(out.name)
            elif node.op == "get_attr":
                value = self._fetch_attr(node.target)
                if not isinstance(value, Tensor):
                    raise UnsupportedOperationError(f"{self.label}: attribute {node.target} is not a tensor")
                self._add(OpNode(node.name, "param", params={"value": value}, origin=f"parameter {node.target}"))
            elif node.op == "call_module":
                self._add(self._module_node(node))
            elif node.op == "call_function":
                self._add(self._function_node(node))
            elif node.op == "call_method":
                self._add(self._method_node(node))
            else:  # pragma: no cover - fx has no other node ops
                raise UnsupportedOperationError(f"{self.label}: unknown fx node op {node.op}")
        if output is None or n_inputs == 0:
            raise UnsupportedOperationError(f"{self.label}: graph needs one input and one output")
        return OpGraph(self.label, self._drop_unused_params(output), output)

    def _drop_unused_params(self, output: Ref) -> list[OpNode]:
        """Remove parameter nodes nobody reads as an operand.

        ``F.linear(x, self.weight)`` stores the weight inside the linear node, so the
        traced ``get_attr`` node becomes dead. Dropping it makes a bare ``nn.Linear`` and an
        ``nn.Linear`` inside a container produce the same graph.
        """
        used = {output.name}

        def collect(v: Any) -> None:
            if isinstance(v, Ref):
                used.add(v.name)
            elif isinstance(v, tuple):
                for x in v:
                    collect(x)

        for n in self.nodes:
            collect(n.inputs)
        return [n for n in self.nodes if n.kind != "param" or n.name in used]

    def _add(self, op: OpNode) -> None:
        if op.kind not in SUPPORTED_KINDS:  # pragma: no cover - internal consistency
            raise AssertionError(op.kind)
        self.nodes.append(op)
        self.kinds[op.name] = op.kind

    # ---------------------------------------------------------------- helpers
    def _fetch_attr(self, target: str) -> Any:
        obj: Any = self.gm
        for part in target.split("."):
            obj = getattr(obj, part)
        return obj

    def _arg(self, a: Any) -> Any:
        if isinstance(a, torch.fx.Node):
            return Ref(a.name)
        if isinstance(a, (tuple, list)):
            return tuple(self._arg(x) for x in a)
        return a

    def _unsupported(self, node: torch.fx.Node, what: str) -> UnsupportedOperationError:
        return UnsupportedOperationError(
            f"{self.label}: unsupported operation {what} at node '{node.name}'. Supported: nn.Linear/F.linear, "
            "nn.Conv2d/F.conv2d, ReLU, GELU, Tanh, Sigmoid, SiLU, +, -, *, / (by a constant), pow(2), mean, sum, "
            "rsqrt, casts, and reshape-like ops. Normalization layers other than RMSNorm-style code, softmax and "
            "attention are out of scope (see README, 'Scope')."
        )

    def _param_tensor(self, node: torch.fx.Node, arg: Any, what: str) -> Tensor | None:
        """Resolve a weight/bias operand of F.linear/F.conv2d, which must be a stored tensor."""
        if arg is None:
            return None
        if isinstance(arg, torch.fx.Node) and arg.op == "get_attr":
            value = self._fetch_attr(arg.target)
            if isinstance(value, Tensor):
                return value
        raise self._unsupported(node, f"{what} computed at run time (weights must be stored parameters)")

    def _check_inplace(self, node: torch.fx.Node, inplace: bool) -> None:
        if inplace and len(node.args[0].users) > 1:
            raise self._unsupported(node, "in-place activation whose input is reused elsewhere")

    # ---------------------------------------------------------------- call_module
    def _module_node(self, node: torch.fx.Node) -> OpNode:
        mod = self.gm.get_submodule(node.target)
        x = self._arg(node.args[0]) if node.args else None
        origin = f"{node.target} ({type(mod).__name__})"
        if isinstance(mod, nn.Linear):
            return OpNode(node.name, "linear", (x,), params={"weight": mod.weight, "bias": mod.bias}, origin=origin)
        if isinstance(mod, nn.Conv2d):
            if mod.padding_mode != "zeros":
                raise self._unsupported(node, f"Conv2d with padding_mode={mod.padding_mode!r}")
            attrs = {"stride": mod.stride, "padding": mod.padding, "dilation": mod.dilation, "groups": mod.groups}
            return OpNode(node.name, "conv2d", (x,), attrs, {"weight": mod.weight, "bias": mod.bias}, origin)
        for cls, kind in _ACT_MODULES:
            if isinstance(mod, cls):
                self._check_inplace(node, getattr(mod, "inplace", False))
                attrs = {"approximate": mod.approximate} if kind == "gelu" else {}
                return OpNode(node.name, kind, (x,), attrs, origin=origin)
        if isinstance(mod, nn.Flatten):
            return OpNode(node.name, "structural", (x, mod.start_dim, mod.end_dim), {"fn": "flatten", "kwargs": {}}, origin=origin)
        if isinstance(mod, nn.Dropout) and mod.training and mod.p > 0:
            raise ValueError(f"{self.label}: {origin} is in training mode, so its output is random; call .eval() first")
        if isinstance(mod, (nn.Identity, nn.Dropout)):
            return OpNode(node.name, "identity", (x,), origin=origin)
        raise self._unsupported(node, f"module {type(mod).__name__} ({node.target})")

    # ---------------------------------------------------------------- call_function
    def _function_node(self, node: torch.fx.Node) -> OpNode:
        fn = node.target
        args, kwargs = node.args, node.kwargs
        name = getattr(fn, "__name__", str(fn))
        origin = f"{name}()"
        if fn is F.linear:
            weight = self._param_tensor(node, args[1] if len(args) > 1 else kwargs.get("weight"), "linear weight")
            bias = self._param_tensor(node, args[2] if len(args) > 2 else kwargs.get("bias"), "linear bias")
            return OpNode(node.name, "linear", (self._arg(args[0]),), params={"weight": weight, "bias": bias}, origin=origin)
        if fn is F.conv2d:
            weight = self._param_tensor(node, args[1] if len(args) > 1 else kwargs.get("weight"), "conv weight")
            bias = self._param_tensor(node, args[2] if len(args) > 2 else kwargs.get("bias"), "conv bias")
            names = ("stride", "padding", "dilation", "groups")
            defaults = (1, 0, 1, 1)
            attrs = {k: (args[3 + i] if len(args) > 3 + i else kwargs.get(k, d)) for i, (k, d) in enumerate(zip(names, defaults))}
            return OpNode(node.name, "conv2d", (self._arg(args[0]),), attrs, {"weight": weight, "bias": bias}, origin)
        if fn in _ACT_FUNCS:
            kind = _ACT_FUNCS[fn]
            self._check_inplace(node, bool(kwargs.get("inplace", False)))
            attrs = {"approximate": kwargs.get("approximate", "none")} if kind == "gelu" else {}
            return OpNode(node.name, kind, (self._arg(args[0]),), attrs, origin=origin)
        if fn in _BINARY_FUNCS:
            if kwargs.get("alpha", 1) != 1 or kwargs.get("rounding_mode") is not None:
                raise self._unsupported(node, f"{name} with alpha/rounding_mode")
            return self._binary(node, _BINARY_FUNCS[fn], args[0], args[1], origin)
        if fn in (operator.pow, torch.pow):
            return self._square(node, args[0], args[1], origin)
        if fn is torch.rsqrt:
            return OpNode(node.name, "rsqrt", (self._arg(args[0]),), origin=origin)
        if fn in (torch.mean, torch.sum):
            return self._reduce(node, "mean" if fn is torch.mean else "sum", args, kwargs, origin)
        if fn in _STRUCT_FUNCS:
            attrs = {"fn": _STRUCT_FUNCS[fn], "kwargs": dict(kwargs)}
            return OpNode(node.name, "structural", self._arg(tuple(args)), attrs, origin=origin)
        if fn is F.dropout:
            training = args[2] if len(args) > 2 else kwargs.get("training", True)
            if training:
                raise ValueError(f"{self.label}: F.dropout at node '{node.name}' runs with training=True; call .eval() first")
            return OpNode(node.name, "identity", (self._arg(args[0]),), origin=origin)
        if fn is builtins.getattr and args[1] in ("dtype", "shape"):
            return OpNode(node.name, "query", (self._arg(args[0]),), {"fn": args[1]}, origin=origin)
        if fn is operator.getitem and isinstance(args[0], torch.fx.Node) and self.kinds.get(args[0].name) == "query":
            return OpNode(node.name, "query", self._arg(tuple(args)), {"fn": "getitem"}, origin=origin)
        raise self._unsupported(node, f"function {name}")

    # ---------------------------------------------------------------- call_method
    def _method_node(self, node: torch.fx.Node) -> OpNode:
        method = node.target
        args, kwargs = node.args, node.kwargs
        origin = f".{method}()"
        x = self._arg(args[0])
        if method in _CAST_METHODS:
            return self._cast(node, method, args, kwargs, origin)
        if method in _ACT_METHODS:
            return OpNode(node.name, _ACT_METHODS[method], (x,), origin=origin)
        if method in _BINARY_METHODS:
            if kwargs.get("alpha", 1) != 1 or kwargs.get("rounding_mode") is not None:
                raise self._unsupported(node, f".{method} with alpha/rounding_mode")
            return self._binary(node, _BINARY_METHODS[method], args[0], args[1], origin)
        if method == "pow":
            return self._square(node, args[0], args[1], origin)
        if method == "rsqrt":
            return OpNode(node.name, "rsqrt", (x,), origin=origin)
        if method in ("mean", "sum"):
            return self._reduce(node, method, args, kwargs, origin)
        if method in _STRUCT_METHODS:
            return OpNode(node.name, "structural", self._arg(tuple(args)), {"fn": method, "kwargs": dict(kwargs)}, origin=origin)
        if method in _QUERY_METHODS:
            return OpNode(node.name, "query", self._arg(tuple(args)), {"fn": method}, origin=origin)
        raise self._unsupported(node, f"method .{method}()")

    # ---------------------------------------------------------------- shared builders
    def _binary(self, node: torch.fx.Node, kind: str, a: Any, b: Any, origin: str) -> OpNode:
        for operand in (a, b):
            if not isinstance(operand, (torch.fx.Node, int, float)) or isinstance(operand, bool):
                raise self._unsupported(node, f"{kind} with operand of type {type(operand).__name__}")
        if kind == "div" and isinstance(b, torch.fx.Node):
            raise self._unsupported(node, "division by a tensor (only division by a constant is supported)")
        return OpNode(node.name, kind, (self._arg(a), self._arg(b)), origin=origin)

    def _square(self, node: torch.fx.Node, base: Any, exponent: Any, origin: str) -> OpNode:
        if not isinstance(base, torch.fx.Node) or exponent != 2:
            raise self._unsupported(node, f"pow with exponent {exponent!r} (only x**2 is supported)")
        return OpNode(node.name, "square", (self._arg(base),), origin=origin)

    def _reduce(self, node: torch.fx.Node, kind: str, args: tuple, kwargs: dict, origin: str) -> OpNode:
        if kwargs.get("dtype") is not None:
            raise self._unsupported(node, f"{kind} with dtype=")
        dim = args[1] if len(args) > 1 else kwargs.get("dim")
        keepdim = args[2] if len(args) > 2 else kwargs.get("keepdim", False)
        if isinstance(dim, int):
            dim = (dim,)
        elif dim is not None:
            dim = tuple(dim)
        return OpNode(node.name, kind, (self._arg(args[0]),), {"dim": dim, "keepdim": bool(keepdim)}, origin=origin)

    def _cast(self, node: torch.fx.Node, method: str, args: tuple, kwargs: dict, origin: str) -> OpNode:
        x = self._arg(args[0])
        if method == "type_as":  # target dtype = dtype of the other tensor, resolved during analysis
            return OpNode(node.name, "cast", (x, self._arg(args[1])), origin=origin)
        target: Any = _CAST_METHODS[method]
        if method == "to":
            for a in list(args[1:]) + [kwargs.get("dtype")]:
                if isinstance(a, torch.dtype):
                    target = a
                elif isinstance(a, torch.fx.Node):
                    target = Ref(a.name)  # e.g. x.to(h.dtype): resolved during analysis
                elif isinstance(a, Tensor):
                    target = a.dtype
        return OpNode(node.name, "cast", (x, target), origin=origin)


# ======================================================================================
# Alignment
# ======================================================================================

def align(ref: OpGraph, side: OpGraph) -> dict[str, OpNode]:
    """Map every core node of ``side`` to the corresponding node of ``ref``.

    Raises :class:`GraphMismatchError` if the two graphs do not perform the same
    operations on the same operands.
    """
    ref_core, side_core = ref.core_nodes(), side.core_nodes()
    mapping: dict[str, OpNode] = {}
    for i, (r, s) in enumerate(itertools.zip_longest(ref_core, side_core)):
        if r is None or s is None:
            raise GraphMismatchError(
                f"the model has {len(ref_core)} operations but the compiled model has {len(side_core)} "
                "(after ignoring casts and identities); MaxBound needs the compiled model to compute the same graph"
            )
        if _signature(r) != _signature(s):
            raise GraphMismatchError(
                f"operation #{i} differs: model has {r.kind} [{r.origin}] {_signature(r)[1:]}, "
                f"compiled model has {s.kind} [{s.origin}] {_signature(s)[1:]}"
            )
        mapping[s.name] = r
    for s in side_core:
        r = mapping[s.name]
        for pos, (si, ri) in enumerate(zip(s.inputs, r.inputs)):
            if isinstance(si, Ref) != isinstance(ri, Ref):
                raise GraphMismatchError(f"operand {pos} of {s.origin} is a constant in one graph only")
            if isinstance(si, Ref):
                s_src, r_src = _core_source(side, si), _core_source(ref, ri)
                if (s_src is None) != (r_src is None) or (s_src is not None and mapping[s_src].name != r_src):
                    raise GraphMismatchError(f"operand {pos} of {s.origin} comes from a different operation in the two graphs")
    return mapping


def _core_source(graph: OpGraph, ref: Ref) -> str | None:
    """Follow casts/identities back to the core node that produced a value (None for queries)."""
    node = graph.node(ref.name)
    while node.kind in ("cast", "identity"):
        node = graph.node(node.inputs[0].name)
    return None if node.kind == "query" else node.name


def _signature(n: OpNode) -> tuple:
    """Everything that must agree between aligned nodes (values of parameters may differ)."""

    def norm(v: Any) -> Any:
        if isinstance(v, Ref):
            return "<ref>"
        if isinstance(v, (tuple, list)):
            return tuple(norm(x) for x in v)
        if isinstance(v, dict):
            return tuple(sorted((k, norm(x)) for k, x in v.items()))
        return v if isinstance(v, (int, float, str, bool, type(None))) else repr(v)

    shapes = tuple(sorted((k, None if v is None else tuple(v.shape)) for k, v in n.params.items() if k != "bias"))
    operand_pattern = tuple("ref" if isinstance(i, Ref) else "const" for i in n.inputs)
    return (n.kind, norm(n.attrs), shapes, operand_pattern)
