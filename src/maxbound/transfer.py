"""Abstract transformers: how each operation maps abstract inputs to an abstract output.

Notation, per tensor element (see :class:`~maxbound.values.AbstractValue`):

* ``a`` is the exact value, known to lie in ``[lo_a, hi_a]``; ``m_a = max(|lo_a|, |hi_a|)``;
* ``â`` is the value the implementation holds, with ``|â - a| <= d_a`` (``dev``);
* ``M_a = m_a + d_a`` bounds ``|â|`` (``impl_mag``);
* ``u`` is the unit roundoff of the operation's working format, ``eta`` its underflow error.

Every transformer computes two things:

1. ``[lo, hi]``: an enclosure of the exact output, using the **model's** parameters;
2. ``dev``: a bound on ``|implemented output - exact output|`` for **this side**, using this
   side's parameters and precision. It always has the shape

   ``dev_out <= (how the op amplifies d_in) + (parameter difference) + (new rounding error)``.
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor

from .activations import get_activation
from .floats import (
    FORMATS,
    U64,
    FloatFormat,
    format_of,
    gamma,
    outward,
    represents_exactly,
    round_down_value,
    round_up,
    round_up_value,
)
from .graph import OpNode
from .values import AbstractValue, SideContext

U32 = FORMATS["float32"].unit_roundoff
INF = math.inf


# ======================================================================================
# helpers
# ======================================================================================

def _p64(t: Tensor | None) -> Tensor | None:
    return None if t is None else t.detach().to("cpu", torch.float64)


def elementwise_u(fmt: FloatFormat) -> float:
    """Unit roundoff of one elementwise operation producing a ``fmt`` tensor.

    For 16-bit formats PyTorch computes in float32 and rounds the result to 16 bits;
    rounding twice can cost ``u + u32 * (1 + u)`` instead of ``u``.
    """
    return fmt.u + U32 * (1.0 + fmt.u) if fmt.u > U32 else fmt.u


def reduction_gamma(k: int, fmt: FloatFormat, ctx: SideContext) -> float:
    """Relative error factor of a sum where every term passes through at most ``k`` roundings.

    Native: every addition rounds to ``fmt`` -> ``gamma_k(u)``.
    For formats coarser than float32 with float32 accumulation (what PyTorch and Inductor
    do for float16/bfloat16): up to two roundings of the inputs to ``fmt`` (TF32 matmuls),
    ``k`` float32 roundings while accumulating, and one final rounding to ``fmt``.
    """
    if fmt.u > U32 and ctx.accumulate_in_float32:
        return (1.0 + fmt.u) ** 3 * (1.0 + gamma(k, U32)) - 1.0
    return gamma(k, fmt.u)


def _guard(node: OpNode, ctx: SideContext, dev: Tensor, magnitude: Tensor, fmt: FloatFormat) -> Tensor:
    """Make ``dev`` infinite wherever the implementation could overflow ``fmt``."""
    bad = ~(magnitude <= fmt.max_finite)  # also catches NaN
    if bool(bad.any()):
        ctx.flag(
            f"{node.name} [{node.origin}]",
            f"values may exceed the largest finite {fmt.name} ({fmt.max_finite:.6g}); overflow is possible, so the bound is infinite",
        )
        dev = torch.where(bad, torch.full_like(dev, INF), dev.expand_as(bad))
    return dev


def _promote(values: list[AbstractValue]) -> torch.dtype:
    dtypes = [v.dtype for v in values if v.dtype is not None]
    if not dtypes:
        raise TypeError("an operation needs at least one tensor operand")
    dtype = dtypes[0]
    for d in dtypes[1:]:
        dtype = torch.promote_types(dtype, d)
    return dtype


def _scalar_value(side_const: Any, ref_const: Any, fmt: FloatFormat) -> AbstractValue:
    """A Python constant as an abstract value: exact value = the model's constant.

    ``dev`` covers a different constant on the compiled side plus the rounding of the
    constant to the working format.
    """
    c_s, c_r = float(side_const), float(ref_const)
    exact = torch.tensor(c_r, dtype=torch.float64)
    dev = torch.tensor(abs(c_s - c_r) + elementwise_u(fmt) * abs(c_s), dtype=torch.float64)
    return AbstractValue(exact, exact.clone(), round_up_value(dev), None)


def _binary_operands(node: OpNode, ref: OpNode, args: tuple, ctx: SideContext):
    tensors = [a for a in args[:2] if isinstance(a, AbstractValue)]
    dtype = _promote(tensors)
    fmt = ctx.arith_format(dtype)
    ops = [
        a if isinstance(a, AbstractValue) else _scalar_value(a, ref.inputs[i], fmt)
        for i, a in enumerate(args[:2])
    ]
    return ops[0], ops[1], dtype, fmt


# ======================================================================================
# leaves
# ======================================================================================

def input_value(lower: Tensor, upper: Tensor) -> AbstractValue:
    """The input: exact value anywhere in the box, and fed identically to both sides."""
    lo, hi = lower.to(torch.float64), upper.to(torch.float64)
    return AbstractValue(lo, hi, torch.zeros_like(lo), lower.dtype)


def t_param(node: OpNode, ref: OpNode) -> AbstractValue:
    """A stored tensor (e.g. RMSNorm weight). Exact value = model's tensor."""
    side, model = node.params["value"], ref.params["value"]
    s64, r64 = _p64(side), _p64(model)
    return AbstractValue(r64, r64.clone(), round_up_value((s64 - r64).abs()), side.dtype)


# ======================================================================================
# linear layers
# ======================================================================================

def _affine(node: OpNode, ref: OpNode, x: AbstractValue, ctx: SideContext, apply, fan_in: int) -> AbstractValue:
    """Shared transformer for ``y = W x + b`` (linear and conv), with ``fan_in`` terms per output.

    Lemma (Higham 2002, §3.1 with Lemma 3.1; valid for *any* summation order, blocking or FMA use):
    ``|fl(b + sum_j w_j x_j) - (b + sum_j w_j x_j)| <= gamma_k (|b| + sum_j |w_j||x_j|)``
    with ``k = fan_in + 1`` (``fan_in`` without bias). Applied to the implemented
    operands ``ŵ, x̂``, and combined with

    ``ŵx̂ + b̂ - (wx + b) = ŵ(x̂ - x) + (ŵ - w)x + (b̂ - b)``,

    this gives the deviation formula below.
    """
    Ws, Wr = _p64(node.params["weight"]), _p64(ref.params["weight"])
    bs, br = _p64(node.params.get("bias")), _p64(ref.params.get("bias"))
    zeros = torch.zeros(Ws.shape[0], dtype=torch.float64)
    bs_, br_ = (bs if bs is not None else zeros), (br if br is not None else zeros)

    # 1) exact interval with the model's parameters (interval bound propagation)
    pos, neg = Wr.clamp(min=0), Wr.clamp(max=0)
    lo = apply(x.lo, pos, br_) + apply(x.hi, neg, None)
    hi = apply(x.hi, pos, br_) + apply(x.lo, neg, None)
    ref_scale = apply(x.mag, Wr.abs(), br_.abs())
    lo, hi = outward(lo, hi, round_up(gamma(2 * fan_in + 2, U64) * ref_scale))  # our own float64 rounding

    # 2) deviation of this side's floating-point result
    dtype = torch.promote_types(x.dtype, node.params["weight"].dtype)
    fmt = ctx.arith_format(dtype)
    k = fan_in + (1 if bs is not None else 0)
    g = reduction_gamma(k, fmt, ctx)
    abs_ws = Ws.abs()
    impl_scale = apply(x.impl_mag, abs_ws, bs_.abs())  # >= |b̂| + sum |ŵ||x̂|
    dev = (
        apply(x.dev, abs_ws, (bs_ - br_).abs())  # |ŵ| d_x + |b̂ - b|
        + apply(x.mag, (Ws - Wr).abs(), None)  # |ŵ - w| |x|
        + g * impl_scale  # rounding of the dot products
        + ctx.eta(fmt) * (apply(torch.ones_like(x.lo), abs_ws, None) + 2 * k + 2) * (1.0 + g)  # underflow
    )
    dev = _guard(node, ctx, round_up(dev), round_up((1.0 + g) * impl_scale), fmt)
    return AbstractValue(lo, hi, dev, dtype)


def t_linear(node: OpNode, ref: OpNode, args: tuple, ctx: SideContext) -> AbstractValue:
    fan_in = node.params["weight"].shape[1]
    return _affine(node, ref, args[0], ctx, lambda inp, W, b: F.linear(inp, W, b), fan_in)


def t_conv2d(node: OpNode, ref: OpNode, args: tuple, ctx: SideContext) -> AbstractValue:
    a = node.attrs
    w = node.params["weight"]
    fan_in = w.shape[1] * w.shape[2] * w.shape[3]  # (C_in / groups) * kH * kW; zero padding adds exact zeros

    def apply(inp: Tensor, W: Tensor, b: Tensor | None) -> Tensor:
        return F.conv2d(inp, W, b, a["stride"], a["padding"], a["dilation"], a["groups"])

    return _affine(node, ref, args[0], ctx, apply, fan_in)


# ======================================================================================
# activations
# ======================================================================================

def t_activation(node: OpNode, ref: OpNode, args: tuple, ctx: SideContext) -> AbstractValue:
    """``f̂(x̂) - f(x) = [f̂(x̂) - f(x̂)] + [f(x̂) - f(x)]``.

    The first bracket is the implementation error (math-library assumption); the second
    is at most ``L * d_x`` where ``L`` bounds ``|f'|`` on the range ``x̂`` can take
    (mean value theorem).
    """
    x: AbstractValue = args[0]
    act = get_activation(node.kind, node.attrs)
    lo, hi = act.image(x.lo, x.hi)
    a, b = round_down_value(x.lo - x.dev), round_up_value(x.hi + x.dev)  # range of x̂
    fmt = ctx.arith_format(x.dtype)
    if act.exact:  # ReLU: no rounding; only a flushed subnormal input (DAZ) can change it
        floor = fmt.min_normal if ctx.flush_to_zero else 0.0
    else:
        floor = ctx.lib_floor(fmt)
    err = act.impl_error(a, b, elementwise_u(fmt), ctx.math_lib_ulp) + floor
    dev = round_up(act.lipschitz(a, b) * x.dev + err)
    out_lo, out_hi = act.image(a, b)
    dev = _guard(node, ctx, dev, round_up(torch.maximum(out_lo.abs(), out_hi.abs()) + err), fmt)
    return AbstractValue(lo, hi, dev, x.dtype)


# ======================================================================================
# elementwise arithmetic
# ======================================================================================

def t_add(node: OpNode, ref: OpNode, args: tuple, ctx: SideContext, sign: float = 1.0) -> AbstractValue:
    """``â ± b̂`` rounded once: ``dev <= d_a + d_b + u (M_a + M_b) + eta``."""
    a, b, dtype, fmt = _binary_operands(node, ref, args, ctx)
    if sign > 0:
        lo, hi = outward(a.lo + b.lo, a.hi + b.hi)
    else:
        lo, hi = outward(a.lo - b.hi, a.hi - b.lo)
    u = elementwise_u(fmt)
    total = a.impl_mag + b.impl_mag
    dev = round_up(a.dev + b.dev + u * total + ctx.eta(fmt))
    dev = _guard(node, ctx, dev, round_up((1.0 + u) * total), fmt)
    return AbstractValue(lo, hi, dev, dtype)


def t_sub(node: OpNode, ref: OpNode, args: tuple, ctx: SideContext) -> AbstractValue:
    return t_add(node, ref, args, ctx, sign=-1.0)


def t_mul(node: OpNode, ref: OpNode, args: tuple, ctx: SideContext) -> AbstractValue:
    """``âb̂ - ab = a(b̂ - b) + b(â - a) + (â - a)(b̂ - b)``, then one rounding of ``âb̂``."""
    a, b, dtype, fmt = _binary_operands(node, ref, args, ctx)
    corners = torch.stack(torch.broadcast_tensors(a.lo * b.lo, a.lo * b.hi, a.hi * b.lo, a.hi * b.hi))
    lo, hi = outward(corners.min(0).values, corners.max(0).values)
    u = elementwise_u(fmt)
    product = a.impl_mag * b.impl_mag
    dev = round_up(a.mag * b.dev + b.mag * a.dev + a.dev * b.dev + u * product + ctx.eta(fmt))
    dev = _guard(node, ctx, dev, round_up((1.0 + u) * product), fmt)
    return AbstractValue(lo, hi, dev, dtype)


def t_div(node: OpNode, ref: OpNode, args: tuple, ctx: SideContext) -> AbstractValue:
    """``â / c`` for a constant ``c`` (computed as a division or as a product with ``1/c``)."""
    a: AbstractValue = args[0]
    c_s, c_r = float(args[1]), float(ref.inputs[1])
    if c_s == 0.0 or c_r == 0.0:
        raise ZeroDivisionError(f"{node.origin}: division by zero constant")
    lo, hi = a.lo / c_r, a.hi / c_r
    if c_r < 0:
        lo, hi = hi, lo
    lo, hi = outward(lo, hi)
    fmt = ctx.arith_format(a.dtype)
    u = elementwise_u(fmt)
    quotient = a.impl_mag / abs(c_s)
    dev = round_up(
        a.dev / abs(c_s)  # propagated deviation
        + a.mag * abs(1.0 / c_s - 1.0 / c_r)  # different constant
        + gamma(2, u) * quotient  # rounding of c (or 1/c) and of the division/product
        + ctx.eta(fmt)
    )
    dev = _guard(node, ctx, dev, round_up((1.0 + gamma(2, u)) * quotient), fmt)
    return AbstractValue(lo, hi, dev, a.dtype)


def t_square(node: OpNode, ref: OpNode, args: tuple, ctx: SideContext) -> AbstractValue:
    """``x̂*x̂``: ``|x̂² - x²| = |x̂ - x||x̂ + x| <= d (2m + d)``, plus one rounding."""
    x: AbstractValue = args[0]
    lo2, hi2 = x.lo**2, x.hi**2
    zero = torch.zeros_like(lo2)
    lo = torch.where(x.lo >= 0, lo2, torch.where(x.hi <= 0, hi2, zero))
    lo, hi = outward(lo, torch.maximum(lo2, hi2))
    fmt = ctx.arith_format(x.dtype)
    u = elementwise_u(fmt)
    sq = x.impl_mag**2
    dev = round_up(x.dev * (2.0 * x.mag + x.dev) + u * sq + ctx.eta(fmt))
    dev = _guard(node, ctx, dev, round_up((1.0 + u) * sq), fmt)
    return AbstractValue(lo, hi, dev, x.dtype)


def t_rsqrt(node: OpNode, ref: OpNode, args: tuple, ctx: SideContext) -> AbstractValue:
    """``1/sqrt(x̂)``: Lipschitz ``0.5 a^-1.5`` on ``[a, inf)``, plus library error.

    Needs the implemented input to stay above the smallest normal number; otherwise
    the result is unbounded (or a flushed subnormal gives ``rsqrt(0) = inf``).
    """
    x: AbstractValue = args[0]
    fmt = ctx.arith_format(x.dtype)
    a = round_down_value(x.lo - x.dev)  # smallest possible implemented input
    ok = a > fmt.min_normal
    one = torch.ones_like(a)
    a_safe, lo_safe, hi_safe = torch.where(ok, a, one), torch.where(ok, x.lo, one), torch.where(ok, x.hi, one)
    lo, hi = outward(torch.rsqrt(hi_safe), torch.rsqrt(lo_safe))
    u = elementwise_u(fmt)
    err = (2.0 * ctx.math_lib_ulp + 2.0) * u * torch.rsqrt(a_safe) + ctx.lib_floor(fmt)
    dev = round_up(round_up_value(0.5 * a_safe**-1.5) * x.dev + round_up_value(err))
    if not bool(ok.all()):
        ctx.flag(
            f"{node.name} [{node.origin}]",
            "the input of rsqrt can come within the smallest normal number of 0, so the output is unbounded",
        )
        inf = torch.full_like(dev, INF)
        dev, lo, hi = torch.where(ok, dev, inf), torch.where(ok, lo, torch.zeros_like(lo)), torch.where(ok, hi, inf)
    dev = _guard(node, ctx, dev, round_up(hi + dev), fmt)
    return AbstractValue(lo, hi, dev, x.dtype)


# ======================================================================================
# reductions
# ======================================================================================

def t_reduce(node: OpNode, ref: OpNode, args: tuple, ctx: SideContext) -> AbstractValue:
    """``sum``/``mean`` over ``dim``: any summation order (Higham's lemma again).

    ``mean`` = sum (``n - 1`` additions) followed by a division by ``n`` or a product with
    a rounded ``1/n`` (2 more roundings): every term sees at most ``n + 1`` roundings.
    """
    x: AbstractValue = args[0]
    is_mean = node.kind == "mean"
    dims = node.attrs["dim"]
    dims = tuple(range(x.lo.dim())) if dims is None else tuple(d % max(x.lo.dim(), 1) for d in dims)
    keepdim = node.attrs["keepdim"]
    n = math.prod(x.lo.shape[d] for d in dims) if dims else 1

    def red(t: Tensor) -> Tensor:
        if not dims:
            return t
        return t.mean(dims, keepdim=keepdim) if is_mean else t.sum(dims, keepdim=keepdim)

    lo, hi = red(x.lo), red(x.hi)
    lo, hi = outward(lo, hi, round_up(gamma(n + 1, U64) * red(x.mag)))
    fmt = ctx.arith_format(x.dtype)
    k = n + 1 if is_mean else max(n - 1, 0)
    g = reduction_gamma(k, fmt, ctx)
    impl = red(x.impl_mag)
    dev = round_up(red(x.dev) + g * impl + ctx.eta(fmt) * (n + 1))
    partial_sums = impl * n if is_mean else impl  # the running sum before dividing by n
    dev = _guard(node, ctx, dev, round_up((1.0 + g) * partial_sums), fmt)
    return AbstractValue(lo, hi, dev, x.dtype)


# ======================================================================================
# data movement, casts, queries
# ======================================================================================

def t_cast(node: OpNode, ref: OpNode, args: tuple, ctx: SideContext) -> AbstractValue:
    """Conversion to another dtype: exact if the target represents every source value,
    otherwise one rounding to the target (and an overflow check)."""
    x: AbstractValue = args[0]
    target = args[1] if len(args) > 1 else None
    if isinstance(target, AbstractValue):  # type_as(other)
        target = target.dtype
    if not isinstance(target, torch.dtype) or target == x.dtype:
        return x  # e.g. .to(device), or a no-op cast
    src, dst = format_of(x.dtype), format_of(target)
    if represents_exactly(src, dst):
        return AbstractValue(x.lo, x.hi, x.dev, target)
    dev = round_up(x.dev + dst.u * x.impl_mag + ctx.eta(dst))
    dev = _guard(node, ctx, dev, round_up((1.0 + dst.u) * x.impl_mag), dst)
    return AbstractValue(x.lo, x.hi, dev, target)


def t_structural(node: OpNode, ref: OpNode, args: tuple, ctx: SideContext) -> AbstractValue:
    """Reshape-like operations move data without arithmetic: apply them to lo, hi and dev."""
    x: AbstractValue = args[0]
    fn, extra, kwargs = node.attrs["fn"], args[1:], node.attrs.get("kwargs", {})
    if fn == "contiguous":
        return x
    return x.map(lambda t: getattr(t, fn)(*extra, **kwargs))


def t_identity(node: OpNode, ref: OpNode, args: tuple, ctx: SideContext) -> AbstractValue:
    return args[0]


def t_query(node: OpNode, args: tuple) -> Any:
    """Shape/dtype queries are answered concretely (they are the same for every input in X)."""
    x, extra = args[0], args[1:]
    fn = node.attrs["fn"]
    if fn == "dtype":
        return x.dtype
    if fn == "shape":
        return x.lo.shape
    if fn == "size":
        return x.lo.size(*extra)
    if fn == "dim":
        return x.lo.dim()
    if fn == "getitem":
        return x[extra[0]]
    raise AssertionError(fn)  # pragma: no cover


TRANSFER = {
    "linear": t_linear,
    "conv2d": t_conv2d,
    "relu": t_activation,
    "gelu": t_activation,
    "tanh": t_activation,
    "sigmoid": t_activation,
    "silu": t_activation,
    "add": t_add,
    "sub": t_sub,
    "mul": t_mul,
    "div": t_div,
    "square": t_square,
    "rsqrt": t_rsqrt,
    "mean": t_reduce,
    "sum": t_reduce,
    "cast": t_cast,
    "structural": t_structural,
    "identity": t_identity,
}
