"""Per-operation soundness: simulate many legal floating-point implementations and check
that none of them leaves the deviation bound computed by the analysis.

Each test computes the *model side* deviation ``dev`` (a bound on
``|implemented - exact|``) and then evaluates the operation in float32/float16 with
different summation orders, as a compiler might, comparing against a float64 reference.
"""

import numpy as np
import pytest
import torch
import torch.nn as nn

from maxbound import InputBox
from maxbound.analyzer import propagate
from maxbound.graph import trace_module
from maxbound.values import SideContext


def _dev(module: nn.Module, box: InputBox, **ctx_kwargs) -> torch.Tensor:
    graph = trace_module(module.eval(), "test")
    ctx = SideContext("model", math_lib_ulp=4.0, flush_to_zero=False, **ctx_kwargs)
    return propagate(graph, box, ctx)[graph.output.name].dev


def _orders(n: int, rng: np.random.Generator, count: int):
    yield np.arange(n)
    yield np.arange(n)[::-1]
    for _ in range(count):
        yield rng.permutation(n)


def _sequential(terms: np.ndarray, order: np.ndarray, dtype) -> float:
    acc = dtype(0)
    for i in order:
        acc = dtype(acc + terms[i])
    return float(acc)


def _pairwise(terms: np.ndarray, dtype) -> float:
    vals = [dtype(t) for t in terms]
    while len(vals) > 1:
        nxt = [dtype(vals[i] + vals[i + 1]) for i in range(0, len(vals) - 1, 2)]
        if len(vals) % 2:
            nxt.append(vals[-1])
        vals = nxt
    return float(vals[0])


@pytest.mark.parametrize("dtype,np_dtype", [(torch.float32, np.float32), (torch.float16, np.float16)])
def test_linear_any_summation_order(dtype, np_dtype):
    rng = np.random.default_rng(0)
    torch.manual_seed(0)
    n_in, n_out = 48, 6
    lin = nn.Linear(n_in, n_out).to(dtype).eval()
    center = torch.randn(1, n_in).to(dtype)
    box = InputBox.from_center_radius(center, 0.05)
    # 'native' = every addition rounds to the tensor's own format (the harshest model)
    dev = _dev(lin, box, accumulate_in_float32=False)[0].numpy()
    W = lin.weight.detach().numpy().astype(np_dtype)
    b = lin.bias.detach().numpy().astype(np_dtype)
    for x in box.sample(20, torch.Generator().manual_seed(1)):
        xv = x[0].numpy().astype(np_dtype)
        exact = W.astype(np.float64) @ xv.astype(np.float64) + b.astype(np.float64)
        for j in range(n_out):
            products = np.array([np_dtype(W[j, i] * xv[i]) for i in range(n_in)] + [b[j]], dtype=np_dtype)
            results = [_sequential(products, o, np_dtype) for o in _orders(n_in + 1, rng, 10)]
            results.append(_pairwise(products, np_dtype))
            worst = max(abs(r - exact[j]) for r in results)
            assert worst <= dev[j], (j, worst, dev[j])


def test_mean_any_summation_order():
    rng = np.random.default_rng(1)

    class Mean(nn.Module):
        def forward(self, x):
            return x.mean(-1, keepdim=True)

    box = InputBox.from_center_radius(torch.randn(3, 200) * 10, 0.1)
    dev = _dev(Mean(), box)[:, 0].numpy()
    for x in box.sample(10, torch.Generator().manual_seed(2)):
        for r in range(3):
            v = x[r].numpy().astype(np.float32)
            exact = v.astype(np.float64).mean()
            for o in _orders(200, rng, 5):
                s = _sequential(v, o, np.float32)
                for impl in (np.float32(s / np.float32(200)), np.float32(np.float32(s) * np.float32(1 / 200))):
                    assert abs(float(impl) - exact) <= dev[r]


def test_torch_kernels_within_deviation_for_rmsnorm_chain():
    """End-to-end on PyTorch's float32 kernels for RMSNorm (pow, mean, add, rsqrt, mul)."""
    from maxbound.zoo import RMSNorm

    torch.manual_seed(3)
    norm = RMSNorm(64).eval()
    with torch.no_grad():
        norm.weight.uniform_(0.5, 2.0)
    box = InputBox.from_center_radius(torch.randn(4, 64) * 3, 0.01)
    dev = _dev(norm, box)
    for x in box.sample(50, torch.Generator().manual_seed(4)):
        with torch.no_grad():
            got = norm(x).double()
            xd = x.double()
            exact = norm.weight.double() * xd * torch.rsqrt(xd.pow(2).mean(-1, keepdim=True) + 1e-5)
        assert ((got - exact).abs() <= dev).all()


def test_float16_accumulation_models():
    """The float32-accumulation model is tighter than the native model but still holds for
    PyTorch's float16 matmul (which accumulates in float32)."""
    torch.manual_seed(5)
    lin = nn.Linear(256, 8).half().eval()
    box = InputBox.from_center_radius(torch.randn(1, 256).half(), 0.01)
    native = _dev(lin, box, accumulate_in_float32=False)
    fp32acc = _dev(lin, box, accumulate_in_float32=True)
    assert (fp32acc < native).all()
    for x in box.sample(30, torch.Generator().manual_seed(6)):
        with torch.no_grad():
            got = lin(x).double()
        exact = x.double() @ lin.weight.double().T + lin.bias.double()
        assert ((got - exact).abs() <= fp32acc).all()
