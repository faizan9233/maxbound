"""Tracing, canonicalization, alignment and their error messages."""

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from maxbound import GraphMismatchError, InputBox, MaxBound, UnsupportedOperationError
from maxbound.graph import align, resolve_compiled_module, trace_module
from maxbound.zoo import MLP, CastWrapper, LlamaStyleMLPBlock

X2 = InputBox(torch.zeros(1, 8), torch.ones(1, 8))


class _Softmax(nn.Module):
    def forward(self, x):
        return torch.softmax(x, -1)


class _SelfMatmul(nn.Module):
    def forward(self, x):
        return x @ x.transpose(0, 1)


class _DivByTensor(nn.Module):
    def forward(self, x):
        return x / (x + 2)


class _Cube(nn.Module):
    def forward(self, x):
        return x**3


class _ReusedInplace(nn.Module):
    def forward(self, x):
        return F.relu(x, inplace=True) + x


class _Branchy(nn.Module):
    def forward(self, x):
        if x.sum() > 0:  # data-dependent control flow: not traceable
            return x
        return -x


@pytest.mark.parametrize(
    "module,needle",
    [
        (nn.Sequential(nn.Linear(8, 8), nn.LayerNorm(8)), "LayerNorm"),
        (_Softmax(), "softmax"),
        (_SelfMatmul(), "matmul"),
        (_DivByTensor(), "division by a tensor"),
        (_Cube(), "exponent 3"),
        (_ReusedInplace(), "in-place"),
        (_Branchy(), "could not trace"),
    ],
)
def test_unsupported_operations_are_named(module, needle):
    with pytest.raises(UnsupportedOperationError, match=needle):
        MaxBound(module.eval(), module.eval(), X2)


def test_training_mode_dropout_rejected():
    model = nn.Sequential(nn.Linear(8, 8), nn.Dropout(0.1))  # modules start in training mode
    with pytest.raises(ValueError, match="eval"):
        MaxBound(model, model, X2)
    model.eval()
    assert MaxBound(model, model, X2) > 0


def test_llama_block_canonical_kinds():
    graph = trace_module(LlamaStyleMLPBlock().eval(), "m")
    kinds = [n.kind for n in graph.core_nodes()]
    assert kinds == [
        "input", "square", "mean", "add", "rsqrt", "mul", "param", "mul",
        "linear", "silu", "linear", "mul", "linear", "add",
    ]


def test_functional_layers_with_stored_parameters():
    class Functional(nn.Module):
        def __init__(self):
            super().__init__()
            self.w = nn.Parameter(torch.randn(4, 8))
            self.k = nn.Parameter(torch.randn(2, 1, 3, 3))

        def forward(self, x):
            y = F.linear(x, self.w).view(1, 1, 2, 2)
            return F.conv2d(y, self.k, padding=1).flatten(1)

    m = Functional().eval()
    assert MaxBound(m, m, X2) > 0


def test_unwraps_torch_compile_without_compiling():
    m = MLP().eval()
    module, how = resolve_compiled_module(torch.compile(m))
    assert module is m and "torch.compile" in how
    assert resolve_compiled_module(m)[0] is m
    assert resolve_compiled_module(lambda x: x)[0] is None


def test_alignment_ignores_casts():
    m = MLP().eval()
    mapping = align(trace_module(m, "a"), trace_module(CastWrapper(m, torch.float16), "b"))
    assert len(mapping) == len(trace_module(m, "a").core_nodes())


def test_mismatched_architectures_rejected():
    with pytest.raises(GraphMismatchError, match="operation"):
        MaxBound(MLP(hidden=64).eval(), MLP(hidden=32).eval(), InputBox(torch.zeros(1, 16), torch.ones(1, 16)))
    torch.manual_seed(0)
    longer = nn.Sequential(nn.Linear(16, 8), nn.ReLU()).eval()
    with pytest.raises(GraphMismatchError, match="operations"):
        MaxBound(longer, longer[0], InputBox(torch.zeros(1, 16), torch.ones(1, 16)))


def test_rewired_graph_rejected():
    class A(nn.Module):
        def __init__(self):
            super().__init__()
            self.l1, self.l2 = nn.Linear(8, 8), nn.Linear(8, 8)

        def forward(self, x):
            return self.l2(self.l1(x)) + x

    class B(A):
        def forward(self, x):
            y = self.l1(x)
            return self.l2(y) + y  # same ops, different operand

    with pytest.raises(GraphMismatchError, match="different operation"):
        MaxBound(A().eval(), B().eval(), X2)
