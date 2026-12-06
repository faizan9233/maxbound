"""End-to-end: MaxBound on whole models and compile passes, checked by sampling."""

import math

import pytest
import torch

from maxbound import InputBox, MaxBound, analyze, sanity_check
from maxbound.zoo import (
    MLP,
    BertStyleFFN,
    LlamaStyleMLPBlock,
    SmallCNN,
    hf_llama_mlp_block,
    hf_mlp_block_inputs,
    round_weights,
    to_half,
)

MODELS = {
    "mlp": (lambda: MLP(), (4, 16)),
    "cnn": (lambda: SmallCNN(), (2, 1, 12, 12)),
    "bert_ffn": (lambda: BertStyleFFN(), (3, 32)),
    "bert_ffn_tanh": (lambda: BertStyleFFN(approximate="tanh"), (3, 32)),
    "llama_block": (lambda: LlamaStyleMLPBlock(), (1, 5, 32)),
}
PASSES = {"identical": lambda m: m, "float16": to_half, "bf16_weights": round_weights}


def _setup(name, radius=0.01, seed=0):
    make, shape = MODELS[name]
    model = make().eval()
    torch.manual_seed(seed)
    return model, InputBox.from_center_radius(torch.randn(shape), radius)


@pytest.mark.parametrize("pass_name", list(PASSES))
@pytest.mark.parametrize("model_name", list(MODELS))
def test_bound_holds_on_samples(model_name, pass_name):
    model, X = _setup(model_name)
    compiled = PASSES[pass_name](model)
    report = analyze(model, compiled, X)
    assert math.isfinite(report.bound) and report.bound > 0
    check = sanity_check(model, compiled, X, bound=report.bound, num_samples=60)
    assert check.passed, str(check)
    if pass_name != "identical":
        assert check.max_observed > 0  # the check is not vacuous


@pytest.mark.parametrize("model_name", list(MODELS))
def test_torch_compile(model_name, requires_compile):
    model, X = _setup(model_name)
    compiled = torch.compile(model)
    report = analyze(model, compiled, X)
    assert "torch.compile" in report.compiled_model
    check = sanity_check(model, compiled, X, bound=report.bound, num_samples=60)
    assert check.passed, str(check)


def test_bound_grows_with_the_box():
    model = MLP().eval()
    center = torch.randn(2, 16)
    bounds = [MaxBound(model, to_half(model), InputBox.from_center_radius(center, r)) for r in (0.0, 0.01, 0.1, 1.0)]
    assert bounds == sorted(bounds)


def test_norms_are_consistent():
    model, X = _setup("bert_ffn")
    compiled = to_half(model)
    b = {n: MaxBound(model, compiled, X, {"norm": n}) for n in ("linf", "l2", "l1")}
    assert b["linf"] <= b["l2"] <= b["l1"]
    for n in ("l2", "l1"):
        assert sanity_check(model, compiled, X, bound=b[n], norm=n, num_samples=30).passed


def test_report_contents():
    model, X = _setup("llama_block")
    report = analyze(model, to_half(model), X)
    assert report.output_shape == (1, 5, 32)
    assert report.elementwise.shape == (1, 5, 32)
    assert report.bound == pytest.approx(float(report.elementwise.max()))
    assert len(report.assumptions) >= 5 and not report.problems
    assert {"node", "op", "origin", "max_abs_exact", "dev_model", "dev_compiled"} <= set(report.nodes[0])
    d = report.to_dict()
    assert d["bound"] == report.bound and "elementwise" not in d
    assert "MaxBound (linf)" in report.summary()


def test_opaque_callable_policy():
    model, X = _setup("mlp")
    opaque = lambda x: model(x)  # noqa: E731 - e.g. an ONNX Runtime session
    with pytest.raises(TypeError, match="opaque"):
        MaxBound(model, opaque, X)
    assumed = MaxBound(model, opaque, X, {"opaque_compiled_model": "assume_same_graph"})
    assert assumed == pytest.approx(MaxBound(model, model, X))


def test_opaque_half_precision_with_declared_precision():
    model, X = _setup("mlp")
    half = to_half(model)
    opaque = lambda x: half(x)  # noqa: E731
    cfg = {"opaque_compiled_model": "assume_same_graph", "precision": {"compiled": "float16"}}
    bound = MaxBound(model, opaque, X, cfg)
    assert sanity_check(model, opaque, X, bound=bound, num_samples=60).passed


def test_sanity_check_catches_a_lying_compiler():
    """If the assumptions are violated (here: the 'compiled' model adds 1e-3), sampling must notice."""
    model, X = _setup("mlp")
    liar = lambda x: model(x) + 1e-3  # noqa: E731
    bound = MaxBound(model, liar, X, {"opaque_compiled_model": "assume_same_graph"})
    check = sanity_check(model, liar, X, bound=bound, num_samples=10)
    assert not check.passed


def test_flush_to_zero_is_more_conservative():
    model, X = _setup("llama_block")
    gradual = MaxBound(model, to_half(model), X)
    ftz = MaxBound(model, to_half(model), X, {"underflow": "flush_to_zero"})
    assert ftz >= gradual


# ------------------------------------------------------------------ real Hugging Face LLM

HF_PASSES = {
    "float16": to_half,
    # SmolLM2's checkpoint is stored in bfloat16, so bf16 rounding would be a no-op; use float8.
    "fp8_weights": lambda m: round_weights(m, torch.float8_e4m3fn),
}


@pytest.mark.hf
@pytest.mark.parametrize("pass_name", list(HF_PASSES))
def test_hf_llm_mlp_block(smollm, pass_name):
    lm, tok = smollm
    block = hf_llama_mlp_block(lm, layer=3)
    h = hf_mlp_block_inputs(lm, tok, "Compilers change floating-point results.", layer=3)
    X = InputBox.from_center_radius(h, 0.01)
    compiled = HF_PASSES[pass_name](block)
    report = analyze(block, compiled, X)
    assert math.isfinite(report.bound)
    check = sanity_check(block, compiled, X, bound=report.bound, num_samples=40)
    assert check.passed and check.max_observed > 0, str(check)


@pytest.mark.hf
def test_hf_checkpoint_is_bfloat16_exact(smollm):
    """Documented finding: rounding SmolLM2's weights to bfloat16 changes nothing."""
    block = hf_llama_mlp_block(smollm[0], layer=3)
    assert all(torch.equal(p, p.to(torch.bfloat16).float()) for p in block.parameters())


@pytest.mark.hf
def test_hf_llm_mlp_block_torch_compile(smollm, requires_compile):
    lm, tok = smollm
    block = hf_llama_mlp_block(lm, layer=3)
    h = hf_mlp_block_inputs(lm, tok, "Compilers change floating-point results.", layer=3)
    X = InputBox.from_center_radius(h, 0.01)
    compiled = torch.compile(block)
    bound = MaxBound(block, compiled, X)
    assert math.isfinite(bound)
    assert sanity_check(block, compiled, X, bound=bound, num_samples=40).passed
