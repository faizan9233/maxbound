"""Shared fixtures: toolchain detection for torch.compile and the Hugging Face model."""

from __future__ import annotations

import functools

import pytest
import torch

HF_MODEL_ID = "HuggingFaceTB/SmolLM2-135M"


@functools.lru_cache(maxsize=1)
def compile_available() -> bool:
    """True if torch.compile (Inductor) can build and run a kernel on this machine."""
    try:
        compiled = torch.compile(torch.nn.Linear(2, 2).eval())
        with torch.no_grad():
            compiled(torch.zeros(1, 2))
        return True
    except Exception:
        return False


@pytest.fixture
def requires_compile() -> None:
    if not compile_available():
        pytest.skip(
            "torch.compile toolchain unavailable (Inductor needs a C++ compiler; on Windows run "
            "pytest from an 'x64 Native Tools Command Prompt for VS')"
        )


@pytest.fixture(scope="session")
def smollm():
    """(model, tokenizer) of a real pretrained Hugging Face LLM, or skip if it cannot be loaded."""
    pytest.importorskip("transformers")
    from maxbound.zoo import load_hf_causal_lm

    try:
        return load_hf_causal_lm(HF_MODEL_ID)
    except Exception as exc:  # offline, no cache, ...
        pytest.skip(f"cannot load {HF_MODEL_ID}: {exc}")
