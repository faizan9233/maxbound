"""Reference models and example compile passes used by the examples, tests and benchmark.

Models (randomly initialized, seeded):
    * :class:`MLP` - Linear/ReLU/Tanh/Sigmoid stack.
    * :class:`SmallCNN` - Conv2d/ReLU/Flatten/Linear.
    * :class:`BertStyleFFN` - the feed-forward half of a BERT layer (Linear-GELU-Linear + residual).
    * :class:`LlamaStyleMLPBlock` - the MLP half of a Llama decoder layer
      (RMSNorm, gated SiLU MLP, residual), written exactly like Hugging Face's code.

Hugging Face helpers (need ``transformers``):
    * :func:`hf_llama_mlp_block` - the same slice cut out of a real pretrained model.
    * :func:`hf_mlp_block_inputs` - real hidden states entering that slice, to center ``X`` on.

Compile passes (``cl_func``):
    * ``torch.compile`` - the real thing (needs a C++ toolchain).
    * :func:`to_half` - run the model in float16 (casts input and output).
    * :func:`round_weights` - round every weight to bfloat16 and back (weight-only quantization).
"""

from __future__ import annotations

import copy
from typing import Any

import torch
import torch.nn as nn
from torch import Tensor


# ======================================================================================
# models
# ======================================================================================

class MLP(nn.Module):
    def __init__(self, d_in: int = 16, hidden: int = 64, d_out: int = 8, seed: int = 0) -> None:
        super().__init__()
        torch.manual_seed(seed)
        self.net = nn.Sequential(
            nn.Linear(d_in, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.Tanh(),
            nn.Linear(hidden, hidden), nn.Sigmoid(),
            nn.Linear(hidden, d_out),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.net(x)


class SmallCNN(nn.Module):
    def __init__(self, channels: int = 1, size: int = 12, n_classes: int = 10, seed: int = 0) -> None:
        super().__init__()
        torch.manual_seed(seed)
        self.features = nn.Sequential(
            nn.Conv2d(channels, 4, 3, padding=1), nn.ReLU(),
            nn.Conv2d(4, 8, 3, stride=2, padding=1), nn.ReLU(),
            nn.Flatten(),
        )
        self.head = nn.Linear(8 * ((size + 1) // 2) ** 2, n_classes)

    def forward(self, x: Tensor) -> Tensor:
        return self.head(self.features(x))


class BertStyleFFN(nn.Module):
    """``h + W2 gelu(W1 h + b1) + b2``, the feed-forward residual branch of a BERT layer."""

    def __init__(self, d: int = 32, approximate: str = "none", seed: int = 0) -> None:
        super().__init__()
        torch.manual_seed(seed)
        self.dense_in = nn.Linear(d, 4 * d)
        self.act = nn.GELU(approximate=approximate)
        self.dense_out = nn.Linear(4 * d, d)

    def forward(self, h: Tensor) -> Tensor:
        return h + self.dense_out(self.act(self.dense_in(h)))


class RMSNorm(nn.Module):
    """Line-for-line the computation of ``transformers``' ``LlamaRMSNorm``."""

    def __init__(self, d: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.variance_epsilon = eps

    def forward(self, hidden_states: Tensor) -> Tensor:
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        return self.weight * hidden_states.to(input_dtype)


class LlamaStyleMLPBlock(nn.Module):
    """``h + down(silu(gate(n)) * up(n))`` with ``n = RMSNorm(h)``."""

    def __init__(self, d: int = 32, intermediate: int = 64, seed: int = 0) -> None:
        super().__init__()
        torch.manual_seed(seed)
        self.norm = RMSNorm(d)
        with torch.no_grad():
            self.norm.weight.uniform_(0.5, 1.5)
        self.gate_proj = nn.Linear(d, intermediate, bias=False)
        self.up_proj = nn.Linear(d, intermediate, bias=False)
        self.down_proj = nn.Linear(intermediate, d, bias=False)
        self.act_fn = nn.SiLU()

    def forward(self, h: Tensor) -> Tensor:
        n = self.norm(h)
        return h + self.down_proj(self.act_fn(self.gate_proj(n)) * self.up_proj(n))


# ======================================================================================
# a real Hugging Face model
# ======================================================================================

class HFMLPBlock(nn.Module):
    """The MLP half of a Hugging Face Llama-family decoder layer.

    Mirrors ``LlamaDecoderLayer.forward``::

        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = residual + hidden_states
    """

    def __init__(self, decoder_layer: nn.Module) -> None:
        super().__init__()
        self.post_attention_layernorm = decoder_layer.post_attention_layernorm
        self.mlp = decoder_layer.mlp

    def forward(self, hidden_states: Tensor) -> Tensor:
        return hidden_states + self.mlp(self.post_attention_layernorm(hidden_states))


def load_hf_causal_lm(model_id: str = "HuggingFaceTB/SmolLM2-135M") -> tuple[nn.Module, Any]:
    """Load a pretrained causal LM in float32 and eval mode, plus its tokenizer."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.float32).eval()
    return model, tokenizer


def hf_llama_mlp_block(model: nn.Module, layer: int) -> HFMLPBlock:
    """Cut the MLP block of decoder layer ``layer`` out of a Llama-family model (shares weights)."""
    return HFMLPBlock(model.model.layers[layer]).eval()


def hf_mlp_block_inputs(model: nn.Module, tokenizer: Any, prompt: str, layer: int) -> Tensor:
    """The hidden states that enter layer ``layer``'s MLP block when the model reads ``prompt``.

    Captured with a forward pre-hook on ``post_attention_layernorm``; shape ``(1, T, d)``.
    """
    captured: dict[str, Tensor] = {}
    norm = model.model.layers[layer].post_attention_layernorm

    def hook(_module: nn.Module, inputs: tuple) -> None:
        captured["h"] = inputs[0].detach().clone()

    handle = norm.register_forward_pre_hook(hook)
    try:
        with torch.no_grad():
            model(**tokenizer(prompt, return_tensors="pt"))
    finally:
        handle.remove()
    return captured["h"]


# ======================================================================================
# compile passes
# ======================================================================================

class CastWrapper(nn.Module):
    """Runs ``inner`` in ``dtype``: casts the input down and the output back to float32."""

    def __init__(self, inner: nn.Module, dtype: torch.dtype) -> None:
        super().__init__()
        self.inner = inner
        self.dtype = dtype

    def forward(self, x: Tensor) -> Tensor:
        return self.inner(x.to(self.dtype)).to(torch.float32)


def to_half(model: nn.Module) -> nn.Module:
    """A 'compiler' that runs the model in float16 (like mixed-precision deployment)."""
    return CastWrapper(copy.deepcopy(model).half(), torch.float16).eval()


def round_weights(model: nn.Module, dtype: torch.dtype = torch.bfloat16) -> nn.Module:
    """A 'compiler' that rounds every floating parameter to ``dtype`` and back (weight-only quantization)."""
    out = copy.deepcopy(model).eval()
    with torch.no_grad():
        for p in out.parameters():
            if p.is_floating_point():
                p.copy_(p.to(dtype).to(p.dtype))
    return out
