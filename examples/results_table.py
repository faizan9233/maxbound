"""Regenerate the results tables in the README.

For every (model, compile pass): the bound, the largest difference observed over 200
sampled inputs, and their ratio. Prints Markdown.

Run:  python examples/results_table.py          (needs torch.compile and the HF model)
"""

from __future__ import annotations

import platform
import sys
import time

import torch

from maxbound import InputBox, analyze, sanity_check
from maxbound.zoo import (
    MLP,
    BertStyleFFN,
    LlamaStyleMLPBlock,
    SmallCNN,
    hf_llama_mlp_block,
    hf_mlp_block_inputs,
    load_hf_causal_lm,
    round_weights,
    to_half,
)

SAMPLES = 200
PROMPT = "The quick brown fox jumps over the lazy dog."


def row(name: str, pass_name: str, model, cl_model, X) -> str:
    t = time.perf_counter()
    report = analyze(model, cl_model, X)
    elapsed = time.perf_counter() - t
    check = sanity_check(model, cl_model, X, bound=report.bound, num_samples=SAMPLES)
    assert check.passed, f"VIOLATION for {name}/{pass_name}: {check}"
    return (
        f"| {name} | {pass_name} | {report.bound:.2e} | {check.max_observed:.2e} | "
        f"{check.tightness:.1e} | {check.nonzero_samples}/{check.num_samples} | {elapsed:.2f} |"
    )


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")  # the table uses non-ASCII symbols (Windows consoles default to cp1252)
    header = (
        "| model | compile pass | bound (L∞) | max observed | observed/bound | samples with a difference | analysis time (s) |\n"
        "|---|---|---|---|---|---|---|"
    )
    torch.manual_seed(0)
    toy = {
        "MLP 16-64-64-64-8 (ReLU/Tanh/Sigmoid)": (MLP(), (4, 16)),
        "CNN (2 conv + linear)": (SmallCNN(), (2, 1, 12, 12)),
        "BERT-style FFN, d=32 (GELU)": (BertStyleFFN(), (3, 32)),
        "Llama-style MLP block, d=32": (LlamaStyleMLPBlock(), (1, 5, 32)),
    }
    passes = {
        "torch.compile": torch.compile,
        "float16": to_half,
        "bf16 weights": round_weights,
    }
    print(f"Machine: {platform.processor() or platform.machine()}, torch {torch.__version__}, {SAMPLES} samples per row\n")
    print("Randomly initialized models, X = random center ± 0.01\n")
    print(header)
    for name, (model, shape) in toy.items():
        model.eval()
        X = InputBox.from_center_radius(torch.randn(shape), 0.01)
        for pass_name, cl_func in passes.items():
            print(row(name, pass_name, model, cl_func(model), X))

    lm, tok = load_hf_causal_lm()
    print("\nHuggingFaceTB/SmolLM2-135M, MLP block of one decoder layer, X = real hidden states ± radius\n")
    print("| layer | radius | compile pass | bound (L∞) | max observed | observed/bound | samples with a difference | analysis time (s) | max abs hidden state |")
    print("|---|---|---|---|---|---|---|---|---|")
    hf_passes = {"torch.compile": torch.compile, "float16": to_half, "fp8 weights": lambda m: round_weights(m, torch.float8_e4m3fn)}
    for layer in (0, 3, 15, 29):
        block = hf_llama_mlp_block(lm, layer)
        h = hf_mlp_block_inputs(lm, tok, PROMPT, layer)
        for radius in (0.0, 0.01):
            X = InputBox.from_center_radius(h, radius)
            for pass_name, cl_func in hf_passes.items():
                if radius == 0.0 and pass_name != "torch.compile":
                    continue
                line = row(f"{layer}", pass_name, block, cl_func(block), X)
                cells = line.split("|")
                print("|" + cells[1] + f"| {radius} |" + "|".join(cells[2:-1]) + f"| {h.abs().max().item():.0f} |")


if __name__ == "__main__":
    main()
