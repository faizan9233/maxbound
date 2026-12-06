"""Quickstart: a sound error bound between a real Hugging Face LLM block and its compiled version.

model    : the MLP block of decoder layer 3 of HuggingFaceTB/SmolLM2-135M
           (RMSNorm -> gate/up projections -> SiLU gating -> down projection -> residual).
X        : the hidden states this block receives while the LLM reads a prompt,
           +/- 0.01 in every coordinate (an L-infinity box, shape (1, T, 576)).
cl_func  : torch.compile (Inductor). Other compile passes: --compiler half | fp8_weights.

Run:
    python examples/quickstart.py
On Windows, torch.compile needs MSVC: run from an "x64 Native Tools Command Prompt for VS".
"""

from __future__ import annotations

import argparse
import logging

import torch

from maxbound import InputBox, MaxBound, analyze, sanity_check
from maxbound.zoo import hf_llama_mlp_block, hf_mlp_block_inputs, load_hf_causal_lm, round_weights, to_half

COMPILERS = {
    "torch_compile": torch.compile,
    "half": to_half,
    "fp8_weights": lambda m: round_weights(m, torch.float8_e4m3fn),
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model-id", default="HuggingFaceTB/SmolLM2-135M")
    parser.add_argument("--layer", type=int, default=3)
    parser.add_argument("--prompt", default="The quick brown fox jumps over the lazy dog.")
    parser.add_argument("--radius", type=float, default=0.01, help="L-infinity radius of X around the real hidden states")
    parser.add_argument("--compiler", choices=list(COMPILERS), default="torch_compile")
    parser.add_argument("--samples", type=int, default=200, help="samples for the empirical sanity check")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(name)s: %(message)s")

    lm, tokenizer = load_hf_causal_lm(args.model_id)
    model = hf_llama_mlp_block(lm, args.layer)
    center = hf_mlp_block_inputs(lm, tokenizer, args.prompt, args.layer)
    X = InputBox.from_center_radius(center, args.radius)
    cl_func = COMPILERS[args.compiler]

    # ---------------- the API from the task ----------------
    cl_model = cl_func(model)
    bound = MaxBound(model, cl_model, X)
    # --------------------------------------------------------

    print(f"\nSound bound: ||model(x) - cl_model(x)||_inf <= {bound:.4e} for every x in {X}\n")
    print(analyze(model, cl_model, X).summary())

    print("\nEmpirical sanity check (not part of the proof):")
    try:
        print(" ", sanity_check(model, cl_model, X, bound=bound, num_samples=args.samples))
    except Exception as exc:  # most likely: no C++ compiler for torch.compile
        print(f"  could not run cl_model ({type(exc).__name__}: {str(exc)[:200]})")
        print("  torch.compile needs a C++ toolchain; try --compiler half, or see README 'Installation'.")


if __name__ == "__main__":
    main()
