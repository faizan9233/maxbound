"""The same API on a small randomly initialized MLP (no download needed).

Run:  python examples/toy_quickstart.py
"""

from __future__ import annotations

import torch

from maxbound import InputBox, MaxBound, sanity_check
from maxbound.zoo import MLP, to_half

torch.manual_seed(0)
model = MLP(d_in=16, hidden=64, d_out=8).eval()
X = InputBox.from_center_radius(torch.randn(4, 16), 0.05)  # 4 boxes, radius 0.05

for name, cl_func in [("torch.compile", torch.compile), ("float16", to_half)]:
    cl_model = cl_func(model)
    bound = MaxBound(model, cl_model, X)
    print(f"{name:>14}: bound = {bound:.3e}")
    try:
        print(f"{'':>14}  {sanity_check(model, cl_model, X, bound=bound, num_samples=200)}")
    except Exception as exc:  # torch.compile without a C++ toolchain
        print(f"{'':>14}  (could not run the compiled model: {type(exc).__name__})")
