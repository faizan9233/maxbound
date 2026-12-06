# maxbound: a sound error bound between a model and its compiled version

`maxbound` computes a number `bound` such that, for **every** input `x` in a box `X`,

```
‖ model(x) − cl_model(x) ‖∞  ≤  bound
```

where `cl_model = cl_func(model)` is the compiled model (for example `torch.compile(model)`).
The bound comes from **abstract interpretation with a floating-point error domain**, not from
sampling, and it holds under assumptions listed in [Assumptions](#assumptions).
Sampling is used only as a sanity check.

It runs end-to-end on a real Hugging Face LLM: one decoder layer's MLP block of
`HuggingFaceTB/SmolLM2-135M` (RMSNorm → gated SiLU MLP → residual), compiled with
`torch.compile`, on a box around real hidden states. The analysis takes 0.1–0.3 s on a laptop CPU.

---

## Contents

1. [Installation](#installation)
2. [Usage](#usage)
3. [Method](#method): technique, norm, input domain, transfer rules, soundness argument
4. [Assumptions](#assumptions) and why they hold for `torch.compile`
5. [Scope and limitations](#scope-and-limitations)
6. [Results](#results)
7. [Tests](#tests)
8. [Configuration reference](#configuration-reference)
9. [Code layout](#code-layout)
10. [References](#references)

---

## Installation

```bash
git clone <this repo> && cd maxbound
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e ".[dev]"      # package + transformers (for the HF example) + pytest
```

Dependencies are pinned in `pyproject.toml` (`torch==2.15.0`, `numpy==2.5.5`; extras
`transformers==5.26.0`, `pytest==9.2.0`). Tested with Python 3.14 on Windows 11 (CPU).

`torch.compile` (the Inductor backend) needs a C++ compiler at run time. Linux needs `g++`.
On Windows, run from an **"x64 Native Tools Command Prompt for VS 2022"**, or call
`vcvars64.bat` first. The analysis itself never runs the compiled code and needs no compiler.
Only the empirical sanity check and the `compile`-marked tests do.

## Usage

The snippet from the task, on a real Hugging Face model:

```python
import torch
from maxbound import MaxBound, InputBox
from maxbound.zoo import load_hf_causal_lm, hf_llama_mlp_block, hf_mlp_block_inputs

lm, tok = load_hf_causal_lm("HuggingFaceTB/SmolLM2-135M")
model = hf_llama_mlp_block(lm, layer=3)          # the MLP block of decoder layer 3 (shares weights)
x0 = hf_mlp_block_inputs(lm, tok, "The quick brown fox jumps over the lazy dog.", layer=3)
X = InputBox.from_center_radius(x0, 0.01)        # every hidden state ± 0.01, shape (1, T, 576)

cl_func = torch.compile
cl_model = cl_func(model)
bound = MaxBound(model, cl_model, X)             # 2.01e-01 on this prompt
```

Runnable versions:

| script | what it does |
|---|---|
| `python examples/quickstart.py` | the snippet above, plus the per-operation report and a 200-sample sanity check. `--compiler half` or `--compiler fp8_weights` select other compile passes; `--layer` and `--radius` are also options. |
| `python examples/toy_quickstart.py` | the same API on a small random MLP; nothing to download |
| `python examples/results_table.py` | regenerates the tables in [Results](#results) |

The rest of the API:

```python
from maxbound import analyze, sanity_check

report = analyze(model, cl_model, X, config={"norm": "l2"})   # full BoundReport
print(report.summary())            # bound, the two sides' contributions, a per-operation table
report.elementwise                 # per-output-element bound, shape of the model output
report.assumptions, report.problems, report.to_dict()

check = sanity_check(model, cl_model, X, bound=report.bound, num_samples=200)
print(check)   # [PASS] max observed difference 7.6e-06 <= bound 2.0e-01 ...
```

`X` may be an `InputBox`, a `(lower, upper)` pair, or a dict with `lower`/`upper` or
`center`/`radius`. `config` is an optional dict or JSON file path (see the
[reference](#configuration-reference)). `MaxBound` returns `inf` when it cannot prove a
finite bound, for example when float16 could overflow. `analyze(...).problems` says why.

---

## Method

### Why the naive "difference network" fails

The obvious formal approach is to build `D(x) = model(x) − cl_model(x)` and give it to an
interval or CROWN verifier. In **real arithmetic** `torch.compile` does not change the function:
both sides compute the same `f`. `D` is therefore identically 0, and a real-arithmetic verifier
would certify a bound of 0. The actual discrepancy comes entirely from **floating-point
rounding**. Compiled code fuses operations, reorders and tiles reductions, uses FMA, and calls
different vectorized math functions, so it rounds differently. A sound method must therefore
model floating-point execution itself.

### The technique: abstract interpretation with an interval × error domain

Let `f` be the model's function in exact real arithmetic, using the model's own float32 weights
as real numbers. By the triangle inequality, for every `x ∈ X`:

```
|model(x) − cl_model(x)|  ≤  |model(x) − f(x)|  +  |cl_model(x) − f(x)|       (elementwise)
                              └── model side ──┘    └── compiled side ──┘
```

Each side is a floating-point implementation of the same computation graph, with possibly
different parameters and precision. The analysis traces the model with `torch.fx` and
propagates one abstract value per tensor through the graph:

| component | meaning (per element) |
|---|---|
| `[lo, hi]` | encloses the **exact** value `z(x)` for all `x ∈ X` (interval bound propagation) |
| `dev`      | bounds `|ẑ(x) − z(x)|`, the distance between this side's floating-point value `ẑ` and the exact one |

The result is `bound = norm(dev_model + dev_compiled)` over the output.

This is abstract interpretation (Cousot & Cousot, 1977) over a product of the interval domain
and a non-negative error-magnitude domain. The same idea underlies floating-point static
analyzers (Miné, 2004). The interval part is ordinary interval bound propagation
(Gowal et al., 2018). The new part is the `dev` component and its transfer rules. Interval
looseness only enters `dev` through magnitudes multiplied by about `n·u`, so plain intervals are
precise enough here. CROWN-style relaxations would tighten `[lo, hi]` but barely change `dev`.

### Norm

The default is **L∞ over the whole output tensor**. `config["norm"]` can be `"l2"` or `"l1"`.
Because `|d_i| ≤ dev_i` holds for every element, any norm of the elementwise bound bounds that
norm of the difference.

### Input domain `X`

`X = {x : lower ≤ x ≤ upper}`, elementwise. `lower` and `upper` are tensors with the exact
shape and dtype of the model input, batch dimension included. `InputBox.from_center_radius(c, r)`
is the L∞ ball. `X` is exactly the set described by the two stored tensors, so no rounding is
involved in defining it. Inputs are fed in `X`'s dtype, so both sides start with `dev = 0`.

### Transfer rules

Notation, per element:

- `a ∈ [lo, hi]` is the exact input and `m = max(|lo|, |hi|)`.
- `â` is the implemented input, with `|â − a| ≤ d`, and `M = m + d ≥ |â|`.
- `u` is the unit roundoff (2⁻²⁴ for float32), `η` is the underflow error, and `γₖ = k·u/(1 − k·u)`.
- Hats mark the compiled side's parameters.

| operation | exact interval | deviation bound `dev_out` |
|---|---|---|
| `W a + b` (Linear, Conv2d, `n` inputs) | IBP with the model's `W, b` | `\|Ŵ\| d + \|Ŵ − W\| m + \|b̂ − b\| + γₖ(\|Ŵ\| M + \|b̂\|) + η-term`, `k = n+1` |
| `a ± c`, `a · c` | interval sum / product | `d_a + d_c + u(M_a + M_c)`; `m_a d_c + m_c d_a + d_a d_c + u M_a M_c` |
| `a²`, `a / const` | exact image | `d(2m + d) + u M²`; `d/\|c\| + γ₂ M/\|c\|` |
| `sum`, `mean` over `n` | exact (linear) | `Σd` (or mean) `+ γₖ Σ M`, `k = n−1` (sum) or `n+1` (mean) |
| `rsqrt(a)`, `a ≥ α > 0` | `[hi^-½, lo^-½]` | `½ α^-3/2 d + (2k_ulp+2) u α^-½` |
| activation `φ` (ReLU, GELU, SiLU, Tanh, Sigmoid) | `φ([lo, hi])`, using known minima | `L·d + ε_φ`, where `L ≥ sup\|φ'\|` on `[lo−d, hi+d]` and `ε_φ` is the library error |
| cast to a coarser dtype | unchanged | `d + u_target · M` |
| reshape, permute, flatten, … | applied to `lo`, `hi`, `dev` | unchanged |

Every rule has the same shape: `dev_out` is the input deviation amplified by the operation, plus
any parameter difference, plus the new rounding error. RMSNorm is not special-cased. It is
traced into `pow`, `mean`, `add`, `rsqrt` and `mul` and handled by the rules above.

### Why the bound is sound

**Invariant.** For every node and every `x ∈ X`: the exact value lies in `[lo, hi]`, and each
side's floating-point value lies within `dev` of it. The input satisfies this trivially
(`dev = 0`). Each rule preserves it, so by induction it holds at the output. The triangle
inequality then gives the bound. The rules rely on four facts:

1. **Reductions, in any order.** For `s = b + Σⱼ wⱼxⱼ` evaluated in *any* order, blocking or
   split-K, with or without FMA, `|fl(s) − s| ≤ γₖ(|b| + Σ|wⱼ||xⱼ|)` with `k = n + 1`
   (Higham 2002, §3.1 and Lemma 3.1). Each term passes through at most `k` roundings on its
   path through the summation tree. Applied to the implemented operands `ŵ, x̂`, and using
   `ŵx̂ − wx = ŵ(x̂ − x) + (ŵ − w)x`, this gives the Linear rule. Reordering a reduction, which
   is what compilers actually do, is therefore covered rather than assumed away.
2. **Single operations.** IEEE-754 round-to-nearest gives `fl(a ∘ b) = (a ∘ b)(1 + δ) + η`
   with `|δ| ≤ u`. `η` is half the smallest subnormal under gradual underflow, or the smallest
   normal number under flush-to-zero. For float16/bfloat16 tensors PyTorch computes in float32
   and rounds again, so `u` becomes `u + u₃₂(1 + u)`.
3. **Activations** (mean value theorem). `φ̂(â) − φ(a) = [φ̂(â) − φ(â)] + [φ(â) − φ(a)]`. The
   first bracket is the library error `ε_φ`. The second is at most `L·d`, with `L` a sound bound
   on `|φ'|` over `[lo − d, hi + d]`: `|φ'|` is evaluated at both endpoints and at every zero of
   `φ''` inside the interval (e.g. `±√2` for GELU, `±2.3994` for SiLU), with padding.
4. **The analyzer's own arithmetic.** The analysis runs in float64, so its own rounding must
   not break soundness, the failure mode Jia & Rinard (2021) exploit in verifiers. Every
   interval endpoint is pushed outward by its float64 error plus a relative margin of 2⁻⁵⁰.
   Every non-negative error bound is multiplied by 1 + 2⁻³⁰, which covers up to 2²⁰ float64
   operations per element. Activation values are computed with cancellation-free formulas, for
   example `1 + tanh z = 2σ(2z)`; a test caught the naive formula producing an unsound image.

**GELU library error.** The implementation computes `½t(1 + erf(t/√2))`. Write `k` for the
assumed ULP error of `erf`. Two roundings form `t/√2`; the derivative of `erf` times that
rounding contributes at most `γ₂`; `erf` itself is off by at most `2ku` in absolute terms since
`|erf| ≤ 1`; `1 + ·` and the final product add one rounding each. Together:
`|ĝ(t) − gelu(t)| ≤ (k + 3)·u·|t|` to first order. The `erfc` form `½t·erfc(−t/√2)` gives
`(2k + 2)u|t|`, and the tanh approximation gives about `(k + 4.5)u|t|`. The rule
`ε = (2k + 4)·u·|t|` covers all three. The error is proportional to `|t|` rather than to
`|gelu(t)|` because `1 + erf` cancels for `t ≪ 0`, where the relative error is unbounded; the
measurements below confirm this.

---

## Assumptions

`bound` is sound if all of the following hold. `report.assumptions` lists them with the values
used in that run.

| # | assumption | why it holds for `torch.compile` (Inductor) |
|---|---|---|
| A1 | **Same graph.** `cl_model` evaluates the model's operator graph, possibly with different parameter values and dtypes, plus casts. | Checked, not assumed. `OptimizedModule._orig_mod` is traced. For any other `nn.Module`, both graphs are traced and aligned: the operations must match one-to-one in kind, shape and wiring. |
| A2 | **Compiler freedom is limited to** reordering, blocking, split-K or FMA inside a reduction, and fusion that skips intermediate roundings. **No algebraic rewrites across operations** (fast-math reassociation, folding normalization into weights). | Inductor's C++ backend passes `-fno-unsafe-math-optimizations` unless `torch._inductor.config.cpp.enable_unsafe_math_opt_flag` is set. MSVC uses no fast-math flags. Higher precision for intermediates only lowers error. |
| A3 | **IEEE arithmetic.** `+ − × ÷ sqrt` round to nearest in the working format. Gradual underflow by default; `config["underflow"] = "flush_to_zero"` covers FTZ/DAZ. | Standard on x86-64 and CUDA cores. TF32 matmuls (off by default for float32 matmul) can be modeled with `precision.compiled = "tf32"`. |
| A4 | **Math library accuracy.** tanh, sigmoid, SiLU and rsqrt are accurate to `math_lib_ulp` = 4 ULPs (relative error ≤ 10u). GELU is accurate to 12u·\|t\|. | Not provable from IEEE, which leaves transcendental functions unspecified. Measured over 3.8M float32 inputs; see the table below and `tests/test_activations.py`. |
| A5 | **Inputs** are tensors of `X`'s dtype inside the box. | The caller's responsibility. `sanity_check` samples only inside `X`. |

Worst error measured over 3.8M float32 points, in units of u = 2⁻²⁴, against float64
references (PyTorch 2.15 CPU):

| function | eager | `torch.compile` | assumed (default) |
|---|---|---|---|
| tanh (relative) | 1.0 | 2.0 | 10 |
| sigmoid (relative) | 2.5 | 2.5 | 10 |
| SiLU (relative) | 2.9 | 2.9 | 10 |
| rsqrt (relative) | 1.5 | 1.5 | 10 |
| GELU, erf form (per \|t\|) | 4.6 | 4.8 | 12 |
| GELU, tanh form (per \|t\|) | 1.9 | 1.9 | 12 |

One finding behind A4: on its own, compiled `erf` has absolute error up to about 9u and flushes
tiny results to zero. The analysis therefore never assumes relative accuracy for `erf`, and
every library call gets an absolute floor of 2⁻¹²⁶.

What happens when an assumption is violated is tested too. If a "compiler" secretly adds
`1e-3` to the output and is declared to compute the same graph, `sanity_check` reports a
violation (`tests/test_end_to_end.py::test_sanity_check_catches_a_lying_compiler`).

---

## Scope and limitations

**Supported operations:** `nn.Linear`/`F.linear`, `nn.Conv2d`/`F.conv2d` (zero padding, any
stride, dilation or groups), ReLU, GELU (exact and tanh), Tanh, Sigmoid, SiLU, `+`, `−`, `*`,
division by a constant, `x**2`, `sum`, `mean`, `rsqrt`, dtype casts, reshape-like operations,
Dropout/Identity in eval mode, and stored parameters (RMSNorm weights). Anything else raises
`UnsupportedOperationError` naming the node. This covers MLPs, CNNs without BatchNorm, BERT
feed-forward blocks, and the MLP half of Llama/Qwen/Mistral/SmolLM decoder layers.

**Out of scope, deliberately:**

- **LayerNorm, softmax and attention.** Their compiled kernels change the *algorithm*, not just
  the summation order. Inductor computes LayerNorm statistics with Welford's online algorithm.
  CPU and GPU SDPA kernels use online softmax with running rescaling. The any-order summation
  lemma does not cover these, and a sound bound needs an algorithm-specific error analysis.
  Rather than assume one, the tool refuses these operations. RMSNorm is supported because it is
  a plain sum of squares.
- **Algebraic compiler rewrites** such as fast-math or BatchNorm folding (violate A2), and
  data-dependent control flow (cannot be traced).
- **Whole LLMs.** Attention is excluded, so the analysis targets a slice: one decoder layer's
  MLP block. The task explicitly allows this.

**Tightness.** The bound is a *worst case* over every legal rounding. In the
[Results](#results) it is between about 4× and 10⁵× larger than the largest difference observed
in sampling, and usually 10²–10⁵×. There are two reasons. First, worst-case reduction error grows like `n·u`, while real rounding errors
partially cancel and grow like `√n·u` (Higham & Mary, 2019). Second, `|W|·d` assumes every
input error has the sign that hurts most. Both are inherent to a sound worst-case guarantee
rather than artifacts of this implementation. For a single linear layer with independent input
errors, `|W|·d` is exactly the worst case. Possible extensions: probabilistic bounds (√n
scaling, holding with a stated probability rather than always); symbolic (affine-arithmetic)
error terms, to keep correlations through shared inputs such as RMSNorm feeding both the gate
and the up projection; and knowledge of the exact kernels used.

**Large boxes.** Intervals widen with the radius of `X`. RMSNorm loses the correlation between
`x` and `rsqrt(mean(x²))`, so very wide boxes give loose bounds. An rsqrt input that could
reach 0 gives `inf`, which is sound and reported in `problems`.

**float16 and fan-in.** With `low_precision_accumulation = "native"` (every addition rounds to
float16), `γₙ` becomes infinite for `n ≥ 2048`. The default `"float32"` matches what PyTorch and
Inductor actually do.

**Application.** For a classifier head, if the top-1 logit margin at every `x ∈ X` exceeds
`2 × bound` in L∞, compilation provably cannot change the predicted class anywhere in `X`.

---

## Results

`python examples/results_table.py`. Each row is one `MaxBound` call followed by a 200-sample
sanity check: the center, both extreme corners, random corners and uniform points. Run on
Windows 11 with an Intel i7-7700HQ CPU, PyTorch 2.15.0 CPU and Inductor with MSVC 14.44.
**No row violated its bound.**

**Randomly initialized models** (seeded), `X` = random center ± 0.01:

| model | compile pass | bound (L∞) | max observed | observed/bound | samples with a difference | analysis time (s) |
|---|---|---|---|---|---|---|
| MLP 16-64-64-64-8 (ReLU/Tanh/Sigmoid) | torch.compile | 8.81e-05 | 5.96e-08 | 6.8e-04 | 44/200 | 0.01 |
| MLP 16-64-64-64-8 (ReLU/Tanh/Sigmoid) | float16 | 5.80e-02 | 3.64e-04 | 6.3e-03 | 200/200 | 0.01 |
| MLP 16-64-64-64-8 (ReLU/Tanh/Sigmoid) | bf16 weights | 2.75e-02 | 7.48e-04 | 2.7e-02 | 200/200 | 0.02 |
| CNN (2 conv + linear) | torch.compile | 6.51e-05 | 7.45e-08 | 1.1e-03 | 200/200 | 0.04 |
| CNN (2 conv + linear) | float16 | 2.57e-02 | 1.90e-04 | 7.4e-03 | 200/200 | 0.02 |
| CNN (2 conv + linear) | bf16 weights | 2.07e-02 | 6.43e-04 | 3.1e-02 | 200/200 | 0.06 |
| BERT-style FFN, d=32 (GELU) | torch.compile | 6.06e-05 | 2.38e-07 | 3.9e-03 | 200/200 | 0.01 |
| BERT-style FFN, d=32 (GELU) | float16 | 3.94e-02 | 1.95e-03 | 5.0e-02 | 200/200 | 0.02 |
| BERT-style FFN, d=32 (GELU) | bf16 weights | 1.45e-02 | 1.22e-03 | 8.4e-02 | 200/200 | 0.02 |
| Llama-style MLP block, d=32 | torch.compile | 4.76e-05 | 0.00e+00 | 0.0e+00 | 0/200 | 0.03 |
| Llama-style MLP block, d=32 | float16 | 2.81e-02 | 2.07e-03 | 7.4e-02 | 200/200 | 0.02 |
| Llama-style MLP block, d=32 | bf16 weights | 1.75e-02 | 1.11e-03 | 6.3e-02 | 200/200 | 0.04 |

**Real Hugging Face LLM**: `HuggingFaceTB/SmolLM2-135M`, MLP block of decoder layer *L*, with
`X` = the hidden states of a 10-token prompt ± radius (shape `(1, 10, 576)`). Radius 0 means `X`
is a single point: the bound is still nonzero because rounding error remains.

| layer | radius | compile pass | bound (L∞) | max observed | observed/bound | samples with a difference | analysis time (s) | max abs hidden state |
|---|---|---|---|---|---|---|---|---|
| 0 | 0.0 | torch.compile | 2.01e-01 | 5.72e-06 | 2.9e-05 | 200/200 | 0.17 | 3 |
| 0 | 0.01 | torch.compile | 1.27e+00 | 1.53e-05 | 1.2e-05 | 195/200 | 0.14 | 3 |
| 0 | 0.01 | float16 | 4.30e+01 | 3.00e-02 | 7.0e-04 | 200/200 | 0.20 | 3 |
| 0 | 0.01 | fp8 weights | 4.94e+02 | 1.32e+00 | 2.7e-03 | 200/200 | 0.26 | 3 |
| 3 | 0.0 | torch.compile | 1.74e-01 | 7.63e-06 | 4.4e-05 | 200/200 | 0.14 | 701 |
| 3 | 0.01 | torch.compile | 2.01e-01 | 7.63e-06 | 3.8e-05 | 189/200 | 0.15 | 701 |
| 3 | 0.01 | float16 | 7.19e+00 | 2.29e-01 | 3.2e-02 | 200/200 | 0.19 | 701 |
| 3 | 0.01 | fp8 weights | 1.30e+02 | 2.36e-01 | 1.8e-03 | 200/200 | 0.13 | 701 |
| 15 | 0.0 | torch.compile | 3.29e-01 | 3.81e-06 | 1.2e-05 | 200/200 | 0.17 | 19228 |
| 15 | 0.01 | torch.compile | 3.53e-01 | 1.53e-05 | 4.3e-05 | 178/200 | 0.13 | 19228 |
| 15 | 0.01 | float16 | 1.90e+01 | 5.03e+00 | 2.7e-01 | 200/200 | 0.29 | 19228 |
| 15 | 0.01 | fp8 weights | 2.27e+02 | 9.78e-01 | 4.3e-03 | 200/200 | 0.16 | 19228 |
| 29 | 0.0 | torch.compile | 2.97e+00 | 6.10e-05 | 2.1e-05 | 200/200 | 0.18 | 3207 |
| 29 | 0.01 | torch.compile | 2.98e+00 | 1.71e-03 | 5.7e-04 | 197/200 | 0.14 | 3207 |
| 29 | 0.01 | float16 | 1.09e+02 | 5.46e-01 | 5.0e-03 | 200/200 | 0.17 | 3207 |
| 29 | 0.01 | fp8 weights | 1.22e+03 | 3.65e+01 | 3.0e-02 | 200/200 | 0.12 | 3207 |

Notes:

- With `torch.compile`, the observed differences are a few float32 ULPs of the output
  (6e-8 to 2e-7 on the toy models). For the small Llama-style block, compiled and eager outputs
  happened to be bitwise identical on this machine (0/200). The bound still has to cover every
  implementation the assumptions allow, for example the same compiled code on another CPU or
  BLAS library.
- The ratio of observed difference to bound ranges from 10⁻⁵ to 0.27. It is largest for the
  float16 pass on layer 15, where the hidden states contain "massive activations" up to about
  19,000. There the rounding of large values dominates and the worst case is nearly reached.
  HF's RMSNorm upcasts to float32 before squaring, which the analysis follows through the
  `.to()` casts. Without that upcast, float16 would overflow, and the tool would return `inf`.
- Larger hidden states give larger bounds; the per-operation table from `report.summary()`
  shows the RMSNorm sum of squares and `down_proj` dominating. Layer 0 has small activations, so
  `rsqrt(mean(x²))` is more sensitive and the radius-0.01 box costs more there.
- SmolLM2's checkpoint is stored in bfloat16, so rounding its weights to bfloat16 is a no-op and
  the observed difference is exactly 0 (`test_hf_checkpoint_is_bfloat16_exact`). The tables
  therefore use float8 (e4m3) weight rounding as the quantization-style "compiler" for that
  model.

---

## Tests

```bash
pytest                  # 125 tests; compile-marked tests skip without a C++ compiler
pytest -m "not hf"      # skip the tests that use the pretrained SmolLM2 model
```

| file | what it checks |
|---|---|
| `test_hand_cases.py` | **Hand-derived cases.** `x₁ + x₂` on `[0,1]²` gives exactly `4γ₂`. A provably inactive ReLU gives exactly `0`. Weight 1 vs 1.5 on `[0,2]` gives `1.0`. A float16 cast gives `2⁻¹¹`. Possible float16 overflow gives `inf`. rsqrt near 0 gives `inf`. |
| `test_transfer.py` | Rule soundness against **simulated compilers**: dot products and means in float32/float16 under random, reversed and pairwise summation orders and both `mean` implementations, compared with float64. Also PyTorch's own RMSNorm and float16 matmul kernels. |
| `test_activations.py` | Interval images and Lipschitz bounds on dense grids. Critical points are zeros of `φ''`. Minima and brackets. The library-error model covers PyTorch's eager and compiled float32 kernels on 0.8M points. |
| `test_end_to_end.py` | **Empirical sanity check** (sampling never exceeds the bound) for 5 architectures × {identical, float16, bf16 weights, `torch.compile`} and the real SmolLM2 block × {`torch.compile`, float16, fp8 weights}. Also: monotonicity in the radius, consistency across norms, the opaque-callable policy, a lying compiler being caught, FTZ being more conservative, and the report contents. |
| `test_graph.py` | Clear errors for unsupported operations (LayerNorm, softmax, activation×activation matmul, division by a tensor, `x³`, reused in-place ReLU, untraceable control flow), training-mode Dropout, mismatched or rewired graphs, `torch.compile` unwrapping, and functional layers. |
| `test_config.py`, `test_domain.py`, `test_floats.py` | Config validation (every field, with messages naming it). Box validation and sampling. Format constants against `torch.finfo`. Higham's `γₙ` lemma. |

---

## Configuration reference

`config` is a JSON-serializable dict. Every field is optional, and invalid values raise
`ConfigError` naming the field.

| field | default | values | meaning |
|---|---|---|---|
| `norm` | `"linf"` | `linf`, `l2`, `l1` | norm of `model(x) − cl_model(x)` over the whole output tensor |
| `math_lib_ulp` | `4.0` | number ≥ 0.5 | assumed worst-case error of tanh, sigmoid, erf, exp and rsqrt, in ULPs (A4) |
| `precision.model`, `precision.compiled` | `"auto"` | `auto`, `float64`, `float32`, `tf32`, `bfloat16`, `float16` | working precision of each side. `auto` uses each tensor's dtype. Anything else forces that rounding for every arithmetic operation, e.g. `tf32` for TF32 matmuls, or the precision of an opaque `cl_model`. |
| `underflow` | `"gradual"` | `gradual`, `flush_to_zero` | IEEE gradual underflow, or FTZ/DAZ hardware modes |
| `low_precision_accumulation` | `"float32"` | `float32`, `native` | for 16-bit formats, whether sums accumulate in float32 (what PyTorch and Inductor do) or round to 16 bits after every addition |
| `opaque_compiled_model` | `"error"` | `error`, `assume_same_graph` | what to do when `cl_model` is not an `nn.Module`, e.g. an ONNX Runtime or TVM callable. `assume_same_graph` analyzes the model's graph at `precision.compiled` and records this in `report.assumptions`. |
| `log_level` | `"INFO"` | `DEBUG`, `INFO`, `WARNING`, `ERROR` | level of the `maxbound` logger |

---

## Code layout

```
src/maxbound/
├── api.py          MaxBound() and analyze(): the public entry points
├── analyzer.py     the abstract interpreter: trace, align, propagate both sides, combine
├── graph.py        torch.fx tracing → canonical OpGraph; alignment of model vs compiled graph
├── transfer.py     one transfer rule per operation (the formulas in the table above)
├── activations.py  per-activation facts: interval image, Lipschitz bound, library-error model
├── values.py       AbstractValue (lo, hi, dev, dtype) and the per-side context
├── floats.py       IEEE formats, γₙ, outward rounding of the analysis itself
├── domain.py       InputBox (the input domain X) and its sampler
├── config.py       config schema, defaults, validation
├── report.py       BoundReport and norms
├── sanity.py       the empirical sanity check
└── zoo.py          reference models, compile passes, Hugging Face slice helpers
```

How to extend it:

- **New operation:** add a canonical kind in `graph.py` (mapping from fx) and a rule in
  `transfer.py` that keeps the invariant. Add a simulated-implementation test in `test_transfer.py`.
- **New activation:** subclass `Activation` with `f`, `df`, the zeros of `f''`, the minimum if
  non-monotone, and an error model. The grid tests apply automatically.
- **New model:** nothing to change, as long as its operations are supported.

---

## References

- N. J. Higham. *Accuracy and Stability of Numerical Algorithms*, 2nd ed. SIAM, 2002. Ch. 3: γₙ and inner-product error bounds.
- N. J. Higham and T. Mary. A New Approach to Probabilistic Rounding Error Analysis. *SIAM J. Sci. Comput.* 41(5), 2019.
- P. Cousot and R. Cousot. Abstract Interpretation: A Unified Lattice Model for Static Analysis of Programs. POPL 1977.
- A. Miné. Relational Abstract Domains for the Detection of Floating-Point Run-Time Errors. ESOP 2004.
- S. Gowal et al. On the Effectiveness of Interval Bound Propagation for Training Verifiably Robust Models. arXiv:1810.12715, 2018.
- K. Jia and M. Rinard. Exploiting Verified Neural Networks via Floating Point Numerical Error. SAS 2021 (arXiv:2003.03021).
- IEEE 754-2019, *Standard for Floating-Point Arithmetic*.
