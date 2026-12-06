import math

import pytest
import torch

from maxbound.floats import FORMATS, format_of, gamma, outward, represents_exactly


@pytest.mark.parametrize(
    "dtype,name",
    [(torch.float64, "float64"), (torch.float32, "float32"), (torch.float16, "float16"), (torch.bfloat16, "bfloat16")],
)
def test_formats_match_torch(dtype, name):
    fi = torch.finfo(dtype)
    fmt = FORMATS[name]
    assert format_of(dtype) is fmt
    assert fmt.unit_roundoff == fi.eps / 2
    assert fmt.max_finite == fi.max
    assert fmt.min_normal == fi.tiny
    smallest = torch.nextafter(torch.zeros((), dtype=dtype), torch.ones((), dtype=dtype)).item()
    assert fmt.min_subnormal == smallest


def test_format_of_rejects_non_float():
    with pytest.raises(TypeError):
        format_of(torch.int32)


def test_gamma_values():
    u = 2.0**-24
    assert gamma(0, u) == 0.0
    assert gamma(1, u) == pytest.approx(u / (1 - u), rel=1e-15)
    assert gamma(10, u) < gamma(11, u)
    assert gamma(2**24, u) == math.inf  # n*u >= 1: no bound


def test_gamma_bounds_products_of_roundings():
    """Lemma 3.1 (Higham): |prod(1+d_i) - 1| <= gamma_n for |d_i| <= u (checked with a large u)."""
    torch.manual_seed(0)
    u = 2.0**-8
    for n in (1, 5, 50, 100):
        d = (torch.rand(1000, n, dtype=torch.float64) * 2 - 1) * u
        d[0] = u  # the extreme case
        err = ((1 + d).prod(dim=1) - 1).abs().max().item()
        assert err <= gamma(n, u)


def test_represents_exactly():
    f = FORMATS
    assert represents_exactly(f["float16"], f["float32"])
    assert represents_exactly(f["bfloat16"], f["float32"])
    assert not represents_exactly(f["float32"], f["float16"])
    assert not represents_exactly(f["bfloat16"], f["float16"])  # range
    assert not represents_exactly(f["float16"], f["bfloat16"])  # precision


def test_outward_strictly_widens():
    lo = torch.tensor([-1.0, 0.0, 3.0, -1e300], dtype=torch.float64)
    hi = torch.tensor([1.0, 0.0, 4.0, 1e300], dtype=torch.float64)
    lo2, hi2 = outward(lo, hi, 0.0)
    assert (lo2 < lo).all() and (hi2 > hi).all()
    lo3, hi3 = outward(lo, hi, torch.full_like(lo, 0.5))
    assert (lo3 <= lo - 0.5).all() and (hi3 >= hi + 0.5).all()
