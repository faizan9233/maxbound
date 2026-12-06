import pytest
import torch

from maxbound import InputBox


def test_from_center_radius():
    box = InputBox.from_center_radius(torch.tensor([[1.0, -2.0]]), 0.5)
    assert torch.equal(box.lower, torch.tensor([[0.5, -2.5]]))
    assert torch.equal(box.upper, torch.tensor([[1.5, -1.5]]))
    assert box.shape == (1, 2) and box.dtype == torch.float32
    assert box.max_radius == pytest.approx(0.5)


@pytest.mark.parametrize(
    "lower,upper,exc",
    [
        (torch.zeros(2), torch.zeros(3), ValueError),  # shape
        (torch.ones(2), torch.zeros(2), ValueError),  # lower > upper
        (torch.tensor([0.0, float("nan")]), torch.ones(2), ValueError),  # not finite
        (torch.zeros(2, dtype=torch.int64), torch.ones(2, dtype=torch.int64), TypeError),  # dtype
        (torch.zeros(2), torch.ones(2, dtype=torch.float64), TypeError),  # mixed dtypes
        (torch.zeros(0), torch.zeros(0), ValueError),  # empty
    ],
)
def test_invalid_boxes(lower, upper, exc):
    with pytest.raises(exc):
        InputBox(lower, upper)


def test_negative_radius():
    with pytest.raises(ValueError):
        InputBox.from_center_radius(torch.zeros(2), -1.0)


def test_from_any_spellings():
    lo, hi = torch.zeros(3), torch.ones(3)
    for X in [(lo, hi), [lo, hi], {"lower": lo, "upper": hi}, {"center": lo + 0.5, "radius": 0.5}, InputBox(lo, hi)]:
        box = InputBox.from_any(X)
        assert torch.equal(box.lower, lo) and torch.equal(box.upper, hi)
    with pytest.raises(ValueError):
        InputBox.from_any({"low": lo})
    with pytest.raises(TypeError):
        InputBox.from_any(lo)


def test_samples_stay_inside_and_hit_extremes():
    box = InputBox.from_center_radius(torch.randn(2, 5), torch.rand(2, 5))
    samples = list(box.sample(50, torch.Generator().manual_seed(0)))
    assert len(samples) == 50
    assert all(box.contains(x) for x in samples)
    assert torch.equal(samples[1], box.lower) and torch.equal(samples[2], box.upper)
    assert len(list(box.sample(2))) == 2
