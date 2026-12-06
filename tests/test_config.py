import json

import pytest
import torch

from maxbound import DEFAULT_CONFIG, BoundConfig, ConfigError, InputBox, MaxBound


def test_defaults_roundtrip():
    cfg = BoundConfig.from_any(None)
    assert cfg.to_dict() == DEFAULT_CONFIG
    assert BoundConfig.from_dict(cfg.to_dict()) == cfg


def test_partial_override_keeps_other_defaults():
    cfg = BoundConfig.from_any({"norm": "l2", "precision": {"compiled": "float16"}})
    assert cfg.norm == "l2"
    assert cfg.compiled_precision == "float16"
    assert cfg.model_precision == "auto"
    assert cfg.math_lib_ulp == DEFAULT_CONFIG["math_lib_ulp"]


@pytest.mark.parametrize(
    "bad,field",
    [
        ({"nrm": "linf"}, "unknown config key"),
        ({"norm": "l3"}, "norm"),
        ({"math_lib_ulp": 0.1}, "math_lib_ulp"),
        ({"math_lib_ulp": "4"}, "math_lib_ulp"),
        ({"math_lib_ulp": True}, "math_lib_ulp"),
        ({"math_lib_ulp": float("inf")}, "math_lib_ulp"),
        ({"precision": "float32"}, "precision"),
        ({"precision": {"gpu": "float32"}}, "precision"),
        ({"precision": {"compiled": "fp8"}}, "precision.compiled"),
        ({"underflow": "ftz"}, "underflow"),
        ({"low_precision_accumulation": "float64"}, "low_precision_accumulation"),
        ({"opaque_compiled_model": "yes"}, "opaque_compiled_model"),
        ({"log_level": "verbose"}, "log_level"),
    ],
)
def test_invalid_values_name_the_field(bad, field):
    with pytest.raises(ConfigError, match=field.replace(".", r"\.")):
        BoundConfig.from_any(bad)


def test_rejects_non_mapping():
    with pytest.raises(ConfigError):
        BoundConfig.from_any(42)


def test_json_file(tmp_path):
    path = tmp_path / "cfg.json"
    path.write_text(json.dumps({"norm": "l1", "underflow": "flush_to_zero"}), encoding="utf-8")
    cfg = BoundConfig.from_any(str(path))
    assert cfg.norm == "l1" and cfg.flush_to_zero


def test_bad_json_file(tmp_path):
    path = tmp_path / "cfg.json"
    path.write_text("{not json", encoding="utf-8")
    with pytest.raises(ConfigError, match="could not read"):
        BoundConfig.from_any(path)


def test_maxbound_validates_config():
    model = torch.nn.Linear(2, 2).eval()
    X = InputBox(torch.zeros(1, 2), torch.ones(1, 2))
    with pytest.raises(ConfigError):
        MaxBound(model, model, X, config={"norm": "bad"})
