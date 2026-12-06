"""Configuration schema, defaults, loading and validation.

The configuration is a plain JSON-serializable dict. Every field is optional; missing
fields take the defaults in :data:`DEFAULT_CONFIG`. See the README for a description of
every field.
"""

from __future__ import annotations

import copy
import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .floats import FORMATS, FloatFormat

NORMS = ("linf", "l2", "l1")
PRECISIONS = ("auto", *FORMATS)
UNDERFLOW_MODES = ("gradual", "flush_to_zero")
ACCUMULATION_MODES = ("float32", "native")
OPAQUE_POLICIES = ("error", "assume_same_graph")
LOG_LEVELS = ("DEBUG", "INFO", "WARNING", "ERROR")

DEFAULT_CONFIG: dict[str, Any] = {
    # Norm of the output difference that the bound refers to.
    "norm": "linf",
    # Assumed worst-case error of the math library (tanh, sigmoid, erf, exp, rsqrt), in ULPs.
    "math_lib_ulp": 4.0,
    # Working precision of each side. "auto" = the dtype of each tensor.
    "precision": {"model": "auto", "compiled": "auto"},
    # Whether the hardware may flush subnormal numbers to zero.
    "underflow": "gradual",
    # For float16/bfloat16/tf32 arithmetic: format in which sums (matmul, conv, sum, mean)
    # accumulate. PyTorch kernels and Inductor accumulate in float32.
    "low_precision_accumulation": "float32",
    # What to do if cl_model is not an nn.Module (e.g. an ONNX Runtime/TVM callable).
    "opaque_compiled_model": "error",
    # Level of the "maxbound" logger.
    "log_level": "INFO",
}


class ConfigError(ValueError):
    """Raised when a configuration is invalid. The message names the offending field."""


@dataclass(frozen=True)
class BoundConfig:
    """Validated configuration. Build it with :meth:`from_any`."""

    norm: str = "linf"
    math_lib_ulp: float = 4.0
    model_precision: str = "auto"
    compiled_precision: str = "auto"
    underflow: str = "gradual"
    low_precision_accumulation: str = "float32"
    opaque_compiled_model: str = "error"
    log_level: str = "INFO"

    # ---------------------------------------------------------------- construction
    @classmethod
    def from_any(cls, config: BoundConfig | Mapping[str, Any] | str | Path | None) -> BoundConfig:
        """Accept ``None`` (defaults), a ``BoundConfig``, a dict, or a path to a JSON file."""
        if config is None:
            return cls()
        if isinstance(config, BoundConfig):
            return config
        if isinstance(config, (str, Path)):
            path = Path(config)
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                raise ConfigError(f"could not read config file {path}: {exc}") from exc
            return cls.from_dict(data)
        if isinstance(config, Mapping):
            return cls.from_dict(config)
        raise ConfigError(f"config must be a dict, a JSON file path, or None (got {type(config).__name__})")

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> BoundConfig:
        """Merge ``data`` over the defaults and validate every field."""
        unknown = set(data) - set(DEFAULT_CONFIG)
        if unknown:
            raise ConfigError(
                f"unknown config key(s): {sorted(unknown)}; valid keys are {sorted(DEFAULT_CONFIG)}"
            )
        merged = copy.deepcopy(DEFAULT_CONFIG)
        for key, value in data.items():
            if key == "precision":
                if not isinstance(value, Mapping):
                    raise ConfigError("config['precision'] must be a dict like {'model': 'auto', 'compiled': 'auto'}")
                bad = set(value) - {"model", "compiled"}
                if bad:
                    raise ConfigError(f"config['precision'] has unknown key(s) {sorted(bad)}; use 'model' and 'compiled'")
                merged["precision"].update(value)
            else:
                merged[key] = value

        _check_choice("norm", merged["norm"], NORMS)
        _check_choice("precision.model", merged["precision"]["model"], PRECISIONS)
        _check_choice("precision.compiled", merged["precision"]["compiled"], PRECISIONS)
        _check_choice("underflow", merged["underflow"], UNDERFLOW_MODES)
        _check_choice("low_precision_accumulation", merged["low_precision_accumulation"], ACCUMULATION_MODES)
        _check_choice("opaque_compiled_model", merged["opaque_compiled_model"], OPAQUE_POLICIES)
        _check_choice("log_level", merged["log_level"], LOG_LEVELS)

        ulp = merged["math_lib_ulp"]
        if isinstance(ulp, bool) or not isinstance(ulp, (int, float)) or not ulp >= 0.5 or ulp == float("inf"):
            # 0.5 ULP is the error of a correctly rounded function; nothing can be more accurate.
            raise ConfigError(f"config['math_lib_ulp'] must be a finite number >= 0.5 (got {ulp!r})")

        return cls(
            norm=merged["norm"],
            math_lib_ulp=float(ulp),
            model_precision=merged["precision"]["model"],
            compiled_precision=merged["precision"]["compiled"],
            underflow=merged["underflow"],
            low_precision_accumulation=merged["low_precision_accumulation"],
            opaque_compiled_model=merged["opaque_compiled_model"],
            log_level=merged["log_level"],
        )

    # ---------------------------------------------------------------- views
    def to_dict(self) -> dict[str, Any]:
        """The effective configuration, in the same nested form as :data:`DEFAULT_CONFIG`."""
        return {
            "norm": self.norm,
            "math_lib_ulp": self.math_lib_ulp,
            "precision": {"model": self.model_precision, "compiled": self.compiled_precision},
            "underflow": self.underflow,
            "low_precision_accumulation": self.low_precision_accumulation,
            "opaque_compiled_model": self.opaque_compiled_model,
            "log_level": self.log_level,
        }

    @property
    def flush_to_zero(self) -> bool:
        return self.underflow == "flush_to_zero"

    @staticmethod
    def precision_override(name: str) -> FloatFormat | None:
        """``None`` for ``"auto"``, otherwise the forced working format."""
        return None if name == "auto" else FORMATS[name]


def _check_choice(field: str, value: Any, choices: tuple[str, ...]) -> None:
    if value not in choices:
        raise ConfigError(f"config['{field}'] must be one of {list(choices)} (got {value!r})")
