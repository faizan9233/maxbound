"""maxbound: sound floating-point error bounds between a model and its compiled version.

Typical use::

    from maxbound import MaxBound, InputBox

    cl_model = torch.compile(model)
    X = InputBox.from_center_radius(x0, 0.01)
    bound = MaxBound(model, cl_model, X)   # ||model(x) - cl_model(x)||_inf <= bound for all x in X
"""

from .api import MaxBound, analyze
from .config import DEFAULT_CONFIG, BoundConfig, ConfigError
from .domain import InputBox
from .graph import GraphMismatchError, UnsupportedOperationError
from .report import BoundReport
from .sanity import SanityResult, sanity_check

__version__ = "0.1.0"

__all__ = [
    "MaxBound",
    "analyze",
    "InputBox",
    "BoundConfig",
    "BoundReport",
    "ConfigError",
    "DEFAULT_CONFIG",
    "GraphMismatchError",
    "UnsupportedOperationError",
    "SanityResult",
    "sanity_check",
    "__version__",
]
