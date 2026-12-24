"""All methods behind one interface. Importing this package fills the registry."""

from openset.detectors import neighbours, gaussian, depth, tails, boundary  # noqa: F401, I001 (report order)
from openset.detectors.base import Detector, NotReadyError
from openset.detectors.registry import About, Method, about, available, create, method, register

__all__ = [
    "About",
    "Detector",
    "Method",
    "NotReadyError",
    "about",
    "available",
    "create",
    "method",
    "register",
]
