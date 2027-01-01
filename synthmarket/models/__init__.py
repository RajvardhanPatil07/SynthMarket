"""Model architectures and statistical baselines used by SynthMarket."""

from importlib import import_module
from typing import Any

from .base import ModelMetadata, SyntheticModel
from .baselines import (
    BlockBootstrapModel,
    GarchParameters,
    GaussianGarchModel,
    GJRGarchModel,
    RegimeSwitchingModel,
    StationaryBootstrapModel,
    StudentGarchParameters,
    StudentTGarchModel,
)
from .neural import ConditionalDiffusionModel, KronosModel, WGANModel
from .registry import get_model, list_models, register_model


def __getattr__(name: str) -> Any:
    """Preserve architecture exports without importing torch for CPU-only use."""
    if name in {"RecurrentCritic", "RecurrentGenerator", "WGANSequential"}:
        try:
            return getattr(import_module(".wgan", __name__), name)
        except ImportError:  # optional torch dependency
            return None
    raise AttributeError(name)


__all__ = [
    "BlockBootstrapModel",
    "ConditionalDiffusionModel",
    "KronosModel",
    "WGANModel",
    "GarchParameters",
    "GaussianGarchModel",
    "GJRGarchModel",
    "RegimeSwitchingModel",
    "StationaryBootstrapModel",
    "StudentGarchParameters",
    "StudentTGarchModel",
    "ModelMetadata",
    "SyntheticModel",
    "RecurrentCritic",
    "RecurrentGenerator",
    "WGANSequential",
    "get_model",
    "list_models",
    "register_model",
]
