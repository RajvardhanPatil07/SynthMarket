"""Model registry used by the API and research tooling."""

from __future__ import annotations

from typing import Any, Callable

from .base import ModelMetadata

_REGISTRY: dict[str, tuple[ModelMetadata, Callable[..., Any]]] = {}


def register_model(name: str, metadata: ModelMetadata, factory: Callable[..., Any]) -> None:
    """Register a named model factory."""
    key = name.strip().lower()
    if not key:
        raise ValueError("Model name must not be empty.")
    if key in _REGISTRY:
        raise ValueError(f"Model '{key}' is already registered.")
    _REGISTRY[key] = (metadata, factory)


def get_model(name: str, **kwargs: Any) -> Any:
    """Instantiate a registered model."""
    key = name.strip().lower()
    if key not in _REGISTRY:
        raise KeyError(f"Unknown model '{name}'. Available models: {', '.join(list(_REGISTRY)) or 'none'}")
    return _REGISTRY[key][1](**kwargs)


def list_models() -> list[dict[str, Any]]:
    """Return serializable metadata for all registered models."""
    return [
        {
            "name": metadata.name,
            "version": metadata.version,
            "family": metadata.family,
            "capabilities": list(metadata.capabilities),
        }
        for metadata, _ in _REGISTRY.values()
    ]


def _register_neural_backends() -> None:
    # The adapters import PyTorch or external model implementations only when
    # they are fitted/loaded, leaving the CPU registry usable on serverless hosts.
    from .neural import ConditionalDiffusionModel, KronosModel, WGANModel

    register_model("wgan-gp", WGANModel.metadata, WGANModel)
    register_model("conditional-diffusion", ConditionalDiffusionModel.metadata, ConditionalDiffusionModel)
    register_model("kronos", KronosModel.metadata, KronosModel)


def _register_statistical_baselines() -> None:
    from .baselines import (
        BlockBootstrapModel,
        GaussianGarchModel,
        GJRGarchModel,
        RegimeSwitchingModel,
        StationaryBootstrapModel,
        StudentTGarchModel,
    )

    register_model("block-bootstrap", BlockBootstrapModel.metadata, BlockBootstrapModel)
    register_model("garch", GaussianGarchModel.metadata, GaussianGarchModel)
    register_model("stationary-bootstrap", StationaryBootstrapModel.metadata, StationaryBootstrapModel)
    register_model("student-t-garch", StudentTGarchModel.metadata, StudentTGarchModel)
    register_model("gjr-garch", GJRGarchModel.metadata, GJRGarchModel)
    register_model("regime-switching", RegimeSwitchingModel.metadata, RegimeSwitchingModel)


_register_neural_backends()
_register_statistical_baselines()
