"""Core modeling phases (Bayesian gating, spatial diffusion, Neural ODE, Hawkes process)."""

from __future__ import annotations

from typing import Any

from phangrav.models.bayesian import BayesianConfidenceUpdater, GatedEventResult

__all__ = [
    "GatedEventResult",
    "BayesianConfidenceUpdater",
    "AsymmetricDiffusionConv",
    "AdaptiveAdjacencyLayer",
    "HybridSpatialEncoder",
    "LipschitzLinear",
    "LipschitzODEFunc",
    "ContinuousThreatODE",
    "TrainingDiagnostics",
    "SpatioTemporalHawkesModel",
    "HawkesTrainer",
]

_LAZY_EXPORTS: dict[str, str] = {
    "AsymmetricDiffusionConv": "phangrav.models.spatial",
    "AdaptiveAdjacencyLayer": "phangrav.models.spatial",
    "HybridSpatialEncoder": "phangrav.models.spatial",
    "LipschitzLinear": "phangrav.models.ode",
    "LipschitzODEFunc": "phangrav.models.ode",
    "ContinuousThreatODE": "phangrav.models.ode",
    "TrainingDiagnostics": "phangrav.models.hawkes",
    "SpatioTemporalHawkesModel": "phangrav.models.hawkes",
    "HawkesTrainer": "phangrav.models.hawkes",
}


def __getattr__(name: str) -> Any:
    """Lazily expose PyTorch/PyG/torchdiffeq model symbols."""
    module_name = _LAZY_EXPORTS.get(name)
    if module_name is not None:
        import importlib

        module = importlib.import_module(module_name)
        return getattr(module, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
