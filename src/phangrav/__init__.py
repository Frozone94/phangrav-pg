"""PhanGrav - PG: Spatiotemporal forecasting & Counter-UAS prescriptive allocation."""

from __future__ import annotations

from typing import Any

from phangrav.config import (
    AllocationConfig,
    BayesianConfig,
    FeatureFlags,
    ModelConfig,
    PipelineConfig,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "AllocationConfig",
    "BayesianConfig",
    "FeatureFlags",
    "ModelConfig",
    "PipelineConfig",
    "PhanGravPipeline",
    "PipelineOutput",
]


def __getattr__(name: str) -> Any:
    """Lazily expose heavy torch-dependent pipeline symbols at the package root."""
    if name in ("PhanGravPipeline", "PipelineOutput"):
        from phangrav import pipeline as _pipeline

        return getattr(_pipeline, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
