"""Geospatial H3 grid, feature encoding, and Boltzmann impedance interfaces."""

from __future__ import annotations

from typing import Any

from phangrav.geo.features import (
    FeatureEncoder,
    ZScoreNormalizer,
    cyclical_time_encoding,
)
from phangrav.geo.h3_grid import HexGrid

__all__ = [
    "HexGrid",
    "ZScoreNormalizer",
    "FeatureEncoder",
    "cyclical_time_encoding",
    "compute_wind_heading_angle_psi",
    "ImpedanceGraph",
    "TacticalImpedanceBuilder",
    "PARAM_NAMES",
]


def __getattr__(name: str) -> Any:
    """Lazily expose torch-dependent impedance symbols."""
    if name in (
        "PARAM_NAMES",
        "ImpedanceGraph",
        "TacticalImpedanceBuilder",
        "compute_wind_heading_angle_psi",
    ):
        from phangrav.geo import impedance as _impedance

        return getattr(_impedance, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
