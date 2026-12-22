"""Decoupled data adapter interfaces, schemas, and synthetic generator."""

from __future__ import annotations

from typing import Any

from phangrav.adapters.base import BaseAdapter
from phangrav.adapters.schemas import (
    DroneClass,
    DroneProfile,
    EventRecord,
    LandCoverClass,
    ScenarioBundle,
    StaticCellLayer,
    StaticLayer,
    TelemetryModality,
    TelemetryPing,
    WeatherCellState,
    WeatherGrid,
)

__all__ = [
    "BaseAdapter",
    "DroneClass",
    "DroneProfile",
    "EventRecord",
    "LandCoverClass",
    "ScenarioBundle",
    "StaticCellLayer",
    "StaticLayer",
    "SyntheticAdapter",
    "TelemetryModality",
    "TelemetryPing",
    "WeatherCellState",
    "WeatherGrid",
]


def __getattr__(name: str) -> Any:
    if name == "SyntheticAdapter":
        from phangrav.adapters.synthetic import SyntheticAdapter

        return SyntheticAdapter
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
