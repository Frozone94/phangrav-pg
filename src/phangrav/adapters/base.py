"""Abstract adapter interface enabling zero-cost synthetic or swappable live feeds."""

from __future__ import annotations

from abc import ABC, abstractmethod

from phangrav.adapters.schemas import (
    DroneClass,
    DroneProfile,
    EventRecord,
    ScenarioBundle,
    StaticLayer,
    TelemetryPing,
    WeatherGrid,
)


class BaseAdapter(ABC):
    """Contract for any data source feeding the PhanGrav - PG five-phase pipeline."""

    @abstractmethod
    def get_hex_cells(self) -> list[str]:
        """Return ordered H3 Resolution 8 cell identifiers covering the theater."""

    @abstractmethod
    def get_static_layer(self) -> StaticLayer:
        """Return static topography, canopy, land-cover, and infrastructure layers."""

    @abstractmethod
    def get_weather_grid(self) -> WeatherGrid:
        """Return dynamic meteorological state mapped onto the theater H3 cells."""

    @abstractmethod
    def get_drone_profiles(self) -> dict[DroneClass, DroneProfile]:
        """Return DroneProfile configurations keyed by DroneClass."""

    @abstractmethod
    def get_events(self) -> list[EventRecord]:
        """Return Tier 1 OSINT claim records ordered or unordered in continuous time."""

    @abstractmethod
    def get_telemetry_pings(self) -> list[TelemetryPing]:
        """Return Tier 2 physical sensor observations (thermal, SAR, ADS-B)."""

    def get_time_horizon_hours(self) -> float:
        """Return observation horizon T in continuous hours."""
        events = self.get_events()
        if not events:
            return 24.0
        return max(e.timestamp_hours for e in events) + 1.0

    def get_true_class_intensities(self) -> dict[DroneClass, list[float]] | None:
        """Return optional evaluation-only ground-truth horizon intensities (None for live feeds)."""
        return None

    def load_scenario(self) -> ScenarioBundle:
        """Load and validate a complete ScenarioBundle from this adapter."""
        return ScenarioBundle(
            h3_cells=self.get_hex_cells(),
            static_layer=self.get_static_layer(),
            weather_grid=self.get_weather_grid(),
            events=sorted(self.get_events(), key=lambda e: e.timestamp_hours),
            telemetry_pings=sorted(self.get_telemetry_pings(), key=lambda p: p.timestamp_hours),
            drone_profiles=self.get_drone_profiles(),
            time_horizon_hours=self.get_time_horizon_hours(),
            true_class_intensities=self.get_true_class_intensities(),
        )
