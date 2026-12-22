"""Strict Pydantic v2 schemas for the decoupled PhanGrav - PG data ecosystem."""

from __future__ import annotations

import math
from enum import Enum

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


def _ensure_finite(value: float, field_name: str) -> float:
    if isinstance(value, bool) or not math.isfinite(float(value)):
        raise ValueError(f"{field_name} must be a finite number, got {value!r}")
    return float(value)


class DroneClass(str, Enum):
    """Supported UAS platform classes for physics- and OR-conditioned modeling."""

    FPV_QUADCOPTER = "fpv_quadcopter"
    LONG_RANGE_OWA_FIXED_WING = "long_range_owa_fixed_wing"


class TelemetryModality(str, Enum):
    """Tier 2 physical sensor observation modalities."""

    THERMAL = "thermal"
    SAR = "sar"
    ADSB = "adsb"


class LandCoverClass(str, Enum):
    """Discrete static land-cover classes per hexagonal cell."""

    URBAN = "urban"
    FOREST = "forest"
    OPEN = "open"
    WATER = "water"
    INDUSTRIAL = "industrial"


class DroneProfile(BaseModel):
    """Class-specific aerodynamic, environmental, signature, and defensive efficacy profile."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    drone_class: DroneClass
    climb_sensitivity: float = Field(ge=0.0)
    wind_drag_factor: float = Field(ge=0.0)
    range_cap_km: float = Field(gt=0.0)
    thermal_signature: float = Field(gt=0.0, le=1.0)
    rain_degradation: float = Field(ge=0.0)
    temp_degradation: float = Field(ge=0.0)
    dsm_obstacle_sensitivity: float = Field(ge=0.0)
    road_staging_affinity: float = Field(ge=0.0)
    interception_efficacy_kappa: float = Field(gt=0.0)

    @field_validator(
        "climb_sensitivity",
        "wind_drag_factor",
        "range_cap_km",
        "thermal_signature",
        "rain_degradation",
        "temp_degradation",
        "dsm_obstacle_sensitivity",
        "road_staging_affinity",
        "interception_efficacy_kappa",
        mode="before",
    )
    @classmethod
    def _finite_fields(cls, value: float, info) -> float:
        return _ensure_finite(value, info.field_name)

    @classmethod
    def default_profiles(cls) -> dict[DroneClass, DroneProfile]:
        """Return calibrated reference profiles for FPV quadcopter and long-range OWA fixed-wing UAS."""
        return {
            DroneClass.FPV_QUADCOPTER: cls(
                drone_class=DroneClass.FPV_QUADCOPTER,
                climb_sensitivity=1.8,
                wind_drag_factor=1.6,
                range_cap_km=12.0,
                thermal_signature=0.58,
                rain_degradation=1.45,
                temp_degradation=0.65,
                dsm_obstacle_sensitivity=1.55,
                road_staging_affinity=1.6,
                interception_efficacy_kappa=0.85,
            ),
            DroneClass.LONG_RANGE_OWA_FIXED_WING: cls(
                drone_class=DroneClass.LONG_RANGE_OWA_FIXED_WING,
                climb_sensitivity=0.55,
                wind_drag_factor=0.65,
                range_cap_km=250.0,
                thermal_signature=0.92,
                rain_degradation=0.35,
                temp_degradation=0.2,
                dsm_obstacle_sensitivity=0.2,
                road_staging_affinity=0.25,
                interception_efficacy_kappa=0.32,
            ),
        }

    @classmethod
    def global_profile(
        cls,
        profiles: dict[DroneClass, DroneProfile] | None = None,
    ) -> DroneProfile:
        """Return a pooled mean profile used for single-profile ablations (Benchmark Q4)."""
        source = list((profiles or cls.default_profiles()).values())
        n = float(len(source))
        return cls(
            drone_class=DroneClass.FPV_QUADCOPTER,
            climb_sensitivity=sum(p.climb_sensitivity for p in source) / n,
            wind_drag_factor=sum(p.wind_drag_factor for p in source) / n,
            range_cap_km=sum(p.range_cap_km for p in source) / n,
            thermal_signature=sum(p.thermal_signature for p in source) / n,
            rain_degradation=sum(p.rain_degradation for p in source) / n,
            temp_degradation=sum(p.temp_degradation for p in source) / n,
            dsm_obstacle_sensitivity=sum(p.dsm_obstacle_sensitivity for p in source) / n,
            road_staging_affinity=sum(p.road_staging_affinity for p in source) / n,
            interception_efficacy_kappa=sum(p.interception_efficacy_kappa for p in source) / n,
        )


class EventRecord(BaseModel):
    """Tier 1 OSINT structured claim tuple E_u emitted at continuous time t_m."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    event_id: str = Field(min_length=1)
    timestamp_hours: float = Field(ge=0.0)
    lat: float = Field(ge=-90.0, le=90.0)
    lon: float = Field(ge=-180.0, le=180.0)
    h3_cell: str | None = None
    subject: str = Field(min_length=1)
    relation: str = Field(min_length=1)
    target: str = Field(min_length=1)
    drone_class: DroneClass
    raw_text: str = Field(min_length=1)
    prior_confidence: float = Field(default=0.45, gt=0.0, lt=1.0)
    # Evaluation-only metadata: models MUST NEVER inspect is_ground_truth.
    is_ground_truth: bool | None = None

    @field_validator("timestamp_hours", "lat", "lon", "prior_confidence", mode="before")
    @classmethod
    def _finite_fields(cls, value: float, info) -> float:
        return _ensure_finite(value, info.field_name)


class TelemetryPing(BaseModel):
    """Tier 2 physical sensor observation Z_p (thermal, SAR backscatter, or ADS-B track)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    ping_id: str = Field(min_length=1)
    timestamp_hours: float = Field(ge=0.0)
    lat: float = Field(ge=-90.0, le=90.0)
    lon: float = Field(ge=-180.0, le=180.0)
    modality: TelemetryModality
    signal_strength: float = Field(ge=0.0, le=1.0)
    spatial_sigma_km: float = Field(gt=0.0)
    temporal_sigma_hours: float = Field(gt=0.0)
    # Evaluation-only metadata: models MUST NEVER inspect is_civilian_clutter.
    is_civilian_clutter: bool | None = None

    @field_validator(
        "timestamp_hours",
        "lat",
        "lon",
        "signal_strength",
        "spatial_sigma_km",
        "temporal_sigma_hours",
        mode="before",
    )
    @classmethod
    def _finite_fields(cls, value: float, info) -> float:
        return _ensure_finite(value, info.field_name)


class WeatherCellState(BaseModel):
    """Tier 3 dynamic meteorological state for one H3 Resolution 8 hexagonal cell."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    h3_cell: str = Field(min_length=1)
    wind_speed_mps: float = Field(ge=0.0)
    # Meteorological wind-from azimuth (degrees clockwise from North):
    # psi_ij = flight_bearing_rad - radians(wind_from_deg), so psi=0 is pure headwind.
    wind_from_deg: float = Field(ge=0.0, lt=360.0)
    pressure_hpa: float = Field(ge=850.0, le=1100.0)
    precipitation_mmh: float = Field(ge=0.0)
    humidity: float = Field(ge=0.0, le=1.0)
    temperature_c: float = Field(ge=-60.0, le=60.0)
    cloud_cover: float = Field(ge=0.0, le=1.0)

    @field_validator(
        "wind_speed_mps",
        "wind_from_deg",
        "pressure_hpa",
        "precipitation_mmh",
        "humidity",
        "temperature_c",
        "cloud_cover",
        mode="before",
    )
    @classmethod
    def _finite_fields(cls, value: float, info) -> float:
        return _ensure_finite(value, info.field_name)


class WeatherGrid(BaseModel):
    """Meteorological grid snapshot indexed by H3 cell identifier."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    timestamp_hours: float = Field(ge=0.0)
    cells: dict[str, WeatherCellState] = Field(min_length=1)

    @field_validator("timestamp_hours", mode="before")
    @classmethod
    def _finite_time(cls, value: float) -> float:
        return _ensure_finite(value, "timestamp_hours")

    @model_validator(mode="after")
    def _validate_keys(self) -> WeatherGrid:
        for key, state in self.cells.items():
            if key != state.h3_cell:
                raise ValueError(
                    f"WeatherGrid key {key!r} does not match state.h3_cell {state.h3_cell!r}"
                )
        return self


class StaticCellLayer(BaseModel):
    """Static topographic, canopy, land-cover, and infrastructure features for one H3 cell."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    h3_cell: str = Field(min_length=1)
    elevation_m: float
    building_height_m: float = Field(ge=0.0)
    vegetation_density: float = Field(ge=0.0, le=1.0)
    land_cover_class: LandCoverClass
    road_proximity: float = Field(ge=0.0, le=1.0)
    criticality: float = Field(ge=0.0)
    civilian_airport_proximity: float = Field(ge=0.0, le=1.0)
    military_airport_proximity: float = Field(ge=0.0, le=1.0)

    @field_validator(
        "elevation_m",
        "building_height_m",
        "vegetation_density",
        "road_proximity",
        "criticality",
        "civilian_airport_proximity",
        "military_airport_proximity",
        mode="before",
    )
    @classmethod
    def _finite_fields(cls, value: float, info) -> float:
        return _ensure_finite(value, info.field_name)


class StaticLayer(BaseModel):
    """Static terrain and infrastructure layers indexed by H3 cell identifier."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    cells: dict[str, StaticCellLayer] = Field(min_length=1)

    @model_validator(mode="after")
    def _validate_keys(self) -> StaticLayer:
        for key, cell in self.cells.items():
            if key != cell.h3_cell:
                raise ValueError(
                    f"StaticLayer key {key!r} does not match cell.h3_cell {cell.h3_cell!r}"
                )
        return self


class ScenarioBundle(BaseModel):
    """Typed container returned by BaseAdapter.load_scenario() for pipeline execution."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    h3_cells: list[str] = Field(min_length=1)
    static_layer: StaticLayer
    weather_grid: WeatherGrid
    events: list[EventRecord]
    telemetry_pings: list[TelemetryPing]
    drone_profiles: dict[DroneClass, DroneProfile] = Field(min_length=1)
    time_horizon_hours: float = Field(gt=0.0)
    # Optional evaluation-only ground-truth intensities at T + delta_t (ordered by h3_cells).
    true_class_intensities: dict[DroneClass, list[float]] | None = None

    @field_validator("time_horizon_hours", mode="before")
    @classmethod
    def _finite_horizon(cls, value: float) -> float:
        return _ensure_finite(value, "time_horizon_hours")

    @model_validator(mode="after")
    def _validate_consistency(self) -> ScenarioBundle:
        cell_set = set(self.h3_cells)
        if len(cell_set) != len(self.h3_cells):
            raise ValueError("h3_cells must not contain duplicate cell IDs")
        missing_static = cell_set - set(self.static_layer.cells.keys())
        if missing_static:
            raise ValueError(f"static_layer missing {len(missing_static)} H3 cell(s)")
        missing_weather = cell_set - set(self.weather_grid.cells.keys())
        if missing_weather:
            raise ValueError(f"weather_grid missing {len(missing_weather)} H3 cell(s)")
        if self.true_class_intensities is not None:
            for dc, vals in self.true_class_intensities.items():
                if len(vals) != len(self.h3_cells):
                    raise ValueError(
                        f"true_class_intensities[{dc.value}] length {len(vals)} "
                        f"!= len(h3_cells) {len(self.h3_cells)}"
                    )
        return self
