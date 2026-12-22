"""Tests for strict Pydantic v2 schemas and the deterministic SyntheticAdapter."""

from __future__ import annotations

import math

import h3
import pytest
from pydantic import ValidationError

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
from phangrav.adapters.synthetic import SyntheticAdapter
from phangrav.config import (
    AllocationConfig,
    BayesianConfig,
    FeatureFlags,
    ModelConfig,
    PipelineConfig,
)


def _sample_event(**overrides: object) -> EventRecord:
    base: dict[str, object] = {
        "event_id": "ev_001",
        "timestamp_hours": 1.5,
        "lat": 48.46,
        "lon": 35.05,
        "h3_cell": None,
        "subject": "fpv_team",
        "relation": "launched_strike_near",
        "target": "sector_a",
        "drone_class": DroneClass.FPV_QUADCOPTER,
        "raw_text": "Spotter observed FPV launch",
        "prior_confidence": 0.45,
    }
    base.update(overrides)
    return EventRecord(**base)


def _sample_ping(**overrides: object) -> TelemetryPing:
    base: dict[str, object] = {
        "ping_id": "ping_001",
        "timestamp_hours": 1.5,
        "lat": 48.46,
        "lon": 35.05,
        "modality": TelemetryModality.SAR,
        "signal_strength": 0.8,
        "spatial_sigma_km": 1.0,
        "temporal_sigma_hours": 0.2,
    }
    base.update(overrides)
    return TelemetryPing(**base)


def _sample_weather(cell: str = "881e204001fffff", **overrides: object) -> WeatherCellState:
    base: dict[str, object] = {
        "h3_cell": cell,
        "wind_speed_mps": 12.0,
        "wind_from_deg": 285.0,
        "pressure_hpa": 1013.25,
        "precipitation_mmh": 1.2,
        "humidity": 0.55,
        "temperature_c": 14.0,
        "cloud_cover": 0.35,
    }
    base.update(overrides)
    return WeatherCellState(**base)


def _sample_static(cell: str = "881e204001fffff", **overrides: object) -> StaticCellLayer:
    base: dict[str, object] = {
        "h3_cell": cell,
        "elevation_m": 150.0,
        "building_height_m": 10.0,
        "vegetation_density": 0.25,
        "land_cover_class": LandCoverClass.OPEN,
        "road_proximity": 0.5,
        "criticality": 2.0,
        "civilian_airport_proximity": 0.1,
        "military_airport_proximity": 0.2,
    }
    base.update(overrides)
    return StaticCellLayer(**base)


@pytest.mark.parametrize("bad_lat", [-90.1, 90.1, -120.0, 180.0])
def test_event_and_ping_reject_out_of_bounds_lat(bad_lat: float) -> None:
    with pytest.raises(ValidationError):
        _sample_event(lat=bad_lat)
    with pytest.raises(ValidationError):
        _sample_ping(lat=bad_lat)


@pytest.mark.parametrize("bad_lon", [-180.1, 180.1, -360.0, 270.0])
def test_event_and_ping_reject_out_of_bounds_lon(bad_lon: float) -> None:
    with pytest.raises(ValidationError):
        _sample_event(lon=bad_lon)
    with pytest.raises(ValidationError):
        _sample_ping(lon=bad_lon)


def test_weather_rejects_negative_wind_and_invalid_azimuth() -> None:
    with pytest.raises(ValidationError):
        _sample_weather(wind_speed_mps=-0.1)
    with pytest.raises(ValidationError):
        _sample_weather(wind_from_deg=-1.0)
    with pytest.raises(ValidationError):
        _sample_weather(wind_from_deg=360.0)


@pytest.mark.parametrize("bad_range", [0.0, -0.5, -100.0])
def test_drone_profile_rejects_nonpositive_range_cap(bad_range: float) -> None:
    fpv = DroneProfile.default_profiles()[DroneClass.FPV_QUADCOPTER]
    data = fpv.model_dump()
    data["range_cap_km"] = bad_range
    with pytest.raises(ValidationError):
        DroneProfile(**data)


@pytest.mark.parametrize("bad_prior", [-0.1, 0.0, 1.0, 1.5])
def test_event_rejects_prior_confidence_outside_open_unit_interval(bad_prior: float) -> None:
    with pytest.raises(ValidationError):
        _sample_event(prior_confidence=bad_prior)


@pytest.mark.parametrize("bad_float", [math.nan, math.inf, -math.inf])
def test_schemas_reject_nan_and_inf_floats(bad_float: float) -> None:
    with pytest.raises(ValidationError):
        _sample_event(lat=bad_float)
    with pytest.raises(ValidationError):
        _sample_event(timestamp_hours=bad_float)
    with pytest.raises(ValidationError):
        _sample_event(prior_confidence=bad_float)

    with pytest.raises(ValidationError):
        _sample_ping(signal_strength=bad_float)
    with pytest.raises(ValidationError):
        _sample_ping(spatial_sigma_km=bad_float)

    with pytest.raises(ValidationError):
        _sample_weather(wind_speed_mps=bad_float)
    with pytest.raises(ValidationError):
        _sample_weather(cloud_cover=bad_float)

    with pytest.raises(ValidationError):
        _sample_static(elevation_m=bad_float)

    fpv = DroneProfile.default_profiles()[DroneClass.FPV_QUADCOPTER].model_dump()
    fpv["climb_sensitivity"] = bad_float
    with pytest.raises(ValidationError):
        DroneProfile(**fpv)


def test_schemas_and_configs_forbid_extra_fields() -> None:
    with pytest.raises(ValidationError):
        _sample_event(unexpected_field="boom")
    with pytest.raises(ValidationError):
        _sample_ping(unexpected_field=123)
    with pytest.raises(ValidationError):
        _sample_weather(unexpected_field=1.0)
    with pytest.raises(ValidationError):
        _sample_static(unexpected_field=True)
    with pytest.raises(ValidationError):
        WeatherGrid(
            timestamp_hours=0.0,
            cells={"881e204001fffff": _sample_weather("881e204001fffff")},
            extra_field=1,
        )
    with pytest.raises(ValidationError):
        StaticLayer(
            cells={"881e204001fffff": _sample_static("881e204001fffff")},
            extra_field=1,
        )

    fpv = DroneProfile.default_profiles()[DroneClass.FPV_QUADCOPTER].model_dump()
    fpv["unknown_knob"] = 2.0
    with pytest.raises(ValidationError):
        DroneProfile(**fpv)

    with pytest.raises(ValidationError):
        FeatureFlags(nonexistent_flag=True)
    with pytest.raises(ValidationError):
        BayesianConfig(nonexistent_param=0.5)
    with pytest.raises(ValidationError):
        ModelConfig(nonexistent_param=1)
    with pytest.raises(ValidationError):
        AllocationConfig(nonexistent_param=1.0)
    with pytest.raises(ValidationError):
        PipelineConfig(nonexistent_param=1.0)


def test_scenario_and_layer_consistency_validators() -> None:
    c1 = "881e204001fffff"
    c2 = "881e204003fffff"
    with pytest.raises(ValidationError):
        WeatherGrid(timestamp_hours=0.0, cells={c1: _sample_weather(c2)})
    with pytest.raises(ValidationError):
        StaticLayer(cells={c1: _sample_static(c2)})

    static_layer = StaticLayer(cells={c1: _sample_static(c1)})
    weather_grid = WeatherGrid(timestamp_hours=0.0, cells={c1: _sample_weather(c1)})
    profiles = DroneProfile.default_profiles()

    with pytest.raises(ValidationError):
        ScenarioBundle(
            h3_cells=[c1, c1],
            static_layer=static_layer,
            weather_grid=weather_grid,
            events=[],
            telemetry_pings=[],
            drone_profiles=profiles,
            time_horizon_hours=24.0,
        )
    with pytest.raises(ValidationError):
        ScenarioBundle(
            h3_cells=[c1, c2],
            static_layer=static_layer,
            weather_grid=weather_grid,
            events=[],
            telemetry_pings=[],
            drone_profiles=profiles,
            time_horizon_hours=24.0,
        )
    with pytest.raises(ValidationError):
        ScenarioBundle(
            h3_cells=[c1],
            static_layer=static_layer,
            weather_grid=weather_grid,
            events=[],
            telemetry_pings=[],
            drone_profiles=profiles,
            time_horizon_hours=24.0,
            true_class_intensities={DroneClass.FPV_QUADCOPTER: [0.5, 0.5]},
        )


def test_drone_profile_defaults_and_global_profile() -> None:
    profiles = DroneProfile.default_profiles()
    assert set(profiles.keys()) == {
        DroneClass.FPV_QUADCOPTER,
        DroneClass.LONG_RANGE_OWA_FIXED_WING,
    }
    fpv = profiles[DroneClass.FPV_QUADCOPTER]
    owa = profiles[DroneClass.LONG_RANGE_OWA_FIXED_WING]

    assert owa.range_cap_km > fpv.range_cap_km
    assert owa.thermal_signature > fpv.thermal_signature
    assert fpv.climb_sensitivity > owa.climb_sensitivity
    assert fpv.wind_drag_factor > owa.wind_drag_factor
    assert fpv.rain_degradation > owa.rain_degradation
    assert fpv.dsm_obstacle_sensitivity > owa.dsm_obstacle_sensitivity
    assert fpv.road_staging_affinity > owa.road_staging_affinity
    assert fpv.interception_efficacy_kappa > owa.interception_efficacy_kappa

    global_prof = DroneProfile.global_profile(profiles)
    for field_name in (
        "climb_sensitivity",
        "wind_drag_factor",
        "range_cap_km",
        "thermal_signature",
        "rain_degradation",
        "temp_degradation",
        "dsm_obstacle_sensitivity",
        "road_staging_affinity",
        "interception_efficacy_kappa",
    ):
        expected = 0.5 * (getattr(fpv, field_name) + getattr(owa, field_name))
        assert getattr(global_prof, field_name) == pytest.approx(expected)


def test_synthetic_adapter_determinism() -> None:
    a1 = SyntheticAdapter(seed=123, k_ring=2, target_true_events=40)
    a2 = SyntheticAdapter(seed=123, k_ring=2, target_true_events=40)
    a3 = SyntheticAdapter(seed=456, k_ring=2, target_true_events=40)

    s1 = a1.load_scenario()
    s2 = a2.load_scenario()
    s3 = a3.load_scenario()

    assert s1.h3_cells == s2.h3_cells
    assert s1.static_layer == s2.static_layer
    assert s1.weather_grid == s2.weather_grid
    assert s1.events == s2.events
    assert s1.telemetry_pings == s2.telemetry_pings
    assert s1.true_class_intensities == s2.true_class_intensities

    assert s1.events != s3.events
    assert s1.telemetry_pings != s3.telemetry_pings
    assert s1.static_layer != s3.static_layer


def test_synthetic_adapter_valid_h3_res8_and_layer_alignment(
    small_scenario: ScenarioBundle,
) -> None:
    cells = small_scenario.h3_cells
    assert len(cells) == 19
    assert len(set(cells)) == len(cells)
    assert all(h3.get_resolution(c) == 8 for c in cells)

    assert len(small_scenario.static_layer.cells) == len(cells)
    assert len(small_scenario.weather_grid.cells) == len(cells)
    assert set(small_scenario.static_layer.cells.keys()) == set(cells)
    assert set(small_scenario.weather_grid.cells.keys()) == set(cells)

    assert small_scenario.true_class_intensities is not None
    for dc in DroneClass:
        vec = small_scenario.true_class_intensities[dc]
        assert len(vec) == len(cells)
        assert all(v > 0.0 and math.isfinite(v) for v in vec)
        assert sum(vec) == pytest.approx(1.0, abs=1e-6)


@pytest.mark.parametrize("rate", [0.0, 0.3, 0.5, 0.7])
def test_synthetic_adapter_disinformation_proportions(rate: float) -> None:
    adapter = SyntheticAdapter(
        seed=99,
        k_ring=2,
        time_horizon_hours=72.0,
        disinformation_rate=rate,
        target_true_events=120,
    )
    events = adapter.get_events()
    assert len(events) > 0
    n_fake = sum(1 for e in events if e.is_ground_truth is False)
    if rate == 0.0:
        assert n_fake == 0
    else:
        observed_frac = n_fake / len(events)
        assert observed_frac == pytest.approx(rate, abs=0.05)


def test_synthetic_adapter_multiclass_and_multimodal_coverage() -> None:
    adapter = SyntheticAdapter(
        seed=42,
        k_ring=3,
        time_horizon_hours=72.0,
        disinformation_rate=0.3,
        target_true_events=120,
    )
    scenario = adapter.load_scenario()

    event_classes = {e.drone_class for e in scenario.events}
    assert DroneClass.FPV_QUADCOPTER in event_classes
    assert DroneClass.LONG_RANGE_OWA_FIXED_WING in event_classes

    modalities = {p.modality for p in scenario.telemetry_pings}
    assert modalities == {
        TelemetryModality.THERMAL,
        TelemetryModality.SAR,
        TelemetryModality.ADSB,
    }

    adsb_pings = [p for p in scenario.telemetry_pings if p.modality == TelemetryModality.ADSB]
    assert any(p.is_civilian_clutter is True for p in adsb_pings)
    assert any(p.is_civilian_clutter is False for p in adsb_pings)

    event_times = [e.timestamp_hours for e in scenario.events]
    assert event_times == sorted(event_times)
    ping_times = [p.timestamp_hours for p in scenario.telemetry_pings]
    assert ping_times == sorted(ping_times)
