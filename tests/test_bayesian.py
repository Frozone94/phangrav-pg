"""Tests for Phase 1 Bayesian spatio-temporal Mahalanobis confidence gating."""

from __future__ import annotations

import math

import pytest

from phangrav.adapters.schemas import (
    DroneClass,
    DroneProfile,
    EventRecord,
    LandCoverClass,
    StaticCellLayer,
    StaticLayer,
    TelemetryModality,
    TelemetryPing,
    WeatherCellState,
    WeatherGrid,
)
from phangrav.adapters.synthetic import SyntheticAdapter
from phangrav.config import BayesianConfig, FeatureFlags
from phangrav.geo.h3_grid import EARTH_RADIUS_KM, HexGrid
from phangrav.models.bayesian import BayesianConfidenceUpdater


def _offset_latlon(lat_deg: float, lon_deg: float, dx_km: float, dy_km: float) -> tuple[float, float]:
    dlat = (dy_km / EARTH_RADIUS_KM) * (180.0 / math.pi)
    cos_lat = max(math.cos(math.radians(lat_deg)), 1e-6)
    dlon = (dx_km / (EARTH_RADIUS_KM * cos_lat)) * (180.0 / math.pi)
    return lat_deg + dlat, lon_deg + dlon


def _make_single_cell_env(
    *,
    cloud_cover: float = 0.0,
    civilian_airport_proximity: float = 0.0,
) -> tuple[HexGrid, StaticLayer, WeatherGrid, dict[DroneClass, DroneProfile], str, float, float]:
    grid = HexGrid.from_center(48.46, 35.05, k_ring=1, resolution=8)
    cell = grid.h3_cells[0]
    lat0 = float(grid.centroids_latlon[0, 0])
    lon0 = float(grid.centroids_latlon[0, 1])

    static_cells = {
        c: StaticCellLayer(
            h3_cell=c,
            elevation_m=150.0,
            building_height_m=5.0,
            vegetation_density=0.1,
            land_cover_class=LandCoverClass.OPEN,
            road_proximity=0.3,
            criticality=2.0,
            civilian_airport_proximity=civilian_airport_proximity if c == cell else 0.0,
            military_airport_proximity=0.0,
        )
        for c in grid.h3_cells
    }
    weather_cells = {
        c: WeatherCellState(
            h3_cell=c,
            wind_speed_mps=10.0,
            wind_from_deg=270.0,
            pressure_hpa=1013.25,
            precipitation_mmh=0.0,
            humidity=0.5,
            temperature_c=15.0,
            cloud_cover=cloud_cover if c == cell else 0.0,
        )
        for c in grid.h3_cells
    }
    return (
        grid,
        StaticLayer(cells=static_cells),
        WeatherGrid(timestamp_hours=0.0, cells=weather_cells),
        DroneProfile.default_profiles(),
        cell,
        lat0,
        lon0,
    )


def test_exact_mahalanobis_spatial_and_temporal_decay() -> None:
    grid, static_layer, weather_grid, profiles, cell, lat0, lon0 = _make_single_cell_env()
    updater = BayesianConfidenceUpdater(
        config=BayesianConfig(),
        feature_flags=FeatureFlags(),
        grid=grid,
        static_layer=static_layer,
        weather_grid=weather_grid,
        drone_profiles=profiles,
    )
    event = EventRecord(
        event_id="ev_center",
        timestamp_hours=10.0,
        lat=lat0,
        lon=lon0,
        h3_cell=cell,
        subject="fpv_team",
        relation="launched_strike_near",
        target=cell,
        drone_class=DroneClass.FPV_QUADCOPTER,
        raw_text="Spotter report",
        prior_confidence=0.45,
    )

    ping_exact = TelemetryPing(
        ping_id="p_exact",
        timestamp_hours=10.0,
        lat=lat0,
        lon=lon0,
        modality=TelemetryModality.SAR,
        signal_strength=0.85,
        spatial_sigma_km=1.0,
        temporal_sigma_hours=0.2,
    )
    lat_far, lon_far = _offset_latlon(lat0, lon0, dx_km=2.0, dy_km=0.0)
    ping_spatial = TelemetryPing(
        ping_id="p_spatial",
        timestamp_hours=10.0,
        lat=lat_far,
        lon=lon_far,
        modality=TelemetryModality.SAR,
        signal_strength=0.85,
        spatial_sigma_km=1.0,
        temporal_sigma_hours=0.2,
    )
    ping_temporal = TelemetryPing(
        ping_id="p_temporal",
        timestamp_hours=10.5,
        lat=lat0,
        lon=lon0,
        modality=TelemetryModality.SAR,
        signal_strength=0.85,
        spatial_sigma_km=1.0,
        temporal_sigma_hours=0.2,
    )
    ping_outside = TelemetryPing(
        ping_id="p_outside",
        timestamp_hours=15.0,
        lat=lat0,
        lon=lon0,
        modality=TelemetryModality.SAR,
        signal_strength=0.85,
        spatial_sigma_km=1.0,
        temporal_sigma_hours=0.2,
    )

    res_exact = updater.score_event(event, [ping_exact])
    res_spatial = updater.score_event(event, [ping_spatial])
    res_temporal = updater.score_event(event, [ping_temporal])
    res_outside = updater.score_event(event, [ping_outside])

    assert res_exact.min_mahalanobis == pytest.approx(0.0, abs=1e-9)
    assert res_spatial.min_mahalanobis > res_exact.min_mahalanobis
    assert res_temporal.min_mahalanobis > res_exact.min_mahalanobis
    assert res_exact.posterior_prob > res_spatial.posterior_prob
    assert res_exact.posterior_prob > res_temporal.posterior_prob
    assert math.isinf(res_outside.min_mahalanobis)
    assert res_outside.posterior_prob < event.prior_confidence
    assert res_outside.accepted is False


@pytest.mark.parametrize("disinfo_rate", [0.0, 0.3, 0.5, 0.7])
def test_disinformation_suppression_across_rates(disinfo_rate: float) -> None:
    adapter = SyntheticAdapter(
        seed=42,
        k_ring=2,
        time_horizon_hours=72.0,
        disinformation_rate=disinfo_rate,
        target_true_events=70,
    )
    scenario = adapter.load_scenario()
    grid = adapter.get_grid()

    updater = BayesianConfidenceUpdater(
        config=BayesianConfig(),
        feature_flags=FeatureFlags(),
        grid=grid,
        static_layer=scenario.static_layer,
        weather_grid=scenario.weather_grid,
        drone_profiles=scenario.drone_profiles,
    )
    results = updater.filter_events(scenario.events, scenario.telemetry_pings)

    true_pos = sum(1 for r in results if r.event.is_ground_truth is True and r.accepted)
    total_true = sum(1 for r in results if r.event.is_ground_truth is True)
    false_pos = sum(1 for r in results if r.event.is_ground_truth is False and r.accepted)
    total_fake = sum(1 for r in results if r.event.is_ground_truth is False)

    recall = true_pos / total_true
    assert recall >= 0.75

    if disinfo_rate == 0.0:
        assert total_fake == 0
        assert false_pos == 0
    else:
        assert total_fake > 0
        # Ungated baseline accepts all claims -> FPR_ungated == 1.0.
        fpr_ungated = 1.0
        fpr_gated = false_pos / total_fake
        assert fpr_gated < 0.25
        assert fpr_gated < 0.3 * fpr_ungated


def test_cloud_cover_occlusion_penalizes_thermal_false_alarm_but_preserves_sar() -> None:
    grid, static_layer, weather_grid, profiles, cell, lat0, lon0 = _make_single_cell_env(
        cloud_cover=0.95,
        civilian_airport_proximity=0.0,
    )
    cfg = BayesianConfig()
    flags_on = FeatureFlags()
    flags_off = flags_on.with_disabled("use_cloud_occlusion_penalty")

    updater_on = BayesianConfidenceUpdater(cfg, flags_on, grid, static_layer, weather_grid, profiles)
    updater_off = BayesianConfidenceUpdater(cfg, flags_off, grid, static_layer, weather_grid, profiles)

    fake_ev = EventRecord(
        event_id="fake_cloud",
        timestamp_hours=12.0,
        lat=lat0,
        lon=lon0,
        h3_cell=cell,
        subject="unverified_source",
        relation="alleged_strike_near",
        target=cell,
        drone_class=DroneClass.FPV_QUADCOPTER,
        raw_text="Unverified claim under heavy cloud deck",
        prior_confidence=0.45,
        is_ground_truth=False,
    )
    lat_n, lon_n = _offset_latlon(lat0, lon0, dx_km=0.8, dy_km=0.2)
    thermal_fa = TelemetryPing(
        ping_id="p_th_fa",
        timestamp_hours=12.2,
        lat=lat_n,
        lon=lon_n,
        modality=TelemetryModality.THERMAL,
        signal_strength=0.60,
        spatial_sigma_km=1.1,
        temporal_sigma_hours=0.25,
        is_civilian_clutter=False,
    )
    res_on = updater_on.score_event(fake_ev, [thermal_fa])
    res_off = updater_off.score_event(fake_ev, [thermal_fa])
    assert res_on.posterior_prob < res_off.posterior_prob

    # True event corroborated ONLY by cloud-penetrating SAR under heavy cloud keeps high posterior.
    true_ev = EventRecord(
        event_id="true_cloud_sar",
        timestamp_hours=12.0,
        lat=lat0,
        lon=lon0,
        h3_cell=cell,
        subject="fpv_team",
        relation="launched_strike_near",
        target=cell,
        drone_class=DroneClass.FPV_QUADCOPTER,
        raw_text="Verified report under heavy cloud deck",
        prior_confidence=0.50,
        is_ground_truth=True,
    )
    sar_ping = TelemetryPing(
        ping_id="p_sar_ok",
        timestamp_hours=12.05,
        lat=lat0,
        lon=lon0,
        modality=TelemetryModality.SAR,
        signal_strength=0.85,
        spatial_sigma_km=0.9,
        temporal_sigma_hours=0.18,
        is_civilian_clutter=False,
    )
    sar_on = updater_on.score_event(true_ev, [sar_ping])
    sar_off = updater_off.score_event(true_ev, [sar_ping])
    assert sar_on.posterior_prob > 0.80
    assert sar_on.accepted is True
    assert sar_on.posterior_prob >= sar_off.posterior_prob - 1e-12


def test_airport_adsb_clutter_mask_suppresses_fake_event_without_reading_labels() -> None:
    grid, static_layer, weather_grid, profiles, cell, lat0, lon0 = _make_single_cell_env(
        cloud_cover=0.0,
        civilian_airport_proximity=1.0,
    )
    cfg = BayesianConfig()
    flags_on = FeatureFlags()
    flags_off = flags_on.with_disabled("use_airport_adsb_clutter_mask")

    updater_on = BayesianConfidenceUpdater(cfg, flags_on, grid, static_layer, weather_grid, profiles)
    updater_off = BayesianConfidenceUpdater(cfg, flags_off, grid, static_layer, weather_grid, profiles)

    fake_ev = EventRecord(
        event_id="fake_airport",
        timestamp_hours=8.0,
        lat=lat0,
        lon=lon0,
        h3_cell=cell,
        subject="unverified_source",
        relation="alleged_strike_near",
        target=cell,
        drone_class=DroneClass.LONG_RANGE_OWA_FIXED_WING,
        raw_text="Unverified claim over civilian airport",
        prior_confidence=0.45,
        is_ground_truth=False,
    )
    lat_n, lon_n = _offset_latlon(lat0, lon0, dx_km=0.4, dy_km=0.1)
    adsb_clutter = TelemetryPing(
        ping_id="p_adsb_civ",
        timestamp_hours=8.12,
        lat=lat_n,
        lon=lon_n,
        modality=TelemetryModality.ADSB,
        signal_strength=0.78,
        spatial_sigma_km=0.9,
        temporal_sigma_hours=0.20,
        is_civilian_clutter=True,
    )
    adsb_unlabeled = adsb_clutter.model_copy(update={"is_civilian_clutter": False})

    res_on = updater_on.score_event(fake_ev, [adsb_clutter])
    res_on_unlabeled = updater_on.score_event(
        fake_ev.model_copy(update={"is_ground_truth": None}),
        [adsb_unlabeled],
    )
    res_off = updater_off.score_event(fake_ev, [adsb_clutter])

    assert res_on.posterior_prob < res_off.posterior_prob
    # Posterior must never depend on evaluation-only label metadata.
    assert res_on.posterior_prob == pytest.approx(res_on_unlabeled.posterior_prob, abs=1e-12)
