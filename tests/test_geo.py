"""Tests for H3 hex grid, feature encoding, cyclical time, and tactical impedance."""

from __future__ import annotations

import math

import h3
import numpy as np
import pytest
import torch

from phangrav.adapters.schemas import (
    DroneClass,
    DroneProfile,
    LandCoverClass,
    ScenarioBundle,
    StaticCellLayer,
    StaticLayer,
    WeatherCellState,
    WeatherGrid,
)
from phangrav.config import FeatureFlags, ModelConfig
from phangrav.geo.features import (
    FeatureEncoder,
    ZScoreNormalizer,
    cyclical_time_encoding,
)
from phangrav.geo.h3_grid import HexGrid
from phangrav.geo.impedance import (
    TacticalImpedanceBuilder,
    compute_wind_heading_angle_psi,
)

ALL_FEATURE_TOGGLES: tuple[str, ...] = (
    "use_elevation",
    "use_wind",
    "use_dsm_buildings",
    "use_vegetation",
    "use_land_cover",
    "use_pressure",
    "use_precipitation",
    "use_humidity",
    "use_temperature",
    "use_cloud_cover",
    "use_roads",
    "use_critical_infra",
    "use_airports",
)


def _wrap_deg_360(angle: float) -> float:
    wrapped = float(angle) % 360.0
    if wrapped >= 360.0 or wrapped < 0.0:
        return 0.0
    return wrapped


def _build_minimal_pair_scenario(
    *,
    elev_0: float = 100.0,
    elev_1: float = 100.0,
    wind_speed_0: float = 0.0,
    wind_from_deg_0: float = 0.0,
    flags: FeatureFlags | None = None,
) -> tuple[HexGrid, StaticLayer, WeatherGrid, int]:
    center = h3.latlng_to_cell(48.46, 35.05, 8)
    nbrs = sorted(c for c in h3.grid_disk(center, 1) if c != center)
    grid = HexGrid.from_cells([center, nbrs[0]], resolution=8)

    static_cells = {
        grid.h3_cells[0]: StaticCellLayer(
            h3_cell=grid.h3_cells[0],
            elevation_m=elev_0,
            building_height_m=0.0,
            vegetation_density=0.0,
            land_cover_class=LandCoverClass.OPEN,
            road_proximity=0.0,
            criticality=0.0,
            civilian_airport_proximity=0.0,
            military_airport_proximity=0.0,
        ),
        grid.h3_cells[1]: StaticCellLayer(
            h3_cell=grid.h3_cells[1],
            elevation_m=elev_1,
            building_height_m=0.0,
            vegetation_density=0.0,
            land_cover_class=LandCoverClass.OPEN,
            road_proximity=0.0,
            criticality=0.0,
            civilian_airport_proximity=0.0,
            military_airport_proximity=0.0,
        ),
    }
    weather_cells = {
        grid.h3_cells[0]: WeatherCellState(
            h3_cell=grid.h3_cells[0],
            wind_speed_mps=wind_speed_0,
            wind_from_deg=_wrap_deg_360(wind_from_deg_0),
            pressure_hpa=1013.25,
            precipitation_mmh=0.0,
            humidity=0.5,
            temperature_c=15.0,
            cloud_cover=0.0,
        ),
        grid.h3_cells[1]: WeatherCellState(
            h3_cell=grid.h3_cells[1],
            wind_speed_mps=0.0,
            wind_from_deg=0.0,
            pressure_hpa=1013.25,
            precipitation_mmh=0.0,
            humidity=0.5,
            temperature_c=15.0,
            cloud_cover=0.0,
        ),
    }
    _ = flags
    # Edge index for directed edge 0 -> 1
    matches = np.flatnonzero((grid.edge_index[0] == 0) & (grid.edge_index[1] == 1))
    assert matches.size == 1
    return (
        grid,
        StaticLayer(cells=static_cells),
        WeatherGrid(timestamp_hours=0.0, cells=weather_cells),
        int(matches[0]),
    )


def test_hex_grid_counts_quantization_symmetry_and_reverse_edges() -> None:
    g2 = HexGrid.from_center(48.46, 35.05, k_ring=2, resolution=8)
    g3 = HexGrid.from_center(48.46, 35.05, k_ring=3, resolution=8)
    assert g2.num_nodes == 19
    assert g3.num_nodes == 37
    assert all(h3.get_resolution(c) == 8 for c in g3.h3_cells)

    # Surjective quantization over all grid centroids.
    mapped = {
        g2.quantize_point(float(lat), float(lon), snap_to_grid=True)
        for lat, lon in g2.centroids_latlon
    }
    assert mapped == set(g2.h3_cells)
    # Far-away point snaps back onto the grid when snap_to_grid=True.
    snapped = g2.quantize_point(49.5, 36.5, snap_to_grid=True)
    assert snapped in g2.cell_to_idx
    raw_cell = g2.quantize_point(49.5, 36.5, snap_to_grid=False)
    assert raw_cell not in g2.cell_to_idx

    # Neighbor symmetry and no self-loops.
    for cell in g2.h3_cells:
        nbrs = g2.neighbors(cell)
        assert cell not in nbrs
        for nbr in nbrs:
            assert cell in g2.neighbors(nbr)

    # Reverse edge map is an involution exchanging endpoints.
    rev = g2.build_reverse_edge_map()
    assert rev.shape == (g2.num_edges,)
    assert np.array_equal(rev[rev], np.arange(g2.num_edges))
    assert np.array_equal(g2.edge_index[0, rev], g2.edge_index[1])
    assert np.array_equal(g2.edge_index[1, rev], g2.edge_index[0])


def test_zscore_normalizer_standard_and_constant_columns() -> None:
    rng = np.random.default_rng(7)
    raw = np.column_stack(
        [
            rng.normal(10.0, 3.0, size=64),
            np.full(64, 5.25),
            rng.uniform(-2.0, 8.0, size=64),
        ]
    )
    normalizer = ZScoreNormalizer()
    with pytest.raises(RuntimeError):
        normalizer.transform(raw)

    normed = normalizer.fit_transform(raw)
    assert np.all(np.isfinite(normed))
    assert np.allclose(np.mean(normed[:, [0, 2]], axis=0), 0.0, atol=1e-6)
    assert np.allclose(np.std(normed[:, [0, 2]], axis=0), 1.0, atol=1e-5)
    assert np.allclose(normed[:, 1], 0.0, atol=1e-12)

    with pytest.raises(ValueError):
        normalizer.transform(raw[:, :2])


def test_cyclical_time_encoding_continuity_unit_radius_and_types() -> None:
    s0, c0 = cyclical_time_encoding(0.0)
    s24, c24 = cyclical_time_encoding(24.0)
    assert s0 == pytest.approx(s24, abs=1e-12)
    assert c0 == pytest.approx(c24, abs=1e-12)
    assert (s0 * s0 + c0 * c0) == pytest.approx(1.0, abs=1e-12)

    hours_np = np.array([0.0, 6.0, 12.0, 18.0, 24.0], dtype=np.float64)
    sn, cn = cyclical_time_encoding(hours_np)
    assert isinstance(sn, np.ndarray) and isinstance(cn, np.ndarray)
    assert np.allclose(sn * sn + cn * cn, 1.0, atol=1e-12)
    assert np.isclose(sn[0], sn[-1], atol=1e-12)
    assert np.isclose(cn[0], cn[-1], atol=1e-12)

    hours_t = torch.tensor([0.0, 3.0, 12.0, 24.0], dtype=torch.float32, requires_grad=True)
    st, ct = cyclical_time_encoding(hours_t)
    assert isinstance(st, torch.Tensor) and isinstance(ct, torch.Tensor)
    assert torch.allclose(st * st + ct * ct, torch.ones_like(hours_t), atol=1e-6)
    assert torch.isclose(st[0], st[-1], atol=1e-6)
    assert torch.isclose(ct[0], ct[-1], atol=1e-6)
    (st.sum() + ct.sum()).backward()
    assert hours_t.grad is not None and torch.all(torch.isfinite(hours_t.grad))


@pytest.mark.parametrize("toggle_name", ALL_FEATURE_TOGGLES)
def test_feature_encoder_every_toggle_changes_output_columns(
    small_grid: HexGrid,
    small_scenario: ScenarioBundle,
    default_flags: FeatureFlags,
    toggle_name: str,
) -> None:
    encoder = FeatureEncoder()
    x_full, names_full, _ = encoder.encode(
        small_grid,
        small_scenario.static_layer,
        small_scenario.weather_grid,
        default_flags,
    )
    disabled_flags = default_flags.with_disabled(toggle_name)
    x_sub, names_sub, _ = encoder.encode(
        small_grid,
        small_scenario.static_layer,
        small_scenario.weather_grid,
        disabled_flags,
    )
    assert names_sub != names_full
    assert x_sub.shape[0] == small_grid.num_nodes
    assert x_sub.shape[1] < x_full.shape[1]
    assert torch.all(torch.isfinite(x_sub))


def test_feature_encoder_all_disabled_fallback_and_gating_flag_isolation(
    small_grid: HexGrid,
    small_scenario: ScenarioBundle,
    default_flags: FeatureFlags,
) -> None:
    encoder = FeatureEncoder()
    all_off = default_flags.with_disabled(*ALL_FEATURE_TOGGLES)
    x_fb, names_fb, normalizer = encoder.encode(
        small_grid,
        small_scenario.static_layer,
        small_scenario.weather_grid,
        all_off,
    )
    assert x_fb.shape == (small_grid.num_nodes, 2)
    assert len(names_fb) >= 2
    assert torch.all(torch.isfinite(x_fb))

    # Reusing fitted normalizer produces identical encoding.
    x_fb2, names_fb2, _ = encoder.encode(
        small_grid,
        small_scenario.static_layer,
        small_scenario.weather_grid,
        all_off,
        normalizer=normalizer,
    )
    assert names_fb2 == names_fb
    assert torch.allclose(x_fb, x_fb2)

    # Phase 1 gating flags do not alter Phase 3 feature columns.
    x_full, names_full, _ = encoder.encode(
        small_grid,
        small_scenario.static_layer,
        small_scenario.weather_grid,
        default_flags,
    )
    no_gating = default_flags.with_disabled(
        "use_cloud_occlusion_penalty", "use_airport_adsb_clutter_mask"
    )
    x_ng, names_ng, _ = encoder.encode(
        small_grid,
        small_scenario.static_layer,
        small_scenario.weather_grid,
        no_gating,
    )
    assert names_ng == names_full
    assert torch.allclose(x_ng, x_full)


def test_compute_wind_heading_angle_psi_cardinal_cases() -> None:
    psi_head = compute_wind_heading_angle_psi(1.2, 1.2)
    assert math.cos(psi_head) == pytest.approx(1.0, abs=1e-12)

    psi_cross = compute_wind_heading_angle_psi(math.pi / 2.0, 0.0)
    assert math.cos(psi_cross) == pytest.approx(0.0, abs=1e-12)

    psi_tail = compute_wind_heading_angle_psi(math.pi, 0.0)
    assert math.cos(psi_tail) == pytest.approx(-1.0, abs=1e-12)

    bearings = np.array([0.0, math.pi / 2.0, math.pi], dtype=np.float64)
    winds = np.zeros(3, dtype=np.float64)
    psi_arr = compute_wind_heading_angle_psi(bearings, winds)
    assert np.allclose(np.cos(psi_arr), [1.0, 0.0, -1.0], atol=1e-12)

    psi_t = compute_wind_heading_angle_psi(torch.tensor(bearings), torch.tensor(winds))
    assert torch.allclose(
        torch.cos(psi_t), torch.tensor([1.0, 0.0, -1.0], dtype=torch.float64), atol=1e-12
    )


def test_impedance_wind_and_climb_ordering_and_zero_downhill_term() -> None:
    all_off = FeatureFlags().with_disabled(*ALL_FEATURE_TOGGLES)
    wind_only = all_off.with_enabled("use_wind")
    elev_only = all_off.with_enabled("use_elevation")
    model_cfg = ModelConfig()
    fpv = DroneProfile.default_profiles()[DroneClass.FPV_QUADCOPTER]

    # Probe edge bearing for 0 -> 1.
    grid_probe, _, _, e01 = _build_minimal_pair_scenario()
    bearing_deg = math.degrees(float(grid_probe.edge_bearing_rad[e01]))

    def _raw_imp_for_wind(offset_deg: float) -> float:
        g, st, wx, idx01 = _build_minimal_pair_scenario(
            wind_speed_0=12.0,
            wind_from_deg_0=bearing_deg + offset_deg,
        )
        builder = TacticalImpedanceBuilder(g, st, wx, wind_only, model_cfg)
        return float(builder(fpv).raw_impedance[idx01].item())

    imp_head = _raw_imp_for_wind(0.0)
    imp_cross = _raw_imp_for_wind(90.0)
    imp_tail = _raw_imp_for_wind(180.0)
    assert imp_head > imp_cross > imp_tail
    assert imp_cross == pytest.approx(0.0, abs=1e-5)

    # Uphill climb > downhill (exact zero climb term).
    g, st, wx, idx01 = _build_minimal_pair_scenario(elev_0=100.0, elev_1=300.0)
    idx10 = int(np.flatnonzero((g.edge_index[0] == 1) & (g.edge_index[1] == 0))[0])
    elev_builder = TacticalImpedanceBuilder(g, st, wx, elev_only, model_cfg)
    elev_graph = elev_builder(fpv)
    assert float(elev_graph.raw_impedance[idx01].item()) > 0.0
    assert float(elev_graph.raw_impedance[idx10].item()) == pytest.approx(0.0, abs=1e-7)


def test_impedance_class_conditioning_stochasticity_sparse_and_symmetric(
    small_grid: HexGrid,
    small_scenario: ScenarioBundle,
    default_flags: FeatureFlags,
    default_model_config: ModelConfig,
) -> None:
    profiles = small_scenario.drone_profiles
    fpv = profiles[DroneClass.FPV_QUADCOPTER]
    owa = profiles[DroneClass.LONG_RANGE_OWA_FIXED_WING]

    builder = TacticalImpedanceBuilder(
        small_grid,
        small_scenario.static_layer,
        small_scenario.weather_grid,
        default_flags,
        default_model_config,
    )
    g_fpv = builder(fpv)
    g_owa = builder(owa)

    # Class conditioning differentiates raw impedance.
    assert not torch.allclose(g_fpv.raw_impedance, g_owa.raw_impedance)
    assert torch.all(g_fpv.conductance > 0.0)
    assert torch.all(g_owa.conductance > 0.0)

    # Random-walk rows sum to 1.0 within 1e-5.
    row_sums = torch.zeros(small_grid.num_nodes, dtype=g_fpv.random_walk_weights.dtype)
    row_sums = row_sums.scatter_add(0, g_fpv.edge_index[0], g_fpv.random_walk_weights)
    assert torch.allclose(row_sums, torch.ones_like(row_sums), atol=1e-5)

    # Sparse COO and CSR match edge weights exactly.
    coo = g_fpv.to_sparse_coo()
    csr = g_fpv.to_sparse_csr()
    assert coo.shape == (small_grid.num_nodes, small_grid.num_nodes)
    assert csr.shape == (small_grid.num_nodes, small_grid.num_nodes)
    expected_dense = torch.zeros(
        (small_grid.num_nodes, small_grid.num_nodes),
        dtype=g_fpv.random_walk_weights.dtype,
    )
    expected_dense[g_fpv.edge_index[0], g_fpv.edge_index[1]] = g_fpv.random_walk_weights
    assert torch.allclose(coo.to_dense(), expected_dense, atol=1e-6)
    assert torch.allclose(csr.to_dense(), expected_dense, atol=1e-6)

    # Symmetric baseline gives equal reciprocal conductances.
    sym_cfg = default_model_config.model_copy(update={"symmetric_baseline": True})
    sym_builder = TacticalImpedanceBuilder(
        small_grid,
        small_scenario.static_layer,
        small_scenario.weather_grid,
        default_flags,
        sym_cfg,
    )
    g_sym = sym_builder(fpv)
    rev_idx = torch.tensor(small_grid.build_reverse_edge_map(), dtype=torch.long)
    assert torch.allclose(g_sym.conductance, g_sym.conductance[rev_idx], atol=1e-6)


def test_impedance_sparse_memory_bounded_over_1000_cells() -> None:
    grid = HexGrid.from_center(48.46, 35.05, k_ring=19, resolution=8)
    assert grid.num_nodes == 1141

    static_cells = {
        cell: StaticCellLayer(
            h3_cell=cell,
            elevation_m=120.0 + float(idx % 50),
            building_height_m=5.0,
            vegetation_density=0.2,
            land_cover_class=LandCoverClass.OPEN,
            road_proximity=0.3,
            criticality=1.0,
            civilian_airport_proximity=0.0,
            military_airport_proximity=0.0,
        )
        for idx, cell in enumerate(grid.h3_cells)
    }
    weather_cells = {
        cell: WeatherCellState(
            h3_cell=cell,
            wind_speed_mps=12.0,
            wind_from_deg=270.0,
            pressure_hpa=1013.25,
            precipitation_mmh=0.5,
            humidity=0.5,
            temperature_c=15.0,
            cloud_cover=0.2,
        )
        for cell in grid.h3_cells
    }
    builder = TacticalImpedanceBuilder(
        grid=grid,
        static_layer=StaticLayer(cells=static_cells),
        weather_grid=WeatherGrid(timestamp_hours=0.0, cells=weather_cells),
        feature_flags=FeatureFlags(),
        model_config=ModelConfig(),
    )
    fpv = DroneProfile.default_profiles()[DroneClass.FPV_QUADCOPTER]
    imp_graph = builder(fpv)

    n = grid.num_nodes
    dense_float32_bytes = n * n * 4
    assert imp_graph.sparse_memory_bytes() < dense_float32_bytes / 10.0
