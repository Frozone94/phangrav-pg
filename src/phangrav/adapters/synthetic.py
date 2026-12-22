"""Deterministic synthetic theater adapter generating physically realistic UAS scenarios."""

from __future__ import annotations

import math

import numpy as np

from phangrav.adapters.base import BaseAdapter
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
from phangrav.geo.h3_grid import EARTH_RADIUS_KM, HexGrid

_LAND_COVER_COST: dict[LandCoverClass, float] = {
    LandCoverClass.URBAN: 0.50,
    LandCoverClass.FOREST: 0.35,
    LandCoverClass.INDUSTRIAL: 0.40,
    LandCoverClass.OPEN: 0.00,
    LandCoverClass.WATER: -0.15,
}


def _normalize_deg_360(deg: float) -> float:
    """Wrap angle strictly into ``[0.0, 360.0)`` guarding IEEE-754 ``360.0`` edge cases."""
    wrapped = float(deg) % 360.0
    if wrapped >= 360.0 or wrapped < 0.0:
        return 0.0
    return wrapped


def _offset_latlon_km(
    lat_deg: float,
    lon_deg: float,
    dx_km: float,
    dy_km: float,
) -> tuple[float, float]:
    """Offset a WGS84 point by local East/North distances in kilometers."""
    dlat = (float(dy_km) / EARTH_RADIUS_KM) * (180.0 / math.pi)
    cos_lat = max(math.cos(math.radians(float(lat_deg))), 1e-6)
    dlon = (float(dx_km) / (EARTH_RADIUS_KM * cos_lat)) * (180.0 / math.pi)
    new_lat = max(-89.9999, min(89.9999, float(lat_deg) + dlat))
    new_lon = ((float(lon_deg) + dlon + 180.0) % 360.0) - 180.0
    if new_lon >= 180.0:
        new_lon = -180.0
    return new_lat, new_lon


def _diurnal_multiplier(drone_class: DroneClass, hour_of_day: float) -> float:
    """Return bounded diurnal intensity multiplier in ``[0.2, 1.0]`` for hour ``theta``."""
    theta = float(hour_of_day) % 24.0
    if drone_class == DroneClass.FPV_QUADCOPTER:
        # Dawn (theta ~ 6h) and dusk (theta ~ 18h) activity peaks.
        return 0.60 + 0.40 * math.cos((2.0 * math.pi * (theta - 6.0)) / 12.0)
    # Nocturnal rhythm (theta ~ 2h) for long-range OWA fixed-wing salvos.
    return 0.60 + 0.40 * math.cos((2.0 * math.pi * (theta - 2.0)) / 24.0)


def _select_distinct_nearest(
    u: np.ndarray,
    v: np.ndarray,
    targets: list[tuple[float, float]],
    excluded: set[int] | None = None,
) -> list[int]:
    """Pick distinct grid indices nearest to normalized ``(u, v)`` theater anchor points."""
    used = set(excluded or ())
    chosen: list[int] = []
    n_nodes = len(u)
    for tu, tv in targets:
        dists = (u - tu) ** 2 + (v - tv) ** 2
        order = np.argsort(dists)
        picked = None
        for idx in order:
            idx_int = int(idx)
            if idx_int not in used:
                picked = idx_int
                break
        if picked is None:
            picked = int(order[0]) if n_nodes > 0 else 0
        used.add(picked)
        chosen.append(picked)
    return chosen


def _softmax_prob(scores: np.ndarray) -> np.ndarray:
    shifted = scores - np.max(scores)
    exps = np.exp(shifted)
    return exps / np.sum(exps)


class SyntheticAdapter(BaseAdapter):
    """Zero-cost synthetic theater generator exercising all five PhanGrav - PG phases."""

    def __init__(
        self,
        seed: int = 42,
        k_ring: int = 3,
        center_lat: float = 48.46,
        center_lon: float = 35.05,
        time_horizon_hours: float = 72.0,
        disinformation_rate: float = 0.3,
        target_true_events: int = 140,
        horizon_delta_t: float = 2.0,
    ) -> None:
        if not (0.0 <= disinformation_rate <= 1.0):
            raise ValueError(
                f"disinformation_rate must be in [0.0, 1.0], got {disinformation_rate!r}"
            )
        if not (math.isfinite(time_horizon_hours) and time_horizon_hours > 0.0):
            raise ValueError(
                f"time_horizon_hours must be finite and > 0, got {time_horizon_hours!r}"
            )
        if target_true_events < 0:
            raise ValueError(
                f"target_true_events must be >= 0, got {target_true_events!r}"
            )
        if not (math.isfinite(horizon_delta_t) and horizon_delta_t > 0.0):
            raise ValueError(
                f"horizon_delta_t must be finite and > 0, got {horizon_delta_t!r}"
            )

        self.seed = int(seed)
        self.k_ring = int(k_ring)
        self.center_lat = float(center_lat)
        self.center_lon = float(center_lon)
        self.time_horizon_hours = float(time_horizon_hours)
        self.disinformation_rate = float(disinformation_rate)
        self.target_true_events = int(target_true_events)
        self.horizon_delta_t = float(horizon_delta_t)

        self._rng = np.random.default_rng(self.seed)
        self._grid = HexGrid.from_center(
            center_lat=self.center_lat,
            center_lon=self.center_lon,
            k_ring=self.k_ring,
            resolution=8,
        )
        self._drone_profiles = DroneProfile.default_profiles()

        (
            self._static_layer,
            self._weather_grid,
            arrays,
            hubs,
        ) = self._build_theater_layers()

        (
            self._events,
            self._pings,
            self._true_class_intensities,
        ) = self._simulate_events_and_telemetry(arrays, hubs)

    def _build_theater_layers(
        self,
    ) -> tuple[StaticLayer, WeatherGrid, dict[str, np.ndarray], dict[str, int]]:
        rng = self._rng
        grid = self._grid
        n_nodes = grid.num_nodes

        x_km = grid.centroids_km[:, 0]
        y_km = grid.centroids_km[:, 1]
        radius_km = max(float(np.max(np.hypot(x_km, y_km))), 1.0)
        u = x_km / radius_km
        v = y_km / radius_km

        # Bare-earth DEM (80-420m): western valley rising to center/east ridge.
        ridge = np.exp(-(((u - 0.38) ** 2) / 0.22 + ((v - 0.08) ** 2) / 0.55))
        west_east_slope = 0.5 * (u + 1.0)
        elev = (
            85.0
            + 185.0 * ridge
            + 120.0 * west_east_slope
            + 18.0 * np.sin(2.5 * u) * np.cos(2.5 * v)
            + rng.normal(0.0, 6.0, size=n_nodes)
        )
        elev = np.clip(elev, 80.0, 420.0)

        # Prevailing synoptic wind ~11-15 m/s from WNW (285 deg) with gentle spatial curl.
        wind_speed = (
            11.2
            + 2.8 * (0.5 + 0.5 * np.sin(1.4 * u + 0.9 * v))
            + rng.normal(0.0, 0.30, size=n_nodes)
        )
        wind_speed = np.clip(wind_speed, 10.5, 15.5)
        wind_from_raw = (
            285.0
            + 14.0 * np.sin(1.1 * v - 0.6 * u)
            + rng.normal(0.0, 2.5, size=n_nodes)
        )
        wind_from_deg = np.array([_normalize_deg_360(a) for a in wind_from_raw], dtype=np.float64)

        # Urban DSM building cluster near center-south.
        urban_bump = np.exp(-(((u - 0.05) ** 2 + (v + 0.10) ** 2) / 0.11))
        bldg = np.clip(48.0 * urban_bump + rng.uniform(0.0, 3.0, size=n_nodes), 0.0, 48.0)

        # Forest canopy zone in the north/northeast.
        forest_bump = np.exp(-(((u + 0.10) ** 2) / 0.28 + ((v - 0.58) ** 2) / 0.14))
        veg = np.clip(
            0.88 * forest_bump
            + 0.08 * (1.0 - urban_bump)
            + rng.uniform(0.0, 0.04, size=n_nodes),
            0.0,
            0.92,
        )

        # Arterial road staging corridor entering from western approach.
        road_dist = np.abs(v - (-0.12 + 0.08 * np.sin(2.0 * u)))
        west_approach = 1.0 / (1.0 + np.exp(4.0 * (u - 0.15)))
        road = np.clip(
            west_approach * np.exp(-(road_dist**2) / 0.06) + 0.15 * urban_bump,
            0.0,
            1.0,
        )

        # 3 high-criticality infrastructure hubs (7.5-10.0 vs baseline ~1.0).
        hvt_indices = _select_distinct_nearest(
            u,
            v,
            targets=[
                (0.55, 0.25),   # HVT 1: east-central power substation
                (0.15, -0.62),  # HVT 2: south logistics depot
                (-0.52, 0.05),  # HVT 3: west-central command/radar hub
            ],
        )
        crit = 1.0 + rng.uniform(0.0, 0.45, size=n_nodes) + 0.8 * urban_bump
        hvt_values = (10.0, 8.8, 7.8)
        for idx, val in zip(hvt_indices, hvt_values):
            crit[idx] = val

        # Civilian airport (northwest, separated from HVTs and military airbase).
        civ_idx = _select_distinct_nearest(
            u, v, targets=[(-0.58, 0.62)], excluded=set(hvt_indices)
        )[0]
        d_civ_sq = (u - u[civ_idx]) ** 2 + (v - v[civ_idx]) ** 2
        civ_air = np.exp(-d_civ_sq / 0.08)
        civ_air = np.clip(civ_air / max(float(civ_air[civ_idx]), 1e-6), 0.0, 1.0)

        # Military airbase hub (southeast, distant from civilian airport).
        mil_idx = _select_distinct_nearest(
            u, v, targets=[(0.62, -0.55)], excluded=set(hvt_indices) | {civ_idx}
        )[0]
        d_mil_sq = (u - u[mil_idx]) ** 2 + (v - v[mil_idx]) ** 2
        mil_air = np.exp(-d_mil_sq / 0.09)
        mil_air = np.clip(mil_air / max(float(mil_air[mil_idx]), 1e-6), 0.0, 1.0)

        # Discrete land cover classes.
        land_cover_list: list[LandCoverClass] = []
        for i in range(n_nodes):
            if (u[i] < -0.65 and v[i] < -0.45) or (v[i] < -0.78 and u[i] < -0.15):
                lc = LandCoverClass.WATER
            elif bldg[i] > 24.0:
                lc = LandCoverClass.URBAN
            elif mil_air[i] > 0.60 or civ_air[i] > 0.60 or crit[i] >= 7.5:
                lc = LandCoverClass.INDUSTRIAL
            elif veg[i] > 0.52:
                lc = LandCoverClass.FOREST
            else:
                lc = LandCoverClass.OPEN
            land_cover_list.append(lc)

        # Weather layers: cloud front + rain squall + temp gradient; mild near-noise pressure/humidity.
        cloud_front = 1.0 / (1.0 + np.exp(-5.0 * (0.75 * u + 0.65 * v - 0.22)))
        cloud = np.clip(
            0.06 + 0.88 * cloud_front + rng.normal(0.0, 0.03, size=n_nodes),
            0.05,
            0.95,
        )
        rain = np.clip(
            14.0 * np.exp(-(((u - 0.22) ** 2 + (v - 0.42) ** 2) / 0.09))
            + rng.uniform(0.0, 0.2, size=n_nodes),
            0.0,
            14.0,
        )
        temp = np.clip(
            14.0 - 10.5 * v + 1.5 * u + rng.normal(0.0, 0.4, size=n_nodes),
            2.0,
            26.0,
        )
        pressure = np.clip(1013.5 + rng.normal(0.0, 1.0, size=n_nodes), 1011.0, 1016.0)
        humidity = np.clip(0.53 + rng.normal(0.0, 0.02, size=n_nodes), 0.48, 0.58)

        static_cells: dict[str, StaticCellLayer] = {}
        weather_cells: dict[str, WeatherCellState] = {}
        for i, cell in enumerate(grid.h3_cells):
            static_cells[cell] = StaticCellLayer(
                h3_cell=cell,
                elevation_m=float(elev[i]),
                building_height_m=float(bldg[i]),
                vegetation_density=float(veg[i]),
                land_cover_class=land_cover_list[i],
                road_proximity=float(road[i]),
                criticality=float(crit[i]),
                civilian_airport_proximity=float(civ_air[i]),
                military_airport_proximity=float(mil_air[i]),
            )
            weather_cells[cell] = WeatherCellState(
                h3_cell=cell,
                wind_speed_mps=float(wind_speed[i]),
                wind_from_deg=float(wind_from_deg[i]),
                pressure_hpa=float(pressure[i]),
                precipitation_mmh=float(rain[i]),
                humidity=float(humidity[i]),
                temperature_c=float(temp[i]),
                cloud_cover=float(cloud[i]),
            )

        arrays = {
            "elev": elev,
            "wind_speed": wind_speed,
            "wind_from_rad": np.radians(wind_from_deg),
            "bldg": bldg,
            "veg": veg,
            "lc_cost": np.array([_LAND_COVER_COST[lc] for lc in land_cover_list], dtype=np.float64),
            "road": road,
            "crit": crit,
            "civ_air": civ_air,
            "mil_air": mil_air,
            "cloud": cloud,
            "rain": rain,
            "temp": temp,
        }
        hubs = {
            "hvt_1": hvt_indices[0],
            "hvt_2": hvt_indices[1] if len(hvt_indices) > 1 else hvt_indices[0],
            "hvt_3": hvt_indices[2] if len(hvt_indices) > 2 else hvt_indices[0],
            "civ_airport": civ_idx,
            "mil_airbase": mil_idx,
        }
        return StaticLayer(cells=static_cells), WeatherGrid(
            timestamp_hours=0.0, cells=weather_cells
        ), arrays, hubs

    def _build_sparse_transition_rows(
        self,
        drone_class: DroneClass,
        arrays: dict[str, np.ndarray],
    ) -> tuple[list[np.ndarray], list[np.ndarray]]:
        """Build O(E) outgoing sparse Boltzmann random-walk transition lists per node."""
        grid = self._grid
        n_nodes = grid.num_nodes
        num_edges = grid.num_edges
        if num_edges == 0:
            empty_i = np.empty((0,), dtype=np.int64)
            empty_w = np.empty((0,), dtype=np.float64)
            return [empty_i.copy() for _ in range(n_nodes)], [
                empty_w.copy() for _ in range(n_nodes)
            ]

        profile = self._drone_profiles[drone_class]
        src = grid.edge_index[0]
        dst = grid.edge_index[1]

        climb_pos = np.maximum(0.0, arrays["elev"][dst] - arrays["elev"][src]) / 100.0
        psi_ij = grid.edge_bearing_rad - arrays["wind_from_rad"][src]
        wind_head = ((arrays["wind_speed"][src] / 10.0) ** 2) * np.cos(psi_ij)
        dsm_term = arrays["bldg"][dst] / 50.0
        veg_term = arrays["veg"][dst]
        lc_term = arrays["lc_cost"][dst]
        precip_term = arrays["rain"][src] / 5.0
        temp_term = np.abs(arrays["temp"][src] - 15.0) / 20.0
        road_term = -arrays["road"][src]
        crit_term = -arrays["crit"][dst] / 10.0
        airport_term = 0.5 * arrays["civ_air"][dst] - 0.4 * arrays["mil_air"][dst]

        # Pressure and humidity are intentionally excluded from true physics (zero-ROI noise feeds).
        if drone_class == DroneClass.FPV_QUADCOPTER:
            w_true = (
                0.75 * profile.climb_sensitivity * climb_pos
                + 0.70 * profile.wind_drag_factor * wind_head
                + 0.65 * profile.dsm_obstacle_sensitivity * dsm_term
                + 0.35 * veg_term
                + 0.30 * lc_term
                + 0.55 * profile.rain_degradation * precip_term
                + 0.20 * profile.temp_degradation * temp_term
                + 0.85 * profile.road_staging_affinity * road_term
                + 0.35 * crit_term
                + 0.25 * airport_term
            )
        else:
            w_true = (
                0.45 * profile.climb_sensitivity * climb_pos
                + 0.55 * profile.wind_drag_factor * wind_head
                + 0.20 * profile.dsm_obstacle_sensitivity * dsm_term
                + 0.15 * lc_term
                + 0.25 * profile.rain_degradation * precip_term
                + 0.10 * profile.temp_degradation * temp_term
                + 0.20 * profile.road_staging_affinity * road_term
                + 1.35 * crit_term
                + 0.80 * airport_term
            )

        conductance = np.exp(-np.clip(w_true, -10.0, 10.0))

        row_dst_lists: list[list[int]] = [[] for _ in range(n_nodes)]
        row_val_lists: list[list[float]] = [[] for _ in range(n_nodes)]
        for e in range(num_edges):
            i = int(src[e])
            row_dst_lists[i].append(int(dst[e]))
            row_val_lists[i].append(float(conductance[e]))

        out_dst: list[np.ndarray] = []
        out_weights: list[np.ndarray] = []
        for i in range(n_nodes):
            if not row_dst_lists[i]:
                out_dst.append(np.empty((0,), dtype=np.int64))
                out_weights.append(np.empty((0,), dtype=np.float64))
            else:
                vals = np.asarray(row_val_lists[i], dtype=np.float64)
                vals = vals / max(float(np.sum(vals)), 1e-12)
                out_dst.append(np.asarray(row_dst_lists[i], dtype=np.int64))
                out_weights.append(vals)
        return out_dst, out_weights

    def _simulate_events_and_telemetry(
        self,
        arrays: dict[str, np.ndarray],
        hubs: dict[str, int],
    ) -> tuple[list[EventRecord], list[TelemetryPing], dict[DroneClass, list[float]]]:
        rng = self._rng
        grid = self._grid
        n_nodes = grid.num_nodes
        t_horizon = self.time_horizon_hours
        t_eval = t_horizon + self.horizon_delta_t

        # Spatial baseline distributions s_c (sum to 1).
        fpv_scores = (
            2.4 * arrays["road"]
            + 0.25 * (arrays["crit"] / 10.0)
            - 1.1 * (arrays["bldg"] / 50.0)
            - 0.85 * (arrays["rain"] / 14.0)
            - 0.65 * ((arrays["elev"] - 80.0) / 340.0)
            - 0.9 * arrays["civ_air"]
        )
        s_fpv = _softmax_prob(fpv_scores)

        owa_scores = (
            2.9 * (arrays["crit"] / 10.0)
            + 2.2 * arrays["mil_air"]
            - 0.25 * (arrays["bldg"] / 50.0)
            - 1.1 * arrays["civ_air"]
            - 0.25 * (arrays["rain"] / 14.0)
        )
        s_owa = _softmax_prob(owa_scores)

        # Subcritical Hawkes parameters (spectral radius < 0.70 for both classes).
        delta_map = {
            DroneClass.FPV_QUADCOPTER: 0.70,
            DroneClass.LONG_RANGE_OWA_FIXED_WING: 0.55,
        }
        a_self_map = {
            DroneClass.FPV_QUADCOPTER: 0.18,
            DroneClass.LONG_RANGE_OWA_FIXED_WING: 0.10,
        }
        a_diff_map = {
            DroneClass.FPV_QUADCOPTER: 0.28,
            DroneClass.LONG_RANGE_OWA_FIXED_WING: 0.12,
        }
        branch_ratio_map = {
            DroneClass.FPV_QUADCOPTER: 0.65,
            DroneClass.LONG_RANGE_OWA_FIXED_WING: 0.60,
        }

        # Non-local multi-vector salvo links for fixed-wing OWA (hub_1 <-> hub_3, mil_airbase -> hub_1).
        hub_1 = hubs["hvt_1"]
        hub_3 = hubs["hvt_3"]
        mil_base = hubs["mil_airbase"]
        salvo_links: dict[int, list[tuple[int, float]]] = {}
        if hub_1 != hub_3:
            salvo_links[hub_1] = [(hub_3, 0.16)]
            salvo_links[hub_3] = [(hub_1, 0.16)]
        if mil_base != hub_1:
            salvo_links.setdefault(mil_base, []).append((hub_1, 0.15))

        spatial_map = {
            DroneClass.FPV_QUADCOPTER: s_fpv,
            DroneClass.LONG_RANGE_OWA_FIXED_WING: s_owa,
        }
        target_split = {
            DroneClass.FPV_QUADCOPTER: 0.58 * self.target_true_events,
            DroneClass.LONG_RANGE_OWA_FIXED_WING: 0.42 * self.target_true_events,
        }

        true_tuples: list[tuple[float, int, DroneClass]] = []
        true_class_intensities: dict[DroneClass, list[float]] = {}
        max_events_per_class = max(5 * max(self.target_true_events, 1), 1000)

        for dc in (DroneClass.FPV_QUADCOPTER, DroneClass.LONG_RANGE_OWA_FIXED_WING):
            s_c = spatial_map[dc]
            delta_c = delta_map[dc]
            a_self = a_self_map[dc]
            a_diff = a_diff_map[dc]
            out_dst, out_w = self._build_sparse_transition_rows(dc, arrays)

            avg_diurnal = 0.60
            mu_scale = (
                target_split[dc] * (1.0 - branch_ratio_map[dc]) / (avg_diurnal * t_horizon)
            )
            r_state = np.zeros(n_nodes, dtype=np.float64)
            t_curr = 0.0
            class_count = 0

            if mu_scale > 0.0:
                while class_count < max_events_per_class:
                    lam_bar = mu_scale + float(np.sum(r_state))
                    if lam_bar <= 1e-12:
                        break
                    dt = float(rng.exponential(1.0 / lam_bar))
                    t_cand = t_curr + dt
                    if t_cand >= t_horizon:
                        break
                    r_state = r_state * math.exp(-delta_c * dt)
                    lam_vec = mu_scale * _diurnal_multiplier(dc, t_cand) * s_c + r_state
                    lam_total = float(np.sum(lam_vec))
                    accept_prob = min(1.0, max(0.0, lam_total / lam_bar))
                    t_curr = t_cand
                    if rng.random() <= accept_prob and lam_total > 0.0:
                        probs = lam_vec / lam_total
                        node_idx = int(rng.choice(n_nodes, p=probs))
                        true_tuples.append((t_cand, node_idx, dc))
                        class_count += 1

                        # Sparse forward excitation update along outgoing Boltzmann edges.
                        r_state[node_idx] += a_self
                        nbrs = out_dst[node_idx]
                        if nbrs.size > 0:
                            r_state[nbrs] += a_diff * out_w[node_idx]
                        if dc == DroneClass.LONG_RANGE_OWA_FIXED_WING:
                            for tgt, weight in salvo_links.get(node_idx, ()):
                                r_state[tgt] += weight

            # Exact ground-truth horizon intensity at T + delta_t (normalized positive vector).
            r_eval = r_state * math.exp(-delta_c * (t_eval - t_curr))
            lam_eval = mu_scale * _diurnal_multiplier(dc, t_eval) * s_c + r_eval
            lam_eval = np.maximum(lam_eval, 1e-12)
            true_class_intensities[dc] = (lam_eval / float(np.sum(lam_eval))).tolist()

        true_tuples.sort(key=lambda item: item[0])

        events: list[EventRecord] = []
        pings: list[TelemetryPing] = []
        ping_counter = 0

        # Build true Tier 1 EventRecords and correlated Tier 2 TelemetryPings.
        for idx, (t_ev, cell_idx, dc) in enumerate(true_tuples):
            base_lat = float(grid.centroids_latlon[cell_idx, 0])
            base_lon = float(grid.centroids_latlon[cell_idx, 1])
            ev_lat, ev_lon = _offset_latlon_km(
                base_lat,
                base_lon,
                float(rng.normal(0.0, 0.08)),
                float(rng.normal(0.0, 0.08)),
            )
            ev_cell = grid.quantize_point(ev_lat, ev_lon, snap_to_grid=True)
            profile = self._drone_profiles[dc]
            c_cloud = float(arrays["cloud"][cell_idx])

            if dc == DroneClass.FPV_QUADCOPTER:
                subject = "fpv_team"
                relation = "launched_strike_near"
                raw_text = f"Spotter report: FPV quadcopter activity near {ev_cell}"
            else:
                subject = "owa_salvo"
                relation = "targeted_sector"
                raw_text = f"Observer report: long-range OWA fixed-wing transit over {ev_cell}"

            events.append(
                EventRecord(
                    event_id=f"true_{idx:05d}",
                    timestamp_hours=float(t_ev),
                    lat=ev_lat,
                    lon=ev_lon,
                    h3_cell=ev_cell,
                    subject=subject,
                    relation=relation,
                    target=ev_cell,
                    drone_class=dc,
                    raw_text=raw_text,
                    prior_confidence=float(rng.uniform(0.40, 0.68)),
                    is_ground_truth=True,
                )
            )

            # SAR: cloud-penetrating high detection reliability (~0.88).
            if rng.random() < 0.88:
                p_lat, p_lon = _offset_latlon_km(
                    ev_lat,
                    ev_lon,
                    float(rng.normal(0.0, 0.09)),
                    float(rng.normal(0.0, 0.09)),
                )
                p_time = max(0.0, float(t_ev + rng.normal(0.0, 0.025)))
                pings.append(
                    TelemetryPing(
                        ping_id=f"ping_{ping_counter:06d}",
                        timestamp_hours=p_time,
                        lat=p_lat,
                        lon=p_lon,
                        modality=TelemetryModality.SAR,
                        signal_strength=float(np.clip(rng.uniform(0.68, 0.96), 0.0, 1.0)),
                        spatial_sigma_km=float(rng.uniform(0.18, 0.28)),
                        temporal_sigma_hours=float(rng.uniform(0.04, 0.08)),
                        is_civilian_clutter=False,
                    )
                )
                ping_counter += 1

            # Thermal: attenuated and spatially degraded under heavy cloud cover.
            p_thermal_det = profile.thermal_signature * (1.0 - 0.75 * c_cloud)
            if rng.random() < p_thermal_det:
                jitter_scale = 0.08 + 0.14 * c_cloud
                p_lat, p_lon = _offset_latlon_km(
                    ev_lat,
                    ev_lon,
                    float(rng.normal(0.0, jitter_scale)),
                    float(rng.normal(0.0, jitter_scale)),
                )
                p_time = max(0.0, float(t_ev + rng.normal(0.0, 0.03)))
                sig = profile.thermal_signature * (1.0 - 0.35 * c_cloud) + float(
                    rng.uniform(0.08, 0.20)
                )
                pings.append(
                    TelemetryPing(
                        ping_id=f"ping_{ping_counter:06d}",
                        timestamp_hours=p_time,
                        lat=p_lat,
                        lon=p_lon,
                        modality=TelemetryModality.THERMAL,
                        signal_strength=float(np.clip(sig, 0.15, 1.0)),
                        spatial_sigma_km=float((0.20 + 0.18 * c_cloud) * rng.uniform(0.9, 1.15)),
                        temporal_sigma_hours=float(rng.uniform(0.05, 0.09)),
                        is_civilian_clutter=False,
                    )
                )
                ping_counter += 1

            # ADS-B: higher signature for OWA fixed-wing, low for FPV quadcopter.
            p_adsb_det = 0.70 if dc == DroneClass.LONG_RANGE_OWA_FIXED_WING else 0.25
            if rng.random() < p_adsb_det:
                p_lat, p_lon = _offset_latlon_km(
                    ev_lat,
                    ev_lon,
                    float(rng.normal(0.0, 0.08)),
                    float(rng.normal(0.0, 0.08)),
                )
                p_time = max(0.0, float(t_ev + rng.normal(0.0, 0.02)))
                pings.append(
                    TelemetryPing(
                        ping_id=f"ping_{ping_counter:06d}",
                        timestamp_hours=p_time,
                        lat=p_lat,
                        lon=p_lon,
                        modality=TelemetryModality.ADSB,
                        signal_strength=float(np.clip(rng.uniform(0.65, 0.95), 0.0, 1.0)),
                        spatial_sigma_km=float(rng.uniform(0.16, 0.26)),
                        temporal_sigma_hours=float(rng.uniform(0.04, 0.07)),
                        is_civilian_clutter=False,
                    )
                )
                ping_counter += 1

        # Inject uncorroborated Tier 1 disinformation claims matching exact disinformation_rate.
        n_true = len(true_tuples)
        if self.disinformation_rate == 0.0:
            n_fake = 0
        elif self.disinformation_rate == 1.0:
            n_fake = max(1, self.target_true_events)
        else:
            n_fake = int(
                round(n_true * self.disinformation_rate / (1.0 - self.disinformation_rate))
            )

        civ_cells = np.flatnonzero(arrays["civ_air"] > 0.35).tolist() or [hubs["civ_airport"]]
        cloud_cells = np.flatnonzero(arrays["cloud"] > 0.65).tolist()
        if not cloud_cells:
            top_k = max(1, n_nodes // 4)
            cloud_cells = np.argsort(arrays["cloud"])[-top_k:].tolist()
        other_set = set(range(n_nodes)) - set(civ_cells) - set(cloud_cells)
        other_cells = sorted(other_set) if other_set else list(range(n_nodes))

        t_lo = min(0.05, 0.1 * t_horizon)
        t_hi = max(t_lo + 1e-3, t_horizon - t_lo)
        dc_choices = (DroneClass.FPV_QUADCOPTER, DroneClass.LONG_RANGE_OWA_FIXED_WING)

        for idx in range(n_fake):
            u_bucket = float(rng.random())
            if u_bucket < 0.35:
                zone = "civ_airport"
                cell_idx = int(civ_cells[int(rng.integers(0, len(civ_cells)))])
            elif u_bucket < 0.70:
                zone = "cloud_front"
                cell_idx = int(cloud_cells[int(rng.integers(0, len(cloud_cells)))])
            else:
                zone = "background"
                cell_idx = int(other_cells[int(rng.integers(0, len(other_cells)))])

            t_fake = float(rng.uniform(t_lo, t_hi))
            base_lat = float(grid.centroids_latlon[cell_idx, 0])
            base_lon = float(grid.centroids_latlon[cell_idx, 1])
            fake_lat, fake_lon = _offset_latlon_km(
                base_lat,
                base_lon,
                float(rng.normal(0.0, 0.08)),
                float(rng.normal(0.0, 0.08)),
            )
            fake_cell = grid.quantize_point(fake_lat, fake_lon, snap_to_grid=True)
            fake_dc = dc_choices[int(rng.integers(0, 2))]

            events.append(
                EventRecord(
                    event_id=f"fake_{idx:05d}",
                    timestamp_hours=t_fake,
                    lat=fake_lat,
                    lon=fake_lon,
                    h3_cell=fake_cell,
                    subject="unverified_source",
                    relation="alleged_strike_near",
                    target=fake_cell,
                    drone_class=fake_dc,
                    raw_text=f"Unverified channel claim: drone strike reported near {fake_cell}",
                    prior_confidence=float(rng.uniform(0.32, 0.58)),
                    is_ground_truth=False,
                )
            )

            # Commercial ADS-B clutter near civilian airport fake claims stresses airport gating.
            if zone == "civ_airport" and rng.random() < 0.80:
                p_lat, p_lon = _offset_latlon_km(
                    fake_lat,
                    fake_lon,
                    float(rng.normal(0.0, 0.14)),
                    float(rng.normal(0.0, 0.14)),
                )
                p_time = max(0.0, float(t_fake + rng.normal(0.0, 0.04)))
                pings.append(
                    TelemetryPing(
                        ping_id=f"ping_{ping_counter:06d}",
                        timestamp_hours=p_time,
                        lat=p_lat,
                        lon=p_lon,
                        modality=TelemetryModality.ADSB,
                        signal_strength=float(rng.uniform(0.60, 0.88)),
                        spatial_sigma_km=float(rng.uniform(0.20, 0.30)),
                        temporal_sigma_hours=float(rng.uniform(0.05, 0.09)),
                        is_civilian_clutter=True,
                    )
                )
                ping_counter += 1

            # Noisy thermal false alarms under heavy cloud cover stress cloud-occlusion gating.
            if zone == "cloud_front" and rng.random() < 0.75:
                p_lat, p_lon = _offset_latlon_km(
                    fake_lat,
                    fake_lon,
                    float(rng.normal(0.0, 0.15)),
                    float(rng.normal(0.0, 0.15)),
                )
                p_time = max(0.0, float(t_fake + rng.normal(0.0, 0.04)))
                pings.append(
                    TelemetryPing(
                        ping_id=f"ping_{ping_counter:06d}",
                        timestamp_hours=p_time,
                        lat=p_lat,
                        lon=p_lon,
                        modality=TelemetryModality.THERMAL,
                        signal_strength=float(rng.uniform(0.45, 0.72)),
                        spatial_sigma_km=float(rng.uniform(0.22, 0.34)),
                        temporal_sigma_hours=float(rng.uniform(0.05, 0.10)),
                        is_civilian_clutter=False,
                    )
                )
                ping_counter += 1

        # Ambient background routine commercial ADS-B clutter around civilian airport.
        n_ambient_adsb = max(12, int(0.25 * max(n_true, 40)))
        for _ in range(n_ambient_adsb):
            cell_idx = int(civ_cells[int(rng.integers(0, len(civ_cells)))])
            base_lat = float(grid.centroids_latlon[cell_idx, 0])
            base_lon = float(grid.centroids_latlon[cell_idx, 1])
            p_lat, p_lon = _offset_latlon_km(
                base_lat,
                base_lon,
                float(rng.normal(0.0, 0.35)),
                float(rng.normal(0.0, 0.35)),
            )
            pings.append(
                TelemetryPing(
                    ping_id=f"ping_{ping_counter:06d}",
                    timestamp_hours=float(rng.uniform(0.0, t_horizon)),
                    lat=p_lat,
                    lon=p_lon,
                    modality=TelemetryModality.ADSB,
                    signal_strength=float(rng.uniform(0.55, 0.90)),
                    spatial_sigma_km=float(rng.uniform(0.20, 0.32)),
                    temporal_sigma_hours=float(rng.uniform(0.05, 0.10)),
                    is_civilian_clutter=True,
                )
            )
            ping_counter += 1

        # Ambient noisy thermal false alarms concentrated in high-cloud-cover cells.
        n_ambient_thermal = max(10, int(0.20 * max(n_true, 40)))
        for _ in range(n_ambient_thermal):
            cell_idx = int(cloud_cells[int(rng.integers(0, len(cloud_cells)))])
            base_lat = float(grid.centroids_latlon[cell_idx, 0])
            base_lon = float(grid.centroids_latlon[cell_idx, 1])
            p_lat, p_lon = _offset_latlon_km(
                base_lat,
                base_lon,
                float(rng.normal(0.0, 0.35)),
                float(rng.normal(0.0, 0.35)),
            )
            pings.append(
                TelemetryPing(
                    ping_id=f"ping_{ping_counter:06d}",
                    timestamp_hours=float(rng.uniform(0.0, t_horizon)),
                    lat=p_lat,
                    lon=p_lon,
                    modality=TelemetryModality.THERMAL,
                    signal_strength=float(rng.uniform(0.35, 0.65)),
                    spatial_sigma_km=float(rng.uniform(0.24, 0.36)),
                    temporal_sigma_hours=float(rng.uniform(0.06, 0.11)),
                    is_civilian_clutter=False,
                )
            )
            ping_counter += 1

        events.sort(key=lambda e: e.timestamp_hours)
        pings.sort(key=lambda p: p.timestamp_hours)
        return events, pings, true_class_intensities

    def get_grid(self) -> HexGrid:
        """Return the constructed H3 Resolution 8 HexGrid."""
        return self._grid

    def get_hex_cells(self) -> list[str]:
        return list(self._grid.h3_cells)

    def get_static_layer(self) -> StaticLayer:
        return self._static_layer

    def get_weather_grid(self) -> WeatherGrid:
        return self._weather_grid

    def get_drone_profiles(self) -> dict[DroneClass, DroneProfile]:
        return dict(self._drone_profiles)

    def get_events(self) -> list[EventRecord]:
        return list(self._events)

    def get_telemetry_pings(self) -> list[TelemetryPing]:
        return list(self._pings)

    def get_time_horizon_hours(self) -> float:
        return self.time_horizon_hours

    def get_true_class_intensities(self) -> dict[DroneClass, list[float]] | None:
        return {dc: list(vals) for dc, vals in self._true_class_intensities.items()}
