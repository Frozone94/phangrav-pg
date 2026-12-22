"""Directional terrain/weather impedance field and Boltzmann random-walk graph builder."""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from phangrav.adapters.schemas import (
    DroneClass,
    DroneProfile,
    LandCoverClass,
    StaticLayer,
    WeatherGrid,
)
from phangrav.config import FeatureFlags, ModelConfig
from phangrav.geo.h3_grid import HexGrid

PARAM_NAMES: tuple[str, ...] = (
    "elevation_alpha",
    "wind_beta",
    "dsm_buildings",
    "vegetation",
    "land_cover",
    "pressure",
    "precipitation",
    "humidity",
    "temperature",
    "cloud_cover",
    "roads",
    "critical_infra",
    "airports",
)

_LAND_COVER_COST: dict[LandCoverClass, float] = {
    LandCoverClass.URBAN: 0.50,
    LandCoverClass.FOREST: 0.35,
    LandCoverClass.INDUSTRIAL: 0.40,
    LandCoverClass.OPEN: 0.00,
    LandCoverClass.WATER: -0.15,
}


def _is_torch_tensor(value: Any) -> bool:
    torch_mod = sys.modules.get("torch")
    if torch_mod is None:
        return False
    return isinstance(value, torch_mod.Tensor)


def compute_wind_heading_angle_psi(edge_bearing_rad: Any, wind_from_rad: Any) -> Any:
    """Compute wind-to-heading angle ``psi = edge_bearing_rad - wind_from_rad``.

    Pure headwind (``psi = 0``) gives ``cos(psi) = +1`` (maximum drag impedance);
    pure tailwind (``psi = pi``) gives ``cos(psi) = -1`` (flight assist).
    """
    if _is_torch_tensor(edge_bearing_rad) or _is_torch_tensor(wind_from_rad):
        return edge_bearing_rad - wind_from_rad
    if (
        isinstance(edge_bearing_rad, (int, float))
        and not isinstance(edge_bearing_rad, bool)
        and isinstance(wind_from_rad, (int, float))
        and not isinstance(wind_from_rad, bool)
    ):
        return float(edge_bearing_rad) - float(wind_from_rad)
    return np.asarray(edge_bearing_rad, dtype=np.float64) - np.asarray(
        wind_from_rad, dtype=np.float64
    )


@dataclass
class ImpedanceGraph:
    """Sparse directed Boltzmann conductance and random-walk transition graph."""

    edge_index: torch.Tensor
    raw_impedance: torch.Tensor
    conductance: torch.Tensor
    random_walk_weights: torch.Tensor
    num_nodes: int

    def to_sparse_coo(self) -> torch.Tensor:
        """Return coalesced ``(N, N)`` sparse COO random-walk transition matrix."""
        return torch.sparse_coo_tensor(
            self.edge_index,
            self.random_walk_weights,
            size=(self.num_nodes, self.num_nodes),
            dtype=self.random_walk_weights.dtype,
            device=self.random_walk_weights.device,
        ).coalesce()

    def to_sparse_csr(self) -> torch.Tensor:
        """Return ``(N, N)`` sparse CSR random-walk transition matrix."""
        return self.to_sparse_coo().to_sparse_csr()

    def sparse_memory_bytes(self) -> int:
        """Return exact byte footprint of sparse edge indices and edge weights."""
        return int(
            self.edge_index.numel() * self.edge_index.element_size()
            + self.random_walk_weights.numel() * self.random_walk_weights.element_size()
            + self.raw_impedance.numel() * self.raw_impedance.element_size()
            + self.conductance.numel() * self.conductance.element_size()
        )


def _softplus_inverse(target: float) -> float:
    return math.log(math.expm1(max(target, 1e-6)))


class TacticalImpedanceBuilder(nn.Module):
    """Differentiable physical impedance builder producing sparse Boltzmann graphs.

    Core Report §5.1 coefficients (``elevation_alpha`` and ``wind_beta``) are
    strictly non-negative via ``F.softplus``. Optional topology, meteorology, and
    infrastructure extension coefficients are signed so L1 regularization shrinks
    irrelevant feeds cleanly toward zero.
    """

    def __init__(
        self,
        grid: HexGrid,
        static_layer: StaticLayer,
        weather_grid: WeatherGrid,
        feature_flags: FeatureFlags,
        model_config: ModelConfig,
        class_keys: Sequence[str] | None = None,
    ) -> None:
        super().__init__()
        self.num_nodes = grid.num_nodes
        self.num_edges = grid.num_edges
        self.feature_flags = feature_flags
        self.model_config = model_config
        self.param_names = PARAM_NAMES

        if model_config.class_conditioned:
            if class_keys is not None and len(class_keys) > 0:
                keys = list(
                    dict.fromkeys(
                        k.value if isinstance(k, DroneClass) else str(k)
                        for k in class_keys
                    )
                )
            else:
                keys = [
                    DroneClass.FPV_QUADCOPTER.value,
                    DroneClass.LONG_RANGE_OWA_FIXED_WING.value,
                ]
        else:
            keys = ["global"]
        self.class_keys: tuple[str, ...] = tuple(keys)

        # Validate coverage and collect node-ordered arrays.
        cells = grid.h3_cells
        static_cells = []
        weather_cells = []
        for cell in cells:
            if cell not in static_layer.cells:
                raise KeyError(f"StaticLayer missing cell {cell!r}")
            if cell not in weather_grid.cells:
                raise KeyError(f"WeatherGrid missing cell {cell!r}")
            static_cells.append(static_layer.cells[cell])
            weather_cells.append(weather_grid.cells[cell])

        self.register_buffer(
            "edge_index",
            torch.tensor(grid.edge_index, dtype=torch.long),
        )
        self.register_buffer(
            "rev_edge_idx",
            torch.tensor(grid.build_reverse_edge_map(), dtype=torch.long),
        )

        mask_vals = [
            float(feature_flags.use_elevation),
            float(feature_flags.use_wind),
            float(feature_flags.use_dsm_buildings),
            float(feature_flags.use_vegetation),
            float(feature_flags.use_land_cover),
            float(feature_flags.use_pressure),
            float(feature_flags.use_precipitation),
            float(feature_flags.use_humidity),
            float(feature_flags.use_temperature),
            float(feature_flags.use_cloud_cover),
            float(feature_flags.use_roads),
            float(feature_flags.use_critical_infra),
            float(feature_flags.use_airports),
        ]
        self.register_buffer("feature_mask", torch.tensor(mask_vals, dtype=torch.float32))

        num_edges = grid.num_edges
        if num_edges == 0:
            zeros = np.empty((0,), dtype=np.float32)
            basis_arrays = {name: zeros for name in PARAM_NAMES}
        else:
            src = grid.edge_index[0]
            dst = grid.edge_index[1]

            elev = np.array([c.elevation_m for c in static_cells], dtype=np.float64)
            bldg = np.array([c.building_height_m for c in static_cells], dtype=np.float64)
            veg = np.array([c.vegetation_density for c in static_cells], dtype=np.float64)
            lc_cost = np.array(
                [_LAND_COVER_COST[c.land_cover_class] for c in static_cells],
                dtype=np.float64,
            )
            road = np.array([c.road_proximity for c in static_cells], dtype=np.float64)
            crit = np.array([c.criticality for c in static_cells], dtype=np.float64)
            civ_air = np.array(
                [c.civilian_airport_proximity for c in static_cells], dtype=np.float64
            )
            mil_air = np.array(
                [c.military_airport_proximity for c in static_cells], dtype=np.float64
            )

            wind_speed = np.array([w.wind_speed_mps for w in weather_cells], dtype=np.float64)
            wind_from_rad = np.radians(
                np.array([w.wind_from_deg for w in weather_cells], dtype=np.float64)
            )
            pressure = np.array([w.pressure_hpa for w in weather_cells], dtype=np.float64)
            precip = np.array([w.precipitation_mmh for w in weather_cells], dtype=np.float64)
            humidity = np.array([w.humidity for w in weather_cells], dtype=np.float64)
            temp = np.array([w.temperature_c for w in weather_cells], dtype=np.float64)
            cloud = np.array([w.cloud_cover for w in weather_cells], dtype=np.float64)

            zeros_e = np.zeros((num_edges,), dtype=np.float64)
            psi_ij = compute_wind_heading_angle_psi(
                grid.edge_bearing_rad, wind_from_rad[src]
            )

            basis_arrays = {
                "elevation_alpha": (
                    np.maximum(0.0, elev[dst] - elev[src]) / 100.0
                    if feature_flags.use_elevation
                    else zeros_e
                ),
                "wind_beta": (
                    ((wind_speed[src] / 10.0) ** 2) * np.cos(psi_ij)
                    if feature_flags.use_wind
                    else zeros_e
                ),
                "dsm_buildings": (
                    bldg[dst] / 50.0 if feature_flags.use_dsm_buildings else zeros_e
                ),
                "vegetation": veg[dst] if feature_flags.use_vegetation else zeros_e,
                "land_cover": lc_cost[dst] if feature_flags.use_land_cover else zeros_e,
                "pressure": (
                    (pressure[src] - 1013.25) / 20.0
                    if feature_flags.use_pressure
                    else zeros_e
                ),
                "precipitation": (
                    precip[src] / 5.0 if feature_flags.use_precipitation else zeros_e
                ),
                "humidity": (
                    humidity[src] - 0.5 if feature_flags.use_humidity else zeros_e
                ),
                "temperature": (
                    np.abs(temp[src] - 15.0) / 20.0
                    if feature_flags.use_temperature
                    else zeros_e
                ),
                "cloud_cover": cloud[src] if feature_flags.use_cloud_cover else zeros_e,
                "roads": -road[src] if feature_flags.use_roads else zeros_e,
                "critical_infra": (
                    -crit[dst] / 10.0 if feature_flags.use_critical_infra else zeros_e
                ),
                "airports": (
                    0.5 * civ_air[dst] - 0.4 * mil_air[dst]
                    if feature_flags.use_airports
                    else zeros_e
                ),
            }

        self.register_buffer(
            "climb_pos", torch.tensor(basis_arrays["elevation_alpha"], dtype=torch.float32)
        )
        self.register_buffer(
            "wind_head", torch.tensor(basis_arrays["wind_beta"], dtype=torch.float32)
        )
        self.register_buffer(
            "dsm_term", torch.tensor(basis_arrays["dsm_buildings"], dtype=torch.float32)
        )
        self.register_buffer(
            "veg_term", torch.tensor(basis_arrays["vegetation"], dtype=torch.float32)
        )
        self.register_buffer(
            "land_cover_term", torch.tensor(basis_arrays["land_cover"], dtype=torch.float32)
        )
        self.register_buffer(
            "pressure_term", torch.tensor(basis_arrays["pressure"], dtype=torch.float32)
        )
        self.register_buffer(
            "precip_term", torch.tensor(basis_arrays["precipitation"], dtype=torch.float32)
        )
        self.register_buffer(
            "humidity_term", torch.tensor(basis_arrays["humidity"], dtype=torch.float32)
        )
        self.register_buffer(
            "temp_term", torch.tensor(basis_arrays["temperature"], dtype=torch.float32)
        )
        self.register_buffer(
            "cloud_term", torch.tensor(basis_arrays["cloud_cover"], dtype=torch.float32)
        )
        self.register_buffer(
            "road_term", torch.tensor(basis_arrays["roads"], dtype=torch.float32)
        )
        self.register_buffer(
            "crit_term", torch.tensor(basis_arrays["critical_infra"], dtype=torch.float32)
        )
        self.register_buffer(
            "airport_term", torch.tensor(basis_arrays["airports"], dtype=torch.float32)
        )

        # Core elevation/wind init yields effective softplus ~0.50; optional extensions start at 0.10.
        init_raw = torch.full((len(PARAM_NAMES),), 0.10, dtype=torch.float32)
        sp_inv_half = _softplus_inverse(0.50)
        init_raw[0] = sp_inv_half
        init_raw[1] = sp_inv_half

        self.scale_params = nn.ParameterDict(
            {key: nn.Parameter(init_raw.clone()) for key in self.class_keys}
        )

    def _resolve_key(self, drone_profile: DroneProfile, class_key: str | None) -> str:
        if not self.model_config.class_conditioned:
            return "global"
        resolved = class_key if class_key is not None else drone_profile.drone_class.value
        if resolved not in self.scale_params:
            raise KeyError(
                f"Unknown class_key {resolved!r}; expected one of {list(self.class_keys)}"
            )
        return resolved

    def _effective_scales(self, key: str) -> torch.Tensor:
        raw = self.scale_params[key]
        # Enforce strict non-negativity on core Report §5.1 alpha/beta; optional terms stay signed.
        core_pos = F.softplus(raw[:2])
        opt_signed = raw[2:]
        return torch.cat([core_pos, opt_signed], dim=0)

    def forward(
        self,
        drone_profile: DroneProfile,
        class_key: str | None = None,
    ) -> ImpedanceGraph:
        """Compute directed edge impedance, Boltzmann conductance, and random-walk weights."""
        key = self._resolve_key(drone_profile, class_key)
        scales = self._effective_scales(key) * self.feature_mask

        raw_impedance = (
            scales[0] * drone_profile.climb_sensitivity * self.climb_pos
            + scales[1] * drone_profile.wind_drag_factor * self.wind_head
            + scales[2] * drone_profile.dsm_obstacle_sensitivity * self.dsm_term
            + scales[3] * self.veg_term
            + scales[4] * self.land_cover_term
            + scales[5] * self.pressure_term
            + scales[6] * drone_profile.rain_degradation * self.precip_term
            + scales[7] * self.humidity_term
            + scales[8] * drone_profile.temp_degradation * self.temp_term
            + scales[9] * self.cloud_term
            + scales[10] * drone_profile.road_staging_affinity * self.road_term
            + scales[11] * self.crit_term
            + scales[12] * self.airport_term
        )

        tau_imp = float(self.model_config.impedance_temperature)
        conductance = torch.exp(-torch.clamp(raw_impedance / tau_imp, min=-10.0, max=10.0))

        if self.model_config.symmetric_baseline and conductance.numel() > 0:
            conductance = 0.5 * (conductance + conductance[self.rev_edge_idx])

        if self.edge_index.shape[1] == 0:
            rw_weights = conductance
        else:
            row = self.edge_index[0]
            deg = torch.zeros(
                self.num_nodes,
                dtype=conductance.dtype,
                device=conductance.device,
            )
            deg = deg.scatter_add(0, row, conductance)
            rw_weights = conductance / deg.clamp(min=1e-12)[row]

        return ImpedanceGraph(
            edge_index=self.edge_index,
            raw_impedance=raw_impedance,
            conductance=conductance,
            random_walk_weights=rw_weights,
            num_nodes=self.num_nodes,
        )

    def l1_penalty(self) -> torch.Tensor:
        """Compute L1 sparsity penalty across effective active scaling coefficients."""
        first_param = next(iter(self.scale_params.values()))
        total = torch.zeros((), dtype=first_param.dtype, device=first_param.device)
        for key in self.class_keys:
            eff = self._effective_scales(key) * self.feature_mask
            total = total + torch.abs(eff).sum()
        return total

    def get_learned_physical_scales(self) -> dict[str, dict[str, float]]:
        """Return effective learned physical scaling coefficients keyed by class."""
        result: dict[str, dict[str, float]] = {}
        for key in self.class_keys:
            eff = (self._effective_scales(key) * self.feature_mask).detach().cpu().tolist()
            result[key] = {name: float(val) for name, val in zip(PARAM_NAMES, eff)}
        return result
