"""Cyclical diurnal encodings, z-score normalization, and feature-flag tensor encoding."""

from __future__ import annotations

import math
import sys
from typing import TYPE_CHECKING, Any

import numpy as np

from phangrav.adapters.schemas import LandCoverClass, StaticLayer, WeatherGrid
from phangrav.config import FeatureFlags
from phangrav.geo.h3_grid import HexGrid

if TYPE_CHECKING:
    import torch

_TWO_PI_OVER_24 = (2.0 * math.pi) / 24.0
_LAND_COVER_ORDER: tuple[LandCoverClass, ...] = tuple(LandCoverClass)


def _is_torch_tensor(value: Any) -> bool:
    torch_mod = sys.modules.get("torch")
    if torch_mod is None:
        return False
    return isinstance(value, torch_mod.Tensor)


def cyclical_time_encoding(hour_of_day: Any) -> tuple[Any, Any]:
    """Encode continuous hour-of-day ``theta`` in ``[0, 24)`` into ``(tau_sin, tau_cos)``.

    Supports Python floats/ints, NumPy arrays, sequences, and PyTorch tensors
    without forcing a hard top-level ``torch`` import for pure-NumPy callers.
    """
    if _is_torch_tensor(hour_of_day):
        torch_mod = sys.modules["torch"]
        theta = hour_of_day
        if not theta.is_floating_point():
            theta = theta.to(torch_mod.get_default_dtype())
        angle = _TWO_PI_OVER_24 * theta
        return torch_mod.sin(angle), torch_mod.cos(angle)

    if isinstance(hour_of_day, (int, float)) and not isinstance(hour_of_day, bool):
        theta = float(hour_of_day) % 24.0
        angle = _TWO_PI_OVER_24 * theta
        return float(math.sin(angle)), float(math.cos(angle))

    theta = np.asarray(hour_of_day, dtype=np.float64) % 24.0
    angle = _TWO_PI_OVER_24 * theta
    return np.sin(angle), np.cos(angle)


class ZScoreNormalizer:
    """Feature-wise z-score scaler ``(x - mu) / (sigma + eps)`` guarding constant columns."""

    def __init__(self, eps: float = 1e-8) -> None:
        if eps < 0.0:
            raise ValueError(f"eps must be >= 0, got {eps!r}")
        self.eps = float(eps)
        self.mean_: np.ndarray | None = None
        self.std_: np.ndarray | None = None

    def fit(self, X: np.ndarray) -> ZScoreNormalizer:
        """Fit per-column mean and standard deviation on a 2D array ``(N, F)``."""
        arr = np.asarray(X, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[0] < 1 or arr.shape[1] < 1:
            raise ValueError(f"X must be a non-empty 2D array, got shape {arr.shape}")
        mean = np.mean(arr, axis=0)
        raw_std = np.std(arr, axis=0)
        # Guard near-constant columns so they normalize cleanly to exact zero.
        std = np.where(raw_std < 1e-8, 1.0, raw_std)
        self.mean_ = mean
        self.std_ = std
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Apply fitted z-score normalization to ``X`` of shape ``(N, F)``."""
        if self.mean_ is None or self.std_ is None:
            raise RuntimeError("ZScoreNormalizer must be fitted before calling transform().")
        arr = np.asarray(X, dtype=np.float64)
        if arr.ndim != 2:
            raise ValueError(f"X must be a 2D array, got shape {arr.shape}")
        if arr.shape[1] != self.mean_.shape[0]:
            raise ValueError(
                f"Expected {self.mean_.shape[0]} features, got {arr.shape[1]}"
            )
        return (arr - self.mean_) / (self.std_ + self.eps)

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        """Fit scaler parameters on ``X`` and return normalized array."""
        return self.fit(X).transform(X)


class FeatureEncoder:
    """Encodes static and meteorological H3 cell layers respecting all FeatureFlags."""

    def encode(
        self,
        grid: HexGrid,
        static_layer: StaticLayer,
        weather_grid: WeatherGrid,
        feature_flags: FeatureFlags,
        normalizer: ZScoreNormalizer | None = None,
    ) -> tuple[torch.Tensor, list[str], ZScoreNormalizer]:
        """Build normalized ``(N, F)`` float32 feature tensor, names, and fitted scaler."""
        import torch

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

        columns: list[np.ndarray] = []
        feature_names: list[str] = []

        if feature_flags.use_elevation:
            columns.append(np.array([c.elevation_m for c in static_cells], dtype=np.float64))
            feature_names.append("elevation_m")

        if feature_flags.use_wind:
            wind_speed = np.array([w.wind_speed_mps for w in weather_cells], dtype=np.float64)
            wind_from_rad = np.radians(
                np.array([w.wind_from_deg for w in weather_cells], dtype=np.float64)
            )
            columns.append(wind_speed)
            columns.append(np.sin(wind_from_rad))
            columns.append(np.cos(wind_from_rad))
            feature_names.extend(["wind_speed_mps", "wind_from_sin", "wind_from_cos"])

        if feature_flags.use_dsm_buildings:
            columns.append(
                np.array([c.building_height_m for c in static_cells], dtype=np.float64)
            )
            feature_names.append("building_height_m")

        if feature_flags.use_vegetation:
            columns.append(
                np.array([c.vegetation_density for c in static_cells], dtype=np.float64)
            )
            feature_names.append("vegetation_density")

        if feature_flags.use_land_cover:
            for lc in _LAND_COVER_ORDER:
                columns.append(
                    np.array(
                        [1.0 if c.land_cover_class == lc else 0.0 for c in static_cells],
                        dtype=np.float64,
                    )
                )
                feature_names.append(f"land_cover_{lc.value}")

        if feature_flags.use_pressure:
            columns.append(np.array([w.pressure_hpa for w in weather_cells], dtype=np.float64))
            feature_names.append("pressure_hpa")

        if feature_flags.use_precipitation:
            columns.append(
                np.array([w.precipitation_mmh for w in weather_cells], dtype=np.float64)
            )
            feature_names.append("precipitation_mmh")

        if feature_flags.use_humidity:
            columns.append(np.array([w.humidity for w in weather_cells], dtype=np.float64))
            feature_names.append("humidity")

        if feature_flags.use_temperature:
            columns.append(np.array([w.temperature_c for w in weather_cells], dtype=np.float64))
            feature_names.append("temperature_c")

        if feature_flags.use_cloud_cover:
            columns.append(np.array([w.cloud_cover for w in weather_cells], dtype=np.float64))
            feature_names.append("cloud_cover")

        if feature_flags.use_roads:
            columns.append(np.array([c.road_proximity for c in static_cells], dtype=np.float64))
            feature_names.append("road_proximity")

        if feature_flags.use_critical_infra:
            columns.append(np.array([c.criticality for c in static_cells], dtype=np.float64))
            feature_names.append("criticality")

        if feature_flags.use_airports:
            columns.append(
                np.array(
                    [c.civilian_airport_proximity for c in static_cells],
                    dtype=np.float64,
                )
            )
            columns.append(
                np.array(
                    [c.military_airport_proximity for c in static_cells],
                    dtype=np.float64,
                )
            )
            feature_names.extend(
                ["civilian_airport_proximity", "military_airport_proximity"]
            )

        if not columns:
            # Fallback spatial coordinates guarantee X.shape[1] >= 2 when all toggles are off.
            columns.append(np.asarray(grid.centroids_km[:, 0], dtype=np.float64))
            columns.append(np.asarray(grid.centroids_km[:, 1], dtype=np.float64))
            feature_names.extend(["coord_x_km", "coord_y_km"])

        x_raw = np.stack(columns, axis=1)
        if normalizer is None:
            fitted_normalizer = ZScoreNormalizer()
            x_norm = fitted_normalizer.fit_transform(x_raw)
        else:
            fitted_normalizer = normalizer
            x_norm = fitted_normalizer.transform(x_raw)

        x_tensor = torch.tensor(x_norm, dtype=torch.float32)
        return x_tensor, feature_names, fitted_normalizer
