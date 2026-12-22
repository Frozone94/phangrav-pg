"""Validated configuration models for the PhanGrav - PG five-phase pipeline."""

from __future__ import annotations

import math
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


def _check_finite_float(value: float, field_name: str) -> float:
    if not math.isfinite(value):
        raise ValueError(f"{field_name} must be finite, got {value!r}")
    return float(value)


class FeatureFlags(BaseModel):
    """Toggleable topology, meteorology, infrastructure, and gating feature flags."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    # Core physics
    use_elevation: bool = True
    use_wind: bool = True

    # Topology extensions
    use_dsm_buildings: bool = True
    use_vegetation: bool = True
    use_land_cover: bool = True

    # Meteorology extensions
    use_pressure: bool = True
    use_precipitation: bool = True
    use_humidity: bool = True
    use_temperature: bool = True
    use_cloud_cover: bool = True

    # Infrastructure extensions
    use_roads: bool = True
    use_critical_infra: bool = True
    use_airports: bool = True

    # Phase 1 sensor/clutter gating toggles
    use_cloud_occlusion_penalty: bool = True
    use_airport_adsb_clutter_mask: bool = True

    def with_disabled(self, *flag_names: str) -> FeatureFlags:
        """Return a copy with the specified boolean feature flags set to False."""
        valid = set(type(self).model_fields.keys())
        unknown = [name for name in flag_names if name not in valid]
        if unknown:
            raise ValueError(f"Unknown feature flag(s): {unknown}. Valid: {sorted(valid)}")
        updates = {name: False for name in flag_names}
        return self.model_copy(update=updates)

    def with_enabled(self, *flag_names: str) -> FeatureFlags:
        """Return a copy with the specified boolean feature flags set to True."""
        valid = set(type(self).model_fields.keys())
        unknown = [name for name in flag_names if name not in valid]
        if unknown:
            raise ValueError(f"Unknown feature flag(s): {unknown}. Valid: {sorted(valid)}")
        updates = {name: True for name in flag_names}
        return self.model_copy(update=updates)


class BayesianConfig(BaseModel):
    """Configuration for Phase 1 Bayesian Mahalanobis confidence gating."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    gate_threshold: float = Field(default=0.5, gt=0.0, lt=1.0)
    max_time_window_hours: float = Field(default=1.5, gt=0.0)
    max_spatial_radius_km: float = Field(default=12.0, gt=0.0)
    cloud_occlusion_strength: float = Field(default=0.75, ge=0.0, lt=1.0)
    cloud_variance_inflation: float = Field(default=2.0, ge=0.0)
    cloud_false_alarm_boost: float = Field(default=3.5, ge=0.0)
    airport_clutter_boost: float = Field(default=12.0, ge=0.0)
    airport_corroboration_suppression: float = Field(default=0.85, ge=0.0, lt=1.0)
    base_false_alarm_density: dict[str, float] = Field(
        default_factory=lambda: {
            "thermal": 0.018,
            "sar": 0.008,
            "adsb": 0.020,
        }
    )

    @field_validator("base_false_alarm_density")
    @classmethod
    def _validate_densities(cls, value: dict[str, float]) -> dict[str, float]:
        required = {"thermal", "sar", "adsb"}
        missing = required - set(value.keys())
        if missing:
            raise ValueError(f"base_false_alarm_density missing keys: {sorted(missing)}")
        for k, v in value.items():
            v = _check_finite_float(v, f"base_false_alarm_density[{k}]")
            if v <= 0.0:
                raise ValueError(f"base_false_alarm_density[{k}] must be > 0, got {v}")
        return value


class ModelConfig(BaseModel):
    """Configuration for Phases 3–4 graph, Neural ODE, and Hawkes models."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    hidden_dim: int = Field(default=24, ge=4)
    embed_dim: int = Field(default=16, ge=2)
    rk4_step_size: float = Field(default=1.0, gt=0.0)
    lipschitz_scale: float = Field(default=0.9, gt=0.0, le=5.0)
    sparse_topk_threshold: int = Field(default=256, ge=1)
    sparse_topk: int = Field(default=16, ge=1)
    impedance_temperature: float = Field(default=1.0, gt=0.0)
    class_conditioned: bool = True
    symmetric_baseline: bool = False
    physics_only: bool = False
    l1_lambda: float = Field(default=0.0, ge=0.0)
    lr: float = Field(default=2e-2, gt=0.0)
    epochs: int = Field(default=50, ge=1)
    grad_clip_norm: float = Field(default=5.0, gt=0.0)
    seed: int = 42


class AllocationConfig(BaseModel):
    """Configuration for Phase 5 Counter-UAS convex allocation solver."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    budget: float = Field(default=20.0, ge=0.0)
    horizon_delta_t: float = Field(default=2.0, gt=0.0)
    solver_backend: Literal["scipy", "cvxpy"] = "scipy"


class PipelineConfig(BaseModel):
    """Top-level configuration aggregating all five PhanGrav - PG phases."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    features: FeatureFlags = Field(default_factory=FeatureFlags)
    bayesian: BayesianConfig = Field(default_factory=BayesianConfig)
    model: ModelConfig = Field(default_factory=ModelConfig)
    allocation: AllocationConfig = Field(default_factory=AllocationConfig)
    train_fraction: float = Field(default=0.7, gt=0.1, lt=0.95)
    seed: int = 42
