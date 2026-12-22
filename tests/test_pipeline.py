"""End-to-end tests for the five-phase PhanGravPipeline orchestrator."""

from __future__ import annotations

import math

import numpy as np
import pytest

from phangrav.adapters.base import BaseAdapter
from phangrav.adapters.schemas import (
    DroneClass,
    DroneProfile,
    EventRecord,
    StaticLayer,
    TelemetryPing,
    WeatherGrid,
)
from phangrav.adapters.synthetic import SyntheticAdapter
from phangrav.config import AllocationConfig, ModelConfig, PipelineConfig
from phangrav.pipeline import PhanGravPipeline, PipelineOutput


class _UnlabeledAdapter(BaseAdapter):
    """Thin wrapper stripping evaluation-only is_ground_truth labels."""

    def __init__(self, inner: SyntheticAdapter) -> None:
        self._inner = inner

    def get_hex_cells(self) -> list[str]:
        return self._inner.get_hex_cells()

    def get_static_layer(self) -> StaticLayer:
        return self._inner.get_static_layer()

    def get_weather_grid(self) -> WeatherGrid:
        return self._inner.get_weather_grid()

    def get_drone_profiles(self) -> dict[DroneClass, DroneProfile]:
        return self._inner.get_drone_profiles()

    def get_events(self) -> list[EventRecord]:
        return [
            ev.model_copy(update={"is_ground_truth": None})
            for ev in self._inner.get_events()
        ]

    def get_telemetry_pings(self) -> list[TelemetryPing]:
        return self._inner.get_telemetry_pings()

    def get_time_horizon_hours(self) -> float:
        return self._inner.get_time_horizon_hours()


@pytest.mark.parametrize("class_conditioned", [True, False])
def test_pipeline_end_to_end_run(
    fast_model_config: ModelConfig,
    class_conditioned: bool,
) -> None:
    adapter = SyntheticAdapter(seed=7, k_ring=2)
    model_cfg = fast_model_config.model_copy(
        update={"class_conditioned": class_conditioned, "rk4_step_size": 4.0}
    )
    alloc_cfg = AllocationConfig(budget=12.0, horizon_delta_t=2.0, solver_backend="scipy")
    cfg = PipelineConfig(model=model_cfg, allocation=alloc_cfg, seed=7)

    pipeline = PhanGravPipeline(adapter=adapter, config=cfg)
    out = pipeline.run()

    assert isinstance(out, PipelineOutput)
    assert math.isfinite(out.train_ll)
    assert math.isfinite(out.test_ll)
    assert out.diagnostics.nan_count == 0
    assert math.isfinite(out.diagnostics.max_grad_norm)
    assert len(out.gated_results) == len(adapter.get_events())
    assert 0.0 < out.split_time < adapter.get_time_horizon_hours()
    assert len(out.h3_cells) == 19

    assert set(out.forecast_intensities.keys()) == {
        DroneClass.FPV_QUADCOPTER,
        DroneClass.LONG_RANGE_OWA_FIXED_WING,
    }
    for vec in out.forecast_intensities.values():
        assert vec.shape == (len(out.h3_cells),)
        assert np.all(np.isfinite(vec))
        assert np.all(vec > 0.0)

    if class_conditioned:
        assert set(out.learned_physical_scales.keys()) == {
            DroneClass.FPV_QUADCOPTER.value,
            DroneClass.LONG_RANGE_OWA_FIXED_WING.value,
        }
    else:
        assert list(out.learned_physical_scales.keys()) == ["global"]
        assert np.allclose(
            out.forecast_intensities[DroneClass.FPV_QUADCOPTER],
            out.forecast_intensities[DroneClass.LONG_RANGE_OWA_FIXED_WING],
        )

    assert len(out.feature_names) > 0
    assert len(out.learned_physical_scales) > 0
    assert all(len(v) > 0 for v in out.learned_physical_scales.values())

    alloc = out.allocation
    assert alloc.converged is True
    assert alloc.solver_backend == "scipy"
    assert alloc.budget_used <= alloc_cfg.budget + 1e-6
    assert alloc.kkt_residual < 1e-5
    assert np.all(alloc.allocation_vector >= 0.0)


def test_pipeline_evaluate_gating_reduces_false_positives_and_rejects_unlabeled() -> None:
    adapter = SyntheticAdapter(seed=7, k_ring=2, disinformation_rate=0.3)
    pipeline = PhanGravPipeline(adapter=adapter)
    metrics = pipeline.evaluate_gating()

    for key in ("fpr", "precision", "recall", "f1"):
        assert 0.0 <= metrics[key] <= 1.0

    assert metrics["baseline_fp"] > 0.0
    assert metrics["fp"] < metrics["baseline_fp"]
    assert metrics["fp_reduction_pct"] > 50.0
    assert metrics["recall"] >= 0.75

    unlabeled_pipeline = PhanGravPipeline(adapter=_UnlabeledAdapter(adapter))
    with pytest.raises(ValueError, match="is_ground_truth"):
        unlabeled_pipeline.evaluate_gating()
