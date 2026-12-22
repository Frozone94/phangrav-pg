"""Shared deterministic pytest fixtures for the PhanGrav - PG test suite."""

from __future__ import annotations

import pytest

from phangrav.adapters.schemas import ScenarioBundle
from phangrav.adapters.synthetic import SyntheticAdapter
from phangrav.config import FeatureFlags, ModelConfig
from phangrav.geo.h3_grid import HexGrid


@pytest.fixture
def small_adapter() -> SyntheticAdapter:
    """Deterministic small theater adapter (k_ring=2 -> 19 H3 Res-8 cells)."""
    return SyntheticAdapter(
        seed=42,
        k_ring=2,
        time_horizon_hours=48.0,
        disinformation_rate=0.3,
        target_true_events=50,
    )


@pytest.fixture
def small_scenario(small_adapter: SyntheticAdapter) -> ScenarioBundle:
    """Validated ScenarioBundle loaded from ``small_adapter``."""
    return small_adapter.load_scenario()


@pytest.fixture
def small_grid(small_adapter: SyntheticAdapter) -> HexGrid:
    """H3 Resolution 8 HexGrid corresponding to ``small_adapter``."""
    return small_adapter.get_grid()


@pytest.fixture
def default_flags() -> FeatureFlags:
    """Default FeatureFlags with all topology, meteorology, infra, and gating flags on."""
    return FeatureFlags()


@pytest.fixture
def default_model_config() -> ModelConfig:
    """Default ModelConfig values."""
    return ModelConfig()


@pytest.fixture
def fast_model_config() -> ModelConfig:
    """Compact ModelConfig tuned for fast deterministic CPU CI tests."""
    return ModelConfig(
        hidden_dim=8,
        embed_dim=4,
        rk4_step_size=2.0,
        lipschitz_scale=0.9,
        sparse_topk_threshold=256,
        sparse_topk=16,
        epochs=3,
        lr=2e-2,
        grad_clip_norm=5.0,
        seed=42,
    )
