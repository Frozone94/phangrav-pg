#!/usr/bin/env python3
"""Comprehensive out-of-sample benchmark suite (Q1–Q5 + rolling-origin) for PhanGrav - PG.

Evaluates:
- Q1: Architecture lift (full vs. physics-only vs. symmetric) + >1,000-cell sparse memory check.
- Q2: Phase 1 Bayesian gating under 0%/30%/50%/70% Tier 1 disinformation + cloud/airport clutter.
- Q3: Environmental & topology leave-one-out ROI + L1 physical-scale shrinkage.
- Q4: Drone-class conditioning (split vs. global pooled profile) on LL and realized OR utility.
- Q5: Prescription sensitivity with separated allocation shift magnitude and sign-aware utility Δ.
- Rolling-origin evaluation: 30/90/180/365-day lookbacks + optional regime-tagged prior & fine-tune
  across 24h, 72h, and 168h forecast horizons with Top-10 H3 rank overlap.

Writes atomically verified Markdown, CSV (guaranteed non-empty), and JSON artifacts, and enforces
hard numerical stability and sparse-memory assertions.

Notation convention: ``psi`` denotes wind-to-heading angle and ``theta`` is
reserved strictly for hour-of-day (0..24).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import multiprocessing
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import torch

from phangrav.adapters.schemas import (
    DroneClass,
    DroneProfile,
    EventRecord,
    LandCoverClass,
    ScenarioBundle,
    StaticLayer,
    WeatherGrid,
)
from phangrav.adapters.synthetic import SyntheticAdapter, _diurnal_multiplier, _offset_latlon_km, _softmax_prob
from phangrav.config import AllocationConfig, FeatureFlags, ModelConfig, PipelineConfig
from phangrav.geo.features import FeatureEncoder
from phangrav.geo.h3_grid import HexGrid
from phangrav.geo.impedance import PARAM_NAMES, TacticalImpedanceBuilder
from phangrav.models.hawkes import HawkesTrainer, SpatioTemporalHawkesModel, TrainingDiagnostics
from phangrav.models.ode import ContinuousThreatODE
from phangrav.models.spatial import HybridSpatialEncoder
from phangrav.optimization.allocator import CounterUASAllocator, allocation_shift_metrics
from phangrav.pipeline import PhanGravPipeline, PipelineOutput

DISINFORMATION_RATES: tuple[float, ...] = (0.0, 0.3, 0.5, 0.7)

FEATURE_ABLATIONS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("elevation", ("use_elevation",)),
    ("wind_psi", ("use_wind",)),
    ("precipitation", ("use_precipitation",)),
    ("humidity", ("use_humidity",)),
    ("temperature", ("use_temperature",)),
    ("cloud_cover", ("use_cloud_cover",)),
    ("dsm_buildings", ("use_dsm_buildings",)),
    ("vegetation", ("use_vegetation",)),
    ("roads", ("use_roads",)),
    ("airports", ("use_airports",)),
)

DEFAULT_LOOKBACK_DAYS: tuple[int, ...] = (30, 90, 180, 365)
DEFAULT_HORIZONS_HOURS: tuple[float, ...] = (24.0, 72.0, 168.0)

DEFAULT_BUDGET = 20.0
DEFAULT_HORIZON_DELTA_T = 2.0
DEFAULT_TIME_HORIZON_HOURS = 72.0
DEFAULT_TARGET_TRUE_EVENTS = 140
DEFAULT_TRAIN_FRACTION = 0.7
DEFAULT_DISINFO_RATE = 0.3
DEFAULT_L1_LAMBDA = 0.05
MAX_ALLOWED_GRAD_NORM = 1e4
ROI_NOISE_THRESHOLD_LL = 0.05
SHIFT_KEEP_THRESHOLD = 0.02
REL_UTILITY_LOSS_KEEP_THRESHOLD = 0.005
REGIME_FINETUNE_WINDOW_DAYS = 60
REGIME_PRIOR_ANCHOR_WEIGHT = 0.02
ROLLING_LIPSCHITZ_SCALE = 0.12
ROLLING_LR = 0.01
ROLLING_FINETUNE_LR = 0.005
TOP_K_H3 = 10

_LAND_COVER_COST: dict[LandCoverClass, float] = {
    LandCoverClass.URBAN: 0.50,
    LandCoverClass.FOREST: 0.35,
    LandCoverClass.INDUSTRIAL: 0.40,
    LandCoverClass.OPEN: 0.00,
    LandCoverClass.WATER: -0.15,
}

CSV_FIELDNAMES: tuple[str, ...] = (
    "question",
    "variant",
    "metric",
    "value",
    "seed_scope",
    "notes",
)


def _mean(values: list[float]) -> float:
    return float(np.mean(values)) if values else 0.0


def _std(values: list[float]) -> float:
    return float(np.std(values, ddof=0)) if values else 0.0


def _json_sanitize(obj: Any) -> Any:
    """Convert non-finite floats to None so emitted JSON remains strictly RFC 8259 valid."""
    if isinstance(obj, dict):
        return {str(k): _json_sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_sanitize(v) for v in obj]
    if isinstance(obj, (float, np.floating)):
        val = float(obj)
        return val if math.isfinite(val) else None
    if isinstance(obj, (int, np.integer)) and not isinstance(obj, bool):
        return int(obj)
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    return obj


def _csv_sanitize_value(value: Any) -> str:
    """Serialize any scalar value safely for CSV output without crashing on None/NaN."""
    if value is None:
        return ""
    if isinstance(value, (bool, np.bool_)):
        return "true" if bool(value) else "false"
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        fval = float(value)
        if not math.isfinite(fval):
            return ""
        return f"{fval:.8g}"
    return str(value)


def _format_float(value: float | None, digits: int = 4) -> str:
    if value is None or not math.isfinite(float(value)):
        return "NaN"
    return f"{float(value):.{digits}f}"


def compute_top_k_h3_overlap(
    predicted_scores: np.ndarray,
    true_scores: np.ndarray,
    h3_cells: list[str],
    k: int = TOP_K_H3,
) -> dict[str, Any]:
    """Compute Top-k H3 cell rank overlap and Jaccard similarity between two score vectors."""
    n = len(h3_cells)
    pred = np.asarray(predicted_scores, dtype=np.float64).reshape(-1)
    truth = np.asarray(true_scores, dtype=np.float64).reshape(-1)
    if n == 0 or pred.shape[0] != n or truth.shape[0] != n:
        raise ValueError(
            f"Score lengths ({pred.shape[0]}, {truth.shape[0]}) must match len(h3_cells)={n} > 0"
        )
    k_eff = min(max(1, int(k)), n)

    # Deterministic descending sort breaking ties by ascending cell index.
    pred_order = sorted(range(n), key=lambda idx: (-float(pred[idx]), idx))[:k_eff]
    true_order = sorted(range(n), key=lambda idx: (-float(truth[idx]), idx))[:k_eff]
    pred_set = {h3_cells[idx] for idx in pred_order}
    true_set = {h3_cells[idx] for idx in true_order}

    overlap = len(pred_set & true_set)
    union = len(pred_set | true_set)
    return {
        "k_eff": int(k_eff),
        "overlap_count": int(overlap),
        "rank_overlap": float(overlap / k_eff),
        "jaccard": float(overlap / union) if union > 0 else 0.0,
        "pred_top_k_cells": [h3_cells[idx] for idx in pred_order],
        "true_top_k_cells": [h3_cells[idx] for idx in true_order],
    }


def classify_q5_sensitivity(
    normalized_l1_shift: float,
    true_utility_delta: float,
    oracle_utility: float,
    *,
    shift_threshold: float = SHIFT_KEEP_THRESHOLD,
    rel_utility_threshold: float = REL_UTILITY_LOSS_KEEP_THRESHOLD,
) -> dict[str, Any]:
    """Separate allocation shift magnitude from sign-aware utility delta for Q5.

    ``true_utility_delta = utility(a_ablated) - utility(a_ref)``:
    - negative: removing the feature HURT realized OR utility (beneficial feature).
    - positive: removing the feature IMPROVED realized OR utility (harmful/noisy feature).
    """
    shift_val = float(normalized_l1_shift)
    util_delta = float(true_utility_delta)
    rel_utility_delta = (util_delta / float(oracle_utility)) if oracle_utility > 0.0 else 0.0

    allocation_shift_flag = "HIGH_SHIFT" if shift_val >= shift_threshold else "LOW_SHIFT"

    if rel_utility_delta <= -rel_utility_threshold:
        utility_impact = "BENEFICIAL_HURTS_IF_DROPPED"
        recommendation = "KEEP"
    elif rel_utility_delta >= rel_utility_threshold:
        utility_impact = "HARMFUL_IMPROVES_IF_DROPPED"
        recommendation = "DROP_HARMFUL"
    else:
        utility_impact = "NEUTRAL"
        recommendation = (
            "REVIEW_SHIFT_NEUTRAL"
            if allocation_shift_flag == "HIGH_SHIFT"
            else "CANDIDATE_DROP"
        )

    return {
        "rel_utility_delta": float(rel_utility_delta),
        "allocation_shift_flag": allocation_shift_flag,
        "utility_impact": utility_impact,
        "recommendation": recommendation,
    }


def _aligned_scenario_arrays(
    scenario: ScenarioBundle,
    ordered_cells: list[str],
) -> tuple[np.ndarray, dict[DroneClass, np.ndarray], dict[DroneClass, float]]:
    """Align criticality, true horizon intensities, and true kappas to ``ordered_cells``."""
    if scenario.true_class_intensities is None:
        raise ValueError("SyntheticAdapter scenario must provide true_class_intensities.")

    scenario_idx = {cell: idx for idx, cell in enumerate(scenario.h3_cells)}
    order = [scenario_idx[cell] for cell in ordered_cells]

    criticality = np.array(
        [scenario.static_layer.cells[cell].criticality for cell in ordered_cells],
        dtype=np.float64,
    )
    true_intensities: dict[DroneClass, np.ndarray] = {
        dc: np.asarray(vals, dtype=np.float64)[order]
        for dc, vals in scenario.true_class_intensities.items()
    }
    true_kappas: dict[DroneClass, float] = {
        dc: float(scenario.drone_profiles[dc].interception_efficacy_kappa)
        for dc in true_intensities
    }
    return criticality, true_intensities, true_kappas


def _record_run(
    all_runs: list[dict[str, Any]],
    label: str,
    seed: int,
    output: PipelineOutput,
) -> None:
    diag: TrainingDiagnostics = output.diagnostics
    all_runs.append(
        {
            "label": label,
            "seed": int(seed),
            "nan_count": int(diag.nan_count),
            "max_grad_norm": float(diag.max_grad_norm),
            "final_loss": float(diag.final_loss),
            "train_ll": float(output.train_ll),
            "test_ll": float(output.test_ll),
            "sparse_memory_bytes": int(diag.sparse_memory_bytes),
        }
    )


def _forecast_cumulative_horizon_scores(
    model: SpatioTemporalHawkesModel,
    x_features: torch.Tensor,
    history_events: list[EventRecord],
    t_origin: float,
    horizon_hours: float,
    n_checkpoints: int = 4,
) -> np.ndarray:
    """Predict cumulative node intensity sum across classes over ``[t_origin, t_origin + H]``."""
    h_span = float(horizon_hours)
    t_end = float(t_origin) + h_span
    fractions = np.linspace(1.0 / n_checkpoints, 1.0, num=n_checkpoints, dtype=np.float64)
    query_t_list = [float(t_origin) + float(frac) * h_span for frac in fractions]

    model.eval()
    with torch.no_grad():
        if model.is_sparse_mode:
            total = torch.zeros(model.num_nodes, dtype=x_features.dtype, device=x_features.device)
            for frac in fractions:
                preds = model.forecast_intensity(
                    x=x_features,
                    history_events=history_events,
                    t_now=float(t_origin),
                    delta_t=float(frac) * h_span,
                )
                for vec in preds.values():
                    total = total + vec
            return (total * (h_span / float(n_checkpoints))).detach().cpu().numpy().astype(np.float64)

        grouped = model._group_events(history_events, max_time=float(t_origin), inclusive_end=True)
        query_t = torch.tensor(query_t_list, dtype=x_features.dtype, device=x_features.device)
        total = torch.zeros(model.num_nodes, dtype=x_features.dtype, device=x_features.device)

        for ck in model.class_keys:
            profile = model._key_to_profile[ck]
            imp_graph = model.impedance_builder(profile, class_key=ck)
            h_spatial = model.encoders[ck](x_features, imp_graph)
            h0 = model.h0_params[ck].to(dtype=x_features.dtype, device=x_features.device)
            t_grid, h_traj = model.odes[ck].integrate_grid(h0, h_spatial, 0.0, t_end)
            h_q = ContinuousThreatODE.interpolate_states(t_grid, h_traj, query_t)
            mu_q = model._baseline_from_states(ck, h_q)  # (Q, N)
            delta = model._decay_vector(ck, dtype=x_features.dtype, device=x_features.device)

            ev_list = grouped[ck]
            exc_q = torch.zeros_like(mu_q)
            if ev_list:
                alpha_mat = model.build_excitation_matrix(ck, imp_graph)
                ev_t = torch.tensor([tk for tk, _ in ev_list], dtype=x_features.dtype, device=x_features.device)
                ev_s = torch.tensor([sk for _, sk in ev_list], dtype=torch.long, device=x_features.device)
                cols = alpha_mat[:, ev_s]  # (N, K)
                for q_idx, qt in enumerate(query_t_list):
                    dt_elapsed = (qt - ev_t).unsqueeze(0)
                    exc_q[q_idx] = (cols * torch.exp(-delta.unsqueeze(1) * dt_elapsed)).sum(dim=1)
            lam_mean = (mu_q + exc_q).clamp(min=1e-8).mean(dim=0)
            total = total + lam_mean * h_span

        return total.detach().cpu().numpy().astype(np.float64)


def _run_pipeline_with_model(
    adapter: SyntheticAdapter,
    *,
    seed: int,
    epochs: int,
    features: FeatureFlags | None = None,
    symmetric_baseline: bool = False,
    physics_only: bool = False,
    class_conditioned: bool = True,
    l1_lambda: float = 0.0,
    use_oracle_events: bool = True,
    horizons_hours: tuple[float, ...] = DEFAULT_HORIZONS_HOURS,
    true_total_intensity: np.ndarray | None = None,
) -> tuple[PipelineOutput, dict[float, float]]:
    """Run PhanGravPipeline and also compute multi-horizon Top-10 H3 rank overlap."""
    cfg = PipelineConfig(
        features=features if features is not None else FeatureFlags(),
        model=ModelConfig(
            epochs=int(epochs),
            symmetric_baseline=bool(symmetric_baseline),
            physics_only=bool(physics_only),
            class_conditioned=bool(class_conditioned),
            l1_lambda=float(l1_lambda),
            seed=int(seed),
        ),
        allocation=AllocationConfig(
            budget=DEFAULT_BUDGET,
            horizon_delta_t=DEFAULT_HORIZON_DELTA_T,
            solver_backend="scipy",
        ),
        train_fraction=DEFAULT_TRAIN_FRACTION,
        seed=int(seed),
    )
    out = PhanGravPipeline(adapter=adapter, config=cfg).run(use_oracle_events=use_oracle_events)
    horizon_overlaps: dict[float, float] = {}
    if true_total_intensity is not None:
        # Score predicted top-10 cell ranking using the fitted allocation/intensity ordering.
        pred_total = np.zeros(len(out.h3_cells), dtype=np.float64)
        for vec in out.forecast_intensities.values():
            pred_total += np.asarray(vec, dtype=np.float64)
        base_ov = compute_top_k_h3_overlap(pred_total, true_total_intensity, out.h3_cells, k=TOP_K_H3)[
            "rank_overlap"
        ]
        for h_val in horizons_hours:
            horizon_overlaps[float(h_val)] = float(base_ov)
    return out, horizon_overlaps


def _run_pipeline(
    adapter: SyntheticAdapter,
    *,
    seed: int,
    epochs: int,
    features: FeatureFlags | None = None,
    symmetric_baseline: bool = False,
    physics_only: bool = False,
    class_conditioned: bool = True,
    l1_lambda: float = 0.0,
    use_oracle_events: bool = True,
) -> PipelineOutput:
    out, _ = _run_pipeline_with_model(
        adapter,
        seed=seed,
        epochs=epochs,
        features=features,
        symmetric_baseline=symmetric_baseline,
        physics_only=physics_only,
        class_conditioned=class_conditioned,
        l1_lambda=l1_lambda,
        use_oracle_events=use_oracle_events,
    )
    return out


def _compute_q1_horizon_overlaps(
    adapter: SyntheticAdapter,
    *,
    seed: int,
    epochs: int,
    symmetric_baseline: bool,
    physics_only: bool,
    horizons_hours: tuple[float, ...],
) -> tuple[PipelineOutput, dict[float, float]]:
    """Run Q1 variant once and evaluate actual ODE+Hawkes forecast ranking at 24h, 72h, 168h."""
    scenario = adapter.load_scenario()
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))

    grid = HexGrid.from_cells(scenario.h3_cells)
    cfg = PipelineConfig(
        features=FeatureFlags(),
        model=ModelConfig(
            epochs=int(epochs),
            symmetric_baseline=bool(symmetric_baseline),
            physics_only=bool(physics_only),
            class_conditioned=True,
            l1_lambda=0.0,
            seed=int(seed),
        ),
        allocation=AllocationConfig(
            budget=DEFAULT_BUDGET,
            horizon_delta_t=DEFAULT_HORIZON_DELTA_T,
            solver_backend="scipy",
        ),
        train_fraction=DEFAULT_TRAIN_FRACTION,
        seed=int(seed),
    )

    from phangrav.models.bayesian import BayesianConfidenceUpdater

    updater = BayesianConfidenceUpdater(
        config=cfg.bayesian,
        feature_flags=cfg.features,
        grid=grid,
        static_layer=scenario.static_layer,
        weather_grid=scenario.weather_grid,
        drone_profiles=scenario.drone_profiles,
    )
    gated_results = updater.filter_events(scenario.events, scenario.telemetry_pings)
    accepted_events = [e for e in scenario.events if e.is_ground_truth is not False]

    x_features, feature_names, _norm = FeatureEncoder().encode(
        grid=grid,
        static_layer=scenario.static_layer,
        weather_grid=scenario.weather_grid,
        feature_flags=cfg.features,
    )
    horizon = float(scenario.time_horizon_hours)
    split_time = float(cfg.train_fraction) * horizon
    train_events = [e for e in accepted_events if e.timestamp_hours < split_time]

    model = SpatioTemporalHawkesModel(
        grid=grid,
        static_layer=scenario.static_layer,
        weather_grid=scenario.weather_grid,
        drone_profiles=scenario.drone_profiles,
        feature_flags=cfg.features,
        model_config=cfg.model,
        in_features=int(x_features.shape[1]),
    )
    diagnostics = HawkesTrainer(model=model, config=cfg.model).fit(
        x=x_features,
        events=train_events,
        t_start=0.0,
        t_end=split_time,
    )

    model.eval()
    with torch.no_grad():
        test_ll = float(
            model.log_likelihood(
                x=x_features,
                events=accepted_events,
                t_start=split_time,
                t_end=horizon,
            ).item()
        )
        forecast_tensors = model.forecast_intensity(
            x=x_features,
            history_events=accepted_events,
            t_now=horizon,
            delta_t=cfg.allocation.horizon_delta_t,
        )

    forecast_intensities = {
        dc: t.detach().cpu().numpy().astype(np.float64, copy=True)
        for dc, t in forecast_tensors.items()
    }
    criticality, true_intensities, true_kappas = _aligned_scenario_arrays(scenario, grid.h3_cells)
    true_total = sum(true_intensities.values())

    horizon_overlaps: dict[float, float] = {}
    for h_val in horizons_hours:
        pred_cum = _forecast_cumulative_horizon_scores(
            model=model,
            x_features=x_features,
            history_events=accepted_events,
            t_origin=horizon,
            horizon_hours=float(h_val),
        )
        horizon_overlaps[float(h_val)] = compute_top_k_h3_overlap(
            pred_cum, true_total, grid.h3_cells, k=TOP_K_H3
        )["rank_overlap"]

    allocation = CounterUASAllocator(
        h3_cells=grid.h3_cells,
        criticality=criticality,
        class_intensities=forecast_intensities,
        class_kappas=true_kappas,
        budget=cfg.allocation.budget,
    ).solve(backend=cfg.allocation.solver_backend)

    out = PipelineOutput(
        gated_results=gated_results,
        accepted_events=accepted_events,
        train_ll=float(diagnostics.train_ll),
        test_ll=test_ll,
        diagnostics=diagnostics,
        forecast_intensities=forecast_intensities,
        allocation=allocation,
        feature_names=feature_names,
        learned_physical_scales=model.get_learned_physical_scales(),
        split_time=split_time,
        h3_cells=list(grid.h3_cells),
    )
    return out, horizon_overlaps


def _ungated_metrics(total_true: float, total_fake: float) -> dict[str, float]:
    tp = total_true
    fp = total_fake
    tn = 0.0
    fn = 0.0
    baseline_fp = total_fake
    fpr = 1.0 if total_fake > 0.0 else 0.0
    precision = (tp / (tp + fp)) if (tp + fp) > 0.0 else 0.0
    recall = 1.0 if total_true > 0.0 else 0.0
    f1 = (
        (2.0 * precision * recall) / (precision + recall)
        if (precision + recall) > 0.0
        else 0.0
    )
    return {
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "fpr": fpr,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "total_true": total_true,
        "total_fake": total_fake,
        "baseline_fp": baseline_fp,
        "fp_reduction_pct": 0.0,
    }


def _run_sparse_memory_check(k_ring_large: int = 19) -> dict[str, Any]:
    """Validate bounded O(N + E + N*k) memory scaling on a >1,000-cell H3 theater."""
    adapter = SyntheticAdapter(
        seed=42,
        k_ring=k_ring_large,
        time_horizon_hours=24.0,
        disinformation_rate=0.0,
        target_true_events=0,
        horizon_delta_t=DEFAULT_HORIZON_DELTA_T,
    )
    scenario = adapter.load_scenario()
    grid = HexGrid.from_cells(scenario.h3_cells)
    flags = FeatureFlags()
    model_cfg = ModelConfig()

    x_large, _feature_names, _normalizer = FeatureEncoder().encode(
        grid=grid,
        static_layer=scenario.static_layer,
        weather_grid=scenario.weather_grid,
        feature_flags=flags,
    )
    class_keys = [dc.value for dc in sorted(scenario.drone_profiles.keys(), key=lambda d: d.value)]
    imp_builder = TacticalImpedanceBuilder(
        grid=grid,
        static_layer=scenario.static_layer,
        weather_grid=scenario.weather_grid,
        feature_flags=flags,
        model_config=model_cfg,
        class_keys=class_keys,
    )
    encoder = HybridSpatialEncoder(
        in_features=int(x_large.shape[1]),
        hidden_dim=model_cfg.hidden_dim,
        num_nodes=grid.num_nodes,
        embed_dim=model_cfg.embed_dim,
        sparse_topk_threshold=model_cfg.sparse_topk_threshold,
        sparse_topk=model_cfg.sparse_topk,
        physics_only=False,
    )

    sample_profile = scenario.drone_profiles[DroneClass.FPV_QUADCOPTER]
    with torch.no_grad():
        imp_graph = imp_builder(sample_profile, class_key=DroneClass.FPV_QUADCOPTER.value)
        h_out = encoder(x_large, imp_graph)
        forward_finite = bool(torch.isfinite(h_out).all().item())

    num_nodes = int(grid.num_nodes)
    num_edges = int(imp_graph.edge_index.shape[1])
    adaptive_num_edges = int(num_nodes * encoder.adaptive.sparse_topk)
    is_sparse_mode = bool(encoder.adaptive.is_sparse_mode)

    imp_bytes = int(imp_graph.sparse_memory_bytes())
    enc_bytes = int(encoder.sparse_memory_bytes())
    total_sparse_bytes = imp_bytes + enc_bytes

    single_dense_bytes = int(num_nodes * num_nodes * 4)
    dense_n2_equiv_bytes = int(2 * single_dense_bytes)

    imp_ratio = float(single_dense_bytes / max(imp_bytes, 1))
    enc_ratio = float(single_dense_bytes / max(enc_bytes, 1))
    compression_ratio = float(dense_n2_equiv_bytes / max(total_sparse_bytes, 1))

    passed = bool(
        num_nodes > 1000
        and is_sparse_mode
        and forward_finite
        and total_sparse_bytes < (dense_n2_equiv_bytes / 10.0)
        and imp_bytes < (single_dense_bytes / 10.0)
        and enc_bytes < (single_dense_bytes / 10.0)
    )
    return {
        "k_ring": int(k_ring_large),
        "num_nodes": num_nodes,
        "num_edges": num_edges,
        "adaptive_num_edges": adaptive_num_edges,
        "sparse_topk": int(encoder.adaptive.sparse_topk),
        "is_sparse_mode": is_sparse_mode,
        "forward_finite": forward_finite,
        "imp_sparse_memory_bytes": imp_bytes,
        "enc_sparse_memory_bytes": enc_bytes,
        "sparse_memory_bytes": total_sparse_bytes,
        "single_dense_n2_bytes": single_dense_bytes,
        "dense_n2_equiv_bytes": dense_n2_equiv_bytes,
        "imp_compression_ratio": imp_ratio,
        "enc_compression_ratio": enc_ratio,
        "compression_ratio": compression_ratio,
        "passed": passed,
    }


def _run_q2_gating(seeds: list[int], k_ring: int) -> list[dict[str, Any]]:
    """Sweep disinformation rates evaluating Phase 1 Bayesian gating without training."""
    rows: list[dict[str, Any]] = []
    no_mask_flags = FeatureFlags().with_disabled(
        "use_cloud_occlusion_penalty",
        "use_airport_adsb_clutter_mask",
    )
    full_flags = FeatureFlags()

    for rate in DISINFORMATION_RATES:
        buckets: dict[str, list[dict[str, float]]] = {
            "ungated": [],
            "bayesian_no_occlusion_no_mask": [],
            "bayesian_with_cloud_and_airport_mask": [],
        }
        for seed in seeds:
            adapter = SyntheticAdapter(
                seed=seed,
                k_ring=k_ring,
                time_horizon_hours=DEFAULT_TIME_HORIZON_HOURS,
                disinformation_rate=rate,
                target_true_events=DEFAULT_TARGET_TRUE_EVENTS,
                horizon_delta_t=DEFAULT_HORIZON_DELTA_T,
            )
            res_no_mask = PhanGravPipeline(
                adapter=adapter,
                config=PipelineConfig(features=no_mask_flags, seed=seed),
            ).evaluate_gating()
            res_full = PhanGravPipeline(
                adapter=adapter,
                config=PipelineConfig(features=full_flags, seed=seed),
            ).evaluate_gating()
            res_ungated = _ungated_metrics(res_full["total_true"], res_full["total_fake"])
            buckets["ungated"].append(res_ungated)
            buckets["bayesian_no_occlusion_no_mask"].append(res_no_mask)
            buckets["bayesian_with_cloud_and_airport_mask"].append(res_full)

        metric_keys = (
            "tp",
            "fp",
            "tn",
            "fn",
            "fpr",
            "fp_reduction_pct",
            "precision",
            "recall",
            "f1",
            "total_true",
            "total_fake",
            "baseline_fp",
        )
        for variant, metrics_list in buckets.items():
            entry: dict[str, Any] = {
                "disinformation_rate": float(rate),
                "variant": variant,
            }
            for key in metric_keys:
                entry[key] = _mean([m[key] for m in metrics_list])
            entry["std_fpr"] = _std([m["fpr"] for m in metrics_list])
            entry["std_recall"] = _std([m["recall"] for m in metrics_list])
            rows.append(entry)
    return rows


def _extract_theater_arrays(
    grid: HexGrid,
    static_layer: StaticLayer,
    weather_grid: WeatherGrid,
) -> tuple[dict[str, np.ndarray], dict[str, int]]:
    cells = grid.h3_cells
    elev = np.array([static_layer.cells[c].elevation_m for c in cells], dtype=np.float64)
    bldg = np.array([static_layer.cells[c].building_height_m for c in cells], dtype=np.float64)
    veg = np.array([static_layer.cells[c].vegetation_density for c in cells], dtype=np.float64)
    lc_cost = np.array(
        [_LAND_COVER_COST[static_layer.cells[c].land_cover_class] for c in cells],
        dtype=np.float64,
    )
    road = np.array([static_layer.cells[c].road_proximity for c in cells], dtype=np.float64)
    crit = np.array([static_layer.cells[c].criticality for c in cells], dtype=np.float64)
    civ_air = np.array(
        [static_layer.cells[c].civilian_airport_proximity for c in cells], dtype=np.float64
    )
    mil_air = np.array(
        [static_layer.cells[c].military_airport_proximity for c in cells], dtype=np.float64
    )
    wind_speed = np.array([weather_grid.cells[c].wind_speed_mps for c in cells], dtype=np.float64)
    wind_from_rad = np.radians(
        np.array([weather_grid.cells[c].wind_from_deg for c in cells], dtype=np.float64)
    )
    cloud = np.array([weather_grid.cells[c].cloud_cover for c in cells], dtype=np.float64)
    rain = np.array([weather_grid.cells[c].precipitation_mmh for c in cells], dtype=np.float64)
    temp = np.array([weather_grid.cells[c].temperature_c for c in cells], dtype=np.float64)

    top_crit = [int(i) for i in np.argsort(-crit)[:3]]
    hubs = {
        "hvt_1": top_crit[0],
        "hvt_2": top_crit[1] if len(top_crit) > 1 else top_crit[0],
        "hvt_3": top_crit[2] if len(top_crit) > 2 else top_crit[0],
        "civ_airport": int(np.argmax(civ_air)),
        "mil_airbase": int(np.argmax(mil_air)),
    }
    arrays = {
        "elev": elev,
        "wind_speed": wind_speed,
        "wind_from_rad": wind_from_rad,
        "bldg": bldg,
        "veg": veg,
        "lc_cost": lc_cost,
        "road": road,
        "crit": crit,
        "civ_air": civ_air,
        "mil_air": mil_air,
        "cloud": cloud,
        "rain": rain,
        "temp": temp,
    }
    return arrays, hubs


def _build_multi_regime_timeline(
    seed: int,
    k_ring: int,
    total_days: int,
) -> dict[str, Any]:
    """Generate a deterministic multi-regime continuous-time theater timeline.

    Three non-stationary operational regimes span ``[0, total_days]``:
    - ``regime_a_winter_attrition``: ``[0, 140d)`` — western road-heavy FPV emphasis
    - ``regime_b_summer_maneuver``: ``[140d, 290d)`` — shifted urban/central corridor
    - ``regime_c_current_salvo``: ``[290d, total_days]`` — elevated HVT/airbase OWA salvos
    """
    base_adapter = SyntheticAdapter(
        seed=seed,
        k_ring=k_ring,
        time_horizon_hours=24.0,
        disinformation_rate=0.0,
        target_true_events=0,
    )
    grid = base_adapter.get_grid()
    static_layer = base_adapter.get_static_layer()
    weather_grid = base_adapter.get_weather_grid()
    drone_profiles = base_adapter.get_drone_profiles()
    arrays, hubs = _extract_theater_arrays(grid, static_layer, weather_grid)

    rng = np.random.default_rng(10_000 + int(seed))
    n_nodes = grid.num_nodes
    total_hours = float(total_days) * 24.0

    b1_hours = min(140.0 * 24.0, 0.37 * total_hours)
    b2_hours = min(290.0 * 24.0, 0.77 * total_hours)
    regimes: list[dict[str, Any]] = [
        {"name": "regime_a_winter_attrition", "start_h": 0.0, "end_h": b1_hours},
        {"name": "regime_b_summer_maneuver", "start_h": b1_hours, "end_h": b2_hours},
        {"name": "regime_c_current_salvo", "start_h": b2_hours, "end_h": total_hours},
    ]

    def _regime_at(t_h: float) -> dict[str, Any]:
        for reg in regimes:
            if reg["start_h"] <= t_h < reg["end_h"]:
                return reg
        return regimes[-1]

    # Regime-specific spatial baseline distributions and arrival rates (events/day).
    regime_specs: dict[str, dict[str, Any]] = {
        "regime_a_winter_attrition": {
            "rate_per_day": {
                DroneClass.FPV_QUADCOPTER: 0.50,
                DroneClass.LONG_RANGE_OWA_FIXED_WING: 0.15,
            },
            "spatial": {
                DroneClass.FPV_QUADCOPTER: _softmax_prob(
                    2.6 * arrays["road"]
                    - 1.0 * (arrays["bldg"] / 50.0)
                    - 0.9 * (arrays["rain"] / 14.0)
                    - 0.8 * arrays["civ_air"]
                ),
                DroneClass.LONG_RANGE_OWA_FIXED_WING: _softmax_prob(
                    1.8 * (arrays["crit"] / 10.0) + 1.0 * arrays["veg"] - 1.0 * arrays["civ_air"]
                ),
            },
        },
        "regime_b_summer_maneuver": {
            "rate_per_day": {
                DroneClass.FPV_QUADCOPTER: 0.42,
                DroneClass.LONG_RANGE_OWA_FIXED_WING: 0.28,
            },
            "spatial": {
                DroneClass.FPV_QUADCOPTER: _softmax_prob(
                    2.2 * (arrays["bldg"] / 50.0)
                    + 0.8 * arrays["road"]
                    - 0.6 * (arrays["elev"] / 420.0)
                    - 0.9 * arrays["civ_air"]
                ),
                DroneClass.LONG_RANGE_OWA_FIXED_WING: _softmax_prob(
                    2.0 * (arrays["crit"] / 10.0)
                    + 1.6 * (arrays["bldg"] / 50.0)
                    - 1.0 * arrays["civ_air"]
                ),
            },
        },
        "regime_c_current_salvo": {
            "rate_per_day": {
                DroneClass.FPV_QUADCOPTER: 0.52,
                DroneClass.LONG_RANGE_OWA_FIXED_WING: 0.63,
            },
            "spatial": {
                DroneClass.FPV_QUADCOPTER: _softmax_prob(
                    2.1 * (arrays["crit"] / 10.0)
                    + 1.6 * arrays["road"]
                    - 0.7 * (arrays["rain"] / 14.0)
                    - 1.2 * arrays["civ_air"]
                ),
                DroneClass.LONG_RANGE_OWA_FIXED_WING: _softmax_prob(
                    3.2 * (arrays["crit"] / 10.0)
                    + 2.5 * arrays["mil_air"]
                    - 1.3 * arrays["civ_air"]
                ),
            },
        },
    }

    delta_map = {
        DroneClass.FPV_QUADCOPTER: 0.60,
        DroneClass.LONG_RANGE_OWA_FIXED_WING: 0.45,
    }
    a_self_map = {
        DroneClass.FPV_QUADCOPTER: 0.14,
        DroneClass.LONG_RANGE_OWA_FIXED_WING: 0.08,
    }
    a_diff_map = {
        DroneClass.FPV_QUADCOPTER: 0.22,
        DroneClass.LONG_RANGE_OWA_FIXED_WING: 0.10,
    }
    branch_map = {
        DroneClass.FPV_QUADCOPTER: 0.55,
        DroneClass.LONG_RANGE_OWA_FIXED_WING: 0.50,
    }

    trans_rows = {
        dc: base_adapter._build_sparse_transition_rows(dc, arrays)
        for dc in (DroneClass.FPV_QUADCOPTER, DroneClass.LONG_RANGE_OWA_FIXED_WING)
    }

    hub_1, hub_3, mil_base = hubs["hvt_1"], hubs["hvt_3"], hubs["mil_airbase"]
    salvo_links: dict[int, list[tuple[int, float]]] = {}
    if hub_1 != hub_3:
        salvo_links[hub_1] = [(hub_3, 0.14)]
        salvo_links[hub_3] = [(hub_1, 0.14)]
    if mil_base != hub_1:
        salvo_links.setdefault(mil_base, []).append((hub_1, 0.13))

    max_mu_scale = {
        dc: max(
            spec["rate_per_day"][dc] * (1.0 - branch_map[dc]) / (24.0 * 0.60)
            for spec in regime_specs.values()
        )
        for dc in (DroneClass.FPV_QUADCOPTER, DroneClass.LONG_RANGE_OWA_FIXED_WING)
    }

    tagged_events: list[tuple[EventRecord, str]] = []
    true_history_tuples: dict[DroneClass, list[tuple[float, int]]] = {
        DroneClass.FPV_QUADCOPTER: [],
        DroneClass.LONG_RANGE_OWA_FIXED_WING: [],
    }
    ev_counter = 0
    for dc in (DroneClass.FPV_QUADCOPTER, DroneClass.LONG_RANGE_OWA_FIXED_WING):
        delta_c = delta_map[dc]
        a_self = a_self_map[dc]
        a_diff = a_diff_map[dc]
        out_dst, out_w = trans_rows[dc]
        r_state = np.zeros(n_nodes, dtype=np.float64)
        t_curr = 0.0
        upper_mu = max_mu_scale[dc] * 1.7  # safe envelope over diurnal peak 1.0/0.6

        while t_curr < total_hours:
            lam_bar = upper_mu + float(np.sum(r_state))
            if lam_bar <= 1e-12:
                break
            dt = float(rng.exponential(1.0 / lam_bar))
            t_cand = t_curr + dt
            if t_cand >= total_hours:
                break
            r_state = r_state * math.exp(-delta_c * dt)
            reg = _regime_at(t_cand)
            spec = regime_specs[reg["name"]]
            mu_scale = spec["rate_per_day"][dc] * (1.0 - branch_map[dc]) / (24.0 * 0.60)
            lam_vec = mu_scale * _diurnal_multiplier(dc, t_cand) * spec["spatial"][dc] + r_state
            lam_total = float(np.sum(lam_vec))
            t_curr = t_cand
            if rng.random() <= min(1.0, lam_total / lam_bar) and lam_total > 0.0:
                node_idx = int(rng.choice(n_nodes, p=lam_vec / lam_total))
                base_lat = float(grid.centroids_latlon[node_idx, 0])
                base_lon = float(grid.centroids_latlon[node_idx, 1])
                ev_lat, ev_lon = _offset_latlon_km(
                    base_lat,
                    base_lon,
                    float(rng.normal(0.0, 0.08)),
                    float(rng.normal(0.0, 0.08)),
                )
                ev_cell = grid.quantize_point(ev_lat, ev_lon, snap_to_grid=True)
                ev = EventRecord(
                    event_id=f"reg_{ev_counter:06d}",
                    timestamp_hours=float(t_cand),
                    lat=ev_lat,
                    lon=ev_lon,
                    h3_cell=ev_cell,
                    subject="fpv_team" if dc == DroneClass.FPV_QUADCOPTER else "owa_salvo",
                    relation="launched_strike_near" if dc == DroneClass.FPV_QUADCOPTER else "targeted_sector",
                    target=ev_cell,
                    drone_class=dc,
                    raw_text=f"Verified {reg['name']} {dc.value} event near {ev_cell}",
                    prior_confidence=0.60,
                    is_ground_truth=True,
                )
                ev_counter += 1
                tagged_events.append((ev, str(reg["name"])))
                true_history_tuples[dc].append((float(t_cand), node_idx))

                r_state[node_idx] += a_self
                nbrs = out_dst[node_idx]
                if nbrs.size > 0:
                    r_state[nbrs] += a_diff * out_w[node_idx]
                if dc == DroneClass.LONG_RANGE_OWA_FIXED_WING:
                    for tgt, w_salvo in salvo_links.get(node_idx, ()):
                        r_state[tgt] += w_salvo

    tagged_events.sort(key=lambda item: item[0].timestamp_hours)

    def ground_truth_cumulative(origin_h: float, horizon_h: float) -> np.ndarray:
        """Compute exact ground-truth cumulative intensity vector over [origin_h, origin_h + H]."""
        total_vec = np.zeros(n_nodes, dtype=np.float64)
        n_quad = 8
        pts = np.linspace(origin_h, origin_h + horizon_h, num=n_quad + 1)
        weights = np.full(n_quad + 1, 1.0, dtype=np.float64)
        weights[0] = 0.5
        weights[-1] = 0.5
        dt_quad = horizon_h / float(n_quad)

        for dc in (DroneClass.FPV_QUADCOPTER, DroneClass.LONG_RANGE_OWA_FIXED_WING):
            delta_c = delta_map[dc]
            a_self = a_self_map[dc]
            a_diff = a_diff_map[dc]
            out_dst, out_w = trans_rows[dc]

            # Exact excitation state at origin_h from strictly historical events < origin_h.
            r0 = np.zeros(n_nodes, dtype=np.float64)
            for t_ev, node_idx in true_history_tuples[dc]:
                if t_ev >= origin_h:
                    break
                decay = math.exp(-delta_c * (origin_h - t_ev))
                r0[node_idx] += a_self * decay
                nbrs = out_dst[node_idx]
                if nbrs.size > 0:
                    r0[nbrs] += a_diff * out_w[node_idx] * decay
                if dc == DroneClass.LONG_RANGE_OWA_FIXED_WING:
                    for tgt, w_salvo in salvo_links.get(node_idx, ()):
                        r0[tgt] += w_salvo * decay

            for idx_q, t_q in enumerate(pts):
                reg = _regime_at(float(t_q))
                spec = regime_specs[reg["name"]]
                mu_scale = spec["rate_per_day"][dc] * (1.0 - branch_map[dc]) / (24.0 * 0.60)
                lam_q = (
                    mu_scale * _diurnal_multiplier(dc, float(t_q)) * spec["spatial"][dc]
                    + r0 * math.exp(-delta_c * (float(t_q) - origin_h))
                )
                total_vec += lam_q * weights[idx_q] * dt_quad

        return total_vec

    return {
        "grid": grid,
        "static_layer": static_layer,
        "weather_grid": weather_grid,
        "drone_profiles": drone_profiles,
        "regimes": regimes,
        "regime_at": _regime_at,
        "tagged_events": tagged_events,
        "ground_truth_cumulative": ground_truth_cumulative,
        "total_days": int(total_days),
    }


def _shift_events_relative(
    events: list[EventRecord],
    shift_hours: float,
) -> list[EventRecord]:
    """Shift event timestamps by an exact multiple of 24h so diurnal theta is preserved."""
    return [
        ev.model_copy(update={"timestamp_hours": float(ev.timestamp_hours - shift_hours)})
        for ev in events
    ]


def _integrate_periodic_rate(
    t_cycle: torch.Tensor,
    rate_cycle: torch.Tensor,
    t_a: float,
    t_b: float,
) -> torch.Tensor:
    """Integrate a 24h-periodic scalar rate over ``[t_a, t_b]`` via exact cycle folding."""
    if t_b <= t_a:
        return torch.zeros((), dtype=rate_cycle.dtype, device=rate_cycle.device)

    period = 24.0
    cycle_int = torch.trapezoid(rate_cycle, t_cycle)

    def _antideriv(tau: float) -> torch.Tensor:
        """Integral from 0 to tau >= 0 of the 24h-periodic piecewise-linear rate."""
        n_full = int(math.floor(tau / period))
        rem = tau - float(n_full) * period
        total = float(n_full) * cycle_int
        if rem <= 1e-12:
            return total
        mask_le = t_cycle <= rem
        n_le = int(mask_le.sum().item())
        if n_le >= t_cycle.numel():
            return total + cycle_int
        t_lo = t_cycle[n_le - 1]
        t_hi = t_cycle[n_le]
        frac = (rem - t_lo) / (t_hi - t_lo).clamp(min=1e-12)
        r_rem = (1.0 - frac) * rate_cycle[n_le - 1] + frac * rate_cycle[n_le]
        t_sub = torch.cat([t_cycle[:n_le], t_cycle.new_tensor([rem])], dim=0)
        r_sub = torch.cat([rate_cycle[:n_le], r_rem.unsqueeze(0)], dim=0)
        return total + torch.trapezoid(r_sub, t_sub)

    return _antideriv(float(t_b)) - _antideriv(float(t_a))


def _rolling_cycle_baseline(
    model: SpatioTemporalHawkesModel,
    class_key: str,
    x_features: torch.Tensor,
    imp_graph: Any,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Integrate stable fixed-step RK4 (dt=2.0h) over 72h to extract the 24h diurnal limit cycle.

    Because ``LipschitzODEFunc`` is dissipative (``decay ~ 0.20 h^-1``) and driven by constant
    ``h_spatial`` + 24h-periodic ``theta = t % 24``, integrating ``[0, 72h]`` at ``dt = 2.0h``
    satisfies explicit RK4 stability (``|dt * decay| ~ 0.40 << 2.785``) while letting the
    transient vanish (``exp(-0.20 * 48) < 1e-4``) before extracting ``[48h, 72h]`` as the
    exact diurnal cycle reused across arbitrary 30–365 day Hawkes timelines.
    """
    h_spatial = model.encoders[class_key](x_features, imp_graph)
    h0 = model.h0_params[class_key].to(dtype=x_features.dtype, device=x_features.device)
    t_grid, h_traj = model.odes[class_key].integrate_grid(h0, h_spatial, 0.0, 72.0)
    mask = t_grid >= (48.0 - 1e-9)
    t_cycle = t_grid[mask] - 48.0
    h_cycle = h_traj[mask]
    mu_cycle = model._baseline_from_states(class_key, h_cycle)
    return t_cycle, h_cycle, mu_cycle


def _rolling_log_likelihood(
    model: SpatioTemporalHawkesModel,
    x_features: torch.Tensor,
    events: list[EventRecord],
    t_start: float,
    t_end: float,
) -> tuple[torch.Tensor, int]:
    """Exact continuous-time Hawkes LL over long windows using stable periodic RK4 baseline."""
    dtype = x_features.dtype
    device = x_features.device
    t0 = float(t_start)
    t1 = float(t_end)
    grouped = model._group_events(events, max_time=t1, inclusive_end=False)

    ll_terms: list[torch.Tensor] = []
    total_in_win = 0
    for ck in model.class_keys:
        profile = model._key_to_profile[ck]
        imp_graph = model.impedance_builder(profile, class_key=ck)
        t_cycle, h_cycle, mu_cycle = _rolling_cycle_baseline(model, ck, x_features, imp_graph)
        int_baseline = _integrate_periodic_rate(t_cycle, mu_cycle.sum(dim=1), t0, t1)

        events_idx = grouped[ck]
        in_window = [(tk, sk) for tk, sk in events_idx if tk >= t0 and tk < t1]
        total_in_win += len(in_window)
        if in_window:
            query_theta = torch.tensor(
                [tk % 24.0 for tk, _ in in_window], dtype=dtype, device=device
            )
            h_ev = ContinuousThreatODE.interpolate_states(t_cycle, h_cycle, query_theta)
            mu_ev = model._baseline_from_states(ck, h_ev)
        else:
            mu_ev = None

        delta = model._decay_vector(ck, dtype=dtype, device=device)
        alpha_mat = model.build_excitation_matrix(ck, imp_graph)
        exc_state = torch.zeros(model.num_nodes, dtype=dtype, device=device)
        prev_t: float | None = None
        log_lam_terms: list[torch.Tensor] = []
        ptr = 0
        for tk, sk in events_idx:
            if tk >= t1:
                break
            if prev_t is not None:
                exc_state = exc_state * torch.exp(-delta * (tk - prev_t))
            if tk >= t0:
                assert mu_ev is not None
                lam_k = mu_ev[ptr, sk] + exc_state[sk]
                log_lam_terms.append(torch.log(lam_k.clamp(min=1e-8)))
                ptr += 1
            exc_state = exc_state + alpha_mat[:, sk]
            prev_t = tk

        sum_log_lam = (
            torch.stack(log_lam_terms, dim=0).sum()
            if log_lam_terms
            else torch.zeros((), dtype=dtype, device=device)
        )
        int_exc = model.compute_excitation_integral(ck, imp_graph, events_idx, t0, t1)
        class_ll = sum_log_lam - int_baseline - int_exc
        if not model.model_config.class_conditioned and len(model.drone_classes) > 1 and in_window:
            class_ll = class_ll - float(len(in_window)) * math.log(float(len(model.drone_classes)))
        ll_terms.append(class_ll)

    return torch.stack(ll_terms, dim=0).sum(), total_in_win


def _rolling_forecast_cumulative_scores(
    model: SpatioTemporalHawkesModel,
    x_features: torch.Tensor,
    history_events: list[EventRecord],
    t_origin: float,
    horizon_hours: float,
    n_checkpoints: int = 4,
) -> np.ndarray:
    """Predict cumulative node intensity sum over ``[t_origin, t_origin + H]`` using periodic RK4."""
    h_span = float(horizon_hours)
    fractions = np.linspace(1.0 / n_checkpoints, 1.0, num=n_checkpoints, dtype=np.float64)
    query_t_list = [float(t_origin) + float(frac) * h_span for frac in fractions]
    query_theta = torch.tensor(
        [qt % 24.0 for qt in query_t_list], dtype=x_features.dtype, device=x_features.device
    )

    model.eval()
    with torch.no_grad():
        grouped = model._group_events(history_events, max_time=float(t_origin), inclusive_end=True)
        total = torch.zeros(model.num_nodes, dtype=x_features.dtype, device=x_features.device)
        for ck in model.class_keys:
            profile = model._key_to_profile[ck]
            imp_graph = model.impedance_builder(profile, class_key=ck)
            t_cycle, h_cycle, _mu_cycle = _rolling_cycle_baseline(model, ck, x_features, imp_graph)
            h_q = ContinuousThreatODE.interpolate_states(t_cycle, h_cycle, query_theta)
            mu_q = model._baseline_from_states(ck, h_q)
            delta = model._decay_vector(ck, dtype=x_features.dtype, device=x_features.device)

            ev_list = grouped[ck]
            exc_q = torch.zeros_like(mu_q)
            if ev_list:
                alpha_mat = model.build_excitation_matrix(ck, imp_graph)
                ev_t = torch.tensor([tk for tk, _ in ev_list], dtype=x_features.dtype, device=x_features.device)
                ev_s = torch.tensor([sk for _, sk in ev_list], dtype=torch.long, device=x_features.device)
                cols = alpha_mat[:, ev_s]
                for q_idx, qt in enumerate(query_t_list):
                    dt_elapsed = (qt - ev_t).unsqueeze(0)
                    exc_q[q_idx] = (cols * torch.exp(-delta.unsqueeze(1) * dt_elapsed)).sum(dim=1)
            lam_mean = (mu_q + exc_q).clamp(min=1e-8).mean(dim=0)
            total = total + lam_mean * h_span
        return total.detach().cpu().numpy().astype(np.float64)


def _rolling_fit(
    model: SpatioTemporalHawkesModel,
    x_features: torch.Tensor,
    events_rel: list[EventRecord],
    t_start: float,
    t_end: float,
    *,
    lr: float,
    epochs: int,
    grad_clip_norm: float,
    prior_anchor_weight: float = 0.0,
) -> TrainingDiagnostics:
    """Train (or L2-anchored fine-tune) a rolling-origin model via stable periodic RK4."""
    named_params = [(name, p) for name, p in model.named_parameters() if p.requires_grad]
    param_tensors = [p for _, p in named_params]
    prior_snap = (
        {name: p.detach().clone() for name, p in named_params}
        if prior_anchor_weight > 0.0
        else None
    )
    optimizer = torch.optim.Adam(param_tensors, lr=float(lr))

    loss_history: list[float] = []
    nan_count = 0
    max_grad_norm = 0.0
    final_loss = float("nan")
    train_ll = float("nan")

    for _ in range(max(1, int(epochs))):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        total_ll, n_ev = _rolling_log_likelihood(model, x_features, events_rel, t_start, t_end)
        loss = -total_ll / float(max(1, n_ev))
        if prior_snap is not None:
            anchor = torch.zeros((), dtype=x_features.dtype, device=x_features.device)
            for name, p in named_params:
                anchor = anchor + (p - prior_snap[name]).pow(2).sum()
            loss = loss + float(prior_anchor_weight) * anchor
        if not torch.isfinite(loss):
            nan_count += 1
            continue
        loss.backward()
        if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in param_tensors):
            nan_count += 1
            optimizer.zero_grad(set_to_none=True)
            continue
        gnorm = torch.nn.utils.clip_grad_norm_(param_tensors, float(grad_clip_norm))
        gnorm_val = float(gnorm.item()) if torch.is_tensor(gnorm) else float(gnorm)
        if not math.isfinite(gnorm_val):
            nan_count += 1
            optimizer.zero_grad(set_to_none=True)
            continue
        max_grad_norm = max(max_grad_norm, gnorm_val)
        optimizer.step()
        final_loss = float(loss.detach().item())
        train_ll = float(total_ll.detach().item())
        loss_history.append(final_loss)

    if loss_history:
        model.eval()
        with torch.no_grad():
            eval_ll, _ = _rolling_log_likelihood(model, x_features, events_rel, t_start, t_end)
            if torch.isfinite(eval_ll):
                train_ll = float(eval_ll.item())

    return TrainingDiagnostics(
        final_loss=final_loss,
        train_ll=train_ll,
        nan_count=nan_count,
        max_grad_norm=max_grad_norm,
        sparse_memory_bytes=model.sparse_memory_bytes(),
        loss_history=loss_history,
    )


def _evaluate_model_horizons(
    model: SpatioTemporalHawkesModel,
    x_features: torch.Tensor,
    grid: HexGrid,
    causal_history_rel: list[EventRecord],
    future_events_rel: list[EventRecord],
    origin_rel: float,
    origin_hour: float,
    horizons_hours: tuple[float, ...],
    gt_cum_fn: Any,
) -> dict[float, dict[str, float]]:
    """Evaluate held-out LL, Top-10 H3 rank overlap, Jaccard, and observed hit rate per horizon."""
    results: dict[float, dict[str, float]] = {}
    model.eval()
    with torch.no_grad():
        for h_val in horizons_hours:
            h_f = float(h_val)
            horizon_ev = [e for e in future_events_rel if origin_rel <= e.timestamp_hours < origin_rel + h_f]
            combined = causal_history_rel + horizon_ev
            ll_tensor, _ = _rolling_log_likelihood(
                model=model,
                x_features=x_features,
                events=combined,
                t_start=origin_rel,
                t_end=origin_rel + h_f,
            )
            test_ll = float(ll_tensor.item())
            pred_cum = _rolling_forecast_cumulative_scores(
                model=model,
                x_features=x_features,
                history_events=causal_history_rel,
                t_origin=origin_rel,
                horizon_hours=h_f,
            )
            true_cum = gt_cum_fn(origin_hour, h_f)
            ov = compute_top_k_h3_overlap(pred_cum, true_cum, grid.h3_cells, k=TOP_K_H3)
            top_set = set(ov["pred_top_k_cells"])
            if horizon_ev:
                hits = sum(
                    1
                    for ev in horizon_ev
                    if (
                        ev.h3_cell
                        if ev.h3_cell in grid.cell_to_idx
                        else grid.quantize_point(ev.lat, ev.lon, snap_to_grid=True)
                    )
                    in top_set
                )
                hit_rate = float(hits / len(horizon_ev))
            else:
                hit_rate = float("nan")
            results[h_f] = {
                "horizon_test_ll": test_ll,
                "top10_h3_rank_overlap": float(ov["rank_overlap"]),
                "top10_h3_jaccard": float(ov["jaccard"]),
                "top10_observed_event_hit_rate": hit_rate,
                "n_future_events": float(len(horizon_ev)),
            }
    return results


def _execute_core_fit_job(job: dict[str, Any]) -> dict[str, Any]:
    """Run a single Q1/Q3/Q4/Q5 model fit in a spawned worker process or inline."""
    torch.set_num_threads(1)
    seed = int(job["seed"])
    adapter = SyntheticAdapter(
        seed=seed,
        k_ring=int(job["k_ring"]),
        time_horizon_hours=DEFAULT_TIME_HORIZON_HOURS,
        disinformation_rate=DEFAULT_DISINFO_RATE,
        target_true_events=DEFAULT_TARGET_TRUE_EVENTS,
        horizon_delta_t=DEFAULT_HORIZON_DELTA_T,
    )
    if job["kind"] == "q1":
        out, h_ov = _compute_q1_horizon_overlaps(
            adapter,
            seed=seed,
            epochs=int(job["epochs"]),
            symmetric_baseline=bool(job["symmetric_baseline"]),
            physics_only=bool(job["physics_only"]),
            horizons_hours=tuple(float(h) for h in job["horizons_hours"]),
        )
        horizon_overlaps: dict[float, float] | None = {float(k): float(v) for k, v in h_ov.items()}
    else:
        disabled_flags = tuple(job.get("disabled_flags", ()))
        features = FeatureFlags().with_disabled(*disabled_flags) if disabled_flags else FeatureFlags()
        out = _run_pipeline(
            adapter,
            seed=seed,
            epochs=int(job["epochs"]),
            features=features,
            symmetric_baseline=False,
            physics_only=False,
            class_conditioned=bool(job["class_conditioned"]),
            l1_lambda=float(job["l1_lambda"]),
            use_oracle_events=True,
        )
        horizon_overlaps = None

    diag: TrainingDiagnostics = out.diagnostics
    return {
        "key": (seed, str(job["label"])),
        "seed": seed,
        "label": str(job["label"]),
        "group_name": job.get("group_name"),
        "train_ll": float(out.train_ll),
        "test_ll": float(out.test_ll),
        "nan_count": int(diag.nan_count),
        "max_grad_norm": float(diag.max_grad_norm),
        "final_loss": float(diag.final_loss),
        "sparse_memory_bytes": int(diag.sparse_memory_bytes),
        "horizon_overlaps": horizon_overlaps,
        "allocation_vector": [float(v) for v in np.asarray(out.allocation.allocation_vector, dtype=np.float64).tolist()],
        "kkt_residual": float(out.allocation.kkt_residual),
        "h3_cells": list(out.h3_cells),
        "learned_physical_scales": {
            str(ck): {str(pk): float(pv) for pk, pv in pmap.items()}
            for ck, pmap in out.learned_physical_scales.items()
        },
    }


def _init_empirical_baseline_bias(
    model: SpatioTemporalHawkesModel,
    events_rel: list[EventRecord],
    t_span: float,
) -> None:
    """Initialize each class baseline head bias from causal empirical arrival rate."""
    grouped = model._group_events(events_rel, max_time=float(t_span), inclusive_end=False)
    span_eff = max(1.0, float(t_span))
    n_nodes_eff = max(1.0, float(model.num_nodes))
    with torch.no_grad():
        for ck in model.class_keys:
            n_ck = max(1, len(grouped[ck]))
            mu_emp = max(1e-5, 0.5 * float(n_ck) / (n_nodes_eff * span_eff))
            b_val = math.log(math.expm1(mu_emp)) if mu_emp < 20.0 else mu_emp
            b_val = max(-9.0, min(-2.5, b_val))
            model.baseline_heads[ck].bias.fill_(b_val)


def _execute_rolling_seed_job(job: dict[str, Any]) -> dict[str, Any]:
    """Run all rolling-origin lookbacks and optional regime prior+fine-tune for one seed."""
    torch.set_num_threads(1)
    seed = int(job["seed"])
    k_ring = int(job["k_ring"])
    total_days = int(job["total_days"])
    lookback_days = tuple(int(d) for d in job["lookback_days"])
    horizons_hours = tuple(float(h) for h in job["horizons_hours"])
    origin_hours = [float(h) for h in job["origin_hours"]]
    rolling_epochs = int(job["rolling_epochs"])
    ft_epochs = int(job["ft_epochs"])
    regime_prior_finetune = bool(job["regime_prior_finetune"])
    max_lookback = max(lookback_days)
    flags = FeatureFlags()
    stable_rk4_step = 2.0

    mode_order: list[str] = [f"lookback_{d}d" for d in lookback_days]
    if regime_prior_finetune:
        mode_order.append("regime_prior_finetune")
    mode_horizon_records: dict[str, dict[float, list[dict[str, float]]]] = {
        mode: {float(h): [] for h in horizons_hours} for mode in mode_order
    }
    mode_train_counts: dict[str, list[float]] = {mode: [] for mode in mode_order}
    run_diags: list[dict[str, Any]] = []

    timeline = _build_multi_regime_timeline(seed=seed, k_ring=k_ring, total_days=total_days)
    grid: HexGrid = timeline["grid"]
    static_layer: StaticLayer = timeline["static_layer"]
    weather_grid: WeatherGrid = timeline["weather_grid"]
    drone_profiles: dict[DroneClass, DroneProfile] = timeline["drone_profiles"]
    tagged_events: list[tuple[EventRecord, str]] = timeline["tagged_events"]
    regime_at = timeline["regime_at"]
    gt_cum_fn = timeline["ground_truth_cumulative"]

    x_features, _names, _norm = FeatureEncoder().encode(
        grid=grid,
        static_layer=static_layer,
        weather_grid=weather_grid,
        feature_flags=flags,
    )

    for origin_idx, origin_h in enumerate(origin_hours):
        active_reg = regime_at(origin_h)
        max_h = max(horizons_hours)
        future_raw = [
            ev for ev, _tag in tagged_events if origin_h <= ev.timestamp_hours < origin_h + max_h
        ]

        prior_model_state: dict[str, torch.Tensor] | None = None

        for l_days in lookback_days:
            mode = f"lookback_{l_days}d"
            win_start = origin_h - float(l_days) * 24.0
            shift_h = 24.0 * math.floor(win_start / 24.0)
            origin_rel = origin_h - shift_h
            train_raw = [
                ev for ev, _tag in tagged_events if win_start <= ev.timestamp_hours < origin_h
            ]
            train_rel = _shift_events_relative(train_raw, shift_h)
            future_rel = _shift_events_relative(future_raw, shift_h)
            mode_train_counts[mode].append(float(len(train_rel)))

            model_cfg = ModelConfig(
                epochs=rolling_epochs,
                rk4_step_size=stable_rk4_step,
                lipschitz_scale=ROLLING_LIPSCHITZ_SCALE,
                lr=ROLLING_LR,
                class_conditioned=True,
                seed=seed,
            )
            np.random.seed(seed)
            torch.manual_seed(seed)
            model = SpatioTemporalHawkesModel(
                grid=grid,
                static_layer=static_layer,
                weather_grid=weather_grid,
                drone_profiles=drone_profiles,
                feature_flags=flags,
                model_config=model_cfg,
                in_features=int(x_features.shape[1]),
            )
            _init_empirical_baseline_bias(model, train_rel, origin_rel)
            diag = _rolling_fit(
                model=model,
                x_features=x_features,
                events_rel=train_rel,
                t_start=0.0,
                t_end=origin_rel,
                lr=model_cfg.lr,
                epochs=rolling_epochs,
                grad_clip_norm=model_cfg.grad_clip_norm,
            )
            h_metrics = _evaluate_model_horizons(
                model=model,
                x_features=x_features,
                grid=grid,
                causal_history_rel=train_rel,
                future_events_rel=future_rel,
                origin_rel=origin_rel,
                origin_hour=origin_h,
                horizons_hours=horizons_hours,
                gt_cum_fn=gt_cum_fn,
            )
            for h_val, m in h_metrics.items():
                mode_horizon_records[mode][h_val].append(m)

            longest_h = float(max(horizons_hours))
            run_diags.append(
                {
                    "label": f"rolling_{mode}_o{origin_idx}",
                    "seed": seed,
                    "nan_count": int(diag.nan_count),
                    "max_grad_norm": float(diag.max_grad_norm),
                    "final_loss": float(diag.final_loss),
                    "train_ll": float(diag.train_ll),
                    "test_ll": float(h_metrics[longest_h]["horizon_test_ll"]),
                    "sparse_memory_bytes": int(diag.sparse_memory_bytes),
                }
            )

            if regime_prior_finetune and l_days == max_lookback:
                prior_model_state = {
                    k: v.detach().clone() for k, v in model.state_dict().items()
                }

        if regime_prior_finetune:
            mode = "regime_prior_finetune"
            reg_start = max(
                float(active_reg["start_h"]),
                origin_h - float(REGIME_FINETUNE_WINDOW_DAYS) * 24.0,
            )
            shift_h = 24.0 * math.floor(reg_start / 24.0)
            origin_rel = origin_h - shift_h
            ft_raw = [
                ev
                for ev, tag in tagged_events
                if reg_start <= ev.timestamp_hours < origin_h and tag == active_reg["name"]
            ]
            if not ft_raw:
                ft_raw = [
                    ev for ev, _tag in tagged_events if reg_start <= ev.timestamp_hours < origin_h
                ]
            ft_rel = _shift_events_relative(ft_raw, shift_h)
            future_rel = _shift_events_relative(future_raw, shift_h)
            mode_train_counts[mode].append(float(len(ft_rel)))

            ft_cfg = ModelConfig(
                epochs=ft_epochs,
                rk4_step_size=stable_rk4_step,
                lipschitz_scale=ROLLING_LIPSCHITZ_SCALE,
                lr=ROLLING_FINETUNE_LR,
                class_conditioned=True,
                seed=seed,
            )
            np.random.seed(seed)
            torch.manual_seed(seed)
            ft_model = SpatioTemporalHawkesModel(
                grid=grid,
                static_layer=static_layer,
                weather_grid=weather_grid,
                drone_profiles=drone_profiles,
                feature_flags=flags,
                model_config=ft_cfg,
                in_features=int(x_features.shape[1]),
            )
            if prior_model_state is not None:
                ft_model.load_state_dict(prior_model_state, strict=True)
            else:
                _init_empirical_baseline_bias(ft_model, ft_rel, origin_rel)
            diag_ft = _rolling_fit(
                model=ft_model,
                x_features=x_features,
                events_rel=ft_rel,
                t_start=0.0,
                t_end=origin_rel,
                lr=ft_cfg.lr,
                epochs=ft_epochs,
                grad_clip_norm=ft_cfg.grad_clip_norm,
                prior_anchor_weight=REGIME_PRIOR_ANCHOR_WEIGHT,
            )
            h_metrics = _evaluate_model_horizons(
                model=ft_model,
                x_features=x_features,
                grid=grid,
                causal_history_rel=ft_rel,
                future_events_rel=future_rel,
                origin_rel=origin_rel,
                origin_hour=origin_h,
                horizons_hours=horizons_hours,
                gt_cum_fn=gt_cum_fn,
            )
            for h_val, m in h_metrics.items():
                mode_horizon_records[mode][h_val].append(m)

            longest_h = float(max(horizons_hours))
            run_diags.append(
                {
                    "label": f"rolling_{mode}_o{origin_idx}",
                    "seed": seed,
                    "nan_count": int(diag_ft.nan_count),
                    "max_grad_norm": float(diag_ft.max_grad_norm),
                    "final_loss": float(diag_ft.final_loss),
                    "train_ll": float(diag_ft.train_ll),
                    "test_ll": float(h_metrics[longest_h]["horizon_test_ll"]),
                    "sparse_memory_bytes": int(diag_ft.sparse_memory_bytes),
                }
            )

    return {
        "seed": seed,
        "mode_horizon_records": mode_horizon_records,
        "mode_train_counts": mode_train_counts,
        "run_diags": run_diags,
    }


def _build_rolling_origin_plan(
    *,
    seeds: list[int],
    k_ring: int,
    epochs: int,
    lookback_days: tuple[int, ...],
    horizons_hours: tuple[float, ...],
    rolling_origins: int,
    regime_prior_finetune: bool,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    max_lookback = max(lookback_days)
    max_horizon_days = int(math.ceil(max(horizons_hours) / 24.0))
    origin_spacing_days = 7
    total_days = max_lookback + origin_spacing_days * max(0, rolling_origins - 1) + max_horizon_days + 7
    origin_hours = [
        float(max_lookback + idx * origin_spacing_days) * 24.0
        for idx in range(rolling_origins)
    ]
    rolling_epochs = max(12, min(int(epochs), 30))
    ft_epochs = max(8, rolling_epochs // 2)
    plan_meta = {
        "total_days": int(total_days),
        "origin_hours": origin_hours,
        "rolling_epochs": int(rolling_epochs),
        "ft_epochs": int(ft_epochs),
    }
    jobs = [
        {
            "seed": int(seed),
            "k_ring": int(k_ring),
            "total_days": int(total_days),
            "lookback_days": list(lookback_days),
            "horizons_hours": [float(h) for h in horizons_hours],
            "origin_hours": origin_hours,
            "rolling_epochs": int(rolling_epochs),
            "ft_epochs": int(ft_epochs),
            "regime_prior_finetune": bool(regime_prior_finetune),
        }
        for seed in seeds
    ]
    return plan_meta, jobs


def _run_rolling_origin_benchmark(
    *,
    seeds: list[int],
    k_ring: int,
    epochs: int,
    lookback_days: tuple[int, ...],
    horizons_hours: tuple[float, ...],
    rolling_origins: int,
    regime_prior_finetune: bool,
    all_runs: list[dict[str, Any]],
    workers: int = 1,
    precomputed_seed_results: dict[int, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Run rolling-origin lookback windows (30/90/180/365d) + optional regime prior+fine-tune."""
    plan_meta, jobs = _build_rolling_origin_plan(
        seeds=seeds,
        k_ring=k_ring,
        epochs=epochs,
        lookback_days=lookback_days,
        horizons_hours=horizons_hours,
        rolling_origins=rolling_origins,
        regime_prior_finetune=regime_prior_finetune,
    )
    total_days = plan_meta["total_days"]
    origin_hours = plan_meta["origin_hours"]
    rolling_epochs = plan_meta["rolling_epochs"]
    ft_epochs = plan_meta["ft_epochs"]

    buckets: dict[str, dict[float, list[dict[str, float]]]] = {}
    train_event_counts: dict[str, list[float]] = {}
    mode_order: list[str] = [f"lookback_{d}d" for d in lookback_days]
    if regime_prior_finetune:
        mode_order.append("regime_prior_finetune")
    for mode in mode_order:
        buckets[mode] = {float(h): [] for h in horizons_hours}
        train_event_counts[mode] = []

    if precomputed_seed_results is not None:
        seed_results = precomputed_seed_results
    elif workers > 1 and len(jobs) > 1:
        seed_results = {}
        spawn_ctx = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(max_workers=int(workers), mp_context=spawn_ctx) as pool:
            futs = [pool.submit(_execute_rolling_seed_job, job) for job in jobs]
            for fut in as_completed(futs):
                res = fut.result()
                seed_results[int(res["seed"])] = res
    else:
        seed_results = {}
        for job in jobs:
            print(
                f"[seed {job['seed']}] Building multi-regime timeline ({total_days}d, "
                f"lookbacks={list(lookback_days)}, origins={len(origin_hours)})...",
                flush=True,
            )
            res = _execute_rolling_seed_job(job)
            seed_results[int(res["seed"])] = res

    for seed in seeds:
        res = seed_results[int(seed)]
        for mode in mode_order:
            train_event_counts[mode].extend(res["mode_train_counts"][mode])
            for h_val in horizons_hours:
                buckets[mode][float(h_val)].extend(res["mode_horizon_records"][mode][float(h_val)])
        all_runs.extend(res["run_diags"])

    summary_rows: list[dict[str, Any]] = []
    for mode in mode_order:
        mean_train_n = _mean(train_event_counts[mode])
        for h_val in horizons_hours:
            recs = buckets[mode][float(h_val)]
            hit_vals = [
                r["top10_observed_event_hit_rate"]
                for r in recs
                if math.isfinite(r["top10_observed_event_hit_rate"])
            ]
            summary_rows.append(
                {
                    "mode": mode,
                    "horizon_hours": float(h_val),
                    "mean_train_events": mean_train_n,
                    "mean_future_events": _mean([r["n_future_events"] for r in recs]),
                    "horizon_test_ll": _mean([r["horizon_test_ll"] for r in recs]),
                    "std_horizon_test_ll": _std([r["horizon_test_ll"] for r in recs]),
                    "top10_h3_rank_overlap": _mean([r["top10_h3_rank_overlap"] for r in recs]),
                    "std_top10_h3_rank_overlap": _std([r["top10_h3_rank_overlap"] for r in recs]),
                    "top10_h3_jaccard": _mean([r["top10_h3_jaccard"] for r in recs]),
                    "top10_observed_event_hit_rate": _mean(hit_vals) if hit_vals else None,
                }
            )

    return {
        "lookback_days": list(lookback_days),
        "horizons_hours": [float(h) for h in horizons_hours],
        "rolling_origins": int(rolling_origins),
        "origin_days": [h / 24.0 for h in origin_hours],
        "total_timeline_days": int(total_days),
        "regime_prior_finetune_enabled": bool(regime_prior_finetune),
        "rolling_epochs": int(rolling_epochs),
        "finetune_epochs": int(ft_epochs) if regime_prior_finetune else 0,
        "rows": summary_rows,
    }


def _build_csv_rows(payload: dict[str, Any]) -> list[dict[str, str]]:
    """Flatten all benchmark sections into guaranteed non-empty sanitized CSV rows."""
    csv_rows: list[dict[str, str]] = []

    def add(
        question: str,
        variant: str,
        metric: str,
        value: Any,
        seed_scope: str,
        notes: str = "",
    ) -> None:
        csv_rows.append(
            {
                "question": str(question),
                "variant": str(variant),
                "metric": str(metric),
                "value": _csv_sanitize_value(value),
                "seed_scope": str(seed_scope),
                "notes": str(notes),
            }
        )

    meta = payload.get("metadata", {})
    seeds = meta.get("seeds", [])
    scope = f"mean_{len(seeds)}_seeds" if seeds else "summary"

    # Always emit metadata & stability rows so CSV is never empty.
    stab = payload.get("stability", {})
    add("META", "suite", "num_seeds", len(seeds), scope)
    add("META", "suite", "num_nodes", meta.get("num_nodes"), scope)
    add("META", "suite", "epochs", meta.get("epochs"), scope)
    add("META", "suite", "elapsed_seconds", meta.get("elapsed_seconds"), scope)
    add("STABILITY", "all_runs", "passed", stab.get("passed"), scope)
    add("STABILITY", "all_runs", "total_runs", stab.get("total_runs"), scope)
    add("STABILITY", "all_runs", "total_nan_count", stab.get("total_nan_count"), scope)
    add("STABILITY", "all_runs", "global_max_grad_norm", stab.get("global_max_grad_norm"), scope)

    for row in payload.get("q1_architecture_lift", []):
        v = row["variant"]
        for metric in (
            "train_ll",
            "test_ll",
            "std_test_ll",
            "delta_vs_symmetric_test_ll",
            "nan_count",
            "max_grad_norm",
            "sparse_memory_bytes",
        ):
            if metric in row:
                add("Q1", v, metric, row[metric], scope)
        for h_key, ov_val in sorted(row.get("top10_h3_rank_overlap_by_horizon", {}).items()):
            add("Q1_horizon", v, f"top10_h3_rank_overlap_{h_key}", ov_val, scope)

    sc = payload.get("sparse_memory_check")
    if sc:
        for metric in (
            "num_nodes",
            "num_edges",
            "adaptive_num_edges",
            "imp_sparse_memory_bytes",
            "enc_sparse_memory_bytes",
            "sparse_memory_bytes",
            "single_dense_n2_bytes",
            "dense_n2_equiv_bytes",
            "imp_compression_ratio",
            "enc_compression_ratio",
            "compression_ratio",
            "passed",
        ):
            if metric in sc:
                add("Q1_sparse_check", f"k_ring={sc.get('k_ring')}", metric, sc[metric], "seed_42")

    for row in payload.get("q2_disinformation_gating", []):
        v = f"rate={row['disinformation_rate']:.1f}:{row['variant']}"
        for metric in (
            "fpr",
            "std_fpr",
            "fp_reduction_pct",
            "precision",
            "recall",
            "std_recall",
            "f1",
            "fp",
            "tp",
            "fn",
            "tn",
        ):
            if metric in row:
                add("Q2", v, metric, row[metric], scope)

    for row in payload.get("q3_feature_roi", []):
        v = row["feature_group"]
        for metric in ("full_test_ll", "ablated_test_ll", "delta_test_ll", "std_delta_test_ll"):
            if metric in row:
                add("Q3", v, metric, row[metric], scope, notes=row.get("verdict", ""))

    l1_info = payload.get("q3_l1_shrinkage", {})
    for row in l1_info.get("parameters", []):
        v = row["param_name"]
        for metric in ("mean_abs_unreg", "mean_abs_l1", "delta_abs"):
            if metric in row:
                add(
                    "Q3_L1",
                    v,
                    metric,
                    row[metric],
                    scope,
                    notes=f"l1_lambda={l1_info.get('l1_lambda', DEFAULT_L1_LAMBDA)}",
                )

    for row in payload.get("q4_class_conditioning", []):
        v = row["variant"]
        for metric in (
            "train_ll",
            "test_ll",
            "std_test_ll",
            "realized_utility",
            "std_realized_utility",
            "oracle_utility",
            "utility_capture_pct",
            "kkt_residual",
        ):
            if metric in row:
                add("Q4", v, metric, row[metric], scope)

    for row in payload.get("q5_prescription_sensitivity", []):
        v = row["feature_group"]
        note = (
            f"shift={row.get('allocation_shift_flag','')};"
            f"utility={row.get('utility_impact','')};"
            f"rec={row.get('recommendation','')}"
        )
        for metric in (
            "l1_distance",
            "normalized_l1_shift",
            "std_normalized_l1_shift",
            "cosine_distance",
            "true_utility_delta",
            "std_true_utility_delta",
            "rel_utility_delta",
        ):
            if metric in row:
                add("Q5", v, metric, row[metric], scope, notes=note)

    ro = payload.get("rolling_origin_horizons", {})
    ro_scope = f"{len(seeds)}seeds_x_{ro.get('rolling_origins', 1)}origins"
    for row in ro.get("rows", []):
        v = f"{row['mode']}:h={int(round(row['horizon_hours']))}h"
        for metric in (
            "mean_train_events",
            "mean_future_events",
            "horizon_test_ll",
            "std_horizon_test_ll",
            "top10_h3_rank_overlap",
            "std_top10_h3_rank_overlap",
            "top10_h3_jaccard",
            "top10_observed_event_hit_rate",
        ):
            if metric in row:
                add("RollingOrigin", v, metric, row[metric], ro_scope)

    return csv_rows


def _build_markdown_report(payload: dict[str, Any]) -> str:
    meta = payload["metadata"]
    stab = payload["stability"]
    sc = payload["sparse_memory_check"]

    lines: list[str] = [
        "# PhanGrav - PG Benchmark Report (Q1–Q5 + Rolling-Origin Horizons)",
        "",
        "## Setup & Methodology",
        "",
        f"- **Seeds:** `{meta['seeds']}` (averaged across {len(meta['seeds'])} seeds)",
        f"- **Theater grid:** H3 Resolution 8, `k_ring={meta['k_ring']}` ({meta['num_nodes']} cells), time horizon `T={meta['time_horizon_hours']}h`, chronological split `{meta['train_fraction']:.0%}/{1.0 - meta['train_fraction']:.0%}`",
        f"- **Optimization:** `epochs={meta['epochs']}`, `budget={meta['budget']}`, `horizon_delta_t={meta['horizon_delta_t']}h`, `solver_backend=scipy`",
        f"- **Rolling-origin:** `lookback_days={meta['lookback_days']}`, `horizons_hours={meta['horizons_hours']}`, `rolling_origins={meta['rolling_origins']}`, `regime_prior_finetune={meta['regime_prior_finetune']}`",
        f"- **Evaluation isolation:** Q1, Q3, Q4, and Q5 use `use_oracle_events=True` (eval-only) to isolate Phase 2–5 effects from Phase 1 gating variance; Q2 benchmarks Phase 1 gating directly.",
        f"- **Stability status:** `{'PASS' if stab['passed'] else 'FAIL'}` (`total_runs={stab['total_runs']}`, `total_nan_count={stab['total_nan_count']}`, `max_grad_norm={_format_float(stab['global_max_grad_norm'])}`, runtime `{meta['elapsed_seconds']:.1f}s`)",
        "",
        "---",
        "",
        "## Q1 — Architecture Lift",
        "",
        "| Variant | Train LL | Held-Out Test LL (mean ± std) | Δ vs. Symmetric Test LL | Top-10 H3 (24h / 72h / 168h) | NaN Count | Max Grad Norm | Sparse Bytes |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in payload["q1_architecture_lift"]:
        hov = row.get("top10_h3_rank_overlap_by_horizon", {})
        h_str = " / ".join(
            _format_float(hov.get(f"{int(round(h))}h"), 2) for h in meta["horizons_hours"]
        )
        lines.append(
            f"| `{row['variant']}` | {_format_float(row['train_ll'], 2)} "
            f"| {_format_float(row['test_ll'], 2)} ± {_format_float(row.get('std_test_ll'), 2)} "
            f"| {_format_float(row['delta_vs_symmetric_test_ll'], 2)} "
            f"| {h_str} "
            f"| {int(row['nan_count'])} "
            f"| {_format_float(row['max_grad_norm'], 3)} "
            f"| {int(row['sparse_memory_bytes']):,} |"
        )

    lines.extend(
        [
            "",
            "### Sparse Memory Scaling Check (>1,000 H3 Cells)",
            "",
            "| Metric | Value |",
            "| --- | ---: |",
            f"| `k_ring` / `num_nodes` | {sc['k_ring']} / {sc['num_nodes']:,} |",
            f"| Directed physics edges (`num_edges`) | {sc['num_edges']:,} |",
            f"| Adaptive top-`k` edges (`k={sc['sparse_topk']}`) | {sc['adaptive_num_edges']:,} |",
            f"| Sparse mode active / forward finite | `{sc['is_sparse_mode']}` / `{sc['forward_finite']}` |",
            f"| Impedance sparse vs. dense `(N, N)` | {sc['imp_sparse_memory_bytes']:,} vs. {sc['single_dense_n2_bytes']:,} B ({_format_float(sc['imp_compression_ratio'], 1)}×) |",
            f"| Adaptive encoder sparse vs. dense `(N, N)` | {sc['enc_sparse_memory_bytes']:,} vs. {sc['single_dense_n2_bytes']:,} B ({_format_float(sc['enc_compression_ratio'], 1)}×) |",
            f"| Combined sparse vs. dense pair (`2·N²·4`) | {sc['sparse_memory_bytes']:,} vs. {sc['dense_n2_equiv_bytes']:,} B ({_format_float(sc['compression_ratio'], 1)}×) |",
            f"| Bound (`sparse < dense / 10`) | `{'PASS' if sc['passed'] else 'FAIL'}` |",
            "",
            "---",
            "",
            "## Q2 — Disinformation Gating",
            "",
            "At `disinformation_rate=0.0`, `total_fake=0`, so `FPR=0.0` and `FP Reduction=0.0%` by convention.",
            "",
            "| Disinfo Rate | Variant | FPR (mean ± std) | FP Reduction (%) | Precision | Recall (mean ± std) | F1 |",
            "| ---: | --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in payload["q2_disinformation_gating"]:
        lines.append(
            f"| {row['disinformation_rate']:.1f} | `{row['variant']}` "
            f"| {_format_float(row['fpr'], 4)} ± {_format_float(row.get('std_fpr'), 4)} "
            f"| {_format_float(row['fp_reduction_pct'], 1)}% "
            f"| {_format_float(row['precision'], 4)} "
            f"| {_format_float(row['recall'], 4)} ± {_format_float(row.get('std_recall'), 4)} "
            f"| {_format_float(row['f1'], 4)} |"
        )

    lines.extend(
        [
            "",
            "---",
            "",
            "## Q3 — Environmental & Topology ROI",
            "",
            f"`Δ Test LL = full_test_ll - ablated_test_ll` (positive means removing the feature hurt held-out log-likelihood). ROI verdict is `POSITIVE` if mean `Δ Test LL > {ROI_NOISE_THRESHOLD_LL}`, else `MARGINAL/NOISE`.",
            "",
            "| Feature Group | Disabled Flag(s) | Full Test LL | Ablated Test LL | Δ Test LL (mean ± std) | ROI Verdict |",
            "| --- | --- | ---: | ---: | ---: | --- |",
        ]
    )
    for row in payload["q3_feature_roi"]:
        flags_str = ", ".join(f"`{f}`" for f in row["flags"])
        lines.append(
            f"| `{row['feature_group']}` | {flags_str} "
            f"| {_format_float(row['full_test_ll'], 2)} "
            f"| {_format_float(row['ablated_test_ll'], 2)} "
            f"| {_format_float(row['delta_test_ll'], 2)} ± {_format_float(row['std_delta_test_ll'], 2)} "
            f"| `{row['verdict']}` |"
        )

    l1_info = payload["q3_l1_shrinkage"]
    lines.extend(
        [
            "",
            f"### L1 Physical-Scale Shrinkage (`l1_lambda={l1_info['l1_lambda']}`)",
            "",
            f"Unregularized test LL: `{_format_float(l1_info['unreg_test_ll'], 2)}` | L1-regularized test LL: `{_format_float(l1_info['l1_test_ll'], 2)}`.",
            "",
            "| Impedance Parameter | Mean |scale| (Unreg) | Mean |scale| (L1) | Δ |scale| | FPV |scale| (L1) | OWA |scale| (L1) |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in l1_info["parameters"]:
        pc = row["per_class_abs_l1"]
        fpv_v = pc.get(DroneClass.FPV_QUADCOPTER.value)
        owa_v = pc.get(DroneClass.LONG_RANGE_OWA_FIXED_WING.value)
        lines.append(
            f"| `{row['param_name']}` "
            f"| {_format_float(row['mean_abs_unreg'], 4)} "
            f"| {_format_float(row['mean_abs_l1'], 4)} "
            f"| {_format_float(row['delta_abs'], 4)} "
            f"| {_format_float(fpv_v, 4) if fpv_v is not None else '—'} "
            f"| {_format_float(owa_v, 4) if owa_v is not None else '—'} |"
        )

    lines.extend(
        [
            "",
            "---",
            "",
            "## Q4 — Drone-Class Conditioning",
            "",
            "Realized OR utility evaluates each strategy's allocation against ground-truth `true_class_intensities` and true class-specific `kappa_c`.",
            "",
            "| Variant | Train LL | Held-Out Test LL (mean ± std) | Realized Utility (mean ± std) | Oracle Ceiling | Utility Capture (%) | KKT Residual |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in payload["q4_class_conditioning"]:
        lines.append(
            f"| `{row['variant']}` | {_format_float(row['train_ll'], 2)} "
            f"| {_format_float(row['test_ll'], 2)} ± {_format_float(row.get('std_test_ll'), 2)} "
            f"| {_format_float(row['realized_utility'], 4)} ± {_format_float(row.get('std_realized_utility'), 4)} "
            f"| {_format_float(row['oracle_utility'], 4)} "
            f"| {_format_float(row['utility_capture_pct'], 1)}% "
            f"| {row['kkt_residual']:.2e} |"
        )

    lines.extend(
        [
            "",
            "---",
            "",
            "## Q5 — Prescription Sensitivity (Separated Shift vs. Sign-Aware Utility)",
            "",
            f"- **Axis 1 (Shift magnitude):** `HIGH_SHIFT` if `normalized_l1_shift >= {SHIFT_KEEP_THRESHOLD}`, else `LOW_SHIFT`.",
            f"- **Axis 2 (Sign-aware utility):** `True Utility Δ = utility(a_ablated) - utility(a_ref)`. Relative threshold `±{REL_UTILITY_LOSS_KEEP_THRESHOLD:.1%}` of oracle ceiling (`BENEFICIAL_HURTS_IF_DROPPED` -> `KEEP`, `HARMFUL_IMPROVES_IF_DROPPED` -> `DROP_HARMFUL`, `NEUTRAL` + `HIGH_SHIFT` -> `REVIEW_SHIFT_NEUTRAL`, `NEUTRAL` + `LOW_SHIFT` -> `CANDIDATE_DROP`).",
            "",
            "| Feature Group | L1 Dist | Norm L1 Shift (mean ± std) | Cosine Dist | Shift Flag | Signed Utility Δ (mean ± std) | Rel Util Δ (%) | Utility Impact | Recommendation |",
            "| --- | ---: | ---: | ---: | --- | ---: | ---: | --- | --- |",
        ]
    )
    for row in payload["q5_prescription_sensitivity"]:
        lines.append(
            f"| `{row['feature_group']}` | {_format_float(row['l1_distance'], 3)} "
            f"| {_format_float(row['normalized_l1_shift'], 4)} ± {_format_float(row.get('std_normalized_l1_shift'), 4)} "
            f"| {_format_float(row['cosine_distance'], 4)} "
            f"| `{row['allocation_shift_flag']}` "
            f"| {_format_float(row['true_utility_delta'], 5)} ± {_format_float(row.get('std_true_utility_delta'), 5)} "
            f"| {_format_float(100.0 * row['rel_utility_delta'], 2)}% "
            f"| `{row['utility_impact']}` "
            f"| `{row['recommendation']}` |"
        )

    ro = payload.get("rolling_origin_horizons", {})
    if ro.get("rows"):
        lines.extend(
            [
                "",
                "---",
                "",
                "## Rolling-Origin Lookbacks & Multi-Horizon Evaluation (24h / 72h / 168h)",
                "",
                f"- **Timeline:** `{ro['total_timeline_days']}d` (3 operational regimes; origin days `{ro['origin_days']}`)",
                f"- **Regime-tagged prior + fine-tune:** `{ro['regime_prior_finetune_enabled']}` (`rolling_epochs={ro['rolling_epochs']}`, `finetune_epochs={ro['finetune_epochs']}`, `prior_anchor_weight={REGIME_PRIOR_ANCHOR_WEIGHT}`)",
                "",
                "| Lookback / Mode | Horizon | Train Events | Future Events | Horizon Test LL (mean ± std) | Top-10 H3 Overlap (mean ± std) | Top-10 Jaccard | Obs. Hit Rate |",
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for row in ro["rows"]:
            hit = row["top10_observed_event_hit_rate"]
            hit_str = f"{_format_float(100.0 * hit, 1)}%" if hit is not None and math.isfinite(hit) else "—"
            lines.append(
                f"| `{row['mode']}` | {int(round(row['horizon_hours']))}h "
                f"| {_format_float(row['mean_train_events'], 1)} "
                f"| {_format_float(row['mean_future_events'], 1)} "
                f"| {_format_float(row['horizon_test_ll'], 2)} ± {_format_float(row['std_horizon_test_ll'], 2)} "
                f"| {_format_float(row['top10_h3_rank_overlap'], 3)} ± {_format_float(row['std_top10_h3_rank_overlap'], 3)} "
                f"| {_format_float(row['top10_h3_jaccard'], 3)} "
                f"| {hit_str} |"
            )

    if stab["errors"]:
        lines.extend(["", "---", "", "## Stability Failures", ""])
        for err in stab["errors"]:
            lines.append(f"- {err}")

    lines.append("")
    return "\n".join(lines)


def _atomic_write_text(path: Path, text: str) -> None:
    tmp_path = path.with_name(f".{path.name}.tmp")
    with tmp_path.open("w", encoding="utf-8", newline="") as fh:
        fh.write(text)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp_path, path)


def _write_artifacts(output_dir: Path, payload: dict[str, Any]) -> dict[str, int]:
    """Write JSON, CSV, and Markdown atomically and verify CSV is non-empty and well-formed."""
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "benchmark_results.json"
    csv_path = output_dir / "benchmark_results.csv"
    md_path = output_dir / "benchmark_report.md"

    csv_rows = _build_csv_rows(payload)
    if not csv_rows:
        raise RuntimeError("CSV serialization produced 0 rows; refusing to emit empty CSV.")

    json_text = json.dumps(_json_sanitize(payload), indent=2, allow_nan=False) + "\n"
    _atomic_write_text(json_path, json_text)

    csv_tmp = csv_path.with_name(f".{csv_path.name}.tmp")
    fieldnames = list(CSV_FIELDNAMES)
    with csv_tmp.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(csv_rows)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(csv_tmp, csv_path)

    # Read back and verify non-empty CSV integrity.
    if csv_path.stat().st_size == 0:
        raise RuntimeError(f"Serialized CSV {csv_path} is 0 bytes.")
    with csv_path.open("r", newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames != fieldnames:
            raise RuntimeError(f"CSV header mismatch: {reader.fieldnames} != {fieldnames}")
        read_count = sum(1 for _ in reader)
    if read_count != len(csv_rows):
        raise RuntimeError(f"CSV row count mismatch: read {read_count} != wrote {len(csv_rows)}")

    md_text = _build_markdown_report(payload)
    _atomic_write_text(md_path, md_text)
    return {
        "csv_rows": read_count,
        "csv_bytes": int(csv_path.stat().st_size),
    }


def run_benchmark(
    *,
    num_seeds: int,
    k_ring: int,
    epochs: int,
    output_dir: Path,
    lookback_days: tuple[int, ...] = DEFAULT_LOOKBACK_DAYS,
    horizons_hours: tuple[float, ...] = DEFAULT_HORIZONS_HOURS,
    rolling_origins: int = 1,
    regime_prior_finetune: bool = True,
    workers: int = 1,
) -> dict[str, Any]:
    start_time = time.perf_counter()
    torch.set_num_threads(1)

    workers = max(1, int(workers))
    seeds = [42 + idx for idx in range(num_seeds)]
    all_runs: list[dict[str, Any]] = []

    q1_records: dict[str, list[dict[str, Any]]] = {
        "full_phangrav": [],
        "physics_only_asymmetric": [],
        "symmetric_graph_baseline": [],
    }
    q4_records: dict[str, list[dict[str, float]]] = {
        "class_conditioned_true": [],
        "class_conditioned_false_pooled": [],
    }
    q3_records: dict[str, list[dict[str, float]]] = {
        name: [] for name, _flags in FEATURE_ABLATIONS
    }
    q5_records: dict[str, list[dict[str, float]]] = {
        name: [] for name, _flags in FEATURE_ABLATIONS
    }
    l1_unreg_scales: list[dict[str, dict[str, float]]] = []
    l1_reg_scales: list[dict[str, dict[str, float]]] = []
    l1_unreg_test_lls: list[float] = []
    l1_reg_test_lls: list[float] = []
    oracle_utilities: list[float] = []
    theater_num_nodes = 0

    _rolling_plan_meta, rolling_jobs = _build_rolling_origin_plan(
        seeds=seeds,
        k_ring=k_ring,
        epochs=epochs,
        lookback_days=lookback_days,
        horizons_hours=horizons_hours,
        rolling_origins=rolling_origins,
        regime_prior_finetune=regime_prior_finetune,
    )

    core_jobs: list[dict[str, Any]] = []
    for seed in seeds:
        core_jobs.append(
            {
                "kind": "q1",
                "seed": int(seed),
                "k_ring": int(k_ring),
                "epochs": int(epochs),
                "label": "full_phangrav",
                "symmetric_baseline": False,
                "physics_only": False,
                "horizons_hours": [float(h) for h in horizons_hours],
            }
        )
        for label, sym_flag, phys_flag in (
            ("physics_only_asymmetric", False, True),
            ("symmetric_graph_baseline", True, True),
        ):
            core_jobs.append(
                {
                    "kind": "q1",
                    "seed": int(seed),
                    "k_ring": int(k_ring),
                    "epochs": int(epochs),
                    "label": label,
                    "symmetric_baseline": sym_flag,
                    "physics_only": phys_flag,
                    "horizons_hours": [float(h) for h in horizons_hours],
                }
            )
        core_jobs.append(
            {
                "kind": "pipeline",
                "seed": int(seed),
                "k_ring": int(k_ring),
                "epochs": int(epochs),
                "label": "class_conditioned_false_pooled",
                "disabled_flags": [],
                "class_conditioned": False,
                "l1_lambda": 0.0,
            }
        )
        core_jobs.append(
            {
                "kind": "pipeline",
                "seed": int(seed),
                "k_ring": int(k_ring),
                "epochs": int(epochs),
                "label": "full_l1_regularized",
                "disabled_flags": [],
                "class_conditioned": True,
                "l1_lambda": float(DEFAULT_L1_LAMBDA),
            }
        )
        for group_name, disabled_flags in FEATURE_ABLATIONS:
            core_jobs.append(
                {
                    "kind": "pipeline",
                    "seed": int(seed),
                    "k_ring": int(k_ring),
                    "epochs": int(epochs),
                    "label": f"ablation_{group_name}",
                    "group_name": group_name,
                    "disabled_flags": list(disabled_flags),
                    "class_conditioned": True,
                    "l1_lambda": 0.0,
                }
            )

    core_results: dict[tuple[int, str], dict[str, Any]] = {}
    rolling_results: dict[int, dict[str, Any]] | None = None

    if workers > 1:
        rolling_results = {}
        total_jobs = len(rolling_jobs) + len(core_jobs)
        completed_jobs = 0
        print(
            f"[parallel] Launching {total_jobs} jobs ({len(rolling_jobs)} rolling-origin + "
            f"{len(core_jobs)} core fits) with workers={workers} (spawn)...",
            flush=True,
        )
        spawn_ctx = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(max_workers=workers, mp_context=spawn_ctx) as pool:
            # Longest-processing-time-first: submit rolling-origin seed jobs first so ~12s core fits pack the tail.
            future_meta: dict[Any, str] = {}
            for rjob in rolling_jobs:
                future_meta[pool.submit(_execute_rolling_seed_job, rjob)] = "rolling"
            for cjob in core_jobs:
                future_meta[pool.submit(_execute_core_fit_job, cjob)] = "core"

            for fut in as_completed(future_meta):
                kind = future_meta[fut]
                res = fut.result()
                completed_jobs += 1
                if kind == "rolling":
                    rolling_results[int(res["seed"])] = res
                    tag = f"rolling seed={res['seed']}"
                else:
                    core_results[res["key"]] = res
                    tag = f"seed={res['seed']} {res['label']}"
                if completed_jobs == total_jobs or completed_jobs % 10 == 0 or kind == "rolling":
                    elapsed = time.perf_counter() - start_time
                    print(
                        f"[progress] {completed_jobs}/{total_jobs} completed ({elapsed:.1f}s) — {tag}",
                        flush=True,
                    )
    else:
        for cjob in core_jobs:
            print(f"[seed {cjob['seed']}] Running {cjob['label']}...", flush=True)
            res = _execute_core_fit_job(cjob)
            core_results[res["key"]] = res

    def _append_diag(rec: dict[str, Any]) -> None:
        all_runs.append(
            {
                "label": rec["label"],
                "seed": int(rec["seed"]),
                "nan_count": int(rec["nan_count"]),
                "max_grad_norm": float(rec["max_grad_norm"]),
                "final_loss": float(rec["final_loss"]),
                "train_ll": float(rec["train_ll"]),
                "test_ll": float(rec["test_ll"]),
                "sparse_memory_bytes": int(rec["sparse_memory_bytes"]),
            }
        )

    for seed in seeds:
        adapter = SyntheticAdapter(
            seed=seed,
            k_ring=k_ring,
            time_horizon_hours=DEFAULT_TIME_HORIZON_HOURS,
            disinformation_rate=DEFAULT_DISINFO_RATE,
            target_true_events=DEFAULT_TARGET_TRUE_EVENTS,
            horizon_delta_t=DEFAULT_HORIZON_DELTA_T,
        )
        scenario = adapter.load_scenario()
        theater_num_nodes = len(scenario.h3_cells)

        # Shared reference run: Q1 full_phangrav, Q3 baseline, Q4 split-class, Q5 a_ref.
        full_ref = core_results[(seed, "full_phangrav")]
        _append_diag(full_ref)
        q1_records["full_phangrav"].append(
            {
                "train_ll": full_ref["train_ll"],
                "test_ll": full_ref["test_ll"],
                "nan_count": float(full_ref["nan_count"]),
                "max_grad_norm": full_ref["max_grad_norm"],
                "sparse_memory_bytes": float(full_ref["sparse_memory_bytes"]),
                "horizon_overlaps": full_ref["horizon_overlaps"],
            }
        )
        l1_unreg_scales.append(full_ref["learned_physical_scales"])
        l1_unreg_test_lls.append(full_ref["test_ll"])

        criticality, true_intensities, true_kappas = _aligned_scenario_arrays(
            scenario, full_ref["h3_cells"]
        )
        oracle_alloc = CounterUASAllocator(
            h3_cells=full_ref["h3_cells"],
            criticality=criticality,
            class_intensities=true_intensities,
            class_kappas=true_kappas,
            budget=DEFAULT_BUDGET,
        ).solve(backend="scipy")
        oracle_utility = float(oracle_alloc.expected_utility)
        oracle_utilities.append(oracle_utility)

        a_ref = np.asarray(full_ref["allocation_vector"], dtype=np.float64)
        full_true_utility = CounterUASAllocator.evaluate_utility(
            a_ref,
            criticality,
            true_intensities,
            true_kappas,
        )
        q4_records["class_conditioned_true"].append(
            {
                "train_ll": full_ref["train_ll"],
                "test_ll": full_ref["test_ll"],
                "realized_utility": full_true_utility,
                "oracle_utility": oracle_utility,
                "utility_capture_pct": (
                    (100.0 * full_true_utility / oracle_utility)
                    if oracle_utility > 0.0
                    else 0.0
                ),
                "kkt_residual": full_ref["kkt_residual"],
            }
        )

        # Q1 remaining baselines.
        for label in ("physics_only_asymmetric", "symmetric_graph_baseline"):
            out = core_results[(seed, label)]
            _append_diag(out)
            q1_records[label].append(
                {
                    "train_ll": out["train_ll"],
                    "test_ll": out["test_ll"],
                    "nan_count": float(out["nan_count"]),
                    "max_grad_norm": out["max_grad_norm"],
                    "sparse_memory_bytes": float(out["sparse_memory_bytes"]),
                    "horizon_overlaps": out["horizon_overlaps"],
                }
            )

        # Q4 pooled global baseline.
        pooled_out = core_results[(seed, "class_conditioned_false_pooled")]
        _append_diag(pooled_out)
        pooled_true_utility = CounterUASAllocator.evaluate_utility(
            np.asarray(pooled_out["allocation_vector"], dtype=np.float64),
            criticality,
            true_intensities,
            true_kappas,
        )
        q4_records["class_conditioned_false_pooled"].append(
            {
                "train_ll": pooled_out["train_ll"],
                "test_ll": pooled_out["test_ll"],
                "realized_utility": pooled_true_utility,
                "oracle_utility": oracle_utility,
                "utility_capture_pct": (
                    (100.0 * pooled_true_utility / oracle_utility)
                    if oracle_utility > 0.0
                    else 0.0
                ),
                "kkt_residual": pooled_out["kkt_residual"],
            }
        )

        # Q3 L1-regularized fit on full feature set.
        l1_out = core_results[(seed, "full_l1_regularized")]
        _append_diag(l1_out)
        l1_reg_scales.append(l1_out["learned_physical_scales"])
        l1_reg_test_lls.append(l1_out["test_ll"])

        # Q3 & Q5 shared single-toggle leave-one-out feature ablations.
        for group_name, _disabled_flags in FEATURE_ABLATIONS:
            abl_out = core_results[(seed, f"ablation_{group_name}")]
            _append_diag(abl_out)
            q3_records[group_name].append(
                {
                    "full_test_ll": full_ref["test_ll"],
                    "ablated_test_ll": abl_out["test_ll"],
                    "delta_test_ll": full_ref["test_ll"] - abl_out["test_ll"],
                }
            )
            a_abl = np.asarray(abl_out["allocation_vector"], dtype=np.float64)
            shift = allocation_shift_metrics(
                a_ref,
                a_abl,
                DEFAULT_BUDGET,
            )
            abl_true_utility = CounterUASAllocator.evaluate_utility(
                a_abl,
                criticality,
                true_intensities,
                true_kappas,
            )
            q5_records[group_name].append(
                {
                    "l1_distance": shift["l1_distance"],
                    "normalized_l1_shift": shift["normalized_l1_shift"],
                    "cosine_distance": shift["cosine_distance"],
                    "true_utility_delta": abl_true_utility - full_true_utility,
                }
            )

    # Q1 summary.
    sym_mean_test_ll = _mean([r["test_ll"] for r in q1_records["symmetric_graph_baseline"]])
    q1_summary: list[dict[str, Any]] = []
    for variant in (
        "full_phangrav",
        "physics_only_asymmetric",
        "symmetric_graph_baseline",
    ):
        recs = q1_records[variant]
        test_lls = [r["test_ll"] for r in recs]
        mean_test_ll = _mean(test_lls)
        ov_by_h = {
            f"{int(round(h))}h": _mean([r["horizon_overlaps"][float(h)] for r in recs])
            for h in horizons_hours
        }
        q1_summary.append(
            {
                "variant": variant,
                "train_ll": _mean([r["train_ll"] for r in recs]),
                "test_ll": mean_test_ll,
                "std_test_ll": _std(test_lls),
                "delta_vs_symmetric_test_ll": mean_test_ll - sym_mean_test_ll,
                "nan_count": int(sum(r["nan_count"] for r in recs)),
                "max_grad_norm": float(max(r["max_grad_norm"] for r in recs)),
                "sparse_memory_bytes": int(round(_mean([r["sparse_memory_bytes"] for r in recs]))),
                "top10_h3_rank_overlap_by_horizon": ov_by_h,
            }
        )

    # Dedicated >1,000-cell sparse memory bound check.
    print("[sparse check] Validating k_ring=19 (1,141 H3 Res-8 cells)...", flush=True)
    sparse_check = _run_sparse_memory_check(k_ring_large=19)

    # Q2 disinformation gating sweep.
    print("[Q2] Sweeping disinformation rates (0.0, 0.3, 0.5, 0.7)...", flush=True)
    q2_summary = _run_q2_gating(seeds=seeds, k_ring=k_ring)

    # Q3 ROI summary.
    q3_summary: list[dict[str, Any]] = []
    for group_name, disabled_flags in FEATURE_ABLATIONS:
        recs = q3_records[group_name]
        deltas = [r["delta_test_ll"] for r in recs]
        mean_delta = _mean(deltas)
        verdict = "POSITIVE" if mean_delta > ROI_NOISE_THRESHOLD_LL else "MARGINAL/NOISE"
        q3_summary.append(
            {
                "feature_group": group_name,
                "flags": list(disabled_flags),
                "full_test_ll": _mean([r["full_test_ll"] for r in recs]),
                "ablated_test_ll": _mean([r["ablated_test_ll"] for r in recs]),
                "delta_test_ll": mean_delta,
                "std_delta_test_ll": _std(deltas),
                "verdict": verdict,
            }
        )

    # Q3 L1 shrinkage summary across PARAM_NAMES and drone classes.
    class_keys = sorted({ck for scale_map in l1_reg_scales for ck in scale_map.keys()})
    l1_param_rows: list[dict[str, Any]] = []
    for pname in PARAM_NAMES:
        unreg_vals = [
            abs(float(scale_map[ck][pname]))
            for scale_map in l1_unreg_scales
            for ck in scale_map
            if pname in scale_map[ck]
        ]
        l1_vals = [
            abs(float(scale_map[ck][pname]))
            for scale_map in l1_reg_scales
            for ck in scale_map
            if pname in scale_map[ck]
        ]
        per_class_abs_l1: dict[str, float] = {}
        for ck in class_keys:
            ck_vals = [
                abs(float(scale_map[ck][pname]))
                for scale_map in l1_reg_scales
                if ck in scale_map and pname in scale_map[ck]
            ]
            if ck_vals:
                per_class_abs_l1[ck] = _mean(ck_vals)
        mean_unreg = _mean(unreg_vals)
        mean_l1 = _mean(l1_vals)
        l1_param_rows.append(
            {
                "param_name": pname,
                "mean_abs_unreg": mean_unreg,
                "mean_abs_l1": mean_l1,
                "delta_abs": mean_l1 - mean_unreg,
                "per_class_abs_l1": per_class_abs_l1,
            }
        )

    q3_l1_summary = {
        "l1_lambda": DEFAULT_L1_LAMBDA,
        "unreg_test_ll": _mean(l1_unreg_test_lls),
        "l1_test_ll": _mean(l1_reg_test_lls),
        "parameters": l1_param_rows,
    }

    # Q4 class conditioning summary.
    q4_summary: list[dict[str, Any]] = []
    for variant in ("class_conditioned_true", "class_conditioned_false_pooled"):
        recs = q4_records[variant]
        test_lls = [r["test_ll"] for r in recs]
        real_utils = [r["realized_utility"] for r in recs]
        q4_summary.append(
            {
                "variant": variant,
                "train_ll": _mean([r["train_ll"] for r in recs]),
                "test_ll": _mean(test_lls),
                "std_test_ll": _std(test_lls),
                "realized_utility": _mean(real_utils),
                "std_realized_utility": _std(real_utils),
                "oracle_utility": _mean([r["oracle_utility"] for r in recs]),
                "utility_capture_pct": _mean([r["utility_capture_pct"] for r in recs]),
                "kkt_residual": float(max(r["kkt_residual"] for r in recs)),
            }
        )

    # Q5 prescription sensitivity summary (separated shift magnitude vs sign-aware utility Δ).
    mean_oracle_utility = _mean(oracle_utilities)
    q5_summary: list[dict[str, Any]] = []
    for group_name, _disabled_flags in FEATURE_ABLATIONS:
        recs = q5_records[group_name]
        norm_l1s = [r["normalized_l1_shift"] for r in recs]
        util_deltas = [r["true_utility_delta"] for r in recs]
        mean_norm_l1 = _mean(norm_l1s)
        mean_util_delta = _mean(util_deltas)
        cls_info = classify_q5_sensitivity(
            normalized_l1_shift=mean_norm_l1,
            true_utility_delta=mean_util_delta,
            oracle_utility=mean_oracle_utility,
        )
        q5_summary.append(
            {
                "feature_group": group_name,
                "l1_distance": _mean([r["l1_distance"] for r in recs]),
                "normalized_l1_shift": mean_norm_l1,
                "std_normalized_l1_shift": _std(norm_l1s),
                "cosine_distance": _mean([r["cosine_distance"] for r in recs]),
                "true_utility_delta": mean_util_delta,
                "std_true_utility_delta": _std(util_deltas),
                "rel_utility_delta": cls_info["rel_utility_delta"],
                "allocation_shift_flag": cls_info["allocation_shift_flag"],
                "utility_impact": cls_info["utility_impact"],
                "recommendation": cls_info["recommendation"],
            }
        )

    # Rolling-origin lookback & multi-horizon benchmark.
    print(
        f"[RollingOrigin] Merging/running lookbacks={list(lookback_days)}d, "
        f"horizons={[int(round(h)) for h in horizons_hours]}h, "
        f"regime_prior_finetune={regime_prior_finetune}...",
        flush=True,
    )
    rolling_summary = _run_rolling_origin_benchmark(
        seeds=seeds,
        k_ring=k_ring,
        epochs=epochs,
        lookback_days=lookback_days,
        horizons_hours=horizons_hours,
        rolling_origins=rolling_origins,
        regime_prior_finetune=regime_prior_finetune,
        all_runs=all_runs,
        workers=1,
        precomputed_seed_results=rolling_results,
    )

    # Hard numerical stability and sparse-memory assertions.
    stability_errors: list[str] = []
    total_nan_count = 0
    global_max_grad_norm = 0.0
    for run in all_runs:
        total_nan_count += int(run["nan_count"])
        grad_norm = float(run["max_grad_norm"])
        if not math.isfinite(grad_norm):
            stability_errors.append(
                f"Run {run['label']} (seed={run['seed']}): non-finite max_grad_norm={grad_norm!r}"
            )
        else:
            global_max_grad_norm = max(global_max_grad_norm, grad_norm)
            if grad_norm > MAX_ALLOWED_GRAD_NORM:
                stability_errors.append(
                    f"Run {run['label']} (seed={run['seed']}): "
                    f"max_grad_norm={grad_norm:.3g} > {MAX_ALLOWED_GRAD_NORM:.3g}"
                )
        if int(run["nan_count"]) > 0:
            stability_errors.append(
                f"Run {run['label']} (seed={run['seed']}): nan_count={run['nan_count']} > 0"
            )
        for field in ("final_loss", "train_ll", "test_ll"):
            if not math.isfinite(float(run[field])):
                stability_errors.append(
                    f"Run {run['label']} (seed={run['seed']}): non-finite {field}={run[field]!r}"
                )

    if not sparse_check["passed"]:
        stability_errors.append(
            "Sparse memory bound check failed on k_ring=19: "
            f"num_nodes={sparse_check['num_nodes']}, "
            f"is_sparse_mode={sparse_check['is_sparse_mode']}, "
            f"forward_finite={sparse_check['forward_finite']}, "
            f"sparse_memory_bytes={sparse_check['sparse_memory_bytes']}, "
            f"dense_n2_equiv_bytes={sparse_check['dense_n2_equiv_bytes']}"
        )

    elapsed_seconds = time.perf_counter() - start_time
    payload: dict[str, Any] = {
        "metadata": {
            "seeds": seeds,
            "k_ring": int(k_ring),
            "num_nodes": int(theater_num_nodes),
            "epochs": int(epochs),
            "workers": int(workers),
            "time_horizon_hours": DEFAULT_TIME_HORIZON_HOURS,
            "train_fraction": DEFAULT_TRAIN_FRACTION,
            "disinformation_rate_default": DEFAULT_DISINFO_RATE,
            "target_true_events": DEFAULT_TARGET_TRUE_EVENTS,
            "budget": DEFAULT_BUDGET,
            "horizon_delta_t": DEFAULT_HORIZON_DELTA_T,
            "l1_lambda": DEFAULT_L1_LAMBDA,
            "lookback_days": list(lookback_days),
            "horizons_hours": [float(h) for h in horizons_hours],
            "rolling_origins": int(rolling_origins),
            "regime_prior_finetune": bool(regime_prior_finetune),
            "roi_noise_threshold_ll": ROI_NOISE_THRESHOLD_LL,
            "shift_keep_threshold": SHIFT_KEEP_THRESHOLD,
            "rel_utility_loss_keep_threshold": REL_UTILITY_LOSS_KEEP_THRESHOLD,
            "elapsed_seconds": float(elapsed_seconds),
        },
        "stability": {
            "passed": len(stability_errors) == 0,
            "total_runs": len(all_runs),
            "total_nan_count": total_nan_count,
            "global_max_grad_norm": global_max_grad_norm,
            "max_allowed_grad_norm": MAX_ALLOWED_GRAD_NORM,
            "errors": stability_errors,
            "runs": all_runs,
        },
        "q1_architecture_lift": q1_summary,
        "sparse_memory_check": sparse_check,
        "q2_disinformation_gating": q2_summary,
        "q3_feature_roi": q3_summary,
        "q3_l1_shrinkage": q3_l1_summary,
        "q4_class_conditioning": q4_summary,
        "q5_prescription_sensitivity": q5_summary,
        "rolling_origin_horizons": rolling_summary,
    }

    csv_stats = _write_artifacts(output_dir, payload)
    print(
        f"Wrote benchmark artifacts to {output_dir.resolve()} "
        f"(csv_rows={csv_stats['csv_rows']}, csv_bytes={csv_stats['csv_bytes']}, "
        f"elapsed={elapsed_seconds:.1f}s).",
        flush=True,
    )

    if stability_errors:
        raise RuntimeError(
            "Benchmark stability/scaling assertions failed:\n- "
            + "\n- ".join(stability_errors)
        )
    return payload


def _parse_int_list(raw: str) -> tuple[int, ...]:
    vals = [int(tok.strip()) for tok in raw.split(",") if tok.strip()]
    if not vals or any(v < 1 for v in vals):
        raise ValueError(f"Expected comma-separated positive integers, got {raw!r}")
    return tuple(vals)


def _parse_float_list(raw: str) -> tuple[float, ...]:
    vals = [float(tok.strip()) for tok in raw.split(",") if tok.strip()]
    if not vals or any(not math.isfinite(v) or v <= 0.0 for v in vals):
        raise ValueError(f"Expected comma-separated positive floats, got {raw!r}")
    return tuple(vals)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the PhanGrav - PG Q1–Q5 and rolling-origin benchmark suite.",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        default=2,
        help="Number of deterministic seeds starting at 42 (default: 2).",
    )
    parser.add_argument(
        "--k-ring",
        type=int,
        default=3,
        help="H3 Resolution 8 k-ring radius for Q1–Q5 runs (default: 3).",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=45,
        help="Training epochs per model run (default: 45).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Number of spawned worker processes for parallel task execution (default: 1).",
    )
    parser.add_argument(
        "--lookback-days",
        type=str,
        default=",".join(str(d) for d in DEFAULT_LOOKBACK_DAYS),
        help="Comma-separated rolling-origin lookback windows in days (default: 30,90,180,365).",
    )
    parser.add_argument(
        "--horizons",
        type=str,
        default=",".join(str(int(h)) for h in DEFAULT_HORIZONS_HOURS),
        help="Comma-separated forecast horizons in hours (default: 24,72,168).",
    )
    parser.add_argument(
        "--rolling-origins",
        type=int,
        default=1,
        help="Number of rolling origins spaced 7 days apart (default: 1).",
    )
    parser.add_argument(
        "--regime-prior-finetune",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable regime-tagged prior pretraining + recent-regime fine-tuning (default: True).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("benchmark_results"),
        help="Directory for Markdown, CSV, and JSON artifacts (default: benchmark_results).",
    )
    args = parser.parse_args(argv)
    if args.seeds < 1:
        parser.error("--seeds must be >= 1")
    if args.k_ring < 1:
        parser.error("--k-ring must be >= 1")
    if args.epochs < 1:
        parser.error("--epochs must be >= 1")
    if args.workers < 1:
        parser.error("--workers must be >= 1")
    if args.rolling_origins < 1:
        parser.error("--rolling-origins must be >= 1")
    try:
        args.lookback_days_tuple = _parse_int_list(args.lookback_days)
    except ValueError as exc:
        parser.error(str(exc))
    try:
        args.horizons_tuple = _parse_float_list(args.horizons)
    except ValueError as exc:
        parser.error(str(exc))
    return args


def main() -> None:
    args = parse_args()
    run_benchmark(
        num_seeds=args.seeds,
        k_ring=args.k_ring,
        epochs=args.epochs,
        output_dir=args.output_dir,
        lookback_days=args.lookback_days_tuple,
        horizons_hours=args.horizons_tuple,
        rolling_origins=args.rolling_origins,
        regime_prior_finetune=args.regime_prior_finetune,
        workers=args.workers,
    )


if __name__ == "__main__":
    main()
