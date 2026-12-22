#!/usr/bin/env python3
"""Comprehensive out-of-sample benchmark suite (Q1–Q5) for PhanGrav - PG.

Evaluates all five architectural and operational questions on a strict chronological
70/30 split using :class:`SyntheticAdapter`, writes Markdown/CSV/JSON artifacts,
and enforces hard numerical stability and sparse-memory assertions.

Notation convention: ``psi`` denotes wind-to-heading angle and ``theta`` is
reserved strictly for hour-of-day (0..24).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from phangrav.adapters.schemas import DroneClass, DroneProfile, ScenarioBundle
from phangrav.adapters.synthetic import SyntheticAdapter
from phangrav.config import AllocationConfig, FeatureFlags, ModelConfig, PipelineConfig
from phangrav.geo.features import FeatureEncoder
from phangrav.geo.h3_grid import HexGrid
from phangrav.geo.impedance import PARAM_NAMES, TacticalImpedanceBuilder
from phangrav.models.hawkes import TrainingDiagnostics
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
    return PhanGravPipeline(adapter=adapter, config=cfg).run(
        use_oracle_events=use_oracle_events
    )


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

    # Single float32 (N, N) dense matrix vs combined (A_tilde + A_apt) dense pair.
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
            res_ungated = _ungated_metrics(
                res_full["total_true"],
                res_full["total_fake"],
            )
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
            rows.append(entry)
    return rows


def _format_float(value: float | None, digits: int = 4) -> str:
    if value is None or not math.isfinite(float(value)):
        return "NaN"
    return f"{float(value):.{digits}f}"


def _build_csv_rows(payload: dict[str, Any]) -> list[dict[str, Any]]:
    csv_rows: list[dict[str, Any]] = []

    def add(question: str, variant: str, metric: str, value: Any, seed_scope: str, notes: str = "") -> None:
        csv_rows.append(
            {
                "question": question,
                "variant": variant,
                "metric": metric,
                "value": value,
                "seed_scope": seed_scope,
                "notes": notes,
            }
        )

    n_seeds = len(payload["metadata"]["seeds"])
    scope = f"mean_{n_seeds}_seeds"

    for row in payload["q1_architecture_lift"]:
        v = row["variant"]
        for metric in (
            "train_ll",
            "test_ll",
            "delta_vs_symmetric_test_ll",
            "nan_count",
            "max_grad_norm",
            "sparse_memory_bytes",
        ):
            add("Q1", v, metric, row[metric], scope)

    sc = payload["sparse_memory_check"]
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
        add("Q1_sparse_check", f"k_ring={sc['k_ring']}", metric, sc[metric], "seed_42")

    for row in payload["q2_disinformation_gating"]:
        v = f"rate={row['disinformation_rate']:.1f}:{row['variant']}"
        for metric in ("fpr", "fp_reduction_pct", "precision", "recall", "f1", "fp", "tp", "fn", "tn"):
            add("Q2", v, metric, row[metric], scope)

    for row in payload["q3_feature_roi"]:
        v = row["feature_group"]
        for metric in ("full_test_ll", "ablated_test_ll", "delta_test_ll", "std_delta_test_ll"):
            add("Q3", v, metric, row[metric], scope, notes=row["verdict"])

    for row in payload["q3_l1_shrinkage"]["parameters"]:
        v = row["param_name"]
        for metric in ("mean_abs_unreg", "mean_abs_l1", "delta_abs"):
            add("Q3_L1", v, metric, row[metric], scope, notes=f"l1_lambda={DEFAULT_L1_LAMBDA}")

    for row in payload["q4_class_conditioning"]:
        v = row["variant"]
        for metric in (
            "train_ll",
            "test_ll",
            "realized_utility",
            "oracle_utility",
            "utility_capture_pct",
            "kkt_residual",
        ):
            add("Q4", v, metric, row[metric], scope)

    for row in payload["q5_prescription_sensitivity"]:
        v = row["feature_group"]
        for metric in (
            "l1_distance",
            "normalized_l1_shift",
            "cosine_distance",
            "true_utility_delta",
        ):
            add("Q5", v, metric, row[metric], scope, notes=row["recommendation"])

    return csv_rows


def _build_markdown_report(payload: dict[str, Any]) -> str:
    meta = payload["metadata"]
    stab = payload["stability"]
    sc = payload["sparse_memory_check"]

    lines: list[str] = [
        "# PhanGrav - PG Benchmark Report (Q1–Q5)",
        "",
        "## Setup & Methodology",
        "",
        f"- **Seeds:** `{meta['seeds']}` (averaged across {len(meta['seeds'])} seeds)",
        f"- **Theater grid:** H3 Resolution 8, `k_ring={meta['k_ring']}` ({meta['num_nodes']} cells), time horizon `T={meta['time_horizon_hours']}h`, chronological split `{meta['train_fraction']:.0%}/{1.0 - meta['train_fraction']:.0%}`",
        f"- **Optimization:** `epochs={meta['epochs']}`, `budget={meta['budget']}`, `horizon_delta_t={meta['horizon_delta_t']}h`, `solver_backend=scipy`",
        f"- **Evaluation isolation:** Q1, Q3, Q4, and Q5 use `use_oracle_events=True` (eval-only) to isolate Phase 2–5 effects from Phase 1 gating variance; Q2 benchmarks Phase 1 gating directly.",
        f"- **Stability status:** `{'PASS' if stab['passed'] else 'FAIL'}` (`total_runs={stab['total_runs']}`, `total_nan_count={stab['total_nan_count']}`, `max_grad_norm={_format_float(stab['global_max_grad_norm'])}`, runtime `{meta['elapsed_seconds']:.1f}s`)",
        "",
        "---",
        "",
        "## Q1 — Architecture Lift",
        "",
        "| Variant | Train LL | Held-Out Test LL | Δ vs. Symmetric Test LL | NaN Count (sum) | Max Grad Norm | Sparse Memory (bytes) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in payload["q1_architecture_lift"]:
        lines.append(
            f"| `{row['variant']}` | {_format_float(row['train_ll'], 2)} "
            f"| {_format_float(row['test_ll'], 2)} "
            f"| {_format_float(row['delta_vs_symmetric_test_ll'], 2)} "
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
            "| Disinfo Rate | Variant | FPR | FP Reduction (%) | Precision | Recall | F1 |",
            "| ---: | --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in payload["q2_disinformation_gating"]:
        lines.append(
            f"| {row['disinformation_rate']:.1f} | `{row['variant']}` "
            f"| {_format_float(row['fpr'], 4)} "
            f"| {_format_float(row['fp_reduction_pct'], 1)}% "
            f"| {_format_float(row['precision'], 4)} "
            f"| {_format_float(row['recall'], 4)} "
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
            "| Variant | Train LL | Held-Out Test LL | Realized Utility | Oracle Ceiling | Utility Capture (%) | KKT Residual |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in payload["q4_class_conditioning"]:
        lines.append(
            f"| `{row['variant']}` | {_format_float(row['train_ll'], 2)} "
            f"| {_format_float(row['test_ll'], 2)} "
            f"| {_format_float(row['realized_utility'], 4)} "
            f"| {_format_float(row['oracle_utility'], 4)} "
            f"| {_format_float(row['utility_capture_pct'], 1)}% "
            f"| {row['kkt_residual']:.2e} |"
        )

    lines.extend(
        [
            "",
            "---",
            "",
            "## Q5 — Prescription Sensitivity",
            "",
            f"`True Utility Δ = utility(a_alt) - utility(a_ref)` (negative means dropping the feature reduced realized utility). Recommendation is `KEEP` if `normalized_l1_shift >= {SHIFT_KEEP_THRESHOLD}` or relative utility loss `>= {REL_UTILITY_LOSS_KEEP_THRESHOLD:.1%}` of oracle ceiling, else `CANDIDATE_DROP`.",
            "",
            "| Feature Group | L1 Distance | Normalized L1 Shift | Cosine Distance | True Utility Δ | Recommendation |",
            "| --- | ---: | ---: | ---: | ---: | --- |",
        ]
    )
    for row in payload["q5_prescription_sensitivity"]:
        lines.append(
            f"| `{row['feature_group']}` | {_format_float(row['l1_distance'], 3)} "
            f"| {_format_float(row['normalized_l1_shift'], 4)} "
            f"| {_format_float(row['cosine_distance'], 4)} "
            f"| {_format_float(row['true_utility_delta'], 5)} "
            f"| `{row['recommendation']}` |"
        )

    if stab["errors"]:
        lines.extend(["", "---", "", "## Stability Failures", ""])
        for err in stab["errors"]:
            lines.append(f"- {err}")

    lines.append("")
    return "\n".join(lines)


def _write_artifacts(output_dir: Path, payload: dict[str, Any]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "benchmark_results.json"
    csv_path = output_dir / "benchmark_results.csv"
    md_path = output_dir / "benchmark_report.md"

    json_path.write_text(
        json.dumps(_json_sanitize(payload), indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    csv_rows = _build_csv_rows(payload)
    fieldnames = ["question", "variant", "metric", "value", "seed_scope", "notes"]
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(csv_rows)

    md_path.write_text(_build_markdown_report(payload), encoding="utf-8")


def run_benchmark(
    *,
    num_seeds: int,
    k_ring: int,
    epochs: int,
    output_dir: Path,
) -> dict[str, Any]:
    start_time = time.perf_counter()
    # Small CPU tensors train faster without OpenMP multi-thread spinning.
    torch.set_num_threads(1)

    seeds = [42 + idx for idx in range(num_seeds)]
    all_runs: list[dict[str, Any]] = []

    q1_records: dict[str, list[dict[str, float]]] = {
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

    for seed in seeds:
        print(f"[seed {seed}] Building synthetic theater (k_ring={k_ring})...")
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
        print(f"[seed {seed}] Running full_phangrav reference...")
        full_ref = _run_pipeline(
            adapter,
            seed=seed,
            epochs=epochs,
            features=FeatureFlags(),
            symmetric_baseline=False,
            physics_only=False,
            class_conditioned=True,
            l1_lambda=0.0,
            use_oracle_events=True,
        )
        _record_run(all_runs, "full_phangrav", seed, full_ref)
        q1_records["full_phangrav"].append(
            {
                "train_ll": full_ref.train_ll,
                "test_ll": full_ref.test_ll,
                "nan_count": float(full_ref.diagnostics.nan_count),
                "max_grad_norm": full_ref.diagnostics.max_grad_norm,
                "sparse_memory_bytes": float(full_ref.diagnostics.sparse_memory_bytes),
            }
        )
        l1_unreg_scales.append(full_ref.learned_physical_scales)
        l1_unreg_test_lls.append(full_ref.test_ll)

        criticality, true_intensities, true_kappas = _aligned_scenario_arrays(
            scenario, full_ref.h3_cells
        )
        oracle_alloc = CounterUASAllocator(
            h3_cells=full_ref.h3_cells,
            criticality=criticality,
            class_intensities=true_intensities,
            class_kappas=true_kappas,
            budget=DEFAULT_BUDGET,
        ).solve(backend="scipy")
        oracle_utility = float(oracle_alloc.expected_utility)
        oracle_utilities.append(oracle_utility)

        full_true_utility = CounterUASAllocator.evaluate_utility(
            full_ref.allocation.allocation_vector,
            criticality,
            true_intensities,
            true_kappas,
        )
        q4_records["class_conditioned_true"].append(
            {
                "train_ll": full_ref.train_ll,
                "test_ll": full_ref.test_ll,
                "realized_utility": full_true_utility,
                "oracle_utility": oracle_utility,
                "utility_capture_pct": (
                    (100.0 * full_true_utility / oracle_utility)
                    if oracle_utility > 0.0
                    else 0.0
                ),
                "kkt_residual": full_ref.allocation.kkt_residual,
            }
        )

        # Q1 remaining baselines.
        for label, sym_flag, phys_flag in (
            ("physics_only_asymmetric", False, True),
            ("symmetric_graph_baseline", True, True),
        ):
            print(f"[seed {seed}] Running Q1 baseline: {label}...")
            out = _run_pipeline(
                adapter,
                seed=seed,
                epochs=epochs,
                features=FeatureFlags(),
                symmetric_baseline=sym_flag,
                physics_only=phys_flag,
                class_conditioned=True,
                l1_lambda=0.0,
                use_oracle_events=True,
            )
            _record_run(all_runs, label, seed, out)
            q1_records[label].append(
                {
                    "train_ll": out.train_ll,
                    "test_ll": out.test_ll,
                    "nan_count": float(out.diagnostics.nan_count),
                    "max_grad_norm": out.diagnostics.max_grad_norm,
                    "sparse_memory_bytes": float(out.diagnostics.sparse_memory_bytes),
                }
            )

        # Q4 pooled global baseline.
        print(f"[seed {seed}] Running Q4 pooled global baseline...")
        pooled_out = _run_pipeline(
            adapter,
            seed=seed,
            epochs=epochs,
            features=FeatureFlags(),
            symmetric_baseline=False,
            physics_only=False,
            class_conditioned=False,
            l1_lambda=0.0,
            use_oracle_events=True,
        )
        _record_run(all_runs, "class_conditioned_false_pooled", seed, pooled_out)
        pooled_true_utility = CounterUASAllocator.evaluate_utility(
            pooled_out.allocation.allocation_vector,
            criticality,
            true_intensities,
            true_kappas,
        )
        q4_records["class_conditioned_false_pooled"].append(
            {
                "train_ll": pooled_out.train_ll,
                "test_ll": pooled_out.test_ll,
                "realized_utility": pooled_true_utility,
                "oracle_utility": oracle_utility,
                "utility_capture_pct": (
                    (100.0 * pooled_true_utility / oracle_utility)
                    if oracle_utility > 0.0
                    else 0.0
                ),
                "kkt_residual": pooled_out.allocation.kkt_residual,
            }
        )

        # Q3 L1-regularized fit on full feature set.
        print(f"[seed {seed}] Running Q3 L1-regularized fit (l1_lambda={DEFAULT_L1_LAMBDA})...")
        l1_out = _run_pipeline(
            adapter,
            seed=seed,
            epochs=epochs,
            features=FeatureFlags(),
            symmetric_baseline=False,
            physics_only=False,
            class_conditioned=True,
            l1_lambda=DEFAULT_L1_LAMBDA,
            use_oracle_events=True,
        )
        _record_run(all_runs, "full_l1_regularized", seed, l1_out)
        l1_reg_scales.append(l1_out.learned_physical_scales)
        l1_reg_test_lls.append(l1_out.test_ll)

        # Q3 & Q5 shared single-toggle leave-one-out feature ablations.
        a_ref = full_ref.allocation.allocation_vector
        for group_name, disabled_flags in FEATURE_ABLATIONS:
            print(f"[seed {seed}] Running Q3/Q5 ablation: {group_name}...")
            abl_flags = FeatureFlags().with_disabled(*disabled_flags)
            abl_out = _run_pipeline(
                adapter,
                seed=seed,
                epochs=epochs,
                features=abl_flags,
                symmetric_baseline=False,
                physics_only=False,
                class_conditioned=True,
                l1_lambda=0.0,
                use_oracle_events=True,
            )
            _record_run(all_runs, f"ablation_{group_name}", seed, abl_out)
            q3_records[group_name].append(
                {
                    "full_test_ll": full_ref.test_ll,
                    "ablated_test_ll": abl_out.test_ll,
                    "delta_test_ll": full_ref.test_ll - abl_out.test_ll,
                }
            )
            shift = allocation_shift_metrics(
                a_ref,
                abl_out.allocation.allocation_vector,
                DEFAULT_BUDGET,
            )
            abl_true_utility = CounterUASAllocator.evaluate_utility(
                abl_out.allocation.allocation_vector,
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
        mean_test_ll = _mean([r["test_ll"] for r in recs])
        q1_summary.append(
            {
                "variant": variant,
                "train_ll": _mean([r["train_ll"] for r in recs]),
                "test_ll": mean_test_ll,
                "delta_vs_symmetric_test_ll": mean_test_ll - sym_mean_test_ll,
                "nan_count": int(sum(r["nan_count"] for r in recs)),
                "max_grad_norm": float(max(r["max_grad_norm"] for r in recs)),
                "sparse_memory_bytes": int(round(_mean([r["sparse_memory_bytes"] for r in recs]))),
            }
        )

    # Dedicated >1,000-cell sparse memory bound check.
    print("[sparse check] Validating k_ring=19 (1,141 H3 Res-8 cells)...")
    sparse_check = _run_sparse_memory_check(k_ring_large=19)

    # Q2 disinformation gating sweep.
    print("[Q2] Sweeping disinformation rates (0.0, 0.3, 0.5, 0.7)...")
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
    class_keys = sorted(
        {ck for scale_map in l1_reg_scales for ck in scale_map.keys()}
    )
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
        q4_summary.append(
            {
                "variant": variant,
                "train_ll": _mean([r["train_ll"] for r in recs]),
                "test_ll": _mean([r["test_ll"] for r in recs]),
                "realized_utility": _mean([r["realized_utility"] for r in recs]),
                "oracle_utility": _mean([r["oracle_utility"] for r in recs]),
                "utility_capture_pct": _mean([r["utility_capture_pct"] for r in recs]),
                "kkt_residual": float(max(r["kkt_residual"] for r in recs)),
            }
        )

    # Q5 prescription sensitivity summary.
    mean_oracle_utility = _mean(oracle_utilities)
    q5_summary: list[dict[str, Any]] = []
    for group_name, _disabled_flags in FEATURE_ABLATIONS:
        recs = q5_records[group_name]
        mean_norm_l1 = _mean([r["normalized_l1_shift"] for r in recs])
        mean_util_delta = _mean([r["true_utility_delta"] for r in recs])
        rel_loss = (
            (-mean_util_delta / mean_oracle_utility)
            if mean_oracle_utility > 0.0
            else 0.0
        )
        recommendation = (
            "KEEP"
            if (
                mean_norm_l1 >= SHIFT_KEEP_THRESHOLD
                or rel_loss >= REL_UTILITY_LOSS_KEEP_THRESHOLD
            )
            else "CANDIDATE_DROP"
        )
        q5_summary.append(
            {
                "feature_group": group_name,
                "l1_distance": _mean([r["l1_distance"] for r in recs]),
                "normalized_l1_shift": mean_norm_l1,
                "cosine_distance": _mean([r["cosine_distance"] for r in recs]),
                "true_utility_delta": mean_util_delta,
                "recommendation": recommendation,
            }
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
            "time_horizon_hours": DEFAULT_TIME_HORIZON_HOURS,
            "train_fraction": DEFAULT_TRAIN_FRACTION,
            "disinformation_rate_default": DEFAULT_DISINFO_RATE,
            "target_true_events": DEFAULT_TARGET_TRUE_EVENTS,
            "budget": DEFAULT_BUDGET,
            "horizon_delta_t": DEFAULT_HORIZON_DELTA_T,
            "l1_lambda": DEFAULT_L1_LAMBDA,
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
    }

    # Always persist artifacts before raising so CI logs retain diagnostic details.
    _write_artifacts(output_dir, payload)
    print(f"Wrote benchmark artifacts to {output_dir.resolve()} ({elapsed_seconds:.1f}s).")

    if stability_errors:
        raise RuntimeError(
            "Benchmark stability/scaling assertions failed:\n- "
            + "\n- ".join(stability_errors)
        )
    return payload


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the PhanGrav - PG Q1–Q5 benchmark suite on synthetic theaters.",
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
        "--output-dir",
        type=Path,
        default=Path("benchmark_results"),
        help="Directory for Markdown, CSV, and JSON artifacts (default: benchmark_results).",
    )
    args = parser.parse_args()
    if args.seeds < 1:
        parser.error("--seeds must be >= 1")
    if args.k_ring < 1:
        parser.error("--k-ring must be >= 1")
    if args.epochs < 1:
        parser.error("--epochs must be >= 1")
    return args


def main() -> None:
    args = parse_args()
    run_benchmark(
        num_seeds=args.seeds,
        k_ring=args.k_ring,
        epochs=args.epochs,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()
