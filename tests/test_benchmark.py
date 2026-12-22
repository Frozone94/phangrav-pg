"""Unit tests for scripts/benchmark.py CSV serialization, Top-k overlap, Q5 classification, and rolling-origin."""

from __future__ import annotations

import csv
import importlib.util
from pathlib import Path
from typing import Any

import numpy as np
import pytest

_BENCH_PATH = Path(__file__).resolve().parent.parent / "scripts" / "benchmark.py"


def _load_benchmark_module() -> Any:
    spec = importlib.util.spec_from_file_location("phangrav_benchmark_script", _BENCH_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_csv_serialization_non_empty_sanitized_and_atomic(tmp_path: Path) -> None:
    bm = _load_benchmark_module()
    payload: dict[str, Any] = {
        "metadata": {
            "seeds": [42],
            "k_ring": 2,
            "num_nodes": 19,
            "epochs": 5,
            "time_horizon_hours": 72.0,
            "train_fraction": 0.7,
            "budget": 20.0,
            "horizon_delta_t": 2.0,
            "lookback_days": [30, 90],
            "horizons_hours": [24.0, 72.0, 168.0],
            "rolling_origins": 1,
            "regime_prior_finetune": True,
            "elapsed_seconds": 1.23,
        },
        "stability": {
            "passed": True,
            "total_runs": 1,
            "total_nan_count": 0,
            "global_max_grad_norm": float("nan"),
            "errors": [],
        },
        "q1_architecture_lift": [
            {
                "variant": "full_phangrav",
                "train_ll": -10.5,
                "test_ll": -5.2,
                "std_test_ll": 0.1,
                "delta_vs_symmetric_test_ll": 1.3,
                "nan_count": 0,
                "max_grad_norm": 1.2,
                "sparse_memory_bytes": 1024,
                "top10_h3_rank_overlap_by_horizon": {"24h": 0.8, "72h": 0.7, "168h": 0.6},
            }
        ],
        "sparse_memory_check": {
            "k_ring": 19,
            "num_nodes": 1141,
            "num_edges": 6618,
            "adaptive_num_edges": 18256,
            "sparse_topk": 16,
            "is_sparse_mode": True,
            "forward_finite": True,
            "imp_sparse_memory_bytes": 100,
            "enc_sparse_memory_bytes": 200,
            "sparse_memory_bytes": 300,
            "single_dense_n2_bytes": 10000,
            "dense_n2_equiv_bytes": 20000,
            "imp_compression_ratio": 100.0,
            "enc_compression_ratio": 50.0,
            "compression_ratio": 66.7,
            "passed": True,
        },
        "q2_disinformation_gating": [],
        "q3_feature_roi": [],
        "q3_l1_shrinkage": {"l1_lambda": 0.05, "unreg_test_ll": -5.2, "l1_test_ll": -5.1, "parameters": []},
        "q4_class_conditioning": [],
        "q5_prescription_sensitivity": [
            {
                "feature_group": "humidity",
                "l1_distance": 1.0,
                "normalized_l1_shift": 0.025,
                "std_normalized_l1_shift": 0.005,
                "cosine_distance": 0.01,
                "true_utility_delta": 0.08,
                "std_true_utility_delta": 0.01,
                "rel_utility_delta": 0.01,
                "allocation_shift_flag": "HIGH_SHIFT",
                "utility_impact": "HARMFUL_IMPROVES_IF_DROPPED",
                "recommendation": "DROP_HARMFUL",
            }
        ],
        "rolling_origin_horizons": {
            "lookback_days": [30, 90],
            "horizons_hours": [24.0, 72.0, 168.0],
            "rolling_origins": 1,
            "origin_days": [90.0],
            "total_timeline_days": 104,
            "regime_prior_finetune_enabled": True,
            "rolling_epochs": 5,
            "finetune_epochs": 3,
            "rows": [
                {
                    "mode": "lookback_30d",
                    "horizon_hours": 24.0,
                    "mean_train_events": 12.0,
                    "mean_future_events": 2.0,
                    "horizon_test_ll": -3.1,
                    "std_horizon_test_ll": 0.0,
                    "top10_h3_rank_overlap": 0.7,
                    "std_top10_h3_rank_overlap": 0.0,
                    "top10_h3_jaccard": 0.538,
                    "top10_observed_event_hit_rate": None,
                }
            ],
        },
    }

    stats = bm._write_artifacts(tmp_path, payload)
    csv_path = tmp_path / "benchmark_results.csv"
    assert csv_path.is_file()
    assert stats["csv_rows"] > 20
    assert stats["csv_bytes"] > 100
    assert not list(tmp_path.glob("*.tmp"))

    with csv_path.open("r", newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        rows = list(reader)
    assert reader.fieldnames == list(bm.CSV_FIELDNAMES)
    assert len(rows) == stats["csv_rows"]
    # NaN global_max_grad_norm should sanitize cleanly to "".
    grad_row = next(r for r in rows if r["metric"] == "global_max_grad_norm")
    assert grad_row["value"] == ""
    q5_row = next(r for r in rows if r["question"] == "Q5" and r["metric"] == "true_utility_delta")
    assert "HARMFUL_IMPROVES_IF_DROPPED" in q5_row["notes"]
    assert "HIGH_SHIFT" in q5_row["notes"]


def test_compute_top_k_h3_overlap_cases() -> None:
    bm = _load_benchmark_module()
    cells = [f"c{i}" for i in range(12)]
    truth = np.arange(12, dtype=np.float64)

    exact = bm.compute_top_k_h3_overlap(truth, truth, cells, k=10)
    assert exact["rank_overlap"] == pytest.approx(1.0)
    assert exact["jaccard"] == pytest.approx(1.0)

    # Disjoint top-5 when k=5.
    rev = truth[::-1].copy()
    disjoint = bm.compute_top_k_h3_overlap(rev, truth, cells, k=5)
    assert disjoint["rank_overlap"] == pytest.approx(0.0)
    assert disjoint["jaccard"] == pytest.approx(0.0)

    # Half overlap when k=4.
    pred_half = np.array([0, 0, 0, 0, 0, 0, 1, 1, 10, 10, 0, 0], dtype=np.float64)
    # pred top-4 indices: 8, 9, 6, 7 ; truth top-4 indices: 11, 10, 9, 8 -> overlap=2
    half = bm.compute_top_k_h3_overlap(pred_half, truth, cells, k=4)
    assert half["overlap_count"] == 2
    assert half["rank_overlap"] == pytest.approx(0.5)

    # N < k clips k_eff cleanly.
    small_ov = bm.compute_top_k_h3_overlap(np.array([1.0, 2.0, 3.0]), np.array([3.0, 2.0, 1.0]), ["a", "b", "c"], k=10)
    assert small_ov["k_eff"] == 3
    assert small_ov["rank_overlap"] == pytest.approx(1.0)


def test_classify_q5_sensitivity_all_four_quadrants() -> None:
    bm = _load_benchmark_module()
    oracle = 10.0

    # Hurts utility when dropped -> KEEP (regardless of shift).
    keep = bm.classify_q5_sensitivity(0.03, -0.20, oracle)
    assert keep["allocation_shift_flag"] == "HIGH_SHIFT"
    assert keep["utility_impact"] == "BENEFICIAL_HURTS_IF_DROPPED"
    assert keep["recommendation"] == "KEEP"

    # Improves utility when dropped even with HIGH_SHIFT -> DROP_HARMFUL.
    harmful = bm.classify_q5_sensitivity(0.08, 0.25, oracle)
    assert harmful["allocation_shift_flag"] == "HIGH_SHIFT"
    assert harmful["utility_impact"] == "HARMFUL_IMPROVES_IF_DROPPED"
    assert harmful["recommendation"] == "DROP_HARMFUL"

    # High shift with neutral utility -> REVIEW_SHIFT_NEUTRAL.
    review = bm.classify_q5_sensitivity(0.05, 0.01, oracle)
    assert review["allocation_shift_flag"] == "HIGH_SHIFT"
    assert review["utility_impact"] == "NEUTRAL"
    assert review["recommendation"] == "REVIEW_SHIFT_NEUTRAL"

    # Low shift with neutral utility -> CANDIDATE_DROP.
    drop = bm.classify_q5_sensitivity(0.005, -0.01, oracle)
    assert drop["allocation_shift_flag"] == "LOW_SHIFT"
    assert drop["utility_impact"] == "NEUTRAL"
    assert drop["recommendation"] == "CANDIDATE_DROP"


def test_rolling_origin_regime_prior_finetune_smoke() -> None:
    bm = _load_benchmark_module()
    timeline = bm._build_multi_regime_timeline(seed=42, k_ring=2, total_days=105)
    reg_names = {tag for _ev, tag in timeline["tagged_events"]}
    assert len(reg_names) >= 2
    gt_24 = timeline["ground_truth_cumulative"](90.0 * 24.0, 24.0)
    gt_168 = timeline["ground_truth_cumulative"](90.0 * 24.0, 168.0)
    assert gt_24.shape == (timeline["grid"].num_nodes,)
    assert np.all(gt_24 > 0.0)
    assert np.all(gt_168 > gt_24)

    all_runs: list[dict[str, Any]] = []
    ro = bm._run_rolling_origin_benchmark(
        seeds=[42],
        k_ring=2,
        epochs=4,
        lookback_days=(30, 90),
        horizons_hours=(24.0, 72.0, 168.0),
        rolling_origins=1,
        regime_prior_finetune=True,
        all_runs=all_runs,
    )
    assert ro["regime_prior_finetune_enabled"] is True
    assert len(ro["rows"]) == 3 * 3  # (lookback_30d, lookback_90d, regime_prior_finetune) x (24,72,168)
    for row in ro["rows"]:
        assert 0.0 <= row["top10_h3_rank_overlap"] <= 1.0
        assert 0.0 <= row["top10_h3_jaccard"] <= 1.0
        assert np.isfinite(row["horizon_test_ll"])
    assert all(r["nan_count"] == 0 for r in all_runs)
    assert all(r["max_grad_norm"] < bm.MAX_ALLOWED_GRAD_NORM for r in all_runs)


def test_cli_workers_spawn_and_csv_end_to_end(tmp_path: Path) -> None:
    import subprocess
    import sys

    bm = _load_benchmark_module()
    args = bm.parse_args(["--workers", "4", "--seeds", "5"])
    assert args.workers == 4
    assert args.seeds == 5

    proc = subprocess.run(
        [
            sys.executable,
            str(_BENCH_PATH),
            "--seeds",
            "1",
            "--k-ring",
            "1",
            "--epochs",
            "2",
            "--lookback-days",
            "30",
            "--horizons",
            "24,72,168",
            "--rolling-origins",
            "1",
            "--workers",
            "2",
            "--output-dir",
            str(tmp_path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"

    csv_path = tmp_path / "benchmark_results.csv"
    json_path = tmp_path / "benchmark_results.json"
    md_path = tmp_path / "benchmark_report.md"
    assert csv_path.is_file() and csv_path.stat().st_size > 0
    assert json_path.is_file() and json_path.stat().st_size > 0
    assert md_path.is_file() and md_path.stat().st_size > 0

    lines = csv_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) > 1
    with csv_path.open("r", newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        assert reader.fieldnames == list(bm.CSV_FIELDNAMES)
        rows = list(reader)
    assert len(rows) == len(lines) - 1

