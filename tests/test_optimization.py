"""Tests for Phase 5 convex Counter-UAS allocation and shift metrics."""

from __future__ import annotations

import math

import numpy as np
import pytest

from phangrav.adapters.schemas import DroneClass
from phangrav.optimization.allocator import (
    CounterUASAllocator,
    allocation_shift_metrics,
)


def test_single_class_and_multiclass_scipy_kkt_and_feasibility() -> None:
    cells = [f"cell_{i}" for i in range(6)]
    crit = np.array([1.0, 4.0, 8.0, 2.5, 10.0, 0.5])
    budget = 15.0

    # Single-class array/scalar interface.
    lam_single = np.array([0.5, 1.2, 2.0, 0.1, 1.5, 0.3])
    alloc_single = CounterUASAllocator(cells, crit, lam_single, class_kappas=0.65, budget=budget)
    res_single = alloc_single.solve(backend="scipy")
    assert res_single.converged is True
    assert res_single.solver_backend == "scipy"
    assert res_single.kkt_residual < 1e-5
    assert res_single.budget_used <= budget + 1e-6
    assert np.all(res_single.allocation_vector >= 0.0)
    assert set(res_single.allocations.keys()) == set(cells)
    assert res_single.expected_utility == pytest.approx(
        CounterUASAllocator.evaluate_utility(
            res_single.allocation_vector, crit, lam_single, 0.65
        ),
        abs=1e-9,
    )

    # Multi-class dict interface.
    lam_multi = {
        DroneClass.FPV_QUADCOPTER: np.array([0.4, 0.8, 1.5, 0.2, 1.0, 0.1]),
        DroneClass.LONG_RANGE_OWA_FIXED_WING: np.array([0.2, 0.5, 0.9, 0.6, 1.4, 0.2]),
    }
    kappas = {
        DroneClass.FPV_QUADCOPTER: 0.85,
        DroneClass.LONG_RANGE_OWA_FIXED_WING: 0.32,
    }
    alloc_multi = CounterUASAllocator(cells, crit, lam_multi, kappas, budget=budget)
    res_multi = alloc_multi.solve(backend="scipy")
    assert res_multi.converged is True
    assert res_multi.solver_backend == "scipy"
    assert res_multi.kkt_residual < 1e-5
    assert res_multi.budget_used <= budget + 1e-6
    assert np.all(res_multi.allocation_vector >= 0.0)
    assert res_multi.expected_utility == pytest.approx(
        CounterUASAllocator.evaluate_utility(
            res_multi.allocation_vector, crit, lam_multi, kappas
        ),
        abs=1e-9,
    )


def test_diminishing_marginal_returns_on_doubled_budget() -> None:
    cells = ["c0", "c1", "c2", "c3"]
    crit = np.array([5.0, 3.0, 8.0, 2.0])
    intensities = {
        DroneClass.FPV_QUADCOPTER: np.array([1.2, 0.8, 2.0, 0.5]),
        DroneClass.LONG_RANGE_OWA_FIXED_WING: np.array([0.4, 0.9, 0.7, 0.3]),
    }
    kappas = {
        DroneClass.FPV_QUADCOPTER: 0.85,
        DroneClass.LONG_RANGE_OWA_FIXED_WING: 0.32,
    }
    res_b = CounterUASAllocator(cells, crit, intensities, kappas, budget=5.0).solve()
    res_2b = CounterUASAllocator(cells, crit, intensities, kappas, budget=10.0).solve()
    assert res_2b.expected_utility > res_b.expected_utility
    assert res_2b.expected_utility < 2.0 * res_b.expected_utility


def test_monotonicity_in_criticality_and_intensity() -> None:
    cells = ["low", "mid", "high"]
    kappas = {DroneClass.FPV_QUADCOPTER: 0.85}

    # Increasing criticality at equal intensity.
    res_crit = CounterUASAllocator(
        cells,
        criticality=np.array([1.0, 4.0, 9.0]),
        class_intensities={DroneClass.FPV_QUADCOPTER: np.array([1.0, 1.0, 1.0])},
        class_kappas=kappas,
        budget=6.0,
    ).solve()
    assert res_crit.allocation_vector[2] >= res_crit.allocation_vector[1] >= res_crit.allocation_vector[0]
    assert res_crit.allocation_vector[2] > res_crit.allocation_vector[0]

    # Increasing intensity at equal criticality.
    res_int = CounterUASAllocator(
        cells,
        criticality=np.array([5.0, 5.0, 5.0]),
        class_intensities={DroneClass.FPV_QUADCOPTER: np.array([0.5, 1.5, 3.0])},
        class_kappas=kappas,
        budget=6.0,
    ).solve()
    assert res_int.allocation_vector[2] >= res_int.allocation_vector[1] >= res_int.allocation_vector[0]
    assert res_int.allocation_vector[2] > res_int.allocation_vector[0]


def test_multiclass_kappa_differentiation() -> None:
    cells = ["fpv_cell", "owa_cell"]
    crit = np.array([5.0, 5.0])
    kappas = {
        DroneClass.FPV_QUADCOPTER: 0.85,
        DroneClass.LONG_RANGE_OWA_FIXED_WING: 0.32,
    }
    # Identical total intensity per cell (2.0), opposite class compositions.
    mixed = {
        DroneClass.FPV_QUADCOPTER: np.array([2.0, 0.0]),
        DroneClass.LONG_RANGE_OWA_FIXED_WING: np.array([0.0, 2.0]),
    }
    res_mixed = CounterUASAllocator(cells, crit, mixed, kappas, budget=2.0).solve()
    assert res_mixed.allocation_vector[0] > res_mixed.allocation_vector[1]

    all_fpv = {
        DroneClass.FPV_QUADCOPTER: np.array([2.0, 2.0]),
        DroneClass.LONG_RANGE_OWA_FIXED_WING: np.array([0.0, 0.0]),
    }
    all_owa = {
        DroneClass.FPV_QUADCOPTER: np.array([0.0, 0.0]),
        DroneClass.LONG_RANGE_OWA_FIXED_WING: np.array([2.0, 2.0]),
    }
    res_fpv = CounterUASAllocator(cells, crit, all_fpv, kappas, budget=2.0).solve()
    res_owa = CounterUASAllocator(cells, crit, all_owa, kappas, budget=2.0).solve()
    assert res_fpv.expected_utility > res_owa.expected_utility


def test_edge_cases_zero_budget_zero_intensity_and_invalid_backend() -> None:
    cells = ["a", "b", "c"]
    crit = np.array([1.0, 2.0, 3.0])
    lam = np.array([1.0, 2.0, 3.0])

    res_zero_b = CounterUASAllocator(cells, crit, lam, 0.5, budget=0.0).solve()
    assert np.all(res_zero_b.allocation_vector == 0.0)
    assert res_zero_b.budget_used == 0.0
    assert res_zero_b.expected_utility == 0.0
    assert res_zero_b.kkt_residual == 0.0
    assert res_zero_b.converged is True

    res_zero_lam = CounterUASAllocator(
        cells, crit, np.zeros(3), 0.5, budget=10.0
    ).solve()
    assert np.all(res_zero_lam.allocation_vector == 0.0)
    assert res_zero_lam.budget_used == 0.0
    assert res_zero_lam.expected_utility == 0.0
    assert res_zero_lam.kkt_residual == 0.0
    assert res_zero_lam.converged is True

    with pytest.raises(ValueError):
        CounterUASAllocator(cells, crit, lam, 0.5, budget=5.0).solve(backend="unknown")


def test_cvxpy_backend_parity_or_clean_import_error() -> None:
    cells = ["c0", "c1", "c2", "c3"]
    crit = np.array([2.0, 6.0, 9.0, 3.0])
    intensities = {
        DroneClass.FPV_QUADCOPTER: np.array([0.5, 1.0, 1.8, 0.3]),
        DroneClass.LONG_RANGE_OWA_FIXED_WING: np.array([0.3, 0.7, 0.4, 1.1]),
    }
    kappas = {
        DroneClass.FPV_QUADCOPTER: 0.85,
        DroneClass.LONG_RANGE_OWA_FIXED_WING: 0.32,
    }
    allocator = CounterUASAllocator(cells, crit, intensities, kappas, budget=8.0)

    try:
        import cvxpy  # noqa: F401
    except ImportError:
        with pytest.raises(ImportError, match=r"phangrav\[cvxpy\]"):
            allocator.solve(backend="cvxpy")
    else:
        res_scipy = allocator.solve(backend="scipy")
        res_cvxpy = allocator.solve(backend="cvxpy")
        assert res_cvxpy.converged is True
        assert res_cvxpy.solver_backend == "cvxpy"
        assert res_cvxpy.expected_utility == pytest.approx(
            res_scipy.expected_utility, rel=1e-4, abs=1e-5
        )
        assert np.allclose(
            res_cvxpy.allocation_vector, res_scipy.allocation_vector, atol=1e-3
        )


def test_allocation_shift_metrics_identities_and_zero_vectors() -> None:
    v1 = np.array([4.0, 0.0, 6.0])
    same = allocation_shift_metrics(v1, v1, budget=10.0)
    assert same["l1_distance"] == pytest.approx(0.0, abs=1e-12)
    assert same["normalized_l1_shift"] == pytest.approx(0.0, abs=1e-12)
    assert same["cosine_distance"] == pytest.approx(0.0, abs=1e-12)
    assert same["cosine_similarity"] == pytest.approx(1.0, abs=1e-12)

    ortho_a = np.array([10.0, 0.0])
    ortho_b = np.array([0.0, 10.0])
    ortho = allocation_shift_metrics(ortho_a, ortho_b, budget=10.0)
    assert ortho["cosine_distance"] == pytest.approx(1.0, abs=1e-12)
    assert ortho["cosine_similarity"] == pytest.approx(0.0, abs=1e-12)
    assert ortho["normalized_l1_shift"] == pytest.approx(1.0, abs=1e-12)

    zeros = np.zeros(3)
    both_zero = allocation_shift_metrics(zeros, zeros, budget=0.0)
    assert all(math.isfinite(val) for val in both_zero.values())
    assert both_zero["l1_distance"] == 0.0
    assert both_zero["normalized_l1_shift"] == 0.0
    assert both_zero["cosine_distance"] == 0.0

    one_zero = allocation_shift_metrics(zeros, np.array([1.0, 2.0, 3.0]), budget=6.0)
    assert all(math.isfinite(val) for val in one_zero.values())
    assert one_zero["cosine_distance"] == pytest.approx(1.0, abs=1e-12)
    assert one_zero["cosine_similarity"] == pytest.approx(0.0, abs=1e-12)
