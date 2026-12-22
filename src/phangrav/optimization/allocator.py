"""Prescriptive convex Counter-UAS allocation solver (Report §7).

Solves the multi-class diminishing-returns defensive allocation problem:

    maximize   U(a) = sum_{i=1}^N C_i * sum_c (1 - exp(-kappa_c * a_i)) * lambda_c[i]
    subject to sum_{i=1}^N a_i <= B,   a_i >= 0

using exact log-dual KKT water-filling cross-checked against ``scipy.optimize`` SLSQP
by default (no external LP/cone solver required), or an optional ``cvxpy`` backend.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.optimize import brentq, minimize

from phangrav.adapters.schemas import DroneClass

_SINGLE_CLASS_KEY = "__single__"
_PRIMAL_FEAS_TOL = 1e-6
_KKT_TOL = 1e-6
_NEG_CLIP_TOL = 1e-9
_BUDGET_SCALE_TOL = 1e-9
_SLSQP_DENSE_LIMIT = 300


def _validate_finite_scalar(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise ValueError(f"{name} must be a finite real scalar, got {value!r}")
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return out


def _validate_1d_array(
    values: np.ndarray | Sequence[float],
    name: str,
    expected_len: int | None = None,
    *,
    require_nonneg: bool = False,
) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be a 1D array, got shape {arr.shape}")
    if expected_len is not None and arr.shape[0] != expected_len:
        raise ValueError(f"{name} length {arr.shape[0]} != expected {expected_len}")
    if arr.shape[0] < 1:
        raise ValueError(f"{name} must be non-empty")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must contain only finite values")
    if require_nonneg and np.any(arr < 0.0):
        raise ValueError(f"{name} must be non-negative")
    return arr.copy()


def _normalize_class_inputs(
    num_nodes: int,
    class_intensities: Mapping[DroneClass | str, np.ndarray | Sequence[float]]
    | np.ndarray
    | Sequence[float],
    class_kappas: Mapping[DroneClass | str, float] | float,
) -> tuple[
    tuple[DroneClass | str, ...],
    dict[DroneClass | str, np.ndarray],
    dict[DroneClass | str, float],
    np.ndarray,
    np.ndarray,
]:
    """Normalize dict or single-array/scalar inputs into aligned matrices."""
    if isinstance(class_intensities, Mapping):
        if len(class_intensities) == 0:
            raise ValueError("class_intensities mapping must not be empty")
        keys = tuple(class_intensities.keys())
        if isinstance(class_kappas, Mapping):
            key_set = set(keys)
            kappa_key_set = set(class_kappas.keys())
            if key_set != kappa_key_set:
                raise ValueError(
                    "class_intensities and class_kappas keys must match; "
                    f"intensities={sorted(map(str, key_set))}, "
                    f"kappas={sorted(map(str, kappa_key_set))}"
                )
            kappa_map = {
                k: _validate_finite_scalar(class_kappas[k], f"class_kappas[{k!r}]")
                for k in keys
            }
        else:
            scalar_kappa = _validate_finite_scalar(class_kappas, "class_kappas")
            kappa_map = {k: scalar_kappa for k in keys}
        intensity_map = {
            k: _validate_1d_array(
                class_intensities[k],
                f"class_intensities[{k!r}]",
                expected_len=num_nodes,
                require_nonneg=True,
            )
            for k in keys
        }
    else:
        if isinstance(class_kappas, Mapping):
            raise ValueError(
                "class_kappas cannot be a mapping when class_intensities is a single array"
            )
        scalar_kappa = _validate_finite_scalar(class_kappas, "class_kappas")
        arr = _validate_1d_array(
            class_intensities,
            "class_intensities",
            expected_len=num_nodes,
            require_nonneg=True,
        )
        keys = (_SINGLE_CLASS_KEY,)
        intensity_map = {_SINGLE_CLASS_KEY: arr}
        kappa_map = {_SINGLE_CLASS_KEY: scalar_kappa}

    for k, kappa in kappa_map.items():
        if kappa <= 0.0:
            raise ValueError(f"kappa must be strictly positive, got {kappa} for {k!r}")

    lambdas = np.stack([intensity_map[k] for k in keys], axis=0).astype(np.float64)
    kappas = np.asarray([kappa_map[k] for k in keys], dtype=np.float64)
    return keys, intensity_map, kappa_map, lambdas, kappas


def _logsumexp_1d(values: np.ndarray) -> float:
    max_val = float(np.max(values))
    return max_val + math.log(float(np.sum(np.exp(values - max_val))))


def _eval_utility_from_weights(
    allocation_vector: np.ndarray,
    weights: np.ndarray,
    kappas: np.ndarray,
) -> float:
    """Evaluate sum_{c, i} weights[c, i] * (1 - exp(-kappas[c] * a[i])) stably."""
    scaled = np.outer(kappas, allocation_vector)
    return float(np.sum(weights * (-np.expm1(-scaled))))


def _eval_gradient_from_weights(
    allocation_vector: np.ndarray,
    weights: np.ndarray,
    kappas: np.ndarray,
) -> np.ndarray:
    """Evaluate marginal utility g_i(a_i) = sum_c kappa_c * weights[c, i] * exp(-kappa_c * a_i)."""
    scaled = np.outer(kappas, allocation_vector)
    return np.sum((kappas[:, None] * weights) * np.exp(-scaled), axis=0)


def _compute_primal_feasibility(allocation: np.ndarray, budget: float) -> float:
    nonneg_viol = max(0.0, float(np.max(-allocation)))
    budget_viol = max(0.0, float(np.sum(allocation) - budget))
    return max(nonneg_viol, budget_viol)


def _sanitize_allocation(allocation: np.ndarray, budget: float) -> np.ndarray:
    """Remove negligible solver rounding noise while keeping feasible non-negative output."""
    a = np.asarray(allocation, dtype=np.float64).copy()
    tiny_neg = (a < 0.0) & (a >= -_NEG_CLIP_TOL)
    a[tiny_neg] = 0.0
    total = float(np.sum(a))
    if budget == 0.0:
        if total <= _NEG_CLIP_TOL:
            return np.zeros_like(a)
        return a
    if total > budget and (total - budget) <= _BUDGET_SCALE_TOL * max(1.0, budget):
        a *= budget / total
    return a


def _compute_kkt_residual(
    allocation: np.ndarray,
    weights: np.ndarray,
    kappas: np.ndarray,
    budget: float,
) -> tuple[float, float]:
    """Compute exact KKT residual ``max(primal_feas, dual_stationarity_err, complementarity_err)``.

    With ``nu = max(0, max_i g_i(a_i))`` and ``mu_i = max(0, nu - g_i(a_i))``,
    dual feasibility (``nu >= 0``, ``mu_i >= 0``) holds by construction and any
    suboptimal budget slack or mass on lower-marginal-utility nodes is captured
    directly in ``complementarity_err`` and ``dual_stationarity_err``.
    """
    primal_feas = _compute_primal_feasibility(allocation, budget)
    grad = _eval_gradient_from_weights(allocation, weights, kappas)
    nu = max(0.0, float(np.max(grad)))
    mu = np.maximum(0.0, nu - grad)
    stationarity = float(np.max(np.abs(grad - nu + mu)))
    budget_comp = nu * abs(budget - float(np.sum(allocation)))
    bound_comp = float(np.max(mu * np.abs(allocation)))
    complementarity = max(budget_comp, bound_comp)
    kkt_residual = max(primal_feas, stationarity, complementarity)
    return kkt_residual, primal_feas


@dataclass
class AllocationResult:
    """Result returned by :meth:`CounterUASAllocator.solve`."""

    allocations: dict[str, float]
    allocation_vector: np.ndarray
    expected_utility: float
    budget_used: float
    kkt_residual: float
    solver_backend: str
    converged: bool


class CounterUASAllocator:
    """Multi-class concave Counter-UAS resource allocator over H3 cells.

    Maximizes expected neutralized threat utility:

        U(a) = sum_{i=1}^N C_i * sum_c (1 - exp(-kappa_c * a_i)) * lambda_c[i]

    subject to ``sum_i a_i <= budget`` and ``a_i >= 0``.
    """

    def __init__(
        self,
        h3_cells: Sequence[str],
        criticality: np.ndarray | Sequence[float],
        class_intensities: Mapping[DroneClass | str, np.ndarray | Sequence[float]]
        | np.ndarray
        | Sequence[float],
        class_kappas: Mapping[DroneClass | str, float] | float,
        budget: float,
    ) -> None:
        cells = list(h3_cells)
        if len(cells) < 1:
            raise ValueError("h3_cells must contain at least one cell ID")
        if len(set(cells)) != len(cells):
            raise ValueError("h3_cells must not contain duplicate cell IDs")

        n = len(cells)
        crit = _validate_1d_array(
            criticality,
            "criticality",
            expected_len=n,
            require_nonneg=True,
        )
        budget_val = _validate_finite_scalar(budget, "budget")
        if budget_val < 0.0:
            raise ValueError(f"budget must be non-negative, got {budget_val}")

        keys, intensity_map, kappa_map, lambdas, kappas = _normalize_class_inputs(
            n, class_intensities, class_kappas
        )

        self.h3_cells: list[str] = cells
        self.criticality: np.ndarray = crit
        self.class_intensities: dict[DroneClass | str, np.ndarray] = intensity_map
        self.class_kappas: dict[DroneClass | str, float] = kappa_map
        self.budget: float = budget_val

        self._class_keys: tuple[DroneClass | str, ...] = keys
        self._lambdas: np.ndarray = lambdas  # shape (M, N)
        self._kappas: np.ndarray = kappas  # shape (M,)
        self._weights: np.ndarray = lambdas * crit[None, :]  # C_i * lambda_c[i], shape (M, N)
        self._kw: np.ndarray = self._kappas[:, None] * self._weights  # kappa_c * C_i * lambda_c[i]
        self._g0: np.ndarray = np.sum(self._kw, axis=0)  # shape (N,)

    @property
    def num_nodes(self) -> int:
        """Number of hexagonal cells in the optimization domain."""
        return len(self.h3_cells)

    @staticmethod
    def evaluate_utility(
        allocation_vector: np.ndarray | Sequence[float],
        criticality: np.ndarray | Sequence[float],
        class_intensities: Mapping[DroneClass | str, np.ndarray | Sequence[float]]
        | np.ndarray
        | Sequence[float],
        class_kappas: Mapping[DroneClass | str, float] | float,
    ) -> float:
        """Evaluate realized expected utility for any allocation vector."""
        alloc = _validate_1d_array(
            allocation_vector,
            "allocation_vector",
            require_nonneg=True,
        )
        n = alloc.shape[0]
        crit = _validate_1d_array(
            criticality,
            "criticality",
            expected_len=n,
            require_nonneg=True,
        )
        _, _, _, lambdas, kappas = _normalize_class_inputs(n, class_intensities, class_kappas)
        weights = lambdas * crit[None, :]
        return _eval_utility_from_weights(alloc, weights, kappas)

    def _build_result(
        self,
        allocation_vector: np.ndarray,
        solver_backend: str,
        *,
        force_converged: bool | None = None,
    ) -> AllocationResult:
        vec = np.asarray(allocation_vector, dtype=np.float64).copy()
        utility = _eval_utility_from_weights(vec, self._weights, self._kappas)
        budget_used = float(np.sum(vec))
        kkt_residual, primal_feas = _compute_kkt_residual(
            vec, self._weights, self._kappas, self.budget
        )
        converged = bool(
            np.all(np.isfinite(vec))
            and primal_feas <= _PRIMAL_FEAS_TOL
            and kkt_residual < _KKT_TOL
        )
        if force_converged is not None:
            converged = converged and force_converged
        alloc_dict = {cell: float(vec[idx]) for idx, cell in enumerate(self.h3_cells)}
        return AllocationResult(
            allocations=alloc_dict,
            allocation_vector=vec,
            expected_utility=utility,
            budget_used=budget_used,
            kkt_residual=kkt_residual,
            solver_backend=solver_backend,
            converged=converged,
        )

    def _solve_node_allocation(
        self,
        log_kw_pos: np.ndarray,
        k_pos: np.ndarray,
        log_g0_i: float,
        log_nu: float,
    ) -> float:
        """Solve log(g_i(a_i)) = log_nu for a single active node."""
        if log_nu >= log_g0_i:
            return 0.0
        if k_pos.shape[0] == 1:
            return (float(log_kw_pos[0]) - log_nu) / float(k_pos[0])

        def residual(a_val: float) -> float:
            return _logsumexp_1d(log_kw_pos - k_pos * a_val) - log_nu

        # Since log_g_i(a) <= log_g0_i - min(k_pos) * a, a_hi is a valid upper bracket.
        a_hi = min(self.budget, (log_g0_i - log_nu) / float(np.min(k_pos)))
        if residual(a_hi) > 0.0:
            a_hi = (log_g0_i - log_nu) / float(np.min(k_pos))
        if residual(a_hi) == 0.0:
            return a_hi
        if residual(a_hi) > 0.0:
            # Guard against extreme floating-point cancellation at the upper bound.
            a_hi *= 1.0 + 1e-12
            if residual(a_hi) > 0.0:
                return a_hi
        return float(brentq(residual, 0.0, a_hi, xtol=1e-14, rtol=1e-13, maxiter=200))

    def _solve_water_filling(self) -> np.ndarray:
        """Solve KKT conditions via log-dual bisection/brentq over nu > 0."""
        n = self.num_nodes
        active_indices = np.flatnonzero(self._g0 > 0.0)
        if active_indices.size == 0 or self.budget == 0.0:
            return np.zeros(n, dtype=np.float64)

        node_terms: list[tuple[int, np.ndarray, np.ndarray, float]] = []
        log_g0_list: list[float] = []
        log_g_budget_list: list[float] = []

        for idx in active_indices:
            pos_mask = self._kw[:, idx] > 0.0
            k_pos = self._kappas[pos_mask]
            log_kw_pos = np.log(self._kw[pos_mask, idx])
            log_g0_i = _logsumexp_1d(log_kw_pos)
            log_gb_i = _logsumexp_1d(log_kw_pos - k_pos * self.budget)
            node_terms.append((int(idx), log_kw_pos, k_pos, log_g0_i))
            log_g0_list.append(log_g0_i)
            log_g_budget_list.append(log_gb_i)

        log_nu_hi = max(log_g0_list)
        log_nu_lo = min(log_nu_hi, max(log_g_budget_list))

        def alloc_for_log_nu(log_nu: float) -> np.ndarray:
            a = np.zeros(n, dtype=np.float64)
            for idx, log_kw_pos, k_pos, log_g0_i in node_terms:
                a[idx] = self._solve_node_allocation(log_kw_pos, k_pos, log_g0_i, log_nu)
            return a

        def total_excess(log_nu: float) -> float:
            total = 0.0
            for _, log_kw_pos, k_pos, log_g0_i in node_terms:
                total += self._solve_node_allocation(log_kw_pos, k_pos, log_g0_i, log_nu)
            return total - self.budget

        # Ensure lower bound strictly brackets total_excess >= 0 despite float rounding.
        f_lo = total_excess(log_nu_lo)
        step = max(1e-12, 1e-12 * abs(log_nu_lo))
        for _ in range(20):
            if f_lo >= 0.0:
                break
            log_nu_lo -= step
            step *= 4.0
            f_lo = total_excess(log_nu_lo)

        if f_lo == 0.0:
            return alloc_for_log_nu(log_nu_lo)

        f_hi = total_excess(log_nu_hi)
        if f_hi == 0.0:
            return alloc_for_log_nu(log_nu_hi)

        if f_lo > 0.0 and f_hi < 0.0:
            log_nu_opt = float(
                brentq(
                    total_excess,
                    log_nu_lo,
                    log_nu_hi,
                    xtol=1e-14,
                    rtol=1e-13,
                    maxiter=300,
                )
            )
            return alloc_for_log_nu(log_nu_opt)

        # Fallback pure bisection if floating-point precision collapses the bracket.
        lo, hi = log_nu_lo, log_nu_hi
        for _ in range(200):
            mid = 0.5 * (lo + hi)
            if total_excess(mid) > 0.0:
                lo = mid
            else:
                hi = mid
            if abs(hi - lo) <= 1e-14 * max(1.0, abs(mid)):
                break
        return alloc_for_log_nu(0.5 * (lo + hi))

    def _solve_slsqp(self, wf_solution: np.ndarray) -> np.ndarray | None:
        """Cross-check optimality with scipy.optimize SLSQP."""
        n = self.num_nodes
        budget = self.budget
        if n <= _SLSQP_DENSE_LIMIT:
            g0_sum = float(np.sum(self._g0))
            if g0_sum > 0.0:
                x0 = budget * (self._g0 / g0_sum)
            else:
                x0 = np.full(n, budget / n, dtype=np.float64)
            maxiter = 300
        else:
            # Avoid O(N^3) SLSQP stalls on large tactical grids while still verifying KKT optimality.
            x0 = wf_solution.copy()
            maxiter = 10

        def neg_utility(a: np.ndarray) -> float:
            return -_eval_utility_from_weights(a, self._weights, self._kappas)

        def neg_grad(a: np.ndarray) -> np.ndarray:
            return -_eval_gradient_from_weights(a, self._weights, self._kappas)

        neg_ones = -np.ones(n, dtype=np.float64)
        constraints = (
            {
                "type": "ineq",
                "fun": lambda a: budget - float(np.sum(a)),
                "jac": lambda a: neg_ones,
            },
        )
        bounds = [(0.0, budget)] * n
        res = minimize(
            neg_utility,
            x0,
            method="SLSQP",
            jac=neg_grad,
            bounds=bounds,
            constraints=constraints,
            options={"ftol": 1e-12, "maxiter": maxiter},
        )
        if res.x is None or not np.all(np.isfinite(res.x)):
            return None
        return np.asarray(res.x, dtype=np.float64)

    def _solve_scipy(self) -> AllocationResult:
        candidates: list[AllocationResult] = []

        wf_raw = self._solve_water_filling()
        wf_clean = _sanitize_allocation(wf_raw, self.budget)
        candidates.append(self._build_result(wf_clean, "scipy"))

        slsqp_raw = self._solve_slsqp(wf_clean)
        if slsqp_raw is not None:
            slsqp_clean = _sanitize_allocation(slsqp_raw, self.budget)
            slsqp_res = self._build_result(slsqp_clean, "scipy")
            if _compute_primal_feasibility(slsqp_clean, self.budget) <= _PRIMAL_FEAS_TOL:
                candidates.append(slsqp_res)

        feasible = [
            c
            for c in candidates
            if _compute_primal_feasibility(c.allocation_vector, self.budget) <= _PRIMAL_FEAS_TOL
        ]
        pool = feasible if feasible else candidates
        best = pool[0]
        for cand in pool[1:]:
            tol = 1e-12 * max(1.0, abs(best.expected_utility))
            if cand.expected_utility > best.expected_utility + tol:
                best = cand
            elif abs(cand.expected_utility - best.expected_utility) <= tol:
                if cand.kkt_residual < best.kkt_residual:
                    best = cand
        return best

    def _solve_cvxpy(self) -> AllocationResult:
        try:
            import cvxpy as cp
        except ImportError as exc:
            raise ImportError(
                "Install optional extra: pip install 'phangrav[cvxpy]'"
            ) from exc

        n = self.num_nodes
        a_var = cp.Variable(n, nonneg=True)
        terms = [
            cp.sum(
                cp.multiply(
                    self._weights[c_idx],
                    1.0 - cp.exp(-float(self._kappas[c_idx]) * a_var),
                )
            )
            for c_idx in range(self._weights.shape[0])
        ]
        objective = cp.Maximize(cp.sum(terms))
        constraints = [cp.sum(a_var) <= self.budget, a_var >= 0]
        problem = cp.Problem(objective, constraints)
        problem.solve()

        if a_var.value is None or not np.all(np.isfinite(a_var.value)):
            return self._build_result(
                np.zeros(n, dtype=np.float64),
                "cvxpy",
                force_converged=False,
            )

        cleaned = _sanitize_allocation(np.asarray(a_var.value, dtype=np.float64), self.budget)
        solver_ok = problem.status in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE)
        return self._build_result(cleaned, "cvxpy", force_converged=solver_ok)

    def solve(self, backend: str = "scipy") -> AllocationResult:
        """Solve the convex Counter-UAS allocation problem.

        Args:
            backend: ``"scipy"`` (default, required) or ``"cvxpy"`` (optional extra).

        Returns:
            AllocationResult with non-negative allocations, utility, budget usage,
            KKT residual, backend name, and convergence flag.
        """
        if self.budget == 0.0 or float(np.sum(self._g0)) == 0.0:
            if backend == "cvxpy":
                # Validate optional dependency presence before returning short-circuit result.
                try:
                    import cvxpy  # noqa: F401
                except ImportError as exc:
                    raise ImportError(
                        "Install optional extra: pip install 'phangrav[cvxpy]'"
                    ) from exc
            elif backend != "scipy":
                raise ValueError(
                    f"Unsupported solver backend: {backend!r}. Expected 'scipy' or 'cvxpy'."
                )
            zeros = np.zeros(self.num_nodes, dtype=np.float64)
            return AllocationResult(
                allocations={cell: 0.0 for cell in self.h3_cells},
                allocation_vector=zeros,
                expected_utility=0.0,
                budget_used=0.0,
                kkt_residual=0.0,
                solver_backend=backend,
                converged=True,
            )

        if backend == "scipy":
            return self._solve_scipy()
        if backend == "cvxpy":
            return self._solve_cvxpy()
        raise ValueError(
            f"Unsupported solver backend: {backend!r}. Expected 'scipy' or 'cvxpy'."
        )


def allocation_shift_metrics(
    a_ref: np.ndarray | Sequence[float],
    a_alt: np.ndarray | Sequence[float],
    budget: float,
) -> dict[str, float]:
    """Compare two allocation vectors via L1, normalized L1 (TV), and cosine metrics.

    ``normalized_l1_shift`` is defined as ``||a_alt - a_ref||_1 / (2 * budget)``,
    mapping disjoint full-budget allocations to ``1.0`` and identical vectors to ``0.0``.
    Zero vectors are handled cleanly without NaN or division-by-zero errors.
    """
    ref = _validate_1d_array(a_ref, "a_ref")
    alt = _validate_1d_array(a_alt, "a_alt", expected_len=ref.shape[0])
    budget_val = _validate_finite_scalar(budget, "budget")
    if budget_val < 0.0:
        raise ValueError(f"budget must be non-negative, got {budget_val}")

    l1_distance = float(np.sum(np.abs(alt - ref)))
    normalized_l1_shift = (
        float(l1_distance / (2.0 * budget_val)) if budget_val > 0.0 else 0.0
    )

    norm_ref = float(np.linalg.norm(ref))
    norm_alt = float(np.linalg.norm(alt))
    if norm_ref == 0.0 and norm_alt == 0.0:
        cosine_similarity = 1.0
        cosine_distance = 0.0
    elif norm_ref == 0.0 or norm_alt == 0.0:
        cosine_similarity = 0.0
        cosine_distance = 1.0
    else:
        cosine_similarity = float(
            np.clip(np.dot(ref, alt) / (norm_ref * norm_alt), -1.0, 1.0)
        )
        cosine_distance = float(1.0 - cosine_similarity)

    return {
        "l1_distance": l1_distance,
        "normalized_l1_shift": normalized_l1_shift,
        "cosine_similarity": cosine_similarity,
        "cosine_distance": cosine_distance,
    }
