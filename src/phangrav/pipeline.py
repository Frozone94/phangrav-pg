"""End-to-end orchestration for the five-phase PhanGrav - PG pipeline."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from phangrav.adapters.base import BaseAdapter
from phangrav.adapters.schemas import DroneClass, DroneProfile, EventRecord, ScenarioBundle
from phangrav.config import PipelineConfig
from phangrav.geo.features import FeatureEncoder
from phangrav.geo.h3_grid import HexGrid
from phangrav.models.bayesian import BayesianConfidenceUpdater, GatedEventResult
from phangrav.models.hawkes import (
    HawkesTrainer,
    SpatioTemporalHawkesModel,
    TrainingDiagnostics,
)
from phangrav.optimization.allocator import AllocationResult, CounterUASAllocator


@dataclass
class PipelineOutput:
    """Typed output artifact emitted by :meth:`PhanGravPipeline.run`."""

    gated_results: list[GatedEventResult]
    accepted_events: list[EventRecord]
    train_ll: float
    test_ll: float
    diagnostics: TrainingDiagnostics
    forecast_intensities: dict[DroneClass, np.ndarray]
    allocation: AllocationResult
    feature_names: list[str]
    learned_physical_scales: dict[str, dict[str, float]]
    split_time: float
    h3_cells: list[str]


class PhanGravPipeline:
    """Runs Phases 1–5 from any :class:`BaseAdapter` using validated :class:`PipelineConfig`.

    Notation convention: ``psi`` denotes wind-to-heading angle
    (``flight_bearing_rad - wind_from_rad``) and ``theta`` is reserved strictly
    for continuous hour-of-day in ``[0, 24)``.
    """

    def __init__(
        self,
        adapter: BaseAdapter,
        config: PipelineConfig | None = None,
    ) -> None:
        self.adapter = adapter
        self.config = config if config is not None else PipelineConfig()

    def _build_updater(
        self,
        grid: HexGrid,
        scenario: ScenarioBundle,
    ) -> BayesianConfidenceUpdater:
        return BayesianConfidenceUpdater(
            config=self.config.bayesian,
            feature_flags=self.config.features,
            grid=grid,
            static_layer=scenario.static_layer,
            weather_grid=scenario.weather_grid,
            drone_profiles=scenario.drone_profiles,
        )

    def run(self, *, use_oracle_events: bool = False) -> PipelineOutput:
        """Execute all five PhanGrav - PG phases on ``self.adapter.load_scenario()``.

        Args:
            use_oracle_events: Evaluation-only flag strictly for isolating Phase 2–5
                ablations (e.g., ``scripts/benchmark.py`` Q1/Q3/Q4/Q5) from Phase 1
                Bayesian gating noise. When ``True``, ``gated_results`` is still
                computed, while downstream Phases 2–5 filter events via
                ``event.is_ground_truth is not False``. Defaults to ``False``.
        """
        scenario = self.adapter.load_scenario()

        seed = int(self.config.seed)
        np.random.seed(seed)
        torch.manual_seed(seed)

        grid = HexGrid.from_cells(scenario.h3_cells)

        # Phase 1: Bayesian spatio-temporal Mahalanobis confidence gating.
        updater = self._build_updater(grid, scenario)
        gated_results = updater.filter_events(scenario.events, scenario.telemetry_pings)
        if use_oracle_events:
            # Eval-only isolation path; never enabled during inference (default False).
            accepted_events = [
                event for event in scenario.events if event.is_ground_truth is not False
            ]
        else:
            accepted_events = [res.event for res in gated_results if res.accepted]

        # Phase 2: Geospatial and meteorological feature tensor encoding.
        encoder = FeatureEncoder()
        x_features, feature_names, _normalizer = encoder.encode(
            grid=grid,
            static_layer=scenario.static_layer,
            weather_grid=scenario.weather_grid,
            feature_flags=self.config.features,
        )

        # Chronological train/test split; test LL uses events < split_time as causal burn-in.
        horizon = float(scenario.time_horizon_hours)
        split_time = float(self.config.train_fraction) * horizon
        train_events = [event for event in accepted_events if event.timestamp_hours < split_time]

        # Phases 3 & 4: Asymmetric Boltzmann graph, Neural ODE, and Hawkes MLE training.
        model = SpatioTemporalHawkesModel(
            grid=grid,
            static_layer=scenario.static_layer,
            weather_grid=scenario.weather_grid,
            drone_profiles=scenario.drone_profiles,
            feature_flags=self.config.features,
            model_config=self.config.model,
            in_features=int(x_features.shape[1]),
        )
        trainer = HawkesTrainer(model=model, config=self.config.model)
        diagnostics = trainer.fit(
            x=x_features,
            events=train_events,
            t_start=0.0,
            t_end=split_time,
        )
        train_ll = float(diagnostics.train_ll)

        model.eval()
        with torch.no_grad():
            test_ll_tensor = model.log_likelihood(
                x=x_features,
                events=accepted_events,
                t_start=split_time,
                t_end=horizon,
            )
            test_ll = float(test_ll_tensor.item())
            forecast_tensors = model.forecast_intensity(
                x=x_features,
                history_events=accepted_events,
                t_now=horizon,
                delta_t=self.config.allocation.horizon_delta_t,
            )

        forecast_intensities: dict[DroneClass, np.ndarray] = {
            dc: tensor.detach().cpu().numpy().astype(np.float64, copy=True)
            for dc, tensor in forecast_tensors.items()
        }
        learned_physical_scales = model.get_learned_physical_scales()

        # Phase 5: Prescriptive convex Counter-UAS resource allocation.
        criticality = np.array(
            [scenario.static_layer.cells[cell].criticality for cell in grid.h3_cells],
            dtype=np.float64,
        )
        global_kappa = float(
            DroneProfile.global_profile(scenario.drone_profiles).interception_efficacy_kappa
        )
        if self.config.model.class_conditioned:
            class_kappas: dict[DroneClass, float] = {
                dc: (
                    float(scenario.drone_profiles[dc].interception_efficacy_kappa)
                    if dc in scenario.drone_profiles
                    else global_kappa
                )
                for dc in forecast_intensities
            }
        else:
            class_kappas = {dc: global_kappa for dc in forecast_intensities}

        allocator = CounterUASAllocator(
            h3_cells=grid.h3_cells,
            criticality=criticality,
            class_intensities=forecast_intensities,
            class_kappas=class_kappas,
            budget=self.config.allocation.budget,
        )
        allocation = allocator.solve(backend=self.config.allocation.solver_backend)

        return PipelineOutput(
            gated_results=gated_results,
            accepted_events=accepted_events,
            train_ll=train_ll,
            test_ll=test_ll,
            diagnostics=diagnostics,
            forecast_intensities=forecast_intensities,
            allocation=allocation,
            feature_names=feature_names,
            learned_physical_scales=learned_physical_scales,
            split_time=split_time,
            h3_cells=list(grid.h3_cells),
        )

    def evaluate_gating(self) -> dict[str, float]:
        """Evaluate Phase 1 Bayesian gating confusion and error-reduction metrics.

        Evaluation-only utility inspecting ``EventRecord.is_ground_truth``. Raises
        ``ValueError`` if any event lacks a ground-truth boolean label.
        """
        scenario = self.adapter.load_scenario()
        if any(event.is_ground_truth is None for event in scenario.events):
            raise ValueError(
                "evaluate_gating() requires non-None is_ground_truth labels on all events."
            )

        grid = HexGrid.from_cells(scenario.h3_cells)
        updater = self._build_updater(grid, scenario)
        gated_results = updater.filter_events(scenario.events, scenario.telemetry_pings)

        tp = 0
        fp = 0
        tn = 0
        fn = 0
        for res in gated_results:
            is_true = bool(res.event.is_ground_truth)
            if is_true and res.accepted:
                tp += 1
            elif (not is_true) and res.accepted:
                fp += 1
            elif (not is_true) and (not res.accepted):
                tn += 1
            else:
                fn += 1

        total_true = tp + fn
        total_fake = fp + tn
        baseline_fp = total_fake
        fpr = (fp / total_fake) if total_fake > 0 else 0.0
        precision = (tp / (tp + fp)) if (tp + fp) > 0 else 0.0
        recall = (tp / total_true) if total_true > 0 else 0.0
        f1 = (
            (2.0 * precision * recall) / (precision + recall)
            if (precision + recall) > 0.0
            else 0.0
        )
        fp_reduction_pct = (
            (100.0 * (baseline_fp - fp) / baseline_fp) if baseline_fp > 0 else 0.0
        )

        return {
            "tp": float(tp),
            "fp": float(fp),
            "tn": float(tn),
            "fn": float(fn),
            "fpr": float(fpr),
            "precision": float(precision),
            "recall": float(recall),
            "f1": float(f1),
            "total_true": float(total_true),
            "total_fake": float(total_fake),
            "baseline_fp": float(baseline_fp),
            "fp_reduction_pct": float(fp_reduction_pct),
        }
