"""Phase 4b: Continuous-time Neural ODE + multivariate spatio-temporal Hawkes process."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import math
from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from phangrav.adapters.schemas import (
    DroneClass,
    DroneProfile,
    EventRecord,
    StaticLayer,
    WeatherGrid,
)
from phangrav.config import FeatureFlags, ModelConfig
from phangrav.geo.h3_grid import HexGrid
from phangrav.geo.impedance import ImpedanceGraph, TacticalImpedanceBuilder
from phangrav.models.ode import ContinuousThreatODE
from phangrav.models.spatial import HybridSpatialEncoder


@dataclass(frozen=True)
class TrainingDiagnostics:
    """Optimization and numerical stability diagnostics returned by ``HawkesTrainer.fit``."""

    final_loss: float
    train_ll: float
    nan_count: int
    max_grad_norm: float
    sparse_memory_bytes: int
    loss_history: list[float]


@dataclass(frozen=True)
class _SparseExcitationData:
    edge_index: torch.Tensor
    edge_weight: torch.Tensor
    a_self: torch.Tensor
    a_diff: torch.Tensor
    src_edge_pos: dict[int, torch.Tensor]


class SpatioTemporalHawkesModel(nn.Module):
    """Class-conditioned (or pooled global) Neural ODE + asymmetric spatio-temporal Hawkes model.

    Forward excitation direction convention:
    ``ImpedanceGraph`` defines ``W_ij`` as the traversal impedance flying from node ``i`` to
    node ``j``, so ``M[j, i]`` (row ``j``, column ``i``) represents the transition probability
    leaving historical strike source ``s_k = j`` and propagating forward to target node ``i``.
    Consequently, ``alpha_mat[i, j] = a_self * I[i == j] + a_diff * M[j, i]``.

    Strictly never reads evaluation-only label metadata on events.
    """

    def __init__(
        self,
        grid: HexGrid,
        static_layer: StaticLayer,
        weather_grid: WeatherGrid,
        drone_profiles: dict[DroneClass, DroneProfile],
        feature_flags: FeatureFlags,
        model_config: ModelConfig,
        in_features: int,
    ) -> None:
        super().__init__()
        self.grid = grid
        self.static_layer = static_layer
        self.weather_grid = weather_grid
        self.drone_profiles = drone_profiles
        self.feature_flags = feature_flags
        self.model_config = model_config
        self.in_features = int(in_features)
        self.num_nodes = int(grid.num_nodes)
        self.is_sparse_mode = self.num_nodes > int(model_config.sparse_topk_threshold)

        self.drone_classes: list[DroneClass] = sorted(
            drone_profiles.keys(),
            key=lambda dc: dc.value,
        )
        if model_config.class_conditioned:
            self.class_keys: list[str] = [dc.value for dc in self.drone_classes]
            self._class_to_key: dict[DroneClass, str] = {
                dc: dc.value for dc in self.drone_classes
            }
            self._key_to_profile: dict[str, DroneProfile] = {
                dc.value: drone_profiles[dc] for dc in self.drone_classes
            }
        else:
            self.class_keys = ["global"]
            self._class_to_key = {dc: "global" for dc in self.drone_classes}
            self._key_to_profile = {"global": DroneProfile.global_profile(drone_profiles)}

        self.impedance_builder = TacticalImpedanceBuilder(
            grid=grid,
            static_layer=static_layer,
            weather_grid=weather_grid,
            feature_flags=feature_flags,
            model_config=model_config,
            class_keys=self.class_keys,
        )

        self.encoders = nn.ModuleDict()
        self.odes = nn.ModuleDict()
        self.baseline_heads = nn.ModuleDict()
        self.h0_params = nn.ParameterDict()
        self.alpha_self_raw = nn.ParameterDict()
        self.alpha_diff_raw = nn.ParameterDict()
        self.delta_raw = nn.ParameterDict()

        hdim = int(model_config.hidden_dim)
        for ck in self.class_keys:
            self.encoders[ck] = HybridSpatialEncoder(
                in_features=self.in_features,
                hidden_dim=hdim,
                num_nodes=self.num_nodes,
                embed_dim=model_config.embed_dim,
                sparse_topk_threshold=model_config.sparse_topk_threshold,
                sparse_topk=model_config.sparse_topk,
                physics_only=model_config.physics_only,
            )
            self.odes[ck] = ContinuousThreatODE(
                hidden_dim=hdim,
                lipschitz_scale=model_config.lipschitz_scale,
                step_size=model_config.rk4_step_size,
            )
            head = nn.Linear(hdim, 1)
            nn.init.constant_(head.bias, -2.5)
            self.baseline_heads[ck] = head

            self.h0_params[ck] = nn.Parameter(torch.randn(self.num_nodes, hdim) * 0.05)
            self.alpha_self_raw[ck] = nn.Parameter(torch.tensor(-2.0))
            self.alpha_diff_raw[ck] = nn.Parameter(torch.tensor(-1.5))
            self.delta_raw[ck] = nn.Parameter(torch.full((self.num_nodes,), -0.5))

    def _event_node_idx(self, event: EventRecord) -> int:
        if event.h3_cell is not None and event.h3_cell in self.grid.cell_to_idx:
            return self.grid.cell_to_idx[event.h3_cell]
        cell = self.grid.quantize_point(event.lat, event.lon, snap_to_grid=True)
        return self.grid.cell_to_idx[cell]

    def _group_events(
        self,
        events: Sequence[EventRecord],
        max_time: float,
        inclusive_end: bool = False,
    ) -> dict[str, list[tuple[float, int]]]:
        grouped: dict[str, list[tuple[float, int]]] = {ck: [] for ck in self.class_keys}
        for event in events:
            t_k = float(event.timestamp_hours)
            if inclusive_end:
                if t_k > max_time:
                    continue
            else:
                if t_k >= max_time:
                    continue
            ck = self._class_to_key.get(event.drone_class)
            if ck is None:
                continue
            grouped[ck].append((t_k, self._event_node_idx(event)))
        for ck in self.class_keys:
            grouped[ck].sort(key=lambda item: (item[0], item[1]))
        return grouped

    def _decay_vector(self, class_key: str, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
        return (F.softplus(self.delta_raw[class_key]) + 0.05).to(dtype=dtype, device=device)

    def _baseline_from_states(self, class_key: str, h_states: torch.Tensor) -> torch.Tensor:
        raw = self.baseline_heads[class_key](h_states).squeeze(-1)
        return F.softplus(raw) + 1e-6

    def build_excitation_matrix(
        self,
        class_key: str,
        imp_graph: ImpedanceGraph,
    ) -> torch.Tensor:
        """Build dense excitation matrix ``alpha_mat[i, j] = a_self * I + a_diff * M[j, i]``."""
        m_mat = self.encoders[class_key].combined_excitation_matrix(imp_graph)
        a_self = F.softplus(self.alpha_self_raw[class_key]).to(
            dtype=m_mat.dtype, device=m_mat.device
        )
        a_diff = F.softplus(self.alpha_diff_raw[class_key]).to(
            dtype=m_mat.dtype, device=m_mat.device
        )
        eye = torch.eye(self.num_nodes, dtype=m_mat.dtype, device=m_mat.device)
        # Transpose M so column s_k carries outgoing weights M[s_k, :] -> target nodes i.
        return a_self * eye + a_diff * m_mat.t()

    def _build_sparse_excitation_data(
        self,
        class_key: str,
        imp_graph: ImpedanceGraph,
        needed_sources: set[int],
    ) -> _SparseExcitationData:
        edge_index, edge_weight = self.encoders[class_key].sparse_excitation_edges(imp_graph)
        a_self = F.softplus(self.alpha_self_raw[class_key]).to(
            dtype=edge_weight.dtype, device=edge_weight.device
        )
        a_diff = F.softplus(self.alpha_diff_raw[class_key]).to(
            dtype=edge_weight.dtype, device=edge_weight.device
        )
        src_pos_lists: dict[int, list[int]] = defaultdict(list)
        if needed_sources and edge_index.numel() > 0:
            src_nodes = edge_index[0].detach().cpu().tolist()
            for pos, src in enumerate(src_nodes):
                if src in needed_sources:
                    src_pos_lists[src].append(pos)
        src_edge_pos = {
            src: torch.tensor(pos_list, dtype=torch.long, device=edge_weight.device)
            for src, pos_list in src_pos_lists.items()
        }
        return _SparseExcitationData(
            edge_index=edge_index,
            edge_weight=edge_weight,
            a_self=a_self,
            a_diff=a_diff,
            src_edge_pos=src_edge_pos,
        )

    def _sparse_alpha_col(
        self,
        source_node: int,
        sparse_data: _SparseExcitationData,
        dtype: torch.dtype,
        device: torch.device,
    ) -> torch.Tensor:
        col = torch.zeros(self.num_nodes, dtype=dtype, device=device)
        pos = sparse_data.src_edge_pos.get(source_node)
        if pos is not None and pos.numel() > 0:
            tgt_nodes = sparse_data.edge_index[1, pos]
            tgt_weights = sparse_data.a_diff * sparse_data.edge_weight[pos]
            col = col.scatter_add(0, tgt_nodes, tgt_weights)
        self_idx = torch.tensor([source_node], dtype=torch.long, device=device)
        col = col.scatter_add(0, self_idx, sparse_data.a_self.reshape(1))
        return col

    def compute_excitation_integral(
        self,
        class_key: str,
        imp_graph: ImpedanceGraph,
        events_idx: Sequence[tuple[float, int]],
        t_start: float,
        t_end: float,
    ) -> torch.Tensor:
        """Compute exact closed-form integral of Hawkes excitation over ``[t_start, t_end]``."""
        dtype = imp_graph.random_walk_weights.dtype
        device = imp_graph.random_walk_weights.device
        t0 = float(t_start)
        t1 = float(t_end)
        valid_events = [(float(tk), int(sk)) for tk, sk in events_idx if float(tk) < t1]
        if not valid_events or t1 <= t0:
            return torch.zeros((), dtype=dtype, device=device)

        delta = self._decay_vector(class_key, dtype=dtype, device=device)
        if not self.is_sparse_mode:
            alpha_mat = self.build_excitation_matrix(class_key, imp_graph)
            ev_t = torch.tensor([tk for tk, _ in valid_events], dtype=dtype, device=device)
            ev_s = torch.tensor([sk for _, sk in valid_events], dtype=torch.long, device=device)
            a_k = torch.clamp(ev_t, min=t0)
            dt_start = (a_k - ev_t).unsqueeze(1)
            dt_span = (t1 - a_k).unsqueeze(1)
            alpha_cols = alpha_mat[:, ev_s].t()
            d = delta.unsqueeze(0)
            decay_int = torch.exp(-d * dt_start) * (-torch.expm1(-d * dt_span)) / d
            return (alpha_cols * decay_int).sum()

        needed_sources = {sk for _, sk in valid_events}
        sparse_data = self._build_sparse_excitation_data(class_key, imp_graph, needed_sources)
        terms: list[torch.Tensor] = []
        for tk, sk in valid_events:
            ak = max(tk, t0)
            dt_start = ak - tk
            dt_span = t1 - ak
            d_self = delta[sk]
            d_self_dt_start = torch.exp(-d_self * dt_start)
            self_term = sparse_data.a_self * d_self_dt_start * (-torch.expm1(-d_self * dt_span)) / d_self
            pos = sparse_data.src_edge_pos.get(sk)
            if pos is not None and pos.numel() > 0:
                tgt_nodes = sparse_data.edge_index[1, pos]
                tgt_w = sparse_data.a_diff * sparse_data.edge_weight[pos]
                tgt_d = delta[tgt_nodes]
                diff_term = (
                    tgt_w * torch.exp(-tgt_d * dt_start) * (-torch.expm1(-tgt_d * dt_span)) / tgt_d
                ).sum()
                terms.append(self_term + diff_term)
            else:
                terms.append(self_term)
        return torch.stack(terms, dim=0).sum()

    def _class_log_likelihood(
        self,
        class_key: str,
        x: torch.Tensor,
        events_idx: Sequence[tuple[float, int]],
        t_start: float,
        t_end: float,
    ) -> tuple[torch.Tensor, int]:
        dtype = x.dtype
        device = x.device
        t0 = float(t_start)
        t1 = float(t_end)

        profile = self._key_to_profile[class_key]
        imp_graph = self.impedance_builder(profile, class_key=class_key)
        h_spatial = self.encoders[class_key](x, imp_graph)
        h0 = self.h0_params[class_key].to(dtype=dtype, device=device)

        if t0 > 0.0:
            _prefix_t, h_prefix = self.odes[class_key].integrate_grid(h0, h_spatial, 0.0, t0)
            h_start = h_prefix[-1]
        else:
            h_start = h0
        t_grid, h_traj = self.odes[class_key].integrate_grid(h_start, h_spatial, t0, t1)
        mu_grid = self._baseline_from_states(class_key, h_traj)
        if t_grid.numel() > 1:
            int_baseline = torch.trapezoid(mu_grid.sum(dim=1), t_grid)
        else:
            int_baseline = torch.zeros((), dtype=dtype, device=device)

        in_window = [(tk, sk) for tk, sk in events_idx if tk >= t0 and tk < t1]
        n_in_window = len(in_window)
        if n_in_window > 0:
            query_t = torch.tensor([tk for tk, _ in in_window], dtype=dtype, device=device)
            h_ev = ContinuousThreatODE.interpolate_states(t_grid, h_traj, query_t)
            mu_ev = self._baseline_from_states(class_key, h_ev)
        else:
            mu_ev = None

        delta = self._decay_vector(class_key, dtype=dtype, device=device)
        if self.is_sparse_mode:
            needed_sources = {sk for tk, sk in events_idx if tk < t1}
            sparse_data = self._build_sparse_excitation_data(class_key, imp_graph, needed_sources)
            alpha_mat = None
        else:
            alpha_mat = self.build_excitation_matrix(class_key, imp_graph)
            sparse_data = None

        # Strictly out-of-place causal intensity recursion over sorted events in [0, t_end).
        exc_state = torch.zeros(self.num_nodes, dtype=dtype, device=device)
        prev_t: float | None = None
        log_lam_terms: list[torch.Tensor] = []
        in_win_ptr = 0

        for tk, sk in events_idx:
            if tk >= t1:
                break
            if prev_t is not None:
                dt = tk - prev_t
                exc_state = exc_state * torch.exp(-delta * dt)
            if tk >= t0:
                assert mu_ev is not None
                lam_k = mu_ev[in_win_ptr, sk] + exc_state[sk]
                log_lam_terms.append(torch.log(lam_k.clamp(min=1e-8)))
                in_win_ptr += 1

            if alpha_mat is not None:
                exc_state = exc_state + alpha_mat[:, sk]
            else:
                assert sparse_data is not None
                exc_state = exc_state + self._sparse_alpha_col(
                    sk, sparse_data, dtype=dtype, device=device
                )
            prev_t = tk

        if log_lam_terms:
            sum_log_lambda = torch.stack(log_lam_terms, dim=0).sum()
        else:
            sum_log_lambda = torch.zeros((), dtype=dtype, device=device)

        int_exc = self.compute_excitation_integral(class_key, imp_graph, events_idx, t0, t1)
        class_ll = sum_log_lambda - int_baseline - int_exc
        if not self.model_config.class_conditioned and len(self.drone_classes) > 1 and n_in_window > 0:
            class_ll = class_ll - float(n_in_window) * math.log(float(len(self.drone_classes)))
        return class_ll, n_in_window

    def log_likelihood(
        self,
        x: torch.Tensor,
        events: Sequence[EventRecord],
        t_start: float,
        t_end: float,
    ) -> torch.Tensor:
        """Compute exact joint continuous-time Hawkes log-likelihood over ``[t_start, t_end)``."""
        grouped = self._group_events(events, max_time=float(t_end), inclusive_end=False)
        ll_terms: list[torch.Tensor] = []
        for ck in self.class_keys:
            class_ll, _ = self._class_log_likelihood(ck, x, grouped[ck], t_start, t_end)
            ll_terms.append(class_ll)
        return torch.stack(ll_terms, dim=0).sum()

    def loss_and_metrics(
        self,
        x: torch.Tensor,
        events: Sequence[EventRecord],
        t_start: float,
        t_end: float,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Return regularized negative log-likelihood loss and scalar monitoring metrics."""
        grouped = self._group_events(events, max_time=float(t_end), inclusive_end=False)
        ll_terms: list[torch.Tensor] = []
        total_events = 0
        for ck in self.class_keys:
            class_ll, n_ev = self._class_log_likelihood(ck, x, grouped[ck], t_start, t_end)
            ll_terms.append(class_ll)
            total_events += n_ev

        total_ll = torch.stack(ll_terms, dim=0).sum()
        denom = float(max(1, total_events))
        loss = -total_ll / denom

        l1_val = 0.0
        if self.model_config.l1_lambda > 0.0:
            l1 = self.impedance_builder.l1_penalty().to(dtype=x.dtype, device=x.device)
            loss = loss + float(self.model_config.l1_lambda) * l1
            l1_val = float(l1.detach().item())

        metrics = {
            "log_likelihood": float(total_ll.detach().item()),
            "l1_penalty": l1_val,
            "loss": float(loss.detach().item()),
            "n_events": float(total_events),
        }
        return loss, metrics

    def forecast_intensity(
        self,
        x: torch.Tensor,
        history_events: Sequence[EventRecord],
        t_now: float,
        delta_t: float,
    ) -> dict[DroneClass, torch.Tensor]:
        """Forecast strictly positive node intensity ``(N,)`` per ``DroneClass`` at ``t_now + delta_t``."""
        t_cur = float(t_now)
        dt_horizon = float(delta_t)
        if dt_horizon < 0.0:
            raise ValueError(f"delta_t must be >= 0, got {dt_horizon}")
        t_target = t_cur + dt_horizon

        grouped = self._group_events(history_events, max_time=t_cur, inclusive_end=True)
        dtype = x.dtype
        device = x.device
        per_key_intensity: dict[str, torch.Tensor] = {}

        for ck in self.class_keys:
            profile = self._key_to_profile[ck]
            imp_graph = self.impedance_builder(profile, class_key=ck)
            h_spatial = self.encoders[ck](x, imp_graph)
            h0 = self.h0_params[ck].to(dtype=dtype, device=device)

            _t_grid, h_traj = self.odes[ck].integrate_grid(h0, h_spatial, 0.0, t_target)
            mu_end = self._baseline_from_states(ck, h_traj[-1])
            delta = self._decay_vector(ck, dtype=dtype, device=device)

            ev_list = grouped[ck]
            exc_end = torch.zeros(self.num_nodes, dtype=dtype, device=device)
            if ev_list:
                if not self.is_sparse_mode:
                    alpha_mat = self.build_excitation_matrix(ck, imp_graph)
                    ev_t = torch.tensor([tk for tk, _ in ev_list], dtype=dtype, device=device)
                    ev_s = torch.tensor([sk for _, sk in ev_list], dtype=torch.long, device=device)
                    dt_elapsed = (t_target - ev_t).unsqueeze(0)
                    decay_mat = torch.exp(-delta.unsqueeze(1) * dt_elapsed)
                    exc_end = (alpha_mat[:, ev_s] * decay_mat).sum(dim=1)
                else:
                    needed_sources = {sk for _, sk in ev_list}
                    sparse_data = self._build_sparse_excitation_data(ck, imp_graph, needed_sources)
                    for tk, sk in ev_list:
                        col = self._sparse_alpha_col(sk, sparse_data, dtype=dtype, device=device)
                        exc_end = exc_end + col * torch.exp(-delta * (t_target - tk))

            per_key_intensity[ck] = (mu_end + exc_end).clamp(min=1e-8)

        if self.model_config.class_conditioned:
            return {dc: per_key_intensity[dc.value] for dc in self.drone_classes}
        n_classes = float(max(1, len(self.drone_classes)))
        pooled = per_key_intensity["global"] / n_classes
        return {dc: pooled for dc in self.drone_classes}

    def sparse_memory_bytes(self) -> int:
        """Report total sparse graph and adaptive-edge byte footprint across all modeled classes."""
        total = 0
        with torch.no_grad():
            for ck in self.class_keys:
                profile = self._key_to_profile[ck]
                imp_graph = self.impedance_builder(profile, class_key=ck)
                total += int(imp_graph.sparse_memory_bytes())
                total += int(self.encoders[ck].sparse_memory_bytes())
        return total

    def get_learned_physical_scales(self) -> dict[str, dict[str, float]]:
        """Return learned effective impedance scaling coefficients per class key."""
        return self.impedance_builder.get_learned_physical_scales()


class HawkesTrainer:
    """Stable Adam trainer with finite-loss/gradient gating and gradient norm clipping."""

    def __init__(self, model: SpatioTemporalHawkesModel, config: ModelConfig) -> None:
        self.model = model
        self.config = config

    def fit(
        self,
        x: torch.Tensor,
        events: Sequence[EventRecord],
        t_start: float,
        t_end: float,
    ) -> TrainingDiagnostics:
        params = [p for p in self.model.parameters() if p.requires_grad]
        optimizer = torch.optim.Adam(params, lr=float(self.config.lr))

        loss_history: list[float] = []
        nan_count = 0
        max_grad_norm = 0.0
        final_loss = float("nan")
        train_ll = float("nan")

        for _epoch in range(int(self.config.epochs)):
            self.model.train()
            optimizer.zero_grad(set_to_none=True)
            loss, metrics = self.model.loss_and_metrics(x, events, t_start, t_end)
            if not torch.isfinite(loss):
                nan_count += 1
                continue

            loss.backward()
            grads_finite = True
            for p in params:
                if p.grad is not None and not torch.isfinite(p.grad).all():
                    grads_finite = False
                    break
            if not grads_finite:
                nan_count += 1
                optimizer.zero_grad(set_to_none=True)
                continue

            grad_norm = torch.nn.utils.clip_grad_norm_(
                params,
                float(self.config.grad_clip_norm),
            )
            grad_norm_val = (
                float(grad_norm.item()) if torch.is_tensor(grad_norm) else float(grad_norm)
            )
            if not math.isfinite(grad_norm_val):
                nan_count += 1
                optimizer.zero_grad(set_to_none=True)
                continue

            max_grad_norm = max(max_grad_norm, grad_norm_val)
            optimizer.step()
            final_loss = float(loss.detach().item())
            train_ll = float(metrics["log_likelihood"])
            loss_history.append(final_loss)

        if loss_history:
            self.model.eval()
            with torch.no_grad():
                eval_ll = self.model.log_likelihood(x, events, t_start, t_end)
                if torch.isfinite(eval_ll):
                    train_ll = float(eval_ll.item())

        return TrainingDiagnostics(
            final_loss=final_loss,
            train_ll=train_ll,
            nan_count=nan_count,
            max_grad_norm=max_grad_norm,
            sparse_memory_bytes=self.model.sparse_memory_bytes(),
            loss_history=loss_history,
        )
