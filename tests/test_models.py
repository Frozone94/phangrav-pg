"""Tests for spatial encoders, Lipschitz Neural ODE, and spatio-temporal Hawkes model."""

from __future__ import annotations

import torch

from phangrav.adapters.schemas import DroneClass, ScenarioBundle
from phangrav.config import FeatureFlags, ModelConfig
from phangrav.geo.features import FeatureEncoder
from phangrav.geo.h3_grid import HexGrid
from phangrav.geo.impedance import PARAM_NAMES, TacticalImpedanceBuilder
from phangrav.models.hawkes import (
    HawkesTrainer,
    SpatioTemporalHawkesModel,
    TrainingDiagnostics,
)
from phangrav.models.ode import (
    ContinuousThreatODE,
    LipschitzLinear,
    LipschitzODEFunc,
)
from phangrav.models.spatial import (
    AdaptiveAdjacencyLayer,
    AsymmetricDiffusionConv,
    HybridSpatialEncoder,
)


def _encode_features(
    grid: HexGrid,
    scenario: ScenarioBundle,
    flags: FeatureFlags,
) -> torch.Tensor:
    x, _, _ = FeatureEncoder().encode(
        grid, scenario.static_layer, scenario.weather_grid, flags
    )
    return x


def test_asymmetric_diffusion_conv_exact_dense_parity() -> None:
    torch.manual_seed(0)
    a_tilde = torch.tensor(
        [
            [0.0, 0.85, 0.15, 0.0],
            [0.20, 0.0, 0.50, 0.30],
            [0.0, 0.10, 0.0, 0.90],
            [0.65, 0.0, 0.35, 0.0],
        ],
        dtype=torch.float32,
    )
    rows, cols = torch.nonzero(a_tilde > 0.0, as_tuple=True)
    edge_index = torch.stack([rows, cols], dim=0)
    edge_weight = a_tilde[rows, cols]
    x = torch.randn(4, 5)

    conv = AsymmetricDiffusionConv()
    out = conv(x, edge_index, edge_weight)
    expected = a_tilde @ x
    wrong_transposed = a_tilde.t() @ x

    assert torch.allclose(out, expected, atol=1e-6)
    assert not torch.allclose(out, wrong_transposed, atol=1e-3)

    # Empty graph yields zeros cleanly.
    empty_out = conv(x, torch.empty((2, 0), dtype=torch.long), torch.empty((0,)))
    assert torch.equal(empty_out, torch.zeros_like(x))


def test_adaptive_adjacency_dense_and_sparse_topk_modes() -> None:
    torch.manual_seed(1)
    dense_layer = AdaptiveAdjacencyLayer(
        num_nodes=12, embed_dim=6, sparse_topk_threshold=256, sparse_topk=4
    )
    assert dense_layer.is_sparse_mode is False
    a_apt = dense_layer.dense_matrix()
    assert a_apt.shape == (12, 12)
    assert torch.all(a_apt >= 0.0)
    assert torch.allclose(a_apt.sum(dim=-1), torch.ones(12), atol=1e-6)

    x_small = torch.randn(12, 5, requires_grad=True)
    out_small = dense_layer(x_small)
    assert torch.allclose(out_small, a_apt @ x_small, atol=1e-6)
    out_small.sum().backward()
    assert dense_layer.E1.grad is not None and torch.all(torch.isfinite(dense_layer.E1.grad))
    assert dense_layer.E2.grad is not None and torch.all(torch.isfinite(dense_layer.E2.grad))

    # Sparse top-k mode (> threshold).
    sparse_layer = AdaptiveAdjacencyLayer(
        num_nodes=300, embed_dim=8, sparse_topk_threshold=256, sparse_topk=16
    )
    assert sparse_layer.is_sparse_mode is True
    try:
        sparse_layer.dense_matrix()
        raise AssertionError("Expected RuntimeError from dense_matrix() in sparse mode")
    except RuntimeError:
        pass

    e_idx, e_w = sparse_layer.sparse_edges()
    assert e_idx.shape == (2, 300 * 16)
    assert e_w.shape == (300 * 16,)
    assert torch.all(e_w >= 0.0)
    row_sums = torch.zeros(300, dtype=e_w.dtype).scatter_add(0, e_idx[0], e_w)
    assert torch.allclose(row_sums, torch.ones(300), atol=1e-5)
    assert sparse_layer.sparse_memory_bytes() < 300 * 300 * 4

    x_big = torch.randn(300, 4, requires_grad=True)
    out_big = sparse_layer(x_big)
    assert out_big.shape == (300, 4)
    assert torch.all(torch.isfinite(out_big))
    out_big.sum().backward()
    assert x_big.grad is not None and torch.all(torch.isfinite(x_big.grad))
    assert sparse_layer.E1.grad is not None and torch.all(torch.isfinite(sparse_layer.E1.grad))
    assert sparse_layer.E2.grad is not None and torch.all(torch.isfinite(sparse_layer.E2.grad))


def test_hybrid_spatial_encoder_physics_only_and_hybrid_gradients(
    small_grid: HexGrid,
    small_scenario: ScenarioBundle,
    default_flags: FeatureFlags,
) -> None:
    torch.manual_seed(2)
    x = _encode_features(small_grid, small_scenario, default_flags)
    builder = TacticalImpedanceBuilder(
        small_grid,
        small_scenario.static_layer,
        small_scenario.weather_grid,
        default_flags,
        ModelConfig(),
    )
    fpv = small_scenario.drone_profiles[DroneClass.FPV_QUADCOPTER]
    imp_graph = builder(fpv)

    phys_enc = HybridSpatialEncoder(
        in_features=x.shape[1],
        hidden_dim=8,
        num_nodes=small_grid.num_nodes,
        embed_dim=4,
        physics_only=True,
    )
    assert phys_enc.gamma.item() == 1.0
    assert phys_enc.gamma_logit is None
    assert all(not p.requires_grad for p in phys_enc.adaptive.parameters())
    out_phys = phys_enc(x, imp_graph)
    expected_phys = AsymmetricDiffusionConv()(
        phys_enc.theta_proj(x), imp_graph.edge_index, imp_graph.random_walk_weights
    )
    assert torch.allclose(out_phys, expected_phys, atol=1e-6)

    hyb_enc = HybridSpatialEncoder(
        in_features=x.shape[1],
        hidden_dim=8,
        num_nodes=small_grid.num_nodes,
        embed_dim=4,
        physics_only=False,
    )
    g_val = float(hyb_enc.gamma.item())
    assert 0.0 < g_val < 1.0
    out_hyb = hyb_enc(x, imp_graph)
    assert torch.all(torch.isfinite(out_hyb))
    (out_hyb.pow(2).sum()).backward()

    for param in (
        hyb_enc.adaptive.E1,
        hyb_enc.adaptive.E2,
        hyb_enc.gamma_logit,
        hyb_enc.theta_proj.weight,
    ):
        assert param is not None
        assert param.grad is not None
        assert torch.all(torch.isfinite(param.grad))


def test_lipschitz_linear_and_ode_func_bounds() -> None:
    torch.manual_seed(3)
    max_norm = 0.85
    layer = LipschitzLinear(in_features=12, out_features=10, max_norm=max_norm, n_power_iterations=8)
    with torch.no_grad():
        layer.weight.mul_(10.0)
    layer.eval()
    w_eff = layer.effective_weight()
    spec_norm = float(torch.linalg.matrix_norm(w_eff, ord=2).item())
    assert spec_norm <= max_norm + 1e-3

    # Multi-call autograd stability (mimicking multi-stage RK4).
    layer.train()
    x = torch.randn(6, 12, requires_grad=True)
    y = layer(x) + layer(x * 0.5)
    y.sum().backward()
    assert layer.weight.grad is not None and torch.all(torch.isfinite(layer.weight.grad))

    # ODEFunc requires spatial context.
    func = LipschitzODEFunc(hidden_dim=8, lipschitz_scale=0.9)
    h1 = torch.randn(5, 8)
    t_val = torch.tensor(6.5)
    try:
        func(t_val, h1)
        raise AssertionError("Expected RuntimeError when spatial context is unset")
    except RuntimeError:
        pass

    func.set_spatial_context(torch.randn(5, 8))
    func.eval()
    decay_max = float(torch.nn.functional.softplus(func.decay_raw).max().item())
    theoretical_bound = func.lipschitz_scale + decay_max

    max_ratio = 0.0
    for _ in range(12):
        ha = torch.randn(5, 8)
        hb = ha + 0.1 * torch.randn(5, 8)
        diff_in = float(torch.linalg.norm(ha - hb).item())
        diff_out = float(torch.linalg.norm(func(t_val, ha) - func(t_val, hb)).item())
        ratio = diff_out / max(diff_in, 1e-12)
        assert torch.isfinite(torch.tensor(ratio))
        max_ratio = max(max_ratio, ratio)

    assert max_ratio <= theoretical_bound + 0.05


def test_continuous_threat_ode_rk4_and_interpolation_gradients() -> None:
    torch.manual_seed(4)
    ode = ContinuousThreatODE(hidden_dim=6, lipschitz_scale=0.9, step_size=1.0)
    h0 = torch.randn(7, 6, requires_grad=True)
    h_spatial = torch.randn(7, 6, requires_grad=True)

    t_grid, h_traj = ode.integrate_grid(h0, h_spatial, t_start=0.0, t_end=4.0)
    assert t_grid.shape == (5,)
    assert h_traj.shape == (5, 7, 6)
    assert torch.all(torch.isfinite(h_traj))

    at_knots = ContinuousThreatODE.interpolate_states(t_grid, h_traj, t_grid)
    assert torch.allclose(at_knots, h_traj, atol=1e-5)

    query = torch.tensor([0.5, 1.75, 3.25], dtype=torch.float32)
    h_interp = ContinuousThreatODE.interpolate_states(t_grid, h_traj, query)
    assert h_interp.shape == (3, 7, 6)
    assert torch.allclose(h_interp[0], 0.5 * (h_traj[0] + h_traj[1]), atol=1e-5)

    h_interp.pow(2).sum().backward()
    for p in [h0, h_spatial, *ode.parameters()]:
        assert p.grad is not None and torch.all(torch.isfinite(p.grad))


def _numerical_excitation_integral(
    model: SpatioTemporalHawkesModel,
    class_key: str,
    imp_graph,
    events_idx: list[tuple[float, int]],
    t_start: float,
    t_end: float,
    n_points: int = 2000,
) -> float:
    with torch.no_grad():
        alpha_mat = model.build_excitation_matrix(class_key, imp_graph).double()
        delta = model._decay_vector(class_key, dtype=torch.float64, device=alpha_mat.device)
        total = 0.0
        for tk, sk in events_idx:
            if tk >= t_end:
                continue
            a_k = max(float(tk), float(t_start))
            if t_end <= a_k:
                continue
            t_quad = torch.linspace(a_k, float(t_end), steps=n_points, dtype=torch.float64)
            # Evaluate sum_i alpha_mat[i, sk] * exp(-delta_i * (t - tk)) on [a_k, t_end].
            dt = (t_quad - float(tk)).unsqueeze(0)  # (1, Q)
            kernel = alpha_mat[:, sk].unsqueeze(1) * torch.exp(-delta.unsqueeze(1) * dt)
            total += float(torch.trapezoid(kernel.sum(dim=0), t_quad).item())
        return total


def test_hawkes_exact_excitation_integral_matches_quadrature_with_and_without_burnin(
    small_grid: HexGrid,
    small_scenario: ScenarioBundle,
    default_flags: FeatureFlags,
    fast_model_config: ModelConfig,
) -> None:
    torch.manual_seed(5)
    x = _encode_features(small_grid, small_scenario, default_flags)
    model = SpatioTemporalHawkesModel(
        grid=small_grid,
        static_layer=small_scenario.static_layer,
        weather_grid=small_scenario.weather_grid,
        drone_profiles=small_scenario.drone_profiles,
        feature_flags=default_flags,
        model_config=fast_model_config,
        in_features=x.shape[1],
    )
    ck = DroneClass.FPV_QUADCOPTER.value
    profile = small_scenario.drone_profiles[DroneClass.FPV_QUADCOPTER]
    imp_graph = model.impedance_builder(profile, class_key=ck)

    # Case 1: without burn-in (plus an event past t_end that must be ignored).
    events_no_burnin = [(5.2, 0), (6.7, 3), (8.4, 7), (12.0, 2)]
    closed_no_burnin = float(
        model.compute_excitation_integral(ck, imp_graph, events_no_burnin, 5.0, 10.0).item()
    )
    quad_no_burnin = _numerical_excitation_integral(
        model, ck, imp_graph, events_no_burnin, 5.0, 10.0, n_points=2000
    )
    assert abs(closed_no_burnin - quad_no_burnin) < 1e-4

    # Case 2: WITH burn-in events strictly before t_start (t_k < t_start).
    events_with_burnin = [(1.1, 1), (3.8, 4), (5.5, 2), (9.2, 6), (11.5, 0)]
    closed_burnin = float(
        model.compute_excitation_integral(ck, imp_graph, events_with_burnin, 5.0, 10.0).item()
    )
    quad_burnin = _numerical_excitation_integral(
        model, ck, imp_graph, events_with_burnin, 5.0, 10.0, n_points=2000
    )
    assert abs(closed_burnin - quad_burnin) < 1e-4


def test_hawkes_log_likelihood_gradients_trainer_and_forecast(
    small_grid: HexGrid,
    small_scenario: ScenarioBundle,
    default_flags: FeatureFlags,
) -> None:
    torch.manual_seed(6)
    x = _encode_features(small_grid, small_scenario, default_flags)
    cfg = ModelConfig(
        hidden_dim=8,
        embed_dim=4,
        rk4_step_size=4.0,
        epochs=12,
        lr=3e-2,
        grad_clip_norm=5.0,
        seed=6,
    )
    model = SpatioTemporalHawkesModel(
        grid=small_grid,
        static_layer=small_scenario.static_layer,
        weather_grid=small_scenario.weather_grid,
        drone_profiles=small_scenario.drone_profiles,
        feature_flags=default_flags,
        model_config=cfg,
        in_features=x.shape[1],
    )
    t_end = 0.7 * small_scenario.time_horizon_hours
    ll = model.log_likelihood(x, small_scenario.events, t_start=0.0, t_end=t_end)
    assert torch.isfinite(ll)
    (-ll).backward()

    for ck in model.class_keys:
        assert model.impedance_builder.scale_params[ck].grad is not None
        assert model.encoders[ck].theta_proj.weight.grad is not None
        assert model.encoders[ck].adaptive.E1.grad is not None
        assert model.encoders[ck].adaptive.E2.grad is not None
        assert model.encoders[ck].gamma_logit is not None
        assert model.encoders[ck].gamma_logit.grad is not None
        assert model.odes[ck].func.net1.weight.grad is not None
        assert model.odes[ck].func.net2.weight.grad is not None
        assert model.alpha_self_raw[ck].grad is not None
        assert model.alpha_diff_raw[ck].grad is not None
        assert model.delta_raw[ck].grad is not None

    for param in model.parameters():
        if param.grad is not None:
            assert torch.all(torch.isfinite(param.grad))

    trainer = HawkesTrainer(model, cfg)
    diag = trainer.fit(x, small_scenario.events, t_start=0.0, t_end=t_end)
    assert isinstance(diag, TrainingDiagnostics)
    assert diag.nan_count == 0
    assert torch.isfinite(torch.tensor(diag.max_grad_norm))
    assert len(diag.loss_history) == cfg.epochs
    assert diag.loss_history[-1] < diag.loss_history[0]

    forecasts = model.forecast_intensity(
        x,
        small_scenario.events,
        t_now=small_scenario.time_horizon_hours,
        delta_t=2.0,
    )
    assert set(forecasts.keys()) == set(small_scenario.drone_profiles.keys())
    for vec in forecasts.values():
        assert vec.shape == (small_grid.num_nodes,)
        assert torch.all(torch.isfinite(vec))
        assert torch.all(vec > 0.0)


def test_hawkes_l1_regularization_shrinks_optional_physical_scales(
    small_grid: HexGrid,
    small_scenario: ScenarioBundle,
    default_flags: FeatureFlags,
) -> None:
    x = _encode_features(small_grid, small_scenario, default_flags)
    t_end = 0.7 * small_scenario.time_horizon_hours
    opt_names = PARAM_NAMES[2:]

    def _train_and_mean_abs_opt(l1_lambda: float) -> float:
        torch.manual_seed(17)
        cfg = ModelConfig(
            hidden_dim=8,
            embed_dim=4,
            rk4_step_size=4.0,
            epochs=20,
            lr=3e-2,
            l1_lambda=l1_lambda,
            seed=17,
        )
        model = SpatioTemporalHawkesModel(
            grid=small_grid,
            static_layer=small_scenario.static_layer,
            weather_grid=small_scenario.weather_grid,
            drone_profiles=small_scenario.drone_profiles,
            feature_flags=default_flags,
            model_config=cfg,
            in_features=x.shape[1],
        )
        HawkesTrainer(model, cfg).fit(x, small_scenario.events, t_start=0.0, t_end=t_end)
        scales = model.get_learned_physical_scales()
        vals = [abs(scales[ck][name]) for ck in scales for name in opt_names]
        return sum(vals) / len(vals)

    mean_abs_no_l1 = _train_and_mean_abs_opt(0.0)
    mean_abs_with_l1 = _train_and_mean_abs_opt(0.2)
    assert mean_abs_with_l1 < mean_abs_no_l1


def test_hawkes_global_unconditioned_mode_shares_parameters(
    small_grid: HexGrid,
    small_scenario: ScenarioBundle,
    default_flags: FeatureFlags,
    fast_model_config: ModelConfig,
) -> None:
    torch.manual_seed(9)
    x = _encode_features(small_grid, small_scenario, default_flags)
    cfg = fast_model_config.model_copy(update={"class_conditioned": False, "rk4_step_size": 4.0})
    model = SpatioTemporalHawkesModel(
        grid=small_grid,
        static_layer=small_scenario.static_layer,
        weather_grid=small_scenario.weather_grid,
        drone_profiles=small_scenario.drone_profiles,
        feature_flags=default_flags,
        model_config=cfg,
        in_features=x.shape[1],
    )
    assert model.class_keys == ["global"]
    ll = model.log_likelihood(
        x, small_scenario.events, t_start=0.0, t_end=0.7 * small_scenario.time_horizon_hours
    )
    assert torch.isfinite(ll)

    forecasts = model.forecast_intensity(
        x, small_scenario.events, t_now=small_scenario.time_horizon_hours, delta_t=2.0
    )
    assert set(forecasts.keys()) == set(small_scenario.drone_profiles.keys())
    vecs = list(forecasts.values())
    assert torch.all(vecs[0] > 0.0)
    assert torch.allclose(vecs[0], vecs[1])
