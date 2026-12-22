"""Phase 4a: Lipschitz-constrained continuous-time Neural ODE latent dynamics."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchdiffeq import odeint

from phangrav.geo.features import cyclical_time_encoding


class LipschitzLinear(nn.Module):
    """Linear layer with spectral-norm constraint safe for multi-stage ``odeint`` autograd.

    Power iteration uses detached local vectors and rebinds the ``u`` buffer reference
    rather than mutating buffer storage in-place, preventing autograd version-counter
    errors across RK4 stages.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        max_norm: float = 1.0,
        bias: bool = True,
        n_power_iterations: int = 3,
    ) -> None:
        super().__init__()
        if max_norm <= 0.0:
            raise ValueError(f"max_norm must be > 0, got {max_norm}")

        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.max_norm = float(max_norm)
        self.n_power_iterations = max(1, int(n_power_iterations))

        self.weight = nn.Parameter(torch.empty(self.out_features, self.in_features))
        if bias:
            self.bias: nn.Parameter | None = nn.Parameter(torch.zeros(self.out_features))
        else:
            self.register_parameter("bias", None)
        nn.init.orthogonal_(self.weight, gain=min(0.8, self.max_norm))

        u_init = F.normalize(torch.randn(self.out_features), dim=0, eps=1e-12)
        self.register_buffer("u", u_init)

    def effective_weight(self) -> torch.Tensor:
        """Return spectral-norm-constrained weight matrix satisfying ``||W_eff||_2 <= max_norm``."""
        with torch.no_grad():
            w_det = self.weight.detach()
            u_vec = self.u.detach().to(dtype=w_det.dtype, device=w_det.device)
            iters = self.n_power_iterations if self.training else max(6, self.n_power_iterations)
            for _ in range(iters):
                v_vec = F.normalize(w_det.t() @ u_vec, dim=0, eps=1e-12)
                u_vec = F.normalize(w_det @ v_vec, dim=0, eps=1e-12)
            # Rebind buffer rather than copying in-place so saved RK4 tensors stay valid.
            self._buffers["u"] = u_vec

        sigma = torch.abs(u_vec @ (self.weight @ v_vec)).clamp(min=1e-6)
        scale = torch.clamp(self.max_norm / sigma, max=1.0)
        return self.weight * scale

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.effective_weight(), self.bias)


class LipschitzODEFunc(nn.Module):
    """Autonomous-in-context dissipative vector field ``dh/dt = f(h, h_spatial, tau(theta))``."""

    def __init__(self, hidden_dim: int, lipschitz_scale: float = 0.9) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.lipschitz_scale = float(lipschitz_scale)
        in_dim = 2 * self.hidden_dim + 2
        self.net1 = LipschitzLinear(in_dim, self.hidden_dim, max_norm=1.0)
        self.net2 = LipschitzLinear(self.hidden_dim, self.hidden_dim, max_norm=1.0)
        self.decay_raw = nn.Parameter(torch.full((self.hidden_dim,), -1.5))
        self._h_spatial: torch.Tensor | None = None

    def set_spatial_context(self, h_spatial: torch.Tensor) -> None:
        """Bind static/current spatial embedding ``h_spatial`` of shape ``(N, hidden_dim)``."""
        self._h_spatial = h_spatial

    def forward(self, t: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        if self._h_spatial is None:
            raise RuntimeError(
                "set_spatial_context() must be called before integrating LipschitzODEFunc."
            )
        # Reserve theta strictly for hour-of-day in [0, 24).
        theta = torch.remainder(t, 24.0)
        tau_sin, tau_cos = cyclical_time_encoding(theta)
        if not torch.is_tensor(tau_sin):
            tau_sin = torch.tensor(float(tau_sin), dtype=h.dtype, device=h.device)
        else:
            tau_sin = tau_sin.to(dtype=h.dtype, device=h.device)
        if not torch.is_tensor(tau_cos):
            tau_cos = torch.tensor(float(tau_cos), dtype=h.dtype, device=h.device)
        else:
            tau_cos = tau_cos.to(dtype=h.dtype, device=h.device)

        n_nodes = h.size(0)
        sin_col = tau_sin.reshape(1, 1).expand(n_nodes, 1)
        cos_col = tau_cos.reshape(1, 1).expand(n_nodes, 1)

        z = torch.cat([h, self._h_spatial, sin_col, cos_col], dim=-1)
        driven = self.lipschitz_scale * torch.tanh(self.net2(torch.tanh(self.net1(z))))
        decay = F.softplus(self.decay_raw).to(dtype=h.dtype, device=h.device)
        return driven - decay * h


class ContinuousThreatODE(nn.Module):
    """Fixed-step RK4 Neural ODE integrator with differentiable continuous-time interpolation."""

    def __init__(
        self,
        hidden_dim: int,
        lipschitz_scale: float = 0.9,
        step_size: float = 1.0,
    ) -> None:
        super().__init__()
        if step_size <= 0.0:
            raise ValueError(f"step_size must be > 0, got {step_size}")
        self.hidden_dim = int(hidden_dim)
        self.lipschitz_scale = float(lipschitz_scale)
        self.step_size = float(step_size)
        self.func = LipschitzODEFunc(
            hidden_dim=self.hidden_dim,
            lipschitz_scale=self.lipschitz_scale,
        )

    def integrate_grid(
        self,
        h0: torch.Tensor,
        h_spatial: torch.Tensor,
        t_start: float,
        t_end: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Integrate latent state trajectory over ``[t_start, t_end]`` using fixed-step RK4."""
        t0 = float(t_start)
        t1 = float(t_end)
        if t1 < t0:
            raise ValueError(f"t_end ({t1}) must be >= t_start ({t0})")
        if t1 == t0:
            t_grid = torch.tensor([t0], dtype=h0.dtype, device=h0.device)
            return t_grid, h0.unsqueeze(0)

        span = t1 - t0
        n_intervals = max(1, int(math.ceil(span / self.step_size)))
        dt_step = span / float(n_intervals)
        t_grid = torch.linspace(
            t0,
            t1,
            steps=n_intervals + 1,
            dtype=h0.dtype,
            device=h0.device,
        )
        self.func.set_spatial_context(h_spatial)
        h_traj = odeint(
            self.func,
            h0,
            t_grid,
            method="rk4",
            options={"step_size": float(dt_step)},
        )
        return t_grid, h_traj

    @staticmethod
    def interpolate_states(
        t_grid: torch.Tensor,
        h_traj: torch.Tensor,
        query_times: torch.Tensor,
    ) -> torch.Tensor:
        """Differentiable linear interpolation returning shape ``(K, N, hidden_dim)``."""
        if query_times.numel() == 0:
            return h_traj.new_empty((0, h_traj.size(1), h_traj.size(2)))
        q = query_times.reshape(-1).to(dtype=t_grid.dtype, device=t_grid.device)
        if t_grid.numel() == 1:
            return h_traj[0:1].expand(q.numel(), -1, -1)

        q_clamped = q.clamp(min=t_grid[0], max=t_grid[-1])
        idx_hi = torch.searchsorted(t_grid, q_clamped, right=False).clamp(
            min=1,
            max=t_grid.numel() - 1,
        )
        idx_lo = idx_hi - 1
        t_lo = t_grid[idx_lo]
        t_hi = t_grid[idx_hi]
        weight = ((q_clamped - t_lo) / (t_hi - t_lo).clamp(min=1e-12)).view(-1, 1, 1)
        return (1.0 - weight) * h_traj[idx_lo] + weight * h_traj[idx_hi]
