"""Phase 3: Asymmetric physics-guided diffusion and sparse adaptive spatial encoding."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import MessagePassing

from phangrav.geo.impedance import ImpedanceGraph


class AsymmetricDiffusionConv(MessagePassing):
    """Directed random-walk diffusion layer computing ``out_i = sum_j A_tilde[i, j] * x_j``.

    ``ImpedanceGraph.edge_index`` stores edges in ``(row=i, col=j)`` convention where
    ``edge_weight`` holds ``A_tilde[i, j]``. Because PyG's ``flow="source_to_target"``
    aggregates from ``edge_index[0]`` into ``edge_index[1]``, edges are flipped internally
    to ``[col=j, row=i]`` before propagation so source ``j`` sends ``A_tilde[i, j] * x_j``
    to target ``i``.
    """

    def __init__(self) -> None:
        super().__init__(aggr="add", flow="source_to_target")

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_weight: torch.Tensor,
    ) -> torch.Tensor:
        if edge_index.numel() == 0:
            return torch.zeros_like(x)
        # Flip (row=i, col=j) -> (src=j, dst=i) so A_tilde[i, j] weights x_j into node i.
        msg_edge_index = torch.stack([edge_index[1], edge_index[0]], dim=0)
        n_nodes = x.size(0)
        return self.propagate(
            msg_edge_index,
            x=x,
            edge_weight=edge_weight,
            size=(n_nodes, n_nodes),
        )

    def message(self, x_j: torch.Tensor, edge_weight: torch.Tensor) -> torch.Tensor:
        return edge_weight.unsqueeze(-1) * x_j


class AdaptiveAdjacencyLayer(nn.Module):
    """Learnable non-local adaptive adjacency ``A_apt = softmax(ReLU(E1 @ E2^T))``.

    Switches automatically to chunked row-wise top-``k`` sparse mode when
    ``num_nodes > sparse_topk_threshold`` so peak memory stays ``O(chunk * N)``
    transient and ``O(N * k)`` stored without ever materializing a dense ``(N, N)`` matrix.
    """

    def __init__(
        self,
        num_nodes: int,
        embed_dim: int = 16,
        sparse_topk_threshold: int = 256,
        sparse_topk: int = 16,
        chunk_size: int = 64,
    ) -> None:
        super().__init__()
        if num_nodes < 1:
            raise ValueError(f"num_nodes must be >= 1, got {num_nodes}")
        if embed_dim < 1:
            raise ValueError(f"embed_dim must be >= 1, got {embed_dim}")
        if sparse_topk < 1:
            raise ValueError(f"sparse_topk must be >= 1, got {sparse_topk}")

        self.num_nodes = int(num_nodes)
        self.embed_dim = int(embed_dim)
        self.sparse_topk_threshold = int(sparse_topk_threshold)
        self.sparse_topk = min(int(sparse_topk), self.num_nodes)
        self.chunk_size = max(1, int(chunk_size))
        self.is_sparse_mode = self.num_nodes > self.sparse_topk_threshold

        self.E1 = nn.Parameter(torch.empty(self.num_nodes, self.embed_dim))
        self.E2 = nn.Parameter(torch.empty(self.num_nodes, self.embed_dim))
        nn.init.xavier_uniform_(self.E1, gain=0.5)
        nn.init.xavier_uniform_(self.E2, gain=0.5)
        self.conv = AsymmetricDiffusionConv()

    def dense_matrix(self) -> torch.Tensor:
        """Return dense ``(N, N)`` adaptive transition matrix (small graphs only)."""
        if self.is_sparse_mode:
            raise RuntimeError(
                "dense_matrix() is disabled in sparse mode "
                f"(num_nodes={self.num_nodes} > sparse_topk_threshold={self.sparse_topk_threshold}) "
                "to prevent O(N^2) allocation."
            )
        logits = F.relu(self.E1 @ self.E2.t())
        return F.softmax(logits, dim=-1)

    def sparse_edges(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Return adaptive edges ``(apt_edge_index (2, M), apt_edge_weight (M,))`` with ``row=i, col=j``."""
        dev = self.E1.device
        if not self.is_sparse_mode:
            a_apt = self.dense_matrix()
            n = self.num_nodes
            rows = torch.arange(n, device=dev, dtype=torch.long).unsqueeze(1).expand(n, n)
            cols = torch.arange(n, device=dev, dtype=torch.long).unsqueeze(0).expand(n, n)
            edge_index = torch.stack([rows.reshape(-1), cols.reshape(-1)], dim=0)
            return edge_index, a_apt.reshape(-1)

        n = self.num_nodes
        k = self.sparse_topk
        row_chunks: list[torch.Tensor] = []
        col_chunks: list[torch.Tensor] = []
        weight_chunks: list[torch.Tensor] = []

        e2_t = self.E2.t()
        for start in range(0, n, self.chunk_size):
            end = min(start + self.chunk_size, n)
            chunk_scores = F.relu(self.E1[start:end] @ e2_t)
            topk_vals, topk_cols = torch.topk(chunk_scores, k=k, dim=-1)
            topk_weights = F.softmax(topk_vals, dim=-1)
            row_ids = torch.arange(start, end, device=dev, dtype=torch.long).unsqueeze(1).expand(-1, k)
            row_chunks.append(row_ids.reshape(-1))
            col_chunks.append(topk_cols.reshape(-1))
            weight_chunks.append(topk_weights.reshape(-1))

        apt_edge_index = torch.stack([torch.cat(row_chunks, dim=0), torch.cat(col_chunks, dim=0)], dim=0)
        apt_edge_weight = torch.cat(weight_chunks, dim=0)
        return apt_edge_index, apt_edge_weight

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.is_sparse_mode:
            return self.dense_matrix() @ x
        edge_index, edge_weight = self.sparse_edges()
        return self.conv(x, edge_index, edge_weight)

    def sparse_memory_bytes(self) -> int:
        """Report byte footprint of node embeddings plus the stored adaptive edge representation."""
        elem_bytes = int(self.E1.element_size())
        emb_bytes = int((self.E1.numel() + self.E2.numel()) * elem_bytes)
        if self.is_sparse_mode:
            num_edges = self.num_nodes * self.sparse_topk
            edge_index_bytes = 2 * num_edges * 8  # int64
            edge_weight_bytes = num_edges * elem_bytes
            return emb_bytes + edge_index_bytes + edge_weight_bytes
        dense_bytes = self.num_nodes * self.num_nodes * elem_bytes
        return emb_bytes + dense_bytes


class HybridSpatialEncoder(nn.Module):
    """Hybrid spatial encoder computing ``H_spatial = (gamma * A_tilde + (1 - gamma) * A_apt) @ (X @ Theta)``."""

    def __init__(
        self,
        in_features: int,
        hidden_dim: int,
        num_nodes: int,
        embed_dim: int = 16,
        sparse_topk_threshold: int = 256,
        sparse_topk: int = 16,
        physics_only: bool = False,
    ) -> None:
        super().__init__()
        self.in_features = int(in_features)
        self.hidden_dim = int(hidden_dim)
        self.num_nodes = int(num_nodes)
        self.physics_only = bool(physics_only)

        # Projection matrix Theta from Report §5.2.
        self.theta_proj = nn.Linear(self.in_features, self.hidden_dim, bias=False)
        self.physics_conv = AsymmetricDiffusionConv()
        self.adaptive = AdaptiveAdjacencyLayer(
            num_nodes=self.num_nodes,
            embed_dim=embed_dim,
            sparse_topk_threshold=sparse_topk_threshold,
            sparse_topk=sparse_topk,
        )

        if self.physics_only:
            self.register_buffer("_fixed_gamma", torch.tensor(1.0))
            self.gamma_logit: nn.Parameter | None = None
            for param in self.adaptive.parameters():
                param.requires_grad_(False)
        else:
            self.gamma_logit = nn.Parameter(torch.tensor(0.5))

    @property
    def gamma(self) -> torch.Tensor:
        """Mixing coefficient weighting physical conductance ``A_tilde`` vs adaptive ``A_apt``."""
        if self.physics_only:
            return self._fixed_gamma
        assert self.gamma_logit is not None
        return torch.sigmoid(self.gamma_logit)

    def forward(self, x: torch.Tensor, imp_graph: ImpedanceGraph) -> torch.Tensor:
        proj = self.theta_proj(x)
        h_phys = self.physics_conv(proj, imp_graph.edge_index, imp_graph.random_walk_weights)
        if self.physics_only:
            return h_phys
        g = self.gamma.to(dtype=proj.dtype, device=proj.device)
        h_apt = self.adaptive(proj)
        return g * h_phys + (1.0 - g) * h_apt

    def combined_excitation_matrix(self, imp_graph: ImpedanceGraph) -> torch.Tensor:
        """Return dense combined transition matrix ``M = gamma * A_tilde + (1 - gamma) * A_apt``."""
        if self.adaptive.is_sparse_mode:
            raise RuntimeError(
                "combined_excitation_matrix() is disabled in sparse mode; "
                "use sparse_excitation_edges() instead."
            )
        n = imp_graph.num_nodes
        w = imp_graph.random_walk_weights
        if imp_graph.edge_index.numel() == 0:
            a_tilde = torch.zeros((n, n), dtype=w.dtype, device=w.device)
        else:
            flat_idx = imp_graph.edge_index[0] * n + imp_graph.edge_index[1]
            a_tilde = torch.zeros(n * n, dtype=w.dtype, device=w.device).scatter_add(
                0, flat_idx, w
            ).view(n, n)
        if self.physics_only:
            return a_tilde
        g = self.gamma.to(dtype=a_tilde.dtype, device=a_tilde.device)
        return g * a_tilde + (1.0 - g) * self.adaptive.dense_matrix()

    def sparse_excitation_edges(
        self,
        imp_graph: ImpedanceGraph,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return sparse edge representation ``(edge_index (2, E_tot), edge_weight (E_tot,))`` of ``M``."""
        if self.physics_only:
            return imp_graph.edge_index, imp_graph.random_walk_weights
        g = self.gamma.to(
            dtype=imp_graph.random_walk_weights.dtype,
            device=imp_graph.random_walk_weights.device,
        )
        apt_edge_index, apt_edge_weight = self.adaptive.sparse_edges()
        edge_index = torch.cat([imp_graph.edge_index, apt_edge_index], dim=1)
        edge_weight = torch.cat(
            [g * imp_graph.random_walk_weights, (1.0 - g) * apt_edge_weight],
            dim=0,
        )
        return edge_index, edge_weight

    def sparse_memory_bytes(self) -> int:
        """Report byte footprint of the encoder's adaptive adjacency storage."""
        if self.physics_only:
            return 0
        return self.adaptive.sparse_memory_bytes()
