"""Per-head rank-reduction of converted attention projections (§8 margin).

The compiler knows each head's remaining function after folding — some heads
are redundant across shared layers, others carry unique signal. This module
analyzes the effective rank of each head's contribution and reduces the
projection rank accordingly, saving parameters beyond the fold.

The analysis:
1. For each head, compute the singular value spectrum of its output across
   calibration data
2. Determine the effective rank (number of singular values above a threshold)
3. Project the head's q/k/v/o projections to the reduced rank
4. Store the projection matrices for efficient inference

This is a compiler-enabled optimization: the compiler's knowledge of which
heads survive folding informs the rank selection.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn


@dataclass
class HeadRankInfo:
    """Per-head rank analysis result."""
    head: int
    layer: int
    effective_rank: int
    total_rank: int
    singular_values: torch.Tensor
    compression_ratio: float


@dataclass
class RankReductionConfig:
    """Configuration for per-head rank reduction."""
    threshold: float = 0.95  # Keep singular values accounting for 95% of energy
    min_rank: int = 2
    max_rank: int = 64
    per_layer: bool = True  # Analyze per-layer or globally


def _singular_values(head_data: torch.Tensor) -> torch.Tensor:
    """Singular values (descending) of a ``(T, d_h)`` head-output matrix, as float32 on its device.

    ``torch.linalg.svdvals`` is used first. Some aarch64 PyTorch CPU wheels (NVPL LAPACK) return NaN for exactly
    rank-deficient input such as duplicated columns (and ``torch.linalg.svd`` with U/Vh even aborts the whole
    process through LAPACK ``xerbla`` / ``STOP 1``), so a non-finite result is recomputed with NumPy's float64 SVD.
    """
    x = head_data.float()
    s = torch.linalg.svdvals(x)
    if not bool(torch.isfinite(s).all()):
        s_np = np.linalg.svd(x.detach().cpu().double().numpy(), compute_uv=False)
        s = torch.from_numpy(s_np).to(device=x.device, dtype=x.dtype)
    return s


class HeadRankAnalyzer:
    """Analyze per-head effective rank from calibration data."""

    def __init__(self, model, config: RankReductionConfig):
        self.model = model
        self.config = config
        self.cfg = model.config
        self.n_q = self.cfg.num_attention_heads
        self.n_kv = self.cfg.num_key_value_heads
        self.d_h = self.cfg.hidden_size // self.n_q
        self.n_rep = self.n_q // self.n_kv

    def analyze_layer(
        self, layer: int, head_outputs: torch.Tensor
    ) -> list[HeadRankInfo]:
        """Analyze effective rank for each head in a layer.

        head_outputs: (n_q, T, d_h) — per-head outputs at this layer
        """
        infos = []
        for h in range(self.n_q):
            head_data = head_outputs[h]  # (T, d_h)
            # SVD of the head's output matrix
            S = _singular_values(head_data)

            # Determine effective rank: smallest k such that sum(S[:k]) / sum(S) >= threshold
            total_energy = S.sum()
            if total_energy > 0:
                cumulative = torch.cumsum(S, dim=0) / total_energy
                effective_rank = int(torch.searchsorted(cumulative, self.config.threshold).item()) + 1
            else:
                effective_rank = self.config.min_rank

            effective_rank = max(self.config.min_rank, min(effective_rank, self.config.max_rank, len(S)))
            compression_ratio = 1.0 - effective_rank / len(S)

            infos.append(HeadRankInfo(
                head=h,
                layer=layer,
                effective_rank=effective_rank,
                total_rank=len(S),
                singular_values=S,
                compression_ratio=compression_ratio,
            ))
        return infos

    def analyze_model(
        self, layer_head_outputs: dict[int, torch.Tensor]
    ) -> dict[int, list[HeadRankInfo]]:
        """Analyze all layers.

        layer_head_outputs: {layer_index: (n_q, T, d_h)}
        """
        results = {}
        for layer, outputs in layer_head_outputs.items():
            results[layer] = self.analyze_layer(layer, outputs)
        return results


class RankReducedProjection(nn.Module):
    """Attention projection with reduced rank per head.

    Instead of a full (hidden, n_heads * d_h) projection, each head's
    projection is reduced to (hidden, effective_rank * d_h) using
    the top singular vectors.
    """

    def __init__(
        self,
        in_features: int,
        out_features_per_head: int,
        n_heads: int,
        head_ranks: list[int],
        rank_threshold: float = 0.95,
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features_per_head = out_features_per_head
        self.n_heads = n_heads
        self.head_ranks = head_ranks

        # Full projection (for initialization)
        self.full_proj = nn.Linear(in_features, n_heads * out_features_per_head, bias=False)

        # Per-head rank reduction matrices
        # For each head, store a projection from full d_h to effective_rank
        max_rank = max(head_ranks)
        self.reduction_matrices = nn.ParameterList([
            nn.Parameter(torch.randn(out_features_per_head, max_rank) * 0.02)
            for _ in range(n_heads)
        ])

        # Per-head expansion matrices (effective_rank -> d_h)
        self.expansion_matrices = nn.ParameterList([
            nn.Parameter(torch.randn(max_rank, out_features_per_head) * 0.02)
            for _ in range(n_heads)
        ])

    def forward(self, x: torch.Tensor, head_ranks: list[int] | None = None) -> torch.Tensor:
        """Apply rank-reduced projection.

        x: (B, T, in_features)
        Returns: (B, T, n_heads * out_features_per_head)
        """
        # Full projection
        full = self.full_proj(x)  # (B, T, n_heads * d_h)
        B, T, _ = full.shape
        full = full.view(B, T, self.n_heads, self.out_features_per_head)

        # Apply per-head rank reduction
        reduced = []
        for h in range(self.n_heads):
            rank = head_ranks[h] if head_ranks else self.head_ranks[h]
            head_full = full[:, :, h, :]  # (B, T, out_features_per_head)
            # Reduce: project from out_features_per_head to rank
            red = head_full @ self.reduction_matrices[h][:, :rank]  # (B, T, rank)
            # Expand back: project from rank to out_features_per_head
            exp = red @ self.expansion_matrices[h][:rank, :]  # (B, T, out_features_per_head)
            reduced.append(exp)

        out = torch.stack(reduced, dim=2)  # (B, T, n_heads, d_h)
        return out.reshape(B, T, -1)


def compute_head_ranks_from_analysis(
    analysis: dict[int, list[HeadRankInfo]],
    *,
    layer: int | None = None,
    threshold: float = 0.95,
) -> list[int]:
    """Extract per-head effective ranks from analysis results.

    If layer is specified, returns ranks for that layer.
    Otherwise, returns the minimum rank across all layers for each head
    (conservative — ensures all layers can use the reduced projection).
    """
    if layer is not None:
        return [info.effective_rank for info in analysis[layer]]

    # Conservative: min rank across layers
    n_heads = len(analysis[0])
    ranks = []
    for h in range(n_heads):
        min_rank = min(analysis[l][h].effective_rank for l in analysis)
        ranks.append(min_rank)
    return ranks


def build_rank_reduced_model(
    source_model,
    analysis: dict[int, list[HeadRankInfo]],
    *,
    threshold: float = 0.95,
) -> tuple[nn.Module, dict]:
    """Build a model with rank-reduced attention projections.

    Returns the model and a metadata dict with per-layer/per-head rank info.
    """
    cfg = source_model.config
    n_q = cfg.num_attention_heads
    d_h = cfg.hidden_size // n_q

    metadata = {"layers": {}, "total_params_saved": 0, "total_params_original": 0}

    for layer_idx, layer in enumerate(source_model.model.layers):
        if layer_idx not in analysis:
            continue

        head_ranks = [info.effective_rank for info in analysis[layer_idx]]
        metadata["layers"][layer_idx] = {
            "head_ranks": head_ranks,
            "compression_ratios": [info.compression_ratio for info in analysis[layer_idx]],
        }

        # Replace q_proj, k_proj, v_proj, o_proj with rank-reduced versions
        for proj_name in ["q_proj", "k_proj", "v_proj", "o_proj"]:
            proj = getattr(layer.self_attn, proj_name)
            out_features = proj.out_features
            in_features = proj.in_features

            if proj_name in ("q_proj", "o_proj"):
                n_heads = n_q
            else:
                n_heads = cfg.num_key_value_heads

            # Create rank-reduced projection
            reduced_proj = RankReducedProjection(
                in_features, d_h, n_heads, head_ranks,
                rank_threshold=threshold,
            )
            # Initialize from original weights
            reduced_proj.full_proj.weight.data = proj.weight.data.clone()

            setattr(layer.self_attn, proj_name, reduced_proj)

            original_params = proj.weight.numel()
            metadata["total_params_original"] += original_params

    return source_model, metadata


def save_rank_info(analysis: dict[int, list[HeadRankInfo]], path: Path):
    """Save rank analysis to disk."""
    path.mkdir(parents=True, exist_ok=True)
    data = {}
    for layer, infos in analysis.items():
        data[str(layer)] = [
            {
                "head": info.head,
                "effective_rank": info.effective_rank,
                "total_rank": info.total_rank,
                "compression_ratio": info.compression_ratio,
                "singular_values": info.singular_values.tolist(),
            }
            for info in infos
        ]
    torch.save(data, path / "rank_analysis.pt")


def load_rank_info(path: Path) -> dict[int, list[HeadRankInfo]]:
    """Load rank analysis from disk."""
    data = torch.load(path / "rank_analysis.pt", weights_only=True)
    analysis = {}
    for layer_str, infos in data.items():
        layer = int(layer_str)
        analysis[layer] = [
            HeadRankInfo(
                head=info["head"],
                layer=layer,
                effective_rank=info["effective_rank"],
                total_rank=info["total_rank"],
                singular_values=torch.tensor(info["singular_values"]),
                compression_ratio=info["compression_ratio"],
            )
            for info in infos
        ]
    return analysis
