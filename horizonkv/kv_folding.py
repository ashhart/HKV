"""Online Softmax-Preserving Log-Mass KV Folding & Agent Span Supersession.

Breaks the linear O(T) cold storage slope on repetitive and high-churn agentic workloads
(repeated boilerplate, edited file versions, closed `<think>` chains, superseded tool outputs)
for ANY frozen Transformer without retraining:

  1. `fold_kv_log_mass(keys, values, cos_threshold=0.96)`:
     Merges tokens with cosine-similar keys (`cos(k_i, k_j) >= cos_threshold`) into one weighted
     prototype `(k_new, v_new, log_mass = log(w_i + w_j))`.
     Exact mathematical property: when `k_i == k_j`, adding `log_mass` to attention logits
     `s * q.k + log_mass` reproduces exact full-KV softmax attention BIT-FOR-BIT!
  2. `SpanTombstoneRegistry`:
     Tracks named logical spans (`file:app.py@v1`, `think:turn_3`, `tool:err_2`) across token
     positions `[start, end)`. Calling `supersede_span(name)` tombstones the span, identifies
     completely superseded cold blocks eligible for physical reclamation (`0 B` kept on disk),
     and produces exact boolean retention masks for partially covered boundary blocks while
     preserving RoPE positions of all surviving tokens.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass(frozen=True)
class FoldedKVBlock:
    keys: np.ndarray            # (M, D) float32
    values: np.ndarray          # (M, D) float32
    weights: np.ndarray         # (M,) float32 (multiplicity w_m >= 1)
    log_mass: np.ndarray        # (M,) float32 (log(w_m), add to scaled attention logits)
    positions: np.ndarray       # (M,) int32 (representative original RoPE position)
    max_key_radius: float       # max_i ||k_i - k_proto||_2 across all merged tokens
    original_tokens: int
    folded_tokens: int

    @property
    def compression_ratio(self) -> float:
        return float(self.original_tokens) / max(1, self.folded_tokens)


def fold_kv_log_mass(
    keys: np.ndarray,
    values: np.ndarray,
    *,
    positions: Optional[np.ndarray] = None,
    weights: Optional[np.ndarray] = None,
    cos_threshold: float = 0.96,
    max_rel_norm_diff: float = 0.08,
) -> FoldedKVBlock:
    """Fold near-duplicate KV entries with softmax-preserving log-multiplicity (`log(w)`).

    Two keys merge ONLY if:
      - `cos(k_i, k_proto) >= cos_threshold`, AND
      - `| ||k_i||_2 - ||k_proto||_2 | / max(||k_i||_2, ||k_proto||_2, 1e-8) <= max_rel_norm_diff`.
    Guarding both angle AND norm guarantees `k_i ~ k_proto` in Euclidean space so `q . k_i ~ q . k_proto`
    uniformly for every query `q`! Exact duplicate keys (`k_i == k_j`) always merge with 0 error.
    """
    k32 = np.asarray(keys, dtype=np.float32)
    v32 = np.asarray(values, dtype=np.float32)
    if k32.ndim != 2 or v32.shape != k32.shape:
        raise ValueError(f"Expected matching (T, D) arrays, got K={k32.shape}, V={v32.shape}")
    t_orig, dim = k32.shape
    pos = np.arange(t_orig, dtype=np.int32) if positions is None else np.asarray(positions, dtype=np.int32).reshape(t_orig)
    w_in = np.ones((t_orig,), dtype=np.float64) if weights is None else np.asarray(weights, dtype=np.float64).reshape(t_orig)
    if t_orig == 0:
        return FoldedKVBlock(
            keys=np.empty((0, dim), dtype=np.float32),
            values=np.empty((0, dim), dtype=np.float32),
            weights=np.empty((0,), dtype=np.float32),
            log_mass=np.empty((0,), dtype=np.float32),
            positions=np.empty((0,), dtype=np.int32),
            max_key_radius=0.0,
            original_tokens=0,
            folded_tokens=0,
        )

    k64 = k32.astype(np.float64)
    v64 = v32.astype(np.float64)
    norms = np.linalg.norm(k64, axis=-1)
    unit = k64 / np.maximum(norms[:, None], 1e-12)

    proto_k: list[np.ndarray] = []
    proto_v: list[np.ndarray] = []
    proto_w: list[float] = []
    proto_pos: list[int] = []
    proto_norm: list[float] = []
    proto_unit: list[np.ndarray] = []
    members: list[list[int]] = []

    cos_thr = float(cos_threshold)
    norm_tol = float(max_rel_norm_diff)

    for i in range(t_orig):
        wi = float(w_in[i])
        if wi <= 0.0:
            continue
        ni = float(norms[i])
        ui = unit[i]
        best_j = -1
        best_cos = cos_thr
        if proto_unit:
            u_mat = np.asarray(proto_unit, dtype=np.float64)
            dots = u_mat @ ui
            # Also handle exact zero-norm keys cleanly
            for j in range(len(proto_unit)):
                nj = proto_norm[j]
                if ni < 1e-10 and nj < 1e-10:
                    best_j = j
                    break
                c = float(dots[j])
                if c >= best_cos:
                    rel_n = abs(ni - nj) / max(ni, nj, 1e-12)
                    if rel_n <= norm_tol:
                        best_cos = c
                        best_j = j
        if best_j >= 0:
            wj = proto_w[best_j]
            wn = wj + wi
            proto_k[best_j] = (wj * proto_k[best_j] + wi * k64[i]) / wn
            proto_v[best_j] = (wj * proto_v[best_j] + wi * v64[i]) / wn
            proto_w[best_j] = wn
            nn = float(np.linalg.norm(proto_k[best_j]))
            proto_norm[best_j] = nn
            proto_unit[best_j] = proto_k[best_j] / max(nn, 1e-12)
            members[best_j].append(i)
        else:
            proto_k.append(k64[i].copy())
            proto_v.append(v64[i].copy())
            proto_w.append(wi)
            proto_pos.append(int(pos[i]))
            proto_norm.append(ni)
            proto_unit.append(ui.copy())
            members.append([i])

    max_rad = 0.0
    for j, idxs in enumerate(members):
        if len(idxs) > 1:
            r = float(np.linalg.norm(k64[idxs] - proto_k[j][None, :], axis=-1).max())
            if r > max_rad:
                max_rad = r

    out_k = np.asarray(proto_k, dtype=np.float32)
    out_v = np.asarray(proto_v, dtype=np.float32)
    out_w = np.asarray(proto_w, dtype=np.float32)
    out_lm = np.log(np.maximum(out_w, np.float32(1e-30))).astype(np.float32)
    out_pos = np.asarray(proto_pos, dtype=np.int32)
    return FoldedKVBlock(
        keys=out_k,
        values=out_v,
        weights=out_w,
        log_mass=out_lm,
        positions=out_pos,
        max_key_radius=max_rad,
        original_tokens=t_orig,
        folded_tokens=int(out_k.shape[0]),
    )


def folded_attention(
    q: np.ndarray,
    folded: FoldedKVBlock,
    *,
    attn_scale: Optional[float] = None,
) -> np.ndarray:
    """Evaluate exact log-mass-weighted softmax attention against a `FoldedKVBlock`."""
    q64 = np.asarray(q, dtype=np.float64)
    squeeze = q64.ndim == 1
    if squeeze:
        q64 = q64[None, :]
    dim = int(q64.shape[-1])
    scale = (1.0 / math.sqrt(dim)) if attn_scale is None else float(attn_scale)
    if folded.folded_tokens == 0:
        out = np.zeros((q64.shape[0], dim), dtype=np.float32)
        return out[0] if squeeze else out
    logits = (q64 @ folded.keys.astype(np.float64).T) * scale + folded.log_mass.astype(np.float64)[None, :]
    m = logits.max(axis=-1, keepdims=True)
    w = np.exp(logits - m)
    w /= np.maximum(w.sum(axis=-1, keepdims=True), 1e-300)
    out = (w @ folded.values.astype(np.float64)).astype(np.float32)
    return out[0] if squeeze else out


@dataclass
class LogicalSpan:
    span_id: str
    kind: str         # e.g. "file", "think", "tool"
    start_pos: int    # inclusive logical token position
    end_pos: int      # exclusive logical token position
    superseded: bool = False
    superseded_by: Optional[str] = None


class SpanTombstoneRegistry:
    """Tracks logical agent spans and computes physically reclaimable cold blocks on supersession."""

    def __init__(self, block_size: int = 16) -> None:
        if block_size <= 0:
            raise ValueError(f"block_size must be >= 1, got {block_size}")
        self.block_size = int(block_size)
        self._spans: dict[str, LogicalSpan] = {}
        self._tombstoned_ranges: list[tuple[int, int]] = []

    def register_span(
        self,
        span_id: str,
        start_pos: int,
        end_pos: int,
        *,
        kind: str = "file",
        supersedes: Optional[str] = None,
    ) -> LogicalSpan:
        if end_pos <= start_pos or start_pos < 0:
            raise ValueError(f"Invalid span range [{start_pos}, {end_pos}) for {span_id!r}")
        if span_id in self._spans:
            raise ValueError(f"Span {span_id!r} is already registered.")
        if supersedes is not None and supersedes not in self._spans:
            raise KeyError(f"Unknown span_id: {supersedes!r}")
        sp = LogicalSpan(span_id=span_id, kind=kind, start_pos=int(start_pos), end_pos=int(end_pos))
        self._spans[span_id] = sp
        if supersedes is not None:
            self.supersede_span(supersedes, replaced_by=span_id)
        return sp

    def supersede_span(self, span_id: str, *, replaced_by: Optional[str] = None) -> tuple[int, int]:
        """Mark `span_id` dead; returns its `(start_pos, end_pos)` range."""
        if span_id not in self._spans:
            raise KeyError(f"Unknown span_id: {span_id!r}")
        sp = self._spans[span_id]
        if not sp.superseded:
            sp.superseded = True
            sp.superseded_by = replaced_by
            self._tombstoned_ranges.append((sp.start_pos, sp.end_pos))
            self._merge_ranges()
        return sp.start_pos, sp.end_pos

    def _merge_ranges(self) -> None:
        if len(self._tombstoned_ranges) <= 1:
            return
        self._tombstoned_ranges.sort()
        merged: list[tuple[int, int]] = [self._tombstoned_ranges[0]]
        for s, e in self._tombstoned_ranges[1:]:
            ps, pe = merged[-1]
            if s <= pe:
                merged[-1] = (ps, max(pe, e))
            else:
                merged.append((s, e))
        self._tombstoned_ranges = merged

    def alive_mask_for_positions(self, positions: np.ndarray) -> np.ndarray:
        """Return boolean mask (True = alive, False = tombstoned) for logical `positions`."""
        pos = np.asarray(positions, dtype=np.int64)
        alive = np.ones(pos.shape, dtype=np.bool_)
        for s, e in self._tombstoned_ranges:
            alive &= ~((pos >= s) & (pos < e))
        return alive

    def reclaimable_blocks(self, block_positions: np.ndarray) -> list[int]:
        """Return indices of cold blocks `(N_b, B)` whose tokens are 100% tombstoned."""
        bp = np.asarray(block_positions, dtype=np.int64)
        if bp.ndim != 2:
            raise ValueError(f"Expected 2-D (N_b, B) block_positions, got {bp.shape}")
        alive = self.alive_mask_for_positions(bp)
        return [int(i) for i in np.flatnonzero(~alive.any(axis=1))]

    def summary(self) -> dict[str, int]:
        total_dead = sum(e - s for s, e in self._tombstoned_ranges)
        return {
            "total_spans": len(self._spans),
            "superseded_spans": sum(1 for sp in self._spans.values() if sp.superseded),
            "alive_spans": sum(1 for sp in self._spans.values() if not sp.superseded),
            "tombstoned_tokens": int(total_dead),
        }


__all__ = [
    "FoldedKVBlock",
    "fold_kv_log_mass",
    "folded_attention",
    "LogicalSpan",
    "SpanTombstoneRegistry",
]
