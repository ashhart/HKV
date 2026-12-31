"""Double-Sided Interval Query-Box x Key-Box (`QBox`) Indexer for HorizonKV v0.2.1 (experimental standalone primitive).

Eliminates the 16-token stride-sampling blind spot during long prefill chunks
(`S = 512..2048`) by covering **100% of all `S` query tokens** simultaneously with
**IEEE-754-sound upper bounds** and **zero 4D intermediate allocation**.

Mathematical Foundation
-----------------------
Given a query sub-box of vectors ``{q_t : t in Q_box}`` with coordinate-wise envelope
``q_lo <= q_t <= q_hi`` and a key super-box ``{k_b : b in K_box}`` with coordinate-wise
envelope ``k_lo <= k_b <= k_hi`` (including outward-rounded ``fp16`` ceiling scale +
``floor``/``ceil`` ``int8`` packing), the true maximum inner product satisfies:

    max_{t in Q_box, b in K_box} <q_t, k_b>
        <= sum_{d=0}^{D-1} max(q_lo[d]*k_lo[d], q_lo[d]*k_hi[d],
                               q_hi[d]*k_lo[d], q_hi[d]*k_hi[d]).

Evaluating the 4-corner maximum directly over all ``(H, N_qb, N_kb, D)`` pairs would
materialize a massive 4D tensor. Instead, split each bound into nonnegative and
nonpositive parts:

    q_hi_pos = max(q_hi, 0),   q_lo_neg = min(q_lo, 0),
    q_lo_pos = max(q_lo, 0),   q_hi_neg = min(q_hi, 0),
    k_hi_pos = max(k_hi, 0),   k_lo_neg = min(k_lo, 0),
    k_lo_pos = max(k_lo, 0),   k_hi_neg = min(k_hi, 0),

and compute ONLY **4 fast 2D/batched GEMMs** plus Higham's O(N) Cauchy-Schwarz
IEEE-754 floating-point rounding margin ``c_D * ||max(|q_lo|, |q_hi|)||_2 * ||max(|k_lo|, |k_hi|)||_2``
(where ``c_D = (D + 4) * 2^-22`` for float32 and ``(D + 4) * 2^-51`` for float64):

    UB_matmul(Q_box, K_box) =
        q_hi_pos @ k_hi_pos.T
      + q_lo_neg @ k_lo_neg.T
      + q_lo_pos @ k_hi_neg.T
      + q_hi_neg @ k_lo_pos.T
      + c_D * ||max(|q_lo|, |q_hi|)||_2 * ||max(|k_lo|, |k_hi|)||_2

Exact 9-Sign-Zone Case Table (per scalar coordinate, algebraic pre-margin terms):
    Zone (Q, K) | Condition                          | Exact 4-corner max M        | UB_matmul term              | Relation
    ------------|------------------------------------|-----------------------------|-----------------------------|----------
    (+, +)      | 0 < q_lo <= q_hi, 0 < k_lo <= k_hi | q_hi * k_hi (> 0)           | q_hi * k_hi                 | UB == M
    (+, 0)      | 0 < q_lo <= q_hi, k_lo <= 0 <= k_hi| q_hi * k_hi (>= 0)          | q_hi * k_hi                 | UB == M
    (+, -)      | 0 < q_lo <= q_hi, k_lo <= k_hi < 0 | q_lo * k_hi (< 0)           | q_lo * k_hi                 | UB == M
    (0, +)      | q_lo <= 0 <= q_hi, 0 < k_lo <= k_hi| q_hi * k_hi (>= 0)          | q_hi * k_hi                 | UB == M
    (0, 0)      | q_lo <= 0 <= q_hi, k_lo <= 0 <= k_hi| max(q_hi*k_hi, q_lo*k_lo)  | q_hi*k_hi + q_lo*k_lo       | UB >= M
    (0, -)      | q_lo <= 0 <= q_hi, k_lo <= k_hi < 0| q_lo * k_lo (>= 0)          | q_lo * k_lo                 | UB == M
    (-, +)      | q_lo <= q_hi < 0, 0 < k_lo <= k_hi | q_hi * k_lo (< 0)           | q_hi * k_lo                 | UB == M
    (-, 0)      | q_lo <= q_hi < 0, k_lo <= 0 <= k_hi| q_lo * k_lo (>= 0)          | q_lo * k_lo                 | UB == M
    (-, -)      | q_lo <= q_hi < 0, k_lo <= k_hi < 0 | q_lo * k_lo (> 0)           | q_lo * k_lo                 | UB == M

In **8 of 9 sign zones** (including both strictly opposite-sign zones ``(+, -)`` and
``(-, +)``), the algebraic 4-GEMM expression equals the exact 4-corner maximum ``M``
identically; in the sole straddling zone ``(0, 0)``, both terms are nonnegative, giving
a valid upper bound with slack ``min(q_hi * k_hi, q_lo * k_lo) >= 0``.
When ``q_block_size == 1`` (single-token decode, ``q_lo == q_hi == q``), ``UB_matmul``
reduces to the single-query min-max upper bound ``q^+ @ k_hi.T + q^- @ k_lo.T``
introduced by Quest (Tang et al., ICML 2024) and ArkVale (Chen et al., NeurIPS 2024)
(augmented here with the Cauchy-Schwarz IEEE-754 rounding margin for split-GEMM soundness).

Monotonicity of ``ReLU`` further yields a sound upper bound for Qwen4 ``QSAIndexer``:
    max_{t in Q_box, b in K_box} sum_h ReLU(<q_{h,t}, k_b>) / sqrt(D)
        <= sum_h ReLU(UB_matmul(Q_box_h, K_box)) / sqrt(D).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Literal, Optional, Tuple, Union

import numpy as np

try:
    import torch

    _HAS_TORCH = True
except ImportError:  # pragma: no cover - torch is optional
    torch = None  # type: ignore[assignment]
    _HAS_TORCH = False

__all__ = [
    "PackedKeySBoxes",
    "PackedVariableKeyChunks",
    "BrowSAPackingPlan",
    "ClusteredBallBoxIndex",
    "pack_key_sboxes",
    "pack_variable_key_chunks",
    "browsa_score_chunks_numpy",
    "browsa_worst_case_distance_matrix",
    "browsa_pack_chunk_order",
    "browsa_count_fetched_pages",
    "build_clustered_ball_box_index",
    "build_query_boxes",
    "qbox_ub_exact_corners",
    "qbox_ub_numpy",
    "qbox_mid_numpy",
    "qbox_score_relu_numpy",
    "qbox_relu_sbox_ub_numpy",
    "qbox_score_dot_numpy",
    "qbox_score_mla_numpy",
    "select_candidate_sboxes_chunk",
    "select_candidate_mla_sboxes_chunk",
    "build_query_boxes_torch",
    "qbox_ub_torch",
    "qbox_mid_torch",
    "qbox_score_relu_torch",
    "qbox_score_dot_torch",
]

# Smallest strictly positive float16 (subnormal 2^-24 ~= 5.96e-8) prevents 0-scale NaNs.
_FP16_MIN_POS = np.nextafter(np.float16(0.0), np.float16(np.inf))
_FP16_MAX = float(np.finfo(np.float16).max)  # 65504.0
_MAX_INT8_FP16_AMAX = 127.0 * _FP16_MAX      # 8319008.0


def _fp16_scale_ceil(amax: np.ndarray) -> np.ndarray:
    """Compute float16 scale ``s > 0`` satisfying ``127 * float32(s) >= amax`` exactly.

    Guarantees zero underestimation at the IEEE-754 float32 bit level for every super-box,
    even when ``amax`` is near zero or falls just above a float16 rounding midpoint.
    Raises ``ValueError`` on non-finite inputs or values exceeding ``127.0 * 65504.0``.
    """
    amax64 = np.asarray(amax, dtype=np.float64)
    if not np.all(np.isfinite(amax64)):
        raise ValueError("Non-finite value encountered in _fp16_scale_ceil")
    if amax64.size > 0 and float(np.max(amax64)) > _MAX_INT8_FP16_AMAX:
        raise ValueError(
            f"amax={float(np.max(amax64)):g} exceeds int8*fp16 representable maximum ({_MAX_INT8_FP16_AMAX:g})"
        )
    amax32 = np.maximum(amax64.astype(np.float32), np.float32(0.0))
    raw = (amax32 / np.float32(127.0)).astype(np.float16)
    raw = np.maximum(raw, _FP16_MIN_POS)
    under = ((raw.astype(np.float32) * np.float32(127.0)) < amax32) & np.isfinite(raw)
    while np.any(under):
        raw = np.where(under, np.nextafter(raw, np.float16(np.inf)), raw)
        under = ((raw.astype(np.float32) * np.float32(127.0)) < amax32) & np.isfinite(raw)
    if not np.all(np.isfinite(raw)):
        raise ValueError("Overflowed float16 scale in _fp16_scale_ceil")
    return raw


@dataclass(frozen=True)
class PackedKeySBoxes:
    """Exact int8 ``[bmin, bmax]`` + fp16 ``bscale`` key super-box index.

    For every original key ``k_t`` in super-box ``j = t // sbox_size`` and every
    coordinate ``d in [0, D)``, the stored bounds satisfy at IEEE-754 float32 precision:

        float32(bmin[j, d]) * float32(bscale[j]) <= float32(k_t[d]) <= float32(bmax[j, d]) * float32(bscale[j]).
    """

    bmin: np.ndarray    # (N_kb, D) int8
    bmax: np.ndarray    # (N_kb, D) int8
    bscale: np.ndarray  # (N_kb,) float16
    sbox_size: int
    n_keys: int

    @property
    def n_sboxes(self) -> int:
        return int(self.bmin.shape[0])

    @property
    def dim(self) -> int:
        return int(self.bmin.shape[1])

    @property
    def nbytes(self) -> int:
        return int(self.bmin.nbytes + self.bmax.nbytes + self.bscale.nbytes)

    def dequantize_bounds(self, dtype: Any = np.float32) -> Tuple[np.ndarray, np.ndarray]:
        """Return dequantized ``(k_lo, k_hi)`` arrays of shape ``(N_kb, D)``."""
        dt = np.dtype(dtype)
        s = self.bscale.astype(dt)[:, None]
        return self.bmin.astype(dt) * s, self.bmax.astype(dt) * s

    def midpoint(self, dtype: Any = np.float32) -> np.ndarray:
        """Return super-box midpoint ``0.5 * (k_lo + k_hi)`` (zero extra storage bytes)."""
        dt = np.dtype(dtype)
        s = self.bscale.astype(dt)[:, None]
        return (self.bmin.astype(dt) + self.bmax.astype(dt)) * (dt.type(0.5) * s)


def _pack_minmax_int8(xmin: np.ndarray, xmax: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Quantize float32 ``(xmin, xmax)`` into exact zero-underestimation int8 + fp16 scale."""
    xmin32 = np.asarray(xmin, dtype=np.float32)
    xmax32 = np.asarray(xmax, dtype=np.float32)
    amax = np.maximum(np.abs(xmin32), np.abs(xmax32)).max(axis=1)
    bscale = _fp16_scale_ceil(amax)

    # Divide in float64 to avoid reciprocal rounding error, then verify in float32.
    s64 = bscale.astype(np.float64)[:, None]
    bmin = np.clip(np.floor(xmin32.astype(np.float64) / s64), -127.0, 127.0).astype(np.int16)
    bmax = np.clip(np.ceil(xmax32.astype(np.float64) / s64), -127.0, 127.0).astype(np.int16)

    # Bit-level IEEE-754 float32 outward-rounding guard (cannot exceed [-127, 127] by _fp16_scale_ceil).
    s32 = bscale.astype(np.float32)[:, None]
    bmin = np.where((bmin.astype(np.float32) * s32) > xmin32, bmin - 1, bmin)
    bmax = np.where((bmax.astype(np.float32) * s32) < xmax32, bmax + 1, bmax)

    return (
        np.clip(bmin, -127, 127).astype(np.int8),
        np.clip(bmax, -127, 127).astype(np.int8),
        bscale,
    )


def pack_key_sboxes(
    keys: np.ndarray,
    sbox_size: int = 16,
    *,
    pad_last: bool = True,
) -> PackedKeySBoxes:
    """Pack ``(N_k, D)`` keys into exact zero-underestimation int8 key super-boxes.

    Parameters
    ----------
    keys:
        Key matrix of shape ``(N_k, D)`` (any real floating dtype; converted to float32).
    sbox_size:
        Number of contiguous key vectors (or compressed blocks) per super-box (default ``16``).
    pad_last:
        If ``True`` (default) and ``N_k % sbox_size != 0``, packs the trailing partial
        super-box using the exact min/max over ONLY its valid keys (no zero-padding distortion).
        If ``False``, packs only the ``N_k // sbox_size`` complete super-boxes.
    """
    k_raw = np.asarray(keys)
    if k_raw.ndim != 2:
        raise ValueError(f"pack_key_sboxes expects 2D (N_k, D) array, got shape {k_raw.shape}")
    if not np.all(np.isfinite(k_raw)):
        raise ValueError("pack_key_sboxes received non-finite key values")
    k = k_raw.astype(np.float32, copy=False)
    if not np.all(np.isfinite(k)):
        raise ValueError("pack_key_sboxes key values overflow float32")
    if k.size > 0 and float(np.max(np.abs(k))) > _MAX_INT8_FP16_AMAX:
        raise ValueError(
            f"Key magnitude {float(np.max(np.abs(k))):g} exceeds int8*fp16 representable maximum ({_MAX_INT8_FP16_AMAX:g})"
        )
    sb = int(sbox_size)
    if sb <= 0:
        raise ValueError(f"sbox_size must be positive, got {sb}")

    n_k, d = int(k.shape[0]), int(k.shape[1])
    n_full = n_k // sb
    rem = n_k % sb

    if n_full == 0 and (rem == 0 or not pad_last):
        return PackedKeySBoxes(
            bmin=np.empty((0, d), dtype=np.int8),
            bmax=np.empty((0, d), dtype=np.int8),
            bscale=np.empty((0,), dtype=np.float16),
            sbox_size=sb,
            n_keys=0,
        )

    xmin_parts = []
    xmax_parts = []
    covered_keys = n_full * sb
    if n_full > 0:
        grp = k[:covered_keys].reshape(n_full, sb, d)
        xmin_parts.append(grp.min(axis=1))
        xmax_parts.append(grp.max(axis=1))
    if rem > 0 and pad_last:
        tail = k[covered_keys:]
        xmin_parts.append(tail.min(axis=0, keepdims=True))
        xmax_parts.append(tail.max(axis=0, keepdims=True))
        covered_keys = n_k

    xmin = xmin_parts[0] if len(xmin_parts) == 1 else np.concatenate(xmin_parts, axis=0)
    xmax = xmax_parts[0] if len(xmax_parts) == 1 else np.concatenate(xmax_parts, axis=0)
    bmin, bmax, bscale = _pack_minmax_int8(xmin, xmax)
    return PackedKeySBoxes(
        bmin=bmin,
        bmax=bmax,
        bscale=bscale,
        sbox_size=sb,
        n_keys=covered_keys,
    )


def build_query_boxes(
    queries: np.ndarray,
    q_block_size: int = 32,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute exact coordinate-wise query sub-boxes ``(q_lo, q_hi)``.

    Parameters
    ----------
    queries:
        Query tensor of shape ``(H, S, D)`` or ``(S, D)``.
    q_block_size:
        Number of contiguous query tokens per query sub-box (default ``32``).

    Returns
    -------
    (q_lo, q_hi):
        Arrays of shape ``(H, N_qb, D)`` (or ``(N_qb, D)`` for 2D input) where
        ``N_qb = ceil(S / q_block_size)``. The trailing partial sub-box (if any)
        takes min/max over ONLY its valid tokens.
    """
    qb = int(q_block_size)
    if qb <= 0:
        raise ValueError(f"q_block_size must be positive, got {qb}")

    q_arr = np.asarray(queries)
    compute_dtype = np.float64 if q_arr.dtype == np.float64 else np.float32
    q_arr = q_arr.astype(compute_dtype, copy=False)

    squeeze = False
    if q_arr.ndim == 2:
        squeeze = True
        q_arr = q_arr[None, :, :]
    elif q_arr.ndim != 3:
        raise ValueError(f"build_query_boxes expects 2D (S, D) or 3D (H, S, D), got shape {q_arr.shape}")

    h, s, d = q_arr.shape
    if s == 0:
        empty = np.empty((h, 0, d), dtype=compute_dtype)
        return (empty[0], empty[0]) if squeeze else (empty, empty)

    n_full = s // qb
    rem = s % qb
    lo_parts = []
    hi_parts = []
    if n_full > 0:
        full = q_arr[:, : n_full * qb, :].reshape(h, n_full, qb, d)
        lo_parts.append(full.min(axis=2))
        hi_parts.append(full.max(axis=2))
    if rem > 0:
        tail = q_arr[:, n_full * qb :, :]
        lo_parts.append(tail.min(axis=1, keepdims=True))
        hi_parts.append(tail.max(axis=1, keepdims=True))

    q_lo = lo_parts[0] if len(lo_parts) == 1 else np.concatenate(lo_parts, axis=1)
    q_hi = hi_parts[0] if len(hi_parts) == 1 else np.concatenate(hi_parts, axis=1)
    if squeeze:
        return q_lo[0], q_hi[0]
    return q_lo, q_hi


def _resolve_compute_dtype(*arrays: np.ndarray) -> np.dtype:
    if any(np.asarray(a).dtype == np.float64 for a in arrays):
        return np.dtype(np.float64)
    return np.dtype(np.float32)


def qbox_ub_exact_corners(
    q_lo: np.ndarray,
    q_hi: np.ndarray,
    k_lo: np.ndarray,
    k_hi: np.ndarray,
    *,
    k_scale: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Reference exact 4-corner interval dot-product upper bound (materializes 4D tensor).

    Computes ``sum_d max(q_lo*k_lo, q_lo*k_hi, q_hi*k_lo, q_hi*k_hi) * k_scale`` directly.
    Intended for verification and tightness analysis against the 4-GEMM ``qbox_ub_numpy``.
    """
    dt = _resolve_compute_dtype(q_lo, q_hi, k_lo, k_hi)
    ql = np.asarray(q_lo, dtype=dt)[..., :, None, :]
    qh = np.asarray(q_hi, dtype=dt)[..., :, None, :]
    kl = np.asarray(k_lo, dtype=dt)[..., None, :, :]
    kh = np.asarray(k_hi, dtype=dt)[..., None, :, :]

    c0 = ql * kl
    c1 = ql * kh
    c2 = qh * kl
    c3 = qh * kh
    ub = np.maximum(np.maximum(c0, c1), np.maximum(c2, c3)).sum(axis=-1)
    if k_scale is not None:
        ub = ub * np.asarray(k_scale, dtype=dt)[..., None, :]
    return ub


def _safe_l2_norm_numpy(x: np.ndarray, *, out_dtype: np.dtype) -> np.ndarray:
    """Underflow- and overflow-safe L2 norm along the last axis (scale-normalized float64)."""
    xf = np.asarray(x, dtype=np.float64)
    ax = np.abs(xf)
    m = np.max(ax, axis=-1, keepdims=True)
    safe_m = np.where((m > 0.0) & np.isfinite(m), m, 1.0)
    scaled = ax / safe_m
    nrm = m[..., 0] * np.sqrt(np.sum(scaled * scaled, axis=-1))
    return nrm.astype(out_dtype, copy=False)


def qbox_ub_numpy(
    q_lo: np.ndarray,
    q_hi: np.ndarray,
    k_lo: np.ndarray,
    k_hi: np.ndarray,
    *,
    k_scale: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Exact 4-GEMM Double-Sided Interval Query-Box x Key-Box Upper Bound (pure NumPy).

    Computes for every ``(..., N_qb, N_kb)`` pair without any 4D ``(..., N_qb, N_kb, D)``
    intermediate:

        UB = (q_hi^+ @ (k_hi^+)^T
            + q_lo^- @ (k_lo^-)^T
            + q_lo^+ @ (k_hi^-)^T
            + q_hi^- @ (k_lo^+)^T) * k_scale

    Parameters
    ----------
    q_lo, q_hi:
        Query box lower/upper bounds of shape ``(..., N_qb, D)`` with ``q_lo <= q_hi``.
    k_lo, k_hi:
        Key super-box lower/upper bounds of shape ``(N_kb, D)`` or broadcastable
        ``(..., N_kb, D)`` with ``k_lo <= k_hi``. May be unscaled ``int8`` ``bmin``/``bmax``
        when ``k_scale`` is supplied.
    k_scale:
        Optional strictly positive scale of shape ``(N_kb,)`` or ``(..., N_kb)``
        (e.g. ``PackedKeySBoxes.bscale``). Since ``k_scale > 0``, scaling factors cleanly
        outside all four sign-clamped GEMMs.

    Returns
    -------
    ub:
        Upper bound matrix of shape ``(..., N_qb, N_kb)`` guaranteeing
        ``<q, k> <= ub`` for every ``q in [q_lo, q_hi]`` and ``k in [k_lo, k_hi]``.
    """
    dt = _resolve_compute_dtype(q_lo, q_hi, k_lo, k_hi)
    ql = np.asarray(q_lo, dtype=dt)
    qh = np.asarray(q_hi, dtype=dt)
    kl = np.asarray(k_lo, dtype=dt)
    kh = np.asarray(k_hi, dtype=dt)

    if ql.shape != qh.shape:
        raise ValueError(f"q_lo shape {ql.shape} != q_hi shape {qh.shape}")
    if kl.shape != kh.shape:
        raise ValueError(f"k_lo shape {kl.shape} != k_hi shape {kh.shape}")
    if ql.ndim < 2 or kl.ndim < 2:
        raise ValueError(f"Expected >= 2D arrays, got q={ql.shape}, k={kl.shape}")
    if ql.shape[-1] != kl.shape[-1]:
        raise ValueError(f"Feature dim mismatch: q={ql.shape[-1]} vs k={kl.shape[-1]}")
    if np.any(ql > qh):
        raise ValueError("qbox_ub_numpy requires q_lo <= q_hi elementwise")
    if np.any(kl > kh):
        raise ValueError("qbox_ub_numpy requires k_lo <= k_hi elementwise")

    zero = dt.type(0.0)
    q_hi_pos = np.maximum(qh, zero)
    q_lo_neg = np.minimum(ql, zero)
    q_lo_pos = np.maximum(ql, zero)
    q_hi_neg = np.minimum(qh, zero)

    k_hi_pos_t = np.swapaxes(np.maximum(kh, zero), -1, -2)
    k_lo_neg_t = np.swapaxes(np.minimum(kl, zero), -1, -2)
    k_hi_neg_t = np.swapaxes(np.minimum(kh, zero), -1, -2)
    k_lo_pos_t = np.swapaxes(np.maximum(kl, zero), -1, -2)

    ub = (
        np.matmul(q_hi_pos, k_hi_pos_t)
        + np.matmul(q_lo_neg, k_lo_neg_t)
        + np.matmul(q_lo_pos, k_hi_neg_t)
        + np.matmul(q_hi_neg, k_lo_pos_t)
    )
    d = int(ql.shape[-1])
    c_d = float((d + 4) * (2.0 ** -51 if dt == np.float64 else 2.0 ** -22))
    q_box_max_l2 = _safe_l2_norm_numpy(np.maximum(np.abs(ql), np.abs(qh)), out_dtype=np.dtype(np.float64))
    k_box_max_l2 = _safe_l2_norm_numpy(np.maximum(np.abs(kl), np.abs(kh)), out_dtype=np.dtype(np.float64))
    if k_scale is not None:
        ks_f64 = np.asarray(k_scale, dtype=np.float64)
        if np.any(ks_f64 < 0.0):
            raise ValueError("qbox_ub_numpy requires nonnegative k_scale")
        ks = ks_f64.astype(dt)
        ub = ub * ks[..., None, :]
        k_box_max_l2 = k_box_max_l2 * ks_f64
    margin = (c_d * (q_box_max_l2[..., :, None] * k_box_max_l2[..., None, :])).astype(dt)
    ub = ub + margin
    return ub


def qbox_mid_numpy(
    q_lo: np.ndarray,
    q_hi: np.ndarray,
    k_lo: np.ndarray,
    k_hi: np.ndarray,
    *,
    k_scale: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Dual-Channel Midpoint score ``Q_mid @ K_mid.T * k_scale`` (zero extra storage bytes)."""
    dt = _resolve_compute_dtype(q_lo, q_hi, k_lo, k_hi)
    half = dt.type(0.5)
    q_mid = (np.asarray(q_lo, dtype=dt) + np.asarray(q_hi, dtype=dt)) * half
    k_mid = (np.asarray(k_lo, dtype=dt) + np.asarray(k_hi, dtype=dt)) * half
    mid = np.matmul(q_mid, np.swapaxes(k_mid, -1, -2))
    if k_scale is not None:
        mid = mid * np.asarray(k_scale, dtype=dt)[..., None, :]
    return mid


def _unpack_sboxes(
    sboxes: Union[PackedKeySBoxes, Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]],
) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
    if isinstance(sboxes, PackedKeySBoxes):
        return sboxes.bmin, sboxes.bmax, sboxes.bscale
    if isinstance(sboxes, tuple) and len(sboxes) == 3:
        return sboxes[0], sboxes[1], sboxes[2]
    raise TypeError(f"Expected PackedKeySBoxes or (bmin, bmax, bscale) tuple, got {type(sboxes).__name__}")


def qbox_score_relu_numpy(
    queries: np.ndarray,
    sboxes: Union[PackedKeySBoxes, Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]],
    *,
    q_block_size: int = 32,
    inv_sqrt_d: Optional[float] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Qwen4 ``QSAIndexer`` exact double-sided ReLU-summed QBox Dual-Channel scores.

    Computes:
      - Channel A (Exact Upper Bound): ``sum_h ReLU(UB_h(Q_box, K_box)) * inv_sqrt_d``
        Provably ``>= max_{t in Q_box, b in K_box} sum_h ReLU(<q_{h,t}, k_b>) * inv_sqrt_d``.
      - Channel B (Midpoint): ``sum_h ReLU(<Q_mid_h, K_mid>) * inv_sqrt_d``.

    Parameters
    ----------
    queries:
        Query chunk of shape ``(H, S, D)`` (or ``(S, D)`` treated as ``H=1``).
    sboxes:
        ``PackedKeySBoxes`` or ``(bmin, bmax, bscale)`` tuple.
    q_block_size:
        Tokens per query sub-box (default ``32``).
    inv_sqrt_d:
        Optional scale factor; defaults to ``1.0 / sqrt(D)``.

    Returns
    -------
    (ub_relu, mid_relu):
        Arrays of shape ``(N_qb, N_kb)``.
    """
    q = np.asarray(queries)
    if q.ndim == 2:
        q = q[None, :, :]
    elif q.ndim != 3:
        raise ValueError(f"queries must have shape (H, S, D) or (S, D), got {q.shape}")

    d = int(q.shape[-1])
    scale = (1.0 / math.sqrt(d)) if inv_sqrt_d is None else float(inv_sqrt_d)
    q_lo, q_hi = build_query_boxes(q, q_block_size=q_block_size)
    bmin, bmax, bscale = _unpack_sboxes(sboxes)

    ub_h = qbox_ub_numpy(q_lo, q_hi, bmin, bmax, k_scale=bscale)   # (H, N_qb, N_kb)
    mid_h = qbox_mid_numpy(q_lo, q_hi, bmin, bmax, k_scale=bscale)  # (H, N_qb, N_kb)

    zero = ub_h.dtype.type(0.0)
    scale_t = ub_h.dtype.type(scale)
    h = int(q.shape[0])
    eps = 2.0 ** -51 if ub_h.dtype == np.float64 else 2.0 ** -22
    sum_guard = ub_h.dtype.type((h + 2) * eps)
    ub_base = np.maximum(ub_h, zero).sum(axis=0) * scale_t
    ub_relu = ub_base + sum_guard * np.abs(ub_base)
    mid_relu = np.maximum(mid_h, zero).sum(axis=0) * scale_t
    return ub_relu, mid_relu


def qbox_relu_sbox_ub_numpy(
    q_heads: np.ndarray,
    k_sboxes: Union[PackedKeySBoxes, Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]],
    q_block_size: int = 32,
    inv_sq: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """IEEE-754 Higham-sound multi-head ReLU QBox upper bound + midpoint over Key Super-Boxes.

    Computes per-head double-sided query-box x key-box upper bounds (including Higham's
    float32 Cauchy-Schwarz dot-product margin ``c_D``), applies ``ReLU``, sums over all ``H``
    heads, multiplies by ``inv_sq``, and adds the float32 head-sum / scale rounding guard
    ``+(H + 2) * 2^-22 * ub_qb_sb`` so float32 accumulation + scaling can never round below
    exact GPU ``matmul`` + ``ReLU`` + ``sum`` + ``* inv_sq``.

    Parameters
    ----------
    q_heads:
        Query chunk of shape ``(H, S, D)`` (or ``(S, D)`` treated as ``H=1``) in float32.
    k_sboxes:
        ``PackedKeySBoxes`` or ``(bmin, bmax, bscale)`` tuple covering ``N_sb`` super-boxes.
    q_block_size:
        Number of contiguous query tokens per query box (default ``32``).
    inv_sq:
        Nonnegative attention scale factor (e.g. ``1.0 / sqrt(D)``; default ``1.0``).

    Returns
    -------
    (ub_qb_sb, mid_qb_sb):
        Float32 arrays of shape ``(N_qb, N_sb)`` where ``N_qb = ceil(S / q_block_size)``.
    """
    q = np.asarray(q_heads, dtype=np.float32)
    if q.ndim == 2:
        q = q[None, :, :]
    elif q.ndim != 3:
        raise ValueError(f"q_heads must have shape (H, S, D) or (S, D), got {q.shape}")

    scale = float(inv_sq)
    if not math.isfinite(scale) or scale < 0.0:
        raise ValueError(f"inv_sq must be finite and nonnegative, got {inv_sq}")

    h = int(q.shape[0])
    q_lo, q_hi = build_query_boxes(q, q_block_size=q_block_size)
    bmin, bmax, bscale = _unpack_sboxes(k_sboxes)

    n_qb = int(q_lo.shape[1])
    n_sb = int(np.asarray(bmin).shape[0])
    if n_qb == 0 or n_sb == 0:
        empty = np.empty((n_qb, n_sb), dtype=np.float32)
        return empty, empty.copy()

    ub_h = qbox_ub_numpy(q_lo, q_hi, bmin, bmax, k_scale=bscale)   # (H, N_qb, N_sb) float32
    mid_h = qbox_mid_numpy(q_lo, q_hi, bmin, bmax, k_scale=bscale)  # (H, N_qb, N_sb) float32

    zero = np.float32(0.0)
    scale_f32 = np.float32(scale)
    ub_base = np.maximum(ub_h, zero).sum(axis=0, dtype=np.float32) * scale_f32
    sum_guard = np.float32((h + 2) * (2.0 ** -22))
    ub_qb_sb = (ub_base + sum_guard * ub_base).astype(np.float32, copy=False)
    mid_qb_sb = (np.maximum(mid_h, zero).sum(axis=0, dtype=np.float32) * scale_f32).astype(np.float32, copy=False)
    return ub_qb_sb, mid_qb_sb


def qbox_score_dot_numpy(
    queries: np.ndarray,
    sboxes: Union[PackedKeySBoxes, Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]],
    *,
    q_block_size: int = 32,
    scale: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Standard Dot-Product / GQA / MLA exact double-sided QBox Dual-Channel scores.

    Computes:
      - Channel A (Exact Upper Bound): ``max_h UB_h(Q_box, K_box) * scale``
        Provably ``>= max_{h, t in Q_box, b in K_box} <q_{h,t}, k_b> * scale``.
      - Channel B (Midpoint): ``max_h <Q_mid_h, K_mid> * scale``.

    Returns ``(ub_dot, mid_dot)`` of shape ``(N_qb, N_kb)``.
    """
    q = np.asarray(queries)
    if q.ndim == 2:
        q = q[None, :, :]
    elif q.ndim != 3:
        raise ValueError(f"queries must have shape (H, S, D) or (S, D), got {q.shape}")

    q_lo, q_hi = build_query_boxes(q, q_block_size=q_block_size)
    bmin, bmax, bscale = _unpack_sboxes(sboxes)

    ub_h = qbox_ub_numpy(q_lo, q_hi, bmin, bmax, k_scale=bscale)   # (H, N_qb, N_kb)
    mid_h = qbox_mid_numpy(q_lo, q_hi, bmin, bmax, k_scale=bscale)  # (H, N_qb, N_kb)

    scale_t = ub_h.dtype.type(scale)
    eps = 2.0 ** -51 if ub_h.dtype == np.float64 else 2.0 ** -22
    guard = ub_h.dtype.type(4.0 * eps)
    ub_base = ub_h.max(axis=0) * scale_t
    ub_dot = ub_base + guard * np.abs(ub_base)
    mid_dot = mid_h.max(axis=0) * scale_t
    return ub_dot, mid_dot


def qbox_score_mla_numpy(
    q_nope_abs: np.ndarray,
    q_pe: np.ndarray,
    c_sboxes: Union[PackedKeySBoxes, Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]],
    pe_sboxes: Union[PackedKeySBoxes, Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]],
    *,
    q_block_size: int = 32,
    scale: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """DeepSeek/Kimi absorbed-space MLA exact double-sided QBox Dual-Channel scores.

    Upper bounds ``max_{h, t in Q_box, b in K_box} (<q_nope_abs, c_KV> + <q_pe, k_pe>) * scale``
    by summing per-head exact interval bounds across the ``c_KV`` and ``k_pe`` subspaces
    before taking ``max_h``.
    """
    qc = np.asarray(q_nope_abs)
    qp = np.asarray(q_pe)
    if qc.ndim == 2:
        qc = qc[None, :, :]
    if qp.ndim == 2:
        qp = qp[None, :, :]

    qc_lo, qc_hi = build_query_boxes(qc, q_block_size=q_block_size)
    qp_lo, qp_hi = build_query_boxes(qp, q_block_size=q_block_size)
    c_bmin, c_bmax, c_bs = _unpack_sboxes(c_sboxes)
    p_bmin, p_bmax, p_bs = _unpack_sboxes(pe_sboxes)

    ub_c = qbox_ub_numpy(qc_lo, qc_hi, c_bmin, c_bmax, k_scale=c_bs)
    ub_p = qbox_ub_numpy(qp_lo, qp_hi, p_bmin, p_bmax, k_scale=p_bs)
    ub_h = ub_c + ub_p
    mid_h = qbox_mid_numpy(qc_lo, qc_hi, c_bmin, c_bmax, k_scale=c_bs) + qbox_mid_numpy(
        qp_lo, qp_hi, p_bmin, p_bmax, k_scale=p_bs
    )

    scale_t = ub_h.dtype.type(scale)
    eps = 2.0 ** -51 if ub_h.dtype == np.float64 else 2.0 ** -22
    guard = ub_h.dtype.type(6.0 * eps)
    ub_mag = (np.abs(ub_c) + np.abs(ub_p)).max(axis=0) * np.abs(scale_t)
    ub_out = ub_h.max(axis=0) * scale_t + guard * ub_mag
    return ub_out, mid_h.max(axis=0) * scale_t


def _rank_interleaved_topk(scores: np.ndarray, budget: int) -> np.ndarray:
    """Select up to ``budget`` unique super-box IDs fairly across all ``N_qb`` query sub-boxes.

    Avoids cross-sub-box norm starvation (where one high-norm query sub-box monopolizes a
    global ``max_qb`` top-k): ranks candidates per query sub-box, orders ties within each
    rank tier by descending per-sub-box z-score sharpness, and deduplicates across tiers
    until ``budget`` unique finite-scored super-box IDs are selected (iteratively advancing
    through unseen columns so shared hub super-boxes never collapse returned count below budget).
    """
    if budget <= 0 or scores.size == 0:
        return np.empty((0,), dtype=np.int32)

    n_qb, n_kb = scores.shape
    finite_mask = np.isfinite(scores)
    any_finite_col = np.any(finite_mask, axis=0)
    n_avail = int(np.sum(any_finite_col))
    target = min(int(budget), n_avail)
    if target <= 0:
        return np.empty((0,), dtype=np.int32)
    if target >= n_avail and n_avail == n_kb:
        return np.arange(n_kb, dtype=np.int32)
    if target >= n_avail:
        return np.flatnonzero(any_finite_col).astype(np.int32, copy=False)
    if n_qb == 1:
        row = scores[0]
        valid = np.flatnonzero(finite_mask[0])
        if valid.size <= target:
            return valid.astype(np.int32, copy=False)
        sub = row[valid]
        idx = np.argpartition(-sub, target - 1)[:target]
        return valid[idx].astype(np.int32, copy=False)

    # Scale-invariant sharpness for ordering within each rank tier (sharp spikes win first).
    cnt_f = np.maximum(finite_mask.sum(axis=1, keepdims=True), 1)
    safe_f = np.where(finite_mask, scores, 0.0)
    row_mean = safe_f.sum(axis=1, keepdims=True) / cnt_f
    diff_f = np.where(finite_mask, scores - row_mean, 0.0)
    row_std = np.sqrt((diff_f * diff_f).sum(axis=1, keepdims=True) / cnt_f)
    row_std = np.where(np.isfinite(row_std) & (row_std > 1e-6), row_std, 1.0)

    selected = np.empty((target,), dtype=np.int32)
    seen = np.zeros((n_kb,), dtype=np.bool_)
    count = 0

    work = np.where(finite_mask, scores, -np.inf)
    k_cap = max(8, 1_000_000 // max(1, n_qb))
    if n_qb * target <= 1_000_000:
        k_step = min(n_kb, target)
    else:
        k_step = min(n_kb, max(8, int(math.ceil(target / n_qb)) * 4))

    while count < target:
        rem = target - count
        k_cur = min(n_kb, max(1, k_step))
        if k_cur >= n_kb:
            part_idx = np.broadcast_to(np.arange(n_kb, dtype=np.int32)[None, :], (n_qb, n_kb))
            part_vals = work
        else:
            part_idx = np.argpartition(-work, k_cur - 1, axis=1)[:, :k_cur]
            part_vals = np.take_along_axis(work, part_idx, axis=1)
        order_in_row = np.argsort(-part_vals, axis=1)
        ranked_ids = np.take_along_axis(part_idx, order_in_row, axis=1)    # (N_qb, k_cur)
        ranked_vals = np.take_along_axis(part_vals, order_in_row, axis=1)  # (N_qb, k_cur)
        z_vals = np.where(np.isfinite(ranked_vals), (ranked_vals - row_mean) / row_std, -np.inf)

        added = 0
        for rank in range(ranked_ids.shape[1]):
            tier_ids = ranked_ids[:, rank]
            tier_vals = ranked_vals[:, rank]
            tier_z = z_vals[:, rank]
            tier_ord = np.argsort(-tier_z)
            for qi in tier_ord:
                if not np.isfinite(tier_vals[qi]):
                    continue
                sb = int(tier_ids[qi])
                if not seen[sb]:
                    seen[sb] = True
                    selected[count] = sb
                    count += 1
                    added += 1
                    if count >= target:
                        return selected

        if added == 0:
            unseen = np.flatnonzero(~seen & any_finite_col)
            if unseen.size == 0:
                break
            need = min(target - count, int(unseen.size))
            selected[count : count + need] = unseen[:need].astype(np.int32)
            count += need
            break

        # Mask already-selected columns so subsequent passes strictly surface unseen candidates
        work[:, seen] = -np.inf
        k_step = min(n_kb, max(8, min(target - count, max(k_cur * 2, k_cap))))

    return selected[:count]


def select_candidate_sboxes_chunk(
    queries: np.ndarray,
    sboxes: PackedKeySBoxes,
    *,
    top_sboxes: int = 128,
    q_block_size: int = 32,
    mode: Literal["relu", "dot"] = "relu",
    ub_frac: float = 0.5,
    sink_sboxes: int = 8,
    local_sboxes: int = 4,
    current_sbox: Optional[int] = None,
    max_sbox_exclusive: Optional[int] = None,
    scale: Optional[float] = None,
) -> np.ndarray:
    """Non-causal chunk-union selector over pinned sinks, Dual-Channel QBox, and local recency.

    NOTE: This is a **non-causal chunk-union selector** — it aggregates candidate super-boxes
    across all ``S`` tokens in ``queries`` into a single shared candidate set. Callers needing
    strict per-token causality across a chunk must apply per-query causal masks downstream or
    score query sub-boxes independently (``max_sbox_exclusive`` only excludes super-boxes beyond
    the chunk prefix).

    Covers 100% of all ``S`` tokens in ``queries`` using double-sided interval boxes
    ``[q_lo, q_hi] x [k_lo, k_hi]``, combining:
      1. Pinned sink super-boxes ``[0, min(sink_sboxes, n_valid))``.
      2. Channel A (IEEE-754-sound QBox Upper Bound) fair rank-interleaved top-``k_u``.
      3. Channel B (Zero-byte Midpoint) fair rank-interleaved top-``k_m``.
      4. Local recency super-boxes ``[max(0, anchor - local_sboxes), n_valid)``.

    Returns a sorted 1D ``int32`` array of unique candidate super-box indices.
    """
    n_sb = sboxes.n_sboxes
    if max_sbox_exclusive is not None:
        n_valid = max(0, min(n_sb, int(max_sbox_exclusive)))
    else:
        n_valid = n_sb
    if n_valid == 0:
        return np.empty((0,), dtype=np.int32)

    sboxes_view: Union[PackedKeySBoxes, Tuple[np.ndarray, np.ndarray, np.ndarray]]
    if n_valid < n_sb:
        sboxes_view = (sboxes.bmin[:n_valid], sboxes.bmax[:n_valid], sboxes.bscale[:n_valid])
    else:
        sboxes_view = sboxes

    if mode == "relu":
        ub_sc, mid_sc = qbox_score_relu_numpy(
            queries, sboxes_view, q_block_size=q_block_size, inv_sqrt_d=scale
        )
    elif mode == "dot":
        ub_sc, mid_sc = qbox_score_dot_numpy(
            queries, sboxes_view, q_block_size=q_block_size, scale=1.0 if scale is None else float(scale)
        )
    else:
        raise ValueError(f"Unsupported mode {mode!r}; expected 'relu' or 'dot'")

    k_tot = max(0, min(int(top_sboxes), n_valid))
    frac = min(1.0, max(0.0, float(ub_frac)))
    k_u = int(round(k_tot * frac))
    k_m = k_tot - k_u

    parts = []
    if sink_sboxes > 0:
        parts.append(np.arange(0, min(int(sink_sboxes), n_valid), dtype=np.int32))
    if k_u > 0:
        parts.append(_rank_interleaved_topk(ub_sc, k_u))
    if k_m > 0:
        parts.append(_rank_interleaved_topk(mid_sc, k_m))
    if local_sboxes > 0:
        anchor = n_valid if current_sbox is None else min(n_valid, int(current_sbox))
        loc_lo = max(0, anchor - int(local_sboxes))
        if loc_lo < n_valid:
            parts.append(np.arange(loc_lo, n_valid, dtype=np.int32))

    if not parts:
        return np.empty((0,), dtype=np.int32)
    return np.unique(np.concatenate(parts)).astype(np.int32, copy=False)


def select_candidate_mla_sboxes_chunk(
    q_nope_abs: np.ndarray,
    q_pe: np.ndarray,
    c_sboxes: PackedKeySBoxes,
    pe_sboxes: PackedKeySBoxes,
    *,
    top_sboxes: int = 128,
    q_block_size: int = 32,
    ub_frac: float = 0.5,
    sink_sboxes: int = 8,
    local_sboxes: int = 4,
    current_sbox: Optional[int] = None,
    max_sbox_exclusive: Optional[int] = None,
    scale: float = 1.0,
) -> np.ndarray:
    """Non-causal chunk-union selector for absorbed-MLA ``(c_KV, k_pe)`` super-boxes.

    Mirrors ``select_candidate_sboxes_chunk`` using ``qbox_score_mla_numpy`` so
    multi-token absorbed-MLA prefill chunks (``S > 1``) cover 100% of query
    tokens without stride-sampling blind spots. Returns a sorted 1D ``int32``
    array of unique candidate super-box indices.
    """
    if c_sboxes.n_sboxes != pe_sboxes.n_sboxes:
        raise ValueError(
            f"c_sboxes.n_sboxes ({c_sboxes.n_sboxes}) != pe_sboxes.n_sboxes ({pe_sboxes.n_sboxes})"
        )
    if c_sboxes.sbox_size != pe_sboxes.sbox_size:
        raise ValueError(
            f"c_sboxes.sbox_size ({c_sboxes.sbox_size}) != pe_sboxes.sbox_size ({pe_sboxes.sbox_size})"
        )
    if c_sboxes.n_keys != pe_sboxes.n_keys:
        raise ValueError(
            f"c_sboxes.n_keys ({c_sboxes.n_keys}) != pe_sboxes.n_keys ({pe_sboxes.n_keys})"
        )
    if not math.isfinite(float(scale)) or float(scale) < 0.0:
        raise ValueError(f"scale must be finite and nonnegative, got {scale!r}")
    if q_nope_abs.ndim not in (2, 3) or q_pe.ndim not in (2, 3):
        raise ValueError(
            f"q_nope_abs and q_pe must be 2D (S, D) or 3D (H, S, D); "
            f"got ndim={q_nope_abs.ndim} and {q_pe.ndim}"
        )
    h_nope = 1 if q_nope_abs.ndim == 2 else q_nope_abs.shape[0]
    h_pe = 1 if q_pe.ndim == 2 else q_pe.shape[0]
    if h_nope != h_pe:
        raise ValueError(f"q_nope_abs heads ({h_nope}) != q_pe heads ({h_pe})")
    if q_nope_abs.shape[-2] != q_pe.shape[-2]:
        raise ValueError(
            f"q_nope_abs seq len ({q_nope_abs.shape[-2]}) != q_pe seq len ({q_pe.shape[-2]})"
        )
    n_sb = c_sboxes.n_sboxes
    n_valid = n_sb if max_sbox_exclusive is None else max(0, min(n_sb, int(max_sbox_exclusive)))
    if n_valid == 0:
        return np.empty((0,), dtype=np.int32)

    c_view: Union[PackedKeySBoxes, Tuple[np.ndarray, np.ndarray, np.ndarray]] = (
        (c_sboxes.bmin[:n_valid], c_sboxes.bmax[:n_valid], c_sboxes.bscale[:n_valid])
        if n_valid < n_sb
        else c_sboxes
    )
    pe_view: Union[PackedKeySBoxes, Tuple[np.ndarray, np.ndarray, np.ndarray]] = (
        (pe_sboxes.bmin[:n_valid], pe_sboxes.bmax[:n_valid], pe_sboxes.bscale[:n_valid])
        if n_valid < n_sb
        else pe_sboxes
    )

    ub_sc, mid_sc = qbox_score_mla_numpy(
        q_nope_abs, q_pe, c_view, pe_view, q_block_size=q_block_size, scale=scale
    )

    k_tot = max(0, min(int(top_sboxes), n_valid))
    frac = min(1.0, max(0.0, float(ub_frac)))
    k_u = int(round(k_tot * frac))
    k_m = k_tot - k_u

    parts = []
    if sink_sboxes > 0:
        parts.append(np.arange(0, min(int(sink_sboxes), n_valid), dtype=np.int32))
    if k_u > 0:
        parts.append(_rank_interleaved_topk(ub_sc, k_u))
    if k_m > 0:
        parts.append(_rank_interleaved_topk(mid_sc, k_m))
    if local_sboxes > 0:
        anchor = n_valid if current_sbox is None else max(0, min(n_valid, int(current_sbox)))
        loc_lo = max(0, anchor - int(local_sboxes))
        if loc_lo < n_valid:
            parts.append(np.arange(loc_lo, n_valid, dtype=np.int32))

    if not parts:
        return np.empty((0,), dtype=np.int32)
    return np.unique(np.concatenate(parts)).astype(np.int32, copy=False)


# ---------------------------------------------------------------------------
# Optional PyTorch CPU / CUDA Helpers (guarded under optional torch import)
# ---------------------------------------------------------------------------


def _require_torch() -> Any:
    if not _HAS_TORCH or torch is None:
        raise ImportError("PyTorch is required for qbox_*_torch helpers (install `torch`).")
    return torch


def build_query_boxes_torch(
    queries: Any,
    q_block_size: int = 32,
) -> Tuple[Any, Any]:
    """PyTorch CPU/CUDA equivalent of ``build_query_boxes``."""
    t = _require_torch()
    qb = int(q_block_size)
    if qb <= 0:
        raise ValueError(f"q_block_size must be positive, got {qb}")

    q = queries
    squeeze = False
    if q.ndim == 2:
        squeeze = True
        q = q.unsqueeze(0)
    elif q.ndim != 3:
        raise ValueError(f"build_query_boxes_torch expects 2D (S, D) or 3D (H, S, D), got {tuple(q.shape)}")

    h, s, d = q.shape
    compute_dtype = t.float64 if q.dtype == t.float64 else t.float32
    q = q.to(dtype=compute_dtype)
    if s == 0:
        empty = t.empty((h, 0, d), dtype=compute_dtype, device=q.device)
        return (empty[0], empty[0]) if squeeze else (empty, empty)

    n_full = s // qb
    rem = s % qb
    lo_parts = []
    hi_parts = []
    if n_full > 0:
        full = q[:, : n_full * qb, :].reshape(h, n_full, qb, d)
        lo_parts.append(full.amin(dim=2))
        hi_parts.append(full.amax(dim=2))
    if rem > 0:
        tail = q[:, n_full * qb :, :]
        lo_parts.append(tail.amin(dim=1, keepdim=True))
        hi_parts.append(tail.amax(dim=1, keepdim=True))

    q_lo = lo_parts[0] if len(lo_parts) == 1 else t.cat(lo_parts, dim=1)
    q_hi = hi_parts[0] if len(hi_parts) == 1 else t.cat(hi_parts, dim=1)
    if squeeze:
        return q_lo[0], q_hi[0]
    return q_lo, q_hi


def _safe_l2_norm_torch(x: Any) -> Any:
    """Underflow- and overflow-safe L2 norm along the last axis in float64."""
    t = _require_torch()
    xf = x.to(dtype=t.float64)
    ax = xf.abs()
    m = ax.amax(dim=-1, keepdim=True)
    safe_m = t.where((m > 0.0) & t.isfinite(m), m, t.ones_like(m))
    scaled = ax / safe_m
    return m.squeeze(-1) * t.sqrt((scaled * scaled).sum(dim=-1))


def qbox_ub_torch(
    q_lo: Any,
    q_hi: Any,
    k_lo: Any,
    k_hi: Any,
    *,
    k_scale: Optional[Any] = None,
) -> Any:
    """PyTorch CPU/CUDA exact 4-GEMM Double-Sided Interval Query-Box x Key-Box Upper Bound.

    Uses ONLY 4 batched ``torch.matmul`` calls on ``q_lo.device`` with zero 4D intermediate
    allocation. Preserves ``float64`` if any input is ``float64``, else computes in ``float32``.
    """
    t = _require_torch()
    use_f64 = any(x.dtype == t.float64 for x in (q_lo, q_hi, k_lo, k_hi))
    dt = t.float64 if use_f64 else t.float32
    dev = q_lo.device

    ql = q_lo.to(device=dev, dtype=dt)
    qh = q_hi.to(device=dev, dtype=dt)
    kl = k_lo.to(device=dev, dtype=dt)
    kh = k_hi.to(device=dev, dtype=dt)

    if ql.shape != qh.shape:
        raise ValueError(f"q_lo shape {tuple(ql.shape)} != q_hi shape {tuple(qh.shape)}")
    if kl.shape != kh.shape:
        raise ValueError(f"k_lo shape {tuple(kl.shape)} != k_hi shape {tuple(kh.shape)}")
    if ql.ndim < 2 or kl.ndim < 2:
        raise ValueError(f"Expected >= 2D tensors, got q={tuple(ql.shape)}, k={tuple(kl.shape)}")
    if ql.shape[-1] != kl.shape[-1]:
        raise ValueError(f"Feature dim mismatch: q={ql.shape[-1]} vs k={kl.shape[-1]}")
    if bool((ql > qh).any().item()):
        raise ValueError("qbox_ub_torch requires q_lo <= q_hi elementwise")
    if bool((kl > kh).any().item()):
        raise ValueError("qbox_ub_torch requires k_lo <= k_hi elementwise")

    q_hi_pos = t.clamp(qh, min=0.0)
    q_lo_neg = t.clamp(ql, max=0.0)
    q_lo_pos = t.clamp(ql, min=0.0)
    q_hi_neg = t.clamp(qh, max=0.0)

    k_hi_pos_t = t.clamp(kh, min=0.0).transpose(-1, -2)
    k_lo_neg_t = t.clamp(kl, max=0.0).transpose(-1, -2)
    k_hi_neg_t = t.clamp(kh, max=0.0).transpose(-1, -2)
    k_lo_pos_t = t.clamp(kl, min=0.0).transpose(-1, -2)

    ub = (
        t.matmul(q_hi_pos, k_hi_pos_t)
        + t.matmul(q_lo_neg, k_lo_neg_t)
        + t.matmul(q_lo_pos, k_hi_neg_t)
        + t.matmul(q_hi_neg, k_lo_pos_t)
    )
    d = int(ql.shape[-1])
    c_d = float((d + 4) * (2.0 ** -51 if use_f64 else 2.0 ** -22))
    q_box_max_l2 = _safe_l2_norm_torch(t.maximum(ql.abs(), qh.abs()))
    k_box_max_l2 = _safe_l2_norm_torch(t.maximum(kl.abs(), kh.abs()))
    if k_scale is not None:
        ks_f64 = k_scale.to(device=dev, dtype=t.float64)
        if bool((ks_f64 < 0.0).any().item()):
            raise ValueError("qbox_ub_torch requires nonnegative k_scale")
        ks = ks_f64.to(dtype=dt)
        ub = ub * ks.unsqueeze(-2)
        k_box_max_l2 = k_box_max_l2 * ks_f64
    margin = (c_d * (q_box_max_l2.unsqueeze(-1) * k_box_max_l2.unsqueeze(-2))).to(dtype=dt)
    ub = ub + margin
    return ub


def qbox_mid_torch(
    q_lo: Any,
    q_hi: Any,
    k_lo: Any,
    k_hi: Any,
    *,
    k_scale: Optional[Any] = None,
) -> Any:
    """PyTorch CPU/CUDA Dual-Channel Midpoint score ``Q_mid @ K_mid.T * k_scale``."""
    t = _require_torch()
    use_f64 = any(x.dtype == t.float64 for x in (q_lo, q_hi, k_lo, k_hi))
    dt = t.float64 if use_f64 else t.float32
    dev = q_lo.device

    q_mid = 0.5 * (q_lo.to(device=dev, dtype=dt) + q_hi.to(device=dev, dtype=dt))
    k_mid = 0.5 * (k_lo.to(device=dev, dtype=dt) + k_hi.to(device=dev, dtype=dt))
    mid = t.matmul(q_mid, k_mid.transpose(-1, -2))
    if k_scale is not None:
        mid = mid * k_scale.to(device=dev, dtype=dt).unsqueeze(-2)
    return mid


def qbox_score_relu_torch(
    queries: Any,
    bmin: Any,
    bmax: Any,
    bscale: Optional[Any] = None,
    *,
    q_block_size: int = 32,
    inv_sqrt_d: Optional[float] = None,
) -> Tuple[Any, Any]:
    """PyTorch CPU/CUDA Qwen4 ``QSAIndexer`` exact ReLU-summed QBox Dual-Channel scores."""
    t = _require_torch()
    q = queries.unsqueeze(0) if queries.ndim == 2 else queries
    d = int(q.shape[-1])
    scale = (1.0 / math.sqrt(d)) if inv_sqrt_d is None else float(inv_sqrt_d)
    q_lo, q_hi = build_query_boxes_torch(q, q_block_size=q_block_size)
    ub_h = qbox_ub_torch(q_lo, q_hi, bmin, bmax, k_scale=bscale)
    mid_h = qbox_mid_torch(q_lo, q_hi, bmin, bmax, k_scale=bscale)
    ub_base = t.clamp(ub_h, min=0.0).sum(dim=0) * scale
    eps = 2.0 ** -51 if ub_base.dtype == t.float64 else 2.0 ** -22
    sum_guard = float((int(q.shape[0]) + 2) * eps)
    return ub_base + sum_guard * ub_base.abs(), t.clamp(mid_h, min=0.0).sum(dim=0) * scale


def qbox_score_dot_torch(
    queries: Any,
    bmin: Any,
    bmax: Any,
    bscale: Optional[Any] = None,
    *,
    q_block_size: int = 32,
    scale: float = 1.0,
) -> Tuple[Any, Any]:
    """PyTorch CPU/CUDA Dot-Product / GQA / MLA exact QBox Dual-Channel scores."""
    t = _require_torch()
    q = queries.unsqueeze(0) if queries.ndim == 2 else queries
    q_lo, q_hi = build_query_boxes_torch(q, q_block_size=q_block_size)
    ub_h = qbox_ub_torch(q_lo, q_hi, bmin, bmax, k_scale=bscale)
    mid_h = qbox_mid_torch(q_lo, q_hi, bmin, bmax, k_scale=bscale)
    ub_base = ub_h.amax(dim=0) * float(scale)
    eps = 2.0 ** -51 if ub_base.dtype == t.float64 else 2.0 ** -22
    return ub_base + float(4.0 * eps) * ub_base.abs(), mid_h.amax(dim=0) * float(scale)


# ---------------------------------------------------------------------------
# HorizonKV v0.4.0: Higham-Certified Clustered Sphere+Box Exact Index
# ---------------------------------------------------------------------------


def _nextafter_up_f32(x: np.ndarray) -> np.ndarray:
    """Bump every finite element upward by 1 float32 ULP (outward rounding guard)."""
    x32 = np.asarray(x, dtype=np.float32)
    return np.nextafter(x32, np.float32(np.inf))


def _fast_spherical_kmeans(
    keys: np.ndarray,
    n_clusters: int,
    *,
    n_iters: int = 8,
    seed: int = 2026,
    sample_cap: int = 65536,
) -> np.ndarray:
    """Fast BLAS-vectorized spherical k-means assignment on L2-normalized keys -> `(N,)` int32 labels."""
    n, d = int(keys.shape[0]), int(keys.shape[1])
    k = max(1, min(int(n_clusters), n))
    if k == 1:
        return np.zeros((n,), dtype=np.int32)
    if k == n:
        return np.arange(n, dtype=np.int32)

    kf = np.ascontiguousarray(keys, dtype=np.float32)
    norms = np.linalg.norm(kf, axis=1, keepdims=True)
    safe_norms = np.where(norms > np.float32(1e-12), norms, np.float32(1.0))
    unit = kf / safe_norms

    rng = np.random.default_rng(seed)
    # Subsample for fast centroid training when N is huge, then assign all N keys in one BLAS pass
    if n > sample_cap:
        fit_idx = rng.choice(n, size=sample_cap, replace=False)
        fit_u = np.ascontiguousarray(unit[fit_idx], dtype=np.float32)
    else:
        fit_u = unit

    n_fit = int(fit_u.shape[0])
    # Deterministic spread initialization: random start + greedy farthest-cosine seeding on a probe subset
    probe_n = min(n_fit, max(k * 8, 2048))
    probe_idx = rng.choice(n_fit, size=probe_n, replace=False) if n_fit > probe_n else np.arange(n_fit)
    probe = fit_u[probe_idx]
    cents = np.empty((k, d), dtype=np.float32)
    first = int(rng.integers(0, probe_n))
    cents[0] = probe[first]
    max_sim = probe @ cents[0]
    for ci in range(1, k):
        # Farthest cosine distance = smallest max similarity to any chosen centroid
        nxt = int(np.argmin(max_sim))
        cents[ci] = probe[nxt]
        sim_new = probe @ cents[ci]
        max_sim = np.maximum(max_sim, sim_new)

    batch_sz = 8192
    for _ in range(max(1, int(n_iters))):
        sums = np.zeros((k, d), dtype=np.float64)
        counts = np.zeros((k,), dtype=np.int64)
        for s0 in range(0, n_fit, batch_sz):
            s1 = min(s0 + batch_sz, n_fit)
            u_b = fit_u[s0:s1]
            lbl = np.argmax(u_b @ cents.T, axis=1)
            np.add.at(sums, lbl, u_b.astype(np.float64))
            np.add.at(counts, lbl, 1)
        non_empty = counts > 0
        if np.any(non_empty):
            c_new = sums[non_empty]
            cn = np.linalg.norm(c_new, axis=1, keepdims=True)
            cn = np.where(cn > 1e-12, cn, 1.0)
            cents[non_empty] = (c_new / cn).astype(np.float32)
        if not np.all(non_empty):
            # Re-seed any empty cluster to a random point
            empty_ids = np.flatnonzero(~non_empty)
            repl = rng.choice(n_fit, size=empty_ids.size, replace=False)
            cents[empty_ids] = fit_u[repl]

    # Final exact assignment of ALL N keys (batched BLAS GEMM)
    labels = np.empty((n,), dtype=np.int32)
    for s0 in range(0, n, batch_sz):
        s1 = min(s0 + batch_sz, n)
        labels[s0:s1] = np.argmax(unit[s0:s1] @ cents.T, axis=1).astype(np.int32)
    return labels


@dataclass
class ClusteredBallBoxIndex:
    """Higham-certified Clustered Sphere+Box exact top-K index (`min(ball_ub, box_ub)` + subset-sum joint ball).

    Solves the high-dimensional temporal bounding-box curse where temporally contiguous
    key groups span the entire hypersphere and prune 0% of candidates. By clustering keys
    into tight directional cells and storing BOTH:
      1. Exact float32 Euclidean centroid `centroids[c]` + outward-rounded radius
         `radii[c] >= max_{i in C_c} ||k_i - centroids[c]||_2`, and
      2. Exact outward-rounded int8 coordinate box `(bmin[c], bmax[c], bscale[c])`,
    every query enjoys a provably zero-underestimation upper bound:
      - Dot-product / GQA / MLA:
          UB(q, c) = min(UB_ball(q, c), UB_box(q, c))
      - Multi-head ReLU (Qwen4 `QSAIndexer`, exact for H <= 8 via all 2^H subset sums):
          sum_h ReLU(<q_h, k>) = max_{S subset [H]} <sum_{h in S} q_h, k>
                               <= max_{S subset [H]} (<q_S, mu_c> + ||q_S||_2 * R_c + eps_S)
        intersected with sum_h ReLU(min(UB_ball(q_h, c), UB_box(q_h, c))).

    Branch-and-bound search over clusters is mathematically certified to return the EXACT
    brute-force top-K key indices and scores (0.000000 top-K error, 0 false negatives).
    """

    keys: np.ndarray            # (N, D) float32 clustered in CSR order
    orig_indices: np.ndarray    # (N,) int32 mapping CSR slot -> original key position
    offsets: np.ndarray         # (M + 1,) int32 CSR cluster offsets
    centroids: np.ndarray       # (M, D) float32 exact cluster means
    centroid_l2: np.ndarray     # (M,) float64 ||centroids[c]||_2
    radii: np.ndarray           # (M,) float32 outward-rounded max ||k - mu_c||_2
    bmin: np.ndarray            # (M, D) int8 outward-rounded coordinate box min
    bmax: np.ndarray            # (M, D) int8 outward-rounded coordinate box max
    bscale: np.ndarray          # (M,) float16 outward-rounded coordinate box scale
    box_max_l2: np.ndarray      # (M,) float64 ||max(|bmin|, |bmax|)||_2 * bscale

    @property
    def n_keys(self) -> int:
        return int(self.keys.shape[0])

    @property
    def dim(self) -> int:
        return int(self.keys.shape[1])

    @property
    def n_clusters(self) -> int:
        return int(self.centroids.shape[0])

    @property
    def index_bytes(self) -> int:
        """Bytes of cluster metadata (centroids + radii + boxes + CSR offsets, excluding raw keys)."""
        return int(
            self.centroids.nbytes
            + self.radii.nbytes
            + self.bmin.nbytes
            + self.bmax.nbytes
            + self.bscale.nbytes
            + self.offsets.nbytes
        )

    def upper_bounds_dot(self, q: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Compute certified `UB(q, c) = min(UB_ball, UB_box)` and centroid score `<q, mu_c>`.

        Accepts 1D `(D,)` or 2D `(Q, D)` float32 queries. Returns `(ub, cent_score)` of shape
        `(M,)` for 1D `q` or `(Q, M)` for 2D `q`.
        """
        q_arr = np.asarray(q, dtype=np.float32)
        squeeze = q_arr.ndim == 1
        q2 = q_arr[None, :] if squeeze else q_arr
        if q2.ndim != 2 or int(q2.shape[1]) != self.dim:
            raise ValueError(f"Expected query shape (D,) or (Q, {self.dim}), got {q_arr.shape}")

        m = self.n_clusters
        if m == 0:
            empty = np.empty((0,), dtype=np.float32) if squeeze else np.empty((int(q2.shape[0]), 0), dtype=np.float32)
            return empty, empty.copy()

        d = self.dim
        c_d = float((d + 4) * (2.0 ** -22))
        q_l2 = _safe_l2_norm_numpy(q2, out_dtype=np.dtype(np.float64))  # (Q,)

        # 1. Exact Cauchy-Schwarz Ball Bound: <q, mu_c> + ||q||_2 * (R_c + c_D * ||mu_c||_2) + add_guard
        cent_dot = np.matmul(q2, self.centroids.T)  # (Q, M) float32
        ball_rad64 = q_l2[:, None] * (self.radii.astype(np.float64)[None, :] + c_d * self.centroid_l2[None, :])
        ball_base = cent_dot.astype(np.float64) + ball_rad64
        # Outward guard for float64 -> float32 cast & final rounding
        ball_ub = _nextafter_up_f32((ball_base + (4.0 * (2.0 ** -22)) * np.abs(ball_base)).astype(np.float32))

        # 2. Exact Axis-Aligned Box Bound: (q^+ @ bmax.T + q^- @ bmin.T) * bscale + Higham margin
        q_pos = np.maximum(q2, np.float32(0.0))
        q_neg = np.minimum(q2, np.float32(0.0))
        box_raw = (
            np.matmul(q_pos, self.bmax.astype(np.float32).T)
            + np.matmul(q_neg, self.bmin.astype(np.float32).T)
        ) * self.bscale.astype(np.float32)[None, :]
        box_margin = (c_d * (q_l2[:, None] * self.box_max_l2[None, :])).astype(np.float32)
        box_ub = _nextafter_up_f32(box_raw + box_margin)

        ub = np.minimum(ball_ub, box_ub)
        if squeeze:
            return ub[0], cent_dot[0]
        return ub, cent_dot

    def upper_bounds_relu_multihead(
        self,
        q_heads: np.ndarray,  # (H, D) float32
        *,
        inv_sqrt_d: Optional[float] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Compute Higham-certified multi-head ReLU upper bound `sum_h ReLU(<q_h, k>) * inv_sqrt_d`.

        Intersects two provably sound upper bounds:
          1. Per-head intersected Ball+Box bound: `sum_h ReLU(min(UB_ball(q_h, c), UB_box(q_h, c)))`
          2. Exact Joint Subset-Sum Ball bound (for `H <= 8`, e.g., Qwen4 `H_idx = 4` -> 15 subsets):
             `max_{S subset [H]} (<sum_{h in S} q_h, mu_c> + ||sum_{h in S} q_h||_2 * R_c + eps_S)`
             which cuts the multi-head Cauchy-Schwarz radius penalty by up to `sqrt(H)`!
        """
        qh = np.asarray(q_heads, dtype=np.float32)
        if qh.ndim != 2 or int(qh.shape[1]) != self.dim:
            raise ValueError(f"Expected q_heads shape (H, {self.dim}), got {qh.shape}")
        h = int(qh.shape[0])
        m = self.n_clusters
        scale = (1.0 / math.sqrt(self.dim)) if inv_sqrt_d is None else float(inv_sqrt_d)
        if m == 0 or h == 0:
            z = np.zeros((m,), dtype=np.float32)
            return z, z.copy()

        # Bound 1: Per-head intersected Ball+Box ReLU sum
        ub_h, cent_h = self.upper_bounds_dot(qh)  # (H, M)
        per_head_sum = np.maximum(ub_h, np.float32(0.0)).sum(axis=0, dtype=np.float64) * scale
        eps32 = 2.0 ** -22
        per_head_ub = _nextafter_up_f32((per_head_sum * (1.0 + (h + 2) * eps32)).astype(np.float32))
        cent_score = (np.maximum(cent_h, np.float32(0.0)).sum(axis=0) * np.float32(scale)).astype(np.float32)

        # Bound 2: Exact Joint Subset-Sum Ball bound for H <= 8 (15 subsets for Qwen4 H=4!)
        if 1 < h <= 8:
            n_sub = (1 << h) - 1
            q_sub = np.empty((n_sub, self.dim), dtype=np.float32)
            delta_q_l2 = np.empty((n_sub,), dtype=np.float64)
            for mask in range(1, 1 << h):
                acc = np.zeros((self.dim,), dtype=np.float64)
                for bit in range(h):
                    if mask & (1 << bit):
                        acc += qh[bit].astype(np.float64)
                q_s = acc.astype(np.float32)
                q_sub[mask - 1] = q_s
                delta_q_l2[mask - 1] = float(np.linalg.norm(acc - q_s.astype(np.float64)))
            q_sub_ub_all, _ = self.upper_bounds_dot(q_sub)  # (2^H - 1, M)
            # Exact additive guard for float64->float32 query-sum rounding (sound even under cancellation!)
            k_max_l2 = self.centroid_l2 + self.radii.astype(np.float64)
            add_err = delta_q_l2[:, None] * k_max_l2[None, :]
            sub_max = np.maximum((q_sub_ub_all.astype(np.float64) + add_err).max(axis=0), 0.0) * scale
            joint_ub = _nextafter_up_f32((sub_max * (1.0 + (2 * h + 4) * eps32)).astype(np.float32))
            ub = np.minimum(per_head_ub, joint_ub)
        else:
            ub = per_head_ub

        return ub, cent_score

    def search_exact_topk_dot(
        self,
        q: np.ndarray,
        k: int,
        *,
        init_clusters: int = 8,
        batch_clusters: int = 8,
    ) -> Tuple[np.ndarray, np.ndarray, dict[str, Any]]:
        """Branch-and-bound certified exact top-K dot-product search (0.000000 error vs brute force)."""
        q1 = np.asarray(q, dtype=np.float32).reshape(self.dim)
        n = self.n_keys
        k_eff = max(0, min(int(k), n))
        if k_eff == 0:
            return np.empty((0,), dtype=np.int32), np.empty((0,), dtype=np.float32), {
                "clusters_total": self.n_clusters,
                "clusters_evaluated": 0,
                "clusters_pruned": self.n_clusters,
                "keys_evaluated": 0,
                "keys_pruned": n,
                "key_prune_ratio": 1.0 if n > 0 else 0.0,
            }

        ub, cent_sc = self.upper_bounds_dot(q1)
        return self._branch_and_bound_search(
            ub=ub,
            cent_sc=cent_sc,
            k_eff=k_eff,
            score_fn=lambda k_mat: np.matmul(k_mat, q1),
            init_clusters=init_clusters,
            batch_clusters=batch_clusters,
        )

    def search_exact_topk_relu(
        self,
        q_heads: np.ndarray,
        k: int,
        *,
        inv_sqrt_d: Optional[float] = None,
        init_clusters: int = 8,
        batch_clusters: int = 8,
    ) -> Tuple[np.ndarray, np.ndarray, dict[str, Any]]:
        """Branch-and-bound certified exact top-K Qwen4 ReLU-summed search (0.000000 error vs brute force)."""
        qh = np.asarray(q_heads, dtype=np.float32)
        if qh.ndim != 2 or int(qh.shape[1]) != self.dim:
            raise ValueError(f"Expected q_heads shape (H, {self.dim}), got {qh.shape}")
        scale = np.float32((1.0 / math.sqrt(self.dim)) if inv_sqrt_d is None else float(inv_sqrt_d))
        n = self.n_keys
        k_eff = max(0, min(int(k), n))
        if k_eff == 0:
            return np.empty((0,), dtype=np.int32), np.empty((0,), dtype=np.float32), {
                "clusters_total": self.n_clusters,
                "clusters_evaluated": 0,
                "clusters_pruned": self.n_clusters,
                "keys_evaluated": 0,
                "keys_pruned": n,
                "key_prune_ratio": 1.0 if n > 0 else 0.0,
            }

        ub, cent_sc = self.upper_bounds_relu_multihead(qh, inv_sqrt_d=float(scale))
        qh_t = np.ascontiguousarray(qh.T)

        def _score_relu(k_mat: np.ndarray) -> np.ndarray:
            dots = np.matmul(k_mat, qh_t)  # (N_sub, H)
            return np.maximum(dots, np.float32(0.0)).sum(axis=1) * scale

        return self._branch_and_bound_search(
            ub=ub,
            cent_sc=cent_sc,
            k_eff=k_eff,
            score_fn=_score_relu,
            init_clusters=init_clusters,
            batch_clusters=batch_clusters,
        )

    def _branch_and_bound_search(
        self,
        *,
        ub: np.ndarray,
        cent_sc: np.ndarray,
        k_eff: int,
        score_fn: Any,
        init_clusters: int,
        batch_clusters: int,
    ) -> Tuple[np.ndarray, np.ndarray, dict[str, Any]]:
        m = self.n_clusters
        visited = np.zeros((m,), dtype=np.bool_)
        best_scores = np.empty((0,), dtype=np.float32)
        best_indices = np.empty((0,), dtype=np.int32)
        keys_eval = 0
        clusters_eval = 0

        def _eval_cluster_batch(cids: np.ndarray) -> float:
            nonlocal best_scores, best_indices, keys_eval, clusters_eval
            if cids.size == 0:
                return float(best_scores[-1]) if best_scores.size >= k_eff else float("-inf")
            # Gather contiguous CSR slices for this batch of clusters
            slices_k: list[np.ndarray] = []
            slices_i: list[np.ndarray] = []
            for c in cids.tolist():
                if visited[c]:
                    continue
                visited[c] = True
                clusters_eval += 1
                s0, s1 = int(self.offsets[c]), int(self.offsets[c + 1])
                if s1 > s0:
                    slices_k.append(self.keys[s0:s1])
                    slices_i.append(self.orig_indices[s0:s1])
            if not slices_k:
                return float(best_scores[-1]) if best_scores.size >= k_eff else float("-inf")
            k_mat = slices_k[0] if len(slices_k) == 1 else np.concatenate(slices_k, axis=0)
            i_vec = slices_i[0] if len(slices_i) == 1 else np.concatenate(slices_i, axis=0)
            keys_eval += int(i_vec.size)
            sc = np.asarray(score_fn(k_mat), dtype=np.float32)

            if best_scores.size == 0:
                cand_s, cand_i = sc, i_vec
            else:
                cand_s = np.concatenate([best_scores, sc], axis=0)
                cand_i = np.concatenate([best_indices, i_vec], axis=0)

            if cand_s.size > k_eff:
                # Deterministic tie-breaking on (-score, index) when scores tie!
                part = np.argpartition(-cand_s, k_eff - 1)[:k_eff]
                # Keep any ties equal to the k_eff-th threshold so tie-breaking is exact
                thresh_val = float(cand_s[part].min())
                keep_mask = cand_s >= thresh_val
                if int(keep_mask.sum()) <= k_eff:
                    cand_s = cand_s[part]
                    cand_i = cand_i[part]
                else:
                    ks = cand_s[keep_mask]
                    ki = cand_i[keep_mask]
                    order = np.lexsort((ki, -ks))[:k_eff]
                    cand_s = ks[order]
                    cand_i = ki[order]
            order = np.lexsort((cand_i, -cand_s))
            best_scores = cand_s[order]
            best_indices = cand_i[order]
            return float(best_scores[-1]) if best_scores.size >= k_eff else float("-inf")

        # Phase 1: Seed high threshold tau_k by evaluating top centroid-ranked clusters first!
        n_init = max(1, min(int(init_clusters), m))
        cent_order = np.argsort(-cent_sc, kind="stable")
        # Ensure we collect at least k_eff keys in Phase 1 before pruning
        seed_list: list[int] = []
        seed_keys = 0
        for c in cent_order.tolist():
            seed_list.append(c)
            seed_keys += int(self.offsets[c + 1] - self.offsets[c])
            if len(seed_list) >= n_init and seed_keys >= k_eff:
                break
        tau = _eval_cluster_batch(np.array(seed_list, dtype=np.int32))

        # Phase 2: Certified branch-and-bound over remaining clusters sorted by descending UB!
        rem_mask = (~visited) & (ub >= np.float32(tau))
        if np.any(rem_mask):
            rem_ids = np.flatnonzero(rem_mask).astype(np.int32)
            rem_ids = rem_ids[np.argsort(-ub[rem_ids], kind="stable")]
            bsz = max(1, int(batch_clusters))
            pos = 0
            n_rem = int(rem_ids.size)
            while pos < n_rem:
                # Exact stopping theorem: since rem_ids is sorted by descending UB,
                # once ub[rem_ids[pos]] < tau, ZERO remaining clusters can enter top-K!
                if float(ub[rem_ids[pos]]) < tau:
                    break
                end = min(pos + bsz, n_rem)
                # Trim tail of batch that already falls strictly below tau
                while end > pos and float(ub[rem_ids[end - 1]]) < tau:
                    end -= 1
                if end <= pos:
                    break
                tau = _eval_cluster_batch(rem_ids[pos:end])
                pos = end

        n_total = self.n_keys
        stats = {
            "clusters_total": m,
            "clusters_evaluated": clusters_eval,
            "clusters_pruned": m - clusters_eval,
            "cluster_prune_ratio": round(1.0 - float(clusters_eval) / max(1, m), 6),
            "keys_total": n_total,
            "keys_evaluated": keys_eval,
            "keys_pruned": n_total - keys_eval,
            "key_prune_ratio": round(1.0 - float(keys_eval) / max(1, n_total), 6),
            "tau_k": float(tau),
        }
        return best_indices, best_scores, stats


def build_clustered_ball_box_index(
    keys: np.ndarray,
    *,
    n_clusters: Optional[int] = None,
    target_cluster_size: int = 32,
    n_iters: int = 8,
    seed: int = 2026,
) -> ClusteredBallBoxIndex:
    """Build a Higham-certified `ClusteredBallBoxIndex` over `(N, D)` keys.

    Groups keys by directional similarity via BLAS-vectorized spherical k-means, then computes
    exact outward-rounded Euclidean ball `(centroid, radius)` AND int8 coordinate box
    `(bmin, bmax, bscale)` per non-empty cluster.
    """
    k_raw = np.asarray(keys)
    if k_raw.ndim != 2:
        raise ValueError(f"build_clustered_ball_box_index expects 2D (N, D) keys, got {k_raw.shape}")
    if not np.all(np.isfinite(k_raw)):
        raise ValueError("build_clustered_ball_box_index received non-finite key values")
    kf = np.ascontiguousarray(k_raw, dtype=np.float32)
    n, d = int(kf.shape[0]), int(kf.shape[1])
    if n == 0:
        return ClusteredBallBoxIndex(
            keys=np.empty((0, d), dtype=np.float32),
            orig_indices=np.empty((0,), dtype=np.int32),
            offsets=np.zeros((1,), dtype=np.int32),
            centroids=np.empty((0, d), dtype=np.float32),
            centroid_l2=np.empty((0,), dtype=np.float64),
            radii=np.empty((0,), dtype=np.float32),
            bmin=np.empty((0, d), dtype=np.int8),
            bmax=np.empty((0, d), dtype=np.int8),
            bscale=np.empty((0,), dtype=np.float16),
            box_max_l2=np.empty((0,), dtype=np.float64),
        )

    eff_k = (
        max(1, min(int(n_clusters), n))
        if n_clusters is not None
        else max(1, min(n, (n + max(1, int(target_cluster_size)) - 1) // max(1, int(target_cluster_size))))
    )
    labels = _fast_spherical_kmeans(kf, eff_k, n_iters=n_iters, seed=seed)

    # Compact non-empty clusters into contiguous CSR layout
    order = np.argsort(labels, kind="stable").astype(np.int32)
    sorted_lbls = labels[order]
    uniq_lbls, counts = np.unique(sorted_lbls, return_counts=True)
    m = int(uniq_lbls.size)

    offsets = np.zeros((m + 1,), dtype=np.int32)
    np.cumsum(counts, out=offsets[1:])
    csr_keys = np.ascontiguousarray(kf[order], dtype=np.float32)

    centroids = np.empty((m, d), dtype=np.float32)
    radii = np.empty((m,), dtype=np.float32)
    xmin = np.empty((m, d), dtype=np.float32)
    xmax = np.empty((m, d), dtype=np.float32)

    for c in range(m):
        s0, s1 = int(offsets[c]), int(offsets[c + 1])
        grp = csr_keys[s0:s1]
        # Exact float64 centroid rounded to float32, then exact float64 max Euclidean radius from that float32 centroid!
        mu32 = grp.mean(axis=0, dtype=np.float64).astype(np.float32)
        centroids[c] = mu32
        diff64 = grp.astype(np.float64) - mu32.astype(np.float64)[None, :]
        r64 = float(np.sqrt(np.sum(diff64 * diff64, axis=1)).max()) if s1 > s0 else 0.0
        # Outward-round radius to float32 so float64(radii[c]) >= true max ||k_i - mu32||_2 ALWAYS!
        r32 = np.float32(r64)
        if float(r32) < r64:
            r32 = np.nextafter(r32, np.float32(np.inf))
        radii[c] = np.nextafter(r32, np.float32(np.inf)) if r64 > 0.0 else np.float32(0.0)
        xmin[c] = grp.min(axis=0)
        xmax[c] = grp.max(axis=0)

    bmin, bmax, bscale = _pack_minmax_int8(xmin, xmax)
    centroid_l2 = _safe_l2_norm_numpy(centroids, out_dtype=np.dtype(np.float64))
    box_max_l2 = (
        _safe_l2_norm_numpy(np.maximum(np.abs(bmin.astype(np.float32)), np.abs(bmax.astype(np.float32))), out_dtype=np.dtype(np.float64))
        * bscale.astype(np.float64)
    )

    return ClusteredBallBoxIndex(
        keys=csr_keys,
        orig_indices=order,
        offsets=offsets,
        centroids=centroids,
        centroid_l2=centroid_l2,
        radii=radii,
        bmin=bmin,
        bmax=bmax,
        bscale=bscale,
        box_max_l2=box_max_l2,
    )


# ---------------------------------------------------------------------------
# BrowSA Length-Calibrated Variable-Chunk Scoring & KV Page Packing
# (arXiv:2612.47797, Eqs. 2-5, Sec. 3.1-3.2, Algorithm 1 & Appendix A.3-A.5)
# ---------------------------------------------------------------------------


@dataclass
class PackedVariableKeyChunks:
    """BrowSA length-calibrated bounding boxes for variable-size key chunks.

    For each chunk ``C_j = [start_j, end_j)`` of length ``L_j = end_j - start_j``,
    stores the coordinate-wise midpoint ``b_j = (M_j + m_j) / 2`` and length-calibrated
    half-width ``u_j = (ref_len / L_j)^alpha * (M_j - m_j) / 2`` in float32.
    Setting ``alpha=0.0`` recovers the exact uncalibrated bounding-box envelope so
    ``<q, b_j> + <|q|, u_j> == <q^+, M_j> + <q^-, m_j>`` identically.
    """

    spans: np.ndarray        # (M, 2) int32 half-open [start, end)
    lengths: np.ndarray      # (M,) int32 L_j > 0
    centers: np.ndarray      # (M, D) or (H_kv, M, D) float32 b_j
    half_widths: np.ndarray  # (M, D) or (H_kv, M, D) float32 u_j
    ref_len: float
    alpha: float
    n_keys: int
    head_dim: int

    @property
    def n_chunks(self) -> int:
        return int(self.spans.shape[0])

    @property
    def n_kv_heads(self) -> Optional[int]:
        return int(self.centers.shape[0]) if self.centers.ndim == 3 else None


@dataclass
class BrowSAPackingPlan:
    """Deterministic physical KV page packing plan from BrowSA average-linkage clustering."""

    chunk_order: np.ndarray     # (M,) int32 permutation of chunk indices
    token_perm: np.ndarray      # (N,) int32 physical_slot -> logical_token_idx
    inv_token_perm: np.ndarray  # (N,) int32 logical_token_idx -> physical_slot
    page_size: int
    n_pages: int


def _validate_int_scalar(name: str, value: Any, *, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer >= {minimum}, got {value!r}")
    out = int(value)
    if out < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {out}")
    return out


def _validate_float_scalar(
    name: str, value: Any, *, minimum: float, strictly_greater: bool = False
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(f"{name} must be a finite real number, got {value!r}")
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite, got {value!r}")
    if strictly_greater:
        if out <= minimum:
            raise ValueError(f"{name} must be > {minimum}, got {out}")
    else:
        if out < minimum:
            raise ValueError(f"{name} must be >= {minimum}, got {out}")
    return out


def pack_variable_key_chunks(
    keys: np.ndarray,
    chunk_spans: Any,
    *,
    ref_len: float = 32.0,
    alpha: float = 0.25,
) -> PackedVariableKeyChunks:
    """Pack variable-length key spans into BrowSA length-calibrated chunk boxes.

    Parameters
    ----------
    keys:
        Key tensor of shape ``(N, D)`` (single head) or ``(H_kv, N, D)`` (multi-head).
    chunk_spans:
        Sequence or ``(M, 2)`` integer array of sorted, non-overlapping, non-empty
        half-open intervals ``[start, end)`` within ``[0, N]``.
    ref_len:
        Reference chunk length ``A > 0`` (BrowSA Eq. 4 default: ``32.0``).
    alpha:
        Calibration exponent ``alpha >= 0`` (BrowSA Eq. 4 default: ``0.25``;
        ``0.0`` gives exact uncalibrated bounding boxes).
    """
    ref_f = _validate_float_scalar("ref_len", ref_len, minimum=0.0, strictly_greater=True)
    alpha_f = _validate_float_scalar("alpha", alpha, minimum=0.0, strictly_greater=False)

    k_raw = np.asarray(keys)
    if k_raw.ndim not in (2, 3):
        raise ValueError(f"pack_variable_key_chunks expects 2D (N, D) or 3D (H, N, D) keys, got {k_raw.shape}")
    if not np.all(np.isfinite(k_raw)):
        raise ValueError("pack_variable_key_chunks received non-finite key values")

    if k_raw.ndim == 2:
        n_keys, head_dim = int(k_raw.shape[0]), int(k_raw.shape[1])
        has_head_axis = False
    else:
        n_kv_heads, n_keys, head_dim = int(k_raw.shape[0]), int(k_raw.shape[1]), int(k_raw.shape[2])
        if n_kv_heads <= 0:
            raise ValueError(f"pack_variable_key_chunks requires H_kv > 0, got {n_kv_heads}")
        has_head_axis = True

    spans_raw = np.asarray(chunk_spans)
    if spans_raw.size == 0:
        if spans_raw.ndim == 1 or (spans_raw.ndim == 2 and spans_raw.shape == (0, 2)):
            spans_i64 = np.empty((0, 2), dtype=np.int64)
        else:
            raise ValueError(f"chunk_spans must have shape (M, 2), got {spans_raw.shape}")
    else:
        if spans_raw.ndim != 2 or spans_raw.shape[1] != 2:
            raise ValueError(f"chunk_spans must have shape (M, 2), got {spans_raw.shape}")
        if np.issubdtype(spans_raw.dtype, np.bool_) or not np.issubdtype(spans_raw.dtype, np.integer):
            raise ValueError(f"chunk_spans must have integer dtype, got {spans_raw.dtype}")
        spans_i64 = np.ascontiguousarray(spans_raw, dtype=np.int64)

    n_chunks = int(spans_i64.shape[0])
    if n_chunks > 0:
        starts = spans_i64[:, 0]
        ends = spans_i64[:, 1]
        if np.any(starts < 0) or np.any(ends > n_keys) or np.any(starts >= ends):
            raise ValueError(
                f"chunk_spans must satisfy 0 <= start < end <= {n_keys} for every chunk"
            )
        if n_chunks > 1 and np.any(ends[:-1] > starts[1:]):
            raise ValueError("chunk_spans must be sorted and non-overlapping (end[i] <= start[i+1])")
        lengths_i32 = (ends - starts).astype(np.int32)
    else:
        lengths_i32 = np.empty((0,), dtype=np.int32)

    spans_i32 = spans_i64.astype(np.int32)
    if n_chunks == 0:
        out_shape = (int(k_raw.shape[0]), 0, head_dim) if has_head_axis else (0, head_dim)
        return PackedVariableKeyChunks(
            spans=spans_i32,
            lengths=lengths_i32,
            centers=np.empty(out_shape, dtype=np.float32),
            half_widths=np.empty(out_shape, dtype=np.float32),
            ref_len=ref_f,
            alpha=alpha_f,
            n_keys=n_keys,
            head_dim=head_dim,
        )

    k64 = np.asarray(k_raw, dtype=np.float64)
    if has_head_axis:
        n_kv_heads = int(k64.shape[0])
        centers_f64 = np.empty((n_kv_heads, n_chunks, head_dim), dtype=np.float64)
        half_f64 = np.empty((n_kv_heads, n_chunks, head_dim), dtype=np.float64)
        for j in range(n_chunks):
            s0, s1 = int(spans_i64[j, 0]), int(spans_i64[j, 1])
            seg = k64[:, s0:s1, :]
            k_min = seg.min(axis=1)
            k_max = seg.max(axis=1)
            cal = (ref_f / float(s1 - s0)) ** alpha_f
            centers_f64[:, j, :] = 0.5 * (k_max + k_min)
            half_f64[:, j, :] = 0.5 * (k_max - k_min) * cal
    else:
        centers_f64 = np.empty((n_chunks, head_dim), dtype=np.float64)
        half_f64 = np.empty((n_chunks, head_dim), dtype=np.float64)
        for j in range(n_chunks):
            s0, s1 = int(spans_i64[j, 0]), int(spans_i64[j, 1])
            seg = k64[s0:s1, :]
            k_min = seg.min(axis=0)
            k_max = seg.max(axis=0)
            cal = (ref_f / float(s1 - s0)) ** alpha_f
            centers_f64[j, :] = 0.5 * (k_max + k_min)
            half_f64[j, :] = 0.5 * (k_max - k_min) * cal

    centers_f32 = np.ascontiguousarray(centers_f64, dtype=np.float32)
    half_f32 = np.ascontiguousarray(half_f64, dtype=np.float32)
    if not (np.all(np.isfinite(centers_f32)) and np.all(np.isfinite(half_f32))):
        raise ValueError("pack_variable_key_chunks overflowed float32 while calibrating chunk boxes")

    return PackedVariableKeyChunks(
        spans=spans_i32,
        lengths=lengths_i32,
        centers=centers_f32,
        half_widths=half_f32,
        ref_len=ref_f,
        alpha=alpha_f,
        n_keys=n_keys,
        head_dim=head_dim,
    )


def browsa_score_chunks_numpy(
    queries: np.ndarray,
    chunks: PackedVariableKeyChunks,
    *,
    scale: float = 1.0,
    pool_gqa: bool = True,
) -> np.ndarray:
    """Compute BrowSA length-calibrated chunk relevance scores (Eqs. 3-4).

    Computes ``S(q, C_j) = scale * (<q, b_j> + <|q|, u_j>)`` with optional GQA
    mean-query pooling (``q_bar_h = mean_{a in G_h} q_a``, Eq. 3).

    Shape contract:
    - 2D ``chunks`` ``(M, D)``:
      - ``queries`` ``(D,)`` -> ``(M,)``
      - ``queries`` ``(S, D)`` -> ``(S, M)``
    - 3D ``chunks`` ``(H_kv, M, D)``:
      - ``queries`` ``(H_q, D)`` with ``H_q % H_kv == 0`` ->
        ``(H_kv, M)`` if ``pool_gqa=True`` else ``(H_q, M)``
      - ``queries`` ``(H_q, S, D)`` with ``H_q % H_kv == 0`` ->
        ``(H_kv, S, M)`` if ``pool_gqa=True`` else ``(H_q, S, M)``
    """
    scale_f = _validate_float_scalar("scale", scale, minimum=0.0, strictly_greater=False)
    q_raw = np.asarray(queries)
    if not np.all(np.isfinite(q_raw)):
        raise ValueError("browsa_score_chunks_numpy received non-finite query values")
    if q_raw.ndim == 0 or int(q_raw.shape[-1]) != chunks.head_dim:
        raise ValueError(
            f"queries last dimension must match chunks.head_dim ({chunks.head_dim}), got {q_raw.shape}"
        )

    m = chunks.n_chunks
    if chunks.centers.ndim == 2:
        if q_raw.ndim not in (1, 2):
            raise ValueError(
                f"2D PackedVariableKeyChunks expects 1D (D,) or 2D (S, D) queries, got {q_raw.shape}"
            )
        if m == 0:
            return np.empty((0,) if q_raw.ndim == 1 else (int(q_raw.shape[0]), 0), dtype=np.float32)
        b64 = chunks.centers.astype(np.float64, copy=False)
        u64 = chunks.half_widths.astype(np.float64, copy=False)
        q64 = np.asarray(q_raw, dtype=np.float64)
        scores = (q64 @ b64.T + np.abs(q64) @ u64.T) * scale_f
        return np.ascontiguousarray(scores, dtype=np.float32)

    # 3D chunks: (H_kv, M, D)
    h_kv = int(chunks.centers.shape[0])
    if q_raw.ndim not in (2, 3):
        raise ValueError(
            f"3D PackedVariableKeyChunks expects 2D (H_q, D) or 3D (H_q, S, D) queries, got {q_raw.shape}"
        )
    h_q = int(q_raw.shape[0])
    if h_q <= 0 or h_kv <= 0 or (h_q % h_kv) != 0:
        raise ValueError(f"n_q_heads ({h_q}) must be a positive multiple of n_kv_heads ({h_kv})")
    gqa_group = h_q // h_kv

    squeeze_seq = q_raw.ndim == 2
    q64 = np.asarray(q_raw, dtype=np.float64)
    if squeeze_seq:
        q64 = q64[:, None, :]  # (H_q, 1, D)
    seq_len = int(q64.shape[1])

    if m == 0:
        h_out = h_kv if pool_gqa else h_q
        out_shape = (h_out, 0) if squeeze_seq else (h_out, seq_len, 0)
        return np.empty(out_shape, dtype=np.float32)

    b64 = chunks.centers.astype(np.float64, copy=False)      # (H_kv, M, D)
    u64 = chunks.half_widths.astype(np.float64, copy=False)  # (H_kv, M, D)

    if pool_gqa:
        # BrowSA Eq. 3: mean-pool queries within each GQA group before scoring
        q_eff = q64.reshape(h_kv, gqa_group, seq_len, chunks.head_dim).mean(axis=1)  # (H_kv, S, D)
        scores = (
            np.einsum("hsd,hmd->hsm", q_eff, b64)
            + np.einsum("hsd,hmd->hsm", np.abs(q_eff), u64)
        ) * scale_f
    else:
        q_grp = q64.reshape(h_kv, gqa_group, seq_len, chunks.head_dim)
        scores = (
            np.einsum("hgsd,hmd->hgsm", q_grp, b64)
            + np.einsum("hgsd,hmd->hgsm", np.abs(q_grp), u64)
        ) * scale_f
        scores = scores.reshape(h_q, seq_len, m)

    if squeeze_seq:
        scores = scores[:, 0, :]
    return np.ascontiguousarray(scores, dtype=np.float32)


def browsa_worst_case_distance_matrix(
    centers: np.ndarray,
    half_widths: np.ndarray,
) -> np.ndarray:
    """Compute exact BrowSA worst-case score distance matrix (Eq. 5).

    For each pair of chunks ``(a, b)`` with midpoints ``b_a, b_b`` and nonnegative
    half-widths ``u_a, u_b``, returns:

        D_worst(C_a, C_b) = max_{||q||_2 = 1} |S(q, C_a) - S(q, C_b)|
                          = max( ||max(0, |b_a - b_b| + (u_a - u_b))||_2,
                                 ||max(0, |b_a - b_b| - (u_a - u_b))||_2 ).

    Supports 2D ``(M, D)`` -> ``(M, M)`` or 3D ``(H, M, D)`` -> ``(H, M, M)`` in
    memory-bounded row tiles so large chunk counts do not materialize ``(H, M, M, D)``.
    """
    b = np.asarray(centers)
    u = np.asarray(half_widths)
    if b.shape != u.shape:
        raise ValueError(f"centers shape {b.shape} must match half_widths shape {u.shape}")
    if b.ndim not in (2, 3):
        raise ValueError(f"centers and half_widths must be 2D (M, D) or 3D (H, M, D), got {b.shape}")
    if not (np.all(np.isfinite(b)) and np.all(np.isfinite(u))):
        raise ValueError("browsa_worst_case_distance_matrix received non-finite inputs")
    if u.size > 0 and float(np.min(u)) < 0.0:
        raise ValueError("half_widths must be nonnegative")

    squeeze_head = b.ndim == 2
    b64 = np.asarray(b, dtype=np.float64)
    u64 = np.asarray(u, dtype=np.float64)
    if squeeze_head:
        b64 = b64[None, :, :]
        u64 = u64[None, :, :]

    h_cnt, m, d = b64.shape
    out = np.zeros((h_cnt, m, m), dtype=np.float64)
    if m <= 1 or d == 0:
        res = out[0] if squeeze_head else out
        return np.ascontiguousarray(res, dtype=np.float32)

    # Tile over rows to cap scratch memory at ~16 MiB per head regardless of M.
    tile = max(1, min(m, max(1, 2_000_000 // max(1, m * d))))
    for h in range(h_cnt):
        bh = b64[h]
        uh = u64[h]
        dh = out[h]
        for i0 in range(0, m, tile):
            i1 = min(m, i0 + tile)
            abs_x = np.abs(bh[i0:i1, None, :] - bh[None, :, :])  # (T, M, D)
            y = uh[i0:i1, None, :] - uh[None, :, :]              # (T, M, D)
            pos = np.maximum(0.0, abs_x + y)
            neg = np.maximum(0.0, abs_x - y)
            n_pos = np.sqrt(np.einsum("tmd,tmd->tm", pos, pos))
            n_neg = np.sqrt(np.einsum("tmd,tmd->tm", neg, neg))
            dh[i0:i1, :] = np.maximum(n_pos, n_neg)
        np.fill_diagonal(dh, 0.0)
        dh[:] = 0.5 * (dh + dh.T)
        np.fill_diagonal(dh, 0.0)

    res = out[0] if squeeze_head else out
    return np.ascontiguousarray(res, dtype=np.float32)


def _average_linkage_linear_order(dist_matrix: np.ndarray) -> list[int]:
    """Deterministic average-linkage agglomerative ordering (BrowSA Sec. 3.2 & Appendix A.4).

    At each step merges the active cluster pair ``(a, b)`` with minimum average cross-cluster
    distance (breaking ties by smallest ``(min_idx(a), min_idx(b))``), updates distances to
    remaining clusters via cluster-size weighted average, and orders the merged children with
    the smaller original chunk index first.
    """
    k = int(dist_matrix.shape[0])
    if k <= 2:
        return list(range(k))

    d = np.array(dist_matrix, dtype=np.float64, copy=True)
    # Keep strictly upper-triangular active distances; diagonal and lower triangle are +inf.
    tril_r, tril_c = np.tril_indices(k)
    d[tril_r, tril_c] = np.inf

    members: list[list[int]] = [[i] for i in range(k)]
    sizes = np.ones((k,), dtype=np.int64)
    active = np.ones((k,), dtype=np.bool_)

    # Per-row cached minimum over columns c > r for O(K^2) total clustering time.
    row_min_col = np.argmin(d, axis=1)
    row_min_val = d[np.arange(k), row_min_col]
    row_min_val[k - 1] = np.inf

    for _ in range(k - 1):
        a = int(np.argmin(row_min_val))
        b = int(row_min_col[a])
        # Always invariant: a < b and min_idx(a) < min_idx(b).
        members[a].extend(members[b])

        sa = float(sizes[a])
        sb = float(sizes[b])
        s_ab = sa + sb

        # Retrieve d(a, c) and d(b, c) for every active c != a, b using upper-triangle layout.
        # For r < a: d_ac = d[r, a], d_bc = d[r, b]
        if a > 0:
            active_pre = active[:a]
            if np.any(active_pre):
                idx_pre = np.flatnonzero(active_pre)
                new_pre = (sa * d[idx_pre, a] + sb * d[idx_pre, b]) / s_ab
                d[idx_pre, a] = new_pre

        # For a < c < b: d_ac = d[a, c], d_bc = d[c, b]
        if b > a + 1:
            active_mid = active[a + 1 : b]
            if np.any(active_mid):
                idx_mid = np.flatnonzero(active_mid) + (a + 1)
                new_mid = (sa * d[a, idx_mid] + sb * d[idx_mid, b]) / s_ab
                d[a, idx_mid] = new_mid

        # For c > b: d_ac = d[a, c], d_bc = d[b, c]
        if b + 1 < k:
            active_post = active[b + 1 :]
            if np.any(active_post):
                idx_post = np.flatnonzero(active_post) + (b + 1)
                new_post = (sa * d[a, idx_post] + sb * d[b, idx_post]) / s_ab
                d[a, idx_post] = new_post

        # Deactivate cluster b
        active[b] = False
        sizes[a] += sizes[b]
        sizes[b] = 0
        d[:b, b] = np.inf
        d[b, b + 1 :] = np.inf
        row_min_val[b] = np.inf

        # Refresh cached row minimums for row a and any earlier active row affected by a or b.
        col_a = int(np.argmin(d[a]))
        row_min_col[a] = col_a
        row_min_val[a] = d[a, col_a]

        if a > 0:
            idx_pre = np.flatnonzero(active[:a])
            if idx_pre.size > 0:
                new_vals = d[idx_pre, a]
                # Rows whose previous argmin was a or b must rescan; rows where new d[r, a] improves
                # (or ties with smaller col index) can update in O(1).
                need_rescan = (row_min_col[idx_pre] == a) | (row_min_col[idx_pre] == b)
                better = (~need_rescan) & (
                    (new_vals < row_min_val[idx_pre])
                    | ((new_vals == row_min_val[idx_pre]) & (a < row_min_col[idx_pre]))
                )
                if np.any(better):
                    upd_r = idx_pre[better]
                    row_min_val[upd_r] = new_vals[better]
                    row_min_col[upd_r] = a
                for r in idx_pre[need_rescan]:
                    c_best = int(np.argmin(d[r]))
                    row_min_col[r] = c_best
                    row_min_val[r] = d[r, c_best]

        if b > a + 1:
            idx_mid = np.flatnonzero(active[a + 1 : b]) + (a + 1)
            if idx_mid.size > 0:
                need_rescan_mid = row_min_col[idx_mid] == b
                for r in idx_mid[need_rescan_mid]:
                    c_best = int(np.argmin(d[r]))
                    row_min_col[r] = c_best
                    row_min_val[r] = d[r, c_best]

    roots = np.flatnonzero(active)
    assert roots.size == 1
    return members[int(roots[0])]


def browsa_pack_chunk_order(
    chunks: PackedVariableKeyChunks,
    *,
    page_size: int = 64,
    protect_prefix_chunks: int = 1,
    protect_suffix_chunks: int = 1,
    head_reduce: Literal["mean", "max"] = "mean",
) -> BrowSAPackingPlan:
    """Compute BrowSA KV page packing order via average-linkage clustering on worst-case distances.

    Reorders non-protected chunks so chunks with similar worst-case query scores are
    co-located into the same physical ``page_size``-token KV pages, reducing sparse
    page fetch fragmentation without altering token values or within-chunk order.
    Requires ``chunks.spans`` to form a contiguous partition of ``[0, chunks.n_keys)``.
    """
    ps = _validate_int_scalar("page_size", page_size, minimum=1)
    p_pre = _validate_int_scalar("protect_prefix_chunks", protect_prefix_chunks, minimum=0)
    p_suf = _validate_int_scalar("protect_suffix_chunks", protect_suffix_chunks, minimum=0)
    if head_reduce not in ("mean", "max"):
        raise ValueError(f"head_reduce must be 'mean' or 'max', got {head_reduce!r}")

    m = chunks.n_chunks
    n_keys = int(chunks.n_keys)
    if n_keys == 0:
        if m != 0:
            raise ValueError("chunks with n_keys == 0 must have 0 spans")
        return BrowSAPackingPlan(
            chunk_order=np.empty((0,), dtype=np.int32),
            token_perm=np.empty((0,), dtype=np.int32),
            inv_token_perm=np.empty((0,), dtype=np.int32),
            page_size=ps,
            n_pages=0,
        )

    if (
        m == 0
        or int(chunks.spans[0, 0]) != 0
        or int(chunks.spans[-1, 1]) != n_keys
        or (m > 1 and not np.all(chunks.spans[:-1, 1] == chunks.spans[1:, 0]))
    ):
        raise ValueError(
            "browsa_pack_chunk_order requires chunks.spans to form a contiguous partition of [0, n_keys)"
        )

    p_lo = min(m, p_pre)
    p_hi = max(p_lo, m - p_suf)
    k_mov = p_hi - p_lo

    if k_mov <= 2:
        mov_order = list(range(p_lo, p_hi))
    else:
        sub_b = chunks.centers[..., p_lo:p_hi, :]
        sub_u = chunks.half_widths[..., p_lo:p_hi, :]
        dist = browsa_worst_case_distance_matrix(sub_b, sub_u)
        if dist.ndim == 3:
            dist_2d = dist.mean(axis=0, dtype=np.float64) if head_reduce == "mean" else dist.max(axis=0).astype(np.float64)
        else:
            dist_2d = dist.astype(np.float64, copy=False)
        local_order = _average_linkage_linear_order(dist_2d)
        mov_order = [p_lo + idx for idx in local_order]

    order_list = list(range(0, p_lo)) + mov_order + list(range(p_hi, m))
    chunk_order = np.asarray(order_list, dtype=np.int32)

    token_perm = np.empty((n_keys,), dtype=np.int32)
    pos = 0
    for cid in order_list:
        s0 = int(chunks.spans[cid, 0])
        s1 = int(chunks.spans[cid, 1])
        seg_len = s1 - s0
        token_perm[pos : pos + seg_len] = np.arange(s0, s1, dtype=np.int32)
        pos += seg_len
    assert pos == n_keys

    inv_token_perm = np.empty((n_keys,), dtype=np.int32)
    inv_token_perm[token_perm] = np.arange(n_keys, dtype=np.int32)
    n_pages = (n_keys + ps - 1) // ps

    return BrowSAPackingPlan(
        chunk_order=chunk_order,
        token_perm=token_perm,
        inv_token_perm=inv_token_perm,
        page_size=ps,
        n_pages=n_pages,
    )


def browsa_count_fetched_pages(
    token_mask: np.ndarray,
    inv_token_perm: Optional[np.ndarray] = None,
    *,
    page_size: int = 64,
) -> int:
    """Count distinct physical KV pages touched by a boolean selected-token mask."""
    ps = _validate_int_scalar("page_size", page_size, minimum=1)
    mask = np.asarray(token_mask)
    if mask.ndim != 1 or mask.dtype != np.bool_:
        raise ValueError(f"token_mask must be a 1D boolean array, got shape={mask.shape}, dtype={mask.dtype}")
    sel = np.flatnonzero(mask)
    if sel.size == 0:
        return 0
    if inv_token_perm is None:
        slots = sel
    else:
        inv = np.asarray(inv_token_perm)
        if inv.ndim != 1 or inv.shape[0] != mask.shape[0]:
            raise ValueError(
                f"inv_token_perm must have shape ({mask.shape[0]},), got {inv.shape}"
            )
        if np.issubdtype(inv.dtype, np.bool_) or not np.issubdtype(inv.dtype, np.integer):
            raise ValueError(f"inv_token_perm must have integer dtype, got {inv.dtype}")
        slots = inv[sel]
        if np.any(slots < 0) or np.any(slots >= mask.shape[0]):
            raise ValueError("inv_token_perm contains out-of-range physical slot indices")
    return int(np.unique(slots // ps).size)
