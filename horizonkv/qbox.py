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
    "pack_key_sboxes",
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
