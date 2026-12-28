"""Fast Walsh-Hadamard (RHT) + Optimal Lloyd-Max 2/3/4-bit + QJL Unbiased Cold KV Quantization.

Uses native Zig SIMD kernels (`horizonkv/_native/hkv_wht.zig`) when loaded and falls back to
a bit-exact NumPy implementation when `HKV_DISABLE_NATIVE=1`.

Compression vs `fp16` (`16 b/elem`) at `dim = 128`:
  - `bits=2` (no QJL):     `34 B/vec` = `2.125 b/elem` (**7.53x smaller than fp16**, **3.76x smaller than int8**)
  - `bits=2` (`with_qjl`): `52 B/vec` = `3.250 b/elem` (**4.92x smaller than fp16**, **2.46x smaller than int8**, unbiased inner product)
  - `bits=3` (no QJL):     `50 B/vec` = `3.125 b/elem` (**5.12x smaller than fp16**, **2.56x smaller than int8**)
  - `bits=4` (no QJL):     `66 B/vec` = `4.125 b/elem` (**3.88x smaller than fp16**, **1.94x smaller than int8**)
"""

from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Any, Optional, Union

import numpy as np

from horizonkv.native import (
    native_wht_dequantize_batch,
    native_wht_quantize_batch,
    native_wht_rht,
    native_wht_score_keys,
)

DEFAULT_WHT_SEED = 0x484B565F57485431  # "HKV_WHT1"
DEFAULT_QJL_SEED = 0x484B565F514A4C31  # "HKV_QJL1"
# Windows: raw os.read/os.write without O_BINARY translate \n -> \r\n and truncate
# at the first 0x1a (EOF) byte, silently corrupting binary block records. Same
# guard as torch_mla._O_BIN.
_O_BIN = getattr(os, "O_BINARY", 0)

LLOYD_2BIT = np.array([-1.5104176, -0.4527800, 0.4527800, 1.5104176], dtype=np.float32)
THRESH_2BIT = np.array([-0.9815988, 0.0, 0.9815988], dtype=np.float32)

LLOYD_3BIT = np.array(
    [-2.1519457, -1.3439093, -0.7560052, -0.2450942, 0.2450942, 0.7560052, 1.3439093, 2.1519457],
    dtype=np.float32,
)
THRESH_3BIT = np.array(
    [-1.7479275, -1.0499572, -0.5005497, 0.0, 0.5005497, 1.0499572, 1.7479275],
    dtype=np.float32,
)

LLOYD_4BIT = np.array(
    [
        -2.732589, -2.069015, -1.618048, -1.256157,
        -0.942343, -0.656756, -0.388049, -0.128400,
        0.128400, 0.388049, 0.656756, 0.942343,
        1.256157, 1.618048, 2.069015, 2.732589,
    ],
    dtype=np.float32,
)
THRESH_4BIT = np.array(
    [
        -2.400802, -1.843531, -1.437102, -1.099250,
        -0.799550, -0.522403, -0.258225, 0.0,
        0.258225, 0.522403, 0.799550, 1.099250,
        1.437102, 1.843531, 2.400802,
    ],
    dtype=np.float32,
)

_CENTROIDS = {2: LLOYD_2BIT, 3: LLOYD_3BIT, 4: LLOYD_4BIT}
_THRESHOLDS = {2: THRESH_2BIT, 3: THRESH_3BIT, 4: THRESH_4BIT}


def _is_pow2(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


def _rademacher_signs(dim: int, seed: int) -> np.ndarray:
    """Bit-exact splitmix64 Rademacher sign vector matching `hkv_wht.zig:rademacherSign`."""
    idx = np.arange(dim, dtype=np.uint64)
    z = (np.uint64(seed & 0xFFFFFFFFFFFFFFFF) + idx * np.uint64(0x9E3779B97F4A7C15)).astype(np.uint64)
    z = ((z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)).astype(np.uint64)
    z = ((z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)).astype(np.uint64)
    z = (z ^ (z >> np.uint64(31))).astype(np.uint64)
    return np.where((z & np.uint64(1)) == 0, np.float32(1.0), np.float32(-1.0))


def _fwht_numpy(x: np.ndarray) -> np.ndarray:
    """Normalized in-place-equivalent Fast Walsh-Hadamard Transform along the last axis."""
    out = np.array(x, dtype=np.float32, copy=True)
    dim = int(out.shape[-1])
    if not _is_pow2(dim):
        raise ValueError(f"FWHT requires power-of-2 last dimension, got {dim}")
    half = 1
    while half < dim:
        shape = out.shape[:-1] + (dim // (2 * half), 2, half)
        v = out.reshape(shape)
        a = v[..., 0, :].copy()
        b = v[..., 1, :]
        v[..., 0, :] = a + b
        v[..., 1, :] = a - b
        half <<= 1
    out *= np.float32(1.0 / math.sqrt(dim))
    return out


def rht_forward(x: np.ndarray, seed: int = DEFAULT_WHT_SEED) -> np.ndarray:
    """Apply normalized randomized Hadamard transform `y = H_d * diag(s) * x` along last axis."""
    arr = np.asarray(x, dtype=np.float32)
    orig_shape = arr.shape
    dim = int(orig_shape[-1])
    if not _is_pow2(dim) or dim < 2:
        raise ValueError(f"RHT requires power-of-2 dimension >= 2, got {dim}")
    flat = np.ascontiguousarray(arr.reshape(-1, dim), dtype=np.float32)
    nat = native_wht_rht(flat, seed, inverse=False)
    if nat is not None:
        return nat.reshape(orig_shape)
    signs = _rademacher_signs(dim, seed)
    return _fwht_numpy(flat * signs[None, :]).reshape(orig_shape)


def rht_inverse(y: np.ndarray, seed: int = DEFAULT_WHT_SEED) -> np.ndarray:
    """Apply exact inverse randomized Hadamard transform `x = diag(s) * H_d * y` along last axis."""
    arr = np.asarray(y, dtype=np.float32)
    orig_shape = arr.shape
    dim = int(orig_shape[-1])
    if not _is_pow2(dim) or dim < 2:
        raise ValueError(f"RHT requires power-of-2 dimension >= 2, got {dim}")
    flat = np.ascontiguousarray(arr.reshape(-1, dim), dtype=np.float32)
    nat = native_wht_rht(flat, seed, inverse=True)
    if nat is not None:
        return nat.reshape(orig_shape)
    signs = _rademacher_signs(dim, seed)
    return (_fwht_numpy(flat) * signs[None, :]).reshape(orig_shape)


def wht_record_bytes(dim: int, bits: int, *, with_qjl: bool = False) -> int:
    """Exact byte size of one quantized RHT vector record."""
    if not _is_pow2(dim) or dim < 8:
        raise ValueError(f"WHT quantization requires power-of-2 dim >= 8, got {dim}")
    if bits not in (2, 3, 4):
        raise ValueError(f"bits must be 2, 3, or 4; got {bits}")
    payload_b = (dim * bits + 7) // 8
    return 2 + payload_b + ((2 + dim // 8) if with_qjl else 0)


def wht_dim_chunks(dim: int) -> tuple[int, ...]:
    """Decompose any multiple-of-8 vector dimension into power-of-2 WHT blocks >= 8 (zero padding).

    Examples:
      - `dim=64, 128, 256, 512` -> `(dim,)` (single zero-overhead Zig SIMD pass)
      - `dim=96` (Phi-3.5)      -> `(64, 32)` (zero padding, two Zig SIMD passes)
      - `dim=192`               -> `(128, 64)`
    """
    d = int(dim)
    if d < 8 or (d % 8) != 0:
        raise ValueError(f"WHT quantization requires dim >= 8 divisible by 8, got {dim}")
    chunks: list[int] = []
    rem = d
    while rem > 0:
        p = 1 << (rem.bit_length() - 1)
        chunks.append(p)
        rem -= p
    return tuple(chunks)


def wht_any_record_bytes(dim: int, bits: int, *, with_qjl: bool = False) -> int:
    """Exact byte size of one quantized RHT vector record for any multiple-of-8 `dim >= 8`."""
    return sum(wht_record_bytes(c, bits, with_qjl=with_qjl) for c in wht_dim_chunks(dim))


def wht_quantize_any(
    x: np.ndarray,
    *,
    bits: int = 3,
    seed: int = DEFAULT_WHT_SEED,
    with_qjl: bool = False,
    qjl_seed: int = DEFAULT_QJL_SEED,
) -> np.ndarray:
    """Quantize `(N, D)` float32 rows for any multiple-of-8 `D >= 8` into `(N, rec_bytes) uint8`."""
    arr = np.ascontiguousarray(x, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2-D (N, D) array, got shape {arr.shape}")
    n_rows, dim = int(arr.shape[0]), int(arr.shape[1])
    chunks = wht_dim_chunks(dim)
    rec_tot = sum(wht_record_bytes(c, bits, with_qjl=with_qjl) for c in chunks)
    if n_rows == 0:
        return np.empty((0, rec_tot), dtype=np.uint8)
    if len(chunks) == 1:
        raw = wht_quantize(arr, bits=bits, seed=seed, with_qjl=with_qjl, qjl_seed=qjl_seed)
        return np.frombuffer(raw, dtype=np.uint8).reshape(n_rows, rec_tot).copy()
    out = np.empty((n_rows, rec_tot), dtype=np.uint8)
    col_off = 0
    byte_off = 0
    for ci, cdim in enumerate(chunks):
        c_stride = wht_record_bytes(cdim, bits, with_qjl=with_qjl)
        raw_c = wht_quantize(
            np.ascontiguousarray(arr[:, col_off : col_off + cdim]),
            bits=bits,
            seed=(seed + ci * 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF,
            with_qjl=with_qjl,
            qjl_seed=(qjl_seed + ci * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF,
        )
        out[:, byte_off : byte_off + c_stride] = np.frombuffer(raw_c, dtype=np.uint8).reshape(n_rows, c_stride)
        col_off += cdim
        byte_off += c_stride
    return out


def wht_dequantize_any(
    packed_u8: np.ndarray,
    *,
    dim: int,
    bits: int = 3,
    seed: int = DEFAULT_WHT_SEED,
    with_qjl: bool = False,
) -> np.ndarray:
    """Dequantize `(N, rec_bytes) uint8` packed WHT rows back to `(N, dim) float32`."""
    chunks = wht_dim_chunks(dim)
    rec_tot = sum(wht_record_bytes(c, bits, with_qjl=with_qjl) for c in chunks)
    arr = np.ascontiguousarray(packed_u8, dtype=np.uint8)
    if arr.ndim == 1:
        if arr.size == 0:
            return np.empty((0, dim), dtype=np.float32)
        n_rows = int(arr.size) // rec_tot
        arr = arr[: n_rows * rec_tot].reshape(n_rows, rec_tot)
    else:
        n_rows = int(arr.shape[0])
        if n_rows == 0:
            return np.empty((0, dim), dtype=np.float32)
        if int(arr.shape[1]) != rec_tot:
            raise ValueError(f"Expected packed record width {rec_tot}, got {int(arr.shape[1])}")
    if len(chunks) == 1:
        return wht_dequantize(
            arr, n_rows=n_rows, dim=dim, bits=bits, seed=seed, with_qjl=with_qjl, invert_rht=True
        )
    out = np.empty((n_rows, dim), dtype=np.float32)
    col_off = 0
    byte_off = 0
    for ci, cdim in enumerate(chunks):
        c_stride = wht_record_bytes(cdim, bits, with_qjl=with_qjl)
        sub = np.ascontiguousarray(arr[:, byte_off : byte_off + c_stride])
        out[:, col_off : col_off + cdim] = wht_dequantize(
            sub,
            n_rows=n_rows,
            dim=cdim,
            bits=bits,
            seed=(seed + ci * 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF,
            with_qjl=with_qjl,
            invert_rht=True,
        )
        col_off += cdim
        byte_off += c_stride
    return out


def wht_quantize(
    x: np.ndarray,
    *,
    bits: int = 3,
    seed: int = DEFAULT_WHT_SEED,
    with_qjl: bool = False,
    qjl_seed: int = DEFAULT_QJL_SEED,
) -> bytes:
    """Quantize `(N, D)` float vectors via RHT + Gaussian Lloyd-Max `bits` (+ optional 1-bit QJL)."""
    arr = np.ascontiguousarray(x, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2-D (N, D) array, got shape {arr.shape}")
    n_rows, dim = int(arr.shape[0]), int(arr.shape[1])
    rec_stride = wht_record_bytes(dim, bits, with_qjl=with_qjl)
    if n_rows == 0:
        return b""

    nat = native_wht_quantize_batch(arr, bits, seed, with_qjl=with_qjl, qjl_seed=qjl_seed)
    if nat is not None:
        return nat

    rot = rht_forward(arr, seed=seed)
    sigma_raw = np.sqrt(np.mean(rot.astype(np.float64) ** 2, axis=-1))
    sigma_f16 = np.maximum(sigma_raw, 1e-7).astype("<f2")
    sigma = sigma_f16.astype(np.float32)
    normed = rot / sigma[:, None]

    codes = np.digitize(normed, _THRESHOLDS[bits]).astype(np.uint8)
    payload_b = (dim * bits + 7) // 8
    out = np.zeros((n_rows, rec_stride), dtype=np.uint8)
    out[:, :2] = sigma_f16.view(np.uint8).reshape(n_rows, 2)

    if bits == 2:
        c4 = codes.reshape(n_rows, dim // 4, 4)
        out[:, 2 : 2 + payload_b] = c4[:, :, 0] | (c4[:, :, 1] << 2) | (c4[:, :, 2] << 4) | (c4[:, :, 3] << 6)
    elif bits == 4:
        c2 = codes.reshape(n_rows, dim // 2, 2)
        out[:, 2 : 2 + payload_b] = c2[:, :, 0] | (c2[:, :, 1] << 4)
    else:
        c8 = codes.reshape(n_rows, dim // 8, 8).astype(np.uint32)
        acc = (
            c8[:, :, 0]
            | (c8[:, :, 1] << 3)
            | (c8[:, :, 2] << 6)
            | (c8[:, :, 3] << 9)
            | (c8[:, :, 4] << 12)
            | (c8[:, :, 5] << 15)
            | (c8[:, :, 6] << 18)
            | (c8[:, :, 7] << 21)
        )
        p = out[:, 2 : 2 + payload_b].reshape(n_rows, dim // 8, 3)
        p[:, :, 0] = (acc & 0xFF).astype(np.uint8)
        p[:, :, 1] = ((acc >> 8) & 0xFF).astype(np.uint8)
        p[:, :, 2] = ((acc >> 16) & 0xFF).astype(np.uint8)

    if with_qjl:
        recon_rot = _CENTROIDS[bits][codes] * sigma[:, None]
        res = rot - recon_rot
        rnorm_f16 = np.linalg.norm(res.astype(np.float64), axis=-1).astype("<f2")
        qjl_off = 2 + payload_b
        out[:, qjl_off : qjl_off + 2] = rnorm_f16.view(np.uint8).reshape(n_rows, 2)
        res_proj = rht_forward(res, seed=qjl_seed)
        bits_pos = (res_proj >= 0.0).reshape(n_rows, dim // 8, 8)
        weights = (np.uint8(1) << np.arange(8, dtype=np.uint8))[None, None, :]
        out[:, qjl_off + 2 : qjl_off + 2 + dim // 8] = np.sum(bits_pos * weights, axis=-1, dtype=np.uint8)

    return out.tobytes()


def wht_dequantize(
    raw_bytes: bytes | bytearray | memoryview | np.ndarray,
    *,
    n_rows: int,
    dim: int,
    bits: int = 3,
    seed: int = DEFAULT_WHT_SEED,
    with_qjl: bool = False,
    invert_rht: bool = True,
) -> np.ndarray:
    """Dequantize packed RHT records back to float32 (original space if `invert_rht=True`)."""
    rec_stride = wht_record_bytes(dim, bits, with_qjl=with_qjl)
    if n_rows == 0:
        return np.empty((0, dim), dtype=np.float32)

    nat = native_wht_dequantize_batch(
        raw_bytes, n_rows, dim, bits, seed, with_qjl=with_qjl, invert_rht=invert_rht
    )
    if nat is not None:
        return nat

    buf = raw_bytes.tobytes() if isinstance(raw_bytes, np.ndarray) else bytes(raw_bytes)
    if len(buf) < n_rows * rec_stride:
        raise ValueError(f"WHT buffer too short: {len(buf)} < {n_rows * rec_stride}")
    arr = np.frombuffer(buf[: n_rows * rec_stride], dtype=np.uint8).reshape(n_rows, rec_stride)
    sigma = np.ascontiguousarray(arr[:, :2]).view("<f2").reshape(n_rows).astype(np.float32)
    payload_b = (dim * bits + 7) // 8
    packed = arr[:, 2 : 2 + payload_b]

    if bits == 2:
        c = np.empty((n_rows, dim // 4, 4), dtype=np.uint8)
        c[:, :, 0] = packed & 3
        c[:, :, 1] = (packed >> 2) & 3
        c[:, :, 2] = (packed >> 4) & 3
        c[:, :, 3] = (packed >> 6) & 3
        codes = c.reshape(n_rows, dim)
    elif bits == 4:
        c = np.empty((n_rows, dim // 2, 2), dtype=np.uint8)
        c[:, :, 0] = packed & 0xF
        c[:, :, 1] = (packed >> 4) & 0xF
        codes = c.reshape(n_rows, dim)
    else:
        p = packed.reshape(n_rows, dim // 8, 3).astype(np.uint32)
        acc = p[:, :, 0] | (p[:, :, 1] << 8) | (p[:, :, 2] << 16)
        c = np.empty((n_rows, dim // 8, 8), dtype=np.uint8)
        for k in range(8):
            c[:, :, k] = ((acc >> (3 * k)) & 7).astype(np.uint8)
        codes = c.reshape(n_rows, dim)

    recon_rot = _CENTROIDS[bits][codes] * sigma[:, None]
    if invert_rht:
        return rht_inverse(recon_rot, seed=seed)
    return recon_rot


def wht_score_keys(
    q: np.ndarray,
    raw_bytes: bytes | bytearray | memoryview | np.ndarray,
    *,
    n_keys: int,
    bits: int = 3,
    seed: int = DEFAULT_WHT_SEED,
    with_qjl: bool = False,
    qjl_seed: int = DEFAULT_QJL_SEED,
) -> np.ndarray:
    """Compute inner products `q @ k.T` directly over packed RHT (+ optional unbiased QJL) keys."""
    q_arr = np.ascontiguousarray(q, dtype=np.float32)
    squeeze = q_arr.ndim == 1
    if squeeze:
        q_arr = q_arr[None, :]
    n_q, dim = int(q_arr.shape[0]), int(q_arr.shape[1])
    rec_stride = wht_record_bytes(dim, bits, with_qjl=with_qjl)
    if n_q == 0 or n_keys == 0:
        out = np.empty((n_q, n_keys), dtype=np.float32)
        return out[0] if squeeze else out

    nat = native_wht_score_keys(
        q_arr, raw_bytes, n_keys, bits, seed, with_qjl=with_qjl, qjl_seed=qjl_seed
    )
    if nat is not None:
        return nat[0] if squeeze else nat

    k_rot = wht_dequantize(
        raw_bytes, n_rows=n_keys, dim=dim, bits=bits, seed=seed, with_qjl=with_qjl, invert_rht=False
    )
    q_rot = rht_forward(q_arr, seed=seed)
    scores = (q_rot @ k_rot.T).astype(np.float32)

    if with_qjl:
        buf = raw_bytes.tobytes() if isinstance(raw_bytes, np.ndarray) else bytes(raw_bytes)
        arr = np.frombuffer(buf[: n_keys * rec_stride], dtype=np.uint8).reshape(n_keys, rec_stride)
        payload_b = (dim * bits + 7) // 8
        qjl_off = 2 + payload_b
        rnorm = np.ascontiguousarray(arr[:, qjl_off : qjl_off + 2]).view("<f2").reshape(n_keys).astype(np.float32)
        sign_bytes = arr[:, qjl_off + 2 : qjl_off + 2 + dim // 8]
        shifts = np.arange(8, dtype=np.uint8)[None, None, :]
        signs = np.where(((sign_bytes[:, :, None] >> shifts) & 1) != 0, np.float32(1.0), np.float32(-1.0)).reshape(n_keys, dim)
        q_qjl = rht_forward(q_rot, seed=qjl_seed)
        coeff = np.float32(math.sqrt(math.pi * 0.5) / math.sqrt(dim))
        scores += (coeff * (q_qjl @ signs.T) * rnorm[None, :]).astype(np.float32)

    return scores[0] if squeeze else scores


class CenteredWHTBank:
    """Mean-centered RHT low-bit KV bank eliminating model channel-bias outliers (e.g. Qwen2.5 k_proj.bias).

    Stores one float32 mean vector `mu` per bank (O(D) bytes) alongside packed 2/3/4-bit RHT codes:
      - Keys: `q . k_i = q . mu_k + q . (k_i - mu_k)` (exact softmax shift-invariance!)
      - Values: `sum_i alpha_i v_i = mu_v + sum_i alpha_i (v_i - mu_v)` (exact linearity!)
    """

    def __init__(
        self,
        *,
        dim: int,
        bits: int = 4,
        with_qjl: bool = False,
        seed: int = DEFAULT_WHT_SEED,
        qjl_seed: int = DEFAULT_QJL_SEED,
    ) -> None:
        self.dim = int(dim)
        self.bits = int(bits)
        self.with_qjl = bool(with_qjl)
        self.seed = int(seed)
        self.qjl_seed = int(qjl_seed)
        self.rec_bytes = wht_record_bytes(self.dim, self.bits, with_qjl=self.with_qjl)
        self.mu: np.ndarray = np.zeros((self.dim,), dtype=np.float32)
        self.raw: bytes = b""
        self.n_rows: int = 0

    @classmethod
    def fit_encode(
        cls,
        x: np.ndarray,
        *,
        bits: int = 4,
        with_qjl: bool = False,
        seed: int = DEFAULT_WHT_SEED,
        qjl_seed: int = DEFAULT_QJL_SEED,
    ) -> "CenteredWHTBank":
        arr = np.ascontiguousarray(x, dtype=np.float32)
        if arr.ndim != 2:
            raise ValueError(f"Expected 2-D (N, D) array, got {arr.shape}")
        n, d = int(arr.shape[0]), int(arr.shape[1])
        bank = cls(dim=d, bits=bits, with_qjl=with_qjl, seed=seed, qjl_seed=qjl_seed)
        if n == 0:
            return bank
        bank.mu = arr.mean(axis=0, dtype=np.float64).astype(np.float32)
        centered = arr - bank.mu[None, :]
        bank.raw = wht_quantize(
            centered, bits=bank.bits, seed=bank.seed, with_qjl=bank.with_qjl, qjl_seed=bank.qjl_seed
        )
        bank.n_rows = n
        return bank

    def nbytes(self) -> int:
        return len(self.raw) + int(self.mu.nbytes)

    def decode(self, indices: Optional[np.ndarray] = None) -> np.ndarray:
        if self.n_rows == 0:
            return np.empty((0, self.dim), dtype=np.float32)
        if indices is None:
            dc = wht_dequantize(
                self.raw, n_rows=self.n_rows, dim=self.dim, bits=self.bits, seed=self.seed,
                with_qjl=self.with_qjl, invert_rht=True,
            )
            return dc + self.mu[None, :]
        idx = np.asarray(indices, dtype=np.int64).reshape(-1)
        if idx.size == 0:
            return np.empty((0, self.dim), dtype=np.float32)
        u8 = np.frombuffer(self.raw, dtype=np.uint8).reshape(self.n_rows, self.rec_bytes)
        sub = np.ascontiguousarray(u8[idx]).tobytes()
        dc = wht_dequantize(
            sub, n_rows=int(idx.size), dim=self.dim, bits=self.bits, seed=self.seed,
            with_qjl=self.with_qjl, invert_rht=True,
        )
        return dc + self.mu[None, :]

    def score_queries(self, q: np.ndarray) -> np.ndarray:
        q_arr = np.asarray(q, dtype=np.float32)
        squeeze = q_arr.ndim == 1
        q2 = q_arr[None, :] if squeeze else q_arr
        if self.n_rows == 0:
            out = np.empty((q2.shape[0], 0), dtype=np.float32)
            return out[0] if squeeze else out
        sc = wht_score_keys(
            q2, self.raw, n_keys=self.n_rows, bits=self.bits, seed=self.seed,
            with_qjl=self.with_qjl, qjl_seed=self.qjl_seed,
        )
        shift = (q2.astype(np.float64) @ self.mu.astype(np.float64)).astype(np.float32)
        res = sc + shift[:, None]
        return res[0] if squeeze else res


class HorizonWHTColdArchive:
    """Unified streaming cold KV archive: Mean-Centered WHT 2/3/4-bit (+ QJL) + Moment Residual + Span Tombstoning.

    Combines all three HorizonKV v0.6.0 cold-tier algorithms in one RAM or NVMe-backed archive:
      1. Mean-Centered WHT low-bit block storage (`k_bits`, `v_bits` in {2, 3, 4}, optional 1-bit QJL on K),
         freezing `(mu_k, mu_v)` from the first flushed block to eliminate per-channel bias spikes.
      2. Centered certified moment boxes (`pack_moment_boxes`) built per block for Theorem 2 adaptive
         per-head fetching and Zero-Drop Value Moment Residual.
      3. Logical span tombstoning (`SpanTombstoneRegistry`) and physical `compact()` reclamation.
    """

    def __init__(
        self,
        dim: int,
        *,
        block_size: int = 16,
        k_bits: int = 4,
        v_bits: int = 4,
        k_with_qjl: bool = False,
        disk_path: Optional[Union[str, Path]] = None,
        unlink_on_close: bool = True,
        fold_cos_threshold: Optional[float] = None,
        seed: int = DEFAULT_WHT_SEED,
        qjl_seed: int = DEFAULT_QJL_SEED,
    ) -> None:
        self.dim = int(dim)
        self.block_size = int(block_size)
        if self.block_size <= 0:
            raise ValueError(f"block_size must be >= 1, got {block_size}")
        self.k_bits = int(k_bits)
        self.v_bits = int(v_bits)
        self.k_with_qjl = bool(k_with_qjl)
        self.k_rec_bytes = wht_record_bytes(self.dim, self.k_bits, with_qjl=self.k_with_qjl)
        self.v_rec_bytes = wht_record_bytes(self.dim, self.v_bits, with_qjl=False)
        self.blk_k_bytes = self.block_size * self.k_rec_bytes
        self.blk_v_bytes = self.block_size * self.v_rec_bytes
        self.blk_record_bytes = self.blk_k_bytes + self.blk_v_bytes
        self.fold_cos_threshold = fold_cos_threshold
        self.seed = int(seed)
        self.qjl_seed = int(qjl_seed)

        self.disk_path = Path(disk_path) if disk_path is not None else None
        self._unlink_on_close = bool(unlink_on_close)
        self._blk_file: Optional[Path] = None
        self._fd: int = -1
        if self.disk_path is not None:
            self.disk_path.parent.mkdir(parents=True, exist_ok=True)
            self._blk_file = Path(f"{self.disk_path}.wht.blk")
            self._fd = os.open(str(self._blk_file), os.O_CREAT | os.O_RDWR | os.O_TRUNC | _O_BIN, 0o600)

        from horizonkv.eps_attention import moment_box_dtype
        from horizonkv.kv_folding import SpanTombstoneRegistry

        self._mu_k: Optional[np.ndarray] = None
        self._mu_v: Optional[np.ndarray] = None
        self._ram_blocks: list[bytes] = []
        self._box_dtype = moment_box_dtype(self.dim)
        self._boxes: np.ndarray = np.empty((0,), dtype=self._box_dtype)
        self._block_positions: list[np.ndarray] = []
        self._block_weights: list[Optional[np.ndarray]] = []
        self._block_alive: list[bool] = []
        self.spans = SpanTombstoneRegistry(block_size=self.block_size)
        self.n_blocks: int = 0
        self.n_tokens: int = 0
        self.n_folded_tokens: int = 0

    # -- Windows-compatible positional I/O ----------------------------------
    # ``os.pwrite``/``os.pread`` do not exist on Windows. Reopen an independent
    # handle per call via the tracked block file (same strategy as
    # ``torch_mla._pwrite_single``/``_pread_single``): ``os.dup`` shares the file
    # offset with the original fd, so a concurrent lseek would race. Correctness
    # first; this store is not on a hot multithreaded NVMe path.

    def _pwrite_at(self, data: bytes, offset: int) -> None:
        if hasattr(os, "pwrite"):
            os.pwrite(self._fd, data, offset)
            return
        assert self._blk_file is not None
        w_fd = os.open(str(self._blk_file), os.O_RDWR | _O_BIN)
        try:
            os.lseek(w_fd, offset, os.SEEK_SET)
            os.write(w_fd, data)
        finally:
            os.close(w_fd)

    def _pread_at(self, size: int, offset: int) -> bytes:
        if hasattr(os, "pread"):
            return os.pread(self._fd, size, offset)
        assert self._blk_file is not None
        r_fd = os.open(str(self._blk_file), os.O_RDONLY | _O_BIN)
        try:
            os.lseek(r_fd, offset, os.SEEK_SET)
            chunks: list[bytes] = []
            got = 0
            while got < size:
                chunk = os.read(r_fd, size - got)
                if not chunk:
                    break
                chunks.append(chunk)
                got += len(chunk)
            if got < size:
                raise EOFError(f"Unexpected EOF at offset {offset} (got {got} of {size})")
            return chunks[0] if len(chunks) == 1 else b"".join(chunks)
        finally:
            os.close(r_fd)

    @property
    def is_disk(self) -> bool:
        return self._fd >= 0

    def append_block(
        self,
        k_blk: np.ndarray,
        v_blk: np.ndarray,
        positions: Optional[np.ndarray] = None,
        *,
        span_id: Optional[str] = None,
        span_kind: str = "file",
        supersedes: Optional[str] = None,
    ) -> int:
        """Append one cold block `(n_tok, D)` (1 <= n_tok <= block_size); returns block index."""
        from horizonkv.eps_attention import pack_moment_boxes
        from horizonkv.kv_folding import fold_kv_log_mass

        k32 = np.ascontiguousarray(k_blk, dtype=np.float32)
        v32 = np.ascontiguousarray(v_blk, dtype=np.float32)
        if k32.ndim != 2 or v32.shape != k32.shape or k32.shape[1] != self.dim:
            raise ValueError(f"Expected (n_tok, {self.dim}) K/V blocks, got K={k32.shape}, V={v32.shape}")
        n_orig = int(k32.shape[0])
        if n_orig <= 0 or n_orig > self.block_size:
            raise ValueError(f"Block token count {n_orig} out of [1, {self.block_size}]")
        pos = (
            np.arange(self.n_tokens, self.n_tokens + n_orig, dtype=np.int32)
            if positions is None
            else np.asarray(positions, dtype=np.int32).reshape(n_orig)
        )
        if span_id is not None:
            self.spans.register_span(
                span_id, int(pos.min()), int(pos.max()) + 1, kind=span_kind, supersedes=supersedes
            )

        blk_w: Optional[np.ndarray] = None
        if self.fold_cos_threshold is not None and n_orig > 1:
            folded = fold_kv_log_mass(k32, v32, positions=pos, cos_threshold=float(self.fold_cos_threshold))
            k_eff, v_eff, pos_eff = folded.keys, folded.values, folded.positions
            blk_w = folded.weights
            n_eff = folded.folded_tokens
        else:
            k_eff, v_eff, pos_eff = k32, v32, pos
            n_eff = n_orig

        if self._mu_k is None:
            self._mu_k = k_eff.mean(axis=0, dtype=np.float64).astype(np.float32)
            self._mu_v = v_eff.mean(axis=0, dtype=np.float64).astype(np.float32)

        dk = k_eff - self._mu_k[None, :]
        dv = v_eff - self._mu_v[None, :]

        # Pad to fixed `block_size` slot on disk/RAM for O(1) offset addressing
        k_pad = np.zeros((self.block_size, self.dim), dtype=np.float32)
        v_pad = np.zeros((self.block_size, self.dim), dtype=np.float32)
        k_pad[:n_eff] = dk
        v_pad[:n_eff] = dv
        pos_pad = np.full((self.block_size,), -1, dtype=np.int32)
        pos_pad[:n_eff] = pos_eff

        box = pack_moment_boxes(
            k_pad[None, :, :], v_pad[None, :, :], n_tok_per_block=np.array([n_eff], dtype=np.uint16)
        )
        k_raw = wht_quantize(k_pad, bits=self.k_bits, seed=self.seed, with_qjl=self.k_with_qjl, qjl_seed=self.qjl_seed)
        v_raw = wht_quantize(v_pad, bits=self.v_bits, seed=self.seed, with_qjl=False)
        rec = k_raw + v_raw
        assert len(rec) == self.blk_record_bytes

        bid = self.n_blocks
        if self._fd >= 0:
            self._pwrite_at(rec, bid * self.blk_record_bytes)
        else:
            self._ram_blocks.append(rec)

        self._boxes = np.concatenate([self._boxes, box], axis=0) if self._boxes.size else box
        self._block_positions.append(pos_pad)
        self._block_weights.append(blk_w)
        self._block_alive.append(True)
        self.n_blocks += 1
        self.n_tokens += n_orig
        self.n_folded_tokens += n_eff
        return bid

    def supersede_span(self, span_id: str, *, replaced_by: Optional[str] = None) -> list[int]:
        """Tombstone `span_id` and mark any completely superseded blocks dead; returns newly dead block IDs."""
        self.spans.supersede_span(span_id, replaced_by=replaced_by)
        if self.n_blocks == 0:
            return []
        bp = np.stack(self._block_positions, axis=0)
        dead_all = set(self.spans.reclaimable_blocks(bp))
        newly_dead: list[int] = []
        for bid in range(self.n_blocks):
            if self._block_alive[bid] and bid in dead_all:
                self._block_alive[bid] = False
                newly_dead.append(bid)
        return newly_dead

    def compact(self) -> int:
        """Physically reclaim all tombstoned dead blocks from NVMe / Host RAM; returns reclaimed count."""
        live_ids = [i for i, ok in enumerate(self._block_alive) if ok]
        reclaimed = self.n_blocks - len(live_ids)
        if reclaimed == 0:
            return 0
        if self._fd >= 0:
            new_recs = [
                self._pread_at(self.blk_record_bytes, i * self.blk_record_bytes) for i in live_ids
            ]
            os.ftruncate(self._fd, 0)
            for new_i, rec in enumerate(new_recs):
                self._pwrite_at(rec, new_i * self.blk_record_bytes)
        else:
            self._ram_blocks = [self._ram_blocks[i] for i in live_ids]
        self._boxes = self._boxes[live_ids].copy() if live_ids else np.empty((0,), dtype=self._box_dtype)
        self._block_positions = [self._block_positions[i] for i in live_ids]
        self._block_weights = [self._block_weights[i] for i in live_ids]
        self._block_alive = [True] * len(live_ids)
        self.n_blocks = len(live_ids)
        return reclaimed

    def read_block_kv(self, bid: int) -> tuple[np.ndarray, np.ndarray]:
        """Dequantize live tokens of block `bid` back into original (uncentered) float32 space."""
        n_eff = int(self._boxes[bid]["n_tok"])
        if self._fd >= 0:
            rec = self._pread_at(self.blk_record_bytes, bid * self.blk_record_bytes)
        else:
            rec = self._ram_blocks[bid]
        k_raw = rec[: self.blk_k_bytes]
        v_raw = rec[self.blk_k_bytes :]
        dk = wht_dequantize(
            k_raw, n_rows=self.block_size, dim=self.dim, bits=self.k_bits, seed=self.seed,
            with_qjl=self.k_with_qjl, invert_rht=True,
        )[:n_eff]
        dv = wht_dequantize(
            v_raw, n_rows=self.block_size, dim=self.dim, bits=self.v_bits, seed=self.seed,
            with_qjl=False, invert_rht=True,
        )[:n_eff]
        assert self._mu_k is not None and self._mu_v is not None
        return dk + self._mu_k[None, :], dv + self._mu_v[None, :]

    def attend(
        self,
        q: np.ndarray,
        *,
        attn_scale: Optional[float] = None,
        hot_k: Optional[np.ndarray] = None,
        hot_v: Optional[np.ndarray] = None,
        eps_out: float = 0.05,
        min_blocks: int = 4,
        max_blocks: Optional[int] = 16,
        use_value_residual: bool = True,
    ) -> Any:
        """Certified epsilon-exact adaptive attention over all non-tombstoned WHT blocks."""
        from horizonkv.eps_attention import certified_eps_exact_attention

        live_ids = [i for i, ok in enumerate(self._block_alive) if ok]
        if not live_ids or self._mu_k is None or self._mu_v is None:
            return certified_eps_exact_attention(
                q, np.empty((0,), dtype=self._box_dtype), lambda _: (np.empty((0, self.dim)), np.empty((0, self.dim))),
                attn_scale=attn_scale, hot_k=hot_k, hot_v=hot_v, eps_out=eps_out,
                min_blocks=min_blocks, max_blocks=max_blocks, use_value_residual=use_value_residual,
            )

        q64 = np.asarray(q, dtype=np.float64).reshape(-1)
        scale = (1.0 / math.sqrt(self.dim)) if attn_scale is None else float(attn_scale)
        mu_k = self._mu_k
        mu_v = self._mu_v
        live_boxes = self._boxes[live_ids]

        # Shift hot keys by -mu_k and hot values by -mu_v so the entire attention runs in exact centered space,
        # then add mu_v back once at the end (exact softmax shift-invariance + value linearity)!
        hk_c = (np.asarray(hot_k, dtype=np.float64) - mu_k[None, :]) if (hot_k is not None and hot_k.shape[0] > 0) else None
        hv_c = (np.asarray(hot_v, dtype=np.float64) - mu_v[None, :]) if (hot_v is not None and hot_v.shape[0] > 0) else None

        def _fetch_centered(local_idx: int) -> tuple[np.ndarray, np.ndarray]:
            orig_bid = live_ids[local_idx]
            kb, vb = self.read_block_kv(orig_bid)
            pos = self._block_positions[orig_bid][: kb.shape[0]]
            alive_tok = self.spans.alive_mask_for_positions(pos)
            if not np.all(alive_tok):
                kb = kb[alive_tok]
                vb = vb[alive_tok]
            return kb - mu_k[None, :], vb - mu_v[None, :]

        res = certified_eps_exact_attention(
            q64,
            live_boxes,
            _fetch_centered,
            attn_scale=scale,
            hot_k=hk_c,
            hot_v=hv_c,
            eps_out=eps_out,
            min_blocks=min_blocks,
            max_blocks=max_blocks,
            use_value_residual=use_value_residual,
        )
        from horizonkv.eps_attention import CertifiedEpsResult

        return CertifiedEpsResult(
            output=(res.output.astype(np.float64) + mu_v).astype(np.float32),
            selected_blocks=np.asarray([live_ids[int(i)] for i in res.selected_blocks], dtype=np.int32),
            n_fetched_blocks=res.n_fetched_blocks,
            n_total_cold_blocks=len(live_ids),
            certified_l2_bound=res.certified_l2_bound,
            certified_tail_mass_bound=res.certified_tail_mass_bound,
            used_residual=res.used_residual,
        )

    def disk_bytes(self) -> int:
        if self._fd < 0:
            return 0
        return int(self.n_blocks * self.blk_record_bytes)

    def host_bytes(self) -> int:
        box_b = int(self._boxes.nbytes) + (0 if self._mu_k is None else int(self._mu_k.nbytes + self._mu_v.nbytes))
        if self._fd >= 0:
            return box_b
        return box_b + int(self.n_blocks * self.blk_record_bytes)

    def close(self) -> None:
        if self._fd >= 0:
            fd = self._fd
            self._fd = -1
            try:
                os.close(fd)
            except OSError:
                pass
        if self._unlink_on_close and self._blk_file is not None:
            try:
                self._blk_file.unlink(missing_ok=True)
            except OSError:
                pass

    def __enter__(self) -> "HorizonWHTColdArchive":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


__all__ = [
    "DEFAULT_WHT_SEED",
    "DEFAULT_QJL_SEED",
    "LLOYD_2BIT",
    "LLOYD_3BIT",
    "LLOYD_4BIT",
    "rht_forward",
    "rht_inverse",
    "wht_record_bytes",
    "wht_quantize",
    "wht_dequantize",
    "wht_score_keys",
    "CenteredWHTBank",
    "HorizonWHTColdArchive",
]
