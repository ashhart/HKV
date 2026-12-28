"""HorizonKV NVMe Direct-I/O L4 Drop-In Engine for Qwen4-35B-A3B (`qwen4_exp`).

Stock Qwen4-35B-A3B uses 30 O(1) linear-attention layers + 10 full-attention layers equipped
with QSAIndexer (selecting top 2,048 tokens / 512 4-token blocks per query). Even with sparse
compute, stock Qwen4 still pins ALL 1,048,576 bf16 K/V vectors (20.0 GiB) + QSAIndexer keys
(5.0 GiB) = **25.0 GiB of GPU VRAM** per 1M-token session (100 GiB at B=4).

HorizonKV replaces ONLY the 10 full-attention caches with:
  1. O(1) GPU working state (`~10 MiB` hot window + `~40–44 MiB` cached decode working set =
     `~50–54 MiB` total active full-attention KV across all 10 layers).
  2. O(T) NVMe Direct-I/O (`F_NOCACHE` on macOS, page-aligned `fdatasync` + `POSIX_FADV_DONTNEED`
     on Linux) L4 cold store aligned to QSAIndexer's 4-token block granularity (`4,128 B` int8 K/V
     block + `256 B` fp16 indexer block + `260 B` Level-2 B=64 Super-Box):
       - **0.000 MiB permanent GPU VRAM** for cold K/V and cold indexer keys.
       - **O(1) permanent Host RAM** (`< 16 KiB/layer`, `0 B` on 256-tok boundary) for writable
         NVMe caches; O(T) NVMe disk storage (`~1.07 GiB/layer` at 1M tokens).
       - Exact full-scan per-query QSAIndexer selection for all `S > 1` chunks (zero cross-token
         cap) and for `S == 1` up to ~102K tokens (`n_sboxes <= 400`), with `int8` KV blocks.
       - Approximate fixed-budget (`top_sboxes=256`) Level-2 B=64 Super-Box pruning (using sound
         float32 upper bounds + Higham rounding margin + midpoint scores) for `S == 1` live decode
         refreshes above ~102K tokens (`refresh_interval`).
"""

from __future__ import annotations

import concurrent.futures
import copy
import fcntl
import hashlib
import hmac
import io
import json
import math
import os
import resource
import shutil
import sys
import tempfile
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Optional

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from horizonkv._gen_gc import (
    SessionGenerationPin,
    extract_generation_name,
    reclaim_superseded_generations,
)

_F_NOCACHE = getattr(fcntl, "F_NOCACHE", 48)
_IS_DARWIN = sys.platform == "darwin"
_HAS_FADVISE = hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED")
_PAGE_SIZE = max(4096, int(os.sysconf("SC_PAGE_SIZE"))) if hasattr(os, "sysconf") else 4096
_NOFILE_BUMPED = False
_POOL_LOCK = threading.Lock()
_NVME_POOL: Optional[concurrent.futures.ThreadPoolExecutor] = None
_ASYNC_PREFETCH_POOL: Optional[concurrent.futures.ThreadPoolExecutor] = None
_FP16_MIN_POS = float(np.nextafter(np.float16(0.0), np.float16(np.inf)))
_LINUX_SYNC_INTERVAL_BYTES = 16 * 1024 * 1024


def _pwrite_all(fd: int, data: bytes | memoryview, offset: int) -> None:
    mv = memoryview(data)
    total = len(mv)
    written = 0
    while written < total:
        n = os.pwrite(fd, mv[written:], offset + written)
        if n <= 0:
            raise OSError(f"Short pwrite on fd={fd}: wrote {written}/{total} bytes at offset {offset}")
        written += n


def _pread_all(fd: int, length: int, offset: int) -> bytes:
    if length <= 0:
        return b""
    chunks: list[bytes] = []
    remaining = length
    pos = offset
    while remaining > 0:
        chunk = os.pread(fd, remaining, pos)
        if not chunk:
            raise EOFError(f"Short pread on fd={fd}: read {length - remaining}/{length} bytes at offset {offset}")
        chunks.append(chunk)
        n = len(chunk)
        remaining -= n
        pos += n
    return chunks[0] if len(chunks) == 1 else b"".join(chunks)


def _fsync_dir(directory: Path) -> None:
    try:
        dfd = os.open(str(directory), os.O_RDONLY)
        try:
            os.fsync(dfd)
        finally:
            os.close(dfd)
    except Exception:
        pass


def _copy_fd_prefix(src_fd: int, dst_fd: int, n_bytes: int, chunk_sz: int = 16 * 1024 * 1024) -> None:
    """Stream-copy exact prefix of n_bytes from src_fd to dst_fd in bounded 16 MiB chunks without warming OS cache."""
    pos = 0
    while pos < n_bytes:
        want = min(chunk_sz, n_bytes - pos)
        buf = _pread_all(src_fd, want, pos)
        _pwrite_all(dst_fd, buf, pos)
        _drop_page_cache(src_fd, pos, want)
        _drop_page_cache(dst_fd, pos, want, sync=True)
        pos += want


def _copy_concat_fd_prefixes(
    src1_fd: int,
    n1_bytes: int,
    src2_fd: int,
    n2_bytes: int,
    dst_path: Path,
    overlay: Optional[bytes | memoryview] = None,
    chunk_sz: int = 16 * 1024 * 1024,
) -> None:
    """Stream-copy n1_bytes from src1_fd + n2_bytes from src2_fd (+ optional overlay) atomically into dst_path."""
    tmp_path = dst_path.with_name(f".{dst_path.name}.tmp_{uuid.uuid4().hex[:8]}")
    dfd = os.open(str(tmp_path), os.O_CREAT | os.O_RDWR | os.O_TRUNC, 0o600)
    try:
        _enable_nocache(dfd)
        dst_off = 0
        if n1_bytes > 0 and src1_fd >= 0:
            _copy_fd_prefix(src1_fd, dfd, n1_bytes, chunk_sz=chunk_sz)
            dst_off += n1_bytes
        if n2_bytes > 0 and src2_fd >= 0:
            pos = 0
            while pos < n2_bytes:
                want = min(chunk_sz, n2_bytes - pos)
                buf = _pread_all(src2_fd, want, pos)
                _pwrite_all(dfd, buf, dst_off + pos)
                _drop_page_cache(src2_fd, pos, want)
                _drop_page_cache(dfd, dst_off + pos, want, sync=True)
                pos += want
            dst_off += n2_bytes
        ov_len = len(overlay) if overlay is not None else 0
        if overlay is not None and ov_len > 0:
            _pwrite_all(dfd, overlay, dst_off)
            _drop_page_cache(dfd, dst_off, ov_len, sync=True)
            dst_off += ov_len
        os.fsync(dfd)
        _drop_page_cache(dfd, 0, dst_off)
    except Exception:
        os.close(dfd)
        tmp_path.unlink(missing_ok=True)
        raise
    os.close(dfd)
    os.replace(str(tmp_path), str(dst_path))


def _copy_exact_prefix(
    src_fd: int,
    dst_path: Path,
    n_bytes: int,
    overlay: Optional[bytes | memoryview] = None,
) -> None:
    """Copy exact prefix of n_bytes from src_fd (+ optional overlay) into dst_path atomically with F_NOCACHE + fsync."""
    _copy_concat_fd_prefixes(src_fd, n_bytes, -1, 0, dst_path, overlay=overlay)


def _mx_to_lossless_np(arr: mx.array) -> tuple[np.ndarray, str]:
    """Losslessly serialize an MLX array (bfloat16 stored as raw uint16 bits!)."""
    dt = str(arr.dtype)
    if arr.dtype == mx.bfloat16:
        raw = arr.view(mx.uint16)
        mx.eval(raw)
        return np.array(raw, copy=True), "bfloat16"
    mx.eval(arr)
    return np.array(arr, copy=True), dt


def _np_to_lossless_mx(arr_np: np.ndarray, dtype_str: str) -> mx.array:
    """Restore an MLX array losslessly from `_mx_to_lossless_np`."""
    if "bfloat16" in dtype_str and arr_np.dtype == np.uint16:
        return mx.array(arr_np).view(mx.bfloat16)
    out = mx.array(arr_np)
    if "bfloat16" in dtype_str:
        return out.astype(mx.bfloat16)
    if "float16" in dtype_str:
        return out.astype(mx.float16)
    if "float32" in dtype_str:
        return out.astype(mx.float32)
    return out


def _get_nvme_pool() -> concurrent.futures.ThreadPoolExecutor:
    global _NVME_POOL
    if _NVME_POOL is None:
        with _POOL_LOCK:
            if _NVME_POOL is None:
                _NVME_POOL = concurrent.futures.ThreadPoolExecutor(max_workers=16)
    return _NVME_POOL


def _get_async_prefetch_pool() -> concurrent.futures.ThreadPoolExecutor:
    global _ASYNC_PREFETCH_POOL
    if _ASYNC_PREFETCH_POOL is None:
        with _POOL_LOCK:
            if _ASYNC_PREFETCH_POOL is None:
                _ASYNC_PREFETCH_POOL = concurrent.futures.ThreadPoolExecutor(
                    max_workers=2,
                    thread_name_prefix="hkv_prefetch",
                )
    return _ASYNC_PREFETCH_POOL


def _ensure_nofile(min_limit: int = 4096) -> None:
    global _NOFILE_BUMPED
    if _NOFILE_BUMPED:
        return
    try:
        soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
        target = min(max(soft, min_limit), hard if hard != resource.RLIM_INFINITY else min_limit)
        if target > soft:
            resource.setrlimit(resource.RLIMIT_NOFILE, (target, hard))
    except Exception:
        pass
    _NOFILE_BUMPED = True


def _enable_nocache(fd: int) -> None:
    if _IS_DARWIN:
        try:
            fcntl.fcntl(fd, _F_NOCACHE, 1)
        except Exception:
            pass


def _drop_page_cache(fd: int, offset: int = 0, length: int = 0, *, sync: bool = False) -> None:
    """Evict Linux OS page cache on 4 KiB-aligned boundaries (flushing dirty pages when sync=True)."""
    if (not _IS_DARWIN) and _HAS_FADVISE and fd >= 0:
        try:
            if sync:
                if hasattr(os, "fdatasync"):
                    os.fdatasync(fd)
                else:
                    os.fsync(fd)
            if offset == 0 and length == 0:
                aligned_off, aligned_len = 0, 0
            else:
                pg = _PAGE_SIZE
                aligned_off = (max(0, int(offset)) // pg) * pg
                if length > 0:
                    end = max(0, int(offset)) + int(length)
                    aligned_end = ((end + pg - 1) // pg) * pg
                    aligned_len = aligned_end - aligned_off
                else:
                    aligned_len = 0
            os.posix_fadvise(fd, aligned_off, aligned_len, os.POSIX_FADV_DONTNEED)
        except Exception:
            pass


def _fp16_scale_ceil(amax: np.ndarray) -> np.ndarray:
    """Compute float16 scale s >= amax / 127.0 so 127 * float32(s) >= amax (exact zero-underestimation)."""
    amax_f64 = np.asarray(amax, dtype=np.float64)
    raw = np.maximum(amax_f64 / 127.0, _FP16_MIN_POS).astype(np.float16)
    # Handle any float16 underflow or downward rounding strictly
    for _ in range(4):
        under = (raw.astype(np.float64) * 127.0) < amax_f64
        if not np.any(under):
            break
        raw = np.where(under, np.nextafter(raw, np.float16(np.inf)), raw)
    return raw


def _fp16_ceil(x: np.ndarray) -> np.ndarray:
    """Round non-negative float64 values up to float16 (fp16(x) >= x, inf on overflow)."""
    x64 = np.asarray(x, dtype=np.float64)
    h = x64.astype(np.float16)
    return np.where(h.astype(np.float64) < x64, np.nextafter(h, np.float16(np.inf)), h)


def exact_index_encode(keys: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-key INT8 certified index of fp16 QSAIndexer keys: codes, fp16 scale, fp16 rho >= ||k - codes*scale||."""
    k64 = np.asarray(keys, dtype=np.float16).astype(np.float64)
    scale = _fp16_scale_ceil(np.abs(k64).max(axis=-1))
    s64 = scale.astype(np.float64)[:, None]
    codes = np.clip(np.rint(k64 / s64), -127.0, 127.0).astype(np.int8)
    rho = _fp16_ceil(np.linalg.norm(k64 - codes.astype(np.float64) * s64, axis=-1))
    return codes, scale, rho


def exact_index_bounds(
    q_f: np.ndarray,      # (H_idx, Di) float32
    codes: np.ndarray,    # (n, Di) int8
    scale: np.ndarray,    # (n,) float16
    rho: np.ndarray,      # (n,) float16
    inv_sq: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Certified [L, U] (float64) around the float32 score sum_h relu(q_h . k) * inv_sq of every indexed key.

    Margin per head: ||q_h|| * rho (quantization) + c_d * ||q_h|| * (||k~|| + rho), which covers the float32
    rounding of both this bound and the float32 reference score (gamma_Di <= Di * 2^-24, c_d = (Di + 4) * 2^-22).
    """
    q64 = np.asarray(q_f, dtype=np.float64)
    Di = int(q64.shape[-1])
    c_d = float((Di + 4) * (2.0 ** -22))
    q_l2 = np.linalg.norm(q64, axis=-1)[:, None]                       # (H, 1)
    cf = codes.astype(np.float32)
    s64 = scale.astype(np.float64)
    r64 = rho.astype(np.float64)
    a = (np.asarray(q_f, dtype=np.float32) @ cf.T).astype(np.float64) * s64[None, :]  # (H, n)
    kt_l2 = np.linalg.norm(cf, axis=-1).astype(np.float64) * s64      # ||k~||
    e = q_l2 * (r64 + c_d * (kt_l2 + r64))[None, :]
    lo = np.maximum(a - e, 0.0).sum(axis=0) * inv_sq * (1.0 - 2.0 ** -18)
    hi = np.maximum(a + e, 0.0).sum(axis=0) * inv_sq * (1.0 + 2.0 ** -18)
    return lo, hi


class HorizonQwen4LayerCache:
    """Drop-in O(1)-GPU + O(1)-Host-RAM / O(T)-NVMe Direct-I/O cache for one Qwen4 full_attention layer."""

    def __init__(
        self,
        n_kv_heads: int = 2,
        head_dim: int = 256,
        idx_dim: int = 128,
        compress_ratio: int = 4,
        disk_path: Optional[Path] = None,
        hot_window: int = 512,
        refresh_interval: int = 16,
        dtype: mx.Dtype = mx.bfloat16,
        unlink_on_close: bool = True,
        refresh_phase: int = 0,
        flush_phase: int = 0,
        async_prefetch: bool = True,
        encrypt_l4: bool = False,
        encryption_key: Optional[bytes | bytearray | memoryview | str] = None,
        _session_cipher: Optional[Any] = None,
        _layer_cipher: Optional[Any] = None,
        exact_select: bool = False,
    ):
        self.n_kv_heads = int(n_kv_heads)
        self.head_dim = int(head_dim)
        self.idx_dim = int(idx_dim)
        self.r = int(compress_ratio)
        self.hot_window = max(1, int(hot_window))
        self.refresh_interval = max(1, int(refresh_interval))
        self.refresh_phase = int(refresh_phase)
        self.flush_phase = int(flush_phase)
        self.async_prefetch = bool(async_prefetch)
        self.dtype = dtype
        self.disk_path = Path(disk_path) if disk_path is not None else None
        self._unlink_on_close = bool(unlink_on_close)

        # Opt-in exact decode selection: resident per-key INT8 index (132 B/key at Di=128) -> certified [L, U]
        # screen + exact fp16 rerank of the survivors (replaces the UB + midpoint Super-Box seed heuristic).
        self.exact_select: bool = bool(exact_select)
        self._xq_codes: Optional[np.ndarray] = None   # (cap, Di) int8
        self._xq_scale: Optional[np.ndarray] = None   # (cap,) float16
        self._xq_rho: Optional[np.ndarray] = None     # (cap,) float16, rho >= ||k - k~||
        self._xq_n: int = 0

        self.offset: int = 0
        self.n_blocks: int = 0
        self.sbox_size: int = 64  # 64 QSAIndexer blocks (256 tokens) per Level-2 Super-Box
        self.n_sboxes: int = 0
        self._sbox_tail_n: int = 0

        # Immutable prefix + isolated overlay (RAM overlay for RAM snapshots; lazy temp NVMe deltas for disk!)
        self._readonly_base: bool = False
        self._base_n_blocks: int = 0
        self._base_n_sboxes: int = 0
        self._ov_kv: Optional[np.ndarray] = None
        self._ov_idx: Optional[np.ndarray] = None
        self._ov_sbox: Optional[np.ndarray] = None
        self._base_idx_tail: Optional[np.ndarray] = None  # <64 trailing .idx keys for readonly encrypted base
        self._ov_cap: int = 0
        self._ov_sbox_cap: int = 0
        self._linux_dirty_bytes: int = 0
        # Per-reader lazy temp NVMe delta files for resumed / snapshotted disk-backed caches (strictly O(1) Host RAM!)
        self._delta_kv_fd: int = -1
        self._delta_idx_fd: int = -1
        self._delta_sbox_fd: int = -1
        self._delta_kv_file: Optional[Path] = None
        self._delta_idx_file: Optional[Path] = None
        self._delta_sbox_file: Optional[Path] = None
        self._delta_session_cipher: Optional[Any] = None
        self._delta_layer_cipher: Optional[Any] = None
        self._delta_disk_kv_bytes: int = 0
        self._delta_disk_idx_bytes: int = 0
        self._delta_disk_sbox_bytes: int = 0

        # O(1) GPU working state
        self.idx_tail: Optional[mx.array] = None      # (1, <r, idx_dim)
        self.kv_tail_k: Optional[mx.array] = None     # (1, G, <r, D)
        self.kv_tail_v: Optional[mx.array] = None     # (1, G, <r, D)
        self.hot_k: Optional[mx.array] = None         # (1, G, <=W, D)
        self.hot_v: Optional[mx.array] = None         # (1, G, <=W, D)
        self.hot_start: int = 0

        # Cached decode L4 working set (reused across refresh_interval steps for flat fast decode!)
        self._dec_k: Optional[mx.array] = None        # (1, G, <=2176, D)
        self._dec_v: Optional[mx.array] = None        # (1, G, <=2176, D)
        self._dec_pos: Optional[np.ndarray] = None    # (<=2176,) int32 global token positions of _dec_k/v
        self._dec_max_pos: int = -1                   # all tokens <= _dec_max_pos covered by _dec_k/v
        self._dec_age: int = 0
        self._refresh_count: int = 0                  # telemetry counter for live L4 refreshes!
        self._pending_prefetch: Optional[concurrent.futures.Future] = None
        self._settled_prefetch: Optional[tuple[Any, ...]] = None
        self._gen_pin: Optional[SessionGenerationPin] = None
        self._async_prefetch_hits: int = 0
        self._async_prefetch_wait_ms: float = 0.0

        # Exact NVMe Direct-I/O byte & op counters (zero hot-path overhead)
        self._io_kv_read_bytes: int = 0
        self._io_idx_read_bytes: int = 0
        self._io_sbox_read_bytes: int = 0
        self._io_write_bytes: int = 0
        self._io_read_ops: int = 0
        self._io_write_ops: int = 0

        # Packed block dtypes (aligned to QSAIndexer's 4-token block!)
        G, r, D, Di = self.n_kv_heads, self.r, self.head_dim, self.idx_dim
        self._kv_dtype = np.dtype(
            [
                ("k", np.int8, (G, r, D)),
                ("v", np.int8, (G, r, D)),
                ("ks", np.float16, (G, r)),
                ("vs", np.float16, (G, r)),
            ],
            align=False,
        )
        self._idx_dtype = np.dtype(
            [
                ("bk", np.float16, (Di,)),
            ],
            align=False,
        )
        # Level-2 exact [floor(min), ceil(max)] Super-Box over 64 QSAIndexer blocks (260 B -> 1.01 MiB @ 1M!)
        self._sbox_dtype = np.dtype(
            [
                ("bmin", np.int8, (Di,)),
                ("bmax", np.int8, (Di,)),
                ("bscale", np.float16),
                ("pad", np.uint16),
            ],
            align=False,
        )
        self._kv_bytes = int(self._kv_dtype.itemsize)
        self._idx_bytes = int(self._idx_dtype.itemsize)
        self._sbox_bytes = int(self._sbox_dtype.itemsize)

        # Optional per-session hardware AES-256-GCM AEAD encryption + crypto-shredding
        self._session_cipher: Optional[Any] = None
        self._layer_cipher: Optional[Any] = None
        if _layer_cipher is not None:
            self._session_cipher = _session_cipher if _session_cipher is not None else _layer_cipher.session
            self._session_cipher.retain()
            self._layer_cipher = _layer_cipher
        elif encrypt_l4 or encryption_key is not None:
            from horizonkv.crypto import L4SessionCipher

            self._session_cipher = L4SessionCipher(master_key=encryption_key)
            self._layer_cipher = self._session_cipher.for_layer(0)
        self.encrypt_l4: bool = self._layer_cipher is not None
        self._disk_kv_bytes: int = (
            self._layer_cipher.disk_record_bytes(self._kv_bytes) if self._layer_cipher is not None else self._kv_bytes
        )
        self._idx_page_plain_bytes: int = self.sbox_size * self._idx_bytes
        self._disk_idx_bytes: int = (
            self._layer_cipher.disk_record_bytes(self._idx_bytes) if self._layer_cipher is not None else self._idx_bytes
        )
        # Encrypted .idx stores 64-block (16 KiB) Super-Box pages for 64x fewer GCM calls & near-zero GIL contention!
        self._disk_idx_page_bytes: int = (
            self._layer_cipher.disk_record_bytes(self._idx_page_plain_bytes)
            if self._layer_cipher is not None
            else self._idx_page_plain_bytes
        )
        self._disk_sbox_bytes: int = (
            self._layer_cipher.disk_record_bytes(self._sbox_bytes) if self._layer_cipher is not None else self._sbox_bytes
        )
        self._delta_disk_kv_bytes = self._disk_kv_bytes
        self._delta_disk_idx_bytes = self._disk_idx_bytes
        self._delta_disk_sbox_bytes = self._disk_sbox_bytes
        # Precomputed byte layout for zero-copy Metal GPU pack/unpack (zero CPU strided field copies)
        self._off_k = int(self._kv_dtype.fields["k"][1])
        self._sz_k = int(self._kv_dtype.fields["k"][0].itemsize)
        self._off_v = int(self._kv_dtype.fields["v"][1])
        self._sz_v = int(self._kv_dtype.fields["v"][0].itemsize)
        self._off_ks = int(self._kv_dtype.fields["ks"][1])
        self._sz_ks = int(self._kv_dtype.fields["ks"][0].itemsize)
        self._off_vs = int(self._kv_dtype.fields["vs"][1])
        self._sz_vs = int(self._kv_dtype.fields["vs"][0].itemsize)
        assert (
            self._off_k == 0
            and self._off_v == self._sz_k
            and self._off_ks == self._off_v + self._sz_v
            and self._off_vs == self._off_ks + self._sz_ks
            and self._off_vs + self._sz_vs == self._kv_bytes
        ), "Unexpected _kv_dtype byte layout"
        self._sbox_tail = np.empty((self.sbox_size, Di), dtype=np.float16)

        # RAM fallback lists (used only if disk_path is None)
        self._ram_kv: Optional[np.ndarray] = None
        self._ram_idx: Optional[np.ndarray] = None
        self._ram_sbox: Optional[np.ndarray] = None
        self._ram_cap: int = 0
        self._ram_sbox_cap: int = 0

        # NVMe Direct-I/O file descriptors
        self._kv_fd: int = -1
        self._idx_fd: int = -1
        self._sbox_fd: int = -1
        self._kv_file: Optional[Path] = None
        self._idx_file: Optional[Path] = None
        self._sbox_file: Optional[Path] = None
        self._owns_fds: bool = True

        if self.disk_path is not None:
            _ensure_nofile(4096)
            self.disk_path.parent.mkdir(parents=True, exist_ok=True)
            self._kv_file = Path(f"{self.disk_path}.kv")
            self._idx_file = Path(f"{self.disk_path}.idx")
            self._sbox_file = Path(f"{self.disk_path}.sbox")
            self._kv_fd = os.open(str(self._kv_file), os.O_CREAT | os.O_RDWR | os.O_TRUNC, 0o600)
            self._idx_fd = os.open(str(self._idx_file), os.O_CREAT | os.O_RDWR | os.O_TRUNC, 0o600)
            self._sbox_fd = os.open(str(self._sbox_file), os.O_CREAT | os.O_RDWR | os.O_TRUNC, 0o600)
            _enable_nocache(self._kv_fd)
            _enable_nocache(self._idx_fd)
            _enable_nocache(self._sbox_fd)

    # Compatibility with Qwen4ExpModel.__call__ and mlx_lm LRUPromptCache / _BaseCache
    def __getitem__(self, idx: int) -> "HorizonQwen4LayerCache":
        return self

    def make_mask(self, N: int, return_array: bool = False, window_size: Optional[int] = None):
        if N == 1:
            return None
        return "causal"

    @property
    def state(self) -> list[mx.array]:
        return [
            x
            for x in (
                self.hot_k,
                self.hot_v,
                self.kv_tail_k,
                self.kv_tail_v,
                self.idx_tail,
                self._dec_k,
                self._dec_v,
            )
            if x is not None
        ]

    @property
    def nbytes(self) -> int:
        return self.gpu_kv_bytes() + self.host_bytes()

    def is_trimmable(self) -> bool:
        return False

    def empty(self) -> bool:
        return self.offset == 0

    def size(self) -> int:
        return self.offset

    @property
    def is_disk(self) -> bool:
        return self.disk_path is not None

    def _record_read(
        self,
        kind: int,
        n_bytes: int,
        n_ops: int,
        _io_acc: Optional[list[int]] = None,
    ) -> None:
        if _io_acc is not None:
            _io_acc[kind] += n_bytes
            _io_acc[3] += n_ops
            return
        if kind == 0:
            self._io_kv_read_bytes += n_bytes
        elif kind == 1:
            self._io_idx_read_bytes += n_bytes
        else:
            self._io_sbox_read_bytes += n_bytes
        self._io_read_ops += n_ops

    def _absorb_prefetch_io(self, pf_io: tuple[int, int, int, int]) -> None:
        kv_b, idx_b, sbox_b, r_ops = pf_io
        self._io_kv_read_bytes += int(kv_b)
        self._io_idx_read_bytes += int(idx_b)
        self._io_sbox_read_bytes += int(sbox_b)
        self._io_read_ops += int(r_ops)

    def l4_io_stats(self) -> dict[str, int | float]:
        """Exact cumulative NVMe Direct-I/O byte & operation counters for this layer."""
        kv_r = int(self._io_kv_read_bytes)
        idx_r = int(self._io_idx_read_bytes)
        sbox_r = int(self._io_sbox_read_bytes)
        tot_r = kv_r + idx_r + sbox_r
        return {
            "l4_read_bytes": tot_r,
            "l4_kv_read_bytes": kv_r,
            "l4_idx_read_bytes": idx_r,
            "l4_sbox_read_bytes": sbox_r,
            "l4_write_bytes": int(self._io_write_bytes),
            "l4_read_ops": int(self._io_read_ops),
            "l4_write_ops": int(self._io_write_ops),
            "l4_blocks_read": int(kv_r // max(1, self._disk_kv_bytes)),
            "l4_read_ms": round(float(self._async_prefetch_wait_ms), 4),
        }

    def reset_io_stats(self) -> None:
        """Reset cumulative NVMe Direct-I/O byte & operation counters for this layer."""
        self._io_kv_read_bytes = 0
        self._io_idx_read_bytes = 0
        self._io_sbox_read_bytes = 0
        self._io_write_bytes = 0
        self._io_read_ops = 0
        self._io_write_ops = 0

    def _wait_prefetch_preserve(self) -> None:
        """Wait for any pending background NVMe prefetch, clearing `_pending_prefetch` while
        preserving its settled result in `_settled_prefetch` for transparent saves."""
        fut = getattr(self, "_pending_prefetch", None)
        if fut is not None:
            self._pending_prefetch = None
            concurrent.futures.wait([fut])
            try:
                self._settled_prefetch = fut.result()
            except Exception as exc:
                if type(exc).__name__ in ("L4IntegrityError", "L4ShreddedError"):
                    raise

    def _drain_prefetch(self) -> None:
        """Cancel or wait on any pending background NVMe prefetch before FD close or state mutation."""
        self._settled_prefetch = None
        fut = getattr(self, "_pending_prefetch", None)
        if fut is None:
            return
        self._pending_prefetch = None
        if not fut.cancel():
            try:
                res = fut.result()
                if isinstance(res, tuple) and len(res) >= 6:
                    self._absorb_prefetch_io(res[5])
            except Exception as exc:
                if type(exc).__name__ in ("L4IntegrityError", "L4ShreddedError"):
                    raise

    def _ensure_delta_files(self) -> None:
        """Lazily open per-reader temp NVMe delta files so resumed/snapshotted caches stay strictly O(1) Host RAM."""
        if self._delta_kv_fd >= 0 and self._delta_idx_fd >= 0 and self._delta_sbox_fd >= 0:
            return
        _ensure_nofile(4096)
        delta_dir: Path
        if self.disk_path is not None and self.disk_path.parent.exists() and os.access(str(self.disk_path.parent), os.W_OK):
            delta_dir = self.disk_path.parent
        else:
            delta_dir = Path(tempfile.gettempdir())
        tag = f".hkv_q4_delta_{os.getpid()}_{uuid.uuid4().hex[:8]}"
        kv_p = delta_dir / f"{tag}.kv"
        idx_p = delta_dir / f"{tag}.idx"
        sbox_p = delta_dir / f"{tag}.sbox"
        kv_fd = -1
        idx_fd = -1
        sbox_fd = -1
        dsc: Optional[Any] = None
        dlc: Optional[Any] = None
        try:
            if self.encrypt_l4:
                if self._session_cipher is None:
                    raise RuntimeError("Encrypted Qwen4 cache has already been closed / crypto-shredded.")
                dsc = self._session_cipher.spawn_fork()
                lidx = self._layer_cipher.layer_idx if self._layer_cipher is not None else 0
                dlc = dsc.for_layer(lidx)
            kv_fd = os.open(str(kv_p), os.O_CREAT | os.O_RDWR | os.O_TRUNC, 0o600)
            idx_fd = os.open(str(idx_p), os.O_CREAT | os.O_RDWR | os.O_TRUNC, 0o600)
            sbox_fd = os.open(str(sbox_p), os.O_CREAT | os.O_RDWR | os.O_TRUNC, 0o600)
            _enable_nocache(kv_fd)
            _enable_nocache(idx_fd)
            _enable_nocache(sbox_fd)
        except Exception:
            for fd in (kv_fd, idx_fd, sbox_fd):
                if fd >= 0:
                    try:
                        os.close(fd)
                    except Exception:
                        pass
            for p in (kv_p, idx_p, sbox_p):
                try:
                    p.unlink(missing_ok=True)
                except Exception:
                    pass
            if dsc is not None:
                dsc.release()
            raise
        self._delta_kv_fd = kv_fd
        self._delta_idx_fd = idx_fd
        self._delta_sbox_fd = sbox_fd
        self._delta_kv_file = kv_p
        self._delta_idx_file = idx_p
        self._delta_sbox_file = sbox_p
        self._delta_session_cipher = dsc
        self._delta_layer_cipher = dlc
        self._delta_disk_kv_bytes = (
            dlc.disk_record_bytes(self._kv_bytes) if dlc is not None else self._kv_bytes
        )
        self._delta_disk_idx_bytes = (
            dlc.disk_record_bytes(self._idx_bytes) if dlc is not None else self._idx_bytes
        )
        self._delta_disk_sbox_bytes = (
            dlc.disk_record_bytes(self._sbox_bytes) if dlc is not None else self._sbox_bytes
        )

    def _freeze_inplace_readonly(self) -> None:
        """Freeze a live writable disk cache to O_RDONLY base after an in-place commit so future writes hit deltas."""
        self._drain_prefetch()
        if not self.is_disk or self._readonly_base:
            self._unlink_on_close = False
            return
        if self._kv_file is None or self._idx_file is None:
            self._unlink_on_close = False
            return
        old_kv, old_idx, old_sbox = self._kv_fd, self._idx_fd, self._sbox_fd
        new_kv = -1
        new_idx = -1
        new_sbox = -1
        try:
            new_kv = os.open(str(self._kv_file), os.O_RDONLY)
            new_idx = os.open(str(self._idx_file), os.O_RDONLY)
            _enable_nocache(new_kv)
            _enable_nocache(new_idx)
            if self._sbox_file is not None and self._sbox_file.exists():
                new_sbox = os.open(str(self._sbox_file), os.O_RDONLY)
                _enable_nocache(new_sbox)
        except Exception:
            for fd in (new_kv, new_idx, new_sbox):
                if fd >= 0:
                    try:
                        os.close(fd)
                    except Exception:
                        pass
            self._unlink_on_close = False
            return
        self._kv_fd = new_kv
        self._idx_fd = new_idx
        self._sbox_fd = new_sbox
        for fd in (old_kv, old_idx, old_sbox):
            if fd >= 0:
                try:
                    os.close(fd)
                except Exception:
                    pass
        self._unlink_on_close = False
        self._readonly_base = True
        self._base_n_blocks = self.n_blocks
        self._base_n_sboxes = self.n_sboxes
        if self.encrypt_l4 and self._sbox_tail_n > 0:
            self._base_idx_tail = self._sbox_tail[: self._sbox_tail_n].copy()

    def close(self) -> None:
        self._drain_prefetch()
        if getattr(self, "_owns_fds", False):
            for attr in ("_kv_fd", "_idx_fd", "_sbox_fd"):
                fd = getattr(self, attr, -1)
                if fd >= 0:
                    try:
                        os.close(fd)
                    except Exception:
                        pass
                    setattr(self, attr, -1)
            if getattr(self, "_unlink_on_close", False):
                for p in (
                    getattr(self, "_kv_file", None),
                    getattr(self, "_idx_file", None),
                    getattr(self, "_sbox_file", None),
                ):
                    if p is not None:
                        try:
                            p.unlink(missing_ok=True)
                        except Exception:
                            pass
        for attr in ("_delta_kv_fd", "_delta_idx_fd", "_delta_sbox_fd"):
            fd = getattr(self, attr, -1)
            if fd >= 0:
                try:
                    os.close(fd)
                except Exception:
                    pass
                setattr(self, attr, -1)
        for attr in ("_delta_kv_file", "_delta_idx_file", "_delta_sbox_file"):
            p = getattr(self, attr, None)
            if p is not None:
                try:
                    p.unlink(missing_ok=True)
                except Exception:
                    pass
                setattr(self, attr, None)
        dsc = getattr(self, "_delta_session_cipher", None)
        if dsc is not None:
            self._delta_session_cipher = None
            self._delta_layer_cipher = None
            dsc.release()
        sc = getattr(self, "_session_cipher", None)
        if sc is not None:
            self._session_cipher = None
            self._layer_cipher = None
            sc.release()
        gpin = getattr(self, "_gen_pin", None)
        if gpin is not None:
            self._gen_pin = None
            try:
                gpin.release()
            except Exception:
                pass
        self._xq_codes = None
        self._xq_scale = None
        self._xq_rho = None
        self._xq_n = 0

    def __del__(self) -> None:
        self.close()

    def snapshot(self) -> "HorizonQwen4LayerCache":
        """Isolated lightweight fork with duped FDs and private append overlay (parent-close & sibling-write safe)."""
        self._drain_prefetch()
        retained_sc = False
        if self._session_cipher is not None:
            self._session_cipher.retain()
            retained_sc = True
        kv_dup = -1
        idx_dup = -1
        sbox_dup = -1
        if self.is_disk:
            if self._kv_fd < 0 or self._idx_fd < 0:
                if retained_sc and self._session_cipher is not None:
                    self._session_cipher.release()
                raise ValueError("Cannot snapshot a closed disk-backed HorizonQwen4LayerCache")
            try:
                kv_dup = os.dup(self._kv_fd)
                idx_dup = os.dup(self._idx_fd)
                if self._sbox_fd >= 0:
                    sbox_dup = os.dup(self._sbox_fd)
            except Exception:
                for fd in (kv_dup, idx_dup, sbox_dup):
                    if fd >= 0:
                        try:
                            os.close(fd)
                        except Exception:
                            pass
                if retained_sc and self._session_cipher is not None:
                    self._session_cipher.release()
                raise

        ns = copy.copy(self)
        # Immediately detach parent ownership before setting duped FDs so an exception can never close parent FDs!
        ns._owns_fds = False
        ns._unlink_on_close = False
        ns._kv_fd = -1
        ns._idx_fd = -1
        ns._sbox_fd = -1
        ns._delta_kv_fd = -1
        ns._delta_idx_fd = -1
        ns._delta_sbox_fd = -1
        ns._delta_kv_file = None
        ns._delta_idx_file = None
        ns._delta_sbox_file = None
        ns._delta_session_cipher = None
        ns._delta_layer_cipher = None
        ns._session_cipher = self._session_cipher if retained_sc else None
        if self.is_disk:
            ns._kv_fd = kv_dup
            ns._idx_fd = idx_dup
            ns._sbox_fd = sbox_dup
            ns._owns_fds = True
            ns._unlink_on_close = False

        if self._readonly_base:
            ns._readonly_base = True
            ns._base_n_blocks = self._base_n_blocks
            ns._base_n_sboxes = self._base_n_sboxes
            ns._base_idx_tail = self._base_idx_tail.copy() if self._base_idx_tail is not None else None
            ov_n = self.n_blocks - self._base_n_blocks
            ov_sb = self.n_sboxes - self._base_n_sboxes
            ns._ov_kv = None
            ns._ov_idx = None
            ns._ov_sbox = None
            ns._ov_cap = 0
            ns._ov_sbox_cap = 0
            if self.is_disk:
                # Copy existing disk delta prefix into snapshot's own isolated temp NVMe delta files (O(1) Host RAM!)
                if (ov_n > 0 and self._delta_kv_fd >= 0) or (ov_sb > 0 and self._delta_sbox_fd >= 0):
                    try:
                        ns._ensure_delta_files()
                        if ov_n > 0 and self._delta_kv_fd >= 0:
                            if self.encrypt_l4 and self._delta_layer_cipher is not None and ns._delta_layer_cipher is not None:
                                sub = 2048
                                for d0 in range(0, ov_n, sub):
                                    d1 = min(d0 + sub, ov_n)
                                    cnt = d1 - d0
                                    k_raw = _pread_all(self._delta_kv_fd, cnt * self._delta_disk_kv_bytes, d0 * self._delta_disk_kv_bytes)
                                    k_pt = self._delta_layer_cipher.decrypt_records("kv", d0, k_raw, self._kv_bytes)
                                    k_enc = ns._delta_layer_cipher.encrypt_records("kv", d0, k_pt, self._kv_bytes)
                                    _pwrite_all(ns._delta_kv_fd, k_enc, d0 * ns._delta_disk_kv_bytes)
                                    i_raw = _pread_all(self._delta_idx_fd, cnt * self._delta_disk_idx_bytes, d0 * self._delta_disk_idx_bytes)
                                    i_pt = self._delta_layer_cipher.decrypt_records("idx", d0, i_raw, self._idx_bytes)
                                    i_enc = ns._delta_layer_cipher.encrypt_records("idx", d0, i_pt, self._idx_bytes)
                                    _pwrite_all(ns._delta_idx_fd, i_enc, d0 * ns._delta_disk_idx_bytes)
                            else:
                                _copy_fd_prefix(self._delta_kv_fd, ns._delta_kv_fd, ov_n * self._delta_disk_kv_bytes)
                                _copy_fd_prefix(self._delta_idx_fd, ns._delta_idx_fd, ov_n * self._delta_disk_idx_bytes)
                        if ov_sb > 0 and self._delta_sbox_fd >= 0:
                            if self.encrypt_l4 and self._delta_layer_cipher is not None and ns._delta_layer_cipher is not None:
                                sub = 2048
                                for s0 in range(0, ov_sb, sub):
                                    s1 = min(s0 + sub, ov_sb)
                                    cnt = s1 - s0
                                    s_raw = _pread_all(self._delta_sbox_fd, cnt * self._delta_disk_sbox_bytes, s0 * self._delta_disk_sbox_bytes)
                                    s_pt = self._delta_layer_cipher.decrypt_records("sbox", s0, s_raw, self._sbox_bytes)
                                    s_enc = ns._delta_layer_cipher.encrypt_records("sbox", s0, s_pt, self._sbox_bytes)
                                    _pwrite_all(ns._delta_sbox_fd, s_enc, s0 * ns._delta_disk_sbox_bytes)
                            else:
                                _copy_fd_prefix(self._delta_sbox_fd, ns._delta_sbox_fd, ov_sb * self._delta_disk_sbox_bytes)
                    except Exception:
                        ns.close()
                        raise
            else:
                if ov_n > 0 and self._ov_kv is not None and self._ov_idx is not None:
                    ns._ov_kv = self._ov_kv[:ov_n].copy()
                    ns._ov_idx = self._ov_idx[:ov_n].copy()
                    ns._ov_cap = ov_n
                if ov_sb > 0 and self._ov_sbox is not None:
                    ns._ov_sbox = self._ov_sbox[:ov_sb].copy()
                    ns._ov_sbox_cap = ov_sb
        else:
            ns._readonly_base = True
            ns._base_n_blocks = self.n_blocks
            ns._base_n_sboxes = self.n_sboxes
            if self.encrypt_l4 and self._sbox_tail_n > 0:
                ns._base_idx_tail = self._sbox_tail[: self._sbox_tail_n].copy()
            else:
                ns._base_idx_tail = None
            ns._ov_kv = None
            ns._ov_idx = None
            ns._ov_sbox = None
            ns._ov_cap = 0
            ns._ov_sbox_cap = 0

        ns._sbox_tail = self._sbox_tail.copy()
        if self._xq_codes is not None:
            ns._xq_codes = self._xq_codes[: self._xq_n].copy()
            ns._xq_scale = self._xq_scale[: self._xq_n].copy()
            ns._xq_rho = self._xq_rho[: self._xq_n].copy()
        ns._dec_k = None
        ns._dec_v = None
        ns._dec_pos = None
        ns._dec_max_pos = -1
        ns._dec_age = 0
        ns._pending_prefetch = None
        ns._settled_prefetch = None
        ns._gen_pin = self._gen_pin.retain() if getattr(self, "_gen_pin", None) is not None else None
        ns._async_prefetch_hits = 0
        ns._async_prefetch_wait_ms = 0.0
        ns._linux_dirty_bytes = 0
        ns._io_kv_read_bytes = 0
        ns._io_idx_read_bytes = 0
        ns._io_sbox_read_bytes = 0
        ns._io_write_bytes = 0
        ns._io_read_ops = 0
        ns._io_write_ops = 0
        return ns

    def __deepcopy__(self, memo: dict[int, Any]) -> "HorizonQwen4LayerCache":
        """Independent writable fork compatible with mlx_lm LRUPromptCache prefix reuse (16 MiB streaming copy)."""
        self._drain_prefetch()
        if self.is_disk and self.disk_path is not None:
            if self._readonly_base:
                fork_dp = Path(tempfile.gettempdir()) / f"hkv_q4_fork_{os.getpid()}_{uuid.uuid4().hex[:8]}"
            else:
                fork_dp = self.disk_path.with_name(f"{self.disk_path.name}.fork_{uuid.uuid4().hex[:8]}")
        else:
            fork_dp = None
        fork_sc: Optional[Any] = None
        fork_lc: Optional[Any] = None
        if self.encrypt_l4:
            if self._session_cipher is None:
                raise RuntimeError("Encrypted Qwen4 cache has already been closed / crypto-shredded.")
            fork_sc = self._session_cipher.spawn_fork()
            lidx = self._layer_cipher.layer_idx if self._layer_cipher is not None else 0
            fork_lc = fork_sc.for_layer(lidx)
        try:
            nc = HorizonQwen4LayerCache(
                n_kv_heads=self.n_kv_heads,
                head_dim=self.head_dim,
                idx_dim=self.idx_dim,
                compress_ratio=self.r,
                disk_path=fork_dp,
                hot_window=self.hot_window,
                refresh_interval=self.refresh_interval,
                dtype=self.dtype,
                unlink_on_close=True,
                refresh_phase=self.refresh_phase,
                flush_phase=self.flush_phase,
                async_prefetch=self.async_prefetch,
                encrypt_l4=self.encrypt_l4,
                _session_cipher=fork_sc,
                _layer_cipher=fork_lc,
                exact_select=self.exact_select,
            )
        finally:
            if fork_sc is not None:
                fork_sc.release()
        try:
            memo[id(self)] = nc
            nc.offset = self.offset
            nc.sbox_size = self.sbox_size
            nc._idx_page_plain_bytes = self._idx_page_plain_bytes
            nc._disk_idx_page_bytes = (
                nc._layer_cipher.disk_record_bytes(nc._idx_page_plain_bytes)
                if nc._layer_cipher is not None
                else nc._idx_page_plain_bytes
            )
            nc._sbox_tail_n = self._sbox_tail_n
            nc._sbox_tail = self._sbox_tail.copy()
            nc.hot_start = self.hot_start
            nc._dec_max_pos = self._dec_max_pos
            nc._dec_age = self._dec_age
            nc._dec_pos = self._dec_pos.copy() if self._dec_pos is not None else None
            nc._refresh_count = 0
            for attr in ("idx_tail", "kv_tail_k", "kv_tail_v", "hot_k", "hot_v", "_dec_k", "_dec_v"):
                arr = getattr(self, attr)
                setattr(nc, attr, mx.contiguous(arr) if arr is not None else None)
            base_n = self._base_n_blocks if self._readonly_base else self.n_blocks
            ov_n = self.n_blocks - base_n
            base_sb = self._base_n_sboxes if self._readonly_base else self.n_sboxes
            ov_sb = self.n_sboxes - base_sb
            if self.is_disk and nc.is_disk:
                if self.encrypt_l4 and self._layer_cipher is not None and nc._layer_cipher is not None:
                    # Re-encrypt into clone's fresh ephemeral key+salt so writable forks NEVER reuse GCM nonces!
                    sub = 2048
                    for b0 in range(0, base_n, sub):
                        b1 = min(b0 + sub, base_n)
                        cnt = b1 - b0
                        kv_src = _pread_all(self._kv_fd, cnt * self._disk_kv_bytes, b0 * self._disk_kv_bytes)
                        kv_pt = self._layer_cipher.decrypt_records("kv", b0, kv_src, self._kv_bytes)
                        kv_dst = nc._layer_cipher.encrypt_records("kv", b0, kv_pt, nc._kv_bytes)
                        _pwrite_all(nc._kv_fd, kv_dst, b0 * nc._disk_kv_bytes)
                        _drop_page_cache(nc._kv_fd, b0 * nc._disk_kv_bytes, len(kv_dst), sync=True)
                    if ov_n > 0:
                        if self._delta_kv_fd >= 0 and self._delta_layer_cipher is not None:
                            for d0 in range(0, ov_n, sub):
                                d1 = min(d0 + sub, ov_n)
                                cnt = d1 - d0
                                kv_src = _pread_all(self._delta_kv_fd, cnt * self._delta_disk_kv_bytes, d0 * self._delta_disk_kv_bytes)
                                kv_pt = self._delta_layer_cipher.decrypt_records("kv", d0, kv_src, self._kv_bytes)
                                kv_dst = nc._layer_cipher.encrypt_records("kv", base_n + d0, kv_pt, nc._kv_bytes)
                                _pwrite_all(nc._kv_fd, kv_dst, (base_n + d0) * nc._disk_kv_bytes)
                                _drop_page_cache(nc._kv_fd, (base_n + d0) * nc._disk_kv_bytes, len(kv_dst), sync=True)
                        elif self._ov_kv is not None:
                            kv_b = nc._layer_cipher.encrypt_records("kv", base_n, self._ov_kv[:ov_n].tobytes(), nc._kv_bytes)
                            _pwrite_all(nc._kv_fd, kv_b, base_n * nc._disk_kv_bytes)
                            _drop_page_cache(nc._kv_fd, base_n * nc._disk_kv_bytes, len(kv_b), sync=True)
                    # Re-encrypt all complete Super-Box 16 KiB .idx pages + .sbox records!
                    sub_sb = 32
                    SB = self.sbox_size
                    for sb0 in range(0, self.n_sboxes, sub_sb):
                        sb1 = min(sb0 + sub_sb, self.n_sboxes)
                        _discard_io = [0, 0, 0, 0]
                        idx_recs = self.read_idx_range(sb0 * SB, sb1 * SB, _io_acc=_discard_io)
                        idx_dst = nc._layer_cipher.encrypt_records(
                            "idx_page", sb0, idx_recs.tobytes(), nc._idx_page_plain_bytes
                        )
                        _pwrite_all(nc._idx_fd, idx_dst, sb0 * nc._disk_idx_page_bytes)
                        _drop_page_cache(nc._idx_fd, sb0 * nc._disk_idx_page_bytes, len(idx_dst), sync=True)
                        sb_recs = self.read_sbox_range(sb0, sb1, _io_acc=_discard_io)
                        sb_dst = nc._layer_cipher.encrypt_records("sbox", sb0, sb_recs.tobytes(), nc._sbox_bytes)
                        _pwrite_all(nc._sbox_fd, sb_dst, sb0 * nc._disk_sbox_bytes)
                        _drop_page_cache(nc._sbox_fd, sb0 * nc._disk_sbox_bytes, len(sb_dst), sync=True)
                else:
                    if base_n > 0:
                        _copy_fd_prefix(self._kv_fd, nc._kv_fd, base_n * self._kv_bytes)
                        _copy_fd_prefix(self._idx_fd, nc._idx_fd, base_n * self._idx_bytes)
                    if ov_n > 0:
                        if self._delta_kv_fd >= 0 and self._delta_idx_fd >= 0:
                            chunk_sz = 16 * 1024 * 1024
                            kv_len = ov_n * self._kv_bytes
                            pos = 0
                            while pos < kv_len:
                                want = min(chunk_sz, kv_len - pos)
                                buf = _pread_all(self._delta_kv_fd, want, pos)
                                _pwrite_all(nc._kv_fd, buf, base_n * self._kv_bytes + pos)
                                _drop_page_cache(nc._kv_fd, base_n * self._kv_bytes + pos, want, sync=True)
                                pos += want
                            idx_len = ov_n * self._idx_bytes
                            pos = 0
                            while pos < idx_len:
                                want = min(chunk_sz, idx_len - pos)
                                buf = _pread_all(self._delta_idx_fd, want, pos)
                                _pwrite_all(nc._idx_fd, buf, base_n * self._idx_bytes + pos)
                                _drop_page_cache(nc._idx_fd, base_n * self._idx_bytes + pos, want, sync=True)
                                pos += want
                        elif self._ov_kv is not None and self._ov_idx is not None:
                            kv_b = self._ov_kv[:ov_n].tobytes()
                            idx_b = self._ov_idx[:ov_n].tobytes()
                            _pwrite_all(nc._kv_fd, kv_b, base_n * self._kv_bytes)
                            _pwrite_all(nc._idx_fd, idx_b, base_n * self._idx_bytes)
                            _drop_page_cache(nc._kv_fd, base_n * self._kv_bytes, len(kv_b), sync=True)
                            _drop_page_cache(nc._idx_fd, base_n * self._idx_bytes, len(idx_b), sync=True)
                    if base_sb > 0 and self._sbox_fd >= 0:
                        _copy_fd_prefix(self._sbox_fd, nc._sbox_fd, base_sb * self._sbox_bytes)
                    if ov_sb > 0:
                        if self._delta_sbox_fd >= 0:
                            sb_len = ov_sb * self._sbox_bytes
                            buf = _pread_all(self._delta_sbox_fd, sb_len, 0)
                            _pwrite_all(nc._sbox_fd, buf, base_sb * self._sbox_bytes)
                            _drop_page_cache(nc._sbox_fd, base_sb * self._sbox_bytes, sb_len, sync=True)
                        elif self._ov_sbox is not None:
                            sb_b = self._ov_sbox[:ov_sb].tobytes()
                            _pwrite_all(nc._sbox_fd, sb_b, base_sb * self._sbox_bytes)
                            _drop_page_cache(nc._sbox_fd, base_sb * self._sbox_bytes, len(sb_b), sync=True)
            elif not self.is_disk and self.n_blocks > 0:
                # Allocate with nc.n_blocks == 0 FIRST so _ensure_ram_cap never reads unallocated None arrays!
                nc._ensure_ram_cap(self.n_blocks)
                if base_n > 0 and self._ram_kv is not None and self._ram_idx is not None:
                    nc._ram_kv[:base_n] = self._ram_kv[:base_n]
                    nc._ram_idx[:base_n] = self._ram_idx[:base_n]
                if ov_n > 0 and self._ov_kv is not None and self._ov_idx is not None:
                    nc._ram_kv[base_n : self.n_blocks] = self._ov_kv[:ov_n]
                    nc._ram_idx[base_n : self.n_blocks] = self._ov_idx[:ov_n]
                if self.n_sboxes > 0:
                    nc._ram_sbox = np.empty((self.n_sboxes,), dtype=self._sbox_dtype)
                    nc._ram_sbox_cap = self.n_sboxes
                    if base_sb > 0 and self._ram_sbox is not None:
                        nc._ram_sbox[:base_sb] = self._ram_sbox[:base_sb]
                    if ov_sb > 0 and self._ov_sbox is not None:
                        nc._ram_sbox[base_sb : self.n_sboxes] = self._ov_sbox[:ov_sb]
            nc.n_blocks = self.n_blocks
            nc.n_sboxes = self.n_sboxes
        except Exception:
            nc.close()
            raise
        return nc

    def hot_kv_bytes(self) -> int:
        """GPU VRAM bytes held by the hot window and partial tails."""
        tot = 0
        for arr in (self.hot_k, self.hot_v, self.kv_tail_k, self.kv_tail_v, self.idx_tail):
            if arr is not None:
                tot += int(arr.nbytes)
        return tot

    def working_set_bytes(self) -> int:
        """GPU VRAM bytes held by the cached decode working set (_dec_k, _dec_v)."""
        tot = 0
        for arr in (self._dec_k, self._dec_v):
            if arr is not None:
                tot += int(arr.nbytes)
        return tot

    def gpu_kv_bytes(self) -> int:
        """Exact total active GPU VRAM bytes held by this layer's KV cache (hot window + live decode working set)."""
        return self.hot_kv_bytes() + self.working_set_bytes()

    def host_bytes(self) -> int:
        """Exact host RAM bytes held by L4 (strictly O(1) < 32 KiB tail in NVMe mode, plus optional exact_select INT8 index)."""
        xq_bytes = 0
        if getattr(self, "_xq_codes", None) is not None:
            xq_bytes += int(self._xq_codes.nbytes)
        if getattr(self, "_xq_scale", None) is not None:
            xq_bytes += int(self._xq_scale.nbytes)
        if getattr(self, "_xq_rho", None) is not None:
            xq_bytes += int(self._xq_rho.nbytes)
        if self.is_disk:
            base_tail_b = (
                int(self._base_idx_tail.shape[0]) * self._idx_bytes
                if (self._readonly_base and self._base_idx_tail is not None)
                else 0
            )
            ov_bytes = 0
            if self._readonly_base and self._ov_kv is not None:
                ov_n = max(0, self.n_blocks - self._base_n_blocks)
                ov_sb = max(0, self.n_sboxes - self._base_n_sboxes)
                ov_bytes = ov_n * (self._kv_bytes + self._idx_bytes) + ov_sb * self._sbox_bytes
            return int(self._sbox_tail_n * self._idx_bytes + base_tail_b + ov_bytes + xq_bytes)
        return int(
            self.n_blocks * (self._kv_bytes + self._idx_bytes)
            + self.n_sboxes * self._sbox_bytes
            + self._sbox_tail_n * self._idx_bytes
            + xq_bytes
        )

    def disk_bytes(self) -> int:
        """Exact NVMe bytes stored on disk across base + per-reader delta files (0 in RAM mode)."""
        if not self.is_disk:
            return 0
        if self._readonly_base:
            idx_b = (
                self._base_n_sboxes * self._disk_idx_page_bytes
                if self._layer_cipher is not None
                else self._base_n_blocks * self._idx_bytes
            )
            base_tot = (
                self._base_n_blocks * self._disk_kv_bytes
                + idx_b
                + self._base_n_sboxes * self._disk_sbox_bytes
            )
            delta_n = max(0, self.n_blocks - self._base_n_blocks)
            delta_sb = max(0, self.n_sboxes - self._base_n_sboxes)
            delta_tot = 0
            if self._delta_kv_fd >= 0:
                delta_tot += delta_n * (self._delta_disk_kv_bytes + self._delta_disk_idx_bytes)
            if self._delta_sbox_fd >= 0:
                delta_tot += delta_sb * self._delta_disk_sbox_bytes
            return int(base_tot + delta_tot)
        idx_b = (
            self.n_sboxes * self._disk_idx_page_bytes
            if self._layer_cipher is not None
            else self.n_blocks * self._idx_bytes
        )
        return int(
            self.n_blocks * self._disk_kv_bytes
            + idx_b
            + self.n_sboxes * self._disk_sbox_bytes
        )

    def _ensure_ram_cap(self, need: int) -> None:
        if need <= self._ram_cap and self._ram_kv is not None and self._ram_idx is not None:
            return
        nc = max(256, self._ram_cap * 2)
        while nc < need:
            nc *= 2
        nkv = np.empty((nc,), dtype=self._kv_dtype)
        nidx = np.empty((nc,), dtype=self._idx_dtype)
        if self.n_blocks > 0 and self._ram_kv is not None and self._ram_idx is not None:
            nkv[: self.n_blocks] = self._ram_kv[: self.n_blocks]
            nidx[: self.n_blocks] = self._ram_idx[: self.n_blocks]
        self._ram_kv = nkv
        self._ram_idx = nidx
        self._ram_cap = nc

    def _ensure_ov_cap(self, need: int) -> None:
        if need <= self._ov_cap and self._ov_kv is not None and self._ov_idx is not None:
            return
        nc = max(64, self._ov_cap * 2)
        while nc < need:
            nc *= 2
        nkv = np.empty((nc,), dtype=self._kv_dtype)
        nidx = np.empty((nc,), dtype=self._idx_dtype)
        cur = max(0, self.n_blocks - self._base_n_blocks)
        if cur > 0 and self._ov_kv is not None and self._ov_idx is not None:
            nkv[:cur] = self._ov_kv[:cur]
            nidx[:cur] = self._ov_idx[:cur]
        self._ov_kv = nkv
        self._ov_idx = nidx
        self._ov_cap = nc

    def _ensure_ov_sbox_cap(self, need: int) -> None:
        if need <= self._ov_sbox_cap and self._ov_sbox is not None:
            return
        nc = max(16, self._ov_sbox_cap * 2)
        while nc < need:
            nc *= 2
        nsb = np.empty((nc,), dtype=self._sbox_dtype)
        cur = max(0, self.n_sboxes - self._base_n_sboxes)
        if cur > 0 and self._ov_sbox is not None:
            nsb[:cur] = self._ov_sbox[:cur]
        self._ov_sbox = nsb
        self._ov_sbox_cap = nc

    def _maybe_flush_linux_writes(self, added_bytes: int) -> None:
        if _IS_DARWIN or not _HAS_FADVISE:
            return
        self._linux_dirty_bytes += added_bytes
        if self._linux_dirty_bytes >= _LINUX_SYNC_INTERVAL_BYTES:
            for fd in (
                self._kv_fd,
                self._idx_fd,
                self._sbox_fd,
                self._delta_kv_fd,
                self._delta_idx_fd,
                self._delta_sbox_fd,
            ):
                if fd >= 0:
                    _drop_page_cache(fd, 0, 0, sync=True)
            self._linux_dirty_bytes = 0

    def append_blocks(
        self,
        k_blk: mx.array,   # (1, G, nb*r, D)
        v_blk: mx.array,   # (1, G, nb*r, D)
        idx_blk: mx.array, # (1, nb, Di) post-layernorm & post-block-RoPE compressed keys
    ) -> None:
        nb = int(idx_blk.shape[1])
        if nb == 0:
            return
        # Always drain any in-flight background NVMe prefetch before mutating disk/tail/overlay buffers!
        self._drain_prefetch()
        G, r, D, Di = self.n_kv_heads, self.r, self.head_dim, self.idx_dim

        # Per-token symmetric int8 quantization of K and V on GPU (clamped fp16 scale -> zero div-by-0 / inf NaNs!)
        kf = k_blk[0].reshape(G, nb, r, D).transpose(1, 0, 2, 3).astype(mx.float32)  # (nb, G, r, D)
        vf = v_blk[0].reshape(G, nb, r, D).transpose(1, 0, 2, 3).astype(mx.float32)
        ks = mx.clip(mx.max(mx.abs(kf), axis=-1, keepdims=True) / 127.0, _FP16_MIN_POS, 65504.0).astype(mx.float16)
        ki = mx.clip(mx.round(kf / ks.astype(mx.float32)), -127.0, 127.0).astype(mx.int8)
        vs = mx.clip(mx.max(mx.abs(vf), axis=-1, keepdims=True) / 127.0, _FP16_MIN_POS, 65504.0).astype(mx.float16)
        vi = mx.clip(mx.round(vf / vs.astype(mx.float32)), -127.0, 127.0).astype(mx.int8)

        # Pack [k_i8, v_i8, ks_f16, vs_f16] contiguously on Metal GPU (single unified-memory copy, zero CPU strided pack)
        packed_u8 = mx.concatenate(
            [
                ki.view(mx.uint8).reshape(nb, -1),
                vi.view(mx.uint8).reshape(nb, -1),
                ks.view(mx.uint8).reshape(nb, -1),
                vs.view(mx.uint8).reshape(nb, -1),
            ],
            axis=1,
        )
        # Exact fp16 storage of compressed QSAIndexer keys (zero rank drift across 262,144 blocks at 1M!)
        bf = idx_blk[0].astype(mx.float16)  # (nb, Di)
        mx.eval(packed_u8, bf)

        kv_rec = np.ascontiguousarray(np.array(packed_u8)).view(self._kv_dtype).reshape(nb)
        idx_np = np.ascontiguousarray(np.array(bf))
        idx_rec = idx_np.view(self._idx_dtype).reshape(nb)

        if self._readonly_base and self.is_disk:
            self._ensure_delta_files()
            delta_n = self.n_blocks - self._base_n_blocks
            kv_b = kv_rec.tobytes()
            idx_b = idx_rec.tobytes()
            if self._delta_layer_cipher is not None:
                kv_b = self._delta_layer_cipher.encrypt_records("kv", delta_n, kv_b, self._kv_bytes)
                idx_b = self._delta_layer_cipher.encrypt_records("idx", delta_n, idx_b, self._idx_bytes)
            _pwrite_all(self._delta_kv_fd, kv_b, delta_n * self._delta_disk_kv_bytes)
            _pwrite_all(self._delta_idx_fd, idx_b, delta_n * self._delta_disk_idx_bytes)
            self._io_write_bytes += len(kv_b) + len(idx_b)
            self._io_write_ops += 2
            self._maybe_flush_linux_writes(len(kv_b) + len(idx_b))
        elif self._readonly_base:
            ov_n = self.n_blocks - self._base_n_blocks
            self._ensure_ov_cap(ov_n + nb)
            self._ov_kv[ov_n : ov_n + nb] = kv_rec
            self._ov_idx[ov_n : ov_n + nb] = idx_rec
        elif self.is_disk:
            kv_b = kv_rec.tobytes()
            if self._layer_cipher is not None:
                kv_b = self._layer_cipher.encrypt_records("kv", self.n_blocks, kv_b, self._kv_bytes)
                kv_off = self.n_blocks * self._disk_kv_bytes
                _pwrite_all(self._kv_fd, kv_b, kv_off)
                self._io_write_bytes += len(kv_b)
                self._io_write_ops += 1
                self._maybe_flush_linux_writes(len(kv_b))
            else:
                idx_b = idx_rec.tobytes()
                kv_off = self.n_blocks * self._disk_kv_bytes
                idx_off = self.n_blocks * self._disk_idx_bytes
                _pwrite_all(self._kv_fd, kv_b, kv_off)
                _pwrite_all(self._idx_fd, idx_b, idx_off)
                self._io_write_bytes += len(kv_b) + len(idx_b)
                self._io_write_ops += 2
                self._maybe_flush_linux_writes(len(kv_b) + len(idx_b))
        else:
            self._ensure_ram_cap(self.n_blocks + nb)
            self._ram_kv[self.n_blocks : self.n_blocks + nb] = kv_rec
            self._ram_idx[self.n_blocks : self.n_blocks + nb] = idx_rec
        self.n_blocks += nb

        # Update Level-2 B=64 outward-rounded [floor(min), ceil(max)] Super-Box index
        self._append_sbox_keys(idx_np)
        if self.exact_select and self._xq_n == self.n_blocks - nb:
            self._append_exact_index(idx_np)

    def _append_exact_index(self, idx_np: np.ndarray) -> None:
        """Append fp16 keys to the resident per-key INT8 index (amortized doubling, host RAM only)."""
        nb = int(idx_np.shape[0])
        need = self._xq_n + nb
        if self._xq_codes is None or need > int(self._xq_codes.shape[0]):
            nc = max(1024, need, 2 * (0 if self._xq_codes is None else int(self._xq_codes.shape[0])))
            codes = np.empty((nc, self.idx_dim), dtype=np.int8)
            scale = np.empty((nc,), dtype=np.float16)
            rho = np.empty((nc,), dtype=np.float16)
            if self._xq_n > 0:
                codes[: self._xq_n] = self._xq_codes[: self._xq_n]
                scale[: self._xq_n] = self._xq_scale[: self._xq_n]
                rho[: self._xq_n] = self._xq_rho[: self._xq_n]
            self._xq_codes, self._xq_scale, self._xq_rho = codes, scale, rho
        c, s, r = exact_index_encode(idx_np)
        self._xq_codes[self._xq_n : need] = c
        self._xq_scale[self._xq_n : need] = s
        self._xq_rho[self._xq_n : need] = r
        self._xq_n = need

    def ensure_exact_index(self) -> None:
        """Index keys not yet covered (resumed sessions, deep copies) by streaming them once from .idx."""
        if self._xq_n > self.n_blocks:
            self._xq_n = self.n_blocks
        for b0 in range(self._xq_n, self.n_blocks, 32768):
            b1 = min(b0 + 32768, self.n_blocks)
            self._append_exact_index(np.ascontiguousarray(self.read_idx_range(b0, b1)["bk"]))

    def exact_select_topk(
        self,
        q_f: np.ndarray,              # (H_idx, Di) float32
        n_blocks: int,
        n_comp: int,
        k_top: int,
        inv_sq: float,
        sbox_tail_snap: Optional[np.ndarray],
        *,
        _io_acc: Optional[list[int]] = None,
    ) -> tuple[np.ndarray, np.ndarray, int]:
        """Exact causal top-k of the float32 QSAIndexer score: certified INT8 screen + fp16 rerank of survivors.

        tau = k-th largest lower bound; every key with U >= tau survives (the true top-k always does), only the
        survivors' fp16 keys are read. Returns (best, ids, n_survivors); no mutation of self (prefetch-safe).
        """
        n_valid = min(int(n_blocks), int(n_comp), self._xq_n)
        if n_valid < min(int(n_blocks), int(n_comp)):
            raise RuntimeError(
                f"exact_select: resident index covers {self._xq_n} keys < {min(n_blocks, n_comp)} (call ensure_exact_index)"
            )
        k_eff = min(int(k_top), n_valid)
        if k_eff <= 0:
            return np.empty((0,), dtype=np.float32), np.empty((0,), dtype=np.int32), 0
        lo, hi = exact_index_bounds(
            q_f, self._xq_codes[:n_valid], self._xq_scale[:n_valid], self._xq_rho[:n_valid], inv_sq
        )
        tau = np.partition(lo, n_valid - k_eff)[n_valid - k_eff] if k_eff < n_valid else -np.inf
        surv = np.flatnonzero(hi >= tau).astype(np.int32)
        if int(surv.size) < k_eff:
            raise RuntimeError(f"exact_select: certified screen kept {surv.size} keys < k={k_eff} (broken bounds)")
        SB = self.sbox_size
        tail0 = n_blocks - (0 if sbox_tail_snap is None else int(sbox_tail_snap.shape[0]))
        disk_ids = surv[surv < tail0]
        kb = np.empty((int(surv.size), self.idx_dim), dtype=np.float32)
        nd = int(disk_ids.size)
        if nd > 0:
            if self.is_disk and self._layer_cipher is not None:
                pages = np.unique(disk_ids // SB).astype(np.int32)
                recs, blk = self.read_idx_sboxes(pages, _io_acc=_io_acc)
                kb[:nd] = recs["bk"][np.searchsorted(blk, disk_ids)]
            else:
                kb[:nd] = self._read_idx_blocks_any(disk_ids, _io_acc=_io_acc)["bk"]
        if nd < int(surv.size):
            kb[nd:] = sbox_tail_snap[surv[nd:] - tail0]
        sc = np.maximum(q_f @ kb.T, np.float32(0.0)).sum(axis=0, dtype=np.float32) * np.float32(inv_sq)
        if k_eff < int(sc.shape[0]):
            top = np.argpartition(-sc, k_eff - 1)[:k_eff]
            return sc[top], surv[top], int(surv.size)
        return sc, surv, int(surv.size)

    def _append_sbox_keys(self, idx_np: np.ndarray) -> None:
        """Flush complete sbox_size=64 groups of QSAIndexer keys into outward-rounded Super-Boxes."""
        SB = self.sbox_size
        if self._sbox_tail_n > 0:
            comb = np.concatenate([self._sbox_tail[: self._sbox_tail_n], idx_np], axis=0)
        else:
            comb = idx_np
        tot = int(comb.shape[0])
        n_new = tot // SB
        rem = tot % SB
        if n_new > 0:
            n_fl = n_new * SB
            grp = comb[:n_fl].reshape(n_new, SB, self.idx_dim).astype(np.float64)
            xmin = grp.min(axis=1)
            xmax = grp.max(axis=1)
            amax = np.maximum(np.abs(xmin), np.abs(xmax)).max(axis=1)
            bscale = _fp16_scale_ceil(amax)
            s_f64 = bscale.astype(np.float64)[:, None]
            s_f32 = bscale.astype(np.float32)[:, None]
            bmin = np.clip(np.floor(xmin / s_f64), -127.0, 127.0).astype(np.int8)
            bmax = np.clip(np.ceil(xmax / s_f64), -127.0, 127.0).astype(np.int8)
            # IEEE-754 outward-rounding verification guard in float32
            bad_lo = (bmin.astype(np.float32) * s_f32) > xmin.astype(np.float32)
            if np.any(bad_lo):
                bmin = np.where(bad_lo, np.maximum(bmin.astype(np.int16) - 1, -127), bmin).astype(np.int8)
            bad_hi = (bmax.astype(np.float32) * s_f32) < xmax.astype(np.float32)
            if np.any(bad_hi):
                bmax = np.where(bad_hi, np.minimum(bmax.astype(np.int16) + 1, 127), bmax).astype(np.int8)

            srecs = np.empty((n_new,), dtype=self._sbox_dtype)
            srecs["bmin"] = bmin
            srecs["bmax"] = bmax
            srecs["bscale"] = bscale
            srecs["pad"] = 0
            if self._readonly_base and self.is_disk:
                self._ensure_delta_files()
                delta_sb = self.n_sboxes - self._base_n_sboxes
                sb_b = srecs.tobytes()
                if self._delta_layer_cipher is not None:
                    sb_b = self._delta_layer_cipher.encrypt_records("sbox", delta_sb, sb_b, self._sbox_bytes)
                _pwrite_all(self._delta_sbox_fd, sb_b, delta_sb * self._delta_disk_sbox_bytes)
                self._io_write_bytes += len(sb_b)
                self._io_write_ops += 1
                self._maybe_flush_linux_writes(len(sb_b))
            elif self._readonly_base:
                ov_sb = self.n_sboxes - self._base_n_sboxes
                self._ensure_ov_sbox_cap(ov_sb + n_new)
                self._ov_sbox[ov_sb : ov_sb + n_new] = srecs
            elif self.is_disk:
                sb_b = srecs.tobytes()
                written_b = 0
                if self._layer_cipher is not None:
                    # Flush complete 64-block (16 KiB) encrypted .idx Super-Box pages alongside .sbox!
                    idx_page_plain = np.ascontiguousarray(comb[:n_fl], dtype=np.float16).tobytes()
                    idx_page_enc = self._layer_cipher.encrypt_records(
                        "idx_page", self.n_sboxes, idx_page_plain, self._idx_page_plain_bytes
                    )
                    _pwrite_all(self._idx_fd, idx_page_enc, self.n_sboxes * self._disk_idx_page_bytes)
                    self._io_write_bytes += len(idx_page_enc)
                    self._io_write_ops += 1
                    written_b += len(idx_page_enc)
                    sb_b = self._layer_cipher.encrypt_records("sbox", self.n_sboxes, sb_b, self._sbox_bytes)
                off = self.n_sboxes * self._disk_sbox_bytes
                _pwrite_all(self._sbox_fd, sb_b, off)
                self._io_write_bytes += len(sb_b)
                self._io_write_ops += 1
                self._maybe_flush_linux_writes(written_b + len(sb_b))
            else:
                if self.n_sboxes + n_new > self._ram_sbox_cap or self._ram_sbox is None:
                    nc = max(64, self._ram_sbox_cap * 2)
                    while nc < self.n_sboxes + n_new:
                        nc *= 2
                    nsb = np.empty((nc,), dtype=self._sbox_dtype)
                    if self.n_sboxes > 0 and self._ram_sbox is not None:
                        nsb[: self.n_sboxes] = self._ram_sbox[: self.n_sboxes]
                    self._ram_sbox = nsb
                    self._ram_sbox_cap = nc
                self._ram_sbox[self.n_sboxes : self.n_sboxes + n_new] = srecs
            self.n_sboxes += n_new
            if rem > 0:
                self._sbox_tail[:rem] = comb[n_fl:]
        elif rem > 0:
            self._sbox_tail[:rem] = comb
        self._sbox_tail_n = rem

    def read_sbox_range(
        self,
        sb0: int,
        sb1: int,
        *,
        _io_acc: Optional[list[int]] = None,
    ) -> np.ndarray:
        cnt = sb1 - sb0
        if cnt <= 0:
            return np.empty((0,), dtype=self._sbox_dtype)
        if self._readonly_base:
            base_sb = self._base_n_sboxes
            parts: list[np.ndarray] = []
            b_hi = min(sb1, base_sb)
            if sb0 < b_hi:
                if not self.is_disk:
                    parts.append(self._ram_sbox[sb0:b_hi])
                else:
                    off = sb0 * self._disk_sbox_bytes
                    b_cnt = b_hi - sb0
                    n_rb = b_cnt * self._disk_sbox_bytes
                    raw = _pread_all(self._sbox_fd, n_rb, off)
                    self._record_read(2, n_rb, 1, _io_acc)
                    _drop_page_cache(self._sbox_fd, off, n_rb)
                    if self._layer_cipher is not None:
                        raw = self._layer_cipher.decrypt_records("sbox", sb0, raw, self._sbox_bytes)
                    parts.append(np.frombuffer(raw, dtype=self._sbox_dtype, count=b_cnt))
            if sb1 > base_sb:
                ov_lo = max(sb0, base_sb) - base_sb
                ov_hi = sb1 - base_sb
                if self.is_disk and self._delta_sbox_fd >= 0:
                    d_cnt = ov_hi - ov_lo
                    d_off = ov_lo * self._delta_disk_sbox_bytes
                    n_rb = d_cnt * self._delta_disk_sbox_bytes
                    raw = _pread_all(self._delta_sbox_fd, n_rb, d_off)
                    self._record_read(2, n_rb, 1, _io_acc)
                    _drop_page_cache(self._delta_sbox_fd, d_off, n_rb)
                    if self._delta_layer_cipher is not None:
                        raw = self._delta_layer_cipher.decrypt_records("sbox", ov_lo, raw, self._sbox_bytes)
                    parts.append(np.frombuffer(raw, dtype=self._sbox_dtype, count=d_cnt))
                else:
                    parts.append(self._ov_sbox[ov_lo:ov_hi])
            return parts[0] if len(parts) == 1 else np.concatenate(parts, axis=0)
        if not self.is_disk:
            return self._ram_sbox[sb0:sb1]
        off = sb0 * self._disk_sbox_bytes
        n_rb = cnt * self._disk_sbox_bytes
        raw = _pread_all(self._sbox_fd, n_rb, off)
        self._record_read(2, n_rb, 1, _io_acc)
        _drop_page_cache(self._sbox_fd, off, n_rb)
        if self._layer_cipher is not None:
            raw = self._layer_cipher.decrypt_records("sbox", sb0, raw, self._sbox_bytes)
        return np.frombuffer(raw, dtype=self._sbox_dtype, count=cnt)

    def _read_idx_blocks_fd(
        self,
        fd: int,
        lcipher: Optional[Any],
        disk_isz: int,
        blk_ids: np.ndarray,
        *,
        _io_acc: Optional[list[int]] = None,
    ) -> np.ndarray:
        """Read sorted unique block IDs from a single block-granular .idx FD (QD=16 coalesced)."""
        tot_blks = int(blk_ids.shape[0])
        if tot_blks == 0:
            return np.empty((0,), dtype=self._idx_dtype)
        runs: list[tuple[int, int, int, int]] = []
        s0 = 0
        for i in range(1, tot_blks):
            if int(blk_ids[i]) != int(blk_ids[i - 1]) + 1:
                runs.append((s0, i, int(blk_ids[s0]), int(blk_ids[i - 1]) + 1))
                s0 = i
        runs.append((s0, tot_blks, int(blk_ids[s0]), int(blk_ids[tot_blks - 1]) + 1))

        plain_isz = self._idx_bytes
        recs = np.empty((tot_blks,), dtype=self._idx_dtype)
        if len(runs) <= 4:
            rb_sum = 0
            for os0, os1, bl, bh in runs:
                cnt = bh - bl
                n_rb = cnt * disk_isz
                raw = _pread_all(fd, n_rb, bl * disk_isz)
                rb_sum += n_rb
                _drop_page_cache(fd, bl * disk_isz, n_rb)
                if lcipher is not None:
                    raw = lcipher.decrypt_records("idx", bl, raw, plain_isz)
                recs[os0:os1] = np.frombuffer(raw, dtype=self._idx_dtype, count=cnt)
            self._record_read(1, rb_sum, len(runs), _io_acc)
            return recs

        pool = _get_nvme_pool()
        n_w = min(16, len(runs))
        step = (len(runs) + n_w - 1) // n_w

        def _w(sub: list[tuple[int, int, int, int]]) -> tuple[int, int]:
            rb_local = 0
            for os0, os1, bl, bh in sub:
                cnt = bh - bl
                n_rb = cnt * disk_isz
                chunk = _pread_all(fd, n_rb, bl * disk_isz)
                rb_local += n_rb
                _drop_page_cache(fd, bl * disk_isz, n_rb)
                if lcipher is not None:
                    chunk = lcipher.decrypt_records("idx", bl, chunk, plain_isz)
                recs[os0:os1] = np.frombuffer(chunk, dtype=self._idx_dtype, count=cnt)
            return rb_local, len(sub)

        futs = [pool.submit(_w, runs[w : w + step]) for w in range(0, len(runs), step)]
        concurrent.futures.wait(futs)
        rb_tot = 0
        ops_tot = 0
        for f in futs:
            rb_w, ops_w = f.result()
            rb_tot += rb_w
            ops_tot += ops_w
        self._record_read(1, rb_tot, ops_tot, _io_acc)
        return recs

    def _read_idx_blocks_base(
        self,
        blk_ids: np.ndarray,
        *,
        _io_acc: Optional[list[int]] = None,
    ) -> np.ndarray:
        """Read sorted unique block IDs strictly within the base store (RAM or coalesced/QD=16 disk)."""
        tot_blks = int(blk_ids.shape[0])
        if tot_blks == 0:
            return np.empty((0,), dtype=self._idx_dtype)
        if not self.is_disk:
            return self._ram_idx[blk_ids]
        if self._layer_cipher is not None:
            raise RuntimeError(
                "_read_idx_blocks_base cannot be called on encrypted caches (use 16 KiB _read_idx_pages_enc_base)."
            )
        return self._read_idx_blocks_fd(self._idx_fd, None, self._disk_idx_bytes, blk_ids, _io_acc=_io_acc)

    def _read_idx_pages_enc_base(
        self,
        sbox_ids: np.ndarray,
        *,
        _io_acc: Optional[list[int]] = None,
    ) -> np.ndarray:
        """Coalesced QD=16 read + AES-256-GCM decrypt of 16 KiB .idx Super-Box pages (64x fewer GCM calls!)."""
        ns = int(sbox_ids.shape[0])
        SB = self.sbox_size
        if ns == 0:
            return np.empty((0,), dtype=self._idx_dtype)
        assert self._layer_cipher is not None
        runs: list[tuple[int, int, int, int]] = []
        s0 = 0
        for i in range(1, ns):
            if int(sbox_ids[i]) != int(sbox_ids[i - 1]) + 1:
                runs.append((s0, i, int(sbox_ids[s0]), int(sbox_ids[i - 1]) + 1))
                s0 = i
        runs.append((s0, ns, int(sbox_ids[s0]), int(sbox_ids[ns - 1]) + 1))

        psz = self._disk_idx_page_bytes
        plain_psz = self._idx_page_plain_bytes
        lcipher = self._layer_cipher
        fd = self._idx_fd
        recs = np.empty((ns * SB,), dtype=self._idx_dtype)
        if len(runs) <= 4:
            rb_sum = 0
            for os0, os1, pl, ph in runs:
                cnt_p = ph - pl
                n_rb = cnt_p * psz
                raw = _pread_all(fd, n_rb, pl * psz)
                rb_sum += n_rb
                _drop_page_cache(fd, pl * psz, n_rb)
                pt = lcipher.decrypt_records("idx_page", pl, raw, plain_psz)
                recs[os0 * SB : os1 * SB] = np.frombuffer(pt, dtype=self._idx_dtype, count=cnt_p * SB)
            self._record_read(1, rb_sum, len(runs), _io_acc)
            return recs

        pool = _get_nvme_pool()
        n_w = min(16, len(runs))
        step = (len(runs) + n_w - 1) // n_w

        def _w(sub: list[tuple[int, int, int, int]]) -> tuple[int, int]:
            rb_local = 0
            for os0, os1, pl, ph in sub:
                cnt_p = ph - pl
                n_rb = cnt_p * psz
                chunk = _pread_all(fd, n_rb, pl * psz)
                rb_local += n_rb
                _drop_page_cache(fd, pl * psz, n_rb)
                pt = lcipher.decrypt_records("idx_page", pl, chunk, plain_psz)
                recs[os0 * SB : os1 * SB] = np.frombuffer(pt, dtype=self._idx_dtype, count=cnt_p * SB)
            return rb_local, len(sub)

        futs = [pool.submit(_w, runs[w : w + step]) for w in range(0, len(runs), step)]
        concurrent.futures.wait(futs)
        rb_tot = 0
        ops_tot = 0
        for f in futs:
            rb_w, ops_w = f.result()
            rb_tot += rb_w
            ops_tot += ops_w
        self._record_read(1, rb_tot, ops_tot, _io_acc)
        return recs

    def _read_idx_enc_base_range(
        self,
        b0: int,
        b1: int,
        *,
        _io_acc: Optional[list[int]] = None,
    ) -> np.ndarray:
        """Read contiguous [b0, b1) from encrypted base store (16 KiB disk pages + <64 RAM tail)."""
        cnt = b1 - b0
        if cnt <= 0:
            return np.empty((0,), dtype=self._idx_dtype)
        SB = self.sbox_size
        disk_sbs = self._base_n_sboxes if self._readonly_base else self.n_sboxes
        disk_end = disk_sbs * SB
        parts: list[np.ndarray] = []
        d_hi = min(b1, disk_end)
        if b0 < d_hi:
            p0 = b0 // SB
            p1 = (d_hi + SB - 1) // SB
            page_recs = self._read_idx_pages_enc_base(np.arange(p0, p1, dtype=np.int32), _io_acc=_io_acc)
            parts.append(page_recs[b0 - p0 * SB : d_hi - p0 * SB])
        if b1 > disk_end:
            t_lo = max(b0, disk_end) - disk_end
            t_hi = b1 - disk_end
            tail_arr = self._base_idx_tail if self._readonly_base else self._sbox_tail
            assert tail_arr is not None
            parts.append(np.ascontiguousarray(tail_arr[t_lo:t_hi]).view(self._idx_dtype).reshape(-1))
        return parts[0] if len(parts) == 1 else np.concatenate(parts, axis=0)

    def read_idx_sboxes(
        self,
        sbox_ids: np.ndarray,
        *,
        _io_acc: Optional[list[int]] = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Coalesced QD=16 read of idx.blk blocks belonging to sorted unique super-box IDs (base + overlay aware)."""
        ns = int(sbox_ids.shape[0])
        SB = self.sbox_size
        if ns == 0:
            return np.empty((0,), dtype=self._idx_dtype), np.empty((0,), dtype=np.int32)
        blk_ids = (sbox_ids[:, None] * SB + np.arange(SB, dtype=np.int32)[None, :]).reshape(-1)
        if self.is_disk and self._layer_cipher is not None:
            disk_sbs = self._base_n_sboxes if self._readonly_base else self.n_sboxes
            in_disk = sbox_ids < disk_sbs
            if bool(np.all(in_disk)):
                return self._read_idx_pages_enc_base(sbox_ids, _io_acc=_io_acc), blk_ids
            recs = np.empty((blk_ids.shape[0],), dtype=self._idx_dtype)
            if bool(np.any(in_disk)):
                disk_sb_ids = sbox_ids[in_disk]
                disk_recs = self._read_idx_pages_enc_base(disk_sb_ids, _io_acc=_io_acc)
                disk_blk_mask = np.repeat(in_disk, SB)
                recs[disk_blk_mask] = disk_recs
            # Overlay super-boxes straddling base_idx_tail + _ov_idx
            ov_sb_positions = np.flatnonzero(~in_disk)
            for pos_i in ov_sb_positions.tolist():
                sb = int(sbox_ids[pos_i])
                recs[pos_i * SB : (pos_i + 1) * SB] = self.read_idx_range(sb * SB, (sb + 1) * SB, _io_acc=_io_acc)
            return recs, blk_ids
        return self._read_idx_blocks_any(blk_ids, _io_acc=_io_acc), blk_ids

    def _read_idx_blocks_any(
        self,
        blk_ids: np.ndarray,
        *,
        _io_acc: Optional[list[int]] = None,
    ) -> np.ndarray:
        """Read sorted unique block IDs from a block-granular (unencrypted base) store, base + overlay aware."""
        if self._readonly_base:
            base_n = self._base_n_blocks
            base_mask = blk_ids < base_n
            if bool(np.all(base_mask)):
                return self._read_idx_blocks_base(blk_ids, _io_acc=_io_acc)
            if not bool(np.any(base_mask)):
                if self.is_disk and self._delta_idx_fd >= 0:
                    return self._read_idx_blocks_fd(
                        self._delta_idx_fd,
                        self._delta_layer_cipher,
                        self._delta_disk_idx_bytes,
                        blk_ids - base_n,
                        _io_acc=_io_acc,
                    )
                return self._ov_idx[blk_ids - base_n]
            recs = np.empty((blk_ids.shape[0],), dtype=self._idx_dtype)
            recs[base_mask] = self._read_idx_blocks_base(blk_ids[base_mask], _io_acc=_io_acc)
            if self.is_disk and self._delta_idx_fd >= 0:
                recs[~base_mask] = self._read_idx_blocks_fd(
                    self._delta_idx_fd,
                    self._delta_layer_cipher,
                    self._delta_disk_idx_bytes,
                    blk_ids[~base_mask] - base_n,
                    _io_acc=_io_acc,
                )
            else:
                recs[~base_mask] = self._ov_idx[blk_ids[~base_mask] - base_n]
            return recs
        return self._read_idx_blocks_base(blk_ids, _io_acc=_io_acc)

    def read_idx_range(
        self,
        b0: int,
        b1: int,
        *,
        _io_acc: Optional[list[int]] = None,
    ) -> np.ndarray:
        cnt = b1 - b0
        if cnt <= 0:
            return np.empty((0,), dtype=self._idx_dtype)
        if self._readonly_base:
            base_n = self._base_n_blocks
            parts: list[np.ndarray] = []
            b_hi = min(b1, base_n)
            if b0 < b_hi:
                if not self.is_disk:
                    parts.append(self._ram_idx[b0:b_hi])
                elif self._layer_cipher is not None:
                    parts.append(self._read_idx_enc_base_range(b0, b_hi, _io_acc=_io_acc))
                else:
                    off = b0 * self._disk_idx_bytes
                    b_cnt = b_hi - b0
                    n_rb = b_cnt * self._disk_idx_bytes
                    raw = _pread_all(self._idx_fd, n_rb, off)
                    self._record_read(1, n_rb, 1, _io_acc)
                    _drop_page_cache(self._idx_fd, off, n_rb)
                    parts.append(np.frombuffer(raw, dtype=self._idx_dtype, count=b_cnt))
            if b1 > base_n:
                ov_lo = max(b0, base_n) - base_n
                ov_hi = b1 - base_n
                if self.is_disk and self._delta_idx_fd >= 0:
                    d_cnt = ov_hi - ov_lo
                    d_off = ov_lo * self._delta_disk_idx_bytes
                    n_rb = d_cnt * self._delta_disk_idx_bytes
                    raw = _pread_all(self._delta_idx_fd, n_rb, d_off)
                    self._record_read(1, n_rb, 1, _io_acc)
                    _drop_page_cache(self._delta_idx_fd, d_off, n_rb)
                    if self._delta_layer_cipher is not None:
                        raw = self._delta_layer_cipher.decrypt_records("idx", ov_lo, raw, self._idx_bytes)
                    parts.append(np.frombuffer(raw, dtype=self._idx_dtype, count=d_cnt))
                else:
                    parts.append(self._ov_idx[ov_lo:ov_hi])
            return parts[0] if len(parts) == 1 else np.concatenate(parts, axis=0)
        if not self.is_disk:
            return self._ram_idx[b0:b1]
        if self._layer_cipher is not None:
            return self._read_idx_enc_base_range(b0, b1, _io_acc=_io_acc)
        off = b0 * self._disk_idx_bytes
        n_rb = cnt * self._disk_idx_bytes
        raw = _pread_all(self._idx_fd, n_rb, off)
        self._record_read(1, n_rb, 1, _io_acc)
        _drop_page_cache(self._idx_fd, off, n_rb)
        return np.frombuffer(raw, dtype=self._idx_dtype, count=cnt)

    def _read_kv_blocks_fd(
        self,
        fd: int,
        lcipher: Optional[Any],
        bsz: int,
        blk_ids: np.ndarray,
        max_gap: int = 8,
        max_run_span: int = 256,
        *,
        _io_acc: Optional[list[int]] = None,
    ) -> np.ndarray:
        nb = int(blk_ids.shape[0])
        if nb == 0:
            return np.empty((0,), dtype=self._kv_dtype)
        plain_bsz = self._kv_bytes

        # Build runs with both gap <= max_gap AND total span <= max_run_span (~1 MiB/pread cap!)
        runs: list[tuple[int, int, int, int]] = []
        s0 = 0
        b_start = int(blk_ids[0])
        b_prev = b_start
        for i in range(1, nb):
            bi = int(blk_ids[i])
            if (bi - b_prev > max_gap) or (bi - b_start + 1 > max_run_span):
                runs.append((s0, i, b_start, b_prev + 1))
                s0 = i
                b_start = bi
            b_prev = bi
        runs.append((s0, nb, b_start, b_prev + 1))

        recs = np.empty((nb,), dtype=self._kv_dtype)
        if len(runs) <= 4:
            rb_sum = 0
            for os0, os1, b_lo, b_hi in runs:
                span = b_hi - b_lo
                n_rb = span * bsz
                raw = _pread_all(fd, n_rb, b_lo * bsz)
                rb_sum += n_rb
                _drop_page_cache(fd, b_lo * bsz, n_rb)
                if lcipher is not None:
                    if span == (os1 - os0):
                        plain = lcipher.decrypt_records("kv", b_lo, raw, plain_bsz)
                    else:
                        plain = lcipher.decrypt_selected_records(
                            "kv", b_lo, raw, plain_bsz, blk_ids[os0:os1] - b_lo
                        )
                    recs[os0:os1] = np.frombuffer(plain, dtype=self._kv_dtype, count=os1 - os0)
                else:
                    arr = np.frombuffer(raw, dtype=self._kv_dtype, count=span)
                    if span == (os1 - os0):
                        recs[os0:os1] = arr
                    else:
                        recs[os0:os1] = arr[blk_ids[os0:os1] - b_lo]
            self._record_read(0, rb_sum, len(runs), _io_acc)
            return recs

        pool = _get_nvme_pool()
        n_w = min(16, len(runs))
        step = (len(runs) + n_w - 1) // n_w

        def _worker(sub_runs: list[tuple[int, int, int, int]]) -> tuple[int, int]:
            rb_local = 0
            for os0, os1, bl, bh in sub_runs:
                span = bh - bl
                n_rb = span * bsz
                c_raw = _pread_all(fd, n_rb, bl * bsz)
                rb_local += n_rb
                _drop_page_cache(fd, bl * bsz, n_rb)
                if lcipher is not None:
                    if span == (os1 - os0):
                        plain = lcipher.decrypt_records("kv", bl, c_raw, plain_bsz)
                    else:
                        plain = lcipher.decrypt_selected_records(
                            "kv", bl, c_raw, plain_bsz, blk_ids[os0:os1] - bl
                        )
                    recs[os0:os1] = np.frombuffer(plain, dtype=self._kv_dtype, count=os1 - os0)
                else:
                    arr = np.frombuffer(c_raw, dtype=self._kv_dtype, count=span)
                    if span == (os1 - os0):
                        recs[os0:os1] = arr
                    else:
                        recs[os0:os1] = arr[blk_ids[os0:os1] - bl]
            return rb_local, len(sub_runs)

        futs = [pool.submit(_worker, runs[w : w + step]) for w in range(0, len(runs), step)]
        concurrent.futures.wait(futs)
        rb_tot = 0
        ops_tot = 0
        for f in futs:
            rb_w, ops_w = f.result()
            rb_tot += rb_w
            ops_tot += ops_w
        self._record_read(0, rb_tot, ops_tot, _io_acc)
        return recs

    def _read_kv_blocks_base(
        self,
        blk_ids: np.ndarray,
        max_gap: int = 8,
        max_run_span: int = 256,
        *,
        _io_acc: Optional[list[int]] = None,
    ) -> np.ndarray:
        nb = int(blk_ids.shape[0])
        if nb == 0:
            return np.empty((0,), dtype=self._kv_dtype)
        if not self.is_disk:
            return self._ram_kv[blk_ids]
        return self._read_kv_blocks_fd(
            self._kv_fd, self._layer_cipher, self._disk_kv_bytes, blk_ids,
            max_gap=max_gap, max_run_span=max_run_span,
            _io_acc=_io_acc,
        )

    def read_kv_blocks_raw(
        self,
        blk_ids: np.ndarray,
        max_gap: int = 8,
        max_run_span: int = 256,
        *,
        _io_acc: Optional[list[int]] = None,
    ) -> np.ndarray:
        """Bounded-memory QD=16 gap-bridged NVMe Direct-I/O pread into a single preallocated buffer (base + delta aware)."""
        nb = int(blk_ids.shape[0])
        if nb == 0:
            return np.empty((0,), dtype=self._kv_dtype)
        if self._readonly_base:
            base_n = self._base_n_blocks
            base_mask = blk_ids < base_n
            if bool(np.all(base_mask)):
                return self._read_kv_blocks_base(blk_ids, max_gap=max_gap, max_run_span=max_run_span, _io_acc=_io_acc)
            if not bool(np.any(base_mask)):
                if self.is_disk and self._delta_kv_fd >= 0:
                    return self._read_kv_blocks_fd(
                        self._delta_kv_fd,
                        self._delta_layer_cipher,
                        self._delta_disk_kv_bytes,
                        blk_ids - base_n,
                        max_gap=max_gap,
                        max_run_span=max_run_span,
                        _io_acc=_io_acc,
                    )
                return self._ov_kv[blk_ids - base_n]
            recs = np.empty((nb,), dtype=self._kv_dtype)
            recs[base_mask] = self._read_kv_blocks_base(
                blk_ids[base_mask], max_gap=max_gap, max_run_span=max_run_span, _io_acc=_io_acc
            )
            if self.is_disk and self._delta_kv_fd >= 0:
                recs[~base_mask] = self._read_kv_blocks_fd(
                    self._delta_kv_fd,
                    self._delta_layer_cipher,
                    self._delta_disk_kv_bytes,
                    blk_ids[~base_mask] - base_n,
                    max_gap=max_gap,
                    max_run_span=max_run_span,
                    _io_acc=_io_acc,
                )
            else:
                recs[~base_mask] = self._ov_kv[blk_ids[~base_mask] - base_n]
            return recs
        return self._read_kv_blocks_base(blk_ids, max_gap=max_gap, max_run_span=max_run_span, _io_acc=_io_acc)

    def dequant_kv_recs(self, recs: np.ndarray) -> tuple[mx.array, mx.array]:
        """Single flat uint8 transfer + zero-copy Metal .view() GPU dequantization: (nb, G, r, D) -> (1, G, nb*r, D)."""
        nb = int(recs.shape[0])
        if nb == 0:
            z = mx.zeros((1, self.n_kv_heads, 0, self.head_dim), dtype=self.dtype)
            return z, z
        G, r, D = self.n_kv_heads, self.r, self.head_dim
        raw_u8 = np.ascontiguousarray(recs).view(np.uint8).reshape(nb, self._kv_bytes)
        raw_mx = mx.array(raw_u8)
        k_i8 = raw_mx[:, self._off_k : self._off_k + self._sz_k].view(mx.int8).reshape(nb, G, r, D)
        v_i8 = raw_mx[:, self._off_v : self._off_v + self._sz_v].view(mx.int8).reshape(nb, G, r, D)
        ks = raw_mx[:, self._off_ks : self._off_ks + self._sz_ks].view(mx.float16).reshape(nb, G, r, 1)
        vs = raw_mx[:, self._off_vs : self._off_vs + self._sz_vs].view(mx.float16).reshape(nb, G, r, 1)
        k = (k_i8.astype(self.dtype) * ks.astype(self.dtype)).transpose(1, 0, 2, 3).reshape(1, G, nb * r, D)
        v = (v_i8.astype(self.dtype) * vs.astype(self.dtype)).transpose(1, 0, 2, 3).reshape(1, G, nb * r, D)
        return k, v

    def read_kv_blocks(self, blk_ids: np.ndarray) -> tuple[mx.array, mx.array]:
        """QD=16 parallel gap-bridged NVMe Direct-I/O pread + Metal dequantization for sorted unique block IDs."""
        recs = self.read_kv_blocks_raw(blk_ids)
        return self.dequant_kv_recs(recs)

    def _prefetch_decode_blocks_cpu(
        self,
        q_i_np: np.ndarray,
        offset: int,
        n_blocks: int,
        n_sboxes: int,
        sbox_tail_snap: np.ndarray,
        r: int,
        k_top: int,
        inv_sq: float,
    ) -> tuple[np.ndarray, np.ndarray, int, int, float, tuple[int, int, int, int]]:
        """Pure-NumPy + os.pread background decode refresh (ZERO mx.* calls, ZERO mutations to self)."""
        t0 = time.perf_counter()
        io_acc = [0, 0, 0, 0]  # thread-local [kv_bytes, idx_bytes, sbox_bytes, read_ops]
        if n_blocks <= 0:
            return (
                np.empty((0,), dtype=self._kv_dtype),
                np.empty((0,), dtype=np.int32),
                0,
                offset,
                (time.perf_counter() - t0) * 1000.0,
                (0, 0, 0, 0),
            )

        q_f = np.asarray(q_i_np, dtype=np.float32)  # (H_idx, Di)
        Di = int(q_f.shape[-1])
        k_top_eff = min(int(k_top), n_blocks)
        n_comp = (offset + 1) // r
        SB = self.sbox_size
        inv_sq_f32 = np.float32(inv_sq)
        zero_f32 = np.float32(0.0)

        if self.exact_select:
            best_np, ids_np, _ = self.exact_select_topk(
                q_f, n_blocks, n_comp, k_top_eff, inv_sq, sbox_tail_snap, _io_acc=io_acc
            )
        elif n_sboxes > 400:
            # Stage 1: Exact float32 + Higham Cauchy-Schwarz margin (Zig @Vector SIMD zero-unpack fast path!)
            top_sboxes = 256
            srecs = self.read_sbox_range(0, n_sboxes, _io_acc=io_acc)
            zig_res = None
            try:
                from horizonkv.native import native_sbox_score_qwen4

                zig_res = native_sbox_score_qwen4(
                    q_f, srecs, self._sbox_bytes, n_sboxes, float(inv_sq)
                )
            except Exception:
                zig_res = None

            if zig_res is not None:
                ub_agg, mid_agg = zig_res
            else:
                q_pos = np.maximum(q_f, zero_f32)
                q_neg = np.minimum(q_f, zero_f32)
                q_l2 = np.linalg.norm(q_f.astype(np.float64), axis=-1, keepdims=True)  # (H_idx, 1) float64
                c_d = float((Di + 4) * (2.0 ** -22))

                bmin = srecs["bmin"].astype(np.float32)
                bmax = srecs["bmax"].astype(np.float32)
                bs = srecs["bscale"].astype(np.float32)
                bmid = (bmin + bmax) * np.float32(0.5)
                k_abs_max = np.maximum(np.abs(bmin), np.abs(bmax)).astype(np.float64)
                k_box_max_l2 = np.linalg.norm(k_abs_max, axis=-1)  # (n_sboxes,) float64

                ub_margin = (c_d * (q_l2 * (k_box_max_l2 * bs.astype(np.float64))[None, :])).astype(np.float32)
                ub_raw = (q_pos @ bmax.T + q_neg @ bmin.T) * bs[None, :] + ub_margin
                ub_agg = np.maximum(ub_raw, zero_f32).sum(axis=0, dtype=np.float32) * inv_sq_f32
                mid_raw = (q_f @ bmid.T) * bs[None, :]
                mid_agg = np.maximum(mid_raw, zero_f32).sum(axis=0, dtype=np.float32) * inv_sq_f32

            k_u = min(top_sboxes // 2, n_sboxes)
            k_m = min(top_sboxes - k_u, n_sboxes)
            iu = np.argpartition(-ub_agg, k_u - 1)[:k_u] if k_u < n_sboxes else np.arange(n_sboxes, dtype=np.int32)
            im = np.argpartition(-mid_agg, k_m - 1)[:k_m] if k_m < n_sboxes else np.arange(n_sboxes, dtype=np.int32)

            sink_sbs = np.arange(0, min(8, n_sboxes), dtype=np.int32)
            loc_sb_lo = max(0, (offset // (r * SB)) - 4)
            loc_sbs = np.arange(loc_sb_lo, n_sboxes, dtype=np.int32)
            cand_sbs = np.unique(
                np.concatenate([sink_sbs, iu.astype(np.int32), im.astype(np.int32), loc_sbs])
            ).astype(np.int32)

            idx_recs, blk_ids = self.read_idx_sboxes(cand_sbs, _io_acc=io_acc)
            kb_parts = [idx_recs["bk"].astype(np.float32)]
            col_parts = [blk_ids.astype(np.int32)]
            if sbox_tail_snap is not None and sbox_tail_snap.shape[0] > 0:
                t0_b = n_sboxes * SB
                t_cnt = int(sbox_tail_snap.shape[0])
                kb_parts.append(sbox_tail_snap.astype(np.float32))
                col_parts.append(np.arange(t0_b, t0_b + t_cnt, dtype=np.int32))
            kb = kb_parts[0] if len(kb_parts) == 1 else np.concatenate(kb_parts, axis=0)
            cols = col_parts[0] if len(col_parts) == 1 else np.concatenate(col_parts, axis=0)

            # Stage 2: Exact float32 ReLU scoring with causal mask
            sc = np.maximum(q_f @ kb.T, zero_f32).sum(axis=0, dtype=np.float32) * inv_sq_f32
            sc = np.where(cols < n_comp, sc, np.float32(-np.inf))
            k_c = min(k_top_eff, int(sc.shape[0]))
            if k_c >= int(sc.shape[0]):
                best_np, ids_np = sc, cols
            else:
                top = np.argpartition(-sc, k_c - 1)[:k_c]
                best_np = sc[top]
                ids_np = cols[top]
        else:
            # Stream .idx[0:n_blocks] in 32,768-block chunks using strictly snapshotted n_sboxes & sbox_tail_snap
            chunk_blocks = 32768
            best_np: Optional[np.ndarray] = None
            ids_np: Optional[np.ndarray] = None
            disk_end_snap = n_sboxes * SB
            for b0 in range(0, n_blocks, chunk_blocks):
                b1 = min(b0 + chunk_blocks, n_blocks)
                if self.is_disk and self._layer_cipher is not None:
                    kb_parts_c: list[np.ndarray] = []
                    d_hi = min(b1, disk_end_snap)
                    if b0 < d_hi:
                        p0 = b0 // SB
                        p1 = (d_hi + SB - 1) // SB
                        pg_ids = np.arange(p0, p1, dtype=np.int32)
                        if self._readonly_base:
                            base_sbs = self._base_n_sboxes
                            in_base = pg_ids < base_sbs
                            if bool(np.all(in_base)):
                                pg_recs = self._read_idx_pages_enc_base(pg_ids, _io_acc=io_acc)
                                kb_parts_c.append(pg_recs["bk"][b0 - p0 * SB : d_hi - p0 * SB])
                            else:
                                kb_parts_c.append(self.read_idx_range(b0, d_hi, _io_acc=io_acc)["bk"])
                        else:
                            pg_recs = self._read_idx_pages_enc_base(pg_ids, _io_acc=io_acc)
                            kb_parts_c.append(pg_recs["bk"][b0 - p0 * SB : d_hi - p0 * SB])
                    if b1 > disk_end_snap:
                        t_lo = max(b0, disk_end_snap) - disk_end_snap
                        t_hi = b1 - disk_end_snap
                        kb_parts_c.append(sbox_tail_snap[t_lo:t_hi])
                    kb_raw = kb_parts_c[0] if len(kb_parts_c) == 1 else np.concatenate(kb_parts_c, axis=0)
                    kb = kb_raw.astype(np.float32)
                else:
                    recs_i = self.read_idx_range(b0, b1, _io_acc=io_acc)
                    kb = recs_i["bk"].astype(np.float32)
                cols = np.arange(b0, b1, dtype=np.int32)
                sc = np.maximum(q_f @ kb.T, zero_f32).sum(axis=0, dtype=np.float32) * inv_sq_f32
                if (offset + 1) < (b1 * r):
                    sc = np.where(cols < n_comp, sc, np.float32(-np.inf))
                if best_np is not None and ids_np is not None:
                    sc = np.concatenate([best_np, sc], axis=0)
                    cols = np.concatenate([ids_np, cols], axis=0)
                k_c = min(k_top_eff, int(sc.shape[0]))
                if k_c >= int(sc.shape[0]):
                    best_np, ids_np = sc, cols
                else:
                    top = np.argpartition(-sc, k_c - 1)[:k_c]
                    best_np = sc[top]
                    ids_np = cols[top]
            assert best_np is not None and ids_np is not None

        # Stage 3: Select top k_top + cross-block next_blks (top32+1) + local 16 blocks and read packed int8 KV from NVMe
        valid_mask = np.isfinite(best_np) & (ids_np >= 0) & (ids_np < n_blocks)
        picked_blks = ids_np[valid_mask]
        loc_blks = np.arange(max(0, n_blocks - 16), n_blocks, dtype=np.int32)
        if np.any(valid_mask):
            v_sc = best_np[valid_mask]
            v_id = picked_blks
            k_n = min(32, int(v_sc.size))
            top32 = v_id[np.argpartition(-v_sc, k_n - 1)[:k_n]] if k_n < int(v_sc.size) else v_id
            next_blks = np.clip(top32 + 1, 0, n_blocks - 1).astype(np.int32)
            u_blks = np.unique(np.concatenate([picked_blks, next_blks, loc_blks])).astype(np.int32)
        else:
            u_blks = np.unique(np.concatenate([picked_blks, loc_blks])).astype(np.int32)
        recs = self.read_kv_blocks_raw(u_blks, _io_acc=io_acc)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return recs, u_blks, n_blocks, offset, elapsed_ms, (io_acc[0], io_acc[1], io_acc[2], io_acc[3])

    def update_hot(self, k_new: mx.array, v_new: mx.array, new_offset: int) -> None:
        if self.hot_k is None:
            comb_k, comb_v = k_new, v_new
        else:
            comb_k = mx.concatenate([self.hot_k, k_new], axis=2)
            comb_v = mx.concatenate([self.hot_v, v_new], axis=2)
        tot = int(comb_k.shape[2])
        if tot > self.hot_window:
            self.hot_k = mx.contiguous(comb_k[:, :, -self.hot_window :, :])
            self.hot_v = mx.contiguous(comb_v[:, :, -self.hot_window :, :])
            self.hot_start = new_offset - self.hot_window
        else:
            self.hot_k = mx.contiguous(comb_k)
            self.hot_v = mx.contiguous(comb_v)
            self.hot_start = new_offset - tot
        if hasattr(mx, "async_eval"):
            mx.async_eval(self.hot_k, self.hot_v)
        else:
            mx.eval(self.hot_k, self.hot_v)


class HorizonQwen4Attention(nn.Module):
    """Zero-weight-copy HorizonKV wrapper around Qwen4's full_attention Attention module."""

    def __init__(self, orig_attn: nn.Module, use_certified_qbox: bool = False):
        super().__init__()
        self._orig = orig_attn
        self._large_chunk_calls: int = 0
        self._tile_size: int = 512
        self._tile_threshold: int = 32768
        self.use_certified_qbox: bool = bool(use_certified_qbox)
        self._qbox_sboxes_total: int = 0
        self._qbox_sboxes_pruned: int = 0
        self._qbox_calls: int = 0

    def set_dtype(self, dtype: mx.Dtype, predicate=None):
        super().set_dtype(dtype, predicate=predicate)
        if hasattr(self._orig, "set_dtype"):
            self._orig.set_dtype(dtype, predicate=predicate)
        return self

    @staticmethod
    def _normalize_custom_mask(
        mask: mx.array | str | None,
        n_heads: int,
        S: int,
        kv_len: int,
    ) -> tuple[Optional[mx.array], bool]:
        """Validate & normalize caller mask into (1, Hm, Sm, kv_len), returning (None, False) for None/'causal'."""
        if mask is None or (isinstance(mask, str) and mask == "causal"):
            return None, False
        if isinstance(mask, str):
            raise ValueError(
                f"Unsupported attention mask string {mask!r} for HorizonQwen4Attention "
                "(expected None, 'causal', or an mx.array mask)."
            )
        if not isinstance(mask, mx.array):
            raise TypeError(
                f"Unsupported attention mask type {type(mask).__name__!r} for HorizonQwen4Attention."
            )
        ndim = mask.ndim
        shp = mask.shape
        if ndim == 1:
            if shp[0] != kv_len:
                raise ValueError(f"1D mask length {shp[0]} does not match kv_len {kv_len}.")
            m4 = mask.reshape(1, 1, 1, kv_len)
        elif ndim == 2:
            if shp[0] not in (1, S) or shp[1] != kv_len:
                raise ValueError(f"2D mask shape {shp} incompatible with (S={S}, kv_len={kv_len}).")
            m4 = mask.reshape(1, 1, shp[0], kv_len)
        elif ndim == 3:
            if shp[0] == 1 and shp[1] in (1, S) and shp[2] == kv_len:
                m4 = mask.reshape(1, 1, shp[1], kv_len)
            elif shp[0] == n_heads and shp[1] in (1, S) and shp[2] == kv_len:
                m4 = mask.reshape(1, n_heads, shp[1], kv_len)
            else:
                raise ValueError(f"3D mask shape {shp} incompatible with (H={n_heads}, S={S}, kv_len={kv_len}).")
        elif ndim == 4:
            if shp[0] != 1 or shp[1] not in (1, n_heads) or shp[2] not in (1, S) or shp[3] != kv_len:
                raise ValueError(f"4D mask shape {shp} incompatible with (1, H={n_heads}, S={S}, kv_len={kv_len}).")
            m4 = mask
        else:
            raise ValueError(f"Unsupported mask rank {ndim} (shape {shp}).")

        if m4.dtype == mx.bool_:
            return m4, False
        if mx.issubdtype(m4.dtype, mx.floating):
            return m4, True
        if mx.issubdtype(m4.dtype, mx.integer):
            return (m4 != 0), False
        raise TypeError(f"Unsupported mask dtype {m4.dtype} for HorizonQwen4Attention.")

    @staticmethod
    def _safe_sdpa_custom_mask(
        q: mx.array,
        k: mx.array,
        v: mx.array,
        scale: float,
        mask_4d: mx.array,
        is_additive: bool,
    ) -> mx.array:
        """Exact SDPA with custom bool/additive mask that guarantees zero output on fully-masked query rows."""
        if is_additive:
            m_f = mask_4d.astype(q.dtype) if mask_4d.dtype != q.dtype else mask_4d
            neg_thr = -1e8 if m_f.dtype == mx.float32 else -6e4
            valid = mx.isfinite(m_f) & (m_f > neg_thr)
            any_valid = mx.any(valid, axis=-1, keepdims=True)
            safe_m = mx.where(any_valid, m_f, mx.zeros_like(m_f))
            out = mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask=safe_m)
            return mx.where(any_valid, out, mx.zeros_like(out))
        any_valid = mx.any(mask_4d, axis=-1, keepdims=True)
        safe_m = mx.where(any_valid, mask_4d, mx.ones_like(mask_4d))
        out = mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask=safe_m)
        return mx.where(any_valid, out, mx.zeros_like(out))

    @staticmethod
    def _run_sparse_attention_safe(
        attn: nn.Module,
        q: mx.array,
        k_cmp: mx.array,
        v_cmp: mx.array,
        tok_mx: mx.array,
        val_mx: mx.array,
        extra_mask: Optional[mx.array] = None,
        extra_is_additive: bool = False,
    ) -> mx.array:
        """Exact sparse attention with contiguous query slices (guards MLX 0.33 non-contig SDPA stride bug)."""
        k_c = k_cmp.astype(q.dtype) if k_cmp.dtype != q.dtype else k_cmp
        v_c = v_cmp.astype(q.dtype) if v_cmp.dtype != q.dtype else v_cmp
        tok_clean = mx.where(val_mx, tok_mx, 0)
        if (
            extra_mask is None
            and q.shape[2] > 1
            and getattr(attn, "sparse_prefill_fused", False)
            and not attn.training
        ):
            try:
                from mlx_lm.kernels import sparse_attention as _sa

                idx = mx.where(val_mx, tok_clean, -1).squeeze(0)
                out = _sa.indexed_attention(
                    mx.contiguous(q.squeeze(0)),
                    mx.contiguous(k_c.squeeze(0)),
                    mx.contiguous(v_c.squeeze(0)),
                    idx,
                    attn.scale,
                )
                if out is not None:
                    return out[None]
            except Exception:
                pass
        B, H, S, _ = q.shape
        G = H // attn.n_kv_heads
        outs = []
        q_blk = 64
        hm = int(extra_mask.shape[1]) if extra_mask is not None else 1
        for s0 in range(0, S, q_blk):
            s1 = min(S, s0 + q_blk)
            idx = tok_clean[0, s0:s1]
            if outs:
                idx = mx.depends(idx, outs[-1])
            base_mask = val_mx[0, s0:s1, None, None]  # (qs, 1, 1, K_sel)
            out_g = []
            for g in range(attn.n_kv_heads):
                kg = mx.take(k_c[0, g], idx, axis=0)[:, None]
                vg = mx.take(v_c[0, g], idx, axis=0)[:, None]
                qg = mx.contiguous(q[0, g * G : (g + 1) * G, s0:s1].transpose(1, 0, 2))[:, None]
                if extra_mask is None:
                    any_v = mx.any(base_mask, axis=-1, keepdims=True)
                    safe_m = mx.where(any_v, base_mask, mx.ones_like(base_mask))
                    og = mx.fast.scaled_dot_product_attention(
                        qg, kg, vg, scale=attn.scale, mask=safe_m
                    )
                    out_g.append(mx.where(any_v, og, mx.zeros_like(og)))
                else:
                    if hm == 1:
                        em = extra_mask[0, 0, s0:s1][:, None, None, :]
                    else:
                        em = extra_mask[0, g * G : (g + 1) * G, s0:s1].transpose(1, 0, 2)[:, None, :, :]
                    if extra_is_additive:
                        em_f = em.astype(qg.dtype) if em.dtype != qg.dtype else em
                        neg_inf = mx.array(-mx.inf, dtype=em_f.dtype)
                        comb = mx.where(base_mask, em_f, neg_inf)
                        neg_thr = -1e8 if em_f.dtype == mx.float32 else -6e4
                        any_v = mx.any(mx.isfinite(comb) & (comb > neg_thr), axis=-1, keepdims=True)
                        safe_m = mx.where(any_v, comb, mx.zeros_like(comb))
                        og = mx.fast.scaled_dot_product_attention(
                            qg, kg, vg, scale=attn.scale, mask=safe_m
                        )
                        out_g.append(mx.where(any_v, og, mx.zeros_like(og)))
                    else:
                        comb = base_mask & em
                        any_v = mx.any(comb, axis=-1, keepdims=True)
                        safe_m = mx.where(any_v, comb, mx.ones_like(comb))
                        og = mx.fast.scaled_dot_product_attention(
                            qg, kg, vg, scale=attn.scale, mask=safe_m
                        )
                        out_g.append(mx.where(any_v, og, mx.zeros_like(og)))
            outs.append(mx.concatenate(out_g, axis=2)[:, 0])
        return mx.concatenate(outs, axis=0).transpose(1, 0, 2)[None]

    def _score_indexer_sbox(
        self,
        indexer: nn.Module,
        q_i: mx.array,        # (1, H_idx, S, idx_dim) float32
        cache: HorizonQwen4LayerCache,
        offset: int,
        S: int,
        top_sboxes: int = 320,
        q_chunk: int = 128,
    ) -> tuple[mx.array, mx.array]:
        """2-Level Hierarchical Super-Box QSAIndexer for S == 1 decode refreshes (fp32 sound UB)."""
        r = indexer.compress_ratio
        n_blocks = cache.n_blocks
        n_sb = cache.n_sboxes
        SB = cache.sbox_size
        k_top = min(indexer.block_topk, n_blocks)
        inv_sq = 1.0 / math.sqrt(indexer.head_dim)

        if S > 16:
            q_idx_s = np.linspace(0, S - 1, 16, dtype=np.int32)
            q_sb = mx.take(q_i, mx.array(q_idx_s), axis=2)
        else:
            q_sb = q_i
        # Sound float32 upper-bound arithmetic with scale-normalized Higham Cauchy-Schwarz margin (zero underflow/overflow!)
        def _safe_l2_mx(x: mx.array, keepdims: bool = False) -> mx.array:
            ax = mx.abs(x)
            m = mx.max(ax, axis=-1, keepdims=True)
            safe_m = mx.where(m > 0.0, m, 1.0)
            sc_x = ax / safe_m
            nrm = m * mx.sqrt(mx.sum(sc_x * sc_x, axis=-1, keepdims=True))
            return nrm if keepdims else nrm[..., 0]

        q_sb_f = q_sb.astype(mx.float32)
        q_pos = mx.maximum(q_sb_f, 0.0)
        q_neg = mx.minimum(q_sb_f, 0.0)
        q_l2 = _safe_l2_mx(q_sb_f, keepdims=True)  # (1, H_idx, Sq, 1)
        c_d = float((indexer.head_dim + 4) * (2.0 ** -22))

        srecs = cache.read_sbox_range(0, n_sb)
        bmin = mx.array(srecs["bmin"]).astype(mx.float32)
        bmax = mx.array(srecs["bmax"]).astype(mx.float32)
        bs = mx.array(srecs["bscale"]).astype(mx.float32)
        bmid = (bmin + bmax) * 0.5
        k_abs_max = mx.maximum(mx.abs(bmin), mx.abs(bmax))
        k_box_max_l2 = _safe_l2_mx(k_abs_max, keepdims=False)  # (n_sb,)

        ub_margin = c_d * (q_l2 * (k_box_max_l2 * bs)[None, None, None, :])
        ub_raw = (mx.matmul(q_pos, bmax.T) + mx.matmul(q_neg, bmin.T)) * bs[None, None, None, :] + ub_margin
        ub_sb = mx.maximum(ub_raw, 0.0).sum(axis=1) * inv_sq  # (1, Sq, n_sb)
        mid_raw = mx.matmul(q_sb_f, bmid.T) * bs[None, None, None, :]
        mid_sb = mx.maximum(mid_raw, 0.0).sum(axis=1) * inv_sq  # (1, Sq, n_sb)

        # Aggregate across Sq by max (preserves every strided query's peak super-boxes!)
        ub_agg = mx.max(ub_sb[0], axis=0)    # (n_sb,)
        mid_agg = mx.max(mid_sb[0], axis=0)  # (n_sb,)
        k_u = min(top_sboxes // 2, n_sb)
        k_m = min(top_sboxes - k_u, n_sb)
        iu = mx.argpartition(-ub_agg, k_u - 1)[:k_u] if k_u < n_sb else mx.arange(n_sb, dtype=mx.int32)
        im = mx.argpartition(-mid_agg, k_m - 1)[:k_m] if k_m < n_sb else mx.arange(n_sb, dtype=mx.int32)
        mx.eval(iu, im)

        # Always include sink super-boxes (tokens 0..2047) and local recency super-boxes
        sink_sbs = np.arange(0, min(8, n_sb), dtype=np.int32)
        loc_sb_lo = max(0, (offset // (r * SB)) - 4)
        loc_sbs = np.arange(loc_sb_lo, n_sb, dtype=np.int32)
        cand_sbs = np.unique(
            np.concatenate([sink_sbs, np.array(iu, dtype=np.int32), np.array(im, dtype=np.int32), loc_sbs])
        ).astype(np.int32)

        # Stage 2: Coalesced QD=16 NVMe pread of surviving 16 KiB super-boxes + exact fp32 QSAIndexer scoring!
        idx_recs, blk_ids = cache.read_idx_sboxes(cand_sbs)
        kb_parts = [mx.array(idx_recs["bk"]).astype(mx.float32)]
        col_parts = [mx.array(blk_ids, dtype=mx.int32)]
        if cache._sbox_tail_n > 0:
            t0_b = n_sb * SB
            kb_parts.append(mx.array(cache._sbox_tail[: cache._sbox_tail_n]).astype(mx.float32))
            col_parts.append(mx.arange(t0_b, t0_b + cache._sbox_tail_n, dtype=mx.int32))
        kb = kb_parts[0] if len(kb_parts) == 1 else mx.concatenate(kb_parts, axis=0)
        cols_1d = col_parts[0] if len(col_parts) == 1 else mx.concatenate(col_parts, axis=0)
        kb_t = kb[None, None].swapaxes(-1, -2)

        ids_parts: list[mx.array] = []
        best_parts: list[mx.array] = []
        for s0 in range(0, S, q_chunk):
            s1 = min(s0 + q_chunk, S)
            q_sl = q_i[:, :, s0:s1, :]
            sc = mx.matmul(q_sl, kb_t)
            sc = mx.maximum(sc, 0.0).sum(axis=1) * inv_sq  # (1, qs, cand_cnt)
            n_comp_sl = (offset + 1 + mx.arange(s0, s1, dtype=mx.int32)) // r
            sc = mx.where(cols_1d[None, None, :] < n_comp_sl[None, :, None], sc, -mx.inf)
            cols = mx.broadcast_to(cols_1d[None, None, :], sc.shape)
            k_c = min(k_top, int(sc.shape[-1]))
            if k_c >= int(sc.shape[-1]):
                best_p, ids_p = sc, cols
            else:
                top = mx.argpartition(-sc, k_c - 1, axis=-1)[..., :k_c]
                best_p = mx.take_along_axis(sc, top, axis=-1)
                ids_p = mx.take_along_axis(cols, top, axis=-1)
            mx.eval(best_p, ids_p)
            best_parts.append(best_p)
            ids_parts.append(ids_p)

        ids_out = ids_parts[0] if len(ids_parts) == 1 else mx.concatenate(ids_parts, axis=1)
        best_out = best_parts[0] if len(best_parts) == 1 else mx.concatenate(best_parts, axis=1)
        return ids_out, best_out

    @staticmethod
    def _merge_topk_canonical(
        best_prev: Optional[mx.array],
        ids_prev: Optional[mx.array],
        sc: mx.array,
        cols: mx.array,
        k_top: int,
    ) -> tuple[mx.array, mx.array]:
        """Merge candidate (sc, cols) into running top-k_top with exact canonical (-score, block_id) tie-breaking."""
        if best_prev is not None and ids_prev is not None:
            sc = mx.concatenate([best_prev, sc], axis=-1)
            cols = mx.concatenate([ids_prev, cols], axis=-1)
        k_c = min(k_top, int(sc.shape[-1]))
        if k_c >= int(sc.shape[-1]):
            mx.eval(sc, cols)
            return sc, cols
        top = mx.argpartition(-sc, k_c - 1, axis=-1)[..., :k_c]
        best_p = mx.take_along_axis(sc, top, axis=-1)
        ids_p = mx.take_along_axis(cols, top, axis=-1)
        # Canonical (-score, col) tie-break ONLY if any row has a finite score tie across the k_c boundary!
        tau = mx.min(best_p, axis=-1, keepdims=True)
        n_ge = mx.sum(sc >= tau, axis=-1)
        tied_rows = (tau[..., 0] > -mx.inf) & (n_ge > k_c)
        mx.eval(best_p, ids_p, tied_rows)
        if bool(mx.any(tied_rows).item()):
            tied_idx = np.flatnonzero(np.array(tied_rows[0], dtype=np.bool_))
            sc_np = np.array(sc[0], dtype=np.float32)
            cols_np = np.array(cols[0], dtype=np.int32)
            best_np = np.array(best_p[0], dtype=np.float32)
            ids_np = np.array(ids_p[0], dtype=np.int32)
            for r_i in tied_idx:
                order = np.lexsort((cols_np[r_i], -sc_np[r_i]))[:k_c]
                best_np[r_i] = sc_np[r_i, order]
                ids_np[r_i] = cols_np[r_i, order]
            best_p = mx.array(best_np[None])
            ids_p = mx.array(ids_np[None])
            mx.eval(best_p, ids_p)
        return best_p, ids_p

    @staticmethod
    def _canonicalize_topk_order(ids_out: mx.array, best_out: mx.array) -> tuple[mx.array, mx.array]:
        """Sort each query's selected valid block IDs ascending for strictly deterministic causal SDPA gather."""
        if int(ids_out.shape[-1]) <= 1:
            return ids_out, best_out
        sort_key = mx.where(best_out > -mx.inf, ids_out, mx.array(2**30, dtype=mx.int32))
        ord_idx = mx.argsort(sort_key, axis=-1)
        ids_s = mx.take_along_axis(ids_out, ord_idx, axis=-1)
        best_s = mx.take_along_axis(best_out, ord_idx, axis=-1)
        mx.eval(ids_s, best_s)
        return ids_s, best_s

    def _score_indexer_certified_qbox(
        self,
        indexer: nn.Module,
        q_i: mx.array,        # (1, H_idx, S, idx_dim) float32
        cache: HorizonQwen4LayerCache,
        offset: int,
        S: int,
        q_block_size: int = 32,
        k_seed_sboxes: int = 128,
        q_chunk: int = 128,
    ) -> tuple[mx.array, mx.array]:
        """IEEE-754 Higham-Certified Double-Sided QBox Branch-and-Bound exact QSAIndexer scoring.

        Provably returns 100.000% bit-exact top-k_top blocks (and 0.000000 causality delta)
        identical to brute-force streaming scan while pruning certified-dominated .idx super-boxes
        from both NVMe pread and Metal matmul.
        """
        from horizonkv.qbox import (
            PackedKeySBoxes,
            _rank_interleaved_topk,
            qbox_relu_sbox_ub_numpy,
        )

        r = indexer.compress_ratio
        n_blocks = cache.n_blocks
        n_sb = cache.n_sboxes
        SB = cache.sbox_size
        k_top = min(indexer.block_topk, n_blocks)
        inv_sq = 1.0 / math.sqrt(indexer.head_dim)
        q_i_f = q_i.astype(mx.float32)

        if n_blocks == 0:
            empty_i = mx.zeros((1, S, 0), dtype=mx.int32)
            empty_b = mx.zeros((1, S, 0), dtype=mx.float32)
            return empty_i, empty_b

        # Step 1: Zero-copy wrap .sbox[0:n_sb] into PackedKeySBoxes + compute Higham-sound QBox bounds
        srecs = cache.read_sbox_range(0, n_sb)
        k_sboxes = PackedKeySBoxes(
            bmin=srecs["bmin"],
            bmax=srecs["bmax"],
            bscale=srecs["bscale"],
            sbox_size=SB,
            n_keys=n_sb * SB,
        )
        mx.eval(q_i_f)
        q_heads_np = np.array(q_i_f[0], dtype=np.float32, copy=False)  # (H_idx, S, Di)
        ub_qb, mid_qb = qbox_relu_sbox_ub_numpy(
            q_heads_np, k_sboxes, q_block_size=q_block_size, inv_sq=inv_sq
        )  # (N_qb, n_sb) float32 each

        # Step 2: Build seed set of most promising causally valid Super-Boxes + exact Metal scoring
        max_n_comp_all = (offset + S) // r
        max_valid_sb = min(n_sb, (max_n_comp_all + SB - 1) // SB)
        seed_parts: list[np.ndarray] = []
        if max_valid_sb > 0:
            seed_parts.append(np.arange(0, min(8, max_valid_sb), dtype=np.int32))
            seed_parts.append(np.arange(max(0, max_valid_sb - 16), max_valid_sb, dtype=np.int32))
            k_seed_eff = min(max(0, int(k_seed_sboxes)), max_valid_sb)
            k_m = k_seed_eff // 2
            k_u = k_seed_eff - k_m
            mid_valid = mid_qb[:, :max_valid_sb]
            ub_valid = ub_qb[:, :max_valid_sb]
            if k_m > 0:
                seed_parts.append(_rank_interleaved_topk(mid_valid, k_m))
            if k_u > 0:
                seed_parts.append(_rank_interleaved_topk(ub_valid, k_u))
            # Also guarantee global max peaks across query boxes are seeded
            if k_seed_eff > 0:
                mid_agg = mid_valid.max(axis=0)
                ub_agg = ub_valid.max(axis=0)
                k_peak = min(max(1, k_seed_eff // 4), max_valid_sb)
                if k_peak < max_valid_sb:
                    seed_parts.append(np.argpartition(-mid_agg, k_peak - 1)[:k_peak].astype(np.int32))
                    seed_parts.append(np.argpartition(-ub_agg, k_peak - 1)[:k_peak].astype(np.int32))
        seed_sbs = np.unique(np.concatenate(seed_parts)).astype(np.int32) if seed_parts else np.empty((0,), dtype=np.int32)

        n_q_chunks = (S + q_chunk - 1) // q_chunk
        best_parts: list[mx.array | None] = [None] * n_q_chunks
        ids_parts: list[mx.array | None] = [None] * n_q_chunks

        def _score_and_merge(kb_mx: mx.array, cols_1d: mx.array, max_blk: int) -> None:
            if int(kb_mx.shape[0]) == 0:
                return
            kb_t = kb_mx[None, None].swapaxes(-1, -2)
            for qi_idx, s0 in enumerate(range(0, S, q_chunk)):
                s1 = min(s0 + q_chunk, S)
                q_sl = q_i_f[:, :, s0:s1, :]
                sc = mx.matmul(q_sl, kb_t)
                sc = mx.maximum(sc, 0.0).sum(axis=1) * inv_sq
                if (offset + s0 + 1) < ((max_blk + 1) * r):
                    n_comp_sl = (offset + 1 + mx.arange(s0, s1, dtype=mx.int32)) // r
                    sc = mx.where(cols_1d[None, None, :] < n_comp_sl[None, :, None], sc, -mx.inf)
                cols = mx.broadcast_to(cols_1d[None, None, :], sc.shape)
                best_parts[qi_idx], ids_parts[qi_idx] = self._merge_topk_canonical(
                    best_parts[qi_idx], ids_parts[qi_idx], sc, cols, k_top
                )

        chunk_sbs = 512  # 512 * 64 = 32,768 blocks -> bounded O(1) GPU VRAM
        if seed_sbs.size > 0:
            for i0 in range(0, int(seed_sbs.size), chunk_sbs):
                sub_sbs = seed_sbs[i0 : i0 + chunk_sbs]
                idx_recs, blk_ids = cache.read_idx_sboxes(sub_sbs)
                kb_list = [idx_recs["bk"]]
                col_list = [blk_ids]
                if (i0 + chunk_sbs >= int(seed_sbs.size)) and cache._sbox_tail_n > 0:
                    t0_b = n_sb * SB
                    kb_list.append(cache._sbox_tail[: cache._sbox_tail_n])
                    col_list.append(np.arange(t0_b, t0_b + cache._sbox_tail_n, dtype=np.int32))
                kb_np = kb_list[0] if len(kb_list) == 1 else np.concatenate(kb_list, axis=0)
                cols_np = col_list[0] if len(col_list) == 1 else np.concatenate(col_list, axis=0)
                _score_and_merge(
                    mx.array(kb_np).astype(mx.float32),
                    mx.array(cols_np, dtype=mx.int32),
                    int(cols_np.max()),
                )
        elif cache._sbox_tail_n > 0:
            t0_b = n_sb * SB
            cols_np = np.arange(t0_b, t0_b + cache._sbox_tail_n, dtype=np.int32)
            kb_np = cache._sbox_tail[: cache._sbox_tail_n]
            _score_and_merge(
                mx.array(kb_np).astype(mx.float32),
                mx.array(cols_np, dtype=mx.int32),
                int(cols_np.max()),
            )

        # Step 3: Exact Certified Branch-and-Bound Pruning across all non-seed causally visible Super-Boxes
        if best_parts[0] is None or int(best_parts[0].shape[-1]) < k_top:
            tau_q = np.full((S,), -np.inf, dtype=np.float32)
        else:
            tau_mx = mx.concatenate([mx.min(bp[0], axis=-1) for bp in best_parts if bp is not None], axis=0)
            mx.eval(tau_mx)
            tau_q = np.array(tau_mx, dtype=np.float32)

        seed_mask = np.zeros((n_sb,), dtype=np.bool_)
        if seed_sbs.size > 0:
            seed_mask[seed_sbs] = True

        surv_mask = np.zeros((n_sb,), dtype=np.bool_)
        sb_starts = np.arange(n_sb, dtype=np.int32) * SB
        n_qb = int(ub_qb.shape[0])
        for qb in range(n_qb):
            s0 = qb * q_block_size
            s1 = min(s0 + q_block_size, S)
            tau_qb = float(tau_q[s0:s1].min())
            max_blk_qb = (offset + s1) // r
            causal_ok = (sb_starts < max_blk_qb) & (~seed_mask)
            if not math.isfinite(tau_qb):
                if math.isnan(tau_qb) or tau_qb < 0.0:
                    surv_mask |= causal_ok
                else:
                    surv_mask |= causal_ok & (~np.isfinite(ub_qb[qb]))
            else:
                surv_mask |= causal_ok & ((~np.isfinite(ub_qb[qb])) | (ub_qb[qb] >= np.float32(tau_qb)))

        surv_sbs = np.flatnonzero(surv_mask).astype(np.int32)
        self._qbox_sboxes_total += n_sb
        self._qbox_sboxes_pruned += max(0, n_sb - int(seed_sbs.size) - int(surv_sbs.size))
        self._qbox_calls += 1

        if surv_sbs.size > 0:
            if int(surv_sbs.size) > int(0.65 * n_sb):
                # Stream remaining surviving ranges in bounded 32,768-block sequential chunks
                for sb0 in range(0, n_sb, chunk_sbs):
                    sb1 = min(sb0 + chunk_sbs, n_sb)
                    local_keep = np.flatnonzero(surv_mask[sb0:sb1]).astype(np.int32)
                    if local_keep.size == 0:
                        continue
                    b0 = sb0 * SB
                    b1 = sb1 * SB
                    recs = cache.read_idx_range(b0, b1)
                    if int(local_keep.size) == (sb1 - sb0):
                        kb_np = recs["bk"]
                        cols_np = np.arange(b0, b1, dtype=np.int32)
                    else:
                        bk_3d = recs["bk"].reshape(sb1 - sb0, SB, cache.idx_dim)
                        kb_np = bk_3d[local_keep].reshape(-1, cache.idx_dim)
                        cols_np = ((sb0 + local_keep)[:, None] * SB + np.arange(SB, dtype=np.int32)[None, :]).reshape(-1)
                    _score_and_merge(
                        mx.array(kb_np).astype(mx.float32),
                        mx.array(cols_np, dtype=mx.int32),
                        int(cols_np.max()),
                    )
            else:
                for i0 in range(0, int(surv_sbs.size), chunk_sbs):
                    sub_sbs = surv_sbs[i0 : i0 + chunk_sbs]
                    idx_recs, blk_ids = cache.read_idx_sboxes(sub_sbs)
                    _score_and_merge(
                        mx.array(idx_recs["bk"]).astype(mx.float32),
                        mx.array(blk_ids, dtype=mx.int32),
                        int(blk_ids.max()),
                    )

        ids_out = ids_parts[0] if len(ids_parts) == 1 else mx.concatenate(ids_parts, axis=1)
        best_out = best_parts[0] if len(best_parts) == 1 else mx.concatenate(best_parts, axis=1)
        assert ids_out is not None and best_out is not None
        return self._canonicalize_topk_order(ids_out, best_out)

    def _score_indexer_streaming(
        self,
        indexer: nn.Module,
        q_i: mx.array,        # (1, H_idx, S, idx_dim) float32
        cache: HorizonQwen4LayerCache,
        offset: int,
        S: int,
        chunk_blocks: int = 32768,
        q_chunk: int = 128,
    ) -> tuple[mx.array, mx.array]:
        """QSAIndexer scoring streamed directly from NVMe idx.blk in O(1) GPU RAM.

        - IEEE-754 Higham-Certified QBox Branch-and-Bound (`_score_indexer_certified_qbox`)
          for `S >= 64` chunks at `n_sboxes >= 256` (~65K+ tokens) when `use_certified_qbox=True`,
          guaranteed 100.000% bit-exact top-k parity and 0.000000 causality delta.
        - Exact full-scan streaming scoring for smaller contexts / chunks (or when
          `use_certified_qbox=False`).
        - Approximate fixed-budget (`top_sboxes=256`) Level-2 B=64 Super-Box pruning
          (`_score_indexer_sbox`) for `S == 1` live decode refreshes above ~102K tokens
          (`n_sboxes > 400`), reducing NVMe idx reads 12x-16x with sound float32 upper bounds.
        """
        if cache.exact_select and S == 1 and cache.n_blocks > 0:
            cache.ensure_exact_index()
            q_np = np.array(q_i[0, :, 0, :], dtype=np.float32)
            best_np, ids_np, _ = cache.exact_select_topk(
                q_np,
                cache.n_blocks,
                (offset + 1) // indexer.compress_ratio,
                min(indexer.block_topk, cache.n_blocks),
                1.0 / math.sqrt(indexer.head_dim),
                cache._sbox_tail[: cache._sbox_tail_n].copy(),
            )
            return mx.array(ids_np, dtype=mx.int32)[None, None], mx.array(best_np, dtype=mx.float32)[None, None]
        if cache.n_sboxes > 400 and S == 1:
            return self._score_indexer_sbox(
                indexer, q_i, cache, offset, S=S,
                top_sboxes=256,
                q_chunk=q_chunk,
            )
        if self.use_certified_qbox and S >= 64 and cache.n_sboxes >= 256:
            return self._score_indexer_certified_qbox(
                indexer, q_i, cache, offset, S=S,
                q_chunk=q_chunk,
            )
        r = indexer.compress_ratio
        n_blocks = cache.n_blocks
        if n_blocks == 0:
            return mx.zeros((1, S, 0), dtype=mx.int32), mx.zeros((1, S, 0), dtype=mx.float32)
        k_top = min(indexer.block_topk, n_blocks)
        inv_sq = 1.0 / math.sqrt(indexer.head_dim)

        # Keep transient score tensor strictly O(1) (~32 MiB) by chunking S along q_chunk=128
        best_parts: list[mx.array | None] = [None] * ((S + q_chunk - 1) // q_chunk)
        ids_parts: list[mx.array | None] = [None] * len(best_parts)

        for b0 in range(0, n_blocks, chunk_blocks):
            b1 = min(b0 + chunk_blocks, n_blocks)
            recs = cache.read_idx_range(b0, b1)
            kb = mx.array(recs["bk"]).astype(mx.float32)                  # (cnt, Di) exact fp16->fp32
            kb_t = kb[None, None].swapaxes(-1, -2)                        # (1, 1, Di, cnt)
            cols_1d = mx.arange(b0, b1, dtype=mx.int32)

            for qi_idx, s0 in enumerate(range(0, S, q_chunk)):
                s1 = min(s0 + q_chunk, S)
                q_sl = q_i[:, :, s0:s1, :]
                sc = mx.matmul(q_sl, kb_t)
                sc = mx.maximum(sc, 0.0).sum(axis=1) * inv_sq             # (1, qs, cnt)
                n_comp_sl = (offset + 1 + mx.arange(s0, s1, dtype=mx.int32)) // r
                if (offset + s0 + 1) < (b1 * r):
                    sc = mx.where(cols_1d[None, None, :] < n_comp_sl[None, :, None], sc, -mx.inf)
                cols = mx.broadcast_to(cols_1d[None, None, :], sc.shape)
                best_parts[qi_idx], ids_parts[qi_idx] = self._merge_topk_canonical(
                    best_parts[qi_idx], ids_parts[qi_idx], sc, cols, k_top
                )

        ids_out = ids_parts[0] if len(ids_parts) == 1 else mx.concatenate(ids_parts, axis=1)
        best_out = best_parts[0] if len(best_parts) == 1 else mx.concatenate(best_parts, axis=1)
        assert ids_out is not None and best_out is not None
        return self._canonicalize_topk_order(ids_out, best_out)  # (1, S, k_top)

    def __call__(
        self,
        x: mx.array,
        mask: mx.array | str | None = None,
        cache: Any | None = None,
    ) -> mx.array:
        if not isinstance(cache, HorizonQwen4LayerCache):
            return self._orig(x, mask=mask, cache=cache)

        attn = self._orig
        indexer = attn.indexer
        B, S, _ = x.shape
        if B != 1:
            raise ValueError(f"HorizonQwen4Attention requires batch size B=1, got B={B}")
        r = indexer.compress_ratio
        offset = cache.offset
        kv_len = offset + S
        custom_mask_4d, custom_mask_is_add = self._normalize_custom_mask(mask, attn.n_heads, S, kv_len)
        if S > 1 or kv_len <= indexer.token_budget:
            cache._drain_prefetch()

        # 1. Standard Qwen4 Q/K/V + output gate + QK-norm + partial RoPE (exact frozen weights!)
        q, gate = mx.split(attn.q_proj(x).reshape(1, S, attn.n_heads, -1), 2, axis=-1)
        gate = gate.reshape(1, S, -1)
        q = attn.q_norm(q).transpose(0, 2, 1, 3)
        k = attn.k_norm(attn.k_proj(x).reshape(1, S, attn.n_kv_heads, -1)).transpose(0, 2, 1, 3)
        v = attn.v_proj(x).reshape(1, S, attn.n_kv_heads, -1).transpose(0, 2, 1, 3)
        q = attn.rope(q, offset=offset)
        k = attn.rope(k, offset=offset)

        # 2. Indexer projections + update 4-token blocks into NVMe Direct-I/O L4!
        qk_idx = indexer.index_qk_proj(x)
        split = indexer.n_heads * indexer.head_dim
        q_idx = qk_idx[..., :split].reshape(1, S, indexer.n_heads, indexer.head_dim)
        raw_k_idx = qk_idx[..., split:].reshape(1, S, indexer.head_dim)

        all_raw_idx = raw_k_idx if cache.idx_tail is None else mx.concatenate([cache.idx_tail, raw_k_idx], axis=1)
        all_k_tail = k if cache.kv_tail_k is None else mx.concatenate([cache.kv_tail_k, k], axis=2)
        all_v_tail = v if cache.kv_tail_v is None else mx.concatenate([cache.kv_tail_v, v], axis=2)

        L_tot = int(all_raw_idx.shape[1])
        # During S==1 decode (for BOTH sync and async so A/B is un-confounded!), batch block flushes
        # up to max_tail tokens on unique per-layer flush_phase slots (<=1 layer flushing per step),
        # and defer non-mandatory flushes while an async prefetch is in-flight (zero write/read race!).
        # For S>1 (prefill / follow-up), always flush all complete blocks immediately to keep Case C rem < r.
        kv_len = offset + S
        if S == 1 and cache.hot_window >= 4 * r and indexer.token_budget >= 2 * r:
            max_tail = max(
                r,
                min(
                    64,
                    ((cache.hot_window // 2) // r) * r,
                    ((indexer.token_budget // 2) // r) * r,
                ),
            )
            period_blks = max(1, max_tail // r)
            phase_match = (
                L_tot >= r
                and (kv_len % r) == 0
                and (((kv_len // r) % period_blks) == (cache.flush_phase % period_blks))
            )
            if cache._pending_prefetch is not None:
                # Defer flush by 1 step while async prefetch is in-flight (zero write/read race & zero wasted prefetch!)
                # Safe because max_tail <= hot_window // 2, so L_tot <= max_tail + 1 << hot_window.
                if L_tot >= cache.hot_window - r:
                    cache._drain_prefetch()
                    should_flush = True
                else:
                    should_flush = False
            else:
                should_flush = (L_tot >= max_tail) or phase_match
            n_new_blks = (L_tot // r) if should_flush else 0
        else:
            n_new_blks = L_tot // r
        rem = L_tot - n_new_blks * r

        if n_new_blks > 0:
            n_fl = n_new_blks * r
            pooled = all_raw_idx[:, :n_fl].reshape(1, n_new_blks, r, indexer.head_dim).astype(mx.float32).mean(axis=2).astype(raw_k_idx.dtype)
            # Exact block RoPE: block b gets angle b * r (identical to QSAIndexer.block_rope!)
            blk_keys = indexer.block_rope(indexer.k_layernorm(pooled), offset=cache.n_blocks)
            cache.append_blocks(all_k_tail[:, :, :n_fl, :], all_v_tail[:, :, :n_fl, :], blk_keys)

        if rem > 0:
            cache.idx_tail = mx.contiguous(all_raw_idx[:, n_new_blks * r :, :])
            cache.kv_tail_k = mx.contiguous(all_k_tail[:, :, n_new_blks * r :, :])
            cache.kv_tail_v = mx.contiguous(all_v_tail[:, :, n_new_blks * r :, :])
        else:
            cache.idx_tail = None
            cache.kv_tail_k = None
            cache.kv_tail_v = None

        cache.update_hot(k, v, kv_len)
        cache.offset = kv_len

        # 3. Attention dispatch!
        # Case A: Entire prefix fits inside token_budget (first 2,048 tokens) -> dense exact causal/custom SDPA!
        if kv_len <= indexer.token_budget:
            cache._drain_prefetch()
            blks_all = np.arange(cache.n_blocks, dtype=np.int32)
            k_all, v_all = cache.read_kv_blocks(blks_all)
            if cache.kv_tail_k is not None:
                k_all = mx.concatenate([k_all, cache.kv_tail_k], axis=2)
                v_all = mx.concatenate([v_all, cache.kv_tail_v], axis=2)
            k_all = k_all.astype(q.dtype) if k_all.dtype != q.dtype else k_all
            v_all = v_all.astype(q.dtype) if v_all.dtype != q.dtype else v_all
            if custom_mask_4d is not None:
                out = self._safe_sdpa_custom_mask(q, k_all, v_all, attn.scale, custom_mask_4d, custom_mask_is_add)
            else:
                out = mx.fast.scaled_dot_product_attention(
                    q, k_all, v_all, scale=attn.scale, mask="causal" if S > 1 else None
                )
            out = out.transpose(0, 2, 1, 3).reshape(1, S, -1)
            return attn.o_proj(out * mx.sigmoid(gate))

        # Case B: Single-token decode (S == 1) with staggered double-buffered async NVMe L4 prefetch!
        if S == 1:
            was_unprimed = (cache._dec_k is None) or (custom_mask_4d is not None and cache._dec_pos is None)
            q_i_cached: Optional[mx.array] = None
            if (
                was_unprimed
                or cache._dec_age >= cache.refresh_interval
                or (kv_len - 1 - cache._dec_max_pos) > cache.hot_window
            ):
                cache._refresh_count += 1
                if (not was_unprimed) and (
                    cache._pending_prefetch is not None or getattr(cache, "_settled_prefetch", None) is not None
                ):
                    if getattr(cache, "_settled_prefetch", None) is not None:
                        recs, pf_u_blks, pf_n_blocks, _pf_offset, _pf_ms, pf_io = cache._settled_prefetch
                        cache._settled_prefetch = None
                        t_w0 = time.perf_counter()
                    else:
                        fut = cache._pending_prefetch
                        assert fut is not None
                        t_w0 = time.perf_counter()
                        try:
                            recs, pf_u_blks, pf_n_blocks, _pf_offset, _pf_ms, pf_io = fut.result()
                        finally:
                            if cache._pending_prefetch is fut:
                                cache._pending_prefetch = None
                    cache._absorb_prefetch_io(pf_io)
                    cache._async_prefetch_wait_ms += (time.perf_counter() - t_w0) * 1000.0
                    k_pg, v_pg = cache.dequant_kv_recs(recs)
                    pos_parts: list[np.ndarray] = []
                    if pf_u_blks.size > 0:
                        pos_parts.append((pf_u_blks[:, None] * r + np.arange(r, dtype=np.int32)[None, :]).reshape(-1))
                    # Stitch ALL tokens written between prefetched_n_blocks * r and kv_len (zero dropped tokens!)
                    n_missing = kv_len - pf_n_blocks * r
                    if n_missing > 0:
                        pos_parts.append(np.arange(pf_n_blocks * r, kv_len, dtype=np.int32))
                        if cache.hot_k is not None and n_missing <= int(cache.hot_k.shape[2]):
                            hk_tail = cache.hot_k[:, :, -n_missing:, :]
                            hv_tail = cache.hot_v[:, :, -n_missing:, :]
                            if hk_tail.dtype != k_pg.dtype:
                                hk_tail = hk_tail.astype(k_pg.dtype)
                                hv_tail = hv_tail.astype(v_pg.dtype)
                            k_pg = mx.concatenate([k_pg, hk_tail], axis=2)
                            v_pg = mx.concatenate([v_pg, hv_tail], axis=2)
                        else:
                            if cache.n_blocks > pf_n_blocks:
                                extra_blks = np.arange(pf_n_blocks, cache.n_blocks, dtype=np.int32)
                                ek, ev = cache.read_kv_blocks(extra_blks)
                                k_pg = mx.concatenate([k_pg, ek], axis=2)
                                v_pg = mx.concatenate([v_pg, ev], axis=2)
                            if cache.kv_tail_k is not None:
                                tk = cache.kv_tail_k.astype(k_pg.dtype) if cache.kv_tail_k.dtype != k_pg.dtype else cache.kv_tail_k
                                tv = cache.kv_tail_v.astype(v_pg.dtype) if cache.kv_tail_v.dtype != v_pg.dtype else cache.kv_tail_v
                                k_pg = mx.concatenate([k_pg, tk], axis=2)
                                v_pg = mx.concatenate([v_pg, tv], axis=2)
                    cache._dec_k = mx.contiguous(k_pg)
                    cache._dec_v = mx.contiguous(v_pg)
                    cache._dec_pos = (
                        np.concatenate(pos_parts, axis=0) if len(pos_parts) > 1 else (pos_parts[0] if pos_parts else np.empty((0,), dtype=np.int32))
                    )
                    cache._dec_max_pos = kv_len - 1
                    cache._dec_age = 0
                    cache._async_prefetch_hits += 1
                    k_att, v_att = cache._dec_k, cache._dec_v
                    k_att_pos = cache._dec_pos
                else:
                    cache._drain_prefetch()
                    q_i_cached = indexer.rope(indexer.q_layernorm(q_idx).transpose(0, 2, 1, 3), offset=offset).astype(mx.float32)
                    ids, best = self._score_indexer_streaming(indexer, q_i_cached, cache, offset, S=1)
                    # Filter valid picked blocks (best > -inf) + cross-block next_blks (top32+1) + recent local context
                    ids_np = np.array(ids[0, 0], dtype=np.int32)
                    best_np = np.array(best[0, 0], dtype=np.float32)
                    valid_mask = np.isfinite(best_np) & (ids_np >= 0) & (ids_np < cache.n_blocks)
                    picked_blks = ids_np[valid_mask]
                    loc_blks = np.arange(max(0, cache.n_blocks - 16), cache.n_blocks, dtype=np.int32)
                    if np.any(valid_mask):
                        v_sc = best_np[valid_mask]
                        k_n = min(32, int(v_sc.size))
                        top32 = picked_blks[np.argpartition(-v_sc, k_n - 1)[:k_n]] if k_n < int(v_sc.size) else picked_blks
                        next_blks = np.clip(top32 + 1, 0, cache.n_blocks - 1).astype(np.int32)
                        u_blks = np.unique(np.concatenate([picked_blks, next_blks, loc_blks])).astype(np.int32)
                    else:
                        u_blks = np.unique(np.concatenate([picked_blks, loc_blks])).astype(np.int32)
                    k_pg, v_pg = cache.read_kv_blocks(u_blks)
                    pos_parts_s: list[np.ndarray] = []
                    if u_blks.size > 0:
                        pos_parts_s.append((u_blks[:, None] * r + np.arange(r, dtype=np.int32)[None, :]).reshape(-1))
                    # Include any trailing partial block up to current token
                    if cache.kv_tail_k is not None:
                        tk = cache.kv_tail_k.astype(k_pg.dtype) if cache.kv_tail_k.dtype != k_pg.dtype else cache.kv_tail_k
                        tv = cache.kv_tail_v.astype(v_pg.dtype) if cache.kv_tail_v.dtype != v_pg.dtype else cache.kv_tail_v
                        k_pg = mx.concatenate([k_pg, tk], axis=2)
                        v_pg = mx.concatenate([v_pg, tv], axis=2)
                        t_len = int(cache.kv_tail_k.shape[2])
                        pos_parts_s.append(np.arange(kv_len - t_len, kv_len, dtype=np.int32))
                    cache._dec_k = mx.contiguous(k_pg)
                    cache._dec_v = mx.contiguous(v_pg)
                    cache._dec_pos = (
                        np.concatenate(pos_parts_s, axis=0) if len(pos_parts_s) > 1 else (pos_parts_s[0] if pos_parts_s else np.empty((0,), dtype=np.int32))
                    )
                    cache._dec_max_pos = kv_len - 1
                    # Forward-stagger (-refresh_phase): preserves fresh working set for >= refresh_interval tokens,
                    # then staggers refreshes across layers (<=1 layer/step) from token ri onward!
                    if was_unprimed and cache.refresh_phase > 0 and cache.refresh_interval > 1:
                        cache._dec_age = -(cache.refresh_phase % cache.refresh_interval)
                    else:
                        cache._dec_age = 0
                    k_att, v_att = cache._dec_k, cache._dec_v
                    k_att_pos = cache._dec_pos
            else:
                # Zero NVMe I/O! Attend to cached 2,048 L4 working-set tokens + newly generated tokens in hot window!
                n_new_since = kv_len - 1 - cache._dec_max_pos
                if n_new_since > 0 and cache.hot_k is not None:
                    k_att = mx.concatenate([cache._dec_k, cache.hot_k[:, :, -n_new_since:, :]], axis=2)
                    v_att = mx.concatenate([cache._dec_v, cache.hot_v[:, :, -n_new_since:, :]], axis=2)
                    if cache._dec_pos is not None:
                        k_att_pos = np.concatenate(
                            [cache._dec_pos, np.arange(cache._dec_max_pos + 1, kv_len, dtype=np.int32)],
                            axis=0,
                        )
                    else:
                        k_att_pos = None
                else:
                    k_att, v_att = cache._dec_k, cache._dec_v
                    k_att_pos = cache._dec_pos
            cache._dec_age += 1
            k_att = k_att.astype(q.dtype) if k_att.dtype != q.dtype else k_att
            v_att = v_att.astype(q.dtype) if v_att.dtype != q.dtype else v_att
            if custom_mask_4d is not None:
                assert k_att_pos is not None
                m_sel = mx.take(custom_mask_4d, mx.array(k_att_pos, dtype=mx.int32), axis=-1)
                out = self._safe_sdpa_custom_mask(q, k_att, v_att, attn.scale, m_sel, custom_mask_is_add)
            else:
                out = mx.fast.scaled_dot_product_attention(q, k_att, v_att, scale=attn.scale, mask=None)
            out = out.transpose(0, 2, 1, 3).reshape(1, 1, -1)
            res = attn.o_proj(out * mx.sigmoid(gate))
            # Submit 1-step-ahead background NVMe prefetch right before returning (ZERO mx.* on worker thread!)
            will_refresh_next = (
                cache._dec_age >= cache.refresh_interval
                or (kv_len - cache._dec_max_pos) > cache.hot_window
            )
            if (
                cache.async_prefetch
                and cache.refresh_interval > 1
                and will_refresh_next
                and cache._pending_prefetch is None
                and cache.n_blocks > 0
            ):
                if q_i_cached is None:
                    q_i_cached = indexer.rope(indexer.q_layernorm(q_idx).transpose(0, 2, 1, 3), offset=offset).astype(mx.float32)
                mx.eval(q_i_cached)
                q_i_np = np.array(q_i_cached[0, :, 0, :], dtype=np.float32, copy=True)
                sbox_tail_snap = cache._sbox_tail[: cache._sbox_tail_n].copy()
                if cache.exact_select:
                    cache.ensure_exact_index()
                k_top = min(indexer.block_topk, cache.n_blocks)
                inv_sq = 1.0 / math.sqrt(indexer.head_dim)
                pool = _get_async_prefetch_pool()
                cache._pending_prefetch = pool.submit(
                    cache._prefetch_decode_blocks_cpu,
                    q_i_np,
                    offset,
                    cache.n_blocks,
                    cache.n_sboxes,
                    sbox_tail_snap,
                    r,
                    k_top,
                    inv_sq,
                )
            return res

        # Case C: Chunked prefill / user prompt (S > 1, kv_len > token_budget):
        # Strictly causal per-query exact QSAIndexer selection with ZERO cross-token block eviction!
        # Whenever a large chunk's unique KV block union exceeds _tile_threshold (32,768 blocks),
        # tile S into independent query sub-tiles so EVERY query retains 100% of its own top-512 blocks
        # (guaranteed suffix-invariant: future tokens in the chunk NEVER affect earlier queries!).
        cache._drain_prefetch()
        cache._dec_k = None
        cache._dec_v = None
        cache._dec_pos = None
        q_i = indexer.rope(indexer.q_layernorm(q_idx).transpose(0, 2, 1, 3), offset=offset).astype(mx.float32)
        ids, best = self._score_indexer_streaming(indexer, q_i, cache, offset, S=S)
        n_complete = (offset + 1 + mx.arange(S, dtype=mx.int32)) // r

        ids_full = mx.concatenate([ids, n_complete[None, :, None]], axis=-1)  # (1, S, k_top + 1)
        picked = mx.concatenate([best > -mx.inf, mx.ones((1, S, 1), dtype=mx.bool_)], axis=-1)
        if S <= 256:
            mx.eval(ids_full, picked, best)
            best_np = np.array(best[0], dtype=np.float32)     # (S, k_top)
        else:
            mx.eval(ids_full, picked)
            best_np = None

        ids_np = np.array(ids_full[0], dtype=np.int32)    # (S, k_top + 1)
        pick_np = np.array(picked[0], dtype=np.bool_)     # (S, k_top + 1)
        n_blks_cur = int(cache.n_blocks)
        valid_complete = pick_np & (ids_np >= 0) & (ids_np < n_blks_cur)
        # O(N) L2-resident bitmap unique (100% bit-identical sorted ascending output to np.unique, ~15x faster!)
        if n_blks_cur > 0:
            seen_all = np.zeros(n_blks_cur, dtype=np.bool_)
            seen_all[ids_np[valid_complete]] = True
            u_blks_all = np.flatnonzero(seen_all).astype(np.int32)
        else:
            u_blks_all = np.empty((0,), dtype=np.int32)

        # Build decode priming set for prompt prefills (S <= 256) using ONLY token -1's exact top-512 blocks
        dec_prime_blks: Optional[np.ndarray] = None
        if S <= 256 and n_blks_cur > 0 and best_np is not None:
            last_ids = ids_np[-1][valid_complete[-1]]
            loc_blks = np.arange(max(0, n_blks_cur - 16), n_blks_cur, dtype=np.int32)
            row_sc = best_np[-1]
            row_id = ids_np[-1, : best_np.shape[1]]
            vr = np.isfinite(row_sc) & (row_id >= 0) & (row_id < n_blks_cur)
            if np.any(vr):
                top32 = row_id[vr][np.argsort(-row_sc[vr])[:32]]
                next_blks = np.clip(top32 + 1, 0, n_blks_cur - 1).astype(np.int32)
                dec_prime_blks = np.unique(np.concatenate([last_ids, next_blks, loc_blks])).astype(np.int32)
            else:
                dec_prime_blks = np.unique(np.concatenate([last_ids, loc_blks])).astype(np.int32)

        ar_mx = mx.arange(r, dtype=mx.int32)[None, None, :]

        def _eval_query_tile(
            t0: int,
            t1: int,
            extra_blks: Optional[np.ndarray] = None,
            preloaded: Optional[tuple[np.ndarray, np.ndarray]] = None,
            precomputed_u: Optional[np.ndarray] = None,
        ):
            ts_len = t1 - t0
            t_ids = ids_np[t0:t1]
            t_pick = pick_np[t0:t1]
            if precomputed_u is not None:
                u_t = precomputed_u
            elif n_blks_cur > 0:
                seen_t = np.zeros(n_blks_cur, dtype=np.bool_)
                seen_t[t_ids[valid_complete[t0:t1]]] = True
                if extra_blks is not None and extra_blks.size > 0:
                    seen_t[extra_blks] = True
                u_t = np.flatnonzero(seen_t).astype(np.int32)
            else:
                u_t = np.empty((0,), dtype=np.int32)
            if precomputed_u is not None and extra_blks is not None and extra_blks.size > 0:
                seen_e = np.zeros(n_blks_cur, dtype=np.bool_)
                seen_e[u_t] = True
                seen_e[extra_blks] = True
                u_t = np.flatnonzero(seen_e).astype(np.int32)
            if preloaded is not None:
                all_ids, all_recs = preloaded
                k_c, v_c = cache.dequant_kv_recs(all_recs[np.searchsorted(all_ids, u_t)])
            else:
                k_c, v_c = cache.read_kv_blocks(u_t)
            if cache.kv_tail_k is not None:
                k_c = mx.concatenate([k_c, cache.kv_tail_k], axis=2)
                v_c = mx.concatenate([v_c, cache.kv_tail_v], axis=2)
            c_len = int(k_c.shape[2])
            u_l = int(u_t.shape[0])
            if c_len == 0:
                o_empty = mx.zeros((1, attn.n_heads, ts_len, attn.head_dim), dtype=q.dtype)
                return o_empty, u_t, k_c, v_c, c_len, u_l
            # O(N) direct LUT remap (100% bit-identical to np.searchsorted for all valid block IDs, ~10x faster!)
            if n_blks_cur > 0:
                lut = np.zeros(n_blks_cur, dtype=np.int32)
                if u_l > 0:
                    lut[u_t] = np.arange(u_l, dtype=np.int32)
                pos_u = lut[np.clip(t_ids, 0, n_blks_cur - 1)]
            else:
                pos_u = np.zeros_like(t_ids, dtype=np.int32)
            loc_b = np.where(t_ids == n_blks_cur, u_l, pos_u).astype(np.int32)
            # Build token-level gather indices & causal validity mask directly on Metal GPU (4x less CPU->GPU traffic!)
            k_cols = int(t_ids.shape[1])
            t_ids_mx = mx.array(t_ids)
            loc_b_mx = mx.array(loc_b)
            t_pick_mx = mx.array(t_pick)
            g_tok_mx = (t_ids_mx[:, :, None] * r + ar_mx).reshape(ts_len, -1)
            l_tok_mx = (loc_b_mx[:, :, None] * r + ar_mx).reshape(ts_len, -1)
            qp_mx = mx.arange(offset + t0, offset + t1, dtype=mx.int32)[:, None]
            v_tok_mx = (
                mx.broadcast_to(t_pick_mx[:, :, None], (ts_len, k_cols, r)).reshape(ts_len, -1)
                & (g_tok_mx <= qp_mx)
                & (l_tok_mx < c_len)
            )
            l_safe_mx = mx.where(v_tok_mx, mx.clip(l_tok_mx, 0, max(0, c_len - 1)), 0)
            extra_m: Optional[mx.array] = None
            if custom_mask_4d is not None:
                hm_c = int(custom_mask_4d.shape[1])
                sm_c = int(custom_mask_4d.shape[2])
                if sm_c == S:
                    m_tile = custom_mask_4d[:, :, t0:t1, :]
                else:
                    m_tile = mx.broadcast_to(custom_mask_4d, (1, hm_c, ts_len, kv_len))
                g_safe = mx.clip(g_tok_mx, 0, kv_len - 1)
                g_idx = mx.broadcast_to(g_safe[None, None, :, :], (1, hm_c, ts_len, int(g_tok_mx.shape[1])))
                extra_m = mx.take_along_axis(m_tile, g_idx, axis=-1)
            o_tile = self._run_sparse_attention_safe(
                attn,
                q[:, :, t0:t1, :],
                k_c,
                v_c,
                l_safe_mx[None],
                v_tok_mx[None],
                extra_mask=extra_m,
                extra_is_additive=custom_mask_is_add,
            )
            return o_tile, u_t, k_c, v_c, c_len, u_l

        if S > self._tile_size and u_blks_all.size > self._tile_threshold:
            # Read full exact union ONCE from NVMe into a single preallocated int8 buffer,
            # then dequantize + attend in causal sub-tiles and release immediately
            # to prevent variable-sized Metal buffer cache fragmentation at deep contexts!
            all_fetch = u_blks_all
            if dec_prime_blks is not None and dec_prime_blks.size > 0:
                all_fetch = np.unique(np.concatenate([u_blks_all, dec_prime_blks])).astype(np.int32)
            recs_all = cache.read_kv_blocks_raw(all_fetch)
            preloaded = (all_fetch, recs_all)
            tile_sz = self._tile_size
            tile_outs: list[mx.array] = []
            last_tile_pack = None
            for t0 in range(0, S, tile_sz):
                t1 = min(t0 + tile_sz, S)
                ex = dec_prime_blks if (t1 == S and dec_prime_blks is not None) else None
                ot, u_t, k_c, v_c, c_len, u_l = _eval_query_tile(t0, t1, extra_blks=ex, preloaded=preloaded)
                mx.eval(ot)
                tile_outs.append(ot)
                if t1 == S:
                    last_tile_pack = (u_t, k_c, v_c, c_len, u_l)
                else:
                    del k_c, v_c
            del preloaded, recs_all
            out = mx.concatenate(tile_outs, axis=2)
            assert last_tile_pack is not None
            u_blks, k_cmp, v_cmp, cmp_len, u_len = last_tile_pack
        else:
            out, u_blks, k_cmp, v_cmp, cmp_len, u_len = _eval_query_tile(
                0, S, extra_blks=dec_prime_blks, precomputed_u=u_blks_all
            )

        # Prime the S==1 decode working set with token -1's EXACT top-512 blocks (zero cross-token dilution!)
        if S <= 256 and cmp_len > 0 and dec_prime_blks is not None and dec_prime_blks.size > 0:
            q_loc_b = np.searchsorted(u_blks, dec_prime_blks)
            q_loc_t = (q_loc_b[:, None] * r + np.arange(r, dtype=np.int32)[None, :]).reshape(-1)
            q_loc_t = q_loc_t[q_loc_t < u_len * r]
            if cache.kv_tail_k is not None:
                tail_t = np.arange(u_len * r, cmp_len, dtype=np.int32)
                q_loc_t = np.concatenate([q_loc_t, tail_t])
            u_loc_np = np.unique(q_loc_t).astype(np.int32)
            u_loc = mx.array(u_loc_np)
            k_dec = mx.contiguous(mx.take(k_cmp, u_loc, axis=2))
            v_dec = mx.contiguous(mx.take(v_cmp, u_loc, axis=2))
            mx.eval(k_dec, v_dec)
            cache._dec_k = k_dec
            cache._dec_v = v_dec
            # Compute exact global token positions matching u_loc_np for custom-mask decode parity
            blk_pos_all = (u_blks[:, None] * r + np.arange(r, dtype=np.int32)[None, :]).reshape(-1)
            if cache.kv_tail_k is not None:
                t_len = int(cache.kv_tail_k.shape[2])
                all_pos = np.concatenate([blk_pos_all, np.arange(kv_len - t_len, kv_len, dtype=np.int32)], axis=0)
            else:
                all_pos = blk_pos_all
            cache._dec_pos = all_pos[u_loc_np]
            cache._dec_max_pos = kv_len - 1
            # Forward-stagger (-refresh_phase): EVERY layer retains exact prompt-primed blocks for >= ri tokens
            # (zero premature eviction during short or multi-hop answers!), then staggers <=1 layer/step forever!
            if cache.refresh_phase > 0 and cache.refresh_interval > 1:
                cache._dec_age = -(cache.refresh_phase % cache.refresh_interval)
            else:
                cache._dec_age = 0

        out = out.transpose(0, 2, 1, 3).reshape(1, S, -1)
        res = attn.o_proj(out * mx.sigmoid(gate))
        if S > 256 and u_blks_all.size > 4096:
            self._large_chunk_calls += 1
            if self._large_chunk_calls % 4 == 0:
                mx.eval(res)
                mx.clear_cache()
        return res


def register_qwen4_mlx() -> bool:
    """Register qwen4_moe / qwen4_moe_text -> qwen4_exp in mlx_lm MODEL_REMAPPING if available."""
    try:
        from mlx_lm.models import MODEL_REMAPPING
    except ImportError:
        return False

    MODEL_REMAPPING.setdefault("qwen4_moe", "qwen4_exp")
    MODEL_REMAPPING.setdefault("qwen4_moe_text", "qwen4_exp")
    return True


def patch_qwen4_with_horizonkv(model: nn.Module) -> int:
    """Wrap all full_attention layers of a loaded Qwen4Exp model with HorizonQwen4Attention (zero weight copy)."""
    patched = 0
    for layer in model.layers:
        if getattr(layer, "layer_type", None) == "full_attention":
            if not isinstance(layer.self_attn, HorizonQwen4Attention):
                layer.self_attn = HorizonQwen4Attention(layer.self_attn)
            patched += 1
    return patched


def make_qwen4_horizonkv_cache(
    model: nn.Module,
    disk_dir: Optional[Path] = None,
    hot_window: int = 512,
    refresh_interval: int = 16,
    async_prefetch: bool = True,
    encrypt_l4: bool = False,
    encryption_key: Optional[bytes | bytearray | memoryview | str] = None,
    exact_select: bool = False,
) -> list[Any]:
    """Create a complete Qwen4 cache list: ArraysCache on linear layers, HorizonQwen4LayerCache on full_attention."""
    from mlx_lm.models.cache import ArraysCache

    caches = []
    args = model.args.text
    n_full = sum(1 for layer in model.layers if layer.layer_type == "full_attention")
    sc: Optional[Any] = None
    if encrypt_l4 or encryption_key is not None:
        from horizonkv.crypto import L4SessionCipher

        sc = L4SessionCipher(master_key=encryption_key)
    full_j = 0
    try:
        for li, layer in enumerate(model.layers):
            if layer.layer_type == "full_attention":
                dp = (Path(disk_dir) / f"L{li:02d}") if disk_dir is not None else None
                phase_j = (full_j * max(1, int(refresh_interval))) // max(1, n_full)
                flush_j = full_j
                full_j += 1
                caches.append(
                    HorizonQwen4LayerCache(
                        n_kv_heads=args.num_key_value_heads,
                        head_dim=args.head_dim,
                        idx_dim=args.indexer_head_dim,
                        compress_ratio=args.indexer_compress_ratio,
                        disk_path=dp,
                        hot_window=hot_window,
                        refresh_interval=refresh_interval,
                        refresh_phase=phase_j,
                        flush_phase=flush_j,
                        async_prefetch=async_prefetch,
                        _session_cipher=sc,
                        _layer_cipher=sc.for_layer(li) if sc is not None else None,
                        exact_select=exact_select,
                    )
                )
            else:
                caches.append(ArraysCache(2 if layer.ple is None else 4))
    except Exception:
        close_qwen4_cache(caches)
        raise
    finally:
        if sc is not None:
            sc.release()
    return caches


def snapshot_qwen4_cache(caches: list[Any]) -> list[Any]:
    """Lightweight fork of Qwen4 linear+HorizonKV caches for probing multiple questions on 1 prefill."""
    from mlx_lm.models.cache import ArraysCache

    out = []
    for c in caches:
        if isinstance(c, HorizonQwen4LayerCache):
            out.append(c.snapshot())
        elif isinstance(c, ArraysCache):
            nc = ArraysCache(len(c.cache))
            nc.cache = [mx.contiguous(x) if x is not None else None for x in c.cache]
            if hasattr(c, "lengths") and c.lengths is not None:
                nc.lengths = mx.contiguous(c.lengths)
            if hasattr(c, "left_padding") and c.left_padding is not None:
                nc.left_padding = mx.contiguous(c.left_padding)
            out.append(nc)
        else:
            out.append(copy.deepcopy(c))
    return out


def qwen4_cache_stats(caches: list[Any]) -> dict[str, Any]:
    """Honest byte & async prefetch telemetry breakdown of Qwen4 + HorizonKV state."""
    hot_gpu = 0
    ws_gpu = 0
    lin_gpu = 0
    l4_host = 0
    l4_disk = 0
    refresh_count = 0
    async_prefetch_hits = 0
    async_prefetch_wait_ms = 0.0
    l4_kv_read_bytes = 0
    l4_idx_read_bytes = 0
    l4_sbox_read_bytes = 0
    l4_write_bytes = 0
    l4_read_ops = 0
    l4_write_ops = 0
    for c in caches:
        if isinstance(c, HorizonQwen4LayerCache):
            hot_gpu += c.hot_kv_bytes()
            ws_gpu += c.working_set_bytes()
            l4_host += c.host_bytes()
            l4_disk += c.disk_bytes()
            refresh_count += int(c._refresh_count)
            async_prefetch_hits += int(c._async_prefetch_hits)
            async_prefetch_wait_ms += float(c._async_prefetch_wait_ms)
            l4_kv_read_bytes += int(c._io_kv_read_bytes)
            l4_idx_read_bytes += int(c._io_idx_read_bytes)
            l4_sbox_read_bytes += int(c._io_sbox_read_bytes)
            l4_write_bytes += int(c._io_write_bytes)
            l4_read_ops += int(c._io_read_ops)
            l4_write_ops += int(c._io_write_ops)
        elif hasattr(c, "nbytes"):
            lin_gpu += int(c.nbytes)
        elif hasattr(c, "cache"):
            for x in c.cache:
                if hasattr(x, "nbytes"):
                    lin_gpu += int(x.nbytes)
    full_gpu = hot_gpu + ws_gpu
    l4_read_bytes = l4_kv_read_bytes + l4_idx_read_bytes + l4_sbox_read_bytes
    return {
        "hot_attn_gpu_kv_mib": round(hot_gpu / (1024**2), 2),
        "decode_kv_mib": round(ws_gpu / (1024**2), 2),
        "working_set_gpu_kv_mib": round(ws_gpu / (1024**2), 2),
        "full_attn_gpu_kv_mib": round(full_gpu / (1024**2), 2),
        "linear_ssm_gpu_mib": round(lin_gpu / (1024**2), 2),
        "total_gpu_state_mib": round((full_gpu + lin_gpu) / (1024**2), 2),
        "l4_host_mib": round(l4_host / (1024**2), 4),
        "l4_nvme_mib": round(l4_disk / (1024**2), 2),
        "encrypt_l4": any(c.encrypt_l4 for c in caches if isinstance(c, HorizonQwen4LayerCache)),
        "refresh_count": refresh_count,
        "async_prefetch_hits": async_prefetch_hits,
        "async_prefetch_wait_ms": round(async_prefetch_wait_ms, 3),
        "l4_read_bytes": l4_read_bytes,
        "l4_kv_read_bytes": l4_kv_read_bytes,
        "l4_idx_read_bytes": l4_idx_read_bytes,
        "l4_sbox_read_bytes": l4_sbox_read_bytes,
        "l4_write_bytes": l4_write_bytes,
        "l4_read_ops": l4_read_ops,
        "l4_write_ops": l4_write_ops,
    }


def _canonical_qwen4_manifest_bytes(payload: dict[str, Any]) -> bytes:
    clean = dict(payload)
    enc = clean.get("encryption")
    if isinstance(enc, dict):
        enc_c = dict(enc)
        enc_c.pop("manifest_mac_hex", None)
        clean["encryption"] = enc_c
    return json.dumps(clean, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _write_reencrypted_qwen4_file(
    src_fd: int,
    dst_path: Path,
    *,
    kind: str,
    base_n: int,
    plain_rec_bytes: int,
    src_cipher: Optional[Any],
    dst_cipher: Any,
    delta_fd: int = -1,
    delta_n: int = 0,
    delta_cipher: Optional[Any] = None,
    overlay_plain: Optional[bytes] = None,
) -> None:
    """Atomically re-encrypt base_n records from src_fd + delta_n from delta_fd (+ optional overlay) into dst_path."""
    tmp_path = dst_path.with_name(f".{dst_path.name}.tmp_{uuid.uuid4().hex[:8]}")
    dfd = os.open(str(tmp_path), os.O_CREAT | os.O_RDWR | os.O_TRUNC, 0o600)
    src_rec_sz = src_cipher.disk_record_bytes(plain_rec_bytes) if src_cipher is not None else plain_rec_bytes
    delta_rec_sz = delta_cipher.disk_record_bytes(plain_rec_bytes) if delta_cipher is not None else plain_rec_bytes
    dst_rec_sz = dst_cipher.disk_record_bytes(plain_rec_bytes)
    try:
        _enable_nocache(dfd)
        sub = 2048
        if base_n > 0 and src_fd >= 0:
            for i0 in range(0, base_n, sub):
                i1 = min(i0 + sub, base_n)
                cnt = i1 - i0
                raw = _pread_all(src_fd, cnt * src_rec_sz, i0 * src_rec_sz)
                _drop_page_cache(src_fd, i0 * src_rec_sz, cnt * src_rec_sz)
                if src_cipher is not None:
                    raw = src_cipher.decrypt_records(kind, i0, raw, plain_rec_bytes)
                enc = dst_cipher.encrypt_records(kind, i0, raw, plain_rec_bytes)
                _pwrite_all(dfd, enc, i0 * dst_rec_sz)
                _drop_page_cache(dfd, i0 * dst_rec_sz, len(enc), sync=True)
        written = base_n
        if delta_n > 0 and delta_fd >= 0:
            for d0 in range(0, delta_n, sub):
                d1 = min(d0 + sub, delta_n)
                cnt = d1 - d0
                raw = _pread_all(delta_fd, cnt * delta_rec_sz, d0 * delta_rec_sz)
                _drop_page_cache(delta_fd, d0 * delta_rec_sz, cnt * delta_rec_sz)
                if delta_cipher is not None:
                    raw = delta_cipher.decrypt_records(kind, d0, raw, plain_rec_bytes)
                enc = dst_cipher.encrypt_records(kind, written + d0, raw, plain_rec_bytes)
                _pwrite_all(dfd, enc, (written + d0) * dst_rec_sz)
                _drop_page_cache(dfd, (written + d0) * dst_rec_sz, len(enc), sync=True)
            written += delta_n
        if overlay_plain is not None and len(overlay_plain) > 0:
            enc_ov = dst_cipher.encrypt_records(kind, written, overlay_plain, plain_rec_bytes)
            _pwrite_all(dfd, enc_ov, written * dst_rec_sz)
            _drop_page_cache(dfd, written * dst_rec_sz, len(enc_ov), sync=True)
        os.fsync(dfd)
        _drop_page_cache(dfd, 0, 0)
    except Exception:
        os.close(dfd)
        tmp_path.unlink(missing_ok=True)
        raise
    os.close(dfd)
    os.replace(str(tmp_path), str(dst_path))


def save_qwen4_session(
    caches: list[Any],
    session_dir: Path,
    model_id: str = "",
    *,
    model_fingerprint: Optional[str | dict[str, Any]] = None,
    encryption_key: Optional[bytes | bytearray | memoryview | str] = None,
) -> Path:
    """Persist a self-contained, immutable Qwen4 + HorizonKV NVMe L4 session with lossless bf16 bits.

    When replacing an existing session (`meta.json` already exists), stages the full new generation
    inside an immutable `gen_<id>/` subdirectory before atomically flipping `meta.json`, so an
    interrupted save can never mix cold blocks and hot state across two generations.
    """
    sdir = Path(session_dir)
    sdir.mkdir(parents=True, exist_ok=True)
    full_caches = [c for c in caches if isinstance(c, HorizonQwen4LayerCache)]
    if len(full_caches) > 1:
        offsets = {int(c.offset) for c in full_caches}
        if len(offsets) > 1:
            raise ValueError(
                f"Refusing to save Qwen4 session with skewed full-attention layer offsets: {sorted(offsets)}"
            )
    any_enc = any(c.encrypt_l4 for c in full_caches)

    save_cipher: Optional[Any] = None
    owns_save_cipher = False
    if encryption_key is not None:
        from horizonkv.crypto import L4SessionCipher

        save_cipher = L4SessionCipher(master_key=encryption_key, ephemeral=False)
        owns_save_cipher = True
    elif any_enc:
        first_sc = next((c._session_cipher for c in full_caches if c._session_cipher is not None), None)
        if first_sc is None:
            raise RuntimeError("Encrypted Qwen4 L4 cache has already been closed / crypto-shredded.")
        save_cipher = first_sc.spawn_resalted()
        owns_save_cipher = True

    meta_path = sdir / "meta.json"
    is_replacement = meta_path.exists()
    prev_root_files: list[str] = []
    if is_replacement:
        try:
            prev_meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if isinstance(prev_meta, dict):
                sf = prev_meta.get("state_file")
                if isinstance(sf, str) and sf and not sf.startswith("gen_"):
                    prev_root_files.append(sf)
                for plm in prev_meta.get("layers", []):
                    if isinstance(plm, dict):
                        rp = plm.get("rel_disk_prefix")
                        if isinstance(rp, str) and rp and not rp.startswith("gen_"):
                            prev_root_files.extend([f"{rp}.kv", f"{rp}.idx", f"{rp}.sbox"])
        except Exception:
            prev_root_files = []
    gen_rel = f"gen_{uuid.uuid4().hex[:8]}" if is_replacement else ""
    target_dir = (sdir / gen_rel) if gen_rel else sdir
    if gen_rel:
        target_dir.mkdir(parents=True, exist_ok=True)

    inplace_caches: list[HorizonQwen4LayerCache] = []
    keep_rel_paths: list[str] = []
    committed = False
    try:
        arrays: dict[str, np.ndarray] = {}
        layers_meta: list[dict[str, Any]] = []
        full_attn_specs: list[dict[str, Any]] = []

        for li, c in enumerate(caches):
            if isinstance(c, HorizonQwen4LayerCache):
                c._wait_prefetch_preserve()
                if not c.is_disk:
                    raise ValueError("save_qwen4_session requires disk-backed HorizonQwen4LayerCache (disk_dir != None)")
                rel_prefix = f"{gen_rel}/L{li:02d}" if gen_rel else f"L{li:02d}"
                keep_rel_paths.extend([f"{rel_prefix}.kv", f"{rel_prefix}.idx", f"{rel_prefix}.sbox"])
                dst_base = sdir / rel_prefix
                kv_dst = Path(f"{dst_base}.kv")
                idx_dst = Path(f"{dst_base}.idx")
                sbox_dst = Path(f"{dst_base}.sbox")
                base_n = c._base_n_blocks if c._readonly_base else c.n_blocks
                ov_n = c.n_blocks - base_n
                has_disk_delta = c._readonly_base and c._delta_kv_fd >= 0
                ov_kv_b = c._ov_kv[:ov_n].tobytes() if ((not has_disk_delta) and ov_n > 0 and c._ov_kv is not None) else None
                ov_idx_b = c._ov_idx[:ov_n].tobytes() if ((not has_disk_delta) and ov_n > 0 and c._ov_idx is not None) else None
                base_sb = c._base_n_sboxes if c._readonly_base else c.n_sboxes
                ov_sb = c.n_sboxes - base_sb
                has_sbox_delta = c._readonly_base and c._delta_sbox_fd >= 0
                ov_sb_b = c._ov_sbox[:ov_sb].tobytes() if ((not has_sbox_delta) and ov_sb > 0 and c._ov_sbox is not None) else None

                if save_cipher is not None:
                    dst_lc = save_cipher.for_layer(li)
                    _write_reencrypted_qwen4_file(
                        c._kv_fd, kv_dst, kind="kv", base_n=base_n, plain_rec_bytes=c._kv_bytes,
                        src_cipher=c._layer_cipher, dst_cipher=dst_lc,
                        delta_fd=c._delta_kv_fd if has_disk_delta else -1,
                        delta_n=ov_n if has_disk_delta else 0,
                        delta_cipher=c._delta_layer_cipher if has_disk_delta else None,
                        overlay_plain=ov_kv_b,
                    )
                    # Write complete 64-block (16 KiB) encrypted .idx Super-Box pages (<64 tail lives in state.npz.enc)
                    tmp_idx = idx_dst.with_name(f".{idx_dst.name}.tmp_{uuid.uuid4().hex[:8]}")
                    dfd_i = os.open(str(tmp_idx), os.O_CREAT | os.O_RDWR | os.O_TRUNC, 0o600)
                    dst_page_sz = dst_lc.disk_record_bytes(c._idx_page_plain_bytes)
                    SB = c.sbox_size
                    try:
                        _enable_nocache(dfd_i)
                        for sb0 in range(0, c.n_sboxes, 32):
                            sb1 = min(sb0 + 32, c.n_sboxes)
                            recs_i = c.read_idx_range(sb0 * SB, sb1 * SB, _io_acc=[0, 0, 0, 0])
                            enc_i = dst_lc.encrypt_records("idx_page", sb0, recs_i.tobytes(), c._idx_page_plain_bytes)
                            _pwrite_all(dfd_i, enc_i, sb0 * dst_page_sz)
                            _drop_page_cache(dfd_i, sb0 * dst_page_sz, len(enc_i), sync=True)
                        os.fsync(dfd_i)
                        _drop_page_cache(dfd_i, 0, 0)
                    except Exception:
                        os.close(dfd_i)
                        tmp_idx.unlink(missing_ok=True)
                        raise
                    os.close(dfd_i)
                    os.replace(str(tmp_idx), str(idx_dst))
                    _write_reencrypted_qwen4_file(
                        c._sbox_fd, sbox_dst, kind="sbox", base_n=base_sb if c._sbox_fd >= 0 else 0,
                        plain_rec_bytes=c._sbox_bytes, src_cipher=c._layer_cipher, dst_cipher=dst_lc,
                        delta_fd=c._delta_sbox_fd if has_sbox_delta else -1,
                        delta_n=ov_sb if has_sbox_delta else 0,
                        delta_cipher=c._delta_layer_cipher if has_sbox_delta else None,
                        overlay_plain=ov_sb_b,
                    )
                    crypto_state: Optional[dict[str, Any]] = dst_lc.export_state()
                else:
                    _copy_concat_fd_prefixes(
                        c._kv_fd, base_n * c._kv_bytes,
                        c._delta_kv_fd if has_disk_delta else -1,
                        (ov_n * c._kv_bytes) if has_disk_delta else 0,
                        kv_dst,
                        overlay=ov_kv_b,
                    )
                    _copy_concat_fd_prefixes(
                        c._idx_fd, base_n * c._idx_bytes,
                        c._delta_idx_fd if has_disk_delta else -1,
                        (ov_n * c._idx_bytes) if has_disk_delta else 0,
                        idx_dst,
                        overlay=ov_idx_b,
                    )
                    sbox_base_bytes = (base_sb * c._sbox_bytes) if (c._sbox_fd >= 0 and base_sb > 0) else 0
                    _copy_concat_fd_prefixes(
                        c._sbox_fd, sbox_base_bytes,
                        c._delta_sbox_fd if has_sbox_delta else -1,
                        (ov_sb * c._sbox_bytes) if has_sbox_delta else 0,
                        sbox_dst,
                        overlay=ov_sb_b,
                    )
                    crypto_state = None
                # Track in-place saves so we freeze the live handle O_RDONLY right after meta.json commits!
                try:
                    if c._kv_file is not None and c._kv_file.resolve() == kv_dst.resolve():
                        c._unlink_on_close = False
                        inplace_caches.append(c)
                except Exception:
                    pass
                meta_l: dict[str, Any] = {
                    "type": "hkv_full_attn",
                    "layer_idx": li,
                    "offset": int(c.offset),
                    "n_blocks": int(c.n_blocks),
                    "n_sboxes": int(c.n_sboxes),
                    "sbox_size": int(c.sbox_size),
                    "sbox_tail_n": int(c._sbox_tail_n),
                    "hot_start": int(c.hot_start),
                    "n_kv_heads": int(c.n_kv_heads),
                    "head_dim": int(c.head_dim),
                    "idx_dim": int(c.idx_dim),
                    "compress_ratio": int(c.r),
                    "hot_window": int(c.hot_window),
                    "refresh_interval": int(c.refresh_interval),
                    "refresh_phase": int(c.refresh_phase),
                    "flush_phase": int(c.flush_phase),
                    "async_prefetch": bool(c.async_prefetch),
                    "dtype": str(c.dtype),
                    "dec_max_pos": int(c._dec_max_pos),
                    "dec_age": int(c._dec_age),
                    "rel_disk_prefix": rel_prefix,
                }
                if crypto_state is not None:
                    meta_l["crypto_state"] = crypto_state
                full_attn_specs.append(
                    {
                        "layer_idx": li,
                        "n_kv_heads": int(c.n_kv_heads),
                        "head_dim": int(c.head_dim),
                        "idx_dim": int(c.idx_dim),
                        "r": int(c.r),
                    }
                )
                if c._sbox_tail_n > 0:
                    arrays[f"L{li:02d}_sbox_tail"] = c._sbox_tail[: c._sbox_tail_n].copy()
                if c._dec_pos is not None:
                    arrays[f"L{li:02d}__dec_pos"] = c._dec_pos.astype(np.int32, copy=True)
                    meta_l["has__dec_pos"] = True
                for attr in ("hot_k", "hot_v", "kv_tail_k", "kv_tail_v", "idx_tail", "_dec_k", "_dec_v"):
                    arr = getattr(c, attr)
                    if arr is not None:
                        np_arr, dt_s = _mx_to_lossless_np(arr)
                        arrays[f"L{li:02d}_{attr}"] = np_arr
                        meta_l[f"has_{attr}"] = True
                        meta_l[f"dtype_{attr}"] = dt_s
                layers_meta.append(meta_l)
            elif hasattr(c, "cache"):
                meta_l = {"type": "linear_arrays", "layer_idx": li, "n_slots": len(c.cache)}
                for si, x in enumerate(c.cache):
                    if x is not None:
                        np_arr, dt_s = _mx_to_lossless_np(x)
                        arrays[f"L{li:02d}_s{si}"] = np_arr
                        meta_l[f"slot_{si}_dtype"] = dt_s
                layers_meta.append(meta_l)
            else:
                layers_meta.append({"type": "other", "layer_idx": li})

        state_save_id: Optional[str] = None
        state_sha256: Optional[str] = None
        if save_cipher is not None:
            state_file = f"{gen_rel}/state.npz.enc" if gen_rel else "state.npz.enc"
            buf = io.BytesIO()
            np.savez(buf, **arrays)
            state_save_id = os.urandom(16).hex()
            enc_blob = save_cipher.encrypt_blob(
                "state_npz", buf.getvalue(), context=state_save_id.encode("ascii")
            )
            state_sha256 = hashlib.sha256(enc_blob).hexdigest()
            state_dst = sdir / state_file
            tmp_npz = state_dst.with_name(f".state.tmp_{uuid.uuid4().hex[:8]}.npz.enc")
            try:
                fd_s = os.open(str(tmp_npz), os.O_CREAT | os.O_WRONLY | os.O_TRUNC, 0o600)
                try:
                    mv_s = memoryview(enc_blob)
                    w_s = 0
                    while w_s < len(mv_s):
                        nw = os.write(fd_s, mv_s[w_s:])
                        if nw <= 0:
                            raise OSError(f"Short write to {tmp_npz}")
                        w_s += nw
                    os.fsync(fd_s)
                finally:
                    os.close(fd_s)
                os.replace(str(tmp_npz), str(state_dst))
            except Exception:
                tmp_npz.unlink(missing_ok=True)
                raise
        else:
            state_file = f"{gen_rel}/state.npz" if gen_rel else "state.npz"
            state_dst = sdir / state_file
            tmp_npz = state_dst.with_name(f".state.tmp_{uuid.uuid4().hex[:8]}.npz")
            try:
                with open(tmp_npz, "wb") as f:
                    np.savez(f, **arrays)
                    f.flush()
                    os.fsync(f.fileno())
                os.replace(str(tmp_npz), str(state_dst))
            except Exception:
                tmp_npz.unlink(missing_ok=True)
                raise

        if gen_rel:
            _fsync_dir(target_dir)

        payload: dict[str, Any] = {
            "version": 2,
            "format": "horizonkv_qwen4_session",
            "model_id": model_id,
            "state_file": state_file,
            "fingerprint": {
                "num_layers": len(caches),
                "full_attn_layers": full_attn_specs,
            },
            "layers": layers_meta,
        }
        if model_fingerprint is not None:
            from horizonkv.handoff import normalize_model_fingerprint

            norm_fp = normalize_model_fingerprint(model_fingerprint)
            payload["model_fingerprint"] = norm_fp
            payload["model_hash"] = norm_fp["sha256"]
        if state_save_id is not None:
            payload["state_save_id"] = state_save_id
        if state_sha256 is not None:
            payload["state_sha256"] = state_sha256
        if save_cipher is not None:
            enc_meta = save_cipher.make_metadata()
            payload["encryption"] = enc_meta
            enc_meta["manifest_mac_hex"] = save_cipher.sign_manifest(
                _canonical_qwen4_manifest_bytes(payload)
            )
        tmp_meta = sdir / f".meta.tmp_{uuid.uuid4().hex[:8]}.json"
        try:
            with open(tmp_meta, "w") as f:
                json.dump(payload, f, indent=2)
                f.flush()
                os.fsync(f.fileno())
            os.replace(str(tmp_meta), str(sdir / "meta.json"))
        except Exception:
            tmp_meta.unlink(missing_ok=True)
            raise
        committed = True
        _fsync_dir(sdir)
        if inplace_caches:
            inplace_pin = SessionGenerationPin(sdir, gen_rel)
            for c in inplace_caches:
                c._freeze_inplace_readonly()
                if getattr(c, "_gen_pin", None) is None:
                    c._gen_pin = inplace_pin.retain()
            inplace_pin.release()
        keep_rel_paths.append(state_file)
        reclaim_superseded_generations(
            sdir,
            active_gen=gen_rel,
            prev_root_files=prev_root_files,
            keep_rel_paths=keep_rel_paths,
        )
        return sdir
    except Exception:
        if gen_rel and not committed:
            shutil.rmtree(target_dir, ignore_errors=True)
        raise
    finally:
        if owns_save_cipher and save_cipher is not None:
            save_cipher.release()


def _resolve_qwen4_session_relpath(sdir: Path, rel_path: str) -> Path:
    """Resolve `rel_path` strictly inside `sdir` (blocks path traversal & external symlinks)."""
    if not isinstance(rel_path, str) or not rel_path:
        raise ValueError(f"Invalid empty session relative path: {rel_path!r}")
    p_rel = Path(rel_path)
    if p_rel.is_absolute():
        raise ValueError(f"Refusing absolute path in session manifest: {rel_path!r}")
    root = sdir.resolve()
    target = (root / p_rel).resolve()
    try:
        target.relative_to(root)
    except ValueError as exc:
        raise ValueError(f"Session manifest path escapes session directory: {rel_path!r}") from exc
    return target


def load_qwen4_session(
    session_dir: Path,
    refresh_interval: Optional[int] = None,
    expected_model_id: Optional[str] = None,
    async_prefetch: Optional[bool] = None,
    *,
    expected_model_fingerprint: Optional[str | dict[str, Any]] = None,
    encryption_key: Optional[bytes | bytearray | memoryview | str] = None,
    require_encryption: bool = False,
) -> list[Any]:
    """Re-open a self-contained persisted Qwen4 + HorizonKV NVMe L4 session immutably (O_RDONLY + overlay)."""
    from mlx_lm.models.cache import ArraysCache

    sdir = Path(session_dir)
    meta = json.loads((sdir / "meta.json").read_text())
    v = meta.get("version")
    if type(v) is not int or v not in (1, 2):
        raise ValueError(
            f"Unsupported Qwen4 session format version={v!r} (expected 2) in {sdir}"
        )
    if "format_version" in meta:
        fv = meta["format_version"]
        if type(fv) is not int or fv not in (1, 2):
            raise ValueError(
                f"Unsupported Qwen4 session format_version={fv!r} (expected 2) in {sdir}"
            )
    if meta.get("format") not in (None, "horizonkv_qwen4_session"):
        raise ValueError(
            f"Unsupported Qwen4 session format={meta.get('format')!r} in {sdir}"
        )
    from horizonkv.handoff import require_session_model_fingerprint

    require_session_model_fingerprint(meta, sdir, expected_model_fingerprint)
    enc_meta = meta.get("encryption")
    sc: Optional[Any] = None
    if enc_meta is not None:
        from horizonkv.crypto import L4IntegrityError, L4SessionCipher

        if encryption_key is None:
            raise L4IntegrityError(
                f"Qwen4 session in {sdir} is AES-256-GCM encrypted; pass `encryption_key=...` to load_qwen4_session()."
            )
        sc = L4SessionCipher.from_metadata(enc_meta, encryption_key)
    elif encryption_key is not None or require_encryption:
        from horizonkv.crypto import L4IntegrityError

        raise L4IntegrityError(
            f"Qwen4 session in {sdir} is unencrypted; refusing downgrade "
            "(encryption_key supplied or require_encryption=True)."
        )

    caches: list[Any] = []
    loaded_gen = extract_generation_name(
        [str(meta.get("state_file", ""))]
        + [
            str(lm.get("rel_disk_prefix", ""))
            for lm in meta.get("layers", [])
            if isinstance(lm, dict)
        ]
    )
    gen_pin: Optional[SessionGenerationPin] = SessionGenerationPin(sdir, loaded_gen)
    n_full = sum(1 for lm in meta["layers"] if lm["type"] == "hkv_full_attn")
    full_j = 0
    try:
        if sc is not None:
            sc.verify_manifest(_canonical_qwen4_manifest_bytes(meta), enc_meta.get("manifest_mac_hex", ""))
        if expected_model_id and meta.get("model_id") and meta["model_id"] != expected_model_id:
            raise ValueError(
                f"Session model_id mismatch: saved={meta['model_id']!r}, expected={expected_model_id!r}"
            )
        full_meta_layers = [lm for lm in meta["layers"] if lm.get("type") == "hkv_full_attn"]
        if len(full_meta_layers) > 1:
            meta_offsets = {int(lm["offset"]) for lm in full_meta_layers}
            if len(meta_offsets) > 1:
                raise ValueError(
                    f"Refusing to load Qwen4 session with skewed full-attention layer offsets: {sorted(meta_offsets)}"
                )
        state_file = str(meta.get("state_file", "state.npz.enc" if sc is not None else "state.npz"))
        state_path = _resolve_qwen4_session_relpath(sdir, state_file)
        if sc is not None:
            from horizonkv.crypto import L4IntegrityError

            raw_enc_npz = state_path.read_bytes()
            exp_sha = meta.get("state_sha256")
            if exp_sha is not None:
                if not hmac.compare_digest(hashlib.sha256(raw_enc_npz).hexdigest(), str(exp_sha)):
                    raise L4IntegrityError(
                        f"Qwen4 state blob SHA-256 mismatch for {state_file!r} (possible swap or tampering)."
                    )
            sid = meta.get("state_save_id")
            raw_npz = sc.decrypt_blob(
                "state_npz", raw_enc_npz, context=str(sid).encode("ascii") if sid else b""
            )
            npz_src: Any = io.BytesIO(raw_npz)
        else:
            npz_src = state_path
        with np.load(npz_src) as npz:
            for lm in meta["layers"]:
                li = int(lm["layer_idx"])
                if lm["type"] == "hkv_full_attn":
                    if "rel_disk_prefix" not in lm:
                        raise ValueError(f"Qwen4 session manifest layer {li} missing required 'rel_disk_prefix'.")
                    dp = _resolve_qwen4_session_relpath(sdir, str(lm["rel_disk_prefix"]))
                    saved_ri = int(lm.get("refresh_interval", 32))
                    eff_ri = saved_ri if refresh_interval is None else max(1, int(refresh_interval))
                    flush_j = int(lm["flush_phase"]) if "flush_phase" in lm else full_j
                    if refresh_interval is None and "refresh_phase" in lm:
                        phase_j = int(lm["refresh_phase"])
                    else:
                        phase_j = (flush_j * eff_ri) // max(1, n_full)
                    full_j += 1
                    dt_s = lm.get("dtype", "bfloat16")
                    dt_mx = mx.bfloat16 if "bfloat16" in dt_s else (mx.float16 if "float16" in dt_s else mx.float32)
                    eff_async = (
                        bool(lm.get("async_prefetch", True))
                        if async_prefetch is None
                        else bool(async_prefetch)
                    )
                    c = HorizonQwen4LayerCache(
                        n_kv_heads=int(lm["n_kv_heads"]),
                        head_dim=int(lm["head_dim"]),
                        idx_dim=int(lm["idx_dim"]),
                        compress_ratio=int(lm["compress_ratio"]),
                        disk_path=None,  # attach existing fds O_RDONLY without O_TRUNC!
                        hot_window=int(lm["hot_window"]),
                        refresh_interval=eff_ri,
                        dtype=dt_mx,
                        unlink_on_close=False,
                        refresh_phase=phase_j,
                        flush_phase=flush_j,
                        async_prefetch=eff_async,
                        _session_cipher=sc,
                        _layer_cipher=sc.for_layer(li) if sc is not None else None,
                    )
                    c._gen_pin = gen_pin.retain()
                    if c._layer_cipher is not None and lm.get("crypto_state"):
                        c._layer_cipher.restore_state(lm.get("crypto_state"))
                    caches.append(c)
                    _ensure_nofile(4096)
                    c.disk_path = dp
                    c._kv_file = Path(f"{dp}.kv")
                    c._idx_file = Path(f"{dp}.idx")
                    c._sbox_file = Path(f"{dp}.sbox")
                    c.offset = int(lm["offset"])
                    c.n_blocks = int(lm["n_blocks"])
                    c.sbox_size = int(lm.get("sbox_size", c.sbox_size))
                    c._idx_page_plain_bytes = c.sbox_size * c._idx_bytes
                    c._disk_idx_page_bytes = (
                        c._layer_cipher.disk_record_bytes(c._idx_page_plain_bytes)
                        if c._layer_cipher is not None
                        else c._idx_page_plain_bytes
                    )
                    if c._sbox_tail.shape[0] != c.sbox_size:
                        c._sbox_tail = np.empty((c.sbox_size, c.idx_dim), dtype=np.float16)

                    if not c._kv_file.exists() or not c._idx_file.exists():
                        msg = f"Missing .kv or .idx file for layer {li} at {dp}"
                        if c._layer_cipher is not None:
                            from horizonkv.crypto import L4IntegrityError

                            raise L4IntegrityError(msg)
                        raise ValueError(msg)
                    need_kv = c.n_blocks * c._disk_kv_bytes
                    saved_n_sboxes = int(lm.get("n_sboxes", 0))
                    need_idx = (
                        saved_n_sboxes * c._disk_idx_page_bytes
                        if c._layer_cipher is not None
                        else c.n_blocks * c._disk_idx_bytes
                    )
                    actual_kv = c._kv_file.stat().st_size
                    actual_idx = c._idx_file.stat().st_size
                    if actual_kv < need_kv:
                        msg = f"Truncated .kv file for layer {li}: {actual_kv} < {need_kv} bytes"
                        if c._layer_cipher is not None:
                            from horizonkv.crypto import L4IntegrityError

                            raise L4IntegrityError(msg)
                        raise ValueError(msg)
                    if actual_idx < need_idx:
                        msg = f"Truncated .idx file for layer {li}: {actual_idx} < {need_idx} bytes"
                        if c._layer_cipher is not None:
                            from horizonkv.crypto import L4IntegrityError

                            raise L4IntegrityError(msg)
                        raise ValueError(msg)

                    # Open saved session files strictly O_RDONLY so persisted sessions remain 100% immutable!
                    c._kv_fd = os.open(str(c._kv_file), os.O_RDONLY)
                    c._idx_fd = os.open(str(c._idx_file), os.O_RDONLY)
                    _enable_nocache(c._kv_fd)
                    _enable_nocache(c._idx_fd)
                    c._readonly_base = True
                    c._base_n_blocks = c.n_blocks

                    saved_tail_n = int(lm.get("sbox_tail_n", 0))
                    tail_key = f"L{li:02d}_sbox_tail"
                    tail_ok = (saved_tail_n == 0) or (
                        tail_key in npz and npz[tail_key].shape == (saved_tail_n, c.idx_dim)
                    )
                    sbox_invariant_ok = (
                        0 <= saved_tail_n < c.sbox_size
                        and saved_n_sboxes * c.sbox_size + saved_tail_n == c.n_blocks
                        and tail_ok
                        and c._sbox_file.exists()
                        and (saved_n_sboxes == 0 or c._sbox_file.stat().st_size >= saved_n_sboxes * c._disk_sbox_bytes)
                    )
                    if sbox_invariant_ok:
                        c.n_sboxes = saved_n_sboxes
                        c._base_n_sboxes = saved_n_sboxes
                        c._sbox_tail_n = saved_tail_n
                        c._sbox_fd = os.open(str(c._sbox_file), os.O_RDONLY)
                        _enable_nocache(c._sbox_fd)
                        if c._sbox_tail_n > 0:
                            c._sbox_tail[: c._sbox_tail_n] = npz[tail_key]
                            if c._layer_cipher is not None:
                                c._base_idx_tail = c._sbox_tail[: c._sbox_tail_n].copy()
                    else:
                        if c._layer_cipher is not None:
                            from horizonkv.crypto import L4IntegrityError

                            raise L4IntegrityError(
                                f"Corrupt or missing encrypted .sbox / tail state for layer {li} at {dp}."
                            )
                        # Cleanly rebuild .sbox + tail from .idx into in-memory overlay (zero mutation on disk!)
                        c._sbox_fd = -1
                        c._base_n_sboxes = 0
                        c.n_sboxes = 0
                        c._sbox_tail_n = 0
                        for b0 in range(0, c.n_blocks, 32768):
                            b1 = min(b0 + 32768, c.n_blocks)
                            recs = c.read_idx_range(b0, b1)
                            c._append_sbox_keys(recs["bk"])
                    c.hot_start = int(lm["hot_start"])
                    c._dec_max_pos = int(lm.get("dec_max_pos", -1))
                    c._dec_age = int(lm.get("dec_age", 0))
                    if lm.get("has__dec_pos") and f"L{li:02d}__dec_pos" in npz:
                        c._dec_pos = np.array(npz[f"L{li:02d}__dec_pos"], dtype=np.int32, copy=True)
                    for attr in ("hot_k", "hot_v", "kv_tail_k", "kv_tail_v", "idx_tail", "_dec_k", "_dec_v"):
                        if lm.get(f"has_{attr}") and f"L{li:02d}_{attr}" in npz:
                            attr_dt = lm.get(f"dtype_{attr}", str(c.dtype))
                            setattr(c, attr, _np_to_lossless_mx(npz[f"L{li:02d}_{attr}"], attr_dt))
                elif lm["type"] == "linear_arrays":
                    ac = ArraysCache(int(lm["n_slots"]))
                    for si in range(int(lm["n_slots"])):
                        k = f"L{li:02d}_s{si}"
                        if k in npz:
                            dt_s = lm.get(f"slot_{si}_dtype", "")
                            ac.cache[si] = _np_to_lossless_mx(npz[k], dt_s)
                    caches.append(ac)
                else:
                    caches.append(None)
    except Exception:
        close_qwen4_cache(caches)
        raise
    finally:
        if gen_pin is not None:
            gen_pin.release()
        if sc is not None:
            sc.release()
    # Re-stagger mid-decode sessions (e.g. v0.2.1) saved with lock-step dec_age == 0 across all full-attn layers
    full_loaded = [c for c in caches if isinstance(c, HorizonQwen4LayerCache)]
    if (
        len(full_loaded) > 1
        and all(c._dec_k is not None and c._dec_age == 0 and c.refresh_interval > 1 for c in full_loaded)
    ):
        for c in full_loaded:
            c._dec_age = -(c.refresh_phase % c.refresh_interval)
    return caches


def close_qwen4_cache(caches: list[Any]) -> None:
    for c in caches:
        if isinstance(c, HorizonQwen4LayerCache):
            c.close()
