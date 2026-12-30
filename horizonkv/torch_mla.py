"""HorizonKV PyTorch / CUDA O(1)-VRAM & O(1)-Host-RAM Persistent-Session MLA Engine.

Production PyTorch (CUDA / CPU / MPS) adapter for DeepSeek-V2 / V3 / R1 / Kimi-K2
MLA and any Multi-Head Latent Attention (MLA) model storing a single compressed
latent stream `(c_KV: [kv_lora_rank], k_pe: [qk_rope_head_dim])` per layer:

  - Strictly O(1) GPU VRAM: preallocated `L0` attention sinks (`sink=16`,
    inspired by StreamingLLM, Xiao et al., ICLR 2024) + `L1_hot` chronological
    ring buffer (`hot_window=512`) resident on `device` (`cuda` / `cpu` / `mps`)
    in `bfloat16` / `float16` (or `float32`).
  - Strictly O(1) Host RAM (`0.0 MiB` when aligned to `B=16`, always `< B` tail
    tokens) paired with O(T) persistent NVMe storage: spills cold evicted
    `(c_KV, k_pe)` tokens to NVMe Direct-I/O (`F_NOCACHE` on macOS, `os.O_RDWR`
    + `posix_fadvise(POSIX_FADV_DONTNEED)` on Linux so OS page cache stays flat
    and 1 TB NVMe holds ~25 full 61-layer 1M-token DeepSeek-V3 sessions
    (~40 GB/session) at `0 MiB` host RAM) — OR optional pinned Host RAM mode
    (`disk_path=None`, `pin_memory=True`).
  - Packed `B=16` token blocks (`int8 c_KV`, `int8 k_pe`, `fp16 c_scale`,
    `fp16 pe_scale`, `int32 pos`) paired with a compact exact
    `[floor(min), ceil(max)]` bounding-box file (`~16x` smaller than fp16
    latent KV, building on min-max page bounding-box retrieval from Quest,
    Tang et al., ICML 2024, and ArkVale, Chen et al., NeurIPS 2024):
        UB(q, b) = s_c[b] * (q_nope_abs^+ @ c_max[b] + q_nope_abs^- @ c_min[b])
                 + s_pe[b] * (q_pe^+ @ pe_max[b] + q_pe^- @ pe_min[b])
                 + rounding_margin(q, b)
    which is a mathematically rigorous upper bound on `max_{t in b} score(q, t)`
    in both exact arithmetic and IEEE-754 float32, with zero underestimation
    and zero RoPE phase loss. Resuming a 610K-1M-token session scans only the
    tiny box index and transfers `< 1 MiB` of top-K latent tokens over PCIe to
    CUDA instead of copying 550 MB+ back to VRAM.
  - Persistent session resume (`save_session(session_dir)` /
    `TorchHorizonMLACache.load_session(session_dir, device=...)` and multi-layer
    `TorchHorizonMLASession.load_session(...)`): writes tiny JSON metadata +
    `O(1)` hot state atomically and keeps persisted `.blk`/`.box` files
    read-only/immutable on resume (with isolated delta overlays for post-resume
    spills) so sessions survive restarts and resume in milliseconds with zero
    re-prefill.
  - Exact absorbed-MLA scoring (`q_nope_abs @ c_KV^T + q_pe @ k_pe^T`) via
    `torch.matmul` on CUDA/CPU + per-query-head top-K union + `[-1..+4]`
    contiguous span expansion across `B=16` block boundaries.
  - Drop-in `wrap_hf_deepseek_mla(model, ...)` compatible with HuggingFace
    Transformers `DeepseekV2Attention` and `DeepseekV3Attention` modules.
"""

from __future__ import annotations

import concurrent.futures
import hashlib
import inspect
import io
import json
import math
import os
import queue
import shutil
import sys
import tempfile
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Callable, Iterator, Optional

import numpy as np
import torch
import torch.nn as nn

from horizonkv._gen_gc import (
    SessionGenerationPin,
    extract_generation_name,
    reclaim_superseded_generations,
)
import torch.nn.functional as F

__all__ = [
    "torch_mla_absorbed_attention",
    "TorchHorizonMLACache",
    "TorchHorizonMLASession",
    "TorchHorizonMLAAttention",
    "is_hf_deepseek_mla",
    "wrap_hf_deepseek_mla",
]

_IS_DARWIN = sys.platform == "darwin"
_IS_LINUX = sys.platform.startswith("linux")
if _IS_DARWIN:
    import fcntl  # noqa: F401  (macOS F_NOCACHE hint)
else:
    fcntl = None  # type: ignore[assignment]
if _IS_DARWIN or _IS_LINUX:
    import resource  # noqa: F401  (POSIX RLIMIT_NOFILE bump)
else:
    resource = None  # type: ignore[assignment]
_F_NOCACHE = getattr(fcntl, "F_NOCACHE", 48) if fcntl is not None else 48
_HAS_FADVISE = hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED")
_NOFILE_BUMPED = False
_NVME_POOL: Optional[concurrent.futures.ThreadPoolExecutor] = None
_NVME_POOL_LOCK = threading.Lock()
_ASYNC_PREFETCH_POOL: Optional[concurrent.futures.ThreadPoolExecutor] = None
_ASYNC_PREFETCH_POOL_LOCK = threading.Lock()
_LINUX_SYNC_INTERVAL_BYTES = 16 * 1024 * 1024  # periodic fdatasync+DONTNEED threshold on Linux
_FP16_MIN_POS = np.nextafter(np.float16(0.0), np.float16(1.0))  # 2^-24, exact normal float32
_FP16_MIN_POS_F = float(_FP16_MIN_POS)
_FP16_MAX_F = float(np.finfo(np.float16).max)
# Windows: os.open defaults to text mode, which truncates reads at 0x1A (Ctrl-Z).
# KV/NVMe payloads are raw binary, so every open must carry O_BINARY there.
_O_BIN = getattr(os, "O_BINARY", 0)
# Windows: os.dup() shares the file offset with the original fd, so concurrent
# dup+lseek+read/write from the NVMe thread pool races on that shared offset and
# silently reads/writes the wrong region. POSIX pread/pwrite are offset-atomic,
# but Windows has no pread/pwrite; emulate them with an independent open per call
# (correctness first; NVMe open is cheap). Track fd -> path for that.
_FD_PATHS: dict[int, str] = {}
_FD_PATHS_LOCK = threading.Lock()


def _open_tracked(path: str | Path, flags: int, mode: int = 0o600) -> int:
    """os.open wrapper that adds O_BINARY and records fd -> path for Windows pread/pwrite emulation."""
    fd = os.open(str(path), flags | _O_BIN, mode)
    with _FD_PATHS_LOCK:
        _FD_PATHS[fd] = str(path)
    return fd


def _close_tracked(fd: int) -> None:
    """Close fd and remove its Windows path tracking entry so recycled FDs never map to stale paths."""
    with _FD_PATHS_LOCK:
        _FD_PATHS.pop(fd, None)
    # Clean up cached write handle if any
    with _WRITE_FD_LOCK:
        cached = _WRITE_FD_CACHE.pop(fd, None)
        if cached is not None:
            try:
                os.close(cached[1])
            except OSError:
                pass
    # Drain and close the read handle pool if any
    with _READ_FD_POOLS_LOCK:
        pool = _READ_FD_POOLS.pop(fd, None)
    if pool is not None:
        while True:
            try:
                _, rfd = pool.get_nowait()
            except queue.Empty:
                break
            try:
                os.close(rfd)
            except OSError:
                pass
    os.close(fd)

_DTYPE_TO_NAME: dict[torch.dtype, str] = {
    torch.float16: "float16",
    torch.bfloat16: "bfloat16",
    torch.float32: "float32",
}
_NAME_TO_DTYPE: dict[str, torch.dtype] = {v: k for k, v in _DTYPE_TO_NAME.items()}


def _dtype_to_str(dtype: torch.dtype) -> str:
    if dtype in _DTYPE_TO_NAME:
        return _DTYPE_TO_NAME[dtype]
    return str(dtype).replace("torch.", "")


def _str_to_dtype(name: str) -> torch.dtype:
    if name in _NAME_TO_DTYPE:
        return _NAME_TO_DTYPE[name]
    dt = getattr(torch, name, None)
    if isinstance(dt, torch.dtype):
        return dt
    raise ValueError(f"Unsupported torch dtype string: {name!r}")


def _get_nvme_pool() -> concurrent.futures.ThreadPoolExecutor:
    global _NVME_POOL
    if _NVME_POOL is None:
        with _NVME_POOL_LOCK:
            if _NVME_POOL is None:
                _NVME_POOL = concurrent.futures.ThreadPoolExecutor(
                    max_workers=16, thread_name_prefix="hkv-nvme"
                )
    return _NVME_POOL


def _get_async_prefetch_pool() -> concurrent.futures.ThreadPoolExecutor:
    global _ASYNC_PREFETCH_POOL
    if _ASYNC_PREFETCH_POOL is None:
        with _ASYNC_PREFETCH_POOL_LOCK:
            if _ASYNC_PREFETCH_POOL is None:
                _ASYNC_PREFETCH_POOL = concurrent.futures.ThreadPoolExecutor(
                    max_workers=2, thread_name_prefix="hkv-prefetch"
                )
    return _ASYNC_PREFETCH_POOL


def _staggered_refresh_phase(
    layer_idx: int,
    num_layers: int,
    refresh_interval: int,
    base_phase: int = 0,
) -> int:
    """Assign a staggered per-layer refresh phase so at most ceil(num_layers / refresh_interval)
    layers refresh on any single decode step."""
    ri = max(1, int(refresh_interval))
    if ri <= 1:
        return 0
    nl = max(1, int(num_layers))
    if nl <= ri:
        phase = (int(layer_idx) * ri) // nl
    else:
        phase = int(layer_idx) % ri
    return (phase + int(base_phase)) % ri


def _ensure_nofile(min_limit: int = 4096) -> None:
    global _NOFILE_BUMPED
    if _NOFILE_BUMPED:
        return
    try:
        if resource is not None:
            soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
            target = min(max(soft, min_limit), hard if hard != resource.RLIM_INFINITY else min_limit)
            if target > soft:
                resource.setrlimit(resource.RLIMIT_NOFILE, (target, hard))
    except Exception:
        pass
    _NOFILE_BUMPED = True


def _enable_direct_io_hints(fd: int) -> None:
    """Apply OS-specific page-cache bypass hints (F_NOCACHE on macOS)."""
    if _IS_DARWIN and fcntl is not None:
        try:
            fcntl.fcntl(fd, _F_NOCACHE, 1)
        except Exception:
            pass


def _fadvise_dontneed(fd: int, offset: int = 0, length: int = 0) -> None:
    """Drop page-cache pages on Linux so OS page cache stays strictly flat."""
    if _HAS_FADVISE and fd >= 0:
        try:
            os.posix_fadvise(fd, offset, length, os.POSIX_FADV_DONTNEED)
        except Exception:
            pass


def _fdatasync_and_drop_cache(fd: int, *, drop_cache: bool = True) -> None:
    """Flush dirty buffers to NVMe and optionally evict Linux OS page cache."""
    if fd < 0:
        return
    try:
        if hasattr(os, "fdatasync"):
            os.fdatasync(fd)
        else:
            os.fsync(fd)
    except Exception:
        pass
    if drop_cache:
        _fadvise_dontneed(fd, 0, 0)


def _fsync_file(path: Path) -> None:
    """Best-effort fsync for persisted metadata / hot-state files."""
    try:
        fd = _open_tracked(path, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            _close_tracked(fd)
    except Exception:
        pass


def _fsync_dir(path: Path) -> None:
    """Best-effort directory fsync after atomic os.replace."""
    try:
        fd = _open_tracked(path, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            _close_tracked(fd)
    except Exception:
        pass


def _atomic_write_text(path: Path, text: str) -> None:
    """Atomically write UTF-8 text via temp file + fsync + os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.tmp.{os.getpid()}.{uuid.uuid4().hex[:8]}")
    try:
        with open(tmp_path, "w", encoding="utf-8") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, path)
        _fsync_dir(path.parent)
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except Exception:
            pass
        raise


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    """Atomically write binary data with mode 0o600 via temp file + fsync + os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.tmp.{os.getpid()}.{uuid.uuid4().hex[:8]}")
    try:
        fd = _open_tracked(tmp_path, os.O_CREAT | os.O_WRONLY | os.O_TRUNC, 0o600)
        try:
            mv = memoryview(data)
            written = 0
            total = len(mv)
            while written < total:
                n = os.write(fd, mv[written:])
                if n <= 0:
                    raise OSError(f"Short write to {tmp_path}")
                written += n
            os.fsync(fd)
        finally:
            _close_tracked(fd)
        os.replace(tmp_path, path)
        _fsync_dir(path.parent)
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except Exception:
            pass
        raise


def _canonical_manifest_bytes(envelope: dict[str, Any]) -> bytes:
    """Deterministic JSON bytes for authenticating session_meta.json (excluding manifest_mac_hex)."""
    clean = dict(envelope)
    enc = clean.get("encryption")
    if isinstance(enc, dict):
        enc_copy = dict(enc)
        enc_copy.pop("manifest_mac_hex", None)
        clean["encryption"] = enc_copy
    return json.dumps(clean, sort_keys=True, separators=(",", ":")).encode("utf-8")


# Sessions written by this module carry `format_version`; refuse to load any
# session whose format version is unknown, by name, before touching any payload
# (issue #27 acceptance: "a session with a mismatched format version ... is
# refused by name before anything is loaded").
_SESSION_FORMAT_VERSION = 1


def _require_session_format_version(envelope: dict[str, Any], sdir: Path) -> None:
    """Reject sessions whose `format_version` is missing or not the one we write."""
    fv = envelope.get("format_version")
    if type(fv) is not int or fv != _SESSION_FORMAT_VERSION:
        raise ValueError(
            f"Refusing to load session in {sdir}: format_version {fv!r} "
            f"(this build writes {_SESSION_FORMAT_VERSION}). The session was written "
            "by an incompatible HorizonKV format version."
        )


def _resolve_session_relpath(sdir: Path, rel_path: str) -> Path:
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


def _save_hot_state(
    obj: Any,
    sdir: Path,
    cipher: Optional[Any],
    *,
    rel_prefix: Optional[str] = None,
) -> tuple[str, Optional[str], Optional[str]]:
    """Persist hot tensors atomically; returns `(rel_filename, save_id_or_None, sha256_hex_or_None)`."""
    base_dir = (sdir / rel_prefix) if rel_prefix else sdir
    base_dir.mkdir(parents=True, exist_ok=True)
    if cipher is None:
        hot_name = "hot_state.pt"
        hot_rel = f"{rel_prefix}/{hot_name}" if rel_prefix else hot_name
        _atomic_torch_save(obj, sdir / hot_rel)
        return hot_rel, None, None
    buf = io.BytesIO()
    torch.save(obj, buf)
    save_id = os.urandom(16).hex()
    enc_bytes = cipher.encrypt_blob("hot_state", buf.getvalue(), context=save_id.encode("ascii"))
    hot_sha256 = hashlib.sha256(enc_bytes).hexdigest()
    hot_name = "hot_state.pt.enc"
    hot_rel = f"{rel_prefix}/{hot_name}" if rel_prefix else hot_name
    _atomic_write_bytes(sdir / hot_rel, enc_bytes)
    return hot_rel, save_id, hot_sha256


def _copy_fd_prefix(
    src_fd: int,
    dst: Path,
    n_bytes: int,
    *,
    drop_cache: bool = True,
    pread_fn: Optional[Callable[..., bytes]] = None,
) -> None:
    """Atomically stream exact `n_bytes` from a pinned open FD into `dst` (never reopens by path!)."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp_dst = dst.with_name(f".{dst.name}.tmp.{os.getpid()}.{uuid.uuid4().hex[:8]}")
    out_fd = _open_tracked(tmp_dst, os.O_CREAT | os.O_RDWR | os.O_TRUNC, 0o600)
    reader = _pread_all if pread_fn is None else pread_fn
    if drop_cache:
        _enable_direct_io_hints(out_fd)
    try:
        chunk_sz = 4 * 1024 * 1024
        off = 0
        while off < n_bytes:
            take = min(chunk_sz, n_bytes - off)
            buf = reader(src_fd, take, off, drop_cache=drop_cache, parallel=False)
            _pwrite_all(out_fd, buf, off, drop_cache=drop_cache)
            off += len(buf)
        _fdatasync_and_drop_cache(out_fd, drop_cache=drop_cache)
        _close_tracked(out_fd)
        out_fd = -1
        os.replace(tmp_dst, dst)
        _fsync_dir(dst.parent)
    except Exception:
        if out_fd >= 0:
            _close_tracked(out_fd)
        tmp_dst.unlink(missing_ok=True)
        raise


def _copy_concat_fd_prefixes(
    sources: list[tuple[int, int]],
    dst: Path,
    *,
    drop_cache: bool = True,
    pread_fn: Optional[Callable[..., bytes]] = None,
) -> None:
    """Atomically stream & concatenate exact byte prefixes from pinned open FDs into `dst`."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp_dst = dst.with_name(f".{dst.name}.tmp.{os.getpid()}.{uuid.uuid4().hex[:8]}")
    out_fd = _open_tracked(tmp_dst, os.O_CREAT | os.O_RDWR | os.O_TRUNC, 0o600)
    reader = _pread_all if pread_fn is None else pread_fn
    if drop_cache:
        _enable_direct_io_hints(out_fd)
    try:
        chunk_sz = 4 * 1024 * 1024
        dst_off = 0
        for src_fd, n_bytes in sources:
            if n_bytes <= 0:
                continue
            off = 0
            while off < n_bytes:
                take = min(chunk_sz, n_bytes - off)
                buf = reader(src_fd, take, off, drop_cache=drop_cache, parallel=False)
                _pwrite_all(out_fd, buf, dst_off, drop_cache=drop_cache)
                off += len(buf)
                dst_off += len(buf)
        _fdatasync_and_drop_cache(out_fd, drop_cache=drop_cache)
        _close_tracked(out_fd)
        out_fd = -1
        os.replace(tmp_dst, dst)
        _fsync_dir(dst.parent)
    except Exception:
        if out_fd >= 0:
            _close_tracked(out_fd)
        tmp_dst.unlink(missing_ok=True)
        raise


def _load_hot_state(
    sdir: Path,
    filename: str,
    cipher: Optional[Any],
    *,
    expected_save_id: Optional[str] = None,
    expected_sha256: Optional[str] = None,
) -> Any:
    """Load persisted hot tensors (verifying path containment, SHA-256, and AES-256-GCM AAD)."""
    p = _resolve_session_relpath(sdir, filename)
    if cipher is None:
        return torch.load(p, map_location="cpu", weights_only=True)
    raw = p.read_bytes()
    if expected_sha256 is not None:
        import hmac as _hmac
        from horizonkv.crypto import L4IntegrityError

        actual_sha = hashlib.sha256(raw).hexdigest()
        if not _hmac.compare_digest(actual_sha, str(expected_sha256)):
            raise L4IntegrityError(
                f"Hot-state SHA-256 mismatch for {filename!r} (possible hot-state swap or tampering)."
            )
    ctx = expected_save_id.encode("ascii") if expected_save_id else b""
    pt = cipher.decrypt_blob("hot_state", raw, context=ctx)
    return torch.load(io.BytesIO(pt), map_location="cpu", weights_only=True)


def _atomic_torch_save(obj: Any, path: Path) -> None:
    """Atomically persist a torch artifact via temp file + fsync + os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.tmp.{os.getpid()}.{uuid.uuid4().hex[:8]}")
    try:
        with open(tmp_path, "wb") as f:
            torch.save(obj, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, path)
        _fsync_dir(path.parent)
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except Exception:
            pass
        raise


# Windows write handle cache: avoids 2.8ms reopen cost per pwrite call.
# Keyed by fd; value is (path, write_fd). Protected by _WRITE_FD_LOCK.
# Cleaned up in _close_tracked when the original fd is closed.
_WRITE_FD_CACHE: dict[int, tuple[str, int]] = {}
_WRITE_FD_LOCK = threading.Lock()

# Windows read handle pool: avoids reopen cost per pread call (4x on the decode
# hot path: 0.059ms -> 0.014ms per 64KB read). One queue per tracked fd, sized
# to the NVMe pool; each handle is borrowed by exactly one thread at a time so
# lseek+read is race-free. Handles carry their path so a recycled fd / replaced
# file is detected and the handle reopened. Cleaned up in _close_tracked.
_READ_FD_POOLS: dict[int, "queue.Queue[tuple[str, int]]"] = {}
_READ_FD_POOLS_LOCK = threading.Lock()
_READ_POOL_SIZE = 16


def _borrow_read_fd(fd: int, path: str) -> int:
    """Borrow a read handle for `path` from the per-fd pool (Windows only).

    Lazily fills the pool to _READ_POOL_SIZE. A handle whose recorded path no
    longer matches (fd recycled, file replaced) is closed and reopened.
    Returns the handle; the caller must return it via _return_read_fd."""
    with _READ_FD_POOLS_LOCK:
        pool = _READ_FD_POOLS.get(fd)
        if pool is None:
            pool = queue.Queue(maxsize=_READ_POOL_SIZE)
            _READ_FD_POOLS[fd] = pool
    try:
        rec_path, rfd = pool.get_nowait()
    except queue.Empty:
        rec_path, rfd = None, -1
    if rfd < 0 or rec_path != path:
        if rfd >= 0:
            try:
                os.close(rfd)
            except OSError:
                pass
        rfd = os.open(path, os.O_RDONLY | _O_BIN)
        rec_path = path
    return rfd


def _return_read_fd(fd: int, path: str, rfd: int) -> None:
    """Return a borrowed read handle to the pool. Drops it if the pool is full
    or the path changed underneath us (the next borrower will reopen)."""
    with _READ_FD_POOLS_LOCK:
        pool = _READ_FD_POOLS.get(fd)
    if pool is None:
        try:
            os.close(rfd)
        except OSError:
            pass
        return
    try:
        pool.put_nowait((path, rfd))
    except queue.Full:
        try:
            os.close(rfd)
        except OSError:
            pass


def _pwrite_all(
    fd: int,
    data: bytes | memoryview,
    offset: int,
    *,
    drop_cache: bool = True,
) -> int:
    mv = memoryview(data)
    if mv.format != "B":
        mv = mv.cast("B")
    total = len(mv)
    written = 0
    while written < total:
        if hasattr(os, "pwrite"):
            n = os.pwrite(fd, mv[written:], offset + written)
        else:
            # Windows: no os.pwrite. Reuse a cached write handle strictly under
            # _WRITE_FD_LOCK across lseek+write (prevents concurrent offset races
            # and handle-close races with _close_tracked while keeping ~147x speedup).
            with _FD_PATHS_LOCK:
                path = _FD_PATHS.get(fd)
            if path is None:
                raise OSError(f"no tracked path for fd {fd} (Windows pwrite emulation)")
            with _WRITE_FD_LOCK:
                cached = _WRITE_FD_CACHE.get(fd)
                if cached is not None and cached[0] == path:
                    w_fd = cached[1]
                else:
                    if cached is not None:
                        try:
                            os.close(cached[1])
                        except OSError:
                            pass
                    w_fd = os.open(path, os.O_RDWR | _O_BIN)
                    _WRITE_FD_CACHE[fd] = (path, w_fd)
                os.lseek(w_fd, offset + written, os.SEEK_SET)
                n = os.write(w_fd, mv[written:])
        if n <= 0:
            raise OSError(f"Short pwrite at offset {offset + written}")
        written += n
    if drop_cache and _IS_LINUX:
        _fadvise_dontneed(fd, offset, total)
    return total


def _pread_single(fd: int, size: int, offset: int) -> bytes:
    if size <= 0:
        return b""
    chunks: list[bytes] = []
    got = 0
    while got < size:
        if hasattr(os, "pread"):
            chunk = os.pread(fd, size - got, offset + got)
        else:
            # Windows: no os.pread, and os.dup() shares the file offset with the
            # original fd, so concurrent dup+lseek+read from the NVMe thread
            # pool races on that shared offset and silently reads the wrong
            # region. Borrow a pooled independent handle via the tracked path
            # instead (4x faster than reopening per call on the decode hot
            # path). Fall back to dup for fds that were opened without
            # _open_tracked (e.g. raw os.open in tests).
            with _FD_PATHS_LOCK:
                path = _FD_PATHS.get(fd)
            if path is not None:
                r_fd = _borrow_read_fd(fd, path)
                try:
                    os.lseek(r_fd, offset + got, os.SEEK_SET)
                    chunk = os.read(r_fd, size - got)
                finally:
                    _return_read_fd(fd, path, r_fd)
            else:
                dup_fd = os.dup(fd)
                try:
                    os.lseek(dup_fd, offset + got, os.SEEK_SET)
                    chunk = os.read(dup_fd, size - got)
                finally:
                    os.close(dup_fd)
        if not chunk:
            raise EOFError(f"Unexpected EOF reading {size} bytes at offset {offset} (got {got})")
        chunks.append(chunk)
        got += len(chunk)
    return chunks[0] if len(chunks) == 1 else b"".join(chunks)


_PARALLEL_PREAD_MIN_BYTES = 256 * 1024
_PARALLEL_PREAD_CHUNK_MIN = 128 * 1024


def _pread_all(
    fd: int,
    size: int,
    offset: int,
    *,
    drop_cache: bool = True,
    parallel: bool = True,
) -> bytes:
    if size <= 0:
        return b""
    use_parallel = (
        parallel
        and size >= _PARALLEL_PREAD_MIN_BYTES
        and not threading.current_thread().name.startswith("hkv-nvme")
    )
    if not use_parallel:
        data = _pread_single(fd, size, offset)
    else:
        data = None
        if size >= 524288:
            try:
                from horizonkv.native import native_pread_parallel

                data = native_pread_parallel(fd, size, offset, num_threads=16)
            except OSError:
                raise
            except Exception:
                data = None
        if data is None:
            n_workers = min(16, max(2, size // _PARALLEL_PREAD_CHUNK_MIN))
            step = (size + n_workers - 1) // n_workers
            ranges = [
                (offset + i * step, min(step, size - i * step))
                for i in range(n_workers)
                if i * step < size
            ]
            pool = _get_nvme_pool()
            futs = [pool.submit(_pread_single, fd, r[1], r[0]) for r in ranges]
            # Wait for ALL workers before propagating any exception so fd is never closed mid-pread
            concurrent.futures.wait(futs)
            parts = [f.result() for f in futs]
            data = b"".join(parts)
    if drop_cache and _IS_LINUX:
        _fadvise_dontneed(fd, offset, size)
    return data


def _copy_concat_prefixes(
    sources: list[tuple[Optional[Path], int]],
    dst: Path,
    *,
    drop_cache: bool = True,
) -> None:
    """Atomically copy/concatenate exact byte prefixes from `sources` to `dst` in 4 MiB chunks
    with F_NOCACHE (macOS) / periodic aligned fdatasync + POSIX_FADV_DONTNEED (Linux)."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    active_sources = [(p, int(n)) for p, n in sources if p is not None and int(n) > 0]
    if (
        len(active_sources) == 1
        and active_sources[0][0].exists()
        and dst.exists()
        and active_sources[0][0].resolve() == dst.resolve()
    ):
        fd = _open_tracked(dst, os.O_RDONLY)
        try:
            _fdatasync_and_drop_cache(fd, drop_cache=drop_cache)
        finally:
            _close_tracked(fd)
        return

    chunk_sz = 4 * 1024 * 1024
    tmp_dst = dst.with_name(f".{dst.name}.tmp.{os.getpid()}.{uuid.uuid4().hex[:8]}")
    out_fd = _open_tracked(tmp_dst, os.O_CREAT | os.O_RDWR | os.O_TRUNC, 0o600)
    try:
        if drop_cache:
            _enable_direct_io_hints(out_fd)
        out_off = 0
        since_sync = 0
        for src_path, n_bytes in active_sources:
            if not src_path.exists():
                raise FileNotFoundError(f"Missing NVMe source file for session export: {src_path}")
            in_fd = _open_tracked(src_path, os.O_RDONLY)
            try:
                if drop_cache:
                    _enable_direct_io_hints(in_fd)
                in_off = 0
                rem = n_bytes
                while rem > 0:
                    take = min(chunk_sz, rem)
                    buf = _pread_single(in_fd, take, in_off)
                    if drop_cache and _IS_LINUX:
                        _fadvise_dontneed(in_fd, in_off, len(buf))
                    _pwrite_all(out_fd, buf, out_off, drop_cache=False)
                    in_off += len(buf)
                    out_off += len(buf)
                    rem -= len(buf)
                    since_sync += len(buf)
                    if _IS_LINUX and since_sync >= _LINUX_SYNC_INTERVAL_BYTES:
                        _fdatasync_and_drop_cache(out_fd, drop_cache=drop_cache)
                        since_sync = 0
            finally:
                if drop_cache and _IS_LINUX:
                    _fadvise_dontneed(in_fd, 0, 0)
                _close_tracked(in_fd)
        _fdatasync_and_drop_cache(out_fd, drop_cache=drop_cache)
        _close_tracked(out_fd)
        out_fd = -1
        os.replace(tmp_dst, dst)
        _fsync_dir(dst.parent)
    except Exception:
        if out_fd >= 0:
            try:
                _close_tracked(out_fd)
            except Exception:
                pass
        try:
            tmp_dst.unlink(missing_ok=True)
        except Exception:
            pass
        raise


def _copy_file_prefix(
    src: Path,
    dst: Path,
    n_bytes: int,
    *,
    drop_cache: bool = True,
) -> None:
    """Atomically copy exact `n_bytes` prefix from `src` to `dst` using bounded 4 MiB chunks."""
    _copy_concat_prefixes([(src, n_bytes)], dst, drop_cache=drop_cache)


def _fp16_scale_ceil(amax: np.ndarray) -> np.ndarray:
    """Compute smallest float16 scale `s > 0` so `127 * float64(s) >= amax` and `127 * float32(s) >= amax`."""
    amax64 = np.maximum(np.asarray(amax, dtype=np.float64), 0.0)
    amax32 = np.maximum(np.asarray(amax, dtype=np.float32), np.float32(0.0))
    max_f16 = np.float16(np.finfo(np.float16).max)
    raw = np.clip(amax64 / 127.0, _FP16_MIN_POS_F, float(max_f16)).astype(np.float16)
    raw = np.maximum(raw, _FP16_MIN_POS)
    for _ in range(4):
        under = (
            ((raw.astype(np.float64) * 127.0) < amax64)
            | ((raw.astype(np.float32) * np.float32(127.0)) < amax32)
        ) & (raw < max_f16)
        if not np.any(under):
            break
        raw = np.where(under, np.nextafter(raw, np.float16(np.inf)), raw)
    return raw


def _pack_minmax_bounds(
    xmin: np.ndarray,   # (nb, D) float64
    xmax: np.ndarray,   # (nb, D) float64
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pack exact float64 `[xmin, xmax]` arrays into outward-rounded `(int8 bmin, int8 bmax, fp16 bscale)`.

    Guarantees both float64 and float32 dequantized endpoints satisfy:
        bmin * bscale <= xmin <= xmax <= bmax * bscale
    with zero underestimation and zero clipping even on adversarial `127/128` inputs.
    """
    amax = np.maximum(np.abs(xmin), np.abs(xmax)).max(axis=1)
    bscale = _fp16_scale_ceil(amax)

    s64 = bscale.astype(np.float64)[:, None]
    s32 = bscale.astype(np.float32)[:, None]
    xmin32 = xmin.astype(np.float32)
    xmax32 = xmax.astype(np.float32)

    bmin_i = np.floor(xmin / s64)
    bmax_i = np.ceil(xmax / s64)

    bad_min = (bmin_i * s64 > xmin) | (bmin_i.astype(np.float32) * s32 > xmin32)
    if np.any(bad_min):
        bmin_i = np.where(bad_min, bmin_i - 1.0, bmin_i)
    bad_max = (bmax_i * s64 < xmax) | (bmax_i.astype(np.float32) * s32 < xmax32)
    if np.any(bad_max):
        bmax_i = np.where(bad_max, bmax_i + 1.0, bmax_i)

    # If outward IEEE fix-up exceeded [-127, 127], bump bscale by 1 ULP and recompute
    need_bump = np.any((bmin_i < -127.0) | (bmax_i > 127.0), axis=1)
    if np.any(need_bump):
        max_f16 = np.float16(np.finfo(np.float16).max)
        bscale = np.where(
            need_bump & (bscale < max_f16),
            np.nextafter(bscale, np.float16(np.inf)),
            bscale,
        )
        s64 = bscale.astype(np.float64)[:, None]
        s32 = bscale.astype(np.float32)[:, None]
        bmin_i = np.floor(xmin / s64)
        bmax_i = np.ceil(xmax / s64)
        bad_min = (bmin_i * s64 > xmin) | (bmin_i.astype(np.float32) * s32 > xmin32)
        if np.any(bad_min):
            bmin_i = np.where(bad_min, bmin_i - 1.0, bmin_i)
        bad_max = (bmax_i * s64 < xmax) | (bmax_i.astype(np.float32) * s32 < xmax32)
        if np.any(bad_max):
            bmax_i = np.where(bad_max, bmax_i + 1.0, bmax_i)

    bmin = np.clip(bmin_i, -127.0, 127.0).astype(np.int8)
    bmax = np.clip(bmax_i, -127.0, 127.0).astype(np.int8)
    return bmin, bmax, bscale


def _compute_box_bounds(
    x_i8: np.ndarray,   # (nb, B, D) int8
    s_f16: np.ndarray,  # (nb, B) float16
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact outward `[floor(min / s), ceil(max / s)]` int8 bounding box over `B`-token blocks."""
    x64 = x_i8.astype(np.float64) * s_f16.astype(np.float64)[:, :, None]
    xmin = x64.min(axis=1)
    xmax = x64.max(axis=1)
    return _pack_minmax_bounds(xmin, xmax)


def _aggregate_superboxes(
    boxes: np.ndarray,
    sbox_size: int,
) -> np.ndarray:
    """Aggregate exact Level-1 `_box_dtype` blocks in groups of `sbox_size` into exact Level-2 Super-Boxes.

    Every Super-Box strictly encloses every constituent Level-1 box in both float64 and float32,
    guaranteeing zero upper-bound underestimation (`UB_sbox >= max_b UB_box >= max_t <q, k_t>`).
    """
    n_tot = int(boxes.shape[0])
    S = int(sbox_size)
    n_sb = n_tot // S
    if n_sb <= 0:
        return np.empty((0,), dtype=boxes.dtype)
    used = boxes[: n_sb * S]
    c_sc = used["c_scale"].astype(np.float64)[:, None]
    pe_sc = used["pe_scale"].astype(np.float64)[:, None]
    d_c = int(used["c_min"].shape[-1])
    d_pe = int(used["pe_min"].shape[-1])

    c_lo = (used["c_min"].astype(np.float64) * c_sc).reshape(n_sb, S, d_c).min(axis=1)
    c_hi = (used["c_max"].astype(np.float64) * c_sc).reshape(n_sb, S, d_c).max(axis=1)
    pe_lo = (used["pe_min"].astype(np.float64) * pe_sc).reshape(n_sb, S, d_pe).min(axis=1)
    pe_hi = (used["pe_max"].astype(np.float64) * pe_sc).reshape(n_sb, S, d_pe).max(axis=1)

    c_min, c_max, c_scale = _pack_minmax_bounds(c_lo, c_hi)
    pe_min, pe_max, pe_scale = _pack_minmax_bounds(pe_lo, pe_hi)

    sboxes = np.empty((n_sb,), dtype=boxes.dtype)
    sboxes["c_min"] = c_min
    sboxes["c_max"] = c_max
    sboxes["pe_min"] = pe_min
    sboxes["pe_max"] = pe_max
    sboxes["c_scale"] = c_scale
    sboxes["pe_scale"] = pe_scale
    return sboxes


def _quant_int8_rows_torch(
    x: torch.Tensor,
) -> tuple[np.ndarray, np.ndarray]:
    """Per-token symmetric int8 quantization on `x.device`: (M, D) -> (int8, fp16)."""
    xf = x.detach().to(torch.float32)
    amax = xf.abs().amax(dim=-1, keepdim=True)
    scale = (amax / 127.0).clamp(min=_FP16_MIN_POS_F, max=_FP16_MAX_F).to(torch.float16)
    scale_f32 = scale.to(torch.float32)
    q = torch.round(xf / scale_f32).clamp(-127.0, 127.0).to(torch.int8)
    return q.cpu().numpy(), scale.squeeze(-1).cpu().numpy()


def _quant_int8_rows_np(x_f32: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-token symmetric int8 quantization on CPU NumPy: (M, D) -> (int8 (M, D), fp16 (M,))."""
    amax = np.abs(x_f32).max(axis=-1, keepdims=True)
    scale = np.clip(amax / 127.0, _FP16_MIN_POS_F, _FP16_MAX_F).astype(np.float16)
    q = np.clip(np.round(x_f32 / scale.astype(np.float32)), -127.0, 127.0).astype(np.int8)
    return q, scale.reshape(-1)


def _normalize_cold_quant(cold_quant: str) -> str:
    cq = str(cold_quant).strip().lower()
    if cq not in ("int8", "wht4", "wht3"):
        raise ValueError(f"Unsupported cold_quant={cold_quant!r}; expected 'int8', 'wht4', or 'wht3'.")
    return cq


_VALID_TIER_POLICIES = ("nvme", "ram_first", "auto")
_VALID_BOX_INDEX_MODES = ("disk", "ram", "gpu", "auto")


def _normalize_tier_policy(tier_policy: str) -> str:
    val = str(tier_policy).strip().lower()
    if val not in _VALID_TIER_POLICIES:
        raise ValueError(
            f"Unsupported tier_policy={tier_policy!r}; expected 'nvme', 'ram_first', or 'auto'."
        )
    return val


def _normalize_host_ram_budget_mib(host_ram_budget_mib: Optional[float]) -> Optional[float]:
    if host_ram_budget_mib is None:
        return None
    val = float(host_ram_budget_mib)
    if not math.isfinite(val) or val < 0.0:
        raise ValueError(
            f"host_ram_budget_mib must be non-negative and finite, got {host_ram_budget_mib!r}."
        )
    return val


def _normalize_use_o_direct(use_o_direct: bool | str) -> bool | str:
    if isinstance(use_o_direct, bool):
        return use_o_direct
    if isinstance(use_o_direct, str):
        v = use_o_direct.strip().lower()
        if v == "auto":
            return "auto"
        if v in ("true", "1", "yes"):
            return True
        if v in ("false", "0", "no"):
            return False
    raise ValueError(f"Unsupported use_o_direct={use_o_direct!r}; expected False, True, or 'auto'.")


def _budget_mib_to_bytes(host_ram_budget_mib: Optional[float]) -> int:
    if host_ram_budget_mib is None or host_ram_budget_mib <= 0.0:
        return 0
    return max(1, int(float(host_ram_budget_mib) * 1024.0 * 1024.0))


def _margin_norm_dtype(device: torch.device) -> torch.dtype:
    return torch.float32 if device.type == "mps" else torch.float64


def _safe_margin_l2_norm(x: torch.Tensor) -> torch.Tensor:
    """Overflow-safe L2 norm for Higham UB rounding margins (MPS-safe without float64)."""
    if x.device.type == "mps":
        xf = x.to(torch.float32).abs()
        m = xf.amax(dim=-1, keepdim=True)
        safe_m = torch.where(m > 0.0, m, torch.ones_like(m))
        scaled = xf / safe_m
        # +1e-4 outward safety factor compensates float32 norm accumulation on MPS
        return (m.squeeze(-1) * torch.sqrt((scaled * scaled).sum(dim=-1))) * 1.0001
    return x.to(torch.float64).norm(dim=-1)


def _matmul_dtype_for_device(device: torch.device) -> torch.dtype:
    """Choose fast overflow-safe matmul dtype for int8-box / int8-key dot products."""
    if device.type == "cuda":
        if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
            return torch.bfloat16
        return torch.float32
    return torch.float32


def _alloc_host_array(
    shape: tuple[int, ...],
    dtype: torch.dtype,
    *,
    pin_memory: bool,
) -> tuple[torch.Tensor, np.ndarray]:
    """Allocate a contiguous host tensor (optionally CUDA-pinned) and its zero-copy numpy view."""
    use_pin = bool(pin_memory and torch.cuda.is_available())
    t = torch.empty(shape, dtype=dtype, device="cpu", pin_memory=use_pin)
    return t, t.numpy()


def _normalize_2d_latent(x: torch.Tensor, dim: int) -> torch.Tensor:
    """Normalize `(L, D)`, `(1, L, D)`, or `(1, 1, L, D)` latent tensor to 2D `(L, D)`."""
    if x.ndim == 2:
        out = x
    elif x.ndim == 3:
        if x.shape[0] != 1:
            raise ValueError(f"Expected batch size 1 for MLA cache update, got shape {tuple(x.shape)}")
        out = x[0]
    elif x.ndim == 4:
        if x.shape[0] != 1 or x.shape[1] != 1:
            raise ValueError(f"Expected shape (1, 1, L, D), got {tuple(x.shape)}")
        out = x[0, 0]
    else:
        raise ValueError(f"Unsupported latent rank {x.ndim} for shape {tuple(x.shape)}")
    if out.shape[-1] != dim:
        raise ValueError(f"Expected latent dim {dim}, got {out.shape[-1]}")
    return out


def _flatten_queries_by_pos(
    q_nope_abs: torch.Tensor,
    q_pe: torch.Tensor,
    d_c: int,
    d_pe: int,
) -> tuple[torch.Tensor, torch.Tensor, int, int]:
    """Flatten queries to `(L_q * H, D)` grouped by query position so rows `[t*H:(t+1)*H]` belong to query `t`."""
    qa = q_nope_abs.detach()
    qp = q_pe.detach()
    if qa.ndim == 4:
        if qa.shape[0] != 1 or qp.shape[0] != 1:
            raise ValueError(f"Expected batch size 1 for MLA cold query, got {tuple(qa.shape)}")
        qa = qa[0]
        qp = qp[0]
    if qa.ndim == 3:
        H, L_q, dc = qa.shape
        if dc != d_c or qp.shape != (H, L_q, d_pe):
            raise ValueError(
                f"Query shape mismatch: q_nope_abs={tuple(qa.shape)}, q_pe={tuple(qp.shape)}, "
                f"expected ({H}, {L_q}, {d_c}) and ({H}, {L_q}, {d_pe})"
            )
        qc_2 = qa.transpose(0, 1).contiguous().reshape(L_q * H, d_c)
        qp_2 = qp.transpose(0, 1).contiguous().reshape(L_q * H, d_pe)
        return qc_2, qp_2, int(H), int(L_q)
    if qa.ndim == 2:
        nq, dc = qa.shape
        if dc != d_c or qp.shape != (nq, d_pe):
            raise ValueError(
                f"Query shape mismatch: q_nope_abs={tuple(qa.shape)}, q_pe={tuple(qp.shape)}"
            )
        return qa.contiguous(), qp.contiguous(), int(nq), 1
    raise ValueError(f"Unsupported query rank {qa.ndim} for shape {tuple(qa.shape)}")


# ---------------------------------------------------------------------------
# Exact Absorbed-MLA Attention
# ---------------------------------------------------------------------------


def torch_mla_absorbed_attention(
    q_nope_abs: torch.Tensor,
    q_pe: torch.Tensor,
    c_kv: torch.Tensor,
    k_pe: torch.Tensor,
    scale: float,
    mask: Optional[str | torch.Tensor] = None,
    per_query_mask: Optional[torch.Tensor] = None,
    latent_residual: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
) -> torch.Tensor:
    """Exact absorbed-space MLA attention in PyTorch:

        out_latent = softmax((q_nope_abs @ c_KV^T + q_pe @ k_pe^T) * scale + mask) @ c_KV

    Accepts 4D `(B, H, L, d_c)` / `(B, H, L, d_pe)` or 3D `(H, L, d_c)` /
    `(H, L, d_pe)` queries paired with `c_kv` of shape `(B, 1, T, d_c)`,
    `(B, T, d_c)`, `(1, T, d_c)`, or `(T, d_c)` (and matching `k_pe`).
    Dot products and softmax run in float32 for exact numerical parity; output
    is cast back to `q_nope_abs.dtype`.

    Automatically honors per-query candidate masks attached to `c_kv` by
    `TorchHorizonMLACache.fetch_active_latents` (or passed via `per_query_mask`)
    so multi-query cold retrieval remains strictly causal.
    """
    orig_dtype = q_nope_abs.dtype
    if per_query_mask is None:
        per_query_mask = getattr(c_kv, "_hkv_per_query_mask", None)

    squeeze_batch = False
    if q_nope_abs.ndim == 3:
        squeeze_batch = True
        q_c = q_nope_abs.unsqueeze(0)
        q_p = q_pe.unsqueeze(0)
    elif q_nope_abs.ndim == 4:
        q_c = q_nope_abs
        q_p = q_pe
    else:
        raise ValueError(f"Expected 3D or 4D q_nope_abs, got shape {tuple(q_nope_abs.shape)}")

    B, H, L, d_c = q_c.shape

    if c_kv.ndim == 2:
        c_4 = c_kv.unsqueeze(0).unsqueeze(0)
        p_4 = k_pe.unsqueeze(0).unsqueeze(0)
    elif c_kv.ndim == 3:
        if c_kv.shape[0] == B:
            c_4 = c_kv.unsqueeze(1)
            p_4 = k_pe.unsqueeze(1)
        else:
            c_4 = c_kv.unsqueeze(0)
            p_4 = k_pe.unsqueeze(0)
    elif c_kv.ndim == 4:
        c_4 = c_kv
        p_4 = k_pe
    else:
        raise ValueError(f"Expected 2D/3D/4D c_kv, got shape {tuple(c_kv.shape)}")

    T = int(c_4.shape[-2])
    if T == 0:
        out = torch.zeros((B, H, L, d_c), device=q_c.device, dtype=orig_dtype)
        return out[0] if squeeze_batch else out

    qc_f = q_c.to(torch.float32)
    qp_f = q_p.to(torch.float32)
    cf = c_4.to(device=q_c.device, dtype=torch.float32)
    pf = p_4.to(device=q_c.device, dtype=torch.float32)

    # Normalize mask once so both untiled and tiled paths share identical mask semantics:
    # non-floating masks (bool OR integer 0/1 padding masks like [[1, 0]]) are ALWAYS validity masks,
    # never additive biases (even when B == L == 1!).
    norm_mask_str: Optional[str] = None
    norm_mask_t: Optional[torch.Tensor] = None
    if mask is not None:
        if isinstance(mask, str):
            if mask != "causal":
                raise ValueError(f"Unsupported string mask: {mask!r}")
            norm_mask_str = "causal"
        elif isinstance(mask, torch.Tensor):
            m = mask.to(device=q_c.device)
            if not m.is_floating_point():
                m = m != 0
            if m.ndim == 2:
                if m.shape == (B, T) and (m.dtype == torch.bool and (L != B or L == 1)):
                    m = m[:, None, None, :]
                elif m.shape == (L, T):
                    m = m[None, None, :, :]
                elif m.shape == (B, T):
                    m = m[:, None, None, :]
                else:
                    raise ValueError(f"Unsupported 2D attention mask shape {tuple(m.shape)} for B={B}, L={L}, T={T}")
            elif m.ndim == 3:
                m = m[:, None, :, :]
            elif m.ndim != 4:
                raise ValueError(f"Unsupported attention mask rank {m.ndim}; expected 2D, 3D, or 4D.")
            norm_mask_t = m
        else:
            raise ValueError(f"Unsupported mask type: {type(mask).__name__}")

    norm_pq: Optional[torch.Tensor] = None
    if isinstance(per_query_mask, torch.Tensor):
        pq = per_query_mask.to(device=q_c.device)
        if not pq.is_floating_point():
            pq = pq != 0
        if pq.ndim == 2 and pq.shape == (L, T):
            norm_pq = pq[None, None, :, :]
        elif pq.ndim == 4 and pq.shape[-2:] == (L, T):
            norm_pq = pq

    def _run_tile(s0: int, s1: int) -> torch.Tensor:
        q_len = s1 - s0
        # For pure causal masking, slice K/V prefix up to (T - L + s1) to cut FLOPs & memory in half!
        k_lim = (T - L + s1) if (norm_mask_str == "causal" and norm_mask_t is None and norm_pq is None) else T
        cf_sl = cf[:, :, :k_lim]
        pf_sl = pf[:, :, :k_lim]
        sc = (
            torch.matmul(qc_f[:, :, s0:s1], cf_sl.transpose(-1, -2))
            + torch.matmul(qp_f[:, :, s0:s1], pf_sl.transpose(-1, -2))
        ) * float(scale)

        if norm_mask_str == "causal" and L > 1:
            q_idx = torch.arange(T - L + s0, T - L + s1, device=q_c.device, dtype=torch.int64)[:, None]
            k_idx = torch.arange(k_lim, device=q_c.device, dtype=torch.int64)[None, :]
            sc = sc.masked_fill(~(k_idx <= q_idx)[None, None, :, :], float("-inf"))

        if norm_mask_t is not None:
            mt = norm_mask_t[:, :, s0:s1, :k_lim] if norm_mask_t.shape[-2] == L else norm_mask_t[:, :, :, :k_lim]
            if mt.dtype == torch.bool:
                sc = sc.masked_fill(~mt, float("-inf"))
            else:
                sc = sc + mt.to(torch.float32)

        if norm_pq is not None:
            pqt = norm_pq[:, :, s0:s1, :k_lim]
            if pqt.dtype == torch.bool:
                sc = sc.masked_fill(~pqt, float("-inf"))
            else:
                sc = sc + pqt.to(torch.float32)

        if latent_residual is None:
            probs = F.softmax(sc, dim=-1, dtype=torch.float32)
            all_masked = ~torch.isfinite(sc).any(dim=-1, keepdim=True)
            if all_masked.any():
                probs = torch.where(all_masked, torch.zeros_like(probs), probs)
            return torch.matmul(probs, cf_sl).to(orig_dtype)

        res_c_raw, res_lz_raw = latent_residual
        r_c = res_c_raw.to(device=q_c.device, dtype=torch.float32)
        r_lz = res_lz_raw.to(device=q_c.device, dtype=torch.float32)
        if r_c.ndim == 2:
            r_c = r_c[None, :, None, :]
        elif r_c.ndim == 3:
            r_c = r_c[None, :, :, :]
        if r_c.shape[-2] == L and q_len != L:
            r_c = r_c[:, :, s0:s1, :]
        if r_lz.ndim == 1:
            r_lz = r_lz[None, :, None, None]
        elif r_lz.ndim == 2:
            r_lz = r_lz[None, :, :, None]
        elif r_lz.ndim == 3:
            r_lz = r_lz[None, :, :, :]
        if r_lz.shape[-2] == L and q_len != L:
            r_lz = r_lz[:, :, s0:s1, :]

        any_valid = torch.isfinite(sc).any(dim=-1, keepdim=True)
        safe_sc = torch.where(any_valid, sc, torch.zeros_like(sc))
        m_e = safe_sc.max(dim=-1, keepdim=True).values
        exp_e = torch.where(any_valid, torch.exp(safe_sc - m_e), torch.zeros_like(safe_sc))
        z_e = exp_e.sum(dim=-1, keepdim=True)
        num_e = torch.matmul(exp_e, cf_sl)

        valid_res = torch.isfinite(r_lz) & any_valid
        safe_lz = torch.where(valid_res, r_lz, m_e)
        m_both = torch.maximum(m_e, safe_lz)
        scale_e = torch.exp(m_e - m_both)
        w_e = z_e * scale_e
        w_r = torch.where(valid_res, torch.exp(safe_lz - m_both), torch.zeros_like(m_both))
        den = torch.clamp(w_e + w_r, min=1e-30)
        out_f32 = (num_e * scale_e + r_c * w_r) / den
        out_f32 = torch.where(any_valid, out_f32, torch.zeros_like(out_f32))
        return out_f32.to(orig_dtype)

    # Bound transient score matrix to O(H * 128 * T) even on the very first large prefill call!
    q_tile = 128
    if L > q_tile:
        out = torch.cat([_run_tile(s0, min(s0 + q_tile, L)) for s0 in range(0, L, q_tile)], dim=2)
    else:
        out = _run_tile(0, L)
    return out[0] if squeeze_batch else out


# ---------------------------------------------------------------------------
# Single-Layer O(1)-VRAM & O(1)-Host-RAM Persistent NVMe MLA Cache
# ---------------------------------------------------------------------------


class TorchHorizonMLACache:
    """Strictly O(1)-VRAM & O(1)-Host-RAM persistent NVMe Direct-I/O cache for one MLA layer.

    Memory tiers (100% mathematically disjoint across `[0, offset)`):
      - `L0` sinks: first `sink` tokens in `dtype` on `device`.
      - `L4` cold archive: `[sink, max(sink, offset - hot_window))` in packed
        `B=16` `int8` blocks + exact `[floor(min), ceil(max)]` box index on NVMe
        Direct-I/O (`F_NOCACHE` on macOS, `O_RDWR` + `posix_fadvise(DONTNEED)` on
        Linux) OR optional pinned Host RAM (`disk_path=None`).
      - `L1_hot` ring: most recent `hot_window` post-sink tokens in `dtype` on `device`.
    """

    def __init__(
        self,
        kv_lora_rank: int = 512,
        qk_rope_head_dim: int = 64,
        *,
        sink: int = 16,
        hot_window: int = 512,
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.bfloat16,
        disk_path: Optional[str | Path] = None,
        pin_memory: bool = True,
        box_block_size: int = 16,
        box_top_blocks: int = 48,
        top_tokens: int = 256,
        k_per_query: int = 32,
        expand_lo: int = -1,
        expand_hi: int = 4,
        max_l4_tokens: int = 2048,
        max_cand_blocks: int = 0,
        refresh_interval: int = 16,
        refresh_phase: int = 0,
        async_prefetch: bool = True,
        box_scan_device: str = "auto",
        score_device: str = "auto",
        evict_box_page_cache: bool = True,
        sbox_size: int = 8,
        box_index_mode: str = "disk",
        sbox_top_superboxes: int = 0,
        tier_policy: str = "nvme",
        host_ram_budget_mib: Optional[float] = None,
        use_o_direct: bool | str = False,
        unlink_on_close: bool = True,
        encrypt_l4: bool = False,
        encryption_key: Optional[bytes | bytearray | memoryview | str] = None,
        value_residual: bool = False,
        cold_quant: str = "int8",
        _session_cipher: Optional[Any] = None,
        _layer_cipher: Optional[Any] = None,
        _open_existing: bool = False,
    ):
        self.kv_lora_rank = int(kv_lora_rank)
        self.qk_rope_head_dim = int(qk_rope_head_dim)
        self.d_c = self.kv_lora_rank
        self.d_pe = self.qk_rope_head_dim
        self.sink = max(0, int(sink))
        self.hot_window = max(0, int(hot_window))
        self.device = torch.device(device)
        self.dtype = dtype
        self.pin_memory = bool(pin_memory)
        self.box_block_size = max(1, int(box_block_size))
        self.box_top_blocks = int(box_top_blocks)
        self.top_tokens = int(top_tokens)
        self.k_per_query = int(k_per_query)
        self.expand_lo = int(expand_lo)
        self.expand_hi = int(expand_hi)
        self.max_l4_tokens = max(16, int(max_l4_tokens))
        self.max_cand_blocks = max(0, int(max_cand_blocks))
        self.refresh_interval = max(1, int(refresh_interval))
        self.refresh_phase = int(refresh_phase) % self.refresh_interval if self.refresh_interval > 1 else 0
        self.async_prefetch = bool(async_prefetch)
        self.box_scan_device = str(box_scan_device)
        self.score_device = str(score_device)
        self.evict_box_page_cache = bool(evict_box_page_cache)
        eff_sbox = int(sbox_size)
        self.sbox_size: int = eff_sbox if eff_sbox > 1 else 0
        self.tier_policy: str = _normalize_tier_policy(tier_policy)
        self.host_ram_budget_mib: Optional[float] = _normalize_host_ram_budget_mib(host_ram_budget_mib)
        self._ram_budget_bytes: int = _budget_mib_to_bytes(self.host_ram_budget_mib)
        self.use_o_direct: bool | str = _normalize_use_o_direct(use_o_direct)
        eff_idx_mode = str(box_index_mode).strip().lower()
        if eff_idx_mode not in _VALID_BOX_INDEX_MODES:
            raise ValueError(
                f"Unsupported box_index_mode={box_index_mode!r}; expected 'disk', 'ram', 'gpu', or 'auto'."
            )
        self._box_index_mode_config: str = eff_idx_mode
        if eff_idx_mode == "auto":
            if (
                self.tier_policy in ("ram_first", "auto")
                and self.host_ram_budget_mib is not None
                and self.host_ram_budget_mib > 0.0
            ):
                self.box_index_mode: str = "ram"
            else:
                self.box_index_mode = "disk"
        else:
            self.box_index_mode = eff_idx_mode
        self.sbox_top_superboxes: int = max(0, int(sbox_top_superboxes))
        self.disk_path = Path(disk_path) if disk_path is not None else None
        self._unlink_on_close = bool(unlink_on_close)
        self._spill_disk_path: Optional[Path] = None
        self._spill_unlink_on_close: bool = False
        self._hydrated_from_saved: bool = False
        self._dio_by_fd: dict[int, Any] = {}

        # Counters
        self.offset: int = 0
        self.n_sink: int = 0
        self.hot_len: int = 0
        self.hot_head: int = 0

        # Strictly O(1) preallocated GPU/target-device state: L0 sinks + L1_hot ring
        self.sink_c = torch.zeros((self.sink, self.d_c), device=self.device, dtype=self.dtype)
        self.sink_pe = torch.zeros((self.sink, self.d_pe), device=self.device, dtype=self.dtype)
        self.sink_pos = torch.full((self.sink,), -1, device=self.device, dtype=torch.int32)

        self.hot_c = torch.zeros((self.hot_window, self.d_c), device=self.device, dtype=self.dtype)
        self.hot_pe = torch.zeros((self.hot_window, self.d_pe), device=self.device, dtype=self.dtype)
        self.hot_pos = torch.full((self.hot_window,), -1, device=self.device, dtype=torch.int32)

        # Transient single-token decode working set (reused for refresh_interval steps)
        self._dec_c: Optional[torch.Tensor] = None
        self._dec_pe: Optional[torch.Tensor] = None
        self._dec_pos: Optional[torch.Tensor] = None
        self._dec_age: int = 0
        self.value_residual: bool = bool(value_residual)
        self.cold_quant: str = _normalize_cold_quant(cold_quant)
        self._wht_bits: int = 4 if self.cold_quant == "wht4" else (3 if self.cold_quant == "wht3" else 0)
        self._rc_wht: int = 0
        self._rp_wht: int = 0
        self._mu_c: Optional[np.ndarray] = None
        self._mu_pe: Optional[np.ndarray] = None
        self._dec_res_c: Optional[torch.Tensor] = None
        self._dec_res_pe: Optional[torch.Tensor] = None
        self._dec_res_log_z: Optional[torch.Tensor] = None
        self._dec_res_log_neff: Optional[torch.Tensor] = None
        self._dec_res_fresh: bool = False
        self._last_sel_cold_idx: Optional[np.ndarray] = None

        # Double-buffered async background NVMe prefetch state & telemetry
        self._pending_prefetch: Optional[concurrent.futures.Future] = None
        self._settled_prefetch: Optional[tuple[Any, ...]] = None
        self._gen_pin: Optional[SessionGenerationPin] = None
        self._refresh_count: int = 0
        self._sync_refresh_count: int = 0
        self._async_prefetch_submits: int = 0
        self._async_prefetch_hits: int = 0
        self._async_prefetch_wait_ms: float = 0.0
        self._async_prefetch_last_wait_ms: float = 0.0

        # Packed B-token block + exact min-max bounding box layouts
        B, dc, dpe = self.box_block_size, self.d_c, self.d_pe
        self._tok_bytes: int = dc + dpe + 8  # int8 c + int8 pe + fp16 cs + fp16 ps + int32 pos
        self._pcie_tok_int8_bytes: int = dc + dpe + 4  # int8 c + int8 pe + fp16 cs + fp16 ps
        self._blk_dtype = np.dtype(
            [
                ("c", np.int8, (B, dc)),
                ("pe", np.int8, (B, dpe)),
                ("cs", np.float16, (B,)),
                ("ps", np.float16, (B,)),
                ("pos", np.int32, (B,)),
            ],
            align=False,
        )
        if self._wht_bits > 0:
            from horizonkv.wht_quant import wht_any_record_bytes

            self._rc_wht = wht_any_record_bytes(dc, self._wht_bits)
            self._rp_wht = wht_any_record_bytes(dpe, self._wht_bits)
            self._disk_blk_dtype = np.dtype(
                [
                    ("c_wht", np.uint8, (B, self._rc_wht)),
                    ("pe_wht", np.uint8, (B, self._rp_wht)),
                    ("pos", np.int32, (B,)),
                ],
                align=False,
            )
        else:
            self._disk_blk_dtype = self._blk_dtype
        self._box_dtype = np.dtype(
            [
                ("c_min", np.int8, (dc,)),
                ("c_max", np.int8, (dc,)),
                ("pe_min", np.int8, (dpe,)),
                ("pe_max", np.int8, (dpe,)),
                ("c_scale", np.float16),
                ("pe_scale", np.float16),
            ],
            align=False,
        )
        self._blk_bytes: int = int(self._disk_blk_dtype.itemsize)
        self._box_bytes: int = int(self._box_dtype.itemsize)

        # Optional hardware-accelerated per-session AES-256-GCM AEAD L4 encryption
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
        self._disk_blk_bytes: int = (
            self._layer_cipher.disk_record_bytes(self._blk_bytes) if self._layer_cipher is not None else self._blk_bytes
        )
        self._disk_box_bytes: int = (
            self._layer_cipher.disk_record_bytes(self._box_bytes) if self._layer_cipher is not None else self._box_bytes
        )

        # RAM-mode (optionally CUDA-pinned) cold buffers (unused in NVMe mode)
        self._ram_cap: int = 0
        self._ram_c_t: Optional[torch.Tensor] = None
        self._ram_pe_t: Optional[torch.Tensor] = None
        self._ram_cs_t: Optional[torch.Tensor] = None
        self._ram_ps_t: Optional[torch.Tensor] = None
        self._ram_pos_t: Optional[torch.Tensor] = None
        self._ram_c: Optional[np.ndarray] = None
        self._ram_pe: Optional[np.ndarray] = None
        self._ram_cs: Optional[np.ndarray] = None
        self._ram_ps: Optional[np.ndarray] = None
        self._ram_pos: Optional[np.ndarray] = None
        self._ram_boxes: Optional[np.ndarray] = None
        self._ram_boxes_n: int = 0
        self._ram_sboxes: Optional[np.ndarray] = None
        self._ram_sboxes_n: int = 0

        # NVMe Direct-I/O state
        self._n_cold: int = 0
        self._n_blocks: int = 0
        self._n_sboxes: int = 0
        self._tail_n: int = 0
        self._blk_fd: int = -1
        self._box_fd: int = -1
        self._sbox_fd: int = -1
        self._blk_file: Optional[Path] = None
        self._box_file: Optional[Path] = None
        self._sbox_file: Optional[Path] = None
        self._base_readonly: bool = False
        self._base_n_blocks: int = 0
        self._base_n_sboxes: int = 0
        self._delta_blk_fd: int = -1
        self._delta_box_fd: int = -1
        self._delta_sbox_fd: int = -1
        self._delta_blk_file: Optional[Path] = None
        self._delta_box_file: Optional[Path] = None
        self._delta_sbox_file: Optional[Path] = None
        self._delta_session_cipher: Optional[Any] = None
        self._delta_layer_cipher: Optional[Any] = None
        self._bytes_since_linux_sync: int = 0

        # Tiny O(1) Super-Box tail buffer (< sbox_size L1 boxes, ~9 KiB)
        self._sbox_tail_boxes: Optional[np.ndarray] = None
        self._sbox_tail_n: int = 0
        self._sbox_tail_loaded: bool = True

        # Optional resident index cache (`box_index_mode="ram"` or `"gpu"`), honestly accounted
        self._res_index_kind: Optional[str] = None
        self._res_index_count: int = 0
        self._res_ram_buf: Optional[np.ndarray] = None
        self._res_gpu_tensors: Optional[tuple[torch.Tensor, ...]] = None

        self._tail_c: Optional[np.ndarray] = None
        self._tail_pe: Optional[np.ndarray] = None
        self._tail_cs: Optional[np.ndarray] = None
        self._tail_ps: Optional[np.ndarray] = None
        self._tail_pos: Optional[np.ndarray] = None

        # Reusable CUDA pinned H2D/D2H staging buffers & background Linux periodic flush state
        self._bg_flush_fut: Optional[concurrent.futures.Future] = None
        self._cuda_h2d_cap: int = 0
        self._cuda_h2d_c: Optional[torch.Tensor] = None
        self._cuda_h2d_pe: Optional[torch.Tensor] = None
        self._cuda_h2d_cs: Optional[torch.Tensor] = None
        self._cuda_h2d_ps: Optional[torch.Tensor] = None
        self._cuda_h2d_pos: Optional[torch.Tensor] = None
        self._cuda_h2d_ev: Optional[torch.cuda.Event] = None
        self._cuda_h2d_in_use: bool = False
        self._cuda_d2h_cap: int = 0
        self._cuda_d2h_c: Optional[torch.Tensor] = None
        self._cuda_d2h_pe: Optional[torch.Tensor] = None
        self._cuda_d2h_cs: Optional[torch.Tensor] = None
        self._cuda_d2h_ps: Optional[torch.Tensor] = None
        self._cuda_d2h_pos: Optional[torch.Tensor] = None

        # Per-query telemetry (populated on every query_cold call)
        self.last_query_stats: dict[str, int | float] = {}

        if self.disk_path is not None and not _open_existing:
            if (
                self.tier_policy in ("ram_first", "auto")
                and self._ram_budget_bytes > 0
            ):
                self._spill_disk_path = Path(self.disk_path)
                self.is_disk: bool = False
            else:
                self.is_disk = True
                self._open_disk_files(self.disk_path, truncate=True)
        elif self.disk_path is not None and _open_existing:
            self.is_disk = True
        else:
            self.is_disk = False

    # ------------------------------------------------------------------
    # Properties & resource lifecycle
    # ------------------------------------------------------------------

    @property
    def active_tier(self) -> str:
        """Current active cold storage tier: `'ram'`, `'nvme_ram_index'`, or `'nvme_disk'`."""
        if not self.is_disk:
            return "ram"
        if self.box_index_mode == "ram":
            return "nvme_ram_index"
        return "nvme_disk"

    @property
    def o_direct_active(self) -> bool:
        """True if at least one open NVMe file descriptor is currently using Linux kernel O_DIRECT."""
        return any(bool(getattr(dio, "is_o_direct", False)) for dio in self._dio_by_fd.values())

    @property
    def n_cold(self) -> int:
        return int(self._n_cold)

    @property
    def n_blocks(self) -> int:
        return int(self._n_blocks)

    @property
    def n_sboxes(self) -> int:
        return int(self._n_sboxes)

    def _has_sbox_active(self) -> bool:
        return bool(self.is_disk and self.sbox_size > 1 and (self._sbox_fd >= 0 or self._delta_sbox_fd >= 0))

    @property
    def hot_start(self) -> int:
        if self.hot_len == 0:
            return self.offset
        return int(self.hot_pos[self.hot_head].item())

    def _init_tail_buffers(self) -> None:
        B, dc, dpe = self.box_block_size, self.d_c, self.d_pe
        self._tail_c = np.empty((B, dc), dtype=np.int8)
        self._tail_pe = np.empty((B, dpe), dtype=np.int8)
        self._tail_cs = np.empty((B,), dtype=np.float16)
        self._tail_ps = np.empty((B,), dtype=np.float16)
        self._tail_pos = np.full((B,), -1, dtype=np.int32)
        if self.sbox_size > 1:
            self._sbox_tail_boxes = np.empty((self.sbox_size,), dtype=self._box_dtype)
        else:
            self._sbox_tail_boxes = None
        self._sbox_tail_n = 0
        self._sbox_tail_loaded = True

    def _should_use_direct_io(self, parent_dir: Path) -> bool:
        if self.use_o_direct is False or not _IS_LINUX:
            return False
        try:
            from horizonkv.direct_io import supports_o_direct

            parent_dir.mkdir(parents=True, exist_ok=True)
            return bool(supports_o_direct(parent_dir))
        except Exception:
            return False

    def _open_layer_fd(
        self,
        path: Path,
        *,
        readonly: bool,
        truncate: bool,
        drop_cache: bool,
        allow_o_direct: bool,
    ) -> int:
        if allow_o_direct:
            from horizonkv.direct_io import DirectIOFile

            dio = DirectIOFile(path, read_only=readonly, truncate=truncate, use_o_direct=True)
            fd = int(dio.fd)
            self._dio_by_fd[fd] = dio
            return fd
        if readonly:
            fd = _open_tracked(path, os.O_RDONLY)
        else:
            flags = os.O_CREAT | os.O_RDWR | (os.O_TRUNC if truncate else 0)
            fd = _open_tracked(path, flags, 0o600)
        if drop_cache:
            _enable_direct_io_hints(fd)
        return fd

    def _close_layer_fd(self, fd: int, *, sync: bool = False, drop_cache: bool = True) -> None:
        if fd < 0:
            return
        dio = self._dio_by_fd.pop(fd, None)
        if dio is not None:
            if sync and not dio.read_only:
                try:
                    dio.fdatasync()
                except Exception:
                    pass
            try:
                dio.close()
            except Exception:
                pass
            return
        if sync:
            _fdatasync_and_drop_cache(fd, drop_cache=drop_cache)
        try:
            _close_tracked(fd)
        except Exception:
            pass

    def _fd_pwrite(
        self,
        fd: int,
        data: bytes | memoryview,
        offset: int,
        *,
        drop_cache: bool = True,
    ) -> int:
        dio = self._dio_by_fd.get(fd)
        if dio is not None:
            return int(dio.pwrite(data, offset, drop_cache=drop_cache))
        return _pwrite_all(fd, data, offset, drop_cache=drop_cache)

    def _fd_pread(
        self,
        fd: int,
        size: int,
        offset: int,
        *,
        drop_cache: bool = True,
        parallel: bool = True,
    ) -> bytes:
        dio = self._dio_by_fd.get(fd)
        if dio is not None:
            return dio.pread(size, offset, drop_cache=drop_cache)
        return _pread_all(fd, size, offset, drop_cache=drop_cache, parallel=parallel)

    def _fd_fdatasync(self, fd: int, *, drop_cache: bool = True) -> None:
        if fd < 0:
            return
        dio = self._dio_by_fd.get(fd)
        if dio is not None:
            if not dio.read_only:
                try:
                    dio.fdatasync()
                except Exception:
                    pass
            return
        _fdatasync_and_drop_cache(fd, drop_cache=drop_cache)

    def _fd_ftruncate(self, fd: int, new_size: int) -> None:
        if fd < 0:
            return
        dio = self._dio_by_fd.get(fd)
        if dio is not None:
            with dio._write_lock:
                os.ftruncate(fd, new_size)
                dio._logical_size = int(new_size)
            return
        os.ftruncate(fd, new_size)

    def _open_disk_files(
        self,
        path: Path,
        *,
        truncate: bool,
        readonly: bool = False,
        blk_file: Optional[Path] = None,
        box_file: Optional[Path] = None,
        sbox_file: Optional[Path] = None,
    ) -> None:
        _ensure_nofile(4096)
        self._blk_file = blk_file if blk_file is not None else Path(f"{path}.mla.blk")
        self._box_file = box_file if box_file is not None else Path(f"{path}.mla.box")
        self._sbox_file = (
            sbox_file
            if sbox_file is not None
            else (Path(f"{path}.mla.sbox") if self.sbox_size > 1 else None)
        )
        self._base_readonly = bool(readonly)
        allow_o_direct = self._should_use_direct_io(self._blk_file.parent)
        if readonly:
            if self._blk_file.exists():
                self._blk_fd = self._open_layer_fd(
                    self._blk_file,
                    readonly=True,
                    truncate=False,
                    drop_cache=True,
                    allow_o_direct=allow_o_direct,
                )
            if self._box_file.exists():
                self._box_fd = self._open_layer_fd(
                    self._box_file,
                    readonly=True,
                    truncate=False,
                    drop_cache=self.evict_box_page_cache,
                    allow_o_direct=allow_o_direct,
                )
            if self._sbox_file is not None and self._sbox_file.exists():
                self._sbox_fd = self._open_layer_fd(
                    self._sbox_file,
                    readonly=True,
                    truncate=False,
                    drop_cache=self.evict_box_page_cache,
                    allow_o_direct=allow_o_direct,
                )
        else:
            self._blk_file.parent.mkdir(parents=True, exist_ok=True)
            self._box_file.parent.mkdir(parents=True, exist_ok=True)
            self._blk_fd = self._open_layer_fd(
                self._blk_file,
                readonly=False,
                truncate=truncate,
                drop_cache=True,
                allow_o_direct=allow_o_direct,
            )
            self._box_fd = self._open_layer_fd(
                self._box_file,
                readonly=False,
                truncate=truncate,
                drop_cache=self.evict_box_page_cache,
                allow_o_direct=allow_o_direct,
            )
            if self._sbox_file is not None:
                self._sbox_file.parent.mkdir(parents=True, exist_ok=True)
                self._sbox_fd = self._open_layer_fd(
                    self._sbox_file,
                    readonly=False,
                    truncate=truncate,
                    drop_cache=self.evict_box_page_cache,
                    allow_o_direct=allow_o_direct,
                )
        self._init_tail_buffers()

    def _ensure_delta_files(self) -> None:
        """Lazily open isolated append-only delta files so resumed session snapshots remain immutable."""
        need_sbox = self.sbox_size > 1 and (self._sbox_fd >= 0 or self._base_n_blocks == 0)
        if (
            self._delta_blk_fd >= 0
            and self._delta_box_fd >= 0
            and (not need_sbox or self._delta_sbox_fd >= 0)
        ):
            return
        _ensure_nofile(4096)
        tag = f".hkv_delta_{os.getpid()}_{uuid.uuid4().hex[:8]}"
        parent = self._blk_file.parent if self._blk_file is not None else Path(tempfile.gettempdir())

        def _open_trio(root_dir: Path) -> tuple[Path, Path, Optional[Path], int, int, int]:
            root_dir.mkdir(parents=True, exist_ok=True)
            d_blk = root_dir / f"{tag}.mla.blk"
            d_box = root_dir / f"{tag}.mla.box"
            d_sbox = (root_dir / f"{tag}.mla.sbox") if need_sbox else None
            allow_dio = self._should_use_direct_io(root_dir)
            bfd = self._open_layer_fd(
                d_blk, readonly=False, truncate=True, drop_cache=True, allow_o_direct=allow_dio
            )
            xfd = -1
            sfd = -1
            try:
                xfd = self._open_layer_fd(
                    d_box,
                    readonly=False,
                    truncate=True,
                    drop_cache=self.evict_box_page_cache,
                    allow_o_direct=allow_dio,
                )
                if d_sbox is not None:
                    sfd = self._open_layer_fd(
                        d_sbox,
                        readonly=False,
                        truncate=True,
                        drop_cache=self.evict_box_page_cache,
                        allow_o_direct=allow_dio,
                    )
                return d_blk, d_box, d_sbox, bfd, xfd, sfd
            except Exception:
                if sfd >= 0:
                    self._close_layer_fd(sfd, sync=False)
                if xfd >= 0:
                    self._close_layer_fd(xfd, sync=False)
                self._close_layer_fd(bfd, sync=False)
                d_blk.unlink(missing_ok=True)
                d_box.unlink(missing_ok=True)
                if d_sbox is not None:
                    d_sbox.unlink(missing_ok=True)
                raise

        try:
            d_blk, d_box, d_sbox, bfd, xfd, sfd = _open_trio(parent)
        except OSError:
            d_blk, d_box, d_sbox, bfd, xfd, sfd = _open_trio(Path(tempfile.gettempdir()))
        self._delta_blk_file = d_blk
        self._delta_box_file = d_box
        self._delta_sbox_file = d_sbox
        self._delta_blk_fd = bfd
        self._delta_box_fd = xfd
        self._delta_sbox_fd = sfd
        if self._layer_cipher is not None and self._delta_layer_cipher is None:
            from horizonkv.crypto import L4SessionCipher

            # Dedicated fresh ephemeral key+salt for delta overlay files so multiple resumed
            # sessions from the same saved snapshot NEVER reuse a GCM nonce!
            self._delta_session_cipher = L4SessionCipher(master_key=None, ephemeral=True)
            self._delta_layer_cipher = self._delta_session_cipher.for_layer(self._layer_cipher.layer_idx)

    def _drain_bg_flush(self) -> None:
        fut = getattr(self, "_bg_flush_fut", None)
        if fut is not None:
            self._bg_flush_fut = None
            concurrent.futures.wait([fut])
            try:
                fut.result()
            except Exception:
                pass

    def _submit_bg_flush(self) -> None:
        prev = getattr(self, "_bg_flush_fut", None)
        if prev is not None and not prev.done():
            return
        targets: list[tuple[int, bool]] = []
        if not self._base_readonly:
            if self._blk_fd >= 0 and self._blk_fd not in self._dio_by_fd:
                targets.append((self._blk_fd, True))
            if self._box_fd >= 0 and self._box_fd not in self._dio_by_fd:
                targets.append((self._box_fd, self.evict_box_page_cache))
            if self._sbox_fd >= 0 and self._sbox_fd not in self._dio_by_fd:
                targets.append((self._sbox_fd, self.evict_box_page_cache))
        if self._delta_blk_fd >= 0 and self._delta_blk_fd not in self._dio_by_fd:
            targets.append((self._delta_blk_fd, True))
        if self._delta_box_fd >= 0 and self._delta_box_fd not in self._dio_by_fd:
            targets.append((self._delta_box_fd, self.evict_box_page_cache))
        if self._delta_sbox_fd >= 0 and self._delta_sbox_fd not in self._dio_by_fd:
            targets.append((self._delta_sbox_fd, self.evict_box_page_cache))
        if not targets:
            return

        def _do_bg_flush() -> None:
            for fd, drop in targets:
                _fdatasync_and_drop_cache(fd, drop_cache=drop)

        self._bg_flush_fut = _get_nvme_pool().submit(_do_bg_flush)

    def flush(self) -> None:
        """Flush NVMe file descriptors and evict Linux OS page cache."""
        self._drain_bg_flush()
        if not self._base_readonly:
            if self._blk_fd >= 0:
                self._fd_fdatasync(self._blk_fd, drop_cache=True)
            if self._box_fd >= 0:
                self._fd_fdatasync(self._box_fd, drop_cache=self.evict_box_page_cache)
            if self._sbox_fd >= 0:
                self._fd_fdatasync(self._sbox_fd, drop_cache=self.evict_box_page_cache)
        else:
            if self._blk_fd >= 0 and self._blk_fd not in self._dio_by_fd:
                _fadvise_dontneed(self._blk_fd, 0, 0)
            if self._box_fd >= 0 and self.evict_box_page_cache and self._box_fd not in self._dio_by_fd:
                _fadvise_dontneed(self._box_fd, 0, 0)
            if self._sbox_fd >= 0 and self.evict_box_page_cache and self._sbox_fd not in self._dio_by_fd:
                _fadvise_dontneed(self._sbox_fd, 0, 0)
        if self._delta_blk_fd >= 0:
            self._fd_fdatasync(self._delta_blk_fd, drop_cache=True)
        if self._delta_box_fd >= 0:
            self._fd_fdatasync(self._delta_box_fd, drop_cache=self.evict_box_page_cache)
        if self._delta_sbox_fd >= 0:
            self._fd_fdatasync(self._delta_sbox_fd, drop_cache=self.evict_box_page_cache)
        self._bytes_since_linux_sync = 0

    def _wait_prefetch_preserve(self) -> None:
        """Wait for any in-flight background NVMe prefetch to finish, clearing `_pending_prefetch`
        while preserving its settled selection in `_settled_prefetch` so `save_session()` is
        transparent to the continuing live handle!"""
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
        """Cancel or wait for any in-flight background NVMe prefetch so no pread outlives this call."""
        self._settled_prefetch = None
        fut = getattr(self, "_pending_prefetch", None)
        self._pending_prefetch = None
        if fut is not None:
            if not fut.cancel():
                concurrent.futures.wait([fut])
                try:
                    fut.result()
                except Exception as exc:
                    if type(exc).__name__ in ("L4IntegrityError", "L4ShreddedError"):
                        raise

    def close(self) -> None:
        """Close NVMe file descriptors; unlinks base files only if `unlink_on_close=True`."""
        self._drain_prefetch()
        self._drain_bg_flush()
        self._cuda_h2d_c = None
        self._cuda_h2d_pe = None
        self._cuda_h2d_cs = None
        self._cuda_h2d_ps = None
        self._cuda_h2d_pos = None
        self._cuda_h2d_cap = 0
        self._cuda_h2d_in_use = False
        self._cuda_d2h_c = None
        self._cuda_d2h_pe = None
        self._cuda_d2h_cs = None
        self._cuda_d2h_ps = None
        self._cuda_d2h_pos = None
        self._cuda_d2h_cap = 0
        self._invalidate_resident_index()
        self._ram_boxes = None
        self._ram_boxes_n = 0
        self._ram_sboxes = None
        self._ram_sboxes_n = 0
        unlink_base = bool(self._unlink_on_close or self._spill_unlink_on_close)
        for attr, drop_cache, is_ro in (
            ("_blk_fd", True, self._base_readonly),
            ("_box_fd", self.evict_box_page_cache, self._base_readonly),
            ("_sbox_fd", self.evict_box_page_cache, self._base_readonly),
            ("_delta_blk_fd", True, False),
            ("_delta_box_fd", self.evict_box_page_cache, False),
            ("_delta_sbox_fd", self.evict_box_page_cache, False),
        ):
            fd = getattr(self, attr, -1)
            if fd >= 0:
                need_sync = bool(_IS_LINUX and not is_ro and not unlink_base)
                self._close_layer_fd(fd, sync=need_sync, drop_cache=drop_cache)
                setattr(self, attr, -1)
        for leftover_fd in list(self._dio_by_fd.keys()):
            self._close_layer_fd(leftover_fd, sync=False)
        for p in (self._delta_blk_file, self._delta_box_file, self._delta_sbox_file):
            if p is not None:
                try:
                    p.unlink(missing_ok=True)
                except Exception:
                    pass
        self._delta_blk_file = None
        self._delta_box_file = None
        self._delta_sbox_file = None
        if unlink_base:
            for p in (self._blk_file, self._box_file, self._sbox_file):
                if p is not None:
                    try:
                        p.unlink(missing_ok=True)
                    except Exception:
                        pass
            if self._spill_disk_path is not None:
                for suffix in (".mla.blk", ".mla.box", ".mla.sbox"):
                    try:
                        Path(f"{self._spill_disk_path}{suffix}").unlink(missing_ok=True)
                    except Exception:
                        pass
        # Crypto-shred / release per-session AEAD keys AFTER prefetch drained & FDs closed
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

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def __enter__(self) -> "TorchHorizonMLACache":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    # ------------------------------------------------------------------
    # Memory & disk accounting (100% honest)
    # ------------------------------------------------------------------

    def hot_kv_bytes(self) -> int:
        """Exact byte count of persistent O(1) L0 sink + L1_hot ring tensors on `self.device`."""
        total = (
            self.sink_c.numel() * self.sink_c.element_size()
            + self.sink_pe.numel() * self.sink_pe.element_size()
            + self.sink_pos.numel() * self.sink_pos.element_size()
            + self.hot_c.numel() * self.hot_c.element_size()
            + self.hot_pe.numel() * self.hot_pe.element_size()
            + self.hot_pos.numel() * self.hot_pos.element_size()
        )
        return int(total)

    def working_set_bytes(self) -> int:
        """Exact byte count of live decode L4 working-set tensors (`_dec_c`, `_dec_pe`, `_dec_pos`) on `self.device`."""
        total = 0
        for t in (self._dec_c, self._dec_pe, self._dec_pos):
            if t is not None:
                total += t.numel() * t.element_size()
        return int(total)

    def resident_index_bytes(self) -> int:
        """Exact byte count of resident RAM/GPU box/sbox index (0 in default `box_index_mode='disk'`)."""
        if not self.is_disk:
            return int((self._ram_boxes_n + self._ram_sboxes_n) * self._box_bytes)
        if self.box_index_mode == "ram" and self._res_ram_buf is not None:
            return int(self._res_ram_buf.nbytes)
        if self.box_index_mode == "gpu" and self._res_gpu_tensors is not None:
            return int(sum(t.numel() * t.element_size() for t in self._res_gpu_tensors))
        return 0

    def gpu_kv_bytes(self) -> int:
        """True total active KV (+ resident GPU index, if enabled) bytes on `self.device`."""
        extra = self.resident_index_bytes() if (self.is_disk and self.box_index_mode == "gpu") else 0
        return self.hot_kv_bytes() + self.working_set_bytes() + extra

    def host_bytes(self) -> int:
        """Exact byte count of cold archive (+ resident RAM index, if enabled) in Host RAM."""
        if self.is_disk:
            extra = self.resident_index_bytes() if self.box_index_mode == "ram" else 0
            return int(self._tail_n * self._tok_bytes) + extra
        return int(self._n_cold * self._tok_bytes) + self.resident_index_bytes()

    def ram_archive_capacity_bytes(self) -> int:
        """Exact allocated byte capacity of retained Host-RAM cold archive and index buffers."""
        if self.is_disk:
            extra = self.resident_index_bytes() if self.box_index_mode == "ram" else 0
            return int(self._tail_n * self._tok_bytes) + extra
        cap_tok = int(self._ram_cap * self._tok_bytes)
        cap_box = int(len(self._ram_boxes) * self._box_bytes) if self._ram_boxes is not None else 0
        cap_sbox = int(len(self._ram_sboxes) * self._box_bytes) if self._ram_sboxes is not None else 0
        return cap_tok + cap_box + cap_sbox

    def _ram_budget_active(self) -> bool:
        return self._spill_disk_path is not None and self._ram_budget_bytes > 0

    def _ram_index_capacity_bytes(self) -> int:
        cap_box = int(len(self._ram_boxes) * self._box_bytes) if self._ram_boxes is not None else 0
        cap_sbox = int(len(self._ram_sboxes) * self._box_bytes) if self._ram_sboxes is not None else 0
        return cap_box + cap_sbox

    def _est_lazy_ram_index_bytes(self, n_rows: int) -> int:
        if self.box_top_blocks <= 0 or n_rows <= 0:
            return 0
        nb = int(n_rows) // self.box_block_size
        nsb = (nb // self.sbox_size) if self.sbox_size > 1 else 0
        return int((nb + nsb) * self._box_bytes)

    def _can_retain_resident_ram_index(self, count: int) -> bool:
        if self.box_index_mode != "ram":
            return False
        if self._ram_budget_bytes > 0 and (
            self._box_index_mode_config == "auto" or self.tier_policy in ("auto", "ram_first")
        ):
            need_bytes = int(count) * self._box_bytes + int(self._tail_n) * self._tok_bytes
            if need_bytes > self._ram_budget_bytes:
                return False
        return True

    def blk_disk_bytes(self) -> int:
        """Exact byte count of packed B-token blocks stored on NVMe (0 in RAM mode)."""
        if not self.is_disk:
            return 0
        return int(self._n_blocks * self._disk_blk_bytes)

    def box_disk_bytes(self) -> int:
        """Exact byte count of min-max bounding box index stored on NVMe (0 in RAM mode)."""
        if not self.is_disk:
            return 0
        return int(self._n_blocks * self._disk_box_bytes)

    def sbox_disk_bytes(self) -> int:
        """Exact byte count of Level-2 Super-Box index stored on NVMe (0 when disabled or in RAM mode)."""
        if not self.is_disk or not self._has_sbox_active():
            return 0
        return int(self._n_sboxes * self._disk_box_bytes)

    def disk_bytes(self) -> int:
        """Total byte count (`.blk` + `.box` + `.sbox`) stored on NVMe (0 in RAM mode)."""
        return self.blk_disk_bytes() + self.box_disk_bytes() + self.sbox_disk_bytes()

    def stats(self) -> dict[str, Any]:
        """Return live cache, memory, refresh-staggering, and async-prefetch telemetry."""
        return {
            "offset": self.offset,
            "n_sink": self.n_sink,
            "hot_len": self.hot_len,
            "n_cold": self._n_cold,
            "n_blocks": self._n_blocks,
            "n_sboxes": self._n_sboxes,
            "sbox_size": self.sbox_size,
            "box_index_mode": self.box_index_mode,
            "tier_policy": self.tier_policy,
            "active_tier": self.active_tier,
            "host_ram_budget_mib": self.host_ram_budget_mib,
            "use_o_direct": self.use_o_direct,
            "o_direct_active": self.o_direct_active,
            "tail_n": self._tail_n,
            "refresh_interval": self.refresh_interval,
            "refresh_phase": self.refresh_phase,
            "async_prefetch": self.async_prefetch,
            "encrypt_l4": self.encrypt_l4,
            "cold_quant": self.cold_quant,
            "value_residual": self.value_residual,
            "refresh_count": self._refresh_count,
            "sync_refresh_count": self._sync_refresh_count,
            "async_prefetch_submits": self._async_prefetch_submits,
            "async_prefetch_hits": self._async_prefetch_hits,
            "async_prefetch_wait_ms": round(self._async_prefetch_wait_ms, 4),
            "async_prefetch_last_wait_ms": round(self._async_prefetch_last_wait_ms, 4),
            "prefetch_pending": self._pending_prefetch is not None,
            "hot_kv_bytes": self.hot_kv_bytes(),
            "working_set_bytes": self.working_set_bytes(),
            "resident_index_bytes": self.resident_index_bytes(),
            "gpu_kv_bytes": self.gpu_kv_bytes(),
            "host_bytes": self.host_bytes(),
            "ram_archive_capacity_bytes": self.ram_archive_capacity_bytes(),
            "blk_disk_bytes": self.blk_disk_bytes(),
            "box_disk_bytes": self.box_disk_bytes(),
            "sbox_disk_bytes": self.sbox_disk_bytes(),
            "disk_bytes": self.disk_bytes(),
        }

    # ------------------------------------------------------------------
    # Internal RAM / NVMe cold-block storage
    # ------------------------------------------------------------------

    def _ensure_ram_cap(self, need: int, *, exact: bool = False) -> None:
        if need <= self._ram_cap:
            return
        if exact:
            new_cap = int(need)
        else:
            new_cap = max(512, self._ram_cap * 2)
            while new_cap < need:
                new_cap *= 2
            if self._ram_budget_active():
                # Reserve proportional capacity for lazy `.mla.box` + `.mla.sbox` RAM indexes so
                # doubling never starves DC-Box pruning on subsequent queries within the budget.
                eff_per_tok = float(self._tok_bytes) + float(self._box_bytes) / float(self.box_block_size)
                if self.sbox_size > 1:
                    eff_per_tok += float(self._box_bytes) / float(self.box_block_size * self.sbox_size)
                max_tok_with_idx = int(self._ram_budget_bytes // eff_per_tok)
                if need <= max_tok_with_idx:
                    max_tok_cap = max_tok_with_idx
                else:
                    cur_idx_cap = self._ram_index_capacity_bytes()
                    max_tok_cap = max(need, (self._ram_budget_bytes - cur_idx_cap) // self._tok_bytes)
                new_cap = min(new_cap, max_tok_cap)
        c_t, c_np = _alloc_host_array((new_cap, self.d_c), torch.int8, pin_memory=self.pin_memory)
        pe_t, pe_np = _alloc_host_array((new_cap, self.d_pe), torch.int8, pin_memory=self.pin_memory)
        cs_t, cs_np = _alloc_host_array((new_cap,), torch.float16, pin_memory=self.pin_memory)
        ps_t, ps_np = _alloc_host_array((new_cap,), torch.float16, pin_memory=self.pin_memory)
        pos_t, pos_np = _alloc_host_array((new_cap,), torch.int32, pin_memory=self.pin_memory)
        pos_np[:] = -1
        if self._n_cold > 0 and self._ram_c is not None:
            n = self._n_cold
            c_np[:n] = self._ram_c[:n]
            pe_np[:n] = self._ram_pe[:n]
            cs_np[:n] = self._ram_cs[:n]
            ps_np[:n] = self._ram_ps[:n]
            pos_np[:n] = self._ram_pos[:n]
        self._ram_c_t, self._ram_c = c_t, c_np
        self._ram_pe_t, self._ram_pe = pe_t, pe_np
        self._ram_cs_t, self._ram_cs = cs_t, cs_np
        self._ram_ps_t, self._ram_ps = ps_t, ps_np
        self._ram_pos_t, self._ram_pos = pos_t, pos_np
        self._ram_cap = new_cap

    def _ensure_ram_boxes_synced(self) -> None:
        """Lazily build/sync RAM-resident Level-1 `.mla.box` and Level-2 `.mla.sbox` indexes for RAM-tier DC-Box pruning."""
        if self.is_disk:
            return
        B = self.box_block_size
        S = self.sbox_size
        nb = self._n_cold // B
        n_sb_target = (nb // S) if S > 1 else 0
        budget_rem_bytes: Optional[int] = (
            max(0, self._ram_budget_bytes - self._ram_cap * self._tok_bytes)
            if self._ram_budget_active()
            else None
        )
        if nb < self._ram_boxes_n:
            self._ram_boxes_n = nb
        if nb > self._ram_boxes_n:
            if self._ram_boxes is None or len(self._ram_boxes) < nb:
                new_cap = max(256, (len(self._ram_boxes) * 2) if self._ram_boxes is not None else 256)
                while new_cap < nb:
                    new_cap *= 2
                if budget_rem_bytes is not None:
                    cur_sbox_slots = max(n_sb_target, len(self._ram_sboxes) if self._ram_sboxes is not None else 0)
                    max_box_slots = max(nb, (budget_rem_bytes - cur_sbox_slots * self._box_bytes) // self._box_bytes)
                    new_cap = min(new_cap, max_box_slots)
                arr = np.empty((new_cap,), dtype=self._box_dtype)
                if self._ram_boxes_n > 0 and self._ram_boxes is not None:
                    arr[: self._ram_boxes_n] = self._ram_boxes[: self._ram_boxes_n]
                self._ram_boxes = arr
            assert self._ram_c is not None and self._ram_pe is not None
            assert self._ram_cs is not None and self._ram_ps is not None
            sub = 2048
            b0 = self._ram_boxes_n
            while b0 < nb:
                b1 = min(b0 + sub, nb)
                cnt = b1 - b0
                t0, t1 = b0 * B, b1 * B
                c_s = self._ram_c[t0:t1].reshape(cnt, B, self.d_c)
                pe_s = self._ram_pe[t0:t1].reshape(cnt, B, self.d_pe)
                cs_s = self._ram_cs[t0:t1].reshape(cnt, B)
                ps_s = self._ram_ps[t0:t1].reshape(cnt, B)
                c_min, c_max, c_scale = _compute_box_bounds(c_s, cs_s)
                pe_min, pe_max, pe_scale = _compute_box_bounds(pe_s, ps_s)
                dst = self._ram_boxes[b0:b1]
                dst["c_min"] = c_min
                dst["c_max"] = c_max
                dst["pe_min"] = pe_min
                dst["pe_max"] = pe_max
                dst["c_scale"] = c_scale
                dst["pe_scale"] = pe_scale
                b0 = b1
            self._ram_boxes_n = nb

        if S > 1:
            n_sb = n_sb_target
            if n_sb < self._ram_sboxes_n:
                self._ram_sboxes_n = n_sb
            if n_sb > self._ram_sboxes_n:
                if self._ram_sboxes is None or len(self._ram_sboxes) < n_sb:
                    new_cap = max(64, (len(self._ram_sboxes) * 2) if self._ram_sboxes is not None else 64)
                    while new_cap < n_sb:
                        new_cap *= 2
                    if budget_rem_bytes is not None:
                        box_cap_bytes = (len(self._ram_boxes) if self._ram_boxes is not None else 0) * self._box_bytes
                        max_sb_slots = max(n_sb, (budget_rem_bytes - box_cap_bytes) // self._box_bytes)
                        new_cap = min(new_cap, max_sb_slots)
                    sarr = np.empty((new_cap,), dtype=self._box_dtype)
                    if self._ram_sboxes_n > 0 and self._ram_sboxes is not None:
                        sarr[: self._ram_sboxes_n] = self._ram_sboxes[: self._ram_sboxes_n]
                    self._ram_sboxes = sarr
                assert self._ram_boxes is not None
                sb0 = self._ram_sboxes_n
                self._ram_sboxes[sb0:n_sb] = _aggregate_superboxes(
                    self._ram_boxes[sb0 * S : n_sb * S], S
                )
                self._ram_sboxes_n = n_sb
        else:
            self._ram_sboxes_n = 0

    def _invalidate_resident_index(self) -> None:
        self._res_index_kind = None
        self._res_index_count = 0
        self._res_ram_buf = None
        self._res_gpu_tensors = None

    def _ensure_sbox_tail_loaded(self, cur_n_blocks: int) -> None:
        if self._sbox_tail_loaded or self.sbox_size <= 1 or self._sbox_tail_boxes is None:
            return
        S = self.sbox_size
        base_b0 = self._n_sboxes * S
        rem = cur_n_blocks - base_b0
        if rem > 0:
            raw = self._pread_box_range(base_b0, rem)
            self._sbox_tail_boxes[:rem] = np.frombuffer(raw, dtype=self._box_dtype, count=rem)
            self._sbox_tail_n = rem
        else:
            self._sbox_tail_n = 0
        self._sbox_tail_loaded = True

    def _append_sboxes_from_l1(
        self,
        boxes: np.ndarray,
        prev_n_blocks: int,
        active_cipher: Optional[Any],
    ) -> int:
        """Append completed Level-2 Super-Boxes (groups of `sbox_size` L1 boxes) to `.mla.sbox`."""
        if not self._has_sbox_active() or self.sbox_size <= 1 or self._sbox_tail_boxes is None:
            return 0
        S = self.sbox_size
        self._ensure_sbox_tail_loaded(prev_n_blocks)
        if self._sbox_tail_n > 0:
            all_boxes = np.concatenate([self._sbox_tail_boxes[: self._sbox_tail_n], boxes], axis=0)
        else:
            all_boxes = boxes
        tot = int(all_boxes.shape[0])
        n_full = tot // S
        rem = tot % S
        written = 0
        if n_full > 0:
            sboxes = _aggregate_superboxes(all_boxes[: n_full * S], S)
            if active_cipher is not None:
                sbox_payload: bytes | memoryview = active_cipher.encrypt_records(
                    "sbox", self._n_sboxes, memoryview(sboxes).tobytes(), self._box_bytes
                )
            else:
                sbox_payload = memoryview(sboxes)
            if self._base_readonly:
                local_sb = self._n_sboxes - self._base_n_sboxes
                written = self._fd_pwrite(
                    self._delta_sbox_fd,
                    sbox_payload,
                    local_sb * self._disk_box_bytes,
                    drop_cache=self.evict_box_page_cache,
                )
            else:
                written = self._fd_pwrite(
                    self._sbox_fd,
                    sbox_payload,
                    self._n_sboxes * self._disk_box_bytes,
                    drop_cache=self.evict_box_page_cache,
                )
            self._n_sboxes += n_full
        if rem > 0:
            self._sbox_tail_boxes[:rem] = all_boxes[n_full * S :]
        self._sbox_tail_n = rem
        return written

    def _pack_blocks_and_boxes(
        self,
        c_s: np.ndarray,    # (cnt, B, d_c) int8
        pe_s: np.ndarray,   # (cnt, B, d_pe) int8
        cs_s: np.ndarray,   # (cnt, B) float16
        ps_s: np.ndarray,   # (cnt, B) float16
        pos_s: np.ndarray,  # (cnt, B) int32
    ) -> tuple[np.ndarray, np.ndarray]:
        """Pack `(cnt, B)` int8 rows into `self._disk_blk_dtype` (int8 or WHT-4/3) + sound `_box_dtype`."""
        cnt = int(c_s.shape[0])
        B = self.box_block_size
        if self._wht_bits == 0:
            blks = np.empty((cnt,), dtype=self._blk_dtype)
            blks["c"] = c_s
            blks["pe"] = pe_s
            blks["cs"] = cs_s
            blks["ps"] = ps_s
            blks["pos"] = pos_s
            c_min, c_max, c_scale = _compute_box_bounds(c_s, cs_s)
            pe_min, pe_max, pe_scale = _compute_box_bounds(pe_s, ps_s)
        else:
            from horizonkv.wht_quant import wht_dequantize_any, wht_quantize_any

            c_f32 = (c_s.astype(np.float32) * cs_s.astype(np.float32)[:, :, None]).reshape(cnt * B, self.d_c)
            pe_f32 = (pe_s.astype(np.float32) * ps_s.astype(np.float32)[:, :, None]).reshape(cnt * B, self.d_pe)
            if self._mu_c is None:
                n_cal = min(cnt * B, 64)
                self._mu_c = c_f32[:n_cal].mean(axis=0, dtype=np.float64).astype(np.float32)
                self._mu_pe = pe_f32[:n_cal].mean(axis=0, dtype=np.float64).astype(np.float32)
            c_wht = wht_quantize_any(c_f32 - self._mu_c[None, :], bits=self._wht_bits)
            pe_wht = wht_quantize_any(pe_f32 - self._mu_pe[None, :], bits=self._wht_bits)

            blks = np.empty((cnt,), dtype=self._disk_blk_dtype)
            blks["c_wht"] = c_wht.reshape(cnt, B, self._rc_wht)
            blks["pe_wht"] = pe_wht.reshape(cnt, B, self._rp_wht)
            blks["pos"] = pos_s

            c_rec = wht_dequantize_any(c_wht, dim=self.d_c, bits=self._wht_bits) + self._mu_c[None, :]
            pe_rec = wht_dequantize_any(pe_wht, dim=self.d_pe, bits=self._wht_bits) + self._mu_pe[None, :]
            c64 = c_rec.astype(np.float64).reshape(cnt, B, self.d_c)
            p64 = pe_rec.astype(np.float64).reshape(cnt, B, self.d_pe)
            c_min, c_max, c_scale = _pack_minmax_bounds(c64.min(axis=1), c64.max(axis=1))
            pe_min, pe_max, pe_scale = _pack_minmax_bounds(p64.min(axis=1), p64.max(axis=1))

        boxes = np.empty((cnt,), dtype=self._box_dtype)
        boxes["c_min"] = c_min
        boxes["c_max"] = c_max
        boxes["pe_min"] = pe_min
        boxes["pe_max"] = pe_max
        boxes["c_scale"] = c_scale
        boxes["pe_scale"] = pe_scale
        return blks, boxes

    def _decode_disk_blocks_raw(self, raw: bytes, cnt: int) -> np.ndarray:
        """Decode `cnt` raw `_disk_blk_dtype` records into in-memory `self._blk_dtype`."""
        if self._wht_bits == 0:
            return np.frombuffer(raw, dtype=self._blk_dtype, count=cnt)
        from horizonkv.wht_quant import wht_dequantize_any

        B = self.box_block_size
        warr = np.frombuffer(raw, dtype=self._disk_blk_dtype, count=cnt)
        c_rec = wht_dequantize_any(warr["c_wht"].reshape(cnt * B, self._rc_wht), dim=self.d_c, bits=self._wht_bits)
        pe_rec = wht_dequantize_any(warr["pe_wht"].reshape(cnt * B, self._rp_wht), dim=self.d_pe, bits=self._wht_bits)
        if self._mu_c is not None:
            c_rec = c_rec + self._mu_c[None, :]
        if self._mu_pe is not None:
            pe_rec = pe_rec + self._mu_pe[None, :]
        c_i8, cs_f16 = _quant_int8_rows_np(c_rec)
        pe_i8, ps_f16 = _quant_int8_rows_np(pe_rec)
        out = np.empty((cnt,), dtype=self._blk_dtype)
        out["c"] = c_i8.reshape(cnt, B, self.d_c)
        out["pe"] = pe_i8.reshape(cnt, B, self.d_pe)
        out["cs"] = cs_f16.reshape(cnt, B)
        out["ps"] = ps_f16.reshape(cnt, B)
        out["pos"] = warr["pos"]
        return out

    def _pread_blk_range_raw_disk(self, b0: int, cnt: int) -> bytes:
        """Read (and decrypt) contiguous plaintext `_disk_blk_dtype` range `[b0, b0 + cnt)` across base + delta."""
        if cnt <= 0:
            return b""
        bsz = self._disk_blk_bytes
        if not self._base_readonly or self._delta_blk_fd < 0 or (b0 + cnt) <= self._base_n_blocks:
            raw = self._fd_pread(self._blk_fd, cnt * bsz, b0 * bsz, drop_cache=True)
            if self._layer_cipher is not None:
                return self._layer_cipher.decrypt_records("blk", b0, raw, self._blk_bytes)
            return raw
        if b0 >= self._base_n_blocks:
            local_b0 = b0 - self._base_n_blocks
            raw = self._fd_pread(self._delta_blk_fd, cnt * bsz, local_b0 * bsz, drop_cache=True)
            if self._delta_layer_cipher is not None:
                return self._delta_layer_cipher.decrypt_records("blk", b0, raw, self._blk_bytes)
            return raw
        n_base = self._base_n_blocks - b0
        n_delta = cnt - n_base
        raw_base = self._fd_pread(self._blk_fd, n_base * bsz, b0 * bsz, drop_cache=True)
        raw_delta = self._fd_pread(self._delta_blk_fd, n_delta * bsz, 0, drop_cache=True)
        if self._layer_cipher is not None:
            raw_base = self._layer_cipher.decrypt_records("blk", b0, raw_base, self._blk_bytes)
        if self._delta_layer_cipher is not None:
            raw_delta = self._delta_layer_cipher.decrypt_records(
                "blk", self._base_n_blocks, raw_delta, self._blk_bytes
            )
        return raw_base + raw_delta

    def _write_blocks_disk(
        self,
        c_b: np.ndarray,    # (nb, B, d_c) int8
        pe_b: np.ndarray,   # (nb, B, d_pe) int8
        cs_b: np.ndarray,   # (nb, B) float16
        ps_b: np.ndarray,   # (nb, B) float16
        pos_b: np.ndarray,  # (nb, B) int32
    ) -> None:
        nb = int(c_b.shape[0])
        if nb == 0:
            return
        # Write in bounded sub-batches of 2048 blocks so transient RAM stays small even for huge chunks
        sub_batch = 2048
        for s0 in range(0, nb, sub_batch):
            s1 = min(s0 + sub_batch, nb)
            cnt = s1 - s0
            blks, boxes = self._pack_blocks_and_boxes(
                c_b[s0:s1], pe_b[s0:s1], cs_b[s0:s1], ps_b[s0:s1], pos_b[s0:s1]
            )

            if self._base_readonly:
                self._ensure_delta_files()
                active_cipher = self._delta_layer_cipher
            else:
                active_cipher = self._layer_cipher

            if active_cipher is not None:
                blk_payload: bytes | memoryview = active_cipher.encrypt_records(
                    "blk", self._n_blocks, memoryview(blks).tobytes(), self._blk_bytes
                )
                box_payload: bytes | memoryview = active_cipher.encrypt_records(
                    "box", self._n_blocks, memoryview(boxes).tobytes(), self._box_bytes
                )
            else:
                blk_payload = memoryview(blks)
                box_payload = memoryview(boxes)

            prev_nb = self._n_blocks
            if self._base_readonly:
                local_blk = self._n_blocks - self._base_n_blocks
                w1 = self._fd_pwrite(
                    self._delta_blk_fd, blk_payload, local_blk * self._disk_blk_bytes, drop_cache=True
                )
                w2 = self._fd_pwrite(
                    self._delta_box_fd,
                    box_payload,
                    local_blk * self._disk_box_bytes,
                    drop_cache=self.evict_box_page_cache,
                )
            else:
                blk_off = self._n_blocks * self._disk_blk_bytes
                box_off = self._n_blocks * self._disk_box_bytes
                w1 = self._fd_pwrite(self._blk_fd, blk_payload, blk_off, drop_cache=True)
                w2 = self._fd_pwrite(
                    self._box_fd, box_payload, box_off, drop_cache=self.evict_box_page_cache
                )
            self._n_blocks += cnt
            w3 = self._append_sboxes_from_l1(boxes, prev_nb, active_cipher)

            if _IS_LINUX and not self.o_direct_active:
                self._bytes_since_linux_sync += w1 + w2 + w3
                if self._bytes_since_linux_sync >= _LINUX_SYNC_INTERVAL_BYTES:
                    self._bytes_since_linux_sync = 0
                    self._submit_bg_flush()

    def _pread_sbox_range(self, sb0: int, cnt: int) -> bytes:
        """Read (and authenticate/decrypt if encrypted) contiguous super-box range `[sb0, sb0 + cnt)` across base + delta fds."""
        if cnt <= 0:
            return b""
        xsz = self._disk_box_bytes
        if not self._base_readonly or self._delta_sbox_fd < 0 or (sb0 + cnt) <= self._base_n_sboxes:
            raw = self._fd_pread(
                self._sbox_fd, cnt * xsz, sb0 * xsz, drop_cache=self.evict_box_page_cache
            )
            if self._layer_cipher is not None:
                return self._layer_cipher.decrypt_records("sbox", sb0, raw, self._box_bytes)
            return raw
        if sb0 >= self._base_n_sboxes:
            local_sb0 = sb0 - self._base_n_sboxes
            raw = self._fd_pread(
                self._delta_sbox_fd, cnt * xsz, local_sb0 * xsz, drop_cache=self.evict_box_page_cache
            )
            if self._delta_layer_cipher is not None:
                return self._delta_layer_cipher.decrypt_records("sbox", sb0, raw, self._box_bytes)
            return raw
        n_base = self._base_n_sboxes - sb0
        n_delta = cnt - n_base
        raw_base = self._fd_pread(
            self._sbox_fd, n_base * xsz, sb0 * xsz, drop_cache=self.evict_box_page_cache
        )
        raw_delta = self._fd_pread(
            self._delta_sbox_fd, n_delta * xsz, 0, drop_cache=self.evict_box_page_cache
        )
        if self._layer_cipher is not None:
            raw_base = self._layer_cipher.decrypt_records("sbox", sb0, raw_base, self._box_bytes)
        if self._delta_layer_cipher is not None:
            raw_delta = self._delta_layer_cipher.decrypt_records(
                "sbox", self._base_n_sboxes, raw_delta, self._box_bytes
            )
        return raw_base + raw_delta

    def _read_box_spans_disk(
        self,
        sbox_ids: np.ndarray,
        tail_b0: int,
        nb: int,
    ) -> tuple[np.ndarray, bytes, int]:
        """Coalesced QD=16 parallel NVMe read of Level-1 `.mla.box` spans for selected Super-Boxes + tail blocks."""
        S = self.sbox_size
        spans: list[tuple[int, int]] = []
        if sbox_ids.size > 0:
            sb_sorted = np.unique(sbox_ids).astype(np.int32)
            cur_lo = int(sb_sorted[0]) * S
            cur_hi = min(nb, cur_lo + S)
            for g in sb_sorted[1:].tolist():
                lo = g * S
                hi = min(nb, lo + S)
                if lo <= cur_hi:
                    cur_hi = max(cur_hi, hi)
                else:
                    spans.append((cur_lo, cur_hi))
                    cur_lo, cur_hi = lo, hi
            spans.append((cur_lo, cur_hi))
        if tail_b0 < nb:
            if spans and spans[-1][1] == tail_b0:
                spans[-1] = (spans[-1][0], nb)
            else:
                spans.append((tail_b0, nb))
        if not spans:
            return np.empty((0,), dtype=np.int32), b"", 0

        disk_xsz = self._disk_box_bytes
        total_blks = sum(hi - lo for lo, hi in spans)
        total_disk_bytes = total_blks * disk_xsz
        blk_ids = np.concatenate([np.arange(lo, hi, dtype=np.int32) for lo, hi in spans], axis=0)

        if len(spans) <= 2 or threading.current_thread().name.startswith("hkv-nvme"):
            parts = [self._pread_box_range(lo, hi - lo) for lo, hi in spans]
            return blk_ids, (parts[0] if len(parts) == 1 else b"".join(parts)), total_disk_bytes

        pool = _get_nvme_pool()
        futs = [pool.submit(self._pread_box_range, lo, hi - lo) for lo, hi in spans]
        concurrent.futures.wait(futs)
        parts = [f.result() for f in futs]
        return blk_ids, b"".join(parts), total_disk_bytes

    def _ensure_resident_index(self, kind: str, limit_count: int) -> tuple[int, int]:
        """Synchronize optional resident `"ram"` or `"gpu"` box/sbox index up to `limit_count`.

        Returns `(nvme_bytes_read, pcie_bytes_uploaded)` during this incremental sync (both 0 on warm hits).
        """
        if self.box_index_mode == "disk" or limit_count <= 0:
            return 0, 0
        if self._res_index_kind != kind or limit_count < self._res_index_count:
            self._invalidate_resident_index()
            self._res_index_kind = kind
        if limit_count == self._res_index_count:
            return 0, 0

        start = self._res_index_count
        add_cnt = limit_count - start
        raw = self._pread_sbox_range(start, add_cnt) if kind == "sbox" else self._pread_box_range(start, add_cnt)
        nvme_bytes = int(add_cnt * self._disk_box_bytes)

        if self.box_index_mode == "ram":
            chunk_u8 = np.frombuffer(raw, dtype=np.uint8).copy()
            if self._res_ram_buf is None or start == 0:
                self._res_ram_buf = chunk_u8
            else:
                self._res_ram_buf = np.concatenate([self._res_ram_buf, chunk_u8], axis=0)
            self._res_index_count = limit_count
            return nvme_bytes, 0

        # box_index_mode == "gpu": store compact int8 + fp16 + f64 abs-norms on self.device!
        boxes = np.frombuffer(raw, dtype=self._box_dtype, count=add_cnt)
        dev = self.device
        c_min = torch.from_numpy(np.ascontiguousarray(boxes["c_min"])).to(device=dev)
        c_max = torch.from_numpy(np.ascontiguousarray(boxes["c_max"])).to(device=dev)
        pe_min = torch.from_numpy(np.ascontiguousarray(boxes["pe_min"])).to(device=dev)
        pe_max = torch.from_numpy(np.ascontiguousarray(boxes["pe_max"])).to(device=dev)
        cs = torch.from_numpy(np.ascontiguousarray(boxes["c_scale"])).to(device=dev)
        ps = torch.from_numpy(np.ascontiguousarray(boxes["pe_scale"])).to(device=dev)
        norm_dt = _margin_norm_dtype(dev)
        c_abs_n = _safe_margin_l2_norm(torch.maximum(c_min.abs(), c_max.abs())) * cs.to(norm_dt)
        pe_abs_n = _safe_margin_l2_norm(torch.maximum(pe_min.abs(), pe_max.abs())) * ps.to(norm_dt)
        new_t = (c_min, c_max, pe_min, pe_max, cs, ps, c_abs_n, pe_abs_n)
        if self._res_gpu_tensors is None or start == 0:
            self._res_gpu_tensors = new_t
        else:
            self._res_gpu_tensors = tuple(
                torch.cat([old, add], dim=0) for old, add in zip(self._res_gpu_tensors, new_t)
            )
        self._res_index_count = limit_count
        return nvme_bytes, (int(add_cnt * self._box_bytes) if dev.type == "cuda" else 0)

    def _score_boxes_raw_cpu(
        self,
        qc_np: np.ndarray,
        qp_np: np.ndarray,
        raw_boxes: bytes | memoryview | np.ndarray,
        cnt: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Score `cnt` packed `_box_dtype` records on CPU via zero-unpack Zig SIMD (or NumPy fallback)."""
        if cnt <= 0:
            nq = int(qc_np.shape[0])
            return np.empty((nq, 0), dtype=np.float32), np.empty((nq, 0), dtype=np.float32)
        try:
            from horizonkv.native import native_dcbox_score_mla

            res = native_dcbox_score_mla(qc_np, qp_np, raw_boxes, self._box_bytes, cnt)
            if res is not None:
                return res
        except Exception:
            pass
        boxes = np.frombuffer(raw_boxes, dtype=self._box_dtype, count=cnt)
        qc_pos = np.maximum(qc_np, np.float32(0.0))
        qc_neg = np.minimum(qc_np, np.float32(0.0))
        qp_pos = np.maximum(qp_np, np.float32(0.0))
        qp_neg = np.minimum(qp_np, np.float32(0.0))
        qc_norm = np.linalg.norm(qc_np.astype(np.float64), axis=-1)
        qp_norm = np.linalg.norm(qp_np.astype(np.float64), axis=-1)
        c_dc = float((self.d_c + 4) * (2.0 ** -22))
        c_dp = float((self.d_pe + 4) * (2.0 ** -22))

        c_min = boxes["c_min"].astype(np.float32)
        c_max = boxes["c_max"].astype(np.float32)
        pe_min = boxes["pe_min"].astype(np.float32)
        pe_max = boxes["pe_max"].astype(np.float32)
        cs = boxes["c_scale"].astype(np.float32)
        ps = boxes["pe_scale"].astype(np.float32)

        ub_c = (qc_pos @ c_max.T + qc_neg @ c_min.T) * cs[None, :]
        ub_p = (qp_pos @ pe_max.T + qp_neg @ pe_min.T) * ps[None, :]
        c_abs_norm = np.linalg.norm(np.maximum(np.abs(c_min), np.abs(c_max)).astype(np.float64), axis=-1) * cs.astype(np.float64)
        pe_abs_norm = np.linalg.norm(np.maximum(np.abs(pe_min), np.abs(pe_max)).astype(np.float64), axis=-1) * ps.astype(np.float64)
        ub_margin = (
            c_dc * (qc_norm[:, None] * c_abs_norm[None, :])
            + c_dp * (qp_norm[:, None] * pe_abs_norm[None, :])
        ).astype(np.float32)
        ub = ub_c + ub_p + ub_margin
        c_mid = np.float32(0.5) * (c_min + c_max)
        pe_mid = np.float32(0.5) * (pe_min + pe_max)
        mid = (qc_np @ c_mid.T) * cs[None, :] + (qp_np @ pe_mid.T) * ps[None, :]
        return ub, mid

    def _pread_box_range(self, b0: int, cnt: int) -> bytes:
        """Read (and authenticate/decrypt if encrypted) contiguous box range `[b0, b0 + cnt)` across base + delta fds."""
        xsz = self._disk_box_bytes
        if not self._base_readonly or self._delta_box_fd < 0 or (b0 + cnt) <= self._base_n_blocks:
            raw = self._fd_pread(
                self._box_fd, cnt * xsz, b0 * xsz, drop_cache=self.evict_box_page_cache
            )
            if self._layer_cipher is not None:
                return self._layer_cipher.decrypt_records("box", b0, raw, self._box_bytes)
            return raw
        if b0 >= self._base_n_blocks:
            local_b0 = b0 - self._base_n_blocks
            raw = self._fd_pread(
                self._delta_box_fd, cnt * xsz, local_b0 * xsz, drop_cache=self.evict_box_page_cache
            )
            if self._delta_layer_cipher is not None:
                return self._delta_layer_cipher.decrypt_records("box", b0, raw, self._box_bytes)
            return raw
        n_base = self._base_n_blocks - b0
        n_delta = cnt - n_base
        raw_base = self._fd_pread(
            self._box_fd, n_base * xsz, b0 * xsz, drop_cache=self.evict_box_page_cache
        )
        raw_delta = self._fd_pread(
            self._delta_box_fd, n_delta * xsz, 0, drop_cache=self.evict_box_page_cache
        )
        if self._layer_cipher is not None:
            raw_base = self._layer_cipher.decrypt_records("box", b0, raw_base, self._box_bytes)
        if self._delta_layer_cipher is not None:
            raw_delta = self._delta_layer_cipher.decrypt_records(
                "box", self._base_n_blocks, raw_delta, self._box_bytes
            )
        return raw_base + raw_delta

    def _read_blocks_from_fd(
        self,
        fd: int,
        local_blk_ids: np.ndarray,
        *,
        global_offset: int = 0,
        layer_cipher: Optional[Any] = None,
    ) -> tuple[np.ndarray, int]:
        nb = int(local_blk_ids.shape[0])
        if nb == 0:
            return np.empty((0,), dtype=self._blk_dtype), 0
        out = np.empty((nb,), dtype=self._blk_dtype)
        starts = [0]
        for i in range(1, nb):
            if int(local_blk_ids[i]) != int(local_blk_ids[i - 1]) + 1:
                starts.append(i)
        starts.append(nb)

        bsz = self._disk_blk_bytes
        plain_bsz = self._blk_bytes
        lcipher = layer_cipher
        runs: list[tuple[int, int, int, int, int]] = []
        total_bytes = 0
        for r in range(len(starts) - 1):
            s0, s1 = starts[r], starts[r + 1]
            cnt = s1 - s0
            local_b0 = int(local_blk_ids[s0])
            off = local_b0 * bsz
            runs.append((s0, s1, cnt, off, global_offset + local_b0))
            total_bytes += cnt * bsz

        if len(runs) <= 2:
            for s0, s1, cnt, off, glob_b0 in runs:
                raw = self._fd_pread(fd, cnt * bsz, off, drop_cache=True, parallel=True)
                if lcipher is not None:
                    raw = lcipher.decrypt_records("blk", glob_b0, raw, plain_bsz)
                out[s0:s1] = self._decode_disk_blocks_raw(raw, cnt)
        else:
            pool = _get_nvme_pool()

            def _fetch_run(run: tuple[int, int, int, int, int]) -> tuple[int, int, np.ndarray]:
                s0, s1, cnt, off, glob_b0 = run
                raw = self._fd_pread(fd, cnt * bsz, off, drop_cache=True, parallel=False)
                if lcipher is not None:
                    raw = lcipher.decrypt_records("blk", glob_b0, raw, plain_bsz)
                return s0, s1, self._decode_disk_blocks_raw(raw, cnt)

            futs = [pool.submit(_fetch_run, run) for run in runs]
            # Wait for ALL workers before propagating any exception so fd is never closed mid-pread
            concurrent.futures.wait(futs)
            for f in futs:
                s0, s1, arr = f.result()
                out[s0:s1] = arr
        return out, total_bytes

    def _read_blocks_disk(self, blk_ids: np.ndarray) -> tuple[np.ndarray, int]:
        """Read sorted unique block IDs using coalesced (and QD=16 parallel) NVMe preads."""
        nb = int(blk_ids.shape[0])
        if nb == 0:
            return np.empty((0,), dtype=self._blk_dtype), 0
        if not self._base_readonly or self._delta_blk_fd < 0:
            return self._read_blocks_from_fd(
                self._blk_fd, blk_ids, global_offset=0, layer_cipher=self._layer_cipher
            )
        split = int(np.searchsorted(blk_ids, self._base_n_blocks))
        if split == nb:
            return self._read_blocks_from_fd(
                self._blk_fd, blk_ids, global_offset=0, layer_cipher=self._layer_cipher
            )
        if split == 0:
            return self._read_blocks_from_fd(
                self._delta_blk_fd,
                blk_ids - self._base_n_blocks,
                global_offset=self._base_n_blocks,
                layer_cipher=self._delta_layer_cipher,
            )
        base_arr, base_b = self._read_blocks_from_fd(
            self._blk_fd, blk_ids[:split], global_offset=0, layer_cipher=self._layer_cipher
        )
        delta_arr, delta_b = self._read_blocks_from_fd(
            self._delta_blk_fd,
            blk_ids[split:] - self._base_n_blocks,
            global_offset=self._base_n_blocks,
            layer_cipher=self._delta_layer_cipher,
        )
        return np.concatenate([base_arr, delta_arr], axis=0), base_b + delta_b

    def _spill_ram_to_disk(self, *, incoming_tokens: int = 0) -> None:
        """Lazily spill Host-RAM cold archive to NVMe Direct-I/O and free Host RAM buffers."""
        if self.is_disk or self._spill_disk_path is None:
            return
        self._drain_prefetch()
        self._drain_bg_flush()
        self._invalidate_resident_index()

        n_existing = int(self._n_cold)
        ram_tensors = (
            self._ram_c_t,
            self._ram_pe_t,
            self._ram_cs_t,
            self._ram_ps_t,
            self._ram_pos_t,
        )
        ram_c = self._ram_c[:n_existing] if (n_existing > 0 and self._ram_c is not None) else None
        ram_pe = self._ram_pe[:n_existing] if (n_existing > 0 and self._ram_pe is not None) else None
        ram_cs = self._ram_cs[:n_existing] if (n_existing > 0 and self._ram_cs is not None) else None
        ram_ps = self._ram_ps[:n_existing] if (n_existing > 0 and self._ram_ps is not None) else None
        ram_pos = self._ram_pos[:n_existing] if (n_existing > 0 and self._ram_pos is not None) else None

        # If hydrated from a saved encrypted session, fork a fresh salted cipher so spillover
        # blocks NEVER reuse a GCM nonce with the immutable saved session files!
        if self._hydrated_from_saved and self._session_cipher is not None and self._layer_cipher is not None:
            layer_idx = self._layer_cipher.layer_idx
            old_sc = self._session_cipher
            new_sc = old_sc.spawn_fork()
            self._session_cipher = new_sc
            self._layer_cipher = new_sc.for_layer(layer_idx)
            old_sc.release()

        spill_path = self._spill_disk_path
        if self._hydrated_from_saved:
            try:
                self._open_disk_files(spill_path, readonly=False, truncate=True)
            except OSError:
                spill_path = Path(tempfile.gettempdir()) / spill_path.name
                self._spill_disk_path = spill_path
                self._open_disk_files(spill_path, readonly=False, truncate=True)
        else:
            self._open_disk_files(spill_path, readonly=False, truncate=True)

        self.disk_path = spill_path
        self.is_disk = True
        self._base_readonly = False
        self._base_n_blocks = 0
        self._base_n_sboxes = 0
        self._n_blocks = 0
        self._n_sboxes = 0
        self._tail_n = 0
        self._n_cold = 0

        B = self.box_block_size
        if n_existing > 0 and ram_c is not None:
            assert ram_pe is not None and ram_cs is not None and ram_ps is not None and ram_pos is not None
            nb = n_existing // B
            rem = n_existing % B
            if nb > 0:
                n_fl = nb * B
                self._write_blocks_disk(
                    ram_c[:n_fl].reshape(nb, B, self.d_c),
                    ram_pe[:n_fl].reshape(nb, B, self.d_pe),
                    ram_cs[:n_fl].reshape(nb, B),
                    ram_ps[:n_fl].reshape(nb, B),
                    ram_pos[:n_fl].reshape(nb, B),
                )
            if rem > 0:
                n_fl = nb * B
                self._tail_c[:rem] = ram_c[n_fl:n_existing]
                self._tail_pe[:rem] = ram_pe[n_fl:n_existing]
                self._tail_cs[:rem] = ram_cs[n_fl:n_existing]
                self._tail_ps[:rem] = ram_ps[n_fl:n_existing]
                self._tail_pos[:rem] = ram_pos[n_fl:n_existing]
            self._tail_n = rem
            self._n_cold = self._n_blocks * B + self._tail_n

        # Free all Host-RAM cold buffers immediately
        del ram_c, ram_pe, ram_cs, ram_ps, ram_pos, ram_tensors
        self._ram_c_t = None
        self._ram_pe_t = None
        self._ram_cs_t = None
        self._ram_ps_t = None
        self._ram_pos_t = None
        self._ram_c = None
        self._ram_pe = None
        self._ram_cs = None
        self._ram_ps = None
        self._ram_pos = None
        self._ram_cap = 0
        self._ram_boxes = None
        self._ram_boxes_n = 0
        self._ram_sboxes = None
        self._ram_sboxes_n = 0

        # Adapt Stage-1 box/sbox index residency to the Host RAM budget (unless GPU index forced)
        if self._box_index_mode_config != "gpu":
            tot_est = n_existing + max(0, int(incoming_tokens))
            est_blocks = tot_est // B
            est_tail = tot_est % B
            has_sbox = self._has_sbox_active() and self.sbox_size > 1
            est_sboxes = (est_blocks // self.sbox_size) if has_sbox else 0
            est_idx_cnt = est_sboxes if (has_sbox and est_sboxes > 0) else est_blocks
            est_idx_bytes = est_idx_cnt * self._box_bytes + est_tail * self._tok_bytes
            if self._ram_budget_bytes > 0 and est_idx_bytes <= self._ram_budget_bytes:
                self.box_index_mode = "ram"
            else:
                self.box_index_mode = "disk"

    def _append_cold_int8(
        self,
        c_i8: np.ndarray,
        pe_i8: np.ndarray,
        cs_f16: np.ndarray,
        ps_f16: np.ndarray,
        pos_i32: np.ndarray,
    ) -> None:
        m = int(c_i8.shape[0])
        if m == 0:
            return
        cs_1 = cs_f16.reshape(-1)
        ps_1 = ps_f16.reshape(-1)
        p_1 = pos_i32.reshape(-1).astype(np.int32, copy=False)

        if not self.is_disk:
            new_n = self._n_cold + m
            req_tok_bytes = max(self._ram_cap, new_n) * self._tok_bytes
            req_cap_bytes = req_tok_bytes + self._ram_index_capacity_bytes()
            if (
                self._spill_disk_path is not None
                and req_cap_bytes > self._ram_budget_bytes
            ):
                self._spill_ram_to_disk(incoming_tokens=m)
            else:
                self._ensure_ram_cap(new_n)
                s0, s1 = self._n_cold, new_n
                self._ram_c[s0:s1] = c_i8
                self._ram_pe[s0:s1] = pe_i8
                self._ram_cs[s0:s1] = cs_1
                self._ram_ps[s0:s1] = ps_1
                self._ram_pos[s0:s1] = p_1
                self._n_cold = s1
                return

        B = self.box_block_size
        if self._tail_n > 0:
            tn = self._tail_n
            c_all = np.concatenate([self._tail_c[:tn], c_i8], axis=0)
            pe_all = np.concatenate([self._tail_pe[:tn], pe_i8], axis=0)
            cs_all = np.concatenate([self._tail_cs[:tn], cs_1], axis=0)
            ps_all = np.concatenate([self._tail_ps[:tn], ps_1], axis=0)
            p_all = np.concatenate([self._tail_pos[:tn], p_1], axis=0)
        else:
            c_all, pe_all, cs_all, ps_all, p_all = c_i8, pe_i8, cs_1, ps_1, p_1

        tot = int(c_all.shape[0])
        nb = tot // B
        rem = tot % B
        if nb > 0:
            n_fl = nb * B
            self._write_blocks_disk(
                c_all[:n_fl].reshape(nb, B, self.d_c),
                pe_all[:n_fl].reshape(nb, B, self.d_pe),
                cs_all[:n_fl].reshape(nb, B),
                ps_all[:n_fl].reshape(nb, B),
                p_all[:n_fl].reshape(nb, B),
            )
            if rem > 0:
                self._tail_c[:rem] = c_all[n_fl:]
                self._tail_pe[:rem] = pe_all[n_fl:]
                self._tail_cs[:rem] = cs_all[n_fl:]
                self._tail_ps[:rem] = ps_all[n_fl:]
                self._tail_pos[:rem] = p_all[n_fl:]
        elif rem > 0:
            self._tail_c[:rem] = c_all
            self._tail_pe[:rem] = pe_all
            self._tail_cs[:rem] = cs_all
            self._tail_ps[:rem] = ps_all
            self._tail_pos[:rem] = p_all
        self._tail_n = rem
        self._n_cold = self._n_blocks * B + self._tail_n

        # Enforce strict RAM budget on retained resident index + staging tail between queries too!
        if (
            self._ram_budget_bytes > 0
            and (self._box_index_mode_config == "auto" or self.tier_policy in ("auto", "ram_first"))
        ):
            tail_bytes = int(self._tail_n) * self._tok_bytes
            res_bytes = (
                int(self._res_ram_buf.nbytes)
                if (self.box_index_mode == "ram" and self._res_ram_buf is not None)
                else 0
            )
            if res_bytes > 0 and (res_bytes + tail_bytes) > self._ram_budget_bytes:
                self._invalidate_resident_index()
            if self.box_index_mode == "ram" and self._box_index_mode_config != "ram":
                idx_cnt = self._n_sboxes if (self._has_sbox_active() and self._n_sboxes > 0) else self._n_blocks
                if (idx_cnt * self._box_bytes + tail_bytes) > self._ram_budget_bytes:
                    self.box_index_mode = "disk"
                    self._invalidate_resident_index()

    def _ensure_cuda_h2d_stage(self, rows: int) -> None:
        if self._cuda_h2d_in_use and self._cuda_h2d_ev is not None:
            self._cuda_h2d_ev.synchronize()
            self._cuda_h2d_in_use = False
        if rows <= self._cuda_h2d_cap:
            return
        cap = max(rows, self._cuda_h2d_cap * 2 if self._cuda_h2d_cap > 0 else max(256, rows))
        with torch.cuda.device(self.device):
            self._cuda_h2d_c = torch.empty((cap, self.d_c), dtype=torch.int8, device="cpu", pin_memory=True)
            self._cuda_h2d_pe = torch.empty((cap, self.d_pe), dtype=torch.int8, device="cpu", pin_memory=True)
            self._cuda_h2d_cs = torch.empty((cap,), dtype=torch.float16, device="cpu", pin_memory=True)
            self._cuda_h2d_ps = torch.empty((cap,), dtype=torch.float16, device="cpu", pin_memory=True)
            self._cuda_h2d_pos = torch.empty((cap,), dtype=torch.int32, device="cpu", pin_memory=True)
            if self._cuda_h2d_ev is None:
                self._cuda_h2d_ev = torch.cuda.Event()
        self._cuda_h2d_cap = cap

    def _stage_int8_to_device(
        self,
        c_i8: np.ndarray | torch.Tensor,
        pe_i8: np.ndarray | torch.Tensor,
        cs: np.ndarray | torch.Tensor,
        ps: np.ndarray | torch.Tensor,
        pos: Optional[np.ndarray | torch.Tensor] = None,
        *,
        target_device: Optional[torch.device] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """Transfer int8/fp16 cold payloads to `target_device` via reusable CUDA pinned staging."""
        dev = self.device if target_device is None else target_device
        m = int(c_i8.shape[0])
        if m == 0:
            return (
                torch.empty((0, self.d_c), device=dev, dtype=torch.int8),
                torch.empty((0, self.d_pe), device=dev, dtype=torch.int8),
                torch.empty((0,), device=dev, dtype=torch.float32),
                torch.empty((0,), device=dev, dtype=torch.float32),
                torch.empty((0,), device=dev, dtype=torch.int32) if pos is not None else None,
            )
        if dev.type == "cuda" and self.pin_memory and torch.cuda.is_available():
            self._ensure_cuda_h2d_stage(m)
            assert (
                self._cuda_h2d_c is not None
                and self._cuda_h2d_pe is not None
                and self._cuda_h2d_cs is not None
                and self._cuda_h2d_ps is not None
                and self._cuda_h2d_pos is not None
                and self._cuda_h2d_ev is not None
            )
            if isinstance(c_i8, torch.Tensor):
                self._cuda_h2d_c[:m].copy_(c_i8)
                self._cuda_h2d_pe[:m].copy_(pe_i8)
                self._cuda_h2d_cs[:m].copy_(cs)
                self._cuda_h2d_ps[:m].copy_(ps)
                if pos is not None:
                    self._cuda_h2d_pos[:m].copy_(pos)
            else:
                self._cuda_h2d_c[:m].numpy()[:] = c_i8
                self._cuda_h2d_pe[:m].numpy()[:] = pe_i8
                self._cuda_h2d_cs[:m].numpy()[:] = cs
                self._cuda_h2d_ps[:m].numpy()[:] = ps
                if pos is not None:
                    self._cuda_h2d_pos[:m].numpy()[:] = pos
            with torch.cuda.device(dev):
                c_t = self._cuda_h2d_c[:m].to(device=dev, non_blocking=True)
                pe_t = self._cuda_h2d_pe[:m].to(device=dev, non_blocking=True)
                cs_t = self._cuda_h2d_cs[:m].to(device=dev, non_blocking=True).to(torch.float32)
                ps_t = self._cuda_h2d_ps[:m].to(device=dev, non_blocking=True).to(torch.float32)
                pos_t = (
                    self._cuda_h2d_pos[:m].to(device=dev, non_blocking=True)
                    if pos is not None
                    else None
                )
                self._cuda_h2d_ev.record(torch.cuda.current_stream(dev))
                self._cuda_h2d_in_use = True
            return c_t, pe_t, cs_t, ps_t, pos_t

        c_src = c_i8 if isinstance(c_i8, torch.Tensor) else torch.from_numpy(np.ascontiguousarray(c_i8))
        pe_src = pe_i8 if isinstance(pe_i8, torch.Tensor) else torch.from_numpy(np.ascontiguousarray(pe_i8))
        cs_src = cs if isinstance(cs, torch.Tensor) else torch.from_numpy(np.ascontiguousarray(cs))
        ps_src = ps if isinstance(ps, torch.Tensor) else torch.from_numpy(np.ascontiguousarray(ps))
        c_t = c_src.to(device=dev)
        pe_t = pe_src.to(device=dev)
        cs_t = cs_src.to(device=dev, dtype=torch.float32)
        ps_t = ps_src.to(device=dev, dtype=torch.float32)
        if pos is None:
            pos_t = None
        else:
            p_src = pos if isinstance(pos, torch.Tensor) else torch.from_numpy(np.ascontiguousarray(pos))
            pos_t = p_src.to(device=dev, dtype=torch.int32)
        return c_t, pe_t, cs_t, ps_t, pos_t

    def _ensure_cuda_d2h_stage(self, rows: int) -> None:
        if rows <= self._cuda_d2h_cap:
            return
        cap = max(rows, self._cuda_d2h_cap * 2 if self._cuda_d2h_cap > 0 else max(256, rows))
        with torch.cuda.device(self.device):
            self._cuda_d2h_c = torch.empty((cap, self.d_c), dtype=torch.int8, device="cpu", pin_memory=True)
            self._cuda_d2h_pe = torch.empty((cap, self.d_pe), dtype=torch.int8, device="cpu", pin_memory=True)
            self._cuda_d2h_cs = torch.empty((cap,), dtype=torch.float16, device="cpu", pin_memory=True)
            self._cuda_d2h_ps = torch.empty((cap,), dtype=torch.float16, device="cpu", pin_memory=True)
            self._cuda_d2h_pos = torch.empty((cap,), dtype=torch.int32, device="cpu", pin_memory=True)
        self._cuda_d2h_cap = cap

    def _evict_to_cold(
        self,
        c_ev: torch.Tensor,
        pe_ev: torch.Tensor,
        pos_ev: torch.Tensor,
    ) -> None:
        m = int(c_ev.shape[0])
        if m == 0:
            return
        if c_ev.device.type == "cuda" and self.pin_memory and torch.cuda.is_available():
            # Batch all 5 D2H transfers (c_i8, pe_i8, cs, ps, pos) into reusable pinned buffers with 1 sync!
            cf = c_ev.detach().to(torch.float32)
            c_sc = (cf.abs().amax(dim=-1, keepdim=True) / 127.0).clamp(
                min=_FP16_MIN_POS_F, max=_FP16_MAX_F
            ).to(torch.float16)
            c_q = torch.round(cf / c_sc.to(torch.float32)).clamp(-127.0, 127.0).to(torch.int8)

            pf = pe_ev.detach().to(torch.float32)
            pe_sc = (pf.abs().amax(dim=-1, keepdim=True) / 127.0).clamp(
                min=_FP16_MIN_POS_F, max=_FP16_MAX_F
            ).to(torch.float16)
            pe_q = torch.round(pf / pe_sc.to(torch.float32)).clamp(-127.0, 127.0).to(torch.int8)

            self._ensure_cuda_d2h_stage(m)
            assert (
                self._cuda_d2h_c is not None
                and self._cuda_d2h_pe is not None
                and self._cuda_d2h_cs is not None
                and self._cuda_d2h_ps is not None
                and self._cuda_d2h_pos is not None
            )
            self._cuda_d2h_c[:m].copy_(c_q, non_blocking=True)
            self._cuda_d2h_pe[:m].copy_(pe_q, non_blocking=True)
            self._cuda_d2h_cs[:m].copy_(c_sc.squeeze(-1), non_blocking=True)
            self._cuda_d2h_ps[:m].copy_(pe_sc.squeeze(-1), non_blocking=True)
            self._cuda_d2h_pos[:m].copy_(pos_ev.detach().to(torch.int32), non_blocking=True)
            torch.cuda.current_stream(c_ev.device).synchronize()
            self._append_cold_int8(
                self._cuda_d2h_c[:m].numpy(),
                self._cuda_d2h_pe[:m].numpy(),
                self._cuda_d2h_cs[:m].numpy(),
                self._cuda_d2h_ps[:m].numpy(),
                self._cuda_d2h_pos[:m].numpy(),
            )
            return
        c_i8, cs_f16 = _quant_int8_rows_torch(c_ev)
        pe_i8, ps_f16 = _quant_int8_rows_torch(pe_ev)
        pos_np = pos_ev.detach().to(device="cpu", dtype=torch.int32).numpy()
        self._append_cold_int8(c_i8, pe_i8, cs_f16, ps_f16, pos_np)

    # ------------------------------------------------------------------
    # L0 sink + L1_hot ring update (strictly O(1) VRAM, zero overlap)
    # ------------------------------------------------------------------

    def _get_hot_chronological(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.hot_len == 0:
            return self.hot_c[:0], self.hot_pe[:0], self.hot_pos[:0]
        if self.hot_head == 0:
            return (
                self.hot_c[: self.hot_len],
                self.hot_pe[: self.hot_len],
                self.hot_pos[: self.hot_len],
            )
        h = self.hot_head
        return (
            torch.cat([self.hot_c[h:], self.hot_c[:h]], dim=0),
            torch.cat([self.hot_pe[h:], self.hot_pe[:h]], dim=0),
            torch.cat([self.hot_pos[h:], self.hot_pos[:h]], dim=0),
        )

    def _read_ring_prefix(self, n: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Read the oldest `n` entries from the ring starting at `hot_head`."""
        h = self.hot_head
        W = self.hot_window
        if h + n <= W:
            return self.hot_c[h : h + n], self.hot_pe[h : h + n], self.hot_pos[h : h + n]
        tail = h + n - W
        return (
            torch.cat([self.hot_c[h:], self.hot_c[:tail]], dim=0),
            torch.cat([self.hot_pe[h:], self.hot_pe[:tail]], dim=0),
            torch.cat([self.hot_pos[h:], self.hot_pos[:tail]], dim=0),
        )

    def _write_ring_at(
        self,
        start: int,
        c_new: torch.Tensor,
        pe_new: torch.Tensor,
        pos_new: torch.Tensor,
    ) -> None:
        m = int(c_new.shape[0])
        W = self.hot_window
        first = min(m, W - start)
        self.hot_c[start : start + first].copy_(c_new[:first])
        self.hot_pe[start : start + first].copy_(pe_new[:first])
        self.hot_pos[start : start + first].copy_(pos_new[:first])
        if first < m:
            rest = m - first
            self.hot_c[:rest].copy_(c_new[first:])
            self.hot_pe[:rest].copy_(pe_new[first:])
            self.hot_pos[:rest].copy_(pos_new[first:])

    @torch.no_grad()
    def update(self, c_kv: torch.Tensor, k_pe: torch.Tensor) -> None:
        """Append chronological `(c_kv, k_pe)` tokens into L0 -> L1_hot -> L4 (strictly disjoint)."""
        c_2 = _normalize_2d_latent(c_kv, self.d_c).to(device=self.device, dtype=self.dtype)
        pe_2 = _normalize_2d_latent(k_pe, self.d_pe).to(device=self.device, dtype=self.dtype)
        L = int(c_2.shape[0])
        if L == 0:
            return
        if int(pe_2.shape[0]) != L:
            raise ValueError(f"c_kv length {L} != k_pe length {int(pe_2.shape[0])}")
        # Single-token decode updates overlap safely with in-flight prefetch via n_blocks_snap;
        # multi-token chunk updates drain any pending single-token prefetch AND invalidate any
        # stale cached decode working set so the next single-token query always sees new cold tokens!
        if L > 1:
            self._drain_prefetch()
            self._dec_c = None
            self._dec_pe = None
            self._dec_pos = None
            self._dec_age = 0
            self._dec_res_c = None
            self._dec_res_pe = None
            self._dec_res_log_z = None
            self._dec_res_log_neff = None
            self._dec_res_fresh = False

        start_pos = self.offset
        pos_all = torch.arange(start_pos, start_pos + L, device=self.device, dtype=torch.int32)
        self.offset += L

        # 1. Fill L0 sinks first (never evicted)
        cursor = 0
        if self.n_sink < self.sink:
            take = min(self.sink - self.n_sink, L)
            s0, s1 = self.n_sink, self.n_sink + take
            self.sink_c[s0:s1].copy_(c_2[:take])
            self.sink_pe[s0:s1].copy_(pe_2[:take])
            self.sink_pos[s0:s1].copy_(pos_all[:take])
            self.n_sink = s1
            cursor = take

        if cursor >= L:
            return

        c_rem = c_2[cursor:]
        pe_rem = pe_2[cursor:]
        pos_rem = pos_all[cursor:]
        M = int(c_rem.shape[0])
        W = self.hot_window

        # 2. Update L1_hot ring and evict strict FIFO overflow to L4
        if W == 0:
            self._evict_to_cold(c_rem, pe_rem, pos_rem)
            return

        if self.hot_len + M <= W:
            # hot_head is guaranteed 0 whenever hot_len < W
            w0 = self.hot_len
            self.hot_c[w0 : w0 + M].copy_(c_rem)
            self.hot_pe[w0 : w0 + M].copy_(pe_rem)
            self.hot_pos[w0 : w0 + M].copy_(pos_rem)
            self.hot_len += M
            return

        n_evict = self.hot_len + M - W
        if n_evict < self.hot_len:
            # Evict oldest `n_evict` slots from ring, write all M incoming tokens in-place
            c_ev, pe_ev, pos_ev = self._read_ring_prefix(n_evict)
            self._evict_to_cold(c_ev, pe_ev, pos_ev)
            w0 = (self.hot_head + self.hot_len) % W
            self._write_ring_at(w0, c_rem, pe_rem, pos_rem)
            self.hot_head = (self.hot_head + n_evict) % W
            self.hot_len = W
        else:
            # M >= W: evict entire current ring + first (M - W) incoming tokens, keep last W
            if self.hot_len > 0:
                hc, hpe, hpos = self._get_hot_chronological()
                self._evict_to_cold(hc, hpe, hpos)
            drop_new = M - W
            if drop_new > 0:
                self._evict_to_cold(c_rem[:drop_new], pe_rem[:drop_new], pos_rem[:drop_new])
            self.hot_c.copy_(c_rem[drop_new:])
            self.hot_pe.copy_(pe_rem[drop_new:])
            self.hot_pos.copy_(pos_rem[drop_new:])
            self.hot_head = 0
            self.hot_len = W

    def _truncate_cold(self, new_n: int) -> None:
        new_n = max(0, min(int(new_n), self._n_cold))
        if new_n == self._n_cold:
            return
        if not self.is_disk:
            self._n_cold = new_n
            new_nb = new_n // self.box_block_size
            if self._ram_boxes_n > new_nb:
                self._ram_boxes_n = new_nb
            if self.sbox_size > 1:
                new_nsb = new_nb // self.sbox_size
                if self._ram_sboxes_n > new_nsb:
                    self._ram_sboxes_n = new_nsb
            else:
                self._ram_sboxes_n = 0
            return
        B = self.box_block_size
        new_nb = new_n // B
        new_rem = new_n % B
        if new_nb < self._n_blocks and new_rem > 0:
            blks, _ = self._read_blocks_disk(np.array([new_nb], dtype=np.int32))
            blk = blks[0]
            self._tail_c[:new_rem] = blk["c"][:new_rem]
            self._tail_pe[:new_rem] = blk["pe"][:new_rem]
            self._tail_cs[:new_rem] = blk["cs"][:new_rem]
            self._tail_ps[:new_rem] = blk["ps"][:new_rem]
            self._tail_pos[:new_rem] = blk["pos"][:new_rem]
        old_nb = self._n_blocks
        old_nsb = self._n_sboxes
        self._n_blocks = new_nb
        self._tail_n = new_rem
        self._n_cold = new_n
        self._invalidate_resident_index()
        new_nsb = (new_nb // self.sbox_size) if (self.sbox_size > 1 and self._has_sbox_active()) else 0
        self._n_sboxes = new_nsb
        self._sbox_tail_n = 0
        self._sbox_tail_loaded = (self.sbox_size <= 1) or ((new_nb % self.sbox_size) == 0)
        if new_nb < old_nb:
            # Bump monotonic write_epoch so rewritten block indices never reuse a GCM nonce or allow rollback!
            if not self._base_readonly and self._layer_cipher is not None:
                self._layer_cipher.bump_epoch("blk", from_idx=new_nb)
                self._layer_cipher.bump_epoch("box", from_idx=new_nb)
                if new_nsb < old_nsb:
                    self._layer_cipher.bump_epoch("sbox", from_idx=new_nsb)
            elif self._base_readonly and self._delta_layer_cipher is not None:
                self._delta_layer_cipher.bump_epoch("blk", from_idx=new_nb)
                self._delta_layer_cipher.bump_epoch("box", from_idx=new_nb)
                if new_nsb < old_nsb:
                    self._delta_layer_cipher.bump_epoch("sbox", from_idx=new_nsb)
        if not self._base_readonly:
            if self._blk_fd >= 0:
                try:
                    self._fd_ftruncate(self._blk_fd, self._n_blocks * self._disk_blk_bytes)
                except Exception:
                    pass
            if self._box_fd >= 0:
                try:
                    self._fd_ftruncate(self._box_fd, self._n_blocks * self._disk_box_bytes)
                except Exception:
                    pass
            if self._sbox_fd >= 0:
                try:
                    self._fd_ftruncate(self._sbox_fd, self._n_sboxes * self._disk_box_bytes)
                except Exception:
                    pass
        else:
            # Keep persisted base snapshot immutable; only truncate delta overlay files.
            if self._n_blocks < self._base_n_blocks:
                self._base_n_blocks = self._n_blocks
            if self._n_sboxes < self._base_n_sboxes:
                self._base_n_sboxes = self._n_sboxes
            delta_nb = max(0, self._n_blocks - self._base_n_blocks)
            delta_nsb = max(0, self._n_sboxes - self._base_n_sboxes)
            if self._delta_blk_fd >= 0:
                try:
                    self._fd_ftruncate(self._delta_blk_fd, delta_nb * self._disk_blk_bytes)
                except Exception:
                    pass
            if self._delta_box_fd >= 0:
                try:
                    self._fd_ftruncate(self._delta_box_fd, delta_nb * self._disk_box_bytes)
                except Exception:
                    pass
            if self._delta_sbox_fd >= 0:
                try:
                    self._fd_ftruncate(self._delta_sbox_fd, delta_nsb * self._disk_box_bytes)
                except Exception:
                    pass

    @torch.no_grad()
    def truncate(self, n: int) -> None:
        """Roll cache back to exactly `n` tokens, draining any in-flight prefetch before touching fds."""
        self._drain_prefetch()
        self._drain_bg_flush()
        self._dec_c = None
        self._dec_pe = None
        self._dec_pos = None
        self._dec_age = 0
        self._dec_res_c = None
        self._dec_res_pe = None
        self._dec_res_log_z = None
        self._dec_res_log_neff = None
        self._dec_res_fresh = False

        n = max(0, min(int(n), self.offset))
        if n == self.offset:
            return

        if n == 0:
            self.offset = 0
            self.n_sink = 0
            self.hot_len = 0
            self.hot_head = 0
            self._mu_c = None
            self._mu_pe = None
            self.sink_c.zero_()
            self.sink_pe.zero_()
            self.sink_pos.fill_(-1)
            self.hot_c.zero_()
            self.hot_pe.zero_()
            self.hot_pos.fill_(-1)
            self._truncate_cold(0)
            return

        if self.hot_len > 0 and n >= self.hot_start:
            keep = n - self.hot_start
            if keep == 0:
                self.hot_len = 0
                self.hot_head = 0
                self.hot_pos.fill_(-1)
            else:
                hc, hpe, hpos = self._read_ring_prefix(keep)
                hc_c = hc.clone()
                hpe_c = hpe.clone()
                hpos_c = hpos.clone()
                self.hot_c[:keep].copy_(hc_c)
                self.hot_pe[:keep].copy_(hpe_c)
                self.hot_pos[:keep].copy_(hpos_c)
                if keep < self.hot_window:
                    self.hot_pos[keep:].fill_(-1)
                self.hot_head = 0
                self.hot_len = keep
            self.n_sink = min(self.n_sink, n)
            if self.n_sink < self.sink:
                self.sink_pos[self.n_sink :].fill_(-1)
            self.offset = n
            return

        if n <= self.sink:
            self._truncate_cold(0)
            self.hot_len = 0
            self.hot_head = 0
            self.hot_pos.fill_(-1)
            self.n_sink = n
            if n < self.sink:
                self.sink_pos[n:].fill_(-1)
            self.offset = n
            return

        # Deep rollback into L4: restore L1_hot chronologically from cold store, then truncate cold.
        new_hot_start = max(self.sink, n - self.hot_window)
        new_hot_len = n - new_hot_start
        new_cold_len = new_hot_start - self.sink
        if new_hot_len > 0:
            cold_idx = np.arange(new_hot_start - self.sink, n - self.sink, dtype=np.int32)
            rc, rpe, rpos, _ = self._gather_cold_indices(cold_idx)
            self.hot_c[:new_hot_len].copy_(rc)
            self.hot_pe[:new_hot_len].copy_(rpe)
            self.hot_pos[:new_hot_len].copy_(rpos)
            if new_hot_len < self.hot_window:
                self.hot_pos[new_hot_len:].fill_(-1)
            self.hot_head = 0
            self.hot_len = new_hot_len
        else:
            self.hot_len = 0
            self.hot_head = 0
            self.hot_pos.fill_(-1)
        self._truncate_cold(new_cold_len)
        self.n_sink = self.sink
        self.offset = n

    # ------------------------------------------------------------------
    # Exact Box-Bound Pruning + Exact Absorbed-MLA Cold Retrieval
    # ------------------------------------------------------------------

    def _resolve_box_scan_device(self) -> torch.device:
        if self.box_scan_device == "cpu":
            return torch.device("cpu")
        if self.box_scan_device in ("device", "cuda", "mps"):
            return self.device if self.box_scan_device == "device" else torch.device(self.box_scan_device)
        # "auto": on CUDA/MPS + NVMe disk mode, scan .box/.sbox on CPU (Zig SIMD, 0 PCIe bytes!)
        if self.is_disk and self.device.type in ("cuda", "mps"):
            return torch.device("cpu")
        return self.device

    def _resolve_score_device(self) -> torch.device:
        if self.score_device == "cpu":
            return torch.device("cpu")
        if self.score_device in ("device", "cuda", "mps"):
            return self.device if self.score_device == "device" else torch.device(self.score_device)
        return self.device

    @torch.no_grad()
    def compute_box_upper_bounds(
        self,
        q_nope_abs: torch.Tensor,  # (N_Q, d_c)
        q_pe: torch.Tensor,        # (N_Q, d_pe)
        *,
        chunk_blocks: int = 16384,
    ) -> np.ndarray:
        """Compute exact `UB(q, b)` matrix of shape `(N_Q, n_blocks)` over NVMe `.box` file in float32."""
        if not self.is_disk or self._n_blocks == 0:
            nq = int(q_nope_abs.reshape(-1, self.d_c).shape[0])
            return np.empty((nq, 0), dtype=np.float32)

        scan_dev = self._resolve_box_scan_device()
        # Always score box upper bounds in float32 (never bf16) so 24-bit mantissa preserves exact integer sums
        ub_dtype = torch.float32
        qc = q_nope_abs.detach().reshape(-1, self.d_c).to(device=scan_dev, dtype=ub_dtype)
        qp = q_pe.detach().reshape(-1, self.d_pe).to(device=scan_dev, dtype=ub_dtype)
        qc_pos, qc_neg = torch.clamp(qc, min=0.0), torch.clamp(qc, max=0.0)
        qp_pos, qp_neg = torch.clamp(qp, min=0.0), torch.clamp(qp, max=0.0)
        norm_dt = _margin_norm_dtype(scan_dev)
        qc_norm = _safe_margin_l2_norm(qc)
        qp_norm = _safe_margin_l2_norm(qp)
        c_dc = float((self.d_c + 4) * (2.0 ** -22))
        c_dp = float((self.d_pe + 4) * (2.0 ** -22))

        nb = self._n_blocks
        out = np.empty((int(qc.shape[0]), nb), dtype=np.float32)
        for b0 in range(0, nb, chunk_blocks):
            b1 = min(b0 + chunk_blocks, nb)
            cnt = b1 - b0
            raw = self._pread_box_range(b0, cnt)
            boxes = np.frombuffer(raw, dtype=self._box_dtype, count=cnt)

            c_min = torch.from_numpy(np.ascontiguousarray(boxes["c_min"])).to(device=scan_dev, dtype=ub_dtype)
            c_max = torch.from_numpy(np.ascontiguousarray(boxes["c_max"])).to(device=scan_dev, dtype=ub_dtype)
            pe_min = torch.from_numpy(np.ascontiguousarray(boxes["pe_min"])).to(device=scan_dev, dtype=ub_dtype)
            pe_max = torch.from_numpy(np.ascontiguousarray(boxes["pe_max"])).to(device=scan_dev, dtype=ub_dtype)
            cs = torch.from_numpy(np.ascontiguousarray(boxes["c_scale"])).to(device=scan_dev, dtype=torch.float32)
            ps = torch.from_numpy(np.ascontiguousarray(boxes["pe_scale"])).to(device=scan_dev, dtype=torch.float32)

            ub_c = (torch.matmul(qc_pos, c_max.T) + torch.matmul(qc_neg, c_min.T)) * cs[None, :]
            ub_p = (torch.matmul(qp_pos, pe_max.T) + torch.matmul(qp_neg, pe_min.T)) * ps[None, :]
            c_abs_norm = _safe_margin_l2_norm(torch.maximum(c_min.abs(), c_max.abs())) * cs.to(norm_dt)
            pe_abs_norm = _safe_margin_l2_norm(torch.maximum(pe_min.abs(), pe_max.abs())) * ps.to(norm_dt)
            ub_margin = (
                c_dc * (qc_norm[:, None] * c_abs_norm[None, :])
                + c_dp * (qp_norm[:, None] * pe_abs_norm[None, :])
            ).to(torch.float32)
            out[:, b0:b1] = (ub_c + ub_p + ub_margin).cpu().numpy()
        return out

    @torch.no_grad()
    def compute_sbox_upper_bounds(
        self,
        q_nope_abs: torch.Tensor,  # (N_Q, d_c)
        q_pe: torch.Tensor,        # (N_Q, d_pe)
        *,
        chunk_blocks: int = 16384,
    ) -> np.ndarray:
        """Compute exact Level-2 Super-Box `UB(q, g)` matrix of shape `(N_Q, n_sboxes)` in float32."""
        if not self._has_sbox_active() or self._n_sboxes == 0:
            nq = int(q_nope_abs.reshape(-1, self.d_c).shape[0])
            return np.empty((nq, 0), dtype=np.float32)

        qc_np = np.ascontiguousarray(q_nope_abs.detach().reshape(-1, self.d_c).to(device="cpu", dtype=torch.float32).numpy())
        qp_np = np.ascontiguousarray(q_pe.detach().reshape(-1, self.d_pe).to(device="cpu", dtype=torch.float32).numpy())
        nsb = self._n_sboxes
        out = np.empty((int(qc_np.shape[0]), nsb), dtype=np.float32)
        for s0 in range(0, nsb, chunk_blocks):
            s1 = min(s0 + chunk_blocks, nsb)
            cnt = s1 - s0
            raw = self._pread_sbox_range(s0, cnt)
            ub, _ = self._score_boxes_raw_cpu(qc_np, qp_np, raw, cnt)
            out[:, s0:s1] = ub
        return out

    @staticmethod
    def _topk_2d_np(scores: np.ndarray, k: int, offset: int = 0) -> tuple[np.ndarray, np.ndarray]:
        cnt = int(scores.shape[1])
        kf = min(k, cnt)
        if kf <= 0:
            return np.empty((scores.shape[0], 0), dtype=np.float32), np.empty((scores.shape[0], 0), dtype=np.int32)
        if kf >= cnt:
            idx = np.broadcast_to(np.arange(cnt, dtype=np.int32)[None, :], scores.shape) + offset
            return scores.astype(np.float32, copy=False), idx.astype(np.int32, copy=False)
        part = np.argpartition(-scores, kf - 1, axis=1)[:, :kf]
        vals = np.take_along_axis(scores, part, axis=1)
        return vals.astype(np.float32, copy=False), (part.astype(np.int32) + offset)

    @staticmethod
    def _merge_topk_chunks_norm(
        vs: list[np.ndarray], is_: list[np.ndarray], kf: int
    ) -> tuple[np.ndarray, np.ndarray]:
        if len(vs) == 1:
            av, ai = vs[0], is_[0]
        else:
            cv = np.concatenate(vs, axis=1)
            ci = np.concatenate(is_, axis=1)
            kt = min(kf, cv.shape[1])
            part = np.argpartition(-cv, kt - 1, axis=1)[:, :kt]
            av = np.take_along_axis(cv, part, axis=1)
            ai = np.take_along_axis(ci, part, axis=1)
        if av.shape[1] == 0:
            return av, ai
        fin = np.isfinite(av)
        row_max = np.where(fin, av, -np.inf).max(axis=1, keepdims=True)
        row_max = np.where(np.isfinite(row_max), row_max, 0.0)
        return av - row_max, ai

    def _width_debiased_ub_cpu(
        self,
        qc_np: np.ndarray,
        qp_np: np.ndarray,
        ub: np.ndarray,
        mid: np.ndarray,
        raw_boxes: bytes | memoryview | np.ndarray,
        cnt: int,
    ) -> np.ndarray:
        """Compute analytical width-debiased upper bound `UB - 0.5*Mid - 0.9*E_q[R]` for Stage-1a Super-Boxes.

        Cancels uniform coordinate-box scale inflation and noisy 128-token midpoint variance while
        retaining positive midpoint alignment (+0.5*Mid) and directional needle expansion with zero extra disk bytes.
        """
        if cnt <= 0:
            return ub
        boxes = np.frombuffer(raw_boxes, dtype=self._box_dtype, count=cnt)
        hw_c = (
            boxes["c_max"].astype(np.float32) - boxes["c_min"].astype(np.float32)
        ).mean(axis=1) * boxes["c_scale"].astype(np.float32)
        hw_p = (
            boxes["pe_max"].astype(np.float32) - boxes["pe_min"].astype(np.float32)
        ).mean(axis=1) * boxes["pe_scale"].astype(np.float32)
        l1_qc = np.abs(qc_np).sum(axis=1)
        l1_qp = np.abs(qp_np).sum(axis=1)
        exp_r = np.float32(0.5) * (l1_qc[:, None] * hw_c[None, :] + l1_qp[:, None] * hw_p[None, :])
        return ub - np.float32(0.5) * mid - np.float32(0.9) * exp_r

    def _scan_index_topk(
        self,
        kind: str,  # "sbox" | "box"
        count: int,
        q_nope_abs: torch.Tensor,
        q_pe: torch.Tensor,
        k_ub: int,
        k_mid: int,
        chunk_blocks: int = 16384,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, int]:
        """Scan `count` packed boxes/sboxes (resident GPU/RAM or streaming NVMe + Zig SIMD) for top UB & alt channel.

        For Level-1 `.mla.box` (`kind='box'`), Channel 2 is Midpoint.
        For Level-2 `.mla.sbox` (`kind='sbox'`), Channel 2 is Width-Debiased UB (`UB - E[R]`),
        which eliminates 128-token Super-Box scale inflation while preserving 100% disk compatibility.
        """
        scan_dev = self._resolve_box_scan_device()
        xsz = self._box_bytes
        disk_xsz = self._disk_box_bytes
        nvme_bytes = 0
        pcie_bytes = 0
        top_ub_v: list[np.ndarray] = []
        top_ub_i: list[np.ndarray] = []
        top_md_v: list[np.ndarray] = []
        top_md_i: list[np.ndarray] = []
        use_deb = kind == "sbox"

        can_ram_res = self._can_retain_resident_ram_index(count)
        if self.box_index_mode == "ram" and not can_ram_res:
            self._invalidate_resident_index()

        # Path 1: GPU-resident index (`box_index_mode == "gpu"`, 0 NVMe + 0 PCIe after warm-up!)
        if self.box_index_mode == "gpu":
            nvme_sync, pcie_sync = self._ensure_resident_index(kind, count)
            nvme_bytes += nvme_sync
            pcie_bytes += pcie_sync
            assert self._res_gpu_tensors is not None
            c_min_all, c_max_all, pe_min_all, pe_max_all, cs_all, ps_all, c_abs_all, pe_abs_all = self._res_gpu_tensors
            dev = self.device
            qc = q_nope_abs.detach().reshape(-1, self.d_c).to(device=dev, dtype=torch.float32)
            qp = q_pe.detach().reshape(-1, self.d_pe).to(device=dev, dtype=torch.float32)
            qc_pos, qc_neg = torch.clamp(qc, min=0.0), torch.clamp(qc, max=0.0)
            qp_pos, qp_neg = torch.clamp(qp, min=0.0), torch.clamp(qp, max=0.0)
            qc_norm = _safe_margin_l2_norm(qc)
            qp_norm = _safe_margin_l2_norm(qp)
            l1_qc = qc.abs().sum(dim=1) if use_deb else None
            l1_qp = qp.abs().sum(dim=1) if use_deb else None
            c_dc = float((self.d_c + 4) * (2.0 ** -22))
            c_dp = float((self.d_pe + 4) * (2.0 ** -22))

            for b0 in range(0, count, chunk_blocks):
                b1 = min(b0 + chunk_blocks, count)
                cnt = b1 - b0
                c_min = c_min_all[b0:b1].to(torch.float32)
                c_max = c_max_all[b0:b1].to(torch.float32)
                pe_min = pe_min_all[b0:b1].to(torch.float32)
                pe_max = pe_max_all[b0:b1].to(torch.float32)
                cs = cs_all[b0:b1].to(torch.float32)
                ps = ps_all[b0:b1].to(torch.float32)
                ub_c = (torch.matmul(qc_pos, c_max.T) + torch.matmul(qc_neg, c_min.T)) * cs[None, :]
                ub_p = (torch.matmul(qp_pos, pe_max.T) + torch.matmul(qp_neg, pe_min.T)) * ps[None, :]
                ub_margin = (
                    c_dc * (qc_norm[:, None] * c_abs_all[b0:b1][None, :])
                    + c_dp * (qp_norm[:, None] * pe_abs_all[b0:b1][None, :])
                ).to(torch.float32)
                ub = ub_c + ub_p + ub_margin
                mid = torch.matmul(qc, (0.5 * (c_min + c_max)).T) * cs[None, :] + torch.matmul(
                    qp, (0.5 * (pe_min + pe_max)).T
                ) * ps[None, :]
                if use_deb:
                    assert l1_qc is not None and l1_qp is not None
                    hw_c = (c_max - c_min).mean(dim=1) * cs
                    hw_p = (pe_max - pe_min).mean(dim=1) * ps
                    exp_r = 0.5 * (l1_qc[:, None] * hw_c[None, :] + l1_qp[:, None] * hw_p[None, :])
                    alt = ub - 0.5 * mid - 0.9 * exp_r
                else:
                    alt = mid
                ku_c, km_c = min(k_ub, cnt), min(k_mid, cnt)
                if ku_c >= cnt:
                    vu, iu = ub, torch.arange(cnt, device=dev, dtype=torch.int32)[None, :].expand_as(ub)
                else:
                    vu, iu = torch.topk(ub, k=ku_c, dim=1, largest=True, sorted=False)
                if km_c >= cnt:
                    vm, im = alt, torch.arange(cnt, device=dev, dtype=torch.int32)[None, :].expand_as(alt)
                else:
                    vm, im = torch.topk(alt, k=km_c, dim=1, largest=True, sorted=False)
                top_ub_v.append(vu.cpu().numpy())
                top_ub_i.append(iu.to(torch.int32).cpu().numpy() + b0)
                top_md_v.append(vm.cpu().numpy())
                top_md_i.append(im.to(torch.int32).cpu().numpy() + b0)
        elif can_ram_res and scan_dev.type == "cpu":
            # Path 2: RAM-resident index + zero-unpack Zig SIMD scoring (0 NVMe after warm-up!)
            nvme_sync, _ = self._ensure_resident_index(kind, count)
            nvme_bytes += nvme_sync
            assert self._res_ram_buf is not None
            qc_np = np.ascontiguousarray(q_nope_abs.detach().reshape(-1, self.d_c).to(device="cpu", dtype=torch.float32).numpy())
            qp_np = np.ascontiguousarray(q_pe.detach().reshape(-1, self.d_pe).to(device="cpu", dtype=torch.float32).numpy())
            for b0 in range(0, count, chunk_blocks):
                b1 = min(b0 + chunk_blocks, count)
                cnt = b1 - b0
                raw_slice = self._res_ram_buf[b0 * xsz : b1 * xsz]
                ub, mid = self._score_boxes_raw_cpu(qc_np, qp_np, raw_slice, cnt)
                alt = self._width_debiased_ub_cpu(qc_np, qp_np, ub, mid, raw_slice, cnt) if use_deb else mid
                vu, iu = self._topk_2d_np(ub, k_ub, offset=b0)
                vm, im = self._topk_2d_np(alt, k_mid, offset=b0)
                top_ub_v.append(vu)
                top_ub_i.append(iu)
                top_md_v.append(vm)
                top_md_i.append(im)
        elif scan_dev.type == "cpu":
            # Path 3: Streaming NVMe Direct-I/O (16-thread Zig pread) + zero-unpack Zig SIMD scoring!
            qc_np = np.ascontiguousarray(q_nope_abs.detach().reshape(-1, self.d_c).to(device="cpu", dtype=torch.float32).numpy())
            qp_np = np.ascontiguousarray(q_pe.detach().reshape(-1, self.d_pe).to(device="cpu", dtype=torch.float32).numpy())
            for b0 in range(0, count, chunk_blocks):
                b1 = min(b0 + chunk_blocks, count)
                cnt = b1 - b0
                raw = self._pread_sbox_range(b0, cnt) if kind == "sbox" else self._pread_box_range(b0, cnt)
                nvme_bytes += cnt * disk_xsz
                ub, mid = self._score_boxes_raw_cpu(qc_np, qp_np, raw, cnt)
                alt = self._width_debiased_ub_cpu(qc_np, qp_np, ub, mid, raw, cnt) if use_deb else mid
                vu, iu = self._topk_2d_np(ub, k_ub, offset=b0)
                vm, im = self._topk_2d_np(alt, k_mid, offset=b0)
                top_ub_v.append(vu)
                top_ub_i.append(iu)
                top_md_v.append(vm)
                top_md_i.append(im)
        else:
            # Path 4: Explicit GPU scan (`box_scan_device="cuda"` / `"mps"`), optional RAM source
            ram_src: Optional[np.ndarray] = None
            if can_ram_res:
                nvme_sync, _ = self._ensure_resident_index(kind, count)
                nvme_bytes += nvme_sync
                ram_src = self._res_ram_buf
            ub_dtype = torch.float32
            qc = q_nope_abs.detach().reshape(-1, self.d_c).to(device=scan_dev, dtype=ub_dtype)
            qp = q_pe.detach().reshape(-1, self.d_pe).to(device=scan_dev, dtype=ub_dtype)
            qc_pos, qc_neg = torch.clamp(qc, min=0.0), torch.clamp(qc, max=0.0)
            qp_pos, qp_neg = torch.clamp(qp, min=0.0), torch.clamp(qp, max=0.0)
            norm_dt = _margin_norm_dtype(scan_dev)
            qc_norm = _safe_margin_l2_norm(qc)
            qp_norm = _safe_margin_l2_norm(qp)
            l1_qc = qc.abs().sum(dim=1) if use_deb else None
            l1_qp = qp.abs().sum(dim=1) if use_deb else None
            c_dc = float((self.d_c + 4) * (2.0 ** -22))
            c_dp = float((self.d_pe + 4) * (2.0 ** -22))

            for b0 in range(0, count, chunk_blocks):
                b1 = min(b0 + chunk_blocks, count)
                cnt = b1 - b0
                if ram_src is not None:
                    raw_buf: Any = ram_src[b0 * xsz : b1 * xsz]
                else:
                    raw_buf = self._pread_sbox_range(b0, cnt) if kind == "sbox" else self._pread_box_range(b0, cnt)
                    nvme_bytes += cnt * disk_xsz
                boxes = np.frombuffer(raw_buf, dtype=self._box_dtype, count=cnt)
                if scan_dev.type == "cuda":
                    pcie_bytes += cnt * xsz

                c_min = torch.from_numpy(np.ascontiguousarray(boxes["c_min"])).to(device=scan_dev, dtype=ub_dtype)
                c_max = torch.from_numpy(np.ascontiguousarray(boxes["c_max"])).to(device=scan_dev, dtype=ub_dtype)
                pe_min = torch.from_numpy(np.ascontiguousarray(boxes["pe_min"])).to(device=scan_dev, dtype=ub_dtype)
                pe_max = torch.from_numpy(np.ascontiguousarray(boxes["pe_max"])).to(device=scan_dev, dtype=ub_dtype)
                cs = torch.from_numpy(np.ascontiguousarray(boxes["c_scale"])).to(device=scan_dev, dtype=torch.float32)
                ps = torch.from_numpy(np.ascontiguousarray(boxes["pe_scale"])).to(device=scan_dev, dtype=torch.float32)

                ub_c = (torch.matmul(qc_pos, c_max.T) + torch.matmul(qc_neg, c_min.T)) * cs[None, :]
                ub_p = (torch.matmul(qp_pos, pe_max.T) + torch.matmul(qp_neg, pe_min.T)) * ps[None, :]
                c_abs_norm = _safe_margin_l2_norm(torch.maximum(c_min.abs(), c_max.abs())) * cs.to(norm_dt)
                pe_abs_norm = _safe_margin_l2_norm(torch.maximum(pe_min.abs(), pe_max.abs())) * ps.to(norm_dt)
                ub_margin = (
                    c_dc * (qc_norm[:, None] * c_abs_norm[None, :])
                    + c_dp * (qp_norm[:, None] * pe_abs_norm[None, :])
                ).to(torch.float32)
                ub = ub_c + ub_p + ub_margin
                mid = torch.matmul(qc, (0.5 * (c_min + c_max)).T) * cs[None, :] + torch.matmul(
                    qp, (0.5 * (pe_min + pe_max)).T
                ) * ps[None, :]
                if use_deb:
                    assert l1_qc is not None and l1_qp is not None
                    hw_c = (c_max - c_min).mean(dim=1) * cs
                    hw_p = (pe_max - pe_min).mean(dim=1) * ps
                    exp_r = 0.5 * (l1_qc[:, None] * hw_c[None, :] + l1_qp[:, None] * hw_p[None, :])
                    alt = ub - 0.5 * mid - 0.9 * exp_r
                else:
                    alt = mid

                ku_c, km_c = min(k_ub, cnt), min(k_mid, cnt)
                if ku_c >= cnt:
                    vu, iu = ub, torch.arange(cnt, device=scan_dev, dtype=torch.int32)[None, :].expand_as(ub)
                else:
                    vu, iu = torch.topk(ub, k=ku_c, dim=1, largest=True, sorted=False)
                if km_c >= cnt:
                    vm, im = alt, torch.arange(cnt, device=scan_dev, dtype=torch.int32)[None, :].expand_as(alt)
                else:
                    vm, im = torch.topk(alt, k=km_c, dim=1, largest=True, sorted=False)
                top_ub_v.append(vu.cpu().numpy())
                top_ub_i.append(iu.to(torch.int32).cpu().numpy() + b0)
                top_md_v.append(vm.cpu().numpy())
                top_md_i.append(im.to(torch.int32).cpu().numpy() + b0)

        norm_u, idx_u = self._merge_topk_chunks_norm(top_ub_v, top_ub_i, k_ub)
        norm_m, idx_m = self._merge_topk_chunks_norm(top_md_v, top_md_i, k_mid)
        return norm_u, idx_u, norm_m, idx_m, nvme_bytes, pcie_bytes

    @staticmethod
    def _rank_interleave_cap(
        idx_u: np.ndarray,
        val_u: np.ndarray,
        idx_m: np.ndarray,
        val_m: np.ndarray,
        cap: int,
        *,
        ub_to_alt_ratio: int = 7,
    ) -> np.ndarray:
        """Per-head fair rank-interleaved union (`ub_to_alt_ratio` UB ranks per 1 alt rank) up to `cap`.

        Prevents flat distractor heads with tiny score gaps from crowding out a sharp signal
        head's top-K Super-Boxes.
        """
        n_rows = int(idx_u.shape[0])
        if n_rows == 0:
            return np.empty((0,), dtype=np.int32)
        ord_u = np.argsort(-val_u, axis=1)
        su = np.take_along_axis(idx_u, ord_u, axis=1)
        ord_m = np.argsort(-val_m, axis=1)
        sm = np.take_along_axis(idx_m, ord_m, axis=1)

        if cap <= 0:
            return np.unique(np.concatenate([su.reshape(-1), sm.reshape(-1)])).astype(np.int32)

        ku = int(su.shape[1])
        km = int(sm.shape[1])
        picked: list[int] = []
        seen: set[int] = set()
        ru = 0
        rm = 0
        ratio = max(1, int(ub_to_alt_ratio))
        while len(picked) < cap and (ru < ku or rm < km):
            for _ in range(ratio):
                if ru >= ku or len(picked) >= cap:
                    break
                for h in range(n_rows):
                    bid = int(su[h, ru])
                    if bid not in seen:
                        seen.add(bid)
                        picked.append(bid)
                        if len(picked) >= cap:
                            break
                ru += 1
            if rm < km and len(picked) < cap:
                for h in range(n_rows):
                    bid = int(sm[h, rm])
                    if bid not in seen:
                        seen.add(bid)
                        picked.append(bid)
                        if len(picked) >= cap:
                            break
                rm += 1
        return np.sort(np.array(picked, dtype=np.int32))

    @staticmethod
    def _select_row_sboxes(row_ub: np.ndarray, row_mid: np.ndarray, cap: int, ub_frac: float = 0.75) -> np.ndarray:
        """Select up to `cap` unique super-box IDs for one query token from UB + Mid rows."""
        n_c = int(row_ub.shape[0])
        k_tot = max(0, min(int(cap), n_c))
        if k_tot <= 0:
            return np.empty((0,), dtype=np.int32)
        if k_tot >= n_c:
            return np.arange(n_c, dtype=np.int32)
        k_u = int(round(k_tot * ub_frac))
        k_m = k_tot - k_u
        parts: list[np.ndarray] = []
        if k_u > 0:
            parts.append(np.argpartition(-row_ub, k_u - 1)[:k_u].astype(np.int32))
        if k_m > 0:
            parts.append(np.argpartition(-row_mid, k_m - 1)[:k_m].astype(np.int32))
        return np.unique(np.concatenate(parts)).astype(np.int32, copy=False)

    def _unpack_active_sboxes_qbox(self, n_sb: int) -> tuple[Any, Any, int, int]:
        """Unpack active `.mla.sbox` index into zero-copy `(c_sboxes, pe_sboxes)` `PackedKeySBoxes` views."""
        from horizonkv.qbox import PackedKeySBoxes

        S = self.sbox_size
        sbox_bytes_read = 0
        pcie_sbox_bytes = 0
        if self.box_index_mode == "ram" and self._can_retain_resident_ram_index(n_sb):
            nvme_sync, _ = self._ensure_resident_index("sbox", n_sb)
            sbox_bytes_read += nvme_sync
            assert self._res_ram_buf is not None
            sboxes_arr = np.frombuffer(self._res_ram_buf, dtype=self._box_dtype, count=n_sb)
            c_sb = PackedKeySBoxes(
                bmin=sboxes_arr["c_min"],
                bmax=sboxes_arr["c_max"],
                bscale=sboxes_arr["c_scale"],
                sbox_size=S,
                n_keys=n_sb * S,
            )
            pe_sb = PackedKeySBoxes(
                bmin=sboxes_arr["pe_min"],
                bmax=sboxes_arr["pe_max"],
                bscale=sboxes_arr["pe_scale"],
                sbox_size=S,
                n_keys=n_sb * S,
            )
            return c_sb, pe_sb, sbox_bytes_read, pcie_sbox_bytes
        if self.box_index_mode == "gpu":
            nvme_sync, pcie_sync = self._ensure_resident_index("sbox", n_sb)
            sbox_bytes_read += nvme_sync
            pcie_sbox_bytes += pcie_sync
            assert self._res_gpu_tensors is not None
            c_min_t, c_max_t, pe_min_t, pe_max_t, cs_t, ps_t, _, _ = self._res_gpu_tensors
            c_sb = PackedKeySBoxes(
                bmin=c_min_t[:n_sb].cpu().numpy(),
                bmax=c_max_t[:n_sb].cpu().numpy(),
                bscale=cs_t[:n_sb].cpu().numpy(),
                sbox_size=S,
                n_keys=n_sb * S,
            )
            pe_sb = PackedKeySBoxes(
                bmin=pe_min_t[:n_sb].cpu().numpy(),
                bmax=pe_max_t[:n_sb].cpu().numpy(),
                bscale=ps_t[:n_sb].cpu().numpy(),
                sbox_size=S,
                n_keys=n_sb * S,
            )
            return c_sb, pe_sb, sbox_bytes_read, pcie_sbox_bytes

        raw_sbox = self._pread_sbox_range(0, n_sb)
        sbox_bytes_read += n_sb * self._disk_box_bytes
        sboxes_arr = np.frombuffer(raw_sbox, dtype=self._box_dtype, count=n_sb)
        c_sb = PackedKeySBoxes(
            bmin=sboxes_arr["c_min"],
            bmax=sboxes_arr["c_max"],
            bscale=sboxes_arr["c_scale"],
            sbox_size=S,
            n_keys=n_sb * S,
        )
        pe_sb = PackedKeySBoxes(
            bmin=sboxes_arr["pe_min"],
            bmax=sboxes_arr["pe_max"],
            bscale=sboxes_arr["pe_scale"],
            sbox_size=S,
            n_keys=n_sb * S,
        )
        return c_sb, pe_sb, sbox_bytes_read, pcie_sbox_bytes

    def _select_candidate_blocks_disk(
        self,
        q_nope_abs: torch.Tensor,  # (N_Q, d_c)
        q_pe: torch.Tensor,        # (N_Q, d_pe)
        top_blocks_per_q: int,
        chunk_blocks: int = 16384,
        *,
        n_heads: int = 0,
        n_queries: int = 1,
        return_per_query: bool = False,
    ) -> tuple[Any, ...]:
        """Stage 1: Two-stage Level-2 Super-Box (`.mla.sbox`) + Level-1 Box-Bound (`.mla.box`) pruning.

        When `return_per_query=False` (default), returns `(sorted_unique_cand_blks, nvme_box_bytes_read, pcie_box_bytes)`.
        When `return_per_query=True`, returns `(sorted_unique_cand_blks, per_q_cands, nvme_box_bytes_read, pcie_box_bytes)`.
        """
        nb = self._n_blocks
        if nb == 0:
            empty = np.empty((0,), dtype=np.int32)
            return (empty, None, 0, 0) if return_per_query else (empty, 0, 0)
        if top_blocks_per_q <= 0 or nb <= top_blocks_per_q:
            all_b = np.arange(nb, dtype=np.int32)
            return (all_b, None, 0, 0) if return_per_query else (all_b, 0, 0)

        k_ub = max(1, top_blocks_per_q // 2)
        k_mid = max(1, top_blocks_per_q - k_ub)

        def _cap_ranked(ai: np.ndarray, av: np.ndarray, cap: int) -> np.ndarray:
            c = np.unique(ai.reshape(-1)).astype(np.int32)
            if cap > 0 and c.size > cap:
                blk_best: dict[int, float] = {}
                for b_id, sc in zip(ai.reshape(-1).tolist(), av.reshape(-1).tolist()):
                    if b_id not in blk_best or sc > blk_best[b_id]:
                        blk_best[b_id] = sc
                ranked = sorted(blk_best.items(), key=lambda kv: kv[1], reverse=True)
                c = np.sort(np.array([b for b, _ in ranked[:cap]], dtype=np.int32))
            return c

        # Decide whether Level-2 Super-Box pruning saves meaningful NVMe I/O
        S = self.sbox_size
        n_sb = self._n_sboxes if (S > 1 and self._has_sbox_active()) else 0
        eff_heads = n_heads if n_heads > 0 else int(q_nope_abs.reshape(-1, self.d_c).shape[0])
        eff_max_sboxes = (
            self.sbox_top_superboxes
            if self.sbox_top_superboxes > 0
            else max(128, 16 * eff_heads, self.max_cand_blocks)
        )
        use_sbox = (n_sb > eff_max_sboxes) and (n_sb * S <= nb)

        if use_sbox:
            # Stage 1a: Scan tiny Level-2 .mla.sbox index (8x smaller than .mla.box!)
            per_q_sboxes: Optional[list[np.ndarray]] = None
            q_total_rows = int(q_nope_abs.reshape(-1, self.d_c).shape[0])
            q_h_chunk = n_heads if n_heads > 0 else (q_total_rows // max(1, n_queries))
            if n_queries > 1 and q_h_chunk > 0 and (q_h_chunk * n_queries == q_total_rows):
                # Multi-token chunk QBox Stage-1a: unpack active .mla.sbox into zero-copy PackedKeySBoxes
                # and invoke select_candidate_mla_sboxes_chunk so 100% of query tokens in the chunk are
                # covered with zero stride blind spots while preserving exact per-query causal isolation.
                from horizonkv.qbox import qbox_score_mla_numpy, select_candidate_mla_sboxes_chunk

                c_sboxes, pe_sboxes, sbox_bytes_read, pcie_sbox_bytes = self._unpack_active_sboxes_qbox(n_sb)
                qc_3d = (
                    q_nope_abs.detach()
                    .to(device="cpu", dtype=torch.float32)
                    .reshape(n_queries, q_h_chunk, self.d_c)
                    .transpose(0, 1)
                    .contiguous()
                    .numpy()
                )
                qp_3d = (
                    q_pe.detach()
                    .to(device="cpu", dtype=torch.float32)
                    .reshape(n_queries, q_h_chunk, self.d_pe)
                    .transpose(0, 1)
                    .contiguous()
                    .numpy()
                )
                chunk_sboxes = select_candidate_mla_sboxes_chunk(
                    qc_3d,
                    qp_3d,
                    c_sboxes,
                    pe_sboxes,
                    top_sboxes=eff_max_sboxes,
                    q_block_size=min(16, n_queries),
                    ub_frac=0.75,
                    sink_sboxes=0,
                    local_sboxes=0,
                    max_sbox_exclusive=n_sb,
                )
                if return_per_query and n_heads > 0:
                    ub_q, mid_q = qbox_score_mla_numpy(
                        qc_3d, qp_3d, c_sboxes, pe_sboxes, q_block_size=1
                    )
                    per_q_sboxes = [
                        self._select_row_sboxes(ub_q[t], mid_q[t], eff_max_sboxes, ub_frac=0.75)
                        for t in range(n_queries)
                    ]
                    union_sboxes = np.unique(
                        np.concatenate([chunk_sboxes, *per_q_sboxes])
                    ).astype(np.int32)
                else:
                    union_sboxes = chunk_sboxes
            else:
                k_sb_u = max(24, k_ub)
                k_sb_d = max(24, k_ub)
                sb_nu, sb_iu, sb_nd, sb_id, sbox_bytes_read, pcie_sbox_bytes = self._scan_index_topk(
                    "sbox", n_sb, q_nope_abs, q_pe, k_sb_u, k_sb_d, chunk_blocks=chunk_blocks
                )
                if n_queries > 1 and n_heads > 0:
                    per_q_sboxes = [
                        self._rank_interleave_cap(
                            sb_iu[t * n_heads : (t + 1) * n_heads],
                            sb_nu[t * n_heads : (t + 1) * n_heads],
                            sb_id[t * n_heads : (t + 1) * n_heads],
                            sb_nd[t * n_heads : (t + 1) * n_heads],
                            eff_max_sboxes,
                            ub_to_alt_ratio=1,
                        )
                        for t in range(n_queries)
                    ]
                    union_sboxes = np.unique(np.concatenate(per_q_sboxes)).astype(np.int32)
                else:
                    union_sboxes = self._rank_interleave_cap(
                        sb_iu, sb_nu, sb_id, sb_nd, eff_max_sboxes, ub_to_alt_ratio=1
                    )

            # Stage 1b: Selective QD=16 parallel NVMe read of ONLY surviving Level-1 .mla.box spans (+ tail blocks)
            tail_b0 = n_sb * S
            l1_blk_ids, l1_raw, l1_box_bytes = self._read_box_spans_disk(union_sboxes, tail_b0, nb)
            box_bytes_read = sbox_bytes_read + l1_box_bytes
            pcie_box_bytes = pcie_sbox_bytes
            n_l1 = int(l1_blk_ids.size)
            if n_l1 == 0:
                empty = np.empty((0,), dtype=np.int32)
                return (empty, None, box_bytes_read, pcie_box_bytes) if return_per_query else (empty, box_bytes_read, pcie_box_bytes)

            qc_np = np.ascontiguousarray(q_nope_abs.detach().reshape(-1, self.d_c).to(device="cpu", dtype=torch.float32).numpy())
            qp_np = np.ascontiguousarray(q_pe.detach().reshape(-1, self.d_pe).to(device="cpu", dtype=torch.float32).numpy())
            ub_l1, mid_l1 = self._score_boxes_raw_cpu(qc_np, qp_np, l1_raw, n_l1)

            if n_queries > 1 and n_heads > 0 and per_q_sboxes is not None:
                # Strict per-query causal isolation: query t scores ONLY its own Stage-1a Super-Boxes (+ tail)!
                l1_sb_of_blk = np.where(l1_blk_ids < tail_b0, l1_blk_ids // S, -1)
                per_q_cands: list[np.ndarray] = []
                for t in range(n_queries):
                    allowed = (l1_sb_of_blk < 0) | np.isin(l1_sb_of_blk, per_q_sboxes[t])
                    sub_ids = l1_blk_ids[allowed]
                    if sub_ids.size == 0:
                        per_q_cands.append(np.empty((0,), dtype=np.int32))
                        continue
                    r0, r1 = t * n_heads, (t + 1) * n_heads
                    vu, iu_loc = self._topk_2d_np(ub_l1[r0:r1][:, allowed], k_ub)
                    vm, im_loc = self._topk_2d_np(mid_l1[r0:r1][:, allowed], k_mid)
                    nu, iu = self._merge_topk_chunks_norm([vu], [sub_ids[iu_loc]], k_ub)
                    nm, im = self._merge_topk_chunks_norm([vm], [sub_ids[im_loc]], k_mid)
                    per_q_cands.append(
                        _cap_ranked(np.concatenate([iu, im], axis=1), np.concatenate([nu, nm], axis=1), self.max_cand_blocks)
                    )
                non_empty = [c for c in per_q_cands if c.size > 0]
                cand = np.unique(np.concatenate(non_empty)).astype(np.int32) if non_empty else np.empty((0,), dtype=np.int32)
                return (
                    (cand, per_q_cands, box_bytes_read, pcie_box_bytes)
                    if return_per_query
                    else (cand, box_bytes_read, pcie_box_bytes)
                )

            vu, iu_loc = self._topk_2d_np(ub_l1, k_ub)
            vm, im_loc = self._topk_2d_np(mid_l1, k_mid)
            norm_u, idx_u = self._merge_topk_chunks_norm([vu], [l1_blk_ids[iu_loc]], k_ub)
            norm_m, idx_m = self._merge_topk_chunks_norm([vm], [l1_blk_ids[im_loc]], k_mid)
            all_v = np.concatenate([norm_u, norm_m], axis=1)
            all_i = np.concatenate([idx_u, idx_m], axis=1)
            cand = _cap_ranked(all_i, all_v, self.max_cand_blocks)
            return (
                (cand, None, box_bytes_read, pcie_box_bytes)
                if return_per_query
                else (cand, box_bytes_read, pcie_box_bytes)
            )

        # Flat Level-1 .mla.box scan (used when sbox_size=0, legacy v0.2/v0.3 sessions, or small contexts)
        norm_u, idx_u, norm_m, idx_m, box_bytes_read, pcie_box_bytes = self._scan_index_topk(
            "box", nb, q_nope_abs, q_pe, k_ub, k_mid, chunk_blocks=chunk_blocks
        )
        all_v = np.concatenate([norm_u, norm_m], axis=1)
        all_i = np.concatenate([idx_u, idx_m], axis=1)

        if n_queries > 1 and n_heads > 0:
            per_q_cands = [
                _cap_ranked(
                    all_i[t * n_heads : (t + 1) * n_heads],
                    all_v[t * n_heads : (t + 1) * n_heads],
                    self.max_cand_blocks,
                )
                for t in range(n_queries)
            ]
            cand = np.unique(np.concatenate(per_q_cands)).astype(np.int32)
            return (
                (cand, per_q_cands, box_bytes_read, pcie_box_bytes)
                if return_per_query
                else (cand, box_bytes_read, pcie_box_bytes)
            )

        cand = _cap_ranked(all_i, all_v, self.max_cand_blocks)
        return (
            (cand, None, box_bytes_read, pcie_box_bytes)
            if return_per_query
            else (cand, box_bytes_read, pcie_box_bytes)
        )

    def _select_candidate_blocks_ram(
        self,
        q_nope_abs: torch.Tensor,  # (N_Q, d_c)
        q_pe: torch.Tensor,        # (N_Q, d_pe)
        top_blocks_per_q: int,
        chunk_blocks: int = 16384,
        *,
        n_heads: int = 0,
        n_queries: int = 1,
        return_per_query: bool = False,
    ) -> tuple[Any, ...]:
        """Stage 1 (Host-RAM tier): Two-stage Level-2 Super-Box + Level-1 Box-Bound pruning in RAM via Zig SIMD."""
        self._ensure_ram_boxes_synced()
        nb = self._ram_boxes_n
        if nb == 0:
            empty = np.empty((0,), dtype=np.int32)
            return (empty, None) if return_per_query else (empty,)
        if top_blocks_per_q <= 0 or nb <= top_blocks_per_q:
            all_b = np.arange(nb, dtype=np.int32)
            return (all_b, None) if return_per_query else (all_b,)

        k_ub = max(1, top_blocks_per_q // 2)
        k_mid = max(1, top_blocks_per_q - k_ub)

        def _cap_ranked(ai: np.ndarray, av: np.ndarray, cap: int) -> np.ndarray:
            c = np.unique(ai.reshape(-1)).astype(np.int32)
            if cap > 0 and c.size > cap:
                blk_best: dict[int, float] = {}
                for b_id, sc in zip(ai.reshape(-1).tolist(), av.reshape(-1).tolist()):
                    if b_id not in blk_best or sc > blk_best[b_id]:
                        blk_best[b_id] = sc
                ranked = sorted(blk_best.items(), key=lambda kv: kv[1], reverse=True)
                c = np.sort(np.array([b for b, _ in ranked[:cap]], dtype=np.int32))
            return c

        qc_np = np.ascontiguousarray(q_nope_abs.detach().reshape(-1, self.d_c).to(device="cpu", dtype=torch.float32).numpy())
        qp_np = np.ascontiguousarray(q_pe.detach().reshape(-1, self.d_pe).to(device="cpu", dtype=torch.float32).numpy())

        def _scan_ram_arr_topk(
            arr: np.ndarray, count: int, ku: int, km: int, *, use_deb: bool = False
        ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
            tv_u: list[np.ndarray] = []
            ti_u: list[np.ndarray] = []
            tv_m: list[np.ndarray] = []
            ti_m: list[np.ndarray] = []
            for b0 in range(0, count, chunk_blocks):
                b1 = min(b0 + chunk_blocks, count)
                cnt = b1 - b0
                raw_slice = memoryview(arr[b0:b1]).cast("B")
                ub, mid = self._score_boxes_raw_cpu(qc_np, qp_np, raw_slice, cnt)
                alt = self._width_debiased_ub_cpu(qc_np, qp_np, ub, mid, raw_slice, cnt) if use_deb else mid
                vu, iu = self._topk_2d_np(ub, ku, offset=b0)
                vm, im = self._topk_2d_np(alt, km, offset=b0)
                tv_u.append(vu)
                ti_u.append(iu)
                tv_m.append(vm)
                ti_m.append(im)
            nu, iu_f = self._merge_topk_chunks_norm(tv_u, ti_u, ku)
            nm, im_f = self._merge_topk_chunks_norm(tv_m, ti_m, km)
            return nu, iu_f, nm, im_f

        S = self.sbox_size
        n_sb = self._ram_sboxes_n if (S > 1 and self._ram_sboxes is not None) else 0
        eff_heads = n_heads if n_heads > 0 else int(qc_np.shape[0])
        eff_max_sboxes = (
            self.sbox_top_superboxes
            if self.sbox_top_superboxes > 0
            else max(128, 16 * eff_heads, self.max_cand_blocks)
        )
        use_sbox = (n_sb > eff_max_sboxes) and (n_sb * S <= nb)
        assert self._ram_boxes is not None

        if use_sbox:
            assert self._ram_sboxes is not None
            per_q_sboxes: Optional[list[np.ndarray]] = None
            q_total_rows = int(qc_np.shape[0])
            q_h_chunk = n_heads if n_heads > 0 else (q_total_rows // max(1, n_queries))
            if n_queries > 1 and q_h_chunk > 0 and (q_h_chunk * n_queries == q_total_rows):
                from horizonkv.qbox import PackedKeySBoxes, qbox_score_mla_numpy, select_candidate_mla_sboxes_chunk

                sb_view = self._ram_sboxes[:n_sb]
                c_sboxes = PackedKeySBoxes(
                    bmin=sb_view["c_min"], bmax=sb_view["c_max"], bscale=sb_view["c_scale"], sbox_size=S, n_keys=n_sb * S
                )
                pe_sboxes = PackedKeySBoxes(
                    bmin=sb_view["pe_min"], bmax=sb_view["pe_max"], bscale=sb_view["pe_scale"], sbox_size=S, n_keys=n_sb * S
                )
                qc_3d = np.ascontiguousarray(qc_np.reshape(n_queries, q_h_chunk, self.d_c).transpose(1, 0, 2))
                qp_3d = np.ascontiguousarray(qp_np.reshape(n_queries, q_h_chunk, self.d_pe).transpose(1, 0, 2))
                chunk_sboxes = select_candidate_mla_sboxes_chunk(
                    qc_3d,
                    qp_3d,
                    c_sboxes,
                    pe_sboxes,
                    top_sboxes=eff_max_sboxes,
                    q_block_size=min(16, n_queries),
                    ub_frac=0.75,
                    sink_sboxes=0,
                    local_sboxes=0,
                    max_sbox_exclusive=n_sb,
                )
                if return_per_query and n_heads > 0:
                    ub_q, mid_q = qbox_score_mla_numpy(qc_3d, qp_3d, c_sboxes, pe_sboxes, q_block_size=1)
                    per_q_sboxes = [
                        self._select_row_sboxes(ub_q[t], mid_q[t], eff_max_sboxes, ub_frac=0.75)
                        for t in range(n_queries)
                    ]
                    union_sboxes = np.unique(np.concatenate([chunk_sboxes, *per_q_sboxes])).astype(np.int32)
                else:
                    union_sboxes = chunk_sboxes
            else:
                k_sb_u = max(24, k_ub)
                k_sb_d = max(24, k_ub)
                sb_nu, sb_iu, sb_nd, sb_id = _scan_ram_arr_topk(
                    self._ram_sboxes, n_sb, k_sb_u, k_sb_d, use_deb=True
                )
                if n_queries > 1 and n_heads > 0:
                    per_q_sboxes = [
                        self._rank_interleave_cap(
                            sb_iu[t * n_heads : (t + 1) * n_heads],
                            sb_nu[t * n_heads : (t + 1) * n_heads],
                            sb_id[t * n_heads : (t + 1) * n_heads],
                            sb_nd[t * n_heads : (t + 1) * n_heads],
                            eff_max_sboxes,
                            ub_to_alt_ratio=1,
                        )
                        for t in range(n_queries)
                    ]
                    union_sboxes = np.unique(np.concatenate(per_q_sboxes)).astype(np.int32)
                else:
                    union_sboxes = self._rank_interleave_cap(
                        sb_iu, sb_nu, sb_id, sb_nd, eff_max_sboxes, ub_to_alt_ratio=1
                    )

            # Stage 1b: Gather surviving Level-1 boxes directly from RAM (+ tail blocks) and score via Zig SIMD
            tail_b0 = n_sb * S
            id_parts: list[np.ndarray] = []
            if union_sboxes.size > 0:
                sb_sorted = np.unique(union_sboxes).astype(np.int32)
                id_parts.append((sb_sorted[:, None] * S + np.arange(S, dtype=np.int32)[None, :]).reshape(-1))
            if tail_b0 < nb:
                id_parts.append(np.arange(tail_b0, nb, dtype=np.int32))
            if not id_parts:
                empty = np.empty((0,), dtype=np.int32)
                return (empty, None) if return_per_query else (empty,)
            l1_blk_ids = id_parts[0] if len(id_parts) == 1 else np.concatenate(id_parts, axis=0)
            l1_blk_ids = l1_blk_ids[l1_blk_ids < nb]
            n_l1 = int(l1_blk_ids.size)
            if n_l1 == 0:
                empty = np.empty((0,), dtype=np.int32)
                return (empty, None) if return_per_query else (empty,)
            l1_arr = np.ascontiguousarray(self._ram_boxes[l1_blk_ids])
            ub_l1, mid_l1 = self._score_boxes_raw_cpu(qc_np, qp_np, memoryview(l1_arr).cast("B"), n_l1)

            if n_queries > 1 and n_heads > 0 and per_q_sboxes is not None:
                l1_sb_of_blk = np.where(l1_blk_ids < tail_b0, l1_blk_ids // S, -1)
                per_q_cands: list[np.ndarray] = []
                for t in range(n_queries):
                    allowed = (l1_sb_of_blk < 0) | np.isin(l1_sb_of_blk, per_q_sboxes[t])
                    sub_ids = l1_blk_ids[allowed]
                    if sub_ids.size == 0:
                        per_q_cands.append(np.empty((0,), dtype=np.int32))
                        continue
                    r0, r1 = t * n_heads, (t + 1) * n_heads
                    vu, iu_loc = self._topk_2d_np(ub_l1[r0:r1][:, allowed], k_ub)
                    vm, im_loc = self._topk_2d_np(mid_l1[r0:r1][:, allowed], k_mid)
                    nu, iu = self._merge_topk_chunks_norm([vu], [sub_ids[iu_loc]], k_ub)
                    nm, im = self._merge_topk_chunks_norm([vm], [sub_ids[im_loc]], k_mid)
                    per_q_cands.append(
                        _cap_ranked(np.concatenate([iu, im], axis=1), np.concatenate([nu, nm], axis=1), self.max_cand_blocks)
                    )
                non_empty = [c for c in per_q_cands if c.size > 0]
                cand = np.unique(np.concatenate(non_empty)).astype(np.int32) if non_empty else np.empty((0,), dtype=np.int32)
                return (cand, per_q_cands) if return_per_query else (cand,)

            vu, iu_loc = self._topk_2d_np(ub_l1, k_ub)
            vm, im_loc = self._topk_2d_np(mid_l1, k_mid)
            norm_u, idx_u = self._merge_topk_chunks_norm([vu], [l1_blk_ids[iu_loc]], k_ub)
            norm_m, idx_m = self._merge_topk_chunks_norm([vm], [l1_blk_ids[im_loc]], k_mid)
            cand = _cap_ranked(np.concatenate([idx_u, idx_m], axis=1), np.concatenate([norm_u, norm_m], axis=1), self.max_cand_blocks)
            return (cand, None) if return_per_query else (cand,)

        # Flat Level-1 RAM box scan
        norm_u, idx_u, norm_m, idx_m = _scan_ram_arr_topk(self._ram_boxes, nb, k_ub, k_mid)
        all_v = np.concatenate([norm_u, norm_m], axis=1)
        all_i = np.concatenate([idx_u, idx_m], axis=1)
        if n_queries > 1 and n_heads > 0:
            per_q_cands = [
                _cap_ranked(
                    all_i[t * n_heads : (t + 1) * n_heads],
                    all_v[t * n_heads : (t + 1) * n_heads],
                    self.max_cand_blocks,
                )
                for t in range(n_queries)
            ]
            cand = np.unique(np.concatenate(per_q_cands)).astype(np.int32)
            return (cand, per_q_cands) if return_per_query else (cand,)
        cand = _cap_ranked(all_i, all_v, self.max_cand_blocks)
        return (cand, None) if return_per_query else (cand,)

    def _gather_cold_indices(
        self,
        sel_idx: np.ndarray,
        cached_blks: Optional[dict[int, np.ndarray]] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
        """Gather sorted unique cold indices `[0, _n_cold)` and dequantize on `self.device`.

        Transfers packed `int8` + `fp16` scales to `self.device` (half the PCIe bandwidth
        of `bf16`/`fp16`!) and dequantizes on-device. Returns `(c, pe, pos, extra_blk_bytes)`.
        """
        sel_idx = np.asarray(sel_idx, dtype=np.int32)
        if sel_idx.size == 0:
            return (
                torch.empty((0, self.d_c), device=self.device, dtype=self.dtype),
                torch.empty((0, self.d_pe), device=self.device, dtype=self.dtype),
                torch.empty((0,), device=self.device, dtype=torch.int32),
                0,
            )

        extra_blk_bytes = 0
        if not self.is_disk:
            c_i8 = np.ascontiguousarray(self._ram_c[sel_idx])
            pe_i8 = np.ascontiguousarray(self._ram_pe[sel_idx])
            cs = np.ascontiguousarray(self._ram_cs[sel_idx])
            ps = np.ascontiguousarray(self._ram_ps[sel_idx])
            pos = np.ascontiguousarray(self._ram_pos[sel_idx])
        else:
            B = self.box_block_size
            n_disk_tok = self._n_blocks * B
            disk_mask = sel_idx < n_disk_tok
            disk_idx = sel_idx[disk_mask]
            tail_idx = sel_idx[~disk_mask] - n_disk_tok

            c_l, pe_l, cs_l, ps_l, p_l = [], [], [], [], []
            if disk_idx.size > 0:
                need_blks = np.unique(disk_idx // B).astype(np.int32)
                cache = {} if cached_blks is None else cached_blks
                miss = np.array([b for b in need_blks if int(b) not in cache], dtype=np.int32)
                if miss.size > 0:
                    fetched, extra_blk_bytes = self._read_blocks_disk(miss)
                    for i, b in enumerate(miss.tolist()):
                        cache[b] = fetched[i]

                blk_ids = disk_idx // B
                tok_offs = disk_idx % B
                md = int(disk_idx.size)
                cd = np.empty((md, self.d_c), dtype=np.int8)
                ped = np.empty((md, self.d_pe), dtype=np.int8)
                csd = np.empty((md,), dtype=np.float16)
                psd = np.empty((md,), dtype=np.float16)
                pd = np.empty((md,), dtype=np.int32)
                ptr = 0
                for b in need_blks.tolist():
                    rec = cache[b]
                    end = ptr
                    while end < md and int(blk_ids[end]) == b:
                        end += 1
                    offs = tok_offs[ptr:end]
                    cd[ptr:end] = rec["c"][offs]
                    ped[ptr:end] = rec["pe"][offs]
                    csd[ptr:end] = rec["cs"][offs]
                    psd[ptr:end] = rec["ps"][offs]
                    pd[ptr:end] = rec["pos"][offs]
                    ptr = end
                c_l.append(cd)
                pe_l.append(ped)
                cs_l.append(csd)
                ps_l.append(psd)
                p_l.append(pd)

            if tail_idx.size > 0:
                c_l.append(self._tail_c[tail_idx])
                pe_l.append(self._tail_pe[tail_idx])
                cs_l.append(self._tail_cs[tail_idx])
                ps_l.append(self._tail_ps[tail_idx])
                p_l.append(self._tail_pos[tail_idx])

            if len(c_l) == 1:
                c_i8, pe_i8, cs, ps, pos = c_l[0], pe_l[0], cs_l[0], ps_l[0], p_l[0]
            else:
                c_i8 = np.concatenate(c_l, axis=0)
                pe_i8 = np.concatenate(pe_l, axis=0)
                cs = np.concatenate(cs_l, axis=0)
                ps = np.concatenate(ps_l, axis=0)
                pos = np.concatenate(p_l, axis=0)

        # Transfer compact int8 + fp16 scales to device via reusable pinned staging and dequantize on-device
        c_t, pe_t, cs_t, ps_t, pos_t = self._stage_int8_to_device(c_i8, pe_i8, cs, ps, pos)
        assert pos_t is not None
        c_out = (c_t.to(torch.float32) * cs_t[:, None]).to(self.dtype)
        pe_out = (pe_t.to(torch.float32) * ps_t[:, None]).to(self.dtype)
        return c_out, pe_out, pos_t, extra_blk_bytes

    @torch.no_grad()
    def query_cold(
        self,
        q_nope_abs: torch.Tensor,  # (H, L_q, d_c) or (1, H, L_q, d_c) or (N_Q, d_c)
        q_pe: torch.Tensor,        # (H, L_q, d_pe) or (1, H, L_q, d_pe) or (N_Q, d_pe)
        *,
        k_per_q: Optional[int] = None,
        top_tokens: Optional[int] = None,
        expand_lo: Optional[int] = None,
        expand_hi: Optional[int] = None,
        chunk_toks: int = 16384,
        return_positions: bool = False,
        return_query_mask: bool = False,
        key_padding_mask: Optional[torch.Tensor] = None,
    ) -> tuple[Any, ...]:
        """Exact `UB(q, b)` pruning -> coalesced NVMe pread -> exact absorbed-MLA scoring
        (`q_nope_abs @ c_KV^T + q_pe @ k_pe^T`) -> per-query-head top-K union -> `[-1..+4]`
        contiguous span expansion.

        When `L_q > 1`, shares a single coalesced NVMe read across all queries while computing
        each query's candidate set independently and attaching an exact `(L_q, n_sel)` boolean
        per-query mask so future queries never influence earlier queries' outputs.
        """
        t0 = time.perf_counter()
        qc_2, qp_2, n_heads, L_q = _flatten_queries_by_pos(q_nope_abs, q_pe, self.d_c, self.d_pe)

        def _pack_ret(
            c_t: torch.Tensor,
            pe_t: torch.Tensor,
            pos_t: torch.Tensor,
            q_mask_t: Optional[torch.Tensor],
        ) -> tuple[Any, ...]:
            if q_mask_t is not None:
                c_t._hkv_per_query_mask = q_mask_t
            out: list[Any] = [c_t, pe_t]
            if return_positions:
                out.append(pos_t)
            if return_query_mask:
                out.append(q_mask_t)
            return tuple(out)

        n = self._n_cold
        if n == 0:
            self.last_query_stats = {
                "n_cold": 0,
                "n_total_blocks": 0,
                "n_cand_blocks": 0,
                "prune_ratio": 0.0,
                "n_cold_selected": 0,
                "nvme_box_bytes_read": 0,
                "nvme_blk_bytes_read": 0,
                "selected_payload_bytes": 0,
                "selected_dtype_bytes": 0,
                "candidate_h2d_bytes": 0,
                "selected_h2d_bytes": 0,
                "pcie_kv_int8_bytes": 0,
                "pcie_kv_dtype_bytes": 0,
                "pcie_box_bytes": 0,
                "pcie_verify_bytes": 0,
                "pcie_total_h2d_bytes": 0,
                "box_scan_ms": 0.0,
                "blk_pread_ms": 0.0,
                "verify_ms": 0.0,
                "total_query_ms": 0.0,
                "async_prefetch": 0,
                "async_prefetch_wait_ms": 0.0,
            }
            empty_c = torch.empty((0, self.d_c), device=self.device, dtype=self.dtype)
            empty_pe = torch.empty((0, self.d_pe), device=self.device, dtype=self.dtype)
            empty_pos = torch.empty((0,), device=self.device, dtype=torch.int32)
            empty_mask = (
                torch.empty((L_q, 0), device=self.device, dtype=torch.bool)
                if (L_q > 1 or return_query_mask)
                else None
            )
            return _pack_ret(empty_c, empty_pe, empty_pos, empty_mask)

        kpm_np: Optional[np.ndarray] = None
        if key_padding_mask is not None:
            kpm_1d = (key_padding_mask.detach().reshape(-1) != 0).to(device="cpu").numpy()
            if not bool(np.all(kpm_1d)):
                kpm_np = kpm_1d

        kpq = self.k_per_query if k_per_q is None else int(k_per_q)
        ttok = self.top_tokens if top_tokens is None else int(top_tokens)
        elo = self.expand_lo if expand_lo is None else int(expand_lo)
        ehi = self.expand_hi if expand_hi is None else int(expand_hi)

        is_cuda_dev = self.device.type == "cuda"

        # Fast path when entire cold archive fits under budget (and no padded tokens to skip)
        eff_fast_budget = min(ttok if ttok > 0 else kpq, self.max_l4_tokens)
        if kpm_np is None and n <= eff_fast_budget:
            all_idx = np.arange(n, dtype=np.int32)
            c_out, pe_out, pos_out, blk_bytes = self._gather_cold_indices(all_idx)
            self._last_sel_cold_idx = all_idx
            dt_ms = (time.perf_counter() - t0) * 1000.0
            sel_payload_b = int(n * (self._pcie_tok_int8_bytes + 4))
            sel_dt_b = int(n * (self.d_c + self.d_pe) * self.sink_c.element_size())
            sel_h2d_b = sel_payload_b if is_cuda_dev else 0
            self.last_query_stats = {
                "n_cold": n,
                "n_total_blocks": self._n_blocks,
                "n_cand_blocks": self._n_blocks,
                "prune_ratio": 0.0,
                "n_cold_selected": n,
                "nvme_box_bytes_read": 0,
                "nvme_blk_bytes_read": blk_bytes,
                "selected_payload_bytes": sel_payload_b,
                "selected_dtype_bytes": sel_dt_b,
                "candidate_h2d_bytes": 0,
                "selected_h2d_bytes": sel_h2d_b,
                "pcie_kv_int8_bytes": sel_h2d_b,
                "pcie_kv_dtype_bytes": sel_dt_b if is_cuda_dev else 0,
                "pcie_box_bytes": 0,
                "pcie_verify_bytes": 0,
                "pcie_total_h2d_bytes": sel_h2d_b,
                "box_scan_ms": 0.0,
                "blk_pread_ms": dt_ms,
                "verify_ms": 0.0,
                "total_query_ms": dt_ms,
                "async_prefetch": 0,
                "async_prefetch_wait_ms": 0.0,
            }
            q_mask_t = (
                torch.ones((L_q, n), device=self.device, dtype=torch.bool)
                if (L_q > 1 or return_query_mask)
                else None
            )
            return _pack_ret(c_out, pe_out, pos_out, q_mask_t)

        blk_cache: Optional[dict[int, np.ndarray]] = None
        per_q_cands: Optional[list[np.ndarray]] = None
        box_bytes_read = 0
        blk_bytes_read = 0
        pcie_box_bytes = 0
        box_scan_ms = 0.0
        blk_pread_ms = 0.0
        n_cand_blocks = self._n_blocks

        if self.is_disk:
            B = self.box_block_size
            top_b = max(self.box_top_blocks, 2 * kpq, (ttok + B - 1) // B * 2) if self.box_top_blocks > 0 else 0
            t_b0 = time.perf_counter()
            cand_blks, per_q_cands, box_bytes_read, pcie_box_bytes = self._select_candidate_blocks_disk(
                qc_2,
                qp_2,
                top_blocks_per_q=top_b,
                n_heads=n_heads,
                n_queries=L_q,
                return_per_query=True,
            )
            box_scan_ms = (time.perf_counter() - t_b0) * 1000.0
            n_cand_blocks = int(cand_blks.size)

            t_r0 = time.perf_counter()
            blks_data, blk_bytes_read = self._read_blocks_disk(cand_blks)
            blk_pread_ms = (time.perf_counter() - t_r0) * 1000.0
            blk_cache = {int(b): blks_data[i] for i, b in enumerate(cand_blks.tolist())}

            c_parts, pe_parts, cs_parts, ps_parts, gidx_parts, pos_parts = [], [], [], [], [], []
            need_pos_cand = (kpm_np is not None) or is_cuda_dev
            if cand_blks.size > 0:
                c_parts.append(blks_data["c"].reshape(-1, self.d_c))
                pe_parts.append(blks_data["pe"].reshape(-1, self.d_pe))
                cs_parts.append(blks_data["cs"].reshape(-1))
                ps_parts.append(blks_data["ps"].reshape(-1))
                gidx_parts.append(
                    (cand_blks[:, None] * B + np.arange(B, dtype=np.int32)[None, :]).reshape(-1)
                )
                if need_pos_cand:
                    pos_parts.append(blks_data["pos"].reshape(-1))
            if self._tail_n > 0:
                tn = self._tail_n
                c_parts.append(self._tail_c[:tn])
                pe_parts.append(self._tail_pe[:tn])
                cs_parts.append(self._tail_cs[:tn])
                ps_parts.append(self._tail_ps[:tn])
                gidx_parts.append(np.arange(self._n_blocks * B, n, dtype=np.int32))
                if need_pos_cand:
                    pos_parts.append(self._tail_pos[:tn])

            c_cand = c_parts[0] if len(c_parts) == 1 else np.concatenate(c_parts, axis=0)
            pe_cand = pe_parts[0] if len(pe_parts) == 1 else np.concatenate(pe_parts, axis=0)
            cs_cand = cs_parts[0] if len(cs_parts) == 1 else np.concatenate(cs_parts, axis=0)
            ps_cand = ps_parts[0] if len(ps_parts) == 1 else np.concatenate(ps_parts, axis=0)
            gidx_cand = gidx_parts[0] if len(gidx_parts) == 1 else np.concatenate(gidx_parts, axis=0)
            pos_cand = (
                (pos_parts[0] if len(pos_parts) == 1 else np.concatenate(pos_parts, axis=0))
                if need_pos_cand
                else None
            )
        else:
            B = self.box_block_size
            top_b = max(self.box_top_blocks, 2 * kpq, (ttok + B - 1) // B * 2) if self.box_top_blocks > 0 else 0
            nb_ram = n // B
            can_build_ram_idx = True
            need_pos_cand = (kpm_np is not None) or is_cuda_dev
            if self._ram_boxes_n < nb_ram and self._ram_budget_active():
                est_idx_cnt = nb_ram + ((nb_ram // self.sbox_size) if self.sbox_size > 1 else 0)
                if self._ram_cap * self._tok_bytes + est_idx_cnt * self._box_bytes > self._ram_budget_bytes:
                    can_build_ram_idx = False
            if top_b > 0 and nb_ram > top_b and can_build_ram_idx:
                t_b0 = time.perf_counter()
                cand_blks, per_q_cands = self._select_candidate_blocks_ram(
                    qc_2,
                    qp_2,
                    top_blocks_per_q=top_b,
                    n_heads=n_heads,
                    n_queries=L_q,
                    return_per_query=True,
                )
                box_scan_ms = (time.perf_counter() - t_b0) * 1000.0
                n_cand_blocks = int(cand_blks.size)
                idx_parts: list[np.ndarray] = []
                if cand_blks.size > 0:
                    idx_parts.append(
                        (cand_blks[:, None] * B + np.arange(B, dtype=np.int32)[None, :]).reshape(-1)
                    )
                ram_tail_start = nb_ram * B
                if ram_tail_start < n:
                    idx_parts.append(np.arange(ram_tail_start, n, dtype=np.int32))
                gidx_cand = (
                    idx_parts[0]
                    if len(idx_parts) == 1
                    else (np.concatenate(idx_parts, axis=0) if idx_parts else np.empty((0,), dtype=np.int32))
                )
                c_cand = self._ram_c[gidx_cand]
                pe_cand = self._ram_pe[gidx_cand]
                cs_cand = self._ram_cs[gidx_cand]
                ps_cand = self._ram_ps[gidx_cand]
                pos_cand = self._ram_pos[gidx_cand] if need_pos_cand else None
            else:
                n_cand_blocks = self._ram_boxes_n
                c_cand = self._ram_c[:n]
                pe_cand = self._ram_pe[:n]
                cs_cand = self._ram_cs[:n]
                ps_cand = self._ram_ps[:n]
                gidx_cand = np.arange(n, dtype=np.int32)
                pos_cand = self._ram_pos[:n] if need_pos_cand else None

        cand_valid_np: Optional[np.ndarray] = None
        if kpm_np is not None and pos_cand is not None:
            kpm_len = int(kpm_np.size)
            if kpm_len > 0:
                in_rng = (pos_cand >= 0) & (pos_cand < kpm_len)
                cand_valid_np = np.where(in_rng, kpm_np[np.clip(pos_cand, 0, kpm_len - 1)], True)
                if bool(np.all(cand_valid_np)):
                    cand_valid_np = None

        # Stage 2: Exact absorbed-MLA int8 scoring via torch.matmul on score_dev (CUDA/CPU)
        t_v0 = time.perf_counter()
        nc = int(c_cand.shape[0])
        score_dev = self._resolve_score_device()
        mm_dtype = _matmul_dtype_for_device(score_dev)
        qc_s = qc_2.to(device=score_dev, dtype=mm_dtype)
        qp_s = qp_2.to(device=score_dev, dtype=mm_dtype)
        reuse_gpu_cand = bool(
            is_cuda_dev
            and score_dev == self.device
            and 0 < nc <= chunk_toks
            and pos_cand is not None
        )
        cached_gpu_cand: Optional[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = None
        candidate_h2d_bytes = (
            int(nc * (self._pcie_tok_int8_bytes + (4 if reuse_gpu_cand else 0)))
            if score_dev.type == "cuda"
            else 0
        )

        def _merge_topk_chunks(
            tv: list[np.ndarray], ti: list[np.ndarray]
        ) -> tuple[np.ndarray, np.ndarray]:
            if not tv:
                return np.empty((0, 0), dtype=np.float32), np.empty((0, 0), dtype=np.int32)
            if len(tv) == 1:
                return tv[0], ti[0]
            all_v = np.concatenate(tv, axis=1)
            all_i = np.concatenate(ti, axis=1)
            k_f = min(kpq, all_v.shape[1])
            part = np.argpartition(-all_v, k_f - 1, axis=1)[:, :k_f]
            return np.take_along_axis(all_v, part, axis=1), np.take_along_axis(all_i, part, axis=1)

        def _select_hits_from_topk(bv: np.ndarray, bi: np.ndarray) -> np.ndarray:
            if bv.size == 0:
                return np.empty((0,), dtype=np.int32)
            finite_mask = np.isfinite(bv)
            if not np.any(finite_mask):
                return np.empty((0,), dtype=np.int32)
            row_max = np.where(finite_mask, bv, -np.inf).max(axis=1, keepdims=True)
            norm_v = bv - row_max  # 0.0 for every head's #1 cold match
            hit_best: dict[int, float] = {}
            for idx_val, sc_val, is_fin in zip(
                bi.reshape(-1).tolist(),
                norm_v.reshape(-1).tolist(),
                finite_mask.reshape(-1).tolist(),
            ):
                if not is_fin:
                    continue
                if idx_val not in hit_best or sc_val > hit_best[idx_val]:
                    hit_best[idx_val] = sc_val
            if not hit_best:
                return np.empty((0,), dtype=np.int32)
            span_len = max(1, ehi - elo + 1) if (elo < 0 or ehi > 0) else 1
            max_seeds = max(1, self.max_l4_tokens // span_len)
            if ttok > 0:
                max_seeds = min(max_seeds, ttok)
            if len(hit_best) > max_seeds:
                ranked_hits = sorted(hit_best.items(), key=lambda kv: kv[1], reverse=True)
                seed_hits = np.array([idx for idx, _ in ranked_hits[:max_seeds]], dtype=np.int32)
            else:
                seed_hits = np.array(list(hit_best.keys()), dtype=np.int32)

            if elo < 0 or ehi > 0:
                offsets = np.arange(elo, ehi + 1, dtype=np.int32)[None, :]
                expanded = np.clip(seed_hits[:, None] + offsets, 0, n - 1).reshape(-1)
            else:
                expanded = seed_hits
            sel_q = np.unique(expanded).astype(np.int32)
            if sel_q.size > self.max_l4_tokens:
                sel_q = sel_q[: self.max_l4_tokens]
            return sel_q

        if L_q > 1 and per_q_cands is not None:
            # Per-query isolated Stage-2 selection over shared NVMe/RAM blocks: each query sees ONLY
            # its own Stage-1 blocks (+ tail) in identical relative order, guaranteeing 0.0 causal leakage!
            B = self.box_block_size
            n_disk_tok = (self._n_blocks if self.is_disk else self._ram_boxes_n) * B
            tok_blk_id = np.where(gidx_cand < n_disk_tok, gidx_cand // B, -1)
            per_q_tv: list[list[np.ndarray]] = [[] for _ in range(L_q)]
            per_q_ti: list[list[np.ndarray]] = [[] for _ in range(L_q)]
            for s0 in range(0, nc, chunk_toks):
                s1 = min(s0 + chunk_toks, nc)
                pos_slice = pos_cand[s0:s1] if (reuse_gpu_cand and pos_cand is not None) else None
                c_i8_d, pe_i8_d, cs_blk, ps_blk, pos_d = self._stage_int8_to_device(
                    c_cand[s0:s1],
                    pe_cand[s0:s1],
                    cs_cand[s0:s1],
                    ps_cand[s0:s1],
                    pos_slice,
                    target_device=score_dev,
                )
                if reuse_gpu_cand and pos_d is not None:
                    cached_gpu_cand = (c_i8_d, pe_i8_d, cs_blk, ps_blk, pos_d)
                c_blk = c_i8_d.to(dtype=mm_dtype)
                pe_blk = pe_i8_d.to(dtype=mm_dtype)

                lg = (
                    torch.matmul(qc_s, c_blk.T).float() * cs_blk[None, :]
                    + torch.matmul(qp_s, pe_blk.T).float() * ps_blk[None, :]
                )
                if cand_valid_np is not None:
                    v_chunk = cand_valid_np[s0:s1]
                    if not bool(np.all(v_chunk)):
                        lg = lg.masked_fill(
                            ~torch.from_numpy(v_chunk).to(device=score_dev)[None, :], float("-inf")
                        )

                chunk_blks = tok_blk_id[s0:s1]
                chunk_gidx = gidx_cand[s0:s1]
                for t in range(L_q):
                    allowed_np = (chunk_blks < 0) | np.isin(chunk_blks, per_q_cands[t])
                    if not np.any(allowed_np):
                        continue
                    allowed_t = torch.from_numpy(allowed_np).to(device=score_dev)
                    lg_t = lg[t * n_heads : (t + 1) * n_heads][:, allowed_t]
                    gidx_t = chunk_gidx[allowed_np]
                    cnt_t = int(lg_t.shape[1])
                    k_c = min(kpq, cnt_t)
                    if k_c >= cnt_t:
                        val_c = lg_t
                        idx_c = torch.arange(cnt_t, device=score_dev, dtype=torch.int32)[None, :].expand_as(lg_t)
                    else:
                        val_c, idx_c = torch.topk(lg_t, k=k_c, dim=1, largest=True, sorted=False)
                    per_q_tv[t].append(val_c.cpu().numpy())
                    per_q_ti[t].append(gidx_t[idx_c.to(torch.int32).cpu().numpy()])

            per_q_sels = [
                _select_hits_from_topk(*_merge_topk_chunks(per_q_tv[t], per_q_ti[t]))
                for t in range(L_q)
            ]
        else:
            top_vals: list[np.ndarray] = []
            top_idxs: list[np.ndarray] = []
            for s0 in range(0, nc, chunk_toks):
                s1 = min(s0 + chunk_toks, nc)
                cnt = s1 - s0
                pos_slice = pos_cand[s0:s1] if (reuse_gpu_cand and pos_cand is not None) else None
                c_i8_d, pe_i8_d, cs_blk, ps_blk, pos_d = self._stage_int8_to_device(
                    c_cand[s0:s1],
                    pe_cand[s0:s1],
                    cs_cand[s0:s1],
                    ps_cand[s0:s1],
                    pos_slice,
                    target_device=score_dev,
                )
                if reuse_gpu_cand and pos_d is not None:
                    cached_gpu_cand = (c_i8_d, pe_i8_d, cs_blk, ps_blk, pos_d)
                c_blk = c_i8_d.to(dtype=mm_dtype)
                pe_blk = pe_i8_d.to(dtype=mm_dtype)

                lg = (
                    torch.matmul(qc_s, c_blk.T).float() * cs_blk[None, :]
                    + torch.matmul(qp_s, pe_blk.T).float() * ps_blk[None, :]
                )
                if cand_valid_np is not None:
                    v_chunk = cand_valid_np[s0:s1]
                    if not bool(np.all(v_chunk)):
                        lg = lg.masked_fill(
                            ~torch.from_numpy(v_chunk).to(device=score_dev)[None, :], float("-inf")
                        )

                k_c = min(kpq, cnt)
                if k_c >= cnt:
                    val_c = lg
                    idx_c = torch.arange(cnt, device=score_dev, dtype=torch.int32)[None, :].expand_as(lg)
                else:
                    val_c, idx_c = torch.topk(lg, k=k_c, dim=1, largest=True, sorted=False)
                top_vals.append(val_c.cpu().numpy())
                top_idxs.append(gidx_cand[idx_c.to(torch.int32).cpu().numpy() + s0])

            best_v, best_i = _merge_topk_chunks(top_vals, top_idxs)
            if L_q > 1:
                per_q_sels = [
                    _select_hits_from_topk(
                        best_v[t * n_heads : (t + 1) * n_heads],
                        best_i[t * n_heads : (t + 1) * n_heads],
                    )
                    for t in range(L_q)
                ]
            else:
                per_q_sels = [_select_hits_from_topk(best_v, best_i)]

        if L_q > 1:
            non_empty = [s for s in per_q_sels if s.size > 0]
            sel = (
                np.unique(np.concatenate(non_empty)).astype(np.int32)
                if non_empty
                else np.empty((0,), dtype=np.int32)
            )
            l4_mask_np = np.zeros((L_q, sel.size), dtype=np.bool_)
            if sel.size > 0:
                for t, sel_t in enumerate(per_q_sels):
                    if sel_t.size > 0:
                        l4_mask_np[t, np.searchsorted(sel, sel_t)] = True
            q_mask_t: Optional[torch.Tensor] = torch.from_numpy(l4_mask_np).to(device=self.device)
        else:
            sel = per_q_sels[0]
            q_mask_t = (
                torch.ones((1, int(sel.size)), device=self.device, dtype=torch.bool)
                if return_query_mask
                else None
            )

        extra_blk_bytes = 0
        n_sel = int(sel.size)
        n_gpu_reused = 0
        if cached_gpu_cand is not None and n_sel > 0:
            # Reuse Stage-2 GPU-resident int8 candidates directly (eliminating duplicate PCIe H2D!)
            c_i8_gpu, pe_i8_gpu, cs_gpu, ps_gpu, pos_gpu = cached_gpu_cand
            loc = np.searchsorted(gidx_cand, sel)
            in_cand = (loc < gidx_cand.size) & (gidx_cand[np.minimum(loc, gidx_cand.size - 1)] == sel)
            n_gpu_reused = int(in_cand.sum())
            if n_gpu_reused == n_sel:
                idx_t = torch.from_numpy(loc.astype(np.int64, copy=False)).to(device=self.device)
                c_out = (c_i8_gpu.index_select(0, idx_t).to(torch.float32) * cs_gpu.index_select(0, idx_t)[:, None]).to(self.dtype)
                pe_out = (pe_i8_gpu.index_select(0, idx_t).to(torch.float32) * ps_gpu.index_select(0, idx_t)[:, None]).to(self.dtype)
                pos_out = pos_gpu.index_select(0, idx_t)
            elif n_gpu_reused > 0:
                hit_pos_out = np.flatnonzero(in_cand)
                miss_pos_out = np.flatnonzero(~in_cand)
                hit_slots_t = torch.from_numpy(loc[hit_pos_out].astype(np.int64, copy=False)).to(device=self.device)
                c_hits = (c_i8_gpu.index_select(0, hit_slots_t).to(torch.float32) * cs_gpu.index_select(0, hit_slots_t)[:, None]).to(self.dtype)
                pe_hits = (pe_i8_gpu.index_select(0, hit_slots_t).to(torch.float32) * ps_gpu.index_select(0, hit_slots_t)[:, None]).to(self.dtype)
                pos_hits = pos_gpu.index_select(0, hit_slots_t)

                c_miss, pe_miss, pos_miss, extra_blk_bytes = self._gather_cold_indices(
                    sel[miss_pos_out], cached_blks=blk_cache
                )
                c_out = torch.empty((n_sel, self.d_c), device=self.device, dtype=self.dtype)
                pe_out = torch.empty((n_sel, self.d_pe), device=self.device, dtype=self.dtype)
                pos_out = torch.empty((n_sel,), device=self.device, dtype=torch.int32)
                hit_dst_t = torch.from_numpy(hit_pos_out.astype(np.int64, copy=False)).to(device=self.device)
                miss_dst_t = torch.from_numpy(miss_pos_out.astype(np.int64, copy=False)).to(device=self.device)
                c_out.index_copy_(0, hit_dst_t, c_hits)
                pe_out.index_copy_(0, hit_dst_t, pe_hits)
                pos_out.index_copy_(0, hit_dst_t, pos_hits)
                c_out.index_copy_(0, miss_dst_t, c_miss)
                pe_out.index_copy_(0, miss_dst_t, pe_miss)
                pos_out.index_copy_(0, miss_dst_t, pos_miss)
            else:
                c_out, pe_out, pos_out, extra_blk_bytes = self._gather_cold_indices(sel, cached_blks=blk_cache)
        else:
            c_out, pe_out, pos_out, extra_blk_bytes = self._gather_cold_indices(sel, cached_blks=blk_cache)

        self._last_sel_cold_idx = sel
        verify_ms = (time.perf_counter() - t_v0) * 1000.0
        total_ms = (time.perf_counter() - t0) * 1000.0

        selected_payload_bytes = int(n_sel * (self._pcie_tok_int8_bytes + 4))
        selected_dtype_bytes = int(n_sel * (self.d_c + self.d_pe) * self.sink_c.element_size())
        n_miss_h2d = max(0, n_sel - n_gpu_reused)
        selected_h2d_bytes = int(n_miss_h2d * (self._pcie_tok_int8_bytes + 4)) if is_cuda_dev else 0
        # Honest PCIe H2D accounting: 0 on CPU; exact sum of box + candidate + non-cached selected H2D on CUDA!
        pcie_total = pcie_box_bytes + candidate_h2d_bytes + selected_h2d_bytes

        n_total_blocks = self._n_blocks if self.is_disk else self._ram_boxes_n
        prune_ratio = (
            1.0 - (float(n_cand_blocks) / float(max(1, n_total_blocks)))
            if n_total_blocks > 0
            else 0.0
        )
        self.last_query_stats = {
            "n_cold": n,
            "n_total_blocks": n_total_blocks,
            "n_cand_blocks": n_cand_blocks,
            "prune_ratio": prune_ratio,
            "n_cold_selected": n_sel,
            "nvme_box_bytes_read": box_bytes_read,
            "nvme_blk_bytes_read": blk_bytes_read + extra_blk_bytes,
            "selected_payload_bytes": selected_payload_bytes,
            "selected_dtype_bytes": selected_dtype_bytes,
            "candidate_h2d_bytes": candidate_h2d_bytes,
            "selected_h2d_bytes": selected_h2d_bytes,
            "pcie_kv_int8_bytes": selected_h2d_bytes,
            "pcie_kv_dtype_bytes": selected_dtype_bytes if is_cuda_dev else 0,
            "pcie_box_bytes": pcie_box_bytes,
            "pcie_verify_bytes": candidate_h2d_bytes,
            "pcie_total_h2d_bytes": pcie_total,
            "box_scan_ms": box_scan_ms,
            "blk_pread_ms": blk_pread_ms,
            "verify_ms": verify_ms,
            "total_query_ms": total_ms,
            "async_prefetch": 0,
            "async_prefetch_wait_ms": 0.0,
        }
        return _pack_ret(c_out, pe_out, pos_out, q_mask_t)

    @staticmethod
    def _pack_prefetch_cpu_tensor(
        arr_np: np.ndarray,
        dst_dtype: torch.dtype,
    ) -> torch.Tensor:
        """Pack a numpy array into a plain contiguous CPU tensor (STRICTLY ZERO CUDA calls on worker thread!)."""
        return torch.from_numpy(np.ascontiguousarray(arr_np)).to(dtype=dst_dtype).contiguous()

    @torch.no_grad()
    def _prefetch_cold_cpu(
        self,
        q_abs_np: np.ndarray,
        q_pe_np: np.ndarray,
        n_blocks_snap: int,
        tail_snap: Optional[tuple[Any, ...]],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int, dict[str, int | float]]:
        """Pure-CPU/NumPy + `os.pread` background cold retrieval (STRICTLY ZERO CUDA/autograd calls!).

        Reads ONLY immutable committed NVMe blocks `< n_blocks_snap` + copied `tail_snap`,
        executes Stage-1 `.box` exact UB/midpoint scan + Stage-2 candidate `.blk` parallel
        `pread` + float32 scoring + `[-1..+4]` span gather, and returns compact packed int8 +
        fp16-scale CPU tensors (matching sync PCIe traffic; GPU dequant runs on main thread!).
        """
        t0 = time.perf_counter()
        B = self.box_block_size
        nb = max(0, int(n_blocks_snap))
        has_tail = tail_snap is not None and int(tail_snap[0].shape[0]) > 0
        tail_n = int(tail_snap[0].shape[0]) if has_tail else 0
        n_disk_tok = nb * B
        n_cold_snap = n_disk_tok + tail_n
        is_cuda_dev = self.device.type == "cuda"

        if n_cold_snap == 0:
            empty_c = torch.empty((0, self.d_c), dtype=torch.int8, device="cpu")
            empty_pe = torch.empty((0, self.d_pe), dtype=torch.int8, device="cpu")
            empty_cs = torch.empty((0,), dtype=torch.float16, device="cpu")
            empty_ps = torch.empty((0,), dtype=torch.float16, device="cpu")
            empty_pos = torch.empty((0,), dtype=torch.int32, device="cpu")
            stats: dict[str, int | float] = {
                "n_cold": 0,
                "n_total_blocks": nb,
                "n_cand_blocks": 0,
                "prune_ratio": 0.0,
                "n_cold_selected": 0,
                "nvme_box_bytes_read": 0,
                "nvme_blk_bytes_read": 0,
                "selected_payload_bytes": 0,
                "selected_dtype_bytes": 0,
                "candidate_h2d_bytes": 0,
                "selected_h2d_bytes": 0,
                "pcie_kv_int8_bytes": 0,
                "pcie_kv_dtype_bytes": 0,
                "pcie_box_bytes": 0,
                "pcie_verify_bytes": 0,
                "pcie_total_h2d_bytes": 0,
                "box_scan_ms": 0.0,
                "blk_pread_ms": 0.0,
                "verify_ms": 0.0,
                "total_query_ms": 0.0,
                "async_prefetch": 1,
            }
            return empty_c, empty_pe, empty_cs, empty_ps, empty_pos, 0, stats

        kpq = self.k_per_query
        ttok = self.top_tokens
        elo = self.expand_lo
        ehi = self.expand_hi
        eff_fast_budget = min(ttok if ttok > 0 else kpq, self.max_l4_tokens)

        def _gather_indices_cpu(
            sel_idx: np.ndarray,
            cached_blks: Optional[dict[int, np.ndarray]] = None,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]:
            sel_arr = np.asarray(sel_idx, dtype=np.int32)
            if sel_arr.size == 0:
                return (
                    torch.empty((0, self.d_c), dtype=torch.int8, device="cpu"),
                    torch.empty((0, self.d_pe), dtype=torch.int8, device="cpu"),
                    torch.empty((0,), dtype=torch.float16, device="cpu"),
                    torch.empty((0,), dtype=torch.float16, device="cpu"),
                    torch.empty((0,), dtype=torch.int32, device="cpu"),
                    0,
                )
            extra_blk_bytes = 0
            disk_mask = sel_arr < n_disk_tok
            disk_idx = sel_arr[disk_mask]
            t_idx = sel_arr[~disk_mask] - n_disk_tok

            c_l: list[np.ndarray] = []
            pe_l: list[np.ndarray] = []
            cs_l: list[np.ndarray] = []
            ps_l: list[np.ndarray] = []
            p_l: list[np.ndarray] = []

            if disk_idx.size > 0:
                need_blks = np.unique(disk_idx // B).astype(np.int32)
                cache = {} if cached_blks is None else cached_blks
                miss = np.array([b for b in need_blks if int(b) not in cache], dtype=np.int32)
                if miss.size > 0:
                    fetched, extra_blk_bytes = self._read_blocks_disk(miss)
                    for i, b in enumerate(miss.tolist()):
                        cache[b] = fetched[i]

                blk_ids = disk_idx // B
                tok_offs = disk_idx % B
                md = int(disk_idx.size)
                cd = np.empty((md, self.d_c), dtype=np.int8)
                ped = np.empty((md, self.d_pe), dtype=np.int8)
                csd = np.empty((md,), dtype=np.float16)
                psd = np.empty((md,), dtype=np.float16)
                pd = np.empty((md,), dtype=np.int32)
                ptr = 0
                for b in need_blks.tolist():
                    rec = cache[b]
                    end = ptr
                    while end < md and int(blk_ids[end]) == b:
                        end += 1
                    offs = tok_offs[ptr:end]
                    cd[ptr:end] = rec["c"][offs]
                    ped[ptr:end] = rec["pe"][offs]
                    csd[ptr:end] = rec["cs"][offs]
                    psd[ptr:end] = rec["ps"][offs]
                    pd[ptr:end] = rec["pos"][offs]
                    ptr = end
                c_l.append(cd)
                pe_l.append(ped)
                cs_l.append(csd)
                ps_l.append(psd)
                p_l.append(pd)

            if t_idx.size > 0 and tail_snap is not None:
                tc, tpe, tcs, tps, tpos = tail_snap[:5]
                c_l.append(np.ascontiguousarray(tc[t_idx]))
                pe_l.append(np.ascontiguousarray(tpe[t_idx]))
                cs_l.append(np.ascontiguousarray(tcs[t_idx]))
                ps_l.append(np.ascontiguousarray(tps[t_idx]))
                p_l.append(np.ascontiguousarray(tpos[t_idx]))

            if len(c_l) == 1:
                c_i8, pe_i8, cs, ps, pos = c_l[0], pe_l[0], cs_l[0], ps_l[0], p_l[0]
            else:
                c_i8 = np.concatenate(c_l, axis=0)
                pe_i8 = np.concatenate(pe_l, axis=0)
                cs = np.concatenate(cs_l, axis=0)
                ps = np.concatenate(ps_l, axis=0)
                pos = np.concatenate(p_l, axis=0)

            c_cpu = self._pack_prefetch_cpu_tensor(c_i8, torch.int8)
            pe_cpu = self._pack_prefetch_cpu_tensor(pe_i8, torch.int8)
            cs_cpu = self._pack_prefetch_cpu_tensor(cs, torch.float16)
            ps_cpu = self._pack_prefetch_cpu_tensor(ps, torch.float16)
            pos_cpu = self._pack_prefetch_cpu_tensor(pos.astype(np.int32, copy=False), torch.int32)
            return c_cpu, pe_cpu, cs_cpu, ps_cpu, pos_cpu, extra_blk_bytes

        # Fast path when entire snapshotted cold archive fits under budget
        if n_cold_snap <= eff_fast_budget:
            c_cpu, pe_cpu, cs_cpu, ps_cpu, pos_cpu, blk_bytes = _gather_indices_cpu(np.arange(n_cold_snap, dtype=np.int32))
            dt_ms = (time.perf_counter() - t0) * 1000.0
            sel_payload_b = int(n_cold_snap * (self._pcie_tok_int8_bytes + 4))
            sel_dt_b = int(n_cold_snap * (self.d_c + self.d_pe) * self.sink_c.element_size())
            sel_h2d_b = sel_payload_b if is_cuda_dev else 0
            stats = {
                "n_cold": n_cold_snap,
                "n_total_blocks": nb,
                "n_cand_blocks": nb,
                "prune_ratio": 0.0,
                "n_cold_selected": n_cold_snap,
                "nvme_box_bytes_read": 0,
                "nvme_blk_bytes_read": blk_bytes,
                "selected_payload_bytes": sel_payload_b,
                "selected_dtype_bytes": sel_dt_b,
                "candidate_h2d_bytes": 0,
                "selected_h2d_bytes": sel_h2d_b,
                "pcie_kv_int8_bytes": sel_h2d_b,
                "pcie_kv_dtype_bytes": 0,
                "pcie_box_bytes": 0,
                "pcie_verify_bytes": 0,
                "pcie_total_h2d_bytes": sel_h2d_b,
                "box_scan_ms": 0.0,
                "blk_pread_ms": dt_ms,
                "verify_ms": 0.0,
                "total_query_ms": dt_ms,
                "async_prefetch": 1,
            }
            return c_cpu, pe_cpu, cs_cpu, ps_cpu, pos_cpu, n_cold_snap, stats

        qc = np.ascontiguousarray(q_abs_np, dtype=np.float32).reshape(-1, self.d_c)
        qp = np.ascontiguousarray(q_pe_np, dtype=np.float32).reshape(-1, self.d_pe)
        nq = int(qc.shape[0])

        box_bytes_read = 0
        blk_bytes_read = 0
        box_scan_ms = 0.0
        blk_pread_ms = 0.0
        n_cand_blocks = nb
        blk_cache: Optional[dict[int, np.ndarray]] = None

        c_parts: list[np.ndarray] = []
        pe_parts: list[np.ndarray] = []
        cs_parts: list[np.ndarray] = []
        ps_parts: list[np.ndarray] = []
        gidx_parts: list[np.ndarray] = []

        if nb > 0:
            # Stage 1: Two-stage Level-2 Super-Box + Level-1 Box-Bound pruning in pure CPU/Zig SIMD (zero CUDA calls!)
            top_b = max(self.box_top_blocks, 2 * kpq, (ttok + B - 1) // B * 2) if self.box_top_blocks > 0 else 0
            t_b0 = time.perf_counter()
            if top_b <= 0 or nb <= top_b:
                cand_blks = np.arange(nb, dtype=np.int32)
            else:
                k_ub = max(1, top_b // 2)
                k_mid = max(1, top_b - k_ub)
                xsz = self._disk_box_bytes
                chunk_blocks = 16384

                def _cap_cpu(ai: np.ndarray, av: np.ndarray, cap: int) -> np.ndarray:
                    c = np.unique(ai.reshape(-1)).astype(np.int32)
                    if cap > 0 and c.size > cap:
                        blk_best: dict[int, float] = {}
                        for b_id, sc in zip(ai.reshape(-1).tolist(), av.reshape(-1).tolist()):
                            if b_id not in blk_best or sc > blk_best[b_id]:
                                blk_best[b_id] = sc
                        ranked = sorted(blk_best.items(), key=lambda kv: kv[1], reverse=True)
                        c = np.sort(np.array([b for b, _ in ranked[:cap]], dtype=np.int32))
                    return c

                S = self.sbox_size
                n_sb = (nb // S) if (S > 1 and self._has_sbox_active()) else 0
                eff_max_sboxes = (
                    self.sbox_top_superboxes
                    if self.sbox_top_superboxes > 0
                    else max(128, 16 * max(1, nq), self.max_cand_blocks)
                )
                use_sbox = n_sb > eff_max_sboxes

                if use_sbox:
                    k_sb_u = max(18, k_ub)
                    k_sb_m = max(4, k_mid // 2)
                    sb_uv, sb_ui, sb_mv, sb_mi = [], [], [], []
                    for s0 in range(0, n_sb, chunk_blocks):
                        s1 = min(s0 + chunk_blocks, n_sb)
                        cnt = s1 - s0
                        raw_sb = self._pread_sbox_range(s0, cnt)
                        box_bytes_read += cnt * xsz
                        ub, mid = self._score_boxes_raw_cpu(qc, qp, raw_sb, cnt)
                        vu, iu = self._topk_2d_np(ub, k_sb_u, offset=s0)
                        vm, im = self._topk_2d_np(mid, k_sb_m, offset=s0)
                        sb_uv.append(vu)
                        sb_ui.append(iu)
                        sb_mv.append(vm)
                        sb_mi.append(im)
                    sb_nu, sb_iu = self._merge_topk_chunks_norm(sb_uv, sb_ui, k_sb_u)
                    sb_nm, sb_im = self._merge_topk_chunks_norm(sb_mv, sb_mi, k_sb_m)
                    sel_sb = self._rank_interleave_cap(
                        sb_iu, sb_nu, sb_im, sb_nm, eff_max_sboxes
                    )
                    l1_ids, l1_raw, l1_bytes = self._read_box_spans_disk(sel_sb, n_sb * S, nb)
                    box_bytes_read += l1_bytes
                    if l1_ids.size == 0:
                        cand_blks = np.empty((0,), dtype=np.int32)
                    else:
                        ub_l1, mid_l1 = self._score_boxes_raw_cpu(qc, qp, l1_raw, int(l1_ids.size))
                        vu, iu_loc = self._topk_2d_np(ub_l1, k_ub)
                        vm, im_loc = self._topk_2d_np(mid_l1, k_mid)
                        norm_u, idx_u = self._merge_topk_chunks_norm([vu], [l1_ids[iu_loc]], k_ub)
                        norm_m, idx_m = self._merge_topk_chunks_norm([vm], [l1_ids[im_loc]], k_mid)
                        cand_blks = _cap_cpu(
                            np.concatenate([idx_u, idx_m], axis=1),
                            np.concatenate([norm_u, norm_m], axis=1),
                            self.max_cand_blocks,
                        )
                else:
                    top_ub_v: list[np.ndarray] = []
                    top_ub_i: list[np.ndarray] = []
                    top_md_v: list[np.ndarray] = []
                    top_md_i: list[np.ndarray] = []
                    for b0 in range(0, nb, chunk_blocks):
                        b1 = min(b0 + chunk_blocks, nb)
                        cnt = b1 - b0
                        raw = self._pread_box_range(b0, cnt)
                        box_bytes_read += cnt * xsz
                        ub, mid = self._score_boxes_raw_cpu(qc, qp, raw, cnt)
                        vu, iu = self._topk_2d_np(ub, k_ub, offset=b0)
                        vm, im = self._topk_2d_np(mid, k_mid, offset=b0)
                        top_ub_v.append(vu)
                        top_ub_i.append(iu)
                        top_md_v.append(vm)
                        top_md_i.append(im)
                    norm_u, idx_u = self._merge_topk_chunks_norm(top_ub_v, top_ub_i, k_ub)
                    norm_m, idx_m = self._merge_topk_chunks_norm(top_md_v, top_md_i, k_mid)
                    cand_blks = _cap_cpu(
                        np.concatenate([idx_u, idx_m], axis=1),
                        np.concatenate([norm_u, norm_m], axis=1),
                        self.max_cand_blocks,
                    )

            box_scan_ms = (time.perf_counter() - t_b0) * 1000.0
            n_cand_blocks = int(cand_blks.size)

            t_r0 = time.perf_counter()
            blks_data, blk_bytes_read = self._read_blocks_disk(cand_blks)
            blk_pread_ms = (time.perf_counter() - t_r0) * 1000.0
            blk_cache = {int(b): blks_data[i] for i, b in enumerate(cand_blks.tolist())}

            if cand_blks.size > 0:
                c_parts.append(blks_data["c"].reshape(-1, self.d_c))
                pe_parts.append(blks_data["pe"].reshape(-1, self.d_pe))
                cs_parts.append(blks_data["cs"].reshape(-1))
                ps_parts.append(blks_data["ps"].reshape(-1))
                gidx_parts.append(
                    (cand_blks[:, None] * B + np.arange(B, dtype=np.int32)[None, :]).reshape(-1)
                )

        if has_tail and tail_snap is not None:
            tc, tpe, tcs, tps, _tpos = tail_snap[:5]
            c_parts.append(tc)
            pe_parts.append(tpe)
            cs_parts.append(tcs)
            ps_parts.append(tps)
            gidx_parts.append(np.arange(n_disk_tok, n_cold_snap, dtype=np.int32))

        if not c_parts:
            empty_c = torch.empty((0, self.d_c), dtype=torch.int8, device="cpu")
            empty_pe = torch.empty((0, self.d_pe), dtype=torch.int8, device="cpu")
            empty_cs = torch.empty((0,), dtype=torch.float16, device="cpu")
            empty_ps = torch.empty((0,), dtype=torch.float16, device="cpu")
            empty_pos = torch.empty((0,), dtype=torch.int32, device="cpu")
            dt_ms = (time.perf_counter() - t0) * 1000.0
            return empty_c, empty_pe, empty_cs, empty_ps, empty_pos, n_cold_snap, {
                "n_cold": n_cold_snap,
                "n_total_blocks": nb,
                "n_cand_blocks": n_cand_blocks,
                "prune_ratio": 1.0 - (float(n_cand_blocks) / float(max(1, nb))) if nb > 0 else 0.0,
                "n_cold_selected": 0,
                "nvme_box_bytes_read": box_bytes_read,
                "nvme_blk_bytes_read": blk_bytes_read,
                "selected_payload_bytes": 0,
                "selected_dtype_bytes": 0,
                "candidate_h2d_bytes": 0,
                "selected_h2d_bytes": 0,
                "pcie_kv_int8_bytes": 0,
                "pcie_kv_dtype_bytes": 0,
                "pcie_box_bytes": 0,
                "pcie_verify_bytes": 0,
                "pcie_total_h2d_bytes": 0,
                "box_scan_ms": box_scan_ms,
                "blk_pread_ms": blk_pread_ms,
                "verify_ms": 0.0,
                "total_query_ms": dt_ms,
                "async_prefetch": 1,
            }

        c_cand = c_parts[0] if len(c_parts) == 1 else np.concatenate(c_parts, axis=0)
        pe_cand = pe_parts[0] if len(pe_parts) == 1 else np.concatenate(pe_parts, axis=0)
        cs_cand = cs_parts[0] if len(cs_parts) == 1 else np.concatenate(cs_parts, axis=0)
        ps_cand = ps_parts[0] if len(ps_parts) == 1 else np.concatenate(ps_parts, axis=0)
        gidx_cand = gidx_parts[0] if len(gidx_parts) == 1 else np.concatenate(gidx_parts, axis=0)

        # Stage 2: Exact absorbed-MLA int8 scoring in pure NumPy float32
        t_v0 = time.perf_counter()
        nc = int(c_cand.shape[0])
        chunk_toks = 16384
        top_vals: list[np.ndarray] = []
        top_idxs: list[np.ndarray] = []
        for s0 in range(0, nc, chunk_toks):
            s1 = min(s0 + chunk_toks, nc)
            cnt = s1 - s0
            c_blk = c_cand[s0:s1].astype(np.float32)
            pe_blk = pe_cand[s0:s1].astype(np.float32)
            cs_blk = cs_cand[s0:s1].astype(np.float32)
            ps_blk = ps_cand[s0:s1].astype(np.float32)

            lg = (qc @ c_blk.T) * cs_blk[None, :] + (qp @ pe_blk.T) * ps_blk[None, :]
            k_c = min(kpq, cnt)
            if k_c <= 0:
                top_vals.append(np.empty((nq, 0), dtype=np.float32))
                top_idxs.append(np.empty((nq, 0), dtype=np.int32))
            elif k_c >= cnt:
                top_vals.append(lg)
                top_idxs.append(np.broadcast_to(gidx_cand[s0:s1][None, :], lg.shape))
            else:
                part = np.argpartition(-lg, k_c - 1, axis=1)[:, :k_c]
                top_vals.append(np.take_along_axis(lg, part, axis=1))
                top_idxs.append(gidx_cand[part.astype(np.int32) + s0])

        if not top_vals:
            best_v = np.empty((0, 0), dtype=np.float32)
            best_i = np.empty((0, 0), dtype=np.int32)
        elif len(top_vals) == 1:
            best_v, best_i = top_vals[0], top_idxs[0]
        else:
            all_v = np.concatenate(top_vals, axis=1)
            all_i = np.concatenate(top_idxs, axis=1)
            k_f = min(kpq, all_v.shape[1])
            if k_f <= 0:
                best_v = np.empty((nq, 0), dtype=np.float32)
                best_i = np.empty((nq, 0), dtype=np.int32)
            elif k_f >= all_v.shape[1]:
                best_v, best_i = all_v, all_i
            else:
                part = np.argpartition(-all_v, k_f - 1, axis=1)[:, :k_f]
                best_v = np.take_along_axis(all_v, part, axis=1)
                best_i = np.take_along_axis(all_i, part, axis=1)

        if best_v.size == 0 or not np.any(np.isfinite(best_v)):
            sel = np.empty((0,), dtype=np.int32)
        else:
            finite_mask = np.isfinite(best_v)
            row_max = np.where(finite_mask, best_v, -np.inf).max(axis=1, keepdims=True)
            norm_v = best_v - row_max
            hit_best: dict[int, float] = {}
            for idx_val, sc_val, is_fin in zip(
                best_i.reshape(-1).tolist(),
                norm_v.reshape(-1).tolist(),
                finite_mask.reshape(-1).tolist(),
            ):
                if not is_fin:
                    continue
                if idx_val not in hit_best or sc_val > hit_best[idx_val]:
                    hit_best[idx_val] = sc_val
            if not hit_best:
                sel = np.empty((0,), dtype=np.int32)
            else:
                span_len = max(1, ehi - elo + 1) if (elo < 0 or ehi > 0) else 1
                max_seeds = max(1, self.max_l4_tokens // span_len)
                if ttok > 0:
                    max_seeds = min(max_seeds, ttok)
                if len(hit_best) > max_seeds:
                    ranked_hits = sorted(hit_best.items(), key=lambda kv: kv[1], reverse=True)
                    seed_hits = np.array([idx for idx, _ in ranked_hits[:max_seeds]], dtype=np.int32)
                else:
                    seed_hits = np.array(list(hit_best.keys()), dtype=np.int32)

                if elo < 0 or ehi > 0:
                    offsets = np.arange(elo, ehi + 1, dtype=np.int32)[None, :]
                    expanded = np.clip(seed_hits[:, None] + offsets, 0, n_cold_snap - 1).reshape(-1)
                else:
                    expanded = seed_hits
                sel = np.unique(expanded).astype(np.int32)
                if sel.size > self.max_l4_tokens:
                    sel = sel[: self.max_l4_tokens]

        c_cpu, pe_cpu, cs_cpu, ps_cpu, pos_cpu, extra_blk_bytes = _gather_indices_cpu(sel, cached_blks=blk_cache)
        verify_ms = (time.perf_counter() - t_v0) * 1000.0
        total_ms = (time.perf_counter() - t0) * 1000.0

        n_sel = int(sel.size)
        selected_payload_bytes = int(n_sel * (self._pcie_tok_int8_bytes + 4))
        selected_dtype_bytes = int(n_sel * (self.d_c + self.d_pe) * self.sink_c.element_size())
        selected_h2d_bytes = selected_payload_bytes if is_cuda_dev else 0
        prune_ratio = 1.0 - (float(n_cand_blocks) / float(max(1, nb))) if nb > 0 else 0.0
        stats = {
            "n_cold": n_cold_snap,
            "n_total_blocks": nb,
            "n_cand_blocks": n_cand_blocks,
            "prune_ratio": prune_ratio,
            "n_cold_selected": n_sel,
            "nvme_box_bytes_read": box_bytes_read,
            "nvme_blk_bytes_read": blk_bytes_read + extra_blk_bytes,
            "selected_payload_bytes": selected_payload_bytes,
            "selected_dtype_bytes": selected_dtype_bytes,
            "candidate_h2d_bytes": 0,
            "selected_h2d_bytes": selected_h2d_bytes,
            "pcie_kv_int8_bytes": selected_h2d_bytes,
            "pcie_kv_dtype_bytes": 0,
            "pcie_box_bytes": 0,
            "pcie_verify_bytes": 0,
            "pcie_total_h2d_bytes": selected_h2d_bytes,
            "box_scan_ms": box_scan_ms,
            "blk_pread_ms": blk_pread_ms,
            "verify_ms": verify_ms,
            "total_query_ms": total_ms,
            "async_prefetch": 1,
        }
        return c_cpu, pe_cpu, cs_cpu, ps_cpu, pos_cpu, n_cold_snap, stats

    def _submit_prefetch(
        self,
        q_nope_abs: torch.Tensor | Callable[[], torch.Tensor],
        q_pe: torch.Tensor,
    ) -> None:
        """Snapshot committed cold state and submit a 1-step-ahead background NVMe prefetch."""
        if self._pending_prefetch is not None or self._n_cold <= 0:
            return
        q_abs = q_nope_abs() if callable(q_nope_abs) else q_nope_abs
        qc_2, qp_2, _n_heads, L_q = _flatten_queries_by_pos(q_abs, q_pe, self.d_c, self.d_pe)
        if L_q != 1:
            return
        q_abs_np = np.array(qc_2.detach().to(device="cpu", dtype=torch.float32).numpy(), copy=True)
        q_pe_np = np.array(qp_2.detach().to(device="cpu", dtype=torch.float32).numpy(), copy=True)

        if self.is_disk:
            n_blocks_snap = int(self._n_blocks)
            if self._tail_n > 0:
                tn = int(self._tail_n)
                tail_snap: Optional[tuple[Any, ...]] = (
                    np.array(self._tail_c[:tn], copy=True),
                    np.array(self._tail_pe[:tn], copy=True),
                    np.array(self._tail_cs[:tn], copy=True),
                    np.array(self._tail_ps[:tn], copy=True),
                    np.array(self._tail_pos[:tn], copy=True),
                )
            else:
                tail_snap = None
        else:
            n_blocks_snap = 0
            n_snap = int(self._n_cold)
            # Keep strong references to backing tensors so RAM cap growth never frees views mid-read
            tail_snap = (
                self._ram_c[:n_snap],
                self._ram_pe[:n_snap],
                self._ram_cs[:n_snap],
                self._ram_ps[:n_snap],
                self._ram_pos[:n_snap],
                (self._ram_c_t, self._ram_pe_t, self._ram_cs_t, self._ram_ps_t, self._ram_pos_t),
            )

        pool = _get_async_prefetch_pool()
        self._async_prefetch_submits += 1
        self._pending_prefetch = pool.submit(
            self._prefetch_cold_cpu,
            q_abs_np,
            q_pe_np,
            n_blocks_snap,
            tail_snap,
        )

    @torch.no_grad()
    def fetch_active_latents(
        self,
        q_nope_abs: torch.Tensor | Callable[[], torch.Tensor],
        q_pe: torch.Tensor,
        c_cur: Optional[torch.Tensor] = None,
        pe_cur: Optional[torch.Tensor] = None,
        *,
        query_l4: bool = True,
        return_positions: bool = False,
        return_mask: bool = False,
        key_padding_mask: Optional[torch.Tensor] = None,
    ) -> tuple[Any, ...]:
        """Assemble strictly disjoint active latents `[L0_sink, L4_retrieved, L1_hot, cur]`.

        `c_cur`/`pe_cur` (current incoming chunk at `[offset, offset + L)`) are placed at
        the end so standard `"causal"` masking masks only future tokens inside `cur` while
        attending freely to all past `L0`, `L4`, and `L1_hot` tokens.

        When `L_q > 1` and cold `L4` tokens are retrieved, attaches a per-query boolean
        mask `K_c._hkv_per_query_mask` of shape `(L_q, T)` (honored automatically by
        `torch_mla_absorbed_attention`) so query `i` ONLY attends to its own selected
        cold candidates.
        """
        c_parts: list[torch.Tensor] = []
        pe_parts: list[torch.Tensor] = []
        pos_parts: list[torch.Tensor] = []

        # 1. L0 sinks
        n_l0 = 0
        if self.n_sink > 0:
            n_l0 = self.n_sink
            c_parts.append(self.sink_c[: self.n_sink])
            pe_parts.append(self.sink_pe[: self.n_sink])
            if return_positions:
                pos_parts.append(self.sink_pos[: self.n_sink])

        # 2. L4 cold retrieval (strictly disjoint from L0 and L1_hot!)
        L_q = int(q_pe.shape[-2]) if q_pe.ndim >= 3 else 1
        n_l4 = 0
        l4_q_mask: Optional[torch.Tensor] = None
        if L_q > 1 or key_padding_mask is not None or not query_l4:
            self._drain_prefetch()

        if query_l4 and self._n_cold > 0:
            q_abs_eval: Optional[torch.Tensor] = None
            if (
                L_q == 1
                and key_padding_mask is None
                and self._dec_c is not None
                and self._dec_age < self.refresh_interval
            ):
                self._dec_age += 1
                self._dec_res_fresh = False
                c_l4, pe_l4, pos_l4 = self._dec_c, self._dec_pe, self._dec_pos
            else:
                self._dec_res_fresh = True
                is_first_warm = self._dec_c is None
                consumed_prefetch = False
                if (
                    L_q == 1
                    and key_padding_mask is None
                    and not is_first_warm
                    and (self._pending_prefetch is not None or self._settled_prefetch is not None)
                ):
                    if self._settled_prefetch is not None:
                        c_i8_cpu, pe_i8_cpu, cs_cpu, ps_cpu, pos_cpu, _n_cold_snap, pref_stats = self._settled_prefetch
                        self._settled_prefetch = None
                        wait_ms = 0.0
                    else:
                        fut = self._pending_prefetch
                        assert fut is not None
                        t_wait0 = time.perf_counter()
                        try:
                            c_i8_cpu, pe_i8_cpu, cs_cpu, ps_cpu, pos_cpu, _n_cold_snap, pref_stats = fut.result()
                        finally:
                            if self._pending_prefetch is fut:
                                self._pending_prefetch = None
                        wait_ms = (time.perf_counter() - t_wait0) * 1000.0
                    self._async_prefetch_wait_ms += wait_ms
                    self._async_prefetch_last_wait_ms = wait_ms
                    self._async_prefetch_hits += 1
                    self._refresh_count += 1
                    # Transfer compact int8 + fp16 scales via reusable pinned staging (zero per-refresh cudaHostAlloc churn!)
                    c_t, pe_t, cs_t, ps_t, pos_l4 = self._stage_int8_to_device(
                        c_i8_cpu, pe_i8_cpu, cs_cpu, ps_cpu, pos_cpu
                    )
                    assert pos_l4 is not None
                    c_l4 = (c_t.to(torch.float32) * cs_t[:, None]).to(self.dtype)
                    pe_l4 = (pe_t.to(torch.float32) * ps_t[:, None]).to(self.dtype)
                    # Stitch any newly evicted cold tokens [n_cold_snap, self._n_cold) (typically 1 RAM-tail token, 0 NVMe I/O)
                    if self._n_cold > _n_cold_snap:
                        new_idx = np.arange(_n_cold_snap, self._n_cold, dtype=np.int32)
                        c_new, pe_new, pos_new, _ = self._gather_cold_indices(new_idx)
                        c_l4 = torch.cat([c_l4, c_new], dim=0) if c_l4.shape[0] > 0 else c_new
                        pe_l4 = torch.cat([pe_l4, pe_new], dim=0) if pe_l4.shape[0] > 0 else pe_new
                        pos_l4 = torch.cat([pos_l4, pos_new], dim=0) if pos_l4.shape[0] > 0 else pos_new
                    self._last_sel_cold_idx = (pos_l4.detach().to(device="cpu", dtype=torch.int32).numpy() - self.sink)
                    pref_stats_copy = dict(pref_stats)
                    pref_stats_copy["async_prefetch_wait_ms"] = wait_ms
                    pref_stats_copy["n_cold"] = self._n_cold
                    pref_stats_copy["n_cold_selected"] = int(c_l4.shape[0])
                    self.last_query_stats = pref_stats_copy
                    l4_q_mask = None
                    consumed_prefetch = True
                else:
                    if self._pending_prefetch is not None:
                        self._drain_prefetch()
                    q_abs_eval = q_nope_abs() if callable(q_nope_abs) else q_nope_abs
                    c_l4, pe_l4, pos_l4, l4_q_mask = self.query_cold(
                        q_abs_eval,
                        q_pe,
                        return_positions=True,
                        return_query_mask=True,
                        key_padding_mask=key_padding_mask,
                    )
                    self._refresh_count += 1
                    self._sync_refresh_count += 1

                if L_q == 1 and self.refresh_interval > 1 and key_padding_mask is None:
                    self._dec_c = c_l4
                    self._dec_pe = pe_l4
                    self._dec_pos = pos_l4
                    if is_first_warm and not consumed_prefetch and self.refresh_phase > 0:
                        self._dec_age = 1 + (
                            (self.refresh_interval - self.refresh_phase) % self.refresh_interval
                        )
                    else:
                        self._dec_age = 1
                else:
                    self._dec_c = None
                    self._dec_pe = None
                    self._dec_pos = None
                    self._dec_age = 0

            # Submit 1-step-ahead background NVMe prefetch right before returning on L == 1
            if (
                L_q == 1
                and key_padding_mask is None
                and self.async_prefetch
                and self.refresh_interval > 1
                and self._dec_c is not None
                and self._dec_age >= self.refresh_interval
                and self._pending_prefetch is None
                and self._n_cold > 0
            ):
                self._submit_prefetch(q_abs_eval if q_abs_eval is not None else q_nope_abs, q_pe)

            if c_l4 is not None and int(c_l4.shape[0]) > 0:
                n_l4 = int(c_l4.shape[0])
                c_parts.append(c_l4)
                pe_parts.append(pe_l4)
                if return_positions and pos_l4 is not None:
                    pos_parts.append(pos_l4)
        elif L_q > 1:
            # Invalidate decode working set whenever a multi-token chunk arrives
            self._dec_c = None
            self._dec_pe = None
            self._dec_pos = None
            self._dec_age = 0
            self._dec_res_c = None
            self._dec_res_pe = None
            self._dec_res_log_z = None
            self._dec_res_log_neff = None
            self._dec_res_fresh = False

        # 3. L1_hot chronological ring
        if self.hot_len > 0:
            hc, hpe, hpos = self._get_hot_chronological()
            c_parts.append(hc)
            pe_parts.append(hpe)
            if return_positions:
                pos_parts.append(hpos)

        # 4. Current incoming chunk (placed last for exact causal masking)
        if c_cur is not None and pe_cur is not None:
            cc = _normalize_2d_latent(c_cur, self.d_c).to(device=self.device, dtype=self.dtype)
            pc = _normalize_2d_latent(pe_cur, self.d_pe).to(device=self.device, dtype=self.dtype)
            if int(cc.shape[0]) > 0:
                c_parts.append(cc)
                pe_parts.append(pc)
                if return_positions:
                    cur_pos = torch.arange(
                        self.offset, self.offset + int(cc.shape[0]), device=self.device, dtype=torch.int32
                    )
                    pos_parts.append(cur_pos)

        if not c_parts:
            empty_c = torch.empty((0, self.d_c), device=self.device, dtype=self.dtype)
            empty_pe = torch.empty((0, self.d_pe), device=self.device, dtype=self.dtype)
            ret: list[Any] = [empty_c, empty_pe]
            if return_positions:
                ret.append(torch.empty((0,), device=self.device, dtype=torch.int32))
            if return_mask:
                ret.append(None)
            return tuple(ret)

        K_c = c_parts[0] if len(c_parts) == 1 else torch.cat(c_parts, dim=0)
        K_pe = pe_parts[0] if len(pe_parts) == 1 else torch.cat(pe_parts, dim=0)

        active_pq_mask: Optional[torch.Tensor] = None
        if L_q > 1 and n_l4 > 0 and l4_q_mask is not None:
            T_tot = int(K_c.shape[0])
            active_pq_mask = torch.ones((L_q, T_tot), device=self.device, dtype=torch.bool)
            active_pq_mask[:, n_l0 : n_l0 + n_l4] = l4_q_mask.to(device=self.device)
            K_c._hkv_per_query_mask = active_pq_mask

        ret_list: list[Any] = [K_c, K_pe]
        if return_positions:
            K_pos = pos_parts[0] if len(pos_parts) == 1 else torch.cat(pos_parts, dim=0)
            ret_list.append(K_pos)
        if return_mask:
            ret_list.append(active_pq_mask)
        return tuple(ret_list)

    @torch.no_grad()
    def compute_pruned_latent_residual(
        self,
        q_nope_abs: torch.Tensor,  # (B, H, 1, d_c) or (H, 1, d_c) or (H, d_c)
        q_pe: torch.Tensor,        # (B, H, 1, d_pe) or (H, 1, d_pe) or (H, d_pe)
        scale: float,
        fetched_cold_idx: Optional[np.ndarray] = None,
        *,
        chunk_blocks: int = 16384,
    ) -> Optional[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
        """Compute Zero-Drop Latent Moment Residual `(c_res, pe_res, log_z_res, log_n_eff)` from pruned cold blocks.

        Uses 0 B extra storage in absorbed MLA: every pruned block's latent midpoint
        `0.5 * (c_min + c_max) * c_scale` and rotary midpoint `0.5 * (pe_min + pe_max) * pe_scale`
        already reside in `.mla.box` (or RAM cold blocks). Excludes any block containing at least
        one fetched token (zero double-counting and zero outlier-midpoint pull).
        """
        B = self.box_block_size
        nb = self._n_blocks if self.is_disk else (self._n_cold // B)
        if nb <= 0:
            return None

        sel = self._last_sel_cold_idx if fetched_cold_idx is None else fetched_cold_idx
        is_fetched_blk = np.zeros((nb,), dtype=bool)
        if sel is not None and sel.size > 0:
            b_hit = sel // B
            b_hit = b_hit[(b_hit >= 0) & (b_hit < nb)]
            if b_hit.size > 0:
                is_fetched_blk[b_hit] = True
        n_pruned_blks = int((~is_fetched_blk).sum())
        if n_pruned_blks <= 0:
            return None

        qc = q_nope_abs.detach().to(device="cpu", dtype=torch.float32).numpy().reshape(-1, self.d_c)
        qp = q_pe.detach().to(device="cpu", dtype=torch.float32).numpy().reshape(-1, self.d_pe)
        H = int(qc.shape[0])
        sc = float(scale)

        m_run = np.full((H,), -np.inf, dtype=np.float64)
        z_run = np.zeros((H,), dtype=np.float64)
        num_c = np.zeros((H, self.d_c), dtype=np.float64)
        num_pe = np.zeros((H, self.d_pe), dtype=np.float64)

        def _accum_chunk(c_mid_f32: np.ndarray, pe_mid_f32: np.ndarray) -> None:
            nonlocal m_run, z_run, num_c, num_pe
            if c_mid_f32.shape[0] == 0:
                return
            s_mat = (qc @ c_mid_f32.T + qp @ pe_mid_f32.T).astype(np.float64) * sc
            m_c = s_mat.max(axis=1)
            m_new = np.maximum(m_run, m_c)
            alpha = np.where(np.isfinite(m_run), np.exp(np.clip(m_run - m_new, -700.0, 0.0)), 0.0)
            w = float(B) * np.exp(np.clip(s_mat - m_new[:, None], -700.0, 0.0))
            z_run = z_run * alpha + w.sum(axis=1)
            num_c = num_c * alpha[:, None] + w @ c_mid_f32.astype(np.float64)
            num_pe = num_pe * alpha[:, None] + w @ pe_mid_f32.astype(np.float64)
            m_run = m_new

        if self.is_disk:
            if (
                self.box_index_mode == "ram"
                and self._res_index_kind == "box"
                and self._res_ram_buf is not None
                and self._res_index_count >= nb
            ):
                bx_all = np.frombuffer(self._res_ram_buf, dtype=self._box_dtype, count=nb)
                keep = ~is_fetched_blk
                if np.any(keep):
                    bx = bx_all[keep]
                    c_mid = 0.5 * (bx["c_min"].astype(np.float32) + bx["c_max"].astype(np.float32)) * bx["c_scale"].astype(np.float32)[:, None]
                    pe_mid = 0.5 * (bx["pe_min"].astype(np.float32) + bx["pe_max"].astype(np.float32)) * bx["pe_scale"].astype(np.float32)[:, None]
                    _accum_chunk(c_mid, pe_mid)
            else:
                for b0 in range(0, nb, chunk_blocks):
                    b1 = min(b0 + chunk_blocks, nb)
                    keep = ~is_fetched_blk[b0:b1]
                    if not np.any(keep):
                        continue
                    raw = self._pread_box_range(b0, b1 - b0)
                    bx = np.frombuffer(raw, dtype=self._box_dtype, count=b1 - b0)[keep]
                    c_mid = 0.5 * (bx["c_min"].astype(np.float32) + bx["c_max"].astype(np.float32)) * bx["c_scale"].astype(np.float32)[:, None]
                    pe_mid = 0.5 * (bx["pe_min"].astype(np.float32) + bx["pe_max"].astype(np.float32)) * bx["pe_scale"].astype(np.float32)[:, None]
                    _accum_chunk(c_mid, pe_mid)
        else:
            for b0 in range(0, nb, 2048):
                b1 = min(b0 + 2048, nb)
                keep = ~is_fetched_blk[b0:b1]
                if not np.any(keep):
                    continue
                cnt = b1 - b0
                t0, t1 = b0 * B, b1 * B
                cf = self._ram_c[t0:t1].astype(np.float32) * self._ram_cs[t0:t1].astype(np.float32)[:, None]
                pf = self._ram_pe[t0:t1].astype(np.float32) * self._ram_ps[t0:t1].astype(np.float32)[:, None]
                c_mid = cf.reshape(cnt, B, self.d_c)[keep].mean(axis=1)
                pe_mid = pf.reshape(cnt, B, self.d_pe)[keep].mean(axis=1)
                _accum_chunk(c_mid, pe_mid)

        valid = z_run > 0.0
        if not np.any(valid):
            return None
        safe_z = np.where(valid, z_run, 1.0)
        c_res_np = np.where(valid[:, None], num_c / safe_z[:, None], 0.0).astype(np.float32)
        pe_res_np = np.where(valid[:, None], num_pe / safe_z[:, None], 0.0).astype(np.float32)
        log_z_np = np.where(valid, m_run + np.log(safe_z), -np.inf).astype(np.float32)

        # RoPE-invariant content-only Gibbs calibration (v0.8.0): anchors log_neff against
        # q_abs . c_res at t0 so intermediate decode steps (ri > 1) recalibrate smoothly without
        # rotary phase oscillation from a fixed pe_res centroid.
        s_c0 = np.sum(qc.astype(np.float64) * c_res_np.astype(np.float64), axis=-1) * sc
        log_neff_np = np.where(valid, log_z_np.astype(np.float64) - s_c0, -np.inf).astype(np.float32)
        return (
            torch.from_numpy(c_res_np).to(device=self.device, dtype=torch.float32),
            torch.from_numpy(pe_res_np).to(device=self.device, dtype=torch.float32),
            torch.from_numpy(log_z_np).to(device=self.device, dtype=torch.float32),
            torch.from_numpy(log_neff_np).to(device=self.device, dtype=torch.float32),
        )

    @torch.no_grad()
    def get_active_latent_residual(
        self,
        q_nope_abs: torch.Tensor,
        q_pe: torch.Tensor,
        scale: float,
    ) -> Optional[tuple[torch.Tensor, torch.Tensor]]:
        """Return `(c_res, log_z_res)` for the current `L == 1` step (exact on refresh, RoPE-invariant Gibbs between refreshes)."""
        if not self.value_residual or self._n_cold <= 0:
            return None
        if self._dec_res_fresh or self._dec_res_c is None:
            res = self.compute_pruned_latent_residual(q_nope_abs, q_pe, scale=scale)
            if res is None:
                self._dec_res_c = None
                self._dec_res_pe = None
                self._dec_res_log_z = None
                self._dec_res_log_neff = None
                self._dec_res_fresh = False
                return None
            c_res, pe_res, log_z, log_neff = res
            if self.refresh_interval > 1:
                self._dec_res_c = c_res
                self._dec_res_pe = pe_res
                self._dec_res_log_z = log_z
                self._dec_res_log_neff = log_neff
            self._dec_res_fresh = False
            return c_res, log_z

        if self._dec_res_c is None or self._dec_res_log_neff is None:
            return None
        qc = q_nope_abs.detach().to(device=self.device, dtype=torch.float32).reshape(-1, self.d_c)
        s_t = torch.sum(qc * self._dec_res_c, dim=-1) * float(scale)
        log_z_t = self._dec_res_log_neff + s_t
        return self._dec_res_c, log_z_t

    def all_tier_positions(self) -> dict[str, set[int]]:
        """Inspect exact position sets across `L0`, `L1_hot`, and `L4` (for testing disjointness)."""
        l0 = set(self.sink_pos[: self.n_sink].cpu().tolist()) if self.n_sink > 0 else set()
        if self.hot_len > 0:
            _, _, hpos = self._get_hot_chronological()
            l1 = set(hpos.cpu().tolist())
        else:
            l1 = set()
        l4: set[int] = set()
        if self._n_cold > 0:
            if not self.is_disk:
                l4.update(self._ram_pos[: self._n_cold].tolist())
            else:
                if self._n_blocks > 0:
                    blks, _ = self._read_blocks_disk(np.arange(self._n_blocks, dtype=np.int32))
                    l4.update(blks["pos"].reshape(-1).tolist())
                if self._tail_n > 0:
                    l4.update(self._tail_pos[: self._tail_n].tolist())
        return {"L0": l0, "L1_hot": l1, "L4": l4}

    # ------------------------------------------------------------------
    # Persistent NVMe Session Save & Cold Resume
    # ------------------------------------------------------------------

    def _can_export_inplace(
        self,
        session_dir: Path,
        *,
        file_stem: Optional[str] = None,
        expected_layer_idx: Optional[int] = None,
    ) -> bool:
        if not self.is_disk or self._spill_unlink_on_close:
            return False
        if self._dio_by_fd:
            self.flush()
        has_delta = self._base_readonly and self._delta_blk_fd >= 0 and self._n_blocks > self._base_n_blocks
        if has_delta:
            return False
        if self._blk_file is None or self._box_file is None:
            return False
        if not self._blk_file.exists() or not self._box_file.exists():
            return False
        if self._blk_file.resolve().parent != Path(session_dir).resolve():
            return False
        if file_stem is not None:
            if self._blk_file.name != f"{file_stem}.mla.blk" or self._box_file.name != f"{file_stem}.mla.box":
                return False
        if expected_layer_idx is not None and self._layer_cipher is not None:
            if self._layer_cipher.layer_idx != int(expected_layer_idx):
                return False
        # Disallow in-place export if file holds retracted blocks past current self._n_blocks
        exp_blk = self._n_blocks * self._disk_blk_bytes
        exp_box = self._n_blocks * self._disk_box_bytes
        try:
            if self._blk_file.stat().st_size != exp_blk or self._box_file.stat().st_size != exp_box:
                return False
            if self._has_sbox_active():
                if self._sbox_file is None or not self._sbox_file.exists():
                    return False
                if file_stem is not None and self._sbox_file.name != f"{file_stem}.mla.sbox":
                    return False
                if self._sbox_file.stat().st_size != self._n_sboxes * self._disk_box_bytes:
                    return False
        except OSError:
            return False
        return True

    def _export_layer_state(
        self,
        session_dir: Path,
        file_stem: str,
        *,
        dst_layer_cipher: Optional[Any] = None,
        force_reencrypt: bool = False,
        rel_prefix: Optional[str] = None,
    ) -> tuple[dict[str, Any], dict[str, torch.Tensor]]:
        """Persist this layer's `.blk`/`.box`/`.sbox` inside `session_dir` (or `session_dir/rel_prefix`)."""
        self._wait_prefetch_preserve()
        self._drain_bg_flush()
        if self.encrypt_l4 and dst_layer_cipher is None:
            raise ValueError("Refusing to export an encrypted L4 layer to plaintext.")
        session_dir = Path(session_dir)
        out_dir = (session_dir / rel_prefix) if rel_prefix else session_dir
        out_dir.mkdir(parents=True, exist_ok=True)
        B = self.box_block_size
        S = self.sbox_size
        emit_sbox = (S > 1) and ((not self.is_disk) or self._has_sbox_active())

        blk_name = f"{rel_prefix}/{file_stem}.mla.blk" if rel_prefix else f"{file_stem}.mla.blk"
        box_name = f"{rel_prefix}/{file_stem}.mla.box" if rel_prefix else f"{file_stem}.mla.box"
        sbox_name: Optional[str] = (
            (f"{rel_prefix}/{file_stem}.mla.sbox" if rel_prefix else f"{file_stem}.mla.sbox")
            if emit_sbox
            else None
        )
        blk_dst = session_dir / blk_name
        box_dst = session_dir / box_name
        sbox_dst = (session_dir / sbox_name) if sbox_name is not None else None

        tail_c_np = np.empty((0, self.d_c), dtype=np.int8)
        tail_pe_np = np.empty((0, self.d_pe), dtype=np.int8)
        tail_cs_np = np.empty((0,), dtype=np.float16)
        tail_ps_np = np.empty((0,), dtype=np.float16)
        tail_pos_np = np.empty((0,), dtype=np.int32)

        in_place_ok = (
            (rel_prefix is None)
            and self._can_export_inplace(
                session_dir,
                file_stem=file_stem,
                expected_layer_idx=dst_layer_cipher.layer_idx if dst_layer_cipher is not None else None,
            )
            and not force_reencrypt
            and (
                (dst_layer_cipher is None and not self.encrypt_l4)
                or (dst_layer_cipher is self._layer_cipher and self.encrypt_l4)
            )
        )

        n_sboxes = 0
        if self.is_disk:
            self.flush()
            has_delta = self._base_readonly and self._delta_blk_fd >= 0 and self._n_blocks > self._base_n_blocks
            n_sboxes = self._n_sboxes if emit_sbox else 0
            if in_place_ok:
                # Zero-copy persistence: keep existing NVMe files in place and freeze them READ-ONLY
                # so future appends/truncates on this live handle cannot mutate or corrupt the saved snapshot!
                self._unlink_on_close = False
                blk_name = self._blk_file.name
                box_name = self._box_file.name
                if emit_sbox and self._sbox_file is not None:
                    sbox_name = self._sbox_file.name
                if not self._base_readonly:
                    allow_o_direct = self._should_use_direct_io(self._blk_file.parent)
                    if self._blk_fd >= 0:
                        self._close_layer_fd(self._blk_fd, sync=False)
                        self._blk_fd = self._open_layer_fd(
                            self._blk_file,
                            readonly=True,
                            truncate=False,
                            drop_cache=True,
                            allow_o_direct=allow_o_direct,
                        )
                    if self._box_fd >= 0:
                        self._close_layer_fd(self._box_fd, sync=False)
                        self._box_fd = self._open_layer_fd(
                            self._box_file,
                            readonly=True,
                            truncate=False,
                            drop_cache=self.evict_box_page_cache,
                            allow_o_direct=allow_o_direct,
                        )
                    if self._sbox_fd >= 0 and self._sbox_file is not None:
                        self._close_layer_fd(self._sbox_fd, sync=False)
                        self._sbox_fd = self._open_layer_fd(
                            self._sbox_file,
                            readonly=True,
                            truncate=False,
                            drop_cache=self.evict_box_page_cache,
                            allow_o_direct=allow_o_direct,
                        )
                    self._base_readonly = True
                    self._base_n_blocks = self._n_blocks
                    self._base_n_sboxes = self._n_sboxes
            elif dst_layer_cipher is not None:
                # Crash-safe chunked re-encryption (handles delta overlays, re-salting, and plaintext->encrypted)
                _ensure_nofile(4096)
                dst_blk_sz = dst_layer_cipher.disk_record_bytes(self._blk_bytes)
                dst_box_sz = dst_layer_cipher.disk_record_bytes(self._box_bytes)
                tmp_blk = blk_dst.with_name(f".{blk_dst.name}.tmp.{os.getpid()}.{uuid.uuid4().hex[:8]}")
                tmp_box = box_dst.with_name(f".{box_dst.name}.tmp.{os.getpid()}.{uuid.uuid4().hex[:8]}")
                tmp_sbox = (
                    sbox_dst.with_name(f".{sbox_dst.name}.tmp.{os.getpid()}.{uuid.uuid4().hex[:8]}")
                    if sbox_dst is not None
                    else None
                )
                blk_fd = _open_tracked(tmp_blk, os.O_CREAT | os.O_RDWR | os.O_TRUNC, 0o600)
                box_fd = _open_tracked(tmp_box, os.O_CREAT | os.O_RDWR | os.O_TRUNC, 0o600)
                sbox_fd = (
                    _open_tracked(tmp_sbox, os.O_CREAT | os.O_RDWR | os.O_TRUNC, 0o600)
                    if tmp_sbox is not None
                    else -1
                )
                _enable_direct_io_hints(blk_fd)
                if self.evict_box_page_cache:
                    _enable_direct_io_hints(box_fd)
                    if sbox_fd >= 0:
                        _enable_direct_io_hints(sbox_fd)
                try:
                    sub = 2048
                    for b0 in range(0, self._n_blocks, sub):
                        b1 = min(b0 + sub, self._n_blocks)
                        cnt = b1 - b0
                        blk_plain = self._pread_blk_range_raw_disk(b0, cnt)
                        box_plain = self._pread_box_range(b0, cnt)
                        blk_enc = dst_layer_cipher.encrypt_records(
                            "blk", b0, blk_plain, self._blk_bytes
                        )
                        box_enc = dst_layer_cipher.encrypt_records(
                            "box", b0, box_plain, self._box_bytes
                        )
                        _pwrite_all(blk_fd, blk_enc, b0 * dst_blk_sz, drop_cache=True)
                        _pwrite_all(
                            box_fd, box_enc, b0 * dst_box_sz, drop_cache=self.evict_box_page_cache
                        )
                    if sbox_fd >= 0 and n_sboxes > 0:
                        for sb0 in range(0, n_sboxes, sub):
                            sb1 = min(sb0 + sub, n_sboxes)
                            scnt = sb1 - sb0
                            sbox_plain = self._pread_sbox_range(sb0, scnt)
                            sbox_enc = dst_layer_cipher.encrypt_records(
                                "sbox", sb0, sbox_plain, self._box_bytes
                            )
                            _pwrite_all(
                                sbox_fd, sbox_enc, sb0 * dst_box_sz, drop_cache=self.evict_box_page_cache
                            )
                    _fdatasync_and_drop_cache(blk_fd, drop_cache=True)
                    _fdatasync_and_drop_cache(box_fd, drop_cache=self.evict_box_page_cache)
                    if sbox_fd >= 0:
                        _fdatasync_and_drop_cache(sbox_fd, drop_cache=self.evict_box_page_cache)
                    _close_tracked(blk_fd)
                    _close_tracked(box_fd)
                    blk_fd = -1
                    box_fd = -1
                    if sbox_fd >= 0:
                        _close_tracked(sbox_fd)
                        sbox_fd = -1
                    os.replace(tmp_blk, blk_dst)
                    os.replace(tmp_box, box_dst)
                    if tmp_sbox is not None and sbox_dst is not None:
                        os.replace(tmp_sbox, sbox_dst)
                    _fsync_dir(out_dir)
                except Exception:
                    if blk_fd >= 0:
                        _close_tracked(blk_fd)
                    if box_fd >= 0:
                        _close_tracked(box_fd)
                    if sbox_fd >= 0:
                        _close_tracked(sbox_fd)
                    tmp_blk.unlink(missing_ok=True)
                    tmp_box.unlink(missing_ok=True)
                    if tmp_sbox is not None:
                        tmp_sbox.unlink(missing_ok=True)
                    raise
            elif has_delta:
                base_blk_n = self._base_n_blocks * self._blk_bytes
                base_box_n = self._base_n_blocks * self._box_bytes
                delta_blk_n = (self._n_blocks - self._base_n_blocks) * self._blk_bytes
                delta_box_n = (self._n_blocks - self._base_n_blocks) * self._box_bytes
                # Always read from pinned open FDs (never reopen _blk_file by path!)
                _copy_concat_fd_prefixes(
                    [(self._blk_fd, base_blk_n), (self._delta_blk_fd, delta_blk_n)],
                    blk_dst,
                    drop_cache=True,
                    pread_fn=self._fd_pread,
                )
                _copy_concat_fd_prefixes(
                    [(self._box_fd, base_box_n), (self._delta_box_fd, delta_box_n)],
                    box_dst,
                    drop_cache=self.evict_box_page_cache,
                    pread_fn=self._fd_pread,
                )
                if sbox_dst is not None:
                    sbox_sources: list[tuple[int, int]] = []
                    if self._sbox_fd >= 0 and self._base_n_sboxes > 0:
                        sbox_sources.append((self._sbox_fd, self._base_n_sboxes * self._box_bytes))
                    if self._delta_sbox_fd >= 0 and self._n_sboxes > self._base_n_sboxes:
                        sbox_sources.append(
                            (self._delta_sbox_fd, (self._n_sboxes - self._base_n_sboxes) * self._box_bytes)
                        )
                    _copy_concat_fd_prefixes(
                        sbox_sources, sbox_dst, drop_cache=self.evict_box_page_cache, pread_fn=self._fd_pread
                    )
            else:
                _copy_fd_prefix(
                    self._blk_fd,
                    blk_dst,
                    self._n_blocks * self._blk_bytes,
                    drop_cache=True,
                    pread_fn=self._fd_pread,
                )
                _copy_fd_prefix(
                    self._box_fd,
                    box_dst,
                    self._n_blocks * self._box_bytes,
                    drop_cache=self.evict_box_page_cache,
                    pread_fn=self._fd_pread,
                )
                if sbox_dst is not None:
                    if self._sbox_fd >= 0:
                        _copy_fd_prefix(
                            self._sbox_fd,
                            sbox_dst,
                            self._n_sboxes * self._box_bytes,
                            drop_cache=self.evict_box_page_cache,
                            pread_fn=self._fd_pread,
                        )
                    else:
                        _copy_concat_fd_prefixes(
                            [], sbox_dst, drop_cache=self.evict_box_page_cache, pread_fn=self._fd_pread
                        )
            n_blocks = self._n_blocks
            tail_n = self._tail_n
            if tail_n > 0:
                tail_c_np = np.array(self._tail_c[:tail_n], copy=True)
                tail_pe_np = np.array(self._tail_pe[:tail_n], copy=True)
                tail_cs_np = np.array(self._tail_cs[:tail_n], copy=True)
                tail_ps_np = np.array(self._tail_ps[:tail_n], copy=True)
                tail_pos_np = np.array(self._tail_pos[:tail_n], copy=True)
        else:
            # Materialize RAM cold store into persistent packed NVMe .blk + .box (+ .sbox) files
            n = self._n_cold
            n_blocks = n // B
            tail_n = n % B
            n_sboxes = (n_blocks // S) if emit_sbox else 0
            _ensure_nofile(4096)
            dst_blk_sz = (
                dst_layer_cipher.disk_record_bytes(self._blk_bytes)
                if dst_layer_cipher is not None
                else self._blk_bytes
            )
            dst_box_sz = (
                dst_layer_cipher.disk_record_bytes(self._box_bytes)
                if dst_layer_cipher is not None
                else self._box_bytes
            )
            tmp_blk = blk_dst.with_name(f".{blk_dst.name}.tmp.{os.getpid()}.{uuid.uuid4().hex[:8]}")
            tmp_box = box_dst.with_name(f".{box_dst.name}.tmp.{os.getpid()}.{uuid.uuid4().hex[:8]}")
            tmp_sbox = (
                sbox_dst.with_name(f".{sbox_dst.name}.tmp.{os.getpid()}.{uuid.uuid4().hex[:8]}")
                if sbox_dst is not None
                else None
            )
            blk_fd = _open_tracked(tmp_blk, os.O_CREAT | os.O_RDWR | os.O_TRUNC, 0o600)
            box_fd = _open_tracked(tmp_box, os.O_CREAT | os.O_RDWR | os.O_TRUNC, 0o600)
            sbox_fd = (
                _open_tracked(tmp_sbox, os.O_CREAT | os.O_RDWR | os.O_TRUNC, 0o600)
                if tmp_sbox is not None
                else -1
            )
            _enable_direct_io_hints(blk_fd)
            if self.evict_box_page_cache:
                _enable_direct_io_hints(box_fd)
                if sbox_fd >= 0:
                    _enable_direct_io_hints(sbox_fd)
            try:
                if n_blocks > 0:
                    sub = 2048
                    sb_carry = np.empty((0,), dtype=self._box_dtype)
                    sb_written = 0
                    for b0 in range(0, n_blocks, sub):
                        b1 = min(b0 + sub, n_blocks)
                        cnt = b1 - b0
                        t0, t1 = b0 * B, b1 * B
                        c_s = self._ram_c[t0:t1].reshape(cnt, B, self.d_c)
                        pe_s = self._ram_pe[t0:t1].reshape(cnt, B, self.d_pe)
                        cs_s = self._ram_cs[t0:t1].reshape(cnt, B)
                        ps_s = self._ram_ps[t0:t1].reshape(cnt, B)
                        pos_s = self._ram_pos[t0:t1].reshape(cnt, B)

                        blks, boxes = self._pack_blocks_and_boxes(c_s, pe_s, cs_s, ps_s, pos_s)

                        if dst_layer_cipher is not None:
                            blk_payload: bytes | memoryview = dst_layer_cipher.encrypt_records(
                                "blk", b0, memoryview(blks).tobytes(), self._blk_bytes
                            )
                            box_payload: bytes | memoryview = dst_layer_cipher.encrypt_records(
                                "box", b0, memoryview(boxes).tobytes(), self._box_bytes
                            )
                        else:
                            blk_payload = memoryview(blks)
                            box_payload = memoryview(boxes)

                        _pwrite_all(blk_fd, blk_payload, b0 * dst_blk_sz, drop_cache=True)
                        _pwrite_all(
                            box_fd,
                            box_payload,
                            b0 * dst_box_sz,
                            drop_cache=self.evict_box_page_cache,
                        )
                        if sbox_fd >= 0:
                            comb = np.concatenate([sb_carry, boxes], axis=0) if sb_carry.size > 0 else boxes
                            n_full = int(comb.shape[0]) // S
                            if n_full > 0:
                                sboxes = _aggregate_superboxes(comb[: n_full * S], S)
                                if dst_layer_cipher is not None:
                                    sb_pay: bytes | memoryview = dst_layer_cipher.encrypt_records(
                                        "sbox", sb_written, memoryview(sboxes).tobytes(), self._box_bytes
                                    )
                                else:
                                    sb_pay = memoryview(sboxes)
                                _pwrite_all(
                                    sbox_fd,
                                    sb_pay,
                                    sb_written * dst_box_sz,
                                    drop_cache=self.evict_box_page_cache,
                                )
                                sb_written += n_full
                            sb_carry = comb[n_full * S :].copy()
                _fdatasync_and_drop_cache(blk_fd, drop_cache=True)
                _fdatasync_and_drop_cache(box_fd, drop_cache=self.evict_box_page_cache)
                if sbox_fd >= 0:
                    _fdatasync_and_drop_cache(sbox_fd, drop_cache=self.evict_box_page_cache)
                _close_tracked(blk_fd)
                _close_tracked(box_fd)
                blk_fd = -1
                box_fd = -1
                if sbox_fd >= 0:
                    _close_tracked(sbox_fd)
                    sbox_fd = -1
                os.replace(tmp_blk, blk_dst)
                os.replace(tmp_box, box_dst)
                if tmp_sbox is not None and sbox_dst is not None:
                    os.replace(tmp_sbox, sbox_dst)
                _fsync_dir(out_dir)
            except Exception:
                if blk_fd >= 0:
                    _close_tracked(blk_fd)
                if box_fd >= 0:
                    _close_tracked(box_fd)
                if sbox_fd >= 0:
                    _close_tracked(sbox_fd)
                tmp_blk.unlink(missing_ok=True)
                tmp_box.unlink(missing_ok=True)
                if tmp_sbox is not None:
                    tmp_sbox.unlink(missing_ok=True)
                raise

            if tail_n > 0:
                n_fl = n_blocks * B
                tail_c_np = np.array(self._ram_c[n_fl:n], copy=True)
                tail_pe_np = np.array(self._ram_pe[n_fl:n], copy=True)
                tail_cs_np = np.array(self._ram_cs[n_fl:n], copy=True)
                tail_ps_np = np.array(self._ram_ps[n_fl:n], copy=True)
                tail_pos_np = np.array(self._ram_pos[n_fl:n], copy=True)

        has_dec = (
            self._dec_c is not None
            and self._dec_pe is not None
            and self._dec_pos is not None
        )
        hc, hpe, hpos = self._get_hot_chronological()
        hot_tensors = {
            "sink_c": self.sink_c[: self.n_sink].detach().cpu().contiguous(),
            "sink_pe": self.sink_pe[: self.n_sink].detach().cpu().contiguous(),
            "sink_pos": self.sink_pos[: self.n_sink].detach().cpu().contiguous(),
            "hot_c": hc.detach().cpu().contiguous(),
            "hot_pe": hpe.detach().cpu().contiguous(),
            "hot_pos": hpos.detach().cpu().contiguous(),
            "tail_c": torch.from_numpy(tail_c_np),
            "tail_pe": torch.from_numpy(tail_pe_np),
            "tail_cs": torch.from_numpy(tail_cs_np),
            "tail_ps": torch.from_numpy(tail_ps_np),
            "tail_pos": torch.from_numpy(tail_pos_np),
            "dec_c": (
                self._dec_c.detach().cpu().contiguous()
                if has_dec
                else torch.empty((0, self.d_c), dtype=self.dtype)
            ),
            "dec_pe": (
                self._dec_pe.detach().cpu().contiguous()
                if has_dec
                else torch.empty((0, self.d_pe), dtype=self.dtype)
            ),
            "dec_pos": (
                self._dec_pos.detach().cpu().contiguous()
                if has_dec
                else torch.empty((0,), dtype=torch.int32)
            ),
        }
        if self._mu_c is not None and self._mu_pe is not None:
            hot_tensors["wht_mu_c"] = torch.from_numpy(self._mu_c.astype(np.float32).copy())
            hot_tensors["wht_mu_pe"] = torch.from_numpy(self._mu_pe.astype(np.float32).copy())
        meta = {
            "kv_lora_rank": self.d_c,
            "qk_rope_head_dim": self.d_pe,
            "sink": self.sink,
            "hot_window": self.hot_window,
            "dtype": _dtype_to_str(self.dtype),
            "box_block_size": self.box_block_size,
            "box_top_blocks": self.box_top_blocks,
            "top_tokens": self.top_tokens,
            "k_per_query": self.k_per_query,
            "expand_lo": self.expand_lo,
            "expand_hi": self.expand_hi,
            "max_l4_tokens": self.max_l4_tokens,
            "max_cand_blocks": self.max_cand_blocks,
            "refresh_interval": self.refresh_interval,
            "refresh_phase": self.refresh_phase,
            "async_prefetch": self.async_prefetch,
            "box_scan_device": self.box_scan_device,
            "score_device": self.score_device,
            "evict_box_page_cache": self.evict_box_page_cache,
            "sbox_size": self.sbox_size if emit_sbox else 0,
            "box_index_mode": self.box_index_mode,
            "sbox_top_superboxes": self.sbox_top_superboxes,
            "cold_quant": self.cold_quant,
            "value_residual": bool(self.value_residual),
            "has_dec_working_set": has_dec,
            "dec_age": int(self._dec_age) if has_dec else 0,
            "offset": self.offset,
            "n_sink": self.n_sink,
            "hot_len": self.hot_len,
            "n_cold": self._n_cold,
            "n_blocks": n_blocks,
            "n_sboxes": n_sboxes,
            "tail_n": tail_n,
            "blk_file": blk_name,
            "box_file": box_name,
        }
        if sbox_name is not None:
            meta["sbox_file"] = sbox_name
        if dst_layer_cipher is not None:
            meta["crypto_state"] = dst_layer_cipher.export_state()
        return meta, hot_tensors

    @classmethod
    def _from_exported_layer(
        cls,
        session_dir: Path,
        meta: dict[str, Any],
        hot_tensors: dict[str, torch.Tensor],
        *,
        device: str | torch.device = "cpu",
        dtype: Optional[torch.dtype] = None,
        refresh_interval: Optional[int] = None,
        refresh_phase: Optional[int] = None,
        async_prefetch: Optional[bool] = None,
        box_scan_device: Optional[str] = None,
        score_device: Optional[str] = None,
        evict_box_page_cache: Optional[bool] = None,
        box_index_mode: Optional[str] = None,
        sbox_top_superboxes: Optional[int] = None,
        tier_policy: str = "nvme",
        host_ram_budget_mib: Optional[float] = None,
        use_o_direct: bool | str = False,
        unlink_on_close: bool = False,
        _session_cipher: Optional[Any] = None,
        _layer_cipher: Optional[Any] = None,
    ) -> "TorchHorizonMLACache":
        session_dir = Path(session_dir)
        norm_policy = _normalize_tier_policy(tier_policy)
        norm_budget = _normalize_host_ram_budget_mib(host_ram_budget_mib)
        norm_o_direct = _normalize_use_o_direct(use_o_direct)
        ram_budget_bytes = _budget_mib_to_bytes(norm_budget)

        req_idx_mode: Optional[str] = None
        if box_index_mode is not None:
            req_idx_mode = str(box_index_mode).strip().lower()
            if req_idx_mode not in _VALID_BOX_INDEX_MODES:
                raise ValueError(
                    f"Unsupported box_index_mode={box_index_mode!r}; expected 'disk', 'ram', 'gpu', or 'auto'."
                )

        eff_dtype = _str_to_dtype(meta["dtype"]) if dtype is None else dtype
        eff_refresh_interval = (
            int(meta.get("refresh_interval", 16))
            if refresh_interval is None
            else max(1, int(refresh_interval))
        )
        eff_refresh_phase = (
            int(meta.get("refresh_phase", 0)) if refresh_phase is None else int(refresh_phase)
        )
        eff_async_prefetch = (
            bool(meta.get("async_prefetch", True))
            if async_prefetch is None
            else bool(async_prefetch)
        )
        blk_file = _resolve_session_relpath(session_dir, str(meta["blk_file"]))
        box_file = _resolve_session_relpath(session_dir, str(meta["box_file"]))
        raw_sbox_file = meta.get("sbox_file")
        sbox_file = _resolve_session_relpath(session_dir, str(raw_sbox_file)) if raw_sbox_file else None
        meta_sbox_size = int(meta.get("sbox_size", 0)) if sbox_file is not None else 0
        eff_sbox_top = (
            int(meta.get("sbox_top_superboxes", 0))
            if sbox_top_superboxes is None
            else max(0, int(sbox_top_superboxes))
        )
        disk_stem = blk_file.parent / blk_file.name.replace(".mla.blk", "")

        d_c = int(meta["kv_lora_rank"])
        d_pe = int(meta["qk_rope_head_dim"])
        n_cold = int(meta["n_cold"])
        n_blocks = int(meta["n_blocks"])
        n_sboxes = (
            int(meta.get("n_sboxes", n_blocks // meta_sbox_size))
            if (meta_sbox_size > 1 and sbox_file is not None)
            else 0
        )
        tok_bytes = d_c + d_pe + 8
        box_bytes = 2 * d_c + 2 * d_pe + 4
        total_cold_bytes = n_cold * tok_bytes
        box_index_bytes = n_blocks * box_bytes
        sbox_only_bytes = (
            (n_sboxes * box_bytes)
            if (meta_sbox_size > 1 and sbox_file is not None and n_sboxes > 0)
            else 0
        )
        sbox_index_bytes = sbox_only_bytes if sbox_only_bytes > 0 else box_index_bytes
        should_hydrate_ram = (
            norm_policy in ("ram_first", "auto")
            and ram_budget_bytes > 0
            and n_cold > 0
            and total_cold_bytes <= ram_budget_bytes
        )
        should_hydrate_ram_index = should_hydrate_ram and (
            (total_cold_bytes + box_index_bytes + sbox_only_bytes) <= ram_budget_bytes
        )

        if req_idx_mode in ("disk", "ram", "gpu"):
            eff_idx_mode = req_idx_mode
        elif norm_policy in ("ram_first", "auto") and ram_budget_bytes > 0:
            if should_hydrate_ram or sbox_index_bytes <= ram_budget_bytes:
                eff_idx_mode = "ram"
            else:
                eff_idx_mode = "disk"
        elif req_idx_mode == "auto" or norm_policy != "nvme" or norm_budget == 0.0:
            eff_idx_mode = "disk"
        else:
            meta_idx = str(meta.get("box_index_mode", "disk")).strip().lower()
            eff_idx_mode = "disk" if meta_idx == "auto" else meta_idx

        obj = cls(
            kv_lora_rank=d_c,
            qk_rope_head_dim=d_pe,
            sink=int(meta["sink"]),
            hot_window=int(meta["hot_window"]),
            device=device,
            dtype=eff_dtype,
            disk_path=disk_stem,
            box_block_size=int(meta["box_block_size"]),
            box_top_blocks=int(meta.get("box_top_blocks", 48)),
            top_tokens=int(meta.get("top_tokens", 256)),
            k_per_query=int(meta.get("k_per_query", 32)),
            expand_lo=int(meta.get("expand_lo", -1)),
            expand_hi=int(meta.get("expand_hi", 4)),
            max_l4_tokens=int(meta.get("max_l4_tokens", 2048)),
            max_cand_blocks=int(meta.get("max_cand_blocks", 0)),
            refresh_interval=eff_refresh_interval,
            refresh_phase=eff_refresh_phase,
            async_prefetch=eff_async_prefetch,
            box_scan_device=meta.get("box_scan_device", "auto") if box_scan_device is None else box_scan_device,
            score_device=meta.get("score_device", "auto") if score_device is None else score_device,
            evict_box_page_cache=(
                bool(meta.get("evict_box_page_cache", True))
                if evict_box_page_cache is None
                else bool(evict_box_page_cache)
            ),
            sbox_size=meta_sbox_size,
            box_index_mode=eff_idx_mode,
            sbox_top_superboxes=eff_sbox_top,
            tier_policy=norm_policy,
            host_ram_budget_mib=norm_budget,
            use_o_direct=norm_o_direct,
            unlink_on_close=unlink_on_close,
            value_residual=bool(meta.get("value_residual", False)),
            cold_quant=str(meta.get("cold_quant", "int8")),
            _open_existing=True,
            _session_cipher=_session_cipher,
            _layer_cipher=_layer_cipher,
        )
        obj._box_index_mode_config = "auto" if req_idx_mode in (None, "auto") else req_idx_mode
        if obj._layer_cipher is not None and meta.get("crypto_state"):
            obj._layer_cipher.restore_state(meta.get("crypto_state"))
        if n_blocks > 0:
            if not blk_file.exists() or not box_file.exists():
                is_enc = obj._layer_cipher is not None
                obj.close()
                if is_enc:
                    from horizonkv.crypto import L4IntegrityError

                    raise L4IntegrityError(
                        f"Missing encrypted persistent NVMe session files: {blk_file} / {box_file}"
                    )
                raise FileNotFoundError(
                    f"Missing persistent NVMe session files: {blk_file} / {box_file}"
                )
            exp_blk = n_blocks * obj._disk_blk_bytes
            exp_box = n_blocks * obj._disk_box_bytes
            if blk_file.stat().st_size < exp_blk or box_file.stat().st_size < exp_box:
                is_enc = obj._layer_cipher is not None
                obj.close()
                msg = (
                    f"Corrupt or truncated NVMe session files in {session_dir}: "
                    f"blk={blk_file.stat().st_size} (need {exp_blk}), "
                    f"box={box_file.stat().st_size} (need {exp_box})"
                )
                if is_enc:
                    from horizonkv.crypto import L4IntegrityError

                    raise L4IntegrityError(msg)
                raise ValueError(msg)
        if n_sboxes > 0 and sbox_file is not None:
            exp_sbox = n_sboxes * obj._disk_box_bytes
            if not sbox_file.exists() or sbox_file.stat().st_size < exp_sbox:
                is_enc = obj._layer_cipher is not None
                obj.close()
                msg = (
                    f"Missing or truncated NVMe super-box file in {session_dir}: {sbox_file} "
                    f"(need {exp_sbox} bytes)"
                )
                if is_enc:
                    from horizonkv.crypto import L4IntegrityError

                    raise L4IntegrityError(msg)
                if not sbox_file.exists():
                    raise FileNotFoundError(msg)
                raise ValueError(msg)

        # Open existing .blk/.box/.sbox READ-ONLY so saved snapshots stay immutable on resume;
        # any post-resume block spills route to isolated temporary delta overlay files!
        obj._open_disk_files(
            disk_stem,
            truncate=False,
            readonly=True,
            blk_file=blk_file,
            box_file=box_file,
            sbox_file=sbox_file,
        )
        obj._base_n_blocks = n_blocks
        obj._base_n_sboxes = n_sboxes
        obj._n_sboxes = n_sboxes
        obj._sbox_tail_n = 0
        obj._sbox_tail_loaded = (obj.sbox_size <= 1) or ((n_blocks % obj.sbox_size) == 0)

        # Restore O(1) L0 sinks & L1_hot ring onto target device
        n_sink = int(meta["n_sink"])
        if n_sink > 0:
            obj.sink_c[:n_sink].copy_(hot_tensors["sink_c"].to(device=obj.device, dtype=obj.dtype))
            obj.sink_pe[:n_sink].copy_(hot_tensors["sink_pe"].to(device=obj.device, dtype=obj.dtype))
            obj.sink_pos[:n_sink].copy_(hot_tensors["sink_pos"].to(device=obj.device, dtype=torch.int32))

        hot_len = int(meta["hot_len"])
        if hot_len > 0:
            obj.hot_c[:hot_len].copy_(hot_tensors["hot_c"].to(device=obj.device, dtype=obj.dtype))
            obj.hot_pe[:hot_len].copy_(hot_tensors["hot_pe"].to(device=obj.device, dtype=obj.dtype))
            obj.hot_pos[:hot_len].copy_(hot_tensors["hot_pos"].to(device=obj.device, dtype=torch.int32))

        tail_n = int(meta["tail_n"])
        if tail_n > 0:
            obj._tail_c[:tail_n] = hot_tensors["tail_c"].numpy()
            obj._tail_pe[:tail_n] = hot_tensors["tail_pe"].numpy()
            obj._tail_cs[:tail_n] = hot_tensors["tail_cs"].numpy()
            obj._tail_ps[:tail_n] = hot_tensors["tail_ps"].numpy()
            obj._tail_pos[:tail_n] = hot_tensors["tail_pos"].numpy()

        has_dec = bool(meta.get("has_dec_working_set", False))
        if (
            has_dec
            and "dec_c" in hot_tensors
            and "dec_pe" in hot_tensors
            and "dec_pos" in hot_tensors
        ):
            obj._dec_c = hot_tensors["dec_c"].to(device=obj.device, dtype=obj.dtype).contiguous()
            obj._dec_pe = hot_tensors["dec_pe"].to(device=obj.device, dtype=obj.dtype).contiguous()
            obj._dec_pos = hot_tensors["dec_pos"].to(device=obj.device, dtype=torch.int32).contiguous()
            obj._dec_age = int(meta.get("dec_age", 0))
        else:
            obj._dec_c = None
            obj._dec_pe = None
            obj._dec_pos = None
            obj._dec_age = 0

        obj.offset = int(meta["offset"])
        obj.n_sink = n_sink
        obj.hot_len = hot_len
        obj.hot_head = 0
        obj._n_blocks = n_blocks
        obj._tail_n = tail_n
        obj._n_cold = n_cold

        if "wht_mu_c" in hot_tensors and "wht_mu_pe" in hot_tensors:
            obj._mu_c = hot_tensors["wht_mu_c"].detach().cpu().to(torch.float32).numpy().copy()
            obj._mu_pe = hot_tensors["wht_mu_pe"].detach().cpu().to(torch.float32).numpy().copy()

        if should_hydrate_ram:
            try:
                B = obj.box_block_size
                obj._ensure_ram_cap(n_cold, exact=True)
                pos_cursor = 0
                if n_blocks > 0:
                    sub = 2048
                    for b0 in range(0, n_blocks, sub):
                        b1 = min(b0 + sub, n_blocks)
                        blks_arr, _ = obj._read_blocks_disk(np.arange(b0, b1, dtype=np.int32))
                        m_tok = (b1 - b0) * B
                        obj._ram_c[pos_cursor : pos_cursor + m_tok] = blks_arr["c"].reshape(m_tok, obj.d_c)
                        obj._ram_pe[pos_cursor : pos_cursor + m_tok] = blks_arr["pe"].reshape(m_tok, obj.d_pe)
                        obj._ram_cs[pos_cursor : pos_cursor + m_tok] = blks_arr["cs"].reshape(m_tok)
                        obj._ram_ps[pos_cursor : pos_cursor + m_tok] = blks_arr["ps"].reshape(m_tok)
                        obj._ram_pos[pos_cursor : pos_cursor + m_tok] = blks_arr["pos"].reshape(m_tok)
                        pos_cursor += m_tok
                if tail_n > 0:
                    obj._ram_c[pos_cursor : pos_cursor + tail_n] = obj._tail_c[:tail_n]
                    obj._ram_pe[pos_cursor : pos_cursor + tail_n] = obj._tail_pe[:tail_n]
                    obj._ram_cs[pos_cursor : pos_cursor + tail_n] = obj._tail_cs[:tail_n]
                    obj._ram_ps[pos_cursor : pos_cursor + tail_n] = obj._tail_ps[:tail_n]
                    obj._ram_pos[pos_cursor : pos_cursor + tail_n] = obj._tail_pos[:tail_n]
                    pos_cursor += tail_n
                if should_hydrate_ram_index and n_blocks > 0:
                    raw_box = obj._pread_box_range(0, n_blocks)
                    obj._ram_boxes = np.frombuffer(raw_box, dtype=obj._box_dtype, count=n_blocks).copy()
                    obj._ram_boxes_n = n_blocks
                    if n_sboxes > 0 and obj.sbox_size > 1 and obj._sbox_fd >= 0:
                        raw_sbox = obj._pread_sbox_range(0, n_sboxes)
                        obj._ram_sboxes = np.frombuffer(raw_sbox, dtype=obj._box_dtype, count=n_sboxes).copy()
                        obj._ram_sboxes_n = n_sboxes
            except Exception:
                obj.close()
                raise
            # Close read-only base FDs cleanly without touching persisted snapshot files
            for attr in ("_blk_fd", "_box_fd", "_sbox_fd"):
                fd = getattr(obj, attr, -1)
                if fd >= 0:
                    obj._close_layer_fd(fd, sync=False)
                    setattr(obj, attr, -1)
            obj._blk_file = None
            obj._box_file = None
            obj._sbox_file = None
            obj._base_readonly = False
            obj._base_n_blocks = 0
            obj._base_n_sboxes = 0
            obj._n_blocks = 0
            obj._n_sboxes = 0
            obj._tail_n = 0
            obj._n_cold = pos_cursor
            obj.is_disk = False
            obj._hydrated_from_saved = True
            obj._spill_unlink_on_close = True
            obj._spill_disk_path = session_dir / f".hkv_spill_{os.getpid()}_{uuid.uuid4().hex[:8]}"
        return obj

    def save_session(
        self,
        session_dir: str | Path,
        *,
        model_fingerprint: Optional[str | dict[str, Any]] = None,
        encryption_key: Optional[bytes | bytearray | memoryview | str] = None,
    ) -> Path:
        """Persist this layer cache to `session_dir` (tiny JSON + O(1) hot state + NVMe `.blk`/`.box`).

        Sets `unlink_on_close=False` when persisting in-place so closing the cache preserves
        all NVMe files for millisecond cold resume across process restarts.
        When `encrypt_l4=True`, fails closed if the session uses an ephemeral key unless an
        explicit persistent `encryption_key` is supplied.
        """
        sdir = Path(session_dir)
        sdir.mkdir(parents=True, exist_ok=True)
        meta_path = sdir / "session_meta.json"
        replacing = meta_path.exists()
        prev_root_files: list[str] = []
        if replacing:
            try:
                existing = json.loads(meta_path.read_text(encoding="utf-8"))
            except Exception:
                existing = {}
            if isinstance(existing, dict) and existing.get("session_type") == "multi_layer":
                raise ValueError(
                    f"Refusing to overwrite multi_layer session in {sdir} with a single-layer save; "
                    "save to a dedicated directory or call TorchHorizonMLASession.save_session()."
                )
            if isinstance(existing, dict):
                hf = existing.get("hot_state_file")
                if isinstance(hf, str) and hf and not hf.startswith("gen_"):
                    prev_root_files.append(hf)
                pl = existing.get("layer")
                if isinstance(pl, dict):
                    for fk in ("blk_file", "box_file", "sbox_file"):
                        fv_p = pl.get(fk)
                        if isinstance(fv_p, str) and fv_p and not fv_p.startswith("gen_"):
                            prev_root_files.append(fv_p)

        save_cipher: Optional[Any] = None
        owns_save_cipher = False
        force_reencrypt = False
        src_layer_idx = self._layer_cipher.layer_idx if self._layer_cipher is not None else 0
        file_stem = f"layer_{src_layer_idx:03d}"
        can_inplace_cold = self._can_export_inplace(
            sdir, file_stem=file_stem, expected_layer_idx=src_layer_idx
        )
        # On replacement saves, isolate any new files in a fresh immutable `gen_<id>/` subdirectory
        # so an interrupted overwrite NEVER mixes cold blocks and hot state from two sessions!
        gen_prefix: Optional[str] = f"gen_{uuid.uuid4().hex[:8]}" if replacing else None

        if encryption_key is not None:
            from horizonkv.crypto import L4SessionCipher

            save_cipher = L4SessionCipher(master_key=encryption_key, ephemeral=False)
            owns_save_cipher = True
            force_reencrypt = True
            can_inplace_cold = False
        elif self.encrypt_l4:
            if self._session_cipher is None or self._layer_cipher is None:
                raise RuntimeError("Encrypted L4 cache has already been closed / crypto-shredded.")
            if self._session_cipher.ephemeral:
                raise ValueError(
                    "Refusing to persist an ephemeral-key encrypted L4 session without an explicit "
                    "persistent `encryption_key` (ephemeral keys are crypto-shredded on close())."
                )
            if (
                can_inplace_cold
                and self._session_cipher.for_layer(src_layer_idx) is self._layer_cipher
            ):
                save_cipher = self._session_cipher
            else:
                save_cipher = self._session_cipher.spawn_resalted()
                owns_save_cipher = True
                force_reencrypt = True
                can_inplace_cold = False

        cold_rel_prefix = None if can_inplace_cold else gen_prefix
        committed = False
        try:
            dst_lc = save_cipher.for_layer(src_layer_idx) if save_cipher is not None else None
            if dst_lc is not None and dst_lc is not self._layer_cipher:
                force_reencrypt = True
                cold_rel_prefix = gen_prefix
            layer_meta, hot_tensors = self._export_layer_state(
                sdir,
                file_stem=file_stem,
                dst_layer_cipher=dst_lc,
                force_reencrypt=force_reencrypt,
                rel_prefix=cold_rel_prefix,
            )
            layer_meta["layer_idx"] = src_layer_idx
            hot_file, hot_save_id, hot_sha256 = _save_hot_state(
                hot_tensors, sdir, save_cipher, rel_prefix=gen_prefix
            )

            envelope: dict[str, Any] = {
                "format_version": 1,
                "session_type": "single_layer",
                "hot_state_file": hot_file,
                "layer": layer_meta,
            }
            if model_fingerprint is not None:
                from horizonkv.handoff import normalize_model_fingerprint

                norm_fp = normalize_model_fingerprint(model_fingerprint)
                envelope["model_fingerprint"] = norm_fp
                envelope["model_hash"] = norm_fp["sha256"]
            if hot_save_id is not None:
                envelope["hot_state_save_id"] = hot_save_id
            if hot_sha256 is not None:
                envelope["hot_state_sha256"] = hot_sha256
            if save_cipher is not None:
                enc_meta = save_cipher.make_metadata()
                envelope["encryption"] = enc_meta
                enc_meta["manifest_mac_hex"] = save_cipher.sign_manifest(
                    _canonical_manifest_bytes(envelope)
                )
            _atomic_write_text(meta_path, json.dumps(envelope, indent=2))
            committed = True
            if can_inplace_cold and self._base_readonly and getattr(self, "_gen_pin", None) is None:
                self._gen_pin = SessionGenerationPin(sdir, "")
            keep_rels = [hot_file] + [
                str(layer_meta[fk])
                for fk in ("blk_file", "box_file", "sbox_file")
                if isinstance(layer_meta.get(fk), str)
            ]
            reclaim_superseded_generations(
                sdir,
                active_gen=gen_prefix or "",
                prev_root_files=prev_root_files,
                keep_rel_paths=keep_rels,
            )
            return sdir
        except Exception:
            if (not committed) and gen_prefix is not None:
                shutil.rmtree(sdir / gen_prefix, ignore_errors=True)
            raise
        finally:
            if owns_save_cipher and save_cipher is not None:
                save_cipher.release()

    @classmethod
    def load_session(
        cls,
        session_dir: str | Path,
        *,
        device: str | torch.device = "cpu",
        dtype: Optional[torch.dtype] = None,
        refresh_interval: Optional[int] = None,
        refresh_phase: Optional[int] = None,
        async_prefetch: Optional[bool] = None,
        box_scan_device: Optional[str] = None,
        score_device: Optional[str] = None,
        evict_box_page_cache: Optional[bool] = None,
        box_index_mode: Optional[str] = None,
        sbox_top_superboxes: Optional[int] = None,
        tier_policy: str = "nvme",
        host_ram_budget_mib: Optional[float] = None,
        use_o_direct: bool | str = False,
        unlink_on_close: bool = False,
        expected_model_fingerprint: Optional[str | dict[str, Any]] = None,
        encryption_key: Optional[bytes | bytearray | memoryview | str] = None,
        require_encryption: bool = False,
    ) -> "TorchHorizonMLACache":
        """Resume a persisted single-layer MLA session from cold NVMe in milliseconds (zero re-prefill)."""
        _normalize_tier_policy(tier_policy)
        _normalize_host_ram_budget_mib(host_ram_budget_mib)
        _normalize_use_o_direct(use_o_direct)
        sdir = Path(session_dir)
        meta_path = sdir / "session_meta.json"
        if not meta_path.exists():
            raise FileNotFoundError(f"No session_meta.json found in {sdir}")
        envelope = json.loads(meta_path.read_text(encoding="utf-8"))
        _require_session_format_version(envelope, sdir)
        from horizonkv.handoff import require_session_model_fingerprint

        require_session_model_fingerprint(envelope, sdir, expected_model_fingerprint)
        if envelope.get("session_type") != "single_layer":
            raise ValueError(
                f"Expected single_layer session in {sdir}, found {envelope.get('session_type')!r}. "
                "Use TorchHorizonMLASession.load_session(...) for multi-layer sessions."
            )
        loaded_gen = extract_generation_name(
            [
                str(envelope.get("hot_state_file", "")),
                str((envelope.get("layer") or {}).get("blk_file", "")),
            ]
        )
        gen_pin = SessionGenerationPin(sdir, loaded_gen)
        enc_meta = envelope.get("encryption")
        sc: Optional[Any] = None
        if enc_meta is not None:
            from horizonkv.crypto import L4IntegrityError, L4SessionCipher

            if encryption_key is None:
                gen_pin.release()
                raise L4IntegrityError(
                    f"Session in {sdir} is AES-256-GCM encrypted; pass `encryption_key=...` to load_session()."
                )
            try:
                sc = L4SessionCipher.from_metadata(enc_meta, encryption_key)
            except Exception:
                gen_pin.release()
                raise
            try:
                sc.verify_manifest(_canonical_manifest_bytes(envelope), enc_meta.get("manifest_mac_hex", ""))
                hot_tensors = _load_hot_state(
                    sdir,
                    envelope["hot_state_file"],
                    sc,
                    expected_save_id=envelope.get("hot_state_save_id"),
                    expected_sha256=envelope.get("hot_state_sha256"),
                )
                lidx = int(envelope["layer"].get("layer_idx", 0))
                lyr = cls._from_exported_layer(
                    sdir,
                    envelope["layer"],
                    hot_tensors,
                    device=device,
                    dtype=dtype,
                    refresh_interval=refresh_interval,
                    refresh_phase=refresh_phase,
                    async_prefetch=async_prefetch,
                    box_scan_device=box_scan_device,
                    score_device=score_device,
                    evict_box_page_cache=evict_box_page_cache,
                    box_index_mode=box_index_mode,
                    sbox_top_superboxes=sbox_top_superboxes,
                    tier_policy=tier_policy,
                    host_ram_budget_mib=host_ram_budget_mib,
                    use_o_direct=use_o_direct,
                    unlink_on_close=unlink_on_close,
                    _session_cipher=sc,
                    _layer_cipher=sc.for_layer(lidx),
                )
                lyr._gen_pin = gen_pin.retain()
                return lyr
            finally:
                gen_pin.release()
                sc.release()

        if encryption_key is not None or require_encryption:
            from horizonkv.crypto import L4IntegrityError

            gen_pin.release()
            raise L4IntegrityError(
                f"Session in {sdir} is unencrypted, refusing downgrade "
                "(encryption_key supplied or require_encryption=True)."
            )
        try:
            hot_tensors = _load_hot_state(sdir, envelope["hot_state_file"], None)
            lyr = cls._from_exported_layer(
                sdir,
                envelope["layer"],
                hot_tensors,
                device=device,
                dtype=dtype,
                refresh_interval=refresh_interval,
                refresh_phase=refresh_phase,
                async_prefetch=async_prefetch,
                box_scan_device=box_scan_device,
                score_device=score_device,
                evict_box_page_cache=evict_box_page_cache,
                box_index_mode=box_index_mode,
                sbox_top_superboxes=sbox_top_superboxes,
                tier_policy=tier_policy,
                host_ram_budget_mib=host_ram_budget_mib,
                use_o_direct=use_o_direct,
                unlink_on_close=unlink_on_close,
            )
            lyr._gen_pin = gen_pin.retain()
            return lyr
        finally:
            gen_pin.release()


# ---------------------------------------------------------------------------
# Multi-Layer Persistent MLA Session (HF Transformers Cache-Compatible)
# ---------------------------------------------------------------------------


class TorchHorizonMLASession:
    """Multi-layer persistent NVMe MLA cache container compatible with HuggingFace Transformers."""

    def __init__(
        self,
        num_layers: int,
        kv_lora_rank: int = 512,
        qk_rope_head_dim: int = 64,
        *,
        sink: int = 16,
        hot_window: int = 512,
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.bfloat16,
        disk_dir: Optional[str | Path] = None,
        pin_memory: bool = True,
        box_block_size: int = 16,
        box_top_blocks: int = 48,
        top_tokens: int = 256,
        k_per_query: int = 32,
        expand_lo: int = -1,
        expand_hi: int = 4,
        max_l4_tokens: int = 2048,
        max_cand_blocks: int = 0,
        refresh_interval: int = 16,
        refresh_phase: int = 0,
        async_prefetch: bool = True,
        box_scan_device: str = "auto",
        score_device: str = "auto",
        evict_box_page_cache: bool = True,
        sbox_size: int = 8,
        box_index_mode: str = "disk",
        sbox_top_superboxes: int = 0,
        tier_policy: str = "nvme",
        host_ram_budget_mib: Optional[float] = None,
        use_o_direct: bool | str = False,
        unlink_on_close: bool = True,
        encrypt_l4: bool = False,
        encryption_key: Optional[bytes | bytearray | memoryview | str] = None,
        value_residual: bool = False,
        cold_quant: str = "int8",
        _layers: Optional[list[TorchHorizonMLACache]] = None,
    ):
        self.tier_policy: str = _normalize_tier_policy(tier_policy)
        self.host_ram_budget_mib: Optional[float] = _normalize_host_ram_budget_mib(host_ram_budget_mib)
        self.use_o_direct: bool | str = _normalize_use_o_direct(use_o_direct)
        self.disk_dir = Path(disk_dir) if disk_dir is not None else None
        self._active_attention_mask: Optional[torch.Tensor] = None
        self._in_hkv_wrapped_forward: bool = False
        if _layers is not None:
            self.layers = _layers
        else:
            if self.disk_dir is not None:
                self.disk_dir.mkdir(parents=True, exist_ok=True)
            n_layers = int(num_layers)
            per_layer_budget_mib = (
                self.host_ram_budget_mib / max(1, n_layers)
                if self.host_ram_budget_mib is not None
                else None
            )
            sc: Optional[Any] = None
            if encrypt_l4 or encryption_key is not None:
                from horizonkv.crypto import L4SessionCipher

                sc = L4SessionCipher(master_key=encryption_key)
            built: list[TorchHorizonMLACache] = []
            try:
                for li in range(n_layers):
                    built.append(
                        TorchHorizonMLACache(
                            kv_lora_rank=kv_lora_rank,
                            qk_rope_head_dim=qk_rope_head_dim,
                            sink=sink,
                            hot_window=hot_window,
                            device=device,
                            dtype=dtype,
                            disk_path=(self.disk_dir / f"layer_{li:03d}") if self.disk_dir is not None else None,
                            pin_memory=pin_memory,
                            box_block_size=box_block_size,
                            box_top_blocks=box_top_blocks,
                            top_tokens=top_tokens,
                            k_per_query=k_per_query,
                            expand_lo=expand_lo,
                            expand_hi=expand_hi,
                            max_l4_tokens=max_l4_tokens,
                            max_cand_blocks=max_cand_blocks,
                            refresh_interval=refresh_interval,
                            refresh_phase=_staggered_refresh_phase(
                                li, n_layers, refresh_interval, base_phase=refresh_phase
                            ),
                            async_prefetch=async_prefetch,
                            box_scan_device=box_scan_device,
                            score_device=score_device,
                            evict_box_page_cache=evict_box_page_cache,
                            sbox_size=sbox_size,
                            box_index_mode=box_index_mode,
                            sbox_top_superboxes=sbox_top_superboxes,
                            tier_policy=self.tier_policy,
                            host_ram_budget_mib=per_layer_budget_mib,
                            use_o_direct=self.use_o_direct,
                            unlink_on_close=unlink_on_close,
                            value_residual=bool(value_residual),
                            cold_quant=cold_quant,
                            _session_cipher=sc,
                            _layer_cipher=sc.for_layer(li) if sc is not None else None,
                        )
                    )
            except Exception:
                for lyr in built:
                    try:
                        lyr.close()
                    except Exception:
                        pass
                raise
            finally:
                if sc is not None:
                    sc.release()
            self.layers = built

    # Container & HF Transformers Cache protocol
    is_compileable: bool = False

    def __len__(self) -> int:
        return len(self.layers)

    def __getitem__(self, layer_idx: int) -> TorchHorizonMLACache:
        return self.layers[layer_idx]

    def __iter__(self) -> Iterator[TorchHorizonMLACache]:
        return iter(self.layers)

    @property
    def is_sliding(self) -> list[bool]:
        return [False] * len(self.layers)

    @property
    def is_linear(self) -> list[bool]:
        return [False] * len(self.layers)

    @property
    def is_dummy(self) -> list[bool]:
        return [False] * len(self.layers)

    @property
    def offset(self) -> int:
        return self.layers[0].offset if self.layers else 0

    @property
    def encrypt_l4(self) -> bool:
        return any(layer.encrypt_l4 for layer in self.layers)

    @property
    def active_tier(self) -> str:
        """Current active cold storage tier across layers: `'ram'`, `'nvme_ram_index'`, or `'nvme_disk'`."""
        if not self.layers:
            return "ram" if self.disk_dir is None else "nvme_disk"
        tiers = {layer.active_tier for layer in self.layers}
        if len(tiers) == 1:
            return next(iter(tiers))
        if "nvme_disk" in tiers:
            return "nvme_disk"
        if "nvme_ram_index" in tiers:
            return "nvme_ram_index"
        return "ram"

    @property
    def o_direct_active(self) -> bool:
        return any(layer.o_direct_active for layer in self.layers)

    def get_seq_length(self, layer_idx: int = 0) -> int:
        if not self.layers or layer_idx >= len(self.layers):
            return 0
        return int(self.layers[layer_idx].offset)

    def get_query_offset(self, layer_idx: int = 0) -> int:
        return self.get_seq_length(layer_idx)

    def get_mask_sizes(
        self,
        cache_position: int | torch.Tensor,
        layer_idx: int = 0,
    ) -> tuple[int, int]:
        """Keep HF `create_causal_mask` strictly O(1) while preserving exact causal offset `(q_len, past_seen)`."""
        q_len = int(cache_position.shape[0]) if isinstance(cache_position, torch.Tensor) else int(cache_position)
        past_seen = self.get_seq_length(layer_idx)
        return q_len, past_seen

    def get_max_cache_shape(self) -> Optional[int]:
        return None

    # Aggregated resource accounting
    def hot_kv_bytes(self) -> int:
        return sum(layer.hot_kv_bytes() for layer in self.layers)

    def working_set_bytes(self) -> int:
        return sum(layer.working_set_bytes() for layer in self.layers)

    def gpu_kv_bytes(self) -> int:
        return sum(layer.gpu_kv_bytes() for layer in self.layers)

    def host_bytes(self) -> int:
        return sum(layer.host_bytes() for layer in self.layers)

    def ram_archive_capacity_bytes(self) -> int:
        return sum(layer.ram_archive_capacity_bytes() for layer in self.layers)

    def blk_disk_bytes(self) -> int:
        return sum(layer.blk_disk_bytes() for layer in self.layers)

    def box_disk_bytes(self) -> int:
        return sum(layer.box_disk_bytes() for layer in self.layers)

    def sbox_disk_bytes(self) -> int:
        return sum(layer.sbox_disk_bytes() for layer in self.layers)

    def resident_index_bytes(self) -> int:
        return sum(layer.resident_index_bytes() for layer in self.layers)

    def disk_bytes(self) -> int:
        return sum(layer.disk_bytes() for layer in self.layers)

    def assign_refresh_phases(
        self,
        refresh_interval: Optional[int] = None,
        *,
        base_phase: int = 0,
    ) -> None:
        """Assign staggered per-layer refresh phases across all layers in this session."""
        n_layers = len(self.layers)
        for li, layer in enumerate(self.layers):
            if refresh_interval is not None:
                layer.refresh_interval = max(1, int(refresh_interval))
            layer.refresh_phase = _staggered_refresh_phase(
                li, n_layers, layer.refresh_interval, base_phase=base_phase
            )

    def stats(self) -> dict[str, Any]:
        """Return aggregated multi-layer memory, refresh-staggering, and async-prefetch telemetry."""
        per_layer = [layer.stats() for layer in self.layers]
        phases = [layer.refresh_phase for layer in self.layers]
        return {
            "num_layers": len(self.layers),
            "offset": self.offset,
            "refresh_interval": self.layers[0].refresh_interval if self.layers else 1,
            "refresh_phase": phases,
            "refresh_phases": phases,
            "async_prefetch": all(layer.async_prefetch for layer in self.layers) if self.layers else False,
            "encrypt_l4": self.encrypt_l4,
            "refresh_count": sum(layer._refresh_count for layer in self.layers),
            "sync_refresh_count": sum(layer._sync_refresh_count for layer in self.layers),
            "async_prefetch_submits": sum(layer._async_prefetch_submits for layer in self.layers),
            "async_prefetch_hits": sum(layer._async_prefetch_hits for layer in self.layers),
            "async_prefetch_wait_ms": round(sum(layer._async_prefetch_wait_ms for layer in self.layers), 4),
            "hot_kv_bytes": self.hot_kv_bytes(),
            "working_set_bytes": self.working_set_bytes(),
            "resident_index_bytes": self.resident_index_bytes(),
            "gpu_kv_bytes": self.gpu_kv_bytes(),
            "host_bytes": self.host_bytes(),
            "ram_archive_capacity_bytes": self.ram_archive_capacity_bytes(),
            "blk_disk_bytes": self.blk_disk_bytes(),
            "box_disk_bytes": self.box_disk_bytes(),
            "sbox_disk_bytes": self.sbox_disk_bytes(),
            "disk_bytes": self.disk_bytes(),
            "sbox_size": self.layers[0].sbox_size if self.layers else 0,
            "box_index_mode": self.layers[0].box_index_mode if self.layers else "disk",
            "tier_policy": self.tier_policy,
            "active_tier": self.active_tier,
            "host_ram_budget_mib": self.host_ram_budget_mib,
            "use_o_direct": self.use_o_direct,
            "o_direct_active": self.o_direct_active,
            "layers": per_layer,
        }

    def truncate(self, n: int) -> None:
        """Roll all layers back to exactly `n` tokens, draining in-flight prefetches safely."""
        for layer in self.layers:
            layer.truncate(n)

    def flush(self) -> None:
        for layer in self.layers:
            layer.flush()

    def close(self) -> None:
        for layer in self.layers:
            layer.close()
        if self.disk_dir is not None and self.disk_dir.name.startswith("_ephemeral_"):
            try:
                self.disk_dir.rmdir()
            except OSError:
                pass

    def __enter__(self) -> "TorchHorizonMLASession":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def save_session(
        self,
        session_dir: str | Path,
        *,
        model_fingerprint: Optional[str | dict[str, Any]] = None,
        encryption_key: Optional[bytes | bytearray | memoryview | str] = None,
    ) -> Path:
        """Persist all layers to `session_dir` (single JSON + single O(1) hot_state + NVMe `.blk`/`.box`)."""
        sdir = Path(session_dir)
        sdir.mkdir(parents=True, exist_ok=True)
        if self.layers:
            offsets = {int(l.offset) for l in self.layers}
            if len(offsets) > 1:
                raise ValueError(
                    f"Refusing to save inconsistent multi-layer session: layer offsets disagree ({sorted(offsets)})."
                )
        meta_path = sdir / "session_meta.json"
        replacing = meta_path.exists()
        prev_root_files: list[str] = []
        if replacing:
            try:
                prev_env = json.loads(meta_path.read_text(encoding="utf-8"))
                if isinstance(prev_env, dict):
                    hf = prev_env.get("hot_state_file")
                    if isinstance(hf, str) and hf and not hf.startswith("gen_"):
                        prev_root_files.append(hf)
                    for pl in prev_env.get("layers", []):
                        if not isinstance(pl, dict):
                            continue
                        for fk in ("blk_file", "box_file", "sbox_file"):
                            fv_p = pl.get(fk)
                            if isinstance(fv_p, str) and fv_p and not fv_p.startswith("gen_"):
                                prev_root_files.append(fv_p)
            except Exception:
                prev_root_files = []
        gen_prefix: Optional[str] = f"gen_{uuid.uuid4().hex[:8]}" if replacing else None

        save_cipher: Optional[Any] = None
        owns_save_cipher = False
        force_reencrypt = False
        all_inplace_cold = all(
            l._can_export_inplace(sdir, file_stem=f"layer_{li:03d}", expected_layer_idx=li)
            for li, l in enumerate(self.layers)
        )

        if encryption_key is not None:
            from horizonkv.crypto import L4SessionCipher

            save_cipher = L4SessionCipher(master_key=encryption_key, ephemeral=False)
            owns_save_cipher = True
            force_reencrypt = True
            all_inplace_cold = False
        elif self.encrypt_l4:
            first_sc = next((l._session_cipher for l in self.layers if l._session_cipher is not None), None)
            if first_sc is None:
                raise RuntimeError("Encrypted L4 session has already been closed / crypto-shredded.")
            if first_sc.ephemeral:
                raise ValueError(
                    "Refusing to persist an ephemeral-key encrypted L4 session without an explicit "
                    "persistent `encryption_key` (ephemeral keys are crypto-shredded on close())."
                )
            all_same_inplace = all_inplace_cold and all(l._session_cipher is first_sc for l in self.layers)
            if all_same_inplace:
                save_cipher = first_sc
            else:
                save_cipher = first_sc.spawn_resalted()
                owns_save_cipher = True
                force_reencrypt = True
                all_inplace_cold = False

        cold_rel_prefix = None if all_inplace_cold else gen_prefix
        committed = False
        try:
            layer_metas: list[dict[str, Any]] = []
            all_hot: list[dict[str, torch.Tensor]] = []

            def _export_sess_layer(li_layer: tuple[int, TorchHorizonMLACache]) -> tuple[int, dict[str, Any], dict[str, torch.Tensor]]:
                li, layer = li_layer
                dst_lc = save_cipher.for_layer(li) if save_cipher is not None else None
                lmeta, lhot = layer._export_layer_state(
                    sdir,
                    file_stem=f"layer_{li:03d}",
                    dst_layer_cipher=dst_lc,
                    force_reencrypt=force_reencrypt,
                    rel_prefix=cold_rel_prefix,
                )
                lmeta["layer_idx"] = li
                return li, lmeta, lhot

            if len(self.layers) > 1:
                with concurrent.futures.ThreadPoolExecutor(
                    max_workers=min(4, len(self.layers)), thread_name_prefix="hkv-sess-save"
                ) as ex:
                    results = list(ex.map(_export_sess_layer, enumerate(self.layers)))
                results.sort(key=lambda r: r[0])
                for _, lmeta, lhot in results:
                    layer_metas.append(lmeta)
                    all_hot.append(lhot)
            else:
                for li, layer in enumerate(self.layers):
                    _, lmeta, lhot = _export_sess_layer((li, layer))
                    layer_metas.append(lmeta)
                    all_hot.append(lhot)

            hot_file, hot_save_id, hot_sha256 = _save_hot_state(
                all_hot, sdir, save_cipher, rel_prefix=gen_prefix
            )

            envelope: dict[str, Any] = {
                "format_version": 1,
                "session_type": "multi_layer",
                "num_layers": len(self.layers),
                "total_tokens": self.offset,
                "hot_state_file": hot_file,
                "layers": layer_metas,
            }
            if model_fingerprint is not None:
                from horizonkv.handoff import normalize_model_fingerprint

                norm_fp = normalize_model_fingerprint(model_fingerprint)
                envelope["model_fingerprint"] = norm_fp
                envelope["model_hash"] = norm_fp["sha256"]
            if hot_save_id is not None:
                envelope["hot_state_save_id"] = hot_save_id
            if hot_sha256 is not None:
                envelope["hot_state_sha256"] = hot_sha256
            if save_cipher is not None:
                enc_meta = save_cipher.make_metadata()
                envelope["encryption"] = enc_meta
                enc_meta["manifest_mac_hex"] = save_cipher.sign_manifest(
                    _canonical_manifest_bytes(envelope)
                )
            _atomic_write_text(meta_path, json.dumps(envelope, indent=2))
            committed = True
            if all_inplace_cold and self.layers:
                inplace_pin: Optional[SessionGenerationPin] = None
                for lyr in self.layers:
                    if lyr._base_readonly and getattr(lyr, "_gen_pin", None) is None:
                        if inplace_pin is None:
                            inplace_pin = SessionGenerationPin(sdir, "")
                        lyr._gen_pin = inplace_pin.retain()
                if inplace_pin is not None:
                    inplace_pin.release()
            keep_rels = [hot_file]
            for lm_k in layer_metas:
                for fk in ("blk_file", "box_file", "sbox_file"):
                    if isinstance(lm_k.get(fk), str):
                        keep_rels.append(str(lm_k[fk]))
            reclaim_superseded_generations(
                sdir,
                active_gen=gen_prefix or "",
                prev_root_files=prev_root_files,
                keep_rel_paths=keep_rels,
            )
            return sdir
        except Exception:
            if (not committed) and gen_prefix is not None:
                shutil.rmtree(sdir / gen_prefix, ignore_errors=True)
            raise
        finally:
            if owns_save_cipher and save_cipher is not None:
                save_cipher.release()

    @classmethod
    def load_session(
        cls,
        session_dir: str | Path,
        *,
        device: str | torch.device = "cpu",
        dtype: Optional[torch.dtype] = None,
        refresh_interval: Optional[int] = None,
        refresh_phase: Optional[int] = None,
        async_prefetch: Optional[bool] = None,
        box_scan_device: Optional[str] = None,
        score_device: Optional[str] = None,
        evict_box_page_cache: Optional[bool] = None,
        box_index_mode: Optional[str] = None,
        sbox_top_superboxes: Optional[int] = None,
        tier_policy: str = "nvme",
        host_ram_budget_mib: Optional[float] = None,
        use_o_direct: bool | str = False,
        unlink_on_close: bool = False,
        expected_model_fingerprint: Optional[str | dict[str, Any]] = None,
        encryption_key: Optional[bytes | bytearray | memoryview | str] = None,
        require_encryption: bool = False,
    ) -> "TorchHorizonMLASession":
        """Resume a persisted multi-layer MLA session from cold NVMe in milliseconds (zero re-prefill)."""
        norm_policy = _normalize_tier_policy(tier_policy)
        norm_budget = _normalize_host_ram_budget_mib(host_ram_budget_mib)
        norm_o_direct = _normalize_use_o_direct(use_o_direct)
        sdir = Path(session_dir)
        meta_path = sdir / "session_meta.json"
        if not meta_path.exists():
            raise FileNotFoundError(f"No session_meta.json found in {sdir}")
        envelope = json.loads(meta_path.read_text(encoding="utf-8"))
        _require_session_format_version(envelope, sdir)
        from horizonkv.handoff import require_session_model_fingerprint

        require_session_model_fingerprint(envelope, sdir, expected_model_fingerprint)
        if envelope.get("session_type") != "multi_layer":
            raise ValueError(
                f"Expected multi_layer session in {sdir}, found {envelope.get('session_type')!r}."
            )
        enc_meta = envelope.get("encryption")
        sc: Optional[Any] = None
        if enc_meta is not None:
            from horizonkv.crypto import L4IntegrityError, L4SessionCipher

            if encryption_key is None:
                raise L4IntegrityError(
                    f"Session in {sdir} is AES-256-GCM encrypted; pass `encryption_key=...` to load_session()."
                )
            sc = L4SessionCipher.from_metadata(enc_meta, encryption_key)
        elif encryption_key is not None or require_encryption:
            from horizonkv.crypto import L4IntegrityError

            raise L4IntegrityError(
                f"Session in {sdir} is unencrypted, refusing downgrade "
                "(encryption_key supplied or require_encryption=True)."
            )

        loaded_gen = extract_generation_name(
            [str(envelope.get("hot_state_file", ""))]
            + [str(lm.get("blk_file", "")) for lm in envelope.get("layers", []) if isinstance(lm, dict)]
        )
        gen_pin: Optional[SessionGenerationPin] = SessionGenerationPin(sdir, loaded_gen)
        try:
            if sc is not None:
                sc.verify_manifest(_canonical_manifest_bytes(envelope), enc_meta.get("manifest_mac_hex", ""))
            all_hot: list[dict[str, torch.Tensor]] = _load_hot_state(
                sdir,
                envelope["hot_state_file"],
                sc,
                expected_save_id=envelope.get("hot_state_save_id"),
                expected_sha256=envelope.get("hot_state_sha256"),
            )
            layer_metas: list[dict[str, Any]] = envelope["layers"]
            if len(layer_metas) != len(all_hot):
                raise ValueError(
                    f"Corrupt multi_layer session in {sdir}: "
                    f"{len(layer_metas)} layer metas != {len(all_hot)} hot state entries."
                )
            if layer_metas:
                meta_offsets = {int(lm["offset"]) for lm in layer_metas}
                if len(meta_offsets) > 1:
                    raise ValueError(
                        f"Refusing to load inconsistent multi_layer session in {sdir}: "
                        f"layer offsets disagree ({sorted(meta_offsets)})."
                    )
            if not layer_metas:
                return cls(
                    num_layers=0,
                    device=device,
                    dtype=dtype if dtype is not None else torch.bfloat16,
                    disk_dir=sdir,
                    tier_policy=norm_policy,
                    host_ram_budget_mib=norm_budget,
                    use_o_direct=norm_o_direct,
                    unlink_on_close=unlink_on_close,
                    _layers=[],
                )
            n_layers = len(layer_metas)
            per_layer_budget_mib = (
                norm_budget / max(1, n_layers) if norm_budget is not None else None
            )
            layers: list[TorchHorizonMLACache] = []
            try:
                for li, (lmeta, lhot) in enumerate(zip(layer_metas, all_hot)):
                    eff_ri = (
                        int(lmeta.get("refresh_interval", 16))
                        if refresh_interval is None
                        else max(1, int(refresh_interval))
                    )
                    if refresh_phase is not None:
                        eff_phase = _staggered_refresh_phase(li, n_layers, eff_ri, base_phase=refresh_phase)
                    elif "refresh_phase" in lmeta and refresh_interval is None:
                        eff_phase = int(lmeta["refresh_phase"])
                    else:
                        eff_phase = _staggered_refresh_phase(li, n_layers, eff_ri, base_phase=0)
                    lyr = TorchHorizonMLACache._from_exported_layer(
                        sdir,
                        lmeta,
                        lhot,
                        device=device,
                        dtype=dtype,
                        refresh_interval=eff_ri,
                        refresh_phase=eff_phase,
                        async_prefetch=async_prefetch,
                        box_scan_device=box_scan_device,
                        score_device=score_device,
                        evict_box_page_cache=evict_box_page_cache,
                        box_index_mode=box_index_mode,
                        sbox_top_superboxes=sbox_top_superboxes,
                        tier_policy=norm_policy,
                        host_ram_budget_mib=per_layer_budget_mib,
                        use_o_direct=norm_o_direct,
                        unlink_on_close=unlink_on_close,
                        _session_cipher=sc,
                        _layer_cipher=sc.for_layer(li) if sc is not None else None,
                    )
                    lyr._gen_pin = gen_pin.retain()
                    layers.append(lyr)
            except Exception:
                for lyr in layers:
                    try:
                        lyr.close()
                    except Exception:
                        pass
                raise
        finally:
            if gen_pin is not None:
                gen_pin.release()
            if sc is not None:
                sc.release()
        # If a mid-decode session (e.g. v0.2.1) was saved with lock-step dec_age == 0 across all layers,
        # re-stagger active working-set ages so resumed decode avoids thundering-herd refreshes!
        if (
            n_layers > 1
            and all(lyr._dec_c is not None and lyr._dec_age == 0 and lyr.refresh_interval > 1 for lyr in layers)
        ):
            for lyr in layers:
                if lyr.refresh_phase > 0:
                    lyr._dec_age = 1 + ((lyr.refresh_interval - lyr.refresh_phase) % lyr.refresh_interval)
        first = layer_metas[0]
        return cls(
            num_layers=len(layers),
            kv_lora_rank=int(first["kv_lora_rank"]),
            qk_rope_head_dim=int(first["qk_rope_head_dim"]),
            device=device,
            dtype=_str_to_dtype(first["dtype"]) if dtype is None else dtype,
            disk_dir=sdir,
            tier_policy=norm_policy,
            host_ram_budget_mib=norm_budget,
            use_o_direct=norm_o_direct,
            unlink_on_close=unlink_on_close,
            _layers=layers,
        )


# ---------------------------------------------------------------------------
# HuggingFace DeepSeek-V2 / V3 / R1 / Kimi-K2 Absorbed-MLA Attention Wrapper
# ---------------------------------------------------------------------------


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def _apply_rotary_pos_emb(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    unsqueeze_dim: int = 1,
) -> tuple[torch.Tensor, torch.Tensor]:
    cos = cos.to(device=q.device, dtype=q.dtype).unsqueeze(unsqueeze_dim)
    sin = sin.to(device=q.device, dtype=q.dtype).unsqueeze(unsqueeze_dim)
    q_embed = (q * cos) + (_rotate_half(q) * sin)
    k_embed = (k * cos) + (_rotate_half(k) * sin)
    return q_embed, k_embed


def _apply_rotary_pos_emb_interleave(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    unsqueeze_dim: int = 1,
) -> tuple[torch.Tensor, torch.Tensor]:
    cos = cos[..., : cos.shape[-1] // 2].to(device=q.device, dtype=q.dtype).unsqueeze(unsqueeze_dim)
    sin = sin[..., : sin.shape[-1] // 2].to(device=q.device, dtype=q.dtype).unsqueeze(unsqueeze_dim)
    q1, q2 = q[..., 0::2], q[..., 1::2]
    k1, k2 = k[..., 0::2], k[..., 1::2]
    q_embed = torch.cat([q1 * cos - q2 * sin, q2 * cos + q1 * sin], dim=-1)
    k_embed = torch.cat([k1 * cos - k2 * sin, k2 * cos + k1 * sin], dim=-1)
    return q_embed, k_embed


def _apply_rotary_emb_complex(
    xq: torch.Tensor,
    xk: torch.Tensor,
    freqs_cis: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    xq_ = torch.view_as_complex(xq.float().reshape(*xq.shape[:-1], -1, 2))
    xk_ = torch.view_as_complex(xk.float().reshape(*xk.shape[:-1], -1, 2))
    fc = freqs_cis.unsqueeze(1).to(device=xq_.device)
    xq_out = torch.view_as_real(xq_ * fc).flatten(3).type_as(xq)
    xk_out = torch.view_as_real(xk_ * fc).flatten(3).type_as(xk)
    return xq_out, xk_out


def is_hf_deepseek_mla(module: Any) -> bool:
    """Detect HuggingFace DeepSeek-V2 / V3 / R1 / Kimi-K2 MLA attention modules."""
    if isinstance(module, TorchHorizonMLAAttention):
        return True
    required = ("kv_a_proj_with_mqa", "kv_a_layernorm", "kv_b_proj", "o_proj")
    return all(hasattr(module, attr) for attr in required)


def _build_active_attention_mask(
    attention_mask: Optional[torch.Tensor],
    K_pos: torch.Tensor,
    *,
    q_start: int,
    q_len: int,
    past_offset: int,
    device: torch.device,
    chunk_len: Optional[int] = None,
) -> Optional[str | torch.Tensor]:
    """Map caller's 2D padding mask or 4D causal+padding mask onto active sparse key positions `K_pos`."""
    if attention_mask is None:
        return "causal" if q_len > 1 else None

    T = int(K_pos.shape[0])
    if T == 0:
        return None

    eff_chunk_len = int(q_len if chunk_len is None else chunk_len)
    k_pos_l = K_pos.to(device=device, dtype=torch.long)

    if attention_mask.ndim == 2:
        # 2D padding mask of shape (B=1, K_total) with 1/True=valid, 0/False=pad
        mask_1d = (attention_mask[0].to(device=device) != 0)
        k_total = int(mask_1d.shape[0])
        if k_total >= past_offset + eff_chunk_len:
            in_rng = (k_pos_l >= 0) & (k_pos_l < k_total)
            key_valid = torch.where(
                in_rng, mask_1d[k_pos_l.clamp(0, max(0, k_total - 1))], torch.zeros_like(in_rng)
            )
        elif k_total == eff_chunk_len and past_offset > 0:
            is_cur = (k_pos_l >= past_offset) & (k_pos_l < past_offset + k_total)
            cur_idx = (k_pos_l - past_offset).clamp(0, max(0, k_total - 1))
            key_valid = torch.where(is_cur, mask_1d[cur_idx], torch.ones_like(is_cur))
        elif k_total == q_len and past_offset > 0:
            cur_base = past_offset + q_start
            is_cur = (k_pos_l >= cur_base) & (k_pos_l < cur_base + k_total)
            cur_idx = (k_pos_l - cur_base).clamp(0, max(0, k_total - 1))
            key_valid = torch.where(is_cur, mask_1d[cur_idx], torch.ones_like(is_cur))
        else:
            in_rng = (k_pos_l >= 0) & (k_pos_l < k_total)
            key_valid = torch.where(
                in_rng, mask_1d[k_pos_l.clamp(0, max(0, k_total - 1))], torch.zeros_like(in_rng)
            )
        q_pos = torch.arange(
            past_offset + q_start, past_offset + q_start + q_len, device=device, dtype=torch.long
        )[:, None]
        causal = k_pos_l[None, :] <= q_pos
        return (causal & key_valid[None, :])[None, None, :, :]

    if attention_mask.ndim == 4:
        m4 = attention_mask.to(device=device)
        if m4.shape[-2] >= q_start + q_len:
            m4 = m4[:, :, q_start : q_start + q_len, :]
        k_mask_len = int(m4.shape[-1])
        max_pos = int(k_pos_l.max().item())
        if k_mask_len >= past_offset + eff_chunk_len:
            return m4[..., k_pos_l]
        if k_mask_len == eff_chunk_len and past_offset > 0:
            # Chunk-only 4D mask covering [past_offset, past_offset + eff_chunk_len);
            # past positions (< past_offset) remain unmasked while chunk positions use m4!
            is_cur = (k_pos_l >= past_offset) & (k_pos_l < past_offset + k_mask_len)
            cur_idx = (k_pos_l - past_offset).clamp(0, max(0, k_mask_len - 1))
            gathered = m4[..., cur_idx]
            if m4.dtype == torch.bool:
                return torch.where(is_cur[None, None, None, :], gathered, torch.ones_like(gathered))
            return torch.where(is_cur[None, None, None, :], gathered, torch.zeros_like(gathered))
        if k_mask_len == q_len and past_offset > 0:
            cur_base = past_offset + q_start
            is_cur = (k_pos_l >= cur_base) & (k_pos_l < cur_base + k_mask_len)
            cur_idx = (k_pos_l - cur_base).clamp(0, max(0, k_mask_len - 1))
            gathered = m4[..., cur_idx]
            if m4.dtype == torch.bool:
                return torch.where(is_cur[None, None, None, :], gathered, torch.ones_like(gathered))
            return torch.where(is_cur[None, None, None, :], gathered, torch.zeros_like(gathered))
        if max_pos < k_mask_len:
            return m4[..., k_pos_l]
        if k_mask_len == T:
            return m4
        raise ValueError(
            f"4D attention_mask key length {k_mask_len} cannot index active positions up to {max_pos}"
        )

    raise ValueError(f"Unsupported attention_mask rank {attention_mask.ndim}: expected 2D or 4D")


def _build_stateless_attention_mask(
    attention_mask: Optional[torch.Tensor],
    *,
    batch_size: int,
    seq_len: int,
    device: torch.device,
) -> Optional[str | torch.Tensor]:
    """Build exact causal + padding mask for stateless (`use_cache=False`) absorbed attention."""
    if attention_mask is None:
        return "causal" if seq_len > 1 else None
    if attention_mask.ndim == 2:
        key_valid = (attention_mask.to(device=device) != 0)  # (B, L)
        q_idx = torch.arange(seq_len, device=device, dtype=torch.long)[:, None]
        k_idx = torch.arange(seq_len, device=device, dtype=torch.long)[None, :]
        causal = (k_idx <= q_idx)[None, None, :, :]  # (1, 1, L, L)
        return causal & key_valid[:, None, None, :seq_len]
    if attention_mask.ndim == 4:
        return attention_mask.to(device=device)
    raise ValueError(f"Unsupported attention_mask rank {attention_mask.ndim}: expected 2D or 4D")


class TorchHorizonMLAAttention(nn.Module):
    """Drop-in absorbed-MLA wrapper around HF `DeepseekV2Attention` / `DeepseekV3Attention`.

    References all frozen projection weights directly (zero extra weight VRAM, zero
    retraining), executes attention strictly in compressed latent space (`W_UK` absorbed
    into `q_nope`, `W_UV` applied once after softmax), and backs KV state with an
    `O(1)`-VRAM + `O(1)`-Host-RAM persistent NVMe `TorchHorizonMLACache`.
    """

    def __init__(
        self,
        orig_attn: nn.Module,
        *,
        layer_cache: Optional[TorchHorizonMLACache] = None,
        layer_idx: Optional[int] = None,
        l4_query_max_len: int = 128,
        rotary_emb: Optional[nn.Module] = None,
        _default_to_layer_cache: bool = True,
    ):
        super().__init__()
        self.orig = orig_attn
        self.horizon_cache = layer_cache
        self.layer_idx = int(
            layer_idx if layer_idx is not None else getattr(orig_attn, "layer_idx", 0)
        )
        self.l4_query_max_len = int(l4_query_max_len)
        self.rotary_emb = rotary_emb if rotary_emb is not None else getattr(orig_attn, "rotary_emb", None)
        self._default_to_layer_cache = bool(_default_to_layer_cache)

        self.config = getattr(orig_attn, "config", None)
        self.num_heads = int(
            getattr(orig_attn, "num_heads", getattr(self.config, "num_attention_heads", 0))
        )
        self.q_lora_rank = getattr(orig_attn, "q_lora_rank", None)
        self.kv_lora_rank = int(getattr(orig_attn, "kv_lora_rank", self.orig.kv_b_proj.in_features))
        self.qk_nope_head_dim = int(getattr(orig_attn, "qk_nope_head_dim"))
        self.qk_rope_head_dim = int(getattr(orig_attn, "qk_rope_head_dim"))
        self.v_head_dim = int(getattr(orig_attn, "v_head_dim"))
        self.qk_head_dim = self.qk_nope_head_dim + self.qk_rope_head_dim
        self.scaling = float(
            getattr(
                orig_attn,
                "scaling",
                getattr(orig_attn, "softmax_scale", self.qk_head_dim ** (-0.5)),
            )
        )
        self.rope_interleave = bool(getattr(self.config, "rope_interleave", False))

    def _resolve_cache(
        self,
        cache: Any,
        past_key_values: Any,
        use_cache: Optional[bool],
    ) -> tuple[Optional[TorchHorizonMLACache], Optional[TorchHorizonMLASession]]:
        if use_cache is False:
            return None, None
        candidate = cache if cache is not None else past_key_values
        if candidate is not None:
            if isinstance(candidate, TorchHorizonMLACache):
                return candidate, None
            if isinstance(candidate, TorchHorizonMLASession):
                return candidate[self.layer_idx], candidate
            if isinstance(candidate, (list, tuple)) and self.layer_idx < len(candidate):
                elem = candidate[self.layer_idx]
                if isinstance(elem, TorchHorizonMLACache):
                    return elem, None
            raise TypeError(
                f"Unsupported cache type for TorchHorizonMLAAttention: {type(candidate).__name__}. "
                "Pass a TorchHorizonMLASession, TorchHorizonMLACache, or call the wrapped model."
            )
        if self._default_to_layer_cache and self.horizon_cache is not None:
            return self.horizon_cache, None
        return None, None

    def _extract_uk_uv(
        self,
    ) -> tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
        """Zero-copy views of `W_UK: (H, d_nope, r_kv)` and `W_UV: (H, d_v, r_kv)`."""
        w = self.orig.kv_b_proj.weight.view(
            self.num_heads, self.qk_nope_head_dim + self.v_head_dim, self.kv_lora_rank
        )
        w_uk = w[:, : self.qk_nope_head_dim, :]
        w_uv = w[:, self.qk_nope_head_dim :, :]
        b_uk: Optional[torch.Tensor] = None
        b_uv: Optional[torch.Tensor] = None
        if self.orig.kv_b_proj.bias is not None:
            b = self.orig.kv_b_proj.bias.view(
                self.num_heads, self.qk_nope_head_dim + self.v_head_dim
            )
            b_uk = b[:, : self.qk_nope_head_dim]
            b_uv = b[:, self.qk_nope_head_dim :]
        return w_uk, w_uv, b_uk, b_uv

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: Optional[tuple[torch.Tensor, torch.Tensor] | torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        cache: Any = None,
        past_key_values: Any = None,
        use_cache: Optional[bool] = None,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        B, L, _ = hidden_states.shape

        # Resolve cache BEFORE any computation or state mutation
        layer_cache, session_obj = self._resolve_cache(cache, past_key_values, use_cache)
        if layer_cache is not None and B != 1:
            raise NotImplementedError(
                f"HorizonKV Torch MLA currently supports batch_size == 1 only; received batch_size={B}"
            )

        # 1. Query projection -> (q_nope, q_pe)
        if self.q_lora_rank is None or getattr(self.orig, "q_a_proj", None) is None:
            q_states = self.orig.q_proj(hidden_states)
        else:
            q_states = self.orig.q_b_proj(
                self.orig.q_a_layernorm(self.orig.q_a_proj(hidden_states))
            )
        q_states = q_states.view(B, L, self.num_heads, self.qk_head_dim).transpose(1, 2)
        q_nope, q_pe = torch.split(q_states, [self.qk_nope_head_dim, self.qk_rope_head_dim], dim=-1)

        # 2. Compressed latent KV projection -> (c_KV, k_pe)
        compressed_kv = self.orig.kv_a_proj_with_mqa(hidden_states)
        kv_nope_raw, k_pe_raw = torch.split(
            compressed_kv, [self.kv_lora_rank, self.qk_rope_head_dim], dim=-1
        )
        c_kv = self.orig.kv_a_layernorm(kv_nope_raw)  # (B, L, r_kv)
        k_pe = k_pe_raw.unsqueeze(1)                  # (B, 1, L, d_rope)

        # 3. Rotary position embeddings (NEVER silently skip RoPE!)
        if position_embeddings is None:
            rot_mod = self.rotary_emb or getattr(self.orig, "rotary_emb", None)
            if rot_mod is None:
                raise ValueError(
                    "TorchHorizonMLAAttention.forward requires `position_embeddings` "
                    "(or an attached `rotary_emb` module); refusing to silently skip RoPE."
                )
            position_ids = kwargs.get("position_ids", None)
            if position_ids is None:
                past_seen = layer_cache.offset if layer_cache is not None else 0
                position_ids = torch.arange(
                    past_seen, past_seen + L, device=hidden_states.device, dtype=torch.long
                ).unsqueeze(0)
            position_embeddings = rot_mod(hidden_states, position_ids)

        if isinstance(position_embeddings, (tuple, list)) and len(position_embeddings) == 2:
            cos, sin = position_embeddings
            if self.rope_interleave:
                q_pe, k_pe = _apply_rotary_pos_emb_interleave(q_pe, k_pe, cos, sin)
            else:
                q_pe, k_pe = _apply_rotary_pos_emb(q_pe, k_pe, cos, sin)
        elif isinstance(position_embeddings, torch.Tensor):
            q_pe, k_pe = _apply_rotary_emb_complex(q_pe, k_pe, position_embeddings)
        else:
            raise TypeError(
                f"Unsupported position_embeddings type: {type(position_embeddings)!r}"
            )

        # 4. Exact absorbed query: q_nope_abs = q_nope @ W_UK  -> (B, H, L, r_kv)
        w_uk, w_uv, b_uk, b_uv = self._extract_uk_uv()
        q_nope_abs = torch.matmul(q_nope.to(w_uk.dtype), w_uk).to(q_nope.dtype)

        # 5. Fetch active O(1) GPU L0/L1_hot + NVMe L4 cold latents and run absorbed attention.
        # Inside _hkv_wrapped_forward, ALWAYS honor the caller's exact mask stored on the session
        # so HF eager `create_causal_mask` 4D tensors never override padding masks or break causality!
        if session_obj is not None and getattr(session_obj, "_in_hkv_wrapped_forward", False):
            eff_attn_mask = getattr(session_obj, "_active_attention_mask", None)
        else:
            eff_attn_mask = attention_mask
            if eff_attn_mask is None and session_obj is not None:
                eff_attn_mask = getattr(session_obj, "_active_attention_mask", None)

        if layer_cache is not None:
            past_offset = layer_cache.offset
            c_cur = c_kv[0]       # (L, r_kv)
            pe_cur = k_pe[0, 0]   # (L, d_rope)

            # For 2D token-level padding masks, zero padded tokens before storing so they
            # never inflate L4 box bounds or displace real tokens during cold retrieval.
            kpm_1d: Optional[torch.Tensor] = None
            c_cur_store = c_cur
            pe_cur_store = pe_cur
            if eff_attn_mask is not None and eff_attn_mask.ndim == 2:
                mask_bool = (eff_attn_mask[0].to(device=c_cur.device) != 0)
                if not bool(mask_bool.all().item()):
                    cur_end = past_offset + L
                    if int(mask_bool.shape[0]) >= cur_end:
                        kpm_1d = mask_bool
                        cur_valid = mask_bool[past_offset:cur_end]
                    elif int(mask_bool.shape[0]) == L:
                        cur_valid = mask_bool
                    else:
                        kpm_1d = mask_bool
                        cur_valid = None
                    if cur_valid is not None and not bool(cur_valid.all().item()):
                        c_cur_store = torch.where(cur_valid[:, None], c_cur, torch.zeros_like(c_cur))
                        pe_cur_store = torch.where(cur_valid[:, None], pe_cur, torch.zeros_like(pe_cur))

            need_pos = eff_attn_mask is not None
            tile_sz = self.l4_query_max_len
            if tile_sz > 0 and L > tile_sz:
                # Always tile large chunks (including first prefill when _n_cold == 0!) so
                # score matrices stay O(H * tile_sz * L) instead of quadratic O(H * L^2)!
                out_subs: list[torch.Tensor] = []
                for s0 in range(0, L, tile_sz):
                    s1 = min(s0 + tile_sz, L)
                    q_sub_abs = q_nope_abs[:, :, s0:s1]
                    q_sub_pe = q_pe[:, :, s0:s1]
                    fetched = layer_cache.fetch_active_latents(
                        q_sub_abs[0],
                        q_sub_pe[0],
                        c_cur_store[:s1],
                        pe_cur_store[:s1],
                        query_l4=True,
                        return_positions=need_pos,
                        key_padding_mask=kpm_1d,
                    )
                    if need_pos:
                        K_c, K_pe, K_pos = fetched
                        sub_mask = _build_active_attention_mask(
                            eff_attn_mask,
                            K_pos,
                            q_start=s0,
                            q_len=s1 - s0,
                            past_offset=past_offset,
                            device=q_nope_abs.device,
                            chunk_len=L,
                        )
                    else:
                        K_c, K_pe = fetched
                        sub_mask = "causal" if (s1 - s0) > 1 else None
                    out_subs.append(
                        torch_mla_absorbed_attention(
                            q_sub_abs,
                            q_sub_pe,
                            K_c,
                            K_pe,
                            scale=self.scaling,
                            mask=sub_mask,
                        )
                    )
                out_latent = torch.cat(out_subs, dim=2)
            else:
                fetched = layer_cache.fetch_active_latents(
                    q_nope_abs[0],
                    q_pe[0],
                    c_cur_store,
                    pe_cur_store,
                    query_l4=True,
                    return_positions=need_pos,
                    key_padding_mask=kpm_1d,
                )
                if need_pos:
                    K_c, K_pe, K_pos = fetched
                    active_mask = _build_active_attention_mask(
                        eff_attn_mask,
                        K_pos,
                        q_start=0,
                        q_len=L,
                        past_offset=past_offset,
                        device=q_nope_abs.device,
                        chunk_len=L,
                    )
                else:
                    K_c, K_pe = fetched
                    active_mask = "causal" if L > 1 else None
                lat_res = (
                    layer_cache.get_active_latent_residual(q_nope_abs, q_pe, scale=self.scaling)
                    if (layer_cache.value_residual and L == 1 and eff_attn_mask is None and layer_cache._n_cold > 0)
                    else None
                )
                out_latent = torch_mla_absorbed_attention(
                    q_nope_abs,
                    q_pe,
                    K_c,
                    K_pe,
                    scale=self.scaling,
                    mask=active_mask,
                    latent_residual=lat_res,
                )
            layer_cache.update(c_cur_store, pe_cur_store)
        else:
            # Stateless exact absorbed MLA (`use_cache=False` or no cache attached)
            stateless_mask = _build_stateless_attention_mask(
                eff_attn_mask, batch_size=B, seq_len=L, device=q_nope_abs.device
            )
            out_latent = torch_mla_absorbed_attention(
                q_nope_abs,
                q_pe,
                c_kv.unsqueeze(1),
                k_pe,
                scale=self.scaling,
                mask=stateless_mask,
            )
        del b_uk  # constant logit bias cancels identically inside softmax!

        # 6. Project latent output through W_UV -> (B, H, L, d_v), then o_proj
        attn_out = torch.matmul(out_latent.to(w_uv.dtype), w_uv.transpose(-1, -2))
        if b_uv is not None:
            attn_out = attn_out + b_uv[None, :, None, :]
        attn_out = attn_out.transpose(1, 2).reshape(B, L, self.num_heads * self.v_head_dim).contiguous()
        output = self.orig.o_proj(attn_out.to(hidden_states.dtype))
        return output, None


def _clone_ephemeral_session(template: TorchHorizonMLASession) -> TorchHorizonMLASession:
    """Create a fresh ephemeral session matching `template`'s configuration (preserving NVMe `disk_dir` in an isolated subdir)."""
    if not template.layers:
        return TorchHorizonMLASession(num_layers=0)
    ref = template.layers[0]
    eph_disk_dir: Optional[Path] = None
    if template.disk_dir is not None:
        eph_disk_dir = template.disk_dir / f"_ephemeral_{uuid.uuid4().hex[:8]}"
    return TorchHorizonMLASession(
        num_layers=len(template.layers),
        kv_lora_rank=ref.d_c,
        qk_rope_head_dim=ref.d_pe,
        sink=ref.sink,
        hot_window=ref.hot_window,
        device=ref.device,
        dtype=ref.dtype,
        disk_dir=eph_disk_dir,
        pin_memory=ref.pin_memory,
        box_block_size=ref.box_block_size,
        box_top_blocks=ref.box_top_blocks,
        top_tokens=ref.top_tokens,
        k_per_query=ref.k_per_query,
        expand_lo=ref.expand_lo,
        expand_hi=ref.expand_hi,
        max_l4_tokens=ref.max_l4_tokens,
        max_cand_blocks=ref.max_cand_blocks,
        refresh_interval=ref.refresh_interval,
        refresh_phase=ref.refresh_phase,
        async_prefetch=ref.async_prefetch,
        box_scan_device=ref.box_scan_device,
        score_device=ref.score_device,
        evict_box_page_cache=ref.evict_box_page_cache,
        sbox_size=ref.sbox_size,
        box_index_mode=ref._box_index_mode_config,
        sbox_top_superboxes=ref.sbox_top_superboxes,
        tier_policy=ref.tier_policy,
        host_ram_budget_mib=template.host_ram_budget_mib,
        use_o_direct=ref.use_o_direct,
        unlink_on_close=True,
        encrypt_l4=ref.encrypt_l4,
        value_residual=ref.value_residual,
        cold_quant=ref.cold_quant,
        encryption_key=(
            ref._session_cipher._master_key
            if (
                ref._session_cipher is not None
                and not ref._session_cipher.ephemeral
                and not ref._session_cipher.is_shredded
            )
            else None
        ),
    )


def _install_hf_model_forward_wrapper(
    target: nn.Module,
    session: TorchHorizonMLASession,
) -> None:
    """Idempotently wrap `target.forward` so HF `use_cache`, implicit cache creation,
    2D/4D `attention_mask`, and `batch_size > 1` validation behave with 100% HF parity."""
    target._hkv_session_template = session
    if hasattr(target, "_hkv_orig_forward"):
        return

    orig_forward = target.forward
    target._hkv_orig_forward = orig_forward
    sig = inspect.signature(orig_forward)
    sig_params = sig.parameters
    cache_param = "cache" if "cache" in sig_params else (
        "past_key_values" if "past_key_values" in sig_params else None
    )
    var_kw_name: Optional[str] = None
    for pname, p in sig_params.items():
        if p.kind == inspect.Parameter.VAR_KEYWORD:
            var_kw_name = pname
            break

    def _is_empty_hf_dynamic_cache(obj: Any) -> bool:
        return (
            obj is not None
            and not isinstance(obj, (TorchHorizonMLASession, TorchHorizonMLACache))
            and obj.__class__.__name__ == "DynamicCache"
            and hasattr(obj, "get_seq_length")
            and int(obj.get_seq_length()) == 0
        )

    def _hkv_wrapped_forward(*args: Any, **kwargs: Any) -> Any:
        bound = sig.bind_partial(*args, **kwargs)
        var_kw: dict[str, Any] = bound.arguments.get(var_kw_name, {}) if var_kw_name else {}

        # Extract cache / past_key_values regardless of Transformers 4.x vs 5.x signature
        passed_cache = None
        if "cache" in bound.arguments and bound.arguments["cache"] is not None:
            passed_cache = bound.arguments["cache"]
        elif "past_key_values" in bound.arguments and bound.arguments["past_key_values"] is not None:
            passed_cache = bound.arguments["past_key_values"]
        elif var_kw.get("cache") is not None:
            passed_cache = var_kw["cache"]
        elif var_kw.get("past_key_values") is not None:
            passed_cache = var_kw["past_key_values"]

        use_cache_arg = bound.arguments.get("use_cache", None)
        if use_cache_arg is None and var_kw_name:
            use_cache_arg = var_kw.get("use_cache", None)

        if use_cache_arg is False:
            eff_use_cache = False
        elif use_cache_arg is True:
            eff_use_cache = True
        else:
            if isinstance(passed_cache, (TorchHorizonMLASession, TorchHorizonMLACache)):
                eff_use_cache = True
            else:
                eff_use_cache = bool(getattr(getattr(target, "config", None), "use_cache", False))

        active_session: Optional[TorchHorizonMLASession] = None
        if eff_use_cache:
            # Validate batch_size == 1 BEFORE touching any cache state
            inp = bound.arguments.get("input_ids", None)
            if inp is None:
                inp = bound.arguments.get("inputs_embeds", None)
            if isinstance(inp, torch.Tensor) and inp.ndim >= 1 and int(inp.shape[0]) != 1:
                raise NotImplementedError(
                    f"HorizonKV Torch MLA currently supports batch_size == 1 only; "
                    f"received batch_size={int(inp.shape[0])}"
                )

            if passed_cache is None or _is_empty_hf_dynamic_cache(passed_cache):
                fresh = _clone_ephemeral_session(target._hkv_session_template)
                if cache_param is not None:
                    bound.arguments[cache_param] = fresh
                if var_kw_name and var_kw_name in bound.arguments:
                    bound.arguments[var_kw_name].pop("cache", None)
                    bound.arguments[var_kw_name].pop("past_key_values", None)
                active_session = fresh
            elif isinstance(passed_cache, TorchHorizonMLASession):
                active_session = passed_cache
                if cache_param is not None and bound.arguments.get(cache_param) is None:
                    bound.arguments[cache_param] = active_session
                    if var_kw_name and var_kw_name in bound.arguments:
                        bound.arguments[var_kw_name].pop("cache", None)
                        bound.arguments[var_kw_name].pop("past_key_values", None)
        else:
            # use_cache=False: guarantee stateless execution, zero cache mutation,
            # unshifted RoPE positions, and None returned cache even if caller passed a non-empty session!
            if "use_cache" in sig_params:
                bound.arguments["use_cache"] = False
            if cache_param is not None:
                bound.arguments[cache_param] = None
            if "cache" in bound.arguments:
                bound.arguments["cache"] = None
            if "past_key_values" in bound.arguments:
                bound.arguments["past_key_values"] = None
            if var_kw_name and var_kw_name in bound.arguments:
                bound.arguments[var_kw_name].pop("cache", None)
                bound.arguments[var_kw_name].pop("past_key_values", None)

        def _dispatch() -> Any:
            call_args: list[Any] = []
            call_kwargs: dict[str, Any] = {}
            for pname, pval in bound.arguments.items():
                param = sig_params[pname]
                if param.kind == inspect.Parameter.POSITIONAL_ONLY:
                    call_args.append(pval)
                elif param.kind == inspect.Parameter.VAR_POSITIONAL:
                    call_args.extend(pval)
                elif param.kind == inspect.Parameter.VAR_KEYWORD:
                    call_kwargs.update(pval)
                else:
                    call_kwargs[pname] = pval
            return orig_forward(*call_args, **call_kwargs)

        # Carry caller's exact attention_mask (including None) directly to TorchHorizonMLAAttention
        # and flag `_in_hkv_wrapped_forward=True` so HF's eager `create_causal_mask` 4D tensor NEVER
        # overrides caller padding masks or breaks causality!
        raw_attn_mask = bound.arguments.get("attention_mask", None)
        if raw_attn_mask is None and var_kw_name:
            raw_attn_mask = var_kw.get("attention_mask", None)
        if active_session is not None:
            prev_mask = getattr(active_session, "_active_attention_mask", None)
            prev_in_fwd = getattr(active_session, "_in_hkv_wrapped_forward", False)
            active_session._active_attention_mask = raw_attn_mask
            active_session._in_hkv_wrapped_forward = True
            if "attention_mask" in sig_params:
                bound.arguments["attention_mask"] = None
            if var_kw_name and var_kw_name in bound.arguments:
                bound.arguments[var_kw_name].pop("attention_mask", None)
            try:
                return _dispatch()
            finally:
                active_session._active_attention_mask = prev_mask
                active_session._in_hkv_wrapped_forward = prev_in_fwd

        return _dispatch()

    target.forward = _hkv_wrapped_forward  # type: ignore[method-assign]


def _discover_mla_parent_slots(model: nn.Module) -> list[tuple[nn.Module, str, nn.Module]]:
    """Find all `(parent_module, attr_name, attn_module)` MLA layers in layer order."""
    slots: list[tuple[nn.Module, str, nn.Module]] = []
    # Prefer canonical HF decoder layer list order if present
    layers = getattr(model, "layers", None)
    if layers is None and hasattr(model, "model"):
        layers = getattr(model.model, "layers", None)
    if layers is not None:
        for layer in layers:
            attn = getattr(layer, "self_attn", None)
            if attn is not None and is_hf_deepseek_mla(attn):
                slots.append((layer, "self_attn", attn))
        if slots:
            return slots

    # Generic fallback traversal for custom model wrappers
    for _, mod in model.named_modules():
        for child_name, child in mod.named_children():
            if is_hf_deepseek_mla(child):
                slots.append((mod, child_name, child))
    return slots


def wrap_hf_deepseek_mla(
    model: nn.Module,
    *,
    session_dir: Optional[str | Path] = None,
    disk_dir: Optional[str | Path] = None,
    sink: int = 16,
    hot_window: int = 512,
    device: Optional[str | torch.device] = None,
    dtype: Optional[torch.dtype] = None,
    pin_memory: bool = True,
    box_block_size: int = 16,
    box_top_blocks: int = 48,
    top_tokens: int = 256,
    k_per_query: int = 32,
    expand_lo: int = -1,
    expand_hi: int = 4,
    max_l4_tokens: int = 2048,
    max_cand_blocks: int = 0,
    refresh_interval: int = 16,
    refresh_phase: int = 0,
    async_prefetch: bool = True,
    box_scan_device: str = "auto",
    score_device: str = "auto",
    evict_box_page_cache: bool = True,
    sbox_size: int = 8,
    box_index_mode: str = "disk",
    sbox_top_superboxes: int = 0,
    tier_policy: str = "nvme",
    host_ram_budget_mib: Optional[float] = None,
    use_o_direct: bool | str = False,
    l4_query_max_len: int = 128,
    unlink_on_close: bool = True,
    encrypt_l4: bool = False,
    encryption_key: Optional[bytes | bytearray | memoryview | str] = None,
    value_residual: bool = False,
    cold_quant: str = "int8",
    resume: bool = False,
    overwrite: bool = False,
) -> TorchHorizonMLASession:
    """Wrap all HuggingFace `DeepseekV2Attention` / `DeepseekV3Attention` (DeepSeek-V2 / V3 / R1 / Kimi-K2 MLA)
    layers in-place.

    Attaches a persistent multi-layer `TorchHorizonMLASession` as `model.horizon_mla_session`
    and returns it. If `resume=True` and `session_dir` contains a saved session, reloads it
    from cold NVMe in milliseconds with zero re-prefill. Refuses to silently truncate an
    existing saved session unless `overwrite=True` is explicitly passed.
    """
    slots = _discover_mla_parent_slots(model)
    if not slots:
        raise ValueError(
            "No HuggingFace DeepSeek MLA attention modules (`kv_a_proj_with_mqa`, "
            "`kv_a_layernorm`, `kv_b_proj`, `o_proj`) found on model."
        )

    first_attn = slots[0][2]
    orig_first = first_attn.orig if isinstance(first_attn, TorchHorizonMLAAttention) else first_attn
    ref_param = orig_first.kv_b_proj.weight
    eff_device = torch.device(device) if device is not None else ref_param.device
    eff_dtype = dtype if dtype is not None else ref_param.dtype
    kv_lora_rank = int(getattr(orig_first, "kv_lora_rank", orig_first.kv_b_proj.in_features))
    qk_rope_head_dim = int(getattr(orig_first, "qk_rope_head_dim"))

    eff_dir = session_dir if session_dir is not None else disk_dir
    has_existing_session = eff_dir is not None and (Path(eff_dir) / "session_meta.json").exists()
    if resume and has_existing_session:
        session = TorchHorizonMLASession.load_session(
            eff_dir,
            device=eff_device,
            dtype=eff_dtype,
            refresh_interval=refresh_interval,
            refresh_phase=refresh_phase,
            async_prefetch=async_prefetch,
            box_scan_device=box_scan_device,
            score_device=score_device,
            evict_box_page_cache=evict_box_page_cache,
            box_index_mode=box_index_mode,
            sbox_top_superboxes=sbox_top_superboxes,
            tier_policy=tier_policy,
            host_ram_budget_mib=host_ram_budget_mib,
            use_o_direct=use_o_direct,
            unlink_on_close=False,
            encryption_key=encryption_key,
        )
        if encrypt_l4 and not session.encrypt_l4:
            session.close()
            from horizonkv.crypto import L4IntegrityError

            raise L4IntegrityError(
                f"Caller requested `encrypt_l4=True`, but persisted session at {eff_dir} is unencrypted."
            )
        if len(session) != len(slots):
            session.close()
            raise ValueError(
                f"Persisted session has {len(session)} layers, but model has {len(slots)} MLA layers."
            )
        for li, (_, _, slot_attn) in enumerate(slots):
            orig_l = slot_attn.orig if isinstance(slot_attn, TorchHorizonMLAAttention) else slot_attn
            exp_dc = int(getattr(orig_l, "kv_lora_rank", orig_l.kv_b_proj.in_features))
            exp_dpe = int(getattr(orig_l, "qk_rope_head_dim"))
            if session[li].d_c != exp_dc or session[li].d_pe != exp_dpe:
                got_dc, got_dpe = session[li].d_c, session[li].d_pe
                session.close()
                raise ValueError(
                    f"Persisted session layer {li} geometry mismatch: session has "
                    f"(kv_lora_rank={got_dc}, qk_rope_head_dim={got_dpe}), "
                    f"but model expects ({exp_dc}, {exp_dpe})."
                )
    else:
        if has_existing_session and not overwrite:
            raise FileExistsError(
                f"Existing persisted MLA session found at {eff_dir}. "
                "Pass `resume=True` to cold-resume it, or `overwrite=True` to explicitly overwrite it."
            )
        session = TorchHorizonMLASession(
            num_layers=len(slots),
            kv_lora_rank=kv_lora_rank,
            qk_rope_head_dim=qk_rope_head_dim,
            sink=sink,
            hot_window=hot_window,
            device=eff_device,
            dtype=eff_dtype,
            disk_dir=eff_dir,
            pin_memory=pin_memory,
            box_block_size=box_block_size,
            box_top_blocks=box_top_blocks,
            top_tokens=top_tokens,
            k_per_query=k_per_query,
            expand_lo=expand_lo,
            expand_hi=expand_hi,
            max_l4_tokens=max_l4_tokens,
            max_cand_blocks=max_cand_blocks,
            refresh_interval=refresh_interval,
            refresh_phase=refresh_phase,
            async_prefetch=async_prefetch,
            box_scan_device=box_scan_device,
            score_device=score_device,
            evict_box_page_cache=evict_box_page_cache,
            sbox_size=sbox_size,
            box_index_mode=box_index_mode,
            sbox_top_superboxes=sbox_top_superboxes,
            tier_policy=tier_policy,
            host_ram_budget_mib=host_ram_budget_mib,
            use_o_direct=use_o_direct,
            unlink_on_close=unlink_on_close if session_dir is None else False,
            encrypt_l4=encrypt_l4,
            encryption_key=encryption_key,
            value_residual=bool(value_residual),
            cold_quant=cold_quant,
        )

    inner_model = getattr(model, "model", None)
    rotary_emb = getattr(model, "rotary_emb", None)
    if rotary_emb is None and inner_model is not None:
        rotary_emb = getattr(inner_model, "rotary_emb", None)

    for li, (parent, attr_name, attn_mod) in enumerate(slots):
        orig = attn_mod.orig if isinstance(attn_mod, TorchHorizonMLAAttention) else attn_mod
        wrapped = TorchHorizonMLAAttention(
            orig,
            layer_cache=session[li],
            layer_idx=li,
            l4_query_max_len=l4_query_max_len,
            rotary_emb=rotary_emb,
            _default_to_layer_cache=False,
        )
        setattr(parent, attr_name, wrapped)

    # Wrap base model forward (idempotently) when wrapping a full HF model
    forward_target: Optional[nn.Module] = None
    if inner_model is not None and hasattr(inner_model, "layers") and hasattr(inner_model, "forward"):
        forward_target = inner_model
    elif hasattr(model, "layers") and hasattr(model, "forward"):
        forward_target = model
    if forward_target is not None:
        _install_hf_model_forward_wrapper(forward_target, session)

    model.horizon_mla_session = session
    return session


def _slice_position_embeddings(
    pos_emb: Any,
    s0: int,
    s1: int,
) -> Any:
    """Slice precomputed rotary embeddings (either `(cos, sin)` tuple or complex tensor) to `[s0:s1]`."""
    if isinstance(pos_emb, (tuple, list)) and len(pos_emb) == 2:
        cos, sin = pos_emb
        return cos[:, s0:s1], sin[:, s0:s1]
    if isinstance(pos_emb, torch.Tensor):
        return pos_emb[:, s0:s1]
    raise TypeError(f"Unsupported position_embeddings type: {type(pos_emb)!r}")


def _apply_mla_rope(
    q_pe: torch.Tensor,
    k_pe: torch.Tensor,
    pos_emb: Any,
    *,
    rope_interleave: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply exact DeepSeek-V2/V3 rotary embeddings to `(q_pe, k_pe)`."""
    if isinstance(pos_emb, (tuple, list)) and len(pos_emb) == 2:
        cos, sin = pos_emb
        if rope_interleave:
            return _apply_rotary_pos_emb_interleave(q_pe, k_pe, cos, sin)
        return _apply_rotary_pos_emb(q_pe, k_pe, cos, sin)
    if isinstance(pos_emb, torch.Tensor):
        return _apply_rotary_emb_complex(q_pe, k_pe, pos_emb.to(q_pe.device))
    raise TypeError(f"Unsupported position_embeddings type: {type(pos_emb)!r}")


def _sdpa_asymmetric_v(
    q: torch.Tensor,            # (1, H, L_q, d_qk)
    k: torch.Tensor,            # (1, H, L_k, d_qk)
    v: torch.Tensor,            # (1, H, L_k, d_v)
    *,
    attn_mask: Optional[torch.Tensor],
    is_causal: bool,
    scale: float,
) -> torch.Tensor:
    """Exact causal SDPA supporting asymmetric `d_qk != d_v` (e.g. DeepSeek 192 != 128) across CUDA/MPS/CPU."""
    try:
        return F.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_mask, dropout_p=0.0, is_causal=is_causal, scale=scale
        )
    except RuntimeError:
        # Some GPU FlashAttention backends require d_v == d_qk; pad V along last dim and slice back.
        d_qk = int(q.shape[-1])
        d_v = int(v.shape[-1])
        if d_v < d_qk:
            v_pad = F.pad(v, (0, d_qk - d_v))
            o_pad = F.scaled_dot_product_attention(
                q, k, v_pad, attn_mask=attn_mask, dropout_p=0.0, is_causal=is_causal, scale=scale
            )
            return o_pad[..., :d_v]
        raise


@torch.no_grad()
def prefill_torch_mla_layerwise_l4(
    model: nn.Module,
    input_ids: torch.Tensor,
    session: TorchHorizonMLASession,
    *,
    chunk_q: int = 256,
    kv_expand_budget_mib: float = 256.0,
    kv_chunk: int = 1024,
    return_last_only: bool = True,
) -> torch.Tensor:
    """Zero-drift Layer-by-Layer Flash L4 Prefill for PyTorch/CUDA/MPS DeepSeek-V2/V3/R1 MLA models.

    Computes exact causal attention one transformer layer at a time while archiving `(c_KV, k_pe)`
    chronologically straight into `session[li]` with ZERO cold L4 queries during prefill, then
    immediately frees layer `li`'s transient KV before advancing to layer `li + 1`.

    Benefits over chunked streaming prefill (Issue #31):
      - Zero multi-layer streaming approximation drift (eliminates early-depth recall misses).
      - Zero cold L4 NVMe queries during prefill (10x-40x faster prefill on CUDA/MPS/CPU).
      - Bounded transient KV memory (`<= kv_expand_budget_mib` via automatic online-softmax KV tiling
        when expanded single-layer KV would exceed the budget, and last-token-only `lm_head` avoiding
        `(1, T, vocab)` logit spikes).

    Returns:
      Logits tensor of shape `(1, 1, vocab_size)` when `return_last_only=True` (default), or
      `(1, T, vocab_size)` when `return_last_only=False` (or hidden states if `model` has no `lm_head`).
    """
    if input_ids.ndim != 2:
        raise ValueError(f"Expected 2D input_ids of shape (1, T), got shape {tuple(input_ids.shape)}")
    B, T = int(input_ids.shape[0]), int(input_ids.shape[1])
    if B != 1:
        raise NotImplementedError(
            f"prefill_torch_mla_layerwise_l4 supports batch_size == 1 only; received batch_size={B}"
        )
    if T <= 0:
        raise ValueError("input_ids must have sequence length T >= 1")

    inner = getattr(model, "model", model)
    layers = getattr(inner, "layers", None)
    if layers is None:
        raise ValueError("Model does not expose `.layers` / `.model.layers` for layerwise MLA prefill.")
    n_layers = len(layers)
    if len(session) != n_layers:
        raise ValueError(f"Expected session with {n_layers} layers, got {len(session)}")
    if any(int(layer_c.offset) != 0 for layer_c in session.layers):
        raise ValueError(
            "prefill_torch_mla_layerwise_l4 requires a fresh empty session (all layer offsets == 0)."
        )

    chunk_q_i = max(1, int(chunk_q))
    kv_chunk_i = max(64, int(kv_chunk))
    dev = input_ids.device

    h = inner.embed_tokens(input_ids)  # (1, T, hidden)
    pos_ids_all = torch.arange(T, device=dev, dtype=torch.long).unsqueeze(0)
    model_rotary = getattr(inner, "rotary_emb", None) or getattr(model, "rotary_emb", None)
    pos_emb_all = model_rotary(h, pos_ids_all) if model_rotary is not None else None

    for li, layer in enumerate(layers):
        raw_attn = layer.self_attn
        is_wrapped = isinstance(raw_attn, TorchHorizonMLAAttention)
        orig_attn = raw_attn.orig if is_wrapped else raw_attn
        cfg = getattr(orig_attn, "config", getattr(model, "config", None))
        num_heads = int(getattr(orig_attn, "num_heads", getattr(cfg, "num_attention_heads", 0)))
        q_lora_rank = getattr(orig_attn, "q_lora_rank", None)
        kv_lora_rank = int(getattr(orig_attn, "kv_lora_rank", orig_attn.kv_b_proj.in_features))
        qk_nope = int(getattr(orig_attn, "qk_nope_head_dim"))
        qk_rope = int(getattr(orig_attn, "qk_rope_head_dim"))
        v_dim = int(getattr(orig_attn, "v_head_dim"))
        qk_dim = qk_nope + qk_rope
        scaling = float(
            getattr(orig_attn, "scaling", getattr(orig_attn, "softmax_scale", qk_dim ** (-0.5)))
        )
        rope_interleave = bool(getattr(cfg, "rope_interleave", False))
        layer_rotary = (
            getattr(raw_attn, "rotary_emb", None)
            or getattr(orig_attn, "rotary_emb", None)
            or model_rotary
        )
        layer_cache = session[li]

        # 1. Project & archive compressed (c_KV, k_pe) chronologically in chunks (0 cold L4 lookups!)
        c_chunks: list[torch.Tensor] = []
        pe_chunks: list[torch.Tensor] = []
        for s0 in range(0, T, chunk_q_i):
            s1 = min(s0 + chunk_q_i, T)
            L_c = s1 - s0
            x_sl = layer.input_layernorm(h[:, s0:s1])
            comp_kv = orig_attn.kv_a_proj_with_mqa(x_sl)
            kv_nope_raw, k_pe_raw = torch.split(comp_kv, [kv_lora_rank, qk_rope], dim=-1)
            c_sl = orig_attn.kv_a_layernorm(kv_nope_raw)  # (1, L_c, r_kv)
            kp_sl = k_pe_raw.unsqueeze(1)                 # (1, 1, L_c, d_rope)

            if pos_emb_all is not None:
                pe_sl = _slice_position_embeddings(pos_emb_all, s0, s1)
            elif layer_rotary is not None:
                pe_sl = layer_rotary(x_sl, pos_ids_all[:, s0:s1])
            else:
                raise ValueError(
                    "prefill_torch_mla_layerwise_l4 requires `rotary_emb` on the model or attention layer."
                )
            dummy_q = torch.empty((1, 1, L_c, qk_rope), device=kp_sl.device, dtype=kp_sl.dtype)
            _, kp_rot = _apply_mla_rope(dummy_q, kp_sl, pe_sl, rope_interleave=rope_interleave)
            layer_cache.update(c_sl[0], kp_rot[0, 0])
            c_chunks.append(c_sl)
            pe_chunks.append(kp_rot)

        layer_cache._drain_prefetch()
        layer_cache._dec_c = None
        layer_cache._dec_pe = None
        layer_cache._dec_pos = None
        layer_cache._dec_age = 0
        layer_cache._dec_res_c = None
        layer_cache._dec_res_pe = None
        layer_cache._dec_res_log_z = None
        layer_cache._dec_res_log_neff = None
        layer_cache._dec_res_fresh = False
        c_all = c_chunks[0] if len(c_chunks) == 1 else torch.cat(c_chunks, dim=1)    # (1, T, r_kv)
        pe_all = pe_chunks[0] if len(pe_chunks) == 1 else torch.cat(pe_chunks, dim=2)  # (1, 1, T, d_rope)
        del c_chunks, pe_chunks

        # 2. Exact causal attention + residual + MLP for this single layer
        is_last_layer = (li == n_layers - 1)
        if is_last_layer and return_last_only:
            tile_ranges = [(T - 1, T)]
        else:
            tile_ranges = [(s0, min(s0 + chunk_q_i, T)) for s0 in range(0, T, chunk_q_i)]

        est_kv_mib = (num_heads * T * (qk_dim + v_dim) * h.element_size()) / (1024.0 * 1024.0)
        use_full_expand = est_kv_mib <= float(kv_expand_budget_mib)

        k_all: Optional[torch.Tensor] = None
        v_all: Optional[torch.Tensor] = None
        if use_full_expand:
            kn_list: list[torch.Tensor] = []
            vl_list: list[torch.Tensor] = []
            for k0 in range(0, T, kv_chunk_i):
                k1 = min(k0 + kv_chunk_i, T)
                kv_e = orig_attn.kv_b_proj(c_all[:, k0:k1]).view(1, k1 - k0, num_heads, qk_nope + v_dim).transpose(1, 2)
                kn_s, vl_s = torch.split(kv_e, [qk_nope, v_dim], dim=-1)
                kn_list.append(kn_s)
                vl_list.append(vl_s)
            k_nope_all = kn_list[0] if len(kn_list) == 1 else torch.cat(kn_list, dim=2)
            v_all = vl_list[0] if len(vl_list) == 1 else torch.cat(vl_list, dim=2)
            k_all = torch.cat([k_nope_all, pe_all.expand(1, num_heads, T, qk_rope)], dim=-1)
            del kn_list, vl_list, k_nope_all, c_all, pe_all

        h_next_chunks: list[torch.Tensor] = []
        for s0, s1 in tile_ranges:
            L_c = s1 - s0
            h_sl = h[:, s0:s1]
            x_sl = layer.input_layernorm(h_sl)
            if q_lora_rank is None or getattr(orig_attn, "q_a_proj", None) is None:
                q_states = orig_attn.q_proj(x_sl)
            else:
                q_states = orig_attn.q_b_proj(orig_attn.q_a_layernorm(orig_attn.q_a_proj(x_sl)))
            q_states = q_states.view(1, L_c, num_heads, qk_dim).transpose(1, 2)
            q_nope, q_pe = torch.split(q_states, [qk_nope, qk_rope], dim=-1)

            if pos_emb_all is not None:
                pe_sl = _slice_position_embeddings(pos_emb_all, s0, s1)
            else:
                assert layer_rotary is not None
                pe_sl = layer_rotary(x_sl, pos_ids_all[:, s0:s1])
            dummy_k = torch.empty((1, 1, L_c, qk_rope), device=q_pe.device, dtype=q_pe.dtype)
            q_pe_rot, _ = _apply_mla_rope(q_pe, dummy_k, pe_sl, rope_interleave=rope_interleave)
            q_full = torch.cat([q_nope, q_pe_rot], dim=-1)  # (1, H, L_c, qk_dim)

            if use_full_expand:
                assert k_all is not None and v_all is not None
                if L_c == 1:
                    attn_o = _sdpa_asymmetric_v(
                        q_full, k_all[:, :, :s1], v_all[:, :, :s1], attn_mask=None, is_causal=False, scale=scaling
                    )
                elif s0 == 0:
                    attn_o = _sdpa_asymmetric_v(
                        q_full, k_all[:, :, :s1], v_all[:, :, :s1], attn_mask=None, is_causal=True, scale=scaling
                    )
                else:
                    q_pos = torch.arange(s0, s1, device=dev, dtype=torch.long)[:, None]
                    k_pos = torch.arange(0, s1, device=dev, dtype=torch.long)[None, :]
                    cmask = (k_pos <= q_pos)[None, None, :, :]
                    attn_o = _sdpa_asymmetric_v(
                        q_full, k_all[:, :, :s1], v_all[:, :, :s1], attn_mask=cmask, is_causal=False, scale=scaling
                    )
            else:
                # Strictly VRAM-bounded exact causal online-softmax tiling directly over compressed (c_all, pe_all)
                q_f32 = q_full.float()
                m_run = torch.full((1, num_heads, L_c, 1), float("-inf"), device=dev, dtype=torch.float32)
                l_run = torch.zeros((1, num_heads, L_c, 1), device=dev, dtype=torch.float32)
                o_run = torch.zeros((1, num_heads, L_c, v_dim), device=dev, dtype=torch.float32)
                q_pos = torch.arange(s0, s1, device=dev, dtype=torch.long)[:, None]
                for k0 in range(0, s1, kv_chunk_i):
                    k1 = min(k0 + kv_chunk_i, s1)
                    Lk = k1 - k0
                    kv_e = orig_attn.kv_b_proj(c_all[:, k0:k1]).view(1, Lk, num_heads, qk_nope + v_dim).transpose(1, 2)
                    kn_b, vl_b = torch.split(kv_e, [qk_nope, v_dim], dim=-1)
                    k_blk = torch.cat([kn_b, pe_all[:, :, k0:k1].expand(1, num_heads, Lk, qk_rope)], dim=-1)
                    scores = torch.matmul(q_f32, k_blk.float().transpose(-2, -1)) * scaling
                    if k1 > s0:
                        k_pos = torch.arange(k0, k1, device=dev, dtype=torch.long)[None, :]
                        scores = scores.masked_fill((k_pos > q_pos)[None, None, :, :], float("-inf"))
                    m_blk = scores.amax(dim=-1, keepdim=True)
                    m_new = torch.maximum(m_run, m_blk)
                    alpha = torch.where(torch.isfinite(m_run), torch.exp(m_run - m_new), torch.zeros_like(m_run))
                    w_blk = torch.where(torch.isfinite(scores), torch.exp(scores - m_new), torch.zeros_like(scores))
                    l_run = l_run * alpha + w_blk.sum(dim=-1, keepdim=True)
                    o_run = o_run * alpha + torch.matmul(w_blk, vl_b.float())
                    m_run = m_new
                attn_o = (o_run / l_run.clamp(min=1e-30)).to(h.dtype)

            attn_o = attn_o.transpose(1, 2).contiguous().view(1, L_c, num_heads * v_dim)
            attn_o = orig_attn.o_proj(attn_o)
            h_mid = h_sl + attn_o
            h_out = h_mid + layer.mlp(layer.post_attention_layernorm(h_mid))
            h_next_chunks.append(h_out)

        if use_full_expand:
            del k_all, v_all
        else:
            del c_all, pe_all
        h = h_next_chunks[0] if len(h_next_chunks) == 1 else torch.cat(h_next_chunks, dim=1)
        del h_next_chunks

    final_norm = getattr(inner, "norm", None)
    if final_norm is not None:
        h = final_norm(h)
    lm_head = getattr(model, "lm_head", None)
    if lm_head is not None:
        return lm_head(h)
    return h
