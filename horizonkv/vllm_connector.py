"""Experimental vLLM v1-compatible HorizonKV KV Connector (`horizonkv.vllm_connector`).

Status:
  Experimental vLLM v1 `KVConnectorBase_V1` adapter verified via CPU
  unit/contract tests (not yet benchmarked on a live multi-GPU vLLM cluster).

Bridges vLLM v1's `KVConnectorBase_V1` scheduler/worker lifecycle onto
HorizonKV's `O(1)`-GPU-VRAM & `O(1)`-Host-RAM (`0 B` when `B=16`-aligned,
`< B` tail tokens otherwise) + `O(T)`-NVMe Direct-I/O MLA engine
(`horizonkv.torch_mla.TorchHorizonMLACache` / `TorchHorizonMLASession`).

Key architectural capabilities:
  - Automatic vLLM v1 compatibility: subclasses the real
    `vllm.distributed.kv_transfer.kv_connector.v1.base.KVConnectorBase_V1`
    (and `KVConnectorMetadata` / `KVConnectorRole`) whenever `vllm` is
    installed, and falls back to an exact zero-dependency protocol base class
    when running standalone without `vllm`.
  - Content-addressed `SessionRegistry` (`nvme_dir/registry.json`): LMCache /
    SGLang RadixAttention-style incremental chunked SHA-256 prefix lookup
    (`prefix_hash -> session_dir`) isolated across model, dtype, TP/PP rank,
    latent geometry, LoRA adapter, and multimodal hash, with atomic writes
    (`fsync` + `os.replace`), optional TTL expiration (`session_ttl_s`),
    multi-session isolation, and reader-safe eviction (`evict_session` /
    `list_sessions`).
  - Dual worker-side load modes:
      * `mode="full_restore"` (default, safe for standard vLLM paged attention):
        streams ONLY the uncomputed external slice
        `[num_computed_tokens, num_computed_tokens + num_external_tokens)` from
        persisted `L0`, `L4` (`int8` blocks + tail), and `L1_hot` tiers directly
        into vLLM's paged KV cache tensor
        `(num_blocks, block_size, kv_lora_rank + qk_rope_head_dim)` at each
        request's physical block table, leaving already-computed GPU prefix
        blocks `[0, num_computed_tokens)` bitwise untouched and avoiding
        duplicate full-sequence GPU staging buffers.
      * `mode="dc_box_demand"` (opt-in via `allow_external_demand_attention=True`
        for custom sparse attention backends consuming `wait_for_layer_load(...)`
        directly): opens persisted `O(T)` NVMe sessions with `O(1)` Host RAM
        (macOS `F_NOCACHE`, Linux `POSIX_FADV_DONTNEED`) and fetches only the
        DC-Box pruned `B=16` candidate blocks and tokens per query instead of
        reloading the full cold KV archive.
  - Crash-safe atomic `wait_for_save()`: stages every save into a brand-new
    rank-namespaced unique UUID session directory (never `O_TRUNC`ing live
    sessions), validates complete multi-layer coverage, flushes NVMe FDs
    (`fdatasync` + `POSIX_FADV_DONTNEED`), atomically writes `meta.json`,
    `state.npz`, `session_index.json` (plus native `session_meta.json` /
    `hot_state.pt`), `fsync`s files and directories, updates `registry.json`
    under both an in-process `RLock` and cross-process `fcntl.flock`
    (`nvme_dir/.registry.lock`), and only unlinks superseded or evicted
    directories after the atomic update when no active reader holds a pin.
"""

from __future__ import annotations

from contextlib import contextmanager
import concurrent.futures
import enum
try:
    import fcntl
except ImportError:
    fcntl = None  # type: ignore[assignment]
import hashlib
import inspect
import json
import os
import re
import shutil
import struct
import sys
import threading
import time
import atexit
import uuid
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable, Iterator, Optional, Sequence

import numpy as np
import torch

from horizonkv.torch_mla import (
    TorchHorizonMLACache,
    TorchHorizonMLASession,
    _dtype_to_str,
    _fadvise_dontneed,
    _str_to_dtype,
)

# Public alias matching naming used across HorizonKV design docs
HorizonTorchMLACache = TorchHorizonMLACache

# ---------------------------------------------------------------------------
# Cross-platform advisory file locking (POSIX fcntl.flock / Windows msvcrt.locking)
# ---------------------------------------------------------------------------

_IS_WINDOWS = sys.platform == "win32"

# flock() compatibility constants (POSIX fcntl semantics)
LOCK_SH = 1  # shared lock
LOCK_EX = 2  # exclusive lock
LOCK_NB = 4  # non-blocking
LOCK_UN = 8  # unlock

if _IS_WINDOWS:
    import msvcrt

    def _flock(fd: int, operation: int) -> None:
        """POSIX flock() equivalent on Windows using msvcrt.locking.

        msvcrt.locking locks relative to the current file offset, so we always seek to byte 0
        before locking/unlocking 1 byte. For blocking locks (LOCK_EX / LOCK_SH), we retry with
        bounded backoff on PermissionError/EDEADLK contention (Issue #25) because msvcrt.LK_LOCK
        stops retrying after ~10 seconds or raises PermissionError under heavy thread contention.
        """
        try:
            os.lseek(fd, 0, os.SEEK_SET)
        except OSError:
            pass
        if operation & LOCK_UN:
            try:
                msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
            except OSError:
                pass
            return
        if operation & LOCK_NB:
            try:
                msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
            except OSError:
                raise BlockingIOError
            return
        if operation & (LOCK_EX | LOCK_SH):
            # msvcrt has no shared lock; emulate with exclusive + bounded retry/backoff.
            deadline = time.monotonic() + 30.0
            sleep_s = 0.005
            while True:
                try:
                    os.lseek(fd, 0, os.SEEK_SET)
                    msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
                    return
                except OSError:
                    if time.monotonic() >= deadline:
                        raise
                    time.sleep(sleep_s)
                    sleep_s = min(sleep_s * 1.5, 0.05)
        raise ValueError(f"Unsupported lock operation: {operation}")

else:
    if fcntl is None:
        raise ImportError("fcntl is required on POSIX platforms")

    def _flock(fd: int, operation: int) -> None:
        fcntl.flock(fd, operation)


# ---------------------------------------------------------------------------
# Optional vLLM v1 Base Class & Standalone Protocol Fallback
# ---------------------------------------------------------------------------

try:
    from vllm.distributed.kv_transfer.kv_connector.v1.base import (
        KVConnectorBase_V1 as _VLLMConnectorBase_V1,
        KVConnectorMetadata as _VLLMConnectorMetadata,
        KVConnectorRole as _VLLMConnectorRole,
    )

    HAS_VLLM: bool = True
    KVConnectorRole = _VLLMConnectorRole
    KVConnectorMetadata = _VLLMConnectorMetadata
    KVConnectorBase_V1 = _VLLMConnectorBase_V1
except ImportError:
    HAS_VLLM = False

    class KVConnectorRole(enum.Enum):  # type: ignore[no-redef]
        """Role of a vLLM v1 KVConnector instance (scheduler or worker)."""

        SCHEDULER = 0
        WORKER = 1

    class KVConnectorMetadata(ABC):  # type: ignore[no-redef]
        """Base metadata container passed from scheduler to workers each step."""

        pass

    class KVConnectorBase_V1(ABC):  # type: ignore[no-redef]
        """Zero-dependency protocol fallback matching vLLM v1 `KVConnectorBase_V1`."""

        def __init__(
            self,
            vllm_config: Any = None,
            role: KVConnectorRole = KVConnectorRole.WORKER,
            kv_cache_config: Any = None,
        ) -> None:
            self._vllm_config = vllm_config
            self._role = role
            self._kv_cache_config = kv_cache_config
            self._connector_metadata: Optional[KVConnectorMetadata] = None

        @property
        def role(self) -> KVConnectorRole:
            return self._role

        def bind_connector_metadata(self, connector_metadata: KVConnectorMetadata) -> None:
            """Bind per-step scheduler metadata onto the worker connector."""
            self._connector_metadata = connector_metadata

        def clear_connector_metadata(self) -> None:
            """Clear bound metadata after a forward step completes."""
            self._connector_metadata = None

        def has_connector_metadata(self) -> bool:
            return self._connector_metadata is not None

        def _get_connector_metadata(self) -> KVConnectorMetadata:
            if self._connector_metadata is None:
                raise RuntimeError(
                    "Connector metadata has not been bound. "
                    "Call `bind_connector_metadata(meta)` before worker execution."
                )
            return self._connector_metadata

        # -- Worker-side abstract/lifecycle interface --

        @abstractmethod
        def start_load_kv(self, forward_context: Any, **kwargs: Any) -> Any:
            raise NotImplementedError

        @abstractmethod
        def wait_for_layer_load(self, layer_name: str, **kwargs: Any) -> Any:
            raise NotImplementedError

        @abstractmethod
        def save_kv_layer(
            self,
            layer_name: str,
            kv_layer: Any,
            attn_metadata: Any,
            **kwargs: Any,
        ) -> None:
            raise NotImplementedError

        @abstractmethod
        def wait_for_save(self) -> Any:
            raise NotImplementedError

        # -- Scheduler-side abstract/lifecycle interface --

        @abstractmethod
        def get_num_new_matched_tokens(
            self,
            request: Any,
            num_computed_tokens: int,
            *args: Any,
            **kwargs: Any,
        ) -> tuple[Optional[int], bool]:
            raise NotImplementedError

        @abstractmethod
        def update_state_after_alloc(
            self,
            request: Any,
            blocks: Any,
            num_external_tokens: int,
            **kwargs: Any,
        ) -> None:
            raise NotImplementedError

        @abstractmethod
        def build_connector_meta(self, scheduler_output: Any) -> KVConnectorMetadata:
            raise NotImplementedError

        def request_finished(
            self,
            request: Any,
            block_ids: list[int],
        ) -> tuple[bool, Optional[dict[str, Any]]]:
            return False, None

        def get_finished(
            self,
            finished_req_ids: set[str],
        ) -> tuple[Optional[set[str]], Optional[set[str]]]:
            return None, None


__all__ = [
    "HAS_VLLM",
    "KVConnectorRole",
    "KVConnectorMetadata",
    "KVConnectorBase_V1",
    "HorizonTorchMLACache",
    "HorizonKVConnectorConfig",
    "SessionEntry",
    "SessionRegistry",
    "RequestLoadSpec",
    "RequestSaveSpec",
    "HorizonConnectorMetadata",
    "HorizonKVConnector",
    "compute_prefix_hash",
]

_LAYER_IDX_RE = re.compile(r"(?:^|[._\-/])layers?[._\-]?(\d+)(?:$|[._\-/])", re.IGNORECASE)
_PURE_INT_RE = re.compile(r"^(\d+)$")

_FP8_DTYPES: tuple[torch.dtype, ...] = tuple(
    dt
    for _name in (
        "float8_e4m3fn",
        "float8_e4m3fnuz",
        "float8_e5m2",
        "float8_e5m2fnuz",
        "float8_e8m0fnu",
    )
    if isinstance((dt := getattr(torch, _name, None)), torch.dtype)
)


def _check_not_fp8_dtype(dtype: Any) -> None:
    """Reject FP8 KV caches loudly rather than silently corrupting them on save/load."""
    if isinstance(dtype, torch.dtype):
        if dtype in _FP8_DTYPES or "float8" in str(dtype).lower():
            raise NotImplementedError(
                "HorizonKVConnector does not yet support FP8 paged KV caches"
            )
    elif isinstance(dtype, str):
        low = dtype.lower()
        if "float8" in low or "fp8" in low or "e4m3" in low or "e5m2" in low:
            raise NotImplementedError(
                "HorizonKVConnector does not yet support FP8 paged KV caches"
            )


# ---------------------------------------------------------------------------
# Atomic Disk Persistence & Tensor Serialization Helpers
# ---------------------------------------------------------------------------


def _fsync_dir(directory: Path) -> None:
    """Best-effort directory fsync so atomic renames are durable across power loss."""
    try:
        dfd = os.open(str(directory), os.O_RDONLY)
        try:
            os.fsync(dfd)
        finally:
            os.close(dfd)
    except Exception:
        pass


def _tmp_path_for(dst: Path) -> Path:
    return dst.parent / f".{dst.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp"


def _atomic_write_bytes(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = _tmp_path_for(path)
    try:
        with open(tmp, "wb") as f:
            f.write(payload)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
        _fsync_dir(path.parent)
    except Exception:
        try:
            tmp.unlink(missing_ok=True)
        except Exception:
            pass
        raise


def _atomic_write_json(path: Path, obj: Any) -> None:
    raw = (json.dumps(obj, indent=2, sort_keys=True) + "\n").encode("utf-8")
    _atomic_write_bytes(path, raw)


def _atomic_save_npz(path: Path, arrays: dict[str, np.ndarray]) -> None:
    """Atomically write a NumPy `.npz` archive (using an explicit file object to avoid `.npz` suffixing)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = _tmp_path_for(path)
    try:
        with open(tmp, "wb") as f:
            np.savez(f, **arrays)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
        _fsync_dir(path.parent)
    except Exception:
        try:
            tmp.unlink(missing_ok=True)
        except Exception:
            pass
        raise


def _atomic_torch_save(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = _tmp_path_for(path)
    try:
        with open(tmp, "wb") as f:
            torch.save(obj, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
        _fsync_dir(path.parent)
    except Exception:
        try:
            tmp.unlink(missing_ok=True)
        except Exception:
            pass
        raise


def _tensor_to_npz_array(tensor: torch.Tensor) -> tuple[np.ndarray, str]:
    """Convert CPU tensor to NumPy array with bit-exact `bfloat16` preservation via `uint16` view."""
    t = tensor.detach().cpu().contiguous()
    if t.dtype == torch.bfloat16:
        return t.view(torch.uint16).numpy().copy(), "bfloat16"
    return t.numpy().copy(), _dtype_to_str(t.dtype)


def _npz_array_to_tensor(arr: np.ndarray, dtype_name: str) -> torch.Tensor:
    """Reconstruct PyTorch tensor from `.npz` array (reversing bit-exact `bfloat16` encoding)."""
    contiguous = np.ascontiguousarray(arr)
    if dtype_name == "bfloat16":
        return torch.from_numpy(contiguous.view(np.uint16)).view(torch.bfloat16)
    t = torch.from_numpy(contiguous)
    target_dtype = _str_to_dtype(dtype_name)
    return t.to(target_dtype) if t.dtype != target_dtype else t


def _dir_nvme_bytes(session_dir: Path) -> int:
    """Measure exact `.mla.blk` + `.mla.box` + `.mla.sbox` bytes on disk inside `session_dir`."""
    if not session_dir.exists():
        return 0
    total = 0
    try:
        for p in session_dir.iterdir():
            if p.is_file() and (
                p.name.endswith(".mla.blk")
                or p.name.endswith(".mla.box")
                or p.name.endswith(".mla.sbox")
            ):
                try:
                    total += int(p.stat().st_size)
                except OSError:
                    pass
    except OSError:
        pass
    return total


def _filter_supported_kwargs(fn: Any, candidate_kwargs: dict[str, Any]) -> dict[str, Any]:
    """Filter `candidate_kwargs` to parameters accepted by `fn` via `inspect.signature`."""
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return {}
    params = sig.parameters
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return dict(candidate_kwargs)
    return {k: v for k, v in candidate_kwargs.items() if k in params}


def _effective_box_scan_device(device: str | torch.device, box_scan_device: str) -> str:
    """Resolve `box_scan_device='auto'` to `'cpu'` on MPS (Apple Silicon avoids unsupported MPS float64 and uses Zig SIMD)."""
    if str(box_scan_device).strip().lower() == "auto":
        try:
            if torch.device(device).type == "mps":
                return "cpu"
        except Exception:
            pass
    return str(box_scan_device)


# ---------------------------------------------------------------------------
# Reader Pinning & Safe Deferred Reaping of Superseded Session Directories
# ---------------------------------------------------------------------------

_ACTIVE_READER_LOCK = threading.Lock()
_ACTIVE_READER_COUNTS: dict[Path, int] = {}
_DEFERRED_UNLINK_DIRS: set[Path] = set()

# --- Windows deferred-cleanup machinery -------------------------------------
# Windows has no POSIX "unlink an open file" semantics: a directory (or file)
# holding an open handle cannot be deleted or renamed until every handle closes.
# `shutil.rmtree(..., ignore_errors=True)` therefore silently leaves residue.
# We register the directory for deferred reaping and, once the last reader
# releases its pin (or a tracked NVMe FD closes), retry the removal. An atexit
# hook is a last-resort backstop for sessions that outlive explicit release.
_DEFERRED_CLEANUP_HOOK_WIRED = False


def _release_lock_fd(lock_fd: int) -> None:
    """Unlock and close a lock fd, ignoring already-closed / unlocked races."""
    try:
        _flock(lock_fd, LOCK_UN)
    except OSError:
        pass
    try:
        os.close(lock_fd)
    except OSError:
        pass


def _on_nvme_fd_closed(path: str) -> None:
    """torch_mla `_close_tracked` hook: retry deferred cleanup if `path` lives
    under a directory awaiting reaping and no reader still pins it."""
    if not _DEFERRED_UNLINK_DIRS:
        return
    parent = Path(path).resolve().parent
    with _ACTIVE_READER_LOCK:
        if parent not in _DEFERRED_UNLINK_DIRS or _ACTIVE_READER_COUNTS.get(parent, 0) > 0:
            return
    _try_unlink_superseded_dir(parent)


def _install_deferred_cleanup_hook() -> None:
    """Wire the torch_mla FD-close hook once, and register an atexit backstop."""
    global _DEFERRED_CLEANUP_HOOK_WIRED
    if _DEFERRED_CLEANUP_HOOK_WIRED:
        return
    _DEFERRED_CLEANUP_HOOK_WIRED = True
    try:
        import horizonkv.torch_mla as _t

        _orig_close_tracked = _t._close_tracked

        def _close_tracked_with_retry(fd: int) -> None:
            # Resolve fd -> path BEFORE the original close drops the tracking
            # entry, then close the handle, then retry deferred cleanup so the
            # directory is only reaped once its handle is actually released.
            with _t._FD_PATHS_LOCK:
                path = _t._FD_PATHS.get(fd)
            _orig_close_tracked(fd)
            if path is not None:
                _on_nvme_fd_closed(path)

        _t._close_tracked = _close_tracked_with_retry
    except Exception:
        pass

    def _atexit_reap() -> None:
        with _ACTIVE_READER_LOCK:
            pending = list(_DEFERRED_UNLINK_DIRS)
        for d in pending:
            shutil.rmtree(d, ignore_errors=True)

    atexit.register(_atexit_reap)


def _acquire_reader_pin(session_dir: Path) -> Optional[int]:
    """Pin `session_dir` so superseded/evicted cleanup never unlinks live reader files.

    Uses BOTH an in-process refcount (shared across all connector instances) and a
    cross-process shared advisory `fcntl.flock(LOCK_SH)` on `session_dir/.reader.lock`.
    Verifies inode identity after acquiring `LOCK_SH` (retrying if unlinked/replaced)
    so an open-before-flock race cannot pin a deleted lock file.

    On Windows, `msvcrt.locking` has no shared-lock mode, so the cross-process file
    lock is skipped and the in-process refcount alone guards the pin. NVMe session
    directories are single-process on Windows anyway, so the refcount is sufficient.
    """
    resolved = session_dir.resolve()
    if not resolved.is_dir():
        raise FileNotFoundError(f"Session directory does not exist: {resolved}")

    if _IS_WINDOWS:
        # Windows: in-process refcount only (no cross-process file lock).
        lock_fd: Optional[int] = None
    else:
        lock_path = resolved / ".reader.lock"
        lock_fd = None
        for _ in range(8):
            fd: Optional[int] = None
            try:
                fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR, 0o600)
                _flock(fd, LOCK_SH)
                fd_ino = os.fstat(fd).st_ino
                path_st = lock_path.stat()
                if path_st.st_ino == fd_ino:
                    lock_fd = fd
                    fd = None
                    break
            except FileNotFoundError:
                if not resolved.is_dir():
                    raise
                continue
            except OSError:
                lock_fd = None
                break
            finally:
                if fd is not None:
                    try:
                        _flock(fd, LOCK_UN)
                    except OSError:
                        pass
                    try:
                        os.close(fd)
                    except OSError:
                        pass
        else:
            raise FileNotFoundError(
                f"Session directory {resolved} was concurrently unlinked while acquiring reader pin"
            )

    with _ACTIVE_READER_LOCK:
        _ACTIVE_READER_COUNTS[resolved] = _ACTIVE_READER_COUNTS.get(resolved, 0) + 1
    return lock_fd


def _release_reader_pin(session_dir: Path, lock_fd: Optional[int]) -> None:
    """Release a reader pin on `session_dir`, reaping it if superseded/evicted and now unused."""
    resolved = session_dir.resolve()
    if lock_fd is not None and lock_fd >= 0:
        _release_lock_fd(lock_fd)

    should_reap = False
    with _ACTIVE_READER_LOCK:
        cnt = _ACTIVE_READER_COUNTS.get(resolved, 0) - 1
        if cnt <= 0:
            _ACTIVE_READER_COUNTS.pop(resolved, None)
            if resolved in _DEFERRED_UNLINK_DIRS:
                should_reap = True
        else:
            _ACTIVE_READER_COUNTS[resolved] = cnt

    if should_reap:
        _try_unlink_superseded_dir(resolved)


def _try_unlink_superseded_dir(session_dir: Path) -> bool:
    """Unlink a superseded/evicted session directory ONLY when no active reader holds it."""
    resolved = session_dir.resolve()
    if not resolved.exists():
        with _ACTIVE_READER_LOCK:
            _DEFERRED_UNLINK_DIRS.discard(resolved)
        return True

    with _ACTIVE_READER_LOCK:
        if _ACTIVE_READER_COUNTS.get(resolved, 0) > 0:
            _DEFERRED_UNLINK_DIRS.add(resolved)
            return False

    lock_path = resolved / ".reader.lock"
    lock_fd: Optional[int] = None
    try:
        if resolved.is_dir():
            try:
                lock_fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR, 0o600)
                _flock(lock_fd, LOCK_EX | LOCK_NB)
                try:
                    if lock_path.stat().st_ino != os.fstat(lock_fd).st_ino:
                        return False
                except FileNotFoundError:
                    if not resolved.exists():
                        with _ACTIVE_READER_LOCK:
                            _DEFERRED_UNLINK_DIRS.discard(resolved)
                        return True
                    return False
            except BlockingIOError:
                with _ACTIVE_READER_LOCK:
                    _DEFERRED_UNLINK_DIRS.add(resolved)
                return False
            except FileNotFoundError:
                with _ACTIVE_READER_LOCK:
                    _DEFERRED_UNLINK_DIRS.discard(resolved)
                return True
            except OSError:
                if lock_fd is not None:
                    try:
                        os.close(lock_fd)
                    except OSError:
                        pass
                    lock_fd = None

        with _ACTIVE_READER_LOCK:
            if _ACTIVE_READER_COUNTS.get(resolved, 0) > 0:
                _DEFERRED_UNLINK_DIRS.add(resolved)
                return False
            _DEFERRED_UNLINK_DIRS.discard(resolved)
        # Windows: release the .reader.lock handle BEFORE rmtree, because
        # Windows cannot delete a file that still has an open handle (POSIX
        # can). Without this, rmtree silently leaves `.reader.lock` behind.
        if _IS_WINDOWS and lock_fd is not None:
            _release_lock_fd(lock_fd)
            lock_fd = None
        shutil.rmtree(resolved, ignore_errors=True)
        # Windows: the directory may still hold open handles (no POSIX
        # open-file unlink semantics), so rmtree silently leaves residue.
        # Re-register for deferred reaping; the torch_mla FD-close hook and
        # the atexit backstop retry once every handle is released.
        if _IS_WINDOWS and resolved.exists():
            with _ACTIVE_READER_LOCK:
                _DEFERRED_UNLINK_DIRS.add(resolved)
            return False
        parent = resolved.parent
        if parent.name == "sessions" and parent.is_dir():
            try:
                if not any(parent.iterdir()):
                    parent.rmdir()
            except OSError:
                pass
        return not resolved.exists()
    finally:
        if lock_fd is not None:
            _release_lock_fd(lock_fd)


# Wire the Windows deferred-cleanup machinery once at import time.
_install_deferred_cleanup_hook()


# ---------------------------------------------------------------------------
# Content-Addressed Incremental Prefix Hashing (LMCache / RadixAttention Style)
# ---------------------------------------------------------------------------


def _canonical_namespace(
    *,
    namespace: str = "",
    model_id: str = "",
    kv_dtype: str | torch.dtype = "",
    tp_rank: int = 0,
    pp_rank: int = 0,
    kv_lora_rank: int = 0,
    qk_rope_head_dim: int = 0,
    num_layers: int = 0,
    lora_id: str = "",
    mm_hash: str = "",
) -> str:
    """Build a collision-free canonical namespace across model, dtype, TP/PP rank, geometry, LoRA, and MM hash."""
    dtype_str = _dtype_to_str(kv_dtype) if isinstance(kv_dtype, torch.dtype) else str(kv_dtype)
    return json.dumps(
        [
            str(namespace),
            str(model_id),
            dtype_str,
            int(tp_rank),
            int(pp_rank),
            int(kv_lora_rank),
            int(qk_rope_head_dim),
            int(num_layers),
            str(lora_id),
            str(mm_hash),
        ],
        separators=(",", ":"),
    )


def compute_prefix_hash(
    token_ids: Sequence[int],
    *,
    chunk_size: int = 16,
    namespace: str = "",
    model_id: str = "",
    kv_dtype: str | torch.dtype = "",
    tp_rank: int = 0,
    pp_rank: int = 0,
    kv_lora_rank: int = 0,
    qk_rope_head_dim: int = 0,
    num_layers: int = 0,
    lora_id: str = "",
    mm_hash: str = "",
) -> str:
    """Compute a deterministic content-addressed SHA-256 prefix hash for `token_ids`.

    Chains SHA-256 digests at every `chunk_size`-token boundary so longer prompts
    sharing a prefix produce the exact same intermediate hash at that prefix length.
    Isolates across `model_id`, `kv_dtype`, `tp_rank`, `pp_rank`, `(kv_lora_rank,
    qk_rope_head_dim, num_layers)`, `lora_id`, and `mm_hash` (plus optional
    `namespace`) so TP/PP workers, geometries, dtypes, LoRA adapters, and multimodal
    inputs never collide.
    """
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}")
    arr = np.asarray(token_ids, dtype=np.int64).reshape(-1)
    n = int(arr.size)
    ns_key = _canonical_namespace(
        namespace=namespace,
        model_id=model_id,
        kv_dtype=kv_dtype,
        tp_rank=tp_rank,
        pp_rank=pp_rank,
        kv_lora_rank=kv_lora_rank,
        qk_rope_head_dim=qk_rope_head_dim,
        num_layers=num_layers,
        lora_id=lora_id,
        mm_hash=mm_hash,
    )
    h = hashlib.sha256(f"horizonkv:v3:{ns_key}:{chunk_size}".encode("utf-8")).digest()
    full_chunks = n // chunk_size
    for i in range(full_chunks):
        chunk_bytes = arr[i * chunk_size : (i + 1) * chunk_size].tobytes()
        h = hashlib.sha256(h + chunk_bytes).digest()
    rem = n % chunk_size
    if rem > 0:
        tail_bytes = arr[full_chunks * chunk_size :].tobytes()
        h = hashlib.sha256(h + b"T" + struct.pack("<I", rem) + tail_bytes).digest()
    return h.hex()


def _iter_prefix_hashes(
    token_ids: Sequence[int],
    *,
    chunk_size: int = 16,
    namespace: str = "",
    model_id: str = "",
    kv_dtype: str | torch.dtype = "",
    tp_rank: int = 0,
    pp_rank: int = 0,
    kv_lora_rank: int = 0,
    qk_rope_head_dim: int = 0,
    num_layers: int = 0,
    lora_id: str = "",
    mm_hash: str = "",
    extra_lengths: Optional[set[int]] = None,
) -> Iterator[tuple[int, str]]:
    """Yield `(prefix_len, prefix_hash)` incrementally across chunk boundaries + `extra_lengths`."""
    arr = np.asarray(token_ids, dtype=np.int64).reshape(-1)
    n = int(arr.size)
    if n == 0:
        return

    extra_by_chunk: dict[int, list[int]] = {}
    if extra_lengths:
        for length in extra_lengths:
            if 0 < length <= n and (length % chunk_size) != 0:
                extra_by_chunk.setdefault(length // chunk_size, []).append(length)
        for lst in extra_by_chunk.values():
            lst.sort()

    ns_key = _canonical_namespace(
        namespace=namespace,
        model_id=model_id,
        kv_dtype=kv_dtype,
        tp_rank=tp_rank,
        pp_rank=pp_rank,
        kv_lora_rank=kv_lora_rank,
        qk_rope_head_dim=qk_rope_head_dim,
        num_layers=num_layers,
        lora_id=lora_id,
        mm_hash=mm_hash,
    )
    h = hashlib.sha256(f"horizonkv:v3:{ns_key}:{chunk_size}".encode("utf-8")).digest()
    full_chunks = n // chunk_size
    for ci in range(full_chunks):
        if ci in extra_by_chunk:
            base = ci * chunk_size
            for length in extra_by_chunk[ci]:
                rem = length - base
                tail_bytes = arr[base:length].tobytes()
                th = hashlib.sha256(h + b"T" + struct.pack("<I", rem) + tail_bytes).digest()
                yield length, th.hex()
        chunk_bytes = arr[ci * chunk_size : (ci + 1) * chunk_size].tobytes()
        h = hashlib.sha256(h + chunk_bytes).digest()
        yield (ci + 1) * chunk_size, h.hex()

    # Non-chunk-aligned tail lengths inside the final partial chunk
    base = full_chunks * chunk_size
    tail_lengths = list(extra_by_chunk.get(full_chunks, []))
    if (n % chunk_size) != 0 and n not in tail_lengths:
        tail_lengths.append(n)
    tail_lengths.sort()
    for length in tail_lengths:
        rem = length - base
        tail_bytes = arr[base:length].tobytes()
        th = hashlib.sha256(h + b"T" + struct.pack("<I", rem) + tail_bytes).digest()
        yield length, th.hex()


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@dataclass
class HorizonKVConnectorConfig:
    """Configuration for `HorizonKVConnector` (vLLM v1 + HorizonKV NVMe MLA backend)."""

    nvme_dir: str | Path
    kv_lora_rank: int = 512
    qk_rope_head_dim: int = 64
    num_layers: int = 1
    box_block_size: int = 16
    box_top_blocks: int = 64
    top_tokens: int = 256
    hot_window: int = 512
    sink: int = 16
    session_ttl_s: Optional[float] = None

    # Optional serving & retrieval tuning knobs
    mode: str = "full_restore"  # "full_restore" (default, standard vLLM) | "dc_box_demand" (requires allow_external_demand_attention=True)
    allow_external_demand_attention: bool = False
    device: str = "cpu"
    dtype: torch.dtype | str = torch.bfloat16
    k_per_query: int = 32
    expand_lo: int = -1
    expand_hi: int = 4
    max_l4_tokens: int = 2048
    max_cand_blocks: int = 0
    refresh_interval: int = 1
    box_scan_device: str = "auto"
    score_device: str = "auto"
    vllm_block_size: int = 16
    prefix_chunk_size: int = 16
    async_load: bool = False
    async_save: bool = False
    load_workers: int = 4
    use_o_direct: bool | str = False
    evict_box_page_cache: bool = True
    sbox_size: int = 8
    box_index_mode: Optional[str] = None
    tier_policy: str = "nvme"
    host_ram_budget_mib: Optional[float] = None
    return_restored_tensors: bool = False
    model_id: str = ""
    tp_rank: int = 0
    pp_rank: int = 0
    lora_id: str = ""
    mm_hash: str = ""

    def __post_init__(self) -> None:
        self.nvme_dir = Path(self.nvme_dir)
        self.kv_lora_rank = int(self.kv_lora_rank)
        self.qk_rope_head_dim = int(self.qk_rope_head_dim)
        self.num_layers = int(self.num_layers)
        self.box_block_size = int(self.box_block_size)
        self.box_top_blocks = int(self.box_top_blocks)
        self.top_tokens = int(self.top_tokens)
        self.hot_window = int(self.hot_window)
        self.sink = int(self.sink)
        self.allow_external_demand_attention = bool(self.allow_external_demand_attention)
        self.k_per_query = int(self.k_per_query)
        self.expand_lo = int(self.expand_lo)
        self.expand_hi = int(self.expand_hi)
        self.max_l4_tokens = int(self.max_l4_tokens)
        self.max_cand_blocks = int(self.max_cand_blocks)
        self.refresh_interval = max(1, int(self.refresh_interval))
        self.vllm_block_size = int(self.vllm_block_size)
        self.prefix_chunk_size = int(self.prefix_chunk_size)
        self.async_load = bool(self.async_load)
        self.async_save = bool(self.async_save)
        self.load_workers = max(1, int(self.load_workers))
        if isinstance(self.use_o_direct, str):
            low_dio = self.use_o_direct.strip().lower()
            if low_dio == "auto":
                self.use_o_direct = "auto"
            elif low_dio in ("true", "1", "yes"):
                self.use_o_direct = True
            elif low_dio in ("false", "0", "no"):
                self.use_o_direct = False
            else:
                raise ValueError(
                    f"use_o_direct must be False, True, or 'auto', got {self.use_o_direct!r}"
                )
        else:
            self.use_o_direct = bool(self.use_o_direct)
        self.evict_box_page_cache = bool(self.evict_box_page_cache)
        self.sbox_size = int(self.sbox_size)
        if self.sbox_size < 0:
            raise ValueError(f"sbox_size must be non-negative, got {self.sbox_size}")
        self.tier_policy = str(self.tier_policy).strip().lower()
        if self.tier_policy not in ("nvme", "ram_first", "auto"):
            raise ValueError(
                f"tier_policy must be 'nvme', 'ram_first', or 'auto', got {self.tier_policy!r}"
            )
        if self.box_index_mode is None or str(self.box_index_mode).strip() == "":
            self.box_index_mode = "auto" if self.tier_policy in ("auto", "ram_first") else "disk"
        else:
            self.box_index_mode = str(self.box_index_mode).strip().lower()
        if self.box_index_mode not in ("disk", "ram", "gpu", "auto"):
            raise ValueError(
                f"box_index_mode must be 'disk', 'ram', 'gpu', or 'auto', got {self.box_index_mode!r}"
            )
        if self.host_ram_budget_mib is not None:
            self.host_ram_budget_mib = float(self.host_ram_budget_mib)
            if not np.isfinite(self.host_ram_budget_mib) or self.host_ram_budget_mib < 0.0:
                raise ValueError(
                    f"host_ram_budget_mib must be finite and non-negative when set, got {self.host_ram_budget_mib}"
                )
        self.return_restored_tensors = bool(self.return_restored_tensors)
        self.model_id = str(self.model_id)
        self.tp_rank = int(self.tp_rank)
        self.pp_rank = int(self.pp_rank)
        self.lora_id = str(self.lora_id)
        self.mm_hash = str(self.mm_hash)
        if self.tp_rank < 0:
            raise ValueError(f"tp_rank must be non-negative, got {self.tp_rank}")
        if self.pp_rank < 0:
            raise ValueError(f"pp_rank must be non-negative, got {self.pp_rank}")
        _check_not_fp8_dtype(self.dtype)
        if isinstance(self.dtype, str):
            self.dtype = _str_to_dtype(self.dtype)
            _check_not_fp8_dtype(self.dtype)
        if self.session_ttl_s is not None:
            self.session_ttl_s = float(self.session_ttl_s)
            if self.session_ttl_s <= 0.0:
                raise ValueError(f"session_ttl_s must be positive when set, got {self.session_ttl_s}")
        if self.mode not in ("dc_box_demand", "full_restore"):
            raise ValueError(f"mode must be 'dc_box_demand' or 'full_restore', got {self.mode!r}")
        if self.kv_lora_rank <= 0 or self.qk_rope_head_dim <= 0:
            raise ValueError("kv_lora_rank and qk_rope_head_dim must be positive")
        if self.num_layers <= 0:
            raise ValueError(f"num_layers must be positive, got {self.num_layers}")
        if self.box_block_size <= 0 or self.vllm_block_size <= 0 or self.prefix_chunk_size <= 0:
            raise ValueError("box_block_size, vllm_block_size, and prefix_chunk_size must be positive")

    @property
    def latent_dim(self) -> int:
        return self.kv_lora_rank + self.qk_rope_head_dim

    @property
    def kv_dtype_str(self) -> str:
        return _dtype_to_str(self.dtype) if isinstance(self.dtype, torch.dtype) else str(self.dtype)

    @classmethod
    def from_vllm_config(
        cls,
        vllm_config: Any,
        kv_cache_config: Any = None,
    ) -> "HorizonKVConnectorConfig":
        """Extract `HorizonKVConnectorConfig` from a live vLLM v1 `VllmConfig`."""
        kv_transfer = getattr(vllm_config, "kv_transfer_config", None)
        extra = dict(getattr(kv_transfer, "kv_connector_extra_config", None) or {})
        model_cfg = getattr(vllm_config, "model_config", None)
        hf_cfg = getattr(model_cfg, "hf_config", None) if model_cfg is not None else None
        cache_cfg = getattr(vllm_config, "cache_config", None)
        dev_cfg = getattr(vllm_config, "device_config", None)
        parallel_cfg = getattr(vllm_config, "parallel_config", None)

        nvme_dir = extra.pop("nvme_dir", extra.pop("storage_dir", "/tmp/horizonkv_vllm"))
        kv_lora_rank = int(
            extra.pop("kv_lora_rank", getattr(hf_cfg, "kv_lora_rank", 512))
        )
        qk_rope_head_dim = int(
            extra.pop("qk_rope_head_dim", getattr(hf_cfg, "qk_rope_head_dim", 64))
        )
        num_layers = int(
            extra.pop(
                "num_layers",
                getattr(hf_cfg, "num_hidden_layers", getattr(kv_cache_config, "num_layers", 1)),
            )
        )
        vllm_block_size = int(
            extra.pop("vllm_block_size", getattr(cache_cfg, "block_size", 16))
        )
        cache_dtype = getattr(cache_cfg, "cache_dtype", None)
        if cache_dtype is not None and str(cache_dtype).lower() != "auto":
            _check_not_fp8_dtype(cache_dtype)
        dtype = extra.pop("dtype", getattr(model_cfg, "dtype", torch.bfloat16))
        if dtype == "auto" or dtype is None:
            dtype = torch.bfloat16
        _check_not_fp8_dtype(dtype)
        device = extra.pop("device", getattr(dev_cfg, "device_type", "cpu"))
        if device == "auto" or device is None:
            device = "cpu"
        model_id = str(extra.pop("model_id", getattr(model_cfg, "model", "")))
        if "tp_rank" in extra:
            tp_rank = int(extra.pop("tp_rank"))
        else:
            raw_tp = getattr(
                parallel_cfg,
                "tensor_parallel_rank",
                getattr(parallel_cfg, "tp_rank", getattr(parallel_cfg, "rank", 0)),
            )
            tp_rank = int(raw_tp or 0)
        if "pp_rank" in extra:
            pp_rank = int(extra.pop("pp_rank"))
        else:
            raw_pp = getattr(
                parallel_cfg,
                "pipeline_parallel_rank",
                getattr(parallel_cfg, "pp_rank", 0),
            )
            pp_rank = int(raw_pp or 0)
        lora_id = str(extra.pop("lora_id", ""))
        mm_hash = str(extra.pop("mm_hash", ""))
        sbox_size = int(extra.pop("sbox_size", 8))
        raw_box_index_mode = extra.pop("box_index_mode", None)
        box_index_mode = (
            None if raw_box_index_mode is None else str(raw_box_index_mode).strip().lower()
        )
        tier_policy = str(extra.pop("tier_policy", "nvme")).strip().lower()
        raw_ram_budget = extra.pop("host_ram_budget_mib", None)
        if raw_ram_budget is None or raw_ram_budget == "":
            host_ram_budget_mib: Optional[float] = None
        else:
            host_ram_budget_mib = float(raw_ram_budget)

        known = {
            f.name
            for f in cls.__dataclass_fields__.values()
        }
        filtered_extra = {k: v for k, v in extra.items() if k in known}
        return cls(
            nvme_dir=nvme_dir,
            kv_lora_rank=kv_lora_rank,
            qk_rope_head_dim=qk_rope_head_dim,
            num_layers=num_layers,
            vllm_block_size=vllm_block_size,
            dtype=dtype,
            device=str(device),
            model_id=model_id,
            tp_rank=tp_rank,
            pp_rank=pp_rank,
            lora_id=lora_id,
            mm_hash=mm_hash,
            sbox_size=sbox_size,
            box_index_mode=box_index_mode,
            tier_policy=tier_policy,
            host_ram_budget_mib=host_ram_budget_mib,
            **filtered_extra,
        )


# ---------------------------------------------------------------------------
# Content-Addressed Persistent Session Registry
# ---------------------------------------------------------------------------


@dataclass
class SessionEntry:
    """Persisted NVMe session metadata record stored in `nvme_dir/registry.json`."""

    prefix_hash: str
    session_id: str
    session_dir: str
    num_tokens: int
    num_layers: int
    kv_lora_rank: int
    qk_rope_head_dim: int
    box_block_size: int
    sink: int
    hot_window: int
    nvme_bytes: int
    created_at: float
    last_accessed_at: float
    expires_at: Optional[float] = None
    model_id: str = ""
    kv_dtype: str = ""
    tp_rank: int = 0
    pp_rank: int = 0
    lora_id: str = ""
    mm_hash: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def session_path(self) -> Path:
        return Path(self.session_dir)

    def is_expired(self, now: Optional[float] = None) -> bool:
        if self.expires_at is None:
            return False
        t = time.time() if now is None else now
        return t >= self.expires_at

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SessionEntry":
        return cls(
            prefix_hash=str(data["prefix_hash"]),
            session_id=str(data["session_id"]),
            session_dir=str(data["session_dir"]),
            num_tokens=int(data["num_tokens"]),
            num_layers=int(data["num_layers"]),
            kv_lora_rank=int(data["kv_lora_rank"]),
            qk_rope_head_dim=int(data["qk_rope_head_dim"]),
            box_block_size=int(data["box_block_size"]),
            sink=int(data["sink"]),
            hot_window=int(data["hot_window"]),
            nvme_bytes=int(data.get("nvme_bytes", 0)),
            created_at=float(data.get("created_at", 0.0)),
            last_accessed_at=float(data.get("last_accessed_at", 0.0)),
            expires_at=float(data["expires_at"]) if data.get("expires_at") is not None else None,
            model_id=str(data.get("model_id", "")),
            kv_dtype=str(data.get("kv_dtype", "")),
            tp_rank=int(data.get("tp_rank", 0)),
            pp_rank=int(data.get("pp_rank", 0)),
            lora_id=str(data.get("lora_id", "")),
            mm_hash=str(data.get("mm_hash", "")),
            metadata=dict(data.get("metadata", {})),
        )


class SessionRegistry:
    """Content-addressed `prefix_hash -> session_dir` index persisted at `nvme_dir/registry.json`.

    Provides LMCache / SGLang RadixAttention-style longest-prefix lookup over
    persisted HorizonKV NVMe sessions with atomic crash-safe updates, advisory
    cross-process `fcntl.flock` (`nvme_dir/.registry.lock`) + thread `RLock`,
    TTL expiration, cross-process reload detection, and reader-safe disk eviction.
    """

    def __init__(
        self,
        nvme_dir: str | Path,
        *,
        session_ttl_s: Optional[float] = None,
        prefix_chunk_size: int = 16,
        namespace: str = "",
        model_id: str = "",
        kv_dtype: str | torch.dtype = "",
        tp_rank: int = 0,
        pp_rank: int = 0,
        kv_lora_rank: int = 0,
        qk_rope_head_dim: int = 0,
        num_layers: int = 0,
        lora_id: str = "",
        mm_hash: str = "",
    ) -> None:
        self.nvme_dir = Path(nvme_dir)
        self.nvme_dir.mkdir(parents=True, exist_ok=True)
        self.sessions_root = self.nvme_dir / "sessions"
        self.registry_path = self.nvme_dir / "registry.json"
        self._lock_path = self.nvme_dir / ".registry.lock"
        self.session_ttl_s = float(session_ttl_s) if session_ttl_s is not None else None
        self.prefix_chunk_size = int(prefix_chunk_size)
        self.namespace = str(namespace)
        self.model_id = str(model_id)
        self.kv_dtype = _dtype_to_str(kv_dtype) if isinstance(kv_dtype, torch.dtype) else str(kv_dtype)
        self.tp_rank = int(tp_rank)
        self.pp_rank = int(pp_rank)
        self.kv_lora_rank = int(kv_lora_rank)
        self.qk_rope_head_dim = int(qk_rope_head_dim)
        self.num_layers = int(num_layers)
        self.lora_id = str(lora_id)
        self.mm_hash = str(mm_hash)

        self._lock = threading.RLock()
        self._flock_fd: int = -1
        self._flock_depth: int = 0
        self._flock_exclusive: bool = False
        self._entries: dict[str, SessionEntry] = {}  # prefix_hash -> SessionEntry
        self._session_id_index: dict[str, str] = {}  # session_id -> prefix_hash
        self._disk_sig: tuple[int, int, int] = (-1, -1, -1)  # (ino, mtime_ns, size)
        self.reload()

    @contextmanager
    def _locked(self, *, exclusive: bool = True) -> Iterator[None]:
        """Acquire thread `RLock` and cross-process advisory `fcntl.flock` on `.registry.lock`."""
        with self._lock:
            if self._flock_depth > 0:
                if exclusive and not self._flock_exclusive:
                    _flock(self._flock_fd, LOCK_EX)
                    self._flock_exclusive = True
                self._flock_depth += 1
                try:
                    yield
                finally:
                    self._flock_depth -= 1
                return

            self.nvme_dir.mkdir(parents=True, exist_ok=True)
            fd = os.open(str(self._lock_path), os.O_CREAT | os.O_RDWR, 0o600)
            acquired = False
            try:
                _flock(fd, LOCK_EX if exclusive else LOCK_SH)
                acquired = True
                self._flock_fd = fd
                self._flock_exclusive = exclusive
                self._flock_depth = 1
                try:
                    yield
                finally:
                    self._flock_depth = 0
                    self._flock_exclusive = False
                    self._flock_fd = -1
            finally:
                if acquired:
                    try:
                        _flock(fd, LOCK_UN)
                    except OSError:
                        pass
                try:
                    os.close(fd)
                except OSError:
                    pass

    def _current_disk_sig(self) -> tuple[int, int, int]:
        try:
            st = self.registry_path.stat()
            return int(st.st_ino), int(st.st_mtime_ns), int(st.st_size)
        except OSError:
            return (-1, -1, -1)

    def _reload_if_changed(self) -> None:
        sig = self._current_disk_sig()
        if sig != self._disk_sig:
            self.reload()

    def reload(self) -> None:
        """Load `registry.json` from NVMe into memory."""
        with self._locked(exclusive=False):
            if not self.registry_path.exists():
                self._entries.clear()
                self._session_id_index.clear()
                self._disk_sig = (-1, -1, -1)
                return
            raw = json.loads(self.registry_path.read_text(encoding="utf-8"))
            sessions_map = raw.get("sessions", {})
            entries: dict[str, SessionEntry] = {}
            sid_idx: dict[str, str] = {}
            for ph, rec in sessions_map.items():
                entry = SessionEntry.from_dict(rec)
                entries[ph] = entry
            for ph, entry in sorted(
                entries.items(),
                key=lambda kv: (kv[1].last_accessed_at, kv[1].created_at, kv[1].num_tokens, kv[0]),
            ):
                sid_idx[entry.session_id] = ph
            self._entries = entries
            self._session_id_index = sid_idx
            self._disk_sig = self._current_disk_sig()

    def _persist_locked(self) -> None:
        payload = {
            "format_version": 2,
            "prefix_hash_to_session_dir": {
                ph: entry.session_dir for ph, entry in self._entries.items()
            },
            "sessions": {ph: entry.to_dict() for ph, entry in self._entries.items()},
        }
        _atomic_write_json(self.registry_path, payload)
        self._disk_sig = self._current_disk_sig()

    def allocate_staging_dir(
        self,
        prefix_hash: str,
        *,
        tp_rank: Optional[int] = None,
        pp_rank: Optional[int] = None,
    ) -> Path:
        """Allocate a brand-new unique session directory (`{prefix_hash[:16]}_tp{tp}_pp{pp}_{uuid4[:12]}`).

        Never returns an existing live session directory so saves can NEVER `O_TRUNC`
        files held open by live readers or collide across TP/PP workers sharing `nvme_dir`.
        """
        safe = re.sub(r"[^a-zA-Z0-9_-]", "_", prefix_hash)[:16]
        eff_tp = self.tp_rank if tp_rank is None else int(tp_rank)
        eff_pp = self.pp_rank if pp_rank is None else int(pp_rank)
        return self.sessions_root / f"{safe}_tp{eff_tp}_pp{eff_pp}_{uuid.uuid4().hex[:12]}"

    def session_dir_for(
        self,
        prefix_hash: str,
        *,
        tp_rank: Optional[int] = None,
        pp_rank: Optional[int] = None,
    ) -> Path:
        """Allocate a unique staging directory for `prefix_hash` (alias of `allocate_staging_dir`)."""
        return self.allocate_staging_dir(prefix_hash, tp_rank=tp_rank, pp_rank=pp_rank)

    @staticmethod
    def verify_session_files(entry: SessionEntry) -> bool:
        """Verify that `meta.json` (or `session_meta.json`) and NVMe `.mla.blk`/`.mla.box` exist."""
        sdir = entry.session_path
        if not sdir.is_dir():
            return False
        meta_path = sdir / "meta.json"
        if not meta_path.exists():
            meta_path = sdir / "session_meta.json"
            if not meta_path.exists():
                return False
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception:
            return False
        layers = meta.get("layers", [])
        if not layers:
            return False
        for lm in layers:
            n_blocks = int(lm.get("n_blocks", 0))
            if n_blocks > 0:
                blk = sdir / lm["blk_file"]
                box = sdir / lm["box_file"]
                if not blk.is_file() or not box.is_file():
                    return False
                if blk.stat().st_size == 0 or box.stat().st_size == 0:
                    return False
            n_sboxes = int(lm.get("n_sboxes", 0))
            sbox_rel = lm.get("sbox_file")
            if n_sboxes > 0 and sbox_rel:
                sbox = sdir / sbox_rel
                if not sbox.is_file() or sbox.stat().st_size == 0:
                    return False
        return True

    def register_session(
        self,
        prefix_hash: str,
        session_dir: str | Path,
        *,
        num_tokens: int,
        num_layers: int,
        session_id: Optional[str] = None,
        kv_lora_rank: int = 512,
        qk_rope_head_dim: int = 64,
        box_block_size: int = 16,
        sink: int = 16,
        hot_window: int = 512,
        nvme_bytes: Optional[int] = None,
        model_id: Optional[str] = None,
        kv_dtype: Optional[str | torch.dtype] = None,
        tp_rank: Optional[int] = None,
        pp_rank: Optional[int] = None,
        lora_id: Optional[str] = None,
        mm_hash: Optional[str] = None,
        metadata: Optional[dict[str, Any]] = None,
    ) -> SessionEntry:
        """Register or atomically swap a persisted NVMe session in `registry.json`.

        Guarded by both `RLock` and cross-process `fcntl.flock(nvme_dir/.registry.lock)`.
        Any superseded session directory for the same `prefix_hash` is unlinked ONLY
        after the atomic `registry.json` swap completes AND only if no active reader
        currently holds it.
        """
        superseded_dir: Optional[Path] = None
        with self._locked(exclusive=True):
            self._reload_if_changed()
            sdir = Path(session_dir).resolve()
            now = time.time()
            expires = (now + self.session_ttl_s) if self.session_ttl_s is not None else None
            sid = session_id or f"sess_{prefix_hash[:16]}"
            actual_nvme = _dir_nvme_bytes(sdir) if nvme_bytes is None else int(nvme_bytes)

            eff_model = self.model_id if model_id is None else str(model_id)
            if kv_dtype is None:
                eff_dtype = self.kv_dtype
            elif isinstance(kv_dtype, torch.dtype):
                eff_dtype = _dtype_to_str(kv_dtype)
            else:
                eff_dtype = str(kv_dtype)
            eff_tp = self.tp_rank if tp_rank is None else int(tp_rank)
            eff_pp = self.pp_rank if pp_rank is None else int(pp_rank)
            eff_lora = self.lora_id if lora_id is None else str(lora_id)
            eff_mm = self.mm_hash if mm_hash is None else str(mm_hash)

            prev = self._entries.get(prefix_hash)
            if prev is not None:
                if prev.session_id != sid and self._session_id_index.get(prev.session_id) == prefix_hash:
                    self._session_id_index.pop(prev.session_id, None)
                prev_dir = prev.session_path.resolve()
                if prev_dir != sdir:
                    superseded_dir = prev_dir

            # Clean up any stale _session_id_index entries pointing to this prefix_hash
            for existing_sid, existing_ph in list(self._session_id_index.items()):
                if existing_ph == prefix_hash and existing_sid != sid:
                    self._session_id_index.pop(existing_sid, None)

            # Clean up stale _session_id_index mapping if `sid` previously pointed to another prefix_hash
            old_ph_for_sid = self._session_id_index.get(sid)
            if old_ph_for_sid is not None and old_ph_for_sid != prefix_hash:
                self._session_id_index.pop(sid, None)
                old_entry = self._entries.get(old_ph_for_sid)
                if old_entry is not None and old_entry.session_id == sid:
                    fallback_sid = f"sess_{old_ph_for_sid[:16]}"
                    old_entry.session_id = fallback_sid
                    if fallback_sid not in self._session_id_index:
                        self._session_id_index[fallback_sid] = old_ph_for_sid

            entry = SessionEntry(
                prefix_hash=prefix_hash,
                session_id=sid,
                session_dir=str(sdir),
                num_tokens=int(num_tokens),
                num_layers=int(num_layers),
                kv_lora_rank=int(kv_lora_rank),
                qk_rope_head_dim=int(qk_rope_head_dim),
                box_block_size=int(box_block_size),
                sink=int(sink),
                hot_window=int(hot_window),
                nvme_bytes=actual_nvme,
                created_at=now if prev is None else prev.created_at,
                last_accessed_at=now,
                expires_at=expires,
                model_id=eff_model,
                kv_dtype=eff_dtype,
                tp_rank=eff_tp,
                pp_rank=eff_pp,
                lora_id=eff_lora,
                mm_hash=eff_mm,
                metadata=dict(metadata or {}),
            )
            self._entries[prefix_hash] = entry
            self._session_id_index[sid] = prefix_hash
            self._persist_locked()

            # Ensure no other live registry entry still references superseded_dir
            if superseded_dir is not None and any(
                e.session_path.resolve() == superseded_dir for e in self._entries.values()
            ):
                superseded_dir = None

        # Only unlink superseded directory AFTER the atomic swap AND only if no reader holds it!
        if superseded_dir is not None:
            _try_unlink_superseded_dir(superseded_dir)

        return entry

    def get_session_dir(self, prefix_hash: str) -> Optional[Path]:
        """Direct `prefix_hash -> session_dir` lookup (returns `None` if missing or expired)."""
        entry = self.lookup_prefix_hash(prefix_hash, touch=False)
        return entry.session_path if entry is not None else None

    def lookup_prefix_hash(
        self,
        prefix_hash: str,
        *,
        touch: bool = False,
        verify_files: bool = True,
    ) -> Optional[SessionEntry]:
        with self._locked(exclusive=touch):
            self._reload_if_changed()
            entry = self._entries.get(prefix_hash)
            if entry is None:
                return None
            now = time.time()
            if entry.is_expired(now):
                return None
            if verify_files and not self.verify_session_files(entry):
                return None
            if touch:
                entry.last_accessed_at = now
                if self.session_ttl_s is not None:
                    entry.expires_at = now + self.session_ttl_s
                self._persist_locked()
            return entry

    def lookup_session_id(
        self,
        session_id: str,
        *,
        touch: bool = False,
        verify_files: bool = True,
    ) -> Optional[SessionEntry]:
        with self._locked(exclusive=touch):
            self._reload_if_changed()
            ph = self._session_id_index.get(session_id)
            if ph is None:
                return None
            return self.lookup_prefix_hash(ph, touch=touch, verify_files=verify_files)

    def match_tokens(
        self,
        token_ids: Sequence[int],
        *,
        session_id: Optional[str] = None,
        verify_files: bool = True,
        model_id: Optional[str] = None,
        kv_dtype: Optional[str | torch.dtype] = None,
        tp_rank: Optional[int] = None,
        pp_rank: Optional[int] = None,
        kv_lora_rank: Optional[int] = None,
        qk_rope_head_dim: Optional[int] = None,
        num_layers: Optional[int] = None,
        lora_id: Optional[str] = None,
        mm_hash: Optional[str] = None,
    ) -> Optional[SessionEntry]:
        """Find the longest persisted NVMe prefix match strictly verified by content-addressed `prefix_hash`.

        NEVER falls back to matching by `session_id` without verifying the exact `token_ids` prefix hash.
        """
        del session_id  # Intentionally unused: prefix matching MUST verify content-addressed token_ids!
        if not token_ids:
            return None

        eff_model = self.model_id if model_id is None else str(model_id)
        if kv_dtype is None:
            eff_dtype = self.kv_dtype
        elif isinstance(kv_dtype, torch.dtype):
            eff_dtype = _dtype_to_str(kv_dtype)
        else:
            eff_dtype = str(kv_dtype)
        eff_tp = self.tp_rank if tp_rank is None else int(tp_rank)
        eff_pp = self.pp_rank if pp_rank is None else int(pp_rank)
        eff_dc = self.kv_lora_rank if kv_lora_rank is None else int(kv_lora_rank)
        eff_dpe = self.qk_rope_head_dim if qk_rope_head_dim is None else int(qk_rope_head_dim)
        eff_nl = self.num_layers if num_layers is None else int(num_layers)
        eff_lora = self.lora_id if lora_id is None else str(lora_id)
        eff_mm = self.mm_hash if mm_hash is None else str(mm_hash)

        with self._locked(exclusive=False):
            self._reload_if_changed()
            now = time.time()
            best: Optional[SessionEntry] = None

            extra_lengths = {
                e.num_tokens
                for e in self._entries.values()
                if not e.is_expired(now) and (e.num_tokens % self.prefix_chunk_size) != 0
            }
            for _, ph in _iter_prefix_hashes(
                token_ids,
                chunk_size=self.prefix_chunk_size,
                namespace=self.namespace,
                model_id=eff_model,
                kv_dtype=eff_dtype,
                tp_rank=eff_tp,
                pp_rank=eff_pp,
                kv_lora_rank=eff_dc,
                qk_rope_head_dim=eff_dpe,
                num_layers=eff_nl,
                lora_id=eff_lora,
                mm_hash=eff_mm,
                extra_lengths=extra_lengths or None,
            ):
                cand = self._entries.get(ph)
                if cand is None or cand.is_expired(now):
                    continue
                if verify_files and not self.verify_session_files(cand):
                    continue
                if best is None or cand.num_tokens > best.num_tokens:
                    best = cand

            return best

    def list_sessions(self, *, include_expired: bool = False) -> list[SessionEntry]:
        """List all persisted sessions ordered by `created_at` ascending."""
        with self._locked(exclusive=False):
            self._reload_if_changed()
            now = time.time()
            out = [
                e
                for e in self._entries.values()
                if include_expired or not e.is_expired(now)
            ]
            out.sort(key=lambda e: (e.created_at, e.prefix_hash))
            return out

    def evict_session(self, key: str) -> bool:
        """Evict a session by `prefix_hash` OR `session_id`, honoring active reader pins & flock.

        Persists the updated `registry.json` first, then routes directory deletion
        strictly through `_try_unlink_superseded_dir` so any directory held by an
        active reader is deferred and reaped once the last reader releases its pin.
        """
        unlink_dir: Optional[Path] = None
        with self._locked(exclusive=True):
            self._reload_if_changed()
            ph = key if key in self._entries else self._session_id_index.get(key)
            if ph is None:
                return False
            entry = self._entries.pop(ph)
            for existing_sid, existing_ph in list(self._session_id_index.items()):
                if existing_ph == ph:
                    self._session_id_index.pop(existing_sid, None)
            self._persist_locked()

            sdir = entry.session_path.resolve()
            if not any(e.session_path.resolve() == sdir for e in self._entries.values()):
                unlink_dir = sdir

        if unlink_dir is not None:
            _try_unlink_superseded_dir(unlink_dir)
        if self.sessions_root.exists():
            try:
                if not any(self.sessions_root.iterdir()):
                    self.sessions_root.rmdir()
            except OSError:
                pass
        return True

    def evict_expired(self) -> list[str]:
        """Evict all TTL-expired sessions from `registry.json`, deferring pinned directories cleanly."""
        dirs_to_unlink: list[Path] = []
        with self._locked(exclusive=True):
            self._reload_if_changed()
            now = time.time()
            expired = [ph for ph, e in self._entries.items() if e.is_expired(now)]
            if not expired:
                return []
            removed_dirs: list[Path] = []
            for ph in expired:
                entry = self._entries.pop(ph)
                for existing_sid, existing_ph in list(self._session_id_index.items()):
                    if existing_ph == ph:
                        self._session_id_index.pop(existing_sid, None)
                removed_dirs.append(entry.session_path.resolve())
            self._persist_locked()
            live_dirs = {e.session_path.resolve() for e in self._entries.values()}
            dirs_to_unlink = [d for d in dict.fromkeys(removed_dirs) if d not in live_dirs]

        for sdir in dirs_to_unlink:
            _try_unlink_superseded_dir(sdir)
        if self.sessions_root.exists():
            try:
                if not any(self.sessions_root.iterdir()):
                    self.sessions_root.rmdir()
            except OSError:
                pass
        return expired

    def total_nvme_bytes(self) -> int:
        with self._locked(exclusive=False):
            self._reload_if_changed()
            total = 0
            seen: set[Path] = set()
            for entry in self._entries.values():
                p = entry.session_path
                if p not in seen:
                    seen.add(p)
                    total += _dir_nvme_bytes(p)
            return total


# ---------------------------------------------------------------------------
# vLLM v1 Step Metadata Structures
# ---------------------------------------------------------------------------


@dataclass
class RequestLoadSpec:
    """Scheduler -> Worker instruction describing one cold NVMe session to load."""

    request_id: str
    prefix_hash: str
    session_id: str
    session_dir: str
    num_external_tokens: int
    block_ids: list[int] = field(default_factory=list)
    mode: str = "full_restore"
    num_computed_tokens: int = 0


@dataclass
class RequestSaveSpec:
    """Scheduler -> Worker instruction describing one request whose KV prefix should be persisted."""

    request_id: str
    token_ids: list[int]
    prefix_hash: str
    session_id: str
    session_dir: str
    block_ids: list[int] = field(default_factory=list)
    num_tokens: int = 0
    num_computed_tokens: int = 0
    token_start: Optional[int] = None
    token_end: Optional[int] = None
    num_scheduled_tokens: Optional[int] = None
    lora_id: str = ""
    mm_hash: str = ""


@dataclass
class HorizonConnectorMetadata(KVConnectorMetadata):
    """Per-step connector metadata sent from vLLM Scheduler to Worker(s)."""

    requests_to_load: dict[str, RequestLoadSpec] = field(default_factory=dict)
    requests_to_save: dict[str, RequestSaveSpec] = field(default_factory=dict)


@dataclass
class _ActiveSaveSession:
    spec: RequestSaveSpec
    session: TorchHorizonMLASession
    layer_name_to_idx: dict[str, int] = field(default_factory=dict)
    base_offset: int = 0
    skipped_partial_prefix: bool = False
    pending_layer_futures: dict[int, concurrent.futures.Future] = field(default_factory=dict)


class _CudaPinnedStage:
    """Reusable pinned host staging buffers for zero-sync CUDA H2D scatter."""

    def __init__(self) -> None:
        self.cap_rows: int = 0
        self.d_c: int = 0
        self.d_pe: int = 0
        self.c_i8: Optional[torch.Tensor] = None
        self.pe_i8: Optional[torch.Tensor] = None
        self.cs: Optional[torch.Tensor] = None
        self.ps: Optional[torch.Tensor] = None
        self.phys: Optional[torch.Tensor] = None
        self.slots: Optional[torch.Tensor] = None
        self.local_idx: Optional[torch.Tensor] = None
        self.ev: Optional[torch.cuda.Event] = None

    def ensure(self, rows: int, d_c: int, d_pe: int) -> None:
        if rows <= self.cap_rows and d_c == self.d_c and d_pe == self.d_pe:
            return
        cap = max(rows, self.cap_rows * 2 if (d_c == self.d_c and d_pe == self.d_pe) else rows)
        self.c_i8 = torch.empty((cap, d_c), dtype=torch.int8, device="cpu", pin_memory=True)
        self.pe_i8 = torch.empty((cap, d_pe), dtype=torch.int8, device="cpu", pin_memory=True)
        self.cs = torch.empty((cap,), dtype=torch.float32, device="cpu", pin_memory=True)
        self.ps = torch.empty((cap,), dtype=torch.float32, device="cpu", pin_memory=True)
        self.phys = torch.empty((cap,), dtype=torch.long, device="cpu", pin_memory=True)
        self.slots = torch.empty((cap,), dtype=torch.long, device="cpu", pin_memory=True)
        self.local_idx = torch.empty((cap,), dtype=torch.long, device="cpu", pin_memory=True)
        self.cap_rows = cap
        self.d_c = d_c
        self.d_pe = d_pe
        if self.ev is None:
            self.ev = torch.cuda.Event()


class _CudaWorkerSlot:
    """Per-worker dedicated CUDA H2D stream + double-buffered pinned staging ring."""

    def __init__(self, device: torch.device) -> None:
        self.device = device
        self.stream = torch.cuda.Stream(device=device)
        self.stages = (_CudaPinnedStage(), _CudaPinnedStage())
        self.in_use = (False, False)
        self.cursor = 0
        self.lock = threading.Lock()

    def next_stage(self, rows: int, d_c: int, d_pe: int) -> tuple[int, _CudaPinnedStage]:
        idx = self.cursor & 1
        self.cursor += 1
        st = self.stages[idx]
        if self.in_use[idx] and st.ev is not None:
            st.ev.synchronize()
        st.ensure(rows, d_c, d_pe)
        return idx, st

    def mark_recorded(self, idx: int) -> None:
        st = self.stages[idx]
        assert st.ev is not None
        st.ev.record(self.stream)
        if idx == 0:
            self.in_use = (True, self.in_use[1])
        else:
            self.in_use = (self.in_use[0], True)


# ---------------------------------------------------------------------------
# Internal Helpers for vLLM Object Introspection & Session Persistence
# ---------------------------------------------------------------------------


def _extract_request_id(request_or_id: Any) -> str:
    if isinstance(request_or_id, str):
        return request_or_id
    for attr in ("request_id", "req_id", "id"):
        val = getattr(request_or_id, attr, None)
        if val is not None:
            return str(val)
    raise TypeError(f"Cannot extract request_id from object of type {type(request_or_id)!r}")


def _extract_token_ids(request: Any) -> list[int]:
    if isinstance(request, torch.Tensor):
        return [int(t) for t in request.detach().cpu().reshape(-1).tolist()]
    if isinstance(request, np.ndarray):
        return [int(t) for t in request.reshape(-1).tolist()]
    if isinstance(request, (list, tuple)):
        return [int(t) for t in request]
    for attr in ("all_token_ids", "prompt_token_ids", "token_ids"):
        val = getattr(request, attr, None)
        if val is not None:
            if isinstance(val, torch.Tensor):
                return [int(t) for t in val.detach().cpu().reshape(-1).tolist()]
            if isinstance(val, np.ndarray):
                return [int(t) for t in val.reshape(-1).tolist()]
            return [int(t) for t in val]
    return []


def _extract_session_id(request: Any) -> Optional[str]:
    if request is None or isinstance(request, str):
        return None
    kv_params = getattr(request, "kv_transfer_params", None)
    if isinstance(kv_params, dict):
        sid = kv_params.get("horizon_session_id") or kv_params.get("session_id")
        if sid is not None:
            return str(sid)
    sid = getattr(request, "session_id", None)
    return str(sid) if sid is not None else None


def _extract_lora_id(request: Any) -> Optional[str]:
    if request is None or isinstance(request, str):
        return None
    lora_req = getattr(request, "lora_request", None)
    if lora_req is not None:
        for attr in ("lora_name", "lora_int_id", "id", "name"):
            val = getattr(lora_req, attr, None)
            if val is not None and str(val) != "":
                return str(val)
    kv_params = getattr(request, "kv_transfer_params", None)
    if isinstance(kv_params, dict) and kv_params.get("lora_id") is not None:
        return str(kv_params["lora_id"])
    val = getattr(request, "lora_id", None)
    return str(val) if val is not None else None


def _extract_mm_hash(request: Any) -> Optional[str]:
    if request is None or isinstance(request, str):
        return None
    kv_params = getattr(request, "kv_transfer_params", None)
    if isinstance(kv_params, dict) and kv_params.get("mm_hash") is not None:
        return str(kv_params["mm_hash"])
    val = getattr(request, "mm_hash", None)
    if val is not None:
        return str(val)
    hashes = getattr(request, "mm_hashes", None)
    if hashes:
        if isinstance(hashes, str):
            return hashes
        try:
            return "|".join(str(x) for x in hashes)
        except TypeError:
            return str(hashes)
    return None


def _meta_get(attn_metadata: Any, kwargs: dict[str, Any], *keys: str) -> Any:
    """Look up the first non-None value across `kwargs` and `attn_metadata` (dict or object)."""
    for k in keys:
        if k in kwargs and kwargs[k] is not None:
            return kwargs[k]
    if isinstance(attn_metadata, dict):
        for k in keys:
            val = attn_metadata.get(k)
            if val is not None:
                return val
    elif attn_metadata is not None:
        for k in keys:
            val = getattr(attn_metadata, k, None)
            if val is not None:
                return val
    return None


def _to_int_list(val: Any) -> list[int]:
    if isinstance(val, torch.Tensor):
        return [int(x) for x in val.detach().cpu().reshape(-1).tolist()]
    if isinstance(val, np.ndarray):
        return [int(x) for x in val.reshape(-1).tolist()]
    return [int(x) for x in val]


def _extract_block_ids(blocks: Any) -> list[int]:
    if blocks is None:
        return []
    if isinstance(blocks, torch.Tensor):
        return [int(x) for x in blocks.detach().cpu().reshape(-1).tolist()]
    if isinstance(blocks, np.ndarray):
        return [int(x) for x in blocks.reshape(-1).tolist()]
    if isinstance(blocks, (list, tuple)):
        if blocks and isinstance(blocks[0], (list, tuple)):
            return [int(x) for x in blocks[0]]
        return [int(x) for x in blocks]
    getter = getattr(blocks, "get_block_ids", None)
    if callable(getter):
        raw = getter()
        return _extract_block_ids(raw)
    raw_blocks = getattr(blocks, "blocks", None)
    if raw_blocks is not None:
        if raw_blocks and hasattr(raw_blocks[0], "block_id"):
            return [int(b.block_id) for b in raw_blocks]
        return _extract_block_ids(raw_blocks)
    return []


def _extract_kv_caches(
    forward_context: Any,
    kwargs: dict[str, Any],
) -> dict[str, torch.Tensor]:
    """Locate per-layer vLLM paged KV cache tensors from `forward_context` or `kwargs`."""
    if "kv_caches" in kwargs and isinstance(kwargs["kv_caches"], dict):
        return kwargs["kv_caches"]
    if isinstance(forward_context, dict):
        if "kv_caches" in forward_context and isinstance(forward_context["kv_caches"], dict):
            return forward_context["kv_caches"]
        if forward_context and all(isinstance(v, torch.Tensor) for v in forward_context.values()):
            return forward_context
    if forward_context is not None:
        direct = getattr(forward_context, "kv_caches", None)
        if isinstance(direct, dict):
            return direct
        # Native vLLM v1 ForwardContext.no_compile_layers -> attn_layer.kv_cache[virtual_engine]
        layers = getattr(forward_context, "no_compile_layers", None)
        if isinstance(layers, dict):
            ve = int(getattr(forward_context, "virtual_engine", 0))
            out: dict[str, torch.Tensor] = {}
            for lname, attn_mod in layers.items():
                kvc = getattr(attn_mod, "kv_cache", None)
                if isinstance(kvc, (list, tuple)) and ve < len(kvc) and isinstance(kvc[ve], torch.Tensor):
                    out[lname] = kvc[ve]
                elif isinstance(kvc, torch.Tensor):
                    out[lname] = kvc
            if out:
                return out
    return {}


def _extract_queries(
    forward_context: Any,
    kwargs: dict[str, Any],
) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    """Extract optional per-layer `(q_nope_abs, q_pe)` queries from `forward_context` or `kwargs`."""
    for src in (kwargs, forward_context if isinstance(forward_context, dict) else None):
        if src is not None and isinstance(src.get("queries"), dict):
            return src["queries"]
    if forward_context is not None and not isinstance(forward_context, dict):
        q = getattr(forward_context, "queries", None)
        if isinstance(q, dict):
            return q
    return {}


def _load_torch_mla_session_from_dir(
    session_dir: Path,
    *,
    device: str | torch.device,
    dtype: torch.dtype,
    box_scan_device: str,
    score_device: str,
    evict_box_page_cache: Optional[bool] = None,
    sbox_size: Optional[int] = None,
    box_index_mode: Optional[str] = None,
    tier_policy: Optional[str] = None,
    host_ram_budget_mib: Optional[float] = None,
    use_o_direct: Optional[bool | str] = None,
) -> TorchHorizonMLASession:
    """Open a persisted NVMe `TorchHorizonMLASession` at `0 B` Host RAM (no cold reads)."""
    sdir = Path(session_dir)
    eff_box_scan_device = _effective_box_scan_device(device, box_scan_device)
    tier_candidates: dict[str, Any] = {
        "host_ram_budget_mib": host_ram_budget_mib,
    }
    if sbox_size is not None:
        tier_candidates["sbox_size"] = int(sbox_size)
    if box_index_mode is not None:
        tier_candidates["box_index_mode"] = str(box_index_mode)
    if tier_policy is not None:
        tier_candidates["tier_policy"] = str(tier_policy)
    if use_o_direct is not None:
        tier_candidates["use_o_direct"] = use_o_direct

    if (sdir / "session_meta.json").exists() and (sdir / "hot_state.pt").exists():
        load_extra = _filter_supported_kwargs(
            TorchHorizonMLASession.load_session,
            tier_candidates,
        )
        sess = TorchHorizonMLASession.load_session(
            sdir,
            device=device,
            dtype=dtype,
            box_scan_device=eff_box_scan_device,
            score_device=score_device,
            evict_box_page_cache=evict_box_page_cache,
            unlink_on_close=False,
            **load_extra,
        )
    elif (sdir / "meta.json").exists() and (sdir / "state.npz").exists():
        meta = json.loads((sdir / "meta.json").read_text(encoding="utf-8"))
        layer_metas: list[dict[str, Any]] = meta["layers"]
        layers: list[TorchHorizonMLACache] = []
        per_layer_tier_candidates = dict(tier_candidates)
        if host_ram_budget_mib is not None:
            per_layer_tier_candidates["host_ram_budget_mib"] = float(host_ram_budget_mib) / max(
                1, len(layer_metas)
            )
        layer_extra = _filter_supported_kwargs(
            TorchHorizonMLACache._from_exported_layer,
            per_layer_tier_candidates,
        )
        with np.load(sdir / "state.npz") as npz:
            for li, lmeta in enumerate(layer_metas):
                dtypes_map = lmeta.get("npz_dtypes", {})
                prefix = f"L{li:03d}_"
                hot_tensors: dict[str, torch.Tensor] = {}
                for key in (
                    "sink_c",
                    "sink_pe",
                    "sink_pos",
                    "hot_c",
                    "hot_pe",
                    "hot_pos",
                    "tail_c",
                    "tail_pe",
                    "tail_cs",
                    "tail_ps",
                    "tail_pos",
                ):
                    arr_key = prefix + key
                    hot_tensors[key] = _npz_array_to_tensor(npz[arr_key], dtypes_map[key])
                for opt_key in ("dec_c", "dec_pe", "dec_pos"):
                    arr_key = prefix + opt_key
                    if arr_key in npz and opt_key in dtypes_map:
                        hot_tensors[opt_key] = _npz_array_to_tensor(npz[arr_key], dtypes_map[opt_key])
                layers.append(
                    TorchHorizonMLACache._from_exported_layer(
                        sdir,
                        lmeta,
                        hot_tensors,
                        device=device,
                        dtype=dtype,
                        box_scan_device=eff_box_scan_device,
                        score_device=score_device,
                        evict_box_page_cache=evict_box_page_cache,
                        unlink_on_close=False,
                        **layer_extra,
                    )
                )
        first = layer_metas[0]
        sess_extra = _filter_supported_kwargs(
            TorchHorizonMLASession,
            tier_candidates,
        )
        sess = TorchHorizonMLASession(
            num_layers=len(layers),
            kv_lora_rank=int(first["kv_lora_rank"]),
            qk_rope_head_dim=int(first["qk_rope_head_dim"]),
            device=device,
            dtype=dtype,
            disk_dir=sdir,
            unlink_on_close=False,
            _layers=layers,
            **sess_extra,
        )
    else:
        raise FileNotFoundError(
            f"Persisted HorizonKV session missing metadata/state files in {sdir}"
        )

    # Ensure OS page cache stays flat on Linux immediately upon opening NVMe FDs
    for layer in sess.layers:
        if layer._blk_fd >= 0:
            _fadvise_dontneed(layer._blk_fd, 0, 0)
        if layer._box_fd >= 0 and layer.evict_box_page_cache:
            _fadvise_dontneed(layer._box_fd, 0, 0)
        sbox_fd = getattr(layer, "_sbox_fd", -1)
        if sbox_fd >= 0 and layer.evict_box_page_cache:
            _fadvise_dontneed(sbox_fd, 0, 0)
    return sess


def _save_torch_mla_session_atomic(
    session: TorchHorizonMLASession,
    session_dir: Path,
    *,
    prefix_hash: str,
    session_id: str,
    request_id: str,
    layer_name_to_idx: dict[str, int],
) -> tuple[int, int, int]:
    """Persist `TorchHorizonMLASession` atomically to `session_dir`.

    Writes:
      - `layer_{li:03d}.mla.blk` & `layer_{li:03d}.mla.box` (in-place zero-copy flush, `unlink_on_close=False`)
      - `meta.json` (atomic temp -> fsync -> os.replace)
      - `state.npz` (atomic temp -> fsync -> os.replace, bit-exact bf16)
      - `session_index.json` (atomic temp -> fsync -> os.replace)
      - `session_meta.json` & `hot_state.pt` (atomic, 100% compatible with `TorchHorizonMLASession.load_session`)

    Returns `(num_tokens, nvme_bytes, pre_close_host_bytes)`.
    """
    sdir = Path(session_dir)
    sdir.mkdir(parents=True, exist_ok=True)

    layer_metas: list[dict[str, Any]] = []
    all_hot: list[dict[str, torch.Tensor]] = []
    npz_arrays: dict[str, np.ndarray] = {}
    layer_index_entries: list[dict[str, Any]] = []

    pre_close_host_bytes = session.host_bytes()
    num_tokens = max((layer.offset for layer in session.layers), default=0)

    def _export_one(li_layer: tuple[int, TorchHorizonMLACache]) -> tuple[int, dict[str, Any], dict[str, torch.Tensor], dict[str, np.ndarray], dict[str, Any]]:
        li, layer = li_layer
        lmeta, lhot = layer._export_layer_state(sdir, file_stem=f"layer_{li:03d}")
        lmeta["layer_idx"] = li

        dtypes_map: dict[str, str] = {}
        local_npz: dict[str, np.ndarray] = {}
        for k, tensor in lhot.items():
            arr, dt_str = _tensor_to_npz_array(tensor)
            local_npz[f"L{li:03d}_{k}"] = arr
            dtypes_map[k] = dt_str
        lmeta["npz_dtypes"] = dtypes_map

        blk_path = sdir / lmeta["blk_file"]
        box_path = sdir / lmeta["box_file"]
        sbox_rel = lmeta.get("sbox_file")
        sbox_path = (sdir / sbox_rel) if sbox_rel else None
        idx_entry = {
            "layer_idx": li,
            "offset": int(lmeta.get("offset", layer.offset)),
            "n_sink": int(lmeta.get("n_sink", layer.n_sink)),
            "hot_len": int(lmeta.get("hot_len", layer.hot_len)),
            "n_cold": int(lmeta.get("n_cold", layer.n_cold)),
            "n_blocks": int(lmeta.get("n_blocks", layer.n_blocks)),
            "n_sboxes": int(lmeta.get("n_sboxes", getattr(layer, "n_sboxes", 0))),
            "sbox_size": int(lmeta.get("sbox_size", getattr(layer, "sbox_size", 0))),
            "tail_n": int(lmeta.get("tail_n", layer._tail_n)),
            "blk_file": lmeta["blk_file"],
            "box_file": lmeta["box_file"],
            "sbox_file": sbox_rel,
            "blk_bytes": int(blk_path.stat().st_size) if blk_path.exists() else 0,
            "box_bytes": int(box_path.stat().st_size) if box_path.exists() else 0,
            "sbox_bytes": int(sbox_path.stat().st_size) if (sbox_path is not None and sbox_path.exists()) else 0,
        }
        return li, lmeta, lhot, local_npz, idx_entry

    n_layers_sess = len(session.layers)
    if n_layers_sess > 1:
        with concurrent.futures.ThreadPoolExecutor(
            max_workers=min(4, n_layers_sess), thread_name_prefix="hkv-save-export"
        ) as ex:
            exported = list(ex.map(_export_one, enumerate(session.layers)))
    else:
        exported = [_export_one((li, layer)) for li, layer in enumerate(session.layers)]

    exported.sort(key=lambda item: item[0])
    for _, lmeta, lhot, local_npz, idx_entry in exported:
        layer_metas.append(lmeta)
        all_hot.append(lhot)
        npz_arrays.update(local_npz)
        layer_index_entries.append(idx_entry)

    nvme_bytes = _dir_nvme_bytes(sdir)
    first_meta = layer_metas[0] if layer_metas else {}

    # 1 & 2. Persist hot_state.pt and state.npz concurrently (both atomic temp -> fsync -> os.replace)
    hot_file = "hot_state.pt"
    with concurrent.futures.ThreadPoolExecutor(max_workers=2, thread_name_prefix="hkv-save-blob") as blob_ex:
        f_pt = blob_ex.submit(_atomic_torch_save, sdir / hot_file, all_hot)
        f_npz = blob_ex.submit(_atomic_save_npz, sdir / "state.npz", npz_arrays)
        f_pt.result()
        f_npz.result()

    native_envelope = {
        "format_version": 1,
        "session_type": "multi_layer",
        "num_layers": len(session.layers),
        "total_tokens": num_tokens,
        "hot_state_file": hot_file,
        "layers": layer_metas,
    }
    _atomic_write_json(sdir / "session_meta.json", native_envelope)

    connector_meta = {
        "format_version": 1,
        "family": "mla",
        "prefix_hash": prefix_hash,
        "session_id": session_id,
        "request_id": request_id,
        "num_tokens": num_tokens,
        "num_layers": len(session.layers),
        "kv_lora_rank": int(first_meta.get("kv_lora_rank", 0)),
        "qk_rope_head_dim": int(first_meta.get("qk_rope_head_dim", 0)),
        "box_block_size": int(first_meta.get("box_block_size", 16)),
        "sbox_size": int(first_meta.get("sbox_size", 0)),
        "box_index_mode": str(first_meta.get("box_index_mode", "disk")),
        "sink": int(first_meta.get("sink", 16)),
        "hot_window": int(first_meta.get("hot_window", 512)),
        "dtype": str(first_meta.get("dtype", "bfloat16")),
        "nvme_bytes": nvme_bytes,
        "host_bytes": pre_close_host_bytes,
        "state_file": "state.npz",
        "created_at": time.time(),
        "layers": layer_metas,
    }
    _atomic_write_json(sdir / "meta.json", connector_meta)

    session_index = {
        "format_version": 1,
        "prefix_hash": prefix_hash,
        "session_id": session_id,
        "num_tokens": num_tokens,
        "num_layers": len(session.layers),
        "nvme_bytes": nvme_bytes,
        "layer_name_to_idx": dict(layer_name_to_idx),
        "layers": layer_index_entries,
    }
    _atomic_write_json(sdir / "session_index.json", session_index)

    # Ensure both the new staging directory and its parent are fsynced before publishing in registry.json
    _fsync_dir(sdir)
    _fsync_dir(sdir.parent)

    return num_tokens, nvme_bytes, pre_close_host_bytes


# ---------------------------------------------------------------------------
# HorizonKVConnector (vLLM v1 Scheduler + Worker Lifecycle)
# ---------------------------------------------------------------------------


class HorizonKVConnector(KVConnectorBase_V1):
    """vLLM v1 KVConnector backed by HorizonKV's persistent NVMe DC-Box MLA engine.

    Supports:
      - Standalone instantiation: `HorizonKVConnector(HorizonKVConnectorConfig(...))`
      - Positional vLLM v1 instantiation: `HorizonKVConnector(vllm_config, role, kv_cache_config)`
      - Keyword vLLM 0.32.0+ instantiation: `HorizonKVConnector(vllm_config=..., role=..., kv_cache_config=...)`
    """

    def __init__(
        self,
        config: HorizonKVConnectorConfig | Any = None,
        role: KVConnectorRole = KVConnectorRole.WORKER,
        kv_cache_config: Any = None,
        *,
        vllm_config: Any = None,
    ) -> None:
        if config is not None and vllm_config is not None:
            raise TypeError(
                "HorizonKVConnector received both `config` and `vllm_config`; "
                "pass either `config` or `vllm_config`, not both."
            )
        if config is None and vllm_config is None:
            raise TypeError("HorizonKVConnector requires `config` or `vllm_config`.")

        effective_cfg = vllm_config if config is None else config
        if isinstance(effective_cfg, HorizonKVConnectorConfig):
            self.config = effective_cfg
            vllm_cfg = None
        else:
            vllm_cfg = effective_cfg
            self.config = HorizonKVConnectorConfig.from_vllm_config(
                effective_cfg, kv_cache_config=kv_cache_config
            )

        self._validate_load_mode(self.config.mode)
        self._init_super(vllm_cfg, role, kv_cache_config)

        self.registry = SessionRegistry(
            self.config.nvme_dir,
            session_ttl_s=self.config.session_ttl_s,
            prefix_chunk_size=self.config.prefix_chunk_size,
            model_id=self.config.model_id,
            kv_dtype=self.config.kv_dtype_str,
            tp_rank=self.config.tp_rank,
            pp_rank=self.config.pp_rank,
            kv_lora_rank=self.config.kv_lora_rank,
            qk_rope_head_dim=self.config.qk_rope_head_dim,
            num_layers=self.config.num_layers,
            lora_id=self.config.lora_id,
            mm_hash=self.config.mm_hash,
        )

        # Scheduler-side state: req_id -> (SessionEntry, num_computed_tokens, num_new_matched)
        self._matched_sessions: dict[str, tuple[SessionEntry, int, int]] = {}
        self._pending_loads: dict[str, RequestLoadSpec] = {}
        self._pending_saves: dict[str, RequestSaveSpec] = {}
        self._inflight_prefill: dict[str, dict[str, Any]] = {}

        # Worker-side state
        self._loaded_sessions: dict[str, TorchHorizonMLASession] = {}
        self._loaded_specs: dict[str, RequestLoadSpec] = {}
        self._loaded_reader_pins: dict[str, tuple[Path, Optional[int]]] = {}
        self._loaded_layer_name_maps: dict[str, dict[str, int]] = {}
        self._step_loaded_req_ids: list[str] = []
        self._staged_layer_outputs: dict[
            tuple[str, str], tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any]]
        ] = {}
        self._pending_load_futures: dict[
            tuple[str, str], tuple[concurrent.futures.Future, Optional[torch.device]]
        ] = {}
        self._completed_full_restore_stats: dict[tuple[str, str], dict[str, Any]] = {}
        self._staged_queries: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        self._active_save_sessions: dict[str, _ActiveSaveSession] = {}
        self._layer_name_to_idx: dict[str, int] = {}

        # Bounded async I/O pools + per-device CUDA H2D/D2H streams & pinned staging
        self._io_pool_lock = threading.Lock()
        self._load_pool: Optional[concurrent.futures.ThreadPoolExecutor] = None
        self._save_pool: Optional[concurrent.futures.ThreadPoolExecutor] = None
        self._cuda_load_slots: dict[int, list[_CudaWorkerSlot]] = {}
        self._cuda_d2h_streams: dict[int, torch.cuda.Stream] = {}
        self._step_block_idx_cache: dict[tuple[str, str, tuple[int, ...]], torch.Tensor] = {}
        self._step_slot_map_cache: dict[tuple[str, int, str], tuple[Any, torch.Tensor]] = {}

    def _get_load_pool(self) -> concurrent.futures.ThreadPoolExecutor:
        if self._load_pool is None:
            with self._io_pool_lock:
                if self._load_pool is None:
                    n_workers = max(1, min(self.config.load_workers, max(1, self.config.num_layers)))
                    self._load_pool = concurrent.futures.ThreadPoolExecutor(
                        max_workers=n_workers, thread_name_prefix="hkv-vllm-load"
                    )
        return self._load_pool

    def _get_save_pool(self) -> concurrent.futures.ThreadPoolExecutor:
        if self._save_pool is None:
            with self._io_pool_lock:
                if self._save_pool is None:
                    n_workers = max(1, min(4, max(1, self.config.num_layers)))
                    self._save_pool = concurrent.futures.ThreadPoolExecutor(
                        max_workers=n_workers, thread_name_prefix="hkv-vllm-save"
                    )
        return self._save_pool

    def _get_cuda_load_slots(self, device: torch.device) -> list[_CudaWorkerSlot]:
        dev_idx = int(device.index) if device.index is not None else torch.cuda.current_device()
        slots = self._cuda_load_slots.get(dev_idx)
        if slots is None:
            with self._io_pool_lock:
                slots = self._cuda_load_slots.get(dev_idx)
                if slots is None:
                    n_slots = max(1, min(self.config.load_workers, max(1, self.config.num_layers)))
                    slots = [_CudaWorkerSlot(device) for _ in range(n_slots)]
                    self._cuda_load_slots[dev_idx] = slots
        return slots

    def _get_cuda_d2h_stream(self, device: torch.device) -> torch.cuda.Stream:
        dev_idx = int(device.index) if device.index is not None else torch.cuda.current_device()
        stream = self._cuda_d2h_streams.get(dev_idx)
        if stream is None:
            with self._io_pool_lock:
                stream = self._cuda_d2h_streams.get(dev_idx)
                if stream is None:
                    stream = torch.cuda.Stream(device=device)
                    self._cuda_d2h_streams[dev_idx] = stream
        return stream

    def _drain_pending_loads(self, request_id: Optional[str] = None, *, raise_errors: bool = False) -> None:
        keys = [
            k
            for k in list(self._pending_load_futures.keys())
            if request_id is None or k[0] == request_id
        ]
        if not keys:
            return
        first_err: Optional[BaseException] = None
        for key in keys:
            item = self._pending_load_futures.pop(key, None)
            if item is None:
                continue
            fut, target_dev = item
            try:
                res, ev = fut.result()
                if ev is not None and target_dev is not None and target_dev.type == "cuda":
                    torch.cuda.current_stream(target_dev).wait_event(ev)
                self._staged_layer_outputs[key] = res
            except BaseException as exc:
                if first_err is None:
                    first_err = exc
        if raise_errors and first_err is not None:
            raise first_err

    def _drain_active_save(self, active: _ActiveSaveSession, *, raise_errors: bool = True) -> None:
        if not active.pending_layer_futures:
            return
        futs = list(active.pending_layer_futures.values())
        active.pending_layer_futures.clear()
        concurrent.futures.wait(futs)
        if raise_errors:
            for fut in futs:
                fut.result()

    def _validate_load_mode(self, eff_mode: str) -> None:
        if eff_mode not in ("dc_box_demand", "full_restore"):
            raise ValueError(f"Unsupported load mode: {eff_mode!r}")
        if eff_mode == "dc_box_demand" and not self.config.allow_external_demand_attention:
            raise ValueError(
                "HorizonKVConnector mode='dc_box_demand' requires a custom sparse attention "
                "backend that consumes wait_for_layer_load(...) directly. Standard vLLM paged "
                "attention expects populated KV cache blocks, so mode='full_restore' MUST be "
                "used with standard vLLM. Pass allow_external_demand_attention=True explicitly "
                "only when pairing with a custom sparse attention kernel or standalone caller."
            )

    def _init_super(
        self,
        vllm_config: Any,
        role: KVConnectorRole,
        kv_cache_config: Any,
    ) -> None:
        """Initialize `KVConnectorBase_V1` safely across real vLLM versions and fallback mode."""
        if not HAS_VLLM:
            super().__init__(vllm_config, role, kv_cache_config)
            return

        try:
            sig = inspect.signature(super().__init__)
            params = list(sig.parameters.values())
            if len(params) >= 3:
                if params[2].kind == inspect.Parameter.KEYWORD_ONLY:
                    super().__init__(vllm_config, role, kv_cache_config=kv_cache_config)
                else:
                    super().__init__(vllm_config, role, kv_cache_config)
            else:
                super().__init__(vllm_config, role)
        except Exception:
            # If real vLLM is installed but standalone HorizonKVConnectorConfig was passed without
            # a full VllmConfig object, populate the standard base attributes directly.
            self._vllm_config = vllm_config
            self._role = role
            self._kv_cache_config = kv_cache_config
            self._connector_metadata = None

    # ------------------------------------------------------------------
    # Layer Name Resolution & Resource Accounting
    # ------------------------------------------------------------------

    def _resolve_layer_idx(
        self,
        layer_name: str,
        *,
        request_id: Optional[str] = None,
    ) -> int:
        if request_id is not None:
            rmap = self._loaded_layer_name_maps.get(request_id)
            if rmap is not None and layer_name in rmap:
                return int(rmap[layer_name])
        if layer_name in self._layer_name_to_idx:
            return self._layer_name_to_idx[layer_name]

        m = _LAYER_IDX_RE.search(layer_name) or _PURE_INT_RE.match(layer_name)
        if m is not None:
            idx = int(m.group(1))
            if 0 <= idx < self.config.num_layers:
                self._layer_name_to_idx[layer_name] = idx
                return idx

        used = set(self._layer_name_to_idx.values())
        for candidate in range(self.config.num_layers):
            if candidate not in used:
                self._layer_name_to_idx[layer_name] = candidate
                return candidate
        raise ValueError(
            f"Cannot map layer_name={layer_name!r} within num_layers={self.config.num_layers}"
        )

    def _apply_worker_retrieval_config(self, session: TorchHorizonMLASession) -> None:
        """Apply decode-time DC-Box retrieval knobs from `self.config` onto an opened session."""
        for layer in session.layers:
            layer.box_top_blocks = self.config.box_top_blocks
            layer.top_tokens = self.config.top_tokens
            layer.k_per_query = self.config.k_per_query
            layer.expand_lo = self.config.expand_lo
            layer.expand_hi = self.config.expand_hi
            layer.max_l4_tokens = self.config.max_l4_tokens
            layer.max_cand_blocks = self.config.max_cand_blocks
            layer.refresh_interval = self.config.refresh_interval

    def host_bytes(self) -> int:
        """Total cold-archive bytes resident in Host RAM across all active connector sessions (`0` on NVMe)."""
        total = 0
        for sess in self._loaded_sessions.values():
            total += sess.host_bytes()
        for active in self._active_save_sessions.values():
            total += active.session.host_bytes()
        return int(total)

    def gpu_kv_bytes(self) -> int:
        """Total O(1) active `L0` + `L1_hot` KV bytes across open worker sessions."""
        total = 0
        for sess in self._loaded_sessions.values():
            total += sess.gpu_kv_bytes()
        for active in self._active_save_sessions.values():
            total += active.session.gpu_kv_bytes()
        return int(total)

    def disk_bytes(self) -> int:
        """Total `.mla.blk` + `.mla.box` bytes stored on NVMe across persisted + active sessions."""
        seen: set[Path] = set()
        total = 0
        for entry in self.registry.list_sessions(include_expired=True):
            p = entry.session_path.resolve()
            if p not in seen:
                seen.add(p)
                total += _dir_nvme_bytes(p)
        for active in self._active_save_sessions.values():
            p = Path(active.spec.session_dir).resolve()
            if p not in seen:
                seen.add(p)
                total += active.session.disk_bytes()
        for req_id, spec in self._loaded_specs.items():
            p = Path(spec.session_dir).resolve()
            sess = self._loaded_sessions.get(req_id)
            if sess is not None and p not in seen:
                seen.add(p)
                total += sess.disk_bytes()
        return int(total)

    def list_sessions(self, *, include_expired: bool = False) -> list[SessionEntry]:
        return self.registry.list_sessions(include_expired=include_expired)

    def evict_session(self, key: str) -> bool:
        """Close any open FDs targeting `key` (`prefix_hash` or `session_id`) and unlink cleanly."""
        entry = (
            self.registry.lookup_prefix_hash(key, touch=False, verify_files=False)
            or self.registry.lookup_session_id(key, touch=False, verify_files=False)
        )
        if entry is not None:
            target_dir = entry.session_path.resolve()
            for req_id in list(self._loaded_sessions.keys()):
                spec = self._loaded_specs.get(req_id)
                if spec is not None and Path(spec.session_dir).resolve() == target_dir:
                    self.release_session(req_id)
            for req_id in list(self._active_save_sessions.keys()):
                active = self._active_save_sessions[req_id]
                if Path(active.spec.session_dir).resolve() == target_dir:
                    self._drain_active_save(active, raise_errors=False)
                    active.session.close()
                    self._active_save_sessions.pop(req_id, None)
        return self.registry.evict_session(key)

    def release_session(self, request_id: str) -> None:
        """Close worker-side FDs and release reader pins for `request_id` (preserving live NVMe files)."""
        self._drain_pending_loads(request_id, raise_errors=False)
        sess = self._loaded_sessions.pop(request_id, None)
        if sess is not None:
            sess.close()
        pin = self._loaded_reader_pins.pop(request_id, None)
        if pin is not None:
            _release_reader_pin(pin[0], pin[1])
        self._loaded_specs.pop(request_id, None)
        self._loaded_layer_name_maps.pop(request_id, None)
        if request_id in self._step_loaded_req_ids:
            self._step_loaded_req_ids = [r for r in self._step_loaded_req_ids if r != request_id]
        for k in [k for k in self._staged_layer_outputs if k[0] == request_id]:
            self._staged_layer_outputs.pop(k, None)
        for k in [k for k in self._completed_full_restore_stats if k[0] == request_id]:
            self._completed_full_restore_stats.pop(k, None)

    def clear_connector_metadata(self) -> None:
        """Clear bound step metadata and release transient per-step staged GPU KV outputs."""
        self._drain_pending_loads(raise_errors=False)
        for req_id in list(self._step_loaded_req_ids):
            spec = self._loaded_specs.get(req_id)
            if spec is not None and spec.mode == "full_restore":
                self.release_session(req_id)
        self._step_loaded_req_ids.clear()
        self._staged_layer_outputs.clear()
        self._completed_full_restore_stats.clear()
        self._staged_queries.clear()
        self._step_block_idx_cache.clear()
        self._step_slot_map_cache.clear()
        super().clear_connector_metadata()

    def get_finished(
        self,
        finished_req_ids: Optional[Iterable[str]] = None,
    ) -> tuple[Optional[set[str]], Optional[set[str]]]:
        """Worker-side vLLM v1 cleanup hook for finished requests.

        Closes open NVMe FDs, releases reader pins, drops any staged layer outputs
        and unfinished save sessions for every ID in `finished_req_ids`. Since all
        loads (`load_async=False`) and saves (`request_finished -> (False, None)`)
        complete synchronously, returns `(None, None)`.
        """
        if finished_req_ids:
            for raw_id in finished_req_ids:
                req_id = _extract_request_id(raw_id) if not isinstance(raw_id, str) else raw_id
                self._inflight_prefill.pop(req_id, None)
                self.release_session(req_id)
                active = self._active_save_sessions.pop(req_id, None)
                if active is not None:
                    self._drain_active_save(active, raise_errors=False)
                    active.session.close()
                    staging_dir = Path(active.spec.session_dir)
                    if staging_dir.exists():
                        shutil.rmtree(staging_dir, ignore_errors=True)
                self._matched_sessions.pop(req_id, None)
                self._pending_loads.pop(req_id, None)
                self._pending_saves.pop(req_id, None)
        return None, None

    def close(self) -> None:
        """Close all open NVMe file descriptors across loaded and in-flight sessions."""
        self._drain_pending_loads(raise_errors=False)
        for req_id in list(self._loaded_sessions.keys()):
            self.release_session(req_id)
        for req_id in list(self._loaded_reader_pins.keys()):
            pin = self._loaded_reader_pins.pop(req_id)
            _release_reader_pin(pin[0], pin[1])
        for active in list(self._active_save_sessions.values()):
            self._drain_active_save(active, raise_errors=False)
            active.session.close()
        self._active_save_sessions.clear()
        self._inflight_prefill.clear()
        self._step_loaded_req_ids.clear()
        self._staged_layer_outputs.clear()
        self._completed_full_restore_stats.clear()
        self._staged_queries.clear()
        self._step_block_idx_cache.clear()
        self._step_slot_map_cache.clear()
        with self._io_pool_lock:
            lp, self._load_pool = self._load_pool, None
            sp, self._save_pool = self._save_pool, None
        if lp is not None:
            lp.shutdown(wait=True)
        if sp is not None:
            sp.shutdown(wait=True)
        self._cuda_load_slots.clear()
        self._cuda_d2h_streams.clear()

    def __enter__(self) -> "HorizonKVConnector":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    # ------------------------------------------------------------------
    # Scheduler-Side vLLM v1 Lifecycle
    # ------------------------------------------------------------------

    def get_num_new_matched_tokens(
        self,
        request_id: Any = None,
        token_ids: Any = None,
        num_computed_tokens: Optional[int] = None,
        *,
        request: Any = None,
        session_id: Optional[str] = None,
        lora_id: Optional[str] = None,
        mm_hash: Optional[str] = None,
    ) -> tuple[int, bool]:
        """Match request token prefix against persisted NVMe sessions via verified content hash.

        Supports both direct calls:
            `get_num_new_matched_tokens(request_id, token_ids, num_computed_tokens)`
        and native vLLM v1 calls:
            `get_num_new_matched_tokens(request, num_computed_tokens)`

        Always leaves at least 1 uncomputed token for the forward step (caps matched
        tokens at `max(0, min(entry.num_tokens, len(prompt_tokens) - 1) - num_computed_tokens)`)
        and always returns `load_async=False` since `start_load_kv` loads synchronously.
        """
        del session_id  # Prefix lookup MUST verify content-addressed prefix_hash of token_ids!
        req_obj: Any = None
        if request is not None:
            req_obj = request
            req_id = _extract_request_id(request)
            toks = _extract_token_ids(request) if token_ids is None else _extract_token_ids(token_ids)
            computed = 0 if num_computed_tokens is None else int(num_computed_tokens)
        elif isinstance(request_id, str):
            req_id = request_id
            toks = _extract_token_ids(token_ids) if token_ids is not None else []
            computed = 0 if num_computed_tokens is None else int(num_computed_tokens)
        elif request_id is not None:
            # Native vLLM v1 positional signature: (request, num_computed_tokens)
            req_obj = request_id
            req_id = _extract_request_id(req_obj)
            toks = _extract_token_ids(req_obj)
            if isinstance(token_ids, (int, np.integer)):
                computed = int(token_ids)
            elif num_computed_tokens is not None:
                computed = int(num_computed_tokens)
            else:
                computed = 0
        else:
            raise TypeError("get_num_new_matched_tokens requires either `request_id` or `request`")

        if computed < 0:
            raise ValueError(f"num_computed_tokens must be non-negative, got {computed}")
        if len(toks) <= 1:
            self._matched_sessions.pop(req_id, None)
            return 0, False

        eff_lora = self.config.lora_id if lora_id is None else str(lora_id)
        eff_mm = self.config.mm_hash if mm_hash is None else str(mm_hash)
        if req_obj is not None:
            if lora_id is None:
                req_lora = _extract_lora_id(req_obj)
                if req_lora is not None:
                    eff_lora = req_lora
            if mm_hash is None:
                req_mm = _extract_mm_hash(req_obj)
                if req_mm is not None:
                    eff_mm = req_mm

        entry = self.registry.match_tokens(
            toks,
            verify_files=True,
            model_id=self.config.model_id,
            kv_dtype=self.config.kv_dtype_str,
            tp_rank=self.config.tp_rank,
            pp_rank=self.config.pp_rank,
            kv_lora_rank=self.config.kv_lora_rank,
            qk_rope_head_dim=self.config.qk_rope_head_dim,
            num_layers=self.config.num_layers,
            lora_id=eff_lora,
            mm_hash=eff_mm,
        )
        if entry is None:
            self._matched_sessions.pop(req_id, None)
            return 0, False

        # Validate latent geometry & namespace compatibility before advertising a match
        if (
            entry.kv_lora_rank != self.config.kv_lora_rank
            or entry.qk_rope_head_dim != self.config.qk_rope_head_dim
            or entry.num_layers != self.config.num_layers
            or (entry.kv_dtype and entry.kv_dtype != self.config.kv_dtype_str)
            or entry.tp_rank != self.config.tp_rank
            or entry.pp_rank != self.config.pp_rank
            or entry.lora_id != eff_lora
            or entry.mm_hash != eff_mm
        ):
            self._matched_sessions.pop(req_id, None)
            return 0, False

        # vLLM v1 requires at least 1 uncomputed token for the forward pass (next-token logits)
        max_matchable = min(int(entry.num_tokens), len(toks) - 1)
        new_matched = max(0, max_matchable - computed)
        if new_matched <= 0:
            self._matched_sessions.pop(req_id, None)
            return 0, False

        self._matched_sessions[req_id] = (entry, computed, new_matched)
        # Always report load_async=False: start_load_kv completes synchronously.
        return new_matched, False

    def update_state_after_alloc(
        self,
        request_id: Any = None,
        blocks: Any = None,
        num_external_tokens: int = 0,
        *,
        request: Any = None,
        mode: Optional[str] = None,
        num_computed_tokens: Optional[int] = None,
    ) -> None:
        """Record pending cold NVMe session load after vLLM block allocation."""
        req_obj = request if request is not None else request_id
        if req_obj is None:
            raise TypeError("update_state_after_alloc requires `request_id` or `request`")
        req_id = _extract_request_id(req_obj)
        n_ext = int(num_external_tokens)
        if n_ext <= 0:
            self._matched_sessions.pop(req_id, None)
            return

        matched = self._matched_sessions.pop(req_id, None)
        if matched is None:
            raise KeyError(
                f"No matched NVMe session found for request_id={req_id!r}. "
                "Call `get_num_new_matched_tokens` before `update_state_after_alloc`."
            )
        entry, matched_computed, _ = matched
        eff_computed = matched_computed if num_computed_tokens is None else int(num_computed_tokens)
        if eff_computed < 0:
            raise ValueError(f"num_computed_tokens must be non-negative, got {eff_computed}")
        block_ids = _extract_block_ids(blocks)
        eff_mode = mode if mode is not None else self.config.mode
        self._validate_load_mode(eff_mode)

        self._pending_loads[req_id] = RequestLoadSpec(
            request_id=req_id,
            prefix_hash=entry.prefix_hash,
            session_id=entry.session_id,
            session_dir=entry.session_dir,
            num_external_tokens=n_ext,
            block_ids=block_ids,
            mode=eff_mode,
            num_computed_tokens=eff_computed,
        )

    def schedule_save(
        self,
        request_id: str,
        token_ids: Sequence[int],
        *,
        block_ids: Any = None,
        session_id: Optional[str] = None,
        num_computed_tokens: int = 0,
        token_start: Optional[int] = None,
        token_end: Optional[int] = None,
        num_scheduled_tokens: Optional[int] = None,
        lora_id: Optional[str] = None,
        mm_hash: Optional[str] = None,
    ) -> RequestSaveSpec:
        """Stage a request prefix to be persisted onto NVMe during the next worker step."""
        spec = self._make_save_spec(
            str(request_id),
            token_ids,
            block_ids=_extract_block_ids(block_ids),
            session_id=session_id,
            num_computed_tokens=num_computed_tokens,
            token_start=token_start,
            token_end=token_end,
            num_scheduled_tokens=num_scheduled_tokens,
            lora_id=lora_id,
            mm_hash=mm_hash,
        )
        self._pending_saves[spec.request_id] = spec
        return spec

    def build_connector_meta(self, scheduler_output: Any = None) -> HorizonConnectorMetadata:
        """Build `HorizonConnectorMetadata(requests_to_load, requests_to_save)` for this step."""
        loads = dict(self._pending_loads)
        self._pending_loads.clear()

        saves = dict(self._pending_saves)
        self._pending_saves.clear()

        if scheduler_output is not None:
            self._ingest_scheduler_output_saves(scheduler_output, loads, saves)

        return HorizonConnectorMetadata(
            requests_to_load=loads,
            requests_to_save=saves,
        )

    def _ingest_scheduler_output_saves(
        self,
        scheduler_output: Any,
        loads: dict[str, RequestLoadSpec],
        saves: dict[str, RequestSaveSpec],
    ) -> None:
        """Extract new requests to save from a vLLM `SchedulerOutput` or dictionary.

        NEVER infers `token_start`/`token_end` from `num_scheduled_tokens` dict
        insertion order, since worker-side batch ordering (`attn_metadata.req_ids`
        and `query_start_loc`) may differ from scheduler dict order.
        """
        finished_ids = (
            scheduler_output.get("finished_req_ids")
            if isinstance(scheduler_output, dict)
            else getattr(scheduler_output, "finished_req_ids", None)
        )
        if finished_ids and self._inflight_prefill:
            for raw_fid in finished_ids:
                fid = _extract_request_id(raw_fid) if not isinstance(raw_fid, str) else raw_fid
                self._inflight_prefill.pop(fid, None)

        sched_nst = (
            scheduler_output.get("num_scheduled_tokens")
            if isinstance(scheduler_output, dict)
            else getattr(scheduler_output, "num_scheduled_tokens", None)
        )
        sched_counts: dict[str, int] = {}
        if isinstance(sched_nst, dict):
            for rid, cnt in sched_nst.items():
                sched_counts[str(rid)] = int(cnt)

        if isinstance(scheduler_output, dict):
            raw_saves = scheduler_output.get("requests_to_save") or scheduler_output.get(
                "scheduled_new_reqs", []
            )
            if isinstance(raw_saves, dict):
                for req_id, val in raw_saves.items():
                    if isinstance(val, RequestSaveSpec):
                        saves[req_id] = val
                    elif isinstance(val, dict):
                        toks = _extract_token_ids(val.get("token_ids", []))
                        if toks:
                            t_start = val.get("token_start")
                            t_end = val.get("token_end")
                            nst = val.get("num_scheduled_tokens")
                            if nst is None and str(req_id) in sched_counts:
                                nst = sched_counts[str(req_id)]
                            nct = int(val.get("num_computed_tokens") or 0)
                            saves[req_id] = self._make_save_spec(
                                req_id,
                                toks,
                                block_ids=_extract_block_ids(val.get("block_ids")),
                                session_id=val.get("session_id"),
                                num_computed_tokens=nct,
                                token_start=t_start,
                                token_end=t_end,
                                num_scheduled_tokens=nst,
                                lora_id=val.get("lora_id"),
                                mm_hash=val.get("mm_hash"),
                            )
                return
            reqs = raw_saves
        else:
            reqs = getattr(scheduler_output, "scheduled_new_reqs", None) or []

        for req in reqs:
            if isinstance(req, RequestSaveSpec):
                saves[req.request_id] = req
                continue
            if isinstance(req, dict):
                req_id = str(req.get("request_id") or req.get("req_id"))
                toks = _extract_token_ids(req.get("token_ids") or req.get("prompt_token_ids") or [])
                blks = _extract_block_ids(req.get("block_ids"))
                sid = req.get("session_id")
                nct = int(req.get("num_computed_tokens") or 0)
                t_start = req.get("token_start")
                t_end = req.get("token_end")
                nst = req.get("num_scheduled_tokens")
                req_lora = req.get("lora_id")
                req_mm = req.get("mm_hash")
            else:
                req_id = _extract_request_id(req)
                toks = _extract_token_ids(req)
                blks = _extract_block_ids(getattr(req, "block_ids", None))
                sid = _extract_session_id(req)
                nct = int(getattr(req, "num_computed_tokens", 0) or 0)
                t_start = getattr(req, "token_start", None)
                t_end = getattr(req, "token_end", None)
                nst = getattr(req, "num_scheduled_tokens", None)
                req_lora = _extract_lora_id(req)
                req_mm = _extract_mm_hash(req)
            if nst is None and req_id in sched_counts:
                nst = sched_counts[req_id]
            if not toks or req_id in loads or req_id in saves:
                continue
            # Real vLLM v1 chunked prefill: when this first step only schedules a partial
            # prefix chunk (nct + nst < len(toks)), accumulate block_ids across chunks and
            # trigger the atomic full-prefix save on the final prefill chunk.
            if nst is not None and (nct + int(nst)) < len(toks) and blks:
                self._inflight_prefill[req_id] = {
                    "token_ids": list(toks),
                    "block_ids": list(blks),
                    "session_id": sid,
                    "lora_id": req_lora,
                    "mm_hash": req_mm,
                }
                continue
            saves[req_id] = self._make_save_spec(
                req_id,
                toks,
                block_ids=blks,
                session_id=sid,
                num_computed_tokens=nct,
                token_start=t_start,
                token_end=t_end,
                num_scheduled_tokens=nst,
                lora_id=req_lora,
                mm_hash=req_mm,
            )

        # Advance multi-step chunked prefill requests tracked in scheduled_cached_reqs
        cached_reqs = (
            scheduler_output.get("scheduled_cached_reqs")
            if isinstance(scheduler_output, dict)
            else getattr(scheduler_output, "scheduled_cached_reqs", None)
        )
        if cached_reqs is not None and self._inflight_prefill:
            c_req_ids = (
                cached_reqs.get("req_ids")
                if isinstance(cached_reqs, dict)
                else getattr(cached_reqs, "req_ids", None)
            ) or []
            c_new_blks = (
                cached_reqs.get("new_block_ids")
                if isinstance(cached_reqs, dict)
                else getattr(cached_reqs, "new_block_ids", None)
            ) or []
            c_nct_list = (
                cached_reqs.get("num_computed_tokens")
                if isinstance(cached_reqs, dict)
                else getattr(cached_reqs, "num_computed_tokens", None)
            ) or []
            for idx, raw_rid in enumerate(c_req_ids):
                rid = str(raw_rid)
                state = self._inflight_prefill.get(rid)
                if state is None:
                    continue
                if idx < len(c_new_blks) and c_new_blks[idx] is not None:
                    state["block_ids"].extend(_extract_block_ids(c_new_blks[idx]))
                cur_nct = int(c_nct_list[idx]) if idx < len(c_nct_list) else 0
                cur_nst = sched_counts.get(rid, 0)
                if cur_nst > 0 and (cur_nct + cur_nst) >= len(state["token_ids"]):
                    self._inflight_prefill.pop(rid, None)
                    if rid not in loads and rid not in saves:
                        saves[rid] = self._make_save_spec(
                            rid,
                            state["token_ids"],
                            block_ids=list(state["block_ids"]),
                            session_id=state["session_id"],
                            num_computed_tokens=cur_nct,
                            num_scheduled_tokens=cur_nst,
                            lora_id=state["lora_id"],
                            mm_hash=state["mm_hash"],
                        )

    def _make_save_spec(
        self,
        request_id: str,
        token_ids: Sequence[int],
        *,
        block_ids: Optional[list[int]] = None,
        session_id: Optional[str] = None,
        num_computed_tokens: int = 0,
        token_start: Optional[int] = None,
        token_end: Optional[int] = None,
        num_scheduled_tokens: Optional[int] = None,
        lora_id: Optional[str] = None,
        mm_hash: Optional[str] = None,
    ) -> RequestSaveSpec:
        toks = _extract_token_ids(token_ids)
        nct = int(num_computed_tokens)
        if nct < 0:
            raise ValueError(f"num_computed_tokens must be non-negative, got {nct}")
        eff_lora = self.config.lora_id if lora_id is None else str(lora_id)
        eff_mm = self.config.mm_hash if mm_hash is None else str(mm_hash)
        ph = compute_prefix_hash(
            toks,
            chunk_size=self.config.prefix_chunk_size,
            model_id=self.config.model_id,
            kv_dtype=self.config.kv_dtype_str,
            tp_rank=self.config.tp_rank,
            pp_rank=self.config.pp_rank,
            kv_lora_rank=self.config.kv_lora_rank,
            qk_rope_head_dim=self.config.qk_rope_head_dim,
            num_layers=self.config.num_layers,
            lora_id=eff_lora,
            mm_hash=eff_mm,
        )
        sid = session_id or f"sess_{ph[:16]}"
        sdir = str(
            self.registry.allocate_staging_dir(
                ph, tp_rank=self.config.tp_rank, pp_rank=self.config.pp_rank
            ).resolve()
        )
        return RequestSaveSpec(
            request_id=request_id,
            token_ids=toks,
            prefix_hash=ph,
            session_id=sid,
            session_dir=sdir,
            block_ids=list(block_ids or []),
            num_tokens=len(toks),
            num_computed_tokens=nct,
            token_start=int(token_start) if token_start is not None else None,
            token_end=int(token_end) if token_end is not None else None,
            num_scheduled_tokens=int(num_scheduled_tokens) if num_scheduled_tokens is not None else None,
            lora_id=eff_lora,
            mm_hash=eff_mm,
        )

    def request_finished(
        self,
        request: Any,
        block_ids: Optional[list[int]] = None,
    ) -> tuple[bool, Optional[dict[str, Any]]]:
        """Release open FDs and per-request tracking when a request completes (preserving NVMe files)."""
        del block_ids
        req_id = _extract_request_id(request)
        self.get_finished({req_id})
        return False, None

    # ------------------------------------------------------------------
    # Worker-Side vLLM v1 Lifecycle
    # ------------------------------------------------------------------

    @torch.no_grad()
    def start_load_kv(
        self,
        forward_context: Any = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Open persisted NVMe sessions at `0 B` Host RAM and stage full or demand restore.

        In `mode="full_restore"` (default), streams ONLY the external slice
        `[num_computed_tokens, num_computed_tokens + num_external_tokens)` from NVMe
        and vector-scatters directly into vLLM's paged KV cache tensors
        `(num_blocks, block_size, kv_lora_rank + qk_rope_head_dim)` without touching
        already-computed GPU prefix blocks `[0, num_computed_tokens)`.

        In `mode="dc_box_demand"` (requires `allow_external_demand_attention=True`),
        opens `.mla.blk`/`.mla.box` via Direct-I/O (`F_NOCACHE` / `POSIX_FADV_DONTNEED`)
        without touching cold bytes; if `queries={layer_name: (q_nope_abs, q_pe)}` are
        supplied, stages DC-Box demand retrieval immediately.
        """
        t0 = time.perf_counter()
        meta = kwargs.get("connector_metadata")
        if meta is None:
            meta = self._get_connector_metadata() if self.has_connector_metadata() else None
        if meta is None or not isinstance(meta, HorizonConnectorMetadata):
            return {"requests_loaded": 0, "host_bytes": self.host_bytes(), "load_ms": 0.0}

        # Clear transient per-step outputs from any prior step so GPU tensors never accumulate
        self._drain_pending_loads(raise_errors=False)
        self._staged_layer_outputs.clear()
        self._completed_full_restore_stats.clear()
        self._step_loaded_req_ids.clear()
        self._step_block_idx_cache.clear()
        self._step_slot_map_cache.clear()

        kv_caches = _extract_kv_caches(forward_context, kwargs)
        for kvc in kv_caches.values():
            _check_not_fp8_dtype(kvc.dtype)
        self._staged_queries = _extract_queries(forward_context, kwargs)
        mode_override = kwargs.get("mode")
        return_restored_tensors = bool(
            kwargs.get("return_restored_tensors", self.config.return_restored_tensors)
        )

        summary: dict[str, Any] = {}
        for req_id, spec in meta.requests_to_load.items():
            eff_mode = str(mode_override or spec.mode or self.config.mode)
            self._validate_load_mode(eff_mode)

            # Reuse already-open session if pointing at the exact same directory, else open fresh
            prev_spec = self._loaded_specs.get(req_id)
            target_dir = Path(spec.session_dir).resolve()
            if (
                req_id in self._loaded_sessions
                and prev_spec is not None
                and Path(prev_spec.session_dir).resolve() == target_dir
            ):
                sess = self._loaded_sessions[req_id]
            else:
                self.release_session(req_id)
                needed_tokens = max(0, int(spec.num_computed_tokens)) + max(
                    0, int(spec.num_external_tokens)
                )
                sess = None
                pin_fd: Optional[int] = None
                for attempt in range(2):
                    pinned = False
                    try:
                        pin_fd = _acquire_reader_pin(target_dir)
                        pinned = True
                        sess = _load_torch_mla_session_from_dir(
                            target_dir,
                            device=self.config.device,
                            dtype=self.config.dtype,
                            box_scan_device=self.config.box_scan_device,
                            score_device=self.config.score_device,
                            evict_box_page_cache=self.config.evict_box_page_cache,
                            sbox_size=self.config.sbox_size,
                            box_index_mode=self.config.box_index_mode,
                            tier_policy=self.config.tier_policy,
                            host_ram_budget_mib=self.config.host_ram_budget_mib,
                            use_o_direct=self.config.use_o_direct,
                        )
                        break
                    except FileNotFoundError:
                        if pinned:
                            _release_reader_pin(target_dir, pin_fd)
                            pin_fd = None
                        if attempt == 0:
                            refreshed = self.registry.lookup_prefix_hash(
                                spec.prefix_hash, touch=False, verify_files=True
                            )
                            if refreshed is not None and int(refreshed.num_tokens) >= needed_tokens:
                                new_dir = refreshed.session_path.resolve()
                                if new_dir != target_dir:
                                    target_dir = new_dir
                                    continue
                        raise
                    except Exception:
                        if pinned:
                            _release_reader_pin(target_dir, pin_fd)
                            pin_fd = None
                        raise
                assert sess is not None
                self._apply_worker_retrieval_config(sess)
                self._loaded_sessions[req_id] = sess
                self._loaded_reader_pins[req_id] = (target_dir, pin_fd)

            eff_spec = RequestLoadSpec(
                request_id=spec.request_id,
                prefix_hash=spec.prefix_hash,
                session_id=spec.session_id,
                session_dir=str(target_dir),
                num_external_tokens=spec.num_external_tokens,
                block_ids=list(spec.block_ids),
                mode=eff_mode,
                num_computed_tokens=max(0, int(spec.num_computed_tokens)),
            )
            self._loaded_specs[req_id] = eff_spec
            self._step_loaded_req_ids.append(req_id)

            # Load saved layer_name -> layer_idx mapping from session_index.json if present
            idx_path = target_dir / "session_index.json"
            if idx_path.exists():
                try:
                    sidx = json.loads(idx_path.read_text(encoding="utf-8"))
                    lmap = {str(k): int(v) for k, v in sidx.get("layer_name_to_idx", {}).items()}
                    self._loaded_layer_name_maps[req_id] = lmap
                    self._layer_name_to_idx.update(lmap)
                except Exception:
                    pass

            if eff_mode == "full_restore":
                try:
                    restored_layers = self._execute_full_restore(
                        req_id,
                        sess,
                        eff_spec,
                        kv_caches,
                        return_restored_tensors=return_restored_tensors,
                    )
                except Exception:
                    self.release_session(req_id)
                    raise
                summary[req_id] = {
                    "mode": "full_restore",
                    "layers_restored": restored_layers,
                    "host_bytes": sess.host_bytes(),
                    "disk_bytes": sess.disk_bytes(),
                }
            else:
                # Demand-paged DC-Box mode: 0 B cold preload; pre-run only if queries were provided
                staged = 0
                for lname, (q_abs, q_pe) in self._staged_queries.items():
                    self._staged_layer_outputs[(req_id, lname)] = self._run_dc_box_demand_layer(
                        req_id=req_id,
                        layer_name=lname,
                        session=sess,
                        q_nope_abs=q_abs,
                        q_pe=q_pe,
                    )
                    staged += 1
                summary[req_id] = {
                    "mode": "dc_box_demand",
                    "staged_layers": staged,
                    "host_bytes": sess.host_bytes(),
                    "disk_bytes": sess.disk_bytes(),
                }

        return {
            "requests_loaded": len(summary),
            "host_bytes": self.host_bytes(),
            "load_ms": (time.perf_counter() - t0) * 1000.0,
            "requests": summary,
        }

    @torch.no_grad()
    def _execute_full_restore(
        self,
        req_id: str,
        session: TorchHorizonMLASession,
        spec: RequestLoadSpec,
        kv_caches: dict[str, torch.Tensor],
        *,
        return_restored_tensors: bool = False,
    ) -> int:
        """Stream `[num_computed_tokens, num_computed_tokens + num_external_tokens)` into vLLM paged KV caches."""
        restored = 0
        expected_n = len(session.layers)
        if expected_n != int(self.config.num_layers):
            raise ValueError(
                f"Session layer count mismatch for request_id={req_id!r}: "
                f"session has {expected_n} layers, worker expects {self.config.num_layers}"
            )
        resolved_targets: list[tuple[str, int, Optional[torch.Tensor]]] = []
        if kv_caches:
            expected_indices = set(range(expected_n))
            seen_indices: set[int] = set()
            for layer_name, kv_cache in kv_caches.items():
                layer_idx = self._resolve_layer_idx(layer_name, request_id=req_id)
                if not (0 <= layer_idx < expected_n):
                    raise ValueError(
                        f"Resolved layer_idx={layer_idx} for {layer_name!r} out of range "
                        f"[0, {expected_n}) for request_id={req_id!r}"
                    )
                if layer_idx in seen_indices:
                    raise ValueError(
                        f"Duplicate kv_cache target for layer_idx={layer_idx} ({layer_name!r}) "
                        f"on request_id={req_id!r}"
                    )
                seen_indices.add(layer_idx)
                resolved_targets.append((layer_name, layer_idx, kv_cache))
            missing = sorted(expected_indices - seen_indices)
            if missing:
                raise ValueError(
                    f"Incomplete kv_caches target map for full_restore on request_id={req_id!r}: "
                    f"missing layer indices {missing} (supplied {sorted(seen_indices)}, "
                    f"required {sorted(expected_indices)})"
                )
        else:
            inv_map = {
                idx: name for name, idx in self._loaded_layer_name_maps.get(req_id, {}).items()
            }
            resolved_targets = [
                (inv_map.get(li, f"layer_{li}"), li, None) for li in range(expected_n)
            ]

        def _restore_one(
            target_idx: int,
            layer_name: str,
            layer_idx: int,
            kv_cache: Optional[torch.Tensor],
        ) -> tuple[tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any]], Optional[torch.cuda.Event]]:
            layer_cache = session[layer_idx]
            target_dev = kv_cache.device if kv_cache is not None else layer_cache.device
            worker_slot: Optional[_CudaWorkerSlot] = None
            if target_dev.type == "cuda":
                slots = self._get_cuda_load_slots(target_dev)
                worker_slot = slots[target_idx % len(slots)]
            if worker_slot is not None:
                with worker_slot.lock:
                    res = self._full_restore_layer(
                        req_id=req_id,
                        layer_name=layer_name,
                        layer_idx=layer_idx,
                        layer_cache=layer_cache,
                        kv_cache=kv_cache,
                        block_ids=spec.block_ids,
                        num_external_tokens=spec.num_external_tokens,
                        num_computed_tokens=spec.num_computed_tokens,
                        return_restored_tensors=return_restored_tensors,
                        cuda_slot=worker_slot,
                    )
                    ev = torch.cuda.Event()
                    ev.record(worker_slot.stream)
                    return res, ev
            res = self._full_restore_layer(
                req_id=req_id,
                layer_name=layer_name,
                layer_idx=layer_idx,
                layer_cache=layer_cache,
                kv_cache=kv_cache,
                block_ids=spec.block_ids,
                num_external_tokens=spec.num_external_tokens,
                num_computed_tokens=spec.num_computed_tokens,
                return_restored_tensors=return_restored_tensors,
                cuda_slot=None,
            )
            return res, None

        use_async_pipeline = bool(self.config.async_load and len(resolved_targets) > 0)
        use_parallel = len(resolved_targets) > 1 and self.config.load_workers > 1

        if use_async_pipeline:
            pool = self._get_load_pool()
            for ti, (layer_name, layer_idx, kv_cache) in enumerate(resolved_targets):
                target_dev = kv_cache.device if kv_cache is not None else session[layer_idx].device
                fut = pool.submit(_restore_one, ti, layer_name, layer_idx, kv_cache)
                self._pending_load_futures[(req_id, layer_name)] = (fut, target_dev)
                restored += 1
            return restored

        if use_parallel:
            pool = self._get_load_pool()
            futs: list[tuple[str, torch.device, concurrent.futures.Future]] = []
            for ti, (layer_name, layer_idx, kv_cache) in enumerate(resolved_targets):
                target_dev = kv_cache.device if kv_cache is not None else session[layer_idx].device
                futs.append((layer_name, target_dev, pool.submit(_restore_one, ti, layer_name, layer_idx, kv_cache)))
            concurrent.futures.wait([f for _, _, f in futs])
            first_err: Optional[BaseException] = None
            for layer_name, target_dev, fut in futs:
                try:
                    result, ev = fut.result()
                    if ev is not None and target_dev.type == "cuda":
                        torch.cuda.current_stream(target_dev).wait_event(ev)
                    self._staged_layer_outputs[(req_id, layer_name)] = result
                    restored += 1
                except BaseException as exc:
                    if first_err is None:
                        first_err = exc
            if first_err is not None:
                raise first_err
            return restored

        for ti, (layer_name, layer_idx, kv_cache) in enumerate(resolved_targets):
            target_dev = kv_cache.device if kv_cache is not None else session[layer_idx].device
            result, ev = _restore_one(ti, layer_name, layer_idx, kv_cache)
            if ev is not None and target_dev.type == "cuda":
                torch.cuda.current_stream(target_dev).wait_event(ev)
            self._staged_layer_outputs[(req_id, layer_name)] = result
            restored += 1
        return restored

    @torch.no_grad()
    def _full_restore_layer(
        self,
        *,
        req_id: str,
        layer_name: str,
        layer_idx: int,
        layer_cache: TorchHorizonMLACache,
        kv_cache: Optional[torch.Tensor],
        block_ids: list[int],
        num_external_tokens: int,
        num_computed_tokens: int = 0,
        chunk_blocks: int = 1024,
        return_restored_tensors: bool = False,
        cuda_slot: Optional[_CudaWorkerSlot] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any]]:
        """Reconstruct and scatter ONLY `[num_computed_tokens, num_computed_tokens + num_external_tokens)`.

        Never writes to slots `< num_computed_tokens` or `>= num_computed_tokens + num_external_tokens`,
        preserving already-computed GPU prefix blocks `[0, num_computed_tokens)` bitwise untouched.
        When `kv_cache is not None` and `return_restored_tensors=False`, scatters directly in-place
        into `kv_cache` without materializing duplicate full-sequence tensors on GPU.
        On CUDA, performs range filtering, physical block tracking, and coverage accounting on CPU
        before staging into double-buffered pinned host buffers and launching async H2D transfers
        on a dedicated CUDA stream (zero GPU->CPU synchronizations per chunk).
        Raises `RuntimeError` if fewer tokens are restored than promised by `num_external_tokens`.
        """
        t0 = time.perf_counter()
        if kv_cache is not None:
            _check_not_fp8_dtype(kv_cache.dtype)
        d_c = layer_cache.d_c
        d_pe = layer_cache.d_pe
        start_pos = max(0, int(num_computed_tokens))
        expected_restore_tokens = max(0, int(num_external_tokens))
        end_pos = start_pos + expected_restore_tokens
        avail_end = int(layer_cache.offset)
        if expected_restore_tokens > 0 and avail_end < end_pos:
            raise RuntimeError(
                f"Short restore for request_id={req_id!r} layer={layer_name!r}: "
                f"promised {expected_restore_tokens} external tokens for [{start_pos}, {end_pos}), "
                f"but persisted session only has {avail_end} tokens"
            )
        n_restore = expected_restore_tokens

        target_device = kv_cache.device if kv_cache is not None else layer_cache.device
        target_dtype = kv_cache.dtype if kv_cache is not None else layer_cache.dtype
        _check_not_fp8_dtype(target_dtype)
        elem_size = kv_cache.element_size() if kv_cache is not None else layer_cache.sink_c.element_size()

        kv_view: Optional[torch.Tensor] = None
        block_size = self.config.vllm_block_size
        block_ids_np: Optional[np.ndarray] = None

        if kv_cache is not None:
            if kv_cache.ndim == 3:
                kv_view = kv_cache
            elif kv_cache.ndim == 4 and kv_cache.shape[2] == 1:
                kv_view = kv_cache.squeeze(2)
            elif kv_cache.ndim == 4 and kv_cache.shape[0] == 1:
                kv_view = kv_cache.squeeze(0)
            else:
                raise ValueError(
                    f"Expected vLLM MLA paged KV tensor of shape (num_blocks, block_size, {d_c + d_pe}), "
                    f"got {tuple(kv_cache.shape)}"
                )
            if kv_view.shape[-1] != d_c + d_pe:
                raise ValueError(
                    f"KV cache last dim {kv_view.shape[-1]} != d_c + d_pe ({d_c + d_pe})"
                )
            block_size = int(kv_view.shape[1])
            need_blocks = (end_pos + block_size - 1) // block_size if n_restore > 0 else 0
            if need_blocks > 0:
                if block_ids:
                    if len(block_ids) < need_blocks:
                        raise ValueError(
                            f"Allocated {len(block_ids)} vLLM blocks, but need {need_blocks} "
                            f"for positions [{start_pos}, {end_pos}) at block_size={block_size}"
                        )
                    block_ids_np = np.asarray(block_ids[:need_blocks], dtype=np.int64)
                else:
                    if kv_view.shape[0] < need_blocks:
                        raise ValueError(
                            f"kv_cache has {kv_view.shape[0]} blocks, need {need_blocks}"
                        )
                    block_ids_np = np.arange(need_blocks, dtype=np.int64)

        is_cuda_target = target_device.type == "cuda"
        stream_ctx = (
            torch.cuda.stream(cuda_slot.stream)
            if (is_cuda_target and cuda_slot is not None)
            else contextmanager(lambda: (yield))()
        )

        # Only materialize full output buffers when no paged kv_cache target exists or explicitly requested
        materialize_outputs = (kv_cache is None) or bool(return_restored_tensors)
        with stream_ctx:
            out_c: Optional[torch.Tensor] = (
                torch.empty((n_restore, d_c), device=target_device, dtype=target_dtype)
                if materialize_outputs
                else None
            )
            out_pe: Optional[torch.Tensor] = (
                torch.empty((n_restore, d_pe), device=target_device, dtype=target_dtype)
                if materialize_outputs
                else None
            )

            restored_mask_np = np.zeros((n_restore,), dtype=np.bool_) if n_restore > 0 else None
            nvme_blk_bytes_read = 0
            pcie_bytes_transferred = 0
            touched_phys_blocks: set[int] = set()
            cold_blocks_read = 0

            def _record_cpu_indices(pos_np: np.ndarray) -> tuple[np.ndarray, Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray]]:
                """Compute in-range mask & scatter indices purely on CPU (zero GPU sync)."""
                mask_np = (pos_np >= start_pos) & (pos_np < end_pos)
                if not np.any(mask_np):
                    return mask_np, None, None, None
                pos_v_np = pos_np[mask_np]
                local_idx_np = pos_v_np - start_pos
                if restored_mask_np is not None:
                    restored_mask_np[local_idx_np] = True
                phys_np: Optional[np.ndarray] = None
                slots_np: Optional[np.ndarray] = None
                if kv_view is not None and block_ids_np is not None:
                    phys_np = block_ids_np[pos_v_np // block_size]
                    slots_np = pos_v_np % block_size
                    touched_phys_blocks.update(int(x) for x in np.unique(phys_np).tolist())
                return mask_np, local_idx_np, phys_np, slots_np

            def _scatter_device_chunk(
                c_chunk: torch.Tensor,
                pe_chunk: torch.Tensor,
                pos_np: np.ndarray,
            ) -> int:
                """Scatter already-dequantized (L0/L1_hot) chunk with CPU-computed indices (zero GPU sync)."""
                if n_restore == 0 or pos_np.size == 0:
                    return 0
                mask_np, local_idx_np, phys_np, slots_np = _record_cpu_indices(pos_np)
                if local_idx_np is None:
                    return 0
                m = int(local_idx_np.size)
                if m == int(pos_np.size):
                    c_sel = c_chunk
                    pe_sel = pe_chunk
                else:
                    # Contiguous slice fast path (L0 and L1_hot ranges are almost always contiguous!)
                    nz = np.flatnonzero(mask_np)
                    s0, s1 = int(nz[0]), int(nz[-1]) + 1
                    if s1 - s0 == m:
                        c_sel = c_chunk[s0:s1]
                        pe_sel = pe_chunk[s0:s1]
                    else:
                        idx_src = torch.from_numpy(nz).to(device=c_chunk.device, dtype=torch.long)
                        c_sel = c_chunk.index_select(0, idx_src)
                        pe_sel = pe_chunk.index_select(0, idx_src)

                non_blocking = is_cuda_target and (c_sel.device.type == "cuda" or c_sel.is_pinned())
                c_v = c_sel.to(device=target_device, dtype=target_dtype, non_blocking=non_blocking)
                pe_v = pe_sel.to(device=target_device, dtype=target_dtype, non_blocking=non_blocking)

                if out_c is not None and out_pe is not None:
                    if local_idx_np[-1] - local_idx_np[0] + 1 == m and (m == 1 or bool(np.all(np.diff(local_idx_np) == 1))):
                        lo = int(local_idx_np[0])
                        out_c[lo : lo + m] = c_v
                        out_pe[lo : lo + m] = pe_v
                    else:
                        loc_t = torch.from_numpy(local_idx_np).to(device=target_device, dtype=torch.long)
                        out_c[loc_t] = c_v
                        out_pe[loc_t] = pe_v

                if kv_view is not None and phys_np is not None and slots_np is not None:
                    if is_cuda_target and cuda_slot is not None:
                        sidx, st = cuda_slot.next_stage(m, d_c, d_pe)
                        assert st.phys is not None and st.slots is not None
                        st.phys[:m].copy_(torch.from_numpy(phys_np))
                        st.slots[:m].copy_(torch.from_numpy(slots_np))
                        phys_t = st.phys[:m].to(device=target_device, non_blocking=True)
                        slots_t = st.slots[:m].to(device=target_device, non_blocking=True)
                        kv_view[phys_t, slots_t, :d_c] = c_v
                        kv_view[phys_t, slots_t, d_c:] = pe_v
                        cuda_slot.mark_recorded(sidx)
                    else:
                        phys_t = torch.from_numpy(phys_np).to(device=target_device, dtype=torch.long)
                        slots_t = torch.from_numpy(slots_np).to(device=target_device, dtype=torch.long)
                        kv_view[phys_t, slots_t, :d_c] = c_v
                        kv_view[phys_t, slots_t, d_c:] = pe_v
                return m

            def _scatter_cold_int8_np(
                c_np: np.ndarray,
                pe_np: np.ndarray,
                cs_np: np.ndarray,
                ps_np: np.ndarray,
                pos_np: np.ndarray,
            ) -> int:
                """Filter cold int8 tokens on CPU, stage into pinned memory, async H2D + dequant + scatter."""
                if n_restore == 0 or pos_np.size == 0:
                    return 0
                pos_i64 = np.asarray(pos_np, dtype=np.int64).reshape(-1)
                mask_np, local_idx_np, phys_np, slots_np = _record_cpu_indices(pos_i64)
                if local_idx_np is None:
                    return 0
                m = int(local_idx_np.size)
                if m == int(pos_i64.size):
                    c_sel = np.ascontiguousarray(c_np)
                    pe_sel = np.ascontiguousarray(pe_np)
                    cs_sel = np.ascontiguousarray(cs_np, dtype=np.float32)
                    ps_sel = np.ascontiguousarray(ps_np, dtype=np.float32)
                else:
                    c_sel = np.ascontiguousarray(c_np[mask_np])
                    pe_sel = np.ascontiguousarray(pe_np[mask_np])
                    cs_sel = np.ascontiguousarray(cs_np[mask_np], dtype=np.float32)
                    ps_sel = np.ascontiguousarray(ps_np[mask_np], dtype=np.float32)

                if is_cuda_target and cuda_slot is not None:
                    sidx, st = cuda_slot.next_stage(m, d_c, d_pe)
                    assert (
                        st.c_i8 is not None
                        and st.pe_i8 is not None
                        and st.cs is not None
                        and st.ps is not None
                        and st.phys is not None
                        and st.slots is not None
                        and st.local_idx is not None
                    )
                    st.c_i8[:m].numpy()[:] = c_sel
                    st.pe_i8[:m].numpy()[:] = pe_sel
                    st.cs[:m].numpy()[:] = cs_sel
                    st.ps[:m].numpy()[:] = ps_sel
                    if phys_np is not None and slots_np is not None:
                        st.phys[:m].numpy()[:] = phys_np
                        st.slots[:m].numpy()[:] = slots_np
                    if out_c is not None and out_pe is not None:
                        st.local_idx[:m].numpy()[:] = local_idx_np

                    c_dev = st.c_i8[:m].to(device=target_device, non_blocking=True)
                    pe_dev = st.pe_i8[:m].to(device=target_device, non_blocking=True)
                    cs_dev = st.cs[:m].to(device=target_device, non_blocking=True)
                    ps_dev = st.ps[:m].to(device=target_device, non_blocking=True)
                    c_dq = (c_dev.to(torch.float32) * cs_dev[:, None]).to(target_dtype)
                    pe_dq = (pe_dev.to(torch.float32) * ps_dev[:, None]).to(target_dtype)

                    if out_c is not None and out_pe is not None:
                        loc_dev = st.local_idx[:m].to(device=target_device, non_blocking=True)
                        out_c[loc_dev] = c_dq
                        out_pe[loc_dev] = pe_dq
                    if kv_view is not None and phys_np is not None and slots_np is not None:
                        phys_dev = st.phys[:m].to(device=target_device, non_blocking=True)
                        slots_dev = st.slots[:m].to(device=target_device, non_blocking=True)
                        kv_view[phys_dev, slots_dev, :d_c] = c_dq
                        kv_view[phys_dev, slots_dev, d_c:] = pe_dq
                    cuda_slot.mark_recorded(sidx)
                else:
                    c_dq = (
                        torch.from_numpy(c_sel).to(device=target_device, dtype=torch.float32)
                        * torch.from_numpy(cs_sel).to(device=target_device)[:, None]
                    ).to(target_dtype)
                    pe_dq = (
                        torch.from_numpy(pe_sel).to(device=target_device, dtype=torch.float32)
                        * torch.from_numpy(ps_sel).to(device=target_device)[:, None]
                    ).to(target_dtype)
                    if out_c is not None and out_pe is not None:
                        loc_dev = torch.from_numpy(local_idx_np).to(device=target_device, dtype=torch.long)
                        out_c[loc_dev] = c_dq
                        out_pe[loc_dev] = pe_dq
                    if kv_view is not None and phys_np is not None and slots_np is not None:
                        phys_dev = torch.from_numpy(phys_np).to(device=target_device, dtype=torch.long)
                        slots_dev = torch.from_numpy(slots_np).to(device=target_device, dtype=torch.long)
                        kv_view[phys_dev, slots_dev, :d_c] = c_dq
                        kv_view[phys_dev, slots_dev, d_c:] = pe_dq
                return m

            contiguous_tiers = (
                int(layer_cache.n_sink) + int(layer_cache.n_cold) + int(layer_cache.hot_len)
                == int(layer_cache.offset)
            )

            if n_restore > 0:
                # 1. L0 attention sinks (only if `[start_pos, end_pos)` overlaps `[0, n_sink)`)
                if layer_cache.n_sink > 0 and start_pos < layer_cache.n_sink:
                    ns = layer_cache.n_sink
                    if contiguous_tiers and layer_cache.sink_pos.device.type == "cuda":
                        sink_pos_np = np.arange(0, ns, dtype=np.int64)
                    else:
                        sink_pos_np = layer_cache.sink_pos[:ns].detach().cpu().numpy().astype(np.int64, copy=False)
                    written = _scatter_device_chunk(
                        layer_cache.sink_c[:ns],
                        layer_cache.sink_pe[:ns],
                        sink_pos_np,
                    )
                    if is_cuda_target:
                        pcie_bytes_transferred += written * (d_c + d_pe) * elem_size

                # 2. L4 cold archive (stream only blocks overlapping `[start_pos, end_pos)`)
                if layer_cache.n_cold > 0:
                    if layer_cache.is_disk:
                        nb = layer_cache.n_blocks
                        cold_base = int(layer_cache.sink)
                        B = int(layer_cache.box_block_size)
                        b_start = max(0, (start_pos - cold_base) // B)
                        b_end = min(nb, max(0, (end_pos - cold_base + B - 1) // B))
                        for b0 in range(b_start, b_end, chunk_blocks):
                            b1 = min(b0 + chunk_blocks, b_end)
                            blk_arr, read_b = layer_cache._read_blocks_disk(
                                np.arange(b0, b1, dtype=np.int32)
                            )
                            nvme_blk_bytes_read += read_b
                            cold_blocks_read += b1 - b0
                            written = _scatter_cold_int8_np(
                                blk_arr["c"].reshape(-1, d_c),
                                blk_arr["pe"].reshape(-1, d_pe),
                                blk_arr["cs"].reshape(-1),
                                blk_arr["ps"].reshape(-1),
                                blk_arr["pos"].reshape(-1),
                            )
                            if is_cuda_target:
                                pcie_bytes_transferred += written * layer_cache._pcie_tok_int8_bytes

                        if layer_cache._tail_n > 0:
                            tn = layer_cache._tail_n
                            written = _scatter_cold_int8_np(
                                layer_cache._tail_c[:tn],
                                layer_cache._tail_pe[:tn],
                                layer_cache._tail_cs[:tn],
                                layer_cache._tail_ps[:tn],
                                layer_cache._tail_pos[:tn],
                            )
                            if is_cuda_target:
                                pcie_bytes_transferred += written * layer_cache._pcie_tok_int8_bytes
                    else:
                        nc = layer_cache.n_cold
                        written = _scatter_cold_int8_np(
                            layer_cache._ram_c[:nc],
                            layer_cache._ram_pe[:nc],
                            layer_cache._ram_cs[:nc],
                            layer_cache._ram_ps[:nc],
                            layer_cache._ram_pos[:nc],
                        )
                        if is_cuda_target:
                            pcie_bytes_transferred += written * layer_cache._pcie_tok_int8_bytes

                # 3. L1_hot chronological ring (exact dtype)
                if layer_cache.hot_len > 0:
                    hc, hpe, hpos = layer_cache._get_hot_chronological()
                    if contiguous_tiers and hpos.device.type == "cuda":
                        hot_start = int(layer_cache.offset) - int(layer_cache.hot_len)
                        hot_pos_np = np.arange(hot_start, int(layer_cache.offset), dtype=np.int64)
                    else:
                        hot_pos_np = hpos.detach().cpu().numpy().astype(np.int64, copy=False)
                    written = _scatter_device_chunk(hc, hpe, hot_pos_np)
                    if is_cuda_target:
                        pcie_bytes_transferred += written * (d_c + d_pe) * elem_size

            restored_count = int(restored_mask_np.sum()) if restored_mask_np is not None else 0
            if restored_count != expected_restore_tokens:
                raise RuntimeError(
                    f"Short restore for request_id={req_id!r} layer={layer_name!r}: "
                    f"restored {restored_count} tokens, expected {expected_restore_tokens} "
                    f"for range [{start_pos}, {end_pos})"
                )

            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            blocks_scattered = len(touched_phys_blocks)
            full_reload_bytes = int(n_restore * (d_c + d_pe) * elem_size)
            stats: dict[str, Any] = {
                "mode": "full_restore",
                "layer_name": layer_name,
                "layer_idx": layer_idx,
                "request_id": req_id,
                "start_pos": start_pos,
                "end_pos": end_pos,
                "num_computed_tokens": start_pos,
                "tokens_restored": restored_count,
                "blocks_scattered": blocks_scattered,
                "block_size": block_size,
                "tensors_materialized": materialize_outputs,
                "n_sink": layer_cache.n_sink,
                "n_hot": layer_cache.hot_len,
                "n_cold": layer_cache.n_cold,
                "n_total_blocks": layer_cache.n_blocks,
                "n_cand_blocks": cold_blocks_read,
                "prune_ratio": (
                    1.0 - float(cold_blocks_read) / float(layer_cache.n_blocks)
                    if layer_cache.n_blocks > 0
                    else 0.0
                ),
                "nvme_blk_bytes_read": nvme_blk_bytes_read,
                "pcie_bytes_transferred": pcie_bytes_transferred,
                "full_reload_bytes": full_reload_bytes,
                "host_bytes": layer_cache.host_bytes(),
                "disk_bytes": layer_cache.disk_bytes(),
                "load_ms": elapsed_ms,
            }
            if materialize_outputs:
                assert out_c is not None and out_pe is not None
                out_pos = torch.arange(start_pos, end_pos, device=target_device, dtype=torch.int32)
                return out_c, out_pe, out_pos, stats
            return (
                torch.empty((0, d_c), device=target_device, dtype=target_dtype),
                torch.empty((0, d_pe), device=target_device, dtype=target_dtype),
                torch.empty((0,), device=target_device, dtype=torch.int32),
                stats,
            )

    @torch.no_grad()
    def _run_dc_box_demand_layer(
        self,
        *,
        req_id: str,
        layer_name: str,
        session: TorchHorizonMLASession,
        q_nope_abs: Optional[torch.Tensor],
        q_pe: Optional[torch.Tensor],
        c_cur: Optional[torch.Tensor] = None,
        pe_cur: Optional[torch.Tensor] = None,
        top_tokens: Optional[int] = None,
        k_per_query: Optional[int] = None,
        box_top_blocks: Optional[int] = None,
        max_cand_blocks: Optional[int] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any]]:
        """Execute demand-paged DC-Box retrieval on a single opened NVMe MLA layer."""
        t0 = time.perf_counter()
        layer_idx = self._resolve_layer_idx(layer_name, request_id=req_id)
        layer_cache = session[layer_idx]
        d_c = layer_cache.d_c
        d_pe = layer_cache.d_pe
        elem_size = layer_cache.sink_c.element_size()

        if q_nope_abs is None or q_pe is None:
            # Deferred query mode: return O(1) hot tiers (`L0` + `L1_hot`) with 0 cold NVMe reads
            dummy_q = torch.empty((1, 0, d_pe), device=layer_cache.device, dtype=layer_cache.dtype)
            c_kv, k_pe, positions = layer_cache.fetch_active_latents(
                dummy_q,
                dummy_q,
                c_cur=c_cur,
                pe_cur=pe_cur,
                query_l4=False,
                return_positions=True,
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            full_reload_bytes = int(layer_cache.n_cold * (d_c + d_pe) * elem_size)
            stats = {
                "mode": "dc_box_demand",
                "l4_deferred": True,
                "layer_name": layer_name,
                "layer_idx": layer_idx,
                "request_id": req_id,
                "n_total_tokens": layer_cache.offset,
                "n_sink": layer_cache.n_sink,
                "n_hot": layer_cache.hot_len,
                "n_cold": layer_cache.n_cold,
                "n_total_blocks": layer_cache.n_blocks,
                "n_cand_blocks": 0,
                "n_blocks_pruned": layer_cache.n_blocks,
                "prune_ratio": 1.0 if layer_cache.n_blocks > 0 else 0.0,
                "n_cold_selected": 0,
                "n_active_tokens": int(c_kv.shape[0]),
                "nvme_box_bytes_read": 0,
                "nvme_blk_bytes_read": 0,
                "selected_payload_bytes": 0,
                "selected_dtype_bytes": 0,
                "pcie_bytes_transferred": 0,
                "pcie_kv_int8_bytes": 0,
                "pcie_kv_dtype_bytes": 0,
                "full_reload_bytes": full_reload_bytes,
                "full_reload_int8_bytes": int(layer_cache.n_cold * layer_cache._pcie_tok_int8_bytes),
                "pcie_reduction_factor": float(full_reload_bytes) if full_reload_bytes > 0 else 1.0,
                "host_bytes": layer_cache.host_bytes(),
                "disk_bytes": layer_cache.disk_bytes(),
                "gpu_kv_bytes": layer_cache.gpu_kv_bytes(),
                "load_ms": elapsed_ms,
            }
            return c_kv, k_pe, positions, stats

        # Apply optional per-call retrieval overrides cleanly
        orig_top_tokens = layer_cache.top_tokens
        orig_k_per_query = layer_cache.k_per_query
        orig_box_top_blocks = layer_cache.box_top_blocks
        orig_max_cand_blocks = layer_cache.max_cand_blocks
        try:
            if top_tokens is not None:
                layer_cache.top_tokens = int(top_tokens)
            if k_per_query is not None:
                layer_cache.k_per_query = int(k_per_query)
            if box_top_blocks is not None:
                layer_cache.box_top_blocks = int(box_top_blocks)
            if max_cand_blocks is not None:
                layer_cache.max_cand_blocks = int(max_cand_blocks)

            c_kv, k_pe, positions = layer_cache.fetch_active_latents(
                q_nope_abs,
                q_pe,
                c_cur=c_cur,
                pe_cur=pe_cur,
                query_l4=True,
                return_positions=True,
            )
        finally:
            layer_cache.top_tokens = orig_top_tokens
            layer_cache.k_per_query = orig_k_per_query
            layer_cache.box_top_blocks = orig_box_top_blocks
            layer_cache.max_cand_blocks = orig_max_cand_blocks

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        qstats = dict(layer_cache.last_query_stats)
        n_total_blocks = int(qstats.get("n_total_blocks", layer_cache.n_blocks))
        n_cand_blocks = int(qstats.get("n_cand_blocks", 0))
        pcie_transferred = int(qstats.get("pcie_total_h2d_bytes", 0))
        selected_payload_bytes = int(
            qstats.get("selected_payload_bytes", qstats.get("pcie_kv_int8_bytes", 0))
        )
        selected_dtype_bytes = int(
            qstats.get("selected_dtype_bytes", qstats.get("pcie_kv_dtype_bytes", 0))
        )
        full_reload_bytes = int(layer_cache.n_cold * (d_c + d_pe) * elem_size)
        full_reload_int8_bytes = int(layer_cache.n_cold * layer_cache._pcie_tok_int8_bytes)
        reduction_denom = max(1, pcie_transferred if pcie_transferred > 0 else selected_payload_bytes)

        stats = {
            "mode": "dc_box_demand",
            "l4_deferred": False,
            "layer_name": layer_name,
            "layer_idx": layer_idx,
            "request_id": req_id,
            "n_total_tokens": layer_cache.offset,
            "n_sink": layer_cache.n_sink,
            "n_hot": layer_cache.hot_len,
            "n_cold": layer_cache.n_cold,
            "n_total_blocks": n_total_blocks,
            "n_cand_blocks": n_cand_blocks,
            "n_blocks_pruned": max(0, n_total_blocks - n_cand_blocks),
            "prune_ratio": float(qstats.get("prune_ratio", 0.0)),
            "n_cold_selected": int(qstats.get("n_cold_selected", 0)),
            "n_active_tokens": int(c_kv.shape[0]),
            "nvme_box_bytes_read": int(qstats.get("nvme_box_bytes_read", 0)),
            "nvme_blk_bytes_read": int(qstats.get("nvme_blk_bytes_read", 0)),
            "selected_payload_bytes": selected_payload_bytes,
            "selected_dtype_bytes": selected_dtype_bytes,
            "pcie_bytes_transferred": pcie_transferred,
            "pcie_kv_int8_bytes": int(qstats.get("pcie_kv_int8_bytes", 0)),
            "pcie_kv_dtype_bytes": int(qstats.get("pcie_kv_dtype_bytes", 0)),
            "full_reload_bytes": full_reload_bytes,
            "full_reload_int8_bytes": full_reload_int8_bytes,
            "pcie_reduction_factor": float(full_reload_bytes) / float(reduction_denom),
            "host_bytes": layer_cache.host_bytes(),
            "disk_bytes": layer_cache.disk_bytes(),
            "gpu_kv_bytes": layer_cache.gpu_kv_bytes(),
            "load_ms": elapsed_ms,
            "box_scan_ms": float(qstats.get("box_scan_ms", 0.0)),
            "blk_pread_ms": float(qstats.get("blk_pread_ms", 0.0)),
            "verify_ms": float(qstats.get("verify_ms", 0.0)),
        }
        return c_kv, k_pe, positions, stats

    @torch.no_grad()
    def wait_for_layer_load(
        self,
        layer_name: str,
        *,
        q_nope_abs: Optional[torch.Tensor] = None,
        q_pe: Optional[torch.Tensor] = None,
        request_id: Optional[str] = None,
        c_cur: Optional[torch.Tensor] = None,
        pe_cur: Optional[torch.Tensor] = None,
        top_tokens: Optional[int] = None,
        k_per_query: Optional[int] = None,
        box_top_blocks: Optional[int] = None,
        max_cand_blocks: Optional[int] = None,
    ) -> (
        tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any]]
        | dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any]]]
    ):
        """Return loaded/demand-paged `(c_kv, k_pe, positions, stats)` for `layer_name`.

        - If `request_id` is given: returns the 4-tuple for that request (raising `KeyError` if unloaded).
        - If `request_id` is omitted and 0 requests are loaded: returns an empty 4-tuple.
        - If `request_id` is omitted and 1 request is active: returns its 4-tuple directly.
        - If `request_id` is omitted and >1 requests are concurrently active: returns a
          `dict[request_id, (c_kv, k_pe, positions, stats)]` across all active loaded requests
          (never crashes standard vLLM multi-request batched calls to `wait_for_layer_load(layer_name)`).
        """
        active_ids = self._resolve_active_load_request_ids(request_id)
        if not active_ids:
            empty_c = torch.empty((0, self.config.kv_lora_rank), device=self.config.device, dtype=self.config.dtype)
            empty_pe = torch.empty((0, self.config.qk_rope_head_dim), device=self.config.device, dtype=self.config.dtype)
            empty_pos = torch.empty((0,), device=self.config.device, dtype=torch.int32)
            return empty_c, empty_pe, empty_pos, {
                "mode": self.config.mode,
                "layer_name": layer_name,
                "n_active_tokens": 0,
                "pcie_bytes_transferred": 0,
                "host_bytes": self.host_bytes(),
            }

        if len(active_ids) == 1:
            return self._wait_for_single_request_layer_load(
                req_id=active_ids[0],
                layer_name=layer_name,
                q_nope_abs=q_nope_abs,
                q_pe=q_pe,
                c_cur=c_cur,
                pe_cur=pe_cur,
                top_tokens=top_tokens,
                k_per_query=k_per_query,
                box_top_blocks=box_top_blocks,
                max_cand_blocks=max_cand_blocks,
            )

        return {
            rid: self._wait_for_single_request_layer_load(
                req_id=rid,
                layer_name=layer_name,
                q_nope_abs=q_nope_abs,
                q_pe=q_pe,
                c_cur=c_cur,
                pe_cur=pe_cur,
                top_tokens=top_tokens,
                k_per_query=k_per_query,
                box_top_blocks=box_top_blocks,
                max_cand_blocks=max_cand_blocks,
            )
            for rid in active_ids
        }

    def _wait_for_single_request_layer_load(
        self,
        *,
        req_id: str,
        layer_name: str,
        q_nope_abs: Optional[torch.Tensor],
        q_pe: Optional[torch.Tensor],
        c_cur: Optional[torch.Tensor],
        pe_cur: Optional[torch.Tensor],
        top_tokens: Optional[int],
        k_per_query: Optional[int],
        box_top_blocks: Optional[int],
        max_cand_blocks: Optional[int],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any]]:
        key = (req_id, layer_name)
        if q_nope_abs is None and q_pe is None and key in self._pending_load_futures:
            fut, target_dev = self._pending_load_futures.pop(key)
            res, ev = fut.result()
            if ev is not None and target_dev is not None and target_dev.type == "cuda":
                torch.cuda.current_stream(target_dev).wait_event(ev)
            if res[3].get("mode") == "full_restore" and not res[3].get("tensors_materialized", True):
                self._completed_full_restore_stats[key] = res[3]
            return res

        if q_nope_abs is None and q_pe is None and key in self._staged_layer_outputs:
            res = self._staged_layer_outputs.pop(key)
            if res[3].get("mode") == "full_restore" and not res[3].get("tensors_materialized", True):
                self._completed_full_restore_stats[key] = res[3]
            return res

        if q_nope_abs is None and q_pe is None and key in self._completed_full_restore_stats:
            stats = self._completed_full_restore_stats[key]
            return (
                torch.empty((0, self.config.kv_lora_rank), device=self.config.device, dtype=self.config.dtype),
                torch.empty((0, self.config.qk_rope_head_dim), device=self.config.device, dtype=self.config.dtype),
                torch.empty((0,), device=self.config.device, dtype=torch.int32),
                stats,
            )

        sess = self._loaded_sessions[req_id]
        spec = self._loaded_specs[req_id]
        if spec.mode == "full_restore":
            layer_idx = self._resolve_layer_idx(layer_name, request_id=req_id)
            return self._full_restore_layer(
                req_id=req_id,
                layer_name=layer_name,
                layer_idx=layer_idx,
                layer_cache=sess[layer_idx],
                kv_cache=None,
                block_ids=spec.block_ids,
                num_external_tokens=spec.num_external_tokens,
                num_computed_tokens=spec.num_computed_tokens,
                return_restored_tensors=True,
            )

        if q_nope_abs is None and q_pe is None and layer_name in self._staged_queries:
            q_nope_abs, q_pe = self._staged_queries[layer_name]

        return self._run_dc_box_demand_layer(
            req_id=req_id,
            layer_name=layer_name,
            session=sess,
            q_nope_abs=q_nope_abs,
            q_pe=q_pe,
            c_cur=c_cur,
            pe_cur=pe_cur,
            top_tokens=top_tokens,
            k_per_query=k_per_query,
            box_top_blocks=box_top_blocks,
            max_cand_blocks=max_cand_blocks,
        )

    def _resolve_active_load_request_ids(self, request_id: Optional[str]) -> list[str]:
        if request_id is not None:
            if request_id not in self._loaded_sessions:
                raise KeyError(
                    f"No loaded NVMe session for request_id={request_id!r}. "
                    "Call `start_load_kv` first."
                )
            return [request_id]
        step_active = [r for r in self._step_loaded_req_ids if r in self._loaded_sessions]
        if step_active:
            return step_active
        return list(self._loaded_sessions.keys())

    @staticmethod
    def _check_kv_layer_not_fp8(kv_layer: Any, kwargs: dict[str, Any]) -> None:
        if "c_kv" in kwargs and isinstance(kwargs["c_kv"], torch.Tensor):
            _check_not_fp8_dtype(kwargs["c_kv"].dtype)
        if "k_pe" in kwargs and isinstance(kwargs["k_pe"], torch.Tensor):
            _check_not_fp8_dtype(kwargs["k_pe"].dtype)
        if isinstance(kv_layer, torch.Tensor):
            _check_not_fp8_dtype(kv_layer.dtype)
        elif isinstance(kv_layer, (tuple, list)):
            for elem in kv_layer:
                if isinstance(elem, torch.Tensor):
                    _check_not_fp8_dtype(elem.dtype)

    @staticmethod
    def _resolve_num_computed_tokens_for_save(
        spec: RequestSaveSpec,
        save_specs: list[RequestSaveSpec],
        attn_metadata: Any,
        kwargs: dict[str, Any],
    ) -> int:
        if int(spec.num_computed_tokens) > 0:
            return int(spec.num_computed_tokens)
        raw = _meta_get(attn_metadata, kwargs, "num_computed_tokens")
        if raw is None:
            return 0
        if isinstance(raw, dict):
            return max(0, int(raw[spec.request_id])) if spec.request_id in raw else 0
        if isinstance(raw, (int, np.integer)):
            return max(0, int(raw)) if len(save_specs) == 1 else 0
        req_ids_raw = _meta_get(attn_metadata, kwargs, "request_ids", "req_ids")
        if req_ids_raw is not None:
            req_ids = [str(r) for r in req_ids_raw]
            if spec.request_id in req_ids:
                vals = _to_int_list(raw)
                idx = req_ids.index(spec.request_id)
                if idx < len(vals):
                    return max(0, vals[idx])
        elif len(save_specs) == 1:
            vals = _to_int_list(raw)
            return max(0, vals[0]) if vals else 0
        return 0

    @torch.no_grad()
    def save_kv_layer(
        self,
        layer_name: str,
        kv_layer: Any,
        attn_metadata: Any = None,
        **kwargs: Any,
    ) -> None:
        """Append evicted/prefix `(c_kv, k_pe)` tokens into NVMe `TorchHorizonMLACache` (`0 B` Host RAM).

        In multi-request batches, gives worker-side `request_token_ranges` and
        `query_start_loc` + `req_ids` strict priority over scheduler metadata so tokens
        from one request can NEVER contaminate another request's saved NVMe session.
        When `num_computed_tokens > 0` (partial GPU prefix hit), either recovers the
        full `[0 .. num_computed + num_scheduled)` prefix from paged `block_ids` or
        marks the save as partial tail-only so shifted tail tokens are NEVER registered
        at position 0 under `token_ids[:sched]`.
        """
        self._check_kv_layer_not_fp8(kv_layer, kwargs)
        layer_idx = self._resolve_layer_idx(layer_name)
        save_specs = self._resolve_save_specs_for_layer(attn_metadata, kwargs)

        for spec_idx, spec in enumerate(save_specs):
            eff_computed = self._resolve_num_computed_tokens_for_save(
                spec, save_specs, attn_metadata, kwargs
            )
            active = self._get_or_create_save_session(spec)
            active.layer_name_to_idx[layer_name] = layer_idx
            c_kv, k_pe, extracted_from_zero = self._extract_latents_for_save(
                kv_layer=kv_layer,
                attn_metadata=attn_metadata,
                spec=spec,
                spec_idx=spec_idx,
                save_specs=save_specs,
                kwargs=kwargs,
                eff_computed=eff_computed,
            )
            if eff_computed > 0:
                if extracted_from_zero:
                    active.base_offset = 0
                else:
                    active.base_offset = max(active.base_offset, eff_computed)
                    active.skipped_partial_prefix = True
                    continue
            if int(c_kv.shape[0]) > 0:
                if self.config.async_save:
                    self._enqueue_async_layer_save(active, layer_idx, c_kv, k_pe)
                else:
                    active.session[layer_idx].update(c_kv, k_pe)

    def _enqueue_async_layer_save(
        self,
        active: _ActiveSaveSession,
        layer_idx: int,
        c_kv: torch.Tensor,
        k_pe: torch.Tensor,
    ) -> None:
        """Stage `(c_kv, k_pe)` off the forward thread via a dedicated CUDA D2H stream and save worker."""
        prev_fut = active.pending_layer_futures.get(layer_idx)
        d2h_ev: Optional[torch.cuda.Event] = None
        if c_kv.device.type == "cuda":
            dev = c_kv.device
            d2h_stream = self._get_cuda_d2h_stream(dev)
            cur_stream = torch.cuda.current_stream(dev)
            d2h_stream.wait_stream(cur_stream)
            with torch.cuda.stream(d2h_stream):
                c_src = c_kv.detach().contiguous()
                pe_src = k_pe.detach().contiguous()
                c_host = torch.empty(c_src.shape, dtype=c_src.dtype, device="cpu", pin_memory=True)
                pe_host = torch.empty(pe_src.shape, dtype=pe_src.dtype, device="cpu", pin_memory=True)
                c_host.copy_(c_src, non_blocking=True)
                pe_host.copy_(pe_src, non_blocking=True)
                d2h_ev = torch.cuda.Event()
                d2h_ev.record(d2h_stream)
            # Keep source tensors alive on d2h_stream until copy completes
            c_kv.record_stream(d2h_stream)
            k_pe.record_stream(d2h_stream)
            c_src.record_stream(d2h_stream)
            pe_src.record_stream(d2h_stream)
        else:
            c_host = c_kv.detach().clone()
            pe_host = k_pe.detach().clone()

        def _worker() -> None:
            if prev_fut is not None:
                prev_fut.result()
            if d2h_ev is not None:
                d2h_ev.synchronize()
            active.session[layer_idx].update(c_host, pe_host)

        active.pending_layer_futures[layer_idx] = self._get_save_pool().submit(_worker)

    def _resolve_save_specs_for_layer(
        self,
        attn_metadata: Any,
        kwargs: dict[str, Any],
    ) -> list[RequestSaveSpec]:
        req_id = _meta_get(attn_metadata, kwargs, "request_id", "req_id")

        bound_saves: dict[str, RequestSaveSpec] = {}
        if self.has_connector_metadata():
            meta = self._get_connector_metadata()
            if isinstance(meta, HorizonConnectorMetadata):
                bound_saves = meta.requests_to_save

        if req_id is not None:
            req_id = str(req_id)
            if req_id in self._active_save_sessions:
                return [self._active_save_sessions[req_id].spec]
            if req_id in bound_saves:
                return [bound_saves[req_id]]
            # Direct worker-side save without explicit scheduler metadata
            toks = _meta_get(attn_metadata, kwargs, "token_ids")
            block_ids = _meta_get(attn_metadata, kwargs, "block_ids")
            sid = _meta_get(attn_metadata, kwargs, "session_id")
            raw_nct = _meta_get(attn_metadata, kwargs, "num_computed_tokens")
            nct = int(raw_nct) if isinstance(raw_nct, (int, np.integer)) else 0
            req_lora = _meta_get(attn_metadata, kwargs, "lora_id")
            req_mm = _meta_get(attn_metadata, kwargs, "mm_hash")
            if toks is not None:
                return [
                    self._make_save_spec(
                        req_id,
                        toks,
                        block_ids=_extract_block_ids(block_ids),
                        session_id=sid,
                        num_computed_tokens=nct,
                        lora_id=req_lora,
                        mm_hash=req_mm,
                    )
                ]
            eff_lora = self.config.lora_id if req_lora is None else str(req_lora)
            eff_mm = self.config.mm_hash if req_mm is None else str(req_mm)
            ns_key = _canonical_namespace(
                model_id=self.config.model_id,
                kv_dtype=self.config.kv_dtype_str,
                tp_rank=self.config.tp_rank,
                pp_rank=self.config.pp_rank,
                kv_lora_rank=self.config.kv_lora_rank,
                qk_rope_head_dim=self.config.qk_rope_head_dim,
                num_layers=self.config.num_layers,
                lora_id=eff_lora,
                mm_hash=eff_mm,
            )
            ph = hashlib.sha256(f"req:{ns_key}:{req_id}".encode("utf-8")).hexdigest()
            return [
                RequestSaveSpec(
                    request_id=req_id,
                    token_ids=[],
                    prefix_hash=ph,
                    session_id=sid or req_id,
                    session_dir=str(
                        self.registry.allocate_staging_dir(
                            ph, tp_rank=self.config.tp_rank, pp_rank=self.config.pp_rank
                        ).resolve()
                    ),
                    block_ids=_extract_block_ids(block_ids),
                    num_tokens=int(kwargs.get("num_tokens", 0)),
                    num_computed_tokens=max(0, nct),
                    lora_id=eff_lora,
                    mm_hash=eff_mm,
                )
            ]

        if bound_saves:
            return list(bound_saves.values())

        # In real vLLM v1, save_kv_layer() is invoked on every layer for every step,
        # including decode steps and intermediate chunked-prefill steps whose bound
        # HorizonConnectorMetadata intentionally has requests_to_save == {}.
        if self.has_connector_metadata() and isinstance(
            self._get_connector_metadata(), HorizonConnectorMetadata
        ):
            return []

        if len(self._active_save_sessions) == 1:
            return [next(iter(self._active_save_sessions.values())).spec]

        raise ValueError(
            "save_kv_layer could not determine target request: bind `HorizonConnectorMetadata` "
            "with `requests_to_save` or pass `request_id=...`."
        )

    def _get_or_create_save_session(self, spec: RequestSaveSpec) -> _ActiveSaveSession:
        existing = self._active_save_sessions.get(spec.request_id)
        if existing is not None:
            return existing

        sdir = Path(spec.session_dir)
        # Never open an existing non-empty live session directory with O_TRUNC!
        if sdir.exists() and any(sdir.iterdir()):
            sdir = self.registry.allocate_staging_dir(
                spec.prefix_hash, tp_rank=self.config.tp_rank, pp_rank=self.config.pp_rank
            ).resolve()
            spec.session_dir = str(sdir)
        sdir.mkdir(parents=True, exist_ok=True)
        tier_kwargs = _filter_supported_kwargs(
            TorchHorizonMLASession,
            {
                "sbox_size": self.config.sbox_size,
                "box_index_mode": self.config.box_index_mode,
                "tier_policy": self.config.tier_policy,
                "host_ram_budget_mib": self.config.host_ram_budget_mib,
                "use_o_direct": self.config.use_o_direct,
            },
        )
        sess = TorchHorizonMLASession(
            num_layers=self.config.num_layers,
            kv_lora_rank=self.config.kv_lora_rank,
            qk_rope_head_dim=self.config.qk_rope_head_dim,
            sink=self.config.sink,
            hot_window=self.config.hot_window,
            device=self.config.device,
            dtype=self.config.dtype,
            disk_dir=sdir,
            box_block_size=self.config.box_block_size,
            box_top_blocks=self.config.box_top_blocks,
            top_tokens=self.config.top_tokens,
            k_per_query=self.config.k_per_query,
            expand_lo=self.config.expand_lo,
            expand_hi=self.config.expand_hi,
            max_l4_tokens=self.config.max_l4_tokens,
            max_cand_blocks=self.config.max_cand_blocks,
            refresh_interval=self.config.refresh_interval,
            box_scan_device=_effective_box_scan_device(self.config.device, self.config.box_scan_device),
            score_device=self.config.score_device,
            evict_box_page_cache=self.config.evict_box_page_cache,
            unlink_on_close=False,
            **tier_kwargs,
        )
        active = _ActiveSaveSession(
            spec=spec,
            session=sess,
            base_offset=max(0, int(spec.num_computed_tokens)),
        )
        self._active_save_sessions[spec.request_id] = active
        return active

    def _resolve_request_token_range(
        self,
        *,
        spec: RequestSaveSpec,
        spec_idx: int,
        save_specs: list[RequestSaveSpec],
        attn_metadata: Any,
        kwargs: dict[str, Any],
        total_len: int,
    ) -> Optional[tuple[int, int]]:
        """Resolve `[req_tok_start, req_tok_end)` within a batched `slot_mapping` or latent tensor.

        Worker-side `attn_metadata` (`request_token_ranges` and `query_start_loc` + `req_ids`)
        ALWAYS takes strict priority over scheduler-side metadata so worker batch reordering
        can never contaminate another request's KV slots.
        """
        resolved: Optional[tuple[int, int]] = None

        # 1. Worker-side explicit `request_token_ranges` in kwargs / attn_metadata
        rtr = _meta_get(attn_metadata, kwargs, "request_token_ranges")
        if rtr is not None:
            if isinstance(rtr, dict):
                if spec.request_id not in rtr:
                    raise KeyError(
                        f"request_id={spec.request_id!r} missing from request_token_ranges"
                    )
                s0, s1 = rtr[spec.request_id]
                resolved = (int(s0), int(s1))
            elif isinstance(rtr, (list, tuple)) and len(rtr) == len(save_specs):
                s0, s1 = rtr[spec_idx]
                resolved = (int(s0), int(s1))
            else:
                raise ValueError(
                    "request_token_ranges must be a dict[req_id, (start, end)] or sequence matching save_specs"
                )

        # 2. Worker-side vLLM `query_start_loc` (+ optional `request_ids` / `req_ids`)
        if resolved is None:
            qsl_raw = _meta_get(attn_metadata, kwargs, "query_start_loc")
            if qsl_raw is not None:
                qsl = _to_int_list(qsl_raw)
                req_ids_raw = _meta_get(attn_metadata, kwargs, "request_ids", "req_ids")
                if req_ids_raw is not None:
                    req_ids = [str(r) for r in req_ids_raw]
                    if spec.request_id not in req_ids:
                        raise KeyError(
                            f"request_id={spec.request_id!r} not found in attn_metadata req_ids={req_ids}"
                        )
                    bidx = req_ids.index(spec.request_id)
                elif len(qsl) == len(save_specs) + 1:
                    bidx = spec_idx
                else:
                    raise ValueError(
                        f"Cannot align query_start_loc (len={len(qsl)}) to {len(save_specs)} save_specs "
                        "without `request_ids` / `req_ids`."
                    )
                if bidx + 1 >= len(qsl):
                    raise ValueError(
                        f"Batch index {bidx} out of bounds for query_start_loc of length {len(qsl)}"
                    )
                resolved = (qsl[bidx], qsl[bidx + 1])

        # 3. Explicit `token_start` / `token_end` on RequestSaveSpec (never guessed from scheduler dict order)
        if resolved is None and spec.token_start is not None and spec.token_end is not None:
            resolved = (int(spec.token_start), int(spec.token_end))

        # 4. Worker-side `num_scheduled_tokens` (dict[req_id, int] or sequence) in kwargs / attn_metadata
        if resolved is None:
            nst_raw = _meta_get(attn_metadata, kwargs, "num_scheduled_tokens")
            if nst_raw is not None:
                req_ids_raw = _meta_get(attn_metadata, kwargs, "request_ids", "req_ids")
                if isinstance(nst_raw, dict):
                    order = (
                        [str(r) for r in req_ids_raw]
                        if req_ids_raw is not None
                        else [str(k) for k in nst_raw.keys()]
                    )
                    if spec.request_id not in order:
                        raise KeyError(
                            f"request_id={spec.request_id!r} not found in num_scheduled_tokens"
                        )
                    cursor = 0
                    for rid in order:
                        cnt = int(nst_raw[rid])
                        if rid == spec.request_id:
                            resolved = (cursor, cursor + cnt)
                            break
                        cursor += cnt
                else:
                    nst_list = _to_int_list(nst_raw)
                    if req_ids_raw is not None:
                        req_ids = [str(r) for r in req_ids_raw]
                        if spec.request_id not in req_ids:
                            raise KeyError(
                                f"request_id={spec.request_id!r} not found in req_ids={req_ids}"
                            )
                        bidx = req_ids.index(spec.request_id)
                    elif len(nst_list) == len(save_specs):
                        bidx = spec_idx
                    else:
                        raise ValueError(
                            f"Cannot align num_scheduled_tokens (len={len(nst_list)}) to "
                            f"{len(save_specs)} save_specs without `request_ids` / `req_ids`."
                        )
                    start = sum(nst_list[:bidx])
                    resolved = (start, start + nst_list[bidx])

        # 5. Single-request `spec.num_scheduled_tokens` sanity check (never guess offsets inside a mixed batch!)
        if resolved is None and len(save_specs) == 1 and spec.num_scheduled_tokens is not None:
            req_nst = int(spec.num_scheduled_tokens)
            if req_nst == total_len:
                resolved = (0, total_len)
            else:
                raise ValueError(
                    f"Single save_spec for request_id={spec.request_id!r} has "
                    f"num_scheduled_tokens={req_nst}, but batched input has length {total_len}; "
                    "worker-side `query_start_loc` + `req_ids` or `request_token_ranges` is required "
                    "to avoid cross-request KV contamination."
                )

        if resolved is not None:
            s0, s1 = resolved
            if s0 < 0 or s1 < s0 or s1 > total_len:
                raise ValueError(
                    f"Invalid token span [{s0}:{s1}) for request_id={spec.request_id!r} "
                    f"against batched length {total_len}"
                )
            return s0, s1

        if len(save_specs) > 1:
            raise ValueError(
                f"Multi-request batched save_kv_layer ({len(save_specs)} requests) requires "
                "per-request token span metadata (`request_token_ranges`, `query_start_loc`, "
                "`num_scheduled_tokens`, per-request `slot_mapping` dict, or "
                "`RequestSaveSpec.token_start`/`token_end`) to prevent cross-request KV contamination."
            )
        return None

    def _extract_latents_for_save(
        self,
        *,
        kv_layer: Any,
        attn_metadata: Any,
        spec: RequestSaveSpec,
        spec_idx: int,
        save_specs: list[RequestSaveSpec],
        kwargs: dict[str, Any],
        eff_computed: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor, bool]:
        d_c = self.config.kv_lora_rank
        d_pe = self.config.qk_rope_head_dim

        # Format D: explicit c_kv / k_pe kwargs
        if "c_kv" in kwargs and "k_pe" in kwargs:
            c_in, pe_in = kwargs["c_kv"], kwargs["k_pe"]
            _check_not_fp8_dtype(c_in.dtype)
            _check_not_fp8_dtype(pe_in.dtype)
            if eff_computed > 0:
                return c_in[:0], pe_in[:0], False
            tok_range = self._resolve_request_token_range(
                spec=spec,
                spec_idx=spec_idx,
                save_specs=save_specs,
                attn_metadata=attn_metadata,
                kwargs=kwargs,
                total_len=int(c_in.shape[0]),
            )
            if tok_range is not None:
                return c_in[tok_range[0] : tok_range[1]], pe_in[tok_range[0] : tok_range[1]], True
            return c_in, pe_in, True

        # Format A: (c_kv, k_pe) tuple
        if isinstance(kv_layer, (tuple, list)) and len(kv_layer) == 2:
            c_in, pe_in = kv_layer[0], kv_layer[1]
            _check_not_fp8_dtype(c_in.dtype)
            _check_not_fp8_dtype(pe_in.dtype)
            if eff_computed > 0:
                return c_in[:0], pe_in[:0], False
            tok_range = self._resolve_request_token_range(
                spec=spec,
                spec_idx=spec_idx,
                save_specs=save_specs,
                attn_metadata=attn_metadata,
                kwargs=kwargs,
                total_len=int(c_in.shape[0]),
            )
            if tok_range is not None:
                return c_in[tok_range[0] : tok_range[1]], pe_in[tok_range[0] : tok_range[1]], True
            return c_in, pe_in, True

        if not isinstance(kv_layer, torch.Tensor):
            raise TypeError(
                f"Unsupported kv_layer type {type(kv_layer)!r}; expected Tensor or (c_kv, k_pe) tuple"
            )
        _check_not_fp8_dtype(kv_layer.dtype)

        slot_mapping = _meta_get(attn_metadata, kwargs, "slot_mapping")
        block_ids = list(spec.block_ids)
        if not block_ids:
            raw_blks = _meta_get(attn_metadata, kwargs, "block_ids")
            if isinstance(raw_blks, dict):
                if spec.request_id in raw_blks:
                    block_ids = _extract_block_ids(raw_blks[spec.request_id])
            elif raw_blks is not None and len(save_specs) == 1:
                block_ids = _extract_block_ids(raw_blks)

        # Preserve per-request spec.num_tokens; only fall back to attn_metadata.num_tokens
        # when spec.num_tokens <= 0 AND len(save_specs) == 1.
        num_tokens = int(spec.num_tokens)
        if num_tokens <= 0 and len(save_specs) == 1:
            meta_nt = _meta_get(attn_metadata, kwargs, "num_tokens")
            if meta_nt is not None:
                num_tokens = int(meta_nt)
        elif len(save_specs) == 1 and kwargs.get("num_tokens") is not None:
            num_tokens = int(kwargs["num_tokens"])

        # Format B: 2D (L, d_c + d_pe)
        if kv_layer.ndim == 2:
            if kv_layer.shape[-1] != d_c + d_pe:
                raise ValueError(f"Expected last dim {d_c + d_pe}, got {kv_layer.shape[-1]}")
            if eff_computed > 0:
                return kv_layer.new_empty((0, d_c)), kv_layer.new_empty((0, d_pe)), False
            tok_range = self._resolve_request_token_range(
                spec=spec,
                spec_idx=spec_idx,
                save_specs=save_specs,
                attn_metadata=attn_metadata,
                kwargs=kwargs,
                total_len=int(kv_layer.shape[0]),
            )
            sliced = kv_layer[tok_range[0] : tok_range[1]] if tok_range is not None else kv_layer
            c_out, pe_out = torch.split(sliced, [d_c, d_pe], dim=-1)
            return c_out, pe_out, True

        # Format C: vLLM paged KV tensor (num_blocks, block_size, d_c + d_pe)
        if kv_layer.ndim == 4 and kv_layer.shape[2] == 1:
            kv_3d = kv_layer.squeeze(2)
        elif kv_layer.ndim == 3:
            kv_3d = kv_layer
        else:
            raise ValueError(f"Unsupported kv_layer tensor shape {tuple(kv_layer.shape)}")

        if kv_3d.shape[-1] != d_c + d_pe:
            raise ValueError(f"Expected last dim {d_c + d_pe}, got {kv_3d.shape[-1]}")

        def _get_cached_block_idx(blks: list[int], dev: torch.device) -> torch.Tensor:
            key = (spec.request_id, str(dev), tuple(blks))
            cached = self._step_block_idx_cache.get(key)
            if cached is None:
                cached = torch.tensor(blks, device=dev, dtype=torch.long)
                self._step_block_idx_cache[key] = cached
            return cached

        def _slice_slot_mapping() -> torch.Tensor:
            sm_key = (spec.request_id, id(slot_mapping), str(kv_3d.device))
            cached_entry = self._step_slot_map_cache.get(sm_key)
            if cached_entry is not None and cached_entry[0] is slot_mapping:
                return cached_entry[1]
            if isinstance(slot_mapping, dict):
                if spec.request_id not in slot_mapping:
                    raise KeyError(
                        f"request_id={spec.request_id!r} missing from per-request slot_mapping dict"
                    )
                sm_raw = slot_mapping[spec.request_id]
                if isinstance(sm_raw, torch.Tensor) and sm_raw.device.type == "cuda":
                    sm_loc = sm_raw.to(dtype=torch.long).reshape(-1)
                    res = sm_loc[sm_loc >= 0]
                else:
                    sm_np = (
                        sm_raw.detach().cpu().numpy().reshape(-1).astype(np.int64, copy=False)
                        if isinstance(sm_raw, torch.Tensor)
                        else np.asarray(sm_raw, dtype=np.int64).reshape(-1)
                    )
                    res = torch.from_numpy(np.ascontiguousarray(sm_np[sm_np >= 0])).to(
                        device=kv_3d.device, dtype=torch.long
                    )
            else:
                if isinstance(slot_mapping, torch.Tensor) and slot_mapping.device.type == "cuda":
                    sm_full = slot_mapping.to(dtype=torch.long).reshape(-1)
                    tok_range = self._resolve_request_token_range(
                        spec=spec,
                        spec_idx=spec_idx,
                        save_specs=save_specs,
                        attn_metadata=attn_metadata,
                        kwargs=kwargs,
                        total_len=int(sm_full.numel()),
                    )
                    sm_loc = sm_full[tok_range[0] : tok_range[1]] if tok_range is not None else sm_full
                    res = sm_loc[sm_loc >= 0]
                else:
                    sm_full_np = (
                        slot_mapping.detach().cpu().numpy().reshape(-1).astype(np.int64, copy=False)
                        if isinstance(slot_mapping, torch.Tensor)
                        else np.asarray(slot_mapping, dtype=np.int64).reshape(-1)
                    )
                    tok_range = self._resolve_request_token_range(
                        spec=spec,
                        spec_idx=spec_idx,
                        save_specs=save_specs,
                        attn_metadata=attn_metadata,
                        kwargs=kwargs,
                        total_len=int(sm_full_np.size),
                    )
                    # CRITICAL: slice [req_tok_start : req_tok_end] BEFORE filtering padding (-1) slots!
                    sm_loc_np = sm_full_np[tok_range[0] : tok_range[1]] if tok_range is not None else sm_full_np
                    res = torch.from_numpy(np.ascontiguousarray(sm_loc_np[sm_loc_np >= 0])).to(
                        device=kv_3d.device, dtype=torch.long
                    )
            self._step_slot_map_cache[sm_key] = (slot_mapping, res)
            return res

        # Partial GPU prefix hit: recover the full [0 .. num_computed + num_scheduled) prefix
        # from paged block_ids when available; otherwise NEVER shift tail tokens to pos 0!
        if eff_computed > 0:
            block_size = int(kv_3d.shape[1])
            full_len = 0
            if spec.num_scheduled_tokens is not None and int(spec.num_scheduled_tokens) > 0:
                full_len = eff_computed + int(spec.num_scheduled_tokens)
                if spec.token_ids:
                    full_len = min(full_len, len(spec.token_ids))
            elif slot_mapping is not None:
                sm_tail = _slice_slot_mapping()
                n_sched = int(sm_tail.numel())
                if n_sched > 0:
                    full_len = eff_computed + n_sched
            elif num_tokens > eff_computed:
                full_len = num_tokens

            if block_ids and full_len > eff_computed and len(block_ids) * block_size >= full_len:
                if spec.token_ids and full_len > len(spec.token_ids):
                    raise ValueError(
                        f"Full prefix length {full_len} exceeds len(spec.token_ids)={len(spec.token_ids)} "
                        f"for request_id={spec.request_id!r}"
                    )
                idx_t = _get_cached_block_idx(block_ids, kv_3d.device)
                gathered = kv_3d[idx_t].reshape(-1, d_c + d_pe)[:full_len]
                c_out, pe_out = torch.split(gathered, [d_c, d_pe], dim=-1)
                return c_out, pe_out, True

            return kv_3d.new_empty((0, d_c)), kv_3d.new_empty((0, d_pe)), False

        if slot_mapping is not None:
            sm = _slice_slot_mapping()
            flat = kv_3d.reshape(-1, d_c + d_pe)
            gathered = flat[sm]
            c_out, pe_out = torch.split(gathered, [d_c, d_pe], dim=-1)
            return c_out, pe_out, True

        if block_ids:
            idx_t = _get_cached_block_idx(block_ids, kv_3d.device)
            gathered = kv_3d[idx_t].reshape(-1, d_c + d_pe)
            if num_tokens > 0:
                gathered = gathered[:num_tokens]
            c_out, pe_out = torch.split(gathered, [d_c, d_pe], dim=-1)
            return c_out, pe_out, True

        if kv_3d.shape[0] == 1:
            seq = kv_3d[0]
            tok_range = self._resolve_request_token_range(
                spec=spec,
                spec_idx=spec_idx,
                save_specs=save_specs,
                attn_metadata=attn_metadata,
                kwargs=kwargs,
                total_len=int(seq.shape[0]),
            )
            sliced = seq[tok_range[0] : tok_range[1]] if tok_range is not None else seq
            c_out, pe_out = torch.split(sliced, [d_c, d_pe], dim=-1)
            return c_out, pe_out, True

        if len(save_specs) > 1:
            raise ValueError(
                "Multi-request save_kv_layer on paged KV tensor requires per-request `block_ids` "
                "or `slot_mapping` with token spans."
            )
        flat = kv_3d.reshape(-1, d_c + d_pe)
        if num_tokens > 0:
            flat = flat[:num_tokens]
        c_out, pe_out = torch.split(flat, [d_c, d_pe], dim=-1)
        return c_out, pe_out, True

    @torch.no_grad()
    def wait_for_save(self) -> dict[str, Any]:
        """Atomically persist all active NVMe save sessions, close FDs, and return telemetry."""
        t0 = time.perf_counter()
        if not self._active_save_sessions:
            return {
                "sessions_saved": 0,
                "nvme_bytes": 0,
                "host_bytes": self.host_bytes(),
                "pre_close_host_bytes": 0,
                "save_ms": 0.0,
                "sessions": {},
                "skipped_partial_saves": [],
            }

        total_nvme_bytes = 0
        total_pre_close_host_bytes = 0
        saved_details: dict[str, dict[str, Any]] = {}
        skipped_partial_saves: list[str] = []

        for req_id in list(self._active_save_sessions.keys()):
            active = self._active_save_sessions.pop(req_id)
            spec = active.spec
            sdir = Path(spec.session_dir)

            try:
                self._drain_active_save(active, raise_errors=True)
            except Exception:
                active.session.close()
                if sdir.exists():
                    shutil.rmtree(sdir, ignore_errors=True)
                raise

            if active.skipped_partial_prefix or active.base_offset > 0:
                active.session.close()
                if sdir.exists():
                    shutil.rmtree(sdir, ignore_errors=True)
                skipped_partial_saves.append(req_id)
                continue

            offsets = [int(layer.offset) for layer in active.session.layers]
            if not offsets or all(off == 0 for off in offsets):
                active.session.close()
                if sdir.exists():
                    shutil.rmtree(sdir, ignore_errors=True)
                continue

            if len(set(offsets)) != 1 or min(offsets) <= 0:
                active.session.close()
                if sdir.exists():
                    shutil.rmtree(sdir, ignore_errors=True)
                raise ValueError(
                    f"Incomplete multi-layer save for request_id={req_id!r}: "
                    f"layer token offsets disagree or contain empty layers ({offsets})"
                )

            written_tokens = offsets[0]
            if spec.token_ids and written_tokens > len(spec.token_ids):
                active.session.close()
                if sdir.exists():
                    shutil.rmtree(sdir, ignore_errors=True)
                raise ValueError(
                    f"Saved {written_tokens} tokens for request_id={req_id!r}, "
                    f"exceeding len(spec.token_ids)={len(spec.token_ids)}"
                )

            eff_hash = spec.prefix_hash
            if spec.token_ids and len(spec.token_ids) != written_tokens:
                eff_hash = compute_prefix_hash(
                    spec.token_ids[:written_tokens],
                    chunk_size=self.config.prefix_chunk_size,
                    model_id=self.config.model_id,
                    kv_dtype=self.config.kv_dtype_str,
                    tp_rank=self.config.tp_rank,
                    pp_rank=self.config.pp_rank,
                    kv_lora_rank=self.config.kv_lora_rank,
                    qk_rope_head_dim=self.config.qk_rope_head_dim,
                    num_layers=self.config.num_layers,
                    lora_id=spec.lora_id,
                    mm_hash=spec.mm_hash,
                )
            try:
                num_tokens, nvme_bytes, pre_host_bytes = _save_torch_mla_session_atomic(
                    active.session,
                    sdir,
                    prefix_hash=eff_hash,
                    session_id=spec.session_id,
                    request_id=req_id,
                    layer_name_to_idx=active.layer_name_to_idx,
                )
                # Close NVMe FDs cleanly while preserving .mla.blk/.mla.box on disk!
                active.session.close()
            except Exception:
                active.session.close()
                if sdir.exists():
                    shutil.rmtree(sdir, ignore_errors=True)
                raise

            entry = self.registry.register_session(
                eff_hash,
                sdir,
                num_tokens=num_tokens,
                num_layers=len(active.session.layers),
                session_id=spec.session_id,
                kv_lora_rank=self.config.kv_lora_rank,
                qk_rope_head_dim=self.config.qk_rope_head_dim,
                box_block_size=self.config.box_block_size,
                sink=self.config.sink,
                hot_window=self.config.hot_window,
                nvme_bytes=nvme_bytes,
                model_id=self.config.model_id,
                kv_dtype=self.config.kv_dtype_str,
                tp_rank=self.config.tp_rank,
                pp_rank=self.config.pp_rank,
                lora_id=spec.lora_id,
                mm_hash=spec.mm_hash,
                metadata={"request_id": req_id},
            )
            total_nvme_bytes += nvme_bytes
            total_pre_close_host_bytes += pre_host_bytes
            saved_details[req_id] = {
                "prefix_hash": entry.prefix_hash,
                "session_id": entry.session_id,
                "session_dir": entry.session_dir,
                "num_tokens": entry.num_tokens,
                "nvme_bytes": nvme_bytes,
                "pre_close_host_bytes": pre_host_bytes,
            }

        self._step_block_idx_cache.clear()
        self._step_slot_map_cache.clear()
        save_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "sessions_saved": len(saved_details),
            "nvme_bytes": total_nvme_bytes,
            "host_bytes": self.host_bytes(),
            "pre_close_host_bytes": total_pre_close_host_bytes,
            "save_ms": save_ms,
            "sessions": saved_details,
            "skipped_partial_saves": skipped_partial_saves,
        }
