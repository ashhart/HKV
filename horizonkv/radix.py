"""Chained-key Radix Cold-Tier Archive for TensorFold & Multi-Session Prefix Sharing (Issue #28).

Implements the exact four TensorFold-side design points agreed in Issue #28:
  1. Shared-layer boundary: decoupled from any single model family so TensorFold's shared
     prompt-pages layer (`core/kv_prompts.zig`, `native/prompt_pages.zig`) or Flash Next's
     store can plug in without per-model rewrites.
  2. Per-family page geometry: `page_tokens` is configured at open time (1 HKV block = 1 pool
     page, never hardcoded to 16; optional QSA multiple-of-4 alignment check).
  3. Cut-point recurrent snapshots: nodes may omit recurrent state; `find_nearest_recurrent_ancestor()`
     walks parent pointers to return the nearest ancestor carrying a snapshot plus the exact
     gap node list and token count to re-prefill.
  4. O(page) chained SHA-256 keys:
       root_key = sha256("hkv-radix-v1\\0" || le32(1) || le32(page_tokens)
                         || model_fingerprint_32b || layer_schema_hash_32b)
       key(node) = sha256("hkv-radix-node-v1\\0" || key(parent) || le32(n_tokens)
                          || page_token_ids_le32[0..n_tokens])
     Uses native Zig (`horizonkv/_native/hkv_radix.zig`) when loaded and falls back to
     bit-exact Python/NumPy otherwise.

Also supports:
  - Per-node shared `.xq` INT8 certified screening (`132 B/key` at `Di=128`, matching PR #26),
    accelerated by Zig SIMD `hkv_radix_score_xq_bounds`.
  - Single-watermark LRU disk eviction (`evict_lru`) with active reader pins and parent-child
    refcount safety (a parent prefix is never evicted while any child node or live pin exists).
  - Atomic crash-safe persistence (`tmp + fsync + os.replace`), cross-process lock discipline
    (POSIX `flock` / Windows `msvcrt` byte-0 seek with backoff), and optional AES-256-GCM AEAD.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import shutil
import struct
import sys
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence, Union

import numpy as np

from horizonkv._gen_gc import SessionGenerationPin, _is_generation_pinned
from horizonkv.handoff import (
    compute_layer_schema_hash,
    model_fingerprint_bytes32,
    normalize_model_fingerprint,
)
from horizonkv.native import (
    native_radix_chain_key,
    native_radix_chain_pages,
    native_radix_encode_header,
    native_radix_root_key,
    native_radix_score_xq_bounds,
    native_radix_verify_record,
)

RADIX_FORMAT_VERSION = 1
NODE_MAGIC = b"HKVR"
NODE_HEADER_BYTES = 160
_HEADER_STRUCT = struct.Struct("<4sIIIIIQQQQQ32s32s32s")
assert _HEADER_STRUCT.size == NODE_HEADER_BYTES

# Windows: os.write/os.read default to text mode and translate 0x0a <-> 0x0d 0x0a,
# which corrupts binary records. Same guard as torch_mla._O_BIN / gqa_cache "wb".
_O_BIN = getattr(os, "O_BINARY", 0)

FLAG_HAS_INDEX = 1 << 0
FLAG_HAS_RECURRENT = 1 << 1
FLAG_ENCRYPTED = 1 << 2

_ROOT_DOMAIN = b"hkv-radix-v1\x00"
_NODE_DOMAIN = b"hkv-radix-node-v1\x00"
_FP16_MIN_POS = np.float64(np.finfo(np.float16).tiny)

_IS_WINDOWS = sys.platform == "win32"
if _IS_WINDOWS:
    import msvcrt
else:
    import fcntl


# ---------------------------------------------------------------------------
# Chained Key Primitives (Native Zig + Bit-Exact Python Fallback)
# ---------------------------------------------------------------------------


def _as_key32(key: Union[bytes, bytearray, str], label: str = "key") -> bytes:
    if isinstance(key, str):
        s = key.strip().lower()
        if s.startswith("sha256:"):
            s = s[7:].strip()
        if len(s) != 64:
            raise ValueError(f"Invalid hex {label} (expected 64 hex chars): {key!r}")
        try:
            return bytes.fromhex(s)
        except ValueError as exc:
            raise ValueError(f"Invalid hex {label}: {key!r}") from exc
    if isinstance(key, (bytes, bytearray)):
        if len(key) != 32:
            raise ValueError(f"Invalid binary {label} length {len(key)} (expected 32 bytes)")
        return bytes(key)
    raise TypeError(f"Unsupported {label} type: {type(key).__name__}")


def radix_root_key(
    *,
    page_tokens: int,
    model_fingerprint: Union[str, Mapping[str, Any], bytes, bytearray, Any],
    layer_schema: Union[Mapping[str, Any], bytes, bytearray, str],
    format_version: int = RADIX_FORMAT_VERSION,
) -> bytes:
    """Compute the 32-byte deterministic root key for a `(model, schema, page_tokens)` tuple."""
    pt = int(page_tokens)
    fv = int(format_version)
    if pt <= 0:
        raise ValueError(f"page_tokens must be >= 1, got {pt}")
    if fv <= 0:
        raise ValueError(f"format_version must be >= 1, got {fv}")
    mfp32 = model_fingerprint_bytes32(model_fingerprint)
    if isinstance(layer_schema, Mapping):
        shp32 = bytes.fromhex(compute_layer_schema_hash(layer_schema))
    else:
        shp32 = _as_key32(layer_schema, "layer_schema_hash")

    native_out = native_radix_root_key(fv, pt, mfp32, shp32)
    if native_out is not None:
        return native_out

    h = hashlib.sha256()
    h.update(_ROOT_DOMAIN)
    h.update(struct.pack("<II", fv, pt))
    h.update(mfp32)
    h.update(shp32)
    return h.digest()


def radix_chain_key(
    parent_key: Union[bytes, bytearray, str],
    page_token_ids: Sequence[int] | np.ndarray,
) -> bytes:
    """Compute the 32-byte O(page) chained radix key from `parent_key` and one page of token IDs."""
    parent32 = _as_key32(parent_key, "parent_key")
    raw_arr = np.asarray(page_token_ids)
    if raw_arr.ndim != 1 or raw_arr.size == 0:
        raise ValueError("page_token_ids must be a non-empty 1-D sequence of non-negative uint32 token IDs.")
    if np.issubdtype(raw_arr.dtype, np.signedinteger):
        if int(raw_arr.min()) < 0:
            raise ValueError("page_token_ids must contain non-negative token IDs.")
    tids = np.ascontiguousarray(raw_arr, dtype=np.uint32)
    native_out = native_radix_chain_key(parent32, tids)
    if native_out is not None:
        return native_out

    h = hashlib.sha256()
    h.update(_NODE_DOMAIN)
    h.update(parent32)
    h.update(struct.pack("<I", int(tids.size)))
    h.update(tids.astype("<u4", copy=False).tobytes())
    return h.digest()


def radix_chain_pages(
    root_key: Union[bytes, bytearray, str],
    token_ids: Sequence[int] | np.ndarray,
    page_tokens: int,
) -> list[bytes]:
    """Chain an entire token sequence into per-page 32-byte radix keys in one O(T) pass."""
    root32 = _as_key32(root_key, "root_key")
    pt = int(page_tokens)
    if pt <= 0:
        raise ValueError(f"page_tokens must be >= 1, got {pt}")
    raw_arr = np.asarray(token_ids)
    if raw_arr.ndim != 1:
        raise ValueError(f"token_ids must be 1-D, got shape {raw_arr.shape}")
    if raw_arr.size == 0:
        return []
    if np.issubdtype(raw_arr.dtype, np.signedinteger) and int(raw_arr.min()) < 0:
        raise ValueError("token_ids must contain non-negative token IDs.")
    tids = np.ascontiguousarray(raw_arr, dtype=np.uint32)

    native_out = native_radix_chain_pages(root32, tids, pt)
    if native_out is not None:
        return native_out

    out: list[bytes] = []
    cur = root32
    for lo in range(0, int(tids.size), pt):
        hi = min(lo + pt, int(tids.size))
        cur = radix_chain_key(cur, tids[lo:hi])
        out.append(cur)
    return out


# ---------------------------------------------------------------------------
# Binary `.hkvnode` Record Framing (Native Zig + Bit-Exact Python Fallback)
# ---------------------------------------------------------------------------


def encode_radix_node_record(
    *,
    page_tokens: int,
    n_tokens: int,
    flags: int,
    depth_pages: int,
    prefix_tokens: int,
    node_key: bytes,
    parent_key: bytes,
    kv_payload: bytes,
    index_payload: bytes = b"",
    recurrent_payload: bytes = b"",
) -> bytes:
    """Encode an immutable `.hkvnode` binary record (`160B header || kv || index || recurrent`)."""
    nk32 = _as_key32(node_key, "node_key")
    pk32 = _as_key32(parent_key, "parent_key")
    payload = kv_payload + index_payload + recurrent_payload

    hdr = native_radix_encode_header(
        format_version=RADIX_FORMAT_VERSION,
        page_tokens=int(page_tokens),
        n_tokens=int(n_tokens),
        flags=int(flags),
        depth_pages=int(depth_pages),
        prefix_tokens=int(prefix_tokens),
        kv_bytes=len(kv_payload),
        index_bytes=len(index_payload),
        recurrent_bytes=len(recurrent_payload),
        node_key32=nk32,
        parent_key32=pk32,
        payload=payload,
    )
    if hdr is None:
        if page_tokens <= 0 or n_tokens <= 0 or n_tokens > page_tokens or depth_pages <= 0:
            raise ValueError(
                f"Invalid radix node header params: page_tokens={page_tokens}, "
                f"n_tokens={n_tokens}, depth_pages={depth_pages}"
            )
        payload_sha = hashlib.sha256(payload).digest()
        hdr = _HEADER_STRUCT.pack(
            NODE_MAGIC,
            RADIX_FORMAT_VERSION,
            int(page_tokens),
            int(n_tokens),
            int(flags),
            int(depth_pages),
            int(prefix_tokens),
            len(kv_payload),
            len(index_payload),
            len(recurrent_payload),
            0,
            nk32,
            pk32,
            payload_sha,
        )
    return hdr + payload


def decode_and_verify_radix_node_record(
    record: bytes | bytearray | memoryview,
    *,
    expected_node_key: Optional[Union[bytes, str]] = None,
) -> tuple[dict[str, Any], bytes, bytes, bytes]:
    """Verify magic, version, bounds, node_key, and SHA-256; return `(header, kv, index, recurrent)`."""
    exp32 = _as_key32(expected_node_key, "expected_node_key") if expected_node_key is not None else None
    mv = memoryview(record)

    native_res = native_radix_verify_record(mv, exp32)
    if native_res is not None:
        rc, hdr = native_res
        if rc != 0:
            err_names = {
                -2: "record too short",
                -3: "bad magic (expected HKVR)",
                -4: "unsupported format_version",
                -5: "malformed header fields",
                -6: "node_key mismatch",
                -7: "record length mismatch",
                -8: "payload SHA-256 checksum mismatch",
            }
            raise ValueError(f"Corrupt .hkvnode record: {err_names.get(rc, f'error {rc}')}")
    else:
        if len(mv) < NODE_HEADER_BYTES:
            raise ValueError("Corrupt .hkvnode record: record too short")
        (
            magic,
            fmt_ver,
            page_tokens,
            n_tokens,
            flags,
            depth_pages,
            prefix_tokens,
            kv_bytes,
            index_bytes,
            recurrent_bytes,
            reserved,
            nk32,
            pk32,
            payload_sha,
        ) = _HEADER_STRUCT.unpack_from(mv, 0)
        if magic != NODE_MAGIC:
            raise ValueError("Corrupt .hkvnode record: bad magic (expected HKVR)")
        if fmt_ver != RADIX_FORMAT_VERSION:
            raise ValueError(f"Corrupt .hkvnode record: unsupported format_version={fmt_ver}")
        if reserved != 0 or page_tokens == 0 or n_tokens == 0 or n_tokens > page_tokens or depth_pages == 0:
            raise ValueError("Corrupt .hkvnode record: malformed header fields")
        if exp32 is not None and not hmac.compare_digest(nk32, exp32):
            raise ValueError("Corrupt .hkvnode record: node_key mismatch")
        if NODE_HEADER_BYTES + kv_bytes + index_bytes + recurrent_bytes != len(mv):
            raise ValueError("Corrupt .hkvnode record: record length mismatch")
        actual_sha = hashlib.sha256(mv[NODE_HEADER_BYTES:]).digest()
        if not hmac.compare_digest(payload_sha, actual_sha):
            raise ValueError("Corrupt .hkvnode record: payload SHA-256 checksum mismatch")
        hdr = {
            "page_tokens": int(page_tokens),
            "n_tokens": int(n_tokens),
            "flags": int(flags),
            "depth_pages": int(depth_pages),
            "prefix_tokens": int(prefix_tokens),
            "kv_bytes": int(kv_bytes),
            "index_bytes": int(index_bytes),
            "recurrent_bytes": int(recurrent_bytes),
            "node_key": nk32,
            "parent_key": pk32,
        }

    off = NODE_HEADER_BYTES
    kv_end = off + hdr["kv_bytes"]
    idx_end = kv_end + hdr["index_bytes"]
    rec_end = idx_end + hdr["recurrent_bytes"]
    return hdr, bytes(mv[off:kv_end]), bytes(mv[kv_end:idx_end]), bytes(mv[idx_end:rec_end])


# ---------------------------------------------------------------------------
# Per-Node Packed INT8 `.xq` Exact-Select Helpers (132 B/key at Di=128)
# ---------------------------------------------------------------------------


def _fp16_scale_ceil(amax: np.ndarray) -> np.ndarray:
    amax_f64 = np.asarray(amax, dtype=np.float64)
    raw = np.maximum(amax_f64 / 127.0, _FP16_MIN_POS).astype(np.float16)
    for _ in range(4):
        under = (raw.astype(np.float64) * 127.0) < amax_f64
        if not np.any(under):
            break
        raw = np.where(under, np.nextafter(raw, np.float16(np.inf)), raw)
    return raw


def _fp16_ceil(x: np.ndarray) -> np.ndarray:
    x64 = np.asarray(x, dtype=np.float64)
    h = x64.astype(np.float16)
    return np.where(h.astype(np.float64) < x64, np.nextafter(h, np.float16(np.inf)), h)


def pack_xq_int8_index(keys_f16: np.ndarray) -> bytes:
    """Pack `(N, Di)` fp16 QSA indexer keys into contiguous `Di + 4` byte `.xq` records (`132 B/key` at Di=128)."""
    k_arr = np.asarray(keys_f16, dtype=np.float16)
    if k_arr.ndim != 2 or k_arr.shape[1] <= 0:
        raise ValueError(f"Expected 2-D (N, Di) keys array, got shape {k_arr.shape}")
    n, di = int(k_arr.shape[0]), int(k_arr.shape[1])
    if n == 0:
        return b""
    k64 = k_arr.astype(np.float64)
    scale = _fp16_scale_ceil(np.abs(k64).max(axis=-1))
    s64 = scale.astype(np.float64)[:, None]
    codes = np.clip(np.rint(k64 / s64), -127.0, 127.0).astype(np.int8)
    rho = _fp16_ceil(np.linalg.norm(k64 - codes.astype(np.float64) * s64, axis=-1))

    out = np.empty((n, di + 4), dtype=np.uint8)
    out[:, :di] = codes.view(np.uint8)
    out[:, di : di + 2] = scale.astype("<f2", copy=False).view(np.uint8).reshape(n, 2)
    out[:, di + 2 : di + 4] = rho.astype("<f2", copy=False).view(np.uint8).reshape(n, 2)
    return out.tobytes()


def score_xq_bounds(
    q_f: np.ndarray,
    raw_xq: bytes | bytearray | memoryview | np.ndarray,
    di: int,
    inv_sq: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Certified `[lo, hi]` bounds around `sum_h relu(q_h . k) * inv_sq` over packed `.xq` bytes."""
    stride = int(di) + 4
    raw_bytes = raw_xq.tobytes() if isinstance(raw_xq, np.ndarray) else bytes(raw_xq)
    if len(raw_bytes) == 0:
        return np.empty((0,), dtype=np.float64), np.empty((0,), dtype=np.float64)
    if len(raw_bytes) % stride != 0:
        raise ValueError(f"Packed .xq length {len(raw_bytes)} is not divisible by stride {stride} (Di={di})")
    n_keys = len(raw_bytes) // stride
    qf32 = np.ascontiguousarray(q_f, dtype=np.float32)
    if qf32.ndim != 2 or int(qf32.shape[1]) != int(di):
        raise ValueError(f"q_f shape {qf32.shape} incompatible with Di={di}")

    native_res = native_radix_score_xq_bounds(qf32, raw_bytes, int(di), n_keys, float(inv_sq), stride)
    if native_res is not None:
        return native_res

    arr = np.frombuffer(raw_bytes, dtype=np.uint8).reshape(n_keys, stride)
    codes = arr[:, :di].view(np.int8)
    scale = np.ascontiguousarray(arr[:, di : di + 2]).view("<f2").reshape(n_keys)
    rho = np.ascontiguousarray(arr[:, di + 2 : di + 4]).view("<f2").reshape(n_keys)

    q64 = qf32.astype(np.float64)
    c_d = float((di + 4) * (2.0 ** -22))
    q_l2 = np.linalg.norm(q64, axis=-1)[:, None]
    cf = codes.astype(np.float32)
    s64 = scale.astype(np.float64)
    r64 = rho.astype(np.float64)
    a = (qf32 @ cf.T).astype(np.float64) * s64[None, :]
    kt_l2 = np.linalg.norm(cf, axis=-1).astype(np.float64) * s64
    e = q_l2 * (r64 + c_d * (kt_l2 + r64))[None, :]
    lo = np.maximum(a - e, 0.0).sum(axis=0) * float(inv_sq) * (1.0 - 2.0 ** -18)
    hi = np.maximum(a + e, 0.0).sum(axis=0) * float(inv_sq) * (1.0 + 2.0 ** -18)
    return lo, hi


# ---------------------------------------------------------------------------
# File Locking & Atomic Write Helpers (POSIX + Windows)
# ---------------------------------------------------------------------------


class _FileLock:
    """Cross-process exclusive file lock (POSIX flock / Windows msvcrt byte-0 seek + backoff)."""

    def __init__(self, path: Path, timeout_s: float = 30.0) -> None:
        self._path = path
        self._timeout_s = float(timeout_s)
        self._fd: int = -1

    def __enter__(self) -> "_FileLock":
        self._path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(str(self._path), os.O_CREAT | os.O_RDWR | _O_BIN, 0o600)
        deadline = time.monotonic() + self._timeout_s
        backoff = 0.002
        try:
            while True:
                try:
                    if _IS_WINDOWS:
                        if os.fstat(fd).st_size == 0:
                            os.lseek(fd, 0, os.SEEK_SET)
                            os.write(fd, b"0")
                        os.lseek(fd, 0, os.SEEK_SET)
                        msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
                    else:
                        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    self._fd = fd
                    return self
                except OSError:
                    if time.monotonic() >= deadline:
                        raise TimeoutError(f"Timed out acquiring radix registry lock {self._path}")
                    time.sleep(backoff)
                    backoff = min(backoff * 1.5, 0.05)
        except Exception:
            os.close(fd)
            raise

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self._fd >= 0:
            try:
                if _IS_WINDOWS:
                    os.lseek(self._fd, 0, os.SEEK_SET)
                    msvcrt.locking(self._fd, msvcrt.LK_UNLCK, 1)
                else:
                    fcntl.flock(self._fd, fcntl.LOCK_UN)
            except OSError:
                pass
            try:
                os.close(self._fd)
            except OSError:
                pass
            self._fd = -1


def _atomic_write_bytes(dst: Path, data: bytes) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.name}.tmp_{os.getpid()}_{uuid.uuid4().hex[:8]}")
    # O_BINARY is required on Windows: without it os.write runs in text mode and
    # translates every 0x0a byte to 0x0d 0x0a, silently growing binary records
    # (encrypted .hkvnode payloads contain 0x0a bytes at random, corrupting the
    # record-length check on the next read). Same guard as gqa_cache's "wb" path
    # and torch_mla._O_BIN.
    fd = os.open(str(tmp), os.O_CREAT | os.O_WRONLY | os.O_TRUNC | _O_BIN, 0o600)
    try:
        mv = memoryview(data)
        off = 0
        while off < len(mv):
            nw = os.write(fd, mv[off:])
            if nw <= 0:
                raise OSError(f"Short write to {tmp}")
            off += nw
        os.fsync(fd)
    except Exception:
        os.close(fd)
        tmp.unlink(missing_ok=True)
        raise
    os.close(fd)
    os.replace(str(tmp), str(dst))


# ---------------------------------------------------------------------------
# RadixColdStore: Persistent Content-Addressed Prefix Cold Tier
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RadixNodeRecord:
    node_key: str
    parent_key: str
    page_tokens: int
    n_tokens: int
    depth_pages: int
    prefix_tokens: int
    kv_bytes: bytes
    index_bytes: bytes
    recurrent_bytes: bytes
    has_index: bool
    has_recurrent_snapshot: bool


@dataclass(frozen=True)
class RecurrentResumePlan:
    """Result of walking ancestors from `target_node_key` to find the nearest cut-point snapshot."""

    target_node_key: str
    snapshot_node_key: Optional[str]
    snapshot_bytes: Optional[bytes]
    gap_node_keys: tuple[str, ...]
    gap_tokens: int
    snapshot_prefix_tokens: int
    target_prefix_tokens: int


class RadixNodePin:
    """Active in-process & cross-process reader pin preventing `evict_lru()` from reclaiming a node or any ancestor."""

    def __init__(self, store: "RadixColdStore", node_key_hex: str, gen_pin: SessionGenerationPin) -> None:
        self._store = store
        self.node_key = node_key_hex
        self._gen_pin: Optional[SessionGenerationPin] = gen_pin
        self._released = False

    def release(self) -> None:
        if not self._released:
            self._released = True
            gp = self._gen_pin
            self._gen_pin = None
            if gp is not None:
                gp.release()
            self._store._unpin_node(self.node_key)

    def __enter__(self) -> "RadixNodePin":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.release()

    def __del__(self) -> None:
        try:
            self.release()
        except Exception:
            pass


class RadixColdStore:
    """Content-addressed, crash-safe cold KV archive keyed by O(page) chained SHA-256 radix keys."""

    def __init__(
        self,
        archive_root: Union[str, Path],
        *,
        page_tokens: int,
        model_fingerprint: Union[str, Mapping[str, Any], bytes, bytearray, Any],
        layer_schema: Mapping[str, Any],
        require_qsa_alignment: bool = False,
        encryption_key: Optional[bytes | bytearray | memoryview | str] = None,
        require_encryption: bool = False,
    ) -> None:
        self.root = Path(archive_root)
        self.page_tokens = int(page_tokens)
        if self.page_tokens <= 0:
            raise ValueError(f"page_tokens must be >= 1, got {self.page_tokens}")
        if require_qsa_alignment and (self.page_tokens % 4 != 0):
            raise ValueError(
                f"QSA-aligned radix stores require page_tokens to be a multiple of 4, got {self.page_tokens}"
            )
        if isinstance(model_fingerprint, (bytes, bytearray)):
            self.model_fingerprint = {"sha256": model_fingerprint_bytes32(model_fingerprint).hex()}
        else:
            self.model_fingerprint = normalize_model_fingerprint(model_fingerprint)
        self.layer_schema = dict(layer_schema)
        self.layer_schema_hash = compute_layer_schema_hash(self.layer_schema)
        self.root_key_bytes = radix_root_key(
            page_tokens=self.page_tokens,
            model_fingerprint=self.model_fingerprint,
            layer_schema=self.layer_schema,
            format_version=RADIX_FORMAT_VERSION,
        )
        self.root_key = self.root_key_bytes.hex()

        self._lock = threading.RLock()
        self._lock_path = self.root / "registry.lock"
        self._registry_path = self.root / "registry.json"
        self._nodes_dir = self.root / "nodes"
        self._direct_pins: dict[str, int] = {}
        self._index_ram_cache: dict[str, bytes] = {}
        self._cipher: Optional[Any] = None
        self._closed = False

        self.root.mkdir(parents=True, exist_ok=True)
        self._nodes_dir.mkdir(parents=True, exist_ok=True)

        with self._lock, _FileLock(self._lock_path):
            self._init_or_load_registry(
                encryption_key=encryption_key,
                require_encryption=require_encryption,
            )

    def _init_or_load_registry(
        self,
        *,
        encryption_key: Optional[bytes | bytearray | memoryview | str],
        require_encryption: bool,
    ) -> None:
        if self._registry_path.is_file():
            reg = json.loads(self._registry_path.read_text(encoding="utf-8"))
            fv = reg.get("format_version")
            if type(fv) is not int or fv != RADIX_FORMAT_VERSION:
                raise ValueError(
                    f"Refusing to open radix store in {self.root}: unsupported format_version={fv!r}."
                )
            enc_meta = reg.get("encryption")
            if enc_meta is not None:
                from horizonkv.crypto import L4IntegrityError, L4SessionCipher

                if encryption_key is None:
                    raise L4IntegrityError(
                        f"RadixColdStore in {self.root} is AES-256-GCM encrypted; supply encryption_key."
                    )
                self._cipher = L4SessionCipher.from_metadata(enc_meta, encryption_key)
            elif encryption_key is not None or require_encryption:
                from horizonkv.crypto import L4IntegrityError

                raise L4IntegrityError(
                    f"RadixColdStore in {self.root} is unencrypted; refusing downgrade."
                )
            self._registry: dict[str, Any] = reg
            self._registry.setdefault("roots", {})
            self._registry.setdefault("nodes", {})
        else:
            if encryption_key is not None:
                from horizonkv.crypto import L4SessionCipher

                self._cipher = L4SessionCipher(master_key=encryption_key, ephemeral=False)
            elif require_encryption:
                from horizonkv.crypto import L4IntegrityError

                raise L4IntegrityError(
                    "require_encryption=True requires an explicit persistent encryption_key."
                )
            self._registry = {
                "format_version": RADIX_FORMAT_VERSION,
                "roots": {},
                "nodes": {},
            }
            if self._cipher is not None:
                self._registry["encryption"] = self._cipher.make_metadata()

        # Register/verify this (model, schema, page_tokens) root entry without clobbering other roots
        roots = self._registry["roots"]
        if self.root_key not in roots:
            roots[self.root_key] = {
                "page_tokens": self.page_tokens,
                "model_hash": self.model_fingerprint["sha256"],
                "layer_schema_hash": self.layer_schema_hash,
                "created_at": time.time(),
            }
            self._save_registry_locked()
        else:
            existing = roots[self.root_key]
            if int(existing["page_tokens"]) != self.page_tokens:
                raise ValueError(
                    f"Radix root {self.root_key[:12]} page_tokens mismatch: "
                    f"stored={existing['page_tokens']} != requested={self.page_tokens}"
                )

    def _reload_registry_locked(self) -> None:
        if self._registry_path.is_file():
            reg = json.loads(self._registry_path.read_text(encoding="utf-8"))
            if type(reg.get("format_version")) is not int or reg["format_version"] != RADIX_FORMAT_VERSION:
                raise ValueError(f"Unsupported radix registry format_version in {self.root}")
            self._registry = reg
            self._registry.setdefault("roots", {})
            self._registry.setdefault("nodes", {})

    def _save_registry_locked(self) -> None:
        _atomic_write_bytes(
            self._registry_path,
            json.dumps(self._registry, indent=2, sort_keys=True).encode("utf-8"),
        )

    def _node_path(self, node_key_hex: str) -> Path:
        k = _as_key32(node_key_hex, "node_key").hex()
        return self._nodes_dir / k[:2] / k / "node.hkvnode"

    def chain_key(
        self,
        parent_key: Union[bytes, str],
        page_token_ids: Sequence[int] | np.ndarray,
    ) -> str:
        """Compute hex chained key for one page under `parent_key`."""
        return radix_chain_key(parent_key, page_token_ids).hex()

    def chain_pages(self, token_ids: Sequence[int] | np.ndarray) -> list[str]:
        """Compute hex chained keys for every page in `token_ids` under this store's `root_key`."""
        return [k.hex() for k in radix_chain_pages(self.root_key_bytes, token_ids, self.page_tokens)]

    def has_node(self, node_key: Union[bytes, str]) -> bool:
        k_hex = _as_key32(node_key, "node_key").hex()
        with self._lock, _FileLock(self._lock_path):
            self._reload_registry_locked()
            entry = self._registry["nodes"].get(k_hex)
            if not entry or entry.get("root_key") != self.root_key:
                return False
            return self._node_path(k_hex).is_file()

    def put_node(
        self,
        parent_key: Union[bytes, str],
        page_token_ids: Sequence[int] | np.ndarray,
        kv_bytes: bytes,
        *,
        index_bytes: Optional[bytes] = None,
        recurrent_bytes: Optional[bytes] = None,
    ) -> str:
        """Persist one immutable radix page node keyed by `chain_key(parent_key, page_token_ids)`."""
        if self._closed:
            raise RuntimeError("RadixColdStore is closed.")
        pk32 = _as_key32(parent_key, "parent_key")
        pk_hex = pk32.hex()
        raw_tids = np.asarray(page_token_ids)
        if raw_tids.ndim != 1 or raw_tids.size == 0 or int(raw_tids.size) > self.page_tokens:
            raise ValueError(
                f"Page token count {int(raw_tids.size)} out of valid range [1, {self.page_tokens}]."
            )
        if np.issubdtype(raw_tids.dtype, np.signedinteger) and int(raw_tids.min()) < 0:
            raise ValueError("page_token_ids must contain non-negative token IDs.")
        tids = np.ascontiguousarray(raw_tids, dtype=np.uint32)
        nk32 = radix_chain_key(pk32, tids)
        nk_hex = nk32.hex()
        n_tokens = int(tids.size)
        kv_raw = bytes(kv_bytes)
        idx_raw = b"" if index_bytes is None else bytes(index_bytes)
        rec_raw = b"" if recurrent_bytes is None else bytes(recurrent_bytes)

        with self._lock, _FileLock(self._lock_path):
            self._reload_registry_locked()
            nodes = self._registry["nodes"]
            if pk_hex == self.root_key:
                depth_pages = 1
                prefix_tokens = n_tokens
            else:
                parent_entry = nodes.get(pk_hex)
                if parent_entry is None or parent_entry.get("root_key") != self.root_key:
                    raise KeyError(
                        f"Parent radix node {pk_hex[:12]} not found under root {self.root_key[:12]}."
                    )
                depth_pages = int(parent_entry["depth_pages"]) + 1
                prefix_tokens = int(parent_entry["prefix_tokens"]) + n_tokens

            # Monotonic upgrade if node already exists (never drop existing index or recurrent cut-point)
            existing_entry = nodes.get(nk_hex)
            npath = self._node_path(nk_hex)
            if existing_entry is not None and npath.is_file():
                if existing_entry.get("root_key") != self.root_key:
                    raise ValueError(f"Radix node collision across different roots: {nk_hex}")
                if (idx_raw and not existing_entry.get("has_index")) or (
                    rec_raw and not existing_entry.get("has_recurrent_snapshot")
                ):
                    prev = self._read_node_locked(nk_hex)
                    if not idx_raw and prev.index_bytes:
                        idx_raw = prev.index_bytes
                    if not rec_raw and prev.recurrent_bytes:
                        rec_raw = prev.recurrent_bytes
                else:
                    existing_entry["last_access"] = time.time()
                    self._save_registry_locked()
                    return nk_hex

            flags = 0
            if idx_raw:
                flags |= FLAG_HAS_INDEX
            if rec_raw:
                flags |= FLAG_HAS_RECURRENT

            if self._cipher is not None:
                flags |= FLAG_ENCRYPTED
                inner_hdr = struct.pack("<QQQ", len(kv_raw), len(idx_raw), len(rec_raw))
                ct = self._cipher.encrypt_blob(
                    "radix_node",
                    inner_hdr + kv_raw + idx_raw + rec_raw,
                    context=nk32,
                )
                rec_bytes = encode_radix_node_record(
                    page_tokens=self.page_tokens,
                    n_tokens=n_tokens,
                    flags=flags,
                    depth_pages=depth_pages,
                    prefix_tokens=prefix_tokens,
                    node_key=nk32,
                    parent_key=pk32,
                    kv_payload=ct,
                    index_payload=b"",
                    recurrent_payload=b"",
                )
            else:
                rec_bytes = encode_radix_node_record(
                    page_tokens=self.page_tokens,
                    n_tokens=n_tokens,
                    flags=flags,
                    depth_pages=depth_pages,
                    prefix_tokens=prefix_tokens,
                    node_key=nk32,
                    parent_key=pk32,
                    kv_payload=kv_raw,
                    index_payload=idx_raw,
                    recurrent_payload=rec_raw,
                )

            _atomic_write_bytes(npath, rec_bytes)
            now = time.time()
            nodes[nk_hex] = {
                "root_key": self.root_key,
                "parent_key": pk_hex,
                "page_tokens": self.page_tokens,
                "n_tokens": n_tokens,
                "depth_pages": depth_pages,
                "prefix_tokens": prefix_tokens,
                "disk_bytes": len(rec_bytes),
                "has_index": bool(idx_raw),
                "has_recurrent_snapshot": bool(rec_raw),
                "last_access": now,
            }
            if idx_raw:
                self._index_ram_cache[nk_hex] = idx_raw
            self._save_registry_locked()
            return nk_hex

    def _read_node_locked(self, nk_hex: str) -> RadixNodeRecord:
        npath = self._node_path(nk_hex)
        if not npath.is_file():
            raise FileNotFoundError(f"Missing radix node file for {nk_hex}: {npath}")
        raw = npath.read_bytes()
        nk32 = bytes.fromhex(nk_hex)
        hdr, kv_b, idx_b, rec_b = decode_and_verify_radix_node_record(
            raw, expected_node_key=nk32
        )
        flags = int(hdr["flags"])
        if flags & FLAG_ENCRYPTED:
            if self._cipher is None:
                from horizonkv.crypto import L4IntegrityError

                raise L4IntegrityError(f"Radix node {nk_hex} is encrypted; encryption_key required.")
            plain = self._cipher.decrypt_blob("radix_node", kv_b, context=nk32)
            if len(plain) < 24:
                raise ValueError(f"Corrupt decrypted radix payload in {nk_hex}")
            kv_len, idx_len, rec_len = struct.unpack_from("<QQQ", plain, 0)
            if 24 + kv_len + idx_len + rec_len != len(plain):
                raise ValueError(f"Corrupt decrypted radix section lengths in {nk_hex}")
            p0 = 24
            kv_b = plain[p0 : p0 + kv_len]
            idx_b = plain[p0 + kv_len : p0 + kv_len + idx_len]
            rec_b = plain[p0 + kv_len + idx_len : p0 + kv_len + idx_len + rec_len]
        return RadixNodeRecord(
            node_key=hdr["node_key"].hex(),
            parent_key=hdr["parent_key"].hex(),
            page_tokens=int(hdr["page_tokens"]),
            n_tokens=int(hdr["n_tokens"]),
            depth_pages=int(hdr["depth_pages"]),
            prefix_tokens=int(hdr["prefix_tokens"]),
            kv_bytes=kv_b,
            index_bytes=idx_b,
            recurrent_bytes=rec_b,
            has_index=bool(flags & FLAG_HAS_INDEX),
            has_recurrent_snapshot=bool(flags & FLAG_HAS_RECURRENT),
        )

    def get_node(self, node_key: Union[bytes, str], *, touch: bool = True) -> RadixNodeRecord:
        """Read, SHA-256 verify, optionally decrypt, and return one radix node record."""
        if self._closed:
            raise RuntimeError("RadixColdStore is closed.")
        nk_hex = _as_key32(node_key, "node_key").hex()
        with self._lock, _FileLock(self._lock_path):
            self._reload_registry_locked()
            entry = self._registry["nodes"].get(nk_hex)
            if entry is None or entry.get("root_key") != self.root_key:
                raise KeyError(f"Radix node {nk_hex[:12]} not found under root {self.root_key[:12]}.")
            rec = self._read_node_locked(nk_hex)
            if touch:
                entry["last_access"] = time.time()
                self._save_registry_locked()
            return rec

    def lookup_prefix(self, token_ids: Sequence[int] | np.ndarray) -> tuple[list[str], int]:
        """Longest-prefix match in the cold radix store.

        Returns `(matched_node_keys_in_order, matched_token_count)`.
        """
        keys = self.chain_pages(token_ids)
        if not keys:
            return [], 0
        matched: list[str] = []
        matched_tokens = 0
        with self._lock, _FileLock(self._lock_path):
            self._reload_registry_locked()
            nodes = self._registry["nodes"]
            for k_hex in keys:
                entry = nodes.get(k_hex)
                if entry is None or entry.get("root_key") != self.root_key:
                    break
                if not self._node_path(k_hex).is_file():
                    break
                matched.append(k_hex)
                matched_tokens += int(entry["n_tokens"])
        return matched, matched_tokens

    def find_nearest_recurrent_ancestor(self, node_key: Union[bytes, str]) -> RecurrentResumePlan:
        """Walk parent pointers from `node_key` to the nearest cut-point carrying a recurrent snapshot.

        Matches TensorFold's cut-point snapshot rule: nodes without a recurrent snapshot resume
        from the nearest ancestor that has one and re-prefill only `gap_tokens`.
        """
        if self._closed:
            raise RuntimeError("RadixColdStore is closed.")
        target_hex = _as_key32(node_key, "node_key").hex()
        with self._lock, _FileLock(self._lock_path):
            self._reload_registry_locked()
            nodes = self._registry["nodes"]
            if target_hex not in nodes or nodes[target_hex].get("root_key") != self.root_key:
                raise KeyError(f"Radix node {target_hex[:12]} not found under root {self.root_key[:12]}.")
            target_prefix = int(nodes[target_hex]["prefix_tokens"])

            gap_rev: list[str] = []
            gap_tokens = 0
            cur = target_hex
            seen: set[str] = set()
            while cur != self.root_key:
                if cur in seen:
                    raise ValueError(f"Cycle detected in radix parent chain at {cur}")
                seen.add(cur)
                entry = nodes.get(cur)
                if entry is None or entry.get("root_key") != self.root_key:
                    raise KeyError(f"Broken radix parent chain at {cur[:12]}")
                if entry.get("has_recurrent_snapshot"):
                    rec = self._read_node_locked(cur)
                    return RecurrentResumePlan(
                        target_node_key=target_hex,
                        snapshot_node_key=cur,
                        snapshot_bytes=rec.recurrent_bytes,
                        gap_node_keys=tuple(reversed(gap_rev)),
                        gap_tokens=gap_tokens,
                        snapshot_prefix_tokens=int(entry["prefix_tokens"]),
                        target_prefix_tokens=target_prefix,
                    )
                gap_rev.append(cur)
                gap_tokens += int(entry["n_tokens"])
                cur = str(entry["parent_key"])

            return RecurrentResumePlan(
                target_node_key=target_hex,
                snapshot_node_key=None,
                snapshot_bytes=None,
                gap_node_keys=tuple(reversed(gap_rev)),
                gap_tokens=gap_tokens,
                snapshot_prefix_tokens=0,
                target_prefix_tokens=target_prefix,
            )

    def screen_nodes_xq(
        self,
        node_keys: Sequence[Union[bytes, str]],
        q_f: np.ndarray,
        *,
        di: int,
        k_top: int,
        inv_sq: float,
    ) -> list[tuple[str, int, float, float]]:
        """Certified INT8 `.xq` screen across shared radix nodes (one shared index per prefix node).

        Returns surviving `(node_key_hex, local_key_idx, lo, hi)` entries with `hi >= tau` where
        `tau` is the `k_top`-th largest lower bound across all indexed keys in `node_keys`.
        """
        if not node_keys or k_top <= 0:
            return []
        stride = int(di) + 4
        chunks: list[bytes] = []
        origins: list[tuple[str, int]] = []
        for nk in node_keys:
            nk_hex = _as_key32(nk, "node_key").hex()
            idx_b = self._index_ram_cache.get(nk_hex)
            if idx_b is None:
                rec = self.get_node(nk_hex, touch=False)
                idx_b = rec.index_bytes
                if idx_b:
                    self._index_ram_cache[nk_hex] = idx_b
            if not idx_b:
                continue
            if len(idx_b) % stride != 0:
                raise ValueError(
                    f"Radix node {nk_hex[:12]} index_bytes={len(idx_b)} not divisible by stride {stride}"
                )
            n_k = len(idx_b) // stride
            chunks.append(idx_b)
            for local_i in range(n_k):
                origins.append((nk_hex, local_i))
        if not chunks:
            return []
        combined = b"".join(chunks)
        lo, hi = score_xq_bounds(q_f, combined, int(di), float(inv_sq))
        n_total = int(lo.size)
        k_eff = min(int(k_top), n_total)
        tau = float(np.partition(lo, n_total - k_eff)[n_total - k_eff]) if k_eff < n_total else float("-inf")
        surv = np.flatnonzero(hi >= tau)
        return [
            (origins[int(i)][0], origins[int(i)][1], float(lo[int(i)]), float(hi[int(i)]))
            for i in surv
        ]

    def pin_node(self, node_key: Union[bytes, str]) -> RadixNodePin:
        """Pin `node_key` (and implicitly its entire ancestor chain) against in-process and cross-process LRU eviction."""
        nk_hex = _as_key32(node_key, "node_key").hex()
        with self._lock, _FileLock(self._lock_path):
            self._reload_registry_locked()
            entry = self._registry["nodes"].get(nk_hex)
            if entry is None or entry.get("root_key") != self.root_key:
                raise KeyError(f"Cannot pin missing radix node {nk_hex[:12]}")
            gpin = SessionGenerationPin(self.root, f"radix_{nk_hex}")
            self._direct_pins[nk_hex] = self._direct_pins.get(nk_hex, 0) + 1
        return RadixNodePin(self, nk_hex, gpin)

    def _unpin_node(self, nk_hex: str) -> None:
        with self._lock:
            cur = self._direct_pins.get(nk_hex, 0)
            if cur <= 1:
                self._direct_pins.pop(nk_hex, None)
            else:
                self._direct_pins[nk_hex] = cur - 1

    def total_disk_bytes(self) -> int:
        with self._lock, _FileLock(self._lock_path):
            self._reload_registry_locked()
            return sum(int(v.get("disk_bytes", 0)) for v in self._registry["nodes"].values())

    def evict_lru(self, max_disk_bytes: int) -> list[str]:
        """Evict unpinned leaf nodes oldest-first until `total_disk_bytes <= max_disk_bytes`.

        Parent-child refcount invariant: a parent node is NEVER evicted while any child node
        remains in the archive or while the node itself is pinned.
        """
        cap = max(0, int(max_disk_bytes))
        evicted: list[str] = []
        with self._lock, _FileLock(self._lock_path):
            self._reload_registry_locked()
            nodes = self._registry["nodes"]
            child_counts: dict[str, int] = {}
            total = 0
            for nk, entry in nodes.items():
                total += int(entry.get("disk_bytes", 0))
                pk = str(entry.get("parent_key", ""))
                if pk in nodes:
                    child_counts[pk] = child_counts.get(pk, 0) + 1

            resolved_root = self.root.resolve()
            while total > cap:
                # Eligible leaves: zero live children and zero active in-process or cross-process pins
                candidates = [
                    (float(entry.get("last_access", 0.0)), nk)
                    for nk, entry in nodes.items()
                    if child_counts.get(nk, 0) == 0
                    and self._direct_pins.get(nk, 0) == 0
                    and not _is_generation_pinned(resolved_root, f"radix_{nk}")
                ]
                if not candidates:
                    break
                candidates.sort()
                _, victim = candidates[0]
                ventry = nodes.pop(victim)
                total -= int(ventry.get("disk_bytes", 0))
                pk = str(ventry.get("parent_key", ""))
                if pk in child_counts:
                    child_counts[pk] = max(0, child_counts[pk] - 1)
                self._index_ram_cache.pop(victim, None)
                vpath = self._node_path(victim)
                try:
                    vpath.unlink(missing_ok=True)
                    shutil.rmtree(vpath.parent, ignore_errors=True)
                except OSError:
                    pass
                evicted.append(victim)

            if evicted:
                self._save_registry_locked()
        return evicted

    def stats(self) -> dict[str, Any]:
        with self._lock, _FileLock(self._lock_path):
            self._reload_registry_locked()
            nodes = self._registry["nodes"]
            my_nodes = [v for v in nodes.values() if v.get("root_key") == self.root_key]
            return {
                "root_key": self.root_key,
                "page_tokens": self.page_tokens,
                "model_hash": self.model_fingerprint["sha256"],
                "layer_schema_hash": self.layer_schema_hash,
                "num_nodes": len(my_nodes),
                "num_recurrent_cut_points": sum(1 for v in my_nodes if v.get("has_recurrent_snapshot")),
                "num_indexed_nodes": sum(1 for v in my_nodes if v.get("has_index")),
                "total_disk_bytes": sum(int(v.get("disk_bytes", 0)) for v in nodes.values()),
                "root_disk_bytes": sum(int(v.get("disk_bytes", 0)) for v in my_nodes),
                "pinned_nodes": len(self._direct_pins),
                "encrypted": self._cipher is not None,
            }

    def close(self) -> None:
        with self._lock:
            self._closed = True
            self._index_ram_cache.clear()
            if self._cipher is not None:
                c = self._cipher
                self._cipher = None
                c.release()

    def __enter__(self) -> "RadixColdStore":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


__all__ = [
    "RADIX_FORMAT_VERSION",
    "NODE_MAGIC",
    "NODE_HEADER_BYTES",
    "FLAG_HAS_INDEX",
    "FLAG_HAS_RECURRENT",
    "FLAG_ENCRYPTED",
    "radix_root_key",
    "radix_chain_key",
    "radix_chain_pages",
    "encode_radix_node_record",
    "decode_and_verify_radix_node_record",
    "pack_xq_int8_index",
    "score_xq_bounds",
    "RadixNodeRecord",
    "RecurrentResumePlan",
    "RadixNodePin",
    "RadixColdStore",
]
