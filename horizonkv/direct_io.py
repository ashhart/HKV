"""Linux O_DIRECT page-aligned NVMe I/O and async prefetcher for HorizonKV.

Standalone experimental I/O primitive providing zero-page-cache direct I/O on
Linux filesystems that support ``O_DIRECT`` (ext4, xfs, btrfs, raw NVMe) using
4 KiB page-aligned ``mmap`` bounce buffers, with automatic graceful fallback to
buffered I/O + ``POSIX_FADV_DONTNEED`` when ``O_DIRECT`` is unsupported.
"""

from __future__ import annotations

import concurrent.futures
import errno
try:
    import fcntl
except ImportError:
    fcntl = None  # type: ignore[assignment]
import mmap
import os
import sys
import threading
import uuid
from pathlib import Path
from typing import Optional, Sequence, Union

__all__ = [
    "SECTOR_SIZE",
    "DirectIOFile",
    "AsyncDirectPrefetcher",
    "supports_o_direct",
]

SECTOR_SIZE = 4096
_IS_LINUX = sys.platform.startswith("linux")
_IS_DARWIN = sys.platform == "darwin"
_IS_WINDOWS = sys.platform == "win32"
_O_DIRECT = getattr(os, "O_DIRECT", 0)
# Windows: os.open defaults to text mode; binary records must carry O_BINARY.
_O_BIN = getattr(os, "O_BINARY", 0)
_F_NOCACHE = getattr(fcntl, "F_NOCACHE", 48) if fcntl is not None else 48
_HAS_FADVISE = hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED")
_UNSUPPORTED_ODIRECT_ERRNOS = frozenset({errno.EINVAL, errno.EOPNOTSUPP, errno.EPERM})


def _align_down(value: int, align: int = SECTOR_SIZE) -> int:
    return value & ~(align - 1)


def _align_up(value: int, align: int = SECTOR_SIZE) -> int:
    return (value + align - 1) & ~(align - 1)


def _alloc_aligned(size: int) -> mmap.mmap:
    """Allocate a 4 KiB page-aligned anonymous buffer suitable for O_DIRECT."""
    aligned = max(SECTOR_SIZE, _align_up(size))
    return mmap.mmap(-1, aligned, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)


def supports_o_direct(directory: Union[str, Path]) -> bool:
    """Return True if ``directory`` is on a Linux filesystem that accepts O_DIRECT."""
    if not (_IS_LINUX and _O_DIRECT):
        return False
    probe = Path(directory) / f".hkv_odirect_probe_{os.getpid()}_{uuid.uuid4().hex}"
    fd = -1
    created = False
    try:
        fd = os.open(
            str(probe),
            os.O_RDWR | os.O_CREAT | os.O_EXCL | _O_DIRECT,
            0o600,
        )
        created = True
        buf = _alloc_aligned(SECTOR_SIZE)
        try:
            with memoryview(buf) as full_mv:
                os.pwritev(fd, [full_mv[:SECTOR_SIZE]], 0)
        finally:
            buf.close()
        return True
    except OSError:
        return False
    finally:
        if fd >= 0:
            try:
                os.close(fd)
            except OSError:
                pass
        if created:
            try:
                probe.unlink(missing_ok=True)
            except OSError:
                pass


class DirectIOFile:
    """Page-aligned Linux ``O_DIRECT`` file wrapper with transparent fallback.

    Supports arbitrary ``(offset, length)`` ``pread`` and ``pwrite`` calls while
    preserving exact logical file length and EOF semantics across both direct
    and buffered paths:
    - On ``O_DIRECT`` descriptors, I/O uses ``os.preadv`` / ``os.pwritev`` into
      4 KiB-aligned anonymous ``mmap`` buffers. Unaligned writes perform
      sector-aligned read-modify-write under a per-instance lock, and
      ``fdatasync()`` / ``close()`` truncate the physical file back to
      ``logical_size`` so no trailing sector zero-padding leaks on disk.
    - When ``O_DIRECT`` is rejected (at ``open()`` or on first I/O), falls back
      to buffered ``os.pread`` / ``os.pwrite`` with ``F_NOCACHE`` (macOS) or
      ``POSIX_FADV_DONTNEED`` (Linux).
    - Note: concurrent writes to the same file across *separate* ``DirectIOFile``
      handles require external coordination.
    """

    def __init__(
        self,
        path: Union[str, Path],
        *,
        read_only: bool = False,
        truncate: bool = False,
        use_o_direct: bool = True,
        mode: int = 0o600,
    ) -> None:
        self.path = Path(path)
        self.read_only = bool(read_only)
        self._mode = int(mode)
        self._fd: int = -1
        self._o_direct: bool = False
        self._logical_size: int = 0
        self._write_lock = threading.Lock()

        flags = os.O_RDONLY if read_only else (os.O_RDWR | os.O_CREAT)
        if truncate and not read_only:
            flags |= os.O_TRUNC
        # Windows: binary records must not go through text-mode translation.
        flags |= _O_BIN

        if use_o_direct and _IS_LINUX and _O_DIRECT:
            try:
                self._fd = os.open(str(self.path), flags | _O_DIRECT, self._mode)
                self._o_direct = True
            except OSError as exc:
                if exc.errno not in _UNSUPPORTED_ODIRECT_ERRNOS:
                    raise
                self._fd = os.open(str(self.path), flags, self._mode)
                self._o_direct = False
        else:
            self._fd = os.open(str(self.path), flags, self._mode)
            self._o_direct = False

        if not self._o_direct and _IS_DARWIN and fcntl is not None:
            try:
                fcntl.fcntl(self._fd, _F_NOCACHE, 1)
            except OSError:
                pass

        self._logical_size = int(os.fstat(self._fd).st_size)

    def _fallback_to_buffered(self) -> None:
        """Clear O_DIRECT in-place on the existing fd if runtime I/O rejects O_DIRECT."""
        if not self._o_direct:
            return
        # Truncate any pending 4 KiB sector padding before leaving O_DIRECT mode.
        self._sync_logical_size()
        if self._fd >= 0 and _O_DIRECT and fcntl is not None:
            cur_flags = fcntl.fcntl(self._fd, fcntl.F_GETFL)
            fcntl.fcntl(self._fd, fcntl.F_SETFL, cur_flags & ~_O_DIRECT)
        self._o_direct = False

    @property
    def fd(self) -> int:
        return self._fd

    @property
    def is_o_direct(self) -> bool:
        return self._o_direct

    @property
    def logical_size(self) -> int:
        return self._logical_size

    def _fadvise(self, offset: int, length: int) -> None:
        if not self._o_direct and _HAS_FADVISE and self._fd >= 0:
            try:
                os.posix_fadvise(self._fd, offset, length, os.POSIX_FADV_DONTNEED)
            except OSError:
                pass

    def _preadv_aligned_slice(self, aligned_off: int, aligned_len: int, lead: int, size: int) -> bytes:
        buf = _alloc_aligned(aligned_len)
        try:
            got = 0
            with memoryview(buf) as full_mv:
                while got < aligned_len:
                    rem = aligned_len - got
                    with full_mv[got:aligned_len] as slice_mv:
                        n = os.preadv(self._fd, [slice_mv], aligned_off + got)
                    if n <= 0:
                        break
                    got += n
                    if n < rem:
                        if got >= lead + size:
                            break
                        if (got % SECTOR_SIZE) != 0:
                            raise OSError(
                                errno.EINVAL,
                                f"Misaligned short O_DIRECT read ({got} < {lead + size})",
                            )
                if got < lead + size:
                    raise EOFError(
                        f"Unexpected EOF in O_DIRECT pread of {size} bytes at offset {aligned_off + lead} "
                        f"(got {max(0, got - lead)})"
                    )
                return bytes(full_mv[lead : lead + size])
        finally:
            buf.close()

    def _preadv_aligned_raw(
        self, aligned_off: int, aligned_len: int, expected_existing: int
    ) -> bytearray:
        buf = _alloc_aligned(aligned_len)
        try:
            got = 0
            with memoryview(buf) as full_mv:
                while got < aligned_len:
                    rem = aligned_len - got
                    with full_mv[got:aligned_len] as slice_mv:
                        n = os.preadv(self._fd, [slice_mv], aligned_off + got)
                    if n <= 0:
                        break
                    got += n
                    if n < rem:
                        if got >= expected_existing:
                            break
                        if (got % SECTOR_SIZE) != 0:
                            raise OSError(
                                errno.EINVAL,
                                f"Misaligned short O_DIRECT read ({got} < expected {expected_existing})",
                            )
                if got < expected_existing:
                    raise OSError(
                        errno.EIO,
                        f"Short O_DIRECT RMW read: got {got} bytes < expected {expected_existing}",
                    )
                return bytearray(full_mv[:got])
        finally:
            buf.close()

    def _pwritev_aligned(self, aligned_off: int, payload: memoryview) -> None:
        total = len(payload)
        assert aligned_off % SECTOR_SIZE == 0 and total % SECTOR_SIZE == 0
        buf = _alloc_aligned(total)
        try:
            buf[:total] = payload
            written = 0
            with memoryview(buf) as full_mv:
                while written < total:
                    with full_mv[written:total] as slice_mv:
                        n = os.pwritev(self._fd, [slice_mv], aligned_off + written)
                    if n <= 0:
                        raise OSError(f"Short O_DIRECT pwritev at offset {aligned_off + written}")
                    written += n
        finally:
            buf.close()

    def _pread_buffered(self, size: int, offset: int, drop_cache: bool) -> bytes:
        if _IS_WINDOWS:
            # No os.pread on Windows, and os.dup shares the file offset with the
            # original fd (a concurrent lseek would race). Reopen an independent
            # handle per call; O_BINARY keeps raw bytes intact.
            r_fd = os.open(str(self.path), os.O_RDONLY | _O_BIN)
            try:
                os.lseek(r_fd, offset, os.SEEK_SET)
                chunks: list[bytes] = []
                got = 0
                while got < size:
                    chunk = os.read(r_fd, size - got)
                    if not chunk:
                        raise EOFError(
                            f"Unexpected EOF reading {size} bytes at offset {offset} (got {got})"
                        )
                    chunks.append(chunk)
                    got += len(chunk)
            finally:
                os.close(r_fd)
            return chunks[0] if len(chunks) == 1 else b"".join(chunks)
        chunks: list[bytes] = []
        got = 0
        while got < size:
            chunk = os.pread(self._fd, size - got, offset + got)
            if not chunk:
                raise EOFError(f"Unexpected EOF reading {size} bytes at offset {offset} (got {got})")
            chunks.append(chunk)
            got += len(chunk)
        if drop_cache:
            self._fadvise(offset, size)
        return chunks[0] if len(chunks) == 1 else b"".join(chunks)

    def pread(self, size: int, offset: int, *, drop_cache: bool = True) -> bytes:
        """Read exactly ``size`` bytes starting at ``offset``."""
        if size < 0 or offset < 0:
            raise ValueError(f"Invalid pread arguments: size={size}, offset={offset}")
        if size == 0:
            return b""
        if self._fd < 0:
            raise ValueError("DirectIOFile is closed")
        if offset + size > self._logical_size:
            raise EOFError(
                f"Read past logical EOF: offset={offset}, size={size}, logical_size={self._logical_size}"
            )

        if not self._o_direct:
            return self._pread_buffered(size, offset, drop_cache)

        aligned_off = _align_down(offset)
        lead = offset - aligned_off
        aligned_len = _align_up(lead + size)
        try:
            return self._preadv_aligned_slice(aligned_off, aligned_len, lead, size)
        except OSError as exc:
            if exc.errno not in _UNSUPPORTED_ODIRECT_ERRNOS:
                raise
            with self._write_lock:
                self._fallback_to_buffered()
            return self._pread_buffered(size, offset, drop_cache)

    def _pwrite_buffered(self, mv: memoryview, offset: int, drop_cache: bool) -> int:
        total = len(mv)
        if _IS_WINDOWS:
            # Reuse self._fd under _write_lock: avoids 2.8ms reopen cost per call.
            # O_BINARY is already set on self._fd by __init__.
            if self._fd >= 0:
                w_fd = self._fd
            else:
                w_fd = os.open(str(self.path), os.O_RDWR | _O_BIN)
            try:
                os.lseek(w_fd, offset, os.SEEK_SET)
                written = 0
                while written < total:
                    n = os.write(w_fd, mv[written:])
                    if n <= 0:
                        raise OSError(f"Short pwrite at offset {offset + written}")
                    written += n
            finally:
                if w_fd != self._fd:
                    os.close(w_fd)
            self._logical_size = max(self._logical_size, offset + total)
            return total
        written = 0
        while written < total:
            n = os.pwrite(self._fd, mv[written:], offset + written)
            if n <= 0:
                raise OSError(f"Short pwrite at offset {offset + written}")
            written += n
        self._logical_size = max(self._logical_size, offset + total)
        if drop_cache:
            self._fadvise(offset, total)
        return total

    def pwrite(self, data: Union[bytes, bytearray, memoryview], offset: int, *, drop_cache: bool = True) -> int:
        """Write ``data`` at ``offset``, preserving surrounding bytes on unaligned O_DIRECT writes."""
        if self.read_only:
            raise PermissionError("DirectIOFile opened read-only")
        if offset < 0:
            raise ValueError(f"Invalid pwrite offset: {offset}")
        if self._fd < 0:
            raise ValueError("DirectIOFile is closed")

        mv = memoryview(data)
        if not mv.c_contiguous:
            mv = memoryview(mv.tobytes())
        if mv.format != "B" or mv.ndim != 1:
            mv = mv.cast("B")
        total = len(mv)
        if total == 0:
            return 0

        with self._write_lock:
            if self._fd < 0:
                raise ValueError("DirectIOFile is closed")
            if not self._o_direct:
                return self._pwrite_buffered(mv, offset, drop_cache)

            aligned_off = _align_down(offset)
            lead = offset - aligned_off
            aligned_len = _align_up(lead + total)

            try:
                if lead == 0 and total == aligned_len:
                    self._pwritev_aligned(aligned_off, mv)
                else:
                    expected_existing = max(0, min(aligned_len, self._logical_size - aligned_off))
                    existing = self._preadv_aligned_raw(aligned_off, aligned_len, expected_existing)
                    if len(existing) < aligned_len:
                        existing.extend(b"\x00" * (aligned_len - len(existing)))
                    existing[lead : lead + total] = mv
                    self._pwritev_aligned(aligned_off, memoryview(existing))
                self._logical_size = max(self._logical_size, offset + total)
                return total
            except OSError as exc:
                if exc.errno not in _UNSUPPORTED_ODIRECT_ERRNOS:
                    raise
                self._fallback_to_buffered()
                return self._pwrite_buffered(mv, offset, drop_cache)

    def _sync_logical_size(self) -> None:
        if self._o_direct and not self.read_only and self._fd >= 0:
            st_size = int(os.fstat(self._fd).st_size)
            if st_size > self._logical_size:
                os.ftruncate(self._fd, self._logical_size)

    def fdatasync(self) -> None:
        with self._write_lock:
            if self._fd < 0:
                return
            self._sync_logical_size()
            if hasattr(os, "fdatasync"):
                os.fdatasync(self._fd)
            else:
                os.fsync(self._fd)

    def close(self) -> None:
        with self._write_lock:
            if self._fd < 0:
                return
            try:
                self._sync_logical_size()
            finally:
                try:
                    os.close(self._fd)
                finally:
                    self._fd = -1

    def __enter__(self) -> "DirectIOFile":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


class AsyncDirectPrefetcher:
    """Overlaps parallel background NVMe ``DirectIOFile`` reads with GPU compute."""

    def __init__(self, max_workers: int = 4) -> None:
        self._pool = concurrent.futures.ThreadPoolExecutor(
            max_workers=max(1, int(max_workers)),
            thread_name_prefix="hkv-odirect",
        )

    def submit_batch(
        self,
        dio: DirectIOFile,
        spans: Sequence[tuple[int, int]],
    ) -> concurrent.futures.Future[list[bytes]]:
        """Submit ``(offset, size)`` reads across the worker pool and return a combined Future."""
        span_list = [(int(off), int(sz)) for off, sz in spans]
        if len(span_list) <= 1:
            return self._pool.submit(lambda: [dio.pread(sz, off) for off, sz in span_list])

        item_futs = [self._pool.submit(dio.pread, sz, off) for off, sz in span_list]

        def _gather() -> list[bytes]:
            concurrent.futures.wait(item_futs)
            return [f.result() for f in item_futs]

        return self._pool.submit(_gather)

    def close(self) -> None:
        self._pool.shutdown(wait=True)

    def __enter__(self) -> "AsyncDirectPrefetcher":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()
