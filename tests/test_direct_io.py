"""Unit tests for Linux O_DIRECT NVMe I/O and AsyncDirectPrefetcher."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from horizonkv.direct_io import (
    SECTOR_SIZE,
    AsyncDirectPrefetcher,
    DirectIOFile,
    supports_o_direct,
)

# DirectIOFile.pread/pwrite now work on Windows via an independent-handle
# emulation (no os.pread/os.pwrite there), so the round-trip, RMW, async
# prefetch, and EOF tests run everywhere. The O_DIRECT-specific assertions
# still self-gate via supports_o_direct()/is_o_direct (False on Windows).


@pytest.mark.parametrize("use_o_direct", [True, False])
def test_direct_io_aligned_roundtrip(tmp_path: Path, use_o_direct: bool) -> None:
    p = tmp_path / f"aligned_{use_o_direct}.bin"
    payload = bytes((i * 31 + 7) % 251 for i in range(SECTOR_SIZE * 4))
    with DirectIOFile(p, truncate=True, use_o_direct=use_o_direct) as f:
        if use_o_direct:
            assert f.is_o_direct == supports_o_direct(tmp_path)
        else:
            assert f.is_o_direct is False
        assert f.pwrite(payload, 0) == len(payload)
        assert f.pread(len(payload), 0) == payload
        assert f.pread(1024, 512) == payload[512 : 512 + 1024]
    assert os.stat(p).st_size == len(payload)


@pytest.mark.parametrize("use_o_direct", [True, False])
def test_direct_io_unaligned_rmw_preserves_neighbors(tmp_path: Path, use_o_direct: bool) -> None:
    p = tmp_path / f"unaligned_{use_o_direct}.bin"
    base = bytearray(b"A" * (SECTOR_SIZE * 2))
    patch = b"HorizonKV-O_DIRECT-Patch!"
    off = SECTOR_SIZE - 7  # straddles sector boundary

    with DirectIOFile(p, truncate=True, use_o_direct=use_o_direct) as f:
        f.pwrite(base, 0)
        f.pwrite(patch, off)
        base[off : off + len(patch)] = patch
        assert f.pread(len(base), 0) == bytes(base)
        assert f.pread(len(patch), off) == patch
    assert os.stat(p).st_size == len(base)


@pytest.mark.parametrize("use_o_direct", [True, False])
def test_direct_io_exact_eof_and_physical_size(tmp_path: Path, use_o_direct: bool) -> None:
    p = tmp_path / f"small_{use_o_direct}.bin"
    data = b"0123456789abcdef"  # 16 bytes (unaligned)
    with DirectIOFile(p, truncate=True, use_o_direct=use_o_direct) as f:
        f.pwrite(data, 0)
        assert f.logical_size == len(data)
        with pytest.raises(EOFError):
            f.pread(1, len(data))

    # Physical file size on disk must match logical size (no 4 KiB trailing zero padding)
    assert os.stat(p).st_size == len(data)

    with DirectIOFile(p, read_only=True, use_o_direct=use_o_direct) as f:
        assert f.logical_size == len(data)
        assert f.pread(len(data), 0) == data
        assert f.pread(0, 0) == b""
        with pytest.raises(PermissionError):
            f.pwrite(b"x", 0)
        with pytest.raises(EOFError):
            f.pread(1, len(data))


def test_async_direct_prefetcher_batch(tmp_path: Path) -> None:
    p = tmp_path / "prefetch.bin"
    blocks = [bytes([(b * 13 + i) % 256 for i in range(SECTOR_SIZE)]) for b in range(8)]
    with DirectIOFile(p, truncate=True, use_o_direct=True) as f:
        for idx, blk in enumerate(blocks):
            f.pwrite(blk, idx * SECTOR_SIZE)

        spans = [(idx * SECTOR_SIZE + 17, 256) for idx in (0, 3, 5, 7)]
        with AsyncDirectPrefetcher(max_workers=4) as pre:
            fut = pre.submit_batch(f, spans)
            results = fut.result(timeout=10.0)

        assert len(results) == len(spans)
        for idx, res in zip((0, 3, 5, 7), results):
            assert res == blocks[idx][17 : 17 + 256]


def test_supports_o_direct_probe_leaves_sentinel_intact(tmp_path: Path) -> None:
    sentinel = tmp_path / f".hkv_odirect_probe_{os.getpid()}"
    sentinel.write_bytes(b"keep-me")
    _ = supports_o_direct(tmp_path)
    assert sentinel.read_bytes() == b"keep-me"
    # Only our sentinel should remain (unique probe file cleaned up)
    assert [p.name for p in tmp_path.glob(".hkv_odirect_probe_*")] == [sentinel.name]


def test_direct_io_runtime_fallback_preserves_size(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import errno
    import horizonkv.direct_io as dio_mod

    p = tmp_path / "fallback_size.bin"
    data = b"0123456789abcdef"  # 16 bytes
    with DirectIOFile(p, truncate=True, use_o_direct=True) as f:
        f.pwrite(data, 0)
        if f.is_o_direct:
            def _raise_einval(*args, **kwargs):
                raise OSError(errno.EINVAL, "simulated runtime EINVAL")

            monkeypatch.setattr(dio_mod.os, "preadv", _raise_einval)
            assert f.pread(len(data), 0) == data
            assert f.is_o_direct is False

    assert os.stat(p).st_size == len(data)
