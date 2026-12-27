#!/usr/bin/env python3
"""A/B Linux NVMe microbenchmark: DirectIOFile O_DIRECT vs buffered + POSIX_FADV_DONTNEED.

Measures random block-read latency (median across alternating rounds) across
typical HorizonKV cold-block sizes (16 KiB, 64 KiB, 132 KiB) inside a per-run
temporary directory, with in-memory blake2b integrity verification and whole-file
page-cache eviction before each arm.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import random
import statistics
import tempfile
import time
from pathlib import Path

from horizonkv.direct_io import SECTOR_SIZE, DirectIOFile, supports_o_direct

_HAS_FADVISE = hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED")
_HAS_FADV_RANDOM = hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_RANDOM")


def _drop_file_page_cache(path: Path) -> None:
    if not _HAS_FADVISE:
        return
    fd = os.open(str(path), os.O_RDONLY)
    try:
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    except OSError:
        pass
    finally:
        os.close(fd)


def _bench_mode(
    path: Path,
    *,
    use_o_direct: bool,
    read_bytes: int,
    offsets: list[int],
    expected_hashes: list[bytes],
) -> dict[str, float | bool]:
    _drop_file_page_cache(path)
    latencies_ms: list[float] = []
    with DirectIOFile(path, read_only=True, use_o_direct=use_o_direct) as f:
        if not use_o_direct and _HAS_FADV_RANDOM:
            try:
                os.posix_fadvise(f.fd, 0, 0, os.POSIX_FADV_RANDOM)
            except OSError:
                pass
        for off, exp_h in zip(offsets, expected_hashes):
            t0 = time.perf_counter()
            data = f.pread(read_bytes, off)
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
            if hashlib.blake2b(data, digest_size=8).digest() != exp_h:
                raise RuntimeError(f"Integrity mismatch at offset {off} (use_o_direct={use_o_direct})")
        # Check O_DIRECT status AFTER all reads so runtime fallback is never misreported.
        stayed_direct = f.is_o_direct
    latencies_ms.sort()
    p50 = statistics.median(latencies_ms)
    p95 = latencies_ms[min(len(latencies_ms) - 1, int(0.95 * len(latencies_ms)))]
    return {
        "is_o_direct": stayed_direct,
        "mean_ms": statistics.fmean(latencies_ms),
        "p50_ms": p50,
        "p95_ms": p95,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="A/B benchmark for HorizonKV DirectIOFile on Linux NVMe.")
    ap.add_argument("--dir", type=Path, default=None, help="Parent directory on target NVMe/ext4 filesystem.")
    ap.add_argument("--file-mib", type=int, default=64, help="Backing file size in MiB (default: 64, min: 1).")
    ap.add_argument("--reads", type=int, default=128, help="Random reads per arm per round (default: 128).")
    ap.add_argument("--rounds", type=int, default=3, help="Alternating A/B rounds (default: 3).")
    ap.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed.")
    args = ap.parse_args()

    if args.file_mib < 1:
        raise ValueError(f"--file-mib must be >= 1, got {args.file_mib}")
    if args.reads < 1 or args.rounds < 1:
        raise ValueError("--reads and --rounds must be >= 1")

    if args.dir is not None:
        args.dir.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(dir=args.dir, prefix="hkv_dio_ab_") as tmp_str:
        work_dir = Path(tmp_str)
        data_path = work_dir / "cold_blocks.bin"
        total_bytes = args.file_mib * 1024 * 1024
        odirect_ok = supports_o_direct(work_dir)
        print(
            f"Temp dir: {work_dir} | supports_o_direct={odirect_ok} "
            f"| file={args.file_mib} MiB | reads={args.reads} x {args.rounds} rounds"
        )
        if not odirect_ok:
            print("WARNING: O_DIRECT is not supported on this filesystem; direct arm will fall back to buffered.")

        # Build distinct deterministic per-MiB fixture in memory so hashes never pre-warm disk
        # and wrong-offset reads are guaranteed to fail integrity verification.
        rng = random.Random(args.seed)
        fixture = bytearray(total_bytes)
        mib = 1024 * 1024
        with DirectIOFile(data_path, truncate=True, use_o_direct=odirect_ok) as f:
            for m in range(args.file_mib):
                block = rng.randbytes(mib)
                fixture[m * mib : (m + 1) * mib] = block
                f.pwrite(block, m * mib)
            f.fdatasync()

        for read_kib in (16, 64, 132):
            read_bytes = read_kib * 1024
            max_sector = (total_bytes - read_bytes) // SECTOR_SIZE
            offsets = [rng.randint(0, max_sector) * SECTOR_SIZE for _ in range(args.reads)]
            hashes = [
                hashlib.blake2b(memoryview(fixture)[off : off + read_bytes], digest_size=8).digest()
                for off in offsets
            ]

            buf_p50s: list[float] = []
            dio_p50s: list[float] = []
            dio_ok_all = True
            for r in range(args.rounds):
                order = (False, True) if (r % 2 == 0) else (True, False)
                for use_dio in order:
                    res = _bench_mode(
                        data_path,
                        use_o_direct=use_dio,
                        read_bytes=read_bytes,
                        offsets=offsets,
                        expected_hashes=hashes,
                    )
                    if use_dio:
                        dio_p50s.append(float(res["p50_ms"]))
                        dio_ok_all = dio_ok_all and bool(res["is_o_direct"])
                    else:
                        buf_p50s.append(float(res["p50_ms"]))

            dio_label = "O_DIRECT" if dio_ok_all else "O_DIRECT(UNAVAILABLE/FELL_BACK)"
            print(
                f"  {read_kib:3d} KiB | buffered+fadvise: med_p50={statistics.median(buf_p50s):.3f}ms "
                f"| {dio_label}: med_p50={statistics.median(dio_p50s):.3f}ms"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
