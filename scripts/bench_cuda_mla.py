#!/usr/bin/env python3
"""HorizonKV PyTorch / CUDA Synthetic Absorbed-MLA Lookup & Cold-Session Resume Benchmark.

Synthetic absorbed-MLA lookup microbenchmark reproducing the persistent NVMe
cold-session layout for DeepSeek-V2 / V3 / R1 / Kimi-K2 Multi-Head Latent
Attention (`kv_lora_rank=512`, `qk_rope_head_dim=64`, ~1.125 KiB/tok fp16
-> ~0.570 KiB/tok int8):
  1. Streams a synthetic 610,000-token (configurable `--tokens`) multi-layer
     (`--layers 32`) MLA session with planted needles (including `B=16` block-
     boundary needles whose `[-1..+4]` value spans cross blocks) directly into
     NVMe Direct-I/O (`F_NOCACHE` on macOS, `O_RDWR + posix_fadvise(DONTNEED)`
     on Linux).
  2. Persists the session via `save_session(session_dir)` (`unlink_on_close=False`),
     closes all file descriptors, and drops all Python/GPU references.
  3. Resumes from cold NVMe via `TorchHorizonMLASession.load_session(...)` with
     zero re-prefill and measures:
       - Cold-session open latency (ms) & cold-session TTFT (ms)
       - Selected int8 KV payload bytes (on CPU & CUDA) and real PCIe H2D bytes (CUDA only)
       - Active KV memory (`O(1)`, including any live decode working set) vs dense fp16 KV
       - Permanent Host RAM (`0.000 MiB` when aligned to `B=16`)
       - NVMe disk footprint (`.blk` + `.box`) & exact box-bound prune ratio
       - Planted-needle exact retrieval & cross-block `[-1..+4]` span accuracy
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from horizonkv.torch_mla import (
    TorchHorizonMLASession,
    torch_mla_absorbed_attention,
)


def _sync_device(device: torch.device) -> None:
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(device)
    elif device.type == "mps" and hasattr(torch, "mps"):
        torch.mps.synchronize()


def _parse_dtype(name: str) -> torch.dtype:
    mapping = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }
    if name not in mapping:
        raise ValueError(f"Unsupported dtype: {name!r}")
    return mapping[name]


def _parse_use_o_direct(val: str) -> bool | str:
    v = str(val).strip().lower()
    if v == "true":
        return True
    if v == "false":
        return False
    if v == "auto":
        return "auto"
    raise ValueError(f"Unsupported --use-o-direct value: {val!r}")


def _pick_needle_positions(
    total_tokens: int,
    sink: int,
    hot_window: int,
    num_needles: int,
    block_size: int,
) -> list[int]:
    """Select evenly spaced cold needle positions, placing half right on B=16 block boundaries."""
    cold_lo = sink + max(16, block_size)
    cold_hi = total_tokens - hot_window - max(16, block_size)
    if cold_hi <= cold_lo:
        raise ValueError(
            f"Not enough cold tokens for needle benchmark: total_tokens={total_tokens}, "
            f"sink={sink}, hot_window={hot_window}"
        )
    if num_needles <= 1:
        raw = [(cold_lo + cold_hi) // 2]
    else:
        raw = [
            int(round(cold_lo + i * (cold_hi - cold_lo) / (num_needles - 1)))
            for i in range(num_needles)
        ]

    positions: list[int] = []
    for idx, p in enumerate(raw):
        cold_idx = p - sink
        if idx % 2 == 0:
            # Force last slot of a B=16 block so [+1..+4] spans strictly into the next block!
            cold_idx = (cold_idx // block_size) * block_size + (block_size - 1)
        pos = sink + cold_idx
        pos = max(cold_lo, min(pos, cold_hi))
        if positions and pos <= positions[-1] + 8:
            pos = min(cold_hi, positions[-1] + block_size)
        positions.append(int(pos))
    return positions


def _make_needle_vectors(
    num_layers: int,
    num_needles: int,
    d_c: int,
    d_pe: int,
    seed: int = 2026,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Generate deterministic unit-norm planted needle (c_KV, k_pe) signatures per (layer, needle)."""
    g = torch.Generator(device="cpu")
    g.manual_seed(seed)
    # Match RMSNorm latent scale (~sqrt(d_c) norm -> unit RMS per coordinate, scaled cleanly)
    nc = torch.randn((num_layers, num_needles, d_c), generator=g, dtype=torch.float32)
    np_ = torch.randn((num_layers, num_needles, d_pe), generator=g, dtype=torch.float32)
    nc = F.normalize(nc, dim=-1) * math.sqrt(float(d_c))
    np_ = F.normalize(np_, dim=-1) * math.sqrt(float(d_pe))
    return nc, np_


def run_prefill_and_save(
    args: argparse.Namespace,
    session_dir: Path,
    device: torch.device,
    dtype: torch.dtype,
) -> dict[str, Any]:
    needle_positions = _pick_needle_positions(
        args.tokens, args.sink, args.hot_window, args.num_needles, args.box_block_size
    )
    needle_c, needle_pe = _make_needle_vectors(
        args.layers, len(needle_positions), args.kv_lora_rank, args.qk_rope_head_dim, seed=args.seed
    )

    session = TorchHorizonMLASession(
        num_layers=args.layers,
        kv_lora_rank=args.kv_lora_rank,
        qk_rope_head_dim=args.qk_rope_head_dim,
        sink=args.sink,
        hot_window=args.hot_window,
        device=device,
        dtype=dtype,
        disk_dir=session_dir,
        box_block_size=args.box_block_size,
        box_top_blocks=args.box_top_blocks,
        top_tokens=args.top_tokens,
        k_per_query=args.k_per_query,
        expand_lo=-1,
        expand_hi=4,
        max_l4_tokens=args.max_l4_tokens,
        max_cand_blocks=args.max_cand_blocks,
        refresh_interval=args.refresh_interval,
        async_prefetch=args.async_prefetch,
        box_scan_device=args.box_scan_device,
        score_device=args.score_device,
        evict_box_page_cache=not args.keep_box_page_cache,
        sbox_size=args.sbox_size,
        box_index_mode=args.box_index_mode,
        sbox_top_superboxes=args.sbox_top_superboxes,
        tier_policy=args.tier_policy,
        host_ram_budget_mib=args.host_ram_budget_mib,
        use_o_direct=_parse_use_o_direct(args.use_o_direct),
        unlink_on_close=False,
    )

    t0 = time.perf_counter()
    d_c = args.kv_lora_rank
    d_pe = args.qk_rope_head_dim
    chunk_sz = args.chunk_size

    # Stream layer-by-layer in bounded chunks so transient RAM stays O(chunk_size)
    # even when materializing a 12+ GiB 32-layer 610K-token NVMe session.
    gen_dev = device if device.type in ("cuda", "cpu") else torch.device("cpu")
    gen = torch.Generator(device=gen_dev)
    gen.manual_seed(args.seed + 17)

    bg_scale_c = 1.0  # unit RMS per dim (matches RMSNorm output; norm ~ sqrt(d_c))
    bg_scale_pe = 1.0
    # Needles use 1.4x RMSNorm amplitude so needle beats max of 610K random distractors cleanly
    needle_amp = 1.4

    for li in range(args.layers):
        layer = session[li]
        for start in range(0, args.tokens, chunk_sz):
            end = min(start + chunk_sz, args.tokens)
            clen = end - start
            c_blk = torch.randn((clen, d_c), generator=gen, device=gen_dev, dtype=torch.float32) * bg_scale_c
            pe_blk = torch.randn((clen, d_pe), generator=gen, device=gen_dev, dtype=torch.float32) * bg_scale_pe

            # Inject any planted needles falling inside [start, end)
            for ni, pos in enumerate(needle_positions):
                if start <= pos < end:
                    off = pos - start
                    c_blk[off] = needle_c[li, ni].to(gen_dev) * needle_amp
                    pe_blk[off] = needle_pe[li, ni].to(gen_dev) * needle_amp

            layer.update(c_blk.to(device=device, dtype=dtype), pe_blk.to(device=device, dtype=dtype))

    _sync_device(device)
    prefill_sec = time.perf_counter() - t0

    t_save0 = time.perf_counter()
    session.save_session(session_dir)
    torch.save(
        {
            "needle_positions": needle_positions,
            "needle_c": needle_c,
            "needle_pe": needle_pe,
        },
        session_dir / "bench_needles.pt",
    )
    save_ms = (time.perf_counter() - t_save0) * 1000.0

    prefill_stats = {
        "prefill_sec": prefill_sec,
        "prefill_tok_per_sec": float(args.tokens) / max(prefill_sec, 1e-9),
        "save_session_ms": save_ms,
        "gpu_kv_bytes": session.gpu_kv_bytes(),
        "host_bytes": session.host_bytes(),
        "blk_disk_bytes": session.blk_disk_bytes(),
        "box_disk_bytes": session.box_disk_bytes(),
        "sbox_disk_bytes": session.sbox_disk_bytes(),
        "disk_bytes": session.disk_bytes(),
        "needle_positions": needle_positions,
    }

    # Explicitly close all NVMe fds and drop references before cold resume benchmark
    session.close()
    del session
    gc.collect()
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()

    return prefill_stats


def run_cold_resume_benchmark(
    args: argparse.Namespace,
    session_dir: Path,
    device: torch.device,
    dtype: torch.dtype,
) -> dict[str, Any]:
    needles_blob = torch.load(session_dir / "bench_needles.pt", map_location="cpu", weights_only=True)
    needle_positions: list[int] = [int(p) for p in needles_blob["needle_positions"]]
    needle_c: torch.Tensor = needles_blob["needle_c"]    # (L, N, d_c)
    needle_pe: torch.Tensor = needles_blob["needle_pe"]  # (L, N, d_pe)

    _sync_device(device)
    t_open0 = time.perf_counter()
    resumed = TorchHorizonMLASession.load_session(
        session_dir,
        device=device,
        dtype=dtype,
        refresh_interval=args.refresh_interval,
        async_prefetch=args.async_prefetch,
        box_scan_device=args.box_scan_device,
        score_device=args.score_device,
        evict_box_page_cache=not args.keep_box_page_cache,
        box_index_mode=args.box_index_mode,
        sbox_top_superboxes=args.sbox_top_superboxes,
        tier_policy=args.tier_policy,
        host_ram_budget_mib=args.host_ram_budget_mib,
        use_o_direct=_parse_use_o_direct(args.use_o_direct),
        unlink_on_close=False,
    )
    for layer in resumed.layers:
        layer.box_top_blocks = args.box_top_blocks
        layer.top_tokens = args.top_tokens
        layer.k_per_query = args.k_per_query
        layer.max_l4_tokens = args.max_l4_tokens
        layer.max_cand_blocks = args.max_cand_blocks
        layer.refresh_interval = args.refresh_interval
        # Disable 1-step-ahead background prefetch during isolated cold-probe TTFT timing so wasted
        # speculative reads are never spawned and discarded between independent cold probes!
        layer.async_prefetch = False
    resumed.assign_refresh_phases(args.refresh_interval)
    _sync_device(device)
    resume_open_ms = (time.perf_counter() - t_open0) * 1000.0

    num_layers = len(resumed)
    total_tokens = resumed.offset
    d_c = resumed[0].d_c
    d_pe = resumed[0].d_pe
    H = args.num_heads
    # Sharp attention scaling matching absorbed MLA dot products over unit-RMS vectors
    attn_scale = 1.0 / math.sqrt(float(d_c + d_pe)) * 4.0

    q_gen = torch.Generator(device="cpu")
    q_gen.manual_seed(args.seed + 999)

    per_needle_results: list[dict[str, Any]] = []
    exact_needle_hits = 0
    exact_span_hits = 0
    total_probes = len(needle_positions) * num_layers

    for ni, pos in enumerate(needle_positions):
        # Build multi-head queries per layer: head 0 targets planted needle `ni`,
        # heads 1..H-1 are random distractor queries (realistic multi-head load!).
        layer_q_abs: list[torch.Tensor] = []
        layer_q_pe: list[torch.Tensor] = []
        for li in range(num_layers):
            qa = torch.randn((H, 1, d_c), generator=q_gen, dtype=torch.float32)
            qp = torch.randn((H, 1, d_pe), generator=q_gen, dtype=torch.float32)
            qa = F.normalize(qa, dim=-1) * math.sqrt(float(d_c))
            qp = F.normalize(qp, dim=-1) * math.sqrt(float(d_pe))
            qa[0, 0] = needle_c[li, ni]
            qp[0, 0] = needle_pe[li, ni]
            layer_q_abs.append(qa.to(device=device, dtype=dtype))
            layer_q_pe.append(qp.to(device=device, dtype=dtype))

        # Force fresh cold NVMe scan on every needle probe
        for layer in resumed:
            layer._drain_prefetch()
            layer._dec_c = None
            layer._dec_pe = None
            layer._dec_pos = None
            layer._dec_age = 0

        _sync_device(device)
        t_q0 = time.perf_counter()

        selected_payload_total = 0
        selected_dtype_total = 0
        pcie_kv_int8_total = 0
        pcie_kv_dtype_total = 0
        pcie_h2d_total = 0
        nvme_box_total = 0
        nvme_blk_total = 0
        cold_sel_total = 0
        prune_ratios: list[float] = []
        layer_needle_ok = 0
        layer_span_ok = 0
        cos_sims: list[float] = []

        expected_span = set(range(pos - 1, pos + 5))  # [-1..+4] contiguous span

        for li in range(num_layers):
            layer = resumed[li]
            K_c, K_pe, K_pos = layer.fetch_active_latents(
                layer_q_abs[li],
                layer_q_pe[li],
                query_l4=True,
                return_positions=True,
            )
            out_lat = torch_mla_absorbed_attention(
                layer_q_abs[li],
                layer_q_pe[li],
                K_c,
                K_pe,
                scale=attn_scale,
                mask=None,
            )

            st = layer.last_query_stats
            selected_payload_total += int(st.get("selected_payload_bytes", 0))
            selected_dtype_total += int(st.get("selected_dtype_bytes", 0))
            pcie_kv_int8_total += int(st.get("pcie_kv_int8_bytes", 0))
            pcie_kv_dtype_total += int(st.get("pcie_kv_dtype_bytes", 0))
            pcie_h2d_total += int(st.get("pcie_total_h2d_bytes", 0))
            nvme_box_total += int(st.get("nvme_box_bytes_read", 0))
            nvme_blk_total += int(st.get("nvme_blk_bytes_read", 0))
            cold_sel_total += int(st.get("n_cold_selected", 0))
            prune_ratios.append(float(st.get("prune_ratio", 0.0)))

            pos_set = set(K_pos.cpu().tolist())
            if pos in pos_set:
                layer_needle_ok += 1
                exact_needle_hits += 1
            if expected_span.issubset(pos_set):
                layer_span_ok += 1
                exact_span_hits += 1

            # Verify head-0 absorbed attention output locks onto the planted needle vector
            target_v = needle_c[li, ni].to(torch.float32)
            got_v = out_lat[0, 0].detach().to(device="cpu", dtype=torch.float32)
            cos = float(F.cosine_similarity(got_v.unsqueeze(0), target_v.unsqueeze(0)).item())
            cos_sims.append(cos)

        _sync_device(device)
        query_ms = (time.perf_counter() - t_q0) * 1000.0

        per_needle_results.append(
            {
                "needle_idx": ni,
                "pos": pos,
                "depth_pct": round(100.0 * pos / max(1, total_tokens), 2),
                "cross_block_boundary": ((pos - resumed[0].sink) % resumed[0].box_block_size)
                == (resumed[0].box_block_size - 1),
                "query_ms_all_layers": round(query_ms, 3),
                "layers_needle_found": layer_needle_ok,
                "layers_span_found": layer_span_ok,
                "mean_head0_cosine": round(float(np.mean(cos_sims)), 5),
                "mean_prune_ratio": round(float(np.mean(prune_ratios)), 5),
                "avg_cold_tokens_per_layer": round(cold_sel_total / max(1, num_layers), 1),
                "selected_payload_bytes_per_layer": selected_payload_total // max(1, num_layers),
                "selected_payload_bytes_all_layers": selected_payload_total,
                "selected_dtype_bytes_all_layers": selected_dtype_total,
                "pcie_kv_int8_bytes_per_layer": pcie_kv_int8_total // max(1, num_layers),
                "pcie_kv_int8_bytes_all_layers": pcie_kv_int8_total,
                "pcie_kv_dtype_bytes_all_layers": pcie_kv_dtype_total,
                "pcie_total_h2d_bytes_all_layers": pcie_h2d_total,
                "nvme_box_bytes_all_layers": nvme_box_total,
                "nvme_blk_bytes_all_layers": nvme_blk_total,
            }
        )

    hot_kv_bytes = resumed.hot_kv_bytes()
    working_set_bytes = resumed.working_set_bytes()
    gpu_kv_bytes = resumed.gpu_kv_bytes()
    host_bytes = resumed.host_bytes()
    ram_archive_capacity_bytes = resumed.ram_archive_capacity_bytes()
    blk_disk_bytes = resumed.blk_disk_bytes()
    box_disk_bytes = resumed.box_disk_bytes()
    sbox_disk_bytes = resumed.sbox_disk_bytes()
    resident_index_bytes = resumed.resident_index_bytes()
    disk_bytes = resumed.disk_bytes()
    eff_sbox_size = resumed[0].sbox_size if len(resumed) > 0 else 0
    eff_box_index_mode = resumed[0].box_index_mode if len(resumed) > 0 else "disk"
    eff_tier_policy = resumed.tier_policy
    eff_active_tier = resumed.active_tier
    eff_host_ram_budget_mib = resumed.host_ram_budget_mib

    resumed.close()

    dense_fp16_kv_bytes = int(total_tokens * num_layers * (d_c + d_pe) * 2)
    first_query_ms = per_needle_results[0]["query_ms_all_layers"] if per_needle_results else 0.0
    mean_query_ms = (
        float(np.mean([r["query_ms_all_layers"] for r in per_needle_results]))
        if per_needle_results
        else 0.0
    )
    later_query_ms = (
        float(np.mean([r["query_ms_all_layers"] for r in per_needle_results[1:]]))
        if len(per_needle_results) > 1
        else first_query_ms
    )
    mean_nvme_box_read_all = (
        float(np.mean([r["nvme_box_bytes_all_layers"] for r in per_needle_results]))
        if per_needle_results
        else 0.0
    )
    mean_nvme_blk_read_all = (
        float(np.mean([r["nvme_blk_bytes_all_layers"] for r in per_needle_results]))
        if per_needle_results
        else 0.0
    )
    mean_selected_payload_all = (
        float(np.mean([r["selected_payload_bytes_all_layers"] for r in per_needle_results]))
        if per_needle_results
        else 0.0
    )
    mean_selected_payload_layer = mean_selected_payload_all / max(1, num_layers)
    mean_pcie_kv_all = (
        float(np.mean([r["pcie_kv_int8_bytes_all_layers"] for r in per_needle_results]))
        if per_needle_results
        else 0.0
    )
    mean_pcie_kv_layer = mean_pcie_kv_all / max(1, num_layers)
    mean_pcie_h2d_all = (
        float(np.mean([r["pcie_total_h2d_bytes_all_layers"] for r in per_needle_results]))
        if per_needle_results
        else 0.0
    )
    mean_prune = (
        float(np.mean([r["mean_prune_ratio"] for r in per_needle_results]))
        if per_needle_results
        else 0.0
    )
    mean_cos = (
        float(np.mean([r["mean_head0_cosine"] for r in per_needle_results]))
        if per_needle_results
        else 0.0
    )
    is_cuda = device.type == "cuda"

    return {
        "benchmark_kind": "synthetic_absorbed_mla_lookup",
        "device": str(device),
        "dtype": str(dtype).replace("torch.", ""),
        "tokens": total_tokens,
        "layers": num_layers,
        "kv_lora_rank": d_c,
        "qk_rope_head_dim": d_pe,
        "num_heads": H,
        "box_block_size": args.box_block_size,
        "sbox_size": eff_sbox_size,
        "box_index_mode": eff_box_index_mode,
        "tier_policy": eff_tier_policy,
        "active_tier": eff_active_tier,
        "host_ram_budget_mib": eff_host_ram_budget_mib,
        "refresh_interval": args.refresh_interval,
        "async_prefetch": bool(args.async_prefetch),
        "evict_box_page_cache": not args.keep_box_page_cache,
        "dense_fp16_session_mib": round(dense_fp16_kv_bytes / (1024**2), 2),
        "hot_kv_bytes": hot_kv_bytes,
        "working_set_bytes": working_set_bytes,
        "resident_index_bytes": resident_index_bytes,
        "resident_index_mib": round(resident_index_bytes / (1024**2), 3),
        "gpu_kv_bytes": gpu_kv_bytes,
        "gpu_kv_vram_mib": round(gpu_kv_bytes / (1024**2), 3),
        "gpu_kv_compression_x": round(dense_fp16_kv_bytes / max(1, gpu_kv_bytes), 2),
        "host_ram_mib": round(host_bytes / (1024**2), 6),
        "host_ram_bytes": host_bytes,
        "ram_archive_capacity_mib": round(ram_archive_capacity_bytes / (1024**2), 6),
        "ram_archive_capacity_bytes": ram_archive_capacity_bytes,
        "nvme_blk_mib": round(blk_disk_bytes / (1024**2), 2),
        "nvme_box_mib": round(box_disk_bytes / (1024**2), 2),
        "nvme_sbox_mib": round(sbox_disk_bytes / (1024**2), 2),
        "nvme_total_mib": round(disk_bytes / (1024**2), 2),
        "resume_open_ms": round(resume_open_ms, 3),
        "cold_first_query_ms": round(first_query_ms, 3),
        "later_queries_mean_ms": round(later_query_ms, 3),
        "cold_session_ttft_ms": round(resume_open_ms + first_query_ms, 3),
        "mean_query_ms": round(mean_query_ms, 3),
        "mean_nvme_box_read_mib_all_layers": round(mean_nvme_box_read_all / (1024**2), 3),
        "mean_nvme_blk_read_mib_all_layers": round(mean_nvme_blk_read_all / (1024**2), 3),
        "selected_payload_bytes_all_layers": int(round(mean_selected_payload_all)),
        "selected_payload_kib_per_layer": round(mean_selected_payload_layer / 1024.0, 2),
        "selected_payload_mib_all_layers": round(mean_selected_payload_all / (1024**2), 4),
        "selected_payload_reduction_vs_full_reload_x": round(
            dense_fp16_kv_bytes / max(1.0, mean_selected_payload_all), 1
        ),
        "pcie_kv_kib_per_layer": round(mean_pcie_kv_layer / 1024.0, 2) if is_cuda else 0.0,
        "pcie_kv_mib_all_layers": round(mean_pcie_kv_all / (1024**2), 4) if is_cuda else 0.0,
        "pcie_total_h2d_mib_all_layers": round(mean_pcie_h2d_all / (1024**2), 4) if is_cuda else 0.0,
        "pcie_reduction_vs_full_reload_x": (
            round(dense_fp16_kv_bytes / max(1.0, mean_pcie_h2d_all), 1)
            if (is_cuda and mean_pcie_h2d_all > 0)
            else 0.0
        ),
        "mean_box_prune_ratio": round(mean_prune, 5),
        "needle_accuracy_pct": round(100.0 * exact_needle_hits / max(1, total_probes), 2),
        "needle_hits": f"{exact_needle_hits}/{total_probes}",
        "cross_block_span_accuracy_pct": round(100.0 * exact_span_hits / max(1, total_probes), 2),
        "cross_block_span_hits": f"{exact_span_hits}/{total_probes}",
        "mean_head0_cosine": round(mean_cos, 5),
        "needles": per_needle_results,
    }


def run_sustained_decode_benchmark(
    args: argparse.Namespace,
    session_dir: Path,
    device: torch.device,
    dtype: torch.dtype,
) -> dict[str, Any]:
    """Compare sustained multi-step L==1 decode latency (p50/p95/p99/max) for:
      1. `sync_unstaggered`: all layers refresh synchronously on the same step (phase=0, async_prefetch=False)
      2. `staggered_async`: staggered per-layer refresh phases + double-buffered async NVMe prefetch
    """
    n_steps = int(args.sustained_decode_steps)
    needles_blob = torch.load(session_dir / "bench_needles.pt", map_location="cpu", weights_only=True)
    needle_positions: list[int] = [int(p) for p in needles_blob["needle_positions"]]
    needle_c: torch.Tensor = needles_blob["needle_c"]    # (L, N, d_c)
    needle_pe: torch.Tensor = needles_blob["needle_pe"]  # (L, N, d_pe)

    num_layers = int(needle_c.shape[0])
    d_c = int(needle_c.shape[2])
    d_pe = int(needle_pe.shape[2])
    H = args.num_heads
    attn_scale = 1.0 / math.sqrt(float(d_c + d_pe)) * 4.0

    # Prebuild deterministic multi-head query pool (1 set per planted needle) for O(1) benchmark RAM
    q_gen = torch.Generator(device="cpu")
    q_gen.manual_seed(args.seed + 4242)
    query_pool_abs: list[list[torch.Tensor]] = []
    query_pool_pe: list[list[torch.Tensor]] = []
    for ni in range(len(needle_positions)):
        per_l_abs: list[torch.Tensor] = []
        per_l_pe: list[torch.Tensor] = []
        for li in range(num_layers):
            qa = torch.randn((H, 1, d_c), generator=q_gen, dtype=torch.float32)
            qp = torch.randn((H, 1, d_pe), generator=q_gen, dtype=torch.float32)
            qa = F.normalize(qa, dim=-1) * math.sqrt(float(d_c))
            qp = F.normalize(qp, dim=-1) * math.sqrt(float(d_pe))
            qa[0, 0] = needle_c[li, ni]
            qp[0, 0] = needle_pe[li, ni]
            per_l_abs.append(qa.to(device=device, dtype=dtype))
            per_l_pe.append(qp.to(device=device, dtype=dtype))
        query_pool_abs.append(per_l_abs)
        query_pool_pe.append(per_l_pe)

    # Prebuild tiny deterministic 1-token incoming KV stream (reused cyclically across steps)
    tok_gen = torch.Generator(device="cpu")
    tok_gen.manual_seed(args.seed + 7777)
    ring_k = 32
    new_c_pool = [
        torch.randn((1, d_c), generator=tok_gen, dtype=torch.float32).to(device=device, dtype=dtype)
        for _ in range(ring_k)
    ]
    new_pe_pool = [
        torch.randn((1, d_pe), generator=tok_gen, dtype=torch.float32).to(device=device, dtype=dtype)
        for _ in range(ring_k)
    ]

    def _run_mode(*, staggered: bool, async_prefetch: bool) -> dict[str, Any]:
        sess = TorchHorizonMLASession.load_session(
            session_dir,
            device=device,
            dtype=dtype,
            refresh_interval=args.refresh_interval,
            async_prefetch=async_prefetch,
            box_scan_device=args.box_scan_device,
            score_device=args.score_device,
            evict_box_page_cache=not args.keep_box_page_cache,
            box_index_mode=args.box_index_mode,
            sbox_top_superboxes=args.sbox_top_superboxes,
            tier_policy=args.tier_policy,
            host_ram_budget_mib=args.host_ram_budget_mib,
            use_o_direct=_parse_use_o_direct(args.use_o_direct),
            unlink_on_close=False,
        )
        try:
            for layer in sess.layers:
                layer.box_top_blocks = args.box_top_blocks
                layer.top_tokens = args.top_tokens
                layer.k_per_query = args.k_per_query
                layer.max_l4_tokens = args.max_l4_tokens
                layer.max_cand_blocks = args.max_cand_blocks
                layer.refresh_interval = args.refresh_interval
                layer.async_prefetch = async_prefetch
                layer._drain_prefetch()
                layer._dec_c = None
                layer._dec_pe = None
                layer._dec_pos = None
                layer._dec_age = 0
                if not staggered:
                    layer.refresh_phase = 0
            if staggered:
                sess.assign_refresh_phases(args.refresh_interval)

            # Warm-up step (t = 0): initial cold working-set fill across all layers
            _sync_device(device)
            t_w0 = time.perf_counter()
            for li in range(num_layers):
                layer = sess[li]
                K_c, K_pe = layer.fetch_active_latents(
                    query_pool_abs[0][li],
                    query_pool_pe[0][li],
                    new_c_pool[0],
                    new_pe_pool[0],
                    query_l4=True,
                )
                _ = torch_mla_absorbed_attention(
                    query_pool_abs[0][li],
                    query_pool_pe[0][li],
                    K_c,
                    K_pe,
                    scale=attn_scale,
                    mask=None,
                )
                layer.update(new_c_pool[0], new_pe_pool[0])
            _sync_device(device)
            warmup_ms = (time.perf_counter() - t_w0) * 1000.0

            # Measure N sustained steady-state L == 1 decode steps
            step_ms: list[float] = []
            max_layers_refreshed_per_step = 0
            needle_hits = 0
            needle_checks = 0
            hold_len = max(2 * args.refresh_interval, 1)

            for step in range(1, n_steps + 1):
                ni = (step // hold_len) % len(needle_positions)
                target_pos = needle_positions[ni]
                in_steady_window = (step % hold_len) >= (args.refresh_interval + 1)
                c_in = new_c_pool[step % ring_k]
                pe_in = new_pe_pool[step % ring_k]
                before_ref = [layer._refresh_count for layer in sess.layers]

                _sync_device(device)
                t_s0 = time.perf_counter()
                step_pos_checks: list[torch.Tensor] = []
                for li in range(num_layers):
                    layer = sess[li]
                    if in_steady_window:
                        K_c, K_pe, K_pos = layer.fetch_active_latents(
                            query_pool_abs[ni][li],
                            query_pool_pe[ni][li],
                            c_in,
                            pe_in,
                            query_l4=True,
                            return_positions=True,
                        )
                        step_pos_checks.append(K_pos)
                    else:
                        K_c, K_pe = layer.fetch_active_latents(
                            query_pool_abs[ni][li],
                            query_pool_pe[ni][li],
                            c_in,
                            pe_in,
                            query_l4=True,
                        )
                    _ = torch_mla_absorbed_attention(
                        query_pool_abs[ni][li],
                        query_pool_pe[ni][li],
                        K_c,
                        K_pe,
                        scale=attn_scale,
                        mask=None,
                    )
                    layer.update(c_in, pe_in)
                _sync_device(device)
                step_ms.append((time.perf_counter() - t_s0) * 1000.0)
                # Verify needle recall strictly OUTSIDE the timed decode loop (zero D2H sync contamination!)
                for K_pos in step_pos_checks:
                    needle_checks += 1
                    if target_pos in set(K_pos.cpu().tolist()):
                        needle_hits += 1
                refreshed_this_step = sum(
                    1 for li, layer in enumerate(sess.layers) if layer._refresh_count > before_ref[li]
                )
                if refreshed_this_step > max_layers_refreshed_per_step:
                    max_layers_refreshed_per_step = refreshed_this_step

            arr = np.array(step_ms, dtype=np.float64)
            st = sess.stats()
            return {
                "staggered": staggered,
                "async_prefetch": async_prefetch,
                "steps": n_steps,
                "warmup_step_ms": round(warmup_ms, 3),
                "p50_ms": round(float(np.percentile(arr, 50)), 3),
                "p95_ms": round(float(np.percentile(arr, 95)), 3),
                "p99_ms": round(float(np.percentile(arr, 99)), 3),
                "max_ms": round(float(arr.max()), 3),
                "mean_ms": round(float(arr.mean()), 3),
                "max_layers_refreshed_per_step": max_layers_refreshed_per_step,
                "refresh_count": int(st["refresh_count"]),
                "sync_refresh_count": int(st["sync_refresh_count"]),
                "async_prefetch_hits": int(st["async_prefetch_hits"]),
                "async_prefetch_wait_ms": float(st["async_prefetch_wait_ms"]),
                "needle_checks": needle_checks,
                "steady_needle_recall_pct": (
                    round(100.0 * needle_hits / needle_checks, 2) if needle_checks > 0 else None
                ),
            }
        finally:
            sess.close()

    sync_res = _run_mode(staggered=False, async_prefetch=False)
    stag_sync_res = _run_mode(staggered=True, async_prefetch=False)
    async_res = _run_mode(staggered=True, async_prefetch=bool(args.async_prefetch))
    sync_rep = _run_mode(staggered=False, async_prefetch=False)
    return {
        "steps": n_steps,
        "refresh_interval": args.refresh_interval,
        "sync_unstaggered": sync_res,
        "staggered_sync": stag_sync_res,
        "staggered_async": async_res,
        "sync_unstaggered_repeat": sync_rep,
        "p50_speedup_x": round(sync_res["p50_ms"] / max(async_res["p50_ms"], 1e-6), 2),
        "p95_speedup_x": round(sync_res["p95_ms"] / max(async_res["p95_ms"], 1e-6), 2),
        "p99_speedup_x": round(sync_res["p99_ms"] / max(async_res["p99_ms"], 1e-6), 2),
        "max_speedup_x": round(sync_res["max_ms"] / max(async_res["max_ms"], 1e-6), 2),
    }


def _print_summary(
    prefill: dict[str, Any] | None,
    resume: dict[str, Any],
    sustained: dict[str, Any] | None = None,
) -> None:
    is_cuda = str(resume["device"]).startswith("cuda")
    kv_label = "HorizonKV GPU KV VRAM " if is_cuda else "HorizonKV Active KV   "
    print("=" * 84)
    print(
        f"HorizonKV Synthetic Absorbed-MLA Lookup & Cold-Session Resume Benchmark "
        f"({resume['tokens']:,} tok x {resume['layers']}L, r_kv={resume['kv_lora_rank']}, "
        f"d_pe={resume['qk_rope_head_dim']}, H={resume['num_heads']}, {resume['device']}/{resume['dtype']})"
    )
    print("=" * 84)
    if prefill is not None:
        print(
            f"  Prefill + NVMe stream : {prefill['prefill_sec']:.2f} s "
            f"({prefill['prefill_tok_per_sec']:,.1f} tok/s), save_session={prefill['save_session_ms']:.2f} ms"
        )
    print(f"  Dense fp16 Full KV    : {resume['dense_fp16_session_mib']:,.2f} MiB")
    print(
        f"  {kv_label}: {resume['gpu_kv_vram_mib']:.3f} MiB "
        f"({resume['gpu_kv_compression_x']:,.1f}x compression, strictly O(1)!)"
    )
    print(
        f"  Permanent Host RAM    : {resume['host_ram_mib']:.6f} MiB "
        f"({resume['host_ram_bytes']:,} bytes)"
    )
    print(
        f"  NVMe Persistent Disk  : {resume['nvme_total_mib']:,.2f} MiB "
        f"(.blk={resume['nvme_blk_mib']:,.2f} MiB, .box={resume['nvme_box_mib']:,.2f} MiB, "
        f".sbox={resume.get('nvme_sbox_mib', 0.0):,.2f} MiB, sbox_size={resume.get('sbox_size', 0)}, "
        f"index_mode={resume.get('box_index_mode', 'disk')})"
    )
    print("-" * 84)
    print(f"  Cold Session Open     : {resume['resume_open_ms']:.2f} ms (zero cold bytes loaded!)")
    print(
        f"  Cold First / Later Q  : {resume['cold_first_query_ms']:.2f} ms / "
        f"{resume.get('later_queries_mean_ms', resume['mean_query_ms']):.2f} ms across {resume['layers']} layers "
        f"(NVMe index read={resume.get('mean_nvme_box_read_mib_all_layers', 0.0):.2f} MiB/q, "
        f"blk read={resume.get('mean_nvme_blk_read_mib_all_layers', 0.0):.2f} MiB/q)"
    )
    print(f"  Cold-Session TTFT     : {resume['cold_session_ttft_ms']:.2f} ms (open + first query)")
    if is_cuda:
        print(
            f"  PCIe H2D Transferred  : {resume['pcie_total_h2d_mib_all_layers']:.4f} MiB total across "
            f"{resume['layers']}L (selected KV={resume['pcie_kv_kib_per_layer']:.2f} KiB/layer, "
            f"{resume['pcie_reduction_vs_full_reload_x']:,.0f}x less than full reload!)"
        )
    else:
        print(
            f"  Selected KV Payload   : {resume['selected_payload_kib_per_layer']:.2f} KiB/layer "
            f"| {resume['selected_payload_mib_all_layers']:.4f} MiB total across {resume['layers']}L "
            f"({resume['selected_payload_reduction_vs_full_reload_x']:,.0f}x smaller than full KV; "
            f"PCIe H2D=0 B on {resume['device']})"
        )
    print(f"  Box-Bound Prune Ratio : {resume['mean_box_prune_ratio'] * 100.0:.2f}% of B={resume['box_block_size']} blocks skipped")
    print(
        f"  Planted Needle Recall : {resume['needle_hits']} ({resume['needle_accuracy_pct']:.2f}%) "
        f"| Cross-Block [-1..+4] Span: {resume['cross_block_span_hits']} ({resume['cross_block_span_accuracy_pct']:.2f}%)"
    )
    print(f"  Head-0 Output Cosine  : {resume['mean_head0_cosine']:.5f}")
    if sustained is not None:
        s0 = sustained["sync_unstaggered"]
        s1 = sustained["staggered_async"]
        mode_lbl = "Staggered Async" if s1["async_prefetch"] else "Staggered Sync "
        print("-" * 84)
        print(
            f"  Sustained Decode ({sustained['steps']} steps, refresh_interval={sustained['refresh_interval']}):"
        )
        print(
            f"    Sync Unstaggered    : p50={s0['p50_ms']:.2f} ms | p95={s0['p95_ms']:.2f} ms | "
            f"p99={s0['p99_ms']:.2f} ms | max={s0['max_ms']:.2f} ms "
            f"(max_layers/step={s0['max_layers_refreshed_per_step']})"
        )
        print(
            f"    {mode_lbl}     : p50={s1['p50_ms']:.2f} ms | p95={s1['p95_ms']:.2f} ms | "
            f"p99={s1['p99_ms']:.2f} ms | max={s1['max_ms']:.2f} ms "
            f"(max_layers/step={s1['max_layers_refreshed_per_step']}, "
            f"prefetch_hits={s1['async_prefetch_hits']}, wait={s1['async_prefetch_wait_ms']:.2f} ms)"
        )
        print(
            f"    Tail Latency Gain   : p99={sustained['p99_speedup_x']:.2f}x | "
            f"max={sustained['max_speedup_x']:.2f}x | steady needle recall={s1['steady_needle_recall_pct']:.2f}%"
        )
    print("=" * 84)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Synthetic absorbed-MLA lookup & persistent NVMe cold-session resume benchmark (DeepSeek-V2 / V3 / R1 / Kimi-K2 MLA)."
    )
    parser.add_argument("--tokens", type=int, default=610_000, help="Session length in tokens (default: 610000)")
    parser.add_argument("--layers", type=int, default=32, help="Number of MLA layers (default: 32)")
    parser.add_argument("--kv-lora-rank", type=int, default=512, help="Compressed latent dim c_KV (default: 512)")
    parser.add_argument("--qk-rope-head-dim", type=int, default=64, help="Shared RoPE key dim k_pe (default: 64)")
    parser.add_argument("--num-heads", type=int, default=16, help="Number of query heads per layer (default: 16)")
    parser.add_argument("--sink", type=int, default=16, help="L0 attention sink tokens (default: 16)")
    parser.add_argument("--hot-window", type=int, default=512, help="L1_hot chronological ring size (default: 512)")
    parser.add_argument("--chunk-size", type=int, default=16384, help="Prefill write chunk size (default: 16384)")
    parser.add_argument("--box-block-size", type=int, default=16, help="Tokens per NVMe block/box (default: 16)")
    parser.add_argument(
        "--sbox-size",
        type=int,
        default=8,
        help="Level-1 boxes per Level-2 Super-Box (.mla.sbox; default: 8 = 8x smaller Stage-1 scan; 0 = flat .mla.box)",
    )
    parser.add_argument(
        "--box-index-mode",
        type=str,
        default="disk",
        choices=["disk", "ram", "gpu", "auto"],
        help="Where Stage-1 box/sbox index lives: disk (0 B RAM/VRAM), ram (resident host RAM), gpu (resident VRAM), or auto",
    )
    parser.add_argument(
        "--tier-policy",
        type=str,
        default="nvme",
        choices=["nvme", "ram_first", "auto"],
        help="Cold KV tiering policy: nvme (default, 0 B permanent Host RAM), ram_first (RAM up to budget then spill), or auto",
    )
    parser.add_argument(
        "--host-ram-budget-mib",
        type=float,
        default=None,
        help="Total Host RAM budget in MiB across all layers for adaptive tiering (default: None)",
    )
    parser.add_argument(
        "--use-o-direct",
        type=str,
        default="false",
        choices=("false", "true", "auto"),
        help="Linux O_DIRECT page-aligned NVMe I/O: false (default), true, or auto",
    )
    parser.add_argument(
        "--sbox-top-superboxes",
        type=int,
        default=0,
        help="Max Stage-1a Super-Boxes advancing to Level-1 .box verification (0 = auto)",
    )
    parser.add_argument("--box-top-blocks", type=int, default=32, help="Candidate boxes verified per query (default: 32)")
    parser.add_argument("--k-per-query", type=int, default=8, help="Per-head top-K cold tokens (default: 8)")
    parser.add_argument("--top-tokens", type=int, default=64, help="Top cold tokens budget (default: 64)")
    parser.add_argument("--max-l4-tokens", type=int, default=256, help="Hard cap on retrieved cold tokens/layer (default: 256)")
    parser.add_argument("--max-cand-blocks", type=int, default=64, help="Cap on candidate blocks verified/layer (default: 64)")
    parser.add_argument("--refresh-interval", type=int, default=16, help="Decode L4 refresh cadence (default: 16; use 1 for every-step scan)")
    parser.add_argument(
        "--async-prefetch",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable staggered double-buffered async NVMe prefetch during decode (default: enabled; use --no-async-prefetch to disable)",
    )
    parser.add_argument(
        "--sustained-decode-steps",
        type=int,
        default=0,
        help="Optional sustained multi-step L==1 decode steps to compare sync vs staggered async p50/p95/p99/max latency (default: 0 = skip)",
    )
    parser.add_argument("--num-needles", type=int, default=8, help="Number of planted needles across depth (default: 8)")
    parser.add_argument(
        "--session-dir",
        type=Path,
        default=None,
        help="Persistent NVMe directory for session files (default: auto temp dir)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Target device: cuda, cpu, or mps",
    )
    parser.add_argument(
        "--dtype",
        type=str,
        default="bfloat16",
        choices=["bfloat16", "float16", "float32"],
        help="Hot GPU KV storage dtype (default: bfloat16)",
    )
    parser.add_argument(
        "--box-scan-device",
        type=str,
        default="auto",
        choices=["auto", "cpu", "cuda", "device"],
        help="Device for Stage-1 box-bound scanning (default: auto -> cpu on CUDA+NVMe)",
    )
    parser.add_argument(
        "--score-device",
        type=str,
        default="auto",
        choices=["auto", "cpu", "cuda", "device"],
        help="Device for Stage-2 exact int8 candidate verification (default: auto)",
    )
    parser.add_argument(
        "--keep-box-page-cache",
        action="store_true",
        help="Keep .box index warm in OS page cache (sets evict_box_page_cache=False for faster multi-turn reads)",
    )
    parser.add_argument(
        "--skip-prefill",
        action="store_true",
        help="Skip prefill and resume an already persisted --session-dir",
    )
    parser.add_argument(
        "--cleanup",
        action="store_true",
        help="Delete --session-dir after benchmark finishes",
    )
    parser.add_argument("--seed", type=int, default=2026, help="Random seed")
    parser.add_argument("--out", type=Path, default=None, help="Optional JSON receipt output path")
    args = parser.parse_args()

    device = torch.device(args.device)
    dtype = _parse_dtype(args.dtype)

    auto_tmp = args.session_dir is None
    if auto_tmp:
        session_dir = Path(tempfile.mkdtemp(prefix="hkv_torch_mla_bench_"))
    else:
        session_dir = args.session_dir
        session_dir.mkdir(parents=True, exist_ok=True)
    try:
        free_gib = shutil.disk_usage(session_dir).free / (1024**3)
        print(f"Session dir: {session_dir.resolve()} ({free_gib:.1f} GiB free)")
    except OSError:
        print(f"Session dir: {session_dir}")

    try:
        prefill_stats = None
        if not args.skip_prefill:
            prefill_stats = run_prefill_and_save(args, session_dir, device, dtype)

        resume_stats = run_cold_resume_benchmark(args, session_dir, device, dtype)
        sustained_stats = None
        if args.sustained_decode_steps > 0:
            sustained_stats = run_sustained_decode_benchmark(args, session_dir, device, dtype)
        _print_summary(prefill_stats, resume_stats, sustained_stats)

        if args.out is not None:
            import datetime as _dt
            import hashlib as _hl

            root = Path(__file__).resolve().parent.parent
            src_hashes = {}
            for rel in ("horizonkv/torch_mla.py", "scripts/bench_cuda_mla.py"):
                fp = root / rel
                if fp.exists():
                    src_hashes[rel] = _hl.sha256(fp.read_bytes()).hexdigest()[:16]
            args.out.parent.mkdir(parents=True, exist_ok=True)
            hw_prov: dict[str, Any] = {
                "torch_version": torch.__version__,
                "torch_cuda": getattr(torch.version, "cuda", None),
                "torch_hip": getattr(torch.version, "hip", None),
            }
            if device.type == "cuda" and torch.cuda.is_available():
                props = torch.cuda.get_device_properties(device)
                hw_prov["gpu_name"] = props.name
                gcn_arch = getattr(props, "gcnArchName", None)
                if gcn_arch:
                    hw_prov["gpu_arch"] = gcn_arch
            receipt = {
                "provenance": {
                    "timestamp_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(),
                    "source_sha256": src_hashes,
                    "argv": list(sys.argv),
                    **hw_prov,
                    "methodology_note": (
                        "Synthetic absorbed-MLA lookup microbenchmark: isotropic N(0,1) background latents, "
                        "1.4x RMSNorm needles (~33.6 sigma SNR), zero Transformer layer compute."
                    ),
                },
                "prefill": prefill_stats,
                "cold_resume": resume_stats,
            }
            if sustained_stats is not None:
                receipt["sustained_decode"] = sustained_stats
            args.out.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
            print(f"Saved receipt to {args.out}")
    finally:
        if auto_tmp or args.cleanup:
            shutil.rmtree(session_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
