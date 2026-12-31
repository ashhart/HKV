"""Unit test suite for `horizonkv.vllm_connector` (vLLM v1 KVConnector).

CPU-only by default (`device="cpu"`), plus `test_vllm_connector_mps_multilayer_roundtrip`
which exercises Apple Silicon MPS when `torch.backends.mps.is_available()` (falling back to CPU).
"""

from __future__ import annotations

import json
import math
import re
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
import torch.nn.functional as F

from horizonkv.torch_mla import torch_mla_absorbed_attention
from horizonkv.vllm_connector import (
    HorizonConnectorMetadata,
    HorizonKVConnector,
    HorizonKVConnectorConfig,
    KVConnectorBase_V1,
    KVConnectorMetadata,
    KVConnectorRole,
    SessionRegistry,
    compute_prefix_hash,
)


@dataclass
class _MockVLLMRequest:
    """Minimal stand-in for vLLM v1 `Request`."""

    request_id: str
    prompt_token_ids: list[int]
    kv_transfer_params: dict[str, str] = field(default_factory=dict)


@dataclass
class _MockKVCacheBlocks:
    """Minimal stand-in for vLLM v1 `KVCacheBlocks`."""

    block_ids: list[int]

    def get_block_ids(self) -> tuple[list[int]]:
        return (self.block_ids,)


def _layer_names(num_layers: int) -> list[str]:
    return [f"model.layers.{i}.self_attn.attn" for i in range(num_layers)]


def _save_multilayer_prefix(
    connector: HorizonKVConnector,
    *,
    request_id: str,
    token_ids: list[int],
    c_per_layer: list[torch.Tensor],
    pe_per_layer: list[torch.Tensor],
    chunk_size: int = 512,
    session_id: str | None = None,
) -> dict:
    """Run the standard vLLM v1 scheduler -> worker save lifecycle for a multi-layer prefix."""
    connector.schedule_save(request_id, token_ids, session_id=session_id)
    meta = connector.build_connector_meta(scheduler_output=None)
    assert isinstance(meta, HorizonConnectorMetadata)
    assert request_id in meta.requests_to_save
    connector.bind_connector_metadata(meta)

    T = int(c_per_layer[0].shape[0])
    names = _layer_names(len(c_per_layer))
    for s0 in range(0, T, chunk_size):
        s1 = min(s0 + chunk_size, T)
        for li, lname in enumerate(names):
            connector.save_kv_layer(
                lname,
                (c_per_layer[li][s0:s1], pe_per_layer[li][s0:s1]),
                attn_metadata={"request_id": request_id},
            )
    telemetry = connector.wait_for_save()
    connector.clear_connector_metadata()
    return telemetry


# ---------------------------------------------------------------------------
# Test 1: Content-addressed prefix save -> 0 B Host RAM, disk > 0, registry.json
# ---------------------------------------------------------------------------


def test_1_content_addressed_prefix_save_zero_host_ram(tmp_path: Path):
    """Content-addressed save via `save_kv_layer` + `wait_for_save` persists NVMe blocks,
    atomic metadata (`meta.json`, `state.npz`, `session_index.json`), and `registry.json`
    at literally `0 B` Host RAM."""
    torch.manual_seed(101)
    nvme_dir = tmp_path / "nvme_store"
    d_c, d_pe, num_layers = 64, 16, 2
    sink, hot_window, box_B = 16, 128, 16
    T = 1024  # n_cold = 1024 - 16 - 128 = 880 (= 55 * 16 -> exact B=16 alignment!)

    cfg = HorizonKVConnectorConfig(
        nvme_dir=nvme_dir,
        kv_lora_rank=d_c,
        qk_rope_head_dim=d_pe,
        num_layers=num_layers,
        box_block_size=box_B,
        box_top_blocks=16,
        top_tokens=64,
        hot_window=hot_window,
        sink=sink,
        device="cpu",
        dtype=torch.bfloat16,
    )

    token_ids = list(range(1000, 1000 + T))
    c_layers = [torch.randn((T, d_c), dtype=torch.bfloat16) for _ in range(num_layers)]
    pe_layers = [torch.randn((T, d_pe), dtype=torch.bfloat16) for _ in range(num_layers)]

    with HorizonKVConnector(cfg, role=KVConnectorRole.WORKER) as conn:
        assert isinstance(conn, KVConnectorBase_V1)
        telemetry = _save_multilayer_prefix(
            conn,
            request_id="req-save-1",
            token_ids=token_ids,
            c_per_layer=c_layers,
            pe_per_layer=pe_layers,
            chunk_size=256,
        )

        # Strict 0 B Host RAM (both pre-close during aligned NVMe streaming and post-close!)
        assert telemetry["sessions_saved"] == 1
        assert telemetry["pre_close_host_bytes"] == 0
        assert telemetry["host_bytes"] == 0
        assert telemetry["nvme_bytes"] > 0
        assert telemetry["save_ms"] >= 0.0
        assert conn.host_bytes() == 0
        assert conn.disk_bytes() == telemetry["nvme_bytes"]
        assert conn.disk_bytes() > 0

        expected_hash = compute_prefix_hash(
            token_ids,
            chunk_size=cfg.prefix_chunk_size,
            model_id=cfg.model_id,
            kv_dtype=cfg.dtype,
            tp_rank=cfg.tp_rank,
            pp_rank=cfg.pp_rank,
            kv_lora_rank=cfg.kv_lora_rank,
            qk_rope_head_dim=cfg.qk_rope_head_dim,
            num_layers=cfg.num_layers,
            lora_id=cfg.lora_id,
            mm_hash=cfg.mm_hash,
        )
        saved_info = telemetry["sessions"]["req-save-1"]
        assert saved_info["prefix_hash"] == expected_hash
        assert saved_info["num_tokens"] == T

        # Verify atomic registry.json + all persisted session files on NVMe
        reg_path = nvme_dir / "registry.json"
        assert reg_path.is_file()
        assert (nvme_dir / ".registry.lock").is_file()
        reg_json = json.loads(reg_path.read_text(encoding="utf-8"))
        assert expected_hash in reg_json["prefix_hash_to_session_dir"]
        assert expected_hash in reg_json["sessions"]

        sdir = Path(saved_info["session_dir"])
        assert re.fullmatch(
            rf"{expected_hash[:16]}_tp{cfg.tp_rank}_pp{cfg.pp_rank}_[0-9a-f]{{12}}", sdir.name
        ), f"Expected unique rank-namespaced UUID staging dir name, got {sdir.name!r}"
        assert (sdir / "meta.json").is_file()
        assert (sdir / "state.npz").is_file()
        assert (sdir / "session_index.json").is_file()
        for li in range(num_layers):
            assert (sdir / f"layer_{li:03d}.mla.blk").is_file()
            assert (sdir / f"layer_{li:03d}.mla.box").is_file()

        # Verify no temporary atomic-write artifacts leaked
        assert not list(nvme_dir.rglob("*.tmp"))


# ---------------------------------------------------------------------------
# Test 2: Cold session lookup on brand-new connector (server restart simulation)
# ---------------------------------------------------------------------------


def test_2_cold_session_lookup_after_server_restart(tmp_path: Path):
    """Simulate a full server restart / cold agent return: save with Connector A,
    close A completely, instantiate fresh Connector B, and verify exact prefix matching."""
    torch.manual_seed(202)
    nvme_dir = tmp_path / "nvme_restart"
    d_c, d_pe, num_layers = 64, 16, 2
    T = 2048

    cfg = HorizonKVConnectorConfig(
        nvme_dir=nvme_dir,
        kv_lora_rank=d_c,
        qk_rope_head_dim=d_pe,
        num_layers=num_layers,
        box_block_size=16,
        hot_window=256,
        sink=16,
        device="cpu",
        dtype=torch.bfloat16,
    )
    prefix_tokens = [((i * 131 + 7) % 32000) for i in range(T)]
    c_layers = [torch.randn((T, d_c), dtype=torch.bfloat16) for _ in range(num_layers)]
    pe_layers = [torch.randn((T, d_pe), dtype=torch.bfloat16) for _ in range(num_layers)]

    # Process A: prefill & save, then shut down completely
    with HorizonKVConnector(cfg, role=KVConnectorRole.WORKER) as conn_a:
        tel = _save_multilayer_prefix(
            conn_a,
            request_id="agent-turn-1",
            token_ids=prefix_tokens,
            c_per_layer=c_layers,
            pe_per_layer=pe_layers,
            session_id="agent-session-alpha",
        )
        assert tel["host_bytes"] == 0

    # Process B: brand-new scheduler connector after server restart
    with HorizonKVConnector(cfg, role=KVConnectorRole.SCHEDULER) as conn_b:
        # 1. Exact prompt match MUST leave at least 1 uncomputed token for vLLM forward step
        matched_exact, load_async = conn_b.get_num_new_matched_tokens(
            "cold-req-1", prefix_tokens, num_computed_tokens=0
        )
        assert matched_exact == T - 1
        assert load_async is False

        # 2. Returning agent with 64 new follow-up tokens appended to the 2,048-token prefix
        followup_tokens = prefix_tokens + [99000 + i for i in range(64)]
        matched_prefix, followup_async = conn_b.get_num_new_matched_tokens(
            "cold-req-2", followup_tokens, num_computed_tokens=0
        )
        assert matched_prefix == T
        assert followup_async is False

        # 3. Partial local GPU prefix hit (512 already computed -> 1,536 new external tokens)
        matched_delta, delta_async = conn_b.get_num_new_matched_tokens(
            "cold-req-3", followup_tokens, num_computed_tokens=512
        )
        assert matched_delta == T - 512
        assert delta_async is False

        # 4. Completely unrelated prompt -> 0 matched tokens (even if session_id matches!)
        unrelated = [50000 + i for i in range(T)]
        matched_miss, miss_async = conn_b.get_num_new_matched_tokens(
            "cold-req-miss", unrelated, num_computed_tokens=0, session_id="agent-session-alpha"
        )
        assert matched_miss == 0
        assert miss_async is False

        # 5. Native vLLM Request object + KVCacheBlocks + build_connector_meta lifecycle
        mock_req = _MockVLLMRequest(request_id="vllm-req-1", prompt_token_ids=followup_tokens)
        matched_vllm, vllm_async = conn_b.get_num_new_matched_tokens(mock_req, 0)
        assert matched_vllm == T
        assert vllm_async is False

        blocks = _MockKVCacheBlocks(block_ids=list(range(T // 16)))
        conn_b.update_state_after_alloc(mock_req, blocks, num_external_tokens=matched_vllm)
        meta = conn_b.build_connector_meta(scheduler_output=None)
        assert isinstance(meta, KVConnectorMetadata)
        assert isinstance(meta, HorizonConnectorMetadata)
        assert "vllm-req-1" in meta.requests_to_load
        spec = meta.requests_to_load["vllm-req-1"]
        assert spec.num_external_tokens == T
        assert spec.num_computed_tokens == 0
        assert spec.mode == "full_restore"
        assert spec.session_id == "agent-session-alpha"
        assert len(spec.block_ids) == T // 16


# ---------------------------------------------------------------------------
# Test 3: Worker-side dc_box_demand load on planted needles across 4,096 cold tokens
# ---------------------------------------------------------------------------


def test_3_dc_box_demand_load_planted_needles_4096_cold_tokens(tmp_path: Path):
    """Plant needles across 4,096 cold NVMe tokens (256 B=16 blocks), cold-resume in
    `mode="dc_box_demand"`, and verify:
      - >90% NVMe blocks pruned
      - `pcie_bytes_transferred` < 5% of full reload
      - 0 B Host RAM
      - Exact needle attention output parity (`cos > 0.999`) vs dense full-context attention."""
    torch.manual_seed(303)
    nvme_dir = tmp_path / "nvme_dc_box"
    d_c, d_pe, num_layers = 128, 32, 2
    sink, hot_window, box_B = 16, 512, 16
    n_cold_target = 4096  # exact 256 packed B=16 NVMe blocks!
    T = sink + n_cold_target + hot_window  # 4,624 total tokens
    H = 4

    # Plant 4 deep cold needles deliberately spanning B=16 block boundaries
    needle_positions = [
        sink + 12 * box_B + 15,   # last slot of block 12 -> +1..+4 crosses into block 13
        sink + 85 * box_B + 0,    # first slot of block 85 -> -1 crosses into block 84
        sink + 160 * box_B + 15,  # last slot of block 160 -> +1..+4 crosses into block 161
        sink + 230 * box_B + 14,  # penultimate slot of block 230 -> +2..+4 crosses into block 231
    ]

    c_layers: list[torch.Tensor] = []
    pe_layers: list[torch.Tensor] = []
    needles_c: list[torch.Tensor] = []
    needles_pe: list[torch.Tensor] = []

    for _ in range(num_layers):
        nc = F.normalize(torch.randn((len(needle_positions), d_c)), dim=-1) * math.sqrt(d_c)
        np_ = F.normalize(torch.randn((len(needle_positions), d_pe)), dim=-1) * math.sqrt(d_pe)
        c_stream = torch.randn((T, d_c), dtype=torch.float32) * 0.6
        pe_stream = torch.randn((T, d_pe), dtype=torch.float32) * 0.6
        for ni, pos in enumerate(needle_positions):
            c_stream[pos] = nc[ni] * 2.0
            pe_stream[pos] = np_[ni] * 2.0
        c_layers.append(c_stream)
        pe_layers.append(pe_stream)
        needles_c.append(nc)
        needles_pe.append(np_)

    token_ids = [20000 + i for i in range(T)]

    save_cfg = HorizonKVConnectorConfig(
        nvme_dir=nvme_dir,
        kv_lora_rank=d_c,
        qk_rope_head_dim=d_pe,
        num_layers=num_layers,
        box_block_size=box_B,
        box_top_blocks=8,
        top_tokens=32,
        k_per_query=4,
        max_cand_blocks=16,
        max_l4_tokens=96,
        hot_window=hot_window,
        sink=sink,
        mode="dc_box_demand",
        allow_external_demand_attention=True,
        device="cpu",
        dtype=torch.bfloat16,
    )

    with HorizonKVConnector(save_cfg, role=KVConnectorRole.WORKER) as writer:
        tel = _save_multilayer_prefix(
            writer,
            request_id="req-4k-cold",
            token_ids=token_ids,
            c_per_layer=[c.to(torch.bfloat16) for c in c_layers],
            pe_per_layer=[p.to(torch.bfloat16) for p in pe_layers],
            chunk_size=512,
        )
        assert tel["pre_close_host_bytes"] == 0
        assert tel["host_bytes"] == 0

    # Cold worker restart & demand-paged DC-Box retrieval (resuming with 1 new follow-up token)
    resume_tokens = token_ids + [99999]
    with HorizonKVConnector(save_cfg, role=KVConnectorRole.WORKER) as worker:
        matched, load_async = worker.get_num_new_matched_tokens(
            "req-resume", resume_tokens, num_computed_tokens=0
        )
        assert matched == T
        assert load_async is False
        worker.update_state_after_alloc("req-resume", blocks=None, num_external_tokens=matched)
        meta = worker.build_connector_meta(scheduler_output=None)
        worker.bind_connector_metadata(meta)

        load_info = worker.start_load_kv(forward_context=None)
        assert load_info["requests_loaded"] == 1
        assert load_info["host_bytes"] == 0
        assert worker.host_bytes() == 0

        attn_scale = 4.0 / math.sqrt(float(d_c + d_pe))
        names = _layer_names(num_layers)

        for li, lname in enumerate(names):
            for ni, pos in enumerate(needle_positions):
                q_abs = F.normalize(torch.randn((H, 1, d_c)), dim=-1) * math.sqrt(d_c)
                q_pe = F.normalize(torch.randn((H, 1, d_pe)), dim=-1) * math.sqrt(d_pe)
                q_abs[0, 0] = needles_c[li][ni]
                q_pe[0, 0] = needles_pe[li][ni]

                c_kv, k_pe, positions, stats = worker.wait_for_layer_load(
                    lname,
                    q_nope_abs=q_abs.to(torch.bfloat16),
                    q_pe=q_pe.to(torch.bfloat16),
                )

                # 1. >90% NVMe blocks pruned across 256 cold blocks
                assert stats["mode"] == "dc_box_demand"
                assert stats["n_cold"] == n_cold_target
                assert stats["n_total_blocks"] == n_cold_target // box_B
                assert stats["prune_ratio"] > 0.90, (
                    f"Expected >90% NVMe blocks pruned, got {stats['prune_ratio']:.3f} "
                    f"({stats['n_cand_blocks']}/{stats['n_total_blocks']})"
                )

                # 2. Selected cold payload < 5% of full cold reload & honest CPU PCIe=0
                assert stats["pcie_bytes_transferred"] == 0
                assert stats["selected_payload_bytes"] > 0
                assert stats["selected_payload_bytes"] < 0.05 * stats["full_reload_bytes"], (
                    f"Selected payload {stats['selected_payload_bytes']} B >= 5% of "
                    f"full reload {stats['full_reload_bytes']} B"
                )

                # 3. Strictly 0 B Host RAM
                assert stats["host_bytes"] == 0
                assert worker.host_bytes() == 0

                # 4. Needle + cross-block [-1..+4] contiguous span recovered
                pos_set = set(positions.tolist())
                assert set(range(pos - 1, pos + 5)).issubset(pos_set)

                # 5. Exact needle attention output parity (cos > 0.999 vs dense full-context reference!)
                out_dc = torch_mla_absorbed_attention(
                    q_abs.to(torch.bfloat16),
                    q_pe.to(torch.bfloat16),
                    c_kv,
                    k_pe,
                    scale=attn_scale,
                )
                out_dense_ref = torch_mla_absorbed_attention(
                    q_abs,
                    q_pe,
                    c_layers[li],
                    pe_layers[li],
                    scale=attn_scale,
                )
                cos_vs_ref = float(
                    F.cosine_similarity(
                        out_dc[0, 0].float().unsqueeze(0),
                        out_dense_ref[0, 0].float().unsqueeze(0),
                    ).item()
                )
                cos_vs_needle = float(
                    F.cosine_similarity(
                        out_dc[0, 0].float().unsqueeze(0),
                        needles_c[li][ni].unsqueeze(0),
                    ).item()
                )
                assert cos_vs_ref > 0.999, (
                    f"Layer {li} needle {ni} dc_box vs dense attention cos={cos_vs_ref:.6f} <= 0.999"
                )
                assert cos_vs_needle > 0.999, (
                    f"Layer {li} needle {ni} dc_box vs planted needle cos={cos_vs_needle:.6f} <= 0.999"
                )


# ---------------------------------------------------------------------------
# Test 4: full_restore scatter mode into simulated vLLM paged KV tensor
# ---------------------------------------------------------------------------


def test_4_full_restore_scatter_vllm_paged_kv_parity(tmp_path: Path):
    """Verify `mode="full_restore"` scatters persisted NVMe blocks into a non-contiguous
    vLLM paged KV cache tensor `(num_blocks, block_size, d_c + d_pe)` with exact int8
    dequant parity (`cos > 0.999`) and untouched unallocated blocks."""
    torch.manual_seed(404)
    nvme_dir = tmp_path / "nvme_full_restore"
    d_c, d_pe, num_layers = 64, 16, 2
    sink, hot_window, box_B = 16, 128, 16
    block_size = 16
    T = 1024  # 16 sink + 880 cold (55 int8 NVMe blocks) + 128 hot
    num_req_blocks = T // block_size  # 64 blocks
    total_pool_blocks = 96

    cfg = HorizonKVConnectorConfig(
        nvme_dir=nvme_dir,
        kv_lora_rank=d_c,
        qk_rope_head_dim=d_pe,
        num_layers=num_layers,
        box_block_size=box_B,
        vllm_block_size=block_size,
        hot_window=hot_window,
        sink=sink,
        mode="full_restore",
        device="cpu",
        dtype=torch.float32,
    )

    token_ids = [30000 + i for i in range(T)]
    c_orig = [torch.randn((T, d_c), dtype=torch.float32) * 2.0 for _ in range(num_layers)]
    pe_orig = [torch.randn((T, d_pe), dtype=torch.float32) * 2.0 for _ in range(num_layers)]

    with HorizonKVConnector(cfg, role=KVConnectorRole.WORKER) as writer:
        tel = _save_multilayer_prefix(
            writer,
            request_id="req-full-src",
            token_ids=token_ids,
            c_per_layer=c_orig,
            pe_per_layer=pe_orig,
            chunk_size=256,
        )
        assert tel["host_bytes"] == 0
        sdir = Path(tel["sessions"]["req-full-src"]["session_dir"])

    # Also test portable `meta.json` + `state.npz` reload path by removing hot_state.pt/session_meta.json
    # on one pass after verifying the primary path!
    perm = torch.randperm(total_pool_blocks).tolist()
    alloc_block_ids = perm[:num_req_blocks]
    free_block_ids = perm[num_req_blocks:]
    names = _layer_names(num_layers)

    for pass_name in ("native_session_meta", "portable_meta_state_npz"):
        if pass_name == "portable_meta_state_npz":
            (sdir / "session_meta.json").unlink()
            (sdir / "hot_state.pt").unlink()

        kv_caches = {
            lname: torch.zeros((total_pool_blocks, block_size, d_c + d_pe), dtype=torch.float32)
            for lname in names
        }

        with HorizonKVConnector(cfg, role=KVConnectorRole.WORKER) as restorer:
            matched, load_async = restorer.get_num_new_matched_tokens(
                "req-restore", token_ids + [99999], num_computed_tokens=0
            )
            assert matched == T
            assert load_async is False
            restorer.update_state_after_alloc(
                "req-restore", blocks=alloc_block_ids, num_external_tokens=matched
            )
            meta = restorer.build_connector_meta(scheduler_output=None)
            restorer.bind_connector_metadata(meta)

            load_summary = restorer.start_load_kv(
                forward_context={"kv_caches": kv_caches},
                return_restored_tensors=True,
            )
            assert load_summary["requests_loaded"] == 1
            assert load_summary["host_bytes"] == 0

            for li, lname in enumerate(names):
                c_out, pe_out, positions, stats = restorer.wait_for_layer_load(lname)
                assert stats["mode"] == "full_restore"
                assert stats["tokens_restored"] == T
                assert stats["blocks_scattered"] == num_req_blocks
                assert stats["host_bytes"] == 0
                assert stats["pcie_bytes_transferred"] == 0
                assert torch.equal(positions, torch.arange(T, dtype=torch.int32))

                # Unallocated physical blocks must remain untouched
                free_slice = kv_caches[lname][free_block_ids]
                assert float(free_slice.abs().max().item()) == 0.0

                # Reassemble logical token order directly from the scattered vLLM paged KV tensor
                scattered = kv_caches[lname][alloc_block_ids].reshape(T, d_c + d_pe)
                c_paged = scattered[:, :d_c]
                pe_paged = scattered[:, d_c:]
                assert torch.equal(c_paged, c_out)
                assert torch.equal(pe_paged, pe_out)

                # Exact parity on unquantized L0 sinks & L1_hot window
                assert float((c_paged[:sink] - c_orig[li][:sink]).abs().max().item()) < 1e-5
                assert float((c_paged[-hot_window:] - c_orig[li][-hot_window:]).abs().max().item()) < 1e-5

                # Exact int8 dequant parity (cos > 0.999) across ALL cold tokens and full sequence
                cold_slice = slice(sink, T - hot_window)
                cos_c_cold = float(
                    F.cosine_similarity(
                        c_paged[cold_slice].reshape(1, -1), c_orig[li][cold_slice].reshape(1, -1)
                    ).item()
                )
                cos_pe_cold = float(
                    F.cosine_similarity(
                        pe_paged[cold_slice].reshape(1, -1), pe_orig[li][cold_slice].reshape(1, -1)
                    ).item()
                )
                cos_full = float(
                    F.cosine_similarity(
                        scattered.reshape(1, -1),
                        torch.cat([c_orig[li], pe_orig[li]], dim=-1).reshape(1, -1),
                    ).item()
                )
                assert cos_c_cold > 0.999, f"{pass_name} layer {li} cold c_kv cos={cos_c_cold:.6f}"
                assert cos_pe_cold > 0.999, f"{pass_name} layer {li} cold k_pe cos={cos_pe_cold:.6f}"
                assert cos_full > 0.999, f"{pass_name} layer {li} full paged KV cos={cos_full:.6f}"


# ---------------------------------------------------------------------------
# Test 5: Multi-session isolation + evict_session clean disk unlink + TTL
# ---------------------------------------------------------------------------


def test_5_multi_session_isolation_and_evict_session_zero_stray_files(tmp_path: Path):
    """Verify two concurrent sessions remain strictly isolated on NVMe and in `registry.json`,
    and `evict_session` cleanly removes all files with zero stray leftovers."""
    torch.manual_seed(505)
    nvme_dir = tmp_path / "nvme_multi"
    d_c, d_pe, num_layers = 64, 16, 1
    sink, hot_window, box_B = 16, 128, 16
    T = 1024

    cfg = HorizonKVConnectorConfig(
        nvme_dir=nvme_dir,
        kv_lora_rank=d_c,
        qk_rope_head_dim=d_pe,
        num_layers=num_layers,
        box_block_size=box_B,
        box_top_blocks=16,
        top_tokens=64,
        k_per_query=8,
        hot_window=hot_window,
        sink=sink,
        mode="dc_box_demand",
        allow_external_demand_attention=True,
        device="cpu",
        dtype=torch.bfloat16,
    )

    tokens_a = [100 + i for i in range(T)]
    tokens_b = [50000 + i for i in range(T)]

    needle_pos_a = sink + 20 * box_B + 5
    needle_pos_b = sink + 35 * box_B + 11
    needle_c_a = F.normalize(torch.randn((d_c,)), dim=-1) * math.sqrt(d_c)
    needle_pe_a = F.normalize(torch.randn((d_pe,)), dim=-1) * math.sqrt(d_pe)
    needle_c_b = F.normalize(torch.randn((d_c,)), dim=-1) * math.sqrt(d_c)
    needle_pe_b = F.normalize(torch.randn((d_pe,)), dim=-1) * math.sqrt(d_pe)

    c_a = torch.randn((T, d_c), dtype=torch.float32) * 0.5
    pe_a = torch.randn((T, d_pe), dtype=torch.float32) * 0.5
    c_a[needle_pos_a] = needle_c_a * 2.5
    pe_a[needle_pos_a] = needle_pe_a * 2.5

    c_b = torch.randn((T, d_c), dtype=torch.float32) * 0.5
    pe_b = torch.randn((T, d_pe), dtype=torch.float32) * 0.5
    c_b[needle_pos_b] = needle_c_b * 2.5
    pe_b[needle_pos_b] = needle_pe_b * 2.5

    with HorizonKVConnector(cfg, role=KVConnectorRole.WORKER) as conn:
        tel_a = _save_multilayer_prefix(
            conn,
            request_id="req-A",
            token_ids=tokens_a,
            c_per_layer=[c_a.to(torch.bfloat16)],
            pe_per_layer=[pe_a.to(torch.bfloat16)],
            session_id="session-A",
        )
        tel_b = _save_multilayer_prefix(
            conn,
            request_id="req-B",
            token_ids=tokens_b,
            c_per_layer=[c_b.to(torch.bfloat16)],
            pe_per_layer=[pe_b.to(torch.bfloat16)],
            session_id="session-B",
        )
        hash_a = tel_a["sessions"]["req-A"]["prefix_hash"]
        hash_b = tel_b["sessions"]["req-B"]["prefix_hash"]
        dir_a = Path(tel_a["sessions"]["req-A"]["session_dir"])
        dir_b = Path(tel_b["sessions"]["req-B"]["session_dir"])
        assert hash_a != hash_b
        assert dir_a != dir_b
        assert len(conn.list_sessions()) == 2

        # Verify SessionRegistry direct prefix_hash -> session_dir mapping
        reg = SessionRegistry(nvme_dir)
        assert reg.get_session_dir(hash_a) == dir_a
        assert reg.get_session_dir(hash_b) == dir_b

        # Load BOTH sessions simultaneously and verify strict isolation
        m_a, _ = conn.get_num_new_matched_tokens("load-A", tokens_a + [99991], 0)
        m_b, _ = conn.get_num_new_matched_tokens("load-B", tokens_b + [99992], 0)
        assert m_a == T and m_b == T
        conn.update_state_after_alloc("load-A", None, m_a)
        conn.update_state_after_alloc("load-B", None, m_b)
        conn.bind_connector_metadata(conn.build_connector_meta())
        conn.start_load_kv()

        lname = _layer_names(1)[0]
        c_got_a, pe_got_a, pos_a, _ = conn.wait_for_layer_load(
            lname,
            request_id="load-A",
            q_nope_abs=needle_c_a.view(1, 1, d_c).to(torch.bfloat16),
            q_pe=needle_pe_a.view(1, 1, d_pe).to(torch.bfloat16),
        )
        c_got_b, pe_got_b, pos_b, _ = conn.wait_for_layer_load(
            lname,
            request_id="load-B",
            q_nope_abs=needle_c_b.view(1, 1, d_c).to(torch.bfloat16),
            q_pe=needle_pe_b.view(1, 1, d_pe).to(torch.bfloat16),
        )
        assert needle_pos_a in set(pos_a.tolist())
        assert needle_pos_b in set(pos_b.tolist())
        attn_scale = 4.0 / math.sqrt(float(d_c + d_pe))
        out_a = torch_mla_absorbed_attention(
            needle_c_a.view(1, 1, d_c).to(torch.bfloat16),
            needle_pe_a.view(1, 1, d_pe).to(torch.bfloat16),
            c_got_a,
            pe_got_a,
            scale=attn_scale,
        )
        out_b = torch_mla_absorbed_attention(
            needle_c_b.view(1, 1, d_c).to(torch.bfloat16),
            needle_pe_b.view(1, 1, d_pe).to(torch.bfloat16),
            c_got_b,
            pe_got_b,
            scale=attn_scale,
        )
        assert float(F.cosine_similarity(out_a[0, 0].float().unsqueeze(0), needle_c_a.unsqueeze(0))) > 0.999
        assert float(F.cosine_similarity(out_b[0, 0].float().unsqueeze(0), needle_c_b.unsqueeze(0))) > 0.999
        # Cross-similarity between independent random needles must be near zero
        assert abs(float(F.cosine_similarity(out_a[0, 0].float().unsqueeze(0), out_b[0, 0].float().unsqueeze(0)))) < 0.5

        # Evict Session A by prefix_hash (even while open!) -> dir_a unlinked, Session B intact!
        assert conn.evict_session(hash_a) is True
        assert conn.evict_session(hash_a) is False
        assert not dir_a.exists()
        assert dir_b.exists()
        assert len(conn.list_sessions()) == 1
        assert conn.get_num_new_matched_tokens("recheck-A", tokens_a + [99991], 0) == (0, False)
        assert conn.get_num_new_matched_tokens("recheck-B", tokens_b + [99992], 0) == (T, False)

        # Evict Session B by session_id -> ZERO stray session files anywhere under nvme_dir!
        assert conn.evict_session("session-B") is True
        assert not dir_b.exists()
        assert conn.list_sessions() == []
        assert conn.disk_bytes() == 0
        assert conn.host_bytes() == 0
        remaining_paths = sorted(p.relative_to(nvme_dir).as_posix() for p in nvme_dir.rglob("*"))
        assert "registry.json" in remaining_paths
        assert set(remaining_paths).issubset({"registry.json", ".registry.lock"}), (
            f"Stray files left after eviction: {remaining_paths}"
        )

    # Verify optional session_ttl_s expiration & cleanup
    ttl_dir = tmp_path / "nvme_ttl"
    ttl_cfg = HorizonKVConnectorConfig(
        nvme_dir=ttl_dir,
        kv_lora_rank=d_c,
        qk_rope_head_dim=d_pe,
        num_layers=1,
        box_block_size=box_B,
        hot_window=hot_window,
        sink=sink,
        session_ttl_s=0.04,
        device="cpu",
        dtype=torch.bfloat16,
    )
    with HorizonKVConnector(ttl_cfg, role=KVConnectorRole.WORKER) as ttl_conn:
        _save_multilayer_prefix(
            ttl_conn,
            request_id="req-ttl",
            token_ids=tokens_a,
            c_per_layer=[c_a.to(torch.bfloat16)],
            pe_per_layer=[pe_a.to(torch.bfloat16)],
        )
        time.sleep(0.06)
        assert ttl_conn.get_num_new_matched_tokens("req-after-ttl", tokens_a + [99991], 0) == (0, False)
        evicted = ttl_conn.registry.evict_expired()
        assert len(evicted) == 1
        remaining_ttl = sorted(p.relative_to(ttl_dir).as_posix() for p in ttl_dir.rglob("*"))
        assert "registry.json" in remaining_ttl
        assert set(remaining_ttl).issubset({"registry.json", ".registry.lock"})


# ---------------------------------------------------------------------------
# Test 6: Native vLLM v1 object adapters, paged save (`slot_mapping`), & bf16 npz reload
# ---------------------------------------------------------------------------


def test_6_vllm_v1_adapters_paged_slot_mapping_and_bf16_state_npz(tmp_path: Path):
    """Verify native vLLM v1 object adapters (`from_vllm_config`, `SchedulerOutput`,
    `ForwardContext.no_compile_layers`, `slot_mapping` paged save) and bit-exact
    `bfloat16` reload from portable `meta.json` + `state.npz`."""
    torch.manual_seed(606)
    nvme_dir = tmp_path / "nvme_vllm_native"
    d_c, d_pe, num_layers = 64, 16, 2
    sink, hot_window, box_B, block_size = 16, 64, 16, 16
    T = 512  # 16 sink + 432 cold (27 B=16 blocks) + 64 hot

    @dataclass
    class _FakeHFConfig:
        kv_lora_rank: int = d_c
        qk_rope_head_dim: int = d_pe
        num_hidden_layers: int = num_layers

    @dataclass
    class _FakeModelConfig:
        hf_config: _FakeHFConfig = field(default_factory=_FakeHFConfig)
        dtype: torch.dtype = torch.bfloat16
        model: str = "deepseek-ai/DeepSeek-V3"

    @dataclass
    class _FakeCacheConfig:
        block_size: int = 16

    @dataclass
    class _FakeDeviceConfig:
        device_type: str = "cpu"

    @dataclass
    class _FakeKVTransferConfig:
        kv_connector_extra_config: dict = field(
            default_factory=lambda: {
                "nvme_dir": str(nvme_dir),
                "sink": sink,
                "hot_window": hot_window,
                "box_block_size": box_B,
                "mode": "full_restore",
            }
        )

    @dataclass
    class _FakeVllmConfig:
        model_config: _FakeModelConfig = field(default_factory=_FakeModelConfig)
        cache_config: _FakeCacheConfig = field(default_factory=_FakeCacheConfig)
        device_config: _FakeDeviceConfig = field(default_factory=_FakeDeviceConfig)
        kv_transfer_config: _FakeKVTransferConfig = field(default_factory=_FakeKVTransferConfig)

    @dataclass
    class _FakeScheduledNewReq:
        req_id: str
        prompt_token_ids: list[int]
        block_ids: list[int]

    @dataclass
    class _FakeSchedulerOutput:
        scheduled_new_reqs: list[_FakeScheduledNewReq]

    @dataclass
    class _FakeAttnLayer:
        kv_cache: list[torch.Tensor]

    @dataclass
    class _FakeForwardContext:
        no_compile_layers: dict[str, _FakeAttnLayer]
        virtual_engine: int = 0

    token_ids = [70000 + i for i in range(T)]
    num_pool_blocks = 48
    src_block_ids = torch.randperm(num_pool_blocks).tolist()[: T // block_size]
    slot_mapping = torch.tensor(
        [b * block_size + s for b in src_block_ids for s in range(block_size)],
        dtype=torch.long,
    )

    names = _layer_names(num_layers)
    src_paged = {
        lname: torch.randn((num_pool_blocks, block_size, d_c + d_pe), dtype=torch.bfloat16)
        for lname in names
    }
    orig_seq = {
        lname: src_paged[lname].reshape(-1, d_c + d_pe)[slot_mapping].clone()
        for lname in names
    }

    vllm_cfg = _FakeVllmConfig()
    with HorizonKVConnector(vllm_cfg, role=KVConnectorRole.WORKER) as writer:
        assert writer.config.kv_lora_rank == d_c
        assert writer.config.qk_rope_head_dim == d_pe
        assert writer.config.num_layers == num_layers
        assert writer.config.dtype == torch.bfloat16

        sched_out = _FakeSchedulerOutput(
            scheduled_new_reqs=[
                _FakeScheduledNewReq(
                    req_id="vllm-native-save",
                    prompt_token_ids=token_ids,
                    block_ids=src_block_ids,
                )
            ]
        )
        meta = writer.build_connector_meta(sched_out)
        assert "vllm-native-save" in meta.requests_to_save
        writer.bind_connector_metadata(meta)

        for lname in names:
            writer.save_kv_layer(
                lname,
                src_paged[lname],
                attn_metadata={"request_id": "vllm-native-save", "slot_mapping": slot_mapping},
            )
        tel = writer.wait_for_save()
        assert tel["host_bytes"] == 0
        sdir = Path(tel["sessions"]["vllm-native-save"]["session_dir"])

    # Force portable `meta.json` + `state.npz` bfloat16 loader path!
    (sdir / "session_meta.json").unlink()
    (sdir / "hot_state.pt").unlink()

    dst_block_ids = torch.randperm(num_pool_blocks).tolist()[: T // block_size]
    dst_paged = {
        lname: torch.zeros((num_pool_blocks, block_size, d_c + d_pe), dtype=torch.bfloat16)
        for lname in names
    }
    fwd_ctx = _FakeForwardContext(
        no_compile_layers={lname: _FakeAttnLayer(kv_cache=[dst_paged[lname]]) for lname in names},
        virtual_engine=0,
    )

    with HorizonKVConnector(vllm_cfg, role=KVConnectorRole.WORKER) as reader:
        req = _MockVLLMRequest(request_id="vllm-native-load", prompt_token_ids=token_ids + [99999])
        matched, load_async = reader.get_num_new_matched_tokens(req, 0)
        assert matched == T
        assert load_async is False
        reader.update_state_after_alloc(req, _MockKVCacheBlocks(dst_block_ids), matched)
        reader.bind_connector_metadata(reader.build_connector_meta())
        reader.start_load_kv(fwd_ctx)

        for lname in names:
            _, _, _, stats = reader.wait_for_layer_load(lname)
            assert stats["host_bytes"] == 0
            restored = dst_paged[lname][dst_block_ids].reshape(T, d_c + d_pe)
            # Bit-exact bfloat16 preservation on unquantized L0 sinks & L1_hot via uint16 state.npz!
            assert torch.equal(restored[:sink], orig_seq[lname][:sink])
            assert torch.equal(restored[-hot_window:], orig_seq[lname][-hot_window:])
            cos = float(
                F.cosine_similarity(
                    restored.float().reshape(1, -1), orig_seq[lname].float().reshape(1, -1)
                ).item()
            )
            assert cos > 0.999, f"bfloat16 paged save+restore cosine too low: {cos:.6f}"

        reader.clear_connector_metadata()
        finished_async, _ = reader.request_finished(req, dst_block_ids)
        assert finished_async is False
        assert reader.host_bytes() == 0


# ---------------------------------------------------------------------------
# Test 7 (P0 #1): dc_box_demand guard vs full_restore safe default
# ---------------------------------------------------------------------------


def test_7_dc_box_demand_safety_guard_and_default_full_restore(tmp_path: Path):
    """Default mode MUST be `full_restore`; `mode='dc_box_demand'` MUST raise ValueError
    unless `allow_external_demand_attention=True` is explicitly set."""
    nvme_dir = tmp_path / "nvme_guard"
    default_cfg = HorizonKVConnectorConfig(nvme_dir=nvme_dir)
    assert default_cfg.mode == "full_restore"
    assert default_cfg.allow_external_demand_attention is False

    # Constructing connector in default mode succeeds cleanly
    with HorizonKVConnector(default_cfg, role=KVConnectorRole.WORKER) as conn:
        assert conn.config.mode == "full_restore"

    # mode='dc_box_demand' without allow_external_demand_attention=True MUST fail loudly
    unsafe_cfg = HorizonKVConnectorConfig(
        nvme_dir=nvme_dir,
        mode="dc_box_demand",
    )
    assert unsafe_cfg.allow_external_demand_attention is False
    with pytest.raises(ValueError, match="full_restore"):
        HorizonKVConnector(unsafe_cfg, role=KVConnectorRole.WORKER)

    # Explicit opt-in with allow_external_demand_attention=True succeeds cleanly
    opt_in_cfg = HorizonKVConnectorConfig(
        nvme_dir=nvme_dir,
        mode="dc_box_demand",
        allow_external_demand_attention=True,
    )
    with HorizonKVConnector(opt_in_cfg, role=KVConnectorRole.WORKER) as conn:
        assert conn.config.mode == "dc_box_demand"
        assert conn.config.allow_external_demand_attention is True

    # Overriding mode='dc_box_demand' at alloc/load time on a default connector MUST also fail loudly
    d_c, d_pe, T = 32, 8, 256
    cfg = HorizonKVConnectorConfig(
        nvme_dir=tmp_path / "nvme_guard_override",
        kv_lora_rank=d_c,
        qk_rope_head_dim=d_pe,
        num_layers=1,
        sink=16,
        hot_window=64,
        box_block_size=16,
        device="cpu",
        dtype=torch.float32,
    )
    toks = list(range(100, 100 + T))
    with HorizonKVConnector(cfg, role=KVConnectorRole.WORKER) as conn:
        _save_multilayer_prefix(
            conn,
            request_id="req-seed",
            token_ids=toks,
            c_per_layer=[torch.randn((T, d_c))],
            pe_per_layer=[torch.randn((T, d_pe))],
        )
        matched, _ = conn.get_num_new_matched_tokens("req-ov", toks + [999], 0)
        assert matched == T
        with pytest.raises(ValueError, match="full_restore"):
            conn.update_state_after_alloc("req-ov", list(range(T // 16)), matched, mode="dc_box_demand")


# ---------------------------------------------------------------------------
# Test 8 (P0 #2): Exact-length prompt leaves >= 1 token, load_async=False, no session_id bypass
# ---------------------------------------------------------------------------


def test_8_scheduler_leaves_one_uncomputed_token_sync_load_and_no_session_id_bypass(tmp_path: Path):
    """`get_num_new_matched_tokens` MUST cap at `min(entry.num_tokens, len(prompt) - 1) - computed`,
    ALWAYS return `load_async=False`, and NEVER match by `session_id` without matching `token_ids`."""
    torch.manual_seed(808)
    nvme_dir = tmp_path / "nvme_sched_cap"
    d_c, d_pe, T = 64, 16, 512

    cfg = HorizonKVConnectorConfig(
        nvme_dir=nvme_dir,
        kv_lora_rank=d_c,
        qk_rope_head_dim=d_pe,
        num_layers=1,
        sink=16,
        hot_window=64,
        box_block_size=16,
        async_load=True,  # Even if someone passes async_load=True, connector MUST honestly return False!
        device="cpu",
        dtype=torch.bfloat16,
    )
    prompt = [4000 + i for i in range(T)]

    with HorizonKVConnector(cfg, role=KVConnectorRole.WORKER) as conn:
        _save_multilayer_prefix(
            conn,
            request_id="req-save",
            token_ids=prompt,
            c_per_layer=[torch.randn((T, d_c), dtype=torch.bfloat16)],
            pe_per_layer=[torch.randn((T, d_pe), dtype=torch.bfloat16)],
            session_id="pinned-session-id",
        )

        # Exact-length prompt: MUST return len(prompt) - 1 - computed (NEVER full len(prompt)!)
        for computed in (0, 16, 128, T - 2):
            matched, load_async = conn.get_num_new_matched_tokens(
                f"req-exact-{computed}", prompt, num_computed_tokens=computed
            )
            assert matched == T - 1 - computed
            assert load_async is False

        # Already computed T - 1 or T tokens -> 0 new matched tokens (1 token still left to compute)
        assert conn.get_num_new_matched_tokens("req-at-cap", prompt, num_computed_tokens=T - 1) == (0, False)
        assert conn.get_num_new_matched_tokens("req-full", prompt, num_computed_tokens=T) == (0, False)

        # Prompt with 1 extra token -> full T prefix tokens matched, load_async STILL False!
        matched_ext, load_async_ext = conn.get_num_new_matched_tokens(
            "req-plus1", prompt + [999999], num_computed_tokens=0
        )
        assert matched_ext == T
        assert load_async_ext is False

        # session_id fallback MUST NOT match when token_ids differ or are empty!
        wrong_tokens = [9000 + i for i in range(T + 16)]
        req_wrong = _MockVLLMRequest(
            request_id="req-wrong-toks",
            prompt_token_ids=wrong_tokens,
            kv_transfer_params={"session_id": "pinned-session-id"},
        )
        assert conn.get_num_new_matched_tokens(req_wrong, 0) == (0, False)
        assert conn.get_num_new_matched_tokens(
            "req-wrong-direct", wrong_tokens, 0, session_id="pinned-session-id"
        ) == (0, False)
        assert conn.get_num_new_matched_tokens(
            "req-empty-toks", [], 0, session_id="pinned-session-id"
        ) == (0, False)
        assert conn.registry.match_tokens(wrong_tokens, session_id="pinned-session-id") is None


# ---------------------------------------------------------------------------
# Test 9 (P0 #3): full_restore leaves GPU prefix [0, num_computed_tokens) bitwise untouched
# ---------------------------------------------------------------------------


def test_9_full_restore_preserves_computed_gpu_prefix_bitwise(tmp_path: Path):
    """When `num_computed_tokens > 0`, `full_restore` MUST leave GPU prefix `[0, num_computed_tokens)`
    100% bitwise untouched and scatter ONLY `[num_computed_tokens, num_computed_tokens + n_ext)`."""
    torch.manual_seed(909)
    nvme_dir = tmp_path / "nvme_partial_restore"
    d_c, d_pe, num_layers = 64, 16, 2
    sink, hot_window, box_B, block_size = 16, 128, 16, 16
    T = 1024
    total_pool_blocks = 96
    names = _layer_names(num_layers)

    cfg = HorizonKVConnectorConfig(
        nvme_dir=nvme_dir,
        kv_lora_rank=d_c,
        qk_rope_head_dim=d_pe,
        num_layers=num_layers,
        box_block_size=box_B,
        vllm_block_size=block_size,
        hot_window=hot_window,
        sink=sink,
        mode="full_restore",
        device="cpu",
        dtype=torch.float32,
    )

    token_ids = [11000 + i for i in range(T)]
    c_orig = [torch.randn((T, d_c), dtype=torch.float32) * 2.0 for _ in range(num_layers)]
    pe_orig = [torch.randn((T, d_pe), dtype=torch.float32) * 2.0 for _ in range(num_layers)]

    with HorizonKVConnector(cfg, role=KVConnectorRole.WORKER) as writer:
        _save_multilayer_prefix(
            writer,
            request_id="req-src",
            token_ids=token_ids,
            c_per_layer=c_orig,
            pe_per_layer=pe_orig,
            chunk_size=256,
        )

    # Test BOTH block-aligned (256) AND mid-block non-aligned (263) computed prefix lengths,
    # AND exact-length prompt (leaving final slot T-1 uncomputed & untouched!).
    for computed in (256, 263):
        perm = torch.randperm(total_pool_blocks).tolist()
        num_req_blocks = T // block_size  # 64
        alloc_blocks = perm[:num_req_blocks]
        free_blocks = perm[num_req_blocks:]

        # Pre-populate paged KV cache with unmistakable sentinel patterns
        sentinel_unwritten = -77.25
        kv_caches = {
            lname: torch.full(
                (total_pool_blocks, block_size, d_c + d_pe),
                sentinel_unwritten,
                dtype=torch.float32,
            )
            for lname in names
        }
        # Populate already-computed GPU prefix [0, computed) with distinct high-precision tensors
        gpu_prefix_ref: dict[str, torch.Tensor] = {}
        for lname in names:
            prefix_vals = torch.randn((computed, d_c + d_pe), dtype=torch.float32) * 10.0 + 33.125
            gpu_prefix_ref[lname] = prefix_vals.clone()
            for pos in range(computed):
                kv_caches[lname][alloc_blocks[pos // block_size], pos % block_size] = prefix_vals[pos]

        with HorizonKVConnector(cfg, role=KVConnectorRole.WORKER) as restorer:
            # Exact-length prompt -> matches [computed, T - 1), leaving slot T - 1 untouched too!
            matched, load_async = restorer.get_num_new_matched_tokens(
                f"req-partial-{computed}", token_ids, num_computed_tokens=computed
            )
            expected_n_ext = (T - 1) - computed
            assert matched == expected_n_ext
            assert load_async is False

            restorer.update_state_after_alloc(
                f"req-partial-{computed}", blocks=alloc_blocks, num_external_tokens=matched
            )
            meta = restorer.build_connector_meta()
            assert meta.requests_to_load[f"req-partial-{computed}"].num_computed_tokens == computed
            restorer.bind_connector_metadata(meta)
            restorer.start_load_kv(
                forward_context={"kv_caches": kv_caches},
                return_restored_tensors=True,
            )

            for li, lname in enumerate(names):
                c_out, pe_out, positions, stats = restorer.wait_for_layer_load(lname)
                assert stats["mode"] == "full_restore"
                assert stats["start_pos"] == computed
                assert stats["end_pos"] == computed + expected_n_ext
                assert stats["tokens_restored"] == expected_n_ext
                assert torch.equal(
                    positions, torch.arange(computed, computed + expected_n_ext, dtype=torch.int32)
                )

                # Reassemble logical token view [0, T) from paged KV cache
                logical_kv = kv_caches[lname][alloc_blocks].reshape(T, d_c + d_pe)

                # 1. GPU prefix [0, computed) MUST be 100% BITWISE UNTOUCHED!
                assert torch.equal(
                    logical_kv[:computed].view(torch.uint8),
                    gpu_prefix_ref[lname].view(torch.uint8),
                ), f"GPU prefix [0, {computed}) was modified in layer {li}!"

                # 2. Restored external slice [computed, computed + n_ext) MUST match NVMe & out tensors
                ext_kv = logical_kv[computed : computed + expected_n_ext]
                assert torch.equal(ext_kv[:, :d_c], c_out)
                assert torch.equal(ext_kv[:, d_c:], pe_out)

                ref_ext = torch.cat(
                    [c_orig[li][computed : computed + expected_n_ext], pe_orig[li][computed : computed + expected_n_ext]],
                    dim=-1,
                )
                cos_ext = float(
                    F.cosine_similarity(ext_kv.reshape(1, -1), ref_ext.reshape(1, -1)).item()
                )
                assert cos_ext > 0.999, f"Restored external slice cos={cos_ext:.6f} <= 0.999"

                # Unquantized L1_hot tail inside [T - hot_window, T - 1) must be exact
                hot_start = T - hot_window
                assert float((logical_kv[hot_start : T - 1, :d_c] - c_orig[li][hot_start : T - 1]).abs().max()) < 1e-5

                # 3. Final uncomputed token slot (T - 1) and all unallocated blocks MUST remain untouched!
                assert torch.all(logical_kv[T - 1] == sentinel_unwritten)
                assert torch.all(kv_caches[lname][free_blocks] == sentinel_unwritten)

            restorer.clear_connector_metadata()
            assert len(restorer._staged_layer_outputs) == 0


# ---------------------------------------------------------------------------
# Test 10 (P0 #4): Worker lifecycle cleanup (get_finished) & consecutive + concurrent resumes
# ---------------------------------------------------------------------------


def test_10_worker_lifecycle_get_finished_consecutive_and_concurrent_resumes(tmp_path: Path):
    """Verify 3 consecutive and 3 concurrent resumed requests work with zero crashes and
    zero leaks in `_staged_layer_outputs`, `_loaded_sessions`, or Host RAM."""
    torch.manual_seed(1010)
    nvme_dir = tmp_path / "nvme_lifecycle"
    d_c, d_pe, num_layers = 64, 16, 2
    sink, hot_window, box_B, block_size = 16, 64, 16, 16
    T = 512
    blocks_per_req = T // block_size  # 32
    names = _layer_names(num_layers)

    cfg = HorizonKVConnectorConfig(
        nvme_dir=nvme_dir,
        kv_lora_rank=d_c,
        qk_rope_head_dim=d_pe,
        num_layers=num_layers,
        box_block_size=box_B,
        vllm_block_size=block_size,
        hot_window=hot_window,
        sink=sink,
        mode="full_restore",
        device="cpu",
        dtype=torch.float32,
    )

    # Save 3 completely distinct sessions
    sessions_data = []
    with HorizonKVConnector(cfg, role=KVConnectorRole.WORKER) as writer:
        for idx in range(3):
            toks = [20000 + idx * 5000 + i for i in range(T)]
            c_l = [torch.randn((T, d_c), dtype=torch.float32) + (idx + 1) * 5.0 for _ in range(num_layers)]
            pe_l = [torch.randn((T, d_pe), dtype=torch.float32) - (idx + 1) * 3.0 for _ in range(num_layers)]
            _save_multilayer_prefix(
                writer,
                request_id=f"save-{idx}",
                token_ids=toks,
                c_per_layer=c_l,
                pe_per_layer=pe_l,
            )
            sessions_data.append((toks, c_l, pe_l))

    # Part A: 3 consecutive resumed requests across 3 steps
    with HorizonKVConnector(cfg, role=KVConnectorRole.WORKER) as worker:
        for idx, (toks, c_l, pe_l) in enumerate(sessions_data):
            req_id = f"seq-req-{idx}"
            kv_caches = {
                lname: torch.zeros((blocks_per_req, block_size, d_c + d_pe), dtype=torch.float32)
                for lname in names
            }
            matched, load_async = worker.get_num_new_matched_tokens(req_id, toks + [99999], 0)
            assert matched == T and load_async is False
            alloc = list(range(blocks_per_req))
            worker.update_state_after_alloc(req_id, alloc, matched)
            worker.bind_connector_metadata(worker.build_connector_meta())
            worker.start_load_kv(forward_context={"kv_caches": kv_caches})

            for li, lname in enumerate(names):
                c_out, pe_out, pos_out, stats = worker.wait_for_layer_load(lname)
                assert stats["request_id"] == req_id
                assert stats["tokens_restored"] == T
                restored = kv_caches[lname].reshape(T, d_c + d_pe)
                ref = torch.cat([c_l[li], pe_l[li]], dim=-1)
                cos = float(F.cosine_similarity(restored.reshape(1, -1), ref.reshape(1, -1)).item())
                assert cos > 0.999

            # End-of-step cleanup: clear_connector_metadata + get_finished -> ZERO leaks!
            done_send, done_recv = worker.get_finished({req_id})
            assert done_send is None and done_recv is None
            worker.clear_connector_metadata()
            assert len(worker._staged_layer_outputs) == 0
            assert len(worker._loaded_sessions) == 0
            assert len(worker._loaded_specs) == 0
            assert len(worker._loaded_reader_pins) == 0
            assert worker.host_bytes() == 0

    # Part B: 3 CONCURRENT resumed requests in a SINGLE batched step (full_restore)
    total_blocks = 3 * blocks_per_req
    kv_caches_batch = {
        lname: torch.zeros((total_blocks, block_size, d_c + d_pe), dtype=torch.float32)
        for lname in names
    }
    perm = torch.randperm(total_blocks).tolist()
    req_block_tables = [perm[i * blocks_per_req : (i + 1) * blocks_per_req] for i in range(3)]

    with HorizonKVConnector(cfg, role=KVConnectorRole.WORKER) as worker:
        for idx, (toks, _, _) in enumerate(sessions_data):
            req_id = f"conc-req-{idx}"
            matched, load_async = worker.get_num_new_matched_tokens(req_id, toks + [88888], 0)
            assert matched == T and load_async is False
            worker.update_state_after_alloc(req_id, req_block_tables[idx], matched)

        worker.bind_connector_metadata(worker.build_connector_meta())
        load_info = worker.start_load_kv(forward_context={"kv_caches": kv_caches_batch})
        assert load_info["requests_loaded"] == 3

        # Standard vLLM calls wait_for_layer_load(layer_name) WITHOUT request_id -> MUST NOT crash!
        for li, lname in enumerate(names):
            all_res = worker.wait_for_layer_load(lname)
            assert isinstance(all_res, dict)
            assert set(all_res.keys()) == {"conc-req-0", "conc-req-1", "conc-req-2"}
            for idx, (_, c_l, pe_l) in enumerate(sessions_data):
                rid = f"conc-req-{idx}"
                c_out, pe_out, _, stats = all_res[rid]
                # Also verify explicit request_id lookup returns identical tensors
                c_by_id, pe_by_id, _, _ = worker.wait_for_layer_load(lname, request_id=rid)
                assert torch.equal(c_out, c_by_id)
                assert torch.equal(pe_out, pe_by_id)
                assert stats["tokens_restored"] == T
                scattered = kv_caches_batch[lname][req_block_tables[idx]].reshape(T, d_c + d_pe)
                ref = torch.cat([c_l[li], pe_l[li]], dim=-1)
                cos = float(F.cosine_similarity(scattered.reshape(1, -1), ref.reshape(1, -1)).item())
                assert cos > 0.999

        worker.clear_connector_metadata()
        assert len(worker._staged_layer_outputs) == 0
        assert len(worker._loaded_sessions) == 0
        assert worker.get_finished({"conc-req-0", "conc-req-1", "conc-req-2"}) == (None, None)
        assert worker.host_bytes() == 0

    # Part C: 3 concurrent dc_box_demand sessions persist across clear_connector_metadata until get_finished
    demand_cfg = HorizonKVConnectorConfig(
        nvme_dir=nvme_dir,
        kv_lora_rank=d_c,
        qk_rope_head_dim=d_pe,
        num_layers=num_layers,
        box_block_size=box_B,
        hot_window=hot_window,
        sink=sink,
        mode="dc_box_demand",
        allow_external_demand_attention=True,
        device="cpu",
        dtype=torch.float32,
    )
    with HorizonKVConnector(demand_cfg, role=KVConnectorRole.WORKER) as worker:
        for idx, (toks, _, _) in enumerate(sessions_data):
            rid = f"dem-req-{idx}"
            m, _ = worker.get_num_new_matched_tokens(rid, toks + [77777], 0)
            worker.update_state_after_alloc(rid, None, m)
        worker.bind_connector_metadata(worker.build_connector_meta())
        worker.start_load_kv()
        res_map = worker.wait_for_layer_load(names[0])
        assert isinstance(res_map, dict) and len(res_map) == 3
        worker.clear_connector_metadata()
        assert len(worker._staged_layer_outputs) == 0
        assert len(worker._loaded_sessions) == 3  # kept open for subsequent decode steps
        worker.get_finished({"dem-req-0", "dem-req-1"})
        assert set(worker._loaded_sessions.keys()) == {"dem-req-2"}
        worker.get_finished({"dem-req-2"})
        assert len(worker._loaded_sessions) == 0
        assert len(worker._loaded_reader_pins) == 0


# ---------------------------------------------------------------------------
# Test 11 (P0 #5): Per-request slot_mapping isolation in batched save_kv_layer
# ---------------------------------------------------------------------------


def test_11_batched_multi_request_save_slot_mapping_isolation(tmp_path: Path):
    """In multi-request batched `save_kv_layer`, `slot_mapping` MUST be sliced strictly to
    each request's `[req_tok_start : req_tok_end]` span with zero cross-request contamination."""
    torch.manual_seed(1111)
    d_c, d_pe, num_layers = 64, 16, 2
    sink, hot_window, box_B, block_size = 16, 64, 16, 16
    len_other, len_a, len_b = 32, 384, 512
    names = _layer_names(num_layers)

    num_pool_blocks = (len_other + len_a + len_b) // block_size + 16
    perm = torch.randperm(num_pool_blocks).tolist()
    blks_other = perm[: len_other // block_size]
    blks_a = perm[len_other // block_size : (len_other + len_a) // block_size]
    blks_b = perm[(len_other + len_a) // block_size : (len_other + len_a + len_b) // block_size]

    sm_other = torch.tensor([b * block_size + s for b in blks_other for s in range(block_size)], dtype=torch.long)
    sm_a = torch.tensor([b * block_size + s for b in blks_a for s in range(block_size)], dtype=torch.long)
    sm_b = torch.tensor([b * block_size + s for b in blks_b for s in range(block_size)], dtype=torch.long)

    # Create highly distinct KV distributions for Other, Request A, and Request B
    paged_kv = {
        lname: torch.zeros((num_pool_blocks, block_size, d_c + d_pe), dtype=torch.float32)
        for lname in names
    }
    kv_a_ref: dict[str, torch.Tensor] = {}
    kv_b_ref: dict[str, torch.Tensor] = {}
    for lname in names:
        flat = paged_kv[lname].reshape(-1, d_c + d_pe)
        flat[sm_other] = torch.randn((len_other, d_c + d_pe)) * 0.5 - 50.0
        a_vals = torch.randn((len_a, d_c + d_pe)) * 1.5 + 12.0
        b_vals = torch.randn((len_b, d_c + d_pe)) * 1.5 - 12.0
        flat[sm_a] = a_vals
        flat[sm_b] = b_vals
        kv_a_ref[lname] = a_vals.clone()
        kv_b_ref[lname] = b_vals.clone()

    toks_a = [31000 + i for i in range(len_a)]
    toks_b = [42000 + i for i in range(len_b)]

    # Include -1 padding slots in sm_a_padded to verify slicing happens BEFORE filtering sm >= 0!
    pad_slots = torch.tensor([-1, -1, -1], dtype=torch.long)
    sm_with_other_and_pad = torch.cat([sm_other, sm_a, pad_slots, sm_b], dim=0)
    sm_ab_only = torch.cat([sm_a, sm_b], dim=0)

    metadata_variants = [
        (
            "request_token_ranges",
            {
                "slot_mapping": sm_with_other_and_pad,
                "request_token_ranges": {
                    "req-A": (len_other, len_other + len_a + len(pad_slots)),
                    "req-B": (len_other + len_a + len(pad_slots), len_other + len_a + len(pad_slots) + len_b),
                },
            },
        ),
        (
            "query_start_loc",
            {
                "slot_mapping": sm_with_other_and_pad,
                "req_ids": ["req-other", "req-A", "req-B"],
                "query_start_loc": torch.tensor(
                    [0, len_other, len_other + len_a + len(pad_slots), len_other + len_a + len(pad_slots) + len_b],
                    dtype=torch.int32,
                ),
            },
        ),
        (
            "num_scheduled_tokens",
            {
                "slot_mapping": sm_with_other_and_pad,
                "num_scheduled_tokens": {
                    "req-other": len_other,
                    "req-A": len_a + len(pad_slots),
                    "req-B": len_b,
                },
            },
        ),
        (
            "query_start_loc_no_req_ids",
            {
                "slot_mapping": sm_ab_only,
                "query_start_loc": [0, len_a, len_a + len_b],
            },
        ),
    ]

    for variant_name, attn_meta in metadata_variants:
        nvme_dir = tmp_path / f"nvme_batch_save_{variant_name}"
        cfg = HorizonKVConnectorConfig(
            nvme_dir=nvme_dir,
            kv_lora_rank=d_c,
            qk_rope_head_dim=d_pe,
            num_layers=num_layers,
            box_block_size=box_B,
            vllm_block_size=block_size,
            hot_window=hot_window,
            sink=sink,
            mode="full_restore",
            device="cpu",
            dtype=torch.float32,
        )
        with HorizonKVConnector(cfg, role=KVConnectorRole.WORKER) as conn:
            conn.schedule_save("req-A", toks_a)
            conn.schedule_save("req-B", toks_b)
            conn.bind_connector_metadata(conn.build_connector_meta())
            for lname in names:
                conn.save_kv_layer(lname, paged_kv[lname], attn_metadata=attn_meta)
            tel = conn.wait_for_save()
            conn.clear_connector_metadata()

            assert tel["sessions_saved"] == 2
            assert tel["sessions"]["req-A"]["num_tokens"] == len_a
            assert tel["sessions"]["req-B"]["num_tokens"] == len_b

            # Restore BOTH independently and assert ZERO cross-request contamination!
            for rid, toks, expected_len, ref_map in (
                ("check-A", toks_a, len_a, kv_a_ref),
                ("check-B", toks_b, len_b, kv_b_ref),
            ):
                m, _ = conn.get_num_new_matched_tokens(rid, toks + [999999], 0)
                assert m == expected_len, f"{variant_name}: {rid} matched {m} != {expected_len}"
                dst = {
                    lname: torch.zeros((expected_len // block_size, block_size, d_c + d_pe), dtype=torch.float32)
                    for lname in names
                }
                conn.update_state_after_alloc(rid, list(range(expected_len // block_size)), m)
                conn.bind_connector_metadata(conn.build_connector_meta())
                conn.start_load_kv(forward_context={"kv_caches": dst})
                for lname in names:
                    conn.wait_for_layer_load(lname)
                    got = dst[lname].reshape(expected_len, d_c + d_pe)
                    cos = float(F.cosine_similarity(got.reshape(1, -1), ref_map[lname].reshape(1, -1)).item())
                    assert cos > 0.999, f"{variant_name} {rid} {lname} cos={cos:.6f}"
                    # Exact L0 sink & L1_hot match
                    assert float((got[:sink] - ref_map[lname][:sink]).abs().max()) < 1e-5
                    assert float((got[-hot_window:] - ref_map[lname][-hot_window:]).abs().max()) < 1e-5
                conn.clear_connector_metadata()

    # Passing a multi-request batched slot_mapping with NO span metadata MUST raise ValueError (never silently corrupt!)
    err_cfg = HorizonKVConnectorConfig(
        nvme_dir=tmp_path / "nvme_batch_save_err",
        kv_lora_rank=d_c,
        qk_rope_head_dim=d_pe,
        num_layers=num_layers,
        box_block_size=box_B,
        hot_window=hot_window,
        sink=sink,
        device="cpu",
        dtype=torch.float32,
    )
    with HorizonKVConnector(err_cfg, role=KVConnectorRole.WORKER) as conn:
        conn.schedule_save("req-A", toks_a)
        conn.schedule_save("req-B", toks_b)
        conn.bind_connector_metadata(conn.build_connector_meta())
        with pytest.raises(ValueError, match="token span"):
            conn.save_kv_layer(names[0], paged_kv[names[0]], attn_metadata={"slot_mapping": sm_ab_only})


# ---------------------------------------------------------------------------
# Test 12 (P0 #6a & #6c): Crash-safe atomic re-save without truncating live reader + flock
# ---------------------------------------------------------------------------


def test_12_crash_safe_atomic_resave_preserves_live_reader_and_flock(tmp_path: Path):
    """Re-saving the exact same prefix hash MUST stage into a brand-new UUID directory,
    never O_TRUNC or unlink an open live reader's files, atomically swap registry.json
    under flock, and clean up superseded directories only once no reader holds them."""
    torch.manual_seed(1212)
    nvme_dir = tmp_path / "nvme_atomic_resave"
    d_c, d_pe, num_layers = 64, 16, 1
    sink, hot_window, box_B = 16, 64, 16
    T = 656  # 16 sink + 576 cold (36 B=16 blocks) + 64 hot
    token_ids = [55000 + i for i in range(T)]
    lname = _layer_names(1)[0]

    # Plant distinct needles for v1 and v2
    pos_v1 = sink + 5 * box_B + 3
    pos_v2 = sink + 28 * box_B + 7
    needle_c_v1 = F.normalize(torch.randn((d_c,)), dim=-1) * math.sqrt(d_c)
    needle_pe_v1 = F.normalize(torch.randn((d_pe,)), dim=-1) * math.sqrt(d_pe)
    needle_c_v2 = F.normalize(torch.randn((d_c,)), dim=-1) * math.sqrt(d_c)
    needle_pe_v2 = F.normalize(torch.randn((d_pe,)), dim=-1) * math.sqrt(d_pe)

    c_v1 = torch.randn((T, d_c), dtype=torch.float32) * 0.4
    pe_v1 = torch.randn((T, d_pe), dtype=torch.float32) * 0.4
    c_v1[pos_v1] = needle_c_v1 * 3.0
    pe_v1[pos_v1] = needle_pe_v1 * 3.0

    c_v2 = torch.randn((T, d_c), dtype=torch.float32) * 0.4
    pe_v2 = torch.randn((T, d_pe), dtype=torch.float32) * 0.4
    c_v2[pos_v2] = needle_c_v2 * 3.0
    pe_v2[pos_v2] = needle_pe_v2 * 3.0

    write_cfg = HorizonKVConnectorConfig(
        nvme_dir=nvme_dir,
        kv_lora_rank=d_c,
        qk_rope_head_dim=d_pe,
        num_layers=num_layers,
        box_block_size=box_B,
        hot_window=hot_window,
        sink=sink,
        mode="full_restore",
        device="cpu",
        dtype=torch.bfloat16,
    )
    read_cfg = HorizonKVConnectorConfig(
        nvme_dir=nvme_dir,
        kv_lora_rank=d_c,
        qk_rope_head_dim=d_pe,
        num_layers=num_layers,
        box_block_size=box_B,
        box_top_blocks=12,
        top_tokens=32,
        k_per_query=6,
        hot_window=hot_window,
        sink=sink,
        mode="dc_box_demand",
        allow_external_demand_attention=True,
        device="cpu",
        dtype=torch.bfloat16,
    )

    # 1. Save v1
    with HorizonKVConnector(write_cfg, role=KVConnectorRole.WORKER) as writer1:
        tel1 = _save_multilayer_prefix(
            writer1,
            request_id="save-v1",
            token_ids=token_ids,
            c_per_layer=[c_v1.to(torch.bfloat16)],
            pe_per_layer=[pe_v1.to(torch.bfloat16)],
        )
        ph = tel1["sessions"]["save-v1"]["prefix_hash"]
        dir_v1 = Path(tel1["sessions"]["save-v1"]["session_dir"])
        assert re.fullmatch(rf"{ph[:16]}_tp0_pp0_[0-9a-f]{{12}}", dir_v1.name)
        blk_v1 = dir_v1 / "layer_000.mla.blk"
        orig_stat = blk_v1.stat()
        assert orig_stat.st_size > 0

    # 2. Open a LIVE reader holding dir_v1 open
    reader_v1 = HorizonKVConnector(read_cfg, role=KVConnectorRole.WORKER)
    try:
        m1, _ = reader_v1.get_num_new_matched_tokens("live-reader-1", token_ids + [999], 0)
        assert m1 == T
        reader_v1.update_state_after_alloc("live-reader-1", None, m1)
        reader_v1.bind_connector_metadata(reader_v1.build_connector_meta())
        reader_v1.start_load_kv()

        # 3. WHILE reader_v1 is STILL OPEN, re-save the EXACT SAME prefix hash with v2 data!
        with HorizonKVConnector(write_cfg, role=KVConnectorRole.WORKER) as writer2:
            tel2 = _save_multilayer_prefix(
                writer2,
                request_id="save-v2",
                token_ids=token_ids,
                c_per_layer=[c_v2.to(torch.bfloat16)],
                pe_per_layer=[pe_v2.to(torch.bfloat16)],
            )
            assert tel2["sessions"]["save-v2"]["prefix_hash"] == ph
            dir_v2 = Path(tel2["sessions"]["save-v2"]["session_dir"])
            assert dir_v2 != dir_v1
            assert re.fullmatch(rf"{ph[:16]}_tp0_pp0_[0-9a-f]{{12}}", dir_v2.name)

        # dir_v1 MUST still exist untouched (same inode & exact same byte size, NEVER truncated!)
        assert dir_v1.is_dir()
        after_stat = blk_v1.stat()
        assert after_stat.st_ino == orig_stat.st_ino
        assert after_stat.st_size == orig_stat.st_size
        assert (nvme_dir / ".registry.lock").is_file()

        # Live reader_v1 MUST still read v1 cleanly from dir_v1!
        c_got1, pe_got1, pos_got1, _ = reader_v1.wait_for_layer_load(
            lname,
            request_id="live-reader-1",
            q_nope_abs=needle_c_v1.view(1, 1, d_c).to(torch.bfloat16),
            q_pe=needle_pe_v1.view(1, 1, d_pe).to(torch.bfloat16),
        )
        assert pos_v1 in set(pos_got1.tolist())
        attn_scale = 4.0 / math.sqrt(float(d_c + d_pe))
        out1 = torch_mla_absorbed_attention(
            needle_c_v1.view(1, 1, d_c).to(torch.bfloat16),
            needle_pe_v1.view(1, 1, d_pe).to(torch.bfloat16),
            c_got1,
            pe_got1,
            scale=attn_scale,
        )
        assert float(F.cosine_similarity(out1[0, 0].float().unsqueeze(0), needle_c_v1.unsqueeze(0))) > 0.999

        # Meanwhile, a NEW reader sees v2 immediately via atomic registry.json!
        with HorizonKVConnector(read_cfg, role=KVConnectorRole.WORKER) as reader_v2:
            m2, _ = reader_v2.get_num_new_matched_tokens("new-reader-2", token_ids + [999], 0)
            assert m2 == T
            reader_v2.update_state_after_alloc("new-reader-2", None, m2)
            meta2 = reader_v2.build_connector_meta()
            assert Path(meta2.requests_to_load["new-reader-2"].session_dir).resolve() == dir_v2.resolve()
            reader_v2.bind_connector_metadata(meta2)
            reader_v2.start_load_kv()
            c_got2, pe_got2, pos_got2, _ = reader_v2.wait_for_layer_load(
                lname,
                request_id="new-reader-2",
                q_nope_abs=needle_c_v2.view(1, 1, d_c).to(torch.bfloat16),
                q_pe=needle_pe_v2.view(1, 1, d_pe).to(torch.bfloat16),
            )
            assert pos_v2 in set(pos_got2.tolist())
            out2 = torch_mla_absorbed_attention(
                needle_c_v2.view(1, 1, d_c).to(torch.bfloat16),
                needle_pe_v2.view(1, 1, d_pe).to(torch.bfloat16),
                c_got2,
                pe_got2,
                scale=attn_scale,
            )
            assert float(F.cosine_similarity(out2[0, 0].float().unsqueeze(0), needle_c_v2.unsqueeze(0))) > 0.999
    finally:
        reader_v1.close()

    # Once live reader_v1 closes, superseded dir_v1 is automatically reaped!
    assert not dir_v1.exists()
    assert dir_v2.is_dir()

    # 4. Re-saving when NO reader holds dir_v2 unlinks dir_v2 immediately after atomic swap!
    with HorizonKVConnector(write_cfg, role=KVConnectorRole.WORKER) as writer3:
        tel3 = _save_multilayer_prefix(
            writer3,
            request_id="save-v3",
            token_ids=token_ids,
            c_per_layer=[c_v2.to(torch.bfloat16)],
            pe_per_layer=[pe_v2.to(torch.bfloat16)],
        )
        dir_v3 = Path(tel3["sessions"]["save-v3"]["session_dir"])
        assert dir_v3 != dir_v2
        assert dir_v3.is_dir()
        assert not dir_v2.exists()

    # 5. Concurrent multi-instance registry.json writes guarded by flock + RLock lose zero sessions
    conc_dir = tmp_path / "nvme_flock_race"
    errors: list[BaseException] = []

    def _worker_save(worker_id: int) -> None:
        try:
            wcfg = HorizonKVConnectorConfig(
                nvme_dir=conc_dir,
                kv_lora_rank=32,
                qk_rope_head_dim=8,
                num_layers=1,
                sink=8,
                hot_window=32,
                box_block_size=16,
                device="cpu",
                dtype=torch.bfloat16,
            )
            with HorizonKVConnector(wcfg, role=KVConnectorRole.WORKER) as w:
                toks = [worker_id * 10000 + i for i in range(128)]
                _save_multilayer_prefix(
                    w,
                    request_id=f"thr-{worker_id}",
                    token_ids=toks,
                    c_per_layer=[torch.randn((128, 32), dtype=torch.bfloat16)],
                    pe_per_layer=[torch.randn((128, 8), dtype=torch.bfloat16)],
                )
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=_worker_save, args=(i,)) for i in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors, f"Concurrent registry saves failed: {errors}"
    reg = SessionRegistry(conc_dir)
    assert len(reg.list_sessions()) == 4


# ---------------------------------------------------------------------------
# Test 13 (P0 #6b): Namespace isolation across model_id, kv_dtype, tp_rank, lora_id, mm_hash
# ---------------------------------------------------------------------------


def test_13_namespace_isolation_tp_rank_lora_kv_dtype_model_mm(tmp_path: Path):
    """Identical `token_ids` MUST NEVER collide across `model_id`, `kv_dtype`, `tp_rank`,
    `lora_id`, or `mm_hash`."""
    torch.manual_seed(1313)
    nvme_dir = tmp_path / "nvme_namespace"
    d_c, d_pe, T = 32, 8, 256
    sink, hot_window, box_B, block_size = 16, 64, 16, 16
    toks = [60000 + i for i in range(T)]
    lname = _layer_names(1)[0]

    # 1. Direct compute_prefix_hash uniqueness across EVERY namespace dimension
    base_h = compute_prefix_hash(
        toks, model_id="ds-v3", kv_dtype="bfloat16", tp_rank=0, lora_id="", mm_hash=""
    )
    variants = [
        compute_prefix_hash(toks, model_id="ds-v4", kv_dtype="bfloat16", tp_rank=0, lora_id="", mm_hash=""),
        compute_prefix_hash(toks, model_id="ds-v3", kv_dtype="float16", tp_rank=0, lora_id="", mm_hash=""),
        compute_prefix_hash(toks, model_id="ds-v3", kv_dtype="bfloat16", tp_rank=1, lora_id="", mm_hash=""),
        compute_prefix_hash(toks, model_id="ds-v3", kv_dtype="bfloat16", tp_rank=0, lora_id="lora-a", mm_hash=""),
        compute_prefix_hash(toks, model_id="ds-v3", kv_dtype="bfloat16", tp_rank=0, lora_id="", mm_hash="img-deadbeef"),
    ]
    all_hashes = [base_h] + variants
    assert len(set(all_hashes)) == len(all_hashes), "Namespace collision detected in compute_prefix_hash!"

    # 2. Save 5 distinct KV streams for the EXACT SAME token_ids in the SAME nvme_dir!
    configs_and_biases = [
        ("base", dict(model_id="ds-v3", dtype=torch.bfloat16, tp_rank=0, lora_id="", mm_hash=""), 10.0),
        ("tp1", dict(model_id="ds-v3", dtype=torch.bfloat16, tp_rank=1, lora_id="", mm_hash=""), -10.0),
        ("lora", dict(model_id="ds-v3", dtype=torch.bfloat16, tp_rank=0, lora_id="adapter-sql", mm_hash=""), 25.0),
        ("fp16", dict(model_id="ds-v3", dtype=torch.float16, tp_rank=0, lora_id="", mm_hash=""), -25.0),
        ("mm", dict(model_id="ds-v3", dtype=torch.bfloat16, tp_rank=0, lora_id="", mm_hash="mm-sha256-xyz"), 40.0),
    ]

    ref_sinks: dict[str, torch.Tensor] = {}
    saved_hashes: set[str] = set()
    for name, ns_kwargs, bias in configs_and_biases:
        dt = ns_kwargs["dtype"]
        cfg = HorizonKVConnectorConfig(
            nvme_dir=nvme_dir,
            kv_lora_rank=d_c,
            qk_rope_head_dim=d_pe,
            num_layers=1,
            sink=sink,
            hot_window=hot_window,
            box_block_size=box_B,
            vllm_block_size=block_size,
            mode="full_restore",
            device="cpu",
            **ns_kwargs,
        )
        c_t = (torch.randn((T, d_c), dtype=torch.float32) + bias).to(dt)
        pe_t = (torch.randn((T, d_pe), dtype=torch.float32) - bias).to(dt)
        ref_sinks[name] = torch.cat([c_t[:sink], pe_t[:sink]], dim=-1).clone()
        with HorizonKVConnector(cfg, role=KVConnectorRole.WORKER) as w:
            tel = _save_multilayer_prefix(
                w, request_id=f"save-{name}", token_ids=toks, c_per_layer=[c_t], pe_per_layer=[pe_t]
            )
            saved_hashes.add(tel["sessions"][f"save-{name}"]["prefix_hash"])

    assert len(saved_hashes) == 5
    assert len(SessionRegistry(nvme_dir).list_sessions()) == 5

    # 3. Every namespace restores ONLY its own exact KV (zero cross-namespace hits!)
    for name, ns_kwargs, _ in configs_and_biases:
        dt = ns_kwargs["dtype"]
        cfg = HorizonKVConnectorConfig(
            nvme_dir=nvme_dir,
            kv_lora_rank=d_c,
            qk_rope_head_dim=d_pe,
            num_layers=1,
            sink=sink,
            hot_window=hot_window,
            box_block_size=box_B,
            vllm_block_size=block_size,
            mode="full_restore",
            device="cpu",
            **ns_kwargs,
        )
        with HorizonKVConnector(cfg, role=KVConnectorRole.WORKER) as r:
            m, load_async = r.get_num_new_matched_tokens(f"load-{name}", toks + [999], 0)
            assert m == T and load_async is False
            dst = {lname: torch.zeros((T // block_size, block_size, d_c + d_pe), dtype=dt)}
            r.update_state_after_alloc(f"load-{name}", list(range(T // block_size)), m)
            r.bind_connector_metadata(r.build_connector_meta())
            r.start_load_kv(forward_context={"kv_caches": dst})
            r.wait_for_layer_load(lname)
            restored_sink = dst[lname].reshape(T, d_c + d_pe)[:sink]
            assert torch.equal(restored_sink, ref_sinks[name]), f"Namespace {name} restored wrong KV!"
            r.clear_connector_metadata()

    # 4. Unsaved tp_rank / lora_id / kv_dtype / model_id / mm_hash MUST miss cleanly (0, False)
    miss_configs = [
        dict(model_id="ds-v3", dtype=torch.bfloat16, tp_rank=2, lora_id="", mm_hash=""),
        dict(model_id="ds-v3", dtype=torch.bfloat16, tp_rank=0, lora_id="adapter-other", mm_hash=""),
        dict(model_id="ds-v3", dtype=torch.float32, tp_rank=0, lora_id="", mm_hash=""),
        dict(model_id="other-model", dtype=torch.bfloat16, tp_rank=0, lora_id="", mm_hash=""),
        dict(model_id="ds-v3", dtype=torch.bfloat16, tp_rank=0, lora_id="", mm_hash="mm-other"),
    ]
    for i, ns_kwargs in enumerate(miss_configs):
        cfg = HorizonKVConnectorConfig(
            nvme_dir=nvme_dir,
            kv_lora_rank=d_c,
            qk_rope_head_dim=d_pe,
            num_layers=1,
            sink=sink,
            hot_window=hot_window,
            box_block_size=box_B,
            device="cpu",
            **ns_kwargs,
        )
        with HorizonKVConnector(cfg, role=KVConnectorRole.SCHEDULER) as r:
            assert r.get_num_new_matched_tokens(f"miss-{i}", toks + [999], 0) == (0, False)

    # 5. Per-request dynamic lora_id & mm_hash isolation on a single shared connector
    shared_cfg = HorizonKVConnectorConfig(
        nvme_dir=nvme_dir,
        kv_lora_rank=d_c,
        qk_rope_head_dim=d_pe,
        num_layers=1,
        sink=sink,
        hot_window=hot_window,
        box_block_size=box_B,
        device="cpu",
        model_id="ds-v3",
        dtype=torch.bfloat16,
        tp_rank=0,
    )
    with HorizonKVConnector(shared_cfg, role=KVConnectorRole.SCHEDULER) as r:
        req_lora = _MockVLLMRequest(
            request_id="dyn-lora",
            prompt_token_ids=toks + [999],
            kv_transfer_params={"lora_id": "adapter-sql"},
        )
        assert r.get_num_new_matched_tokens(req_lora, 0) == (T, False)
        req_lora_miss = _MockVLLMRequest(
            request_id="dyn-lora-miss",
            prompt_token_ids=toks + [999],
            kv_transfer_params={"lora_id": "adapter-unseen"},
        )
        assert r.get_num_new_matched_tokens(req_lora_miss, 0) == (0, False)
        req_mm = _MockVLLMRequest(
            request_id="dyn-mm",
            prompt_token_ids=toks + [999],
            kv_transfer_params={"mm_hash": "mm-sha256-xyz"},
        )
        assert r.get_num_new_matched_tokens(req_mm, 0) == (T, False)



# ---------------------------------------------------------------------------
# Test 14 (P0-4): Reordered multi-request num_scheduled_tokens vs query_start_loc + req_ids
# ---------------------------------------------------------------------------


def test_14_p0_4_reordered_multi_request_save_no_contamination(tmp_path: Path):
    """Worker-side `query_start_loc` + `req_ids` MUST take strict priority over scheduler
    `num_scheduled_tokens` dict insertion order, and `_ingest_scheduler_output_saves` MUST NOT
    guess `token_start`/`token_end` from dict order."""
    import horizonkv.vllm_connector as vc

    torch.manual_seed(1414)
    nvme_dir = tmp_path / "nvme_p0_4"
    d_c, d_pe, num_layers = 32, 8, 2
    block_size = 4
    names = _layer_names(num_layers)

    cfg = HorizonKVConnectorConfig(
        nvme_dir=nvme_dir,
        kv_lora_rank=d_c,
        qk_rope_head_dim=d_pe,
        num_layers=num_layers,
        box_block_size=4,
        vllm_block_size=block_size,
        sink=4,
        hot_window=16,
        mode="full_restore",
        device="cpu",
        dtype=torch.float32,
    )

    @dataclass
    class _FakeNewReq:
        req_id: str
        prompt_token_ids: list[int]

    @dataclass
    class _FakeSchedOut:
        scheduled_new_reqs: list[_FakeNewReq]
        num_scheduled_tokens: dict[str, int]

    # Paged KV cache: slot 0 belongs to `req_cached` (sentinel -999.0);
    # slots [4, 5, 6, 7] belong to `req_new` (distinct positive patterns).
    paged_kv = {}
    expected_new = {}
    for li, lname in enumerate(names):
        buf = torch.full((4, block_size, d_c + d_pe), -999.0, dtype=torch.float32)
        flat = buf.reshape(-1, d_c + d_pe)
        vals = torch.stack(
            [torch.full((d_c + d_pe,), float((li + 1) * 10 + t + 1)) for t in range(4)], dim=0
        )
        flat[4:8] = vals
        paged_kv[lname] = buf
        expected_new[lname] = vals.clone()

    toks_new = [101, 102, 103, 104]
    sched_out = _FakeSchedOut(
        scheduled_new_reqs=[_FakeNewReq(req_id="req_new", prompt_token_ids=toks_new)],
        # Deliberately put req_new FIRST in dict while worker puts req_cached FIRST!
        num_scheduled_tokens={"req_new": 4, "req_cached": 1},
    )

    with HorizonKVConnector(cfg, role=KVConnectorRole.WORKER) as conn:
        meta = conn.build_connector_meta(sched_out)
        spec_new = meta.requests_to_save["req_new"]
        # Must NOT guess token_start/token_end from scheduler dict order!
        assert spec_new.token_start is None
        assert spec_new.token_end is None
        assert spec_new.num_scheduled_tokens == 4

        conn.bind_connector_metadata(meta)
        attn_meta = {
            "slot_mapping": [0, 4, 5, 6, 7],
            "req_ids": ["req_cached", "req_new"],
            "query_start_loc": [0, 1, 5],
        }
        for lname in names:
            conn.save_kv_layer(lname, paged_kv[lname], attn_metadata=attn_meta)
        tel = conn.wait_for_save()
        conn.clear_connector_metadata()

        assert tel["sessions_saved"] == 1
        assert tel["sessions"]["req_new"]["num_tokens"] == 4

        # Restore and verify ONLY slots [4, 5, 6, 7] were extracted (slot 0 NEVER touched!)
        m, _ = conn.get_num_new_matched_tokens("verify-new", toks_new + [999], 0)
        assert m == 4
        dst = {lname: torch.zeros((2, block_size, d_c + d_pe), dtype=torch.float32) for lname in names}
        conn.update_state_after_alloc("verify-new", [0, 1], m)
        conn.bind_connector_metadata(conn.build_connector_meta())
        conn.start_load_kv(forward_context={"kv_caches": dst})
        for lname in names:
            conn.wait_for_layer_load(lname)
            got = dst[lname][0]  # 4 tokens in block 0
            assert torch.equal(got, expected_new[lname]), "Cross-request contamination from slot 0!"
            assert not torch.any(got == -999.0)
        conn.clear_connector_metadata()

        # Even if a spec manually carried stale token_start=0, token_end=4, worker-side
        # query_start_loc + req_ids MUST still win!
        toks_new_2 = [201, 202, 203, 204]
        conn.schedule_save("req_new_2", toks_new_2, token_start=0, token_end=4)
        conn.bind_connector_metadata(conn.build_connector_meta())
        attn_meta_2 = {
            "slot_mapping": [0, 4, 5, 6, 7],
            "req_ids": ["req_cached", "req_new_2"],
            "query_start_loc": [0, 1, 5],
        }
        for lname in names:
            conn.save_kv_layer(lname, paged_kv[lname], attn_metadata=attn_meta_2)
        tel2 = conn.wait_for_save()
        conn.clear_connector_metadata()
        assert tel2["sessions"]["req_new_2"]["num_tokens"] == 4

        m2, _ = conn.get_num_new_matched_tokens("verify-new-2", toks_new_2 + [999], 0)
        assert m2 == 4
        dst2 = {lname: torch.zeros((2, block_size, d_c + d_pe), dtype=torch.float32) for lname in names}
        conn.update_state_after_alloc("verify-new-2", [0, 1], m2)
        conn.bind_connector_metadata(conn.build_connector_meta())
        conn.start_load_kv(forward_context={"kv_caches": dst2})
        for lname in names:
            conn.wait_for_layer_load(lname)
            assert torch.equal(dst2[lname][0], expected_new[lname])
        conn.clear_connector_metadata()

        # Without worker-side query_start_loc/request_token_ranges on a mixed-length batch,
        # save_kv_layer MUST raise ValueError instead of guessing [0:4]!
        sched_out_3 = _FakeSchedOut(
            scheduled_new_reqs=[_FakeNewReq(req_id="req_new_3", prompt_token_ids=[301, 302, 303, 304])],
            num_scheduled_tokens={"req_new_3": 4, "req_cached": 1},
        )
        conn.bind_connector_metadata(conn.build_connector_meta(sched_out_3))
        with pytest.raises(ValueError, match="cross-request"):
            conn.save_kv_layer(names[0], paged_kv[names[0]], attn_metadata={"slot_mapping": [0, 4, 5, 6, 7]})
        conn.get_finished({"req_new_3"})
        conn.clear_connector_metadata()
        assert isinstance(vc._extract_token_ids(toks_new), list)


# ---------------------------------------------------------------------------
# Test 15 (P0-5): evict_session & evict_expired honor active reader pins & cross-process flock
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    sys.platform == "win32",
    reason="Test simulates a cross-process shared lock via fcntl.flock(LOCK_SH); "
    "msvcrt.locking has no shared-lock mode, so this simulation is POSIX-only. "
    "Reader-pin refcount behaviour is covered by other tests on Windows.",
)
def test_15_p0_5_evict_session_and_expired_honor_reader_pins_and_flock(tmp_path: Path):
    """`SessionRegistry.evict_session` and `evict_expired` MUST persist registry.json first
    and route directory deletion strictly through `_try_unlink_superseded_dir`, preserving
    live reader directories until the last reader releases its pin, then reaping cleanly."""
    import fcntl
    import os
    from horizonkv.vllm_connector import _try_unlink_superseded_dir

    torch.manual_seed(1515)
    nvme_dir = tmp_path / "nvme_p0_5"
    d_c, d_pe, num_layers = 64, 16, 1
    sink, hot_window, box_B = 16, 64, 16
    T = 512
    toks = [15000 + i for i in range(T)]
    lname = _layer_names(1)[0]

    needle_pos = sink + 10 * box_B + 5
    needle_c = F.normalize(torch.randn((d_c,)), dim=-1) * math.sqrt(d_c)
    needle_pe = F.normalize(torch.randn((d_pe,)), dim=-1) * math.sqrt(d_pe)
    c_t = torch.randn((T, d_c), dtype=torch.float32) * 0.4
    pe_t = torch.randn((T, d_pe), dtype=torch.float32) * 0.4
    c_t[needle_pos] = needle_c * 3.0
    pe_t[needle_pos] = needle_pe * 3.0

    cfg = HorizonKVConnectorConfig(
        nvme_dir=nvme_dir,
        kv_lora_rank=d_c,
        qk_rope_head_dim=d_pe,
        num_layers=num_layers,
        box_block_size=box_B,
        box_top_blocks=12,
        top_tokens=32,
        k_per_query=6,
        hot_window=hot_window,
        sink=sink,
        mode="dc_box_demand",
        allow_external_demand_attention=True,
        device="cpu",
        dtype=torch.bfloat16,
    )

    with HorizonKVConnector(cfg, role=KVConnectorRole.WORKER) as writer:
        tel = _save_multilayer_prefix(
            writer,
            request_id="save-pinned",
            token_ids=toks,
            c_per_layer=[c_t.to(torch.bfloat16)],
            pe_per_layer=[pe_t.to(torch.bfloat16)],
        )
        ph = tel["sessions"]["save-pinned"]["prefix_hash"]
        sdir = Path(tel["sessions"]["save-pinned"]["session_dir"])

    # 1. Open active reader holding pin on sdir; evict via SessionRegistry while reader is alive
    reader = HorizonKVConnector(cfg, role=KVConnectorRole.WORKER)
    try:
        m, _ = reader.get_num_new_matched_tokens("live-r", toks + [999], 0)
        assert m == T
        reader.update_state_after_alloc("live-r", None, m)
        reader.bind_connector_metadata(reader.build_connector_meta())
        reader.start_load_kv()

        reg = SessionRegistry(nvme_dir)
        assert reg.evict_session(ph) is True
        # Registry entry is removed immediately
        assert reg.list_sessions() == []
        assert reg.lookup_prefix_hash(ph) is None
        # Directory MUST still exist intact while reader pin is active!
        assert sdir.is_dir()
        assert (sdir / "layer_000.mla.blk").is_file()

        # Active reader continues reading without error!
        c_got, pe_got, pos_got, _ = reader.wait_for_layer_load(
            lname,
            request_id="live-r",
            q_nope_abs=needle_c.view(1, 1, d_c).to(torch.bfloat16),
            q_pe=needle_pe.view(1, 1, d_pe).to(torch.bfloat16),
        )
        assert needle_pos in set(pos_got.tolist())
    finally:
        reader.close()

    # Once reader closes and releases its pin, sdir MUST be reaped automatically!
    assert not sdir.exists()
    rem = sorted(p.relative_to(nvme_dir).as_posix() for p in nvme_dir.rglob("*"))
    assert set(rem).issubset({"registry.json", ".registry.lock"})

    # 2. evict_expired also honors reader pins and reaps cleanly on close
    ttl_dir = tmp_path / "nvme_p0_5_ttl"
    ttl_cfg = HorizonKVConnectorConfig(
        nvme_dir=ttl_dir,
        kv_lora_rank=d_c,
        qk_rope_head_dim=d_pe,
        num_layers=1,
        box_block_size=box_B,
        hot_window=hot_window,
        sink=sink,
        session_ttl_s=0.05,
        mode="dc_box_demand",
        allow_external_demand_attention=True,
        device="cpu",
        dtype=torch.bfloat16,
    )
    with HorizonKVConnector(ttl_cfg, role=KVConnectorRole.WORKER) as w:
        t_tel = _save_multilayer_prefix(
            w,
            request_id="save-ttl-pin",
            token_ids=toks,
            c_per_layer=[c_t.to(torch.bfloat16)],
            pe_per_layer=[pe_t.to(torch.bfloat16)],
        )
        ttl_sdir = Path(t_tel["sessions"]["save-ttl-pin"]["session_dir"])

    ttl_reader = HorizonKVConnector(ttl_cfg, role=KVConnectorRole.WORKER)
    try:
        m, _ = ttl_reader.get_num_new_matched_tokens("ttl-r", toks + [999], 0)
        assert m == T
        ttl_reader.update_state_after_alloc("ttl-r", None, m)
        ttl_reader.bind_connector_metadata(ttl_reader.build_connector_meta())
        ttl_reader.start_load_kv()

        time.sleep(0.08)
        evicted = SessionRegistry(ttl_dir).evict_expired()
        assert len(evicted) == 1
        assert ttl_sdir.is_dir()  # Still alive while pinned!
    finally:
        ttl_reader.close()
    assert not ttl_sdir.exists()  # Reaped when pin released!

    # 3. Cross-process advisory flock(LOCK_SH) on .reader.lock blocks premature deletion
    flock_dir = tmp_path / "nvme_p0_5_flock"
    flock_cfg = HorizonKVConnectorConfig(
        nvme_dir=flock_dir,
        kv_lora_rank=d_c,
        qk_rope_head_dim=d_pe,
        num_layers=1,
        box_block_size=box_B,
        hot_window=hot_window,
        sink=sink,
        device="cpu",
        dtype=torch.bfloat16,
    )
    with HorizonKVConnector(flock_cfg, role=KVConnectorRole.WORKER) as w:
        ftel = _save_multilayer_prefix(
            w,
            request_id="save-flock",
            token_ids=toks,
            c_per_layer=[c_t.to(torch.bfloat16)],
            pe_per_layer=[pe_t.to(torch.bfloat16)],
        )
        fph = ftel["sessions"]["save-flock"]["prefix_hash"]
        fsdir = Path(ftel["sessions"]["save-flock"]["session_dir"])

    # Simulate an independent process holding LOCK_SH on .reader.lock
    ext_fd = os.open(str(fsdir / ".reader.lock"), os.O_CREAT | os.O_RDWR, 0o600)
    try:
        fcntl.flock(ext_fd, fcntl.LOCK_SH)
        assert SessionRegistry(flock_dir).evict_session(fph) is True
        assert fsdir.is_dir(), "evict_session deleted directory despite cross-process LOCK_SH!"
    finally:
        fcntl.flock(ext_fd, fcntl.LOCK_UN)
        os.close(ext_fd)
    assert _try_unlink_superseded_dir(fsdir) is True
    assert not fsdir.exists()


# ---------------------------------------------------------------------------
# Test 16 (P0-6): wait_for_save rejects partial-layer / over-length & skips 0-token
# ---------------------------------------------------------------------------


def test_16_p0_6_wait_for_save_rejects_partial_layer_and_preserves_valid_on_zero_token(tmp_path: Path):
    """`wait_for_save` MUST:
      - skip registration & clean up staging dir when all layers saved 0 tokens
        (never clobbering an existing valid registry entry!),
      - raise `ValueError` and remove staging dir when layers disagree or any layer has 0 tokens,
      - raise `ValueError` and remove staging dir when `written_tokens > len(spec.token_ids)`."""
    torch.manual_seed(1616)
    nvme_dir = tmp_path / "nvme_p0_6"
    d_c, d_pe, num_layers = 32, 8, 2
    T = 128
    names = _layer_names(num_layers)
    toks = [16000 + i for i in range(T)]

    cfg = HorizonKVConnectorConfig(
        nvme_dir=nvme_dir,
        kv_lora_rank=d_c,
        qk_rope_head_dim=d_pe,
        num_layers=num_layers,
        box_block_size=16,
        sink=16,
        hot_window=32,
        device="cpu",
        dtype=torch.float32,
    )

    c_layers = [torch.randn((T, d_c)) for _ in range(num_layers)]
    pe_layers = [torch.randn((T, d_pe)) for _ in range(num_layers)]

    with HorizonKVConnector(cfg, role=KVConnectorRole.WORKER) as conn:
        # 1. Establish a valid persisted session first
        tel_valid = _save_multilayer_prefix(
            conn,
            request_id="valid-req",
            token_ids=toks,
            c_per_layer=c_layers,
            pe_per_layer=pe_layers,
        )
        valid_ph = tel_valid["sessions"]["valid-req"]["prefix_hash"]
        valid_dir = Path(tel_valid["sessions"]["valid-req"]["session_dir"])
        assert valid_dir.is_dir()

        # 2. 0-token save for the EXACT SAME prefix_hash MUST NOT clobber the valid entry!
        spec_zero = conn.schedule_save("zero-req", toks)
        zero_sdir = Path(spec_zero.session_dir)
        conn.bind_connector_metadata(conn.build_connector_meta())
        for lname in names:
            conn.save_kv_layer(
                lname,
                (torch.empty((0, d_c)), torch.empty((0, d_pe))),
                attn_metadata={"request_id": "zero-req"},
            )
        tel_zero = conn.wait_for_save()
        conn.clear_connector_metadata()

        assert tel_zero["sessions_saved"] == 0
        assert not zero_sdir.exists(), "0-token staging dir was not cleaned up!"
        entry_after = conn.registry.lookup_prefix_hash(valid_ph)
        assert entry_after is not None
        assert entry_after.num_tokens == T
        assert entry_after.session_path.resolve() == valid_dir.resolve()

        # 3. Partial-layer save (layer 0 written, layer 1 missing) MUST raise ValueError + remove dir
        spec_part = conn.schedule_save("partial-req", toks)
        part_sdir = Path(spec_part.session_dir)
        conn.bind_connector_metadata(conn.build_connector_meta())
        conn.save_kv_layer(names[0], (c_layers[0], pe_layers[0]), attn_metadata={"request_id": "partial-req"})
        with pytest.raises(ValueError, match="Incomplete multi-layer save"):
            conn.wait_for_save()
        conn.clear_connector_metadata()
        assert not part_sdir.exists(), "Partial-layer staging dir leaked!"
        assert conn.registry.lookup_prefix_hash(valid_ph).session_path.resolve() == valid_dir.resolve()

        # 4. Disagreeing layer offsets (layer 0: 64 tokens, layer 1: 32 tokens) MUST raise ValueError
        spec_mismatch = conn.schedule_save("mismatch-req", toks)
        mismatch_sdir = Path(spec_mismatch.session_dir)
        conn.bind_connector_metadata(conn.build_connector_meta())
        conn.save_kv_layer(
            names[0], (c_layers[0][:64], pe_layers[0][:64]), attn_metadata={"request_id": "mismatch-req"}
        )
        conn.save_kv_layer(
            names[1], (c_layers[1][:32], pe_layers[1][:32]), attn_metadata={"request_id": "mismatch-req"}
        )
        with pytest.raises(ValueError, match="Incomplete multi-layer save"):
            conn.wait_for_save()
        conn.clear_connector_metadata()
        assert not mismatch_sdir.exists()

        # 5. written_tokens > len(spec.token_ids) MUST raise ValueError + clean up dir
        short_toks = [17000 + i for i in range(32)]
        spec_over = conn.schedule_save("over-req", short_toks)
        over_sdir = Path(spec_over.session_dir)
        conn.bind_connector_metadata(conn.build_connector_meta())
        for li, lname in enumerate(names):
            conn.save_kv_layer(
                lname, (c_layers[li][:48], pe_layers[li][:48]), attn_metadata={"request_id": "over-req"}
            )
        with pytest.raises(ValueError, match="exceeding len"):
            conn.wait_for_save()
        conn.clear_connector_metadata()
        assert not over_sdir.exists()


# ---------------------------------------------------------------------------
# Test 17 (Opus P0): Prefix-cache num_computed_tokens > 0 never shifts tail to pos 0
# ---------------------------------------------------------------------------


def test_17_opus_p0_prefix_cache_num_computed_tokens_never_shifts_pos_0(tmp_path: Path):
    """When `num_computed_tokens > 0`:
      - Without full `block_ids`, tail tokens MUST NOT be shifted to pos 0 or registered under `token_ids[:sched]`.
      - With full `block_ids`, the full `[0 .. num_computed + num_scheduled)` prefix IS saved at exact positions."""
    torch.manual_seed(1717)
    d_c, d_pe, num_layers = 32, 8, 2
    block_size = 16
    names = _layer_names(num_layers)
    n_computed, n_sched = 64, 64
    T = n_computed + n_sched  # 128
    toks = [18000 + i for i in range(T)]

    @dataclass
    class _FakeNewReqWithHit:
        req_id: str
        prompt_token_ids: list[int]
        num_computed_tokens: int
        block_ids: list[int]

    @dataclass
    class _FakeSchedOutHit:
        scheduled_new_reqs: list[_FakeNewReqWithHit]
        num_scheduled_tokens: dict[str, int]

    # Build paged KV cache: blocks [0..4) hold prefix [0..64) (+15.0), blocks [4..8) hold tail [64..128) (-15.0)
    paged_kv = {}
    prefix_ref = {}
    tail_ref = {}
    for lname in names:
        buf = torch.zeros((10, block_size, d_c + d_pe), dtype=torch.float32)
        p_vals = torch.randn((n_computed, d_c + d_pe)) * 0.5 + 15.0
        t_vals = torch.randn((n_sched, d_c + d_pe)) * 0.5 - 15.0
        buf[0:4] = p_vals.reshape(4, block_size, d_c + d_pe)
        buf[4:8] = t_vals.reshape(4, block_size, d_c + d_pe)
        paged_kv[lname] = buf
        prefix_ref[lname] = p_vals
        tail_ref[lname] = t_vals

    sm_tail = torch.arange(n_computed, T, dtype=torch.long)

    # Part A: Tail-only (NO block_ids) MUST skip and NEVER shift tail to pos 0!
    cfg_a = HorizonKVConnectorConfig(
        nvme_dir=tmp_path / "nvme_p0_tail_only",
        kv_lora_rank=d_c,
        qk_rope_head_dim=d_pe,
        num_layers=num_layers,
        box_block_size=16,
        vllm_block_size=block_size,
        sink=16,
        hot_window=32,
        device="cpu",
        dtype=torch.float32,
    )
    with HorizonKVConnector(cfg_a, role=KVConnectorRole.WORKER) as conn:
        sched_tail = _FakeSchedOutHit(
            scheduled_new_reqs=[
                _FakeNewReqWithHit(
                    req_id="req-tail-only",
                    prompt_token_ids=toks,
                    num_computed_tokens=n_computed,
                    block_ids=[],
                )
            ],
            num_scheduled_tokens={"req-tail-only": n_sched},
        )
        meta = conn.build_connector_meta(sched_tail)
        staging = Path(meta.requests_to_save["req-tail-only"].session_dir)
        conn.bind_connector_metadata(meta)
        for lname in names:
            conn.save_kv_layer(
                lname,
                paged_kv[lname],
                attn_metadata={
                    "slot_mapping": sm_tail,
                    "req_ids": ["req-tail-only"],
                    "query_start_loc": [0, n_sched],
                },
            )
        tel = conn.wait_for_save()
        conn.clear_connector_metadata()

        assert tel["sessions_saved"] == 0
        assert "req-tail-only" in tel["skipped_partial_saves"]
        assert conn.list_sessions() == []
        assert not staging.exists()
        # Crucially, token_ids[:64] MUST NOT match shifted tail KV!
        assert conn.get_num_new_matched_tokens("check-shift", toks[:n_computed] + [999], 0) == (0, False)

    # Part B: With full block_ids covering [0 .. 128), full prefix [0 .. 128) IS saved accurately!
    cfg_b = HorizonKVConnectorConfig(
        nvme_dir=tmp_path / "nvme_p0_full_hit",
        kv_lora_rank=d_c,
        qk_rope_head_dim=d_pe,
        num_layers=num_layers,
        box_block_size=16,
        vllm_block_size=block_size,
        sink=16,
        hot_window=32,
        device="cpu",
        dtype=torch.float32,
    )
    with HorizonKVConnector(cfg_b, role=KVConnectorRole.WORKER) as conn:
        sched_full = _FakeSchedOutHit(
            scheduled_new_reqs=[
                _FakeNewReqWithHit(
                    req_id="req-full-hit",
                    prompt_token_ids=toks,
                    num_computed_tokens=n_computed,
                    block_ids=list(range(8)),
                )
            ],
            num_scheduled_tokens={"req-full-hit": n_sched},
        )
        conn.bind_connector_metadata(conn.build_connector_meta(sched_full))
        for lname in names:
            conn.save_kv_layer(
                lname,
                paged_kv[lname],
                attn_metadata={
                    "slot_mapping": sm_tail,
                    "req_ids": ["req-full-hit"],
                    "query_start_loc": [0, n_sched],
                },
            )
        tel_b = conn.wait_for_save()
        conn.clear_connector_metadata()

        assert tel_b["sessions_saved"] == 1
        assert tel_b["sessions"]["req-full-hit"]["num_tokens"] == T

        m, _ = conn.get_num_new_matched_tokens("verify-full", toks + [999], 0)
        assert m == T
        dst = {lname: torch.zeros((8, block_size, d_c + d_pe), dtype=torch.float32) for lname in names}
        conn.update_state_after_alloc("verify-full", list(range(8)), m)
        conn.bind_connector_metadata(conn.build_connector_meta())
        conn.start_load_kv(forward_context={"kv_caches": dst})
        for lname in names:
            conn.wait_for_layer_load(lname)
            got = dst[lname].reshape(T, d_c + d_pe)
            # Positions [0..16) (L0 sink) MUST match prefix_ref, NEVER tail_ref!
            assert float((got[:16] - prefix_ref[lname][:16]).abs().max()) < 1e-5
            # Positions [96..128) (L1_hot) MUST match tail_ref!
            assert float((got[-32:] - tail_ref[lname][-32:]).abs().max()) < 1e-5
            full_ref = torch.cat([prefix_ref[lname], tail_ref[lname]], dim=0)
            cos = float(F.cosine_similarity(got.reshape(1, -1), full_ref.reshape(1, -1)).item())
            assert cos > 0.999
        conn.clear_connector_metadata()


# ---------------------------------------------------------------------------
# Test 18 (Opus P0): pp_rank & latent geometry namespace isolation + dir naming
# ---------------------------------------------------------------------------


def test_18_opus_p0_pp_rank_and_geometry_namespace_isolation(tmp_path: Path):
    """`pp_rank=0` vs `pp_rank=1` (and differing `(kv_lora_rank, qk_rope_head_dim, num_layers)`)
    MUST produce distinct `prefix_hash`es and distinct `tp{tp}_pp{pp}` directories without colliding."""
    torch.manual_seed(1818)
    nvme_dir = tmp_path / "nvme_p0_pp"
    d_c, d_pe, T = 32, 8, 128
    toks = [19000 + i for i in range(T)]
    lname = _layer_names(1)[0]

    # Direct compute_prefix_hash uniqueness across pp_rank and geometry
    h_pp0 = compute_prefix_hash(toks, tp_rank=0, pp_rank=0, kv_lora_rank=32, qk_rope_head_dim=8, num_layers=1)
    h_pp1 = compute_prefix_hash(toks, tp_rank=0, pp_rank=1, kv_lora_rank=32, qk_rope_head_dim=8, num_layers=1)
    h_dc64 = compute_prefix_hash(toks, tp_rank=0, pp_rank=0, kv_lora_rank=64, qk_rope_head_dim=8, num_layers=1)
    h_pe16 = compute_prefix_hash(toks, tp_rank=0, pp_rank=0, kv_lora_rank=32, qk_rope_head_dim=16, num_layers=1)
    h_nl2 = compute_prefix_hash(toks, tp_rank=0, pp_rank=0, kv_lora_rank=32, qk_rope_head_dim=8, num_layers=2)
    assert len({h_pp0, h_pp1, h_dc64, h_pe16, h_nl2}) == 5

    # Save identical token_ids from pp_rank=0 and pp_rank=1 into the SAME nvme_dir!
    c_pp0 = torch.randn((T, d_c)) + 20.0
    pe_pp0 = torch.randn((T, d_pe)) + 20.0
    c_pp1 = torch.randn((T, d_c)) - 20.0
    pe_pp1 = torch.randn((T, d_pe)) - 20.0

    cfg_pp0 = HorizonKVConnectorConfig(
        nvme_dir=nvme_dir, kv_lora_rank=d_c, qk_rope_head_dim=d_pe, num_layers=1,
        sink=16, hot_window=32, box_block_size=16, tp_rank=0, pp_rank=0, device="cpu", dtype=torch.float32,
    )
    cfg_pp1 = HorizonKVConnectorConfig(
        nvme_dir=nvme_dir, kv_lora_rank=d_c, qk_rope_head_dim=d_pe, num_layers=1,
        sink=16, hot_window=32, box_block_size=16, tp_rank=0, pp_rank=1, device="cpu", dtype=torch.float32,
    )

    with HorizonKVConnector(cfg_pp0, role=KVConnectorRole.WORKER) as w0:
        tel0 = _save_multilayer_prefix(w0, request_id="r0", token_ids=toks, c_per_layer=[c_pp0], pe_per_layer=[pe_pp0])
    with HorizonKVConnector(cfg_pp1, role=KVConnectorRole.WORKER) as w1:
        tel1 = _save_multilayer_prefix(w1, request_id="r1", token_ids=toks, c_per_layer=[c_pp1], pe_per_layer=[pe_pp1])

    assert tel0["sessions"]["r0"]["prefix_hash"] != tel1["sessions"]["r1"]["prefix_hash"]
    dir0 = Path(tel0["sessions"]["r0"]["session_dir"])
    dir1 = Path(tel1["sessions"]["r1"]["session_dir"])
    assert "_tp0_pp0_" in dir0.name
    assert "_tp0_pp1_" in dir1.name
    assert dir0 != dir1
    assert len(SessionRegistry(nvme_dir).list_sessions()) == 2

    # Each PP rank restores strictly its own KV; unsaved pp_rank=2 misses!
    for cfg, ref_c, ref_pe in ((cfg_pp0, c_pp0, pe_pp0), (cfg_pp1, c_pp1, pe_pp1)):
        with HorizonKVConnector(cfg, role=KVConnectorRole.WORKER) as r:
            m, _ = r.get_num_new_matched_tokens("chk", toks + [999], 0)
            assert m == T
            dst = {lname: torch.zeros((T // 16, 16, d_c + d_pe), dtype=torch.float32)}
            r.update_state_after_alloc("chk", list(range(T // 16)), m)
            r.bind_connector_metadata(r.build_connector_meta())
            r.start_load_kv(forward_context={"kv_caches": dst})
            r.wait_for_layer_load(lname)
            got = dst[lname].reshape(T, d_c + d_pe)
            assert float((got[:16, :d_c] - ref_c[:16]).abs().max()) < 1e-5
            assert float((got[:16, d_c:] - ref_pe[:16]).abs().max()) < 1e-5
            r.clear_connector_metadata()

    cfg_pp2 = HorizonKVConnectorConfig(
        nvme_dir=nvme_dir, kv_lora_rank=d_c, qk_rope_head_dim=d_pe, num_layers=1,
        sink=16, hot_window=32, box_block_size=16, tp_rank=0, pp_rank=2, device="cpu", dtype=torch.float32,
    )
    with HorizonKVConnector(cfg_pp2, role=KVConnectorRole.SCHEDULER) as r2:
        assert r2.get_num_new_matched_tokens("miss-pp2", toks + [999], 0) == (0, False)

    # Verify from_vllm_config extracts pipeline_parallel_rank & tensor_parallel_rank
    @dataclass
    class _FakeParallelCfg:
        tensor_parallel_rank: int = 3
        pipeline_parallel_rank: int = 2

    @dataclass
    class _FakeKVTransfer:
        kv_connector_extra_config: dict = field(default_factory=lambda: {"nvme_dir": str(nvme_dir)})

    @dataclass
    class _FakeVCfg:
        parallel_config: _FakeParallelCfg = field(default_factory=_FakeParallelCfg)
        kv_transfer_config: _FakeKVTransfer = field(default_factory=_FakeKVTransfer)

    extracted = HorizonKVConnectorConfig.from_vllm_config(_FakeVCfg())
    assert extracted.tp_rank == 3
    assert extracted.pp_rank == 2


# ---------------------------------------------------------------------------
# Test 19 (Opus P0): Short restore raises RuntimeError instead of uninitialized KV
# ---------------------------------------------------------------------------


def test_19_opus_p0_short_restore_raises_runtime_error(tmp_path: Path):
    """`_full_restore_layer` MUST verify `restored_count == expected_restore_tokens` and
    raise `RuntimeError` when fewer tokens are restored than promised by `num_external_tokens`."""
    from horizonkv.vllm_connector import RequestLoadSpec

    torch.manual_seed(1919)
    nvme_dir = tmp_path / "nvme_p0_short"
    d_c, d_pe, num_layers = 32, 8, 1
    T = 64
    toks = [21000 + i for i in range(T)]
    lname = _layer_names(1)[0]

    cfg = HorizonKVConnectorConfig(
        nvme_dir=nvme_dir, kv_lora_rank=d_c, qk_rope_head_dim=d_pe, num_layers=1,
        sink=16, hot_window=32, box_block_size=16, vllm_block_size=16,
        mode="full_restore", device="cpu", dtype=torch.float32,
    )
    with HorizonKVConnector(cfg, role=KVConnectorRole.WORKER) as conn:
        tel = _save_multilayer_prefix(
            conn, request_id="src-64", token_ids=toks,
            c_per_layer=[torch.randn((T, d_c))], pe_per_layer=[torch.randn((T, d_pe))],
        )
        info = tel["sessions"]["src-64"]

        # Case 1: Spec promises 128 external tokens when persisted session only has 64!
        bad_meta = HorizonConnectorMetadata(
            requests_to_load={
                "req-short-1": RequestLoadSpec(
                    request_id="req-short-1",
                    prefix_hash=info["prefix_hash"],
                    session_id=info["session_id"],
                    session_dir=info["session_dir"],
                    num_external_tokens=128,
                    block_ids=list(range(8)),
                    mode="full_restore",
                    num_computed_tokens=0,
                )
            }
        )
        kv_caches = {lname: torch.zeros((8, 16, d_c + d_pe), dtype=torch.float32)}
        conn.bind_connector_metadata(bad_meta)
        with pytest.raises(RuntimeError, match="Short restore"):
            conn.start_load_kv(forward_context={"kv_caches": kv_caches})
        conn.clear_connector_metadata()

        # Case 2: Session claims offset=64, but stored sink positions are corrupted -> gap in coverage!
        sess = conn._loaded_sessions.get("req-short-2")
        assert sess is None
        good_meta = HorizonConnectorMetadata(
            requests_to_load={
                "req-short-2": RequestLoadSpec(
                    request_id="req-short-2",
                    prefix_hash=info["prefix_hash"],
                    session_id=info["session_id"],
                    session_dir=info["session_dir"],
                    num_external_tokens=64,
                    block_ids=list(range(4)),
                    mode="full_restore",
                    num_computed_tokens=0,
                )
            }
        )
        conn.bind_connector_metadata(good_meta)
        conn.start_load_kv(forward_context={"kv_caches": kv_caches})
        live_sess = conn._loaded_sessions["req-short-2"]
        # Corrupt sink_pos so positions [0..4) are missing while offset stays 64
        live_sess[0].sink_pos[:4] = -1
        with pytest.raises(RuntimeError, match="Short restore"):
            conn._full_restore_layer(
                req_id="req-short-2",
                layer_name=lname,
                layer_idx=0,
                layer_cache=live_sess[0],
                kv_cache=kv_caches[lname],
                block_ids=list(range(4)),
                num_external_tokens=64,
                num_computed_tokens=0,
            )
        conn.clear_connector_metadata()


# ---------------------------------------------------------------------------
# Test 20 (P1-1): full_restore avoids duplicate staged GPU tensors & pops on wait
# ---------------------------------------------------------------------------


def test_20_p1_1_full_restore_no_duplicate_staged_tensors_and_pops_on_wait(tmp_path: Path):
    """When `kv_cache is not None` and `return_restored_tensors=False` (default),
    `full_restore` MUST NOT materialize duplicate KV tensors in `_staged_layer_outputs`,
    and `wait_for_layer_load` MUST pop each layer entry upon consumption."""
    torch.manual_seed(2020)
    nvme_dir = tmp_path / "nvme_p1_1"
    d_c, d_pe, num_layers = 64, 16, 2
    T = 256
    block_size = 16
    names = _layer_names(num_layers)
    toks = [22000 + i for i in range(T)]
    c_orig = [torch.randn((T, d_c)) for _ in range(num_layers)]
    pe_orig = [torch.randn((T, d_pe)) for _ in range(num_layers)]

    cfg = HorizonKVConnectorConfig(
        nvme_dir=nvme_dir, kv_lora_rank=d_c, qk_rope_head_dim=d_pe, num_layers=num_layers,
        sink=16, hot_window=64, box_block_size=16, vllm_block_size=block_size,
        mode="full_restore", device="cpu", dtype=torch.float32,
    )
    assert cfg.return_restored_tensors is False

    with HorizonKVConnector(cfg, role=KVConnectorRole.WORKER) as conn:
        _save_multilayer_prefix(
            conn, request_id="src", token_ids=toks, c_per_layer=c_orig, pe_per_layer=pe_orig
        )

        kv_caches = {
            lname: torch.zeros((T // block_size, block_size, d_c + d_pe), dtype=torch.float32)
            for lname in names
        }
        m, _ = conn.get_num_new_matched_tokens("req-nodup", toks + [999], 0)
        assert m == T
        conn.update_state_after_alloc("req-nodup", list(range(T // block_size)), m)
        conn.bind_connector_metadata(conn.build_connector_meta())
        conn.start_load_kv(forward_context={"kv_caches": kv_caches})

        # Zero duplicate tensor elements retained in _staged_layer_outputs!
        staged_elems = sum(
            c.numel() + pe.numel() + pos.numel()
            for (c, pe, pos, _) in conn._staged_layer_outputs.values()
        )
        assert staged_elems == 0, f"Expected 0 staged tensor elements, got {staged_elems}"
        assert len(conn._staged_layer_outputs) == num_layers

        for li, lname in enumerate(names):
            c_out, pe_out, pos_out, stats = conn.wait_for_layer_load(lname)
            assert c_out.numel() == 0 and pe_out.numel() == 0 and pos_out.numel() == 0
            assert stats["tokens_restored"] == T
            assert stats["tensors_materialized"] is False
            assert stats["pcie_bytes_transferred"] == 0
            # Entry MUST have been popped on wait_for_layer_load!
            assert ("req-nodup", lname) not in conn._staged_layer_outputs
            # And in-place scattered kv_cache MUST match ground truth!
            got = kv_caches[lname].reshape(T, d_c + d_pe)
            ref = torch.cat([c_orig[li], pe_orig[li]], dim=-1)
            assert float(F.cosine_similarity(got.reshape(1, -1), ref.reshape(1, -1)).item()) > 0.999

        assert len(conn._staged_layer_outputs) == 0
        conn.clear_connector_metadata()


# ---------------------------------------------------------------------------
# Test 21 (P1-2): Multi-request block_ids save preserves per-request num_tokens
# ---------------------------------------------------------------------------


def test_21_p1_2_multi_request_block_ids_save_preserves_per_request_num_tokens(tmp_path: Path):
    """Multi-request `block_ids` save with batched `attn_metadata={"num_tokens": 16}` MUST
    preserve each request's own `spec.num_tokens` (`6` and `10`), NOT overwrite both with `16`."""
    torch.manual_seed(2121)
    nvme_dir = tmp_path / "nvme_p1_2"
    d_c, d_pe, num_layers = 32, 8, 1
    block_size = 16
    lname = _layer_names(1)[0]

    cfg = HorizonKVConnectorConfig(
        nvme_dir=nvme_dir, kv_lora_rank=d_c, qk_rope_head_dim=d_pe, num_layers=1,
        sink=4, hot_window=16, box_block_size=4, vllm_block_size=block_size,
        mode="full_restore", device="cpu", dtype=torch.float32,
    )

    paged_kv = torch.full((8, block_size, d_c + d_pe), -888.0, dtype=torch.float32)
    a_vals = torch.randn((6, d_c + d_pe)) + 10.0
    b_vals = torch.randn((10, d_c + d_pe)) - 10.0
    paged_kv[2, :6] = a_vals
    paged_kv[5, :10] = b_vals

    toks_a = [23000 + i for i in range(6)]
    toks_b = [24000 + i for i in range(10)]

    with HorizonKVConnector(cfg, role=KVConnectorRole.WORKER) as conn:
        conn.schedule_save("req-6", toks_a, block_ids=[2])
        conn.schedule_save("req-10", toks_b, block_ids=[5])
        conn.bind_connector_metadata(conn.build_connector_meta())
        conn.save_kv_layer(lname, paged_kv, attn_metadata={"num_tokens": 16})
        tel = conn.wait_for_save()
        conn.clear_connector_metadata()

        assert tel["sessions_saved"] == 2
        assert tel["sessions"]["req-6"]["num_tokens"] == 6
        assert tel["sessions"]["req-10"]["num_tokens"] == 10

        for rid, toks, expected_len, ref in (
            ("chk-6", toks_a, 6, a_vals),
            ("chk-10", toks_b, 10, b_vals),
        ):
            m, _ = conn.get_num_new_matched_tokens(rid, toks + [999], 0)
            assert m == expected_len
            dst = {lname: torch.zeros((1, block_size, d_c + d_pe), dtype=torch.float32)}
            conn.update_state_after_alloc(rid, [0], m)
            conn.bind_connector_metadata(conn.build_connector_meta())
            conn.start_load_kv(forward_context={"kv_caches": dst})
            conn.wait_for_layer_load(lname)
            assert torch.equal(dst[lname][0, :expected_len], ref)
            conn.clear_connector_metadata()


# ---------------------------------------------------------------------------
# Test 22 (P1-3): Superseded-dir TOCTOU recovery & .reader.lock inode check
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    sys.platform == "win32",
    reason="Windows cannot unlink directories containing open files; "
    "superseded-dir TOCTOU cleanup needs platform adaptation.",
)
def test_22_p1_3_superseded_dir_toctou_retry_and_reader_lock_inode_check(tmp_path: Path, monkeypatch):
    """If a concurrent writer supersedes & unlinks `spec.session_dir` between `build_connector_meta`
    and `start_load_kv`, `start_load_kv` MUST recover cleanly via `registry.lookup_prefix_hash`.
    Also verifies `_acquire_reader_pin` checks `.reader.lock` inode identity after `LOCK_SH`."""
    import os
    import horizonkv.vllm_connector as vc

    torch.manual_seed(2222)
    nvme_dir = tmp_path / "nvme_p1_3"
    d_c, d_pe, num_layers = 32, 8, 1
    T = 128
    block_size = 16
    toks = [25000 + i for i in range(T)]
    lname = _layer_names(1)[0]

    cfg = HorizonKVConnectorConfig(
        nvme_dir=nvme_dir, kv_lora_rank=d_c, qk_rope_head_dim=d_pe, num_layers=1,
        sink=16, hot_window=32, box_block_size=16, vllm_block_size=block_size,
        mode="full_restore", device="cpu", dtype=torch.float32,
    )

    c_v1, pe_v1 = torch.randn((T, d_c)) + 5.0, torch.randn((T, d_pe)) + 5.0
    c_v2, pe_v2 = torch.randn((T, d_c)) - 5.0, torch.randn((T, d_pe)) - 5.0

    with HorizonKVConnector(cfg, role=KVConnectorRole.WORKER) as w1:
        tel1 = _save_multilayer_prefix(w1, request_id="v1", token_ids=toks, c_per_layer=[c_v1], pe_per_layer=[pe_v1])
        dir_v1 = Path(tel1["sessions"]["v1"]["session_dir"])

    # Reader builds meta pointing at dir_v1 BEFORE writer 2 supersedes & unlinks dir_v1!
    with HorizonKVConnector(cfg, role=KVConnectorRole.WORKER) as reader:
        m, _ = reader.get_num_new_matched_tokens("toctou-req", toks + [999], 0)
        assert m == T
        reader.update_state_after_alloc("toctou-req", list(range(T // block_size)), m)
        meta = reader.build_connector_meta()
        assert Path(meta.requests_to_load["toctou-req"].session_dir).resolve() == dir_v1.resolve()

        # Concurrent writer supersedes & deletes dir_v1 right before start_load_kv!
        with HorizonKVConnector(cfg, role=KVConnectorRole.WORKER) as w2:
            tel2 = _save_multilayer_prefix(w2, request_id="v2", token_ids=toks, c_per_layer=[c_v2], pe_per_layer=[pe_v2])
            dir_v2 = Path(tel2["sessions"]["v2"]["session_dir"])
        assert not dir_v1.exists()
        assert dir_v2.is_dir()

        # Reader recovers seamlessly onto dir_v2 without FileNotFoundError!
        kv_caches = {lname: torch.zeros((T // block_size, block_size, d_c + d_pe), dtype=torch.float32)}
        reader.bind_connector_metadata(meta)
        info = reader.start_load_kv(forward_context={"kv_caches": kv_caches})
        assert info["requests_loaded"] == 1
        assert Path(reader._loaded_specs["toctou-req"].session_dir).resolve() == dir_v2.resolve()
        reader.wait_for_layer_load(lname)
        got = kv_caches[lname].reshape(T, d_c + d_pe)
        assert float((got[:16, :d_c] - c_v2[:16]).abs().max()) < 1e-5
        reader.clear_connector_metadata()

    # Verify _acquire_reader_pin retries when .reader.lock inode is replaced between open and flock
    race_dir = tmp_path / "race_lock_dir"
    race_dir.mkdir()
    real_flock = vc.fcntl.flock
    injected = {"done": False}

    def _racy_flock(fd: int, op: int) -> None:
        if not injected["done"] and op == vc.fcntl.LOCK_SH:
            injected["done"] = True
            lp = race_dir / ".reader.lock"
            lp.unlink(missing_ok=True)
            # Replace with a brand-new inode!
            new_fd = os.open(str(lp), os.O_CREAT | os.O_RDWR, 0o600)
            os.close(new_fd)
        return real_flock(fd, op)

    monkeypatch.setattr(vc.fcntl, "flock", _racy_flock)
    pin_fd = vc._acquire_reader_pin(race_dir)
    try:
        assert pin_fd is not None
        assert injected["done"] is True
        assert os.fstat(pin_fd).st_ino == (race_dir / ".reader.lock").stat().st_ino
    finally:
        vc._release_reader_pin(race_dir, pin_fd)


# ---------------------------------------------------------------------------
# Test 23 (P1 FP8 guard + all P2 fixes)
# ---------------------------------------------------------------------------


def test_23_p1_fp8_guard_and_p2_fixes(tmp_path: Path, monkeypatch):
    """Verify:
      - P1 FP8 guard raises `NotImplementedError` on FP8 config, save, and load;
      - P2 `pcie_bytes_transferred == 0` on CPU in `full_restore`;
      - P2 `_extract_token_ids(torch.tensor([1, 2, 3])) == [1, 2, 3]`;
      - P2 `evict_box_page_cache=False` skips `_fadvise_dontneed` on `_box_fd`;
      - P2 `_session_id_index` cleans stale mappings when re-registering `session_id` under new `prefix_hash`;
      - P2 `dec_c`/`dec_pe`/`dec_pos` restored in `state.npz` fallback loader."""
    import horizonkv.vllm_connector as vc

    torch.manual_seed(2323)

    # 1. P2: _extract_token_ids handles torch.Tensor
    assert vc._extract_token_ids(torch.tensor([1, 2, 3])) == [1, 2, 3]
    assert vc._extract_token_ids(torch.tensor([[4, 5], [6, 7]])) == [4, 5, 6, 7]

    # 2. P1: FP8 guard on config, save_kv_layer, and start_load_kv
    for fp8_dt_name in ("float8_e4m3fn", "float8_e5m2"):
        fp8_dt = getattr(torch, fp8_dt_name, None)
        if fp8_dt is not None:
            with pytest.raises(NotImplementedError, match="FP8 paged KV caches"):
                HorizonKVConnectorConfig(nvme_dir=tmp_path / "fp8_cfg", dtype=fp8_dt)
    with pytest.raises(NotImplementedError, match="FP8 paged KV caches"):
        HorizonKVConnectorConfig(nvme_dir=tmp_path / "fp8_str", dtype="fp8_e4m3")

    d_c, d_pe, T = 32, 8, 128
    lname = _layer_names(1)[0]
    toks = torch.arange(26000, 26000 + T, dtype=torch.long)

    base_cfg = HorizonKVConnectorConfig(
        nvme_dir=tmp_path / "nvme_p2",
        kv_lora_rank=d_c,
        qk_rope_head_dim=d_pe,
        num_layers=1,
        sink=16,
        hot_window=32,
        box_block_size=16,
        vllm_block_size=16,
        mode="full_restore",
        device="cpu",
        dtype=torch.float32,
    )
    with HorizonKVConnector(base_cfg, role=KVConnectorRole.WORKER) as conn:
        fp8_dt = getattr(torch, "float8_e4m3fn", None)
        if fp8_dt is not None:
            conn.schedule_save("fp8-save", toks)
            conn.bind_connector_metadata(conn.build_connector_meta())
            fp8_kv = torch.zeros((8, 16, d_c + d_pe), dtype=torch.float32).to(fp8_dt)
            with pytest.raises(NotImplementedError, match="FP8 paged KV caches"):
                conn.save_kv_layer(lname, fp8_kv, attn_metadata={"request_id": "fp8-save"})
            conn.clear_connector_metadata()
            assert len(conn._active_save_sessions) == 0

        # Valid save using torch.Tensor token_ids!
        c_t = torch.randn((T, d_c))
        pe_t = torch.randn((T, d_pe))
        tel = _save_multilayer_prefix(
            conn, request_id="p2-save", token_ids=toks, c_per_layer=[c_t], pe_per_layer=[pe_t]
        )
        assert tel["sessions_saved"] == 1

        if fp8_dt is not None:
            m, _ = conn.get_num_new_matched_tokens("fp8-load", torch.cat([toks, torch.tensor([999])]), 0)
            assert m == T
            conn.update_state_after_alloc("fp8-load", list(range(T // 16)), m)
            conn.bind_connector_metadata(conn.build_connector_meta())
            fp8_dst = {lname: torch.zeros((8, 16, d_c + d_pe), dtype=torch.float32).to(fp8_dt)}
            with pytest.raises(NotImplementedError, match="FP8 paged KV caches"):
                conn.start_load_kv(forward_context={"kv_caches": fp8_dst})
            conn.clear_connector_metadata()
            assert len(conn._loaded_reader_pins) == 0

        # 3. P2: CPU pcie_bytes_transferred == 0 in full_restore
        m, _ = conn.get_num_new_matched_tokens("cpu-pcie", torch.cat([toks, torch.tensor([999])]), 0)
        assert m == T
        dst = {lname: torch.zeros((8, 16, d_c + d_pe), dtype=torch.float32)}
        conn.update_state_after_alloc("cpu-pcie", list(range(8)), m)
        conn.bind_connector_metadata(conn.build_connector_meta())
        conn.start_load_kv(forward_context={"kv_caches": dst})
        _, _, _, stats = conn.wait_for_layer_load(lname)
        assert stats["pcie_bytes_transferred"] == 0
        conn.clear_connector_metadata()

    # 4. P2: evict_box_page_cache=False MUST NOT call _fadvise_dontneed on _box_fd
    fadvise_fds: list[int] = []
    monkeypatch.setattr(vc, "_fadvise_dontneed", lambda fd, off=0, length=0: fadvise_fds.append(fd))
    nobox_cfg = HorizonKVConnectorConfig(
        nvme_dir=tmp_path / "nvme_p2",
        kv_lora_rank=d_c,
        qk_rope_head_dim=d_pe,
        num_layers=1,
        sink=16,
        hot_window=32,
        box_block_size=16,
        evict_box_page_cache=False,
        mode="dc_box_demand",
        allow_external_demand_attention=True,
        device="cpu",
        dtype=torch.float32,
    )
    with HorizonKVConnector(nobox_cfg, role=KVConnectorRole.WORKER) as r_nobox:
        m, _ = r_nobox.get_num_new_matched_tokens("nobox-req", torch.cat([toks, torch.tensor([999])]), 0)
        assert m == T
        r_nobox.update_state_after_alloc("nobox-req", None, m)
        r_nobox.bind_connector_metadata(r_nobox.build_connector_meta())
        r_nobox.start_load_kv()
        layer0 = r_nobox._loaded_sessions["nobox-req"][0]
        assert layer0.evict_box_page_cache is False
        assert layer0._blk_fd in fadvise_fds
        assert layer0._box_fd not in fadvise_fds

    # 5. P2: _session_id_index stale entry cleanup when re-registering same session_id under new prefix_hash
    sid_dir = tmp_path / "nvme_p2_sid"
    sid_cfg = HorizonKVConnectorConfig(
        nvme_dir=sid_dir, kv_lora_rank=d_c, qk_rope_head_dim=d_pe, num_layers=1,
        sink=16, hot_window=32, box_block_size=16, device="cpu", dtype=torch.float32,
    )
    toks_1 = [27000 + i for i in range(64)]
    toks_2 = [28000 + i for i in range(64)]
    with HorizonKVConnector(sid_cfg, role=KVConnectorRole.WORKER) as w:
        t1 = _save_multilayer_prefix(
            w, request_id="s1", token_ids=toks_1,
            c_per_layer=[torch.randn((64, d_c))], pe_per_layer=[torch.randn((64, d_pe))],
            session_id="reused-sid",
        )
        ph1 = t1["sessions"]["s1"]["prefix_hash"]
        t2 = _save_multilayer_prefix(
            w, request_id="s2", token_ids=toks_2,
            c_per_layer=[torch.randn((64, d_c))], pe_per_layer=[torch.randn((64, d_pe))],
            session_id="reused-sid",
        )
        ph2 = t2["sessions"]["s2"]["prefix_hash"]
        assert ph1 != ph2

    # Both in-memory and after fresh reload, "reused-sid" MUST map strictly to ph2!
    reg_fresh = SessionRegistry(sid_dir)
    assert reg_fresh.lookup_session_id("reused-sid").prefix_hash == ph2
    assert reg_fresh.lookup_prefix_hash(ph1) is not None  # Older prefix still addressable by hash!
    assert reg_fresh.evict_session("reused-sid") is True
    reg_after_evict = SessionRegistry(sid_dir)
    assert reg_after_evict.lookup_session_id("reused-sid") is None  # Never resurrected as ph1!

    # 6. P2: state.npz fallback loader restores dec_c / dec_pe / dec_pos when present
    dec_dir = tmp_path / "nvme_p2_dec"
    dec_sess_dir = dec_dir / "sess_dec"
    from horizonkv.torch_mla import TorchHorizonMLASession

    sess = TorchHorizonMLASession(
        num_layers=1,
        kv_lora_rank=d_c,
        qk_rope_head_dim=d_pe,
        sink=16,
        hot_window=32,
        box_block_size=16,
        refresh_interval=4,
        disk_dir=dec_sess_dir,
        device="cpu",
        dtype=torch.bfloat16,
        unlink_on_close=False,
    )
    sess[0].update(torch.randn((T, d_c), dtype=torch.bfloat16), torch.randn((T, d_pe), dtype=torch.bfloat16))
    # Populate decode working set (_dec_c, _dec_pe, _dec_pos) via single-token query
    q_c = torch.randn((2, 1, d_c), dtype=torch.bfloat16)
    q_pe = torch.randn((2, 1, d_pe), dtype=torch.bfloat16)
    sess[0].fetch_active_latents(q_c, q_pe, query_l4=True, return_positions=True)
    assert sess[0]._dec_c is not None and sess[0]._dec_c.shape[0] > 0
    orig_dec_c = sess[0]._dec_c.clone()
    orig_dec_pe = sess[0]._dec_pe.clone()
    orig_dec_pos = sess[0]._dec_pos.clone()
    orig_dec_age = sess[0]._dec_age

    vc._save_torch_mla_session_atomic(
        sess,
        dec_sess_dir,
        prefix_hash="deadbeef",
        session_id="sess-dec",
        request_id="req-dec",
        layer_name_to_idx={lname: 0},
    )
    sess.close()

    # Force portable state.npz fallback by removing session_meta.json & hot_state.pt
    (dec_sess_dir / "session_meta.json").unlink()
    (dec_sess_dir / "hot_state.pt").unlink()

    reloaded = vc._load_torch_mla_session_from_dir(
        dec_sess_dir,
        device="cpu",
        dtype=torch.bfloat16,
        box_scan_device="auto",
        score_device="auto",
    )
    try:
        assert reloaded[0]._dec_c is not None
        assert torch.equal(reloaded[0]._dec_c, orig_dec_c)
        assert torch.equal(reloaded[0]._dec_pe, orig_dec_pe)
        assert torch.equal(reloaded[0]._dec_pos, orig_dec_pos)
        assert reloaded[0]._dec_age == orig_dec_age
    finally:
        reloaded.close()


# ---------------------------------------------------------------------------
# Test 24: vLLM 0.32.0 keyword vllm_config constructor + SBOX-8 / tier_policy config
# ---------------------------------------------------------------------------


def test_vllm_keyword_vllm_config_constructor_and_sbox_tier_config(tmp_path: Path, monkeypatch):
    """Verify Issue #11 keyword constructor `HorizonKVConnector(vllm_config=..., role=..., kv_cache_config=...)`,
    all positional/config/error forms, and propagation of `sbox_size`, `box_index_mode`, `tier_policy`,
    and `host_ram_budget_mib` through `HorizonKVConnectorConfig` into `TorchHorizonMLASession`
    (including `.mla.sbox` creation on save)."""
    import horizonkv.vllm_connector as vc
    from horizonkv.torch_mla import TorchHorizonMLASession

    torch.manual_seed(2424)
    nvme_dir = tmp_path / "nvme_issue11"
    d_c, d_pe, num_layers = 64, 16, 2
    sink, hot_window, box_B = 16, 64, 16
    T = 512  # n_cold = 432 -> 27 blocks -> 3 SBOX-8 superboxes!

    from types import SimpleNamespace

    def _make_mock_vllm_cfg(extra_cfg: dict):
        return SimpleNamespace(
            model_config=SimpleNamespace(
                hf_config=SimpleNamespace(
                    kv_lora_rank=d_c,
                    qk_rope_head_dim=d_pe,
                    num_hidden_layers=num_layers,
                ),
                dtype=torch.float32,
                model="deepseek-ai/DeepSeek-V3",
            ),
            cache_config=SimpleNamespace(block_size=16),
            device_config=SimpleNamespace(device_type="cpu"),
            kv_transfer_config=SimpleNamespace(
                kv_connector_extra_config=dict(extra_cfg),
            ),
        )

    mock_kcc = SimpleNamespace(num_layers=num_layers, num_blocks=64)

    # 1. Verify ambiguous both-passed and neither-passed raise TypeError
    plain_cfg = HorizonKVConnectorConfig(
        nvme_dir=nvme_dir,
        kv_lora_rank=d_c,
        qk_rope_head_dim=d_pe,
        num_layers=num_layers,
        device="cpu",
        dtype=torch.float32,
    )
    mock_cfg_parse = _make_mock_vllm_cfg(
        {
            "nvme_dir": str(nvme_dir),
            "sink": sink,
            "hot_window": hot_window,
            "box_block_size": box_B,
            "sbox_size": 8,
            "box_index_mode": "ram",
            "tier_policy": "ram_first",
            "host_ram_budget_mib": 128.5,
        }
    )

    with pytest.raises(TypeError, match="both `config` and `vllm_config`"):
        HorizonKVConnector(plain_cfg, KVConnectorRole.WORKER, mock_kcc, vllm_config=mock_cfg_parse)
    with pytest.raises(TypeError, match="requires `config` or `vllm_config`"):
        HorizonKVConnector()

    # 2. Verify validation of new v0.4.0/v0.5.0 config fields
    with pytest.raises(ValueError, match="sbox_size"):
        HorizonKVConnectorConfig(nvme_dir=nvme_dir, sbox_size=-1)
    with pytest.raises(ValueError, match="box_index_mode"):
        HorizonKVConnectorConfig(nvme_dir=nvme_dir, box_index_mode="invalid")
    with pytest.raises(ValueError, match="tier_policy"):
        HorizonKVConnectorConfig(nvme_dir=nvme_dir, tier_policy="invalid")
    with pytest.raises(ValueError, match="host_ram_budget_mib"):
        HorizonKVConnectorConfig(nvme_dir=nvme_dir, host_ram_budget_mib=-5.0)

    # 3. Verify all constructor forms: keyword vllm_config, positional vllm_config, keyword config
    with HorizonKVConnector(
        vllm_config=mock_cfg_parse,
        role=KVConnectorRole.WORKER,
        kv_cache_config=mock_kcc,
    ) as kw_conn:
        assert isinstance(kw_conn, KVConnectorBase_V1)
        assert kw_conn.role == KVConnectorRole.WORKER
        assert kw_conn._vllm_config is mock_cfg_parse
        assert kw_conn._kv_cache_config is mock_kcc
        assert kw_conn.config.sbox_size == 8
        assert kw_conn.config.box_index_mode == "ram"
        assert kw_conn.config.tier_policy == "ram_first"
        assert kw_conn.config.host_ram_budget_mib == pytest.approx(128.5)

    with HorizonKVConnector(mock_cfg_parse, KVConnectorRole.SCHEDULER, mock_kcc) as pos_conn:
        assert pos_conn.role == KVConnectorRole.SCHEDULER
        assert pos_conn.config.sbox_size == 8
        assert pos_conn.config.box_index_mode == "ram"
        assert pos_conn.config.tier_policy == "ram_first"
        assert pos_conn.config.host_ram_budget_mib == pytest.approx(128.5)

    with HorizonKVConnector(config=plain_cfg, role=KVConnectorRole.WORKER) as cfg_kw_conn:
        assert cfg_kw_conn.config is plain_cfg
        assert cfg_kw_conn.config.sbox_size == 8
        assert cfg_kw_conn.config.box_index_mode == "disk"
        assert cfg_kw_conn.config.tier_policy == "nvme"
        assert cfg_kw_conn.config.host_ram_budget_mib is None

    # 4. Save via keyword-constructed connector and verify .mla.sbox creation + disk_bytes accounting
    save_vllm_cfg = _make_mock_vllm_cfg(
        {
            "nvme_dir": str(nvme_dir),
            "sink": sink,
            "hot_window": hot_window,
            "box_block_size": box_B,
            "sbox_size": 8,
            "box_index_mode": "disk",
            "tier_policy": "nvme",
            "host_ram_budget_mib": 64.0,
            "mode": "full_restore",
        }
    )
    token_ids = [41000 + i for i in range(T)]
    c_layers = [torch.randn((T, d_c), dtype=torch.float32) for _ in range(num_layers)]
    pe_layers = [torch.randn((T, d_pe), dtype=torch.float32) for _ in range(num_layers)]

    with HorizonKVConnector(
        vllm_config=save_vllm_cfg,
        role=KVConnectorRole.WORKER,
        kv_cache_config=mock_kcc,
    ) as writer:
        tel = _save_multilayer_prefix(
            writer,
            request_id="req-issue11-save",
            token_ids=token_ids,
            c_per_layer=c_layers,
            pe_per_layer=pe_layers,
            chunk_size=256,
        )
        assert tel["sessions_saved"] == 1
        assert tel["host_bytes"] == 0
        sdir = Path(tel["sessions"]["req-issue11-save"]["session_dir"])
        for li in range(num_layers):
            assert (sdir / f"layer_{li:03d}.mla.blk").is_file()
            assert (sdir / f"layer_{li:03d}.mla.box").is_file()
            sbox_path = sdir / f"layer_{li:03d}.mla.sbox"
            assert sbox_path.is_file(), f"Expected .mla.sbox file for layer {li} with sbox_size=8"
            assert sbox_path.stat().st_size > 0
        assert writer.disk_bytes() == tel["nvme_bytes"]
        assert writer.disk_bytes() > 0

    # 5. Cold load via keyword-constructed connector with non-default box_index_mode="ram"
    load_vllm_cfg = _make_mock_vllm_cfg(
        {
            "nvme_dir": str(nvme_dir),
            "sink": sink,
            "hot_window": hot_window,
            "box_block_size": box_B,
            "sbox_size": 8,
            "box_index_mode": "ram",
            "tier_policy": "nvme",
            "host_ram_budget_mib": 64.0,
            "mode": "dc_box_demand",
            "allow_external_demand_attention": True,
        }
    )
    with HorizonKVConnector(
        vllm_config=load_vllm_cfg,
        role=KVConnectorRole.WORKER,
        kv_cache_config=mock_kcc,
    ) as reader:
        matched, load_async = reader.get_num_new_matched_tokens(
            "req-issue11-load", token_ids + [99999], num_computed_tokens=0
        )
        assert matched == T
        assert load_async is False
        reader.update_state_after_alloc("req-issue11-load", None, matched)
        reader.bind_connector_metadata(reader.build_connector_meta())
        reader.start_load_kv()
        loaded_sess = reader._loaded_sessions["req-issue11-load"]
        if hasattr(loaded_sess, "tier_policy"):
            assert loaded_sess.tier_policy == "nvme"
        if hasattr(loaded_sess, "host_ram_budget_mib"):
            assert loaded_sess.host_ram_budget_mib == pytest.approx(64.0)
        for li in range(num_layers):
            layer = loaded_sess[li]
            assert layer.sbox_size == 8
            assert layer.n_sboxes == (432 // 16) // 8  # 27 // 8 == 3
            assert layer.box_index_mode == "ram"
            if hasattr(layer, "tier_policy"):
                assert layer.tier_policy == "nvme"
            if hasattr(layer, "host_ram_budget_mib"):
                assert layer.host_ram_budget_mib == pytest.approx(64.0 / num_layers)

    # 6. Verify all 4 v0.4.0/v0.5.0 kwargs are forwarded to TorchHorizonMLASession save & load_session
    #    whenever TorchHorizonMLASession exposes those parameters.
    recorded_save: list[dict] = []
    recorded_load: list[dict] = []
    real_cls = TorchHorizonMLASession

    class _SpySession:
        def __new__(
            cls,
            *args,
            sbox_size: int = 8,
            box_index_mode: str = "disk",
            tier_policy: str = "nvme",
            host_ram_budget_mib: float | None = None,
            **kwargs,
        ):
            recorded_save.append(
                {
                    "sbox_size": sbox_size,
                    "box_index_mode": box_index_mode,
                    "tier_policy": tier_policy,
                    "host_ram_budget_mib": host_ram_budget_mib,
                }
            )
            fwd = vc._filter_supported_kwargs(
                real_cls,
                {
                    "sbox_size": sbox_size,
                    "box_index_mode": box_index_mode,
                    "tier_policy": tier_policy,
                    "host_ram_budget_mib": host_ram_budget_mib,
                },
            )
            return real_cls(*args, **fwd, **kwargs)

        @classmethod
        def load_session(
            cls,
            session_dir,
            *,
            sbox_size: int | None = None,
            box_index_mode: str | None = None,
            tier_policy: str | None = None,
            host_ram_budget_mib: float | None = None,
            **kwargs,
        ):
            recorded_load.append(
                {
                    "sbox_size": sbox_size,
                    "box_index_mode": box_index_mode,
                    "tier_policy": tier_policy,
                    "host_ram_budget_mib": host_ram_budget_mib,
                }
            )
            fwd = vc._filter_supported_kwargs(
                real_cls.load_session,
                {
                    "sbox_size": sbox_size,
                    "box_index_mode": box_index_mode,
                    "tier_policy": tier_policy,
                    "host_ram_budget_mib": host_ram_budget_mib,
                },
            )
            return real_cls.load_session(session_dir, **fwd, **kwargs)

    spy_dir = tmp_path / "nvme_spy_forward"
    spy_vllm_cfg = _make_mock_vllm_cfg(
        {
            "nvme_dir": str(spy_dir),
            "sink": sink,
            "hot_window": hot_window,
            "box_block_size": box_B,
            "sbox_size": 4,
            "box_index_mode": "ram",
            "tier_policy": "ram_first",
            "host_ram_budget_mib": 512.0,
            "mode": "dc_box_demand",
            "allow_external_demand_attention": True,
        }
    )
    monkeypatch.setattr(vc, "TorchHorizonMLASession", _SpySession)
    with HorizonKVConnector(
        vllm_config=spy_vllm_cfg,
        role=KVConnectorRole.WORKER,
        kv_cache_config=mock_kcc,
    ) as spy_conn:
        _save_multilayer_prefix(
            spy_conn,
            request_id="req-spy",
            token_ids=token_ids,
            c_per_layer=c_layers,
            pe_per_layer=pe_layers,
        )
        m, _ = spy_conn.get_num_new_matched_tokens("req-spy-load", token_ids + [99999], 0)
        assert m == T
        spy_conn.update_state_after_alloc("req-spy-load", None, m)
        spy_conn.bind_connector_metadata(spy_conn.build_connector_meta())
        spy_conn.start_load_kv()

    assert recorded_save == [
        {
            "sbox_size": 4,
            "box_index_mode": "ram",
            "tier_policy": "ram_first",
            "host_ram_budget_mib": 512.0,
        }
    ]
    assert recorded_load == [
        {
            "sbox_size": 4,
            "box_index_mode": "ram",
            "tier_policy": "ram_first",
            "host_ram_budget_mib": 512.0,
        }
    ]


# ---------------------------------------------------------------------------
# Test 25: Multi-layer MPS (or CPU fallback) full_restore + dc_box_demand roundtrip
# ---------------------------------------------------------------------------


def test_vllm_connector_mps_multilayer_roundtrip(tmp_path: Path):
    """Full multi-layer save -> cold reload -> `full_restore` paged KV scatter + `dc_box_demand`
    on Apple Silicon MPS (when available, else CPU), verifying tensor device placement
    and exact numerical parity."""
    target_device = "mps" if torch.backends.mps.is_available() else "cpu"
    dev = torch.device(target_device)

    torch.manual_seed(2525)
    nvme_dir = tmp_path / f"nvme_roundtrip_{target_device}"
    d_c, d_pe, num_layers = 64, 16, 4
    sink, hot_window, box_B, block_size = 16, 64, 16, 16
    T = 512  # 16 sink + 432 cold (27 B=16 blocks -> 3 SBOX-8 superboxes) + 64 hot
    H = 4
    num_req_blocks = T // block_size  # 32 blocks
    total_pool_blocks = 48

    # Plant 1 high-SNR cold needle per layer, including cross-block boundaries
    needle_positions = [
        sink + 3 * box_B + 15,   # crosses block 3 -> 4
        sink + 9 * box_B + 0,    # crosses block 8 <- 9
        sink + 15 * box_B + 14,  # crosses block 15 -> 16
        sink + 21 * box_B + 7,   # interior of block 21
    ]

    c_orig: list[torch.Tensor] = []
    pe_orig: list[torch.Tensor] = []
    needle_c_list: list[torch.Tensor] = []
    needle_pe_list: list[torch.Tensor] = []

    for li in range(num_layers):
        nc = F.normalize(torch.randn((d_c,), dtype=torch.float32), dim=-1) * math.sqrt(d_c)
        npe = F.normalize(torch.randn((d_pe,), dtype=torch.float32), dim=-1) * math.sqrt(d_pe)
        c_t = torch.randn((T, d_c), dtype=torch.float32) * 0.5
        pe_t = torch.randn((T, d_pe), dtype=torch.float32) * 0.5
        pos = needle_positions[li]
        c_t[pos] = nc * 2.5
        pe_t[pos] = npe * 2.5
        c_orig.append(c_t.to(dev))
        pe_orig.append(pe_t.to(dev))
        needle_c_list.append(nc.to(dev))
        needle_pe_list.append(npe.to(dev))

    token_ids = [51000 + i for i in range(T)]
    names = _layer_names(num_layers)

    from types import SimpleNamespace

    def _make_vllm_cfg(mode: str, allow_demand: bool = False):
        return SimpleNamespace(
            model_config=SimpleNamespace(
                hf_config=SimpleNamespace(
                    kv_lora_rank=d_c,
                    qk_rope_head_dim=d_pe,
                    num_hidden_layers=num_layers,
                ),
                dtype=torch.float32,
                model="deepseek-ai/DeepSeek-V3",
            ),
            cache_config=SimpleNamespace(block_size=block_size),
            device_config=SimpleNamespace(device_type=target_device),
            kv_transfer_config=SimpleNamespace(
                kv_connector_extra_config={
                    "nvme_dir": str(nvme_dir),
                    "sink": sink,
                    "hot_window": hot_window,
                    "box_block_size": box_B,
                    "sbox_size": 8,
                    "box_index_mode": "disk",
                    "tier_policy": "nvme",
                    "box_top_blocks": 8,
                    "top_tokens": 32,
                    "k_per_query": 4,
                    "max_cand_blocks": 12,
                    "max_l4_tokens": 96,
                    "mode": mode,
                    "allow_external_demand_attention": allow_demand,
                    "device": target_device,
                    "dtype": "float32",
                }
            ),
        )

    # 1. Save all 4 layers from target_device tensors via keyword vllm_config constructor
    with HorizonKVConnector(
        vllm_config=_make_vllm_cfg("full_restore"),
        role=KVConnectorRole.WORKER,
    ) as writer:
        tel = _save_multilayer_prefix(
            writer,
            request_id="req-mps-save",
            token_ids=token_ids,
            c_per_layer=c_orig,
            pe_per_layer=pe_orig,
            chunk_size=256,
        )
        assert tel["sessions_saved"] == 1
        assert tel["host_bytes"] == 0
        sdir = Path(tel["sessions"]["req-mps-save"]["session_dir"])
        for li in range(num_layers):
            assert (sdir / f"layer_{li:03d}.mla.blk").is_file()
            assert (sdir / f"layer_{li:03d}.mla.box").is_file()
            assert (sdir / f"layer_{li:03d}.mla.sbox").is_file()

    # 2. Cold reload #1: full_restore paged KV scatter directly onto target_device
    perm = torch.randperm(total_pool_blocks).tolist()
    alloc_block_ids = perm[:num_req_blocks]
    free_block_ids = perm[num_req_blocks:]
    kv_caches = {
        lname: torch.zeros((total_pool_blocks, block_size, d_c + d_pe), device=dev, dtype=torch.float32)
        for lname in names
    }

    with HorizonKVConnector(
        vllm_config=_make_vllm_cfg("full_restore"),
        role=KVConnectorRole.WORKER,
    ) as restorer:
        matched, load_async = restorer.get_num_new_matched_tokens(
            "req-mps-full", token_ids + [99999], num_computed_tokens=0
        )
        assert matched == T
        assert load_async is False
        restorer.update_state_after_alloc("req-mps-full", blocks=alloc_block_ids, num_external_tokens=matched)
        restorer.bind_connector_metadata(restorer.build_connector_meta())
        load_summary = restorer.start_load_kv(
            forward_context={"kv_caches": kv_caches},
            return_restored_tensors=True,
        )
        assert load_summary["requests_loaded"] == 1
        assert load_summary["host_bytes"] == 0

        for li, lname in enumerate(names):
            c_out, pe_out, positions, stats = restorer.wait_for_layer_load(lname)
            assert stats["mode"] == "full_restore"
            assert stats["tokens_restored"] == T
            assert stats["blocks_scattered"] == num_req_blocks
            assert c_out.device.type == target_device
            assert pe_out.device.type == target_device
            assert positions.device.type == target_device
            assert kv_caches[lname].device.type == target_device

            # Free blocks untouched
            assert float(kv_caches[lname][free_block_ids].abs().max().item()) == 0.0

            scattered = kv_caches[lname][alloc_block_ids].reshape(T, d_c + d_pe)
            c_paged = scattered[:, :d_c]
            pe_paged = scattered[:, d_c:]
            assert torch.equal(c_paged, c_out)
            assert torch.equal(pe_paged, pe_out)

            # Exact parity on unquantized L0 sinks & L1_hot
            assert float((c_paged[:sink] - c_orig[li][:sink]).abs().max().item()) < 1e-5
            assert float((c_paged[-hot_window:] - c_orig[li][-hot_window:]).abs().max().item()) < 1e-5

            # Exact int8 dequant parity (cos > 0.999) on cold archive & full sequence
            cold_slice = slice(sink, T - hot_window)
            cos_cold = float(
                F.cosine_similarity(
                    c_paged[cold_slice].reshape(1, -1),
                    c_orig[li][cold_slice].reshape(1, -1),
                ).item()
            )
            cos_full = float(
                F.cosine_similarity(
                    scattered.reshape(1, -1),
                    torch.cat([c_orig[li], pe_orig[li]], dim=-1).reshape(1, -1),
                ).item()
            )
            assert cos_cold > 0.999, f"Layer {li} cold cos={cos_cold:.6f}"
            assert cos_full > 0.999, f"Layer {li} full cos={cos_full:.6f}"

    # 3. Cold reload #2: dc_box_demand sparse retrieval on target_device
    attn_scale = 4.0 / math.sqrt(float(d_c + d_pe))
    with HorizonKVConnector(
        vllm_config=_make_vllm_cfg("dc_box_demand", allow_demand=True),
        role=KVConnectorRole.WORKER,
    ) as worker:
        matched, _ = worker.get_num_new_matched_tokens(
            "req-mps-demand", token_ids + [99999], num_computed_tokens=0
        )
        assert matched == T
        worker.update_state_after_alloc("req-mps-demand", blocks=None, num_external_tokens=matched)
        worker.bind_connector_metadata(worker.build_connector_meta())
        demand_summary = worker.start_load_kv(forward_context=None)
        assert demand_summary["requests_loaded"] == 1
        assert demand_summary["host_bytes"] == 0

        for li, lname in enumerate(names):
            q_abs = (F.normalize(torch.randn((H, 1, d_c), dtype=torch.float32), dim=-1) * math.sqrt(d_c)).to(dev)
            q_pe = (F.normalize(torch.randn((H, 1, d_pe), dtype=torch.float32), dim=-1) * math.sqrt(d_pe)).to(dev)
            q_abs[0, 0] = needle_c_list[li]
            q_pe[0, 0] = needle_pe_list[li]

            c_kv, k_pe, positions, stats = worker.wait_for_layer_load(
                lname,
                q_nope_abs=q_abs,
                q_pe=q_pe,
            )
            assert stats["mode"] == "dc_box_demand"
            assert stats["host_bytes"] == 0
            assert stats["prune_ratio"] > 0.0
            assert c_kv.device.type == target_device
            assert k_pe.device.type == target_device
            assert positions.device.type == target_device

            pos = needle_positions[li]
            pos_set = set(positions.detach().cpu().tolist())
            assert set(range(pos - 1, pos + 5)).issubset(pos_set), (
                f"Layer {li} missing cross-block needle span around {pos}"
            )

            out_dc = torch_mla_absorbed_attention(q_abs, q_pe, c_kv, k_pe, scale=attn_scale)
            out_ref = torch_mla_absorbed_attention(q_abs, q_pe, c_orig[li], pe_orig[li], scale=attn_scale)
            assert out_dc.device.type == target_device
            cos_ref = float(
                F.cosine_similarity(
                    out_dc[0, 0].float().unsqueeze(0),
                    out_ref[0, 0].float().unsqueeze(0),
                ).item()
            )
            assert cos_ref > 0.999, f"Layer {li} MPS/CPU dc_box vs dense cos={cos_ref:.6f}"


def test_audit_ram_first_export_counts_and_auto_box_index_mode(tmp_path: Path) -> None:
    """Audit #5 & #8 regressions:
      - Exporting a RAM-first session via `HorizonKVConnector` writes identical `n_blocks`,
        `n_sboxes`, and `tail_n` across `session_index.json` and `session_meta.json`.
      - `HorizonKVConnectorConfig(tier_policy='auto', host_ram_budget_mib=...)` automatically
        defaults `box_index_mode='auto'` so cold queries retain the `.mla.sbox` index in RAM."""
    torch.manual_seed(58)
    d_c, d_pe, H, B, S = 64, 16, 4, 16, 8
    T = 1057  # 16 sink + 16 hot + 1025 cold = 64 blocks + 8 sboxes + 1 tail!
    nvme_dir = tmp_path / "vllm_audit_58"

    cfg_save = HorizonKVConnectorConfig(
        nvme_dir=nvme_dir,
        kv_lora_rank=d_c,
        qk_rope_head_dim=d_pe,
        num_layers=1,
        sink=16,
        hot_window=16,
        box_block_size=B,
        sbox_size=S,
        tier_policy="ram_first",
        host_ram_budget_mib=64.0,
        device="cpu",
        dtype="bfloat16",
    )
    assert cfg_save.box_index_mode == "auto"

    token_ids = list(range(100, 100 + T))
    c_in = torch.randn((T, d_c), dtype=torch.bfloat16)
    pe_in = torch.randn((T, d_pe), dtype=torch.bfloat16)
    with HorizonKVConnector(config=cfg_save, role=KVConnectorRole.WORKER) as conn:
        tel = _save_multilayer_prefix(
            conn,
            request_id="req-ram-export",
            token_ids=token_ids,
            c_per_layer=[c_in],
            pe_per_layer=[pe_in],
            chunk_size=256,
        )
        assert tel["sessions_saved"] == 1
        sdir = Path(tel["sessions"]["req-ram-export"]["session_dir"])

    meta = json.loads((sdir / "session_meta.json").read_text(encoding="utf-8"))
    idx = json.loads((sdir / "session_index.json").read_text(encoding="utf-8"))
    ml = meta["layers"][0]
    il = idx["layers"][0]
    assert ml["n_blocks"] == il["n_blocks"] == 64
    assert ml["n_sboxes"] == il["n_sboxes"] == 8
    assert ml["tail_n"] == il["tail_n"] == 1
    assert ml["n_cold"] == il["n_cold"] == 1025

    # Audit #8: README config (tier_policy="auto", host_ram_budget_mib=...) without explicit
    # box_index_mode automatically enables box_index_mode="auto" and caches index in RAM.
    cfg_auto = HorizonKVConnectorConfig(
        nvme_dir=nvme_dir,
        kv_lora_rank=d_c,
        qk_rope_head_dim=d_pe,
        num_layers=1,
        sink=16,
        hot_window=16,
        box_block_size=B,
        sbox_size=S,
        tier_policy="auto",
        host_ram_budget_mib=2.0,
        mode="dc_box_demand",
        allow_external_demand_attention=True,
        device="cpu",
        dtype="bfloat16",
    )
    assert cfg_auto.box_index_mode == "auto"
    assert HorizonKVConnectorConfig(nvme_dir=nvme_dir).box_index_mode == "disk"

    with HorizonKVConnector(config=cfg_auto, role=KVConnectorRole.WORKER) as worker:
        matched, _ = worker.get_num_new_matched_tokens(
            "req-auto-idx", token_ids + [999999], num_computed_tokens=0
        )
        assert matched == T
        worker.update_state_after_alloc("req-auto-idx", blocks=None, num_external_tokens=matched)
        worker.bind_connector_metadata(worker.build_connector_meta())
        worker.start_load_kv(forward_context=None)
        lname = _layer_names(1)[0]
        q_abs = torch.randn((H, 1, d_c), dtype=torch.bfloat16)
        q_pe = torch.randn((H, 1, d_pe), dtype=torch.bfloat16)
        _, _, _, st1 = worker.wait_for_layer_load(lname, q_nope_abs=q_abs, q_pe=q_pe)
        # Verify the underlying session retained the index in RAM under box_index_mode="auto"
        loaded_sess = next(iter(worker._loaded_sessions.values()))
        assert loaded_sess.layers[0].resident_index_bytes() > 0, (
            f"Expected box_index_mode='auto' to cache box index in RAM; stats={st1}"
        )


def test_vllm_live_chunked_prefill_multi_step_and_empty_save_noop(tmp_path: Path) -> None:
    """Regression test for live vLLM v1 chunked prefill + decode steps:
      1. Partial first chunk (`nct + nst < len(toks)`) accumulates block_ids across
         `scheduled_cached_reqs` chunks and emits `requests_to_save` on the final chunk.
      2. Intermediate chunked-prefill and decode steps where bound `HorizonConnectorMetadata`
         has `requests_to_save == {}` must be clean no-ops in `save_kv_layer()` rather than
         raising `ValueError: save_kv_layer could not determine target request`.
      3. Full-prefix persisted session reloads cleanly after restart with exact sink/hot parity.
    """
    torch.manual_seed(2026)
    d_c, d_pe, num_layers, block_size = 32, 8, 2, 16
    T = 192  # 3 chunks of 64 tokens (12 blocks total, 4 blocks per chunk)
    toks = [30000 + i for i in range(T)]
    names = _layer_names(num_layers)
    nvme_dir = tmp_path / "nvme_chunked_live"

    paged_kv = {
        lname: torch.randn((12, block_size, d_c + d_pe), dtype=torch.float32)
        for lname in names
    }
    cfg = HorizonKVConnectorConfig(
        nvme_dir=nvme_dir,
        kv_lora_rank=d_c,
        qk_rope_head_dim=d_pe,
        num_layers=num_layers,
        box_block_size=16,
        vllm_block_size=block_size,
        sink=16,
        hot_window=32,
        device="cpu",
        dtype=torch.float32,
    )

    with HorizonKVConnector(cfg, role=KVConnectorRole.WORKER) as conn:
        # Step 1: chunk [0..64) -> partial prefill, must NOT save yet; save_kv_layer is a no-op
        sched1 = {
            "scheduled_new_reqs": [
                {
                    "req_id": "req-chunked-1",
                    "prompt_token_ids": toks,
                    "num_computed_tokens": 0,
                    "block_ids": [[0, 1, 2, 3]],
                }
            ],
            "scheduled_cached_reqs": {"req_ids": [], "new_block_ids": [], "num_computed_tokens": []},
            "num_scheduled_tokens": {"req-chunked-1": 64},
            "finished_req_ids": [],
        }
        meta1 = conn.build_connector_meta(sched1)
        assert meta1.requests_to_save == {}
        assert "req-chunked-1" in conn._inflight_prefill
        conn.bind_connector_metadata(meta1)
        for lname in names:
            conn.save_kv_layer(lname, paged_kv[lname], attn_metadata={"slot_mapping": torch.arange(0, 64)})
        tel1 = conn.wait_for_save()
        conn.clear_connector_metadata()
        assert tel1["sessions_saved"] == 0

        # Step 2: chunk [64..128) via scheduled_cached_reqs -> still partial, clean no-op
        sched2 = {
            "scheduled_new_reqs": [],
            "scheduled_cached_reqs": {
                "req_ids": ["req-chunked-1"],
                "new_block_ids": [[[4, 5, 6, 7]]],
                "num_computed_tokens": [64],
            },
            "num_scheduled_tokens": {"req-chunked-1": 64},
            "finished_req_ids": [],
        }
        meta2 = conn.build_connector_meta(sched2)
        assert meta2.requests_to_save == {}
        assert conn._inflight_prefill["req-chunked-1"]["block_ids"] == [0, 1, 2, 3, 4, 5, 6, 7]
        conn.bind_connector_metadata(meta2)
        for lname in names:
            conn.save_kv_layer(lname, paged_kv[lname], attn_metadata={"slot_mapping": torch.arange(64, 128)})
        tel2 = conn.wait_for_save()
        conn.clear_connector_metadata()
        assert tel2["sessions_saved"] == 0

        # Step 3: final chunk [128..192) -> triggers atomic full-prefix save across all 12 blocks
        sched3 = {
            "scheduled_new_reqs": [],
            "scheduled_cached_reqs": {
                "req_ids": ["req-chunked-1"],
                "new_block_ids": [[[8, 9, 10, 11]]],
                "num_computed_tokens": [128],
            },
            "num_scheduled_tokens": {"req-chunked-1": 64},
            "finished_req_ids": [],
        }
        meta3 = conn.build_connector_meta(sched3)
        assert "req-chunked-1" in meta3.requests_to_save
        assert "req-chunked-1" not in conn._inflight_prefill
        conn.bind_connector_metadata(meta3)
        for lname in names:
            conn.save_kv_layer(
                lname,
                paged_kv[lname],
                attn_metadata={
                    "slot_mapping": torch.arange(128, 192),
                    "req_ids": ["req-chunked-1"],
                    "query_start_loc": [0, 64],
                },
            )
        tel3 = conn.wait_for_save()
        conn.clear_connector_metadata()
        assert tel3["sessions_saved"] == 1
        assert tel3["sessions"]["req-chunked-1"]["num_tokens"] == T

        # Step 4: decode step with empty requests_to_save must also be a clean no-op
        sched_dec = {
            "scheduled_new_reqs": [],
            "scheduled_cached_reqs": {
                "req_ids": ["req-chunked-1"],
                "new_block_ids": [None],
                "num_computed_tokens": [T],
            },
            "num_scheduled_tokens": {"req-chunked-1": 1},
            "finished_req_ids": [],
        }
        meta_dec = conn.build_connector_meta(sched_dec)
        assert meta_dec.requests_to_save == {}
        conn.bind_connector_metadata(meta_dec)
        for lname in names:
            conn.save_kv_layer(lname, paged_kv[lname], attn_metadata={"slot_mapping": torch.tensor([191])})
        tel_dec = conn.wait_for_save()
        conn.clear_connector_metadata()
        assert tel_dec["sessions_saved"] == 0

    # Verify fresh connector cold-reloads all 192 tokens accurately
    with HorizonKVConnector(cfg, role=KVConnectorRole.WORKER) as conn2:
        matched, _ = conn2.get_num_new_matched_tokens("req-reload", toks + [999], 0)
        assert matched == T
        dst = {lname: torch.zeros((12, block_size, d_c + d_pe), dtype=torch.float32) for lname in names}
        conn2.update_state_after_alloc("req-reload", list(range(12)), matched)
        conn2.bind_connector_metadata(conn2.build_connector_meta())
        conn2.start_load_kv(forward_context={"kv_caches": dst})
        for lname in names:
            conn2.wait_for_layer_load(lname)
            got = dst[lname].reshape(T, d_c + d_pe)
            ref = paged_kv[lname].reshape(T, d_c + d_pe)
            assert float((got[:16] - ref[:16]).abs().max()) < 1e-5
            assert float((got[-32:] - ref[-32:]).abs().max()) < 1e-5
            cos = float(F.cosine_similarity(got.reshape(1, -1), ref.reshape(1, -1)).item())
            assert cos > 0.999
        conn2.clear_connector_metadata()


def test_vllm_inflight_chunked_prefill_cleaned_on_finish(tmp_path: Path) -> None:
    """Aborted or finished chunked-prefill requests must not leak entries in `_inflight_prefill`."""
    cfg = HorizonKVConnectorConfig(
        nvme_dir=tmp_path / "nvme_chunked_abort",
        kv_lora_rank=32,
        qk_rope_head_dim=8,
        num_layers=1,
        box_block_size=16,
        vllm_block_size=16,
        sink=16,
        hot_window=32,
        device="cpu",
        dtype=torch.float32,
    )
    toks = [40000 + i for i in range(128)]
    with HorizonKVConnector(cfg, role=KVConnectorRole.WORKER) as conn:
        sched1 = {
            "scheduled_new_reqs": [
                {
                    "req_id": "req-aborted",
                    "prompt_token_ids": toks,
                    "num_computed_tokens": 0,
                    "block_ids": [[0, 1, 2, 3]],
                }
            ],
            "num_scheduled_tokens": {"req-aborted": 64},
            "finished_req_ids": [],
        }
        conn.build_connector_meta(sched1)
        assert "req-aborted" in conn._inflight_prefill

        sched_abort = {
            "scheduled_new_reqs": [],
            "num_scheduled_tokens": {},
            "finished_req_ids": ["req-aborted"],
        }
        conn.build_connector_meta(sched_abort)
        assert "req-aborted" not in conn._inflight_prefill


def test_vllm_use_o_direct_config_and_roundtrip(tmp_path: Path) -> None:
    """`use_o_direct` plumbs cleanly through `HorizonKVConnectorConfig`, `from_vllm_config`,
    save sessions, and load sessions with exact round-trip parity."""
    torch.manual_seed(707)
    nvme_dir = tmp_path / "nvme_odirect"
    d_c, d_pe, num_layers, T, block_size = 64, 16, 2, 512, 16

    @dataclass
    class _HF:
        kv_lora_rank: int = d_c
        qk_rope_head_dim: int = d_pe
        num_hidden_layers: int = num_layers

    @dataclass
    class _MC:
        hf_config: _HF = field(default_factory=_HF)
        dtype: torch.dtype = torch.bfloat16
        model: str = "test/mla"

    @dataclass
    class _CC:
        block_size: int = 16

    @dataclass
    class _DC:
        device_type: str = "cpu"

    @dataclass
    class _KVT:
        kv_connector_extra_config: dict = field(
            default_factory=lambda: {
                "nvme_dir": str(nvme_dir),
                "sink": 16,
                "hot_window": 64,
                "box_block_size": 16,
                "use_o_direct": True,
                "async_save": True,
                "load_workers": 2,
            }
        )

    @dataclass
    class _VC:
        model_config: _MC = field(default_factory=_MC)
        cache_config: _CC = field(default_factory=_CC)
        device_config: _DC = field(default_factory=_DC)
        kv_transfer_config: _KVT = field(default_factory=_KVT)

    cfg = HorizonKVConnectorConfig.from_vllm_config(_VC())
    assert cfg.use_o_direct is True
    assert cfg.async_save is True
    assert cfg.load_workers == 2

    toks = [60000 + i for i in range(T)]
    c_src = [torch.randn((T, d_c), dtype=torch.bfloat16) for _ in range(num_layers)]
    pe_src = [torch.randn((T, d_pe), dtype=torch.bfloat16) for _ in range(num_layers)]

    with HorizonKVConnector(cfg, role=KVConnectorRole.WORKER) as writer:
        tel = _save_multilayer_prefix(
            writer,
            request_id="req-odirect",
            token_ids=toks,
            c_per_layer=c_src,
            pe_per_layer=pe_src,
            chunk_size=128,
        )
        assert tel["sessions_saved"] == 1
        assert tel["host_bytes"] == 0

    names = _layer_names(num_layers)
    num_blocks = T // block_size
    dst = {lname: torch.zeros((num_blocks, block_size, d_c + d_pe), dtype=torch.bfloat16) for lname in names}
    with HorizonKVConnector(cfg, role=KVConnectorRole.WORKER) as reader:
        matched, _ = reader.get_num_new_matched_tokens("req-odirect-load", toks + [999], 0)
        assert matched == T
        reader.update_state_after_alloc("req-odirect-load", list(range(num_blocks)), matched)
        reader.bind_connector_metadata(reader.build_connector_meta())
        reader.start_load_kv(forward_context={"kv_caches": dst})
        for li, lname in enumerate(names):
            _, _, _, stats = reader.wait_for_layer_load(lname)
            assert stats["tokens_restored"] == T
            got = dst[lname].reshape(T, d_c + d_pe)
            assert torch.equal(got[:16, :d_c], c_src[li][:16])
            assert torch.equal(got[-64:, :d_c], c_src[li][-64:])
            cos = float(
                F.cosine_similarity(
                    got.float().reshape(1, -1),
                    torch.cat([c_src[li], pe_src[li]], dim=-1).float().reshape(1, -1),
                ).item()
            )
            assert cos > 0.999
        reader.clear_connector_metadata()


@pytest.mark.parametrize("device_str", ["cpu", "cuda"])
def test_vllm_async_load_and_async_save_bitwise_parity(tmp_path: Path, device_str: str) -> None:
    """`async_load=True` layer-by-layer pipelining and `async_save=True` multi-chunk background
    saves must be bitwise-identical to the synchronous baseline on both CPU and CUDA."""
    if device_str == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA not available")

    torch.manual_seed(8080)
    dev = torch.device(device_str)
    d_c, d_pe, num_layers, T, block_size = 64, 16, 4, 512, 16
    num_blocks = T // block_size
    total_blocks = num_blocks + 8
    names = _layer_names(num_layers)
    toks = [70000 + i for i in range(T)]
    perm = torch.randperm(total_blocks).tolist()
    alloc_blocks = perm[:num_blocks]
    free_blocks = perm[num_blocks:]

    c_src = [torch.randn((T, d_c), device=dev, dtype=torch.bfloat16) for _ in range(num_layers)]
    pe_src = [torch.randn((T, d_pe), device=dev, dtype=torch.bfloat16) for _ in range(num_layers)]

    # Reference synchronous save + synchronous load
    sync_dir = tmp_path / f"sync_{device_str}"
    sync_cfg = HorizonKVConnectorConfig(
        nvme_dir=sync_dir,
        kv_lora_rank=d_c,
        qk_rope_head_dim=d_pe,
        num_layers=num_layers,
        box_block_size=16,
        vllm_block_size=block_size,
        sink=16,
        hot_window=64,
        device=device_str,
        dtype=torch.bfloat16,
        async_load=False,
        async_save=False,
        load_workers=1,
    )
    with HorizonKVConnector(sync_cfg, role=KVConnectorRole.WORKER) as w_sync:
        _save_multilayer_prefix(
            w_sync,
            request_id="req-sync",
            token_ids=toks,
            c_per_layer=c_src,
            pe_per_layer=pe_src,
            chunk_size=128,
        )

    dst_sync = {
        lname: torch.zeros((total_blocks, block_size, d_c + d_pe), device=dev, dtype=torch.bfloat16)
        for lname in names
    }
    # Pre-populate first 64 tokens (4 blocks) to verify partial prefix preservation
    computed_prefix = 64
    for li, lname in enumerate(names):
        prefix_kv = torch.cat([c_src[li][:computed_prefix], pe_src[li][:computed_prefix]], dim=-1)
        dst_sync[lname][alloc_blocks[: computed_prefix // block_size]] = prefix_kv.reshape(
            computed_prefix // block_size, block_size, d_c + d_pe
        )
    dst_async = {lname: t.clone() for lname, t in dst_sync.items()}

    with HorizonKVConnector(sync_cfg, role=KVConnectorRole.WORKER) as r_sync:
        m, _ = r_sync.get_num_new_matched_tokens("req-load-sync", toks + [999], computed_prefix)
        assert m == T - computed_prefix
        r_sync.update_state_after_alloc("req-load-sync", alloc_blocks, m)
        r_sync.bind_connector_metadata(r_sync.build_connector_meta())
        r_sync.start_load_kv(forward_context={"kv_caches": dst_sync})
        for lname in names:
            _, _, _, st = r_sync.wait_for_layer_load(lname)
            assert st["tokens_restored"] == T - computed_prefix
        r_sync.clear_connector_metadata()

    # Candidate async save + async load (4 workers + CUDA pinned double-buffered streams)
    async_dir = tmp_path / f"async_{device_str}"
    async_cfg = HorizonKVConnectorConfig(
        nvme_dir=async_dir,
        kv_lora_rank=d_c,
        qk_rope_head_dim=d_pe,
        num_layers=num_layers,
        box_block_size=16,
        vllm_block_size=block_size,
        sink=16,
        hot_window=64,
        device=device_str,
        dtype=torch.bfloat16,
        async_load=True,
        async_save=True,
        load_workers=4,
    )
    with HorizonKVConnector(async_cfg, role=KVConnectorRole.WORKER) as w_async:
        tel = _save_multilayer_prefix(
            w_async,
            request_id="req-async",
            token_ids=toks,
            c_per_layer=c_src,
            pe_per_layer=pe_src,
            chunk_size=128,
        )
        assert tel["sessions_saved"] == 1

    with HorizonKVConnector(async_cfg, role=KVConnectorRole.WORKER) as r_async:
        m, load_async = r_async.get_num_new_matched_tokens("req-load-async", toks + [999], computed_prefix)
        assert m == T - computed_prefix
        assert load_async is False
        r_async.update_state_after_alloc("req-load-async", alloc_blocks, m)
        r_async.bind_connector_metadata(r_async.build_connector_meta())
        r_async.start_load_kv(forward_context={"kv_caches": dst_async})
        for lname in names:
            _, _, _, st = r_async.wait_for_layer_load(lname)
            assert st["tokens_restored"] == T - computed_prefix
            assert st["blocks_scattered"] == (T - computed_prefix) // block_size
        r_async.clear_connector_metadata()

    if device_str == "cuda":
        torch.cuda.synchronize()
    for lname in names:
        assert torch.equal(dst_async[lname], dst_sync[lname]), f"Bit mismatch on {lname} ({device_str})"
        assert float(dst_async[lname][free_blocks].abs().max().item()) == 0.0
