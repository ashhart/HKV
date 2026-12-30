"""Pure-CPU PyTorch unit tests for `horizonkv.torch_mla` (DeepSeek MLA persistent NVMe adapter)."""

from __future__ import annotations

import copy
import inspect
import math
import shutil
import warnings
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
import torch.nn.functional as F
from transformers import (
    DeepseekV2Config,
    DeepseekV3Config,
    DeepseekV3ForCausalLM,
    DeepseekV3Model,
)
from transformers.cache_utils import DynamicCache
from transformers.models.deepseek_v2.modeling_deepseek_v2 import (
    DeepseekV2Attention,
    DeepseekV2RotaryEmbedding,
)
from transformers.models.deepseek_v3.modeling_deepseek_v3 import (
    DeepseekV3Attention,
    DeepseekV3RotaryEmbedding,
)

from horizonkv.torch_mla import (
    TorchHorizonMLAAttention,
    TorchHorizonMLACache,
    TorchHorizonMLASession,
    _close_tracked,
    _compute_box_bounds,
    _fp16_scale_ceil,
    _open_tracked,
    _pread_all,
    torch_mla_absorbed_attention,
    wrap_hf_deepseek_mla,
)


def _tiny_v3_config(*, rope_interleave: bool = True, q_lora_rank: int | None = 64) -> DeepseekV3Config:
    return DeepseekV3Config(
        hidden_size=128,
        intermediate_size=256,
        moe_intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        q_lora_rank=q_lora_rank,
        kv_lora_rank=32,
        qk_nope_head_dim=16,
        qk_rope_head_dim=16,
        v_head_dim=16,
        vocab_size=256,
        n_routed_experts=4,
        num_experts_per_tok=2,
        n_group=2,
        topk_group=1,
        first_k_dense_replace=2,
        rope_interleave=rope_interleave,
        _attn_implementation="eager",
    )


def _tiny_v2_config(*, q_lora_rank: int | None = 64) -> DeepseekV2Config:
    return DeepseekV2Config(
        hidden_size=128,
        intermediate_size=256,
        moe_intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        q_lora_rank=q_lora_rank,
        kv_lora_rank=32,
        qk_nope_head_dim=16,
        qk_rope_head_dim=16,
        v_head_dim=16,
        vocab_size=256,
        n_routed_experts=4,
        num_experts_per_tok=2,
        n_group=2,
        topk_group=1,
        first_k_dense_replace=2,
        _attn_implementation="eager",
    )


def _make_causal_4d_mask(seq_len: int, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    mask = torch.full((seq_len, seq_len), float("-inf"), dtype=dtype)
    mask = torch.triu(mask, diagonal=1)
    return mask[None, None, :, :]


# ---------------------------------------------------------------------------
# 1. Exact fp32 absorbed-MLA parity vs dense reference MLA attention
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("rope_interleave", [False, True])
def test_absorbed_mla_exact_fp32_parity_vs_dense_deepseek_v3(
    tmp_path: Path, rope_interleave: bool
):
    """Verify absorbed-MLA matches HF DeepseekV3Attention dense reference (hot exact + int8-L4 < 2e-2)."""
    torch.manual_seed(42)
    cfg = _tiny_v3_config(rope_interleave=rope_interleave, q_lora_rank=64)
    ref_attn = DeepseekV3Attention(cfg, layer_idx=0).eval()
    rotary = DeepseekV3RotaryEmbedding(cfg)

    T = 160
    x = torch.randn((1, T, cfg.hidden_size), dtype=torch.float32)
    pos_ids = torch.arange(T, dtype=torch.long).unsqueeze(0)
    cos, sin = rotary(x, pos_ids)
    causal_mask = _make_causal_4d_mask(T, dtype=torch.float32)

    with torch.no_grad():
        ref_out, _ = ref_attn(
            hidden_states=x,
            position_embeddings=(cos, sin),
            attention_mask=causal_mask,
        )

    # Case A: All-hot fp32 absorbed MLA (zero eviction -> exact algebraic identity!)
    cache_hot = TorchHorizonMLACache(
        kv_lora_rank=cfg.kv_lora_rank,
        qk_rope_head_dim=cfg.qk_rope_head_dim,
        sink=16,
        hot_window=256,
        device="cpu",
        dtype=torch.float32,
        disk_path=None,
    )
    wrapped_hot = TorchHorizonMLAAttention(ref_attn, layer_cache=cache_hot, l4_query_max_len=0)
    with torch.no_grad():
        # Stream in two chunks (prefill 128 + decode 32) to verify cached causal parity
        out1, _ = wrapped_hot(x[:, :128], position_embeddings=(cos[:, :128], sin[:, :128]))
        out2, _ = wrapped_hot(x[:, 128:], position_embeddings=(cos[:, 128:], sin[:, 128:]))
        hot_out = torch.cat([out1, out2], dim=1)
    max_err_hot = float((hot_out - ref_out).abs().max().item())
    assert max_err_hot < 1e-4, f"All-hot fp32 absorbed MLA parity error too high: {max_err_hot}"

    # Case B: Cold NVMe int8 L4 eviction + full cold retrieval (max_err < 2e-2 vs dense fp32!)
    cache_nvme = TorchHorizonMLACache(
        kv_lora_rank=cfg.kv_lora_rank,
        qk_rope_head_dim=cfg.qk_rope_head_dim,
        sink=16,
        hot_window=32,
        device="cpu",
        dtype=torch.float32,
        disk_path=tmp_path / f"v3_interleave_{int(rope_interleave)}",
        box_block_size=16,
        top_tokens=256,
        k_per_query=256,
        max_l4_tokens=256,
        refresh_interval=1,
    )
    wrapped_nvme = TorchHorizonMLAAttention(ref_attn, layer_cache=cache_nvme, l4_query_max_len=0)
    try:
        with torch.no_grad():
            chunks = []
            # Stream in 32-token chunks so 112 tokens spill into packed B=16 int8 NVMe blocks
            for s0 in range(0, T, 32):
                s1 = min(s0 + 32, T)
                o, _ = wrapped_nvme(x[:, s0:s1], position_embeddings=(cos[:, s0:s1], sin[:, s0:s1]))
                chunks.append(o)
            nvme_out = torch.cat(chunks, dim=1)
        assert cache_nvme.n_cold == T - 16 - 32
        assert cache_nvme.n_blocks == (T - 16 - 32) // 16
        max_err_nvme = float((nvme_out - ref_out).abs().max().item())
        assert max_err_nvme < 2e-2, f"NVMe int8 L4 parity error exceeded 2e-2: {max_err_nvme}"
    finally:
        cache_nvme.close()


def test_absorbed_mla_parity_deepseek_v2_complex_rope():
    """Verify exact absorbed-MLA parity on HF DeepseekV2Attention (complex freqs_cis RoPE + no q_lora)."""
    torch.manual_seed(7)
    cfg = _tiny_v2_config(q_lora_rank=None)
    ref_attn = DeepseekV2Attention(cfg, layer_idx=0).eval()
    rotary = DeepseekV2RotaryEmbedding(cfg)

    T = 64
    x = torch.randn((1, T, cfg.hidden_size), dtype=torch.float32)
    pos_ids = torch.arange(T, dtype=torch.long).unsqueeze(0)
    freqs_cis = rotary(x, pos_ids)
    causal_mask = _make_causal_4d_mask(T, dtype=torch.float32)

    with torch.no_grad():
        ref_out, _ = ref_attn(
            hidden_states=x,
            attention_mask=causal_mask,
            position_embeddings=freqs_cis,
        )

    cache = TorchHorizonMLACache(
        kv_lora_rank=cfg.kv_lora_rank,
        qk_rope_head_dim=cfg.qk_rope_head_dim,
        sink=8,
        hot_window=128,
        device="cpu",
        dtype=torch.float32,
        disk_path=None,
    )
    wrapped = TorchHorizonMLAAttention(ref_attn, layer_cache=cache, l4_query_max_len=0)
    with torch.no_grad():
        o1, _ = wrapped(x[:, :40], position_embeddings=freqs_cis[:, :40])
        o2, _ = wrapped(x[:, 40:], position_embeddings=freqs_cis[:, 40:])
        got_out = torch.cat([o1, o2], dim=1)

    max_err = float((got_out - ref_out).abs().max().item())
    assert max_err < 1e-4, f"DeepseekV2Attention absorbed parity error: {max_err}"


# ---------------------------------------------------------------------------
# 2. Exact B=16 Box-Bound Upper Bound Mathematical Invariant
# ---------------------------------------------------------------------------


def test_box_bound_zero_underestimation_invariant(tmp_path: Path):
    """Prove UB(q, b) >= max_{t in b} score_int8(q, t) for 100% of (query, block) pairs."""
    torch.manual_seed(123)
    d_c, d_pe, B = 64, 16, 16
    cache = TorchHorizonMLACache(
        kv_lora_rank=d_c,
        qk_rope_head_dim=d_pe,
        sink=16,
        hot_window=32,
        device="cpu",
        dtype=torch.float32,
        disk_path=tmp_path / "ub_test",
        box_block_size=B,
    )
    try:
        # 560 tokens -> 16 sink + 32 hot + 512 cold (= 32 full B=16 blocks)
        c_all = torch.randn((560, d_c), dtype=torch.float32) * 3.0
        pe_all = torch.randn((560, d_pe), dtype=torch.float32) * 5.0
        cache.update(c_all, pe_all)
        assert cache.n_blocks == 32

        q_abs = torch.randn((12, d_c), dtype=torch.float32)
        q_pe = torch.randn((12, d_pe), dtype=torch.float32)
        ub = cache.compute_box_upper_bounds(q_abs, q_pe)  # (12, 32)

        # Read back exact int8 dequantized tokens from disk and compute true block maxima
        blks, _ = cache._read_blocks_disk(np.arange(cache.n_blocks, dtype=np.int32))
        c_hat = torch.from_numpy(
            blks["c"].astype(np.float32) * blks["cs"].astype(np.float32)[:, :, None]
        )  # (32, 16, d_c)
        pe_hat = torch.from_numpy(
            blks["pe"].astype(np.float32) * blks["ps"].astype(np.float32)[:, :, None]
        )  # (32, 16, d_pe)
        true_scores = (
            torch.einsum("qd,btd->qbt", q_abs, c_hat) + torch.einsum("qp,btp->qbt", q_pe, pe_hat)
        )
        true_max = true_scores.amax(dim=-1).numpy()  # (12, 32)

        slack = ub - true_max
        assert float(slack.min()) >= -1e-4, f"Box bound underestimated true max by {-slack.min():.6f}!"
    finally:
        cache.close()


# ---------------------------------------------------------------------------
# 3. Planted Needles + Cross-Block [-1..+4] Span Retrieval over 4,096+ Tokens
#    with host_bytes() < 8 KiB and O(1) GPU KV VRAM
# ---------------------------------------------------------------------------


def test_planted_needles_and_cross_block_span_4096_nvme(tmp_path: Path):
    """Stream 4,096 tokens to NVMe Direct-I/O, assert host_bytes() < 8 KiB, O(1) VRAM,
    strict tier disjointness, and exact multi-needle + cross-block [-1..+4] retrieval."""
    torch.manual_seed(99)
    T = 4096
    d_c, d_pe = 128, 32
    sink, hot_window, B = 16, 512, 16
    H = 8

    cache = TorchHorizonMLACache(
        kv_lora_rank=d_c,
        qk_rope_head_dim=d_pe,
        sink=sink,
        hot_window=hot_window,
        device="cpu",
        dtype=torch.bfloat16,
        disk_path=tmp_path / "l4_4096",
        box_block_size=B,
        box_top_blocks=16,
        k_per_query=8,
        top_tokens=64,
        expand_lo=-1,
        expand_hi=4,
        max_l4_tokens=512,
        refresh_interval=1,
    )
    try:
        gpu_bytes_init = cache.gpu_kv_bytes()

        # Plant 4 needles across deep cold positions, deliberately hitting BOTH block boundaries:
        #   - cold_idx % 16 == 15 -> [+1..+4] crosses forward into next block!
        #   - cold_idx % 16 == 0  -> [-1] crosses backward into previous block!
        needle_positions = [
            sink + 15 * B + 15,   # pos 271 (last slot of block 15 -> +1..+4 in block 16)
            sink + 80 * B + 0,    # pos 1296 (first slot of block 80 -> -1 in block 79)
            sink + 145 * B + 15,  # pos 2351 (last slot of block 145 -> +1..+4 in block 146)
            sink + 210 * B + 14,  # pos 3390 (second-to-last slot of block 210 -> +2..+4 in block 211)
        ]

        needle_c = F.normalize(torch.randn((len(needle_positions), d_c)), dim=-1) * math.sqrt(d_c)
        needle_pe = F.normalize(torch.randn((len(needle_positions), d_pe)), dim=-1) * math.sqrt(d_pe)

        # Build realistic Gaussian background latents + planted needles & stream in 512-tok chunks
        c_stream = torch.randn((T, d_c), dtype=torch.float32)
        pe_stream = torch.randn((T, d_pe), dtype=torch.float32)
        for ni, pos in enumerate(needle_positions):
            c_stream[pos] = needle_c[ni] * 1.5
            pe_stream[pos] = needle_pe[ni] * 1.5

        for s0 in range(0, T, 512):
            cache.update(c_stream[s0 : s0 + 512], pe_stream[s0 : s0 + 512])
            assert cache.gpu_kv_bytes() == gpu_bytes_init  # strictly O(1) GPU KV VRAM!

        assert cache.offset == T
        assert cache.n_cold == T - sink - hot_window  # 3568 (exact multiple of 16!)
        assert cache.host_bytes() < 8 * 1024, f"host_bytes() must be < 8 KiB, got {cache.host_bytes()}"
        assert cache.host_bytes() == 0  # exact B=16 alignment -> literally 0 B host RAM!
        assert cache.disk_bytes() > 0

        # Verify 100% mathematical tier disjointness across L0, L1_hot, and L4
        tiers = cache.all_tier_positions()
        assert len(tiers["L0"] & tiers["L1_hot"]) == 0
        assert len(tiers["L0"] & tiers["L4"]) == 0
        assert len(tiers["L1_hot"] & tiers["L4"]) == 0
        assert (tiers["L0"] | tiers["L1_hot"] | tiers["L4"]) == set(range(T))

        # Query each needle with multi-head queries (head 0 = needle, heads 1..7 = random)
        attn_scale = 4.0 / math.sqrt(float(d_c + d_pe))
        for ni, pos in enumerate(needle_positions):
            q_abs = F.normalize(torch.randn((H, 1, d_c)), dim=-1) * math.sqrt(d_c)
            q_pe = F.normalize(torch.randn((H, 1, d_pe)), dim=-1) * math.sqrt(d_pe)
            q_abs[0, 0] = needle_c[ni]
            q_pe[0, 0] = needle_pe[ni]

            K_c, K_pe, K_pos = cache.fetch_active_latents(
                q_abs.to(torch.bfloat16),
                q_pe.to(torch.bfloat16),
                query_l4=True,
                return_positions=True,
            )
            pos_set = set(K_pos.tolist())
            expected_span = set(range(pos - 1, pos + 5))
            assert pos in pos_set, f"Needle {ni} at pos {pos} missed!"
            assert expected_span.issubset(pos_set), (
                f"Cross-block [-1..+4] span {sorted(expected_span)} incomplete for pos {pos}; "
                f"missing {sorted(expected_span - pos_set)}"
            )
            assert cache.last_query_stats["prune_ratio"] > 0.25
            assert cache.last_query_stats["pcie_total_h2d_bytes"] == 0  # CPU never reports PCIe H2D
            assert 0 < cache.last_query_stats["selected_payload_bytes"] < 256 * 1024

            out = torch_mla_absorbed_attention(
                q_abs.to(torch.bfloat16),
                q_pe.to(torch.bfloat16),
                K_c,
                K_pe,
                scale=attn_scale,
            )
            cos = float(
                F.cosine_similarity(out[0, 0].float().unsqueeze(0), needle_c[ni].unsqueeze(0)).item()
            )
            assert cos > 0.99, f"Needle {ni} absorbed attention cosine too low: {cos}"
    finally:
        cache.close()


# ---------------------------------------------------------------------------
# 4. Persistent save_session() -> close() -> load_session() Cold NVMe Resume
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("total_tokens", [4096, 4105])  # exact B=16 multiple AND non-multiple with tail!
def test_persistent_single_layer_save_close_load_cold_resume(tmp_path: Path, total_tokens: int):
    """Verify TorchHorizonMLACache save_session -> close -> load_session resumes from cold NVMe
    with zero re-prefill, preserves files on close, and retrieves exact planted needles."""
    torch.manual_seed(314)
    d_c, d_pe = 128, 32
    sink, hot_window, B = 16, 512, 16
    session_dir = tmp_path / f"persist_single_{total_tokens}"

    cache = TorchHorizonMLACache(
        kv_lora_rank=d_c,
        qk_rope_head_dim=d_pe,
        sink=sink,
        hot_window=hot_window,
        device="cpu",
        dtype=torch.bfloat16,
        disk_path=session_dir / "layer_000",
        box_block_size=B,
        box_top_blocks=16,
        k_per_query=8,
        top_tokens=64,
        refresh_interval=1,
        unlink_on_close=True,  # save_session must flip this to False for in-place persistence!
    )

    needle_positions = [sink + 20 * B + 15, sink + 120 * B + 15, sink + 200 * B + 7]
    needle_c = F.normalize(torch.randn((len(needle_positions), d_c)), dim=-1) * math.sqrt(d_c)
    needle_pe = F.normalize(torch.randn((len(needle_positions), d_pe)), dim=-1) * math.sqrt(d_pe)

    c_stream = torch.randn((total_tokens, d_c), dtype=torch.float32)
    pe_stream = torch.randn((total_tokens, d_pe), dtype=torch.float32)
    for ni, pos in enumerate(needle_positions):
        c_stream[pos] = needle_c[ni] * 1.5
        pe_stream[pos] = needle_pe[ni] * 1.5

    for s0 in range(0, total_tokens, 512):
        cache.update(c_stream[s0 : s0 + 512], pe_stream[s0 : s0 + 512])

    expected_disk = cache.disk_bytes()
    expected_gpu = cache.gpu_kv_bytes()
    expected_n_cold = cache.n_cold

    # Persist, close completely, and verify NVMe files survive close!
    cache.save_session(session_dir)
    cache.close()
    assert (session_dir / "session_meta.json").exists()
    assert (session_dir / "hot_state.pt").exists()
    assert (session_dir / "layer_000.mla.blk").exists()
    assert (session_dir / "layer_000.mla.box").exists()

    # Cold resume from NVMe with zero re-prefill
    resumed = TorchHorizonMLACache.load_session(session_dir, device="cpu", dtype=torch.bfloat16)
    try:
        assert resumed.offset == total_tokens
        assert resumed.n_cold == expected_n_cold
        assert resumed.disk_bytes() == expected_disk
        assert resumed.gpu_kv_bytes() == expected_gpu
        assert resumed.host_bytes() < 8 * 1024

        # Retrieve every planted needle + [-1..+4] cross-block span directly from cold NVMe!
        for ni, pos in enumerate(needle_positions):
            q_abs = needle_c[ni].view(1, 1, d_c).to(torch.bfloat16)
            q_pe = needle_pe[ni].view(1, 1, d_pe).to(torch.bfloat16)
            _, _, K_pos = resumed.fetch_active_latents(q_abs, q_pe, query_l4=True, return_positions=True)
            pos_set = set(K_pos.tolist())
            assert set(range(pos - 1, pos + 5)).issubset(pos_set)

        # Continue appending new decode tokens after cold resume without corruption
        extra_c = torch.randn((24, d_c), dtype=torch.bfloat16)
        extra_pe = torch.randn((24, d_pe), dtype=torch.bfloat16)
        resumed.update(extra_c, extra_pe)
        assert resumed.offset == total_tokens + 24
        tiers = resumed.all_tier_positions()
        assert (tiers["L0"] | tiers["L1_hot"] | tiers["L4"]) == set(range(total_tokens + 24))
    finally:
        resumed.close()
        # Files must still exist after resumed.close() since unlink_on_close=False by default!
        assert (session_dir / "layer_000.mla.blk").exists()


def test_ram_mode_saves_to_persistent_nvme_and_resumes(tmp_path: Path):
    """Verify optional Host RAM mode (`disk_path=None`) retrieves needles and exports cleanly to NVMe."""
    torch.manual_seed(55)
    d_c, d_pe = 64, 16
    cache = TorchHorizonMLACache(
        kv_lora_rank=d_c,
        qk_rope_head_dim=d_pe,
        sink=8,
        hot_window=32,
        device="cpu",
        dtype=torch.float32,
        disk_path=None,
        pin_memory=True,
        k_per_query=8,
        top_tokens=32,
        refresh_interval=1,
    )
    T = 600
    pos = 215
    c_stream = torch.randn((T, d_c))
    pe_stream = torch.randn((T, d_pe))
    nc = F.normalize(torch.randn((d_c,)), dim=-1) * math.sqrt(d_c)
    np_ = F.normalize(torch.randn((d_pe,)), dim=-1) * math.sqrt(d_pe)
    c_stream[pos] = nc * 1.8
    pe_stream[pos] = np_ * 1.8
    cache.update(c_stream, pe_stream)
    assert cache.disk_bytes() == 0
    assert cache.host_bytes() == cache.n_cold * (d_c + d_pe + 8)

    sdir = tmp_path / "ram_exported"
    cache.save_session(sdir)
    cache.close()

    resumed = TorchHorizonMLACache.load_session(sdir, device="cpu")
    try:
        assert resumed.is_disk
        assert resumed.host_bytes() < 8 * 1024
        _, _, K_pos = resumed.fetch_active_latents(
            nc.view(1, 1, d_c), np_.view(1, 1, d_pe), query_l4=True, return_positions=True
        )
        assert set(range(pos - 1, pos + 5)).issubset(set(K_pos.tolist()))
    finally:
        resumed.close()


# ---------------------------------------------------------------------------
# 5. End-to-End HuggingFace DeepseekV3Model `wrap_hf_deepseek_mla` + Session Resume
# ---------------------------------------------------------------------------


def test_wrap_hf_deepseek_mla_end_to_end_and_session_resume(tmp_path: Path):
    """Wrap a real 2-layer HF DeepseekV3Model, prefill, persist session, close, cold-resume
    into a fresh model instance, and verify positions advance cleanly (not reset to 0) and
    next-token hidden states match identically."""
    torch.manual_seed(2026)
    cfg = _tiny_v3_config(rope_interleave=True, q_lora_rank=64)
    model_a = DeepseekV3Model(cfg).eval()
    model_b = copy.deepcopy(model_a).eval()

    # Check which cache kwarg the installed Transformers version expects (`cache` in 5.x, `past_key_values` in 4.x)
    fwd_params = inspect.signature(model_a.forward).parameters
    cache_kw = "cache" if "cache" in fwd_params else "past_key_values"

    sdir = tmp_path / "hf_v3_session"
    sess_a = wrap_hf_deepseek_mla(
        model_a,
        session_dir=sdir,
        sink=8,
        hot_window=16,
        dtype=torch.float32,
        box_block_size=16,
        top_tokens=128,
        k_per_query=128,
        max_l4_tokens=256,
        refresh_interval=1,
        l4_query_max_len=0,
    )

    seen_pos_a: list[tuple[int, int]] = []
    orig_rot_a = model_a.rotary_emb.forward

    def _spy_rot_a(x, position_ids):
        seen_pos_a.append((int(position_ids[0, 0].item()), int(position_ids[0, -1].item())))
        return orig_rot_a(x, position_ids)

    model_a.rotary_emb.forward = _spy_rot_a

    ids = torch.randint(0, cfg.vocab_size, (1, 96), dtype=torch.long)
    next_tok = torch.randint(0, cfg.vocab_size, (1, 1), dtype=torch.long)

    with torch.no_grad():
        # Prefill 96 tokens in 32-token chunks -> 72 tokens spilled to NVMe per layer
        for s0 in range(0, 96, 32):
            _ = model_a(ids[:, s0 : s0 + 32], **{cache_kw: sess_a, "use_cache": True})
        assert sess_a.get_seq_length() == 96
        assert all(layer.n_cold == 72 for layer in sess_a)
        assert sess_a.host_bytes() < 8 * 1024

        # Persist session at t=96 BEFORE decoding next_tok
        sess_a.save_session(sdir)

        # Decode next_tok live on model_a
        live_out = model_a(next_tok, **{cache_kw: sess_a, "use_cache": True}).last_hidden_state

    assert seen_pos_a == [(0, 31), (32, 63), (64, 95), (96, 96)], (
        f"Expected positions to advance continuously, got {seen_pos_a}"
    )
    sess_a.close()

    # Cold-resume the exact saved t=96 session into fresh model_b with ZERO re-prefill!
    sess_b = wrap_hf_deepseek_mla(
        model_b,
        session_dir=sdir,
        dtype=torch.float32,
        refresh_interval=1,
        l4_query_max_len=0,
        resume=True,
    )
    seen_pos_b: list[tuple[int, int]] = []
    orig_rot_b = model_b.rotary_emb.forward

    def _spy_rot_b(x, position_ids):
        seen_pos_b.append((int(position_ids[0, 0].item()), int(position_ids[0, -1].item())))
        return orig_rot_b(x, position_ids)

    model_b.rotary_emb.forward = _spy_rot_b
    try:
        assert sess_b.get_seq_length() == 96
        with torch.no_grad():
            resumed_out = model_b(next_tok, **{cache_kw: sess_b, "use_cache": True}).last_hidden_state
        assert seen_pos_b == [(96, 96)], f"Resumed decode reset position_ids: {seen_pos_b}"
        max_diff = float((resumed_out - live_out).abs().max().item())
        assert max_diff < 1e-5, f"Cold-resumed HF DeepseekV3Model diverged from live decode: {max_diff}"

        # Also verify passing `past_key_values=` advances positions cleanly to 97
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with torch.no_grad():
                _ = model_b(next_tok, past_key_values=sess_b, use_cache=True)
        assert sess_b.get_seq_length() == 98
        assert seen_pos_b[-1] == (97, 97)
    finally:
        sess_b.close()


# ---------------------------------------------------------------------------
# 6. P0 Regression Tests: Multi-Query Causality, Mid-Decode Resume, Accounting,
#    Adversarial Box Bounds, HF Mask/Cache/Batch Semantics, RoPE & Parallel I/O
# ---------------------------------------------------------------------------


def test_multi_query_causality_invariance_and_stage1_pruning(tmp_path: Path):
    """Changing future query q2 MUST leave earlier query q1's output bit-invariant (prefix_delta == 0.0),
    both when all blocks are scored and when Stage-1 box pruning + max_cand_blocks is active."""
    # Case A: Exact reproducer from HKV-review checks.py torch_check
    with TorchHorizonMLACache(
        32,
        16,
        sink=0,
        hot_window=16,
        dtype=torch.float32,
        disk_path=tmp_path / "causal_basic",
        k_per_query=1,
        top_tokens=1,
        expand_lo=0,
        expand_hi=0,
        refresh_interval=16,
    ) as cache:
        c = torch.zeros(144, 32)
        c[10, 0] = 10.0
        c[90, 1] = 10.0
        cache.update(c, torch.zeros(144, 16))

        q1 = torch.zeros(1, 1, 32)
        q1[0, 0, 0] = 1.0
        q2 = torch.zeros(1, 1, 32)
        q2[0, 0, 1] = 1.0

        def attend(q: torch.Tensor):
            m = q.shape[1]
            pe = torch.zeros(1, m, 16)
            k, v, pos = cache.fetch_active_latents(
                q, pe, torch.zeros(m, 32), torch.zeros(m, 16), return_positions=True
            )
            y = torch_mla_absorbed_attention(q, pe, k, v, scale=0.1, mask="causal")
            return y[0, 0], pos[pos < 128].tolist()

        a, ap = attend(torch.cat([q1, q1], dim=1))
        b, bp = attend(torch.cat([q1, q2], dim=1))
        assert float((a - b).abs().max().item()) == 0.0
        assert ap == [10]
        assert bp == [10, 90]  # Shared NVMe read pools both hits while per-query mask isolates q1!

    # Case B: Multi-head + Stage-1 box pruning + max_cand_blocks cap + 4 queries
    torch.manual_seed(77)
    with TorchHorizonMLACache(
        32,
        16,
        sink=0,
        hot_window=16,
        dtype=torch.float32,
        disk_path=tmp_path / "causal_pruned",
        box_block_size=16,
        box_top_blocks=4,
        max_cand_blocks=4,
        k_per_query=2,
        top_tokens=2,
        max_l4_tokens=16,
        expand_lo=0,
        expand_hi=0,
        refresh_interval=1,
    ) as cache:
        # 64 blocks * 16 = 1024 cold tokens + 16 hot = 1040 total
        c = torch.zeros(1040, 32)
        c[10, 0] = 12.0
        c[400, 1] = 12.0
        c[700, 2] = 12.0
        c[950, 3] = 12.0
        cache.update(c, torch.zeros(1040, 16))

        H = 4
        q_a = torch.zeros(H, 4, 32)
        q_a[:, 0, 0] = 1.0
        q_a[:, 1, 1] = 1.0
        q_a[:, 2, 0] = 1.0
        q_a[:, 3, 1] = 1.0

        q_b = q_a.clone()
        q_b[:, 2, :] = 0.0
        q_b[:, 2, 2] = 1.0
        q_b[:, 3, :] = 0.0
        q_b[:, 3, 3] = 1.0

        pe = torch.zeros(H, 4, 16)
        k_a, v_a = cache.fetch_active_latents(q_a, pe, torch.zeros(4, 32), torch.zeros(4, 16))
        y_a = torch_mla_absorbed_attention(q_a, pe, k_a, v_a, scale=0.1, mask="causal")

        k_b, v_b = cache.fetch_active_latents(q_b, pe, torch.zeros(4, 32), torch.zeros(4, 16))
        y_b = torch_mla_absorbed_attention(q_b, pe, k_b, v_b, scale=0.1, mask="causal")

        # Prefix queries 0 and 1 must be invariant to changes in future queries 2 and 3.
        # Bit-exact 0.0 only holds when both attend() calls reduce the identical prefix
        # in the identical order; on x86_64 Windows the float32 BLAS reduction order
        # differs between calls (~2.4e-07 observed), the same platform class as PR #7.
        # Assert a float32-epsilon bound instead, which still fails on any real leak.
        assert float((y_a[:, :2] - y_b[:, :2]).abs().max().item()) <= 1e-6


def test_mid_decode_save_resume_exact_parity_and_relocatable_dir(tmp_path: Path):
    """Saving mid-decode with a warm `_dec_*` working set + `refresh_interval=16` MUST preserve
    exact cold selection parity across the remaining refresh window AND across the next refresh,
    even after moving `session_dir` and deleting the original cache files."""
    work_dir = tmp_path / "work"
    save_dir = tmp_path / "save"
    moved_dir = tmp_path / "relocated_save"

    q1 = torch.zeros(1, 1, 32)
    q1[0, 0, 0] = 1.0
    q2 = torch.zeros(1, 1, 32)
    q2[0, 0, 1] = 1.0
    pe1 = torch.zeros(1, 1, 16)

    with TorchHorizonMLACache(
        32,
        16,
        sink=0,
        hot_window=16,
        dtype=torch.float32,
        disk_path=work_dir / "torch",
        k_per_query=1,
        top_tokens=1,
        expand_lo=0,
        expand_hi=0,
        refresh_interval=16,
        unlink_on_close=True,
    ) as cache:
        c = torch.zeros(144, 32)
        c[10, 0] = 10.0
        c[90, 1] = 10.0
        cache.update(c, torch.zeros(144, 16))

        # Warm the decode working set with q1 (_dec_age=1), advance 1 token, then save
        cache.fetch_active_latents(q1, pe1, torch.zeros(1, 32), torch.zeros(1, 16), return_positions=True)
        cache.update(torch.zeros(1, 32), torch.zeros(1, 16))
        assert cache.offset == 145
        cache.save_session(save_dir)

        # Verify full memory accounting includes live decode working set (`_dec_*`)
        extra = sum(
            t.numel() * t.element_size() for t in (cache._dec_c, cache._dec_pe, cache._dec_pos)
        )
        assert extra > 0
        assert cache.working_set_bytes() == extra
        assert cache.gpu_kv_bytes() == cache.hot_kv_bytes() + extra
        assert cache.last_query_stats["pcie_total_h2d_bytes"] == 0
        assert cache.last_query_stats["selected_payload_bytes"] > 0

        # Trace 18 subsequent decode steps live (steps 2..16 reuse [10]; step 17 refreshes to [90]!)
        live_trace: list[list[int]] = []
        for _ in range(18):
            _, _, pos = cache.fetch_active_latents(
                q2, pe1, torch.zeros(1, 32), torch.zeros(1, 16), return_positions=True
            )
            live_trace.append(pos[pos < 128].tolist())
            cache.update(torch.zeros(1, 32), torch.zeros(1, 16))

    # Original files were unlinked on close; relocate save_dir to prove 100% self-contained persistence!
    shutil.move(str(save_dir), str(moved_dir))

    with TorchHorizonMLACache.load_session(moved_dir, device="cpu") as resumed:
        assert resumed.offset == 145
        assert resumed.refresh_interval == 16
        assert resumed.working_set_bytes() == extra
        assert resumed.gpu_kv_bytes() == resumed.hot_kv_bytes() + extra

        resumed_trace: list[list[int]] = []
        for _ in range(18):
            _, _, pos = resumed.fetch_active_latents(
                q2, pe1, torch.zeros(1, 32), torch.zeros(1, 16), return_positions=True
            )
            resumed_trace.append(pos[pos < 128].tolist())
            resumed.update(torch.zeros(1, 32), torch.zeros(1, 16))

    assert live_trace[0] == [10]
    assert resumed_trace == live_trace
    assert resumed_trace[14] == [10]  # _dec_age 15 -> 16 (last reuse)
    assert resumed_trace[15] == [90]  # refreshed cleanly to q2's cold hit [90]!


def test_box_bound_adversarial_127_over_128_zero_underestimation(tmp_path: Path):
    """Verify `_fp16_scale_ceil`, `_compute_box_bounds`, and `compute_box_upper_bounds`
    have 0 underestimation violations even on adversarial 127/128 inputs where BF16 rounds 381 -> 380."""
    # Exact adversarial 127/128 case (3 * 127 / 128 = 381/128 = 2.9765625)
    k_i8 = np.zeros((4, 16, 64), dtype=np.int8)
    k_i8[:, :, :3] = 127
    s_f16 = np.full((4, 16), 1.0 / 128.0, dtype=np.float16)

    bmin, bmax, bscale = _compute_box_bounds(k_i8, s_f16)
    x64 = k_i8.astype(np.float64) * s_f16.astype(np.float64)[:, :, None]
    assert np.all(bmin.astype(np.float64) * bscale.astype(np.float64)[:, None] <= x64.min(axis=1))
    assert np.all(bmax.astype(np.float64) * bscale.astype(np.float64)[:, None] >= x64.max(axis=1))
    assert np.all(bmin.astype(np.float32) * bscale.astype(np.float32)[:, None] <= x64.min(axis=1).astype(np.float32))
    assert np.all(bmax.astype(np.float32) * bscale.astype(np.float32)[:, None] >= x64.max(axis=1).astype(np.float32))

    # End-to-end cache UB check on adversarial 127/128 blocks
    with TorchHorizonMLACache(
        64,
        16,
        sink=0,
        hot_window=0,
        dtype=torch.float32,
        disk_path=tmp_path / "adv_ub",
        box_block_size=16,
    ) as cache:
        c_in = torch.zeros((64, 64), dtype=torch.float32)
        c_in[:, :3] = 127.0 / 128.0
        pe_in = torch.zeros((64, 16), dtype=torch.float32)
        pe_in[:, :3] = 127.0 / 128.0
        cache.update(c_in, pe_in)

        q_c = torch.zeros((1, 64), dtype=torch.float32)
        q_c[0, :3] = 1.0
        q_pe = torch.zeros((1, 16), dtype=torch.float32)
        q_pe[0, :3] = 1.0

        ub = cache.compute_box_upper_bounds(q_c, q_pe)
        blks, _ = cache._read_blocks_disk(np.arange(cache.n_blocks, dtype=np.int32))
        real_c = (blks["c"].astype(np.float32) * blks["cs"].astype(np.float32)[:, :, None]) @ q_c[0].numpy()
        real_p = (blks["pe"].astype(np.float32) * blks["ps"].astype(np.float32)[:, :, None]) @ q_pe[0].numpy()
        real_max = (real_c + real_p).max(axis=1)
        assert np.all(ub[0] >= real_max), f"UB underestimated adversarial 127/128 max: {ub[0]} < {real_max}"

    # Randomized extreme scale stress test for _fp16_scale_ceil and _compute_box_bounds
    rng = np.random.default_rng(2026)
    rand_i8 = rng.integers(-127, 128, size=(32, 16, 48), dtype=np.int8)
    rand_s = rng.choice(
        np.array([1e-4, 1 / 128, 0.03, 0.3, 1.0, 7.5, 64.0], dtype=np.float16), size=(32, 16)
    )
    bmin_r, bmax_r, bs_r = _compute_box_bounds(rand_i8, rand_s)
    x64_r = rand_i8.astype(np.float64) * rand_s.astype(np.float64)[:, :, None]
    assert np.all(bmin_r.astype(np.float64) * bs_r.astype(np.float64)[:, None] <= x64_r.min(axis=1))
    assert np.all(bmax_r.astype(np.float64) * bs_r.astype(np.float64)[:, None] >= x64_r.max(axis=1))
    amax_test = np.array([127.0 / 128.0, 0.3 * 127.0, 1e-5, 1000.0], dtype=np.float64)
    sc_test = _fp16_scale_ceil(amax_test)
    assert np.all(sc_test.astype(np.float64) * 127.0 >= amax_test)


def _output_cache(out: Any) -> Any:
    """Return HF model output cache across transformers 4.x/5.x (`cache` vs `past_key_values`)."""
    if hasattr(out, "cache"):
        return out.cache
    return getattr(out, "past_key_values", None)


def test_hf_padding_mask_use_cache_implicit_cache_and_batch_rejection():
    """Verify ALL HF DeepseekV3Model wrapper semantics from HKV-review checks.py:
      1. 2D padding mask & 4D additive mask: masked_input_delta_hkv == 0.0 (prefill + decode)
      2. use_cache=False: never mutates session (`seq_len == 0`) & `repeat_delta == 0.0`
      3. implicit use_cache=True (no cache= or empty DynamicCache): returns populated session
         (`ret.cache.get_seq_length() == 3`) without mutating `model.horizon_mla_session` (`0`)
      4. batch_size > 1: raises NotImplementedError BEFORE mutating session state
    """
    cfg = _tiny_v3_config()
    torch.manual_seed(2026)
    base_model = DeepseekV3Model(cfg).eval()

    # 1a. 2D padding mask on prefill + subsequent decode step
    @torch.no_grad()
    def _run_padded(first: int, wrapped: bool) -> tuple[torch.Tensor, torch.Tensor]:
        m = copy.deepcopy(base_model)
        am_pre = torch.tensor([[0, 0, 1, 1, 1, 1]])
        am_dec = torch.tensor([[0, 0, 1, 1, 1, 1, 1]])
        kwargs_pre = dict(attention_mask=am_pre, use_cache=True)
        kwargs_dec = dict(attention_mask=am_dec, use_cache=True)
        if wrapped:
            sess = wrap_hf_deepseek_mla(m, dtype=torch.float32)
            kwargs_pre["cache"] = sess
            kwargs_dec["cache"] = sess
        try:
            out_pre = m(torch.tensor([[first, 2, 3, 4, 5, 6]]), **kwargs_pre)
            if not wrapped:
                import inspect as _inspect

                _params = _inspect.signature(m.forward).parameters
                _ckw = "cache" if "cache" in _params else "past_key_values"
                kwargs_dec[_ckw] = _output_cache(out_pre)
            out_dec = m(torch.tensor([[7]]), **kwargs_dec)
            return out_pre.last_hidden_state[0, -1], out_dec.last_hidden_state[0, -1]
        finally:
            if wrapped:
                sess.close()

    pre_s1, dec_s1 = _run_padded(1, False)
    pre_s99, dec_s99 = _run_padded(99, False)
    pre_h1, dec_h1 = _run_padded(1, True)
    pre_h99, dec_h99 = _run_padded(99, True)
    assert float((pre_s1 - pre_s99).abs().max().item()) == 0.0
    assert float((pre_h1 - pre_h99).abs().max().item()) == 0.0
    assert float((dec_s1 - dec_s99).abs().max().item()) == 0.0
    assert float((dec_h1 - dec_h99).abs().max().item()) == 0.0
    assert float((pre_h1 - pre_s1).abs().max().item()) < 1e-4
    assert float((dec_h1 - dec_s1).abs().max().item()) < 1e-4

    # 1b. 4D additive causal + padding mask
    mask_4d = _make_causal_4d_mask(6, dtype=torch.float32)
    mask_4d[:, :, :, :2] = float("-inf")
    with torch.no_grad():
        m4_a = copy.deepcopy(base_model)
        s4_a = wrap_hf_deepseek_mla(m4_a, dtype=torch.float32)
        y4_a = m4_a(torch.tensor([[1, 2, 3, 4, 5, 6]]), attention_mask=mask_4d, cache=s4_a, use_cache=True).last_hidden_state[0, -1]
        s4_a.close()

        m4_b = copy.deepcopy(base_model)
        s4_b = wrap_hf_deepseek_mla(m4_b, dtype=torch.float32)
        y4_b = m4_b(torch.tensor([[99, 2, 3, 4, 5, 6]]), attention_mask=mask_4d, cache=s4_b, use_cache=True).last_hidden_state[0, -1]
        s4_b.close()
    assert float((y4_a - y4_b).abs().max().item()) == 0.0

    # 2. use_cache=False never mutates session & produces identical repeated outputs
    model = copy.deepcopy(base_model)
    tokens = torch.tensor([[4, 5, 6]])
    with torch.no_grad():
        s = wrap_hf_deepseek_mla(model, dtype=torch.float32)
        a = model(tokens, use_cache=False).last_hidden_state
        b = model(tokens, use_cache=False).last_hidden_state
        assert s.get_seq_length() == 0
        assert float((a - b).abs().max().item()) == 0.0
        s.close()

    # 3. Implicit use_cache=True (no cache= AND empty DynamicCache) returns populated session
    with torch.no_grad():
        implicit = wrap_hf_deepseek_mla(model, dtype=torch.float32)
        ret = model(tokens, use_cache=True)
        ret_cache = _output_cache(ret)
        assert ret_cache.get_seq_length() == 3
        assert implicit.get_seq_length() == 0
        # Continuing with ret_cache works cleanly
        ret2 = model(torch.tensor([[7]]), cache=ret_cache, use_cache=True)
        assert _output_cache(ret2).get_seq_length() == 4
        assert implicit.get_seq_length() == 0
        ret_cache.close()

        # Empty HF DynamicCache is also handled cleanly without mutating `implicit`
        ret_dc = model(tokens, cache=DynamicCache(), use_cache=True)
        ret_dc_cache = _output_cache(ret_dc)
        assert ret_dc_cache.get_seq_length() == 3
        assert implicit.get_seq_length() == 0
        ret_dc_cache.close()
        implicit.close()

    # 4. batch_size > 1 raises NotImplementedError BEFORE mutating session state
    with torch.no_grad():
        batch_session = wrap_hf_deepseek_mla(model, dtype=torch.float32)
        with pytest.raises(NotImplementedError, match="batch_size == 1"):
            model(tokens.repeat(2, 1), cache=batch_session, use_cache=True)
        assert batch_session.get_seq_length() == 0
        with pytest.raises(NotImplementedError, match="batch_size == 1"):
            model(tokens.repeat(2, 1), use_cache=True)
        assert batch_session.get_seq_length() == 0
        batch_session.close()

    # 5. DeepseekV3ForCausalLM wrapper compatibility
    lm = DeepseekV3ForCausalLM(cfg).eval()
    lm_sess = wrap_hf_deepseek_mla(lm, dtype=torch.float32)
    with torch.no_grad():
        _ = lm(tokens, use_cache=False)
        assert lm_sess.get_seq_length() == 0
        out_lm = lm(tokens, use_cache=True)
        out_lm_cache = _output_cache(out_lm)
        assert out_lm_cache.get_seq_length() == 3
        assert lm_sess.get_seq_length() == 0
        out_lm_cache.close()
    lm_sess.close()


def test_large_chunk_gt_128_tiles_l4_and_never_silently_skips_cold(tmp_path: Path):
    """When `L > l4_query_max_len` (e.g. L=160 > 128) and cold tokens exist,
    `TorchHorizonMLAAttention` tiles L4 queries instead of silently skipping L4,
    while maintaining full causal parity against dense reference."""
    torch.manual_seed(11)
    cfg = _tiny_v3_config(rope_interleave=True, q_lora_rank=64)
    ref_attn = DeepseekV3Attention(cfg, layer_idx=0).eval()
    rotary = DeepseekV3RotaryEmbedding(cfg)

    T_pre = 64
    T_big = 160
    T = T_pre + T_big
    x = torch.randn((1, T, cfg.hidden_size), dtype=torch.float32)
    pos_ids = torch.arange(T, dtype=torch.long).unsqueeze(0)
    cos, sin = rotary(x, pos_ids)
    causal_mask = _make_causal_4d_mask(T, dtype=torch.float32)

    with torch.no_grad():
        ref_out, _ = ref_attn(x, position_embeddings=(cos, sin), attention_mask=causal_mask)

    cache = TorchHorizonMLACache(
        kv_lora_rank=cfg.kv_lora_rank,
        qk_rope_head_dim=cfg.qk_rope_head_dim,
        sink=8,
        hot_window=16,
        device="cpu",
        dtype=torch.float32,
        disk_path=tmp_path / "tiled_gt_128",
        box_block_size=16,
        top_tokens=256,
        k_per_query=256,
        max_l4_tokens=256,
        refresh_interval=1,
    )
    wrapped = TorchHorizonMLAAttention(ref_attn, layer_cache=cache, l4_query_max_len=128)
    try:
        with torch.no_grad():
            o1, _ = wrapped(x[:, :T_pre], position_embeddings=(cos[:, :T_pre], sin[:, :T_pre]))
            assert cache.n_cold == T_pre - 8 - 16
            o2, _ = wrapped(x[:, T_pre:], position_embeddings=(cos[:, T_pre:], sin[:, T_pre:]))
            got = torch.cat([o1, o2], dim=1)
        # If L4 had been skipped for L=160 > 128, error vs dense reference would be huge (~0.5+)!
        max_err = float((got - ref_out).abs().max().item())
        assert max_err < 2e-2, f"L=160 > 128 chunk diverged from dense ref (L4 skipped?): {max_err}"
    finally:
        cache.close()


def test_rope_never_silently_skipped():
    """Calling `TorchHorizonMLAAttention` with `position_embeddings=None` must either
    compute RoPE via an attached `rotary_emb` or raise ValueError (never silently skip RoPE)."""
    torch.manual_seed(5)
    cfg = _tiny_v3_config(rope_interleave=True, q_lora_rank=64)
    ref_attn = DeepseekV3Attention(cfg, layer_idx=0).eval()
    rotary = DeepseekV3RotaryEmbedding(cfg)
    x = torch.randn((1, 8, cfg.hidden_size), dtype=torch.float32)
    pos_ids = torch.arange(8, dtype=torch.long).unsqueeze(0)
    cos, sin = rotary(x, pos_ids)

    wrapped_no_rot = TorchHorizonMLAAttention(ref_attn, layer_cache=None, rotary_emb=None)
    with pytest.raises(ValueError, match="RoPE"):
        wrapped_no_rot(x, position_embeddings=None)

    wrapped_with_rot = TorchHorizonMLAAttention(ref_attn, layer_cache=None, rotary_emb=rotary)
    with torch.no_grad():
        out_explicit, _ = wrapped_with_rot(x, position_embeddings=(cos, sin))
        out_auto, _ = wrapped_with_rot(x, position_embeddings=None)
    assert float((out_explicit - out_auto).abs().max().item()) < 1e-6


def test_parallel_pread_and_evict_box_page_cache_knob(tmp_path: Path):
    """Verify multi-threaded `_pread_all` (>= 256 KiB) matches exact bytes and
    `evict_box_page_cache=False` persists cleanly through save_session/load_session."""
    blob_path = tmp_path / "large.bin"
    payload = (np.arange(512 * 1024, dtype=np.uint32) % 251).astype(np.uint8).tobytes()
    blob_path.write_bytes(payload)
    import os

    # Use _open_tracked so the fd is registered: on Windows the parallel
    # pread emulation reopens an independent handle per worker (os.dup would
    # share the file offset and race), and O_BINARY avoids text-mode 0x1A
    # truncation of this binary payload.
    fd = _open_tracked(blob_path, os.O_RDONLY)
    try:
        got_full = _pread_all(fd, len(payload), 0, drop_cache=True, parallel=True)
        got_slice = _pread_all(fd, 300_000, 17_321, drop_cache=False, parallel=True)
        assert got_full == payload
        assert got_slice == payload[17_321 : 17_321 + 300_000]
    finally:
        _close_tracked(fd)

    sdir = tmp_path / "keep_box_session"
    with TorchHorizonMLACache(
        64,
        16,
        sink=8,
        hot_window=16,
        dtype=torch.float32,
        disk_path=sdir / "layer_000",
        evict_box_page_cache=False,
        refresh_interval=1,
    ) as cache:
        assert cache.evict_box_page_cache is False
        c = torch.randn((512, 64))
        pe = torch.randn((512, 16))
        c[200] = F.normalize(torch.ones(64), dim=0) * 10.0
        cache.update(c, pe)
        cache.save_session(sdir)

    with TorchHorizonMLACache.load_session(sdir, device="cpu") as resumed:
        assert resumed.evict_box_page_cache is False
        q_c = F.normalize(torch.ones(64), dim=0).view(1, 1, 64)
        q_pe = torch.zeros(1, 1, 16)
        _, _, pos = resumed.fetch_active_latents(q_c, q_pe, return_positions=True)
        assert 200 in set(pos.tolist())


# ---------------------------------------------------------------------------
# 7. Adversarial Audit P0/P1 Regression Tests:
#    HF Eager 4D Mask Causality & 2D Padding, use_cache=False + Non-Empty Cache,
#    Zero-Scale Quantization, Higham UB Margin, top_tokens Cap, Immutable Resume,
#    Atomic Save, 0-Layer Load, Ephemeral disk_dir Preservation, Chunk-Only Masks
# ---------------------------------------------------------------------------


def test_p0_1_hf_eager_4d_mask_causality_and_2d_padding_preserved(tmp_path: Path):
    """P0-1 regression: on HF DeepseekV3ForCausalLM & DeepseekV2ForCausalLM with eager attention:
      1. `get_mask_sizes(q_len)` returns `(q_len, past_seen)` (not `(q_len, 0)`).
      2. Multi-token follow-up after non-empty cache (`past_seen > 0`) MUST be strictly causal
         (changing future token in the follow-up chunk leaves prefix logits bit-identical!).
      3. 2D padding mask passed on follow-up (`past_seen > 0`, both full-seq and chunk-only)
         MUST NOT be overridden by HF's synthesized eager 4D causal mask!
    """
    from transformers import DeepseekV2ForCausalLM

    for cfg_fn, model_cls in (
        (_tiny_v3_config, DeepseekV3ForCausalLM),
        (_tiny_v2_config, DeepseekV2ForCausalLM),
    ):
        torch.manual_seed(2026)
        cfg = cfg_fn()
        cfg._attn_implementation = "eager"
        base = model_cls(cfg).eval()
        assert base.config._attn_implementation == "eager"

        # 1. Causality invariance on multi-token follow-up when past_seen > 0
        #    (explicitly verify HF eager materialized a non-None 4D mask AND causality still holds!)
        m_a = copy.deepcopy(base).eval()
        m_b = copy.deepcopy(base).eval()
        sess_a = wrap_hf_deepseek_mla(m_a, dtype=torch.float32, sink=4, hot_window=8, refresh_interval=1)
        sess_b = wrap_hf_deepseek_mla(m_b, dtype=torch.float32, sink=4, hot_window=8, refresh_interval=1)
        seen_hf_masks: list[object] = []
        orig_attn_fwd = m_a.model.layers[0].self_attn.forward

        def _spy_attn_fwd(*args, **kwargs):
            seen_hf_masks.append(kwargs.get("attention_mask", args[2] if len(args) > 2 else None))
            return orig_attn_fwd(*args, **kwargs)

        m_a.model.layers[0].self_attn.forward = _spy_attn_fwd
        try:
            prefix = torch.tensor([[10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21]])
            with torch.no_grad():
                _ = m_a(prefix, cache=sess_a, use_cache=True)
                _ = m_b(prefix, cache=sess_b, use_cache=True)
                assert sess_a.get_seq_length() == 12
                assert sess_a.get_mask_sizes(6) == (6, 12)

                follow_a = torch.tensor([[30, 31, 32, 33, 34, 40]])
                follow_b = torch.tensor([[30, 31, 32, 33, 34, 99]])  # future token 5 changed!
                out_a = m_a(follow_a, cache=sess_a, use_cache=True).logits
                out_b = m_b(follow_b, cache=sess_b, use_cache=True).logits
                # Confirm HF eager actually materialized a 4D causal mask on the follow-up!
                assert isinstance(seen_hf_masks[-1], torch.Tensor) and seen_hf_masks[-1].ndim == 4
                # Earlier tokens 0..4 MUST be strictly invariant to future token 5!
                assert float((out_a[:, :5] - out_b[:, :5]).abs().max().item()) == 0.0
        finally:
            sess_a.close()
            sess_b.close()

        # 2. 2D padding mask honored even when eager create_causal_mask synthesizes a 4D mask
        m_p1 = copy.deepcopy(base).eval()
        m_p2 = copy.deepcopy(base).eval()
        s_p1 = wrap_hf_deepseek_mla(m_p1, dtype=torch.float32, sink=4, hot_window=16, refresh_interval=1)
        s_p2 = wrap_hf_deepseek_mla(m_p2, dtype=torch.float32, sink=4, hot_window=16, refresh_interval=1)
        try:
            with torch.no_grad():
                am_pre = torch.tensor([[0, 0, 1, 1, 1, 1]])
                _ = m_p1(torch.tensor([[1, 2, 3, 4, 5, 6]]), attention_mask=am_pre, cache=s_p1, use_cache=True)
                _ = m_p2(torch.tensor([[88, 99, 3, 4, 5, 6]]), attention_mask=am_pre, cache=s_p2, use_cache=True)
                # Follow-up chunk with full 2D mask masking positions 0,1 AND chunk pos 6
                am_f = torch.tensor([[0, 0, 1, 1, 1, 1, 0, 1, 1]])
                y_p1 = m_p1(torch.tensor([[12, 20, 21]]), attention_mask=am_f, cache=s_p1, use_cache=True).logits
                y_p2 = m_p2(torch.tensor([[77, 20, 21]]), attention_mask=am_f, cache=s_p2, use_cache=True).logits
                assert float((y_p1[:, 1:] - y_p2[:, 1:]).abs().max().item()) == 0.0

                # Chunk-only 2D mask `(1, L)` when past_offset > 0
                am_chunk = torch.tensor([[0, 1, 1]])
                y_c1 = m_p1(torch.tensor([[5, 30, 31]]), attention_mask=am_chunk, cache=s_p1, use_cache=True).logits
                y_c2 = m_p2(torch.tensor([[123, 30, 31]]), attention_mask=am_chunk, cache=s_p2, use_cache=True).logits
                assert float((y_c1[:, 1:] - y_c2[:, 1:]).abs().max().item()) == 0.0
        finally:
            s_p1.close()
            s_p2.close()


def test_p0_2_use_cache_false_with_nonempty_session_stateless_and_unshifted():
    """P0-2 regression: calling model(..., past_key_values=nonempty_sess, use_cache=False)
    MUST NOT shift RoPE position_ids, MUST NOT mutate `sess`, and MUST return `cache=None`."""
    torch.manual_seed(99)
    cfg = _tiny_v3_config()
    lm = DeepseekV3ForCausalLM(cfg).eval()
    sess = wrap_hf_deepseek_mla(lm, dtype=torch.float32)
    try:
        prefill_ids = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8]])
        probe_ids = torch.tensor([[10, 11, 12]])
        with torch.no_grad():
            _ = lm(prefill_ids, cache=sess, use_cache=True)
            assert sess.get_seq_length() == 8

            ref_stateless = lm(probe_ids, use_cache=False)
            assert _output_cache(ref_stateless) is None
            assert sess.get_seq_length() == 8

            # Pass non-empty session via `cache=` with `use_cache=False`
            out_cache = lm(probe_ids, cache=sess, use_cache=False)
            assert _output_cache(out_cache) is None
            assert sess.get_seq_length() == 8
            assert float((out_cache.logits - ref_stateless.logits).abs().max().item()) == 0.0

            # Also pass via legacy `past_key_values=` kwarg with `use_cache=False`
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                out_pkv = lm(probe_ids, past_key_values=sess, use_cache=False)
            assert _output_cache(out_pkv) is None
            assert sess.get_seq_length() == 8
            assert float((out_pkv.logits - ref_stateless.logits).abs().max().item()) == 0.0
    finally:
        sess.close()


def test_torch_mla_quant_floor_higham_margin_top_tokens_immutable_and_0layer(tmp_path: Path):
    """Regression suite for:
      - `_quant_int8_rows_torch` scale floor at 2^-24 (zeros & 1e-6 produce finite non-zero fp16 scale)
      - Higham Cauchy-Schwarz float32 rounding margin in `compute_box_upper_bounds`
      - `top_tokens` cap enforced in `query_cold`
      - Loaded session `.mla.blk`/`.mla.box` stays byte-for-byte immutable across post-resume updates
      - `wrap_hf_deepseek_mla` refuses to silently truncate existing session unless `overwrite=True`
      - 0-layer `TorchHorizonMLASession.load_session` succeeds without IndexError
      - `_clone_ephemeral_session` preserves `disk_dir` in an isolated `_ephemeral_*` subdir
      - Tiled chunk-only 4D mask `(1, 1, L, L)` works when `past_offset > 0` and `L > l4_query_max_len`
    """
    from horizonkv.torch_mla import _FP16_MIN_POS, _clone_ephemeral_session, _quant_int8_rows_torch

    # 1. Quantization scale floor (never fp16(0.0) or NaN)
    for x_in in (torch.zeros((4, 32)), torch.full((4, 32), 1e-6), torch.full((4, 32), -1e-7)):
        q, sc = _quant_int8_rows_torch(x_in)
        assert np.all(np.isfinite(sc))
        assert np.all(sc >= _FP16_MIN_POS)
        assert q.dtype == np.int8

    # 2. Higham float32 rounding margin on cancellation-prone large-D vectors
    torch.manual_seed(1234)
    d_c, d_pe = 512, 64
    with TorchHorizonMLACache(
        d_c, d_pe, sink=0, hot_window=0, dtype=torch.float32, disk_path=tmp_path / "higham"
    ) as c_hm:
        # Opposite-sign large components designed to cause near-zero cancellation in float32
        vals = torch.randn((32, d_c), dtype=torch.float32) * 100.0
        pes = torch.randn((32, d_pe), dtype=torch.float32) * 100.0
        c_hm.update(vals, pes)
        q_c = torch.randn((16, d_c), dtype=torch.float32) * 100.0
        q_p = torch.randn((16, d_pe), dtype=torch.float32) * 100.0
        ub = c_hm.compute_box_upper_bounds(q_c, q_p)
        blks, _ = c_hm._read_blocks_disk(np.arange(c_hm.n_blocks, dtype=np.int32))
        c_hat = torch.from_numpy(blks["c"].astype(np.float32) * blks["cs"].astype(np.float32)[:, :, None])
        p_hat = torch.from_numpy(blks["pe"].astype(np.float32) * blks["ps"].astype(np.float32)[:, :, None])
        true_max = (torch.einsum("qd,btd->qbt", q_c, c_hat) + torch.einsum("qp,btp->qbt", q_p, p_hat)).amax(dim=-1).numpy()
        assert float((ub - true_max).min()) >= 0.0, f"Higham UB violated: min slack={(ub - true_max).min()}"

    # 3. `top_tokens` cap strictly enforced in `query_cold`
    with TorchHorizonMLACache(
        32, 16, sink=0, hot_window=0, dtype=torch.float32, disk_path=tmp_path / "top_cap",
        k_per_query=16, top_tokens=3, expand_lo=0, expand_hi=0, max_l4_tokens=256,
    ) as c_cap:
        c_cap.update(torch.randn((256, 32)), torch.randn((256, 16)))
        qc = torch.randn((8, 1, 32))
        qp = torch.randn((8, 1, 16))
        sel_c, _ = c_cap.query_cold(qc, qp, top_tokens=3, k_per_q=16, expand_lo=0, expand_hi=0)
        assert sel_c.shape[0] <= 3

    # 4. Immutable loaded session snapshot + overwrite guard
    sdir = tmp_path / "immut_sess"
    with TorchHorizonMLACache(
        32, 16, sink=0, hot_window=16, dtype=torch.float32, disk_path=sdir / "layer_000", box_block_size=16
    ) as c_orig:
        c_orig.update(torch.randn((80, 32)), torch.randn((80, 16)))
        c_orig.save_session(sdir)
    blk_before = (sdir / "layer_000.mla.blk").read_bytes()
    box_before = (sdir / "layer_000.mla.box").read_bytes()

    with TorchHorizonMLACache.load_session(sdir, device="cpu") as resumed:
        # Append 48 more tokens (spills 3 new B=16 blocks -> MUST go into delta overlay, NOT mutate sdir!)
        resumed.update(torch.randn((48, 32)), torch.randn((48, 16)))
        assert resumed.offset == 128
        assert resumed.n_blocks == 7
        assert (sdir / "layer_000.mla.blk").read_bytes() == blk_before
        assert (sdir / "layer_000.mla.box").read_bytes() == box_before
        # Querying and saving the extended session to a new directory merges base + delta cleanly!
        sdir2 = tmp_path / "immut_sess_ext"
        resumed.save_session(sdir2)
    with TorchHorizonMLACache.load_session(sdir2, device="cpu") as ext:
        assert ext.offset == 128
        assert ext.n_blocks == 7
        tiers = ext.all_tier_positions()
        assert (tiers["L0"] | tiers["L1_hot"] | tiers["L4"]) == set(range(128))

    # 5. wrap_hf_deepseek_mla refuses to silently truncate an existing session unless overwrite=True
    cfg = _tiny_v3_config()
    m_guard = DeepseekV3Model(cfg).eval()
    gdir = tmp_path / "guard_sess"
    s_init = wrap_hf_deepseek_mla(m_guard, session_dir=gdir, dtype=torch.float32)
    with torch.no_grad():
        _ = m_guard(torch.tensor([[1, 2, 3, 4]]), cache=s_init, use_cache=True)
    s_init.save_session(gdir)
    s_init.close()
    with pytest.raises(FileExistsError):
        wrap_hf_deepseek_mla(copy.deepcopy(m_guard), session_dir=gdir, dtype=torch.float32, resume=False)

    # 6. 0-layer session save & load succeeds cleanly
    zdir = tmp_path / "zero_layers"
    z_sess = TorchHorizonMLASession(num_layers=0, disk_dir=zdir)
    z_sess.save_session(zdir)
    z_loaded = TorchHorizonMLASession.load_session(zdir)
    assert len(z_loaded) == 0
    z_loaded.close()

    # 7. _clone_ephemeral_session preserves disk_dir in isolated _ephemeral_* subdir
    ed = tmp_path / "eph_base"
    tmpl = TorchHorizonMLASession(num_layers=1, kv_lora_rank=32, qk_rope_head_dim=16, disk_dir=ed)
    try:
        eph = _clone_ephemeral_session(tmpl)
        try:
            assert eph.disk_dir is not None
            assert eph.disk_dir.parent == ed
            assert eph.disk_dir.name.startswith("_ephemeral_")
            assert eph[0].is_disk
            eph_dir = eph.disk_dir
        finally:
            eph.close()
        assert not eph_dir.exists()
    finally:
        tmpl.close()

    # 8. Chunk-only 4D mask `(1, 1, L, L)` during tiled L > l4_query_max_len with past_offset > 0
    ref_attn = DeepseekV3Attention(cfg, layer_idx=0).eval()
    rotary = DeepseekV3RotaryEmbedding(cfg)
    c_tile = TorchHorizonMLACache(
        cfg.kv_lora_rank, cfg.qk_rope_head_dim, sink=4, hot_window=8, dtype=torch.float32,
        disk_path=tmp_path / "tile_4d", box_block_size=16, refresh_interval=1,
    )
    w_tile = TorchHorizonMLAAttention(ref_attn, layer_cache=c_tile, l4_query_max_len=16)
    try:
        x_all = torch.randn((1, 64, cfg.hidden_size))
        pos = torch.arange(64).unsqueeze(0)
        cos, sin = rotary(x_all, pos)
        with torch.no_grad():
            _ = w_tile(x_all[:, :32], position_embeddings=(cos[:, :32], sin[:, :32]))
            assert c_tile.n_cold > 0
            # L=32 > l4_query_max_len=16 with chunk-only 4D mask (1, 1, 32, 32)
            chunk_m4 = _make_causal_4d_mask(32, dtype=torch.float32)
            chunk_m4[:, :, :, 0] = float("-inf")
            x_a = x_all[:, 32:].clone()
            x_b = x_all[:, 32:].clone()
            x_b[:, 0] += 50.0  # masked out by chunk_m4[:, :, :, 0]
            # Evaluate on identical cloned state via snapshot comparison using fresh caches
        c_t1 = TorchHorizonMLACache(cfg.kv_lora_rank, cfg.qk_rope_head_dim, sink=4, hot_window=8, dtype=torch.float32, refresh_interval=1)
        c_t2 = TorchHorizonMLACache(cfg.kv_lora_rank, cfg.qk_rope_head_dim, sink=4, hot_window=8, dtype=torch.float32, refresh_interval=1)
        wt1 = TorchHorizonMLAAttention(ref_attn, layer_cache=c_t1, l4_query_max_len=16)
        wt2 = TorchHorizonMLAAttention(ref_attn, layer_cache=c_t2, l4_query_max_len=16)
        with torch.no_grad():
            _ = wt1(x_all[:, :32], position_embeddings=(cos[:, :32], sin[:, :32]))
            _ = wt2(x_all[:, :32], position_embeddings=(cos[:, :32], sin[:, :32]))
            o_a, _ = wt1(x_a, position_embeddings=(cos[:, 32:], sin[:, 32:]), attention_mask=chunk_m4)
            o_b, _ = wt2(x_b, position_embeddings=(cos[:, 32:], sin[:, 32:]), attention_mask=chunk_m4)
            assert float((o_a[:, 1:] - o_b[:, 1:]).abs().max().item()) == 0.0
    finally:
        c_tile.close()


# ---------------------------------------------------------------------------
# 8. v0.3.0 Breakthrough A: Staggered Refresh Phases + Double-Buffered Async
#    NVMe Prefetch + Lifecycle Drain Safety (close / truncate / save_session)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("async_prefetch", [True, False])
def test_staggered_refresh_phase_distribution_8_layers(tmp_path: Path, async_prefetch: bool):
    """Verify staggered per-layer refresh phases across an 8-layer TorchHorizonMLASession
    with refresh_interval=8 so at most 1 layer refreshes on any steady-state decode step
    (and <= ceil(num_layers / refresh_interval) when num_layers > refresh_interval)."""
    torch.manual_seed(2026)

    # Check phase assignment formulas for <, ==, and > refresh_interval
    with TorchHorizonMLASession(num_layers=4, kv_lora_rank=32, qk_rope_head_dim=16, refresh_interval=16) as s4:
        assert [l.refresh_phase for l in s4] == [0, 4, 8, 12]
        assert s4.stats()["refresh_phase"] == [0, 4, 8, 12]
    with TorchHorizonMLASession(num_layers=20, kv_lora_rank=32, qk_rope_head_dim=16, refresh_interval=8) as s20:
        phases_20 = [l.refresh_phase for l in s20]
        assert phases_20 == [li % 8 for li in range(20)]
        counts = [phases_20.count(p) for p in range(8)]
        assert max(counts) <= math.ceil(20 / 8)

    d_c, d_pe, H = 64, 16, 4
    n_layers, ri = 8, 8
    sdir = tmp_path / f"stagger8_async_{int(async_prefetch)}"
    sess = TorchHorizonMLASession(
        num_layers=n_layers,
        kv_lora_rank=d_c,
        qk_rope_head_dim=d_pe,
        sink=8,
        hot_window=16,
        device="cpu",
        dtype=torch.float32,
        disk_dir=sdir,
        box_block_size=16,
        box_top_blocks=8,
        k_per_query=4,
        top_tokens=32,
        max_l4_tokens=64,
        refresh_interval=ri,
        async_prefetch=async_prefetch,
        unlink_on_close=False,
    )
    try:
        assert [layer.refresh_phase for layer in sess] == list(range(8))
        assert sess.stats()["refresh_phase"] == list(range(8))
        assert sess.stats()["async_prefetch"] is async_prefetch

        # Populate cold NVMe blocks across all 8 layers (128 tokens -> 104 cold = 6 blocks + 8 tail)
        for li in range(n_layers):
            sess[li].update(torch.randn((128, d_c)), torch.randn((128, d_pe)))
            assert sess[li].n_cold == 104

        q_abs = torch.randn((H, 1, d_c))
        q_pe = torch.randn((H, 1, d_pe))
        c_one = torch.randn((1, d_c))
        pe_one = torch.randn((1, d_pe))

        # Step 0: initial cold working-set fill across all layers
        for layer in sess:
            layer.fetch_active_latents(q_abs, q_pe, c_one, pe_one, query_l4=True)
            layer.update(c_one, pe_one)

        # Steady-state steps 1..24 (3 full refresh cycles): EXACTLY 1 layer refreshes per step!
        refreshed_layer_per_step: list[list[int]] = []
        for _step in range(1, 25):
            before = [layer._refresh_count for layer in sess]
            for layer in sess:
                layer.fetch_active_latents(q_abs, q_pe, c_one, pe_one, query_l4=True)
                layer.update(c_one, pe_one)
            refreshed = [li for li, layer in enumerate(sess) if layer._refresh_count > before[li]]
            assert len(refreshed) <= 1, f"Staggered 8L/RI=8 refreshed {len(refreshed)} layers in one step: {refreshed}"
            assert len(refreshed) == 1
            refreshed_layer_per_step.append(refreshed)

        # Every 8-step window refreshes each of the 8 layers exactly once!
        for cycle in range(3):
            window_layers = [r[0] for r in refreshed_layer_per_step[cycle * 8 : (cycle + 1) * 8]]
            assert sorted(window_layers) == list(range(8))

        st = sess.stats()
        assert st["refresh_phase"] == list(range(8))
        if async_prefetch:
            assert st["async_prefetch_hits"] == 24
            assert st["async_prefetch_wait_ms"] >= 0.0
        else:
            assert st["async_prefetch_hits"] == 0
            assert st["sync_refresh_count"] == 8 + 24

        # Persist mid-decode and verify resumed session preserves staggered 1-layer/step cadence
        sess.save_session(sdir)
    finally:
        sess.close()

    with TorchHorizonMLASession.load_session(sdir, device="cpu") as resumed:
        assert [layer.refresh_phase for layer in resumed] == list(range(8))
        assert resumed.stats()["async_prefetch"] is async_prefetch
        q_abs = torch.randn((H, 1, d_c))
        q_pe = torch.randn((H, 1, d_pe))
        c_one = torch.randn((1, d_c))
        pe_one = torch.randn((1, d_pe))
        seen_after_resume: list[int] = []
        for _ in range(8):
            before = [layer._refresh_count for layer in resumed]
            for layer in resumed:
                layer.fetch_active_latents(q_abs, q_pe, c_one, pe_one, query_l4=True)
                layer.update(c_one, pe_one)
            refreshed = [li for li, layer in enumerate(resumed) if layer._refresh_count > before[li]]
            assert len(refreshed) == 1
            seen_after_resume.append(refreshed[0])
        assert sorted(seen_after_resume) == list(range(8))


@pytest.mark.parametrize("use_disk", [True, False])
def test_async_prefetch_hits_needle_recall_and_causality(tmp_path: Path, use_disk: bool):
    """Verify async double-buffered prefetch hits (> 0), exact planted-needle & cross-block
    [-1..+4] recall after async refresh handoff, concurrent update() across B=16 spill
    boundaries, and strict multi-query causality (prefix_delta == 0.0)."""
    torch.manual_seed(404)
    d_c, d_pe, H = 128, 32, 4
    sink, hot_window, B = 16, 64, 16
    T = 1024  # 16 sink + 64 hot + 944 cold (= 59 full B=16 blocks)

    # Plant 3 needles including B=16 block boundaries (cold_idx % 16 == 15 and 0)
    needle_pos = [
        sink + 10 * B + 15,  # pos 191: +1..+4 crosses into block 11
        sink + 30 * B + 15,  # pos 511: +1..+4 crosses into block 31
        sink + 48 * B + 0,   # pos 784: -1 crosses into block 47
    ]
    needle_c = F.normalize(torch.randn((3, d_c)), dim=-1) * math.sqrt(d_c)
    needle_pe = F.normalize(torch.randn((3, d_pe)), dim=-1) * math.sqrt(d_pe)

    c_stream = torch.randn((T, d_c), dtype=torch.float32)
    pe_stream = torch.randn((T, d_pe), dtype=torch.float32)
    for ni, pos in enumerate(needle_pos):
        c_stream[pos] = needle_c[ni] * 1.6
        pe_stream[pos] = needle_pe[ni] * 1.6

    def _make_q(ni: int) -> tuple[torch.Tensor, torch.Tensor]:
        qa = F.normalize(torch.randn((H, 1, d_c)), dim=-1) * math.sqrt(d_c)
        qp = F.normalize(torch.randn((H, 1, d_pe)), dim=-1) * math.sqrt(d_pe)
        qa[0, 0] = needle_c[ni]
        qp[0, 0] = needle_pe[ni]
        return qa.to(torch.bfloat16), qp.to(torch.bfloat16)

    attn_scale = 4.0 / math.sqrt(float(d_c + d_pe))
    with TorchHorizonMLACache(
        kv_lora_rank=d_c,
        qk_rope_head_dim=d_pe,
        sink=sink,
        hot_window=hot_window,
        device="cpu",
        dtype=torch.bfloat16,
        disk_path=(tmp_path / "async_needle") if use_disk else None,
        box_block_size=B,
        box_top_blocks=16,
        k_per_query=8,
        top_tokens=64,
        expand_lo=-1,
        expand_hi=4,
        max_l4_tokens=256,
        refresh_interval=4,
        refresh_phase=0,
        async_prefetch=True,
    ) as cache:
        cache.update(c_stream, pe_stream)

        qa0, qp0 = _make_q(0)
        qa1, qp1 = _make_q(1)
        qa2, qp2 = _make_q(2)

        # Step 0: initial cold fill targeting needle 0
        c_one = torch.randn((1, d_c), dtype=torch.bfloat16)
        pe_one = torch.randn((1, d_pe), dtype=torch.bfloat16)
        _, _, pos0 = cache.fetch_active_latents(qa0, qp0, c_one, pe_one, return_positions=True)
        assert set(range(needle_pos[0] - 1, needle_pos[0] + 5)).issubset(set(pos0.tolist()))
        cache.update(c_one, pe_one)

        # Steps 1, 2, 3: reuse needle 0 working set while feeding needle 1 query;
        # step 3 hits _dec_age == 4 == refresh_interval and submits 1-step-ahead prefetch for needle 1!
        for step in (1, 2, 3):
            c_s = torch.randn((1, d_c), dtype=torch.bfloat16)
            pe_s = torch.randn((1, d_pe), dtype=torch.bfloat16)
            cache.fetch_active_latents(qa1, qp1, c_s, pe_s, return_positions=True)
            if step < 3:
                assert cache._pending_prefetch is None
            else:
                assert cache._pending_prefetch is not None
            # Concurrent update() right after submit (must NOT corrupt or block-race!)
            cache.update(c_s, pe_s)

        # Step 4: consumes async prefetch for needle 1 -> exact cross-block span & cosine > 0.99!
        c4 = torch.randn((1, d_c), dtype=torch.bfloat16)
        pe4 = torch.randn((1, d_pe), dtype=torch.bfloat16)
        K_c, K_pe, K_pos = cache.fetch_active_latents(qa1, qp1, c4, pe4, return_positions=True)
        assert cache.stats()["async_prefetch_hits"] == 1
        assert cache.stats()["async_prefetch_wait_ms"] >= 0.0
        assert cache.stats()["refresh_phase"] == 0
        assert cache.last_query_stats["async_prefetch"] == 1
        pos_list = K_pos.tolist()
        assert len(pos_list) == len(set(pos_list)), "Duplicate positions after async refresh handoff!"
        assert set(range(needle_pos[1] - 1, needle_pos[1] + 5)).issubset(set(pos_list))
        out1 = torch_mla_absorbed_attention(qa1, qp1, K_c, K_pe, scale=attn_scale)
        cos1 = float(F.cosine_similarity(out1[0, 0].float().unsqueeze(0), needle_c[1].unsqueeze(0)).item())
        assert cos1 > 0.99, f"Async-prefetched needle 1 cosine too low: {cos1}"
        cache.update(c4, pe4)

        # Run across another full refresh cycle (also crossing a B=16 block spill!) targeting needle 2
        for _ in range(15):
            c_s = torch.randn((1, d_c), dtype=torch.bfloat16)
            pe_s = torch.randn((1, d_pe), dtype=torch.bfloat16)
            K_c2, K_pe2, K_pos2 = cache.fetch_active_latents(qa2, qp2, c_s, pe_s, return_positions=True)
            cache.update(c_s, pe_s)
        assert cache.stats()["async_prefetch_hits"] >= 4
        assert set(range(needle_pos[2] - 1, needle_pos[2] + 5)).issubset(set(K_pos2.tolist()))
        out2 = torch_mla_absorbed_attention(qa2, qp2, K_c2, K_pe2, scale=attn_scale)
        cos2 = float(F.cosine_similarity(out2[0, 0].float().unsqueeze(0), needle_c[2].unsqueeze(0)).item())
        assert cos2 > 0.99, f"Async-prefetched needle 2 cosine too low: {cos2}"

        # Strict tier disjointness across entire cache
        tiers = cache.all_tier_positions()
        assert len(tiers["L0"] & tiers["L1_hot"]) == 0
        assert len(tiers["L0"] & tiers["L4"]) == 0
        assert len(tiers["L1_hot"] & tiers["L4"]) == 0
        assert (tiers["L0"] | tiers["L1_hot"] | tiers["L4"]) == set(range(cache.offset))

    # Strict causality (prefix_delta == 0.0) when L > 1 arrives while an async prefetch is pending!
    with TorchHorizonMLACache(
        32,
        16,
        sink=0,
        hot_window=16,
        dtype=torch.float32,
        disk_path=(tmp_path / "async_causal") if use_disk else None,
        k_per_query=1,
        top_tokens=1,
        expand_lo=0,
        expand_hi=0,
        refresh_interval=2,
        async_prefetch=True,
    ) as c_causal:
        c = torch.zeros(144, 32)
        c[10, 0] = 10.0
        c[90, 1] = 10.0
        c_causal.update(c, torch.zeros(144, 16))

        q1 = torch.zeros(1, 1, 32)
        q1[0, 0, 0] = 1.0
        q2 = torch.zeros(1, 1, 32)
        q2[0, 0, 1] = 1.0
        pe1 = torch.zeros(1, 1, 16)

        # Warm step 0 (_dec_age=1), then step 1 (_dec_age=2 -> submits pending prefetch!)
        c_causal.fetch_active_latents(q1, pe1, torch.zeros(1, 32), torch.zeros(1, 16))
        c_causal.fetch_active_latents(q2, pe1, torch.zeros(1, 32), torch.zeros(1, 16))
        assert c_causal._pending_prefetch is not None

        # Multi-query L==2 call must drain prefetch and preserve bit-exact causality (prefix_delta == 0.0)
        pe2 = torch.zeros(1, 2, 16)
        k_a, v_a = c_causal.fetch_active_latents(
            torch.cat([q1, q1], dim=1), pe2, torch.zeros(2, 32), torch.zeros(2, 16)
        )
        assert c_causal._pending_prefetch is None
        y_a = torch_mla_absorbed_attention(torch.cat([q1, q1], dim=1), pe2, k_a, v_a, scale=0.1, mask="causal")

        k_b, v_b = c_causal.fetch_active_latents(
            torch.cat([q1, q2], dim=1), pe2, torch.zeros(2, 32), torch.zeros(2, 16)
        )
        y_b = torch_mla_absorbed_attention(torch.cat([q1, q2], dim=1), pe2, k_b, v_b, scale=0.1, mask="causal")
        assert float((y_a[:, :1] - y_b[:, :1]).abs().max().item()) == 0.0


def test_async_prefetch_drain_safety_on_close_truncate_save(tmp_path: Path):
    """Prove `_drain_prefetch()` cleanly waits for actively in-flight background NVMe preads
    before `save_session()`, `truncate()` (including `os.ftruncate`), and `close()` (including
    `os.close`) — zero EBADF/EOF races even when worker is mid-read."""
    import threading
    import time

    torch.manual_seed(777)
    d_c, d_pe, H = 64, 16, 4
    sink, hot_window, B = 8, 16, 16
    T = 512  # 8 sink + 16 hot + 488 cold = 30 blocks + 8 tail
    needle_pos = sink + 12 * B + 5
    needle_c = F.normalize(torch.randn((d_c,)), dim=-1) * math.sqrt(d_c)
    needle_pe = F.normalize(torch.randn((d_pe,)), dim=-1) * math.sqrt(d_pe)

    c_data = torch.randn((T, d_c), dtype=torch.float32)
    pe_data = torch.randn((T, d_pe), dtype=torch.float32)
    c_data[needle_pos] = needle_c * 1.8
    pe_data[needle_pos] = needle_pe * 1.8

    q_abs = torch.randn((H, 1, d_c), dtype=torch.float32)
    q_pe = torch.randn((H, 1, d_pe), dtype=torch.float32)
    q_abs[0, 0] = needle_c
    q_pe[0, 0] = needle_pe

    def _make_cache_and_trigger_inflight(name: str):
        cache = TorchHorizonMLACache(
            kv_lora_rank=d_c,
            qk_rope_head_dim=d_pe,
            sink=sink,
            hot_window=hot_window,
            device="cpu",
            dtype=torch.float32,
            disk_path=tmp_path / name,
            box_block_size=B,
            box_top_blocks=4,
            k_per_query=4,
            top_tokens=16,
            max_l4_tokens=64,
            refresh_interval=2,
            async_prefetch=True,
        )
        cache.update(c_data, pe_data)

        worker_entered = threading.Event()
        worker_finished = threading.Event()
        worker_errors: list[Exception] = []
        orig_pread_box = cache._pread_box_range

        def _slow_pread_box(b0: int, cnt: int) -> bytes:
            worker_entered.set()
            time.sleep(0.05)  # hold background thread mid-read while caller invokes save/truncate/close
            try:
                return orig_pread_box(b0, cnt)
            except Exception as exc:
                worker_errors.append(exc)
                raise
            finally:
                worker_finished.set()

        cache._pread_box_range = _slow_pread_box  # type: ignore[method-assign]

        # Step 0 warm (_dec_age=1), step 1 submits prefetch (_dec_age=2)
        cache.fetch_active_latents(q_abs, q_pe, torch.zeros((1, d_c)), torch.zeros((1, d_pe)))
        cache.fetch_active_latents(q_abs, q_pe, torch.zeros((1, d_c)), torch.zeros((1, d_pe)))
        assert cache._pending_prefetch is not None
        assert worker_entered.wait(timeout=5.0), "Background prefetch worker did not start!"
        return cache, worker_finished, worker_errors

    # 1. save_session() drains actively running prefetch cleanly
    c_save, fin_save, err_save = _make_cache_and_trigger_inflight("drain_save")
    save_dir = tmp_path / "saved_during_prefetch"
    try:
        c_save.save_session(save_dir)
        assert fin_save.is_set(), "save_session() returned before draining in-flight prefetch!"
        assert c_save._pending_prefetch is None
        assert err_save == []
    finally:
        c_save.close()

    with TorchHorizonMLACache.load_session(save_dir, device="cpu") as loaded:
        _, _, pos = loaded.fetch_active_latents(q_abs, q_pe, return_positions=True)
        assert needle_pos in set(pos.tolist())
        # Verify truncate() on a read-only resumed session leaves saved snapshot immutable!
        blk_orig = (save_dir / "layer_000.mla.blk").read_bytes()
        box_orig = (save_dir / "layer_000.mla.box").read_bytes()
        loaded.truncate(200)
        assert loaded.offset == 200
        tiers_ro = loaded.all_tier_positions()
        assert (tiers_ro["L0"] | tiers_ro["L1_hot"] | tiers_ro["L4"]) == set(range(200))
        assert (save_dir / "layer_000.mla.blk").read_bytes() == blk_orig
        assert (save_dir / "layer_000.mla.box").read_bytes() == box_orig

    # 2. truncate() (deep cold ftruncate + shallow hot truncate + full reset) drains cleanly
    c_trunc, fin_trunc, err_trunc = _make_cache_and_trigger_inflight("drain_trunc")
    try:
        c_trunc.truncate(260)  # deep rollback into L4 -> calls os.ftruncate on .blk and .box!
        assert fin_trunc.is_set(), "truncate() returned before draining in-flight prefetch!"
        assert c_trunc._pending_prefetch is None
        assert err_trunc == []
        assert c_trunc.offset == 260
        tiers = c_trunc.all_tier_positions()
        assert len(tiers["L0"] & tiers["L1_hot"]) == 0
        assert len(tiers["L0"] & tiers["L4"]) == 0
        assert len(tiers["L1_hot"] & tiers["L4"]) == 0
        assert (tiers["L0"] | tiers["L1_hot"] | tiers["L4"]) == set(range(260))

        # Shallow hot-only truncation and full truncation to 0
        c_trunc.truncate(250)
        assert c_trunc.offset == 250
        tiers_sh = c_trunc.all_tier_positions()
        assert (tiers_sh["L0"] | tiers_sh["L1_hot"] | tiers_sh["L4"]) == set(range(250))

        c_trunc.truncate(0)
        assert c_trunc.offset == 0
        assert c_trunc.n_cold == 0
        assert c_trunc.n_blocks == 0
    finally:
        c_trunc.close()

    # 3. close() drains actively running prefetch BEFORE closing fds (zero EBADF!)
    c_close, fin_close, err_close = _make_cache_and_trigger_inflight("drain_close")
    c_close.close()
    assert fin_close.is_set(), "close() closed fds before draining in-flight prefetch!"
    assert c_close._pending_prefetch is None
    assert err_close == []
    assert c_close._blk_fd == -1 and c_close._box_fd == -1




def test_torch_mla_prefetch_packed_int8_and_resume_forwarding(tmp_path: Path) -> None:
    """Regression for P0-3 (packed int8 CPU prefetch, zero worker pin_memory) & P1-4 (load_session re-stagger)."""
    d_c, d_pe = 32, 16
    sess_dir = tmp_path / "mla_reg_sess"
    sess = TorchHorizonMLASession(
        num_layers=4,
        kv_lora_rank=d_c,
        qk_rope_head_dim=d_pe,
        sink=4,
        hot_window=8,
        box_block_size=8,
        refresh_interval=8,
        async_prefetch=True,
        disk_dir=tmp_path / "mla_live",
        device="cpu",
        dtype=torch.float32,
    )
    try:
        g = torch.Generator().manual_seed(123)
        c_in = torch.randn((48, d_c), generator=g)
        pe_in = torch.randn((48, d_pe), generator=g)
        for lyr in sess.layers:
            lyr.update(c_in, pe_in)
        # Verify _prefetch_cold_cpu returns compact int8 + fp16 scales (NOT expanded float32/bf16!)
        q_abs = np.random.default_rng(7).standard_normal((2, d_c)).astype(np.float32)
        q_pe = np.random.default_rng(8).standard_normal((2, d_pe)).astype(np.float32)
        c_i8, pe_i8, cs, ps, pos, n_snap, st = sess[0]._prefetch_cold_cpu(q_abs, q_pe, sess[0].n_blocks, None)
        assert c_i8.dtype == torch.int8 and pe_i8.dtype == torch.int8
        assert cs.dtype == torch.float16 and ps.dtype == torch.float16
        assert pos.dtype == torch.int32 and not c_i8.is_pinned()
        assert n_snap == sess[0].n_blocks * 8 and st["async_prefetch"] == 1

        # Trigger live async decode + save mid-decode session
        qa_t = torch.randn((2, 1, d_c), generator=g)
        qp_t = torch.randn((2, 1, d_pe), generator=g)
        for lyr in sess.layers:
            lyr.fetch_active_latents(qa_t, qp_t, query_l4=True)
            lyr._dec_age = 0  # simulate v0.2.1 lock-step saved session
        sess.save_session(sess_dir)
    finally:
        sess.close()

    reloaded = TorchHorizonMLASession.load_session(sess_dir, device="cpu", dtype=torch.float32, refresh_interval=8)
    try:
        ages = [lyr._dec_age for lyr in reloaded.layers]
        assert len(set(ages)) > 1, f"Reloaded mid-decode MLA session stayed lock-step: {ages}"
    finally:
        reloaded.close()


def test_torch_mla_sbox_soundness_and_io_reduction(tmp_path: Path) -> None:
    """Verify Level-2 Super-Box (.mla.sbox) has ZERO upper-bound violations vs Level-1 .box
    and vs exact dequantized tokens, preserves needle recall & multi-query causality, and slashes NVMe I/O."""
    torch.manual_seed(2026)
    d_c, d_pe, H, B, S = 64, 16, 4, 8, 8
    sink, hot_window = 8, 16
    # 512 L1 blocks = 4,096 cold tokens + 24 sink/hot = 4,120 tokens -> 64 Super-Boxes!
    n_blks = 512
    T = sink + hot_window + n_blks * B
    needle_pos = sink + 211 * B + 7  # cross-block boundary!

    needle_c = F.normalize(torch.randn((d_c,)), dim=-1) * math.sqrt(d_c)
    needle_pe = F.normalize(torch.randn((d_pe,)), dim=-1) * math.sqrt(d_pe)
    c_all = torch.randn((T, d_c), dtype=torch.float32)
    pe_all = torch.randn((T, d_pe), dtype=torch.float32)
    c_all[needle_pos] = needle_c * 1.8
    pe_all[needle_pos] = needle_pe * 1.8

    q_abs = torch.randn((H, 1, d_c), dtype=torch.float32)
    q_pe = torch.randn((H, 1, d_pe), dtype=torch.float32)
    q_abs[0, 0] = needle_c
    q_pe[0, 0] = needle_pe

    with TorchHorizonMLACache(
        d_c, d_pe, sink=sink, hot_window=hot_window, device="cpu", dtype=torch.float32,
        disk_path=tmp_path / "flat_cache", box_block_size=B, box_top_blocks=8,
        k_per_query=4, top_tokens=32, max_l4_tokens=128, max_cand_blocks=16,
        sbox_size=0,
    ) as c_flat, TorchHorizonMLACache(
        d_c, d_pe, sink=sink, hot_window=hot_window, device="cpu", dtype=torch.float32,
        disk_path=tmp_path / "sbox_cache", box_block_size=B, box_top_blocks=8,
        k_per_query=4, top_tokens=32, max_l4_tokens=128, max_cand_blocks=16,
        sbox_size=S, sbox_top_superboxes=16,
    ) as c_sbox:
        c_flat.update(c_all, pe_all)
        c_sbox.update(c_all, pe_all)
        assert c_sbox.n_sboxes == n_blks // S
        assert c_sbox.sbox_disk_bytes() == (n_blks // S) * c_sbox._disk_box_bytes

        # 1. Mathematical soundness: UB_sbox(q, g) >= max_{b in g} UB_box(q, b) for ALL (q, g)!
        ub_l1 = c_sbox.compute_box_upper_bounds(q_abs[:, 0], q_pe[:, 0])
        ub_l2 = c_sbox.compute_sbox_upper_bounds(q_abs[:, 0], q_pe[:, 0])
        assert ub_l2.shape == (H, n_blks // S)
        ub_l1_grp_max = ub_l1.reshape(H, n_blks // S, S).max(axis=-1)
        assert np.all(ub_l2 + 1e-4 >= ub_l1_grp_max), (
            f"Super-Box UB violated L1 Box UB by {float((ub_l1_grp_max - ub_l2).max())}"
        )

        # 2. Needle recall + real NVMe box-index I/O reduction (> 2x on 512 blocks, > 7x on 610K!)
        _, _, pos_flat = c_flat.fetch_active_latents(q_abs, q_pe, return_positions=True)
        _, _, pos_sbox = c_sbox.fetch_active_latents(q_abs, q_pe, return_positions=True)
        assert needle_pos in set(pos_flat.tolist())
        assert needle_pos in set(pos_sbox.tolist())
        flat_io = int(c_flat.last_query_stats["nvme_box_bytes_read"])
        sbox_io = int(c_sbox.last_query_stats["nvme_box_bytes_read"])
        assert sbox_io < flat_io * 0.5, f"Expected >2x NVMe index I/O reduction: sbox={sbox_io} vs flat={flat_io}"

        # 3. Strict L_q > 1 causal isolation through 2-stage Super-Box retrieval (identical query-0 cold keys!)
        q2_a = torch.cat([q_abs, q_abs], dim=1)
        p2_a = torch.cat([q_pe, q_pe], dim=1)
        q2_b = torch.cat([q_abs, torch.randn_like(q_abs) * 5.0], dim=1)
        p2_b = torch.cat([q_pe, torch.randn_like(q_pe) * 5.0], dim=1)
        ka, pa, pos_a, mask_a = c_sbox.fetch_active_latents(
            q2_a, p2_a, torch.zeros((2, d_c)), torch.zeros((2, d_pe)), return_positions=True, return_mask=True
        )
        ya = torch_mla_absorbed_attention(q2_a, p2_a, ka, pa, scale=0.1, mask="causal")
        kb, pb, pos_b, mask_b = c_sbox.fetch_active_latents(
            q2_b, p2_b, torch.zeros((2, d_c)), torch.zeros((2, d_pe)), return_positions=True, return_mask=True
        )
        yb = torch_mla_absorbed_attention(q2_b, p2_b, kb, pb, scale=0.1, mask="causal")
        assert pos_a[mask_a[0]].tolist() == pos_b[mask_b[0]].tolist(), "Query-0 active keys changed when query-1 changed!"
        assert float((ya[:, :1] - yb[:, :1]).abs().max().item()) < 1e-5


def test_torch_mla_sbox_encrypted_persistence_delta_truncate_and_resident_modes(tmp_path: Path) -> None:
    """Verify encrypted + plaintext .mla.sbox across save, resume, delta appends, deep truncate,
    resident RAM/GPU index modes, and legacy v0.2/v0.3 session load without .mla.sbox."""
    import json

    torch.manual_seed(99)
    d_c, d_pe, H, B, S = 32, 16, 2, 8, 4
    sink, hot_window = 4, 8
    # Unaligned block count (35 blocks = 8 full superboxes + 3 trailing L1 boxes!) to exercise tail loading!
    T = sink + hot_window + 35 * B + 3
    key = bytes(range(32))
    c_all = torch.randn((T, d_c), dtype=torch.float32)
    pe_all = torch.randn((T, d_pe), dtype=torch.float32)
    needle_pos = sink + 14 * B + 2
    nc = F.normalize(torch.randn((d_c,)), dim=-1) * math.sqrt(d_c)
    npe = F.normalize(torch.randn((d_pe,)), dim=-1) * math.sqrt(d_pe)
    c_all[needle_pos] = nc * 2.0
    pe_all[needle_pos] = npe * 2.0
    qa = torch.stack([nc, torch.randn((d_c,))], dim=0).unsqueeze(1)
    qp = torch.stack([npe, torch.randn((d_pe,))], dim=0).unsqueeze(1)

    enc_dir = tmp_path / "enc_sbox_sess"
    with TorchHorizonMLACache(
        d_c, d_pe, sink=sink, hot_window=hot_window, device="cpu", dtype=torch.float32,
        disk_path=enc_dir / "layer_000", box_block_size=B, box_top_blocks=6,
        k_per_query=4, top_tokens=16, max_l4_tokens=64, max_cand_blocks=12,
        sbox_size=S, sbox_top_superboxes=4, encrypt_l4=True, encryption_key=key,
        unlink_on_close=False,
    ) as c:
        c.update(c_all, pe_all)
        assert c.n_blocks == 35 and c.n_sboxes == 8
        c.save_session(enc_dir)
        assert (enc_dir / "layer_000.mla.sbox").exists()

    # Resume in `box_index_mode="ram"` -> honest host_bytes() + 0 NVMe index reads on 2nd query + delta append crossing S!
    with TorchHorizonMLACache.load_session(
        enc_dir, device="cpu", encryption_key=key, box_index_mode="ram", sbox_top_superboxes=4
    ) as r_ram:
        assert r_ram.n_sboxes == 8 and r_ram.box_index_mode == "ram"
        _, _, pos1 = r_ram.fetch_active_latents(qa, qp, return_positions=True)
        assert needle_pos in set(pos1.tolist())
        assert r_ram.resident_index_bytes() == 8 * r_ram._box_bytes
        assert r_ram.host_bytes() >= r_ram.resident_index_bytes()

        # Second query hits warm RAM super-box index (reads ONLY Stage-1b surviving L1 .box spans, 0 .sbox NVMe!)
        r_ram._dec_c = None
        _, _, pos2 = r_ram.fetch_active_latents(qa, qp, return_positions=True)
        assert needle_pos in set(pos2.tolist())

        # Append 48 more tokens (6 more L1 blocks -> crosses trailing 3 + 6 = 9 -> 2 new delta super-boxes!)
        extra_c = torch.randn((48, d_c), dtype=torch.float32)
        extra_pe = torch.randn((48, d_pe), dtype=torch.float32)
        r_ram.update(extra_c, extra_pe)
        assert r_ram.n_blocks == 41 and r_ram.n_sboxes == 10

        # Deep truncate back across super-box boundary + re-append + verify encrypted anti-rollback still passes!
        r_ram.truncate(sink + hot_window + 22 * B)
        assert r_ram.n_blocks == 22 and r_ram.n_sboxes == 5
        r_ram.update(torch.randn((64, d_c)), torch.randn((64, d_pe)))
        assert r_ram.n_blocks == 30 and r_ram.n_sboxes == 7
        r_ram._dec_c = None
        _, _, pos3 = r_ram.fetch_active_latents(qa, qp, return_positions=True)
        assert needle_pos in set(pos3.tolist())

        # Re-save delta-modified encrypted session to a fresh directory and reload!
        resaved = tmp_path / "enc_sbox_resaved"
        r_ram.save_session(resaved, encryption_key=key)

    with TorchHorizonMLACache.load_session(resaved, device="cpu", encryption_key=key, box_index_mode="gpu") as r_gpu:
        assert r_gpu.n_blocks == 30 and r_gpu.n_sboxes == 7
        r_gpu._dec_c = None
        _, _, pos4 = r_gpu.fetch_active_latents(qa, qp, return_positions=True)
        assert needle_pos in set(pos4.tolist())
        assert r_gpu.resident_index_bytes() > 0
        assert r_gpu.gpu_kv_bytes() >= r_gpu.hot_kv_bytes() + r_gpu.resident_index_bytes()

    # Tamper with encrypted .mla.sbox -> MUST fail closed with L4IntegrityError!
    from horizonkv.crypto import L4IntegrityError

    sbox_path = enc_dir / "layer_000.mla.sbox"
    orig_bytes = bytearray(sbox_path.read_bytes())
    orig_bytes[10] ^= 0xFF
    sbox_path.write_bytes(bytes(orig_bytes))
    with TorchHorizonMLACache.load_session(enc_dir, device="cpu", encryption_key=key, sbox_top_superboxes=4) as r_bad:
        with pytest.raises(L4IntegrityError):
            r_bad.fetch_active_latents(qa, qp, return_positions=True)

    # Legacy v0.2/v0.3 compatibility: plaintext session without `sbox_file` in session_meta.json loads cleanly!
    legacy_dir = tmp_path / "legacy_plain"
    with TorchHorizonMLACache(
        d_c, d_pe, sink=sink, hot_window=hot_window, device="cpu", dtype=torch.float32,
        disk_path=legacy_dir / "layer_000", box_block_size=B, sbox_size=0, unlink_on_close=False,
    ) as c_leg:
        c_leg.update(c_all, pe_all)
        c_leg.save_session(legacy_dir)
    meta_p = legacy_dir / "session_meta.json"
    env = json.loads(meta_p.read_text())
    env["layer"].pop("sbox_file", None)
    env["layer"].pop("sbox_size", None)
    env["layer"].pop("n_sboxes", None)
    meta_p.write_text(json.dumps(env, indent=2))
    with TorchHorizonMLACache.load_session(legacy_dir, device="cpu") as r_leg:
        assert r_leg.sbox_size == 0 and r_leg.n_sboxes == 0
        _, _, pos_leg = r_leg.fetch_active_latents(qa, qp, return_positions=True)
        assert needle_pos in set(pos_leg.tolist())


# ---------------------------------------------------------------------------
# 9. Adaptive Host-RAM / NVMe Tiering, O_DIRECT Wiring, Multi-Token QBox
#    Super-Box Stage-1a, and Apple Silicon MPS Parity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("encrypt_l4", [False, True])
def test_ram_first_lazy_spill_to_nvme_parity(tmp_path: Path, encrypt_l4: bool) -> None:
    """Starts in RAM tier (`disk_bytes() == 0`, `host_bytes() > 0`), grows past `host_ram_budget_mib`,
    automatically spills to NVMe (`disk_bytes() > 0`, `is_disk == True`), and preserves exact cold
    retrieval parity before & after spill and across `save_session` / `load_session` (plaintext & encrypted)."""
    torch.manual_seed(2026)
    d_c, d_pe, H, B, S = 64, 16, 4, 16, 4
    sink, hot_window = 8, 16
    tok_bytes = d_c + d_pe + 8  # 88 B/tok
    key = bytes(range(10, 42)) if encrypt_l4 else None

    # Validate bad tier_policy / negative host_ram_budget_mib / invalid box_index_mode fail fast
    with pytest.raises(ValueError, match="tier_policy"):
        TorchHorizonMLACache(d_c, d_pe, tier_policy="invalid_tier")
    with pytest.raises(ValueError, match="host_ram_budget_mib"):
        TorchHorizonMLACache(d_c, d_pe, tier_policy="ram_first", host_ram_budget_mib=-1.0)
    with pytest.raises(ValueError, match="box_index_mode"):
        TorchHorizonMLACache(d_c, d_pe, box_index_mode="invalid_mode")

    # Budget fits ~200 cold tokens (~17.6 KiB), smaller than 1024 cold tokens (~90 KiB)
    budget_bytes = 220 * tok_bytes
    budget_mib = budget_bytes / (1024.0 * 1024.0)

    # Plant 2 needles: needle 0 in the initial RAM-resident batch, needle 1 in the post-spill batch
    T1 = sink + hot_window + 192  # 192 cold tokens -> fits in RAM budget!
    T2 = 832                      # +832 -> 1024 cold tokens (64 B=16 blocks, 16 sboxes) -> spills to NVMe!
    T_tot = T1 + T2
    needle0_pos = sink + 5 * B + 7
    needle1_pos = sink + 40 * B + 15  # block boundary -> +1..+4 crosses into block 41!

    nc = F.normalize(torch.randn((2, d_c)), dim=-1) * math.sqrt(d_c)
    np_ = F.normalize(torch.randn((2, d_pe)), dim=-1) * math.sqrt(d_pe)
    c_all = torch.randn((T_tot, d_c), dtype=torch.float32)
    pe_all = torch.randn((T_tot, d_pe), dtype=torch.float32)
    c_all[needle0_pos] = nc[0] * 1.8
    pe_all[needle0_pos] = np_[0] * 1.8
    c_all[needle1_pos] = nc[1] * 1.8
    pe_all[needle1_pos] = np_[1] * 1.8

    def _make_q(ni: int) -> tuple[torch.Tensor, torch.Tensor]:
        qa = F.normalize(torch.randn((H, 1, d_c)), dim=-1) * math.sqrt(d_c)
        qp = F.normalize(torch.randn((H, 1, d_pe)), dim=-1) * math.sqrt(d_pe)
        qa[0, 0] = nc[ni]
        qp[0, 0] = np_[ni]
        return qa, qp

    qa0, qp0 = _make_q(0)
    qa1, qp1 = _make_q(1)
    attn_scale = 4.0 / math.sqrt(float(d_c + d_pe))

    spill_stem = tmp_path / f"lazy_spill_{int(encrypt_l4)}"
    save_ram_dir = tmp_path / f"saved_while_ram_{int(encrypt_l4)}"
    save_nvme_dir = tmp_path / f"saved_after_spill_{int(encrypt_l4)}"

    cache = TorchHorizonMLACache(
        d_c,
        d_pe,
        sink=sink,
        hot_window=hot_window,
        device="cpu",
        dtype=torch.float32,
        disk_path=spill_stem,
        box_block_size=B,
        box_top_blocks=12,
        k_per_query=6,
        top_tokens=32,
        max_l4_tokens=128,
        max_cand_blocks=24,
        refresh_interval=1,
        sbox_size=S,
        sbox_top_superboxes=6,
        box_index_mode="auto",
        tier_policy="ram_first",
        host_ram_budget_mib=budget_mib,
        unlink_on_close=True,
        encrypt_l4=encrypt_l4,
        encryption_key=key,
    )
    try:
        # Phase 1: within Host RAM budget -> strictly RAM tier, zero disk files created!
        cache.update(c_all[:T1], pe_all[:T1])
        assert not cache.is_disk
        assert cache.disk_bytes() == 0
        assert cache.host_bytes() == 192 * tok_bytes
        assert cache.stats()["tier_policy"] == "ram_first"
        assert cache.stats()["active_tier"] == "ram"
        assert not Path(f"{spill_stem}.mla.blk").exists()

        kc_ram, kpe_ram, pos_ram = cache.fetch_active_latents(qa0, qp0, return_positions=True)
        assert set(range(needle0_pos - 1, needle0_pos + 5)).issubset(set(pos_ram.tolist()))
        out_ram = torch_mla_absorbed_attention(qa0, qp0, kc_ram, kpe_ram, scale=attn_scale)
        cos_ram = float(F.cosine_similarity(out_ram[0, 0].unsqueeze(0), nc[0].unsqueeze(0)).item())
        assert cos_ram > 0.99

        # Saving while still in RAM tier materializes valid persistent NVMe files!
        cache.save_session(save_ram_dir)
        assert (save_ram_dir / "session_meta.json").exists()
        assert (save_ram_dir / "layer_000.mla.blk").exists()

        # Phase 2: grow past host_ram_budget_mib -> automatic lazy spill to NVMe!
        cache.update(c_all[T1:], pe_all[T1:])
        assert cache.is_disk
        assert cache.disk_bytes() > 0
        assert cache.n_cold == 1024
        assert cache.n_blocks == 64
        assert cache.n_sboxes == 16
        assert cache._ram_cap == 0 and cache._ram_c is None
        assert Path(f"{spill_stem}.mla.blk").exists()
        assert cache.stats()["active_tier"] in ("nvme_ram_index", "nvme_disk")

        # Verify exact parity for BOTH pre-spill needle 0 and post-spill cross-block needle 1!
        kc_n0, kpe_n0, pos_n0 = cache.fetch_active_latents(qa0, qp0, return_positions=True)
        assert set(range(needle0_pos - 1, needle0_pos + 5)).issubset(set(pos_n0.tolist()))
        out_n0 = torch_mla_absorbed_attention(qa0, qp0, kc_n0, kpe_n0, scale=attn_scale)
        assert float(F.cosine_similarity(out_n0[0, 0].unsqueeze(0), nc[0].unsqueeze(0)).item()) > 0.99

        kc_n1, kpe_n1, pos_n1 = cache.fetch_active_latents(qa1, qp1, return_positions=True)
        assert set(range(needle1_pos - 1, needle1_pos + 5)).issubset(set(pos_n1.tolist()))
        out_n1 = torch_mla_absorbed_attention(qa1, qp1, kc_n1, kpe_n1, scale=attn_scale)
        assert float(F.cosine_similarity(out_n1[0, 0].unsqueeze(0), nc[1].unsqueeze(0)).item()) > 0.99

        # Tier disjointness intact across spill boundary
        tiers = cache.all_tier_positions()
        assert (tiers["L0"] | tiers["L1_hot"] | tiers["L4"]) == set(range(T_tot))
        assert len(tiers["L0"] & tiers["L4"]) == 0 and len(tiers["L1_hot"] & tiers["L4"]) == 0

        # Save post-spill session to dedicated directory
        cache.save_session(save_nvme_dir)
    finally:
        cache.close()

    # unlink_on_close=True MUST clean up the temporary spill files cleanly!
    assert not Path(f"{spill_stem}.mla.blk").exists()
    assert not Path(f"{spill_stem}.mla.box").exists()
    assert not Path(f"{spill_stem}.mla.sbox").exists()

    # Reload both saved sessions (pre-spill & post-spill) and verify exact retrieval!
    with TorchHorizonMLACache.load_session(save_ram_dir, device="cpu", encryption_key=key) as r_pre:
        assert r_pre.offset == T1 and r_pre.n_cold == 192
        _, _, p_pre = r_pre.fetch_active_latents(qa0, qp0, return_positions=True)
        assert needle0_pos in set(p_pre.tolist())

    with TorchHorizonMLACache.load_session(save_nvme_dir, device="cpu", encryption_key=key) as r_post:
        assert r_post.offset == T_tot and r_post.n_cold == 1024
        _, _, p0 = r_post.fetch_active_latents(qa0, qp0, return_positions=True)
        _, _, p1 = r_post.fetch_active_latents(qa1, qp1, return_positions=True)
        assert set(range(needle0_pos - 1, needle0_pos + 5)).issubset(set(p0.tolist()))
        assert set(range(needle1_pos - 1, needle1_pos + 5)).issubset(set(p1.tolist()))


def test_load_session_three_tier_auto_resolution(tmp_path: Path) -> None:
    """Save a 2-layer NVMe session and reload under three budgets:
      (a) big budget    -> hydrates to 'ram' (disk_bytes == 0, host_bytes > 0, 100% retrieval match)
      (b) medium budget -> 'nvme_ram_index' (box_index_mode == 'ram', honest host_bytes == resident_index_bytes)
      (c) tier_policy='nvme' / 0 budget -> 'nvme_disk' (host_bytes == 0)
    """
    torch.manual_seed(777)
    n_layers, d_c, d_pe, H, B, S = 2, 64, 16, 4, 16, 8
    sink, hot_window = 16, 32
    n_blocks = 128  # 2048 cold tokens per layer -> 16 sboxes per layer
    T = sink + hot_window + n_blocks * B
    needle_pos = sink + 73 * B + 15  # block boundary

    nc = F.normalize(torch.randn((n_layers, d_c)), dim=-1) * math.sqrt(d_c)
    np_ = F.normalize(torch.randn((n_layers, d_pe)), dim=-1) * math.sqrt(d_pe)
    sdir = tmp_path / "three_tier_sess"
    key = bytes(range(100, 132))

    with TorchHorizonMLASession(
        num_layers=n_layers,
        kv_lora_rank=d_c,
        qk_rope_head_dim=d_pe,
        sink=sink,
        hot_window=hot_window,
        device="cpu",
        dtype=torch.float32,
        disk_dir=sdir,
        box_block_size=B,
        box_top_blocks=12,
        k_per_query=6,
        top_tokens=32,
        max_l4_tokens=128,
        max_cand_blocks=24,
        refresh_interval=1,
        sbox_size=S,
        sbox_top_superboxes=6,
        unlink_on_close=False,
        encrypt_l4=True,
        encryption_key=key,
    ) as sess:
        for li in range(n_layers):
            c_all = torch.randn((T, d_c), dtype=torch.float32)
            pe_all = torch.randn((T, d_pe), dtype=torch.float32)
            c_all[needle_pos] = nc[li] * 1.8
            pe_all[needle_pos] = np_[li] * 1.8
            sess[li].update(c_all, pe_all)
        sess.save_session(sdir)
        tok_bytes = sess[0]._tok_bytes
        box_bytes = sess[0]._box_bytes

    total_cold_bytes_all = n_layers * (n_blocks * B) * tok_bytes
    total_box_bytes_all = n_layers * n_blocks * box_bytes
    total_sbox_bytes_all = n_layers * (n_blocks // S) * box_bytes
    assert total_sbox_bytes_all < total_cold_bytes_all

    q_abs = [torch.stack([nc[li], *(torch.randn((H - 1, d_c)))], dim=0).unsqueeze(1) for li in range(n_layers)]
    q_pe = [torch.stack([np_[li], *(torch.randn((H - 1, d_pe)))], dim=0).unsqueeze(1) for li in range(n_layers)]
    attn_scale = 4.0 / math.sqrt(float(d_c + d_pe))

    # (a) Big budget -> hydrates entire cold archive + box/sbox indexes into Host RAM with DC-Box pruning!
    big_mib = ((total_cold_bytes_all + total_box_bytes_all + total_sbox_bytes_all) * 2.0) / (1024.0 * 1024.0)
    with TorchHorizonMLASession.load_session(
        sdir,
        device="cpu",
        tier_policy="auto",
        host_ram_budget_mib=big_mib,
        encryption_key=key,
    ) as r_ram:
        assert r_ram.active_tier == "ram"
        assert r_ram.stats()["active_tier"] == "ram"
        assert r_ram.stats()["tier_policy"] == "auto"
        assert r_ram.disk_bytes() == 0
        assert r_ram.host_bytes() == total_cold_bytes_all + total_box_bytes_all + total_sbox_bytes_all
        assert r_ram.resident_index_bytes() == total_box_bytes_all + total_sbox_bytes_all
        assert all(not lyr.is_disk for lyr in r_ram)
        ram_outs = []
        for li in range(n_layers):
            kc, kpe, kpos = r_ram[li].fetch_active_latents(q_abs[li], q_pe[li], return_positions=True)
            assert set(range(needle_pos - 1, needle_pos + 5)).issubset(set(kpos.tolist()))
            ram_outs.append(torch_mla_absorbed_attention(q_abs[li], q_pe[li], kc, kpe, scale=attn_scale))
            assert r_ram[li].last_query_stats["nvme_box_bytes_read"] == 0
            assert r_ram[li].last_query_stats["nvme_blk_bytes_read"] == 0
            assert r_ram[li].last_query_stats["prune_ratio"] > 0.5

        # Also verify post-hydration overflow spill works without mutating the saved snapshot!
        blk0_before = (sdir / "layer_000.mla.blk").read_bytes()
        r_ram[0].update(torch.randn((n_blocks * B * 2, d_c)), torch.randn((n_blocks * B * 2, d_pe)))
        assert r_ram[0].is_disk
        assert (sdir / "layer_000.mla.blk").read_bytes() == blk0_before

    # (b) Medium budget (fits .mla.sbox index, NOT full cold blocks) -> 'nvme_ram_index'!
    med_mib = ((total_sbox_bytes_all + total_cold_bytes_all) * 0.5) / (1024.0 * 1024.0)
    # Keep strictly >= total_sbox_bytes_all and < total_cold_bytes_all
    med_mib = max(
        (total_sbox_bytes_all * 2.0) / (1024.0 * 1024.0),
        min(med_mib, (total_cold_bytes_all * 0.5) / (1024.0 * 1024.0)),
    )
    with TorchHorizonMLASession.load_session(
        sdir,
        device="cpu",
        tier_policy="auto",
        host_ram_budget_mib=med_mib,
        box_index_mode="auto",
        encryption_key=key,
    ) as r_idx:
        assert r_idx.active_tier == "nvme_ram_index"
        assert r_idx.stats()["active_tier"] == "nvme_ram_index"
        assert all(lyr.is_disk and lyr.box_index_mode == "ram" for lyr in r_idx)
        assert r_idx.disk_bytes() > 0
        for li in range(n_layers):
            kc, kpe, kpos = r_idx[li].fetch_active_latents(q_abs[li], q_pe[li], return_positions=True)
            assert set(range(needle_pos - 1, needle_pos + 5)).issubset(set(kpos.tolist()))
            out_idx = torch_mla_absorbed_attention(q_abs[li], q_pe[li], kc, kpe, scale=attn_scale)
            assert float(F.cosine_similarity(out_idx[0, 0].unsqueeze(0), ram_outs[li][0, 0].unsqueeze(0)).item()) > 0.999
        assert r_idx.resident_index_bytes() == total_sbox_bytes_all
        assert r_idx.host_bytes() == r_idx.resident_index_bytes()

    # (c) tier_policy='nvme' AND tier_policy='auto' with 0 budget -> 'nvme_disk' with 0 B Host RAM!
    for pol, bud in (("nvme", big_mib), ("auto", 0.0), ("auto", None)):
        with TorchHorizonMLASession.load_session(
            sdir,
            device="cpu",
            tier_policy=pol,
            host_ram_budget_mib=bud,
            box_index_mode="auto",
            encryption_key=key,
        ) as r_disk:
            assert r_disk.active_tier == "nvme_disk"
            assert r_disk.stats()["active_tier"] == "nvme_disk"
            assert all(lyr.is_disk and lyr.box_index_mode == "disk" for lyr in r_disk)
            assert r_disk.host_bytes() == 0
            for li in range(n_layers):
                _, _, kpos = r_disk[li].fetch_active_latents(q_abs[li], q_pe[li], return_positions=True)
                assert needle_pos in set(kpos.tolist())
            assert r_disk.host_bytes() == 0


def test_multitoken_sbox_chunk_recalls_non_strided_needle(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify S=64 multi-token `query_cold` / `fetch_active_latents` with `sbox_size=8` routes
    through `horizonkv.qbox.select_candidate_mla_sboxes_chunk` and recalls a needle targeted ONLY
    by non-strided query token `t=23` while preserving strict per-query causal isolation."""
    import horizonkv.qbox as qbox_mod

    torch.manual_seed(2323)
    d_c, d_pe, H, B, S_sb = 64, 16, 4, 8, 8
    sink, hot_window = 8, 16
    n_blks = 512  # 64 Super-Boxes (4,096 cold tokens)
    T = sink + hot_window + n_blks * B
    needle_pos = sink + 317 * B + 5
    target_t = 23  # non-strided offset (not divisible by 8, 16, or 32!)
    S_q = 64

    nc = F.normalize(torch.randn((d_c,)), dim=-1) * math.sqrt(d_c)
    np_ = F.normalize(torch.randn((d_pe,)), dim=-1) * math.sqrt(d_pe)
    c_all = torch.randn((T, d_c), dtype=torch.float32)
    pe_all = torch.randn((T, d_pe), dtype=torch.float32)
    c_all[needle_pos] = nc * 1.8
    pe_all[needle_pos] = np_ * 1.8

    # Spy on select_candidate_mla_sboxes_chunk to prove it is actively invoked on S > 1
    orig_selector = qbox_mod.select_candidate_mla_sboxes_chunk
    selector_calls: list[tuple[tuple[int, ...], int]] = []

    def _spy_selector(q_nope_abs_np, q_pe_np, c_sboxes, pe_sboxes, **kwargs):
        selector_calls.append((tuple(q_nope_abs_np.shape), c_sboxes.n_sboxes))
        return orig_selector(q_nope_abs_np, q_pe_np, c_sboxes, pe_sboxes, **kwargs)

    monkeypatch.setattr(qbox_mod, "select_candidate_mla_sboxes_chunk", _spy_selector)

    with TorchHorizonMLACache(
        d_c,
        d_pe,
        sink=sink,
        hot_window=hot_window,
        device="cpu",
        dtype=torch.float32,
        disk_path=tmp_path / "qbox_s64",
        box_block_size=B,
        box_top_blocks=8,
        k_per_query=4,
        top_tokens=16,
        max_l4_tokens=64,
        max_cand_blocks=16,
        refresh_interval=1,
        sbox_size=S_sb,
        sbox_top_superboxes=16,
    ) as cache:
        cache.update(c_all, pe_all)
        assert cache.n_sboxes == 64

        q_abs = F.normalize(torch.randn((H, S_q, d_c)), dim=-1) * math.sqrt(d_c)
        q_pe = F.normalize(torch.randn((H, S_q, d_pe)), dim=-1) * math.sqrt(d_pe)
        q_abs[0, target_t] = nc
        q_pe[0, target_t] = np_

        # 1. Direct query_cold with S=64 chunk
        c_sel, pe_sel, pos_sel, q_mask = cache.query_cold(
            q_abs, q_pe, return_positions=True, return_query_mask=True
        )
        assert len(selector_calls) >= 1
        assert selector_calls[-1] == ((H, S_q, d_c), 64)
        pos_for_t23 = set(pos_sel[q_mask[target_t]].tolist())
        assert set(range(needle_pos - 1, needle_pos + 5)).issubset(pos_for_t23), (
            f"Needle at {needle_pos} (or [-1..+4] span) missed for non-strided query token t={target_t}!"
        )

        # 2. Full fetch_active_latents + absorbed attention output locks onto needle at t=23
        K_c, K_pe, K_pos, active_mask = cache.fetch_active_latents(
            q_abs,
            q_pe,
            torch.zeros((S_q, d_c)),
            torch.zeros((S_q, d_pe)),
            return_positions=True,
            return_mask=True,
        )
        assert needle_pos in set(K_pos[active_mask[target_t]].tolist())
        attn_scale = 4.0 / math.sqrt(float(d_c + d_pe))
        out = torch_mla_absorbed_attention(q_abs, q_pe, K_c, K_pe, scale=attn_scale, mask="causal")
        cos_t23 = float(F.cosine_similarity(out[0, target_t].unsqueeze(0), nc.unsqueeze(0)).item())
        assert cos_t23 > 0.99, f"Expected t=23 head-0 attention to lock onto needle, got cosine={cos_t23}"

        # 3. Verify strict causal isolation: mutating future token t=40 leaves t=23 active keys identical!
        q_abs_mut = q_abs.clone()
        q_pe_mut = q_pe.clone()
        q_abs_mut[:, 40:] = torch.randn_like(q_abs_mut[:, 40:]) * 5.0
        q_pe_mut[:, 40:] = torch.randn_like(q_pe_mut[:, 40:]) * 5.0
        _, _, K_pos_mut, active_mask_mut = cache.fetch_active_latents(
            q_abs_mut,
            q_pe_mut,
            torch.zeros((S_q, d_c)),
            torch.zeros((S_q, d_pe)),
            return_positions=True,
            return_mask=True,
        )
        assert K_pos[active_mask[target_t]].tolist() == K_pos_mut[active_mask_mut[target_t]].tolist()


@pytest.mark.parametrize("use_o_direct", ["auto", True, False])
def test_use_o_direct_auto_graceful_roundtrip(
    tmp_path: Path, use_o_direct: bool | str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify `use_o_direct='auto'`, `True`, and `False` roundtrip cleanly across prefill, query,
    truncate, save_session, and load_session on macOS and Linux (graceful fallback when unsupported,
    plus simulated Linux DirectIOFile dispatch covering `_dio_by_fd` read/write/truncate/export/close)."""
    with pytest.raises(ValueError, match="use_o_direct"):
        TorchHorizonMLACache(32, 16, use_o_direct="invalid")

    torch.manual_seed(909)
    d_c, d_pe, H, B, S = 64, 16, 4, 16, 4
    sink, hot_window = 8, 16
    T = sink + hot_window + 32 * B + 5  # unaligned tail + full sboxes
    needle_pos = sink + 19 * B + 7
    nc = F.normalize(torch.randn((d_c,)), dim=-1) * math.sqrt(d_c)
    np_ = F.normalize(torch.randn((d_pe,)), dim=-1) * math.sqrt(d_pe)
    c_all = torch.randn((T, d_c), dtype=torch.float32)
    pe_all = torch.randn((T, d_pe), dtype=torch.float32)
    c_all[needle_pos] = nc * 1.8
    pe_all[needle_pos] = np_ * 1.8

    qa = torch.stack([nc, *(torch.randn((H - 1, d_c)))], dim=0).unsqueeze(1)
    qp = torch.stack([np_, *(torch.randn((H - 1, d_pe)))], dim=0).unsqueeze(1)

    sdir = tmp_path / f"odirect_{use_o_direct}"
    with TorchHorizonMLASession(
        num_layers=2,
        kv_lora_rank=d_c,
        qk_rope_head_dim=d_pe,
        sink=sink,
        hot_window=hot_window,
        device="cpu",
        dtype=torch.float32,
        disk_dir=sdir,
        box_block_size=B,
        sbox_size=S,
        sbox_top_superboxes=4,
        refresh_interval=1,
        use_o_direct=use_o_direct,
        unlink_on_close=False,
    ) as sess:
        assert sess.use_o_direct == use_o_direct
        for lyr in sess:
            lyr.update(c_all, pe_all)
        for lyr in sess:
            _, _, pos = lyr.fetch_active_latents(qa, qp, return_positions=True)
            assert set(range(needle_pos - 1, needle_pos + 5)).issubset(set(pos.tolist()))
        # Truncate and re-append to exercise _fd_ftruncate under DirectIO / fallback
        sess.truncate(sink + hot_window + 24 * B)
        for lyr in sess:
            lyr.update(torch.randn((64, d_c)), torch.randn((64, d_pe)))
        sess.save_session(sdir)

    with TorchHorizonMLASession.load_session(sdir, device="cpu", use_o_direct=use_o_direct) as resumed:
        assert resumed.use_o_direct == use_o_direct
        assert resumed.offset == sink + hot_window + 24 * B + 64
        for lyr in resumed:
            _, _, pos = lyr.fetch_active_latents(qa, qp, return_positions=True)
            assert set(range(needle_pos - 1, needle_pos + 5)).issubset(set(pos.tolist()))

    # Exercise DirectIOFile `_dio_by_fd` wrapper path directly (even on macOS) when POSIX pread exists
    import os
    if use_o_direct is True and hasattr(os, "pread") and hasattr(os, "pwrite"):
        import horizonkv.direct_io as dio_mod
        import horizonkv.torch_mla as tmla_mod

        monkeypatch.setattr(tmla_mod, "_IS_LINUX", True)
        monkeypatch.setattr(dio_mod, "supports_o_direct", lambda _d: True)
        dio_dir = tmp_path / "odirect_sim_linux"
        dio_copy_dir = tmp_path / "odirect_sim_linux_copy"
        with TorchHorizonMLACache(
            d_c,
            d_pe,
            sink=sink,
            hot_window=hot_window,
            device="cpu",
            dtype=torch.float32,
            disk_path=dio_dir / "layer_000",
            box_block_size=B,
            sbox_size=S,
            sbox_top_superboxes=4,
            refresh_interval=1,
            use_o_direct="auto",
            unlink_on_close=False,
        ) as c_dio:
            assert len(c_dio._dio_by_fd) == 3  # .blk, .box, .sbox wrapped in DirectIOFile
            c_dio.update(c_all, pe_all)
            _, _, pos_d = c_dio.fetch_active_latents(qa, qp, return_positions=True)
            assert set(range(needle_pos - 1, needle_pos + 5)).issubset(set(pos_d.tolist()))
            c_dio.truncate(sink + hot_window + 24 * B)
            c_dio.update(torch.randn((64, d_c)), torch.randn((64, d_pe)))
            c_dio.save_session(dio_dir)
            # Also exercise delta append + non-inplace copy from DirectIOFile FDs!
            c_dio.update(torch.randn((64, d_c)), torch.randn((64, d_pe)))
            c_dio.save_session(dio_copy_dir)
        assert len(c_dio._dio_by_fd) == 0
        with TorchHorizonMLACache.load_session(dio_copy_dir, device="cpu", use_o_direct=True) as r_dio:
            assert len(r_dio._dio_by_fd) == 3
            _, _, pos_rd = r_dio.fetch_active_latents(qa, qp, return_positions=True)
            assert set(range(needle_pos - 1, needle_pos + 5)).issubset(set(pos_rd.tolist()))


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="Apple Silicon MPS backend not available")
def test_mps_device_parity_and_cold_resume(tmp_path: Path) -> None:
    """Verify `TorchHorizonMLASession` + `sbox_size=8` on Apple Silicon `mps` matches CPU reference
    across prefill, cold query, absorbed attention, save_session, and cold resume (including gpu index)."""
    torch.manual_seed(2026)
    n_layers, d_c, d_pe, H, B, S = 2, 64, 16, 4, 8, 8
    sink, hot_window = 8, 16
    n_blks = 128  # 16 super-boxes per layer
    T = sink + hot_window + n_blks * B
    needle_pos = sink + 67 * B + 7  # cross-block boundary!

    nc = F.normalize(torch.randn((n_layers, d_c)), dim=-1) * math.sqrt(d_c)
    np_ = F.normalize(torch.randn((n_layers, d_pe)), dim=-1) * math.sqrt(d_pe)
    c_data = [torch.randn((T, d_c), dtype=torch.float32) for _ in range(n_layers)]
    pe_data = [torch.randn((T, d_pe), dtype=torch.float32) for _ in range(n_layers)]
    for li in range(n_layers):
        c_data[li][needle_pos] = nc[li] * 1.8
        pe_data[li][needle_pos] = np_[li] * 1.8

    q_abs_cpu = [torch.stack([nc[li], *(torch.randn((H - 1, d_c)))], dim=0).unsqueeze(1) for li in range(n_layers)]
    q_pe_cpu = [torch.stack([np_[li], *(torch.randn((H - 1, d_pe)))], dim=0).unsqueeze(1) for li in range(n_layers)]
    attn_scale = 4.0 / math.sqrt(float(d_c + d_pe))

    cpu_dir = tmp_path / "mps_ref_cpu"
    mps_dir = tmp_path / "mps_session"

    common_kw = dict(
        num_layers=n_layers,
        kv_lora_rank=d_c,
        qk_rope_head_dim=d_pe,
        sink=sink,
        hot_window=hot_window,
        dtype=torch.float32,
        box_block_size=B,
        box_top_blocks=8,
        k_per_query=4,
        top_tokens=32,
        max_l4_tokens=128,
        max_cand_blocks=16,
        refresh_interval=1,
        sbox_size=S,
        sbox_top_superboxes=6,
        unlink_on_close=False,
    )

    cpu_outs: list[torch.Tensor] = []
    cpu_pos_sets: list[set[int]] = []
    with TorchHorizonMLASession(device="cpu", disk_dir=cpu_dir, **common_kw) as s_cpu:
        for li in range(n_layers):
            s_cpu[li].update(c_data[li], pe_data[li])
            kc, kpe, kpos = s_cpu[li].fetch_active_latents(q_abs_cpu[li], q_pe_cpu[li], return_positions=True)
            cpu_pos_sets.append(set(kpos.tolist()))
            cpu_outs.append(torch_mla_absorbed_attention(q_abs_cpu[li], q_pe_cpu[li], kc, kpe, scale=attn_scale))

    with TorchHorizonMLASession(device="mps", disk_dir=mps_dir, **common_kw) as s_mps:
        for li in range(n_layers):
            s_mps[li].update(c_data[li].to("mps"), pe_data[li].to("mps"))
            assert s_mps[li].n_sboxes == n_blks // S
            kc, kpe, kpos = s_mps[li].fetch_active_latents(
                q_abs_cpu[li].to("mps"), q_pe_cpu[li].to("mps"), return_positions=True
            )
            assert kc.device.type == "mps" and kpe.device.type == "mps"
            mps_pos_set = set(kpos.cpu().tolist())
            assert set(range(needle_pos - 1, needle_pos + 5)).issubset(mps_pos_set)
            assert mps_pos_set == cpu_pos_sets[li]
            out_mps = torch_mla_absorbed_attention(
                q_abs_cpu[li].to("mps"), q_pe_cpu[li].to("mps"), kc, kpe, scale=attn_scale
            ).cpu()
            max_diff = float((out_mps - cpu_outs[li]).abs().max().item())
            assert max_diff < 1e-3, f"MPS vs CPU attention parity error on layer {li}: {max_diff}"
        s_mps.save_session(mps_dir)

    # Cold-resume on MPS (both default disk index and MPS-resident gpu index!)
    for idx_mode in ("disk", "gpu"):
        with TorchHorizonMLASession.load_session(
            mps_dir, device="mps", dtype=torch.float32, box_index_mode=idx_mode, sbox_top_superboxes=6
        ) as r_mps:
            for li in range(n_layers):
                r_mps[li]._dec_c = None
                kc, kpe, kpos = r_mps[li].fetch_active_latents(
                    q_abs_cpu[li].to("mps"), q_pe_cpu[li].to("mps"), return_positions=True
                )
                assert kc.device.type == "mps"
                assert set(range(needle_pos - 1, needle_pos + 5)).issubset(set(kpos.cpu().tolist()))
                out_res = torch_mla_absorbed_attention(
                    q_abs_cpu[li].to("mps"), q_pe_cpu[li].to("mps"), kc, kpe, scale=attn_scale
                ).cpu()
                cos = float(F.cosine_similarity(out_res[0, 0].unsqueeze(0), cpu_outs[li][0, 0].unsqueeze(0)).item())
                assert cos > 0.9999, f"MPS cold-resume ({idx_mode}) diverged from CPU ref: cos={cos}"


def test_audit_short_prefix_tiled_continuation_4d_mask_parity() -> None:
    """Audit #1 regression: a short cached prefix (16 tok) followed by a 256-token continuation
    split into 128-token tiles MUST recognize a continuation-only 4D mask `(1, 1, 256, 256)`
    before checking `max_pos < k_mask_len`, giving 0.000000 diff vs a full `(1, 1, 256, 272)` mask
    for both boolean and float additive masks."""
    from horizonkv.torch_mla import _build_active_attention_mask

    past = 16
    L = 256
    q_len = 128
    tot_k = past + q_len  # 144 < 256 (ambiguous if checked against max_pos first!)
    k_pos = torch.arange(tot_k, dtype=torch.int32)

    q_abs = torch.arange(past, past + L)[:, None]
    k_full = torch.arange(past + L)[None, :]
    full_bool = (k_full <= q_abs)[None, None, :, :]
    cont_bool = (torch.arange(L)[None, :] <= torch.arange(L)[:, None])[None, None, :, :]

    full_add = torch.where(full_bool, torch.zeros((1, 1, L, past + L)), torch.full((1, 1, L, past + L), -1e9))
    cont_add = torch.where(cont_bool, torch.zeros((1, 1, L, L)), torch.full((1, 1, L, L), -1e9))

    m_full_b = _build_active_attention_mask(
        full_bool, k_pos, past_offset=past, q_start=0, q_len=q_len, chunk_len=L, device=torch.device("cpu")
    )
    m_cont_b = _build_active_attention_mask(
        cont_bool, k_pos, past_offset=past, q_start=0, q_len=q_len, chunk_len=L, device=torch.device("cpu")
    )
    assert torch.equal(m_full_b, m_cont_b)
    # Query 0 of continuation (pos=16) MUST see all 16 prefix tokens + itself (17 True keys, not 1!)
    assert int(m_cont_b[0, 0, 0].sum().item()) == past + 1

    m_full_a = _build_active_attention_mask(
        full_add, k_pos, past_offset=past, q_start=0, q_len=q_len, chunk_len=L, device=torch.device("cpu")
    )
    m_cont_a = _build_active_attention_mask(
        cont_add, k_pos, past_offset=past, q_start=0, q_len=q_len, chunk_len=L, device=torch.device("cpu")
    )
    assert torch.equal(m_full_a, m_cont_a)

    # End-to-end 2-layer Hugging Face DeepSeek-V3 parity: continuation-only 4D mask vs full 4D mask!
    torch.manual_seed(17)
    cfg = _tiny_v3_config()
    cfg._attn_implementation = "eager"
    base = DeepseekV3ForCausalLM(cfg).eval()
    m1 = copy.deepcopy(base).eval()
    m2 = copy.deepcopy(base).eval()
    s1 = wrap_hf_deepseek_mla(m1, dtype=torch.float32, sink=16, hot_window=512, refresh_interval=1)
    s2 = wrap_hf_deepseek_mla(m2, dtype=torch.float32, sink=16, hot_window=512, refresh_interval=1)
    try:
        prefix = torch.randint(0, cfg.vocab_size, (1, past))
        cont = torch.randint(0, cfg.vocab_size, (1, L))
        with torch.no_grad():
            _ = m1(prefix, cache=s1, use_cache=True)
            _ = m2(prefix, cache=s2, use_cache=True)
            out_full = m1(cont, attention_mask=full_add, cache=s1, use_cache=True).logits
            out_cont = m2(cont, attention_mask=cont_add, cache=s2, use_cache=True).logits
            max_diff = float((out_full - out_cont).abs().max().item())
            assert max_diff == 0.0, f"Short-prefix tiled continuation 4D mask drifted: max_diff={max_diff}"
            assert torch.equal(out_full.argmax(dim=-1), out_cont.argmax(dim=-1))
    finally:
        s1.close()
        s2.close()


def test_audit_ram_capacity_budget_and_oversized_flat_index_guard(tmp_path: Path) -> None:
    """Audit #2 & #3 regressions:
      - Allocated RAM archive capacity (`ram_archive_capacity_bytes()`) strictly respects `host_ram_budget_mib`
        after writing, after querying (lazy index build), and after reopening via `load_session()`.
      - Disk-backed tier (`auto` / `ram_first`) NEVER retains an oversized flat `.mla.box` index when
        `n_sboxes <= eff_max_sboxes` causes query routing to fall back to flat scan."""
    torch.manual_seed(303)
    d_c, d_pe, H, B, S = 512, 64, 4, 16, 8

    # Audit #2: 1 MiB budget at 1,600 tokens (cold ~0.89 MiB raw, doubled would exceed 1 MiB!)
    budget_mib = 1.0
    budget_bytes = int(budget_mib * 1024 * 1024)
    sdir = tmp_path / "cap_1mib"
    with TorchHorizonMLACache(
        d_c,
        d_pe,
        sink=16,
        hot_window=64,
        device="cpu",
        dtype=torch.float32,
        disk_path=sdir / "layer_000",
        box_block_size=B,
        box_top_blocks=16,
        sbox_size=S,
        tier_policy="ram_first",
        host_ram_budget_mib=budget_mib,
        unlink_on_close=False,
    ) as c:
        for _ in range(10):
            c.update(torch.randn((160, d_c)), torch.randn((160, d_pe)))
        assert c.ram_archive_capacity_bytes() <= budget_bytes, (
            f"Allocated RAM capacity {c.ram_archive_capacity_bytes()} exceeded budget {budget_bytes} after write!"
        )
        qa = torch.randn((H, 1, d_c))
        qp = torch.randn((H, 1, d_pe))
        c.query_cold(qa, qp)
        assert c.ram_archive_capacity_bytes() <= budget_bytes, (
            f"Allocated RAM capacity {c.ram_archive_capacity_bytes()} exceeded budget {budget_bytes} after query!"
        )
        c.save_session(sdir)

    with TorchHorizonMLACache.load_session(
        sdir,
        device="cpu",
        tier_policy="ram_first",
        host_ram_budget_mib=budget_mib,
    ) as reloaded:
        assert reloaded.ram_archive_capacity_bytes() <= budget_bytes
        if not reloaded.is_disk:
            assert reloaded.ram_archive_capacity_bytes() == reloaded.host_bytes()
        reloaded.query_cold(qa, qp)
        assert reloaded.ram_archive_capacity_bytes() <= budget_bytes

    # Audit #3: 0.05 MiB (52,428 B) budget with 16,384 tokens -> 127 sboxes <= eff_max_sboxes -> flat scan
    # Flat index is ~167 KiB (> 52,428 B) so 0 index bytes must be retained! At 32,768 tokens (255 sboxes),
    # Stage-1a uses sbox (~41.8 KiB <= 52,428 B) and DOES retain it!
    d_c_s, d_pe_s = 64, 16  # box_bytes = 2*64 + 2*16 + 4 = 164 B -> 1022 blks = 167,608 B, 255 sboxes = 41,820 B!
    for pol in ("auto", "ram_first"):
        d16 = tmp_path / f"hybrid16_{pol}"
        with TorchHorizonMLACache(
            d_c_s,
            d_pe_s,
            sink=16,
            hot_window=16,
            device="cpu",
            dtype=torch.float32,
            disk_path=d16 / "layer_000",
            box_block_size=16,
            box_top_blocks=16,
            max_cand_blocks=32,
            sbox_size=8,
            box_index_mode="auto",
            tier_policy=pol,
            host_ram_budget_mib=0.05,
            unlink_on_close=True,
        ) as c16:
            c16.update(torch.randn((16384, d_c_s)), torch.randn((16384, d_pe_s)))
            assert c16.is_disk
            c16.query_cold(torch.randn((4, 1, d_c_s)), torch.randn((4, 1, d_pe_s)))
            assert c16.resident_index_bytes() == 0, (
                f"Oversized flat index retained {c16.resident_index_bytes()} B under 0.05 MiB budget ({pol})"
            )
            assert c16.host_bytes() <= int(0.05 * 1024 * 1024)

            # Grow to 32,768 tokens -> 255 sboxes > eff_max_sboxes (128) -> sbox scan fits in 0.05 MiB!
            c16.update(torch.randn((16384, d_c_s)), torch.randn((16384, d_pe_s)))
            c16.query_cold(torch.randn((4, 1, d_c_s)), torch.randn((4, 1, d_pe_s)))
            assert 0 < c16.resident_index_bytes() <= int(0.05 * 1024 * 1024)


def test_issue11_width_debiased_sbox_channel_improves_tail_rank(tmp_path: Path) -> None:
    """Issue #11 regression: verify Stage-1a Super-Box scanning computes analytical width-debiased UB
    (`UB - E[R]`) and recalls needles buried at non-boundary slots inside deep SBOX-8 archives."""
    torch.manual_seed(2026)
    d_c, d_pe, H, B, S = 256, 32, 16, 16, 8
    sink, hot = 16, 64
    n_sboxes = 300  # > eff_max_sboxes (256) so Stage-1a SBOX-8 actively triggers!
    T = sink + hot + n_sboxes * S * B
    needle_positions = [sink + 47 * S * B + 5, sink + 143 * S * B + 2, sink + 261 * S * B + 11]

    c_all = torch.randn((T, d_c), dtype=torch.float32)
    pe_all = torch.randn((T, d_pe), dtype=torch.float32)
    needles = []
    for pos in needle_positions:
        nc = F.normalize(torch.randn((d_c,)), dim=-1) * math.sqrt(d_c)
        np_ = F.normalize(torch.randn((d_pe,)), dim=-1) * math.sqrt(d_pe)
        c_all[pos] = nc * 1.4
        pe_all[pos] = np_ * 1.4
        needles.append((pos, nc, np_))

    with TorchHorizonMLACache(
        d_c,
        d_pe,
        sink=sink,
        hot_window=hot,
        device="cpu",
        dtype=torch.bfloat16,
        disk_path=tmp_path / "sbox_deb",
        box_block_size=B,
        box_top_blocks=32,
        k_per_query=8,
        top_tokens=64,
        max_l4_tokens=256,
        max_cand_blocks=64,
        sbox_size=S,
        box_index_mode="disk",
        unlink_on_close=True,
    ) as cache:
        cache.update(c_all.to(torch.bfloat16), pe_all.to(torch.bfloat16))
        assert cache.n_sboxes == n_sboxes
        for pos, nc, np_ in needles:
            qa = F.normalize(torch.randn((H, 1, d_c)), dim=-1) * math.sqrt(d_c)
            qp = F.normalize(torch.randn((H, 1, d_pe)), dim=-1) * math.sqrt(d_pe)
            qa[0, 0] = nc
            qp[0, 0] = np_
            _, _, pos_ret = cache.query_cold(qa.to(torch.bfloat16), qp.to(torch.bfloat16), return_positions=True)
            assert set(range(pos - 1, pos + 5)).issubset(set(pos_ret.tolist())), (
                f"Missed non-boundary needle at pos={pos} (slot={(pos - sink) % B})"
            )


# --- issue #27 acceptance: mismatched format_version refused by name ---


def _write_single_layer_session(tmp_path: Path, total_tokens: int = 64) -> Path:
    """Build a real single-layer session on disk so we can tamper with its meta."""
    torch.manual_seed(314)
    d_c, d_pe = 128, 32
    session_dir = tmp_path / "fmt_ver_single"
    cache = TorchHorizonMLACache(
        kv_lora_rank=d_c,
        qk_rope_head_dim=d_pe,
        sink=16,
        hot_window=512,
        device="cpu",
        dtype=torch.bfloat16,
        disk_path=session_dir / "layer_000",
        box_block_size=16,
        box_top_blocks=16,
        k_per_query=8,
        top_tokens=64,
        refresh_interval=1,
        unlink_on_close=True,
    )
    cache.update(torch.randn((total_tokens, d_c)), torch.randn((total_tokens, d_pe)))
    cache.save_session(session_dir)
    cache.close()
    return session_dir


def test_load_session_rejects_mismatched_format_version(tmp_path: Path):
    """A session written with an unknown format_version is refused by name (issue #27)."""
    import json

    session_dir = _write_single_layer_session(tmp_path)
    meta_path = session_dir / "session_meta.json"
    envelope = json.loads(meta_path.read_text(encoding="utf-8"))
    assert envelope["format_version"] == 1  # sanity: what we write

    for bad in (0, 2, 99, "1", True, None):
        tampered = dict(envelope)
        if bad is None:
            tampered.pop("format_version", None)
        else:
            tampered["format_version"] = bad
        meta_path.write_text(json.dumps(tampered), encoding="utf-8")
        with pytest.raises(ValueError, match="format_version"):
            TorchHorizonMLACache.load_session(session_dir, device="cpu")

    # restoring the correct version loads cleanly again
    meta_path.write_text(json.dumps(envelope), encoding="utf-8")
    resumed = TorchHorizonMLACache.load_session(session_dir, device="cpu", dtype=torch.bfloat16)
    resumed.close()


def test_load_session_rejects_mismatched_format_version_multi_layer(tmp_path: Path):
    """Multi-layer sessions get the same by-name refusal (issue #27)."""
    import json

    torch.manual_seed(7)
    d_c, d_pe = 128, 32
    session_dir = tmp_path / "fmt_ver_multi"
    sess = TorchHorizonMLASession(num_layers=2, kv_lora_rank=d_c, qk_rope_head_dim=d_pe, device="cpu")
    sess.layers[0].update(torch.randn((32, d_c)), torch.randn((32, d_pe)))
    sess.layers[1].update(torch.randn((32, d_c)), torch.randn((32, d_pe)))
    sess.save_session(session_dir)

    meta_path = session_dir / "session_meta.json"
    envelope = json.loads(meta_path.read_text(encoding="utf-8"))
    assert envelope["format_version"] == 1

    tampered = dict(envelope)
    tampered["format_version"] = 2
    meta_path.write_text(json.dumps(tampered), encoding="utf-8")
    with pytest.raises(ValueError, match="format_version"):
        TorchHorizonMLASession.load_session(session_dir, device="cpu")


def test_o_direct_delta_overlay_and_large_read_parity(tmp_path: Path) -> None:
    """Resumed sessions with `use_o_direct=True` keep `O_DIRECT` active on delta overlays and
    preserve exact bytes across >256 KiB reads."""
    torch.manual_seed(9191)
    d_c, d_pe, B = 256, 32, 16
    sink, hot = 16, 64
    T1 = sink + hot + 1024  # 64 blocks (~300 KiB .mla.blk -> triggers parallel _fd_pread >= 256 KiB)
    T2 = 512                # +32 delta blocks after resume
    c_all = torch.randn((T1 + T2, d_c), dtype=torch.bfloat16)
    pe_all = torch.randn((T1 + T2, d_pe), dtype=torch.bfloat16)

    sdir = tmp_path / "dio_delta_sess"
    with TorchHorizonMLACache(
        d_c,
        d_pe,
        sink=sink,
        hot_window=hot,
        device="cpu",
        dtype=torch.bfloat16,
        disk_path=sdir / "layer_000",
        box_block_size=B,
        use_o_direct=True,
        unlink_on_close=False,
    ) as c0:
        c0.update(c_all[:T1], pe_all[:T1])
        c0.save_session(sdir)

    with TorchHorizonMLACache.load_session(
        sdir, device="cpu", dtype=torch.bfloat16, use_o_direct=True
    ) as resumed:
        # Append delta blocks -> must open delta FDs via _open_layer_fd (preserving O_DIRECT when supported)
        resumed.update(c_all[T1:], pe_all[T1:])
        assert resumed._delta_blk_fd >= 0
        if resumed._should_use_direct_io(sdir):
            assert resumed._delta_blk_fd in resumed._dio_by_fd
            assert resumed._dio_by_fd[resumed._delta_blk_fd].is_o_direct

        # Exercise >256 KiB parallel _fd_pread on both base and combined reads
        all_blks = np.arange(resumed.n_blocks, dtype=np.int32)
        blks_par, n_bytes = resumed._read_blocks_disk(all_blks)
        assert blks_par.shape[0] == resumed.n_blocks
        assert n_bytes == resumed.n_blocks * resumed._disk_blk_bytes
        raw_par = resumed._fd_pread(resumed._blk_fd, resumed._base_n_blocks * resumed._disk_blk_bytes, 0, parallel=True)
        raw_seq = resumed._fd_pread(resumed._blk_fd, resumed._base_n_blocks * resumed._disk_blk_bytes, 0, parallel=False)
        assert raw_par == raw_seq


def test_cuda_pinned_eviction_and_stage2_gpu_reuse_parity(tmp_path: Path) -> None:
    """On CUDA, batched pinned `_evict_to_cold`, Stage-2 GPU candidate reuse in `query_cold`,
    and reusable pinned staging in `fetch_active_latents` must match CPU-scored reference bit-for-bit."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")

    torch.manual_seed(9292)
    dev = torch.device("cuda:0")
    d_c, d_pe, H, B = 128, 32, 4, 16
    sink, hot = 16, 64
    T_pf = 2048
    T_dec = 32
    c_pf = torch.randn((T_pf, d_c), device=dev, dtype=torch.bfloat16)
    pe_pf = torch.randn((T_pf, d_pe), device=dev, dtype=torch.bfloat16)
    c_dec = torch.randn((T_dec, d_c), device=dev, dtype=torch.bfloat16)
    pe_dec = torch.randn((T_dec, d_pe), device=dev, dtype=torch.bfloat16)
    qa = torch.randn((H, 1, d_c), device=dev, dtype=torch.bfloat16)
    qp = torch.randn((H, 1, d_pe), device=dev, dtype=torch.bfloat16)

    with TorchHorizonMLACache(
        d_c,
        d_pe,
        sink=sink,
        hot_window=hot,
        device="cuda",
        dtype=torch.bfloat16,
        disk_path=tmp_path / "cuda_reuse",
        box_block_size=B,
        box_top_blocks=16,
        top_tokens=64,
        k_per_query=8,
        max_l4_tokens=256,
        refresh_interval=2,
        async_prefetch=True,
        score_device="cuda",
        unlink_on_close=True,
    ) as cache:
        cache.update(c_pf, pe_pf)
        for i in range(T_dec):
            cache.update(c_dec[i : i + 1], pe_dec[i : i + 1])
        assert cache._cuda_d2h_cap >= 1

        c_gpu, pe_gpu, pos_gpu = cache.query_cold(qa, qp, return_positions=True)
        st_gpu = dict(cache.last_query_stats)
        assert st_gpu["selected_h2d_bytes"] < st_gpu["selected_payload_bytes"], (
            f"Expected Stage-2 GPU candidate reuse to cut selected H2D ({st_gpu})"
        )

        # Reference via score_device='cpu' (bypasses Stage-2 GPU candidate reuse)
        cache.score_device = "cpu"
        c_ref, pe_ref, pos_ref = cache.query_cold(qa, qp, return_positions=True)
        assert torch.equal(pos_gpu, pos_ref)
        assert torch.equal(c_gpu, c_ref)
        assert torch.equal(pe_gpu, pe_ref)

        # Verify reusable pinned staging across async prefetch refresh cycles
        cache.score_device = "cuda"
        for _ in range(6):
            kc, kpe, pos = cache.fetch_active_latents(qa, qp, return_positions=True)
            assert kc.device.type == "cuda"
            assert int(kc.shape[0]) > 0
        assert cache._cuda_h2d_cap > 0
