"""Universal zero-download unit tests for the `horizonkv` package & `hkv` CLI.

Covers:
  1. `HorizonMLACache` (Darwin `F_NOCACHE` NVMe Direct-I/O + B=16 exact Min-Max Box-Bound
     over `[c_KV, k_pe]`): exact fp32 absorbed-MLA parity (`max_err < 2e-2`), planted needles
     + cross-block `[-1..+4]` span retrieval, `host_bytes() < 8 KiB`, `disk_bytes() > 0`,
     deep & shallow `truncate()` rollback, RAM fallback, and `HorizonMLAAttention` wrapping
     both DeepSeek-V2 (`kv_b_proj` including 4-bit `QuantizedLinear`) and DeepSeek-V3
     (`embed_q` / `unembed_out`) layers.
  2. `horizonkv.attach(tiny_gqa_model)` end-to-end chunked prefill + single-token Metal
     FlashDecode + `make_cache()` + `cache_stats()` + `close_cache()` on a tiny synthetic
     MLX GQA model (zero downloads!).
  3. `hkv wrap` environment setup (`PYTHONPATH` + `HKV_BOLT_ON=1`), `hkv tf` command builder,
     `hkv info` CLI smoke test, and `sitecustomize` zero-code bolt-on subprocess verification.
"""

from __future__ import annotations

import math
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
nn = pytest.importorskip("mlx.nn")

import horizonkv
from horizonkv import (
    HorizonGQACache,
    HorizonMLACache,
    attach,
    cache_stats,
    close_cache,
    detect_architecture,
    mla_absorbed_attention,
    patch_mla_with_horizonkv,
)
from horizonkv.cli import build_tf_command, build_wrap_env, format_info, main as cli_main
from horizonkv.mla import HorizonMLAAttention


# ---------------------------------------------------------------------------
# Test 1: HorizonMLACache (NVMe Direct-I/O + Box-Bound + Span Retrieval + Truncate)
# ---------------------------------------------------------------------------


def test_horizon_mla_nvme_parity_needles_and_truncate(tmp_path: Path):
    """Exact fp32 absorbed-MLA parity, cross-block [-1..+4] needle span, O(1) host RAM, truncate()."""
    rng = np.random.default_rng(42)
    H = 4
    d_c = 128
    d_pe = 32
    sink = 16
    hot_window = 64
    B = 16
    scale = (d_c + d_pe) ** -0.5

    # Total 240 tokens -> 16 sinks + 160 cold NVMe tokens (10 full B=16 blocks!) + 64 hot tokens
    T_ctx = 240
    c_np = (rng.standard_normal((T_ctx, d_c)) * 0.35).astype(np.float32)
    pe_np = (rng.standard_normal((T_ctx, d_pe)) * 0.35).astype(np.float32)

    # 1a. Pure exact fp32 parity check when all cold tokens fit inside top_tokens (verifies box + int8 + NVMe round-trip!)
    cache_exact = HorizonMLACache(
        kv_lora_rank=d_c,
        qk_rope_head_dim=d_pe,
        sink=sink,
        hot_window=hot_window,
        disk_path=tmp_path / "mla_exact",
        box_block_size=B,
        box_top_blocks=32,
        top_tokens=256,
        k_per_query=64,
        refresh_interval=4,
        dtype=mx.bfloat16,
    )
    try:
        # Ingest in chunks to exercise multi-chunk L1_hot -> NVMe L4 spilling
        for s0 in range(0, T_ctx, 48):
            s1 = min(s0 + 48, T_ctx)
            cache_exact.update(mx.array(c_np[s0:s1]), mx.array(pe_np[s0:s1]))

        assert cache_exact.n_tokens() == T_ctx
        assert cache_exact.offset == T_ctx
        assert cache_exact.host_bytes() < 8 * 1024, f"host_bytes too large: {cache_exact.host_bytes()}"
        assert cache_exact.disk_bytes() > 0

        # Single-token query attending over all 240 context + 1 current token
        q_c = mx.array((rng.standard_normal((1, H, 1, d_c)) * 0.5).astype(np.float32))
        q_pe = mx.array((rng.standard_normal((1, H, 1, d_pe)) * 0.5).astype(np.float32))
        c_new = mx.array((rng.standard_normal((1, 1, 1, d_c)) * 0.35).astype(np.float32))
        pe_new = mx.array((rng.standard_normal((1, 1, 1, d_pe)) * 0.35).astype(np.float32))

        out_hkv = cache_exact.update_and_attend(q_c, q_pe, c_new, pe_new, scale=scale)
        mx.eval(out_hkv)

        c_all = mx.concatenate([mx.array(c_np), c_new[0, 0]], axis=0)
        pe_all = mx.concatenate([mx.array(pe_np), pe_new[0, 0]], axis=0)
        out_ref = mla_absorbed_attention(q_c, q_pe, c_all, pe_all, scale=scale, mask=None)
        mx.eval(out_ref)

        max_err = float(mx.max(mx.abs(out_hkv.astype(mx.float32) - out_ref.astype(mx.float32))).item())
        assert max_err < 2e-2, f"MLA NVMe parity max_err={max_err:.5f} >= 2e-2"

        # Verify shallow truncate (inside L1_hot) and deep truncate (rolling back NVMe L4!)
        cache_exact.truncate(220)
        assert cache_exact.n_tokens() == 220
        assert cache_exact.offset == 220

        disk_before_deep = cache_exact.disk_bytes()
        cache_exact.truncate(100)
        assert cache_exact.n_tokens() == 100
        assert cache_exact.offset == 100
        assert cache_exact.disk_bytes() < disk_before_deep
        assert cache_exact.host_bytes() < 8 * 1024

        # Attend after deep rollback and check parity against first 100 tokens!
        out_after_trunc = cache_exact.update_and_attend(q_c, q_pe, c_new, pe_new, scale=scale)
        c_100 = mx.concatenate([mx.array(c_np[:100]), c_new[0, 0]], axis=0)
        pe_100 = mx.concatenate([mx.array(pe_np[:100]), pe_new[0, 0]], axis=0)
        out_ref_100 = mla_absorbed_attention(q_c, q_pe, c_100, pe_100, scale=scale, mask=None)
        mx.eval(out_after_trunc, out_ref_100)
        trunc_err = float(mx.max(mx.abs(out_after_trunc.astype(mx.float32) - out_ref_100.astype(mx.float32))).item())
        assert trunc_err < 2e-2, f"Post-truncate parity err={trunc_err:.5f}"
    finally:
        cache_exact.close()

    # 1b. Large cold haystack (1,024 tokens) with planted needle RIGHT ON a B=16 block boundary
    #     verifying exact box-bound pruning + cross-block [-1..+4] span expansion!
    T_hay = 1024
    c_hay = (rng.standard_normal((T_hay, d_c)) * 0.25).astype(np.float32)
    pe_hay = (rng.standard_normal((T_hay, d_pe)) * 0.25).astype(np.float32)

    # Cold index = global_pos - sink. Put needle key at cold_idx = 16*5 - 1 = 79 (global pos 95: LAST token of block 4!)
    # and distinct high-signal payload values at global pos 96, 97, 98 (block 5 — next NVMe block!).
    needle_pos = sink + 79  # 95 -> last token of cold block 4
    needle_key_c = np.zeros((d_c,), dtype=np.float32)
    needle_key_c[:16] = 2.5
    needle_key_pe = np.zeros((d_pe,), dtype=np.float32)
    needle_key_pe[:8] = 2.5
    c_hay[needle_pos] = needle_key_c
    pe_hay[needle_pos] = needle_key_pe

    # Plant neighbor value signature across the block boundary (global pos 96, 97, 98 = start of block 5!)
    span_sig = np.zeros((d_c,), dtype=np.float32)
    span_sig[32:48] = 3.0
    for off in (1, 2, 3):
        c_hay[needle_pos + off] = 0.2 * needle_key_c + span_sig

    cache_needle = HorizonMLACache(
        kv_lora_rank=d_c,
        qk_rope_head_dim=d_pe,
        sink=sink,
        hot_window=hot_window,
        disk_path=tmp_path / "mla_needle",
        box_block_size=B,
        box_top_blocks=4,   # aggressively prune >90% of cold NVMe blocks!
        top_tokens=8,
        k_per_query=4,
        expand_lo=-1,
        expand_hi=4,
        dtype=mx.bfloat16,
    )
    try:
        for s0 in range(0, T_hay, 128):
            cache_needle.update(mx.array(c_hay[s0 : s0 + 128]), mx.array(pe_hay[s0 : s0 + 128]))

        assert cache_needle.host_bytes() < 8 * 1024
        assert cache_needle.disk_bytes() > 0

        # Head 0 queries the needle key; Head 1 queries the cross-block span payload!
        q_c_n = np.zeros((1, H, 1, d_c), dtype=np.float32)
        q_pe_n = np.zeros((1, H, 1, d_pe), dtype=np.float32)
        q_c_n[0, 0, 0] = needle_key_c * 2.0
        q_pe_n[0, 0, 0] = needle_key_pe * 2.0
        # Head 1 weakly aligns with needle key + strongly with span payload (in NEXT block!)
        q_c_n[0, 1, 0] = span_sig * 2.0

        # Query cold store directly to verify cross-block [-1..+4] pulled BOTH needle_pos and needle_pos+1..3!
        paged_c, paged_pe = cache_needle.query_cold(mx.array(q_c_n[0, :1, :, :]), mx.array(q_pe_n[0, :1, :, :]))
        mx.eval(paged_c, paged_pe)
        paged_c_np = np.array(paged_c.astype(mx.float32))
        # Cosine / dot match against both needle_key_c and neighbor span_sig must be high!
        max_needle_sim = float((paged_c_np @ needle_key_c).max())
        max_span_sim = float((paged_c_np @ span_sig).max())
        assert max_needle_sim > 90.0, f"Failed to retrieve planted needle (sim={max_needle_sim:.2f})"
        assert max_span_sim > 120.0, f"Failed cross-block [-1..+4] span expansion (sim={max_span_sim:.2f})"

        # Full update_and_attend parity on the sharp needle head vs exact fp32 over all 1,025 tokens
        c_q = mx.zeros((1, 1, 1, d_c), dtype=mx.float32)
        pe_q = mx.zeros((1, 1, 1, d_pe), dtype=mx.float32)
        out_n = cache_needle.update_and_attend(mx.array(q_c_n), mx.array(q_pe_n), c_q, pe_q, scale=scale)
        out_n_ref = mla_absorbed_attention(
            mx.array(q_c_n),
            mx.array(q_pe_n),
            mx.concatenate([mx.array(c_hay), c_q[0, 0]], axis=0),
            mx.concatenate([mx.array(pe_hay), pe_q[0, 0]], axis=0),
            scale=scale,
        )
        mx.eval(out_n, out_n_ref)
        head0_err = float(mx.max(mx.abs(out_n[0, 0].astype(mx.float32) - out_n_ref[0, 0].astype(mx.float32))).item())
        assert head0_err < 2e-2, f"Needle retrieval head0_err={head0_err:.5f}"
    finally:
        cache_needle.close()


def test_horizon_mla_ram_mode_and_v2_attention_wrapper(tmp_path: Path):
    """Test HorizonMLACache RAM mode + HorizonMLAAttention on synthetic DeepSeek-V2 (incl. 4-bit kv_b_proj)."""
    class TinyDSV2Attention(nn.Module):
        def __init__(self, hidden: int = 64, num_heads: int = 4, d_c: int = 32, d_nope: int = 16, d_pe: int = 16, d_v: int = 16):
            super().__init__()
            self.num_heads = num_heads
            self.q_lora_rank = None
            self.kv_lora_rank = d_c
            self.qk_nope_head_dim = d_nope
            self.qk_rope_head_dim = d_pe
            self.v_head_dim = d_v
            self.q_head_dim = d_nope + d_pe
            self.scale = self.q_head_dim ** -0.5
            self.q_proj = nn.Linear(hidden, num_heads * self.q_head_dim, bias=False)
            self.kv_a_proj_with_mqa = nn.Linear(hidden, d_c + d_pe, bias=False)
            self.kv_a_layernorm = nn.RMSNorm(d_c)
            self.kv_b_proj = nn.Linear(d_c, num_heads * (d_nope + d_v), bias=False)
            self.o_proj = nn.Linear(num_heads * d_v, hidden, bias=False)
            self.rope = nn.RoPE(d_pe, traditional=True)

        def __call__(self, x, mask=None, cache=None):
            B, L, _ = x.shape
            q = self.q_proj(x).reshape(B, L, self.num_heads, self.q_head_dim).transpose(0, 2, 1, 3)
            q_nope, q_pe = mx.split(q, [self.qk_nope_head_dim], axis=-1)
            ckv = self.kv_a_proj_with_mqa(x)
            ckv, k_pe = mx.split(ckv, [self.kv_lora_rank], axis=-1)
            k_pe = k_pe.reshape(B, L, 1, self.qk_rope_head_dim).transpose(0, 2, 1, 3)
            kv = self.kv_b_proj(self.kv_a_layernorm(ckv)).reshape(B, L, self.num_heads, -1).transpose(0, 2, 1, 3)
            k_nope, values = mx.split(kv, [self.qk_nope_head_dim], axis=-1)
            q_pe = self.rope(q_pe)
            k_pe = mx.repeat(self.rope(k_pe), self.num_heads, axis=1)
            out = mx.fast.scaled_dot_product_attention(
                mx.concatenate([q_nope, q_pe], axis=-1),
                mx.concatenate([k_nope, k_pe], axis=-1),
                values,
                scale=self.scale,
                mask="causal" if L > 1 else None,
            )
            return self.o_proj(out.transpose(0, 2, 1, 3).reshape(B, L, -1))

    class TinyDSV2Layer(nn.Module):
        def __init__(self):
            super().__init__()
            self.self_attn = TinyDSV2Attention()

        def __call__(self, x, mask=None, cache=None):
            return x + self.self_attn(x, mask=mask, cache=cache)

    class TinyDSV2Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = [TinyDSV2Layer(), TinyDSV2Layer()]

        def __call__(self, x, cache=None):
            if cache is None:
                cache = [None] * len(self.layers)
            for layer, c in zip(self.layers, cache):
                x = layer(x, mask=c.make_mask(x.shape[1]) if c is not None else "causal", cache=c)
            return x

    model = TinyDSV2Model()
    # Quantize kv_b_proj to 4-bit to mirror DeepSeek-Coder-V2-Lite-Instruct-4bit-mlx!
    nn.quantize(model, group_size=32, bits=4, class_predicate=lambda p, m: p.endswith("kv_b_proj"))
    mx.eval(model.parameters())

    assert detect_architecture(model) == "mla"
    attach(model, nvme_dir=tmp_path / "mla_v2", hot_window=32, refresh_interval=4)
    assert isinstance(model.layers[0].self_attn, HorizonMLAAttention)

    caches = model.make_cache()
    try:
        x_pre = mx.random.normal((1, 80, 64)).astype(mx.bfloat16)
        y_pre = model(x_pre, cache=caches)
        mx.eval(y_pre, [c.state for c in caches])
        assert y_pre.shape == (1, 80, 64)
        assert caches[0].offset == 80

        # Single-token decode exercising 4-bit W_UK extraction + L4 NVMe box-bound + kv_b_proj SDPA!
        x_dec = mx.random.normal((1, 1, 64)).astype(mx.bfloat16)
        y_dec = model(x_dec, cache=caches)
        mx.eval(y_dec)
        assert y_dec.shape == (1, 1, 64)
        assert caches[0].offset == 81

        st = cache_stats(caches)
        assert st["n_horizon_layers"] == 2
        assert st["l4_nvme_bytes"] > 0
        assert st["l4_host_bytes"] < 8 * 1024
    finally:
        close_cache(caches)

    # Also verify RAM mode (disk_path=None)
    ram_cache = HorizonMLACache(kv_lora_rank=32, qk_rope_head_dim=16, sink=4, hot_window=16, disk_path=None)
    ram_cache.update(mx.random.normal((40, 32)), mx.random.normal((40, 16)))
    assert ram_cache.disk_bytes() == 0
    assert ram_cache.host_bytes() > 0
    ram_cache.close()


# ---------------------------------------------------------------------------
# Test 2: horizonkv.attach(tiny_gqa_model) end-to-end + make_cache + stats + close
# ---------------------------------------------------------------------------


def test_horizon_attach_tiny_gqa_end_to_end(tmp_path: Path):
    """End-to-end attach() + prefill + Metal int8 FlashDecode + NVMe L4 + cache_stats + close_cache."""
    class TinyGQAAttention(nn.Module):
        def __init__(self, dim: int = 128, n_heads: int = 4, n_kv_heads: int = 2, head_dim: int = 32):
            super().__init__()
            self.n_heads = n_heads
            self.n_kv_heads = n_kv_heads
            self.head_dim = head_dim
            self.scale = head_dim ** -0.5
            self.q_proj = nn.Linear(dim, n_heads * head_dim, bias=False)
            self.k_proj = nn.Linear(dim, n_kv_heads * head_dim, bias=False)
            self.v_proj = nn.Linear(dim, n_kv_heads * head_dim, bias=False)
            self.o_proj = nn.Linear(n_heads * head_dim, dim, bias=False)
            self.q_norm = nn.RMSNorm(head_dim)
            self.k_norm = nn.RMSNorm(head_dim)
            self.rope = nn.RoPE(head_dim, traditional=False, base=1000000.0)

        def __call__(self, x, mask=None, cache=None):
            B, L, _ = x.shape
            q = self.q_norm(self.q_proj(x).reshape(B, L, self.n_heads, self.head_dim)).transpose(0, 2, 1, 3)
            k = self.k_norm(self.k_proj(x).reshape(B, L, self.n_kv_heads, self.head_dim)).transpose(0, 2, 1, 3)
            v = self.v_proj(x).reshape(B, L, self.n_kv_heads, self.head_dim).transpose(0, 2, 1, 3)
            off = cache.offset if cache is not None else 0
            q = self.rope(q, offset=off)
            k = self.rope(k, offset=off)
            out = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale, mask=mask)
            return self.o_proj(out.transpose(0, 2, 1, 3).reshape(B, L, -1))

    class TinyBlock(nn.Module):
        def __init__(self, dim: int = 128):
            super().__init__()
            self.input_layernorm = nn.RMSNorm(dim)
            self.self_attn = TinyGQAAttention(dim=dim)
            self.post_attention_layernorm = nn.RMSNorm(dim)
            self.mlp = nn.Linear(dim, dim, bias=False)

        def __call__(self, x, mask=None, cache=None):
            h = x + self.self_attn(self.input_layernorm(x), mask=mask, cache=cache)
            return h + self.mlp(self.post_attention_layernorm(h))

    class TinyGQAModel(nn.Module):
        def __init__(self, vocab: int = 256, dim: int = 128, n_layers: int = 2):
            super().__init__()
            self.embed_tokens = nn.Embedding(vocab, dim)
            self.layers = [TinyBlock(dim=dim) for _ in range(n_layers)]
            self.norm = nn.RMSNorm(dim)
            self.lm_head = nn.Linear(dim, vocab, bias=False)

        def __call__(self, inputs: mx.array, cache=None):
            h = self.embed_tokens(inputs).astype(mx.bfloat16)
            if cache is None:
                cache = [None] * len(self.layers)
            mask = cache[0].make_mask(h.shape[1]) if cache[0] is not None else "causal"
            for layer, c in zip(self.layers, cache):
                h = layer(h, mask=mask, cache=c)
            return self.lm_head(self.norm(h))

    model = TinyGQAModel()
    mx.eval(model.parameters())

    assert detect_architecture(model) == "gqa"
    attached = attach(
        model,
        nvme_dir=tmp_path / "gqa_nvme",
        hot_window=32,
        l2_slots=16,
        l4_frac=1.0,
        refresh_interval=4,
    )
    assert attached is model
    assert model._horizonkv_info["family"] == "gqa"
    assert model._horizonkv_info["patched_layers"] == 2

    caches = model.make_cache()
    assert len(caches) == 2
    assert all(isinstance(c, HorizonGQACache) for c in caches)
    assert caches[0].empty()

    try:
        # Chunked prefill (128 tokens > hot_window=32 + l2_slots=16 -> spills to NVMe L4!)
        toks_pre = mx.array(np.arange(128, dtype=np.int32)[None, :] % 256)
        logits_pre = model(toks_pre, cache=caches)
        mx.eval(logits_pre, [c.state for c in caches])
        assert logits_pre.shape == (1, 128, 256)
        assert caches[0].offset == 128
        assert not caches[0].empty()

        # Autoregressive single-token decode (hits fused Metal flash_decode_int8_metal!)
        for step in range(5):
            next_tok = mx.argmax(logits_pre[:, -1:, :], axis=-1).astype(mx.int32)
            logits_pre = model(next_tok, cache=caches)
            mx.eval(logits_pre)
            assert logits_pre.shape == (1, 1, 256)
            assert caches[0].offset == 129 + step

        st = cache_stats(caches)
        assert st["offset"] == 133
        assert st["n_layers"] == 2
        assert st["n_horizon_layers"] == 2
        assert st["gpu_kv_mib"] > 0.0
        assert st["l4_nvme_bytes"] > 0
        assert st["l4_host_bytes"] < 8 * 1024
    finally:
        close_cache(caches)


# ---------------------------------------------------------------------------
# Test 3: CLI (`hkv wrap`, `hkv tf`, `hkv info`) & sitecustomize hook
# ---------------------------------------------------------------------------


def test_hkv_cli_wrap_tf_info_and_sitehook(tmp_path: Path, capsys):
    """Test `hkv wrap` env setup, `hkv tf` command builder, `hkv info`, and sitecustomize hook."""
    # 3a. `build_wrap_env`
    nvme = tmp_path / "nvme_wrap"
    env = build_wrap_env(
        nvme_dir=nvme,
        l4_frac=0.75,
        hot_window=256,
        l2_slots=128,
        refresh_interval=8,
        base_env={"PATH": os.environ.get("PATH", ""), "PYTHONPATH": "/existing/path"},
    )
    assert env["HKV_BOLT_ON"] == "1"
    assert env["HKV_NVME_DIR"] == str(nvme)
    assert env["HKV_L4_FRAC"] == "0.75"
    assert env["HKV_HOT_WINDOW"] == "256"
    assert env["HKV_L2_SLOTS"] == "128"
    assert env["HKV_REFRESH_INTERVAL"] == "8"
    pp_parts = env["PYTHONPATH"].split(os.pathsep)
    assert Path(pp_parts[0]).name == "sitehook"
    assert (Path(pp_parts[0]) / "sitecustomize.py").is_file()
    assert "/existing/path" in pp_parts

    # 3b. `build_tf_command`
    cmd1 = build_tf_command(bin_name="mlx_tf", nvme_dir=tmp_path / "tf_l4", extra_args=["--model", "foo", "--prompt", "hi"])
    assert cmd1[0].endswith("mlx_tf")
    assert "--horizon-kv" in cmd1
    idx = cmd1.index("--horizon-kv")
    assert cmd1[idx + 1] == str(tmp_path / "tf_l4")
    assert cmd1[-4:] == ["--model", "foo", "--prompt", "hi"]

    # Should not double-inject `--horizon-kv` if user passed it explicitly
    cmd2 = build_tf_command(bin_name="qwen4", nvme_dir=tmp_path / "ignored", extra_args=["--horizon-kv", "/custom/dir", "--prompt", "ok"])
    assert cmd2.count("--horizon-kv") == 1
    assert "/custom/dir" in cmd2

    # 3c. `hkv info` CLI smoke test
    rc = cli_main(["info"])
    assert rc == 0
    captured = capsys.readouterr().out
    assert f"HorizonKV v{horizonkv.__version__}" in captured
    assert "MLX Standard GQA" in captured
    assert "MLX Latent MLA" in captured
    assert "TensorFold Zig" in captured

    # 3d. Live subprocess verification that `hkv wrap` activates `sitecustomize` and wraps `mlx_lm.load`
    probe = (
        "import mlx_lm, mlx_lm.utils as u, mlx_lm.models as m; "
        "assert getattr(mlx_lm.load, '_horizonkv_wrapped', False), 'mlx_lm.load not wrapped'; "
        "assert getattr(u.load, '_horizonkv_wrapped', False), 'mlx_lm.utils.load not wrapped'; "
        "assert m.MODEL_REMAPPING.get('qwen4_moe') == 'qwen4_exp'; "
        "print('SITEHOOK_OK')"
    )
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "SITEHOOK_OK" in proc.stdout


def test_persistent_nvme_sessions_mla_and_qwen4(tmp_path: Path):
    """Verify zero-prefill cold NVMe save_session / load_session for both MLA and Qwen4."""
    rng = np.random.default_rng(7)
    # 1. MLA persistent NVMe session roundtrip
    d_c, d_pe = 64, 16
    c_in = mx.array((rng.standard_normal((160, d_c)) * 0.4).astype(np.float32))
    pe_in = mx.array((rng.standard_normal((160, d_pe)) * 0.4).astype(np.float32))
    c0 = HorizonMLACache(
        kv_lora_rank=d_c, qk_rope_head_dim=d_pe, sink=16, hot_window=32,
        disk_path=tmp_path / "mla_nvme" / "L00", box_block_size=16, top_tokens=128,
    )
    c0.update(c_in, pe_in)
    q_c = mx.array((rng.standard_normal((1, 4, 1, d_c)) * 0.4).astype(np.float32))
    q_pe = mx.array((rng.standard_normal((1, 4, 1, d_pe)) * 0.4).astype(np.float32))
    c_step = mx.zeros((1, 1, 1, d_c), dtype=mx.float32)
    pe_step = mx.zeros((1, 1, 1, d_pe), dtype=mx.float32)

    sdir = horizonkv.save_session([c0], tmp_path / "mla_session")
    # Run query on live cache, then close and reload cold session
    out_live = c0.fetch_active_latents(q_c, q_pe, c_step[0, 0], pe_step[0, 0])
    mx.eval(*out_live)
    c0.close()

    reloaded = horizonkv.load_session(sdir)
    try:
        assert len(reloaded) == 1
        r0 = reloaded[0]
        assert r0.offset == 160
        assert r0.disk_bytes() > 0
        assert r0.host_bytes() == 0
        out_cold = r0.fetch_active_latents(q_c, q_pe, c_step[0, 0], pe_step[0, 0])
        mx.eval(*out_cold)
        assert float(mx.max(mx.abs(out_live[0].astype(mx.float32) - out_cold[0].astype(mx.float32))).item()) < 1e-2
    finally:
        close_cache(reloaded)

    # 2. Qwen4 persistent NVMe session roundtrip
    from palimpsest.mlx_x0.qwen4_hkv import HorizonQwen4LayerCache

    qc = HorizonQwen4LayerCache(
        n_kv_heads=2, head_dim=32, idx_dim=16, compress_ratio=4,
        disk_path=tmp_path / "q4_nvme" / "L00", hot_window=16,
    )
    k_b = mx.array((rng.standard_normal((1, 2, 32, 32)) * 0.4).astype(np.float32), dtype=mx.bfloat16)
    v_b = mx.array((rng.standard_normal((1, 2, 32, 32)) * 0.4).astype(np.float32), dtype=mx.bfloat16)
    idx_b = mx.array((rng.standard_normal((1, 8, 16)) * 0.4).astype(np.float32), dtype=mx.bfloat16)
    qc.append_blocks(k_b, v_b, idx_b)
    qc.update_hot(k_b, v_b, 32)
    qc.offset = 32
    qdir = horizonkv.save_session([qc], tmp_path / "q4_session")
    qc.close()

    q_re = horizonkv.load_session(qdir)
    try:
        assert len(q_re) == 1
        qr = q_re[0]
        assert qr.offset == 32
        assert qr.n_blocks == 8
        assert qr.host_bytes() < 16 * 1024
        assert qr.disk_bytes() > 0
        k_read, _ = qr.read_kv_blocks(np.array([0, 7], dtype=np.int32))
        mx.eval(k_read)
        assert k_read.shape == (1, 2, 8, 32)
    finally:
        close_cache(q_re)


def test_qwen4_sbox_superbox_zero_underestimation(tmp_path: Path):
    """Verify Level-2 B=64 Super-Box (.sbox) satisfies Zero-Underestimation on ReLU QSAIndexer bounds."""
    from palimpsest.mlx_x0.qwen4_hkv import HorizonQwen4LayerCache

    rng = np.random.default_rng(123)
    Di = 64
    n_sboxes = 8
    n_blks = n_sboxes * 64  # 512 QSAIndexer blocks = 8 complete Super-Boxes
    qc = HorizonQwen4LayerCache(
        n_kv_heads=2, head_dim=16, idx_dim=Di, compress_ratio=4,
        disk_path=tmp_path / "sbox_test" / "L00", hot_window=16,
    )
    try:
        k_b = mx.zeros((1, 2, n_blks * 4, 16), dtype=mx.bfloat16)
        v_b = mx.zeros((1, 2, n_blks * 4, 16), dtype=mx.bfloat16)
        idx_raw = (rng.standard_normal((1, n_blks, Di)) * 0.6).astype(np.float32)
        qc.append_blocks(k_b, v_b, mx.array(idx_raw, dtype=mx.bfloat16))
        assert qc.n_sboxes == n_sboxes
        assert qc._sbox_tail_n == 0
        assert qc.host_bytes() == 0

        # Check exact ReLU upper bound across 32 random 4-head queries x 8 super-boxes = 256 pairs!
        srecs = qc.read_sbox_range(0, n_sboxes)
        bmin = srecs["bmin"].astype(np.float32) * srecs["bscale"].astype(np.float32)[:, None]
        bmax = srecs["bmax"].astype(np.float32) * srecs["bscale"].astype(np.float32)[:, None]
        idx_fp16 = qc.read_idx_range(0, n_blks)["bk"].astype(np.float32)  # (512, Di)
        q = rng.standard_normal((32, 4, Di)).astype(np.float32)
        q_pos = np.maximum(q, 0.0)
        q_neg = np.minimum(q, 0.0)
        # Exact ReLU UB per (query, super-box)
        ub_h = np.einsum("qhd,sd->qhs", q_pos, bmax) + np.einsum("qhd,sd->qhs", q_neg, bmin)
        ub_relu = np.maximum(ub_h, 0.0).sum(axis=1)  # (32, 8)
        # True max ReLU score inside each 64-block super-box
        true_h = np.einsum("qhd,bd->qhb", q, idx_fp16)
        true_relu = np.maximum(true_h, 0.0).sum(axis=1).reshape(32, n_sboxes, 64).max(axis=2)
        violations = int(np.sum(true_relu > ub_relu + 1e-3))
        assert violations == 0, f"Super-Box ReLU UB violated {violations} times!"

        # Verify coalesced read_idx_sboxes matches read_idx_range bit-for-bit
        sel_sbs = np.array([0, 2, 5, 7], dtype=np.int32)
        recs_sb, blk_ids = qc.read_idx_sboxes(sel_sbs)
        assert recs_sb.shape[0] == 4 * 64
        assert np.array_equal(recs_sb["bk"], idx_fp16[blk_ids].astype(np.float16))
    finally:
        qc.close()


@pytest.mark.parametrize("shape_kind", ["qwen4_full", "small_shape"])
@pytest.mark.parametrize("length", [64, 1024])
def test_qwen4_chunk_causality_invariance(tmp_path: Path, shape_kind: str, length: int):
    """Regression test: changing future tokens in a Qwen4 chunk MUST NOT change earlier prefix outputs."""
    from types import SimpleNamespace

    qwen4_layers = pytest.importorskip("mlx_lm.models.qwen4_exp.layers")
    from palimpsest.mlx_x0.qwen4_hkv import HorizonQwen4Attention, HorizonQwen4LayerCache

    mx.random.seed(2026)
    if shape_kind == "qwen4_full":
        args = SimpleNamespace(
            num_attention_heads=16, num_key_value_heads=2, head_dim=256, hidden_size=2048,
            partial_rotary_factor=0.25, rope_theta=1e7, indexer_n_heads=4, indexer_head_dim=128,
            indexer_kv_heads=1, indexer_budget=2048, indexer_compress_ratio=4, rms_norm_eps=1e-6,
            sparse_attention=True, sparse_prefill_min_context=32768, sparse_prefill_fused=True,
        )
    else:
        args = SimpleNamespace(
            num_attention_heads=2, num_key_value_heads=1, head_dim=64, hidden_size=128,
            partial_rotary_factor=0.5, rope_theta=1e6, indexer_n_heads=2, indexer_head_dim=64,
            indexer_kv_heads=1, indexer_budget=2048, indexer_compress_ratio=4, rms_norm_eps=1e-6,
            sparse_attention=True, sparse_prefill_min_context=32768, sparse_prefill_fused=True,
        )
    attn = HorizonQwen4Attention(qwen4_layers.Attention(args))
    attn.set_dtype(mx.bfloat16)
    attn.eval()

    def draw(n: int) -> mx.array:
        return mx.random.normal((1, n, args.hidden_size)).astype(mx.bfloat16)

    cache = HorizonQwen4LayerCache(
        n_kv_heads=args.num_key_value_heads,
        head_dim=args.head_dim,
        idx_dim=args.indexer_head_dim,
        disk_path=tmp_path / f"{shape_kind}_{length}",
    )
    try:
        for _ in range(16):
            mx.eval(attn(draw(1024), cache=cache))
        start = draw(32)
        a = draw(length - 32)
        b = draw(length - 32)
        ya = np.array(attn(mx.concatenate([start, a], axis=1), cache=cache.snapshot())[0, :32].astype(mx.float32))
        yb = np.array(attn(mx.concatenate([start, b], axis=1), cache=cache.snapshot())[0, :32].astype(mx.float32))
        np.testing.assert_allclose(ya, yb, atol=1e-5, rtol=0)
    finally:
        cache.close()


def test_qwen4_lru_deepcopy_and_self_contained_session(tmp_path: Path):
    """Verify LRUPromptCache independent deep-copy, full GPU KV accounting, and self-contained session reload."""
    import shutil
    from mlx_lm.models.cache import LRUPromptCache
    from horizonkv.attach import _ensure_qwen4_cache_compat
    from palimpsest.mlx_x0.qwen4_hkv import (
        HorizonQwen4LayerCache,
        load_qwen4_session,
        qwen4_cache_stats,
        save_qwen4_session,
    )

    _ensure_qwen4_cache_compat()
    src_dir = tmp_path / "live_scratch"
    src_dir.mkdir()
    c = HorizonQwen4LayerCache(
        n_kv_heads=2, head_dim=32, idx_dim=16, compress_ratio=4,
        disk_path=src_dir / "L00", hot_window=16, refresh_interval=19,
    )
    try:
        k = mx.ones((1, 2, 16, 32), dtype=mx.bfloat16) * 1.25
        v = mx.ones((1, 2, 16, 32), dtype=mx.bfloat16) * -0.75
        idx = mx.ones((1, 4, 16), dtype=mx.bfloat16) * 0.5
        c.append_blocks(k, v, idx)
        c.update_hot(k, v, 16)
        c.offset = 16
        # Simulate live decode working set (_dec_k/_dec_v) — MUST be counted in gpu_kv_bytes()!
        c._dec_k = mx.ones((1, 2, 32, 32), dtype=mx.bfloat16)
        c._dec_v = mx.ones((1, 2, 32, 32), dtype=mx.bfloat16)
        c._dec_max_pos = 15
        c._dec_age = 7
        assert c.working_set_bytes() == c._dec_k.nbytes + c._dec_v.nbytes
        assert c.gpu_kv_bytes() == c.hot_kv_bytes() + c.working_set_bytes()
        st = qwen4_cache_stats([c])
        assert st["decode_kv_mib"] == st["working_set_gpu_kv_mib"]
        assert abs(st["full_attn_gpu_kv_mib"] - (st["hot_attn_gpu_kv_mib"] + st["decode_kv_mib"])) <= 0.02
        assert abs(st["total_gpu_state_mib"] - st["full_attn_gpu_kv_mib"]) <= 0.02

        # LRUPromptCache deep-copy must succeed with distinct FDs
        lru = LRUPromptCache()
        lru.insert_cache("m", [1, 2, 3, 4], [c])
        fork, _ = lru.fetch_nearest_cache("m", [1, 2, 3, 4, 5])
        assert fork[0]._idx_fd != c._idx_fd
        assert fork[0]._owns_fds is True
        fork[0].close()

        # Save self-contained session, delete live scratch dir, move session dir, reload & verify exact state!
        sess_a = tmp_path / "sess_a"
        save_qwen4_session([c], sess_a, model_id="test/qwen4-tiny")
    finally:
        c.close()
    shutil.rmtree(src_dir)
    sess_b = tmp_path / "sess_b_relocated"
    shutil.move(str(sess_a), str(sess_b))

    reloaded = load_qwen4_session(sess_b, expected_model_id="test/qwen4-tiny")
    try:
        rc = reloaded[0]
        assert rc.offset == 16
        assert rc.n_blocks == 4
        assert rc.refresh_interval == 19
        assert rc._dec_age == 7
        assert rc._dec_max_pos == 15
        assert rc._dec_k is not None and rc._dec_v is not None
        assert rc.working_set_bytes() > 0
    finally:
        for x in reloaded:
            if hasattr(x, "close"):
                x.close()


# ---------------------------------------------------------------------------
# Test 4: Adversarial Audit P0/P1 Regressions across MLA, GQA, Attach, CLI,
#         Dynamic Exports, and Lazy Sitehook
# ---------------------------------------------------------------------------


def test_p0_3_gqa_deepcopy_unordered_disk_l4_and_isolated_state(tmp_path: Path):
    """P0-3 regression: HorizonGQACache.__deepcopy__ with an unordered disk L4 archive MUST:
      - Preserve `_uo_pos[:_uo_n]`, `_uo_row[:_uo_n]`, `_uo_n`, `_uo_sorted_dirty` across fork + post-fork append
      - Allocate distinct `_l4_cache_pos_sets` and `_rng` on clone
      - Implement `make_mask(..., return_array=True)` returning a causal array & prune empty `hkv_*` dir on close()
    """
    import copy

    hkv_dir = tmp_path / "hkv_gqa_uo_test"
    cache = HorizonGQACache(
        n_q=4,
        n_kv=2,
        head_dim=32,
        layer_idx=0,
        hot_window=16,
        sink=4,
        k_ep=8,
        l4_mask=[True, False],
        disk_dir=hkv_dir,
        box_block_size=16,
    )
    clone = None
    try:
        arch = cache.layer_state.l4_archives[0]
        assert arch is not None and arch.is_disk
        rng = np.random.default_rng(101)
        # First append 20 chronological tokens (1 disk block + 4 tail), then append out-of-order positions
        # to trigger transition to unordered mode (`_sorted == False`, `_uo_pos` populated)!
        k1 = rng.integers(-50, 50, size=(20, 32), dtype=np.int8)
        v1 = rng.integers(-50, 50, size=(20, 32), dtype=np.int8)
        s1 = np.full((20,), 0.05, dtype=np.float16)
        p1 = np.arange(100, 120, dtype=np.int32)
        arch.append_evicted(k1, v1, s1, s1, p1)

        k2 = rng.integers(-50, 50, size=(8, 32), dtype=np.int8)
        v2 = rng.integers(-50, 50, size=(8, 32), dtype=np.int8)
        s2 = np.full((8,), 0.05, dtype=np.float16)
        p2 = np.array([50, 55, 52, 60, 48, 70, 65, 58], dtype=np.int32)  # unordered!
        arch.append_evicted(k2, v2, s2, s2, p2)
        assert arch._sorted is False
        assert arch._uo_pos is not None and arch._uo_n == 28

        clone = copy.deepcopy(cache)
        c_arch = clone.layer_state.l4_archives[0]
        assert c_arch is not None
        assert c_arch._blk_fd != arch._blk_fd
        assert c_arch._sorted is False
        assert c_arch._uo_pos is not None and c_arch._uo_n == 28
        np.testing.assert_array_equal(c_arch._uo_pos[:28], arch._uo_pos[:28])
        np.testing.assert_array_equal(c_arch._uo_row[:28], arch._uo_row[:28])

        # Verify distinct mutable containers on cloned layer_state
        assert clone.layer_state._l4_cache_pos_sets is not cache.layer_state._l4_cache_pos_sets
        assert clone.layer_state._rng is not cache.layer_state._rng
        clone.layer_state._l4_cache_pos_sets[0].add(999)
        assert 999 not in cache.layer_state._l4_cache_pos_sets[0]

        # Post-fork append on clone MUST keep all original + new positions intact!
        k3 = rng.integers(-50, 50, size=(12, 32), dtype=np.int8)
        v3 = rng.integers(-50, 50, size=(12, 32), dtype=np.int8)
        s3 = np.full((12,), 0.05, dtype=np.float16)
        p3 = np.array([25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36], dtype=np.int32)
        c_arch.append_evicted(k3, v3, s3, s3, p3)
        c_arch._ensure_uo_sorted()
        expected_pos = np.sort(np.concatenate([p1, p2, p3]))
        np.testing.assert_array_equal(c_arch._uo_pos[: c_arch._uo_n], expected_pos)
        assert arch._uo_n == 28  # original completely unaffected!

        # Verify make_mask(..., return_array=True) returns an actual boolean causal mx.array
        cache.offset = 5
        m_arr = cache.make_mask(4, return_array=True)
        assert isinstance(m_arr, mx.array)
        assert m_arr.shape == (4, 9)
        assert m_arr.dtype == mx.bool_
        assert bool(m_arr[0, 5].item()) is True and bool(m_arr[0, 6].item()) is False

        # P1-5: HorizonGQAAttention MUST tile L > 512 with query_l4=True when L4 has cold tokens,
        # and raise NotImplementedError on B != 1!
        from horizonkv.gqa_cache import HorizonGQAAttention

        class _TinyGQA(nn.Module):
            def __init__(self):
                super().__init__()
                self.n_heads = 4
                self.n_kv_heads = 2
                self.head_dim = 32
                self.scale = 32 ** -0.5
                self.q_proj = nn.Linear(64, 128, bias=False)
                self.k_proj = nn.Linear(64, 64, bias=False)
                self.v_proj = nn.Linear(64, 64, bias=False)
                self.o_proj = nn.Linear(128, 64, bias=False)
                self.rope = nn.RoPE(32)

        w_gqa = HorizonGQAAttention(_TinyGQA())
        with pytest.raises(NotImplementedError):
            w_gqa(mx.zeros((2, 4, 64), dtype=mx.bfloat16), cache=cache)

        gqa_l4_flags: list[tuple[int, bool]] = []
        orig_fc = cache.layer_state.forward_chunk

        def _spy_fc(q_raw, k_raw, q_rot, k_rot, v, **kw):
            gqa_l4_flags.append((int(q_raw.shape[1]), bool(kw.get("query_l4", False))))
            return orig_fc(q_raw, k_raw, q_rot, k_rot, v, **kw)

        cache.layer_state.forward_chunk = _spy_fc  # type: ignore[method-assign]
        out_540 = w_gqa(mx.random.normal((1, 540, 64)).astype(mx.bfloat16), cache=cache)
        mx.eval(out_540)
        assert out_540.shape == (1, 540, 64)
        assert len(gqa_l4_flags) > 1
        assert all(ql4 for _, ql4 in gqa_l4_flags), f"L > 512 skipped L4: {gqa_l4_flags}"
        assert sum(sz for sz, _ in gqa_l4_flags) == 540
    finally:
        if clone is not None:
            clone.close()
        cache.close()
    assert not hkv_dir.exists(), "close() should prune empty hkv_* parent directory"


def test_p0_7_p0_8_opus_p1_p1_5_mla_stale_dec_quant_cross_chunk_and_large_l(tmp_path: Path):
    """Regressions for HorizonMLACache & HorizonMLAAttention:
      - P0-7: `prompt[-1]` (`L == 1`) after 9-token follow-up recalls Needle B (no stale `_dec_c`!)
      - P0-8: `_quant_int8_rows` on zeros / 1e-6 produces finite positive fp16 scale (never 0.0 / NaN!)
      - Opus P1: Cross-chunk Stage-2 scoring ranks by RAW logits before global peak-shift
      - P1-5: `L > 512` follow-up chunk tiles with `use_l4=True` (never silently skips L4!)
      - P1-6: `make_mask(..., return_array=True)`, `B != 1` raises NotImplementedError, `prefill_mla_layerwise_l4` offset guard
    """
    from horizonkv.mla import _FP16_MIN_POS, _quant_int8_rows, prefill_mla_layerwise_l4

    # P0-8: _quant_int8_rows on zeros and tiny sub-fp16-scale values
    for arr in (mx.zeros((4, 32), dtype=mx.float32), mx.full((4, 32), 1e-6, dtype=mx.float32)):
        q, sc = _quant_int8_rows(arr)
        assert np.all(np.isfinite(sc))
        assert np.all(sc >= _FP16_MIN_POS)
        assert q.dtype == np.int8

    # P0-7: Stale `_dec_c` MUST be invalidated across 9-token (< B=16, no disk spill) follow-up!
    d_c, d_pe = 64, 16
    needle_a = np.zeros((d_c,), dtype=np.float32)
    needle_a[:8] = 4.0
    needle_b = np.zeros((d_c,), dtype=np.float32)
    needle_b[8:16] = 4.0

    cache = HorizonMLACache(
        kv_lora_rank=d_c,
        qk_rope_head_dim=d_pe,
        sink=0,
        hot_window=16,
        disk_path=tmp_path / "p0_7_mla",
        box_block_size=16,
        box_top_blocks=4,
        k_per_query=1,
        top_tokens=1,
        expand_lo=0,
        expand_hi=0,
        refresh_interval=16,
        dtype=mx.float32,
    )
    try:
        # Fill 144 tokens -> 128 cold (8 blocks) + 16 hot
        c_init = np.zeros((144, d_c), dtype=np.float32)
        c_init[10] = needle_a
        c_init[90] = needle_b
        cache.update(mx.array(c_init), mx.zeros((144, d_pe), dtype=mx.float32))

        # Turn 1 decode (L=1): warm `_dec_c` with Needle A
        qa = mx.array(needle_a).reshape(1, 1, 1, d_c)
        qb = mx.array(needle_b).reshape(1, 1, 1, d_c)
        z_pe1 = mx.zeros((1, 1, 1, d_pe), dtype=mx.float32)
        kc_a, _ = cache.fetch_active_latents(qa, z_pe1, mx.zeros((1, d_c)), mx.zeros((1, d_pe)), query_l4=True)
        mx.eval(kc_a)
        assert cache._dec_c is not None
        assert float(mx.max(kc_a[:, :8]).item()) > 3.5

        # Turn 2 follow-up prompt[:-1] of length 9 (< B=16 -> NO disk block spills!), querying Needle A
        qa9 = mx.broadcast_to(qa, (1, 1, 9, d_c))
        z_pe9 = mx.zeros((1, 1, 9, d_pe), dtype=mx.float32)
        _ = cache.fetch_active_latents(qa9, z_pe9, mx.zeros((9, d_c)), mx.zeros((9, d_pe)), query_l4=True)
        cache.update(mx.zeros((9, d_c)), mx.zeros((9, d_pe)))
        assert cache._dec_c is None, "L > 1 follow-up MUST clear _dec_c even without disk spill!"

        # Now `prompt[-1]` (L == 1) queries Needle B: MUST NOT hit stale Needle A!
        kc_b, _ = cache.fetch_active_latents(qb, z_pe1, mx.zeros((1, d_c)), mx.zeros((1, d_pe)), query_l4=True)
        mx.eval(kc_b)
        kc_b_np = np.array(kc_b)
        assert float((kc_b_np @ needle_b).max()) > 100.0, "prompt[-1] missed Needle B due to stale _dec_c!"

        # P1-6: make_mask(return_array=True) + B != 1 NotImplementedError
        m_arr = cache.make_mask(4, return_array=True)
        assert isinstance(m_arr, mx.array) and m_arr.shape == (4, cache.offset + 4)
        with pytest.raises(NotImplementedError):
            cache.update_and_attend(
                mx.zeros((2, 1, 1, d_c)), mx.zeros((2, 1, 1, d_pe)),
                mx.zeros((2, 1, 1, d_c)), mx.zeros((2, 1, 1, d_pe)), scale=0.1,
            )
    finally:
        cache.close()

    # Opus P1: Cross-chunk raw ranking (chunk 0 has two high-signal needles, chunk 1 has weak noise!)
    rng = np.random.default_rng(77)
    ram_c = HorizonMLACache(
        kv_lora_rank=32,
        qk_rope_head_dim=8,
        sink=0,
        hot_window=0,
        disk_path=None,
        k_per_query=2,
        top_tokens=2,
        expand_lo=0,
        expand_hi=0,
        dtype=mx.float32,
    )
    n_tok = 200
    c_mat = (rng.standard_normal((n_tok, 32)) * 0.01).astype(np.float32)
    pe_mat = np.zeros((n_tok, 8), dtype=np.float32)
    q_dir = np.zeros((32,), dtype=np.float32)
    q_dir[0] = 1.0
    # Put TWO needles in chunk 0 (indices 5 and 12, scores 100 and 90), and tiny bump (score 1.0) in chunk 1 (idx 150)
    c_mat[5, 0] = 100.0
    c_mat[12, 0] = 90.0
    c_mat[150, 0] = 1.0
    c_mat[151, 0] = 0.99
    ram_c.update(mx.array(c_mat), mx.array(pe_mat))
    # Force 4 chunks via chunk_toks=64 so idx 5,12 are in chunk 0 and idx 150,151 are in chunk 2!
    lc, _ = ram_c.query_cold(
        mx.array(q_dir).reshape(1, 1, 32),
        mx.zeros((1, 1, 8), dtype=mx.float32),
        k_per_q=2,
        top_tokens=2,
        expand_lo=0,
        expand_hi=0,
        chunk_toks=64,
    )
    mx.eval(lc)
    got_vals = sorted(np.array(lc)[:, 0].tolist())
    assert len(got_vals) == 2
    assert got_vals[0] > 80.0 and got_vals[1] > 95.0, (
        f"Cross-chunk per-chunk normalization bug! Expected [~90, ~100], got {got_vals}"
    )

    # P1-5: L > 512 on HorizonMLAAttention MUST still query L4 (via tiling) when _n_cold > 0!
    class _SpyMLAAttn(nn.Module):
        def __init__(self):
            super().__init__()
            self.num_heads = 2
            self.q_lora_rank = None
            self.kv_lora_rank = 16
            self.qk_nope_head_dim = 8
            self.qk_rope_head_dim = 8
            self.v_head_dim = 8
            self.q_head_dim = 16
            self.scale = 16 ** -0.5
            self.q_proj = nn.Linear(16, 32, bias=False)
            self.kv_a_proj_with_mqa = nn.Linear(16, 24, bias=False)
            self.kv_a_layernorm = nn.RMSNorm(16)
            self.kv_b_proj = nn.Linear(16, 32, bias=False)
            self.o_proj = nn.Linear(16, 16, bias=False)
            self.rope = nn.RoPE(8, traditional=True)

    w_mla = HorizonMLAAttention(_SpyMLAAttn())
    c_big = HorizonMLACache(16, 8, sink=4, hot_window=16, disk_path=None, dtype=mx.float32)
    c_big.update(mx.random.normal((64, 16)), mx.random.normal((64, 8)))
    assert c_big._n_cold > 0
    l4_calls: list[bool] = []
    orig_fetch = c_big.fetch_active_latents

    def _spy_fetch(*args, **kwargs):
        l4_calls.append(bool(kwargs.get("query_l4", True)))
        return orig_fetch(*args, **kwargs)

    c_big.fetch_active_latents = _spy_fetch  # type: ignore[method-assign]
    out_540 = w_mla(mx.random.normal((1, 540, 16)), cache=c_big)
    mx.eval(out_540)
    assert out_540.shape == (1, 540, 16)
    assert len(l4_calls) > 1 and all(l4_calls), f"Expected tiled query_l4=True calls for L=540, got {l4_calls}"

    # P1-6: prefill_mla_layerwise_l4 guards non-empty cache
    class _DummyMLAModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = [nn.Module()]
            self.layers[0].self_attn = w_mla

    with pytest.raises(ValueError, match="offset == 0"):
        prefill_mla_layerwise_l4(_DummyMLAModel(), mx.zeros((1, 8), dtype=mx.int32), [c_big])


def test_attach_zero_ref_cycle_and_gemma_local_softcap_skip():
    """Verify attach() creates ZERO reference cycles (weakref.ref(model) allows immediate GC even
    with cyclic GC disabled!) AND skips local/sliding-window and Gemma2 attn_logit_softcapping layers."""
    import gc
    import weakref

    from horizonkv.gqa_cache import HorizonGQAAttention

    class _DummyGQAAttn(nn.Module):
        def __init__(self, *, is_sliding: bool = False, softcap: float | None = None):
            super().__init__()
            self.n_heads = 4
            self.n_kv_heads = 2
            self.head_dim = 32
            self.scale = 32 ** -0.5
            self.q_proj = nn.Linear(64, 128, bias=False)
            self.k_proj = nn.Linear(64, 64, bias=False)
            self.v_proj = nn.Linear(64, 64, bias=False)
            self.o_proj = nn.Linear(128, 64, bias=False)
            self.rope = nn.RoPE(32)
            self.is_sliding = is_sliding
            if softcap is not None:
                self.attn_logit_softcapping = softcap

    class _DummyLayer(nn.Module):
        def __init__(self, **attn_kw):
            super().__init__()
            self.self_attn = _DummyGQAAttn(**attn_kw)

    class _DummyModel(nn.Module):
        def __init__(self, layer_specs: list[dict]):
            super().__init__()
            self.layers = [_DummyLayer(**kw) for kw in layer_specs]

        def make_cache(self):
            return [None] * len(self.layers)

    # 1. Zero reference cycle test (even with cyclic GC disabled, refcount hits 0 immediately!)
    was_gc = gc.isenabled()
    gc.disable()
    try:
        m = _DummyModel([{}])
        attach(m, hot_window=32, l2_slots=16)
        m_ref = weakref.ref(m)
        caches = m.make_cache()
        close_cache(caches)
        del caches
        del m
        assert m_ref() is None, "attach() introduced a reference cycle pinning model in VRAM!"
    finally:
        if was_gc:
            gc.enable()

    # 2. Hybrid model: skips sliding-window & attn_logit_softcapping layers, wraps full GQA layer
    hybrid = _DummyModel([
        {"is_sliding": True},
        {"softcap": 50.0},
        {},
    ])
    attach(hybrid, hot_window=32, l2_slots=16)
    assert hybrid._horizonkv_info["patched_layers"] == 1
    assert not isinstance(hybrid.layers[0].self_attn, HorizonGQAAttention)
    assert not isinstance(hybrid.layers[1].self_attn, HorizonGQAAttention)
    assert isinstance(hybrid.layers[2].self_attn, HorizonGQAAttention)
    hc = hybrid.make_cache()
    assert hc[0] is None and hc[1] is None and isinstance(hc[2], HorizonGQACache)
    close_cache(hc)

    # 3. Pure Gemma2 softcapped model: refuses to corrupt attention
    gemma2_like = _DummyModel([{"softcap": 50.0}, {"softcap": 50.0}])
    with pytest.raises(ValueError, match="softcapping"):
        attach(gemma2_like, hot_window=32, l2_slots=16)


def test_p0_9_p1_9_p1_10_cli_chat_ids_dynamic_star_export_and_lazy_sitehook(tmp_path: Path):
    """Regressions for:
      - P0-9: `hkv chat` token-ID tracking (no double-BOS, exact EOS lookahead & length truncation)
      - P1-9: `from horizonkv import *` succeeds cleanly in a subprocess with `mlx` blocked!
      - P1-10: `sitecustomize` lazy `sys.meta_path` hook does NOT eagerly import `mlx` / `mlx_lm`!
    """
    from types import SimpleNamespace
    from horizonkv.cli import (
        _encode_chat_prompt_ids,
        _plan_chat_turn_ids,
        _record_chat_turn_committed_ids,
    )

    # P0-9: Dummy tokenizer verifying no double-BOS & exact token-ID deltas across stop/length
    class _FakeTok:
        bos_token = "<bos>"
        chat_template = True

        def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
            parts = ["<bos>"]
            for m in messages:
                parts.append(f"<{m['role']}>{m['content']}<eos>")
            if add_generation_prompt:
                parts.append("<assistant>")
            return "".join(parts)

        def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
            # Map known tokens deterministically; emit 1 for BOS if add_special_tokens=True
            vocab = {"<bos>": 1, "<user>": 2, "<assistant>": 3, "<eos>": 4, "hi": 10, "ok": 11, "more": 12}
            ids: list[int] = [1] if add_special_tokens else []
            i = 0
            while i < len(text):
                matched = False
                for tok, tid in vocab.items():
                    if text.startswith(tok, i):
                        ids.append(tid)
                        i += len(tok)
                        matched = True
                        break
                if not matched:
                    ids.append(100 + ord(text[i]))
                    i += 1
            return ids

    tok = _FakeTok()
    msgs = [{"role": "user", "content": "hi"}]
    t1_ids = _encode_chat_prompt_ids(tok, msgs)
    assert t1_ids == [1, 2, 10, 4, 3], f"Unexpected BOS duplication: {t1_ids}"

    # Turn 1 finishes via EOS (`finish_reason == "stop"`), lookahead committed EOS (token 4)
    resps_stop = [
        SimpleNamespace(token=11, finish_reason=None),
        SimpleNamespace(token=4, finish_reason="stop"),
    ]
    cached_ids = _record_chat_turn_committed_ids(t1_ids, resps_stop, actual_cache_offset=len(t1_ids) + 2)
    assert cached_ids == [1, 2, 10, 4, 3, 11, 4]

    # Turn 2 extends cleanly WITHOUT duplicating EOS or injecting BOS!
    msgs.append({"role": "assistant", "content": "ok"})
    msgs.append({"role": "user", "content": "more"})
    t2_full = _encode_chat_prompt_ids(tok, msgs)
    delta2, reuse2 = _plan_chat_turn_ids(t2_full, cached_ids, cache_offset=len(cached_ids))
    assert reuse2 is True
    assert delta2 == [2, 12, 4, 3]  # ONLY `<user>more<eos><assistant>` — no duplicate EOS or BOS!

    # Turn 2 finishes via max_tokens (`finish_reason == "length"`): no EOS committed, last token kept!
    resps_len = [
        SimpleNamespace(token=11, finish_reason=None),
        SimpleNamespace(token=10, finish_reason="length"),
    ]
    cached_ids = _record_chat_turn_committed_ids(
        cached_ids + delta2, resps_len, actual_cache_offset=len(cached_ids) + len(delta2) + 2
    )
    assert cached_ids[-2:] == [11, 10]
    msgs.append({"role": "assistant", "content": "okhi"})
    msgs.append({"role": "user", "content": "hi"})
    t3_full = _encode_chat_prompt_ids(tok, msgs)
    delta3, reuse3 = _plan_chat_turn_ids(t3_full, cached_ids, cache_offset=len(cached_ids))
    assert reuse3 is True
    assert delta3 == [4, 2, 10, 4, 3]  # inserts missing <eos> cleanly without dropping token 10!

    # P1-9: Subprocess with `mlx` completely blocked MUST succeed on `from horizonkv import *`!
    block_mlx_code = (
        "import sys; "
        "sys.modules['mlx'] = None; "
        "sys.modules['mlx.core'] = None; "
        "sys.modules['mlx.nn'] = None; "
        "ns = {}; "
        "exec('from horizonkv import *', ns); "
        "assert '__version__' in ns; "
        "assert 'attach' not in ns; "
        "assert 'TorchHorizonMLACache' in ns; "
        "assert 'TorchHorizonMLASession' in ns; "
        "assert 'wrap_hf_deepseek_mla' in ns; "
        "print('STAR_IMPORT_NO_MLX_OK')"
    )
    proc_star = subprocess.run(
        [sys.executable, "-c", block_mlx_code],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "STAR_IMPORT_NO_MLX_OK" in proc_star.stdout

    # P1-10: `hkv wrap` sitecustomize MUST NOT eagerly import `mlx` or `mlx_lm` at startup!
    wrap_env = build_wrap_env(nvme_dir=tmp_path / "lazy_nvme")
    lazy_probe = (
        "import sys; "
        "assert 'mlx' not in sys.modules, 'sitecustomize eagerly imported mlx!'; "
        "assert 'mlx.core' not in sys.modules, 'sitecustomize eagerly imported mlx.core!'; "
        "assert 'mlx_lm' not in sys.modules, 'sitecustomize eagerly imported mlx_lm!'; "
        "print('LAZY_SITEHOOK_OK')"
    )
    proc_lazy = subprocess.run(
        [sys.executable, "-c", lazy_probe],
        env=wrap_env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "LAZY_SITEHOOK_OK" in proc_lazy.stdout

    # hkv info: requires BOTH mlx AND mlx_lm to mark MLX adapters [OK], and documents Linux POSIX_FADV_DONTNEED
    info_txt = format_info()
    assert "POSIX_FADV_DONTNEED" in info_txt
    assert "O(T) NVMe" in info_txt
    info_no_mlxlm = (
        "import sys; sys.modules['mlx_lm'] = None; "
        "from horizonkv.cli import format_info; "
        "txt = format_info(); "
        "assert '1. MLX Standard GQA   [UNAVAILABLE]' in txt, txt; "
        "assert '4. MLX Latent MLA     [UNAVAILABLE]' in txt, txt; "
        "print('INFO_MLX_LM_GATE_OK')"
    )
    proc_info = subprocess.run(
        [sys.executable, "-c", info_no_mlxlm],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "INFO_MLX_LM_GATE_OK" in proc_info.stdout


# ---------------------------------------------------------------------------
# Test 5: HorizonKV v0.3.0 Breakthrough A (Staggered Async NVMe Prefetch) &
#         Breakthrough B (Higham-Certified Double-Sided QBox Branch-and-Bound)
# ---------------------------------------------------------------------------


def test_qwen4_certified_qbox_bit_exact_and_causal(tmp_path: Path):
    """Prove Certified-QBox returns 100.000% bit-exact top-k parity, prunes super-boxes, and has 0.0 causality delta."""
    from types import SimpleNamespace

    qwen4_layers = pytest.importorskip("mlx_lm.models.qwen4_exp.layers")
    from palimpsest.mlx_x0.qwen4_hkv import HorizonQwen4Attention, HorizonQwen4LayerCache

    mx.random.seed(20260301)
    rng = np.random.default_rng(20260301)
    args = SimpleNamespace(
        num_attention_heads=4,
        num_key_value_heads=1,
        head_dim=64,
        hidden_size=64,
        partial_rotary_factor=0.5,
        rope_theta=1e6,
        indexer_n_heads=4,
        indexer_head_dim=32,
        indexer_kv_heads=1,
        indexer_budget=2048,  # block_topk = 512
        indexer_compress_ratio=4,
        rms_norm_eps=1e-6,
        sparse_attention=True,
        sparse_prefill_min_context=32768,
        sparse_prefill_fused=True,
    )
    attn = HorizonQwen4Attention(qwen4_layers.Attention(args), use_certified_qbox=True)
    attn.set_dtype(mx.bfloat16)
    attn.eval()
    mx.eval(attn.parameters())

    n_sboxes = 300
    sb_sz = 64
    tail_blks = 7  # exercise non-zero _sbox_tail alongside 300 complete super-boxes!
    n_blks = n_sboxes * sb_sz + tail_blks  # 19,207 blocks = 76,828 tokens
    Di = args.indexer_head_dim
    r = args.indexer_compress_ratio
    D = args.head_dim

    cache = HorizonQwen4LayerCache(
        n_kv_heads=args.num_key_value_heads,
        head_dim=D,
        idx_dim=Di,
        compress_ratio=r,
        disk_path=tmp_path / "cert_qbox_L00",
        hot_window=64,
    )
    try:
        # Build topic-clustered super-box keys (realistic local coherence) + 20 hot topic super-boxes
        centers = rng.standard_normal((n_sboxes + 1, Di)).astype(np.float32)
        centers /= np.linalg.norm(centers, axis=-1, keepdims=True) + 1e-8
        centers *= 2.0

        # Plant 4 distinct query-box target directions across 10 super-boxes each (640 > 512 top-k blocks!)
        q_dirs = rng.standard_normal((4, Di)).astype(np.float32)
        q_dirs /= np.linalg.norm(q_dirs, axis=-1, keepdims=True) + 1e-8
        q_dirs *= 2.5
        for qb_i in range(4):
            for m in range(10):
                sb_target = 10 + qb_i * 65 + m * 6
                centers[sb_target] = q_dirs[qb_i]

        # Populate all 19,207 blocks in 3 fast chunks (<0.5s total!)
        blk_chunk = 6400
        for b0 in range(0, n_blks, blk_chunk):
            b1 = min(b0 + blk_chunk, n_blks)
            cnt = b1 - b0
            sb_ids = np.arange(b0, b1) // sb_sz
            idx_np = centers[sb_ids] + (rng.standard_normal((cnt, Di)).astype(np.float32) * 0.08)
            k_np = (rng.standard_normal((1, 1, cnt * r, D)) * 0.25).astype(np.float32)
            v_np = (rng.standard_normal((1, 1, cnt * r, D)) * 0.25).astype(np.float32)
            cache.append_blocks(
                mx.array(k_np, dtype=mx.bfloat16),
                mx.array(v_np, dtype=mx.bfloat16),
                mx.array(idx_np[None], dtype=mx.bfloat16),
            )
        assert cache.n_sboxes == n_sboxes
        assert cache._sbox_tail_n == tail_blks
        assert cache.n_blocks == n_blks
        cache.offset = n_blks * r
        cache.update_hot(
            mx.zeros((1, 1, 64, D), dtype=mx.bfloat16),
            mx.zeros((1, 1, 64, D), dtype=mx.bfloat16),
            cache.offset,
        )

        # 1. Direct _score_indexer_streaming bit-exact parity (pruned Certified-QBox vs brute-force)
        S = 128
        q_coherent = np.zeros((1, args.indexer_n_heads, S, Di), dtype=np.float32)
        for qb_i in range(4):
            q_coherent[0, :, qb_i * 32 : (qb_i + 1) * 32, :] = (
                q_dirs[qb_i][None, None, :] + rng.standard_normal((args.indexer_n_heads, 32, Di)).astype(np.float32) * 0.1
            )
        q_mx = mx.array(q_coherent, dtype=mx.float32)

        attn.use_certified_qbox = False
        ids_ref, best_ref = attn._score_indexer_streaming(attn._orig.indexer, q_mx, cache, cache.offset, S=S)

        attn.use_certified_qbox = True
        ids_qbox, best_qbox = attn._score_indexer_streaming(attn._orig.indexer, q_mx, cache, cache.offset, S=S)

        assert attn._qbox_calls == 1
        assert attn._qbox_sboxes_total == n_sboxes
        assert attn._qbox_sboxes_pruned > 50, (
            f"Expected substantial Certified-QBox pruning, got {attn._qbox_sboxes_pruned}/{n_sboxes}"
        )

        ids_ref_np = np.array(ids_ref[0], dtype=np.int32)
        ids_qb_np = np.array(ids_qbox[0], dtype=np.int32)
        best_ref_np = np.array(best_ref[0], dtype=np.float32)
        best_qb_np = np.array(best_qbox[0], dtype=np.float32)
        np.testing.assert_array_equal(ids_qb_np, ids_ref_np)
        np.testing.assert_allclose(best_qb_np, best_ref_np, atol=1e-5, rtol=1e-6)

        # 2. Also verify >65% surviving streaming fallback branch gives 100.000% bit-exact parity!
        q_wide = mx.array(rng.standard_normal((1, args.indexer_n_heads, S, Di)).astype(np.float32) * 3.0)
        attn.use_certified_qbox = False
        ids_w_ref, best_w_ref = attn._score_indexer_streaming(attn._orig.indexer, q_wide, cache, cache.offset, S=S)
        attn.use_certified_qbox = True
        ids_w_qb, best_w_qb = attn._score_indexer_streaming(attn._orig.indexer, q_wide, cache, cache.offset, S=S)
        assert attn._qbox_calls == 2
        np.testing.assert_array_equal(np.array(ids_w_qb[0], dtype=np.int32), np.array(ids_w_ref[0], dtype=np.int32))
        np.testing.assert_allclose(
            np.array(best_w_qb[0], dtype=np.float32), np.array(best_w_ref[0], dtype=np.float32), atol=1e-5, rtol=1e-6
        )

        # 3. End-to-end strict suffix-invariance causality (prefix_delta == 0.0 when mutating tokens 32..127!)
        #    AND bit-exact end-to-end attention output parity vs brute-force!
        start = mx.random.normal((1, 32, args.hidden_size)).astype(mx.bfloat16)
        suf_a = mx.random.normal((1, 96, args.hidden_size)).astype(mx.bfloat16)
        suf_b = mx.random.normal((1, 96, args.hidden_size)).astype(mx.bfloat16)
        x_a = mx.concatenate([start, suf_a], axis=1)
        x_b = mx.concatenate([start, suf_b], axis=1)

        snap_a = cache.snapshot()
        snap_b = cache.snapshot()
        snap_ref = cache.snapshot()
        try:
            attn.use_certified_qbox = True
            ya = np.array(attn(x_a, cache=snap_a)[0].astype(mx.float32))
            yb = np.array(attn(x_b, cache=snap_b)[0].astype(mx.float32))
            attn.use_certified_qbox = False
            y_ref = np.array(attn(x_a, cache=snap_ref)[0].astype(mx.float32))

            prefix_delta = float(np.max(np.abs(ya[:32] - yb[:32])))
            assert prefix_delta == 0.0, f"Certified-QBox causality violation: prefix_delta={prefix_delta}"
            full_delta = float(np.max(np.abs(ya - y_ref)))
            assert full_delta == 0.0, f"Certified-QBox vs brute-force output delta={full_delta}"
        finally:
            snap_a.close()
            snap_b.close()
            snap_ref.close()
    finally:
        cache.close()


def test_qwen4_staggered_async_prefetch_correctness_and_safety(tmp_path: Path):
    """Prove staggered phases (<=1 refresh/step), async prefetch hits, zero dropped tokens, and clean _drain_prefetch."""
    from types import SimpleNamespace

    qwen4_layers = pytest.importorskip("mlx_lm.models.qwen4_exp.layers")
    from palimpsest.mlx_x0.qwen4_hkv import (
        HorizonQwen4LayerCache,
        close_qwen4_cache,
        load_qwen4_session,
        make_qwen4_horizonkv_cache,
        patch_qwen4_with_horizonkv,
        qwen4_cache_stats,
        save_qwen4_session,
    )

    mx.random.seed(20260302)
    text_args = SimpleNamespace(
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        hidden_size=32,
        partial_rotary_factor=0.5,
        rope_theta=1e6,
        indexer_n_heads=2,
        indexer_head_dim=16,
        indexer_kv_heads=1,
        indexer_budget=64,  # block_topk = 16 -> Case B activates right after 64 tokens!
        indexer_compress_ratio=4,
        rms_norm_eps=1e-6,
        sparse_attention=True,
        sparse_prefill_min_context=32768,
        sparse_prefill_fused=False,
    )

    class _TinyQwen4Layer(nn.Module):
        def __init__(self):
            super().__init__()
            self.layer_type = "full_attention"
            self.ple = None
            self.self_attn = qwen4_layers.Attention(text_args)

        def __call__(self, x: mx.array, cache: Any) -> mx.array:
            return x + self.self_attn(x, cache=cache)

    class _TinyQwen4Model(nn.Module):
        def __init__(self, n_layers: int = 10):
            super().__init__()
            self.args = SimpleNamespace(text=text_args)
            self.layers = [_TinyQwen4Layer() for _ in range(n_layers)]

        def __call__(self, x: mx.array, caches: list[Any]) -> mx.array:
            h = x
            for layer, c in zip(self.layers, caches):
                h = layer(h, cache=c)
            return h

    model = _TinyQwen4Model(n_layers=10)
    model.set_dtype(mx.bfloat16)
    model.eval()
    mx.eval(model.parameters())
    assert patch_qwen4_with_horizonkv(model) == 10

    caches = make_qwen4_horizonkv_cache(
        model,
        disk_dir=tmp_path / "stagger_nvme",
        hot_window=64,
        refresh_interval=10,
        async_prefetch=True,
    )
    try:
        # 1. Verify exact staggered initial phases 0..9 across 10 full-attention layers
        assert [c.refresh_phase for c in caches] == list(range(10))

        # Prefill S=128 (<=256 -> Case C primes _dec_k/_dec_v with forward-staggered _dec_age = -(phase % 10)!)
        # Forward staggering guarantees zero premature eviction of prompt-primed blocks during steps 0..ri-1,
        # then staggers <=1 layer/step cleanly from step ri onward!
        x_pre = mx.random.normal((1, 128, text_args.hidden_size)).astype(mx.bfloat16)
        y_pre = model(x_pre, caches)
        mx.eval(y_pre)
        assert [c._dec_age for c in caches] == [-i for i in range(10)]

        # 2. Decode 45 single-token steps: assert ZERO premature refreshes during steps 0..9,
        #    AT MOST 1 refresh on ANY step across all 45 steps, and 100% async_prefetch_hits!
        max_refreshes_on_any_step = 0
        for step in range(45):
            before = [c._refresh_count for c in caches]
            x_tok = mx.random.normal((1, 1, text_args.hidden_size)).astype(mx.bfloat16)
            y_tok = model(x_tok, caches)
            mx.eval(y_tok)
            after = [c._refresh_count for c in caches]
            step_refreshes = sum(a - b for a, b in zip(after, before))
            if step < 10:
                assert step_refreshes == 0, f"Premature refresh on step {step} before ri=10!"
            max_refreshes_on_any_step = max(max_refreshes_on_any_step, step_refreshes)

            # Verify no dropped newly-generated token on whichever layer consumed an async prefetch!
            for c, b_cnt, a_cnt in zip(caches, before, after):
                if a_cnt > b_cnt:
                    assert c._dec_max_pos == c.offset - 1
                    assert c._dec_k is not None and c.hot_k is not None
                    # The very latest generated token MUST be bit-exact at the end of _dec_k and _dec_v!
                    np.testing.assert_array_equal(
                        np.array(c._dec_k[0, :, -1, :].astype(mx.float32)),
                        np.array(c.hot_k[0, :, -1, :].astype(mx.float32)),
                    )
                    np.testing.assert_array_equal(
                        np.array(c._dec_v[0, :, -1, :].astype(mx.float32)),
                        np.array(c.hot_v[0, :, -1, :].astype(mx.float32)),
                    )

        assert max_refreshes_on_any_step <= 1, (
            f"Staggered refresh violated: max_refreshes_on_any_step={max_refreshes_on_any_step}"
        )
        st = qwen4_cache_stats(caches)
        assert st["refresh_count"] == 35
        assert st["async_prefetch_hits"] == 35
        assert st["async_prefetch_wait_ms"] >= 0.0

        # 3. Verify zero dropped tokens across ALL 4 mod-r alignments (kv_len % 4 in {0, 1, 2, 3})
        #    using refresh_interval=3 (coprime to r=4) on layer 0!
        c_align = HorizonQwen4LayerCache(
            n_kv_heads=1,
            head_dim=16,
            idx_dim=16,
            compress_ratio=4,
            disk_path=tmp_path / "align_L00",
            hot_window=32,
            refresh_interval=3,
            refresh_phase=0,
            async_prefetch=True,
        )
        try:
            mx.eval(model.layers[0](mx.random.normal((1, 80, text_args.hidden_size)).astype(mx.bfloat16), cache=c_align))
            seen_mods: set[int] = set()
            for _ in range(20):
                prev_hits = c_align._async_prefetch_hits
                mx.eval(model.layers[0](mx.random.normal((1, 1, text_args.hidden_size)).astype(mx.bfloat16), cache=c_align))
                if c_align._async_prefetch_hits > prev_hits:
                    seen_mods.add(c_align.offset % 4)
                    # Verify last 4 tokens (covering any partial block + newly flushed block!) match hot_k/hot_v!
                    dec_last4_k = np.array(c_align._dec_k[0, :, -4:, :].astype(mx.float32))
                    hot_last4_k = np.array(c_align.hot_k[0, :, -4:, :].astype(mx.float32))
                    # Exact current token is stitched directly from hot_k (0.0 diff); prior tokens <= int8 quant tol
                    np.testing.assert_array_equal(dec_last4_k[:, -1, :], hot_last4_k[:, -1, :])
                    np.testing.assert_allclose(dec_last4_k, hot_last4_k, atol=5e-2, rtol=5e-2)
            assert seen_mods == {0, 1, 2, 3}, f"Did not test all mod-4 alignments: {seen_mods}"
        finally:
            c_align.close()

        # 4. Verify _prefetch_decode_blocks_cpu on the n_sboxes > 400 Super-Box branch!
        c_sbox = HorizonQwen4LayerCache(
            n_kv_heads=1, head_dim=16, idx_dim=16, compress_ratio=4, disk_path=None, hot_window=32
        )
        rng_sb = np.random.default_rng(77)
        nb_sb = 405 * 64 + 5  # 405 super-boxes (> 400) + 5 tail blocks
        c_sbox.append_blocks(
            mx.zeros((1, 1, nb_sb * 4, 16), dtype=mx.bfloat16),
            mx.zeros((1, 1, nb_sb * 4, 16), dtype=mx.bfloat16),
            mx.array(rng_sb.standard_normal((1, nb_sb, 16)).astype(np.float32), dtype=mx.bfloat16),
        )
        assert c_sbox.n_sboxes == 405 and c_sbox._sbox_tail_n == 5
        recs_sb, _pf_ublks, pf_nb, pf_off, pf_ms = c_sbox._prefetch_decode_blocks_cpu(
            rng_sb.standard_normal((2, 16)).astype(np.float32),
            nb_sb * 4 - 1,
            c_sbox.n_blocks,
            c_sbox.n_sboxes,
            c_sbox._sbox_tail[: c_sbox._sbox_tail_n].copy(),
            4,
            16,
            1.0 / math.sqrt(16),
        )
        assert pf_nb == nb_sb and pf_off == nb_sb * 4 - 1 and pf_ms >= 0.0
        assert recs_sb.shape[0] >= 16
        c_sbox.close()

        # 5. Verify unprimed Case B initial prime (after S > 256 prefill leaving _dec_k=None)
        #    also immediately staggers all 10 layers to <=1 refresh per step from step 1 onward!
        c_unprimed = make_qwen4_horizonkv_cache(
            model,
            disk_dir=tmp_path / "unprimed_nvme",
            hot_window=64,
            refresh_interval=10,
            async_prefetch=True,
        )
        try:
            mx.eval(model(mx.random.normal((1, 260, text_args.hidden_size)).astype(mx.bfloat16), c_unprimed))
            assert all(c._dec_k is None for c in c_unprimed)
            # Step 0 does initial Case B prime (forward-staggered -phase); Steps 1..35 MUST have <=1 refresh/step & 100% async hits!
            mx.eval(model(mx.random.normal((1, 1, text_args.hidden_size)).astype(mx.bfloat16), c_unprimed))
            max_unprimed_step = 0
            for _ in range(35):
                b_u = [c._refresh_count for c in c_unprimed]
                mx.eval(model(mx.random.normal((1, 1, text_args.hidden_size)).astype(mx.bfloat16), c_unprimed))
                a_u = [c._refresh_count for c in c_unprimed]
                max_unprimed_step = max(max_unprimed_step, sum(a - b for a, b in zip(a_u, b_u)))
            assert max_unprimed_step <= 1
            assert qwen4_cache_stats(c_unprimed)["async_prefetch_hits"] == 26
        finally:
            close_qwen4_cache(c_unprimed)

        # 6. Verify clean _drain_prefetch() on snapshot(), save_qwen4_session(), S > 1 (Case C), and close()!
        #    Note: after 40 steps with ri=10, exactly one layer has a pending prefetch right now!
        assert any(c._pending_prefetch is not None for c in caches)

        # 5a. snapshot() drains pending prefetch cleanly
        snaps = [c.snapshot() for c in caches]
        assert all(c._pending_prefetch is None for c in caches)
        assert all(s._pending_prefetch is None for s in snaps)
        mx.eval(model(mx.random.normal((1, 1, text_args.hidden_size)).astype(mx.bfloat16), snaps))
        close_qwen4_cache(snaps)

        # Advance 1 step so a pending prefetch is active again, then test save_qwen4_session() + load_qwen4_session()
        mx.eval(model(mx.random.normal((1, 1, text_args.hidden_size)).astype(mx.bfloat16), caches))
        assert any(c._pending_prefetch is not None for c in caches)
        sess_dir = save_qwen4_session(caches, tmp_path / "stagger_session", model_id="tiny-qwen4")
        assert all(c._pending_prefetch is None for c in caches)

        reloaded = load_qwen4_session(sess_dir, refresh_interval=10, expected_model_id="tiny-qwen4")
        try:
            assert [c.refresh_phase for c in reloaded] == list(range(10))
            for _ in range(12):
                mx.eval(model(mx.random.normal((1, 1, text_args.hidden_size)).astype(mx.bfloat16), reloaded))
            assert qwen4_cache_stats(reloaded)["async_prefetch_hits"] > 0
        finally:
            close_qwen4_cache(reloaded)

        # Advance 1 step so a pending prefetch is active, then send S > 1 (Case C) -> drains cleanly!
        mx.eval(model(mx.random.normal((1, 1, text_args.hidden_size)).astype(mx.bfloat16), caches))
        assert any(c._pending_prefetch is not None for c in caches)
        mx.eval(model(mx.random.normal((1, 8, text_args.hidden_size)).astype(mx.bfloat16), caches))
        assert all(c._pending_prefetch is None for c in caches)

        # Advance ri=10 steps after Case C so layer 0 submits a pending prefetch right when close() runs!
        for _ in range(10):
            mx.eval(model(mx.random.normal((1, 1, text_args.hidden_size)).astype(mx.bfloat16), caches))
        assert any(c._pending_prefetch is not None for c in caches)
    finally:
        close_qwen4_cache(caches)
    assert all(c._pending_prefetch is None for c in caches)



def test_qwen4_v030_p0_p1_regressions(tmp_path: Path) -> None:
    """Regressions for P0-5 (n_blocks==0 guard), P1-2 (unique flush phases), P1-3 (in-place save), P1-4 (re-stagger)."""
    import json
    import math
    import types
    import mlx.core as mx
    from palimpsest.mlx_x0.qwen4_hkv import (
        HorizonQwen4Attention,
        HorizonQwen4LayerCache,
        close_qwen4_cache,
        load_qwen4_session,
        make_qwen4_horizonkv_cache,
        patch_qwen4_with_horizonkv,
        save_qwen4_session,
    )

    text_args = types.SimpleNamespace(
        hidden_size=32,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        indexer_n_heads=2,
        indexer_head_dim=16,
        indexer_compress_ratio=4,
        indexer_block_topk=8,
        indexer_token_budget=16,  # small budget (< 64) to exercise P0-5!
    )

    class _FakeRoPE:
        def __call__(self, x, offset=0):
            return x

    class _FakeIndexer:
        def __init__(self):
            self.n_heads = text_args.indexer_n_heads
            self.head_dim = text_args.indexer_head_dim
            self.compress_ratio = text_args.indexer_compress_ratio
            self.block_topk = text_args.indexer_block_topk
            self.token_budget = text_args.indexer_token_budget
            self.rope = _FakeRoPE()
            self.block_rope = _FakeRoPE()
            self.q_layernorm = lambda x: x
            self.k_layernorm = lambda x: x
            self.w = mx.random.normal((text_args.hidden_size, (self.n_heads + 1) * self.head_dim)).astype(mx.bfloat16) * 0.1

        def index_qk_proj(self, x):
            return x @ self.w

    class _FakeAttn:
        def __init__(self):
            self.n_heads = text_args.num_attention_heads
            self.n_kv_heads = text_args.num_key_value_heads
            self.head_dim = text_args.head_dim
            self.scale = 1.0 / math.sqrt(self.head_dim)
            self.training = False
            self.sparse_prefill_fused = False
            self.indexer = _FakeIndexer()
            self.rope = _FakeRoPE()
            self.q_norm = lambda x: x
            self.k_norm = lambda x: x
            self.wq = mx.random.normal((text_args.hidden_size, 2 * self.n_heads * self.head_dim)).astype(mx.bfloat16) * 0.1
            self.wk = mx.random.normal((text_args.hidden_size, self.n_kv_heads * self.head_dim)).astype(mx.bfloat16) * 0.1
            self.wv = mx.random.normal((text_args.hidden_size, self.n_kv_heads * self.head_dim)).astype(mx.bfloat16) * 0.1
            self.wo = mx.random.normal((self.n_heads * self.head_dim, text_args.hidden_size)).astype(mx.bfloat16) * 0.1

        def q_proj(self, x):
            return x @ self.wq

        def k_proj(self, x):
            return x @ self.wk

        def v_proj(self, x):
            return x @ self.wv

        def o_proj(self, x):
            return x @ self.wo

    class _TinyModel:
        def __init__(self, n_layers: int = 6):
            self.args = types.SimpleNamespace(text=text_args)
            self.layers = [
                types.SimpleNamespace(layer_type="full_attention", self_attn=_FakeAttn(), ple=None)
                for _ in range(n_layers)
            ]

    m = _TinyModel(6)
    patch_qwen4_with_horizonkv(m)
    assert all(l.self_attn.use_certified_qbox is False for l in m.layers)

    # 1. P0-5: token_budget=16 < 64 with S==1 decode must never crash on n_blocks == 0
    c_small = make_qwen4_horizonkv_cache(m, disk_dir=tmp_path / "small_b", hot_window=64, refresh_interval=8, async_prefetch=True)
    try:
        for _ in range(24):
            x = mx.random.normal((1, 1, text_args.hidden_size)).astype(mx.bfloat16)
            for lyr, c in zip(m.layers, c_small):
                x = lyr.self_attn(x, cache=c)
            mx.eval(x)
        # P1-2: Unique flush phases across layers
        assert [c.flush_phase for c in c_small] == list(range(6))

        # 2. P1-3: Saving in-place to disk_dir must disable _unlink_on_close so close() preserves files!
        inplace_dir = tmp_path / "small_b"
        save_qwen4_session(c_small, inplace_dir, model_id="tiny-reg")
    finally:
        close_qwen4_cache(c_small)

    assert (inplace_dir / "L00.kv").exists(), "In-place save_qwen4_session lost .kv file on close()!"
    assert (inplace_dir / "meta.json").exists()

    # 3. P1-4: Mid-decode reload with all dec_age == 0 across layers must re-stagger automatically
    meta_p = inplace_dir / "meta.json"
    meta_d = json.loads(meta_p.read_text())
    for lm in meta_d["layers"]:
        lm["dec_age"] = 0
    meta_p.write_text(json.dumps(meta_d))
    reloaded = load_qwen4_session(inplace_dir, refresh_interval=12, expected_model_id="tiny-reg")
    try:
        ages = [c._dec_age for c in reloaded]
        assert len(set(ages)) > 1, f"Loaded mid-decode session stayed lock-step unstaggered: {ages}"
    finally:
        close_qwen4_cache(reloaded)


def _make_mini_gqa_model(n_layers: int = 2) -> nn.Module:
    class _MiniGQAAttn(nn.Module):
        def __init__(self, dim: int = 64, n_heads: int = 4, n_kv_heads: int = 2, head_dim: int = 16):
            super().__init__()
            self.n_heads = n_heads
            self.n_kv_heads = n_kv_heads
            self.head_dim = head_dim
            self.scale = head_dim ** -0.5
            self.q_proj = nn.Linear(dim, n_heads * head_dim, bias=False)
            self.k_proj = nn.Linear(dim, n_kv_heads * head_dim, bias=False)
            self.v_proj = nn.Linear(dim, n_kv_heads * head_dim, bias=False)
            self.o_proj = nn.Linear(n_heads * head_dim, dim, bias=False)
            self.rope = nn.RoPE(head_dim)

    class _MiniGQALayer(nn.Module):
        def __init__(self):
            super().__init__()
            self.self_attn = _MiniGQAAttn()

    class _MiniGQAModel(nn.Module):
        def __init__(self, count: int):
            super().__init__()
            self.layers = [_MiniGQALayer() for _ in range(count)]

        def __call__(self, x, cache=None):
            for layer, c in zip(self.layers, cache):
                x = layer.self_attn(x, cache=c)
            return x

    return _MiniGQAModel(n_layers)


def _oracle_dropped_per_group(st: Any, total_tokens: int) -> list[int]:
    """Independent ground-truth retained-position oracle matching Issue #3's formula."""
    ring_s = set(st.ring_pos.tolist()) if st.ring_pos.shape[0] > 0 else set()
    med_s = set(st.med_pos.tolist()) if (st.W_med > 0 and st.med_pos.shape[0] > 0) else set()
    sink_s = set(range(st.n_sink))
    out: list[int] = []
    for g in range(st.n_kv):
        if st.l4_archives[g] is not None:
            out.append(0)
            continue
        gpu_g = set(sink_s) | ring_s | med_s
        if st.K_ep_g[g] > 0:
            gpu_g |= {p for p in st.ep_pos[g].tolist() if p >= 0}
        if st.K_hh_g[g] > 0:
            gpu_g |= {p for p in st.hh_pos[g].tolist() if p >= 0}
        out.append(total_tokens - len(gpu_g))
    return out


def test_gqa_dropped_kv_issue_3_reproduction(tmp_path: Path):
    """Exact Issue #3 repro: group 0 archived (0 dropped), group 1 unarchived (3,324 dropped)."""
    T, C, D, NQ, NKV = 4096, 256, 64, 4, 2
    cache = HorizonGQACache(
        NQ, NKV, D, l4_mask=[True, False],
        disk_dir=tmp_path / "issue3_repro", state_dtype=mx.float32,
    )
    try:
        st = cache.layer_state
        rng = np.random.default_rng(0)
        rand = lambda n: mx.array(rng.standard_normal((n, C, D)).astype(np.float32))
        for _ in range(T // C):
            q, k, v = rand(NQ), rand(NKV), rand(NKV)
            mx.eval(st.forward_chunk(q, k, q, k, v, query_l4=False), *st.eval_tensors())

        expected_gone = []
        for g in range(NKV):
            gpu = set(range(st.n_sink)) | set(np.array(st.ring_pos).tolist())
            gpu |= {p for p in np.array(st.ep_pos[g]).tolist() if p >= 0}
            arch = st.l4_archives[g]
            l4 = arch.all_positions() if arch else set()
            expected_gone.append(T - len(gpu | l4))

        assert expected_gone == [0, 3324]
        assert cache.archived_kv_groups() == 1
        assert cache.unarchived_kv_groups() == 1
        assert cache.dropped_kv_tokens_per_group() == expected_gone
        assert cache.dropped_kv_tokens() == 3324

        stats = cache_stats([cache])
        assert stats["dropped_kv_tokens"] == 3324
        assert stats["unarchived_kv_groups"] == 1
    finally:
        close_cache([cache])


def test_attach_default_l4_coverage(tmp_path: Path):
    """Omitting `l4_frac` defaults to 0.50: half of GQA (layer, KV group) pairs drop evicted KV."""
    m = _make_mini_gqa_model(n_layers=2)
    attach(m, nvme_dir=tmp_path / "default_frac", hot_window=16, l2_slots=8)
    cs = m.make_cache()
    try:
        x = mx.random.normal((1, 64, 64)).astype(mx.bfloat16)
        mx.eval(m(x, cache=cs), *[t for c in cs for t in c.state])
        st = cache_stats(cs)
        assert st["unarchived_kv_groups"] == 2
        # 64 tokens, sink=4, W=16 => 44 promoted non-sink tokens per group; 8 kept in L2 => 36 dropped per unarchived pair
        assert st["dropped_kv_tokens"] == 2 * (64 - 4 - 16 - 8)
    finally:
        close_cache(cs)


def test_gqa_dropped_kv_fraction_extremes(tmp_path: Path):
    """Verify l4_frac=1.0, l4_frac=0.0, no-L2, sink=0, and HH-only drop accounting."""
    from palimpsest.mlx_x0.engine import X0Config, X0LayerState, make_default_layer_params

    def _run_frac(l4_frac: float) -> dict:
        m = _make_mini_gqa_model(n_layers=2)
        attach(m, nvme_dir=tmp_path / f"frac_{l4_frac}", hot_window=16, l2_slots=8, l4_frac=l4_frac)
        cs = m.make_cache()
        try:
            x = mx.random.normal((1, 64, 64)).astype(mx.bfloat16)
            mx.eval(m(x, cache=cs), *[t for c in cs for t in c.state])
            return cache_stats(cs)
        finally:
            close_cache(cs)

    st_full = _run_frac(1.0)
    assert st_full["unarchived_kv_groups"] == 0
    assert st_full["dropped_kv_tokens"] == 0

    st_zero = _run_frac(0.0)
    assert st_zero["unarchived_kv_groups"] == 4
    assert st_zero["dropped_kv_tokens"] == 4 * (64 - 4 - 16 - 8)

    # K_ep=0, K_hh=0, l4_mask=[False]
    c_nol2 = HorizonGQACache(
        2, 1, 32, hot_window=16, sink=4, k_ep=0, k_hh=0, l4_mask=[False], state_dtype=mx.float32
    )
    try:
        st0 = c_nol2.layer_state
        for _ in range(4):
            q = mx.random.normal((2, 16, 32))
            k = mx.random.normal((1, 16, 32))
            v = mx.random.normal((1, 16, 32))
            mx.eval(st0.forward_chunk(q, k, q, k, v), *st0.eval_tensors())
        assert c_nol2.dropped_kv_tokens_per_group() == [64 - 4 - 16]
        assert c_nol2.dropped_kv_tokens() == 44
    finally:
        close_cache([c_nol2])

    # sink=0 and HH-only bank
    params = make_default_layer_params(1, 2, 1, 32)[0]
    params.delta_scale = 0.0
    cfg_hh = X0Config(
        w_per_layer=[16], k_ep_per_layer=[[0]], k_hh_per_layer=[[6]],
        sink=0, nov_mode="none", ep_score_mode="nov_only", use_delta=False, use_sharp=False,
        state_dtype=mx.float32, l2_bits=8, decode_slack=0,
    )
    st_hh = X0LayerState(params, 2, 1, 32, W=16, K_ep=[0], K_hh=[6], cfg=cfg_hh, l4_mask=[False])
    mx.eval(st_hh.forward_chunk(
        mx.random.normal((2, 40, 32)), mx.random.normal((1, 40, 32)),
        mx.random.normal((2, 40, 32)), mx.random.normal((1, 40, 32)),
        mx.random.normal((1, 40, 32)),
    ), *st_hh.eval_tensors())
    assert st_hh.dropped_kv_tokens_per_group() == _oracle_dropped_per_group(st_hh, 40)
    assert st_hh.dropped_kv_tokens() == 40 - 16 - 6


def test_gqa_dropped_kv_medium_and_decode_slack():
    """Verify dropped-KV count matches the independent oracle at every transition
    across L1_hot, L1_med, first L2 overflow, last decode-slack step, and post-slack eviction."""
    from palimpsest.mlx_x0.engine import X0Config, X0LayerState, make_default_layer_params

    params = make_default_layer_params(1, 4, 2, 32)[0]
    params.delta_scale = 0.0
    cfg_med = X0Config(
        w_per_layer=[16], w_med=12, k_ep_per_layer=[[6, 0]], k_hh_per_layer=[[4, 0]],
        sink=4, nov_mode="none", ep_score_mode="nov_only", use_delta=False, use_sharp=False,
        state_dtype=mx.float32, l2_bits=8, decode_slack=4,
    )
    st = X0LayerState(params, 4, 2, 32, W=16, K_ep=[6, 0], K_hh=[4, 0], cfg=cfg_med, l4_mask=[False, False])

    # Cover: <= SINK+W (20), == SINK+W+W_med (32), first promotion (36),
    # slack steps 1..4 (37..40), post-slack eviction (41), and a second slack cycle
    # past SINK+W+W_med+K_ep+K_hh (42) so group 0 overflows L2 and drops too.
    chunk_schedule = (16, 4, 12, 4) + (1,) * 16
    for ch in chunk_schedule:
        mx.eval(st.forward_chunk(
            mx.random.normal((4, ch, 32)), mx.random.normal((2, ch, 32)),
            mx.random.normal((4, ch, 32)), mx.random.normal((2, ch, 32)),
            mx.random.normal((2, ch, 32)),
        ), *st.eval_tensors())
        expected = _oracle_dropped_per_group(st, st.t)
        assert st.dropped_kv_tokens_per_group() == expected, f"mismatch at t={st.t}: {expected}"
    assert st.dropped_kv_tokens_per_group()[0] > 0
    assert st.dropped_kv_tokens_per_group()[1] > st.dropped_kv_tokens_per_group()[0]


def test_gqa_dropped_kv_ep_hh_overlap_and_invalid_slots():
    """Only distinct positions inside [SINK, promoted_end) retained in EP/HH reduce dropped count."""
    from palimpsest.mlx_x0.engine import X0Config, X0LayerState, make_default_layer_params

    params = make_default_layer_params(1, 2, 1, 32)[0]
    params.delta_scale = 0.0
    cfg = X0Config(
        w_per_layer=[8], k_ep_per_layer=[[5]], k_hh_per_layer=[[5]],
        sink=4, nov_mode="none", ep_score_mode="nov_only", use_delta=False, use_sharp=False,
        state_dtype=mx.float32, l2_bits=8, decode_slack=0,
    )
    st = X0LayerState(params, 2, 1, 32, W=8, K_ep=[5], K_hh=[5], cfg=cfg, l4_mask=[False])
    st.t = 30
    st.ring_pos = mx.arange(22, 30, dtype=mx.int32)  # promoted_end = 22, n_prom = 22 - 4 = 18
    # Valid distinct positions in [4, 22): {4, 5, 10, 12} (4 total).
    # Excluded: -1 (invalid), 2 (sink < SINK), 22 (already in ring >= promoted_end), duplicate 10.
    st.ep_pos[0] = mx.array([4, 10, -1, 2, 22], dtype=mx.int32)
    st.hh_pos[0] = mx.array([10, 5, 12, -1, -1], dtype=mx.int32)
    assert st.dropped_kv_tokens_per_group() == [18 - 4]


@pytest.mark.parametrize("w_med", [0, 8])
@pytest.mark.parametrize("seq_len", [12, 20, 48])
def test_gqa_dropped_kv_layerwise_prefill(tmp_path: Path, w_med: int, seq_len: int):
    """Independently verify dropped-KV accounting after `prefill_layerwise_l4()` and subsequent decode."""
    from types import SimpleNamespace
    from palimpsest.mlx_x0.engine import PalimpsestMLXModel, X0Config, make_default_layer_params
    from palimpsest.mlx_x0.l4_archive import L4Config

    dim, n_q, n_kv, d_h = 64, 4, 2, 16

    class _LWAttn(nn.Module):
        def __init__(self):
            super().__init__()
            self.n_heads = n_q
            self.n_kv_heads = n_kv
            self.head_dim = d_h
            self.scale = d_h ** -0.5
            self.q_proj = nn.Linear(dim, n_q * d_h, bias=False)
            self.k_proj = nn.Linear(dim, n_kv * d_h, bias=False)
            self.v_proj = nn.Linear(dim, n_kv * d_h, bias=False)
            self.o_proj = nn.Linear(n_q * d_h, dim, bias=False)
            self.rope = nn.RoPE(d_h)

    class _LWLayer(nn.Module):
        def __init__(self):
            super().__init__()
            self.input_layernorm = nn.RMSNorm(dim)
            self.self_attn = _LWAttn()
            self.post_attention_layernorm = nn.RMSNorm(dim)
            self.mlp = nn.Linear(dim, dim, bias=False)

    class _LWInner(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed_tokens = nn.Embedding(128, dim)
            self.layers = [_LWLayer()]
            self.norm = nn.RMSNorm(dim)

    class _LWModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.args = SimpleNamespace(head_dim=d_h, hidden_size=dim, tie_word_embeddings=True)
            self.model = _LWInner()

    model = _LWModel()
    mx.eval(model.parameters())
    params = make_default_layer_params(1, n_q, n_kv, d_h)
    params[0].delta_scale = 0.0
    cfg = X0Config(
        w_per_layer=[16], w_med=w_med, k_ep_per_layer=[[6, 0]], k_hh_per_layer=[[0, 0]],
        sink=4, nov_mode="none", ep_score_mode="nov_only", use_delta=False, use_sharp=False,
        state_dtype=mx.bfloat16, l2_bits=8, decode_slack=4,
        l4_cfg=L4Config(enabled=True, top_group_frac=0.5, disk_dir=tmp_path / f"lw_{w_med}_{seq_len}"),
    )
    wrapped = PalimpsestMLXModel(model, params, cfg)
    toks = mx.array(np.arange(seq_len, dtype=np.int32)[None, :] % 128)
    states = wrapped.prefill_layerwise_l4(toks, chunk_q=16)
    try:
        st = states[0]
        assert sum(a is None for a in st.l4_archives) == 1
        assert st.t == seq_len
        expected = _oracle_dropped_per_group(st, seq_len)
        assert st.dropped_kv_tokens_per_group() == expected
        if seq_len == 48:
            assert sum(expected) > 0
        else:
            assert sum(expected) == 0
        # Advance six decode steps; long prompts cross the decode-slack eviction boundary.
        for i in range(6):
            wrapped.forward_chunk(mx.array([[i % 128]], dtype=mx.int32), states, return_logits=False)
            expected_t = seq_len + i + 1
            assert st.t == expected_t
            assert st.dropped_kv_tokens_per_group() == _oracle_dropped_per_group(st, expected_t)
    finally:
        wrapped.close_l4(states)


def test_gqa_dropped_kv_deepcopy_isolation(tmp_path: Path):
    """Advancing a deepcopied cache fork must not alter the original's dropped-KV count."""
    import copy

    orig = HorizonGQACache(
        4, 2, 32, hot_window=16, sink=4, k_ep=8, l4_mask=[True, False],
        disk_dir=tmp_path / "fork_iso", state_dtype=mx.float32,
    )
    fork = None
    try:
        q = mx.random.normal((4, 48, 32))
        k = mx.random.normal((2, 48, 32))
        v = mx.random.normal((2, 48, 32))
        mx.eval(orig.layer_state.forward_chunk(q, k, q, k, v), *orig.layer_state.eval_tensors())
        before = orig.dropped_kv_tokens()
        assert before == 48 - 4 - 16 - 8

        fork = copy.deepcopy(orig)
        mx.eval(
            fork.layer_state.forward_chunk(q[:, :16], k[:, :16], q[:, :16], k[:, :16], v[:, :16]),
            *fork.layer_state.eval_tensors(),
        )
        assert orig.dropped_kv_tokens() == before
        assert fork.dropped_kv_tokens() == before + 16
    finally:
        if fork is not None:
            fork.close()
        orig.close()


def test_cache_stats_non_gqa_and_mixed_caches():
    """HorizonMLACache reports 0/0, and unrelated caches with noncallable attributes never crash."""
    class _DummyWithIntAttrs:
        offset = 10
        nbytes = 128
        dropped_kv_tokens = 7
        unarchived_kv_groups = 3

    class _DummyHorizonWithIntAttrs:
        offset = 10
        dropped_kv_tokens = 99
        unarchived_kv_groups = 5

        def gpu_kv_bytes(self) -> int:
            return 64

        def host_bytes(self) -> int:
            return 0

        def disk_bytes(self) -> int:
            return 0

    mla_c = HorizonMLACache(kv_lora_rank=32, qk_rope_head_dim=16, sink=4, hot_window=16, disk_path=None)
    try:
        mla_c.update(mx.random.normal((40, 32)), mx.random.normal((40, 16)))
        st = cache_stats([mla_c, _DummyWithIntAttrs(), _DummyHorizonWithIntAttrs()])
        assert st["dropped_kv_tokens"] == 0
        assert st["unarchived_kv_groups"] == 0
    finally:
        close_cache([mla_c])


def test_l4_frac_cli_help_and_telemetry():
    """Check CLI default=0.50, `--l4-frac` help across subcommands, docstrings, and telemetry helper."""
    from horizonkv.cli import _dropped_kv_suffix, build_parser

    assert "permanently discard" in (attach.__doc__ or "")
    assert "l4_frac=1.0" in (attach.__doc__ or "")
    assert "KV entries, not distinct input tokens" in (cache_stats.__doc__ or "")
    assert "Does not verify the integrity" in (cache_stats.__doc__ or "")

    parser = build_parser()
    sub_choices = next(a for a in parser._actions if a.dest == "command").choices
    for sub in ("run", "chat", "serve", "wrap"):
        l4_action = next(a for a in sub_choices[sub]._actions if a.dest == "l4_frac")
        assert l4_action.default == 0.50
        help_text = l4_action.help or ""
        assert "(layer, KV group)" in help_text
        assert "permanently discard" in help_text
        assert "1.0" in help_text

    assert _dropped_kv_suffix({"dropped_kv_tokens": 0}) == ""
    assert _dropped_kv_suffix({}) == ""
    assert _dropped_kv_suffix({"dropped_kv_tokens": 425472}) == " | Dropped GQA KV entries (cache total): 425,472"
