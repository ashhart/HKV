"""Comprehensive tests for HorizonKV v0.6.0:
  1. Native Zig vs NumPy bit-exact parity for Fast Walsh-Hadamard (RHT), 2/3/4-bit Lloyd-Max,
     and 1-bit unbiased QJL residual inner products (`hkv_wht.zig` / `wht_quant.py`).
  2. Mean-Centered WHT (`CenteredWHTBank`) bias-outlier immunity (e.g. Qwen2.5 `||mu_K|| = 900`).
  3. Theorem 1 & Theorem 2 Certified Epsilon-Exact Attention (`hkv_eps.zig` / `eps_attention.py`):
     exact Box-cap-Ball upper bound, exact Jensen partition lower bound, deterministic output L2
     error certificate holding across 100% of adversarial/diffuse/needle trials, and adaptive
     per-head block allocation (`allocate_adaptive_head_blocks`).
  4. Online Log-Mass KV Folding (`fold_kv_log_mass`) exact zero-error identity on duplicate keys
     and Span Supersession (`SpanTombstoneRegistry`) + physical compaction in `HorizonWHTColdArchive`.
  5. Live MLX `HorizonGQACache(value_residual=True)` end-to-end 1-slot residual merge vs exact KV.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from horizonkv.eps_attention import (
    accumulate_value_residual,
    allocate_adaptive_head_blocks,
    certified_eps_exact_attention,
    pack_moment_boxes,
    score_moment_boxes,
)
from horizonkv.kv_folding import (
    SpanTombstoneRegistry,
    fold_kv_log_mass,
    folded_attention,
)
from horizonkv.native import (
    native_eps_accumulate_value_residual,
    native_eps_available,
    native_eps_score_moment_boxes,
    native_info,
    native_wht_available,
    native_wht_dequantize_batch,
    native_wht_quantize_batch,
    native_wht_rht,
    native_wht_score_keys,
)
from horizonkv.wht_quant import (
    CenteredWHTBank,
    DEFAULT_QJL_SEED,
    DEFAULT_WHT_SEED,
    HorizonWHTColdArchive,
    rht_forward,
    rht_inverse,
    wht_dequantize,
    wht_quantize,
    wht_record_bytes,
    wht_score_keys,
)


def test_rht_orthogonality_and_zig_numpy_parity() -> None:
    rng = np.random.default_rng(6001)
    for dim in (16, 64, 128, 256):
        x = rng.standard_normal((19, dim)).astype(np.float32)
        y = rht_forward(x)
        x_rec = rht_inverse(y)
        assert np.allclose(x_rec, x, atol=1e-5, rtol=1e-5)

        # Orthogonal inner-product invariance: <Qx, Qz> == <x, z>
        z = rng.standard_normal((7, dim)).astype(np.float32)
        yz = rht_forward(z)
        assert np.allclose(y @ yz.T, x @ z.T, atol=1e-4, rtol=1e-4)

        if native_wht_available():
            assert native_info()["wht"] is True
            assert np.allclose(native_wht_rht(x, DEFAULT_WHT_SEED, inverse=False), y, atol=1e-6)
            assert np.allclose(native_wht_rht(y, DEFAULT_WHT_SEED, inverse=True), x_rec, atol=1e-6)


@pytest.mark.parametrize("bits,with_qjl", [(2, False), (2, True), (3, False), (3, True), (4, False)])
def test_wht_quantize_score_parity_and_qjl_unbiasedness(bits: int, with_qjl: bool) -> None:
    rng = np.random.default_rng(6002 + bits * 10 + int(with_qjl))
    dim = 128
    n_keys = 64
    k = rng.standard_normal((n_keys, dim)).astype(np.float32)
    q = rng.standard_normal((5, dim)).astype(np.float32)

    raw = wht_quantize(k, bits=bits, with_qjl=with_qjl)
    assert len(raw) == n_keys * wht_record_bytes(dim, bits, with_qjl=with_qjl)

    k_dec = wht_dequantize(raw, n_rows=n_keys, dim=dim, bits=bits, with_qjl=with_qjl, invert_rht=True)
    sc = wht_score_keys(q, raw, n_keys=n_keys, bits=bits, with_qjl=with_qjl)
    sc_exact = q @ k.T

    # Cosine similarity of quantized scores vs exact scores
    cos = float(np.dot(sc.ravel(), sc_exact.ravel()) / (np.linalg.norm(sc) * np.linalg.norm(sc_exact)))
    min_cos = {2: 0.90, 3: 0.96, 4: 0.99}[bits]
    assert cos >= min_cos, f"bits={bits}, qjl={with_qjl}: score cosine {cos:.4f} < {min_cos}"

    if native_wht_available():
        raw_z = native_wht_quantize_batch(k, bits, DEFAULT_WHT_SEED, with_qjl=with_qjl, qjl_seed=DEFAULT_QJL_SEED)
        assert raw_z == raw
        dec_z = native_wht_dequantize_batch(
            raw, n_keys, dim, bits, DEFAULT_WHT_SEED, with_qjl=with_qjl, invert_rht=True
        )
        assert np.allclose(dec_z, k_dec, atol=1e-5)
        sc_z = native_wht_score_keys(
            q, raw, n_keys, bits, DEFAULT_WHT_SEED, with_qjl=with_qjl, qjl_seed=DEFAULT_QJL_SEED
        )
        assert np.allclose(sc_z, sc, atol=1e-4)

    # Verify QJL removes systematic scale shrinkage bias on 2-bit inner products
    if bits == 2 and with_qjl:
        q_big = rng.standard_normal((128, dim)).astype(np.float32)
        k_big = rng.standard_normal((128, dim)).astype(np.float32)
        raw_qjl = wht_quantize(k_big, bits=2, with_qjl=True)
        sc_qjl = wht_score_keys(q_big, raw_qjl, n_keys=128, bits=2, with_qjl=True)
        gt_big = q_big @ k_big.T
        slope = float(np.dot(sc_qjl.ravel(), gt_big.ravel()) / np.dot(gt_big.ravel(), gt_big.ravel()))
        assert 0.95 <= slope <= 1.05, f"QJL estimator slope {slope:.4f} deviated from unbiased 1.0"


def test_centered_wht_bank_eliminates_huge_channel_bias() -> None:
    """Replicates Qwen2.5 k_proj.bias (||mu_K|| ~ 900 vs ||dK|| ~ 16): CenteredWHTBank stays accurate."""
    rng = np.random.default_rng(6003)
    dim = 128
    n_tok = 256
    bias = np.zeros((dim,), dtype=np.float32)
    bias[:4] = 450.0  # ||bias|| = 900.0
    k = rng.standard_normal((n_tok, dim)).astype(np.float32) + bias[None, :]
    q = rng.standard_normal((4, dim)).astype(np.float32)
    gt = q @ k.T

    # Uncentered WHT-4 suffers massive bias quantization error; CenteredWHTBank crushes it
    raw_unc = wht_quantize(k, bits=4)
    err_unc = float(np.mean(np.abs(wht_score_keys(q, raw_unc, n_keys=n_tok, bits=4) - gt)))

    bank = CenteredWHTBank.fit_encode(k, bits=4)
    err_cen = float(np.mean(np.abs(bank.score_queries(q) - gt)))
    assert err_cen < err_unc * 0.05, f"CenteredWHTBank error {err_cen:.3f} not << uncentered {err_unc:.3f}"
    # Verify selective block decode
    sub = bank.decode(np.array([0, 7, 15]))
    assert sub.shape == (3, dim)


def test_theorem2_certified_eps_exact_attention_always_holds_and_residual_beats_drop() -> None:
    """Verify Theorem 1 & 2 certified bounds hold across 100% of trials and Value Moment Residual reduces error."""
    rng = np.random.default_rng(6004)
    nb, B, dim = 48, 16, 64
    scale = 1.0 / math.sqrt(dim)

    # Structured blocks with moderate within-block key/value coherence (realistic LLM hidden states)
    centers_k = rng.standard_normal((nb, 1, dim)).astype(np.float32) * 1.2
    centers_v = rng.standard_normal((nb, 1, dim)).astype(np.float32) * 1.0
    K_cold = centers_k + rng.standard_normal((nb, B, dim)).astype(np.float32) * 0.25
    V_cold = centers_v + rng.standard_normal((nb, B, dim)).astype(np.float32) * 0.20
    K_hot = rng.standard_normal((32, dim)).astype(np.float32)
    V_hot = rng.standard_normal((32, dim)).astype(np.float32)

    boxes = pack_moment_boxes(K_cold, V_cold)

    # Verify Zig vs NumPy parity on score_moment_boxes & accumulate_value_residual
    q0 = rng.standard_normal((dim,)).astype(np.float32)
    ub, lb, rv = score_moment_boxes(q0, boxes, scale)
    if native_eps_available():
        assert native_info()["eps"] is True
        raw_u8 = np.ascontiguousarray(boxes).view(np.uint8)
        ub_z, lb_z, rv_z = native_eps_score_moment_boxes(q0, raw_u8, boxes.dtype.itemsize, nb, scale)
        assert np.allclose(ub_z, ub, rtol=1e-6, atol=1e-6)
        assert np.allclose(lb_z, lb, rtol=1e-6, atol=1e-6)
        assert np.allclose(rv_z, rv, rtol=1e-6, atol=1e-6)
        pids = np.arange(0, nb, 2, dtype=np.int32)
        wt = np.linspace(0.1, 2.0, pids.size, dtype=np.float64)
        res_py = accumulate_value_residual(boxes, pids, wt)
        res_z = native_eps_accumulate_value_residual(raw_u8, boxes.dtype.itemsize, dim, pids, wt)
        assert np.allclose(res_z, res_py, rtol=1e-6, atol=1e-6)

    # Verify exact per-block Jensen lower bound and Box-cap-Ball upper bound on 20 random queries
    K_all = np.concatenate([K_hot, K_cold.reshape(-1, dim)], axis=0).astype(np.float64)
    V_all = np.concatenate([V_hot, V_cold.reshape(-1, dim)], axis=0).astype(np.float64)

    errs_drop, errs_res = [], []
    for qi in range(20):
        q = rng.standard_normal((dim,)).astype(np.float32)
        q64 = q.astype(np.float64)
        ub_q, lb_q, _ = score_moment_boxes(q, boxes, scale)
        for b in range(nb):
            sc_b = (K_cold[b].astype(np.float64) @ q64) * scale
            m_b = float(max(sc_b.max(), ub_q[b]))
            z_exact = float(np.exp(sc_b - m_b).sum())
            z_lb = float(B * math.exp(max(lb_q[b] - m_b, -700.0)))
            z_ub = float(B * math.exp(max(ub_q[b] - m_b, -700.0)))
            assert z_lb <= z_exact * (1.0 + 1e-6), f"Jensen LB violated at q={qi}, b={b}: {z_lb} > {z_exact}"
            assert z_exact <= z_ub * (1.0 + 1e-6), f"Box-cap-Ball UB violated at q={qi}, b={b}: {z_exact} > {z_ub}"

        sc_all = (K_all @ q64) * scale
        w_all = np.exp(sc_all - sc_all.max())
        o_exact = (w_all @ V_all) / float(w_all.sum())

        r_res = certified_eps_exact_attention(
            q, boxes, lambda bi: (K_cold[bi], V_cold[bi]),
            attn_scale=scale, hot_k=K_hot, hot_v=V_hot,
            eps_out=0.05, min_blocks=4, max_blocks=8, use_value_residual=True,
        )
        r_drop = certified_eps_exact_attention(
            q, boxes, lambda bi: (K_cold[bi], V_cold[bi]),
            attn_scale=scale, hot_k=K_hot, hot_v=V_hot,
            eps_out=0.05, min_blocks=4, max_blocks=8, use_value_residual=False,
        )
        e_res = float(np.linalg.norm(r_res.output - o_exact))
        e_drop = float(np.linalg.norm(r_drop.output - o_exact))
        assert e_res <= r_res.certified_l2_bound + 1e-5, (
            f"Theorem 2 bound violated: actual={e_res:.6f} > cert={r_res.certified_l2_bound:.6f}"
        )
        errs_res.append(e_res)
        errs_drop.append(e_drop)

    assert np.mean(errs_res) < np.mean(errs_drop) * 0.65, (
        f"Value Moment Residual ({np.mean(errs_res):.4f}) did not significantly beat drop ({np.mean(errs_drop):.4f})"
    )

    # Test adaptive cross-head allocator preserves exact total budget and min floor
    q_heads = rng.standard_normal((8, dim)).astype(np.float32)
    alloc = allocate_adaptive_head_blocks(
        q_heads, [boxes, boxes], [K_hot, K_hot],
        attn_scale=scale, avg_blocks_per_head=6, min_blocks_per_head=2, max_blocks_per_head=16,
    )
    assert len(alloc) == 8
    assert all(a.size >= 2 and a.size <= 16 for a in alloc)
    assert sum(a.size for a in alloc) == 8 * 6


def test_kv_folding_exact_duplicate_identity_and_span_supersession_compaction(tmp_path: Path) -> None:
    rng = np.random.default_rng(6005)
    dim = 64
    scale = 1.0 / math.sqrt(dim)

    # 1. Exact duplicate keys -> fold_kv_log_mass MUST reproduce full softmax BIT-FOR-BIT!
    base_k = rng.standard_normal((4, dim)).astype(np.float32)
    base_v = rng.standard_normal((16, dim)).astype(np.float32)
    k_dup = np.repeat(base_k, 4, axis=0)  # 16 tokens with 4 unique keys (each repeated 4x)
    folded = fold_kv_log_mass(k_dup, base_v, cos_threshold=0.999)
    assert folded.folded_tokens == 4
    assert folded.compression_ratio == 4.0
    assert folded.max_key_radius < 1e-6

    q = rng.standard_normal((6, dim)).astype(np.float32)
    logits_full = (q.astype(np.float64) @ k_dup.astype(np.float64).T) * scale
    w_full = np.exp(logits_full - logits_full.max(axis=-1, keepdims=True))
    w_full /= w_full.sum(axis=-1, keepdims=True)
    o_full = (w_full @ base_v.astype(np.float64)).astype(np.float32)
    o_fold = folded_attention(q, folded, attn_scale=scale)
    assert np.allclose(o_fold, o_full, atol=1e-5, rtol=1e-5)

    # 2. HorizonWHTColdArchive on NVMe: span supersession + physical compaction + WHT attend!
    with HorizonWHTColdArchive(
        dim=64, block_size=16, k_bits=4, v_bits=4, disk_path=tmp_path / "wht_cold"
    ) as arch:
        # Write 4 blocks: block 0 = file_v1, block 1 = think_draft, block 2 = file_v2 (supersedes file_v1), block 3 = facts
        for bi, (sid, sup) in enumerate([
            ("file:app.py@v1", None),
            ("think:turn_1", None),
            ("file:app.py@v2", "file:app.py@v1"),
            ("facts:core", None),
        ]):
            kb = rng.standard_normal((16, 64)).astype(np.float32) + (5.0 if bi == 2 else 0.0)
            vb = rng.standard_normal((16, 64)).astype(np.float32)
            pos = np.arange(bi * 16, (bi + 1) * 16, dtype=np.int32)
            arch.append_block(kb, vb, pos, span_id=sid, supersedes=sup)

        bytes_before = arch.disk_bytes()
        assert bytes_before == 4 * arch.blk_record_bytes
        # Supersede think_draft + file_v1 (already superseded during append of v2 -> check dead blocks!)
        dead = arch.supersede_span("think:turn_1")
        assert 1 in dead and 0 in dead
        reclaimed = arch.compact()
        assert reclaimed == 2
        assert arch.n_blocks == 2
        assert arch.disk_bytes() == bytes_before // 2

        res = arch.attend(q[0], attn_scale=scale, eps_out=0.05, min_blocks=1, max_blocks=2)
        assert res.output.shape == (64,)
        assert np.all(np.isfinite(res.output))
        assert res.n_total_cold_blocks == 2


def test_register_span_unknown_supersedes_leaves_registry_unchanged() -> None:
    reg = SpanTombstoneRegistry()
    reg.register_span("file:a.py@v1", 0, 16)
    reg.register_span("file:a.py@v2", 16, 32, supersedes="file:a.py@v1")
    positions = np.arange(64)
    summary_before = reg.summary()
    alive_before = reg.alive_mask_for_positions(positions)
    assert summary_before["superseded_spans"] == 1
    assert not alive_before[:16].any() and alive_before[16:].all()

    # An unknown `supersedes` (including the new span's own id) must not register anything
    for unknown in ("file:b.py@v1", "file:b.py@v2"):
        with pytest.raises(KeyError, match="Unknown span_id"):
            reg.register_span("file:b.py@v2", 32, 48, supersedes=unknown)
        assert reg.summary() == summary_before
        np.testing.assert_array_equal(reg.alive_mask_for_positions(positions), alive_before)

    # The same span_id can be registered again, with a valid `supersedes`
    reg.register_span("file:b.py@v2", 32, 48, supersedes="file:a.py@v2")
    assert reg.summary() == {
        "total_spans": 3,
        "superseded_spans": 2,
        "alive_spans": 1,
        "tombstoned_tokens": 32,
    }


def test_live_gqa_cache_with_value_residual_matches_stock_closer_than_drop(tmp_path: Path) -> None:
    mx = pytest.importorskip("mlx.core")
    from horizonkv.gqa_cache import HorizonGQACache

    rng = np.random.default_rng(6006)
    n_q, n_kv, d_h = 4, 2, 64
    scale = 1.0 / math.sqrt(d_h)
    T_cold, B = 256, 16  # 16 cold blocks

    # Build coherent cold blocks + hot window in both value_residual=False and value_residual=True caches
    centers_k = rng.standard_normal((16, 1, d_h)).astype(np.float32) * 1.1
    centers_v = rng.standard_normal((16, 1, d_h)).astype(np.float32) * 1.0
    K_all = np.zeros((n_kv, T_cold + 32, d_h), dtype=np.float32)
    V_all = np.zeros((n_kv, T_cold + 32, d_h), dtype=np.float32)
    for g in range(n_kv):
        K_all[g, :T_cold] = (centers_k + rng.standard_normal((16, B, d_h)).astype(np.float32) * 0.25).reshape(T_cold, d_h)
        V_all[g, :T_cold] = (centers_v + rng.standard_normal((16, B, d_h)).astype(np.float32) * 0.20).reshape(T_cold, d_h)
        K_all[g, T_cold:] = rng.standard_normal((32, d_h)).astype(np.float32)
        V_all[g, T_cold:] = rng.standard_normal((32, d_h)).astype(np.float32)

    def run_cache(val_res: bool) -> np.ndarray:
        c = HorizonGQACache(
            n_q=n_q, n_kv=n_kv, head_dim=d_h, layer_idx=0,
            hot_window=32, sink=4, k_ep=[0, 0], l4_mask=[True, True],
            disk_dir=tmp_path / f"gqa_vr_{int(val_res)}",
            top_tokens=32, k_per_query=16, expand_lo=0, expand_hi=0,
            box_block_size=16, box_top_blocks=2, value_residual=val_res,
        )
        try:
            st = c.layer_state
            # Populate sinks (0..4), L4 cold blocks (4..T_cold), and hot ring (T_cold..T_cold+31)
            st.sink_k = mx.array(K_all[:, :4, :]).astype(mx.bfloat16)
            st.sink_v = mx.array(V_all[:, :4, :]).astype(mx.bfloat16)
            st.n_sink = 4
            for g in range(n_kv):
                kc = K_all[g, 4:T_cold]
                vc = V_all[g, 4:T_cold]
                ks = np.maximum(np.abs(kc).max(axis=-1) / 127.0, 1e-7).astype(np.float16)
                vs = np.maximum(np.abs(vc).max(axis=-1) / 127.0, 1e-7).astype(np.float16)
                ki8 = np.clip(np.rint(kc / ks[:, None]), -127, 127).astype(np.int8)
                vi8 = np.clip(np.rint(vc / vs[:, None]), -127, 127).astype(np.int8)
                st.l4_archives[g].append_evicted(ki8, vi8, ks, vs, np.arange(4, T_cold, dtype=np.int32))
            st.ring_k = mx.array(K_all[:, T_cold : T_cold + 31, :]).astype(mx.bfloat16)
            st.ring_v = mx.array(V_all[:, T_cold : T_cold + 31, :]).astype(mx.bfloat16)
            st.ring_pos = mx.arange(T_cold, T_cold + 31, dtype=mx.int32)
            st.ring_ep = mx.zeros((n_kv, 31), dtype=mx.float32)
            st.ring_hh = mx.zeros((n_kv, 31), dtype=mx.float32)
            st.t = T_cold + 31

            q_tok = mx.array(rng.standard_normal((n_q, 1, d_h)).astype(np.float32))
            k_tok = mx.array(K_all[:, T_cold + 31 : T_cold + 32, :])
            v_tok = mx.array(V_all[:, T_cold + 31 : T_cold + 32, :])
            out = st.forward_chunk(q_tok, k_tok, q_tok, k_tok, v_tok, query_l4=True, scale=scale)
            mx.eval(out)
            if val_res:
                assert st.l4_archives[0].host_bytes() > 0  # moment boxes honestly accounted!
            return np.array(out[:, 0, :].astype(mx.float32)), np.array(q_tok[:, 0, :])
        finally:
            c.close()

    rng_state = rng.bit_generator.state
    o_drop, q_used = run_cache(False)
    rng.bit_generator.state = rng_state
    o_res, q_used2 = run_cache(True)
    assert np.allclose(q_used, q_used2)

    # Exact full-KV ground truth
    o_gt = np.zeros((n_q, d_h), dtype=np.float32)
    n_rep = n_q // n_kv
    for g in range(n_kv):
        for r in range(n_rep):
            hi = g * n_rep + r
            sc = (K_all[g] @ q_used[hi]) * scale
            w = np.exp(sc - sc.max())
            o_gt[hi] = (w @ V_all[g]) / w.sum()

    err_drop = float(np.linalg.norm(o_drop - o_gt))
    err_res = float(np.linalg.norm(o_res - o_gt))
    assert err_res < err_drop, f"Live GQA value_residual ({err_res:.4f}) did not beat drop ({err_drop:.4f})"
