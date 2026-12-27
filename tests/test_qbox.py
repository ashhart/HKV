"""Rigorous CPU-only mathematical & empirical proof suite for `horizonkv.qbox` (HorizonKV v0.3.0).

Strictly CPU-only (pure NumPy + PyTorch CPU) and fast (< 2s):
  1. `test_qbox_exact_9_sign_zones_zero_violations`:
       Verifies all 9 sign-zone combinations across 1,000,000 random scalar interval pairs
       plus 100,000 random vectors -> 0 violations AND exact equality in opposite-sign zones
       (and all 8 non-(0,0) zones).
  2. `test_qbox_packed_int8_fp16_scale_zero_underestimation`:
       Packs 4,096 synthetic RoPE-rotated keys (D=128, sbox_size=16) and queries with an
       S=1024 chunk (q_block_size=32, H=4) -> 0 / (32 * 256 * 4) violations on raw dot
       products AND 0 / (32 * 256) violations on Qwen4 ReLU-summed & GQA max-head scores.
  3. `test_qbox_planted_needles_beats_stride16_sampling`:
       Plants 16 sharp needles at non-strided offsets inside an S=1024 query chunk against
       65,536 keys (sbox_size=16, top_sboxes=128) -> QBox achieves 100% (16/16) needle
       super-box recall while naive 16-token stride sampling misses off-stride needles.
  4. `test_qbox_torch_numpy_parity`:
       Verifies PyTorch CPU `qbox_ub_torch`, `qbox_score_relu_torch`, and
       `qbox_score_dot_torch` match NumPy to < 1e-4.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from horizonkv.qbox import (
    _fp16_scale_ceil,
    _rank_interleaved_topk,
    build_query_boxes,
    pack_key_sboxes,
    qbox_mid_numpy,
    qbox_score_dot_numpy,
    qbox_score_dot_torch,
    qbox_score_mla_numpy,
    qbox_relu_sbox_ub_numpy,
    qbox_score_relu_numpy,
    qbox_score_relu_torch,
    qbox_ub_exact_corners,
    qbox_ub_numpy,
    qbox_ub_torch,
    select_candidate_mla_sboxes_chunk,
    select_candidate_sboxes_chunk,
)


def _apply_rope_numpy(x: np.ndarray, positions: np.ndarray, base: float = 500_000.0) -> np.ndarray:
    """Apply standard rotary position embeddings in pure NumPy.

    Accepts ``x`` of shape ``(..., T, D)`` (even ``D``) and ``positions`` of shape ``(T,)``.
    """
    d = x.shape[-1]
    assert d % 2 == 0
    half = d // 2
    inv_freq = 1.0 / (base ** (np.arange(0, d, 2, dtype=np.float64) / float(d)))
    angles = positions.astype(np.float64)[:, None] * inv_freq[None, :]  # (T, D/2)
    cos = np.cos(angles).astype(np.float32)
    sin = np.sin(angles).astype(np.float32)
    x0 = x[..., :half]
    x1 = x[..., half:]
    out0 = x0 * cos - x1 * sin
    out1 = x0 * sin + x1 * cos
    return np.concatenate([out0, out1], axis=-1).astype(np.float32)


def _sample_zone_intervals(
    rng: np.random.Generator,
    zone: str,
    n: int,
    dtype: np.dtype = np.float64,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate ``n`` random scalar intervals ``[lo, hi]`` strictly in sign zone ``-``, ``0``, or ``+``."""
    if zone == "+":
        a = rng.uniform(0.05, 5.0, size=n)
        b = a + rng.uniform(0.0, 5.0, size=n)
    elif zone == "-":
        b = -rng.uniform(0.05, 5.0, size=n)
        a = b - rng.uniform(0.0, 5.0, size=n)
    elif zone == "0":
        a = -rng.uniform(0.0, 5.0, size=n)
        b = rng.uniform(0.0, 5.0, size=n)
        # Include exact boundary-touching-zero cases explicitly
        if n >= 6:
            a[0], b[0] = 0.0, 0.0
            a[1], b[1] = 0.0, 2.5
            a[2], b[2] = -2.5, 0.0
    else:
        raise ValueError(f"Unknown sign zone {zone!r}")
    return a.astype(dtype), b.astype(dtype)


def test_qbox_exact_9_sign_zones_zero_violations() -> None:
    """Prove 0/1,000,000 scalar violations across all 9 sign zones + 100,000 random vectors."""
    rng = np.random.default_rng(20260401)
    zones = ("-", "0", "+")
    n_per_zone = 111_112  # 9 * 111,112 = 1,000,008 scalar interval pairs (> 1,000,000!)
    total_pairs = 0
    total_violations = 0

    for qz in zones:
        for kz in zones:
            q_lo, q_hi = _sample_zone_intervals(rng, qz, n_per_zone, dtype=np.float64)
            k_lo, k_hi = _sample_zone_intervals(rng, kz, n_per_zone, dtype=np.float64)

            # Evaluate the 4-term algebraic decomposition directly for 1D intervals (exact formula of qbox_ub_numpy)
            q_hi_pos = np.maximum(q_hi, 0.0)
            q_lo_neg = np.minimum(q_lo, 0.0)
            q_lo_pos = np.maximum(q_lo, 0.0)
            q_hi_neg = np.minimum(q_hi, 0.0)

            k_hi_pos = np.maximum(k_hi, 0.0)
            k_lo_neg = np.minimum(k_lo, 0.0)
            k_lo_pos = np.maximum(k_lo, 0.0)
            k_hi_neg = np.minimum(k_hi, 0.0)

            ub = (
                q_hi_pos * k_hi_pos
                + q_lo_neg * k_lo_neg
                + q_lo_pos * k_hi_neg
                + q_hi_neg * k_lo_pos
            )
            true_4corner = np.maximum(
                np.maximum(q_lo * k_lo, q_lo * k_hi),
                np.maximum(q_hi * k_lo, q_hi * k_hi),
            )

            # Sample random interior points q in [q_lo, q_hi], k in [k_lo, k_hi]
            q_pt = q_lo + rng.random(n_per_zone) * (q_hi - q_lo)
            k_pt = k_lo + rng.random(n_per_zone) * (k_hi - k_lo)
            prod = q_pt * k_pt

            violations = int(np.sum(prod > ub)) + int(np.sum(true_4corner > ub))
            total_violations += violations
            total_pairs += n_per_zone
            assert violations == 0, f"Zone ({qz}, {kz}) had {violations} violations!"

            if (qz, kz) != ("0", "0"):
                # Exact bitwise equality in ALL 8 non-(0,0) zones, including strictly opposite-sign (+,-) and (-,+)!
                assert np.array_equal(ub, true_4corner), (
                    f"Zone ({qz}, {kz}) failed exact equality with 4-corner max: "
                    f"max diff = {float(np.max(np.abs(ub - true_4corner)))}"
                )
            else:
                # In straddling zone (0, 0), exact slack is min(q_hi*k_hi, q_lo*k_lo) >= 0
                expected_slack = np.minimum(q_hi * k_hi, q_lo * k_lo)
                assert np.allclose(ub - true_4corner, expected_slack, atol=1e-12, rtol=1e-12)

            # Also verify small batched 2D matrix API matches scalar formula identically
            m_sub = 16
            ub_mat = qbox_ub_numpy(
                q_lo[:m_sub, None],
                q_hi[:m_sub, None],
                k_lo[:m_sub, None],
                k_hi[:m_sub, None],
            )
            exact_mat = qbox_ub_exact_corners(
                q_lo[:m_sub, None],
                q_hi[:m_sub, None],
                k_lo[:m_sub, None],
                k_hi[:m_sub, None],
            )
            assert np.all(ub_mat >= exact_mat)
            if (qz, kz) != ("0", "0"):
                assert np.allclose(ub_mat, exact_mat, atol=1e-12, rtol=1e-12)

    assert total_pairs >= 1_000_000
    assert total_violations == 0

    # 100,000 random multi-dimensional vectors (D=32) inside random boxes -> 0 violations!
    # Organize as 100 query boxes x 1,000 key boxes = 100,000 vector-pair checks via 4-GEMM qbox_ub_numpy.
    n_qb, n_kb, d = 100, 1_000, 32
    q_center = rng.normal(0.0, 1.5, size=(n_qb, d))
    q_half = rng.uniform(0.0, 1.0, size=(n_qb, d))
    q_lo_v = q_center - q_half
    q_hi_v = q_center + q_half

    k_center = rng.normal(0.0, 1.5, size=(n_kb, d))
    k_half = rng.uniform(0.0, 1.0, size=(n_kb, d))
    k_lo_v = k_center - k_half
    k_hi_v = k_center + k_half

    ub_vec = qbox_ub_numpy(q_lo_v, q_hi_v, k_lo_v, k_hi_v)  # (100, 1000) float64
    q_draw = q_lo_v + rng.random((n_qb, d)) * (q_hi_v - q_lo_v)
    k_draw = k_lo_v + rng.random((n_kb, d)) * (k_hi_v - k_lo_v)
    true_dots = q_draw @ k_draw.T
    vec_violations = int(np.sum(true_dots > ub_vec))
    assert vec_violations == 0, f"100,000-vector test had {vec_violations} violations"

    # Verify exact opposite-sign vector boxes match qbox_ub_exact_corners identically
    q_pos_lo = rng.uniform(0.2, 1.0, size=(16, d))
    q_pos_hi = q_pos_lo + rng.uniform(0.1, 1.0, size=(16, d))
    k_neg_hi = -rng.uniform(0.2, 1.0, size=(24, d))
    k_neg_lo = k_neg_hi - rng.uniform(0.1, 1.0, size=(24, d))
    ub_opp = qbox_ub_numpy(q_pos_lo, q_pos_hi, k_neg_lo, k_neg_hi)
    exact_opp = qbox_ub_exact_corners(q_pos_lo, q_pos_hi, k_neg_lo, k_neg_hi)
    assert np.all(ub_opp < 0.0)
    assert np.allclose(ub_opp, exact_opp, atol=1e-12, rtol=1e-12)

    # Verify single-query reduction (q_lo == q_hi == q) matches HorizonKV single-query bound
    q_single = rng.normal(0.0, 1.0, size=(16, d))
    ub_single = qbox_ub_numpy(q_single, q_single, k_lo_v[:24], k_hi_v[:24])
    ref_single = np.maximum(q_single, 0.0) @ k_hi_v[:24].T + np.minimum(q_single, 0.0) @ k_lo_v[:24].T
    assert np.allclose(ub_single, ref_single, atol=1e-12, rtol=1e-12)


def test_qbox_packed_int8_fp16_scale_zero_underestimation() -> None:
    """Verify 0 / (32 * 256 * 4) violations on packed int8+fp16 RoPE keys for both dot & ReLU."""
    rng = np.random.default_rng(777)
    n_keys, d, sbox_size = 4_096, 128, 16
    h, s, q_block_size = 4, 1_024, 32

    # Realistic RoPE-rotated keys with varied per-token norms (including small & large magnitudes)
    raw_k = rng.normal(0.0, 1.0, size=(n_keys, d)).astype(np.float32)
    norm_scales = np.exp(rng.uniform(-1.5, 1.5, size=(n_keys, 1))).astype(np.float32)
    keys = _apply_rope_numpy(raw_k * norm_scales, np.arange(n_keys, dtype=np.int32))
    # Include an edge-case all-zero super-box to guarantee _fp16_scale_ceil never produces NaN/0
    keys[0:sbox_size] = 0.0

    sboxes = pack_key_sboxes(keys, sbox_size=sbox_size)
    n_kb = sboxes.n_sboxes
    assert n_kb == n_keys // sbox_size == 256
    assert np.all(np.isfinite(sboxes.bscale)) and np.all(sboxes.bscale > 0)

    # 1. Bit-level coordinate envelope check: k_lo <= keys <= k_hi across all 4,096 * 128 entries
    k_lo, k_hi = sboxes.dequantize_bounds(np.float32)
    keys_grouped = keys.reshape(n_kb, sbox_size, d)
    assert int(np.sum(keys_grouped < k_lo[:, None, :])) == 0
    assert int(np.sum(keys_grouped > k_hi[:, None, :])) == 0

    # 2. RoPE-rotated query chunk (H=4, S=1024, D=128)
    raw_q = rng.normal(0.0, 1.0, size=(h, s, d)).astype(np.float32)
    q_positions = np.arange(n_keys, n_keys + s, dtype=np.int32)
    queries = _apply_rope_numpy(raw_q, q_positions)

    q_lo, q_hi = build_query_boxes(queries, q_block_size=q_block_size)
    n_qb = q_lo.shape[1]
    assert n_qb == s // q_block_size == 32

    # 3. Raw per-head dot-product upper bound: (H=4, N_qb=32, N_kb=256) -> 32,768 cells
    ub_h = qbox_ub_numpy(q_lo, q_hi, sboxes.bmin, sboxes.bmax, k_scale=sboxes.bscale)
    assert ub_h.shape == (h, n_qb, n_kb)

    # Exact ground truth over all (H, S, N_k) via fast BLAS matmul: (4, 1024, 4096)
    exact_dots = np.matmul(queries, keys.T)  # (H, S, N_k)
    true_max_dot_h = exact_dots.reshape(h, n_qb, q_block_size, n_kb, sbox_size).max(axis=(2, 4))
    dot_violations = int(np.sum(true_max_dot_h > ub_h))
    assert dot_violations == 0, f"Found {dot_violations} / {ub_h.size} raw dot-product UB violations!"

    # 4. Qwen4 QSAIndexer ReLU-summed upper bound: (N_qb=32, N_kb=256) -> 8,192 cells
    inv_sqrt_d = 1.0 / math.sqrt(d)
    ub_relu, mid_relu = qbox_score_relu_numpy(queries, sboxes, q_block_size=q_block_size, inv_sqrt_d=inv_sqrt_d)
    assert ub_relu.shape == (n_qb, n_kb) and mid_relu.shape == (n_qb, n_kb)

    exact_relu = np.maximum(exact_dots, np.float32(0.0)).sum(axis=0) * np.float32(inv_sqrt_d)  # (S, N_k)
    true_max_relu = exact_relu.reshape(n_qb, q_block_size, n_kb, sbox_size).max(axis=(1, 3))
    relu_violations = int(np.sum(true_max_relu > ub_relu))
    assert relu_violations == 0, f"Found {relu_violations} / {ub_relu.size} ReLU-summed UB violations!"

    # 5. GQA / MLA max-head dot-product upper bound: (N_qb=32, N_kb=256) -> 8,192 cells
    ub_dot, mid_dot = qbox_score_dot_numpy(queries, sboxes, q_block_size=q_block_size, scale=inv_sqrt_d)
    true_max_gqa = (true_max_dot_h.max(axis=0)) * np.float32(inv_sqrt_d)
    gqa_violations = int(np.sum(true_max_gqa > ub_dot))
    assert gqa_violations == 0, f"Found {gqa_violations} / {ub_dot.size} GQA max-head UB violations!"
    assert np.all(np.isfinite(mid_dot))

    # 6. Non-divisible S and N_k (partial trailing query sub-box and key super-box) -> 0 violations
    sboxes_odd = pack_key_sboxes(keys[:100], sbox_size=16, pad_last=True)
    assert sboxes_odd.n_sboxes == 7 and sboxes_odd.n_keys == 100
    ub_odd, _ = qbox_score_relu_numpy(queries[:, :100, :], sboxes_odd, q_block_size=32)
    exact_odd = np.maximum(np.matmul(queries[:, :100, :], keys[:100].T), 0.0).sum(axis=0) * np.float32(inv_sqrt_d)
    for qb_i in range(ub_odd.shape[0]):
        q0, q1 = qb_i * 32, min((qb_i + 1) * 32, 100)
        for kb_j in range(ub_odd.shape[1]):
            k0, k1 = kb_j * 16, min((kb_j + 1) * 16, 100)
            assert float(exact_odd[q0:q1, k0:k1].max()) <= float(ub_odd[qb_i, kb_j])

    # 7. Verify _fp16_scale_ceil exactness on tricky boundary values
    tricky = np.array([0.0, 1e-12, 1e-6, 1.0, 127.0 * 0.33333334, 1234.567], dtype=np.float32)
    sc = _fp16_scale_ceil(tricky)
    assert np.all(sc > 0)
    assert np.all(sc.astype(np.float32) * np.float32(127.0) >= tricky)


def test_qbox_planted_needles_beats_stride16_sampling() -> None:
    """Prove QBox achieves 100% (16/16) needle super-box recall where 16-token stride sampling fails.

    Uses a strictly cheat-proof setup: ALL 65,536 keys and ALL 1,024 queries are unit-normalized
    (simulating QK-Norm / RMSNorm), and all 4,096 key super-boxes have identical internal spread
    (zero norm inflation, zero anomalous box-width shortcuts). Sixteen single off-stride query
    tokens inside the S=1024 chunk align directionally with 16 distant keys.
    """
    rng = np.random.default_rng(1337)
    n_keys, d, sbox_size = 65_536, 128, 16
    n_sboxes = n_keys // sbox_size  # 4,096 key super-boxes
    h, s, q_block_size = 4, 1_024, 32
    top_sboxes = 128
    n_needles = 16

    # Statistically identical unit-norm key super-boxes with realistic local phrase coherence
    k_centers = rng.normal(0.0, 1.0, size=(n_sboxes, 1, d)).astype(np.float32)
    keys = (
        k_centers + 0.35 * rng.normal(0.0, 1.0, size=(n_sboxes, sbox_size, d)).astype(np.float32)
    ).reshape(n_keys, d)
    keys /= np.linalg.norm(keys, axis=-1, keepdims=True) + 1e-8

    # Unit-norm query chunk (H=4, S=1024, D=128) with local coherence across each sub-box
    q_centers = rng.normal(0.0, 1.0, size=(h, s // q_block_size, 1, d)).astype(np.float32)
    queries = (
        q_centers + 0.35 * rng.normal(0.0, 1.0, size=(h, s // q_block_size, q_block_size, d)).astype(np.float32)
    ).reshape(h, s, d)
    queries /= np.linalg.norm(queries, axis=-1, keepdims=True) + 1e-8

    # Identify naive 16-token stride-sampled indices (matching qwen4_hkv.py Stage 1)
    stride_idx = np.linspace(0, s - 1, 16, dtype=np.int32)
    stride_linspace = set(int(i) for i in stride_idx)
    stride_mod16 = set(range(0, s, 16))
    forbidden_q = stride_linspace | stride_mod16

    # Pick 16 query positions strictly BETWEEN stride sample points (spread across distinct query sub-boxes)
    needle_q_offsets: list[int] = []
    for i in range(n_needles):
        qb_idx = i * 2  # sub-boxes 0, 2, 4, ..., 30
        base_t = qb_idx * q_block_size
        chosen = next(
            (base_t + delta for delta in (7, 9, 11, 13, 5, 3) if (base_t + delta) not in forbidden_q),
            None,
        )
        assert chosen is not None
        needle_q_offsets.append(chosen)

    # Select 16 distant normal key super-boxes (strictly outside sink [0..8) and local [4092..4096))
    needle_sboxes = np.linspace(150, n_sboxes - 150, n_needles, dtype=np.int32)
    assert len(set(needle_sboxes.tolist())) == n_needles

    # Align each single off-stride query token with its target distant key (all norms stay 1.0!)
    for i in range(n_needles):
        sb_id = int(needle_sboxes[i])
        k_tok = sb_id * sbox_size + (i % sbox_size)
        q_tok = needle_q_offsets[i]
        queries[:, q_tok] = keys[k_tok]

    assert np.allclose(np.linalg.norm(keys, axis=-1), 1.0, atol=1e-5)
    assert np.allclose(np.linalg.norm(queries, axis=-1), 1.0, atol=1e-5)

    sboxes = pack_key_sboxes(keys, sbox_size=sbox_size)

    # --- 1. QBox Double-Sided Interval Indexer (ReLU & Dot modes) ---
    cand_qbox_relu = select_candidate_sboxes_chunk(
        queries,
        sboxes,
        top_sboxes=top_sboxes,
        q_block_size=q_block_size,
        mode="relu",
        sink_sboxes=8,
        local_sboxes=4,
    )
    cand_qbox_dot = select_candidate_sboxes_chunk(
        queries,
        sboxes,
        top_sboxes=top_sboxes,
        q_block_size=q_block_size,
        mode="dot",
        sink_sboxes=8,
        local_sboxes=4,
    )
    qbox_relu_hits = sum(int(sb in cand_qbox_relu) for sb in needle_sboxes)
    qbox_dot_hits = sum(int(sb in cand_qbox_dot) for sb in needle_sboxes)

    # --- 2. Naive 16-token stride sampling baseline (same top_sboxes=128 Dual-Channel budget) ---
    q_stride = queries[:, stride_idx, :]  # (H, 16, D)
    inv_sqrt_d = 1.0 / math.sqrt(d)
    ub_st = qbox_ub_numpy(q_stride, q_stride, sboxes.bmin, sboxes.bmax, k_scale=sboxes.bscale)
    mid_st = qbox_mid_numpy(q_stride, q_stride, sboxes.bmin, sboxes.bmax, k_scale=sboxes.bscale)
    ub_st_agg = (np.maximum(ub_st, 0.0).sum(axis=0) * inv_sqrt_d).max(axis=0)
    mid_st_agg = (np.maximum(mid_st, 0.0).sum(axis=0) * inv_sqrt_d).max(axis=0)
    k_u = top_sboxes // 2
    k_m = top_sboxes - k_u
    iu = np.argpartition(-ub_st_agg, k_u - 1)[:k_u]
    im = np.argpartition(-mid_st_agg, k_m - 1)[:k_m]
    cand_stride = np.unique(
        np.concatenate(
            [
                np.arange(8, dtype=np.int32),
                iu.astype(np.int32),
                im.astype(np.int32),
                np.arange(n_sboxes - 4, n_sboxes, dtype=np.int32),
            ]
        )
    )
    stride_hits = sum(int(sb in cand_stride) for sb in needle_sboxes)

    assert qbox_relu_hits == n_needles, f"QBox ReLU recall = {qbox_relu_hits}/{n_needles} (expected 100%)"
    assert qbox_dot_hits == n_needles, f"QBox Dot recall = {qbox_dot_hits}/{n_needles} (expected 100%)"
    assert stride_hits <= 2, (
        f"Expected naive 16-token stride sampling to miss off-stride needles, got {stride_hits}/{n_needles}"
    )


def test_qbox_torch_numpy_parity() -> None:
    """Verify PyTorch CPU QBox helpers match NumPy to < 1e-4 (and < 1e-11 in float64)."""
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(42)

    h, s, n_k, d = 4, 256, 1_024, 128
    q_block_size, sbox_size = 32, 16

    queries_np = rng.normal(0.0, 1.0, size=(h, s, d)).astype(np.float32)
    keys_np = rng.normal(0.0, 1.0, size=(n_k, d)).astype(np.float32)
    sboxes = pack_key_sboxes(keys_np, sbox_size=sbox_size)

    q_lo_np, q_hi_np = build_query_boxes(queries_np, q_block_size=q_block_size)
    k_lo_np, k_hi_np = sboxes.dequantize_bounds(np.float32)

    # 1. Raw qbox_ub parity on dequantized bounds (CPU only)
    ub_np = qbox_ub_numpy(q_lo_np, q_hi_np, k_lo_np, k_hi_np)
    ub_th = qbox_ub_torch(
        torch.from_numpy(q_lo_np),
        torch.from_numpy(q_hi_np),
        torch.from_numpy(k_lo_np),
        torch.from_numpy(k_hi_np),
    ).cpu().numpy()
    assert float(np.max(np.abs(ub_np - ub_th))) < 1e-4

    # 2. Packed int8 + fp16 scale parity (CPU only)
    ub_packed_np = qbox_ub_numpy(q_lo_np, q_hi_np, sboxes.bmin, sboxes.bmax, k_scale=sboxes.bscale)
    ub_packed_th = qbox_ub_torch(
        torch.from_numpy(q_lo_np),
        torch.from_numpy(q_hi_np),
        torch.from_numpy(sboxes.bmin),
        torch.from_numpy(sboxes.bmax),
        k_scale=torch.from_numpy(sboxes.bscale),
    ).cpu().numpy()
    assert float(np.max(np.abs(ub_packed_np - ub_packed_th))) < 1e-4

    # 3. ReLU-summed & Dot-product Dual-Channel score parity (CPU only)
    q_th = torch.from_numpy(queries_np)
    bmin_th = torch.from_numpy(sboxes.bmin)
    bmax_th = torch.from_numpy(sboxes.bmax)
    bs_th = torch.from_numpy(sboxes.bscale)

    ub_relu_np, mid_relu_np = qbox_score_relu_numpy(queries_np, sboxes, q_block_size=q_block_size)
    ub_relu_th, mid_relu_th = qbox_score_relu_torch(q_th, bmin_th, bmax_th, bs_th, q_block_size=q_block_size)
    assert float(np.max(np.abs(ub_relu_np - ub_relu_th.cpu().numpy()))) < 1e-4
    assert float(np.max(np.abs(mid_relu_np - mid_relu_th.cpu().numpy()))) < 1e-4

    scale = 1.0 / math.sqrt(d)
    ub_dot_np, mid_dot_np = qbox_score_dot_numpy(queries_np, sboxes, q_block_size=q_block_size, scale=scale)
    ub_dot_th, mid_dot_th = qbox_score_dot_torch(q_th, bmin_th, bmax_th, bs_th, q_block_size=q_block_size, scale=scale)
    assert float(np.max(np.abs(ub_dot_np - ub_dot_th.cpu().numpy()))) < 1e-4
    assert float(np.max(np.abs(mid_dot_np - mid_dot_th.cpu().numpy()))) < 1e-4

    # 4. Exact float64 parity (< 1e-11)
    q_lo_64 = q_lo_np.astype(np.float64)
    q_hi_64 = q_hi_np.astype(np.float64)
    k_lo_64 = k_lo_np.astype(np.float64)
    k_hi_64 = k_hi_np.astype(np.float64)
    ub64_np = qbox_ub_numpy(q_lo_64, q_hi_64, k_lo_64, k_hi_64)
    ub64_th = qbox_ub_torch(
        torch.from_numpy(q_lo_64),
        torch.from_numpy(q_hi_64),
        torch.from_numpy(k_lo_64),
        torch.from_numpy(k_hi_64),
    ).cpu().numpy()
    assert float(np.max(np.abs(ub64_np - ub64_th))) < 1e-11


def test_qbox_mla_and_causal_edge_cases() -> None:
    """Verify absorbed-space MLA QBox bound (0 violations) and causal/empty edge cases."""
    rng = np.random.default_rng(99)
    h, s, n_k, d_c, d_pe = 4, 128, 512, 64, 32
    q_block_size, sbox_size = 32, 16

    q_nope = rng.normal(0.0, 1.0, size=(h, s, d_c)).astype(np.float32)
    q_pe = rng.normal(0.0, 1.0, size=(h, s, d_pe)).astype(np.float32)
    c_kv = rng.normal(0.0, 1.0, size=(n_k, d_c)).astype(np.float32)
    k_pe = rng.normal(0.0, 1.0, size=(n_k, d_pe)).astype(np.float32)

    c_sb = pack_key_sboxes(c_kv, sbox_size=sbox_size)
    pe_sb = pack_key_sboxes(k_pe, sbox_size=sbox_size)
    scale = 1.0 / math.sqrt(d_c + d_pe)

    ub_mla, _ = qbox_score_mla_numpy(q_nope, q_pe, c_sb, pe_sb, q_block_size=q_block_size, scale=scale)
    exact_mla = (np.matmul(q_nope, c_kv.T) + np.matmul(q_pe, k_pe.T)) * np.float32(scale)
    true_max = exact_mla.reshape(h, s // q_block_size, q_block_size, n_k // sbox_size, sbox_size).max(axis=(0, 2, 4))
    assert int(np.sum(true_max > ub_mla)) == 0

    # Causal cap must exclude all super-boxes >= max_sbox_exclusive
    cands = select_candidate_sboxes_chunk(
        q_nope, c_sb, top_sboxes=12, q_block_size=32, mode="dot", max_sbox_exclusive=10
    )
    assert cands.size > 0 and int(cands.max()) < 10

    # Empty key store returns empty candidate set without error
    empty_sb = pack_key_sboxes(np.empty((0, d_c), dtype=np.float32), sbox_size=16)
    assert select_candidate_sboxes_chunk(q_nope, empty_sb, top_sboxes=16).size == 0


def test_qbox_adversarial_canceling_rounding_zero_violations() -> None:
    """Verify Higham Cauchy-Schwarz margin guarantees 0 float32 split-GEMM violations on tight canceling boxes."""
    rng = np.random.default_rng(20261226)
    n_q, n_k, d = 64, 128, 128
    # Construct near-canceling vectors with large opposite-sign coordinates where split GEMMs
    # accumulate rounding error differently from direct q @ k.T
    half = d // 2
    base_q = rng.uniform(50.0, 200.0, size=(n_q, half)).astype(np.float32)
    q = np.concatenate([base_q, -base_q + rng.normal(0.0, 1e-3, size=(n_q, half)).astype(np.float32)], axis=-1)
    base_k = rng.uniform(50.0, 200.0, size=(n_k, half)).astype(np.float32)
    k = np.concatenate([base_k, base_k + rng.normal(0.0, 1e-3, size=(n_k, half)).astype(np.float32)], axis=-1)

    # Tight point-boxes (q_lo == q_hi == q, k_lo == k_hi == k): zero box slack, pure float32 rounding test!
    ub_np = qbox_ub_numpy(q, q, k, k)
    true_dots = q @ k.T
    assert int(np.sum(true_dots > ub_np)) == 0, (
        f"NumPy QBox float32 rounding violation: max excess={float(np.max(true_dots - ub_np))}"
    )

    # Packed int8 tight boxes (sbox_size=1)
    sboxes = pack_key_sboxes(k, sbox_size=1)
    ub_packed = qbox_ub_numpy(q, q, sboxes.bmin, sboxes.bmax, k_scale=sboxes.bscale)
    assert int(np.sum(true_dots > ub_packed)) == 0

    # Verify PyTorch path matches with 0 violations too when torch is installed
    try:
        import torch
    except ImportError:
        return
    ub_th = qbox_ub_torch(
        torch.from_numpy(q), torch.from_numpy(q), torch.from_numpy(k), torch.from_numpy(k)
    ).cpu().numpy()
    true_th = (torch.from_numpy(q) @ torch.from_numpy(k).T).cpu().numpy()
    assert int(np.sum(true_th > ub_th)) == 0


def test_qbox_validation_midpoint_dtype_and_hub_collapse() -> None:
    """Verify overflow/non-finite ValueError, midpoint(np.dtype), and hub-collapse resistance."""
    # 1. Non-finite and > 127 * 65504.0 inputs must raise ValueError cleanly (no silent inf -> NaN!)
    with pytest.raises(ValueError):
        _fp16_scale_ceil(np.array([127.0 * 65504.0 + 100.0], dtype=np.float32))
    with pytest.raises(ValueError):
        _fp16_scale_ceil(np.array([np.nan], dtype=np.float32))
    with pytest.raises(ValueError):
        _fp16_scale_ceil(np.array([np.inf], dtype=np.float32))
    with pytest.raises(ValueError):
        pack_key_sboxes(np.array([[8.4e6, 0.0, 0.0, 0.0]], dtype=np.float32), sbox_size=1)
    with pytest.raises(ValueError):
        pack_key_sboxes(np.array([[np.nan, 1.0, 2.0, 3.0]], dtype=np.float32), sbox_size=1)
    # Exact boundary 127 * 65504.0 must succeed without overflow
    sb_max = pack_key_sboxes(np.array([[127.0 * 65504.0, -127.0 * 65504.0]], dtype=np.float32), sbox_size=1)
    assert np.all(np.isfinite(sb_max.bscale)) and float(sb_max.bscale[0]) == 65504.0

    # 2. midpoint() must accept both type objects and np.dtype instances
    rng = np.random.default_rng(123)
    sboxes = pack_key_sboxes(rng.normal(size=(32, 16)).astype(np.float32), sbox_size=16)
    m_type = sboxes.midpoint(np.float32)
    m_dtype = sboxes.midpoint(np.dtype(np.float32))
    assert np.array_equal(m_type, m_dtype)
    assert sboxes.midpoint(np.dtype(np.float64)).dtype == np.float64

    # 3. _rank_interleaved_topk hub-collapse resistance (n_qb * budget > 1_000_000)
    # All 2000 query sub-boxes share identical top-120 "hub" columns -> must STILL return full budget=600!
    n_qb, n_kb, budget = 2000, 2000, 600
    scores = rng.uniform(0.0, 1.0, size=(n_qb, n_kb)).astype(np.float32)
    scores[:, :120] = 100.0 + np.arange(120, dtype=np.float32)[None, :]
    picked = _rank_interleaved_topk(scores, budget=budget)
    assert picked.shape == (budget,)
    assert np.unique(picked).size == budget

    # 4. n_qb == 1 fast path must filter non-finite entries (NaN / +inf / -inf)
    row_scores = np.array([[np.nan, np.inf, -np.inf, 1.0, 5.0, 3.0]], dtype=np.float32)
    p1 = _rank_interleaved_topk(row_scores, budget=5)
    assert set(p1.tolist()) == {3, 4, 5}
    p2 = _rank_interleaved_topk(row_scores, budget=2)
    assert set(p2.tolist()) == {4, 5}


def test_qbox_relu_sbox_ub_soundness() -> None:
    """Prove 0 / N violations for `qbox_relu_sbox_ub_numpy` across >22,000 random & adversarial canceling pairs."""
    rng = np.random.default_rng(20261227)

    # 1. Random multi-head RoPE keys & queries: 32 query boxes x 320 super-boxes = 10,240 pairs
    h, s, q_blk, n_k, sb_sz, d = 4, 512, 16, 5_120, 16, 64
    raw_k = rng.normal(0.0, 1.0, size=(n_k, d)).astype(np.float32)
    k_scales = np.exp(rng.uniform(-1.5, 1.5, size=(n_k, 1))).astype(np.float32)
    keys = _apply_rope_numpy(raw_k * k_scales, np.arange(n_k, dtype=np.int32))
    keys[:sb_sz] = 0.0  # all-zero super-box edge case

    sboxes = pack_key_sboxes(keys, sbox_size=sb_sz)
    q_heads = _apply_rope_numpy(
        rng.normal(0.0, 1.2, size=(h, s, d)).astype(np.float32),
        np.arange(n_k, n_k + s, dtype=np.int32),
    )
    inv_sq = 1.0 / math.sqrt(d)

    ub_rand, mid_rand = qbox_relu_sbox_ub_numpy(q_heads, sboxes, q_block_size=q_blk, inv_sq=inv_sq)
    assert ub_rand.shape == (s // q_blk, n_k // sb_sz)
    assert mid_rand.shape == ub_rand.shape
    assert ub_rand.dtype == np.float32 and mid_rand.dtype == np.float32
    assert np.all(np.isfinite(ub_rand)) and np.all(np.isfinite(mid_rand))

    exact_rand = np.maximum(np.matmul(q_heads, keys.T), np.float32(0.0)).sum(axis=0, dtype=np.float32) * np.float32(inv_sq)
    true_max_rand = exact_rand.reshape(s // q_blk, q_blk, n_k // sb_sz, sb_sz).max(axis=(1, 3))
    viol_rand = int(np.sum(true_max_rand > ub_rand))
    assert viol_rand == 0, f"Random multi-head ReLU UB had {viol_rand} / {ub_rand.size} violations!"

    # 2. Adversarial near-canceling multi-head point-boxes (q_block_size=1, sbox_size=1):
    #    64 queries x 192 keys = 12,288 pairs across H=8 heads, zero box slack!
    h_adv, s_adv, nk_adv, d_adv = 8, 64, 192, 128
    half = d_adv // 2
    base_q = rng.uniform(50.0, 200.0, size=(h_adv, s_adv, half)).astype(np.float32)
    q_adv = np.concatenate(
        [base_q, -base_q + rng.uniform(0.0, 2e-2, size=(h_adv, s_adv, half)).astype(np.float32)],
        axis=-1,
    )
    base_k = rng.uniform(50.0, 200.0, size=(nk_adv, half)).astype(np.float32)
    k_adv = np.concatenate(
        [base_k, base_k + rng.normal(0.0, 2e-2, size=(nk_adv, half)).astype(np.float32)],
        axis=-1,
    )
    sb_adv = pack_key_sboxes(k_adv, sbox_size=1)

    for scale_val in (1.0 / math.sqrt(d_adv), 1.0):
        ub_adv, mid_adv = qbox_relu_sbox_ub_numpy(q_adv, sb_adv, q_block_size=1, inv_sq=scale_val)
        assert ub_adv.shape == (s_adv, nk_adv)
        assert mid_adv.shape == (s_adv, nk_adv)
        exact_adv = (
            np.maximum(np.matmul(q_adv, k_adv.T), np.float32(0.0)).sum(axis=0, dtype=np.float32)
            * np.float32(scale_val)
        )
        viol_adv = int(np.sum(exact_adv > ub_adv))
        assert viol_adv == 0, (
            f"Adversarial canceling multi-head ReLU UB (scale={scale_val}) had {viol_adv} / {ub_adv.size} violations! "
            f"max excess={float(np.max(exact_adv - ub_adv))}"
        )

    assert ub_rand.size + ub_adv.size >= 20_000

    # 3. Non-divisible trailing query box, empty sboxes, and validation guards
    ub_tail, _ = qbox_relu_sbox_ub_numpy(q_heads[:, :75, :], sboxes, q_block_size=32, inv_sq=inv_sq)
    assert ub_tail.shape == (3, sboxes.n_sboxes)
    exact_tail = np.maximum(np.matmul(q_heads[:, :75, :], keys.T), np.float32(0.0)).sum(axis=0, dtype=np.float32) * np.float32(inv_sq)
    for qb_i in range(3):
        q0, q1 = qb_i * 32, min((qb_i + 1) * 32, 75)
        tm = exact_tail[q0:q1].reshape(q1 - q0, sboxes.n_sboxes, sb_sz).max(axis=(0, 2))
        assert int(np.sum(tm > ub_tail[qb_i])) == 0

    empty_sb = pack_key_sboxes(np.empty((0, d), dtype=np.float32), sbox_size=16)
    ub_e, mid_e = qbox_relu_sbox_ub_numpy(q_heads, empty_sb, q_block_size=32, inv_sq=inv_sq)
    assert ub_e.shape == (s // 32, 0) and mid_e.shape == (s // 32, 0)

    with pytest.raises(ValueError):
        qbox_relu_sbox_ub_numpy(q_heads, sboxes, q_block_size=32, inv_sq=-1.0)


def test_qbox_higham_norm_underflow_overflow_and_validation() -> None:
    """Regression for P0-1 & P1-5: normal float32 q~1e-23 (q^2 underflow) and q~1e20 (overflow) must have 0 violations."""
    rng = np.random.default_rng(4242)
    n_q, n_k, d = 64, 64, 128
    # 1. Float32 underflow regime: |q_d| ~ 1e-23 -> q_d^2 underflows to 0.0 in naive float32 norm!
    q_tiny = rng.uniform(-1e-23, 1e-23, size=(n_q, d)).astype(np.float32)
    k_raw = rng.uniform(-10.0, 10.0, size=(n_k, d)).astype(np.float32)
    sb = pack_key_sboxes(k_raw, sbox_size=1)
    ub_tiny = qbox_ub_numpy(q_tiny, q_tiny, sb.bmin, sb.bmax, k_scale=sb.bscale)
    exact_tiny = q_tiny @ k_raw.T
    assert int(np.sum(exact_tiny > ub_tiny)) == 0, f"Underflow violation: {int(np.sum(exact_tiny > ub_tiny))}"

    # 2. Multi-head ReLU SBox UB in float32 underflow regime
    q_h_tiny = rng.uniform(-1e-23, 1e-23, size=(4, 16, d)).astype(np.float32)
    ub_r, _ = qbox_relu_sbox_ub_numpy(q_h_tiny, sb, q_block_size=4, inv_sq=1.0 / math.sqrt(d))
    exact_r = np.maximum(np.matmul(q_h_tiny, k_raw.T), np.float32(0.0)).sum(axis=0, dtype=np.float32) * np.float32(1.0 / math.sqrt(d))
    true_max_r = exact_r.reshape(4, 4, n_k).max(axis=1)
    assert int(np.sum(true_max_r > ub_r)) == 0

    # 3. Overflow-safe large float32 inputs (q^2 would overflow float32!)
    q_huge = rng.uniform(-1e16, 1e16, size=(8, d)).astype(np.float32)
    k_zero = np.zeros((4, d), dtype=np.float32)
    ub_huge_z = qbox_ub_numpy(q_huge, q_huge, k_zero, k_zero)
    assert np.all(np.isfinite(ub_huge_z)) and np.all(ub_huge_z >= 0.0)

    # 4. Validation guards: inverted bounds and negative k_scale must raise ValueError
    with pytest.raises(ValueError):
        qbox_ub_numpy(np.ones((2, 4), np.float32), np.zeros((2, 4), np.float32), k_zero[:2, :4], k_zero[:2, :4])
    with pytest.raises(ValueError):
        qbox_ub_numpy(k_zero[:2, :4], k_zero[:2, :4], k_zero[:2, :4], k_zero[:2, :4], k_scale=np.array([-1.0, 1.0], np.float32))

    # 5. PyTorch parity on underflow regime
    try:
        import torch
    except ImportError:
        return
    ub_th = qbox_ub_torch(
        torch.from_numpy(q_tiny),
        torch.from_numpy(q_tiny),
        torch.from_numpy(sb.bmin),
        torch.from_numpy(sb.bmax),
        k_scale=torch.from_numpy(sb.bscale),
    ).cpu().numpy()
    exact_th = (torch.from_numpy(q_tiny) @ torch.from_numpy(k_raw).T).cpu().numpy()
    assert int(np.sum(exact_th > ub_th)) == 0


def test_select_candidate_mla_sboxes_chunk_recalls_non_strided_needle() -> None:
    rng = np.random.default_rng(2026)
    h, s, n_k, d_c, d_pe = 4, 64, 2_048, 64, 16
    sbox_size = 16
    c_keys = rng.normal(0.0, 0.5, size=(n_k, d_c)).astype(np.float32)
    pe_keys = rng.normal(0.0, 0.5, size=(n_k, d_pe)).astype(np.float32)
    q_nope = rng.normal(0.0, 0.5, size=(h, s, d_c)).astype(np.float32)
    q_pe = rng.normal(0.0, 0.5, size=(h, s, d_pe)).astype(np.float32)

    # Plant a modest-norm key at block 77 matched by a non-strided query at t=23
    needle_block = 77
    needle_tok = needle_block * sbox_size + 11
    sig_c = rng.normal(0.0, 1.0, size=(d_c,)).astype(np.float32)
    sig_pe = rng.normal(0.0, 1.0, size=(d_pe,)).astype(np.float32)
    c_keys[needle_tok] = sig_c * 0.6
    pe_keys[needle_tok] = sig_pe * 0.6
    q_nope[0, 23] = sig_c * 3.0
    q_pe[0, 23] = sig_pe * 3.0

    c_sb = pack_key_sboxes(c_keys, sbox_size=sbox_size)
    pe_sb = pack_key_sboxes(pe_keys, sbox_size=sbox_size)

    # Full chunk selection recalls block 77
    sel = select_candidate_mla_sboxes_chunk(
        q_nope,
        q_pe,
        c_sb,
        pe_sb,
        top_sboxes=16,
        q_block_size=16,
        sink_sboxes=2,
        local_sboxes=2,
    )
    assert sel.dtype == np.int32
    assert needle_block in set(sel.tolist())

    # Stride-16 negative control omits t=23 and misses block 77
    sel_strided = select_candidate_mla_sboxes_chunk(
        q_nope[:, ::16],
        q_pe[:, ::16],
        c_sb,
        pe_sb,
        top_sboxes=16,
        q_block_size=1,
        sink_sboxes=2,
        local_sboxes=2,
    )
    assert needle_block not in set(sel_strided.tolist())

    # Edge cases: empty valid range and mismatched layout
    empty = select_candidate_mla_sboxes_chunk(q_nope, q_pe, c_sb, pe_sb, max_sbox_exclusive=0)
    assert empty.size == 0
    pe_sb_mismatch = pack_key_sboxes(pe_keys[:30], sbox_size=15)
    c_sb_mismatch = pack_key_sboxes(c_keys[:30], sbox_size=16)
    with pytest.raises(ValueError):
        select_candidate_mla_sboxes_chunk(q_nope, q_pe, c_sb_mismatch, pe_sb_mismatch)
