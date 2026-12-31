"""Tests for BrowSA length-calibrated variable-chunk QBox scoring & KV page packing."""

from __future__ import annotations

import math

import numpy as np
import pytest

from horizonkv import (
    BrowSAPackingPlan,
    PackedVariableKeyChunks,
    browsa_count_fetched_pages,
    browsa_pack_chunk_order,
    browsa_score_chunks_numpy,
    browsa_worst_case_distance_matrix,
    pack_variable_key_chunks,
)
from horizonkv.qbox import _average_linkage_linear_order, qbox_ub_exact_corners


def _attaining_unit_query(
    b_a: np.ndarray, u_a: np.ndarray, b_b: np.ndarray, u_b: np.ndarray
) -> np.ndarray:
    """Analytical unit query attaining BrowSA Eq. 5 worst-case score distance (Appendix A.5)."""
    x = b_a.astype(np.float64) - b_b.astype(np.float64)
    y = u_a.astype(np.float64) - u_b.astype(np.float64)
    abs_x = np.abs(x)
    v_pos = np.maximum(0.0, abs_x + y)
    v_neg = np.maximum(0.0, abs_x - y)
    n_pos = float(np.linalg.norm(v_pos))
    n_neg = float(np.linalg.norm(v_neg))
    sign_x = np.where(x >= 0.0, 1.0, -1.0)
    if n_pos >= n_neg:
        if n_pos == 0.0:
            return np.zeros_like(x)
        return (sign_x * v_pos) / n_pos
    if n_neg == 0.0:
        return np.zeros_like(x)
    return (-sign_x * v_neg) / n_neg


def _naive_average_linkage_order(dist_matrix: np.ndarray) -> list[int]:
    """Reference O(K^3) average-linkage ordering for exact equivalence verification."""
    k = int(dist_matrix.shape[0])
    if k <= 2:
        return list(range(k))
    clusters: list[list[int]] = [[i] for i in range(k)]
    while len(clusters) > 1:
        best_d = math.inf
        best_pair = (0, 1)
        for i in range(len(clusters)):
            ci = clusters[i]
            for j in range(i + 1, len(clusters)):
                cj = clusters[j]
                avg_d = float(dist_matrix[np.ix_(ci, cj)].mean())
                if avg_d < best_d:
                    best_d = avg_d
                    best_pair = (i, j)
        i, j = best_pair
        merged = clusters[i] + clusters[j] if min(clusters[i]) < min(clusters[j]) else clusters[j] + clusters[i]
        clusters[i] = merged
        clusters.pop(j)
    return clusters[0]


def test_browsa_alpha_zero_matches_exact_minmax_qbox_bound() -> None:
    """At alpha=0.0, S(q, C_j) equals exact min-max QBox bound <q^+, M_j> + <q^-, m_j>."""
    rng = np.random.default_rng(2026)
    n_keys, head_dim = 512, 64
    keys = rng.standard_normal((n_keys, head_dim)).astype(np.float32)
    spans = [(0, 17), (17, 49), (49, 130), (130, 311), (311, 512)]
    chunks = pack_variable_key_chunks(keys, spans, ref_len=32.0, alpha=0.0)
    assert isinstance(chunks, PackedVariableKeyChunks)
    assert chunks.n_chunks == len(spans)
    assert chunks.n_kv_heads is None

    queries = rng.standard_normal((12, head_dim)).astype(np.float32)
    scale = 1.0 / math.sqrt(head_dim)
    got = browsa_score_chunks_numpy(queries, chunks, scale=scale)
    assert got.shape == (12, len(spans))

    # Compare against exact per-span min-max boxes and qbox_ub_exact_corners
    k_lo = np.stack([keys[s:e].min(axis=0) for s, e in spans], axis=0)
    k_hi = np.stack([keys[s:e].max(axis=0) for s, e in spans], axis=0)
    expected = (np.maximum(queries, 0.0) @ k_hi.T + np.minimum(queries, 0.0) @ k_lo.T) * scale
    np.testing.assert_allclose(got, expected, rtol=1e-5, atol=1e-5)

    ub_exact = qbox_ub_exact_corners(queries[None, :, :], queries[None, :, :], k_lo, k_hi)[0] * scale
    np.testing.assert_allclose(got, ub_exact, rtol=1e-5, atol=1e-5)

    # Single 1D query path matches first row of 2D query path
    got_1d = browsa_score_chunks_numpy(queries[0], chunks, scale=scale)
    assert got_1d.shape == (len(spans),)
    np.testing.assert_allclose(got_1d, got[0], rtol=1e-6, atol=1e-6)


def test_browsa_worst_case_distance_proposition_exactness() -> None:
    """Verify BrowSA Eq. 5 upper bound over 5,000 unit queries and analytical tight equality."""
    rng = np.random.default_rng(77)
    m, d = 14, 48
    centers = rng.standard_normal((m, d)).astype(np.float32)
    half_widths = np.abs(rng.standard_normal((m, d))).astype(np.float32) * 0.6

    dist = browsa_worst_case_distance_matrix(centers, half_widths)
    assert dist.shape == (m, m)
    np.testing.assert_array_equal(np.diag(dist), np.zeros(m, dtype=np.float32))
    np.testing.assert_array_equal(dist, dist.T)
    assert np.all(dist >= 0.0)

    # 5,000 random unit queries must never exceed D_worst(a, b)
    q_rand = rng.standard_normal((5000, d)).astype(np.float64)
    q_rand /= np.linalg.norm(q_rand, axis=1, keepdims=True)
    b64 = centers.astype(np.float64)
    u64 = half_widths.astype(np.float64)
    scores = q_rand @ b64.T + np.abs(q_rand) @ u64.T  # (5000, M)
    max_obs = np.max(np.abs(scores[:, :, None] - scores[:, None, :]), axis=0)
    assert np.all(max_obs <= dist.astype(np.float64) + 1e-5)

    # Analytical attaining unit query q* hits exact equality for every pair (a, b)
    for a in range(m):
        for b in range(a + 1, m):
            q_star = _attaining_unit_query(b64[a], u64[a], b64[b], u64[b])
            if np.linalg.norm(q_star) > 0.0:
                np.testing.assert_allclose(np.linalg.norm(q_star), 1.0, atol=1e-12)
            s_a = float(q_star @ b64[a] + np.abs(q_star) @ u64[a])
            s_b = float(q_star @ b64[b] + np.abs(q_star) @ u64[b])
            np.testing.assert_allclose(abs(s_a - s_b), float(dist[a, b]), rtol=1e-5, atol=1e-5)


def test_browsa_length_calibration_rescues_short_needle_over_wide_boilerplate() -> None:
    """Short semantic needle (L=16) beats wide noisy boilerplate (L=192) at alpha=0.25, not alpha=0."""
    head_dim = 64
    needle_chunk_idx = 6

    for seed in (202604, 202605, 202606, 202607, 202608):
        rng = np.random.default_rng(seed)
        q_vec = rng.standard_normal(head_dim).astype(np.float32)
        q_vec /= np.linalg.norm(q_vec)

        # Build 12 wide boilerplate chunks (L=192 each) + 1 short planted needle chunk (L=16)
        spans: list[tuple[int, int]] = []
        segs: list[np.ndarray] = []
        pos = 0
        for idx in range(13):
            if idx == needle_chunk_idx:
                seg_len = 16
                # Tightly aligned short semantic needle whose raw UB (~3.5) trails wide boilerplate (~4.7)
                # yet whose calibrated score (~3.7) clearly beats calibrated boilerplate (~3.0).
                seg = (
                    2.5 * q_vec[None, :] + 0.10 * rng.standard_normal((seg_len, head_dim))
                ).astype(np.float32)
            else:
                seg_len = 192
                # Zero-mean high-variance boilerplate whose 192-token coordinate envelope inflates raw UB
                seg = (0.28 * rng.standard_normal((seg_len, head_dim))).astype(np.float32)
            segs.append(seg)
            spans.append((pos, pos + seg_len))
            pos += seg_len
        keys = np.concatenate(segs, axis=0)

        chunks_raw = pack_variable_key_chunks(keys, spans, ref_len=32.0, alpha=0.0)
        chunks_cal = pack_variable_key_chunks(keys, spans, ref_len=32.0, alpha=0.25)

        scores_raw = browsa_score_chunks_numpy(q_vec, chunks_raw)
        scores_cal = browsa_score_chunks_numpy(q_vec, chunks_cal)

        # Negative control: uncalibrated bounding box (alpha=0) ranks wide boilerplate above the short needle
        assert int(np.argmax(scores_raw)) != needle_chunk_idx
        # Calibrated BrowSA (alpha=0.25) ranks the short needle #1
        assert int(np.argmax(scores_cal)) == needle_chunk_idx


def test_browsa_gqa_pooling_and_packing_reduces_physical_pages_with_exact_attention() -> None:
    """Average-linkage KV packing reduces physical 64-tok page fetches >= 1.4x and preserves exact attention."""
    rng = np.random.default_rng(1337)
    h_kv, h_q, d = 4, 16, 64
    n_topics = 6
    chunks_per_topic = 10
    chunk_len = 16  # 4 chunks per 64-token physical page
    page_size = 64

    # Construct 1 protected prefix + 60 interleaved multi-topic movable chunks + 1 protected suffix
    topic_dirs = rng.standard_normal((h_kv, n_topics, d)).astype(np.float32)
    topic_dirs /= np.linalg.norm(topic_dirs, axis=-1, keepdims=True)

    segs_k: list[np.ndarray] = []
    segs_v: list[np.ndarray] = []
    spans: list[tuple[int, int]] = []
    chunk_topics: list[int] = []
    pos = 0

    def _append_chunk(k_seg: np.ndarray, topic_id: int) -> None:
        nonlocal pos
        seg_l = int(k_seg.shape[1])
        segs_k.append(k_seg)
        segs_v.append(rng.standard_normal((h_kv, seg_l, d)).astype(np.float32))
        spans.append((pos, pos + seg_l))
        chunk_topics.append(topic_id)
        pos += seg_l

    # Prefix sink chunk (protected)
    _append_chunk(rng.standard_normal((h_kv, 64, d)).astype(np.float32) * 0.2, -1)
    # Interleaved topics across the sequence so logical order fragments topics across pages
    for rep in range(chunks_per_topic):
        for t in range(n_topics):
            base = topic_dirs[:, t : t + 1, :] * 2.5
            noise = rng.standard_normal((h_kv, chunk_len, d)).astype(np.float32) * 0.15
            _append_chunk((base + noise).astype(np.float32), t)
    # Local suffix window chunk (protected)
    _append_chunk(rng.standard_normal((h_kv, 64, d)).astype(np.float32) * 0.2, -2)

    keys = np.concatenate(segs_k, axis=1)  # (H_kv, N, D)
    vals = np.concatenate(segs_v, axis=1)  # (H_kv, N, D)
    n_keys = int(keys.shape[1])

    chunks = pack_variable_key_chunks(keys, spans, ref_len=32.0, alpha=0.25)
    assert chunks.n_kv_heads == h_kv

    plan = browsa_pack_chunk_order(
        chunks, page_size=page_size, protect_prefix_chunks=1, protect_suffix_chunks=1
    )
    assert isinstance(plan, BrowSAPackingPlan)
    assert plan.page_size == page_size
    assert plan.n_pages == (n_keys + page_size - 1) // page_size
    # Protected boundaries stay pinned
    assert int(plan.chunk_order[0]) == 0
    assert int(plan.chunk_order[-1]) == chunks.n_chunks - 1
    # Strict bijection on [0, N)
    np.testing.assert_array_equal(np.sort(plan.token_perm), np.arange(n_keys, dtype=np.int32))
    np.testing.assert_array_equal(plan.token_perm[plan.inv_token_perm], np.arange(n_keys, dtype=np.int32))
    np.testing.assert_array_equal(plan.inv_token_perm[plan.token_perm], np.arange(n_keys, dtype=np.int32))

    # Within-chunk token order is preserved
    for cid in range(chunks.n_chunks):
        s0, s1 = int(chunks.spans[cid, 0]), int(chunks.spans[cid, 1])
        phys = plan.inv_token_perm[s0:s1]
        np.testing.assert_array_equal(phys, np.arange(phys[0], phys[0] + (s1 - s0), dtype=np.int32))

    # Query aligned to topic 0 using GQA mean pooling selects topic 0 chunks
    gqa_group = h_q // h_kv
    q_base = np.repeat(topic_dirs[:, 0, :], gqa_group, axis=0)
    q_heads = (q_base + rng.standard_normal((h_q, d)) * 0.05).astype(np.float32)

    scores_pooled = browsa_score_chunks_numpy(q_heads, chunks, scale=1.0 / math.sqrt(d), pool_gqa=True)
    scores_unpooled = browsa_score_chunks_numpy(q_heads, chunks, scale=1.0 / math.sqrt(d), pool_gqa=False)
    assert scores_pooled.shape == (h_kv, chunks.n_chunks)
    assert scores_unpooled.shape == (h_q, chunks.n_chunks)

    # Select prefix + suffix + top-10 chunks by mean GQA score
    mean_scores = scores_pooled.mean(axis=0)
    top_chunks = set(np.argsort(-mean_scores)[:chunks_per_topic].tolist()) | {0, chunks.n_chunks - 1}
    mask = np.zeros((n_keys,), dtype=np.bool_)
    for cid in top_chunks:
        s0, s1 = int(chunks.spans[cid, 0]), int(chunks.spans[cid, 1])
        mask[s0:s1] = True

    pages_unpacked = browsa_count_fetched_pages(mask, None, page_size=page_size)
    pages_packed = browsa_count_fetched_pages(mask, plan.inv_token_perm, page_size=page_size)
    assert pages_unpacked >= 1.4 * pages_packed

    # Exact attention invariance: running softmax attention on packed vs unpacked retained tokens matches
    def _sparse_attn(k_buf: np.ndarray, v_buf: np.ndarray, keep_slots: np.ndarray) -> np.ndarray:
        ks = k_buf[:, keep_slots, :].astype(np.float64)
        vs = v_buf[:, keep_slots, :].astype(np.float64)
        outs = []
        for h in range(h_q):
            kh = ks[h // gqa_group]
            vh = vs[h // gqa_group]
            logits = (kh @ q_heads[h].astype(np.float64)) / math.sqrt(d)
            logits -= logits.max()
            w = np.exp(logits)
            w /= w.sum()
            outs.append(w @ vh)
        return np.stack(outs, axis=0)

    logical_slots = np.flatnonzero(mask)
    packed_keys = keys[:, plan.token_perm, :]
    packed_vals = vals[:, plan.token_perm, :]
    physical_slots = np.sort(plan.inv_token_perm[logical_slots])

    out_unpacked = _sparse_attn(keys, vals, logical_slots)
    out_packed = _sparse_attn(packed_keys, packed_vals, physical_slots)
    np.testing.assert_allclose(out_packed, out_unpacked, rtol=1e-12, atol=1e-12)


def test_browsa_average_linkage_matches_naive_reference() -> None:
    """Fast O(K^2) cached-min average-linkage ordering matches O(K^3) reference identically."""
    rng = np.random.default_rng(999)
    for k in (1, 2, 3, 7, 25):
        a = rng.standard_normal((k, 16)).astype(np.float32)
        u = np.abs(rng.standard_normal((k, 16))).astype(np.float32)
        dist = browsa_worst_case_distance_matrix(a, u).astype(np.float64)
        assert _average_linkage_linear_order(dist) == _naive_average_linkage_order(dist)

    # Exact-tie distance matrices (equal distances & block ties) must also match deterministically
    tie_all = np.ones((8, 8), dtype=np.float64) - np.eye(8, dtype=np.float64)
    assert _average_linkage_linear_order(tie_all) == _naive_average_linkage_order(tie_all)

    tie_blocks = np.full((9, 9), 5.0, dtype=np.float64)
    np.fill_diagonal(tie_blocks, 0.0)
    for grp in ([0, 3, 6], [1, 4, 7], [2, 5, 8]):
        for i in grp:
            for j in grp:
                if i != j:
                    tie_blocks[i, j] = 1.0
    assert _average_linkage_linear_order(tie_blocks) == _naive_average_linkage_order(tie_blocks)


def test_browsa_3d_queries_and_empty_and_validation_edge_cases() -> None:
    """Cover 3D (H_q, S, D) queries, empty/small inputs, and strict input validation."""
    rng = np.random.default_rng(42)
    keys3 = rng.standard_normal((2, 32, 16)).astype(np.float32)
    chunks3 = pack_variable_key_chunks(keys3, [(0, 16), (16, 32)], ref_len=32.0, alpha=0.25)

    q3 = rng.standard_normal((4, 5, 16)).astype(np.float32)
    s_pool = browsa_score_chunks_numpy(q3, chunks3, pool_gqa=True)
    s_all = browsa_score_chunks_numpy(q3, chunks3, pool_gqa=False)
    assert s_pool.shape == (2, 5, 2)
    assert s_all.shape == (4, 5, 2)

    # Empty keys / spans handled cleanly
    empty_chunks = pack_variable_key_chunks(np.empty((0, 16), dtype=np.float32), [])
    assert empty_chunks.n_chunks == 0
    assert browsa_score_chunks_numpy(np.zeros((16,), dtype=np.float32), empty_chunks).shape == (0,)
    empty_plan = browsa_pack_chunk_order(empty_chunks)
    assert empty_plan.n_pages == 0 and empty_plan.token_perm.size == 0
    assert browsa_count_fetched_pages(np.empty((0,), dtype=np.bool_)) == 0

    # 1-chunk and 2-chunk packing with boundary protection (plus head_reduce="max" & over-protected bounds)
    plan_small = browsa_pack_chunk_order(chunks3, page_size=16, protect_prefix_chunks=1, protect_suffix_chunks=1)
    np.testing.assert_array_equal(plan_small.chunk_order, np.array([0, 1], dtype=np.int32))
    plan_max = browsa_pack_chunk_order(
        chunks3, page_size=16, protect_prefix_chunks=0, protect_suffix_chunks=0, head_reduce="max"
    )
    np.testing.assert_array_equal(plan_max.chunk_order, np.array([0, 1], dtype=np.int32))
    plan_all_prot = browsa_pack_chunk_order(chunks3, page_size=16, protect_prefix_chunks=5, protect_suffix_chunks=5)
    np.testing.assert_array_equal(plan_all_prot.chunk_order, np.array([0, 1], dtype=np.int32))

    # Validation errors
    with pytest.raises(ValueError, match="ref_len"):
        pack_variable_key_chunks(keys3, [(0, 32)], ref_len=0.0)
    with pytest.raises(ValueError, match="alpha"):
        pack_variable_key_chunks(keys3, [(0, 32)], alpha=-0.1)
    with pytest.raises(ValueError, match="non-overlapping"):
        pack_variable_key_chunks(keys3, [(0, 20), (16, 32)])
    with pytest.raises(ValueError, match="0 <= start < end"):
        pack_variable_key_chunks(keys3, [(0, 0), (0, 32)])
    with pytest.raises(ValueError, match="contiguous partition"):
        gapped = pack_variable_key_chunks(keys3, [(0, 10), (16, 32)])
        browsa_pack_chunk_order(gapped)
    with pytest.raises(ValueError, match="positive multiple"):
        browsa_score_chunks_numpy(np.zeros((3, 16), dtype=np.float32), chunks3)
    with pytest.raises(ValueError, match="scale"):
        browsa_score_chunks_numpy(np.zeros((4, 16), dtype=np.float32), chunks3, scale=-1.0)
    with pytest.raises(ValueError, match="half_widths must be nonnegative"):
        browsa_worst_case_distance_matrix(np.zeros((2, 8)), -np.ones((2, 8)))
    with pytest.raises(ValueError, match="non-finite"):
        bad_q = np.zeros((4, 16), dtype=np.float32)
        bad_q[0, 0] = np.nan
        browsa_score_chunks_numpy(bad_q, chunks3)
