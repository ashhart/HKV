"""Unit & cross-compatibility tests for HorizonKV's Zig native core (`horizonkv/_native/hkv_native.zig`)."""

from __future__ import annotations

import math
import os
from pathlib import Path

import numpy as np
import pytest

from horizonkv.crypto import L4IntegrityError, L4SessionCipher
from horizonkv.native import (
    native_aead_available,
    native_available,
    native_dcbox_score_mla,
    native_decrypt_records,
    native_encrypt_records,
    native_info,
    native_pread_parallel,
    native_sbox_score_qwen4,
)

_needs_native = pytest.mark.skipif(not native_available(), reason="Zig native library not built")


@_needs_native
def test_zig_aead_bit_exact_cross_compat_and_tamper():
    info = native_info()
    assert info["loaded"] is True
    assert info["backend"] == "zig"
    assert info["aead"] is True
    assert native_aead_available() is True

    key = os.urandom(32)
    sc_py = L4SessionCipher(master_key=key)
    sc_py._use_native_aead = False
    sc_zig = L4SessionCipher(master_key=key, session_salt=sc_py.session_salt)
    assert sc_zig._use_native_aead is True

    try:
        lc_py = sc_py.for_layer(5)
        lc_zig = sc_zig.for_layer(5)
        rng = np.random.default_rng(1234)
        for cnt in (1, 7, 32, 128):
            rec_sz = 256
            pt = rng.integers(0, 256, size=cnt * rec_sz, dtype=np.uint8).tobytes()
            enc_py = lc_py.encrypt_records("kv", 42, pt, rec_sz)
            enc_zig = lc_zig.encrypt_records("kv", 42, pt, rec_sz)
            assert enc_zig == enc_py, f"Zig vs Python ciphertext mismatch for cnt={cnt}"
            assert lc_zig.decrypt_records("kv", 42, enc_py, rec_sz) == pt
            assert lc_py.decrypt_records("kv", 42, enc_zig, rec_sz) == pt

            # Selected-record decryption across arbitrary subset
            sel = np.array([0, cnt - 1, cnt // 2], dtype=np.int32)
            sel_py = lc_py.decrypt_selected_records("kv", 42, enc_zig, rec_sz, sel)
            sel_zig = lc_zig.decrypt_selected_records("kv", 42, enc_zig, rec_sz, sel)
            assert sel_zig == sel_py

        # Tamper bit flip -> MUST fail closed with L4IntegrityError
        bad = bytearray(enc_zig)
        bad[40] ^= 0x01
        with pytest.raises(L4IntegrityError):
            lc_zig.decrypt_records("kv", 42, bytes(bad), rec_sz)

        # Anti-rollback epoch enforcement -> old epoch record after bump_epoch MUST fail closed!
        lc_zig.bump_epoch("kv", from_idx=50)
        with pytest.raises(L4IntegrityError, match="Rollback|epoch"):
            lc_zig.decrypt_records("kv", 42, enc_zig, rec_sz)
        # Re-encrypt at epoch 1 -> passes
        enc_ep1 = lc_zig.encrypt_records("kv", 50, pt[: 8 * rec_sz], rec_sz)
        assert lc_zig.decrypt_records("kv", 50, enc_ep1, rec_sz) == pt[: 8 * rec_sz]
    finally:
        sc_py.release()
        sc_zig.release()


@_needs_native
def test_zig_pread_parallel_exact_bytes(tmp_path: Path):
    p = tmp_path / "parallel_read.bin"
    payload = os.urandom(3 * 1024 * 1024 + 137)  # > 3 MiB non-aligned
    p.write_bytes(payload)
    fd = os.open(str(p), os.O_RDONLY)
    try:
        got_full = native_pread_parallel(fd, len(payload), 0, num_threads=8)
        assert got_full == payload
        got_slice = native_pread_parallel(fd, 1_234_567, 777_777, num_threads=8)
        assert got_slice == payload[777_777 : 777_777 + 1_234_567]
    finally:
        os.close(fd)


@_needs_native
def test_zig_simd_qwen4_sbox_and_mla_dcbox_exact_parity():
    rng = np.random.default_rng(2026)

    # 1. Qwen4 Super-Box parity (Zig @Vector SIMD vs NumPy fp32/fp64 reference)
    H_idx, Di, N = 4, 128, 512
    q_f = rng.standard_normal((H_idx, Di)).astype(np.float32)
    sbox_dt = np.dtype([("bmin", np.int8, (Di,)), ("bmax", np.int8, (Di,)), ("bscale", np.float16), ("pad", np.uint16)], align=False)
    srecs = np.empty((N,), dtype=sbox_dt)
    lo = rng.integers(-120, 0, size=(N, Di), dtype=np.int8)
    hi = rng.integers(0, 121, size=(N, Di), dtype=np.int8)
    srecs["bmin"] = lo
    srecs["bmax"] = hi
    srecs["bscale"] = rng.uniform(0.01, 0.25, size=(N,)).astype(np.float16)
    srecs["pad"] = 0
    inv_sq = 1.0 / math.sqrt(Di)

    ub_z, mid_z = native_sbox_score_qwen4(q_f, srecs, sbox_dt.itemsize, N, inv_sq)

    q_pos = np.maximum(q_f, 0.0)
    q_neg = np.minimum(q_f, 0.0)
    q_l2 = np.linalg.norm(q_f.astype(np.float64), axis=-1, keepdims=True)
    bmin_f = srecs["bmin"].astype(np.float32)
    bmax_f = srecs["bmax"].astype(np.float32)
    bs_f = srecs["bscale"].astype(np.float32)
    k_l2 = np.linalg.norm(np.maximum(np.abs(bmin_f), np.abs(bmax_f)).astype(np.float64), axis=-1)
    margin = ((Di + 4) * (2.0**-22) * (q_l2 * (k_l2 * bs_f.astype(np.float64))[None, :])).astype(np.float32)
    ub_ref = np.maximum((q_pos @ bmax_f.T + q_neg @ bmin_f.T) * bs_f[None, :] + margin, 0.0).sum(axis=0) * inv_sq
    mid_ref = np.maximum((q_f @ ((bmin_f + bmax_f) * 0.5).T) * bs_f[None, :], 0.0).sum(axis=0) * inv_sq

    np.testing.assert_allclose(ub_z, ub_ref, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(mid_z, mid_ref, rtol=1e-5, atol=1e-5)

    # 2. MLA DC-Box parity (Zig @Vector SIMD vs NumPy reference)
    nq, d_c, d_pe, Nb = 8, 512, 64, 512
    qc = rng.standard_normal((nq, d_c)).astype(np.float32)
    qpe = rng.standard_normal((nq, d_pe)).astype(np.float32)
    box_dt = np.dtype(
        [
            ("bmin_c", np.int8, (d_c,)),
            ("bmax_c", np.int8, (d_c,)),
            ("bmin_pe", np.int8, (d_pe,)),
            ("bmax_pe", np.int8, (d_pe,)),
            ("sc_c", np.float16),
            ("sc_pe", np.float16),
        ],
        align=False,
    )
    boxes = np.empty((Nb,), dtype=box_dt)
    boxes["bmin_c"] = rng.integers(-120, 0, size=(Nb, d_c), dtype=np.int8)
    boxes["bmax_c"] = rng.integers(0, 121, size=(Nb, d_c), dtype=np.int8)
    boxes["bmin_pe"] = rng.integers(-120, 0, size=(Nb, d_pe), dtype=np.int8)
    boxes["bmax_pe"] = rng.integers(0, 121, size=(Nb, d_pe), dtype=np.int8)
    boxes["sc_c"] = rng.uniform(0.01, 0.25, size=(Nb,)).astype(np.float16)
    boxes["sc_pe"] = rng.uniform(0.01, 0.25, size=(Nb,)).astype(np.float16)

    ub_m, mid_m = native_dcbox_score_mla(qc, qpe, boxes, box_dt.itemsize, Nb, num_threads=4)

    # Verify exact parity against NumPy reference
    bmin_cf, bmax_cf = boxes["bmin_c"].astype(np.float32), boxes["bmax_c"].astype(np.float32)
    bmin_pf, bmax_pf = boxes["bmin_pe"].astype(np.float32), boxes["bmax_pe"].astype(np.float32)
    scc, scp = boxes["sc_c"].astype(np.float32), boxes["sc_pe"].astype(np.float32)
    qc_l2 = np.linalg.norm(qc.astype(np.float64), axis=-1, keepdims=True)
    qp_l2 = np.linalg.norm(qpe.astype(np.float64), axis=-1, keepdims=True)
    kc_l2 = np.linalg.norm(np.maximum(np.abs(bmin_cf), np.abs(bmax_cf)).astype(np.float64), axis=-1)
    kp_l2 = np.linalg.norm(np.maximum(np.abs(bmin_pf), np.abs(bmax_pf)).astype(np.float64), axis=-1)
    marg = (
        (d_c + 4) * (2.0**-22) * (qc_l2 * (kc_l2 * scc.astype(np.float64))[None, :])
        + (d_pe + 4) * (2.0**-22) * (qp_l2 * (kp_l2 * scp.astype(np.float64))[None, :])
    ).astype(np.float32)
    ub_m_ref = (
        (np.maximum(qc, 0.0) @ bmax_cf.T + np.minimum(qc, 0.0) @ bmin_cf.T) * scc[None, :]
        + (np.maximum(qpe, 0.0) @ bmax_pf.T + np.minimum(qpe, 0.0) @ bmin_pf.T) * scp[None, :]
        + marg
    )
    mid_m_ref = (
        (qc @ ((bmin_cf + bmax_cf) * 0.5).T) * scc[None, :]
        + (qpe @ ((bmin_pf + bmax_pf) * 0.5).T) * scp[None, :]
    )
    np.testing.assert_allclose(ub_m, ub_m_ref, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(mid_m, mid_m_ref, rtol=1e-4, atol=1e-4)


@_needs_native
def test_zig_simd_edge_shapes_i8_min_and_pool_reuse():
    """Verify Q_TILE=4 + remainder paths, non-SIMD-aligned dims, i8=-128 abs, and pool reuse."""
    rng = np.random.default_rng(9800)

    # Non-multiple-of-16 dim + i8=-128 extreme + >512 sboxes (triggers persistent pool)
    for H_idx, Di, Ns in ((1, 63, 600), (5, 65, 700), (4, 128, 1024)):
        q_f = rng.standard_normal((H_idx, Di)).astype(np.float32)
        sbox_dt = np.dtype(
            [("bmin", np.int8, (Di,)), ("bmax", np.int8, (Di,)), ("bscale", np.float16), ("pad", np.uint16)],
            align=False,
        )
        srecs = np.empty((Ns,), dtype=sbox_dt)
        srecs["bmin"] = rng.integers(-128, 1, size=(Ns, Di), dtype=np.int8)
        srecs["bmax"] = rng.integers(0, 128, size=(Ns, Di), dtype=np.int8)
        # Force -128 extreme values in box 0 and box Ns-1 to verify overflow-free SIMD abs/L2
        srecs["bmin"][0, :] = -128
        srecs["bmax"][0, :] = 127
        srecs["bmin"][-1, :] = -128
        srecs["bmax"][-1, :] = -128
        srecs["bscale"] = rng.uniform(0.01, 0.25, size=(Ns,)).astype(np.float16)
        srecs["pad"] = 0
        inv_sq = 1.0 / math.sqrt(Di)

        ub_z, mid_z = native_sbox_score_qwen4(q_f, srecs, sbox_dt.itemsize, Ns, inv_sq)

        q_pos = np.maximum(q_f, 0.0)
        q_neg = np.minimum(q_f, 0.0)
        q_l2 = np.linalg.norm(q_f.astype(np.float64), axis=-1, keepdims=True)
        bmin_f = srecs["bmin"].astype(np.float32)
        bmax_f = srecs["bmax"].astype(np.float32)
        bs_f = srecs["bscale"].astype(np.float32)
        k_l2 = np.linalg.norm(np.maximum(np.abs(bmin_f), np.abs(bmax_f)).astype(np.float64), axis=-1)
        margin = ((Di + 4) * (2.0**-22) * (q_l2 * (k_l2 * bs_f.astype(np.float64))[None, :])).astype(np.float32)
        ub_ref = np.maximum((q_pos @ bmax_f.T + q_neg @ bmin_f.T) * bs_f[None, :] + margin, 0.0).sum(axis=0) * inv_sq
        sum_guard = (H_idx + 2) * (2.0**-22)
        ub_ref = ub_ref + sum_guard * ub_ref
        mid_ref = np.maximum((q_f @ ((bmin_f + bmax_f) * 0.5).T) * bs_f[None, :], 0.0).sum(axis=0) * inv_sq

        np.testing.assert_allclose(ub_z, ub_ref, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(mid_z, mid_ref, rtol=1e-5, atol=1e-5)

    # MLA DC-Box across odd nq (1, 3, 5) + odd dims + varying thread counts (1, 4, 8) on persistent pool
    for nq, d_c, d_pe, Nb in ((1, 63, 17, 600), (5, 129, 33, 800)):
        qc = rng.standard_normal((nq, d_c)).astype(np.float32)
        qpe = rng.standard_normal((nq, d_pe)).astype(np.float32)
        box_dt = np.dtype(
            [
                ("bmin_c", np.int8, (d_c,)),
                ("bmax_c", np.int8, (d_c,)),
                ("bmin_pe", np.int8, (d_pe,)),
                ("bmax_pe", np.int8, (d_pe,)),
                ("sc_c", np.float16),
                ("sc_pe", np.float16),
            ],
            align=False,
        )
        boxes = np.empty((Nb,), dtype=box_dt)
        boxes["bmin_c"] = rng.integers(-128, 1, size=(Nb, d_c), dtype=np.int8)
        boxes["bmax_c"] = rng.integers(0, 128, size=(Nb, d_c), dtype=np.int8)
        boxes["bmin_pe"] = rng.integers(-128, 1, size=(Nb, d_pe), dtype=np.int8)
        boxes["bmax_pe"] = rng.integers(0, 128, size=(Nb, d_pe), dtype=np.int8)
        boxes["bmin_c"][0, :] = -128
        boxes["bmax_c"][0, :] = -128
        boxes["sc_c"] = rng.uniform(0.01, 0.25, size=(Nb,)).astype(np.float16)
        boxes["sc_pe"] = rng.uniform(0.01, 0.25, size=(Nb,)).astype(np.float16)

        ub1, mid1 = native_dcbox_score_mla(qc, qpe, boxes, box_dt.itemsize, Nb, num_threads=1)
        for nt in (4, 8):
            ubn, midn = native_dcbox_score_mla(qc, qpe, boxes, box_dt.itemsize, Nb, num_threads=nt)
            np.testing.assert_array_equal(ubn, ub1)
            np.testing.assert_array_equal(midn, mid1)
