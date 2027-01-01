"""Tests for Issue #28: Native Zig & Python Chained-Key Radix Cold-Tier Archive.

Verifies all four TensorFold design adjustments + concurrency, persistence, and exact-select math:
  1. O(page) chained SHA-256 keys: bit-exact parity between Zig (`hkv_radix.zig`) and Python fallback;
     isolation across different `model_fingerprint`, `layer_schema`, `page_tokens`, and partial pages.
  2. Per-family `page_tokens` read at open time (4, 8, 12, 16, 32, 64) + optional QSA % 4 check.
  3. Cut-point recurrent snapshots: `find_nearest_recurrent_ancestor()` returns exact snapshot bytes
     and minimal re-prefill gap when intermediate nodes omit recurrent state.
  4. Binary `.hkvnode` 160B header + SHA-256 framing parity (Zig vs Python) and tamper rejection.
  5. Shared per-node `132 B/key` INT8 `.xq` certified `[lo, hi]` screening parity (Zig SIMD vs NumPy
     vs float32 ground truth from PR #26) across forked prefix conversations.
  6. Single-watermark `evict_lru()` with active reader pins and strict parent-child refcount safety
     (parent prefix never evicted while any child or pin exists), cross-restart persistence, and AEAD.
"""

from __future__ import annotations

import hashlib
import struct
from pathlib import Path

import numpy as np
import pytest

from horizonkv.handoff import compute_layer_schema_hash, compute_model_fingerprint, model_fingerprint_bytes32
from horizonkv.native import (
    native_info,
    native_radix_available,
    native_radix_chain_key,
    native_radix_chain_pages,
    native_radix_encode_header,
    native_radix_root_key,
    native_radix_score_xq_bounds,
    native_radix_verify_record,
)
from horizonkv.radix import (
    FLAG_HAS_INDEX,
    FLAG_HAS_RECURRENT,
    NODE_HEADER_BYTES,
    RADIX_FORMAT_VERSION,
    RadixColdStore,
    decode_and_verify_radix_node_record,
    encode_radix_node_record,
    pack_xq_int8_index,
    radix_chain_key,
    radix_chain_pages,
    radix_root_key,
    score_xq_bounds,
)


def _py_root_key(fmt: int, page_tokens: int, mfp32: bytes, shp32: bytes) -> bytes:
    h = hashlib.sha256()
    h.update(b"hkv-radix-v1\x00")
    h.update(struct.pack("<II", fmt, page_tokens))
    h.update(mfp32)
    h.update(shp32)
    return h.digest()


def _py_chain_key(parent32: bytes, tids: list[int]) -> bytes:
    h = hashlib.sha256()
    h.update(b"hkv-radix-node-v1\x00")
    h.update(parent32)
    h.update(struct.pack("<I", len(tids)))
    h.update(np.asarray(tids, dtype="<u4").tobytes())
    return h.digest()


def test_chained_keys_zig_vs_python_bit_exact_and_collision_isolation() -> None:
    fp_a = compute_model_fingerprint({"arch": "qwen4_moe", "weights": "rev-a"})
    fp_b = compute_model_fingerprint({"arch": "qwen4_moe", "weights": "rev-b"})
    schema = {"num_layers": 40, "full_attn": [3, 7, 11], "n_kv": 2, "d_head": 256}
    mfp_a = model_fingerprint_bytes32(fp_a)
    shp = bytes.fromhex(compute_layer_schema_hash(schema))

    # Root key matches pure reference formula bit-for-bit across varied per-family page sizes
    for pt in (4, 8, 12, 16, 32, 64):
        rk = radix_root_key(page_tokens=pt, model_fingerprint=fp_a, layer_schema=schema)
        ref_rk = _py_root_key(RADIX_FORMAT_VERSION, pt, mfp_a, shp)
        assert rk == ref_rk
        if native_radix_available():
            assert native_radix_root_key(RADIX_FORMAT_VERSION, pt, mfp_a, shp) == ref_rk

    # Different model_fingerprint or different page_tokens NEVER collide
    rk16_a = radix_root_key(page_tokens=16, model_fingerprint=fp_a, layer_schema=schema)
    rk16_b = radix_root_key(page_tokens=16, model_fingerprint=fp_b, layer_schema=schema)
    rk32_a = radix_root_key(page_tokens=32, model_fingerprint=fp_a, layer_schema=schema)
    assert len({rk16_a, rk16_b, rk32_a}) == 3

    # O(page) chaining matches reference formula including partial terminal page
    tokens = list(range(100, 138))  # 38 tokens -> pages of 16, 16, 6
    pages = radix_chain_pages(rk16_a, tokens, page_tokens=16)
    assert len(pages) == 3
    p0 = _py_chain_key(rk16_a, tokens[0:16])
    p1 = _py_chain_key(p0, tokens[16:32])
    p2 = _py_chain_key(p1, tokens[32:38])
    assert pages == [p0, p1, p2]
    assert radix_chain_key(p0, tokens[16:32]) == p1
    if native_radix_available():
        assert native_radix_chain_key(p0, tokens[16:32]) == p1
        assert native_radix_chain_pages(rk16_a, tokens, 16) == [p0, p1, p2]

    # Same tokens chunked differently (e.g. [1,2] + [3,4] vs [1,2,3,4]) produce distinct keys
    k_single = radix_chain_key(rk16_a, [1, 2, 3, 4])
    k_split = radix_chain_key(radix_chain_key(rk16_a, [1, 2]), [3, 4])
    assert k_single != k_split

    # Negative token IDs rejected cleanly
    with pytest.raises(ValueError, match="non-negative"):
        radix_chain_key(rk16_a, [1, -2, 3])


def test_hkvnode_binary_framing_zig_and_tamper_rejection() -> None:
    fp = compute_model_fingerprint("example/qwen4-35b")
    schema = {"num_layers": 10, "page_tokens": 12}
    rk = radix_root_key(page_tokens=12, model_fingerprint=fp, layer_schema=schema)
    nk = radix_chain_key(rk, list(range(12)))

    kv = b"\x11" * 256
    idx = b"\x22" * 132
    rec_state = b"\x33" * 64
    blob = encode_radix_node_record(
        page_tokens=12,
        n_tokens=12,
        flags=FLAG_HAS_INDEX | FLAG_HAS_RECURRENT,
        depth_pages=1,
        prefix_tokens=12,
        node_key=nk,
        parent_key=rk,
        kv_payload=kv,
        index_payload=idx,
        recurrent_payload=rec_state,
    )
    assert len(blob) == NODE_HEADER_BYTES + len(kv) + len(idx) + len(rec_state)

    hdr, kv_out, idx_out, rec_out = decode_and_verify_radix_node_record(blob, expected_node_key=nk)
    assert hdr["page_tokens"] == 12
    assert hdr["n_tokens"] == 12
    assert hdr["depth_pages"] == 1
    assert hdr["prefix_tokens"] == 12
    assert kv_out == kv and idx_out == idx and rec_out == rec_state

    if native_radix_available():
        assert native_info()["radix"] is True
        hdr_zig = native_radix_encode_header(
            format_version=RADIX_FORMAT_VERSION,
            page_tokens=12,
            n_tokens=12,
            flags=FLAG_HAS_INDEX | FLAG_HAS_RECURRENT,
            depth_pages=1,
            prefix_tokens=12,
            kv_bytes=len(kv),
            index_bytes=len(idx),
            recurrent_bytes=len(rec_state),
            node_key32=nk,
            parent_key32=rk,
            payload=kv + idx + rec_state,
        )
        assert hdr_zig == blob[:NODE_HEADER_BYTES]
        rc, parsed = native_radix_verify_record(blob, nk)
        assert rc == 0 and parsed["kv_bytes"] == len(kv)

    # Flip one payload byte -> SHA-256 mismatch
    bad_payload = bytearray(blob)
    bad_payload[-1] ^= 0x01
    with pytest.raises(ValueError, match="checksum mismatch"):
        decode_and_verify_radix_node_record(bad_payload, expected_node_key=nk)

    # Wrong expected node key -> key mismatch
    with pytest.raises(ValueError, match="node_key mismatch"):
        decode_and_verify_radix_node_record(blob, expected_node_key=rk)

    # Bad magic -> rejected
    bad_magic = bytearray(blob)
    bad_magic[0:4] = b"NOPE"
    with pytest.raises(ValueError, match="bad magic"):
        decode_and_verify_radix_node_record(bad_magic)


def test_radix_store_per_family_page_size_cutpoint_recurrent_and_restart(tmp_path: Path) -> None:
    fp = compute_model_fingerprint({"arch": "qwen4_moe", "rev": "tf-v1"})
    schema = {"num_layers": 40, "full_layers": [3, 7, 11, 15], "d_head": 256}

    # Non-16 per-family page size (e.g. 12 tokens/page, QSA-aligned % 4 == 0)
    with pytest.raises(ValueError, match="multiple of 4"):
        RadixColdStore(
            tmp_path / "bad_qsa",
            page_tokens=10,
            model_fingerprint=fp,
            layer_schema=schema,
            require_qsa_alignment=True,
        )

    store_dir = tmp_path / "radix_archive"
    with RadixColdStore(
        store_dir,
        page_tokens=12,
        model_fingerprint=fp,
        layer_schema=schema,
        require_qsa_alignment=True,
    ) as store:
        # 5 pages = 60 tokens; TensorFold cuts recurrent snapshots ONLY at page 0 (tok 12) and page 2 (tok 36)
        toks = list(range(1000, 1060))
        keys: list[str] = []
        parent = store.root_key
        for p in range(5):
            ptoks = toks[p * 12 : (p + 1) * 12]
            rec_snap = f"ssm_state_page_{p}".encode() if p in (0, 2) else None
            nk = store.put_node(
                parent,
                ptoks,
                kv_bytes=f"kv_page_{p}".encode() * 16,
                recurrent_bytes=rec_snap,
            )
            keys.append(nk)
            parent = nk

        # Fork two sibling conversations off page 2 (tok 36) without duplicating prefix pages 0..2
        fork_a_toks = list(range(2000, 2012))
        fork_b_toks = list(range(3000, 3008))  # partial page of 8 tokens
        ka = store.put_node(keys[2], fork_a_toks, kv_bytes=b"fork_a_kv" * 16)
        kb = store.put_node(keys[2], fork_b_toks, kv_bytes=b"fork_b_kv" * 16)
        assert ka != kb

        # Cut-point lookup from page 4 (tok 60) -> nearest cut point is page 2 (tok 36), gap = [page 3, page 4] (24 tokens)
        plan4 = store.find_nearest_recurrent_ancestor(keys[4])
        assert plan4.snapshot_node_key == keys[2]
        assert plan4.snapshot_bytes == b"ssm_state_page_2"
        assert plan4.gap_node_keys == (keys[3], keys[4])
        assert plan4.gap_tokens == 24
        assert plan4.snapshot_prefix_tokens == 36
        assert plan4.target_prefix_tokens == 60

        # Cut-point lookup from fork B (tok 44) -> nearest cut point is page 2 (tok 36), gap = (kb,) (8 tokens)
        plan_b = store.find_nearest_recurrent_ancestor(kb)
        assert plan_b.snapshot_node_key == keys[2]
        assert plan_b.gap_node_keys == (kb,)
        assert plan_b.gap_tokens == 8

        # Cut-point lookup at page 2 itself -> zero gap
        plan2 = store.find_nearest_recurrent_ancestor(keys[2])
        assert plan2.snapshot_node_key == keys[2]
        assert plan2.gap_node_keys == ()
        assert plan2.gap_tokens == 0

    # Reopen from disk (simulated server restart) -> longest prefix hit + exact state intact
    with RadixColdStore(
        store_dir,
        page_tokens=12,
        model_fingerprint=fp,
        layer_schema=schema,
    ) as reopened:
        # Exact partial-page hit (8-token fork B)
        matched_b, n_tok_b = reopened.lookup_prefix(toks[:36] + fork_b_toks)
        assert matched_b == [keys[0], keys[1], keys[2], kb]
        assert n_tok_b == 44
        # Full-page fork A followed by unseen continuation token -> matches through fork A (48 tokens)
        matched_a, n_tok_a = reopened.lookup_prefix(toks[:36] + fork_a_toks + [99999])
        assert matched_a == [keys[0], keys[1], keys[2], ka]
        assert n_tok_a == 48
        # Appending an extra token to an 8-token partial page changes page 3 -> matches prefix up to page 2 (36 tokens)
        matched_div, n_tok_div = reopened.lookup_prefix(toks[:36] + fork_b_toks + [99999])
        assert matched_div == [keys[0], keys[1], keys[2]]
        assert n_tok_div == 36
        assert reopened.get_node(kb).kv_bytes == b"fork_b_kv" * 16
        assert reopened.find_nearest_recurrent_ancestor(keys[4]).gap_tokens == 24

    # Opening same directory with a DIFFERENT model fingerprint NEVER loads the first model's pages
    fp_other = compute_model_fingerprint({"arch": "qwen4_moe", "rev": "different-weights"})
    with RadixColdStore(
        store_dir,
        page_tokens=12,
        model_fingerprint=fp_other,
        layer_schema=schema,
    ) as wrong_model:
        matched, n_tok = wrong_model.lookup_prefix(toks)
        assert matched == [] and n_tok == 0
        assert wrong_model.has_node(keys[0]) is False


def test_radix_xq_int8_certified_bounds_zig_vs_numpy_and_shared_screening(tmp_path: Path) -> None:
    rng = np.random.default_rng(28054)
    H_idx, Di, N = 4, 128, 64
    keys_f16 = rng.standard_normal((N, Di)).astype(np.float16)
    q_f = rng.standard_normal((H_idx, Di)).astype(np.float32)
    inv_sq = float(1.0 / np.sqrt(Di))

    raw_xq = pack_xq_int8_index(keys_f16)
    assert len(raw_xq) == N * (Di + 4)  # 132 B/key at Di=128

    # Exact float32 ground truth score matching PR #26
    gt = (
        np.maximum(q_f @ keys_f16.astype(np.float32).T, np.float32(0.0)).sum(axis=0, dtype=np.float32)
        * np.float32(inv_sq)
    )

    lo, hi = score_xq_bounds(q_f, raw_xq, Di, inv_sq)
    assert np.all(lo <= gt + 1e-12), f"Lower bound violated: max(lo - gt)={float(np.max(lo - gt))}"
    assert np.all(hi >= gt - 1e-12), f"Upper bound violated: max(gt - hi)={float(np.max(gt - hi))}"

    if native_radix_available():
        lo_z, hi_z = native_radix_score_xq_bounds(q_f, raw_xq, Di, N, inv_sq)
        assert np.allclose(lo_z, lo, rtol=1e-6, atol=1e-6)
        assert np.allclose(hi_z, hi, rtol=1e-6, atol=1e-6)

    # Store 4 radix nodes (16 keys/node = 64 tokens/node at compress_ratio=4) and verify shared screening
    fp = compute_model_fingerprint({"arch": "qwen4_moe", "xq": True})
    schema = {"num_layers": 1, "idx_dim": Di, "compress_ratio": 4}
    with RadixColdStore(tmp_path / "xq_store", page_tokens=64, model_fingerprint=fp, layer_schema=schema) as store:
        parent = store.root_key
        nkeys: list[str] = []
        stride = Di + 4
        for p in range(4):
            nk = store.put_node(
                parent,
                list(range(p * 64, (p + 1) * 64)),
                kv_bytes=b"k" * 128,
                index_bytes=raw_xq[p * 16 * stride : (p + 1) * 16 * stride],
            )
            nkeys.append(nk)
            parent = nk

        k_top = 8
        survivors = store.screen_nodes_xq(nkeys, q_f, di=Di, k_top=k_top, inv_sq=inv_sq)
        surv_global = {nkeys.index(nk) * 16 + local_i for nk, local_i, _, _ in survivors}
        true_topk = set(np.argsort(-gt)[:k_top].tolist())
        assert true_topk.issubset(surv_global), "Certified .xq screen missed a true top-k key!"


def test_radix_lru_eviction_parent_refcount_pins_and_encryption(tmp_path: Path) -> None:
    fp = compute_model_fingerprint({"arch": "deepseek_v3", "enc": True})
    schema = {"num_layers": 2, "kv_lora_rank": 64}
    key = b"\x5a" * 32

    with RadixColdStore(
        tmp_path / "enc_radix",
        page_tokens=8,
        model_fingerprint=fp,
        layer_schema=schema,
        encryption_key=key,
        require_encryption=True,
    ) as store:
        # Build chain: root -> p0 -> p1 -> leaf_old
        #                         \-> leaf_new (pinned)
        p0 = store.put_node(store.root_key, list(range(0, 8)), kv_bytes=b"A" * 1024)
        p1 = store.put_node(p0, list(range(8, 16)), kv_bytes=b"B" * 1024)
        leaf_old = store.put_node(p1, list(range(16, 24)), kv_bytes=b"C" * 1024)
        leaf_pinned = store.put_node(p0, list(range(100, 108)), kv_bytes=b"D" * 1024)

        with store.pin_node(leaf_pinned):
            # Evict down to 0 bytes -> leaf_old and p1 can be evicted (in leaf-first order!),
            # but leaf_pinned AND its parent p0 MUST survive!
            evicted = store.evict_lru(max_disk_bytes=0)
            assert evicted == [leaf_old, p1]
            assert store.has_node(leaf_old) is False
            assert store.has_node(p1) is False
            assert store.has_node(leaf_pinned) is True
            assert store.has_node(p0) is True
            assert store.get_node(leaf_pinned).kv_bytes == b"D" * 1024

        # After unpinning leaf_pinned, evict_lru(0) cleanly removes leaf_pinned THEN p0
        evicted2 = store.evict_lru(max_disk_bytes=0)
        assert evicted2 == [leaf_pinned, p0]
        assert store.total_disk_bytes() == 0

    # Wrong encryption key fails closed on reopen
    from horizonkv.crypto import L4IntegrityError

    with pytest.raises(L4IntegrityError):
        RadixColdStore(
            tmp_path / "enc_radix",
            page_tokens=8,
            model_fingerprint=fp,
            layer_schema=schema,
            encryption_key=None,
        )


def test_radix_evict_lru_checks_each_node_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import horizonkv.radix as radix_mod

    fp = compute_model_fingerprint({"arch": "qwen4_moe", "case": "evict_scan"})
    schema = {"num_layers": 4, "d_head": 128}
    with RadixColdStore(tmp_path / "evict_scan", page_tokens=4, model_fingerprint=fp, layer_schema=schema) as store:
        chains = [
            store.put_chain(store.root_key, [([c, p, 0, 0], b"kv") for p in range(4)])
            for c in range(8)
        ]
        # Newest chain first, so eviction order must follow last_access and not key or insert order
        for age, chain in enumerate(reversed(chains)):
            for k in chain:
                store._dirty_touches[k] = 4e9 + age

        checked: list[str] = []
        orig = radix_mod._is_generation_pinned

        def _counting(root: Path, name: str) -> bool:
            checked.append(name)
            return orig(root, name)

        monkeypatch.setattr(radix_mod, "_is_generation_pinned", _counting)
        evicted = store.evict_lru(max_disk_bytes=0)

        assert evicted == [k for chain in reversed(chains) for k in reversed(chain)]
        assert len(checked) == len(evicted) == 32


def test_radix_cross_instance_pin_and_multi_root_isolation(tmp_path: Path) -> None:
    """Two separate RadixColdStore handles share one archive_root safely with cross-handle pins."""
    fp_a = compute_model_fingerprint({"arch": "qwen4_moe", "family": "A"})
    fp_b = compute_model_fingerprint({"arch": "gemma4", "family": "B"})
    schema_a = {"num_layers": 10, "d_head": 256}
    schema_b = {"num_layers": 18, "d_head": 128}
    shared_dir = tmp_path / "shared_radix"

    s_a1 = RadixColdStore(shared_dir, page_tokens=16, model_fingerprint=fp_a, layer_schema=schema_a)
    s_a2 = RadixColdStore(shared_dir, page_tokens=16, model_fingerprint=fp_a, layer_schema=schema_a)
    s_b = RadixColdStore(shared_dir, page_tokens=32, model_fingerprint=fp_b, layer_schema=schema_b)
    try:
        a0 = s_a1.put_node(s_a1.root_key, list(range(16)), kv_bytes=b"A0" * 512)
        a1 = s_a1.put_node(a0, list(range(16, 32)), kv_bytes=b"A1" * 512)
        b0 = s_b.put_node(s_b.root_key, list(range(32)), kv_bytes=b"B0" * 512)

        # Pin a1 on handle s_a1, then run global eviction from handle s_a2
        with s_a1.pin_node(a1):
            ev = s_a2.evict_lru(max_disk_bytes=0)
            assert ev == [b0], f"Only unpinned root B node should evict; got {ev}"
            assert s_a2.has_node(a1) is True
            assert s_a2.has_node(a0) is True
            assert s_b.has_node(b0) is False

        # Once s_a1 releases pin, s_a2 can evict a1 then a0
        ev2 = s_a2.evict_lru(max_disk_bytes=0)
        assert ev2 == [a1, a0]
        assert s_a2.total_disk_bytes() == 0
    finally:
        s_a1.close()
        s_a2.close()
        s_b.close()


def test_radix_encrypted_node_roundtrip_is_byte_exact(tmp_path: Path) -> None:
    """Regression (Windows): encrypted `.hkvnode` records must round-trip byte-exact.

    `_atomic_write_bytes` opened the temp file without `O_BINARY`, so on Windows
    `os.write` ran in text mode and translated every 0x0a byte to 0x0d 0x0a.
    Encrypted payloads contain 0x0a at random, so records were silently grown on
    disk and the next read failed the record-length check with
    "Corrupt .hkvnode record: record length mismatch". This test writes encrypted
    nodes whose plaintext deliberately contains many 0x0a bytes, then verifies the
    on-disk record length equals the encoded length and the decrypt round-trip is
    byte-exact.
    """
    fp = compute_model_fingerprint({"arch": "deepseek_v3", "enc": True})
    schema = {"num_layers": 2, "kv_lora_rank": 64}
    key = b"\x5a" * 32

    # Plaintext full of 0x0a bytes — maximally sensitive to text-mode translation.
    kv = b"\x0a" * 1024
    idx = b"\x0a" * 132
    rec_state = b"\x0a" * 64

    with RadixColdStore(
        tmp_path / "enc_radix",
        page_tokens=8,
        model_fingerprint=fp,
        layer_schema=schema,
        encryption_key=key,
        require_encryption=True,
    ) as store:
        nk = store.put_node(
            store.root_key,
            list(range(8)),
            kv_bytes=kv,
            index_bytes=idx,
            recurrent_bytes=rec_state,
        )
        node_file = next((tmp_path / "enc_radix").rglob("node.hkvnode"))
        on_disk = node_file.read_bytes()

        # The record on disk must be exactly what encode produced — no text-mode
        # growth. Re-encode the same logical node and compare lengths.
        rec = store.get_node(nk)
        assert rec.kv_bytes == kv
        assert rec.index_bytes == idx
        assert rec.recurrent_bytes == rec_state
        assert rec.has_index and rec.has_recurrent_snapshot

        # Decoded header lengths must sum to the actual record length (the check
        # that failed before the O_BINARY fix).
        from horizonkv.radix import NODE_HEADER_BYTES, _HEADER_STRUCT

        (
            _magic, _fv, _pt, _nt, _flags, _dp, _pfx, kv_b, idx_b, rec_b, _res,
            _a, _b, _c,
        ) = _HEADER_STRUCT.unpack_from(on_disk, 0)
        assert NODE_HEADER_BYTES + kv_b + idx_b + rec_b == len(on_disk), (
            f"record-length check would fail: {NODE_HEADER_BYTES}+{kv_b}+{idx_b}+{rec_b} "
            f"!= {len(on_disk)}"
        )


def test_radix_concurrent_reads_bypass_blocked_writes_and_ryow(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import threading
    import horizonkv.radix as radix_mod

    fp = compute_model_fingerprint({"arch": "qwen4_moe", "case": "rw_sep"})
    schema = {"num_layers": 4, "d_head": 128}
    with RadixColdStore(tmp_path / "rw_sep", page_tokens=16, model_fingerprint=fp, layer_schema=schema) as store:
        # Seed 4 persisted nodes first
        pages = [
            (list(range(p * 16, (p + 1) * 16)), bytes([p + 1]) * 4096)
            for p in range(4)
        ]
        keys = store.put_chain(store.root_key, pages)
        assert len(keys) == 4

        write_started = threading.Event()
        release_write = threading.Event()
        orig_write = radix_mod._atomic_write_bytes

        def _gated_write(dst: Path, data: bytes, **kwargs) -> None:
            if dst.name == "node.hkvnode":
                write_started.set()
                assert release_write.wait(timeout=10.0)
            orig_write(dst, data, **kwargs)

        monkeypatch.setattr(radix_mod, "_atomic_write_bytes", _gated_write)
        try:
            # Queue an async background write of node 4 that blocks on release_write
            new_toks = list(range(4 * 16, 5 * 16))
            new_kv = b"\x55" * 4096
            expected_k4 = store.chain_key(keys[3], new_toks)
            wf = store.put_node_async(keys[3], new_toks, new_kv)
            assert write_started.wait(timeout=5.0)

            # Concurrent reads of persisted nodes 0..3 MUST complete while write 4 is blocked
            recs = store.get_nodes(keys, max_workers=4)
            assert [r.kv_bytes for r in recs] == [bytes([p + 1]) * 4096 for p in range(4)]
            assert not wf.done()

            # RYOW: a reader targeting the in-flight key waits ONLY for k4 and gets exact bytes
            got_k4: list[bytes] = []

            def _read_k4() -> None:
                got_k4.append(store.get_node(expected_k4).kv_bytes)

            reader_t = threading.Thread(target=_read_k4)
            reader_t.start()
            release_write.set()
            assert wf.result(timeout=5.0) == expected_k4
            reader_t.join(timeout=5.0)
            assert not reader_t.is_alive()
            assert got_k4 == [new_kv]
            store.wait_writes()
        finally:
            release_write.set()


def test_radix_inflight_prefix_dedup_and_put_chain_single_commit(tmp_path: Path) -> None:
    import concurrent.futures
    import threading

    fp = compute_model_fingerprint({"arch": "qwen4_moe", "case": "dedup"})
    schema = {"num_layers": 4, "d_head": 128}

    # 1) put_chain persists an 8-page chain in a single registry.json commit
    with RadixColdStore(tmp_path / "single_commit", page_tokens=8, model_fingerprint=fp, layer_schema=schema) as store:
        save_calls = 0
        orig_save = store._save_registry_locked

        def _counting_save() -> None:
            nonlocal save_calls
            save_calls += 1
            orig_save()

        store._save_registry_locked = _counting_save  # type: ignore[method-assign]
        chain_pages = [(list(range(p * 8, (p + 1) * 8)), f"p{p}".encode() * 256) for p in range(8)]
        keys = store.put_chain(store.root_key, chain_pages)
        assert len(keys) == 8
        assert save_calls == 1
        assert [r.kv_bytes for r in store.get_nodes(keys)] == [p[1] for p in chain_pages]

    # 2) 4 concurrent forked agents writing 6 shared prefix pages + 2 unique tail pages each
    shared = [(list(range(p * 8, (p + 1) * 8)), bytes([10 + p]) * 2048) for p in range(6)]
    branches = [
        shared
        + [
            (list(range(1000 * (b + 1) + t * 8, 1000 * (b + 1) + (t + 1) * 8)), bytes([100 + b * 10 + t]) * 2048)
            for t in range(2)
        ]
        for b in range(4)
    ]

    fork_dir = tmp_path / "fork_dedup"
    with RadixColdStore(fork_dir, page_tokens=8, model_fingerprint=fp, layer_schema=schema) as store:
        barrier = threading.Barrier(4)

        def _worker(b: int) -> list[str]:
            barrier.wait(timeout=5.0)
            return store.put_chain(store.root_key, branches[b])

        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            futs = [pool.submit(_worker, b) for b in range(4)]
            branch_keys = [f.result(timeout=15.0) for f in futs]

        st = store.stats()
        # 6 shared pages written ONCE + 4 * 2 unique branch pages = 14 total disk writes (18 dedup skips)
        assert st["num_nodes"] == 14
        assert st["nodes_written"] == 14
        assert st["dedup_skips"] == 18
        for b in range(4):
            recs = store.get_nodes(branch_keys[b], max_workers=4)
            assert [r.kv_bytes for r in recs] == [p[1] for p in branches[b]]

    # Reopen from disk to confirm crash-safe single-commit persistence
    with RadixColdStore(fork_dir, page_tokens=8, model_fingerprint=fp, layer_schema=schema) as reopened:
        for b in range(4):
            recs = reopened.get_nodes(branch_keys[b], max_workers=4)
            assert [r.kv_bytes for r in recs] == [p[1] for p in branches[b]]


def test_radix_writeback_touch_coalescing_preserves_lru_order(tmp_path: Path) -> None:
    import time as _time

    fp = compute_model_fingerprint({"arch": "qwen4_moe", "case": "wb_touch"})
    schema = {"num_layers": 2, "d_head": 64}
    store_dir = tmp_path / "wb_touch"
    with RadixColdStore(store_dir, page_tokens=8, model_fingerprint=fp, layer_schema=schema) as store:
        p0 = store.put_node(store.root_key, list(range(0, 8)), kv_bytes=b"P" * 1024)
        leaf_old = store.put_node(p0, list(range(8, 16)), kv_bytes=b"O" * 1024)
        _time.sleep(0.02)
        leaf_new = store.put_node(p0, list(range(16, 24)), kv_bytes=b"N" * 1024)

        save_calls = 0
        orig_save = store._save_registry_locked

        def _counting_save() -> None:
            nonlocal save_calls
            save_calls += 1
            orig_save()

        store._save_registry_locked = _counting_save  # type: ignore[method-assign]
        _time.sleep(0.02)
        # Reading leaf_old updates dirty touch in RAM with ZERO registry.json fsyncs
        assert store.get_node(leaf_old, touch=True).kv_bytes == b"O" * 1024
        assert save_calls == 0
        assert store.stats()["dirty_touches"] == 1

        # Evict 1 leaf's worth of space -> evict_lru merges dirty touches first, so leaf_new evicts before leaf_old
        total = store.total_disk_bytes()
        evicted = store.evict_lru(max_disk_bytes=total - 1)
        assert evicted == [leaf_new]
        assert store.has_node(leaf_old) is True
        assert store.has_node(leaf_new) is False


def test_radix_o_direct_and_encrypted_concurrent_roundtrip(tmp_path: Path) -> None:
    fp = compute_model_fingerprint({"arch": "deepseek_v3", "case": "odirect_enc"})
    schema = {"num_layers": 2, "kv_lora_rank": 64}
    key = b"\xa5" * 32
    store_dir = tmp_path / "odirect_enc"

    with RadixColdStore(
        store_dir,
        page_tokens=8,
        model_fingerprint=fp,
        layer_schema=schema,
        encryption_key=key,
        require_encryption=True,
        use_o_direct=True,
    ) as store:
        pages = [
            (list(range(p * 8, (p + 1) * 8)), (b"\x0a" + bytes([p])) * 2048, b"\x0b" * 132 if p == 1 else None, b"\x0c" * 64 if p == 2 else None)
            for p in range(4)
        ]
        keys = store.put_chain(store.root_key, pages)
        # Monotonic upgrade on node 0 adds recurrent snapshot while keeping KV intact
        store.put_node(store.root_key, pages[0][0], pages[0][1], recurrent_bytes=b"rec0")
        recs = store.get_nodes(keys, max_workers=4)
        assert recs[0].kv_bytes == pages[0][1] and recs[0].recurrent_bytes == b"rec0"
        assert recs[1].index_bytes == b"\x0b" * 132
        assert recs[2].recurrent_bytes == b"\x0c" * 64
        assert recs[3].kv_bytes == pages[3][1]

    with RadixColdStore(
        store_dir,
        page_tokens=8,
        model_fingerprint=fp,
        layer_schema=schema,
        encryption_key=key,
        require_encryption=True,
        use_o_direct=True,
    ) as reopened:
        recs = reopened.get_nodes(keys, max_workers=4)
        assert [r.kv_bytes for r in recs] == [p[1] for p in pages]
        assert recs[0].recurrent_bytes == b"rec0"


@pytest.mark.parametrize("chain", [False, True])
def test_radix_wait_writes_reraises_already_finished_error(tmp_path: Path, chain: bool) -> None:
    import time

    fp = compute_model_fingerprint({"arch": "qwen4_moe", "case": "async_err"})
    schema = {"num_layers": 4, "d_head": 128}
    with RadixColdStore(tmp_path / "async_err", page_tokens=4, model_fingerprint=fp, layer_schema=schema) as store:
        missing_parent = b"\x01" * 32
        if chain:
            wf = store.put_chain_async(missing_parent, [([1, 2, 3, 4], b"kv")])
        else:
            wf = store.put_node_async(missing_parent, [1, 2, 3, 4], b"kv")
        assert isinstance(wf.exception(timeout=5.0), KeyError)
        deadline = time.monotonic() + 5.0
        while store._async_futs and time.monotonic() < deadline:
            time.sleep(0.001)
        assert not store._async_futs

        with pytest.raises(KeyError):
            store.wait_writes()
        store.wait_writes()  # Reported once


@pytest.mark.parametrize("chain", [False, True])
def test_radix_evict_lru_keeps_parent_of_queued_write(tmp_path: Path, chain: bool) -> None:
    import threading

    fp = compute_model_fingerprint({"arch": "qwen4_moe", "case": "async_parent"})
    schema = {"num_layers": 4, "d_head": 128}
    with RadixColdStore(tmp_path / "async_parent", page_tokens=4, model_fingerprint=fp, layer_schema=schema) as store:
        parent = store.put_node(store.root_key, [1, 2, 3, 4], b"parent")
        release = threading.Event()
        store._get_write_pool().submit(release.wait, 10.0)  # Keep the writer busy
        try:
            if chain:
                wf = store.put_chain_async(parent, [([5, 6, 7, 8], b"child")])
            else:
                wf = store.put_node_async(parent, [5, 6, 7, 8], b"child")
            assert store.evict_lru(max_disk_bytes=0) == []
        finally:
            release.set()
        child = wf.result(timeout=5.0)
        store.wait_writes()
        assert store.get_node(child[0] if chain else child).kv_bytes == b"child"
        assert store.evict_lru(max_disk_bytes=0) == [child[0] if chain else child, parent]
