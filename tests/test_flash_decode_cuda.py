"""Unit & GPU parity tests for portable HIP/CUDA Split-K INT8 FlashDecode."""

from __future__ import annotations

import math
import os

import pytest

torch = pytest.importorskip("torch")

from horizonkv.flash_decode_cuda import (  # noqa: E402
    SUPPORTED_NATIVE_HEAD_DIMS,
    flash_decode_int8_cuda,
    has_native_flash_decode_ext,
    select_wavefit_batch_splits,
    select_wavefit_split_k,
)

# The native HIP/CUDA extension needs a full toolchain (Ninja + a host C++ compiler +
# the CUDA/HIP toolkit). Without it the library itself gracefully falls back to the
# PyTorch reference, but these GPU parity tests assert on the *native* path — so they
# should skip (not fail) when the extension cannot be built. Set
# HKV_REQUIRE_NATIVE_FLASH_DECODE=1 to turn the skip back into a hard failure.
_native_ext_available = torch.cuda.is_available() and has_native_flash_decode_ext()
_requires_native = os.environ.get("HKV_REQUIRE_NATIVE_FLASH_DECODE") == "1"
_skip_native = pytest.mark.skipif(
    not _native_ext_available and not _requires_native,
    reason=(
        "Native HIP/CUDA FlashDecode extension unavailable (needs Ninja + host C++ "
        "compiler + CUDA/HIP toolkit); set HKV_REQUIRE_NATIVE_FLASH_DECODE=1 to "
        "require it instead of skipping."
    ),
)


def _quantize_int8(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    amax = x.abs().amax(dim=-1).clamp(min=1e-12)
    scale = amax / 127.0
    q = torch.round(x / scale.unsqueeze(-1)).clamp(-127, 127).to(torch.int8)
    return q, scale


def _fp64_reference(
    q: torch.Tensor,
    k_q: torch.Tensor,
    v_q: torch.Tensor,
    k_sc: torch.Tensor,
    v_sc: torch.Tensor,
    res_v: torch.Tensor | None = None,
    res_log_z: torch.Tensor | None = None,
) -> torch.Tensor:
    n_q, d = q.shape
    n_kv = k_q.shape[1]
    has_res = res_v is not None and res_log_z is not None
    if k_q.shape[0] == 0:
        if not has_res:
            return torch.zeros((n_q, d), dtype=torch.float64)
        rlz = res_log_z.to(torch.float64)
        rv = res_v.to(torch.float64)
        active = torch.isfinite(rlz).unsqueeze(-1)
        return torch.where(active, rv, torch.zeros_like(rv))
    gqa = n_q // n_kv
    qf = q.to(torch.float64)
    kf = (k_q.to(torch.float64) * k_sc.to(torch.float64).unsqueeze(-1)).repeat_interleave(gqa, dim=1)
    vf = (v_q.to(torch.float64) * v_sc.to(torch.float64).unsqueeze(-1)).repeat_interleave(gqa, dim=1)
    scores = torch.einsum("hd,thd->ht", qf, kf) / math.sqrt(float(d))
    if not has_res:
        probs = torch.softmax(scores, dim=-1)
        return torch.einsum("ht,thd->hd", probs, vf)
    rlz = res_log_z.to(torch.float64)
    rv = res_v.to(torch.float64)
    m_act = scores.amax(dim=-1)
    l_act = torch.exp(scores - m_act.unsqueeze(-1)).sum(dim=-1)
    o_act = torch.einsum("ht,thd->hd", torch.exp(scores - m_act.unsqueeze(-1)), vf)
    m_new = torch.maximum(m_act, rlz)
    w_act = torch.exp(m_act - m_new)
    w_res = torch.where(torch.isfinite(rlz), torch.exp(rlz - m_new), torch.zeros_like(rlz))
    denom = (w_act * l_act + w_res).clamp(min=1e-30)
    return (w_act.unsqueeze(-1) * o_act + w_res.unsqueeze(-1) * rv) / denom.unsqueeze(-1)


@pytest.mark.parametrize(
    "n_q,n_kv,n_active,head_dim",
    [(32, 8, 64, 128), (8, 8, 0, 128), (8, 4, 16, 64), (16, 2, 33, 256)],
)
def test_flash_decode_int8_cpu_fallback(n_q: int, n_kv: int, n_active: int, head_dim: int) -> None:
    g = torch.Generator().manual_seed(123 + n_active + head_dim)
    q = torch.randn((n_q, head_dim), generator=g)
    k = torch.randn((n_active, n_kv, head_dim), generator=g)
    v = torch.randn((n_active, n_kv, head_dim), generator=g)
    k_q, k_sc = (
        _quantize_int8(k)
        if n_active > 0
        else (torch.empty((0, n_kv, head_dim), dtype=torch.int8), torch.empty((0, n_kv)))
    )
    v_q, v_sc = (
        _quantize_int8(v)
        if n_active > 0
        else (torch.empty((0, n_kv, head_dim), dtype=torch.int8), torch.empty((0, n_kv)))
    )

    ref = _fp64_reference(q, k_q, v_q, k_sc, v_sc)
    out = flash_decode_int8_cuda(q, k_q, v_q, k_sc, v_sc)
    assert out.shape == (n_q, head_dim)
    torch.testing.assert_close(out.to(torch.float64), ref, rtol=1e-4, atol=1e-5)


def test_flash_decode_int8_rejects_partial_residual_args() -> None:
    q = torch.randn((4, 64))
    k_q = torch.zeros((8, 2, 64), dtype=torch.int8)
    v_q = torch.zeros((8, 2, 64), dtype=torch.int8)
    sc = torch.ones((8, 2))
    with pytest.raises(ValueError, match="both be provided"):
        flash_decode_int8_cuda(q, k_q, v_q, sc, sc, res_v=torch.zeros((4, 64)))
    with pytest.raises(ValueError, match="both be provided"):
        flash_decode_int8_cuda(q, k_q, v_q, sc, sc, res_log_z=torch.zeros((4,)))


@_skip_native
@pytest.mark.skipif(not torch.cuda.is_available(), reason="No CUDA/ROCm GPU available")
@pytest.mark.parametrize(
    "n_q,n_kv,n_active,head_dim,split_k",
    [
        # D = 64 (small-head / DeepSeek-V2-Lite / SmolLM)
        (16, 4, 257, 64, 8),
        (8, 2, 8193, 64, 8),
        (8, 8, 0, 64, 4),
        # D = 128 (Llama-3 / Qwen2.5 / Mistral)
        (32, 8, 1024, 128, 8),
        (32, 8, 9, 128, 8),
        (8, 8, 0, 128, 8),
        (8, 2, 4096, 128, 8),
        (32, 4, 4097, 128, 8),
        # D = 256 (Qwen4 / Gemma-2/3)
        (16, 2, 513, 256, 8),
        (16, 2, 4097, 256, 8),
        (8, 4, 0, 256, 4),
    ],
)
def test_flash_decode_int8_gpu_native_matches_fp64(
    n_q: int, n_kv: int, n_active: int, head_dim: int, split_k: int
) -> None:
    assert head_dim in SUPPORTED_NATIVE_HEAD_DIMS
    assert has_native_flash_decode_ext(), "Native HIP/CUDA FlashDecode extension failed to compile"
    g = torch.Generator().manual_seed(456 + n_active + head_dim)
    q = torch.randn((n_q, head_dim), generator=g)
    if n_active > 0:
        k = torch.randn((n_active, n_kv, head_dim), generator=g)
        v = torch.randn((n_active, n_kv, head_dim), generator=g)
        k_q, k_sc = _quantize_int8(k)
        v_q, v_sc = _quantize_int8(v)
    else:
        k_q = torch.empty((0, n_kv, head_dim), dtype=torch.int8)
        v_q = torch.empty((0, n_kv, head_dim), dtype=torch.int8)
        k_sc = torch.empty((0, n_kv), dtype=torch.float32)
        v_sc = torch.empty((0, n_kv), dtype=torch.float32)

    ref = _fp64_reference(q, k_q, v_q, k_sc, v_sc)
    out = flash_decode_int8_cuda(
        q.cuda(), k_q.cuda(), v_q.cuda(), k_sc.cuda(), v_sc.cuda(), split_k=split_k
    ).cpu()
    torch.testing.assert_close(out.to(torch.float64), ref, rtol=1e-3, atol=1e-4)


@_skip_native
@pytest.mark.skipif(not torch.cuda.is_available(), reason="No CUDA/ROCm GPU available")
@pytest.mark.parametrize("head_dim", [64, 128, 256])
def test_flash_decode_int8_gpu_misaligned_views(head_dim: int) -> None:
    assert has_native_flash_decode_ext()
    g = torch.Generator(device="cuda").manual_seed(789 + head_dim)
    # 4-byte-offset float32 view (contiguous, not 8/16-byte aligned) and 1-byte-offset int8 view
    q_buf = torch.randn(head_dim + 1, generator=g, device="cuda")
    q_view = q_buf[1:].view(1, head_dim)
    k_buf = torch.randint(-127, 127, (16 * head_dim + 1,), generator=g, dtype=torch.int8, device="cuda")
    v_buf = torch.randint(-127, 127, (16 * head_dim + 1,), generator=g, dtype=torch.int8, device="cuda")
    k_view = k_buf[1:].view(16, 1, head_dim)
    v_view = v_buf[1:].view(16, 1, head_dim)
    k_sc = torch.full((16, 1), 0.02, device="cuda")
    v_sc = torch.full((16, 1), 0.02, device="cuda")

    ref = _fp64_reference(q_view.cpu(), k_view.cpu(), v_view.cpu(), k_sc.cpu(), v_sc.cpu())
    out = flash_decode_int8_cuda(q_view, k_view, v_view, k_sc, v_sc, split_k=4).cpu()
    torch.testing.assert_close(out.to(torch.float64), ref, rtol=1e-3, atol=1e-4)


@pytest.mark.parametrize(
    "n_q,n_kv,n_active,head_dim",
    [(32, 8, 64, 128), (8, 8, 0, 128), (12, 4, 29, 96), (16, 2, 37, 256)],
)
def test_flash_decode_int8_cpu_with_value_residual(
    n_q: int, n_kv: int, n_active: int, head_dim: int
) -> None:
    g = torch.Generator().manual_seed(901 + n_active + head_dim)
    q = torch.randn((n_q, head_dim), generator=g)
    if n_active > 0:
        k = torch.randn((n_active, n_kv, head_dim), generator=g)
        v = torch.randn((n_active, n_kv, head_dim), generator=g)
        k_q, k_sc = _quantize_int8(k)
        v_q, v_sc = _quantize_int8(v)
    else:
        k_q = torch.empty((0, n_kv, head_dim), dtype=torch.int8)
        v_q = torch.empty((0, n_kv, head_dim), dtype=torch.int8)
        k_sc = torch.empty((0, n_kv), dtype=torch.float32)
        v_sc = torch.empty((0, n_kv), dtype=torch.float32)

    res_v = torch.randn((n_q, head_dim), generator=g)
    res_log_z = torch.linspace(-2.0, 6.0, n_q)
    # Disable residual on every third head via -inf
    res_log_z[::3] = float("-inf")

    ref = _fp64_reference(q, k_q, v_q, k_sc, v_sc, res_v=res_v, res_log_z=res_log_z)
    out = flash_decode_int8_cuda(q, k_q, v_q, k_sc, v_sc, res_v=res_v, res_log_z=res_log_z)
    assert out.shape == (n_q, head_dim)
    torch.testing.assert_close(out.to(torch.float64), ref, rtol=1e-4, atol=1e-5)


@_skip_native
@pytest.mark.skipif(not torch.cuda.is_available(), reason="No CUDA/ROCm GPU available")
@pytest.mark.parametrize(
    "n_q,n_kv,n_active,head_dim,split_k",
    [
        (16, 4, 257, 64, 8),
        (32, 8, 512, 128, 8),
        (16, 4, 0, 128, 4),
        (8, 2, 137, 128, 8),
        (16, 2, 513, 256, 8),
        (16, 2, 4096, 256, 8),
        (8, 4, 0, 256, 4),
    ],
)
def test_flash_decode_int8_gpu_native_with_value_residual(
    n_q: int, n_kv: int, n_active: int, head_dim: int, split_k: int
) -> None:
    assert has_native_flash_decode_ext()
    g = torch.Generator().manual_seed(955 + n_active + head_dim)
    q = torch.randn((n_q, head_dim), generator=g)
    if n_active > 0:
        k = torch.randn((n_active, n_kv, head_dim), generator=g)
        v = torch.randn((n_active, n_kv, head_dim), generator=g)
        k_q, k_sc = _quantize_int8(k)
        v_q, v_sc = _quantize_int8(v)
    else:
        k_q = torch.empty((0, n_kv, head_dim), dtype=torch.int8)
        v_q = torch.empty((0, n_kv, head_dim), dtype=torch.int8)
        k_sc = torch.empty((0, n_kv), dtype=torch.float32)
        v_sc = torch.empty((0, n_kv), dtype=torch.float32)
    res_v = torch.randn((n_q, head_dim), generator=g)
    res_log_z = torch.linspace(-1.0, 5.0, n_q)
    res_log_z[::4] = float("-inf")

    ref = _fp64_reference(q, k_q, v_q, k_sc, v_sc, res_v=res_v, res_log_z=res_log_z)
    out = flash_decode_int8_cuda(
        q.cuda(),
        k_q.cuda(),
        v_q.cuda(),
        k_sc.cuda(),
        v_sc.cuda(),
        split_k=split_k,
        res_v=res_v.cuda(),
        res_log_z=res_log_z.cuda(),
    ).cpu()
    torch.testing.assert_close(out.to(torch.float64), ref, rtol=1e-3, atol=1e-4)


@_skip_native
@pytest.mark.skipif(not torch.cuda.is_available(), reason="No CUDA/ROCm GPU available")
def test_flash_decode_int8_gpu_direct_bindings_and_flat_residual_shapes() -> None:
    """Verify generic & legacy d128 native bindings directly plus flat/2D residual shape normalization."""
    from horizonkv.flash_decode_cuda import _load_ext

    ext = _load_ext()
    assert ext is not None
    assert hasattr(ext, "flash_decode_int8")
    assert hasattr(ext, "flash_decode_int8_res")
    assert hasattr(ext, "flash_decode_int8_d128")
    assert hasattr(ext, "flash_decode_int8_d128_res")

    # Legacy d128 & generic bindings agree with FP64 reference directly
    g = torch.Generator().manual_seed(1280)
    q128 = torch.randn((8, 128), generator=g)
    k128, ks128 = _quantize_int8(torch.randn((64, 2, 128), generator=g))
    v128, vs128 = _quantize_int8(torch.randn((64, 2, 128), generator=g))
    rv128 = torch.randn((8, 128), generator=g)
    rlz128 = torch.linspace(-1.0, 3.0, 8)
    scale128 = 1.0 / math.sqrt(128.0)

    out_legacy = ext.flash_decode_int8_d128(
        q128.cuda(), k128.cuda(), v128.cuda(), ks128.cuda(), vs128.cuda(), scale128, 4
    ).cpu()
    out_generic = ext.flash_decode_int8(
        q128.cuda(), k128.cuda(), v128.cuda(), ks128.cuda(), vs128.cuda(), scale128, 4
    ).cpu()
    torch.testing.assert_close(out_legacy, out_generic, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(
        out_legacy.to(torch.float64), _fp64_reference(q128, k128, v128, ks128, vs128), rtol=1e-3, atol=1e-4
    )

    out_legacy_res = ext.flash_decode_int8_d128_res(
        q128.cuda(), k128.cuda(), v128.cuda(), ks128.cuda(), vs128.cuda(), rv128.cuda(), rlz128.cuda(), scale128, 4
    ).cpu()
    out_generic_res = ext.flash_decode_int8_res(
        q128.cuda(), k128.cuda(), v128.cuda(), ks128.cuda(), vs128.cuda(), rv128.cuda(), rlz128.cuda(), scale128, 4
    ).cpu()
    torch.testing.assert_close(out_legacy_res, out_generic_res, rtol=1e-5, atol=1e-6)

    # Flat 1D res_v (H*D,) and 2D (H, 1) res_log_z normalized cleanly on native GPU for D=64 and D=256
    for head_dim in (64, 256):
        q = torch.randn((8, head_dim), generator=g)
        kq, ksc = _quantize_int8(torch.randn((48, 2, head_dim), generator=g))
        vq, vsc = _quantize_int8(torch.randn((48, 2, head_dim), generator=g))
        rv = torch.randn((8, head_dim), generator=g)
        rlz = torch.linspace(-0.5, 4.0, 8)
        ref = _fp64_reference(q, kq, vq, ksc, vsc, res_v=rv, res_log_z=rlz)
        out = flash_decode_int8_cuda(
            q.cuda(),
            kq.cuda(),
            vq.cuda(),
            ksc.cuda(),
            vsc.cuda(),
            split_k=4,
            res_v=rv.reshape(-1).cuda(),
            res_log_z=rlz.reshape(8, 1).cuda(),
        ).cpu()
        torch.testing.assert_close(out.to(torch.float64), ref, rtol=1e-3, atol=1e-4)

        # Mixed-device residuals (CPU res_v/res_log_z with GPU q/k/v) match reference behavior
        out_mixed = flash_decode_int8_cuda(
            q.cuda(),
            kq.cuda(),
            vq.cuda(),
            ksc.cuda(),
            vsc.cuda(),
            split_k=4,
            res_v=rv.reshape(-1),
            res_log_z=rlz.reshape(8, 1),
        ).cpu()
        torch.testing.assert_close(out_mixed.to(torch.float64), ref, rtol=1e-3, atol=1e-4)

        # Empty CPU KV placeholders with GPU query preserve reference behavior
        out_empty_cpu_kv = flash_decode_int8_cuda(
            q.cuda(),
            torch.empty((0, 2, head_dim), dtype=torch.int8),
            torch.empty((0, 2, head_dim), dtype=torch.int8),
            torch.empty((0, 2), dtype=torch.float32),
            torch.empty((0, 2), dtype=torch.float32),
            res_v=rv,
            res_log_z=rlz,
        ).cpu()
        torch.testing.assert_close(out_empty_cpu_kv, rv, rtol=1e-5, atol=1e-6)


def test_wavefit_select_split_k_scaling_bounds_and_validation() -> None:
    """Verify WaveFit single-sequence split_k selector across short/long contexts and invalid args."""
    # Tiny active contexts (<= 1 split granularity page) always pick split_k == 1
    for n_act in (0, 1, 8):
        assert select_wavefit_split_k(n_act, 32, 8, sm_count=32) == 1
    # Moderate active context (n_active=64) still splits to saturate warps
    assert select_wavefit_split_k(64, 32, 8, sm_count=32) >= 4

    # Long active context under GQA reuse (grid X = n_kv_heads = 4) scales up past legacy split_k=8
    sk_long = select_wavefit_split_k(32768, 32, 4, head_dim=128, sm_count=32)
    assert 16 <= sk_long <= 64
    assert sk_long == select_wavefit_split_k(32768, 32, 4, head_dim=128, sm_count=32)

    # Higher SM count never reduces optimal splits on long contexts
    sk_big_gpu = select_wavefit_split_k(65536, 32, 4, head_dim=128, sm_count=132, max_split_k=64)
    assert sk_big_gpu >= sk_long
    assert 1 <= sk_big_gpu <= 64

    # Respects max_split_k and n_active caps
    assert select_wavefit_split_k(32768, 32, 4, sm_count=132, max_split_k=12) <= 12
    assert select_wavefit_split_k(5, 32, 8, sm_count=32, page_size=1) <= 5

    # Validation checks
    with pytest.raises(ValueError, match="n_active"):
        select_wavefit_split_k(-1, 32, 8, sm_count=32)
    with pytest.raises(ValueError, match="positive multiple"):
        select_wavefit_split_k(1024, 30, 8, sm_count=32)
    with pytest.raises(ValueError, match="max_split_k"):
        select_wavefit_split_k(1024, 32, 8, sm_count=32, max_split_k=0)
    with pytest.raises(ValueError, match="split_k"):
        q = torch.randn((8, 64))
        kq = torch.zeros((4, 2, 64), dtype=torch.int8)
        sc = torch.ones((4, 2))
        flash_decode_int8_cuda(q, kq, kq, sc, sc, split_k=0)


def test_wavefit_batch_splits_proportional_and_edge_cases() -> None:
    """Verify WaveFit batch split selector allocates more splits to long stragglers."""
    assert select_wavefit_batch_splits([], 8, sm_count=32) == []
    assert select_wavefit_batch_splits([0, 64, 128], 8, sm_count=32) == [1, 1, 1]

    # Skewed mixed-length batch: long straggler receives strictly more splits than short sequences
    skewed = [128, 256, 512, 1024, 16384]
    splits = select_wavefit_batch_splits(skewed, 8, sm_count=32, page_size=128, max_split_k=64)
    assert len(splits) == len(skewed)
    assert all(1 <= s <= 64 for s in splits)
    assert splits[-1] > splits[0]
    assert splits[-1] >= 8

    # Uniform batch receives identical splits across sequences
    uniform = select_wavefit_batch_splits([4096, 4096, 4096, 4096], 8, sm_count=32)
    assert len(set(uniform)) == 1 and uniform[0] >= 1

    # Huge batch exceeding max wave budget (k_min > 32) stays valid without crashing
    huge = select_wavefit_batch_splits([512] * 600, 8, sm_count=32)
    assert len(huge) == 600 and all(s >= 1 for s in huge)

    with pytest.raises(ValueError, match="seq_lens"):
        select_wavefit_batch_splits([128, -5], 8, sm_count=32)


def test_flash_decode_int8_cpu_wavefit_auto_split_k() -> None:
    """Verify split_k=None auto-selection runs cleanly on CPU fallback."""
    g = torch.Generator().manual_seed(2026)
    q = torch.randn((16, 128), generator=g)
    kq, ksc = _quantize_int8(torch.randn((257, 4, 128), generator=g))
    vq, vsc = _quantize_int8(torch.randn((257, 4, 128), generator=g))
    ref = _fp64_reference(q, kq, vq, ksc, vsc)
    out = flash_decode_int8_cuda(q, kq, vq, ksc, vsc, split_k=None)
    torch.testing.assert_close(out.to(torch.float64), ref, rtol=1e-4, atol=1e-5)


@_skip_native
@pytest.mark.skipif(not torch.cuda.is_available(), reason="No CUDA/ROCm GPU available")
@pytest.mark.parametrize(
    "n_q,n_kv,n_active,head_dim",
    [
        (32, 8, 64, 128),
        (32, 8, 1024, 128),
        (32, 4, 8192, 128),
        (16, 2, 4097, 256),
        (8, 2, 0, 64),
    ],
)
def test_flash_decode_int8_gpu_native_wavefit_auto_split_k(
    n_q: int, n_kv: int, n_active: int, head_dim: int
) -> None:
    """Verify native HIP/CUDA kernel parity under WaveFit auto split_k=None."""
    assert has_native_flash_decode_ext()
    g = torch.Generator().manual_seed(3030 + n_active + head_dim)
    q = torch.randn((n_q, head_dim), generator=g)
    if n_active > 0:
        kq, ksc = _quantize_int8(torch.randn((n_active, n_kv, head_dim), generator=g))
        vq, vsc = _quantize_int8(torch.randn((n_active, n_kv, head_dim), generator=g))
    else:
        kq = torch.empty((0, n_kv, head_dim), dtype=torch.int8)
        vq = torch.empty((0, n_kv, head_dim), dtype=torch.int8)
        ksc = torch.empty((0, n_kv), dtype=torch.float32)
        vsc = torch.empty((0, n_kv), dtype=torch.float32)
    ref = _fp64_reference(q, kq, vq, ksc, vsc)
    out = flash_decode_int8_cuda(
        q.cuda(), kq.cuda(), vq.cuda(), ksc.cuda(), vsc.cuda(), split_k=None
    ).cpu()
    torch.testing.assert_close(out.to(torch.float64), ref, rtol=1e-3, atol=1e-4)
