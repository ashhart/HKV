"""Unit & GPU parity tests for portable HIP/CUDA Split-K INT8 FlashDecode."""

from __future__ import annotations

import math
import os

import pytest

torch = pytest.importorskip("torch")

from horizonkv.flash_decode_cuda import (  # noqa: E402
    flash_decode_int8_cuda,
    has_native_flash_decode_ext,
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
) -> torch.Tensor:
    n_q, d = q.shape
    n_kv = k_q.shape[1]
    if k_q.shape[0] == 0:
        return torch.zeros((n_q, d), dtype=torch.float64)
    gqa = n_q // n_kv
    qf = q.to(torch.float64)
    kf = (k_q.to(torch.float64) * k_sc.to(torch.float64).unsqueeze(-1)).repeat_interleave(gqa, dim=1)
    vf = (v_q.to(torch.float64) * v_sc.to(torch.float64).unsqueeze(-1)).repeat_interleave(gqa, dim=1)
    scores = torch.einsum("hd,thd->ht", qf, kf) / math.sqrt(float(d))
    probs = torch.softmax(scores, dim=-1)
    return torch.einsum("ht,thd->hd", probs, vf)


@pytest.mark.parametrize("n_q,n_kv,n_active,head_dim", [(32, 8, 64, 128), (8, 8, 0, 128), (8, 4, 16, 64)])
def test_flash_decode_int8_cpu_fallback(n_q: int, n_kv: int, n_active: int, head_dim: int) -> None:
    g = torch.Generator().manual_seed(123 + n_active + head_dim)
    q = torch.randn((n_q, head_dim), generator=g)
    k = torch.randn((n_active, n_kv, head_dim), generator=g)
    v = torch.randn((n_active, n_kv, head_dim), generator=g)
    k_q, k_sc = _quantize_int8(k) if n_active > 0 else (torch.empty((0, n_kv, head_dim), dtype=torch.int8), torch.empty((0, n_kv)))
    v_q, v_sc = _quantize_int8(v) if n_active > 0 else (torch.empty((0, n_kv, head_dim), dtype=torch.int8), torch.empty((0, n_kv)))

    ref = _fp64_reference(q, k_q, v_q, k_sc, v_sc)
    out = flash_decode_int8_cuda(q, k_q, v_q, k_sc, v_sc)
    assert out.shape == (n_q, head_dim)
    torch.testing.assert_close(out.to(torch.float64), ref, rtol=1e-4, atol=1e-5)


@_skip_native
@pytest.mark.skipif(not torch.cuda.is_available(), reason="No CUDA/ROCm GPU available")
@pytest.mark.parametrize(
    "n_q,n_kv,n_active,split_k",
    [
        (32, 8, 1024, 8),
        (32, 8, 9, 8),
        (8, 8, 0, 8),
        (16, 4, 137, 8),
        (8, 2, 4096, 8),
        (32, 4, 4097, 8),
    ],
)
def test_flash_decode_int8_gpu_native_matches_fp64(
    n_q: int, n_kv: int, n_active: int, split_k: int
) -> None:
    assert has_native_flash_decode_ext(), "Native HIP/CUDA FlashDecode extension failed to compile"
    g = torch.Generator().manual_seed(456 + n_active)
    q = torch.randn((n_q, 128), generator=g)
    if n_active > 0:
        k = torch.randn((n_active, n_kv, 128), generator=g)
        v = torch.randn((n_active, n_kv, 128), generator=g)
        k_q, k_sc = _quantize_int8(k)
        v_q, v_sc = _quantize_int8(v)
    else:
        k_q = torch.empty((0, n_kv, 128), dtype=torch.int8)
        v_q = torch.empty((0, n_kv, 128), dtype=torch.int8)
        k_sc = torch.empty((0, n_kv), dtype=torch.float32)
        v_sc = torch.empty((0, n_kv), dtype=torch.float32)

    ref = _fp64_reference(q, k_q, v_q, k_sc, v_sc)
    out = flash_decode_int8_cuda(
        q.cuda(), k_q.cuda(), v_q.cuda(), k_sc.cuda(), v_sc.cuda(), split_k=split_k
    ).cpu()
    torch.testing.assert_close(out.to(torch.float64), ref, rtol=1e-3, atol=1e-4)


@_skip_native
@pytest.mark.skipif(not torch.cuda.is_available(), reason="No CUDA/ROCm GPU available")
def test_flash_decode_int8_gpu_misaligned_views() -> None:
    assert has_native_flash_decode_ext()
    g = torch.Generator(device="cuda").manual_seed(789)
    # 4-byte-offset float32 view (contiguous, not 16-byte aligned) and 1-byte-offset int8 view
    q_buf = torch.randn(129, generator=g, device="cuda")
    q_view = q_buf[1:].view(1, 128)
    k_buf = torch.randint(-127, 127, (16 * 128 + 1,), generator=g, dtype=torch.int8, device="cuda")
    v_buf = torch.randint(-127, 127, (16 * 128 + 1,), generator=g, dtype=torch.int8, device="cuda")
    k_view = k_buf[1:].view(16, 1, 128)
    v_view = v_buf[1:].view(16, 1, 128)
    k_sc = torch.full((16, 1), 0.02, device="cuda")
    v_sc = torch.full((16, 1), 0.02, device="cuda")

    ref = _fp64_reference(q_view.cpu(), k_view.cpu(), v_view.cpu(), k_sc.cpu(), v_sc.cpu())
    out = flash_decode_int8_cuda(q_view, k_view, v_view, k_sc, v_sc, split_k=4).cpu()
    torch.testing.assert_close(out.to(torch.float64), ref, rtol=1e-3, atol=1e-4)
