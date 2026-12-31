"""Portable HIP (AMD ROCm) / CUDA (NVIDIA) Split-K INT8 FlashDecode wrapper.

Compiles ``horizonkv/csrc/flash_decode_int8.cu`` lazily via
``torch.utils.cpp_extension.load`` when running on a CUDA/ROCm GPU with
``head_dim in {64, 128, 256}``, and falls back to exact float32 PyTorch
reference attention on CPU or unsupported head dimensions. Set
``HKV_REQUIRE_NATIVE_FLASH_DECODE=1`` to raise instead of falling back if the
native extension fails to build.
"""

from __future__ import annotations

from functools import lru_cache
import math
import os
import sys
import threading
import warnings
from pathlib import Path
from typing import Any, Optional, Sequence

import torch

__all__ = [
    "SUPPORTED_NATIVE_HEAD_DIMS",
    "flash_decode_int8_cuda",
    "flash_decode_int8_reference",
    "has_native_flash_decode_ext",
    "select_wavefit_batch_splits",
    "select_wavefit_split_k",
]

SUPPORTED_NATIVE_HEAD_DIMS: tuple[int, ...] = (64, 128, 256)

# Must stay in sync with HKV_GQA_REUSE_MIN_ELEMENTS and grid-Y cap in csrc/flash_decode_int8.cu.
_HKV_GQA_REUSE_MIN_ELEMENTS = 4096 * 128
_MAX_CUDA_GRID_Y = 65535
_DEFAULT_SM_COUNT = 32
_WAVEFIT_WAVE_BUDGETS: tuple[int, ...] = (1, 2, 3, 4, 6, 8, 12, 16, 24, 32)

_EXT_LOCK = threading.Lock()
_EXT_MODULE: Optional[Any] = None
_EXT_LOAD_FAILED = False
_EXT_LOAD_ERROR_MSG: Optional[str] = None
_SM_COUNT_CACHE: dict[int, int] = {}


def _raise_if_required(err_msg: Optional[str]) -> None:
    if os.environ.get("HKV_REQUIRE_NATIVE_FLASH_DECODE") == "1":
        detail = f": {err_msg}" if err_msg else ""
        raise RuntimeError(f"HorizonKV native HIP/CUDA FlashDecode extension failed to load{detail}")


def _load_ext() -> Optional[Any]:
    global _EXT_MODULE, _EXT_LOAD_FAILED, _EXT_LOAD_ERROR_MSG
    if _EXT_MODULE is not None:
        return _EXT_MODULE
    if _EXT_LOAD_FAILED:
        _raise_if_required(_EXT_LOAD_ERROR_MSG)
        return None
    with _EXT_LOCK:
        if _EXT_MODULE is not None:
            return _EXT_MODULE
        if _EXT_LOAD_FAILED:
            _raise_if_required(_EXT_LOAD_ERROR_MSG)
            return None
        if not torch.cuda.is_available():
            return None
        try:
            from torch.utils.cpp_extension import load

            src = Path(__file__).resolve().parent / "csrc" / "flash_decode_int8.cu"
            extra_cuda_cflags = ["-DUSE_CUDA=1"] if sys.platform == "win32" else None
            _EXT_MODULE = load(
                name="horizonkv_flash_decode_int8",
                sources=[str(src)],
                extra_cuda_cflags=extra_cuda_cflags,
                verbose=False,
            )
            return _EXT_MODULE
        except Exception as exc:
            _EXT_LOAD_FAILED = True
            _EXT_LOAD_ERROR_MSG = repr(exc)
            if os.environ.get("HKV_REQUIRE_NATIVE_FLASH_DECODE") == "1":
                raise RuntimeError(
                    f"HorizonKV native HIP/CUDA FlashDecode extension failed to load: {_EXT_LOAD_ERROR_MSG}"
                ) from exc
            warnings.warn(
                f"HorizonKV native HIP/CUDA FlashDecode extension failed to load ({_EXT_LOAD_ERROR_MSG}); "
                "falling back to PyTorch reference attention.",
                RuntimeWarning,
                stacklevel=2,
            )
            return None


def has_native_flash_decode_ext() -> bool:
    """Return True if the native HIP/CUDA Split-K INT8 kernel loaded cleanly."""
    return _load_ext() is not None


def _validate_pos_int(name: str, value: Any, *, minimum: int = 1) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer >= {minimum}, got {value!r}")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")
    return value


def _resolve_sm_count(sm_count: Optional[int], device: Optional[Any]) -> int:
    if sm_count is not None:
        return _validate_pos_int("sm_count", sm_count, minimum=1)
    if not torch.cuda.is_available():
        return _DEFAULT_SM_COUNT
    if device is not None:
        dev = device if isinstance(device, torch.device) else torch.device(device)
        if dev.type != "cuda":
            return _DEFAULT_SM_COUNT
        dev_idx = dev.index if dev.index is not None else torch.cuda.current_device()
    else:
        dev_idx = torch.cuda.current_device()
    cached = _SM_COUNT_CACHE.get(dev_idx)
    if cached is not None:
        return cached
    props = torch.cuda.get_device_properties(dev_idx)
    count = max(1, int(props.multi_processor_count))
    _SM_COUNT_CACHE[dev_idx] = count
    return count


def _wavefit_predict_cost(
    pages: list[int],
    splits: list[int],
    slots_per_wave: int,
    blocks_per_split: int,
) -> tuple[float, int]:
    """WaveFit Sec. 4.1 latency cost model T_hat = T_fix + T_run + T_red."""
    work: list[int] = []
    total_splits = 0
    split_seqs = 0
    total_partials = 0
    for p, s in zip(pages, splits):
        total_splits += s
        if s > 1:
            split_seqs += 1
            total_partials += s
        base, rem = divmod(p, s)
        for j in range(s):
            work.append(base + (1 if j < rem else 0))

    # Schedule longest splits first (Sec. 4.1) so stragglers retire in earlier waves.
    work.sort(reverse=True)
    n_work = len(work)
    t_run = 0.0
    for off in range(0, n_work, slots_per_wave):
        end = min(n_work, off + slots_per_wave)
        chunk = work[off:end]
        cnt = end - off
        is_last = end == n_work
        full_wave = cnt == slots_per_wave
        rate = 1.0 if full_wave else (0.55 + 0.45 * (float(cnt) / float(slots_per_wave)))
        # Non-final full waves advance at ~mean as CTAs retire; final/sole wave waits for max straggler.
        wave_pages = float(chunk[0]) if is_last else (float(sum(chunk)) / float(cnt))
        t_run += wave_pages * rate

    t_fix = 0.8
    t_red = (0.45 + 0.025 * total_partials + 0.05 * split_seqs) if split_seqs > 0 else 0.0
    return t_fix + t_run + t_red, total_splits * blocks_per_split


def select_wavefit_batch_splits(
    seq_lens: Sequence[int],
    n_kv_heads: int,
    *,
    sm_count: Optional[int] = None,
    page_size: int = 128,
    max_split_k: int = 64,
    blocks_per_sm: int = 4,
    device: Optional[Any] = None,
) -> list[int]:
    """Select wave-aware proportional split counts for a mixed-length batch (WaveFit Sec. 4.1).

    Given per-sequence context lengths ``seq_lens`` and ``n_kv_heads`` CTAs launched per split,
    evaluates candidate wave budgets ``K`` via binary search for the smallest per-CTA page cap
    ``P_max`` fitting within ``K * floor(W / n_kv_heads)`` splits, scores each plan with
    ``T_hat = T_fix + T_run + T_red``, and picks the fewest-CTA plan within 1.5% of minimum
    predicted latency (arXiv:2612.48034, Sec. 4.1).
    """
    h_blocks = _validate_pos_int("n_kv_heads", n_kv_heads, minimum=1)
    p_size = _validate_pos_int("page_size", page_size, minimum=1)
    s_cap = min(_validate_pos_int("max_split_k", max_split_k, minimum=1), _MAX_CUDA_GRID_Y)
    b_per_sm = _validate_pos_int("blocks_per_sm", blocks_per_sm, minimum=1)

    lens_list: list[int] = []
    for idx, length in enumerate(seq_lens):
        lens_list.append(_validate_pos_int(f"seq_lens[{idx}]", length, minimum=0))
    batch_size = len(lens_list)
    if batch_size == 0:
        return []

    pages = [(length + p_size - 1) // p_size if length > 0 else 0 for length in lens_list]
    max_p = max(pages)
    if max_p <= 1:
        return [1] * batch_size

    resolved_sm = _resolve_sm_count(sm_count, device)
    wave_cap_ctas = max(1, resolved_sm * b_per_sm)
    slots_per_wave = max(1, wave_cap_ctas // h_blocks)
    k_min = (batch_size + slots_per_wave - 1) // slots_per_wave

    candidates: list[tuple[list[int], int, float]] = []
    seen: set[tuple[int, ...]] = set()

    def _add_candidate(splits: list[int]) -> None:
        key = tuple(splits)
        if key in seen:
            return
        seen.add(key)
        cost, ctas = _wavefit_predict_cost(pages, splits, slots_per_wave, h_blocks)
        candidates.append((splits, ctas, cost))

    # Always include the unsplit baseline (avoids unnecessary reduction on short contexts).
    _add_candidate([1] * batch_size)

    budgets = [k for k in _WAVEFIT_WAVE_BUDGETS if k >= k_min]
    if not budgets:
        budgets = [k_min]
    elif budgets[0] != k_min:
        budgets.insert(0, k_min)

    for k_waves in budgets:
        cap_splits = k_waves * slots_per_wave
        lo, hi, best_p = 1, max_p, max_p
        while lo <= hi:
            mid = (lo + hi) // 2
            need = 0
            for p in pages:
                s_i = 1 if p <= 1 else min(s_cap, (p + mid - 1) // mid)
                need += s_i
            if need <= cap_splits:
                best_p = mid
                hi = mid - 1
            else:
                lo = mid + 1
        splits = [1 if p <= 1 else max(1, min(s_cap, (p + best_p - 1) // best_p)) for p in pages]
        _add_candidate(splits)

    # For single-sequence decode, also evaluate power-of-two sub-wave splits so tiny/medium
    # contexts can trade partial-wave rate against Stage-2 combine overhead cleanly.
    if batch_size == 1:
        s_max_single = min(s_cap, max_p)
        s_pow = 2
        while s_pow <= s_max_single:
            _add_candidate([s_pow])
            s_pow *= 2
        _add_candidate([s_max_single])

    min_cost = min(c[2] for c in candidates)
    threshold = min_cost * 1.015
    best_splits, best_ctas, best_cost = candidates[0]
    for splits, ctas, cost in candidates:
        if cost <= threshold:
            if (
                best_cost > threshold
                or ctas < best_ctas
                or (ctas == best_ctas and cost < best_cost)
            ):
                best_splits, best_ctas, best_cost = splits, ctas, cost
    return best_splits


@lru_cache(maxsize=256)
def _select_wavefit_split_k_cached(
    n_act: int,
    nq: int,
    nkv: int,
    h_dim: int,
    resolved_sm: int,
    p_size: int,
    s_cap: int,
    blocks_per_sm: Optional[int],
) -> int:
    if n_act <= 1:
        return 1
    gqa_group = nq // nkv
    uses_gqa_reuse = (1 < gqa_group <= 8) and (n_act * h_dim >= _HKV_GQA_REUSE_MIN_ELEMENTS)
    blocks_per_split = nkv if uses_gqa_reuse else nq
    eff_blocks_per_sm = blocks_per_sm if blocks_per_sm is not None else (4 if uses_gqa_reuse else 8)

    splits = select_wavefit_batch_splits(
        [n_act],
        blocks_per_split,
        sm_count=resolved_sm,
        page_size=p_size,
        max_split_k=min(s_cap, n_act),
        blocks_per_sm=eff_blocks_per_sm,
    )
    return max(1, min(splits[0], n_act, s_cap))


def select_wavefit_split_k(
    n_active: int,
    n_q_heads: int,
    n_kv_heads: int,
    *,
    head_dim: int = 128,
    sm_count: Optional[int] = None,
    page_size: int = 8,
    max_split_k: int = 64,
    blocks_per_sm: Optional[int] = None,
    device: Optional[Any] = None,
) -> int:
    """Auto-select ``split_k`` for single-token Split-K INT8 GQA FlashDecode (WaveFit Sec. 4.1).

    Matches the native dispatch geometry in ``csrc/flash_decode_int8.cu``: uses ``n_kv_heads``
    CTAs per split when the shared-memory GQA KV-reuse kernel is selected
    (``1 < n_q_heads // n_kv_heads <= 8`` and ``n_active * head_dim >= 4096 * 128``), and
    ``n_q_heads`` CTAs per split for the 1-warp-per-query-head kernel. Defaults to
    ``page_size=8`` (contiguous token-split granularity in ``flash_decode_int8.cu`` so short
    active sets such as ``n_active=64`` still saturate warps).
    """
    n_act = _validate_pos_int("n_active", n_active, minimum=0)
    nq = _validate_pos_int("n_q_heads", n_q_heads, minimum=1)
    nkv = _validate_pos_int("n_kv_heads", n_kv_heads, minimum=1)
    if (nq % nkv) != 0:
        raise ValueError(f"n_q_heads ({nq}) must be a positive multiple of n_kv_heads ({nkv})")
    h_dim = _validate_pos_int("head_dim", head_dim, minimum=1)
    p_size = _validate_pos_int("page_size", page_size, minimum=1)
    s_cap = min(_validate_pos_int("max_split_k", max_split_k, minimum=1), _MAX_CUDA_GRID_Y)
    b_per_sm = _validate_pos_int("blocks_per_sm", blocks_per_sm, minimum=1) if blocks_per_sm is not None else None
    resolved_sm = _resolve_sm_count(sm_count, device)
    return _select_wavefit_split_k_cached(n_act, nq, nkv, h_dim, resolved_sm, p_size, s_cap, b_per_sm)


def flash_decode_int8_reference(
    q: torch.Tensor,
    k_q: torch.Tensor,
    v_q: torch.Tensor,
    k_sc: torch.Tensor,
    v_sc: torch.Tensor,
    sm_scale: Optional[float] = None,
    *,
    res_v: Optional[torch.Tensor] = None,
    res_log_z: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Exact float32 PyTorch reference for single-token INT8 GQA decode (+ optional 1-slot residual)."""
    if (res_v is None) != (res_log_z is None):
        raise ValueError("res_v and res_log_z must either both be provided or both be None")
    n_q_heads, head_dim = q.shape
    n_active, n_kv_heads, _ = k_q.shape
    if n_q_heads <= 0 or n_kv_heads <= 0 or (n_q_heads % n_kv_heads) != 0:
        raise ValueError(
            f"n_q_heads ({n_q_heads}) must be a positive multiple of n_kv_heads ({n_kv_heads})"
        )
    has_res = res_v is not None and res_log_z is not None
    if n_active == 0:
        if has_res:
            rv = res_v.to(device=q.device, dtype=torch.float32).reshape(n_q_heads, head_dim)
            rlz = res_log_z.to(device=q.device, dtype=torch.float32).reshape(n_q_heads, 1)
            return torch.where(torch.isfinite(rlz), rv, torch.zeros_like(rv))
        return torch.zeros((n_q_heads, head_dim), device=q.device, dtype=torch.float32)

    scale = (1.0 / math.sqrt(float(head_dim))) if sm_scale is None else float(sm_scale)
    gqa_group = n_q_heads // n_kv_heads

    with torch.amp.autocast(device_type=q.device.type, enabled=False):
        qf = q.to(torch.float32)
        kf = k_q.to(torch.float32) * k_sc.to(torch.float32).unsqueeze(-1)
        vf = v_q.to(torch.float32) * v_sc.to(torch.float32).unsqueeze(-1)

        if gqa_group > 1:
            kf = kf.repeat_interleave(gqa_group, dim=1)
            vf = vf.repeat_interleave(gqa_group, dim=1)

        scores = torch.einsum("hd,thd->ht", qf, kf) * scale
        if not has_res:
            probs = torch.softmax(scores, dim=-1)
            return torch.einsum("ht,thd->hd", probs, vf)

        m_e = scores.max(dim=-1, keepdim=True).values
        exp_e = torch.exp(scores - m_e)
        l_e = exp_e.sum(dim=-1, keepdim=True)
        num_e = torch.einsum("ht,thd->hd", exp_e, vf)

        rv = res_v.to(device=q.device, dtype=torch.float32).reshape(n_q_heads, head_dim)
        rlz = res_log_z.to(device=q.device, dtype=torch.float32).reshape(n_q_heads, 1)
        valid_res = torch.isfinite(rlz)
        safe_rlz = torch.where(valid_res, rlz, m_e)
        m_both = torch.maximum(m_e, safe_rlz)
        scale_e = torch.exp(m_e - m_both)
        w_r = torch.where(valid_res, torch.exp(safe_rlz - m_both), torch.zeros_like(m_both))
        den = torch.clamp(l_e * scale_e + w_r, min=1e-30)
        return (num_e * scale_e + rv * w_r) / den


def flash_decode_int8_cuda(
    q: torch.Tensor,
    k_q: torch.Tensor,
    v_q: torch.Tensor,
    k_sc: torch.Tensor,
    v_sc: torch.Tensor,
    *,
    sm_scale: Optional[float] = None,
    split_k: Optional[int] = 8,
    res_v: Optional[torch.Tensor] = None,
    res_log_z: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Single-token Split-K INT8 GQA FlashDecode on HIP/CUDA with optional fused 1-slot residual.

    Pass ``split_k=None`` to auto-select a wave-aware split count via
    :func:`select_wavefit_split_k`; the default ``split_k=8`` preserves legacy behavior.
    """
    if (res_v is None) != (res_log_z is None):
        raise ValueError("res_v and res_log_z must either both be provided or both be None")
    head_dim = int(q.shape[-1])
    scale = (1.0 / math.sqrt(float(head_dim))) if sm_scale is None else float(sm_scale)
    has_res = res_v is not None and res_log_z is not None

    if split_k is None:
        if q.dim() != 2 or k_q.dim() != 3:
            raise ValueError(
                f"q must be 2D [n_q_heads, head_dim] and k_q must be 3D [n_active, n_kv_heads, head_dim], "
                f"got q={tuple(q.shape)}, k_q={tuple(k_q.shape)}"
            )
        eff_split_k = select_wavefit_split_k(
            int(k_q.shape[0]),
            int(q.shape[0]),
            int(k_q.shape[1]),
            head_dim=head_dim,
            device=q.device,
        )
    else:
        eff_split_k = _validate_pos_int("split_k", split_k, minimum=1)

    empty_mixed_dev = int(k_q.shape[0]) == 0 and (
        k_q.device != q.device
        or v_q.device != q.device
        or k_sc.device != q.device
        or v_sc.device != q.device
    )
    if q.is_cuda and head_dim in SUPPORTED_NATIVE_HEAD_DIMS and not empty_mixed_dev:
        ext = _load_ext()
        if ext is not None:
            if has_res:
                assert res_v is not None and res_log_z is not None
                n_q_heads = int(q.shape[0])
                rv_2d = res_v.to(device=q.device).reshape(n_q_heads, head_dim)
                rlz_1d = res_log_z.to(device=q.device).reshape(n_q_heads)
                if hasattr(ext, "flash_decode_int8_res"):
                    return ext.flash_decode_int8_res(
                        q, k_q, v_q, k_sc, v_sc, rv_2d, rlz_1d, scale, eff_split_k
                    )
                if head_dim == 128 and hasattr(ext, "flash_decode_int8_d128_res"):
                    return ext.flash_decode_int8_d128_res(
                        q, k_q, v_q, k_sc, v_sc, rv_2d, rlz_1d, scale, eff_split_k
                    )
            else:
                if hasattr(ext, "flash_decode_int8"):
                    return ext.flash_decode_int8(q, k_q, v_q, k_sc, v_sc, scale, eff_split_k)
                if head_dim == 128 and hasattr(ext, "flash_decode_int8_d128"):
                    return ext.flash_decode_int8_d128(q, k_q, v_q, k_sc, v_sc, scale, eff_split_k)

    return flash_decode_int8_reference(
        q, k_q, v_q, k_sc, v_sc, sm_scale=scale, res_v=res_v, res_log_z=res_log_z
    )
