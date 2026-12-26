"""Portable HIP (AMD ROCm) / CUDA (NVIDIA) Split-K INT8 FlashDecode wrapper.

Compiles ``horizonkv/csrc/flash_decode_int8.cu`` lazily via
``torch.utils.cpp_extension.load`` when running on a CUDA/ROCm GPU with
``head_dim == 128``, and falls back to exact float32 PyTorch reference
attention on CPU or unsupported head dimensions. Set
``HKV_REQUIRE_NATIVE_FLASH_DECODE=1`` to raise instead of falling back if the
native extension fails to build.
"""

from __future__ import annotations

import math
import os
import threading
import warnings
from pathlib import Path
from typing import Any, Optional

import torch

__all__ = [
    "flash_decode_int8_cuda",
    "flash_decode_int8_reference",
    "has_native_flash_decode_ext",
]

_EXT_LOCK = threading.Lock()
_EXT_MODULE: Optional[Any] = None
_EXT_LOAD_FAILED = False
_EXT_LOAD_ERROR_MSG: Optional[str] = None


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
            _EXT_MODULE = load(
                name="horizonkv_flash_decode_int8",
                sources=[str(src)],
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


def flash_decode_int8_reference(
    q: torch.Tensor,
    k_q: torch.Tensor,
    v_q: torch.Tensor,
    k_sc: torch.Tensor,
    v_sc: torch.Tensor,
    sm_scale: Optional[float] = None,
) -> torch.Tensor:
    """Exact float32 PyTorch reference for single-token INT8 GQA decode."""
    n_q_heads, head_dim = q.shape
    n_active, n_kv_heads, _ = k_q.shape
    if n_q_heads <= 0 or n_kv_heads <= 0 or (n_q_heads % n_kv_heads) != 0:
        raise ValueError(
            f"n_q_heads ({n_q_heads}) must be a positive multiple of n_kv_heads ({n_kv_heads})"
        )
    if n_active == 0:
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
        probs = torch.softmax(scores, dim=-1)
        return torch.einsum("ht,thd->hd", probs, vf)


def flash_decode_int8_cuda(
    q: torch.Tensor,
    k_q: torch.Tensor,
    v_q: torch.Tensor,
    k_sc: torch.Tensor,
    v_sc: torch.Tensor,
    *,
    sm_scale: Optional[float] = None,
    split_k: int = 8,
) -> torch.Tensor:
    """Single-token Split-K INT8 GQA FlashDecode on HIP/CUDA (with PyTorch fallback)."""
    head_dim = int(q.shape[-1])
    scale = (1.0 / math.sqrt(float(head_dim))) if sm_scale is None else float(sm_scale)

    if q.is_cuda and head_dim == 128:
        ext = _load_ext()
        if ext is not None:
            return ext.flash_decode_int8_d128(q, k_q, v_q, k_sc, v_sc, scale, int(split_k))

    return flash_decode_int8_reference(q, k_q, v_q, k_sc, v_sc, sm_scale=scale)
