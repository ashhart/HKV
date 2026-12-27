"""Drop-in `mlx_lm`-compatible HorizonKV GQA cache & attention wrapper.

Wraps ANY standard Grouped-Query Attention (GQA / MHA) Transformer layer
(`Llama`, `Qwen2`, `Qwen3`, `Qwen3-MoE`, `Mistral`, `Gemma`, `Phi3`, etc.) using:
  - `palimpsest.mlx_x0.engine.X0LayerState` (strictly O(1) GPU VRAM L0 attention
    sinks inspired by StreamingLLM, Xiao et al., ICLR 2024 + L1_hot + per-KV-group
    int8 L2 episodic store)
  - `palimpsest.mlx_x0.l4_archive.L4Config` (Host RAM or O(1)-Host-RAM + O(T)-NVMe
    Darwin `F_NOCACHE` / Linux `POSIX_FADV_DONTNEED` Direct-I/O cold archive with
    exact B=16 Min-Max Box-Bound pruning, building on Quest, Tang et al., ICML 2024,
    and ArkVale, Chen et al., NeurIPS 2024)
  - `palimpsest.mlx_x0.flash_decode.flash_decode_int8_metal` (single-dispatch fused
    Metal int8 FlashDecoding on single-token decode)

Implements the full `mlx_lm` cache protocol (`.offset`, `.make_mask(...)`, `.state`,
`.nbytes`, `.size()`, `.empty()`, `.is_trimmable()`) so standard `mlx_lm.generate(...)`,
`mlx_lm.stream_generate(...)`, and `mlx_lm.server` work out of the box with ZERO code
changes!
"""

from __future__ import annotations

import copy
import math
import uuid
from pathlib import Path
from typing import Any, Optional, Sequence, Union

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from palimpsest.mlx_x0.engine import (
    X0Config,
    X0LayerParams,
    X0LayerState,
    extract_rope_inv_freq,
    make_default_layer_params,
)
from palimpsest.mlx_x0.l4_archive import (
    GroupL4Archive,
    L4Config,
    _pread_all,
    _pwrite_all,
)


def _clone_l4_archive(arch: Optional[GroupL4Archive]) -> Optional[GroupL4Archive]:
    """Deep-clone a GroupL4Archive safely so forked caches never share/double-close NVMe fds."""
    if arch is None:
        return None
    new_dp: Optional[Path] = None
    if arch.disk_path is not None:
        new_dp = arch.disk_path.parent / f"{arch.disk_path.name}_fork_{uuid.uuid4().hex[:8]}"
    clone = GroupL4Archive(
        d_h=arch.d_h,
        page_size=arch.page_size,
        disk_path=new_dp,
        box_block_size=arch.box_block_size,
        box_top_blocks=arch.box_top_blocks,
        unlink_on_close=arch._unlink_on_close,
    )
    clone._sorted = arch._sorted
    clone._last_pos = arch._last_pos
    clone._uo_sorted_dirty = bool(arch._uo_sorted_dirty)
    if arch.is_disk:
        clone.n_tok = arch.n_tok
        clone._n_blocks = arch._n_blocks
        clone._tail_n = arch._tail_n
        if arch._n_blocks > 0:
            chunk_sz = 4 * 1024 * 1024
            for src_fd, dst_fd, total_bytes in (
                (arch._blk_fd, clone._blk_fd, arch._n_blocks * arch._blk_bytes),
                (arch._box_fd, clone._box_fd, arch._n_blocks * arch._box_bytes),
            ):
                off = 0
                while off < total_bytes:
                    take = min(chunk_sz, total_bytes - off)
                    buf = _pread_all(src_fd, take, off)
                    _pwrite_all(dst_fd, buf, off)
                    off += len(buf)
        if arch._tail_n > 0:
            tn = arch._tail_n
            clone._tail_k[:tn] = arch._tail_k[:tn]
            clone._tail_v[:tn] = arch._tail_v[:tn]
            clone._tail_ks[:tn] = arch._tail_ks[:tn]
            clone._tail_vs[:tn] = arch._tail_vs[:tn]
            clone._tail_pos[:tn] = arch._tail_pos[:tn]
    elif arch.n_tok > 0:
        # Allocate while clone.n_tok == 0 so _ensure_cap() does not read clone._k (None).
        clone._ensure_cap(arch.n_tok)
        n = arch.n_tok
        clone._k[:n] = arch._k[:n]
        clone._v[:n] = arch._v[:n]
        clone._ks[:n] = arch._ks[:n]
        clone._vs[:n] = arch._vs[:n]
        clone._pos[:n] = arch._pos[:n]
        clone.n_tok = n
    if arch._uo_pos is not None and arch._uo_row is not None:
        clone._uo_cap = int(arch._uo_cap)
        clone._uo_n = int(arch._uo_n)
        clone._uo_pos = np.empty((clone._uo_cap,), dtype=np.int32)
        clone._uo_row = np.empty((clone._uo_cap,), dtype=np.int32)
        if clone._uo_n > 0:
            clone._uo_pos[: clone._uo_n] = arch._uo_pos[: clone._uo_n]
            clone._uo_row[: clone._uo_n] = arch._uo_row[: clone._uo_n]
    return clone


class HorizonGQACache:
    """Drop-in `mlx_lm`-compatible O(1)-GPU + O(1)-Host-RAM cache for one standard GQA layer."""

    def __init__(
        self,
        n_q: int,
        n_kv: int,
        head_dim: int,
        *,
        layer_idx: int = 0,
        hot_window: int = 512,
        sink: int = 4,
        k_ep: Union[int, Sequence[int]] = 256,
        k_hh: Union[int, Sequence[int]] = 0,
        l4_mask: Optional[Sequence[bool]] = None,
        disk_dir: Optional[Path] = None,
        refresh_interval: int = 16,
        top_tokens: int = 256,
        k_per_query: int = 32,
        expand_lo: int = -1,
        expand_hi: int = 4,
        box_block_size: int = 16,
        box_top_blocks: int = 48,
        inv_freq: Optional[mx.array] = None,
        params: Optional[X0LayerParams] = None,
        state_dtype: mx.Dtype = mx.bfloat16,
    ):
        self.n_q = int(n_q)
        self.n_kv = int(n_kv)
        self.head_dim = int(head_dim)
        self.layer_idx = int(layer_idx)

        k_ep_g = [int(k_ep)] * self.n_kv if isinstance(k_ep, (int, np.integer)) else [int(x) for x in k_ep]
        k_hh_g = [int(k_hh)] * self.n_kv if isinstance(k_hh, (int, np.integer)) else [int(x) for x in k_hh]
        mask_g = [True] * self.n_kv if l4_mask is None else [bool(x) for x in l4_mask]

        # Ensure every L4-enabled KV group has >= 16 L2 slots so X0LayerState runs L1->L2->L4 eviction
        for g in range(self.n_kv):
            if mask_g[g] and k_ep_g[g] <= 0 and k_hh_g[g] <= 0:
                k_ep_g[g] = 16

        l4_any = any(mask_g)
        l4_cfg = L4Config(
            enabled=l4_any,
            top_tokens=int(top_tokens),
            k_per_query=int(k_per_query),
            expand_lo=int(expand_lo),
            expand_hi=int(expand_hi),
            refresh_interval=max(1, int(refresh_interval)),
            disk_dir=Path(disk_dir) if (disk_dir is not None and l4_any) else None,
            box_block_size=int(box_block_size),
            box_top_blocks=int(box_top_blocks),
        )

        # Single-dispatch Metal int8 FlashDecoding supports DK % 32 == 0 and DK <= 256
        can_metal_flash = (
            (self.head_dim % 32 == 0)
            and (self.head_dim <= 256)
            and (state_dtype == mx.bfloat16)
        )
        cfg = X0Config(
            w_per_layer=[int(hot_window)],
            k_ep_per_layer=[k_ep_g],
            k_hh_per_layer=[k_hh_g],
            sink=int(sink),
            nov_mode="kept",
            state_dtype=state_dtype,
            use_delta=False,
            ep_score_mode="nov_only",
            use_sharp=False,
            l2_bits=8,
            decode_slack=32,
            use_flash_decode=can_metal_flash,
            fast_bf16_backbone=True,
            l4_cfg=l4_cfg,
        )

        if params is None:
            params = make_default_layer_params(1, self.n_q, self.n_kv, self.head_dim)[0]
            params.delta_scale = 0.0

        self.cfg = cfg
        self.layer_state = X0LayerState(
            params=params,
            n_q=self.n_q,
            n_kv=self.n_kv,
            d_h=self.head_dim,
            W=int(hot_window),
            K_ep=k_ep_g,
            K_hh=k_hh_g,
            cfg=cfg,
            inv_freq=inv_freq,
            l4_mask=mask_g,
            layer_idx=self.layer_idx,
        )

    # --- Standard mlx_lm cache protocol ---

    @property
    def offset(self) -> int:
        return int(self.layer_state.t)

    @offset.setter
    def offset(self, value: int) -> None:
        self.layer_state.t = int(value)

    def make_mask(
        self,
        N: int,
        return_array: bool = False,
        window_size: Optional[int] = None,
    ) -> Optional[str | mx.array]:
        if window_size is not None:
            rinds = mx.arange(self.offset + N, dtype=mx.int32)
            linds = mx.arange(self.offset, self.offset + N, dtype=mx.int32)[:, None]
            return (linds >= rinds[None, :]) & (linds < rinds[None, :] + int(window_size))
        if N == 1:
            return None
        if return_array:
            rinds = mx.arange(self.offset + N, dtype=mx.int32)
            linds = mx.arange(self.offset, self.offset + N, dtype=mx.int32)[:, None]
            return linds >= rinds[None, :]
        return "causal"

    @property
    def state(self) -> list[mx.array]:
        return self.layer_state.eval_tensors()

    @state.setter
    def state(self, v: Any) -> None:
        # Provided for mlx_lm protocol compatibility
        pass

    def size(self) -> int:
        return self.offset

    def empty(self) -> bool:
        return self.offset == 0

    def is_trimmable(self) -> bool:
        return False

    @property
    def nbytes(self) -> int:
        return self.gpu_kv_bytes()

    # --- Telemetry & lifecycle ---

    def hot_kv_bytes(self) -> int:
        """GPU VRAM bytes for L0/L1/L2 state excluding cached L4 working set."""
        tot = int(self.layer_state.state_bytes())
        ws = self.working_set_bytes()
        return max(0, tot - ws)

    def working_set_bytes(self) -> int:
        """GPU VRAM bytes currently held by cached L4 decode working set."""
        if hasattr(self.layer_state, "working_set_bytes"):
            return int(self.layer_state.working_set_bytes())
        l4c = getattr(self.layer_state, "_l4_cache", None)
        if l4c is None:
            return 0
        return sum(int(x.nbytes) for x in l4c if hasattr(x, "nbytes"))

    def gpu_kv_bytes(self) -> int:
        """Exact honest active GPU VRAM bytes for this layer (L0/L1/L2 + live L4 working set)."""
        return int(self.layer_state.state_bytes())

    def host_bytes(self) -> int:
        """Exact honest permanent Host RAM bytes for L4 cold archive."""
        return int(self.layer_state.l4_host_bytes())

    def disk_bytes(self) -> int:
        """Exact honest NVMe bytes stored on disk for L4 cold archive."""
        return int(self.layer_state.l4_disk_bytes())

    def close(self) -> None:
        dirs_to_prune: set[Path] = set()
        for a in getattr(self.layer_state, "l4_archives", ()):
            if (
                a is not None
                and getattr(a, "disk_path", None) is not None
                and getattr(a, "_unlink_on_close", False)
            ):
                parent = Path(a.disk_path).parent
                if parent.name.startswith("hkv_"):
                    dirs_to_prune.add(parent)
        self.layer_state.close_l4()
        for d in dirs_to_prune:
            try:
                d.rmdir()  # only succeeds if directory is completely empty
            except OSError:
                pass

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def __deepcopy__(self, memo: dict[int, Any]) -> "HorizonGQACache":
        """Safe deep copy cloning NVMe L4 archives so LRUPromptCache never double-closes fds."""
        clone = HorizonGQACache.__new__(HorizonGQACache)
        memo[id(self)] = clone
        clone.n_q = self.n_q
        clone.n_kv = self.n_kv
        clone.head_dim = self.head_dim
        clone.layer_idx = self.layer_idx
        clone.cfg = self.cfg

        st = self.layer_state
        nst = copy.copy(st)
        # Clone mutable lists & L4 archives safely
        nst.l4_archives = [_clone_l4_archive(a) for a in st.l4_archives]
        nst.ep_k = [mx.contiguous(x) for x in st.ep_k]
        nst.ep_v = [mx.contiguous(x) for x in st.ep_v]
        nst.ep_ks = [mx.contiguous(x) if x is not None else None for x in st.ep_ks]
        nst.ep_vs = [mx.contiguous(x) if x is not None else None for x in st.ep_vs]
        nst.ep_pos = [mx.contiguous(x) for x in st.ep_pos]
        nst.ep_score = [mx.contiguous(x) for x in st.ep_score]
        nst.hh_k = [mx.contiguous(x) for x in st.hh_k]
        nst.hh_v = [mx.contiguous(x) for x in st.hh_v]
        nst.hh_ks = [mx.contiguous(x) if x is not None else None for x in st.hh_ks]
        nst.hh_vs = [mx.contiguous(x) if x is not None else None for x in st.hh_vs]
        nst.hh_pos = [mx.contiguous(x) for x in st.hh_pos]
        nst.hh_score = [mx.contiguous(x) for x in st.hh_score]
        nst.K_ep_g = list(st.K_ep_g)
        nst.K_hh_g = list(st.K_hh_g)
        nst._l2_dirty = True
        nst._l4_cache = None
        nst._l4_cache_pos_sets = [set() for _ in range(self.n_kv)]
        nst._l4_cache_age = 0
        nst._rng = copy.deepcopy(st._rng)
        clone.layer_state = nst
        return clone


def infer_gqa_dims(attn: nn.Module) -> tuple[int, int, int]:
    """Infer `(n_heads, n_kv_heads, head_dim)` from any standard mlx_lm GQA Attention module."""
    orig = attn._orig if isinstance(attn, HorizonGQAAttention) else attn
    n_q = int(getattr(orig, "n_heads", getattr(orig, "num_heads", getattr(orig, "num_attention_heads", 0))))
    n_kv = int(getattr(orig, "n_kv_heads", getattr(orig, "num_key_value_heads", n_q)))
    head_dim = int(getattr(orig, "head_dim", 0) or 0)
    if head_dim <= 0:
        if hasattr(orig, "q_proj") and hasattr(orig.q_proj, "weight"):
            out_dim = int(orig.q_proj.weight.shape[0])
            head_dim = out_dim // n_q
        elif hasattr(orig, "o_proj") and hasattr(orig.o_proj, "weight"):
            # For QuantizedLinear, weight.shape[1] is packed, so prefer scale or q_norm
            if getattr(orig, "q_norm", None) is not None and hasattr(orig.q_norm, "weight"):
                head_dim = int(orig.q_norm.weight.shape[-1])
            elif hasattr(orig, "scale") and float(orig.scale) > 0:
                head_dim = int(round(1.0 / (float(orig.scale) ** 2)))
            else:
                head_dim = int(orig.o_proj.weight.shape[1]) // n_q
        elif getattr(orig, "q_norm", None) is not None and hasattr(orig.q_norm, "weight"):
            head_dim = int(orig.q_norm.weight.shape[-1])
        elif hasattr(orig, "scale") and float(orig.scale) > 0:
            head_dim = int(round(1.0 / (float(orig.scale) ** 2)))
    assert n_q > 0 and n_kv > 0 and head_dim > 0, (
        f"Could not infer GQA dims from {type(orig).__name__} (n_q={n_q}, n_kv={n_kv}, head_dim={head_dim})"
    )
    return n_q, n_kv, head_dim


class HorizonGQAAttention(nn.Module):
    """Zero-weight-copy HorizonKV wrapper around any standard GQA Attention module."""

    def __init__(self, orig_attn: nn.Module):
        super().__init__()
        self._orig = orig_attn
        self.n_heads, self.n_kv_heads, self.head_dim = infer_gqa_dims(orig_attn)

    def __call__(
        self,
        x: mx.array,
        mask: Optional[Any] = None,
        cache: Optional[Any] = None,
    ) -> mx.array:
        if not isinstance(cache, HorizonGQACache):
            return self._orig(x, mask=mask, cache=cache)

        attn = self._orig
        B, L, _ = x.shape
        if B != 1:
            raise NotImplementedError(
                f"HorizonGQAAttention currently supports batch_size == 1 only; received batch_size={B}"
            )

        n_q = self.n_heads
        n_kv = self.n_kv_heads
        d_h = self.head_dim
        offset = cache.offset

        # 1. Q/K/V projections (supports both separate q/k/v_proj and fused qkv_proj like Phi3)
        if hasattr(attn, "qkv_proj"):
            qkv = attn.qkv_proj(x)
            q_end = n_q * d_h
            k_end = q_end + n_kv * d_h
            q, k, v = mx.split(qkv, [q_end, k_end], axis=-1)
        else:
            q, k, v = attn.q_proj(x), attn.k_proj(x), attn.v_proj(x)

        q = q.reshape(B, L, n_q, d_h)
        k = k.reshape(B, L, n_kv, d_h)
        v = v.reshape(B, L, n_kv, d_h)

        # Optional QK-Norm (Qwen3, Qwen3-MoE, Gemma3, etc.)
        if getattr(attn, "q_norm", None) is not None:
            q = attn.q_norm(q)
        if getattr(attn, "k_norm", None) is not None:
            k = attn.k_norm(k)

        q_raw = q.transpose(0, 2, 1, 3)  # (1, H, L, D)
        k_raw = k.transpose(0, 2, 1, 3)  # (1, G, L, D)
        v_t = v.transpose(0, 2, 1, 3)    # (1, G, L, D)

        # 2. RoPE at exact sequence offset
        rope = getattr(attn, "rope", None)
        if rope is not None:
            q_rot = rope(q_raw, offset=offset)
            k_rot = rope(k_raw, offset=offset)
        else:
            q_rot = q_raw
            k_rot = k_raw

        # Preserve non-standard attention scale (e.g. Gemma2 query_pre_attn_scalar)
        attn_scale = float(getattr(attn, "scale", d_h**-0.5))
        default_scale = float(d_h**-0.5)
        if abs(attn_scale - default_scale) > 1e-6:
            q_rot = q_rot * (attn_scale / default_scale)

        # 3. Tiered O(1)-GPU + O(1)-Host-RAM + O(T)-NVMe L4 + Fused Metal int8 FlashDecoding attention.
        # Whenever any L4 archive has cold tokens, NEVER silently skip L4 on large chunks (L > 512):
        # tile into bounded 128-token slices with query_l4=True so multi-turn follow-ups always attend to L4!
        has_cold_l4 = any(
            a is not None and a.n_tok > 0 for a in cache.layer_state.l4_archives
        )
        tile_sz = 128
        if has_cold_l4 and L > 512:
            o_parts: list[mx.array] = []
            for s0 in range(0, L, tile_sz):
                s1 = min(s0 + tile_sz, L)
                o_parts.append(
                    cache.layer_state.forward_chunk(
                        q_raw[0, :, s0:s1, :],
                        k_raw[0, :, s0:s1, :],
                        q_rot[0, :, s0:s1, :],
                        k_rot[0, :, s0:s1, :],
                        v_t[0, :, s0:s1, :],
                        query_l4=True,
                    )
                )
            o = mx.concatenate(o_parts, axis=1)  # (H, L, D)
        else:
            o = cache.layer_state.forward_chunk(
                q_raw[0],
                k_raw[0],
                q_rot[0],
                k_rot[0],
                v_t[0],
                query_l4=(L == 1 or has_cold_l4),
            )  # (H, L, D)

        out = o.transpose(1, 0, 2).reshape(1, L, n_q * d_h).astype(x.dtype)
        return attn.o_proj(out)


def is_standard_gqa_attention(attn: Any) -> bool:
    if isinstance(attn, HorizonGQAAttention):
        return True
    has_proj = hasattr(attn, "qkv_proj") or (
        hasattr(attn, "q_proj") and hasattr(attn, "k_proj") and hasattr(attn, "v_proj")
    )
    return bool(has_proj and hasattr(attn, "o_proj") and not hasattr(attn, "indexer"))


def extract_layer_inv_freq(attn: nn.Module, head_dim: int) -> Optional[mx.array]:
    orig = attn._orig if isinstance(attn, HorizonGQAAttention) else attn
    rope = getattr(orig, "rope", None)
    if rope is None:
        return None
    try:
        return extract_rope_inv_freq(rope, head_dim)
    except Exception:
        return None
