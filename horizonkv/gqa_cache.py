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
    """Deep-clone a GroupL4Archive safely so forked caches never share/double-close NVMe fds or reuse GCM nonces."""
    if arch is None:
        return None
    new_dp: Optional[Path] = None
    if arch.disk_path is not None:
        new_dp = arch.disk_path.parent / f"{arch.disk_path.name}_fork_{uuid.uuid4().hex[:8]}"
    cid = arch._layer_cipher.layer_idx if arch._layer_cipher is not None else 0
    fork_sc: Optional[Any] = None
    fork_lc: Optional[Any] = None
    if arch.encrypt_l4:
        if arch._session_cipher is None:
            raise RuntimeError("Encrypted GroupL4Archive has already been closed / crypto-shredded.")
        fork_sc = arch._session_cipher.spawn_fork()
        fork_lc = fork_sc.for_layer(cid)
    try:
        clone = GroupL4Archive(
            d_h=arch.d_h,
            page_size=arch.page_size,
            disk_path=new_dp,
            box_block_size=arch.box_block_size,
            box_top_blocks=arch.box_top_blocks,
            unlink_on_close=True,
            encrypt_l4=arch.encrypt_l4,
            _session_cipher=fork_sc,
            _layer_cipher=fork_lc,
            cipher_layer_id=cid,
        )
    finally:
        if fork_sc is not None:
            fork_sc.release()
    try:
        clone._sorted = arch._sorted
        clone._last_pos = arch._last_pos
        if arch.is_disk:
            clone._n_blocks = arch._n_blocks
            clone._tail_n = arch._tail_n
            if arch._n_blocks > 0:
                if arch.encrypt_l4 and arch._layer_cipher is not None and clone._layer_cipher is not None:
                    # Re-encrypt into clone's fresh-salted cipher so forked caches NEVER reuse GCM nonces!
                    sub = 2048
                    for b0 in range(0, arch._n_blocks, sub):
                        b1 = min(b0 + sub, arch._n_blocks)
                        cnt = b1 - b0
                        blk_enc_src = _pread_all(arch._blk_fd, cnt * arch._disk_blk_bytes, b0 * arch._disk_blk_bytes)
                        box_enc_src = _pread_all(arch._box_fd, cnt * arch._disk_box_bytes, b0 * arch._disk_box_bytes)
                        blk_plain = arch._layer_cipher.decrypt_records("blk", b0, blk_enc_src, arch._blk_bytes)
                        box_plain = arch._layer_cipher.decrypt_records("box", b0, box_enc_src, arch._box_bytes)
                        blk_enc_dst = clone._layer_cipher.encrypt_records("blk", b0, blk_plain, clone._blk_bytes)
                        box_enc_dst = clone._layer_cipher.encrypt_records("box", b0, box_plain, clone._box_bytes)
                        _pwrite_all(clone._blk_fd, blk_enc_dst, b0 * clone._disk_blk_bytes)
                        _pwrite_all(clone._box_fd, box_enc_dst, b0 * clone._disk_box_bytes)
                else:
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
            if arch._uo_pos is not None and arch._uo_row is not None:
                clone._uo_cap = int(arch._uo_cap)
                clone._uo_n = int(arch._uo_n)
                clone._uo_sorted_dirty = bool(arch._uo_sorted_dirty)
                clone._uo_pos = np.empty((clone._uo_cap,), dtype=np.int32)
                clone._uo_row = np.empty((clone._uo_cap,), dtype=np.int32)
                if clone._uo_n > 0:
                    clone._uo_pos[: clone._uo_n] = arch._uo_pos[: clone._uo_n]
                    clone._uo_row[: clone._uo_n] = arch._uo_row[: clone._uo_n]
        elif arch.n_tok > 0:
            # Allocate with clone.n_tok == 0 FIRST so _ensure_cap never reads unallocated None buffers!
            clone._ensure_cap(arch.n_tok)
            n = arch.n_tok
            clone._k[:n] = arch._k[:n]
            clone._v[:n] = arch._v[:n]
            clone._ks[:n] = arch._ks[:n]
            clone._vs[:n] = arch._vs[:n]
            clone._pos[:n] = arch._pos[:n]
        clone.n_tok = arch.n_tok
        return clone
    except Exception:
        clone.close()
        raise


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
        encrypt_l4: bool = False,
        encryption_key: Optional[bytes | bytearray | memoryview | str] = None,
        _session_cipher: Optional[Any] = None,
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
            encrypt_l4=bool(encrypt_l4),
            encryption_key=encryption_key,
        )
        if _session_cipher is not None:
            l4_cfg._shared_session_cipher = _session_cipher  # type: ignore[attr-defined]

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

    def archived_kv_groups(self) -> int:
        """Number of KV groups in this layer backed by an L4 cold archive."""
        return int(self.layer_state.archived_kv_groups())

    def unarchived_kv_groups(self) -> int:
        """Number of KV groups in this layer without an L4 cold archive."""
        return int(self.layer_state.unarchived_kv_groups())

    def dropped_kv_tokens_per_group(self) -> list[int]:
        """Non-sink KV entries permanently dropped due to missing L4 archives, per KV group."""
        return self.layer_state.dropped_kv_tokens_per_group()

    def dropped_kv_tokens(self) -> int:
        """Total non-sink KV entries permanently dropped across unarchived KV groups."""
        return int(self.layer_state.dropped_kv_tokens())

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


def _normalize_gqa_custom_mask(
    mask: Optional[Any],
    n_heads: int,
    L: int,
    kv_len: int,
) -> tuple[Optional[mx.array], bool]:
    """Validate & normalize caller mask into (1, Hm, Sm, kv_len), returning (None, False) for None/'causal'."""
    if mask is None or (isinstance(mask, str) and mask == "causal"):
        return None, False
    if isinstance(mask, str):
        raise ValueError(
            f"Unsupported attention mask string {mask!r} for HorizonGQAAttention "
            "(expected None, 'causal', or an mx.array mask)."
        )
    if not isinstance(mask, mx.array):
        raise TypeError(
            f"Unsupported attention mask type {type(mask).__name__!r} for HorizonGQAAttention."
        )
    ndim = mask.ndim
    shp = mask.shape
    if ndim == 1:
        if shp[0] != kv_len:
            raise ValueError(f"1D mask length {shp[0]} does not match kv_len {kv_len}.")
        m4 = mask.reshape(1, 1, 1, kv_len)
    elif ndim == 2:
        if shp[0] not in (1, L) or shp[1] != kv_len:
            raise ValueError(f"2D mask shape {shp} incompatible with (L={L}, kv_len={kv_len}).")
        m4 = mask.reshape(1, 1, shp[0], kv_len)
    elif ndim == 3:
        if shp[0] == 1 and shp[1] in (1, L) and shp[2] == kv_len:
            m4 = mask.reshape(1, 1, shp[1], kv_len)
        elif shp[0] == n_heads and shp[1] in (1, L) and shp[2] == kv_len:
            m4 = mask.reshape(1, n_heads, shp[1], kv_len)
        else:
            raise ValueError(f"3D mask shape {shp} incompatible with (H={n_heads}, L={L}, kv_len={kv_len}).")
    elif ndim == 4:
        if shp[0] != 1 or shp[1] not in (1, n_heads) or shp[2] not in (1, L) or shp[3] != kv_len:
            raise ValueError(f"4D mask shape {shp} incompatible with (1, H={n_heads}, L={L}, kv_len={kv_len}).")
        m4 = mask
    else:
        raise ValueError(f"Unsupported mask rank {ndim} (shape {shp}).")

    if m4.dtype == mx.bool_:
        return m4, False
    if mx.issubdtype(m4.dtype, mx.floating):
        return m4, True
    if mx.issubdtype(m4.dtype, mx.integer):
        return (m4 != 0), False
    raise TypeError(f"Unsupported mask dtype {m4.dtype} for HorizonGQAAttention.")


def infer_gqa_dims(attn: nn.Module) -> tuple[int, int, int]:
    """Infer `(n_heads, n_kv_heads, head_dim)` from any standard mlx_lm GQA Attention module."""
    orig = attn._orig if isinstance(attn, HorizonGQAAttention) else attn
    n_q = int(getattr(orig, "n_heads", getattr(orig, "num_heads", getattr(orig, "num_attention_heads", 0))) or 0)
    n_kv = int(getattr(orig, "n_kv_heads", getattr(orig, "num_key_value_heads", n_q)) or 0)
    head_dim = int(getattr(orig, "head_dim", 0) or 0)
    if head_dim <= 0:
        if getattr(orig, "q_norm", None) is not None and hasattr(orig.q_norm, "weight"):
            head_dim = int(orig.q_norm.weight.shape[-1])
        elif getattr(orig, "k_norm", None) is not None and hasattr(orig.k_norm, "weight"):
            head_dim = int(orig.k_norm.weight.shape[-1])
        elif hasattr(orig, "k_proj") and hasattr(orig.k_proj, "weight") and n_kv > 0:
            head_dim = int(orig.k_proj.weight.shape[0]) // n_kv
        elif hasattr(orig, "v_proj") and hasattr(orig.v_proj, "weight") and n_kv > 0:
            head_dim = int(orig.v_proj.weight.shape[0]) // n_kv
        elif hasattr(orig, "q_proj") and hasattr(orig.q_proj, "weight") and n_q > 0:
            head_dim = int(orig.q_proj.weight.shape[0]) // n_q
        elif hasattr(orig, "scale") and float(orig.scale) > 0:
            head_dim = int(round(1.0 / (float(orig.scale) ** 2)))
        elif hasattr(orig, "o_proj") and hasattr(orig.o_proj, "weight") and not hasattr(orig.o_proj, "bits") and n_q > 0:
            head_dim = int(orig.o_proj.weight.shape[1]) // n_q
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
        kv_len = offset + L
        custom_mask_4d, custom_mask_is_add = _normalize_gqa_custom_mask(mask, n_q, L, kv_len)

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
                cm_tile: Optional[mx.array] = None
                if custom_mask_4d is not None:
                    if int(custom_mask_4d.shape[2]) == L:
                        cm_tile = custom_mask_4d[:, :, s0:s1, : offset + s1]
                    else:
                        cm_tile = custom_mask_4d[:, :, :, : offset + s1]
                o_parts.append(
                    cache.layer_state.forward_chunk(
                        q_raw[0, :, s0:s1, :],
                        k_raw[0, :, s0:s1, :],
                        q_rot[0, :, s0:s1, :],
                        k_rot[0, :, s0:s1, :],
                        v_t[0, :, s0:s1, :],
                        query_l4=True,
                        custom_mask=cm_tile,
                        custom_mask_is_additive=custom_mask_is_add,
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
                custom_mask=custom_mask_4d,
                custom_mask_is_additive=custom_mask_is_add,
            )  # (H, L, D)

        out = o.transpose(1, 0, 2).reshape(1, L, n_q * d_h).astype(x.dtype)
        return attn.o_proj(out)


def is_standard_gqa_attention(attn: Any) -> bool:
    if isinstance(attn, HorizonGQAAttention):
        return True
    if hasattr(attn, "indexer") or hasattr(attn, "kv_a_proj_with_mqa"):
        return False
    # Reject attention layers with gated query/output projections (e.g., Qwen3.5 q_proj -> 2*n_heads*head_dim)
    if (
        getattr(attn, "attn_output_gate", False)
        or getattr(attn, "use_q_gate", False)
        or getattr(attn, "gated_attention", False)
        or hasattr(attn, "q_gate")
        or hasattr(attn, "g_proj")
        or hasattr(attn, "gate_proj")
    ):
        return False
    has_qkv = hasattr(attn, "qkv_proj")
    has_sep = hasattr(attn, "q_proj") and hasattr(attn, "k_proj") and hasattr(attn, "v_proj")
    if not ((has_qkv or has_sep) and hasattr(attn, "o_proj")):
        return False
    try:
        n_q, n_kv, d_h = infer_gqa_dims(attn)
    except Exception:
        return False
    if n_q <= 0 or n_kv <= 0 or d_h <= 0 or (n_q % n_kv != 0):
        return False
    # Verify exact projection output dimensions so gated projections (e.g. 2 * n_q * d_h) are cleanly rejected
    if has_qkv:
        w_qkv = getattr(attn.qkv_proj, "weight", None)
        if w_qkv is not None and int(w_qkv.shape[0]) != (n_q + 2 * n_kv) * d_h:
            return False
    else:
        w_q = getattr(attn.q_proj, "weight", None)
        w_k = getattr(attn.k_proj, "weight", None)
        w_v = getattr(attn.v_proj, "weight", None)
        if w_q is not None and int(w_q.shape[0]) != n_q * d_h:
            return False
        if w_k is not None and int(w_k.shape[0]) != n_kv * d_h:
            return False
        if w_v is not None and int(w_v.shape[0]) != n_kv * d_h:
            return False
    w_o = getattr(attn.o_proj, "weight", None)
    if w_o is not None and not hasattr(attn.o_proj, "bits"):
        if int(w_o.shape[1]) != n_q * d_h:
            return False
    return True


def extract_layer_inv_freq(attn: nn.Module, head_dim: int) -> Optional[mx.array]:
    orig = attn._orig if isinstance(attn, HorizonGQAAttention) else attn
    rope = getattr(orig, "rope", None)
    if rope is None:
        return None
    try:
        return extract_rope_inv_freq(rope, head_dim)
    except Exception:
        return None
