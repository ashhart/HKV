"""Universal 1-line HorizonKV bolt-on (`horizonkv.attach`) across all MLX model families.

Auto-detects model architecture and bolts on zero-weight-copy O(1)-GPU VRAM +
O(1)-Host-RAM + O(T)-NVMe Direct-I/O attention + `model.make_cache()`:
  1. Qwen4-MoE (`qwen4_exp` / `qwen4_moe`): wraps QSAIndexer `full_attention` layers with
     `HorizonQwen4Attention` + `HorizonQwen4LayerCache`.
  2. Multi-Head Latent Attention (`deepseek_v2` / `deepseek_v3` / `kimi_k2`): wraps MLA
     layers with `HorizonMLAAttention` + `HorizonMLACache`.
  3. Standard GQA (`llama`, `qwen2`, `qwen3`, `qwen3_moe`, `mistral`, `gemma3`, `phi3`, etc.):
     wraps full-attention GQA layers with `HorizonGQAAttention` + `HorizonGQACache`
     (safely skipping sliding/local-window and Gemma2 `attn_logit_softcapping` layers).
"""

from __future__ import annotations

import uuid
import weakref
from pathlib import Path
from typing import Any, Optional, Union

import mlx.core as mx
import mlx.nn as nn

from horizonkv.gqa_cache import (
    HorizonGQAAttention,
    HorizonGQACache,
    extract_layer_inv_freq,
    infer_gqa_dims,
    is_standard_gqa_attention,
)
from horizonkv.mla import (
    HorizonMLAAttention,
    HorizonMLACache,
    is_mla_attention,
    load_mla_session,
    make_mla_horizonkv_cache,
    patch_mla_with_horizonkv,
    save_mla_session,
)
from palimpsest.mlx_x0.l4_archive import L4Config, select_l4_groups


def _get_model_layers(model: Any) -> list[nn.Module]:
    for obj in (
        model,
        getattr(model, "model", None),
        getattr(model, "language_model", None),
        getattr(getattr(model, "language_model", None), "model", None),
    ):
        if obj is not None:
            layers = getattr(obj, "layers", None)
            if layers is not None:
                return list(layers)
    return []


def _is_sliding_layer(layer: Any) -> bool:
    attn = getattr(layer, "self_attn", None)
    orig = getattr(attn, "_orig", attn) if attn is not None else None
    for obj in (layer, orig):
        if obj is None:
            continue
        if getattr(obj, "use_sliding", False) or getattr(obj, "is_sliding", False):
            return True
        lt = getattr(obj, "layer_type", None)
        if lt in ("sliding_attention", "local_attention"):
            return True
    return False


def _has_attn_logit_softcapping(layer: Any) -> bool:
    """Detect Gemma2-style attention logit softcapping layers that standard SDPA/FlashDecode cannot emulate."""
    attn = getattr(layer, "self_attn", None)
    orig = getattr(attn, "_orig", attn) if attn is not None else None
    for obj in (layer, orig):
        if obj is None:
            continue
        cap = getattr(obj, "attn_logit_softcapping", None)
        if cap is not None and float(cap) > 0.0:
            return True
    return False


def _is_non_attention_layer(layer: Any) -> bool:
    lt = getattr(layer, "layer_type", None)
    if lt in ("linear_attention", "mamba", "ssm", "recurrent"):
        return True
    return getattr(layer, "self_attn", None) is None


def detect_architecture(model: Any) -> str:
    """Detect model attention family: `'qwen4'`, `'mla'`, `'gqa'`, or `'unknown'`."""
    layers = _get_model_layers(model)
    if not layers:
        return "unknown"

    # 1. Qwen4 hybrid linear + QSAIndexer full_attention
    for layer in layers:
        if getattr(layer, "layer_type", None) == "full_attention":
            attn = getattr(layer, "self_attn", None)
            orig = getattr(attn, "_orig", attn)
            if orig is not None and hasattr(orig, "indexer"):
                return "qwen4"

    # 2. Multi-Head Latent Attention (DeepSeek-V2 / V3 / Kimi-K2)
    for layer in layers:
        attn = getattr(layer, "self_attn", None)
        if attn is not None and is_mla_attention(attn):
            return "mla"

    # 3. Standard GQA / MHA Transformer
    for layer in layers:
        attn = getattr(layer, "self_attn", None)
        if attn is not None and is_standard_gqa_attention(attn):
            return "gqa"

    return "unknown"


def _ensure_qwen4_cache_compat() -> None:
    """Add mlx_lm cache protocol properties onto HorizonQwen4LayerCache if absent."""
    from palimpsest.mlx_x0.qwen4_hkv import HorizonQwen4LayerCache

    if not hasattr(HorizonQwen4LayerCache, "state"):
        def _get_state(self: Any) -> list[mx.array]:
            return [
                x
                for x in (self.hot_k, self.hot_v, self.kv_tail_k, self.kv_tail_v, self.idx_tail, self._dec_k, self._dec_v)
                if x is not None
            ]

        HorizonQwen4LayerCache.state = property(_get_state)
    if not hasattr(HorizonQwen4LayerCache, "nbytes"):
        HorizonQwen4LayerCache.nbytes = property(lambda self: self.gpu_kv_bytes())
    if not hasattr(HorizonQwen4LayerCache, "size"):
        HorizonQwen4LayerCache.size = lambda self: int(self.offset)
    if not hasattr(HorizonQwen4LayerCache, "empty"):
        HorizonQwen4LayerCache.empty = lambda self: self.offset == 0
    if not hasattr(HorizonQwen4LayerCache, "is_trimmable"):
        HorizonQwen4LayerCache.is_trimmable = lambda self: False


def _session_nvme_dir(base_dir: Optional[Union[str, Path]]) -> Optional[Path]:
    if base_dir is None:
        return None
    return Path(base_dir) / f"hkv_{uuid.uuid4().hex[:8]}"


def _default_l4_mask(n_full: int, n_kv: int, l4_frac: float) -> list[list[bool]]:
    """Select `l4_frac` of `(layer, KV group)` pairs centered on middle-to-upper retrieval depth.

    Unselected `(layer, KV group)` pairs have no L4 archive and permanently discard non-sink
    KV entries once evicted past L1 and L2 (`l4_frac=1.0` archives all pairs).
    """
    if l4_frac <= 0.0 or n_full == 0:
        return [[False] * n_kv for _ in range(n_full)]
    if l4_frac >= 1.0:
        return [[True] * n_kv for _ in range(n_full)]
    total = n_full * n_kv
    n_keep = max(1, min(total, int(round(total * l4_frac))))
    # Rank layers by proximity to empirical retrieval depth (~55% depth)
    center = 0.55 * max(1, n_full - 1)
    pairs = sorted(
        ((abs(li - center), li, g) for li in range(n_full) for g in range(n_kv)),
        key=lambda t: (t[0], t[1], t[2]),
    )
    mask = [[False] * n_kv for _ in range(n_full)]
    for _, li, g in pairs[:n_keep]:
        mask[li][g] = True
    return mask


def attach(
    model: nn.Module,
    *,
    nvme_dir: Optional[Union[str, Path]] = None,
    hot_window: int = 512,
    l2_slots: int = 256,
    l4_frac: float = 0.50,
    refresh_interval: int = 16,
    head_profiles: Optional[Union[str, Path]] = None,
    encrypt_l4: bool = False,
    encryption_key: Optional[bytes | bytearray | memoryview | str] = None,
) -> nn.Module:
    """1-line universal HorizonKV bolt-on for any loaded MLX model.

    Auto-detects Qwen4-MoE, DeepSeek/Kimi MLA, or standard GQA (Llama/Qwen2/Qwen3/
    Qwen3-MoE/Mistral/Gemma3/Phi3), wraps compatible full-attention layers with zero
    weight copies, and overrides `model.make_cache` (using weak references so `model`
    is never trapped in a reference cycle) so standard `mlx_lm.generate`,
    `stream_generate`, and `mlx_lm.server` run in strictly O(1) GPU VRAM + O(1) Host RAM
    + O(T) NVMe storage automatically.

    Note on `l4_frac`:
      On standard GQA models, `l4_frac` (default `0.50`) controls the fraction of
      `(layer, KV group)` pairs with an L4 cold archive. The default selection can
      leave entire layers without L4 coverage.

      Unarchived pairs permanently discard non-sink KV entries once evicted from L1
      and L2. `cache_stats()` reports these losses as `dropped_kv_tokens`, summed
      across `(layer, KV group)` pairs.

      Set `l4_frac=1.0` to enable L4 coverage for all GQA pairs and prevent drops
      caused by missing archives.

      `l4_frac` does not apply to Qwen4 or MLA.
    """
    family = detect_architecture(model)
    base_nvme = Path(nvme_dir) if nvme_dir is not None else None
    model_ref = weakref.ref(model)
    eff_encrypt = bool(encrypt_l4 or encryption_key is not None)
    if eff_encrypt and base_nvme is None:
        raise ValueError(
            "encrypt_l4=True requires `nvme_dir=...` (NVMe L4 mode); "
            "Host RAM mode (`nvme_dir=None`) does not write or encrypt NVMe L4 files."
        )
    norm_key: Optional[bytearray] = None
    if eff_encrypt:
        from horizonkv.crypto import _import_aesgcm, normalize_l4_key

        _import_aesgcm()  # fail fast if cryptography is missing
        if encryption_key is not None:
            norm_key = normalize_l4_key(encryption_key)

    # Store original make_cache WITHOUT capturing a strong bound-method reference to `model`
    if hasattr(model, "_horizonkv_orig_make_cache_spec"):
        orig_is_bound, orig_make_cache_fn = model._horizonkv_orig_make_cache_spec
    else:
        raw_mc = getattr(model, "make_cache", None)
        if raw_mc is not None and getattr(raw_mc, "__self__", None) is model:
            orig_is_bound, orig_make_cache_fn = True, raw_mc.__func__
        else:
            orig_is_bound, orig_make_cache_fn = False, raw_mc
        model._horizonkv_orig_make_cache_spec = (orig_is_bound, orig_make_cache_fn)

    if family == "qwen4":
        from palimpsest.mlx_x0.qwen4_hkv import (
            make_qwen4_horizonkv_cache,
            patch_qwen4_with_horizonkv,
        )

        _ensure_qwen4_cache_compat()
        patched = patch_qwen4_with_horizonkv(model)

        def _make_qwen4_cache() -> list[Any]:
            m = model_ref()
            if m is None:
                raise ReferenceError("Attached model has been garbage-collected")
            return make_qwen4_horizonkv_cache(
                m,
                disk_dir=_session_nvme_dir(base_nvme),
                hot_window=hot_window,
                refresh_interval=refresh_interval,
                encrypt_l4=eff_encrypt,
                encryption_key=norm_key,
            )

        model.make_cache = _make_qwen4_cache
        model._horizonkv_info = {
            "family": "qwen4",
            "patched_layers": patched,
            "nvme_dir": str(base_nvme) if base_nvme is not None else None,
            "hot_window": int(hot_window),
            "refresh_interval": int(refresh_interval),
            "encrypt_l4": eff_encrypt,
        }
        return model

    if family == "mla":
        patched = patch_mla_with_horizonkv(model)

        def _make_mla_cache() -> list[HorizonMLACache]:
            m = model_ref()
            if m is None:
                raise ReferenceError("Attached model has been garbage-collected")
            return make_mla_horizonkv_cache(
                m,
                disk_dir=_session_nvme_dir(base_nvme),
                hot_window=hot_window,
                refresh_interval=refresh_interval,
                encrypt_l4=eff_encrypt,
                encryption_key=norm_key,
            )

        model.make_cache = _make_mla_cache
        model._horizonkv_info = {
            "family": "mla",
            "patched_layers": patched,
            "nvme_dir": str(base_nvme) if base_nvme is not None else None,
            "hot_window": int(hot_window),
            "refresh_interval": int(refresh_interval),
            "encrypt_l4": eff_encrypt,
        }
        return model

    if family == "gqa":
        layers = _get_model_layers(model)
        full_layer_indices: list[int] = []
        layer_specs: list[Optional[tuple[int, int, int, Optional[mx.array]]]] = []

        patched = 0
        for li, layer in enumerate(layers):
            if (
                _is_non_attention_layer(layer)
                or _is_sliding_layer(layer)
                or _has_attn_logit_softcapping(layer)
            ):
                layer_specs.append(None)
                continue
            attn = getattr(layer, "self_attn", None)
            if attn is not None and is_standard_gqa_attention(attn):
                if not isinstance(attn, HorizonGQAAttention):
                    layer.self_attn = HorizonGQAAttention(attn)
                n_q, n_kv, d_h = infer_gqa_dims(layer.self_attn)
                inv_freq = extract_layer_inv_freq(layer.self_attn, d_h)
                full_layer_indices.append(li)
                layer_specs.append((n_q, n_kv, d_h, inv_freq))
                patched += 1
            else:
                layer_specs.append(None)

        if patched == 0:
            raise ValueError(
                f"No compatible full-attention GQA layers found on {type(model).__name__} "
                "(local/sliding-window and attn_logit_softcapping layers are skipped to preserve exact attention)."
            )

        n_full = len(full_layer_indices)
        n_kv0 = layer_specs[full_layer_indices[0]][1] if n_full > 0 else 1

        # Build per-(full_layer, kv_group) L2 capacities and L4 enablement mask
        k_ep_grid: list[list[int]]
        l4_grid: list[list[bool]]
        if head_profiles is not None and n_full > 0:
            from palimpsest.compiler.allocate import compile_kv_group_allocation

            alloc = compile_kv_group_allocation(
                head_profiles_path=Path(head_profiles),
                n_kv=n_kv0,
                total_group_slots=max(n_full * n_kv0 * 16, n_full * n_kv0 * int(l2_slots)),
            )
            raw_grid = alloc["k_per_group"]
            if len(raw_grid) == n_full:
                k_ep_grid = raw_grid
            else:
                k_ep_grid = [[int(l2_slots)] * n_kv0 for _ in range(n_full)]
            l4_cfg = L4Config(enabled=(l4_frac > 0.0), top_group_frac=float(l4_frac))
            l4_grid = select_l4_groups(k_ep_grid, l4_cfg)
        else:
            k_ep_grid = [[int(l2_slots)] * (layer_specs[li][1] if layer_specs[li] else n_kv0) for li in full_layer_indices]
            l4_grid = _default_l4_mask(n_full, n_kv0, float(l4_frac))

        full_pos_map = {li: idx for idx, li in enumerate(full_layer_indices)}

        def _make_gqa_cache() -> list[Any]:
            sess_dir = _session_nvme_dir(base_nvme)
            fallback_caches = None
            if callable(orig_make_cache_fn):
                if orig_is_bound:
                    m = model_ref()
                    if m is None:
                        raise ReferenceError("Attached model has been garbage-collected")
                    fallback_caches = orig_make_cache_fn(m)
                else:
                    fallback_caches = orig_make_cache_fn()
            gqa_sc = None
            if eff_encrypt:
                from horizonkv.crypto import L4SessionCipher

                gqa_sc = L4SessionCipher(master_key=norm_key)
            caches: list[Any] = []
            try:
                for li, spec in enumerate(layer_specs):
                    if spec is None:
                        if fallback_caches is not None and li < len(fallback_caches):
                            caches.append(fallback_caches[li])
                        else:
                            from mlx_lm.models.cache import KVCache

                            caches.append(KVCache())
                        continue
                    n_q, n_kv, d_h, inv_freq = spec
                    fidx = full_pos_map[li]
                    row_ep = k_ep_grid[fidx] if len(k_ep_grid[fidx]) == n_kv else [int(l2_slots)] * n_kv
                    row_l4 = l4_grid[fidx] if len(l4_grid[fidx]) == n_kv else [l4_frac > 0.0] * n_kv
                    caches.append(
                        HorizonGQACache(
                            n_q=n_q,
                            n_kv=n_kv,
                            head_dim=d_h,
                            layer_idx=li,
                            hot_window=hot_window,
                            k_ep=row_ep,
                            l4_mask=row_l4,
                            disk_dir=sess_dir,
                            refresh_interval=refresh_interval,
                            inv_freq=inv_freq,
                            encrypt_l4=eff_encrypt,
                            _session_cipher=gqa_sc,
                        )
                    )
            except Exception:
                close_cache(caches)
                raise
            finally:
                if gqa_sc is not None:
                    gqa_sc.release()
            return caches

        model.make_cache = _make_gqa_cache
        model._horizonkv_info = {
            "family": "gqa",
            "patched_layers": patched,
            "nvme_dir": str(base_nvme) if base_nvme is not None else None,
            "hot_window": int(hot_window),
            "l2_slots": int(l2_slots),
            "l4_frac": float(l4_frac),
            "refresh_interval": int(refresh_interval),
            "encrypt_l4": eff_encrypt,
        }
        return model

    raise ValueError(
        f"Unsupported model architecture for horizonkv.attach(): could not detect Qwen4, MLA, or GQA layers on {type(model).__name__}"
    )


def cache_stats(caches: list[Any]) -> dict[str, Any]:
    """Honest byte breakdown across ALL HorizonKV cache families.

    Includes GPU hot KV, L4 working set, total active KV, L4 Host/NVMe bytes, MLX active
    memory, and GQA eviction-loss counters:
      - `dropped_kv_tokens`: total non-sink KV entries permanently discarded due to
        missing L4 archives, summed across unarchived `(layer, KV group)` pairs. Counts
        KV entries, not distinct input tokens (one token position can contribute once per
        unarchived `(layer, KV group)` pair). Does not verify the integrity of existing
        L4 archives; 0 for non-instrumented cache families.
      - `unarchived_kv_groups`: total GQA `(layer, KV group)` pairs with no L4 archive.

    Note: collecting `dropped_kv_tokens` on unarchived GQA caches may evaluate pending
    GPU position arrays.
    """
    gpu_kv = 0
    hot_kv = 0
    working_set = 0
    other_gpu = 0
    l4_host = 0
    l4_disk = 0
    dropped_kv_tokens = 0
    unarchived_kv_groups = 0
    max_offset = 0
    horizon_offsets: set[int] = set()
    n_horizon = 0

    for c in caches:
        if c is None:
            continue
        off = getattr(c, "offset", None)
        if isinstance(off, int) and off > max_offset:
            max_offset = off

        if hasattr(c, "gpu_kv_bytes") and hasattr(c, "host_bytes") and hasattr(c, "disk_bytes"):
            n_horizon += 1
            if isinstance(off, int):
                horizon_offsets.add(off)
            tot_c = int(c.gpu_kv_bytes())
            gpu_kv += tot_c
            if hasattr(c, "hot_kv_bytes") and hasattr(c, "working_set_bytes"):
                hot_kv += int(c.hot_kv_bytes())
                working_set += int(c.working_set_bytes())
            else:
                hot_kv += tot_c
            l4_host += int(c.host_bytes())
            l4_disk += int(c.disk_bytes())
            get_dropped = getattr(c, "dropped_kv_tokens", None)
            if callable(get_dropped):
                dropped_kv_tokens += int(get_dropped())
            get_unarchived = getattr(c, "unarchived_kv_groups", None)
            if callable(get_unarchived):
                unarchived_kv_groups += int(get_unarchived())
        elif hasattr(c, "nbytes"):
            try:
                other_gpu += int(c.nbytes)
            except Exception:
                pass
        elif hasattr(c, "cache") and isinstance(c.cache, (list, tuple)):
            for x in c.cache:
                if hasattr(x, "nbytes"):
                    other_gpu += int(x.nbytes)

    mib = float(1024**2)
    try:
        mlx_active_mib = round(float(mx.get_active_memory()) / mib, 2)
    except Exception:
        mlx_active_mib = 0.0
    return {
        "hot_kv_mib": round(hot_kv / mib, 4),
        "working_set_mib": round(working_set / mib, 4),
        "gpu_kv_mib": round(gpu_kv / mib, 4),
        "other_gpu_mib": round(other_gpu / mib, 4),
        "total_gpu_mib": round((gpu_kv + other_gpu) / mib, 4),
        "mlx_active_mib": mlx_active_mib,
        "l4_host_mib": round(l4_host / mib, 4),
        "l4_nvme_mib": round(l4_disk / mib, 4),
        "gpu_kv_bytes": gpu_kv,
        "hot_kv_bytes": hot_kv,
        "working_set_bytes": working_set,
        "l4_host_bytes": l4_host,
        "l4_nvme_bytes": l4_disk,
        "dropped_kv_tokens": dropped_kv_tokens,
        "unarchived_kv_groups": unarchived_kv_groups,
        "offset": max_offset,
        "offset_consistent": len(horizon_offsets) <= 1,
        "n_layers": len(caches),
        "n_horizon_layers": n_horizon,
    }


def close_cache(caches: list[Any]) -> None:
    """Close and clean up NVMe Direct-I/O file descriptors and empty session dirs across any HorizonKV cache list."""
    if not caches:
        return
    dirs_to_prune: set[Path] = set()
    for c in caches:
        if c is None:
            continue
        dp = getattr(c, "disk_path", None)
        if dp is not None and getattr(c, "_unlink_on_close", False):
            dirs_to_prune.add(Path(dp).parent)
        ls = getattr(c, "layer_state", None)
        if ls is not None:
            for a in getattr(ls, "l4_archives", ()):
                if a is not None and getattr(a, "disk_path", None) is not None and getattr(a, "_unlink_on_close", False):
                    dirs_to_prune.add(Path(a.disk_path).parent)
        if hasattr(c, "close") and callable(c.close):
            c.close()
        elif hasattr(c, "close_l4") and callable(c.close_l4):
            c.close_l4()
    for d in dirs_to_prune:
        if d.name.startswith("hkv_"):
            try:
                d.rmdir()  # only succeeds if empty
            except OSError:
                pass


def save_session(
    caches: list[Any],
    session_dir: Union[str, Path],
    *,
    encryption_key: Optional[bytes | bytearray | memoryview | str] = None,
) -> Path:
    """Persist a disk-backed HorizonKV session (Qwen4 or DeepSeek MLA) for zero-prefill cold resume."""
    sdir = Path(session_dir)
    mla_layers = [c for c in caches if isinstance(c, HorizonMLACache)]
    if mla_layers:
        offsets = {int(c.offset) for c in mla_layers}
        if len(offsets) > 1:
            raise ValueError(
                f"Refusing to save session with skewed MLA layer offsets: {sorted(offsets)}"
            )
        return save_mla_session(caches, sdir, encryption_key=encryption_key)
    from palimpsest.mlx_x0.qwen4_hkv import HorizonQwen4LayerCache, save_qwen4_session

    qwen4_layers = [c for c in caches if isinstance(c, HorizonQwen4LayerCache)]
    if qwen4_layers:
        offsets = {int(c.offset) for c in qwen4_layers}
        if len(offsets) > 1:
            raise ValueError(
                f"Refusing to save session with skewed Qwen4 layer offsets: {sorted(offsets)}"
            )
        return save_qwen4_session(caches, sdir, encryption_key=encryption_key)
    raise ValueError("save_session currently supports disk-backed Qwen4 and DeepSeek MLA caches (plus horizonkv.torch_mla.TorchHorizonMLACache.save_session).")


def load_session(
    session_dir: Union[str, Path],
    refresh_interval: Optional[int] = None,
    *,
    encryption_key: Optional[bytes | bytearray | memoryview | str] = None,
    require_encryption: bool = False,
) -> list[Any]:
    """Re-open a persisted HorizonKV NVMe L4 session (auto-detects Qwen4 vs DeepSeek MLA)."""
    import json

    sdir = Path(session_dir)
    meta = json.loads((sdir / "meta.json").read_text())
    if meta.get("family") == "mla" or any(lm.get("type") == "hkv_mla" for lm in meta.get("layers", [])):
        return load_mla_session(
            sdir,
            refresh_interval=refresh_interval,
            encryption_key=encryption_key,
            require_encryption=require_encryption,
        )
    from palimpsest.mlx_x0.qwen4_hkv import load_qwen4_session

    return load_qwen4_session(
        sdir,
        refresh_interval=refresh_interval,
        encryption_key=encryption_key,
        require_encryption=require_encryption,
    )
