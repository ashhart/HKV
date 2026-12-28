"""HorizonKV CLI (`hkv`): zero-friction runner, chat, OpenAI server, universal wrapper, and TensorFold launcher."""

from __future__ import annotations

import argparse
import contextlib
import functools
import importlib
import os
import platform
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import horizonkv
try:
    from horizonkv.attach import attach, cache_stats, close_cache, prefill
except ImportError:
    attach = None  # type: ignore[assignment]
    cache_stats = None  # type: ignore[assignment]
    close_cache = None  # type: ignore[assignment]
    prefill = None  # type: ignore[assignment]

_ORIG_ATTACH_PREFILL = prefill
_VALID_PREFILL_MODES = ("auto", "layerwise", "streaming")
_UNSET = object()


def _validate_prefill_mode(prefill_mode: Any) -> str:
    if not isinstance(prefill_mode, str) or prefill_mode not in _VALID_PREFILL_MODES:
        raise ValueError(
            f"Invalid prefill_mode {prefill_mode!r}; expected one of 'auto', 'layerwise', or 'streaming'."
        )
    return prefill_mode


def get_sitehook_dir() -> Path:
    """Return the absolute path to `horizonkv/sitehook` containing `sitecustomize.py`."""
    return (Path(__file__).resolve().parent / "sitehook").resolve()


def build_wrap_env(
    *,
    nvme_dir: Optional[str | Path] = None,
    l4_frac: float = 0.50,
    hot_window: int = 512,
    l2_slots: int = 256,
    refresh_interval: int = 16,
    head_profiles: Optional[str | Path] = None,
    sector_align: bool = False,
    encrypt_l4: bool = False,
    encryption_key_env: Optional[str] = None,
    prefill_mode: str = "auto",
    quiet: bool = False,
    base_env: Optional[Mapping[str, str]] = None,
) -> dict[str, str]:
    """Build subprocess environment with `PYTHONPATH` prepended by sitehook + `HKV_BOLT_ON=1`."""
    env = dict(os.environ if base_env is None else base_env)
    hook_dir = str(get_sitehook_dir())
    existing_pp = env.get("PYTHONPATH", "")
    parts = [p for p in existing_pp.split(os.pathsep) if p] if existing_pp else []
    if hook_dir not in parts:
        parts.insert(0, hook_dir)
    # Also ensure repo/package root is importable if running from editable/source tree
    pkg_parent = str(Path(__file__).resolve().parent.parent)
    if pkg_parent not in parts:
        parts.append(pkg_parent)
    env["PYTHONPATH"] = os.pathsep.join(parts)
    env["HKV_BOLT_ON"] = "1"
    env["HKV_L4_FRAC"] = str(float(l4_frac))
    env["HKV_HOT_WINDOW"] = str(int(hot_window))
    env["HKV_L2_SLOTS"] = str(int(l2_slots))
    env["HKV_REFRESH_INTERVAL"] = str(int(refresh_interval))
    if nvme_dir is not None and str(nvme_dir).strip():
        env["HKV_NVME_DIR"] = str(Path(nvme_dir).expanduser())
    else:
        env.pop("HKV_NVME_DIR", None)
    if head_profiles is not None and str(head_profiles).strip():
        env["HKV_HEAD_PROFILES"] = str(Path(head_profiles).expanduser())
    if sector_align:
        env["HKV_SECTOR_ALIGN"] = "1"
    else:
        env.pop("HKV_SECTOR_ALIGN", None)
    if encrypt_l4:
        env["HKV_ENCRYPT_L4"] = "1"
    else:
        env.pop("HKV_ENCRYPT_L4", None)
    if encryption_key_env is not None and str(encryption_key_env).strip():
        env["HKV_L4_KEY_ENV"] = str(encryption_key_env).strip()
        env["HKV_ENCRYPT_L4"] = "1"
    else:
        env.pop("HKV_L4_KEY_ENV", None)
    if prefill_mode is not None and str(prefill_mode).strip():
        env["HKV_PREFILL_MODE"] = _validate_prefill_mode(str(prefill_mode).strip().lower())
    if quiet:
        env["HKV_QUIET"] = "1"
    return env


def _resolve_tf_bin(bin_name: str) -> str:
    p = Path(bin_name).expanduser()
    if p.is_file():
        return str(p)
    found = shutil.which(bin_name)
    if found:
        return found
    return bin_name


def build_tf_command(
    *,
    bin_name: str = "mlx_tf",
    nvme_dir: Optional[str | Path] = None,
    extra_args: Sequence[str] = (),
) -> list[str]:
    """Construct TensorFold (`mlx_tf` / `qwen4`) command with `--horizon-kv <dir>` auto-injected."""
    resolved = _resolve_tf_bin(bin_name)
    args = list(extra_args)
    if args and args[0] == "--":
        args = args[1:]

    for a in args:
        if a in ("--encrypt-l4", "--encryption-key-env") or a.startswith("--encrypt"):
            raise ValueError(
                f"Flag {a!r} is not supported by `hkv tf`: external TensorFold binaries do not "
                "implement HorizonKV AES-256-GCM L4 encryption."
            )

    has_hkv_flag = any(
        a == "--horizon-kv" or a.startswith("--horizon-kv=")
        for a in args
    )
    cmd = [resolved]
    if not has_hkv_flag:
        if nvme_dir is not None and str(nvme_dir).strip():
            target_dir = Path(nvme_dir).expanduser()
        else:
            target_dir = Path(tempfile.mkdtemp(prefix="horizonkv_tf_"))
        cmd.extend(["--horizon-kv", str(target_dir)])
    cmd.extend(args)
    return cmd


def _register_qwen4_safe(model_id: str = "") -> bool:
    try:
        from palimpsest.mlx_x0.qwen4_hkv import register_qwen4_mlx

        ok = register_qwen4_mlx()
        if not ok and "qwen4" in model_id.lower():
            print(
                "[HorizonKV] Warning: installed mlx-lm does not expose qwen4_exp / MODEL_REMAPPING. "
                "Install the tested revision in constraints-apple-silicon.txt for Qwen4 support.",
                file=sys.stderr,
            )
        return bool(ok)
    except Exception as exc:
        if "qwen4" in model_id.lower():
            print(
                f"[HorizonKV] Warning: Qwen4 registration failed ({exc}). "
                "See constraints-apple-silicon.txt for the tested mlx-lm revision.",
                file=sys.stderr,
            )
        return False


def _peak_gpu_gib() -> float:
    try:
        import mlx.core as mx

        return float(mx.get_peak_memory()) / float(1024**3)
    except Exception:
        return 0.0


def _format_prompt(tokenizer: Any, prompt: str, system: Optional[str], use_chat_template: bool) -> str:
    if not use_chat_template or not getattr(tokenizer, "chat_template", None):
        return prompt
    messages: list[dict[str, str]] = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})
    try:
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    except Exception:
        return prompt


def _encode_prompt_ids(tokenizer: Any, prompt_str: str) -> list[int]:
    """Tokenize a formatted prompt string cleanly without injecting duplicate BOS tokens."""
    bos = getattr(tokenizer, "bos_token", None)
    add_special = (bos is None) or (not isinstance(bos, str)) or (not prompt_str.startswith(bos))
    return [int(t) for t in tokenizer.encode(prompt_str, add_special_tokens=add_special)]


def _encode_chat_prompt_ids(tokenizer: Any, messages: Sequence[Mapping[str, str]]) -> list[int]:
    """Format `messages` and tokenize cleanly without injecting duplicate BOS tokens."""
    if getattr(tokenizer, "chat_template", None):
        prompt_str = tokenizer.apply_chat_template(
            list(messages), tokenize=False, add_generation_prompt=True
        )
    else:
        prompt_str = (
            "\n".join(f"{m['role'].title()}: {m['content']}" for m in messages) + "\nAssistant:"
        )
    return _encode_prompt_ids(tokenizer, prompt_str)


def _is_prompt_cache_fresh(caches: Any) -> bool:
    """Return True iff `caches` is a non-empty list/tuple of fresh empty layer caches (offset == 0)."""
    if not isinstance(caches, (list, tuple)) or len(caches) == 0:
        return False
    for c in caches:
        if c is None:
            continue
        off = getattr(c, "offset", 0)
        if isinstance(off, int) and off != 0:
            return False
        empty_fn = getattr(c, "empty", None)
        if callable(empty_fn) and not empty_fn():
            return False
    return True


def _resolve_cache_hot_window(caches: Any, info: Mapping[str, Any]) -> int:
    """Resolve effective `hot_window` matching `horizonkv.attach.prefill()`."""
    if isinstance(caches, (list, tuple)):
        from horizonkv.gqa_cache import HorizonGQACache
        from horizonkv.mla import HorizonMLACache

        gqa_ws = [int(c.layer_state.W) for c in caches if isinstance(c, HorizonGQACache)]
        if gqa_ws:
            return min(gqa_ws)
        mla_ws = [int(c.hot_window) for c in caches if isinstance(c, HorizonMLACache)]
        if mla_ws:
            return min(mla_ws)
    return int(info.get("hot_window", 512))


def wrap_generate_step_with_layerwise(
    orig_generate_step: Any,
    *,
    prefill_mode: str = "auto",
) -> Any:
    """Wrap `mlx_lm.generate.generate_step` to run full-prompt zero-drift layerwise Flash L4 prefill.

    On eligible HorizonKV GQA/MLA models with a fresh cache and `input_embeddings is None`:
      - `prefill_mode="streaming"`: passes straight through to `orig_generate_step` untouched.
      - `prefill_mode="layerwise"`: triggers full-prompt layerwise prefill whenever `len(prompt) >= 1`.
      - `prefill_mode="auto"`: triggers full-prompt layerwise prefill whenever `len(prompt) > hot_window`.

    When triggered, runs `prefill(model, prompt, prompt_cache, ...)` over the ENTIRE prompt
    (never splitting `prompt[:-1]`), computes exact first-token logprobs & sampled token with
    `logits_processors` and `sampler`, yields `(first_y.item(), logprobs.squeeze(0))`, and
    continues multi-token decoding cleanly via `orig_generate_step(prompt=first_y.reshape(-1), ...)`.
    """
    mode = _validate_prefill_mode(prefill_mode)
    base_generate_step = getattr(orig_generate_step, "_horizonkv_orig", orig_generate_step)

    if mode == "streaming":
        @functools.wraps(base_generate_step)
        def _streaming_passthrough(*args: Any, **kwargs: Any) -> Any:
            return base_generate_step(*args, **kwargs)

        _streaming_passthrough._horizonkv_wrapped = True  # type: ignore[attr-defined]
        _streaming_passthrough._horizonkv_orig = base_generate_step  # type: ignore[attr-defined]
        _streaming_passthrough._horizonkv_prefill_mode = "streaming"  # type: ignore[attr-defined]
        return _streaming_passthrough

    @functools.wraps(base_generate_step)
    def _layerwise_generate_step(
        prompt: Any,
        model: Any,
        stream: Any = _UNSET,
        *,
        max_tokens: int = 256,
        sampler: Any = None,
        logits_processors: Any = None,
        max_kv_size: Any = None,
        prompt_cache: Any = None,
        prefill_step_size: int = 2048,
        kv_bits: Any = None,
        kv_group_size: int = 64,
        quantized_kv_start: Any = _UNSET,
        prompt_progress_callback: Any = None,
        input_embeddings: Any = None,
        **extra_kwargs: Any,
    ) -> Any:
        def _call_orig(
            p: Any,
            *,
            mt: int,
            lps: Any,
            pc: Any,
            prog_cb: Any,
            inp_emb: Any,
        ) -> Any:
            call_kw: dict[str, Any] = {
                "max_tokens": mt,
                "sampler": sampler,
                "logits_processors": lps,
                "max_kv_size": max_kv_size,
                "prompt_cache": pc,
                "prefill_step_size": prefill_step_size,
                "kv_bits": kv_bits,
                "kv_group_size": kv_group_size,
                "prompt_progress_callback": prog_cb,
                "input_embeddings": inp_emb,
            }
            if quantized_kv_start is not _UNSET:
                call_kw["quantized_kv_start"] = quantized_kv_start
            call_kw.update(extra_kwargs)
            if stream is not _UNSET:
                return base_generate_step(p, model, stream, **call_kw)
            return base_generate_step(p, model, **call_kw)

        info = getattr(model, "_horizonkv_info", None)
        family = info.get("family") if isinstance(info, dict) else None

        can_layerwise = (
            input_embeddings is None
            and isinstance(info, dict)
            and family in ("gqa", "mla")
        )
        if not can_layerwise:
            yield from _call_orig(
                prompt,
                mt=max_tokens,
                lps=logits_processors,
                pc=prompt_cache,
                prog_cb=prompt_progress_callback,
                inp_emb=input_embeddings,
            )
            return

        import mlx.core as mx

        if isinstance(prompt, mx.array):
            if prompt.ndim != 1 or int(prompt.shape[0]) < 1:
                yield from _call_orig(
                    prompt,
                    mt=max_tokens,
                    lps=logits_processors,
                    pc=prompt_cache,
                    prog_cb=prompt_progress_callback,
                    inp_emb=input_embeddings,
                )
                return
            prompt_1d = prompt
        else:
            if len(prompt) < 1:
                yield from _call_orig(
                    prompt,
                    mt=max_tokens,
                    lps=logits_processors,
                    pc=prompt_cache,
                    prog_cb=prompt_progress_callback,
                    inp_emb=input_embeddings,
                )
                return
            prompt_1d = mx.array(prompt, dtype=mx.int32)

        total_prompt_tokens = int(prompt_1d.shape[0])

        # Fast-path skip when prompt_cache is already provided and non-fresh, or auto length <= hot_window
        if prompt_cache is not None and not _is_prompt_cache_fresh(prompt_cache):
            yield from _call_orig(
                prompt,
                mt=max_tokens,
                lps=logits_processors,
                pc=prompt_cache,
                prog_cb=prompt_progress_callback,
                inp_emb=input_embeddings,
            )
            return

        est_hot_window = _resolve_cache_hot_window(prompt_cache, info)
        if mode == "auto" and total_prompt_tokens <= est_hot_window:
            yield from _call_orig(
                prompt,
                mt=max_tokens,
                lps=logits_processors,
                pc=prompt_cache,
                prog_cb=prompt_progress_callback,
                inp_emb=input_embeddings,
            )
            return

        created_cache = False
        if prompt_cache is None:
            from mlx_lm.models.cache import make_prompt_cache

            prompt_cache = make_prompt_cache(model, max_kv_size=max_kv_size)
            created_cache = True

        try:
            eff_hot_window = _resolve_cache_hot_window(prompt_cache, info)
            should_trigger = _is_prompt_cache_fresh(prompt_cache) and (
                (mode == "layerwise" and total_prompt_tokens >= 1)
                or (mode == "auto" and total_prompt_tokens > eff_hot_window)
            )
            if not should_trigger:
                yield from _call_orig(
                    prompt,
                    mt=max_tokens,
                    lps=logits_processors,
                    pc=prompt_cache,
                    prog_cb=prompt_progress_callback,
                    inp_emb=input_embeddings,
                )
                return

            _attach_mod = importlib.import_module("horizonkv.attach")

            prefill_fn = (
                prefill
                if (prefill is not None and prefill is not _ORIG_ATTACH_PREFILL)
                else _attach_mod.prefill
            )
            prog_cb = prompt_progress_callback or (lambda *_: None)
            eff_sampler = sampler or (lambda lp: mx.argmax(lp, axis=-1))
            stream_ctx = (
                mx.stream(stream)
                if (stream is not _UNSET and stream is not None)
                else contextlib.nullcontext()
            )

            prog_cb(0, total_prompt_tokens)
            with stream_ctx:
                logits = prefill_fn(
                    model,
                    prompt_1d,
                    prompt_cache,
                    mode=mode,
                    q_chunk=int(prefill_step_size),
                )
                if max_tokens == 0:
                    mx.eval(logits)
                    prog_cb(total_prompt_tokens, total_prompt_tokens)
                    return

                last_logits = logits[:, -1, :]
                if logits_processors:
                    for processor in logits_processors:
                        last_logits = processor(prompt_1d, last_logits)
                logprobs = last_logits - mx.logsumexp(last_logits, keepdims=True)
                first_y = eff_sampler(logprobs)
                first_logprobs = logprobs.squeeze(0)
                mx.eval(first_y, first_logprobs)
                first_tok = first_y.item()

            prog_cb(total_prompt_tokens, total_prompt_tokens)
            yield first_tok, first_logprobs

            if max_tokens == 1:
                return

            wrapped_lps = None
            if logits_processors:
                def _wrap_lp(lp: Any) -> Any:
                    def _wrapped_lp(gen_tokens: mx.array, step_logits: mx.array) -> mx.array:
                        full_tokens = mx.concat([prompt_1d, gen_tokens])
                        return lp(full_tokens, step_logits)

                    return _wrapped_lp

                wrapped_lps = [_wrap_lp(lp) for lp in logits_processors]

            rem_max_tokens = (max_tokens - 1) if max_tokens > 0 else -1
            yield from _call_orig(
                first_y.reshape(-1),
                mt=rem_max_tokens,
                lps=wrapped_lps,
                pc=prompt_cache,
                prog_cb=None,
                inp_emb=None,
            )
        finally:
            if created_cache and close_cache is not None:
                close_cache(prompt_cache)

    _layerwise_generate_step._horizonkv_wrapped = True  # type: ignore[attr-defined]
    _layerwise_generate_step._horizonkv_orig = base_generate_step  # type: ignore[attr-defined]
    _layerwise_generate_step._horizonkv_prefill_mode = mode  # type: ignore[attr-defined]
    return _layerwise_generate_step


@contextlib.contextmanager
def layerwise_generate_step_context(prefill_mode: str = "auto"):
    """Temporarily wrap `mlx_lm.generate.generate_step` (and `mlx_lm.generate_step` if exposed)."""
    mode = _validate_prefill_mode(prefill_mode)
    gen_mod = importlib.import_module("mlx_lm.generate")
    top_mod = sys.modules.get("mlx_lm")
    prev_gen_fn = gen_mod.generate_step
    has_top_attr = top_mod is not None and hasattr(top_mod, "generate_step")
    prev_top_fn = getattr(top_mod, "generate_step", None) if has_top_attr else None
    wrapped = wrap_generate_step_with_layerwise(prev_gen_fn, prefill_mode=mode)
    gen_mod.generate_step = wrapped
    if has_top_attr:
        top_mod.generate_step = wrapped
    try:
        yield wrapped
    finally:
        gen_mod.generate_step = prev_gen_fn
        if has_top_attr:
            top_mod.generate_step = prev_top_fn


def _plan_chat_turn_ids(
    full_ids: Sequence[int],
    cached_ids: Sequence[int],
    cache_offset: int,
) -> tuple[list[int], bool]:
    """Compute exact incremental token-ID delta for multi-turn KV reuse.

    Returns `(delta_ids, reuse_cache)`. Only reuses the existing KV cache when
    `cache_offset == len(cached_ids)` AND `full_ids` strictly extends `cached_ids`
    token-for-token; otherwise requests a clean cache reset.
    """
    n_cached = len(cached_ids)
    full_list = [int(t) for t in full_ids]
    if (
        n_cached > 0
        and int(cache_offset) == n_cached
        and len(full_list) > n_cached
        and full_list[:n_cached] == list(cached_ids)
    ):
        return full_list[n_cached:], True
    return full_list, False


def _record_chat_turn_committed_ids(
    prompt_prefix_ids: Sequence[int],
    streamed_responses: Sequence[Any],
    actual_cache_offset: int,
) -> list[int]:
    """Reconstruct exact token IDs committed inside `prompt_cache` after `stream_generate`.

    In `mlx_lm.generate.generate_step`, 1-step lookahead commits every yielded token
    (including the EOS token on `finish_reason == "stop"` AND the final token on
    `finish_reason == "length"`) into `prompt_cache`. Validating against `actual_cache_offset`
    keeps multi-turn token tracking exact across both stop/length finishes and future mlx_lm changes.
    """
    gen_ids: list[int] = []
    for item in streamed_responses:
        if isinstance(item, int) and not isinstance(item, bool):
            gen_ids.append(item)
        else:
            tok = getattr(item, "token", None)
            if tok is not None:
                gen_ids.append(int(tok))
    committed = [int(t) for t in prompt_prefix_ids] + gen_ids
    off = int(actual_cache_offset)
    if off == len(committed):
        return committed
    if gen_ids and off == len(committed) - 1:
        # Fallback if a backend stopped without committing the final lookahead token
        return committed[:-1]
    if off == len(prompt_prefix_ids):
        return [int(t) for t in prompt_prefix_ids]
    # Offset diverged unexpectedly: force clean re-prefill on next turn instead of silent drift
    return []


def _resolve_cli_encryption(args: argparse.Namespace) -> tuple[bool, Optional[bytearray]]:
    key_env = getattr(args, "encryption_key_env", None)
    if key_env:
        from horizonkv.crypto import key_from_env

        return True, key_from_env(str(key_env))
    return bool(getattr(args, "encrypt_l4", False)), None


def _dropped_kv_suffix(stats: Mapping[str, Any]) -> str:
    n = int(stats.get("dropped_kv_tokens", 0))
    return f" | Dropped GQA KV entries (cache total): {n:,}" if n > 0 else ""


def _cmd_run(args: argparse.Namespace) -> int:
    import mlx.core as mx
    from mlx_lm import load, stream_generate
    from mlx_lm.sample_utils import make_sampler

    _register_qwen4_safe(args.model)
    mx.reset_peak_memory()
    enc_l4, enc_key = _resolve_cli_encryption(args)

    print(f"[HorizonKV] Loading {args.model} ...", file=sys.stderr)
    model, tokenizer = load(args.model)
    attach(
        model,
        nvme_dir=args.nvme_dir,
        hot_window=args.hot_window,
        l2_slots=args.l2_slots,
        l4_frac=args.l4_frac,
        refresh_interval=args.refresh_interval,
        head_profiles=args.head_profiles,
        sector_align=bool(getattr(args, "sector_align", False)),
        encrypt_l4=enc_l4,
        encryption_key=enc_key,
    )
    info = getattr(model, "_horizonkv_info", {})
    print(
        f"[HorizonKV] Attached ({info.get('family', '?')}, "
        f"{info.get('patched_layers', '?')} layers, L4={info.get('nvme_dir') or 'RAM'})",
        file=sys.stderr,
    )

    prompt_text = _format_prompt(tokenizer, args.prompt, args.system, not args.no_chat_template)
    prompt_ids = _encode_prompt_ids(tokenizer, prompt_text)
    caches = model.make_cache()
    sampler = make_sampler(temp=float(args.temp))
    prefill_mode = _validate_prefill_mode(str(getattr(args, "prefill_mode", "auto")))

    last_resp = None
    try:
        stream_prompt: Any = prompt_ids if prompt_ids else prompt_text
        with layerwise_generate_step_context(prefill_mode=prefill_mode):
            for resp in stream_generate(
                model,
                tokenizer,
                prompt=stream_prompt,
                max_tokens=int(args.max_tokens),
                sampler=sampler,
                prompt_cache=caches,
                prefill_step_size=int(args.prefill_step_size),
            ):
                print(resp.text, end="", flush=True)
                last_resp = resp
        print()

        stats = cache_stats(caches)
        peak_gib = _peak_gpu_gib()
        prompt_tps = getattr(last_resp, "prompt_tps", 0.0) if last_resp else 0.0
        gen_tps = getattr(last_resp, "generation_tps", 0.0) if last_resp else 0.0
        gen_toks = getattr(last_resp, "generation_tokens", 0) if last_resp else 0
        prompt_toks = getattr(last_resp, "prompt_tokens", 0) if last_resp else 0
        dropped_s = _dropped_kv_suffix(stats)
        print(
            f"\n[HorizonKV Telemetry] "
            f"Tokens: {prompt_toks} prompt + {gen_toks} gen | "
            f"GPU KV: {stats['gpu_kv_mib']:.2f} MiB | "
            f"L4 Host: {stats['l4_host_mib']:.4f} MiB | "
            f"L4 NVMe: {stats['l4_nvme_mib']:.2f} MiB{dropped_s} | "
            f"Peak GPU: {peak_gib:.2f} GiB | "
            f"Speed: {prompt_tps:.1f} prefill / {gen_tps:.1f} tok/s",
            file=sys.stderr,
        )
    finally:
        close_cache(caches)
        if isinstance(enc_key, bytearray):
            from horizonkv.crypto import _zero_bytearray

            _zero_bytearray(enc_key)
    return 0


def _cmd_chat(args: argparse.Namespace) -> int:
    import mlx.core as mx
    from mlx_lm import load, stream_generate
    from mlx_lm.sample_utils import make_sampler

    _register_qwen4_safe(args.model)
    mx.reset_peak_memory()
    enc_l4, enc_key = _resolve_cli_encryption(args)

    print(f"[HorizonKV] Loading {args.model} for interactive chat ...", file=sys.stderr)
    model, tokenizer = load(args.model)
    attach(
        model,
        nvme_dir=args.nvme_dir,
        hot_window=args.hot_window,
        l2_slots=args.l2_slots,
        l4_frac=args.l4_frac,
        refresh_interval=args.refresh_interval,
        head_profiles=args.head_profiles,
        sector_align=bool(getattr(args, "sector_align", False)),
        encrypt_l4=enc_l4,
        encryption_key=enc_key,
    )
    info = getattr(model, "_horizonkv_info", {})
    print(
        f"[HorizonKV] Ready ({info.get('family', '?')}, {info.get('patched_layers', '?')} layers, "
        f"L4={info.get('nvme_dir') or 'RAM'}). Commands: /clear, /stats, /quit",
        file=sys.stderr,
    )

    sampler = make_sampler(temp=float(args.temp))
    messages: list[dict[str, str]] = []
    if args.system:
        messages.append({"role": "system", "content": args.system})
    caches = model.make_cache()
    cached_ids: list[int] = []

    try:
        while True:
            try:
                user_text = input("\nUser> ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if not user_text:
                continue
            if user_text in ("/quit", "/exit"):
                break
            if user_text == "/clear":
                close_cache(caches)
                caches = model.make_cache()
                cached_ids = []
                messages = [{"role": "system", "content": args.system}] if args.system else []
                print("[HorizonKV] Cache cleared.", file=sys.stderr)
                continue
            if user_text == "/stats":
                st = cache_stats(caches)
                dropped_s = _dropped_kv_suffix(st)
                print(
                    f"[HorizonKV] Offset: {st['offset']} | GPU KV: {st['gpu_kv_mib']:.2f} MiB | "
                    f"L4 Host: {st['l4_host_mib']:.4f} MiB | L4 NVMe: {st['l4_nvme_mib']:.2f} MiB{dropped_s} | "
                    f"Peak GPU: {_peak_gpu_gib():.2f} GiB",
                    file=sys.stderr,
                )
                continue

            messages.append({"role": "user", "content": user_text})
            full_ids = _encode_chat_prompt_ids(tokenizer, messages)

            # Incremental multi-turn reuse in exact token-ID space: never pass raw str slices
            # (which would trigger add_special_tokens=True / double-BOS mid-conversation!).
            delta_ids, reuse = _plan_chat_turn_ids(
                full_ids, cached_ids, cache_stats(caches)["offset"]
            )
            if not reuse:
                close_cache(caches)
                caches = model.make_cache()
                cached_ids = []
                delta_ids = full_ids

            prefill_mode = _validate_prefill_mode(str(getattr(args, "prefill_mode", "auto")))

            print("Assistant> ", end="", flush=True)
            reply_parts: list[str] = []
            turn_token_ids: list[int] = []
            gen_tps: float = 0.0
            with layerwise_generate_step_context(prefill_mode=prefill_mode):
                for resp in stream_generate(
                    model,
                    tokenizer,
                    prompt=delta_ids,
                    max_tokens=int(args.max_tokens),
                    sampler=sampler,
                    prompt_cache=caches,
                    prefill_step_size=int(args.prefill_step_size),
                ):
                    print(resp.text, end="", flush=True)
                    reply_parts.append(resp.text)
                    tok = getattr(resp, "token", None)
                    if tok is not None:
                        turn_token_ids.append(int(tok))
                    tps_v = getattr(resp, "generation_tps", None)
                    if tps_v is not None:
                        gen_tps = float(tps_v)
            print()
            reply_text = "".join(reply_parts)
            messages.append({"role": "assistant", "content": reply_text})

            st = cache_stats(caches)
            cached_ids = _record_chat_turn_committed_ids(
                cached_ids + delta_ids, turn_token_ids, st["offset"]
            )
            dropped_s = _dropped_kv_suffix(st)
            print(
                f"[HorizonKV] GPU KV: {st['gpu_kv_mib']:.2f} MiB | "
                f"L4 Host: {st['l4_host_mib']:.4f} MiB | "
                f"L4 NVMe: {st['l4_nvme_mib']:.2f} MiB{dropped_s} | "
                f"Peak GPU: {_peak_gpu_gib():.2f} GiB | {gen_tps:.1f} tok/s",
                file=sys.stderr,
            )
    finally:
        close_cache(caches)
        if isinstance(enc_key, bytearray):
            from horizonkv.crypto import _zero_bytearray

            _zero_bytearray(enc_key)
    return 0


def _cmd_serve(args: argparse.Namespace, extra: Sequence[str]) -> int:
    env = build_wrap_env(
        nvme_dir=args.nvme_dir,
        l4_frac=args.l4_frac,
        hot_window=args.hot_window,
        l2_slots=args.l2_slots,
        refresh_interval=args.refresh_interval,
        head_profiles=args.head_profiles,
        sector_align=bool(getattr(args, "sector_align", False)),
        encrypt_l4=bool(getattr(args, "encrypt_l4", False)),
        encryption_key_env=getattr(args, "encryption_key_env", None),
        prefill_mode=str(getattr(args, "prefill_mode", "auto")),
    )
    cmd = [
        sys.executable,
        "-m",
        "mlx_lm.server",
        "--model",
        args.model,
        "--host",
        args.host,
        "--port",
        str(args.port),
        *extra,
    ]
    print(
        f"[HorizonKV] Starting OpenAI-compatible server on http://{args.host}:{args.port} "
        f"(model={args.model}, L4={args.nvme_dir or 'RAM'})",
        file=sys.stderr,
    )
    return subprocess.call(cmd, env=env)


def _cmd_wrap(args: argparse.Namespace, cmd: Sequence[str]) -> int:
    command = list(cmd)
    if command and command[0] == "--":
        command = command[1:]
    if not command:
        print("Error: `hkv wrap` requires a command after `--` (e.g. `hkv wrap -- python app.py`).", file=sys.stderr)
        return 2
    env = build_wrap_env(
        nvme_dir=args.nvme_dir,
        l4_frac=args.l4_frac,
        hot_window=args.hot_window,
        l2_slots=args.l2_slots,
        refresh_interval=args.refresh_interval,
        head_profiles=args.head_profiles,
        sector_align=bool(getattr(args, "sector_align", False)),
        encrypt_l4=bool(getattr(args, "encrypt_l4", False)),
        encryption_key_env=getattr(args, "encryption_key_env", None),
        prefill_mode=str(getattr(args, "prefill_mode", "auto")),
        quiet=args.quiet,
    )
    return subprocess.call(command, env=env)


def _cmd_tf(args: argparse.Namespace, extra: Sequence[str]) -> int:
    try:
        cmd = build_tf_command(bin_name=args.bin, nvme_dir=args.nvme_dir, extra_args=extra)
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    bin_path = cmd[0]
    if not Path(bin_path).is_file() and shutil.which(bin_path) is None:
        print(
            f"Error: TensorFold binary {bin_path!r} not found in PATH. "
            f"Build TensorFold (`zig build -Doptimize=ReleaseFast`) or pass `--bin /path/to/{args.bin}`.",
            file=sys.stderr,
        )
        return 127
    # Ensure NVMe target directory exists if we injected --horizon-kv
    if "--horizon-kv" in cmd:
        idx = cmd.index("--horizon-kv")
        if idx + 1 < len(cmd):
            Path(cmd[idx + 1]).mkdir(parents=True, exist_ok=True)
    return subprocess.call(cmd)


def format_info() -> str:
    """Format HorizonKV installation, probed backend capabilities, and adapter status."""
    mlx_ver = "not installed"
    mlx_lm_ver = "not installed"
    metal_status = "unavailable"
    device_str = "unknown"
    qwen4_status = "UNAVAILABLE (requires mlx-lm with qwen4_exp; see constraints-apple-silicon.txt)"
    torch_status = "not installed (optional: pip install -e '.[cuda]')"
    vllm_status = "not installed (standalone protocol fallback active)"
    crypto_status = "not installed (optional: pip install 'horizonkv[crypto]')"

    try:
        import cryptography  # type: ignore[import-not-found]

        crypto_status = f"OK (AES-256-GCM AEAD + HKDF-SHA256, cryptography {getattr(cryptography, '__version__', 'installed')})"
    except Exception:
        pass

    try:
        import mlx.core as mx

        mlx_ver = getattr(mx, "__version__", "installed")
        device_str = str(mx.default_device())
        try:
            info = mx.device_info()
            arch = info.get("architecture", "Apple Silicon")
            max_mem_gib = info.get("memory_size", 0) / float(1024**3)
            metal_status = f"active ({arch}, {max_mem_gib:.1f} GiB unified)"
        except Exception:
            metal_status = "active" if "gpu" in device_str.lower() else "cpu-only"
    except Exception:
        pass

    try:
        import mlx_lm

        mlx_lm_ver = getattr(mlx_lm, "__version__", "installed")
        try:
            from mlx_lm.models import MODEL_REMAPPING  # noqa: F401
            from mlx_lm.models import qwen4_exp  # noqa: F401

            qwen4_status = "OK (qwen4_exp + MODEL_REMAPPING available)"
        except Exception:
            pass
    except Exception:
        pass

    try:
        import torch

        cuda_s = f"CUDA {torch.version.cuda} ({torch.cuda.get_device_name(0)})" if torch.cuda.is_available() else "CPU-only"
        torch_status = f"OK ({torch.__version__}, {cuda_s})"
    except Exception:
        pass

    try:
        import vllm  # type: ignore[import-not-found]

        vllm_status = f"OK ({getattr(vllm, '__version__', 'installed')})"
    except Exception:
        pass

    try:
        from horizonkv.native import native_info

        ninfo = native_info()
        if ninfo.get("loaded"):
            zig_status = (
                f"OK (Zig shared core v{ninfo['version']}, SIMD={ninfo['simd']}, "
                f"AEAD={ninfo['aead']})"
            )
        else:
            zig_status = "fallback (pure Python/NumPy; install zig 0.17+ to auto-compile)"
    except Exception:
        zig_status = "fallback (pure Python/NumPy)"

    mlx_ok = "OK" if (mlx_ver != "not installed" and mlx_lm_ver != "not installed") else "UNAVAILABLE"
    if torch_status.startswith("OK") and vllm_status.startswith("OK"):
        vllm_adapter_status = "OK (vLLM imported; CPU-tested)"
    elif torch_status.startswith("OK"):
        vllm_adapter_status = "FALLBACK (vLLM not installed; standalone CPU stub)"
    else:
        vllm_adapter_status = "OPTIONAL (requires PyTorch + vLLM)"
    lines = [
        f"HorizonKV v{horizonkv.__version__}  (O(1) GPU VRAM + O(1) Host RAM + O(T) NVMe L4)",
        f"  Python       : {platform.python_version()} ({platform.system()} {platform.machine()})",
        f"  MLX          : {mlx_ver}  |  mlx-lm: {mlx_lm_ver}",
        f"  Metal Device : {device_str}  ({metal_status})",
        f"  Native Core  : {zig_status}",
        f"  PyTorch/CUDA : {torch_status}",
        f"  vLLM         : {vllm_status}",
        f"  L4 AEAD      : {crypto_status}",
        f"  Direct-I/O   : macOS F_NOCACHE / Linux POSIX_FADV_DONTNEED",
        f"  Sitehook     : {get_sitehook_dir() / 'sitecustomize.py'}",
        "",
        "Probed Engine Adapters:",
        f"  1. MLX Standard GQA   [{mlx_ok}] (Llama, Qwen2, Qwen3, Mistral, Gemma3, Phi3)",
        "     -> HorizonGQACache + Metal int8 FlashDecoding + NVMe Direct-I/O L4",
        f"  2. MLX Hybrid Gated   [{mlx_ok}] (Qwen3.5, Qwen3-Next GatedDeltaNet + Gated GQA)",
        "     -> HorizonGQAAttention gated-q_proj + Atomic Encrypted GQA Sessions",
        f"  3. MLX Sparse MoE     [{mlx_ok}] (Qwen3-MoE, Mixtral)",
        "     -> HorizonGQACache + Tomography-Compiled Per-Group L2/L4",
        f"  4. MLX Hybrid QSA     [{qwen4_status}]",
        "     -> HorizonQwen4LayerCache + QD=16 NVMe Direct-I/O L4",
        f"  5. MLX Latent MLA     [{mlx_ok}] (DeepSeek-V2, DeepSeek-V3, R1, Kimi-K2)",
        "     -> HorizonMLACache + Absorbed-Space B=16 Box-Bound NVMe Direct-I/O L4",
        f"  6. PyTorch / CUDA MLA [{'OK' if torch_status.startswith('OK') else 'OPTIONAL'}] (DeepSeek-V2, DeepSeek-V3, R1, Kimi-K2)",
        "     -> horizonkv.torch_mla.TorchHorizonMLACache + Level-2 .mla.sbox Super-Box",
        f"  7. vLLM v1 Connector  [{vllm_adapter_status}] (full_restore KVConnectorBase_V1)",
        "     -> horizonkv.vllm_connector.HorizonKVConnector",
        "  8. TensorFold Zig     [CLI] (mlx_tf, qwen4)",
        "     -> `hkv tf` auto-injecting `--horizon-kv <dir>` Direct-I/O L4",
    ]
    return "\n".join(lines)


def _add_common_hkv_args(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--nvme-dir",
        type=str,
        default=None,
        help="Directory for O(T) NVMe Direct-I/O L4 store (macOS F_NOCACHE / Linux POSIX_FADV_DONTNEED; RAM if omitted).",
    )
    p.add_argument("--hot-window", type=int, default=512, help="L1_hot GPU sliding window tokens (default: 512).")
    p.add_argument("--l2-slots", type=int, default=256, help="Per-KV-group int8 L2 slots for GQA models (default: 256).")
    p.add_argument(
        "--l4-frac",
        type=float,
        default=0.50,
        help=(
            "Fraction of GQA (layer, KV group) pairs with L4 archives "
            "(default: 0.50). Unarchived pairs permanently discard KV entries "
            "evicted past L1/L2. Use 1.0 for full L4 coverage."
        ),
    )
    p.add_argument("--refresh-interval", type=int, default=16, help="Decode working-set L4 refresh interval (default: 16).")
    p.add_argument("--head-profiles", type=str, default=None, help="Optional tomography head_profiles.json for GQA compilation.")
    p.add_argument(
        "--sector-align",
        action="store_true",
        help="Pad NVMe L4 block records to 4 KiB sector boundaries for F_NOCACHE / external USB4 SSDs.",
    )
    p.add_argument(
        "--encrypt-l4",
        action="store_true",
        help="Encrypt cold NVMe L4 blocks with per-session hardware AES-256-GCM AEAD + instant crypto-shredding on close.",
    )
    p.add_argument(
        "--encryption-key-env",
        type=str,
        default=None,
        help="Environment variable holding a 256-bit hex/base64 L4 master key (implies --encrypt-l4; enables encrypted cold resume).",
    )
    p.add_argument(
        "--prefill-mode",
        choices=("auto", "layerwise", "streaming"),
        default="auto",
        help=(
            "Prefill execution mode for GQA/MLA models: 'auto' runs zero-drift layerwise Flash L4 "
            "prefill when prompt exceeds hot_window on a fresh cache (default: auto)."
        ),
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="hkv",
        description="HorizonKV: O(1)-VRAM & O(1)-Host-RAM attention with O(T) NVMe Direct-I/O L4 for MLX & TensorFold.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # hkv run
    p_run = sub.add_parser("run", help="Load any MLX model with HorizonKV bolted on and generate.")
    p_run.add_argument("model", type=str, help="Local path or Hugging Face repo ID.")
    p_run.add_argument("--prompt", "-p", type=str, required=True, help="Input prompt text.")
    p_run.add_argument("--max-tokens", "-m", type=int, default=256, help="Maximum tokens to generate.")
    p_run.add_argument("--temp", type=float, default=0.0, help="Sampling temperature (default: 0.0 greedy).")
    p_run.add_argument("--system", type=str, default=None, help="Optional system prompt.")
    p_run.add_argument("--no-chat-template", action="store_true", help="Send raw prompt without chat template.")
    p_run.add_argument("--prefill-step-size", type=int, default=512, help="Prefill chunk size (default: 512).")
    _add_common_hkv_args(p_run)

    # hkv chat
    p_chat = sub.add_parser("chat", help="Interactive multi-turn chat with live HorizonKV telemetry.")
    p_chat.add_argument("model", type=str, help="Local path or Hugging Face repo ID.")
    p_chat.add_argument("--max-tokens", "-m", type=int, default=512, help="Max tokens per turn.")
    p_chat.add_argument("--temp", type=float, default=0.6, help="Sampling temperature (default: 0.6).")
    p_chat.add_argument("--system", type=str, default=None, help="Optional system prompt.")
    p_chat.add_argument("--prefill-step-size", type=int, default=512, help="Prefill chunk size (default: 512).")
    _add_common_hkv_args(p_chat)

    # hkv serve
    p_serve = sub.add_parser("serve", help="Launch OpenAI-compatible mlx_lm.server with HorizonKV bolted on.")
    p_serve.add_argument("model", type=str, help="Local path or Hugging Face repo ID.")
    p_serve.add_argument("--host", type=str, default="127.0.0.1", help="Bind host (default: 127.0.0.1).")
    p_serve.add_argument("--port", type=int, default=8080, help="Bind port (default: 8080).")
    _add_common_hkv_args(p_serve)

    # hkv wrap
    p_wrap = sub.add_parser("wrap", help="Run any command with HorizonKV sitehook bolted on automatically.")
    _add_common_hkv_args(p_wrap)
    p_wrap.add_argument("--quiet", action="store_true", help="Suppress HorizonKV stderr bolt-on banner.")
    p_wrap.add_argument("wrapped_cmd", nargs=argparse.REMAINDER, help="Command to run (prefix with `--`).")

    # hkv tf
    p_tf = sub.add_parser("tf", help="Launch TensorFold (`mlx_tf` or `qwen4`) with `--horizon-kv` injected.")
    p_tf.add_argument("--bin", type=str, default="mlx_tf", help="TensorFold binary name or path (default: mlx_tf).")
    p_tf.add_argument("--nvme-dir", type=str, default=None, help="NVMe directory passed to `--horizon-kv`.")

    # hkv info
    sub.add_parser("info", help="Show HorizonKV version, MLX/Metal status, and supported engine adapters.")

    return parser


def _require_mlx(command: str) -> bool:
    """Print a clear, actionable message when an MLX-only subcommand runs without mlx.

    On Windows (and any non-Apple-Silicon box) `mlx` is unavailable by design;
    a bare ``ModuleNotFoundError: No module named 'mlx'`` leaves users guessing.
    Point them at the platform they *can* use instead. Returns True when mlx is
    importable, False otherwise.
    """
    try:
        import mlx  # noqa: F401
        import mlx_lm  # noqa: F401
        return True
    except ImportError:
        print(
            f"Error: `hkv {command}` requires the Apple Silicon MLX backend (`mlx` + `mlx-lm`), "
            "which is not available on this platform.\n"
            "  - On Windows / Linux x86_64, use the PyTorch/CUDA MLA path instead "
            "(see WINDOWS.md and the `vllm_connector` / `bench_cuda_mla.py` entries in the README).\n"
            "  - `hkv info` shows which engine adapters are available here.",
            file=sys.stderr,
        )
        return False


def main(argv: Optional[Sequence[str]] = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    parser = build_parser()

    # For `wrap`, split cleanly at `--` so child flags like `--nvme-dir` or `--model` are never stolen
    if raw_argv and raw_argv[0] == "wrap" and "--" in raw_argv:
        sep = raw_argv.index("--")
        args = parser.parse_args(raw_argv[:sep])
        return _cmd_wrap(args, raw_argv[sep + 1 :])

    # For `serve` and `tf`, allow arbitrary pass-through arguments to the downstream server/binary
    if raw_argv and raw_argv[0] in ("serve", "tf"):
        args, extra = parser.parse_known_args(raw_argv)
        if args.command == "serve":
            return _cmd_serve(args, extra)
        return _cmd_tf(args, extra)

    args = parser.parse_args(raw_argv)
    if args.command == "info":
        print(format_info())
        return 0
    if args.command == "run":
        if not _require_mlx("run"):
            return 1
        return _cmd_run(args)
    if args.command == "chat":
        if not _require_mlx("chat"):
            return 1
        return _cmd_chat(args)
    if args.command == "wrap":
        return _cmd_wrap(args, args.wrapped_cmd)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
