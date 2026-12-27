"""Zero-code HorizonKV bolt-on hook activated when `HKV_BOLT_ON=1` is set in the environment.

When `PYTHONPATH` is prepended with this directory (e.g. via `hkv wrap` or `hkv serve`) and
`HKV_BOLT_ON=1` is set, Python loads this `sitecustomize` automatically at interpreter startup
and installs a lightweight lazy `sys.meta_path` import hook (zero eager `mlx` / `mlx_lm`
imports at startup!). ONLY when the user script actually imports `mlx_lm` does it:
  1. Register `qwen4_moe` / `qwen4_moe_text` -> `qwen4_exp` in `mlx_lm.models.MODEL_REMAPPING`.
  2. Monkey-patch `mlx_lm.load` and `mlx_lm.utils.load` (and `sharded_load` if present) so
     ANY unmodified `mlx_lm` CLI, `mlx_lm.server`, or user Python script automatically bolts on
     `horizonkv.attach(model)` with zero code changes.

Environment variables:
  HKV_BOLT_ON          Set to `1` / `true` / `yes` to enable (inactive otherwise).
  HKV_NVME_DIR         Directory for O(T) NVMe Direct-I/O L4 cold archives (macOS F_NOCACHE / Linux POSIX_FADV_DONTNEED).
  HKV_HOT_WINDOW       L1_hot GPU window size (default: 512).
  HKV_L2_SLOTS         Per-group int8 L2 episodic slots for GQA models (default: 256).
  HKV_L4_FRAC          Fraction of GQA KV groups enabled for L4 cold paging (default: 0.50).
  HKV_REFRESH_INTERVAL Decode working-set refresh cadence (default: 16).
  HKV_HEAD_PROFILES    Optional path to tomography head_profiles.json for GQA compilation.
  HKV_ENCRYPT_L4       Set to `1` / `true` to enable AES-256-GCM AEAD encryption + crypto-shredding on NVMe L4.
  HKV_L4_KEY_ENV       Name of env var containing a 256-bit hex/base64 L4 master key (implies HKV_ENCRYPT_L4=1).
  HKV_QUIET            Set to `1` to suppress stderr bolt-on banner.
"""

from __future__ import annotations

import functools
import importlib.abc
import importlib.util
import os
import sys
from pathlib import Path
from typing import Any

_TARGET_MODULES = frozenset(("mlx_lm", "mlx_lm.utils", "mlx_lm.models"))


def _chain_original_sitecustomize() -> None:
    """Execute any downstream sitecustomize.py (e.g. Homebrew's on macOS) before our hook."""
    this_dir = os.path.realpath(os.path.dirname(__file__))
    for entry in list(sys.path):
        if not entry:
            continue
        try:
            if os.path.realpath(entry) == this_dir:
                continue
        except Exception:
            continue
        candidate = os.path.join(entry, "sitecustomize.py")
        if os.path.isfile(candidate):
            try:
                spec = importlib.util.spec_from_file_location("_horizonkv_chained_sitecustomize", candidate)
                if spec is not None and spec.loader is not None:
                    mod = importlib.util.module_from_spec(spec)
                    spec.loader.exec_module(mod)
            except Exception:
                pass
            break


def _env_flag(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in ("1", "true", "yes", "on")


def _parse_attach_kwargs() -> dict[str, Any]:
    nvme_raw = os.environ.get("HKV_NVME_DIR", "").strip()
    hp_raw = os.environ.get("HKV_HEAD_PROFILES", "").strip()
    enc_l4 = _env_flag("HKV_ENCRYPT_L4")
    key_env_name = os.environ.get("HKV_L4_KEY_ENV", "").strip()
    enc_key = None
    if key_env_name:
        from horizonkv.crypto import key_from_env

        enc_key = key_from_env(key_env_name)
        # Scrub raw key from process environment once loaded so child subprocesses never inherit it
        os.environ.pop(key_env_name, None)
        enc_l4 = True
    return {
        "nvme_dir": Path(nvme_raw) if nvme_raw else None,
        "hot_window": int(os.environ.get("HKV_HOT_WINDOW", "512")),
        "l2_slots": int(os.environ.get("HKV_L2_SLOTS", "256")),
        "l4_frac": float(os.environ.get("HKV_L4_FRAC", "0.50")),
        "refresh_interval": int(os.environ.get("HKV_REFRESH_INTERVAL", "16")),
        "head_profiles": Path(hp_raw) if hp_raw else None,
        "encrypt_l4": enc_l4,
        "encryption_key": enc_key,
    }


def _wrap_load_fn(orig_fn: Any) -> Any:
    if getattr(orig_fn, "_horizonkv_wrapped", False):
        return orig_fn

    @functools.wraps(orig_fn)
    def _hkv_load(*args: Any, **kwargs: Any) -> Any:
        result = orig_fn(*args, **kwargs)
        quiet = _env_flag("HKV_QUIET")
        enc_requested = _env_flag("HKV_ENCRYPT_L4") or bool(os.environ.get("HKV_L4_KEY_ENV", "").strip())
        try:
            # Validate env/key first: attach imports mlx, and a missing-mlx
            # ImportError must not mask the fail-closed key error below.
            attach_kwargs = _parse_attach_kwargs()
            from horizonkv.attach import attach
            if isinstance(result, tuple) and len(result) >= 1:
                model = result[0]
                if not hasattr(model, "_horizonkv_info"):
                    attach(model, **attach_kwargs)
                    if not quiet:
                        info = getattr(model, "_horizonkv_info", {})
                        fam = info.get("family", "?")
                        n_l = info.get("patched_layers", "?")
                        nvme = info.get("nvme_dir") or "RAM"
                        print(
                            f"[HorizonKV] Bolted on ({fam}, {n_l} layers, L4={nvme})",
                            file=sys.stderr,
                        )
            else:
                if not hasattr(result, "_horizonkv_info"):
                    attach(result, **attach_kwargs)
        except Exception as exc:
            if enc_requested:
                print(
                    f"[HorizonKV] FATAL: L4 encryption requested but auto-attach failed ({exc}); refusing fail-open.",
                    file=sys.stderr,
                )
                raise
            if not quiet:
                print(f"[HorizonKV] Warning: skipped auto-attach ({exc})", file=sys.stderr)
        return result

    _hkv_load._horizonkv_wrapped = True
    return _hkv_load


def _patch_loaded_module(fullname: str, module: Any) -> None:
    """Apply HorizonKV patches right after a target `mlx_lm` module finishes executing."""
    if fullname == "mlx_lm.models":
        try:
            remapping = getattr(module, "MODEL_REMAPPING", None)
            if isinstance(remapping, dict):
                remapping.setdefault("qwen4_moe", "qwen4_exp")
                remapping.setdefault("qwen4_moe_text", "qwen4_exp")
        except Exception:
            pass
        return

    if fullname == "mlx_lm.utils":
        if hasattr(module, "load"):
            module.load = _wrap_load_fn(module.load)
        if hasattr(module, "sharded_load"):
            module.sharded_load = _wrap_load_fn(module.sharded_load)
        top = sys.modules.get("mlx_lm")
        if top is not None and hasattr(module, "load"):
            top.load = module.load
        return

    if fullname == "mlx_lm":
        utils_mod = sys.modules.get("mlx_lm.utils")
        if utils_mod is not None and hasattr(utils_mod, "load"):
            utils_mod.load = _wrap_load_fn(utils_mod.load)
            module.load = utils_mod.load
            if hasattr(utils_mod, "sharded_load"):
                utils_mod.sharded_load = _wrap_load_fn(utils_mod.sharded_load)
        elif hasattr(module, "load"):
            module.load = _wrap_load_fn(module.load)
        models_mod = sys.modules.get("mlx_lm.models")
        if models_mod is not None:
            _patch_loaded_module("mlx_lm.models", models_mod)


class _HorizonKVPostExecLoader(importlib.abc.Loader):
    """Wraps an existing loader to patch `mlx_lm` right after `exec_module`."""

    def __init__(self, orig_loader: Any, fullname: str):
        self._orig_loader = orig_loader
        self._fullname = fullname

    def create_module(self, spec: Any) -> Any:
        create_fn = getattr(self._orig_loader, "create_module", None)
        if callable(create_fn):
            return create_fn(spec)
        return None

    def exec_module(self, module: Any) -> None:
        self._orig_loader.exec_module(module)
        _patch_loaded_module(self._fullname, module)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._orig_loader, name)


class _HorizonKVMLXImportHook(importlib.abc.MetaPathFinder):
    """Lightweight lazy `sys.meta_path` hook that patches `mlx_lm` ONLY if imported."""

    _is_horizonkv_import_hook = True

    def __init__(self) -> None:
        self._in_progress: set[str] = set()

    def find_spec(self, fullname: str, path: Any = None, target: Any = None) -> Any:
        if fullname not in _TARGET_MODULES or fullname in self._in_progress:
            return None
        self._in_progress.add(fullname)
        try:
            for finder in list(sys.meta_path):
                if finder is self or getattr(finder, "_is_horizonkv_import_hook", False):
                    continue
                find_spec_fn = getattr(finder, "find_spec", None)
                if not callable(find_spec_fn):
                    continue
                spec = find_spec_fn(fullname, path, target)
                if spec is not None and spec.loader is not None and hasattr(spec.loader, "exec_module"):
                    spec.loader = _HorizonKVPostExecLoader(spec.loader, fullname)
                    return spec
            return None
        finally:
            self._in_progress.discard(fullname)


def _install_horizonkv_hook() -> bool:
    if not _env_flag("HKV_BOLT_ON"):
        return False

    # Patch any already-loaded mlx_lm modules without eagerly importing anything new
    for name in ("mlx_lm.models", "mlx_lm.utils", "mlx_lm"):
        mod = sys.modules.get(name)
        if mod is not None:
            _patch_loaded_module(name, mod)

    # Install lazy sys.meta_path finder idempotently (zero eager mlx/mlx_lm imports!)
    if not any(getattr(f, "_is_horizonkv_import_hook", False) for f in sys.meta_path):
        sys.meta_path.insert(0, _HorizonKVMLXImportHook())

    return True


_chain_original_sitecustomize()
_install_horizonkv_hook()
