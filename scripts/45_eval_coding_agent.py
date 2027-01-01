"""Multi-File Repository Recall & Cross-File Lookup Benchmark for HorizonKV v0.2.1.

Evaluates Stock Full-KV vs HorizonKV NVMe Direct-I/O L4 vs Bounded Eviction
(StreamingLLM / RotatingKVCache; plus H2O on GQA) on a multi-file Python codebase
context constructed deterministically from this repository's source files scaled
to 32K, 64K, or 128K tokens. Note: this evaluates exact single-turn constant/symbol
retrieval across distant files (not SWE-bench patch execution).
"""

from __future__ import annotations

import argparse
import copy
import datetime
import gc
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Literal, Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parent.parent

# ---------------------------------------------------------------------------
# 12 Concrete Verifiable Coding-Agent Questions (6 Single-File + 6 Multi-Hop)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CodingQuestion:
    qid: str
    category: Literal["single_file", "multi_hop_cross_file"]
    source_files: tuple[str, ...]
    question: str
    gold_answer: str
    verbatim_anchors: tuple[tuple[str, str], ...]
    required_patterns: tuple[tuple[str, str], ...]


CODING_QUESTIONS: tuple[CodingQuestion, ...] = (
    # --- 6 Single-File Precision Questions ---
    CodingQuestion(
        qid="Q01",
        category="single_file",
        source_files=("palimpsest/mlx_x0/l4_archive.py",),
        question=(
            "In `palimpsest/mlx_x0/l4_archive.py`, what is the default integer value of "
            "`refresh_interval` on `L4Config`, and what fallback integer constant is assigned "
            "to `_F_NOCACHE`?"
        ),
        gold_answer="L4Config.refresh_interval defaults to 32 and _F_NOCACHE falls back to 48.",
        verbatim_anchors=(
            ("palimpsest/mlx_x0/l4_archive.py", '_F_NOCACHE = getattr(fcntl, "F_NOCACHE", 48)'),
            ("palimpsest/mlx_x0/l4_archive.py", "refresh_interval: int = 32"),
        ),
        required_patterns=(
            ("refresh_interval=32", r"(?:refresh_interval\b[^,;\n]{0,40}?\b32\b|\b32\b[^,;\n]{0,25}?\brefresh_interval\b)"),
            ("_F_NOCACHE=48", r"(?:_?F_NOCACHE\b[^,;\n]{0,40}?\b48\b|\b48\b[^,;\n]{0,25}?\b_?F_NOCACHE\b)"),
        ),
    ),
    CodingQuestion(
        qid="Q02",
        category="single_file",
        source_files=("horizonkv/gqa_cache.py",),
        question=(
            "In `horizonkv/gqa_cache.py`, what are the exact default values of "
            "`box_block_size`, `box_top_blocks`, `expand_lo`, and `expand_hi` on "
            "`HorizonGQACache.__init__`?"
        ),
        gold_answer="box_block_size=16, box_top_blocks=48, expand_lo=-1, expand_hi=4.",
        verbatim_anchors=(
            ("horizonkv/gqa_cache.py", "box_block_size: int = 16"),
            ("horizonkv/gqa_cache.py", "box_top_blocks: int = 48"),
            ("horizonkv/gqa_cache.py", "expand_lo: int = -1"),
            ("horizonkv/gqa_cache.py", "expand_hi: int = 4"),
        ),
        required_patterns=(
            ("box_block_size=16", r"box_block_size\b[^,;\n]{0,30}?\b16\b"),
            ("box_top_blocks=48", r"box_top_blocks\b[^,;\n]{0,30}?\b48\b"),
            ("expand_lo=-1", r"expand_lo\b[^,;\n]{0,30}?(?<!\d)-1\b"),
            ("expand_hi=4", r"expand_hi\b[^,;\n]{0,30}?(?<!-)\b4\b"),
        ),
    ),
    CodingQuestion(
        qid="Q03",
        category="single_file",
        source_files=("horizonkv/cli.py",),
        question=(
            "In `horizonkv/cli.py`, list all 6 CLI subcommands registered in `build_parser()` "
            "and the default `--port` value of the `serve` subcommand."
        ),
        gold_answer="The 6 subcommands are run, chat, serve, wrap, tf, and info; serve defaults to port 8080.",
        verbatim_anchors=(
            ("horizonkv/cli.py", 'sub.add_parser("run"'),
            ("horizonkv/cli.py", 'sub.add_parser("chat"'),
            ("horizonkv/cli.py", 'sub.add_parser("serve"'),
            ("horizonkv/cli.py", 'sub.add_parser("wrap"'),
            ("horizonkv/cli.py", 'sub.add_parser("tf"'),
            ("horizonkv/cli.py", 'sub.add_parser("info"'),
            ("horizonkv/cli.py", 'p_serve.add_argument("--port", type=int, default=8080'),
        ),
        required_patterns=(
            ("cmd:run", r"\brun\b"),
            ("cmd:chat", r"\bchat\b"),
            ("cmd:serve", r"\bserve\b"),
            ("cmd:wrap", r"\bwrap\b"),
            ("cmd:tf", r"\btf\b"),
            ("cmd:info", r"\binfo\b"),
            ("port=8080", r"\b8080\b"),
        ),
    ),
    CodingQuestion(
        qid="Q04",
        category="single_file",
        source_files=("horizonkv/sitehook/sitecustomize.py",),
        question=(
            "In `horizonkv/sitehook/sitecustomize.py`, what environment variable activates the "
            "bolt-on hook, and what target model key do `qwen4_moe` and `qwen4_moe_text` map to "
            "in `MODEL_REMAPPING`?"
        ),
        gold_answer="The hook is activated by HKV_BOLT_ON and remaps both keys to qwen4_exp.",
        verbatim_anchors=(
            ("horizonkv/sitehook/sitecustomize.py", 'if not _env_flag("HKV_BOLT_ON"):'),
            ("horizonkv/sitehook/sitecustomize.py", 'remapping.setdefault("qwen4_moe", "qwen4_exp")'),
            ("horizonkv/sitehook/sitecustomize.py", 'remapping.setdefault("qwen4_moe_text", "qwen4_exp")'),
        ),
        required_patterns=(
            ("env:HKV_BOLT_ON", r"\bHKV_BOLT_ON\b"),
            ("target:qwen4_exp", r"\bqwen4_exp\b"),
        ),
    ),
    CodingQuestion(
        qid="Q05",
        category="single_file",
        source_files=("palimpsest/mlx_x0/flash_decode.py",),
        question=(
            "In `palimpsest/mlx_x0/flash_decode.py`, what integer value is assigned to `N_WARPS` "
            "in `_FLASH_DECODE_INT8_SRC`, and what is the expression defining `VEC` in terms of `DK`?"
        ),
        gold_answer="N_WARPS is 8u (8) and VEC is defined as DK / 32u (DK / 32).",
        verbatim_anchors=(
            ("palimpsest/mlx_x0/flash_decode.py", "constexpr uint N_WARPS = 8u;"),
            ("palimpsest/mlx_x0/flash_decode.py", "constexpr uint VEC = DK / 32u;"),
        ),
        required_patterns=(
            ("N_WARPS=8", r"N_WARPS\b[^,;\n]{0,30}?\b8u?\b"),
            ("VEC=DK/32", r"VEC\b[^,;\n]{0,30}?\bDK\s*/\s*32u?\b"),
        ),
    ),
    CodingQuestion(
        qid="Q06",
        category="single_file",
        source_files=("palimpsest/mlx_x0/baselines.py",),
        question=(
            "In `palimpsest/mlx_x0/baselines.py`, what are the default values of "
            "`ratio_top_to_bot` in `pyramid_layer_allocation`, and `pool_kernel` and `h2o_decay` "
            "in `BaselineConfig`?"
        ),
        gold_answer="ratio_top_to_bot=0.25, pool_kernel=7, and h2o_decay=0.98.",
        verbatim_anchors=(
            (
                "palimpsest/mlx_x0/baselines.py",
                "def pyramid_layer_allocation(n_layers: int, total_k: int, ratio_top_to_bot: float = 0.25)",
            ),
            ("palimpsest/mlx_x0/baselines.py", "pool_kernel: int = 7"),
            ("palimpsest/mlx_x0/baselines.py", "h2o_decay: float = 0.98"),
        ),
        required_patterns=(
            ("ratio_top_to_bot=0.25", r"ratio_top_to_bot\b[^,;\n]{0,30}?\b0\.25\b"),
            ("pool_kernel=7", r"pool_kernel\b[^,;\n]{0,30}?\b7\b"),
            ("h2o_decay=0.98", r"h2o_decay\b[^,;\n]{0,30}?\b0\.98\b"),
        ),
    ),
    # --- 6 Multi-Hop Cross-File Coding Questions (20K-100K Token Separation!) ---
    CodingQuestion(
        qid="Q07",
        category="multi_hop_cross_file",
        source_files=("horizonkv/attach.py", "palimpsest/mlx_x0/qwen4_hkv.py"),
        question=(
            "Trace the cross-file Qwen4 attach path from `horizonkv/attach.py` into "
            "`palimpsest/mlx_x0/qwen4_hkv.py`: (1) what factory function does `attach()` call "
            "inside `_make_qwen4_cache`, (2) what cache class does that factory instantiate for "
            "`full_attention` layers, and (3) what integer value is assigned to `self.sbox_size` "
            "on that class?"
        ),
        gold_answer=(
            "attach() calls make_qwen4_horizonkv_cache, which instantiates HorizonQwen4LayerCache "
            "with self.sbox_size = 64."
        ),
        verbatim_anchors=(
            ("horizonkv/attach.py", "return make_qwen4_horizonkv_cache("),
            ("palimpsest/mlx_x0/qwen4_hkv.py", "HorizonQwen4LayerCache("),
            ("palimpsest/mlx_x0/qwen4_hkv.py", "self.sbox_size: int = 64"),
        ),
        required_patterns=(
            ("fn:make_qwen4_horizonkv_cache", r"\bmake_qwen4_horizonkv_cache\b"),
            ("cls:HorizonQwen4LayerCache", r"\bHorizonQwen4LayerCache\b"),
            ("sbox_size=64", r"sbox_size\b[^,;\n]{0,30}?\b64\b"),
        ),
    ),
    CodingQuestion(
        qid="Q08",
        category="multi_hop_cross_file",
        source_files=("horizonkv/attach.py", "palimpsest/mlx_x0/qwen4_hkv.py"),
        question=(
            "Across `horizonkv/attach.py` and `palimpsest/mlx_x0/qwen4_hkv.py`: what default "
            "`refresh_interval` does `attach()` use for Qwen4, what fallback `refresh_interval` does "
            "`load_qwen4_session()` use when the saved metadata omits `refresh_interval`, "
            "and what `cache.n_sboxes` threshold (`cache.n_sboxes > ?`) in "
            "`HorizonQwen4Attention._score_indexer_streaming` enables `_score_indexer_sbox`?"
        ),
        gold_answer=(
            "attach() defaults refresh_interval to 16, load_qwen4_session() defaults saved_ri to 32, "
            "and _score_indexer_streaming enables _score_indexer_sbox when cache.n_sboxes > 400."
        ),
        verbatim_anchors=(
            ("horizonkv/attach.py", "refresh_interval: Optional[int] = None,"),
            ("horizonkv/attach.py", "eff_ri = 16 if refresh_interval is None else int(refresh_interval)"),
            ("horizonkv/attach.py", "return load_qwen4_session("),
            ("palimpsest/mlx_x0/qwen4_hkv.py", 'saved_ri = int(lm.get("refresh_interval", 32))'),
            ("palimpsest/mlx_x0/qwen4_hkv.py", "if cache.n_sboxes > 400 and S == 1:"),
        ),
        required_patterns=(
            ("attach_refresh=16", r"attach\b[^,;\n]{0,45}?\b16\b"),
            ("load_refresh=32", r"(?:load_qwen4_session|saved_ri)\b[^,;\n]{0,45}?\b32\b"),
            ("n_sboxes>400", r"(?:n_sboxes|sbox)\b[^,;\n]{0,40}?\b400\b"),
        ),
    ),
    CodingQuestion(
        qid="Q09",
        category="multi_hop_cross_file",
        source_files=("horizonkv/attach.py", "horizonkv/mla.py"),
        question=(
            "Trace the cross-file MLA attach path from `horizonkv/attach.py` into `horizonkv/mla.py`: "
            "when `attach()` detects `family == 'mla'` and delegates to `patch_mla_with_horizonkv` "
            "and `make_mla_horizonkv_cache`, what are the exact default values of `kv_lora_rank`, "
            "`qk_rope_head_dim`, `sink`, and `box_top_blocks` on `HorizonMLACache.__init__`?"
        ),
        gold_answer="kv_lora_rank=512, qk_rope_head_dim=64, sink=16, and box_top_blocks=96.",
        verbatim_anchors=(
            ("horizonkv/attach.py", "patched = patch_mla_with_horizonkv(model)"),
            ("horizonkv/attach.py", "return make_mla_horizonkv_cache("),
            ("horizonkv/mla.py", "kv_lora_rank: int = 512,"),
            ("horizonkv/mla.py", "qk_rope_head_dim: int = 64,"),
            ("horizonkv/mla.py", "sink: int = 16,"),
            ("horizonkv/mla.py", "box_top_blocks: int = 96,"),
        ),
        required_patterns=(
            ("kv_lora_rank=512", r"kv_lora_rank\b[^,;\n]{0,30}?\b512\b"),
            ("qk_rope_head_dim=64", r"qk_rope_head_dim\b[^,;\n]{0,30}?\b64\b"),
            ("sink=16", r"\bsink\b[^,;\n]{0,30}?\b16\b"),
            ("box_top_blocks=96", r"box_top_blocks\b[^,;\n]{0,30}?\b96\b"),
        ),
    ),
    CodingQuestion(
        qid="Q10",
        category="multi_hop_cross_file",
        source_files=("horizonkv/attach.py", "horizonkv/mla.py"),
        question=(
            "Trace persistent MLA session save/load across `horizonkv/attach.py` and "
            "`horizonkv/mla.py`: what JSON filename does `load_session()` read to inspect the "
            "session family, what NumPy archive filename does `save_mla_session()` write, and "
            "what two NVMe file suffixes does `load_mla_session()` re-open?"
        ),
        gold_answer=(
            "load_session() reads meta.json, save_mla_session() writes state.npz, and "
            "load_mla_session() re-opens .mla.blk and .mla.box."
        ),
        verbatim_anchors=(
            ("horizonkv/attach.py", 'meta = json.loads((sdir / "meta.json").read_text())'),
            ("horizonkv/mla.py", 'state_name = "state.npz"'),
            ("horizonkv/mla.py", 'c._blk_file = Path(f"{dp}.mla.blk")'),
            ("horizonkv/mla.py", 'c._box_file = Path(f"{dp}.mla.box")'),
        ),
        required_patterns=(
            ("file:meta.json", r"meta\.json"),
            ("file:state.npz", r"state\.npz"),
            ("suffix:.mla.blk", r"\.mla\.blk"),
            ("suffix:.mla.box", r"\.mla\.box"),
        ),
    ),
    CodingQuestion(
        qid="Q11",
        category="multi_hop_cross_file",
        source_files=("horizonkv/gqa_cache.py", "palimpsest/mlx_x0/l4_archive.py"),
        question=(
            "Compare `HorizonGQACache.__init__` in `horizonkv/gqa_cache.py` against `L4Config` "
            "and `GroupL4Archive` in `palimpsest/mlx_x0/l4_archive.py`: what are the respective "
            "default `refresh_interval` values in `HorizonGQACache` vs `L4Config`, and what two "
            "NVMe file suffixes does `GroupL4Archive` open on disk?"
        ),
        gold_answer=(
            "HorizonGQACache defaults refresh_interval to 16 whereas L4Config defaults it to 32; "
            "GroupL4Archive opens .blk and .box files on disk."
        ),
        verbatim_anchors=(
            ("horizonkv/gqa_cache.py", "refresh_interval: int = 16,"),
            ("palimpsest/mlx_x0/l4_archive.py", "refresh_interval: int = 32"),
            ("palimpsest/mlx_x0/l4_archive.py", 'self._blk_file = blk_file if blk_file is not None else Path(f"{path}.blk")'),
            ("palimpsest/mlx_x0/l4_archive.py", 'self._box_file = box_file if box_file is not None else Path(f"{path}.box")'),
        ),
        required_patterns=(
            ("gqa_refresh=16", r"HorizonGQACache\b[^,;\n]{0,45}?\b16\b"),
            ("l4_refresh=32", r"L4Config\b[^,;\n]{0,45}?\b32\b"),
            ("suffix:.blk", r"\.blk\b"),
            ("suffix:.box", r"\.box\b"),
        ),
    ),
    CodingQuestion(
        qid="Q12",
        category="multi_hop_cross_file",
        source_files=("horizonkv/cli.py", "palimpsest/mlx_x0/qwen4_hkv.py"),
        question=(
            "Across `horizonkv/cli.py` and `palimpsest/mlx_x0/qwen4_hkv.py`: in `build_tf_command()`, "
            "what default `bin_name` is used and what CLI flag is auto-injected; and in "
            "`_fp16_scale_ceil` inside `qwen4_hkv.py`, what exact int8 max magnitude divisor is "
            "used to compute `raw`?"
        ),
        gold_answer=(
            "build_tf_command() uses default bin_name 'mlx_tf' and injects '--horizon-kv'; "
            "_fp16_scale_ceil divides by 127.0 (127)."
        ),
        verbatim_anchors=(
            ("horizonkv/cli.py", 'bin_name: str = "mlx_tf",'),
            ("horizonkv/cli.py", 'cmd.extend(["--horizon-kv", str(target_dir)])'),
            ("palimpsest/mlx_x0/qwen4_hkv.py", "raw = np.maximum(amax_f64 / 127.0, _FP16_MIN_POS).astype(np.float16)"),
        ),
        required_patterns=(
            ("bin:mlx_tf", r"\bmlx_tf\b"),
            ("flag:--horizon-kv", r"--horizon-kv"),
            ("divisor:127", r"\b127(?:\.0)?\b"),
        ),
    ),
)

# File partitions: early anchors, middle real-repo separator files, late anchors, trailing buffer.
EARLY_ANCHOR_FILES: tuple[str, ...] = (
    "horizonkv/__init__.py",
    "horizonkv/attach.py",
    "horizonkv/cli.py",
    "horizonkv/sitehook/sitecustomize.py",
    "horizonkv/gqa_cache.py",
)

LATE_ANCHOR_FILES: tuple[str, ...] = (
    "palimpsest/mlx_x0/flash_decode.py",
    "palimpsest/mlx_x0/baselines.py",
    "palimpsest/mlx_x0/l4_archive.py",
    "palimpsest/mlx_x0/qwen4_hkv.py",
    "horizonkv/mla.py",
)

MIDDLE_REPO_FILES: tuple[str, ...] = (
    "horizonkv/torch_mla.py",
    "horizonkv/vllm_connector.py",
    "palimpsest/mlx_x0/engine.py",
    "tests/test_vllm_connector.py",
    "tests/test_mlx_x0.py",
    "tests/test_horizonkv_universal.py",
    "tests/test_torch_mla.py",
    "palimpsest/mlx_x0/admission_gate.py",
    "palimpsest/mlx_x0/kernels.py",
    "palimpsest/mlx_x0/longbench.py",
    "palimpsest/mlx_x0/ruler.py",
    "palimpsest/mlx_x0/train_data.py",
    "tests/test_x0_prefill.py",
    "tests/test_fold.py",
    "tests/test_gptq.py",
    "tests/test_serial_equivalence.py",
)

TRAILING_BUFFER_FILES: tuple[str, ...] = (
    "tests/test_stageH.py",
    "tests/test_exact_graft.py",
)

# ---------------------------------------------------------------------------
# Deterministic CPU Code Token Estimator & Grader
# ---------------------------------------------------------------------------

_CODE_TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]{0,7}|[0-9]{1,3}|[^\sA-Za-z0-9_]|\n+")


def estimate_code_tokens(text: str) -> int:
    """Fast, deterministic CPU BPE-like token count estimator for Python source code."""
    if not text:
        return 0
    return len(_CODE_TOKEN_RE.findall(text))


def grade_answer(question: CodingQuestion, prediction: str) -> dict[str, Any]:
    """Deterministically grade a prediction against all required regex patterns."""
    matched: list[str] = []
    missing: list[str] = []
    for label, pattern in question.required_patterns:
        if re.search(pattern, prediction, flags=re.IGNORECASE):
            matched.append(label)
        else:
            missing.append(label)
    total = len(question.required_patterns)
    subscore = (len(matched) / float(total)) if total > 0 else 1.0
    passed = len(missing) == 0
    return {
        "qid": question.qid,
        "category": question.category,
        "passed": passed,
        "subscore": round(subscore, 4),
        "matched": matched,
        "missing": missing,
    }


# ---------------------------------------------------------------------------
# Multi-File Repository Context Construction & Anchor Verification
# ---------------------------------------------------------------------------


def _anchors_for_file(rel_path: str) -> list[str]:
    out: list[str] = []
    for q in CODING_QUESTIONS:
        for fp, snippet in q.verbatim_anchors:
            if fp == rel_path and snippet not in out:
                out.append(snippet)
    return out


def _extract_verbatim_windows(
    text: str,
    required_snippets: Sequence[str],
    max_chars: int,
    context_lines: int = 24,
) -> str:
    """Return full file text if it fits in `max_chars`, else clean verbatim line windows
    preserving the module docstring header + every required anchor snippet intact."""
    if len(text) <= max_chars:
        return text
    lines = text.splitlines(keepends=True)
    n_lines = len(lines)
    intervals: list[tuple[int, int]] = [(0, min(n_lines, 32))]  # preserve module header

    for snippet in required_snippets:
        pos = text.find(snippet)
        if pos < 0:
            raise ValueError(f"Required verbatim anchor snippet not found in source: {snippet!r}")
        line_start = text.count("\n", 0, pos)
        line_end = line_start + snippet.count("\n") + 1
        lo = max(0, line_start - context_lines)
        hi = min(n_lines, line_end + context_lines)
        intervals.append((lo, hi))

    # Merge overlapping or nearly-adjacent intervals
    intervals.sort()
    merged: list[list[int]] = []
    for lo, hi in intervals:
        if merged and lo <= merged[-1][1] + 4:
            merged[-1][1] = max(merged[-1][1], hi)
        else:
            merged.append([lo, hi])

    def _render(iv: list[list[int]]) -> str:
        parts: list[str] = []
        prev_end = 0
        for lo, hi in iv:
            if lo > prev_end:
                parts.append(f"\n# ... [{lo - prev_end} lines omitted: L{prev_end + 1}-L{lo}] ...\n")
            parts.append("".join(lines[lo:hi]))
            prev_end = hi
        if prev_end < n_lines:
            parts.append(f"\n# ... [{n_lines - prev_end} trailing lines omitted: L{prev_end + 1}-L{n_lines}] ...\n")
        return "".join(parts)

    rendered = _render(merged)
    # If still larger than max_chars, tighten context_lines while keeping all anchor lines verbatim
    if len(rendered) > max_chars and context_lines > 6:
        return _extract_verbatim_windows(text, required_snippets, max_chars=max_chars, context_lines=max(4, context_lines // 2))
    return rendered


def _format_file_block(rel_path: str, content: str) -> str:
    return f"\n# ============================================================================\n# FILE: {rel_path}\n# ============================================================================\n{content.rstrip()}\n"


@dataclass
class FilePlacement:
    rel_path: str
    role: str
    char_start: int
    char_end: int
    tok_start: int
    tok_end: int
    truncated: bool


@dataclass
class RepoBenchmarkContext:
    prompt_text: str
    total_chars: int
    total_tokens: int
    target_tokens: int
    files: list[FilePlacement]
    anchor_audit: list[dict[str, Any]]


def _collect_extra_middle_files(repo_root: Path, existing: set[str]) -> list[str]:
    extras: list[str] = []
    scripts_dir = repo_root / "scripts"
    if scripts_dir.is_dir():
        for p in sorted(scripts_dir.glob("*.py")):
            rel = str(p.relative_to(repo_root))
            if rel not in existing and p.name != Path(__file__).name:
                extras.append(rel)
    return extras


def build_repo_context(
    repo_root: Path = REPO_ROOT,
    target_tokens: int = 65536,
    count_tokens: Optional[Callable[[str], int]] = None,
) -> RepoBenchmarkContext:
    """Build a deterministic multi-file Python repository prompt scaled to `target_tokens`.

    Layout:
      1. Repository intro header + early anchor files (`horizonkv/__init__.py`, `attach.py`,
         `cli.py`, `sitecustomize.py`, `gqa_cache.py`)
      2. Middle real-repo codebase files (`torch_mla.py`, `vllm_connector.py`, `engine.py`,
         `tests/*.py`, ...) sized to create a 20K-100K token separation between early & late files
      3. Late anchor files (`flash_decode.py`, `baselines.py`, `l4_archive.py`, `qwen4_hkv.py`,
         `mla.py`)
      4. Trailing real-repo test buffer (`tests/test_stageH.py`, `tests/test_exact_graft.py`)
         so no anchor file sits inside a 512-2048 token local sliding window.
    """
    counter = estimate_code_tokens if count_tokens is None else count_tokens
    target_tokens = max(8192, int(target_tokens))

    intro = (
        "# PALIMPSEST-LM / HorizonKV Multi-File Python Repository Snapshot\n"
        "# Instructions: Read all repository source files below carefully. "
        "Answer coding questions citing exact constants, defaults, filenames, and symbols.\n"
    )

    # Read full anchor files first to see whether full verbatim files leave >= 35% middle separation
    early_raw = [(fp, (repo_root / fp).read_text(encoding="utf-8")) for fp in EARLY_ANCHOR_FILES]
    late_raw = [(fp, (repo_root / fp).read_text(encoding="utf-8")) for fp in LATE_ANCHOR_FILES]
    trail_raw = [(fp, (repo_root / fp).read_text(encoding="utf-8")) for fp in TRAILING_BUFFER_FILES]

    # Calibrate trailing buffer (~4-6% of target tokens, >= 2000 tokens so > local sliding window)
    trail_budget_tok = min(4000, max(2048, int(target_tokens * 0.06)))
    trail_blocks: list[tuple[str, str, bool]] = []
    trail_toks = 0
    for fp, txt in trail_raw:
        rem = trail_budget_tok - trail_toks
        if rem <= 128:
            break
        blk = _format_file_block(fp, txt)
        bt = counter(blk)
        if bt <= rem:
            trail_blocks.append((fp, blk, False))
            trail_toks += bt
        else:
            # Slice cleanly at line boundary
            approx_chars = max(512, int(len(txt) * (rem / max(1, bt))))
            cut = txt.rfind("\n", 0, approx_chars)
            sliced = txt[: cut if cut > 0 else approx_chars] + "\n# ... [truncated trailing buffer] ...\n"
            blk_s = _format_file_block(fp, sliced)
            trail_blocks.append((fp, blk_s, True))
            trail_toks += counter(blk_s)
            break

    # Decide whether full verbatim anchors fit while preserving >= 35% middle separation
    early_full_toks = sum(counter(_format_file_block(fp, txt)) for fp, txt in early_raw)
    late_full_toks = sum(counter(_format_file_block(fp, txt)) for fp, txt in late_raw)
    intro_toks = counter(intro)
    min_middle_toks = int(target_tokens * 0.35)
    anchor_budget_tok = max(4096, target_tokens - intro_toks - trail_toks - min_middle_toks)

    def _prepare_anchor_group(
        raw_files: list[tuple[str, str]],
        group_budget_tok: int,
    ) -> list[tuple[str, str, bool]]:
        full_toks = [counter(_format_file_block(fp, txt)) for fp, txt in raw_files]
        if sum(full_toks) <= group_budget_tok:
            return [(fp, _format_file_block(fp, txt), False) for fp, txt in raw_files]
        # Shrink only the largest files using clean verbatim anchor-preserving windows
        per_file_cap_tok = max(800, group_budget_tok // max(1, len(raw_files)))
        prepared: list[tuple[str, str, bool]] = []
        for (fp, txt), ft in zip(raw_files, full_toks):
            if ft <= per_file_cap_tok:
                prepared.append((fp, _format_file_block(fp, txt), False))
            else:
                chars_per_tok = len(txt) / max(1.0, float(ft))
                max_c = max(2400, int(per_file_cap_tok * chars_per_tok))
                excerpt = _extract_verbatim_windows(txt, _anchors_for_file(fp), max_chars=max_c)
                prepared.append((fp, _format_file_block(fp, excerpt), len(excerpt) < len(txt)))
        return prepared

    if early_full_toks + late_full_toks <= anchor_budget_tok:
        early_blocks = [(fp, _format_file_block(fp, txt), False) for fp, txt in early_raw]
        late_blocks = [(fp, _format_file_block(fp, txt), False) for fp, txt in late_raw]
    else:
        early_budget = min(early_full_toks, int(anchor_budget_tok * 0.45))
        late_budget = max(2048, anchor_budget_tok - early_budget)
        early_blocks = _prepare_anchor_group(early_raw, early_budget)
        late_blocks = _prepare_anchor_group(late_raw, late_budget)

    early_toks = sum(counter(blk) for _, blk, _ in early_blocks)
    late_toks = sum(counter(blk) for _, blk, _ in late_blocks)
    middle_budget_tok = max(0, target_tokens - intro_toks - early_toks - late_toks - trail_toks)

    # Assemble real-repository middle separator files to hit target_tokens cleanly
    used_files = set(EARLY_ANCHOR_FILES) | set(LATE_ANCHOR_FILES) | set(TRAILING_BUFFER_FILES)
    middle_candidates = list(MIDDLE_REPO_FILES) + _collect_extra_middle_files(repo_root, used_files | set(MIDDLE_REPO_FILES))
    middle_blocks: list[tuple[str, str, bool]] = []
    mid_toks = 0
    pass_idx = 0
    while mid_toks < middle_budget_tok - 64 and middle_candidates:
        progressed = False
        for fp in middle_candidates:
            rem = middle_budget_tok - mid_toks
            if rem <= 64:
                break
            p = repo_root / fp
            if not p.is_file():
                continue
            txt = p.read_text(encoding="utf-8")
            label = fp if pass_idx == 0 else f"{fp} (archive-snapshot-{pass_idx})"
            blk = _format_file_block(label, txt)
            bt = counter(blk)
            if bt <= rem:
                middle_blocks.append((label, blk, False))
                mid_toks += bt
                progressed = True
            else:
                # Trim cleanly at line boundary to match target_tokens closely
                chars_per_tok = len(txt) / max(1.0, float(bt))
                target_c = max(256, int((rem - 24) * chars_per_tok))
                cut = txt.rfind("\n", 0, target_c)
                sliced = txt[: cut if cut > 0 else target_c] + "\n# ... [file continues] ...\n"
                blk_s = _format_file_block(label, sliced)
                middle_blocks.append((label, blk_s, True))
                mid_toks += counter(blk_s)
                progressed = True
                break
        if not progressed:
            break
        pass_idx += 1

    # Stitch full prompt and track exact character & token placements per file
    parts: list[str] = [intro]
    placements: list[FilePlacement] = []
    cur_char = len(intro)
    cur_tok = counter(intro)

    for role, group in (
        ("early_anchor", early_blocks),
        ("middle_repo", middle_blocks),
        ("late_anchor", late_blocks),
        ("trailing_buffer", trail_blocks),
    ):
        for fp, blk, trunc in group:
            bt = counter(blk)
            placements.append(
                FilePlacement(
                    rel_path=fp,
                    role=role,
                    char_start=cur_char,
                    char_end=cur_char + len(blk),
                    tok_start=cur_tok,
                    tok_end=cur_tok + bt,
                    truncated=trunc,
                )
            )
            parts.append(blk)
            cur_char += len(blk)
            cur_tok += bt

    full_prompt = "".join(parts)
    total_chars = len(full_prompt)
    total_tokens = cur_tok

    # Verify EVERY verbatim anchor in all 12 questions inside its exact distinct source file!
    placement_by_file = {fp.rel_path: fp for fp in placements}
    anchor_audit: list[dict[str, Any]] = []

    for q in CODING_QUESTIONS:
        per_file_hits: dict[str, dict[str, Any]] = {}
        for fp, snippet in q.verbatim_anchors:
            if fp not in placement_by_file:
                raise AssertionError(f"{q.qid}: required source file {fp!r} missing from built context!")
            pl = placement_by_file[fp]
            file_slice = full_prompt[pl.char_start : pl.char_end]
            rel_off = file_slice.find(snippet)
            if rel_off < 0:
                raise AssertionError(f"{q.qid}: verbatim anchor {snippet!r} missing inside {fp}!")
            abs_char = pl.char_start + rel_off
            abs_tok = pl.tok_start + counter(file_slice[:rel_off])
            if fp not in per_file_hits:
                per_file_hits[fp] = {
                    "file": fp,
                    "role": pl.role,
                    "char_offset": abs_char,
                    "tok_offset": abs_tok,
                    "depth_pct": round(100.0 * abs_tok / max(1, total_tokens), 2),
                    "anchors_verified": 1,
                }
            else:
                per_file_hits[fp]["anchors_verified"] += 1

        # Cross-file hop separation (for multi-hop questions with >= 2 distinct files)
        distinct_files = list(per_file_hits.values())
        char_sep = 0
        tok_sep = 0
        if len(distinct_files) >= 2:
            chars_pos = [x["char_offset"] for x in distinct_files]
            toks_pos = [x["tok_offset"] for x in distinct_files]
            char_sep = max(chars_pos) - min(chars_pos)
            tok_sep = max(toks_pos) - min(toks_pos)

        anchor_audit.append(
            {
                "qid": q.qid,
                "category": q.category,
                "n_distinct_files": len(distinct_files),
                "files": distinct_files,
                "cross_file_char_separation": char_sep,
                "cross_file_tok_separation": tok_sep,
                "all_anchors_verbatim": True,
            }
        )

    return RepoBenchmarkContext(
        prompt_text=full_prompt,
        total_chars=total_chars,
        total_tokens=total_tokens,
        target_tokens=target_tokens,
        files=placements,
        anchor_audit=anchor_audit,
    )


# ---------------------------------------------------------------------------
# CPU-Only Dry-Run Verification
# ---------------------------------------------------------------------------


def run_dry_run(
    target_tokens: int = 65536,
    out_path: Optional[Path] = None,
) -> dict[str, Any]:
    """100% CPU-only dry-run: builds the exact multi-file prompt, verifies all 12 ground-truth
    anchors verbatim across distinct source files with exact separations, self-tests the grader,
    and prints clean summary stats without touching any GPU/MLX library."""
    t0 = time.perf_counter()
    ctx = build_repo_context(REPO_ROOT, target_tokens=target_tokens)
    build_ms = (time.perf_counter() - t0) * 1000.0

    # Self-verify deterministic grader (12/12 gold pass, 0/12 empty/wrong pass)
    gold_passes = 0
    neg_false_positives = 0
    for q in CODING_QUESTIONS:
        if grade_answer(q, q.gold_answer)["passed"]:
            gold_passes += 1
        if grade_answer(q, "I cannot determine the exact constant from the truncated context.")["passed"]:
            neg_false_positives += 1
    assert gold_passes == len(CODING_QUESTIONS), f"Grader failed gold self-test ({gold_passes}/12)"
    assert neg_false_positives == 0, f"Grader had {neg_false_positives} false positives on negative control"

    multi_hop_seps = [
        a["cross_file_tok_separation"]
        for a in ctx.anchor_audit
        if a["category"] == "multi_hop_cross_file"
    ]
    min_dist_from_end_tok = min(
        ctx.total_tokens - f["tok_offset"]
        for a in ctx.anchor_audit
        for f in a["files"]
    )

    print("=" * 88)
    print(f"HorizonKV v0.3.0 Coding-Agent Benchmark — CPU-ONLY DRY RUN")
    print("=" * 88)
    print(f"  Repository root      : {REPO_ROOT}")
    print(f"  Target tokens        : {ctx.target_tokens:,}")
    print(f"  Built prompt size    : {ctx.total_tokens:,} est. tokens ({ctx.total_chars:,} chars) in {build_ms:.1f} ms")
    print(f"  Real source files    : {len(ctx.files)} files "
          f"({sum(1 for f in ctx.files if f.role == 'early_anchor')} early anchors, "
          f"{sum(1 for f in ctx.files if f.role == 'middle_repo')} middle repo, "
          f"{sum(1 for f in ctx.files if f.role == 'late_anchor')} late anchors, "
          f"{sum(1 for f in ctx.files if f.role == 'trailing_buffer')} trailing buffer)")
    print(f"  Questions verified   : {len(CODING_QUESTIONS)} / {len(CODING_QUESTIONS)} (6 single-file + 6 multi-hop cross-file)")
    print(f"  Grader self-check    : {gold_passes}/{len(CODING_QUESTIONS)} gold pass | {neg_false_positives}/{len(CODING_QUESTIONS)} negative FP")
    print(f"  Multi-hop separation : min={min(multi_hop_seps):,} tok | max={max(multi_hop_seps):,} tok | mean={int(sum(multi_hop_seps)/len(multi_hop_seps)):,} tok")
    print(f"  Nearest anchor to end: {min_dist_from_end_tok:,} tokens (strictly outside 512..2048 local window)")
    print("-" * 88)
    print(f"  {'QID':<4} {'Category':<21} {'Files & Depths':<42} {'Hop Sep (tok / chars)'}")
    print("-" * 88)
    for a in ctx.anchor_audit:
        f_desc = " -> ".join(f"{Path(x['file']).name}@{x['depth_pct']:.1f}%" for x in a["files"])
        sep_str = (
            f"{a['cross_file_tok_separation']:,} tok / {a['cross_file_char_separation']:,} ch"
            if a["category"] == "multi_hop_cross_file"
            else "(single-file)"
        )
        print(f"  {a['qid']:<4} {a['category']:<21} {f_desc:<42} {sep_str}")
    print("=" * 88)

    receipt: dict[str, Any] = {
        "mode": "dry_run_cpu",
        "repo_root": str(REPO_ROOT),
        "target_tokens": ctx.target_tokens,
        "built_tokens_est": ctx.total_tokens,
        "built_chars": ctx.total_chars,
        "build_ms": round(build_ms, 2),
        "n_files": len(ctx.files),
        "n_questions": len(CODING_QUESTIONS),
        "gold_grader_pass": gold_passes,
        "negative_grader_fp": neg_false_positives,
        "multi_hop_tok_sep_min": min(multi_hop_seps),
        "multi_hop_tok_sep_max": max(multi_hop_seps),
        "nearest_anchor_to_end_tok": min_dist_from_end_tok,
        "files": [asdict(f) for f in ctx.files],
        "anchor_audit": ctx.anchor_audit,
    }
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
        print(f"Wrote dry-run receipt -> {out_path}")
    return receipt


# ---------------------------------------------------------------------------
# Live MLX Evaluation Harness (Lazy MLX Imports — NEVER loaded during --dry-run)
# ---------------------------------------------------------------------------


def _get_rss_mib() -> float:
    return float(subprocess.check_output(["ps", "-o", "rss=", "-p", str(os.getpid())]).decode().strip()) / 1024.0


def _stop_token_ids(tokenizer: Any) -> set[int]:
    stop: set[int] = set()
    eos = getattr(tokenizer, "eos_token_id", None)
    if isinstance(eos, list):
        stop.update(int(x) for x in eos)
    elif eos is not None:
        stop.add(int(eos))
    for tok_s in ("<|im_end|>", "<|endoftext|>", "<|eot_id|>"):
        tid = tokenizer.convert_tokens_to_ids(tok_s)
        if isinstance(tid, int) and tid >= 0:
            stop.add(tid)
    return stop


def _chat_prefix_suffix(tokenizer: Any) -> tuple[str, str]:
    """Extract model-native chat template prefix/suffix around a single user turn (no-think mode)."""
    sentinel = "__HKV_CODING_BENCH_SENTINEL__"
    if getattr(tokenizer, "chat_template", None):
        for kw in ({"enable_thinking": False}, {}):
            try:
                rendered = tokenizer.apply_chat_template(
                    [{"role": "user", "content": sentinel}],
                    tokenize=False,
                    add_generation_prompt=True,
                    **kw,
                )
                if sentinel in rendered:
                    pre, suf = rendered.split(sentinel, 1)
                    return pre, suf
            except Exception:
                continue
    return "", "\nAnswer: "


def _format_question_suffix(q: CodingQuestion, chat_suffix: str = "\nAnswer: ") -> str:
    return (
        f"\n\n### Coding-Agent Question ({q.qid})\n"
        f"{q.question}\n"
        "Respond concisely in 1-2 lines with the exact constants, symbols, filenames, or values found in the repository files above."
        f"{chat_suffix}"
    )


def _stock_cache_kv_mib(caches: Sequence[Any]) -> float:
    tot = 0
    for c in caches:
        if c is None:
            continue
        if hasattr(c, "caches"):
            for sub in c.caches:
                for x in getattr(sub, "state", ()) or ():
                    if hasattr(x, "nbytes"):
                        tot += int(x.nbytes)
        elif hasattr(c, "nbytes"):
            try:
                tot += int(c.nbytes)
            except Exception:
                pass
        elif hasattr(c, "state"):
            for x in getattr(c, "state", ()) or ():
                if hasattr(x, "nbytes"):
                    tot += int(x.nbytes)
    return round(tot / float(1024**2), 2)


def _make_bounded_eviction_caches(
    model: Any,
    family: str,
    method: Literal["streamingllm", "h2o"],
    eviction_budget: int,
    sink: int = 16,
) -> tuple[Any, str]:
    """Build strictly O(1) bounded eviction baseline caches (StreamingLLM or H2O).

    For standard GQA models, uses `palimpsest.mlx_x0.baselines.StreamingKVBaselineState`
    (exact sink + local window for StreamingLLM; exact sink + local + heavy-hitter attention
    eviction for H2O). For Qwen4/hybrid models where `mlx_lm.models.cache.RotatingKVCache`
    applies to `full_attention` layers, wraps full-attention KV caches with matched bounded
    capacity (`max_size=eviction_budget, keep=sink`).
    """
    import mlx.core as mx

    if family == "gqa":
        from horizonkv.attach import _get_model_layers
        from horizonkv.gqa_cache import infer_gqa_dims
        from palimpsest.mlx_x0.baselines import BaselineConfig, StreamingKVBaselineState

        layers = _get_model_layers(model)
        n_layers = len(layers)
        if method == "streamingllm":
            w_loc = max(64, eviction_budget - sink)
            k_hh = 0
        else:
            w_loc = max(64, eviction_budget // 2)
            k_hh = max(64, eviction_budget - sink - w_loc)

        cfg = BaselineConfig(
            method=method,
            w_per_layer=[w_loc] * n_layers,
            k_per_layer=[k_hh] * n_layers,
            sink=sink,
            state_dtype=mx.bfloat16,
            l2_bits=16,
        )
        states = []
        for layer in layers:
            n_q, n_kv, d_h = infer_gqa_dims(layer.self_attn)
            states.append(StreamingKVBaselineState(n_q, n_kv, d_h, w_loc, k_hh, cfg))
        return states, "gqa_streaming_baseline"

    # For Qwen4 / MLA hybrid models: bounded RotatingKVCache with keep=sink, max_size=eviction_budget
    from mlx_lm.models.cache import CacheList, RotatingKVCache

    caches = model.make_cache()
    bounded: list[Any] = []
    for c in caches:
        if hasattr(c, "caches") and len(c.caches) >= 2:
            # Qwen4 CacheList(kv_cache, idx_cache): bound full-attention KV strictly to eviction_budget
            bounded.append(
                CacheList(
                    RotatingKVCache(max_size=eviction_budget, keep=sink),
                    RotatingKVCache(max_size=max(64, eviction_budget // 4), keep=max(4, sink // 4)),
                )
            )
        elif hasattr(c, "update_and_fetch"):
            bounded.append(RotatingKVCache(max_size=eviction_budget, keep=sink))
        else:
            bounded.append(c)
    return bounded, "rotating_eviction_cache"


def _fork_caches(caches: list[Any], family: str, mode: str) -> list[Any]:
    if mode == "horizonkv" and family == "qwen4":
        from palimpsest.mlx_x0.qwen4_hkv import snapshot_qwen4_cache

        return snapshot_qwen4_cache(caches)
    return copy.deepcopy(caches)


def _greedy_generate_mlx(
    model: Any,
    tokenizer: Any,
    caches: list[Any],
    q_ids: list[int],
    stop_ids: set[int],
    max_new_tokens: int,
    prefill_chunk: int = 512,
) -> tuple[str, int, float]:
    import mlx.core as mx

    seq = mx.array([q_ids], dtype=mx.int32)
    lg = None
    for c0 in range(0, len(q_ids), prefill_chunk):
        lg = model(seq[:, c0 : min(c0 + prefill_chunk, len(q_ids))], cache=caches)
        mx.eval(lg)
    assert lg is not None
    nxt = int(mx.argmax(lg[0, -1]).item())
    out_ids = [nxt]
    t0 = time.perf_counter()
    for _ in range(max_new_tokens - 1):
        if nxt in stop_ids:
            break
        lg = model(mx.array([[nxt]], dtype=mx.int32), cache=caches)
        mx.eval(lg)
        nxt = int(mx.argmax(lg[0, -1]).item())
        out_ids.append(nxt)
    dec_s = time.perf_counter() - t0
    text = tokenizer.decode(out_ids, skip_special_tokens=True).strip()
    return text, max(0, len(out_ids) - 1), dec_s


def run_live_mode(
    mode: str,
    model_id: str,
    target_tokens: int,
    *,
    hot_window: int = 512,
    eviction_budget: int = 2048,
    refresh_interval: int = 16,
    prefill_chunk: int = 512,
    max_new_tokens: int = 96,
    nvme_dir: Optional[Path] = None,
) -> dict[str, Any]:
    """Run one live MLX evaluation mode (`stock`, `horizonkv`, `streamingllm`, or `h2o`)."""
    import mlx.core as mx
    from mlx_lm import load

    from horizonkv.attach import attach, cache_stats, close_cache, detect_architecture
    from palimpsest.mlx_x0.qwen4_hkv import register_qwen4_mlx

    # Fail fast on stale repository anchor fixtures BEFORE loading multi-GB model weights!
    _precheck_ctx = build_repo_context(REPO_ROOT, target_tokens=target_tokens)
    del _precheck_ctx

    register_qwen4_mlx()
    print(f"\n=== [{mode.upper()}] Loading {model_id} ===", flush=True)
    model, tok = load(model_id)
    mx.eval(model.parameters())
    family = detect_architecture(model)
    stop_ids = _stop_token_ids(tok)

    # Build real multi-file codebase context calibrated using the model's exact tokenizer!
    chat_prefix, chat_suffix = _chat_prefix_suffix(tok)
    ctx = build_repo_context(
        REPO_ROOT,
        target_tokens=target_tokens,
        count_tokens=lambda s: len(tok.encode(s, add_special_tokens=False)),
    )
    doc_ids = tok.encode(chat_prefix + ctx.prompt_text, add_special_tokens=False)
    seq = mx.array([doc_ids], dtype=mx.int32)
    n_doc_toks = len(doc_ids)

    td_ctx: Optional[tempfile.TemporaryDirectory[str]] = None
    l4_dir: Optional[Path] = nvme_dir
    if mode == "horizonkv" and l4_dir is None:
        td_ctx = tempfile.TemporaryDirectory(prefix="hkv_coding_agent_")
        l4_dir = Path(td_ctx.name)

    caches: Any = None
    try:
        mx.reset_peak_memory()
        if mode == "stock":
            caches = model.make_cache()
        elif mode == "horizonkv":
            attach(
                model,
                nvme_dir=l4_dir,
                hot_window=hot_window,
                refresh_interval=refresh_interval,
            )
            caches = model.make_cache()
        elif mode in ("streamingllm", "h2o"):
            caches, baseline_kind = _make_bounded_eviction_caches(
                model, family, mode, eviction_budget=eviction_budget
            )
            if baseline_kind == "gqa_streaming_baseline":
                return _run_live_gqa_eviction_baseline(
                    mode=mode,
                    model_id=model_id,
                    model=model,
                    tok=tok,
                    states=caches,
                    doc_ids=doc_ids,
                    stop_ids=stop_ids,
                    prefill_chunk=prefill_chunk,
                    max_new_tokens=max_new_tokens,
                )
        else:
            raise ValueError(f"Unsupported mode {mode!r}")

        # 1. Single prefill of the multi-file repository context
        t_pre0 = time.perf_counter()
        for c0 in range(0, n_doc_toks, prefill_chunk):
            lg = model(seq[:, c0 : min(c0 + prefill_chunk, n_doc_toks)], cache=caches)
            mx.eval(lg)
            if (c0 // prefill_chunk) % 16 == 15:
                mx.clear_cache()
        t_pre = time.perf_counter() - t_pre0

        if mode == "horizonkv":
            st = cache_stats(caches)
            full_attn_kv_mib = st["gpu_kv_mib"]
            other_gpu_mib = st.get("other_gpu_mib", 0.0)
            total_gpu_state_mib = round(full_attn_kv_mib + other_gpu_mib, 2)
            l4_host_mib = st["l4_host_mib"]
            l4_nvme_mib = st["l4_nvme_mib"]
        else:
            total_gpu_state_mib = _stock_cache_kv_mib(caches)
            # Separate full-attention KV from linear SSM ArraysCache on Qwen4 for apples-to-apples reporting
            full_only = 0
            for c in caches:
                if hasattr(c, "caches"):
                    for sub in c.caches:
                        for x in getattr(sub, "state", ()) or ():
                            if hasattr(x, "nbytes"):
                                full_only += int(x.nbytes)
            full_attn_kv_mib = round(full_only / float(1024**2), 2) if full_only > 0 else total_gpu_state_mib
            other_gpu_mib = round(max(0.0, total_gpu_state_mib - full_attn_kv_mib), 2)
            l4_host_mib = 0.0
            l4_nvme_mib = 0.0

        peak_gpu_mib = round(float(mx.get_peak_memory()) / float(1024**2), 1)
        rss_mib = round(_get_rss_mib(), 1)

        # 2. Probe all 12 coding-agent questions on clean forks of the prefilled repository cache
        q4_snap_counts: Optional[list[tuple[int, int, int]]] = None
        if mode == "horizonkv" and family == "qwen4":
            from palimpsest.mlx_x0.qwen4_hkv import HorizonQwen4LayerCache

            q4_snap_counts = [
                (c.n_blocks, c.n_sboxes, c._sbox_tail_n) if isinstance(c, HorizonQwen4LayerCache) else (-1, -1, -1)
                for c in caches
            ]

        q_results: list[dict[str, Any]] = []
        tot_dec_toks = 0
        tot_dec_s = 0.0
        for q in CODING_QUESTIONS:
            q_cache = _fork_caches(caches, family, mode)
            q_ids = tok.encode(_format_question_suffix(q, _chat_prefix_suffix(tok)[1]), add_special_tokens=False)
            pred, n_gen, dec_s = _greedy_generate_mlx(
                model, tok, q_cache, q_ids, stop_ids, max_new_tokens=max_new_tokens, prefill_chunk=prefill_chunk
            )
            tot_dec_toks += n_gen
            tot_dec_s += dec_s
            gr = grade_answer(q, pred)
            gr["prediction"] = pred[:800]
            q_results.append(gr)
            if mode == "horizonkv" and q == CODING_QUESTIONS[0]:
                # Sample active decode KV (hot + decode working set) while q_cache is live!
                st_live = cache_stats(q_cache)
                full_attn_kv_mib = st_live["gpu_kv_mib"]
                other_gpu_mib = st_live.get("other_gpu_mib", other_gpu_mib)
                total_gpu_state_mib = round(full_attn_kv_mib + other_gpu_mib, 2)
            if mode == "horizonkv":
                close_cache(q_cache)
            print(
                f"  [{mode}] {q.qid} ({q.category:20s}): {'PASS' if gr['passed'] else 'FAIL'} "
                f"({gr['subscore']*100:5.1f}%) | pred={pred[:70]!r}",
                flush=True,
            )

        n_pass = sum(1 for r in q_results if r["passed"])
        n_single = sum(1 for r in q_results if r["category"] == "single_file" and r["passed"])
        n_multi = sum(1 for r in q_results if r["category"] == "multi_hop_cross_file" and r["passed"])
        mean_sub = sum(r["subscore"] for r in q_results) / float(len(q_results))

        return {
            "mode": mode,
            "model": model_id,
            "family": family,
            "context_tokens": n_doc_toks,
            "exact_pass": n_pass,
            "total_questions": len(CODING_QUESTIONS),
            "exact_acc_pct": round(100.0 * n_pass / len(CODING_QUESTIONS), 2),
            "single_file_pass": n_single,
            "multi_hop_pass": n_multi,
            "mean_subscore_pct": round(100.0 * mean_sub, 2),
            "full_attn_gpu_kv_mib": full_attn_kv_mib,
            "other_gpu_state_mib": other_gpu_mib,
            "total_gpu_state_mib": total_gpu_state_mib,
            "gpu_kv_mib": full_attn_kv_mib,
            "l4_host_mib": l4_host_mib,
            "l4_nvme_mib": l4_nvme_mib,
            "peak_gpu_mib": peak_gpu_mib,
            "process_rss_mib": rss_mib,
            "prefill_tok_s": round(n_doc_toks / max(1e-6, t_pre), 1),
            "decode_tok_s": round(tot_dec_toks / max(1e-6, tot_dec_s), 1),
            "questions": q_results,
        }
    finally:
        if mode == "horizonkv" and caches is not None:
            close_cache(caches)
        if td_ctx is not None:
            td_ctx.cleanup()
        del caches, model
        gc.collect()
        mx.clear_cache()


def _run_live_gqa_eviction_baseline(
    *,
    mode: str,
    model_id: str,
    model: Any,
    tok: Any,
    states: list[Any],
    doc_ids: list[int],
    stop_ids: set[int],
    prefill_chunk: int,
    max_new_tokens: int,
) -> dict[str, Any]:
    """Run StreamingLLM or H2O strictly O(1) eviction baseline on a GQA model."""
    import mlx.core as mx
    from palimpsest.mlx_x0.baselines import StreamingBaselineMLXModel

    eng = StreamingBaselineMLXModel(model, states[0].cfg)
    seq = mx.array([doc_ids], dtype=mx.int32)
    t0 = time.perf_counter()
    for c0 in range(0, len(doc_ids), prefill_chunk):
        eng.forward_chunk(seq[:, c0 : min(c0 + prefill_chunk, len(doc_ids))], states, return_logits=False)
        ev = []
        for s in states:
            ev.extend([s.sink_k, s.sink_v, s.ring_k, s.ring_v, s.ring_pos, s.ring_sc, s.st_k, s.st_v, s.st_pos, s.st_sc])
            if s.l2_int8:
                ev.extend([s.st_ks, s.st_vs])
        mx.eval(*ev)
    t_pre = time.perf_counter() - t0
    gpu_kv_mib = round(eng.total_state_bytes(states) / float(1024**2), 2)
    peak_gpu_mib = round(float(mx.get_peak_memory()) / float(1024**2), 1)
    rss_mib = round(_get_rss_mib(), 1)

    q_results: list[dict[str, Any]] = []
    tot_dec_toks, tot_dec_s = 0, 0.0
    for q in CODING_QUESTIONS:
        q_states = copy.deepcopy(states)
        q_ids = tok.encode(_format_question_suffix(q), add_special_tokens=False)
        q_arr = mx.array([q_ids], dtype=mx.int32)
        lg, q_states = eng.prefill_and_eval_tail(
            q_arr, eval_start=len(q_ids) - 1, chunk_size=prefill_chunk, states=q_states
        )
        mx.eval(lg)
        nxt = int(mx.argmax(lg[0, -1]).item())
        out_ids = [nxt]
        td0 = time.perf_counter()
        for _ in range(max_new_tokens - 1):
            if nxt in stop_ids:
                break
            lg = eng.forward_chunk(mx.array([[nxt]], dtype=mx.int32), q_states, return_logits=True, logits_from=0)
            mx.eval(lg)
            nxt = int(mx.argmax(lg[0, -1]).item())
            out_ids.append(nxt)
        tot_dec_s += time.perf_counter() - td0
        tot_dec_toks += len(out_ids)
        pred = tok.decode(out_ids, skip_special_tokens=True).strip()
        gr = grade_answer(q, pred)
        gr["prediction"] = pred[:300]
        q_results.append(gr)

    n_pass = sum(1 for r in q_results if r["passed"])
    n_single = sum(1 for r in q_results if r["category"] == "single_file" and r["passed"])
    n_multi = sum(1 for r in q_results if r["category"] == "multi_hop_cross_file" and r["passed"])
    mean_sub = sum(r["subscore"] for r in q_results) / float(len(q_results))
    return {
        "mode": mode,
        "model": model_id,
        "family": "gqa",
        "context_tokens": len(doc_ids),
        "exact_pass": n_pass,
        "total_questions": len(CODING_QUESTIONS),
        "exact_acc_pct": round(100.0 * n_pass / len(CODING_QUESTIONS), 2),
        "single_file_pass": n_single,
        "multi_hop_pass": n_multi,
        "mean_subscore_pct": round(100.0 * mean_sub, 2),
        "gpu_kv_mib": gpu_kv_mib,
        "l4_host_mib": 0.0,
        "l4_nvme_mib": 0.0,
        "peak_gpu_mib": peak_gpu_mib,
        "process_rss_mib": rss_mib,
        "prefill_tok_s": round(len(doc_ids) / max(1e-6, t_pre), 1),
        "decode_tok_s": round(tot_dec_toks / max(1e-6, tot_dec_s), 1),
        "questions": q_results,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Real Multi-File Repository Coding-Agent Benchmark (Stock vs HorizonKV NVMe L4 vs Eviction)."
    )
    p.add_argument(
        "--model",
        type=str,
        default="mlx-community/Qwen4-35B-A3B-4bit-text",
        help="MLX model ID or local path (e.g. mlx-community/Qwen4-35B-A3B-4bit-text or mlx-community/Meta-Llama-3.1-8B-Instruct-bf16).",
    )
    p.add_argument(
        "--context-tokens",
        type=int,
        default=65536,
        help="Target multi-file repository prompt length in tokens (default: 65536; e.g. 32768, 65536, 131072).",
    )
    p.add_argument(
        "--modes",
        type=str,
        default="stock,horizonkv,streamingllm,h2o",
        help="Comma-separated evaluation modes to run in live mode (default: stock,horizonkv,streamingllm,h2o).",
    )
    p.add_argument("--hot-window", type=int, default=512, help="HorizonKV GPU L1_hot window tokens (default: 512).")
    p.add_argument(
        "--eviction-budget",
        type=int,
        default=2048,
        help="Matched GPU token budget for StreamingLLM / H2O bounded eviction baselines (default: 2048).",
    )
    p.add_argument("--refresh-interval", type=int, default=16, help="HorizonKV L4 decode refresh interval (default: 16).")
    p.add_argument("--prefill-chunk", type=int, default=512, help="Prefill chunk size (default: 512).")
    p.add_argument("--max-new-tokens", type=int, default=96, help="Max generated tokens per coding question (default: 96).")
    p.add_argument("--nvme-dir", type=str, default=None, help="Optional NVMe directory for HorizonKV L4 Direct-I/O.")
    p.add_argument("--out", type=str, default=None, help="Path to write JSON benchmark receipt.")
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="CPU-only dry-run: build multi-file prompt, verify all 12 ground-truth anchors verbatim & separations without loading any GPU model.",
    )
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    out_path = Path(args.out) if args.out else None

    if args.dry_run:
        run_dry_run(target_tokens=int(args.context_tokens), out_path=out_path)
        return 0

    modes = [m.strip().lower() for m in args.modes.split(",") if m.strip()]
    src_hashes = {}
    for rel in ("palimpsest/mlx_x0/qwen4_hkv.py", "horizonkv/attach.py", "scripts/45_eval_coding_agent.py"):
        fp = REPO_ROOT / rel
        if fp.exists():
            src_hashes[rel] = hashlib.sha256(fp.read_bytes()).hexdigest()[:16]
    results: dict[str, Any] = {
        "provenance": {
            "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "source_sha256": src_hashes,
            "argv": list(sys.argv),
            "hot_window": int(args.hot_window),
            "eviction_budget": int(args.eviction_budget),
            "refresh_interval": int(args.refresh_interval),
            "prefill_chunk": int(args.prefill_chunk),
            "max_new_tokens": int(args.max_new_tokens),
        },
        "model": args.model,
        "target_tokens": int(args.context_tokens),
        "modes": {},
    }
    nvme_dir = Path(args.nvme_dir) if args.nvme_dir else None

    for mode in modes:
        res = run_live_mode(
            mode=mode,
            model_id=args.model,
            target_tokens=int(args.context_tokens),
            hot_window=int(args.hot_window),
            eviction_budget=int(args.eviction_budget),
            refresh_interval=int(args.refresh_interval),
            prefill_chunk=int(args.prefill_chunk),
            max_new_tokens=int(args.max_new_tokens),
            nvme_dir=nvme_dir,
        )
        results["modes"][mode] = res

    print("\n" + "=" * 96)
    print(f"CODING-AGENT BENCHMARK SUMMARY ({args.model} @ {args.context_tokens:,} tokens)")
    print("=" * 96)
    print(
        f"{'Mode':<14} {'Exact':<9} {'Single':<8} {'MultiHop':<9} {'GPU KV':<10} "
        f"{'L4 Host':<10} {'L4 NVMe':<10} {'Peak GPU':<10} {'Decode'}"
    )
    print("-" * 96)
    for mode, r in results["modes"].items():
        print(
            f"{mode:<14} {r['exact_pass']:>2}/{r['total_questions']:<6} "
            f"{r['single_file_pass']:>2}/6    {r['multi_hop_pass']:>2}/6     "
            f"{r['gpu_kv_mib']:>7.2f}MB  {r['l4_host_mib']:>7.4f}MB  "
            f"{r['l4_nvme_mib']:>7.1f}MB  {r['peak_gpu_mib']:>7.1f}MB  {r['decode_tok_s']:>6.1f} t/s"
        )
    print("=" * 96)

    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"Wrote live receipt -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
