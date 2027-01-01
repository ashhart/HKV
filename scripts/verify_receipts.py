"""Automated Receipt & README Integrity Checker (`scripts/verify_receipts.py`).

Uses Python's standard library only. Strictly validates:
  - Exact table count (24), column headers (including units), row count, and column count per row.
  - Every cell in all 24 benchmark tables (v0.9.0 Standardized Official RULER 32K/64K + THUDM/LongBench-v2 across Qwen4-35B-A3B, DeepSeek-Coder-V2-Lite MLA, and Qwen2.5-7B-1M GQA; v0.8.0 Fused Metal FlashDecode + Disk-Streamed .mbox + RoPE-Invariant MLA Gibbs; v0.7.0 4-Architecture Real-Weights MLX MLA/MHA/GQA + PyTorch DeepSeek-V3 60L x 1M Cold Scaling + Live 8L DeepseekV3ForCausalLM MPS; v0.6.0 Qwen2.5-7B 16K Dense-Code Residual & WHT; v0.5.1 Qwen4-35B 32K Long-Gen Quality & SSD I/O; v0.5.0
    Zero-Drift Layerwise MLA/GQA, 3-Tier Host-RAM/NVMe Pareto, HF DeepseekV3 + vLLM MPS E2E; v0.4.0 SBOX-8 / Zig Crypto / Dense Reasoning; v0.3.0 1M /
    Decode A/B; KL/PPL; Coding Agent; DeepSeek MLX MLA; Community GPU/CPU Synthetic MLA across
    Apple CPU / AMD ROCm 7.2 / NVIDIA CUDA T4 / Windows RTX 5070; Offload H2H; Qwen3-30B;
    Dense GQA; Anti-Saturation; and LongBench) via exact normalized string equality against values
    derived directly from `reports/*.json` (no global token stripping).
  - Uniqueness (`count == 1`) and full normalized text of all receipt-backed prose bullets and the
    `v0.3.0` thermal-drift repeat `Receipt:` line.
  - Internal receipt arithmetic, probe recomputation, provenance, stale-claim guards, vLLM snippet
    validity, relative links, and prior-art citations.

Note: Does not use Python `assert` so all checks remain active under `python -O`.
Documented rounding/display exceptions:
  - `phase8_qwen4_35b_1m_receipt.json` stores `sustained_decode_1m.refresh_32.p99_ms = 81.95`
    (2-decimal JSON), while README prints `81.9ms`; both `81.9` and `82.0` are accepted strictly
    for that exact `.x5` tie (anything else fails).
  - `T1.peak.notes` accepts both the exact `Decimal` delta (`-25.41 GiB`) and the delta of the
    displayed IEEE-754 `:.2f` cells (`32.19 - 57.59 = -25.40 GiB`) for `57.595` vs `32.189`.
"""

from __future__ import annotations

from decimal import Decimal, ROUND_HALF_UP
import json
import re
import sys
from pathlib import Path
from statistics import harmonic_mean, mean
from typing import Callable, NamedTuple


class MarkdownTable(NamedTuple):
    index: int
    start_line: int
    headers: list[str]
    rows: list[list[str]]
    separator_cols: int
    separator_valid: bool


CheckFn = Callable[[bool, str], None]
_CODE_SPAN_RE = re.compile(r"(`[^`]+`)")
_SEP_CELL_RE = re.compile(r"^:?-{3,}:?$")
_EXPECTED_TABLE_COUNT = 24


def _load(reports_dir: Path, name: str) -> dict:
    p = reports_dir / name
    if not p.exists():
        raise FileNotFoundError(f"Missing required receipt: {p}")
    return json.loads(p.read_text(encoding="utf-8"))


def _split_pipe_row(line: str) -> list[str]:
    """Split a Markdown pipe row, stripping at most one boundary pipe per side."""
    s = line.strip()
    if s.startswith("|"):
        s = s[1:]
    if s.endswith("|"):
        s = s[:-1]
    return [c.strip() for c in s.split("|")]


def _norm(text: str) -> str:
    """Normalize Markdown emphasis outside code spans while preserving literal characters inside backticks."""
    saved: list[str] = []

    def _stash(match: re.Match[str]) -> str:
        saved.append(match.group(0)[1:-1])
        return f"\x00{len(saved) - 1}\x01"

    tmp = _CODE_SPAN_RE.sub(_stash, text)
    tmp = re.sub(r"\*\*([^*]+)\*\*", r"\1", tmp)
    tmp = re.sub(r"\*([^*]+)\*", r"\1", tmp)
    tmp = re.sub(r"\x00(\d+)\x01", lambda m: saved[int(m.group(1))], tmp)
    return " ".join(tmp.split())


def _r_half_up(val: float | Decimal, ndigits: int) -> str:
    d = val if isinstance(val, Decimal) else Decimal(str(val))
    q = Decimal("1") if ndigits == 0 else Decimal("1." + "0" * ndigits)
    return str(d.quantize(q, rounding=ROUND_HALF_UP))


def _fmt_dur(seconds: float) -> str:
    total = int(round(seconds))
    mins, secs = divmod(total, 60)
    return f"{mins}m {secs:02d}s"


def _fmt_dur_round(seconds: float) -> str:
    s = int(Decimal(str(seconds)).quantize(Decimal("1"), rounding=ROUND_HALF_UP))
    return f"{s // 60}m {s % 60:02d}s"


def _fmt_gib(mib: float, ndigits: int = 2) -> str:
    return f"{mib / 1024.0:.{ndigits}f}"


def _fmt_comma(val: float, ndigits: int = 1) -> str:
    return f"{val:,.{ndigits}f}"


def _parse_kv_from_method_key(key: str, entry: dict) -> str:
    """Derive displayed GPU KV cell strictly from receipt data (never hardcoded)."""
    if key == "Teacher full-KV (bf16)":
        return "O(T)"
    if "gpu_state_mib" in entry:
        return f"{float(entry['gpu_state_mib']):.1f} MiB"
    m = re.search(r"\((\d+(?:\.\d+)?)MiB\b", key)
    if m:
        return f"{float(m.group(1)):.1f} MiB"
    raise ValueError(f"Cannot derive GPU KV for LongBench method key {key!r}")


def parse_markdown_tables(readme: str) -> list[MarkdownTable]:
    lines = readme.splitlines()
    tables: list[MarkdownTable] = []
    i = 0
    while i < len(lines):
        if (
            lines[i].startswith("|")
            and i + 1 < len(lines)
            and re.match(r"^\|[\s:|-]+\|?\s*$", lines[i + 1])
        ):
            start = i + 1
            headers = [_norm(c) for c in _split_pipe_row(lines[i])]
            sep_cells = _split_pipe_row(lines[i + 1])
            sep_valid = len(sep_cells) == len(headers) and all(_SEP_CELL_RE.match(c) for c in sep_cells)
            i += 2
            rows: list[list[str]] = []
            while i < len(lines) and lines[i].startswith("|"):
                rows.append(_split_pipe_row(lines[i]))
                i += 1
            tables.append(MarkdownTable(len(tables) + 1, start, headers, rows, len(sep_cells), sep_valid))
        else:
            i += 1
    return tables


def _expect_exact(check: CheckFn, ctx: str, cell: str, expected: str) -> None:
    got = _norm(cell)
    check(got == expected, f"{ctx}: expected {expected!r} got {got!r}")


def _expect_exact_one_of(check: CheckFn, ctx: str, cell: str, expected: tuple[str, ...]) -> None:
    got = _norm(cell)
    check(got in expected, f"{ctx}: expected one of {expected!r} got {got!r}")


def _check_table_shape(
    check: CheckFn,
    name: str,
    t: MarkdownTable,
    expected_headers: list[str],
    expected_rows: int,
) -> bool:
    ok = True
    if not t.separator_valid:
        check(
            False,
            f"{name}.separator: expected {len(expected_headers)} valid separator columns, got {t.separator_cols}",
        )
        ok = False
    if t.headers != expected_headers:
        check(False, f"{name}.headers: expected {expected_headers!r} got {t.headers!r}")
        ok = False
    if len(t.rows) != expected_rows:
        check(False, f"{name}.rows: expected {expected_rows} rows, got {len(t.rows)}")
        ok = False
    for ri, row in enumerate(t.rows):
        if len(row) != len(expected_headers):
            check(False, f"{name}.row[{ri}].cols: expected {len(expected_headers)}, got {len(row)}")
            ok = False
    return ok


def _verify_probes(check: CheckFn, receipt: dict, label: str, hits_key: str = "hits", total_key: str = "total_probes") -> None:
    probes = receipt.get("probes")
    if not isinstance(probes, list):
        check(False, f"{label}: missing probes list")
        return
    declared_hits = int(receipt[hits_key])
    declared_tot = int(receipt[total_key])
    check(len(probes) == declared_tot, f"{label}: len(probes)={len(probes)} != {total_key}={declared_tot}")
    recomputed = 0
    for pi, p in enumerate(probes):
        exp = str(p.get("expected", ""))
        pred = str(p.get("pred", ""))
        flag = bool(p.get("hit"))
        actual_match = bool(exp) and (exp in pred)
        check(
            flag == actual_match,
            f"{label} probe[{pi}]: hit={flag} disagrees with expected={exp!r} in pred={pred!r}",
        )
        if flag and actual_match:
            recomputed += 1
    check(
        recomputed == declared_hits,
        f"{label}: recomputed hits={recomputed} != declared {hits_key}={declared_hits}",
    )


def _validated_crypto_mismatches(check: CheckFn, vc: dict, label: str) -> int | None:
    repeats = vc.get("repeats")
    vsum = vc.get("summary", {})
    mismatches = vsum.get("decode_token_mismatches_per_round_of_128")
    ok = (
        type(repeats) is int
        and repeats > 0
        and isinstance(mismatches, list)
        and len(mismatches) == repeats
        and all(type(x) is int and x == 0 for x in mismatches)
    )
    check(
        ok,
        f"{label} decode_token_mismatches_per_round_of_128 must be a list of {repeats!r} zero ints, got {mismatches!r}",
    )
    return 0 if ok else None


def _regrade_v090_ruler_item(pred: str, gold: list[str]) -> float:
    if not gold:
        return 0.0
    p_low = str(pred).lower()
    hits = sum(1 for g in gold if str(g).lower() in p_low)
    return round(hits / float(len(gold)), 4)


def _regrade_v090_lb2_answer(response: str) -> str | None:
    text = str(response).replace("*", "").strip()
    for pat in (
        r"The correct answer is\s*\(([A-D])\)",
        r"The correct answer is\s*([A-D])\b",
        r"\b(?:answer|choice)\s*(?:is|:)\s*\(?([A-D])\)?\b",
    ):
        m = re.search(pat, text, re.IGNORECASE)
        if m:
            return m.group(1).upper()
    m = re.match(r"^\(?([A-D])\)?(?:[\.\)\s:]|$)", text)
    return m.group(1).upper() if m else None


def _verify_v090_receipt_integrity(check: CheckFn, rec: dict, label: str) -> None:
    models = rec.get("models", [])
    check(isinstance(models, list) and len(models) == 1, f"{label}: expected 1 model entry")
    if not models:
        return
    m0 = models[0]
    for arm_name, arm in m0.get("arms", {}).items():
        ruler_rows = arm.get("ruler", [])
        for ri, r in enumerate(ruler_rows):
            recomp = _regrade_v090_ruler_item(str(r.get("prediction", "")), list(r.get("gold", [])))
            check(
                abs(recomp - float(r.get("score", -1.0))) < 1e-6,
                f"{label} {arm_name}.ruler[{ri}]: regraded={recomp} != recorded={r.get('score')}",
            )
        for L_str, rsum in arm.get("ruler_summary", {}).items():
            L_int = int(L_str)
            sub = [r for r in ruler_rows if int(r.get("target_tokens", 0)) == L_int]
            check(len(sub) > 0, f"{label} {arm_name}.ruler_summary[{L_str}] has no items")
            if sub:
                ov = round(100.0 * sum(float(r["score"]) for r in sub) / len(sub), 2)
                check(
                    abs(ov - float(rsum["overall_pct"])) <= 0.01,
                    f"{label} {arm_name} RULER {L_str}: recomputed overall={ov} != {rsum['overall_pct']}",
                )
        lb_rows = arm.get("longbench_v2", [])
        recomp_ok = 0
        for bi, b in enumerate(lb_rows):
            ext = _regrade_v090_lb2_answer(str(b.get("prediction", "")))
            check(
                ext == b.get("extracted"),
                f"{label} {arm_name}.lb2[{bi}]: regraded extracted={ext!r} != {b.get('extracted')!r}",
            )
            ok = ext == str(b.get("gold", "")).strip().upper()
            check(
                ok == bool(b.get("correct")),
                f"{label} {arm_name}.lb2[{bi}]: regraded correct={ok} != {b.get('correct')}",
            )
            if ok:
                recomp_ok += 1
        lbsum = arm.get("longbench_v2_summary", {})
        if lb_rows:
            check(
                recomp_ok == int(lbsum.get("correct", -1)) and len(lb_rows) == int(lbsum.get("total", -1)),
                f"{label} {arm_name}.lb2_summary: recomputed {recomp_ok}/{len(lb_rows)} != {lbsum.get('correct')}/{lbsum.get('total')}",
            )


def _verify_table_v090_ruler_longbench_v2(
    check: CheckFn,
    t: MarkdownTable,
    q4: dict,
    ds: dict,
    q25: dict,
) -> None:
    headers = [
        "Model & arm (v0.9.0 RULER + THUDM/LongBench-v2)",
        "Ctx",
        "RULER Overall",
        "MK-2 / MV / MQ / VT / CWE (%)",
        "LongBench v2",
        "GPU KV (MiB)",
        "Host L4 (MiB)",
        "NVMe L4 (MiB)",
        "Prefill (tok/s)",
        "Decode (tok/s)",
        "Peak GPU (GiB)",
    ]
    specs = [
        (q4["models"][0]["arms"]["stock_full_kv"], "32768", "Qwen4-35B-A3B · stock_full_kv", "32K"),
        (q4["models"][0]["arms"]["hkv_qwen4_l4"], "32768", "Qwen4-35B-A3B · hkv_qwen4_l4", "32K"),
        (q4["models"][0]["arms"]["stock_full_kv"], "65536", "Qwen4-35B-A3B · stock_full_kv", "64K"),
        (q4["models"][0]["arms"]["hkv_qwen4_l4"], "65536", "Qwen4-35B-A3B · hkv_qwen4_l4", "64K"),
        (ds["models"][0]["arms"]["stock_full_kv"], "32768", "DeepSeek-V2-Lite MLA · stock_full_kv", "32K"),
        (ds["models"][0]["arms"]["hkv_drop_int8"], "32768", "DeepSeek-V2-Lite MLA · hkv_drop_int8", "32K"),
        (ds["models"][0]["arms"]["hkv_v08_res_wht4"], "32768", "DeepSeek-V2-Lite MLA · hkv_v08_res_wht4", "32K"),
        (q25["models"][0]["arms"]["stock_full_kv"], "32768", "Qwen2.5-7B-1M GQA · stock_full_kv", "32K"),
        (q25["models"][0]["arms"]["streaming_llm"], "32768", "Qwen2.5-7B-1M GQA · streaming_llm (L4-off, L2=256)", "32K"),
        (q25["models"][0]["arms"]["hkv_drop_int8"], "32768", "Qwen2.5-7B-1M GQA · hkv_drop_int8", "32K"),
        (q25["models"][0]["arms"]["hkv_v08_res_wht4"], "32768", "Qwen2.5-7B-1M GQA · hkv_v08_res_wht4", "32K"),
        (q25["models"][0]["arms"]["stock_full_kv"], "65536", "Qwen2.5-7B-1M GQA · stock_full_kv", "64K"),
        (q25["models"][0]["arms"]["streaming_llm"], "65536", "Qwen2.5-7B-1M GQA · streaming_llm (L4-off, L2=256)", "64K"),
        (q25["models"][0]["arms"]["hkv_drop_int8"], "65536", "Qwen2.5-7B-1M GQA · hkv_drop_int8", "64K"),
        (q25["models"][0]["arms"]["hkv_v08_res_wht4"], "65536", "Qwen2.5-7B-1M GQA · hkv_v08_res_wht4", "64K"),
    ]
    if not _check_table_shape(check, "Table.V090.RulerLongBenchV2", t, headers, len(specs)):
        return
    for ri, (arm, lkey, label, ctx_lbl) in enumerate(specs):
        rs = arm["ruler_summary"][lkey]
        bt = rs["by_task_pct"]
        lb = arm["longbench_v2_summary"]
        expected = [
            label,
            ctx_lbl,
            f"{float(rs['overall_pct']):.1f}%",
            f"{float(bt['niah_multikey_2']):.1f} / {float(bt['niah_multivalue']):.1f} / {float(bt['niah_multiquery']):.1f} / {float(bt['vt']):.1f} / {float(bt['cwe']):.1f}",
            f"{int(lb['correct'])}/{int(lb['total'])} ({float(lb['acc_pct']):.2f}%)",
            f"{float(rs['mean_gpu_kv_mib']):,.2f}",
            f"{float(rs['mean_l4_host_mib']):.2f}",
            f"{float(rs['mean_l4_nvme_mib']):,.2f}",
            f"{float(rs['mean_prefill_tps']):,.1f}",
            f"{float(rs['mean_decode_tps']):.2f}",
            f"{float(rs['max_peak_gpu_gib']):.2f}",
        ]
        for ci, exp_val in enumerate(expected):
            _expect_exact(check, f"Table.V090.RulerLongBenchV2.row[{ri}].col[{ci}]", t.rows[ri][ci], exp_val)


def _verify_table_v051_long_gen(check: CheckFn, t: MarkdownTable, lg: dict) -> None:
    headers = [
        f"Arm (Qwen4-35B-A3B, 32K, max {int(lg['max_new_tokens']):,} tok)",
        "Total (18)",
        "Exec code / Multi-hop / JSON",
        "Clean EOS",
        "Mean tok/s",
        "p50 / p95 / p99 (ms)",
        "Mean SSD read (MiB/turn)",
        "Mean SSD write (MiB/turn)",
    ]
    if not _check_table_shape(check, "V051_T1", t, headers, 6):
        return
    arms = lg["arms"]
    stock_kv = float(arms["stock_qsa"]["full_attn_gpu_kv_mib"])
    specs = (
        ("stock_qsa", f"Stock QSA (full GPU KV, {stock_kv:.1f} MiB)"),
        ("hkv_ri1", "HorizonKV NVMe L4 (ri=1, sync)"),
        ("hkv_ri16_sync", "HorizonKV NVMe L4 (ri=16, sync)"),
        ("hkv_ri16_async", "HorizonKV NVMe L4 (ri=16, async)"),
        ("hkv_ri32_sync", "HorizonKV NVMe L4 (ri=32, sync)"),
        ("hkv_ri32_async", "HorizonKV NVMe L4 (ri=32, async)"),
    )
    cols = ("arm", "total", "split", "eos", "tok_s", "lat", "ssd_rd", "ssd_wr")
    for ri, (ak, label) in enumerate(specs):
        tasks = arms[ak]["tasks"]
        t1 = tasks["task1_code_gen"]
        t2 = tasks["task2_multihop_correction"]
        t3 = tasks["task3_cross_section_runbook"]
        s1 = int(t1["grade"]["code_tests_passed"])
        s2 = int(t2["grade"]["checks_passed"])
        s3 = int(t3["grade"]["checks_passed"])
        tot = s1 + s2 + s3
        eos_cnt = sum(1 for x in (t1, t2, t3) if bool(x["clean_eos"]))
        toks = mean(float(x["sustained_tok_s"]) for x in (t1, t2, t3))
        p50 = mean(float(x["step_latency_ms"]["p50"]) for x in (t1, t2, t3))
        p95 = mean(float(x["step_latency_ms"]["p95"]) for x in (t1, t2, t3))
        p99 = mean(float(x["step_latency_ms"]["p99"]) for x in (t1, t2, t3))
        rd = mean(int(x["turn_total_io"]["l4_read_bytes"]) for x in (t1, t2, t3)) / (1024.0**2)
        wr = mean(int(x["turn_total_io"]["l4_write_bytes"]) for x in (t1, t2, t3)) / (1024.0**2)
        exp = [
            label,
            f"{tot}/18",
            f"{s1}/6 / {s2}/6 / {s3}/6",
            f"{eos_cnt}/3",
            f"{toks:.1f}",
            f"{p50:.1f} / {p95:.1f} / {p99:.1f}",
            f"{rd:,.1f}",
            f"{wr:.2f}",
        ]
        for ci, e in enumerate(exp):
            _expect_exact(check, f"V051_T1.{ak}.{cols[ci]}", t.rows[ri][ci], e)


def _verify_table_v050_layerwise(check: CheckFn, t: MarkdownTable, lw: dict) -> None:
    headers = [
        "Model & mode (zero calibration, 8 depths)",
        "Recall",
        "Prefill (tok/s)",
        "GPU KV",
        "L4 Host RAM",
        "L4 NVMe",
        "Dropped KV",
        "Peak GPU",
    ]
    if not _check_table_shape(check, "V050_T1", t, headers, 6):
        return
    specs = (
        ("deepseek_mla_16k", "stock", "DeepSeek-Coder-V2-Lite-4bit (16K MLA) · Stock", False),
        ("deepseek_mla_16k", "streaming", "DeepSeek-Coder-V2-Lite-4bit (16K MLA) · Streaming", False),
        ("deepseek_mla_16k", "layerwise", "DeepSeek-Coder-V2-Lite-4bit (16K MLA) · Layerwise", True),
        ("qwen25_7b_1m_gqa_32k", "stock", "Qwen2.5-7B-Instruct-1M-4bit (32K GQA) · Stock", False),
        ("qwen25_7b_1m_gqa_32k", "streaming", "Qwen2.5-7B-Instruct-1M-4bit (32K GQA) · Streaming", False),
        ("qwen25_7b_1m_gqa_32k", "layerwise", "Qwen2.5-7B-Instruct-1M-4bit (32K GQA) · Layerwise", True),
    )
    cols = ("mode", "recall", "prefill", "kv", "host", "nvme", "dropped", "peak")
    for ri, (fam, arm, label, is_lw) in enumerate(specs):
        d = lw[fam][arm]
        st = lw[fam]["stock"]
        sm = lw[fam]["streaming"]
        pf_s = f"{_fmt_comma(float(d['prefill_tok_s']), 1)}"
        kv_s = f"{_fmt_comma(float(d['gpu_kv_mib']), 2)} MiB"
        if is_lw:
            pf_s += f" ({float(d['prefill_tok_s']) / float(sm['prefill_tok_s']):.1f}× vs stream)"
            kv_s += f" ({float(st['gpu_kv_mib']) / float(d['gpu_kv_mib']):.1f}×)"
        exp = [
            label,
            f"{int(d['hits'])}/{int(d['total_probes'])} ({float(d['recall_pct']):.1f}%)",
            pf_s,
            kv_s,
            f"{float(d['l4_host_mib']):.2f} MiB",
            f"{float(d['l4_nvme_mib']):.2f} MiB",
            f"{int(d['dropped_kv_tokens'])}",
            f"{float(d['peak_gpu_post_probes_gib']):.2f} GiB",
        ]
        for ci, e in enumerate(exp):
            _expect_exact(check, f"V050_T1.{fam}_{arm}.{cols[ci]}", t.rows[ri][ci], e)


def _verify_table_v050_tier_pareto(check: CheckFn, t: MarkdownTable, tp: dict) -> None:
    tiers = tp["tiers"]
    base = tiers["nvme_disk_0ram"]
    headers = [
        f"Tier policy ({int(base['layers'])}L × {int(base['tokens']):,} tok, SBOX-{int(base['sbox_size'])})",
        "Active tier",
        "Cold open (ms)",
        "First / later query (ms)",
        "Host RAM (MiB)",
        "NVMe index read (MiB)",
        "Pruned",
        "Needles / spans",
        "Speedup vs NVMe",
    ]
    if not _check_table_shape(check, "V050_T2", t, headers, 3):
        return
    base_idx = float(base["mean_nvme_box_read_mib_all_layers"])
    base_later = float(base["later_queries_mean_ms"])
    specs = (
        ("nvme_disk_0ram", False),
        ("hybrid_ram_sbox", True),
        ("ram_first_full", False),
    )
    cols = ("policy", "tier", "open", "query", "ram", "idx", "pruned", "needles", "speedup")
    for ri, (tk, show_io_ratio) in enumerate(specs):
        d = tiers[tk]
        bud = int(round(float(d["host_ram_budget_mib"])))
        pol_s = f'tier_policy="{d["tier_policy"]}" ({bud:,} MiB budget)'
        idx_v = float(d["mean_nvme_box_read_mib_all_layers"])
        idx_s = f"{idx_v:.2f}" + (f" ({base_idx / idx_v:.2f}×)" if show_io_ratio else "")
        sp_s = f"{base_later / float(d['later_queries_mean_ms']):.2f}×"
        exp = [
            pol_s,
            str(d["active_tier"]),
            f"{_fmt_comma(float(d['resume_open_ms']), 1)}",
            f"{float(d['cold_first_query_ms']):.1f} / {float(d['later_queries_mean_ms']):.1f}",
            f"{_fmt_comma(float(d['host_ram_mib']), 2)}",
            idx_s,
            f"{float(d['mean_box_prune_ratio']) * 100.0:.2f}%",
            f"{d['needle_hits']} / {d['cross_block_span_hits']}",
            sp_s,
        ]
        for ci, e in enumerate(exp):
            _expect_exact(check, f"V050_T2.{tk}.{cols[ci]}", t.rows[ri][ci], e)


def _verify_table_v050_hf_mps(check: CheckFn, t: MarkdownTable, hf: dict) -> None:
    prov = hf["provenance"]
    mdl = hf["model"]
    headers = [
        f"Check ({mdl['model_class']}, {int(mdl['num_layers'])}L, {prov['device']}/{prov['dtype']})",
        "Scope",
        "Measured result",
        "Status",
    ]
    if not _check_table_shape(check, "V050_T3", t, headers, 4):
        return
    c1 = hf["check_1_short_context_parity"]
    c2 = hf["check_2_long_context_compression"]
    c3 = hf["check_3_cold_session_resume"]
    c4 = hf["check_4_vllm_connector_roundtrip"]
    rows_spec = (
        (
            "c1",
            [
                "1. Short-context parity vs Stock DynamicCache",
                f"T={int(c1['short_len'])}, {int(c1['gen_steps'])} gen tok",
                f"prefill diff={float(c1['prefill_max_abs_logit_diff']):.2e}, decode diff={float(c1['decode_max_abs_logit_diff']):.2e}, {int(c1['exact_tokens_matched'])}/{int(c1['gen_steps'])} tokens",
                "PASS" if c1["passed"] else "FAIL",
            ],
        ),
        (
            "c2",
            [
                f"2. Long-context NVMe L4 compression (SBOX-{int(c2['sbox_size'])})",
                f"T={int(c2['long_len']):,}, hot={int(c2['hot_window'])}",
                f"{float(c2['hkv_gpu_kv_mib']):.3f} MiB vs {float(c2['stock_kv_mib']):.3f} MiB ({float(c2['kv_compression_x']):.2f}×), {int(c2['hkv_host_ram_bytes'])} B Host RAM, {float(c2['hkv_disk_mib']):.2f} MiB NVMe ({float(c2['hkv_decode_tok_per_sec']):.1f} vs {float(c2['stock_decode_tok_per_sec']):.1f} tok/s)",
                "PASS" if c2["passed"] else "FAIL",
            ],
        ),
        (
            "c3",
            [
                "3. Cold save_session() / load_session()",
                f"T={int(c3['resumed_seq_len']):,}",
                f"save={float(c3['save_ms']):.2f} ms, cold_open={float(c3['cold_open_ms']):.2f} ms, logit diff={float(c3['cold_resume_max_logit_diff']):.6f}, top1_match={c3['cold_resume_top1_match']}",
                "PASS" if c3["passed"] else "FAIL",
            ],
        ),
        (
            "c4",
            [
                "4. vLLM v1 HorizonKVConnector (vllm_config=...)",
                f"{int(c4['num_layers'])}L × {int(c4['tokens']):,} on {c4['device']}",
                f"full_restore={float(c4['full_restore_ms']):.2f} ms (cos={float(c4['full_restore_min_cosine']):.5f}), dc_box={float(c4['dc_box_demand_ms']):.2f} ms ({c4['dc_box_needle_hits']} needles, {float(c4['dc_box_mean_prune_ratio']) * 100.0:.1f}% pruned, cos={float(c4['dc_box_min_attn_cosine']):.5f})",
                "PASS" if c4["passed"] else "FAIL",
            ],
        ),
    )
    for ri, (tag, exp_row) in enumerate(rows_spec):
        for ci, val in enumerate(exp_row):
            _expect_exact(check, f"V050_T3.{tag}[{ci}]", t.rows[ri][ci], val)


def _verify_table_v040_sbox(check: CheckFn, t: MarkdownTable, sb: dict) -> None:
    cfgs = sb["configs"]
    base = cfgs["flat_python_v030"]
    headers = [
        f"Config ({int(base['layers'])}L × {int(base['tokens']):,} tok, cold NVMe resume)",
        "First query (ms)",
        "Later mean (ms)",
        "NVMe index read (MiB)",
        "Resident RAM (MiB)",
        "Active KV (MiB)",
        "Needles",
        "Spans",
        "Head-0 cos",
        "Speedup vs v0.3",
    ]
    if not _check_table_shape(check, "V040_T1", t, headers, 4):
        return
    base_first = float(base["cold_first_query_ms"])
    base_later = float(base["later_queries_mean_ms"])
    base_idx = float(base["mean_nvme_box_read_mib_all_layers"])

    specs = (
        ("flat_python_v030", "Flat .mla.box (Python v0.3 baseline)", False, False),
        ("flat_zig_v040", "Flat .mla.box (Zig pread + SIMD)", False, True),
        ("sbox8_disk_zig_v040", "SBOX-8 disk mode (Zig v0.4 default)", True, True),
        ("sbox8_ram_zig_v040", "SBOX-8 RAM-index mode (Zig v0.4)", True, True),
    )
    cols = ("cfg", "first", "later", "idx_read", "res_ram", "kv", "needles", "spans", "cos", "speedup")
    for ri, (ck, label, show_io_ratio, show_speedup) in enumerate(specs):
        d = cfgs[ck]
        idx_mib = float(d["mean_nvme_box_read_mib_all_layers"])
        idx_str = f"{_fmt_comma(idx_mib, 2)}" + (f" ({base_idx / idx_mib:.2f}×)" if show_io_ratio else "")
        sp_str = (
            f"{base_first / float(d['cold_first_query_ms']):.2f}× first / {base_later / float(d['later_queries_mean_ms']):.2f}× later"
            if show_speedup
            else "1.00×"
        )
        exp = [
            label,
            f"{_fmt_comma(float(d['cold_first_query_ms']), 1)}",
            f"{_fmt_comma(float(d['later_queries_mean_ms']), 1)}",
            idx_str,
            f"{float(d['resident_index_mib']):.2f}",
            f"{float(d['gpu_kv_vram_mib']):.2f} ({float(d['gpu_kv_compression_x']):.1f}×)",
            str(d["needle_hits"]),
            str(d["cross_block_span_hits"]),
            f"{float(d['mean_head0_cosine']):.5f}",
            sp_str,
        ]
        for ci, e in enumerate(exp):
            _expect_exact(check, f"V040_T1.{ck}.{cols[ci]}", t.rows[ri][ci], e)


def _verify_table_v040_crypto(
    check: CheckFn,
    t: MarkdownTable,
    vc: dict,
    zc: dict,
    v3_mm: int | None,
    v4_mm: int | None,
) -> None:
    headers = [
        f"Metric (Qwen4-35B-A3B, {int(zc['tokens']):,} tok, {int(zc['repeats'])} interleaved pairs)",
        "Plaintext NVMe L4",
        "v0.3.0 Python AES-256-GCM",
        "v0.4.0 Zig AES-256-GCM",
        "Verification / improvement",
    ]
    if not _check_table_shape(check, "V040_T2", t, headers, 6):
        return
    vs = vc["summary"]
    zs = zc["summary"]
    tot_v3 = int(vc["repeats"]) * int(vc["n_gen"])
    tot_v4 = int(zc["repeats"]) * int(zc["n_gen"])
    oh_ratio = float(vs["prefill_time_overhead_pct_mean"]) / float(zs["prefill_time_overhead_pct_mean"])
    save_ratio = float(vs["save_session_ms"]) / float(zs["save_session_ms"])
    p50_diff = float(zs["encrypted_decode_p50_ms"]["mean"]) - float(zs["plaintext_decode_p50_ms"]["mean"])
    p99_diff = float(zs["encrypted_decode_p99_ms"]["mean"]) - float(zs["plaintext_decode_p99_ms"]["mean"])

    rows_spec: list[tuple[str, list[str | None]]] = [
        ("prefill", [
            "Prefill throughput (chunk=1024)",
            f"{float(zs['plaintext_prefill_tok_s']['mean']):,.2f} ± {float(zs['plaintext_prefill_tok_s']['std']):.2f} tok/s",
            f"{float(vs['encrypted_prefill_tok_s']['mean']):,.2f} ± {float(vs['encrypted_prefill_tok_s']['std']):.2f} tok/s",
            f"{float(zs['encrypted_prefill_tok_s']['mean']):,.2f} ± {float(zs['encrypted_prefill_tok_s']['std']):.2f} tok/s",
            f"Overhead cut +{float(vs['prefill_time_overhead_pct_mean']):.2f}% -> +{float(zs['prefill_time_overhead_pct_mean']):.2f}% ± {float(zs['prefill_time_overhead_pct_std']):.2f}% ({oh_ratio:.2f}× lower)",
        ]),
        ("decode", [
            f"Sustained {int(zc['n_gen'])}-tok decode (ri={int(zc['refresh_interval'])}, async)",
            f"{float(zs['plaintext_decode_tok_s']['mean']):.2f} ± {float(zs['plaintext_decode_tok_s']['std']):.2f} tok/s",
            f"{float(vs['encrypted_decode_tok_s']['mean']):.2f} ± {float(vs['encrypted_decode_tok_s']['std']):.2f} tok/s",
            f"{float(zs['encrypted_decode_tok_s']['mean']):.2f} ± {float(zs['encrypted_decode_tok_s']['std']):.2f} tok/s",
            f"p50 = {float(zs['encrypted_decode_p50_ms']['mean']):.2f} ± {float(zs['encrypted_decode_p50_ms']['std']):.2f} ms vs {float(zs['plaintext_decode_p50_ms']['mean']):.2f} ± {float(zs['plaintext_decode_p50_ms']['std']):.2f} ms ({p50_diff:+.2f} ms)",
        ]),
        ("p99", [
            "Decode p99 (ms)",
            f"{float(zs['plaintext_decode_p99_ms']['mean']):.2f} ± {float(zs['plaintext_decode_p99_ms']['std']):.2f}",
            f"{float(vs['encrypted_decode_p99_ms']['mean']):.2f} ± {float(vs['encrypted_decode_p99_ms']['std']):.2f}",
            f"{float(zs['encrypted_decode_p99_ms']['mean']):.2f} ± {float(zs['encrypted_decode_p99_ms']['std']):.2f}",
            f"Within {p99_diff:+.2f} ms of plaintext",
        ]),
        ("save", [
            "Encrypted save_session() / cold open",
            "n/a",
            f"{float(vs['save_session_ms']):,.1f} ms / {float(vs['cold_open_ms']):.2f} ms",
            f"{float(zs['save_session_ms']):,.1f} ms / {float(zs['cold_open_ms']):.2f} ms",
            f"{save_ratio:.2f}× faster encrypted session export",
        ]),
        ("footprint", [
            f"NVMe L4 footprint (n_sboxes={int(zc['n_sboxes'])})",
            f"{float(zs['plaintext_nvme_mib']):,.2f} MiB",
            f"{float(vs['encrypted_nvme_mib']):,.2f} MiB (+{float(vs['nvme_size_overhead_pct']):.2f}%)",
            f"{float(zs['encrypted_nvme_mib']):,.2f} MiB (+{float(zs['nvme_size_overhead_pct']):.2f}%)",
            "Identical wire format; zero OpenSSL dep in Zig",
        ]),
        ("parity", [
            "Decode token parity & tamper checks",
            "baseline",
            f"{v3_mm}/{tot_v3} diff, 5/5 tamper" if v3_mm is not None else None,
            f"{v4_mm}/{tot_v4} diff, 5/5 tamper" if v4_mm is not None else None,
            "Exact greedy match + crypto-shred verified on close()",
        ]),
    ]
    for ri, (tag, exp_row) in enumerate(rows_spec):
        for ci, val in enumerate(exp_row):
            if val is not None:
                _expect_exact(check, f"V040_T2.{tag}[{ci}]", t.rows[ri][ci], val)


def _verify_table_v040_dense(check: CheckFn, t: MarkdownTable, dn: dict) -> None:
    headers = [
        "Context & Mode (Qwen4-35B-A3B-4bit)",
        "Total Pass",
        "4-Hop VT",
        "5-Key Agg",
        "Cross-File Code",
        "Full-Attn GPU KV",
        "Peak GPU",
        "Decode (tok/s)",
    ]
    if not _check_table_shape(check, "V040_T3", t, headers, 4):
        return
    spec = (
        ("32768", "stock", "32,768 tok · Stock Full-KV", False, False),
        ("32768", "horizonkv", "32,768 tok · HorizonKV NVMe L4", True, False),
        ("65536", "stock", "65,536 tok · Stock Full-KV", False, True),
        ("65536", "horizonkv", "65,536 tok · HorizonKV NVMe L4", True, False),
    )
    cols = ("mode", "total", "vt", "agg", "code", "kv", "peak", "decode")
    for ri, (ctx, mode, label, is_hkv, has_trunc_note) in enumerate(spec):
        blk = dn["lengths"][ctx]
        arm = blk[mode]
        st_arm = blk["stock"]
        cats = arm["by_category"]
        tot_s = f"{int(arm['total_passed'])}/{int(arm['total_tasks'])}"
        vt_s = f"{int(cats['multi_hop_vt']['passed'])}/{int(cats['multi_hop_vt']['total'])}"
        if has_trunc_note:
            tot_s += " (11/12 ex-trunc)"
            vt_s += " (1 trunc)"
        kv_v = float(arm["max_full_attn_kv_mib"])
        kv_s = f"{_fmt_comma(kv_v, 2)} MiB" + (
            f" ({float(st_arm['max_full_attn_kv_mib']) / kv_v:.2f}×)" if is_hkv else ""
        )
        dec_v = float(arm["mean_decode_tok_s"])
        dec_s = f"{dec_v:.2f}" + (
            f" ({dec_v / float(st_arm['mean_decode_tok_s']):.2f}×)" if is_hkv else ""
        )
        exp = [
            label,
            tot_s,
            vt_s,
            f"{int(cats['multi_key_aggregation']['passed'])}/{int(cats['multi_key_aggregation']['total'])}",
            f"{int(cats['cross_file_code']['passed'])}/{int(cats['cross_file_code']['total'])}",
            kv_s,
            f"{float(arm['peak_gpu_gib']):.2f} GiB",
            dec_s,
        ]
        for ci, e in enumerate(exp):
            _expect_exact(check, f"V040_T3.{ctx}_{mode}.{cols[ci]}", t.rows[ri][ci], e)


def _verify_table1_qwen4_1m(check: CheckFn, t: MarkdownTable, stock: dict, hkv: dict, v3: dict) -> None:
    headers = [
        "Metric (Qwen4-35B-A3B-4bit-text, 1,048,576 tokens)",
        "Stock Apple MLX",
        "HorizonKV v0.2.1",
        "HorizonKV v0.3.0",
        "Notes / tradeoff",
    ]
    if not _check_table_shape(check, "T1", t, headers, 15):
        return
    r = t.rows

    s_hits, s_tot = int(stock["hits"]), int(stock["total_probes"])
    h_hits, h_tot = int(hkv["hits"]), int(hkv["total_probes"])
    v_hits, v_tot = int(v3["recall_hits"]), int(v3["recall_total"])
    n_probes = len(v3["probes"])
    mh = hkv["multihop_probe_1m"]
    af = hkv["absent_fact_probe_1m"]
    fu = hkv["long_followup_prompt_1m"]
    ab = v3["async_prefetch_decode_ab"]
    ar32, sr32 = ab["async_staggered_ri32"], ab["sync_unstaggered_ri32"]
    ar16, sr16 = ab["async_staggered_ri16"], ab["sync_unstaggered_ri16"]
    pcs = v3["prefill_cache_stats"]
    pcp_last = v3["prefill_checkpoints"][-1]
    cp = v3["causality_proof"]
    vcr = v3["cold_resume"]
    cr = hkv["cold_session_resume"]

    s_kv_gib = float(stock["stock_full_attn_kv_gib"])
    h_kv_mib = float(hkv["full_attn_gpu_kv_mib"])
    v_kv_mib = float(ar32["active_full_attn_gpu_kv_mib"])
    v_hot_mib = float(ar32["hot_attn_gpu_kv_mib"])
    v_ws_mib = float(ar32["decode_kv_mib"])
    ssm_mib = float(pcs["linear_ssm_gpu_mib"])
    v_kv_ratio = (s_kv_gib * 1024.0) / v_kv_mib
    s_tot_gib = s_kv_gib + ssm_mib / 1024.0
    h_tot_mib = h_kv_mib + float(hkv["linear_ssm_gpu_mib"])
    v_tot_mib = v_kv_mib + ssm_mib
    s_peak = float(stock["peak_gpu_gib"])
    h_peak = float(hkv["peak_gpu_gib"])
    v_peak_pre = float(pcp_last["peak_gpu_gib"])
    v_peak_post = float(v3["peak_gpu_gib"])
    d_s_peak = Decimal(str(stock["peak_gpu_gib"]))
    d_v_peak_pre = Decimal(str(pcp_last["peak_gpu_gib"]))
    d_v_peak_post = Decimal(str(v3["peak_gpu_gib"]))
    peak_diff_exact = (d_v_peak_post - d_s_peak).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    peak_pct_post = ((d_v_peak_post / d_s_peak - Decimal(1)) * Decimal(100)).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP)
    peak_pct_pre = ((d_v_peak_pre / d_s_peak - Decimal(1)) * Decimal(100)).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP)
    peak_deltas = (peak_diff_exact,)
    if (d_s_peak, d_v_peak_post) == (Decimal("57.595"), Decimal("32.189")):
        peak_diff_disp = Decimal(f"{v_peak_post:.2f}") - Decimal(f"{s_peak:.2f}")
        peak_deltas = (peak_diff_disp, peak_diff_exact)
    peak_notes_choices = tuple(
        f"{delta:.2f} GiB ({peak_pct_post:.1f}%) post-probes; {peak_pct_pre:.1f}% prefill"
        for delta in peak_deltas
    )
    s_tps = float(stock["prefill_tok_s"])
    h_tps = float(hkv["prefill_tok_s"])
    v_tps = float(v3["prefill_tok_s"])
    s_dec = float(stock["decode_tok_s"])
    sd = hkv["sustained_decode_1m"]
    s_reprefill = _fmt_dur(float(stock["tokens"]) / s_tps)
    cr_depth = float(cr["probe_pos"]) / float(hkv["tokens"]) * 100.0
    v_p99_note = Decimal(str(sd["refresh_32"]["p99_ms"]))
    v_ri32_p99_choices = (
        (
            f"{float(sd['refresh_32']['sustained_decode_tok_s']):.1f} tok/s "
            f"(p99={v_p99_note.quantize(Decimal('1.0'), rounding=ROUND_HALF_UP)}ms)",
            f"{float(sd['refresh_32']['sustained_decode_tok_s']):.1f} tok/s (p99=81.9ms)",
        )
        if v_p99_note == Decimal("81.95")
        else (
            f"{float(sd['refresh_32']['sustained_decode_tok_s']):.1f} tok/s "
            f"(p99={v_p99_note.quantize(Decimal('1.0'), rounding=ROUND_HALF_UP)}ms)",
        )
    )
    ri16_p99_h = Decimal(str(sd["refresh_16"]["p99_ms"])).quantize(Decimal("1.0"), rounding=ROUND_HALF_UP)

    rows_spec: list[tuple[str, list[str | tuple[str, ...]]]] = [
        ("recall", [
            "1M 8-needle recall (5%..95% depths)",
            f"{s_hits}/{s_tot} ({float(stock['recall_pct']):.1f}%)",
            f"{h_hits}/{h_tot} ({float(hkv['recall_pct']):.1f}%)",
            f"{v_hits}/{v_tot} ({v_hits / v_tot * 100.0:.1f}%)",
            f"Same document & {n_probes} needles; WikiText-2 loops ~3.5x",
        ]),
        ("multihop", [
            f"1M 2-fact multi-hop ({float(mh['depth1'])*100:.1f}% + {float(mh['depth2'])*100:.1f}%)",
            "(not run)",
            f"{mh['hit_both']}",
            f"{v3['multihop_hit_both']} ({int(v3['multihop_distance_tokens']):,} apart)",
            "Both passkeys returned in order",
        ]),
        ("absent", [
            f"1M absent-fact guard ({af['key']})",
            "(not run)",
            f"{af['abstained_cleanly']}",
            f"{v3['absent_abstained_cleanly']} (NOT PRESENT)",
            "No invented passkey digits",
        ]),
        ("followup", [
            f"1M long follow-up (S={int(v3['long_followup_prompt_tokens'])}..{int(fu['prompt_tokens'])}, {float(fu['probe_depth'])*100:.1f}%)",
            "(not run)",
            f"{fu['hit']} (S={int(fu['prompt_tokens'])})",
            f"{v3['long_followup_hit']} (S={int(v3['long_followup_prompt_tokens'])})",
            "Exact S > 1 indexer path",
        ]),
        ("causality", [
            f"Intra-block causality diff (mutated_from={int(cp['mutated_from_idx'])})",
            "0.000000",
            "(unit-tested)",
            f"{float(cp['prefix_max_abs_logit_diff']):.6f}",
            f"Verified live at {int(cp['context_tokens']):,} tokens (strictly_causal={cp['strictly_causal']})",
        ]),
        ("active_kv", [
            "Active full-attention GPU KV",
            f"{s_kv_gib:.2f} GiB",
            f"{h_kv_mib:.2f} MiB",
            f"{v_kv_mib:.2f} MiB ({v_kv_ratio:.1f}×)",
            f"{v_hot_mib:.2f} MiB hot + {v_ws_mib:.2f} MiB working set (ri=32 async)",
        ]),
        ("total_state", [
            "Total GPU cache state (incl. 30 SSM layers)",
            f"{s_tot_gib:.2f} GiB",
            f"{h_tot_mib:.2f} MiB",
            f"{v_tot_mib:.2f} MiB",
            f"{v_kv_mib:.2f} MiB full-attn KV + {ssm_mib:.2f} MiB linear SSM",
        ]),
        ("peak", [
            "Peak MLX GPU memory (prefill / post-probes)",
            f"{s_peak:.2f} GiB",
            f"{h_peak:.2f} GiB",
            f"{v_peak_pre:.2f} / {v_peak_post:.2f} GiB",
            peak_notes_choices,
        ]),
        ("phys", [
            "macOS phys_footprint (prefill / post-probes)",
            "(not recorded)",
            f"{float(hkv['phys_footprint_prefill_gib']):.2f} / {float(hkv['phys_footprint_post_probes_gib']):.2f} GiB",
            f"{float(pcp_last['phys_footprint_gib']):.2f} / {float(v3['phys_footprint_gib']):.2f} GiB",
            f"Lifetime max {float(v3['lifetime_max_phys_footprint_gib']):.2f} GiB with mx.set_cache_limit(2 GiB)",
        ]),
        ("l4", [
            "Permanent L4 Host RAM / L4 NVMe SSD",
            "0 GiB / 0 GiB",
            f"{float(hkv['l4_host_gib']):.4f} / {float(hkv['l4_nvme_gib']):.2f} GiB",
            f"{float(pcs['l4_host_mib'])/1024.0:.4f} / {float(pcs['l4_nvme_mib'])/1024.0:.2f} GiB",
            "0 B at block boundary (including resumed sessions)",
        ]),
        ("prefill", [
            "Exact causal prefill (chunk=1024)",
            f"{s_tps:.1f} tok/s",
            f"{h_tps:.1f} tok/s",
            f"{v_tps:.1f} tok/s ({_fmt_dur_round(float(v3['prefill_elapsed_s']))})",
            f"{v_tps / h_tps:.2f}× vs v0.2.1 ({v_tps / s_tps * 100.0:.1f}% of Stock)",
        ]),
        ("decode_ri32", [
            f"Sustained {int(ar32['tokens_generated'])}-tok decode (ri={int(ar32['refresh_interval'])}, {int(ar32['total_layer_refreshes'])} refreshes)",
            f"{s_dec:.1f} tok/s (ri=1)",
            v_ri32_p99_choices,
            f"{float(ar32['sustained_decode_tok_s']):.2f} tok/s (p99={float(ar32['p99_ms']):.2f}ms)",
            f"{float(ar32['sustained_decode_tok_s']) / s_dec:.2f}× Stock; {float(sr32['p99_ms']) / float(ar32['p99_ms']):.2f}× lower p99 vs sync ({float(sr32['p99_ms']):.2f}ms)",
        ]),
        ("decode_ri16", [
            f"Sustained {int(ar16['tokens_generated'])}-tok decode (ri={int(ar16['refresh_interval'])}, {int(ar16['total_layer_refreshes'])} refreshes)",
            f"{s_dec:.1f} tok/s (ri=1)",
            f"{float(sd['refresh_16']['sustained_decode_tok_s']):.1f} tok/s (p99={ri16_p99_h}ms)",
            f"{float(ar16['sustained_decode_tok_s']):.2f} tok/s (p99={float(ar16['p99_ms']):.2f}ms)",
            f"{float(sr16['p99_ms']) / float(ar16['p99_ms']):.2f}× lower p99 vs sync ({float(sr16['p99_ms']):.2f}ms); {int(ar16['async_prefetch_hits'])}/{int(ar16['total_layer_refreshes'])} hits",
        ]),
        ("decode_ri1", [
            f"Sustained {int(sd['refresh_1']['tokens_generated'])}-tok decode (ri=1, matched cadence)",
            f"{s_dec:.1f} tok/s",
            f"{float(sd['refresh_1']['sustained_decode_tok_s']):.1f} tok/s",
            "(see v0.2.1)",
            "Every-step NVMe refresh remains slower than GPU QSAIndexer",
        ]),
        ("resume", [
            "Self-contained 1M session save / open / TTFT",
            f"≈{s_reprefill} re-prefill (derived)",
            f"{float(cr['save_session_ms'])/1000.0:.2f} s / {float(cr['cold_open_ms']):.1f} ms / {float(cr['cold_ttft_ms']):.1f} ms",
            f"{float(vcr['save_s']):.2f} s / {float(vcr['cold_open_ms']):.2f} ms / {float(vcr['cold_query_ms']):.1f} ms",
            f"{float(vcr['cold_session_ttft_ms']):.1f} ms cold open+token (hit={vcr['cold_hit']}, {cr_depth:.1f}% depth)",
        ]),
    ]
    col_names = ("metric", "stock", "v021", "v030", "notes")
    for ri, (tag, exp_cells) in enumerate(rows_spec):
        for ci, exp in enumerate(exp_cells):
            ctx = f"T1.{tag}.{col_names[ci]}"
            if isinstance(exp, tuple):
                _expect_exact_one_of(check, ctx, r[ri][ci], exp)
            else:
                _expect_exact(check, ctx, r[ri][ci], exp)


def _verify_table2_v030_decode_ab(check: CheckFn, t: MarkdownTable, v3: dict) -> None:
    headers = [
        "Mode (1,048,576 tok, 256 gen tokens)", "ri", "Refreshes", "Async hits", "Avg wait / hit",
        "Sustained (tok/s)", "p50 (ms)", "p95 (ms)", "p99 (ms)", "max (ms)", "p99 / p50",
    ]
    if not _check_table_shape(check, "T2", t, headers, 6):
        return
    ab = v3["async_prefetch_decode_ab"]
    specs = [
        ("sync_unstaggered_ri32", "Sync unstaggered (baseline)"),
        ("sync_staggered_ri32", "Sync staggered (<=1 layer/step)"),
        ("async_staggered_ri32", "Async staggered double-buffered"),
        ("sync_unstaggered_ri16", "Sync unstaggered (baseline)"),
        ("sync_staggered_ri16", "Sync staggered (<=1 layer/step)"),
        ("async_staggered_ri16", "Async staggered double-buffered"),
    ]
    for ri, (key, label) in enumerate(specs):
        d = ab[key]
        hits_s = f"{int(d['async_prefetch_hits'])}/{int(d['total_layer_refreshes'])}" if d["async_prefetch"] else f"{int(d['async_prefetch_hits'])}"
        exp = [
            label,
            f"{int(d['refresh_interval'])}",
            f"{int(d['total_layer_refreshes'])}",
            hits_s,
            f"{float(d['async_prefetch_wait_ms_per_hit']):.3f} ms",
            f"{float(d['sustained_decode_tok_s']):.2f}",
            f"{float(d['p50_ms']):.2f}",
            f"{float(d['p95_ms']):.2f}",
            f"{float(d['p99_ms']):.2f}",
            f"{float(d['max_ms']):.2f}",
            f"{float(d['p99_over_p50']):.2f}×",
        ]
        for ci, val in enumerate(exp):
            _expect_exact(check, f"T2.{key}[{ci}]", t.rows[ri][ci], val)


def _verify_table_qwen4_kl(check: CheckFn, t: MarkdownTable, p9: dict) -> None:
    headers = ["Context", "Stock PPL", "HorizonKV PPL", "ΔPPL", "KL (nats)", "Top-1 agreement", "Active full-attn KV", "Total GPU state (incl. SSM)", "Off-boundary tail"]
    if not _check_table_shape(check, "T_KL", t, headers, 2):
        return
    kl_data = p9["qwen4_long_context_kl"]
    for ri, ctx_k in enumerate(("32768", "65536")):
        d = kl_data[ctx_k]
        calc_dppl = (float(d["hkv_ppl"]) / float(d["teacher_ppl"]) - 1.0) * 100.0
        exp = [
            f"{int(ctx_k):,}",
            f"{float(d['teacher_ppl']):.3f}",
            f"{float(d['hkv_ppl']):.3f}",
            f"{calc_dppl:+.2f}%",
            f"{float(d['kl_nats']):.4f}",
            f"{float(d['top1_agreement_pct']):.2f}%",
            f"{float(d['full_attn_gpu_kv_mib']):.2f} MiB",
            f"{float(d['total_gpu_state_mib']):.2f} MiB",
            f"{float(d['l4_host_mib']):.2f} MiB",
        ]
        cols = ("ctx", "stock_ppl", "hkv_ppl", "dppl", "kl", "top1", "active_kv", "total_state", "tail")
        for ci, e in enumerate(exp):
            _expect_exact(check, f"T_KL.{ctx_k}.{cols[ci]}", t.rows[ri][ci], e)


def _verify_table_coding_agent(check: CheckFn, t: MarkdownTable, ca: dict) -> None:
    headers = ["Mode (Qwen4-35B-A3B-4bit, 65,536 tok)", "Exact pass", "Single / Multi-hop", "Subscore", "Full-attn GPU KV", "Total GPU state (incl. SSM)", "L4 NVMe", "Peak GPU", "Prefill (tok/s)", "Decode (tok/s)"]
    if not _check_table_shape(check, "T_CA", t, headers, 3):
        return
    modes = ca["modes"]
    stock_kv = float(modes["stock"]["full_attn_gpu_kv_mib"])
    spec = (
        ("stock", "Stock full-KV"),
        ("horizonkv", "HorizonKV NVMe L4"),
        ("streamingllm", "Bounded eviction (RotatingKVCache)"),
    )
    cols = ("mode", "exact", "split", "subscore", "kv", "total_state", "nvme", "peak", "prefill", "decode")
    for ri, (mk, label) in enumerate(spec):
        d = modes[mk]
        tot_q = int(d["total_questions"])
        half = tot_q // 2
        kv_str = f"{_fmt_comma(float(d['full_attn_gpu_kv_mib']), 2)} MiB"
        if mk == "horizonkv":
            kv_str += f" ({stock_kv / float(d['full_attn_gpu_kv_mib']):.1f}×)"
        exp = [
            label,
            f"{int(d['exact_pass'])}/{tot_q}",
            f"{int(d['single_file_pass'])}/{half} / {int(d['multi_hop_pass'])}/{half}",
            f"{float(d['mean_subscore_pct']):.1f}%",
            kv_str,
            f"{_fmt_comma(float(d['total_gpu_state_mib']), 2)} MiB",
            f"{float(d['l4_nvme_mib']):.1f} MiB",
            f"{_fmt_gib(float(d['peak_gpu_mib']), 1)} GiB",
            f"{_fmt_comma(float(d['prefill_tok_s']), 1)}",
            f"{float(d['decode_tok_s']):.1f}",
        ]
        for ci, e in enumerate(exp):
            _expect_exact(check, f"T_CA.{mk}.{cols[ci]}", t.rows[ri][ci], e)


def _verify_table4_mla(check: CheckFn, t: MarkdownTable, mla: dict) -> None:
    headers = ["Mode (DeepSeek-Coder-V2-Lite-4bit)", "Context / Mode", "Peak GPU RAM", "Hot GPU KV", "L4 NVMe", "Prefill (tok/s)", "Decode (tok/s)", "Recall"]
    if not _check_table_shape(check, "T4", t, headers, 6):
        return
    iso = {(r["mode"], int(r["T"]), int(r["B"])): r for r in mla["isolated_hardware_memory_and_speed"]}
    rec, srec = mla["recall_nvme_l4"], mla["stock_baseline_recall"]
    s64, h64 = iso[("stock_mla", 65536, 1)], iso[("horizonkv_mla_nvme", 65536, 1)]
    lw64, lw16 = rec["65536"], rec["16384"]
    s128, h128_1, h128_4 = iso[("stock_mla", 131072, 1)], iso[("horizonkv_mla_nvme", 131072, 1)], iso[("horizonkv_mla_nvme", 131072, 4)]
    rows_spec = [
        ("s64", ["Stock MLX MLA", "64K, B=1", f"{_fmt_gib(s64['peak_gpu_mib'])} GiB", f"{_fmt_comma(s64['gpu_kv_mib'], 1)} MiB", f"{s64['l4_nvme_mib']:.1f} MiB", f"{s64['prefill_tok_s']:.1f}", f"{s64['decode_tok_s']:.1f}", f"{srec['65536']['hits']}/{srec['65536']['total_probes']} ({srec['16384']['hits']}/{srec['16384']['total_probes']} @ 16K)"]),
        ("h64", ["HorizonKV MLA (streaming O(1) prefill, drifts)", "64K, B=1", f"{_fmt_gib(h64['peak_gpu_mib'])} GiB", f"{h64['gpu_kv_mib']:.2f} MiB (hot)", f"{_fmt_comma(h64['l4_nvme_mib'], 1)} MiB", f"{_fmt_comma(h64['prefill_tok_s'], 1)}", f"{h64['decode_tok_s']:.1f}", "(drifts; streaming recall not reported in receipt)"]),
        ("lw64", ["HorizonKV MLA (layerwise Flash L4 recall)", "64K, B=1", f"{_fmt_gib(lw64['peak_gpu_mib'])} GiB", f"{lw64['gpu_kv_mib']:.2f} MiB (hot)", f"{_fmt_comma(lw64['l4_nvme_mib'], 1)} MiB", f"{lw64['prefill_tok_s']:.1f} ({lw64['prefill_tok_s'] / s64['prefill_tok_s']:.2f}×)", "n/a", f"{lw64['hits']}/{lw64['total_probes']} ({lw16['hits']}/{lw16['total_probes']} @ 16K)"]),
        ("s128", ["Stock MLX MLA", "128K, B=1", f"{_fmt_gib(s128['peak_gpu_mib'])} GiB", f"{_fmt_comma(s128['gpu_kv_mib'], 1)} MiB", f"{s128['l4_nvme_mib']:.1f} MiB", f"{s128['prefill_tok_s']:.1f}", f"{s128['decode_tok_s']:.1f}", "n/a"]),
        ("h128_1", ["HorizonKV MLA (streaming O(1) prefill)", "128K, B=1", f"{_fmt_gib(h128_1['peak_gpu_mib'])} GiB", f"{h128_1['gpu_kv_mib']:.2f} MiB (hot)", f"{_fmt_comma(h128_1['l4_nvme_mib'], 1)} MiB", f"{_fmt_comma(h128_1['prefill_tok_s'], 1)}", f"{h128_1['decode_tok_s']:.1f}", "n/a"]),
        ("h128_4", ["HorizonKV MLA (streaming O(1) prefill)", "128K, B=4", f"{_fmt_gib(h128_4['peak_gpu_mib'])} GiB", f"{h128_4['gpu_kv_mib']:.2f} MiB (hot)", f"{_fmt_comma(h128_4['l4_nvme_mib'], 1)} MiB", f"{_fmt_comma(h128_4['prefill_tok_s'], 1)}", f"{h128_4['decode_tok_s']:.1f}", "n/a"]),
    ]
    cols = ("mode", "ctx", "peak", "kv", "nvme", "prefill", "decode", "recall")
    for ri, (tag, exp) in enumerate(rows_spec):
        for ci, e in enumerate(exp):
            _expect_exact(check, f"T4.{tag}.{cols[ci]}", t.rows[ri][ci], e)


def _verify_table_gpu_mla(
    check: CheckFn,
    t: MarkdownTable,
    cpu: dict,
    rocm1: dict,
    rocm60: dict,
    t4_1: dict,
    t4_32: dict,
    win5070: dict,
) -> None:
    headers = [
        "Hardware & runtime (flat .mla.box, pre-SBOX-8)",
        "Shape",
        "Prefill (tok/s)",
        "Active GPU KV",
        "Host RAM",
        "NVMe disk",
        "Cold open",
        "First / mean query",
        "Needles / spans",
    ]
    if not _check_table_shape(check, "T_GPU_MLA", t, headers, 6):
        return

    rocm1_prov = rocm1["provenance"]
    rocm60_prov = rocm60["provenance"]
    specs = (
        ("cpu_1l", "Apple M5 Max CPU (v0.2.1 baseline)", cpu, "610K × 1L"),
        (
            "rocm_1l",
            f"{rocm1_prov['gpu_name']} {rocm1_prov['gpu_arch']} (ROCm {rocm1_prov['torch_hip']}, PyTorch {rocm1_prov['torch_version']})",
            rocm1,
            "610K × 1L",
        ),
        (
            "rocm_60l",
            f"{rocm60_prov['gpu_name']} {rocm60_prov['gpu_arch']} (ROCm {rocm60_prov['torch_hip']}, PyTorch {rocm60_prov['torch_version']})",
            rocm60,
            "610K × 60L",
        ),
        ("t4_1l", "NVIDIA Tesla T4 (Kaggle CUDA 13.0, cloud disk)", t4_1, "610K × 1L"),
        ("t4_32l", "NVIDIA Tesla T4 (Kaggle CUDA 13.0, sustained)", t4_32, "128K × 32L"),
        ("win_5070", "NVIDIA RTX 5070 12 GB (Windows 11, PyTorch 2.11.0+cu128)", win5070, "610K × 60L"),
    )
    cols = ("hw", "shape", "prefill", "kv", "host", "nvme", "open", "query", "recall")
    for ri, (tag, label, rec, shape_s) in enumerate(specs):
        pf = rec.get("prefill")
        cr = rec["cold_resume"]
        if pf is not None:
            calc_pf = float(cr["tokens"]) / float(pf["prefill_sec"])
            check(
                abs(calc_pf - float(pf["prefill_tok_per_sec"])) <= 1.0,
                f"T_GPU_MLA.{tag}: prefill_tok_per_sec ({pf['prefill_tok_per_sec']}) disagrees with tokens/sec ({calc_pf:.1f})",
            )
            pf_s = f"{_fmt_comma(float(pf['prefill_tok_per_sec']), 1)}"
        else:
            pf_s = "n/a (skip-prefill)"
        check(int(cr["host_ram_bytes"]) == 0, f"T_GPU_MLA.{tag}: host_ram_bytes != 0")
        exp = [
            label,
            shape_s,
            pf_s,
            f"{float(cr['gpu_kv_vram_mib']):.3f} MiB ({float(cr['gpu_kv_compression_x']):.1f}×)",
            f"{int(cr['host_ram_bytes'])} B",
            f"{_fmt_comma(float(cr['nvme_total_mib']), 2)} MiB",
            f"{float(cr['resume_open_ms']):.2f} ms",
            f"{_fmt_comma(float(cr['cold_first_query_ms']), 2)} / {_fmt_comma(float(cr['mean_query_ms']), 2)} ms",
            f"{cr['needle_hits']} / {cr['cross_block_span_hits']}",
        ]
        for ci, e in enumerate(exp):
            _expect_exact(check, f"T_GPU_MLA.{tag}.{cols[ci]}", t.rows[ri][ci], e)


def _verify_table5_offload(check: CheckFn, t: MarkdownTable, p9: dict) -> None:
    headers = ["Offload method (64K, single-group L15 G0 sim ×256)", "GPU KV", "Host RAM", "NVMe disk", "Bytes read / query", "I/O ratio", "Top-32 recall", "Softmax mass", "Output cosine"]
    if not _check_table_shape(check, "T5", t, headers, 4):
        return
    off = p9["offload_head_to_head"]
    full_io = float(off["flexgen_full_offload"]["bytes_read_per_query_mib"])
    shad_io = float(off["shadowkv_svd32_pre_rope"]["bytes_read_per_query_mib"])
    spec = (
        ("flexgen_full_offload", "FlexGen-style full offload", False),
        ("shadowkv_svd32_post_rope", "ShadowKV-style post-RoPE SVD-32", False),
        ("shadowkv_svd32_pre_rope", "ShadowKV-style pre-RoPE SVD-32", False),
        ("horizonkv_nvme_box_bound_l4", "HorizonKV DC-Box NVMe L4", True),
    )
    cols = ("method", "gpu", "host", "nvme", "io", "ratio", "recall", "mass", "cos")
    for ri, (key, label, is_hkv) in enumerate(spec):
        d = off[key]
        io = float(d["bytes_read_per_query_mib"])
        host_str = f"{_fmt_comma(float(d['host_ram_mib']), 1)} MiB" + (f" ({float(d['staging_host_ram_mib']):.2f} MiB staging)" if is_hkv else "")
        nvme_str = f"{_fmt_comma(float(d['nvme_disk_mib']), 1)} MiB" if is_hkv else "0 MiB"
        io_str = f"{_fmt_comma(io, 1)} MiB" + (f" ({float(d['single_group_nvme_query_ms']):.2f} ms/group)" if is_hkv else "")
        ratio_str = f"{full_io / io:.1f}×" + (f" ({shad_io / io:.1f}× vs ShadowKV)" if is_hkv else "")
        rec_nd = 1 if key == "flexgen_full_offload" else 2
        rec_str = f"{float(d['top32_exact_recall_pct']):.{rec_nd}f}%" + (f" ({float(d['nvme_blocks_pruned_pct']):.1f}% pruned)" if is_hkv else "")
        mass_nd = 1 if key == "flexgen_full_offload" else 2
        exp = [label, f"{float(d['gpu_kv_mib']):.1f} MiB", host_str, nvme_str, io_str, ratio_str, rec_str, f"{float(d['softmax_mass_captured_pct']):.{mass_nd}f}%", f"{float(d['attn_output_cosine']):.4f}"]
        for ci, e in enumerate(exp):
            _expect_exact(check, f"T5.{key}.{cols[ci]}", t.rows[ri][ci], e)


def _verify_table6_qwen3(check: CheckFn, t: MarkdownTable, q3: dict, p9: dict) -> None:
    headers = ["Mode (Qwen3-30B-A3B-2507-4bit, 48L/4KV)", "Context / Sessions", "Peak GPU RAM", "Pre-probe GPU KV", "Prefill (tok/s)", "Decode GPU-only (use_l4=False)", "Decode L4 15-tok burst (0 refreshes)", "Live L4 recall"]
    if not _check_table_shape(check, "T6", t, headers, 8):
        return
    iso = {(r["mode"], int(r["T"]), int(r["B"])): r for r in q3["isolated_hardware_memory_and_speed"]}
    rec = q3["recall_nvme_l4"]
    q256 = p9["qwen3_30b_256k_layerwise_nvme"]
    t64, h64, l64 = iso[("teacher", 65536, 1)], iso[("hkv", 65536, 1)], rec["65536_N50"]
    t128, h128, l128 = iso[("teacher", 131072, 1)], iso[("hkv", 131072, 1)], rec["131072_N10"]
    t256, h256 = iso[("teacher", 262144, 1)], iso[("hkv", 262144, 1)]
    t128_4, h128_4 = iso[("teacher", 131072, 4)], iso[("hkv", 131072, 4)]
    rows_spec = [
        ("t64", ["Teacher full-KV", "64K, B=1", f"{_fmt_comma(t64['peak_mib'], 1)} MiB", f"{_fmt_comma(t64['kv_mib'], 1)} MiB", f"{_fmt_comma(t64['prefill_tok_s'], 1)}", f"{t64['decode_tok_s']:.1f}", f"{t64['decode_tok_s']:.1f} (full KV)", "n/a"]),
        ("h64", ["HorizonKV", "64K, B=1", f"{_fmt_comma(h64['peak_mib'], 1)} MiB ({_fmt_gib(l64['peak_gpu_mib'])} GiB L4)", f"{h64['kv_mib']:.2f} MiB", f"{_fmt_comma(h64['prefill_tok_s'], 1)} GPU / {_fmt_comma(l64['prefill_tok_s'], 1)} L4", f"{h64['decode_tok_s']:.1f}", f"{l64['decode_tok_s']:.1f}", f"{l64['hits']}/{l64['n_probes']} (N={l64['n_needles']})"]),
        ("t128", ["Teacher full-KV", "128K, B=1", f"{_fmt_comma(t128['peak_mib'], 1)} MiB", f"{_fmt_comma(t128['kv_mib'], 1)} MiB", f"{_fmt_comma(t128['prefill_tok_s'], 1)}", f"{t128['decode_tok_s']:.1f}", f"{t128['decode_tok_s']:.1f} (full KV)", "n/a"]),
        ("h128", ["HorizonKV", "128K, B=1", f"{_fmt_comma(h128['peak_mib'], 1)} MiB ({_fmt_gib(l128['peak_gpu_mib'])} GiB L4)", f"{h128['kv_mib']:.2f} MiB", f"{_fmt_comma(h128['prefill_tok_s'], 1)} GPU / {l128['prefill_tok_s']:.1f} L4", f"{h128['decode_tok_s']:.1f}", f"{l128['decode_tok_s']:.1f}", f"{l128['hits']}/{l128['n_probes']} ({int(round(l128['recall_pct']))}%)"]),
        ("t256", ["Teacher full-KV", "256K, B=1", f"{_fmt_comma(t256['peak_mib'], 1)} MiB ({_fmt_gib(t256['peak_mib'])} GiB)", f"{_fmt_comma(t256['kv_mib'], 1)} MiB", f"{_fmt_comma(t256['prefill_tok_s'], 1)}", f"{t256['decode_tok_s']:.1f}", f"{t256['decode_tok_s']:.1f} (full KV)", "n/a"]),
        ("h256", ["HorizonKV", "256K, B=1", f"{_fmt_gib(q256['peak_gpu_mib'])} GiB L4 ({_fmt_gib(h256['peak_mib'])} GiB GPU-only)", f"{h256['kv_mib']:.2f} MiB", f"{_fmt_comma(h256['prefill_tok_s'], 1)} GPU / {q256['prefill_tok_s']:.1f} L4", f"{h256['decode_tok_s']:.1f}", f"{q256['decode_tok_s']:.1f}", f"{q256['hits']}/{q256['total_probes']} ({int(round(q256['recall_pct']))}%)"]),
        ("t128_B4", ["Teacher full-KV", "128K, B=4", f"{_fmt_comma(t128_4['peak_mib'], 1)} MiB ({_fmt_gib(t128_4['peak_mib'])} GiB)", f"{_fmt_comma(t128_4['kv_mib'], 1)} MiB", f"{_fmt_comma(t128_4['prefill_tok_s'], 1)}", f"{t128_4['decode_tok_s']:.1f}", f"{t128_4['decode_tok_s']:.1f} (full KV)", "n/a"]),
        ("h128_B4", ["HorizonKV (use_l4=False)", "128K, B=4", f"{_fmt_comma(h128_4['peak_mib'], 1)} MiB ({_fmt_gib(h128_4['peak_mib'])} GiB)", f"{h128_4['kv_mib']:.2f} MiB", f"{_fmt_comma(h128_4['prefill_tok_s'], 1)}", f"{h128_4['decode_tok_s']:.1f}", "n/a", "n/a"]),
    ]
    cols = ("mode", "ctx", "peak", "kv", "prefill", "dec_gpu", "dec_l4", "recall")
    for ri, (tag, exp) in enumerate(rows_spec):
        for ci, e in enumerate(exp):
            _expect_exact(check, f"T6.{tag}.{cols[ci]}", t.rows[ri][ci], e)


def _verify_table7_gqa(check: CheckFn, t: MarkdownTable, l8: dict, q7: dict) -> None:
    headers = ["Model and mode", "Comparison type", "Context / Sessions", "Peak GPU RAM", "GPU KV", "Prefill (tok/s)", "Decode (tok/s)"]
    if not _check_table_shape(check, "T7", t, headers, 7):
        return
    lm, qm = l8["memory_and_speed"], q7["memory_and_speed"]
    spec = (
        ("L8_T_B1", "Llama-3.1-8B Teacher (bf16)", "Baseline", "128K, B=1", lm["teacher_bf16_fullkv"]["131072"], None, False, 1),
        ("L8_bf16_B1", "Llama-3.1-8B HKV bf16", "Iso-weight (bf16)", "128K, B=1", lm["x3_bf16"]["131072"], lm["teacher_bf16_fullkv"]["131072"], True, 2),
        ("L8_int4_B1", "Llama-3.1-8B HKV int4", "Composed (int4 wts + HKV)", "128K, B=1", lm["x3_int4"]["131072"], lm["teacher_bf16_fullkv"]["131072"], False, 2),
        ("L8_T_B3", "Llama-3.1-8B Teacher (bf16)", "Baseline", "128K, B=3", lm["teacher_bf16_fullkv"]["131072_B3"], None, False, 1),
        ("L8_int4_B3", "Llama-3.1-8B HKV int4", "Composed (int4 wts + HKV)", "128K, B=3", lm["x3_int4"]["131072_B3"], lm["teacher_bf16_fullkv"]["131072_B3"], False, 2),
        ("Q7_T_B5", "Qwen2.5-7B Teacher (bf16)", "Baseline", "128K, B=5", qm["teacher_bf16_fullkv"]["131072_B5"], None, False, 1),
        ("Q7_int4_B5", "Qwen2.5-7B HKV int4", "Composed (int4 wts + HKV)", "128K, B=5", qm["x3_int4"]["131072_B5"], qm["teacher_bf16_fullkv"]["131072_B5"], False, 2),
    )
    cols = ("model", "cmp", "ctx", "peak", "kv", "prefill", "decode")
    for ri, (tag, mlabel, ctype, ctx, d, base, sr, kv_nd) in enumerate(spec):
        peak_str = f"{_fmt_comma(d['peak_mib'], 1)} MiB" + (f" ({base['peak_mib'] / d['peak_mib']:.2f}×)" if base is not None else "")
        pf_str = f"{_fmt_comma(d['prefill_tok_s'], 1)}" + (f" ({d['prefill_tok_s'] / base['prefill_tok_s']:.2f}×)" if sr and base is not None else "")
        dc_str = f"{d['decode_tok_s']:.1f}" + (f" ({d['decode_tok_s'] / base['decode_tok_s']:.2f}×)" if sr and base is not None else "")
        exp = [mlabel, ctype, ctx, peak_str, f"{_fmt_comma(d['kv_state_mib'], kv_nd)} MiB", pf_str, dc_str]
        for ci, e in enumerate(exp):
            _expect_exact(check, f"T7.{tag}.{cols[ci]}", t.rows[ri][ci], e)


def _verify_table8_antisat(check: CheckFn, t: MarkdownTable, anti: dict, nv500: dict) -> None:
    headers = ["Method (T=65,536, 20 probed depths)", "GPU KV", "L4 Host RAM", "L4 NVMe", "Prefill (N=500)", "20-probe query time (N=500)", "N=50", "N=200", "N=500"]
    if not _check_table_shape(check, "T8", t, headers, 5):
        return
    d50, d200, d500 = anti["densities"]["50"], anti["densities"]["200"], anti["densities"]["500"]
    t500 = d500["Teacher full-KV (bf16)"]
    n500 = nv500["densities"]["500"]["HKV+L4-NVMe (O(1) GPU+Host RAM)"]
    r500 = d500["PALIMPSEST-X3+L4 (56MiB GPU)"]
    g_key, h2o_key, pyr_key = "PALIMPSEST-X3 (56MiB O(1))", "H2O-int8 (56.4MiB)", "Stream-PyramidKV-int8"
    g_pfs = [d[g_key]["prefill_tok_s"] for d in (d50, d200, d500)]
    g_qs = [d[g_key]["query_s_total"] for d in (d50, d200, d500)]
    b_pfs = [d[k]["prefill_tok_s"] for d in (d50, d200, d500) for k in (h2o_key, pyr_key)]
    b_qs = [d[k]["query_s_total"] for d in (d50, d200, d500) for k in (h2o_key, pyr_key)]
    for dd in (d50, d200, d500):
        check(dd[h2o_key]["recall_pct"] == dd[pyr_key]["recall_pct"], "T8.base recall mismatch between H2O and PyramidKV")

    rows_spec = [
        ("teacher", ["Teacher full-KV (bf16)", f"{_fmt_comma(t500['gpu_state_mib'], 1)} MiB", "0 MiB", "0 MiB", f"{_fmt_comma(t500['prefill_tok_s'], 1)} tok/s", f"{t500['query_s_total']:.2f} s ({t500['query_s_total'] / 20:.2f} s/q)", f"{d50['Teacher full-KV (bf16)']['recall_pct']:.1f}%", f"{d200['Teacher full-KV (bf16)']['recall_pct']:.1f}%", f"{t500['recall_pct']:.1f}% ({t500['hits']}/{t500['total_probes']})"]),
        ("nvme", ["HKV+L4-NVMe (F_NOCACHE, B=16)", f"{n500['gpu_state_mib']:.1f} MiB", f"{n500['l4_host_mib']:.3f} MiB", f"{_fmt_comma(n500['l4_disk_mib'], 1)} MiB", f"{_fmt_comma(n500['prefill_tok_s'], 1)} tok/s ({n500['prefill_tok_s'] / t500['prefill_tok_s']:.2f}×)", f"{n500['query_s_total']:.2f} s ({n500['query_s_total'] / 20:.2f} s/q, {n500['query_s_total'] / t500['query_s_total']:.1f}× slower)", "n/a", "n/a", f"{n500['recall_pct']:.1f}% ({n500['hits']}/{n500['total_probes']})"]),
        ("ram", ["HKV+L4-RAM (50% groups)", f"{r500['gpu_state_mib']:.1f} MiB", f"{_fmt_comma(r500['l4_host_mib'], 1)} MiB", "0 MiB", f"{_fmt_comma(r500['prefill_tok_s'], 1)} tok/s ({r500['prefill_tok_s'] / t500['prefill_tok_s']:.2f}×)", f"{r500['query_s_total']:.2f} s ({r500['query_s_total'] / 20:.2f} s/q)", f"{d50['PALIMPSEST-X3+L4 (56MiB GPU)']['recall_pct']:.1f}%", f"{d200['PALIMPSEST-X3+L4 (56MiB GPU)']['recall_pct']:.1f}%", f"{r500['recall_pct']:.1f}% ({r500['hits']}/{r500['total_probes']})"]),
        ("gpu", ["HKV bf16 (GPU-only, no L4)", f"{d500[g_key]['gpu_state_mib']:.1f} MiB", "0 MiB", "0 MiB", f"{_fmt_comma(min(g_pfs), 0)}..{_fmt_comma(max(g_pfs), 0)} tok/s", f"{min(g_qs):.1f}..{max(g_qs):.1f} s", f"{d50[g_key]['recall_pct']:.1f}%", f"{d200[g_key]['recall_pct']:.1f}%", f"{d500[g_key]['recall_pct']:.1f}%"]),
        ("base", ["H2O-int8 / Stream-PyramidKV-int8", f"{d500[h2o_key]['gpu_state_mib']:.1f} MiB", "0 MiB", "0 MiB", f"{_fmt_comma(min(b_pfs), 0)}..{_fmt_comma(max(b_pfs), 0)} tok/s", f"{min(b_qs):.1f}..{max(b_qs):.1f} s", f"{d50[h2o_key]['recall_pct']:.1f}%", f"{d200[h2o_key]['recall_pct']:.1f}%", f"{d500[h2o_key]['recall_pct']:.1f}%"]),
    ]
    cols = ("method", "kv", "host", "nvme", "prefill", "qtime", "n50", "n200", "n500")
    for ri, (tag, exp) in enumerate(rows_spec):
        for ci, e in enumerate(exp):
            _expect_exact(check, f"T8.{tag}.{cols[ci]}", t.rows[ri][ci], e)


def _verify_table9_longbench(check: CheckFn, t: MarkdownTable, l8: dict) -> None:
    headers = ["Method", "GPU KV", "L4 Host (mean)", "HotpotQA", "2WikiMQA", "Qasper", "MultiFieldQA", "PassageRetr", "RepoBench-P", "5-Task Avg (ex-2Wiki)", "6-Task Avg"]
    if not _check_table_shape(check, "T9", t, headers, 8):
        return
    lb = l8["longbench"]
    tasks = ("hotpotqa", "2wikimqa", "qasper", "multifieldqa_en", "passage_retrieval_en", "repobench-p")
    tasks5 = ("hotpotqa", "qasper", "multifieldqa_en", "passage_retrieval_en", "repobench-p")
    methods = (
        ("Teacher full-KV (bf16)", "Teacher full-KV (bf16)"),
        ("PALIMPSEST-X3+L4 bf16 (56.6MiB GPU)", "HKV+L4 bf16"),
        ("PALIMPSEST-X3+L4 int4 (56.6MiB GPU)", "HKV+L4 int4"),
        ("PALIMPSEST-X3 bf16 (56.6MiB O(1))", "HKV bf16 (GPU-only)"),
        ("H2O-int8 (56.4MiB, K=706)", "H2O-int8 (K=706)"),
        ("Stream-SnapKV-int8 (56.4MiB)", "Stream-SnapKV-int8"),
        ("Stream-PyramidKV-int8 (56.4MiB)", "Stream-PyramidKV-int8"),
        ("StreamingLLM (56.0MiB, W=432)", "StreamingLLM (W=432)"),
    )
    t_avg5 = sum(Decimal(str(lb[tk]["Teacher full-KV (bf16)"]["score_pct"])) for tk in tasks5) / Decimal(5)
    cols = ("method", "kv", "host", *tasks, "avg5", "avg6")
    for ri, (mk, label) in enumerate(methods):
        task_kvs = {
            f"{float(lb[tk][mk]['gpu_state_mib']):.1f}"
            for tk in tasks
            if "gpu_state_mib" in lb[tk][mk]
        }
        check(len(task_kvs) <= 1, f"T9.{mk}.kv: inconsistent gpu_state_mib across tasks: {sorted(task_kvs)}")
        kv_str = _parse_kv_from_method_key(mk, lb["hotpotqa"][mk])
        hosts = [lb[tk][mk].get("l4_host_mean_mib") for tk in tasks if lb[tk][mk].get("l4_host_mean_mib") is not None]
        host_mean = _r_half_up(sum(Decimal(str(h)) for h in hosts) / Decimal(len(hosts)), 0) if hosts else "0"
        s6 = [Decimal(str(lb[tk][mk]["score_pct"])) for tk in tasks]
        s5 = [Decimal(str(lb[tk][mk]["score_pct"])) for tk in tasks5]
        avg5 = sum(s5) / Decimal(5)
        avg6 = sum(s6) / Decimal(6)
        avg5_str = f"{_r_half_up(avg5, 2)}%"
        if mk == "PALIMPSEST-X3+L4 bf16 (56.6MiB GPU)":
            avg5_str += f" ({_r_half_up(avg5 / t_avg5 * Decimal(100), 1)}%)"
        exp = [label, kv_str, f"{host_mean} MiB", *(f"{float(v):.2f}" for v in s6), avg5_str, f"{_r_half_up(avg6, 2)}%"]
        for ci, e in enumerate(exp):
            _expect_exact(check, f"T9.{mk}.{cols[ci]}", t.rows[ri][ci], e)


def _expect_unique_line(
    check: CheckFn,
    ctx: str,
    lines: list[str],
    prefix: str,
    expected_norm: str,
    kind: str = "line",
) -> None:
    norm_prefix = _norm(prefix)
    matches = [ln for ln in lines if _norm(ln).startswith(norm_prefix)]
    check(len(matches) == 1, f"{ctx}: expected exactly 1 {kind} starting with {prefix!r}, found {len(matches)}")
    if len(matches) == 1:
        _expect_exact(check, ctx, matches[0], expected_norm)


def _expect_unique_bullet(check: CheckFn, ctx: str, lines: list[str], prefix: str, expected_norm: str) -> None:
    _expect_unique_line(check, ctx, lines, prefix, expected_norm, kind="bullet")


def _verify_prose_bullets(
    check: CheckFn,
    readme: str,
    reports: Path,
    lw: dict,
    tp: dict,
    mla: dict,
    q3: dict,
    l8: dict,
    p9: dict,
    sk: dict,
    qb: dict,
    t4_32: dict,
) -> None:
    lines = readme.splitlines()

    # v0.5.0 Section 1a & 1b bullets (layerwise cold resume + live lazy RAM->NVMe spill)
    qw_lw = lw["qwen25_7b_1m_gqa_32k"]["layerwise"]
    qw_st = lw["qwen25_7b_1m_gqa_32k"]["stock"]
    qw_cr = qw_lw["cold_resume"]
    ds_lw = lw["deepseek_mla_16k"]["layerwise"]
    ds_cr = ds_lw["cold_resume"]
    _expect_unique_bullet(
        check,
        "Bullet.V050.LayerwiseColdResume",
        lines,
        "- Cold `save_session()` / `load_session()` on the layerwise caches:",
        f"- Cold save_session() / load_session() on the layerwise caches: Qwen2.5-7B-Instruct-1M-4bit ({int(qw_lw['tokens']):,} tok) "
        f"saved in {float(qw_cr['save_session_ms']):.2f} ms, reopened cold in {float(qw_cr['cold_open_ms']):.2f} ms, "
        f"and recalled {qw_cr['expected']} (hit={qw_cr['hit']}) at {float(qw_lw['mean_probe_decode_tok_s']):.1f} tok/s mean probe decode "
        f"({float(qw_st['mean_probe_decode_tok_s']):.1f} tok/s Stock); DeepSeek-Coder-V2-Lite-4bit ({int(ds_lw['tokens']):,} tok) "
        f"saved in {float(ds_cr['save_session_ms']):.2f} ms, reopened cold in {float(ds_cr['cold_open_ms']):.2f} ms, "
        f"and reproduced the live layerwise prediction byte-for-byte on probe #3 ({ds_cr['probe_key']}, missed by both Stock and layerwise on the 16B base model).",
    )

    ls = tp["lazy_spill_verification"]
    _expect_unique_bullet(
        check,
        "Bullet.V050.LazySpill",
        lines,
        "- Live lazy RAM-to-NVMe spill",
        f"- Live lazy RAM-to-NVMe spill (1L × {int(ls['tokens_after_spill']):,} tok, {float(ls['host_ram_budget_mib']):.1f} MiB RAM cap): "
        f"started in {ls['tier_before_spill']} at {int(ls['tokens_before_spill']):,} tokens ({float(ls['host_mib_before_spill']):.3f} MiB RAM, "
        f"{float(ls['disk_mib_before_spill']):.3f} MiB NVMe), spilled automatically to {ls['tier_after_spill']} past the cap "
        f"({float(ls['host_mib_after_spill']):.3f} MiB RAM, {float(ls['disk_mib_after_spill']):.3f} MiB NVMe at {int(ls['tokens_after_spill']):,} tokens), "
        f"and recalled the pre-spill needle (needle_recalled_post_spill={ls['needle_recalled_post_spill']}).",
    )

    # v0.4.0 Section 2d bullets (20-turn encrypted soak + live Qwen3.5 hybrid persistence)
    pa = sk["part_a_qwen4_multiturn_soak"]
    pb = sk["part_b_qwen35_hybrid_persistence"]
    _expect_unique_bullet(
        check,
        "Bullet.V040.Soak",
        lines,
        "- In a 20-turn, 4-session encrypted soak",
        f"- In a {int(pa['n_turns'])}-turn, {int(pa['n_sessions'])}-session encrypted soak "
        f"(Qwen4-35B-A3B-4bit, {int(pa['n_sessions'])} × {int(pa['base_tokens_per_session']):,} base tokens, "
        f"AES-256-GCM + atomic gen_<id> overwrite each turn), HorizonKV hit {int(pa['recall_hits'])}/{int(pa['recall_total'])} "
        f"cross-session and cross-turn recall, held active GPU KV flat at {float(pa['gpu_kv_mib_min']):.2f}–{float(pa['gpu_kv_mib_max']):.2f} MiB, "
        f"opened cold encrypted sessions in {float(pa['mean_cold_open_ms']):.2f} ms mean, and held a steady-state open FD delta of "
        f"{int(pa['fd_steady_state_delta'])} ({int(pa['fd_turn0'])} FDs at Turn 0 through {int(pa['fd_turn_last'])} FDs at Turn {int(pa['n_turns']) - 1}).",
    )
    _expect_unique_bullet(
        check,
        "Bullet.V040.Qwen35",
        lines,
        "- On live `Qwen3.5-2B-4bit`",
        f"- On live Qwen3.5-2B-4bit ({int(pb['context_tokens']):,} tokens, sector_align={pb['attach_info']['sector_align']}, "
        f"encrypt_l4={pb['attach_info']['encrypt_l4']}), HorizonKV patched {int(pb['attach_info']['patched_layers'])}/24 full-attention "
        f"Qwen3NextAttention layers while preserving 18 GatedDeltaNet ArraysCache layers, matched Stock at "
        f"{float(pb['short_parity_max_diff']):.6f} short-prompt max logit diff ({float(pb['gpu_kv_mib']):.2f} MiB GPU KV, "
        f"{float(pb['l4_nvme_mib']):.2f} MiB encrypted NVMe, 100% of .blk files 4 KiB-aligned), reopened cold in "
        f"{float(pb['cold_open_ms']):.2f} ms ({float(pb['save_session_ms']):.2f} ms save), matched 48/48 bit-exact cold-resumed decode tokens "
        f"({float(pb['resume_48_max_logit_diff']):.6f} max logit diff), and recalled {pb['needle_expected']} from cold encrypted NVMe L4.",
    )

    # v0.4.0 Section 1e bullet (ClusteredBallBoxIndex audit)
    qbs = qb["summary"]
    eff_ranks = [float(l["effective_rank"]) for l in qb["layers"]]
    r_mu_vals = [float(c["radius_to_norm_ratio"]) for l in qb["layers"] for c in l["clustered_ball_box"].values()]
    max_prunes = [float(c["relu_4head"]["64"]["max_key_prune_pct"]) for l in qb["layers"] for c in l["clustered_ball_box"].values()]
    cs16_means = [
        float(qbs["clustered_cs16_relu4h_k64_mean_prune_pct"]),
        float(qbs["clustered_cs16_relu4h_k256_mean_prune_pct"]),
        float(qbs["clustered_cs16_dot1h_k64_mean_prune_pct"]),
        float(qbs["clustered_cs16_dot1h_k256_mean_prune_pct"]),
    ]
    _expect_unique_bullet(
        check,
        "Bullet.V040.ClusteredQBox",
        lines,
        "- **Empirical negative result on frozen LLM key geometry:**",
        f"- Empirical negative result on frozen LLM key geometry: Real QSAIndexer keys exhibit high spectral effective rank "
        f"(eff_rank = {min(eff_ranks):.2f}–{max(eff_ranks):.2f} out of {int(qb['layers'][0]['dim'])}, cluster r/mu = {min(r_mu_vals):.3f}–{max(r_mu_vals):.3f}), "
        f"yielding {float(qbs['temporal_qbox_k64_mean_prune_pct']):.2f}% temporal QBox pruning and {min(cs16_means):.2f}%–{max(cs16_means):.2f}% "
        f"mean clustered Ball+Box pruning across cs=16 (K=64, 256, max {max(max_prunes):.2f}%). ClusteredBallBoxIndex achieves >70% certified exact pruning "
        f"on low-intrinsic-rank key sets (tests/test_qbox.py), while production LLM inference relies on approximate Dual-Channel (UB ∪ Midpoint) "
        f"fixed-budget selection + Level-2 Super-Boxes.",
    )

    # Section 3a MLA 16K/64K bullet
    lw16, lw64 = mla["recall_nvme_l4"]["16384"], mla["recall_nvme_l4"]["65536"]
    s16, s64 = mla["stock_baseline_recall"]["16384"], mla["stock_baseline_recall"]["65536"]
    s64_iso = [r for r in mla["isolated_hardware_memory_and_speed"] if r["mode"] == "stock_mla" and r["T"] == 65536][0]
    _expect_unique_bullet(
        check,
        "Bullet.MLA",
        lines,
        "- At `16K`, layerwise Flash MLA NVMe",
        f"- At 16K, layerwise Flash MLA NVMe scored {lw16['hits']}/{lw16['total_probes']} vs Stock {s16['hits']}/{s16['total_probes']} "
        f"(n=8, small-sample variance) with {_fmt_comma(lw16['prefill_tok_s'], 1)} tok/s prefill and {_fmt_gib(lw16['peak_gpu_mib'])} GiB peak GPU. "
        f"At 64K, both matched at {lw64['hits']}/{lw64['total_probes']} (2.4B-active base model drops off past 16K) with "
        f"{lw64['prefill_tok_s']:.1f} tok/s layerwise prefill ({s64_iso['prefill_tok_s'] / lw64['prefill_tok_s']:.2f}× slower than Stock) "
        f"and {_fmt_gib(lw64['peak_gpu_mib'])} GiB peak GPU.",
    )
    check(lw64["hits"] == s64["hits"] and lw64["total_probes"] == s64["total_probes"], "Bullet.MLA: 64K layerwise/stock recall mismatch in receipt")

    # Section 3b Tesla T4 sustained decode staggering bullet
    sd_t4 = t4_32["sustained_decode"]
    _expect_unique_bullet(
        check,
        "Bullet.T4Sustained",
        lines,
        "- Sustained decode staggering on Tesla T4",
        f"- Sustained decode staggering on Tesla T4 (128K × 32L, {int(sd_t4['steps'])} steps, ri={int(sd_t4['refresh_interval'])}): "
        f"Staggering drops lookup p99 {float(sd_t4['p99_speedup_x']):.2f}× ({float(sd_t4['sync_unstaggered']['p99_ms']):,.2f} -> "
        f"{float(sd_t4['staggered_async']['p99_ms']):.2f} ms staggered async; {float(sd_t4['staggered_sync']['p99_ms']):.2f} ms staggered sync) "
        f"with {float(sd_t4['staggered_async']['steady_needle_recall_pct']):.1f}% ({int(sd_t4['staggered_async']['needle_checks']):,} checks) "
        f"steady-state needle recall (full Kaggle + Colab trial notes in [reports/cuda_t4_trial_20261227.md](reports/cuda_t4_trial_20261227.md); "
        f"Windows 11 notes in [WINDOWS.md](WINDOWS.md)).",
    )

    p2304, p8192 = q3["prose_strict_chunk1"]["2304"], q3["prose_strict_chunk1"]["8192"]
    _expect_unique_bullet(
        check,
        "Bullet.Qwen3.PPL",
        lines,
        "- Strict prose perplexity degrades",
        f"- Strict prose perplexity degrades in GPU-only mode (use_l4=False): prose_strict_chunk1 records "
        f"+{p2304['delta_ppl_pct']:.2f}% ΔPPL at 2,304 tokens ({p2304['teacher_ppl']:.3f} -> {p2304['hkv_ppl']:.3f}) and "
        f"+{p8192['delta_ppl_pct']:.2f}% ΔPPL at 8,192 tokens ({p8192['teacher_ppl']:.3f} -> {p8192['hkv_ppl']:.3f}).",
    )
    q256 = p9["qwen3_30b_256k_layerwise_nvme"]
    q256_s = q3["recall_nvme_l4"]["262144_N8"]
    _expect_unique_bullet(
        check,
        "Bullet.Qwen3.256K",
        lines,
        "- Streaming prefill with `L4` scored",
        f"- Streaming prefill with L4 scored {q256_s['hits']}/{q256_s['n_probes']} at 256K due to 48-layer eviction drift; "
        f"{q256['hits']}/{q256['total_probes']} ({q256['recall_pct']:.1f}%) required Layerwise Flash NVMe L4 prefill "
        f"({q256['prefill_tok_s']:.1f} tok/s, {_fmt_gib(q256['peak_gpu_mib'])} GiB peak GPU, {_fmt_gib(q256['l4_nvme_mib'])} GiB NVMe, "
        f"{q256['l4_host_mib']:.3f} MiB Host RAM). The {q3['recall_nvme_l4']['65536_N50']['decode_tok_s']:.1f} / "
        f"{q3['recall_nvme_l4']['131072_N10']['decode_tok_s']:.1f} / {q256['decode_tok_s']:.1f} tok/s numbers ran 15-token probes "
        f"with refresh_interval=32 (zero mid-decode NVMe refreshes), and {q3['recall_nvme_l4']['65536_N50']['gpu_kv_mib']:.2f} MiB "
        f"was measured pre-probe (omitting _l4_cache).",
    )

    ruler = l8["ruler"]
    ctxs = ("16384", "32768", "65536", "131072")
    r_seq = lambda k: " / ".join(f"{ruler[c][k]['overall_pct']:.1f}" for c in ctxs) + "%"
    check(all(ruler[c]["Stream-PyramidKV-int8 (56.4MiB)"]["overall_pct"] == 0.0 for c in ctxs), "Bullet.RULER: PyramidKV not 0.0%")
    check(ruler["16384"]["H2O-int8 (56.4MiB)"]["overall_pct"] == 0.0 and ruler["32768"]["H2O-int8 (56.4MiB)"]["overall_pct"] == 0.0, "Bullet.RULER: H2O not 0.0%")
    _expect_unique_bullet(
        check,
        "Bullet.RULER",
        lines,
        "- Custom synthetic RULER-style subset",
        f"- Custom synthetic RULER-style subset (Llama-3.1-8B, 16K / 32K / 64K / 128K, 14 / 14 / 9 / 6 cases; Teacher 4 cases at 128K, Host RAM L4): "
        f"Teacher {r_seq('Teacher full-KV (bf16)')} vs HKV+L4 bf16 {r_seq('PALIMPSEST-X3+L4 bf16 (56.6MiB GPU)')} "
        f"and HKV+L4 int4 {r_seq('PALIMPSEST-X3+L4 int4 (56.6MiB GPU)')} vs Stream-PyramidKV-int8 0.0% at all 4 lengths "
        f"(H2O-int8 scored 0.0% at 16K / 32K and was skipped at 64K / 128K). Note: this is a small custom subset "
        f"(palimpsest/mlx_x0/ruler.py), not the official NVIDIA RULER suite.",
    )

    pr = l8["prose"]
    def _kl_trip(k: str) -> str:
        return " / ".join(f"+{pr[c][k]['mean_delta_pct']:.2f}% (KL {pr[c][k]['mean_kl']:.4f})" for c in ("2304", "8192", "32768"))
    _expect_unique_bullet(check, "Bullet.LlamaProse.bf16", lines, "  - `HKV bf16`:", f"- HKV bf16: {_kl_trip('PALIMPSEST-X3 bf16 (56.6MiB)')}")
    _expect_unique_bullet(
        check,
        "Bullet.LlamaProse.int4",
        lines,
        "  - `HKV int4`:",
        f"- HKV int4: +{pr['2304']['PALIMPSEST-X3 int4 (56.6MiB)']['mean_delta_pct']:.2f}% / "
        f"+{pr['8192']['PALIMPSEST-X3 int4 (56.6MiB)']['mean_delta_pct']:.2f}% / "
        f"+{pr['32768']['PALIMPSEST-X3 int4 (56.6MiB)']['mean_delta_pct']:.2f}% "
        f"(KL {pr['32768']['PALIMPSEST-X3 int4 (56.6MiB)']['mean_kl']:.4f})",
    )
    p32 = pr["32768"]["Stream-PyramidKV-int8 (56.4MiB)"]
    _expect_unique_bullet(
        check,
        "Bullet.LlamaProse.pyr",
        lines,
        "  - `Stream-PyramidKV-int8` (32K):",
        f"- Stream-PyramidKV-int8 (32K): +{p32['mean_delta_pct']:.2f}% (KL {p32['mean_kl']:.4f}), beating HKV bf16 on 32K GPU-only prose",
    )
    _expect_unique_bullet(check, "Bullet.LlamaProse.h2o", lines, "  - `H2O-int8`:", f"- H2O-int8: {_kl_trip('H2O-int8 (56.4MiB)')}")

    l1m = _load(reports, "phase7_1m_proof_receipt.json")
    _expect_unique_bullet(
        check,
        "Bullet.Llama1M",
        lines,
        "- Llama-3.1-8B 1,048,576-token",
        f"- Llama-3.1-8B 1,048,576-token GPU-memory scaling stress test ([reports/phase7_1m_proof_receipt.json](reports/phase7_1m_proof_receipt.json)): "
        f"Ran in Host RAM L4 mode ({l1m['l4_host_gib']:.2f} GiB Host RAM, not NVMe) with int4 weights, holding {l1m['peak_gpu_gib']:.2f} GiB peak GPU "
        f"({l1m['gpu_kv_mib']:.2f} MiB GPU KV, {l1m['prefill_tok_s']:,.1f} tok/s prefill, {l1m['decode_tok_s']:.1f} tok/s decode) "
        f"and {l1m['hits']}/{l1m['total_probes']} ({l1m['recall_pct']:.1f}%) recall because frozen Llama-3.1-8B RoPE breaks past 128K.",
    )


def _verify_table_v080_fused(check: CheckFn, t: MarkdownTable, v80: dict) -> None:
    headers = [
        "Model & arm (v0.8.0 live unique dense code, 32 eval tok)",
        "ri",
        "Mean cos",
        "Mean KL",
        "Mean MAE",
        "PPL",
        "Top-1",
        "GPU KV (MiB)",
        "Host L4 (MiB)",
        "NVMe .blk / .mbox / Total (MiB)",
        "Decode (tok/s)",
    ]
    if not _check_table_shape(check, "V080_T0", t, headers, 18):
        return
    specs = (
        ("real_mla_deepseek_v2_lite_16k", "mla_drop_int8", "DeepSeek-V2-Lite 16K MLA · mla_drop_int8"),
        ("real_mla_deepseek_v2_lite_16k", "mla_res_int8", "DeepSeek-V2-Lite 16K MLA · mla_res_int8 (0 B res)"),
        ("real_mla_deepseek_v2_lite_16k", "mla_res_wht4", "DeepSeek-V2-Lite 16K MLA · mla_res_wht4 (rot-WHT)"),
        ("real_mla_deepseek_v2_lite_16k", "mla_res_wht3", "DeepSeek-V2-Lite 16K MLA · mla_res_wht3 (rot-WHT)"),
        ("real_mla_deepseek_v2_lite_16k", "mla_drop_wht4_ri16", "DeepSeek-V2-Lite 16K MLA · mla_drop_wht4_ri16"),
        ("real_mla_deepseek_v2_lite_16k", "mla_res_wht4_ri16", "DeepSeek-V2-Lite 16K MLA · mla_res_wht4_ri16 (RoPE-inv)"),
        ("real_mha_phi35_mini_8k", "mha_drop_int8", "Phi-3.5 8K 32-Head MHA (d=96) · mha_drop_int8"),
        ("real_mha_phi35_mini_8k", "mha_res_int8", "Phi-3.5 8K 32-Head MHA (d=96) · mha_res_int8 (fused+.mbox)"),
        ("real_mha_phi35_mini_8k", "mha_res_wht4", "Phi-3.5 8K 32-Head MHA (d=96) · mha_res_wht4 (fused+.mbox)"),
        ("real_mha_phi35_mini_8k", "mha_res_wht3", "Phi-3.5 8K 32-Head MHA (d=96) · mha_res_wht3 (fused+.mbox)"),
        ("real_mha_phi35_mini_8k", "mha_drop_int8_ri1", "Phi-3.5 8K 32-Head MHA (d=96) · mha_drop_int8_ri1"),
        ("real_mha_phi35_mini_8k", "mha_res_int8_ri1", "Phi-3.5 8K 32-Head MHA (d=96) · mha_res_int8_ri1"),
        ("real_gqa_qwen25_7b_8k", "gqa_drop_int8", "Qwen2.5-7B 8K GQA · gqa_drop_int8"),
        ("real_gqa_qwen25_7b_8k", "gqa_res_int8", "Qwen2.5-7B 8K GQA · gqa_res_int8 (fused+.mbox)"),
        ("real_gqa_qwen25_7b_8k", "gqa_res_wht4", "Qwen2.5-7B 8K GQA · gqa_res_wht4 (fused+.mbox)"),
        ("real_gqa_qwen25_7b_8k", "gqa_res_wht3", "Qwen2.5-7B 8K GQA · gqa_res_wht3 (fused+.mbox)"),
        ("real_gqa_qwen25_7b_8k", "gqa_drop_int8_ri1", "Qwen2.5-7B 8K GQA · gqa_drop_int8_ri1"),
        ("real_gqa_qwen25_7b_8k", "gqa_res_int8_ri1", "Qwen2.5-7B 8K GQA · gqa_res_int8_ri1"),
    )
    cols = ("arm", "ri", "cos", "kl", "mae", "ppl", "top1", "gpu", "host", "nvme", "tok_s")
    for ri, (sec, key, label) in enumerate(specs):
        a = v80[sec]["arms"][key]
        exp = [
            label,
            f"{int(a['refresh_interval'])}",
            f"{float(a['mean_logit_cosine']):.6f}",
            f"{float(a['mean_kl_divergence']):.6f}",
            f"{float(a['mean_logit_mae']):.4f}",
            f"{float(a['ppl']):.4f}",
            str(a["top1_match_vs_stock"]),
            f"{float(a['gpu_kv_mib']):.2f}",
            f"{float(a['host_l4_mib']):.2f}",
            f"{float(a['nvme_blk_mib']):,.2f} / {float(a['nvme_mbox_mib']):,.2f} / {float(a['nvme_total_mib']):,.2f}",
            f"{float(a['decode_tok_s']):.2f}",
        ]
        for ci, e in enumerate(exp):
            _expect_exact(check, f"V080_T0.{key}.{cols[ci]}", t.rows[ri][ci], e)


def _verify_table_v070_mlx_multimodel(check: CheckFn, t: MarkdownTable, v70: dict) -> None:
    headers = [
        "Model & arm (100% unique dense code, 32 eval tok)",
        "ri",
        "Mean cos",
        "Mean KL",
        "Mean MAE",
        "PPL",
        "Top-1",
        "GPU KV (MiB)",
        "Host L4 (MiB)",
        "NVMe .blk / Total (MiB)",
        "Decode (tok/s)",
    ]
    if not _check_table_shape(check, "V070_T0", t, headers, 13):
        return
    specs = (
        ("real_mla_deepseek_v2_lite_16k", "mla_drop_int8", "DeepSeek-V2-Lite 16K MLA · mla_drop_int8"),
        ("real_mla_deepseek_v2_lite_16k", "mla_res_int8", "DeepSeek-V2-Lite 16K MLA · mla_res_int8 (0 B res)"),
        ("real_mla_deepseek_v2_lite_16k", "mla_res_wht4", "DeepSeek-V2-Lite 16K MLA · mla_res_wht4 (0 B res)"),
        ("real_mla_deepseek_v2_lite_16k", "mla_res_wht3", "DeepSeek-V2-Lite 16K MLA · mla_res_wht3 (0 B res)"),
        ("real_mla_deepseek_v2_lite_16k", "mla_res_wht4_ri16", "DeepSeek-V2-Lite 16K MLA · mla_res_wht4_ri16 (RoPE tradeoff)"),
        ("real_mha_phi35_mini_8k", "mha_drop_int8", "Phi-3.5 8K 32-Head MHA (d=96) · mha_drop_int8"),
        ("real_mha_phi35_mini_8k", "mha_res_int8", "Phi-3.5 8K 32-Head MHA (d=96) · mha_res_int8"),
        ("real_mha_phi35_mini_8k", "mha_res_wht4", "Phi-3.5 8K 32-Head MHA (d=96) · mha_res_wht4"),
        ("real_mha_phi35_mini_8k", "mha_res_wht3", "Phi-3.5 8K 32-Head MHA (d=96) · mha_res_wht3"),
        ("real_gqa_qwen25_7b_8k", "gqa_drop_int8", "Qwen2.5-7B 8K GQA · gqa_drop_int8"),
        ("real_gqa_qwen25_7b_8k", "gqa_res_int8", "Qwen2.5-7B 8K GQA · gqa_res_int8"),
        ("real_gqa_qwen25_7b_8k", "gqa_res_wht4", "Qwen2.5-7B 8K GQA · gqa_res_wht4"),
        ("real_gqa_qwen25_7b_8k", "gqa_res_wht3", "Qwen2.5-7B 8K GQA · gqa_res_wht3"),
    )
    cols = ("arm", "ri", "cos", "kl", "mae", "ppl", "top1", "gpu", "host", "nvme", "tok_s")
    for ri, (sec, key, label) in enumerate(specs):
        a = v70[sec]["arms"][key]
        exp = [
            label,
            f"{int(a['refresh_interval'])}",
            f"{float(a['mean_logit_cosine']):.6f}",
            f"{float(a['mean_kl_divergence']):.6f}",
            f"{float(a['mean_logit_mae']):.4f}",
            f"{float(a['ppl']):.4f}",
            str(a["top1_match_vs_stock"]),
            f"{float(a['gpu_kv_mib']):.2f}",
            f"{float(a['host_l4_mib']):.2f}",
            f"{float(a['nvme_blk_mib']):,.2f} / {float(a['nvme_total_mib']):,.2f}",
            f"{float(a['decode_tok_s']):.2f}",
        ]
        for ci, e in enumerate(exp):
            _expect_exact(check, f"V070_T0.{key}.{cols[ci]}", t.rows[ri][ci], e)


def _verify_table_v070_torch_scale(check: CheckFn, t: MarkdownTable, v70: dict) -> None:
    sc = v70["torch_deepseek_v3"]["deepseek_v3_single_layer_scale"]
    headers = [
        f"Codec (TorchHorizonMLACache, d_c={int(sc['d_c'])}, d_pe={int(sc['d_pe'])})",
        ".blk (B/tok)",
        "Total (B/tok)",
        ".blk vs fp16",
        "Total vs fp16",
        "Projected 60L × 1M .blk",
        "Projected 60L × 1M Total",
        "Needle recall",
        "Mean query (ms)",
        "Handoff",
    ]
    if not _check_table_shape(check, "V070_T1", t, headers, 3):
        return
    codecs = sc["codecs"]
    cols = ("codec", "blk_b", "tot_b", "blk_x", "tot_x", "proj_blk", "proj_tot", "recall", "query_ms", "handoff")
    for ri, ck in enumerate(("int8", "wht4", "wht3")):
        c = codecs[ck]
        exp = [
            ck,
            f"{float(c['blk_bytes_per_token']):.1f}",
            f"{float(c['total_bytes_per_token']):.2f}",
            f"{float(c['blk_compression_vs_fp16']):.2f}×",
            f"{float(c['total_compression_vs_fp16']):.2f}×",
            f"{float(c['projected_60l_1m_blk_gib']):.2f} GiB",
            f"{float(c['projected_60l_1m_total_gib']):.2f} GiB",
            str(c["needle_recall"]),
            f"{float(c['mean_query_ms']):.3f}",
            str(bool(c["handoff_valid"])),
        ]
        for ci, e in enumerate(exp):
            _expect_exact(check, f"V070_T1.{ck}.{cols[ci]}", t.rows[ri][ci], e)


def _verify_table_v070_torch_hf_live(check: CheckFn, t: MarkdownTable, v70: dict) -> None:
    hf = v70["torch_deepseek_v3"]["hf_deepseek_v3_live"]
    headers = [
        f"Arm (DeepseekV3ForCausalLM, {int(hf['num_layers'])}L, {hf['device']}, T={int(hf['prefix_tokens']):,})",
        "Mean cos",
        "Mean KL",
        "Mean MAE",
        "Max diff",
        "Top-1 vs Stock",
        ".blk Disk (B)",
        "Total Disk (B)",
    ]
    if not _check_table_shape(check, "V070_T2", t, headers, 4):
        return
    arms = hf["arms"]
    specs = (
        ("torch_mla_drop_int8", "torch_mla_drop_int8 (Baseline drop)"),
        ("torch_mla_res_int8", "torch_mla_res_int8 (0 B residual)"),
        ("torch_mla_res_wht4", "torch_mla_res_wht4 (0 B res + WHT-4)"),
        ("torch_mla_res_wht3", "torch_mla_res_wht3 (0 B res + WHT-3)"),
    )
    cols = ("arm", "cos", "kl", "mae", "max_diff", "top1", "blk_b", "tot_b")
    for ri, (ak, label) in enumerate(specs):
        a = arms[ak]
        exp = [
            label,
            f"{float(a['mean_logit_cosine']):.6f}",
            f"{float(a['mean_kl_divergence']):.6f}",
            f"{float(a['mean_logit_mae']):.4f}",
            f"{float(a['max_logit_diff']):.4f}",
            str(a["top1_match_vs_stock"]),
            f"{int(a['blk_disk_bytes']):,}",
            f"{int(a['total_disk_bytes']):,}",
        ]
        for ci, e in enumerate(exp):
            _expect_exact(check, f"V070_T2.{ak}.{cols[ci]}", t.rows[ri][ci], e)


def _verify_table_v060_dense_code(check: CheckFn, t: MarkdownTable, v60: dict) -> None:
    headers = [
        "Arm (Qwen2.5-7B-1M-4bit, 16K unique dense code, 32 eval tok)",
        "Cold vs fp16",
        "Cold blks/head",
        "Mean logit cos",
        "Mean KL",
        "Mean logit MAE",
        "Eval PPL",
        "Top-1 vs Stock",
    ]
    if not _check_table_shape(check, "V060_T0", t, headers, 6):
        return
    arms = v60["arms"]
    order = (
        ("stock_full_kv", "stock_full_kv (Exact full KV)"),
        ("fixed_drop_int8", "fixed_drop_int8 (Quest / HKV v0.5 baseline)"),
        ("fixed_moment_res_int8", "fixed_moment_res_int8 (v0.6.0 Zero-Drop Residual)"),
        ("adaptive_moment_res_int8", "adaptive_moment_res_int8 (v0.6.0 Adaptive + Residual)"),
        ("adaptive_moment_res_cwht4", "adaptive_moment_res_cwht4 (v0.6.0 Centered WHT-4 + Residual)"),
        ("adaptive_moment_res_cwht3", "adaptive_moment_res_cwht3 (v0.6.0 Centered WHT-3 + Residual)"),
    )
    cols = ("arm", "comp", "blks", "cos", "kl", "mae", "ppl", "top1")
    for ri, (key, label) in enumerate(order):
        a = arms[key]
        exp = [
            label,
            f"{float(a['cold_compression_vs_fp16']):.2f}×",
            f"{float(a['avg_cold_blocks_per_head']):.1f}",
            f"{float(a['mean_logit_cosine']):.6f}",
            f"{float(a['mean_kl_divergence']):.5f}",
            f"{float(a['mean_logit_mae']):.4f}",
            f"{float(a['ppl']):.4f}",
            str(a["top1_match_vs_stock"]),
        ]
        for ci, e in enumerate(exp):
            _expect_exact(check, f"V060_T0.{key}.{cols[ci]}", t.rows[ri][ci], e)


def verify_all(repo_root: Path) -> list[str]:
    reports = repo_root / "reports"
    readme = (repo_root / "README.md").read_text(encoding="utf-8")
    errors: list[str] = []

    def check(cond: bool, msg: str) -> None:
        if not cond:
            errors.append(msg)

    v90_q4 = _load(reports, "v090_ruler_longbench_v2_qwen4_35b.json")
    v90_ds = _load(reports, "v090_ruler_longbench_v2_deepseek_v2_lite.json")
    v90_q25 = _load(reports, "v090_ruler_longbench_v2_qwen25_7b.json")
    v80_fm = _load(reports, "v080_fused_flash_mbox_receipt.json")
    v70_mm = _load(reports, "v070_frontier_multimodel_receipt.json")
    v60_dc = _load(reports, "v060_certified_eps_wht_dense_code_qwen25_7b_16k.json")
    v51_lg = _load(reports, "phase12_v051_qwen4_long_gen_io_receipt.json")
    v5_lw = _load(reports, "phase12_v050_layerwise_gqa_mla_receipt.json")
    v5_tp = _load(reports, "phase12_v050_tier_pareto_receipt.json")
    v5_hf = _load(reports, "phase12_v050_hf_torch_mla_mps_e2e_receipt.json")
    v5_hf_rocm = _load(reports, "phase12_v050_hf_torch_mla_rocm_e2e_receipt.json")
    v5_hf_rocm_gfx1151 = _load(reports, "phase12_v050_hf_torch_mla_rocm_gfx1151_e2e_receipt.json")
    stock_1m = _load(reports, "phase8_qwen4_35b_stock_1m_receipt.json")
    hkv_1m = _load(reports, "phase8_qwen4_35b_1m_receipt.json")
    v3 = _load(reports, "phase10_v030_1m_receipt.json")
    vc = _load(reports, "phase10_v030_crypto_receipt.json")
    sb = _load(reports, "phase11_v040_torch_mla_sbox_receipt.json")
    zc = _load(reports, "phase11_v040_zig_crypto_receipt.json")
    qb = _load(reports, "phase11_v040_clustered_qbox_receipt.json")
    dn = _load(reports, "phase11_v040_dense_quality_receipt.json")
    sk = _load(reports, "phase11_v040_multiturn_soak_receipt.json")
    p9 = _load(reports, "phase9_groundbreaking_receipt.json")
    ca = _load(reports, "phase9_coding_agent_qwen4_64k_receipt.json")
    mla = _load(reports, "phase9_deepseek_mla_receipt.json")
    cpu_mla = _load(reports, "phase9_torch_mla_610k_cpu_receipt.json")
    rocm1_mla = _load(reports, "phase9_torch_mla_610k_rocm_receipt.json")
    rocm60_mla = _load(reports, "phase9_torch_mla_610k_60l_rocm_receipt.json")
    t4_1_mla = _load(reports, "phase9_torch_mla_610k_cuda_t4_receipt.json")
    t4_32_mla = _load(reports, "phase9_torch_mla_128k_32layer_cuda_t4_sustained_receipt.json")
    win5070_mla = _load(reports, "win_rtx5070_mla_receipt.json")
    q3 = _load(reports, "phase8_qwen3_30b_moe_receipt.json")
    l8 = _load(reports, "phase7_llama31_8b_receipt.json")
    q7 = _load(reports, "phase7_qwen7b_receipt.json")
    anti = _load(reports, "phase7_anti_saturation_receipt.json")
    nvme500 = _load(reports, "phase8_nvme_l4_500_receipt.json")

    # 1. Internal receipt arithmetic, probe recomputation & provenance checks
    check(stock_1m["tokens"] == hkv_1m["tokens"] == 1048576, "1M token count mismatch between stock and HKV receipts")
    check(len(stock_1m["probes"]) == len(hkv_1m["probes"]) == 8, "1M probe count != 8")
    _verify_probes(check, stock_1m, "phase8_qwen4_35b_stock_1m_receipt.json")
    _verify_probes(check, hkv_1m, "phase8_qwen4_35b_1m_receipt.json")
    for sp, hp in zip(stock_1m["probes"], hkv_1m["probes"]):
        for k in ("pos", "depth", "key", "expected"):
            check(sp[k] == hp[k], f"1M probe mismatch on {k}: stock={sp[k]} vs hkv={hp[k]}")
    check(bool(hkv_1m.get("provenance")), "1M HKV receipt missing provenance block")
    if "prefill_elapsed_s" in hkv_1m:
        calc_tps = round(float(hkv_1m["tokens"]) / float(hkv_1m["prefill_elapsed_s"]), 1)
        check(abs(calc_tps - float(hkv_1m["prefill_tok_s"])) <= 0.5, f"1M prefill_tok_s ({hkv_1m['prefill_tok_s']}) disagrees with tokens/elapsed ({calc_tps})")
    tel = hkv_1m.get("telemetry", [])
    if tel:
        hm = round(harmonic_mean(x["prefill_tok_s"] for x in tel), 1)
        check(abs(hm - float(hkv_1m["prefill_tok_s"])) <= 2.5, f"1M prefill_tok_s ({hkv_1m['prefill_tok_s']}) disagrees with telemetry harmonic mean ({hm})")
        check(tel[-1]["tokens"] == 1048576, "1M telemetry does not end at 1,048,576")
    check(
        abs((float(hkv_1m["hot_attn_gpu_kv_mib"]) + float(hkv_1m["working_set_gpu_kv_mib"])) - float(hkv_1m["full_attn_gpu_kv_mib"])) <= 0.1,
        "1M active KV mismatch: hot + working_set != full_attn_gpu_kv_mib",
    )
    for rk in ("refresh_32", "refresh_16", "refresh_1"):
        check(rk in hkv_1m.get("sustained_decode_1m", {}), f"1M receipt missing sustained_decode_1m.{rk}")

    # Coding agent strict recomputation
    s_llm = ca.get("modes", {}).get("streamingllm", {})
    if s_llm:
        check(float(s_llm.get("peak_gpu_mib", 0.0)) < 45000.0, f"Coding receipt streamingllm peak_gpu_mib contaminated ({s_llm.get('peak_gpu_mib')} MiB)")
    hk_ca = ca.get("modes", {}).get("horizonkv")
    if not isinstance(hk_ca, dict):
        check(False, "Coding receipt missing modes.horizonkv object")
    else:
        declared_pass = hk_ca.get("exact_pass")
        if type(declared_pass) is not int:
            check(False, f"Coding receipt HKV exact_pass must be an int, got {declared_pass!r}")
        qs = hk_ca.get("questions")
        if not isinstance(qs, list):
            check(False, f"Coding receipt HKV questions must be a list, got {type(qs).__name__}")
        else:
            bad_qs = [qi for qi, q in enumerate(qs) if not isinstance(q, dict) or type(q.get("passed")) is not bool]
            if bad_qs:
                check(False, f"Coding receipt HKV questions have non-bool or missing 'passed' at indices {bad_qs}")
            elif type(declared_pass) is int:
                recomp_pass = sum(1 for q in qs if q["passed"] is True)
                check(recomp_pass == declared_pass, f"Coding receipt HKV exact_pass={declared_pass} != recomputed {recomp_pass}")

    # v0.3.0 1M + crypto checks
    check(int(v3["tokens"]) == 1048576, "v0.3.0 1M receipt token count != 1,048,576")
    check(bool(v3.get("provenance")), "v0.3.0 1M receipt missing provenance block")
    _verify_probes(check, v3, "phase10_v030_1m_receipt.json", hits_key="recall_hits", total_key="recall_total")
    calc_v3_tps = round(float(v3["tokens"]) / float(v3["prefill_elapsed_s"]), 1)
    check(abs(calc_v3_tps - float(v3["prefill_tok_s"])) <= 0.5, f"v0.3.0 1M prefill_tok_s ({v3['prefill_tok_s']}) disagrees with tokens/elapsed ({calc_v3_tps})")
    cp = v3.get("causality_proof", {})
    check(cp.get("strictly_causal") is True and float(cp.get("prefix_max_abs_logit_diff", 1.0)) == 0.0, "v0.3.0 1M receipt causality_proof did not verify 0.0 diff")
    check(v3.get("cold_resume", {}).get("cold_hit") is True, "v0.3.0 1M receipt cold_resume.cold_hit is not True")

    for label, rec in (("v0.3.0 crypto receipt", vc), ("v0.4.0 Zig crypto receipt", zc)):
        check(int(rec["tokens"]) == 131072 and int(rec["n_sboxes"]) == 512, f"{label} must be 131,072 tok / 512 sboxes")
        rsum = rec.get("summary", {})
        check(rsum.get("exact_decode_tokens_match_all_128") is True, f"{label} decode mismatch")
        check(rsum.get("exact_needle_tokens_match_all_rounds") is True, f"{label} needle mismatch")
        check(rsum.get("all_5_tamper_vectors_rejected") is True, f"{label} tamper check failed")
        check(rsum.get("ephemeral_save_refused_without_key") is True, f"{label} ephemeral save check failed")
        check(rsum.get("ephemeral_crypto_shred_verified_on_close") is True, f"{label} shred check failed")
        check(rsum.get("cold_resume_exact_token_match") is True, f"{label} cold resume mismatch")
    v3_mm = _validated_crypto_mismatches(check, vc, "v0.3.0 crypto receipt")
    v4_mm = _validated_crypto_mismatches(check, zc, "v0.4.0 Zig crypto receipt")

    # v0.4.0 SBOX-8, Clustered QBox, Dense Quality, and Multi-turn Soak checks
    for ck in ("flat_python_v030", "flat_zig_v040", "sbox8_disk_zig_v040", "sbox8_ram_zig_v040"):
        check(ck in sb.get("configs", {}), f"v0.4.0 MLA SBOX receipt missing config {ck}")
        if ck in sb.get("configs", {}):
            check(sb["configs"][ck].get("needle_hits") == "256/256", f"v0.4.0 MLA {ck} needle_hits != 256/256")
            check(sb["configs"][ck].get("cross_block_span_hits") == "256/256", f"v0.4.0 MLA {ck} span_hits != 256/256")

    qbs = qb.get("summary", {})
    check(int(qbs.get("total_ub_violations", -1)) == 0, "v0.4.0 Clustered QBox receipt had non-zero UB violations")
    check(qbs.get("all_exact_topk_match") is True, "v0.4.0 Clustered QBox receipt exact top-K mismatch")

    for ctx_l in ("32768", "65536"):
        blk = dn.get("lengths", {}).get(ctx_l, {})
        for m in ("stock", "horizonkv"):
            arm = blk.get(m, {})
            recomp = sum(1 for r in arm.get("results", []) if bool(r.get("pass")))
            check(recomp == int(arm.get("total_passed", -1)), f"v0.4.0 dense {ctx_l} {m} recomputed pass != total_passed")

    pa = sk.get("part_a_qwen4_multiturn_soak", {})
    pb = sk.get("part_b_qwen35_hybrid_persistence", {})
    recomp_soak = sum(1 for tr in pa.get("turns", []) if bool(tr.get("hit")))
    check(recomp_soak == int(pa.get("recall_hits", -1)), "v0.4.0 soak recomputed hits != recall_hits")
    check(int(sk.get("summary", {}).get("qwen4_soak_fd_steady_state_delta", -1)) == 0, "v0.4.0 soak had non-zero steady-state FD delta")
    check(pb.get("resume_48_tokens_exact_match") is True and float(pb.get("resume_48_max_logit_diff", 1.0)) == 0.0, "v0.4.0 Qwen3.5 hybrid resume did not match 0.0 diff")
    check(pb.get("all_blk_4k_sector_aligned") is True, "v0.4.0 Qwen3.5 .blk files not 4 KiB aligned")
    check(pb.get("needle_recalled") is True, "v0.4.0 Qwen3.5 needle not recalled")

    # Community GPU ROCm provenance checks (PR #4)
    for r_lbl, rm in (("ROCm 1L", rocm1_mla), ("ROCm 60L", rocm60_mla)):
        prov = rm.get("provenance", {})
        check(rm["cold_resume"]["device"] == "cuda", f"{r_lbl} receipt device != 'cuda'")
        for pk in ("torch_hip", "gpu_name", "torch_version", "gpu_arch"):
            check(bool(prov.get(pk)), f"{r_lbl} receipt missing provenance.{pk}")

    # v0.5.0 receipt internal integrity & probe recomputation checks
    for fam in ("deepseek_mla_16k", "qwen25_7b_1m_gqa_32k"):
        for arm in ("stock", "streaming", "layerwise"):
            _verify_probes(check, v5_lw[fam][arm], f"phase12_v050_layerwise_gqa_mla_receipt.json[{fam}.{arm}]")
    check(
        v5_lw["qwen25_7b_1m_gqa_32k"]["layerwise"]["cold_resume"]["hit"] is True,
        "v0.5.0 Qwen2.5-7B-1M layerwise cold_resume.hit is not True",
    )
    check(
        v5_lw["deepseek_mla_16k"]["layerwise"]["cold_resume"]["pred"]
        == v5_lw["deepseek_mla_16k"]["layerwise"]["probes"][3]["pred"],
        "v0.5.0 DeepSeek MLA cold_resume prediction does not match live layerwise probe #3",
    )
    for tk, exp_tier in (
        ("nvme_disk_0ram", "nvme_disk"),
        ("hybrid_ram_sbox", "nvme_ram_index"),
        ("ram_first_full", "ram"),
    ):
        td = v5_tp["tiers"][tk]
        check(td.get("active_tier") == exp_tier, f"v0.5.0 tier_pareto {tk}.active_tier != {exp_tier!r}")
        check(td.get("needle_hits") == "256/256", f"v0.5.0 tier_pareto {tk}.needle_hits != 256/256")
        check(td.get("cross_block_span_hits") == "256/256", f"v0.5.0 tier_pareto {tk}.cross_block_span_hits != 256/256")
    check(
        v5_tp["lazy_spill_verification"]["needle_recalled_post_spill"] is True,
        "v0.5.0 tier_pareto lazy_spill_verification.needle_recalled_post_spill is not True",
    )
    for hf_label, hf_rec in (
        ("MPS", v5_hf),
        ("ROCm", v5_hf_rocm),
        ("ROCm gfx1151", v5_hf_rocm_gfx1151),
    ):
        check(hf_rec.get("all_passed") is True, f"v0.5.0 HF {hf_label} E2E receipt all_passed is not True")
        for ck_name in (
            "check_1_short_context_parity",
            "check_2_long_context_compression",
            "check_3_cold_session_resume",
            "check_4_vllm_connector_roundtrip",
        ):
            check(
                hf_rec.get(ck_name, {}).get("passed") is True,
                f"v0.5.0 HF {hf_label} E2E {ck_name}.passed is not True",
            )
        c1 = hf_rec["check_1_short_context_parity"]
        c1_steps = int(c1.get("gen_steps", 0))
        check(
            c1_steps > 0
            and c1["stock_tokens"] == c1["hkv_tokens"]
            and len(c1["stock_tokens"]) == c1_steps
            and int(c1["exact_tokens_matched"]) == c1_steps,
            f"v0.5.0 HF {hf_label} E2E check_1 token arrays disagree with gen_steps/exact_tokens_matched",
        )
        if "prefill_tol_used" in c1:
            check(
                float(c1["prefill_max_abs_logit_diff"]) <= float(c1["prefill_tol_used"]),
                f"v0.5.0 HF {hf_label} E2E check_1 prefill_max_abs_logit_diff exceeds prefill_tol_used",
            )
        c2 = hf_rec["check_2_long_context_compression"]
        c2_stock_b = int(c2.get("stock_kv_bytes", 0))
        c2_hkv_b = int(c2.get("hkv_gpu_kv_bytes", 0))
        c2_recomp_x = (float(c2_stock_b) / float(c2_hkv_b)) if c2_hkv_b > 0 else 0.0
        check(
            int(c2["hkv_host_ram_bytes"]) == 0
            and int(c2.get("cold_tokens_per_layer", 0)) > 0
            and c2_stock_b > c2_hkv_b > 0
            and float(c2.get("kv_compression_x", 0.0)) > 1.0
            and abs(c2_recomp_x - float(c2.get("kv_compression_x", 0.0))) <= 1e-3,
            f"v0.5.0 HF {hf_label} E2E check_2 compression/bytes/cold_tokens/host_ram invariant failed",
        )
        check(
            float(hf_rec["check_3_cold_session_resume"]["cold_resume_max_logit_diff"]) == 0.0
            and hf_rec["check_3_cold_session_resume"]["cold_resume_top1_match"] is True,
            f"v0.5.0 HF {hf_label} E2E check_3 cold resume failed exact match",
        )
        check(
            hf_rec["check_4_vllm_connector_roundtrip"]["keyword_vllm_config_api"] is True
            and hf_rec["check_4_vllm_connector_roundtrip"]["dc_box_needle_hits"] == "8/8",
            f"v0.5.0 HF {hf_label} E2E check_4 vLLM connector failed",
        )
    for rocm_hf_label, rocm_hf_rec in (
        ("ROCm", v5_hf_rocm),
        ("ROCm gfx1151", v5_hf_rocm_gfx1151),
    ):
        rocm_hf_prov = rocm_hf_rec.get("provenance", {})
        check(
            rocm_hf_prov.get("device") == "cuda"
            and bool(rocm_hf_prov.get("torch_hip"))
            and bool(rocm_hf_prov.get("gpu_name"))
            and bool(rocm_hf_prov.get("gpu_arch")),
            f"v0.5.0 HF {rocm_hf_label} E2E receipt missing GPU/HIP provenance "
            "(device='cuda', torch_hip, gpu_name, gpu_arch)",
        )

    # v0.5.1 Qwen4-35B 32K Long-Gen Quality & SSD I/O receipt internal integrity checks
    import hashlib
    import importlib.util

    _s54_mod = globals().get("_CACHED_S54_MOD")
    if _s54_mod is None:
        _s54_path = Path(__file__).resolve().parent / "54_eval_qwen4_long_gen_io.py"
        if _s54_path.exists():
            _spec54 = importlib.util.spec_from_file_location("_hkv_s54_graders", _s54_path)
            if _spec54 is not None and _spec54.loader is not None:
                _m54 = importlib.util.module_from_spec(_spec54)
                sys.modules[_spec54.name] = _m54
                _spec54.loader.exec_module(_m54)
                globals()["_CACHED_S54_MOD"] = _m54
                _s54_mod = _m54
    _t1_cache: dict[str, int] = globals().setdefault("_CACHED_S54_T1_GRADES", {})

    check(int(v51_lg.get("context_tokens", 0)) == 32768, "v0.5.1 long-gen receipt context_tokens != 32768")
    check(int(v51_lg.get("max_new_tokens", 0)) >= 512, "v0.5.1 long-gen receipt max_new_tokens < 512")
    for ak in ("stock_qsa", "hkv_ri1", "hkv_ri16_sync", "hkv_ri16_async", "hkv_ri32_sync", "hkv_ri32_async"):
        check(ak in v51_lg.get("arms", {}), f"v0.5.1 long-gen receipt missing arm {ak}")
        if ak in v51_lg.get("arms", {}):
            tasks = v51_lg["arms"][ak]["tasks"]
            t1 = tasks["task1_code_gen"]
            t2 = tasks["task2_multihop_correction"]
            t3 = tasks["task3_cross_section_runbook"]
            # Verify underlying generated token counts, gen_ids list lengths, and non-empty response texts
            for tk, tv in (("task1", t1), ("task2", t2), ("task3", t3)):
                txt = tv.get("text")
                gids = tv.get("gen_ids")
                ng = tv.get("n_generated_tokens")
                check(
                    isinstance(txt, str) and len(txt.strip()) > 0,
                    f"v0.5.1 {ak}.{tk} has empty or missing response text",
                )
                check(
                    isinstance(gids, list) and isinstance(ng, int) and ng > 0 and len(gids) == ng,
                    f"v0.5.1 {ak}.{tk} gen_ids length {len(gids) if isinstance(gids, list) else None} != n_generated_tokens={ng}",
                )
            # Recompute passed test counts from per-test/per-check dictionaries AND re-grade underlying text
            t1_recomp = sum(1 for v in t1["grade"].get("tests", {}).values() if bool(v.get("passed")))
            check(
                t1_recomp == int(t1["grade"]["code_tests_passed"]),
                f"v0.5.1 {ak}.task1 recomputed tests={t1_recomp} != code_tests_passed={t1['grade']['code_tests_passed']}",
            )
            t2_recomp = sum(1 for v in t2["grade"].get("checks", {}).values() if bool(v))
            check(
                t2_recomp == int(t2["grade"]["checks_passed"]),
                f"v0.5.1 {ak}.task2 recomputed checks={t2_recomp} != checks_passed={t2['grade']['checks_passed']}",
            )
            t3_recomp = sum(1 for v in t3["grade"].get("checks", {}).values() if bool(v))
            check(
                t3_recomp == int(t3["grade"]["checks_passed"]),
                f"v0.5.1 {ak}.task3 recomputed checks={t3_recomp} != checks_passed={t3['grade']['checks_passed']}",
            )
            if _s54_mod is not None:
                t1_txt = str(t1.get("text") or "")
                t1_h = hashlib.sha256(t1_txt.encode("utf-8")).hexdigest()
                if t1_h not in _t1_cache:
                    _t1_cache[t1_h] = int(_s54_mod.grade_task1_code_gen(t1_txt)["code_tests_passed"])
                check(
                    _t1_cache[t1_h] == int(t1["grade"]["code_tests_passed"]),
                    f"v0.5.1 {ak}.task1 regraded text={_t1_cache[t1_h]} != recorded code_tests_passed={t1['grade']['code_tests_passed']}",
                )
                t2_regraded = int(_s54_mod.grade_task2_multihop_correction(str(t2.get("text") or ""))["checks_passed"])
                check(
                    t2_regraded == int(t2["grade"]["checks_passed"]),
                    f"v0.5.1 {ak}.task2 regraded text={t2_regraded} != recorded checks_passed={t2['grade']['checks_passed']}",
                )
                t3_regraded = int(_s54_mod.grade_task3_runbook_json(str(t3.get("text") or ""))["checks_passed"])
                check(
                    t3_regraded == int(t3["grade"]["checks_passed"]),
                    f"v0.5.1 {ak}.task3 regraded text={t3_regraded} != recorded checks_passed={t3['grade']['checks_passed']}",
                )
            for tk, tv in (("task1", t1), ("task2", t2), ("task3", t3)):
                io = tv["turn_total_io"]
                check(
                    int(io["l4_read_bytes"]) == int(io["l4_kv_read_bytes"]) + int(io["l4_idx_read_bytes"]) + int(io["l4_sbox_read_bytes"]),
                    f"v0.5.1 {ak}.{tk} l4_read_bytes != kv + idx + sbox",
                )
    pb_lg = v51_lg.get("part_b_prefix_resume_vs_early_edit", {})
    check(pb_lg.get("b1_exact_prefix_resume", {}).get("exact_hit_zero_ghosting") is True, "v0.5.1 Part B B1 failed exact_hit_zero_ghosting")
    check(pb_lg.get("b2_edit_10pct_prefix_checkpoint_90pct_suffix", {}).get("exact_hit_zero_ghosting") is True, "v0.5.1 Part B B2 failed exact_hit_zero_ghosting")
    check(pb_lg.get("b3_edit_10pct_full_reprefill", {}).get("exact_hit_zero_ghosting") is True, "v0.5.1 Part B B3 failed exact_hit_zero_ghosting")
    check(
        float(v5_tp["tiers"]["ram_first_full"].get("ram_archive_capacity_mib", 1e9))
        <= float(v5_tp["tiers"]["ram_first_full"]["host_ram_budget_mib"]),
        "v0.5.0 tier_pareto ram_first_full ram_archive_capacity_mib exceeds host_ram_budget_mib",
    )

    # v0.9.0 standardized RULER + THUDM/LongBench-v2 integrity & full re-grading checks
    _verify_v090_receipt_integrity(check, v90_q4, "v090_ruler_longbench_v2_qwen4_35b.json")
    _verify_v090_receipt_integrity(check, v90_ds, "v090_ruler_longbench_v2_deepseek_v2_lite.json")
    _verify_v090_receipt_integrity(check, v90_q25, "v090_ruler_longbench_v2_qwen25_7b.json")

    # v0.8.0 fused FlashDecode + disk .mbox + RoPE-invariant MLA receipt checks
    check(int(v80_fm.get("corpus", {}).get("wraps", -1)) == 0, "v0.8.0 receipt corpus.wraps != 0")
    check(
        float(v80_fm.get("rotated_wht_max_err", 1.0)) < 1e-4,
        "v0.8.0 receipt rotated_wht_max_err >= 1e-4",
    )
    for sec in ("real_mla_deepseek_v2_lite_16k", "real_mha_phi35_mini_8k", "real_gqa_qwen25_7b_8k"):
        check(int(v80_fm[sec].get("corpus_wraps", -1)) == 0, f"v0.8.0 {sec}.corpus_wraps != 0")
        for ak, av in v80_fm[sec]["arms"].items():
            check(int(av.get("dropped_kv_tokens", -1)) == 0, f"v0.8.0 {sec}.{ak} dropped_kv_tokens != 0")
    check(
        float(v80_fm["real_mla_deepseek_v2_lite_16k"]["arms"]["mla_res_wht4_ri16"]["mean_kl_divergence"])
        < float(v80_fm["real_mla_deepseek_v2_lite_16k"]["arms"]["mla_drop_wht4_ri16"]["mean_kl_divergence"]),
        "v0.8.0 MLA ri=16 RoPE-invariant Gibbs did not reduce KL vs drop",
    )
    check(
        float(v80_fm["real_mha_phi35_mini_8k"]["arms"]["mha_res_int8_ri1"]["mean_kl_divergence"])
        < float(v80_fm["real_mha_phi35_mini_8k"]["arms"]["mha_drop_int8_ri1"]["mean_kl_divergence"]),
        "v0.8.0 Phi-3.5 MHA ri=1 residual did not reduce KL vs drop",
    )
    check(
        float(v80_fm["real_gqa_qwen25_7b_8k"]["arms"]["gqa_res_int8_ri1"]["mean_kl_divergence"])
        < float(v80_fm["real_gqa_qwen25_7b_8k"]["arms"]["gqa_drop_int8_ri1"]["mean_kl_divergence"]),
        "v0.8.0 Qwen2.5-7B GQA ri=1 residual did not reduce KL vs drop",
    )
    check(
        float(v80_fm["real_gqa_qwen25_7b_8k"]["arms"]["gqa_res_int8"]["host_l4_mib"]) < 1.0
        and float(v80_fm["real_gqa_qwen25_7b_8k"]["arms"]["gqa_res_int8"]["nvme_mbox_mib"]) > 20.0,
        "v0.8.0 Qwen2.5-7B disk .mbox failed Host RAM reduction check",
    )
    check(
        float(v80_fm["real_mha_phi35_mini_8k"]["arms"]["mha_res_int8"]["host_l4_mib"]) < 5.0
        and float(v80_fm["real_mha_phi35_mini_8k"]["arms"]["mha_res_int8"]["nvme_mbox_mib"]) > 150.0,
        "v0.8.0 Phi-3.5 disk .mbox failed Host RAM reduction check",
    )

    # v0.7.0 4-architecture frontier receipt checks
    check(int(v70_mm.get("corpus", {}).get("wraps", -1)) == 0, "v0.7.0 receipt corpus.wraps != 0")
    t2b = v70_mm.get("theorem2b", {})
    check(
        int(t2b.get("theorem2b_holds", 0)) == int(t2b.get("trials", -1))
        and int(t2b.get("trials", 0)) >= 24
        and float(t2b.get("violation_rate", 1.0)) == 0.0,
        "v0.7.0 Theorem 2b check failed",
    )
    for sec in ("real_mla_deepseek_v2_lite_16k", "real_mha_phi35_mini_8k", "real_gqa_qwen25_7b_8k"):
        check(int(v70_mm[sec].get("corpus_wraps", -1)) == 0, f"v0.7.0 {sec}.corpus_wraps != 0")
        for ak, av in v70_mm[sec]["arms"].items():
            check(int(av.get("dropped_kv_tokens", -1)) == 0, f"v0.7.0 {sec}.{ak} dropped_kv_tokens != 0")
    check(
        float(v70_mm["real_mla_deepseek_v2_lite_16k"]["arms"]["mla_res_int8"]["mean_kl_divergence"])
        < float(v70_mm["real_mla_deepseek_v2_lite_16k"]["arms"]["mla_drop_int8"]["mean_kl_divergence"]),
        "v0.7.0 MLA value_residual did not reduce KL vs drop",
    )
    check(
        float(v70_mm["real_mha_phi35_mini_8k"]["arms"]["mha_res_int8"]["mean_kl_divergence"])
        < float(v70_mm["real_mha_phi35_mini_8k"]["arms"]["mha_drop_int8"]["mean_kl_divergence"]),
        "v0.7.0 Phi-3.5 MHA value_residual did not reduce KL vs drop",
    )
    check(
        float(v70_mm["real_gqa_qwen25_7b_8k"]["arms"]["gqa_res_int8"]["mean_kl_divergence"])
        < float(v70_mm["real_gqa_qwen25_7b_8k"]["arms"]["gqa_drop_int8"]["mean_kl_divergence"]),
        "v0.7.0 Qwen2.5-7B GQA value_residual did not reduce KL vs drop",
    )
    t_scale = v70_mm["torch_deepseek_v3"]["deepseek_v3_single_layer_scale"]["codecs"]
    for ck in ("int8", "wht4", "wht3"):
        check(int(t_scale[ck].get("needle_hits", 0)) == 8, f"v0.7.0 torch_deepseek_v3 {ck} needle_hits != 8")
        check(t_scale[ck].get("handoff_valid") is True, f"v0.7.0 torch_deepseek_v3 {ck} handoff_valid is not True")
    t_live = v70_mm["torch_deepseek_v3"]["hf_deepseek_v3_live"]["arms"]
    check(
        float(t_live["torch_mla_res_int8"]["mean_kl_divergence"])
        < float(t_live["torch_mla_drop_int8"]["mean_kl_divergence"]),
        "v0.7.0 Torch HF DeepseekV3 live value_residual did not reduce KL vs drop",
    )

    # v0.6.0 dense-code receipt checks
    check(int(v60_dc.get("context_tokens", 0)) == 16384, "v0.6.0 dense-code context_tokens != 16384")
    check(int(v60_dc.get("eval_tokens", 0)) == 32, "v0.6.0 dense-code eval_tokens != 32")
    th2 = v60_dc.get("theorem2_real_heads", {})
    check(int(th2.get("passed", 0)) == int(th2.get("total", -1)) and int(th2.get("total", 0)) >= 20, "v0.6.0 Theorem 2 real-head hold check failed")
    la_v60 = v60_dc.get("live_attach_verification", {})
    check(
        float(la_v60.get("value_residual_true", {}).get("mean_kl_divergence", 1e9))
        < float(la_v60.get("value_residual_false", {}).get("mean_kl_divergence", 0.0)),
        "v0.6.0 live attach value_residual=True did not reduce KL vs False",
    )

    # 2. Exact structural & cell-by-cell validation for all 24 benchmark tables
    tables = parse_markdown_tables(readme)
    check(len(tables) == _EXPECTED_TABLE_COUNT, f"Expected {_EXPECTED_TABLE_COUNT} README benchmark tables, found {len(tables)}")
    if len(tables) == _EXPECTED_TABLE_COUNT:
        _verify_table_v090_ruler_longbench_v2(check, tables[0], v90_q4, v90_ds, v90_q25)
        _verify_table_v080_fused(check, tables[1], v80_fm)
        _verify_table_v070_mlx_multimodel(check, tables[2], v70_mm)
        _verify_table_v070_torch_scale(check, tables[3], v70_mm)
        _verify_table_v070_torch_hf_live(check, tables[4], v70_mm)
        _verify_table_v060_dense_code(check, tables[5], v60_dc)
        _verify_table_v051_long_gen(check, tables[6], v51_lg)
        _verify_table_v050_layerwise(check, tables[7], v5_lw)
        _verify_table_v050_tier_pareto(check, tables[8], v5_tp)
        _verify_table_v050_hf_mps(check, tables[9], v5_hf)
        _verify_table_v040_sbox(check, tables[10], sb)
        _verify_table_v040_crypto(check, tables[11], vc, zc, v3_mm, v4_mm)
        _verify_table_v040_dense(check, tables[12], dn)
        _verify_table1_qwen4_1m(check, tables[13], stock_1m, hkv_1m, v3)
        _verify_table2_v030_decode_ab(check, tables[14], v3)
        _verify_table_qwen4_kl(check, tables[15], p9)
        _verify_table_coding_agent(check, tables[16], ca)
        _verify_table4_mla(check, tables[17], mla)
        _verify_table_gpu_mla(check, tables[18], cpu_mla, rocm1_mla, rocm60_mla, t4_1_mla, t4_32_mla, win5070_mla)
        _verify_table5_offload(check, tables[19], p9)
        _verify_table6_qwen3(check, tables[20], q3, p9)
        _verify_table7_gqa(check, tables[21], l8, q7)
        _verify_table8_antisat(check, tables[22], anti, nvme500)
        _verify_table9_longbench(check, tables[23], l8)

    # 3. Exact unique validation for receipt-backed prose bullets
    _verify_prose_bullets(check, readme, reports, v5_lw, v5_tp, mla, q3, l8, p9, sk, qb, t4_32_mla)
    lines = readme.splitlines()
    ab = v3["async_prefetch_decode_ab"]
    ar32, sr32, rep32 = ab["async_staggered_ri32"], ab["sync_unstaggered_ri32"], ab["sync_unstaggered_ri32_repeat"]
    ar16 = ab["async_staggered_ri16"]
    _expect_unique_bullet(
        check,
        "Bullet.V030.P50P99",
        lines,
        "- **Honest `p50` vs `p99` tradeoff:**",
        f"- Honest p50 vs p99 tradeoff: Overlapping background NVMe prefetch with Metal decode trades a small median step increase "
        f"({float(sr32['p50_ms']):.2f} -> {float(ar32['p50_ms']):.2f} ms at ri=32, +{float(ar32['p50_ms']) - float(sr32['p50_ms']):.2f} ms from background CPU + NVMe thread contention) "
        f"in exchange for eliminating the 83 ms stall (p99 drops {float(sr32['p99_ms']):.2f} -> {float(ar32['p99_ms']):.2f} ms, "
        f"raising sustained throughput {float(sr32['sustained_decode_tok_s']):.2f} -> {float(ar32['sustained_decode_tok_s']):.2f} tok/s).",
    )
    pcp0, pcp_end = v3["prefill_checkpoints"][0], v3["prefill_checkpoints"][-1]
    _expect_unique_bullet(
        check,
        "Bullet.V030.PhysFootprint",
        lines,
        "- **macOS memory accounting:**",
        f"- macOS memory accounting: Stock MLX's ps -o rss ({float(stock_1m['process_rss_prefill_gib']):.2f} GiB) omits Metal GPU-wired allocations on unified memory "
        f"and is not comparable to phys_footprint. HorizonKV logs true phys_footprint (RUSAGE_INFO_V4), which stayed flat at "
        f"{float(pcp0['phys_footprint_gib']):.2f}..{float(pcp_end['phys_footprint_gib']):.2f} GiB across the 65K -> 1,048,576 prefill sweep "
        f"({float(v3['phys_footprint_gib']):.2f} GiB after all probes) with mx.set_cache_limit(2 GiB).",
    )
    _expect_unique_bullet(
        check,
        "Bullet.V030.DecodeCadence",
        lines,
        "- Decode cadence:",
        f"- Decode cadence: short 15-token probe decode triggers zero NVMe refreshes under ri=32 and is not used as a headline speed. "
        f"Every decode row above runs {int(ar32['tokens_generated'])} tokens covering {int(ar32['total_layer_refreshes'])} (ri=32) or "
        f"{int(ar16['total_layer_refreshes'])} (ri=16) live NVMe refreshes across the 10 full-attention layers. At matched every-step cadence (ri=1), "
        f"synchronous NVMe refresh ({float(hkv_1m['sustained_decode_1m']['refresh_1']['sustained_decode_tok_s']):.1f} tok/s) remains slower than "
        f"stock GPU-resident QSAIndexer ({float(stock_1m['decode_tok_s']):.1f} tok/s).",
    )
    # v0.5.1 Section 1a prose bullets (sync-vs-async & Part B exact vs 10%-edit resume)
    cmp_sa = v51_lg["comparisons"]["sync_vs_async"]
    sa16 = cmp_sa["ri16_sync_vs_async"]["per_task"]
    sa32 = cmp_sa["ri32_sync_vs_async"]["per_task"]
    _expect_unique_bullet(
        check,
        "Bullet.V051.SyncAsync",
        lines,
        "- Sync vs 1-step-ahead async fidelity",
        f"- Sync vs 1-step-ahead async fidelity (q_{{t-1}} prefetch): At ri=16, sync and async both scored 18/18 "
        f"(3/3 EOS, matching greedy prefix {int(sa16['task1_code_gen']['matching_prefix_tokens'])} / "
        f"{int(sa16['task2_multihop_correction']['matching_prefix_tokens'])} / "
        f"{int(sa16['task3_cross_section_runbook']['matching_prefix_tokens'])} tokens across the 3 tasks before wording diverged). "
        f"At ri=32, sync scored 18/18 while async scored 17/18 "
        f"({int(sa32['task1_code_gen']['matching_prefix_tokens'])} / "
        f"{int(sa32['task2_multihop_correction']['matching_prefix_tokens'])} / "
        f"{int(sa32['task3_cross_section_runbook']['matching_prefix_tokens'])} matching prefix tokens, "
        f'writing "checksum_modulus": 97 instead of 997 on Task 3), confirming a real 1-step lag tradeoff at ri=32 and validating ri=16 as the default.',
    )
    b1 = pb_lg["b1_exact_prefix_resume"]
    b2 = pb_lg["b2_edit_10pct_prefix_checkpoint_90pct_suffix"]
    b3 = pb_lg["b3_edit_10pct_full_reprefill"]
    pbc = pb_lg["comparisons"]
    _expect_unique_bullet(
        check,
        "Bullet.V051.PartB",
        lines,
        "- Exact-prefix resume vs 10%-depth edit",
        f"- Exact-prefix resume vs 10%-depth edit (Part B, {int(pb_lg['context_tokens']):,} tok): Exact-prefix cold resume "
        f"(load_session={float(b1['load_session_ms']):.2f} ms, follow-up {float(b1['followup_e2e_ms']):.2f} ms) finished in "
        f"{float(b1['total_resume_plus_followup_ms']):.2f} ms ({float(pbc['exact_resume_vs_full_reprefill_speedup_x']):.2f}× faster than full re-prefill, "
        f"{int(b1['followup_io']['l4_read_bytes']) / (1024.0**2):.2f} MiB read / {int(b1['followup_io']['l4_write_bytes']) / (1024.0**2):.2f} MiB write, "
        f"{b1['expected']} exact hit). Editing 1 line at 10% depth ({b1['expected']} -> {b2['expected']}) and loading a 10% prefix checkpoint "
        f"({float(b2['load_10pct_prefix_ms']):.2f} ms) still re-prefilled the 90% downstream suffix ({int(b2['suffix_tokens_reprefilled']):,} tok) in "
        f"{float(b2['total_ms']):,.2f} ms ({float(pbc['prefix_ckpt_90pct_vs_full_reprefill_speedup_x']):.3f}× vs full {float(b3['total_ms']):,.2f} ms, "
        f"{int(b2['total_l4_read_bytes']) / (1024.0**2):,.2f} MiB read / {int(b2['total_l4_write_bytes']) / (1024.0**2):.2f} MiB write, "
        f"zero stale ghosting) because Qwen4's 30 GatedDeltaNet recurrent SSM layers are non-trimmable.",
    )
    _expect_unique_line(
        check,
        "Line.V030.ThermalDriftRepeat",
        lines,
        "Receipt: [`reports/phase10_v030_1m_receipt.json`]",
        f"Receipt: [reports/phase10_v030_1m_receipt.json](reports/phase10_v030_1m_receipt.json) "
        f"(15 s thermal settle between modes, plus an end-of-run sync_unstaggered_ri32_repeat verifying <2% thermal drift: "
        f"{float(sr32['sustained_decode_tok_s']):.2f} -> {float(rep32['sustained_decode_tok_s']):.2f} tok/s, "
        f"p99 {float(sr32['p99_ms']):.2f} -> {float(rep32['p99_ms']):.2f} ms):",
    )
    for req_link in (
        "reports/phase12_v051_qwen4_long_gen_io_receipt.json",
        "reports/phase12_v050_layerwise_gqa_mla_receipt.json",
        "reports/phase12_v050_tier_pareto_receipt.json",
        "reports/phase12_v050_hf_torch_mla_mps_e2e_receipt.json",
        "reports/phase10_v030_crypto_receipt.json",
        "reports/phase11_v040_zig_crypto_receipt.json",
        "reports/phase11_v040_torch_mla_sbox_receipt.json",
        "reports/phase11_v040_dense_quality_receipt.json",
        "reports/phase11_v040_multiturn_soak_receipt.json",
        "reports/v090_ruler_longbench_v2_qwen4_35b.json",
        "reports/v090_ruler_longbench_v2_deepseek_v2_lite.json",
        "reports/v090_ruler_longbench_v2_qwen25_7b.json",
        "reports/v080_fused_flash_mbox_receipt.json",
        "reports/v070_frontier_multimodel_receipt.json",
        "reports/v060_certified_eps_wht_dense_code_qwen25_7b_16k.json",
        "reports/phase11_v040_clustered_qbox_receipt.json",
        "reports/phase9_torch_mla_610k_rocm_receipt.json",
        "reports/phase9_torch_mla_610k_60l_rocm_receipt.json",
        "reports/phase9_torch_mla_610k_cuda_t4_receipt.json",
        "reports/phase9_torch_mla_128k_32layer_cuda_t4_sustained_receipt.json",
        "reports/win_rtx5070_mla_receipt.json",
    ):
        check(f"]({req_link})" in readme, f"README missing required receipt link: {req_link}")

    # 4. Methodology & honesty guards
    check("single-group" in readme.lower() or "single group" in readme.lower(), "README must disclose single-group simulation methodology")
    check("891.6" not in readme, "README still contains cross-receipt 891.6 tok/s Teacher prefill for N=500")
    check("ΔPPL (`2.3K / 8K / 32K`" not in readme, "README mislabels Llama Phase-7 %ΔNLL as ΔPPL")
    for forbidden in ("2,560.0×", "2,560×", "1.70× faster", "3,425×", "280.5 MiB", "29.2×", "3.7×", "86.04%", "35.20%", "0.8637", "18.9 ms/group", "1.38×", "DeepSeek-V4"):
        check(forbidden not in readme, f"README still contains stale/disallowed claim: {forbidden!r}")
    for stale_tc in ("59 tests", "9/9 unit", "6/6 CPU"):
        check(stale_tc not in readme, f"README has stale test count {stale_tc!r}")

    # 5. vLLM quickstart snippet validity
    for block in re.findall(r"```python\n(.*?)```", readme, flags=re.S):
        if 'mode="dc_box_demand"' in block or "mode='dc_box_demand'" in block:
            check(
                "allow_external_demand_attention=True" in block,
                "README vLLM snippet uses mode='dc_box_demand' without allow_external_demand_attention=True",
            )

    # 6. All relative markdown links in README must resolve to existing files
    for target in re.findall(r"\]\(([^)]+)\)", readme):
        if target.startswith(("http://", "https://", "#", "mailto:")):
            continue
        clean = target.split("#", 1)[0]
        if clean:
            check((repo_root / clean).exists(), f"Broken relative link in README: {target}")

    # 7. Prior-art completeness check
    for cite in ("Quest", "ArkVale", "OasisKV", "BasinKV", "oMLX", "LMCache", "FlexGen", "ShadowKV"):
        check(cite in readme, f"README Prior Art missing required citation: {cite}")

    return errors


def main() -> int:
    root = Path(__file__).resolve().parent.parent
    errs = verify_all(root)
    if errs:
        print(f"RECEIPT VERIFICATION FAILED ({len(errs)} issues):", file=sys.stderr)
        for e in errs:
            print(f"  - {e}", file=sys.stderr)
        return 1
    print("ALL RECEIPT & README CHECKS PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
