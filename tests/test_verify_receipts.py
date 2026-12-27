"""Mutation, adversarial, and receipt-side tests for `scripts/verify_receipts.py`."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parent.parent


def _load_verifier():
    path = REPO_ROOT / "scripts" / "verify_receipts.py"
    spec = importlib.util.spec_from_file_location("verify_receipts", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


_VERIFIER = _load_verifier()


class TestVerifyReceipts(unittest.TestCase):
    def _verify_mutated_readme(self, old: str, new: str) -> list[str]:
        readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
        self.assertEqual(readme.count(old), 1, f"Expected exactly 1 occurrence of {old!r}, got {readme.count(old)}")
        mutated = readme.replace(old, new, 1)
        self.assertNotEqual(mutated, readme)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for entry in REPO_ROOT.iterdir():
                if entry.name != "README.md":
                    (root / entry.name).symlink_to(entry)
            (root / "README.md").write_text(mutated, encoding="utf-8")
            return _VERIFIER.verify_all(root)

    def _verify_mutated_receipt(self, filename: str, mutator) -> list[str]:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for entry in REPO_ROOT.iterdir():
                if entry.name != "reports":
                    (root / entry.name).symlink_to(entry)
            shutil.copytree(REPO_ROOT / "reports", root / "reports")
            target = root / "reports" / filename
            data = json.loads(target.read_text(encoding="utf-8"))
            mutator(data)
            target.write_text(json.dumps(data), encoding="utf-8")
            return _VERIFIER.verify_all(root)

    def _assert_readme_fails(self, old: str, new: str, expected_substr: str) -> None:
        errs = self._verify_mutated_readme(old, new)
        self.assertTrue(errs, f"Expected failure mutating {old!r} -> {new!r}, but passed!")
        self.assertTrue(any(expected_substr in e for e in errs), f"Expected {expected_substr!r} in {errs}")

    def _assert_receipt_fails(self, filename: str, mutator, expected_substr: str) -> None:
        errs = self._verify_mutated_receipt(filename, mutator)
        self.assertTrue(errs, f"Expected failure mutating receipt {filename}, but passed!")
        self.assertTrue(any(expected_substr in e for e in errs), f"Expected {expected_substr!r} in {errs}")

    def test_clean_repo_passes(self) -> None:
        self.assertEqual(_VERIFIER.verify_all(REPO_ROOT), [])

    # --- All 7 exact Issue #2 cases (Stock vs HKV 1M recall tested separately) ---

    def test_issue2_qwen4_1m_stock_recall(self) -> None:
        self._assert_readme_fails(
            "| **1M 8-needle recall (`5%..95%` depths)** | `8/8 (100.0%)` | `8/8 (100.0%)` | **`8/8 (100.0%)`** |",
            "| **1M 8-needle recall (`5%..95%` depths)** | `1/8 (100.0%)` | `8/8 (100.0%)` | **`8/8 (100.0%)`** |",
            "T1.recall.stock",
        )

    def test_issue2_qwen4_1m_hkv_recall(self) -> None:
        self._assert_readme_fails(
            "| **1M 8-needle recall (`5%..95%` depths)** | `8/8 (100.0%)` | `8/8 (100.0%)` | **`8/8 (100.0%)`** |",
            "| **1M 8-needle recall (`5%..95%` depths)** | `8/8 (100.0%)` | `8/8 (100.0%)` | **`1/8 (100.0%)`** |",
            "T1.recall.v030",
        )

    def test_issue2_qwen4_1m_stock_prefill(self) -> None:
        self._assert_readme_fails("| **`554.3 tok/s`** |", "| **`154.3 tok/s`** |", "T1.prefill.stock")

    def test_issue2_qwen4_1m_kv_ratio(self) -> None:
        self._assert_readme_fails("(`493.9×`)", "(`901.9×`)", "T1.active_kv.v030")

    def test_issue2_mla_128k_stock_peak_gpu(self) -> None:
        self._assert_readme_fails("| Stock MLX MLA | `128K, B=1` | `50.73 GiB` |", "| Stock MLX MLA | `128K, B=1` | `5.73 GiB` |", "T4.s128.peak")

    def test_issue2_llama_128k_teacher_peak_gpu(self) -> None:
        self._assert_readme_fails("`32,846.0 MiB`", "`92,846.0 MiB`", "T7.L8_T_B1.peak")

    def test_issue2_longbench_hotpotqa_hkv_bf16(self) -> None:
        self._assert_readme_fails(
            "| `HKV+L4 bf16` | `56.6 MiB` | `282 MiB` | `52.83` |",
            "| `HKV+L4 bf16` | `56.6 MiB` | `282 MiB` | `99.99` |",
            "T9.PALIMPSEST-X3+L4 bf16 (56.6MiB GPU).hotpotqa",
        )

    def test_issue2_ruler_teacher_32k(self) -> None:
        self._assert_readme_fails("Teacher `91.7 / 94.5 / 100.0 / 100.0%`", "Teacher `91.7 / 14.5 / 100.0 / 100.0%`", "Bullet.RULER")

    # --- Reconciled disputed claims must stay rejected if reintroduced ---

    def test_disputed_claims_rejected(self) -> None:
        self._assert_readme_fails("≈`31m 32s` re-prefill (derived)", "`31m 45s` re-prefill", "T1.resume.stock")
        self._assert_readme_fails(
            "*(drifts; streaming recall not reported in receipt)*",
            "*(drifts; 2/8 @ 16K)*",
            "T4.h64.recall",
        )

    # --- Adversarial bypasses (Astra review) ---

    def test_adversarial_context_batch_and_annotation_bypasses(self) -> None:
        self._assert_readme_fails("(**`7/8`** @ 16K)", "(**`7/8`** @ 64K)", "T4.lw64.recall")
        self._assert_readme_fails("| Stock MLX MLA | `64K, B=1` | `29.70 GiB` |", "| Stock MLX MLA | `64K, B=99` | `29.70 GiB` |", "T4.s64.ctx")
        self._assert_readme_fails("| Stock MLX MLA | `64K, B=1` | `29.70 GiB` |", "| Stock MLX MLA | `64K, B=1` | `29.70 GiB; B=999` |", "T4.s64.peak")
        self._assert_readme_fails("| HorizonKV MLA (streaming `O(1)` prefill, drifts) | `64K, B=1` | `8.49 GiB` |", "| HorizonKV MLA (streaming `O(1)` prefill, drifts) | `64K, B=1` | `8.49 GiB; 20 probes` |", "T4.h64.peak")

    def test_adversarial_units_signs_labels_placeholders_and_tie_bounds(self) -> None:
        self._assert_readme_fails("| **`554.3 tok/s`** |", "| **`554.3M tok/s`** |", "T1.prefill.stock")
        self._assert_readme_fails("`5.81 s` / `17.0 ms` / `623.4 ms`", "`5.81 s` / `−17.0 ms` / `623.4 ms`", "T1.resume.v021")
        self._assert_readme_fails("`56.5 tok/s` (`p99=81.9ms`)", "`56.5 tok/s` (`p99=81.8ms`)", "T1.decode_ri32.v021")
        self._assert_readme_fails("`56.5 tok/s` (`p99=81.9ms`)", "`56.5 tok/s` (`p99=82.1ms`)", "T1.decode_ri32.v021")
        self._assert_readme_fails("| **`486.7`** (`0.64×`) | n/a | **`3/8`** (**`7/8`** @ 16K) |", "| **`486.7`** (`0.64×`) | 99.9 | **`3/8`** (**`7/8`** @ 16K) |", "T4.lw64.decode")

    def test_adversarial_table_structure_headers_and_rows(self) -> None:
        self._assert_readme_fails(
            "| Mode (`DeepSeek-Coder-V2-Lite-4bit`) | Context / Mode | Peak GPU RAM | Hot GPU KV | `L4` NVMe | Prefill (`tok/s`) | Decode (`tok/s`) | Recall |",
            "| Mode (`DeepSeek-Coder-V2-Lite-4bit`) | Context / Mode | Peak GPU RAM | Hot GPU KV | `L4` NVMe | Prefill (`ms`) | Decode (`tok/s`) | Recall |",
            "T4.headers",
        )
        extra_row = "\n| Fake row | `128K, B=1` | `1.00 GiB` | `1.00 MiB` | `0.0 MiB` | `1.0` | `1.0` | n/a |"
        self._assert_readme_fails(
            "| HorizonKV MLA (streaming `O(1)` prefill) | `128K, B=4` | `8.54 GiB` | `62.86 MiB` *(hot)* | `8,823.7 MiB` | `3,293.9` | `26.7` | n/a |",
            "| HorizonKV MLA (streaming `O(1)` prefill) | `128K, B=4` | `8.54 GiB` | `62.86 MiB` *(hot)* | `8,823.7 MiB` | `3,293.9` | `26.7` | n/a |" + extra_row,
            "T4.rows",
        )
        extra_table = "\n| Col | Val |\n|---|---:|\n| Foo | `123` |\n"
        self._assert_readme_fails("## Reproduction commands", extra_table + "\n## Reproduction commands", "Expected 11 README benchmark tables")

    def test_adversarial_prose_bullets_extra_text_and_duplicates(self) -> None:
        ruler_prefix = "- Custom synthetic RULER-style subset"
        self._assert_readme_fails(
            "not the official NVIDIA RULER suite.",
            "not the official NVIDIA RULER suite; extra score 99.9%.",
            "Bullet.RULER",
        )
        dup = f"\n{ruler_prefix} (conflicting duplicate 12.3%)"
        self._assert_readme_fails(
            "not the official NVIDIA RULER suite.",
            "not the official NVIDIA RULER suite." + dup,
            "expected exactly 1 bullet",
        )
        self._assert_readme_fails("`+4.29%` (`KL 0.0882`)", "`+9.29%` (`KL 0.0882`)", "Bullet.LlamaProse.bf16")
        self._assert_readme_fails("`16.48 GiB` Host RAM", "`12.48 GiB` Host RAM", "Bullet.Llama1M")
        self._assert_readme_fails("`0.76 ms` cold open", "`0.16 ms` cold open", "Bullet.TorchCPU")

    # --- Additional tables (T2, T3, T5, T6, T8, T9 averages) ---

    def test_other_tables_catch_mutations(self) -> None:
        self._assert_readme_fails("`-2.21%`", "`-9.99%`", "T2.32768.dppl")
        self._assert_readme_fails("(`32.1×`)", "(`42.1×`)", "T3.horizonkv.kv")
        self._assert_readme_fails("`14.2×`", "`24.2×`", "T5.horizonkv_nvme_box_bound_l4.ratio")
        self._assert_readme_fails("`18.91 GiB` L4", "`14.91 GiB` L4", "T6.h256.peak")
        self._assert_readme_fails("`7.2×` slower", "`3.2×` slower", "T8.nvme.qtime")
        self._assert_readme_fails("`57.78%` (`98.9%`)", "`57.78%` (`91.9%`)", "T9.PALIMPSEST-X3+L4 bf16 (56.6MiB GPU).avg5")
        self._assert_readme_fails("`58.12%`", "`51.12%`", "T9.PALIMPSEST-X3+L4 bf16 (56.6MiB GPU).avg6")

    # --- Receipt-side mutation tests (README untouched) ---

    def test_receipt_side_table9_gpu_state_detected(self) -> None:
        def mut(d):
            d["longbench"]["hotpotqa"]["PALIMPSEST-X3+L4 bf16 (56.6MiB GPU)"]["gpu_state_mib"] = 64.0
        self._assert_receipt_fails("phase7_llama31_8b_receipt.json", mut, "T9.PALIMPSEST-X3+L4 bf16 (56.6MiB GPU).kv")

    def test_receipt_side_table9_score_detected(self) -> None:
        def mut(d):
            d["longbench"]["hotpotqa"]["PALIMPSEST-X3+L4 bf16 (56.6MiB GPU)"]["score_pct"] = 50.0
        self._assert_receipt_fails("phase7_llama31_8b_receipt.json", mut, "T9.PALIMPSEST-X3+L4 bf16 (56.6MiB GPU).hotpotqa")

    def test_v030_tables_and_receipts_catch_mutations(self) -> None:
        self._assert_readme_fails("**`436.4 tok/s`** (`40m 03s`)", "**`499.9 tok/s`** (`40m 03s`)", "T1.prefill.v030")
        self._assert_readme_fails("| **`0.000000`** | Verified live", "| **`0.000001`** | Verified live", "T1.causality.v030")
        self._assert_readme_fails("| **`80/80`** | **`0.003 ms`** | **`82.98`** | `11.60` | `14.84` | **`15.60`** |", "| **`80/80`** | **`0.003 ms`** | **`82.98`** | `11.60` | `14.84` | **`19.60`** |", "T2.async_staggered_ri32[8]")
        self._assert_readme_fails("| **`80/80`** |", "| **`79/80`** |", "T2.async_staggered_ri32[3]")
        self._assert_readme_fails("**`77.90 ± 1.08 tok/s`**", "**`79.90 ± 1.08 tok/s`**", "T3.decode[2]")
        self._assert_readme_fails("**`0 / 384` mismatches**", "**`1 / 384` mismatches**", "T3.parity[2]")
        self._assert_readme_fails("**`5/5` tamper vectors rejected**", "**`4/5` tamper vectors rejected**", "T3.tamper[2]")

        def mut_probe(d):
            d["probes"][0]["hit"] = False
        self._assert_receipt_fails("phase10_v030_1m_receipt.json", mut_probe, "probe[0]: hit=False disagrees")

        def mut_ca(d):
            d["modes"]["horizonkv"]["exact_pass"] = 10
        self._assert_receipt_fails("phase9_coding_agent_qwen4_64k_receipt.json", mut_ca, "recomputed 9")

        def mut_crypto(d):
            d["summary"]["all_5_tamper_vectors_rejected"] = False
        self._assert_receipt_fails("phase10_v030_crypto_receipt.json", mut_crypto, "tamper check failed")

    def test_receipt_side_table1_ratio_detected(self) -> None:
        def mut(d):
            d["stock_full_attn_kv_gib"] = 30.0
        self._assert_receipt_fails("phase8_qwen4_35b_stock_1m_receipt.json", mut, "T1.active_kv.v030")

    def test_receipt_side_table4_unit_conversion_detected(self) -> None:
        def mut(d):
            for row in d["isolated_hardware_memory_and_speed"]:
                if row["mode"] == "stock_mla" and row["T"] == 131072:
                    row["peak_gpu_mib"] = 40000.0
        self._assert_receipt_fails("phase9_deepseek_mla_receipt.json", mut, "T4.s128.peak")

    def test_receipt_side_missing_required_key_raises(self) -> None:
        def mut(d):
            del d["hits"]
        with self.assertRaises(KeyError):
            self._verify_mutated_receipt("phase8_qwen4_35b_1m_receipt.json", mut)

    # --- Final Astra review regressions ---

    def test_doubled_leading_pipe_fails(self) -> None:
        self._assert_readme_fails(
            "| Stock MLX MLA | `64K, B=1` | `29.70 GiB` |",
            "|| Stock MLX MLA | `64K, B=1` | `29.70 GiB` |",
            "T4.row[0].cols",
        )

    def test_malformed_separator_row_fails(self) -> None:
        self._assert_readme_fails(
            "| Mode (`DeepSeek-Coder-V2-Lite-4bit`) | Context / Mode | Peak GPU RAM | Hot GPU KV | `L4` NVMe | Prefill (`tok/s`) | Decode (`tok/s`) | Recall |\n|---|---|---:|---:|---:|---:|---:|---:|",
            "| Mode (`DeepSeek-Coder-V2-Lite-4bit`) | Context / Mode | Peak GPU RAM | Hot GPU KV | `L4` NVMe | Prefill (`tok/s`) | Decode (`tok/s`) | Recall |\n|---|",
            "T4.separator",
        )

    def test_whitespace_modified_duplicate_bullet_fails(self) -> None:
        self._assert_readme_fails(
            "not the official NVIDIA RULER suite.",
            "not the official NVIDIA RULER suite.\n-  Custom synthetic RULER-style subset (conflicting 12.3%)",
            "expected exactly 1 bullet",
        )

    def test_literal_asterisk_in_code_span_fails(self) -> None:
        self._assert_readme_fails(
            "`p99=81.9ms`",
            "`p99=8*1.9ms`",
            "T1.decode_ri32.v021",
        )

    def test_narrowed_rounding_tie_exception_does_not_leak(self) -> None:
        def mut(d):
            d["sustained_decode_1m"]["refresh_16"]["p99_ms"] = 80.95
        self._assert_receipt_fails("phase8_qwen4_35b_1m_receipt.json", mut, "T1.decode_ri16.v021")

    # --- Hardened v0.3.0 negative tests ---

    def test_crypto_mismatch_array_rejects_malformed_values(self) -> None:
        for bad in ([], [0], [1, -1, 0], ["0", 0, 0], [False, 0, 0]):
            with self.subTest(mismatches=bad):
                def mut(d, val=bad):
                    d["summary"]["decode_token_mismatches_per_round_of_128"] = val
                self._assert_receipt_fails(
                    "phase10_v030_crypto_receipt.json",
                    mut,
                    "decode_token_mismatches_per_round_of_128 must be a list of 3 zero ints",
                )

    def test_coding_agent_passed_rejects_non_bool_and_missing(self) -> None:
        for label, mut in (
            ("string_false", lambda d: d["modes"]["horizonkv"]["questions"][0].__setitem__("passed", "false")),
            ("none", lambda d: d["modes"]["horizonkv"]["questions"][0].__setitem__("passed", None)),
            ("missing", lambda d: d["modes"]["horizonkv"]["questions"][0].pop("passed")),
        ):
            with self.subTest(case=label):
                self._assert_receipt_fails(
                    "phase9_coding_agent_qwen4_64k_receipt.json",
                    mut,
                    "non-bool or missing 'passed' at indices [0]",
                )

    def test_coding_agent_exact_pass_rejects_non_int(self) -> None:
        def mut(d):
            d["modes"]["horizonkv"]["exact_pass"] = True
        self._assert_receipt_fails(
            "phase9_coding_agent_qwen4_64k_receipt.json",
            mut,
            "exact_pass must be an int",
        )

    def test_probe_mutations_detected_across_all_three_1m_receipts(self) -> None:
        for fn in (
            "phase8_qwen4_35b_stock_1m_receipt.json",
            "phase8_qwen4_35b_1m_receipt.json",
            "phase10_v030_1m_receipt.json",
        ):
            with self.subTest(receipt=fn):
                def mut(d):
                    d["probes"][0]["hit"] = not bool(d["probes"][0]["hit"])
                self._assert_receipt_fails(fn, mut, f"{fn} probe[0]: hit=")

    def test_thermal_drift_line_rejects_mutation_and_duplicate(self) -> None:
        base = "Receipt: [`reports/phase10_v030_1m_receipt.json`](reports/phase10_v030_1m_receipt.json) (15 s thermal settle between modes, plus an end-of-run `sync_unstaggered_ri32_repeat` verifying `<2%` thermal drift: `76.31 -> 74.79 tok/s`, `p99 82.96 -> 83.70 ms`):"
        self._assert_readme_fails(
            base,
            base.replace("74.79", "70.00"),
            "Line.V030.ThermalDriftRepeat",
        )
        self._assert_readme_fails(
            base,
            base + "\n" + base.replace("74.79", "99.99"),
            "Line.V030.ThermalDriftRepeat: expected exactly 1 line",
        )

    def test_peak_notes_rejects_off_by_hundredth_outside_rounding_pair(self) -> None:
        self._assert_readme_fails(
            "**`-25.40 GiB` (`-44.1%`)** post-probes",
            "**`-25.39 GiB` (`-44.1%`)** post-probes",
            "T1.peak.notes",
        )

    def test_peak_notes_exception_scoped_to_documented_pair(self) -> None:
        # 1. Documented pair (57.595, 32.189) accepts exact Decimal delta (-25.41) as well as -25.40.
        self.assertEqual(
            self._verify_mutated_readme(
                "**`-25.40 GiB` (`-44.1%`)** post-probes",
                "**`-25.41 GiB` (`-44.1%`)** post-probes",
            ),
            [],
        )
        # 2. Unrelated pair (57.595, 32.199): exact Decimal delta is -25.40, display delta is -25.39.
        base_readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
        self.assertEqual(base_readme.count("`31.31 / 32.19 GiB`"), 1)
        exact_readme = base_readme.replace("`31.31 / 32.19 GiB`", "`31.31 / 32.20 GiB`", 1)
        disp_readme = exact_readme.replace(
            "**`-25.40 GiB` (`-44.1%`)** post-probes",
            "**`-25.39 GiB` (`-44.1%`)** post-probes",
            1,
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for entry in REPO_ROOT.iterdir():
                if entry.name not in ("README.md", "reports"):
                    (root / entry.name).symlink_to(entry)
            shutil.copytree(REPO_ROOT / "reports", root / "reports")
            target = root / "reports" / "phase10_v030_1m_receipt.json"
            data = json.loads(target.read_text(encoding="utf-8"))
            data["peak_gpu_gib"] = 32.199
            target.write_text(json.dumps(data), encoding="utf-8")

            (root / "README.md").write_text(exact_readme, encoding="utf-8")
            self.assertEqual(_VERIFIER.verify_all(root), [])

            (root / "README.md").write_text(disp_readme, encoding="utf-8")
            errs = _VERIFIER.verify_all(root)
            self.assertTrue(any("T1.peak.notes" in e for e in errs), f"Expected T1.peak.notes in {errs}")

    def test_coding_agent_questions_rejects_missing_null_and_non_list(self) -> None:
        for label, mut in (
            ("missing", lambda d: d["modes"]["horizonkv"].pop("questions")),
            ("none", lambda d: d["modes"]["horizonkv"].__setitem__("questions", None)),
            ("dict", lambda d: d["modes"]["horizonkv"].__setitem__("questions", {"0": {"passed": True}})),
        ):
            with self.subTest(case=label):
                self._assert_receipt_fails(
                    "phase9_coding_agent_qwen4_64k_receipt.json",
                    mut,
                    "Coding receipt HKV questions must be a list",
                )

    def test_removing_v030_receipt_references_fails(self) -> None:
        self._assert_readme_fails(
            "Receipt: [`reports/phase10_v030_1m_receipt.json`](reports/phase10_v030_1m_receipt.json) (15 s thermal settle between modes, plus an end-of-run `sync_unstaggered_ri32_repeat` verifying `<2%` thermal drift: `76.31 -> 74.79 tok/s`, `p99 82.96 -> 83.70 ms`):",
            "Receipt: removed",
            "Line.V030.ThermalDriftRepeat: expected exactly 1 line",
        )
        self._assert_readme_fails(
            "Receipt: [`reports/phase10_v030_crypto_receipt.json`](reports/phase10_v030_crypto_receipt.json)",
            "Receipt: removed",
            "reports/phase10_v030_crypto_receipt.json",
        )


if __name__ == "__main__":
    unittest.main()
