"""Automated Receipt & README Integrity Checker (`scripts/verify_receipts.py`).

Uses Python's standard library only. Verifies that every core published metric in
`README.md` resolves directly to a JSON receipt in `reports/`, with internal arithmetic
consistency (duration == tokens / throughput, harmonic mean of telemetry windows, exact
paired probe alignment between Stock and HorizonKV receipts, provenance checks, stale-claim
guards, and markdown link validation).
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from statistics import harmonic_mean


def _load(reports_dir: Path, name: str) -> dict:
    p = reports_dir / name
    if not p.exists():
        raise FileNotFoundError(f"Missing required receipt: {p}")
    return json.loads(p.read_text())


def verify_all(repo_root: Path) -> list[str]:
    reports = repo_root / "reports"
    readme = (repo_root / "README.md").read_text()
    errors: list[str] = []

    def check(cond: bool, msg: str) -> None:
        if not cond:
            errors.append(msg)

    def _verify_probes(receipt: dict, label: str, hits_key: str = "hits", total_key: str = "total_probes") -> None:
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

    # 1. Qwen4-35B 1M Stock vs HorizonKV paired alignment, provenance, arithmetic & README checks
    stock_1m = _load(reports, "phase8_qwen4_35b_stock_1m_receipt.json")
    hkv_1m = _load(reports, "phase8_qwen4_35b_1m_receipt.json")
    check(stock_1m["tokens"] == hkv_1m["tokens"] == 1048576, "1M token count mismatch between stock and HKV receipts")
    check(len(stock_1m["probes"]) == len(hkv_1m["probes"]) == 8, "1M probe count != 8")
    _verify_probes(stock_1m, "phase8_qwen4_35b_stock_1m_receipt.json")
    _verify_probes(hkv_1m, "phase8_qwen4_35b_1m_receipt.json")
    for sp, hp in zip(stock_1m["probes"], hkv_1m["probes"]):
        for k in ("pos", "depth", "key", "expected"):
            check(sp[k] == hp[k], f"1M probe mismatch on {k}: stock={sp[k]} vs hkv={hp[k]}")

    check(bool(hkv_1m.get("provenance")), "1M HKV receipt missing provenance block")
    if "prefill_elapsed_s" in hkv_1m:
        calc_tps = round(float(hkv_1m["tokens"]) / float(hkv_1m["prefill_elapsed_s"]), 1)
        check(
            abs(calc_tps - float(hkv_1m["prefill_tok_s"])) <= 0.5,
            f"1M prefill_tok_s ({hkv_1m['prefill_tok_s']}) disagrees with tokens/elapsed ({calc_tps})",
        )
    tel = hkv_1m.get("telemetry", [])
    if tel:
        hm = round(harmonic_mean(x["prefill_tok_s"] for x in tel), 1)
        check(
            abs(hm - float(hkv_1m["prefill_tok_s"])) <= 2.5,
            f"1M prefill_tok_s ({hkv_1m['prefill_tok_s']}) disagrees with telemetry harmonic mean ({hm})",
        )
        check(tel[-1]["tokens"] == 1048576, "1M telemetry does not end at 1,048,576")

    # Active GPU KV consistency (hot + decode working set == full_attn_gpu_kv_mib)
    hot_kv = float(hkv_1m["hot_attn_gpu_kv_mib"])
    ws_kv = float(hkv_1m["working_set_gpu_kv_mib"])
    active_kv = float(hkv_1m["full_attn_gpu_kv_mib"])
    check(abs((hot_kv + ws_kv) - active_kv) <= 0.1, f"1M active KV mismatch: {hot_kv} + {ws_kv} != {active_kv}")
    check(f"{active_kv:.2f} MiB" in readme, f"README missing active 1M HKV GPU KV {active_kv:.2f} MiB")

    hkv_hits = int(hkv_1m["hits"])
    hkv_tot = int(hkv_1m["total_probes"])
    check(f"{hkv_hits}/{hkv_tot}" in readme, f"README missing exact 1M HKV recall {hkv_hits}/{hkv_tot}")
    check(f"{hkv_1m['peak_gpu_gib']:.2f} GiB" in readme, f"README missing exact 1M HKV peak_gpu_gib {hkv_1m['peak_gpu_gib']:.2f} GiB")
    check(f"{hkv_1m['prefill_tok_s']:.1f} tok/s" in readme, f"README missing exact 1M HKV prefill_tok_s {hkv_1m['prefill_tok_s']:.1f} tok/s")
    check(f"{stock_1m['peak_gpu_gib']:.2f} GiB" in readme, f"README missing exact 1M Stock peak_gpu_gib {stock_1m['peak_gpu_gib']:.2f} GiB")

    # Require sustained live-refresh decode at all 3 cadences (ri=32, 16, 1)
    sd = hkv_1m.get("sustained_decode_1m", {})
    for rk in ("refresh_32", "refresh_16", "refresh_1"):
        check(rk in sd, f"1M receipt missing sustained_decode_1m.{rk}")
        if rk in sd:
            tps = float(sd[rk]["sustained_decode_tok_s"])
            check(f"{tps:.1f} tok/s" in readme, f"README missing 1M sustained decode {rk}: {tps:.1f} tok/s")

    # Block stale 1M/KV overclaims
    for forbidden in ("2,560.0×", "2,560×", "1.70× faster", "3,425×", "280.5 MiB", "29.2×", "3.7×", "86.04%", "35.20%", "0.8637", "18.9 ms/group", "1.38×", "DeepSeek-V4"):
        check(forbidden not in readme, f"README still contains stale/disallowed claim: {forbidden!r}")

    # 2. Phase-9 Verification receipt (KL/PPL, Qwen3 256K, single-group offload simulation)
    p9 = _load(reports, "phase9_groundbreaking_receipt.json")
    q3_256 = p9["qwen3_30b_256k_layerwise_nvme"]
    q3_tot = int(q3_256.get("total_probes", q3_256.get("n_probes", 8)))
    check(f"{q3_256['hits']}/{q3_tot}" in readme, f"README missing Qwen3-30B 256K recall {q3_256['hits']}/{q3_tot}")
    check(f"{q3_256['decode_tok_s']:.1f}" in readme, f"README missing Qwen3-30B 256K decode {q3_256['decode_tok_s']:.1f}")
    for ctx_k in ("32768", "65536"):
        row = p9["qwen4_long_context_kl"][ctx_k]
        check(f"{row['kl_nats']:.4f}" in readme, f"README missing Qwen4 {ctx_k} KL {row['kl_nats']:.4f}")

    off = p9["offload_head_to_head"]["horizonkv_nvme_box_bound_l4"]
    check(f"{off['bytes_read_per_query_mib']:.1f} MiB" in readme, f"README missing offload sim {off['bytes_read_per_query_mib']:.1f} MiB")
    check(f"{off['io_reduction_vs_full_offload_x']:.1f}×" in readme, f"README missing offload sim {off['io_reduction_vs_full_offload_x']:.1f}×")
    check(f"{off['io_reduction_vs_shadowkv_x']:.1f}×" in readme, f"README missing offload sim {off['io_reduction_vs_shadowkv_x']:.1f}×")
    check(f"{off['top32_exact_recall_pct']:.2f}%" in readme, f"README missing offload sim recall {off['top32_exact_recall_pct']:.2f}%")
    check(f"{off['single_group_nvme_query_ms']:.2f}" in readme, f"README missing offload sim {off['single_group_nvme_query_ms']:.2f} ms/group")
    check("single-group" in readme.lower() or "single group" in readme.lower(), "README must disclose single-group simulation methodology")

    # 3. Anti-saturation & query-latency honesty checks
    anti = _load(reports, "phase7_anti_saturation_receipt.json")
    nvme500 = _load(reports, "phase8_nvme_l4_500_receipt.json")
    t500 = anti["densities"]["500"]["Teacher full-KV (bf16)"]
    n500 = nvme500["densities"]["500"]["HKV+L4-NVMe (O(1) GPU+Host RAM)"]
    check("891.6" not in readme, "README still contains cross-receipt 891.6 tok/s Teacher prefill for N=500")
    check(f"{n500['query_s_total']:.2f}" in readme or f"{n500['query_s_total']:.1f}" in readme, f"README omits N=500 NVMe query time ({n500['query_s_total']} s)")
    check(f"{t500['query_s_total']:.2f}" in readme or f"{t500['query_s_total']:.1f}" in readme, f"README omits N=500 Teacher query time ({t500['query_s_total']} s)")

    # 4. Qwen3-30B strict prose ΔPPL honesty check (both 2304 and 8192 must appear)
    q3 = _load(reports, "phase8_qwen3_30b_moe_receipt.json")
    for ctx_k in ("2304", "8192"):
        dppl = q3["prose_strict_chunk1"][ctx_k]["delta_ppl_pct"]
        check(f"+{dppl:.2f}%" in readme, f"README omits Qwen3-30B strict prose ΔPPL +{dppl:.2f}% ({ctx_k})")

    # 5. DeepSeek MLA layerwise recall speed honesty check
    mla_r = _load(reports, "phase9_deepseek_mla_receipt.json")
    mla_64k = mla_r["recall_nvme_l4"]["65536"]
    check(f"{mla_64k['prefill_tok_s']:.1f}" in readme, f"README omits DeepSeek MLA 64K layerwise prefill speed ({mla_64k['prefill_tok_s']:.1f} tok/s)")

    # 6. Multi-file repo lookup benchmark check (if receipt present)
    ca_path = reports / "phase9_coding_agent_qwen4_64k_receipt.json"
    if ca_path.exists():
        ca = json.loads(ca_path.read_text())
        s_llm = ca.get("modes", {}).get("streamingllm", {})
        if s_llm:
            check(float(s_llm.get("peak_gpu_mib", 0.0)) < 45000.0, f"Coding receipt streamingllm peak_gpu_mib contaminated ({s_llm.get('peak_gpu_mib')} MiB)")
        hk_ca = ca.get("modes", {}).get("horizonkv", {})
        if hk_ca:
            if isinstance(hk_ca.get("questions"), list):
                recomp_pass = sum(1 for q in hk_ca["questions"] if bool(q.get("passed")))
                check(
                    recomp_pass == int(hk_ca["exact_pass"]),
                    f"Coding receipt HKV exact_pass={hk_ca['exact_pass']} != recomputed {recomp_pass}",
                )
            if "phase9_coding_agent_qwen4_64k_receipt.json" in readme:
                check(f"{hk_ca['exact_pass']}/{hk_ca['total_questions']}" in readme, "README missing coding receipt exact_pass")
                check(f"{hk_ca['prefill_tok_s']:.1f}" in readme, "README missing coding receipt HKV prefill_tok_s")

    # 6b. v0.3.0 1M Breakthroughs receipt (Async Prefetch + Zero-Copy Packed-Int8 + Exact Causality)
    v030_1m_path = reports / "phase10_v030_1m_receipt.json"
    if v030_1m_path.exists():
        v3 = json.loads(v030_1m_path.read_text())
        check(int(v3["tokens"]) == 1048576, "v0.3.0 1M receipt token count != 1,048,576")
        check(bool(v3.get("provenance")), "v0.3.0 1M receipt missing provenance block")
        _verify_probes(v3, "phase10_v030_1m_receipt.json", hits_key="recall_hits", total_key="recall_total")
        calc_v3_tps = round(float(v3["tokens"]) / float(v3["prefill_elapsed_s"]), 1)
        check(
            abs(calc_v3_tps - float(v3["prefill_tok_s"])) <= 0.5,
            f"v0.3.0 1M prefill_tok_s ({v3['prefill_tok_s']}) disagrees with tokens/elapsed ({calc_v3_tps})",
        )
        cp = v3.get("causality_proof", {})
        check(cp.get("strictly_causal") is True and float(cp.get("prefix_max_abs_logit_diff", 1.0)) == 0.0,
              "v0.3.0 1M receipt causality_proof did not verify 0.0 diff")
        if "phase10_v030_1m_receipt.json" in readme:
            check(f"{v3['prefill_tok_s']:.1f}" in readme, f"README missing v0.3.0 1M prefill {v3['prefill_tok_s']:.1f}")
            ab = v3.get("async_prefetch_decode_ab", {})
            for key_ab in ("async_staggered_ri32", "sync_unstaggered_ri32"):
                if key_ab in ab:
                    check(
                        f"{ab[key_ab]['sustained_decode_tok_s']:.1f}" in readme
                        or f"{ab[key_ab]['sustained_decode_tok_s']:.2f}" in readme,
                        f"README missing v0.3.0 1M {key_ab} decode tok/s",
                    )

    # 6c. v0.3.0 AES-256-GCM 131K 3-repeat interleaved crypto receipt
    v030_c_path = reports / "phase10_v030_crypto_receipt.json"
    if v030_c_path.exists():
        vc = json.loads(v030_c_path.read_text())
        check(int(vc["tokens"]) == 131072 and int(vc["n_sboxes"]) == 512, "v0.3.0 crypto receipt must be 131,072 tok / 512 sboxes")
        summ = vc.get("summary", {})
        check(summ.get("exact_decode_tokens_match_all_128") is True, "v0.3.0 crypto receipt decode mismatch")
        check(summ.get("all_5_tamper_vectors_rejected") is True, "v0.3.0 crypto receipt tamper check failed")
        check(summ.get("ephemeral_crypto_shred_verified_on_close") is True, "v0.3.0 crypto receipt shred check failed")
        if "phase10_v030_crypto_receipt.json" in readme:
            check(f"{summ['encrypted_decode_tok_s']['mean']:.2f}" in readme or f"{summ['encrypted_decode_tok_s']['mean']:.1f}" in readme,
                  "README missing v0.3.0 encrypted decode tok/s")
            check(f"{summ['plaintext_decode_tok_s']['mean']:.2f}" in readme or f"{summ['plaintext_decode_tok_s']['mean']:.1f}" in readme,
                  "README missing v0.3.0 plaintext decode tok/s")

    # 7. Llama 1M receipt honesty (if referenced, must disclose 0/8 recall and 16.48 GiB Host RAM)
    if "phase7_1m_proof_receipt.json" in readme:
        check("0/8" in readme, "README cites phase7_1m_proof_receipt.json without disclosing 0/8 recall")
        check("16.48 GiB" in readme, "README cites phase7_1m_proof_receipt.json without disclosing 16.48 GiB Host RAM")

    # 8. Llama Phase-7 prose honesty: must NOT mislabel %ΔNLL (+4.29%) as ΔPPL
    check("ΔPPL (`2.3K / 8K / 32K`" not in readme, "README mislabels Llama Phase-7 %ΔNLL as ΔPPL")

    # 9. vLLM quickstart snippet validity + stale test count checks
    for block in re.findall(r"```python\n(.*?)```", readme, flags=re.S):
        if 'mode="dc_box_demand"' in block or "mode='dc_box_demand'" in block:
            check(
                "allow_external_demand_attention=True" in block,
                "README vLLM snippet uses mode='dc_box_demand' without allow_external_demand_attention=True",
            )
    for stale_tc in ("59 tests", "9/9 unit", "6/6 CPU"):
        check(stale_tc not in readme, f"README has stale test count {stale_tc!r}")

    # 10. All relative markdown links in README must resolve to existing files
    for target in re.findall(r"\]\(([^)]+)\)", readme):
        if target.startswith(("http://", "https://", "#", "mailto:")):
            continue
        clean = target.split("#", 1)[0]
        if clean:
            check((repo_root / clean).exists(), f"Broken relative link in README: {target}")

    # 11. Prior-art completeness check
    for cite in ("Quest", "ArkVale", "OasisKV", "BasinKV", "oMLX", "LMCache", "FlexGen", "ShadowKV"):
        check(cite in readme, f"README Prior Art missing required citation: {cite}")

    # 12. PyTorch GPU (ROCm/CUDA) 610K MLA receipt check (required whenever cited in README)
    rocm_mla_name = "phase9_torch_mla_610k_rocm_receipt.json"
    if rocm_mla_name in readme:
        rm = _load(reports, rocm_mla_name)
        prov = rm.get("provenance", {})
        pf = rm["prefill"]
        cr = rm["cold_resume"]
        check(cr["device"] == "cuda", f"ROCm MLA receipt device != 'cuda': {cr['device']!r}")
        check(int(cr["tokens"]) == 610000, f"ROCm MLA receipt tokens != 610000: {cr['tokens']}")
        check(int(cr["layers"]) == 1, f"ROCm MLA receipt layers != 1: {cr['layers']}")
        check(bool(prov.get("torch_hip")), "ROCm MLA receipt missing provenance.torch_hip")
        check(bool(prov.get("gpu_name")), "ROCm MLA receipt missing provenance.gpu_name")
        check(bool(prov.get("torch_version")), "ROCm MLA receipt missing provenance.torch_version")
        check(bool(prov.get("gpu_arch")), "ROCm MLA receipt missing provenance.gpu_arch")
        check(str(prov.get("torch_hip")) in readme, f"README missing ROCm torch_hip {prov.get('torch_hip')!r}")
        check(str(prov.get("gpu_name")) in readme, f"README missing ROCm gpu_name {prov.get('gpu_name')!r}")
        check(str(prov.get("torch_version")) in readme, f"README missing ROCm torch_version {prov.get('torch_version')!r}")
        check(str(prov.get("gpu_arch")) in readme, f"README missing ROCm gpu_arch {prov.get('gpu_arch')!r}")
        calc_pf_tps = float(cr["tokens"]) / float(pf["prefill_sec"])
        check(
            abs(calc_pf_tps - float(pf["prefill_tok_per_sec"])) <= 1.0,
            f"ROCm MLA prefill_tok_per_sec ({pf['prefill_tok_per_sec']}) disagrees with tokens/sec ({calc_pf_tps:.1f})",
        )
        check(cr["needle_hits"] == "8/8", f"ROCm MLA receipt needle_hits != 8/8: {cr['needle_hits']!r}")
        check(cr["cross_block_span_hits"] == "8/8", f"ROCm MLA receipt span_hits != 8/8: {cr['cross_block_span_hits']!r}")
        check(int(cr["host_ram_bytes"]) == 0, f"ROCm MLA receipt host_ram_bytes != 0: {cr['host_ram_bytes']}")
        check(f"{pf['prefill_tok_per_sec']:,.1f} tok/s" in readme, f"README missing ROCm MLA prefill {pf['prefill_tok_per_sec']:,.1f} tok/s")
        check(f"{cr['gpu_kv_vram_mib']:.3f} MiB" in readme, f"README missing ROCm MLA gpu_kv_vram_mib {cr['gpu_kv_vram_mib']:.3f} MiB")
        check(f"{cr['gpu_kv_compression_x']:.2f}×" in readme, f"README missing ROCm MLA compression {cr['gpu_kv_compression_x']:.2f}×")
        check(f"{cr['resume_open_ms']:.2f} ms" in readme, f"README missing ROCm MLA resume_open_ms {cr['resume_open_ms']:.2f} ms")
        check(f"{cr['cold_first_query_ms']:,.2f} ms" in readme, f"README missing ROCm MLA cold_first_query_ms {cr['cold_first_query_ms']:,.2f} ms")
        check(f"{cr['pcie_total_h2d_mib_all_layers']:.4f} MiB" in readme, f"README missing ROCm MLA PCIe H2D {cr['pcie_total_h2d_mib_all_layers']:.4f} MiB")
        check(f"{cr['pcie_reduction_vs_full_reload_x']:.1f}×" in readme, f"README missing ROCm MLA PCIe reduction {cr['pcie_reduction_vs_full_reload_x']:.1f}×")
        check(f"{cr['selected_payload_kib_per_layer']:.2f} KiB/layer" in readme, f"README missing ROCm MLA selected KV {cr['selected_payload_kib_per_layer']:.2f} KiB/layer")

    # 13. PyTorch GPU 60-layer 610K MLA receipt check (required whenever cited in README)
    rocm_60l_name = "phase9_torch_mla_610k_60l_rocm_receipt.json"
    if rocm_60l_name in readme:
        rm60 = _load(reports, rocm_60l_name)
        pf60 = rm60["prefill"]
        cr60 = rm60["cold_resume"]
        check(cr60["device"] == "cuda", f"ROCm 60L MLA receipt device != 'cuda': {cr60['device']!r}")
        check(int(cr60["tokens"]) == 610000, f"ROCm 60L MLA receipt tokens != 610000: {cr60['tokens']}")
        check(int(cr60["layers"]) == 60, f"ROCm 60L MLA receipt layers != 60: {cr60['layers']}")
        check(int(cr60["host_ram_bytes"]) == 0, f"ROCm 60L MLA receipt host_ram_bytes != 0: {cr60['host_ram_bytes']}")
        check(cr60["needle_hits"] == "480/480", f"ROCm 60L MLA receipt needle_hits != 480/480: {cr60['needle_hits']!r}")
        check(f"{cr60['gpu_kv_vram_mib']:.3f} MiB" in readme, f"README missing ROCm 60L gpu_kv_vram_mib {cr60['gpu_kv_vram_mib']:.3f} MiB")
        check(f"{pf60['prefill_tok_per_sec']:,.1f} tok/s" in readme, f"README missing ROCm 60L prefill {pf60['prefill_tok_per_sec']:,.1f} tok/s")
        check(f"{cr60['pcie_total_h2d_mib_all_layers']:.4f} MiB" in readme, f"README missing ROCm 60L H2D {cr60['pcie_total_h2d_mib_all_layers']:.4f} MiB")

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
