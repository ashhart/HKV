# HorizonKV (HKV)

[![CI](https://github.com/ashhart/HKV/actions/workflows/ci.yml/badge.svg)](https://github.com/ashhart/HKV/actions/workflows/ci.yml)

![HorizonKV v0.9.0](assets/horizonkv_v040_banner.png)

**Adaptive tiered KV cache offloading, fused Metal and HIP/CUDA Zero-Drop Moment-Residual FlashDecode, disk-streamed `.mbox` NVMe moment boxes, RoPE-invariant content-only MLA Gibbs calibration, and mean-centered Walsh-Hadamard 2/3/4-bit cold KV across frozen MLA, MHA, GQA, Sparse MoE, Hybrid QSA / Gated-DeltaNet, and Delta-Softmax Transformers: bounded `O(1)` active GPU KV working set, Theorem 2b deterministic L2 output error certificates, `0 B` extra-storage absorbed MLA latent residuals, zero-padding arbitrary multiple-of-8 Zig SIMD WHT quantization, online log-mass KV folding and agent span supersession, chained-key Zig radix cold storage, adaptive Host-RAM / NVMe auto-tiering, universal zero-drift layerwise Flash L4 prefill, and optional per-session AEAD encryption with crypto-shredding.**

**Technical report (proofs of Theorems 1, 2, 2b and Proposition 1, `v0.8.0` fused kernels, and full four-architecture evaluation):** [`TECHNICAL_REPORT.md`](TECHNICAL_REPORT.md)

HorizonKV (`v0.9.0`, MIT) attaches to frozen pretrained models with zero weight retraining. It keeps GPU KV memory flat (for example `16.16 MiB` active GPU KV at `16K` on `DeepSeek-Coder-V2-Lite-4bit` vs `4,387.50 MiB` stock = `271.5×`, and `51.83 MiB` active full-attention GPU KV at `1,048,576` tokens on `Qwen4-35B-A3B` vs `25.00 GiB` stock), fuses 1-slot Zero-Drop Value Moment Residuals directly into Metal (`palimpsest_flash_decode_int8_v4`) and portable HIP/CUDA Split-K FlashDecode with disk-streamed `.mbox` NVMe moment boxes (boosting `Qwen2.5-7B-1M-4bit` `wht4` / `wht3` residual decode **`23.4×` to `24.6×`** to **`23.19–27.96 tok/s`** and `Phi-3.5-mini-4bit` `1,024`-group MHA residual decode **`15.5×` to `35.1×`** while cutting Host RAM **`65.6×` to `65.8×`** to `0.42 MiB` / `2.90 MiB`), adds RoPE-invariant content-only MLA Gibbs calibration and direct rotated-space WHT Stage-2 scoring (cutting `DeepSeek-Coder-V2-Lite-4bit` `16K` `ri=16` WHT-4 KL **`21.2×`** from `0.048122` to **`0.002270`** at `32/32` top-1, `25.85 tok/s`, `0.00 MiB` Host RAM, and `0 B` extra disk, and cutting `ri=1` KL **`3.40×`**), compresses `60L × 1M` DeepSeek-V3 cold `.blk` files from `64.37 GiB` `fp16` to **`16.54 GiB`** at `wht4` and **`12.52 GiB`** at `wht3` (Section 1a), runs zero-drift layer-by-layer Flash L4 prefill across GQA (Llama, Qwen2/3, Mistral, Gemma3, Cohere, OLMo2), Qwen3.5 hybrid, DeepSeek MLA (both MLX and PyTorch/CUDA/MPS), and Qwen4 (`2,301.7 tok/s`, `8/8` recall, `0` dropped tokens on `Qwen2.5-7B-Instruct-1M-4bit` at `32K`), adapts cold storage smoothly across Host RAM and NVMe SSD, hides `83 ms` NVMe decode refresh stalls behind staggered 1-step-ahead async prefetch (`p99 = 15.60 ms`, `82.98 tok/s` sustained at `1M`), and encrypts every cold NVMe block, `.mbox` moment box, and manifest with per-session AES-256-GCM AEAD ([`SECURITY.md`](SECURITY.md)). Persistent cold Host RAM stays `0 B` on chronological NVMe streams including resumed sessions and absorbed MLA with `value_residual=True`, and stays under `1–3 MiB` (`0.42 MiB` on `Qwen2.5-7B`, `2.90 MiB` on `1,024`-group `Phi-3.5`) on disk-backed GQA/MHA with `value_residual=True` (unordered streaming GQA `L2->L4` eviction allocates an `8 B/tok` `O(T)` position map, eliminated by chronological `prefill(mode="layerwise")`).

## What is new in `v0.9.0`

Standardized external benchmarks (official RULER 32K/64K and unmodified `THUDM/LongBench-v2`), multi-OS GitHub Actions CI + PyPI release automation, and end-to-end TensorFold Zig cold-tier wiring:

1. **Standardized External Benchmarks: Official RULER (32K & 64K) and `THUDM/LongBench-v2`** ([`scripts/58_bench_ruler_longbench_v2.py`](scripts/58_bench_ruler_longbench_v2.py), Section 1.0): Evaluates HorizonKV head-to-head against Stock Full KV and L4-off GPU eviction across three real pretrained architectures (`Qwen4-35B-A3B-4bit`, `DeepSeek-Coder-V2-Lite-4bit` MLA, and `Qwen2.5-7B-1M-4bit` GQA) on all five RULER tasks (`niah_multikey_2`, `niah_multivalue`, `niah_multiquery`, 4-hop `vt`, and `cwe`) and unmodified 6-domain `THUDM/LongBench-v2`. On `Qwen4-35B-A3B` at `64K`, `hkv_qwen4_l4` scores **`86.5%`** vs `87.5%` Stock (`95.0%` CWE, `87.5%` VT, `100%` MV/MQ) and matches Stock **`11/11`** on LongBench v2 (`6/11 = 54.55%`) at **`31.5×`** smaller GPU KV (`51.30` vs `1,614.38 MiB`) and faster 64K prefill (`2,371.0` vs `2,320.6 tok/s`). On `DeepSeek-Coder-V2-Lite` MLA at `32K`, `hkv_v08_res_wht4` beats `hkv_drop_int8` (`55.0%` vs `52.5%` RULER, `1.78×` smaller NVMe, `20.73` vs `18.99 tok/s`) and beats Stock on LongBench v2 (`2/11` vs `1/11`) at **`195.6×`** smaller GPU KV (`44.45` vs `8,694.00 MiB`) and `0.00 MiB` Host RAM. On `Qwen2.5-7B-1M` GQA at `64K`, `hkv_drop_int8` matches Stock exactly at **`63.5%`** RULER and `3/11` LongBench v2 (`80.8×` smaller GPU KV, vs `35.0%` L4-off GPU eviction), while `hkv_v08_res_wht4` saves `1.51×` NVMe disk and matches LongBench v2 (`3/11`) with an honest 4-bit rounding tradeoff on verbatim 7-digit strings (`47.5%`).
2. **Multi-OS GitHub Actions CI & PyPI Release Automation** ([`.github/workflows/ci.yml`](.github/workflows/ci.yml), [`.github/workflows/release.yml`](.github/workflows/release.yml), [`pyproject.toml`](pyproject.toml)): Runs automated `ubuntu-latest`, `windows-latest`, and `macos-15` test matrices, `verify_receipts.py` across all 24 tables, C99 `-Wall -Wextra -Werror` header checks on `hkv_native.h`, and wheel builds on every push/PR, plus OIDC Trusted Publishing to PyPI on tagged releases.
3. **TensorFold Zig Cold-Tier Integration & Qwen4 `.sbox` Spec Fix** ([`ashhart/TensorFold#12429`](https://github.com/ashhart/TensorFold/pull/12429), [`horizonkv/handoff.py`](horizonkv/handoff.py), [`SESSION_FORMAT.md`](SESSION_FORMAT.md), Issues `#27` & `#28`): Wires `hkv_radix.zig`, `hkv_cold_tier.zig` (`HkvColdStore` + `Qwen4HandoffExporter`), and `--horizon-kv DIR` (refused under `--confidential`) into TensorFold. Cross-repo Zig -> Python tests verified 4/4 `.hkvnode` records, bit-exact `.xq` screening, exact 32-token cut-point walk, and `hkv verify-handoff --reference` with `exact_match=True` (`hot_max_abs_diff=0.0`). Also fixed the Qwen4 `.sbox` record-size validator in `horizonkv/handoff.py` (`2 * Di + 4` bytes including the `uint16` alignment pad) and aligned `SESSION_FORMAT.md` AEAD framing docs (`+20 B` per record).

### `v0.8.3` milestones (retained in `v0.9.0`)

Cross-engine handoff specification, bit-exact comparator CLI, native C99 ABI header, and prior-art update completing the HorizonKV-side deliverables for Issues `#27` and `#28`:

1. **Versioned Binary Session & Radix Format Spec + Bit-Exact Handoff Comparator** ([`SESSION_FORMAT.md`](SESSION_FORMAT.md), [`horizonkv/handoff.py`](horizonkv/handoff.py), [`horizonkv/cli.py`](horizonkv/cli.py), Issue `#27`): Documents exact little-endian binary record layouts for Qwen4 (`version=2`: `.kv`, `.idx`, `.sbox`, `.xq`, `state.npz`), Torch MLA (`format_version=1`: `.mla.blk`, `.mla.box`, `.mla.sbox`, `hot_state.pt`), and `.hkvnode` (`RADIX_FORMAT_VERSION=1`, 160-byte header). Adds `horizonkv.compare_session_handoff()` and cross-platform `hkv verify-handoff <dir> [--reference <ref_dir>]` (zero MLX dependency) to check foreign-written sessions bit-for-bit against HorizonKV reference sessions.
2. **Standalone C99 Header for `libhkv_native` & Radix Cold Tier** ([`horizonkv/_native/hkv_native.h`](horizonkv/_native/hkv_native.h), [`pyproject.toml`](pyproject.toml), Issue `#28`): Ships a verified C99 header declaring all 23 `pub export fn` symbols across `hkv_native.zig`, `hkv_radix.zig`, `hkv_wht.zig`, and `hkv_eps.zig` (packaged inside wheels alongside `.zig` and `.cu` sources) so TensorFold or C/C++/CUDA hosts can link `libhkv_native` directly.
3. **Prior Art Citation Update**: Adds `QCC-Transformer` (Zhang et al., 2026) to the Prior Art section below and [`TECHNICAL_REPORT.md`](TECHNICAL_REPORT.md), distinguishing its output-aware mid-generation lookahead/block replacement from HorizonKV's query-aware tiered storage and moment-residual architecture.

### `v0.8.2` milestones (retained in `v0.8.3`)

Community systems and serving patch release merging PRs `#45`, `#46`, and `#47` from `@MatheMatrix`:

1. **Zero-Read-Amplification Layerwise L4 Prefill for Qwen4-MoE** ([`palimpsest/mlx_x0/qwen4_hkv.py`](palimpsest/mlx_x0/qwen4_hkv.py), [`horizonkv/attach.py`](horizonkv/attach.py), [`horizonkv/__init__.py`](horizonkv/__init__.py), PR `#47`): Adds `prefill_qwen4_layerwise_l4()` under `horizonkv.prefill(..., mode="layerwise")`, eliminating `O(T^2)` NVMe read amplification on Qwen4 (`5.85 GB / 20.88 GB / 67.29 GB -> 0 B` L4 reads at 32K / 64K / 128K) while keeping `mode="auto"` streaming bounded at 1M context. Verified on Apple M4 Max (`Qwen4-35B-A3B-4bit`): cuts 128K prefill by `39.0 s` (`148.46 s -> 109.46 s`, faster than Stock MLX `113.09 s`) with `0.0625` 4K max logit diff (bf16 ULP), `4/4` NIAH recall, and `12/12` 64K dense multi-fact recall at `58.86 tok/s`.
2. **Live vLLM v1 Multi-Step Chunked Prefill & Empty-Save Support** ([`horizonkv/vllm_connector.py`](horizonkv/vllm_connector.py), PR `#46`): Tracks in-flight multi-step chunked prefill across `scheduled_cached_reqs` (accumulating `block_ids` and emitting one atomic full-prefix `RequestSaveSpec` on the final chunk, cleaned on abort/`finished_req_ids`/`close()`), and treats explicitly bound `HorizonConnectorMetadata` with `requests_to_save == {}` on decode and intermediate chunks as a clean no-op. Verified on a live `vLLM 0.36.0` server (NVIDIA A40 48 GB, `DeepSeek-V2-Lite-Chat` bf16): 16K cold prefill persisted to NVMe and cold-reloaded in `894–902 ms` after full server restart with 100% output parity.
3. **Thread-Local Aligned `mmap` Buffer Pool for Linux `O_DIRECT`** ([`horizonkv/direct_io.py`](horizonkv/direct_io.py), PR `#45`): Reuses per-thread 4 KiB-aligned `mmap` bounce buffers (`use_buffer_pool=True` default, up to `8 MiB`/thread with geometric growth from `256 KiB` and safe one-shot fallback for oversized or re-entrant borrows), avoiding kernel `mmap_lock` contention and TLB shootdowns under `QD=16` concurrent reads. Verified on Linux NVMe `O_DIRECT` (4 GiB file): `1.89×` to `2.87×` speedup (`Seq Read`: `1,204 -> 2,295.7 MiB/s`; `64K QD=16`: `248.5 -> 712.3 MiB/s`).

### `v0.8.1` milestones (retained in `v0.8.2`)

Focused patch release resolving the two remaining community items from Issues `#31` (`@anitguru`) and `#42` (`@lnsy2008`):

1. **Zero-Drift Layerwise Flash L4 Prefill for PyTorch/CUDA/MPS MLA** ([`horizonkv/torch_mla.py`](horizonkv/torch_mla.py), [`horizonkv/__init__.py`](horizonkv/__init__.py), [`scripts/53_bench_hf_torch_mla_e2e.py`](scripts/53_bench_hf_torch_mla_e2e.py), Issue `#31`): Adds `prefill_torch_mla_layerwise_l4()` supporting both `DeepseekV3ForCausalLM` (`(cos, sin)` RoPE) and `DeepseekV2ForCausalLM` (`q_lora_rank=None` and complex `freqs_cis` RoPE). Runs exact causal SDPA layer by layer with zero cold L4 lookups during prefill, streaming evicted cold latents straight to NVMe while bounding transient KV memory via `kv_expand_budget_mib` (automatically switching to online-softmax KV-block tiling above budget) and computing `lm_head` only on the last prompt token. Wired into `scripts/53_bench_hf_torch_mla_e2e.py --prefill-mode auto|layerwise|streaming` (default `auto` -> `layerwise` when `long_len > hot_window`), eliminating multi-layer streaming prefill drift and 16K OOM pressure on discrete GPUs.
2. **Cross-Platform Windows Portability for `l4_archive.py` / `.mbox` & Verified Blackwell Native CUDA** ([`palimpsest/mlx_x0/l4_archive.py`](palimpsest/mlx_x0/l4_archive.py), [`horizonkv/_gen_gc.py`](horizonkv/_gen_gc.py), [`horizonkv/radix.py`](horizonkv/radix.py), [`WINDOWS.md`](WINDOWS.md), Issue `#42`): Guards POSIX-only `fcntl`/`resource` and optional `mlx.core` imports in `palimpsest/mlx_x0/l4_archive.py`, adds `O_BINARY` to every `_L4FDPool` open, and adds thread-safe Windows `_pwrite_all`/`_pread_all` fallbacks (with write-handle cleanup on pool eviction/retire) so disk-streamed `.mbox` archives and encrypted tests run directly on Windows without MLX. Records `@lnsy2008`'s independent Windows 11 RTX 5070 verification (`198 passed, 0 failed`; `16/16` native CUDA FlashDecode tests on Blackwell `sm_120`, `21.4×` speedup at `16K`) in [`WINDOWS.md`](WINDOWS.md).

### `v0.8.0` milestones (retained in `v0.8.1`)

Kernel and systems release closing all three `v0.7.0` engineering gaps from [`TECHNICAL_REPORT.md`](TECHNICAL_REPORT.md) Section 7 alongside eight merged community pull requests:

1. **Fused Metal & Portable HIP/CUDA FlashDecode with Native 1-Slot Zero-Drop Residual** ([`palimpsest/mlx_x0/flash_decode.py`](palimpsest/mlx_x0/flash_decode.py), [`horizonkv/csrc/flash_decode_int8.cu`](horizonkv/csrc/flash_decode_int8.cu), [`horizonkv/flash_decode_cuda.py`](horizonkv/flash_decode_cuda.py), [`palimpsest/mlx_x0/engine.py`](palimpsest/mlx_x0/engine.py)): Upgrades Metal FlashDecode to `palimpsest_flash_decode_int8_v4` (all `DK in {32..256}` multiples of 32, including `Phi-3.5` `DK=96`) and extends the HIP/CUDA Split-K combine kernel with optional `(res_v, res_log_z)` inputs fused inside warp-0 online log-sum-exp reduction (`-inf` disables per head in one branch). `X0LayerState` now routes `C == 1` `value_residual=True` directly through `flash_decode_int8_metal` with 100% GPU-resident Gibbs Variational Calibration on intermediate steps `1..ri-1` (`0` extra NVMe reads), boosting `Qwen2.5-7B` (`8K`) residual decode **`8.47×` to `24.6×`** (`3.30 -> 27.96 tok/s` `int8`, `0.99 -> 23.19 tok/s` `wht4`, `0.96 -> 23.57 tok/s` `wht3`) and `Phi-3.5` (`8K`, `1,024` groups) residual decode **`15.5×` to `35.1×`** (`0.44 -> 6.83 tok/s` `int8`, `0.16 -> 5.61 tok/s` `wht4`) while making `ri=16` and `ri=1` apples-to-apples (Section 1a).
2. **Disk-Streamed `.mbox` NVMe Moment Boxes with Atomic AEAD Persistence** ([`palimpsest/mlx_x0/l4_archive.py`](palimpsest/mlx_x0/l4_archive.py), [`horizonkv/gqa_cache.py`](horizonkv/gqa_cache.py)): Moves GQA/MHA per-block moment summaries onto NVMe `.mbox` files beside `.blk` and `.box` via `_L4FDPool`, slashing `value_residual=True` Host RAM **`65.6×` to `65.8×`** (`27.54 -> 0.42 MiB` on `Qwen2.5-7B 8K`; `190.94 -> 2.90 MiB` on `Phi-3.5 8K`), streaming `.mbox` in parallel float32 BLAS passes, and persisting `.mbox` + `_l4_res_*` atomically with AES-256-GCM `"mbox"` domain encryption, private delta append, tamper detection, and generation GC.
3. **RoPE-Invariant Content-Only MLA Gibbs Calibration & Direct Rotated-Space WHT Stage-2 Scoring** ([`horizonkv/mla.py`](horizonkv/mla.py), [`horizonkv/torch_mla.py`](horizonkv/torch_mla.py), [`horizonkv/wht_quant.py`](horizonkv/wht_quant.py)): Anchors intermediate MLA Gibbs calibration strictly on the RoPE-free content channel `q_abs . c_res` (eliminating `pe_res` rotary phase interference on `ri > 1`) and rotates Stage-2 MLA queries once via `rht_forward_any()` to score WHT-4/3 candidates directly in rotated space (`invert_rht=False`, skipping `O(N D log D)` inverse FWHTs). On real `DeepSeek-Coder-V2-Lite-4bit` (`16K` unique code), `mla_res_wht4_ri16` cuts KL **`21.2×`** vs `mla_drop_wht4_ri16` (`0.048122 -> 0.002270`), hits **`32/32` top-1**, runs at **`25.85 tok/s`** at `0.00 MiB` Host RAM and `0 B` extra disk, and `ri=1` WHT-4/3 speeds up `1.40×` to `1.45×` (`3.16 -> 4.42 tok/s`, `3.25 -> 4.71 tok/s`).
4. **Community Contributions & Cross-Platform Hardening**: Merged PR `#32` (`@discochuck`, dual-path INT4/INT8 MLA packing in [`horizonkv/quantmla.py`](horizonkv/quantmla.py)), PR `#33` (`@h2ocloud`, aarch64 NVPL LAPACK `svdvals` fallback in [`palimpsest/operators/rank_reduce.py`](palimpsest/operators/rank_reduce.py)), PR `#35` (`@Jakevin`, Qwen4 `refresh_phase`/`flush_phase` persistence and `.state` property), and PRs `#36`, `#39`, `#40`, `#41`, `#44` (`@lnsy2008`, Windows binary I/O for `HorizonWHTColdArchive`, `RadixColdStore`, and `DirectIOFile`, Windows write-handle cache and read-handle pool, `hkv run/chat` `_require_mlx()`, `ninja` in `cuda` extra, and FlashDecode toolchain skip guard), hardened Windows `_pwrite_all` under `_WRITE_FD_LOCK` and short-write retry in `wht_quant.py`, and fixed Issue `#31` (`@anitguru`) in [`scripts/53_bench_hf_torch_mla_e2e.py`](scripts/53_bench_hf_torch_mla_e2e.py) (native `transformers >= 5` `DeepseekV2ForCausalLM` load, dtype-aware `bf16`/`fp16` Check 1 tolerance, and automatic `--chunk-size` VRAM guard).

### `v0.7.0` milestones (retained in `v0.8.0`)

Cross-architecture production release bringing Zero-Drop Moment Residuals, Mean-Centered WHT 4-bit/3-bit cold KV, and Theorem 2b tightened certificates live across absorbed MLA (MLX + PyTorch/CUDA/MPS), dense 32-head MHA, and GQA, accompanied by a publication-grade technical report ([`TECHNICAL_REPORT.md`](TECHNICAL_REPORT.md)):

1. **Absorbed MLA Zero-Byte Latent Moment Residual + Centered WHT-4/3 (MLX & PyTorch/CUDA/MPS)** ([`horizonkv/mla.py`](horizonkv/mla.py), [`horizonkv/torch_mla.py`](horizonkv/torch_mla.py), [`horizonkv/handoff.py`](horizonkv/handoff.py)): In absorbed MLA (`DeepSeek-V2/V3/R1`, `Kimi-K2`), the compressed latent `c_KV` acts as both key and value, so `.mla.box` midpoints provide pruned-tail residuals at **`0 B` extra disk and `0.00 MiB` Host RAM** via an exact 4-line online log-sum-exp merge before `W_UV`, with Gibbs Variational Calibration between refresh steps (`value_residual=True`, `cold_quant="int8"|"wht4"|"wht3"`). On real `DeepSeek-Coder-V2-Lite-4bit` (`16K` unique code, `16.16 MiB` GPU KV = `271.5×` smaller than stock), `mla_res_int8` cuts KL `2.11×` and MAE `35.0%` at `0 B` extra storage, and `mla_res_wht4` cuts `.blk` NVMe bytes `1.97×` while matching exact stock perplexity (`1.0004` vs `1.0004`, `32/32` top-1). On PyTorch `TorchHorizonMLACache`, `wht4` (`296 B/tok`, `3.89×` vs `fp16`) projects `60L × 1M` DeepSeek-V3 `.blk` storage to **`16.54 GiB`** (`12.52 GiB` at `wht3`, `5.14×`), both with `8/8` recall and exact `validate_session_handoff()` checksum verification; live `8L` HF `DeepseekV3ForCausalLM` on `mps` cuts KL `2.82×` to `2.93×` and improves top-1 from `9/16` to `13/16` (Section 1a).
2. **Live MLX GQA & Non-Power-of-2 MHA WHT-4/3 + Zero-Padding Chunking** ([`horizonkv/wht_quant.py`](horizonkv/wht_quant.py), [`palimpsest/mlx_x0/l4_archive.py`](palimpsest/mlx_x0/l4_archive.py), [`horizonkv/gqa_cache.py`](horizonkv/gqa_cache.py), [`horizonkv/attach.py`](horizonkv/attach.py)): `wht_dim_chunks()` decomposes any multiple-of-8 head dimension into power-of-2 Zig SIMD blocks with zero padding (such as `Phi-3.5`'s `head_dim=96 -> (64, 32)`), wired directly into `horizonkv.attach(..., value_residual=True, cold_quant="wht4"|"wht3")` with atomic save/load persistence. On real 32-head `Phi-3.5-mini-instruct-4bit` (`8K` unique code, `1,024` NVMe groups managed by `_L4FDPool`), `value_residual=True` cuts KL **`238.6×`** (`0.581278 -> 0.002436`, PPL `2.3460 -> 1.2215` vs `1.2559` stock), and even `96=(64,32)` chunked `wht3` beats `int8` drop by **`30.0×` KL** (`32/32` top-1) at `2.38×` smaller `.blk` files. On live `Qwen2.5-7B-Instruct-1M-4bit` (`8K` unique code), `value_residual=True` cuts KL `4.60×`, and both `wht4` and `wht3` beat `int8` drop on KL, cosine, MAE, and PPL (Section 1a).
3. **Theorem 2b Tightened Self-Normalized Convex-Hull Certificate** ([`horizonkv/eps_attention.py`](horizonkv/eps_attention.py), [`TECHNICAL_REPORT.md`](TECHNICAL_REPORT.md)): Caps the linear Theorem 2 certificate with the exact self-normalized convex-hull bound `a_max * max_b(rho_v_b + ||v_bar_b - o_P_hat||_2) + da * ||o_E - o_P_hat||_2`, tightening the deterministic output L2 certificate by an order of magnitude (`124.6 -> 12.91` mean bound on `56_bench_v070_frontier_multimodel.py`) with `0.0%` violation (`24/24` holds).

### `v0.6.0` milestones (retained in `v0.7.0`)

Algorithmic and native Zig SIMD release targeting the dense-context retrieval ceiling and `int8` cold storage ceiling of frozen-model KV offloading:

1. **Zero-Drop Value Moment Residuals & Certified Epsilon-Exact Adaptive Attention** ([`horizonkv/_native/hkv_eps.zig`](horizonkv/_native/hkv_eps.zig), [`horizonkv/eps_attention.py`](horizonkv/eps_attention.py), [`palimpsest/mlx_x0/l4_archive.py`](palimpsest/mlx_x0/l4_archive.py), [`palimpsest/mlx_x0/engine.py`](palimpsest/mlx_x0/engine.py)): replaces naive pruned-block zeroing with per-block Box-cap-Ball upper bounds, exact Jensen partition lower bounds, and compact centered value moments (`v_bar`, `rho_v`). Provides a deterministic output L2 error certificate (`20/20` hold across real `Qwen2.5-7B` heads) and merges all pruned cold blocks into GPU softmax via an exact 1-slot online log-sum-exp residual merge (`horizonkv.attach(..., value_residual=True)`). On live `Qwen2.5-7B-Instruct-1M-4bit` at `8,192` unique dense-code tokens, `value_residual=True` cuts KL divergence vs Stock Full KV by `6.84×` (`0.03034 -> 0.00443`), cuts logit MAE by `2.28×` (`0.2152 -> 0.0944`), and cuts max logit diff by `1.88×` (`1.246 -> 0.664`).
2. **Mean-Centered Fast Walsh-Hadamard (RHT) 2/3/4-bit + 1-bit QJL Cold KV** ([`horizonkv/_native/hkv_wht.zig`](horizonkv/_native/hkv_wht.zig), [`horizonkv/wht_quant.py`](horizonkv/wht_quant.py)): pure-Zig `@Vector(4, f32)` SIMD randomized Hadamard butterfly transforms + optimal Gaussian Lloyd-Max 2/3/4-bit codecs + optional 1-bit QJL unbiased inner-product residual. Streaming per-group mean centering (frozen from the first 64 cold tokens) removes massive model key-bias spikes (`39.5×` `||mu_K||/||dK||` on real `Qwen2.5-7B` layers 0 and 27) via exact softmax shift-invariance. On `16,384` unique dense Python/Zig code tokens (`16/991 = 1.61%` cold blocks read), Centered WHT-4 (`3.88×` smaller than `fp16`) cuts KL by `1.85×` and MAE by `41.2%` vs `int8` fixed-drop, and even Centered WHT-3 (`5.12×` smaller than `fp16`, `2.64×` smaller than `int8`) still beats `int8` fixed-drop on cosine, KL, and MAE (Section 1b).
3. **Online Log-Mass KV Folding & Agent Span Supersession** ([`horizonkv/kv_folding.py`](horizonkv/kv_folding.py), [`HorizonWHTColdArchive`](horizonkv/wht_quant.py)): folds near-duplicate keys with exact softmax-preserving `log(w)` multiplicity (`0.0` key error and bit-exact softmax on exact duplicates) and tracks named logical spans (`file:*`, `think:*`, `tool:*`) so superseded file versions and closed reasoning drafts physically reclaim NVMe cold blocks via `supersede_span()` + `compact()` (`12.41×` vs `fp16` on a 5-file multi-edit + closed-`<think>` agent trace).

### `v0.5.4` milestones (retained in `v0.6.0`)

Patch release delivering the HorizonKV-side building blocks for community RFCs `#27` (cross-engine CUDA/MLX prefill handoff) and `#28` (native Zig chained-key radix cold tier for TensorFold):

1. Cross-engine handoff validation and `model_fingerprint` / `model_hash` checks ([`horizonkv/handoff.py`](horizonkv/handoff.py), Issue `#27`): `compute_model_fingerprint()` computes canonical SHA-256 digests from model configs, dicts, or strings; all session savers and loaders (`TorchHorizonMLACache`, `TorchHorizonMLASession`, Qwen4, MLX MLA, GQA, Delta-Softmax, and `horizonkv.save_session` / `load_session`) now support `model_fingerprint` / `expected_model_fingerprint` and refuse mismatched, missing, or tampered fingerprints by name before reading any payload file; and `validate_session_handoff()` verifies manifest versions, layer schema, path containment, offset uniformity, and exact on-disk payload byte sizes without loading tensors onto GPU.
2. Native Zig and Python chained-key radix cold-tier archive ([`horizonkv/_native/hkv_radix.zig`](horizonkv/_native/hkv_radix.zig), [`horizonkv/radix.py`](horizonkv/radix.py), Issue `#28`): implements `O(page)` chained SHA-256 radix keys (`root_key` binding `format_version`, per-family `page_tokens`, `model_fingerprint`, and `layer_schema_hash`; `key(node) = sha256(domain || parent_key || len || page_tokens_le32)`), immutable 160-byte `.hkvnode` binary framing with SHA-256 verification, cut-point recurrent snapshot ancestor lookup (`find_nearest_recurrent_ancestor()` returning the exact snapshot and minimal re-prefill gap), Zig `@Vector` SIMD certified `[L, U]` screening over shared per-node `132 B/key` INT8 `.xq` indexes (`hkv_radix_score_xq_bounds`), cross-process reader pinning, optional AES-256-GCM AEAD, and parent-child refcount-safe `evict_lru()`. Exported both for direct Zig `@import("hkv_radix.zig")` and via C ABI in `libhkv_native`.

### `v0.5.3` milestones (retained in `v0.5.4`)

Patch release resolving every finding from the `v0.5.1`/`v0.5.2` follow-up engineering audit (all 37 original `v0.3.0` checks continue passing alongside all new audit checks):

1. Fixed Delta-Softmax copy isolation, strict causality, mask handling, draft overflow erasure, chronological RoPE ordering, and resume parity in [`horizonkv/delta_softmax.py`](horizonkv/delta_softmax.py): every writable copy (including pre-spill `LRUPromptCache` copies and pre-spill resumed sessions) gets an isolated private disk directory; multi-token cold retrieval selects pages causally per query (sharing only the coalesced NVMe read) and enforces caller boolean/additive masks (rejecting unmappable shapes); spilled cold pages retain compact `fp16` erasure descriptors (`w`, `gamma`, `alive`) and tombstone erased drafts on `</think>` overflow; active and recalled cold pages merge by ascending `birth_id` before Survival-Time RoPE; and `_cold_dec_cache` persists across save/load and reports exact bytes in `working_set_bytes()`.
2. Bounded OS file-descriptor usage on full-coverage GQA resume (`Phi-3.5` `32L × 32G`, `l4_frac=1.0`) via a thread-safe LRU FD pool (`_L4FDPool`, default `256` max open FDs, inode-pinning unlinked files) in [`palimpsest/mlx_x0/l4_archive.py`](palimpsest/mlx_x0/l4_archive.py) plus shared session I/O poison guards in [`horizonkv/gqa_cache.py`](horizonkv/gqa_cache.py).
3. Fixed save/reload transparency, strict tail RAM caps, superseded generation reclamation, and MLX format-version checks: [`TorchHorizonMLACache`](horizonkv/torch_mla.py) and [`HorizonQwen4LayerCache`](palimpsest/mlx_x0/qwen4_hkv.py) settle and preserve in-flight async prefetches across `save_session()` without changing the next live step; `load_qwen4_session()` and `horizonkv.load_session()` restore saved `async_prefetch` by default with an explicit override; `TorchHorizonMLACache._append_cold_int8()` enforces the strict RAM budget including staging tail bytes between queries; [`horizonkv/_gen_gc.py`](horizonkv/_gen_gc.py) reclaims unpinned superseded `gen_*` checkpoint directories across all five savers; and all four MLX session loaders reject unknown `format_version` / `version` numbers.
4. Hardened benchmark verification: [`scripts/54_eval_qwen4_long_gen_io.py`](scripts/54_eval_qwen4_long_gen_io.py) parses active policy bindings strictly outside historical sections, [`scripts/verify_receipts.py`](scripts/verify_receipts.py) verifies `gen_ids` lengths, non-empty texts, and re-grades all 18 saved long-generation responses, and Section 1a reports the exact `362–691` generated-token range.

### `v0.5.2` milestones (retained in `v0.5.3`)

Community-driven patch release merging PRs `#23`, `#26`, and `#29` and fixing Issues `#22`, `#25`, `#30`, and `@pgg3`'s live M3 Ultra Delta-Softmax follow-ups:

1. Fixed multi-fact GQA L4 decode-cache recall regression (Issue `#30`, `@enilsen16`): [`query_per_token_causal()`](palimpsest/mlx_x0/l4_archive.py) now returns a strictly causal cumulative union mask (`np.maximum.accumulate`), retaining all earlier question-token L4 retrievals on the final prompt token and in `LayerState._l4_cache` across `refresh_interval` decode steps with zero future leakage.
2. Merged opt-in exact Qwen4 `QSAIndexer` decode selection (PR `#26` / Issue `#24`, `@jschmied`): passing `exact_select=True` to [`HorizonQwen4LayerCache`](palimpsest/mlx_x0/qwen4_hkv.py) or `horizonkv.attach()` keeps a resident certified per-key INT8 index (`132 B/key`, counted in `host_bytes()`) with float64 `[L, U]` screening and exact fp16 reranking for brute-force top-k parity past 128K context.
3. Merged Windows vLLM connector portability and `format_version` validation (PR `#23`, PR `#29`, Issue `#25`, `@lnsy2008`): [`horizonkv/vllm_connector.py`](horizonkv/vllm_connector.py) runs on Windows via `msvcrt.locking` `_flock()` (with byte-0 seek and bounded contention backoff) plus deferred cleanup for evict-while-open directories; [`TorchHorizonMLACache/Session.load_session()`](horizonkv/torch_mla.py) refuses mismatched `format_version` by name; [`tests/test_verify_receipts.py`](tests/test_verify_receipts.py) uses symlink-free isolated staging; and [`WINDOWS.md`](WINDOWS.md) documents `ninja`/`vcvars64.bat` setup.
4. Refined `SBOX-8` Stage-1a scoring (`UB - 0.5*Mid - 0.9*E[R]`, Issue `#22`) eliminating residual 60-layer tail misses at zero extra disk or NVMe read cost, and added `max_pages` + `refresh_interval` forwarding in `horizonkv.attach()` plus Stage-1 prefill query pooling for [`horizonkv/delta_softmax.py`](horizonkv/delta_softmax.py) (`@pgg3` live `Qwen3.5-9B-DeltaSoftmax-MLX-4bit` M3 Ultra verification).

### `v0.5.1` milestones (retained in `v0.5.2`)

Patch release resolving all 8 findings from the third functional audit on `v0.5.0` plus GitHub Issues `#11`, `#19`, and `#20`:

1. Exact per-layer NVMe byte counters (`l4_read_bytes = kv + idx + sbox`, `l4_write_bytes`) in [`palimpsest/mlx_x0/qwen4_hkv.py`](palimpsest/mlx_x0/qwen4_hkv.py) and a matched 6-arm 512+ token free-running `Qwen4-35B-A3B` evaluation (`max_new_tokens=1024`, Issue `#19`) covering executed Python unit tests (`6/6`), multi-hop policy correction (`6/6`), and cross-section JSON synthesis (`6/6`), plus exact-prefix vs 10%-edit resume (`57.83×` vs `1.014×`, Section 1c).
2. Zero-extra-dependency duck-typed Delta-Softmax Qwen3.5 interop ([`horizonkv/delta_softmax.py`](horizonkv/delta_softmax.py), Issue `#20`), auto-detected by `horizonkv.attach()`: actively erased `<think>` draft pages garbage-collect in RAM (`0 B` NVMe) while surviving persistent pages overflowing `max_pages` spill quantized (`int8` K/V, `fp16` `log_mass` and erasure descriptors in Host RAM; zero dropped pages, `0.000000` parity when `n_cold_pages == 0`) into `B=16` `GroupL4Archive` NVMe L4 and retrieve back in chronological birth-ID order with hole-free Survival-Time RoPE, encrypted atomic `save_session()` / `load_session()`.
3. Analytical width-debiased `SBOX-8` Stage-1a channel (`0` extra disk bytes) in [`horizonkv/torch_mla.py`](horizonkv/torch_mla.py) eliminating non-boundary tail misses (`256/256` needles & spans across all 3 tiers in Section 1e, Issue `#11`), plus `-DUSE_CUDA=1` on Windows in [`horizonkv/flash_decode_cuda.py`](horizonkv/flash_decode_cuda.py) ([`WINDOWS.md`](WINDOWS.md)).
4. All 8 findings from the third functional audit fixed: short-prefix tiled 4D causal mask offset detection, strict allocated-capacity RAM budgeting (`ram_archive_capacity_bytes()`, exact `12,373.95 MiB` allocated on reopen within `16,384 MiB` budget), and oversized flat-index streaming (`0 B` retained) in [`horizonkv/torch_mla.py`](horizonkv/torch_mla.py); Cohere (parallel residual + `LayerNorm2D` + `logit_scale`) and OLMo2 (full-width pre-split Q/K norm + post-branch norms) GQA support with strict unknown-layout rejection in [`horizonkv/gqa_cache.py`](horizonkv/gqa_cache.py); consistent RAM-first export counts and `box_index_mode="auto"` default in [`horizonkv/vllm_connector.py`](horizonkv/vllm_connector.py); and full-prompt layerwise `generate_step` wired across `hkv run`, `hkv chat`, `hkv serve`, and `hkv wrap` ([`horizonkv/cli.py`](horizonkv/cli.py), [`horizonkv/sitehook/sitecustomize.py`](horizonkv/sitehook/sitecustomize.py)).

### `v0.5.0` milestones (retained in `v0.5.1`)

1. Universal zero-drift `horizonkv.prefill()` covers GQA, Qwen3.5 Hybrid, MLA, and Qwen4 via [`prefill_gqa_layerwise_l4()`](horizonkv/gqa_cache.py), [`horizonkv.prefill(model, input_ids, cache, mode="auto"|"layerwise"|"streaming")`](horizonkv/attach.py), and `--prefill-mode` across `hkv run|chat|serve|wrap` ([`horizonkv/cli.py`](horizonkv/cli.py)): `2,301.7 tok/s` (`114.5×` faster than streaming, `1.09×` faster than Stock), `8/8` recall, `41.32 MiB` KV (`43.4×` smaller), `0` dropped tokens, and `0.34 MiB` Host RAM on zero-calibration `Qwen2.5-7B-Instruct-1M-4bit` at `32K`, and `1,579.1 tok/s` (`30.1×` faster than streaming, `7/8` vs Stock `6/8`) on `DeepSeek-Coder-V2-Lite-4bit` at `16K` (Section 1d).
2. Adaptive 3-tier Host-RAM / NVMe auto-tiering adds `tier_policy="nvme"|"ram_first"|"auto"`, `host_ram_budget_mib`, `box_index_mode="auto"`, live lazy RAM-to-NVMe spill, 3-tier cold `load_session()` hydration, and RAM-resident `SBOX-8` + `DC-Box` Zig SIMD pruning in [`horizonkv/torch_mla.py`](horizonkv/torch_mla.py) (Section 1e). [`DirectIOFile`](horizonkv/direct_io.py) (`use_o_direct="auto"|True|False`) and multi-token [`select_candidate_mla_sboxes_chunk`](horizonkv/qbox.py) are wired directly into `TorchHorizonMLACache`.
3. vLLM `0.32.0` keyword construction (`vllm_config=`) in [`HorizonKVConnector`](horizonkv/vllm_connector.py) propagates `sbox_size`, `box_index_mode`, `tier_policy`, and `host_ram_budget_mib` into `TorchHorizonMLASession` and tracks `.mla.sbox` files. [`scripts/53_bench_hf_torch_mla_e2e.py`](scripts/53_bench_hf_torch_mla_e2e.py) passes all 4 end-to-end checks on Apple Silicon `mps` GPU (Section 1f).

### `v0.4.0` and `v0.4.1` milestones (retained in `v0.5.1`)

- Shared pure-Zig native core ([`horizonkv/_native/hkv_native.zig`](horizonkv/_native/hkv_native.zig), [`horizonkv/native.py`](horizonkv/native.py)) with zero external C or OpenSSL dependency, sharing the same Zig (`0.17+`) codebase as TensorFold (multi-threaded `Aes256Gcm`, 16-thread POSIX `pread`, `@Vector` SIMD box scoring, automatic Python fallback via `HKV_DISABLE_NATIVE=1`).
- Level-2 MLA Super-Box (`.mla.sbox`, `sbox_size=8`) and `"disk" | "ram" | "gpu" | "auto"` resident index modes (`4.81×` faster cold first query, `5.59×` less NVMe index I/O on 32L × 610K; `1.60×` faster still in `ram_first` full Host-RAM hydration).
- Qwen3.5 / Qwen3-Next hybrid gated-GQA + `GatedDeltaNet` `ArraysCache` atomic encrypted persistence, `4 KiB` sector alignment (`sector_align=True`), and L4 I/O latency telemetry.
- Community cross-platform contributions (`v0.4.1`): AMD ROCm 7.2 (`RX 9070 XT`), NVIDIA Tesla T4 CUDA, and Windows 11 CUDA (`RTX 5070`) MLA receipts; Windows 11 `O_BINARY` + [`WINDOWS.md`](WINDOWS.md) + [`CONTRIBUTING.md`](CONTRIBUTING.md); portable HIP/CUDA INT8 FlashDecode ([`horizonkv/csrc/flash_decode_int8.cu`](horizonkv/csrc/flash_decode_int8.cu)); GQA `dropped_kv_tokens` / `unarchived_kv_groups` accounting; and cell-by-cell receipt verification ([`scripts/verify_receipts.py`](scripts/verify_receipts.py)).

Backends and adapters:
- **Apple Silicon MLX** (`horizonkv.attach`, `horizonkv.prefill`, `hkv` CLI): Dense GQA (`Llama`, `Qwen2`, `Qwen3`, `Mistral`, `Phi3`, `Cohere`, `OLMo2`), hybrid gated-GQA + `GatedDeltaNet` (`Qwen3.5`, `Qwen3-Next`), Delta-Softmax Qwen3.5 ([`horizonkv/delta_softmax.py`](horizonkv/delta_softmax.py)), pure full-attention Sparse MoE (`Qwen3-MoE`), hybrid linear + `QSAIndexer` MoE (`Qwen4-35B-A3B`), and Multi-Head Latent Attention (`DeepSeek-V2`, `DeepSeek-V3`, `Kimi-K2`). Sliding-window/local-attention layers, Gemma2 softcapping layers, and unknown non-standard block layouts are skipped or rejected cleanly. Note: on standard GQA models, `attach()` defaults to `l4_frac=0.50` (unarchived KV groups permanently discard evicted non-sink tokens, tracked by `cache_stats()["dropped_kv_tokens"]`; pass `l4_frac=1.0` for full L4 coverage), and `horizonkv.prefill(..., mode="auto")` / `hkv --prefill-mode auto` automatically route long fresh GQA and MLA prompts through zero-drift layerwise Flash L4 prefill.
- **PyTorch / CUDA / ROCm / MPS MLA** ([`horizonkv/torch_mla.py`](horizonkv/torch_mla.py), [`scripts/bench_cuda_mla.py`](scripts/bench_cuda_mla.py), [`scripts/53_bench_hf_torch_mla_e2e.py`](scripts/53_bench_hf_torch_mla_e2e.py)): Cross-platform Linux, macOS (CPU + `mps`), and Windows 11 ([`WINDOWS.md`](WINDOWS.md)) absorbed-space `(c_KV, k_pe)` adaptive Host-RAM / NVMe `L4` cache with zero-drift layerwise Flash L4 prefill (`prefill_torch_mla_layerwise_l4()` for `DeepseekV2ForCausalLM` and `DeepseekV3ForCausalLM`), Level-2 `.mla.sbox` Super-Boxes (both NVMe and RAM tiers), Zig 16-thread `pread` + SIMD scoring on POSIX, `"disk" | "ram" | "gpu" | "auto"` index modes, `tier_policy="nvme"|"ram_first"|"auto"` with lazy spill, Linux `O_DIRECT` (`use_o_direct`), multi-token QBox chunk selection, async prefetch, tiled first-prefill scoring, and AES-256-GCM AEAD for `DeepSeek-V2 / V3 / R1 / Kimi-K2`. Verified on CPU (`32L × 610K` 3-tier Pareto in Section 1e and `SBOX-8` in Section 2a), end-to-end HF `DeepseekV3ForCausalLM` on Apple Silicon `mps` (synthetic weights, Sections 1a and 1f), and single-GPU AMD ROCm 7.2, Linux CUDA, and Windows 11 CUDA synthetic MLA lookup benchmarks plus Blackwell `sm_120` native FlashDecode (`16/16` tests, `21.4×` speedup at `16K`, Section 4b / [`WINDOWS.md`](WINDOWS.md)); full pretrained multi-billion CUDA LLM runs remain external-hardware work.
- **Portable HIP/CUDA INT8 FlashDecode & Linux `O_DIRECT`** ([`horizonkv/flash_decode_cuda.py`](horizonkv/flash_decode_cuda.py), [`horizonkv/direct_io.py`](horizonkv/direct_io.py)): Exported at package top level (`flash_decode_int8_cuda`, `DirectIOFile`, `AsyncDirectPrefetcher`); `DirectIOFile` is wired into `TorchHorizonMLACache(use_o_direct=...)` with graceful fallback on macOS/Windows.
- **Experimental vLLM v1 KVConnector** ([`horizonkv/vllm_connector.py`](horizonkv/vllm_connector.py)): `KVConnectorBase_V1` adapter supporting vLLM `0.32.0+` `vllm_config=` keyword construction, multi-step chunked prefill and empty-save decode steps (`PR #46`), SHA-256 `SessionRegistry`, `.mla.sbox` + adaptive tiering propagation, `full_restore` paged-KV scatter (default), and opt-in `dc_box_demand` pruning (verified on CPU, Apple Silicon `mps` GPU in Section 1f, and single-GPU live `vLLM 0.36.0` on NVIDIA A40 48 GB with `DeepSeek-V2-Lite-Chat` bf16 at 16K; live multi-GPU vLLM cluster benchmarks remain future work).
- **Optional TensorFold CLI wrapper & Zig radix core** (`hkv tf`, [`horizonkv/_native/hkv_radix.zig`](horizonkv/_native/hkv_radix.zig), [`horizonkv/radix.py`](horizonkv/radix.py)): Ships the native Zig chained-key radix cold-tier primitives (`@import("hkv_radix.zig")` + C ABI) and `RadixColdStore`; the TensorFold side (`hkv_cold_tier.zig` + `--horizon-kv DIR`) is wired in draft PR [`ashhart/TensorFold#12429`](https://github.com/ashhart/TensorFold/pull/12429) (Issues `#27` & `#28`).

---

## Install and quickstart

PyTorch, `cryptography`, and Zig (`0.17+`) are optional on Apple Silicon. PyTorch is only required for the PyTorch/CUDA MLA, FlashDecode CUDA, and vLLM adapters; `cryptography` is required for `encrypt_l4=True` manifest/blob AEAD and pure-Python fallback; Zig `0.17+` automatically compiles `horizonkv/_native/hkv_native.zig` on first use for native SIMD, parallel `pread`, and Zig `Aes256Gcm`. Tested Apple Silicon dependency versions are pinned in [`constraints-apple-silicon.txt`](constraints-apple-silicon.txt). For Windows 11 setup, see [`WINDOWS.md`](WINDOWS.md); for contribution workflow, see [`CONTRIBUTING.md`](CONTRIBUTING.md).

```bash
# Install from PyPI (once published) or directly from GitHub
pip install horizonkv
pip install git+https://github.com/ashhart/HKV.git

# Editable local install with test suite and AES-256-GCM crypto support
pip install -c constraints-apple-silicon.txt -e ".[dev,crypto]"

# Optional PyTorch / CUDA / ROCm MLA backend
pip install -e ".[cuda]"
```

### Python API

`import horizonkv` automatically registers Qwen4 `MODEL_REMAPPING` aliases (`horizonkv.register_qwen4()`) when `mlx-lm` is installed, so Qwen4, Qwen3.5, GQA, and MLA models all attach through the same API:

```python
import mlx.core as mx
import horizonkv
from mlx_lm import load, generate

model, tokenizer = load("mlx-community/Qwen2.5-7B-Instruct-1M-4bit")  # or DeepSeek MLA, Phi-3.5 MHA, Qwen4-35B-A3B, Qwen3.5, Llama
horizonkv.attach(
    model,
    nvme_dir="/tmp/hkv_l4",
    l4_frac=1.0,
    value_residual=True,   # opt-in Zero-Drop Moment Residual (0 B extra storage on absorbed MLA)
    cold_quant="wht4",     # "int8" (default), "wht4" (~3.9x vs fp16), or "wht3" (~5.1x vs fp16)
    encrypt_l4=True,
    sector_align=True,
)

cache = model.make_cache()
# Zero-drift layer-by-layer Flash L4 prefill for long documents (auto-routes GQA, Qwen3.5, MLA, Qwen4)
doc_ids = mx.array([tokenizer.encode(long_document)], dtype=mx.int32)
horizonkv.prefill(model, doc_ids, cache, mode="auto")
text = generate(model, tokenizer, prompt="\nQuestion: ...", prompt_cache=cache, max_tokens=256)
print(horizonkv.cache_stats(cache))  # GPU KV, NVMe bytes, dropped_kv_tokens, and L4 I/O latency telemetry

# Save an atomic, self-contained immutable NVMe session (works on Qwen4, DeepSeek MLA, GQA, and Qwen3.5)
key = horizonkv.generate_l4_key()
horizonkv.save_session(cache, "/tmp/my_agent_session", encryption_key=key)
horizonkv.close_cache(cache)  # crypto-shreds ephemeral session key & unlinks temp files

# Cold-resume saved session in milliseconds without re-prefilling
reloaded = horizonkv.load_session("/tmp/my_agent_session", encryption_key=key, require_encryption=True)
```

### `hkv` CLI

```bash
hkv info                                                                                                   # check Zig native core, adapters, AEAD & Metal device
hkv run mlx-community/Qwen2.5-7B-Instruct-1M-4bit --nvme-dir /tmp/hkv_l4 --l4-frac 1.0 --prefill-mode auto -p "..."  # zero-drift layerwise prefill
hkv run mlx-community/Qwen4-35B-A3B-4bit-text --nvme-dir /tmp/hkv_l4 --encrypt-l4 --sector-align -p "..."  # encrypted 4 KiB-aligned NVMe L4
hkv chat mlx-community/Qwen4-35B-A3B-4bit-text --nvme-dir /tmp/hkv_l4                                      # incremental multi-turn chat
hkv serve mlx-community/Qwen4-35B-A3B-4bit-text --nvme-dir /tmp/hkv_l4 --port 8080
hkv wrap --nvme-dir /tmp/hkv_l4 --encrypt-l4 -- python your_existing_mlx_app.py                            # lazy import hook for mlx_lm
hkv tf --nvme-dir /tmp/hkv_l4 --bin mlx_tf -- --model ...                                                  # optional external TensorFold wrapper
```

### Experimental vLLM v1 KVConnector

```python
from horizonkv.vllm_connector import HorizonKVConnector, HorizonKVConnectorConfig, KVConnectorRole

cfg = HorizonKVConnectorConfig(
    nvme_dir="/nvme/hkv_sessions",
    kv_lora_rank=512,
    qk_rope_head_dim=64,
    num_layers=60,
    sbox_size=8,
    tier_policy="auto",          # "nvme" (0 B Host RAM), "ram_first", or "auto"
    box_index_mode="auto",       # default for tier_policy="auto"|"ram_first"; keeps .mla.sbox in RAM
    host_ram_budget_mib=512.0,   # keeps .mla.sbox in RAM, blocks on NVMe
    mode="full_restore",         # safe default for standard vLLM attention; dc_box_demand requires allow_external_demand_attention=True
)
connector = HorizonKVConnector(config=cfg, role=KVConnectorRole.WORKER)
```

---

## Receipted hardware results

All 24 benchmark tables and receipt-backed bullets below resolve to JSON receipts in [`reports/`](reports/), checked cell-by-cell by [`scripts/verify_receipts.py`](scripts/verify_receipts.py). All Apple Silicon MLX and MPS receipts were measured on an Apple M5 Max (128 GiB unified memory). Legacy pre-v0.2.1 receipts and pre-SBOX-8 GPU receipts are tagged explicitly.

### 1. `v0.9.0` RULER & LongBench v2, `v0.8.0` fused FlashDecode & `.mbox`, `v0.7.0` four-architecture evaluation, `v0.6.0` dense-code residuals & WHT, `v0.5.1` long-generation quality & SSD I/O, universal `prefill()`, 3-tier Pareto, and HF PyTorch + vLLM `mps` E2E

#### 1.0 `v0.9.0` Standardized external benchmarks: Official RULER (32K & 64K) and `THUDM/LongBench-v2`

Receipts: [`reports/v090_ruler_longbench_v2_qwen4_35b.json`](reports/v090_ruler_longbench_v2_qwen4_35b.json), [`reports/v090_ruler_longbench_v2_deepseek_v2_lite.json`](reports/v090_ruler_longbench_v2_deepseek_v2_lite.json), and [`reports/v090_ruler_longbench_v2_qwen25_7b.json`](reports/v090_ruler_longbench_v2_qwen25_7b.json) (`scripts/58_bench_ruler_longbench_v2.py`). Evaluates three frozen pretrained architectures (`Qwen4-35B-A3B-4bit-text` with `enable_thinking=False`, `DeepSeek-Coder-V2-Lite-Instruct-4bit-mlx`, and `Qwen2.5-7B-Instruct-1M-4bit`) head-to-head on all five official NVIDIA RULER tasks (`niah_multikey_2`, `niah_multivalue`, `niah_multiquery`, 4-hop `vt`, and `cwe`, 2 calibrated samples per task) and an unmodified stratified 11-item `THUDM/LongBench-v2` subset across all 6 domains (`10K` to `48K` tokens, mean `18.4K` to `21.0K`). All `verify_receipts.py` checks re-grade every saved raw prediction directly from the JSON receipts.

| Model & arm (`v0.9.0` RULER + `THUDM/LongBench-v2`) | Ctx | RULER Overall | MK-2 / MV / MQ / VT / CWE (%) | LongBench v2 | GPU KV (`MiB`) | Host `L4` (`MiB`) | NVMe `L4` (`MiB`) | Prefill (`tok/s`) | Decode (`tok/s`) | Peak GPU (`GiB`) |
|---|---|---:|---|---|---:|---:|---:|---:|---:|---:|
| `Qwen4-35B-A3B · stock_full_kv` | `32K` | `100.0%` | `100.0 / 100.0 / 100.0 / 100.0 / 100.0` | `6/11 (54.55%)` | `803.75` | `0.00` | `0.00` | `2,799.3` | `68.35` | `31.63` |
| **`Qwen4-35B-A3B · hkv_qwen4_l4`** | `32K` | **`90.0%`** | `50.0 / 100.0 / 100.0 / 100.0 / 100.0` | **`6/11 (54.55%)`** | **`51.52`** | `0.03` | `342.30` | `2,509.5` | `60.57` | `31.17` |
| `Qwen4-35B-A3B · stock_full_kv` | `64K` | `87.5%` | `50.0 / 100.0 / 100.0 / 87.5 / 100.0` | `6/11 (54.55%)` | `1,614.38` | `0.00` | `0.00` | `2,320.6` | `63.62` | `32.82` |
| **`Qwen4-35B-A3B · hkv_qwen4_l4`** | `64K` | **`86.5%`** | `50.0 / 100.0 / 100.0 / 87.5 / 95.0` | **`6/11 (54.55%)`** | **`51.30`** | `0.04` | `689.83` | **`2,371.0`** | `55.43` | `32.73` |
| `DeepSeek-V2-Lite MLA · stock_full_kv` | `32K` | `62.5%` | `50.0 / 100.0 / 100.0 / 62.5 / 0.0` | `1/11 (9.09%)` | `8,694.00` | `0.00` | `0.00` | `1,066.0` | `24.91` | `25.70` |
| `DeepSeek-V2-Lite MLA · hkv_drop_int8` | `32K` | `52.5%` | `50.0 / 87.5 / 100.0 / 25.0 / 0.0` | `2/11 (18.18%)` | `45.21` | `0.00` | `544.95` | `788.3` | `18.99` | `13.75` |
| **`DeepSeek-V2-Lite MLA · hkv_v08_res_wht4`** | `32K` | **`55.0%`** | `50.0 / 87.5 / 100.0 / 37.5 / 0.0` | **`2/11 (18.18%)`** | **`44.45`** | **`0.00`** | **`305.81`** | `889.6` | `20.73` | **`11.64`** |
| `Qwen2.5-7B-1M GQA · stock_full_kv` | `32K` | `72.0%` | `100.0 / 100.0 / 100.0 / 50.0 / 10.0` | `3/11 (27.27%)` | `1,803.20` | `0.00` | `0.00` | `1,817.1` | `68.93` | `7.83` |
| `Qwen2.5-7B-1M GQA · streaming_llm (L4-off, L2=256)` | `32K` | `25.0%` | `0.0 / 75.0 / 50.0 / 0.0 / 0.0` | `3/11 (27.27%)` | `41.32` | `0.00` | `0.00` | `2,328.2` | `80.42` | `5.08` |
| `Qwen2.5-7B-1M GQA · hkv_drop_int8` | `32K` | `55.0%` | `100.0 / 75.0 / 75.0 / 25.0 / 0.0` | `3/11 (27.27%)` | `44.83` | `0.19` | `963.59` | `1,844.9` | `23.14` | `4.84` |
| `Qwen2.5-7B-1M GQA · hkv_v08_res_wht4` | `32K` | `53.5%` | `100.0 / 62.5 / 75.0 / 25.0 / 5.0` | `3/11 (27.27%)` | `45.58` | `0.30` | `637.38` | `1,162.3` | `11.54` | `4.83` |
| `Qwen2.5-7B-1M GQA · stock_full_kv` | `64K` | `63.5%` | `100.0 / 87.5 / 100.0 / 25.0 / 5.0` | `3/11 (27.27%)` | `3,627.40` | `0.00` | `0.00` | `1,152.2` | `52.98` | `11.34` |
| `Qwen2.5-7B-1M GQA · streaming_llm (L4-off, L2=256)` | `64K` | `35.0%` | `0.0 / 62.5 / 87.5 / 25.0 / 0.0` | `3/11 (27.27%)` | `41.32` | `0.00` | `0.00` | `2,308.9` | `78.53` | `5.08` |
| **`Qwen2.5-7B-1M GQA · hkv_drop_int8`** | `64K` | **`63.5%`** | `100.0 / 87.5 / 100.0 / 25.0 / 5.0` | **`3/11 (27.27%)`** | **`44.90`** | `0.21` | `1,964.72` | `1,148.7` | `12.03` | `5.59` |
| `Qwen2.5-7B-1M GQA · hkv_v08_res_wht4` | `64K` | `47.5%` | `50.0 / 75.0 / 87.5 / 25.0 / 0.0` | `3/11 (27.27%)` | `45.62` | `0.32` | `1,299.59` | `936.9` | `10.23` | `5.44` |

- Table notes and honest architectural takeaways: `GPU KV`, `Host L4`, `NVMe L4`, `Prefill`, `Decode`, and `Peak GPU` columns report the RULER run at `Ctx`; `LongBench v2` evaluates the same 11-item 6-domain subset per model (`hkv_qwen4_l4` matched Stock's letter choice on `11/11` questions at `50.46` vs `478.98 MiB` GPU KV; `Qwen2.5-7B` `streaming_llm` retains `sink=16, hot_window=512, l2_slots=256, l4_frac=0.0`, which collapses to `0%` on distractor-saturated `niah_multikey_2` when L2 heavy hitters overflow). Across architectures, `hkv_v08_res_wht4` beats `hkv_drop_int8` on decoupled-RoPE absorbed MLA (`DeepSeek-V2-Lite`: `55.0%` vs `52.5%` RULER, `1.78×` smaller NVMe, `20.73` vs `18.99 tok/s`, `0.00 MiB` Host RAM), whereas on pure-RoPE GQA (`Qwen2.5-7B-1M`), `hkv_drop_int8` preserves verbatim 7-digit extraction (`63.5%` = exact Stock parity at `64K` and `80.8×` smaller GPU KV) while `hkv_v08_res_wht4` trades occasional single-digit rounding swaps (`47.5%` at `64K`) for `1.51×` smaller NVMe storage while matching Stock on LongBench v2 (`3/11`).

#### 1a. `v0.8.0` Fused Metal FlashDecode, disk-streamed `.mbox` Host RAM, and RoPE-invariant MLA Gibbs calibration

Receipt: [`reports/v080_fused_flash_mbox_receipt.json`](reports/v080_fused_flash_mbox_receipt.json) (`scripts/57_bench_v080_fused_flash_mbox.py`). Evaluates live `horizonkv.attach()` across all three frozen MLX architectures on 100% unique repository Python and Zig source code (`113` files, `0` corpus wraps, `32` unseen eval tokens, `l4_frac=1.0`, `dropped_kv_tokens=0`, `rotated_wht_max_err = 2.48e-05`), with matched `ri=16` and `ri=1` apples-to-apples controls: `DeepSeek-Coder-V2-Lite-Instruct-4bit` (`16K` MLA, stock KV = `4,387.50 MiB`, `stock_ppl = 1.6115`), `Phi-3.5-mini-instruct-4bit` (`8K` 32-head MHA, `head_dim=96`, stock KV = `3,168.00 MiB`, `stock_ppl = 1.8715`), and `Qwen2.5-7B-Instruct-1M-4bit` (`8K` GQA, stock KV = `462.00 MiB`, `stock_ppl = 20.1794`):

| Model & arm (`v0.8.0` live unique dense code, 32 eval tok) | `ri` | Mean cos | Mean KL | Mean MAE | PPL | Top-1 | GPU KV (`MiB`) | Host `L4` (`MiB`) | NVMe `.blk` / `.mbox` / Total (`MiB`) | Decode (`tok/s`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `DeepSeek-V2-Lite 16K MLA · mla_drop_int8` | `1` | `0.996574` | `0.001418` | `0.3547` | `1.5874` | `32/32` | `16.16` | `0.00` | `238.68 / 0.00 / 268.20` | `6.35` |
| **`DeepSeek-V2-Lite 16K MLA · mla_res_int8 (0 B res)`** | `1` | **`0.997160`** | **`0.000417`** | **`0.3202`** | **`1.6120`** | **`32/32`** | `16.16` | **`0.00`** | `238.68 / 0.00 / 268.20` | `5.82` |
| **`DeepSeek-V2-Lite 16K MLA · mla_res_wht4 (rot-WHT)`** | `1` | `0.996520` | `0.001573` | `0.3396` | `1.5966` | **`32/32`** | `16.16` | **`0.00`** | **`120.97 / 0.00 / 150.50`** | `4.42` |
| `DeepSeek-V2-Lite 16K MLA · mla_res_wht3 (rot-WHT)` | `1` | `0.994440` | `0.008269` | `0.4177` | `1.5621` | `32/32` | `16.16` | `0.00` | **`91.55 / 0.00 / 121.07`** | `4.71` |
| `DeepSeek-V2-Lite 16K MLA · mla_drop_wht4_ri16` | `16` | `0.990430` | `0.048122` | `0.5389` | `1.6401` | `31/32` | `50.02` | `0.00` | `120.97 / 0.00 / 150.50` | `24.07` |
| **`DeepSeek-V2-Lite 16K MLA · mla_res_wht4_ri16 (RoPE-inv)`** | `16` | **`0.992908`** | **`0.002270`** | **`0.5051`** | **`1.5856`** | **`32/32`** | `49.60` | **`0.00`** | `120.97 / 0.00 / 150.50` | **`25.85`** |
| `Phi-3.5 8K 32-Head MHA (d=96) · mha_drop_int8` | `16` | `0.999477` | `0.115284` | `0.9547` | `1.8797` | `28/32` | `314.16` | `2.15` | `1,496.88 / 0.00 / 1,588.56` | `7.49` |
| `Phi-3.5 8K 32-Head MHA (d=96) · mha_res_int8 (fused+.mbox)` | `16` | `0.968944` | `0.173227` | `1.4007` | `2.0418` | `28/32` | `314.80` | **`2.90`** | `1,496.88 / 188.04 / 1,776.60` | **`6.83`** |
| `Phi-3.5 8K 32-Head MHA (d=96) · mha_res_wht4 (fused+.mbox)` | `16` | `0.999495` | `0.169254` | `0.9772` | `2.0611` | `28/32` | `315.08` | **`2.90`** | **`808.31 / 188.04 / 1,088.04`** | **`5.61`** |
| `Phi-3.5 8K 32-Head MHA (d=96) · mha_res_wht3 (fused+.mbox)` | `16` | `0.999305` | `0.183930` | `1.1695` | `2.0273` | `28/32` | `315.34` | **`2.90`** | **`628.69 / 188.04 / 908.42`** | **`5.49`** |
| `Phi-3.5 8K 32-Head MHA (d=96) · mha_drop_int8_ri1` | `1` | `0.999764` | `0.022502` | `0.6626` | `1.8670` | `30/32` | `313.93` | `2.15` | `1,496.88 / 0.00 / 1,588.56` | `0.48` |
| **`Phi-3.5 8K 32-Head MHA (d=96) · mha_res_int8_ri1`** | `1` | **`0.999790`** | **`0.007599`** | **`0.6271`** | `1.8958` | **`32/32`** | `314.60` | **`2.90`** | `1,496.88 / 188.04 / 1,776.60` | `0.45` |
| `Qwen2.5-7B 8K GQA · gqa_drop_int8` | `16` | `0.974875` | `0.137992` | `0.3861` | `25.1408` | `27/32` | `45.04` | `0.31` | `216.11 / 0.00 / 229.41` | `43.78` |
| **`Qwen2.5-7B 8K GQA · gqa_res_int8 (fused+.mbox)`** | `16` | **`0.978412`** | **`0.132169`** | **`0.3670`** | `25.4810` | **`28/32`** | `45.74` | **`0.42`** | `216.11 / 27.12 / 256.53` | **`27.96`** |
| **`Qwen2.5-7B 8K GQA · gqa_res_wht4 (fused+.mbox)`** | `16` | **`0.979998`** | **`0.135414`** | **`0.3690`** | `25.7106` | `26/32` | `45.81` | **`0.42`** | **`111.33 / 27.12 / 151.75`** | **`23.19`** |
| **`Qwen2.5-7B 8K GQA · gqa_res_wht3 (fused+.mbox)`** | `16` | `0.977442` | **`0.131894`** | `0.3906` | `25.3454` | `26/32` | `45.80` | **`0.42`** | **`85.13 / 27.12 / 125.55`** | **`23.57`** |
| `Qwen2.5-7B 8K GQA · gqa_drop_int8_ri1` | `1` | `0.994438` | `0.021208` | `0.2060` | `19.5310` | `30/32` | `45.54` | `0.31` | `216.11 / 0.00 / 229.41` | `6.03` |
| **`Qwen2.5-7B 8K GQA · gqa_res_int8_ri1`** | `1` | **`0.996305`** | **`0.015072`** | **`0.1795`** | `20.4966` | `29/32` | `46.30` | **`0.42`** | `216.11 / 27.12 / 256.53` | `3.24` |

- **Key `v0.8.0` findings and honest `v0.7.0` methodology correction:**
  - **Absorbed MLA (`DeepSeek-Coder-V2-Lite`, `16K`):** Because `c_KV` is RoPE-free, anchoring Gibbs calibration strictly on `q_abs . c_res` cuts `ri=16` WHT-4 KL **`21.2×`** vs `mla_drop_wht4_ri16` (`0.048122 -> 0.002270`), restores `32/32` top-1, keeps `0.00 MiB` Host RAM and `0 B` extra disk, and runs at **`25.85 tok/s`**. Direct rotated-space Stage-2 scoring also speeds up `ri=1` WHT-4 (`3.16 -> 4.42 tok/s`, `1.40×`) and WHT-3 (`3.25 -> 4.71 tok/s`, `1.45×`).
  - **Fused Metal FlashDecode + Disk `.mbox` (`Qwen2.5-7B` & `Phi-3.5`, `8K`):** Routing `value_residual=True` through `palimpsest_flash_decode_int8_v4` speeds up `Qwen2.5-7B` decode **`8.47×` (`int8`), `23.4×` (`wht4`), and `24.6×` (`wht3`)** (`3.30 -> 27.96`, `0.99 -> 23.19`, `0.96 -> 23.57 tok/s`) and `Phi-3.5` decode **`15.5×` to `35.1×`** (`0.44 -> 6.83`, `0.16 -> 5.61 tok/s`), while disk-streamed `.mbox` slashes Host RAM **`65.6×` to `65.8×`** (`27.54 -> 0.42 MiB` on `Qwen2.5-7B`; `190.94 -> 2.90 MiB` on `Phi-3.5`).
  - **Pure-RoPE MHA `ri=16` vs `ri=1` physics and `v0.7.0` correction:** In `v0.7.0`, excluding `value_residual=True` from `can_flash` caused `mha_res_*` and `gqa_res_*` to bypass `refresh_interval=16` and run at effective `ri=1`. Fixing `can_flash` in `v0.8.0` puts `ri=16` and `ri=1` on identical cadences: at matched `ri=1`, Value Moment Residuals cut KL **`2.96×`** on `Phi-3.5` (`0.022502 -> 0.007599`, `32/32` vs `30/32` top-1) and **`28.9%`** on `Qwen2.5-7B` (`0.021208 -> 0.015072`); at matched `ri=16`, `Qwen2.5-7B` still improves cosine, KL, MAE, and top-1 over `gqa_drop_int8`, whereas `Phi-3.5`'s LongRoPE dense MHA (where every key coordinate rotates with position) shows rotary centroid drift across 16 steps (`KL 0.173227` vs `0.115284` drop), contrasting directly with decoupled-RoPE MLA (`21.2×` KL win at `ri=16`).

##### `v0.7.0` four-architecture baseline: Absorbed MLA, 32-head MHA (`dim=96`), GQA, and PyTorch DeepSeek-V3

Receipt: [`reports/v070_frontier_multimodel_receipt.json`](reports/v070_frontier_multimodel_receipt.json) (`scripts/56_bench_v070_frontier_multimodel.py`). Evaluates live `horizonkv.attach()` across three frozen MLX architectures on 100% unique, non-repeating repository Python and Zig source code (`109` files, `0` corpus wraps, `32` unseen continuation tokens, `l4_frac=1.0`, `dropped_kv_tokens=0`): `DeepSeek-Coder-V2-Lite-Instruct-4bit` (`16K` MLA, stock KV = `4,387.50 MiB`, `stock_ppl = 1.0004`), `Phi-3.5-mini-instruct-4bit` (`8K`, `32L × 32` KV heads = `1,024` NVMe groups, non-power-of-2 `head_dim=96=(64,32)`, stock KV = `3,168.00 MiB`, `stock_ppl = 1.2559`), and `Qwen2.5-7B-Instruct-1M-4bit` (`8K` GQA, stock KV = `462.00 MiB`, `stock_ppl = 10.3173`), plus Theorem 2b (`24/24` holds, `0.0%` violation, `mean_actual_l2 = 0.058732`, `mean_certified_l2_bound = 12.9112`):

| Model & arm (100% unique dense code, 32 eval tok) | `ri` | Mean cos | Mean KL | Mean MAE | PPL | Top-1 | GPU KV (`MiB`) | Host `L4` (`MiB`) | NVMe `.blk` / Total (`MiB`) | Decode (`tok/s`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `DeepSeek-V2-Lite 16K MLA · mla_drop_int8` | `1` | `0.994739` | `0.000038` | `0.6543` | `1.0005` | `32/32` | `16.16` | `0.00` | `238.68 / 268.20` | `6.82` |
| **`DeepSeek-V2-Lite 16K MLA · mla_res_int8 (0 B res)`** | `1` | **`0.996167`** | **`0.000018`** | **`0.4255`** | `1.0005` | **`32/32`** | `16.16` | **`0.00`** | `238.68 / 268.20` | `5.24` |
| **`DeepSeek-V2-Lite 16K MLA · mla_res_wht4 (0 B res)`** | `1` | **`0.995612`** | **`0.000032`** | **`0.4415`** | **`1.0004`** | **`32/32`** | `16.16` | **`0.00`** | **`120.97 / 150.50`** | `3.16` |
| `DeepSeek-V2-Lite 16K MLA · mla_res_wht3 (0 B res)` | `1` | `0.991493` | `0.000279` | `0.8403` | `1.0009` | `32/32` | `16.16` | `0.00` | **`91.55 / 121.07`** | `3.25` |
| `DeepSeek-V2-Lite 16K MLA · mla_res_wht4_ri16 (RoPE tradeoff)` | `16` | `0.962971` | `0.225461` | `1.3897` | `1.2546` | `31/32` | `47.24` | `0.00` | `120.97 / 150.50` | **`23.55`** |
| `Phi-3.5 8K 32-Head MHA (d=96) · mha_drop_int8` | `16` | `0.987597` | `0.581278` | `2.1731` | `2.3460` | `29/32` | `314.07` | `2.15` | `1,496.88 / 1,588.56` | `7.45` |
| **`Phi-3.5 8K 32-Head MHA (d=96) · mha_res_int8`** | `16` | **`0.999793`** | **`0.002436`** | `0.8851` | **`1.2215`** | `31/32` | `313.55` | `190.94` | `1,496.88 / 1,588.56` | `0.44` |
| **`Phi-3.5 8K 32-Head MHA (d=96) · mha_res_wht4`** | `16` | **`0.999719`** | **`0.005100`** | **`0.8006`** | **`1.2127`** | `31/32` | `313.83` | `190.94` | **`808.31 / 900.00`** | `0.16` |
| **`Phi-3.5 8K 32-Head MHA (d=96) · mha_res_wht3`** | `16` | **`0.999552`** | **`0.019367`** | `1.0288` | `1.3252` | **`32/32`** | `314.22` | `190.94` | **`628.69 / 720.37`** | `0.16` |
| `Qwen2.5-7B 8K GQA · gqa_drop_int8` | `16` | `0.995605` | `0.027691` | `0.2573` | `10.8572` | `28/32` | `45.36` | `0.31` | `216.11 / 229.41` | `42.93` |
| **`Qwen2.5-7B 8K GQA · gqa_res_int8`** | `16` | `0.998649` | **`0.006015`** | **`0.1389`** | `10.6984` | **`30/32`** | `55.76` | `27.54` | `216.11 / 229.41` | `3.30` |
| **`Qwen2.5-7B 8K GQA · gqa_res_wht4`** | `16` | **`0.998653`** | **`0.007147`** | **`0.1449`** | `10.6318` | **`30/32`** | `55.91` | `27.54` | **`111.33 / 124.63`** | `0.99` |
| **`Qwen2.5-7B 8K GQA · gqa_res_wht3`** | `16` | `0.998192` | **`0.007905`** | `0.1592` | **`10.5856`** | **`30/32`** | `56.20` | `27.54` | **`85.13 / 98.44`** | `0.96` |

- **PyTorch DeepSeek-V3 MLA cold scaling (`TorchHorizonMLACache`, `d_c=512`, `d_pe=64`, `T=16,384`, `15,856` cold tokens, projected linearly to `60L × 1M` where dense `fp16` = `64.37 GiB`):**

| Codec (`TorchHorizonMLACache`, `d_c=512`, `d_pe=64`) | `.blk` (`B/tok`) | Total (`B/tok`) | `.blk` vs `fp16` | Total vs `fp16` | Projected `60L × 1M` `.blk` | Projected `60L × 1M` Total | Needle recall | Mean query (`ms`) | Handoff |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `int8` | `584.0` | `665.22` | `1.97×` | `1.73×` | `32.63 GiB` | `37.17 GiB` | `8/8` | `2.230` | `True` |
| **`wht4`** | **`296.0`** | `377.22` | **`3.89×`** | `3.05×` | **`16.54 GiB`** | **`21.08 GiB`** | **`8/8`** | `6.598` | `True` |
| **`wht3`** | **`224.0`** | `305.22` | **`5.14×`** | `3.77×` | **`12.52 GiB`** | **`17.06 GiB`** | **`8/8`** | `6.448` | `True` |

- **Live 8-layer PyTorch HF `DeepseekV3ForCausalLM` on Apple Silicon `mps` (`T=1,024`, `16` eval tokens, synthetic weights, `stock_ppl = 508.3401`):**

| Arm (`DeepseekV3ForCausalLM`, `8L`, `mps`, `T=1,024`) | Mean cos | Mean KL | Mean MAE | Max diff | Top-1 vs Stock | `.blk` Disk (`B`) | Total Disk (`B`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `torch_mla_drop_int8 (Baseline drop)` | `0.789030` | `0.011237` | `0.1169` | `0.8364` | `9/16` | `798,720` | `903,776` |
| **`torch_mla_res_int8 (0 B residual)`** | `0.924255` | `0.003985` | `0.0704` | `0.3957` | **`13/16`** | `798,720` | `903,776` |
| **`torch_mla_res_wht4 (0 B res + WHT-4)`** | **`0.927255`** | **`0.003832`** | **`0.0691`** | `0.3913` | **`13/16`** | **`430,080`** | `535,136` |
| **`torch_mla_res_wht3 (0 B res + WHT-3)`** | `0.924373` | `0.003980` | `0.0707` | **`0.3807`** | **`13/16`** | **`337,920`** | `442,976` |

- **Honest `v0.7.0` tradeoffs (detailed in [`TECHNICAL_REPORT.md`](TECHNICAL_REPORT.md)):** `mla_res_wht4_ri16` speeds up MLA decode `7.45×` (`3.16 -> 23.55 tok/s`, `31/32` top-1) at the cost of RoPE phase drift across 16 steps (`KL = 0.225461` vs `0.000032` at `ri=1`); and on GQA/MHA, `value_residual=True` + `wht4`/`wht3` currently run moment-box scoring and WHT block dequantization on CPU (bypassing Metal FlashDecode), dropping `Qwen2.5-7B` decode from `42.93` to `3.30` / `0.99 tok/s` until fused into Metal and CUDA FlashDecode in `v0.8.0`.

#### 1b. `v0.6.0` Zero-Drop Value Moment Residuals & Mean-Centered WHT on 100% unique `16K` dense code (`Qwen2.5-7B-Instruct-1M-4bit`)

Receipt: [`reports/v060_certified_eps_wht_dense_code_qwen25_7b_16k.json`](reports/v060_certified_eps_wht_dense_code_qwen25_7b_16k.json) (`scripts/55_bench_v060_certified_eps_real.py`). Evaluates frozen `mlx-community/Qwen2.5-7B-Instruct-1M-4bit` (28 layers) across `16,384` tokens of 100% unique, non-repeating repository Python and Zig source code (`32` consecutive unseen continuation tokens, `n_sink=16`, `hot_window=512`, `991` cold blocks of `B=16`, reading only `16/991 = 1.61%` of cold blocks per head; streaming per-group mean frozen from the first `64` cold tokens, max key-bias ratio `39.5×`):

| Arm (`Qwen2.5-7B-1M-4bit`, `16K` unique dense code, `32` eval tok) | Cold vs `fp16` | Cold blks/head | Mean logit cos | Mean KL | Mean logit MAE | Eval PPL | Top-1 vs Stock |
|---|---:|---:|---:|---:|---:|---:|---:|
| `stock_full_kv` (Exact full KV) | `1.00×` | `991.0` | `1.000000` | `0.00000` | `0.0000` | `1.1355` | `32/32` |
| `fixed_drop_int8` (Quest / HKV v0.5 baseline) | `1.94×` | `16.0` | `0.882160` | `0.00751` | `1.1438` | `1.1237` | `32/32` |
| **`fixed_moment_res_int8` (v0.6.0 Zero-Drop Residual)** | `1.94×` | `16.0` | **`0.935027`** | **`0.00248`** | **`0.6650`** | `1.1435` | **`32/32`** |
| `adaptive_moment_res_int8` (v0.6.0 Adaptive + Residual) | `1.94×` | `16.0` | `0.902033` | `0.00293` | `0.6848` | `1.1429` | `32/32` |
| **`adaptive_moment_res_cwht4` (v0.6.0 Centered WHT-4 + Residual)** | **`3.88×`** | `16.0` | **`0.916081`** | **`0.00406`** | **`0.6721`** | **`1.1377`** | **`32/32`** |
| **`adaptive_moment_res_cwht3` (v0.6.0 Centered WHT-3 + Residual)** | **`5.12×`** | `16.0` | **`0.901190`** | **`0.00510`** | **`0.8206`** | `1.1232` | **`32/32`** |

- Live `horizonkv.attach(..., l4_frac=1.0)` on `8,192` unique dense-code tokens: enabling `value_residual=True` cut KL divergence vs Stock Full KV by `6.84×` (`0.03034 -> 0.00443`), cut mean logit MAE by `2.28×` (`0.2152 -> 0.0944`), cut max logit diff by `1.88×` (`1.2461 -> 0.6641`), and raised logit cosine from `0.995536` to `0.999127` (`dropped_kv_tokens=0`; moment boxes add `27.56 MiB` Host RAM vs `0.34 MiB` without residual).
- Theorem 2 deterministic output L2 error certificate held on `20/20` (`100%`) audited real `Qwen2.5-7B` heads; NVMe `HorizonWHTColdArchive` span supersession + `compact()` reclaimed `44/64` superseded file/reasoning blocks for `12.41×` cold NVMe compression vs `fp16` (`6.40×` vs `int8`), and `fold_kv_log_mass()` achieved `4.00×` bit-exact folding (`max_key_radius=0.0`) on duplicate keys.

#### 1c. `Qwen4-35B-A3B` 32K long-generation quality (`362–691` tok, `max 1,024`), sync-vs-async fidelity, SSD I/O & early-edit resume (Issue `#19`)

Receipt: [`reports/phase12_v051_qwen4_long_gen_io_receipt.json`](reports/phase12_v051_qwen4_long_gen_io_receipt.json) (captured prior to committing `scripts/54_eval_qwen4_long_gen_io.py`, recorded `git_sha: 834bea0`). Evaluates frozen `mlx-community/Qwen4-35B-A3B-4bit-text` (`32,768` context tokens, `max_new_tokens=1024`, actual clean-EOS lengths `362–691` tokens across the 18 runs: `645–691` on Task 1, `362–629` on Task 2 with 5 of 6 runs finishing under 512 tokens at EOS, `518–633` on Task 3; isolated subprocess per arm with `mx.set_cache_limit(2 GiB)`) across three free-running tasks on the same technical repository haystack: executed Python module unit tests (`6/6` assertions via `subprocess.run`), multi-hop policy erratum correction (`6/6`, verifying active `19`, `ap-northeast-1`, `900`, `backoff_cap=76` without citing stale `v1` values as active), and cross-section deployment runbook JSON synthesis (`6/6`).

| Arm (`Qwen4-35B-A3B`, `32K`, `max 1,024` tok) | Total (`18`) | Exec code / Multi-hop / JSON | Clean EOS | Mean `tok/s` | `p50 / p95 / p99` (`ms`) | Mean SSD read (`MiB/turn`) | Mean SSD write (`MiB/turn`) |
|---|---:|---|---:|---:|---|---:|---:|
| Stock QSA (full GPU KV, `861.5 MiB`) | `18/18` | `6/6` / `6/6` / `6/6` | `3/3` | `66.2` | `15.0 / 15.8 / 16.6` | `0.0` | `0.00` |
| HorizonKV NVMe L4 (`ri=1`, sync) | `18/18` | `6/6` / `6/6` / `6/6` | `3/3` | `18.9` | `47.1 / 82.4 / 102.0` | `29,933.5` | `7.11` |
| HorizonKV NVMe L4 (`ri=16`, sync) | `18/18` | `6/6` / `6/6` / `6/6` | `3/3` | `64.9` | `15.0 / 22.7 / 27.2` | `2,192.5` | `7.42` |
| **HorizonKV NVMe L4 (`ri=16`, async)** | **`18/18`** | **`6/6` / `6/6` / `6/6`** | **`3/3`** | `60.3` | `17.8 / 27.0 / 37.7` | `2,119.0` | `7.21` |
| **HorizonKV NVMe L4 (`ri=32`, sync)** | **`18/18`** | **`6/6` / `6/6` / `6/6`** | **`3/3`** | **`81.2`** | **`11.3 / 15.6 / 17.8`** | `1,206.5` | `7.46` |
| HorizonKV NVMe L4 (`ri=32`, async) | `17/18` | `6/6` / `6/6` / `5/6` | `3/3` | `81.0` | `12.0 / 15.3 / 17.9` | `1,149.8` | `7.11` |

- Sync vs 1-step-ahead async fidelity (`q_{t-1}` prefetch): At `ri=16`, sync and async both scored `18/18` (`3/3` EOS, matching greedy prefix `123 / 69 / 23` tokens across the 3 tasks before wording diverged). At `ri=32`, sync scored `18/18` while async scored `17/18` (`101 / 115 / 50` matching prefix tokens, writing `"checksum_modulus": 97` instead of `997` on Task 3), confirming a real 1-step lag tradeoff at `ri=32` and validating `ri=16` as the default.
- Exact-prefix resume vs 10%-depth edit (`Part B`, `32,768` tok): Exact-prefix cold resume (`load_session=21.75 ms`, follow-up `252.79 ms`) finished in `274.54 ms` (`57.83×` faster than full re-prefill, `207.74 MiB` read / `0.46 MiB` write, `ORBIT-4419` exact hit). Editing 1 line at 10% depth (`ORBIT-4419 -> ORBIT-9827`) and loading a 10% prefix checkpoint (`29.33 ms`) still re-prefilled the 90% downstream suffix (`29,491` tok) in `15,659.81 ms` (`1.014×` vs full `15,878.06 ms`, `5,779.04 MiB` read / `309.01 MiB` write, zero stale ghosting) because Qwen4's 30 `GatedDeltaNet` recurrent SSM layers are non-trimmable.

#### 1d. Zero-calibration `horizonkv.attach()` + `horizonkv.prefill()` on real MLX MLA and GQA

Receipt: [`reports/phase12_v050_layerwise_gqa_mla_receipt.json`](reports/phase12_v050_layerwise_gqa_mla_receipt.json). Evaluates frozen pretrained `DeepSeek-Coder-V2-Lite-Instruct-4bit-mlx` (`16,384` tokens, 27L MLA) and `Qwen2.5-7B-Instruct-1M-4bit` (`32,768` tokens, 28L GQA, `l4_frac=1.0`, `dropped_kv_tokens=0`) across 8 planted passkeys (`5%..95%` depths) with zero calibration and zero precomputed tomography. Each arm runs in an isolated child process with `mx.set_cache_limit(2 GiB)`.

| Model & mode (zero calibration, 8 depths) | Recall | Prefill (`tok/s`) | GPU KV | `L4` Host RAM | `L4` NVMe | Dropped KV | Peak GPU |
|---|---:|---:|---:|---:|---:|---:|---:|
| `DeepSeek-Coder-V2-Lite-4bit` (`16K` MLA) · Stock | `6/8 (75.0%)` | `2,806.4` | `4,320.00 MiB` | `0.00 MiB` | `0.00 MiB` | `0` | `17.05 GiB` |
| `DeepSeek-Coder-V2-Lite-4bit` (`16K` MLA) · Streaming | `8/8 (100.0%)` | `52.4` | `15.71 MiB` | `0.00 MiB` | `267.93 MiB` | `0` | `10.22 GiB` |
| **`DeepSeek-Coder-V2-Lite-4bit` (`16K` MLA) · Layerwise** | **`7/8 (87.5%)`** | **`1,579.1`** (`30.1×` vs stream) | **`15.71 MiB`** (`275.0×`) | **`0.00 MiB`** | `267.93 MiB` | **`0`** | **`10.05 GiB`** |
| `Qwen2.5-7B-Instruct-1M-4bit` (`32K` GQA) · Stock | `8/8 (100.0%)` | `2,105.1` | `1,792.00 MiB` | `0.00 MiB` | `0.00 MiB` | `0` | `7.86 GiB` |
| `Qwen2.5-7B-Instruct-1M-4bit` (`32K` GQA) · Streaming | `8/8 (100.0%)` | `20.1` | `56.93 MiB` | `27.68 MiB` | `957.41 MiB` | `0` | `5.05 GiB` |
| **`Qwen2.5-7B-Instruct-1M-4bit` (`32K` GQA) · Layerwise** | **`8/8 (100.0%)`** | **`2,301.7`** (`114.5×` vs stream) | **`41.32 MiB`** (`43.4×`) | **`0.34 MiB`** | `965.07 MiB` | **`0`** | **`4.79 GiB`** |

- Cold `save_session()` / `load_session()` on the layerwise caches: `Qwen2.5-7B-Instruct-1M-4bit` (`32,768` tok) saved in `577.33 ms`, reopened cold in `69.21 ms`, and recalled `604819` (`hit=True`) at `65.2 tok/s` mean probe decode (`75.1 tok/s` Stock); `DeepSeek-Coder-V2-Lite-4bit` (`16,384` tok) saved in `178.58 ms`, reopened cold in `9.82 ms`, and reproduced the live layerwise prediction byte-for-byte on probe #3 (`emerald-lynx-412`, missed by both Stock and layerwise on the 16B base model).

#### 1e. Adaptive 3-tier Host-RAM / NVMe memory Pareto (`32L × 610,000`-token MLA `SBOX-8`)

Receipt: [`reports/phase12_v050_tier_pareto_receipt.json`](reports/phase12_v050_tier_pareto_receipt.json).
- Methodology caveat: Reuses one synthetic `32L × 610,000`-token absorbed-MLA `SBOX-8` session (`20.94 GiB` dense fp16 equivalent, `12.08 GiB` NVMe, `256` planted needles, CPU lookup microbenchmark with width-debiased Stage-1a `SBOX-8` and exact allocated-buffer RAM capacity accounting, zero Transformer layer compute) across all three `tier_policy` settings, plus a live `1L × 32,768`-token lazy RAM-to-NVMe spill check. On `ram_first`, `ram_archive_capacity_mib` matches `host_ram_mib` (`12,373.95 MiB`, strictly inside the `16,384 MiB` budget with zero spare doubling overhead on reopen).

| Tier policy (`32L × 610,000` tok, `SBOX-8`) | Active tier | Cold open (`ms`) | First / later query (`ms`) | Host RAM (`MiB`) | NVMe index read (`MiB`) | Pruned | Needles / spans | Speedup vs NVMe |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `tier_policy="nvme"` (`0 MiB` budget) | `nvme_disk` | `22.8` | `468.7 / 450.3` | `0.00` | `240.35` | `99.83%` | `256/256` / `256/256` | `1.00×` |
| `tier_policy="auto"` (`512 MiB` budget) | `nvme_ram_index` | `20.9` | `457.2 / 419.3` | `167.96` | `93.39` (`2.57×`) | `99.83%` | `256/256` / `256/256` | `1.07×` |
| **`tier_policy="ram_first"` (`16,384 MiB` budget)** | **`ram`** | `3,425.4` | **`287.9 / 282.1`** | `12,373.95` | **`0.00`** | `99.83%` | **`256/256` / `256/256`** | **`1.60×`** |

- Live lazy RAM-to-NVMe spill (`1L × 32,768` tok, `8.0 MiB` RAM cap): started in `ram` at `4,096` tokens (`2.208 MiB` RAM, `0.000 MiB` NVMe), spilled automatically to `nvme_ram_index` past the cap (`0.007 MiB` RAM, `20.698 MiB` NVMe at `32,768` tokens), and recalled the pre-spill needle (`needle_recalled_post_spill=True`).

#### 1f. End-to-end `DeepseekV3ForCausalLM` and `vLLM v1` connector on `mps`

Receipt: [`reports/phase12_v050_hf_torch_mla_mps_e2e_receipt.json`](reports/phase12_v050_hf_torch_mla_mps_e2e_receipt.json).
- Methodology caveat: Runs full multi-layer `transformers.DeepseekV3ForCausalLM` forward passes (8 layers, `H=8`, `hidden=512`, `kv_lora_rank=256`, `qk_rope_head_dim=32`, synthetic random weights in `float32` on Apple Silicon `mps` GPU to avoid a Stock HF `transformers 5.27.1` MPS `bfloat16` causal-mask bug) plus `HorizonKVConnector(vllm_config=...)` on `mps`. On NVIDIA/AMD GPUs, pass `--device cuda --model deepseek-ai/DeepSeek-V2-Lite-Chat` to [`scripts/53_bench_hf_torch_mla_e2e.py`](scripts/53_bench_hf_torch_mla_e2e.py).

| Check (`DeepseekV3ForCausalLM`, `8L`, `mps/float32`) | Scope | Measured result | Status |
|---|---|---|---|
| `1. Short-context parity vs Stock DynamicCache` | `T=64`, `16` gen tok | `prefill diff=2.50e-06`, `decode diff=1.34e-06`, `16/16` tokens | `PASS` |
| `2. Long-context NVMe L4 compression (SBOX-8)` | `T=4,096`, `hot=128` | `3.170 MiB` vs `36.141 MiB` (`11.40×`), `0 B` Host RAM, `10.20 MiB` NVMe (`22.7` vs `90.4 tok/s`) | `PASS` |
| `3. Cold save_session() / load_session()` | `T=4,096` | `save=12.62 ms`, `cold_open=15.87 ms`, `logit diff=0.000000`, `top1_match=True` | `PASS` |
| `4. vLLM v1 HorizonKVConnector (vllm_config=...)` | `8L × 1,024` on `mps` | `full_restore=68.63 ms` (`cos=0.99998`), `dc_box=94.76 ms` (`8/8` needles, `70.9%` pruned, `cos=0.99997`) | `PASS` |

---

### 2. `v0.4.0` Zig native core, MLA Super-Box, Dense Quality, and Qwen3.5 Hybrid receipts

#### 2a. 32-Layer × `610,000`-token MLA cold resume (`SBOX-8` + Zig parallel `pread` + SIMD)

Receipt: [`reports/phase11_v040_torch_mla_sbox_receipt.json`](reports/phase11_v040_torch_mla_sbox_receipt.json).
- **Methodology caveat:** Synthetic 32-layer absorbed-MLA CPU lookup microbenchmark (`610,000` tokens, `d_c=512`, `d_pe=64`, `H=16`, isotropic `N(0, 1)` background latents, `1.4×` RMSNorm planted needles, zero Transformer layer compute, `PCIe H2D = 0 B` on CPU). Measures cold NVMe index I/O, Zig `pread` + SIMD scoring, Level-2 `.mla.sbox` pruning, and retrieval plumbing across a `12.08 GiB` (`12,373.95 MiB`) NVMe session (`20.94 GiB` dense fp16 equivalent).

| Config (`32L × 610,000` tok, cold NVMe resume) | First query (`ms`) | Later mean (`ms`) | NVMe index read (`MiB`) | Resident RAM (`MiB`) | Active KV (`MiB`) | Needles | Spans | Head-0 cos | Speedup vs v0.3 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Flat `.mla.box` (Python v0.3 baseline) | `1,849.5` | `1,786.7` | `1,343.82` | `0.00` | `26.80` (`800.3×`) | `256/256` | `256/256` | `0.99997` | `1.00×` |
| Flat `.mla.box` (Zig `pread` + SIMD) | `1,080.5` | `1,081.4` | `1,343.82` | `0.00` | `26.80` (`800.3×`) | `256/256` | `256/256` | `0.99997` | `1.71×` first / `1.65×` later |
| **`SBOX-8` disk mode (Zig v0.4 default)** | **`384.3`** | **`407.0`** | **`240.35`** (**`5.59×`**) | **`0.00`** | `26.88` (`797.9×`) | **`256/256`** | **`256/256`** | `0.99997` | **`4.81×`** first / **`4.39×`** later |
| **`SBOX-8` RAM-index mode (Zig v0.4)** | **`381.1`** | **`339.2`** | **`93.39`** (**`14.39×`**) | `167.96` | `26.88` (`797.9×`) | **`256/256`** | **`256/256`** | `0.99997` | **`4.85×`** first / **`5.27×`** later |

#### 2b. Pure-Zig `Aes256Gcm` live encryption overhead (`Qwen4-35B-A3B`, `131,072` tokens)

Receipts: [`reports/phase11_v040_zig_crypto_receipt.json`](reports/phase11_v040_zig_crypto_receipt.json) (v0.4.0 Zig `std.crypto.aead.aes_gcm.Aes256Gcm`) vs [`reports/phase10_v030_crypto_receipt.json`](reports/phase10_v030_crypto_receipt.json) (v0.3.0 Python `cryptography`/OpenSSL). Both run 3 interleaved Plaintext vs Encrypted pairs at `131,072` tokens (`n_sboxes=512 > 400`, exercising `.kv`, `16 KiB .idx` pages, and `.sbox` live during `ri=16` async-prefetched decode):

| Metric (`Qwen4-35B-A3B`, `131,072` tok, 3 interleaved pairs) | Plaintext NVMe `L4` | v0.3.0 Python `AES-256-GCM` | **v0.4.0 Zig `AES-256-GCM`** | Verification / improvement |
|---|---:|---:|---:|---|
| **Prefill throughput (`chunk=1024`)** | `1,667.47 ± 2.70 tok/s` | `1,308.50 ± 47.35 tok/s` | **`1,486.27 ± 13.20 tok/s`** | Overhead cut **`+24.01%` -> `+12.20% ± 1.02%`** (`1.97×` lower) |
| **Sustained 128-tok decode (`ri=16`, async)** | `77.94 ± 1.29 tok/s` | `77.90 ± 1.08 tok/s` | **`75.85 ± 0.57 tok/s`** | `p50 = 13.03 ± 0.11 ms` vs `13.02 ± 0.26 ms` (`+0.01 ms`) |
| **Decode `p99` (`ms`)** | `16.79 ± 1.03` | `15.85 ± 0.31` | **`17.19 ± 0.59`** | Within `+0.40 ms` of plaintext |
| **Encrypted `save_session()` / cold open** | n/a | `2,031.1 ms` / `52.96 ms` | **`744.6 ms`** / **`54.13 ms`** | **`2.73×` faster** encrypted session export |
| **NVMe L4 footprint (`n_sboxes=512`)** | `1,371.27 MiB` | `1,377.71 MiB` (`+0.47%`) | **`1,377.71 MiB` (`+0.47%`)** | Identical wire format; zero OpenSSL dep in Zig |
| **Decode token parity & tamper checks** | baseline | `0/384` diff, `5/5` tamper | **`0/384` diff, `5/5` tamper** | Exact greedy match + crypto-shred verified on `close()` |

#### 2c. Paired Stock vs HorizonKV dense long-context reasoning (`32K` and `64K`, `Qwen4-35B-A3B`)

Receipt: [`reports/phase11_v040_dense_quality_receipt.json`](reports/phase11_v040_dense_quality_receipt.json). Evaluates 12 non-needle tasks on the exact same prompts: 4 four-hop variable-tracking chains (`8% -> 34% -> 62% -> 86%`), 4 five-key distributed aggregations (`10%..90%`), and 4 cross-file HorizonKV codebase diagnosis questions (Zig + Python source files), graded with field-bound regexes (`max_new_tokens=64`):

| Context & Mode (`Qwen4-35B-A3B-4bit`) | Total Pass | 4-Hop VT | 5-Key Agg | Cross-File Code | Full-Attn GPU KV | Peak GPU | Decode (`tok/s`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `32,768` tok · Stock Full-KV | `11/12` | `4/4` | `3/4` | `4/4` | `806.25 MiB` | `31.62 GiB` | `66.37` |
| **`32,768` tok · HorizonKV NVMe `L4`** | **`11/12`** | **`4/4`** | `3/4` | **`4/4`** | **`53.08 MiB`** (`15.19×`) | **`30.97 GiB`** | **`80.41`** (`1.21×`) |
| `65,536` tok · Stock Full-KV | `10/12` *(11/12 ex-trunc)* | `3/4` *(1 trunc)* | `3/4` | `4/4` | `1,606.25 MiB` | `32.46 GiB` | `62.53` |
| **`65,536` tok · HorizonKV NVMe `L4`** | **`12/12`** | **`4/4`** | **`4/4`** | **`4/4`** | **`52.38 MiB`** (`30.67×`) | **`30.97 GiB`** | **`80.04`** (`1.28×`) |

*(Note: At `65,536` tokens, Stock `VT_04` wrote out a verbose reasoning chain and hit `max_new_tokens=64` right after typing the first digit `6` of `6208`, while Stock `AGG_04` genuinely missed `PR-7A` and answered `PR-7D`.)*

#### 2d. 20-Turn encrypted cold-swap soak & live `Qwen3.5-2B-4bit` hybrid persistence

Receipt: [`reports/phase11_v040_multiturn_soak_receipt.json`](reports/phase11_v040_multiturn_soak_receipt.json).
- In a 20-turn, 4-session encrypted soak (`Qwen4-35B-A3B-4bit`, `4 × 16,384` base tokens, AES-256-GCM + atomic `gen_<id>` overwrite each turn), HorizonKV hit **`20/20`** cross-session and cross-turn recall, held active GPU KV flat at **`50.33–51.08 MiB`**, opened cold encrypted sessions in **`71.75 ms`** mean, and held a steady-state open FD delta of **`0`** (`78` FDs at Turn 0 through `78` FDs at Turn 19).
- On live `Qwen3.5-2B-4bit` (`16,405` tokens, `sector_align=True`, `encrypt_l4=True`), HorizonKV patched `6/24` full-attention `Qwen3NextAttention` layers while preserving 18 `GatedDeltaNet` `ArraysCache` layers, matched Stock at **`0.000000`** short-prompt max logit diff (`9.63 MiB` GPU KV, `144.56 MiB` encrypted NVMe, `100%` of `.blk` files `4 KiB`-aligned), reopened cold in **`31.40 ms`** (`145.23 ms` save), matched **`48/48` bit-exact cold-resumed decode tokens (`0.000000` max logit diff)**, and recalled **`NEBULA-8842`** from cold encrypted NVMe `L4`.

#### 2e. Real-model `ClusteredBallBoxIndex` empirical audit (`Qwen4-35B-A3B`, `65,536` tokens)

Receipt: [`reports/phase11_v040_clustered_qbox_receipt.json`](reports/phase11_v040_clustered_qbox_receipt.json).
- Extracted `16,384` real 128-D `QSAIndexer` keys and 24 real 4-head queries from Layers 3, 23, and 39 of `Qwen4-35B-A3B-4bit`.
- **Correctness:** **`0`** Higham upper-bound violations across every cluster and query; **`24/24` (`100%`)** exact top-K parity vs brute force at `K=64` and `K=256` for both 4-head ReLU and 1-head dot product.
- **Empirical negative result on frozen LLM key geometry:** Real `QSAIndexer` keys exhibit high spectral effective rank (`eff_rank = 56.09–73.22` out of `128`, cluster `r/mu = 0.756–1.127`), yielding `0.00%` temporal QBox pruning and `0.02%–0.04%` mean clustered Ball+Box pruning across `cs=16` (`K=64, 256`, max `0.12%`). `ClusteredBallBoxIndex` achieves `>70%` certified exact pruning on low-intrinsic-rank key sets (`tests/test_qbox.py`), while production LLM inference relies on approximate Dual-Channel (`UB ∪ Midpoint`) fixed-budget selection + Level-2 Super-Boxes.

---

### 3. `Qwen4-35B-A3B` (256 experts, 1M native): `1,048,576`-token evaluation

Stock `Qwen4-35B-A3B` has 30 linear-attention layers (`61.55 MiB` SSM state) and 10 `full_attention` layers using `QSAIndexer`. At `1,048,576` tokens, stock `Qwen4-35B-A3B` allocates `25.00 GiB` of GPU KV across those 10 full-attention layers. HorizonKV (`palimpsest/mlx_x0/qwen4_hkv.py`) aligns `int8` KV and `fp16` compressed indexer blocks to Qwen4's 4-token `QSAIndexer` layout on NVMe, keeping all `S > 1` prefill chunks and prompts exact per query (strictly causal, zero cross-token block cap) while using a Level-2 `B=64` Super-Box (`idx.sbox`, approximate fixed-budget `top_sboxes=256`) for `S == 1` live decode refreshes past ~102K tokens.

#### Stock Apple MLX vs HorizonKV `v0.3.0` and `v0.2.1` at `1,048,576` tokens (paired 8-needle document)

Receipts: [`reports/phase8_qwen4_35b_stock_1m_receipt.json`](reports/phase8_qwen4_35b_stock_1m_receipt.json) vs [`reports/phase10_v030_1m_receipt.json`](reports/phase10_v030_1m_receipt.json) (`v0.3.0` staggered async NVMe prefetch + zero-copy Metal `.view()` packed-`int8` KV + `O(N)` L2 bitmap/LUT prefill; historical baseline prior to v0.4.0 Zig core) and [`reports/phase8_qwen4_35b_1m_receipt.json`](reports/phase8_qwen4_35b_1m_receipt.json) (`v0.2.1` sync baseline).

| Metric (`Qwen4-35B-A3B-4bit-text`, `1,048,576` tokens) | Stock Apple MLX | HorizonKV `v0.2.1` | **HorizonKV `v0.3.0`** | Notes / tradeoff |
|---|---:|---:|---:|---|
| **1M 8-needle recall (`5%..95%` depths)** | `8/8 (100.0%)` | `8/8 (100.0%)` | **`8/8 (100.0%)`** | Same document & 8 needles; WikiText-2 loops ~3.5x |
| **1M 2-fact multi-hop (`17.9% + 82.1%`)** | *(not run)* | `True` | **`True`** (`674,085` apart) | Both passkeys returned in order |
| **1M absent-fact guard (`copper-whale-999`)** | *(not run)* | `True` | **`True`** (`NOT PRESENT`) | No invented passkey digits |
| **1M long follow-up (`S=98..108`, `56.4%`)** | *(not run)* | `True` (`S=108`) | **`True`** (`S=98`) | Exact `S > 1` indexer path |
| **Intra-block causality diff (`mutated_from=510`)** | `0.000000` | *(unit-tested)* | **`0.000000`** | Verified live at `1,048,576` tokens (`strictly_causal=True`) |
| **Active full-attention GPU KV** | `25.00 GiB` | `51.01 MiB` | **`51.83 MiB`** (`493.9×`) | `10.89 MiB` hot + `40.93 MiB` working set (`ri=32` async) |
| **Total GPU cache state (incl. 30 SSM layers)** | `25.06 GiB` | `112.56 MiB` | **`113.38 MiB`** | `51.83 MiB` full-attn KV + `61.55 MiB` linear SSM |
| **Peak MLX GPU memory (prefill / post-probes)** | `57.59 GiB` | `30.97 GiB` | **`31.31 / 32.19 GiB`** | **`-25.40 GiB` (`-44.1%`)** post-probes; **`-45.6%`** prefill |
| **macOS `phys_footprint` (prefill / post-probes)** | *(not recorded)* | `34.67 / 35.38 GiB` | `35.07 / 36.30 GiB` | Lifetime max `40.00 GiB` with `mx.set_cache_limit(2 GiB)` |
| **Permanent `L4` Host RAM / `L4` NVMe SSD** | `0 GiB / 0 GiB` | `0.0000 / 10.71 GiB` | **`0.0000 / 10.71 GiB`** | `0 B` at block boundary (including resumed sessions) |
| **Exact causal prefill (`chunk=1024`)** | **`554.3 tok/s`** | `276.1 tok/s` | **`436.4 tok/s`** (`40m 03s`) | **`1.58×` vs `v0.2.1`** (`78.7%` of Stock) |
| **Sustained 256-tok decode (`ri=32`, 80 refreshes)** | `36.4 tok/s` *(ri=1)* | `56.5 tok/s` (`p99=81.9ms`) | **`82.98 tok/s`** (**`p99=15.60ms`**) | **`2.28×` Stock**; `5.32×` lower p99 vs sync (`82.96ms`) |
| **Sustained 256-tok decode (`ri=16`, 160 refreshes)** | `36.4 tok/s` *(ri=1)* | `51.1 tok/s` (`p99=80.9ms`) | **`80.27 tok/s`** (**`p99=15.71ms`**) | `5.37×` lower p99 vs sync (`84.43ms`); `160/160` hits |
| **Sustained 64-tok decode (`ri=1`, matched cadence)** | **`36.4 tok/s`** | `12.7 tok/s` | *(see `v0.2.1`)* | Every-step NVMe refresh remains slower than GPU `QSAIndexer` |
| **Self-contained 1M session save / open / TTFT** | ≈`31m 32s` re-prefill (derived) | `5.81 s` / `17.0 ms` / `623.4 ms` | **`8.81 s` / `14.94 ms` / `859.1 ms`** | `874.1 ms` cold open+token (`hit=True`, `30.7%` depth) |

#### 1M Decode Tail-Latency Ablation (`async_prefetch_decode_ab`, same 1M snapshot, 256 tokens each)

Receipt: [`reports/phase10_v030_1m_receipt.json`](reports/phase10_v030_1m_receipt.json) (15 s thermal settle between modes, plus an end-of-run `sync_unstaggered_ri32_repeat` verifying `<2%` thermal drift: `76.31 -> 74.79 tok/s`, `p99 82.96 -> 83.70 ms`):

| Mode (`1,048,576` tok, 256 gen tokens) | `ri` | Refreshes | Async hits | Avg wait / hit | Sustained (`tok/s`) | `p50` (`ms`) | `p95` (`ms`) | **`p99` (`ms`)** | `max` (`ms`) | `p99 / p50` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Sync unstaggered (baseline) | `32` | `80` | `0` | `0.000 ms` | `76.31` | `10.75` | `11.66` | `82.96` | `84.28` | `7.72×` |
| Sync staggered (`<=1` layer/step) | `32` | `80` | `0` | `0.000 ms` | `74.95` | `10.95` | `19.33` | `21.97` | `22.48` | `2.01×` |
| **Async staggered double-buffered** | **`32`** | **`80`** | **`80/80`** | **`0.003 ms`** | **`82.98`** | `11.60` | `14.84` | **`15.60`** | **`16.20`** | **`1.34×`** |
| Sync unstaggered (baseline) | `16` | `160` | `0` | `0.000 ms` | `64.95` | `10.80` | `81.01` | `84.43` | `85.76` | `7.82×` |
| Sync staggered (`<=1` layer/step) | `16` | `160` | `0` | `0.000 ms` | `65.26` | `17.46` | `18.90` | `19.30` | `19.94` | `1.11×` |
| **Async staggered double-buffered** | **`16`** | **`160`** | **`160/160`** | **`0.002 ms`** | **`80.27`** | `12.54` | `14.65` | **`15.71`** | **`16.24`** | **`1.25×`** |

Notes on the 1M tables:
- **Honest `p50` vs `p99` tradeoff:** Overlapping background NVMe prefetch with Metal decode trades a small median step increase (`10.75 -> 11.60 ms` at `ri=32`, `+0.85 ms` from background CPU + NVMe thread contention) in exchange for eliminating the `83 ms` stall (`p99` drops `82.96 -> 15.60 ms`, raising sustained throughput `76.31 -> 82.98 tok/s`).
- **macOS memory accounting:** Stock MLX's `ps -o rss` (`2.86 GiB`) omits Metal GPU-wired allocations on unified memory and is not comparable to `phys_footprint`. HorizonKV logs true `phys_footprint` (`RUSAGE_INFO_V4`), which stayed flat at `32.94..35.07 GiB` across the `65K -> 1,048,576` prefill sweep (`36.30 GiB` after all probes) with `mx.set_cache_limit(2 GiB)`.
- Decode cadence: short 15-token probe decode triggers zero NVMe refreshes under `ri=32` and is not used as a headline speed. Every decode row above runs 256 tokens covering 80 (`ri=32`) or 160 (`ri=16`) live NVMe refreshes across the 10 full-attention layers. At matched every-step cadence (`ri=1`), synchronous NVMe refresh (`12.7 tok/s`) remains slower than stock GPU-resident `QSAIndexer` (`36.4 tok/s`).

#### Strict autoregressive KL divergence and perplexity (`Qwen4-35B-A3B`, post-fix)

Receipt: [`reports/phase9_groundbreaking_receipt.json`](reports/phase9_groundbreaking_receipt.json) (`eval_n=256` strict `chunk=1` tokens on 1 held-out WikiText-2 stream, Stock Apple MLX vs HorizonKV NVMe `L4` at `refresh_interval=16`). Negative `ΔPPL` on 256 tokens is small-sample variance; `KL` and `top-1` agreement show `int8` + refresh approximation noise, not superiority over exact attention.

| Context | Stock PPL | HorizonKV PPL | `ΔPPL` | KL (`nats`) | Top-1 agreement | Active full-attn KV | Total GPU state (incl. SSM) | Off-boundary tail |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `32,768` | `5.696` | `5.570` | `-2.21%` | `0.0307` | `91.80%` | `50.10 MiB` | `111.65 MiB` | `0.15 MiB` |
| `65,536` | `5.357` | `5.278` | `-1.47%` | `0.0446` | `90.23%` | `50.07 MiB` | `111.61 MiB` | `0.15 MiB` |

#### Multi-file repository lookup (`Qwen4-35B-A3B`, `65,536` tokens, post-fix)

Receipt: [`reports/phase9_coding_agent_qwen4_64k_receipt.json`](reports/phase9_coding_agent_qwen4_64k_receipt.json). Evaluates 12 single-turn constant and cross-file symbol lookup questions (6 single-file + 6 multi-hop across 13 real source files separated by 46K to 58K tokens; this is a multi-file recall eval, not SWE-bench patch execution).

| Mode (`Qwen4-35B-A3B-4bit`, `65,536` tok) | Exact pass | Single / Multi-hop | Subscore | Full-attn GPU KV | Total GPU state (incl. SSM) | `L4` NVMe | Peak GPU | Prefill (`tok/s`) | Decode (`tok/s`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Stock full-KV | **`10/12`** | `6/6` / `4/6` | `94.4%` | `1,606.25 MiB` | `1,667.80 MiB` | `0.0 MiB` | `32.0 GiB` | **`2,254.9`** | **`65.9`** |
| **HorizonKV NVMe `L4`** | **`9/12`** | `6/6` / `3/6` | `90.3%` | **`50.08 MiB`** (`32.1×`) | `111.62 MiB` | `686.3 MiB` | **`30.3 GiB`** | `880.9` | `56.8` |
| Bounded eviction (`RotatingKVCache`) | `0/12` | `0/6` / `0/6` | `6.8%` | `44.18 MiB` | `105.73 MiB` | `0.0 MiB` | `30.3 GiB` | `2,519.9` | `73.0` |

---

### 4. DeepSeek MLA on MLX and PyTorch/CUDA/ROCm

Stock `mlx-lm` expands DeepSeek-V2's `kv_b_proj` into 16 full heads (`33.75 GiB` GPU KV at `128K` on a 16B model). HorizonKV stores compressed `(c_KV: 512, k_pe: 64)` latents in bounded GPU VRAM plus `O(T)` NVMe `B=16` `DC-Box` blocks, scoring cold latents in standard DeepSeek absorbed query space (`q_nope @ W_UK @ c_KV^T + q_pe @ k_pe^T`, supporting 4-bit quantized `kv_b_proj`).

#### 4a. Apple Silicon MLX: `DeepSeek-Coder-V2-Lite-Instruct` (16B / 27L MLA, pre-v0.2.1 receipt)

Receipt: [`reports/phase9_deepseek_mla_receipt.json`](reports/phase9_deepseek_mla_receipt.json) *(pre-v0.2.1 `mla.py`: streaming rows skipped `L4` on `L > 64` chunks and sampled `15.71 MiB` hot-only KV before decode; active decode adds up to `~60.8 MiB` working set)*. Streaming throughput and layerwise-recall throughput are listed separately below:

| Mode (`DeepSeek-Coder-V2-Lite-4bit`) | Context / Mode | Peak GPU RAM | Hot GPU KV | `L4` NVMe | Prefill (`tok/s`) | Decode (`tok/s`) | Recall |
|---|---|---:|---:|---:|---:|---:|---:|
| Stock MLX MLA | `64K, B=1` | `29.70 GiB` | `17,280.0 MiB` | `0.0 MiB` | `755.3` | `25.9` | `3/8` (`6/8` @ 16K) |
| HorizonKV MLA (streaming `O(1)` prefill, drifts) | `64K, B=1` | `8.49 GiB` | `15.71 MiB` *(hot)* | `1,098.5 MiB` | `3,707.0` | `28.3` | *(drifts; streaming recall not reported in receipt)* |
| **HorizonKV MLA (layerwise Flash `L4` recall)** | **`64K, B=1`** | **`14.90 GiB`** | `15.71 MiB` *(hot)* | `1,098.5 MiB` | **`486.7`** (`0.64×`) | n/a | **`3/8`** (**`7/8`** @ 16K) |
| Stock MLX MLA | `128K, B=1` | `50.73 GiB` | `34,560.0 MiB` | `0.0 MiB` | `367.3` | `14.3` | n/a |
| HorizonKV MLA (streaming `O(1)` prefill) | `128K, B=1` | `8.49 GiB` | `15.71 MiB` *(hot)* | `2,205.9 MiB` | `3,383.4` | `26.0` | n/a |
| HorizonKV MLA (streaming `O(1)` prefill) | `128K, B=4` | `8.54 GiB` | `62.86 MiB` *(hot)* | `8,823.7 MiB` | `3,293.9` | `26.7` | n/a |

- At `16K`, layerwise Flash MLA NVMe scored `7/8` vs Stock `6/8` (`n=8`, small-sample variance) with `1,725.1 tok/s` prefill and `10.05 GiB` peak GPU. At `64K`, both matched at `3/8` (2.4B-active base model drops off past 16K) with `486.7 tok/s` layerwise prefill (`1.55×` slower than Stock) and `14.90 GiB` peak GPU.

#### 4b. Community GPU and CPU synthetic absorbed-MLA receipts (flat `.mla.box`, pre-`SBOX-8`)

Receipts: [`reports/phase9_torch_mla_610k_cpu_receipt.json`](reports/phase9_torch_mla_610k_cpu_receipt.json), [`reports/phase9_torch_mla_610k_rocm_receipt.json`](reports/phase9_torch_mla_610k_rocm_receipt.json), [`reports/phase9_torch_mla_610k_60l_rocm_receipt.json`](reports/phase9_torch_mla_610k_60l_rocm_receipt.json), [`reports/phase9_torch_mla_610k_cuda_t4_receipt.json`](reports/phase9_torch_mla_610k_cuda_t4_receipt.json), [`reports/phase9_torch_mla_128k_32layer_cuda_t4_sustained_receipt.json`](reports/phase9_torch_mla_128k_32layer_cuda_t4_sustained_receipt.json), and [`reports/win_rtx5070_mla_receipt.json`](reports/win_rtx5070_mla_receipt.json).
- **Methodology caveat:** All rows below run `scripts/bench_cuda_mla.py` synthetic absorbed-MLA lookup (`d_c=512`, `d_pe=64`, `H=16`, isotropic `N(0, 1)` background latents, `1.4×` RMSNorm needles at `~33.6σ` SNR, zero Transformer layer compute). These community runs ran on `v0.2.1` / `v0.3.0` flat `.mla.box` scanning (prior to `v0.4.0` Level-2 `.mla.sbox` + Zig `pread` in Section 2a and `v0.5.0` adaptive tiering in Section 1e).

| Hardware & runtime (flat `.mla.box`, pre-`SBOX-8`) | Shape | Prefill (`tok/s`) | Active GPU KV | Host RAM | NVMe disk | Cold open | First / mean query | Needles / spans |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Apple M5 Max CPU (`v0.2.1` baseline) | `610K × 1L` | `239,850.1` | `0.837 MiB` (`800.9×`) | `0 B` | `381.44 MiB` | `0.76 ms` | `31.30 / 26.91 ms` | `8/8` / `8/8` |
| AMD Radeon RX 9070 XT `gfx1201` (ROCm `7.2.53211`, PyTorch `2.14.1+rocm7.2`) | `610K × 1L` | `380,790.2` | `0.835 MiB` (`803.0×`) | `0 B` | `381.44 MiB` | `1.88 ms` | `1,609.48 / 313.74 ms` | `8/8` / `8/8` |
| AMD Radeon RX 9070 XT `gfx1201` (ROCm `7.2.53211`, PyTorch `2.14.1+rocm7.2`) | `610K × 60L` | `8,671.1` | `50.297 MiB` (`799.5×`) | `0 B` | `22,886.24 MiB` | `132.72 ms` | `9,851.79 / 7,337.69 ms` | `480/480` / `480/480` |
| NVIDIA Tesla T4 (Kaggle CUDA 13.0, cloud disk) | `610K × 1L` | `117,684.6` | `0.842 MiB` (`795.7×`) | `0 B` | `381.44 MiB` | `3.14 ms` | `936.02 / 502.62 ms` | `8/8` / `8/8` |
| NVIDIA Tesla T4 (Kaggle CUDA 13.0, sustained) | `128K × 32L` | n/a *(skip-prefill)* | `26.784 MiB` (`172.0×`) | `0 B` | `2,614.43 MiB` | `121.95 ms` | `3,009.45 / 2,938.85 ms` | `256/256` / `256/256` |
| NVIDIA RTX 5070 12 GB (Windows 11, PyTorch `2.11.0+cu128`) | `610K × 60L` | `2,415.1` | `50.228 MiB` (`800.6×`) | `0 B` | `22,886.24 MiB` | `117.89 ms` | `14,021.40 / 6,853.23 ms` | `480/480` / `480/480` |

- Sustained decode staggering on Tesla T4 (`128K × 32L`, 128 steps, `ri=16`): Staggering drops lookup `p99` `10.48×` (`3,089.06 -> 294.63 ms` staggered async; `267.94 ms` staggered sync) with `100.0%` (`1,920` checks) steady-state needle recall (full Kaggle + Colab trial notes in [`reports/cuda_t4_trial_20261227.md`](reports/cuda_t4_trial_20261227.md); Windows 11 notes in [`WINDOWS.md`](WINDOWS.md)).
- Why `v0.4.0+` added `.mla.sbox`: Across AMD ROCm, Linux CUDA, and Windows 11 CUDA, active GPU KV compression (`~800×` at `610K`) and synthetic needle/span recall (`100%`) reproduced identically (`cos = 0.99997`), while query time was CPU-bound scanning flat `.mla.box` files (also observed independently on NVIDIA DGX Spark GB10 `sm_121` in Issue `#11`). On `v0.4.0+`, run with Level-2 Super-Boxes enabled: `python scripts/bench_cuda_mla.py --device cuda --tokens 610000 --layers 60 --sbox-size 8 --box-index-mode disk`.

---

### 5. Single-group real-tensor offload simulation (`FlexGen` vs `ShadowKV` vs `HorizonKV DC-Box`)

Receipt: [`reports/phase9_groundbreaking_receipt.json`](reports/phase9_groundbreaking_receipt.json) (v0.2.1 post-fix, equal `256`-group linear extrapolation and equal `256` tokens/head budget).
- **Methodology caveat:** Measures **1 KV group** (`Meta-Llama-3.1-8B-Instruct` Layer 15, Group 0, `65,536` tokens, 64 queries across 4 GQA heads) and linearly extrapolates bytes ×256 to a 32-layer model. Layers `0..14` ran with a 1,024-token prefix window, queries ran through layers `0..14` with `cache=None` shifted to `offset=65536`, and the ShadowKV baseline is a simplified rank-32 full-scan SVD fit on `[:4096]` rather than ShadowKV's full runtime.
- **Sound `int8` block upper bound:** Across `262,144` real `(query, B=16 block)` pairs, outward-rounded `fp16` scales + `int8` bounds (`[floor(min), ceil(max)]`, extending Quest ICML 2024 / ArkVale NeurIPS 2024) recorded `0 / 262,144` violations against `int8`-quantized keys. Note that default fixed-budget `top_k` block selection is **approximate** (`85.99%` top-32 exact recall = `14.01%` miss rate); optional exact branch-and-bound over `int8` keys is available via `certified=True` in `GroupL4Archive`.

| Offload method (`64K`, single-group L15 G0 sim ×256) | GPU KV | Host RAM | NVMe disk | Bytes read / query | I/O ratio | Top-32 recall | Softmax mass | Output cosine |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| FlexGen-style full offload | `0.0 MiB` | `8,192.0 MiB` | `0 MiB` | `8,192.0 MiB` | `1.0×` | `100.0%` | `100.0%` | `1.0000` |
| ShadowKV-style post-RoPE SVD-32 | `56.6 MiB` | `3,072.0 MiB` | `0 MiB` | `1,024.0 MiB` | `8.0×` | `28.56%` | `23.78%` | `0.8000` |
| ShadowKV-style pre-RoPE SVD-32 | `56.6 MiB` | `3,072.0 MiB` | `0 MiB` | `1,024.0 MiB` | `8.0×` | **`94.09%`** | **`36.06%`** | **`0.8939`** |
| **HorizonKV `DC-Box` NVMe `L4`** | `56.6 MiB` | **`0.0 MiB`** (`1.03 MiB` staging) | `4,484.0 MiB` | **`578.5 MiB`** (`4.11 ms/group`) | **`14.2×`** (`1.8×` vs ShadowKV) | `85.99%` (`92.9%` pruned) | `34.33%` | `0.8556` |

Pre-RoPE SVD-32 ShadowKV beats `DC-Box` on all three attention-quality metrics (`94.09%` vs `85.99%` recall, `36.06%` vs `34.33%` mass, `0.8939` vs `0.8556` cosine) while spending `3,072 MiB` Host RAM and `1.8×` more query I/O. `DC-Box` requires no pre-RoPE SVD fit, works post-RoPE and on MLA latents, and uses `0 B` persistent cold Host RAM at the cost of `4,484 MiB` NVMe disk.

---

### 6. Pure `48/48` full-attention Sparse MoE: `Qwen3-30B-A3B-Instruct-2507` (legacy pre-v0.2.1 receipts)

Receipts: [`reports/phase8_qwen3_30b_moe_receipt.json`](reports/phase8_qwen3_30b_moe_receipt.json) and [`reports/phase9_groundbreaking_receipt.json`](reports/phase9_groundbreaking_receipt.json). Uses precomputed per-group tomography ([`reports/head_profiles_qwen3_30b_moe.json`](reports/head_profiles_qwen3_30b_moe.json)). Both GPU-only (`use_l4=False`) and Layerwise Flash NVMe `L4` (`use_l4=True`) regimes are shown side-by-side:

| Mode (`Qwen3-30B-A3B-2507-4bit`, `48L/4KV`) | Context / Sessions | Peak GPU RAM | Pre-probe GPU KV | Prefill (`tok/s`) | Decode GPU-only (`use_l4=False`) | Decode `L4` 15-tok burst *(0 refreshes)* | Live `L4` recall |
|---|---|---:|---:|---:|---:|---:|---:|
| Teacher full-KV | `64K, B=1` | `23,653.2 MiB` | `6,150.0 MiB` | `1,193.3` | `41.9` | `41.9` *(full KV)* | n/a |
| HorizonKV | `64K, B=1` | `16,942.7 MiB` (`18.01 GiB` L4) | `42.38 MiB` | `1,822.3` GPU / `1,009.5` L4 | `62.0` | `27.8` | `9/10` (`N=50`) |
| Teacher full-KV | `128K, B=1` | `29,747.6 MiB` | `12,294.0 MiB` | `603.9` | `22.2` | `22.2` *(full KV)* | n/a |
| HorizonKV | `128K, B=1` | `16,943.0 MiB` (`18.71 GiB` L4) | `42.38 MiB` | `1,630.6` GPU / `638.8` L4 | `56.6` | `27.9` | `10/10 (100%)` |
| Teacher full-KV | `256K, B=1` | `42,036.1 MiB` (`41.05 GiB`) | `24,582.0 MiB` | `260.8` | `11.5` | `11.5` *(full KV)* | n/a |
| **HorizonKV** | **`256K, B=1`** | **`18.91 GiB` L4** (`16.55 GiB` GPU-only) | `42.38 MiB` | `1,597.6` GPU / **`298.4` L4** | `58.6` | **`24.1`** | **`8/8 (100%)`** |
| Teacher full-KV | `128K, B=4` | `66,629.6 MiB` (`65.07 GiB`) | `49,176.0 MiB` | `544.2` | `21.2` | `21.2` *(full KV)* | n/a |
| HorizonKV (`use_l4=False`) | `128K, B=4` | `17,451.3 MiB` (`17.04 GiB`) | `169.52 MiB` | `1,581.5` | `57.4` | n/a | n/a |

Caveats on Qwen3-30B-A3B:
- **Strict prose perplexity degrades in GPU-only mode (`use_l4=False`):** `prose_strict_chunk1` records **`+7.02%` ΔPPL** at `2,304` tokens (`6.921 -> 7.407`) and **`+6.41%` ΔPPL** at `8,192` tokens (`5.880 -> 6.257`).
- Streaming prefill with `L4` scored `0/8` at `256K` due to 48-layer eviction drift; `8/8 (100.0%)` required Layerwise Flash NVMe `L4` prefill (`298.4 tok/s`, `18.91 GiB` peak GPU, `6.56 GiB` NVMe, `0.000 MiB` Host RAM). The `27.8 / 27.9 / 24.1 tok/s` numbers ran 15-token probes with `refresh_interval=32` (zero mid-decode NVMe refreshes), and `42.38 MiB` was measured pre-probe (omitting `_l4_cache`).

---

### 7. Dense GQA (`Llama-3.1-8B` and `Qwen2.5-7B`, legacy Phase-7/8 receipts)

These legacy receipts used precomputed tomography (`reports/head_profiles_llama31_8b.json`) and a learned admission-gate checkpoint. Zero-calibration `horizonkv.attach()` + `horizonkv.prefill()` on `Qwen2.5-7B-Instruct-1M-4bit` (`32K`, `8/8` recall, `0` dropped tokens) and `Qwen3.5-2B-4bit` (`16K`) are verified in Sections 1d and 2d.

#### Peak GPU RAM and Metal FlashDecode (`use_l4=False`, cloned multi-session prefill)

Receipts: [`reports/phase7_llama31_8b_receipt.json`](reports/phase7_llama31_8b_receipt.json), [`reports/phase7_qwen7b_receipt.json`](reports/phase7_qwen7b_receipt.json). Iso-weight (`bf16` vs `bf16`) and composed (`int4` weights + HKV KV vs `bf16` Teacher) rows are separated explicitly:

| Model and mode | Comparison type | Context / Sessions | Peak GPU RAM | GPU KV | Prefill (`tok/s`) | Decode (`tok/s`) |
|---|---|---|---:|---:|---:|---:|
| `Llama-3.1-8B` Teacher (`bf16`) | Baseline | `128K, B=1` | `32,846.0 MiB` | `16,388.0 MiB` | `506.6` | `11.4` |
| `Llama-3.1-8B` `HKV bf16` | **Iso-weight (`bf16`)** | `128K, B=1` | **`15,812.9 MiB`** (`2.08×`) | `56.61 MiB` | `1,280.0` (`2.53×`) | `26.4` (`2.32×`) |
| `Llama-3.1-8B` `HKV int4` | Composed (`int4` wts + HKV) | `128K, B=1` | `5,288.6 MiB` (`6.21×`) | `56.61 MiB` | `1,124.3` | `51.4` |
| `Llama-3.1-8B` Teacher (`bf16`) | Baseline | `128K, B=3` | `64,994.0 MiB` | `49,155.0 MiB` | `488.4` | `14.1` |
| `Llama-3.1-8B` `HKV int4` | Composed (`int4` wts + HKV) | `128K, B=3` | `5,288.0 MiB` (`12.29×`) | `169.84 MiB` | `1,131.3` | `44.4` |
| `Qwen2.5-7B` Teacher (`bf16`) | Baseline | `128K, B=5` | `50,977.6 MiB` | `35,842.2 MiB` | `517.8` | `2.9` |
| `Qwen2.5-7B` `HKV int4` | Composed (`int4` wts + HKV) | `128K, B=5` | `4,915.3 MiB` (`10.37×`) | `141.15 MiB` | `1,567.8` | `55.9` |

#### Anti-saturation stress test: `500` random facts at `64K` (`Meta-Llama-3.1-8B-Instruct`)

Receipts: [`reports/phase7_anti_saturation_receipt.json`](reports/phase7_anti_saturation_receipt.json) and [`reports/phase8_nvme_l4_500_receipt.json`](reports/phase8_nvme_l4_500_receipt.json). Query latency across the 20 probes is reported alongside prefill throughput:

| Method (`T=65,536`, 20 probed depths) | GPU KV | `L4` Host RAM | `L4` NVMe | Prefill (`N=500`) | 20-probe query time (`N=500`) | `N=50` | `N=200` | `N=500` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Teacher full-KV (`bf16`) | `8,192.0 MiB` | `0 MiB` | `0 MiB` | `1,024.6 tok/s` | **`19.37 s`** (`0.97 s/q`) | `100.0%` | `100.0%` | `95.0%` (`19/20`) |
| **`HKV+L4-NVMe`** (`F_NOCACHE`, `B=16`) | `56.6 MiB` | **`0.000 MiB`** | `2,231.1 MiB` | `1,226.1 tok/s` (`1.20×`) | **`139.84 s`** (`6.99 s/q`, `7.2×` slower) | n/a | n/a | **`95.0%` (`19/20`)** |
| **`HKV+L4-RAM`** (50% groups) | `56.6 MiB` | `2,101.7 MiB` | `0 MiB` | `1,031.0 tok/s` (`1.01×`) | `27.98 s` (`1.40 s/q`) | `95.0%` | `90.0%` | **`95.0%` (`19/20`)** |
| `HKV bf16` (GPU-only, no `L4`) | `56.6 MiB` | `0 MiB` | `0 MiB` | `1,476..1,708 tok/s` | `14.5..15.2 s` | `0.0%` | `5.0%` | `0.0%` |
| `H2O-int8` / `Stream-PyramidKV-int8` | `56.3 MiB` | `0 MiB` | `0 MiB` | `1,638..1,813 tok/s` | `13.9..14.1 s` | `0.0%` | `0.0%` | `0.0%` |

*(The NVMe `N=500` run preceded v0.2.1's QD=16 parallel `l4_archive.py` reader and recorded a `+2.88 GiB` RSS jump across the 20 probes: `16.18 -> 19.06 GiB`.)*

#### `THUDM/LongBench` (`Meta-Llama-3.1-8B-Instruct`, 6 tasks, `n=20`/task, Host RAM `L4`)

Ran in **Host RAM `L4` mode** (`282 MiB` mean, not NVMe) with learned admission gate + tomography (`reports/phase7_llama31_8b_receipt.json`). All streaming methods are matched at `~56 MiB` GPU KV:

| Method | GPU KV | `L4` Host (mean) | HotpotQA | 2WikiMQA | Qasper | MultiFieldQA | PassageRetr | RepoBench-P | 5-Task Avg (ex-2Wiki) | 6-Task Avg |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Teacher full-KV (`bf16`) | `O(T)` | `0 MiB` | `54.50` | `42.33` | `38.49` | `59.53` | `100.00` | `39.67` | `58.44%` | `55.75%` |
| `HKV+L4 bf16` | `56.6 MiB` | `282 MiB` | `52.83` | `59.83` | `37.88` | `57.19` | `100.00` | `40.98` | `57.78%` (`98.9%`) | `58.12%` |
| `HKV+L4 int4` | `56.6 MiB` | `282 MiB` | `43.33` | `48.17` | `34.16` | `50.55` | `100.00` | `46.59` | `54.93%` | `53.80%` |
| `HKV bf16` (GPU-only) | `56.6 MiB` | `0 MiB` | `48.72` | `36.54` | `31.59` | `38.91` | `35.00` | `42.78` | `39.40%` | `38.92%` |
| `H2O-int8` (`K=706`) | `56.4 MiB` | `0 MiB` | `40.33` | `39.17` | `33.62` | `38.49` | `10.00` | `41.99` | `32.89%` | `33.93%` |
| `Stream-SnapKV-int8` | `56.4 MiB` | `0 MiB` | `28.68` | `28.38` | `23.73` | `44.68` | `10.00` | `32.19` | `27.86%` | `27.94%` |
| `Stream-PyramidKV-int8` | `56.4 MiB` | `0 MiB` | `33.68` | `25.33` | `23.63` | `34.51` | `5.00` | `35.74` | `26.51%` | `26.32%` |
| `StreamingLLM` (`W=432`) | `56.0 MiB` | `0 MiB` | `13.14` | `11.56` | `12.48` | `22.34` | `0.00` | `46.75` | `18.94%` | `17.71%` |

#### Custom RULER-style subset, strict `chunk=1` prose `%ΔNLL`, and Llama 1M stress run

- Custom synthetic RULER-style subset (`Llama-3.1-8B`, `16K / 32K / 64K / 128K`, `14 / 14 / 9 / 6` cases; Teacher `4` cases at `128K`, Host RAM `L4`): Teacher `91.7 / 94.5 / 100.0 / 100.0%` vs `HKV+L4 bf16` `91.7 / 91.7 / 100.0 / 100.0%` and `HKV+L4 int4` `100.0 / 91.7 / 100.0 / 100.0%` vs `Stream-PyramidKV-int8` `0.0%` at all 4 lengths (`H2O-int8` scored `0.0%` at `16K / 32K` and was skipped at `64K / 128K`). Note: this is a small custom subset (`palimpsest/mlx_x0/ruler.py`), not the official NVIDIA RULER suite.
- **Llama-3.1-8B strict `chunk=1` prose `%ΔNLL` and KL (`2.3K / 8K / 32K`, GPU-only `56.6 MiB`, `reports/phase7_llama31_8b_receipt.json`):** Note that this script computed `%ΔNLL` (`100 * (hkv_nll / teacher_nll - 1)`), not `exp(NLL)` `ΔPPL`.
  - `HKV bf16`: `+0.17%` (`KL 0.0185`) / `+3.55%` (`KL 0.0685`) / `+4.29%` (`KL 0.0882`)
  - `HKV int4`: `+3.03%` / `+7.18%` / `+8.07%` (`KL 0.1539`)
  - `Stream-PyramidKV-int8` (32K): **`+2.27%` (`KL 0.0771`)**, beating `HKV bf16` on 32K GPU-only prose
  - `H2O-int8`: `+2.65%` (`KL 0.0595`) / `+8.51%` (`KL 0.1717`) / `+7.44%` (`KL 0.1679`)
- **Llama-3.1-8B `1,048,576`-token GPU-memory scaling stress test ([`reports/phase7_1m_proof_receipt.json`](reports/phase7_1m_proof_receipt.json)):** Ran in **Host RAM `L4` mode** (`16.48 GiB` Host RAM, not NVMe) with `int4` weights, holding `5.49 GiB` peak GPU (`56.61 MiB` GPU KV, `1,068.2 tok/s` prefill, `48.2 tok/s` decode) and **`0/8` (`0.0%`) recall** because frozen Llama-3.1-8B RoPE breaks past `128K`.

---

## Architecture

1. Shared pure-Zig native engine ([`horizonkv/_native/hkv_native.zig`](horizonkv/_native/hkv_native.zig), [`horizonkv/native.py`](horizonkv/native.py)) compiles on demand via `zig build-lib -dynamic -OReleaseFast` with zero external libraries. It implements multi-threaded `std.crypto.aead.aes_gcm.Aes256Gcm` batch AEAD (`secureZero` on auth failure), 16-thread `4 KiB`-striped POSIX `pread()`, and portable `@Vector(4, f32)` SIMD Higham-certified MLA `.mla.box`/`.mla.sbox` and Qwen4 `.sbox` scoring directly over raw packed bytes.
2. Page-cache-bypassed NVMe `L4` with Dual-Channel Box-Midpoint pruning (`DC-Box`, [`palimpsest/mlx_x0/l4_archive.py`](palimpsest/mlx_x0/l4_archive.py), [`horizonkv/mla.py`](horizonkv/mla.py), [`horizonkv/torch_mla.py`](horizonkv/torch_mla.py)) spills quantized `int8` K/V (or MLA `(c_KV, k_pe)`) in `B=16` packed blocks to NVMe via `F_NOCACHE` (macOS), page-aligned `fdatasync` + `POSIX_FADV_DONTNEED` (Linux; plus optional standalone `O_DIRECT` in [`horizonkv/direct_io.py`](horizonkv/direct_io.py)), or `O_BINARY` + handle-isolated Windows I/O, with optional `4 KiB` disk sector alignment (`sector_align=True`) and `0 B` persistent cold Host RAM on chronological streams (`8 B/tok` `O(T)` position index on unordered GQA eviction). It extends **Quest (Tang et al., ICML 2024)**'s coordinate-wise `[min, max]` page upper bound and **ArkVale (Chen et al., NeurIPS 2024)**'s recallable bounding-box offloading with IEEE-754 outward-rounded `fp16` ceiling scales, Higham float32 rounding margins, zero-extra-byte Dual-Channel (`UB ∪ Midpoint`) selection, Level-2 `.mla.sbox` Super-Boxes (`sbox_size=8`) with per-head fair rank-interleaving, coalesced parallel `pread`, and `[-1..+4]` document-position span expansion.
3. Staggered double-buffered async NVMe decode prefetch (`AsyncL4Prefetcher` in [`palimpsest/mlx_x0/qwen4_hkv.py`](palimpsest/mlx_x0/qwen4_hkv.py) and [`horizonkv/torch_mla.py`](horizonkv/torch_mla.py)) forward-staggers layer refreshes (`<=1` layer per decode step), overlaps `pread` + Zig AES-256-GCM decrypt on a background thread with Metal/GPU decode, and stitches intervening hot-window tokens with zero dropped tokens (`0.002..0.003 ms` join wait).
4. Atomic generation-isolated persistence across Qwen4, MLA, GQA, and Qwen3.5 Hybrid stages replacement saves into fresh `gen_<id>/` subdirectories before atomically flipping `meta.json` / `session_meta.json`, streams cold blocks from pinned open FDs, opens persisted checkpoints `O_RDONLY` with private temp delta files, and preserves hybrid `ArraysCache` (`GatedDeltaNet` / SSM) state losslessly.
5. Optional hardware AES-256-GCM AEAD and crypto-shredding ([`horizonkv/crypto.py`](horizonkv/crypto.py), [`SECURITY.md`](SECURITY.md)) derive per-session HKDF-SHA256 subkeys, encrypt `16 KiB` `.idx` Super-Box pages and `.mla.sbox` files, sign manifests with HMAC-SHA256, and zeroize keys on `close()`.
6. Higham-certified `QBox` and `ClusteredBallBoxIndex` primitives ([`horizonkv/qbox.py`](horizonkv/qbox.py)) implement double-sided 4-GEMM Query-Box × Key-Box upper bounds, multi-token absorbed-MLA chunk selection (`select_candidate_mla_sboxes_chunk`), and clustered Euclidean-ball + coordinate-box + `2^H` subset-sum multi-head ReLU branch-and-bound (`0` Higham UB violations; opt-in because real high-effective-rank LLM keys show `<0.5%` exact pruning).
7. Layer-by-layer Flash Prefill and Fused Metal / HIP / CUDA `int8` FlashDecoding ([`palimpsest/mlx_x0/flash_decode.py`](palimpsest/mlx_x0/flash_decode.py), [`horizonkv/flash_decode_cuda.py`](horizonkv/flash_decode_cuda.py)) evaluate exact causal attention one layer at a time (`1/L` transient GPU KV peak), dispatch an 8-warp Metal kernel across heterogeneous `L0` + `L1` + `L2` + `L4` GQA decode caches on Apple Silicon, and provide a portable Split-K INT8 GQA FlashDecode kernel with shared-memory KV reuse for HIP/CUDA GPUs.

---

## Reproduction commands

```bash
# Run full unit, native Zig, direct I/O, FlashDecode, receipt-verifier & audit suite
pytest -q
HKV_DISABLE_NATIVE=1 pytest -q

# Verify all 22 README benchmark tables and receipt-backed bullets cell-by-cell
python -O scripts/verify_receipts.py

# 0a. v0.7.0 Four-architecture real-weights benchmark (DeepSeek-V2-Lite MLA 16K, Phi-3.5 32-Head MHA 8K, Qwen2.5-7B GQA 8K, PyTorch DeepSeek-V3)
python scripts/56_bench_v070_frontier_multimodel.py --out reports/v070_frontier_multimodel_receipt.json

# 0b. v0.6.0 Qwen2.5-7B 16K 100% unique dense-code Value Moment Residuals & Mean-Centered WHT
python scripts/55_bench_v060_certified_eps_real.py --out reports/v060_certified_eps_wht_dense_code_qwen25_7b_16k.json

# 0c. v0.5.1 Qwen4-35B 32K long-generation quality, sync vs async fidelity, SSD I/O & early-edit resume (Issue #19)
python scripts/54_eval_qwen4_long_gen_io.py --context-tokens 32768 --max-new-tokens 1024 --output reports/phase12_v051_qwen4_long_gen_io_receipt.json

# 1. v0.5.0 Zero-drift universal prefill (MLA + GQA), 3-tier Host-RAM/NVMe Pareto, and HF PyTorch + vLLM E2E
python scripts/51_bench_v050_layerwise_gqa_mla.py --mla-tokens 16384 --gqa-tokens 32768 --out reports/phase12_v050_layerwise_gqa_mla_receipt.json
python scripts/52_bench_v050_tier_pareto.py --tokens 610000 --layers 32 --device cpu --out reports/phase12_v050_tier_pareto_receipt.json
# 0a. v0.8.0 Fused Metal FlashDecode + disk-streamed .mbox + RoPE-invariant MLA Gibbs (dry-run & full live run)
python scripts/57_bench_v080_fused_flash_mbox.py --dry-run
python scripts/57_bench_v080_fused_flash_mbox.py --out reports/v080_fused_flash_mbox_receipt.json

# 0b. v0.7.0 4-architecture baseline & Theorem 2b receipt (dry-run & full live run)
python scripts/56_bench_v070_frontier_multimodel.py --dry-run
python scripts/56_bench_v070_frontier_multimodel.py --out reports/v070_frontier_multimodel_receipt.json

python scripts/53_bench_hf_torch_mla_e2e.py --device mps --layers 8 --long-len 4096 --out reports/phase12_v050_hf_torch_mla_mps_e2e_receipt.json
# On NVIDIA/AMD CUDA GPUs with pretrained weights:
# python scripts/53_bench_hf_torch_mla_e2e.py --device cuda --model deepseek-ai/DeepSeek-V2-Lite-Chat --long-len 16384 --out reports/cuda_hf_mla_e2e.json

# 1. v0.4.0 32-Layer x 610,000-token MLA SBOX-8 + Zig pread/SIMD cold resume benchmark (CPU or --device cuda)
python scripts/bench_cuda_mla.py --device cpu --tokens 610000 --layers 32 --sbox-size 8 --box-index-mode disk --cleanup

# 2. v0.4.0 Zig AES-256-GCM 131,072-token 3-repeat interleaved encryption overhead + 5-vector tamper & shred verification
python scripts/47_bench_v030_crypto_overhead.py --tokens 131072 --repeats 3 --settle-s 10 --out reports/phase11_v040_zig_crypto_receipt.json

# 0. v0.9.0 Standardized External Benchmarks (RULER 32K/64K + official THUDM/LongBench-v2)
python scripts/58_bench_ruler_longbench_v2.py --dry-run
python scripts/58_bench_ruler_longbench_v2.py --suite both --models mlx-community/Qwen4-35B-A3B-4bit-text --ruler-lengths 32768 65536 --arms stock_full_kv hkv_qwen4_l4 --out reports/v090_ruler_longbench_v2_qwen4_35b.json

# 3. v0.4.0 Real Qwen4-35B-A3B 65K ClusteredBallBoxIndex exact pruning & spectral audit
python scripts/48_bench_clustered_qbox_qwen4.py --tokens 65536 --n-queries 24 --out reports/phase11_v040_clustered_qbox_receipt.json

# 4. v0.4.0 Paired Stock vs HorizonKV 32K & 64K dense reasoning (4-hop VT, 5-key agg, cross-file code)
python scripts/49_eval_dense_quality_v040.py --lengths 32768 65536 --out reports/phase11_v040_dense_quality_receipt.json

# 5. v0.4.0 20-turn 4-session encrypted cold-swap soak + live Qwen3.5-2B-4bit 16K hybrid persistence
python scripts/50_bench_multiturn_soak_v040.py --out reports/phase11_v040_multiturn_soak_receipt.json

# 6. Linux O_DIRECT vs buffered+fadvise NVMe A/B microbenchmark
python scripts/bench_direct_io_ab.py --file-mib 64 --reads 128 --rounds 3

# 7. 1,048,576-token Qwen4-35B-A3B Async Prefetch 6-way A/B + Causality + Cold Resume & Stock 1M baseline
python scripts/46_bench_v030_breakthroughs.py --tokens 1048576 --chunk-size 1024 --n-gen 256 --settle-s 15 --out reports/phase10_v030_1m_receipt.json
python scripts/42_eval_qwen4_35b_1m.py --stock-1m --tokens 1048576 --chunk-size 1024 --out reports/phase8_qwen4_35b_stock_1m_receipt.json

# 8. Qwen4 64K multi-file repository lookup, Phase-9 KL / offload simulation & DeepSeek MLA
python scripts/45_eval_coding_agent.py --model mlx-community/Qwen4-35B-A3B-4bit-text --context-tokens 65536 --modes stock,horizonkv,streamingllm --out reports/phase9_coding_agent_qwen4_64k_receipt.json
python scripts/44_eval_groundbreaking_proofs.py --offload-h2h --qwen4-kl --qwen3-256k --out reports/phase9_groundbreaking_receipt.json
python scripts/43_eval_deepseek_mla.py --out reports/phase9_deepseek_mla_receipt.json
```

---

## Prior art and citations

HorizonKV is an open-source systems integration building on and intersecting with a broad body of prior KV eviction, moment/residual compensation, rotational quantization, sparse retrieval, tiered NVMe/RAM offloading, and KV-security work:
- **Bounding-box, vector, and periodic sparse KV retrieval:** Quest (Tang et al., ICML 2024) for coordinate-wise `[min, max]` page upper bounds; ArkVale (Chen et al., NeurIPS 2024) for bounding-box recallable KV offloading; InfLLM (Xiao et al., NeurIPS 2024) for block-level offloaded context memory; RetrievalAttention (Liu et al., NeurIPS 2024, arXiv:2409.10516) for attention-aware CPU vector-index retrieval; MagicPIG (Chen et al., ICLR 2025, arXiv:2410.16179) for LSH-sampled CPU-offloaded sparse attention; TidalDecode (Yang et al., ICLR 2025, arXiv:2410.05076) for position-persistent periodic token selection; DuoAttention (Xiao et al., ICLR 2025) for retrieval-vs-streaming head specialization; RocketKV (Behnam et al., ICML 2025) for two-stage KV compression; and BrowSA (arXiv:2612.47797) for length-calibrated variable-chunk scoring and KV page packing inspiring `horizonkv.qbox` BrowSA helpers.
- Pruned-tail moment residuals, softmax compensation, and log-mass KV merging: MomentKV (Li et al., Jun 2026, arXiv:2606.01563) for compact moment statistics (count, key/value means, cross-covariance) correcting evicted-token directional error; KeepKV (Tian et al., Apr 2025, arXiv:2504.09936) for merge-count ("electoral vote") softmax mass preservation; CaM (Zhang et al., ICML 2024) for cache merging; LESS (Dong et al., ICML 2024) for constant-size low-rank residual accumulation over evicted tokens; and Delta-Softmax Attention (Guo et al., arXiv:2612.20844, 2026).
- **Rotational (Hadamard), non-uniform, and unbiased inner-product KV quantization:** KIVI (Liu et al., ICML 2024), KVQuant (Hooper et al., NeurIPS 2024, arXiv:2401.18079), QuaRot (Ashkboos et al., NeurIPS 2024, arXiv:2404.00456), QJL (Zandieh et al., 2024, arXiv:2406.03482), PolarQuant (Han et al., 2025, arXiv:2502.02617; Wu et al., 2025, arXiv:2502.00527), and TurboQuant (Zandieh et al., ICLR 2026, arXiv:2504.19874).
- **Fixed-VRAM working set and host/NVMe/SSD KV offloading:** FlexGen (Sheng et al., ICML 2023), InfiniGen (Lee et al., OSDI 2024), CachedAttention (Gao et al., USENIX ATC 2024), Mooncake (Qin et al., FAST 2025, arXiv:2407.00079), ShadowKV (Sun et al., ICML 2025), KVSwap (Zhang et al., Nov 2025, arXiv:2511.11907) for disk-aware on-device unified-memory KV offloading, Tutti (Qiu et al., May 2026, arXiv:2605.03375) for GPU-centric SSD-backed KV serving, OasisKV (Xiao et al., Microsoft Research / Imperial / KAIST / Edinburgh, arXiv:2608.08097, Aug 2026), QCC-Transformer (Jiahao Zhang / Marchematics, Sep to Dec 2026, *"QCC-Transformer: bounded KV caching for long-context inference"*, [alphaXiv:2612.qcc](https://www.alphaxiv.org/abs/2612.qcc), [github.com/Marchematics/qcc-transformer](https://github.com/Marchematics/qcc-transformer); prior training-free bounded-GPU KV system with quantized paged Triton attention, reusable host document archives, lexical anchors, 8-token output-adaptive retention, and mid-generation reference lookup with RoPE-remapped prefix replay, distinct from HorizonKV's query-aware NVMe/RAM tiering, Zero-Drop Value Moment Residuals, mean-centered WHT/QJL codecs, Zig AEAD/radix storage, and Theorem 2b certificates), BasinKV (Zellige AI, Nov 2026), and ZipBack (*"ZipBack: Agentic LLM Serving with Lossless KV Compression and Write-Back"*, Dec 2026, arXiv:2612.34404; write-back lossless BF16 LUT-12 host tiering inspiring `horizonkv.zipback`).
- **Persistent NVMe prefix caching, kernels, and serving connectors:** LMCache (`LMCache/LMCache`, Cheng et al.), vLLM PagedAttention and `KVConnectorBase_V1` (Kwon et al., SOSP 2023), Flash-Decoding (Dao et al., 2023), WaveFit (Lai & Hsu, Dec 2026, *"WaveFit: Wave-Aware Split Selection for INT4 KV-Cache Decode Attention"*, arXiv:2612.48034; wave-aware Split-K scheduling inspiring `select_wavefit_split_k` and `select_wavefit_batch_splits`), SGLang RadixAttention (Zheng et al., NeurIPS 2024), and oMLX (two-tier Apple Silicon MLX hot/cold NVMe prefix cache).
- **KV-cache privacy and security:** *I Know What You Asked* / PROMPTPEEK (Wu et al., NDSS 2025) on multi-tenant prefix-cache leakage, and *Shadow in the Cache* / KV-Cloak (Luo et al., NDSS 2026) on KV-cache inversion/collision attacks and mitigation.
- **Fixed-budget eviction, sinks, and backbones:** StreamingLLM (Xiao et al., ICLR 2024), H2O (Zhang et al., NeurIPS 2023), SnapKV (Li et al., NeurIPS 2024), PyramidKV (Cai et al., 2024), Apple MLX / `mlx-lm`, DeepSeek-V2/V3 absorbed MLA, Qwen3.5 `GatedDeltaNet`, and Qwen4 `QSAIndexer`.

*Origin note: HorizonKV is a clean MIT export extracted from our private `PALIMPSEST-LM` R&D workspace (started July 2026); public git history begins at `v0.1.0`.*

---

## Contributors

Thanks to everyone who contributed code, bug reports, RFCs, and independent hardware receipts to HorizonKV:

- **`@lnsy2008`**: Windows 11 porting (`O_BINARY`, `msvcrt` locking, write-handle reuse, `WINDOWS.md`, `CONTRIBUTING.md`), Blackwell RTX 5070 verification receipts, and format-version / FlashDecode test guards (`#22`, `#23`, `#25`, `#29`, `#36`, `#38`, `#39`, `#40`, `#41`, `#42`, `#44`).
- **`@discochuck`**: dual-path INT4/INT8 MLA latent packing (`horizonkv/quantmla.py`), portable HIP/CUDA Split-K FlashDecode kernels (`head_dim in {64, 128, 256}` + WaveFit auto `split_k`), zero-MLX `Qwen4HandoffWriter`, `ZipBackHostTier` LUT-12 lossless host tier, BrowSA calibrated QBox packing, PyTorch CUDA/ROCm RULER/LongBench v2 backend, Linux `O_DIRECT` wrapper + `DirectIOScheduler` / span coalescing, lock-free concurrent `RadixColdStore` (`put_chain` / dedup), async pinned CUDA pipelines (`vllm_connector`, `torch_mla`), 512-bit SIMD / `Q_TILE=4` / persistent `ScorePool` in `hkv_native.zig`, and ROCm 7.2 / RX 9070 XT receipts (`#4`, `#5`, `#6`, `#7`, `#12`, `#13`, `#14`, `#32`, `#50`, `#51`, `#52`, `#53`, `#54`, `#55`, `#56`, `#57`, `#58`, `#59`, `#61`).
- **`@tripleWhammy`**: `RadixColdStore` async write error propagation in `wait_writes()` and parent-key pinning against `evict_lru()` during queued writes (`#62`).
- **`@WeeZHnMin`**: 6 GB RTX 3060 Laptop 610K × 32L CUDA verification and external USB SSD cold-tier storage hardware guidance (`#60`).
- **`@jschmied`**: opt-in certified exact Qwen4 `QSAIndexer` decode selection (`exact_select=True`) and TensorFold radix cold-tier / Qwen4 handoff RFCs (`#24`, `#26`, `#27`, `#28`).
- **`@MatheMatrix`**: zero-read-amplification Qwen4 layerwise L4 prefill, vLLM v1 chunked-prefill fixes, and thread-local `O_DIRECT` mmap buffer reuse (`#45`, `#46`, `#47`).
- **`@matias-casal`**: OpenBLAS-independent exact-selection verification and tiled temporary-memory bounds for Qwen4 exact index scoring (`#48`, `#49`).
- **`@pato6013`**: AMD Strix Halo (`gfx1151` iGPU) ROCm hardware validation for HIP FlashDecode (`D=64/128/256`) and HF MLA E2E plus `rocm-sdk` pip-wheel build diagnostics (`#27`, `#51`, `#52`).
- **`@h2ocloud`**: robust aarch64 NVPL LAPACK `svdvals` handling in `HeadRankAnalyzer` (`#33`).
- **`@Jakevin`**: Qwen4 `refresh_phase`/`flush_phase` persistence across session reload and `.state` exposure (`#35`).
- **`@jsarv32`**: cell-by-cell README receipt verification, GQA dropped-entry telemetry, RAM-mode `deepcopy` fix, and NVIDIA GB10 (DGX Spark) 610K × 60L CUDA receipt (`#8`, `#9`, `#10`, `#11`).
- **`@konspace-ops`**: `sitehook` L4 key validation and CUDA T4 receipts (`#16`).
- **`@anitguru`**: RTX 5090 610K × 60L CUDA and pretrained DeepSeek-V2-Lite verification receipt plus `transformers >= 5` / `bf16` fixes (`#31`).
- **`@enilsen16`**: GQA L4 multi-fact decode-cache regression report (`#30`).
- **`@pgg3`**: Delta-Softmax page erasure + HorizonKV NVMe L4 interoperability design (`#20`).
- **`@flufy3d`**: Qwen4-35B long-generation quality and async refresh verification report (`#19`).
- **`@1337hero`**: GQA default L4 coverage (`l4_frac`) and receipt-verifier coverage reports (`#2`, `#3`).
- **`@feitelogram`**: Qwen4 between-step decode working-set KV telemetry report (`#1`).

---

## Scope and tradeoffs

- **Storage and compute complexity:** Active GPU KV (`~9.6–57 MiB`) stays `O(1)` in context length, while cold `int8` blocks grow `O(T)` on NVMe (`1.07 GiB` at `64K` MLA; `2.18 GiB` at `64K` Llama-3.1-8B; `6.56 GiB` at `256K` Qwen3-30B; `10.71 GiB` at `1M` Qwen4-35B) and refresh index scans grow `O(T/B)` (reduced `5.59×` on 32L × 610K MLA via Level-2 `.mla.sbox`, or `14.39×` with RAM-resident `.mla.sbox`). On systems with spare Host RAM, `tier_policy="ram_first"` or `tier_policy="auto"` with `host_ram_budget_mib` keeps full cold sessions or `.mla.sbox` indexes in Host RAM (`282.1 ms` across 32L × 610K with `0 B` SSD I/O and exact allocated capacity `12,373.95 MiB <= 16,384 MiB`) and spills automatically to NVMe only past the configured RAM budget; strict `tier_policy="nvme"` keeps `0 B` permanent Host RAM for unified-memory Apple Silicon machines and multi-session servers exceeding RAM capacity.
- **Latency tradeoffs:** Zero-drift universal `horizonkv.prefill(..., mode="layerwise")` reaches `2,301.7 tok/s` on `Qwen2.5-7B-Instruct-1M-4bit` (`32K`, `114.5×` faster than streaming `20.1 tok/s`, `1.09×` faster than Stock `2,105.1 tok/s`) and `1,579.1 tok/s` on `DeepSeek-Coder-V2-Lite-4bit` (`16K`, `30.1×` faster than streaming `52.4 tok/s`). Exact un-capped causal prefill on Qwen4 at 1M ran at `436.4 tok/s` (`78.7%` of Stock `554.3 tok/s`, up `1.58×` from `v0.2.1`'s `276.1 tok/s`; `880.9 tok/s` at 64K vs Stock `2,254.9 tok/s`). At 1M decode, staggered async prefetch sustains `82.98 tok/s` (`p99 = 15.60 ms`) at `ri=32` and `80.27 tok/s` (`p99 = 15.71 ms`) at `ri=16`, while matched every-step synchronous refresh (`ri=1`) runs at `12.7 tok/s` (`p99 = 112.0 ms`). Enabling AES-256-GCM AEAD with the v0.4.0 Zig core adds `+12.20% ± 1.02%` prefill wall-time overhead at 131K (down from `+24.01%` in Python) with `+0.01 ms` median decode delta (`p50 = 13.03` vs `13.02 ms`). Layerwise MLA recall at 64K ran at `486.7 tok/s` (`0.64×` of Stock). On Llama-3.1-8B `N=500`, 20 NVMe queries took `139.84 s` vs `19.37 s` for Teacher.
- **Working-set cap and approximation:** Each decode step attends to a bounded active window (`~512–2,048` paged + hot tokens), quantized to `int8` in cold storage. Single-step dense synthesis across tens of thousands of simultaneous symbols benefits from multi-step generation. On standard GQA models, `l4_frac=0.50` archives half of `(layer, KV group)` pairs by default (`l4_frac=1.0` archives all pairs and eliminates unarchived drops).
- **Backbone limits and unbenchmarked backends:** HorizonKV preserves exact RoPE positions (including partial RoPE on Qwen3.5); recall beyond a backbone's trained horizon reflects the frozen weights. All MLX and Apple Silicon `mps` receipts were measured on an Apple M5 Max (128 GiB). Single-GPU CUDA/ROCm/Windows synthetic MLA lookup receipts are included in Section 4b and end-to-end HF `DeepseekV3ForCausalLM` + `vLLM` connector receipts (synthetic weights on `mps`) are included in Sections 1a and 1f; pretrained multi-billion CUDA LLM runs and live multi-GPU vLLM cluster benchmarks remain external-hardware work (community RTX 5090 / RTX 5070 validation tracked in Issues `#31` and `#42`). In `v0.8.0`, `value_residual=True` runs through Fused Metal FlashDecode (`palimpsest_flash_decode_int8_v4`) with disk-streamed `.mbox` NVMe moment boxes (`0.42–2.90 MiB` Host RAM) on GQA/MHA and RoPE-invariant content-only Gibbs calibration (`0.00 MiB` Host RAM, `21.2×` KL cut at `ri=16`) on absorbed MLA; pure-RoPE dense MHA (`Phi-3.5`) sees its `2.96×` residual KL gain at `ri=1` while showing rotary centroid drift at `ri=16` (see [`TECHNICAL_REPORT.md`](TECHNICAL_REPORT.md)).
- **Cold-tier storage hardware:** Prefer internal NVMe drives for sustained cold-tier writes (`nvme_dir` / `--session-dir`). Avoid running heavy multi-gigabyte cold-tier benchmarks on an external USB/UAS SSD that also hosts your OS root filesystem (thermal/power drops on USB bridges can take the drive offline; see Issue `#60`), and avoid FUSE-mounted NTFS partitions for `O_DIRECT`. When `--session-dir` is omitted, `scripts/bench_cuda_mla.py` writes to the OS temp directory and prints the resolved path and free space at startup.
