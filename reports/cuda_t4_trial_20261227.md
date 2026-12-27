# CUDA T4 trial (Kaggle + Colab), 2026-12-27

Commit `c4f6dca` (v0.3.0). The README notes the PyTorch/CUDA MLA backend
has no in-repo CUDA wall-clock receipt yet; this fills that gap on the
most common free-tier card, and reports where it is slow, not just where
it compresses.

Methodology note (same as the bench itself): synthetic absorbed-MLA
lookup microbenchmark — isotropic N(0,1) background latents, 1.4x RMSNorm
needles, zero Transformer layer compute. Not a real-model long-context
run. Cold store is cloud disk, not local NVMe.

## Environments

| | Kaggle | Colab |
|---|---|---|
| GPU | Tesla T4 x2 (1 used), 14.56 GiB | Tesla T4, 14.56 GiB |
| CPU / RAM | 4 vCPU / 31.3 GiB | 2 vCPU / 12.7 GiB |
| torch | 2.11.0+cu130 | 2.14.1+cu130 |
| transformers | 5.20.2 | 5.24.1 |
| Python | 3.13.16 | 3.13.18 |

## 610,000 tokens x 1 layer (same shape as the CPU receipt)

| | Kaggle T4 | Colab T4 | in-repo CPU receipt |
|---|---|---|---|
| Resident GPU KV | 0.842 MiB | 0.842 MiB | 0.837 MiB |
| Dense fp16 | 670.17 MiB (795.7x) | 670.17 MiB (795.7x) | 670.17 MiB (800.9x) |
| Cold disk | 381.44 MiB | 381.44 MiB | 381.44 MiB |
| Host RAM | 0 | 0 | 0 |
| Needles / cross-block | 8/8, 8/8 | 8/8, 8/8 | 8/8, 8/8 |
| Prune ratio | 99.832% | 99.832% | 99.832% |
| Cold TTFT | 939.2 ms | 949.4 ms | 32.1 ms |
| Mean query | 502.6 ms | 645.6 ms | 26.9 ms |
| Prefill | — | 113,886 tok/s | 239,850 tok/s |

Compression and retrieval reproduce exactly. Query latency does not:
the CUDA path is ~19-24x slower per query than the CPU receipt on these
2-4 vCPU boxes, i.e. the box-index scan is CPU-bound and the GPU is
mostly waiting. Worth knowing before quoting the CPU TTFT for CUDA.

## 131,072 tokens x 32 layers

| | Kaggle T4 | Colab T4 |
|---|---|---|
| Resident GPU KV | 26.78 MiB vs 4,608 MiB dense (172x) | same |
| Cold disk | 2,614 MiB | same |
| Needles / cross-block | 256/256, 256/256 | 256/256, 256/256 |
| Cold TTFT | 3,088 ms | 4,090 ms |
| Mean query | 2,815 ms | 3,898 ms |

## Sustained decode, 128 steps, refresh interval 16 (32 layers)

| Mode | Kaggle p50 / p99 / mean (ms) | Colab p50 / p99 / mean (ms) |
|---|---|---|
| Sync unstaggered | 42.0 / 3,089 / 233.5 | 52.5 / 3,847 / 265.7 |
| Staggered sync | 232.9 / 267.9 / 234.4 | 272.4 / 370.8 / 283.7 |
| Staggered async | 224.9 / 294.6 / 224.1 | 255.0 / 468.4 / 281.2 |

Staggering does what it claims for tail latency (p99 down ~11x). Async
prefetch did not beat staggered sync on either box (Colab async wait
totalled 5,246 ms over 128 steps). Needle recall 100% in all modes
(1,920 checks each). Mean step time ~225-284 ms is lookup only, no
Transformer compute.

## Tests (Linux subset: torch_mla, vllm_connector, crypto, qbox)

- Colab: 66 passed, 2 failed, 3 skipped.
- Kaggle: 64 passed, 4 failed, 3 skipped.
- `verify_receipts.py`: all checks passed on both.

Failures:
1. `test_crypto.py::test_cli_sitehook_attach_and_engine_fail_closed_security`
   (both): on Linux without mlx, `sitecustomize._wrap_load_fn` imports
   `horizonkv.attach` (top-level `import mlx`) before validating the L4
   key env, so `ModuleNotFoundError: mlx` masks the intended fail-closed
   `ValueError: ... is not set`. Fixed in this PR by validating env/key
   before the attach import; reproduced and verified on a no-mlx box.
2. `test_qbox.py::test_qbox_torch_numpy_parity` (both): absolute 1e-4
   tolerance vs ~950-magnitude values (observed diff 4.27e-4, relative
   4.5e-7). Already addressed by PR #7; not touched here.
3. Two `test_torch_mla.py` HF-cache tests (Kaggle only): access
   `output.cache`, present in transformers 5.24.1 (Colab, passes) but
   absent in 5.20.2 (Kaggle). `pyproject.toml` allows
   `transformers>=4.45.0`, so the floor may want a bump or a getattr
   shim; reported here, not changed.

## Receipts in this PR

- `reports/phase9_torch_mla_610k_cuda_t4_receipt.json` (Kaggle run)
- `reports/phase9_torch_mla_128k_32layer_cuda_t4_sustained_receipt.json` (Kaggle run)
