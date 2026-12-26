# HorizonKV (HKV)

![HorizonKV v0.3.0](assets/horizonkv_v030_banner.png)

**Tiered NVMe KV cache offloading for frozen Transformers, Sparse MoEs, Hybrid QSA models, and Multi-Head Latent Attention (MLA): bounded `O(1)` active GPU KV working set and bounded Host RAM staging, backed by `O(T)` cold `int8` blocks on NVMe SSD, staggered async NVMe decode prefetch, and optional per-session AES-256-GCM AEAD encryption with instant crypto-shredding.**

HorizonKV (`v0.3.0`, MIT) attaches to frozen pretrained models with zero weight retraining. It keeps GPU KV memory flat (for example `51.83 MiB` active full-attention GPU KV at `1,048,576` tokens on `Qwen4-35B-A3B` vs `25.00 GiB` stock), spills evicted `int8` blocks to NVMe with OS page-cache bypass (`F_NOCACHE` on macOS, page-aligned `fdatasync` + `POSIX_FADV_DONTNEED` on Linux), hides `83 ms` NVMe decode refresh stalls behind staggered 1-step-ahead async prefetch (`p99 = 15.60 ms`, `82.98 tok/s` sustained at `1M`), and optionally encrypts every cold NVMe block and manifest with per-session AES-256-GCM AEAD ([`SECURITY.md`](SECURITY.md)). Persistent cold Host RAM stays `0 B` on chronological NVMe streams including resumed sessions (`<32 KiB/layer` live tail off block boundaries; unordered GQA `L2->L4` eviction allocates an `8 B/tok` `O(T)` position map).

Backends and adapters:
- **Apple Silicon MLX** (`horizonkv.attach`, `hkv` CLI): Dense GQA (`Llama`, `Qwen2`, `Qwen3`, `Mistral`, `Phi3`), pure full-attention Sparse MoE (`Qwen3-MoE`), hybrid linear + `QSAIndexer` MoE (`Qwen4-35B-A3B`), and Multi-Head Latent Attention (`DeepSeek-V2`, `DeepSeek-V3`, `Kimi-K2`). Sliding-window/local-attention layers, Gemma2 softcapping layers, and gated query projections (such as Qwen3.5) are skipped or rejected cleanly. Note: `attach()` and `hkv` run streaming mode on GQA/MLA; zero-drift long-document ingestion uses `prefill_layerwise_l4` / `prefill_mla_layerwise_l4`.
- **PyTorch / CUDA MLA** ([`horizonkv/torch_mla.py`](horizonkv/torch_mla.py), [`scripts/bench_cuda_mla.py`](scripts/bench_cuda_mla.py)): Absorbed-space `(c_KV, k_pe)` persistent NVMe `L4` cache with async prefetch, tiled first-prefill scoring, and optional AES-256-GCM AEAD for `DeepSeek-V2 / V3 / R1 / Kimi-K2` (1-layer synthetic 610K CPU lookup receipt saved at [`reports/phase9_torch_mla_610k_cpu_receipt.json`](reports/phase9_torch_mla_610k_cpu_receipt.json); ready for NVIDIA GPUs via `--device cuda`, with no in-repo CUDA wall-clock receipt yet).
- **Experimental vLLM v1 KVConnector** ([`horizonkv/vllm_connector.py`](horizonkv/vllm_connector.py)): `KVConnectorBase_V1` adapter prototype with SHA-256 `SessionRegistry`, `full_restore` paged-KV scatter (default), and opt-in `dc_box_demand` pruning (`23+` CPU unit/contract tests passing; not yet benchmarked on a live multi-GPU vLLM cluster).
- **Optional TensorFold CLI wrapper** (`hkv tf`): Passes `--horizon-kv <dir>` to external optional Zig/Metal TensorFold binaries.

---

## Install and quickstart

PyTorch and `cryptography` are optional on Apple Silicon. PyTorch is only required for the PyTorch/CUDA MLA and vLLM adapters; `cryptography` is only required when `encrypt_l4=True` / `--encrypt-l4` is enabled. Tested Apple Silicon dependency versions (including the `mlx-lm` commit with `Qwen4` support) are pinned in [`constraints-apple-silicon.txt`](constraints-apple-silicon.txt).

```bash
# Install directly from GitHub
pip install git+https://github.com/ashhart/HKV.git

# Editable local install with test suite and AES-256-GCM crypto support
pip install -c constraints-apple-silicon.txt -e ".[dev,crypto]"

# Optional PyTorch / CUDA MLA backend
pip install -e ".[cuda]"
```

### Python API

`import horizonkv` automatically registers Qwen4 `MODEL_REMAPPING` aliases (`horizonkv.register_qwen4()`) when `mlx-lm` is installed, so Qwen4 loads directly without extra boilerplate:

```python
import horizonkv
from mlx_lm import load, generate

model, tokenizer = load("mlx-community/Qwen4-35B-A3B-4bit-text")
horizonkv.attach(model, nvme_dir="/tmp/hkv_l4", encrypt_l4=True)  # zero weight copies; optional AES-256-GCM

cache = model.make_cache()
text = generate(model, tokenizer, prompt="...", prompt_cache=cache, max_tokens=256)
print(horizonkv.cache_stats(cache))

# Save an atomic, self-contained immutable NVMe session (supply encryption_key for encrypted persistence)
key = horizonkv.generate_l4_key()
horizonkv.save_session(cache, "/tmp/my_agent_session", encryption_key=key)
horizonkv.close_cache(cache)  # crypto-shreds ephemeral session key & unlinks temp files

# Re-open saved session without re-prefilling (GQA session persistence is not yet implemented)
reloaded = horizonkv.load_session("/tmp/my_agent_session", encryption_key=key, require_encryption=True)
```

### `hkv` CLI

```bash
hkv info                                                                                      # check adapters, AEAD & Metal device
hkv run mlx-community/Qwen4-35B-A3B-4bit-text --nvme-dir /tmp/hkv_l4 --encrypt-l4 -p "..."    # run with encrypted NVMe L4 + KV stats
hkv chat mlx-community/Qwen4-35B-A3B-4bit-text --nvme-dir /tmp/hkv_l4                         # incremental multi-turn chat
hkv serve mlx-community/Qwen4-35B-A3B-4bit-text --nvme-dir /tmp/hkv_l4 --port 8080
hkv wrap --nvme-dir /tmp/hkv_l4 --encrypt-l4 -- python your_existing_mlx_app.py               # lazy import hook for mlx_lm
hkv tf --nvme-dir /tmp/hkv_l4 --bin mlx_tf -- --model ...                                     # optional external TensorFold wrapper
```

### Experimental vLLM v1 KVConnector

```python
from horizonkv.vllm_connector import HorizonKVConnector, HorizonKVConnectorConfig, KVConnectorRole

cfg = HorizonKVConnectorConfig(
    nvme_dir="/nvme/hkv_sessions",
    kv_lora_rank=512,
    qk_rope_head_dim=64,
    num_layers=60,
    mode="full_restore",  # safe default for standard vLLM attention; dc_box_demand requires allow_external_demand_attention=True
)
connector = HorizonKVConnector(config=cfg, role=KVConnectorRole.WORKER)
```

---

## Receipted hardware results

All benchmark tables below resolve to JSON receipts in [`reports/`](reports/), checked mechanically by [`scripts/verify_receipts.py`](scripts/verify_receipts.py). All Apple Silicon MLX receipts were measured on an Apple M5 Max (128 GiB unified memory). Legacy pre-v0.2.1 receipts are tagged explicitly.

### 1. `Qwen4-35B-A3B` (256 experts, 1M native): `1,048,576`-token evaluation

Stock `Qwen4-35B-A3B` has 30 linear-attention layers (`61.55 MiB` SSM state) and 10 `full_attention` layers using `QSAIndexer`. At `1,048,576` tokens, stock `Qwen4-35B-A3B` allocates `25.00 GiB` of GPU KV across those 10 full-attention layers. HorizonKV (`palimpsest/mlx_x0/qwen4_hkv.py`) aligns `int8` KV and `fp16` compressed indexer blocks to Qwen4's 4-token `QSAIndexer` layout on NVMe, keeping all `S > 1` prefill chunks and prompts exact per query (strictly causal, zero cross-token block cap) while using a Level-2 `B=64` Super-Box (`idx.sbox`, approximate fixed-budget `top_sboxes=256`) for `S == 1` live decode refreshes past ~102K tokens.

#### Stock Apple MLX vs HorizonKV `v0.3.0` and `v0.2.1` at `1,048,576` tokens (paired 8-needle document)

Receipts: [`reports/phase8_qwen4_35b_stock_1m_receipt.json`](reports/phase8_qwen4_35b_stock_1m_receipt.json) vs [`reports/phase10_v030_1m_receipt.json`](reports/phase10_v030_1m_receipt.json) (`v0.3.0` staggered async NVMe prefetch + zero-copy Metal `.view()` packed-`int8` KV + `O(N)` L2 bitmap/LUT prefill; recorded at `qwen4_hkv.py` SHA `ebf83f91e8919333` prior to the crypto and persistence-hardening commits) and [`reports/phase8_qwen4_35b_1m_receipt.json`](reports/phase8_qwen4_35b_1m_receipt.json) (`v0.2.1` sync baseline).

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
| **Self-contained 1M session save / open / TTFT** | `31m 45s` re-prefill | `5.81 s` / `17.0 ms` / `623.4 ms` | **`8.81 s` / `14.94 ms` / `859.1 ms`** | `874.1 ms` cold open+token (`hit=True`, `30.7%` depth) |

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
- **Honest `p50` vs `p99` tradeoff:** Overlapping background NVMe prefetch with Metal decode trades a small median step increase (`10.75 -> 11.60 ms` at `ri=32`, `+0.85 ms` from background CPU + NVMe thread contention) in exchange for eliminating the `83 ms` stall completely (`p99` drops `82.96 -> 15.60 ms`, raising sustained throughput `76.31 -> 82.98 tok/s`).
- **macOS memory accounting:** Stock MLX's `ps -o rss` (`2.86 GiB`) omits Metal GPU-wired allocations on unified memory and is not comparable to `phys_footprint`. HorizonKV logs true `phys_footprint` (`RUSAGE_INFO_V4`), which stayed flat at `32.94..35.07 GiB` across the entire `65K -> 1,048,576` prefill sweep (`36.30 GiB` after all probes) with `mx.set_cache_limit(2 GiB)`.
- Decode cadence: short 15-token probe decode triggers zero NVMe refreshes under `ri=32` and is not used as a headline speed. Every decode row above runs 256 tokens covering 80 (`ri=32`) or 160 (`ri=16`) live NVMe refreshes across the 10 full-attention layers. At matched every-step cadence (`ri=1`), synchronous NVMe refresh (`12.7 tok/s`) remains slower than stock GPU-resident `QSAIndexer` (`36.4 tok/s`).
- Empirical negative result (`Certified-QBox`): wiring Higham-certified double-sided `QBox` branch-and-bound (`use_certified_qbox=True`) into live Qwen4 prefill achieved exact `0.000000` logit parity against full scoring, but pruned `0 / 5,160` super-boxes (`0.0%`) on 128-D normalized `QSAIndexer` keys (`1,091.6 ms` vs `840.2 ms` exhaustive). It remains opt-in (`use_certified_qbox=False` by default).

#### L4 cold-store encryption and crypto-shredding ([`SECURITY.md`](SECURITY.md))

Optional `encrypt_l4=True` encrypts every cold NVMe `.kv`, `16 KiB` `.idx` Super-Box page, `.sbox`, `.blk`, `.box`, and serialized `state.npz.enc` / `hot_state.pt.enc` file with per-session hardware-accelerated AES-256-GCM AEAD + HKDF-SHA256 subkeys, deterministic AAD binding `(layer_idx, kind, record_idx, epoch)`, HMAC-SHA256 signed manifests, and instant key zeroization (`crypto-shredding`) on `close()`. See [`SECURITY.md`](SECURITY.md) for the exact threat model and non-goals.

Receipt: [`reports/phase10_v030_crypto_receipt.json`](reports/phase10_v030_crypto_receipt.json) (3 interleaved Plaintext vs Encrypted pairs on `Qwen4-35B-A3B-4bit-text` at `131,072` tokens / `n_sboxes = 512 > 400`, exercising `.kv`, `16 KiB .idx` pages, and `.sbox` live during `ri=16` async-prefetched decode):

| Metric (`Qwen4-35B-A3B`, `131,072` tok, 3 interleaved pairs) | Plaintext NVMe `L4` | **Encrypted AES-256-GCM `L4`** | Delta / verification |
|---|---:|---:|---|
| **Sustained 128-tok decode (`ri=16`, async)** | `76.85 ± 1.83 tok/s` | **`77.90 ± 1.08 tok/s`** | **`+1.39% ± 2.33%`** (hidden behind async prefetch) |
| **Decode `p50` / `p99` (`ms`)** | `13.17 ± 0.30` / `16.03 ± 0.42` | **`12.83 ± 0.21` / `15.85 ± 0.31`** | Zero measurable decode tail penalty |
| **Prefill (`131,072` tokens, `chunk=1024`)** | `1,622.7 ± 75.1 tok/s` | `1,308.5 ± 47.4 tok/s` | **`+24.01% ± 3.05%`** prefill wall-time overhead |
| **NVMe L4 footprint (`n_sboxes=512`)** | `1,371.27 MiB` | `1,377.71 MiB` | **`+0.47%`** (`16 KiB` `.idx` Super-Box pages amortize tags) |
| **Decode token parity (3 rounds × 128 tok)** | baseline | **`0 / 384` mismatches** | `100%` bit-exact greedy decode tokens |
| **Tamper rejection & crypto-shredding** | n/a | **`5/5` tamper vectors rejected** | Ephemeral save refused without key; shredded unreadable on `close()` |
| **Encrypted cold save / open / exact resume** | n/a | `2,031.1 ms` / **`52.96 ms`** / `True` | `require_encryption=True` blocks plaintext downgrade |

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

### 2. DeepSeek MLA on MLX and PyTorch/CUDA

Stock `mlx-lm` expands DeepSeek-V2's `kv_b_proj` into 16 full heads (`33.75 GiB` GPU KV at `128K` on a 16B model). HorizonKV stores compressed `(c_KV: 512, k_pe: 64)` latents in bounded GPU VRAM plus `O(T)` NVMe `B=16` `DC-Box` blocks, scoring cold latents in standard DeepSeek absorbed query space (`q_nope @ W_UK @ c_KV^T + q_pe @ k_pe^T`, supporting 4-bit quantized `kv_b_proj`).

#### Apple Silicon MLX: `DeepSeek-Coder-V2-Lite-Instruct` (16B / 27L MLA, pre-v0.2.1 receipt)

Receipt: [`reports/phase9_deepseek_mla_receipt.json`](reports/phase9_deepseek_mla_receipt.json) *(pre-v0.2.1 `mla.py`: streaming rows skipped `L4` on `L > 64` chunks and sampled `15.71 MiB` hot-only KV before decode; active decode adds up to `~60.8 MiB` working set)*. Streaming throughput and layerwise-recall throughput are listed separately below:

| Mode (`DeepSeek-Coder-V2-Lite-4bit`) | Context / Mode | Peak GPU RAM | Hot GPU KV | `L4` NVMe | Prefill (`tok/s`) | Decode (`tok/s`) | Recall |
|---|---|---:|---:|---:|---:|---:|---:|
| Stock MLX MLA | `64K, B=1` | `29.70 GiB` | `17,280.0 MiB` | `0.0 MiB` | `755.3` | `25.9` | `3/8` (`6/8` @ 16K) |
| HorizonKV MLA (streaming `O(1)` prefill, drifts) | `64K, B=1` | `8.49 GiB` | `15.71 MiB` *(hot)* | `1,098.5 MiB` | `3,707.0` | `28.3` | *(drifts; 2/8 @ 16K)* |
| **HorizonKV MLA (layerwise Flash `L4` recall)** | **`64K, B=1`** | **`14.90 GiB`** | `15.71 MiB` *(hot)* | `1,098.5 MiB` | **`486.7`** (`0.64×`) | n/a | **`3/8`** (**`7/8`** @ 16K) |
| Stock MLX MLA | `128K, B=1` | `50.73 GiB` | `34,560.0 MiB` | `0.0 MiB` | `367.3` | `14.3` | n/a |
| HorizonKV MLA (streaming `O(1)` prefill) | `128K, B=1` | `8.49 GiB` | `15.71 MiB` *(hot)* | `2,205.9 MiB` | `3,383.4` | `26.0` | n/a |
| HorizonKV MLA (streaming `O(1)` prefill) | `128K, B=4` | `8.54 GiB` | `62.86 MiB` *(hot)* | `8,823.7 MiB` | `3,293.9` | `26.7` | n/a |

- At `16K`, layerwise Flash MLA NVMe scored `7/8` vs Stock `6/8` (`n=8`, small-sample variance) with `1,725.1 tok/s` prefill and `10.05 GiB` peak GPU. At `64K`, both matched at `3/8` (2.4B-active base model drops off past 16K) with `486.7 tok/s` layerwise prefill (`1.55×` slower than Stock) and `14.90 GiB` peak GPU.

#### PyTorch / CUDA `DeepSeek-V2 / V3 / R1 / Kimi-K2` MLA backend ([`horizonkv/torch_mla.py`](horizonkv/torch_mla.py))

Receipt: [`reports/phase9_torch_mla_610k_cpu_receipt.json`](reports/phase9_torch_mla_610k_cpu_receipt.json) (v0.2.1 post-fix).
- **Methodology caveat:** This receipt is a **1-layer synthetic absorbed-MLA CPU lookup microbenchmark** (`610,000` tokens, isotropic `N(0, 1)` background latents, `1.4×` RMSNorm planted needles at `~33.6σ` SNR, zero Transformer layer compute, `PCIe H2D = 0 B` on CPU). It validates indexing, storage layout, cold open, and retrieval plumbing, not real LLM accuracy or NVIDIA GPU wall-clock latency.
- **Measured 1-layer CPU numbers (`--tokens 610000 --layers 1 --device cpu --refresh-interval 16`):** Active KV `0.837 MiB` (`800.9×` vs `670.17 MiB` fp16), `0 B` persistent Host RAM, `381.44 MiB` NVMe (`.blk=339.44 MiB`, `.box=41.99 MiB`; ~40 GB per 61-layer 1M session -> ~25 sessions per 1 TB NVMe), `0.76 ms` cold open, `32.06 ms` cold first-query TTFT, `131.41 KiB/layer` selected `int8` KV payload (`99.83%` of `B=16` blocks skipped; excludes `.box` scan I/O), `8/8` synthetic needles and `[-1..+4]` spans (`cos = 0.99997`).
- **Measured 1-layer synthetic GPU numbers (AMD Radeon RX 9070 XT `gfx1201`, ROCm HIP `7.2.53211` / PyTorch `2.14.1+rocm7.2`, `--tokens 610000 --layers 1 --device cuda --refresh-interval 16`, [`reports/phase9_torch_mla_610k_rocm_receipt.json`](reports/phase9_torch_mla_610k_rocm_receipt.json)):** Same 1-layer synthetic lookup methodology as CPU above; `380,790.2 tok/s` prefill+NVMe stream (`1.60 s`), `0.835 MiB` active GPU KV (`803.02×` vs `670.17 MiB` fp16), `0 B` persistent Host RAM, `381.44 MiB` NVMe, `1.88 ms` cold open, `1,609.48 ms` cold first-query (`121.6..134.7 ms` steady-state across needles 1–7, ~5× slower than CPU `~26 ms` on this 1-layer synthetic lookup), `0.6948 MiB` estimated KV payload H2D per query across 1L (`964.5×` less than full reload based on accounted lookup payload; `131.48 KiB/layer` selected `int8` KV, `99.83%` pruned), `8/8` synthetic needles and `[-1..+4]` spans (`cos = 0.99997`).
- **Measured 60-layer synthetic GPU numbers (same RX 9070 XT `gfx1201`, `--tokens 610000 --layers 60 --device cuda --refresh-interval 16`, real NVMe, [`reports/phase9_torch_mla_610k_60l_rocm_receipt.json`](reports/phase9_torch_mla_610k_60l_rocm_receipt.json)):** `8,671.1 tok/s` prefill+NVMe stream (`70.35 s`), `50.297 MiB` active GPU KV (`799.5×` vs `40,209.96 MiB` fp16), `0 B` persistent Host RAM, `22,886.24 MiB` NVMe, `132.72 ms` cold open, `41.7075 MiB` estimated KV payload H2D per query across 60L (`964×` less than full reload; `99.83%` pruned), `480/480` synthetic needles and `[-1..+4]` spans (`cos = 0.99997`).
- Run on NVIDIA CUDA or AMD ROCm GPUs with: `python scripts/bench_cuda_mla.py --device cuda --tokens 610000 --layers 60`.

---

### 3. Single-group real-tensor offload simulation (`FlexGen` vs `ShadowKV` vs `HorizonKV DC-Box`)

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

### 4. Pure `48/48` full-attention Sparse MoE: `Qwen3-30B-A3B-Instruct-2507` (legacy pre-v0.2.1 receipts)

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

### 5. Dense GQA (`Llama-3.1-8B` and `Qwen2.5-7B`, legacy Phase-7/8 receipts)

These receipts used precomputed tomography (`reports/head_profiles_llama31_8b.json`) and a learned admission-gate checkpoint. Zero-calibration GQA defaults (`horizonkv.attach`) are unit-tested but have not yet been re-benchmarked across these full Phase-7/8 suites.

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

1. **Page-cache-bypassed NVMe `L4` with Dual-Channel Box-Midpoint pruning (`DC-Box`, [`palimpsest/mlx_x0/l4_archive.py`](palimpsest/mlx_x0/l4_archive.py), [`horizonkv/mla.py`](horizonkv/mla.py), [`horizonkv/torch_mla.py`](horizonkv/torch_mla.py)):**
   - Spills quantized `int8` K/V (or MLA `(c_KV, k_pe)`) in `B=16` packed blocks to NVMe via `F_NOCACHE` (macOS) or page-aligned `fdatasync` + `POSIX_FADV_DONTNEED` (Linux), keeping persistent cold Host RAM at `0 B` on chronological streams (`8 B/tok` `O(T)` position index on unordered GQA eviction).
   - Extends **Quest (Tang et al., ICML 2024)**'s coordinate-wise `[min, max]` page upper bound and **ArkVale (Chen et al., NeurIPS 2024)**'s recallable bounding-box offloading with:
     - **IEEE-754 outward-rounded `fp16` ceiling scales + Higham float32 rounding margins** so scalar block upper bounds $\text{UB}(q, b) = s_b (\max(q, 0) \cdot b_{\max} + \min(q, 0) \cdot b_{\min}) + \varepsilon_{\text{fp32}}$ never underestimate `int8`-quantized keys.
     - **Zero-extra-byte Dual-Channel union (`UB ∪ Midpoint`)**: combines upper-bound selection (catches sharp isolated tokens) with midpoint centroid scoring $s_b \langle q, (b_{\min} + b_{\max}) / 2 \rangle$ (reduces high-variance noise-block bias) from the same `[bmin, bmax]` bytes, followed by coalesced parallel `pread` and `[-1..+4]` document-position span expansion.
     - Default fixed-budget `top_k` block selection is approximate candidate pruning; optional certified branch-and-bound over `int8` keys is implemented in `GroupL4Archive` (`certified=True`).
2. Staggered double-buffered async NVMe decode prefetch (`AsyncL4Prefetcher` in [`palimpsest/mlx_x0/qwen4_hkv.py`](palimpsest/mlx_x0/qwen4_hkv.py) and [`horizonkv/torch_mla.py`](horizonkv/torch_mla.py)) forward-staggers layer refreshes (`<=1` layer per decode step) and overlaps pure-NumPy/C `os.pread` + AES-256-GCM decrypt on a background thread with Metal/GPU decode, then stitches all intervening tokens from the hot window (zero dropped tokens, `0.002..0.003 ms` join wait).
3. Zero-copy Metal `.view()` packed-`int8` KV and atomic generation-isolated persistence pack `[k_i8, v_i8, ks_f16, vs_f16]` contiguously on GPU, use `O(N)` L2 bitmap/LUT remapping on prefill, isolate replacement checkpoints in `gen_<id>/` directories before atomically flipping `meta.json` / `session_meta.json`, read strictly from pinned open FDs on export, and spill resumed session appends to per-reader temp NVMe delta files (`O(1)` Host RAM).
4. Optional hardware AES-256-GCM AEAD and crypto-shredding ([`horizonkv/crypto.py`](horizonkv/crypto.py), [`SECURITY.md`](SECURITY.md)) derive per-session HKDF-SHA256 subkeys, encrypt `16 KiB` `.idx` Super-Box pages, sign manifests with HMAC-SHA256, and zeroize keys on `close()`.
5. Opt-in double-sided Query-Box × Key-Box primitive ([`horizonkv/qbox.py`](horizonkv/qbox.py)) implements a Higham-certified 4-GEMM interval upper bound for chunked query-box × key-box scoring (`use_certified_qbox=True`; opt-in because 128-D normalized `QSAIndexer` keys show `0.0%` pruning in practice).
6. Layer-by-layer Flash Prefill to NVMe (`prefill_layerwise_l4` / `prefill_mla_layerwise_l4`) evaluates exact causal attention one layer at a time (`1/L` transient GPU KV peak), spilling cold `int8` blocks to NVMe and freeing each layer buffer immediately to avoid deep multi-layer streaming eviction drift.
7. Fused Metal `int8` FlashDecoding ([`palimpsest/mlx_x0/flash_decode.py`](palimpsest/mlx_x0/flash_decode.py)) provides a single-dispatch 8-warp Metal kernel for heterogeneous `L0` (StreamingLLM sinks) + `L1` + `L2` + `L4` GQA decode caches.

---

## Reproduction commands

```bash
# Run full unit, security & audit regression suite (161 tests: MLX, Metal, AEAD crypto, PyTorch MLA, vLLM connector, QBox)
pytest -q

# Verify all published README numbers against saved JSON receipts
python scripts/verify_receipts.py

# 1. v0.3.0 Qwen4-35B-A3B 1,048,576-token Async Prefetch 6-way A/B + Causality + Cold Resume
python scripts/46_bench_v030_breakthroughs.py --tokens 1048576 --chunk-size 1024 --n-gen 256 --settle-s 15 --out reports/phase10_v030_1m_receipt.json

# 2. v0.3.0 AES-256-GCM 131,072-token 3-repeat interleaved encryption overhead + 5-vector tamper & shred verification
python scripts/47_bench_v030_crypto_overhead.py --tokens 131072 --repeats 3 --settle-s 10 --out reports/phase10_v030_crypto_receipt.json

# 3. Stock 1M baseline & v0.2.1 sync 1M baseline
python scripts/42_eval_qwen4_35b_1m.py --stock-1m --tokens 1048576 --chunk-size 1024 --out reports/phase8_qwen4_35b_stock_1m_receipt.json
python scripts/42_eval_qwen4_35b_1m.py --benchmark-1m --tokens 1048576 --chunk-size 1024 --out reports/phase8_qwen4_35b_1m_receipt.json

# 4. Qwen4 64K multi-file repository lookup & Phase-9 KL / offload simulation
python scripts/45_eval_coding_agent.py --model mlx-community/Qwen4-35B-A3B-4bit-text --context-tokens 65536 --modes stock,horizonkv,streamingllm --out reports/phase9_coding_agent_qwen4_64k_receipt.json
python scripts/44_eval_groundbreaking_proofs.py --offload-h2h --qwen4-kl --qwen3-256k --out reports/phase9_groundbreaking_receipt.json

# 5. DeepSeek-Coder-V2-Lite MLA hardware benchmark & synthetic PyTorch/CUDA MLA lookup
python scripts/43_eval_deepseek_mla.py --out reports/phase9_deepseek_mla_receipt.json
python scripts/bench_cuda_mla.py --device cpu --tokens 610000 --layers 1 --refresh-interval 16 --cleanup --out reports/phase9_torch_mla_610k_cpu_receipt.json

# 6. Pure 48/48 Sparse MoE Qwen3-30B-A3B & Llama-3.1-8B N=500 anti-saturation
python scripts/41_eval_qwen3_30b_moe.py --out reports/phase8_qwen3_30b_moe_receipt.json
python scripts/40_anti_saturation_benchmark.py --nvme-l4-only --densities 500 --out reports/phase8_nvme_l4_500_receipt.json
```

---

## Prior art and citations

HorizonKV is an open-source systems integration building directly on prior KV eviction, quantization, bounding-box retrieval, and tiered offloading work:
- **Bounding-box sparse KV indexing and recallable offloading:** Quest (Tang et al., ICML 2024) for coordinate-wise `[min, max]` page upper bounds; ArkVale (Chen et al., NeurIPS 2024) for bounding-box recallable KV offloading.
- **Fixed-VRAM working set and host/NVMe KV offloading:** FlexGen (Sheng et al., ICML 2023), InfiniGen (Lee et al., OSDI 2024), ShadowKV (Sun et al., ICML 2025), OasisKV (Xiao et al., Microsoft Research / Imperial / KAIST / Edinburgh, arXiv:2608.08097, Aug 2026), and BasinKV (Zellige AI, Nov 2026).
- **Persistent NVMe prefix caching and serving connectors:** LMCache (Cheng et al.), vLLM `KVConnectorBase_V1`, SGLang RadixAttention (Zheng et al., NeurIPS 2024), and oMLX (two-tier Apple Silicon MLX hot/cold NVMe prefix cache).
- **Fixed-budget eviction, sinks, quantization, and backbones:** StreamingLLM (Xiao et al., ICLR 2024), H2O (Zhang et al., NeurIPS 2023), SnapKV (Li et al., NeurIPS 2024), PyramidKV (Cai et al., 2024), KIVI (Liu et al., ICML 2024), Apple MLX / `mlx-lm`, DeepSeek-V2/V3 absorbed MLA, and Qwen4 `QSAIndexer`.

*Origin note: HorizonKV is a clean MIT export extracted from our private `PALIMPSEST-LM` R&D workspace (started July 2026); public git history begins at `v0.1.0`.*

---

## Scope and tradeoffs

- **Storage and compute complexity:** Active GPU KV (`~50–57 MiB`) stays `O(1)` in context length, while cold `int8` blocks grow `O(T)` on NVMe (`1.07 GiB` at `64K` MLA; `2.18 GiB` at `64K` Llama-3.1-8B; `6.56 GiB` at `256K` Qwen3-30B; `10.71 GiB` at `1M` Qwen4-35B) and refresh index scans grow `O(T/B)`. On systems with abundant discrete Host RAM and small per-token KV, keeping `L4` in RAM (`nvme_dir=None`) is faster than SSD paging; NVMe Direct-I/O targets unified-memory Apple Silicon machines and multi-session servers exceeding RAM capacity.
- **Latency tradeoffs:** Exact un-capped causal prefill on Qwen4 at 1M ran at `436.4 tok/s` in `v0.3.0` (`78.7%` of Stock `554.3 tok/s`, up `1.58×` from `v0.2.1`'s `276.1 tok/s`; `880.9 tok/s` at 64K vs Stock `2,254.9 tok/s`). At 1M decode, staggered async prefetch sustains `82.98 tok/s` (`p99 = 15.60 ms`) at `ri=32` and `80.27 tok/s` (`p99 = 15.71 ms`) at `ri=16`, while matched every-step synchronous refresh (`ri=1`) runs at `12.7 tok/s` (`p99 = 112.0 ms`). Enabling AES-256-GCM AEAD adds `+24.01% ± 3.05%` prefill wall-time overhead at 131K with zero measurable decode penalty (`77.90 ± 1.08` vs `76.85 ± 1.83 tok/s`). Layerwise MLA recall at 64K ran at `486.7 tok/s` (`0.64×` of Stock). On Llama-3.1-8B `N=500`, 20 NVMe queries took `139.84 s` vs `19.37 s` for Teacher.
- **Working-set cap and approximation:** Each decode step attends to a bounded active window (`~512–2,048` paged + hot tokens), quantized to `int8` in cold storage. Single-step dense synthesis across tens of thousands of simultaneous symbols benefits from multi-step generation.
- **Backbone limits and unbenchmarked backends:** HorizonKV preserves exact RoPE positions; recall beyond a backbone's trained horizon reflects the frozen weights. All MLX hardware receipts were measured on Apple Silicon (M5 Max 128 GiB); `horizonkv/torch_mla.py` and `horizonkv/vllm_connector.py` are unit-tested on CPU and await in-repo multi-GPU CUDA/vLLM wall-clock receipts.
