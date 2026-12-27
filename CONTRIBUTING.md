# Contributing to HorizonKV

Thanks for your interest in contributing! This guide explains how to get a
working development environment, what the test suite covers, and the
conventions this project follows.

## Development setup

HorizonKV targets Python 3.10+. The heavy Apple Silicon dependencies (`mlx`,
`mlx-lm`) are already gated to `sys_platform == 'darwin' and platform_machine
== 'arm64'` in `pyproject.toml`, so a plain editable install works on Linux
and Windows without them:

```bash
git clone https://github.com/ashhart/HKV.git
cd HKV
python -m pip install -e ".[dev]"
```

Optional extras:

| Extra | Installs | Needed for |
|---|---|---|
| `dev` | `pytest`, `cryptography` | Running the test suite; `encrypt_l4=True` tests |
| `cuda` | `torch` | The PyTorch/CUDA MLA backend and its benchmarks |
| `crypto` | `cryptography` | AES-256-GCM L4 block encryption only |

On Windows see [`WINDOWS.md`](WINDOWS.md) for verified install steps, known
platform gaps, and the CUDA benchmark command.

## Running the tests

```bash
python -m pytest tests/ -q
```

The suite is organized by backend and concern:

| Test file | Covers |
|---|---|
| `test_qbox.py` | QBox upper-bound math, packed int8 parity, candidate selectors |
| `test_torch_mla.py` | PyTorch/CUDA MLA backend: absorbed-MLA parity, NVMe L4 layout, needle recall, session save/resume |
| `test_horizonkv_universal.py` | `attach()` / GQA cache protocol, dropped-KV accounting |
| `test_mlx_x0.py`, `test_x0_prefill.py` | Apple Silicon MLX engine paths (require `mlx`) |
| `test_crypto.py` | AES-256-GCM L4 encryption and the CLI sitehook |
| `test_vllm_connector.py` | vLLM connector (requires a vLLM install) |
| `test_audit_regressions.py` | Audit-regression guards (imports POSIX-only modules) |
| `test_exact_graft.py`, `test_fold.py`, `test_gptq.py`, `test_stageH.py`, `test_serial_equivalence.py` | Graft/fold/quantization and serialization-equivalence invariants |

Notes:

- Tests that require `mlx` or a vLLM install skip or fail cleanly on machines
  without them; that is expected, not a regression.
- `test_audit_regressions.py` and `test_vllm_connector.py` transitively import
  POSIX-only modules; on Windows run the suite with
  `--ignore=tests/test_audit_regressions.py --ignore=tests/test_vllm_connector.py`.
- float32 parity assertions are tolerant of x86_64 BLAS reduction-order
  differences (see PR #7); float64 parity is expected to be exact.

## Receipts and benchmarks

Every benchmark number published in the README must resolve to a JSON receipt
in [`reports/`](reports/), and the whole set is checked mechanically by
[`scripts/verify_receipts.py`](scripts/verify_receipts.py):

```bash
python scripts/verify_receipts.py
```

If you add or change a benchmark:

1. Run the benchmark script (e.g. `scripts/bench_cuda_mla.py`) with an
   `--out reports/<name>.json` receipt.
2. Reference the receipt from the README benchmark table.
3. Run `verify_receipts.py` and make sure it passes before opening the PR.
4. State the hardware, OS, and software versions in the receipt and in the PR
   description — receipts from different machines are compared against each
   other, so environment context matters.

Synthetic microbenchmarks (e.g. the absorbed-MLA lookup receipts) must keep
their scope note: they validate indexing, storage layout, cold open, and
retrieval plumbing, not end-to-end LLM accuracy or serving latency.

## Conventions

- **Platform-gated imports.** Do not import POSIX-only modules (`fcntl`,
  `resource`) or `mlx` at module top level on cross-platform paths; gate them
  by platform or behind `pytest.importorskip`.
- **Binary file I/O.** Any `os.open` on NVMe/session files must carry
  `O_BINARY` on Windows (text mode truncates at `0x1A`). Do not emulate
  `pread`/`pwrite` with `os.dup` + `os.lseek` — a duplicated Windows handle
  shares the file offset and races under the NVMe thread pool. See PR #15 for
  the verified pattern.
- **Numerical tolerances.** float32 comparisons should use
  `rtol`+`atol` bounds (BLAS reduction order varies by platform); float64
  comparisons may stay exact.
- **Keep the hot path clean.** Read-only accounting and stats helpers must not
  add state or work to `forward_chunk()` / decode hot paths.

## Opening a pull request

- One concern per PR. Separate code fixes, receipts, and docs where possible
  (the maintainer reviews alone; small focused PRs merge faster).
- Reference the issue you address (`Fixes #N`) in the PR description.
- Include your verification environment (OS, Python, torch/CUDA versions,
  GPU or Apple Silicon model) and the exact test/benchmark commands you ran.
- If your change affects a published README number, update the receipt and
  run `verify_receipts.py`.

## Questions

Open an issue for bugs, feature requests, or questions about a receipt's
methodology. For security issues, see [`SECURITY.md`](SECURITY.md) instead of
opening a public issue.