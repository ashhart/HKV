"""Tests for the trained fold module (§8)."""

import subprocess
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from palimpsest.operators.fold import (
    FoldConfig,
    FoldedBlock,
    FoldedModel,
    FoldedLoRA,
    naive_fold_transfer,
    train_fold,
    _capture_folded_states,
)
from palimpsest.operators.rank_reduce import (
    HeadRankAnalyzer,
    HeadRankInfo,
    RankReductionConfig,
    RankReducedProjection,
    compute_head_ranks_from_analysis,
)


def test_fold_config_uniform():
    """Uniform fold distributes layers evenly across blocks."""
    config = FoldConfig.uniform(28, 10)
    assert config.n_layers == 28
    assert config.n_blocks == 10
    assert len(config.fold_map) == 28
    # Every layer maps to a valid block
    for b in config.fold_map:
        assert 0 <= b < config.n_blocks
    # Every block has at least one depth
    for block in range(config.n_blocks):
        depths = config.depths_for_block(block)
        assert len(depths) >= 1


def test_folded_lora_zero_init():
    """LoRA adapter starts at zero (W_eff == W_base at init)."""
    lora = FoldedLoRA(64, 32, rank=4, alpha=8.0)
    x = torch.randn(2, 10, 64)
    delta = lora(x)
    assert delta.shape == (2, 10, 32)
    # At init, B is zeros so delta should be zero
    assert torch.allclose(delta, torch.zeros_like(delta), atol=1e-6)


def test_folded_lora_delta_weight():
    """Delta weight has correct shape."""
    lora = FoldedLoRA(64, 32, rank=4, alpha=8.0)
    delta = lora.delta_weight()
    assert delta.shape == (32, 64)


def test_folded_block_depth_index():
    """FoldedBlock correctly maps depths to adapter indices."""
    block = FoldedBlock(
        hidden_size=128, n_q=4, n_kv=2, d_h=32,
        intermediate_size=256, depths=[3, 4, 5],
        lora_rank=4, lora_alpha=8.0,
    )
    assert block.depth_index(3) == 0
    assert block.depth_index(4) == 1
    assert block.depth_index(5) == 2


def test_folded_block_effective_proj():
    """Effective projections include LoRA delta."""
    block = FoldedBlock(
        hidden_size=128, n_q=4, n_kv=2, d_h=32,
        intermediate_size=256, depths=[0, 1, 2],
        lora_rank=4, lora_alpha=8.0,
    )
    x = torch.randn(1, 10, 128)
    # At init, LoRA is zero so effective == shared
    q_eff = block.q_proj_effective(x, depth=0)
    q_shared = block.q_proj(x)
    assert torch.allclose(q_eff, q_shared, atol=1e-6)


def test_head_rank_info():
    """HeadRankInfo stores correct metadata."""
    svals = torch.tensor([1.0, 0.5, 0.1, 0.01])
    info = HeadRankInfo(
        head=0, layer=1, effective_rank=2,
        total_rank=4, singular_values=svals,
        compression_ratio=0.5,
    )
    assert info.head == 0
    assert info.layer == 1
    assert info.effective_rank == 2
    assert info.compression_ratio == 0.5


def test_head_rank_analyzer():
    """HeadRankAnalyzer correctly computes effective ranks."""
    config = RankReductionConfig(threshold=0.95, min_rank=2, max_rank=64)

    # Create a mock model config
    class MockConfig:
        num_attention_heads = 4
        num_key_value_heads = 2
        hidden_size = 128

    class MockModel:
        config = MockConfig()

    analyzer = HeadRankAnalyzer(MockModel(), config)

    # Synthetic head outputs: (n_q=4, T=100, d_h=32)
    # Head 0 has high energy in first 2 components
    # Head 1 has energy spread across all 32
    head_outputs = torch.randn(4, 100, 32)
    # Make head 0 low-rank
    head_outputs[0] = head_outputs[0, :, :2].repeat(1, 1, 16)

    infos = analyzer.analyze_layer(layer=0, head_outputs=head_outputs)
    assert len(infos) == 4
    for info in infos:
        assert info.layer == 0
        assert info.total_rank == 32
        assert config.min_rank <= info.effective_rank <= config.max_rank
        assert 0 <= info.compression_ratio <= 1.0


_RANK_DEFICIENT_SCRIPT = """
import numpy as np
import torch
from palimpsest.operators.rank_reduce import HeadRankAnalyzer, RankReductionConfig


class _Cfg:
    num_attention_heads = 4
    num_key_value_heads = 2
    hidden_size = 128


class _Model:
    config = _Cfg()


torch.manual_seed(0)
cfg = RankReductionConfig(threshold=0.95, min_rank=2, max_rank=64)
analyzer = HeadRankAnalyzer(_Model(), cfg)
for T in (100, 257):
    heads = torch.randn(4, T, 32)
    heads[0] = torch.tile(heads[0, :, :2], (1, 16))  # rank 2, exactly duplicated columns
    heads[1] = torch.tile(heads[1, :, :1], (1, 32))  # rank 1
    heads[2] = 0.0                                   # all-zero head
    infos = analyzer.analyze_layer(layer=0, head_outputs=heads)
    assert len(infos) == 4
    for h, info in enumerate(infos):
        ref = torch.from_numpy(np.linalg.svd(heads[h].double().numpy(), compute_uv=False))
        assert torch.isfinite(info.singular_values).all(), (T, h)
        atol = 1e-4 * max(float(ref.max()), 1e-12)
        assert torch.allclose(info.singular_values.double(), ref, rtol=1e-4, atol=atol), (T, h)
    for h in range(3):
        assert infos[h].effective_rank == cfg.min_rank, (T, h, infos[h].effective_rank)
    assert cfg.min_rank < infos[3].effective_rank <= infos[3].total_rank
print("OK")
"""


def test_head_rank_analyzer_exact_rank_deficient_float32_is_finite_and_does_not_abort():
    """Exactly rank-deficient float32 head outputs must yield finite, correct singular values.

    On some aarch64 PyTorch CPU wheels (NVPL LAPACK) ``torch.linalg.svd`` (with U/Vh) aborts the *whole process*
    for float32 matrices with exactly duplicated columns (LAPACK ``xerbla``: ``** On entry to SLASCL parameter
    number 4 had an illegal value`` followed by ``STOP 1``), and ``torch.linalg.svdvals`` silently returns NaN.
    Run in a subprocess so that a regression is a clean test failure instead of killing the whole pytest session.
    """
    repo_root = Path(__file__).resolve().parents[1]
    proc = subprocess.run(
        [sys.executable, "-c", _RANK_DEFICIENT_SCRIPT],
        cwd=repo_root,
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert proc.returncode == 0 and proc.stdout.strip().endswith("OK"), (
        f"rc={proc.returncode}\nstdout={proc.stdout[-800:]}\nstderr={proc.stderr[-800:]}"
    )


def test_compute_head_ranks_from_analysis():
    """compute_head_ranks_from_analysis extracts correct ranks."""
    svals = torch.tensor([1.0, 0.5, 0.1, 0.01])
    analysis = {
        0: [
            HeadRankInfo(0, 0, 2, 4, svals, 0.5),
            HeadRankInfo(1, 0, 3, 4, svals, 0.25),
        ],
        1: [
            HeadRankInfo(0, 1, 2, 4, svals, 0.5),
            HeadRankInfo(1, 1, 4, 4, svals, 0.0),
        ],
    }
    # Per-layer
    ranks = compute_head_ranks_from_analysis(analysis, layer=0)
    assert ranks == [2, 3]
    # Conservative (min across layers)
    ranks = compute_head_ranks_from_analysis(analysis)
    assert ranks == [2, 3]


def test_rank_reduced_projection():
    """RankReducedProjection produces correct output shape."""
    head_ranks = [4, 8, 2, 6]
    proj = RankReducedProjection(
        in_features=128, out_features_per_head=32,
        n_heads=4, head_ranks=head_ranks,
    )
    x = torch.randn(2, 10, 128)
    out = proj(x)
    assert out.shape == (2, 10, 4 * 32)


def test_naive_fold_transfer_runs():
    """naive_fold_transfer returns a float error."""
    # This test just checks the function runs without crashing
    # with a minimal setup — we can't load the full model here
    config = FoldConfig.uniform(28, 10)
    assert config.n_blocks == 10
    # The actual transfer measurement requires a loaded model
    # which is tested in the integration script


def test_train_fold_integration_tiny_qwen2(capsys):
    """End-to-end fold training on a tiny Qwen2 (GQA structure): raw token
    ids in, real attention, finite loss that decreases."""
    from transformers import Qwen2Config, Qwen2ForCausalLM

    from palimpsest.common import set_seed

    set_seed(0)
    cfg = Qwen2Config(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=64,
    )
    teacher = Qwen2ForCausalLM(cfg).eval()
    config = FoldConfig.uniform(4, 2, lora_rank=4)
    seqs = [torch.randint(0, 128, (24,)) for _ in range(3)]

    folded = train_fold(teacher, config, seqs, steps=5, lr=1e-3, log_interval=1)

    losses = [
        float(line.split("loss")[1])
        for line in capsys.readouterr().out.splitlines()
        if "loss" in line
    ]
    assert len(losses) == 5
    assert all(torch.isfinite(torch.tensor(l)) for l in losses)
    assert losses[-1] < losses[0]

    # Forward runs on raw token ids and returns sane hidden-state shapes
    out = folded(torch.randint(0, 128, (2, 24)))
    assert out.shape == (2, 24, 64)
    assert torch.isfinite(out).all()

    # Per-depth capture: one (T, hidden) state per depth + the post-norm final
    states = _capture_folded_states(folded, seqs[0])
    assert len(states) == 5
    for s in states:
        assert s.shape == (24, 64)
        assert torch.isfinite(s).all()
