"""Native HorizonKV tests for Meta Muse Glimmer (`muse_glimmer`) and high-GQA L4 scaling."""

from __future__ import annotations

from pathlib import Path

import pytest


def _require_muse_glimmer():
    mlx_core = pytest.importorskip("mlx.core")
    if not mlx_core.metal.is_available():
        pytest.skip("Metal GPU unavailable")
    muse_mod = pytest.importorskip("mlx_lm.models.muse_glimmer")
    return mlx_core, muse_mod.Model, muse_mod.ModelArgs


def _make_tiny_glimmer(
    Model, ModelArgs, *, n_q: int = 4, n_kv: int = 2, n_layers: int = 4, model_type: str = "muse_glimmer"
):
    args = ModelArgs(
        model_type=model_type,
        hidden_size=128,
        num_hidden_layers=n_layers,
        intermediate_size=256,
        num_attention_heads=n_q,
        num_key_value_heads=n_kv,
        head_dim=32,
        vocab_size=256,
        sliding_window=32,
        qk_scale_factor=3.87,
        tie_word_embeddings=True,
    )
    return Model(args)


def test_muse_glimmer_native_attach_prefill_decode_and_session_parity(tmp_path: Path) -> None:
    mx, Model, ModelArgs = _require_muse_glimmer()

    import horizonkv
    from horizonkv.gqa_cache import HorizonGQACache
    from mlx_lm.models.cache import RotatingKVCache

    mx.random.seed(11)

    model = _make_tiny_glimmer(Model, ModelArgs, n_q=4, n_kv=2, model_type="muse_glimmer_text")
    mx.eval(model.parameters())

    assert horizonkv.detect_architecture(model) == "gqa"

    prefix_ids = mx.array([[int((i * 19 + 5) % 256) for i in range(96)]], dtype=mx.int32)
    step_ids = [mx.array([[int((i * 29 + 7) % 256)]], dtype=mx.int32) for i in range(4)]

    # 1. Stock MuseGlimmer baseline
    stock_cache = model.make_cache()
    stock_prefill = model(prefix_ids, cache=stock_cache)[:, -1:, :]
    mx.eval(stock_prefill)
    stock_steps = []
    for tok in step_ids:
        lg = model(tok, cache=stock_cache)
        mx.eval(lg)
        stock_steps.append(lg)

    # 2. Native horizonkv.attach + horizonkv.prefill
    horizonkv.attach(
        model,
        nvme_dir=tmp_path / "live_l4",
        hot_window=32,
        l2_slots=16,
        l4_frac=1.0,
        value_residual=True,
        cold_quant="int8",
        sector_align=True,
    )
    assert model._horizonkv_info["family"] == "gqa"
    assert model._horizonkv_info["muse_glimmer"] is True
    assert model._horizonkv_info["patched_layers"] == 1
    # Standard GQA ratio (n_rep=2 <= 8) keeps historical defaults
    assert model._horizonkv_info["top_tokens"] == 256
    assert model._horizonkv_info["box_top_blocks"] == 48
    assert model._horizonkv_info["refresh_interval"] == 16

    hkv_cache = model.make_cache()
    assert isinstance(hkv_cache[0], RotatingKVCache)
    assert isinstance(hkv_cache[1], RotatingKVCache)
    assert isinstance(hkv_cache[2], RotatingKVCache)
    assert isinstance(hkv_cache[3], HorizonGQACache)

    hkv_prefill = horizonkv.prefill(model, prefix_ids, hkv_cache, mode="layerwise", q_chunk=32)
    mx.eval(hkv_prefill)
    prefill_diff = float(mx.max(mx.abs(stock_prefill - hkv_prefill)).item())
    assert prefill_diff < 1e-2, f"Prefill logits diverged: max_abs_diff={prefill_diff}"

    # 3. Save/reload session and check 4 decode steps match stock
    sess_dir = tmp_path / "saved_session"
    horizonkv.save_session(hkv_cache, sess_dir)
    horizonkv.close_cache(hkv_cache)

    reloaded = horizonkv.load_session(sess_dir)
    try:
        for idx, (tok, ref_lg) in enumerate(zip(step_ids, stock_steps, strict=True)):
            lg = model(tok, cache=reloaded)
            mx.eval(lg)
            diff = float(mx.max(mx.abs(ref_lg - lg)).item())
            assert diff < 0.15, f"Decode step {idx} diverged: max_abs_diff={diff}"
            assert int(mx.argmax(ref_lg[0, -1]).item()) == int(mx.argmax(lg[0, -1]).item())
    finally:
        horizonkv.close_cache(reloaded)


def test_unknown_gated_attention_with_glimmer_shapes_is_rejected() -> None:
    nn = pytest.importorskip("mlx.nn")
    from horizonkv.gqa_cache import is_supported_gqa_attention

    # Same projection shapes as Glimmer, but this model uses learned Q/K norms.
    attn = nn.Module()
    attn.layer_type = "full_attention"
    attn.n_heads, attn.n_kv_heads, attn.head_dim = 4, 2, 32
    attn.eps, attn.qk_scale_factor = 1e-5, 3.87
    attn.q_proj = nn.Linear(128, 128)
    attn.k_proj = nn.Linear(128, 64)
    attn.v_proj = nn.Linear(128, 64)
    attn.o_proj = nn.Linear(128, 128)
    attn.gate_proj = nn.Linear(128, 128)
    attn.q_norm = nn.RMSNorm(32)
    attn.k_norm = nn.RMSNorm(32)

    assert not is_supported_gqa_attention(attn)


def test_high_gqa_auto_scales_l4_retrieval_defaults(tmp_path: Path) -> None:
    mx, Model, ModelArgs = _require_muse_glimmer()

    import horizonkv
    from horizonkv.gqa_cache import HorizonGQACache

    mx.random.seed(13)

    # 16:1 GQA (32Q : 2KV) like Muse-Glimmer-1.5-30B
    model = _make_tiny_glimmer(Model, ModelArgs, n_q=32, n_kv=2)
    mx.eval(model.parameters())

    horizonkv.attach(model, nvme_dir=tmp_path / "live_l4", hot_window=32, l4_frac=1.0)
    assert model._horizonkv_info["top_tokens"] == 1536
    assert model._horizonkv_info["box_top_blocks"] == 128
    assert model._horizonkv_info["refresh_interval"] == 4

    caches = model.make_cache()
    try:
        hc = caches[3]
        assert isinstance(hc, HorizonGQACache)
        assert hc.cfg.l4_cfg is not None
        assert hc.cfg.l4_cfg.top_tokens == 1536
        assert hc.cfg.l4_cfg.box_top_blocks == 128
        assert hc.cfg.l4_cfg.refresh_interval == 4
    finally:
        horizonkv.close_cache(caches)


@pytest.mark.parametrize(
    "options, expected_summary, enabled_layers",
    [
        ({}, (1536, 128, 4), {7}),
        ({"l4_frac": 0.0}, (None, None, None), set()),
        ({"l4_frac": 1.0}, (None, None, None), {3, 7}),
        ({"l4_frac": 1.0, "box_top_blocks": 64, "refresh_interval": 0}, (None, 64, 1), {3, 7}),
    ],
)
def test_mixed_gqa_retrieval_metadata_matches_caches(options, expected_summary, enabled_layers) -> None:
    _, Model, ModelArgs = _require_muse_glimmer()
    import horizonkv

    # Full layers 3 and 7 share two KV heads but have 16 and 32 query heads.
    model = _make_tiny_glimmer(Model, ModelArgs, n_q=16, n_layers=8)
    model.layers[7].self_attn = _make_tiny_glimmer(Model, ModelArgs, n_q=32).layers[3].self_attn
    horizonkv.attach(model, **options)
    info = model._horizonkv_info
    keys = ("top_tokens", "box_top_blocks", "refresh_interval")
    assert tuple(info[key] for key in keys) == expected_summary

    caches = model.make_cache()
    try:
        per_layer = info["retrieval_by_layer"]
        assert set(per_layer) == {3, 7}
        assert {li for li, row in per_layer.items() if row["enabled"]} == enabled_layers
        assert per_layer[3]["top_tokens"] == 256
        assert per_layer[7]["top_tokens"] == 1536
        for li in (3, 7):
            cfg = caches[li].cfg.l4_cfg
            assert per_layer[li]["enabled"] == cfg.enabled
            assert tuple(per_layer[li][key] for key in keys) == tuple(getattr(cfg, key) for key in keys)
    finally:
        horizonkv.close_cache(caches)
