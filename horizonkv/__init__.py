"""HorizonKV: O(1)-VRAM & O(1)-Host-RAM attention with O(T) NVMe Direct-I/O L4 for frozen Transformers, MoEs, and MLAs."""

__version__ = "0.9.0"

from horizonkv.crypto import (
    L4_ENCRYPTION_SCHEME,
    L4CryptoUnavailableError,
    L4IntegrityError,
    L4LayerCipher,
    L4SessionCipher,
    L4ShreddedError,
    generate_l4_key,
    key_from_env,
    normalize_l4_key,
)
from horizonkv.direct_io import (
    SECTOR_SIZE,
    AsyncDirectPrefetcher,
    DirectIOFile,
    DirectIOScheduler,
    coalesce_spans,
    supports_o_direct,
)
from horizonkv.eps_attention import (
    CertifiedEpsResult,
    accumulate_value_residual,
    allocate_adaptive_head_blocks,
    certified_eps_exact_attention,
    moment_box_dtype,
    pack_moment_boxes,
    score_moment_boxes,
)
from horizonkv.handoff import (
    compare_session_handoff,
    compute_layer_schema_hash,
    compute_model_fingerprint,
    model_fingerprint_bytes32,
    normalize_model_fingerprint,
    require_session_model_fingerprint,
    validate_session_handoff,
)
from horizonkv.kv_folding import (
    FoldedKVBlock,
    LogicalSpan,
    SpanTombstoneRegistry,
    fold_kv_log_mass,
    folded_attention,
)
from horizonkv.native import (
    native_available,
    native_eps_available,
    native_info,
    native_radix_available,
    native_wht_available,
)
from horizonkv.qbox import (
    BrowSAPackingPlan,
    ClusteredBallBoxIndex,
    PackedVariableKeyChunks,
    browsa_count_fetched_pages,
    browsa_pack_chunk_order,
    browsa_score_chunks_numpy,
    browsa_worst_case_distance_matrix,
    build_clustered_ball_box_index,
    pack_variable_key_chunks,
    select_candidate_mla_sboxes_chunk,
)
from horizonkv.qwen4_handoff import (
    Qwen4HandoffWriter,
    pack_qwen4_sboxes,
    quantize_qwen4_kv_blocks,
)
from horizonkv.radix import (
    RadixColdStore,
    RadixNodePin,
    RadixNodeRecord,
    RecurrentResumePlan,
    pack_xq_int8_index,
    radix_chain_key,
    radix_chain_pages,
    radix_root_key,
    score_xq_bounds,
)
from horizonkv.zipback import (
    LUT12Codec,
    ZipBackEntry,
    ZipBackHostTier,
    ZipBackStats,
    pack_bf16_tensor_lut12,
    unpack_bf16_tensor_lut12,
)
from horizonkv.wht_quant import (
    CenteredWHTBank,
    HorizonWHTColdArchive,
    rht_forward,
    rht_forward_any,
    rht_inverse,
    wht_any_record_bytes,
    wht_dequantize,
    wht_dequantize_any,
    wht_dim_chunks,
    wht_quantize,
    wht_quantize_any,
    wht_record_bytes,
    wht_score_keys,
)

__all__: list[str] = [
    "__version__",
    "L4_ENCRYPTION_SCHEME",
    "L4SessionCipher",
    "L4LayerCipher",
    "L4IntegrityError",
    "L4ShreddedError",
    "L4CryptoUnavailableError",
    "generate_l4_key",
    "normalize_l4_key",
    "key_from_env",
    "SECTOR_SIZE",
    "DirectIOFile",
    "AsyncDirectPrefetcher",
    "DirectIOScheduler",
    "coalesce_spans",
    "supports_o_direct",
    "native_available",
    "native_info",
    "native_radix_available",
    "native_wht_available",
    "native_eps_available",
    "moment_box_dtype",
    "pack_moment_boxes",
    "score_moment_boxes",
    "accumulate_value_residual",
    "CertifiedEpsResult",
    "certified_eps_exact_attention",
    "allocate_adaptive_head_blocks",
    "FoldedKVBlock",
    "fold_kv_log_mass",
    "folded_attention",
    "LogicalSpan",
    "SpanTombstoneRegistry",
    "rht_forward",
    "rht_forward_any",
    "rht_inverse",
    "wht_dim_chunks",
    "wht_record_bytes",
    "wht_any_record_bytes",
    "wht_quantize",
    "wht_quantize_any",
    "wht_dequantize",
    "wht_dequantize_any",
    "wht_score_keys",
    "CenteredWHTBank",
    "HorizonWHTColdArchive",
    "compute_model_fingerprint",
    "normalize_model_fingerprint",
    "model_fingerprint_bytes32",
    "compute_layer_schema_hash",
    "require_session_model_fingerprint",
    "validate_session_handoff",
    "compare_session_handoff",
    "Qwen4HandoffWriter",
    "quantize_qwen4_kv_blocks",
    "pack_qwen4_sboxes",
    "RadixColdStore",
    "RadixNodePin",
    "RadixNodeRecord",
    "RecurrentResumePlan",
    "radix_root_key",
    "radix_chain_key",
    "radix_chain_pages",
    "pack_xq_int8_index",
    "score_xq_bounds",
    "ClusteredBallBoxIndex",
    "build_clustered_ball_box_index",
    "select_candidate_mla_sboxes_chunk",
    "PackedVariableKeyChunks",
    "BrowSAPackingPlan",
    "pack_variable_key_chunks",
    "browsa_score_chunks_numpy",
    "browsa_worst_case_distance_matrix",
    "browsa_pack_chunk_order",
    "browsa_count_fetched_pages",
    "LUT12Codec",
    "ZipBackEntry",
    "ZipBackStats",
    "ZipBackHostTier",
    "pack_bf16_tensor_lut12",
    "unpack_bf16_tensor_lut12",
]

try:
    from horizonkv.attach import (
        attach,
        cache_stats,
        close_cache,
        detect_architecture,
        load_session,
        prefill,
        save_session,
    )
    from horizonkv.delta_softmax import (
        HorizonDeltaSoftmaxAttention,
        HorizonDeltaSoftmaxL4Cache,
        delta_softmax_cache_stats,
        is_delta_softmax_qwen35_attention,
        load_delta_softmax_session,
        make_delta_softmax_horizonkv_cache,
        patch_delta_softmax_with_horizonkv,
        save_delta_softmax_session,
    )
    from horizonkv.gqa_cache import (
        HorizonGQAAttention,
        HorizonGQACache,
        load_gqa_session,
        prefill_gqa_layerwise_l4,
        save_gqa_session,
    )
    from horizonkv.mla import (
        HorizonMLAAttention,
        HorizonMLACache,
        load_mla_session,
        mla_absorbed_attention,
        patch_mla_with_horizonkv,
        prefill_mla_layerwise_l4,
        save_mla_session,
    )
    from palimpsest.mlx_x0.qwen4_hkv import (
        prefill_qwen4_layerwise_l4,
        register_qwen4_mlx as register_qwen4,
    )
    # Auto-register Qwen4 model aliases (qwen4_moe / qwen4_moe_text -> qwen4_exp) when mlx_lm is present
    # so the documented Python quickstart (`import horizonkv; from mlx_lm import load; load(...)`) works directly.
    try:
        register_qwen4()
    except Exception:
        pass
    _HAS_MLX = True
    __all__.extend([
        "attach",
        "prefill",
        "cache_stats",
        "close_cache",
        "detect_architecture",
        "register_qwen4",
        "save_session",
        "load_session",
        "save_gqa_session",
        "load_gqa_session",
        "prefill_gqa_layerwise_l4",
        "save_mla_session",
        "load_mla_session",
        "prefill_mla_layerwise_l4",
        "prefill_qwen4_layerwise_l4",
        "HorizonMLACache",
        "HorizonMLAAttention",
        "HorizonGQACache",
        "HorizonGQAAttention",
        "HorizonDeltaSoftmaxAttention",
        "HorizonDeltaSoftmaxL4Cache",
        "is_delta_softmax_qwen35_attention",
        "patch_delta_softmax_with_horizonkv",
        "make_delta_softmax_horizonkv_cache",
        "save_delta_softmax_session",
        "load_delta_softmax_session",
        "delta_softmax_cache_stats",
        "mla_absorbed_attention",
        "patch_mla_with_horizonkv",
    ])
except ImportError:
    _HAS_MLX = False

try:
    from horizonkv.flash_decode_cuda import (
        flash_decode_int8_cuda,
        flash_decode_int8_reference,
        has_native_flash_decode_ext,
        select_wavefit_batch_splits,
        select_wavefit_split_k,
    )
    from horizonkv.torch_mla import (
        TorchHorizonMLAAttention,
        TorchHorizonMLACache,
        TorchHorizonMLASession,
        is_hf_deepseek_mla,
        prefill_torch_mla_layerwise_l4,
        torch_mla_absorbed_attention,
        wrap_hf_deepseek_mla,
    )
    _HAS_TORCH_MLA = True
    __all__.extend([
        "TorchHorizonMLACache",
        "TorchHorizonMLASession",
        "TorchHorizonMLAAttention",
        "torch_mla_absorbed_attention",
        "prefill_torch_mla_layerwise_l4",
        "is_hf_deepseek_mla",
        "wrap_hf_deepseek_mla",
        "flash_decode_int8_cuda",
        "flash_decode_int8_reference",
        "has_native_flash_decode_ext",
        "select_wavefit_batch_splits",
        "select_wavefit_split_k",
    ])
except ImportError:
    _HAS_TORCH_MLA = False

try:
    from horizonkv.vllm_connector import (
        HorizonConnectorMetadata,
        HorizonKVConnector,
        HorizonKVConnectorConfig,
        SessionRegistry,
    )
    _HAS_VLLM_CONNECTOR = True
    __all__.extend([
        "HorizonKVConnector",
        "HorizonKVConnectorConfig",
        "HorizonConnectorMetadata",
        "SessionRegistry",
    ])
except ImportError:
    _HAS_VLLM_CONNECTOR = False

_HAS_TORCH = _HAS_TORCH_MLA or _HAS_VLLM_CONNECTOR
