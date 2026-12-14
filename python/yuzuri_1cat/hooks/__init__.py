"""Built-in runtime hooks for LLM-Fold12 (model-agnostic & GPU-agnostic p12 runtime)."""
from yuzuri_1cat.hooks import (  # noqa: F401
    compile_cache_factors,
    cpu_overflow_kv,
    gemma4_config_compat,
    qwen4_config_compat,
    qsa_sm70_head_pad,
    hybrid_kv_page_scale,
    p12_linear,
    p12_moe,
    p12_kv,
    p12_ple,
    p12_cache_skip,
    p12_embed_uva,
    on_demand_vision,
    vmm_lend,
    sm70_fp8_decode,
    sm70_moe_inplace_compile,
    triton_decode_segments,
    triton_gemm_prefill,
)
from yuzuri_1cat import _features as _features_mod

_features_mod.arm()
