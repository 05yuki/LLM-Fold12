"""Built-in runtime hooks for LLM-Fold12 (model-agnostic & GPU-agnostic p12 runtime)."""
from yuzuri_1cat.hooks import (  # noqa: F401
    compile_cache_factors,
    cpu_overflow_kv,
    gemma4_config_compat,
    qwen4_config_compat,
    hybrid_kv_page_scale,
    p12_linear,
    p12_moe,
    p12_kv,
    p12_ple,
    p12_embed_uva,
    on_demand_vision,
    sm70_fp8_decode,
    sm70_moe_inplace_compile,
    triton_decode_segments,
    triton_gemm_prefill,
)
