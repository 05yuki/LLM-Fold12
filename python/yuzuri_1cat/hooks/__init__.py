"""Built-in runtime hooks for v100-p12-bf16 (model-agnostic SM70 BF16 runtime)."""
from yuzuri_1cat.hooks import (  # noqa: F401
    cpu_overflow_kv,
    gemma4_config_compat,
    hybrid_kv_page_scale,
    p12_linear,
    p12_moe,
    p12_kv,
    sm70_fp8_decode,
    triton_decode_segments,
    triton_gemm_prefill,
)
