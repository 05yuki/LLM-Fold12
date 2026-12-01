"""Scale logical block_size before physical page padding in hybrid KV unification.

In 1Cat-vLLM 1.5.4, unify_kv_cache_spec_page_size() only increases block_size
when max_page_size % layer_page_size == 0. For per-token-head quantized KV
(e.g. int8_per_token_head on Gemma 4 31B: SWA 33,280 B/block vs Global
16,512 B/block), the tiny scale metadata makes the ratio non-integral
(33280 % 16512 != 0), causing vLLM to skip block_size scaling and pad every
Global block by >100% (wasting half of GPU KV cache capacity).

This hook scales AttentionSpec.block_size by the largest power-of-2 factor
<= max_page_size // layer_page_size (keeping block_size a power-of-2 kernel
multiple) before applying page_size_padded = max_page_size. On Gemma 4 31B
with int8_per_token_head, this doubles GPU KV capacity from ~100K to ~210K
tokens at UTIL=0.93 (~241K at UTIL=0.95) with <0.8% padding overhead.
"""
from dataclasses import replace

from yuzuri_1cat import _features, _finder, _seam

HOOK = "hybrid_kv_page_scale"
_features.register(
    HOOK,
    optional=_features.OPT,
    group="kv_cache",
    what="scale hybrid KV block_size by power-of-2 before page_size_padded to avoid 2x+ padding waste",
)


def _scale_spec(spec, max_page_size: int, attn_spec_cls):
    if (
        isinstance(spec, attn_spec_cls)
        and spec.page_size_bytes < max_page_size
        and max_page_size % spec.page_size_bytes != 0
    ):
        ratio = max_page_size // spec.page_size_bytes
        scale = 1 << (ratio.bit_length() - 1)
        if scale > 1:
            cand = spec.copy_with_new_block_size(spec.block_size * scale)
            if cand.page_size_bytes <= max_page_size:
                return replace(cand, page_size_padded=max_page_size)
    return spec


def _hook(m) -> None:
    if not hasattr(m, "unify_kv_cache_spec_page_size"):
        return

    def _make_wrap(orig):
        def unify_kv_cache_spec_page_size(kv_cache_spec, vllm_config=None):
            compact = getattr(m, "_compact_sm70_hybrid_sliding_window_pages", None)
            if compact is not None:
                kv_cache_spec = compact(kv_cache_spec, vllm_config)
            page_sizes = {layer.page_size_bytes for layer in kv_cache_spec.values()}
            if len(page_sizes) <= 1:
                return kv_cache_spec
            max_page_size = max(page_sizes)
            pre = {
                name: _scale_spec(spec, max_page_size, m.AttentionSpec)
                for name, spec in kv_cache_spec.items()
            }
            return orig(pre, vllm_config)

        return unify_kv_cache_spec_page_size

    _seam.wrap(
        m,
        "unify_kv_cache_spec_page_size",
        ["kv_cache_spec", "vllm_config"],
        _make_wrap,
    )


def _hook_planning(m) -> None:
    """Upstream vLLM main: unify_kv_cache_spec_page_size(layer_configs) in kv_cache_planning."""
    if not hasattr(m, "unify_kv_cache_spec_page_size"):
        return

    def _make_wrap(orig):
        def unify_kv_cache_spec_page_size(layer_configs):
            page_sizes = {lc.spec.page_size_bytes for lc in layer_configs.values()}
            if len(page_sizes) <= 1:
                return layer_configs
            max_page_size = max(page_sizes)
            pre = {
                name: replace(lc, spec=_scale_spec(lc.spec, max_page_size, m.AttentionSpec))
                for name, lc in layer_configs.items()
            }
            return orig(pre)

        return unify_kv_cache_spec_page_size

    _seam.wrap(
        m,
        "unify_kv_cache_spec_page_size",
        ["layer_configs"],
        _make_wrap,
    )


_finder.after_import("vllm.v1.core.kv_cache_utils", _hook, hook_name=HOOK)
_finder.after_import("vllm.v1.core.kv_cache_planning", _hook_planning, hook_name=HOOK)
