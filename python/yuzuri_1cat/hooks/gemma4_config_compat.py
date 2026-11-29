"""Gemma 4 config and MTP compatibility under transformers 5.22+.

If 1Cat-vLLM already handles allow_global_per_layer_attribute_access in get_config(),
the config hook reports 'tree' and leaves upstream untouched.
"""
from yuzuri_1cat import _features, _finder, _seam

HOOK = "gemma4_config_compat"
_features.register(
    HOOK,
    optional=_features.OPT,
    group="compat",
    what="expose Gemma 4 per-layer head_dim/kv_heads on global config for transformers 5.22+",
)


def _fix(config):
    for c in (config, getattr(config, "text_config", None)):
        if c is not None and hasattr(type(c), "allow_global_per_layer_attribute_access"):
            c.allow_global_per_layer_attribute_access = True
            types = getattr(c, "layer_types", None) or []
            if "full_attention" in types:
                layer_cfg = c.per_layer_config[list(types).index("full_attention")]
                for old, new in (
                    ("global_head_dim", "head_dim"),
                    ("num_global_key_value_heads", "num_key_value_heads"),
                ):
                    if not hasattr(c, old):
                        setattr(c, old, getattr(layer_cfg, new))
    return config


def _hook(m) -> None:
    def _make(orig):
        def get_config(*a, **k):
            return _fix(orig(*a, **k))

        return get_config

    _seam.wrap(
        m,
        "get_config",
        ["model", "trust_remote_code", "..."],
        _make,
        adds=("allow_global_per_layer_attribute_access",),
    )


def _hook_gemma4_mtp(m) -> None:
    cls = getattr(m, "Gemma4MTP", None)
    if cls is None or not hasattr(cls, "get_top_tokens"):
        return
    import inspect

    sig = inspect.signature(cls.get_top_tokens)
    if "spec_step_idx" in sig.parameters:
        return

    def _make(orig):
        def get_top_tokens(self, hidden_states, spec_step_idx=0):
            if getattr(self, "masked_embedding", None) is not None:
                return orig(self, hidden_states)
            logits = self.compute_logits(hidden_states, spec_step_idx=spec_step_idx)
            return logits.argmax(dim=-1)

        return get_top_tokens

    _seam.wrap(cls, "get_top_tokens", ["self", "hidden_states"], _make)


_finder.after_import("vllm.transformers_utils.config", _hook, hook_name=HOOK)
_finder.after_import("vllm.model_executor.models.gemma4_mtp", _hook_gemma4_mtp, hook_name=HOOK)
