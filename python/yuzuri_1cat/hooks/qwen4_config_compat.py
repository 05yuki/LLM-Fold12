"""Qwen4-35B-A3B (qwen4_moe / Qwen4MoeForConditionalGeneration) compatibility shim.

Maps `qwen4_moe` / `qwen4_moe_text` config types and `Qwen4Moe*` architecture
names onto vLLM / 1Cat-vLLM's existing `qwen4_exp` implementation when the
upstream tree has not yet added the final `qwen4_moe` aliases. If upstream
already registers `qwen4_moe` / `Qwen4MoeForConditionalGeneration`, this hook
leaves upstream untouched.
"""
from __future__ import annotations

from yuzuri_1cat import _features, _finder, _seam

HOOK = "qwen4_config_compat"
_features.register(
    HOOK,
    optional=_features.OPT,
    group="compat",
    what="alias qwen4_moe / Qwen4MoeForConditionalGeneration to qwen4_exp when absent upstream",
)


def _hook_config(m) -> None:
    reg = getattr(m, "_CONFIG_REGISTRY", None)
    if not isinstance(reg, dict):
        return
    if "qwen4_exp" not in reg:
        return
    if "qwen4_moe" in reg:
        _features.note(HOOK, "tree", "qwen4_moe already in _CONFIG_REGISTRY")
        return
    reg["qwen4_moe"] = dict.__getitem__(reg, "qwen4_exp")
    if "qwen4_exp_text" in reg and "qwen4_moe_text" not in reg:
        reg["qwen4_moe_text"] = dict.__getitem__(reg, "qwen4_exp_text")
    # Also normalize qwen4_moe -> qwen4_exp on loaded configs so SpeculativeConfig MTP
    # (which checks hf_config.model_type in {"qwen4_exp", "qwen4_exp_text"}) works natively.
    if hasattr(m, "get_config") and not getattr(m.get_config, "_yuzuri_qwen4_wrapped", False):
        orig_get_config = m.get_config

        def _get_config_qwen4(*a, **k):
            cfg = orig_get_config(*a, **k)
            if getattr(cfg, "model_type", None) == "qwen4_moe":
                cfg.model_type = "qwen4_exp"
                tc = getattr(cfg, "text_config", None)
                if getattr(tc, "model_type", None) == "qwen4_moe_text":
                    tc.model_type = "qwen4_exp_text"
            return cfg

        _get_config_qwen4._yuzuri_qwen4_wrapped = True
        m.get_config = _get_config_qwen4


def _hook_registry(m) -> None:
    model_registry = getattr(m, "ModelRegistry", None)
    if model_registry is None:
        return
    supported = set(model_registry.get_supported_archs())
    if "Qwen4MoeForConditionalGeneration" in supported:
        _features.note(HOOK, "tree", "Qwen4MoeForConditionalGeneration already registered")
        return

    aliases = (
        ("Qwen4MoeForConditionalGeneration", "Qwen4ExpForConditionalGeneration", "vllm.models.qwen4_exp"),
        ("Qwen4MoeForCausalLM", "Qwen4ExpForCausalLM", "vllm.models.qwen4_exp"),
        ("Qwen4MoeMTP", "Qwen4ExpMTP", "vllm.models.qwen4_exp"),
    )
    for alias_name, target_cls, mod_name in aliases:
        if target_cls in supported and alias_name not in supported:
            model_registry.register_model(alias_name, f"{mod_name}:{target_cls}")


_finder.after_import("vllm.transformers_utils.config", _hook_config, hook_name=HOOK)
_finder.after_import("vllm.model_executor.models.registry", _hook_registry, hook_name=HOOK)


def _hook_qwen4_exp_config(m) -> None:
    cls = getattr(m, "Qwen4ExpConfig", None)
    if cls is None or getattr(cls, "_yuzuri_qwen4_mtp_wrapped", False):
        return
    orig_init = cls.__init__

    def _init(self, *a, **k):
        orig_init(self, *a, **k)
        if getattr(self, "model_type", None) == "qwen4_moe":
            self.model_type = "qwen4_exp"
        tc = getattr(self, "text_config", None)
        if getattr(tc, "model_type", None) == "qwen4_moe_text":
            tc.model_type = "qwen4_exp_text"
        if not hasattr(self, "image_token_index") and hasattr(self, "image_token_id"):
            self.image_token_index = self.image_token_id

    cls.__init__ = _init
    cls._yuzuri_qwen4_mtp_wrapped = True


_finder.after_import("vllm.models.qwen4_exp.config", _hook_qwen4_exp_config, hook_name=HOOK)


class _DynamoSafeNoopCtx:
    def __enter__(self):
        return None

    def __exit__(self, exc_type, exc, tb):
        return False


def _hook_qwen4_exp_mtp(m) -> None:
    fn = getattr(m, "hc_prefill_sequence_parallel_context", None)
    if fn is None or getattr(fn, "_yuzuri_dynamo_wrapped", False):
        return

    def _safe_ctx(enabled: bool):
        if not enabled:
            return _DynamoSafeNoopCtx()
        return fn(enabled)

    _safe_ctx._yuzuri_dynamo_wrapped = True
    m.hc_prefill_sequence_parallel_context = _safe_ctx


_finder.after_import("vllm.models.qwen4_exp.nvidia.sm70_hcx", _hook_qwen4_exp_mtp, hook_name=HOOK)
_finder.after_import("vllm.models.qwen4_exp.nvidia.mtp", _hook_qwen4_exp_mtp, hook_name=HOOK)
