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
