"""Tests for Qwen4-35B-A3B (qwen4_moe -> qwen4_exp) compatibility shim."""
from __future__ import annotations

import types
import unittest

from yuzuri_1cat.hooks import qwen4_config_compat


class TestQwen4ConfigCompat(unittest.TestCase):
    def test_config_registry_aliases_when_absent(self):
        mod = types.ModuleType("mock_vllm_config")
        mod._CONFIG_REGISTRY = {
            "qwen4_exp": "Qwen4ExpConfig",
            "qwen4_exp_text": "Qwen4ExpTextConfig",
        }
        qwen4_config_compat._hook_config(mod)
        self.assertEqual(mod._CONFIG_REGISTRY["qwen4_moe"], "Qwen4ExpConfig")
        self.assertEqual(mod._CONFIG_REGISTRY["qwen4_moe_text"], "Qwen4ExpTextConfig")

    def test_config_registry_respects_upstream_when_present(self):
        mod = types.ModuleType("mock_vllm_config_upstream")
        mod._CONFIG_REGISTRY = {
            "qwen4_exp": "Qwen4ExpConfig",
            "qwen4_moe": "NativeQwen4MoeConfig",
        }
        qwen4_config_compat._hook_config(mod)
        self.assertEqual(mod._CONFIG_REGISTRY["qwen4_moe"], "NativeQwen4MoeConfig")

    def test_model_registry_aliases_when_absent(self):
        registered = {}

        class _MockRegistry:
            @staticmethod
            def get_supported_archs():
                return [
                    "Qwen4ExpForConditionalGeneration",
                    "Qwen4ExpForCausalLM",
                    "Qwen4ExpMTP",
                ]

            @staticmethod
            def register_model(name, target):
                registered[name] = target

        mod = types.ModuleType("mock_vllm_registry")
        mod.ModelRegistry = _MockRegistry
        qwen4_config_compat._hook_registry(mod)
        self.assertEqual(
            registered["Qwen4MoeForConditionalGeneration"],
            "vllm.models.qwen4_exp:Qwen4ExpForConditionalGeneration",
        )
        self.assertEqual(
            registered["Qwen4MoeForCausalLM"],
            "vllm.models.qwen4_exp:Qwen4ExpForCausalLM",
        )
        self.assertEqual(
            registered["Qwen4MoeMTP"],
            "vllm.models.qwen4_exp:Qwen4ExpMTP",
        )

    def test_model_registry_respects_upstream_when_present(self):
        registered = {}

        class _MockRegistry:
            @staticmethod
            def get_supported_archs():
                return [
                    "Qwen4ExpForConditionalGeneration",
                    "Qwen4MoeForConditionalGeneration",
                ]

            @staticmethod
            def register_model(name, target):
                registered[name] = target

        mod = types.ModuleType("mock_vllm_registry_upstream")
        mod.ModelRegistry = _MockRegistry
        qwen4_config_compat._hook_registry(mod)
        self.assertEqual(registered, {})


if __name__ == "__main__":
    unittest.main()
