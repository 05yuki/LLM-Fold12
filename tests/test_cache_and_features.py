"""CPU-only regression tests for p12 cache validation, _features.note(), and Vulkan 2D dispatch."""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

from yuzuri_1cat import _features, _p12_cache
from yuzuri_1cat.hooks import p12_cache_skip


class P12CacheValidationTests(unittest.TestCase):
    def test_empty_or_unpaired_bin_files_do_not_trigger_cache_skip(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            # 80 empty .bin files with no .json manifests must NOT pass validation
            for i in range(40):
                (d / f"moe_r0_L{i}_w13.bin").write_bytes(b"")
                (d / f"moe_r0_L{i}_w2.bin").write_bytes(b"")
            for i in range(4):
                (d / f"ple_shard{i}.bin").write_bytes(b"")

            with mock.patch.dict(os.environ, {"YUZURI_1CAT_P12_CACHE_DIR": td}):
                has_ple, has_moe = p12_cache_skip._rank_has_full_cache()
            self.assertFalse(has_ple)
            self.assertFalse(has_moe)

    def test_valid_cache_passes_and_model_mismatch_rejects(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            payload = b"\x01\x02\x03\x04"
            for i in range(4):
                bin_p = d / f"ple_shard{i}.bin"
                meta_p = d / f"ple_shard{i}.json"
                bin_p.write_bytes(payload)
                meta_p.write_text(
                    json.dumps(
                        {
                            "version": _p12_cache.FORMAT_VERSION,
                            "model_id": "model-A",
                            "total_bytes": len(payload),
                            "meta": {},
                            "tensors": [
                                {"name": "sm", "none": False, "dtype": "uint8", "shape": [4], "offset": 0, "nbytes": 4}
                            ],
                        }
                    ),
                    encoding="utf-8",
                )

            with mock.patch.dict(os.environ, {"YUZURI_1CAT_P12_CACHE_DIR": td, "YUZURI_1CAT_MODEL_ID": "model-A"}):
                has_ple, _ = p12_cache_skip._rank_has_full_cache()
            self.assertTrue(has_ple)

            with mock.patch.dict(os.environ, {"YUZURI_1CAT_P12_CACHE_DIR": td, "YUZURI_1CAT_MODEL_ID": "model-B"}):
                has_ple_mismatch, _ = p12_cache_skip._rank_has_full_cache()
            self.assertFalse(has_ple_mismatch)


class FeaturesNoteTests(unittest.TestCase):
    def test_on_then_tree_preserves_tree_note(self):
        _features.reset()
        try:
            _features.register("demo_hook", optional=_features.OPT, what="demo")
            _features.note("demo_hook", "on")
            _features.note("demo_hook", "tree")
            status, text = _features._STATE["demo_hook"]
            self.assertEqual(status, "on")
            self.assertIn("part of it is the tree's own", text)
        finally:
            _features.reset()


class VulkanDispatch2DTests(unittest.TestCase):
    def test_dispatch_2d_splits_over_65535(self):
        import importlib.util
        import types

        if importlib.util.find_spec("numpy") is None:
            self.skipTest("numpy not installed")
        stubbed_wgpu = "wgpu" not in sys.modules and importlib.util.find_spec("wgpu") is None
        if stubbed_wgpu:
            sys.modules["wgpu"] = types.ModuleType("wgpu")
        try:
            p = Path(__file__).resolve().parents[1] / "vulkan" / "p12_vulkan.py"
            spec = importlib.util.spec_from_file_location("p12_vulkan_dispatch_test", p)
            assert spec and spec.loader
            mod = importlib.util.module_from_spec(spec)
            sys.modules[spec.name] = mod
            spec.loader.exec_module(mod)
        finally:
            sys.modules.pop("p12_vulkan_dispatch_test", None)
            if stubbed_wgpu:
                sys.modules.pop("wgpu", None)

        self.assertEqual(mod._dispatch_2d(1024), (1024, 1))
        self.assertEqual(mod._dispatch_2d(65535), (65535, 1))
        wx, wy = mod._dispatch_2d(152064)
        self.assertLessEqual(wx, 65535)
        self.assertLessEqual(wy, 65535)
        self.assertGreaterEqual(wx * wy, 152064)


if __name__ == "__main__":
    unittest.main()
