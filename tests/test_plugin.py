"""Unit tests for vLLM plugin entry point (`vllm.general_plugins`) and `_libs.find_lib`."""
import os
import tempfile
import tomllib
import unittest
from pathlib import Path
from unittest import mock

from yuzuri_1cat import _finder, _libs, plugin


class TestVllmPlugin(unittest.TestCase):
    def setUp(self):
        self._had_finder = _finder.FINDER is not None
        _finder.reset()

    def tearDown(self):
        _finder.reset()
        if self._had_finder:
            _finder.install()

    def test_pyproject_declares_vllm_general_plugin_entry_point(self):
        repo_root = Path(__file__).resolve().parents[1]
        pyproject = repo_root / "pyproject.toml"
        self.assertTrue(pyproject.exists(), "pyproject.toml must exist at repo root")
        data = tomllib.loads(pyproject.read_text(encoding="utf-8"))
        eps = data.get("project", {}).get("entry-points", {}).get("vllm.general_plugins", {})
        self.assertEqual(eps.get("llm_fold12"), "yuzuri_1cat.plugin:register")
        # Ensure sitecustomize.py is NOT packaged as a top-level module in wheels
        pkg_find = data.get("tool", {}).get("setuptools", {}).get("packages", {}).get("find", {})
        self.assertEqual(pkg_find.get("include"), ["yuzuri_1cat*", "llm_fold12*"])

    def test_register_installs_finder_idempotently(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("YUZURI_1CAT", None)
            plugin.register()
            first = _finder.FINDER
            self.assertIsNotNone(first)
            plugin.register()
            self.assertIs(_finder.FINDER, first)

    def test_register_respects_explicit_opt_out(self):
        with mock.patch.dict(os.environ, {"YUZURI_1CAT": "0"}, clear=False):
            plugin.register()
            self.assertIsNone(_finder.FINDER)

    def test_find_lib_prefers_env_var_override(self):
        with tempfile.TemporaryDirectory() as td:
            fake = os.path.join(td, "libfake_p12.so")
            Path(fake).write_bytes(b"")
            with mock.patch.dict(os.environ, {"TEST_P12_FAKE_LIB": fake}, clear=False):
                self.assertEqual(_libs.find_lib("nonexistent_xyz.so", ("TEST_P12_FAKE_LIB",)), fake)
            self.assertIsNone(_libs.find_lib("nonexistent_xyz.so", ("TEST_P12_FAKE_LIB",)))


if __name__ == "__main__":
    unittest.main()
