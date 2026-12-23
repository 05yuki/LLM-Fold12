import os
import tempfile
import unittest

from yuzuri_1cat.hooks.compile_cache_factors import env_factors, source_digest


class TestCompileCacheFactors(unittest.TestCase):
    def test_parts_are_in_and_paths_are_out(self):
        env = {"YUZURI_1CAT": "1", "YUZURI_1CAT_P12_LINEAR": "1", "YUZURI_1CAT_P12_LIB": "/x/libp12_v2.so",
               "YUZURI_1CAT_RUN_DIR": "/tmp/run-1", "VLLM_CACHE_ROOT": "/c", "HOME": "/h"}
        self.assertEqual(env_factors(env), {"YUZURI_1CAT": "1", "YUZURI_1CAT_P12_LINEAR": "1"})

    def test_a_part_switched_changes_the_factors(self):
        a = env_factors({"YUZURI_1CAT": "1", "YUZURI_1CAT_P12_MOE": "0"})
        b = env_factors({"YUZURI_1CAT": "1", "YUZURI_1CAT_P12_MOE": "1"})
        self.assertNotEqual(a, b)

    def test_p12_and_fold12_env_vars_included(self):
        env = {
            "P12_MIN_WEIGHTS": "1048576",
            "P12_GEMV_MAX": "4",
            "LLM_FOLD12": "1",
            "LLM_FOLD12_LIB_DIR": "/tmp/libs",
            "G31_GEMM_ATTN": "1",
        }
        self.assertEqual(
            env_factors(env),
            {"G31_GEMM_ATTN": "1", "LLM_FOLD12": "1", "P12_GEMV_MAX": "4", "P12_MIN_WEIGHTS": "1048576"},
        )

    def test_digest_follows_the_sources(self):
        with tempfile.TemporaryDirectory() as d:
            open(os.path.join(d, "a.py"), "w").write("x = 1\n")
            one = source_digest(d)
            self.assertEqual(one, source_digest(d))
            open(os.path.join(d, "a.py"), "w").write("x = 2\n")
            self.assertNotEqual(one, source_digest(d))
            open(os.path.join(d, "note.txt"), "w").write("not code\n")
            two = source_digest(d)
            open(os.path.join(d, "note.txt"), "w").write("still not code\n")
            self.assertEqual(two, source_digest(d))


if __name__ == "__main__":
    unittest.main()
