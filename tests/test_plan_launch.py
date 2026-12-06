import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tools"))
import plan_launch as pl


class TestPlanLaunch(unittest.TestCase):
    def _run_plan(self, model_info, *, gpus=None, host_mem=(78.0, 70.0), tp=4, ctx=131072, mtp=0):
        gpus = gpus or [(16.0, 15.76)] * tp
        with tempfile.TemporaryDirectory() as d:
            with mock.patch.object(pl, "_inspect_model", return_value=model_info), \
                 mock.patch.object(pl, "_query_gpus", return_value=gpus), \
                 mock.patch.object(pl, "_query_host_mem_gib", return_value=host_mem):
                return pl.plan(d, tp=tp, max_model_len=ctx, mtp=mtp)

    def test_large_dense_high_dim_lowers_util_bt_and_kb_automatically(self):
        dense_d512 = {
            "cats": {"gpu_core": 54.5, "embed": 2.6, "ple": 0.0, "mtp": 0.0, "visual": 0.0},
            "num_layers": 60, "full_layers": 10, "swa_layers": 50, "mtp_kv_layers": 0,
            "hidden_size": 5376, "intermediate_size": 21504, "moe_intermediate_size": 0,
            "is_moe": False, "q_heads": 32, "kv_heads": 16, "global_kv_heads": 4,
            "head_dim": 256, "global_head_dim": 512, "sliding_window": 1024,
            "tie_word_embeddings": True, "has_vision": False, "has_ple": False,
            "has_mtp": False, "has_qsa": False, "has_hybrid": False,
            "indexer_kv_heads": 0, "indexer_head_dim": 0, "indexer_compress_ratio": 1,
            "has_custom_code": False, "has_compat_chat_template": False,
        }
        r = self._run_plan(dense_d512, ctx=86016, mtp=0)
        self.assertLessEqual(r["gpu_memory_utilization"], 0.87)
        self.assertEqual(r["max_num_batched_tokens"], 1024)
        self.assertEqual(r["gemm_attn_kb"], 512)
        self.assertFalse(r["p12_embed_uva"])
        self.assertEqual(r["cpu_overflow_gib"], 0.0)

    def test_qsa_auto_switches_to_overflow_at_512k_and_keeps_32k_on_gpu(self):
        qsa_moe = {
            "cats": {"gpu_core": 64.28, "embed": 0.95, "ple": 38.19, "mtp": 1.6, "visual": 0.0},
            "num_layers": 40, "full_layers": 10, "swa_layers": 0, "mtp_kv_layers": 1,
            "hidden_size": 2048, "intermediate_size": 0, "moe_intermediate_size": 512,
            "is_moe": True, "q_heads": 16, "kv_heads": 2, "global_kv_heads": 2,
            "head_dim": 256, "global_head_dim": 256, "sliding_window": 0,
            "tie_word_embeddings": False, "has_vision": False, "has_ple": True,
            "has_mtp": True, "has_qsa": True, "has_hybrid": True,
            "indexer_kv_heads": 1, "indexer_head_dim": 128, "indexer_compress_ratio": 4,
            "has_custom_code": True, "has_compat_chat_template": True,
        }
        r32 = self._run_plan(qsa_moe, ctx=32768, mtp=3)
        r512 = self._run_plan(qsa_moe, ctx=524288, mtp=3)
        self.assertEqual(r32["cpu_overflow_gib"], 0.0)
        self.assertEqual(r32["gpu_memory_utilization"], 0.90)
        self.assertEqual(r32["max_num_batched_tokens"], 2048)
        self.assertTrue(r32["p12_embed_uva"])
        self.assertGreater(r512["cpu_overflow_gib"], 5.0)
        self.assertEqual(r512["qsa_stage_mib"], 200)
        self.assertEqual(r512["max_num_batched_tokens"], 2048)

    def test_util_never_exceeds_live_free_vram_when_gpu_partially_occupied(self):
        moe_26b = {
            "cats": {"gpu_core": 45.6, "embed": 1.38, "ple": 0.0, "mtp": 0.0, "visual": 0.0},
            "num_layers": 30, "full_layers": 5, "swa_layers": 25, "mtp_kv_layers": 0,
            "hidden_size": 2816, "intermediate_size": 2112, "moe_intermediate_size": 704,
            "is_moe": True, "q_heads": 16, "kv_heads": 8, "global_kv_heads": 2,
            "head_dim": 256, "global_head_dim": 512, "sliding_window": 1024,
            "tie_word_embeddings": True, "has_vision": False, "has_ple": False,
            "has_mtp": False, "has_qsa": False, "has_hybrid": False,
            "indexer_kv_heads": 0, "indexer_head_dim": 0, "indexer_compress_ratio": 1,
            "has_custom_code": False, "has_compat_chat_template": False,
        }
        r_clean = self._run_plan(moe_26b, gpus=[(16.0, 15.76)] * 4, ctx=131072)
        r_busy = self._run_plan(moe_26b, gpus=[(16.0, 14.0)] * 4, ctx=131072)
        self.assertLess(r_busy["gpu_memory_utilization"], r_clean["gpu_memory_utilization"])
        self.assertLess(r_busy["gpu_memory_utilization"] * 16.0, 14.0)


    def test_vllm_cache_root_never_redirects_to_ntfs(self):
        moe_26b = {
            "cats": {"gpu_core": 45.6, "embed": 1.38, "ple": 0.0, "mtp": 0.0, "visual": 0.0},
            "num_layers": 30, "full_layers": 5, "swa_layers": 25, "mtp_kv_layers": 0,
            "hidden_size": 2816, "intermediate_size": 2112, "moe_intermediate_size": 704,
            "is_moe": True, "q_heads": 16, "kv_heads": 8, "global_kv_heads": 2,
            "head_dim": 256, "global_head_dim": 512, "sliding_window": 1024,
            "tie_word_embeddings": True, "has_vision": False, "has_ple": False,
            "has_mtp": False, "has_qsa": False, "has_hybrid": False,
            "indexer_kv_heads": 0, "indexer_head_dim": 0, "indexer_compress_ratio": 1,
            "has_custom_code": False, "has_compat_chat_template": False,
        }
        import shutil as _shutil
        from collections import namedtuple
        DU = namedtuple("usage", "total used free")
        low_root = DU(200 << 30, 190 << 30, 10 << 30)
        with mock.patch.object(_shutil, "disk_usage", return_value=low_root):
            with mock.patch.object(pl, "_fs_type_for_path", return_value="ntfs3"):
                r_ntfs = self._run_plan(moe_26b, ctx=32768)
            with mock.patch.object(pl, "_fs_type_for_path", return_value="ext4"):
                r_ext4 = self._run_plan(moe_26b, ctx=32768)
        self.assertIsNone(r_ntfs["vllm_cache_root"])
        self.assertIsNotNone(r_ext4["vllm_cache_root"])


    def test_fs_type_for_path_parses_proc_mounts(self):
        fake_mounts = (
            "/dev/sda2 / ext4 rw,relatime 0 0\n"
            "/dev/nvme0n1p2 /media/yuki/82D0E962D0E95D43 ntfs3 rw,relatime 0 0\n"
        )
        with mock.patch("builtins.open", mock.mock_open(read_data=fake_mounts)):
            self.assertEqual(pl._fs_type_for_path(Path("/media/yuki/82D0E962D0E95D43/LLMmodels")), "ntfs3")
            self.assertEqual(pl._fs_type_for_path(Path("/home/yuki/models")), "ext4")


    def test_qsa_1m_plans_full_overflow_on_78g_host(self):
        qsa_moe = {
            "cats": {"gpu_core": 64.28, "embed": 0.95, "ple": 38.19, "mtp": 1.60, "visual": 0.83},
            "num_layers": 40, "full_layers": 10, "swa_layers": 0, "mtp_kv_layers": 1,
            "hidden_size": 2048, "intermediate_size": 0, "moe_intermediate_size": 512,
            "is_moe": True, "q_heads": 16, "kv_heads": 2, "global_kv_heads": 2,
            "head_dim": 256, "global_head_dim": 256, "sliding_window": 0,
            "tie_word_embeddings": False, "has_vision": True, "has_ple": True,
            "has_mtp": True, "has_qsa": True, "has_hybrid": True,
            "indexer_kv_heads": 1, "indexer_head_dim": 128, "indexer_compress_ratio": 4,
            "has_custom_code": True, "has_compat_chat_template": True,
        }
        r1m = self._run_plan(qsa_moe, host_mem=(78.2, 69.2), tp=4, ctx=1048576, mtp=3)
        self.assertGreater(r1m["cpu_overflow_gib"], 11.5)
        self.assertGreaterEqual(r1m["gpu_memory_utilization"], 0.92)


if __name__ == "__main__":
    unittest.main()
