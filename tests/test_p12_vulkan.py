import os
import sys
import unittest
import importlib.util

if any(importlib.util.find_spec(pkg) is None for pkg in ("numpy", "wgpu")):
    if (os.environ.get("KOYORI_REQUIRE_LAVAPIPE") or os.environ.get("FOLD12_REQUIRE_LAVAPIPE")) or (os.environ.get("KOYORI_GPU_BENCH") or os.environ.get("FOLD12_GPU_BENCH")) == "1":
        raise ImportError("Vulkan tests require numpy and wgpu")
    raise unittest.SkipTest("Vulkan tests require numpy and wgpu")

import numpy as np
import wgpu

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "vulkan"))
from p12_vulkan import (
    P12VulkanRuntime, _unpack_grid,
    bf16_u16_to_f32,
    f32_to_bf16_u16,
    pack_bf16_p12,
)


def make_llm_weights(rows: int, cols: int, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    w = rng.normal(0.0, 0.02, size=(rows, cols)).astype(np.float32)
    # Inject rare extreme outliers (escapes) and exact zeros / -0.0
    w[0, 0] = 0.0
    w[0, 1] = -0.0
    w[1, 3] = 1e-20  # low exponent escape
    w[2, 7] = 1e20   # high exponent escape
    u16 = f32_to_bf16_u16(w)
    # Bimodal dead row at exp=3 (like Qwen3.5-35B-A3B)
    if rows > 4:
        u16[4, :] = np.uint16((3 << 7) | 0x15)
    return u16


class TestP12Vulkan(unittest.TestCase):
    def _run_suite(self, rt: P12VulkanRuntime, label: str):
        # 1. Bit-exact unpack on LLM-like weights with escapes, zeros, -0.0, bimodal exp=3
        w = make_llm_weights(256, 512, seed=123)
        expected = w.copy()
        expected[expected == np.uint16(0x8000)] = np.uint16(0x0000)

        p = pack_bf16_p12(w)
        unpacked = rt.unpack(p)
        mismatches = int(np.count_nonzero(unpacked != expected))
        self.assertEqual(mismatches, 0, f"[{label}] bit mismatches: {mismatches}")

        # 2. Compression ratio check (~24.9% saved)
        saving_pct = (1.0 - p.nbytes_p12 / p.nbytes_bf16) * 100.0
        self.assertGreater(saving_pct, 24.0, f"[{label}] unexpected saving {saving_pct:.2f}%")

        # 3. Fused p12 GEMV vs exact FP32 reference and bf16 GEMV
        rng = np.random.default_rng(999)
        x = rng.normal(0.0, 1.0, size=(512,)).astype(np.float32)
        ref = bf16_u16_to_f32(expected) @ x
        y_p12, _ = rt.gemv_p12(p, x)
        y_bf16, _ = rt.gemv_bf16(expected, x)

        max_err_p12 = float(np.max(np.abs(y_p12 - ref)))
        max_err_bf16 = float(np.max(np.abs(y_bf16 - ref)))
        max_diff_vk = float(np.max(np.abs(y_p12 - y_bf16)))
        print(
            f"[{label} | {rt.info['device']}] unpack_mismatches=0 "
            f"saving={saving_pct:.2f}% nnz={p.nnz} "
            f"gemv_err_vs_ref={max_err_p12:.2e} (bf16={max_err_bf16:.2e}, p12_vs_bf16={max_diff_vk:.2e})"
        )
        self.assertLess(max_err_p12, 1e-4)
        self.assertLess(max_diff_vk, 1e-4)

        # 4. Fused p12 GEMM (TM=4 tiled) across non-multiple & multiple batch sizes
        w_f32 = bf16_u16_to_f32(expected)
        for m_dim in (1, 3, 7, 16):
            X = rng.normal(0.0, 1.0, size=(m_dim, 512)).astype(np.float32)
            Y_ref = X @ w_f32.T
            Y_p12, _ = rt.gemm_p12(p, X)
            err = float(np.max(np.abs(Y_p12 - Y_ref)))
            self.assertLess(err, 1e-4, f"[{label}] GEMM M={m_dim} err={err}")

    def test_dispatch_boundary(self):
        self.assertEqual(_unpack_grid(65535 * 64, 65535), (65535, 1, 1))
        self.assertEqual(_unpack_grid(8192 * 4096 // 8, 65535), (32768, 2, 1))
        with self.assertRaises(ValueError):
            _unpack_grid(65, 1)

    def test_reject_partial_reduction(self):
        from unittest.mock import Mock
        rt = Mock()
        rt.gemv_p12.return_value = (np.arange(1, 6) * 256, 0)
        self.assertFalse(P12VulkanRuntime._check_subgroup_math(rt))

    def _check_widths(self, rt):
        for cols in (8, 16, 24, 40):
            with self.subTest(cols=cols):
                w = np.arange(5 * cols, dtype=np.float32).reshape(5, cols)
                words = f32_to_bf16_u16(w)
                packed = pack_bf16_p12(words)
                x = np.arange(3 * cols, dtype=np.float32).reshape(3, cols) % 7
                np.testing.assert_array_equal(rt.gemv_p12(packed, x[0])[0], w @ x[0])
                np.testing.assert_array_equal(rt.gemm_p12(packed, x)[0], x @ w.T)
                np.testing.assert_array_equal(rt.unpack(packed), words)
                self.assertEqual(packed.cols, cols)
                with self.assertRaises(ValueError):
                    rt.gemv_p12(packed, x[0, :-1])

    def test_lavapipe_cpu_emulator(self):
        if not (os.environ.get("KOYORI_REQUIRE_LAVAPIPE") or os.environ.get("FOLD12_REQUIRE_LAVAPIPE")) and not any(
            a.info["adapter_type"] == "CPU" and a.info["backend_type"] == "Vulkan"
            for a in wgpu.gpu.enumerate_adapters_sync()
        ):
            self.skipTest("No Vulkan CPU adapter")
        rt = P12VulkanRuntime("cpu")
        # Force both dense and CSR passes across Y, with a final-row escape.
        rt._unpack_limit = 3
        words = np.full((257, 8), 0x3f80, dtype=np.uint16)
        words[-1, -1] = 1
        np.testing.assert_array_equal(rt.unpack(pack_bf16_p12(words)), words)
        rt._unpack_limit = 17
        self._run_suite(rt, "LAVAPIPE-CPU")
        self._check_widths(rt)

    @unittest.skipUnless((os.environ.get("KOYORI_GPU_BENCH") or os.environ.get("FOLD12_GPU_BENCH")) == "1", "opt-in GPU benchmark")
    def test_vulkan_discrete_gpu_and_bench(self):
        if not any(a.info["adapter_type"] in ("DiscreteGPU", "IntegratedGPU")
                   and a.info["backend_type"] in ("Vulkan", "Metal")
                   for a in wgpu.gpu.enumerate_adapters_sync()):
            self.skipTest("No Vulkan or Metal GPU")
        rt = P12VulkanRuntime("gpu")
        self._run_suite(rt, rt.info["backend_type"])
        self._check_widths(rt)

        # Realistic LLM linear layer benchmark: [8192, 4096] (64 MiB BF16 -> 48 MiB P12)
        rows, cols = 8192, 4096
        w = make_llm_weights(rows, cols, seed=7)
        w[w == np.uint16(0x8000)] = np.uint16(0x0000)
        p = pack_bf16_p12(w)
        x = np.random.default_rng(7).normal(0.0, 1.0, size=(cols,)).astype(np.float32)

        np.testing.assert_array_equal(rt.unpack(p), w)
        y_bf16, ms_bf16 = rt.gemv_bf16(w, x, iters=100, warmup=20)
        y_p12, ms_p12 = rt.gemv_p12(p, x, iters=100, warmup=20)
        diff = float(np.max(np.abs(y_p12 - y_bf16)))
        self.assertLess(diff, 1e-3)

        bw_bf16 = (p.nbytes_bf16 / 1e9) / (ms_bf16 / 1e3)
        bw_eff_p12 = (p.nbytes_bf16 / 1e9) / (ms_p12 / 1e3)
        bw_raw_p12 = (p.nbytes_p12 / 1e9) / (ms_p12 / 1e3)
        print(
            f"[BENCH {rows}x{cols} on {rt.info['device']}] "
            f"BF16={ms_bf16:.3f} ms ({bw_bf16:.1f} GB/s) | "
            f"P12={ms_p12:.3f} ms (eff {bw_eff_p12:.1f} GB/s, raw {bw_raw_p12:.1f} GB/s) | "
            f"speedup={ms_bf16 / ms_p12:.2f}x | max_diff={diff:.2e}"
        )


        # Batch GEMM benchmark (M=16, 8192x4096)
        X16 = np.random.default_rng(11).normal(0.0, 1.0, size=(16, cols)).astype(np.float32)
        Y16, ms_gemm16 = rt.gemm_p12(p, X16, iters=50, warmup=10)
        tflops = (2.0 * 16 * rows * cols / 1e12) / (ms_gemm16 / 1e3)
        print(
            f"[BENCH GEMM M=16 {rows}x{cols} on {rt.info['device']}] "
            f"P12={ms_gemm16:.3f} ms ({tflops:.2f} TFLOP/s)"
        )

if __name__ == "__main__":
    unittest.main(verbosity=2)
