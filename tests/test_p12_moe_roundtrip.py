"""Bit-exact roundtrip and CUDA kernel verification tests for p12_moe (MoE experts).

Exercises production `p12_moe.pack_moe_gpu()` and `csrc/libp12_moe.so`:
- Bit-exact BF16 reconstruction via CUDA `p12_moe_unpack_bf16_u16` (0 mismatches, -0.0 -> +0.0)
- Decode fused MoE GEMV `p12_moe_fwd_h16` (M=1 and M=4, both GeGLU and SwiGLU)
- Prefill batched `torch.ops.p12.moe` (M=64, argsort + range unpack + torch.bmm)
"""
import ctypes
import unittest


def _gpu_and_moe_lib_available() -> tuple[bool, str]:
    try:
        import torch
    except Exception as e:
        return False, f"torch not installed ({e})"
    if not torch.cuda.is_available():
        return False, "no CUDA GPU available"
    try:
        from yuzuri_1cat.hooks import p12_moe

        path = p12_moe._find_lib_path()
        lib = ctypes.CDLL(path)
        if not hasattr(lib, "p12_moe_unpack_bf16_u16"):
            return False, f"{path} missing p12_moe_unpack_bf16_u16 (rebuild with ./setup.sh)"
        return True, path
    except Exception as e:
        return False, f"libp12_moe.so unavailable ({e})"


_HAS_GPU, _GPU_REASON = _gpu_and_moe_lib_available()


class TestP12MoeFormatSpecCPU(unittest.TestCase):
    """Pure-CPU bit-exact verification of per-expert Top-15 LUT + CSR escape format (runs in CI without GPU)."""

    def test_dispatch_shared_experts_across_vllm_generations(self):
        """_dispatch_shared_experts handles vLLM 0.34+ nn.Module, 1Cat 1.5.x .apply, and plain callables."""
        from yuzuri_1cat.hooks.p12_moe import _dispatch_shared_experts

        # 1. Legacy 1Cat-vLLM / older vLLM non-Module SharedExperts with .apply(x, order)
        calls = []

        class LegacyShared:
            def _determine_shared_experts_order(self, x):
                return "MK_INTERNAL_OVERLAPPED"

            def apply(self, x, order):
                calls.append(("apply", x, order))

        res = _dispatch_shared_experts(LegacyShared(), "inp", 10, order_enum="ORD")
        self.assertEqual(res, 10)
        self.assertEqual(calls, [("apply", "inp", "ORD")])

        # 2. Plain callable (no .apply) adds output directly
        res2 = _dispatch_shared_experts(lambda x: x * 2, 5, 10, order_enum="ORD")
        self.assertEqual(res2, 20)

        # 3. vLLM 0.34+ torch.nn.Module SharedExperts (has nn.Module.apply(fn), must call __call__(x, order))
        try:
            import torch
        except ImportError:
            return

        mod_calls = []

        class Vllm034Shared(torch.nn.Module):
            def _determine_shared_experts_order(self, x):
                return "MK_INTERNAL_OVERLAPPED"

            def forward(self, x, order):
                mod_calls.append(("forward", x, order))

        res3 = _dispatch_shared_experts(Vllm034Shared(), "inp2", 10, order_enum="ORD2")
        self.assertEqual(res3, 10)
        self.assertEqual(mod_calls, [("forward", "inp2", "ORD2")])

        # 4. Plain torch.nn.Module shared expert without _determine_shared_experts_order must not hit nn.Module.apply
        class PlainModuleShared(torch.nn.Module):
            def forward(self, x):
                return x + 3

        res4 = _dispatch_shared_experts(PlainModuleShared(), 7, 10, order_enum="ORD2")
        self.assertEqual(res4, 20)

    def test_per_expert_bimodal_and_outlier_roundtrip_bit_exact(self):
        import struct

        def f32_to_bf16_u16(x: float) -> int:
            u = struct.unpack("<I", struct.pack("<f", x))[0]
            u = (u + 0x7FFF + ((u >> 16) & 1)) & 0xFFFFFFFF
            return (u >> 16) & 0xFFFF

        E, R, C = 4, 16, 32
        # Build per-expert weights with bimodal exp=3 dead rows, -0.0, +0.0, and 1e-20 / 1e8 outliers
        experts = []
        for e in range(E):
            rows = []
            for r in range(R):
                row = []
                for c in range(C):
                    if r < R // 2:
                        # Dead row at BF16 exp=3
                        row.append((3 << 7) | ((e + r + c) & 0x7F))
                    else:
                        row.append(f32_to_bf16_u16(((r * 7 + c * 3 + e) % 19 - 9) * 0.05))
                rows.append(row)
            rows[0][0] = 0x8000  # -0.0
            rows[0][1] = 0x0000  # +0.0
            rows[1][2] = f32_to_bf16_u16(1e-20)
            rows[1][3] = f32_to_bf16_u16(-1e8)
            experts.append(rows)

        mismatches = 0
        for e in range(E):
            hist = [0] * 256
            for r in range(R):
                for u in experts[e][r]:
                    if u not in (0, 0x8000):
                        hist[(u >> 7) & 0xFF] += 1
            top15 = sorted(range(1, 255), key=lambda x: hist[x], reverse=True)[:15]
            inv = {exp: idx for idx, exp in enumerate(top15)}
            sm = [[0] * C for _ in range(R)]
            ex = [[0] * (C // 2) for _ in range(R)]
            escapes = [[] for _ in range(R)]
            for r in range(R):
                for c in range(0, C, 2):
                    u0, u1 = experts[e][r][c], experts[e][r][c + 1]
                    c0 = inv.get((u0 >> 7) & 0xFF, 15) if u0 not in (0, 0x8000) else 15
                    c1 = inv.get((u1 >> 7) & 0xFF, 15) if u1 not in (0, 0x8000) else 15
                    sm[r][c] = 0 if c0 == 15 else (((u0 >> 8) & 0x80) | (u0 & 0x7F))
                    sm[r][c + 1] = 0 if c1 == 15 else (((u1 >> 8) & 0x80) | (u1 & 0x7F))
                    ex[r][c >> 1] = c0 | (c1 << 4)
                    if u0 not in (0, 0x8000) and c0 == 15:
                        escapes[r].append((c, u0))
                    if u1 not in (0, 0x8000) and c1 == 15:
                        escapes[r].append((c + 1, u1))
            # Decode and verify 0 bit mismatches (-0.0 normalized to +0.0)
            for r in range(R):
                rec = [0] * C
                for c in range(0, C, 2):
                    eb = ex[r][c >> 1]
                    for k, code in ((0, eb & 0xF), (1, (eb >> 4) & 0xF)):
                        if code != 15:
                            b = sm[r][c + k]
                            rec[c + k] = ((b & 0x80) << 8) | (top15[code] << 7) | (b & 0x7F)
                for col, u_val in escapes[r]:
                    rec[col] = u_val
                exp_row = [0 if u == 0x8000 else u for u in experts[e][r]]
                mismatches += sum(1 for a, b in zip(rec, exp_row) if a != b)
        self.assertEqual(mismatches, 0)


@unittest.skipUnless(_HAS_GPU, f"GPU p12_moe test skipped: {_GPU_REASON}")
class TestP12MoeProductionCUDA(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        from yuzuri_1cat.hooks import p12_moe

        cls.torch = torch
        cls.p12_moe = p12_moe
        p12_moe._ensure_custom_op()
        cls.dev = torch.device("cuda:0")
        cls.lib = ctypes.CDLL(p12_moe._find_lib_path())
        cls.lib.p12_moe_unpack_bf16_u16.restype = None
        cls.lib.p12_moe_unpack_bf16_u16.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
        ]

    def _make_bf16_experts(self, E: int, R: int, C: int, seed: int = 31):
        torch = self.torch
        g = torch.Generator(device="cpu").manual_seed(seed)
        w = (torch.randn((E, R, C), generator=g, dtype=torch.float32) * 0.05).to(torch.bfloat16)
        u = w.view(torch.int16).clone()
        u[0, 0, :8] = 0x0000
        u[1, 0, :8] = -0x8000  # 0x8000 (-0.0) in signed int16
        w = u.view(torch.bfloat16)
        w[2, 0, :8] = torch.tensor(
            [1e-12, -1e-12, 1e-20, -1e-20, 1e4, -1e4, 1e8, -1e8], dtype=torch.bfloat16
        )
        return w

    def test_gpu_pack_moe_and_cuda_decode_bit_exact(self):
        torch = self.torch
        E, R, C = 16, 128, 256
        w_cpu = self._make_bf16_experts(E, R, C, seed=41)
        p = self.p12_moe.pack_moe_gpu(w_cpu, self.dev)

        out_u16 = torch.empty((E, R, C), dtype=torch.uint16, device=self.dev)
        stream = torch.cuda.current_stream(self.dev).cuda_stream
        self.lib.p12_moe_unpack_bf16_u16(
            p["sm"].data_ptr(), p["ex"].data_ptr(), p["rowptr"].data_ptr(),
            p["ecol"].data_ptr(), p["ev"].data_ptr(), p["exp_luts"].data_ptr(),
            out_u16.data_ptr(), E, R, C, stream,
        )
        torch.cuda.synchronize(self.dev)

        orig_i32 = w_cpu.view(torch.int16).to(self.dev, dtype=torch.int32) & 0xFFFF
        out_i32 = out_u16.view(torch.int16).to(torch.int32) & 0xFFFF
        expected_i32 = torch.where(orig_i32 == 0x8000, torch.zeros_like(orig_i32), orig_i32)
        mismatches = int((out_i32 != expected_i32).sum().item())
        self.assertEqual(mismatches, 0, f"Found {mismatches} bit mismatches in p12_moe unpack")
        self.assertGreater(p["n_esc"], 0)

    def test_gpu_moe_decode_and_prefill_match_bf16_fp32_ref(self):
        torch = self.torch
        E, H, N, K = 16, 256, 64, 4
        w13 = (torch.randn((E, 2 * N, H), dtype=torch.float32) * 0.05).to(torch.bfloat16)
        w2 = (torch.randn((E, H, N), dtype=torch.float32) * 0.05).to(torch.bfloat16)
        w13[0, 0, :4] = torch.tensor([1e-12, -1e-12, 3.0, -3.0], dtype=torch.bfloat16)
        w2[0, 0, :4] = torch.tensor([1e-12, -1e-12, 2.5, -2.5], dtype=torch.bfloat16)
        p13 = self.p12_moe.pack_moe_gpu(w13, self.dev)
        p2 = self.p12_moe.pack_moe_gpu(w2, self.dev)
        w13_f = w13.to(self.dev, dtype=torch.float32)
        w2_f = w2.to(self.dev, dtype=torch.float32)

        for act_type in (0, 1):
            for M in (1, 4, 32):
                x = torch.randn((M, H), device=self.dev, dtype=torch.float16) * 0.5
                ids = torch.randint(0, E, (M, K), device=self.dev, dtype=torch.int32)
                wts = torch.softmax(torch.randn((M, K), device=self.dev, dtype=torch.float32), dim=-1)
                y = torch.ops.p12.moe(
                    x, ids, wts,
                    p13["sm"], p13["ex"], p13["rowptr"], p13["ecol"], p13["ev"], p13["exp_luts"],
                    p2["sm"], p2["ex"], p2["rowptr"], p2["ecol"], p2["ev"], p2["exp_luts"],
                    E, H, N, act_type,
                )
                torch.cuda.synchronize(self.dev)
                ref = torch.zeros((M, H), device=self.dev, dtype=torch.float32)
                for m in range(M):
                    for k in range(K):
                        e = int(ids[m, k].item())
                        gu = torch.nn.functional.linear(x[m].float(), w13_f[e])
                        g, u = gu[:N], gu[N:]
                        act = (
                            torch.nn.functional.gelu(g, approximate="tanh") * u
                            if act_type == 0
                            else torch.nn.functional.silu(g) * u
                        )
                        ref[m] += torch.nn.functional.linear(act, w2_f[e]) * wts[m, k]
                max_err = (y.float() - ref.to(torch.float16).float()).abs().max().item()
                self.assertLess(max_err, 5e-3, f"p12_moe act={act_type} M={M} max_err={max_err}")

    def test_gpu_moe_bf16_decode_and_range_unpack(self):
        """Native BF16 MoE decode kernel (p12_moe_fwd_bf16) and range unpack (p12_moe_unpack_range_bf16)."""
        torch = self.torch
        E, H, N, K = 16, 256, 64, 4
        w13 = (torch.randn((E, 2 * N, H), dtype=torch.float32) * 0.05).to(torch.bfloat16)
        w2 = (torch.randn((E, H, N), dtype=torch.float32) * 0.05).to(torch.bfloat16)
        w13[0, 0, :4] = torch.tensor([1e-12, -1e-12, 3.0, -3.0], dtype=torch.bfloat16)
        w2[0, 0, :4] = torch.tensor([1e-12, -1e-12, 2.5, -2.5], dtype=torch.bfloat16)
        p13 = self.p12_moe.pack_moe_gpu(w13, self.dev)
        p2 = self.p12_moe.pack_moe_gpu(w2, self.dev)
        w13_f = w13.to(self.dev, dtype=torch.float32)
        w2_f = w2.to(self.dev, dtype=torch.float32)

        for act_type in (0, 1):
            for M in (1, 4):
                x = (torch.randn((M, H), device=self.dev, dtype=torch.float32) * 0.5).to(torch.bfloat16)
                ids = torch.randint(0, E, (M, K), device=self.dev, dtype=torch.int32)
                wts = torch.softmax(torch.randn((M, K), device=self.dev, dtype=torch.float32), dim=-1)
                y = torch.ops.p12.moe(
                    x, ids, wts,
                    p13["sm"], p13["ex"], p13["rowptr"], p13["ecol"], p13["ev"], p13["exp_luts"],
                    p2["sm"], p2["ex"], p2["rowptr"], p2["ecol"], p2["ev"], p2["exp_luts"],
                    E, H, N, act_type,
                )
                torch.cuda.synchronize(self.dev)
                self.assertEqual(y.dtype, torch.bfloat16)
                ref = torch.zeros((M, H), device=self.dev, dtype=torch.float32)
                for m in range(M):
                    for k in range(K):
                        e = int(ids[m, k].item())
                        gu = torch.nn.functional.linear(x[m].float(), w13_f[e])
                        g, u = gu[:N], gu[N:]
                        act = (
                            torch.nn.functional.gelu(g, approximate="tanh") * u
                            if act_type == 0
                            else torch.nn.functional.silu(g) * u
                        )
                        ref[m] += torch.nn.functional.linear(act, w2_f[e]) * wts[m, k]
                max_err = (y.float() - ref.to(torch.bfloat16).float()).abs().max().item()
                self.assertLess(max_err, 2e-2, f"p12_moe bf16 act={act_type} M={M} max_err={max_err}")

        # Verify p12_moe_unpack_range_bf16 bit-exactness on experts [4..12)
        lib = self.p12_moe._lib()
        buf = torch.empty((8, 2 * N, H), dtype=torch.bfloat16, device=self.dev)
        stream = torch.cuda.current_stream(self.dev).cuda_stream
        lib.p12_moe_unpack_range_bf16(
            p13["sm"].data_ptr(), p13["ex"].data_ptr(), p13["rowptr"].data_ptr(),
            p13["ecol"].data_ptr(), p13["ev"].data_ptr(), p13["exp_luts"].data_ptr(),
            buf.data_ptr(), 4, 8, 2 * N, H, stream,
        )
        torch.cuda.synchronize(self.dev)
        orig_i32 = w13[4:12].view(torch.int16).to(self.dev, dtype=torch.int32) & 0xFFFF
        out_i32 = buf.view(torch.int16).to(torch.int32) & 0xFFFF
        exp_i32 = torch.where(orig_i32 == 0x8000, torch.zeros_like(orig_i32), orig_i32)
        self.assertEqual(int((out_i32 != exp_i32).sum().item()), 0)


    def test_activation_and_dtype_guards(self):
        """Strict activation guard rejects erf gelu and None; pack_moe_gpu rejects non-BF16."""
        act_fn = self.p12_moe._activation_to_type
        self.assertEqual(act_fn("silu"), 1)
        self.assertEqual(act_fn("MoEActivation.SILU"), 1)
        self.assertEqual(act_fn("gelu_pytorch_tanh"), 0)
        self.assertEqual(act_fn("MoEActivation.GELU_PYTORCH_TANH"), 0)
        self.assertIsNone(act_fn("gelu"))
        self.assertIsNone(act_fn("MoEActivation.GELU"))
        self.assertIsNone(act_fn(None))
        self.assertIsNone(act_fn("relu2"))
        w_fp16 = self.torch.randn((2, 64, 64), dtype=self.torch.float16)
        with self.assertRaises(TypeError):
            self.p12_moe.pack_moe_gpu(w_fp16, self.dev)

if __name__ == "__main__":
    unittest.main()
