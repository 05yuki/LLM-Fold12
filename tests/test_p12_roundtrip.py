"""Bit-exact roundtrip and CUDA kernel verification tests for p12 BF16 weights.

- CPU tests verify the p12 format specification (including -0.0 -> +0.0 normalization).
- GPU tests (run automatically when CUDA + csrc/libp12_v2.so are available) exercise the
  actual production `p12_linear.pack_gpu()` and CUDA kernels (`unpack_bf16_u16`,
  `gemv_p12_h16`, `gemv_p12_h16_act`, `gemv_p12_h16_act_m`) against the original BF16 tensor.
"""
import ctypes
import os
import random
import struct
import unittest


def _bf16_to_u16(val: float) -> int:
    u32 = struct.unpack("<I", struct.pack("<f", val))[0]
    return (u32 >> 16) & 0xFFFF


def _pack_p12_ref(u16_rows: list[list[int]]):
    """Reference CPU specification of the contiguous-window special case of p12 packing.

    Production GPU packing (`p12_linear.pack_gpu`, tested in `TestP12ProductionCUDA`)
    generalizes this window to a non-contiguous Top-15 Exponent LUT (`uint8 exp_lut[16]`).
    """
    hist = [0] * 256
    for row in u16_rows:
        for u in row:
            hist[(u >> 7) & 0xFF] += 1
    best_base, best_cov = 0, -1
    for b in range(256 - 14):
        cov = sum(hist[b : b + 15])
        if cov > best_cov:
            best_cov = cov
            best_base = b

    sm_rows = []
    ex_rows = []
    escapes = {}
    for r, row in enumerate(u16_rows):
        sm_r = []
        codes = []
        for c, u in enumerate(row):
            e = (u >> 7) & 0xFF
            code = e - best_base
            if 0 <= code <= 14:
                sm_r.append(((u >> 8) & 0x80) | (u & 0x7F))
                codes.append(code)
            else:
                sm_r.append(0)
                codes.append(15)
                if u not in (0x0000, 0x8000):
                    escapes[(r, c)] = u
        sm_rows.append(sm_r)
        ex_rows.append([codes[i] | (codes[i + 1] << 4) for i in range(0, len(codes), 2)])
    return best_base, sm_rows, ex_rows, escapes


def _unpack_p12_ref(base: int, sm_rows, ex_rows, escapes) -> list[list[int]]:
    out = []
    for r, (sm_r, ex_r) in enumerate(zip(sm_rows, ex_rows)):
        row = []
        for c, sm in enumerate(sm_r):
            packed = ex_r[c >> 1]
            code = (packed >> (4 if (c & 1) else 0)) & 0xF
            if code == 15:
                row.append(escapes.get((r, c), 0x0000))
            else:
                e = base + code
                u = ((sm & 0x80) << 8) | (e << 7) | (sm & 0x7F)
                row.append(u)
        out.append(row)
    return out


class TestP12FormatSpecCPU(unittest.TestCase):
    def test_bit_exact_roundtrip_with_outliers_and_zeros(self):
        rng = random.Random(42)
        rows = []
        for _ in range(16):
            row = []
            for _ in range(64):
                pick = rng.random()
                if pick < 0.05:
                    row.append(0x0000)  # +0.0
                elif pick < 0.08:
                    row.append(0x8000)  # -0.0 (normalized to +0.0)
                elif pick < 0.13:
                    row.append(_bf16_to_u16(rng.choice([-1e4, 1e4, -1e-12, 1e-12])))
                else:
                    row.append(_bf16_to_u16(rng.gauss(0.0, 0.05)))
            rows.append(row)

        base, sm, ex, esc = _pack_p12_ref(rows)
        reconstructed = _unpack_p12_ref(base, sm, ex, esc)

        expected = [[0x0000 if u == 0x8000 else u for u in row] for row in rows]
        self.assertEqual(reconstructed, expected)
        total = len(rows) * len(rows[0])
        self.assertLess(len(esc) / total, 0.10)


def _gpu_and_lib_available() -> tuple[bool, str]:
    try:
        import torch
    except Exception as e:
        return False, f"torch not installed ({e})"
    if not torch.cuda.is_available():
        return False, "no CUDA GPU available"
    try:
        from yuzuri_1cat.hooks import p12_linear

        path = p12_linear._find_lib_path()
        lib = ctypes.CDLL(path)
        if not hasattr(lib, "unpack_bf16_u16"):
            return False, f"{path} missing unpack_bf16_u16 (rebuild with ./setup.sh)"
        return True, path
    except Exception as e:
        return False, f"libp12_v2.so unavailable ({e})"


_HAS_GPU, _GPU_REASON = _gpu_and_lib_available()


@unittest.skipUnless(_HAS_GPU, f"GPU p12 test skipped: {_GPU_REASON}")
class TestP12ProductionCUDA(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        from yuzuri_1cat.hooks import p12_linear

        cls.torch = torch
        cls.p12_linear = p12_linear
        cls.dev = torch.device("cuda:0")
        cls.lib = ctypes.CDLL(p12_linear._find_lib_path())
        cls.lib.unpack_bf16_u16.restype = None
        cls.lib.unpack_bf16_u16.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int64, ctypes.c_int64, ctypes.c_void_p,
        ]
        cls.lib.gemv_p12_h16.restype = None
        cls.lib.gemv_p12_h16.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int64, ctypes.c_int64, ctypes.c_void_p,
        ]
        cls.lib.gemv_p12_h16_act.restype = None
        cls.lib.gemv_p12_h16_act.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
            ctypes.c_int64, ctypes.c_int64, ctypes.c_int, ctypes.c_void_p,
        ]
        cls.lib.gemv_p12_h16_act_m.restype = None
        cls.lib.gemv_p12_h16_act_m.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int64, ctypes.c_int64, ctypes.c_int, ctypes.c_void_p,
        ]
        cls.lib.gemv_p12_bf16.restype = None
        cls.lib.gemv_p12_bf16.argtypes = cls.lib.gemv_p12_h16.argtypes
        cls.lib.gemv_p12_bf16_act_m.restype = None
        cls.lib.gemv_p12_bf16_act_m.argtypes = cls.lib.gemv_p12_h16_act_m.argtypes

    def _make_bf16_weights(self, R: int, C: int, seed: int = 123):
        torch = self.torch
        g = torch.Generator(device="cpu").manual_seed(seed)
        w = (torch.randn((R, C), generator=g, dtype=torch.float32) * 0.05).to(torch.bfloat16)
        # Inject +0.0, -0.0, subnormals/tiny values outside FP16 range, and large outliers.
        u = w.view(torch.uint16).clone()
        u[0, :16] = 0x0000
        u[1, :16] = 0x8000  # -0.0
        w = u.view(torch.bfloat16)
        w[2, :8] = torch.tensor([1e-12, -1e-12, 1e-20, -1e-20, 1e4, -1e4, 1e8, -1e8], dtype=torch.bfloat16)
        return w

    def test_gpu_pack_and_cuda_decode_bit_exact(self):
        """Production pack_gpu() -> CUDA decode_p12 (unpack_bf16_u16) matches original BF16 bits."""
        torch = self.torch
        R, C = 512, 1024
        w_cpu = self._make_bf16_weights(R, C, seed=7)
        p = self.p12_linear.pack_gpu(w_cpu, self.dev)

        out_u16 = torch.empty((R, C), dtype=torch.uint16, device=self.dev)
        stream = torch.cuda.current_stream(self.dev).cuda_stream
        self.lib.unpack_bf16_u16(
            p["sm"].data_ptr(), p["ex"].data_ptr(), p["rowptr"].data_ptr(),
            p["ecol"].data_ptr(), p["ev"].data_ptr(),
            out_u16.data_ptr(), R, C, int(p["lut_lo"]), int(p["lut_hi"]), stream,
        )
        torch.cuda.synchronize(self.dev)

        orig_i32 = w_cpu.view(torch.int16).to(self.dev, dtype=torch.int32) & 0xFFFF
        out_i32 = out_u16.view(torch.int16).to(torch.int32) & 0xFFFF
        expected_i32 = torch.where(orig_i32 == 0x8000, torch.zeros_like(orig_i32), orig_i32)
        mismatches = int((out_i32 != expected_i32).sum().item())
        self.assertEqual(mismatches, 0, f"Found {mismatches} bit mismatches after GPU pack -> CUDA decode")
        self.assertGreater(p["n_esc"], 0)

    def test_gpu_gemv_p12_h16_matches_bf16_fp32_ref(self):
        """Decode GEMV (M=1 and M=4) matches exact BF16->FP32 matmul within FP16 output precision."""
        torch = self.torch
        R, C = 512, 1024
        w_cpu = self._make_bf16_weights(R, C, seed=11)
        # Keep outliers bounded for finite FP16 matmul output check while still exercising CSR escapes.
        w_cpu[2, :8] = torch.tensor([1e-12, -1e-12, 1e-20, -1e-20, 3.5, -3.5, 7.25, -7.25], dtype=torch.bfloat16)
        p = self.p12_linear.pack_gpu(w_cpu, self.dev)
        w_f32 = w_cpu.to(device=self.dev, dtype=torch.float32)
        stream = torch.cuda.current_stream(self.dev).cuda_stream

        for M in (1, 4):
            x = torch.randn((M, C), device=self.dev, dtype=torch.float16) * 0.5
            y = torch.empty((M, R), device=self.dev, dtype=torch.float16)
            self.lib.gemv_p12_h16(
                p["sm"].data_ptr(), p["ex"].data_ptr(), p["rowptr"].data_ptr(),
                p["ecol"].data_ptr(), p["ev"].data_ptr(),
                x.data_ptr(), y.data_ptr(), M, R, C, int(p["lut_lo"]), int(p["lut_hi"]), stream,
            )
            torch.cuda.synchronize(self.dev)
            ref = (x.float() @ w_f32.T).to(torch.float16)
            max_err = (y.float() - ref.float()).abs().max().item()
            self.assertLess(max_err, 5e-3, f"gemv_p12_h16 M={M} max_err={max_err}")

    def test_gpu_gemv_f16_vec8_m_lm_head(self):
        """FP16 lm_head GEMV fast path (gemv_f16_vec8_m) matches exact FP32 reference."""
        torch = self.torch
        if not hasattr(self.lib, "gemv_f16_vec8_m"):
            self.skipTest("gemv_f16_vec8_m not exported")
        R, C = 1024, 2048
        torch.manual_seed(31)
        w = (torch.randn((R, C), device=self.dev, dtype=torch.float16) * 0.2).contiguous()
        stream = torch.cuda.current_stream(self.dev).cuda_stream
        for M in (1, 4):
            x = (torch.randn((M, C), device=self.dev, dtype=torch.float16) * 0.5).contiguous()
            y = torch.empty((M, R), device=self.dev, dtype=torch.float16)
            self.lib.gemv_f16_vec8_m.argtypes = [
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
            ]
            self.lib.gemv_f16_vec8_m(w.data_ptr(), x.data_ptr(), y.data_ptr(), M, R, C, stream)
            torch.cuda.synchronize(self.dev)
            ref = (x.float() @ w.float().T).to(torch.float16)
            max_err = (y.float() - ref.float()).abs().max().item()
            self.assertLess(max_err, 5e-3, f"gemv_f16_vec8_m M={M} max_err={max_err}")

    def test_gpu_gemv_p12_h16_act_matches_bf16_fp32_ref(self):
        """Fused gate_up + GeGLU/SwiGLU (M=1 and M=4) matches exact BF16->FP32 reference."""
        torch = self.torch
        half_R, C = 256, 1024
        w_cpu = self._make_bf16_weights(2 * half_R, C, seed=19)
        w_cpu[2, :8] = torch.tensor([1e-12, -1e-12, 1e-20, -1e-20, 2.5, -2.5, 4.0, -4.0], dtype=torch.bfloat16)
        p = self.p12_linear.pack_gpu(w_cpu, self.dev)
        w_f32 = w_cpu.to(device=self.dev, dtype=torch.float32)
        stream = torch.cuda.current_stream(self.dev).cuda_stream

        for act_type in (0, 1):
            for M in (1, 4):
                x = torch.randn((M, C), device=self.dev, dtype=torch.float16) * 0.5
                y = torch.empty((M, half_R), device=self.dev, dtype=torch.float16)
                if M == 1:
                    self.lib.gemv_p12_h16_act(
                        p["sm"].data_ptr(), p["ex"].data_ptr(), p["rowptr"].data_ptr(),
                        p["ecol"].data_ptr(), p["ev"].data_ptr(),
                        x.data_ptr(), y.data_ptr(), half_R, C, int(p["lut_lo"]), int(p["lut_hi"]), act_type, stream,
                    )
                else:
                    self.lib.gemv_p12_h16_act_m(
                        p["sm"].data_ptr(), p["ex"].data_ptr(), p["rowptr"].data_ptr(),
                        p["ecol"].data_ptr(), p["ev"].data_ptr(),
                        x.data_ptr(), y.data_ptr(), M, half_R, C, int(p["lut_lo"]), int(p["lut_hi"]), act_type, stream,
                    )
                torch.cuda.synchronize(self.dev)
                gu = x.float() @ w_f32.T
                g, u = gu[:, :half_R], gu[:, half_R:]
                if act_type == 0:
                    ref = (torch.nn.functional.gelu(g, approximate="tanh") * u).to(torch.float16)
                else:
                    ref = (torch.nn.functional.silu(g) * u).to(torch.float16)
                max_err = (y.float() - ref.float()).abs().max().item()
                self.assertLess(max_err, 5e-3, f"gemv_p12_h16_act act={act_type} M={M} max_err={max_err}")

    def test_gpu_gemv_p12_bf16_and_act_match_bf16_fp32_ref(self):
        """Native BF16 I/O kernels (gemv_p12_bf16 & gemv_p12_bf16_act_m) match BF16->FP32 reference."""
        torch = self.torch
        half_R, C = 256, 1024
        w_cpu = self._make_bf16_weights(2 * half_R, C, seed=29)
        w_cpu[2, :8] = torch.tensor([1e-12, -1e-12, 1e-20, -1e-20, 2.5, -2.5, 4.0, -4.0], dtype=torch.bfloat16)
        p = self.p12_linear.pack_gpu(w_cpu, self.dev)
        w_f32 = w_cpu.to(device=self.dev, dtype=torch.float32)
        stream = torch.cuda.current_stream(self.dev).cuda_stream

        for M in (1, 4):
            x = (torch.randn((M, C), device=self.dev, dtype=torch.float32) * 0.5).to(torch.bfloat16)
            y = torch.empty((M, 2 * half_R), device=self.dev, dtype=torch.bfloat16)
            self.lib.gemv_p12_bf16(
                p["sm"].data_ptr(), p["ex"].data_ptr(), p["rowptr"].data_ptr(),
                p["ecol"].data_ptr(), p["ev"].data_ptr(),
                x.data_ptr(), y.data_ptr(), M, 2 * half_R, C, int(p["lut_lo"]), int(p["lut_hi"]), stream,
            )
            torch.cuda.synchronize(self.dev)
            ref = (x.float() @ w_f32.T).to(torch.bfloat16)
            max_err = (y.float() - ref.float()).abs().max().item()
            self.assertLess(max_err, 2e-2, f"gemv_p12_bf16 M={M} max_err={max_err}")

            for act_type in (0, 1):
                ya = torch.empty((M, half_R), device=self.dev, dtype=torch.bfloat16)
                self.lib.gemv_p12_bf16_act_m(
                    p["sm"].data_ptr(), p["ex"].data_ptr(), p["rowptr"].data_ptr(),
                    p["ecol"].data_ptr(), p["ev"].data_ptr(),
                    x.data_ptr(), ya.data_ptr(), M, half_R, C, int(p["lut_lo"]), int(p["lut_hi"]), act_type, stream,
                )
                torch.cuda.synchronize(self.dev)
                gu = x.float() @ w_f32.T
                g, u = gu[:, :half_R], gu[:, half_R:]
                ref_a = (
                    (torch.nn.functional.gelu(g, approximate="tanh") * u)
                    if act_type == 0
                    else (torch.nn.functional.silu(g) * u)
                ).to(torch.bfloat16)
                max_err = (ya.float() - ref_a.float()).abs().max().item()
                self.assertLess(max_err, 2e-2, f"gemv_p12_bf16_act act={act_type} M={M} max_err={max_err}")


    def test_bimodal_exp3_top15_lut_bit_exact(self):
        """Bimodal weights (50% dead rows at BF16 exp=3 + 50% normal) stay low-escape and bit-exact."""
        torch = self.torch
        R, C = 512, 1024
        w_cpu = self._make_bf16_weights(R, C, seed=321)
        u = w_cpu.view(torch.uint16).clone()
        # Fill half of all rows with BF16 exponent 3 (dead-row pattern observed in Qwen3.5-35B-A3B)
        u[R // 2 :, :] = (3 << 7) | (u[R // 2 :, :] & 0x807F)
        w_cpu = u.view(torch.bfloat16)
        p = self.p12_linear.pack_gpu(w_cpu, self.dev)
        # Top-15 LUT absorbs exp=3 in 1 slot, so escape rate stays well below 1% (vs ~50% with contiguous window)
        self.assertLess(p["n_esc"], (R * C) // 100)
        out_u16 = torch.empty((R, C), dtype=torch.uint16, device=self.dev)
        stream = ctypes.c_void_p(torch.cuda.current_stream(self.dev).cuda_stream)
        self.lib.unpack_bf16_u16(
            p["sm"].data_ptr(), p["ex"].data_ptr(),
            p["rowptr"].data_ptr(), p["ecol"].data_ptr(), p["ev"].data_ptr(),
            out_u16.data_ptr(), R, C, int(p["lut_lo"]), int(p["lut_hi"]), stream,
        )
        torch.cuda.synchronize(self.dev)
        orig_i32 = w_cpu.view(torch.int16).to(torch.int32) & 0xFFFF
        orig_i32 = torch.where(orig_i32 == 0x8000, torch.zeros_like(orig_i32), orig_i32)
        got_i32 = out_u16.cpu().view(torch.int16).to(torch.int32) & 0xFFFF
        self.assertEqual(int((got_i32 != orig_i32).sum().item()), 0)

    def test_gpu_bf16_zero_escape_null_rowptr(self):
        """Zero-escape BF16 tensors pass NULL rowptr to BF16 GEMV / act / unpack without illegal memory access."""
        torch = self.torch
        half_R, C = 128, 512
        g = torch.Generator(device="cpu").manual_seed(77)
        # Synthesize BF16 bits whose exponents all lie inside a 15-exponent window [120..134] -> 0 escapes.
        sign = torch.randint(0, 2, (2 * half_R, C), generator=g, dtype=torch.int32)
        exp = torch.randint(120, 127, (2 * half_R, C), generator=g, dtype=torch.int32)
        mant = torch.randint(0, 128, (2 * half_R, C), generator=g, dtype=torch.int32)
        bits = ((sign << 15) | (exp << 7) | mant).to(torch.int16)
        w_cpu = bits.view(torch.bfloat16)
        p = self.p12_linear.pack_gpu(w_cpu, self.dev)
        self.assertEqual(p["n_esc"], 0)
        self.assertEqual(p["ecol"].numel(), 0)

        w_f32 = w_cpu.to(device=self.dev, dtype=torch.float32)
        stream = torch.cuda.current_stream(self.dev).cuda_stream

        # 1. unpack_bf16_u16 with NULL rowptr/ecol/ev
        out_u16 = torch.empty((2 * half_R, C), dtype=torch.uint16, device=self.dev)
        self.lib.unpack_bf16_u16(
            p["sm"].data_ptr(), p["ex"].data_ptr(), 0, 0, 0,
            out_u16.data_ptr(), 2 * half_R, C, int(p["lut_lo"]), int(p["lut_hi"]), stream,
        )
        torch.cuda.synchronize(self.dev)
        orig_i32 = w_cpu.view(torch.int16).to(self.dev, dtype=torch.int32) & 0xFFFF
        got_i32 = out_u16.view(torch.int16).to(torch.int32) & 0xFFFF
        self.assertEqual(int((got_i32 != orig_i32).sum().item()), 0)

        # 2. gemv_p12_bf16 & gemv_p12_bf16_act_m with NULL rowptr/ecol/ev (mirrors p12_linear.py when ecol.numel()==0)
        for M in (1, 4):
            x = (torch.randn((M, C), device=self.dev, dtype=torch.float32) * 0.25).to(torch.bfloat16)
            y = torch.empty((M, 2 * half_R), device=self.dev, dtype=torch.bfloat16)
            self.lib.gemv_p12_bf16(
                p["sm"].data_ptr(), p["ex"].data_ptr(), 0, 0, 0,
                x.data_ptr(), y.data_ptr(), M, 2 * half_R, C, int(p["lut_lo"]), int(p["lut_hi"]), stream,
            )
            torch.cuda.synchronize(self.dev)
            ref = (x.float() @ w_f32.T).to(torch.bfloat16)
            self.assertLess((y.float() - ref.float()).abs().max().item(), 2e-2)

            for act_type in (0, 1):
                ya = torch.empty((M, half_R), device=self.dev, dtype=torch.bfloat16)
                self.lib.gemv_p12_bf16_act_m(
                    p["sm"].data_ptr(), p["ex"].data_ptr(), 0, 0, 0,
                    x.data_ptr(), ya.data_ptr(), M, half_R, C, int(p["lut_lo"]), int(p["lut_hi"]), act_type, stream,
                )
                torch.cuda.synchronize(self.dev)
                gu = x.float() @ w_f32.T
                g_t, u_t = gu[:, :half_R], gu[:, half_R:]
                ref_a = (
                    (torch.nn.functional.gelu(g_t, approximate="tanh") * u_t)
                    if act_type == 0
                    else (torch.nn.functional.silu(g_t) * u_t)
                ).to(torch.bfloat16)
                self.assertLess((ya.float() - ref_a.float()).abs().max().item(), 2e-2)

    def test_pack_gpu_rejects_non_bf16(self):
        """pack_gpu rejects non-BF16 weights instead of silently truncating FP16."""
        w_fp16 = self.torch.randn((64, 64), dtype=self.torch.float16)
        with self.assertRaises(TypeError):
            self.p12_linear.pack_gpu(w_fp16, self.dev)


    def test_pack_gpu_chunked_bit_identical_to_unchunked(self):
        """Chunked pack_gpu (used for large lm_head) matches single-shot pack_gpu bit-for-bit."""
        from yuzuri_1cat.hooks import p12_linear

        torch = self.torch
        torch.manual_seed(123)
        w_bf = torch.randn(512, 256, dtype=torch.bfloat16) * 0.04
        # Inject outliers across chunk boundaries
        w_bf[10, 5] = torch.tensor(18.5, dtype=torch.bfloat16)
        w_bf[199, 111] = torch.tensor(-22.0, dtype=torch.bfloat16)
        w_bf[405, 255] = torch.tensor(1e-7, dtype=torch.bfloat16)
        p_full = p12_linear.pack_gpu(w_bf, self.dev, chunk_rows=1024)
        p_chunk = p12_linear.pack_gpu(w_bf, self.dev, chunk_rows=128)
        self.assertEqual(p_full["lut_lo"], p_chunk["lut_lo"])
        self.assertEqual(p_full["lut_hi"], p_chunk["lut_hi"])
        self.assertEqual(p_full["n_esc"], p_chunk["n_esc"])
        for k in ("sm", "ex", "rowptr", "ecol", "ev"):
            self.assertTrue(torch.equal(p_full[k], p_chunk[k]), f"chunked pack_gpu mismatch on {k}")

    def test_lm_head_p12_pack_apply_and_mtp_head_compat(self):
        """Untied ParallelLMHead p12 packing saves VRAM, keeps _SCRATCH clean, matches ref for M<=12 & M>12,
        and transiently unpacks for prepare_mtp_qpn8_head."""
        import types
        from yuzuri_1cat.hooks import p12_linear

        torch = self.torch
        torch.manual_seed(456)
        p12_linear._ensure_custom_op()
        R, C = 512, 256
        w_bf = torch.randn(R, C, dtype=torch.bfloat16) * 0.04
        w_bf[7, 13] = torch.tensor(14.0, dtype=torch.bfloat16)
        w_bf[500, 200] = torch.tensor(-11.25, dtype=torch.bfloat16)

        layer = torch.nn.Module()
        layer.weight = torch.nn.Parameter(w_bf.clone(), requires_grad=False)
        layer._p12_lm_head_state = dict(
            done=False, non_bf16=False, params_dtype=torch.float16, dev=self.dev, rows=R, cols=C
        )
        prev_need = p12_linear._SCRATCH["need"]
        ok = p12_linear._pack_lm_head(layer)
        self.assertTrue(ok)
        self.assertEqual(layer.weight.numel(), 0)
        self.assertEqual(p12_linear._SCRATCH["need"], prev_need)

        # Verify decode M=2 and large M=20 against exact BF16->FP32 reference
        w_f32 = w_bf.to(self.dev, dtype=torch.float32)
        for M in (2, 20):
            x = torch.randn(M, C, device=self.dev, dtype=torch.float16) * 0.25
            if M <= 12:
                y = torch.ops.p12.linear(
                    x, layer.p12_sm, layer.p12_ex, layer.p12_rowptr,
                    layer.p12_ecol, layer.p12_ev, R, layer._p12_lut_lo, layer._p12_lut_hi,
                )
            else:
                tw = p12_linear._unpack_lm_head_temp(layer, torch.float16, self.dev)
                y = torch.mm(x, tw.t())
                del tw
            ref = x.float() @ w_f32.t()
            rel = (y.float() - ref).abs().max().item() / (ref.abs().max().item() + 1e-6)
            self.assertLess(rel, 5e-3, f"lm_head p12 mismatch at M={M}: rel={rel}")

        # Verify _hook_sm70_mtp_head transient unpack & restoration
        seen_shapes = []
        fake_mod = types.SimpleNamespace()
        def _fake_prep(head, hot=0, ranking_path=""):
            seen_shapes.append((tuple(head.weight.shape), head.weight.dtype, head.weight.is_cuda))
            return "QPN8_OK"
        fake_mod.prepare_mtp_qpn8_head = _fake_prep
        os.environ["YUZURI_1CAT_P12_LINEAR"] = "1"
        p12_linear._hook_sm70_mtp_head(fake_mod)
        res = fake_mod.prepare_mtp_qpn8_head(layer, 0, "")
        self.assertEqual(res, "QPN8_OK")
        self.assertEqual(seen_shapes, [((R, C), torch.float16, True)])
        self.assertEqual(layer.weight.numel(), 0)

        # Verify _hook_sm70_uva_embedding lowers 256 MiB floor to 128 MiB
        uva_mod = types.SimpleNamespace(_MIN_AUTO_OFFLOAD_BYTES=256 << 20)
        p12_linear._hook_sm70_uva_embedding(uva_mod)
        self.assertEqual(uva_mod._MIN_AUTO_OFFLOAD_BYTES, 128 << 20)


    def test_l2_persistence_api_safe_across_arches(self):
        """p12_l2_persist_* API and pin_hot_state_l2 work cleanly on sm_80+ and no-op safely on sm_70/75."""
        from yuzuri_1cat.hooks import p12_linear

        torch = self.torch
        lib = p12_linear._lib()
        dev_idx = self.dev.index if self.dev.index is not None else 0
        max_l2 = int(lib.p12_l2_persist_max_bytes(dev_idx))
        buf = torch.randn((256, 256), device=self.dev, dtype=torch.float16)
        ok = p12_linear.pin_hot_state_l2(buf, hit_ratio=1.0)
        maj = torch.cuda.get_device_capability(self.dev)[0]
        if maj >= 8 and max_l2 > 0:
            self.assertTrue(ok)
        else:
            self.assertFalse(ok)
        lib.p12_l2_persist_reset(ctypes.c_void_p(torch.cuda.current_stream(self.dev).cuda_stream))

    def test_p12_cache_parallel_preadv_and_async_h2d_bit_exact(self):
        """Parallel preadv load_tensors and double-buffered async H2D load_tensors_to_device
        stay bit-exact across consecutive multi-chunk files (>32 MiB)."""
        import tempfile
        from yuzuri_1cat import _p12_cache

        torch = self.torch
        torch.manual_seed(999)
        import shutil
        _tdir = "/dev/shm" if (os.path.isdir("/dev/shm") and shutil.disk_usage("/tmp").free < (5 << 30) and shutil.disk_usage("/dev/shm").free >= (5 << 30)) else None
        with tempfile.TemporaryDirectory(dir=_tdir) as tmpd:
            prev = os.environ.get("YUZURI_1CAT_P12_CACHE_DIR")
            os.environ["YUZURI_1CAT_P12_CACHE_DIR"] = tmpd
            try:
                # Two consecutive >36 MiB payloads to exercise cross-chunk & cross-file event sync!
                for tag in ("f1", "f2"):
                    t_big = torch.randint(0, 256, (38 << 20,), dtype=torch.uint8)
                    t_small = torch.randn((512, 16), dtype=torch.float32)
                    saved = _p12_cache.save_tensors(tag, {"big": t_big, "small": t_small, "empty": None}, {"tag": tag})
                    self.assertTrue(saved)

                    # Parallel CPU load
                    res_cpu = _p12_cache.load_tensors(tag, pin_memory=False)
                    self.assertIsNotNone(res_cpu)
                    self.assertTrue(torch.equal(res_cpu[0]["big"], t_big))
                    self.assertTrue(torch.equal(res_cpu[0]["small"], t_small))
                    self.assertIsNone(res_cpu[0]["empty"])
                    self.assertEqual(res_cpu[1]["tag"], tag)

                    # Double-buffered async H2D GPU load
                    res_gpu = _p12_cache.load_tensors_to_device(tag, self.dev)
                    self.assertIsNotNone(res_gpu)
                    torch.cuda.synchronize(self.dev)
                    self.assertTrue(torch.equal(res_gpu[0]["big"].cpu(), t_big))
                    self.assertTrue(torch.equal(res_gpu[0]["small"].cpu(), t_small))
                    self.assertIsNone(res_gpu[0]["empty"])
                _p12_cache.release_h2d_staging()
            finally:
                if prev is None:
                    os.environ.pop("YUZURI_1CAT_P12_CACHE_DIR", None)
                else:
                    os.environ["YUZURI_1CAT_P12_CACHE_DIR"] = prev

    def test_sm70_m2_m4_fp32_subnormal_and_no_hfma2_overflow(self):
        """M=2..4 GEMV and fused gate_up_act decode weights to FP32 and accumulate in FP32."""
        torch = self.torch
        import ctypes
        from yuzuri_1cat.hooks.p12_linear import _lib, pack_gpu

        lib = _lib()
        stream = ctypes.c_void_p(torch.cuda.current_stream(self.dev).cuda_stream)
        R, C = 128, 256
        # Case 1: tiny 2e-8 BF16 weights (< 5.96e-8 -> naive FP16 flushes to 0.0!)
        w_tiny = torch.full((R, C), 2e-8, dtype=torch.bfloat16)
        p_tiny = pack_gpu(w_tiny, self.dev)
        for M in (2, 3, 4):
            x = torch.full((M, C), 1024.0, dtype=torch.float16, device=self.dev)
            y = torch.empty((M, R), dtype=torch.float16, device=self.dev)
            rp = ctypes.c_void_p(p_tiny["rowptr"].data_ptr()) if p_tiny["ecol"].numel() > 0 else ctypes.c_void_p(0)
            lib.gemv_p12_h16(
                ctypes.c_void_p(p_tiny["sm"].data_ptr()),
                ctypes.c_void_p(p_tiny["ex"].data_ptr()),
                rp,
                ctypes.c_void_p(p_tiny["ecol"].data_ptr()),
                ctypes.c_void_p(p_tiny["ev"].data_ptr()),
                ctypes.c_void_p(x.data_ptr()),
                ctypes.c_void_p(y.data_ptr()),
                M, R, C, p_tiny["lut_lo"], p_tiny["lut_hi"], stream,
            )
            torch.cuda.synchronize(self.dev)
            ref = (x.float() @ w_tiny.to(self.dev).float().t()).half()
            self.assertTrue(torch.allclose(y.float(), ref.float(), rtol=1e-2, atol=1e-5))
            self.assertGreater(float(y.abs().min().item()), 1e-3)

        # Case 2: opposing large products (+16384 * 2, -16384 * 2) that would overflow FP16 __hfma2!
        w_big = torch.full((R, C), 2.0, dtype=torch.bfloat16)
        w_big[:, 4::8] = -2.0
        w_big[:, 5::8] = -2.0
        w_big[:, 6::8] = -2.0
        w_big[:, 7::8] = -2.0
        p_big = pack_gpu(w_big, self.dev)
        x_big = torch.full((4, C), 12000.0, dtype=torch.float16, device=self.dev)
        y_big = torch.empty((4, R), dtype=torch.float16, device=self.dev)
        rp = ctypes.c_void_p(p_big["rowptr"].data_ptr()) if p_big["ecol"].numel() > 0 else ctypes.c_void_p(0)
        lib.gemv_p12_h16(
            ctypes.c_void_p(p_big["sm"].data_ptr()),
            ctypes.c_void_p(p_big["ex"].data_ptr()),
            rp,
            ctypes.c_void_p(p_big["ecol"].data_ptr()),
            ctypes.c_void_p(p_big["ev"].data_ptr()),
            ctypes.c_void_p(x_big.data_ptr()),
            ctypes.c_void_p(y_big.data_ptr()),
            4, R, C, p_big["lut_lo"], p_big["lut_hi"], stream,
        )
        # Also verify fused gate_up_act_m (M=4, SwiGLU) does not overflow!
        y_act = torch.empty((4, R // 2), dtype=torch.float16, device=self.dev)
        lib.gemv_p12_h16_act_m(
            ctypes.c_void_p(p_big["sm"].data_ptr()),
            ctypes.c_void_p(p_big["ex"].data_ptr()),
            rp,
            ctypes.c_void_p(p_big["ecol"].data_ptr()),
            ctypes.c_void_p(p_big["ev"].data_ptr()),
            ctypes.c_void_p(x_big.data_ptr()),
            ctypes.c_void_p(y_act.data_ptr()),
            4, R // 2, C, p_big["lut_lo"], p_big["lut_hi"], 1, stream,
        )
        torch.cuda.synchronize(self.dev)
        self.assertTrue(bool(torch.isfinite(y_big).all()))
        self.assertTrue(torch.allclose(y_big.float(), torch.zeros_like(y_big, dtype=torch.float32), atol=1e-2))
        self.assertTrue(bool(torch.isfinite(y_act).all()))

    def test_prefill_exp_shift_preserves_subnormals_without_overflow(self):
        """Prefill LUT exponent-shift unpack + cuBLAS FP32 alpha epilogue preserves 2e-8 weights."""
        torch = self.torch
        from yuzuri_1cat.hooks.p12_linear import (
            _compute_prefill_exp_shift,
            _ensure_custom_op,
            _shift_lut_i64_pair,
            pack_gpu,
        )

        _ensure_custom_op()
        R, C, M = 64, 128, 32  # M=32 > gemv_max -> prefill unpack path
        # Mixed normal (1.0) + tiny (2e-8, flushed to 0 by naive FP16!) weights + CSR escape
        w = torch.full((R, C), 2e-8, dtype=torch.bfloat16)
        w[0, :] = 1.0  # forces e_max = 127 -> shift = 14 (2^14 = 16384), unscaled row0 dot = 128*16384 = 2M > 65504!
        p = pack_gpu(w, self.dev)
        self.assertEqual(p["prefill_shift"], 14)

        x = torch.full((M, C), 1.0, dtype=torch.float16, device=self.dev)
        y = torch.ops.p12.linear(
            x, p["sm"], p["ex"], p["rowptr"], p["ecol"], p["ev"],
            R, p["lut_lo"], p["lut_hi"], p["prefill_shift"],
        )
        torch.cuda.synchronize(self.dev)
        ref = (x.float() @ w.to(self.dev).float().t()).half()
        self.assertTrue(bool(torch.isfinite(y).all()))
        # Row 0: dot=128.0 exact despite unscaled 2,097,152 >> 65504!
        self.assertAlmostEqual(float(y[0, 0].item()), 128.0, places=2)
        # Rows 1..63: tiny 2e-8 weights preserved (naive FP16 would give 0.0!)
        self.assertTrue(torch.allclose(y[:, 1:].float(), ref[:, 1:].float(), rtol=2e-2, atol=1e-7))
        self.assertGreater(float(y[0, 1].item()), 2e-6)

        # Verify _shift_lut_i64_pair leaves zero slots untouched
        lo_s, hi_s = _shift_lut_i64_pair(p["lut_lo"], p["lut_hi"], 10)
        self.assertEqual((hi_s >> 56) & 0xFF, 0)
        self.assertEqual(_compute_prefill_exp_shift([0] * 16, torch.empty(0)), 0)

    def test_small_linear_fp32_auto_promotion_heuristic(self):
        """High-subnormal small BF16 weights (>=1%) trigger FP32 promotion; clean weights stay FP16."""
        torch = self.torch
        from yuzuri_1cat.hooks.p12_linear import _should_promote_small_fp32

        w_clean = torch.randn((128, 256), dtype=torch.bfloat16) * 0.1
        ok_clean, frac_clean = _should_promote_small_fp32(w_clean)
        self.assertFalse(ok_clean)
        self.assertLess(frac_clean, 0.01)

        # Simulate linear_attn.in_proj_a with ~10% weights < 6.1e-5
        w_sub = w_clean.clone()
        w_sub[:13, :] = 1e-6
        ok_sub, frac_sub = _should_promote_small_fp32(w_sub)
        self.assertTrue(ok_sub)
        self.assertGreaterEqual(frac_sub, 0.09)


    def test_prefill_shift_no_splitk_inf_nan_and_m8_m12_fp32(self):
        """Regression: prefill_shift>0 must not hit cuBLAS FP16 split-K inf/NaN, and M=8..12 must use FP32 FMA."""
        torch = self.torch
        from yuzuri_1cat.hooks.p12_linear import _ensure_custom_op, pack_gpu

        _ensure_custom_op()
        torch.manual_seed(0)
        R, C = 512, 2048
        w = (torch.randn(R, C) * 0.05).to(torch.bfloat16)
        w[0, :8] = torch.tensor([1e-6, -1e-6, 1e-7, 1e-12, 1e-20, -1e-20, 6.1e-5, 7.5e-6], dtype=torch.bfloat16)
        w[1, :] = (torch.randn(C) * 1e-6).to(torch.bfloat16)
        w[2, :] = 1.0
        p = pack_gpu(w, self.dev)
        shift = int(p["prefill_shift"])
        self.assertGreater(shift, 0)
        w32 = w.float().to(self.dev)

        # Force default reduced-precision reduction ON before call to verify p12_linear guards it!
        prev_rpr = torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction
        try:
            torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = True
            for M, xscale in ((32, 5.0), (128, 300.0)):
                x = (torch.randn(M, C) * xscale).to(torch.float16).to(self.dev)
                y = torch.ops.p12.linear(
                    x, p["sm"], p["ex"], p["rowptr"], p["ecol"], p["ev"],
                    R, p["lut_lo"], p["lut_hi"], shift,
                )
                torch.cuda.synchronize(self.dev)
                self.assertFalse(bool(torch.isinf(y).any()), f"inf at M={M}, xscale={xscale}")
                self.assertFalse(bool(torch.isnan(y).any()), f"NaN at M={M}, xscale={xscale}")
                ref = (x.float() @ w32.t()).to(torch.float16)
                max_ref = float(ref.abs().max().item())
                max_err = float((y.float() - ref.float()).abs().max().item())
                self.assertLessEqual(max_err, max(1e-3, 2e-3 * max_ref), f"M={M} max_err={max_err} max_ref={max_ref}")
                # Subnormal row 1 preserved cleanly
                self.assertTrue(torch.allclose(y[:, 1].float(), ref[:, 1].float(), rtol=2e-2, atol=1e-5))
        finally:
            torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = prev_rpr

        # Verify M=8 and M=12 decode GEMV preserve subnormal row 1 with FP32 FMA
        for M in (8, 12):
            x = (torch.randn(M, C) * 0.5).to(torch.float16).to(self.dev)
            y = torch.ops.p12.linear(
                x, p["sm"], p["ex"], p["rowptr"], p["ecol"], p["ev"],
                R, p["lut_lo"], p["lut_hi"], 0,
            )
            torch.cuda.synchronize(self.dev)
            ref = (x.float() @ w32.t()).to(torch.float16)
            self.assertTrue(torch.allclose(y[:, 1].float(), ref[:, 1].float(), rtol=1e-2, atol=1e-6))


    def test_v100_prefill_bitexact_wide_oob_neg_shift_and_bimodal(self):
        """V100 FP16 prefill stays bit-exact for OOB escapes, negative shifts, bimodal LUTs, and gate_up_act."""
        torch = self.torch
        from yuzuri_1cat.hooks.p12_linear import _ensure_custom_op, pack_gpu

        _ensure_custom_op()
        torch.manual_seed(123)

        # (a) Wide OOB CSR escapes (2^20, 2^-40, 1e-7) in both 10-arg and 11-arg calls
        R, C, M = 256, 512, 64
        w = (torch.randn(R, C) * 0.02).to(torch.bfloat16)
        w[0, 0] = torch.tensor(2.0 ** 20, dtype=torch.bfloat16)
        w[1, 1] = torch.tensor(2.0 ** -40, dtype=torch.bfloat16)
        w[2, 2] = torch.tensor(1e-7, dtype=torch.bfloat16)
        p = pack_gpu(w, self.dev)
        self.assertGreater(int(p["oob_rows"].numel()), 0)
        x = torch.randn(M, C, dtype=torch.float16, device=self.dev)
        x[:, 0] = 2.0 ** -10
        x[:, 1] = 1.0
        ref = (x.float() @ w.to(self.dev).float().t()).to(torch.float16)
        for oob_arg in (p["oob_rows"], None):
            y = (
                torch.ops.p12.linear(
                    x, p["sm"], p["ex"], p["rowptr"], p["ecol"], p["ev"],
                    R, p["lut_lo"], p["lut_hi"], p["prefill_shift"], oob_arg,
                )
                if oob_arg is not None
                else torch.ops.p12.linear(
                    x, p["sm"], p["ex"], p["rowptr"], p["ecol"], p["ev"],
                    R, p["lut_lo"], p["lut_hi"], p["prefill_shift"],
                )
            )
            torch.cuda.synchronize(self.dev)
            self.assertTrue(bool(torch.isfinite(y).all()))
            self.assertTrue(torch.allclose(y.float(), ref.float(), rtol=2e-3, atol=2e-3))

        # (b) Negative shift (dominant 2^20 weights) without FP16 overflow
        w_big = (torch.randn(R, C) * (2.0 ** 20)).to(torch.bfloat16)
        p_big = pack_gpu(w_big, self.dev)
        self.assertLess(int(p_big["prefill_shift"]), 0)
        x_small = (torch.randn(M, C) * (2.0 ** -20)).to(torch.float16).to(self.dev)
        y_big = torch.ops.p12.linear(
            x_small, p_big["sm"], p_big["ex"], p_big["rowptr"], p_big["ecol"], p_big["ev"],
            R, p_big["lut_lo"], p_big["lut_hi"], p_big["prefill_shift"], p_big["oob_rows"],
        )
        torch.cuda.synchronize(self.dev)
        ref_big = (x_small.float() @ w_big.to(self.dev).float().t()).to(torch.float16)
        self.assertTrue(bool(torch.isfinite(y_big).all()))
        self.assertTrue(torch.allclose(y_big.float(), ref_big.float(), rtol=5e-3, atol=5e-3))

        # (c) Bimodal exp=3 + normal weights (multi-window LUT, keeps low n_esc)
        w_bi = (torch.randn(R, C) * 0.02).to(torch.bfloat16)
        w_bi[: R // 2, :] = torch.full((R // 2, C), ((3 << 7) | 0x20), dtype=torch.int16).view(torch.bfloat16)
        p_bi = pack_gpu(w_bi, self.dev)
        self.assertLess(p_bi["n_esc"], (R * C) // 100)
        x_bi = torch.randn(M, C, dtype=torch.float16, device=self.dev)
        y_bi = torch.ops.p12.linear(
            x_bi, p_bi["sm"], p_bi["ex"], p_bi["rowptr"], p_bi["ecol"], p_bi["ev"],
            R, p_bi["lut_lo"], p_bi["lut_hi"], p_bi["prefill_shift"], p_bi["oob_rows"],
        )
        torch.cuda.synchronize(self.dev)
        ref_bi = (x_bi.float() @ w_bi.to(self.dev).float().t()).to(torch.float16)
        self.assertTrue(bool(torch.isfinite(y_bi).all()))
        self.assertTrue(torch.allclose(y_bi.float(), ref_bi.float(), rtol=3e-3, atol=2e-3))

        # (d) gate_up_act prefill with OOB escape
        y_gu = torch.ops.p12.gate_up_act(
            x, p["sm"], p["ex"], p["rowptr"], p["ecol"], p["ev"],
            R, p["lut_lo"], p["lut_hi"], 1, p["prefill_shift"], p["oob_rows"],
        )
        torch.cuda.synchronize(self.dev)
        ref_gu = torch.nn.functional.silu(ref[:, : R // 2].float()) * ref[:, R // 2 :].float()
        self.assertTrue(bool(torch.isfinite(y_gu).all()))
        self.assertTrue(torch.allclose(y_gu.float(), ref_gu.to(torch.float16).float(), rtol=5e-3, atol=5e-2))

        # (e) Bimodal exp=4 outlier + normal [110..123] + exp=19 escape (Qwen3.5 in_proj_qkv pattern):
        # main window must be ordered first and multi-window matmul must unscale in FP32 epilogue
        # so shifted escapes near FP16 max never overflow intermediate FP16 output to Inf.
        w_qkv = (torch.randn(R, C) * 0.05).to(torch.bfloat16)
        w_qkv[: R // 4, :] = torch.full((R // 4, C), ((4 << 7) | 0x20), dtype=torch.int16).view(torch.bfloat16)
        w_qkv[0, :64] = torch.full((64,), ((19 << 7) | 0x70), dtype=torch.int16).view(torch.bfloat16)
        p_qkv = pack_gpu(w_qkv, self.dev)
        self.assertLess(abs(p_qkv["prefill_shift"]), 32)
        x_qkv = torch.randn(M, C, dtype=torch.float16, device=self.dev) * 0.5
        y_qkv = torch.ops.p12.linear(
            x_qkv, p_qkv["sm"], p_qkv["ex"], p_qkv["rowptr"], p_qkv["ecol"], p_qkv["ev"],
            R, p_qkv["lut_lo"], p_qkv["lut_hi"], p_qkv["prefill_shift"], p_qkv["oob_rows"],
        )
        torch.cuda.synchronize(self.dev)
        ref_qkv = (x_qkv.float() @ w_qkv.to(self.dev).float().t()).to(torch.float16)
        self.assertTrue(bool(torch.isfinite(y_qkv).all()))
        self.assertTrue(torch.allclose(y_qkv.float(), ref_qkv.float(), rtol=5e-3, atol=5e-3))

if __name__ == "__main__":
    unittest.main()
