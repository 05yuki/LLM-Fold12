"""CPU-only pure-Python bit-exact reference tests for FORMAT.md.

Runs in GitHub Actions CI without CUDA or compiled .so libraries, verifying:
  - 0 BF16 weight bit mismatches across normal, bimodal (exp=3), extreme outlier,
    subnormal, and -0.0 -> +0.0 distributions
  - Effective bits/weight (~12.02) and VRAM savings (~24.9%)
  - Worst-case uniform-exponent escape-rate blowup detection (>5% guard)
  - Exact SM70 FP16 [110, 142] exponent shift window (normal + subnormal 7-bit exactness)
  - p12-KV inline record sizes & net savings invariant across block_size 16 and 64
  - fp8_e5m2 -> fp16 (byte << 8) bit identity across all 256 byte values
"""
from __future__ import annotations

import math
import random
import struct
import unittest
from collections import Counter


def _f32_to_bf16_u16(val: float) -> int:
    u32 = struct.unpack("<I", struct.pack("<f", val))[0]
    if (u32 & 0x7FFFFFFF) == 0:
        return 0
    lsb = (u32 >> 16) & 1
    u32 = (u32 + 0x7FFF + lsb) & 0xFFFFFFFF
    return (u32 >> 16) & 0xFFFF


def _pack_p12_ref(bf16_rows: list[list[int]]) -> dict:
    rows = len(bf16_rows)
    cols = len(bf16_rows[0])
    assert cols % 2 == 0
    exp_counts: Counter[int] = Counter()
    for row in bf16_rows:
        for u16 in row:
            if (u16 & 0x7FFF) == 0:
                continue
            exp_counts[(u16 >> 7) & 0xFF] += 1
    top15 = [e for e, _ in exp_counts.most_common(15)]
    lut = top15 + [0] * (16 - len(top15))
    lut[15] = 0
    exp_to_code = {e: idx for idx, e in enumerate(top15)}

    sm = bytearray(rows * cols)
    ex = bytearray(rows * (cols // 2))
    rowptr = [0]
    ecol: list[int] = []
    ev_u16: list[int] = []

    for r, row in enumerate(bf16_rows):
        for c, u16 in enumerate(row):
            if (u16 & 0x7FFF) == 0:
                code = 15
                sm_byte = 0
            else:
                e = (u16 >> 7) & 0xFF
                if e in exp_to_code:
                    code = exp_to_code[e]
                    sm_byte = ((u16 >> 8) & 0x80) | (u16 & 0x7F)
                else:
                    code = 15
                    sm_byte = 0
                    ecol.append(c)
                    ev_u16.append(u16)
            sm[r * cols + c] = sm_byte
            ex_idx = r * (cols // 2) + (c >> 1)
            if c & 1:
                ex[ex_idx] |= (code & 0xF) << 4
            else:
                ex[ex_idx] = code & 0xF
        rowptr.append(len(ecol))

    nbytes = len(sm) + len(ex) + len(rowptr) * 4 + len(ecol) * 4 + len(ev_u16) * 4
    return {
        "rows": rows,
        "cols": cols,
        "sm": sm,
        "ex": ex,
        "lut": lut,
        "rowptr": rowptr,
        "ecol": ecol,
        "ev_u16": ev_u16,
        "nbytes": nbytes,
    }


def _unpack_p12_ref(packed: dict) -> list[list[int]]:
    rows, cols = packed["rows"], packed["cols"]
    sm, ex, lut = packed["sm"], packed["ex"], packed["lut"]
    rowptr, ecol, ev_u16 = packed["rowptr"], packed["ecol"], packed["ev_u16"]
    out: list[list[int]] = []
    for r in range(rows):
        row = [0] * cols
        for c in range(cols):
            b = ex[r * (cols // 2) + (c >> 1)]
            code = (b >> 4) if (c & 1) else (b & 0xF)
            if code == 15:
                row[c] = 0
            else:
                s_m = sm[r * cols + c]
                sign = (s_m & 0x80) << 8
                mant = s_m & 0x7F
                row[c] = sign | (lut[code] << 7) | mant
        for k in range(rowptr[r], rowptr[r + 1]):
            row[ecol[k]] = ev_u16[k]
        out.append(row)
    return out


class TestP12FormatReference(unittest.TestCase):
    def _assert_bit_exact(self, rows: list[list[int]]) -> dict:
        packed = _pack_p12_ref(rows)
        reconstructed = _unpack_p12_ref(packed)
        mismatches = 0
        for r_orig, r_rec in zip(rows, reconstructed):
            for u_orig, u_rec in zip(r_orig, r_rec):
                expected = 0 if (u_orig & 0x7FFF) == 0 else u_orig
                if u_rec != expected:
                    mismatches += 1
        self.assertEqual(mismatches, 0)
        return packed

    def test_bit_exact_four_distributions(self):
        rng = random.Random(42)
        R, C = 128, 256
        normal = [[_f32_to_bf16_u16(rng.gauss(0.0, 0.02)) for _ in range(C)] for _ in range(R)]
        p_norm = self._assert_bit_exact(normal)
        bits_per_w = (p_norm["nbytes"] * 8.0) / (R * C)
        self.assertLess(bits_per_w, 12.25)
        self.assertLess(len(p_norm["ecol"]) / (R * C), 0.005)

        bimodal = [list(row) for row in normal]
        for r in range(0, 8):
            bimodal[r] = [(3 << 7) | (c & 0x7F) for c in range(C)]
        self._assert_bit_exact(bimodal)

        extreme = [list(row) for row in normal]
        extreme[0][0] = _f32_to_bf16_u16(1e-20)
        extreme[0][1] = _f32_to_bf16_u16(1e8)
        extreme[0][2] = 0x8000
        extreme[0][3] = 0x0001
        extreme[0][4] = 0x8001
        self._assert_bit_exact(extreme)

        wide = [[((rng.randint(1, 254)) << 7) | rng.randint(0, 127) for _ in range(C)] for _ in range(R)]
        p_wide = self._assert_bit_exact(wide)
        esc_rate = len(p_wide["ecol"]) / (R * C)
        self.assertGreater(esc_rate, 0.05)
        self.assertGreater(p_wide["nbytes"], R * C * 2)

    def test_sm70_fp16_exact_window_110_to_142(self):
        for e in range(110, 143):
            for sign in (0, 1):
                for m in range(128):
                    bf16_u16 = (sign << 15) | (e << 7) | m
                    f32_val = struct.unpack("<f", struct.pack("<I", bf16_u16 << 16))[0]
                    fp16_bytes = struct.pack("<e", f32_val)
                    f16_back = struct.unpack("<e", fp16_bytes)[0]
                    self.assertEqual(f16_back, f32_val, f"rounding loss at exp={e}, m={m}")

        u_109 = (109 << 7) | 1
        f_109 = struct.unpack("<f", struct.pack("<I", u_109 << 16))[0]
        self.assertNotEqual(struct.unpack("<e", struct.pack("<e", f_109))[0], f_109)
        u_143 = (143 << 7) | 0
        f_143 = struct.unpack("<f", struct.pack("<I", u_143 << 16))[0]
        with self.assertRaises(OverflowError):
            struct.pack("<e", f_143)

    def test_p12_kv_sizes_invariant_across_block_sizes(self):
        expected = {128: (208, 15.625), 256: (400, 20.3125), 512: (784, 22.65625)}
        for D, (exp_rec, exp_pct) in expected.items():
            rec = ((D + D // 2 + 16) + 15) & ~15
            self.assertEqual(rec, exp_rec)
            for block_size in (16, 64):
                esc_per_block = max(32, block_size * 2)
                pool_b_per_tok = (esc_per_block * 4) / block_size
                self.assertEqual(pool_b_per_tok, 8.0)
                net_saved_pct = (1.0 - (rec + pool_b_per_tok) / (D * 2)) * 100.0
                self.assertAlmostEqual(net_saved_pct, exp_pct, places=4)

    def test_fp8_e5m2_to_fp16_shift8_bit_identity(self):
        for b in range(256):
            sign = (b >> 7) & 1
            exp = (b >> 2) & 0x1F
            mant = b & 0x3
            fp16_u16 = b << 8
            fp16_val = struct.unpack("<e", struct.pack("<H", fp16_u16))[0]
            if exp == 31:
                if mant == 0:
                    self.assertTrue(math.isinf(fp16_val))
                    self.assertEqual(math.copysign(1.0, fp16_val) < 0, bool(sign))
                else:
                    self.assertTrue(math.isnan(fp16_val))
            elif exp == 0:
                expected = (-1.0 if sign else 1.0) * (mant / 4.0) * (2.0 ** -14)
                self.assertEqual(fp16_val, expected)
                self.assertEqual(math.copysign(1.0, fp16_val) < 0, bool(sign))
            else:
                expected = (-1.0 if sign else 1.0) * (1.0 + mant / 4.0) * (2.0 ** (exp - 15))
                self.assertEqual(fp16_val, expected)


if __name__ == "__main__":
    unittest.main()


class TestReproAndMetrics(unittest.TestCase):
    def test_nll_compare_paired_se_and_z(self):
        import sys
        from pathlib import Path
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools" / "repro"))
        import nll_eval

        ref = {"pieces": [{"id": f"p{i}", "n_tokens": 100, "nll_sum": 200.0, "mean_nll": 2.0} for i in range(4)]}
        cand = {"pieces": [{"id": f"p{i}", "n_tokens": 100, "nll_sum": 200.0 + (i - 1.5) * 0.1, "mean_nll": 2.0 + (i - 1.5) * 0.001} for i in range(4)]}
        cmp = nll_eval.compare_records(ref, cand)
        self.assertEqual(cmp["n_pieces"], 4)
        self.assertAlmostEqual(cmp["delta_nll"], 0.0, places=6)
        self.assertGreater(cmp["se"], 0.0)
        self.assertAlmostEqual(cmp["z"], 0.0, places=6)

    def test_ruler_prompt_builders_embed_all_targets(self):
        import sys
        from pathlib import Path
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools" / "repro"))
        import ruler_eval

        p_mk, ans_mk = ruler_eval.build_mk_niah_prompt(4096, seed=7)
        self.assertEqual(len(ans_mk), 4)
        for v in ans_mk.values():
            self.assertIn(v, p_mk)
        p_vt, ans_vt = ruler_eval.build_vt_prompt(4096, seed=9)
        self.assertIn(ans_vt, p_vt)
        self.assertIn("X_FINAL", p_vt)
