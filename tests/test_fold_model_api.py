"""Unit tests for the engine-agnostic PyTorch BF16 -> p12 transparent MOD API."""
from __future__ import annotations

import unittest

import torch
import torch.nn as nn

import koyori
import llm_fold12


class FoldModelApiTests(unittest.TestCase):
    def test_pack_unpack_bit_exact_with_escapes_and_neg_zero(self) -> None:
        torch.manual_seed(0)
        w = torch.randn(32, 64, dtype=torch.bfloat16)
        # Inject -0.0 and rare exponents (tiny/huge values) to exercise CSR escapes.
        w[0, 0] = torch.tensor(-0.0, dtype=torch.bfloat16)
        w[1, 3] = torch.tensor(1e20, dtype=torch.bfloat16)
        w[7, 19] = torch.tensor(-1e-20, dtype=torch.bfloat16)

        packed = koyori.pack_bf16(w)
        rec = koyori.unpack_bf16(*packed)

        expected = w.clone()
        expected[0, 0] = torch.tensor(0.0, dtype=torch.bfloat16)
        self.assertTrue(torch.equal(rec.view(torch.uint16), expected.view(torch.uint16)))

    def test_fold_model_transparent_parity_and_savings(self) -> None:
        torch.manual_seed(42)
        model = nn.Sequential(
            nn.Linear(64, 128, dtype=torch.bfloat16),
            nn.SiLU(),
            nn.Linear(128, 64, dtype=torch.bfloat16),
        ).eval()
        x = torch.randn(4, 64, dtype=torch.bfloat16)
        with torch.no_grad():
            ref = model(x)

        summary = koyori.fold_model(model)
        self.assertEqual(summary.folded, 2)
        self.assertEqual(summary.skipped, 0)
        self.assertLess(summary.p12_bytes, summary.bf16_bytes)
        self.assertLess(summary.compression_ratio, 0.80)
        self.assertIsInstance(model[0], koyori.P12Linear)
        self.assertIsInstance(model[2], koyori.P12Linear)

        with torch.no_grad():
            out = model(x)
        self.assertEqual(out.dtype, torch.bfloat16)
        self.assertTrue(torch.equal(out, ref))

    def test_fold_model_respects_exclude_and_non_bf16(self) -> None:
        class TinyNet(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.proj = nn.Linear(32, 32, dtype=torch.bfloat16)
                self.fp32_head = nn.Linear(32, 16, dtype=torch.float32)
                self.lm_head = nn.Linear(32, 16, dtype=torch.bfloat16)

        net = TinyNet()
        summary = koyori.fold_model(net, exclude=("lm_head",))
        self.assertEqual(summary.folded, 1)
        self.assertEqual(summary.skipped, 2)
        self.assertIsInstance(net.proj, koyori.P12Linear)
        self.assertIsInstance(net.fp32_head, nn.Linear)
        self.assertIsInstance(net.lm_head, nn.Linear)

    def test_p12_linear_dtype_cast_preserves_escape_fp32(self) -> None:
        torch.manual_seed(7)
        lin = nn.Linear(64, 32, bias=False, dtype=torch.bfloat16)
        with torch.no_grad():
            lin.weight[0, :24] = (2.0 ** torch.arange(-12, 12, dtype=torch.float32)).to(torch.bfloat16)
            lin.weight[0, 0] = torch.tensor(1e20, dtype=torch.bfloat16)
            lin.weight[3, 17] = torch.tensor(-1e-20, dtype=torch.bfloat16)
        p12 = koyori.P12Linear.from_linear(lin)
        self.assertGreater(p12.p12_eval.numel(), 0)
        ref = p12.dequantize().clone()

        for cast in (lambda m: m.to(torch.bfloat16), lambda m: m.half(), lambda m: m.to(torch.float64)):
            cast(p12)
            self.assertEqual(p12.p12_eval.dtype, torch.float32)
            self.assertTrue(torch.equal(p12.dequantize().view(torch.uint16), ref.view(torch.uint16)))

    def test_legacy_llm_fold12_import_alias(self) -> None:
        self.assertIs(llm_fold12.fold_model, koyori.fold_model)
        self.assertIs(llm_fold12.P12Linear, koyori.P12Linear)


if __name__ == "__main__":
    unittest.main()
