"""Bit-exact roundtrip, multi-shard TP, and Qwen4 PLE hook tests for p12_ple."""
from __future__ import annotations

import os
import types
import unittest

import torch

from yuzuri_1cat.hooks import p12_ple


def _normalize_neg_zero(t: torch.Tensor) -> torch.Tensor:
    u = t.view(torch.int16).clone()
    u[u == -32768] = 0
    return u


class TestP12PleRoundtrip(unittest.TestCase):
    def setUp(self):
        if p12_ple._libs.find_lib("libp12_ple.so", ("YUZURI_1CAT_P12_PLE_LIB",)) is None:
            self.skipTest("libp12_ple.so not built (run ./setup.sh)")

    def test_bit_exact_roundtrip_normal_and_edge_cases(self):
        torch.manual_seed(42)
        rows, dim = 4096, 128
        w = (torch.randn(rows, dim, dtype=torch.float32) * 0.02).to(torch.bfloat16)

        # Inject edge cases: +0.0, -0.0, wide exponents (guaranteed escapes), subnormals.
        w[0, 0] = torch.tensor(0.0, dtype=torch.bfloat16)
        w[0, 1] = torch.tensor(-0.0, dtype=torch.bfloat16)
        w[1, 0] = torch.tensor(1e20, dtype=torch.bfloat16)
        w[1, 1] = torch.tensor(-1e-25, dtype=torch.bfloat16)
        w[1, 2] = torch.tensor(1e-39, dtype=torch.bfloat16)  # subnormal
        w[2, :] = torch.tensor(
            [(-1.0) ** i * (2.0 ** (i - 64)) for i in range(dim)],
            dtype=torch.bfloat16,
        )
        w[rows - 1, dim - 1] = torch.tensor(3.5e30, dtype=torch.bfloat16)

        table = p12_ple.P12PackedEmbeddingTable(
            num_embeddings=rows,
            embedding_dim=dim,
            num_shards=1,
            output_dtype=torch.bfloat16,
        )
        self.assertTrue(table.load_shard(0, w))

        ids = torch.arange(rows, dtype=torch.int64)
        got = table.gather(ids)
        self.assertEqual(got.dtype, torch.bfloat16)
        self.assertEqual(got.shape, (rows, dim))
        self.assertTrue(
            torch.equal(_normalize_neg_zero(got), _normalize_neg_zero(w)),
            "BF16 roundtrip must have 0 bit mismatches",
        )

        # Random gather with 2D shape [tokens, ngram_heads]
        rand_ids = torch.randint(0, rows, (17, 16), dtype=torch.int64)
        got2 = table.gather(rand_ids)
        ref2 = w[rand_ids]
        self.assertEqual(got2.shape, (17, 16, dim))
        self.assertTrue(torch.equal(_normalize_neg_zero(got2), _normalize_neg_zero(ref2)))

    def test_output_dtypes_fp16_and_fp32(self):
        torch.manual_seed(7)
        rows, dim = 512, 128
        w = (torch.randn(rows, dim, dtype=torch.float32) * 0.05).to(torch.bfloat16)
        w[10, 5] = torch.tensor(123.5, dtype=torch.bfloat16)
        w[10, 6] = torch.tensor(-1e-6, dtype=torch.bfloat16)

        table = p12_ple.P12PackedEmbeddingTable(rows, dim, num_shards=1)
        table.load_shard(0, w)
        ids = torch.tensor([0, 10, 11, 511, 10], dtype=torch.int64)

        got_fp16 = table.gather(ids, out_dtype=torch.float16)
        ref_fp16 = w[ids].to(torch.float16)
        self.assertTrue(torch.equal(got_fp16.view(torch.uint16), ref_fp16.view(torch.uint16)))

        got_fp32 = table.gather(ids, out_dtype=torch.float32)
        ref_fp32 = w[ids].to(torch.float32)
        self.assertTrue(torch.equal(got_fp32, ref_fp32))

    def test_multishard_streaming_and_unaligned_tp_boundaries(self):
        torch.manual_seed(123)
        total_rows, num_shards, dim = 1000, 8, 128
        shard_size = 125
        full = (torch.randn(total_rows, dim, dtype=torch.float32) * 0.03).to(torch.bfloat16)
        # Put escapes across shard boundaries
        for r in (0, 124, 125, 180, 249, 250, 629, 999):
            full[r, 3] = torch.tensor(1e18, dtype=torch.bfloat16)

        # Unaligned TP partition: [180, 630) crosses shards 1, 2, 3, 4, 5
        tp_start, tp_end = 180, 630
        table = p12_ple.P12PackedEmbeddingTable(
            num_embeddings=total_rows,
            embedding_dim=dim,
            num_shards=num_shards,
            shard_size=shard_size,
            tp_start=tp_start,
            tp_end=tp_end,
            output_dtype=torch.bfloat16,
        )
        loaded_flags = []
        for s in range(num_shards):
            start = s * shard_size
            shard_w = full[start : start + shard_size]
            loaded_flags.append(
                table.load_shard(s, shard_w, checkpoint_start=start, tp_start=tp_start, tp_end=tp_end)
            )
        self.assertEqual(loaded_flags, [False, True, True, True, True, True, False, False])

        local_count = tp_end - tp_start
        ids = torch.arange(local_count, dtype=torch.int64)
        got = table.gather(ids)
        ref = full[tp_start:tp_end]
        self.assertTrue(torch.equal(_normalize_neg_zero(got), _normalize_neg_zero(ref)))

        # Out-of-range IDs safely zero-fill
        oob = table.gather(torch.tensor([-1, local_count + 5], dtype=torch.int64))
        self.assertTrue(torch.all(oob == 0))

    def test_compression_ratio(self):
        torch.manual_seed(99)
        rows, dim = 16384, 128
        w = (torch.randn(rows, dim, dtype=torch.float32) * 0.02).to(torch.bfloat16)
        table = p12_ple.P12PackedEmbeddingTable(rows, dim, num_shards=4)
        shard_size = rows // 4
        for s in range(4):
            table.load_shard(s, w[s * shard_size : (s + 1) * shard_size])
        st = table.stats()
        self.assertEqual(st["shards_loaded"], 4)
        self.assertEqual(st["rows"], rows)
        self.assertGreaterEqual(st["saved_pct"], 24.0)

    def test_qwen4_ngram_hook_end_to_end(self):
        torch.manual_seed(2026)
        total_rows, num_shards, head_dim, ngram_heads = 256, 4, 128, 16
        shard_size = total_rows // num_shards
        full = (torch.randn(total_rows, head_dim, dtype=torch.float32) * 0.02).to(torch.bfloat16)
        full[7, 11] = torch.tensor(1e20, dtype=torch.bfloat16)

        # Build a lightweight mock of vllm.models.qwen4_exp.nvidia.ple_layer
        mock_mod = types.ModuleType("mock_ple_layer")
        mock_mod.PLE_SHARD_PREFIX = "ngram_embedding.shard_"
        mock_mod.is_offload_process = lambda: True

        class _ShardIdx:
            org_vocab_start_index = 0
            org_vocab_end_index = total_rows
            num_org_vocab_padding = 0
            added_vocab_start_index = total_rows
            added_vocab_end_index = total_rows

        class _MockVPE:
            def __init__(self, num_embeddings, embedding_dim, params_dtype=torch.bfloat16, **_kw):
                self.org_vocab_size = num_embeddings
                self.embedding_dim = embedding_dim
                self.params_dtype = params_dtype
                self.tp_size = 1
                self.shard_indices = _ShardIdx()
                self.weight_loader = lambda *a, **k: None
                self.weight = torch.empty((num_embeddings, embedding_dim), dtype=params_dtype)

        class _MockNGramEmb:
            def __init__(self):
                self.split_ngram_parts = num_shards
                self.head_dim = head_dim
                self.ngram_heads = ngram_heads
                self.embedding_dim = ngram_heads * head_dim
                self.layer_name = "layers.1.ple.ple_embedding"
                self._packed_gguf = False
                self._file_backed_shards = False
                self.ngram_embedding = mock_mod.VocabParallelEmbedding(
                    total_rows, head_dim, params_dtype=torch.bfloat16, quant_method=None
                )

            def compute_ngram_ids(self, input_ids, query_start_loc, ngram_context):
                return ngram_context

            def load_weights(self, weights):
                return {name for name, _ in weights}

            def forward_impl(self, hidden_states, input_ids, query_start_loc, ngram_context, output_buffer=None):
                raise AssertionError("original forward_impl should not run when p12_ple is active")

        mock_mod.VocabParallelEmbedding = _MockVPE
        mock_mod.Qwen4ExpNGramEmbedding = _MockNGramEmb

        old_env = os.environ.get("YUZURI_1CAT_P12_PLE")
        os.environ["YUZURI_1CAT_P12_PLE"] = "1"
        try:
            p12_ple._hook_ple_layer(mock_mod)
            inst = mock_mod.Qwen4ExpNGramEmbedding()
            # Uncompressed weight must NOT be materialized (0-row placeholder).
            self.assertEqual(tuple(inst.ngram_embedding.weight.shape), (0, head_dim))
            self.assertIsNotNone(inst._p12_ple_table)

            shards = [
                (f"ngram_embedding.shard_{s}.weight", full[s * shard_size : (s + 1) * shard_size])
                for s in range(num_shards)
            ]
            loaded = inst.load_weights(shards)
            self.assertIn("ngram_embedding.weight", loaded)

            # Test offload output_buffer path
            num_tokens = 5
            ids = torch.randint(0, total_rows, (num_tokens, ngram_heads), dtype=torch.int64)
            out_buf = torch.empty((num_tokens, ngram_heads * head_dim), dtype=torch.bfloat16)
            got_offload = inst.forward_impl(
                torch.empty((num_tokens, head_dim), dtype=torch.bfloat16),
                torch.arange(num_tokens, dtype=torch.int64),
                torch.tensor([0, num_tokens], dtype=torch.int64),
                ids,
                output_buffer=out_buf,
            )
            ref = full[ids].reshape(num_tokens, ngram_heads * head_dim)
            self.assertTrue(torch.equal(_normalize_neg_zero(got_offload), _normalize_neg_zero(ref)))

            # Test direct (non-offload) path
            got_direct = inst.forward_impl(
                torch.empty((num_tokens, head_dim), dtype=torch.bfloat16),
                torch.arange(num_tokens, dtype=torch.int64),
                torch.tensor([0, num_tokens], dtype=torch.int64),
                ids,
                output_buffer=None,
            )
            self.assertTrue(torch.equal(_normalize_neg_zero(got_direct), _normalize_neg_zero(ref)))
        finally:
            if old_env is None:
                os.environ.pop("YUZURI_1CAT_P12_PLE", None)
            else:
                os.environ["YUZURI_1CAT_P12_PLE"] = old_env


if __name__ == "__main__":
    unittest.main()


def test_cuda_uva_cudagraph_bitexact():
    if not torch.cuda.is_available():
        return
    from yuzuri_1cat.hooks.p12_ple import P12PackedEmbeddingTable

    torch.manual_seed(7)
    n_shards, rows, dim = 4, 256, 128
    refs = [torch.randn(rows, dim, dtype=torch.bfloat16) for _ in range(n_shards)]
    table = P12PackedEmbeddingTable(
        num_embeddings=n_shards * rows,
        embedding_dim=dim,
        num_shards=n_shards,
        shard_size=rows,
        output_dtype=torch.float16,
    )
    for idx, w in enumerate(refs):
        table.load_shard(idx, w)
    table.prepare_cuda_uva("cuda")

    M = 4
    static_ids = torch.randint(0, n_shards * rows, (M,), dtype=torch.int64, device="cuda")
    # Warmup
    _ = table.gather(static_ids, out_dtype=torch.float16)
    torch.cuda.synchronize()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        static_out = table.gather(static_ids, out_dtype=torch.float16)

    new_ids = torch.randint(0, n_shards * rows, (M,), dtype=torch.int64, device="cuda")
    static_ids.copy_(new_ids)
    g.replay()
    torch.cuda.synchronize()

    full_ref = torch.cat(refs, dim=0)
    expected = full_ref[new_ids.cpu()].to(torch.float16)
    got = static_out.cpu()
    assert torch.equal(got.view(torch.uint16), expected.view(torch.uint16))
