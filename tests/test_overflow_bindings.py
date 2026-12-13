import unittest
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import torch

from yuzuri_1cat.hooks.cpu_overflow import _qsa_hot_cache as cache
from yuzuri_1cat.hooks.cpu_overflow import _shm_p12 as shm
from yuzuri_1cat.hooks.cpu_overflow import _v2_graphs as graphs
from yuzuri_1cat.hooks.p12_linear import pack_gpu


class TestBindings(unittest.TestCase):
    def test_publish_and_wait(self):
        lib = Mock()
        with patch.object(cache, "_load_qsa_span_lib", return_value=lib):
            for role in (1, 2):
                kv = NS(_yuzuri_shm_role=role, _yuzuri_shm_hdr=NS(data_ptr=lambda: 123),
                        _yuzuri_shm_seq=torch.tensor([6]))
                shm._sync_shm_write_py(kv)
                self.assertEqual(kv._yuzuri_shm_seq.item(), 7)
        lib.p12_shm_publish.assert_called_once_with(123, 7)
        lib.p12_shm_wait.assert_called_once_with(123, 7)

    def test_graph_stage_reuse(self):
        kv = torch.empty(1, 2, 16, 1, 8)
        kv._yuzuri_cpu_overflow = torch.empty_like(kv)
        kv._yuzuri_n_gpu = 1
        layer = NS(kv_cache=kv, layer_name="test")
        self.assertIs(graphs._QsaSpanHotCache, cache._QsaSpanHotCache)
        fake = Mock()
        with patch.dict(shm._STATE, qsa_layers=[layer], logged_span_cache=True), \
             patch.dict(cache._QSA_SPAN_CACHE, clear=True), \
             patch.dict(cache._QSA_STAGE_CACHE, clear=True), \
             patch.object(graphs, "_QsaSpanHotCache", side_effect=lambda **kw: Mock(**kw)) as ctor:
            for _ in range(2):
                graphs._prepare_qsa_stages(kv.device, 64, fake)
            ctor.assert_called_once()
            self.assertIn(("dec_wr", (0, kv.dtype, 1, 8)), cache._QSA_STAGE_CACHE)
            self.assertEqual(fake.empty.call_count, 2)

    def test_real_packer_global_lut(self):
        exps = list(range(90, 120, 2))
        words = [e << 7 for e in exps] * 2 + [121 << 7, -32768]
        w = torch.tensor(words, dtype=torch.int16).view(torch.bfloat16).reshape(2, 16)
        for chunk in (1, 2):
            packed = pack_gpu(w, "cpu", chunk_rows=chunk)
            self.assertEqual(packed["exp_lut"].tolist(), exps + [0])
            self.assertEqual(packed["rowptr"].tolist(), [0, 0, 1])
            self.assertEqual(packed["ecol"].tolist(), [14])
            self.assertEqual(packed["ev"].item(), w[1, 14].item())
            self.assertEqual(packed["ex"][1, -1].item(), 255)
