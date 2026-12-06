import os
import sys
import types
import unittest
from unittest import mock

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))

import torch


class Test1CatMainCompat(unittest.TestCase):
    def test_qsa_head_pad_steps_aside_when_allow_pad_heads_present(self):
        from yuzuri_1cat import _features
        from yuzuri_1cat.hooks import qsa_sm70_head_pad as mod

        fake = types.ModuleType("fake_qsa_ops")
        def orig_attn(*a, **kw):
            return "orig"
        def shape_ok(q, kc, vc, allow_pad_heads=False):
            return True
        fake.qsa_sparse_paged_attention = orig_attn
        fake._qsa_sparse_paged_attention_sm70_xqa_page4 = lambda *a, **kw: None
        fake._qsa_xqa_page4_shape_supported = shape_ok
        fake._qsa_output_gate = lambda *a, **kw: None

        mod._hook_qsa_ops(fake)
        self.assertIs(fake.qsa_sparse_paged_attention, orig_attn)
        self.assertEqual(_features._STATE.get(mod.HOOK, [None])[0], "tree")

    def test_qsa_head_pad_forwards_extra_kwargs(self):
        from yuzuri_1cat.hooks import qsa_sm70_head_pad as mod

        seen = {}
        fake = types.ModuleType("fake_qsa_ops_legacy")
        def orig_attn(*args, **kwargs):
            seen.update(kwargs)
            return args[7] if len(args) > 7 else kwargs.get("output")
        def shape_ok(q, kc, vc):
            return False
        fake.qsa_sparse_paged_attention = orig_attn
        fake._qsa_sparse_paged_attention_sm70_xqa_page4 = lambda *a, **kw: None
        fake._qsa_xqa_page4_shape_supported = shape_ok
        fake._qsa_output_gate = lambda *a, **kw: None

        mod._hook_qsa_ops(fake)
        self.assertTrue(getattr(fake.qsa_sparse_paged_attention, "_yuzuri_head_pad_wrapped", False))
        q = torch.zeros((2, 6, 256), dtype=torch.float16)
        out = torch.zeros_like(q)
        fake.qsa_sparse_paged_attention(
            q, None, None, None, None, None, 1.0,
            output=out, k_scale_cache="ks", v_scale_cache="vs",
        )
        self.assertEqual(seen.get("k_scale_cache"), "ks"); self.assertEqual(seen.get("v_scale_cache"), "vs")

    def test_p12_kv_esc_per_block_scales_with_block_size(self):
        from yuzuri_1cat.hooks import p12_kv

        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("YUZURI_1CAT_P12_KV_ESC_PER_BLOCK", None)
            impl16 = types.SimpleNamespace()
            *_, esc16 = p12_kv._ensure_layer_rings(impl16, torch.device("cpu"), 2, 1, block_size=16)
            self.assertEqual(esc16, 32)
            impl2048 = types.SimpleNamespace()
            *_, esc2048 = p12_kv._ensure_layer_rings(impl2048, torch.device("cpu"), 2, 1, block_size=2048)
            self.assertEqual(esc2048, 4096)

        with mock.patch.dict(os.environ, {"YUZURI_1CAT_P12_KV_ESC_PER_BLOCK": "64"}):
            impl_ov = types.SimpleNamespace()
            *_, esc_ov = p12_kv._ensure_layer_rings(impl_ov, torch.device("cpu"), 2, 1, block_size=2048)
            self.assertEqual(esc_ov, 64)

    def test_v2_overflow_keeps_indexer_on_gpu_and_records_layer_n_gpu(self):
        from yuzuri_1cat.hooks import cpu_overflow_kv as mod

        fake = types.ModuleType("fake_attn_utils_v2")
        def allocate_host_kv_cache_pool(kv_cache_config, device):
            return {}
        def _allocate_kv_cache(kv_cache_config, shared_layers, device):
            return {}
        def _reshape_kv_cache(attn_groups, kv_cache_raw_tensors, *args, **kwargs):
            return {
                "qsa.main": kv_cache_raw_tensors["qsa.main"].view(torch.float16).view(-1, 2, 4, 1, 8),
                "qsa.indexer.raw_key_cache": kv_cache_raw_tensors["qsa.indexer.raw_key_cache"].view(torch.float16).view(-1, 4, 8),
            }
        def build_attn_metadata(attn_groups, num_reqs, num_tokens, *args, **kwargs):
            return kwargs["meta_out"]

        fake.allocate_host_kv_cache_pool = allocate_host_kv_cache_pool
        fake._allocate_kv_cache = _allocate_kv_cache
        fake._reshape_kv_cache = _reshape_kv_cache
        fake.build_attn_metadata = build_attn_metadata

        saved_state = dict(mod._STATE)
        try:
            with mock.patch.dict(os.environ, {"YUZURI_1CAT_CPU_OVERFLOW_GB": "0.000001"}):
                with mock.patch.object(mod, "_overflow_bytes", return_value=256 * 10):
                    with mock.patch.object(mod, "_use_pinned_overflow", return_value=False):
                        mod._hook_attn_utils_v2(fake)
                        cfg = types.SimpleNamespace(
                            num_blocks=20,
                            kv_cache_tensors=[
                                types.SimpleNamespace(size=20 * 256, host_backed=False, shared_by=["qsa.main"]),
                                types.SimpleNamespace(size=20 * 64, host_backed=False, shared_by=["qsa.indexer.raw_key_cache"]),
                            ],
                        )
                        raw = fake._allocate_kv_cache(cfg, {}, torch.device("cpu"))
                        self.assertIn("qsa.main", mod._STATE["cpu_raw"])
                        self.assertNotIn("qsa.indexer.raw_key_cache", mod._STATE["cpu_raw"])
                        self.assertEqual(raw["qsa.indexer.raw_key_cache"].numel(), 20 * 64)

                        caches = fake._reshape_kv_cache(None, raw)
                        self.assertTrue(hasattr(caches["qsa.main"], "_yuzuri_cpu_overflow"))
                        self.assertFalse(hasattr(caches["qsa.indexer.raw_key_cache"], "_yuzuri_cpu_overflow"))
                        ng = mod._STATE["layer_n_gpu"]["qsa.main"]
                        self.assertEqual(ng, caches["qsa.main"]._yuzuri_n_gpu)

                        # Overflow block sets step_has_overflow=True; unrelated meta dict does not clobber it.
                        meta_ovf = {"qsa.main": types.SimpleNamespace(block_table=torch.tensor([[0, ng]]))}
                        fake.build_attn_metadata(None, 1, 4, meta_out=meta_ovf)
                        self.assertTrue(mod._STATE["step_has_overflow"])
                        fake.build_attn_metadata(None, 1, 4, meta_out={"other.layer": types.SimpleNamespace(block_table=torch.tensor([[0]]))})
                        self.assertTrue(mod._STATE["step_has_overflow"])
        finally:
            mod._STATE.clear()
            mod._STATE.update(saved_state)



    def test_v2_worker_n_gpu_matches_engine_core_split_exact(self):
        """Regression: v2 Worker n_gpu must match EngineCore _compute_split_for_config exactly
        (a 1-block mismatch puts an unallocated block into FreeKVCacheBlockQueue GPU tier)."""
        import os
        import types
        import torch
        from yuzuri_1cat.hooks import cpu_overflow_kv as ovf

        # Replicate Qwen4 512K geometry where floor(n_gpu) != num_blocks - floor(n_cpu)
        num_blocks = 1070
        idx_t = types.SimpleNamespace(size=380 * (1 << 20), shared_by=["layer.0.raw_key_cache"], host_backed=False)
        kv_t = types.SimpleNamespace(size=num_blocks * (6 * (1 << 20)), shared_by=["layer.0.qsa", "layer.0.gdn"], host_backed=False)
        cfg = types.SimpleNamespace(num_blocks=num_blocks, kv_cache_tensors=[idx_t, kv_t])
        ob = int(5.73 * (1 << 30))
        eng_n_gpu, eng_n_cpu, _ = ovf._compute_split_for_config(cfg, ob)
        self.assertGreater(eng_n_gpu, 0)
        self.assertGreater(eng_n_cpu, 0)

        # Now allocate with scaled-down byte sizes sharing the same fractional ratio
        scale = 1 << 14
        idx_s = types.SimpleNamespace(size=(idx_t.size // scale // num_blocks) * num_blocks, shared_by=idx_t.shared_by, host_backed=False)
        kv_s = types.SimpleNamespace(size=(kv_t.size // scale // num_blocks) * num_blocks, shared_by=kv_t.shared_by, host_backed=False)
        cfg_s = types.SimpleNamespace(num_blocks=num_blocks, kv_cache_tensors=[idx_s, kv_s])
        ob_s = ob // scale
        exp_n_gpu, exp_n_cpu, _ = ovf._compute_split_for_config(cfg_s, ob_s)

        fake_mod = types.SimpleNamespace(
            _allocate_kv_cache=lambda kv_cache_config, shared_layers, device: {},
            _reshape_kv_cache=lambda attn_groups, kv_cache_raw_tensors, *a, **k: {},
            build_attn_metadata=lambda attn_groups, num_reqs, num_tokens, *a, **k: {},
            allocate_host_kv_cache_pool=lambda kv_cache_config, device: {},
        )
        old_env = os.environ.get("YUZURI_1CAT_CPU_OVERFLOW_GIB")
        old_state = dict(ovf._STATE)
        try:
            os.environ["YUZURI_1CAT_CPU_OVERFLOW_GIB"] = str(ob_s / (1 << 30))
            ovf._hook_attn_utils_v2(fake_mod)
            raw = fake_mod._allocate_kv_cache(cfg_s, {}, torch.device("cpu"))
            self.assertEqual(ovf._STATE["n_gpu"], exp_n_gpu)
            self.assertEqual(ovf._STATE["n_cpu"], exp_n_cpu)
            self.assertEqual(raw["layer.0.qsa"].numel(), (kv_s.size // num_blocks) * exp_n_gpu)
        finally:
            if old_env is None:
                os.environ.pop("YUZURI_1CAT_CPU_OVERFLOW_GIB", None)
            else:
                os.environ["YUZURI_1CAT_CPU_OVERFLOW_GIB"] = old_env
            ovf._STATE.clear()
            ovf._STATE.update(old_state)


    def test_split_full_cg_dispatch_and_eagle_multistep_bypass(self):
        import types
        import yuzuri_1cat.hooks.cpu_overflow_kv as mod

        class FakeMode:
            FULL = "FULL"
            PIECEWISE = "PIECEWISE"
            NONE = "NONE"

        class FakeDesc:
            def __init__(self, cg_mode, num_tokens, num_reqs=1):
                self.cg_mode = cg_mode
                self.num_tokens = num_tokens
                self.num_reqs = num_reqs
            def __eq__(self, o):
                return (self.cg_mode, self.num_tokens, self.num_reqs) == (o.cg_mode, o.num_tokens, o.num_reqs)
            def __hash__(self):
                return hash((self.cg_mode, self.num_tokens, self.num_reqs))

        class FakeMgr:
            def __init__(self):
                self._graphs_captured = True
                self._candidates = []
                self._yuzuri_split_graphs = {}

            def dispatch(self, num_reqs, num_tokens, uniform_token_count):
                return FakeDesc(FakeMode.FULL, num_tokens, num_reqs)

            def capture(self, *a, **k):
                return {}

            def run_fullgraph(self, desc):
                return "ORIG_FULL"

        fake_mod = types.SimpleNamespace(
            CudaGraphManager=FakeMgr,
            ModelCudaGraphManager=None,
            BatchExecutionDescriptor=FakeDesc,
            _is_compatible=lambda *a, **k: False,
        )
        import sys
        saved_cfg = sys.modules.get("vllm.config")
        sys.modules["vllm.config"] = types.SimpleNamespace(CUDAGraphMode=FakeMode)
        old_ob = mod._overflow_bytes
        old_ovf = mod._STATE["step_has_overflow"]
        try:
            mod._overflow_bytes = lambda: 1 << 30
            mod._hook_v2_cudagraph(fake_mod)
            mgr = FakeMgr()
            d4 = FakeDesc(FakeMode.FULL, 4, 1)
            mgr.dispatch = FakeMgr.dispatch.__get__(mgr, FakeMgr)
            # Without split graph, overflow downgrades FULL -> NONE
            mod._STATE["step_has_overflow"] = True
            res_no_split = mgr.dispatch(1, 4, 4)
            self.assertEqual(res_no_split.cg_mode, FakeMode.NONE)
            # With split graph registered for d4, overflow keeps FULL so run_fullgraph replays split segments
            FakeMgr.dispatch = FakeMgr.dispatch
            d_ret = FakeDesc(FakeMode.FULL, 4, 1)
            mgr._yuzuri_split_graphs[d_ret] = ([], [])
            orig_d = FakeMgr.__dict__["dispatch"]
            # Override underlying orig_dispatch return by subclassing
            class SubMgr(FakeMgr):
                pass
            sm = SubMgr()
            sm._yuzuri_split_graphs[d_ret] = ([], [])
            FakeDesc.__eq__ = lambda a, b: (a.cg_mode, a.num_tokens, a.num_reqs) == (b.cg_mode, b.num_tokens, b.num_reqs)
            FakeDesc.__hash__ = lambda a: hash((a.cg_mode, a.num_tokens, a.num_reqs))
            res_split = sm.dispatch(1, 4, 4)
            self.assertEqual(res_split.cg_mode, FakeMode.FULL)

            # EagleSpeculator multistep bypass restores attributes even across overflow
            seen = []
            class FakeSpec:
                def __init__(self):
                    self.multistep_cudagraph_manager = "MS"
                    self.adaptive_multistep_managers = {2: "AD"}
                def multi_step_decode(self):
                    seen.append((self.multistep_cudagraph_manager, dict(self.adaptive_multistep_managers)))

            mod._hook_eagle_speculator(types.SimpleNamespace(EagleSpeculator=FakeSpec))
            sp = FakeSpec()
            mod._STATE["step_has_overflow"] = True
            sp.multi_step_decode()
            self.assertEqual(seen[-1], (None, {}))
            self.assertEqual(sp.multistep_cudagraph_manager, "MS")
            self.assertEqual(sp.adaptive_multistep_managers, {2: "AD"})
            mod._STATE["step_has_overflow"] = False
            sp.multi_step_decode()
            self.assertEqual(seen[-1], ("MS", {2: "AD"}))
        finally:
            mod._overflow_bytes = old_ob
            mod._STATE["step_has_overflow"] = old_ovf
            if saved_cfg is None:
                sys.modules.pop("vllm.config", None)
            else:
                sys.modules["vllm.config"] = saved_cfg



    def test_eagle_prefill_end_last_rows_mode_no_oob(self):
        """Regression test: run_last_rows_prefill produces shape [num_reqs, k_w] while
        last_token_indices holds original chunk index (e.g. [2047]); _mtp_prefill_end must
        copy last_compact_2d directly without out-of-bounds index_select."""
        import os, types, torch
        from yuzuri_1cat.hooks import cpu_overflow_kv as mod

        saved_env = os.environ.get("YUZURI_1CAT_CPU_OVERFLOW_GIB")
        saved_ovf = mod._STATE["step_has_overflow"]
        saved_layers = mod._STATE.get("eagle_qsa_layers")
        saved_cache = dict(mod._QSA_SPAN_CACHE)
        try:
            os.environ["YUZURI_1CAT_CPU_OVERFLOW_GIB"] = "4"
            mod._STATE["step_has_overflow"] = True

            class FakeHC:
                def __init__(self):
                    self.eagle_reuse_mode = "last_rows"
                    self.last_compact_2d = torch.tensor([[11, 22, 33, 44]], dtype=torch.int32)
                    self.eagle_compact_idx = torch.zeros((16, 4), dtype=torch.int32)
                def get_eagle_compact_idx(self, k_w):
                    return self.eagle_compact_idx

            fake_layer = types.SimpleNamespace(
                layer_name="mtp.qsa.0",
                kv_cache=torch.empty((1,), dtype=torch.float16),
            )
            fake_hc = FakeHC()
            mod._STATE["eagle_qsa_layers"] = [fake_layer]
            mod._QSA_SPAN_CACHE[(0, "mtp.qsa.0")] = fake_hc

            class DummySpec:
                share_mtp_topk_indices = True
                num_speculative_steps = 3
                last_token_indices = torch.tensor([2047], dtype=torch.int64)
                def _mtp_prefill_begin(self): pass
                def _mtp_prefill_end(self, num_reqs): pass
                def multi_step_decode(self, *a, **kw): pass

            fake_mod = types.SimpleNamespace(EagleSpeculator=DummySpec)
            mod._hook_eagle_speculator(fake_mod)

            sp = DummySpec()
            # Must NOT index row 2047 into [1, 4] tensor!
            sp._mtp_prefill_end(1)
            self.assertTrue(torch.equal(fake_hc.eagle_compact_idx[0], torch.tensor([11, 22, 33, 44], dtype=torch.int32)))

            # Now test "full" mode (PrefillEagleCudaGraphManager nt=4) with row_idx=[2]
            fake_hc.eagle_reuse_mode = "full"
            fake_hc.last_compact_2d = torch.arange(16, dtype=torch.int32).view(4, 4)
            sp.last_token_indices = torch.tensor([2], dtype=torch.int64)
            sp._mtp_prefill_end(1)
            self.assertTrue(torch.equal(fake_hc.eagle_compact_idx[0], torch.tensor([8, 9, 10, 11], dtype=torch.int32)))
        finally:
            if saved_env is None:
                os.environ.pop("YUZURI_1CAT_CPU_OVERFLOW_GIB", None)
            else:
                os.environ["YUZURI_1CAT_CPU_OVERFLOW_GIB"] = saved_env
            mod._STATE["step_has_overflow"] = saved_ovf
            mod._STATE["eagle_qsa_layers"] = saved_layers
            mod._QSA_SPAN_CACHE.clear()
            mod._QSA_SPAN_CACHE.update(saved_cache)




    def test_qsa_do_kv_cache_update_splits_overflow_slots(self):
        """forward_kv_only calls impl.do_kv_cache_update directly; verify overflow slots never write OOB."""
        import types
        import torch
        import yuzuri_1cat.hooks.cpu_overflow_kv as co

        seen_gpu_slots = []

        class FakeQsaImpl:
            def do_kv_cache_update(self, layer, key, value, kv_cache, slot_mapping):
                seen_gpu_slots.append(slot_mapping.clone())
                n_gpu = kv_cache.shape[0]
                ps = kv_cache.shape[2]
                for i, s in enumerate(slot_mapping.tolist()):
                    if s < 0:
                        continue
                    assert s < n_gpu * ps, f"OOB GPU KV write at slot {s} >= {n_gpu * ps}"
                    kv_cache[s // ps, 0, s % ps] = key[i]
                    kv_cache[s // ps, 1, s % ps] = value[i]

        class FakeQsaAttn:
            def _run_qsa(self, *a, **kw):
                pass

        fake_mod = types.SimpleNamespace(
            Qwen4ExpQSAAttention=FakeQsaAttn,
            Qwen4ExpQSAFlashAttentionImpl=FakeQsaImpl,
        )
        old_env = os.environ.get("YUZURI_1CAT_CPU_OVERFLOW_GIB")
        old_step_ovf = co._STATE["step_has_overflow"]
        try:
            os.environ["YUZURI_1CAT_CPU_OVERFLOW_GIB"] = "1"
            co._STATE["step_has_overflow"] = True
            co._hook_qwen4_qsa(fake_mod)

            n_gpu, n_cpu, ps, h_kv, d = 2, 3, 4, 1, 8
            gpu_kv = torch.zeros((n_gpu, 2, ps, h_kv, d), dtype=torch.float16)
            cpu_kv = torch.zeros((n_cpu, 2, ps, h_kv, d), dtype=torch.float16)
            gpu_kv._yuzuri_cpu_overflow = cpu_kv
            gpu_kv._yuzuri_n_gpu = n_gpu

            key = torch.arange(1, 5, dtype=torch.float16).view(4, 1, 1).expand(4, h_kv, d).clone()
            val = (key * 10.0).clone()
            # slots: 2 (GPU blk0 off2), 7 (GPU blk1 off3), 8 (CPU blk0 off0), 15 (CPU blk1 off3)
            slots = torch.tensor([2, 7, 8, 15], dtype=torch.int64)
            layer = types.SimpleNamespace(layer_name="mtp.layers.0.self_attn")

            impl = FakeQsaImpl()
            impl.do_kv_cache_update(layer, key, val, gpu_kv, slots)

            self.assertEqual(len(seen_gpu_slots), 1)
            self.assertEqual(seen_gpu_slots[0].tolist(), [2, 7, -1, -1])
            self.assertTrue(torch.equal(gpu_kv[0, 0, 2], key[0]))
            self.assertTrue(torch.equal(gpu_kv[1, 1, 3], val[1]))
            self.assertTrue(torch.equal(cpu_kv[0, 0, 0], key[2]))
            self.assertTrue(torch.equal(cpu_kv[0, 1, 0], val[2]))
            self.assertTrue(torch.equal(cpu_kv[1, 0, 3], key[3]))
            self.assertTrue(torch.equal(cpu_kv[1, 1, 3], val[3]))
        finally:
            co._STATE["step_has_overflow"] = old_step_ovf
            if old_env is None:
                os.environ.pop("YUZURI_1CAT_CPU_OVERFLOW_GIB", None)
            else:
                os.environ["YUZURI_1CAT_CPU_OVERFLOW_GIB"] = old_env




    def test_build_attn_metadata_skips_gpu_sync_when_mr_ovf_checked(self):
        """When ModelRunner already checked cpu_block_tables, build_attn_metadata must not touch GPU bt."""
        import types
        import torch
        import yuzuri_1cat.hooks.cpu_overflow_kv as co

        class ExplodingBT:
            def numel(self):
                return 8
            def data_ptr(self):
                return 12345
            def __ge__(self, other):
                raise AssertionError("Should not compare GPU block_table when mr_ovf_checked=True")

        fake_md = types.SimpleNamespace(block_table=ExplodingBT())
        fake_mod = types.SimpleNamespace(
            _allocate_kv_cache=lambda kv_cache_config, shared_layers, device: {},
            _reshape_kv_cache=lambda attn_groups, kv_cache_raw_tensors, *a, **kw: {},
            build_attn_metadata=lambda attn_groups, num_reqs, num_tokens, *a, **kw: {"layer0": fake_md},
        )
        old_env = os.environ.get("YUZURI_1CAT_CPU_OVERFLOW_GIB")
        old_state = dict(co._STATE)
        try:
            os.environ["YUZURI_1CAT_CPU_OVERFLOW_GIB"] = "1"
            co._hook_attn_utils_v2(fake_mod)
            co._STATE["n_gpu"] = 66
            co._STATE["layer_n_gpu"] = {"layer0": 66}
            co._STATE["step_has_overflow"] = False
            co._STATE["mr_ovf_checked"] = True
            meta = fake_mod.build_attn_metadata([], 1, 4)
            self.assertIn("layer0", meta)
            self.assertFalse(co._STATE["step_has_overflow"])
        finally:
            co._STATE.clear()
            co._STATE.update(old_state)
            if old_env is None:
                os.environ.pop("YUZURI_1CAT_CPU_OVERFLOW_GIB", None)
            else:
                os.environ["YUZURI_1CAT_CPU_OVERFLOW_GIB"] = old_env


if __name__ == "__main__":
    unittest.main()
