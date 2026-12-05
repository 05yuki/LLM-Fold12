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


if __name__ == "__main__":
    unittest.main()
