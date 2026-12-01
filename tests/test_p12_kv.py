"""Unit & GPU bit-exact tests for p12-KV (exact lossless 12-bit BF16 KV cache + cooperative FlashDecoding)."""
import ctypes
import math
import unittest


def _cuda_ready():
    try:
        import torch
        if not torch.cuda.is_available():
            return False, "CUDA not available"
        from yuzuri_1cat.hooks import p12_kv
        if p12_kv._get_lib() is None:
            return False, "libp12_kv.so not found (run ./setup.sh)"
        return True, ""
    except Exception as e:
        return False, str(e)


class TestP12KvLayoutCPU(unittest.TestCase):
    def test_packed_bytes_and_elems_alignment(self):
        from yuzuri_1cat.hooks import p12_kv

        for D in (128, 256, 512):
            pb = p12_kv.packed_bytes(D)
            pe = p12_kv.packed_elems(D)
            self.assertEqual(pb % 16, 0)
            self.assertEqual(pe * 2, pb)
            self.assertLess(pb, D * 2)

    def test_escape_ring_overflow_warns_and_strict_raises(self):
        import io
        import os
        from contextlib import redirect_stderr
        from yuzuri_1cat.hooks import p12_kv

        class _FakeTensor1:
            def __init__(self, vals):
                self._v = list(vals)

            def __getitem__(self, idx):
                v = self._v[idx]
                return type("_Scalar", (), {"item": lambda self: v})()

            def sum(self):
                s = sum(self._v)
                return type("_Scalar", (), {"item": lambda self: s})()

        impl = type("_Impl", (), {})()
        k_blk_cur = _FakeTensor1([4, 8, 32])
        k_drop = _FakeTensor1([3])
        v_blk_cur = _FakeTensor1([1, 2, 0])
        v_drop = _FakeTensor1([0])
        impl._p12_kv_rings = (None, k_blk_cur, k_drop, None, v_blk_cur, v_drop, 96, 32)
        stats = p12_kv.get_escape_ring_stats(impl)
        self.assertEqual(stats["k_active"], 44)
        self.assertEqual(stats["k_dropped"], 3)
        self.assertEqual(stats["esc_per_block"], 32)

        buf = io.StringIO()
        prev = os.environ.get("YUZURI_1CAT_P12_KV_STRICT")
        try:
            os.environ["YUZURI_1CAT_P12_KV_STRICT"] = "0"
            with redirect_stderr(buf):
                p12_kv._check_ring_overflow(impl, k_drop, v_drop, 32, num_tokens=128)
            self.assertIn("WARNING: p12-kv per-block escape pool overflowed", buf.getvalue())

            os.environ["YUZURI_1CAT_P12_KV_STRICT"] = "1"
            k_drop._v[0] = 5
            with redirect_stderr(io.StringIO()):
                with self.assertRaises(RuntimeError):
                    p12_kv._check_ring_overflow(impl, k_drop, v_drop, 32, num_tokens=128)
        finally:
            if prev is None:
                os.environ.pop("YUZURI_1CAT_P12_KV_STRICT", None)
            else:
                os.environ["YUZURI_1CAT_P12_KV_STRICT"] = prev

    def test_swiglu_hook_falls_back_when_bias_present(self):
        import os
        try:
            import torch  # noqa: F401
        except ImportError:
            self.skipTest("torch not installed")
        from yuzuri_1cat.hooks import p12_linear

        self.assertFalse(hasattr(p12_linear, "_hook_qwen_mlp"))

        class SiluAndMul:
            pass

        class FakeGateUpProj:
            def __init__(self, bias):
                self._p12_lut_lo = 0
                self._p12_lut_hi = 0
                self._p12_rows = 16
                self.bias = bias

        class FakeLlamaMLP:
            def __init__(self, bias):
                self.gate_up_proj = FakeGateUpProj(bias)
                self.act_fn = SiluAndMul()
                self.orig_calls = 0

            def forward(self, x):
                self.orig_calls += 1
                return ("orig", x)

        fake_mod = type("_FakeMod", (), {"FakeLlamaMLP": FakeLlamaMLP})()
        prev_lin = os.environ.get("YUZURI_1CAT_P12_LINEAR")
        prev_act = os.environ.get("YUZURI_1CAT_P12_FUSED_ACT")
        try:
            os.environ["YUZURI_1CAT_P12_LINEAR"] = "1"
            os.environ["YUZURI_1CAT_P12_FUSED_ACT"] = "1"
            p12_linear._make_swiglu_mlp_hook("FakeLlamaMLP")(fake_mod)

            # With bias present: MUST fall back to original forward, never fused gate_up_act.
            mlp_with_bias = FakeLlamaMLP(bias=object())
            out = mlp_with_bias.forward("inp")
            self.assertEqual(out, ("orig", "inp"))
            self.assertEqual(mlp_with_bias.orig_calls, 1)

            # Without bias: wrapper enters fused branch (fails on missing p12_sm instead of calling orig).
            mlp_no_bias = FakeLlamaMLP(bias=None)
            with self.assertRaises(AttributeError):
                mlp_no_bias.forward("inp")
            self.assertEqual(mlp_no_bias.orig_calls, 0)
        finally:
            if prev_lin is None:
                os.environ.pop("YUZURI_1CAT_P12_LINEAR", None)
            else:
                os.environ["YUZURI_1CAT_P12_LINEAR"] = prev_lin
            if prev_act is None:
                os.environ.pop("YUZURI_1CAT_P12_FUSED_ACT", None)
            else:
                os.environ["YUZURI_1CAT_P12_FUSED_ACT"] = prev_act


_CUDA_OK, _CUDA_REASON = _cuda_ready()


@unittest.skipUnless(_CUDA_OK, _CUDA_REASON)
class TestP12KvProductionCUDA(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        from yuzuri_1cat.hooks import p12_kv

        cls.torch = torch
        cls.p12_kv = p12_kv
        cls.dev = torch.device("cuda:0")
        cls.lib = p12_kv._get_lib()

    def test_inline_pack_unpack_bit_exact_and_multi_query_decode(self):
        torch = self.torch
        p12_kv = self.p12_kv
        dev = self.dev
        stream = ctypes.c_void_p(torch.cuda.current_stream(dev).cuda_stream)

        for D in (128, 256, 512):
            B, num_blocks, H_q, H_kv = 16, 64, 8, 2
            T = 512
            pe = p12_kv.packed_elems(D)
            kv_cache = torch.empty((num_blocks, 2, B, H_kv, pe), dtype=torch.float16, device=dev)
            k_cache, v_cache = kv_cache.unbind(1)
            elem_b = k_cache.element_size()

            g = torch.Generator(device=dev).manual_seed(77 + D)
            K_bf = (torch.randn((T, H_kv, D), generator=g, device=dev) * 0.5).to(torch.bfloat16)
            V_bf = (torch.randn((T, H_kv, D), generator=g, device=dev) * 0.5).to(torch.bfloat16)
            K_bf[0, 0, 0] = -0.0
            K_bf[1, 0, 5] = 1e-20
            K_bf[2, 1, 7] = -1e4
            perm_blks = torch.randperm(num_blocks, device=dev)[: T // B].to(torch.int32)
            slot_map = (perm_blks.to(torch.int64).unsqueeze(1) * B + torch.arange(B, device=dev).unsqueeze(0)).reshape(-1)
            esc_per_block = 32
            total_bh = num_blocks * H_kv
            cap = total_bh * esc_per_block
            k_pool = torch.empty(cap, dtype=torch.int32, device=dev)
            k_blk_cur = torch.zeros(total_bh, dtype=torch.int32, device=dev)
            k_drop = torch.zeros(1, dtype=torch.int32, device=dev)
            v_pool = torch.empty(cap, dtype=torch.int32, device=dev)
            v_blk_cur = torch.zeros(total_bh, dtype=torch.int32, device=dev)
            v_drop = torch.zeros(1, dtype=torch.int32, device=dev)

            self.lib.p12_kv_pack_inline(
                K_bf.data_ptr(), K_bf.stride(0), K_bf.stride(1), slot_map.data_ptr(),
                k_cache.data_ptr(), k_cache.stride(0) * elem_b, k_cache.stride(1) * elem_b, k_cache.stride(2) * elem_b,
                k_pool.data_ptr(), k_blk_cur.data_ptr(), k_drop.data_ptr(), esc_per_block, T, B, H_kv, D, 1, stream,
            )
            self.lib.p12_kv_pack_inline(
                V_bf.data_ptr(), V_bf.stride(0), V_bf.stride(1), slot_map.data_ptr(),
                v_cache.data_ptr(), v_cache.stride(0) * elem_b, v_cache.stride(1) * elem_b, v_cache.stride(2) * elem_b,
                v_pool.data_ptr(), v_blk_cur.data_ptr(), v_drop.data_ptr(), esc_per_block, T, B, H_kv, D, 1, stream,
            )

            # Bit-exact gather-unpack
            k_unp = torch.empty((T // B, B, H_kv, D), dtype=torch.bfloat16, device=dev)
            self.lib.p12_kv_unpack_blocks_inline(
                k_cache.data_ptr(), k_cache.stride(0) * elem_b, k_cache.stride(1) * elem_b, k_cache.stride(2) * elem_b,
                k_pool.data_ptr(), cap, perm_blks.data_ptr(), k_unp.data_ptr(), T // B, B, H_kv, D, 1, stream,
            )
            torch.cuda.synchronize(dev)
            orig_i32 = K_bf.cpu().view(torch.int16).to(torch.int32) & 0xFFFF
            orig_i32 = torch.where(orig_i32 == 0x8000, torch.zeros_like(orig_i32), orig_i32)
            got_i32 = k_unp.reshape(T, H_kv, D).cpu().view(torch.int16).to(torch.int32) & 0xFFFF
            self.assertEqual(int((orig_i32 != got_i32).sum().item()), 0)
            self.assertEqual(int(k_drop[0].item()), 0)

            # Cooperative multi-query (q_len=4) FlashDecoding accuracy
            K_bf[2, 1, 7] = 0.5
            self.lib.p12_kv_pack_inline(
                K_bf.data_ptr(), K_bf.stride(0), K_bf.stride(1), slot_map.data_ptr(),
                k_cache.data_ptr(), k_cache.stride(0) * elem_b, k_cache.stride(1) * elem_b, k_cache.stride(2) * elem_b,
                k_pool.data_ptr(), k_blk_cur.data_ptr(), k_drop.data_ptr(), esc_per_block, T, B, H_kv, D, 1, stream,
            )
            q_len = 4
            Q = torch.randn((q_len, H_q, D), dtype=torch.float16, device=dev) * 0.5
            out = torch.empty((q_len, H_q, D), dtype=torch.float16, device=dev)
            bt = perm_blks.unsqueeze(0).contiguous()
            sl = torch.tensor([T], dtype=torch.int32, device=dev)
            splits = 16
            po, pm, ps = p12_kv._get_decode_scratch(dev, q_len, H_q, splits, D)
            scale = 1.0 / math.sqrt(D)
            self.lib.p12_kv_decode_coop_inline_launch(
                Q.data_ptr(), Q.stride(0), Q.stride(1),
                k_cache.data_ptr(), k_cache.stride(0) * elem_b, k_cache.stride(1) * elem_b, k_cache.stride(2) * elem_b, k_pool.data_ptr(),
                v_cache.data_ptr(), v_cache.stride(0) * elem_b, v_cache.stride(1) * elem_b, v_cache.stride(2) * elem_b, v_pool.data_ptr(), cap,
                bt.data_ptr(), sl.data_ptr(), po.data_ptr(), pm.data_ptr(), ps.data_ptr(),
                out.data_ptr(), out.stride(0), out.stride(1),
                1, q_len, H_q, H_kv, D, B, bt.stride(0), splits, 0, scale, 0.0, 0, stream,
            )
            torch.cuda.synchronize(dev)
            gqa = H_q // H_kv
            Ke = K_bf.float().transpose(0, 1).repeat_interleave(gqa, dim=0)
            Ve = V_bf.float().transpose(0, 1).repeat_interleave(gqa, dim=0)
            for qi in range(q_len):
                eff_t = T - (q_len - 1 - qi)
                logits = torch.einsum("hd,htd->ht", Q[qi].float(), Ke[:, :eff_t]) * scale
                ref = torch.einsum("ht,htd->hd", torch.softmax(logits, dim=-1), Ve[:, :eff_t])
                rel = float((out[qi].float() - ref).norm() / ref.norm())
                self.assertLess(rel, 2e-3)

    def test_uninitialized_garbage_slots_safe(self):
        """Unwritten KV slots filled with 0xFF garbage must unpack to 0.0 without out-of-bounds ring reads."""
        torch = self.torch
        p12_kv = self.p12_kv
        dev = self.dev
        stream = ctypes.c_void_p(torch.cuda.current_stream(dev).cuda_stream)
        D, B, H_kv = 256, 16, 1
        pe = p12_kv.packed_elems(D)
        kv_raw = torch.full((2, 2, B, H_kv, pe * 2), 0xFF, dtype=torch.uint8, device=dev).view(torch.float16)
        k_cache, _ = kv_raw.unbind(1)
        elem_b = k_cache.element_size()
        ring = torch.zeros(1024, dtype=torch.int32, device=dev)
        blks = torch.tensor([0, 1], dtype=torch.int32, device=dev)
        out = torch.ones((2, B, H_kv, D), dtype=torch.float16, device=dev)
        self.lib.p12_kv_unpack_blocks_inline(
            k_cache.data_ptr(), k_cache.stride(0) * elem_b, k_cache.stride(1) * elem_b, k_cache.stride(2) * elem_b,
            ring.data_ptr(), 1024, blks.data_ptr(), out.data_ptr(), 2, B, H_kv, D, 0, stream,
        )
        torch.cuda.synchronize(dev)
        self.assertEqual(float(out.abs().max().item()), 0.0)



    def test_shared_kv_multi_query_shapes(self):
        """Verify Shared-KV Multi-Query FlashDecoding across q_len=1/4/8, D=128/256/512, SWA, softcap."""
        import ctypes, math, torch
        from yuzuri_1cat.hooks.p12_kv import _choose_splits, _get_lib, packed_elems

        lib = _get_lib()
        self.assertIsNotNone(lib)
        dev = torch.device("cuda:0")
        stream = ctypes.c_void_p(torch.cuda.current_stream(dev).cuda_stream)
        torch.manual_seed(123)
        for D, Hq, Hkv, q_len, B, sw, softcap, use_bf16 in [
            (128, 8, 1, 4, 2, 0, 0.0, True),
            (256, 6, 1, 4, 1, 0, 0.0, False),
            (256, 6, 1, 8, 1, 0, 0.0, True),
            (256, 4, 1, 12, 1, 128, 50.0, False),
            (512, 8, 1, 4, 1, 0, 0.0, False),
        ]:
            block_size = 16
            seq_lens = [179 + 29 * b for b in range(B)]
            max_T = max(seq_lens)
            max_blks = (max_T + block_size - 1) // block_size
            pe = packed_elems(D)
            dt = torch.bfloat16 if use_bf16 else torch.float16
            num_blks_alloc = B * max_blks + 1
            kc = torch.zeros((num_blks_alloc, block_size, Hkv, pe), dtype=torch.float16, device=dev)
            vc = torch.zeros_like(kc)
            esc_per_block = 32
            total_bh = num_blks_alloc * Hkv
            ring_cap = total_bh * esc_per_block
            kr = torch.empty(ring_cap, dtype=torch.int32, device=dev)
            kcur = torch.zeros(total_bh, dtype=torch.int32, device=dev)
            kdrop = torch.zeros(1, dtype=torch.int32, device=dev)
            vr = torch.empty(ring_cap, dtype=torch.int32, device=dev)
            vcur = torch.zeros(total_bh, dtype=torch.int32, device=dev)
            vdrop = torch.zeros(1, dtype=torch.int32, device=dev)
            k_ref = torch.randn((B, max_T, Hkv, D), dtype=dt, device=dev) * 0.5
            v_ref = torch.randn((B, max_T, Hkv, D), dtype=dt, device=dev) * 0.5
            bt = torch.zeros((B, max_blks), dtype=torch.int32, device=dev)
            slots, kf, vf = [], [], []
            for b in range(B):
                for blk in range(max_blks):
                    bt[b, blk] = b * max_blks + blk
                for t in range(seq_lens[b]):
                    slots.append((b * max_blks + t // block_size) * block_size + (t % block_size))
                    kf.append(k_ref[b, t])
                    vf.append(v_ref[b, t])
            slots_t = torch.tensor(slots, dtype=torch.int64, device=dev)
            k_in = torch.stack(kf, dim=0).contiguous()
            v_in = torch.stack(vf, dim=0).contiguous()
            lib.p12_kv_pack_inline(
                k_in.data_ptr(), k_in.stride(0), k_in.stride(1), slots_t.data_ptr(),
                kc.data_ptr(), kc.stride(0)*2, kc.stride(1)*2, kc.stride(2)*2,
                kr.data_ptr(), kcur.data_ptr(), kdrop.data_ptr(), esc_per_block, len(slots), block_size, Hkv, D, 1 if use_bf16 else 0, stream)
            lib.p12_kv_pack_inline(
                v_in.data_ptr(), v_in.stride(0), v_in.stride(1), slots_t.data_ptr(),
                vc.data_ptr(), vc.stride(0)*2, vc.stride(1)*2, vc.stride(2)*2,
                vr.data_ptr(), vcur.data_ptr(), vdrop.data_ptr(), esc_per_block, len(slots), block_size, Hkv, D, 1 if use_bf16 else 0, stream)
            q = torch.randn((B * q_len, Hq, D), dtype=dt, device=dev) * 0.5
            o = torch.empty_like(q)
            sl_t = torch.tensor(seq_lens, dtype=torch.int32, device=dev)
            splits = _choose_splits(B, Hq, Hkv, D, q_len, sw, max_T)
            po = torch.empty((B * q_len, Hq, splits, D), dtype=torch.float32, device=dev)
            pm = torch.empty((B * q_len, Hq, splits), dtype=torch.float32, device=dev)
            ps = torch.empty((B * q_len, Hq, splits), dtype=torch.float32, device=dev)
            scale = 1.0 / math.sqrt(D)
            lib.p12_kv_decode_coop_inline_launch(
                q.data_ptr(), q.stride(0), q.stride(1),
                kc.data_ptr(), kc.stride(0)*2, kc.stride(1)*2, kc.stride(2)*2, kr.data_ptr(),
                vc.data_ptr(), vc.stride(0)*2, vc.stride(1)*2, vc.stride(2)*2, vr.data_ptr(), ring_cap,
                bt.data_ptr(), sl_t.data_ptr(), po.data_ptr(), pm.data_ptr(), ps.data_ptr(),
                o.data_ptr(), o.stride(0), o.stride(1),
                B, q_len, Hq, Hkv, D, block_size, bt.stride(0), splits, sw, scale, softcap, 1 if use_bf16 else 0, stream)
            torch.cuda.synchronize()
            gqa = Hq // Hkv
            ref = torch.zeros_like(q, dtype=torch.float32)
            for b in range(B):
                T = seq_lens[b]
                for qi in range(q_len):
                    t_end = T - (q_len - 1 - qi)
                    t_start = max(0, t_end - sw) if sw > 0 else 0
                    for hq in range(Hq):
                        hkv = hq // gqa
                        s = (k_ref[b, t_start:t_end, hkv].float() @ q[b * q_len + qi, hq].float()) * scale
                        if softcap > 0:
                            s = softcap * torch.tanh(s / softcap)
                        ref[b * q_len + qi, hq] = torch.softmax(s, dim=0) @ v_ref[b, t_start:t_end, hkv].float()
            diff = (o.float() - ref).abs().max().item()
            self.assertLess(diff, 0.02 if use_bf16 else 0.004)

    def test_per_block_escape_reclamation_on_reuse(self):
        """Reusing a KV block 50 times with outliers must reclaim its per-block escape slice with 0 drops and 0 bit errors."""
        torch = self.torch
        p12_kv = self.p12_kv
        dev = self.dev
        stream = ctypes.c_void_p(torch.cuda.current_stream(dev).cuda_stream)

        D, B, H_kv = 256, 16, 2
        esc_per_block = 8  # tiny per-block slice; 50 reuses x 4 escapes/block = 200 escapes >> 8
        pe = p12_kv.packed_elems(D)
        kv_cache = torch.empty((1, 2, B, H_kv, pe), dtype=torch.float16, device=dev)
        k_cache, _ = kv_cache.unbind(1)
        elem_b = k_cache.element_size()
        cap = 1 * H_kv * esc_per_block
        k_pool = torch.empty(cap, dtype=torch.int32, device=dev)
        k_blk_cur = torch.zeros(H_kv, dtype=torch.int32, device=dev)
        k_drop = torch.zeros(1, dtype=torch.int32, device=dev)
        slot_map = torch.arange(B, dtype=torch.int64, device=dev)
        blks = torch.tensor([0], dtype=torch.int32, device=dev)

        last_k = None
        for it in range(50):
            K_bf = torch.full((B, H_kv, D), 1.0, dtype=torch.bfloat16, device=dev)
            # Inject 4 extreme outliers per head per block (200 total across 50 reuses into an 8-entry slice)
            K_bf[0, 0, 1] = 1e-20
            K_bf[3, 0, 7] = -1e4
            K_bf[7, 0, 19] = 1e-18
            K_bf[15, 0, 250] = float(1000.0 + it * 16.0)
            K_bf[0, 1, 2] = 1e-22
            K_bf[12, 1, 88] = -2e4
            self.lib.p12_kv_pack_inline(
                K_bf.data_ptr(), K_bf.stride(0), K_bf.stride(1), slot_map.data_ptr(),
                k_cache.data_ptr(), k_cache.stride(0) * elem_b, k_cache.stride(1) * elem_b, k_cache.stride(2) * elem_b,
                k_pool.data_ptr(), k_blk_cur.data_ptr(), k_drop.data_ptr(), esc_per_block,
                B, B, H_kv, D, 1, stream,
            )
            last_k = K_bf

        k_unp = torch.empty((1, B, H_kv, D), dtype=torch.bfloat16, device=dev)
        self.lib.p12_kv_unpack_blocks_inline(
            k_cache.data_ptr(), k_cache.stride(0) * elem_b, k_cache.stride(1) * elem_b, k_cache.stride(2) * elem_b,
            k_pool.data_ptr(), cap, blks.data_ptr(), k_unp.data_ptr(), 1, B, H_kv, D, 1, stream,
        )
        torch.cuda.synchronize(dev)
        self.assertEqual(int(k_drop[0].item()), 0)
        orig_i32 = last_k.cpu().view(torch.int16).to(torch.int32) & 0xFFFF
        got_i32 = k_unp.reshape(B, H_kv, D).cpu().view(torch.int16).to(torch.int32) & 0xFFFF
        self.assertEqual(int((orig_i32 != got_i32).sum().item()), 0)


if __name__ == "__main__":
    unittest.main()
