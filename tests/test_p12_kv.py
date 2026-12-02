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

    def test_p12_kv_disabled_when_cpu_overflow_active(self):
        import io
        import os
        from contextlib import redirect_stderr
        from yuzuri_1cat.hooks import p12_kv

        prev_kv = os.environ.get("YUZURI_1CAT_P12_KV")
        prev_ov = os.environ.get("YUZURI_1CAT_CPU_OVERFLOW_GIB")
        p12_kv._OVERFLOW_WARNED = False
        try:
            os.environ["YUZURI_1CAT_P12_KV"] = "1"
            os.environ["YUZURI_1CAT_CPU_OVERFLOW_GIB"] = "2.2"
            buf = io.StringIO()
            with redirect_stderr(buf):
                self.assertFalse(p12_kv._enabled())
            self.assertIn("mutually exclusive", buf.getvalue())

            os.environ["YUZURI_1CAT_CPU_OVERFLOW_GIB"] = "0"
            self.assertTrue(p12_kv._enabled())
        finally:
            if prev_kv is None:
                os.environ.pop("YUZURI_1CAT_P12_KV", None)
            else:
                os.environ["YUZURI_1CAT_P12_KV"] = prev_kv
            if prev_ov is None:
                os.environ.pop("YUZURI_1CAT_CPU_OVERFLOW_GIB", None)
            else:
                os.environ["YUZURI_1CAT_CPU_OVERFLOW_GIB"] = prev_ov

    def test_kv_spec_skips_non_triton_backend(self):
        import os
        from yuzuri_1cat.hooks import p12_kv

        prev_b = os.environ.get("VLLM_ATTENTION_BACKEND")
        try:
            os.environ["VLLM_ATTENTION_BACKEND"] = "FLASH_ATTN"
            self.assertFalse(p12_kv._triton_backend_allowed())
            os.environ["VLLM_ATTENTION_BACKEND"] = "FLASHINFER"
            self.assertFalse(p12_kv._triton_backend_allowed())
            os.environ["VLLM_ATTENTION_BACKEND"] = "TRITON_ATTN"
            self.assertTrue(p12_kv._triton_backend_allowed())
        finally:
            if prev_b is None:
                os.environ.pop("VLLM_ATTENTION_BACKEND", None)
            else:
                os.environ["VLLM_ATTENTION_BACKEND"] = prev_b

    def test_cpu_reference_p12_kv_pack_unpack_and_reclamation_bit_exact(self):
        """Pure-CPU reference verification of p12-KV bit layout, magic guard, and per-block reclamation (CI-verified)."""
        import struct

        P12_KV_MAGIC = 0x5031324B
        D = 128
        B = 16
        esc_per_block = 8

        def f32_to_bf16_u16(x: float) -> int:
            u = struct.unpack("<I", struct.pack("<f", x))[0]
            u = (u + 0x7FFF + ((u >> 16) & 1)) & 0xFFFFFFFF
            return (u >> 16) & 0xFFFF

        def pack_vec(u16_vec, blk_cur, esc_pool, blk_base_off):
            hist = [0] * 256
            for u in u16_vec:
                if u not in (0, 0x8000):
                    hist[(u >> 7) & 0xFF] += 1
            best_cov, best_base = -1, 112
            for b in range(242):
                cov = sum(hist[b : b + 15])
                if cov > best_cov:
                    best_cov, best_base = cov, b
            sm = bytearray(D)
            ex = bytearray(D // 2)
            escapes = []
            for i in range(0, D, 2):
                u0, u1 = u16_vec[i], u16_vec[i + 1]
                nz0, nz1 = u0 not in (0, 0x8000), u1 not in (0, 0x8000)
                e0, e1 = (u0 >> 7) & 0xFF, (u1 >> 7) & 0xFF
                c0 = (e0 - best_base) if (nz0 and best_base <= e0 <= best_base + 14) else 15
                c1 = (e1 - best_base) if (nz1 and best_base <= e1 <= best_base + 14) else 15
                sm[i] = 0 if c0 == 15 else (((u0 >> 8) & 0x80) | (u0 & 0x7F))
                sm[i + 1] = 0 if c1 == 15 else (((u1 >> 8) & 0x80) | (u1 & 0x7F))
                ex[i >> 1] = c0 | (c1 << 4)
                if nz0 and c0 == 15:
                    escapes.append((i << 16) | u0)
                if nz1 and c1 == 15:
                    escapes.append(((i + 1) << 16) | u1)
            esc_off = 0
            esc_cnt = 0
            if escapes:
                if blk_cur[0] + len(escapes) <= esc_per_block:
                    esc_off = blk_base_off + blk_cur[0]
                    for j, entry in enumerate(escapes):
                        esc_pool[esc_off + j] = entry
                    blk_cur[0] += len(escapes)
                    esc_cnt = len(escapes)
                else:
                    raise AssertionError("unexpected per-block escape overflow")
            return (bytes(sm), bytes(ex), (best_base, esc_off, esc_cnt, P12_KV_MAGIC))

        def unpack_vec(rec, esc_pool):
            sm, ex, (base, esc_off, esc_cnt, magic) = rec
            if magic != P12_KV_MAGIC:
                return [0] * D
            out = [0] * D
            for i in range(0, D, 2):
                eb = ex[i >> 1]
                for k, c in ((0, eb & 0xF), (1, (eb >> 4) & 0xF)):
                    if c != 15:
                        b = sm[i + k]
                        out[i + k] = ((b & 0x80) << 8) | ((base + c) << 7) | (b & 0x7F)
            for j in range(esc_cnt):
                entry = esc_pool[esc_off + j]
                out[entry >> 16] = entry & 0xFFFF
            return out

        # Verify 0xFF unwritten garbage decodes to 0.0 via P12_KV_MAGIC guard
        self.assertEqual(unpack_vec((bytes([0xFF] * D), bytes([0xFF] * (D // 2)), (0xFFFFFFFF, 0xFFFFFFFF, 0xFFFFFFFF, 0xFFFFFFFF)), []), [0] * D)

        # Verify 50 consecutive block reuses with outliers reclaim per-block slice with 0 bit mismatches
        esc_pool = [0] * esc_per_block
        blk_cur = [0]
        records = [None] * B
        last_vecs = None
        for it in range(50):
            vecs = [[f32_to_bf16_u16(1.0 + 0.01 * ((s + d) % 17)) for d in range(D)] for s in range(B)]
            vecs[0][0] = 0x8000  # -0.0 -> +0.0
            vecs[0][1] = f32_to_bf16_u16(1e-20)
            vecs[3][7] = f32_to_bf16_u16(-1e4)
            vecs[15][127] = f32_to_bf16_u16(1e8 + it * 1e6)
            for slot in range(B):
                if slot % B == 0:
                    blk_cur[0] = 0
                records[slot] = pack_vec(vecs[slot], blk_cur, esc_pool, 0)
            last_vecs = vecs

        mismatches = 0
        for slot in range(B):
            got = unpack_vec(records[slot], esc_pool)
            exp = [0 if u == 0x8000 else u for u in last_vecs[slot]]
            mismatches += sum(1 for a, b in zip(got, exp) if a != b)
        self.assertEqual(mismatches, 0)

    def test_upstream_vllm_main_4d_split_and_hybrid_planning(self):
        """Verify upstream vLLM main 4D KV split helper and kv_cache_planning unify hook."""
        from dataclasses import dataclass, replace
        from yuzuri_1cat.hooks import hybrid_kv_page_scale, p12_kv

        try:
            import torch
        except ImportError:
            torch = None

        if torch is not None:
            D, B, BS, Hkv = 256, 4, 16, 2
            pe = p12_kv.packed_elems(D)
            # 5D (1Cat-vLLM) layout: [B, 2, BS, Hkv, pe]
            kv5 = torch.empty((B, 2, BS, Hkv, pe), dtype=torch.float16)
            k5, v5 = p12_kv._split_p12_kv_cache(kv5, D)
            self.assertEqual(tuple(k5.shape), (B, BS, Hkv, pe))
            self.assertEqual(tuple(v5.shape), (B, BS, Hkv, pe))
            # 4D (upstream vLLM main) layout: [B, Hkv, BS, 2*pe]
            kv4 = torch.empty((B, Hkv, BS, 2 * pe), dtype=torch.float16)
            k4, v4 = p12_kv._split_p12_kv_cache(kv4, D)
            self.assertEqual(tuple(k4.shape), (B, BS, Hkv, pe))
            self.assertEqual(tuple(v4.shape), (B, BS, Hkv, pe))
            # Unpacked tensor returns None
            self.assertIsNone(p12_kv._split_p12_kv_cache(torch.empty((B, Hkv, BS, 2 * D), dtype=torch.float16), D))

        @dataclass(frozen=True)
        class FakeAttnSpec:
            block_size: int
            unit_bytes: int
            page_size_padded: int | None = None

            @property
            def page_size_bytes(self) -> int:
                return self.page_size_padded if self.page_size_padded is not None else self.block_size * self.unit_bytes

            def copy_with_new_block_size(self, bs: int):
                return replace(self, block_size=bs)

        @dataclass(frozen=True)
        class FakeLayerConfig:
            spec: FakeAttnSpec

        captured = {}

        def unify_kv_cache_spec_page_size(layer_configs):
            captured["out"] = layer_configs
            return layer_configs

        fake_mod = type(
            "_FakePlanning",
            (),
            {
                "AttentionSpec": FakeAttnSpec,
                "unify_kv_cache_spec_page_size": staticmethod(unify_kv_cache_spec_page_size),
            },
        )()
        hybrid_kv_page_scale._hook_planning(fake_mod)
        lcs = {
            "swa": FakeLayerConfig(FakeAttnSpec(block_size=16, unit_bytes=2080)),     # 33280 B
            "global": FakeLayerConfig(FakeAttnSpec(block_size=16, unit_bytes=1032)),  # 16512 B
        }
        res = fake_mod.unify_kv_cache_spec_page_size(lcs)
        self.assertEqual(res["global"].spec.block_size, 32)
        self.assertEqual(res["global"].spec.page_size_bytes, 33280)

    def test_kv_shared_layer_reuses_donor_escape_pool(self):
        """Two distinct TritonAttentionImpl instances sharing one kv_cache tensor must share the exact same escape pool."""
        try:
            import torch
        except ImportError:
            self.skipTest("torch not installed")
        from yuzuri_1cat.hooks import p12_kv

        D, B, BS, Hkv = 256, 4, 16, 2
        pe = p12_kv.packed_elems(D)
        kv = torch.empty((B, 2, BS, Hkv, pe), dtype=torch.float16)
        k_cache, v_cache = kv.unbind(1)
        key = p12_kv._kv_cache_pool_key(k_cache, v_cache)

        donor_impl = type("_DonorImpl", (), {})()
        shared_impl = type("_SharedImpl", (), {})()
        p12_kv._KV_CACHE_POOLS.pop(key, None)
        try:
            donor_rings = p12_kv._ensure_layer_rings(donor_impl, kv.device, B, Hkv, cache_key=key)
            shared_rings = p12_kv._ensure_layer_rings(shared_impl, kv.device, B, Hkv, cache_key=key)
            # Must be the exact same underlying k_pool/v_pool tensors (not a fresh uninitialized allocation!)
            self.assertIs(donor_rings[0], shared_rings[0])
            self.assertIs(donor_rings[3], shared_rings[3])
            # Mid-run resize on the same backing kv_cache must raise instead of silently invalidating live metas
            with self.assertRaises(RuntimeError):
                p12_kv._ensure_layer_rings(donor_impl, kv.device, B * 2, Hkv, cache_key=key)
        finally:
            p12_kv._KV_CACHE_POOLS.pop(key, None)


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

    def test_bf16_decode_preserves_out_of_fp16_range_and_mq_magic_guard(self):
        """IO_BF16=1 decode stages BF16 in smem without FP16 clamping (1e5 / 1e-12 survive), and q_len=4 guards 0xFF slots."""
        torch = self.torch
        p12_kv = self.p12_kv
        dev = self.dev
        stream = ctypes.c_void_p(torch.cuda.current_stream(dev).cuda_stream)

        D, B, H_q, H_kv, q_len = 128, 16, 4, 1, 4
        pe = p12_kv.packed_elems(D)
        kv_cache = torch.full((2, 2, B, H_kv, pe * 2), 0xFF, dtype=torch.uint8, device=dev).view(torch.float16)
        k_cache, v_cache = kv_cache.unbind(1)
        elem_b = k_cache.element_size()
        esc_per_block = 32
        cap = 2 * H_kv * esc_per_block
        k_pool = torch.empty(cap, dtype=torch.int32, device=dev)
        k_cur = torch.zeros(2 * H_kv, dtype=torch.int32, device=dev)
        k_drop = torch.zeros(1, dtype=torch.int32, device=dev)
        v_pool = torch.empty(cap, dtype=torch.int32, device=dev)
        v_cur = torch.zeros(2 * H_kv, dtype=torch.int32, device=dev)
        v_drop = torch.zeros(1, dtype=torch.int32, device=dev)

        # Pack only block 0 (16 tokens) with V containing 1e5 (exceeds FP16 max 65504!)
        K_bf = torch.zeros((B, H_kv, D), dtype=torch.bfloat16, device=dev)
        V_bf = torch.zeros((B, H_kv, D), dtype=torch.bfloat16, device=dev)
        K_bf[:, 0, 0] = 1.0
        V_bf[:, 0, 0] = 100000.0  # > FP16 max 65504; must NOT overflow to inf in IO_BF16=1 smem!
        V_bf[:, 0, 1] = 1e-12     # < FP16 min subnormal; must NOT flush to 0.0!
        slots = torch.arange(B, dtype=torch.int64, device=dev)
        self.lib.p12_kv_pack_inline(
            K_bf.data_ptr(), K_bf.stride(0), K_bf.stride(1), slots.data_ptr(),
            k_cache.data_ptr(), k_cache.stride(0) * elem_b, k_cache.stride(1) * elem_b, k_cache.stride(2) * elem_b,
            k_pool.data_ptr(), k_cur.data_ptr(), k_drop.data_ptr(), esc_per_block, B, B, H_kv, D, 1, stream,
        )
        self.lib.p12_kv_pack_inline(
            V_bf.data_ptr(), V_bf.stride(0), V_bf.stride(1), slots.data_ptr(),
            v_cache.data_ptr(), v_cache.stride(0) * elem_b, v_cache.stride(1) * elem_b, v_cache.stride(2) * elem_b,
            v_pool.data_ptr(), v_cur.data_ptr(), v_drop.data_ptr(), esc_per_block, B, B, H_kv, D, 1, stream,
        )

        # Include unwritten 0xFF block 1 in block_table for q_len=4 multi-query decode
        Q = torch.zeros((q_len, H_q, D), dtype=torch.bfloat16, device=dev)
        Q[:, :, 0] = 1.0
        out = torch.empty_like(Q)
        bt = torch.tensor([[0, 1]], dtype=torch.int32, device=dev)
        sl = torch.tensor([B + 4], dtype=torch.int32, device=dev)
        splits = 2
        po, pm, ps = p12_kv._get_decode_scratch(dev, q_len, H_q, splits, D)
        self.lib.p12_kv_decode_coop_inline_launch(
            Q.data_ptr(), Q.stride(0), Q.stride(1),
            k_cache.data_ptr(), k_cache.stride(0) * elem_b, k_cache.stride(1) * elem_b, k_cache.stride(2) * elem_b, k_pool.data_ptr(),
            v_cache.data_ptr(), v_cache.stride(0) * elem_b, v_cache.stride(1) * elem_b, v_cache.stride(2) * elem_b, v_pool.data_ptr(), cap,
            bt.data_ptr(), sl.data_ptr(), po.data_ptr(), pm.data_ptr(), ps.data_ptr(),
            out.data_ptr(), out.stride(0), out.stride(1),
            1, q_len, H_q, H_kv, D, B, bt.stride(0), splits, 0, 1.0 / math.sqrt(D), 0.0, 1, stream,
        )
        torch.cuda.synchronize(dev)
        self.assertTrue(torch.isfinite(out).all().item())
        self.assertGreater(float(out[0, 0, 0].float().item()), 70000.0)
        self.assertGreater(float(out[0, 0, 1].float().item()), 1e-13)

    def test_per_block_escape_overflow_clamps_to_window_boundary(self):
        """When a per-block escape slice overflows, large outliers clamp to the window boundary (preserving sign) instead of zeroing."""
        torch = self.torch
        p12_kv = self.p12_kv
        dev = self.dev
        stream = ctypes.c_void_p(torch.cuda.current_stream(dev).cuda_stream)

        D, B, H_kv = 128, 16, 1
        pe = p12_kv.packed_elems(D)
        kv_cache = torch.empty((1, 2, B, H_kv, pe), dtype=torch.float16, device=dev)
        k_cache, _ = kv_cache.unbind(1)
        elem_b = k_cache.element_size()
        k_pool = torch.empty(1, dtype=torch.int32, device=dev)
        k_cur = torch.zeros(1, dtype=torch.int32, device=dev)
        k_drop = torch.zeros(1, dtype=torch.int32, device=dev)

        K_bf = torch.full((1, H_kv, D), 1.0, dtype=torch.bfloat16, device=dev)
        K_bf[0, 0, 3] = 1e8   # exp=153, >15 exponents above 1.0 (exp=127) -> guaranteed escape
        K_bf[0, 0, 7] = -1e8
        slots = torch.tensor([0], dtype=torch.int64, device=dev)
        blks = torch.tensor([0], dtype=torch.int32, device=dev)

        # esc_per_block=0 forces overflow for both 1e4 and -1e4
        self.lib.p12_kv_pack_inline(
            K_bf.data_ptr(), K_bf.stride(0), K_bf.stride(1), slots.data_ptr(),
            k_cache.data_ptr(), k_cache.stride(0) * elem_b, k_cache.stride(1) * elem_b, k_cache.stride(2) * elem_b,
            k_pool.data_ptr(), k_cur.data_ptr(), k_drop.data_ptr(), 0,
            1, B, H_kv, D, 1, stream,
        )
        k_unp = torch.empty((1, B, H_kv, D), dtype=torch.bfloat16, device=dev)
        self.lib.p12_kv_unpack_blocks_inline(
            k_cache.data_ptr(), k_cache.stride(0) * elem_b, k_cache.stride(1) * elem_b, k_cache.stride(2) * elem_b,
            k_pool.data_ptr(), 1, blks.data_ptr(), k_unp.data_ptr(), 1, B, H_kv, D, 1, stream,
        )
        torch.cuda.synchronize(dev)
        self.assertEqual(int(k_drop[0].item()), 2)
        v_pos = float(k_unp[0, 0, 0, 3].float().item())
        v_neg = float(k_unp[0, 0, 0, 7].float().item())
        # Clamped to the 15-exponent window upper bound (preserving sign, never zeroed to 0.0)
        self.assertGreater(v_pos, 1.5)
        self.assertLess(v_neg, -1.5)
        self.assertAlmostEqual(v_pos, -v_neg, places=4)

    def test_upstream_vllm_main_4d_packed_kv_pack_unpack_and_decode(self):
        """Verify p12-KV CUDA pack, unpack (0 bit mismatches), and q_len=4 decode on upstream vLLM main 4D KV layout."""
        torch = self.torch
        p12_kv = self.p12_kv
        dev = self.dev
        stream = ctypes.c_void_p(torch.cuda.current_stream(dev).cuda_stream)

        D, B, num_blocks, H_q, H_kv = 256, 16, 16, 8, 2
        T = 128
        pe = p12_kv.packed_elems(D)
        # Upstream vLLM main 4D layout: [num_blocks, num_kv_heads, block_size, 2 * packed_elems]
        kv4 = torch.empty((num_blocks, H_kv, B, 2 * pe), dtype=torch.float16, device=dev)
        k_cache, v_cache = p12_kv._split_p12_kv_cache(kv4, D)
        elem_b = k_cache.element_size()

        g = torch.Generator(device=dev).manual_seed(2026)
        K_bf = (torch.randn((T, H_kv, D), generator=g, device=dev) * 0.5).to(torch.bfloat16)
        V_bf = (torch.randn((T, H_kv, D), generator=g, device=dev) * 0.5).to(torch.bfloat16)
        K_bf[0, 0, 1] = 1e-20
        K_bf[5, 1, 9] = -1e4
        blks = torch.arange(T // B, dtype=torch.int32, device=dev)
        slots = torch.arange(T, dtype=torch.int64, device=dev)

        esc_per_block = 32
        total_bh = num_blocks * H_kv
        cap = total_bh * esc_per_block
        k_pool = torch.empty(cap, dtype=torch.int32, device=dev)
        k_cur = torch.zeros(total_bh, dtype=torch.int32, device=dev)
        k_drop = torch.zeros(1, dtype=torch.int32, device=dev)
        v_pool = torch.empty(cap, dtype=torch.int32, device=dev)
        v_cur = torch.zeros(total_bh, dtype=torch.int32, device=dev)
        v_drop = torch.zeros(1, dtype=torch.int32, device=dev)

        self.lib.p12_kv_pack_inline(
            K_bf.data_ptr(), K_bf.stride(0), K_bf.stride(1), slots.data_ptr(),
            k_cache.data_ptr(), k_cache.stride(0) * elem_b, k_cache.stride(1) * elem_b, k_cache.stride(2) * elem_b,
            k_pool.data_ptr(), k_cur.data_ptr(), k_drop.data_ptr(), esc_per_block, T, B, H_kv, D, 1, stream,
        )
        self.lib.p12_kv_pack_inline(
            V_bf.data_ptr(), V_bf.stride(0), V_bf.stride(1), slots.data_ptr(),
            v_cache.data_ptr(), v_cache.stride(0) * elem_b, v_cache.stride(1) * elem_b, v_cache.stride(2) * elem_b,
            v_pool.data_ptr(), v_cur.data_ptr(), v_drop.data_ptr(), esc_per_block, T, B, H_kv, D, 1, stream,
        )
        k_unp = torch.empty((T // B, B, H_kv, D), dtype=torch.bfloat16, device=dev)
        self.lib.p12_kv_unpack_blocks_inline(
            k_cache.data_ptr(), k_cache.stride(0) * elem_b, k_cache.stride(1) * elem_b, k_cache.stride(2) * elem_b,
            k_pool.data_ptr(), cap, blks.data_ptr(), k_unp.data_ptr(), T // B, B, H_kv, D, 1, stream,
        )
        torch.cuda.synchronize(dev)
        orig_i32 = K_bf.cpu().view(torch.int16).to(torch.int32) & 0xFFFF
        orig_i32 = torch.where(orig_i32 == 0x8000, torch.zeros_like(orig_i32), orig_i32)
        got_i32 = k_unp.reshape(T, H_kv, D).cpu().view(torch.int16).to(torch.int32) & 0xFFFF
        self.assertEqual(int((orig_i32 != got_i32).sum().item()), 0)
        self.assertEqual(int(k_drop[0].item()), 0)

        # Also verify q_len=4 cooperative decode on the 4D strided views
        K_bf[5, 1, 9] = 0.5
        self.lib.p12_kv_pack_inline(
            K_bf.data_ptr(), K_bf.stride(0), K_bf.stride(1), slots.data_ptr(),
            k_cache.data_ptr(), k_cache.stride(0) * elem_b, k_cache.stride(1) * elem_b, k_cache.stride(2) * elem_b,
            k_pool.data_ptr(), k_cur.data_ptr(), k_drop.data_ptr(), esc_per_block, T, B, H_kv, D, 1, stream,
        )
        q_len = 4
        Q = torch.randn((q_len, H_q, D), dtype=torch.bfloat16, device=dev) * 0.5
        out = torch.empty_like(Q)
        bt = blks.unsqueeze(0).contiguous()
        sl = torch.tensor([T], dtype=torch.int32, device=dev)
        splits = 8
        po, pm, ps = p12_kv._get_decode_scratch(dev, q_len, H_q, splits, D)
        scale = 1.0 / math.sqrt(D)
        self.lib.p12_kv_decode_coop_inline_launch(
            Q.data_ptr(), Q.stride(0), Q.stride(1),
            k_cache.data_ptr(), k_cache.stride(0) * elem_b, k_cache.stride(1) * elem_b, k_cache.stride(2) * elem_b, k_pool.data_ptr(),
            v_cache.data_ptr(), v_cache.stride(0) * elem_b, v_cache.stride(1) * elem_b, v_cache.stride(2) * elem_b, v_pool.data_ptr(), cap,
            bt.data_ptr(), sl.data_ptr(), po.data_ptr(), pm.data_ptr(), ps.data_ptr(),
            out.data_ptr(), out.stride(0), out.stride(1),
            1, q_len, H_q, H_kv, D, B, bt.stride(0), splits, 0, scale, 0.0, 1, stream,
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
            self.assertLess(rel, 1e-2)


    def test_check_cuda_raises_on_nonzero_error(self):
        self.p12_kv._check_cuda(0, "ok_op")
        with self.assertRaises(RuntimeError):
            self.p12_kv._check_cuda(9, "bad_launch")


if __name__ == "__main__":
    unittest.main()
