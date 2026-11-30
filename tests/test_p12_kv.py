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
            cap = 65536
            k_ring = torch.empty(cap, dtype=torch.int32, device=dev)
            k_cur = torch.zeros(2, dtype=torch.int32, device=dev)
            v_ring = torch.empty(cap, dtype=torch.int32, device=dev)
            v_cur = torch.zeros(2, dtype=torch.int32, device=dev)

            self.lib.p12_kv_pack_inline(
                K_bf.data_ptr(), K_bf.stride(0), K_bf.stride(1), slot_map.data_ptr(),
                k_cache.data_ptr(), k_cache.stride(0) * elem_b, k_cache.stride(1) * elem_b, k_cache.stride(2) * elem_b,
                k_ring.data_ptr(), k_cur.data_ptr(), cap, T, B, H_kv, D, 1, stream,
            )
            self.lib.p12_kv_pack_inline(
                V_bf.data_ptr(), V_bf.stride(0), V_bf.stride(1), slot_map.data_ptr(),
                v_cache.data_ptr(), v_cache.stride(0) * elem_b, v_cache.stride(1) * elem_b, v_cache.stride(2) * elem_b,
                v_ring.data_ptr(), v_cur.data_ptr(), cap, T, B, H_kv, D, 1, stream,
            )

            # Bit-exact gather-unpack
            k_unp = torch.empty((T // B, B, H_kv, D), dtype=torch.bfloat16, device=dev)
            self.lib.p12_kv_unpack_blocks_inline(
                k_cache.data_ptr(), k_cache.stride(0) * elem_b, k_cache.stride(1) * elem_b, k_cache.stride(2) * elem_b,
                k_ring.data_ptr(), cap, perm_blks.data_ptr(), k_unp.data_ptr(), T // B, B, H_kv, D, 1, stream,
            )
            torch.cuda.synchronize(dev)
            orig_i32 = K_bf.cpu().view(torch.int16).to(torch.int32) & 0xFFFF
            orig_i32 = torch.where(orig_i32 == 0x8000, torch.zeros_like(orig_i32), orig_i32)
            got_i32 = k_unp.reshape(T, H_kv, D).cpu().view(torch.int16).to(torch.int32) & 0xFFFF
            self.assertEqual(int((orig_i32 != got_i32).sum().item()), 0)
            self.assertEqual(int(k_cur[1].item()), 0)

            # Cooperative multi-query (q_len=4) FlashDecoding accuracy
            K_bf[2, 1, 7] = 0.5
            k_cur.zero_()
            self.lib.p12_kv_pack_inline(
                K_bf.data_ptr(), K_bf.stride(0), K_bf.stride(1), slot_map.data_ptr(),
                k_cache.data_ptr(), k_cache.stride(0) * elem_b, k_cache.stride(1) * elem_b, k_cache.stride(2) * elem_b,
                k_ring.data_ptr(), k_cur.data_ptr(), cap, T, B, H_kv, D, 1, stream,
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
                k_cache.data_ptr(), k_cache.stride(0) * elem_b, k_cache.stride(1) * elem_b, k_cache.stride(2) * elem_b, k_ring.data_ptr(),
                v_cache.data_ptr(), v_cache.stride(0) * elem_b, v_cache.stride(1) * elem_b, v_cache.stride(2) * elem_b, v_ring.data_ptr(), cap,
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


if __name__ == "__main__":
    unittest.main()
