import time
import unittest
import torch

from yuzuri_1cat.hooks.cpu_overflow_kv import _QsaSpanHotCache, _load_qsa_span_lib


def _gather_reference(gpu_kv, cpu_kv, bt, t2r, idx, page_size):
    """Reference K/V gather directly from (gpu_kv, cpu_kv) for bit-exact comparison."""
    n_gpu = gpu_kv.shape[0]
    n_q, k_w = idx.shape
    H, D = gpu_kv.shape[3], gpu_kv.shape[4]
    out_k = torch.zeros((n_q, k_w, H, D), dtype=gpu_kv.dtype, device="cpu")
    out_v = torch.zeros((n_q, k_w, H, D), dtype=gpu_kv.dtype, device="cpu")
    gpu_cpu = gpu_kv.cpu()
    bt_cpu = bt.cpu()
    t2r_cpu = t2r.cpu()
    idx_cpu = idx.cpu()
    for r in range(n_q):
        req = int(t2r_cpu[r].item())
        for j in range(k_w):
            pos = int(idx_cpu[r, j].item())
            if pos < 0:
                continue
            pblk = int(bt_cpu[req, pos // page_size].item())
            off = pos % page_size
            if pblk < n_gpu:
                out_k[r, j] = gpu_cpu[pblk, 0, off]
                out_v[r, j] = gpu_cpu[pblk, 1, off]
            else:
                out_k[r, j] = cpu_kv[pblk - n_gpu, 0, off]
                out_v[r, j] = cpu_kv[pblk - n_gpu, 1, off]
    return out_k, out_v


def _gather_from_hot(hot_kv, hot_bt, t2r, compact_idx, page_size):
    n_q, k_w = compact_idx.shape
    H, D = hot_kv.shape[3], hot_kv.shape[4]
    out_k = torch.zeros((n_q, k_w, H, D), dtype=hot_kv.dtype, device="cpu")
    out_v = torch.zeros((n_q, k_w, H, D), dtype=hot_kv.dtype, device="cpu")
    h_cpu = hot_kv.cpu()
    bt_cpu = hot_bt.cpu()
    t2r_cpu = t2r.cpu()
    idx_cpu = compact_idx.cpu()
    for r in range(n_q):
        req = int(t2r_cpu[r].item())
        for j in range(k_w):
            pos = int(idx_cpu[r, j].item())
            if pos < 0:
                continue
            pblk = int(bt_cpu[req, pos // page_size].item())
            off = pos % page_size
            out_k[r, j] = h_cpu[pblk, 0, off]
            out_v[r, j] = h_cpu[pblk, 1, off]
    return out_k, out_v


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class TestQsaSpanHotCache(unittest.TestCase):
    def test_bit_exact_hit_miss_evict_invalidate_fallback(self):
        lib = _load_qsa_span_lib()
        self.assertIsNotNone(lib, "libp12_kv.so QSA span helpers must load")

        dev = torch.device("cuda:0")
        page_size = 400
        n_gpu, n_cpu = 4, 20
        H, D = 1, 256
        torch.manual_seed(42)
        gpu_kv = torch.randn((n_gpu, 2, page_size, H, D), dtype=torch.float16, device=dev)
        cpu_kv = torch.randn((n_cpu, 2, page_size, H, D), dtype=torch.float16, device="cpu")

        # Shuffled physical block table across GPU and CPU blocks
        perm = torch.randperm(n_gpu + n_cpu, dtype=torch.int32)
        bt = perm.unsqueeze(0).to(dev)
        t2r = torch.zeros((3,), dtype=torch.int32, device=dev)

        # Small cache (6 blocks = 600 spans) to exercise eviction heavily
        hc = _QsaSpanHotCache(
            dev=dev, dtype=torch.float16, page_size=page_size,
            num_kv_heads=H, head_dim=D, n_gpu=n_gpu, n_cpu=n_cpu,
            hot_spans_target=600,
        )
        self.assertEqual(hc.n_slots, 600)

        def make_idx(span_ids_rows):
            rows = []
            for sids in span_ids_rows:
                toks = []
                for s in sids:
                    if s < 0:
                        toks.extend([-1, -1, -1, -1])
                    else:
                        toks.extend([s * 4, s * 4 + 1, s * 4 + 2, s * 4 + 3])
                rows.append(toks[:512])
            return torch.tensor(rows, dtype=torch.int32, device=dev)

        # Step 1: cold miss across GPU + CPU + invalid (-1)
        idx1 = make_idx([
            list(range(0, 120)) + [-1] * 8,
            list(range(60, 180)) + [-1] * 8,
            list(range(120, 240)) + [-1] * 8,
        ])
        c1, hbt1 = hc.step(gpu_kv, cpu_kv, bt, t2r, idx1, lib)
        torch.cuda.synchronize()
        rk1, rv1 = _gather_reference(gpu_kv, cpu_kv, bt, t2r, idx1, page_size)
        hk1, hv1 = _gather_from_hot(hc.hot_kv, hbt1, t2r, c1, page_size)
        self.assertTrue(torch.equal(rk1, hk1))
        self.assertTrue(torch.equal(rv1, hv1))

        # Step 2: 100% cache hit -> 0 CPU misses, 0 GPU misses!
        c2, hbt2 = hc.step(gpu_kv, cpu_kv, bt, t2r, idx1, lib)
        self.assertEqual(int(hc.out_counts[0].item()), 0)
        self.assertEqual(int(hc.out_counts[1].item()), 0)
        torch.cuda.synchronize()
        hk2, hv2 = _gather_from_hot(hc.hot_kv, hbt2, t2r, c2, page_size)
        self.assertTrue(torch.equal(rk1, hk2))
        self.assertTrue(torch.equal(rv1, hv2))

        # Step 3: pressure eviction across 1200+ distinct spans (exceeds 600-slot cache)
        for base in (300, 600, 900, 1200, 1500):
            idx_e = make_idx([
                list(range(base, base + 128)),
                list(range(base + 64, base + 192)),
                list(range(base + 128, base + 256)),
            ])
            ce, hbte = hc.step(gpu_kv, cpu_kv, bt, t2r, idx_e, lib)
            torch.cuda.synchronize()
            rke, rve = _gather_reference(gpu_kv, cpu_kv, bt, t2r, idx_e, page_size)
            hke, hve = _gather_from_hot(hc.hot_kv, hbte, t2r, ce, page_size)
            self.assertTrue(torch.equal(rke, hke))
            self.assertTrue(torch.equal(rve, hve))

        # Step 4: write invalidation coherency test
        # Mutate token 1500*4 + 2 in underlying KV (either GPU or CPU) and invalidate
        target_pos = 1500 * 4 + 2
        target_pblk = int(perm[target_pos // page_size].item())
        target_off = target_pos % page_size
        new_val = torch.full((H, D), 123.5, dtype=torch.float16)
        if target_pblk < n_gpu:
            gpu_kv[target_pblk, 0, target_off] = new_val.to(dev)
            gpu_kv[target_pblk, 1, target_off] = -new_val.to(dev)
        else:
            cpu_kv[target_pblk - n_gpu, 0, target_off] = new_val
            cpu_kv[target_pblk - n_gpu, 1, target_off] = -new_val
        phys_slot = torch.tensor([target_pblk * page_size + target_off], dtype=torch.int64)
        hc.invalidate_slots_cpu(phys_slot, lib)
        idx_inv = make_idx([
            list(range(1500, 1628)),
            list(range(1500, 1628)),
            list(range(1500, 1628)),
        ])
        ci, hbti = hc.step(gpu_kv, cpu_kv, bt, t2r, idx_inv, lib)
        torch.cuda.synchronize()
        rki, rvi = _gather_reference(gpu_kv, cpu_kv, bt, t2r, idx_inv, page_size)
        hki, hvi = _gather_from_hot(hc.hot_kv, hbti, t2r, ci, page_size)
        self.assertTrue(torch.equal(rki, hki))
        self.assertTrue(torch.equal(rvi, hvi))

        # Step 5: clean fallback when unique spans exceed cache capacity (600)
        idx_big = torch.arange(0, 700 * 4, dtype=torch.int32, device=dev).view(1, -1)
        res_big = hc.step(gpu_kv, cpu_kv, bt, t2r[:1], idx_big, lib)
        self.assertIsNone(res_big)
        # Ensure cache remains consistent after rejected step
        ci2, hbti2 = hc.step(gpu_kv, cpu_kv, bt, t2r, idx_inv, lib)
        torch.cuda.synchronize()
        hki2, hvi2 = _gather_from_hot(hc.hot_kv, hbti2, t2r, ci2, page_size)
        self.assertTrue(torch.equal(rki, hki2))
        self.assertTrue(torch.equal(rvi, hvi2))


    def test_page_size_32_does_not_clamp_slots_below_target(self):
        lib = _load_qsa_span_lib()
        self.assertIsNotNone(lib)
        dev = torch.device("cuda:0")
        hc = _QsaSpanHotCache(
            dev=dev, dtype=torch.float16, page_size=32,
            num_kv_heads=1, head_dim=256, n_gpu=64, n_cpu=1000,
            hot_spans_target=1600,
        )
        self.assertEqual(hc.hot_blocks, 200)
        self.assertEqual(hc.n_slots, 1600)


    def test_qsa_span_bridge_cuda_bit_exact(self):
        """Verify single-call C++ p12_qsa_bridge_cuda matches reference KV gather bit-for-bit."""
        import torch
        from yuzuri_1cat.hooks.cpu_overflow_kv import _QsaSpanHotCache, _load_qsa_span_lib

        if not torch.cuda.is_available():
            self.skipTest("CUDA required")
        lib = _load_qsa_span_lib()
        if lib is None or not hasattr(lib, "p12_qsa_bridge_cuda"):
            self.skipTest("p12_qsa_bridge_cuda not built")

        dev = torch.device("cuda:0")
        page_size, n_gpu, n_cpu, h_kv, d = 32, 4, 8, 1, 256
        gpu_kv = torch.randn((n_gpu, 2, page_size, h_kv, d), dtype=torch.float16, device=dev)
        cpu_kv = torch.randn((n_cpu, 2, page_size, h_kv, d), dtype=torch.float16, pin_memory=True)
        hc = _QsaSpanHotCache(dev, torch.float16, page_size, h_kv, d, n_gpu, n_cpu, hot_spans_target=64)

        import numpy as np
        bt_cpu = np.arange(n_gpu + n_cpu, dtype=np.int32).reshape(1, -1)
        idx = torch.tensor(
            [[0, 1, 35, 128, 129, 255, 300, -1], [2, 3, 130, 131, 256, 301, 302, -1]],
            dtype=torch.int32,
            device=dev,
        )
        wr_slots = torch.tensor([n_gpu * page_size + 5, 7], dtype=torch.int64, device=dev)
        wr_k = torch.randn((2, h_kv, d), dtype=torch.float16, device=dev)
        wr_v = torch.randn((2, h_kv, d), dtype=torch.float16, device=dev)

        # Write GPU slot first (as DeepSplitFullGraph graphs[i] does)
        err = lib.p12_qsa_write_gpu_slots_cuda(
            wr_k.data_ptr(), wr_v.data_ptr(), gpu_kv.data_ptr(), wr_slots.data_ptr(),
            2, n_gpu * page_size, page_size, hc.blk_bytes, hc.kv_plane_bytes, hc.tok_bytes,
            int(torch.cuda.current_stream(dev).cuda_stream),
        )
        self.assertEqual(err, 0)

        res = hc.decode_step_fused(gpu_kv, cpu_kv, bt_cpu, 1, bt_cpu.shape[1], None, idx, wr_slots, wr_k, wr_v, lib)
        self.assertIsNotNone(res)
        compact_idx, hot_bt = res
        torch.cuda.synchronize(dev)

        # Check CPU overflow write landed in cpu_kv[0, :, 5] and GPU write landed in gpu_kv[0, :, 7]
        self.assertTrue(torch.equal(cpu_kv[0, 0, 5], wr_k[0].cpu()))
        self.assertTrue(torch.equal(cpu_kv[0, 1, 5], wr_v[0].cpu()))
        self.assertTrue(torch.equal(gpu_kv[0, 0, 7], wr_k[1]))
        self.assertTrue(torch.equal(gpu_kv[0, 1, 7], wr_v[1]))

        # Check every valid token in compact_idx points to exact K/V in hc.hot_kv
        c_cpu = compact_idx.cpu()
        i_cpu = idx.cpu()
        hot_cpu = hc.hot_kv.cpu()
        gpu_cpu = gpu_kv.cpu()
        for q in range(2):
            for c in range(idx.shape[1]):
                t = int(i_cpu[q, c].item())
                ct = int(c_cpu[q, c].item())
                if t < 0:
                    self.assertEqual(ct, -1)
                    continue
                lb, lo = t // page_size, t % page_size
                pb = int(bt_cpu[0, lb])
                ref_k = gpu_cpu[pb, 0, lo] if pb < n_gpu else cpu_kv[pb - n_gpu, 0, lo]
                ref_v = gpu_cpu[pb, 1, lo] if pb < n_gpu else cpu_kv[pb - n_gpu, 1, lo]
                hb, ho = ct // page_size, ct % page_size
                self.assertTrue(torch.equal(hot_cpu[hb, 0, ho], ref_k), f"K mismatch at ({q},{c}) tok={t}")
                self.assertTrue(torch.equal(hot_cpu[hb, 1, ho], ref_v), f"V mismatch at ({q},{c}) tok={t}")




    def test_qsa_span_unified_gpu_kv_zero_gmiss_bit_exact(self):
        """Unified [n_gpu + hot_blocks] layout skips GPU->hot copies (gmiss==0) and stays bit-exact."""
        import numpy as np
        import torch
        from yuzuri_1cat.hooks.cpu_overflow_kv import _QsaSpanHotCache, _load_qsa_span_lib

        if not torch.cuda.is_available():
            self.skipTest("no CUDA")
        lib = _load_qsa_span_lib()
        if lib is None or not hasattr(lib, "p12_qsa_bridge_cuda"):
            self.skipTest("p12_qsa_bridge_cuda unavailable")

        dev = torch.device("cuda:0")
        page_size = 32
        n_gpu, hot_blocks, n_cpu = 8, 16, 16
        H, D = 1, 256
        unified_kv = torch.zeros((n_gpu + hot_blocks, 2, page_size, H, D), dtype=torch.float16, device=dev)
        gpu_kv = unified_kv[:n_gpu]
        torch.manual_seed(77)
        gpu_kv.copy_(torch.randn_like(gpu_kv))
        cpu_kv = torch.randn((n_cpu, 2, page_size, H, D), dtype=torch.float16)

        bt_np = np.zeros((2, 16), dtype=np.int32)
        bt_np[0, :12] = np.array([0, 1, 8, 9, 2, 10, 11, 3, 12, 13, 14, 15], dtype=np.int32)
        bt_np[1, :12] = np.array([4, 16, 17, 5, 18, 19, 6, 20, 21, 7, 22, 23], dtype=np.int32)

        hc = _QsaSpanHotCache(
            dev=dev, dtype=torch.float16, page_size=page_size,
            num_kv_heads=H, head_dim=D, n_gpu=n_gpu, n_cpu=n_cpu,
            hot_spans_target=hot_blocks * 8,
            unified_kv=unified_kv,
        )
        self.assertTrue(hc.unified)
        self.assertEqual(hc.attn_kv.data_ptr(), unified_kv.data_ptr())
        self.assertEqual(hc.hot_kv.data_ptr(), gpu_kv.data_ptr() + n_gpu * hc.blk_bytes)

        def _ref_kv(req_i: int, tok: int):
            pblk = int(bt_np[req_i, tok // page_size])
            off = tok % page_size
            if pblk < n_gpu:
                return gpu_kv[pblk, 0, off].cpu(), gpu_kv[pblk, 1, off].cpu()
            return cpu_kv[pblk - n_gpu, 0, off], cpu_kv[pblk - n_gpu, 1, off]

        t2r = torch.tensor([0, 0, 1, 1], dtype=torch.int32, device=dev)
        idx = torch.randint(0, 12 * page_size, (4, 64), dtype=torch.int32, device=dev)
        idx[0, 0] = -1
        compact, hot_bt = hc.decode_step_fused(
            gpu_kv, cpu_kv, bt_np, 2, 12, t2r, idx, None, None, None, lib
        )
        torch.cuda.synchronize()
        self.assertIsNotNone(compact)
        self.assertEqual(int(hot_bt.shape[1]), n_gpu + hot_blocks)
        self.assertEqual(int(hc.out_counts[1].item()), 0, "gmiss must be strictly 0 in unified mode")
        self.assertGreater(int(hc.out_counts[0].item()), 0)

        attn_cpu = hc.attn_kv.cpu()
        comp_cpu = compact.cpu()
        idx_cpu = idx.cpu()
        for q in range(4):
            req_i = int(t2r[q].item())
            for c in range(64):
                tok = int(idx_cpu[q, c].item())
                ci = int(comp_cpu[q, c].item())
                if tok < 0:
                    self.assertEqual(ci, -1)
                else:
                    rk, rv = _ref_kv(req_i, tok)
                    hk = attn_cpu[ci // page_size, 0, ci % page_size]
                    hv = attn_cpu[ci // page_size, 1, ci % page_size]
                    self.assertTrue(torch.equal(hk, rk) and torch.equal(hv, rv))

        # Write new GPU + CPU tokens and verify immediate bit-exact readback with gmiss==0
        wr_slots = torch.tensor([
            int(bt_np[0, 0]) * page_size + 3,
            int(bt_np[0, 2]) * page_size + 5,
            int(bt_np[1, 0]) * page_size + 7,
            int(bt_np[1, 1]) * page_size + 11,
        ], dtype=torch.int64, device=dev)
        wr_k = torch.randn((4, H, D), dtype=torch.float16, device=dev)
        wr_v = torch.randn((4, H, D), dtype=torch.float16, device=dev)
        stream_ptr = int(torch.cuda.current_stream(dev).cuda_stream)
        err = lib.p12_qsa_write_gpu_slots_cuda(
            wr_k.data_ptr(), wr_v.data_ptr(), gpu_kv.data_ptr(), wr_slots.data_ptr(),
            4, n_gpu * page_size, page_size, hc.blk_bytes, hc.kv_plane_bytes, hc.tok_bytes, stream_ptr
        )
        self.assertEqual(err, 0)
        idx2 = idx.clone()
        idx2[0, 1] = 0 * page_size + 3
        idx2[1, 1] = 2 * page_size + 5
        idx2[2, 1] = 0 * page_size + 7
        idx2[3, 1] = 1 * page_size + 11
        compact2, _ = hc.decode_step_fused(
            gpu_kv, cpu_kv, bt_np, 2, 12, t2r, idx2, wr_slots, wr_k, wr_v, lib
        )
        torch.cuda.synchronize()
        self.assertEqual(int(hc.out_counts[1].item()), 0, "gmiss must remain 0 after writes")
        attn_cpu2 = hc.attn_kv.cpu()
        comp_cpu2 = compact2.cpu()
        idx_cpu2 = idx2.cpu()
        for q in range(4):
            req_i = int(t2r[q].item())
            for c in range(64):
                tok = int(idx_cpu2[q, c].item())
                ci = int(comp_cpu2[q, c].item())
                if tok < 0:
                    self.assertEqual(ci, -1)
                else:
                    rk, rv = _ref_kv(req_i, tok)
                    hk = attn_cpu2[ci // page_size, 0, ci % page_size]
                    hv = attn_cpu2[ci // page_size, 1, ci % page_size]
                    self.assertTrue(torch.equal(hk, rk) and torch.equal(hv, rv))


if __name__ == "__main__":
    unittest.main()


class TestQsaSpanHotCacheFused(unittest.TestCase):
    def test_qsa_span_decode_step_fused_bit_exact(self):
        import numpy as np
        import torch
        from yuzuri_1cat.hooks.cpu_overflow_kv import _QsaSpanHotCache, _load_qsa_span_lib

        if not torch.cuda.is_available():
            self.skipTest("CUDA not available")
        lib = _load_qsa_span_lib()
        assert lib is not None and hasattr(lib, "p12_qsa_decode_step_bt")

        dev = torch.device("cuda:0")
        page_size = 32
        n_gpu = 8
        n_cpu = 16
        H, D = 1, 256
        gpu_kv = torch.randn((n_gpu, 2, page_size, H, D), dtype=torch.float16, device=dev)
        cpu_kv = torch.randn((n_cpu, 2, page_size, H, D), dtype=torch.float16)

        # 2 requests with distinct block tables (mix of GPU and CPU blocks)
        bt_np = np.zeros((2, 16), dtype=np.int32)
        bt_np[0, :12] = np.array([0, 1, 8, 9, 2, 10, 11, 3, 12, 13, 14, 15], dtype=np.int32)
        bt_np[1, :12] = np.array([4, 16, 17, 5, 18, 19, 6, 20, 21, 7, 22, 23], dtype=np.int32)

        hc = _QsaSpanHotCache(
            dev=dev, dtype=torch.float16, page_size=page_size,
            num_kv_heads=H, head_dim=D, n_gpu=n_gpu, n_cpu=n_cpu,
            hot_spans_target=256,
        )

        def _ref_kv(req_i: int, tok: int):
            pblk = int(bt_np[req_i, tok // page_size])
            off = tok % page_size
            if pblk < n_gpu:
                return gpu_kv[pblk, 0, off].cpu(), gpu_kv[pblk, 1, off].cpu()
            return cpu_kv[pblk - n_gpu, 0, off], cpu_kv[pblk - n_gpu, 1, off]

        # Step 1: initial read with no writes, 2 requests (n_q=4, k_w=64)
        torch.manual_seed(123)
        t2r = torch.tensor([0, 0, 1, 1], dtype=torch.int32, device=dev)
        idx = torch.randint(0, 12 * page_size, (4, 64), dtype=torch.int32, device=dev)
        idx[0, 0] = -1
        idx[3, -1] = -1
        compact, hot_bt = hc.decode_step_fused(
            gpu_kv, cpu_kv, bt_np, 2, 12, t2r, idx, None, None, None, lib
        )
        torch.cuda.synchronize()
        assert compact is not None and hot_bt.shape[0] == 2
        hot_cpu = hc.hot_kv.cpu()
        comp_cpu = compact.cpu()
        idx_cpu = idx.cpu()
        for q in range(4):
            req_i = int(t2r[q].item())
            for c in range(64):
                tok = int(idx_cpu[q, c].item())
                ci = int(comp_cpu[q, c].item())
                if tok < 0:
                    assert ci == -1
                else:
                    rk, rv = _ref_kv(req_i, tok)
                    hk = hot_cpu[ci // page_size, 0, ci % page_size]
                    hv = hot_cpu[ci // page_size, 1, ci % page_size]
                    assert torch.equal(hk, rk) and torch.equal(hv, rv)

        # Step 2: write 4 new tokens (2 GPU slots + 2 CPU overflow slots) into spans ALREADY cached,
        # then immediately read those exact tokens in the SAME fused step!
        wr_slots_list = [
            int(bt_np[0, 0]) * page_size + 3,   # GPU slot
            int(bt_np[0, 2]) * page_size + 5,   # CPU overflow slot
            int(bt_np[1, 0]) * page_size + 7,   # GPU slot
            int(bt_np[1, 1]) * page_size + 11,  # CPU overflow slot
        ]
        wr_slots = torch.tensor(wr_slots_list, dtype=torch.int64, device=dev)
        wr_k = torch.randn((4, H, D), dtype=torch.float16, device=dev)
        wr_v = torch.randn((4, H, D), dtype=torch.float16, device=dev)
        stream_ptr = int(torch.cuda.current_stream(dev).cuda_stream)
        err = lib.p12_qsa_write_gpu_slots_cuda(
            wr_k.data_ptr(), wr_v.data_ptr(), gpu_kv.data_ptr(), wr_slots.data_ptr(),
            4, n_gpu * page_size, page_size, hc.blk_bytes, hc.kv_plane_bytes, hc.tok_bytes, stream_ptr
        )
        assert err == 0

        # Ensure the freshly written tokens are included in idx2
        idx2 = idx.clone()
        idx2[0, 1] = 0 * page_size + 3
        idx2[1, 1] = 2 * page_size + 5
        idx2[2, 1] = 0 * page_size + 7
        idx2[3, 1] = 1 * page_size + 11
        compact2, _ = hc.decode_step_fused(
            gpu_kv, cpu_kv, bt_np, 2, 12, t2r, idx2, wr_slots, wr_k, wr_v, lib
        )
        torch.cuda.synchronize()
        assert compact2 is not None
        hot_cpu2 = hc.hot_kv.cpu()
        comp_cpu2 = compact2.cpu()
        idx_cpu2 = idx2.cpu()
        wr_k_cpu = wr_k.cpu()
        wr_v_cpu = wr_v.cpu()
        # Verify underlying gpu_kv & cpu_kv were updated AND hot_kv returns bit-exact new values!
        for w_i, (q_i, tok_w) in enumerate([(0, 3), (1, 2 * page_size + 5), (2, 7), (3, 1 * page_size + 11)]):
            req_i = int(t2r[q_i].item())
            rk, rv = _ref_kv(req_i, tok_w)
            assert torch.equal(rk, wr_k_cpu[w_i]) and torch.equal(rv, wr_v_cpu[w_i])
        for q in range(4):
            req_i = int(t2r[q].item())
            for c in range(64):
                tok = int(idx_cpu2[q, c].item())
                ci = int(comp_cpu2[q, c].item())
                if tok < 0:
                    assert ci == -1
                else:
                    rk, rv = _ref_kv(req_i, tok)
                    hk = hot_cpu2[ci // page_size, 0, ci % page_size]
                    hv = hot_cpu2[ci // page_size, 1, ci % page_size]
                    assert torch.equal(hk, rk) and torch.equal(hv, rv)
