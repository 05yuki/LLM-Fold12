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

if __name__ == "__main__":
    unittest.main()
