#!/usr/bin/env python3
"""Reproduce standalone CUDA kernel benchmarks from README (p12 linear GEMV & p12-KV FlashDecoding).

Example:
  python3 tools/repro/bench_kernels.py --ctx 98304 --iters 30
"""
import argparse
import ctypes
import os
import sys
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if os.path.join(ROOT, "python") not in sys.path:
    sys.path.insert(0, os.path.join(ROOT, "python"))

from yuzuri_1cat.hooks import p12_kv, p12_linear


def _time_ms(fn, warmup: int = 5, iters: int = 30) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(iters):
        fn()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) / iters


def bench_linear(dev, rows: int, cols: int, iters: int) -> None:
    cc = torch.cuda.get_device_capability(dev)
    dtype = torch.bfloat16 if cc[0] >= 8 else torch.float16
    w_bf16 = (torch.randn((rows, cols), dtype=torch.float32) * 0.05).to(torch.bfloat16)
    p = p12_linear.pack_gpu(w_bf16, dev)
    w_ref = w_bf16.to(device=dev, dtype=dtype)
    lib = p12_linear._lib()
    stream = ctypes.c_void_p(torch.cuda.current_stream(dev).cuda_stream)
    p12_bytes = p["sm"].numel() + p["ex"].numel() + p["ecol"].numel() * 8
    print(f"=== Linear GEMV [{rows} x {cols}] ({dtype}, esc={p['n_esc']}) ===")
    for M in (1, 4):
        x = torch.randn((M, cols), device=dev, dtype=dtype) * 0.25
        y = torch.empty((M, rows), device=dev, dtype=dtype)
        if dtype == torch.bfloat16:
            fn_p12 = lambda: lib.gemv_p12_bf16(
                p["sm"].data_ptr(), p["ex"].data_ptr(), p["rowptr"].data_ptr(),
                p["ecol"].data_ptr(), p["ev"].data_ptr(),
                x.data_ptr(), y.data_ptr(), M, rows, cols,
                int(p["lut_lo"]), int(p["lut_hi"]), stream,
            )
        else:
            fn_p12 = lambda: lib.gemv_p12_h16(
                p["sm"].data_ptr(), p["ex"].data_ptr(), p["rowptr"].data_ptr(),
                p["ecol"].data_ptr(), p["ev"].data_ptr(),
                x.data_ptr(), y.data_ptr(), M, rows, cols,
                int(p["lut_lo"]), int(p["lut_hi"]), stream,
            )
        ms_p12 = _time_ms(fn_p12, iters=iters)
        ms_cublas = _time_ms(lambda: torch.matmul(x, w_ref.T), iters=iters)
        gbps = (p12_bytes / (ms_p12 * 1e-3)) / 1e9
        print(f"  M={M}: p12={ms_p12:.3f} ms ({gbps:.1f} GB/s) | cuBLAS={ms_cublas:.3f} ms | speedup={ms_cublas / ms_p12:.2f}x")


def bench_kv(dev, ctx: int, head_dim: int, num_q_heads: int, num_kv_heads: int, iters: int) -> None:
    cc = torch.cuda.get_device_capability(dev)
    dtype = torch.bfloat16 if cc[0] >= 8 else torch.float16
    io_bf16 = 1 if dtype == torch.bfloat16 else 0
    block_size = 16
    num_blocks = (ctx + block_size - 1) // block_size
    pe = p12_kv.packed_elems(head_dim)
    kv_cache = torch.zeros((num_blocks, 2, block_size, num_kv_heads, pe), dtype=dtype, device=dev)
    k_cache, v_cache = kv_cache.unbind(1)
    esc_per_block = 32
    total_bh = num_blocks * num_kv_heads
    pool_cap = total_bh * esc_per_block
    k_pool = torch.empty(pool_cap, dtype=torch.int32, device=dev)
    k_cur = torch.zeros(total_bh, dtype=torch.int32, device=dev)
    k_drop = torch.zeros(1, dtype=torch.int32, device=dev)
    v_pool = torch.empty(pool_cap, dtype=torch.int32, device=dev)
    v_cur = torch.zeros(total_bh, dtype=torch.int32, device=dev)
    v_drop = torch.zeros(1, dtype=torch.int32, device=dev)
    lib = p12_kv._get_lib()
    stream = ctypes.c_void_p(torch.cuda.current_stream(dev).cuda_stream)
    elem_b = k_cache.element_size()

    chunk = 4096
    for s in range(0, ctx, chunk):
        e = min(ctx, s + chunk)
        n = e - s
        k_in = (torch.randn((n, num_kv_heads, head_dim), device=dev, dtype=torch.float32) * 0.5).to(dtype)
        v_in = (torch.randn((n, num_kv_heads, head_dim), device=dev, dtype=torch.float32) * 0.5).to(dtype)
        sm = torch.arange(s, e, dtype=torch.int64, device=dev)
        p12_kv._check_cuda(lib.p12_kv_pack_inline(
            k_in.data_ptr(), k_in.stride(0), k_in.stride(1), sm.data_ptr(),
            k_cache.data_ptr(), k_cache.stride(0) * elem_b, k_cache.stride(1) * elem_b, k_cache.stride(2) * elem_b,
            k_pool.data_ptr(), k_cur.data_ptr(), k_drop.data_ptr(), esc_per_block,
            n, block_size, num_kv_heads, head_dim, io_bf16, stream,
        ), "pack(K)")
        p12_kv._check_cuda(lib.p12_kv_pack_inline(
            v_in.data_ptr(), v_in.stride(0), v_in.stride(1), sm.data_ptr(),
            v_cache.data_ptr(), v_cache.stride(0) * elem_b, v_cache.stride(1) * elem_b, v_cache.stride(2) * elem_b,
            v_pool.data_ptr(), v_cur.data_ptr(), v_drop.data_ptr(), esc_per_block,
            n, block_size, num_kv_heads, head_dim, io_bf16, stream,
        ), "pack(V)")
    torch.cuda.synchronize()
    drops = int(k_drop[0].item()) + int(v_drop[0].item())
    bt = torch.arange(num_blocks, dtype=torch.int32, device=dev).unsqueeze(0).contiguous()
    sl = torch.tensor([ctx], dtype=torch.int32, device=dev)
    print(f"=== p12-KV FlashDecoding (ctx={ctx}, D={head_dim}, Hq={num_q_heads}, Hkv={num_kv_heads}, {dtype}, drops={drops}) ===")
    for q_len in (1, 4):
        q = (torch.randn((q_len, num_q_heads, head_dim), device=dev, dtype=torch.float32) * 0.25).to(dtype)
        out = torch.empty_like(q)
        splits = p12_kv._choose_splits(1, num_q_heads, num_kv_heads, head_dim, q_len, 0, ctx)
        po, pm, ps = p12_kv._get_decode_scratch(dev, q_len, num_q_heads, splits, head_dim)
        fn = lambda: p12_kv._check_cuda(lib.p12_kv_decode_coop_inline_launch(
            q.data_ptr(), q.stride(0), q.stride(1),
            k_cache.data_ptr(), k_cache.stride(0) * elem_b, k_cache.stride(1) * elem_b, k_cache.stride(2) * elem_b, k_pool.data_ptr(),
            v_cache.data_ptr(), v_cache.stride(0) * elem_b, v_cache.stride(1) * elem_b, v_cache.stride(2) * elem_b, v_pool.data_ptr(), pool_cap,
            bt.data_ptr(), sl.data_ptr(), po.data_ptr(), pm.data_ptr(), ps.data_ptr(),
            out.data_ptr(), out.stride(0), out.stride(1),
            1, q_len, num_q_heads, num_kv_heads, head_dim,
            block_size, bt.stride(0), splits, 0,
            float(head_dim ** -0.5), 0.0, io_bf16, stream,
        ), "decode")
        ms = _time_ms(fn, iters=iters)
        print(f"  q_len={q_len}: {ms:.3f} ms ({ms / q_len:.3f} ms/tok, splits={splits})")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, default=14336)
    ap.add_argument("--cols", type=int, default=5120)
    ap.add_argument("--ctx", type=int, default=98304)
    ap.add_argument("--head-dim", type=int, default=256)
    ap.add_argument("--hq", type=int, default=4)
    ap.add_argument("--hkv", type=int, default=1)
    ap.add_argument("--iters", type=int, default=30)
    args = ap.parse_args()
    dev = torch.device("cuda:0")
    props = torch.cuda.get_device_properties(dev)
    print(f"GPU: {props.name} (sm_{props.major}{props.minor}, {props.multi_processor_count} SMs)")
    bench_linear(dev, args.rows, args.cols, args.iters)
    bench_kv(dev, args.ctx, args.head_dim, args.hq, args.hkv, args.iters)


if __name__ == "__main__":
    main()
