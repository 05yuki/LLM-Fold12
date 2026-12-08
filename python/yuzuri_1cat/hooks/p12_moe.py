"""12-bit exact lossless BF16 MoE weights on SM70 with per-expert GPU packing and fused MoE GEMV.

Hooks UnquantizedFusedMoEMethod.{create_weights, process_weights_after_loading, forward_cuda, forward_native}:
- Loads unmodified BF16 MoE expert weights onto CPU without FP16 truncation or VRAM spike.
- Packs every expert on GPU into 12-bit exact p12 planes (per-expert optimal base exponent).
- Decode (1 <= M <= 16): 2-kernel fused indexed MoE GEMV (w13+GeGLU/SwiGLU -> w2+weighted reduce, 0 spill, no atomicAdd).
- Prefill (M > 16): per-active-expert unpack into tiny FP16 scratch + cuBLAS Tensor Cores.

Opt-in via YUZURI_1CAT_P12_MOE=1 (or automatically active when YUZURI_1CAT_P12_LINEAR=1 and YUZURI_1CAT_P12_MOE!=0).
"""
import ctypes
import os

from yuzuri_1cat import _features, _finder, _libs, _seam

HOOK = "p12_moe"
_features.register(
    HOOK,
    optional=_features.OPT,
    group="sm70_bf16",
    what="12-bit exact BF16 MoE expert weights with per-expert GPU packing and fused SM70 MoE GEMV",
)

_LIB = None
_OP_REGISTERED = False
_SCRATCH = {"w13": None, "w2": None}
_TOT = {"layers": 0, "packed": 0, "bf16": 0, "esc": 0}


def _enabled() -> bool:
    v = os.environ.get("YUZURI_1CAT_P12_MOE")
    if v is not None:
        return v == "1"
    return (
        os.environ.get("YUZURI_1CAT_P12_LINEAR", "0") == "1"
        or os.environ.get("P12_LINEAR", "0") == "1"
    )


def _find_lib_path() -> str:
    path = _libs.find_lib("libp12_moe.so", ("YUZURI_1CAT_P12_MOE_LIB",))
    if path is not None:
        return path
    raise FileNotFoundError("yuzuri-1cat: libp12_moe.so not found (run ./setup.sh or set YUZURI_1CAT_P12_MOE_LIB)")


def _lib():
    global _LIB
    if _LIB is None:
        _LIB = ctypes.CDLL(_find_lib_path())
        _LIB.p12_moe_fwd_h16.restype = None
        _LIB.p12_moe_fwd_h16.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
        ]
        _LIB.p12_moe_unpack_expert_h16.restype = None
        _LIB.p12_moe_unpack_expert_h16.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
        ]
        if hasattr(_LIB, "p12_moe_unpack_range_h16"):
            _LIB.p12_moe_unpack_range_h16.restype = None
            _LIB.p12_moe_unpack_range_h16.argtypes = [
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
            ]
        if hasattr(_LIB, "p12_moe_fwd_bf16"):
            _LIB.p12_moe_fwd_bf16.restype = None
            _LIB.p12_moe_fwd_bf16.argtypes = [
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
            ]
        for _gname in ("p12_moe_fwd_grouped_h16", "p12_moe_fwd_grouped_bf16"):
            if hasattr(_LIB, _gname):
                _gfn = getattr(_LIB, _gname)
                _gfn.restype = None
                _gfn.argtypes = [
                    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                    ctypes.c_void_p, ctypes.c_void_p,
                    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                    ctypes.c_void_p, ctypes.c_void_p,
                    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                    ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
                ]
        if hasattr(_LIB, "p12_moe_unpack_range_bf16"):
            _LIB.p12_moe_unpack_range_bf16.restype = None
            _LIB.p12_moe_unpack_range_bf16.argtypes = [
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
            ]
        if hasattr(_LIB, "p12_moe_unpack_list_h16"):
            _LIB.p12_moe_unpack_list_h16.restype = None
            _LIB.p12_moe_unpack_list_h16.argtypes = [ctypes.c_void_p] * 8 + [ctypes.c_int] * 3 + [ctypes.c_void_p]
        if hasattr(_LIB, "p12_moe_pad_x_h16"):
            _LIB.p12_moe_pad_x_h16.restype = None
            _LIB.p12_moe_pad_x_h16.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int] * 3 + [ctypes.c_void_p]
        if hasattr(_LIB, "p12_moe_act_pad_h16"):
            _LIB.p12_moe_act_pad_h16.restype = None
            _LIB.p12_moe_act_pad_h16.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int] * 4 + [ctypes.c_void_p]
        if hasattr(_LIB, "p12_moe_unpad_y_h16"):
            _LIB.p12_moe_unpad_y_h16.restype = None
            _LIB.p12_moe_unpad_y_h16.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int] * 3 + [ctypes.c_void_p]
        if hasattr(_LIB, "p12_moe_gather_reduce_h16"):
            _LIB.p12_moe_gather_reduce_h16.restype = None
            _LIB.p12_moe_gather_reduce_h16.argtypes = [ctypes.c_void_p] * 5 + [ctypes.c_int] * 3 + [ctypes.c_void_p]
        if hasattr(_LIB, "p12_moe_prefill_wmma_h16"):
            _LIB.p12_moe_prefill_wmma_h16.restype = None
            _LIB.p12_moe_prefill_wmma_h16.argtypes = (
                [ctypes.c_void_p] * 18 + [ctypes.c_int] * 4 + [ctypes.c_void_p]
            )
        if hasattr(_LIB, "p12_moe_prefill_wmma_h16_ex"):
            _LIB.p12_moe_prefill_wmma_h16_ex.restype = None
            _LIB.p12_moe_prefill_wmma_h16_ex.argtypes = (
                [ctypes.c_void_p] * 18 + [ctypes.c_int] * 5 + [ctypes.c_void_p]
            )
    return _LIB


def _ptr(t):
    return ctypes.c_void_p(t.data_ptr())


_LUT_MW_CACHE: dict[tuple[int, int], bool] = {}


def _luts_need_multi_window(exp_luts) -> bool:
    """Return True iff any expert LUT has non-zero exponent span > 29 (rare bimodal)."""
    key = (int(exp_luts.data_ptr()), int(exp_luts.numel()))
    cached = _LUT_MW_CACHE.get(key)
    if cached is not None:
        return cached
    import torch
    e = exp_luts[:, :15].to(torch.int32)
    nz = e > 0
    if not bool(nz.any().item()):
        res = False
    else:
        e_min = torch.where(nz, e, torch.full_like(e, 255)).min(dim=1).values
        e_max = torch.where(nz, e, torch.zeros_like(e)).max(dim=1).values
        valid = nz.any(dim=1)
        span = torch.where(valid, e_max - e_min, torch.zeros_like(e_max))
        res = bool((span > 32).any().item())
    if len(_LUT_MW_CACHE) > 2048:
        _LUT_MW_CACHE.clear()
    _LUT_MW_CACHE[key] = res
    return res


def pack_moe_gpu(w_cpu, dev, chunk_experts: int = 32):
    """Bit-exact per-expert GPU p12 packing for [E, R, C] BF16 weights (Top-15 Exponent LUT)."""
    import torch

    if w_cpu.dtype != torch.bfloat16:
        raise TypeError(f"p12 pack_moe_gpu requires torch.bfloat16 weights, got {w_cpu.dtype}")
    E, R, C = w_cpu.shape
    sm_all = torch.empty((E, R, C), dtype=torch.uint8, device=dev)
    ex_all = torch.empty((E, R, C // 2), dtype=torch.uint8, device=dev)
    exp_luts = torch.zeros((E, 16), dtype=torch.uint8, device=dev)
    row_counts = torch.zeros(E * R, dtype=torch.int32, device=dev)
    ecol_parts = []
    ev_parts = []
    n_esc = 0
    arange15 = torch.arange(15, dtype=torch.uint8, device=dev)
    code15 = torch.full((R, C), 15, dtype=torch.uint8, device=dev)

    for e0 in range(0, E, chunk_experts):
        e1 = min(E, e0 + chunk_experts)
        wc = w_cpu[e0:e1].to(dev)
        for ei in range(e1 - e0):
            e_idx = e0 + ei
            w = wc[ei]
            u = w.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
            exp = (u >> 7) & 0xFF
            nz_val = (u != 0) & (u != 0x8000)
            h = torch.bincount(exp[nz_val], minlength=256)
            h[0] = 0
            h[255] = 0
            top15 = torch.topk(h, 15).indices.sort().values
            valid_m = h[top15] > 0
            top15_nz = torch.where(valid_m, top15, torch.zeros_like(top15))
            exp_luts[e_idx, :15] = top15_nz.to(torch.uint8)
            inv = torch.full((256,), 15, dtype=torch.uint8, device=dev)
            inv[top15[valid_m]] = arange15[valid_m]
            code_u8 = torch.where(nz_val, inv[exp], code15)
            esc = (code_u8 == 15) & nz_val
            sm = (((u >> 8) & 0x80) | (u & 0x7F)).to(torch.uint8)
            sm = torch.where(code_u8 == 15, torch.zeros_like(sm), sm)
            sm_all[e_idx].copy_(sm)
            ex_all[e_idx].copy_(code_u8[:, 0::2] | (code_u8[:, 1::2] << 4))
            idx = esc.nonzero(as_tuple=False)
            if idx.numel() > 0:
                rows_nz, cols_nz = idx[:, 0], idx[:, 1]
                row_counts[e_idx * R : (e_idx + 1) * R] = torch.bincount(rows_nz, minlength=R).to(torch.int32)
                ebits = u[rows_nz, cols_nz].to(torch.int16)
                ecol_parts.append(cols_nz.to(torch.int32))
                ev_parts.append(ebits.view(torch.bfloat16).float())
            n_esc += int(esc.sum().item())
        del wc

    rowptr = torch.zeros(E * R + 1, dtype=torch.int32, device=dev)
    rowptr[1:] = row_counts.cumsum(0).to(torch.int32)
    if ecol_parts:
        ecol = torch.cat(ecol_parts, dim=0)
        ev = torch.cat(ev_parts, dim=0)
    else:
        ecol = torch.empty(0, dtype=torch.int32, device=dev)
        ev = torch.empty(0, dtype=torch.float32, device=dev)
    return dict(
        sm=sm_all,
        ex=ex_all,
        rowptr=rowptr,
        ecol=ecol,
        ev=ev,
        exp_luts=exp_luts,
        n_esc=n_esc,
    )


def _activation_to_type(act):
    if act is None:
        return None
    s = str(act).lower().strip().rsplit(".", 1)[-1]
    if s in ("silu", "swiglu"):
        return 1
    if s in ("gelu_pytorch_tanh", "gelu_tanh", "geglu_tanh", "geglu_pytorch_tanh"):
        return 0
    return None


def _ensure_custom_op():
    global _OP_REGISTERED
    if _OP_REGISTERED:
        return
    import torch

    moe_gemv_max = int(os.environ.get("P12_MOE_GEMV_MAX", "16"))

    @torch.library.custom_op("p12::moe", mutates_args=())
    def p12_moe(
        x: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        w13_sm: torch.Tensor,
        w13_ex: torch.Tensor,
        w13_rowptr: torch.Tensor,
        w13_ecol: torch.Tensor,
        w13_ev: torch.Tensor,
        w13_luts: torch.Tensor,
        w2_sm: torch.Tensor,
        w2_ex: torch.Tensor,
        w2_rowptr: torch.Tensor,
        w2_ecol: torch.Tensor,
        w2_ev: torch.Tensor,
        w2_luts: torch.Tensor,
        E: int,
        H: int,
        N: int,
        act_type: int,
    ) -> torch.Tensor:
        x2 = x.reshape(-1, H)
        M = x2.shape[0]
        top_k = topk_ids.shape[-1]
        lib = _lib()
        stream = ctypes.c_void_p(torch.cuda.current_stream(x.device).cuda_stream)
        rp13 = _ptr(w13_rowptr) if w13_ecol.numel() > 0 else ctypes.c_void_p(0)
        rp2 = _ptr(w2_rowptr) if w2_ecol.numel() > 0 else ctypes.c_void_p(0)

        use_bf16 = x2.dtype == torch.bfloat16 and hasattr(lib, "p12_moe_fwd_bf16")
        if 1 <= M <= moe_gemv_max and (x2.dtype == torch.float16 or use_bf16):
            ids32 = topk_ids.reshape(M, top_k).to(torch.int32).contiguous()
            wts32 = topk_weights.reshape(M, top_k).to(torch.float32).contiguous()
            xc = x2 if x2.is_contiguous() else x2.contiguous()
            # Use zero-sync GPU expert grouping when either per-expert weight footprint is
            # large (>= ~4 MB, e.g. TP1/TP2 where repeated experts thrash L2 even at M=2)
            # or routing load M*top_k/E >= 0.75 gives enough collisions to amortize glue.
            use_grouped = M >= 2 and E <= 1024 and ((N * H >= 900_000) or (M * top_k * 4 >= E * 3))
            if use_bf16:
                mid = torch.empty(M * top_k, N, dtype=torch.bfloat16, device=x.device)
                out = torch.empty(M, H, dtype=torch.bfloat16, device=x.device)
                if use_grouped and hasattr(lib, "p12_moe_fwd_grouped_bf16"):
                    n_pairs = M * top_k
                    max_u = E if E < n_pairs else n_pairs
                    ws_i32 = torch.empty(2 * max_u + 2 + n_pairs, dtype=torch.int32, device=x.device)
                    pair_out = torch.empty(n_pairs, H, dtype=torch.float32, device=x.device)
                    lib.p12_moe_fwd_grouped_bf16(
                        _ptr(w13_sm), _ptr(w13_ex), rp13, _ptr(w13_ecol), _ptr(w13_ev), _ptr(w13_luts),
                        _ptr(w2_sm), _ptr(w2_ex), rp2, _ptr(w2_ecol), _ptr(w2_ev), _ptr(w2_luts),
                        _ptr(xc), _ptr(ids32), _ptr(wts32), _ptr(mid), _ptr(out),
                        _ptr(ws_i32), _ptr(pair_out),
                        M, E, H, N, top_k, act_type, stream,
                    )
                else:
                    lib.p12_moe_fwd_bf16(
                        _ptr(w13_sm), _ptr(w13_ex), rp13, _ptr(w13_ecol), _ptr(w13_ev), _ptr(w13_luts),
                        _ptr(w2_sm), _ptr(w2_ex), rp2, _ptr(w2_ecol), _ptr(w2_ev), _ptr(w2_luts),
                        _ptr(xc), _ptr(ids32), _ptr(wts32), _ptr(mid), _ptr(out),
                        M, E, H, N, top_k, act_type, stream,
                    )
            else:
                mid = torch.empty(M * top_k, N, dtype=torch.float16, device=x.device)
                out = torch.empty(M, H, dtype=torch.float16, device=x.device)
                if use_grouped and hasattr(lib, "p12_moe_fwd_grouped_h16"):
                    n_pairs = M * top_k
                    max_u = E if E < n_pairs else n_pairs
                    ws_i32 = torch.empty(2 * max_u + 2 + n_pairs, dtype=torch.int32, device=x.device)
                    pair_out = torch.empty(n_pairs, H, dtype=torch.float32, device=x.device)
                    lib.p12_moe_fwd_grouped_h16(
                        _ptr(w13_sm), _ptr(w13_ex), rp13, _ptr(w13_ecol), _ptr(w13_ev), _ptr(w13_luts),
                        _ptr(w2_sm), _ptr(w2_ex), rp2, _ptr(w2_ecol), _ptr(w2_ev), _ptr(w2_luts),
                        _ptr(xc), _ptr(ids32), _ptr(wts32), _ptr(mid), _ptr(out),
                        _ptr(ws_i32), _ptr(pair_out),
                        M, E, H, N, top_k, act_type, stream,
                    )
                else:
                    lib.p12_moe_fwd_h16(
                        _ptr(w13_sm), _ptr(w13_ex), rp13, _ptr(w13_ecol), _ptr(w13_ev), _ptr(w13_luts),
                        _ptr(w2_sm), _ptr(w2_ex), rp2, _ptr(w2_ecol), _ptr(w2_ev), _ptr(w2_luts),
                        _ptr(xc), _ptr(ids32), _ptr(wts32), _ptr(mid), _ptr(out),
                        M, E, H, N, top_k, act_type, stream,
                    )
            return out.reshape(x.shape)

        # Prefill path (M > moe_gemv_max): sorted-by-count fused CUDA bucketed bmm + zero-atomic gather-reduce.
        use_bf16_pf = x2.dtype == torch.bfloat16 and hasattr(lib, "p12_moe_unpack_range_bf16")
        work_dtype = torch.bfloat16 if use_bf16_pf else torch.float16
        xh = x2 if x2.dtype == work_dtype else x2.to(work_dtype)
        flat_ids = topk_ids.reshape(-1).to(torch.int64)
        order = torch.argsort(flat_ids, stable=False)
        counts_t = torch.bincount(flat_ids, minlength=E)
        counts = counts_t.cpu().tolist()
        tok_sorted = torch.div(order, top_k, rounding_mode="floor")
        x_sorted = xh.index_select(0, tok_sorted)
        # In fast_h16 path, each active expert slice in x_sorted is copied to xpad before writing y_sorted,
        # so reusing x_sorted in-place saves 128 MiB peak VRAM at M=4096 (0 extra allocation).
        y_sorted = x_sorted

        use_wmma_h16 = (
            os.environ.get("YUZURI_1CAT_P12_MOE_FAST_H16", "1") != "0"
            and work_dtype == torch.float16
            and (H & 15) == 0
            and (N & 15) == 0
            and hasattr(lib, "p12_moe_prefill_wmma_h16")
            and hasattr(lib, "p12_moe_gather_reduce_h16")
        )

        if use_wmma_h16:
            tile_e = []
            tile_st = []
            tile_cnt = []
            acc = 0
            for e, c in enumerate(counts):
                if c > 0:
                    st = acc
                    rem = c
                    while rem > 0:
                        chunk = 128 if rem > 128 else rem
                        tile_e.append(e)
                        tile_st.append(st)
                        tile_cnt.append(chunk)
                        st += chunk
                        rem -= chunk
                    acc += c
            num_tiles = len(tile_e)
            if num_tiles == 0:
                return torch.zeros(x.shape, dtype=x.dtype, device=x.device)
            if num_tiles <= 65535:
                tiles_dev = torch.tensor(
                    [tile_e, tile_st, tile_cnt], dtype=torch.int32, device=x.device
                )
                need_act = acc * N
                act_buf = _SCRATCH.get("act")
                if act_buf is None or act_buf.numel() < need_act or act_buf.device != x.device:
                    act_buf = torch.empty(need_act, dtype=torch.float16, device=x.device)
                    _SCRATCH["act"] = act_buf
                act_sorted = act_buf[:need_act].view(acc, N)
                mw_mask = (
                    (1 if _luts_need_multi_window(w13_luts) else 0)
                    | (2 if _luts_need_multi_window(w2_luts) else 0)
                )
                if mw_mask != 0 and hasattr(lib, "p12_moe_prefill_wmma_h16_ex"):
                    lib.p12_moe_prefill_wmma_h16_ex(
                        _ptr(w13_sm), _ptr(w13_ex), rp13, _ptr(w13_ecol), _ptr(w13_ev), _ptr(w13_luts),
                        _ptr(w2_sm), _ptr(w2_ex), rp2, _ptr(w2_ecol), _ptr(w2_ev), _ptr(w2_luts),
                        _ptr(x_sorted), _ptr(act_sorted), _ptr(y_sorted),
                        _ptr(tiles_dev[0]), _ptr(tiles_dev[1]), _ptr(tiles_dev[2]),
                        num_tiles, H, N, act_type, mw_mask, stream,
                    )
                else:
                    lib.p12_moe_prefill_wmma_h16(
                        _ptr(w13_sm), _ptr(w13_ex), rp13, _ptr(w13_ecol), _ptr(w13_ev), _ptr(w13_luts),
                        _ptr(w2_sm), _ptr(w2_ex), rp2, _ptr(w2_ecol), _ptr(w2_ev), _ptr(w2_luts),
                        _ptr(x_sorted), _ptr(act_sorted), _ptr(y_sorted),
                        _ptr(tiles_dev[0]), _ptr(tiles_dev[1]), _ptr(tiles_dev[2]),
                        num_tiles, H, N, act_type, stream,
                    )
                order32 = order.to(torch.int32)
                inv_order = torch.empty(order32.numel(), dtype=torch.int32, device=x.device)
                wt_f = topk_weights if topk_weights.dtype == torch.float32 else topk_weights.to(torch.float32)
                if not wt_f.is_contiguous():
                    wt_f = wt_f.contiguous()
                out_h = torch.empty((M, H), dtype=torch.float16, device=x.device)
                lib.p12_moe_gather_reduce_h16(
                    _ptr(y_sorted), _ptr(order32), _ptr(inv_order), _ptr(wt_f), _ptr(out_h),
                    M, H, top_k, stream,
                )
                return out_h.to(x.dtype).reshape(x.shape)

        use_fast_h16 = (
            os.environ.get("YUZURI_1CAT_P12_MOE_FAST_H16", "1") != "0"
            and work_dtype == torch.float16
            and (H & 7) == 0
            and hasattr(lib, "p12_moe_unpack_list_h16")
            and hasattr(lib, "p12_moe_pad_x_h16")
            and hasattr(lib, "p12_moe_act_pad_h16")
            and hasattr(lib, "p12_moe_unpad_y_h16")
            and hasattr(lib, "p12_moe_gather_reduce_h16")
        )

        if use_fast_h16:
            starts = [0] * E
            acc = 0
            active = []
            for e in range(E):
                starts[e] = acc
                c = counts[e]
                acc += c
                if c > 0:
                    active.append((c, e))
            if not active:
                return torch.zeros(x.shape, dtype=x.dtype, device=x.device)
            active.sort(reverse=True)
            per_exp_bytes = (2 * N * H + H * N) * 2
            max_ec = max(1, min(32, E, 48_000_000 // max(1, per_exp_bytes)))
            max_pad_rows = max(1, 16_000_000 // max(1, H * 2))
            need13 = max_ec * 2 * N * H
            need2 = max_ec * H * N
            if _SCRATCH["w13"] is None or _SCRATCH["w13"].numel() < need13 or _SCRATCH["w13"].device != x.device:
                _SCRATCH["w13"] = torch.empty(need13, dtype=torch.float16, device=x.device)
            if _SCRATCH["w2"] is None or _SCRATCH["w2"].numel() < need2 or _SCRATCH["w2"].device != x.device:
                _SCRATCH["w2"] = torch.empty(need2, dtype=torch.float16, device=x.device)
            need_xy = max_pad_rows * H
            need_gu = max_pad_rows * 2 * N
            need_act = max_pad_rows * N
            for sk, sz in (("xpad", need_xy), ("ypad", need_xy), ("gu", need_gu), ("act", need_act)):
                b = _SCRATCH.get(sk)
                if b is None or b.numel() < sz or b.device != x.device:
                    _SCRATCH[sk] = torch.empty(sz, dtype=torch.float16, device=x.device)

            n_act = len(active)
            e_ids_all = torch.tensor([e for _, e in active], dtype=torch.int32, device=x.device)
            e_sts_all = torch.tensor([starts[e] for _, e in active], dtype=torch.int32, device=x.device)
            e_cnt_all = torch.tensor([c for c, _ in active], dtype=torch.int32, device=x.device)

            idx = 0
            while idx < n_act:
                max_c = active[idx][0]
                ec = min(max_ec, n_act - idx, max(1, max_pad_rows // max(1, max_c)))
                ids_s = e_ids_all[idx : idx + ec]
                sts_s = e_sts_all[idx : idx + ec]
                cnt_s = e_cnt_all[idx : idx + ec]
                b13 = _SCRATCH["w13"].view(torch.float16)[: ec * 2 * N * H].view(ec, 2 * N, H)
                b2 = _SCRATCH["w2"].view(torch.float16)[: ec * H * N].view(ec, H, N)
                lib.p12_moe_unpack_list_h16(
                    _ptr(w13_sm), _ptr(w13_ex), rp13, _ptr(w13_ecol), _ptr(w13_ev),
                    _ptr(w13_luts), _ptr(ids_s), _ptr(b13), ec, 2 * N, H, stream,
                )
                lib.p12_moe_unpack_list_h16(
                    _ptr(w2_sm), _ptr(w2_ex), rp2, _ptr(w2_ecol), _ptr(w2_ev),
                    _ptr(w2_luts), _ptr(ids_s), _ptr(b2), ec, H, N, stream,
                )
                if ec == 1:
                    st0 = starts[active[idx][1]]
                    xs = x_sorted[st0 : st0 + max_c]
                    gu = torch.mm(xs, b13[0].t())
                    act = torch.empty((max_c, N), dtype=torch.float16, device=x.device)
                    lib.p12_moe_act_pad_h16(
                        _ptr(gu), _ptr(act), _ptr(cnt_s), 1, max_c, N, act_type, stream,
                    )
                    torch.mm(act, b2[0].t(), out=y_sorted[st0 : st0 + max_c])
                else:
                    xp = _SCRATCH["xpad"].view(torch.float16)[: ec * max_c * H].view(ec, max_c, H)
                    yp = _SCRATCH["ypad"].view(torch.float16)[: ec * max_c * H].view(ec, max_c, H)
                    gu = _SCRATCH["gu"].view(torch.float16)[: ec * max_c * 2 * N].view(ec, max_c, 2 * N)
                    act = _SCRATCH["act"].view(torch.float16)[: ec * max_c * N].view(ec, max_c, N)
                    lib.p12_moe_pad_x_h16(
                        _ptr(x_sorted), _ptr(sts_s), _ptr(cnt_s), _ptr(xp), ec, max_c, H, stream,
                    )
                    torch.bmm(xp, b13.transpose(1, 2), out=gu)
                    lib.p12_moe_act_pad_h16(
                        _ptr(gu), _ptr(act), _ptr(cnt_s), ec, max_c, N, act_type, stream,
                    )
                    torch.bmm(act, b2.transpose(1, 2), out=yp)
                    lib.p12_moe_unpad_y_h16(
                        _ptr(yp), _ptr(sts_s), _ptr(cnt_s), _ptr(y_sorted), ec, max_c, H, stream,
                    )
                idx += ec

            order32 = order.to(torch.int32)
            inv_order = torch.empty(order32.numel(), dtype=torch.int32, device=x.device)
            wt_f = topk_weights if topk_weights.dtype == torch.float32 else topk_weights.to(torch.float32)
            if not wt_f.is_contiguous():
                wt_f = wt_f.contiguous()
            out_h = torch.empty((M, H), dtype=torch.float16, device=x.device)
            lib.p12_moe_gather_reduce_h16(
                _ptr(y_sorted), _ptr(order32), _ptr(inv_order), _ptr(wt_f), _ptr(out_h),
                M, H, top_k, stream,
            )
            return out_h.to(x.dtype).reshape(x.shape)

        # Fallback path (BF16 on SM80+ or legacy libs)
        y_sorted = torch.empty_like(x_sorted)
        flat_wts = topk_weights.reshape(-1).to(torch.float32)
        sorted_ids = flat_ids.index_select(0, order)
        starts_t = torch.zeros(E, dtype=torch.int64, device=x.device)
        if E > 1:
            starts_t[1:] = counts_t[:-1].cumsum(0)
        pos_in_exp = torch.arange(sorted_ids.numel(), dtype=torch.int64, device=x.device) - starts_t.index_select(0, sorted_ids)
        wt_sorted = flat_wts.index_select(0, order)
        per_exp_bytes = (2 * N * H + H * N) * 2
        chunk = max(1, min(16, E, 48_000_000 // max(1, per_exp_bytes)))
        need13 = chunk * 2 * N * H
        need2 = chunk * H * N
        if _SCRATCH["w13"] is None or _SCRATCH["w13"].numel() < need13 or _SCRATCH["w13"].device != x.device:
            _SCRATCH["w13"] = torch.empty(need13, dtype=work_dtype, device=x.device)
        if _SCRATCH["w2"] is None or _SCRATCH["w2"].numel() < need2 or _SCRATCH["w2"].device != x.device:
            _SCRATCH["w2"] = torch.empty(need2, dtype=work_dtype, device=x.device)
        use_range = use_bf16_pf or hasattr(lib, "p12_moe_unpack_range_h16")
        off = 0
        for e0 in range(0, E, chunk):
            e1 = min(E, e0 + chunk)
            chunk_counts = counts[e0:e1]
            c_tot = sum(chunk_counts)
            if c_tot == 0:
                continue
            ec = e1 - e0
            max_c = max(chunk_counts)
            buf13 = _SCRATCH["w13"].view(work_dtype)[: ec * 2 * N * H].view(ec, 2 * N, H)
            buf2 = _SCRATCH["w2"].view(work_dtype)[: ec * H * N].view(ec, H, N)
            if use_bf16_pf:
                lib.p12_moe_unpack_range_bf16(
                    _ptr(w13_sm), _ptr(w13_ex), rp13, _ptr(w13_ecol), _ptr(w13_ev), _ptr(w13_luts),
                    _ptr(buf13), e0, ec, 2 * N, H, stream,
                )
                lib.p12_moe_unpack_range_bf16(
                    _ptr(w2_sm), _ptr(w2_ex), rp2, _ptr(w2_ecol), _ptr(w2_ev), _ptr(w2_luts),
                    _ptr(buf2), e0, ec, H, N, stream,
                )
            elif use_range:
                lib.p12_moe_unpack_range_h16(
                    _ptr(w13_sm), _ptr(w13_ex), rp13, _ptr(w13_ecol), _ptr(w13_ev), _ptr(w13_luts),
                    _ptr(buf13), e0, ec, 2 * N, H, stream,
                )
                lib.p12_moe_unpack_range_h16(
                    _ptr(w2_sm), _ptr(w2_ex), rp2, _ptr(w2_ecol), _ptr(w2_ev), _ptr(w2_luts),
                    _ptr(buf2), e0, ec, H, N, stream,
                )
            else:
                for idx_in_chunk in range(ec):
                    e = e0 + idx_in_chunk
                    lib.p12_moe_unpack_expert_h16(
                        _ptr(w13_sm), _ptr(w13_ex), rp13, _ptr(w13_ecol), _ptr(w13_ev), _ptr(w13_luts),
                        _ptr(buf13[idx_in_chunk]), e, 2 * N, H, stream,
                    )
                    lib.p12_moe_unpack_expert_h16(
                        _ptr(w2_sm), _ptr(w2_ex), rp2, _ptr(w2_ecol), _ptr(w2_ev), _ptr(w2_luts),
                        _ptr(buf2[idx_in_chunk]), e, H, N, stream,
                    )
            off_end = off + c_tot
            local_e = sorted_ids[off:off_end] - e0
            local_p = pos_in_exp[off:off_end]
            x_pad = torch.zeros((ec, max_c, H), dtype=work_dtype, device=x.device)
            x_pad[local_e, local_p] = x_sorted[off:off_end]
            gu = torch.bmm(x_pad, buf13.transpose(1, 2))
            g, u = gu.chunk(2, dim=-1)
            if act_type == 0:
                act = (torch.nn.functional.gelu(g.float(), approximate="tanh") * u.float()).to(work_dtype)
            else:
                act = (torch.nn.functional.silu(g) * u) if work_dtype == torch.float16 else (torch.nn.functional.silu(g.float()) * u.float()).to(work_dtype)
            y_pad = torch.bmm(act, buf2.transpose(1, 2))
            y_sorted[off:off_end] = y_pad[local_e, local_p]
            off = off_end
        y_sorted.mul_(wt_sorted.to(y_sorted.dtype).unsqueeze(-1))
        out_f = torch.zeros(M, H, dtype=y_sorted.dtype, device=x.device)
        out_f.index_add_(0, tok_sorted, y_sorted)
        return out_f.to(x.dtype).reshape(x.shape)

    @p12_moe.register_fake
    def _p12_moe_fake(
        x, topk_ids, topk_weights,
        w13_sm, w13_ex, w13_rowptr, w13_ecol, w13_ev, w13_luts,
        w2_sm, w2_ex, w2_rowptr, w2_ecol, w2_ev, w2_luts,
        E, H, N, act_type,
    ):
        return x.new_empty(x.shape)

    _OP_REGISTERED = True


def _pack_one_tensor(layer, prefix: str, param, dev) -> None:
    import torch
    from yuzuri_1cat import _p12_cache

    keys = ("sm", "ex", "rowptr", "ecol", "ev", "exp_luts")
    st_info = getattr(layer, "_p12_moe_state", {})
    layer_idx = getattr(layer, "_p12_moe_layer_idx", _TOT["layers"])
    rank_idx = dev.index if getattr(dev, "index", None) is not None else 0
    if param.ndim == 3 and param.numel() > 0:
        shp = tuple(param.shape)
    else:
        E_, H_, N_ = int(st_info["E"]), int(st_info["H"]), int(st_info["N"])
        shp = (E_, 2 * N_, H_) if prefix == "w13" else (E_, H_, N_)
    ckey = f"moe_r{rank_idx}_L{layer_idx}_{prefix}_{shp[0]}x{shp[1]}x{shp[2]}"
    cache_hit = False
    loaded = _p12_cache.load_tensors_to_device(ckey, dev) if _p12_cache.has_cache(ckey) else None
    if loaded is not None:
        tmap, meta = loaded
        p = {k: tmap[k] for k in keys}
        p["n_esc"] = int(meta.get("n_esc", 0))
        cache_hit = True
    else:
        p = pack_moe_gpu(param.data, dev)
        if _p12_cache.cache_dir() is not None:
            _p12_cache.save_tensors(ckey, {k: p[k] for k in keys}, {"n_esc": int(p["n_esc"])})
    for k in keys:
        layer.register_buffer(f"p12_{prefix}_{k}", p[k], persistent=False)
    bf16_b = param.numel() * 2
    packed_b = sum(t.numel() * t.element_size() for k, t in p.items() if k != "n_esc")
    _TOT["bf16"] += bf16_b
    _TOT["packed"] += packed_b
    _TOT["esc"] += p["n_esc"]
    param.data = torch.empty(0, dtype=torch.float16, device=dev)
    if not cache_hit:
        torch.cuda.empty_cache()


def _dispatch_shared_experts(shared_experts, se_in, out, order_enum=None):
    """Run shared experts across vLLM generations (vLLM 0.34+ nn.Module, 1Cat 1.5.x .apply, or plain callable)."""
    if shared_experts is None:
        return out
    try:
        import torch as _torch
        is_module = isinstance(shared_experts, _torch.nn.Module)
    except Exception:
        is_module = False

    if hasattr(shared_experts, "_determine_shared_experts_order"):
        if order_enum is None:
            from vllm.model_executor.layers.fused_moe.runner.shared_experts import (
                SharedExpertsOrder,
            )
            order_enum = SharedExpertsOrder.MK_INTERNAL_OVERLAPPED
        if is_module:
            shared_experts(se_in, order_enum)
        else:
            shared_experts.apply(se_in, order_enum)
        return out
    if not is_module and hasattr(shared_experts, "apply"):
        if order_enum is None:
            from vllm.model_executor.layers.fused_moe.runner.shared_experts import (
                SharedExpertsOrder,
            )
            order_enum = SharedExpertsOrder.MK_INTERNAL_OVERLAPPED
        shared_experts.apply(se_in, order_enum)
        return out
    if callable(shared_experts):
        return out + shared_experts(se_in)
    return out


def _hook(m) -> None:
    cls = getattr(m, "UnquantizedFusedMoEMethod", None)
    if cls is None:
        raise _seam.SeamError("yuzuri-1cat: unquantized_fused_moe_method has no UnquantizedFusedMoEMethod")
    if not _enabled():
        _seam.check(cls, "create_weights", ["self", "layer", "..."])
        _seam.check(cls, "process_weights_after_loading", ["self", "layer"])
        _seam.check(cls, "forward_cuda", ["self", "layer", "x", "..."])
        return

    import torch

    _ensure_custom_op()

    def _make_create(orig):
        def create_weights(
            self,
            layer,
            num_experts,
            hidden_size,
            intermediate_size_per_partition,
            params_dtype,
            **extra_weight_attrs,
        ):
            act = getattr(layer, "activation", None)
            if act is None:
                act = getattr(self.moe, "activation", None)
            act_type = _activation_to_type(act)
            if (
                act_type is None
                or not self.moe.is_act_and_mul
                or self.moe.has_bias
                or (hidden_size & 15) != 0
                or (intermediate_size_per_partition & 15) != 0
                or params_dtype not in (torch.float16, torch.bfloat16)
            ):
                return orig(
                    self,
                    layer,
                    num_experts,
                    hidden_size,
                    intermediate_size_per_partition,
                    params_dtype,
                    **extra_weight_attrs,
                )
            dev = torch.empty(0).device
            dev = dev if dev.type == "cuda" else torch.device("cuda")
            orig_wl = extra_weight_attrs.pop("weight_loader")
            st = dict(
                dev=dev,
                E=num_experts,
                H=hidden_size,
                N=intermediate_size_per_partition,
                act_type=act_type,
                params_dtype=params_dtype,
                non_bf16=False,
                w13_done=False,
                w2_done=False,
                w13_seen=set(),
                w2_seen=set(),
            )

            def _make_wl(prefix, shape, expected_2d):
                def wl(param, loaded_weight, weight_name, shard_id, expert_id, *a, **k):
                    if loaded_weight.dtype != torch.bfloat16:
                        st["non_bf16"] = True
                    if param.numel() == 0:
                        alloc_dtype = st["params_dtype"] if st["non_bf16"] else torch.bfloat16
                        param.data = torch.empty(shape, dtype=alloc_dtype, device="cpu")
                    res = orig_wl(param, loaded_weight, weight_name, shard_id, expert_id, *a, **k)
                    if st["non_bf16"]:
                        return res
                    if loaded_weight.ndim >= 3 and loaded_weight.shape[0] == num_experts:
                        _pack_one_tensor(layer, prefix, param, dev)
                        st[f"{prefix}_done"] = True
                    else:
                        seen = st[f"{prefix}_seen"]
                        seen.add((int(expert_id), str(shard_id)))
                        if len(seen) >= expected_2d:
                            _pack_one_tensor(layer, prefix, param, dev)
                            st[f"{prefix}_done"] = True
                            seen.clear()
                    return res

                return wl

            w13_weight = torch.nn.Parameter(
                torch.empty(0, dtype=torch.bfloat16, device="cpu"),
                requires_grad=False,
            )
            layer.register_parameter("w13_weight", w13_weight)
            w13_wl = _make_wl(
                "w13", (num_experts, 2 * intermediate_size_per_partition, hidden_size), 2 * num_experts
            )
            w13_weight._p12_wl = w13_wl
            w13_attrs = dict(extra_weight_attrs)
            w13_attrs["weight_loader"] = w13_wl
            m.set_weight_attrs(w13_weight, w13_attrs)

            w2_weight = torch.nn.Parameter(
                torch.empty(0, dtype=torch.bfloat16, device="cpu"),
                requires_grad=False,
            )
            layer.register_parameter("w2_weight", w2_weight)
            w2_wl = _make_wl(
                "w2", (num_experts, hidden_size, intermediate_size_per_partition), num_experts
            )
            w2_weight._p12_wl = w2_wl
            w2_attrs = dict(extra_weight_attrs)
            w2_attrs["weight_loader"] = w2_wl
            m.set_weight_attrs(w2_weight, w2_attrs)

            if not getattr(layer, "_p12_layer_wl_wrapped", False) and hasattr(layer, "weight_loader"):
                orig_layer_wl = layer.weight_loader
                def _layer_wl(param, loaded_weight, weight_name, shard_id, expert_id, *a, **k):
                    wl = getattr(param, "_p12_wl", None)
                    if wl is not None:
                        return wl(param, loaded_weight, weight_name, shard_id, expert_id, *a, **k)
                    return orig_layer_wl(param, loaded_weight, weight_name, shard_id, expert_id, *a, **k)
                layer.weight_loader = _layer_wl
                layer._p12_layer_wl_wrapped = True
            layer._p12_moe_layer_idx = _TOT.get("created", 0)
            _TOT["created"] = layer._p12_moe_layer_idx + 1
            layer._p12_moe_state = st

        return create_weights

    def _make_after(orig):
        def process_weights_after_loading(self, layer):
            st = getattr(layer, "_p12_moe_state", None)
            if st is None:
                return orig(self, layer)
            dev = st["dev"]
            if st["non_bf16"]:
                if layer.w13_weight.numel() > 0:
                    layer.w13_weight.data = layer.w13_weight.data.to(device=dev, dtype=st["params_dtype"])
                if layer.w2_weight.numel() > 0:
                    layer.w2_weight.data = layer.w2_weight.data.to(device=dev, dtype=st["params_dtype"])
                return orig(self, layer)
            from yuzuri_1cat import _p12_cache
            has_cdir = _p12_cache.cache_dir() is not None
            if not st["w13_done"] and (layer.w13_weight.numel() > 0 or has_cdir):
                _pack_one_tensor(layer, "w13", layer.w13_weight, dev)
                st["w13_done"] = True
            if not st["w2_done"] and (layer.w2_weight.numel() > 0 or has_cdir):
                _pack_one_tensor(layer, "w2", layer.w2_weight, dev)
                st["w2_done"] = True
            layer._p12_moe_E = st["E"]
            layer._p12_moe_H = st["H"]
            layer._p12_moe_N = st["N"]
            layer._p12_moe_act_type = st["act_type"]
            _TOT["layers"] += 1
            torch.cuda.empty_cache()

        return process_weights_after_loading

    def _run_p12(layer, x, topk_weights, topk_ids, shared_experts, shared_experts_input):
        act_type = layer._p12_moe_act_type
        out = torch.ops.p12.moe(
            x,
            topk_ids,
            topk_weights,
            layer.p12_w13_sm,
            layer.p12_w13_ex,
            layer.p12_w13_rowptr,
            layer.p12_w13_ecol,
            layer.p12_w13_ev,
            layer.p12_w13_exp_luts,
            layer.p12_w2_sm,
            layer.p12_w2_ex,
            layer.p12_w2_rowptr,
            layer.p12_w2_ecol,
            layer.p12_w2_ev,
            layer.p12_w2_exp_luts,
            layer._p12_moe_E,
            layer._p12_moe_H,
            layer._p12_moe_N,
            act_type,
        )
        if shared_experts is not None:
            se_in = shared_experts_input if shared_experts_input is not None else x
            out = _dispatch_shared_experts(shared_experts, se_in, out)
        return out

    def _make_fwd(orig):
        def forward(self, layer, x, topk_weights, topk_ids, shared_experts, shared_experts_input):
            if hasattr(layer, "_p12_moe_E"):
                return _run_p12(layer, x, topk_weights, topk_ids, shared_experts, shared_experts_input)
            return orig(self, layer, x, topk_weights, topk_ids, shared_experts, shared_experts_input)

        return forward

    if getattr(cls, "_yuzuri_p12_moe_hooked", False):
        return
    cls._yuzuri_p12_moe_hooked = True
    _seam.wrap(cls, "create_weights", ["self", "layer", "..."], _make_create)
    _seam.wrap(cls, "process_weights_after_loading", ["self", "layer"], _make_after)
    _seam.wrap(cls, "forward_cuda", ["self", "layer", "x", "..."], _make_fwd)
    _seam.wrap(cls, "forward_native", ["self", "layer", "x", "..."], _make_fwd)


_finder.after_import(
    "vllm.model_executor.layers.fused_moe.unquantized_fused_moe_method",
    _hook,
    hook_name=HOOK,
)
_finder.after_import(
    "vllm.model_executor.layers.fused_moe.layer",
    _hook,
    hook_name=HOOK,
)
