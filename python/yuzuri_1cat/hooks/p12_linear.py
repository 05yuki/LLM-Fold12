"""12-bit exact BF16 linear weights on SM70 with GPU packing and vectorized kernels.

- Seam verification on UnquantizedLinearMethod.{create_weights, process_weights_after_loading, apply}.
- GPU-accelerated bit-exact p12 packing (-0.0 normalized to +0.0).
- Decode (M <= 12): bit-exact BF16 -> FP32 reconstruction in registers + FP32 accumulation.
- Prefill (M > 12): unpacks to reusable FP16 scratch buffer for cuBLAS Tensor Core GEMM.

Opt-in via YUZURI_1CAT_P12_LINEAR=1 (or legacy P12_LINEAR=1).
"""
import ctypes
import os

from yuzuri_1cat import _features, _finder, _libs, _seam

HOOK = "p12_linear"
_features.register(
    HOOK,
    optional=_features.OPT,
    group="sm70_bf16",
    what="12-bit exact BF16 linear weights with GPU packing and SM70 GEMV/unpack kernels",
)

_LIB = None
_SCRATCH = {"buf": None, "need": 0}
_TOT = {"n": 0, "packed": 0, "fp16": 0, "esc": 0}
_OP_REGISTERED = False


def _enabled() -> bool:
    return (
        os.environ.get("YUZURI_1CAT_P12_LINEAR", "0") == "1"
        or os.environ.get("P12_LINEAR", "0") == "1"
    )


def _find_lib_path() -> str:
    path = _libs.find_lib("libp12_v2.so", ("YUZURI_1CAT_P12_LIB", "P12_LIB"))
    if path is not None:
        return path
    raise FileNotFoundError("yuzuri-1cat: libp12_v2.so not found (run ./setup.sh or set YUZURI_1CAT_P12_LIB)")


def _lib():
    global _LIB
    if _LIB is None:
        _LIB = ctypes.CDLL(_find_lib_path())
        _LIB.gemv_p12.restype = None
        _LIB.gemv_p12.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
            ctypes.c_int64, ctypes.c_int64, ctypes.c_int, ctypes.c_void_p,
        ]
        _LIB.unpack_h16.restype = None
        _LIB.unpack_h16.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int64, ctypes.c_int64, ctypes.c_void_p,
        ]
        if hasattr(_LIB, "unpack_h16_scaled"):
            _LIB.unpack_h16_scaled.restype = None
            _LIB.unpack_h16_scaled.argtypes = [
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int64, ctypes.c_int64,
                ctypes.c_float, ctypes.c_void_p,
            ]
        if hasattr(_LIB, "esc_oob_rows_h16"):
            _LIB.esc_oob_rows_h16.restype = None
            _LIB.esc_oob_rows_h16.argtypes = [
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_int, ctypes.c_int, ctypes.c_int,
                ctypes.c_float, ctypes.c_int, ctypes.c_void_p,
            ]
        if hasattr(_LIB, "gemv_p12_h16"):
            _LIB.gemv_p12_h16.restype = None
            _LIB.gemv_p12_h16.argtypes = [
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                ctypes.c_int64, ctypes.c_int64, ctypes.c_void_p,
            ]
        if hasattr(_LIB, "gemv_p12_h16_act"):
            _LIB.gemv_p12_h16_act.restype = None
            _LIB.gemv_p12_h16_act.argtypes = [
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
                ctypes.c_int64, ctypes.c_int64, ctypes.c_int, ctypes.c_void_p,
            ]
        if hasattr(_LIB, "unpack_bf16_u16"):
            _LIB.unpack_bf16_u16.restype = None
            _LIB.unpack_bf16_u16.argtypes = [
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int64, ctypes.c_int64, ctypes.c_void_p,
            ]
        if hasattr(_LIB, "gemv_p12_bf16"):
            _LIB.gemv_p12_bf16.restype = None
            _LIB.gemv_p12_bf16.argtypes = [
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                ctypes.c_int64, ctypes.c_int64, ctypes.c_void_p,
            ]
        if hasattr(_LIB, "gemv_p12_bf16_act_m"):
            _LIB.gemv_p12_bf16_act_m.restype = None
            _LIB.gemv_p12_bf16_act_m.argtypes = [
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                ctypes.c_int64, ctypes.c_int64, ctypes.c_int, ctypes.c_void_p,
            ]
        if hasattr(_LIB, "gemma4_post_add_pre_norm_h16"):
            _LIB.gemma4_post_add_pre_norm_h16.restype = None
            _LIB.gemma4_post_add_pre_norm_h16.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_int,
                ctypes.c_float,
                ctypes.c_void_p,
            ]
        if hasattr(_LIB, "gemma4_post_add_scale_h16"):
            _LIB.gemma4_post_add_scale_h16.restype = None
            _LIB.gemma4_post_add_scale_h16.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_int,
                ctypes.c_float,
                ctypes.c_void_p,
            ]
        if hasattr(_LIB, "gemma4_qkv_norm_rope_h16"):
            _LIB.gemma4_qkv_norm_rope_h16.restype = None
            _LIB.gemma4_qkv_norm_rope_h16.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_float,
                ctypes.c_void_p,
            ]
        if hasattr(_LIB, "gemv_f16_vec8"):
            _LIB.gemv_f16_vec8.restype = None
            _LIB.gemv_f16_vec8.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_void_p,
            ]
        if hasattr(_LIB, "gemv_f16_vec8_m"):
            _LIB.gemv_f16_vec8_m.restype = None
            _LIB.gemv_f16_vec8_m.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_void_p,
            ]
        if hasattr(_LIB, "gemv_p12_h16_act_m"):
            _LIB.gemv_p12_h16_act_m.restype = None
            _LIB.gemv_p12_h16_act_m.argtypes = [
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                ctypes.c_int64, ctypes.c_int64, ctypes.c_int, ctypes.c_void_p,
            ]
        if hasattr(_LIB, "gemma4_post_add_pre_norm_h16_m"):
            _LIB.gemma4_post_add_pre_norm_h16_m.restype = None
            _LIB.gemma4_post_add_pre_norm_h16_m.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_float,
                ctypes.c_void_p,
            ]
        if hasattr(_LIB, "gemma4_post_add_scale_h16_m"):
            _LIB.gemma4_post_add_scale_h16_m.restype = None
            _LIB.gemma4_post_add_scale_h16_m.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_float,
                ctypes.c_void_p,
            ]
        if hasattr(_LIB, "p12_l2_persist_max_bytes"):
            _LIB.p12_l2_persist_max_bytes.restype = ctypes.c_size_t
            _LIB.p12_l2_persist_max_bytes.argtypes = [ctypes.c_int]
        if hasattr(_LIB, "p12_l2_persist_pin"):
            _LIB.p12_l2_persist_pin.restype = ctypes.c_int
            _LIB.p12_l2_persist_pin.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_float, ctypes.c_void_p]
        if hasattr(_LIB, "p12_l2_persist_reset"):
            _LIB.p12_l2_persist_reset.restype = None
            _LIB.p12_l2_persist_reset.argtypes = [ctypes.c_void_p]
        if hasattr(_LIB, "gemma4_qkv_norm_rope_h16_m"):
            _LIB.gemma4_qkv_norm_rope_h16_m.restype = None
            _LIB.gemma4_qkv_norm_rope_h16_m.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_float,
                ctypes.c_void_p,
            ]
    return _LIB


def _ptr(t):
    return ctypes.c_void_p(t.data_ptr())


_ZERO_H16_CACHE: dict = {}
_SMALL_FP32_STATS = {"n": 0, "bytes": 0, "max_sub": 0.0}


def _get_zero_h16(device):
    import torch
    z = _ZERO_H16_CACHE.get(device)
    if z is None:
        z = torch.zeros(1, dtype=torch.float16, device=device)
        _ZERO_H16_CACHE[device] = z
    return z


def _ensure_fp32_fp16_reduction() -> None:
    """Disable cuBLAS FP16 reduced-precision split-K reduction so exponent-shifted GEMMs never overflow."""
    import torch
    if getattr(torch.backends.cuda.matmul, "allow_fp16_reduced_precision_reduction", None) is not False:
        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False


from functools import lru_cache


def _opt_shift_for_range(e_min: int, e_max: int) -> int:
    if e_min >= 110 and e_max <= 142:
        return 0
    s_lo = max(-126, 110 - e_min)
    s_hi = min(126, 142 - e_max)
    s = 141 - e_max
    if s < s_lo:
        s = s_lo
    elif s > s_hi:
        s = s_hi
    return s


def _shift_lut_i64_pair(lut_lo: int, lut_hi: int, shift: int) -> tuple[int, int]:
    """Add signed shift to every non-zero exponent byte in a packed (lut_lo, lut_hi) pair."""
    if shift == 0:
        return lut_lo, lut_hi
    u_lo = lut_lo & 0xFFFFFFFFFFFFFFFF
    u_hi = lut_hi & 0xFFFFFFFFFFFFFFFF
    out_lo = 0
    out_hi = 0
    for i in range(8):
        b0 = (u_lo >> (i * 8)) & 0xFF
        if b0 > 0:
            b0 = max(1, min(254, b0 + shift))
        out_lo |= b0 << (i * 8)
        b1 = (u_hi >> (i * 8)) & 0xFF
        if b1 > 0:
            b1 = max(1, min(254, b1 + shift))
        out_hi |= b1 << (i * 8)
    if out_lo >= (1 << 63):
        out_lo -= (1 << 64)
    if out_hi >= (1 << 63):
        out_hi -= (1 << 64)
    return out_lo, out_hi


@lru_cache(maxsize=512)
def _lut_h16_windows(lut_lo: int, lut_hi: int) -> tuple[tuple[int, int, int], ...]:
    """Split Top-15 LUT into disjoint <=30-wide exponent windows for bit-exact FP16 unpack.

    Returns tuple of (shifted_lo, shifted_hi, shift). Standard LLM weights have
    span <= 29 so len == 1 (zero-overhead single pass). Rare bimodal weights with
    span > 29 split into 2+ windows where out-of-window LUT entries are masked to 0
    (decoding to +-0.0 in FP16 with zero extra kernel instructions).
    """
    u_lo = lut_lo & 0xFFFFFFFFFFFFFFFF
    u_hi = lut_hi & 0xFFFFFFFFFFFFFFFF
    exps = [(u_lo >> (i * 8)) & 0xFF for i in range(8)] + [
        (u_hi >> (i * 8)) & 0xFF for i in range(7)
    ] + [0]
    nz = sorted({e for e in exps[:15] if e > 0})
    if not nz:
        return ((lut_lo, lut_hi, 0),)
    if nz[-1] - nz[0] <= 32:
        s = _opt_shift_for_range(nz[0], nz[-1])
        lo_s, hi_s = _shift_lut_i64_pair(lut_lo, lut_hi, s)
        return ((lo_s, hi_s, s),)
    windows = []
    idx = 0
    n = len(nz)
    while idx < n:
        w_min = nz[idx]
        w_max = w_min
        while idx + 1 < n and nz[idx + 1] - w_min <= 32:
            idx += 1
            w_max = nz[idx]
        idx += 1
        # In multi-window mode, center w_max near 127 (1.0) so each window's FP16 mm
        # neither overflows nor underflows before FP32 unscaling and accumulation.
        s_lo = max(-126, 110 - w_min)
        s_hi = min(126, 142 - w_max)
        s = max(s_lo, min(s_hi, 127 - w_max))
        out_lo = 0
        out_hi = 0
        for i in range(8):
            b0 = exps[i]
            if w_min <= b0 <= w_max:
                out_lo |= (b0 + s) << (i * 8)
            b1 = exps[8 + i]
            if i < 7 and w_min <= b1 <= w_max:
                out_hi |= (b1 + s) << (i * 8)
        if out_lo >= (1 << 63):
            out_lo -= (1 << 64)
        if out_hi >= (1 << 63):
            out_hi -= (1 << 64)
        windows.append((out_lo, out_hi, s, w_max))
    # Put the main normal-magnitude window first (smallest |shift|, then highest w_max)
    # so CSR escapes use its small esc_scale instead of a tiny subnormal outlier shift.
    windows.sort(key=lambda w: (abs(w[2]), -w[3]))
    return tuple((lo_w, hi_w, sh_w) for lo_w, hi_w, sh_w, _ in windows)


def _compute_prefill_exp_shift(exp_lut_list: list[int], ev=None) -> int:
    """Compute signed power-of-2 shift for window 0 of Top-15 LUT (bit-exact FP16 unpack)."""
    lo, hi = lut_to_i64_pair(exp_lut_list)
    return _lut_h16_windows(lo, hi)[0][2]


_OOB_ROWS_CACHE: dict[tuple[int, int, int], object] = {}


def _find_oob_escape_rows(rowptr, ev, prefill_shift: int, dev):
    """Return sorted unique int32 row indices whose CSR escapes fall outside FP16 normal after shift."""
    import torch
    if ev is None or ev.numel() == 0:
        return torch.empty(0, dtype=torch.int32, device=dev)
    esc_scale = float(2.0 ** prefill_shift)
    vs = ev * esc_scale
    vu = vs.view(torch.int32)
    nz = (vu & 0x7FFFFFFF) != 0
    ve = (vu >> 23) & 0xFF
    oob = nz & ((ve < 110) | (ve > 142))
    if not bool(oob.any().item()):
        res = torch.empty(0, dtype=torch.int32, device=dev)
    else:
        oob_idx = oob.nonzero(as_tuple=False).squeeze(-1)
        rows = torch.searchsorted(rowptr[1:], oob_idx.to(rowptr.dtype), right=True).to(torch.int32)
        res = torch.unique(rows, sorted=True)
    if len(_OOB_ROWS_CACHE) > 2048:
        _OOB_ROWS_CACHE.clear()
    _OOB_ROWS_CACHE[(int(ev.data_ptr()), int(ev.numel()), int(prefill_shift))] = res
    return res


def _resolve_oob_rows(rowptr, ev, eff_shift: int, oob_rows):
    if oob_rows is not None:
        return oob_rows
    if ev is None or ev.numel() == 0:
        return None
    key = (int(ev.data_ptr()), int(ev.numel()), int(eff_shift))
    cached = _OOB_ROWS_CACHE.get(key)
    if cached is not None:
        return cached
    return _find_oob_escape_rows(rowptr, ev, eff_shift, ev.device)


def _bf16_fp16_oob_frac(w_bf16) -> float:
    """Fraction of elements in a BF16 tensor that hit FP16 subnormal/overflow (<6.1e-5 or >65504)."""
    import torch
    if w_bf16.dtype != torch.bfloat16 or w_bf16.numel() == 0:
        return 0.0
    u = w_bf16.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    nz = (u & 0x7FFF) != 0
    e = (u >> 7) & 0xFF
    oob = nz & ((e < 113) | (e >= 143))
    return float(oob.sum().item()) / float(w_bf16.numel())


def _should_promote_small_fp32(w_bf16, min_oob_frac: float = 0.01) -> tuple[bool, float]:
    frac = _bf16_fp16_oob_frac(w_bf16)
    return (frac >= min_oob_frac), frac


def lut_to_i64_pair(exp_lut) -> tuple[int, int]:
    """Pack a 16-byte uint8 exponent LUT into two signed int64 scalars (lo, hi)."""
    b = bytes(int(x) & 0xFF for x in exp_lut[:16])
    return (
        int.from_bytes(b[:8], "little", signed=True),
        int.from_bytes(b[8:16], "little", signed=True),
    )


def pack_gpu(w_cpu, dev, chunk_rows: int = 16384):
    """Bit-exact GPU p12 packing using a Top-15 Exponent LUT (code 15 = 0.0 / escape).

    For large matrices (e.g. lm_head [62080, 2048]), processes in row chunks to bound
    temporary GPU workspace (~250 MiB peak instead of ~1.5 GiB) while producing
    bit-identical sm/ex/CSR/LUT output.
    """
    import torch

    if w_cpu.dtype != torch.bfloat16:
        raise TypeError(f"p12 pack_gpu requires torch.bfloat16 weights, got {w_cpu.dtype}")
    R, C = int(w_cpu.shape[0]), int(w_cpu.shape[1])
    if R <= chunk_rows:
        w = w_cpu.to(dev)
        u = w.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
        e = (u >> 7) & 0xFF
        nz_val = (u != 0) & (u != 0x8000)
        h = torch.bincount(e[nz_val], minlength=256)
        h[0] = 0
        h[255] = 0
        top15 = torch.topk(h, 15).indices.sort().values
        valid_m = h[top15] > 0
        top15_nz = torch.where(valid_m, top15, torch.zeros_like(top15))
        exp_lut = torch.zeros(16, dtype=torch.uint8, device=dev)
        exp_lut[:15] = top15_nz.to(torch.uint8)
        inv = torch.full((256,), 15, dtype=torch.uint8, device=dev)
        inv[top15[valid_m]] = torch.arange(15, dtype=torch.uint8, device=dev)[valid_m]
        code_u8 = torch.where(nz_val, inv[e], torch.full((R, C), 15, dtype=torch.uint8, device=dev))
        esc = (code_u8 == 15) & nz_val
        sm = (((u >> 8) & 0x80) | (u & 0x7F)).to(torch.uint8)
        sm = torch.where(code_u8 == 15, torch.zeros_like(sm), sm)
        ex = (code_u8[:, 0::2] | (code_u8[:, 1::2] << 4)).contiguous()
        idx = esc.nonzero(as_tuple=False)
        rows, cols = idx[:, 0], idx[:, 1]
        rowptr = torch.zeros(R + 1, dtype=torch.int32, device=dev)
        if rows.numel() > 0:
            rowptr[1:] = torch.bincount(rows, minlength=R).cumsum(0).to(torch.int32)
        ebits = u[rows, cols].to(torch.int16)
        ev = ebits.view(torch.bfloat16).float()
        n_esc = int(esc.sum().item())
        exp_lut_list = exp_lut.cpu().tolist()
        lut_lo, lut_hi = lut_to_i64_pair(exp_lut_list)
        prefill_shift = _compute_prefill_exp_shift(exp_lut_list, ev)
        oob_rows = _find_oob_escape_rows(rowptr, ev, prefill_shift, dev)
        del w, u, e, nz_val, h, top15, inv, code_u8, esc, idx, rows, ebits
        return dict(
            sm=sm,
            ex=ex,
            rowptr=rowptr,
            ecol=cols.to(torch.int32),
            ev=ev,
            oob_rows=oob_rows,
            exp_lut=exp_lut,
            lut_lo=lut_lo,
            lut_hi=lut_hi,
            prefill_shift=prefill_shift,
            shape=(R, C),
            n_esc=n_esc,
        )

    # Pass 1: exact global exponent histogram over row chunks
    h = torch.zeros(256, dtype=torch.int64, device=dev)
    for r0 in range(0, R, chunk_rows):
        r1 = min(R, r0 + chunk_rows)
        wc = w_cpu[r0:r1].to(dev)
        u = wc.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
        e = (u >> 7) & 0xFF
        nz_val = (u != 0) & (u != 0x8000)
        h += torch.bincount(e[nz_val], minlength=256)
        del wc, u, e, nz_val
    h[0] = 0
    h[255] = 0
    top15 = torch.topk(h, 15).indices.sort().values
    valid_m = h[top15] > 0
    top15_nz = torch.where(valid_m, top15, torch.zeros_like(top15))
    exp_lut = torch.zeros(16, dtype=torch.uint8, device=dev)
    exp_lut[:15] = top15_nz.to(torch.uint8)
    inv = torch.full((256,), 15, dtype=torch.uint8, device=dev)
    inv[top15[valid_m]] = torch.arange(15, dtype=torch.uint8, device=dev)[valid_m]
    exp_lut_list = exp_lut.cpu().tolist()
    lut_lo, lut_hi = lut_to_i64_pair(exp_lut_list)

    # Pass 2: pack sm/ex directly into final GPU tensors + collect CSR escapes per chunk
    sm = torch.empty((R, C), dtype=torch.uint8, device=dev)
    ex = torch.empty((R, C // 2), dtype=torch.uint8, device=dev)
    row_counts = torch.zeros(R, dtype=torch.int32, device=dev)
    ecol_parts = []
    ev_parts = []
    n_esc = 0
    for r0 in range(0, R, chunk_rows):
        r1 = min(R, r0 + chunk_rows)
        nr = r1 - r0
        wc = w_cpu[r0:r1].to(dev)
        u = wc.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
        e = (u >> 7) & 0xFF
        nz_val = (u != 0) & (u != 0x8000)
        code_u8 = torch.where(nz_val, inv[e], torch.full((nr, C), 15, dtype=torch.uint8, device=dev))
        esc = (code_u8 == 15) & nz_val
        sm_c = (((u >> 8) & 0x80) | (u & 0x7F)).to(torch.uint8)
        sm[r0:r1] = torch.where(code_u8 == 15, torch.zeros_like(sm_c), sm_c)
        ex[r0:r1] = code_u8[:, 0::2] | (code_u8[:, 1::2] << 4)
        idx = esc.nonzero(as_tuple=False)
        if idx.numel() > 0:
            rows_c, cols_c = idx[:, 0], idx[:, 1]
            row_counts[r0:r1] = torch.bincount(rows_c, minlength=nr).to(torch.int32)
            ebits = u[rows_c, cols_c].to(torch.int16)
            ecol_parts.append(cols_c.to(torch.int32))
            ev_parts.append(ebits.view(torch.bfloat16).float())
            n_esc += int(rows_c.numel())
            del rows_c, cols_c, ebits
        del wc, u, e, nz_val, code_u8, esc, sm_c, idx
    rowptr = torch.zeros(R + 1, dtype=torch.int32, device=dev)
    rowptr[1:] = row_counts.cumsum(0).to(torch.int32)
    ecol = torch.cat(ecol_parts, dim=0) if ecol_parts else torch.empty(0, dtype=torch.int32, device=dev)
    ev = torch.cat(ev_parts, dim=0) if ev_parts else torch.empty(0, dtype=torch.float32, device=dev)
    prefill_shift = _compute_prefill_exp_shift(exp_lut_list, ev)
    oob_rows = _find_oob_escape_rows(rowptr, ev, prefill_shift, dev)
    del h, top15, inv, row_counts, ecol_parts, ev_parts
    return dict(
        sm=sm,
        ex=ex,
        rowptr=rowptr,
        ecol=ecol,
        ev=ev,
        oob_rows=oob_rows,
        exp_lut=exp_lut,
        lut_lo=lut_lo,
        lut_hi=lut_hi,
        prefill_shift=prefill_shift,
        shape=(R, C),
        n_esc=n_esc,
    )


def _ensure_custom_op():
    global _OP_REGISTERED
    if _OP_REGISTERED:
        return
    import torch

    try:
        import vllm.logger as _vl
        _cls = getattr(_vl, "_VllmLogger", None)
        if _cls is not None:
            for _m in ("info_once", "warning_once", "debug_once"):
                _fn = getattr(_cls, _m, None)
                if _fn is not None:
                    torch._dynamo.config.ignore_logger_methods.add(_fn)
    except Exception:
        pass

    gemv_max = int(os.environ.get("P12_GEMV_MAX", "12"))

    @torch.library.custom_op("p12::linear", mutates_args=())
    def p12_linear(
        x: torch.Tensor,
        sm: torch.Tensor,
        ex: torch.Tensor,
        rowptr: torch.Tensor,
        ecol: torch.Tensor,
        ev: torch.Tensor,
        rows: int,
        lut_lo: int,
        lut_hi: int,
        prefill_shift: int = 0,
        oob_rows: torch.Tensor | None = None,
    ) -> torch.Tensor:
        R, C = rows, x.shape[-1]
        lib = _lib()
        stream = ctypes.c_void_p(torch.cuda.current_stream(x.device).cuda_stream)
        x2 = x.reshape(-1, C)
        M = x2.shape[0]
        if M <= gemv_max:
            if (
                hasattr(lib, "gemv_p12_bf16")
                and x2.dtype == torch.bfloat16
                and (C & 15) == 0
                and 1 <= M <= 32
            ):
                xb = x2 if x2.is_contiguous() else x2.contiguous()
                out = torch.empty(M, R, dtype=torch.bfloat16, device=x.device)
                rp_ptr = _ptr(rowptr) if ecol.numel() > 0 else ctypes.c_void_p(0)
                lib.gemv_p12_bf16(
                    _ptr(sm), _ptr(ex), rp_ptr, _ptr(ecol), _ptr(ev),
                    _ptr(xb), _ptr(out), M, R, C, lut_lo, lut_hi, stream,
                )
            elif (
                hasattr(lib, "gemv_p12_h16")
                and x2.dtype == torch.float16
                and 1 <= M <= 32
                and os.environ.get("YUZURI_1CAT_P12_H16", "1") == "1"
            ):
                xh = x2 if x2.is_contiguous() else x2.contiguous()
                out = torch.empty(M, R, dtype=torch.float16, device=x.device)
                rp_ptr = _ptr(rowptr) if ecol.numel() > 0 else ctypes.c_void_p(0)
                lib.gemv_p12_h16(
                    _ptr(sm),
                    _ptr(ex),
                    rp_ptr,
                    _ptr(ecol),
                    _ptr(ev),
                    _ptr(xh),
                    _ptr(out),
                    M,
                    R,
                    C,
                    lut_lo,
                    lut_hi,
                    stream,
                )
            else:
                xf = x2.float().contiguous()
                y = torch.empty(M, R, dtype=torch.float32, device=x.device)
                for i in range(M):
                    lib.gemv_p12(
                        _ptr(sm),
                        _ptr(ex),
                        _ptr(rowptr),
                        _ptr(ecol),
                        _ptr(ev),
                        ctypes.c_void_p(xf.data_ptr() + 4 * C * i),
                        ctypes.c_void_p(y.data_ptr() + 4 * R * i),
                        R,
                        C,
                        lut_lo,
                        lut_hi,
                        128,
                        stream,
                    )
                out = y.to(x.dtype)
        else:
            if x2.dtype == torch.bfloat16 and hasattr(lib, "unpack_bf16_u16"):
                if _SCRATCH["buf"] is None or _SCRATCH["buf"].numel() < R * C:
                    _SCRATCH["buf"] = torch.empty(
                        max(_SCRATCH["need"], R * C), dtype=torch.bfloat16, device=x.device
                    )
                buf = _SCRATCH["buf"].view(torch.bfloat16)
                lib.unpack_bf16_u16(
                    _ptr(sm), _ptr(ex), _ptr(rowptr), _ptr(ecol), _ptr(ev), _ptr(buf), R, C, lut_lo, lut_hi, stream
                )
                out = torch.nn.functional.linear(x2, buf[: R * C].view(R, C))
            else:
                if _SCRATCH["buf"] is None or _SCRATCH["buf"].numel() < R * C:
                    _SCRATCH["buf"] = torch.empty(
                        max(_SCRATCH["need"], R * C), dtype=torch.float16, device=x.device
                    )
                buf = _SCRATCH["buf"].view(torch.float16)
                xh = x2 if x2.dtype == torch.float16 else x2.to(torch.float16)
                wins = _lut_h16_windows(lut_lo, lut_hi)
                if len(wins) == 1:
                    lo0, hi0, sh0 = wins[0]
                    eff_shift = prefill_shift if prefill_shift != 0 else sh0
                    esc_scale = float(2.0 ** eff_shift)
                    if eff_shift != 0 and hasattr(lib, "unpack_h16_scaled"):
                        _ensure_fp32_fp16_reduction()
                        lo_sh, hi_sh = (lo0, hi0) if eff_shift == sh0 else _shift_lut_i64_pair(lut_lo, lut_hi, eff_shift)
                        lib.unpack_h16_scaled(
                            _ptr(sm), _ptr(ex), _ptr(rowptr), _ptr(ecol), _ptr(ev), _ptr(buf),
                            R, C, lo_sh, hi_sh, esc_scale, stream,
                        )
                        z = _get_zero_h16(x.device).expand(M, R)
                        out_h = torch.addmm(
                            z, xh, buf[: R * C].view(R, C).t(),
                            beta=0.0, alpha=float(2.0 ** (-eff_shift)),
                        )
                    else:
                        lib.unpack_h16(
                            _ptr(sm), _ptr(ex), _ptr(rowptr), _ptr(ecol), _ptr(ev), _ptr(buf),
                            R, C, lut_lo, lut_hi, stream,
                        )
                        out_h = torch.nn.functional.linear(xh, buf[: R * C].view(R, C))
                else:
                    _ensure_fp32_fp16_reduction()
                    y_acc = torch.zeros((M, R), dtype=torch.float32, device=x.device)
                    esc_scale = float(2.0 ** wins[0][2])
                    w_view = buf[: R * C].view(R, C).t()
                    for wi, (w_lo, w_hi, w_sh) in enumerate(wins):
                        if wi == 0:
                            if w_sh != 0 and hasattr(lib, "unpack_h16_scaled"):
                                lib.unpack_h16_scaled(
                                    _ptr(sm), _ptr(ex), _ptr(rowptr), _ptr(ecol), _ptr(ev), _ptr(buf),
                                    R, C, w_lo, w_hi, esc_scale, stream,
                                )
                            else:
                                lib.unpack_h16(
                                    _ptr(sm), _ptr(ex), _ptr(rowptr), _ptr(ecol), _ptr(ev), _ptr(buf),
                                    R, C, w_lo, w_hi, stream,
                                )
                        else:
                            lib.unpack_h16(
                                _ptr(sm), _ptr(ex), ctypes.c_void_p(0), ctypes.c_void_p(0), ctypes.c_void_p(0),
                                _ptr(buf), R, C, w_lo, w_hi, stream,
                            )
                        if w_sh != 0:
                            z = _get_zero_h16(x.device).expand(M, R)
                            part = torch.addmm(
                                z, xh, w_view,
                                beta=0.0, alpha=float(2.0 ** (-w_sh)),
                            ).float()
                        else:
                            part = torch.mm(xh, w_view).float()
                        y_acc.add_(part)
                    out_h = y_acc.to(torch.float16)
                eff_oob_shift = eff_shift if len(wins) == 1 else wins[0][2]
                eff_oob = _resolve_oob_rows(rowptr, ev, eff_oob_shift, oob_rows)
                if eff_oob is not None and eff_oob.numel() > 0 and hasattr(lib, "esc_oob_rows_h16"):
                    xh_c = xh if xh.is_contiguous() else xh.contiguous()
                    out_h = out_h if out_h.is_contiguous() else out_h.contiguous()
                    lib.esc_oob_rows_h16(
                        _ptr(eff_oob), _ptr(rowptr), _ptr(ecol), _ptr(ev),
                        _ptr(xh_c), _ptr(out_h), M, R, C, esc_scale, int(eff_oob.numel()), stream,
                    )
                out = out_h if out_h.dtype == x.dtype else out_h.to(x.dtype)
        return out.reshape(*x.shape[:-1], R)

    @p12_linear.register_fake
    def _p12_linear_fake(x, sm, ex, rowptr, ecol, ev, rows, lut_lo, lut_hi, prefill_shift=0, oob_rows=None):
        return x.new_empty((*x.shape[:-1], rows))

    @torch.library.custom_op("p12::gate_up_act", mutates_args=())
    def p12_gate_up_act(
        x: torch.Tensor,
        sm: torch.Tensor,
        ex: torch.Tensor,
        rowptr: torch.Tensor,
        ecol: torch.Tensor,
        ev: torch.Tensor,
        rows: int,
        lut_lo: int,
        lut_hi: int,
        act_type: int,
        prefill_shift: int = 0,
        oob_rows: torch.Tensor | None = None,
    ) -> torch.Tensor:
        half_rows = rows // 2
        C = x.shape[-1]
        x2 = x.reshape(-1, C)
        M = x2.shape[0]
        lib = _lib()
        if (
            1 <= M <= gemv_max
            and x2.dtype == torch.bfloat16
            and (rows & 1) == 0
            and (C & 15) == 0
            and os.environ.get("YUZURI_1CAT_P12_FUSED_ACT", "1") == "1"
            and hasattr(lib, "gemv_p12_bf16_act_m")
        ):
            xb = x2 if x2.is_contiguous() else x2.contiguous()
            out = torch.empty(M, half_rows, dtype=torch.bfloat16, device=x.device)
            rp_ptr = _ptr(rowptr) if ecol.numel() > 0 else ctypes.c_void_p(0)
            stream = ctypes.c_void_p(torch.cuda.current_stream(x.device).cuda_stream)
            lib.gemv_p12_bf16_act_m(
                _ptr(sm), _ptr(ex), rp_ptr, _ptr(ecol), _ptr(ev),
                _ptr(xb), _ptr(out), M, half_rows, C, lut_lo, lut_hi, act_type, stream,
            )
            return out.reshape(*x.shape[:-1], half_rows)
        if (
            1 <= M <= gemv_max
            and x2.dtype == torch.float16
            and (rows & 1) == 0
            and (C & 15) == 0
            and os.environ.get("YUZURI_1CAT_P12_FUSED_ACT", "1") == "1"
            and (hasattr(lib, "gemv_p12_h16_act_m") or (M == 1 and hasattr(lib, "gemv_p12_h16_act")))
        ):
            xh = x2 if x2.is_contiguous() else x2.contiguous()
            out = torch.empty(M, half_rows, dtype=torch.float16, device=x.device)
            rp_ptr = _ptr(rowptr) if ecol.numel() > 0 else ctypes.c_void_p(0)
            stream = ctypes.c_void_p(torch.cuda.current_stream(x.device).cuda_stream)
            if hasattr(lib, "gemv_p12_h16_act_m"):
                lib.gemv_p12_h16_act_m(
                    _ptr(sm), _ptr(ex), rp_ptr, _ptr(ecol), _ptr(ev),
                    _ptr(xh), _ptr(out), M, half_rows, C, lut_lo, lut_hi, act_type, stream,
                )
            else:
                lib.gemv_p12_h16_act(
                    _ptr(sm), _ptr(ex), rp_ptr, _ptr(ecol), _ptr(ev),
                    _ptr(xh), _ptr(out), half_rows, C, lut_lo, lut_hi, act_type, stream,
                )
            return out.reshape(*x.shape[:-1], half_rows)
        gu = torch.ops.p12.linear(x2, sm, ex, rowptr, ecol, ev, rows, lut_lo, lut_hi, prefill_shift, oob_rows)
        g, u = gu.chunk(2, dim=-1)
        if act_type == 0:
            out = (torch.nn.functional.gelu(g.float(), approximate="tanh") * u.float()).to(g.dtype)
        else:
            out = (torch.nn.functional.silu(g.float()) * u.float()).to(g.dtype)
        return out.reshape(*x.shape[:-1], half_rows)

    @p12_gate_up_act.register_fake
    def _p12_gate_up_act_fake(x, sm, ex, rowptr, ecol, ev, rows, lut_lo, lut_hi, act_type, prefill_shift=0, oob_rows=None):
        return x.new_empty((*x.shape[:-1], rows // 2))

    @torch.library.custom_op("p12::gemma4_post_add_pre_norm", mutates_args=())
    def p12_gemma4_post_add_pre_norm(
        x: torch.Tensor,
        res: torch.Tensor,
        w_post: torch.Tensor,
        w_pre: torch.Tensor,
        eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        N = x.shape[-1]
        x2 = x.reshape(-1, N)
        r2 = res.reshape(-1, N)
        lib = _lib()
        M = x2.shape[0]
        if (
            M >= 1
            and x2.dtype == torch.float16
            and r2.dtype == torch.float16
            and w_post.dtype == torch.float16
            and w_pre.dtype == torch.float16
            and N <= 12288
            and (hasattr(lib, "gemma4_post_add_pre_norm_h16_m") or (M == 1 and hasattr(lib, "gemma4_post_add_pre_norm_h16")))
        ):
            xc = x2 if x2.is_contiguous() else x2.contiguous()
            rc = r2 if r2.is_contiguous() else r2.contiguous()
            res_out = torch.empty_like(rc)
            norm_out = torch.empty_like(xc)
            stream = ctypes.c_void_p(torch.cuda.current_stream(x.device).cuda_stream)
            if hasattr(lib, "gemma4_post_add_pre_norm_h16_m"):
                lib.gemma4_post_add_pre_norm_h16_m(
                    _ptr(xc), _ptr(rc), _ptr(w_post), _ptr(w_pre),
                    _ptr(res_out), _ptr(norm_out), M, N, eps, stream,
                )
            else:
                lib.gemma4_post_add_pre_norm_h16(
                    _ptr(xc), _ptr(rc), _ptr(w_post), _ptr(w_pre),
                    _ptr(res_out), _ptr(norm_out), N, eps, stream,
                )
            return res_out.reshape(res.shape), norm_out.reshape(x.shape)
        xf = x.float()
        hn = (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)).to(x.dtype) * w_post
        r_new = hn + res
        rf = r_new.float()
        no = (rf * torch.rsqrt(rf.pow(2).mean(dim=-1, keepdim=True) + eps)).to(x.dtype) * w_pre
        return r_new, no

    @p12_gemma4_post_add_pre_norm.register_fake
    def _p12_gemma4_post_add_pre_norm_fake(x, res, w_post, w_pre, eps):
        return res.new_empty(res.shape), x.new_empty(x.shape)

    @torch.library.custom_op("p12::gemma4_post_add_scale", mutates_args=())
    def p12_gemma4_post_add_scale(
        x: torch.Tensor,
        res: torch.Tensor,
        w_post: torch.Tensor,
        scalar: torch.Tensor,
        eps: float,
    ) -> torch.Tensor:
        N = x.shape[-1]
        x2 = x.reshape(-1, N)
        r2 = res.reshape(-1, N)
        lib = _lib()
        M = x2.shape[0]
        if (
            M >= 1
            and x2.dtype == torch.float16
            and r2.dtype == torch.float16
            and w_post.dtype == torch.float16
            and scalar.dtype == torch.float16
            and N <= 12288
            and (hasattr(lib, "gemma4_post_add_scale_h16_m") or (M == 1 and hasattr(lib, "gemma4_post_add_scale_h16")))
        ):
            xc = x2 if x2.is_contiguous() else x2.contiguous()
            rc = r2 if r2.is_contiguous() else r2.contiguous()
            out = torch.empty_like(xc)
            stream = ctypes.c_void_p(torch.cuda.current_stream(x.device).cuda_stream)
            if hasattr(lib, "gemma4_post_add_scale_h16_m"):
                lib.gemma4_post_add_scale_h16_m(
                    _ptr(xc), _ptr(rc), _ptr(w_post), _ptr(scalar),
                    _ptr(out), M, N, eps, stream,
                )
            else:
                lib.gemma4_post_add_scale_h16(
                    _ptr(xc), _ptr(rc), _ptr(w_post), _ptr(scalar),
                    _ptr(out), N, eps, stream,
                )
            return out.reshape(x.shape)
        xf = x.float()
        hn = (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)).to(x.dtype) * w_post
        return (hn + res) * scalar

    @p12_gemma4_post_add_scale.register_fake
    def _p12_gemma4_post_add_scale_fake(x, res, w_post, scalar, eps):
        return x.new_empty(x.shape)

    @torch.library.custom_op("p12::gemma4_qkv_norm_rope", mutates_args=())
    def p12_gemma4_qkv_norm_rope(
        qkv: torch.Tensor,
        q_w: torch.Tensor,
        k_w: torch.Tensor,
        cos_sin: torch.Tensor,
        positions: torch.Tensor,
        nq: int,
        nkv: int,
        head_dim: int,
        eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        q_size = nq * head_dim
        kv_size = nkv * head_dim
        qkv2 = qkv.reshape(-1, q_size + 2 * kv_size)
        rot_dim = cos_sin.shape[-1]
        lib = _lib()
        M = qkv2.shape[0]
        if (
            M >= 1
            and qkv2.dtype == torch.float16
            and q_w.dtype == torch.float16
            and k_w.dtype == torch.float16
            and cos_sin.dtype == torch.float16
            and positions.dtype == torch.int64
            and head_dim <= 1024
            and (rot_dim & 1) == 0
            and (hasattr(lib, "gemma4_qkv_norm_rope_h16_m") or (M == 1 and hasattr(lib, "gemma4_qkv_norm_rope_h16")))
        ):
            qc = qkv2 if qkv2.is_contiguous() else qkv2.contiguous()
            pc = positions if positions.is_contiguous() else positions.contiguous()
            q_out = torch.empty(M, q_size, dtype=torch.float16, device=qkv.device)
            k_out = torch.empty(M, kv_size, dtype=torch.float16, device=qkv.device)
            v_out = torch.empty(M, kv_size, dtype=torch.float16, device=qkv.device)
            stream = ctypes.c_void_p(torch.cuda.current_stream(qkv.device).cuda_stream)
            if hasattr(lib, "gemma4_qkv_norm_rope_h16_m"):
                lib.gemma4_qkv_norm_rope_h16_m(
                    _ptr(qc), _ptr(q_w), _ptr(k_w), _ptr(cos_sin), _ptr(pc),
                    _ptr(q_out), _ptr(k_out), _ptr(v_out),
                    M, nq, nkv, head_dim, rot_dim, eps, stream,
                )
            else:
                lib.gemma4_qkv_norm_rope_h16(
                    _ptr(qc), _ptr(q_w), _ptr(k_w), _ptr(cos_sin), _ptr(pc),
                    _ptr(q_out), _ptr(k_out), _ptr(v_out),
                    nq, nkv, head_dim, rot_dim, eps, stream,
                )
            lead = qkv.shape[:-1]
            return q_out.reshape(*lead, q_size), k_out.reshape(*lead, kv_size), v_out.reshape(*lead, kv_size)
        q, k, v = qkv.split([q_size, kv_size, kv_size], dim=-1)
        def _rn(t, w, nh):
            t3 = t.unflatten(-1, (nh, head_dim))
            tf = t3.float()
            o = (tf * torch.rsqrt(tf.pow(2).mean(dim=-1, keepdim=True) + eps)).to(t.dtype)
            return o * w if w is not None else o
        q3 = _rn(q, q_w, nq)
        k3 = _rn(k, k_w, nkv)
        v3 = _rn(v, None, nkv)
        rot_half = rot_dim // 2
        cs = cos_sin[positions]
        cos = cs[..., :rot_half].unsqueeze(-2).to(q.dtype)
        sin = cs[..., rot_half:].unsqueeze(-2).to(q.dtype)
        def _rope(t3):
            if rot_dim < head_dim:
                t_rot, t_pass = t3[..., :rot_dim], t3[..., rot_dim:]
            else:
                t_rot, t_pass = t3, None
            x1, x2 = t_rot.chunk(2, dim=-1)
            o = torch.cat((x1 * cos - x2 * sin, x2 * cos + x1 * sin), dim=-1)
            if t_pass is not None:
                o = torch.cat((o, t_pass), dim=-1)
            return o.flatten(-2, -1)
        return _rope(q3), _rope(k3), v3.flatten(-2, -1)

    @p12_gemma4_qkv_norm_rope.register_fake
    def _p12_gemma4_qkv_norm_rope_fake(qkv, q_w, k_w, cos_sin, positions, nq, nkv, head_dim, eps):
        lead = qkv.shape[:-1]
        return (
            qkv.new_empty((*lead, nq * head_dim)),
            qkv.new_empty((*lead, nkv * head_dim)),
            qkv.new_empty((*lead, nkv * head_dim)),
        )

    _OP_REGISTERED = True


def _pack(layer) -> None:
    import torch

    st = layer._p12_state
    if st["done"]:
        return
    w = layer.weight.data
    dev = st["dev"]
    p = pack_gpu(w, dev)
    nbytes = (
        p["sm"].numel()
        + p["ex"].numel()
        + p["rowptr"].numel() * 4
        + p["ecol"].numel() * 4
        + p["ev"].numel() * 4
    )
    raw_bytes = w.numel() * 2
    max_esc_rate = float(os.environ.get("YUZURI_1CAT_P12_MAX_ESC_RATE", "0.05"))
    esc_rate = (p["n_esc"] / w.numel()) if w.numel() > 0 else 0.0
    if nbytes >= raw_bytes or esc_rate > max_esc_rate:
        if dev.index in (None, 0):
            _pfx = str(getattr(layer, "prefix", "") or "linear")
            print(
                f"[yuzuri-1cat:p12_linear] skipping p12 for {_pfx} {tuple(w.shape)}: "
                f"esc_rate={100.0 * esc_rate:.2f}% (packed={nbytes}B >= raw={raw_bytes}B or >{100.0 * max_esc_rate:.1f}%)",
                flush=True,
            )
        del p
        layer.weight = torch.nn.Parameter(
            w.to(device=dev, dtype=st["params_dtype"]), requires_grad=False
        )
        st["done"] = True
        return
    for k in ("sm", "ex", "rowptr", "ecol", "ev", "oob_rows"):
        layer.register_buffer("p12_" + k, p[k], persistent=False)
    layer._p12_rows = p["shape"][0]
    layer._p12_lut_lo = p["lut_lo"]
    layer._p12_lut_hi = p["lut_hi"]
    layer._p12_prefill_shift = int(p.get("prefill_shift", 0))
    _TOT["n"] += 1
    _TOT["packed"] += nbytes
    _TOT["fp16"] += w.numel() * 2
    _TOT["esc"] += p["n_esc"]
    _SCRATCH["need"] = max(_SCRATCH["need"], w.numel())
    layer.weight = torch.nn.Parameter(
        torch.empty(0, dtype=torch.float16, device=dev), requires_grad=False
    )
    st["done"] = True
    if _TOT["n"] % 16 == 0:
        torch.cuda.empty_cache()


def _hook(m) -> None:
    cls = getattr(m, "UnquantizedLinearMethod", None)
    if cls is None:
        raise _seam.SeamError("yuzuri-1cat: linear has no UnquantizedLinearMethod")
    if not _enabled():
        _seam.check(cls, "create_weights", ["self", "layer", "..."])
        _seam.check(cls, "process_weights_after_loading", ["self", "layer"])
        _seam.check(cls, "apply", ["self", "layer", "x", "..."])
        return

    import torch

    _ensure_custom_op()
    min_weights = int(os.environ.get("P12_MIN_WEIGHTS", str(1 << 21)))

    def _make_create(orig):
        def create_weights(
            self,
            layer,
            input_size_per_partition,
            output_partition_sizes,
            input_size,
            output_size,
            params_dtype,
            **extra,
        ):
            rows, cols = sum(output_partition_sizes), input_size_per_partition
            # Never pack draft-model layers that read .weight directly via F.linear (e.g. DFlash).
            # Prefer explicit layer prefix/class checks; fall back to caller module check only as last resort.
            _skip_draft = False
            _prefix = str(getattr(layer, "prefix", "") or "").lower()
            if (
                "dflash" in _prefix
                or "draft_model" in _prefix
                or "hyper_connection" in _prefix
                or "input_mix_weight" in _prefix
                or _prefix.startswith("mtp.")
                or ".mtp." in _prefix
                or getattr(layer, "_hc_cpu_staging", False)
            ):
                _skip_draft = True
            else:
                try:
                    import sys as _sys
                    _f = _sys._getframe(1)
                    while _f is not None:
                        _mod = str(_f.f_globals.get("__name__", "")).lower()
                        if "dflash" in _mod:
                            _skip_draft = True
                            break
                        _f = _f.f_back
                except Exception:
                    pass
            _fp32_small_on = os.environ.get("YUZURI_1CAT_P12_FP32_SMALL", "1") != "0"
            _small_max_elems = int(os.environ.get("YUZURI_1CAT_P12_FP32_SMALL_MAX", str(1 << 20)))
            if (
                _fp32_small_on
                and not _skip_draft
                and "conv1d" not in _prefix
                and params_dtype == torch.float16
                and 4096 <= rows * cols < min_weights
                and rows * cols <= _small_max_elems
                and "weight_loader" in extra
            ):
                ret = orig(
                    self,
                    layer,
                    input_size_per_partition,
                    output_partition_sizes,
                    input_size,
                    output_size,
                    params_dtype,
                    **extra,
                )
                w_param = getattr(layer, "weight", None)
                orig_wl = getattr(w_param, "weight_loader", None) if w_param is not None else None
                if (
                    w_param is not None
                    and orig_wl is not None
                    and w_param.ndim == 2
                    and w_param.dtype == torch.float16
                ):
                    st_s = dict(
                        done=False,
                        saw_bf16=False,
                        non_bf16=False,
                        shadow=None,
                    )

                    def wl_small(param, *a, **k):
                        lw = a[0] if a else k.get("loaded_weight")
                        orig_wl(param, *a, **k)
                        if lw is None or lw.dtype != torch.bfloat16:
                            st_s["non_bf16"] = True
                            st_s["shadow"] = None
                            return
                        if st_s["non_bf16"]:
                            return
                        st_s["saw_bf16"] = True
                        if st_s["shadow"] is None:
                            sh = torch.Tensor._make_subclass(
                                type(param),
                                torch.empty(param.shape, dtype=torch.bfloat16, device="cpu"),
                                False,
                            )
                            sh.__dict__.update(param.__dict__)
                            st_s["shadow"] = sh
                        try:
                            orig_wl(st_s["shadow"], *a, **k)
                        except Exception:
                            st_s["non_bf16"] = True
                            st_s["shadow"] = None

                    w_param.weight_loader = wl_small
                    layer._p12_small_state = st_s
                return ret

            if _skip_draft or rows * cols < min_weights or cols % 4 or params_dtype not in (torch.float16, torch.bfloat16):
                return orig(
                    self,
                    layer,
                    input_size_per_partition,
                    output_partition_sizes,
                    input_size,
                    output_size,
                    params_dtype,
                    **extra,
                )
            loader = extra.pop("weight_loader")
            n = (
                3
                if isinstance(layer, m.QKVParallelLinear)
                else len(getattr(layer, "output_sizes", None) or [1])
                if isinstance(layer, m.MergedColumnParallelLinear)
                else 1
            )
            dev = torch.empty(0).device
            st = dict(
                left=n,
                done=False,
                non_bf16=False,
                params_dtype=params_dtype,
                dev=dev if dev.type == "cuda" else torch.device("cuda"),
            )

            def wl(param, *a, **k):
                lw = a[0] if a else k.get("loaded_weight")
                if lw is not None and lw.dtype != torch.bfloat16:
                    st["non_bf16"] = True
                if param.numel() == 0:
                    alloc_dtype = st["params_dtype"] if st["non_bf16"] else torch.bfloat16
                    param.data = torch.empty((rows, cols), dtype=alloc_dtype, device="cpu")
                loader(param, *a, **k)
                st["left"] -= 1
                if st["left"] == 0:
                    if st["non_bf16"]:
                        layer.weight.data = layer.weight.data.to(device=st["dev"], dtype=st["params_dtype"])
                        st["done"] = True
                    else:
                        _pack(layer)

            weight = m.ModelWeightParameter(
                data=torch.empty(0, dtype=torch.bfloat16, device="cpu"),
                input_dim=1,
                output_dim=0,
                weight_loader=wl,
            )
            layer.register_parameter("weight", weight)
            m.set_weight_attrs(weight, extra)
            layer._p12_state = st

        return create_weights

    def _make_after(orig):
        def process_weights_after_loading(self, layer):
            st_s = getattr(layer, "_p12_small_state", None)
            if st_s is not None and not st_s["done"]:
                sh = st_s.pop("shadow", None)
                st_s["done"] = True
                if sh is not None and st_s["saw_bf16"] and not st_s["non_bf16"] and sh.ndim == 2:
                    promote, frac = _should_promote_small_fp32(sh)
                    if promote:
                        dev_s = layer.weight.device
                        layer.register_buffer(
                            "_p12_w_fp32",
                            sh.to(device=dev_s, dtype=torch.float32),
                            persistent=False,
                        )
                        _SMALL_FP32_STATS["n"] += 1
                        _SMALL_FP32_STATS["bytes"] += int(sh.numel()) * 4
                        if frac > _SMALL_FP32_STATS["max_sub"]:
                            _SMALL_FP32_STATS["max_sub"] = frac
                        if dev_s.index in (None, 0):
                            _pfx = str(getattr(layer, "prefix", "") or "small_linear")
                            print(
                                f"[yuzuri-1cat:p12_linear] promoted {_pfx} {tuple(sh.shape)} to FP32 "
                                f"(fp16_oob={100.0 * frac:.2f}%, total={_SMALL_FP32_STATS['n']} / "
                                f"{_SMALL_FP32_STATS['bytes'] / (1 << 20):.2f} MiB)",
                                flush=True,
                            )
                del sh
                return orig(self, layer)
            st = getattr(layer, "_p12_state", None)
            if st is None:
                return orig(self, layer)
            if st.get("non_bf16"):
                if not st["done"]:
                    layer.weight.data = layer.weight.data.to(device=st["dev"], dtype=st["params_dtype"])
                    st["done"] = True
                return orig(self, layer)
            _pack(layer)
            torch.cuda.empty_cache()

        return process_weights_after_loading

    def _make_apply(orig):
        def apply(self, layer, x, bias=None):
            w_f32 = getattr(layer, "_p12_w_fp32", None)
            if w_f32 is not None:
                return torch.nn.functional.linear(
                    x.float(),
                    w_f32,
                    bias.float() if bias is not None else None,
                ).to(x.dtype)
            if hasattr(layer, "_p12_lut_lo"):
                out = torch.ops.p12.linear(
                    x,
                    layer.p12_sm,
                    layer.p12_ex,
                    layer.p12_rowptr,
                    layer.p12_ecol,
                    layer.p12_ev,
                    layer._p12_rows,
                    layer._p12_lut_lo,
                    layer._p12_lut_hi,
                    getattr(layer, "_p12_prefill_shift", 0),
                    getattr(layer, "p12_oob_rows", None),
                )
                return out if bias is None else out + bias
            return orig(self, layer, x, bias)

        return apply

    _seam.wrap(cls, "create_weights", ["self", "layer", "..."], _make_create)
    _seam.wrap(cls, "process_weights_after_loading", ["self", "layer"], _make_after)
    _seam.wrap(cls, "apply", ["self", "layer", "x", "..."], _make_apply)


def _hook_gemma4_mlp(m) -> None:
    cls = getattr(m, "Gemma4MLP", None)
    if cls is None:
        return
    if not _enabled() or os.environ.get("YUZURI_1CAT_P12_FUSED_ACT", "1") != "1":
        _seam.check(cls, "forward", ["self", "x"])
        return

    import torch

    _ensure_custom_op()

    def _make_forward(orig):
        def forward(self, x):
            gup = self.gate_up_proj
            if (
                hasattr(gup, "_p12_lut_lo")
                and getattr(gup, "bias", None) is None
                and type(self.act_fn).__name__ == "GeluAndMul"
                and getattr(self.act_fn, "approximate", None) == "tanh"
            ):
                x = torch.ops.p12.gate_up_act(
                    x,
                    gup.p12_sm,
                    gup.p12_ex,
                    gup.p12_rowptr,
                    gup.p12_ecol,
                    gup.p12_ev,
                    gup._p12_rows,
                    gup._p12_lut_lo,
                    gup._p12_lut_hi,
                    0,
                    getattr(gup, "_p12_prefill_shift", 0),
                    getattr(gup, "p12_oob_rows", None),
                )
                x, _ = self.down_proj(x)
                return x
            return orig(self, x)

        return forward

    _seam.wrap(cls, "forward", ["self", "x"], _make_forward)

    if os.environ.get("YUZURI_1CAT_P12_GEMMA4_FUSE", "1") != "1":
        return

    attn_cls = getattr(m, "Gemma4Attention", None)
    if attn_cls is not None:
        def _make_attn_forward(orig):
            def forward(self, positions, hidden_states, **kwargs):
                if (
                    not self.is_kv_shared_layer
                    and hasattr(self.rotary_emb, "cos_sin_cache")
                    and getattr(self.rotary_emb, "is_neox_style", False)
                ):
                    qkv, _ = self.qkv_proj(hidden_states)
                    q, k, v = torch.ops.p12.gemma4_qkv_norm_rope(
                        qkv,
                        self.q_norm.weight.data,
                        self.k_norm.weight.data,
                        self.rotary_emb.cos_sin_cache,
                        positions,
                        self.num_heads,
                        self.num_kv_heads,
                        self.head_dim,
                        float(self.q_norm.variance_epsilon),
                    )
                    attn_output = self.attn(q, k, v)
                    output, _ = self.o_proj(attn_output)
                    return output
                return orig(self, positions, hidden_states, **kwargs)

            return forward

        _seam.wrap(attn_cls, "forward", ["self", "positions", "hidden_states", "..."], _make_attn_forward)

    layer_cls = getattr(m, "Gemma4DecoderLayer", None)
    if layer_cls is not None:
        def _make_layer_forward(orig):
            def forward(self, positions, hidden_states, residual, per_layer_input=None, **kwargs):
                if not self.enable_moe_block and per_layer_input is None:
                    residual = hidden_states
                    hidden_states = self.input_layernorm(residual)
                    hidden_states = self.self_attn(
                        positions=positions,
                        hidden_states=hidden_states,
                        **kwargs,
                    )
                    residual, hidden_states = torch.ops.p12.gemma4_post_add_pre_norm(
                        hidden_states,
                        residual,
                        self.post_attention_layernorm.weight.data,
                        self.pre_feedforward_layernorm.weight.data,
                        float(self.post_attention_layernorm.variance_epsilon),
                    )
                    hidden_states = self.mlp(hidden_states)
                    hidden_states = torch.ops.p12.gemma4_post_add_scale(
                        hidden_states,
                        residual,
                        self.post_feedforward_layernorm.weight.data,
                        self.layer_scalar,
                        float(self.post_feedforward_layernorm.variance_epsilon),
                    )
                    return hidden_states, None
                return orig(self, positions, hidden_states, residual, per_layer_input=per_layer_input, **kwargs)

            return forward

        _seam.wrap(layer_cls, "forward", ["self", "positions", "hidden_states", "residual", "..."], _make_layer_forward)


def _is_explicitly_untied_embeddings() -> bool:
    """Return True only when vllm_config explicitly reports tie_word_embeddings=False."""
    try:
        from vllm.config import get_current_vllm_config_or_none

        cfg = get_current_vllm_config_or_none()
        if cfg is None:
            return False
        mcfg = getattr(cfg, "model_config", None)
        tcfg = getattr(mcfg, "hf_text_config", None) or getattr(mcfg, "hf_config", None)
        if tcfg is None:
            return False
        tied = getattr(tcfg, "tie_word_embeddings", None)
        return tied is False
    except Exception:
        return False


def _pack_lm_head(layer) -> bool:
    """Pack an untied ParallelLMHead CPU BF16 weight into GPU p12 without enlarging _SCRATCH."""
    import torch

    st = getattr(layer, "_p12_lm_head_state", None)
    if st is None or st["done"]:
        return False
    w_param = getattr(layer, "weight", None)
    if not isinstance(w_param, torch.Tensor):
        st["done"] = True
        return False
    w = w_param.data
    if w.numel() == 0:
        st["done"] = True
        return False
    dev = st["dev"]
    if st["non_bf16"] or w.dtype != torch.bfloat16:
        layer.weight.data = w.to(device=dev, dtype=st["params_dtype"])
        st["done"] = True
        return False
    p = pack_gpu(w, dev, chunk_rows=16384)
    for k in ("sm", "ex", "rowptr", "ecol", "ev", "oob_rows"):
        layer.register_buffer("p12_" + k, p[k], persistent=False)
    layer._p12_rows = int(p["shape"][0])
    layer._p12_cols = int(p["shape"][1])
    layer._p12_lut_lo = p["lut_lo"]
    layer._p12_lut_hi = p["lut_hi"]
    layer._p12_prefill_shift = int(p.get("prefill_shift", 0))
    nbytes = (
        p["sm"].numel()
        + p["ex"].numel()
        + p["rowptr"].numel() * 4
        + p["ecol"].numel() * 4
        + p["ev"].numel() * 4
    )
    fp16_bytes = w.numel() * 2
    _TOT["n"] += 1
    _TOT["packed"] += nbytes
    _TOT["fp16"] += fp16_bytes
    _TOT["esc"] += p["n_esc"]
    # Intentionally do NOT bump _SCRATCH["need"] with lm_head size (saves ~242 MiB/GPU).
    layer.weight = torch.nn.Parameter(
        torch.empty((0, layer._p12_cols), dtype=st["params_dtype"], device=dev),
        requires_grad=False,
    )
    del w
    torch.cuda.empty_cache()
    st["done"] = True
    print(
        f"[yuzuri-1cat:p12_linear] packed lm_head [{layer._p12_rows}, {layer._p12_cols}]: "
        f"{fp16_bytes / (1 << 20):.1f} MiB -> {nbytes / (1 << 20):.1f} MiB "
        f"(-{(fp16_bytes - nbytes) / (1 << 20):.1f} MiB/GPU, esc={p['n_esc']})",
        flush=True,
    )
    return True


def _unpack_lm_head_temp(layer, dtype, dev, prefill_shift: int = 0):
    """Temporarily unpack a p12-packed lm_head into a transient FP16/BF16 GPU tensor."""
    import torch

    lib = _lib()
    rows = int(layer._p12_rows)
    cols = int(layer._p12_cols)
    rp_ptr = _ptr(layer.p12_rowptr) if layer.p12_ecol.numel() > 0 else ctypes.c_void_p(0)
    stream = ctypes.c_void_p(torch.cuda.current_stream(dev).cuda_stream)
    if dtype == torch.bfloat16 and hasattr(lib, "unpack_bf16_u16"):
        buf = torch.empty((rows, cols), dtype=torch.bfloat16, device=dev)
        lib.unpack_bf16_u16(
            _ptr(layer.p12_sm), _ptr(layer.p12_ex), rp_ptr,
            _ptr(layer.p12_ecol), _ptr(layer.p12_ev), _ptr(buf),
            rows, cols, layer._p12_lut_lo, layer._p12_lut_hi, stream,
        )
        return buf
    buf = torch.empty((rows, cols), dtype=torch.float16, device=dev)
    if prefill_shift != 0 and hasattr(lib, "unpack_h16_scaled"):
        lo_sh, hi_sh = _shift_lut_i64_pair(layer._p12_lut_lo, layer._p12_lut_hi, prefill_shift)
        lib.unpack_h16_scaled(
            _ptr(layer.p12_sm), _ptr(layer.p12_ex), rp_ptr,
            _ptr(layer.p12_ecol), _ptr(layer.p12_ev), _ptr(buf),
            rows, cols, lo_sh, hi_sh, float(2.0 ** prefill_shift), stream,
        )
    else:
        lib.unpack_h16(
            _ptr(layer.p12_sm), _ptr(layer.p12_ex), rp_ptr,
            _ptr(layer.p12_ecol), _ptr(layer.p12_ev), _ptr(buf),
            rows, cols, layer._p12_lut_lo, layer._p12_lut_hi, stream,
        )
    return buf


def _hook_lm_head(m) -> None:
    cls = getattr(m, "UnquantizedEmbeddingMethod", None)
    if cls is None:
        return
    if not _enabled() or os.environ.get("YUZURI_1CAT_P12_LM_HEAD_GEMV", "1") != "1":
        _seam.check(cls, "apply", ["self", "layer", "x", "..."])
        return

    import torch

    _ensure_custom_op()

    def _make_create(orig):
        def create_weights(
            self,
            layer,
            input_size_per_partition,
            output_partition_sizes,
            input_size,
            output_size,
            params_dtype,
            **extra,
        ):
            rows, cols = sum(output_partition_sizes), input_size_per_partition
            _prefix = str(getattr(layer, "prefix", "") or "").lower()
            _is_lm = (
                layer.__class__.__name__ == "ParallelLMHead"
                and rows >= 16384
                and (cols & 15) == 0
                and params_dtype in (torch.float16, torch.bfloat16)
                and "dflash" not in _prefix
                and "draft_model" not in _prefix
                and not _prefix.startswith("mtp.")
                and ".mtp." not in _prefix
                and _is_explicitly_untied_embeddings()
                and "weight_loader" in extra
            )
            if not _is_lm:
                if (
                    layer.__class__.__name__ != "ParallelLMHead"
                    and _prefix.rsplit(".", 1)[-1] == "embed_tokens"
                    and _is_explicitly_untied_embeddings()
                ):
                    layer._yuzuri_untied_embed = True
                return orig(
                    self,
                    layer,
                    input_size_per_partition,
                    output_partition_sizes,
                    input_size,
                    output_size,
                    params_dtype,
                    **extra,
                )
            loader = extra.pop("weight_loader")
            dev = torch.empty(0).device
            st = dict(
                done=False,
                non_bf16=False,
                params_dtype=params_dtype,
                dev=dev if dev.type == "cuda" else torch.device("cuda"),
                rows=rows,
                cols=cols,
            )

            def wl(param, *a, **k):
                lw = a[0] if a else k.get("loaded_weight")
                if lw is not None and lw.dtype != torch.bfloat16:
                    st["non_bf16"] = True
                if param.numel() == 0:
                    alloc_dtype = st["params_dtype"] if st["non_bf16"] else torch.bfloat16
                    param.data = torch.empty((rows, cols), dtype=alloc_dtype, device="cpu")
                loader(param, *a, **k)

            weight = torch.nn.Parameter(
                torch.empty(0, dtype=torch.bfloat16, device="cpu"),
                requires_grad=False,
            )
            m.set_weight_attrs(weight, {"input_dim": 1, "output_dim": 0, "weight_loader": wl})
            layer.register_parameter("weight", weight)
            m.set_weight_attrs(weight, extra)
            layer._p12_lm_head_state = st

        return create_weights

    def _make_proc(orig):
        def process_weights_after_loading(self, layer):
            if hasattr(layer, "_p12_lm_head_state"):
                _pack_lm_head(layer)
            return orig(self, layer)

        return process_weights_after_loading

    def _make_apply(orig):
        def apply(self, layer, x, bias=None):
            if hasattr(layer, "_p12_lut_lo"):
                x2 = x.reshape(-1, x.shape[-1])
                M = int(x2.shape[0])
                rows = int(layer._p12_rows)
                if M <= int(os.environ.get("P12_GEMV_MAX", "12")):
                    out = torch.ops.p12.linear(
                        x2,
                        layer.p12_sm,
                        layer.p12_ex,
                        layer.p12_rowptr,
                        layer.p12_ecol,
                        layer.p12_ev,
                        rows,
                        layer._p12_lut_lo,
                        layer._p12_lut_hi,
                    )
                else:
                    use_bf16 = x2.dtype == torch.bfloat16
                    comp_dtype = torch.bfloat16 if use_bf16 else torch.float16
                    xc = x2 if x2.dtype == comp_dtype else x2.to(comp_dtype)
                    lm_shift = 0 if use_bf16 else int(getattr(layer, "_p12_prefill_shift", 0))
                    lm_wins = () if use_bf16 else _lut_h16_windows(layer._p12_lut_lo, layer._p12_lut_hi)
                    if use_bf16 or len(lm_wins) <= 1:
                        tmp_w = _unpack_lm_head_temp(layer, comp_dtype, x.device, lm_shift)
                        try:
                            if lm_shift != 0 and hasattr(_lib(), "unpack_h16_scaled"):
                                _ensure_fp32_fp16_reduction()
                                z = _get_zero_h16(x.device).expand(M, rows)
                                out = torch.addmm(
                                    z, xc, tmp_w.t(),
                                    beta=0.0, alpha=float(2.0 ** (-lm_shift)),
                                )
                            else:
                                out = torch.mm(xc, tmp_w.t())
                        finally:
                            del tmp_w
                        eff_lm_shift = lm_shift
                    else:
                        _ensure_fp32_fp16_reduction()
                        lib = _lib()
                        stream = ctypes.c_void_p(torch.cuda.current_stream(x.device).cuda_stream)
                        cols = int(layer._p12_cols)
                        tmp_w = torch.empty((rows, cols), dtype=torch.float16, device=x.device)
                        y_acc = torch.zeros((M, rows), dtype=torch.float32, device=x.device)
                        eff_lm_shift = lm_wins[0][2]
                        try:
                            for wi, (w_lo, w_hi, w_sh) in enumerate(lm_wins):
                                if wi == 0:
                                    if w_sh != 0 and hasattr(lib, "unpack_h16_scaled"):
                                        lib.unpack_h16_scaled(
                                            _ptr(layer.p12_sm), _ptr(layer.p12_ex), _ptr(layer.p12_rowptr),
                                            _ptr(layer.p12_ecol), _ptr(layer.p12_ev), _ptr(tmp_w),
                                            rows, cols, w_lo, w_hi, float(2.0 ** w_sh), stream,
                                        )
                                    else:
                                        lib.unpack_h16(
                                            _ptr(layer.p12_sm), _ptr(layer.p12_ex), _ptr(layer.p12_rowptr),
                                            _ptr(layer.p12_ecol), _ptr(layer.p12_ev), _ptr(tmp_w),
                                            rows, cols, w_lo, w_hi, stream,
                                        )
                                else:
                                    lib.unpack_h16(
                                        _ptr(layer.p12_sm), _ptr(layer.p12_ex),
                                        ctypes.c_void_p(0), ctypes.c_void_p(0), ctypes.c_void_p(0),
                                        _ptr(tmp_w), rows, cols, w_lo, w_hi, stream,
                                    )
                                if w_sh != 0:
                                    z = _get_zero_h16(x.device).expand(M, rows)
                                    part = torch.addmm(
                                        z, xc, tmp_w.t(),
                                        beta=0.0, alpha=float(2.0 ** (-w_sh)),
                                    ).float()
                                else:
                                    part = torch.mm(xc, tmp_w.t()).float()
                                y_acc.add_(part)
                        finally:
                            del tmp_w
                        out = y_acc.to(torch.float16)
                    lm_oob = getattr(layer, "p12_oob_rows", None)
                    if not use_bf16 and lm_oob is not None and lm_oob.numel() > 0 and hasattr(_lib(), "esc_oob_rows_h16"):
                        xc_c = xc if xc.is_contiguous() else xc.contiguous()
                        out = out if out.is_contiguous() else out.contiguous()
                        _lib().esc_oob_rows_h16(
                            _ptr(lm_oob), _ptr(layer.p12_rowptr), _ptr(layer.p12_ecol), _ptr(layer.p12_ev),
                            _ptr(xc_c), _ptr(out), M, rows, int(layer._p12_cols),
                            float(2.0 ** eff_lm_shift), int(lm_oob.numel()),
                            ctypes.c_void_p(torch.cuda.current_stream(x.device).cuda_stream),
                        )
                    if out.dtype != x.dtype:
                        out = out.to(x.dtype)
                if bias is not None:
                    out = out + bias
                return out.reshape(*x.shape[:-1], rows)
            if (
                bias is None
                and x.ndim == 2
                and 1 <= x.shape[0] <= 8
                and x.dtype == torch.float16
                and hasattr(layer, "weight")
                and layer.weight.dtype == torch.float16
                and layer.weight.is_contiguous()
                and layer.weight.shape[0] >= 16384
                and (layer.weight.shape[1] & 7) == 0
            ):
                lib = _lib()
                M = x.shape[0]
                if hasattr(lib, "gemv_f16_vec8_m") or (M == 1 and hasattr(lib, "gemv_f16_vec8")):
                    xc = x if x.is_contiguous() else x.contiguous()
                    rows, cols = layer.weight.shape
                    out = torch.empty(M, rows, dtype=torch.float16, device=x.device)
                    stream = ctypes.c_void_p(torch.cuda.current_stream(x.device).cuda_stream)
                    if hasattr(lib, "gemv_f16_vec8_m"):
                        lib.gemv_f16_vec8_m(_ptr(layer.weight), _ptr(xc), _ptr(out), M, rows, cols, stream)
                    else:
                        lib.gemv_f16_vec8(_ptr(layer.weight), _ptr(xc), _ptr(out), rows, cols, stream)
                    return out
            return orig(self, layer, x, bias)

        return apply

    if hasattr(cls, "create_weights"):
        _seam.wrap(cls, "create_weights", ["self", "layer", "..."], _make_create)
    if hasattr(cls, "process_weights_after_loading"):
        _seam.wrap(cls, "process_weights_after_loading", ["self", "layer"], _make_proc)
    _seam.wrap(cls, "apply", ["self", "layer", "x", "..."], _make_apply)


def _hook_sm70_uva_embedding(m) -> None:
    """Lower SM70 UVA untied embed_tokens auto-offload floor to 128 MiB/GPU (covers Qwen4 242.5 MiB)
    and propagate the verified untied flag captured during create_weights."""
    if not _enabled():
        return
    cur = getattr(m, "_MIN_AUTO_OFFLOAD_BYTES", None)
    if isinstance(cur, int) and cur > (128 << 20):
        m._MIN_AUTO_OFFLOAD_BYTES = 128 << 20
    if hasattr(m, "maybe_offload_sm70_uva_embedding") and hasattr(m, "_is_tied_word_embeddings"):
        orig_tied = m._is_tied_word_embeddings

        def _make_offload(orig):
            def maybe_offload_sm70_uva_embedding(layer):
                if getattr(layer, "_yuzuri_untied_embed", False):
                    w = getattr(layer, "weight", None)
                    wb = int(w.numel() * w.element_size()) if w is not None else 0
                    m._is_tied_word_embeddings = lambda _dev: False
                    try:
                        ok = orig(layer)
                    finally:
                        m._is_tied_word_embeddings = orig_tied
                    if ok and wb > 0:
                        print(
                            f"[yuzuri-1cat:p12_linear] offloaded {getattr(layer, 'prefix', 'embed_tokens')} "
                            f"to SM70 UVA pinned host memory (-{wb / (1 << 20):.1f} MiB/GPU)",
                            flush=True,
                        )
                    return ok
                return orig(layer)

            return maybe_offload_sm70_uva_embedding

        _seam.wrap(m, "maybe_offload_sm70_uva_embedding", ["layer"], _make_offload)


def _hook_sm70_mtp_head(m) -> None:
    """Allow prepare_mtp_qpn8_head to quantize a p12-packed lm_head via transient FP16 unpack."""
    if not _enabled() or not hasattr(m, "prepare_mtp_qpn8_head"):
        return
    import torch

    def _make_prep(orig):
        def prepare_mtp_qpn8_head(head, hot: int = 0, ranking_path: str = ""):
            if hasattr(head, "_p12_lut_lo") and getattr(head, "weight", None) is not None and head.weight.numel() == 0:
                dev = head.p12_sm.device
                tmp_w = _unpack_lm_head_temp(head, torch.float16, dev)
                cached = getattr(head, "_yuzuri_shared_qpn8", None)
                if cached is not None:
                    tmp_w._sm70_shared_qpn8 = cached
                orig_w = head.weight
                head.weight = torch.nn.Parameter(tmp_w, requires_grad=False)
                try:
                    res = orig(head, hot, ranking_path)
                    if hasattr(tmp_w, "_sm70_shared_qpn8"):
                        head._yuzuri_shared_qpn8 = tmp_w._sm70_shared_qpn8
                    return res
                finally:
                    head.weight = orig_w
                    del tmp_w
                    torch.cuda.empty_cache()
            return orig(head, hot, ranking_path)

        return prepare_mtp_qpn8_head

    _seam.wrap(m, "prepare_mtp_qpn8_head", ["head", "..."], _make_prep)

    qpn8_cls = getattr(m, "MTPQPN8Head", None)
    if qpn8_cls is not None and hasattr(qpn8_cls, "apply"):
        def _make_qpn8_apply(orig):
            def apply(self, layer, x, bias=None):
                p12_rows = getattr(getattr(self, "head", None), "_p12_rows", None)
                if p12_rows is not None and getattr(self.weight, "shape", (1,))[0] == 0:
                    rows = x.numel() // x.shape[-1]
                    if x.dtype != torch.float16 or not 1 <= rows <= 32:
                        return self.head.quant_method.apply(self.head, x, bias)
                    x2 = x.reshape(rows, x.shape[-1]).contiguous()
                    out = x.new_empty(rows, int(p12_rows))
                    m.ops.fp8_qpn8_gemm_sm70_out(
                        out, x2, self.codes, self.scales, 8 if rows <= 16 else 16, 2, True, False
                    )
                    if bias is not None:
                        out.add_(bias)
                    return out.reshape(*x.shape[:-1], int(p12_rows))
                return orig(self, layer, x, bias)

            return apply

        _seam.wrap(qpn8_cls, "apply", ["self", "layer", "x", "..."], _make_qpn8_apply)


def _make_swiglu_mlp_hook(cls_name: str):
    def _hook_mlp(m) -> None:
        cls = getattr(m, cls_name, None)
        if cls is None:
            return
        if not _enabled() or os.environ.get("YUZURI_1CAT_P12_FUSED_ACT", "1") != "1":
            _seam.check(cls, "forward", ["self", "x"])
            return

        import torch

        _ensure_custom_op()

        def _make_forward(orig):
            def forward(self, x):
                gup = getattr(self, "gate_up_proj", None)
                if (
                    gup is not None
                    and getattr(self, "expert_gate", None) is None
                    and hasattr(gup, "_p12_lut_lo")
                    and getattr(gup, "bias", None) is None
                    and (gup._p12_rows & 1) == 0
                    and type(getattr(self, "act_fn", None)).__name__ == "SiluAndMul"
                ):
                    x = torch.ops.p12.gate_up_act(
                        x,
                        gup.p12_sm,
                        gup.p12_ex,
                        gup.p12_rowptr,
                        gup.p12_ecol,
                        gup.p12_ev,
                        gup._p12_rows,
                        gup._p12_lut_lo,
                        gup._p12_lut_hi,
                        1,
                        getattr(gup, "_p12_prefill_shift", 0),
                        getattr(gup, "p12_oob_rows", None),
                    )
                    x, _ = self.down_proj(x)
                    return x
                return orig(self, x)

            return forward

        _seam.wrap(cls, "forward", ["self", "x"], _make_forward)

    return _hook_mlp


_finder.after_import("vllm.model_executor.layers.linear", _hook, hook_name=HOOK)
_finder.after_import("vllm.model_executor.models.gemma4", _hook_gemma4_mlp, hook_name=HOOK)
_finder.after_import("vllm.model_executor.models.qwen2_moe", _make_swiglu_mlp_hook("Qwen2MoeMLP"), hook_name=HOOK)
_finder.after_import("vllm.model_executor.models.llama", _make_swiglu_mlp_hook("LlamaMLP"), hook_name=HOOK)
_finder.after_import("vllm.model_executor.models.qwen2", _make_swiglu_mlp_hook("Qwen2MLP"), hook_name=HOOK)
_finder.after_import("vllm.model_executor.models.qwen3", _make_swiglu_mlp_hook("Qwen3MLP"), hook_name=HOOK)
_finder.after_import("vllm.model_executor.layers.vocab_parallel_embedding", _hook_lm_head, hook_name=HOOK)
_finder.after_import("vllm.model_executor.layers.sm70_uva_embedding", _hook_sm70_uva_embedding, hook_name=HOOK)

_L2_PINNED_DEVS: set[int] = set()


def pin_hot_state_l2(tensor, hit_ratio: float = 1.0) -> bool:
    """Pin a hot GPU state buffer (e.g. GDN/Mamba recurrent state) in L2 on sm_80+ (no-op on sm_70/75)."""
    import torch

    if not isinstance(tensor, torch.Tensor) or not tensor.is_cuda or tensor.numel() == 0:
        return False
    dev = tensor.device
    dev_idx = dev.index if dev.index is not None else 0
    lib = _lib()
    if not hasattr(lib, "p12_l2_persist_max_bytes") or not hasattr(lib, "p12_l2_persist_pin"):
        return False
    max_l2 = int(lib.p12_l2_persist_max_bytes(dev_idx))
    if max_l2 <= 0:
        return False
    storage = tensor.untyped_storage()
    base_ptr = int(storage.data_ptr())
    nbytes = int(storage.nbytes())
    if base_ptr == 0 or nbytes <= 0:
        return False
    stream = ctypes.c_void_p(torch.cuda.current_stream(dev).cuda_stream)
    ok = bool(lib.p12_l2_persist_pin(ctypes.c_void_p(base_ptr), nbytes, float(hit_ratio), stream))
    if ok and dev_idx not in _L2_PINNED_DEVS:
        _L2_PINNED_DEVS.add(dev_idx)
        print(
            f"[yuzuri-1cat:p12_linear] pinned recurrent state in L2 on {dev}: "
            f"buf={nbytes / (1 << 20):.1f} MiB, l2_persist_max={max_l2 / (1 << 20):.1f} MiB",
            flush=True,
        )
    return ok


def _pin_mamba_states_from_kv_caches(kv_caches) -> None:
    if not isinstance(kv_caches, dict):
        return
    # Collect unique CUDA backing storages of Mamba/GDN state_tensors (list/tuple of tensors per layer).
    best_tensor = None
    best_bytes = 0
    for val in kv_caches.values():
        if isinstance(val, (list, tuple)) and val:
            t0 = val[0]
            if hasattr(t0, "is_cuda") and t0.is_cuda and t0.numel() > 0:
                nb = int(t0.untyped_storage().nbytes())
                if nb > best_bytes:
                    best_bytes = nb
                    best_tensor = t0
    if best_tensor is not None:
        pin_hot_state_l2(best_tensor, hit_ratio=1.0)


def _hook_l2_persist_v2(m) -> None:
    if not _enabled() or not hasattr(m, "_reshape_kv_cache"):
        return

    def _make_reshape(orig):
        def _reshape_kv_cache(*args, **kwargs):
            kv_caches = orig(*args, **kwargs)
            try:
                _pin_mamba_states_from_kv_caches(kv_caches)
            except Exception:
                pass
            return kv_caches

        return _reshape_kv_cache

    _seam.wrap(m, "_reshape_kv_cache", ["attn_groups", "kv_cache_raw_tensors", "..."], _make_reshape)


def _hook_l2_persist_v1(m) -> None:
    cls = getattr(m, "GPUModelRunner", None)
    if not _enabled() or cls is None or not hasattr(cls, "_reshape_kv_cache_tensors"):
        return

    def _make_reshape(orig):
        def _reshape_kv_cache_tensors(self, *args, **kwargs):
            kv_caches = orig(self, *args, **kwargs)
            try:
                _pin_mamba_states_from_kv_caches(kv_caches)
            except Exception:
                pass
            return kv_caches

        return _reshape_kv_cache_tensors

    _seam.wrap(cls, "_reshape_kv_cache_tensors", ["self", "..."], _make_reshape)

_finder.after_import("vllm.models.qwen4_exp.nvidia.sm70_mtp_head", _hook_sm70_mtp_head, hook_name=HOOK)
_finder.after_import("vllm.v1.worker.gpu.attn_utils", _hook_l2_persist_v2, hook_name=HOOK)
_finder.after_import("vllm.v1.worker.gpu_model_runner", _hook_l2_persist_v1, hook_name=HOOK)
