"""Engine-agnostic transparent BF16 -> lossless 12-bit p12 MOD for PyTorch models.

Callers keep standard BF16 PyTorch / Hugging Face models unchanged while eligible
``torch.nn.Linear`` weights are stored in lossless 12-bit p12 (~25% smaller):

    import koyori
    koyori.fold_model(model)

When ``libp12_v2.so`` is built (via ``./setup.sh``) and the tensor is on CUDA,
``P12Linear`` automatically uses the native CUDA ``gemv_p12_bf16`` / ``unpack_bf16_u16``
kernels. On CPU, MPS, or CUDA without the compiled shared library, it falls back
transparently to a bit-exact PyTorch implementation of ``FORMAT.md``.
"""
from __future__ import annotations

from dataclasses import dataclass
import ctypes
import os
from pathlib import Path
from typing import Iterable

import torch
import torch.nn as nn
import torch.nn.functional as F

from koyori.mps_kernels import mps_gemv_bf16, mps_unpack_bf16

_CPU_LIB = None
_CPU_LIB_TRIED = False
_CUDA_LIB = None
_CUDA_LIB_TRIED = False


def _lut_to_i64_pair(exp_lut: torch.Tensor) -> tuple[int, int]:
    b = bytes(int(x) & 0xFF for x in exp_lut.detach().to("cpu").tolist()[:16])
    return (
        int.from_bytes(b[:8], "little", signed=True),
        int.from_bytes(b[8:16], "little", signed=True),
    )


def _try_cuda_lib():
    global _CUDA_LIB, _CUDA_LIB_TRIED
    if _CUDA_LIB_TRIED:
        return _CUDA_LIB
    _CUDA_LIB_TRIED = True
    candidates = []
    env_dir = os.environ.get("KOYORI_LIB_DIR") or os.environ.get("LLM_FOLD12_LIB_DIR")
    if env_dir:
        candidates.append(Path(env_dir) / "libp12_v2.so")
    candidates.append(Path(__file__).resolve().parents[2] / "csrc" / "libp12_v2.so")
    for path in candidates:
        if path.is_file():
            try:
                lib = ctypes.CDLL(str(path))
                lib.unpack_bf16_u16.restype = None
                lib.unpack_bf16_u16.argtypes = [
                    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                    ctypes.c_int, ctypes.c_int,
                    ctypes.c_int64, ctypes.c_int64, ctypes.c_void_p,
                ]
                lib.gemv_p12_bf16.restype = None
                lib.gemv_p12_bf16.argtypes = [
                    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                    ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                    ctypes.c_int64, ctypes.c_int64, ctypes.c_void_p,
                ]
                _CUDA_LIB = lib
                break
            except OSError:
                continue
    return _CUDA_LIB


def _bind_cpu_symbols(lib, prefix: str):
    pack = getattr(lib, f"{prefix}_pack_bf16")
    fill = getattr(lib, f"{prefix}_fill_escapes_bf16")
    unpack = getattr(lib, f"{prefix}_unpack_bf16")
    pack.restype = ctypes.c_int
    pack.argtypes = [
        ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int64,
    ]
    fill.restype = ctypes.c_int
    fill.argtypes = [
        ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ]
    unpack.restype = ctypes.c_int
    unpack.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int64, ctypes.c_int64, ctypes.c_void_p,
    ]
    return (pack, fill, unpack)


def _try_cpu_lib():
    global _CPU_LIB, _CPU_LIB_TRIED
    if _CPU_LIB_TRIED:
        return _CPU_LIB
    _CPU_LIB_TRIED = True
    prefer_rattle = os.environ.get("KOYORI_USE_RATTLE", os.environ.get("LLM_FOLD12_USE_RATTLE", "0")) == "1"
    repo_root = Path(__file__).resolve().parents[2]
    env_dir = os.environ.get("KOYORI_LIB_DIR") or os.environ.get("LLM_FOLD12_LIB_DIR")

    rattle_specs = []
    if env_dir:
        rattle_specs.append((Path(env_dir) / "libp12_rattle.so", "p12_rattle"))
    rattle_specs.append((repo_root / "rattle_p12" / "bazel-bin" / "libp12_rattle.so", "p12_rattle"))
    rattle_specs.append((repo_root / "csrc" / "libp12_rattle.so", "p12_rattle"))

    c_specs = []
    if env_dir:
        c_specs.append((Path(env_dir) / "libp12_cpu.so", "p12_cpu"))
    c_specs.append((repo_root / "csrc" / "libp12_cpu.so", "p12_cpu"))

    order = (rattle_specs + c_specs) if prefer_rattle else (c_specs + rattle_specs)
    for path, prefix in order:
        if path.is_file():
            try:
                lib = ctypes.CDLL(str(path))
                _CPU_LIB = _bind_cpu_symbols(lib, prefix)
                break
            except (OSError, AttributeError):
                continue
    return _CPU_LIB


@dataclass(frozen=True)
class FoldSummary:
    folded: int
    skipped: int
    bf16_bytes: int
    p12_bytes: int

    @property
    def saved_bytes(self) -> int:
        return self.bf16_bytes - self.p12_bytes

    @property
    def compression_ratio(self) -> float:
        return (self.p12_bytes / self.bf16_bytes) if self.bf16_bytes else 1.0


def pack_bf16(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pack a 2D BF16 tensor ``[N, K]`` (``K % 16 == 0``) into lossless p12.

    Normalizes ``-0.0`` to ``+0.0`` and preserves every finite BF16 value bit-exactly.
    Returns ``(sm, ex, exp_lut, rowptr, ecol, eval_fp32)`` on ``weight.device``.
    """
    if weight.ndim != 2:
        raise ValueError(f"pack_bf16 expects a 2D tensor, got shape {tuple(weight.shape)}")
    n, k = weight.shape
    if k % 16 != 0:
        raise ValueError(f"pack_bf16 requires K % 16 == 0, got K={k}")
    if weight.dtype != torch.bfloat16:
        raise TypeError(f"pack_bf16 requires torch.bfloat16, got {weight.dtype}")

    dev = weight.device
    if dev.type == "cpu":
        cpu_lib = _try_cpu_lib()
        if cpu_lib is not None:
            w_c = weight.contiguous()
            sm = torch.empty((n, k), dtype=torch.uint8)
            ex = torch.empty((n, k // 2), dtype=torch.uint8)
            exp_lut = torch.empty(16, dtype=torch.uint8)
            rowptr = torch.empty(n + 1, dtype=torch.int32)
            # Optimistically pre-allocate small escape buffer (0.5% of elements, min 256).
            cap = max(256, (n * k) // 200)
            ecol_buf = torch.empty(cap, dtype=torch.int32)
            eval_buf = torch.empty(cap, dtype=torch.float32)
            rc = cpu_lib[0](
                w_c.data_ptr(), n, k,
                sm.data_ptr(), ex.data_ptr(), exp_lut.data_ptr(),
                rowptr.data_ptr(), ecol_buf.data_ptr(), eval_buf.data_ptr(), cap,
            )
            if rc >= 0:
                total_esc = int(rowptr[n].item())
                if rc == 1 and total_esc > 0:
                    ecol = torch.empty(total_esc, dtype=torch.int32)
                    eval_fp32 = torch.empty(total_esc, dtype=torch.float32)
                    rc2 = cpu_lib[1](
                        w_c.data_ptr(), n, k, ex.data_ptr(), rowptr.data_ptr(),
                        ecol.data_ptr(), eval_fp32.data_ptr(),
                    )
                    if rc2 != 0:
                        raise RuntimeError(f"p12_cpu_fill_escapes_bf16 failed: {rc2}")
                    return sm, ex, exp_lut, rowptr, ecol, eval_fp32
                if total_esc == 0:
                    return (
                        sm, ex, exp_lut, rowptr,
                        torch.empty(0, dtype=torch.int32),
                        torch.empty(0, dtype=torch.float32),
                    )
                return sm, ex, exp_lut, rowptr, ecol_buf[:total_esc].clone(), eval_buf[:total_esc].clone()

    w_u16 = weight.contiguous().view(torch.uint16).to(torch.int32)
    # Normalize -0.0 (0x8000) to +0.0 (0x0000)
    w_u16 = torch.where(w_u16 == 0x8000, torch.zeros_like(w_u16), w_u16)

    exp = (w_u16 >> 7) & 0xFF
    sign_mant = ((w_u16 >> 8) & 0x80) | (w_u16 & 0x7F)

    # Top-15 most frequent non-zero exponents -> codes 0..14; code 15 marks zero or escape.
    nz_exp = exp[w_u16 != 0]
    if nz_exp.numel() > 0:
        counts = torch.bincount(nz_exp.reshape(-1), minlength=256)
        counts[0] = 0
        top_exps = torch.argsort(counts, descending=True)[:15]
        # Keep only exponents that actually appear; fill unused LUT slots with 0.
        top_exps = torch.where(counts[top_exps] > 0, top_exps, torch.zeros_like(top_exps))
    else:
        top_exps = torch.zeros(15, dtype=torch.int64, device=dev)

    exp_lut = torch.zeros(16, dtype=torch.uint8, device=dev)
    exp_lut[:15] = top_exps.to(torch.uint8)

    # Map each 8-bit exponent to 4-bit code (0..14) or 15 (escape / zero).
    inv_lut = torch.full((256,), 15, dtype=torch.uint8, device=dev)
    valid_codes = torch.arange(15, dtype=torch.uint8, device=dev)
    valid_mask = top_exps > 0
    if valid_mask.any():
        inv_lut[top_exps[valid_mask]] = valid_codes[valid_mask]

    codes = inv_lut[exp]
    # Zero values always use code 15 with sm = 0 (not stored in escape table).
    is_zero = w_u16 == 0
    codes = torch.where(is_zero, torch.full_like(codes, 15), codes)
    is_escape = (codes == 15) & (~is_zero)

    sm = torch.where(is_zero | is_escape, torch.zeros_like(sign_mant), sign_mant).to(torch.uint8)
    codes_pairs = codes.view(n, k // 2, 2)
    ex = (codes_pairs[:, :, 0] | (codes_pairs[:, :, 1] << 4)).contiguous()

    # Build sparse CSR escape table (rowptr [N+1], ecol [E], eval [E] float32).
    if is_escape.any():
        esc_rows, esc_cols = torch.where(is_escape)
        row_counts = torch.bincount(esc_rows, minlength=n)
        rowptr = torch.zeros(n + 1, dtype=torch.int32, device=dev)
        rowptr[1:] = torch.cumsum(row_counts, dim=0).to(torch.int32)
        ecol = esc_cols.to(torch.int32).contiguous()
        eval_fp32 = weight.contiguous()[esc_rows, esc_cols].to(torch.float32).contiguous()
    else:
        rowptr = torch.zeros(n + 1, dtype=torch.int32, device=dev)
        ecol = torch.empty(0, dtype=torch.int32, device=dev)
        eval_fp32 = torch.empty(0, dtype=torch.float32, device=dev)

    return sm.contiguous(), ex.contiguous(), exp_lut.contiguous(), rowptr, ecol, eval_fp32


def unpack_bf16(
    sm: torch.Tensor,
    ex: torch.Tensor,
    exp_lut: torch.Tensor,
    rowptr: torch.Tensor,
    ecol: torch.Tensor,
    eval_fp32: torch.Tensor,
) -> torch.Tensor:
    """Reconstruct the bit-exact BF16 weight ``[N, K]`` from p12 buffers."""
    n, k = sm.shape
    dev = sm.device
    if dev.type == "cpu":
        cpu_lib = _try_cpu_lib()
        if cpu_lib is not None:
            out = torch.empty((n, k), dtype=torch.bfloat16)
            has_esc = ecol.numel() > 0
            rc = cpu_lib[2](
                sm.contiguous().data_ptr(),
                ex.contiguous().data_ptr(),
                exp_lut.contiguous().data_ptr(),
                rowptr.contiguous().data_ptr() if has_esc else 0,
                ecol.contiguous().data_ptr() if has_esc else 0,
                eval_fp32.contiguous().data_ptr() if has_esc else 0,
                n,
                k,
                out.data_ptr(),
            )
            if rc == 0:
                return out

    if dev.type == "cuda":
        cuda_lib = _try_cuda_lib()
        if cuda_lib is not None:
            lut_lo, lut_hi = _lut_to_i64_pair(exp_lut)
            out = torch.empty((n, k), dtype=torch.bfloat16, device=dev)
            has_esc = ecol.numel() > 0
            stream_ptr = torch.cuda.current_stream(dev).cuda_stream
            with torch.cuda.device(dev):
                cuda_lib.unpack_bf16_u16(
                    sm.contiguous().data_ptr(),
                    ex.contiguous().data_ptr(),
                    rowptr.contiguous().data_ptr() if has_esc else 0,
                    ecol.contiguous().data_ptr() if has_esc else 0,
                    eval_fp32.contiguous().data_ptr() if has_esc else 0,
                    out.data_ptr(),
                    n,
                    k,
                    lut_lo,
                    lut_hi,
                    stream_ptr,
                )
            return out

    if dev.type == "mps":
        out_mps = mps_unpack_bf16(sm, ex, exp_lut, rowptr, ecol, eval_fp32)
        if out_mps is not None:
            return out_mps

    ex_i = ex.to(torch.int32)
    lo = ex_i & 0x0F
    hi = (ex_i >> 4) & 0x0F
    codes = torch.stack((lo, hi), dim=-1).view(n, k)

    lut_i = exp_lut.to(torch.int32)
    exp = lut_i[codes]
    sm_i = sm.to(torch.int32)
    sign = (sm_i & 0x80) << 8
    mant = sm_i & 0x7F
    bf16_u16 = torch.where(codes == 15, torch.zeros_like(sm_i), sign | (exp << 7) | mant).to(torch.uint16)
    out = bf16_u16.view(torch.bfloat16)

    if ecol.numel() > 0:
        counts = (rowptr[1:] - rowptr[:-1]).to(torch.int64)
        rows = torch.repeat_interleave(torch.arange(n, device=dev, dtype=torch.int64), counts)
        out[rows, ecol.to(torch.int64)] = eval_fp32.to(torch.bfloat16)
    return out


class P12Linear(nn.Module):
    """Drop-in lossless 12-bit BF16 replacement for ``torch.nn.Linear``."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        sm: torch.Tensor,
        ex: torch.Tensor,
        exp_lut: torch.Tensor,
        rowptr: torch.Tensor,
        ecol: torch.Tensor,
        eval_fp32: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.register_buffer("p12_sm", sm)
        self.register_buffer("p12_ex", ex)
        self.register_buffer("p12_lut", exp_lut)
        self.register_buffer("p12_rowptr", rowptr)
        self.register_buffer("p12_ecol", ecol)
        self.register_buffer("p12_eval", eval_fp32)
        self._lut_lo, self._lut_hi = _lut_to_i64_pair(exp_lut)
        self._has_esc = ecol.numel() > 0
        self._cuda_cache = None
        if bias is not None:
            self.bias = nn.Parameter(bias.detach().clone(), requires_grad=False)
        else:
            self.register_parameter("bias", None)

    @classmethod
    def from_linear(cls, linear: nn.Linear) -> "P12Linear":
        w = linear.weight.detach()
        if w.dtype != torch.bfloat16:
            w = w.to(torch.bfloat16)
        sm, ex, lut, rowptr, ecol, eval_fp32 = pack_bf16(w)
        return cls(
            in_features=linear.in_features,
            out_features=linear.out_features,
            sm=sm,
            ex=ex,
            exp_lut=lut,
            rowptr=rowptr,
            ecol=ecol,
            eval_fp32=eval_fp32,
            bias=linear.bias,
        )

    def bf16_bytes(self) -> int:
        return self.out_features * self.in_features * 2

    def p12_bytes(self) -> int:
        total = self.p12_sm.numel() + self.p12_ex.numel() + self.p12_lut.numel()
        if self.p12_ecol.numel() > 0:
            total += (self.p12_rowptr.numel() + self.p12_ecol.numel() + self.p12_eval.numel()) * 4
        return total

    def _apply(self, fn, recurse=True):
        self._cuda_cache = None
        orig_eval = self.p12_eval
        res = super()._apply(fn, recurse=recurse)
        if self.p12_eval.dtype != torch.float32:
            self.p12_eval = orig_eval.to(device=self.p12_eval.device, dtype=torch.float32)
        return res

    def _get_cuda_cache(self):
        cache = self._cuda_cache
        if cache is not None:
            return cache
        lib = _try_cuda_lib()
        if lib is None:
            return None
        dev = self.p12_sm.device
        dev_idx = dev.index if dev.index is not None else torch.cuda.current_device()
        has_esc = self.p12_ecol.numel() > 0
        cache = (
            lib,
            dev_idx,
            self.p12_sm.data_ptr(),
            self.p12_ex.data_ptr(),
            self.p12_rowptr.data_ptr() if has_esc else 0,
            self.p12_ecol.data_ptr() if has_esc else 0,
            self.p12_eval.data_ptr() if has_esc else 0,
        )
        self._cuda_cache = cache
        return cache

    def dequantize(self) -> torch.Tensor:
        if self.p12_sm.is_cuda:
            cache = self._get_cuda_cache()
            if cache is not None:
                lib, dev_idx, sm_p, ex_p, rp_p, ec_p, ev_p = cache
                out = torch.empty(
                    (self.out_features, self.in_features),
                    dtype=torch.bfloat16,
                    device=self.p12_sm.device,
                )
                prev_dev = torch.cuda.current_device()
                if prev_dev != dev_idx:
                    torch.cuda.set_device(dev_idx)
                try:
                    stream_ptr = torch.cuda.current_stream(dev_idx).cuda_stream
                    lib.unpack_bf16_u16(
                        sm_p, ex_p, rp_p, ec_p, ev_p,
                        out.data_ptr(),
                        self.out_features,
                        self.in_features,
                        self._lut_lo,
                        self._lut_hi,
                        stream_ptr,
                    )
                finally:
                    if prev_dev != dev_idx:
                        torch.cuda.set_device(prev_dev)
                return out
        return unpack_bf16(
            self.p12_sm,
            self.p12_ex,
            self.p12_lut,
            self.p12_rowptr,
            self.p12_ecol,
            self.p12_eval,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        orig_shape = x.shape
        x2d = x.reshape(-1, self.in_features)
        m = x2d.shape[0]

        # Fast path: native CUDA libp12_v2.so GEMV on decode (M <= 12) when available.
        if x2d.is_cuda and orig_dtype == torch.bfloat16 and 1 <= m <= 12:
            cache = self._get_cuda_cache()
            if cache is not None:
                lib, dev_idx, sm_p, ex_p, rp_p, ec_p, ev_p = cache
                out = torch.empty((m, self.out_features), dtype=torch.bfloat16, device=x2d.device)
                x_c = x2d if x2d.is_contiguous() else x2d.contiguous()
                prev_dev = torch.cuda.current_device()
                if prev_dev != dev_idx:
                    torch.cuda.set_device(dev_idx)
                try:
                    stream_ptr = torch.cuda.current_stream(dev_idx).cuda_stream
                    lib.gemv_p12_bf16(
                        sm_p, ex_p, rp_p, ec_p, ev_p,
                        x_c.data_ptr(),
                        out.data_ptr(),
                        m,
                        self.out_features,
                        self.in_features,
                        self._lut_lo,
                        self._lut_hi,
                        stream_ptr,
                    )
                finally:
                    if prev_dev != dev_idx:
                        torch.cuda.set_device(prev_dev)
                if self.bias is not None:
                    out = out + self.bias.to(out.dtype)
                return out.view(*orig_shape[:-1], self.out_features)

        # Fast path: native Apple Silicon Metal GEMV via torch.mps.compile_shader (M <= 8).
        if x2d.device.type == "mps" and orig_dtype == torch.bfloat16 and 1 <= m <= 8:
            out = mps_gemv_bf16(
                x2d,
                self.p12_sm,
                self.p12_ex,
                self.p12_lut,
                self.p12_rowptr,
                self.p12_ecol,
                self.p12_eval,
                self._has_esc,
            )
            if out is not None:
                if self.bias is not None:
                    out = out + self.bias.to(out.dtype)
                return out.view(*orig_shape[:-1], self.out_features)

        w = self.dequantize()
        if w.dtype != orig_dtype:
            w = w.to(orig_dtype)
        bias = self.bias.to(orig_dtype) if self.bias is not None else None
        out = F.linear(x2d, w, bias)
        return out.view(*orig_shape[:-1], self.out_features)

    def extra_repr(self) -> str:
        ratio = self.p12_bytes() / max(1, self.bf16_bytes())
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"bias={self.bias is not None}, escapes={self.p12_ecol.numel()}, "
            f"p12_ratio={ratio:.3f}"
        )


def fold_model(
    model: nn.Module,
    *,
    min_in_features: int = 16,
    min_elements: int = 0,
    exclude: Iterable[str] = (),
) -> FoldSummary:
    """Transparently replace eligible BF16 ``nn.Linear`` modules in-place with ``P12Linear``."""
    exclude_set = tuple(exclude)
    folded = 0
    skipped = 0
    bf16_bytes = 0
    p12_bytes = 0

    def _walk(parent: nn.Module, prefix: str) -> None:
        nonlocal folded, skipped, bf16_bytes, p12_bytes
        for name, child in list(parent.named_children()):
            full_name = f"{prefix}.{name}" if prefix else name
            if isinstance(child, nn.Linear):
                eligible = (
                    child.weight.dtype == torch.bfloat16
                    and child.in_features >= min_in_features
                    and child.in_features % 16 == 0
                    and child.weight.numel() >= min_elements
                    and not any(ex in full_name for ex in exclude_set)
                )
                if eligible:
                    p12 = P12Linear.from_linear(child)
                    setattr(parent, name, p12)
                    folded += 1
                    bf16_bytes += p12.bf16_bytes()
                    p12_bytes += p12.p12_bytes()
                else:
                    skipped += 1
            else:
                _walk(child, full_name)

    _walk(model, "")
    return FoldSummary(
        folded=folded,
        skipped=skipped,
        bf16_bytes=bf16_bytes,
        p12_bytes=p12_bytes,
    )
