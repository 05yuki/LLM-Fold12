"""12-bit exact lossless BF16 N-gram / PLE embedding packing and gather (CPU + CUDA).

Compresses unmodified BF16 N-gram embedding tables (e.g., Qwen4-35B-A3B 20B PLE,
160M rows x 128 dim = 38.15 GiB BF16 -> ~28.65 GiB p12, -24.9%, 0 bit mismatches)
on-the-fly during sharded checkpoint streaming without ever materializing the full
uncompressed BF16 table in RAM or VRAM.

Opt-in via YUZURI_1CAT_P12_PLE=1 (or automatically active when YUZURI_1CAT_P12_LINEAR=1
and YUZURI_1CAT_P12_PLE!=0).
"""
from __future__ import annotations

import ctypes
import os
import sys
from dataclasses import dataclass

try:
    import torch
except ImportError:
    torch = None  # type: ignore[assignment]

from yuzuri_1cat import _features, _finder, _libs, _seam

HOOK = "p12_ple"
_features.register(
    HOOK,
    optional=_features.OPT,
    group="sm70_bf16",
    what="12-bit exact BF16 N-gram / PLE embedding packing & bit-exact gather (CPU/CUDA)",
)

_LIB = None

_DTYPE_TO_CODE = (
    {
        torch.bfloat16: 0,
        torch.float16: 1,
        torch.float32: 2,
    }
    if torch is not None
    else {}
)
_CODE_TO_DTYPE = {v: k for k, v in _DTYPE_TO_CODE.items()}
_TABLES: dict[str, "P12PackedEmbeddingTable"] = {}
_OP_REGISTERED = False


def _ensure_custom_op() -> None:
    global _OP_REGISTERED
    if _OP_REGISTERED:
        return

    @torch.library.custom_op("p12::ple_gather", mutates_args=())
    def _p12_ple_gather_op(ids: torch.Tensor, layer_name: str, out_dtype_code: int) -> torch.Tensor:
        table = _TABLES[layer_name]
        return table.gather(ids, out_dtype=_CODE_TO_DTYPE[out_dtype_code])

    @_p12_ple_gather_op.register_fake
    def _p12_ple_gather_fake(ids: torch.Tensor, layer_name: str, out_dtype_code: int) -> torch.Tensor:
        table = _TABLES[layer_name]
        return ids.new_empty((*ids.shape, table.embedding_dim), dtype=_CODE_TO_DTYPE[out_dtype_code])

    _OP_REGISTERED = True


def _enabled() -> bool:
    v = os.environ.get("YUZURI_1CAT_P12_PLE")
    if v is not None:
        return v == "1"
    return (
        os.environ.get("YUZURI_1CAT_P12_LINEAR", "0") == "1"
        or os.environ.get("P12_LINEAR", "0") == "1"
    )


def _find_lib_path() -> str:
    path = _libs.find_lib("libp12_ple.so", ("YUZURI_1CAT_P12_PLE_LIB",))
    if path is not None:
        return path
    raise FileNotFoundError(
        "yuzuri-1cat: libp12_ple.so not found (run ./setup.sh or set YUZURI_1CAT_P12_PLE_LIB)"
    )


def _lib() -> ctypes.CDLL:
    global _LIB
    if _LIB is None:
        lib = ctypes.CDLL(_find_lib_path())
        lib.p12_ple_count_escapes_cpu.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.c_int32,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_int64),
        ]
        lib.p12_ple_count_escapes_cpu.restype = ctypes.c_int

        lib.p12_ple_pack_cpu.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.c_int32,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int64,
        ]
        lib.p12_ple_pack_cpu.restype = ctypes.c_int

        lib.p12_ple_gather_cpu.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.c_int32,
            ctypes.c_int64,
            ctypes.c_int32,
            ctypes.c_int64,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int32,
        ]
        lib.p12_ple_gather_cpu.restype = ctypes.c_int

        lib.p12_ple_gather_cuda.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.c_int32,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_void_p,
        ]
        lib.p12_ple_gather_cuda.restype = ctypes.c_int

        lib.p12_ple_host_to_device_ptr.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint64),
        ]
        lib.p12_ple_host_to_device_ptr.restype = ctypes.c_int

        lib.p12_ple_gather_multishard_cuda.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.c_int32,
            ctypes.c_int64,
            ctypes.c_int32,
            ctypes.c_int64,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_void_p,
        ]
        lib.p12_ple_gather_multishard_cuda.restype = ctypes.c_int
        _LIB = lib
    return _LIB


@dataclass
class P12EmbeddingShard:
    rows: int
    dim: int
    sm: torch.Tensor
    ex: torch.Tensor
    exp_lut: torch.Tensor
    esc_bitmap: torch.Tensor
    esc_row: torch.Tensor
    esc_col: torch.Tensor
    esc_val: torch.Tensor

    @property
    def nnz(self) -> int:
        return int(self.esc_row.numel())

    @property
    def packed_bytes(self) -> int:
        return (
            self.sm.numel()
            + self.ex.numel()
            + self.exp_lut.numel()
            + self.esc_bitmap.numel()
            + self.esc_row.numel() * 4
            + self.esc_col.numel() * 2
            + self.esc_val.numel() * 2
        )

    @property
    def raw_bf16_bytes(self) -> int:
        return self.rows * self.dim * 2

    def pin_memory(self) -> "P12EmbeddingShard":
        if self.sm.is_pinned():
            return self
        return P12EmbeddingShard(
            rows=self.rows,
            dim=self.dim,
            sm=self.sm.pin_memory(),
            ex=self.ex.pin_memory(),
            exp_lut=self.exp_lut.cpu().contiguous(),
            esc_bitmap=self.esc_bitmap.pin_memory(),
            esc_row=self.esc_row.pin_memory() if self.nnz > 0 else self.esc_row,
            esc_col=self.esc_col.pin_memory() if self.nnz > 0 else self.esc_col,
            esc_val=self.esc_val.pin_memory() if self.nnz > 0 else self.esc_val,
        )

    def to(self, device: torch.device | str) -> "P12EmbeddingShard":
        dev = torch.device(device)
        return P12EmbeddingShard(
            rows=self.rows,
            dim=self.dim,
            sm=self.sm.to(dev),
            ex=self.ex.to(dev),
            exp_lut=self.exp_lut.cpu().contiguous(),
            esc_bitmap=self.esc_bitmap.to(dev),
            esc_row=self.esc_row.to(dev),
            esc_col=self.esc_col.to(dev),
            esc_val=self.esc_val.to(dev),
        )


def pack_bf16_embedding_cpu(weight_bf16: torch.Tensor) -> P12EmbeddingShard:
    """Pack a contiguous CPU BF16 [rows, D] tensor into bit-exact 12-bit p12 planes."""
    if weight_bf16.dtype != torch.bfloat16:
        raise ValueError(f"p12_ple requires torch.bfloat16, got {weight_bf16.dtype}")
    if weight_bf16.ndim != 2:
        raise ValueError(f"p12_ple requires 2D [rows, D] tensor, got shape {tuple(weight_bf16.shape)}")
    rows, dim = int(weight_bf16.shape[0]), int(weight_bf16.shape[1])
    if dim <= 0 or (dim % 4) != 0:
        raise ValueError(f"p12_ple requires dim % 4 == 0, got dim={dim}")

    src = weight_bf16.detach().to("cpu", non_blocking=False).contiguous()
    lib = _lib()

    exp_lut = torch.empty(16, dtype=torch.uint8, device="cpu")
    nnz_c = ctypes.c_int64(0)
    rc = lib.p12_ple_count_escapes_cpu(
        src.data_ptr(),
        rows,
        dim,
        exp_lut.data_ptr(),
        ctypes.byref(nnz_c),
    )
    if rc != 0:
        raise RuntimeError(f"p12_ple_count_escapes_cpu failed with rc={rc}")

    nnz = int(nnz_c.value)
    sm = torch.empty((rows, dim), dtype=torch.uint8, device="cpu")
    ex = torch.empty((rows, dim // 2), dtype=torch.uint8, device="cpu")
    esc_bitmap = torch.empty((rows + 7) // 8, dtype=torch.uint8, device="cpu")
    esc_row = torch.empty(nnz, dtype=torch.int32, device="cpu")
    esc_col = torch.empty(nnz, dtype=torch.uint16, device="cpu")
    esc_val = torch.empty(nnz, dtype=torch.uint16, device="cpu")

    rc = lib.p12_ple_pack_cpu(
        src.data_ptr(),
        rows,
        dim,
        exp_lut.data_ptr(),
        sm.data_ptr(),
        ex.data_ptr(),
        esc_bitmap.data_ptr(),
        esc_row.data_ptr() if nnz > 0 else 0,
        esc_col.data_ptr() if nnz > 0 else 0,
        esc_val.data_ptr() if nnz > 0 else 0,
        nnz,
    )
    if rc != 0:
        raise RuntimeError(f"p12_ple_pack_cpu failed with rc={rc}")

    return P12EmbeddingShard(
        rows=rows,
        dim=dim,
        sm=sm,
        ex=ex,
        exp_lut=exp_lut,
        esc_bitmap=esc_bitmap,
        esc_row=esc_row,
        esc_col=esc_col,
        esc_val=esc_val,
    )


class P12PackedEmbeddingTable:
    """Sharded or single-table 12-bit BF16 embedding table with streaming shard pack."""

    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        num_shards: int = 1,
        shard_size: int | None = None,
        tp_start: int = 0,
        tp_end: int | None = None,
        output_dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        self.num_embeddings = int(num_embeddings)
        self.embedding_dim = int(embedding_dim)
        self.num_shards = int(num_shards)
        self.shard_size = (
            int(shard_size)
            if shard_size is not None
            else (self.num_embeddings + self.num_shards - 1) // self.num_shards
        )
        self.tp_start = int(tp_start)
        self.tp_end = int(tp_end) if tp_end is not None else self.num_embeddings
        self.output_dtype = output_dtype
        self.shards: list[P12EmbeddingShard | None] = [None] * self.num_shards
        self._ptr_cache_dirty = True
        self._ptr_arrays = None
        self._uva_dev_tensors = None
        self._uva_device = None

    def load_shard(
        self,
        shard_index: int,
        loaded_weight: torch.Tensor,
        checkpoint_start: int | None = None,
        tp_start: int | None = None,
        tp_end: int | None = None,
    ) -> bool:
        """Pack the overlap of `loaded_weight` with [tp_start, tp_end) into shard `shard_index`."""
        if tp_start is not None:
            self.tp_start = int(tp_start)
        if tp_end is not None:
            self.tp_end = int(tp_end)
        if checkpoint_start is None:
            checkpoint_start = shard_index * self.shard_size

        shard_rows = int(loaded_weight.shape[0])
        lo = max(checkpoint_start, self.tp_start)
        hi = min(checkpoint_start + shard_rows, self.tp_end)
        if hi <= lo:
            self.shards[shard_index] = None
            self._ptr_cache_dirty = True
            return False

        sub = loaded_weight[lo - checkpoint_start : hi - checkpoint_start]
        self.shards[shard_index] = pack_bf16_embedding_cpu(sub)
        self._ptr_cache_dirty = True
        return True

    def _ensure_ptr_cache(self):
        if not self._ptr_cache_dirty and self._ptr_arrays is not None:
            return self._ptr_arrays
        n = self.num_shards
        sm_ptrs = (ctypes.c_void_p * n)()
        ex_ptrs = (ctypes.c_void_p * n)()
        lut_ptrs = (ctypes.c_void_p * n)()
        bmp_ptrs = (ctypes.c_void_p * n)()
        erow_ptrs = (ctypes.c_void_p * n)()
        ecol_ptrs = (ctypes.c_void_p * n)()
        eval_ptrs = (ctypes.c_void_p * n)()
        nnz_arr = (ctypes.c_int64 * n)()
        rows_arr = (ctypes.c_int64 * n)()

        for i, sh in enumerate(self.shards):
            if sh is None:
                sm_ptrs[i] = 0
                ex_ptrs[i] = 0
                lut_ptrs[i] = 0
                bmp_ptrs[i] = 0
                erow_ptrs[i] = 0
                ecol_ptrs[i] = 0
                eval_ptrs[i] = 0
                nnz_arr[i] = 0
                rows_arr[i] = 0
            else:
                sm_ptrs[i] = sh.sm.data_ptr()
                ex_ptrs[i] = sh.ex.data_ptr()
                lut_ptrs[i] = sh.exp_lut.data_ptr()
                bmp_ptrs[i] = sh.esc_bitmap.data_ptr()
                erow_ptrs[i] = sh.esc_row.data_ptr() if sh.nnz > 0 else 0
                ecol_ptrs[i] = sh.esc_col.data_ptr() if sh.nnz > 0 else 0
                eval_ptrs[i] = sh.esc_val.data_ptr() if sh.nnz > 0 else 0
                nnz_arr[i] = sh.nnz
                rows_arr[i] = sh.rows

        self._ptr_arrays = (
            sm_ptrs,
            ex_ptrs,
            lut_ptrs,
            bmp_ptrs,
            erow_ptrs,
            ecol_ptrs,
            eval_ptrs,
            nnz_arr,
            rows_arr,
        )
        self._ptr_cache_dirty = False
        return self._ptr_arrays

    def prepare_cuda_uva(self, device: torch.device | int | str = "cuda") -> None:
        """Pin loaded shards in host memory and build GPU UVA pointer table (CUDA-graph safe)."""
        dev = torch.device(f"cuda:{device}" if isinstance(device, int) else device)
        lib = _lib()
        n = self.num_shards

        def _dptr(t: torch.Tensor | None) -> int:
            if t is None or t.numel() == 0:
                return 0
            if t.is_cuda:
                return int(t.data_ptr())
            out = ctypes.c_uint64(0)
            lib.p12_ple_host_to_device_ptr(ctypes.c_void_p(t.data_ptr()), ctypes.byref(out))
            return int(out.value)

        sm_l, ex_l, lo_l, hi_l = [], [], [], []
        bmp_l, er_l, ec_l, ev_l, nnz_l, rows_l = [], [], [], [], [], []
        for i, sh in enumerate(self.shards):
            if sh is None:
                sm_l.append(0); ex_l.append(0); lo_l.append(0); hi_l.append(0)
                bmp_l.append(0); er_l.append(0); ec_l.append(0); ev_l.append(0)
                nnz_l.append(0); rows_l.append(0)
            else:
                if not sh.sm.is_cuda and not sh.sm.is_pinned():
                    # Cold (uncached) shards: pack into one exact-size pinned slab to avoid
                    # CachingHostAllocator power-of-2 rounding across shards.
                    from yuzuri_1cat import _p12_cache
                    need_idxs = [
                        j for j, s in enumerate(self.shards)
                        if s is not None and not s.sm.is_cuda and not s.sm.is_pinned()
                    ]
                    fields = ("sm", "ex", "esc_bitmap", "esc_row", "esc_col", "esc_val")
                    align = 256
                    off = 0
                    plan = []
                    for j in need_idxs:
                        sj = self.shards[j]
                        for fn in fields:
                            t = getattr(sj, fn)
                            if t.numel() > 0:
                                nb = t.numel() * t.element_size()
                                plan.append((j, fn, t, off, nb))
                                off = (off + nb + align - 1) & ~(align - 1)
                    if off > 0:
                        slab = torch.empty(off, dtype=torch.uint8, device="cpu")
                        views: dict[tuple[int, str], torch.Tensor] = {}
                        for j, fn, t, o, nb in plan:
                            v = slab[o : o + nb].view(t.dtype).view(t.shape)
                            v.copy_(t)
                            views[(j, fn)] = v
                        if _p12_cache.pin_exact_host_slab(slab):
                            for j in need_idxs:
                                sj = self.shards[j]
                                self.shards[j] = P12EmbeddingShard(
                                    rows=sj.rows,
                                    dim=sj.dim,
                                    sm=views.get((j, "sm"), sj.sm),
                                    ex=views.get((j, "ex"), sj.ex),
                                    exp_lut=sj.exp_lut.cpu().contiguous(),
                                    esc_bitmap=views.get((j, "esc_bitmap"), sj.esc_bitmap),
                                    esc_row=views.get((j, "esc_row"), sj.esc_row),
                                    esc_col=views.get((j, "esc_col"), sj.esc_col),
                                    esc_val=views.get((j, "esc_val"), sj.esc_val),
                                )
                            sh = self.shards[i]
                        else:
                            sh = sh.pin_memory()
                            self.shards[i] = sh
                sm_l.append(_dptr(sh.sm))
                ex_l.append(_dptr(sh.ex))
                lut_bytes = bytes(sh.exp_lut.cpu().tolist())
                lo_l.append(int.from_bytes(lut_bytes[:8], "little", signed=False))
                hi_l.append(int.from_bytes(lut_bytes[8:16], "little", signed=False))
                bmp_l.append(_dptr(sh.esc_bitmap))
                er_l.append(_dptr(sh.esc_row) if sh.nnz > 0 else 0)
                ec_l.append(_dptr(sh.esc_col) if sh.nnz > 0 else 0)
                ev_l.append(_dptr(sh.esc_val) if sh.nnz > 0 else 0)
                nnz_l.append(sh.nnz)
                rows_l.append(sh.rows)

        def _u64_dev(vals: list[int]) -> torch.Tensor:
            # Store uint64 bit patterns in int64 tensor
            signed = [v if v < (1 << 63) else v - (1 << 64) for v in vals]
            return torch.tensor(signed, dtype=torch.int64, device=dev)

        self._uva_dev_tensors = (
            _u64_dev(sm_l),
            _u64_dev(ex_l),
            _u64_dev(lo_l),
            _u64_dev(hi_l),
            _u64_dev(bmp_l),
            _u64_dev(er_l),
            _u64_dev(ec_l),
            _u64_dev(ev_l),
            torch.tensor(nnz_l, dtype=torch.int64, device=dev),
            torch.tensor(rows_l, dtype=torch.int64, device=dev),
        )
        self._uva_device = dev
        self._ptr_cache_dirty = True

    def to_cuda(self, device: torch.device | str = "cuda") -> None:
        """Move single-shard table planes to CUDA for direct GPU gather."""
        if self.num_shards != 1 or self.shards[0] is None:
            raise ValueError("to_cuda() is supported for loaded single-shard tables")
        self.shards[0] = self.shards[0].to(device)
        self._ptr_cache_dirty = True

    def gather(
        self,
        ids: torch.Tensor,
        out: torch.Tensor | None = None,
        out_dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        """Gather rows for `ids` (any shape) and unpack to exact BF16/FP16/FP32."""
        orig_shape = ids.shape
        flat_ids = ids.reshape(-1)
        if flat_ids.dtype != torch.int64:
            flat_ids = flat_ids.to(torch.int64)
        num_ids = int(flat_ids.numel())

        if out is not None:
            dtype = out.dtype
            target_device = out.device
            out_flat = out.reshape(num_ids, self.embedding_dim)
        else:
            dtype = out_dtype or self.output_dtype
            target_device = ids.device
            out = torch.empty(
                (*orig_shape, self.embedding_dim),
                dtype=dtype,
                device=target_device,
            )
            out_flat = out.reshape(num_ids, self.embedding_dim)

        if dtype not in _DTYPE_TO_CODE:
            raise ValueError(f"p12_ple unsupported output dtype: {dtype}")
        dtype_code = _DTYPE_TO_CODE[dtype]

        if num_ids == 0:
            return out

        if (
            self._uva_dev_tensors is not None
            and flat_ids.is_cuda
            and out_flat.is_cuda
        ):
            if not flat_ids.is_contiguous():
                flat_ids = flat_ids.contiguous()
            need_copy = not out_flat.is_contiguous()
            dst = torch.empty_like(out_flat, memory_format=torch.contiguous_format) if need_copy else out_flat
            stream_ptr = torch.cuda.current_stream(dst.device).cuda_stream
            (
                sm_d, ex_d, lo_d, hi_d, bmp_d, er_d, ec_d, ev_d, nnz_d, rows_d
            ) = self._uva_dev_tensors
            rc = _lib().p12_ple_gather_multishard_cuda(
                flat_ids.data_ptr(),
                num_ids,
                self.embedding_dim,
                self.shard_size,
                self.num_shards,
                self.tp_start,
                sm_d.data_ptr(),
                ex_d.data_ptr(),
                lo_d.data_ptr(),
                hi_d.data_ptr(),
                bmp_d.data_ptr(),
                er_d.data_ptr(),
                ec_d.data_ptr(),
                ev_d.data_ptr(),
                nnz_d.data_ptr(),
                rows_d.data_ptr(),
                dst.data_ptr(),
                dtype_code,
                stream_ptr,
            )
            if rc != 0:
                raise RuntimeError(f"p12_ple_gather_multishard_cuda failed with rc={rc}")
            if need_copy:
                out_flat.copy_(dst)
            return out

        if (
            self.num_shards == 1
            and self.shards[0] is not None
            and self.shards[0].sm.is_cuda
            and flat_ids.is_cuda
            and out_flat.is_cuda
        ):
            sh = self.shards[0]
            if not flat_ids.is_contiguous():
                flat_ids = flat_ids.contiguous()
            need_copy = not out_flat.is_contiguous()
            dst = torch.empty_like(out_flat, memory_format=torch.contiguous_format) if need_copy else out_flat
            stream_ptr = torch.cuda.current_stream(dst.device).cuda_stream
            rc = _lib().p12_ple_gather_cuda(
                flat_ids.data_ptr(),
                num_ids,
                self.embedding_dim,
                sh.sm.data_ptr(),
                sh.ex.data_ptr(),
                sh.exp_lut.data_ptr(),
                sh.esc_bitmap.data_ptr(),
                sh.esc_row.data_ptr() if sh.nnz > 0 else 0,
                sh.esc_col.data_ptr() if sh.nnz > 0 else 0,
                sh.esc_val.data_ptr() if sh.nnz > 0 else 0,
                sh.nnz,
                sh.rows,
                dst.data_ptr(),
                dtype_code,
                stream_ptr,
            )
            if rc != 0:
                raise RuntimeError(f"p12_ple_gather_cuda failed with rc={rc}")
            if need_copy:
                out_flat.copy_(dst)
            return out

        ids_cpu = flat_ids.detach().to("cpu", non_blocking=False).contiguous()
        if out_flat.device.type == "cpu" and out_flat.is_contiguous():
            dst_cpu = out_flat
            copy_back = False
        else:
            dst_cpu = torch.empty((num_ids, self.embedding_dim), dtype=dtype, device="cpu")
            copy_back = True

        (
            sm_ptrs,
            ex_ptrs,
            lut_ptrs,
            bmp_ptrs,
            erow_ptrs,
            ecol_ptrs,
            eval_ptrs,
            nnz_arr,
            rows_arr,
        ) = self._ensure_ptr_cache()

        rc = _lib().p12_ple_gather_cpu(
            ids_cpu.data_ptr(),
            num_ids,
            self.embedding_dim,
            self.shard_size,
            self.num_shards,
            self.tp_start,
            ctypes.cast(sm_ptrs, ctypes.c_void_p),
            ctypes.cast(ex_ptrs, ctypes.c_void_p),
            ctypes.cast(lut_ptrs, ctypes.c_void_p),
            ctypes.cast(bmp_ptrs, ctypes.c_void_p),
            ctypes.cast(erow_ptrs, ctypes.c_void_p),
            ctypes.cast(ecol_ptrs, ctypes.c_void_p),
            ctypes.cast(eval_ptrs, ctypes.c_void_p),
            ctypes.cast(nnz_arr, ctypes.c_void_p),
            ctypes.cast(rows_arr, ctypes.c_void_p),
            dst_cpu.data_ptr(),
            dtype_code,
        )
        if rc != 0:
            raise RuntimeError(f"p12_ple_gather_cpu failed with rc={rc}")
        if copy_back:
            out_flat.copy_(dst_cpu, non_blocking=True)
        return out


    def save_cache(self, cache_name: str) -> bool:
        from yuzuri_1cat import _p12_cache

        if _p12_cache.cache_dir() is None:
            return False
        tensors: dict[str, torch.Tensor | None] = {}
        shard_meta: list[dict] = []
        for idx, sh in enumerate(self.shards):
            if sh is None:
                continue
            shard_meta.append({"idx": idx, "rows": sh.rows, "dim": sh.dim})
            for fn in ("sm", "ex", "exp_lut", "esc_bitmap", "esc_row", "esc_col", "esc_val"):
                tensors[f"s{idx}_{fn}"] = getattr(sh, fn)
        meta = {
            "num_embeddings": self.num_embeddings,
            "embedding_dim": self.embedding_dim,
            "num_shards": self.num_shards,
            "shard_size": self.shard_size,
            "shards": shard_meta,
        }
        return _p12_cache.save_tensors(cache_name, tensors, meta)

    def load_cache(self, cache_name: str, *, pin_memory: bool = True) -> bool:
        from yuzuri_1cat import _p12_cache

        loaded = _p12_cache.load_tensors(cache_name, pin_memory=pin_memory)
        if loaded is None:
            return False
        tensors, meta = loaded
        if (
            int(meta.get("num_embeddings", -1)) != self.num_embeddings
            or int(meta.get("embedding_dim", -1)) != self.embedding_dim
            or int(meta.get("num_shards", -1)) != self.num_shards
            or int(meta.get("shard_size", -1)) != self.shard_size
        ):
            return False
        for sm in meta.get("shards", []):
            idx = int(sm["idx"])
            self.shards[idx] = P12EmbeddingShard(
                rows=int(sm["rows"]),
                dim=int(sm["dim"]),
                sm=tensors[f"s{idx}_sm"],
                ex=tensors[f"s{idx}_ex"],
                exp_lut=tensors[f"s{idx}_exp_lut"],
                esc_bitmap=tensors[f"s{idx}_esc_bitmap"],
                esc_row=tensors[f"s{idx}_esc_row"],
                esc_col=tensors[f"s{idx}_esc_col"],
                esc_val=tensors[f"s{idx}_esc_val"],
            )
        self._ptr_cache_valid = False
        return True

    def stats(self) -> dict[str, int | float]:
        loaded = [s for s in self.shards if s is not None]
        raw = sum(s.raw_bf16_bytes for s in loaded)
        packed = sum(s.packed_bytes for s in loaded)
        esc = sum(s.nnz for s in loaded)
        rows = sum(s.rows for s in loaded)
        return {
            "shards_loaded": len(loaded),
            "shards_total": self.num_shards,
            "rows": rows,
            "raw_bf16_bytes": raw,
            "packed_bytes": packed,
            "saved_pct": (1.0 - packed / raw) * 100.0 if raw > 0 else 0.0,
            "escapes": esc,
        }


def _hook_ple_layer(m) -> None:
    if not _enabled():
        return
    cls = getattr(m, "Qwen4ExpNGramEmbedding", None)
    if cls is None or getattr(cls, "_yuzuri_p12_ple_hooked", False):
        return
    _lib()
    cls._yuzuri_p12_ple_hooked = True

    def _make_init(orig):
        def __init__(self, *args, **kwargs):
            orig_vpe = m.VocabParallelEmbedding
            captured = []

            def _meta_vpe(*v_args, **v_kwargs):
                qm = v_kwargs.get("quant_method", None)
                if qm is None:
                    with torch.device("meta"):
                        emb = orig_vpe(*v_args, **v_kwargs)
                    captured.append(emb)
                    return emb
                return orig_vpe(*v_args, **v_kwargs)

            orig_pinned_fn = getattr(m, "_should_use_pinned_host_ple", None)
            m.VocabParallelEmbedding = _meta_vpe
            if orig_pinned_fn is not None:
                m._should_use_pinned_host_ple = lambda *_a, **_k: False
            try:
                orig(self, *args, **kwargs)
            finally:
                m.VocabParallelEmbedding = orig_vpe
                if orig_pinned_fn is not None:
                    m._should_use_pinned_host_ple = orig_pinned_fn

            self._p12_ple_table = None
            emb = getattr(self, "ngram_embedding", None)
            if (
                captured
                and emb is captured[0]
                and not getattr(self, "_packed_gguf", False)
                and not getattr(self, "_file_backed_shards", False)
            ):
                params_dtype = getattr(emb, "params_dtype", None) or torch.bfloat16
                empty_cpu = torch.empty((0, emb.embedding_dim), dtype=params_dtype, device="cpu")
                try:
                    from vllm.model_executor.parameter import ModelWeightParameter

                    placeholder = ModelWeightParameter(
                        data=empty_cpu,
                        input_dim=1,
                        output_dim=0,
                        weight_loader=emb.weight_loader,
                    )
                except Exception:
                    placeholder = torch.nn.Parameter(empty_cpu, requires_grad=False)
                    placeholder.weight_loader = emb.weight_loader
                placeholder._vllm_keep_on_cpu = True
                emb.weight = placeholder

                shard_size = (
                    emb.org_vocab_size + self.split_ngram_parts - 1
                ) // self.split_ngram_parts
                _ensure_custom_op()
                self._p12_ple_table = P12PackedEmbeddingTable(
                    num_embeddings=emb.org_vocab_size,
                    embedding_dim=emb.embedding_dim,
                    num_shards=self.split_ngram_parts,
                    shard_size=shard_size,
                    tp_start=emb.shard_indices.org_vocab_start_index,
                    tp_end=emb.shard_indices.org_vocab_end_index,
                    output_dtype=params_dtype,
                )
                _TABLES[self.layer_name] = self._p12_ple_table

        return __init__

    def _make_load_weights(orig):
        def load_weights(self, weights):
            table: P12PackedEmbeddingTable | None = getattr(self, "_p12_ple_table", None)
            if table is None:
                return orig(self, weights)

            from yuzuri_1cat import _p12_cache
            shard_prefix = getattr(m, "PLE_SHARD_PREFIX", "ngram_embedding.shard_")
            emb = self.ngram_embedding
            tp_start = int(emb.shard_indices.org_vocab_start_index)
            tp_end = int(emb.shard_indices.org_vocab_end_index)
            cache_key = f"ple_s{tp_start}_e{tp_end}_d{table.embedding_dim}"
            cache_hit = getattr(table, "_p12_cache_hit", False)
            if not cache_hit and _p12_cache.has_cache(cache_key):
                if table.load_cache(cache_key, pin_memory=True):
                    table._p12_cache_hit = True
                    cache_hit = True
                    print(f"[yuzuri-1cat:p12_ple] loaded pre-packed cache {cache_key}", file=sys.stderr, flush=True)

            passthrough = []
            packed_any = cache_hit and not getattr(table, "_p12_cache_announced", False)
            if cache_hit:
                table._p12_cache_announced = True

            for name, loaded_weight in weights:
                if name.startswith(shard_prefix) and name.endswith(".weight"):
                    shard_text = name[len(shard_prefix) : -len(".weight")]
                    if shard_text.isdigit() and loaded_weight.dtype == torch.bfloat16:
                        if cache_hit:
                            continue
                        shard_index = int(shard_text)
                        checkpoint_start = shard_index * table.shard_size
                        table.load_shard(
                            shard_index=shard_index,
                            loaded_weight=loaded_weight,
                            checkpoint_start=checkpoint_start,
                            tp_start=tp_start,
                            tp_end=tp_end,
                        )
                        packed_any = True
                        continue
                passthrough.append((name, loaded_weight))

            if packed_any and not cache_hit and _p12_cache.cache_dir() is not None:
                expected_shards = max(1, (tp_end - tp_start + table.shard_size - 1) // table.shard_size)
                if table.stats()["shards_loaded"] >= expected_shards and not getattr(table, "_p12_cache_saved", False):
                    if table.save_cache(cache_key):
                        table._p12_cache_saved = True
                        print(f"[yuzuri-1cat:p12_ple] saved pre-packed cache {cache_key}", file=sys.stderr, flush=True)

            loaded = orig(self, passthrough)
            if packed_any:
                loaded.add("ngram_embedding.weight")
                uva_note = ""
                if not m.is_offload_process() and torch.cuda.is_available():
                    try:
                        table.prepare_cuda_uva(torch.cuda.current_device())
                        uva_note = ", uva=pinned"
                    except Exception as exc:
                        uva_note = f", uva=off({exc})"
                st = table.stats()
                print(
                    f"[yuzuri-1cat:p12_ple] packed {st['shards_loaded']}/{st['shards_total']} shards "
                    f"({st['rows']:,} rows): {st['raw_bf16_bytes'] / (1 << 30):.2f} GiB -> "
                    f"{st['packed_bytes'] / (1 << 30):.2f} GiB (-{st['saved_pct']:.1f}%, "
                    f"esc={st['escapes']:,}{uva_note})",
                    file=sys.stderr,
                    flush=True,
                )
            return loaded

        return load_weights

    def _make_forward_impl(orig):
        def forward_impl(
            self,
            hidden_states,
            input_ids,
            query_start_loc,
            ngram_context,
            output_buffer=None,
        ):
            table: P12PackedEmbeddingTable | None = getattr(self, "_p12_ple_table", None)
            if table is None:
                return orig(
                    self,
                    hidden_states,
                    input_ids,
                    query_start_loc,
                    ngram_context,
                    output_buffer=output_buffer,
                )

            input_ids = input_ids.reshape(-1)
            num_tokens = input_ids.shape[0]
            if m.is_offload_process():
                ngram_ids = self.compute_ngram_ids(
                    input_ids,
                    query_start_loc,
                    ngram_context,
                )
            else:
                ngram_ids = input_ids.new_empty(
                    (num_tokens, self.ngram_heads),
                    dtype=torch.long,
                )
                torch.ops.vllm.qwen4_exp_compute_ple_ngram_ids(
                    input_ids,
                    query_start_loc,
                    ngram_context,
                    ngram_ids,
                    self.layer_name,
                )

            if output_buffer is not None:
                output = output_buffer[:num_tokens, : self.embedding_dim]
                table.gather(
                    ngram_ids.reshape(-1),
                    out=output.reshape(-1, self.head_dim),
                )
                return output

            emb = self.ngram_embedding
            dtype_code = _DTYPE_TO_CODE[hidden_states.dtype]
            if emb.tp_size > 1:
                masked_input, input_mask = m.get_masked_input_and_mask(
                    ngram_ids,
                    emb.shard_indices.org_vocab_start_index,
                    emb.shard_indices.org_vocab_end_index,
                    emb.shard_indices.num_org_vocab_padding,
                    emb.shard_indices.added_vocab_start_index,
                    emb.shard_indices.added_vocab_end_index,
                )
                out = torch.ops.p12.ple_gather(masked_input.long(), self.layer_name, dtype_code)
                out.masked_fill_(input_mask.unsqueeze(-1), 0)
                out = m.tensor_model_parallel_all_reduce(out)
            else:
                out = torch.ops.p12.ple_gather(ngram_ids.long(), self.layer_name, dtype_code)
            return out.flatten(-2)

        return forward_impl

    _seam.wrap(cls, "__init__", ["self", "..."], _make_init)
    _seam.wrap(cls, "load_weights", ["self", "weights"], _make_load_weights)
    _seam.wrap(cls, "forward_impl", ["self", "hidden_states", "input_ids", "..."], _make_forward_impl)


_finder.after_import(
    "vllm.models.qwen4_exp.nvidia.ple_layer",
    _hook_ple_layer,
    hook_name=HOOK,
)
