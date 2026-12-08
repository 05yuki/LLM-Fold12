"""Per-layer 4-token-span QSA GPU hot cache and C++ CUDA bridge loader."""
import os

from yuzuri_1cat.hooks.cpu_overflow._shm_p12 import (
    _STATE,
    _cpu_ovf_p12_enabled,
    _overflow_bytes,
    _p12_ovf_tok_bytes,
    _read_cpu_overflow_blocks,
    _stage_cpu_overflow_blocks_to_gpu,
    _sync_shm_write_py,
    _write_cpu_overflow_slots,
    logger,
)

# ---- Seam 6: Qwen4Exp QSA sparse overflow (zero overhead when GPU-resident) ----

_QSA_STAGE_CACHE: dict = {}
_QSA_SPAN_LIB = None
_QSA_SPAN_LIB_TRIED = False
_QSA_SPAN_CACHE: dict = {}
_QSA_SPAN_GPU_STAGE: dict = {}
_QSA_SPAN_PIN_RING: dict = {}
_QSA_PROF = {"n": 0, "idx_ms": 0.0, "wr_ms": 0.0, "step_ms": 0.0, "attn_ms": 0.0, "cmiss": 0, "gmiss": 0, "fb": 0, "nq_sum": 0}


def _load_qsa_span_lib():
    global _QSA_SPAN_LIB, _QSA_SPAN_LIB_TRIED
    if _QSA_SPAN_LIB_TRIED:
        return _QSA_SPAN_LIB
    _QSA_SPAN_LIB_TRIED = True
    try:
        import ctypes
        from yuzuri_1cat import _libs
        path = _libs.find_lib("libp12_kv.so", ("YUZURI_1CAT_P12_KV_LIB",))
        if not path:
            return None
        lib = ctypes.CDLL(path)
        if not hasattr(lib, "p12_qsa_span_cache_step"):
            return None
        c_vp = ctypes.c_void_p
        c_i = ctypes.c_int
        c_u32 = ctypes.c_uint32
        c_sz = ctypes.c_size_t
        lib.p12_qsa_span_invalidate.argtypes = [c_vp, c_i, c_i, c_i, c_vp, c_vp]
        lib.p12_qsa_span_invalidate.restype = None
        lib.p12_qsa_span_cache_step.argtypes = [
            c_vp, c_vp, c_i, c_i, c_i, c_i, c_i, c_i,
            c_vp, c_vp, c_vp, c_u32, c_vp,
            c_vp, c_sz, c_sz, c_sz,
            c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp,
        ]
        lib.p12_qsa_span_cache_step.restype = c_i
        lib.p12_qsa_span_scatter_cuda.argtypes = [
            c_vp, c_vp, c_vp, c_vp, c_i, c_i, c_sz, c_sz, c_sz, c_vp,
        ]
        lib.p12_qsa_span_scatter_cuda.restype = c_i
        lib.p12_qsa_span_copy_gpu_cuda.argtypes = [
            c_vp, c_vp, c_vp, c_vp, c_i, c_i, c_sz, c_sz, c_sz, c_vp,
        ]
        lib.p12_qsa_span_copy_gpu_cuda.restype = c_i
        c_i64 = ctypes.c_int64
        if hasattr(lib, "p12_qsa_decode_step_bt"):
            lib.p12_qsa_decode_step_bt.argtypes = [
                c_vp, c_vp, c_vp, c_i,
                c_vp, c_i, c_i,
                c_vp, c_i, c_i, c_i, c_vp,
                c_i, c_i, c_i, c_i, c_i, c_i, c_i, c_i,
                c_vp, c_vp, c_vp, c_u32, c_vp,
                c_vp, c_sz, c_sz, c_sz, c_sz,
                c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp,
            ]
            lib.p12_qsa_decode_step_bt.restype = c_i
        if hasattr(lib, "p12_qsa_write_gpu_slots_cuda"):
            lib.p12_qsa_write_gpu_slots_cuda.argtypes = [
                c_vp, c_vp, c_vp, c_vp, c_i, c_i64, c_i, c_sz, c_sz, c_sz, c_vp,
            ]
            lib.p12_qsa_write_gpu_slots_cuda.restype = c_i
        if hasattr(lib, "p12_qsa_span_update_cuda"):
            lib.p12_qsa_span_update_cuda.argtypes = [
                c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_i, c_i, c_i, c_sz, c_sz, c_sz, c_vp,
            ]
            lib.p12_qsa_span_update_cuda.restype = c_i
        if hasattr(lib, "p12_qsa_span_cache_step_direct"):
            lib.p12_qsa_span_cache_step_direct.argtypes = lib.p12_qsa_span_cache_step.argtypes
            lib.p12_qsa_span_cache_step_direct.restype = c_i
        if hasattr(lib, "p12_qsa_decode_step_bt_direct"):
            lib.p12_qsa_decode_step_bt_direct.argtypes = lib.p12_qsa_decode_step_bt.argtypes
            lib.p12_qsa_decode_step_bt_direct.restype = c_i
        if hasattr(lib, "p12_qsa_advise_hugepage"):
            lib.p12_qsa_advise_hugepage.argtypes = [c_vp, c_sz]
            lib.p12_qsa_advise_hugepage.restype = None
        if hasattr(lib, "p12_qsa_bridge_cuda"):
            lib.p12_qsa_bridge_cuda.argtypes = [
                c_vp, c_vp, c_vp, c_i,
                c_vp, c_i, c_i, c_vp,
                c_vp, c_i, c_i, c_i,
                c_i, c_i, c_i, c_i, c_i, c_i, c_i, c_i,
                c_vp, c_vp, c_vp, c_u32, c_vp,
                c_vp, c_vp, c_vp,
                c_sz, c_sz, c_sz, c_sz,
                c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp,
                c_vp, c_vp,
                c_vp, c_vp, c_vp, c_vp, c_vp, c_vp,
                c_vp,
            ]
            lib.p12_qsa_bridge_cuda.restype = c_i
        if hasattr(lib, "p12_qsa_bridge_cuda_direct"):
            lib.p12_qsa_bridge_cuda_direct.argtypes = lib.p12_qsa_bridge_cuda.argtypes
            lib.p12_qsa_bridge_cuda_direct.restype = c_i
        c_u64 = ctypes.c_uint64
        if hasattr(lib, "p12_shm_publish"):
            lib.p12_shm_publish.argtypes = [c_vp, c_u64]
            lib.p12_shm_publish.restype = None
        if hasattr(lib, "p12_shm_wait"):
            lib.p12_shm_wait.argtypes = [c_vp, c_u64]
            lib.p12_shm_wait.restype = None
        if hasattr(lib, "p12_shm_mmap_aligned"):
            lib.p12_shm_mmap_aligned.argtypes = [c_i, c_sz, c_i]
            lib.p12_shm_mmap_aligned.restype = c_vp
        if hasattr(lib, "p12_shm_munmap"):
            lib.p12_shm_munmap.argtypes = [c_vp, c_sz]
            lib.p12_shm_munmap.restype = None
        if hasattr(lib, "p12_ovf_pack_slots_cpu"):
            lib.p12_ovf_pack_slots_cpu.argtypes = [
                c_vp, c_vp, c_vp, c_vp, c_vp, c_i, c_i, c_i, c_i, c_i,
            ]
            lib.p12_ovf_pack_slots_cpu.restype = None
        if hasattr(lib, "p12_ovf_unpack_blocks_cpu"):
            lib.p12_ovf_unpack_blocks_cpu.argtypes = [
                c_vp, c_vp, c_vp, c_i, c_i, c_i, c_i, c_i,
            ]
            lib.p12_ovf_unpack_blocks_cpu.restype = None
        if hasattr(lib, "p12_ovf_gather_blocks_cpu"):
            lib.p12_ovf_gather_blocks_cpu.argtypes = [c_vp, c_vp, c_vp, c_i, c_sz]
            lib.p12_ovf_gather_blocks_cpu.restype = None
        if hasattr(lib, "p12_ovf_scatter_packed_cpu"):
            lib.p12_ovf_scatter_packed_cpu.argtypes = [c_vp, c_vp, c_vp, c_vp, c_i, c_i, c_i]
            lib.p12_ovf_scatter_packed_cpu.restype = None
        if hasattr(lib, "p12_ovf_pack_tokens_cuda"):
            lib.p12_ovf_pack_tokens_cuda.argtypes = [c_vp, c_vp, c_vp, c_i, c_i, c_i, c_i, c_vp]
            lib.p12_ovf_pack_tokens_cuda.restype = c_i
        if hasattr(lib, "p12_ovf_unpack_blocks_cuda"):
            lib.p12_ovf_unpack_blocks_cuda.argtypes = [c_vp, c_vp, c_i, c_i, c_i, c_i, c_i, c_vp]
            lib.p12_ovf_unpack_blocks_cuda.restype = c_i
        if hasattr(lib, "p12_qsa_span_update_p12_cuda"):
            lib.p12_qsa_span_update_p12_cuda.argtypes = [
                c_vp, c_vp, c_vp, c_vp, c_vp, c_vp,
                c_i, c_i, c_i, c_i, c_i, c_i,
                c_sz, c_sz, c_sz, c_sz, c_sz, c_vp,
            ]
            lib.p12_qsa_span_update_p12_cuda.restype = c_i
        if hasattr(lib, "p12_qsa_decode_step_bt_ext"):
            lib.p12_qsa_decode_step_bt_ext.argtypes = [
                c_vp, c_vp, c_vp, c_i,
                c_vp, c_i, c_i,
                c_vp, c_i, c_i, c_i, c_vp,
                c_i, c_i, c_i, c_i, c_i, c_i, c_i, c_i,
                c_vp, c_vp, c_vp, c_u32, c_vp,
                c_vp, c_sz, c_sz, c_sz, c_sz, c_sz,
                c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp,
                c_i, c_i, c_i, c_vp, c_i, c_vp,
            ]
            lib.p12_qsa_decode_step_bt_ext.restype = c_i
        if hasattr(lib, "p12_qsa_bridge_cuda_ext"):
            lib.p12_qsa_bridge_cuda_ext.argtypes = [
                c_vp, c_vp, c_vp, c_i,
                c_vp, c_i, c_i, c_vp,
                c_vp, c_i, c_i, c_i,
                c_i, c_i, c_i, c_i, c_i, c_i, c_i, c_i,
                c_vp, c_vp, c_vp, c_u32, c_vp,
                c_vp, c_vp, c_vp,
                c_sz, c_sz, c_sz, c_sz,
                c_sz, c_sz, c_sz, c_sz,
                c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp,
                c_vp, c_vp,
                c_vp, c_vp, c_vp, c_vp, c_vp, c_vp,
                c_vp,
                c_i, c_i, c_i, c_vp, c_i, c_vp,
            ]
            lib.p12_qsa_bridge_cuda_ext.restype = c_i
        _QSA_SPAN_LIB = lib
    except Exception as exc:
        logger.warning("Failed to load QSA span hot-cache helpers: %s", exc)
        _QSA_SPAN_LIB = None
    return _QSA_SPAN_LIB


class _QsaSpanHotCache:
    """Per-layer 4-token-span GPU hot cache backed by CPU-gathered pageable overflow.

    Zero GPU host-pointer dereferences (no UVA / cudaHostRegister): CPU gathers
    only cache-miss 4-token spans into a double-buffered pinned staging ring,
    then async H2D + vectorized CUDA scatter updates the layer hot cache.
    """

    def __init__(
        self,
        dev,
        dtype,
        page_size: int,
        num_kv_heads: int,
        head_dim: int,
        n_gpu: int,
        n_cpu: int,
        hot_spans_target: int = 1600,
        span_size: int = 4,
        unified_kv=None,
    ):
        import torch

        self.dev = dev
        self.dev_idx = dev.index or 0
        self.dtype = dtype
        self.page_size = page_size
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.elem_size = torch.tensor([], dtype=dtype).element_size()
        self.span_size = span_size
        self.spans_per_block = page_size // span_size
        self.n_gpu = n_gpu
        self.n_cpu = n_cpu
        self.n_gpu_spans = n_gpu * self.spans_per_block
        self.max_pspans = (n_gpu + n_cpu) * self.spans_per_block

        self.tok_bytes = num_kv_heads * head_dim * self.elem_size
        self.span_bytes = self.span_size * self.tok_bytes
        self.kv_plane_bytes = page_size * self.tok_bytes
        self.blk_bytes = 2 * self.kv_plane_bytes

        if (
            unified_kv is not None
            and unified_kv.is_contiguous()
            and int(unified_kv.shape[0]) > n_gpu
        ):
            self.unified = True
            self.attn_kv = unified_kv
            self.hot_kv = unified_kv[n_gpu:]
            self.hot_blocks = int(unified_kv.shape[0]) - n_gpu
        else:
            self.unified = False
            max_hot_blocks = max(24, (16 << 20) // max(1, self.blk_bytes))
            self.hot_blocks = max(
                6,
                min(max_hot_blocks, (hot_spans_target + self.spans_per_block - 1) // self.spans_per_block),
            )
            # Per-layer GPU hot KV cache: [hot_blocks, 2, page_size, H_kv, D]
            self.hot_kv = torch.empty(
                (self.hot_blocks, 2, page_size, num_kv_heads, head_dim),
                dtype=dtype,
                device=dev,
            )
            self.attn_kv = self.hot_kv
        self.n_slots = self.hot_blocks * self.spans_per_block
        self.hot_bt = None

        # Per-layer CPU metadata (O(1) direct lookup arrays)
        self.pspan_to_slot = torch.full((self.max_pspans,), -1, dtype=torch.int32)
        self.slot_to_pspan = torch.full((self.n_slots,), -1, dtype=torch.int32)
        self.slot_stamp = torch.zeros((self.n_slots,), dtype=torch.int32)
        self.clock_hand = torch.zeros((1,), dtype=torch.int32)
        self.step_id = 0
        self.scratch_miss = torch.empty((self.n_slots,), dtype=torch.int32)
        self.scratch_cpu_miss = torch.empty((self.n_slots,), dtype=torch.int32)
        self.scratch_gpu_src = torch.empty((self.n_slots,), dtype=torch.int32)
        self.scratch_gpu_dst = torch.empty((self.n_slots,), dtype=torch.int32)
        self.pspan_tmp = torch.empty((16 * 2051,), dtype=torch.int32)
        self.out_counts = torch.zeros((2,), dtype=torch.int32)
        self.inv_buf = torch.empty((64,), dtype=torch.int32)
        self.last_compact_2d = None
        self.eagle_reuse_mode = None
        self.eagle_compact_idx = None
        self._bridge_pin = None
        self._bridge_gpu = None
        self._p_p2s = int(self.pspan_to_slot.data_ptr())
        self._p_s2p = int(self.slot_to_pspan.data_ptr())
        self._p_stamp = int(self.slot_stamp.data_ptr())
        self._p_hand = int(self.clock_hand.data_ptr())
        self._p_hot = int(self.hot_kv.data_ptr())
        self._p_ptmp = int(self.pspan_tmp.data_ptr())
        self._p_smiss = int(self.scratch_miss.data_ptr())
        self._p_scmiss = int(self.scratch_cpu_miss.data_ptr())
        self._p_sgsrc = int(self.scratch_gpu_src.data_ptr())
        self._p_sgdst = int(self.scratch_gpu_dst.data_ptr())
        self._p_outc = int(self.out_counts.data_ptr())

    def get_eagle_compact_idx(self, k_w: int = 2048):
        import torch
        if self.eagle_compact_idx is None or int(self.eagle_compact_idx.shape[1]) != k_w:
            self.eagle_compact_idx = torch.zeros((16, k_w), dtype=torch.int32, device=self.dev)
        return self.eagle_compact_idx

    def get_hot_bt(self, num_reqs: int):
        import torch
        n_bt = (self.n_gpu + self.hot_blocks) if self.unified else self.hot_blocks
        if self.hot_bt is None or self.hot_bt.shape[0] < num_reqs or self.hot_bt.shape[1] != n_bt:
            cap = max(num_reqs, 8)
            self.hot_bt = (
                torch.arange(n_bt, dtype=torch.int32, device=self.dev)
                .unsqueeze(0)
                .expand(cap, -1)
                .contiguous()
            )
        return self.hot_bt[:num_reqs]

    def clear(self) -> None:
        self.pspan_to_slot.fill_(-1)
        self.slot_to_pspan.fill_(-1)
        self.slot_stamp.zero_()
        self.clock_hand.zero_()
        self.step_id = 0
        self.last_compact_2d = None
        self.eagle_reuse_mode = None

    def invalidate_slots_cpu(self, slots_cpu, lib) -> None:
        n = int(slots_cpu.numel())
        if n <= 0:
            return
        valid = slots_cpu[slots_cpu >= 0]
        nv = int(valid.numel())
        if nv <= 0:
            return
        pspans = (
            (valid // self.page_size) * self.spans_per_block
            + ((valid % self.page_size) // self.span_size)
        ).to(dtype=self.inv_buf.dtype).contiguous()
        lib.p12_qsa_span_invalidate(
            pspans.data_ptr(),
            nv,
            self.max_pspans,
            self.n_slots,
            self.pspan_to_slot.data_ptr(),
            self.slot_to_pspan.data_ptr(),
        )

    def _get_device_stage(self, n_elems: int):
        import torch
        key = (self.dev_idx, self.dtype, self.span_size, self.num_kv_heads, self.head_dim)
        st = _QSA_SPAN_GPU_STAGE.get(key)
        if st is None or st["n_slots"] < self.n_slots or st["n_elems"] < n_elems:
            cap_s = max(self.n_slots, st["n_slots"] if st else 0)
            cap_e = max(n_elems, st["n_elems"] if st else 0, 16 * 2051)
            st = {
                "n_slots": cap_s,
                "n_elems": cap_e,
                "stage_k": None,
                "stage_v": None,
                "stage_kv": torch.empty((cap_s, 2, self.span_size, self.num_kv_heads, self.head_dim), dtype=self.dtype, device=self.dev),
                "dst_slots": None,
                "gpu_src": None,
                "gpu_dst": None,
                "compact_idx": None,
                "meta": torch.zeros((cap_e + 3 * cap_s,), dtype=torch.int32, device=self.dev),
            }
            _QSA_SPAN_GPU_STAGE[key] = st
        return st

    def _get_pin_slot(self, n_elems: int):
        import torch
        key = (self.dev_idx, self.dtype, self.span_size, self.num_kv_heads, self.head_dim)
        ring = _QSA_SPAN_PIN_RING.get(key)
        if ring is None or ring["n_slots"] < self.n_slots or ring["n_elems"] < n_elems:
            cap_s = max(self.n_slots, ring["n_slots"] if ring else 0)
            cap_e = max(n_elems, ring["n_elems"] if ring else 0, 16 * 2051)
            slots = []
            for _ in range(2):
                slots.append({
                    "event": torch.cuda.Event(),
                    "recorded": False,
                    "pspan_in": torch.empty((cap_e,), dtype=torch.int32, pin_memory=True),
                    "idx_in": torch.empty((cap_e,), dtype=torch.int32, pin_memory=True),
                    "compact_idx": torch.empty((cap_e,), dtype=torch.int32, pin_memory=True),
                    "pin_k": torch.empty((cap_s, self.span_size, self.num_kv_heads, self.head_dim), dtype=self.dtype, pin_memory=True),
                    "pin_v": torch.empty((cap_s, self.span_size, self.num_kv_heads, self.head_dim), dtype=self.dtype, pin_memory=True),
                    "cpu_miss_dst": torch.empty((cap_s,), dtype=torch.int32, pin_memory=True),
                    "gpu_miss_src": torch.empty((cap_s,), dtype=torch.int32, pin_memory=True),
                    "gpu_miss_dst": torch.empty((cap_s,), dtype=torch.int32, pin_memory=True),
                    "wr_slots": torch.empty((16,), dtype=torch.int64, pin_memory=True),
                    "wr_k": torch.empty((16, self.num_kv_heads, self.head_dim), dtype=self.dtype, pin_memory=True),
                    "wr_v": torch.empty((16, self.num_kv_heads, self.head_dim), dtype=self.dtype, pin_memory=True),
                    "t2r_in": torch.empty((16,), dtype=torch.int32, pin_memory=True),
                    "kv_out": torch.empty((cap_s, 2, self.span_size, self.num_kv_heads, self.head_dim), dtype=self.dtype, pin_memory=True),
                    "meta_out": torch.empty((cap_e + 3 * cap_s,), dtype=torch.int32, pin_memory=True),
                })
            ring = {"n_slots": cap_s, "n_elems": cap_e, "idx": 0, "slots": slots}
            _QSA_SPAN_PIN_RING[key] = ring
        slot = ring["slots"][ring["idx"] & 1]
        ring["idx"] += 1
        if slot["recorded"]:
            slot["event"].synchronize()
        return slot

    def step(self, gpu_kv, cpu_kv, bt, t2r_s, idx_s, lib):
        """Update GPU hot cache for sparse decode and return (compact_idx_2d, hot_bt) or None on fallback."""
        import torch
        if getattr(gpu_kv, "_yuzuri_cpu_p12", False) or getattr(gpu_kv, "_yuzuri_shm_role", 0) != 0:
            bt_cpu = bt.to("cpu", dtype=torch.int32).contiguous()
            return self.decode_step_fused(
                gpu_kv, cpu_kv, bt_cpu, int(bt_cpu.shape[0]), int(bt_cpu.shape[1]),
                t2r_s, idx_s, None, None, None, lib,
            )

        n_q, k_w = int(idx_s.shape[0]), int(idx_s.shape[1])
        n_elems = n_q * k_w
        pin = self._get_pin_slot(n_elems)
        gpu_st = self._get_device_stage(n_elems)
        if gpu_st["stage_k"] is None:
            cap_s, cap_e = gpu_st["n_slots"], gpu_st["n_elems"]
            gpu_st["stage_k"] = torch.empty((cap_s, self.span_size, self.num_kv_heads, self.head_dim), dtype=self.dtype, device=self.dev)
            gpu_st["stage_v"] = torch.empty((cap_s, self.span_size, self.num_kv_heads, self.head_dim), dtype=self.dtype, device=self.dev)
            gpu_st["dst_slots"] = torch.empty((cap_s,), dtype=torch.int32, device=self.dev)
            gpu_st["gpu_src"] = torch.empty((cap_s,), dtype=torch.int32, device=self.dev)
            gpu_st["gpu_dst"] = torch.empty((cap_s,), dtype=torch.int32, device=self.dev)
            gpu_st["compact_idx"] = torch.empty((cap_e,), dtype=torch.int32, device=self.dev)

        valid = idx_s >= 0
        idx_pos = idx_s.clamp(min=0)
        lblk = torch.div(idx_pos, self.page_size, rounding_mode="floor").clamp(0, bt.shape[1] - 1)
        pblk = bt[t2r_s.long().unsqueeze(1), lblk.long()]
        span_in_blk = torch.div(idx_pos % self.page_size, self.span_size, rounding_mode="floor")
        pspan_gpu = torch.where(
            valid,
            pblk * self.spans_per_block + span_in_blk,
            torch.full_like(pblk, -1),
        ).to(torch.int32)

        pspan_cpu = pin["pspan_in"][:n_elems]
        idx_cpu = pin["idx_in"][:n_elems]
        pspan_cpu.copy_(pspan_gpu.reshape(-1), non_blocking=True)
        idx_cpu.copy_(idx_s.reshape(-1).to(torch.int32), non_blocking=False)

        self.step_id += 1
        if self.step_id >= 0x7FFFFFF0:
            self.slot_stamp.zero_()
            self.step_id = 1

        _step_fn = lib.p12_qsa_span_cache_step_direct if (self.unified and hasattr(lib, 'p12_qsa_span_cache_step_direct')) else lib.p12_qsa_span_cache_step
        rc = _step_fn(
            pspan_cpu.data_ptr(),
            idx_cpu.data_ptr(),
            n_elems,
            self.span_size,
            self.spans_per_block,
            self.n_gpu_spans,
            self.max_pspans,
            self.n_slots,
            self.pspan_to_slot.data_ptr(),
            self.slot_to_pspan.data_ptr(),
            self.slot_stamp.data_ptr(),
            self.step_id,
            self.clock_hand.data_ptr(),
            cpu_kv.data_ptr(),
            self.blk_bytes,
            self.kv_plane_bytes,
            self.span_bytes,
            pin["pin_k"].data_ptr(),
            pin["pin_v"].data_ptr(),
            pin["compact_idx"].data_ptr(),
            pin["cpu_miss_dst"].data_ptr(),
            pin["gpu_miss_src"].data_ptr(),
            pin["gpu_miss_dst"].data_ptr(),
            self.scratch_miss.data_ptr(),
            self.scratch_cpu_miss.data_ptr(),
            self.out_counts.data_ptr(),
        )
        if rc != 0:
            return None

        n_cpu_miss = int(self.out_counts[0].item())
        n_gpu_miss = int(self.out_counts[1].item())

        stream = torch.cuda.current_stream(self.dev)
        stream_ptr = int(stream.cuda_stream)

        compact_gpu = gpu_st["compact_idx"][:n_elems]
        compact_gpu.copy_(pin["compact_idx"][:n_elems], non_blocking=True)

        if n_cpu_miss > 0:
            gpu_st["stage_k"][:n_cpu_miss].copy_(pin["pin_k"][:n_cpu_miss], non_blocking=True)
            gpu_st["stage_v"][:n_cpu_miss].copy_(pin["pin_v"][:n_cpu_miss], non_blocking=True)
            gpu_st["dst_slots"][:n_cpu_miss].copy_(pin["cpu_miss_dst"][:n_cpu_miss], non_blocking=True)
            err = lib.p12_qsa_span_scatter_cuda(
                gpu_st["stage_k"].data_ptr(),
                gpu_st["stage_v"].data_ptr(),
                self.hot_kv.data_ptr(),
                gpu_st["dst_slots"].data_ptr(),
                n_cpu_miss,
                self.spans_per_block,
                self.blk_bytes,
                self.kv_plane_bytes,
                self.span_bytes,
                stream_ptr,
            )
            if err != 0:
                raise RuntimeError(f"p12_qsa_span_scatter_cuda failed with CUDA error {err}")

        if n_gpu_miss > 0:
            gpu_st["gpu_src"][:n_gpu_miss].copy_(pin["gpu_miss_src"][:n_gpu_miss], non_blocking=True)
            gpu_st["gpu_dst"][:n_gpu_miss].copy_(pin["gpu_miss_dst"][:n_gpu_miss], non_blocking=True)
            err = lib.p12_qsa_span_copy_gpu_cuda(
                gpu_kv.data_ptr(),
                self.hot_kv.data_ptr(),
                gpu_st["gpu_src"].data_ptr(),
                gpu_st["gpu_dst"].data_ptr(),
                n_gpu_miss,
                self.spans_per_block,
                self.blk_bytes,
                self.kv_plane_bytes,
                self.span_bytes,
                stream_ptr,
            )
            if err != 0:
                raise RuntimeError(f"p12_qsa_span_copy_gpu_cuda failed with CUDA error {err}")

        pin["event"].record(stream)
        pin["recorded"] = True
        return compact_gpu.view(n_q, k_w), self.get_hot_bt(int(bt.shape[0]))

    def decode_step_fused(
        self,
        gpu_kv,
        cpu_kv,
        bt_cpu,
        bt_rows: int,
        bt_cols: int,
        t2r_s,
        idx_s,
        wr_slots_gpu,
        wr_k_gpu,
        wr_v_gpu,
        lib,
    ):
        """Single-sync fused decode KV write + bt_cpu lookup + Clock LRU + packed H2D + fused GPU update."""
        import torch

        n_q, k_w = int(idx_s.shape[0]), int(idx_s.shape[1])
        n_elems = n_q * k_w
        n_wr = int(wr_slots_gpu.shape[0]) if wr_slots_gpu is not None else 0
        _dp = os.environ.get("YUZURI_1CAT_QSA_SPAN_PROFILE", "0") == "1" and (self.dev.index or 0) == 0

        if (
            not _dp
            and hasattr(lib, "p12_qsa_bridge_cuda")
            and idx_s.dtype == torch.int32
            and idx_s.is_contiguous()
            and (n_wr == 0 or (wr_slots_gpu.dtype == torch.int64 and wr_slots_gpu.is_contiguous() and wr_k_gpu.is_contiguous() and wr_v_gpu.is_contiguous()))
            and (bt_rows == 1 or (t2r_s is not None and t2r_s.dtype == torch.int32 and t2r_s.is_contiguous()))
        ):
            pin = self._bridge_pin
            gpu_st = self._bridge_gpu
            if pin is None or gpu_st is None or gpu_st["n_elems"] < n_elems or gpu_st["n_slots"] < self.n_slots:
                pin = self._get_pin_slot(n_elems)
                gpu_st = self._get_device_stage(n_elems)
                self._bridge_pin = pin
                self._bridge_gpu = gpu_st
            if self.pspan_tmp.numel() < n_elems:
                self.pspan_tmp = torch.empty((n_elems,), dtype=torch.int32)
                self._p_ptmp = int(self.pspan_tmp.data_ptr())
            self.step_id += 1
            if self.step_id >= 0x7FFFFFF0:
                self.slot_stamp.zero_()
                self.step_id = 1
            bt_stride = int(bt_cpu.shape[1])
            bt_ptr = int(bt_cpu.ctypes.data) if hasattr(bt_cpu, "ctypes") else int(bt_cpu.data_ptr())
            stream_ptr = int(torch.cuda.current_stream(self.dev).cuda_stream)
            _cpu_p12 = bool(getattr(gpu_kv, "_yuzuri_cpu_p12", False))
            _shm_role = int(getattr(gpu_kv, "_yuzuri_shm_role", 0))
            if (_cpu_p12 or _shm_role != 0) and hasattr(lib, "p12_qsa_bridge_cuda_ext"):
                _p12_edim = int(getattr(gpu_kv, "_yuzuri_cpu_p12_elem_dim", 0)) if _cpu_p12 else 0
                _c_tok = int(getattr(gpu_kv, "_yuzuri_cpu_p12_tok_bytes", self.tok_bytes)) if _cpu_p12 else self.tok_bytes
                _c_spn = self.span_size * _c_tok
                _c_pln = self.page_size * _c_tok
                _c_blk = _c_pln * 2
                _is_bf16 = 1 if gpu_kv.dtype == torch.bfloat16 else 0
                _shm_hdr = getattr(gpu_kv, "_yuzuri_shm_hdr", None)
                _shm_seq = getattr(gpu_kv, "_yuzuri_shm_seq", None)
                rc = lib.p12_qsa_bridge_cuda_ext(
                    wr_slots_gpu.data_ptr() if n_wr > 0 else 0,
                    wr_k_gpu.data_ptr() if n_wr > 0 else 0,
                    wr_v_gpu.data_ptr() if n_wr > 0 else 0,
                    n_wr,
                    idx_s.data_ptr(),
                    n_q,
                    k_w,
                    t2r_s.data_ptr() if (bt_rows > 1 and t2r_s is not None) else 0,
                    bt_ptr,
                    bt_rows,
                    bt_cols,
                    bt_stride,
                    self.page_size,
                    self.span_size,
                    self.spans_per_block,
                    self.n_gpu,
                    self.n_cpu,
                    self.n_gpu_spans,
                    self.max_pspans,
                    self.n_slots,
                    self._p_p2s,
                    self._p_s2p,
                    self._p_stamp,
                    self.step_id,
                    self._p_hand,
                    gpu_kv.data_ptr(),
                    cpu_kv.data_ptr(),
                    self._p_hot,
                    self.blk_bytes,
                    self.kv_plane_bytes,
                    self.span_bytes,
                    self.tok_bytes,
                    _c_blk,
                    _c_pln,
                    _c_spn,
                    _c_tok,
                    pin["wr_slots"].data_ptr(),
                    pin["wr_k"].data_ptr(),
                    pin["wr_v"].data_ptr(),
                    pin["idx_in"].data_ptr(),
                    pin["t2r_in"].data_ptr(),
                    pin["kv_out"].data_ptr(),
                    pin["meta_out"].data_ptr(),
                    gpu_st["stage_kv"].data_ptr(),
                    gpu_st["meta"].data_ptr(),
                    self._p_ptmp,
                    self._p_smiss,
                    self._p_scmiss,
                    self._p_sgsrc,
                    self._p_sgdst,
                    self._p_outc,
                    stream_ptr,
                    1 if self.unified else 0,
                    _p12_edim,
                    _is_bf16,
                    _shm_hdr.data_ptr() if _shm_hdr is not None else 0,
                    _shm_role,
                    _shm_seq.data_ptr() if _shm_seq is not None else 0,
                )
            else:
                _br_fn = lib.p12_qsa_bridge_cuda_direct if (self.unified and hasattr(lib, 'p12_qsa_bridge_cuda_direct')) else lib.p12_qsa_bridge_cuda
                rc = _br_fn(
                    wr_slots_gpu.data_ptr() if n_wr > 0 else 0,
                    wr_k_gpu.data_ptr() if n_wr > 0 else 0,
                    wr_v_gpu.data_ptr() if n_wr > 0 else 0,
                    n_wr,
                    idx_s.data_ptr(),
                    n_q,
                    k_w,
                    t2r_s.data_ptr() if (bt_rows > 1 and t2r_s is not None) else 0,
                    bt_ptr,
                    bt_rows,
                    bt_cols,
                    bt_stride,
                    self.page_size,
                    self.span_size,
                    self.spans_per_block,
                    self.n_gpu,
                    self.n_cpu,
                    self.n_gpu_spans,
                    self.max_pspans,
                    self.n_slots,
                    self._p_p2s,
                    self._p_s2p,
                    self._p_stamp,
                    self.step_id,
                    self._p_hand,
                    gpu_kv.data_ptr(),
                    cpu_kv.data_ptr(),
                    self._p_hot,
                    self.blk_bytes,
                    self.kv_plane_bytes,
                    self.span_bytes,
                    self.tok_bytes,
                    pin["wr_slots"].data_ptr(),
                    pin["wr_k"].data_ptr(),
                    pin["wr_v"].data_ptr(),
                    pin["idx_in"].data_ptr(),
                    pin["t2r_in"].data_ptr(),
                    pin["kv_out"].data_ptr(),
                    pin["meta_out"].data_ptr(),
                    gpu_st["stage_kv"].data_ptr(),
                    gpu_st["meta"].data_ptr(),
                    self._p_ptmp,
                    self._p_smiss,
                    self._p_scmiss,
                    self._p_sgsrc,
                    self._p_sgdst,
                    self._p_outc,
                    stream_ptr,
                )
            if rc != 0:
                if rc == -1:
                    return None
                raise RuntimeError(f"p12_qsa_bridge_cuda failed with error {rc}")
            compact_2d = gpu_st["meta"][:n_elems].view(n_q, k_w)
            self.last_compact_2d = compact_2d
            self.eagle_reuse_mode = "last_rows"
            return compact_2d, self.get_hot_bt(bt_rows)

        pin = self._get_pin_slot(n_elems)
        gpu_st = self._get_device_stage(n_elems)
        if self.pspan_tmp.numel() < n_elems:
            self.pspan_tmp = torch.empty((n_elems,), dtype=torch.int32)
            self._p_ptmp = int(self.pspan_tmp.data_ptr())
        if _dp:
            import time as _dt
            _t_b0 = _dt.perf_counter()
        # Enqueue all tiny D2H transfers asynchronously, syncing ONCE on idx_in.
        if n_wr > 0:
            pin["wr_slots"][:n_wr].copy_(wr_slots_gpu, non_blocking=True)
            pin["wr_k"][:n_wr].copy_(wr_k_gpu[:n_wr], non_blocking=True)
            pin["wr_v"][:n_wr].copy_(wr_v_gpu[:n_wr], non_blocking=True)
        t2r_ptr = 0
        if bt_rows > 1 and t2r_s is not None:
            t2r_i32 = t2r_s if t2r_s.dtype == torch.int32 else t2r_s.to(torch.int32)
            pin["t2r_in"][:n_q].copy_(t2r_i32, non_blocking=True)
            t2r_ptr = pin["t2r_in"].data_ptr()

        idx_flat = idx_s.reshape(-1)
        if idx_flat.dtype != torch.int32:
            idx_flat = idx_flat.to(torch.int32)
        idx_cpu = pin["idx_in"][:n_elems]
        idx_cpu.copy_(idx_flat, non_blocking=False)

        if _dp:
            _t_b1 = _dt.perf_counter()
        self.step_id += 1
        if self.step_id >= 0x7FFFFFF0:
            self.slot_stamp.zero_()
            self.step_id = 1

        bt_stride = int(bt_cpu.shape[1])
        bt_ptr = int(bt_cpu.ctypes.data) if hasattr(bt_cpu, "ctypes") else int(bt_cpu.data_ptr())
        _cpu_p12 = bool(getattr(gpu_kv, "_yuzuri_cpu_p12", False))
        _shm_role = int(getattr(gpu_kv, "_yuzuri_shm_role", 0))
        _p12_edim = int(getattr(gpu_kv, "_yuzuri_cpu_p12_elem_dim", 0)) if _cpu_p12 else 0
        _c_tok = int(getattr(gpu_kv, "_yuzuri_cpu_p12_tok_bytes", self.tok_bytes)) if _cpu_p12 else self.tok_bytes
        _c_spn = self.span_size * _c_tok
        _c_pln = self.page_size * _c_tok
        _c_blk = _c_pln * 2
        _is_bf16 = 1 if gpu_kv.dtype == torch.bfloat16 else 0
        if (_cpu_p12 or _shm_role != 0) and hasattr(lib, "p12_qsa_decode_step_bt_ext"):
            _shm_hdr = getattr(gpu_kv, "_yuzuri_shm_hdr", None)
            _shm_seq = getattr(gpu_kv, "_yuzuri_shm_seq", None)
            rc = lib.p12_qsa_decode_step_bt_ext(
                pin["wr_slots"].data_ptr() if n_wr > 0 else 0,
                pin["wr_k"].data_ptr() if (n_wr > 0 and _shm_role != 2) else 0,
                pin["wr_v"].data_ptr() if (n_wr > 0 and _shm_role != 2) else 0,
                n_wr,
                idx_cpu.data_ptr(),
                n_q,
                k_w,
                bt_ptr,
                bt_rows,
                bt_cols,
                bt_stride,
                t2r_ptr,
                self.page_size,
                self.span_size,
                self.spans_per_block,
                self.n_gpu,
                self.n_cpu,
                self.n_gpu_spans,
                self.max_pspans,
                self.n_slots,
                self.pspan_to_slot.data_ptr(),
                self.slot_to_pspan.data_ptr(),
                self.slot_stamp.data_ptr(),
                self.step_id,
                self.clock_hand.data_ptr(),
                cpu_kv.data_ptr(),
                _c_blk,
                _c_pln,
                _c_spn,
                _c_tok,
                self.tok_bytes,
                pin["kv_out"].data_ptr(),
                pin["meta_out"].data_ptr(),
                self.pspan_tmp.data_ptr(),
                self.scratch_miss.data_ptr(),
                self.scratch_cpu_miss.data_ptr(),
                self.scratch_gpu_src.data_ptr(),
                self.scratch_gpu_dst.data_ptr(),
                self.out_counts.data_ptr(),
                1 if self.unified else 0,
                _p12_edim,
                _is_bf16,
                _shm_hdr.data_ptr() if _shm_hdr is not None else 0,
                _shm_role,
                _shm_seq.data_ptr() if _shm_seq is not None else 0,
            )
        else:
            _bt_fn = lib.p12_qsa_decode_step_bt_direct if (self.unified and hasattr(lib, 'p12_qsa_decode_step_bt_direct')) else lib.p12_qsa_decode_step_bt
            rc = _bt_fn(
                pin["wr_slots"].data_ptr() if n_wr > 0 else 0,
                pin["wr_k"].data_ptr() if n_wr > 0 else 0,
                pin["wr_v"].data_ptr() if n_wr > 0 else 0,
                n_wr,
                idx_cpu.data_ptr(),
                n_q,
                k_w,
                bt_ptr,
                bt_rows,
                bt_cols,
                bt_stride,
                t2r_ptr,
                self.page_size,
                self.span_size,
                self.spans_per_block,
                self.n_gpu,
                self.n_cpu,
                self.n_gpu_spans,
                self.max_pspans,
                self.n_slots,
                self.pspan_to_slot.data_ptr(),
                self.slot_to_pspan.data_ptr(),
                self.slot_stamp.data_ptr(),
                self.step_id,
                self.clock_hand.data_ptr(),
                cpu_kv.data_ptr(),
                self.blk_bytes,
                self.kv_plane_bytes,
                self.span_bytes,
                self.tok_bytes,
                pin["kv_out"].data_ptr(),
                pin["meta_out"].data_ptr(),
                self.pspan_tmp.data_ptr(),
                self.scratch_miss.data_ptr(),
                self.scratch_cpu_miss.data_ptr(),
                self.scratch_gpu_src.data_ptr(),
                self.scratch_gpu_dst.data_ptr(),
                self.out_counts.data_ptr(),
            )
        if rc != 0:
            return None

        if _dp:
            _t_b2 = _dt.perf_counter()
        n_cpu_miss = int(self.out_counts[0].item())
        n_gpu_miss = int(self.out_counts[1].item())
        stream = torch.cuda.current_stream(self.dev)
        stream_ptr = int(stream.cuda_stream)

        meta_len = n_elems + n_cpu_miss + 2 * n_gpu_miss
        meta_gpu = gpu_st["meta"]
        meta_gpu[:meta_len].copy_(pin["meta_out"][:meta_len], non_blocking=True)
        if n_cpu_miss > 0:
            if _cpu_p12:
                _nb = n_cpu_miss * (_c_spn << 1)
                gpu_st["stage_kv"].view(torch.uint8).reshape(-1)[:_nb].copy_(
                    pin["kv_out"].view(torch.uint8).reshape(-1)[:_nb], non_blocking=True
                )
            else:
                gpu_st["stage_kv"][:n_cpu_miss].copy_(pin["kv_out"][:n_cpu_miss], non_blocking=True)

        if n_cpu_miss > 0 or n_gpu_miss > 0:
            base_ptr = int(meta_gpu.data_ptr())
            cpu_dst_ptr = base_ptr + n_elems * 4
            gpu_src_ptr = base_ptr + (n_elems + n_cpu_miss) * 4
            gpu_dst_ptr = base_ptr + (n_elems + n_cpu_miss + n_gpu_miss) * 4
            if _cpu_p12:
                err = lib.p12_qsa_span_update_p12_cuda(
                    gpu_st["stage_kv"].data_ptr(),
                    gpu_kv.data_ptr(),
                    self.hot_kv.data_ptr(),
                    cpu_dst_ptr,
                    gpu_src_ptr,
                    gpu_dst_ptr,
                    n_cpu_miss,
                    n_gpu_miss,
                    self.spans_per_block,
                    self.span_size,
                    _p12_edim,
                    _is_bf16,
                    _c_spn,
                    _c_tok,
                    self.blk_bytes,
                    self.kv_plane_bytes,
                    self.span_bytes,
                    stream_ptr,
                )
                if err != 0:
                    raise RuntimeError(f"p12_qsa_span_update_p12_cuda failed with CUDA error {err}")
            else:
                err = lib.p12_qsa_span_update_cuda(
                    gpu_st["stage_kv"].data_ptr(),
                    gpu_kv.data_ptr(),
                    self.hot_kv.data_ptr(),
                    cpu_dst_ptr,
                    gpu_src_ptr,
                    gpu_dst_ptr,
                    n_cpu_miss,
                    n_gpu_miss,
                    self.spans_per_block,
                    self.blk_bytes,
                    self.kv_plane_bytes,
                    self.span_bytes,
                    stream_ptr,
                )
                if err != 0:
                    raise RuntimeError(f"p12_qsa_span_update_cuda failed with CUDA error {err}")

        pin["event"].record(stream)
        pin["recorded"] = True
        if _dp:
            torch.cuda.synchronize(self.dev)
            _t_b3 = _dt.perf_counter()
            _bp = _STATE.setdefault("bridge_sub", {"n": 0, "d2h": 0.0, "cpp": 0.0, "h2d": 0.0})
            _bp["n"] += 1
            _bp["d2h"] += (_t_b1 - _t_b0) * 1000.0
            _bp["cpp"] += (_t_b2 - _t_b1) * 1000.0
            _bp["h2d"] += (_t_b3 - _t_b2) * 1000.0
            if _bp["n"] % 130 == 0:
                _k = _bp["n"]
                print(
                    "[yuzuri-1cat:bridge-sub] calls=%d d2h=%.3fms cpp=%.3fms h2d_gpu=%.3fms sum=%.3fms"
                    % (_k, _bp["d2h"] / _k, _bp["cpp"] / _k, _bp["h2d"] / _k, (_bp["d2h"] + _bp["cpp"] + _bp["h2d"]) / _k),
                    flush=True,
                )
        compact_2d = meta_gpu[:n_elems].view(n_q, k_w)
        self.last_compact_2d = compact_2d
        self.eagle_reuse_mode = "last_rows"
        return compact_2d, self.get_hot_bt(bt_rows)



