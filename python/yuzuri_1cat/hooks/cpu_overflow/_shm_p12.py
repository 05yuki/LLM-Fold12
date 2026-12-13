"""GPU-first 2-tier KV block pool with automatic emergency CPU Pinned RAM overflow.

Opt-in via YUZURI_1CAT_CPU_OVERFLOW_GIB=<float> (extra pinned host RAM per GPU
worker, e.g. 1.0 or 2.0 GiB). When unset or <= 0, seams are verified read-only
with zero runtime overhead.

Design:
  1. kv_cache_utils.get_kv_cache_configs: adds overflow_bytes to each worker's
     available_memory so vLLM computes N_total = N_gpu + N_cpu blocks (allowing
     higher max_model_len such as 256K on Gemma 4 31B even when VRAM fits 192K).
  2. BlockPool.free_blocks: orders freed GPU blocks (id < N_gpu) ahead of CPU
     overflow blocks (id >= N_gpu) so normal requests (0..192K) stay 100% on GPU.
  3. GPUModelRunner._allocate_kv_cache_tensors / _reshape_kv_cache_tensors:
     allocates only N_gpu blocks on GPU VRAM and N_cpu blocks in pinned host RAM,
     attaching the matching CPU overflow tensor onto each GPU kv_cache tensor.
  4. GPUModelRunner._determine_batch_execution_and_padding: checks on CPU
     (~2 us, zero GPU sync) whether any active block_id >= N_gpu.
       - Normal path (no CPU blocks): full CUDA Graph replay + native Triton /
         triton_gemm_prefill (0.0% overhead).
       - Emergency overflow path (block_id >= N_gpu): forces eager mode for that
         step so TritonAttentionImpl.{do_kv_cache_update, forward} transparently
         write/read overflow blocks from pinned host RAM via chunked H2D staging.
"""
import logging
import os

from yuzuri_1cat import _features, _finder, _seam

logger = logging.getLogger("yuzuri_1cat.cpu_overflow_kv")

HOOK = "cpu_overflow_kv"
_features.register(
    HOOK,
    optional=_features.OPT,
    group="kv_cache",
    what="GPU-first 2-tier KV block pool with automatic emergency pinned-RAM overflow",
)

_STATE = {
    "n_gpu": 0,
    "n_cpu": 0,
    "step_has_overflow": False,
    "cpu_raw": {},
    "logged_overflow": False,
}


def _overflow_bytes() -> int:
    raw = os.environ.get("YUZURI_1CAT_CPU_OVERFLOW_GIB", "").strip()
    if not raw:
        return 0
    try:
        gib = float(raw)
    except ValueError:
        return 0
    return int(gib * (1 << 30)) if gib > 0 else 0



def _use_pinned_overflow(total_overflow_bytes: int) -> bool:
    raw = os.environ.get("YUZURI_1CAT_CPU_OVERFLOW_PIN", "auto").strip().lower()
    if raw in ("0", "false", "no", "off"):
        return False
    if raw in ("1", "true", "yes", "on"):
        return True
    # Auto: pin small overflow pools (<= 2 GiB/GPU), use demand-paged pageable RAM
    # for large pools (e.g. 1M context) to stay under ulimit -l and avoid touching
    # physical pages until overflow blocks are actually written.
    return total_overflow_bytes <= (2 << 30)


def _is_cuda_capturing() -> bool:
    import torch
    return bool(torch.cuda.is_available() and torch.cuda.is_current_stream_capturing())


def _alloc_cpu_overflow(cpu_size: int, pinned: bool):
    import torch
    if pinned and torch.cuda.is_available():
        return torch.zeros(cpu_size, dtype=torch.int8, device="cpu", pin_memory=True)
    return torch.empty(cpu_size, dtype=torch.int8, device="cpu")


def _p12_ovf_tok_bytes(elem_dim: int) -> int:
    return ((int(elem_dim) + (int(elem_dim) // 2) + 4) + 15) & ~15


def _cpu_ovf_p12_enabled() -> bool:
    return os.environ.get("YUZURI_1CAT_CPU_OVERFLOW_P12", "1").strip().lower() not in (
        "0", "false", "no", "off",
    )


def _cpu_ovf_shm_enabled() -> bool:
    return os.environ.get("YUZURI_1CAT_CPU_OVERFLOW_SHM", "auto").strip().lower() not in (
        "0", "false", "no", "off",
    )


def _get_tp_kv_sharing_info():
    """Return (tp_rank, tp_size, kv_rep, pair_id, is_leader, cpu_group, src_rank) for replicated KV."""
    try:
        import torch.distributed as dist
        if not dist.is_initialized():
            return 0, 1, 1, 0, True, None, 0
        from vllm.distributed import get_tp_group
        tp_grp = get_tp_group()
        tp_size = int(tp_grp.world_size)
        tp_rank = int(tp_grp.rank_in_group)
        if tp_size <= 1:
            return tp_rank, tp_size, 1, 0, True, None, 0
        from vllm.config import get_current_vllm_config
        vcfg = get_current_vllm_config()
        tot_kvh = int(vcfg.model_config.get_total_num_kv_heads())
        if tot_kvh <= 0 or tp_size <= tot_kvh or (tp_size % tot_kvh) != 0:
            return tp_rank, tp_size, 1, 0, True, None, 0
        kv_rep = tp_size // tot_kvh
        pair_id = tp_rank // kv_rep
        is_leader = (tp_rank % kv_rep) == 0
        cpu_group = getattr(tp_grp, "cpu_group", None)
        src_rank = int(tp_grp.ranks[0])
        return tp_rank, tp_size, kv_rep, pair_id, is_leader, cpu_group, src_rank
    except Exception:
        return 0, 1, 1, 0, True, None, 0


def _shm_avail_bytes() -> int:
    try:
        st = os.statvfs("/dev/shm")
        return int(st.f_bavail) * int(st.f_frsize)
    except Exception:
        return 0


def _shmem_has_thp() -> bool:
    try:
        with open("/sys/kernel/mm/transparent_hugepage/shmem_enabled", "r", encoding="utf-8") as f:
            txt = f.read()
        return "[never]" not in txt and "[deny]" not in txt
    except Exception:
        return False


def _host_avail_bytes() -> int:
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except Exception:
        pass
    return 0


class _AlignedShmRegion:
    """Owns a 2 MiB VA-aligned shared mmap created via p12_shm_mmap_aligned."""

    __slots__ = ("ptr", "length", "_lib", "_buf")

    def __init__(self, ptr: int, length: int, lib) -> None:
        self.ptr = int(ptr)
        self.length = int(length)
        self._lib = lib
        self._buf = None

    def as_int8_tensor(self):
        import ctypes
        import torch
        if self._buf is None:
            self._buf = (ctypes.c_char * self.length).from_address(self.ptr)
        return torch.frombuffer(self._buf, dtype=torch.int8)

    def close(self) -> None:
        ptr = self.ptr
        length = self.length
        lib = self._lib
        self.ptr = 0
        self.length = 0
        self._buf = None
        self._lib = None
        if ptr and length and lib is not None:
            try:
                lib.p12_shm_munmap(ptr, length)
            except Exception:
                pass

    def __del__(self) -> None:
        self.close()


def _map_shared_shm(fd: int, total_bytes: int, lib=None):
    import mmap as _mmap
    if lib is not None and hasattr(lib, "p12_shm_mmap_aligned") and hasattr(lib, "p12_shm_munmap"):
        ptr = lib.p12_shm_mmap_aligned(int(fd), int(total_bytes), 1)
        if ptr:
            return _AlignedShmRegion(int(ptr), int(total_bytes), lib)
    return _mmap.mmap(fd, total_bytes, _mmap.MAP_SHARED, _mmap.PROT_READ | _mmap.PROT_WRITE)


def _send_shm_fds(conn, fds: list) -> None:
    import array
    import socket
    chunk = 64
    for i in range(0, len(fds), chunk):
        sub = fds[i : i + chunk]
        conn.sendmsg([b"F"], [(socket.SOL_SOCKET, socket.SCM_RIGHTS, array.array("i", sub))])


def _recv_shm_fds(sock, count: int) -> list:
    import array
    import socket
    out = []
    itemsize = array.array("i").itemsize
    while len(out) < count:
        need = min(64, count - len(out))
        fds = array.array("i")
        msg, ancdata, _, _ = sock.recvmsg(16, socket.CMSG_SPACE(need * itemsize))
        if not msg and not ancdata:
            raise RuntimeError(f"SCM_RIGHTS peer closed early ({len(out)}/{count} fds)")
        for cmsg_level, cmsg_type, cmsg_data in ancdata:
            if cmsg_level == socket.SOL_SOCKET and cmsg_type == socket.SCM_RIGHTS:
                fds.frombytes(cmsg_data[: len(cmsg_data) - (len(cmsg_data) % itemsize)])
        out.extend(fds.tolist())
    return out


def _load_qsa_span_lib():
    # The cache module imports shared state from this module.
    from ._qsa_hot_cache import _load_qsa_span_lib as load
    return load()


def _sync_shm_write_py(kv_cache, lib=None) -> None:
    role = int(getattr(kv_cache, "_yuzuri_shm_role", 0))
    if role == 0:
        return
    hdr = getattr(kv_cache, "_yuzuri_shm_hdr", None)
    seq_t = getattr(kv_cache, "_yuzuri_shm_seq", None)
    if hdr is None or seq_t is None:
        return
    if lib is None:
        lib = _load_qsa_span_lib()
    if lib is None:
        return
    seq = int(seq_t[0].item()) + 1
    seq_t[0] = seq
    if role == 1:
        lib.p12_shm_publish(hdr.data_ptr(), seq)
    elif role == 2:
        lib.p12_shm_wait(hdr.data_ptr(), seq)


_P12_PREFILL_PACK_CACHE: dict = {}
_P12_PREFILL_UNPACK_CACHE: dict = {}


def _write_cpu_overflow_slots(kv_cache, cpu_kv, b_cpu, o_cpu, k_src, v_src, page_size: int, lib=None) -> None:
    """Unified CPU overflow slot writer handling GPU-accelerated p12 compression and 2-rank shm."""
    import torch
    role = int(getattr(kv_cache, "_yuzuri_shm_role", 0))
    if role == 2:
        _sync_shm_write_py(kv_cache, lib)
        return
    if getattr(kv_cache, "_yuzuri_cpu_p12", False):
        if lib is None:
            lib = _load_qsa_span_lib()
        b_i64 = b_cpu.to("cpu", dtype=torch.int64).contiguous()
        o_i64 = o_cpu.to("cpu", dtype=torch.int64).contiguous()
        n_tok = int(b_i64.numel())
        edim = int(kv_cache._yuzuri_cpu_p12_elem_dim)
        p12_tok_b = int(kv_cache._yuzuri_cpu_p12_tok_bytes)
        is_bf16 = 1 if kv_cache.dtype == torch.bfloat16 else 0
        if (
            n_tok >= 16
            and k_src.device.type == "cuda"
            and v_src.device.type == "cuda"
            and hasattr(lib, "p12_ovf_pack_tokens_cuda")
            and hasattr(lib, "p12_ovf_scatter_packed_cpu")
        ):
            dev = k_src.device
            k_g = k_src.to(dtype=kv_cache.dtype).contiguous()
            v_g = v_src.to(dtype=kv_cache.dtype).contiguous()
            need_rows = n_tok * 2
            ckey = (dev.index or 0, p12_tok_b)
            entry = _P12_PREFILL_PACK_CACHE.get(ckey)
            if entry is None or entry[0].shape[0] < need_rows:
                cap = max(need_rows, 4096)
                entry = (
                    torch.empty((cap, p12_tok_b), dtype=torch.uint8, device=dev),
                    torch.empty((cap, p12_tok_b), dtype=torch.uint8, pin_memory=True),
                )
                _P12_PREFILL_PACK_CACHE[ckey] = entry
            gpu_p12, pin_p12 = entry
            st_ptr = int(torch.cuda.current_stream(dev).cuda_stream)
            err = lib.p12_ovf_pack_tokens_cuda(
                k_g.data_ptr(), v_g.data_ptr(), gpu_p12.data_ptr(),
                n_tok, edim, p12_tok_b, is_bf16, st_ptr,
            )
            if err != 0:
                raise RuntimeError(f"p12_ovf_pack_tokens_cuda failed with CUDA error {err}")
            pin_view = pin_p12[:need_rows]
            pin_view.copy_(gpu_p12[:need_rows], non_blocking=False)
            lib.p12_ovf_scatter_packed_cpu(
                pin_view.data_ptr(), cpu_kv.data_ptr(),
                b_i64.data_ptr(), o_i64.data_ptr(),
                n_tok, int(page_size), p12_tok_b,
            )
        else:
            k_cpu = k_src.to("cpu", dtype=kv_cache.dtype).contiguous() if k_src.device.type != "cpu" else k_src.to(dtype=kv_cache.dtype).contiguous()
            v_cpu = v_src.to("cpu", dtype=kv_cache.dtype).contiguous() if v_src.device.type != "cpu" else v_src.to(dtype=kv_cache.dtype).contiguous()
            lib.p12_ovf_pack_slots_cpu(
                k_cpu.data_ptr(),
                v_cpu.data_ptr(),
                cpu_kv.data_ptr(),
                b_i64.data_ptr(),
                o_i64.data_ptr(),
                n_tok,
                int(page_size),
                edim,
                p12_tok_b,
                is_bf16,
            )
    else:
        k_cpu = k_src.to("cpu", dtype=kv_cache.dtype).contiguous() if k_src.device.type != "cpu" else k_src.to(dtype=kv_cache.dtype).contiguous()
        v_cpu = v_src.to("cpu", dtype=kv_cache.dtype).contiguous() if v_src.device.type != "cpu" else v_src.to(dtype=kv_cache.dtype).contiguous()
        cpu_kv[b_cpu, 0, o_cpu] = k_cpu
        cpu_kv[b_cpu, 1, o_cpu] = v_cpu
    if role == 1:
        _sync_shm_write_py(kv_cache, lib)


def _read_cpu_overflow_blocks(kv_cache, cpu_kv, c_ids, dst_buf, page_size: int, lib=None) -> None:
    """Unified CPU overflow block reader handling p12 decompression into CPU FP16/BF16 staging buffer."""
    import torch
    if getattr(kv_cache, "_yuzuri_cpu_p12", False):
        if lib is None:
            lib = _load_qsa_span_lib()
        ids_i64 = c_ids.to("cpu", dtype=torch.int64).contiguous()
        lib.p12_ovf_unpack_blocks_cpu(
            cpu_kv.data_ptr(),
            dst_buf.data_ptr(),
            ids_i64.data_ptr(),
            int(ids_i64.numel()),
            int(page_size),
            int(kv_cache._yuzuri_cpu_p12_elem_dim),
            int(kv_cache._yuzuri_cpu_p12_tok_bytes),
            1 if kv_cache.dtype == torch.bfloat16 else 0,
        )
    else:
        torch.index_select(cpu_kv, 0, c_ids, out=dst_buf)


def _stage_cpu_overflow_blocks_to_gpu(kv_cache, cpu_kv, c_ids, dst_gpu, pin_buf, page_size: int, lib=None) -> None:
    """Double-buffered chunked p12 gather -> async H2D (-21.9% PCIe) -> GPU unpack into dst_gpu."""
    import torch
    n_c = int(c_ids.numel())
    if n_c <= 0:
        return
    if not getattr(kv_cache, "_yuzuri_cpu_p12", False):
        torch.index_select(cpu_kv, 0, c_ids, out=pin_buf[:n_c])
        dst_gpu.copy_(pin_buf[:n_c], non_blocking=False)
        return
    if lib is None:
        lib = _load_qsa_span_lib()
    if lib is None or not hasattr(lib, "p12_ovf_unpack_blocks_cuda") or not hasattr(lib, "p12_ovf_gather_blocks_cpu"):
        _read_cpu_overflow_blocks(kv_cache, cpu_kv, c_ids, pin_buf[:n_c], page_size, lib)
        dst_gpu.copy_(pin_buf[:n_c], non_blocking=False)
        return

    dev = dst_gpu.device
    edim = int(kv_cache._yuzuri_cpu_p12_elem_dim)
    p12_tok_b = int(kv_cache._yuzuri_cpu_p12_tok_bytes)
    p12_blk_b = 2 * int(page_size) * p12_tok_b
    is_bf16 = 1 if kv_cache.dtype == torch.bfloat16 else 0
    chunk_blks = 128  # 2 x 128 x 25.6 KiB = 6.4 MiB total GPU ring (2x fewer launches)
    ckey = (dev.index or 0, p12_blk_b)
    ring = _P12_PREFILL_UNPACK_CACHE.get(ckey)
    if ring is None:
        cbytes = chunk_blks * p12_blk_b
        ring = (
            [torch.empty((cbytes,), dtype=torch.uint8, pin_memory=True) for _ in range(2)],
            [torch.empty((cbytes,), dtype=torch.uint8, device=dev) for _ in range(2)],
            [torch.cuda.Event() for _ in range(2)],
        )
        _P12_PREFILL_UNPACK_CACHE[ckey] = ring
    pins, gpus, evs = ring
    ids_i64 = c_ids.to("cpu", dtype=torch.int64).contiguous()
    stream = torch.cuda.current_stream(dev)
    st_ptr = int(stream.cuda_stream)
    slot = 0
    for off in range(0, n_c, chunk_blks):
        cnt = min(chunk_blks, n_c - off)
        nbytes = cnt * p12_blk_b
        evs[slot].synchronize()
        lib.p12_ovf_gather_blocks_cpu(
            cpu_kv.data_ptr(),
            pins[slot].data_ptr(),
            ids_i64.data_ptr() + off * 8,
            cnt,
            p12_blk_b,
        )
        gpus[slot][:nbytes].copy_(pins[slot][:nbytes], non_blocking=True)
        err = lib.p12_ovf_unpack_blocks_cuda(
            gpus[slot].data_ptr(),
            dst_gpu[off].data_ptr(),
            cnt,
            int(page_size),
            edim,
            p12_tok_b,
            is_bf16,
            st_ptr,
        )
        if err != 0:
            raise RuntimeError(f"p12_ovf_unpack_blocks_cuda failed with CUDA error {err}")
        evs[slot].record(stream)
        slot ^= 1

def compute_split(num_blocks: int, total_bytes: int, overflow_bytes: int) -> tuple[int, int]:
    """Deterministically split num_blocks into (n_gpu, n_cpu) from total_bytes and overflow_bytes."""
    if overflow_bytes <= 0 or num_blocks <= 4 or total_bytes <= 0:
        return num_blocks, 0
    bytes_per_block = total_bytes // num_blocks
    if bytes_per_block <= 0:
        return num_blocks, 0
    n_cpu = overflow_bytes // bytes_per_block
    # Keep at least 2 GPU blocks (null block 0 + at least 1 active GPU block).
    n_cpu = min(n_cpu, max(0, num_blocks - 2))
    return num_blocks - n_cpu, n_cpu


def _is_gpu_pinned_kv_tensor(kv_cache_tensor) -> bool:
    """Small QSA indexer caches (raw ring & 4x-compressed keys) stay 100% GPU-resident."""
    return any(
        ("raw_key_cache" in name or "compressed_key_cache" in name)
        for name in getattr(kv_cache_tensor, "shared_by", ())
    )


def _compute_split_for_config(kv_cache_config, overflow_bytes: int) -> tuple[int, int, bool]:
    """Compute (n_gpu, n_cpu, keep_indexer_gpu) consistently in EngineCore and Workers."""
    non_host = [t for t in kv_cache_config.kv_cache_tensors if not getattr(t, "host_backed", False)]
    pinned = [t for t in non_host if _is_gpu_pinned_kv_tensor(t)]
    splittable = [t for t in non_host if not _is_gpu_pinned_kv_tensor(t)]
    total_bytes = sum(t.size for t in non_host)
    if pinned and splittable:
        pinned_bytes = sum(t.size for t in pinned)
        split_bytes = sum(t.size for t in splittable)
        gpu_budget_total = max(0, total_bytes - overflow_bytes)
        gpu_for_split = gpu_budget_total - pinned_bytes
        if gpu_for_split > 0:
            cpu_for_split = max(0, split_bytes - gpu_for_split)
            n_gpu, n_cpu = compute_split(kv_cache_config.num_blocks, split_bytes, cpu_for_split)
            return n_gpu, n_cpu, True
    n_gpu, n_cpu = compute_split(kv_cache_config.num_blocks, total_bytes, overflow_bytes)
    return n_gpu, n_cpu, False




def _current_overflow_bytes() -> int:
    import sys
    facade = sys.modules.get("yuzuri_1cat.hooks.cpu_overflow_kv")
    fn = getattr(facade, "_overflow_bytes", None) if facade is not None else None
    return fn() if (fn is not None and fn is not _overflow_bytes) else _overflow_bytes()
