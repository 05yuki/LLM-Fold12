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


def _gather_chunk_kv(
    gpu_kv,
    cpu_kv,
    n_gpu: int,
    b_ids_gpu,
    b_ids_cpu_list: list[int],
    dtype_view,
    out_dtype,
    dev,
):
    """Gather K and V for a block slice from GPU VRAM and/or pinned CPU overflow."""
    import torch

    if all(b < n_gpu for b in b_ids_cpu_list):
        sub = gpu_kv[b_ids_gpu]
        k = sub[:, 0]
        v = sub[:, 1]
    elif all(b >= n_gpu for b in b_ids_cpu_list):
        c_idx = torch.tensor([b - n_gpu for b in b_ids_cpu_list], dtype=torch.long)
        sub = cpu_kv[c_idx].to(dev, non_blocking=cpu_kv.is_pinned())
        k = sub[:, 0]
        v = sub[:, 1]
    else:
        nb = len(b_ids_cpu_list)
        sub = torch.empty((nb, *gpu_kv.shape[1:]), dtype=gpu_kv.dtype, device=dev)
        g_pos = [i for i, b in enumerate(b_ids_cpu_list) if b < n_gpu]
        c_pos = [i for i, b in enumerate(b_ids_cpu_list) if b >= n_gpu]
        if g_pos:
            gp = torch.tensor(g_pos, dtype=torch.long, device=dev)
            gb = torch.tensor([b_ids_cpu_list[i] for i in g_pos], dtype=torch.long, device=dev)
            sub[gp] = gpu_kv[gb]
        if c_pos:
            cp = torch.tensor(c_pos, dtype=torch.long, device=dev)
            cb = torch.tensor([b_ids_cpu_list[i] - n_gpu for i in c_pos], dtype=torch.long)
            sub[cp] = cpu_kv[cb].to(dev, non_blocking=cpu_kv.is_pinned())
        k = sub[:, 0]
        v = sub[:, 1]

    if dtype_view is not None and k.dtype != dtype_view:
        k = k.view(dtype_view)
        v = v.view(dtype_view)
    return k.to(out_dtype), v.to(out_dtype)


def overflow_attention_req(
    q,
    gpu_kv,
    cpu_kv,
    n_gpu: int,
    out,
    seq_len: int,
    scale: float,
    window: int,
    block_table_1d,
    softcap: float = 0.0,
    kb: int = 1024,
    dtype_view=None,
    k_descale=None,
    v_descale=None,
):
    """Chunked online-softmax attention reading blocks from GPU VRAM + pinned CPU overflow."""
    import torch

    M, Hq, D = q.shape
    BS, G = gpu_kv.shape[2], gpu_kv.shape[3]
    n = Hq // G
    dev = q.device
    comp_dtype = torch.float16 if q.dtype not in (torch.float16, torch.bfloat16, torch.float32) else q.dtype
    Q = q.to(comp_dtype).view(M, G, n, D).permute(1, 2, 0, 3).reshape(G, n * M, D)
    q0 = seq_len - M
    lo = max(0, q0 - window + 1) if window > 0 else 0
    lo -= lo % BS
    kb = max(BS, kb - (kb % BS))
    m = torch.full((G, n * M), float("-inf"), device=dev, dtype=torch.float32)
    l = torch.zeros((G, n * M), device=dev, dtype=torch.float32)
    acc = torch.zeros((G, n * M, D), device=dev, dtype=torch.float32)
    qpos = q0 + torch.arange(M, device=dev)
    ks_t = k_descale.float().reshape(-1, 1, 1) if k_descale is not None else None
    vs_t = v_descale.float().reshape(-1, 1, 1) if v_descale is not None else None

    # Copy active block table slice to CPU once per request.
    n_active_blks = (seq_len + BS - 1) // BS
    bt_cpu = block_table_1d[:n_active_blks].cpu().tolist()

    for s in range(lo, seq_len, kb):
        e = min(seq_len, s + kb)
        b0 = s // BS
        b1 = (e + BS - 1) // BS
        b_list = bt_cpu[b0:b1]
        b_gpu = block_table_1d[b0:b1].long()
        K_blk, V_blk = _gather_chunk_kv(
            gpu_kv, cpu_kv, n_gpu, b_gpu, b_list, dtype_view, comp_dtype, dev
        )
        K = K_blk.reshape(-1, G, D)[: e - s].transpose(0, 1)
        V = V_blk.reshape(-1, G, D)[: e - s].transpose(0, 1)
        S = torch.bmm(Q, K.transpose(1, 2)).float().mul_(scale)
        if ks_t is not None:
            S.mul_(ks_t)
        if softcap and softcap > 0:
            S = torch.tanh_(S.div_(softcap)).mul_(softcap)
        if e > q0 + 1 or (window > 0 and s < q0 + M - window):
            kpos = torch.arange(s, e, device=dev)
            bad = kpos[None, :] > qpos[:, None]
            if window > 0:
                bad |= (qpos[:, None] - kpos[None, :]) >= window
            S.view(G, n, M, e - s).masked_fill_(bad, float("-inf"))
        mn = torch.maximum(m, S.amax(2))
        a = torch.exp(m - mn).nan_to_num_(nan=0.0)
        S.sub_(mn[:, :, None]).exp_().nan_to_num_(nan=0.0)
        l.mul_(a).add_(S.sum(2))
        acc.mul_(a[:, :, None]).add_(torch.bmm(S.to(comp_dtype), V))
        m = mn
    acc.div_(l[:, :, None])
    if vs_t is not None:
        acc.mul_(vs_t)
    out.copy_(acc.view(G, n, M, D).permute(2, 0, 1, 3).reshape(M, Hq, D).to(out.dtype))


# ---- Seam 1: kv_cache_utils.get_kv_cache_configs + 2-tier FreeKVCacheBlockQueue ----

def _hook_kv_utils(m) -> None:
    q_cls = getattr(m, "FreeKVCacheBlockQueue", None)
    has_cfg = hasattr(m, "get_kv_cache_configs")
    if _overflow_bytes() <= 0:
        if has_cfg:
            _seam.check(m, "get_kv_cache_configs", ["vllm_config", "kv_cache_specs", "available_memory"])
        if q_cls is not None:
            _seam.check(q_cls, "__init__", ["self", "blocks"])
            _seam.check(q_cls, "popleft", ["self"])
            _seam.check(q_cls, "popleft_n", ["self", "n"])
            _seam.check(q_cls, "remove", ["self", "block"])
            _seam.check(q_cls, "append", ["self", "block"])
            _seam.check(q_cls, "prepend_n", ["self", "blocks"])
            _seam.check(q_cls, "append_n", ["self", "blocks"])
            _seam.check(q_cls, "get_all_free_blocks", ["self"])
        return

    if has_cfg:
        def _make(orig):
            def get_kv_cache_configs(vllm_config, kv_cache_specs, available_memory):
                ob = _overflow_bytes()
                expanded = [mem + ob for mem in available_memory]
                cfgs = orig(vllm_config, kv_cache_specs, expanded)
                if cfgs:
                    n_gpu, n_cpu, _keep_idx = _compute_split_for_config(cfgs[0], ob)
                    _STATE["n_gpu"] = n_gpu
                    _STATE["n_cpu"] = n_cpu
                    print(
                        f"[yuzuri-1cat] cpu_overflow_kv: total={cfgs[0].num_blocks} blocks "
                        f"(GPU={n_gpu}, CPU_overflow={n_cpu}, +{ob / (1 << 30):.2f} GiB/GPU pinned RAM)",
                        flush=True,
                    )
                return cfgs

            return get_kv_cache_configs

        _seam.wrap(m, "get_kv_cache_configs", ["vllm_config", "kv_cache_specs", "available_memory"], _make)

    if q_cls is None:
        return

    # Maintain strict O(1) GPU-first 2-tier LRU eviction inside FreeKVCacheBlockQueue.
    # Without this, prefix-cached GPU blocks appended to the tail end up behind uncached
    # CPU overflow blocks, causing popleft() to hand out CPU blocks while >90% of GPU
    # VRAM is free in the prefix cache.

    def _make_init(orig):
        def __init__(self, blocks):
            n_gpu = _STATE.get("n_gpu_kernel") or _STATE["n_gpu"]
            if n_gpu > 0 and not getattr(self, "_yuzuri_subq", False):
                gpu_blks = [b for b in blocks if b.block_id < n_gpu]
                cpu_blks = [b for b in blocks if b.block_id >= n_gpu]
                gq = q_cls.__new__(q_cls)
                gq._yuzuri_subq = True
                orig(gq, gpu_blks)
                cq = q_cls.__new__(q_cls)
                cq._yuzuri_subq = True
                orig(cq, cpu_blks)
                self._yuzuri_gpu_q = gq
                self._yuzuri_cpu_q = cq
                self._yuzuri_n_gpu = n_gpu
                self.num_free_blocks = gq.num_free_blocks + cq.num_free_blocks
                return
            self._yuzuri_gpu_q = None
            self._yuzuri_cpu_q = None
            self._yuzuri_n_gpu = 0
            orig(self, blocks)

        return __init__

    def _make_popleft(orig):
        def popleft(self):
            gq = getattr(self, "_yuzuri_gpu_q", None)
            if gq is None:
                return orig(self)
            cq = self._yuzuri_cpu_q
            if gq.num_free_blocks > 0:
                blk = orig(gq)
            else:
                blk = orig(cq)
            self.num_free_blocks = gq.num_free_blocks + cq.num_free_blocks
            return blk

        return popleft

    def _make_popleft_n(orig):
        def popleft_n(self, n):
            gq = getattr(self, "_yuzuri_gpu_q", None)
            if gq is None:
                return orig(self, n)
            if n == 0:
                return []
            cq = self._yuzuri_cpu_q
            assert self.num_free_blocks >= n
            take_g = min(n, gq.num_free_blocks)
            ret = orig(gq, take_g) if take_g > 0 else []
            rem = n - take_g
            if rem > 0:
                ret.extend(orig(cq, rem))
            self.num_free_blocks = gq.num_free_blocks + cq.num_free_blocks
            return ret

        return popleft_n

    def _make_remove(orig):
        def remove(self, block):
            gq = getattr(self, "_yuzuri_gpu_q", None)
            if gq is None:
                return orig(self, block)
            cq = self._yuzuri_cpu_q
            if block.block_id < self._yuzuri_n_gpu:
                orig(gq, block)
            else:
                orig(cq, block)
            self.num_free_blocks = gq.num_free_blocks + cq.num_free_blocks

        return remove

    def _make_append(orig):
        def append(self, block):
            gq = getattr(self, "_yuzuri_gpu_q", None)
            if gq is None:
                return orig(self, block)
            cq = self._yuzuri_cpu_q
            if block.block_id < self._yuzuri_n_gpu:
                orig(gq, block)
            else:
                orig(cq, block)
            self.num_free_blocks = gq.num_free_blocks + cq.num_free_blocks

        return append

    def _make_prepend_n(orig):
        def prepend_n(self, blocks):
            gq = getattr(self, "_yuzuri_gpu_q", None)
            if gq is None:
                return orig(self, blocks)
            if not blocks:
                return
            cq = self._yuzuri_cpu_q
            n_gpu = self._yuzuri_n_gpu
            g = [b for b in blocks if b.block_id < n_gpu]
            c = [b for b in blocks if b.block_id >= n_gpu]
            if g:
                orig(gq, g)
            if c:
                orig(cq, c)
            self.num_free_blocks = gq.num_free_blocks + cq.num_free_blocks

        return prepend_n

    def _make_append_n(orig):
        def append_n(self, blocks):
            gq = getattr(self, "_yuzuri_gpu_q", None)
            if gq is None:
                return orig(self, blocks)
            if not blocks:
                return
            cq = self._yuzuri_cpu_q
            n_gpu = self._yuzuri_n_gpu
            g = [b for b in blocks if b.block_id < n_gpu]
            c = [b for b in blocks if b.block_id >= n_gpu]
            if g:
                orig(gq, g)
            if c:
                orig(cq, c)
            self.num_free_blocks = gq.num_free_blocks + cq.num_free_blocks

        return append_n

    def _make_get_all(orig):
        def get_all_free_blocks(self):
            gq = getattr(self, "_yuzuri_gpu_q", None)
            if gq is None:
                return orig(self)
            return orig(gq) + orig(self._yuzuri_cpu_q)

        return get_all_free_blocks

    _seam.wrap(q_cls, "__init__", ["self", "blocks"], _make_init)
    _seam.wrap(q_cls, "popleft", ["self"], _make_popleft)
    _seam.wrap(q_cls, "popleft_n", ["self", "n"], _make_popleft_n)
    _seam.wrap(q_cls, "remove", ["self", "block"], _make_remove)
    _seam.wrap(q_cls, "append", ["self", "block"], _make_append)
    _seam.wrap(q_cls, "prepend_n", ["self", "blocks"], _make_prepend_n)
    _seam.wrap(q_cls, "append_n", ["self", "blocks"], _make_append_n)
    _seam.wrap(q_cls, "get_all_free_blocks", ["self"], _make_get_all)


# ---- Seam 2: block_pool.BlockPool.free_blocks (GPU-first) -----------------

def _hook_block_pool(m) -> None:
    cls = getattr(m, "BlockPool", None)
    if cls is None:
        raise _seam.SeamError("yuzuri-1cat: block_pool has no BlockPool")
    if _overflow_bytes() <= 0:
        _seam.check(cls, "free_blocks", ["self", "ordered_blocks", "reuse_first"])
        return

    def _make_free(orig):
        def free_blocks(self, ordered_blocks, reuse_first=False):
            n_gpu = _STATE["n_gpu"]
            if n_gpu > 0:
                blks = list(ordered_blocks)
                # Keep GPU blocks ahead of CPU overflow blocks in the free queue
                # so normal requests always reuse GPU VRAM first.
                blks.sort(key=lambda b: b.block_id >= n_gpu)
                return orig(self, blks, reuse_first=reuse_first)
            return orig(self, ordered_blocks, reuse_first=reuse_first)

        return free_blocks

    _seam.wrap(cls, "free_blocks", ["self", "ordered_blocks", "reuse_first"], _make_free)


# ---- Seam 3: GPUModelRunner allocation + per-step CUDA graph guard --------

def _hook_runner(m) -> None:
    cls = getattr(m, "GPUModelRunner", None)
    if cls is None:
        raise _seam.SeamError("yuzuri-1cat: gpu_model_runner has no GPUModelRunner")
    if _overflow_bytes() <= 0:
        _seam.check(cls, "_allocate_kv_cache_tensors", ["self", "kv_cache_config"])
        _seam.check(cls, "_reshape_kv_cache_tensors", ["self", "kv_cache_raw_tensors", "kernel_block_sizes"])
        _seam.check(cls, "_determine_batch_execution_and_padding", ["self", "num_tokens", "num_reqs", "..."])
        return

    import torch

    def _make_alloc(orig):
        def _allocate_kv_cache_tensors(self, kv_cache_config):
            ob = _overflow_bytes()
            n_gpu, n_cpu, keep_idx = _compute_split_for_config(kv_cache_config, ob)
            if n_cpu <= 0:
                return orig(self, kv_cache_config)

            _STATE["n_gpu"] = n_gpu
            _STATE["n_cpu"] = n_cpu
            _STATE["cpu_raw"] = {}

            kv_cache_raw_tensors = m.allocate_host_kv_cache_pool(kv_cache_config, self.device)
            num_blocks = kv_cache_config.num_blocks
            gpu_bytes_tot = 0
            cpu_bytes_tot = 0
            for kv_cache_tensor in kv_cache_config.kv_cache_tensors:
                if kv_cache_tensor.host_backed:
                    continue
                if keep_idx and _is_gpu_pinned_kv_tensor(kv_cache_tensor):
                    gpu_t = torch.zeros(kv_cache_tensor.size, dtype=torch.int8, device=self.device)
                    gpu_bytes_tot += kv_cache_tensor.size
                    for layer_name in kv_cache_tensor.shared_by:
                        kv_cache_raw_tensors[layer_name] = gpu_t
                    continue
                per_blk = kv_cache_tensor.size // num_blocks
                gpu_size = per_blk * n_gpu
                cpu_size = kv_cache_tensor.size - gpu_size
                gpu_t = torch.zeros(gpu_size, dtype=torch.int8, device=self.device)
                cpu_t = _alloc_cpu_overflow(cpu_size, _use_pinned_overflow(ob))
                gpu_bytes_tot += gpu_size
                cpu_bytes_tot += cpu_size
                for layer_name in kv_cache_tensor.shared_by:
                    kv_cache_raw_tensors[layer_name] = gpu_t
                    _STATE["cpu_raw"][layer_name] = cpu_t

            print(
                f"[yuzuri-1cat] allocated 2-tier KV on {self.device}: GPU={n_gpu} blocks "
                f"({gpu_bytes_tot / (1 << 30):.2f} GiB, keep_indexer_gpu={keep_idx}) + "
                f"CPU_overflow={n_cpu} blocks ({cpu_bytes_tot / (1 << 30):.2f} GiB)",
                flush=True,
            )
            return kv_cache_raw_tensors

        return _allocate_kv_cache_tensors

    def _make_reshape(orig):
        def _reshape_kv_cache_tensors(self, kv_cache_raw_tensors, kernel_block_sizes):
            kv_caches = orig(self, kv_cache_raw_tensors, kernel_block_sizes)
            n_gpu = _STATE["n_gpu"]
            n_cpu = _STATE["n_cpu"]
            cpu_raw_map = _STATE["cpu_raw"]
            if n_cpu <= 0 or not cpu_raw_map:
                return kv_caches

            # Reshape each pinned CPU overflow tensor to match its GPU counterpart.
            # Hybrid Mamba/GDN layers return a list/tuple of state tensors ([conv, ssm])
            # and always stay GPU-resident (block_id < n_gpu via GPU-first FreeKVCacheBlockQueue).
            for layer_name, gpu_t in kv_caches.items():
                if isinstance(gpu_t, (list, tuple)):
                    continue
                cpu_raw = cpu_raw_map.get(layer_name)
                if cpu_raw is None or n_gpu <= 0:
                    continue
                if gpu_t.ndim >= 2 and gpu_t.shape[0] == 2 and gpu_t.shape[1] >= n_gpu and (gpu_t.shape[1] % n_gpu) == 0:
                    blk_dim = 1
                elif gpu_t.shape[0] >= n_gpu and (gpu_t.shape[0] % n_gpu) == 0:
                    blk_dim = 0
                else:
                    continue
                ratio = gpu_t.shape[blk_dim] // n_gpu
                n_gpu_k = n_gpu * ratio
                n_cpu_k = n_cpu * ratio
                _STATE["n_gpu_kernel"] = max(_STATE.get("n_gpu_kernel", 0), n_gpu_k)
                cpu_shape = list(gpu_t.shape)
                cpu_shape[blk_dim] = n_cpu_k
                cpu_shape = tuple(cpu_shape)
                cpu_typed = cpu_raw.view(gpu_t.dtype)
                if gpu_t.is_contiguous():
                    cpu_view = cpu_typed.view(cpu_shape)
                else:
                    cpu_view = torch.as_strided(
                        cpu_typed, size=cpu_shape, stride=gpu_t.stride()
                    )
                gpu_t._yuzuri_cpu_overflow = cpu_view
                gpu_t._yuzuri_n_gpu = n_gpu_k
                _STATE.setdefault("layer_n_gpu", {})[layer_name] = n_gpu_k
                _uni_entry = (_STATE.get("unified_raw") or {}).get(layer_name)
                if _uni_entry is not None and blk_dim == 0 and gpu_t.is_contiguous():
                    _backing, _hot_vllm = _uni_entry
                    _hot_k = _hot_vllm * ratio
                    _uni_shape = (n_gpu_k + _hot_k, *gpu_t.shape[1:])
                    _uni_view = _backing.view(gpu_t.dtype).view(_uni_shape)
                    gpu_t._yuzuri_unified_kv = _uni_view
                    gpu_t._yuzuri_hot_blocks = _hot_k
            return kv_caches

        return _reshape_kv_cache_tensors

    def _make_dispatch(orig):
        def _determine_batch_execution_and_padding(
            self,
            num_tokens,
            num_reqs,
            num_scheduled_tokens_np,
            max_num_scheduled_tokens,
            use_cascade_attn,
            allow_microbatching=True,
            force_eager=False,
            force_uniform_decode=None,
            force_has_lora=None,
            force_num_active_loras=None,
            num_encoder_reqs=0,
            attention_context_len=None,
        ):
            n_gpu = _STATE["n_gpu"]
            has_overflow = False
            if n_gpu > 0 and num_reqs > 0 and force_uniform_decode is None:
                ib = getattr(self, "input_batch", None)
                mbt = getattr(ib, "block_table", None) if ib is not None else None
                bts = getattr(mbt, "block_tables", None) if mbt is not None else None
                _ovf_dbg = None
                if bts:
                    for gi, bt in enumerate(bts):
                        nb_arr = getattr(bt, "num_blocks_per_row", None)
                        bt_np = bt.block_table.np
                        n_gpu_bt = _STATE.get("n_gpu_kernel") or (_STATE["n_gpu"] * int(getattr(bt, "blocks_per_kv_block", 1) or 1))
                        for r in range(num_reqs):
                            nb = int(nb_arr[r]) if nb_arr is not None else bt_np.shape[1]
                            if nb <= 0:
                                continue
                            row = bt_np[r, :nb]
                            if (row >= n_gpu_bt).any():
                                has_overflow = True
                                _ovf_dbg = (gi, r, nb, int(row.max()), n_gpu_bt)
                                break
                        if has_overflow:
                            break
            _STATE["step_has_overflow"] = has_overflow
            _cg_disp = getattr(self, "cudagraph_dispatcher", None)
            _orig_cg_dispatch = None
            if has_overflow:
                from vllm.config import CUDAGraphMode as _CGMode
                _use_pw = (
                    _cg_disp is not None
                    and hasattr(_cg_disp, "dispatch")
                    and getattr(getattr(self, "compilation_config", None), "cudagraph_mode", None)
                    == _CGMode.FULL_AND_PIECEWISE
                )
                if not _STATE["logged_overflow"]:
                    mode_lbl = "downgrading FULL->PIECEWISE" if _use_pw else "forcing eager step"
                    print(
                        f"[yuzuri-1cat] cpu_overflow_kv: emergency CPU overflow active "
                        f"({mode_lbl} for CPU-backed blocks, dbg={_ovf_dbg})",
                        flush=True,
                    )
                    _STATE["logged_overflow"] = True
                if _use_pw:
                    _orig_cg_dispatch = _cg_disp.dispatch
                    def _no_full_dispatch(*d_args, **d_kwargs):
                        inv = set(d_kwargs.get("invalid_modes") or ())
                        inv.add(_CGMode.FULL)
                        d_kwargs["invalid_modes"] = inv
                        return _orig_cg_dispatch(*d_args, **d_kwargs)
                    _cg_disp.dispatch = _no_full_dispatch
                else:
                    force_eager = True
            try:
                _res = orig(
                self,
                num_tokens,
                num_reqs,
                num_scheduled_tokens_np,
                max_num_scheduled_tokens,
                use_cascade_attn,
                allow_microbatching=allow_microbatching,
                force_eager=force_eager,
                force_uniform_decode=force_uniform_decode,
                force_has_lora=force_has_lora,
                force_num_active_loras=force_num_active_loras,
                num_encoder_reqs=num_encoder_reqs,
                attention_context_len=attention_context_len,
            )
                if has_overflow and not _STATE.get("logged_ovf_cg") and num_tokens <= 8:
                    _STATE["logged_ovf_cg"] = True
                    print(f"[yuzuri-1cat] overflow decode cg_mode={_res[0]} num_tokens={num_tokens}", flush=True)
                return _res
            finally:
                if _orig_cg_dispatch is not None:
                    _cg_disp.dispatch = _orig_cg_dispatch

        return _determine_batch_execution_and_padding

    if hasattr(cls, "use_uniform_kv_cache"):
        _seam.check(cls, "use_uniform_kv_cache", ["attn_groups", "cache_dtype"])
        _seam.put(cls, "use_uniform_kv_cache", staticmethod(lambda attn_groups, cache_dtype: False))
    _seam.wrap(cls, "_allocate_kv_cache_tensors", ["self", "kv_cache_config"], _make_alloc)
    _seam.wrap(
        cls,
        "_reshape_kv_cache_tensors",
        ["self", "kv_cache_raw_tensors", "kernel_block_sizes"],
        _make_reshape,
    )
    _seam.wrap(
        cls,
        "_determine_batch_execution_and_padding",
        ["self", "num_tokens", "num_reqs", "..."],
        _make_dispatch,
    )


# ---- Seam 4: TritonAttentionImpl store & forward --------------------------

def _hook_triton_attn(m) -> None:
    cls = getattr(m, "TritonAttentionImpl", None)
    if cls is None:
        raise _seam.SeamError("yuzuri-1cat: triton_attn has no TritonAttentionImpl")
    if _overflow_bytes() <= 0:
        _seam.check(cls, "do_kv_cache_update", ["self", "layer", "key", "value", "kv_cache", "slot_mapping"])
        _seam.check(cls, "forward", ["self", "layer", "query", "key", "value", "kv_cache", "attn_metadata", "output", "..."])
        return

    import torch

    kb = int(os.environ.get("YUZURI_1CAT_CPU_OVERFLOW_KB", "1024"))

    def _make_store(orig):
        def do_kv_cache_update(self, layer, key, value, kv_cache, slot_mapping):
            cpu_kv = getattr(kv_cache, "_yuzuri_cpu_overflow", None)
            if (
                not _STATE["step_has_overflow"]
                or cpu_kv is None
                or _is_cuda_capturing()
            ):
                return orig(self, layer, key, value, kv_cache, slot_mapping)

            n_gpu = kv_cache._yuzuri_n_gpu
            bs = kv_cache.shape[2]
            limit = n_gpu * bs
            is_cpu = slot_mapping >= limit
            if not is_cpu.any():
                return orig(self, layer, key, value, kv_cache, slot_mapping)

            # 1. Store GPU-resident slots via the native path (padding out CPU slots with -1).
            gpu_slots = torch.where(is_cpu, torch.full_like(slot_mapping, -1), slot_mapping)
            orig(self, layer, key, value, kv_cache, gpu_slots)

            # 2. Store CPU overflow slots into pinned host RAM.
            idx = is_cpu.nonzero(as_tuple=False).squeeze(-1)
            c_slots = slot_mapping[idx].cpu()
            blks = (c_slots // bs) - n_gpu
            offs = c_slots % bs
            k_sel = key[idx]
            v_sel = value[idx]
            if m.is_quantized_kv_cache(self.kv_cache_dtype):
                ks = getattr(layer, "_k_scale", None)
                vs = getattr(layer, "_v_scale", None)
                if ks is not None:
                    k_sel = (k_sel.float() / ks.float()).to(self.fp8_dtype).view(cpu_kv.dtype)
                else:
                    k_sel = k_sel.to(self.fp8_dtype).view(cpu_kv.dtype)
                if vs is not None:
                    v_sel = (v_sel.float() / vs.float()).to(self.fp8_dtype).view(cpu_kv.dtype)
                else:
                    v_sel = v_sel.to(self.fp8_dtype).view(cpu_kv.dtype)
            else:
                k_sel = k_sel.to(cpu_kv.dtype)
                v_sel = v_sel.to(cpu_kv.dtype)

            cpu_kv[blks, 0, offs] = k_sel.cpu()
            cpu_kv[blks, 1, offs] = v_sel.cpu()

        return do_kv_cache_update

    def _make_forward(orig):
        def forward(
            self,
            layer,
            query,
            key,
            value,
            kv_cache,
            attn_metadata,
            output,
            output_scale=None,
            output_block_scale=None,
        ):
            cpu_kv = getattr(kv_cache, "_yuzuri_cpu_overflow", None)
            if (
                not _STATE["step_has_overflow"]
                or cpu_kv is None
                or attn_metadata is None
                or output is None
                or _is_cuda_capturing()
            ):
                return orig(
                    self,
                    layer,
                    query,
                    key,
                    value,
                    kv_cache,
                    attn_metadata,
                    output,
                    output_scale=output_scale,
                    output_block_scale=output_block_scale,
                )

            n_gpu = kv_cache._yuzuri_n_gpu
            q_start_loc = attn_metadata.query_start_loc.cpu().tolist()
            seq_lens = attn_metadata.seq_lens.cpu().tolist()
            bt = attn_metadata.block_table
            sw = self.sliding_window
            window = (1 + sw[0]) if (sw is not None and sw[0] >= 0) else 0
            softcap = getattr(self, "logits_soft_cap", None) or 0.0
            is_q = m.is_quantized_kv_cache(self.kv_cache_dtype)
            dtype_view = self.fp8_dtype if is_q else None
            k_des = getattr(layer, "_k_scale", None) if is_q else None
            v_des = getattr(layer, "_v_scale", None) if is_q else None

            for r, slen in enumerate(seq_lens):
                qs, qe = q_start_loc[r], q_start_loc[r + 1]
                if qe <= qs:
                    continue
                overflow_attention_req(
                    query[qs:qe],
                    kv_cache,
                    cpu_kv,
                    n_gpu,
                    output[qs:qe],
                    int(slen),
                    self.scale,
                    window,
                    bt[r],
                    softcap=softcap,
                    kb=kb,
                    dtype_view=dtype_view,
                    k_descale=k_des,
                    v_descale=v_des,
                )
            return output

        return forward

    _seam.wrap(cls, "do_kv_cache_update", ["self", "layer", "key", "value", "kv_cache", "slot_mapping"], _make_store)
    _seam.wrap(
        cls,
        "forward",
        ["self", "layer", "query", "key", "value", "kv_cache", "attn_metadata", "output", "..."],
        _make_forward,
    )


# ---- Seam 3b: v2 ModelRunner (vllm.v1.worker.gpu.attn_utils) --------------

def _hook_attn_utils_v2(m) -> None:
    if _overflow_bytes() <= 0:
        _seam.check(m, "_allocate_kv_cache", ["kv_cache_config", "shared_layers", "device"])
        _seam.check(m, "_reshape_kv_cache", ["attn_groups", "kv_cache_raw_tensors", "..."])
        _seam.check(m, "build_attn_metadata", ["attn_groups", "num_reqs", "num_tokens", "..."])
        return

    import torch

    def _make_alloc_v2(orig):
        def _allocate_kv_cache(kv_cache_config, shared_layers, device):
            ob = _overflow_bytes()
            active_tensors = [t for t in kv_cache_config.kv_cache_tensors if not t.host_backed]
            total_bytes = sum(t.size for t in active_tensors)
            if total_bytes <= ob or kv_cache_config.num_blocks <= 1:
                return orig(kv_cache_config, shared_layers, device)

            # Use the exact same split calculation as EngineCore (_compute_split_for_config)
            # so EngineCore FreeKVCacheBlockQueue n_gpu == Worker GPU tensor block count.
            n_gpu, n_cpu, keep_idx = _compute_split_for_config(kv_cache_config, ob)
            if n_cpu <= 0:
                return orig(kv_cache_config, shared_layers, device)

            keep_gpu_tensors = [t for t in active_tensors if keep_idx and _is_gpu_pinned_kv_tensor(t)]
            split_tensors = [t for t in active_tensors if not (keep_idx and _is_gpu_pinned_kv_tensor(t))]
            keep_gpu_bytes = sum(t.size for t in keep_gpu_tensors)
            num_blocks = kv_cache_config.num_blocks

            _STATE["n_gpu"] = n_gpu
            _STATE["n_cpu"] = n_cpu
            _STATE["cpu_raw"] = {}
            _STATE["unified_raw"] = {}
            _STATE["layer_n_gpu"] = {}
            _STATE["cpu_p12_meta"] = {}
            _STATE["shm_meta"] = {}

            _span_cache_on = os.environ.get("YUZURI_1CAT_QSA_SPAN_CACHE", "1") != "0"
            _hot_spans_cfg = int(os.environ.get("YUZURI_1CAT_QSA_HOT_SPANS", "2304"))
            _layer_bs = {}
            _layer_spec_info = {}
            _non_attn_layers = set()
            for _g in getattr(kv_cache_config, "kv_cache_groups", ()) or ():
                _spec = getattr(_g, "kv_cache_spec", None)
                _spec_name = type(_spec).__name__ if _spec is not None else ""
                _is_non_attn = ("Mamba" in _spec_name or "Linear" in _spec_name or "SSM" in _spec_name)
                _bs = int(getattr(_spec, "block_size", 0) or 0)
                _sub_specs = getattr(_spec, "kv_cache_specs", None)
                _kvh_top = int(getattr(_spec, "num_kv_heads", 0) or 0)
                _hd_top = int(getattr(_spec, "head_size", 0) or 0)
                _dt_top = getattr(_spec, "dtype", None)
                for _ln in getattr(_g, "layer_names", ()) or ():
                    if _is_non_attn or "linear_attn" in _ln or "mamba" in _ln or ".ple" in _ln:
                        _non_attn_layers.add(_ln)
                        continue
                    _sub = _sub_specs.get(_ln) if isinstance(_sub_specs, dict) else None
                    if _sub is None and isinstance(_sub_specs, dict) and _sub_specs:
                        _sub = next(iter(_sub_specs.values()))
                    _kvh = int(getattr(_sub, "num_kv_heads", 0) or 0) or _kvh_top
                    _hd = int(getattr(_sub, "head_size", 0) or 0) or _hd_top
                    _dt = getattr(_sub, "dtype", None) or _dt_top
                    _bs_l = _bs or int(getattr(_sub, "block_size", 0) or 0)
                    if _bs_l > 0:
                        _layer_bs[_ln] = _bs_l
                        if _kvh > 0 and _hd > 0 and _dt is not None:
                            _layer_spec_info[_ln] = (_bs_l, _kvh * _hd, _dt)
            _slib_hp = _load_qsa_span_lib()
            _pin_ovf = _use_pinned_overflow(ob)
            _p12_ok = _cpu_ovf_p12_enabled() and _slib_hp is not None and hasattr(_slib_hp, "p12_qsa_bridge_cuda_ext")
            _tp_rank, _tp_size, _kv_rep, _pair_id, _is_leader, _cpu_grp, _src_rank = _get_tp_kv_sharing_info()
            _want_shm = (
                _cpu_ovf_shm_enabled()
                and _kv_rep > 1
                and _cpu_grp is not None
                and _slib_hp is not None
                and hasattr(_slib_hp, "p12_shm_publish")
            )

            _split_plans = []
            _shm_pair_bytes = 0
            for _ti, kv_cache_tensor in enumerate(split_tensors):
                per_blk = kv_cache_tensor.size // num_blocks
                gpu_size = per_blk * n_gpu
                cpu_size = kv_cache_tensor.size - gpu_size
                _is_qsa_kv = (
                    keep_idx
                    and _span_cache_on
                    and per_blk > 0
                    and any(
                        (_ln not in _non_attn_layers and "linear_attn" not in _ln and "mamba" not in _ln and ".ple" not in _ln)
                        for _ln in kv_cache_tensor.shared_by
                    )
                )
                _bs0 = 32
                _elem_dim = 0
                _dt0 = None
                if _is_qsa_kv:
                    for _ln in kv_cache_tensor.shared_by:
                        if _ln in _non_attn_layers or "linear_attn" in _ln or "mamba" in _ln or ".ple" in _ln:
                            continue
                        if _ln in _layer_bs:
                            _bs0 = _layer_bs[_ln]
                        if _ln in _layer_spec_info:
                            _bs0, _elem_dim, _dt0 = _layer_spec_info[_ln]
                            break
                _tok_kv_raw = 2 * _elem_dim * 2 if _elem_dim > 0 else 0
                _use_p12 = (
                    _is_qsa_kv
                    and _p12_ok
                    and _elem_dim > 0
                    and (_elem_dim % 16) == 0
                    and _dt0 in (torch.float16, torch.bfloat16)
                    and _tok_kv_raw > 0
                    and (per_blk % _tok_kv_raw) == 0
                )
                _p12_tok_b = _p12_ovf_tok_bytes(_elem_dim) if _use_p12 else 0
                _toks_per_vllm_blk = (per_blk // _tok_kv_raw) if _use_p12 else 0
                _actual_cpu_size = (n_cpu * 2 * _toks_per_vllm_blk * _p12_tok_b) if _use_p12 else cpu_size
                _use_shm = _want_shm and _is_qsa_kv
                if _use_shm:
                    _shm_pair_bytes += _actual_cpu_size + 64
                _split_plans.append((kv_cache_tensor, per_blk, gpu_size, _actual_cpu_size, _is_qsa_kv, _bs0, _use_p12, _elem_dim, _p12_tok_b, _use_shm))

            _n_pairs = max(1, _tp_size // max(1, _kv_rep))
            _shm_force = os.environ.get("YUZURI_1CAT_CPU_OVERFLOW_SHM", "auto").strip().lower() in ("1", "true", "yes", "force")
            if _want_shm and _shm_pair_bytes > 0:
                _need_shm = _shm_pair_bytes * _n_pairs
                _avail_shm = _shm_avail_bytes()
                _need_priv = _shm_pair_bytes * _tp_size
                _host_avail = _host_avail_bytes()
                # If kernel tmpfs lacks 2 MiB THP (shmem_enabled=never), prefer private MADV_HUGEPAGE
                # whenever private p12 fits safely with >= 10 GiB headroom (e.g. 512K), and auto-switch
                # to 2-rank /dev/shm when private allocation would pressure RAM (e.g. 640K-1M).
                _priv_fits = (
                    (not _shm_force)
                    and (not _shmem_has_thp())
                    and _host_avail > 0
                    and (_need_priv + (10 << 30)) < _host_avail
                )
                _use_memfd = hasattr(os, "memfd_create")
                if _use_memfd:
                    _shm_cap_ok = (_host_avail <= 0) or (_need_shm < int(_host_avail * 0.92))
                else:
                    _shm_cap_ok = (_avail_shm > 0) and (_need_shm < int(_avail_shm * 0.92))
                if _priv_fits or (not _shm_cap_ok):
                    _want_shm = False
                    _split_plans = [(*row[:-1], False) for row in _split_plans]

            _shm_paths = {}
            _shm_mmaps = {}
            _shm_use_aligned = (
                _slib_hp is not None
                and hasattr(_slib_hp, "p12_shm_mmap_aligned")
                and hasattr(_slib_hp, "p12_shm_munmap")
            )
            if _want_shm and _shm_pair_bytes > 0:
                import socket as _socket
                import time as _time
                import torch.distributed as _dist
                _tok_box = [f"{os.getpid()}_{_time.time_ns()}" if _tp_rank == 0 else ""]
                _dist.broadcast_object_list(_tok_box, src=_src_rank, group=_cpu_grp)
                _tok = _tok_box[0]
                _align_2m = (2 << 20)
                _shm_rows = [
                    (_ti, (((row[3] + 64) + _align_2m - 1) & ~(_align_2m - 1)) if _shm_use_aligned else (row[3] + 64))
                    for _ti, row in enumerate(_split_plans)
                    if row[-1]
                ]
                _use_memfd_now = hasattr(os, "memfd_create") and hasattr(_socket, "AF_UNIX")
                if _use_memfd_now:
                    # Kernel-internal shm_mnt (memfd_create) obeys shmem_enabled=[advise] directly
                    # for 100% 2 MiB PMD mapping, bypasses /dev/shm mount options/quotas, and never
                    # leaves files behind on crash.
                    _sock_addr = chr(0) + f"yuzuri_kv_{_tok}_p{_pair_id}"
                    _srv = None
                    _open_fds = []
                    if _is_leader:
                        _srv = _socket.socket(_socket.AF_UNIX, _socket.SOCK_STREAM)
                        _srv.settimeout(60.0)
                        _srv.bind(_sock_addr)
                        _srv.listen(max(1, _kv_rep - 1))
                        for _ti, _map_b in _shm_rows:
                            _fd = os.memfd_create(f"yuzuri_kv_p{_pair_id}_t{_ti}", 0)
                            os.ftruncate(_fd, _map_b)
                            _shm_mmaps[_ti] = _map_shared_shm(_fd, _map_b, _slib_hp)
                            _open_fds.append(_fd)
                    _dist.barrier(group=_cpu_grp)
                    if _is_leader:
                        try:
                            for _ in range(max(0, _kv_rep - 1)):
                                _conn, _ = _srv.accept()
                                try:
                                    _conn.settimeout(60.0)
                                    _send_shm_fds(_conn, _open_fds)
                                    _conn.recv(1)
                                finally:
                                    _conn.close()
                        finally:
                            _srv.close()
                            for _fd in _open_fds:
                                try:
                                    os.close(_fd)
                                except OSError:
                                    pass
                    else:
                        _cli = _socket.socket(_socket.AF_UNIX, _socket.SOCK_STREAM)
                        _cli.settimeout(60.0)
                        try:
                            _cli.connect(_sock_addr)
                            _rfds = _recv_shm_fds(_cli, len(_shm_rows))
                            _cli.sendall(b"A")
                        finally:
                            _cli.close()
                        for (_ti, _map_b), _fd in zip(_shm_rows, _rfds):
                            try:
                                _shm_mmaps[_ti] = _map_shared_shm(_fd, _map_b, _slib_hp)
                            finally:
                                os.close(_fd)
                    _dist.barrier(group=_cpu_grp)
                else:
                    if _is_leader:
                        for _ti, _map_b in _shm_rows:
                            _sp = f"/dev/shm/yuzuri_kv_{_tok}_p{_pair_id}_t{_ti}"
                            _fd = os.open(_sp, os.O_RDWR | os.O_CREAT | os.O_TRUNC, 0o600)
                            try:
                                os.ftruncate(_fd, _map_b)
                                _mm = _map_shared_shm(_fd, _map_b, _slib_hp)
                            finally:
                                os.close(_fd)
                            _shm_paths[_ti] = _sp
                            _shm_mmaps[_ti] = _mm
                    _dist.barrier(group=_cpu_grp)
                    if not _is_leader:
                        for _ti, _map_b in _shm_rows:
                            _sp = f"/dev/shm/yuzuri_kv_{_tok}_p{_pair_id}_t{_ti}"
                            _fd = os.open(_sp, os.O_RDWR)
                            try:
                                _mm = _map_shared_shm(_fd, _map_b, _slib_hp)
                            finally:
                                os.close(_fd)
                            _shm_mmaps[_ti] = _mm
                    _dist.barrier(group=_cpu_grp)
                    if _is_leader:
                        for _sp in _shm_paths.values():
                            try:
                                os.unlink(_sp)
                            except OSError:
                                pass
                _STATE.setdefault("_shm_keepalive", []).extend(_shm_mmaps.values())

            kv_cache_raw_tensors = m.allocate_host_kv_cache_pool(kv_cache_config, device)
            for kv_cache_tensor in keep_gpu_tensors:
                gpu_t = torch.zeros(kv_cache_tensor.size, dtype=torch.int8, device=device)
                for layer_name in kv_cache_tensor.shared_by:
                    kv_cache_raw_tensors[layer_name] = gpu_t

            _phys_cpu_bytes = 0
            _any_p12 = False
            _any_shm = False
            _any_shm_2m = False
            for _ti, (kv_cache_tensor, per_blk, gpu_size, _actual_cpu_size, _is_qsa_kv, _bs0, _use_p12, _elem_dim, _p12_tok_b, _use_shm) in enumerate(_split_plans):
                hot_vllm = 0
                if _is_qsa_kv:
                    _max_hb = max(1, (10 << 20) // per_blk)
                    hot_vllm = max(1, min(_max_hb, (_hot_spans_cfg * 4 + _bs0 - 1) // _bs0))
                if hot_vllm > 0:
                    backing = torch.zeros(gpu_size + hot_vllm * per_blk, dtype=torch.int8, device=device)
                    gpu_t = backing[:gpu_size]
                else:
                    backing = None
                    gpu_t = torch.zeros(gpu_size, dtype=torch.int8, device=device)
                hdr_t = None
                if _use_shm and _ti in _shm_mmaps:
                    _mm_obj = _shm_mmaps[_ti]
                    if isinstance(_mm_obj, _AlignedShmRegion):
                        _full_shm = _mm_obj.as_int8_tensor()
                    else:
                        _full_shm = torch.frombuffer(_mm_obj, dtype=torch.int8)
                        if _slib_hp is not None and hasattr(_slib_hp, "p12_qsa_advise_hugepage"):
                            _slib_hp.p12_qsa_advise_hugepage(_full_shm.data_ptr(), _actual_cpu_size + 64)
                    hdr_t = _full_shm[:64]
                    cpu_t = _full_shm[64 : 64 + _actual_cpu_size]
                    cpu_t._yuzuri_shm_owner = _mm_obj
                    hdr_t._yuzuri_shm_owner = _mm_obj
                    _any_shm = True
                    if (_full_shm.data_ptr() & ((2 << 20) - 1)) == 0:
                        _any_shm_2m = True
                    if _is_leader:
                        _phys_cpu_bytes += _actual_cpu_size
                else:
                    cpu_t = _alloc_cpu_overflow(_actual_cpu_size, _pin_ovf)
                    if not _pin_ovf and _slib_hp is not None and hasattr(_slib_hp, "p12_qsa_advise_hugepage"):
                        _slib_hp.p12_qsa_advise_hugepage(cpu_t.data_ptr(), _actual_cpu_size)
                    _phys_cpu_bytes += _actual_cpu_size
                if _use_p12:
                    _any_p12 = True
                for layer_name in kv_cache_tensor.shared_by:
                    kv_cache_raw_tensors[layer_name] = gpu_t
                    _is_non_attn_ln = (
                        layer_name in _non_attn_layers
                        or "linear_attn" in layer_name
                        or "mamba" in layer_name
                        or ".ple" in layer_name
                    )
                    if not _is_non_attn_ln:
                        _STATE["cpu_raw"][layer_name] = cpu_t
                        if backing is not None:
                            _STATE["unified_raw"][layer_name] = (backing, hot_vllm)
                        if _use_p12:
                            _STATE["cpu_p12_meta"][layer_name] = (_elem_dim, _p12_tok_b)
                        if hdr_t is not None:
                            _STATE["shm_meta"][layer_name] = (hdr_t, 1 if _is_leader else 2)

            gpu_gib = (keep_gpu_bytes + sum(t.size // num_blocks * n_gpu for t in split_tensors)) / (1 << 30)
            cpu_gib = _phys_cpu_bytes / (1 << 30)
            _extra_tag = ""
            if _any_p12:
                _extra_tag += ", p12=1"
            if _any_shm:
                _a2m_s = ",2M" if _any_shm_2m else ""
                _extra_tag += f", shm_rep={_kv_rep}({'leader' if _is_leader else 'follower'}{_a2m_s})"
            print(
                f"[yuzuri-1cat] allocated 2-tier KV (v2) on {device}: GPU={n_gpu} blocks "
                f"({gpu_gib:.2f} GiB, indexer_gpu={keep_gpu_bytes/(1<<30):.2f} GiB) + "
                f"CPU_overflow={n_cpu} blocks ({cpu_gib:.2f} GiB phys{_extra_tag})",
                flush=True,
            )
            return kv_cache_raw_tensors

        return _allocate_kv_cache

    def _make_reshape_v2(orig):
        def _reshape_kv_cache(*args, **kwargs):
            kv_caches = orig(*args, **kwargs)
            n_gpu = _STATE["n_gpu"]
            n_cpu = _STATE["n_cpu"]
            cpu_raw_map = _STATE["cpu_raw"]
            if n_cpu <= 0 or not cpu_raw_map:
                return kv_caches

            for layer_name, gpu_t in kv_caches.items():
                if isinstance(gpu_t, (list, tuple)):
                    continue
                cpu_raw = cpu_raw_map.get(layer_name)
                if cpu_raw is None or n_gpu <= 0:
                    continue
                if gpu_t.ndim >= 2 and gpu_t.shape[0] == 2 and gpu_t.shape[1] >= n_gpu and (gpu_t.shape[1] % n_gpu) == 0:
                    blk_dim = 1
                elif gpu_t.shape[0] >= n_gpu and (gpu_t.shape[0] % n_gpu) == 0:
                    blk_dim = 0
                else:
                    continue
                ratio = gpu_t.shape[blk_dim] // n_gpu
                n_gpu_k = n_gpu * ratio
                n_cpu_k = n_cpu * ratio
                _STATE["n_gpu_kernel"] = max(_STATE.get("n_gpu_kernel", 0), n_gpu_k)
                _p12_info = (_STATE.get("cpu_p12_meta") or {}).get(layer_name)
                if _p12_info is not None and blk_dim == 0 and gpu_t.is_contiguous() and gpu_t.ndim >= 3:
                    _p12_edim, _p12_tok_b = _p12_info
                    cpu_view = cpu_raw.view(torch.uint8).view(n_cpu_k, 2, int(gpu_t.shape[2]), _p12_tok_b)
                    gpu_t._yuzuri_cpu_p12 = True
                    gpu_t._yuzuri_cpu_p12_elem_dim = _p12_edim
                    gpu_t._yuzuri_cpu_p12_tok_bytes = _p12_tok_b
                else:
                    cpu_shape = list(gpu_t.shape)
                    cpu_shape[blk_dim] = n_cpu_k
                    cpu_shape = tuple(cpu_shape)
                    cpu_typed = cpu_raw.view(gpu_t.dtype)
                    if gpu_t.is_contiguous():
                        cpu_view = cpu_typed.view(cpu_shape)
                    else:
                        cpu_view = torch.as_strided(
                            cpu_typed, size=cpu_shape, stride=gpu_t.stride()
                        )
                gpu_t._yuzuri_cpu_overflow = cpu_view
                gpu_t._yuzuri_n_gpu = n_gpu_k
                _shm_info = (_STATE.get("shm_meta") or {}).get(layer_name)
                if _shm_info is not None:
                    _hdr_t, _shm_role = _shm_info
                    gpu_t._yuzuri_shm_hdr = _hdr_t
                    gpu_t._yuzuri_shm_role = _shm_role
                    gpu_t._yuzuri_shm_seq = torch.zeros(1, dtype=torch.int64)
                _STATE.setdefault("layer_n_gpu", {})[layer_name] = n_gpu_k
                _uni_entry = (_STATE.get("unified_raw") or {}).get(layer_name)
                if _uni_entry is not None and blk_dim == 0 and gpu_t.is_contiguous():
                    _backing, _hot_vllm = _uni_entry
                    _hot_k = _hot_vllm * ratio
                    _uni_shape = (n_gpu_k + _hot_k, *gpu_t.shape[1:])
                    _need_bytes = (n_gpu_k + _hot_k) * gpu_t[0].numel() * gpu_t.element_size()
                    if _backing.numel() >= _need_bytes:
                        gpu_t._yuzuri_unified_kv = _backing[:_need_bytes].view(gpu_t.dtype).view(_uni_shape)
                        gpu_t._yuzuri_hot_blocks = _hot_k
            return kv_caches

        return _reshape_kv_cache

    def _make_build_meta(orig):
        def build_attn_metadata(*args, **kwargs):
            meta = orig(*args, **kwargs)
            n_gpu = _STATE["n_gpu"]
            has_overflow = False
            layer_ng = _STATE.get("layer_n_gpu") or {}
            if n_gpu > 0 and isinstance(meta, dict) and not _is_cuda_capturing():
                if _STATE.get("mr_ovf_checked"):
                    has_overflow = bool(_STATE["step_has_overflow"])
                else:
                    saw_split = False
                    seen_bt = set()
                    for lname, md in meta.items():
                        ng_l = layer_ng.get(lname)
                        if ng_l is None:
                            continue
                        saw_split = True
                        bt = getattr(md, "block_table", None)
                        if bt is not None and bt.numel() > 0:
                            bk = (int(bt.data_ptr()), int(ng_l))
                            if bk in seen_bt:
                                continue
                            seen_bt.add(bk)
                            if bool((bt >= ng_l).any().item()):
                                has_overflow = True
                                break
                    if saw_split:
                        _STATE["step_has_overflow"] = has_overflow
            if has_overflow and not _STATE["logged_overflow"]:
                print(
                    "[yuzuri-1cat] cpu_overflow_kv (v2): emergency CPU overflow active",
                    flush=True,
                )
                _STATE["logged_overflow"] = True
            if isinstance(meta, dict) and not _is_cuda_capturing():
                _STATE["last_attn_metadata"] = meta
            return meta

        return build_attn_metadata

    _seam.wrap(m, "_allocate_kv_cache", ["kv_cache_config", "shared_layers", "device"], _make_alloc_v2)
    _seam.wrap(m, "_reshape_kv_cache", ["attn_groups", "kv_cache_raw_tensors", "..."], _make_reshape_v2)
    _seam.wrap(m, "build_attn_metadata", ["attn_groups", "num_reqs", "num_tokens", "..."], _make_build_meta)


def _hook_kv_planning(m) -> None:
    """Upstream vLLM main: get_kv_cache_configs(vllm_config, layer_configs, available_memory, global_kv_cache_groups)."""
    if not hasattr(m, "get_kv_cache_configs"):
        return
    if _overflow_bytes() <= 0:
        _seam.check(
            m,
            "get_kv_cache_configs",
            ["vllm_config", "layer_configs", "available_memory", "global_kv_cache_groups"],
        )
        return

    def _make(orig):
        def get_kv_cache_configs(vllm_config, layer_configs, available_memory, global_kv_cache_groups):
            ob = _overflow_bytes()
            expanded = [mem + ob for mem in available_memory]
            cfgs = orig(vllm_config, layer_configs, expanded, global_kv_cache_groups)
            if cfgs:
                total_bytes = sum(t.size for t in cfgs[0].kv_cache_tensors)
                n_gpu, n_cpu = compute_split(cfgs[0].num_blocks, total_bytes, ob)
                _STATE["n_gpu"] = n_gpu
                _STATE["n_cpu"] = n_cpu
                print(
                    f"[yuzuri-1cat] cpu_overflow_kv (upstream): total={cfgs[0].num_blocks} blocks "
                    f"(GPU={n_gpu}, CPU_overflow={n_cpu}, +{ob / (1 << 30):.2f} GiB/GPU pinned RAM)",
                    flush=True,
                )
            return cfgs

        return get_kv_cache_configs

    _seam.wrap(
        m,
        "get_kv_cache_configs",
        ["vllm_config", "layer_configs", "available_memory", "global_kv_cache_groups"],
        _make,
    )


_finder.after_import("vllm.v1.core.kv_cache_utils", _hook_kv_utils, hook_name=HOOK)
_finder.after_import("vllm.v1.core.kv_cache_planning", _hook_kv_planning, hook_name=HOOK)
_finder.after_import("vllm.v1.core.block_pool", _hook_block_pool, hook_name=HOOK)
_finder.after_import("vllm.v1.worker.gpu_model_runner", _hook_runner, hook_name=HOOK)
_finder.after_import("vllm.v1.worker.gpu.attn_utils", _hook_attn_utils_v2, hook_name=HOOK)


# ---- Seam 4b: FlashAttnV100Impl forward (Qwen4 / 1Cat SM70) ---------------

def _hook_flash_v100(m) -> None:
    cls = getattr(m, "FlashAttnV100Impl", None)
    if cls is None:
        return
    if _overflow_bytes() <= 0:
        _seam.check(
            cls,
            "forward",
            ["self", "layer", "query", "key", "value", "kv_cache", "attn_metadata", "output", "..."],
        )
        return

    import torch
    kb = int(os.environ.get("YUZURI_1CAT_CPU_OVERFLOW_KB", "1024"))

    def _make_forward(orig):
        def forward(
            self,
            layer,
            query,
            key,
            value,
            kv_cache,
            attn_metadata,
            output,
            output_scale=None,
            output_block_scale=None,
        ):
            cpu_kv = getattr(kv_cache, "_yuzuri_cpu_overflow", None)
            if (
                not _STATE["step_has_overflow"]
                or cpu_kv is None
                or attn_metadata is None
                or output is None
                or _is_cuda_capturing()
            ):
                return orig(
                    self,
                    layer,
                    query,
                    key,
                    value,
                    kv_cache,
                    attn_metadata,
                    output,
                    output_scale=output_scale,
                    output_block_scale=output_block_scale,
                )

            n_gpu = kv_cache._yuzuri_n_gpu
            q_start_loc = attn_metadata.query_start_loc.cpu().tolist()
            seq_lens = attn_metadata.seq_lens.cpu().tolist()
            bt = attn_metadata.block_table
            sw = getattr(self, "sliding_window", None)
            window = (1 + sw[0]) if (sw is not None and sw[0] >= 0) else 0
            softcap = getattr(self, "logits_soft_cap", None) or 0.0
            is_q = str(getattr(self, "kv_cache_dtype", "")).startswith("fp8")
            dtype_view = getattr(self, "fp8_dtype", None) if is_q else None
            k_des = getattr(layer, "_k_scale", None) if is_q else None
            v_des = getattr(layer, "_v_scale", None) if is_q else None

            for r, slen in enumerate(seq_lens):
                qs, qe = q_start_loc[r], q_start_loc[r + 1]
                if qe <= qs:
                    continue
                overflow_attention_req(
                    query[qs:qe],
                    kv_cache,
                    cpu_kv,
                    n_gpu,
                    output[qs:qe],
                    int(slen),
                    self.scale,
                    window,
                    bt[r],
                    softcap=softcap,
                    kb=kb,
                    dtype_view=dtype_view,
                    k_descale=k_des,
                    v_descale=v_des,
                )
            return output

        return forward

    _seam.wrap(
        cls,
        "forward",
        ["self", "layer", "query", "key", "value", "kv_cache", "attn_metadata", "output", "..."],
        _make_forward,
    )

_finder.after_import("vllm.v1.attention.backends.triton_attn", _hook_triton_attn, hook_name=HOOK)
_finder.after_import("vllm.v1.attention.backends.flash_v100.impl", _hook_flash_v100, hook_name=HOOK)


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



def _hook_qwen4_qsa(m) -> None:
    cls_attn = getattr(m, "Qwen4ExpQSAAttention", None)
    cls_impl = getattr(m, "Qwen4ExpQSAFlashAttentionImpl", None)
    if cls_attn is None or cls_impl is None or _overflow_bytes() <= 0:
        return
    if getattr(cls_attn, "_yuzuri_qsa_ovf_wrapped", False):
        return

    import copy
    import torch
    try:
        from vllm.forward_context import get_forward_context
    except ImportError:
        def get_forward_context():  # type: ignore[misc]
            raise RuntimeError("vllm.forward_context is unavailable")

    max_stage_bytes = int(os.environ.get("YUZURI_1CAT_QSA_STAGE_MIB", "200")) << 20
    _PIN_STAGE_CACHE: dict = {}

    orig_run_qsa = cls_attn._run_qsa

    def _run_qsa_overflow(
        self,
        hidden_states,
        positions,
        query,
        key,
        value,
        output,
        output_gate=None,
    ):
        cpu_kv = getattr(self.kv_cache, "_yuzuri_cpu_overflow", None)
        if cpu_kv is not None and not getattr(self, "host_kv_enabled", False):
            _STATE.setdefault("qsa_layers", set()).add(self)

        _sc = _STATE.get("split_cg")
        if _sc is not None:
            if (
                _sc.get("eagle_reuse")
                and getattr(self.indexer, "skip_topk", False)
                and cpu_kv is not None
                and not getattr(self, "host_kv_enabled", False)
            ):
                metadata = get_forward_context().attn_metadata
                if isinstance(metadata, list):
                    metadata = metadata[0]
                if isinstance(metadata, dict) and self.layer_name in metadata:
                    main_metadata = metadata[self.layer_name]
                    num_tokens = main_metadata.num_actual_tokens
                    dev = query.device
                    n_gpu = self.kv_cache._yuzuri_n_gpu
                    page_size = int(self.kv_cache.shape[2])
                    _span_key = (dev.index or 0, self.layer_name)
                    hc = _QSA_SPAN_CACHE.get(_span_key)
                    _wkey = (dev.index or 0, self.kv_cache.dtype, self.num_kv_heads, self.head_dim)
                    _wbuf = _QSA_STAGE_CACHE.get(("dec_wr", _wkey))
                    if (
                        hc is not None
                        and 0 < num_tokens <= 8
                        and query.dim() in (2, 3)
                        and (query.dim() != 2 or _wbuf is not None)
                        and hc.page_size == page_size
                        and hc.n_gpu == n_gpu
                        and hc.n_cpu == int(cpu_kv.shape[0])
                    ):
                        side_metadata = metadata[self.indexer.raw_key_cache.prefix]
                        if query.dim() == 2:
                            prepared = query.new_empty((num_tokens, self.num_heads, self.head_dim))
                            text_positions = positions[0] if positions.dim() == 2 else positions
                            tpos = text_positions[:num_tokens]
                            if tpos.dtype != torch.int64:
                                tpos = tpos.to(torch.int64)
                            _tkv, _tidx, _ = _wbuf
                            torch.ops._C.qsa_prep_sm70_out(
                                query[:num_tokens],
                                tpos,
                                self.rotary_emb.cos_sin_cache,
                                self.q_norm.weight,
                                self.k_norm.weight,
                                self.q_norm.variance_epsilon,
                                prepared,
                                _tkv[:, 0],
                                _tkv[:, 1],
                                _tidx[:num_tokens],
                            )
                        else:
                            prepared = query[:num_tokens]
                        k_w = int(self.topk_indices_buffer.shape[1])
                        compact_reuse = hc.get_eagle_compact_idx(k_w)[:num_tokens]
                        bt_rows = int(main_metadata.block_table.shape[0])
                        hot_bt = hc.get_hot_bt(bt_rows)
                        t2r = side_metadata.token_to_req[:num_tokens]
                        impl = self.impl
                        _impl_cls = type(impl)
                        _has_dsp = getattr(_impl_cls, "_yuzuri_has_dsp", None)
                        if _has_dsp is None:
                            import inspect as _insp
                            _has_dsp = "dense_short_prefill" in _insp.signature(impl.forward_qsa).parameters
                            try:
                                _impl_cls._yuzuri_has_dsp = _has_dsp
                            except Exception:
                                pass
                        old_top = self.topk_indices_buffer
                        self.topk_indices_buffer = compact_reuse
                        meta_s = copy.copy(main_metadata)
                        meta_s.block_table = hot_bt
                        meta_s.num_actual_tokens = num_tokens
                        try:
                            _kw = dict(
                                token_to_req=t2r,
                                output_gate=output_gate[:num_tokens] if output_gate is not None else None,
                                query_positions=None,
                                sequence_lengths=None,
                                dense_short_context=False,
                            )
                            if _has_dsp:
                                _kw["dense_short_prefill"] = False
                            impl.forward_qsa(
                                self, prepared, prepared, prepared, hc.attn_kv, meta_s, output[:num_tokens], **_kw
                            )
                        finally:
                            self.topk_indices_buffer = old_top
                        if num_tokens < output.shape[0]:
                            output[num_tokens:].zero_()
                        _sc["reuse_hits"] = _sc.get("reuse_hits", 0) + 1
                        return
            if (
                _sc.get("deep")
                and cpu_kv is not None
                and not getattr(self, "host_kv_enabled", False)
            ):
                metadata = get_forward_context().attn_metadata
                if isinstance(metadata, list):
                    metadata = metadata[0]
                if isinstance(metadata, dict) and self.layer_name in metadata:
                    main_metadata = metadata[self.layer_name]
                    num_tokens = main_metadata.num_actual_tokens
                    dev = query.device
                    n_gpu = self.kv_cache._yuzuri_n_gpu
                    page_size = int(self.kv_cache.shape[2])
                    _slib = _load_qsa_span_lib()
                    _span_key = (dev.index or 0, self.layer_name)
                    hc = _QSA_SPAN_CACHE.get(_span_key)
                    _wkey = (dev.index or 0, self.kv_cache.dtype, self.num_kv_heads, self.head_dim)
                    _wbuf = _QSA_STAGE_CACHE.get(("dec_wr", _wkey))
                    if (
                        hc is not None
                        and _slib is not None
                        and hasattr(_slib, "p12_qsa_decode_step_bt")
                        and hasattr(_slib, "p12_qsa_write_gpu_slots_cuda")
                        and hasattr(_slib, "p12_qsa_span_update_cuda")
                        and 0 < num_tokens <= 8
                        and query.dim() in (2, 3)
                        and (query.dim() != 2 or _wbuf is not None)
                        and hc.page_size == page_size
                        and hc.n_gpu == n_gpu
                        and hc.n_cpu == int(cpu_kv.shape[0])
                        and self.kv_cache.is_contiguous()
                        and cpu_kv.is_contiguous()
                    ):
                        side_metadata = metadata[self.indexer.raw_key_cache.prefix]
                        # 1. Indexer runs INSIDE graphs[i] (skip_topk=True on Eagle decode -> 0-kernel no-op).
                        selected = self.indexer(
                            hidden_states,
                            positions,
                            self.topk_indices_buffer[:num_tokens],
                            select=True,
                        )
                        if selected is None:
                            selected = self.topk_indices_buffer[:num_tokens]
                        # 2. QKV prep + GPU KV slot write (< gpu_slot_limit) run INSIDE graphs[i].
                        gpu_slot_limit = n_gpu * page_size
                        raw_slots = main_metadata.slot_mapping[:num_tokens]
                        slots = raw_slots if raw_slots.dtype == torch.int64 else raw_slots.to(torch.int64)
                        if query.dim() == 2:
                            prepared = query.new_empty((num_tokens, self.num_heads, self.head_dim))
                            text_positions = positions[0] if positions.dim() == 2 else positions
                            tpos = text_positions[:num_tokens]
                            if tpos.dtype != torch.int64:
                                tpos = tpos.to(torch.int64)
                            _tkv, _tidx, _ = _wbuf
                            torch.ops._C.qsa_prep_sm70_out(
                                query[:num_tokens],
                                tpos,
                                self.rotary_emb.cos_sin_cache,
                                self.q_norm.weight,
                                self.k_norm.weight,
                                self.q_norm.variance_epsilon,
                                prepared,
                                _tkv[:, 0],
                                _tkv[:, 1],
                                _tidx[:num_tokens],
                            )
                            _wr_k = _tkv[0, 0, :num_tokens]
                            _wr_v = _tkv[0, 1, :num_tokens]
                        else:
                            prepared = query[:num_tokens]
                            _wr_k = key[:num_tokens]
                            _wr_v = value[:num_tokens]
                            if not _wr_k.is_contiguous():
                                _wr_k = _wr_k.contiguous()
                            if not _wr_v.is_contiguous():
                                _wr_v = _wr_v.contiguous()
                        stream_ptr = int(torch.cuda.current_stream(dev).cuda_stream)
                        err_w = _slib.p12_qsa_write_gpu_slots_cuda(
                            _wr_k.data_ptr(),
                            _wr_v.data_ptr(),
                            self.kv_cache.data_ptr(),
                            slots.data_ptr(),
                            num_tokens,
                            gpu_slot_limit,
                            page_size,
                            hc.blk_bytes,
                            hc.kv_plane_bytes,
                            hc.tok_bytes,
                            stream_ptr,
                        )
                        if err_w != 0:
                            raise RuntimeError(f"p12_qsa_write_gpu_slots_cuda failed with CUDA error {err_w}")
                        # 3. Close graphs[i], record minimal host bridge, open graphs[i+1].
                        _sc["cur"].capture_end()
                        _sc["graphs"].append(_sc["cur"])
                        k_w = int(selected.shape[1])
                        n_elems = num_tokens * k_w
                        gpu_st = hc._get_device_stage(n_elems)
                        compact_gpu_view = gpu_st["meta"][:n_elems].view(num_tokens, k_w)
                        bt_rows = int(main_metadata.block_table.shape[0])
                        hot_bt = hc.get_hot_bt(bt_rows)
                        t2r = side_metadata.token_to_req[:num_tokens]
                        _sc["qsa_calls"].append(
                            ("deep", self, hc, cpu_kv, selected, slots, _wr_k, _wr_v, t2r, num_tokens)
                        )
                        _gn = torch.cuda.CUDAGraph()
                        _gn.capture_begin(pool=_sc["pool"])
                        _sc["cur"] = _gn
                        # 4. Sparse paged attention against hc.hot_kv + static compact_gpu_view runs INSIDE graphs[i+1].
                        impl = self.impl
                        _impl_cls = type(impl)
                        _has_dsp = getattr(_impl_cls, "_yuzuri_has_dsp", None)
                        if _has_dsp is None:
                            import inspect as _insp
                            _has_dsp = "dense_short_prefill" in _insp.signature(impl.forward_qsa).parameters
                            try:
                                _impl_cls._yuzuri_has_dsp = _has_dsp
                            except Exception:
                                pass
                        old_top = self.topk_indices_buffer
                        self.topk_indices_buffer = compact_gpu_view
                        meta_s = copy.copy(main_metadata)
                        meta_s.block_table = hot_bt
                        meta_s.num_actual_tokens = num_tokens
                        try:
                            _kw = dict(
                                token_to_req=t2r,
                                output_gate=output_gate[:num_tokens] if output_gate is not None else None,
                                query_positions=None,
                                sequence_lengths=None,
                                dense_short_context=False,
                            )
                            if _has_dsp:
                                _kw["dense_short_prefill"] = False
                            impl.forward_qsa(
                                self, prepared, prepared, prepared, hc.attn_kv, meta_s, output[:num_tokens], **_kw
                            )
                        finally:
                            self.topk_indices_buffer = old_top
                        if num_tokens < output.shape[0]:
                            output[num_tokens:].zero_()
                        return
            _sc["cur"].capture_end()
            _sc["graphs"].append(_sc["cur"])
            _sc["qsa_calls"].append(
                ("outer", self, hidden_states, positions, query, key, value, output, output_gate)
            )
            _gn = torch.cuda.CUDAGraph()
            _gn.capture_begin(pool=_sc["pool"])
            _sc["cur"] = _gn
            return

        if (
            cpu_kv is None
            or getattr(self, "host_kv_enabled", False)
            or _is_cuda_capturing()
        ):
            return orig_run_qsa(
                self, hidden_states, positions, query, key, value, output, output_gate=output_gate
            )
        if not _STATE["step_has_overflow"]:
            if _STATE.get("mr_ovf_checked"):
                return orig_run_qsa(
                    self, hidden_states, positions, query, key, value, output, output_gate=output_gate
                )
            # Fallback when ModelRunner CPU check did not run: double-check slots/bt on prefill steps
            _md0 = get_forward_context().attn_metadata
            if isinstance(_md0, list):
                _md0 = _md0[0]
            _mm0 = _md0.get(self.layer_name) if isinstance(_md0, dict) else None
            if _mm0 is None or _mm0.num_actual_tokens <= 8:
                return orig_run_qsa(
                    self, hidden_states, positions, query, key, value, output, output_gate=output_gate
                )
            _ng0 = self.kv_cache._yuzuri_n_gpu
            _ps0 = int(self.kv_cache.shape[2])
            _nt0 = _mm0.num_actual_tokens
            _smax = int(_mm0.slot_mapping[:_nt0].max().item()) if _nt0 > 0 else -1
            if _smax < _ng0 * _ps0 and int(_mm0.block_table.max().item()) < _ng0:
                return orig_run_qsa(
                    self, hidden_states, positions, query, key, value, output, output_gate=output_gate
                )

        metadata = get_forward_context().attn_metadata
        if isinstance(metadata, list):
            metadata = metadata[0]
        if not isinstance(metadata, dict):
            output.zero_()
            return
        main_metadata = metadata[self.layer_name]
        num_tokens = main_metadata.num_actual_tokens
        if num_tokens == 0:
            output.zero_()
            return
        side_metadata = metadata[self.indexer.raw_key_cache.prefix]

        # 1. Run GPU indexer (compressed_key_cache stays 100% GPU-resident!)
        dense_decode = self._use_dense_short_context(num_tokens, side_metadata)
        dense_prefill = (
            (not dense_decode)
            and hasattr(self, "_use_dense_short_prefill")
            and self._use_dense_short_prefill(num_tokens, main_metadata)
        )
        dense = dense_decode or dense_prefill
        _prof_on = os.environ.get("YUZURI_1CAT_QSA_SPAN_PROFILE", "0") == "1" and (query.device.index or 0) == 0 and num_tokens <= 16
        if _prof_on:
            import time as _tprof
            torch.cuda.synchronize()
            _t0 = _tprof.perf_counter()
        selected = self.indexer(
            hidden_states,
            positions,
            self.topk_indices_buffer[:num_tokens],
            select=not dense,
        )
        if _prof_on:
            torch.cuda.synchronize()
            _t1 = _tprof.perf_counter()
        if selected is None:
            selected = self.topk_indices_buffer[:num_tokens]

        # 2. Split KV cache write between GPU blocks (< n_gpu) and CPU overflow blocks (>= n_gpu)
        n_gpu = self.kv_cache._yuzuri_n_gpu
        page_size = int(self.kv_cache.shape[2])  # [n_gpu, 2, page_size, H_kv, D]
        gpu_slot_limit = n_gpu * page_size
        raw_slots = main_metadata.slot_mapping[:num_tokens]
        slots = raw_slots if raw_slots.dtype == torch.int64 else raw_slots.to(torch.int64)
        impl = self.impl
        _impl_cls = type(impl)
        _has_dsp = getattr(_impl_cls, "_yuzuri_has_dsp", None)
        if _has_dsp is None:
            import inspect as _insp
            _has_dsp = "dense_short_prefill" in _insp.signature(impl.forward_qsa).parameters
            try:
                _impl_cls._yuzuri_has_dsp = _has_dsp
            except Exception:
                pass
        _span_cache_on = os.environ.get("YUZURI_1CAT_QSA_SPAN_CACHE", "1").strip().lower() not in ("0", "false", "no", "off")
        _hot_spans_target = int(os.environ.get("YUZURI_1CAT_QSA_HOT_SPANS", "2560"))
        bt = main_metadata.block_table
        t2r = side_metadata.token_to_req[:num_tokens]
        dev = query.device
        _slib = _load_qsa_span_lib() if _span_cache_on else None
        _bt_cpu = None
        if _slib is not None:
            _bt_cpu = getattr(main_metadata, "_qsa_block_table_np", None)
            if _bt_cpu is None:
                _bt_cpu = (_STATE.get("gpu_bt_to_cpu") or {}).get(int(bt.data_ptr()))
            if _bt_cpu is None:
                _cand_bt = (_STATE.get("layer_bt_cpu") or {}).get(self.layer_name)
                if _cand_bt is not None and _cand_bt.shape[1] == int(bt.shape[1]):
                    _bt_cpu = _cand_bt
        _fused_wr_done = False

        if (
            query.dim() in (2, 3)
            and 0 < num_tokens <= 8
            and not dense
            and _slib is not None
            and hasattr(_slib, "p12_qsa_decode_step_bt")
            and hasattr(_slib, "p12_qsa_write_gpu_slots_cuda")
            and hasattr(_slib, "p12_qsa_span_update_cuda")
            and _bt_cpu is not None
            and _bt_cpu.shape[0] >= int(bt.shape[0])
            and _bt_cpu.shape[1] >= int(bt.shape[1])
            and page_size >= 16
            and (page_size % 4 == 0)
            and ((4 * int(self.kv_cache.shape[3]) * int(self.kv_cache.shape[4]) * self.kv_cache.element_size()) % 16 == 0)
            and self.kv_cache.is_contiguous()
            and cpu_kv.is_contiguous()
        ):
            _span_key = (dev.index or 0, self.layer_name)
            hc = _QSA_SPAN_CACHE.get(_span_key)
            if hc is None or hc.page_size != page_size or hc.n_gpu != n_gpu or hc.n_cpu != int(cpu_kv.shape[0]):
                hc = _QsaSpanHotCache(
                    dev=dev,
                    dtype=self.kv_cache.dtype,
                    page_size=page_size,
                    num_kv_heads=int(self.kv_cache.shape[3]),
                    head_dim=int(self.kv_cache.shape[4]),
                    n_gpu=n_gpu,
                    n_cpu=int(cpu_kv.shape[0]),
                    hot_spans_target=_hot_spans_target,
                    unified_kv=getattr(self.kv_cache, '_yuzuri_unified_kv', None),
                )
                _QSA_SPAN_CACHE[_span_key] = hc
                if not _STATE.get("logged_span_cache"):
                    _STATE["logged_span_cache"] = True
                    print(
                        f"[yuzuri-1cat] qsa_span_hot_cache active on {dev}: "
                        f"page_size={page_size}, hot_blocks={hc.hot_blocks}, "
                        f"n_slots={hc.n_slots} ({hc.hot_blocks * hc.blk_bytes / (1 << 20):.1f} MiB/layer, fused=1, unified=%d)" % int(hc.unified),
                        flush=True,
                    )
            if query.dim() == 2:
                prepared = query.new_empty((num_tokens, self.num_heads, self.head_dim))
                text_positions = positions[0] if positions.dim() == 2 else positions
                tpos = text_positions[:num_tokens]
                if tpos.dtype != torch.int64:
                    tpos = tpos.to(torch.int64)
                _wkey = (dev.index or 0, self.kv_cache.dtype, self.num_kv_heads, self.head_dim)
                _wbuf = _QSA_STAGE_CACHE.get(("dec_wr", _wkey))
                if _wbuf is None:
                    _wbuf = (
                        torch.empty((1, 2, 8, self.num_kv_heads, self.head_dim), dtype=self.kv_cache.dtype, device=dev),
                        torch.arange(8, dtype=torch.int64, device=dev),
                        torch.empty((2, 8, self.num_kv_heads, self.head_dim), dtype=self.kv_cache.dtype, pin_memory=True),
                    )
                    _QSA_STAGE_CACHE[("dec_wr", _wkey)] = _wbuf
                _tkv, _tidx, _ = _wbuf
                torch.ops._C.qsa_prep_sm70_out(
                    query[:num_tokens],
                    tpos,
                    self.rotary_emb.cos_sin_cache,
                    self.q_norm.weight,
                    self.k_norm.weight,
                    self.q_norm.variance_epsilon,
                    prepared,
                    _tkv[:, 0],
                    _tkv[:, 1],
                    _tidx[:num_tokens],
                )
                _wr_k = _tkv[0, 0, :num_tokens]
                _wr_v = _tkv[0, 1, :num_tokens]
            else:
                prepared = query[:num_tokens]
                _wr_k = key[:num_tokens]
                _wr_v = value[:num_tokens]
                if not _wr_k.is_contiguous():
                    _wr_k = _wr_k.contiguous()
                if not _wr_v.is_contiguous():
                    _wr_v = _wr_v.contiguous()
            stream_ptr = int(torch.cuda.current_stream(dev).cuda_stream)
            err_w = _slib.p12_qsa_write_gpu_slots_cuda(
                _wr_k.data_ptr(),
                _wr_v.data_ptr(),
                self.kv_cache.data_ptr(),
                slots.data_ptr(),
                num_tokens,
                gpu_slot_limit,
                page_size,
                hc.blk_bytes,
                hc.kv_plane_bytes,
                hc.tok_bytes,
                stream_ptr,
            )
            if err_w != 0:
                raise RuntimeError(f"p12_qsa_write_gpu_slots_cuda failed with CUDA error {err_w}")
            if _prof_on:
                torch.cuda.synchronize()
                _t2 = _tprof.perf_counter()
            res = hc.decode_step_fused(
                self.kv_cache,
                cpu_kv,
                _bt_cpu,
                int(bt.shape[0]),
                int(bt.shape[1]),
                t2r,
                selected,
                slots,
                _wr_k,
                _wr_v,
                _slib,
            )
            _fused_wr_done = True
            query = key = value = prepared
            if _prof_on:
                torch.cuda.synchronize()
                _t3 = _tprof.perf_counter()
            if res is not None:
                compact_idx, hot_bt = res
                old_top = self.topk_indices_buffer
                self.topk_indices_buffer = compact_idx
                meta_s = copy.copy(main_metadata)
                meta_s.block_table = hot_bt
                meta_s.num_actual_tokens = num_tokens
                try:
                    _kw = dict(
                        token_to_req=t2r,
                        output_gate=output_gate[:num_tokens] if output_gate is not None else None,
                        query_positions=None,
                        sequence_lengths=None,
                        dense_short_context=False,
                    )
                    if _has_dsp:
                        _kw["dense_short_prefill"] = False
                    impl.forward_qsa(self, prepared, prepared, prepared, hc.attn_kv, meta_s, output[:num_tokens], **_kw)
                finally:
                    self.topk_indices_buffer = old_top
                if num_tokens < output.shape[0]:
                    output[num_tokens:].zero_()
                if _prof_on:
                    torch.cuda.synchronize()
                    _t4 = _tprof.perf_counter()
                    _QSA_PROF["n"] += 1
                    _QSA_PROF["idx_ms"] += (_t1 - _t0) * 1000.0
                    _QSA_PROF["wr_ms"] += (_t2 - _t1) * 1000.0
                    _QSA_PROF["step_ms"] += (_t3 - _t2) * 1000.0
                    _QSA_PROF["attn_ms"] += (_t4 - _t3) * 1000.0
                    _QSA_PROF["cmiss"] += int(hc.out_counts[0].item())
                    _QSA_PROF["gmiss"] += int(hc.out_counts[1].item())
                    _QSA_PROF["nq_sum"] += num_tokens
                    if _QSA_PROF["n"] % 120 == 0:
                        k = _QSA_PROF["n"]
                        print(
                            "[yuzuri-1cat:qsa-prof] calls=%d avg_nq=%.2f idx=%.3fms wr=%.3fms "
                            "span_step=%.3fms attn=%.3fms cmiss=%.1f gmiss=%.1f fb=%d"
                            % (
                                k,
                                _QSA_PROF["nq_sum"] / k,
                                _QSA_PROF["idx_ms"] / k,
                                _QSA_PROF["wr_ms"] / k,
                                _QSA_PROF["step_ms"] / k,
                                _QSA_PROF["attn_ms"] / k,
                                _QSA_PROF["cmiss"] / k,
                                _QSA_PROF["gmiss"] / k,
                                _QSA_PROF["fb"],
                            ),
                            flush=True,
                        )
                return
            elif _prof_on:
                _QSA_PROF["fb"] += 1

        n_ovf = 0
        ovf_slots_cpu = None
        slots_cpu_small = None

        if _prof_on and not _fused_wr_done and 0 < num_tokens <= 8 and not dense and not _STATE.get("logged_fused_miss"):
            _STATE["logged_fused_miss"] = True
            print(
                f"[yuzuri-1cat] fused_skip: qdim={query.dim()} nt={num_tokens} slib={_slib is not None} "
                f"bt_cpu={None if _bt_cpu is None else _bt_cpu.shape} bt={tuple(bt.shape)} "
                f"ps={page_size} kv_c={self.kv_cache.is_contiguous()} cpu_c={cpu_kv.is_contiguous()} "
                f"layer={self.layer_name}",
                flush=True,
            )
        if _fused_wr_done:
            pass
        elif query.dim() == 2 and num_tokens <= 8:
            # Fast single-pass decode KV write: 1 tiny D2H of slots (<=64 B), 1 qsa_prep call!
            slots_cpu_small = slots.to("cpu", dtype=torch.int64)
            s_list = slots_cpu_small.tolist()
            all_ovf = all(s >= gpu_slot_limit for s in s_list)
            any_ovf = all_ovf or any(s >= gpu_slot_limit for s in s_list)
            has_ovf_write = any_ovf
            prepared = query.new_empty((num_tokens, self.num_heads, self.head_dim))
            text_positions = positions[0] if positions.dim() == 2 else positions
            if all_ovf:
                n_ovf = num_tokens
                ovf_slots_cpu = slots_cpu_small
                _wkey = (query.device.index or 0, self.kv_cache.dtype, self.num_kv_heads, self.head_dim)
                _wbuf = _QSA_STAGE_CACHE.get(("dec_wr", _wkey))
                if _wbuf is None:
                    _wbuf = (
                        torch.empty((1, 2, 8, self.num_kv_heads, self.head_dim), dtype=self.kv_cache.dtype, device=query.device),
                        torch.arange(8, dtype=torch.int64, device=query.device),
                        torch.empty((2, 8, self.num_kv_heads, self.head_dim), dtype=self.kv_cache.dtype, pin_memory=True),
                    )
                    _QSA_STAGE_CACHE[("dec_wr", _wkey)] = _wbuf
                _tkv, _tidx, _tpin = _wbuf
                torch.ops._C.qsa_prep_sm70_out(
                    query[:num_tokens],
                    text_positions[:num_tokens].to(torch.int64),
                    self.rotary_emb.cos_sin_cache,
                    self.q_norm.weight,
                    self.k_norm.weight,
                    self.q_norm.variance_epsilon,
                    prepared,
                    _tkv[:, 0],
                    _tkv[:, 1],
                    _tidx[:num_tokens],
                )
                if getattr(self.kv_cache, "_yuzuri_shm_role", 0) == 2:
                    _sync_shm_write_py(self.kv_cache)
                else:
                    _tcpu = _tpin[:, :num_tokens]
                    _tcpu.copy_(_tkv[0, :, :num_tokens], non_blocking=False)
                    _b_t = torch.tensor([(_s // page_size) - n_gpu for _s in s_list], dtype=torch.int64)
                    _o_t = torch.tensor([_s % page_size for _s in s_list], dtype=torch.int64)
                    _write_cpu_overflow_slots(self.kv_cache, cpu_kv, _b_t, _o_t, _tcpu[0], _tcpu[1], page_size)
            elif not any_ovf:
                key_cache, value_cache = self.kv_cache.unbind(1)
                torch.ops._C.qsa_prep_sm70_out(
                    query[:num_tokens],
                    text_positions[:num_tokens].to(torch.int64),
                    self.rotary_emb.cos_sin_cache,
                    self.q_norm.weight,
                    self.k_norm.weight,
                    self.q_norm.variance_epsilon,
                    prepared,
                    key_cache,
                    value_cache,
                    slots,
                )
            else:
                ovf_mask = slots >= gpu_slot_limit
                key_cache, value_cache = self.kv_cache.unbind(1)
                gpu_slots = torch.where(ovf_mask, torch.full_like(slots, -1), slots)
                torch.ops._C.qsa_prep_sm70_out(
                    query[:num_tokens],
                    text_positions[:num_tokens].to(torch.int64),
                    self.rotary_emb.cos_sin_cache,
                    self.q_norm.weight,
                    self.k_norm.weight,
                    self.q_norm.variance_epsilon,
                    prepared,
                    key_cache,
                    value_cache,
                    gpu_slots,
                )
                if getattr(self.kv_cache, "_yuzuri_shm_role", 0) == 2:
                    _sync_shm_write_py(self.kv_cache)
                else:
                    ovf_idx = ovf_mask.nonzero(as_tuple=False).squeeze(-1)
                    n_ovf = int(ovf_idx.numel())
                    tmp_kv = torch.empty(
                        (1, 2, n_ovf, self.num_kv_heads, self.head_dim),
                        dtype=self.kv_cache.dtype,
                        device=query.device,
                    )
                    tmp_q = query.new_empty((n_ovf, self.num_heads, self.head_dim))
                    torch.ops._C.qsa_prep_sm70_out(
                        query[:num_tokens].index_select(0, ovf_idx),
                        text_positions[:num_tokens].index_select(0, ovf_idx).to(torch.int64),
                        self.rotary_emb.cos_sin_cache,
                        self.q_norm.weight,
                        self.k_norm.weight,
                        self.q_norm.variance_epsilon,
                        tmp_q,
                        tmp_kv[:, 0],
                        tmp_kv[:, 1],
                        torch.arange(n_ovf, dtype=torch.int64, device=query.device),
                    )
                    ovf_slots_cpu = slots.index_select(0, ovf_idx).to("cpu", dtype=torch.int64)
                    b_cpu = torch.div(ovf_slots_cpu, page_size, rounding_mode="floor") - n_gpu
                    o_cpu = ovf_slots_cpu % page_size
                    _write_cpu_overflow_slots(self.kv_cache, cpu_kv, b_cpu, o_cpu, tmp_kv[0, 0], tmp_kv[0, 1], page_size)
            query = key = value = prepared
        elif query.dim() == 2:
            ovf_mask = slots >= gpu_slot_limit
            has_ovf_write = bool(ovf_mask.any().item())
            key_cache, value_cache = self.kv_cache.unbind(1)
            prepared = query.new_empty((num_tokens, self.num_heads, self.head_dim))
            text_positions = positions[0] if positions.dim() == 2 else positions
            gpu_slots = torch.where(ovf_mask, torch.full_like(slots, -1), slots) if has_ovf_write else slots
            torch.ops._C.qsa_prep_sm70_out(
                query[:num_tokens],
                text_positions[:num_tokens].to(torch.int64),
                self.rotary_emb.cos_sin_cache,
                self.q_norm.weight,
                self.k_norm.weight,
                self.q_norm.variance_epsilon,
                prepared,
                key_cache,
                value_cache,
                gpu_slots,
            )
            if has_ovf_write:
                if getattr(self.kv_cache, "_yuzuri_shm_role", 0) == 2:
                    _sync_shm_write_py(self.kv_cache)
                else:
                    ovf_idx = ovf_mask.nonzero(as_tuple=False).squeeze(-1)
                    n_ovf = int(ovf_idx.numel())
                    tmp_kv = torch.empty(
                        (1, 2, n_ovf, self.num_kv_heads, self.head_dim),
                        dtype=self.kv_cache.dtype,
                        device=query.device,
                    )
                    tmp_q = query.new_empty((n_ovf, self.num_heads, self.head_dim))
                    torch.ops._C.qsa_prep_sm70_out(
                        query[:num_tokens].index_select(0, ovf_idx),
                        text_positions[:num_tokens].index_select(0, ovf_idx).to(torch.int64),
                        self.rotary_emb.cos_sin_cache,
                        self.q_norm.weight,
                        self.k_norm.weight,
                        self.q_norm.variance_epsilon,
                        tmp_q,
                        tmp_kv[:, 0],
                        tmp_kv[:, 1],
                        torch.arange(n_ovf, dtype=torch.int64, device=query.device),
                    )
                    ovf_slots_cpu = slots.index_select(0, ovf_idx).to("cpu", dtype=torch.int64)
                    b_cpu = torch.div(ovf_slots_cpu, page_size, rounding_mode="floor") - n_gpu
                    o_cpu = ovf_slots_cpu % page_size
                    _write_cpu_overflow_slots(self.kv_cache, cpu_kv, b_cpu, o_cpu, tmp_kv[0, 0], tmp_kv[0, 1], page_size)
            query = key = value = prepared
        else:
            ovf_mask = slots >= gpu_slot_limit
            has_ovf_write = bool(ovf_mask.any().item())
            gpu_slots = (
                torch.where(ovf_mask, torch.full_like(slots, -1), slots).to(main_metadata.slot_mapping.dtype)
                if has_ovf_write
                else main_metadata.slot_mapping
            )
            impl.do_kv_cache_update(self, key, value, self.kv_cache, gpu_slots)
            if has_ovf_write:
                ovf_idx = ovf_mask.nonzero(as_tuple=False).squeeze(-1)
                n_ovf = int(ovf_idx.numel())
                ovf_slots_cpu = slots.index_select(0, ovf_idx).to("cpu", dtype=torch.int64)
                b_cpu = torch.div(ovf_slots_cpu, page_size, rounding_mode="floor") - n_gpu
                o_cpu = ovf_slots_cpu % page_size
                if getattr(self.kv_cache, "_yuzuri_shm_role", 0) == 2:
                    _sync_shm_write_py(self.kv_cache)
                else:
                    _write_cpu_overflow_slots(
                        self.kv_cache, cpu_kv, b_cpu, o_cpu,
                        key.index_select(0, ovf_idx), value.index_select(0, ovf_idx), page_size,
                    )

        # 2b. Maintain 4-token-span GPU hot-cache coherency on every KV write
        _span_key = (query.device.index or 0, self.layer_name)
        _layer_hot = _QSA_SPAN_CACHE.get(_span_key)
        if _layer_hot is not None and not _fused_wr_done:
            if num_tokens > 32:
                _layer_hot.clear()
            else:
                _slib = _load_qsa_span_lib()
                if _slib is not None:
                    if slots_cpu_small is not None:
                        _layer_hot.invalidate_slots_cpu(slots_cpu_small, _slib)
                    elif has_ovf_write and ovf_slots_cpu is not None and int(ovf_slots_cpu.numel()) == num_tokens:
                        _layer_hot.invalidate_slots_cpu(ovf_slots_cpu, _slib)
                    else:
                        _layer_hot.invalidate_slots_cpu(slots.to("cpu", dtype=torch.int64), _slib)

        if _prof_on:
            torch.cuda.synchronize()
            _t2 = _tprof.perf_counter()
        # 3. Sparse / dense attention with on-demand block staging from CPU overflow
        qpos = side_metadata.logical_positions[:num_tokens]
        slens = side_metadata.seq_lens

        def _stage_and_run(q_s, idx_s, t2r_s, qpos_s, gate_s, out_s, use_dense_dec, use_dense_pf=False):
            n_q = int(q_s.shape[0])
            # Fast sparse-decode path: per-layer 4-token-span GPU hot cache + C++ CPU gather (zero UVA).
            # Cuts 165K decode traffic from ~1.0-1.5 GiB/step (400-tok blocks) to ~1-3 MiB/step (miss spans).
            if (
                _span_cache_on
                and not (use_dense_dec or use_dense_pf)
                and 0 < n_q <= 16
                and page_size >= 16
                and (page_size % 4 == 0)
                and ((4 * int(self.kv_cache.shape[3]) * int(self.kv_cache.shape[4]) * self.kv_cache.element_size()) % 16 == 0)
                and self.kv_cache.is_contiguous()
                and cpu_kv.is_contiguous()
            ):
                _slib = _load_qsa_span_lib()
                if _slib is not None:
                    hc = _QSA_SPAN_CACHE.get(_span_key)
                    if hc is None or hc.n_gpu != n_gpu or hc.n_cpu != int(cpu_kv.shape[0]):
                        hc = _QsaSpanHotCache(
                            dev=dev,
                            dtype=self.kv_cache.dtype,
                            page_size=page_size,
                            num_kv_heads=int(self.kv_cache.shape[3]),
                            head_dim=int(self.kv_cache.shape[4]),
                            n_gpu=n_gpu,
                            n_cpu=int(cpu_kv.shape[0]),
                            hot_spans_target=_hot_spans_target,
                            unified_kv=getattr(self.kv_cache, '_yuzuri_unified_kv', None),
                        )
                        _QSA_SPAN_CACHE[_span_key] = hc
                        if not _STATE.get("logged_span_cache"):
                            _STATE["logged_span_cache"] = True
                            print(
                                f"[yuzuri-1cat] qsa_span_hot_cache active on {dev}: "
                                f"page_size={page_size}, hot_blocks={hc.hot_blocks}, "
                                f"n_slots={hc.n_slots} ({hc.hot_blocks * hc.blk_bytes / (1 << 20):.1f} MiB/layer)",
                                flush=True,
                            )
                    res = hc.step(self.kv_cache, cpu_kv, bt, t2r_s, idx_s, _slib)
                    if _prof_on:
                        torch.cuda.synchronize()
                        _t3 = _tprof.perf_counter()
                    if res is not None:
                        compact_idx, hot_bt = res
                        old_top = self.topk_indices_buffer
                        self.topk_indices_buffer = compact_idx
                        meta_s = copy.copy(main_metadata)
                        meta_s.block_table = hot_bt
                        meta_s.num_actual_tokens = n_q
                        try:
                            _kw = dict(
                                token_to_req=t2r_s,
                                output_gate=gate_s,
                                query_positions=None,
                                sequence_lengths=None,
                                dense_short_context=False,
                            )
                            if _has_dsp:
                                _kw["dense_short_prefill"] = False
                            impl.forward_qsa(self, q_s, q_s, q_s, hc.attn_kv, meta_s, out_s, **_kw)
                        finally:
                            self.topk_indices_buffer = old_top
                        if _prof_on:
                            torch.cuda.synchronize()
                            _t4 = _tprof.perf_counter()
                            _QSA_PROF["n"] += 1
                            _QSA_PROF["idx_ms"] += (_t1 - _t0) * 1000.0
                            _QSA_PROF["wr_ms"] += (_t2 - _t1) * 1000.0
                            _QSA_PROF["step_ms"] += (_t3 - _t2) * 1000.0
                            _QSA_PROF["attn_ms"] += (_t4 - _t3) * 1000.0
                            _QSA_PROF["cmiss"] += int(hc.out_counts[0].item())
                            _QSA_PROF["gmiss"] += int(hc.out_counts[1].item())
                            _QSA_PROF["nq_sum"] += n_q
                            if _QSA_PROF["n"] % 120 == 0:
                                k = _QSA_PROF["n"]
                                print(
                                    f"[yuzuri-1cat:qsa-prof] calls={k} avg_nq={_QSA_PROF['nq_sum']/k:.2f} "
                                    f"idx={_QSA_PROF['idx_ms']/k:.3f}ms wr={_QSA_PROF['wr_ms']/k:.3f}ms "
                                    f"span_step={_QSA_PROF['step_ms']/k:.3f}ms attn={_QSA_PROF['attn_ms']/k:.3f}ms "
                                    f"cmiss={_QSA_PROF['cmiss']/k:.1f} gmiss={_QSA_PROF['gmiss']/k:.1f} fb={_QSA_PROF['fb']}",
                                    flush=True,
                                )
                        return
                    elif _prof_on:
                        _QSA_PROF["fb"] += 1
            if use_dense_dec or use_dense_pf:
                max_blks = min(int(bt.shape[1]), (int(slens.max().item()) + page_size - 1) // page_size)
                uniq = torch.unique(bt[:, :max_blks].reshape(-1))
                uniq = uniq[uniq >= 0]
            else:
                valid = idx_s >= 0
                if not bool(valid.any().item()):
                    out_s.zero_()
                    return
                lblk = torch.where(valid, torch.div(idx_s, page_size, rounding_mode="floor"), torch.zeros_like(idx_s))
                lblk = lblk.clamp(0, bt.shape[1] - 1)
                pblk = bt[t2r_s.long().unsqueeze(1), lblk.long()]
                uniq = torch.unique(pblk[valid])
                uniq = uniq[uniq >= 0]

            if uniq.numel() == 0 or int(uniq.max().item()) < n_gpu:
                old_top = self.topk_indices_buffer
                self.topk_indices_buffer = idx_s
                meta_s = copy.copy(main_metadata)
                meta_s.num_actual_tokens = n_q
                try:
                    _kw = dict(
                        token_to_req=t2r_s, output_gate=gate_s,
                        query_positions=qpos_s, sequence_lengths=slens,
                        dense_short_context=use_dense_dec,
                    )
                    if _has_dsp:
                        _kw["dense_short_prefill"] = use_dense_pf
                    impl.forward_qsa(self, q_s, q_s, q_s, self.kv_cache, meta_s, out_s, **_kw)
                finally:
                    self.topk_indices_buffer = old_top
                return

            n_uniq = int(uniq.numel())
            blk_bytes = max(1, 2 * page_size * int(self.kv_cache.shape[3]) * int(self.kv_cache.shape[4]) * self.kv_cache.element_size())
            max_stage_blocks = max(64, max_stage_bytes // blk_bytes)
            # Sub-batch query rows when unique blocks exceed byte budget (~48 MiB = 1,536 blocks @ page_size=32)
            if not (use_dense_dec or use_dense_pf) and n_uniq > max_stage_blocks and n_q > 128:
                step_m = max(128, n_q // ((n_uniq + max_stage_blocks - 1) // max_stage_blocks))
                for s0 in range(0, n_q, step_m):
                    s1 = min(n_q, s0 + step_m)
                    _stage_and_run(
                        q_s[s0:s1], idx_s[s0:s1], t2r_s[s0:s1], qpos_s[s0:s1],
                        gate_s[s0:s1] if gate_s is not None else None,
                        out_s[s0:s1], False,
                    )
                return

            skey = (dev.index or 0, self.kv_cache.dtype, page_size, int(self.kv_cache.shape[3]), int(self.kv_cache.shape[4]))
            st_buf = _QSA_STAGE_CACHE.get(skey)
            if st_buf is None or st_buf.shape[0] < n_uniq:
                _QSA_STAGE_CACHE.pop(skey, None)
                st_buf = None
                torch.cuda.empty_cache()
                alloc_n = max(n_uniq, min(max_stage_blocks, 1536))
                st_buf = torch.empty(
                    (alloc_n, 2, page_size, int(self.kv_cache.shape[3]), int(self.kv_cache.shape[4])),
                    dtype=self.kv_cache.dtype,
                    device=dev,
                )
                _QSA_STAGE_CACHE[skey] = st_buf
            staged_kv = st_buf[:n_uniq]

            # Fill staged_kv: GPU blocks first [0..n_g-1], CPU blocks via reusable pinned DMA buffer [n_g..n_uniq-1]
            # Keep uniq ordered by GPU then CPU so CPU DMA lands in a contiguous GPU slice (0 intermediate alloc)!
            gpu_m = uniq < n_gpu
            cpu_m = ~gpu_m
            has_g = bool(gpu_m.any().item())
            has_c = bool(cpu_m.any().item())
            if has_g and has_c:
                uniq = torch.cat([uniq[gpu_m], uniq[cpu_m]], dim=0)
                n_g = int(gpu_m.sum().item())
                n_c = n_uniq - n_g
            elif has_g:
                n_g, n_c = n_uniq, 0
            else:
                n_g, n_c = 0, n_uniq

            if n_g > 0:
                torch.index_select(self.kv_cache, 0, uniq[:n_g].long(), out=staged_kv[:n_g])
            if n_c > 0:
                p_buf = _PIN_STAGE_CACHE.get(skey)
                if p_buf is None or p_buf.shape[0] < n_c:
                    _PIN_STAGE_CACHE.pop(skey, None)
                    p_buf = None
                    alloc_p = max(n_c, min(max_stage_blocks, 2048))
                    p_buf = torch.empty(
                        (alloc_p, 2, page_size, int(self.kv_cache.shape[3]), int(self.kv_cache.shape[4])),
                        dtype=self.kv_cache.dtype,
                        pin_memory=True,
                    )
                    _PIN_STAGE_CACHE[skey] = p_buf
                c_ids = (uniq[n_g:] - n_gpu).to("cpu", dtype=torch.int64)
                _stage_cpu_overflow_blocks_to_gpu(self.kv_cache, cpu_kv, c_ids, staged_kv[n_g:], p_buf, page_size)

            # Build remapped block_table mapping each p in uniq -> 0..n_uniq-1
            max_id = int(uniq.max().item()) + 1
            lut = torch.zeros(max_id, dtype=torch.int32, device=dev)
            lut[uniq.long()] = torch.arange(n_uniq, dtype=torch.int32, device=dev)
            staged_bt = lut[bt.clamp(0, max_id - 1).long()]

            old_top = self.topk_indices_buffer
            self.topk_indices_buffer = idx_s
            meta_s = copy.copy(main_metadata)
            meta_s.block_table = staged_bt
            meta_s.num_actual_tokens = n_q
            try:
                _kw = dict(
                    token_to_req=t2r_s, output_gate=gate_s,
                    query_positions=qpos_s, sequence_lengths=slens,
                    dense_short_context=use_dense_dec,
                )
                if _has_dsp:
                    _kw["dense_short_prefill"] = use_dense_pf
                impl.forward_qsa(self, q_s, q_s, q_s, staged_kv, meta_s, out_s, **_kw)
            finally:
                self.topk_indices_buffer = old_top

        _stage_and_run(
            query[:num_tokens],
            selected,
            t2r,
            qpos,
            output_gate[:num_tokens] if output_gate is not None else None,
            output[:num_tokens],
            dense_decode,
            dense_prefill,
        )
        if num_tokens < output.shape[0]:
            output[num_tokens:].zero_()

    cls_attn._run_qsa = _run_qsa_overflow
    cls_attn._yuzuri_qsa_ovf_wrapped = True

    cls_impl = getattr(m, "Qwen4ExpQSAFlashAttentionImpl", None)
    if (
        cls_impl is not None
        and hasattr(cls_impl, "do_kv_cache_update")
        and not getattr(cls_impl, "_yuzuri_qsa_ovf_store_wrapped", False)
    ):
        orig_store = cls_impl.do_kv_cache_update

        def _do_kv_cache_update_ovf(self, layer, key, value, kv_cache, slot_mapping):
            cpu_kv = getattr(kv_cache, "_yuzuri_cpu_overflow", None)
            if cpu_kv is None or _is_cuda_capturing():
                return orig_store(self, layer, key, value, kv_cache, slot_mapping)
            n_tok = min(int(key.shape[0]), int(slot_mapping.shape[0]))
            if n_tok <= 0:
                return orig_store(self, layer, key, value, kv_cache, slot_mapping)
            if not _STATE["step_has_overflow"] and (n_tok <= 8 or _STATE.get("mr_ovf_checked")):
                return orig_store(self, layer, key, value, kv_cache, slot_mapping)
            n_gpu = kv_cache._yuzuri_n_gpu
            page_size = int(kv_cache.shape[2])
            gpu_slot_limit = n_gpu * page_size
            slots = slot_mapping[:n_tok]
            if slots.dtype != torch.int64:
                slots = slots.to(torch.int64)
            ovf_mask = slots >= gpu_slot_limit
            has_ovf_write = bool(ovf_mask.any().item())
            if not has_ovf_write:
                if n_tok > 32:
                    _lh = _QSA_SPAN_CACHE.get(
                        (kv_cache.device.index or 0, getattr(layer, "layer_name", ""))
                    )
                    if _lh is not None:
                        _lh.clear()
                return orig_store(self, layer, key, value, kv_cache, slot_mapping)
            # Mask ALL overflow slots across full slot_mapping so GPU kernel can never write OOB.
            full_slots_i64 = slot_mapping if slot_mapping.dtype == torch.int64 else slot_mapping.to(torch.int64)
            gpu_slots = torch.where(
                full_slots_i64 >= gpu_slot_limit,
                torch.full_like(full_slots_i64, -1),
                full_slots_i64,
            ).to(slot_mapping.dtype)
            orig_store(self, layer, key, value, kv_cache, gpu_slots)
            ovf_idx = ovf_mask.nonzero(as_tuple=False).squeeze(-1)
            n_ovf = int(ovf_idx.numel())
            ovf_slots_cpu = slots.index_select(0, ovf_idx).to("cpu", dtype=torch.int64)
            b_cpu = torch.div(ovf_slots_cpu, page_size, rounding_mode="floor") - n_gpu
            o_cpu = ovf_slots_cpu % page_size
            if getattr(kv_cache, "_yuzuri_shm_role", 0) == 2:
                _sync_shm_write_py(kv_cache)
            else:
                k_sel = key[:n_tok] if n_ovf == n_tok else key[:n_tok].index_select(0, ovf_idx)
                v_sel = value[:n_tok] if n_ovf == n_tok else value[:n_tok].index_select(0, ovf_idx)
                _write_cpu_overflow_slots(kv_cache, cpu_kv, b_cpu, o_cpu, k_sel, v_sel, page_size)
            _lh = _QSA_SPAN_CACHE.get(
                (kv_cache.device.index or 0, getattr(layer, "layer_name", ""))
            )
            if _lh is not None:
                if n_tok > 32:
                    _lh.clear()
                else:
                    _slib = _load_qsa_span_lib()
                    if _slib is not None:
                        _lh.invalidate_slots_cpu(slots.to("cpu", dtype=torch.int64), _slib)

        cls_impl.do_kv_cache_update = _do_kv_cache_update_ovf
        cls_impl._yuzuri_qsa_ovf_store_wrapped = True


_finder.after_import("vllm.models.qwen4_exp.nvidia.qsa", _hook_qwen4_qsa, hook_name=HOOK)


def _hook_v2_model_runner(m) -> None:
    if _overflow_bytes() <= 0:
        return
    cls = getattr(m, "GPUModelRunner", None) or getattr(m, "ModelRunner", None)
    if cls is None or not hasattr(cls, "_get_uniform_decode_token_count"):
        return
    if getattr(cls, "_yuzuri_ovf_v2_mr_wrapped", False):
        return
    orig = cls._get_uniform_decode_token_count

    def _get_uniform_decode_token_count(self, scheduler_output, dummy_run=False):
        n_gpu = _STATE["n_gpu"]
        has_ovf = False
        if n_gpu > 0:
            if not getattr(self, "_needs_cpu_block_tables", False):
                self._needs_cpu_block_tables = True
            bt_mgr = getattr(self, "block_tables", None)
            if bt_mgr is not None:
                in_gpu = getattr(bt_mgr, "input_block_tables", None)
                in_cpu = getattr(bt_mgr, "input_block_tables_cpu", None)
                if in_gpu and in_cpu and len(in_gpu) == len(in_cpu):
                    bt_map = _STATE.get("gpu_bt_to_cpu")
                    if bt_map is None or len(bt_map) != len(in_gpu):
                        _STATE["gpu_bt_to_cpu"] = {
                            int(g.data_ptr()): c for g, c in zip(in_gpu, in_cpu)
                        }
                        kv_cfg_m = getattr(self, "kv_cache_config", None)
                        grps_m = getattr(kv_cfg_m, "kv_cache_groups", None) if kv_cfg_m is not None else None
                        if grps_m is not None:
                            lbt = {}
                            for gi_m, grp_m in enumerate(grps_m):
                                if gi_m < len(in_cpu):
                                    for ln_m in (getattr(grp_m, "layer_names", None) or ()):
                                        lbt[ln_m] = in_cpu[gi_m]
                            _STATE["layer_bt_cpu"] = lbt
        mr_checked = False
        if not dummy_run and n_gpu > 0:
            bt_mgr = getattr(self, "block_tables", None)
            req_states = getattr(self, "req_states", None)
            cpu_bts = getattr(bt_mgr, "cpu_block_tables", None) if bt_mgr is not None else None
            r2i = getattr(req_states, "req_id_to_index", None) if req_states is not None else None
            num_blks_obj = getattr(bt_mgr, "num_blocks", None) if bt_mgr is not None else None
            num_blks_np = getattr(num_blks_obj, "np", num_blks_obj)
            bpkb = getattr(bt_mgr, "blocks_per_kv_block", None) if bt_mgr is not None else None
            if cpu_bts and r2i is not None and num_blks_np is not None:
                req_ids = getattr(scheduler_output, "num_scheduled_tokens", None) or {}
                if req_ids:
                    mr_checked = True
                for rid in req_ids:
                    if rid not in r2i:
                        mr_checked = False
                        continue
                    ridx = r2i.get(rid)
                    if ridx is None:
                        continue
                    kv_cfg = getattr(self, "kv_cache_config", None)
                    groups = getattr(kv_cfg, "kv_cache_groups", None) if kv_cfg is not None else None
                    split_layers = _STATE.get("cpu_raw") or {}
                    for gi, cbt in enumerate(cpu_bts):
                        if groups is not None and gi < len(groups) and split_layers:
                            glayers = getattr(groups[gi], "layer_names", None) or ()
                            if glayers and not any(ln in split_layers for ln in glayers):
                                continue
                        nb = int(num_blks_np[gi, ridx])
                        scale = int(bpkb[gi]) if bpkb is not None and gi < len(bpkb) else 1
                        if nb > 0 and int(cbt[ridx, :nb].max()) >= n_gpu * scale:
                            has_ovf = True
                            break
                    if has_ovf:
                        break
        _STATE["step_has_overflow"] = has_ovf
        _STATE["mr_ovf_checked"] = mr_checked
        if has_ovf and not _STATE["logged_overflow"]:
            print("[yuzuri-1cat] cpu_overflow_kv (v2-mr): emergency CPU overflow active (downgrading FULL CG)", flush=True)
            _STATE["logged_overflow"] = True
        return orig(self, scheduler_output, dummy_run)

    cls._get_uniform_decode_token_count = _get_uniform_decode_token_count
    if os.environ.get("YUZURI_1CAT_QSA_SPAN_PROFILE", "0") == "1":
        import time as _tstep
        _orig_exec = getattr(cls, "execute_model", None)
        _orig_samp = getattr(cls, "sample_tokens", None)
        if _orig_exec is not None and _orig_samp is not None:
            _st = {"n": 0, "exec": 0.0, "samp": 0.0, "eagle": 0.0, "gap": 0.0, "last": 0.0, "wrap_e": False}

            def _exec_prof(self, scheduler_output, *a, **kw):
                import torch
                if not _st["wrap_e"]:
                    spec = getattr(self, "speculator", None)
                    if spec is not None and hasattr(spec, "propose"):
                        _orig_prop = spec.propose
                        def _prop_prof(*pa, **pkw):
                            if _STATE["step_has_overflow"] and (self.device.index or 0) == 0:
                                torch.cuda.synchronize()
                                _te0 = _tstep.perf_counter()
                                _r = _orig_prop(*pa, **pkw)
                                torch.cuda.synchronize()
                                _st["eagle"] += (_tstep.perf_counter() - _te0) * 1000.0
                                return _r
                            return _orig_prop(*pa, **pkw)
                        spec.propose = _prop_prof
                    _st["wrap_e"] = True
                if (self.device.index or 0) == 0 and getattr(scheduler_output, "total_num_scheduled_tokens", 0) <= 8:
                    _t0 = _tstep.perf_counter()
                    if _st["last"] > 0 and _STATE["step_has_overflow"]:
                        _st["gap"] += (_t0 - _st["last"]) * 1000.0
                    res = _orig_exec(self, scheduler_output, *a, **kw)
                    if _STATE["step_has_overflow"]:
                        torch.cuda.synchronize()
                        _st["exec"] += (_tstep.perf_counter() - _t0) * 1000.0
                    return res
                return _orig_exec(self, scheduler_output, *a, **kw)

            def _samp_prof(self, *a, **kw):
                import torch
                if (self.device.index or 0) == 0 and _STATE["step_has_overflow"]:
                    _t0 = _tstep.perf_counter()
                    res = _orig_samp(self, *a, **kw)
                    torch.cuda.synchronize()
                    _t1 = _tstep.perf_counter()
                    _st["samp"] += (_t1 - _t0) * 1000.0
                    _st["last"] = _t1
                    _st["n"] += 1
                    if _st["n"] % 20 == 0:
                        k = _st["n"]
                        print(
                            f"[yuzuri-1cat:step-prof] steps={k} exec={_st['exec']/k:.2f}ms "
                            f"samp_total={_st['samp']/k:.2f}ms (eagle={_st['eagle']/k:.2f}ms) "
                            f"gap={_st['gap']/k:.2f}ms total={(_st['exec']+_st['samp']+_st['gap'])/k:.2f}ms",
                            flush=True,
                        )
                    return res
                return _orig_samp(self, *a, **kw)

            cls.execute_model = _exec_prof
            cls.sample_tokens = _samp_prof
    cls._yuzuri_ovf_v2_mr_wrapped = True


def _hook_v2_cudagraph(m) -> None:
    if _overflow_bytes() <= 0:
        return
    cls = getattr(m, "CudaGraphManager", None)
    if cls is None or not hasattr(cls, "dispatch"):
        return
    if getattr(cls, "_yuzuri_ovf_v2_cg_wrapped", False):
        return
    from vllm.config import CUDAGraphMode

    orig_dispatch = cls.dispatch
    orig_capture = cls.capture
    model_cg_cls = getattr(m, "ModelCudaGraphManager", None)
    split_cg_on = os.environ.get("YUZURI_1CAT_SPLIT_FULL_CG", "1").strip().lower() not in ("0", "false", "no", "off")

    def dispatch(self, num_reqs, num_tokens, uniform_token_count):
        desc = orig_dispatch(self, num_reqs, num_tokens, uniform_token_count)
        if _STATE["step_has_overflow"] and desc.cg_mode == CUDAGraphMode.FULL:
            # If this manager captured a QSA-split FULL graph for `desc`, keep
            # CUDAGraphMode.FULL so model_runner prepares static GDN/PLE buffers
            # and invokes our 13-segment replay in run_fullgraph!
            split_map = getattr(self, "_yuzuri_split_graphs", None)
            if split_map and desc in split_map:
                if os.environ.get("YUZURI_1CAT_QSA_SPAN_PROFILE", "0") == "1":
                    _dk = (type(self).__name__, num_tokens, "SPLIT")
                    _seen = _STATE.setdefault("logged_v2_cg", set())
                    if _dk not in _seen:
                        _seen.add(_dk)
                        print(
                            f"[yuzuri-1cat:cg] {type(self).__name__} nt={num_tokens} -> SPLIT_FULL ({len(split_map[desc][0])} graphs)",
                            flush=True,
                        )
                return desc
            res = None
            if getattr(self, "_graphs_captured", False) and 0 < num_tokens < len(self._candidates):
                for cand in self._candidates[num_tokens]:
                    if cand.cg_mode != CUDAGraphMode.FULL and m._is_compatible(
                        cand, num_reqs, num_tokens, uniform_token_count
                    ):
                        res = cand
                        break
            if res is None:
                res = m.BatchExecutionDescriptor(
                    cg_mode=CUDAGraphMode.NONE, num_tokens=num_tokens, num_reqs=num_reqs
                )
            if os.environ.get("YUZURI_1CAT_QSA_SPAN_PROFILE", "0") == "1":
                _dk = (type(self).__name__, num_tokens)
                _seen = _STATE.setdefault("logged_v2_cg", set())
                if _dk not in _seen:
                    _seen.add(_dk)
                    print(
                        f"[yuzuri-1cat:cg] {type(self).__name__} nt={num_tokens} -> {res.cg_mode.name} "
                        f"(orig={desc.cg_mode.name})",
                        flush=True,
                    )
            return res
        return desc

    def capture_with_split(self, create_forward_fn, progress_bar_desc="Capturing CUDA graphs"):
        captured_attn_states = orig_capture(self, create_forward_fn, progress_bar_desc)
        mgr_name = type(self).__name__
        is_multistep = (
            "single-graph" in progress_bar_desc.lower()
            or "multistep" in progress_bar_desc.lower()
        )
        eagle_reuse_on = (
            os.environ.get("YUZURI_1CAT_EAGLE_REUSE_CG", "1").strip().lower() not in ("0", "false", "no", "off")
            and mgr_name == "DecodeEagleCudaGraphManager"
        )
        if (
            not split_cg_on
            or mgr_name not in (
                "ModelCudaGraphManager",
                "PrefillEagleCudaGraphManager",
                "DecodeEagleCudaGraphManager",
            )
            or (is_multistep and not eagle_reuse_on)
            or getattr(self, "max_num_reqs", 0) != 1
        ):
            return captured_attn_states

        import torch
        from vllm.compilation.sm70_decode_graph import sm70_decode_graph_compilation
        get_offloader = m.get_offloader

        full_descs = [
            d for d in self._capture_descs.get(CUDAGraphMode.FULL, [])
            if d.attention_context_bucket is None and d in self.graphs
        ]
        if not full_descs:
            return captured_attn_states

        deep_split_on = (
            os.environ.get("YUZURI_1CAT_DEEP_SPLIT_CG", "1").strip().lower() not in ("0", "false", "no", "off")
            and os.environ.get("YUZURI_1CAT_QSA_SPAN_CACHE", "1").strip().lower() not in ("0", "false", "no", "off")
        )
        if deep_split_on and _load_qsa_span_lib() is not None:
            _env_hs = os.environ.get("YUZURI_1CAT_QSA_HOT_SPANS")
            if _env_hs is not None and _env_hs.strip():
                _hot_spans_target = int(_env_hs)
            else:
                # Default up to 5120 spans/layer (~20 MiB/layer), auto-capped to keep >=200 MiB VRAM headroom.
                _free_b = int(torch.cuda.mem_get_info(self.device)[0])
                _dev_layers = [
                    _l for _l in (_STATE.get("qsa_layers") or ())
                    if getattr(_l, "kv_cache", None) is not None and _l.kv_cache.device == self.device
                ]
                _n_est = max(11, len(_dev_layers) + 1)
                # Reserve 700 MiB headroom before Eagle capture + chunked prefill scratch (indexer tile +
                # 64 MiB stage + PLE/GDN activations + allocator margin); floor 2304 spans (9 MiB/layer)
                # covers nt=5 MTP4 verify without hot-cache overflow, cap 3072 spans (12 MiB/layer).
                _budget_per_layer = max(9 << 20, (_free_b - (700 << 20)) // _n_est)
                _sample_kv = _dev_layers[0].kv_cache if _dev_layers else None
                if _sample_kv is not None:
                    _span_b = 4 * 2 * int(_sample_kv.shape[3]) * int(_sample_kv.shape[4]) * _sample_kv.element_size()
                    _auto_hs = max(2304, min(3072, (_budget_per_layer // max(1, _span_b)) & ~63))
                else:
                    _auto_hs = 4096
                _hot_spans_target = _auto_hs
            for _layer in list(_STATE.get("qsa_layers") or ()):
                _kv = getattr(_layer, "kv_cache", None)
                _ckv = getattr(_kv, "_yuzuri_cpu_overflow", None) if _kv is not None else None
                if _ckv is None or _kv.device != self.device:
                    continue
                _ps = int(_kv.shape[2])
                if (
                    _ps < 16
                    or (_ps % 4) != 0
                    or ((4 * int(_kv.shape[3]) * int(_kv.shape[4]) * _kv.element_size()) % 16) != 0
                    or not _kv.is_contiguous()
                    or not _ckv.is_contiguous()
                ):
                    continue
                _didx = self.device.index or 0
                _skey = (_didx, _layer.layer_name)
                _hc = _QSA_SPAN_CACHE.get(_skey)
                _ng = _kv._yuzuri_n_gpu
                if _hc is None or _hc.page_size != _ps or _hc.n_gpu != _ng or _hc.n_cpu != int(_ckv.shape[0]):
                    _hc = _QsaSpanHotCache(
                        dev=self.device,
                        dtype=_kv.dtype,
                        page_size=_ps,
                        num_kv_heads=int(_kv.shape[3]),
                        head_dim=int(_kv.shape[4]),
                        n_gpu=_ng,
                        n_cpu=int(_ckv.shape[0]),
                        hot_spans_target=_hot_spans_target,
                        unified_kv=getattr(_kv, '_yuzuri_unified_kv', None),
                    )
                    _QSA_SPAN_CACHE[_skey] = _hc
                    if not _STATE.get("logged_span_cache"):
                        _STATE["logged_span_cache"] = True
                        print(
                            "[yuzuri-1cat] qsa_span_hot_cache active on %s: page_size=%d, hot_blocks=%d, n_slots=%d (%.1f MiB/layer, fused=1, unified=%d)"
                            % (
                                self.device,
                                _ps,
                                _hc.hot_blocks,
                                _hc.n_slots,
                                _hc.hot_blocks * _hc.blk_bytes / (1 << 20),
                                int(_hc.unified),
                            ),
                            flush=True,
                        )
                _kw_cap = int(getattr(getattr(_layer, "topk_indices_buffer", None), "shape", (1, 2048))[1])
                _hc._get_device_stage(16 * _kw_cap)
                _hc.get_hot_bt(1)
                _hc.get_eagle_compact_idx(_kw_cap)
                _wkey = (_didx, _kv.dtype, int(_kv.shape[3]), int(_kv.shape[4]))
                if ("dec_wr", _wkey) not in _QSA_STAGE_CACHE:
                    _QSA_STAGE_CACHE[("dec_wr", _wkey)] = (
                        torch.empty((1, 2, 8, int(_kv.shape[3]), int(_kv.shape[4])), dtype=_kv.dtype, device=self.device),
                        torch.arange(8, dtype=torch.int64, device=self.device),
                        torch.empty((2, 8, int(_kv.shape[3]), int(_kv.shape[4])), dtype=_kv.dtype, pin_memory=True),
                    )

        split_map = getattr(self, "_yuzuri_split_graphs", None)
        if split_map is None:
            split_map = {}
            self._yuzuri_split_graphs = split_map

        cap_ctx = self.get_capture_context()
        cap_stream = cap_ctx.stream
        cur_stream = torch.cuda.current_stream(self.device)
        with m.graph_capture(device=self.device, context=cap_ctx):
            with sm70_decode_graph_compilation(True):
                for desc in full_descs:
                    forward_fn, _ = create_forward_fn(desc)
                    torch.cuda.synchronize(self.device)
                    cap_stream.wait_stream(cur_stream)
                    g0 = torch.cuda.CUDAGraph()
                    sc = {
                        "graphs": [],
                        "qsa_calls": [],
                        "pool": self.pool,
                        "cur": g0,
                        "deep": deep_split_on,
                        "eagle_reuse": eagle_reuse_on,
                        "reuse_hits": 0,
                    }
                    _STATE["split_cg"] = sc
                    try:
                        with torch.cuda.stream(cap_stream):
                            get_offloader().sync_prev_onload()
                            g0.capture_begin(pool=self.pool)
                            forward_fn(CUDAGraphMode.NONE)
                            get_offloader().join_after_forward()
                            sc["cur"].capture_end()
                            sc["graphs"].append(sc["cur"])
                    except Exception as exc:
                        logger.warning("Split FULL graph capture skipped for %s: %s", desc, exc)
                        sc["graphs"].clear()
                        sc["qsa_calls"].clear()
                    finally:
                        _STATE["split_cg"] = None
                        cur_stream.wait_stream(cap_stream)
                    if sc["qsa_calls"] and len(sc["graphs"]) == len(sc["qsa_calls"]) + 1:
                        split_map[desc] = (sc["graphs"], sc["qsa_calls"])
                        if mgr_name == "PrefillEagleCudaGraphManager":
                            for _c in sc["qsa_calls"]:
                                _STATE.setdefault("eagle_qsa_layers", set()).add(_c[1])
                        n_deep = sum(1 for c in sc["qsa_calls"] if c[0] == "deep")
                        kind = "deep" if n_deep == len(sc["qsa_calls"]) else ("mixed" if n_deep else "outer")
                        print(
                            "[yuzuri-1cat] captured split FULL CUDA graph on %s: nt=%d, %d segments / %d QSA splits (%s)"
                            % (self.device, desc.num_tokens, len(sc["graphs"]), len(sc["qsa_calls"]), kind),
                            flush=True,
                        )
                    elif len(sc["graphs"]) == 1 and not sc["qsa_calls"] and sc.get("reuse_hits", 0) > 0:
                        split_map[desc] = (sc["graphs"], [])
                        print(
                            "[yuzuri-1cat] captured zero-bridge FULL CUDA graph on %s: nt=%d, %d QSA reuse hits (%s)"
                            % (self.device, desc.num_tokens, sc["reuse_hits"], "multistep" if is_multistep else "decode"),
                            flush=True,
                        )
        return captured_attn_states

    cls.dispatch = dispatch
    cls.capture = capture_with_split
    cls._yuzuri_ovf_v2_cg_wrapped = True

    orig_base_run_full = cls.run_fullgraph
    _deep_prof_st = {"n": 0, "graph_ms": 0.0, "bridge_ms": 0.0, "cmiss": 0, "gmiss": 0}

    def base_run_fullgraph_split(self, desc):
        if _STATE["step_has_overflow"]:
            split_map = getattr(self, "_yuzuri_split_graphs", None)
            if split_map and desc in split_map:
                get_offloader = m.get_offloader
                graphs, qsa_calls = split_map[desc]
                get_offloader().sync_prev_onload()
                if not qsa_calls:
                    graphs[0].replay()
                    return
                attn_meta = _STATE.get("last_attn_metadata")
                all_deep = all(c[0] == "deep" for c in qsa_calls)
                if all_deep:
                    _slib = _load_qsa_span_lib()
                    _prof = (
                        os.environ.get("YUZURI_1CAT_QSA_SPAN_PROFILE", "0") == "1"
                        and (self.device.index or 0) == 0
                    )
                    if _prof:
                        import time as _tp
                        import torch as _th
                    for i, (_, layer, hc, cpu_kv, selected, slots, wr_k, wr_v, t2r, _nt) in enumerate(qsa_calls):
                        if _prof:
                            _th.cuda.synchronize()
                            _tg0 = _tp.perf_counter()
                        graphs[i].replay()
                        if _prof:
                            _th.cuda.synchronize()
                            _tg1 = _tp.perf_counter()
                        main_meta = attn_meta[layer.layer_name]
                        bt = main_meta.block_table
                        _bt_cpu = getattr(main_meta, "_qsa_block_table_np", None)
                        if _bt_cpu is None:
                            _bt_cpu = (_STATE.get("gpu_bt_to_cpu") or {}).get(int(bt.data_ptr()))
                        if _bt_cpu is None:
                            _cand = (_STATE.get("layer_bt_cpu") or {}).get(layer.layer_name)
                            if _cand is not None and _cand.shape[1] == int(bt.shape[1]):
                                _bt_cpu = _cand
                        res = hc.decode_step_fused(
                            layer.kv_cache,
                            cpu_kv,
                            _bt_cpu,
                            int(bt.shape[0]),
                            int(bt.shape[1]),
                            t2r,
                            selected,
                            slots,
                            wr_k,
                            wr_v,
                            _slib,
                        )
                        if res is None:
                            raise RuntimeError(
                                "DeepSplitFullGraph span hot cache overflow on %s (n_slots=%d); raise YUZURI_1CAT_QSA_HOT_SPANS"
                                % (layer.layer_name, hc.n_slots)
                            )
                        hc.eagle_reuse_mode = "full"
                        if _prof:
                            _th.cuda.synchronize()
                            _tg2 = _tp.perf_counter()
                            _deep_prof_st["n"] += 1
                            _deep_prof_st["graph_ms"] += (_tg1 - _tg0) * 1000.0
                            _deep_prof_st["bridge_ms"] += (_tg2 - _tg1) * 1000.0
                            _deep_prof_st["cmiss"] += int(hc.out_counts[0].item())
                            _deep_prof_st["gmiss"] += int(hc.out_counts[1].item())
                            if _deep_prof_st["n"] % 130 == 0:
                                k = _deep_prof_st["n"]
                                print(
                                    "[yuzuri-1cat:deep-prof] calls=%d graph_seg=%.3fms bridge=%.3fms cmiss=%.1f gmiss=%.1f"
                                    % (
                                        k,
                                        _deep_prof_st["graph_ms"] / k,
                                        _deep_prof_st["bridge_ms"] / k,
                                        _deep_prof_st["cmiss"] / k,
                                        _deep_prof_st["gmiss"] / k,
                                    ),
                                    flush=True,
                                )
                    if _prof:
                        _th.cuda.synchronize()
                        _tg0 = _tp.perf_counter()
                    graphs[-1].replay()
                    if _prof:
                        _th.cuda.synchronize()
                        _deep_prof_st["graph_ms"] += (_tp.perf_counter() - _tg0) * 1000.0
                    return
                from vllm.forward_context import set_forward_context
                with set_forward_context(
                    attn_meta,
                    self.vllm_config,
                    num_tokens=desc.num_tokens,
                    cudagraph_runtime_mode=CUDAGraphMode.NONE,
                ):
                    for i, entry in enumerate(qsa_calls):
                        graphs[i].replay()
                        if entry[0] == "outer":
                            _, layer, hs, pos, q, k, v, out, gate = entry
                            layer._run_qsa(hs, pos, q, k, v, out, output_gate=gate)
                        else:
                            _, layer, hc, cpu_kv, selected, slots, wr_k, wr_v, t2r, _nt = entry
                            main_meta = attn_meta[layer.layer_name]
                            bt = main_meta.block_table
                            _bt_cpu = getattr(main_meta, "_qsa_block_table_np", None)
                            if _bt_cpu is None:
                                _bt_cpu = (_STATE.get("gpu_bt_to_cpu") or {}).get(int(bt.data_ptr()))
                            res = hc.decode_step_fused(
                                layer.kv_cache, cpu_kv, _bt_cpu,
                                int(bt.shape[0]), int(bt.shape[1]),
                                t2r, selected, slots, wr_k, wr_v, _load_qsa_span_lib(),
                            )
                            if res is None:
                                raise RuntimeError("DeepSplitFullGraph span hot cache overflow")
                    graphs[-1].replay()
                return
        return orig_base_run_full(self, desc)

    cls.run_fullgraph = base_run_fullgraph_split

    if model_cg_cls is not None and not getattr(model_cg_cls, "_yuzuri_split_sel_wrapped", False):
        orig_sel = getattr(model_cg_cls, "select_attention_graph", None)
        if orig_sel is not None:
            def select_attention_graph_ovf(self, desc, cpu_upper_bounds):
                if _STATE["step_has_overflow"]:
                    split_map = getattr(self, "_yuzuri_split_graphs", None)
                    if split_map and desc in split_map:
                        return desc
                return orig_sel(self, desc, cpu_upper_bounds)

            model_cg_cls.select_attention_graph = select_attention_graph_ovf
        model_cg_cls._yuzuri_split_sel_wrapped = True


def _hook_eagle_speculator(m) -> None:
    """Propagate step-0 compacted QSA hot-cache indices into Eagle's zero-bridge reuse buffer,
    and fall back from single-graph multistep decode only when it has no overflow graph."""
    if _overflow_bytes() <= 0:
        return
    cls = getattr(m, "EagleSpeculator", None)
    if cls is None or not hasattr(cls, "multi_step_decode"):
        return
    if getattr(cls, "_yuzuri_ovf_ms_wrapped", False):
        return

    orig_prefill_begin = getattr(cls, "_mtp_prefill_begin", None)
    if orig_prefill_begin is not None:
        def _mtp_prefill_begin_ovf(self):
            orig_prefill_begin(self)
            if _STATE["step_has_overflow"]:
                for _layer in (_STATE.get("eagle_qsa_layers") or ()):
                    _kv = getattr(_layer, "kv_cache", None)
                    if _kv is None:
                        continue
                    _hc = _QSA_SPAN_CACHE.get((_kv.device.index or 0, _layer.layer_name))
                    if _hc is not None:
                        _hc.eagle_reuse_mode = None
        cls._mtp_prefill_begin = _mtp_prefill_begin_ovf

    orig_prefill_end = getattr(cls, "_mtp_prefill_end", None)
    if orig_prefill_end is not None:
        def _mtp_prefill_end_ovf(self, num_reqs):
            orig_prefill_end(self, num_reqs)
            if _STATE["step_has_overflow"] and getattr(self, "share_mtp_topk_indices", False) and self.num_speculative_steps > 1:
                row_idx = self.last_token_indices[:num_reqs]
                attn_meta = _STATE.get("last_attn_metadata")
                _slib = _load_qsa_span_lib()
                for _layer in (_STATE.get("eagle_qsa_layers") or ()):
                    _kv = getattr(_layer, "kv_cache", None)
                    if _kv is None:
                        continue
                    _ckv = getattr(_kv, "_yuzuri_cpu_overflow", None)
                    _hc = _QSA_SPAN_CACHE.get((_kv.device.index or 0, _layer.layer_name))
                    if _hc is None:
                        continue
                    if _hc.eagle_reuse_mode == "full" and _hc.last_compact_2d is not None:
                        _k_w = int(_hc.last_compact_2d.shape[1])
                        _hc.get_eagle_compact_idx(_k_w)[:num_reqs].copy_(
                            _hc.last_compact_2d.index_select(0, row_idx)
                        )
                    elif (
                        _hc.eagle_reuse_mode == "last_rows"
                        and _hc.last_compact_2d is not None
                        and int(_hc.last_compact_2d.shape[0]) == num_reqs
                    ):
                        # run_last_rows_prefill already ran decode_step_fused on the exact num_reqs last rows!
                        _k_w = int(_hc.last_compact_2d.shape[1])
                        _hc.get_eagle_compact_idx(_k_w)[:num_reqs].copy_(_hc.last_compact_2d)
                    elif _ckv is not None and _slib is not None and isinstance(attn_meta, dict) and _layer.layer_name in attn_meta:
                        # Post-prefill step: PrefillEagle ran eager prefill, so compact_topk_indices
                        # just placed the final prefill token's top-k indices in topk_indices_buffer[:num_reqs].
                        # Populate hc.hot_kv + eagle_compact_idx once with n_wr=0.
                        _mm = attn_meta[_layer.layer_name]
                        _bt = _mm.block_table
                        _bt_cpu = getattr(_mm, "_qsa_block_table_np", None)
                        if _bt_cpu is None:
                            _bt_cpu = (_STATE.get("gpu_bt_to_cpu") or {}).get(int(_bt.data_ptr()))
                        if _bt_cpu is None:
                            _cand = (_STATE.get("layer_bt_cpu") or {}).get(_layer.layer_name)
                            if _cand is not None and _cand.shape[1] == int(_bt.shape[1]):
                                _bt_cpu = _cand
                        if _bt_cpu is not None:
                            _sel = _layer.topk_indices_buffer[:num_reqs]
                            _res = _hc.decode_step_fused(
                                _kv, _ckv, _bt_cpu,
                                int(_bt.shape[0]), int(_bt.shape[1]),
                                None, _sel, None, None, None, _slib,
                            )
                            if _res is not None:
                                _hc.get_eagle_compact_idx(int(_sel.shape[1]))[:num_reqs].copy_(_res[0])
        cls._mtp_prefill_end = _mtp_prefill_end_ovf

    orig_ms = cls.multi_step_decode

    def multi_step_decode_ovf(self, *args, **kwargs):
        if _STATE["step_has_overflow"]:
            saved_ms = getattr(self, "multistep_cudagraph_manager", None)
            saved_ad = getattr(self, "adaptive_multistep_managers", None)
            need_bypass_ms = saved_ms is not None and not getattr(saved_ms, "_yuzuri_split_graphs", None)
            need_bypass_ad = bool(saved_ad) and not all(
                getattr(mgr, "_yuzuri_split_graphs", None) for mgr in saved_ad.values()
            )
            if need_bypass_ms or need_bypass_ad:
                if need_bypass_ms:
                    self.multistep_cudagraph_manager = None
                if need_bypass_ad:
                    self.adaptive_multistep_managers = {}
                try:
                    return orig_ms(self, *args, **kwargs)
                finally:
                    if need_bypass_ms:
                        self.multistep_cudagraph_manager = saved_ms
                    if need_bypass_ad:
                        self.adaptive_multistep_managers = saved_ad
        return orig_ms(self, *args, **kwargs)

    cls.multi_step_decode = multi_step_decode_ovf
    cls._yuzuri_ovf_ms_wrapped = True


_finder.after_import("vllm.v1.worker.gpu.model_runner", _hook_v2_model_runner, hook_name=HOOK)
_finder.after_import("vllm.v1.worker.gpu.cudagraph_utils", _hook_v2_cudagraph, hook_name=HOOK)
_finder.after_import("vllm.v1.worker.gpu.spec_decode.eagle.speculator", _hook_eagle_speculator, hook_name=HOOK)
