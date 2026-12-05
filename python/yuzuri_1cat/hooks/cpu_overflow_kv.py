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


def _alloc_cpu_overflow(cpu_size: int, pinned: bool):
    import torch
    if pinned:
        return torch.zeros(cpu_size, dtype=torch.int8, device="cpu", pin_memory=True)
    return torch.empty(cpu_size, dtype=torch.int8, device="cpu")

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
            if has_overflow:
                if not _STATE["logged_overflow"]:
                    print(
                        "[yuzuri-1cat] cpu_overflow_kv: emergency CPU overflow active "
                        f"(forcing eager step for CPU-backed blocks, dbg={_ovf_dbg})",
                        flush=True,
                    )
                    _STATE["logged_overflow"] = True
                force_eager = True
            return orig(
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
                or torch.cuda.is_current_stream_capturing()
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
                or torch.cuda.is_current_stream_capturing()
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

            # Keep QSA indexer (compressed_key_cache, raw_key_cache) and Mamba/PLE state caches 100% GPU-resident;
            # only split large attention KV caches into the 2-tier GPU + CPU pinned pool.
            def _is_gpu_pinned_indexer(t):
                return any(
                    ("raw_key_cache" in ln or "compressed_key_cache" in ln)
                    for ln in t.shared_by
                )

            keep_gpu_tensors = [t for t in active_tensors if _is_gpu_pinned_indexer(t)]
            split_tensors = [t for t in active_tensors if not _is_gpu_pinned_indexer(t)]
            keep_gpu_bytes = sum(t.size for t in keep_gpu_tensors)
            split_total = sum(t.size for t in split_tensors)
            gpu_budget_total = max(0, total_bytes - ob)
            gpu_for_split = max(0, gpu_budget_total - keep_gpu_bytes)
            if split_total <= 0 or gpu_for_split >= split_total:
                return orig(kv_cache_config, shared_layers, device)

            num_blocks = kv_cache_config.num_blocks
            n_gpu = max(1, min(num_blocks - 1, int(num_blocks * gpu_for_split // split_total)))
            n_cpu = num_blocks - n_gpu

            _STATE["n_gpu"] = n_gpu
            _STATE["n_cpu"] = n_cpu
            _STATE["cpu_raw"] = {}
            _STATE["layer_n_gpu"] = {}

            kv_cache_raw_tensors = m.allocate_host_kv_cache_pool(kv_cache_config, device)
            for kv_cache_tensor in keep_gpu_tensors:
                gpu_t = torch.zeros(kv_cache_tensor.size, dtype=torch.int8, device=device)
                for layer_name in kv_cache_tensor.shared_by:
                    kv_cache_raw_tensors[layer_name] = gpu_t
            for kv_cache_tensor in split_tensors:
                per_blk = kv_cache_tensor.size // num_blocks
                gpu_size = per_blk * n_gpu
                cpu_size = kv_cache_tensor.size - gpu_size
                gpu_t = torch.zeros(gpu_size, dtype=torch.int8, device=device)
                cpu_t = _alloc_cpu_overflow(cpu_size, _use_pinned_overflow(ob))
                for layer_name in kv_cache_tensor.shared_by:
                    kv_cache_raw_tensors[layer_name] = gpu_t
                    _STATE["cpu_raw"][layer_name] = cpu_t

            gpu_gib = (keep_gpu_bytes + sum(t.size // num_blocks * n_gpu for t in split_tensors)) / (1 << 30)
            cpu_gib = sum(t.size - (t.size // num_blocks * n_gpu) for t in split_tensors) / (1 << 30)
            print(
                f"[yuzuri-1cat] allocated 2-tier KV (v2) on {device}: GPU={n_gpu} blocks "
                f"({gpu_gib:.2f} GiB, indexer_gpu={keep_gpu_bytes/(1<<30):.2f} GiB) + "
                f"CPU_pinned={n_cpu} blocks ({cpu_gib:.2f} GiB)",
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
            return kv_caches

        return _reshape_kv_cache

    def _make_build_meta(orig):
        def build_attn_metadata(*args, **kwargs):
            meta = orig(*args, **kwargs)
            n_gpu = _STATE["n_gpu"]
            has_overflow = False
            layer_ng = _STATE.get("layer_n_gpu") or {}
            if n_gpu > 0 and isinstance(meta, dict) and not torch.cuda.is_current_stream_capturing():
                saw_split = False
                for lname, md in meta.items():
                    ng_l = layer_ng.get(lname)
                    if ng_l is None:
                        continue
                    saw_split = True
                    bt = getattr(md, "block_table", None)
                    if bt is not None and bt.numel() > 0:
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
                or torch.cuda.is_current_stream_capturing()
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


def _hook_qwen4_qsa(m) -> None:
    cls_attn = getattr(m, "Qwen4ExpQSAAttention", None)
    cls_impl = getattr(m, "Qwen4ExpQSAFlashAttentionImpl", None)
    if cls_attn is None or cls_impl is None or _overflow_bytes() <= 0:
        return
    if getattr(cls_attn, "_yuzuri_qsa_ovf_wrapped", False):
        return

    import copy
    import torch
    from vllm.forward_context import get_forward_context

    max_stage_bytes = int(os.environ.get("YUZURI_1CAT_QSA_STAGE_MIB", "96")) << 20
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
        if (
            cpu_kv is None
            or getattr(self, "host_kv_enabled", False)
            or torch.cuda.is_current_stream_capturing()
        ):
            return orig_run_qsa(
                self, hidden_states, positions, query, key, value, output, output_gate=output_gate
            )
        if not _STATE["step_has_overflow"]:
            # Decode steps stay on 0-overhead native GPU path; for prefill steps also double-check slots/bt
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
        selected = self.indexer(
            hidden_states,
            positions,
            self.topk_indices_buffer[:num_tokens],
            select=not dense,
        )
        if selected is None:
            selected = self.topk_indices_buffer[:num_tokens]

        # 2. Split KV cache write between GPU blocks (< n_gpu) and CPU overflow blocks (>= n_gpu)
        n_gpu = self.kv_cache._yuzuri_n_gpu
        page_size = int(self.kv_cache.shape[2])  # [n_gpu, 2, page_size, H_kv, D]
        gpu_slot_limit = n_gpu * page_size
        slots = main_metadata.slot_mapping[:num_tokens].to(torch.int64)
        ovf_mask = slots >= gpu_slot_limit
        has_ovf_write = bool(ovf_mask.any().item())
        impl = self.impl

        if query.dim() == 2:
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
                tmp_cpu = tmp_kv[0].cpu()
                cpu_kv[b_cpu, 0, o_cpu] = tmp_cpu[0]
                cpu_kv[b_cpu, 1, o_cpu] = tmp_cpu[1]
            query = key = value = prepared
        else:
            gpu_slots = (
                torch.where(ovf_mask, torch.full_like(slots, -1), slots).to(main_metadata.slot_mapping.dtype)
                if has_ovf_write
                else main_metadata.slot_mapping
            )
            impl.do_kv_cache_update(self, key, value, self.kv_cache, gpu_slots)
            if has_ovf_write:
                ovf_idx = ovf_mask.nonzero(as_tuple=False).squeeze(-1)
                ovf_slots_cpu = slots.index_select(0, ovf_idx).to("cpu", dtype=torch.int64)
                b_cpu = torch.div(ovf_slots_cpu, page_size, rounding_mode="floor") - n_gpu
                o_cpu = ovf_slots_cpu % page_size
                cpu_kv[b_cpu, 0, o_cpu] = key.index_select(0, ovf_idx).cpu()
                cpu_kv[b_cpu, 1, o_cpu] = value.index_select(0, ovf_idx).cpu()

        # 3. Sparse / dense attention with on-demand block staging from CPU overflow
        bt = main_metadata.block_table
        t2r = side_metadata.token_to_req[:num_tokens]
        qpos = side_metadata.logical_positions[:num_tokens]
        slens = side_metadata.seq_lens
        dev = query.device

        import inspect as _insp
        _has_dsp = "dense_short_prefill" in _insp.signature(impl.forward_qsa).parameters
        def _stage_and_run(q_s, idx_s, t2r_s, qpos_s, gate_s, out_s, use_dense_dec, use_dense_pf=False):
            n_q = int(q_s.shape[0])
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
            # Sub-batch query rows only if unique blocks exceed byte budget (~96 MiB = 3,072 blocks @ page_size=32)
            if not (use_dense_dec or use_dense_pf) and n_uniq > max_stage_blocks and n_q > 256:
                step_m = max(256, n_q // ((n_uniq + max_stage_blocks - 1) // max_stage_blocks))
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
                alloc_n = max(n_uniq, min(max_stage_blocks, 2048))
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
                    alloc_p = max(n_c, min(max_stage_blocks, 2048))
                    p_buf = torch.empty(
                        (alloc_p, 2, page_size, int(self.kv_cache.shape[3]), int(self.kv_cache.shape[4])),
                        dtype=self.kv_cache.dtype,
                        pin_memory=True,
                    )
                    _PIN_STAGE_CACHE[skey] = p_buf
                c_ids = (uniq[n_g:] - n_gpu).to("cpu", dtype=torch.int64)
                torch.index_select(cpu_kv, 0, c_ids, out=p_buf[:n_c])
                staged_kv[n_g:].copy_(p_buf[:n_c], non_blocking=False)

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
                for rid in req_ids:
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
        if has_ovf and not _STATE["logged_overflow"]:
            print("[yuzuri-1cat] cpu_overflow_kv (v2-mr): emergency CPU overflow active (downgrading FULL CG)", flush=True)
            _STATE["logged_overflow"] = True
        return orig(self, scheduler_output, dummy_run)

    cls._get_uniform_decode_token_count = _get_uniform_decode_token_count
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

    def dispatch(self, num_reqs, num_tokens, uniform_token_count):
        desc = orig_dispatch(self, num_reqs, num_tokens, uniform_token_count)
        if _STATE["step_has_overflow"] and desc.cg_mode == CUDAGraphMode.FULL:
            if getattr(self, "_graphs_captured", False) and 0 < num_tokens < len(self._candidates):
                for cand in self._candidates[num_tokens]:
                    if cand.cg_mode != CUDAGraphMode.FULL and m._is_compatible(
                        cand, num_reqs, num_tokens, uniform_token_count
                    ):
                        return cand
            return m.BatchExecutionDescriptor(
                cg_mode=CUDAGraphMode.NONE, num_tokens=num_tokens, num_reqs=num_reqs
            )
        return desc

    cls.dispatch = dispatch
    cls._yuzuri_ovf_v2_cg_wrapped = True


_finder.after_import("vllm.v1.worker.gpu.model_runner", _hook_v2_model_runner, hook_name=HOOK)
_finder.after_import("vllm.v1.worker.gpu.cudagraph_utils", _hook_v2_cudagraph, hook_name=HOOK)
