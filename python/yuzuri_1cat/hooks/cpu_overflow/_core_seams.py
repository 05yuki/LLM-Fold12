"""Core vLLM 2-tier KV seams (kv_cache_utils, block_pool, V1/V2 runner, Triton/FlashV100)."""
import os

from yuzuri_1cat import _seam
from yuzuri_1cat.hooks.cpu_overflow._qsa_hot_cache import _load_qsa_span_lib
from yuzuri_1cat.hooks.cpu_overflow._shm_p12 import (
    HOOK,
    _STATE,
    _AlignedShmRegion,
    _alloc_cpu_overflow,
    _compute_split_for_config,
    _cpu_ovf_p12_enabled,
    _cpu_ovf_shm_enabled,
    _get_tp_kv_sharing_info,
    _host_avail_bytes,
    _is_cuda_capturing,
    _is_gpu_pinned_kv_tensor,
    _map_shared_shm,
    _current_overflow_bytes as _overflow_bytes,
    _p12_ovf_tok_bytes,
    _read_cpu_overflow_blocks,
    _recv_shm_fds,
    _send_shm_fds,
    _shm_avail_bytes,
    _shmem_has_thp,
    _stage_cpu_overflow_blocks_to_gpu,
    _sync_shm_write_py,
    _use_pinned_overflow,
    _write_cpu_overflow_slots,
    compute_split,
    logger,
)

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

