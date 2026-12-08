"""Seam 6: Qwen4Exp QSA sparse overflow hook (zero overhead when GPU-resident)."""
import os

from yuzuri_1cat import _seam
from yuzuri_1cat.hooks.cpu_overflow._qsa_hot_cache import (
    _QSA_PROF,
    _QSA_SPAN_CACHE,
    _QSA_SPAN_GPU_STAGE,
    _QSA_SPAN_PIN_RING,
    _QSA_STAGE_CACHE,
    _QsaSpanHotCache,
    _load_qsa_span_lib,
)
from yuzuri_1cat.hooks.cpu_overflow._shm_p12 import (
    _STATE,
    _cpu_ovf_p12_enabled,
    _is_cuda_capturing,
    _current_overflow_bytes as _overflow_bytes,
    _p12_ovf_tok_bytes,
    _read_cpu_overflow_blocks,
    _stage_cpu_overflow_blocks_to_gpu,
    _sync_shm_write_py,
    _write_cpu_overflow_slots,
    logger,
)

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


