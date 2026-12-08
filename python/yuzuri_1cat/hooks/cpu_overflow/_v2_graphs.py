"""V2 ModelRunner overflow step hooks, QSA-split FULL CUDA graphs, and Eagle multistep reuse."""
import os

from yuzuri_1cat import _seam
from yuzuri_1cat.hooks.cpu_overflow._qsa_hot_cache import _QSA_PROF, _QSA_SPAN_CACHE, _load_qsa_span_lib
from yuzuri_1cat.hooks.cpu_overflow._shm_p12 import (
    _STATE,
    _is_cuda_capturing,
    _current_overflow_bytes as _overflow_bytes,
    logger,
)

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

