"""12-bit BF16-precision KV cache (p12-KV) + cooperative-decode FlashDecoding for TRITON_ATTN.

Opt-in via YUZURI_1CAT_P12_KV=1.
Inline per-vector layout inside vLLM's kv_cache (5D [B, 2, BS, Hkv, pe] or upstream 4D [B, Hkv, BS, 2*pe]):
  packed_bytes(D) = D + D // 2 + 16  (packed_elems = packed_bytes // 2 for 16-bit dtype view)
    - sm[D]      (uint8): sign + 7-bit mantissa
    - ex[D // 2] (uint8): 4-bit exponent offset 0..14, 15 = 0.0 or CSR escape
    - meta[16B]  (uint4): {base_u32, esc_off, esc_cnt, P12_KV_MAGIC}

Bit-exact for BF16 KV (SM80+ --dtype bfloat16); on SM70/SM75 (--dtype half), FP16 K/V (10-bit
mantissa) is rounded to BF16 (7-bit mantissa). Net KV VRAM reduction including the per-block
escape pool (default 32 entries/block = 8 B/tok): 15.6% (D=128), 20.3% (D=256), 22.7% (D=512).
"""
import ctypes
import inspect
import os
import sys

from yuzuri_1cat import _features, _finder, _libs, _seam

HOOK = "p12_kv"
_features.register(
    HOOK,
    optional=_features.OPT,
    group="kv_cache",
    what="12-bit BF16-precision KV cache (p12-KV) + cooperative-decode FlashDecoding",
)

SUPPORTED_HEAD_DIMS = (128, 256, 512)
_LIB = None
_KV_CACHE_POOLS: dict[tuple, tuple] = {}
_DECODE_SCRATCH: dict[tuple, tuple] = {}
_PREFILL_SCRATCH: dict[tuple, tuple] = {}
_LOGGED = False
_OVERFLOW_WARNED = False
_TRITON_HOOKED = False


def _cpu_overflow_active() -> bool:
    for var in ("YUZURI_1CAT_CPU_OVERFLOW_GIB", "YUZURI_1CAT_CPU_OVERFLOW_KV_GB"):
        raw = os.environ.get(var, "").strip()
        if raw:
            try:
                if float(raw) > 0.0:
                    return True
            except ValueError:
                pass
    return False


def _enabled() -> bool:
    global _OVERFLOW_WARNED
    if os.environ.get("YUZURI_1CAT_P12_KV", "0") != "1":
        return False
    if _cpu_overflow_active():
        if not _OVERFLOW_WARNED:
            _OVERFLOW_WARNED = True
            print(
                "[yuzuri-1cat] WARNING: p12-kv is mutually exclusive with CPU overflow KV "
                "(YUZURI_1CAT_CPU_OVERFLOW_GIB > 0); disabling p12-kv.",
                file=sys.stderr,
                flush=True,
            )
        return False
    return True


def _explicit_attention_backend() -> str:
    env_b = os.environ.get("VLLM_ATTENTION_BACKEND", "").strip().upper()
    if env_b:
        return env_b
    argv = sys.argv
    for i, arg in enumerate(argv):
        if arg == "--attention-backend" and i + 1 < len(argv):
            return argv[i + 1].strip().upper()
        if arg.startswith("--attention-backend="):
            return arg.split("=", 1)[1].strip().upper()
    return ""


def _triton_backend_allowed() -> bool:
    """Return True only when TRITON_ATTN is selected (never shrink page_size for FA2/FA3/FlashInfer)."""
    backend = _explicit_attention_backend()
    if backend:
        return backend == "TRITON_ATTN"
    return _TRITON_HOOKED


def packed_bytes(head_size: int) -> int:
    return head_size + (head_size // 2) + 16


def packed_elems(head_size: int) -> int:
    return packed_bytes(head_size) // 2


def _split_p12_kv_cache(kv_cache, head_size: int):
    """Return (key_cache, value_cache) views of shape [num_blocks, block_size, num_kv_heads, packed_elems],
    supporting both 5D [B, 2, BS, Hkv, pe] (1Cat-vLLM / vLLM <=0.11) and 4D [B, Hkv, BS, 2*pe] (upstream vLLM main).
    Returns None if kv_cache is not a p12-KV packed tensor.
    """
    if kv_cache is None:
        return None
    pe = packed_elems(head_size)
    if kv_cache.ndim == 5 and kv_cache.shape[-1] == pe:
        return kv_cache.unbind(1)
    if kv_cache.ndim == 4 and kv_cache.shape[-1] == 2 * pe:
        return kv_cache[..., :pe].transpose(1, 2), kv_cache[..., pe:].transpose(1, 2)
    return None


def _find_lib_path() -> str | None:
    return _libs.find_lib("libp12_kv.so", ("YUZURI_1CAT_P12_KV_LIB",))


def _check_cuda(rc: int, op: str) -> None:
    if rc != 0:
        raise RuntimeError(f"[yuzuri-1cat] p12-kv CUDA launch error in {op} (cudaError_t={rc})")


def _get_lib():
    global _LIB
    if _LIB is not None:
        return _LIB
    path = _find_lib_path()
    if path is None:
        return None
    lib = ctypes.CDLL(path)
    lib.p12_kv_pack_inline.restype = ctypes.c_int
    lib.p12_kv_pack_inline.argtypes = [
        ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64,
        ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
    ]
    lib.p12_kv_unpack_blocks_inline.restype = ctypes.c_int
    lib.p12_kv_unpack_blocks_inline.argtypes = [
        ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
        ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
    ]
    lib.p12_kv_decode_coop_inline_launch.restype = ctypes.c_int
    lib.p12_kv_decode_coop_inline_launch.argtypes = [
        ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64,
        ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_void_p, ctypes.c_uint32,
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_float, ctypes.c_float, ctypes.c_int, ctypes.c_void_p,
    ]
    _LIB = lib
    return _LIB


def _choose_splits(
    num_seqs: int,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    q_len: int,
    sliding_window: int,
    max_seq_len: int,
) -> int:
    import torch
    sm_count = torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count
    eff_len = min(max_seq_len, sliding_window) if (sliding_window > 0 and max_seq_len > 0) else max_seq_len
    if q_len <= 1:
        num_q_chunks = 1
    else:
        gqa = max(1, num_q_heads // max(1, num_kv_heads))
        max_warps_q1 = 16 if head_dim == 512 else 24
        groups_q1 = max(1, max_warps_q1 // gqa)
        groups_q2 = max(1, 16 // gqa)
        use_qpw2 = (head_dim <= 256 and q_len > groups_q1 and (groups_q2 * 2) > groups_q1)
        q_per_warp = 2 if use_qpw2 else 1
        max_groups = groups_q2 if use_qpw2 else groups_q1
        q_chunk_size = min(q_len, max_groups * q_per_warp)
        num_q_chunks = (q_len + q_chunk_size - 1) // max(1, q_chunk_size)
    target_ctas = sm_count * 2
    denom = max(1, num_seqs * num_q_chunks * num_kv_heads)
    splits = max(1, (target_ctas + denom - 1) // denom)
    if eff_len > 0:
        splits = min(splits, max(1, (eff_len + 63) // 64))
    return min(splits, 160)


def _kv_cache_pool_key(key_cache, value_cache) -> tuple:
    """Key escape pools by physical kv_cache backing storage so KV-sharing layers read the donor's pool."""
    return (int(key_cache.data_ptr()), int(value_cache.data_ptr()), tuple(key_cache.shape), key_cache.device)


def _ensure_layer_rings(
    impl, device, num_blocks: int, num_kv_heads: int, cache_key: tuple | None = None, block_size: int = 16
):
    import torch
    env_esc = os.environ.get("YUZURI_1CAT_P12_KV_ESC_PER_BLOCK")
    esc_per_block = int(env_esc) if env_esc is not None else max(32, int(block_size) * 2)
    total_bh = max(1, int(num_blocks) * int(num_kv_heads))
    pool_cap = total_bh * esc_per_block
    rings = _KV_CACHE_POOLS.get(cache_key) if cache_key is not None else getattr(impl, "_p12_kv_rings", None)
    if rings is not None:
        if rings[6] < pool_cap or rings[7] != esc_per_block:
            raise RuntimeError(
                f"[yuzuri-1cat] p12-kv escape pool cannot be resized mid-run "
                f"(existing cap={rings[6]}, esc_per_block={rings[7]}; "
                f"requested cap={pool_cap}, esc_per_block={esc_per_block}) "
                f"because live KV blocks hold escape offsets into the existing pool."
            )
        impl._p12_kv_rings = rings
        return rings
    k_pool = torch.empty(pool_cap, dtype=torch.int32, device=device)
    k_blk_cur = torch.zeros(total_bh, dtype=torch.int32, device=device)
    k_drop = torch.zeros(1, dtype=torch.int32, device=device)
    v_pool = torch.empty(pool_cap, dtype=torch.int32, device=device)
    v_blk_cur = torch.zeros(total_bh, dtype=torch.int32, device=device)
    v_drop = torch.zeros(1, dtype=torch.int32, device=device)
    rings = (k_pool, k_blk_cur, k_drop, v_pool, v_blk_cur, v_drop, pool_cap, esc_per_block)
    if cache_key is not None:
        _KV_CACHE_POOLS[cache_key] = rings
    impl._p12_kv_rings = rings
    impl._p12_kv_pack_calls = 0
    impl._p12_kv_last_dropped = 0
    return rings


def get_escape_ring_stats(impl) -> dict[str, int]:
    """Return active/dropped escape counts and pool sizing for a layer's p12-KV per-block escape pool."""
    rings = getattr(impl, "_p12_kv_rings", None)
    if rings is None:
        return {
            "k_active": 0, "k_dropped": 0,
            "v_active": 0, "v_dropped": 0,
            "pool_cap": 0, "esc_per_block": 0,
        }
    _, k_blk_cur, k_drop, _, v_blk_cur, v_drop, pool_cap, esc_per_block = rings
    return {
        "k_active": int(k_blk_cur.sum().item()),
        "k_dropped": int(k_drop[0].item()),
        "v_active": int(v_blk_cur.sum().item()),
        "v_dropped": int(v_drop[0].item()),
        "pool_cap": int(pool_cap),
        "esc_per_block": int(esc_per_block),
    }


_PROM_ESC_DROPS = None
_PROM_ESC_DROPS_INIT = False


def _get_prom_esc_drops():
    global _PROM_ESC_DROPS, _PROM_ESC_DROPS_INIT
    if _PROM_ESC_DROPS_INIT:
        return _PROM_ESC_DROPS
    _PROM_ESC_DROPS_INIT = True
    try:
        from prometheus_client import Counter, REGISTRY

        name = "llm_fold12_p12_kv_escape_drops_total"
        existing = getattr(REGISTRY, "_names_to_collectors", {}).get(name)
        if existing is not None:
            _PROM_ESC_DROPS = existing
        else:
            _PROM_ESC_DROPS = Counter(
                name,
                "Total p12-KV per-block escape pool overflows clamped to the 15-exponent window boundary",
                ["kind"],
            )
    except Exception:
        _PROM_ESC_DROPS = None
    return _PROM_ESC_DROPS


def _check_ring_overflow(impl, k_drop, v_drop, esc_per_block: int, num_tokens: int) -> None:
    """Check GPU drop counters periodically (or on prefill chunks) so per-block overflow is never silent."""
    calls = getattr(impl, "_p12_kv_pack_calls", 0) + 1
    impl._p12_kv_pack_calls = calls
    if num_tokens < 64 and (calls & 255) != 0:
        return
    kd = int(k_drop[0].item())
    vd = int(v_drop[0].item())
    total_drop = kd + vd
    if total_drop <= 0:
        return
    prev_k = getattr(impl, "_p12_kv_last_k_dropped", 0)
    prev_v = getattr(impl, "_p12_kv_last_v_dropped", 0)
    dk = max(0, kd - prev_k)
    dv = max(0, vd - prev_v)
    if dk > 0 or dv > 0:
        impl._p12_kv_last_k_dropped = kd
        impl._p12_kv_last_v_dropped = vd
        impl._p12_kv_last_dropped = total_drop
        ctr = _get_prom_esc_drops()
        if ctr is not None:
            if dk > 0:
                ctr.labels(kind="k").inc(dk)
            if dv > 0:
                ctr.labels(kind="v").inc(dv)
        msg = (
            f"[yuzuri-1cat] WARNING: p12-kv per-block escape pool overflowed "
            f"(k_dropped={kd}, v_dropped={vd}, esc_per_block={esc_per_block}). "
            f"Overflowed high outliers clamped to 15-exp window boundary; increase YUZURI_1CAT_P12_KV_ESC_PER_BLOCK."
        )
        print(msg, file=sys.stderr, flush=True)
        if os.environ.get("YUZURI_1CAT_P12_KV_STRICT", "0") == "1":
            raise RuntimeError(msg)


def _get_decode_scratch(device, num_q_rows: int, num_q_heads: int, num_splits: int, head_dim: int):
    import torch
    key = (device, num_q_heads, head_dim)
    buf = _DECODE_SCRATCH.get(key)
    if buf is None or buf[0].shape[0] < num_q_rows or buf[0].shape[2] < num_splits:
        r_cap = max(num_q_rows, 8)
        s_cap = max(num_splits, 160)
        po = torch.empty((r_cap, num_q_heads, s_cap, head_dim), dtype=torch.float32, device=device)
        pm = torch.empty((r_cap, num_q_heads, s_cap), dtype=torch.float32, device=device)
        ps = torch.empty((r_cap, num_q_heads, s_cap), dtype=torch.float32, device=device)
        buf = (po, pm, ps)
        _DECODE_SCRATCH[key] = buf
    return buf[0][:num_q_rows, :, :num_splits, :], buf[1][:num_q_rows, :, :num_splits], buf[2][:num_q_rows, :, :num_splits]


def _get_prefill_scratch(device, num_blocks: int, block_size: int, num_kv_heads: int, head_dim: int, dtype):
    import torch
    shape = (num_blocks, block_size, num_kv_heads, head_dim)
    need = num_blocks * block_size * num_kv_heads * head_dim
    if need > 4 * 1024 * 1024:
        return torch.empty(shape, dtype=dtype, device=device), torch.empty(shape, dtype=dtype, device=device)
    key = (device, dtype)
    buf = _PREFILL_SCRATCH.get(key)
    if buf is None or buf[0].numel() < need:
        cap = max(need, 2 * 1024 * 1024)
        buf = (torch.empty(cap, dtype=dtype, device=device), torch.empty(cap, dtype=dtype, device=device))
        _PREFILL_SCRATCH[key] = buf
    return buf[0][:need].view(shape), buf[1][:need].view(shape)


def _hook_kv_spec(m) -> None:
    if not _enabled():
        return
    import torch

    base_cls = getattr(m, "AttentionSpec", None)
    if base_cls is None:
        return
    targets = [base_cls]
    for name in ("FullAttentionSpec", "SlidingWindowSpec", "ChunkedLocalAttentionSpec"):
        sub = getattr(m, name, None)
        if sub is not None and "real_page_size_bytes" in sub.__dict__:
            targets.append(sub)

    for cls in targets:
        orig_prop = cls.real_page_size_bytes.fget

        def _make_prop(orig):
            def _p12_real_page_size_bytes(self) -> int:
                if (
                    _enabled()
                    and _triton_backend_allowed()
                    and _find_lib_path() is not None
                    and getattr(self, "state_content_bytes", None) is None
                    and self.head_size in SUPPORTED_HEAD_DIMS
                    and self.dtype in (torch.float16, torch.bfloat16)
                    and not getattr(self.kv_quant_mode, "is_nvfp4", False)
                    and not getattr(self.kv_quant_mode, "is_per_token_head", False)
                    and not getattr(self.kv_quant_mode, "is_fp8", False)
                ):
                    return 2 * self.block_size * self.num_kv_heads * packed_bytes(self.head_size)
                return orig(self)
            return property(_p12_real_page_size_bytes)

        cls.real_page_size_bytes = _make_prop(orig_prop)


def _hook_triton_attn(m) -> None:
    global _TRITON_HOOKED
    if not _enabled():
        return
    lib = _get_lib()
    if lib is None:
        return

    import torch

    backend_cls = getattr(m, "TritonAttentionBackend", None)
    impl_cls = getattr(m, "TritonAttentionImpl", None)
    if backend_cls is None or impl_cls is None:
        return
    _TRITON_HOOKED = True
    try:
        ua_params = set(inspect.signature(m.unified_attention).parameters.keys())
    except Exception:
        ua_params = None

    # 1a. Hook get_kv_cache_shape (1Cat-vLLM / vLLM <=0.11 5D layout)
    orig_shape = getattr(backend_cls, "get_kv_cache_shape", None)
    if orig_shape is not None:
        @staticmethod
        def _p12_get_kv_cache_shape(
            num_blocks: int,
            block_size: int,
            num_kv_heads: int,
            head_size: int,
            cache_dtype_str: str = "auto",
        ) -> tuple[int, ...]:
            if (
                head_size in SUPPORTED_HEAD_DIMS
                and cache_dtype_str in ("auto", "half", "float16", "bfloat16")
            ):
                if block_size % 16 != 0:
                    raise ValueError("Block size must be a multiple of 16.")
                return (num_blocks, 2, block_size, num_kv_heads, packed_elems(head_size))
            return orig_shape(num_blocks, block_size, num_kv_heads, head_size, cache_dtype_str)

        backend_cls.get_kv_cache_shape = _p12_get_kv_cache_shape

    # 1b. Hook customize_spec (upstream vLLM main 4D packed layout via state_content_bytes)
    orig_customize = getattr(backend_cls, "customize_spec", None)
    if orig_customize is not None:
        from dataclasses import replace as _dc_replace

        @classmethod
        def _p12_customize_spec(cls, spec):
            spec = orig_customize(spec)
            if (
                _enabled()
                and getattr(spec, "state_content_bytes", None) is None
                and getattr(spec, "head_size", None) in SUPPORTED_HEAD_DIMS
                and getattr(spec, "head_size_v", getattr(spec, "head_size", None)) == getattr(spec, "head_size", None)
                and getattr(spec, "dtype", None) in (torch.float16, torch.bfloat16)
                and not getattr(getattr(spec, "kv_quant_mode", None), "is_nvfp4", False)
                and not getattr(getattr(spec, "kv_quant_mode", None), "is_per_token_head", False)
                and not getattr(getattr(spec, "kv_quant_mode", None), "is_fp8", False)
            ):
                return _dc_replace(spec, state_content_bytes=2 * packed_bytes(spec.head_size))
            return spec

        backend_cls.customize_spec = _p12_customize_spec

    # 2. Hook do_kv_cache_update
    def _make_update(orig):
        def do_kv_cache_update(self, layer, key, value, kv_cache, slot_mapping):
            split_kv = (
                _split_p12_kv_cache(kv_cache, self.head_size)
                if (
                    self.head_size in SUPPORTED_HEAD_DIMS
                    and self.attn_type not in (m.AttentionType.ENCODER_ONLY, m.AttentionType.ENCODER)
                )
                else None
            )
            if split_kv is not None:
                key_cache, value_cache = split_kv
                num_blocks = key_cache.shape[0]
                block_size = key_cache.shape[1]
                num_kv_heads = key_cache.shape[2]
                k_pool, k_blk_cur, k_drop, v_pool, v_blk_cur, v_drop, _, esc_per_block = _ensure_layer_rings(
                    self, kv_cache.device, num_blocks, num_kv_heads,
                    cache_key=_kv_cache_pool_key(key_cache, value_cache),
                    block_size=block_size,
                )
                stream = ctypes.c_void_p(torch.cuda.current_stream(kv_cache.device).cuda_stream)
                elem_b = key_cache.element_size()
                src_is_bf16 = 1 if key.dtype == torch.bfloat16 else 0
                num_tokens = slot_mapping.shape[0]
                sm_i64 = slot_mapping if slot_mapping.dtype == torch.int64 else slot_mapping.to(torch.int64)
                _check_cuda(lib.p12_kv_pack_inline(
                    key.data_ptr(), key.stride(0), key.stride(1),
                    sm_i64.data_ptr(),
                    key_cache.data_ptr(),
                    key_cache.stride(0) * elem_b, key_cache.stride(1) * elem_b, key_cache.stride(2) * elem_b,
                    k_pool.data_ptr(), k_blk_cur.data_ptr(), k_drop.data_ptr(), esc_per_block,
                    num_tokens, block_size, num_kv_heads, self.head_size, src_is_bf16, stream,
                ), "p12_kv_pack_inline(K)")
                _check_cuda(lib.p12_kv_pack_inline(
                    value.data_ptr(), value.stride(0), value.stride(1),
                    sm_i64.data_ptr(),
                    value_cache.data_ptr(),
                    value_cache.stride(0) * elem_b, value_cache.stride(1) * elem_b, value_cache.stride(2) * elem_b,
                    v_pool.data_ptr(), v_blk_cur.data_ptr(), v_drop.data_ptr(), esc_per_block,
                    num_tokens, block_size, num_kv_heads, self.head_size, src_is_bf16, stream,
                ), "p12_kv_pack_inline(V)")
                _check_ring_overflow(self, k_drop, v_drop, esc_per_block, int(num_tokens))
                return
            return orig(self, layer, key, value, kv_cache, slot_mapping)

        return do_kv_cache_update

    # 3. Hook forward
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
            global _LOGGED
            split_kv = (
                _split_p12_kv_cache(kv_cache, self.head_size)
                if (
                    attn_metadata is not None
                    and self.head_size in SUPPORTED_HEAD_DIMS
                    and self.attn_type not in (m.AttentionType.ENCODER_ONLY, m.AttentionType.ENCODER)
                )
                else None
            )
            if split_kv is None:
                return orig(self, layer, query, key, value, kv_cache, attn_metadata, output, output_scale, output_block_scale)

            if not _LOGGED:
                _LOGGED = True
                print(
                    f"[yuzuri-1cat] p12-kv active: D={self.head_size} packed_bytes={packed_bytes(self.head_size)} "
                    f"({100.0 * (1.0 - packed_bytes(self.head_size) / (2.0 * self.head_size)):.1f}% KV VRAM saved)",
                    flush=True,
                )

            num_actual_tokens = attn_metadata.num_actual_tokens
            key_cache, value_cache = split_kv
            num_blocks = key_cache.shape[0]
            block_size = key_cache.shape[1]
            num_kv_heads = key_cache.shape[2]
            k_ring, _, _, v_ring, _, _, ring_cap, _ = _ensure_layer_rings(
                self, kv_cache.device, num_blocks, num_kv_heads,
                cache_key=_kv_cache_pool_key(key_cache, value_cache),
                block_size=block_size,
            )
            elem_b = key_cache.element_size()
            stream = ctypes.c_void_p(torch.cuda.current_stream(kv_cache.device).cuda_stream)

            cu_seqlens_q = attn_metadata.query_start_loc
            seqused_k = attn_metadata.seq_lens
            max_seqlen_q = attn_metadata.max_query_len
            max_seqlen_k = attn_metadata.max_seq_len
            block_table = attn_metadata.block_table
            num_seqs = int(seqused_k.shape[0])
            sw = int(self.sliding_window[0]) if self.sliding_window[0] is not None and self.sliding_window[0] > 0 else 0
            softcap = float(self.logits_soft_cap) if self.logits_soft_cap is not None else 0.0

            # Fast decode path: register/smem cooperative FlashDecoding directly on inline p12-KV
            if (
                max_seqlen_q <= 16
                and num_seqs > 0
                and num_actual_tokens == num_seqs * max_seqlen_q
                and self.alibi_slopes is None
                and self.sinks is None
                and output_scale is None
                and attn_metadata.mm_prefix_range_tensor is None
            ):
                q_in = query[:num_actual_tokens]
                o_out = output[:num_actual_tokens]
                num_q_heads = q_in.shape[1]
                splits = _choose_splits(num_seqs, num_q_heads, num_kv_heads, self.head_size, max_seqlen_q, sw, int(max_seqlen_k))
                po, pm, ps = _get_decode_scratch(kv_cache.device, num_actual_tokens, num_q_heads, splits, self.head_size)
                io_bf16 = 1 if q_in.dtype == torch.bfloat16 else 0
                _check_cuda(lib.p12_kv_decode_coop_inline_launch(
                    q_in.data_ptr(), q_in.stride(0), q_in.stride(1),
                    key_cache.data_ptr(), key_cache.stride(0) * elem_b, key_cache.stride(1) * elem_b, key_cache.stride(2) * elem_b, k_ring.data_ptr(),
                    value_cache.data_ptr(), value_cache.stride(0) * elem_b, value_cache.stride(1) * elem_b, value_cache.stride(2) * elem_b, v_ring.data_ptr(), ring_cap,
                    block_table.data_ptr(), seqused_k.data_ptr(),
                    po.data_ptr(), pm.data_ptr(), ps.data_ptr(),
                    o_out.data_ptr(), o_out.stride(0), o_out.stride(1),
                    num_seqs, max_seqlen_q, num_q_heads, num_kv_heads, self.head_size,
                    block_size, block_table.stride(0), splits, sw,
                    float(self.scale), softcap, io_bf16, stream,
                ), "p12_kv_decode_coop_inline_launch")
                return output

            # Prefill / extend / mixed path: gather-unpack active blocks -> unified_attention
            max_blks = max(1, (int(max_seqlen_k) + block_size - 1) // block_size)
            bt_slice = block_table[:num_seqs, :max_blks]
            if sw > 0 and num_seqs == 1 and int(max_seqlen_k) > sw + int(max_seqlen_q) + block_size:
                start_tok = max(0, int(max_seqlen_k) - sw - int(max_seqlen_q) - block_size)
                start_blk = start_tok // block_size
                active_slice = bt_slice[:, start_blk:].clamp_min(0)
                uniq_blks, inv_active = torch.unique(active_slice, return_inverse=True)
                inv_bt = torch.zeros_like(bt_slice, dtype=torch.int32)
                inv_bt[:, start_blk:] = inv_active.to(torch.int32)
            else:
                uniq_blks, inv_bt = torch.unique(bt_slice.clamp_min(0), return_inverse=True)
            uniq_i32 = uniq_blks.to(torch.int32).contiguous()
            n_u = int(uniq_i32.numel())
            k_tmp, v_tmp = _get_prefill_scratch(kv_cache.device, n_u, block_size, num_kv_heads, self.head_size, query.dtype)
            dst_is_bf16 = 1 if query.dtype == torch.bfloat16 else 0
            _check_cuda(lib.p12_kv_unpack_blocks_inline(
                key_cache.data_ptr(), key_cache.stride(0) * elem_b, key_cache.stride(1) * elem_b, key_cache.stride(2) * elem_b,
                k_ring.data_ptr(), ring_cap, uniq_i32.data_ptr(), k_tmp.data_ptr(),
                n_u, block_size, num_kv_heads, self.head_size, dst_is_bf16, stream,
            ), "p12_kv_unpack_blocks_inline(K)")
            _check_cuda(lib.p12_kv_unpack_blocks_inline(
                value_cache.data_ptr(), value_cache.stride(0) * elem_b, value_cache.stride(1) * elem_b, value_cache.stride(2) * elem_b,
                v_ring.data_ptr(), ring_cap, uniq_i32.data_ptr(), v_tmp.data_ptr(),
                n_u, block_size, num_kv_heads, self.head_size, dst_is_bf16, stream,
            ), "p12_kv_unpack_blocks_inline(V)")
            remapped_bt = inv_bt.to(torch.int32).contiguous()
            descale_shape = (cu_seqlens_q.shape[0] - 1, num_kv_heads)
            ua_kwargs = dict(
                q=query[:num_actual_tokens],
                k=k_tmp,
                v=v_tmp,
                out=output[:num_actual_tokens],
                cu_seqlens_q=cu_seqlens_q,
                max_seqlen_q=max_seqlen_q,
                seqused_k=seqused_k,
                max_seqlen_k=max_seqlen_k,
                softmax_scale=self.scale,
                causal=True,
                alibi_slopes=self.alibi_slopes,
                use_alibi_sqrt=getattr(self, "use_alibi_sqrt", False),
                window_size=self.sliding_window,
                block_table=remapped_bt,
                softcap=self.logits_soft_cap,
                q_descale=None,
                k_descale=layer._k_scale.expand(descale_shape),
                v_descale=layer._v_scale.expand(descale_shape),
                seq_threshold_3D=getattr(attn_metadata, "seq_threshold_3D", None),
                num_par_softmax_segments=getattr(attn_metadata, "num_par_softmax_segments", None),
                softmax_segm_output=getattr(attn_metadata, "softmax_segm_output", None),
                softmax_segm_max=getattr(attn_metadata, "softmax_segm_max", None),
                softmax_segm_expsum=getattr(attn_metadata, "softmax_segm_expsum", None),
                sinks=getattr(self, "sinks", None),
                output_scale=output_scale,
                mm_prefix_range=getattr(attn_metadata, "mm_prefix_range_tensor", None),
                kv_quant_mode=getattr(self, "_kv_quant_mode", None),
                k_scale_cache=None,
                v_scale_cache=None,
                chunk_lookback=getattr(self, "chunk_lookback", None),
                use_td=getattr(self, "use_td", False),
            )
            if ua_params is not None:
                ua_kwargs = {k: v for k, v in ua_kwargs.items() if k in ua_params}
            m.unified_attention(**ua_kwargs)
            return output

        return forward

    _seam.wrap(impl_cls, "do_kv_cache_update", ["self", "layer", "key", "value", "kv_cache", "slot_mapping"], _make_update)
    _seam.wrap(impl_cls, "forward", ["self", "layer", "query", "key", "value", "kv_cache", "attn_metadata", "output", "..."], _make_forward)


_finder.after_import("vllm.v1.kv_cache_interface", _hook_kv_spec, hook_name=HOOK)
_finder.after_import("vllm.v1.attention.backends.triton_attn", _hook_triton_attn, hook_name=HOOK)
