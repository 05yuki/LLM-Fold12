"""Native SM70 (Volta) FlashDecoding kernel for fp8_e5m2 KV cache under TRITON_ATTN.

Replaces Triton's software FP8->FP32 decode loop (which spills 64 KB tiles to local
memory on V100) with a 2-stage CUDA C++ FlashDecoding kernel using __byte_perm for
bit-exact fp8_e5m2 -> fp16 unpacking, 128-bit/64-bit coalesced HBM2 loads, and
window-clamped 80-SM splitting.

Enabled by default on SM70 when libsm70_fp8_decode.so is available (disable via
YUZURI_1CAT_SM70_FP8_DECODE=0).
"""
import ctypes
import os

from yuzuri_1cat import _features, _finder, _seam

HOOK = "sm70_fp8_decode"
_features.register(
    HOOK,
    optional=_features.OPT,
    group="sm70_attn",
    what="native SM70 CUDA FlashDecoding kernel for fp8_e5m2 KV cache (bit-exact __byte_perm unpack)",
)

_LIB = None
_SCRATCH: dict[tuple, tuple] = {}
_LOGGED: set[tuple] = set()
_LOGGED_SKIP = False


def _enabled() -> bool:
    return os.environ.get("YUZURI_1CAT_SM70_FP8_DECODE", "1") != "0"


def _find_lib_path() -> str | None:
    env_p = os.environ.get("YUZURI_1CAT_SM70_FP8_DECODE_LIB", "").strip()
    if env_p and os.path.exists(env_p):
        return env_p
    here = os.path.dirname(os.path.abspath(__file__))
    root = os.path.abspath(os.path.join(here, "..", "..", ".."))
    cand = os.path.join(root, "csrc", "libsm70_fp8_decode.so")
    if os.path.exists(cand):
        return cand
    return None


def _get_lib():
    global _LIB
    if _LIB is not None:
        return _LIB
    path = _find_lib_path()
    if path is None:
        return None
    lib = ctypes.CDLL(path)
    lib.sm70_fp8_decode_launch.argtypes = [
        ctypes.c_void_p,  # q
        ctypes.c_void_p,  # k_cache
        ctypes.c_void_p,  # v_cache
        ctypes.c_void_p,  # block_table
        ctypes.c_void_p,  # seq_lens
        ctypes.c_void_p,  # q_scale
        ctypes.c_void_p,  # k_scale
        ctypes.c_void_p,  # v_scale
        ctypes.c_void_p,  # part_out
        ctypes.c_void_p,  # part_max
        ctypes.c_void_p,  # part_sum
        ctypes.c_void_p,  # out
        ctypes.c_int64,   # q_s0
        ctypes.c_int64,   # q_s1
        ctypes.c_int64,   # k_s0
        ctypes.c_int64,   # k_s1
        ctypes.c_int64,   # k_s2
        ctypes.c_int64,   # v_s0
        ctypes.c_int64,   # v_s1
        ctypes.c_int64,   # v_s2
        ctypes.c_int64,   # o_s0
        ctypes.c_int64,   # o_s1
        ctypes.c_int64,   # bt_stride
        ctypes.c_int,     # num_seqs
        ctypes.c_int,     # block_size
        ctypes.c_int,     # num_q_heads
        ctypes.c_int,     # num_kv_heads
        ctypes.c_int,     # head_dim
        ctypes.c_int,     # num_splits
        ctypes.c_int,     # sliding_window
        ctypes.c_int,     # q_is_fp8
        ctypes.c_int,     # kv_is_fp16
        ctypes.c_int,     # q_len
        ctypes.c_float,   # scale
        ctypes.c_float,   # softcap
        ctypes.c_void_p,  # stream
    ]
    lib.sm70_fp8_decode_launch.restype = None
    _LIB = lib
    return lib


_CACHED_NUM_SMS: int | None = None


def _get_num_sms() -> int:
    global _CACHED_NUM_SMS
    if _CACHED_NUM_SMS is not None:
        return _CACHED_NUM_SMS
    try:
        import torch

        if torch.cuda.is_available():
            _CACHED_NUM_SMS = int(torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count)
            return _CACHED_NUM_SMS
    except Exception:
        pass
    return 80


def choose_splits(num_seqs: int, num_kv_heads: int, sliding_window: int, num_sms: int | None = None) -> int:
    """Choose SM-saturating split count <= 128 for Stage 1."""
    sms = _get_num_sms() if num_sms is None else num_sms
    if sliding_window > 0:
        # For SWA (e.g. window=1024), cap splits so each split has >= 32 tokens.
        max_useful = max(1, sliding_window // 32)
        target = max(1, (sms + num_seqs * num_kv_heads - 1) // (num_seqs * num_kv_heads))
        return min(max_useful, min(128, max(8, target)))
    target = max(1, (sms + num_seqs * num_kv_heads - 1) // (num_seqs * num_kv_heads))
    return min(128, max(16, target))


def _get_scratch(device, num_seqs: int, num_q_heads: int, num_splits: int, head_dim: int):
    import torch

    key = (device, num_seqs, num_q_heads, num_splits, head_dim)
    bufs = _SCRATCH.get(key)
    if bufs is None:
        part_out = torch.empty((num_seqs, num_q_heads, num_splits, head_dim), dtype=torch.float32, device=device)
        part_max = torch.empty((num_seqs, num_q_heads, num_splits), dtype=torch.float32, device=device)
        part_sum = torch.empty((num_seqs, num_q_heads, num_splits), dtype=torch.float32, device=device)
        bufs = (part_out, part_max, part_sum)
        _SCRATCH[key] = bufs
    return bufs


def _hook_unified_attn(m) -> None:
    params = [
        "q",
        "k",
        "v",
        "out",
        "cu_seqlens_q",
        "max_seqlen_q",
        "seqused_k",
        "max_seqlen_k",
        "softmax_scale",
        "causal",
        "window_size",
        "block_table",
        "...",
    ]
    if not _enabled() or _get_lib() is None:
        _seam.check(m, "unified_attention", params)
        return

    import torch

    none_mode = getattr(m.KVQuantMode, "NONE", None)
    fp8_pt = getattr(m.KVQuantMode, "FP8_PER_TENSOR", None)

    def _make(orig):
        def unified_attention(*a, **kw):
            global _LOGGED_SKIP
            if a:
                return orig(*a, **kw)
            max_sq = int(kw.get("max_seqlen_q", 0))
            if max_sq < 1 or max_sq > 8:
                return orig(*a, **kw)
            if max_sq > 1 and not kw.get("causal", True):
                return orig(*a, **kw)

            q = kw.get("q")
            k = kw.get("k")
            v = kw.get("v")
            out = kw.get("out")
            qmode = kw.get("kv_quant_mode", none_mode)
            is_fp8_kv = (
                k is not None
                and v is not None
                and k.dtype == torch.float8_e5m2
                and v.dtype == torch.float8_e5m2
                and (fp8_pt is None or qmode == fp8_pt)
            )
            is_fp16_kv = (
                k is not None
                and v is not None
                and k.dtype == torch.float16
                and v.dtype == torch.float16
                and (none_mode is None or qmode == none_mode)
            )
            if (
                q is not None
                and out is not None
                and (is_fp8_kv or is_fp16_kv)
                and q.is_cuda
                and q.dtype in (torch.float16, torch.float8_e5m2)
                and out.dtype == torch.float16
                and kw.get("alibi_slopes") is None
                and kw.get("sinks") is None
                and kw.get("qq_bias") is None
                and kw.get("mm_prefix_range") is None
                and kw.get("output_scale") is None
                and kw.get("chunk_lookback", -1) <= -1
            ):
                seqused_k = kw["seqused_k"]
                block_table = kw["block_table"]
                num_seqs = int(seqused_k.shape[0])
                head_dim = int(q.shape[2])
                num_q_heads = int(q.shape[1])
                num_kv_heads = int(k.shape[2])
                gqa_ratio = num_q_heads // num_kv_heads
                total_q = num_seqs * max_sq
                uniform_q = (max_sq == 1) or (num_seqs == 1 and int(q.shape[0]) == max_sq)
                if (
                    uniform_q
                    and int(q.shape[0]) == total_q
                    and head_dim in (128, 256, 512)
                    and num_q_heads == num_kv_heads * gqa_ratio
                    and 1 <= gqa_ratio <= 32
                    and q.stride(2) == 1
                    and out.stride(2) == 1
                    and k.stride(3) == 1
                    and v.stride(3) == 1
                ):
                    lib = _get_lib()
                    if lib is not None:
                        ws = kw["window_size"]
                        window = (1 + ws[0]) if (ws is not None and ws[0] >= 0) else 0
                        softcap = float(kw.get("softcap") or 0.0)
                        num_splits = choose_splits(total_q, num_kv_heads, window)
                        part_out, part_max, part_sum = _get_scratch(
                            q.device, total_q, num_q_heads, num_splits, head_dim
                        )
                        qd = kw.get("q_descale")
                        kd = kw.get("k_descale")
                        vd = kw.get("v_descale")
                        q_is_fp8 = 1 if q.dtype == torch.float8_e5m2 else 0
                        kv_is_fp16 = 1 if is_fp16_kv else 0
                        qs_ptr = qd.data_ptr() if (q_is_fp8 and qd is not None) else 0
                        ks_ptr = kd.data_ptr() if (not kv_is_fp16 and kd is not None) else 0
                        vs_ptr = vd.data_ptr() if (not kv_is_fp16 and vd is not None) else 0
                        stream = torch.cuda.current_stream(q.device).cuda_stream
                        lib.sm70_fp8_decode_launch(
                            q.data_ptr(),
                            k.data_ptr(),
                            v.data_ptr(),
                            block_table.data_ptr(),
                            seqused_k.data_ptr(),
                            qs_ptr,
                            ks_ptr,
                            vs_ptr,
                            part_out.data_ptr(),
                            part_max.data_ptr(),
                            part_sum.data_ptr(),
                            out.data_ptr(),
                            q.stride(0),
                            q.stride(1),
                            k.stride(0),
                            k.stride(1),
                            k.stride(2),
                            v.stride(0),
                            v.stride(1),
                            v.stride(2),
                            out.stride(0),
                            out.stride(1),
                            block_table.stride(0),
                            num_seqs,
                            int(k.shape[1]),
                            num_q_heads,
                            num_kv_heads,
                            head_dim,
                            num_splits,
                            window,
                            q_is_fp8,
                            kv_is_fp16,
                            max_sq,
                            float(kw["softmax_scale"]),
                            softcap,
                            stream,
                        )
                        key = (head_dim, num_kv_heads, num_q_heads, num_splits, window, kv_is_fp16, max_sq)
                        if key not in _LOGGED:
                            _LOGGED.add(key)
                            kv_tag = "fp16" if kv_is_fp16 else "fp8_e5m2"
                            print(
                                f"[yuzuri-1cat] sm70_fp8_decode active "
                                f"(kv={kv_tag}, q_len={max_sq}, D={head_dim}, kv_h={num_kv_heads}, q_h={num_q_heads}, splits={num_splits}, sw={window})",
                                flush=True,
                            )
                        return
            if not _LOGGED_SKIP:
                _LOGGED_SKIP = True
                print(
                    f"[yuzuri-1cat] sm70_fp8_decode skipped: "
                    f"q={getattr(q, 'shape', None)}/{getattr(q, 'dtype', None)}, "
                    f"k={getattr(k, 'shape', None)}/{getattr(k, 'dtype', None)}, "
                    f"qmode={qmode}, sinks={kw.get('sinks') is not None}, "
                    f"out_scale={kw.get('output_scale') is not None}",
                    flush=True,
                )
            return orig(*a, **kw)

        return unified_attention

    _seam.wrap(m, "unified_attention", params, _make)


_finder.after_import("vllm.v1.attention.ops.triton_unified_attention", _hook_unified_attn, hook_name=HOOK)
