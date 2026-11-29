"""Blocked FP16 cuBLAS GEMM prefill attention for SM70 under TRITON_ATTN.

On V100 (SM70), Triton's unified_attention runs prefill at ~1.6 TFLOP/s (no TC tl.dot),
while blocked cuBLAS FP16 GEMMs run at ~20 TFLOP/s.

Opt-in via YUZURI_1CAT_GEMM_ATTN=1 (or legacy G31_GEMM_ATTN=1).
"""
import os

from yuzuri_1cat import _features, _finder, _seam

HOOK = "triton_gemm_prefill"
_features.register(
    HOOK,
    optional=_features.OPT,
    group="sm70_attn",
    what="blocked FP16 GEMM prefill attention under TRITON_ATTN on SM70",
)


def _enabled() -> bool:
    return (
        os.environ.get("YUZURI_1CAT_GEMM_ATTN", "0") == "1"
        or os.environ.get("G31_GEMM_ATTN", "0") == "1"
    )


def gemm_attention(
    q,
    k,
    v,
    out,
    seq_len,
    scale,
    window,
    block_table,
    softcap=0.0,
    kb=1024,
    k_scale_cache=None,
    v_scale_cache=None,
    k_descale=None,
    v_descale=None,
):
    import torch

    M, Hq, D = q.shape
    BS, G = k.shape[1], k.shape[2]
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
    per_tok_head = k_scale_cache is not None and v_scale_cache is not None
    ks_t = k_descale.float().reshape(-1, 1, 1) if k_descale is not None else None
    vs_t = v_descale.float().reshape(-1, 1, 1) if v_descale is not None else None
    for s in range(lo, seq_len, kb):
        e = min(seq_len, s + kb)
        blocks = block_table[s // BS : (e + BS - 1) // BS].long()
        kb_raw = k[blocks].view(-1, G, D)[: e - s]
        vb_raw = v[blocks].view(-1, G, D)[: e - s]
        if per_tok_head:
            if kb_raw.dtype == torch.uint8:
                kb_raw = kb_raw.view(torch.int8)
            if vb_raw.dtype == torch.uint8:
                vb_raw = vb_raw.view(torch.int8)
            ks = k_scale_cache[blocks].view(-1, G)[: e - s].float()
            vs = v_scale_cache[blocks].view(-1, G)[: e - s].float()
            K = (kb_raw.float() * ks[:, :, None]).to(comp_dtype).transpose(0, 1)
            V = (vb_raw.float() * vs[:, :, None]).to(comp_dtype).transpose(0, 1)
        else:
            K = kb_raw.to(comp_dtype).transpose(0, 1)
            V = vb_raw.to(comp_dtype).transpose(0, 1)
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


def _hook(m) -> None:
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
    if not _enabled():
        _seam.check(m, "unified_attention", params)
        return

    import torch

    min_q = int(os.environ.get("YUZURI_1CAT_GEMM_ATTN_MIN", os.environ.get("G31_GEMM_ATTN_MIN", "65")))
    kb = int(os.environ.get("YUZURI_1CAT_GEMM_ATTN_KB", os.environ.get("G31_GEMM_ATTN_KB", "1024")))
    none_mode = m.KVQuantMode.NONE
    fp8_pt = getattr(m.KVQuantMode, "FP8_PER_TENSOR", None)
    int8_pth = getattr(m.KVQuantMode, "INT8_PER_TOKEN_HEAD", None)
    supported_modes = {none_mode} | {x for x in (fp8_pt, int8_pth) if x is not None}

    def _make(orig):
        def unified_attention(*a, **kw):
            q = kw.get("q")
            qmode = kw.get("kv_quant_mode", none_mode)
            if (
                q is None
                or a
                or q.shape[0] < min_q
                or len(kw["seqused_k"]) != 1
                or qmode not in supported_modes
                or any(
                    kw.get(x) is not None
                    for x in ("alibi_slopes", "sinks", "qq_bias", "mm_prefix_range", "output_scale")
                )
                or kw.get("chunk_lookback", -1) > -1
                or torch.cuda.is_current_stream_capturing()
            ):
                return orig(*a, **kw)
            k_sc = kw.get("k_scale_cache") if qmode == int8_pth else None
            v_sc = kw.get("v_scale_cache") if qmode == int8_pth else None
            if qmode == int8_pth and (k_sc is None or v_sc is None):
                return orig(*a, **kw)
            k_des = kw.get("k_descale") if qmode == fp8_pt else None
            v_des = kw.get("v_descale") if qmode == fp8_pt else None
            w = kw["window_size"][0]
            gemm_attention(
                q,
                kw["k"],
                kw["v"],
                kw["out"],
                int(kw["seqused_k"][0]),
                kw["softmax_scale"],
                1 + w if w >= 0 else 0,
                kw["block_table"][0],
                kw.get("softcap") or 0.0,
                kb=kb,
                k_scale_cache=k_sc,
                v_scale_cache=v_sc,
                k_descale=k_des,
                v_descale=v_des,
            )

        return unified_attention

    _seam.wrap(m, "unified_attention", params, _make)


_finder.after_import("vllm.v1.attention.ops.triton_unified_attention", _hook, hook_name=HOOK)
