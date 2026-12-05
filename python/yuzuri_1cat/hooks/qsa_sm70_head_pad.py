"""SM70 QSA 4-head -> 6-head zero-padding bridge to unlock Flash-V100 grouped page4 XQA.

1Cat-vLLM SM70 Flash-V100 grouped page4 XQA kernel (_qsa_sparse_paged_attention_sm70_xqa_page4)
is specialized for (6, 256) Q heads against (1, 256) KV head (24-head models at TP=4).
Models with 16 Q heads at TP=4 (e.g. Qwen4-35B-A3B, (4, 256) against (1, 256)) otherwise
fall back to the scalar Triton split-K decode kernel during prefill (~9x slower).

Because each query head attends independently to the shared single KV head, zero-padding the
2 extra Q heads (M, 4, 256) -> (M, 6, 256) and slicing out[:, :4, :] is mathematically
identical (<=1 ULP FP16) while unlocking ~8.5-9.4x faster SM70 Tensor-Core QSA prefill.
"""
from __future__ import annotations

import inspect
import os
try:
    import torch
except ImportError:
    torch = None  # type: ignore[assignment]

from yuzuri_1cat import _features, _finder

HOOK = "qsa_sm70_head_pad"
_features.register(
    HOOK,
    optional=_features.OPT,
    group="sm70_qsa",
    what="Pad QSA (4,256)->(6,256) Q heads on SM70 prefill to unlock Flash-V100 grouped page4 XQA (~9x faster)",
)

_SCRATCH: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}


def _enabled() -> bool:
    return os.environ.get("YUZURI_1CAT_QSA_HEAD_PAD", "1") != "0"


def _hook_qsa_ops(m) -> None:
    if not _enabled():
        return
    orig = getattr(m, "qsa_sparse_paged_attention", None)
    xqa_fn = getattr(m, "_qsa_sparse_paged_attention_sm70_xqa_page4", None)
    shape_ok = getattr(m, "_qsa_xqa_page4_shape_supported", None)
    gate_fn = getattr(m, "_qsa_output_gate", None)
    if orig is None or xqa_fn is None or shape_ok is None or getattr(orig, "_yuzuri_head_pad_wrapped", False):
        return
    try:
        if "allow_pad_heads" in inspect.signature(shape_ok).parameters:
            _features.note(
                HOOK,
                "tree",
                "1Cat-vLLM natively supports padded QSA heads and SM70 H_q%4 GPU KV kernels",
            )
            return
    except (TypeError, ValueError):
        pass

    min_rows = int(os.environ.get("YUZURI_1CAT_QSA_HEAD_PAD_MIN_ROWS", "16"))

    def qsa_sparse_paged_attention(
        q,
        k_cache,
        v_cache,
        logical_indices,
        block_table,
        token_to_req,
        out=None,
        output_gate=None,
        query_positions=None,
        sequence_lengths=None,
        kv_cache_dtype="auto",
        k_scale=1.0,
        v_scale=1.0,
        lse=None,
        **kwargs,
    ):
        if (
            lse is None
            and q.is_cuda
            and q.dtype == torch.float16
            and q.ndim == 3
            and q.shape[0] >= min_rows
            and q.shape[1] < 6
            and q.shape[2] == 256
            and k_cache.ndim == 4
            and k_cache.shape[2:] == (1, 256)
            and k_cache.dtype in (torch.float16, torch.uint8)
            and query_positions is not None
            and sequence_lengths is not None
            and logical_indices.shape == (q.shape[0], 2051)
        ):
            cc = torch.cuda.get_device_capability(q.device)
            if cc == (7, 0):
                M = q.shape[0]
                H_orig = q.shape[1]
                dev_idx = q.device.index or 0
                prev = _SCRATCH.get(dev_idx)
                if prev is None or prev[0].shape[0] < M:
                    q6_full = torch.zeros((M, 6, 256), dtype=torch.float16, device=q.device)
                    o6_full = torch.empty((M, 6, 256), dtype=torch.float16, device=q.device)
                    _SCRATCH[dev_idx] = (q6_full, o6_full)
                else:
                    q6_full, o6_full = prev
                q6 = q6_full[:M]
                o6 = o6_full[:M]
                q6[:, :H_orig, :].copy_(q)
                q6[:, H_orig:, :].zero_()
                if shape_ok(
                    q6, k_cache, v_cache, logical_indices, block_table,
                    token_to_req, query_positions, sequence_lengths,
                ):
                    kv_e4m3 = kv_cache_dtype in ("fp8", "fp8_e4m3")
                    res = xqa_fn(
                        q6,
                        k_cache,
                        v_cache,
                        logical_indices,
                        block_table,
                        token_to_req,
                        query_positions,
                        sequence_lengths,
                        o6,
                        "fp8_e4m3" if kv_e4m3 else "auto",
                        k_scale,
                        v_scale,
                    )
                    if res is not None:
                        if out is None:
                            out = o6[:, :H_orig, :].contiguous()
                        else:
                            out.copy_(o6[:, :H_orig, :])
                        if output_gate is not None and gate_fn is not None:
                            gate_fn(out, output_gate.view_as(q))
                        return out

        return orig(
            q,
            k_cache,
            v_cache,
            logical_indices,
            block_table,
            token_to_req,
            out=out,
            output_gate=output_gate,
            query_positions=query_positions,
            sequence_lengths=sequence_lengths,
            kv_cache_dtype=kv_cache_dtype,
            k_scale=k_scale,
            v_scale=v_scale,
            lse=lse,
            **kwargs,
        )

    qsa_sparse_paged_attention._yuzuri_head_pad_wrapped = True
    m.qsa_sparse_paged_attention = qsa_sparse_paged_attention


_finder.after_import("vllm.models.qwen4_exp.nvidia.ops.qsa", _hook_qsa_ops, hook_name=HOOK)
