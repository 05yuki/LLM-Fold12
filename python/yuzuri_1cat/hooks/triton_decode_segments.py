"""Scale TRITON_ATTN 3D decode split-K segments for low-KV-head models on multi-SM GPUs.

1Cat-vLLM hardcodes ``NUM_PAR_SOFTMAX_SEGMENTS = 16`` in
``TritonAttentionMetadataBuilder``. For models with very few KV heads per GPU
(e.g., Gemma 4 31B global layers: 4 KV heads / TP=4 -> 1 KV head/GPU), batch=1
3D decode launches only ``(1, 1, 16) = 16`` CTAs, leaving 64 of 80 SMs idle on
a V100 and collapsing 85K-context decode to ~8 tok/s.

Scaling ``num_par_softmax_segments`` to a power of 2 such that
``num_heads_kv * num_par_softmax_segments >= 64`` (default target 64, cap 128;
override via ``YUZURI_1CAT_TRITON_DECODE_SEGS``) lights up all SMs for ~1-2 MiB
of scratch VRAM with identical numerical output.
"""
import os

from yuzuri_1cat import _features, _finder, _seam

HOOK = "triton_decode_segments"
_features.register(
    HOOK,
    optional=_features.OPT,
    group="sm70_attn",
    what="scale TRITON_ATTN 3D decode split-K segments when num_heads_kv per GPU is small",
)

_LOGGED: set[tuple[int, int, int, int]] = set()


def _next_pow2(n: int) -> int:
    p = 1
    while p < n:
        p <<= 1
    return p


def choose_decode_segments(
    num_heads_kv: int,
    base_segments: int,
    override: str = "",
    target_grid: int = 64,
    max_segments: int = 128,
) -> int:
    """Choose a power-of-2 num_par_softmax_segments for 3D Triton decode."""
    raw = override.strip().lower()
    if raw == "0" or raw == "off":
        return base_segments
    if raw and raw != "auto":
        try:
            val = int(raw)
        except ValueError:
            return base_segments
        if val <= 0:
            return base_segments
        return max(base_segments, _next_pow2(val))

    if num_heads_kv <= 0 or base_segments <= 0:
        return base_segments
    needed = (target_grid + num_heads_kv - 1) // num_heads_kv
    segs = max(base_segments, _next_pow2(needed))
    return min(segs, max_segments)


def _hook_triton_attn(m) -> None:
    cls = getattr(m, "TritonAttentionMetadataBuilder", None)
    if cls is None:
        raise _seam.SeamError("yuzuri-1cat: triton_attn has no TritonAttentionMetadataBuilder")

    override = os.environ.get("YUZURI_1CAT_TRITON_DECODE_SEGS", "auto")
    if override.strip().lower() in ("0", "off"):
        _seam.check(cls, "__init__", ["self", "kv_cache_spec", "layer_names", "vllm_config", "device"])
        return

    import torch

    def _make_init(orig):
        def __init__(self, kv_cache_spec, layer_names, vllm_config, device):
            orig(self, kv_cache_spec, layer_names, vllm_config, device)
            base_segs = getattr(self, "num_par_softmax_segments", 0)
            n_kv = getattr(kv_cache_spec, "num_kv_heads", 0) or getattr(self, "num_heads_kv", 0)
            if base_segs <= 0 or n_kv <= 0:
                return
            env_ov = os.environ.get("YUZURI_1CAT_TRITON_DECODE_SEGS", "auto")
            new_segs = choose_decode_segments(n_kv, base_segs, override=env_ov)
            if new_segs == base_segs:
                return
            out_buf = getattr(self, "softmax_segm_output", None)
            if out_buf is None:
                return
            spec_hd = getattr(kv_cache_spec, "head_size", 0) or 0
            headdim_padded = max(out_buf.shape[-1], _next_pow2(spec_hd) if spec_hd > 0 else 0)
            seq_thr = self.seq_threshold_3D
            n_q = self.num_heads_q
            self.num_par_softmax_segments = new_segs
            self.softmax_segm_output = torch.empty(
                (seq_thr, n_q, new_segs, headdim_padded),
                dtype=out_buf.dtype,
                device=out_buf.device,
            )
            self.softmax_segm_max = torch.empty(
                (seq_thr, n_q, new_segs),
                dtype=self.softmax_segm_max.dtype,
                device=self.softmax_segm_max.device,
            )
            self.softmax_segm_expsum = torch.empty(
                (seq_thr, n_q, new_segs),
                dtype=self.softmax_segm_expsum.dtype,
                device=self.softmax_segm_expsum.device,
            )
            key = (n_kv, base_segs, new_segs, headdim_padded)
            if key not in _LOGGED:
                _LOGGED.add(key)
                mib = (
                    self.softmax_segm_output.numel() * self.softmax_segm_output.element_size()
                ) / (1 << 20)
                print(
                    f"[yuzuri-1cat] triton_decode_segments: num_heads_kv={n_kv} -> "
                    f"num_par_softmax_segments {base_segs} -> {new_segs} "
                    f"(headdim={headdim_padded}, scratch={mib:.2f} MiB)",
                    flush=True,
                )

        return __init__

    _seam.wrap(
        cls,
        "__init__",
        ["self", "kv_cache_spec", "layer_names", "vllm_config", "device"],
        _make_init,
    )


_finder.after_import("vllm.v1.attention.backends.triton_attn", _hook_triton_attn, hook_name=HOOK)
