"""On-demand GPU staging for Vision Encoder (model.visual) in 1Cat-vLLM.

Ported from yuzuri kt_lend ON_DEMAND: keeps vision encoder weights in pinned CPU RAM
(0 GiB VRAM during text prefill, decode, and KV cache sizing), staging them to GPU
only during visual.forward() and releasing GPU copies immediately on exit.

Opt-in via YUZURI_1CAT_ON_DEMAND_VISION=1.
"""
from __future__ import annotations

import os
try:
    import torch
except ImportError:
    torch = None  # type: ignore[assignment]

from yuzuri_1cat import _features, _finder, _seam

HOOK = "on_demand_vision"
_features.register(
    HOOK,
    optional=_features.OPT,
    group="sm70_bf16",
    what="On-demand pinned-CPU staging for vision encoder (0 GiB VRAM when idle)",
)


def _enabled() -> bool:
    return os.environ.get("YUZURI_1CAT_ON_DEMAND_VISION", "0") == "1"


def _evict_visual_to_pinned_cpu(visual: torch.nn.Module) -> float:
    """Move all visual params & buffers to pinned CPU RAM (read-only shadow)."""
    cpu_p = getattr(visual, "_odv_cpu_params", None)
    cpu_b = getattr(visual, "_odv_cpu_buffers", None)
    freed = 0
    if cpu_p is None:
        cpu_p = {}
        cpu_b = {}
        for name, p in visual.named_parameters():
            if p.device.type == "cuda":
                freed += p.numel() * p.element_size()
                pinned = p.data.to("cpu", non_blocking=False).pin_memory()
                cpu_p[name] = pinned
                p.data = pinned
            elif p.device.type == "cpu":
                pinned = p.data if p.data.is_pinned() else p.data.pin_memory()
                cpu_p[name] = pinned
                p.data = pinned
        for name, b in visual.named_buffers():
            if b.device.type == "cuda":
                freed += b.numel() * b.element_size()
                pinned = b.data.to("cpu", non_blocking=False).pin_memory()
                cpu_b[name] = pinned
                b.data = pinned
            elif b.device.type == "cpu":
                pinned = b.data if b.data.is_pinned() else b.data.pin_memory()
                cpu_b[name] = pinned
                b.data = pinned
        visual._odv_cpu_params = cpu_p
        visual._odv_cpu_buffers = cpu_b
    else:
        for name, p in visual.named_parameters():
            if name in cpu_p and p.device.type == "cuda":
                freed += p.numel() * p.element_size()
                p.data = cpu_p[name]
        for name, b in visual.named_buffers():
            if name in cpu_b and b.device.type == "cuda":
                freed += b.numel() * b.element_size()
                b.data = cpu_b[name]
    if freed > 0 and torch.cuda.is_available():
        torch.cuda.empty_cache()
    return freed / (1 << 20)


def _stage_visual_to_gpu(visual: torch.nn.Module, device: torch.device) -> None:
    cpu_p = getattr(visual, "_odv_cpu_params", None)
    cpu_b = getattr(visual, "_odv_cpu_buffers", None)
    if cpu_p is None:
        return
    for name, p in visual.named_parameters():
        if name in cpu_p and p.device.type != "cuda":
            p.data = cpu_p[name].to(device, non_blocking=False)
    for name, b in visual.named_buffers():
        if name in cpu_b and b.device.type != "cuda":
            b.data = cpu_b[name].to(device, non_blocking=False)


def _wrap_visual_module(visual: torch.nn.Module) -> None:
    if visual is None or getattr(visual, "_yuzuri_odv_wrapped", False):
        return
    if type(visual).__name__ == "StageMissingLayer":
        return
    orig_fwd = visual.forward

    def _odv_forward(*args, **kwargs):
        dev = None
        for a in args:
            if isinstance(a, torch.Tensor) and a.is_cuda:
                dev = a.device
                break
        if dev is None:
            for v in kwargs.values():
                if isinstance(v, torch.Tensor) and v.is_cuda:
                    dev = v.device
                    break
        if dev is None:
            dev = torch.device("cuda", torch.cuda.current_device())
        _stage_visual_to_gpu(visual, dev)
        try:
            out = orig_fwd(*args, **kwargs)
            torch.cuda.synchronize(dev)
            return out
        finally:
            torch.cuda.synchronize(dev)
            _evict_visual_to_pinned_cpu(visual)

    visual.forward = _odv_forward
    visual._yuzuri_odv_wrapped = True


def _hook_qwen4_model(m) -> None:
    if not _enabled():
        return
    cls = getattr(m, "Qwen4ExpForConditionalGeneration", None)
    if cls is None or getattr(cls, "_yuzuri_odv_model_wrapped", False):
        return
    orig_lw = cls.load_weights

    def _load_weights(self, weights):
        res = orig_lw(self, weights)
        vis = getattr(self, "visual", None)
        if vis is not None and type(vis).__name__ != "StageMissingLayer":
            freed_mb = _evict_visual_to_pinned_cpu(vis)
            _wrap_visual_module(vis)
            print(
                f"[yuzuri-1cat:on_demand_vision] evicted visual encoder to pinned CPU: "
                f"freed {freed_mb:.1f} MiB VRAM (staged on-demand per image)",
                flush=True,
            )
        return res

    cls.load_weights = _load_weights
    cls._yuzuri_odv_model_wrapped = True


_finder.after_import(
    "vllm.models.qwen4_exp.nvidia.model",
    _hook_qwen4_model,
    hook_name=HOOK,
)
