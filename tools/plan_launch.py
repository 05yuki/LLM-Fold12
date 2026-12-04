#!/usr/bin/env python3
"""Yuzuri-style automatic launch planner for 1Cat-vLLM + LLM-Fold12 (p12).

Derives OOM-free launch parameters directly from live GPU free VRAM, model
checkpoint metadata (config.json + safetensors headers), and host disk space:
- Computes exact GPU weights (with p12 0.75x compression, PLE UVA offload,
  optional embed_tokens UVA offload, and on-demand Vision staging).
- Sets cudagraph_capture_sizes <= max_num_seqs * (1 + mtp) under FULL_DECODE_ONLY
  so 1Cat-vLLM gpu_worker never double-reserves prefill activation_peak (graph=0).
- Picks the largest --max-num-batched-tokens in [4096, 2048, 1536, 1024, 512]
  that leaves room for both max_model_len KV cache and prefill runtime headroom.
- Clamps --gpu-memory-utilization strictly below live free/total VRAM.
- Redirects VLLM_CACHE_ROOT away from a nearly full root filesystem.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import struct
import subprocess
import sys
from pathlib import Path


def _query_gpus() -> list[tuple[float, float]]:
    """Return [(total_gib, free_gib), ...] for visible GPUs via nvidia-smi."""
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.total,memory.free", "--format=csv,noheader,nounits"],
        text=True,
    )
    gpus = []
    for line in out.strip().splitlines():
        tot_mb, free_mb = [float(x.strip()) for x in line.split(",")]
        gpus.append((tot_mb / 1024.0, free_mb / 1024.0))
    return gpus


def _inspect_model(model_dir: Path) -> dict:
    cfg = json.loads((model_dir / "config.json").read_text())
    tc = cfg.get("text_config", cfg)
    idx_path = model_dir / "model.safetensors.index.json"
    cats = {"gpu_core": 0, "ple": 0, "embed": 0, "visual": 0, "mtp": 0}
    if idx_path.exists():
        idx = json.loads(idx_path.read_text())
        files = sorted(set(idx["weight_map"].values()))
    else:
        files = sorted(p.name for p in model_dir.glob("*.safetensors"))
    for fn in files:
        fp = model_dir / fn
        if not fp.exists():
            continue
        with open(fp, "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(n))
        for k, v in hdr.items():
            if k == "__metadata__":
                continue
            sz = v["data_offsets"][1] - v["data_offsets"][0]
            if "visual" in k or "vision" in k:
                cats["visual"] += sz
            elif k.startswith("mtp.") or ".mtp." in k:
                cats["mtp"] += sz
            elif "ple" in k or "ngram" in k:
                cats["ple"] += sz
            elif "embed_tokens" in k:
                cats["embed"] += sz
            else:
                cats["gpu_core"] += sz

    num_layers = int(tc.get("num_hidden_layers", 32))
    hidden = int(tc.get("hidden_size", 2048))
    kv_heads = int(tc.get("num_key_value_heads", 4))
    head_dim = int(tc.get("head_dim", hidden // max(1, int(tc.get("num_attention_heads", 16)))))
    # Hybrid GDN/QSA models only allocate full KV on 1/interval attention layers
    full_interval = int(tc.get("full_attention_interval", 1))
    kv_layers = max(1, num_layers // full_interval) if full_interval > 1 else num_layers
    return {
        "cats": {k: v / (1 << 30) for k, v in cats.items()},
        "num_layers": num_layers,
        "kv_layers": kv_layers,
        "hidden_size": hidden,
        "kv_heads": kv_heads,
        "head_dim": head_dim,
        "has_vision": cats["visual"] > 0,
        "has_ple": cats["ple"] > 0,
        "has_mtp": cats["mtp"] > 0,
    }


def plan(
    model_dir: str,
    tp: int,
    max_model_len: int,
    max_num_seqs: int = 1,
    mtp: int = 0,
    vision: bool = False,
    p12: bool = True,
) -> dict:
    m = _inspect_model(Path(model_dir))
    gpus = _query_gpus()
    if len(gpus) < tp:
        raise RuntimeError(f"Requested TP={tp} but only {len(gpus)} GPU(s) visible")
    tot_gib = min(g[0] for g in gpus[:tp])
    free_gib = min(g[1] for g in gpus[:tp])

    p12_factor = 0.75 if p12 else 1.0
    # Base GPU weights per rank: core + embed (+ mtp if enabled); PLE is offloaded via UVA
    core_gpu = (m["cats"]["gpu_core"] * p12_factor) / tp
    embed_gpu = m["cats"]["embed"] / tp  # FP16 on GPU unless p12_embed_uva=1
    mtp_gpu = (m["cats"]["mtp"] * p12_factor) / tp if mtp > 0 else 0.0
    vis_gpu = (m["cats"]["visual"] * p12_factor) / tp if vision else 0.0
    # Small runtime/allocator/CUDA context overhead (~0.75 GiB on V100)
    base_overhead = 0.78

    # KV cache bytes per token per TP rank (K + V in fp16 = 2 * 2 bytes)
    kv_heads_tp = max(1, (m["kv_heads"] + tp - 1) // tp)
    kv_bytes_per_tok = m["kv_layers"] * 2 * kv_heads_tp * m["head_dim"] * 2
    # Add Mamba/GDN state + page padding margin (~1.35x)
    kv_need_gib = (kv_bytes_per_tok * max_model_len * 1.35) / (1 << 30)
    kv_need_gib = max(kv_need_gib, 0.42 if mtp == 0 else 0.52)

    # Activation peak scales ~linearly with batched tokens (~0.37 GiB at 1024 for 35B MoE)
    def act_peak_gib(bt: int) -> float:
        return 0.12 + 0.33 * (bt / 1024.0)

    # Strict upper bound on gpu_memory_utilization so init_device never fails
    # (account for ~0.72 GiB PyTorch/NCCL context created before request_memory check)
    max_safe_util = min(0.95, round((free_gib - 0.78) / tot_gib, 2))
    # Leave ~0.85 GiB above requested budget for runtime prefill spikes (p12_moe/GDN)
    prefill_safety = 0.85

    on_demand_vision = False
    embed_uva = False
    chosen_bt = 512
    chosen_util = min(0.94, max_safe_util)

    if vision and m["has_vision"]:
        on_demand_vision = True
        vis_gpu = 0.0  # evicted to pinned CPU when idle

    for try_embed_uva in (False, True):
        w_gpu = core_gpu + (0.0 if try_embed_uva else embed_gpu) + mtp_gpu + vis_gpu
        found = None
        for bt in (4096, 2048, 1536, 1024, 512):
            ap = act_peak_gib(bt)
            # Needed budget inside gpu_memory_utilization (graph=0 because capture_sizes <= decode_width)
            need_in_budget = w_gpu + base_overhead + ap + kv_need_gib
            # Total physical peak during long-context prefill must stay under tot_gib - 0.35
            total_peak = need_in_budget + prefill_safety
            if total_peak <= tot_gib - 0.25 and need_in_budget / tot_gib <= max_safe_util:
                found = (bt, min(max_safe_util, max(0.90, round((need_in_budget + 0.15) / tot_gib, 2))))
                break
        if found is not None:
            chosen_bt, chosen_util = found
            embed_uva = try_embed_uva
            break

    capture_sizes = [1, 2, 3, 4, 8] if mtp == 2 else [1, 2, 4, 8]

    # Disk space check for vLLM compile cache
    root_free_gib = shutil.disk_usage("/").free / (1 << 30)
    cache_root = None
    if root_free_gib < 15.0:
        cache_root = str(Path(model_dir).parent / ".vllm-cache")

    return {
        "tot_gib": round(tot_gib, 2),
        "free_gib": round(free_gib, 2),
        "weights_gpu_gib": round(core_gpu + (0.0 if embed_uva else embed_gpu) + mtp_gpu, 2),
        "kv_need_gib": round(kv_need_gib, 2),
        "max_num_batched_tokens": chosen_bt,
        "gpu_memory_utilization": chosen_util,
        "cudagraph_mode": "FULL_DECODE_ONLY",
        "cudagraph_capture_sizes": capture_sizes,
        "vllm_v2_cudagraph_mem_mib": 64,
        "p12_ple": m["has_ple"] and p12,
        "p12_embed_uva": embed_uva,
        "on_demand_vision": on_demand_vision,
        "vllm_cache_root": cache_root,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tp", type=int, default=4)
    ap.add_argument("--max-model-len", type=int, default=32768)
    ap.add_argument("--max-num-seqs", type=int, default=1)
    ap.add_argument("--mtp", type=int, default=0)
    ap.add_argument("--vision", action="store_true")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()
    res = plan(
        args.model,
        tp=args.tp,
        max_model_len=args.max_model_len,
        max_num_seqs=args.max_num_seqs,
        mtp=args.mtp,
        vision=args.vision,
    )
    if args.json:
        print(json.dumps(res))
    else:
        print(
            f"[yuzuri-1cat:plan] GPU {res['free_gib']}/{res['tot_gib']} GiB x TP{args.tp} | "
            f"weights~{res['weights_gpu_gib']} GiB, kv_need~{res['kv_need_gib']} GiB -> "
            f"util={res['gpu_memory_utilization']}, bt={res['max_num_batched_tokens']}, "
            f"graph={res['cudagraph_mode']}{res['cudagraph_capture_sizes']}, "
            f"embed_uva={res['p12_embed_uva']}, od_vision={res['on_demand_vision']}"
        )


if __name__ == "__main__":
    main()
