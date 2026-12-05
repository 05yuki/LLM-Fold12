#!/usr/bin/env python3
"""Automatic, model-agnostic launch planner for yuzuri-1cat / LLM-Fold12.

Inspects checkpoint safetensors headers, config.json, GPU VRAM (nvidia-smi),
and host memory (/proc/meminfo), then derives safe launch parameters:
  - gpu_memory_utilization (strictly below live free VRAM)
  - max_num_batched_tokens in [4096, 2048, 1536, 1024, 512]
  - cpu_overflow_gib (derived from KV geometry + pinned sparse indexer + host RAM)
  - cudagraph_mode & cudagraph_capture_sizes (architecture-derived, no model whitelists)
  - mem_max_gib & mem_min_free_gib (desktop-safe host memory guard limits)
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import struct
import subprocess
from pathlib import Path


def _query_gpus() -> list[tuple[float, float]]:
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.total,memory.free", "--format=csv,noheader,nounits"],
        text=True,
    )
    res = []
    for line in out.strip().splitlines():
        tot, free = [float(x.strip()) / 1024.0 for x in line.split(",")]
        res.append((tot, free))
    return res


def _query_host_mem_gib() -> tuple[float, float]:
    tot = avail = 0.0
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemTotal:"):
                    tot = float(line.split()[1]) / 1048576.0
                elif line.startswith("MemAvailable:"):
                    avail = float(line.split()[1]) / 1048576.0
    except OSError:
        pass
    return tot, avail


def _inspect_model(model_dir: Path) -> dict:
    cfg = json.loads((model_dir / "config.json").read_text())
    tc = cfg.get("text_config", cfg)
    cats = {"gpu_core": 0, "embed": 0, "ple": 0, "mtp": 0, "visual": 0}
    idx_path = model_dir / "model.safetensors.index.json"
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
    ltypes = tc.get("layer_types") or []
    full_interval = int(tc.get("full_attention_interval", 1))
    if ltypes and "full_attention" in ltypes:
        kv_layers = sum(1 for t in ltypes if t == "full_attention")
    elif full_interval > 1:
        kv_layers = max(1, num_layers // full_interval)
    else:
        kv_layers = num_layers

    mtp_cfg = tc.get("mtp") if isinstance(tc.get("mtp"), dict) else {}
    mtp_ltypes = mtp_cfg.get("layer_types") or []
    mtp_kv_layers = sum(1 for t in mtp_ltypes if t == "full_attention")
    if mtp_kv_layers == 0 and int(tc.get("mtp_num_hidden_layers") or 0) > 0:
        mtp_kv_layers = int(tc.get("mtp_num_hidden_layers") or 0)

    has_qsa = tc.get("indexer_n_heads") is not None
    indexer_kv_heads = int(tc.get("indexer_kv_heads", 1)) if has_qsa else 0
    indexer_head_dim = int(tc.get("indexer_head_dim", 128)) if has_qsa else 0
    indexer_compress_ratio = max(1, int(tc.get("indexer_compress_ratio", 4))) if has_qsa else 1
    has_hybrid = ("linear_attention" in ltypes) or ("mamba" in str(cfg.get("model_type", "")).lower())

    has_custom_code = "auto_map" in cfg or any(model_dir.glob("*.py"))
    if not has_custom_code:
        for fn in ("tokenizer_config.json", "processor_config.json"):
            fp = model_dir / fn
            if fp.exists():
                try:
                    if "auto_map" in json.loads(fp.read_text()):
                        has_custom_code = True
                        break
                except Exception:
                    pass
    has_compat_chat_template = (model_dir / "tokenizer-compat" / "chat_template.jinja").is_file()

    return {
        "cats": {k: v / (1 << 30) for k, v in cats.items()},
        "num_layers": num_layers,
        "kv_layers": kv_layers,
        "mtp_kv_layers": mtp_kv_layers,
        "hidden_size": hidden,
        "kv_heads": kv_heads,
        "head_dim": head_dim,
        "has_vision": cats["visual"] > 0,
        "has_ple": cats["ple"] > 0,
        "has_mtp": cats["mtp"] > 0,
        "has_qsa": has_qsa,
        "has_hybrid": has_hybrid,
        "indexer_kv_heads": indexer_kv_heads,
        "indexer_head_dim": indexer_head_dim,
        "indexer_compress_ratio": indexer_compress_ratio,
        "has_custom_code": has_custom_code,
        "has_compat_chat_template": has_compat_chat_template,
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
    host_tot_gib, host_avail_gib = _query_host_mem_gib()

    p12_factor = 0.75 if p12 else 1.0
    core_gpu = (m["cats"]["gpu_core"] * p12_factor) / tp
    embed_gpu = m["cats"]["embed"] / tp
    mtp_gpu = (m["cats"]["mtp"] * p12_factor) / tp if mtp > 0 else 0.0
    vis_gpu = (m["cats"]["visual"] * p12_factor) / tp if vision else 0.0
    ple_host_gib = m["cats"]["ple"] * (p12_factor if p12 else 1.0)
    base_overhead = 0.78

    # KV cache geometry derived directly from checkpoint config.json
    kv_main_layers = m["kv_layers"] + (m["mtp_kv_layers"] if mtp > 0 else 0)
    kv_heads_tp = max(1, (m["kv_heads"] + tp - 1) // tp)
    kv_main_bytes_per_tok = kv_main_layers * 2 * kv_heads_tp * m["head_dim"] * 2
    kv_main_need_gib = (kv_main_bytes_per_tok * max_model_len) / (1 << 30)

    # Sparse indexer side caches (compressed_key_cache + raw_key_cache tail) stay GPU-pinned
    if m["has_qsa"]:
        idx_bpt = (
            m["kv_layers"]
            * m["indexer_kv_heads"]
            * m["indexer_head_dim"]
            * 2
            / m["indexer_compress_ratio"]
        )
        kv_pinned_gib = (idx_bpt * max_model_len * 1.12) / (1 << 30)
    else:
        kv_pinned_gib = 0.0

    # Mamba/GDN recurrent state + block alignment margin
    kv_need_gib = max(kv_main_need_gib * 1.15 + kv_pinned_gib, 0.42 if mtp == 0 else 0.52)

    # Activation peak scales with batched tokens and hidden width
    h_scale = m["hidden_size"] / 2048.0
    def act_peak_gib(bt: int) -> float:
        return 0.12 + 0.10 * h_scale * (bt / 1024.0)

    # Strict upper bound on gpu_memory_utilization so init_device stays below live free VRAM
    max_safe_util = min(0.94, max(0.50, round((free_gib - 0.85) / tot_gib, 2)))
    prefill_safety = 0.65

    on_demand_vision = False
    embed_uva = False
    chosen_bt = 512
    chosen_util = min(0.93, max_safe_util)

    if vision and m["has_vision"]:
        on_demand_vision = True
        vis_gpu = 0.0

    vmm_lend_mtp = False

    # Desktop-safe host RAM limits from /proc/meminfo
    mem_min_free_gib = max(8, int(host_tot_gib * 0.12)) if host_tot_gib > 0 else 8
    mem_max_gib = max(8, int(host_avail_gib - mem_min_free_gib)) if host_avail_gib > 0 else 48

    # GPU KV capacity estimate (after weights, overhead, pinned sparse indexer, and activation peak)
    gpu_kv_cap = max(0.25, max_safe_util * tot_gib - core_gpu - base_overhead - kv_pinned_gib - 0.55)
    if kv_main_need_gib > gpu_kv_cap:
        # 2-tier GPU-first + CPU demand-paged overflow
        kv_gpu_target = max(0.30, min(0.55, gpu_kv_cap))
        raw_ovf = max(0.5, (kv_main_need_gib + kv_pinned_gib - kv_gpu_target) * 1.08)
        if host_avail_gib > 0:
            host_ovf_cap = max(0.5, (mem_max_gib - ple_host_gib - 6.0) / max(1, tp))
            raw_ovf = min(raw_ovf, host_ovf_cap)
        cpu_overflow_gib = round(raw_ovf, 2)
        gpu_kv_budget = kv_gpu_target + kv_pinned_gib
    else:
        cpu_overflow_gib = 0.0
        gpu_kv_budget = kv_need_gib

    embed_tries = (True,) if (tot_gib <= 16.5 and core_gpu >= 11.0) else (False, True)
    vmm_tries = (False, True) if mtp > 0 else (False,)
    for try_vmm in vmm_tries:
        for try_embed_uva in embed_tries:
            w_peak_gpu = core_gpu + (0.0 if try_embed_uva else embed_gpu) + (0.0 if try_vmm else mtp_gpu) + vis_gpu
            found = None
            for bt in (4096, 2048, 1536, 1024, 512):
                ap = act_peak_gib(bt)
                need_in_budget = w_peak_gpu + base_overhead + ap + gpu_kv_budget
                total_peak = need_in_budget + prefill_safety
                if total_peak <= tot_gib - 0.20 and need_in_budget / tot_gib <= max_safe_util:
                    util_floor = 0.93 if (cpu_overflow_gib > 0 and tot_gib <= 16.5) else (0.94 if tot_gib <= 16.5 else 0.90)
                    found = (bt, min(max_safe_util, max(util_floor, round((need_in_budget + 0.15) / tot_gib, 2))))
                    break
            if found is not None:
                chosen_bt, chosen_util = found
                embed_uva = try_embed_uva
                vmm_lend_mtp = try_vmm
                break
        if found is not None:
            break

    # Architecture-derived CUDA graph mode: FULL_DECODE_ONLY has mixed_mode() == NONE,
    # disabling MTP drafter graphs. Use FULL_AND_PIECEWISE for sparse/non-legacy-hybrid MTP.
    capture_sizes = [1, 2, 3] if mtp == 2 else ([1, 2, 4] if mtp == 3 else [1, 2, 4, 8])
    cg_mode = "FULL_AND_PIECEWISE" if (mtp > 0 and (m["has_qsa"] or not m["has_hybrid"])) else "FULL_DECODE_ONLY"

    root_free_gib = shutil.disk_usage("/").free / (1 << 30)
    cache_root = None
    if root_free_gib < 15.0:
        cache_root = str(Path(model_dir).parent / ".vllm-cache")

    return {
        "tot_gib": round(tot_gib, 2),
        "free_gib": round(free_gib, 2),
        "host_tot_gib": round(host_tot_gib, 1),
        "host_avail_gib": round(host_avail_gib, 1),
        "mem_max_gib": mem_max_gib,
        "mem_min_free_gib": mem_min_free_gib,
        "weights_gpu_gib": round(core_gpu + (0.0 if embed_uva else embed_gpu) + mtp_gpu, 2),
        "kv_need_gib": round(kv_need_gib, 2),
        "kv_pinned_gib": round(kv_pinned_gib, 2),
        "max_num_batched_tokens": chosen_bt,
        "gpu_memory_utilization": chosen_util,
        "cudagraph_mode": cg_mode,
        "cudagraph_capture_sizes": capture_sizes,
        "vllm_v2_cudagraph_mem_mib": 64,
        "p12_ple": m["has_ple"] and p12,
        "p12_embed_uva": embed_uva,
        "on_demand_vision": on_demand_vision,
        "vmm_lend_mtp": vmm_lend_mtp,
        "cpu_overflow_gib": cpu_overflow_gib,
        "has_custom_code": m["has_custom_code"],
        "has_compat_chat_template": m["has_compat_chat_template"],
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
            "[yuzuri-1cat:plan] GPU {free_gib}/{tot_gib} GiB x TP{tp} | "
            "host {host_avail_gib}/{host_tot_gib} GiB (guard {mem_max_gib}G / min_free {mem_min_free_gib}G) | "
            "weights~{weights_gpu_gib} GiB, kv_need~{kv_need_gib} GiB (pinned~{kv_pinned_gib} GiB) -> "
            "util={gpu_memory_utilization}, bt={max_num_batched_tokens}, "
            "ovf={cpu_overflow_gib} GiB, graph={cudagraph_mode}{cudagraph_capture_sizes}, "
            "embed_uva={p12_embed_uva}, vmm_mtp={vmm_lend_mtp}".format(tp=args.tp, **res)
        )


if __name__ == "__main__":
    main()
