#!/usr/bin/env python3
"""Automatic, model-agnostic launch planner for yuzuri-1cat / LLM-Fold12.

Inspects checkpoint safetensors headers, config.json, GPU VRAM (nvidia-smi),
and host memory (/proc/meminfo), then derives safe launch parameters:
  - gpu_memory_utilization (from live free VRAM minus outside-pool scratch)
  - max_num_batched_tokens (from GPU VRAM and MLP/attention geometry)
  - cpu_overflow_gib (derived from KV geometry + pinned sparse indexer + host RAM)
  - gemm_attn_kb (derived from head_dim and per-rank Q heads on SM70/SM75)
  - cudagraph_mode & cudagraph_capture_sizes (architecture-derived, no model whitelists)
  - mem_max_gib & mem_min_free_gib (desktop-safe host memory guard limits)
"""
from __future__ import annotations

import argparse
import json
import math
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


def _safetensors_total_bytes(model_dir: Path) -> int:
    total = 0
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
            total += v["data_offsets"][1] - v["data_offsets"][0]
    return total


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
    q_heads = int(tc.get("num_attention_heads", 16))
    kv_heads = int(tc.get("num_key_value_heads", 4))
    global_kv_heads = int(tc.get("num_global_key_value_heads") or kv_heads)
    head_dim = int(tc.get("head_dim") or (hidden // max(1, q_heads)))
    global_head_dim = int(tc.get("global_head_dim") or head_dim)
    sliding_window = int(tc.get("sliding_window") or 0)
    inter = int(tc.get("intermediate_size") or 0)
    moe_inter = int(tc.get("moe_intermediate_size") or 0)
    num_experts = int(tc.get("num_experts") or tc.get("num_local_experts") or 0)
    is_moe = num_experts > 1

    ltypes = tc.get("layer_types") or []
    full_interval = int(tc.get("full_attention_interval", 1))
    if ltypes and ("full_attention" in ltypes or "sliding_attention" in ltypes):
        full_layers = sum(1 for t in ltypes if t == "full_attention")
        swa_layers = sum(1 for t in ltypes if t == "sliding_attention")
    elif full_interval > 1:
        full_layers = max(1, num_layers // full_interval)
        swa_layers = 0
    else:
        full_layers = num_layers
        swa_layers = 0

    kv_shared = int(tc.get("num_kv_shared_layers") or 0)
    if kv_shared > 0 and (full_layers + swa_layers) > kv_shared:
        tot_attn = full_layers + swa_layers
        keep_ratio = max(0.25, (tot_attn - kv_shared) / tot_attn)
        full_layers = max(1, int(round(full_layers * keep_ratio)))
        swa_layers = int(round(swa_layers * keep_ratio))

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
        "full_layers": full_layers,
        "swa_layers": swa_layers,
        "mtp_kv_layers": mtp_kv_layers,
        "hidden_size": hidden,
        "intermediate_size": inter,
        "moe_intermediate_size": moe_inter,
        "is_moe": is_moe,
        "q_heads": q_heads,
        "kv_heads": kv_heads,
        "global_kv_heads": global_kv_heads,
        "head_dim": head_dim,
        "global_head_dim": global_head_dim,
        "sliding_window": sliding_window,
        "tie_word_embeddings": bool(tc.get("tie_word_embeddings", cfg.get("tie_word_embeddings", False))),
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



_UNSAFE_CACHE_FS = frozenset({"ntfs", "ntfs3", "fuseblk", "vfat", "exfat", "msdos"})


def _fs_type_for_path(path: Path) -> str:
    """Return Linux mount fstype for path by longest prefix in /proc/mounts (no target I/O)."""
    try:
        target = str(Path(path).expanduser().resolve(strict=False))
        best_len = -1
        best_fs = ""
        with open("/proc/mounts", "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                parts = line.split()
                if len(parts) < 3:
                    continue
                mp, fstype = parts[1].replace("\040", " "), parts[2].lower()
                if target == mp or (mp == "/" and target.startswith("/")) or target.startswith(mp.rstrip("/") + "/"):
                    if len(mp) > best_len:
                        best_len = len(mp)
                        best_fs = fstype
        return best_fs
    except Exception:
        return ""


def plan(
    model_dir: str,
    tp: int,
    max_model_len: int,
    max_num_seqs: int = 1,
    mtp: int = 0,
    mtp_model: str | None = None,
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
    ext_mtp_gib = 0.0
    if mtp > 0 and mtp_model:
        mp = Path(mtp_model)
        if mp.is_dir():
            ext_mtp_gib = (_safetensors_total_bytes(mp) / (1 << 30)) / tp
    mtp_gpu = ((m["cats"]["mtp"] * p12_factor) / tp if mtp > 0 else 0.0) + ext_mtp_gib
    vis_gpu = (m["cats"]["visual"] * p12_factor) / tp if vision else 0.0
    ple_host_gib = m["cats"]["ple"] * (p12_factor if p12 else 1.0)
    base_overhead = 0.78

    q_heads_tp = max(1, (m["q_heads"] + tp - 1) // tp)
    kv_heads_tp = max(1, (m["kv_heads"] + tp - 1) // tp)
    g_kv_heads_tp = max(1, (m["global_kv_heads"] + tp - 1) // tp)
    max_head_dim = max(m["head_dim"], m["global_head_dim"])
    inter_tp = (m["intermediate_size"] + tp - 1) // tp if m["intermediate_size"] > 0 else m["hidden_size"] * 2

    # KV cache geometry derived directly from checkpoint config.json
    full_layers_tot = m["full_layers"] + (m["mtp_kv_layers"] if mtp > 0 else 0)
    kv_full_bpt = full_layers_tot * 2 * g_kv_heads_tp * m["global_head_dim"] * 2
    kv_full_need_gib = (kv_full_bpt * max_model_len) / (1 << 30)
    if m["swa_layers"] > 0:
        swa_toks = min(max_model_len, (m["sliding_window"] or 1024) + 256)
        kv_swa_need_gib = (m["swa_layers"] * 2 * kv_heads_tp * m["head_dim"] * 2 * swa_toks) / (1 << 30)
    else:
        kv_swa_need_gib = 0.0
    kv_main_raw_gib = kv_full_need_gib + kv_swa_need_gib

    # Sparse indexer side caches (compressed_key_cache + raw_key_cache) stay GPU-pinned
    if m["has_qsa"]:
        idx_bpt = (
            m["full_layers"]
            * m["indexer_kv_heads"]
            * m["indexer_head_dim"]
            * 2
            / m["indexer_compress_ratio"]
        )
        kv_pinned_gib = (idx_bpt * max_model_len * 1.15) / (1 << 30)
    else:
        kv_pinned_gib = 0.0

    # p12-KV compresses in-pool KV by ~22% on non-QSA models when overflow is not needed
    can_p12_kv = p12 and (not m["has_qsa"]) and (max_head_dim in (128, 256, 512))
    kv_main_eff_gib = kv_main_raw_gib * (0.78 if can_p12_kv else 1.0)
    kv_need_gib = max(kv_main_eff_gib * 1.15 + kv_pinned_gib, 0.42 if mtp == 0 else 0.52)

    # Desktop-safe host RAM limits from /proc/meminfo
    mem_min_free_gib = max(8, int(host_tot_gib * 0.12)) if host_tot_gib > 0 else 8
    mem_max_gib = max(8, int(host_avail_gib - mem_min_free_gib)) if host_avail_gib > 0 else 48

    on_demand_vision = False
    if vision and m["has_vision"]:
        on_demand_vision = True
        vis_gpu = 0.0

    # Tile size for SM70 GEMM attention prefill: halve KB when per-rank Q heads * D is very large
    gemm_attn_kb = 512 if ((not m["has_qsa"]) and max_head_dim >= 512 and q_heads_tp >= 8 and tot_gib <= 16.5) else 1024

    # Batch token candidates derived from GPU VRAM and dense vs MoE MLP footprint
    is_large_dense = (not m["is_moe"]) and (m["hidden_size"] >= 4096 or inter_tp >= 4096)
    if tot_gib <= 16.5:
        bt_candidates = (1024, 512) if is_large_dense else (2048, 1536, 1024, 512)
    else:
        bt_candidates = (4096, 2048, 1536, 1024, 512)

    # Activation peak inside step (scales with batched tokens, hidden width, and dense MLP width)
    h_scale = m["hidden_size"] / 2048.0
    def act_peak_gib(bt: int) -> float:
        mlp_act = (bt * inter_tp * 2 * 4) / (1 << 30) if not m["is_moe"] else (bt * m["hidden_size"] * 2 * 3) / (1 << 30)
        return 0.12 + 0.08 * h_scale * (bt / 1024.0) + mlp_act

    # Outside-vLLM-pool VRAM: driver margin + lazy p12-KV escape rings + SM70 prefill scratch + MTP workspace.
    # Everything here sits OUTSIDE vLLM gpu_memory_utilization slice, so util stays <= (free - outside) / tot.
    def outside_vram_gib(bt: int, w_gpu: float, ovf_gib: float) -> float:
        base_outside = 0.65
        p12_kv_on = can_p12_kv and (ovf_gib <= 0.0)
        if p12_kv_on:
            est_kv_pool = max(0.5, free_gib - w_gpu - 1.6)
            esc_gib = 0.035 * est_kv_pool + 0.008 * (m["full_layers"] + m["swa_layers"])
        else:
            esc_gib = 0.0
        if m["has_qsa"]:
            # QSA indexer MQA Triton kernel + score tile + pre-allocated span hot cache outside vLLM KV pool
            prefill_scratch = 0.32 if ovf_gib > 0.0 else 0.45
        elif tot_gib <= 16.5:
            attn_tile = (
                q_heads_tp * bt * gemm_attn_kb * 6
                + bt * q_heads_tp * max_head_dim * 4
                + 2 * max(kv_heads_tp, g_kv_heads_tp) * gemm_attn_kb * max_head_dim * 2
            ) / (1 << 30)
            dense_unpack = (3.0 * m["hidden_size"] * inter_tp * 2) / (1 << 30) if not m["is_moe"] else 0.0
            inductor_ws = (0.35 if q_heads_tp >= 8 else 0.25) if max_head_dim >= 512 else 0.12
            prefill_scratch = 2.5 * attn_tile + dense_unpack + inductor_ws
        else:
            prefill_scratch = 0.25
        mtp_ws = (0.25 if not m["has_qsa"] else (0.03 if ovf_gib > 0.0 else 0.15)) if mtp > 0 else 0.0
        return base_outside + esc_gib + prefill_scratch + mtp_ws

    def safe_util_for(bt: int, w_gpu: float, ovf_gib: float) -> float:
        out_gib = outside_vram_gib(bt, w_gpu, ovf_gib)
        raw_u = (free_gib - out_gib) / tot_gib
        return min(0.93, max(0.50, math.floor(raw_u * 100.0) / 100.0))

    # First check whether GPU KV capacity holds max_model_len or requires 2-tier CPU overflow
    can_embed_uva = not m["tie_word_embeddings"]
    embed_uva_init = can_embed_uva and tot_gib <= 16.5 and core_gpu >= 11.0
    w_init = core_gpu + (0.0 if embed_uva_init else embed_gpu) + mtp_gpu + vis_gpu
    bt_min = bt_candidates[-1]
    u_init = safe_util_for(bt_min, w_init, 0.0)
    gpu_kv_cap = max(0.25, u_init * tot_gib - w_init - base_overhead - kv_pinned_gib - act_peak_gib(bt_min))
    if kv_main_eff_gib > gpu_kv_cap:
        # 2-tier GPU-first + CPU demand-paged overflow (raw FP16 KV; p12-KV off)
        kv_gpu_target = max(0.30, min(0.55, gpu_kv_cap))
        ovf_pad = 1.02 if (m["has_qsa"] and max_model_len >= 524288) else 1.08
        raw_ovf = max(0.5, (kv_main_raw_gib + kv_pinned_gib - kv_gpu_target) * ovf_pad)
        if host_avail_gib > 0:
            # QSA CPU overflow packs KV into p12 (0.78125x) and shares replicated KV heads
            # across TP ranks via anonymous /dev/shm (e.g. kv_rep=2 on Qwen4 TP=4 -> 0.391x RAM).
            if m["has_qsa"]:
                kv_rep = (tp // m["global_kv_heads"]) if (m["global_kv_heads"] > 0 and tp > m["global_kv_heads"] and (tp % m["global_kv_heads"]) == 0) else 1
                p12_ovf_ratio = 0.78125 if ((g_kv_heads_tp * m["global_head_dim"]) % 16 == 0) else 1.0
                eff_host_ranks = (max(1, tp) / kv_rep) * p12_ovf_ratio
            else:
                eff_host_ranks = float(max(1, tp))
            host_ovf_cap = max(0.5, (mem_max_gib - ple_host_gib - 6.0) / eff_host_ranks)
            raw_ovf = min(raw_ovf, host_ovf_cap)
        cpu_overflow_gib = round(raw_ovf, 2)
        gpu_kv_budget = kv_gpu_target + kv_pinned_gib
    else:
        cpu_overflow_gib = 0.0
        gpu_kv_budget = kv_need_gib

    embed_uva = embed_uva_init
    vmm_lend_mtp = False
    chosen_bt = bt_candidates[-1]
    chosen_util = safe_util_for(chosen_bt, w_init, cpu_overflow_gib)

    embed_tries = (True,) if embed_uva_init else ((False, True) if can_embed_uva else (False,))
    vmm_tries = (False, True) if mtp > 0 else (False,)
    found = None
    for try_vmm in vmm_tries:
        for try_embed_uva in embed_tries:
            w_peak_gpu = core_gpu + (0.0 if try_embed_uva else embed_gpu) + (0.0 if try_vmm else mtp_gpu) + vis_gpu
            for bt in bt_candidates:
                u_safe = safe_util_for(bt, w_peak_gpu, cpu_overflow_gib)
                ap = act_peak_gib(bt)
                need_in_budget = w_peak_gpu + base_overhead + ap + gpu_kv_budget
                if need_in_budget <= u_safe * tot_gib:
                    found = (bt, u_safe)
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
    capture_sizes = sorted({1, 2, mtp + 1}) if mtp >= 2 else ([1, 2] if mtp == 1 else [1, 2, 4, 8])
    cg_mode = "FULL_AND_PIECEWISE" if (mtp > 0 and (m["has_qsa"] or not m["has_hybrid"])) else "FULL_DECODE_ONLY"

    root_free_gib = shutil.disk_usage("/").free / (1 << 30)
    cache_root = None
    if root_free_gib < 15.0:
        cand_parent = Path(model_dir).parent
        # Concurrent 4-rank torch.compile cache writes on Linux ntfs3 can hit kernel
        # ntfs_extend_mft / ntfs_look_free_mft D-state deadlock; keep cache on POSIX fs.
        if _fs_type_for_path(cand_parent) not in _UNSAFE_CACHE_FS:
            cache_root = str(cand_parent / ".vllm-cache")

    qsa_stage_mib = 200 if (m["has_qsa"] and cpu_overflow_gib > 0) else 0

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
        "gemm_attn_kb": gemm_attn_kb,
        "qsa_stage_mib": qsa_stage_mib,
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
    ap.add_argument("--mtp-model", default=None)
    ap.add_argument("--vision", action="store_true")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()
    res = plan(
        args.model,
        tp=args.tp,
        max_model_len=args.max_model_len,
        max_num_seqs=args.max_num_seqs,
        mtp=args.mtp,
        mtp_model=args.mtp_model,
        vision=args.vision,
    )
    if args.json:
        print(json.dumps(res))
    else:
        print(
            "[yuzuri-1cat:plan] GPU {free_gib}/{tot_gib} GiB x TP{tp} | "
            "host {host_avail_gib}/{host_tot_gib} GiB (guard {mem_max_gib}G / min_free {mem_min_free_gib}G) | "
            "weights~{weights_gpu_gib} GiB, kv_need~{kv_need_gib} GiB (pinned~{kv_pinned_gib} GiB) -> "
            "util={gpu_memory_utilization}, bt={max_num_batched_tokens}, kb={gemm_attn_kb}, "
            "ovf={cpu_overflow_gib} GiB, graph={cudagraph_mode}{cudagraph_capture_sizes}, "
            "embed_uva={p12_embed_uva}, vmm_mtp={vmm_lend_mtp}".format(tp=args.tp, **res)
        )


if __name__ == "__main__":
    main()
