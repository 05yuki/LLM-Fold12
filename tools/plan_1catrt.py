#!/usr/bin/env python3
"""Model-agnostic launch planner & yuzuri-style MOD reporter for 1CatRT + LLM-Fold12.

Derives all runtime parameters strictly from checkpoint config.json, safetensors headers,
sibling assistant checkpoints, and live GPU/RAM telemetry (zero model-name whitelists).
"""
from __future__ import annotations

import argparse
import json
import os
import struct
import subprocess
import sys
from pathlib import Path


def query_gpus() -> list[tuple[float, float, int]]:
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.total,memory.free,compute_cap", "--format=csv,noheader,nounits"],
        text=True,
    )
    res = []
    for line in out.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        tot = float(parts[0]) / 1024.0
        free = float(parts[1]) / 1024.0
        cc = int(parts[2].replace(".", ""))
        res.append((tot, free, cc))
    return res


def inspect_safetensors_dtypes(model_dir: Path) -> dict[str, set[str]]:
    """Sample tensor dtypes grouped by structural role from safetensors headers (metadata-only, fast)."""
    roles: dict[str, set[str]] = {"dense": set(), "moe": set(), "ple": set(), "embed": set()}
    idx_path = model_dir / "model.safetensors.index.json"
    if not idx_path.exists():
        idx_path = model_dir / "consolidated.safetensors.index.json"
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
            hlen = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(hlen))
        for k, v in hdr.items():
            if k == "__metadata__" or not isinstance(v, dict):
                continue
            dt = v.get("dtype", "")
            if "ngram_embedding.shard_" in k:
                roles["ple"].add(dt)
            elif "embed_tokens" in k:
                roles["embed"].add(dt)
            elif ".experts." in k and any(p in k for p in ("gate_up_proj", "down_proj", "gate_proj", "up_proj")):
                roles["moe"].add(dt)
            elif k.endswith(".weight") and len(v.get("shape", [])) == 2:
                roles["dense"].add(dt)
    return roles


def detect_assistant(model_dir: Path, explicit: str | None) -> tuple[str | None, str]:
    cand = Path(explicit) if explicit else Path(str(model_dir).rstrip("/") + "-assistant")
    cfg_p = cand / "config.json"
    if not cfg_p.is_file():
        return None, "none"
    cfg = json.loads(cfg_p.read_text())
    archs = cfg.get("architectures") or []
    mtype = str(cfg.get("model_type", "")).lower()
    if any("dflash" in a.lower() for a in archs) or "dflash" in mtype:
        return str(cand), "dflash2"
    return str(cand), "qonly_mtp"


def plan(model_dir: Path, tp: int, assistant_arg: str | None, kv_codec: str, max_conc: int, chunk: int | None) -> dict:
    cfg_file = model_dir / "config.json"
    if not cfg_file.exists() and (model_dir / "params.json").exists():
        cfg_file = model_dir / "params.json"
    cfg = json.loads(cfg_file.read_text())
    tc = cfg.get("text_config", cfg)
    gpus = query_gpus()
    cc = gpus[0][2] if gpus else 70
    min_free_gib = min(g[1] for g in gpus[:tp]) if gpus else 16.0

    roles = inspect_safetensors_dtypes(model_dir)
    is_moe = (tc.get("num_experts") or tc.get("num_local_experts") or 0) > 1
    ltypes = tc.get("layer_types") or []
    has_swa = any("sliding" in str(t).lower() for t in ltypes)
    has_ple = bool(roles["ple"])
    has_bf16_dense = "BF16" in roles["dense"]
    has_bf16_moe = is_moe and ("BF16" in roles["moe"])
    has_bf16_ple = "BF16" in roles["ple"]

    assist_path, assist_kind = detect_assistant(model_dir, assistant_arg)
    # Derive estimated post-weight free VRAM per GPU (P12-adjusted, vision/PLE-excluded).
    est_gpu_bytes = 0.0
    for sf in sorted(model_dir.glob("*.safetensors")):
        with sf.open("rb") as f:
            hlen = int.from_bytes(f.read(8), "little")
            hdr = json.loads(f.read(hlen))
        for k, meta in hdr.items():
            if k == "__metadata__" or not isinstance(meta, dict):
                continue
            kl = k.lower()
            if any(skip in kl for skip in ("vision", "visual", "ple_embedding", "ngram_embedding")):
                continue
            dt = str(meta.get("dtype", ""))
            offs = meta.get("data_offsets") or [0, 0]
            nbytes = max(0, int(offs[1]) - int(offs[0]))
            scale = 0.75 if dt == "BF16" else 1.0
            # 1D tensors, norms, routers, and MTP/draft heads are replicated across TP ranks
            shape = meta.get("shape") or []
            replicated = (len(shape) <= 1) or any(tok in kl for tok in ("norm", "router", "mtp.", "shared_expert_gate"))
            est_gpu_bytes += (nbytes * scale) * (max(1, tp) if replicated else 1.0)
    # Include ~6% P12 LUT/escape/alignment + CUDA context overhead
    est_per_gpu_gib = (est_gpu_bytes / (1024 ** 3)) / max(1, tp) * 1.06
    post_w_free = min_free_gib - est_per_gpu_gib
    if chunk is None:
        if post_w_free >= 3.5:
            chunk = 4096
        elif post_w_free >= 1.8:
            chunk = 2048
        else:
            chunk = 1024
        if has_swa and chunk > 4096:
            chunk = 4096

    pack_parent = model_dir.parent / ".1cat-packs"
    suffix = "p12-mod" if (has_bf16_dense or has_bf16_moe or has_bf16_ple) else "std"
    if assist_path and assist_kind == "dflash2":
        suffix += "-dflash2"
    pack_dir = pack_parent / f"{model_dir.name}-{suffix}-tp{tp}"

    features = [
        ("p12_dense", "on" if has_bf16_dense else "off",
         "BF16 dense projections -> 12-bit lossless P12 (SM70 HMMA884)" if has_bf16_dense else "no BF16 dense projections"),
        ("p12_moe", "on" if has_bf16_moe else "off",
         "BF16 routed MoE -> dynamic dlopen libp12_moe.so (-25% VRAM)" if has_bf16_moe else "not BF16 MoE"),
        ("p12_ple", "on" if has_bf16_ple else ("tree" if has_ple else "off"),
         "BF16 PLE table -> lossless ple_ngram_p12.bin (0 VRAM, bit-exact)" if has_bf16_ple else ("native FP8 PLE" if has_ple else "no PLE")),
        ("live_kv_budget", "on", "unconditional live cudaMemGetInfo KV maximization"),
        ("swa_ring_kv", "on" if has_swa else "off", "sliding window attention detected" if has_swa else "no SWA layers"),
        ("assistant_spec", "on" if assist_path else "off",
         f"{assist_kind} ({Path(assist_path).name})" if assist_path else "no sibling assistant checkpoint"),
    ]

    tight_vram = post_w_free < 3.0
    if assist_kind == "dflash2" and max_conc > 1:
        max_conc = 1
    gpu_memory_util = 0.98 if tight_vram else 0.95
    if tight_vram:
        if chunk is not None and chunk > 1024:
            chunk = 1024
        elif chunk is None:
            chunk = 512
        if max_conc > 1:
            max_conc = 1

    return {
        "model": str(model_dir),
        "gpu_memory_util": gpu_memory_util,
        "pack_dir": str(pack_dir),
        "tp": tp,
        "cc": cc,
        "min_free_gib": round(min_free_gib, 2),
        "is_moe": is_moe,
        "has_bf16_dense": has_bf16_dense,
        "has_bf16_moe": has_bf16_moe,
        "has_bf16_ple": has_bf16_ple,
        "assistant_path": assist_path,
        "assistant_kind": assist_kind,
        "kv_codec": kv_codec,
        "max_concurrency": max_conc,
        "prefill_chunk": chunk,
        "features": features,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tp", type=int, default=4)
    ap.add_argument("--assistant", default=None)
    ap.add_argument("--kv-codec", default="int8")
    ap.add_argument("--max-concurrency", type=int, default=4)
    ap.add_argument("--prefill-chunk", type=int, default=None)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    res = plan(Path(args.model), args.tp, args.assistant, args.kv_codec, args.max_concurrency, args.prefill_chunk)
    if args.json:
        print(json.dumps(res, indent=2))
        return

    print(f"[LLM-Fold12 / 1CatRT MOD] model={Path(res['model']).name} tp={res['tp']} sm={res['cc']} free={res['min_free_gib']} GiB/GPU")
    for name, status, note in res["features"]:
        print(f"[LLM-Fold12 / 1CatRT MOD] {status:<4s} {name:<16s} {note}")
    print(f"[LLM-Fold12 / 1CatRT MOD] pack_dir={res['pack_dir']}")


if __name__ == "__main__":
    main()
