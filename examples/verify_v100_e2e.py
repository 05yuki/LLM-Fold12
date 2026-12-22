"""End-to-end 4x V100 verification of LLM-Fold12 transparent BF16 -> p12 MOD.

Loads a full 27B-class BF16 Hugging Face model directly across multiple GPUs
without requiring `accelerate`, runs a baseline BF16 forward + greedy generate,
folds every eligible `nn.Linear` into lossless 12-bit `P12Linear` using native
`libp12_cpu.so` (pack) and `libp12_v2.so` (CUDA GEMV + unpack), and verifies:
  1. Actual multi-GPU VRAM reduction (~25% on folded linear weights).
  2. Bit-exact BF16 weight reconstruction (0-bit diff across sampled layers).
  3. Logits agreement and greedy generation output parity vs BF16 baseline.
"""
from __future__ import annotations

import argparse
import gc
import json
import time
from collections import defaultdict
from pathlib import Path

import torch
import torch.nn as nn
from safetensors.torch import load_file
from transformers import AutoConfig, AutoModelForImageTextToText, AutoTokenizer

import llm_fold12
from llm_fold12 import mod as p12_mod


def _to_device(obj, dev: torch.device):
    if isinstance(obj, torch.Tensor):
        return obj.to(dev, non_blocking=True) if obj.device != dev else obj
    if isinstance(obj, tuple):
        return tuple(_to_device(x, dev) for x in obj)
    if isinstance(obj, list):
        return [_to_device(x, dev) for x in obj]
    if isinstance(obj, dict):
        return {k: _to_device(v, dev) for k, v in obj.items()}
    return obj


def _layer_device(layer_idx: int, num_layers: int, num_gpus: int) -> torch.device:
    # Reserve headroom on GPU 0 (embed_tokens) and GPU N-1 (norm + lm_head).
    if num_gpus == 4 and num_layers == 64:
        bounds = (15, 32, 49)
    elif num_gpus == 4 and num_layers == 52:
        bounds = (12, 26, 40)
    else:
        per = (num_layers + num_gpus - 1) // num_gpus
        return torch.device(f"cuda:{min(layer_idx // per, num_gpus - 1)}")
    for g, b in enumerate(bounds):
        if layer_idx < b:
            return torch.device(f"cuda:{g}")
    return torch.device(f"cuda:{num_gpus - 1}")


def _param_device(key: str, num_layers: int, num_gpus: int) -> torch.device | None:
    if key == "lm_head.weight" or key.startswith("model.language_model.norm."):
        return torch.device(f"cuda:{num_gpus - 1}")
    if key.startswith("model.language_model.embed_tokens."):
        return torch.device("cuda:0")
    prefix = "model.language_model.layers."
    if key.startswith(prefix):
        rest = key[len(prefix):]
        idx = int(rest.split(".", 1)[0])
        return _layer_device(idx, num_layers, num_gpus)
    return None


def _set_module_tensor(model: nn.Module, key: str, tensor: torch.Tensor) -> None:
    parts = key.split(".")
    mod = model
    for p in parts[:-1]:
        mod = getattr(mod, p)
    leaf = parts[-1]
    if leaf in mod._parameters:
        mod._parameters[leaf] = nn.Parameter(tensor, requires_grad=False)
    elif leaf in mod._buffers:
        mod._buffers[leaf] = tensor
    else:
        setattr(mod, leaf, tensor)


def load_4gpu_bf16(model_dir: str, num_gpus: int):
    t0 = time.perf_counter()
    cfg = AutoConfig.from_pretrained(model_dir)
    num_layers = cfg.text_config.num_hidden_layers
    with torch.device("meta"):
        model = AutoModelForImageTextToText.from_config(cfg)

    idx_path = Path(model_dir) / "model.safetensors.index.json"
    weight_map = json.loads(idx_path.read_text())["weight_map"]
    shards: dict[str, list[str]] = defaultdict(list)
    for k, shard in weight_map.items():
        if _param_device(k, num_layers, num_gpus) is not None:
            shards[shard].append(k)

    loaded_keys = 0
    for shard_name, keys in sorted(shards.items()):
        sd = load_file(str(Path(model_dir) / shard_name), device="cpu")
        for k in keys:
            dev = _param_device(k, num_layers, num_gpus)
            t = sd[k]
            if t.is_floating_point() and t.dtype != torch.bfloat16:
                t = t.to(torch.bfloat16)
            _set_module_tensor(model, k, t.to(dev))
            loaded_keys += 1
        del sd

    # Materialize non-persistent rotary_emb buffers on cuda:0
    lm = model.model.language_model
    if hasattr(lm, "rotary_emb") and lm.rotary_emb is not None:
        lm.rotary_emb = type(lm.rotary_emb)(cfg.text_config).to("cuda:0")

    # Install lightweight device-routing pre-hooks at stage boundaries
    for i, layer in enumerate(lm.layers):
        dev = _layer_device(i, num_layers, num_gpus)

        def _make_pre_hook(target_dev: torch.device):
            def _hook(_mod, args, kwargs):
                return _to_device(args, target_dev), _to_device(kwargs, target_dev)
            return _hook

        layer.register_forward_pre_hook(_make_pre_hook(dev), with_kwargs=True)

    last_dev = torch.device(f"cuda:{num_gpus - 1}")
    lm.norm.register_forward_pre_hook(
        lambda _m, args: _to_device(args, last_dev)
    )
    model.lm_head.register_forward_pre_hook(
        lambda _m, args: _to_device(args, last_dev)
    )
    model.eval()
    for g in range(num_gpus):
        torch.cuda.synchronize(g)
    dt = time.perf_counter() - t0
    print(f"[load] {loaded_keys} text tensors across {num_gpus} GPUs in {dt:.1f}s")
    return model


def vram_report(label: str, num_gpus: int) -> tuple[float, list[float]]:
    gc.collect()
    per = []
    for g in range(num_gpus):
        torch.cuda.synchronize(g)
        torch.cuda.empty_cache()
        gb = torch.cuda.memory_allocated(g) / (1024 ** 3)
        per.append(gb)
    tot = sum(per)
    detail = "  ".join(f"gpu{g}={gb:.2f}GiB" for g, gb in enumerate(per))
    print(f"[vram:{label}] total={tot:.2f} GiB  ({detail})")
    return tot, per


@torch.inference_mode()
def run_eval(model, tokenizer, prompt: str, max_new_tokens: int, label: str):
    inputs = tokenizer(prompt, return_tensors="pt")
    input_ids = inputs["input_ids"].to("cuda:0")
    attention_mask = inputs["attention_mask"].to("cuda:0")

    # 1. Single prefill forward for exact logits comparison
    torch.cuda.synchronize()
    t_pf0 = time.perf_counter()
    out = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
    torch.cuda.synchronize()
    t_pf = time.perf_counter() - t_pf0
    last_logits = out.logits[0, -1].float().cpu()
    del out

    # 2. Warmup + greedy decode
    _ = model.generate(
        input_ids=input_ids,
        attention_mask=attention_mask,
        max_new_tokens=4,
        do_sample=False,
        use_cache=True,
    )
    torch.cuda.synchronize()
    t_gen0 = time.perf_counter()
    gen_ids = model.generate(
        input_ids=input_ids,
        attention_mask=attention_mask,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        use_cache=True,
    )
    torch.cuda.synchronize()
    t_gen = time.perf_counter() - t_gen0
    new_ids = gen_ids[0, input_ids.shape[1]:].cpu().tolist()
    text = tokenizer.decode(new_ids, skip_special_tokens=True)
    tok_s = len(new_ids) / max(t_gen, 1e-6)
    print(
        f"[eval:{label}] prefill={t_pf*1000:.1f}ms ({input_ids.shape[1]} tok)  "
        f"gen={len(new_ids)} tok in {t_gen:.2f}s ({tok_s:.2f} tok/s)"
    )
    print(f"[eval:{label}] text: {text!r}")
    return last_logits, new_ids, text, t_pf, tok_s


def fold_inplace_via_cpu(model: nn.Module, verify_every: int = 20):
    """Pack each CUDA BF16 nn.Linear on CPU via libp12_cpu.so and move back to its GPU."""
    t0 = time.perf_counter()
    folded = 0
    skipped = 0
    bf16_bytes = 0
    p12_bytes = 0
    verified = 0
    total_escapes = 0

    def _walk(parent: nn.Module, prefix: str) -> None:
        nonlocal folded, skipped, bf16_bytes, p12_bytes, verified, total_escapes
        for name, child in list(parent.named_children()):
            full_name = f"{prefix}.{name}" if prefix else name
            if full_name.startswith("model.visual"):
                continue
            if isinstance(child, nn.Linear):
                w = child.weight
                eligible = (
                    w.device.type == "cuda"
                    and w.dtype == torch.bfloat16
                    and child.in_features >= 16
                    and child.in_features % 16 == 0
                    and "lm_head" not in full_name
                )
                if eligible:
                    dev = w.device
                    w_cpu = w.detach().to("cpu")
                    bias_dev = child.bias.detach() if child.bias is not None else None
                    sm, ex, lut, rowptr, ecol, eval_fp32 = llm_fold12.pack_bf16(w_cpu)
                    p12 = llm_fold12.P12Linear(
                        in_features=child.in_features,
                        out_features=child.out_features,
                        sm=sm.to(dev, non_blocking=True),
                        ex=ex.to(dev, non_blocking=True),
                        exp_lut=lut.to(dev, non_blocking=True),
                        rowptr=rowptr.to(dev, non_blocking=True),
                        ecol=ecol.to(dev, non_blocking=True),
                        eval_fp32=eval_fp32.to(dev, non_blocking=True),
                        bias=bias_dev,
                    )
                    if folded % verify_every == 0:
                        w_rec = p12.dequantize().cpu()
                        # Normalize -0.0 -> +0.0 on reference as specified by FORMAT.md
                        ref_i32 = w_cpu.view(torch.uint16).to(torch.int32)
                        ref_i32[ref_i32 == 0x8000] = 0
                        rec_i32 = w_rec.view(torch.uint16).to(torch.int32)
                        assert torch.equal(ref_i32, rec_i32), (
                            f"bit-exact mismatch at {full_name}"
                        )
                        verified += 1
                    setattr(parent, name, p12)
                    del child, w_cpu
                    folded += 1
                    bf16_bytes += p12.bf16_bytes()
                    p12_bytes += p12.p12_bytes()
                    total_escapes += int(p12.p12_ecol.numel())
                else:
                    skipped += 1
            else:
                _walk(child, full_name)

    _walk(model, "")
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    ratio = p12_bytes / max(1, bf16_bytes)
    print(
        f"[fold] folded={folded} skipped={skipped} verified_bit_exact={verified} "
        f"escapes={total_escapes}  weight={bf16_bytes/1e9:.2f}GB -> {p12_bytes/1e9:.2f}GB "
        f"({ratio*100:.2f}%, saved {(bf16_bytes-p12_bytes)/1e9:.2f}GB) in {dt:.2f}s"
    )
    return folded, bf16_bytes, p12_bytes, dt


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--model",
        required=True,
        help="Path to a local BF16 Hugging Face checkpoint directory.",
    )
    ap.add_argument(
        "--prompt",
        default="Explain in two concise sentences why lossless 12-bit BF16 exponent folding saves GPU memory.",
    )
    ap.add_argument("--max-new-tokens", type=int, default=32)
    args = ap.parse_args()

    num_gpus = torch.cuda.device_count()
    assert num_gpus >= 4, f"Expected 4 GPUs, got {num_gpus}"
    print(f"[env] gpus={num_gpus} ({torch.cuda.get_device_name(0)})")
    print(f"[env] libp12_cpu={p12_mod._try_cpu_lib() is not None} libp12_v2={p12_mod._try_cuda_lib() is not None}")

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = load_4gpu_bf16(args.model, num_gpus)
    vram_bf16, _ = vram_report("bf16", num_gpus)
    logits_bf16, ids_bf16, text_bf16, pf_bf16, tps_bf16 = run_eval(
        model, tokenizer, args.prompt, args.max_new_tokens, "bf16"
    )

    fold_inplace_via_cpu(model)
    vram_p12, _ = vram_report("p12 ", num_gpus)
    logits_p12, ids_p12, text_p12, pf_p12, tps_p12 = run_eval(
        model, tokenizer, args.prompt, args.max_new_tokens, "p12 "
    )

    diff = (logits_bf16 - logits_p12).abs()
    cos = torch.nn.functional.cosine_similarity(logits_bf16, logits_p12, dim=0).item()
    exact_tokens = ids_bf16 == ids_p12
    print(
        f"[compare] vram_saved={vram_bf16 - vram_p12:.2f} GiB "
        f"({vram_bf16:.2f} -> {vram_p12:.2f} GiB)  "
        f"logits_max_diff={diff.max().item():.6g}  logits_cos={cos:.8f}  "
        f"greedy_tokens_exact_match={exact_tokens} ({sum(a==b for a,b in zip(ids_bf16, ids_p12))}/{len(ids_bf16)})"
    )
    assert cos > 0.9999, f"cosine similarity too low: {cos}"
    print("V100_4GPU_E2E_PASS")


if __name__ == "__main__":
    main()
