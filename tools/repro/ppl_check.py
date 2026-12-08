#!/usr/bin/env python3
"""Reproduce the README Quality Check (chat-templated 214-token Gemma 4 assistant turn PPL).

Modes:
  1. Against a live vLLM / 1Cat-vLLM server:
       python3 tools/repro/ppl_check.py --url http://127.0.0.1:8000 --model gemma-4-26b
  2. Against a local Hugging Face BF16 checkpoint on CPU (ground-truth reference):
       python3 tools/repro/ppl_check.py --hf-ref /path/to/gemma-4-26B-A4B-it
"""
import argparse
import json
import math
import time
import urllib.request

CHAT_PROMPT = (
    "<|turn>user\n"
    "Explain why Kahan summation reduces accumulated rounding error from O(n * eps) to O(eps) "
    "for floating-point dot products, and briefly compare FP16 vs BF16 dynamic range.<turn|>\n"
    "<|turn>model\n"
    "<|thought>\n<thought|>"
    "In floating-point arithmetic, naive summation of n numbers accumulates rounding error "
    "proportionally to n * eps in the worst case because each addition truncates low-order bits "
    "when adding a small term to a much larger running sum. Kahan compensated summation maintains "
    "a separate compensation variable c that captures the low-order bits lost during each update "
    "t = s + y; c = (t - s) - y, and folds them back into the next term. As a result, the total "
    "relative error bound drops from O(n * eps) to O(eps + n * eps^2), which is effectively "
    "independent of n for realistic sequence lengths.\n\n"
    "Regarding formats, IEEE-754 FP16 uses 5 exponent bits and 10 mantissa bits (max value 65504), "
    "giving higher relative precision within a narrow range, whereas BF16 uses 8 exponent bits "
    "and 7 mantissa bits (max value ~3.4e38), matching FP32 dynamic range so large transformer "
    "activations and weights do not overflow."
)


def _find_asst_start(tokens: list[str]) -> int:
    for i in range(len(tokens) - 1):
        if tokens[i].strip() == "In" and i > 20 and "floating" in tokens[i + 1]:
            return i
    return 0


def run_server(url: str, model: str, out_json: str | None) -> None:
    payload = {
        "model": model,
        "prompt": CHAT_PROMPT,
        "max_tokens": 1,
        "temperature": 0.0,
        "echo": True,
        "logprobs": 1,
    }
    req = urllib.request.Request(
        f"{url.rstrip('/')}/v1/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=180) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    lp = data["choices"][0]["logprobs"]
    toks = lp["tokens"][1:-1]
    lps = lp["token_logprobs"][1:-1]
    start = _find_asst_start(toks)
    valid_all = [v for v in lps if v is not None]
    all_nll = -sum(valid_all) / len(valid_all)
    asst_lps = [v for v in lps[start:] if v is not None]
    asst_nll = -sum(asst_lps) / len(asst_lps)
    print(f"CHAT all : n={len(lps):3d}  nll={all_nll:.6f}  ppl={math.exp(all_nll):.4f}")
    print(f"CHAT asst: n={len(asst_lps):3d}  nll={asst_nll:.6f}  ppl={math.exp(asst_nll):.4f}")
    if out_json:
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "tokens": toks,
                    "logprobs": lps,
                    "asst_start": start,
                    "all_nll": all_nll,
                    "asst_nll": asst_nll,
                    "asst_ppl": math.exp(asst_nll),
                },
                f,
            )


def run_hf_ref(model_path: str) -> None:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(model_path)
    ids = tok(CHAT_PROMPT, return_tensors="pt")["input_ids"]
    toks = [tok.decode([i]) for i in ids[0].tolist()]
    start = _find_asst_start(toks)
    model = AutoModelForCausalLM.from_pretrained(model_path, dtype=torch.bfloat16)
    model.eval()
    print(f"Loaded BF16 reference on CPU in {time.time() - t0:.1f}s (tokens={ids.shape[1]}, asst_start={start})")

    t1 = time.time()
    with torch.no_grad():
        logits = model(input_ids=ids).logits[0, :-1].float()
        logp = torch.log_softmax(logits, dim=-1)
        target = ids[0, 1:]
        tok_lp = logp[torch.arange(target.numel()), target]
        all_nll = -tok_lp.mean().item()
        asst_lp = tok_lp[start - 1 :]
        asst_nll = -asst_lp.mean().item()
    print(f"HF BF16 REF all : n={target.numel():3d}  nll={all_nll:.6f}  ppl={math.exp(all_nll):.4f}")
    print(
        f"HF BF16 REF asst: n={asst_lp.numel():3d}  nll={asst_nll:.6f}  ppl={math.exp(asst_nll):.4f} "
        f"(fwd {time.time() - t1:.1f}s)"
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="", help="vLLM server URL (e.g. http://127.0.0.1:8000)")
    ap.add_argument("--model", default="gemma-4-26b", help="Served model name")
    ap.add_argument("--out-json", default="", help="Optional path to save per-token logprobs JSON")
    ap.add_argument("--hf-ref", default="", help="Path to local HF BF16 checkpoint for CPU reference")
    args = ap.parse_args()
    if args.hf_ref:
        run_hf_ref(args.hf_ref)
    elif args.url:
        run_server(args.url, args.model, args.out_json or None)
    else:
        ap.error("Specify either --url (server) or --hf-ref (local HF BF16 CPU reference).")


if __name__ == "__main__":
    main()
