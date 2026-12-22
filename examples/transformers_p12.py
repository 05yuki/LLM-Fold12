#!/usr/bin/env python3
"""Minimal engine-agnostic demo: fold any Hugging Face BF16 model transparently to p12.

Usage:
    python3 examples/transformers_p12.py --model /path/to/hf-bf16-model
"""
from __future__ import annotations

import argparse
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import llm_fold12


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, help="Local HF BF16 model path or repo id")
    parser.add_argument("--prompt", default="The capital of France is")
    parser.add_argument("--max-new-tokens", type=int, default=32)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16).to(device).eval()

    summary = llm_fold12.fold_model(model, exclude=("lm_head",))
    print(
        f"[LLM-Fold12] folded={summary.folded} skipped={summary.skipped} "
        f"BF16={summary.bf16_bytes / 1e9:.2f} GB -> p12={summary.p12_bytes / 1e9:.2f} GB "
        f"({summary.compression_ratio * 100:.1f}%)"
    )

    inputs = tok(args.prompt, return_tensors="pt").to(device)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=args.max_new_tokens, do_sample=False)
    print(tok.decode(out[0], skip_special_tokens=True))


if __name__ == "__main__":
    main()
