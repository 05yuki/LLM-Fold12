#!/usr/bin/env python3
"""Benchmark short and long-context (12K/40K/85K/128K) cold prefill, decode, and needle recall.

Each length uses a unique per-run prefix nonce so prefix caching cannot inflate prefill speed,
and checks `usage.prompt_tokens_details.cached_tokens` to verify cold prefill (cached=0).
"""
import argparse
import json
import statistics
import sys
import time
import urllib.request
import uuid


def run_stream(url: str, model: str, prompt: str, max_tokens: int, chat: bool = False):
    if chat:
        endpoint = f"{url.rstrip('/')}/v1/chat/completions"
        payload = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
    else:
        endpoint = f"{url.rstrip('/')}/v1/completions"
        payload = {
            "model": model,
            "prompt": prompt,
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
    body = json.dumps(payload).encode()
    req = urllib.request.Request(
        endpoint,
        data=body,
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    t_first = None
    usage = None
    parts = []
    with urllib.request.urlopen(req, timeout=600) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data: "):
                continue
            payload_str = line[6:]
            if payload_str == "[DONE]":
                break
            obj = json.loads(payload_str)
            if obj.get("choices"):
                ch = obj["choices"][0]
                if chat:
                    delta = ch.get("delta") or {}
                    tok = (delta.get("content") or "") + (delta.get("reasoning_content") or "")
                else:
                    tok = ch.get("text") or ""
                if tok:
                    if t_first is None:
                        t_first = time.perf_counter()
                    parts.append(tok)
            if obj.get("usage"):
                usage = obj["usage"]
    t1 = time.perf_counter()
    ptok = usage["prompt_tokens"] if usage else 0
    ctok = usage["completion_tokens"] if usage else len(parts)
    details = (usage or {}).get("prompt_tokens_details") or {}
    cached = int(details.get("cached_tokens") or 0)
    ttft = (t_first - t0) if t_first else (t1 - t0)
    dec_dt = (t1 - t_first) if (t_first and t1 > t_first) else (t1 - t0)
    dec_tps = (ctok - 1) / dec_dt if (ctok > 1 and dec_dt > 0) else ctok / max(dec_dt, 1e-6)
    pf_tps = ptok / max(ttft, 1e-6)
    return ptok, ctok, cached, ttft, pf_tps, dec_tps, "".join(parts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--model", default="gemma-4-31b")
    ap.add_argument("--max-tokens", type=int, default=200)
    ap.add_argument("--runs", type=int, default=1, help="Number of cold runs per length (reports median)")
    ap.add_argument("--allow-cached", action="store_true", help="Do not fail if cached_tokens > 0")
    ap.add_argument(
        "--chat",
        action="store_true",
        help="Use /v1/chat/completions (recommended for instruction-tuned -it models to apply the chat template)",
    )
    ap.add_argument(
        "--lengths",
        default="12K,40K,85K",
        help="Comma-separated lengths from {12K,40K,85K,128K}",
    )
    args = ap.parse_args()

    reps_map = {"12K": 360, "40K": 1200, "85K": 2550, "128K": 3850}
    run_stream(args.url, args.model, "Hello", max_tokens=16, chat=args.chat)

    short_decs = []
    for r in range(args.runs):
        nonce = uuid.uuid4().hex[:8]
        pt, ct, cached, ttft, pf, dec, _ = run_stream(
            args.url,
            args.model,
            f"[run={nonce}] Explain virtual memory page tables in detail.",
            max_tokens=args.max_tokens,
            chat=args.chat,
        )
        short_decs.append(dec)
        print(
            f"[short r{r + 1}] prompt={pt:6d} tok (cached={cached}) | "
            f"ttft={ttft:5.2f}s | decode={dec:5.2f} tok/s",
            flush=True,
        )
    if args.runs > 1:
        print(f"[short median] decode={statistics.median(short_decs):5.2f} tok/s", flush=True)

    base = (
        "The quick brown fox jumps over the lazy dog while observing distributed systems "
        "latency and memory bandwidth across four GPUs. "
    )
    all_pass = True
    for label in [x.strip() for x in args.lengths.split(",") if x.strip()]:
        n_rep = reps_map[label]
        pfs, decs = [], []
        for r in range(args.runs):
            nonce = uuid.uuid4().hex[:8]
            needle = f"SECRET_PASSCODE_{label}_{nonce}"
            half = n_rep // 2
            prompt = (
                f"[cold-run={nonce} ctx={label}] "
                + " ".join(f"[{nonce}:{i}] {base}" for i in range(half))
                + f" IMPORTANT NOTE: The exact secret passcode for {label} is {needle}. Remember it verbatim. "
                + " ".join(f"[{nonce}:{i}] {base}" for i in range(half, n_rep))
                + f"\nQuestion: What is the exact secret passcode for {label}? State it first, then explain why memory bandwidth matters."
            )
            pt, ct, cached, ttft, pf, dec, txt = run_stream(
                args.url, args.model, prompt, max_tokens=args.max_tokens, chat=args.chat
            )
            ok = needle in txt
            cache_ok = args.allow_cached or (cached == 0)
            all_pass = all_pass and ok and cache_ok
            pfs.append(pf)
            decs.append(dec)
            print(
                f"[{label:5s} r{r + 1}] prompt={pt:6d} tok (cached={cached:5d}) | "
                f"ttft={ttft:6.2f}s (pf={pf:4.0f} tok/s) | "
                f"decode={dec:5.2f} tok/s | needle={'PASS' if ok else 'FAIL'}"
                + ("" if cache_ok else " | CACHE_HIT_ERR"),
                flush=True,
            )
        if args.runs > 1:
            print(
                f"[{label:5s} median] pf={statistics.median(pfs):4.0f} tok/s | "
                f"decode={statistics.median(decs):5.2f} tok/s",
                flush=True,
            )
    sys.exit(0 if all_pass else 1)


if __name__ == "__main__":
    main()
