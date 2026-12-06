#!/usr/bin/env python3
"""Benchmark short and long-context cold prefill, decode, and needle recall.

- Any target length (e.g. ``12K,18.2K,24.2K,40K,42.2K,80K,85K,89.0K,176.6K`` or raw
  token counts like ``35000``) is supported without hard-coded tokenizer assumptions:
  repetition counts are derived dynamically from two tiny calibration probes
  (``0`` and ``20`` reps, ``max_tokens=1``) using the server's ``usage.prompt_tokens``.
- Each run uses a unique prefix nonce so prefix caching cannot inflate prefill speed,
  and checks ``usage.prompt_tokens_details.cached_tokens == 0`` (cold prefill).
- Decode speed is always defined as post-TTFT generation throughput:
  ``(completion_tokens - 1) / (t_end - t_first_token)`` (excluding prompt prefill).
- Needle PASS is a coarse long-context recall check; numerical quality / non-degradation
  is verified separately via PPL/NLL (``tools/repro/ppl_check.py``).
"""
import argparse
import json
import re
import statistics
import sys
import time
import urllib.request
import uuid

BASE_SENTENCE = (
    "The quick brown fox jumps over the lazy dog while observing distributed systems "
    "latency and memory bandwidth across four GPUs. "
)

JA_PROSE_PROMPTS = [
    "夜のダンジョンの野営地を舞台に、2000字の場面を書いて。",
    "大正時代の東京、雨の夜に古書店を訪れた女学生と店主の会話を中心に、2000字の短編小説を書いてください。",
    "宇宙港の整備士の女性が、引退する老パイロットの最後の飛行を見送る場面を、一人称で2000字ほどで書いてください。",
    "山奥の温泉宿に一人で泊まりに来た作家が、宿の女将の秘密に気づいていく導入部分を、情景描写を多めに2000字で書いてください。",
]


def parse_target_tokens(label: str) -> int:
    s = label.strip().upper()
    m = re.fullmatch(r"([0-9]+(?:\.[0-9]+)?)([KM]?)", s)
    if not m:
        raise ValueError(f"Invalid length specifier: {label!r} (expected e.g. 12K, 89.0K, 176.6K, 35000)")
    val = float(m.group(1))
    unit = m.group(2)
    mult = 1024 if unit == "K" else (1024 * 1024 if unit == "M" else 1)
    return max(1, int(round(val * mult)))


def build_needle_prompt(label: str, nonce: str, needle: str, n_rep: int) -> str:
    half = n_rep // 2
    return (
        f"[cold-run={nonce} ctx={label}] "
        + " ".join(f"[{nonce}:{i}] {BASE_SENTENCE}" for i in range(half))
        + f" [ARCHIVE RECORD {label} REFERENCE ID: {needle}] "
        + " ".join(f"[{nonce}:{i}] {BASE_SENTENCE}" for i in range(half, n_rep))
        + f"\nQuestion: What is the exact ARCHIVE RECORD {label} REFERENCE ID in the text above? State it verbatim first, then explain why memory bandwidth matters."
    )


def run_stream(
    url: str,
    model: str,
    prompt: str,
    max_tokens: int,
    chat: bool = False,
    temperature: float = 0.0,
    extra_body: dict | None = None,
):
    if chat:
        endpoint = f"{url.rstrip('/')}/v1/chat/completions"
        payload = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "temperature": temperature,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
    else:
        endpoint = f"{url.rstrip('/')}/v1/completions"
        payload = {
            "model": model,
            "prompt": prompt,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
    if extra_body:
        payload.update(extra_body)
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


def calibrate_tokens_per_rep(url: str, model: str, chat: bool) -> tuple[float, float]:
    """Measure (base_tokens, tokens_per_rep) dynamically for the served model's tokenizer."""
    n0 = uuid.uuid4().hex[:8]
    p0 = build_needle_prompt("CAL", n0, f"ARCHIVE_REF_CAL_{n0}", 0)
    t0, *_ = run_stream(url, model, p0, max_tokens=1, chat=chat)
    n1 = uuid.uuid4().hex[:8]
    p1 = build_needle_prompt("CAL", n1, f"ARCHIVE_REF_CAL_{n1}", 20)
    t1, *_ = run_stream(url, model, p1, max_tokens=1, chat=chat)
    tok_per_rep = max(1.0, (t1 - t0) / 20.0)
    return float(t0), tok_per_rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--model", default="", help="Served model ID (auto-detected from /v1/models if omitted)")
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
        help="Comma-separated target lengths (e.g. 12K,18.2K,24.2K,40K,80K,85K,89.0K,176.6K or raw ints)",
    )
    ap.add_argument(
        "--ja-prose",
        action="store_true",
        help="Also run the 4 Japanese prose decode prompts (post-TTFT decode definition, max_tokens=1024)",
    )
    args = ap.parse_args()

    model = args.model
    if not model:
        with urllib.request.urlopen(f"{args.url.rstrip('/')}/v1/models", timeout=10) as r:
            model = json.loads(r.read())["data"][0]["id"]

    run_stream(args.url, model, "Hello", max_tokens=16, chat=args.chat)

    short_decs = []
    for r in range(args.runs):
        nonce = uuid.uuid4().hex[:8]
        pt, ct, cached, ttft, pf, dec, _ = run_stream(
            args.url,
            model,
            f"[run={nonce}] Explain virtual memory page tables in detail.",
            max_tokens=args.max_tokens,
            chat=args.chat,
        )
        short_decs.append(dec)
        print(
            f"[short r{r + 1}] prompt={pt:6d} tok (cached={cached}) | "
            f"ttft={ttft:5.2f}s | decode={dec:6.2f} tok/s",
            flush=True,
        )
    if args.runs > 1:
        print(f"[short median] decode={statistics.median(short_decs):6.2f} tok/s", flush=True)

    if args.ja_prose:
        ja_decs = []
        for idx, jp in enumerate(JA_PROSE_PROMPTS):
            nonce = uuid.uuid4().hex[:8]
            pt, ct, cached, ttft, pf, dec, _ = run_stream(
                args.url,
                model,
                f"[{nonce}] {jp}",
                max_tokens=1024,
                chat=True,
                temperature=0.0,
            )
            ja_decs.append(dec)
            print(
                f"[ja-prose #{idx + 1}] prompt={pt:4d} ctok={ct:4d} | "
                f"ttft={ttft:5.2f}s | decode={dec:6.2f} tok/s",
                flush=True,
            )
        print(f"[ja-prose median] decode={statistics.median(ja_decs):6.2f} tok/s", flush=True)

    labels = [x.strip() for x in args.lengths.split(",") if x.strip()]
    base_tok, tok_per_rep = (0.0, 33.0)
    if labels:
        base_tok, tok_per_rep = calibrate_tokens_per_rep(args.url, model, args.chat)
        print(f"[calib] base={base_tok:.0f} tok, tok_per_rep={tok_per_rep:.2f}", flush=True)

    all_pass = True
    for label in labels:
        target_tok = parse_target_tokens(label)
        n_rep = max(1, int(round((target_tok - base_tok) / tok_per_rep)))
        pfs, decs, pts = [], [], []
        for r in range(args.runs):
            nonce = uuid.uuid4().hex[:8]
            needle = f"ARCHIVE_REF_{label}_{nonce}"
            prompt = build_needle_prompt(label, nonce, needle, n_rep)
            pt, ct, cached, ttft, pf, dec, txt = run_stream(
                args.url, model, prompt, max_tokens=args.max_tokens, chat=args.chat
            )
            ok = needle in txt
            cache_ok = args.allow_cached or (cached == 0)
            all_pass = all_pass and ok and cache_ok
            pfs.append(pf)
            decs.append(dec)
            pts.append(pt)
            print(
                f"[{label:6s} r{r + 1}] prompt={pt:6d} tok (cached={cached:5d}) | "
                f"ttft={ttft:6.2f}s (pf={pf:5.0f} tok/s) | "
                f"decode={dec:6.2f} tok/s | needle={'PASS' if ok else 'FAIL'}"
                + ("" if cache_ok else " | CACHE_HIT_ERR"),
                flush=True,
            )
        if args.runs > 1:
            print(
                f"[{label:6s} median] prompt~{int(statistics.median(pts))} | "
                f"pf={statistics.median(pfs):5.0f} tok/s | "
                f"decode={statistics.median(decs):6.2f} tok/s",
                flush=True,
            )
    sys.exit(0 if all_pass else 1)


if __name__ == "__main__":
    main()
