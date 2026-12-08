#!/usr/bin/env python3
"""Lightweight RULER-style long-context quality check (MK-NIAH + 5-hop VT).

Tests multi-needle extraction (4 distinct passkeys spread at 10%/35%/65%/90% depth)
and 5-hop variable tracking (VAR_0 -> VAR_1 -> ... -> VAR_4 spread at 15%..85% depth)
over cold prompts (`cached_tokens == 0`) via `/v1/chat/completions`.

Usage:
  python3 tools/repro/ruler_eval.py --url http://127.0.0.1:8000 --lengths 16K,64K
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
import time
import urllib.request

FILLER_SENTENCES = [
    "The coastal observatory logged steady barometric pressure along the eastern ridge throughout the morning shift.",
    "Archive clerks verified the inventory ledgers from the northern warehouse before sealing the quarterly crates.",
    "Botanical surveys recorded three perennial ferns thriving near the limestone spring below the terraced orchard.",
    "Maintenance crews inspected the copper relay switches along the regional rail line prior to the autumn timetable.",
    "Geologists catalogued thin basalt veins running parallel to the dried riverbed west of the quarry.",
    "Harbor pilots updated the tide tables after calibrating the acoustic depth sounders at the outer breakwater.",
]


def _parse_length(spec: str) -> int:
    s = spec.strip().upper()
    if s.endswith("K"):
        return int(float(s[:-1]) * 1024)
    return int(s)


def _detect_model(url: str) -> str:
    with urllib.request.urlopen(f"{url.rstrip('/')}/v1/models", timeout=30) as r:
        data = json.loads(r.read().decode("utf-8"))
    return data["data"][0]["id"]


def _build_filler_lines(n_lines: int, seed: int) -> list[str]:
    rng = random.Random(seed)
    lines = []
    for i in range(n_lines):
        base = FILLER_SENTENCES[i % len(FILLER_SENTENCES)]
        tag = f"[REC-{seed:03d}-{i:05d}-{rng.randint(1000,9999)}]"
        lines.append(f"{tag} {base}")
    return lines


def build_mk_niah_prompt(target_tokens: int, seed: int = 101, tok_per_line: float = 36.0) -> tuple[str, dict[str, str]]:
    """4 distinct passkeys hidden at 10%, 35%, 65%, 90% depth."""
    rng = random.Random(seed)
    n_lines = max(40, int((target_tokens - 250) / max(8.0, tok_per_line)))
    lines = _build_filler_lines(n_lines, seed)
    keys = ["ALPHA", "BRAVO", "CHARLIE", "DELTA"]
    answers = {k: f"{rng.randint(100000, 999999)}" for k in keys}
    depths = [0.10, 0.35, 0.65, 0.90]
    for k, d in zip(keys, depths):
        idx = max(1, min(len(lines) - 1, int(len(lines) * d)))
        lines.insert(idx, f"CRITICAL RECORD: The secret passkey for codename {k} is {answers[k]}.")
    body = "\n".join(lines)
    prompt = (
        "Read the following log carefully and extract all four secret passkeys.\n\n"
        f"{body}\n\n"
        "List the exact 6-digit passkeys for ALPHA, BRAVO, CHARLIE, and DELTA in the format "
        "`ALPHA=<num> BRAVO=<num> CHARLIE=<num> DELTA=<num>`."
    )
    return prompt, answers


def build_vt_prompt(target_tokens: int, seed: int = 202, tok_per_line: float = 36.0) -> tuple[str, str]:
    """5-hop variable tracking chain spread across 15%..85% depth."""
    rng = random.Random(seed)
    n_lines = max(40, int((target_tokens - 250) / max(8.0, tok_per_line)))
    lines = _build_filler_lines(n_lines, seed)
    val = str(rng.randint(100000, 999999))
    vars_chain = ["X_ORIGIN", "X_STAGE1", "X_STAGE2", "X_STAGE3", "X_FINAL"]
    stmts = [f"ASSIGNMENT: Set {vars_chain[0]} = {val}."]
    for i in range(1, len(vars_chain)):
        stmts.append(f"ASSIGNMENT: Copy {vars_chain[i]} = {vars_chain[i - 1]}.")
    depths = [0.15, 0.32, 0.50, 0.68, 0.85]
    # Insert in reverse order so indices stay monotonic
    for stmt, d in reversed(list(zip(stmts, depths))):
        idx = max(1, min(len(lines) - 1, int(len(lines) * d)))
        lines.insert(idx, stmt)
    body = "\n".join(lines)
    prompt = (
        "Read the following log carefully and track the variable assignments.\n\n"
        f"{body}\n\n"
        f"What is the exact integer value of {vars_chain[-1]}? Answer concisely with `{vars_chain[-1]}=<number>`."
    )
    return prompt, val


def _call_chat(url: str, model: str, prompt: str, max_tokens: int = 256) -> dict:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
    }
    req = urllib.request.Request(
        f"{url.rstrip('/')}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=600) as r:
        data = json.loads(r.read().decode("utf-8"))
    dt = time.perf_counter() - t0
    msg = data["choices"][0]["message"]
    text = (msg.get("content") or "") + "\n" + (msg.get("reasoning") or msg.get("reasoning_content") or "")
    usage = data.get("usage", {})
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0) or 0
    return {
        "prompt_tokens": usage.get("prompt_tokens", 0),
        "completion_tokens": usage.get("completion_tokens", 0),
        "cached_tokens": cached,
        "elapsed_s": dt,
        "text": text,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--model", default=None)
    ap.add_argument("--lengths", default="16K,64K")
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    model = args.model or _detect_model(args.url)
    lengths = [_parse_length(x) for x in args.lengths.split(",") if x.strip()]
    rows = []
    all_pass = True

    # Calibrate exact tokens/line for the served tokenizer
    cal_a = _call_chat(args.url, model, "\n".join(_build_filler_lines(10, 999)), max_tokens=1)["prompt_tokens"]
    cal_b = _call_chat(args.url, model, "\n".join(_build_filler_lines(50, 998)), max_tokens=1)["prompt_tokens"]
    tok_per_line = max(8.0, (cal_b - cal_a) / 40.0)
    print(f"[calib] tok_per_line={tok_per_line:.2f}", flush=True)

    for idx, tgt in enumerate(lengths):
        # 1. MK-NIAH (4 keys)
        p_mk, ans_mk = build_mk_niah_prompt(tgt, seed=101 + idx * 17, tok_per_line=tok_per_line)
        r_mk = _call_chat(args.url, model, p_mk, max_tokens=args.max_tokens)
        hits = sum(1 for v in ans_mk.values() if v in r_mk["text"])
        ok_mk = hits == len(ans_mk)
        all_pass = all_pass and ok_mk
        print(
            f"[MK-NIAH target={tgt:6d}] prompt={r_mk['prompt_tokens']:6d} (cached={r_mk['cached_tokens']}) "
            f"| {r_mk['elapsed_s']:5.1f}s | recall={hits}/{len(ans_mk)} {'PASS' if ok_mk else 'FAIL'}",
            flush=True,
        )
        rows.append({"task": "MK-NIAH", "target": tgt, "prompt_tokens": r_mk["prompt_tokens"], "cached": r_mk["cached_tokens"], "hits": hits, "total": len(ans_mk), "pass": ok_mk})

        # 2. 5-hop VT
        p_vt, ans_vt = build_vt_prompt(tgt, seed=202 + idx * 23, tok_per_line=tok_per_line)
        r_vt = _call_chat(args.url, model, p_vt, max_tokens=args.max_tokens)
        ok_vt = ans_vt in r_vt["text"]
        all_pass = all_pass and ok_vt
        print(
            f"[VT-5hop target={tgt:6d}] prompt={r_vt['prompt_tokens']:6d} (cached={r_vt['cached_tokens']}) "
            f"| {r_vt['elapsed_s']:5.1f}s | match={'PASS' if ok_vt else 'FAIL'}",
            flush=True,
        )
        rows.append({"task": "VT-5hop", "target": tgt, "prompt_tokens": r_vt["prompt_tokens"], "cached": r_vt["cached_tokens"], "pass": ok_vt})

    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump({"model": model, "all_pass": all_pass, "rows": rows}, f, indent=2)
    print(f"RULER summary ({model}): {'ALL PASS' if all_pass else 'SOME FAILED'} ({sum(1 for r in rows if r['pass'])}/{len(rows)})")
    return 0 if all_pass else 1


if __name__ == "__main__":
    sys.exit(main())
