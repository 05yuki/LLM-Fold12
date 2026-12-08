#!/usr/bin/env python3
"""24-piece public-domain NLL evaluator & paired SE/z comparator for vLLM / 1Cat-vLLM.

Scores 24 fixed passages (12 English from Conan Doyle's Sherlock Holmes, 12 Japanese
from Soseki's Kokoro, ~11.5K tokens) via OpenAI-compatible `/v1/completions`
(`echo=True, logprobs=1, max_tokens=1`) and compares two runs with paired per-piece
standard error and z-score.

Usage:
  python3 tools/repro/nll_eval.py score --url http://127.0.0.1:8000 --out p12_kv_on.json
  python3 tools/repro/nll_eval.py compare ref.json cand.json
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
TEXT_DIR = HERE / "nll-text"


def _load_pieces(n_per_lang: int = 12, chars_per_piece: int = 1600) -> list[dict]:
    pieces: list[dict] = []
    for lang, fname in (("en", "en-holmes.txt"), ("ja", "ja-kokoro.txt")):
        text = (TEXT_DIR / fname).read_text(encoding="utf-8")
        # Evenly spaced slices across the full public-domain text
        max_start = max(1, len(text) - chars_per_piece - 1)
        for i in range(n_per_lang):
            pos = int((i * max_start) / max(1, n_per_lang - 1))
            # Snap to next newline when possible for clean paragraph starts
            nl = text.find("\n", pos, pos + 200)
            if nl != -1 and nl + 1 + chars_per_piece <= len(text):
                pos = nl + 1
            chunk = text[pos : pos + chars_per_piece].strip()
            pieces.append({"id": f"{lang}-{i:02d}", "lang": lang, "text": chunk})
    return pieces


def _detect_model(url: str) -> str:
    with urllib.request.urlopen(f"{url.rstrip('/')}/v1/models", timeout=30) as r:
        data = json.loads(r.read().decode("utf-8"))
    return data["data"][0]["id"]


def _score_piece(url: str, model: str, text: str) -> dict:
    payload = {
        "model": model,
        "prompt": text,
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
    with urllib.request.urlopen(req, timeout=180) as r:
        data = json.loads(r.read().decode("utf-8"))
    lp = data["choices"][0]["logprobs"]
    # Drop the first token (no conditioning) and the generated 1 token at the end
    raw_lps = lp["token_logprobs"][1:-1]
    lps = [float(v) for v in raw_lps if v is not None and math.isfinite(v)]
    n = len(lps)
    if n == 0:
        raise RuntimeError("No valid prompt token_logprobs returned by server")
    return {"n_tokens": n, "nll_sum": -sum(lps), "mean_nll": -sum(lps) / n}


def compare_records(ref: dict, cand: dict) -> dict:
    ref_map = {p["id"]: p for p in ref["pieces"]}
    cand_map = {p["id"]: p for p in cand["pieces"]}
    common = sorted(set(ref_map) & set(cand_map))
    if not common:
        raise ValueError("No overlapping piece IDs between ref and cand")
    diffs = []
    tot_tok_ref = tot_nll_ref = 0.0
    tot_tok_cand = tot_nll_cand = 0.0
    for pid in common:
        rp, cp = ref_map[pid], cand_map[pid]
        diffs.append(cp["mean_nll"] - rp["mean_nll"])
        tot_tok_ref += rp["n_tokens"]
        tot_nll_ref += rp["nll_sum"]
        tot_tok_cand += cp["n_tokens"]
        tot_nll_cand += cp["nll_sum"]
    ref_mean = tot_nll_ref / tot_tok_ref
    cand_mean = tot_nll_cand / tot_tok_cand
    delta = cand_mean - ref_mean
    mean_piece_diff = statistics.mean(diffs)
    se = (statistics.stdev(diffs) / math.sqrt(len(diffs))) if len(diffs) > 1 else 0.0
    z = (mean_piece_diff / se) if se > 0 else 0.0
    return {
        "n_pieces": len(common),
        "n_tokens": int(tot_tok_cand),
        "ref_mean_nll": ref_mean,
        "cand_mean_nll": cand_mean,
        "delta_nll": delta,
        "piece_mean_delta": mean_piece_diff,
        "se": se,
        "z": z,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    sp_s = sub.add_parser("score")
    sp_s.add_argument("--url", default="http://127.0.0.1:8000")
    sp_s.add_argument("--model", default=None)
    sp_s.add_argument("--out", required=True)

    sp_c = sub.add_parser("compare")
    sp_c.add_argument("ref")
    sp_c.add_argument("cand")

    args = ap.parse_args()
    if args.cmd == "score":
        model = args.model or _detect_model(args.url)
        pieces = _load_pieces()
        results = []
        tot_tok = 0
        tot_nll = 0.0
        for pc in pieces:
            r = _score_piece(args.url, model, pc["text"])
            r["id"] = pc["id"]
            r["lang"] = pc["lang"]
            results.append(r)
            tot_tok += r["n_tokens"]
            tot_nll += r["nll_sum"]
        mean_nll = tot_nll / tot_tok
        out = {"model": model, "n_pieces": len(results), "n_tokens": tot_tok, "mean_nll": mean_nll, "pieces": results}
        Path(args.out).write_text(json.dumps(out, indent=2), encoding="utf-8")
        print(f"scored {tot_tok} tokens in {len(results)} pieces, mean NLL {mean_nll:.4f} (PPL {math.exp(mean_nll):.4f})")
        return 0

    ref = json.loads(Path(args.ref).read_text(encoding="utf-8"))
    cand = json.loads(Path(args.cand).read_text(encoding="utf-8"))
    cmp = compare_records(ref, cand)
    print(
        f"ref={cmp['ref_mean_nll']:.4f} cand={cmp['cand_mean_nll']:.4f} "
        f"delta={cmp['delta_nll']:+.4f} nats (piece_delta={cmp['piece_mean_delta']:+.4f}, "
        f"SE={cmp['se']:.4f}, z={cmp['z']:+.2f}, n={cmp['n_pieces']} pieces / {cmp['n_tokens']} tok)"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
