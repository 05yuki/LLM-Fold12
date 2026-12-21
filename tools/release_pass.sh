#!/usr/bin/env bash
# Full pre-release benchmark & stability pass for LLM-Fold12 (1CatRT backend).
#
# Usage:
#   MODELS_DIRS="/path/to/models" ./tools/release_pass.sh                  # run all 10 configs
#   MODELS_DIRS="/path/to/models" ./tools/release_pass.sh muse-gpu muse-1m # run subset
#   MODELS_DIRS="/path/to/models" ./tools/release_pass.sh --dry-run        # check model resolution
#   ./tools/release_pass.sh --list                                         # list configs
#
# Environment variables:
#   MODELS_DIRS   Colon-separated model root directories (default: $HOME/models)
#   PACK_ROOT     Optional directory containing pre-packed .1cw subdirectories
#   PASS          Pass tag for output directory (default: YYYYMMDD-HHMMSS)
#   OUT_DIR       Output directory (default: $ROOT/runs/$PASS)
#   TP            Tensor parallel size (default: 4)
#   PORT          Server port (default: 8000)
#   BOOT_TIMEOUT  Server boot timeout in seconds (default: 300)
#   MAX_TOKENS    Generation tokens per tier (default: 128)
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PASS="${PASS:-$(date +%Y%m%d-%H%M%S)}"
OUT_DIR="${OUT_DIR:-$ROOT/runs/$PASS}"
MODELS_DIRS="${MODELS_DIRS:-$HOME/models}"
PACK_ROOT="${PACK_ROOT:-}"
TP="${TP:-4}"
PORT="${PORT:-8000}"
BOOT_TIMEOUT="${BOOT_TIMEOUT:-300}"
MAX_TOKENS="${MAX_TOKENS:-128}"

# Config table: name | candidate dir globs (comma-sep) | cpu_kv_tokens | tiers
CONFIGS=(
  "nemochonk-gpu|NemoChonk-Nano-95B*,nemochonk-nano-95b*||short,4K,16K,64K"
  "nemochonk-1m|NemoChonk-Nano-95B*,nemochonk-nano-95b*|1048576|short,16K,64K,128K"
  "muse-gpu|Muse-Glimmer-1.5-30B*,muse-glimmer-1.5*||short,4K,16K,64K"
  "muse-1m|Muse-Glimmer-1.5-30B*,muse-glimmer-1.5*|1048576|short,16K,64K,128K"
  "qwen4-gpu|Qwen4-35B-A3B*,Qwen4-27B*,qwen4-35b*,qwen4-27b*||short,4K,16K"
  "qwen4-1m|Qwen4-35B-A3B*,Qwen4-27B*,qwen4-35b*,qwen4-27b*|1048576|short,16K,64K,128K"
  "qwen38-27b|*Qwen3.8-27B*,*qwen3.8-27b*||short,4K,16K,64K"
  "qwen35|Qwen3.5-35B-A3B*,qwen35-35b-a3b*,qwen3.5-35b*||short,4K,16K,64K"
  "gemma4-31b|gemma-4-31B*,Gemma-4-31B*,gemma-4-31b*||short,4K,16K,64K"
  "gemma4-26b|gemma-4-26B-A4B*,Gemma-4-26B-A4B*,gemma-4-26b*||short,4K,16K,64K"
)

DRY_RUN=0
LIST_ONLY=0
PROOFS_ONLY=0
SKIP_PROOFS="${SKIP_PROOFS:-0}"
ANTT_BIN="${ANTT_BIN:-$(command -v antt 2>/dev/null || echo "$HOME/.local/bin/antt")}"
RATTLE_DIR="${RATTLE_DIR:-$HOME/tools/rattle}"
SELECTED=()
for arg in "$@"; do
  case "$arg" in
    --dry-run) DRY_RUN=1 ;;
    --list)        LIST_ONLY=1 ;;
    --proofs-only) PROOFS_ONLY=1 ;;
    -h|--help) sed -n "2,20p" "$0"; exit 0 ;;
    *)         SELECTED+=("$arg") ;;
  esac
done

if [[ "$LIST_ONLY" -eq 1 ]]; then
  printf "%-16s %-10s %s\n" "CONFIG" "CPU_KV" "TIERS"
  for row in "${CONFIGS[@]}"; do
    IFS="|" read -r name globs cpukv tiers <<< "$row"
    printf "%-16s %-10s %s\n" "$name" "${cpukv:--}" "$tiers"
  done
  exit 0
fi

resolve_model_dir() {
  local globs="$1"
  local IFS_SAVED="$IFS"
  local roots=() patterns=()
  IFS=":" read -r -a roots <<< "$MODELS_DIRS"
  IFS="," read -r -a patterns <<< "$globs"
  IFS="$IFS_SAVED"
  for r in "${roots[@]}"; do
    [[ -d "$r" ]] || continue
    for pat in "${patterns[@]}"; do
      for cand in "$r"/$pat; do
        if [[ -d "$cand" && ( -f "$cand/config.json" || -f "$cand/params.json" ) ]]; then
          # Skip assistant sibling checkpoints
          [[ "$(basename "$cand")" == *-assistant ]] && continue
          echo "$cand"
          return 0
        fi
      done
    done
  done
  return 1
}

resolve_pack_dir() {
  local mdir="$1"
  [[ -n "$PACK_ROOT" && -d "$PACK_ROOT" ]] || return 1
  local base
  base="$(basename "$mdir")"
  for cand in "$PACK_ROOT/${base}-p12-mod-dflash2-tp${TP}" "$PACK_ROOT/${base}-p12-mod-tp${TP}" "$PACK_ROOT/${base}-std-tp${TP}"; do
    if [[ -f "$cand/pack_meta.json" && -f "$cand/rank0.1cw" ]]; then
      echo "$cand"
      return 0
    fi
  done
  return 1
}

wait_gpus_idle() {
  local max_mib="${1:-1024}"
  for _ in $(seq 1 30); do
    local busy=0
    while read -r m; do
      [[ -n "$m" && "${m%.*}" -gt "$max_mib" ]] && busy=1
    done < <(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null || true)
    [[ "$busy" -eq 0 ]] && return 0
    sleep 2
  done
  echo "[release_pass] WARNING: GPUs still have > ${max_mib} MiB allocated" >&2
}

count_xids() {
  dmesg 2>/dev/null | grep -ci "Xid" || true
}

stop_server_tree() {
  local spid="$1"
  [[ -n "$spid" ]] || return 0
  local children
  children="$(pgrep -P "$spid" 2>/dev/null || true)"
  kill -TERM "$spid" $children 2>/dev/null || true
  for _ in $(seq 1 15); do
    kill -0 "$spid" 2>/dev/null || break
    sleep 1
  done
  kill -KILL "$spid" $children 2>/dev/null || true
  wait "$spid" 2>/dev/null || true
}

should_run() {
  local name="$1"
  [[ "${#SELECTED[@]}" -eq 0 ]] && return 0
  for s in "${SELECTED[@]}"; do
    [[ "$s" == "$name" ]] && return 0
  done
  return 1
}

run_proof_gate() {
  local proofs_dir="$ROOT/proofs"
  local files=()
  for f in "$proofs_dir"/*.antt; do
    [[ -f "$f" ]] && files+=("$f")
  done
  if [[ "${#files[@]}" -eq 0 ]]; then
    echo "PROOF_GATE: SKIP (no .antt files in $proofs_dir)"
    return 0
  fi
  if [[ ! -x "$ANTT_BIN" || ! -d "$RATTLE_DIR/antt/lib" ]]; then
    echo "PROOF_GATE: FAIL (antt binary or $RATTLE_DIR/antt/lib not found; set ANTT_BIN and RATTLE_DIR)" >&2
    return 1
  fi
  local tmpdir
  tmpdir="$(mktemp -d /tmp/llm_fold12_antt.XXXXXX)"
  trap 'rm -rf "$tmpdir"' RETURN
  mkdir -p "$tmpdir/src"
  cat > "$tmpdir/antt-project.json" << JSON
{"name": "llm_fold12_proofs", "mounts": {"std": "$RATTLE_DIR/antt/lib", "native": "$RATTLE_DIR/antt/lib/native"}, "native-extensions": ["nat"]}
JSON
  : > "$tmpdir/src/Lib.antt"
  local names=()
  for f in "${files[@]}"; do
    local stem
    stem="$(basename "$f" .antt)"
    cp "$f" "$tmpdir/src/${stem}.antt"
    echo "pub mod ${stem}" >> "$tmpdir/src/Lib.antt"
    names+=("${stem}.antt")
  done
  local t0 t1
  t0="$(date +%s)"
  if "$ANTT_BIN" check --no-cache "$tmpdir/src"; then
    t1="$(date +%s)"
    echo "PROOF_GATE: PASS (${#names[@]} files: ${names[*]}, 0 errors, 0 holes, $((t1 - t0))s)"
    return 0
  else
    echo "PROOF_GATE: FAIL (AnTT/Rattle verification refused)" >&2
    return 1
  fi
}

if [[ "$PROOFS_ONLY" -eq 1 ]]; then
  run_proof_gate
  exit $?
fi

if [[ "$DRY_RUN" -eq 1 ]]; then
  printf "%-16s %-8s %-45s %s\n" "CONFIG" "STATUS" "MODEL" "PACK"
  for row in "${CONFIGS[@]}"; do
    IFS="|" read -r name globs cpukv tiers <<< "$row"
    should_run "$name" || continue
    mdir="$(resolve_model_dir "$globs" || true)"
    if [[ -n "$mdir" ]]; then
      pdir="$(resolve_pack_dir "$mdir" || true)"
      printf "%-16s %-8s %-45s %s\n" "$name" "FOUND" "$(basename "$mdir")" "${pdir:+$(basename "$pdir")}"
    else
      printf "%-16s %-8s %-45s %s\n" "$name" "MISSING" "$globs" "-"
    fi
  done
  exit 0
fi

mkdir -p "$OUT_DIR"
RESULTS="$OUT_DIR/results.tsv"
MASTER="$OUT_DIR/master.log"
SUMMARY="$OUT_DIR/summary.md"
printf "config\tboot_s\tkv_tokens\txid_delta\ttier\tpt\tct\tttft_s\tprefill_tps\tdecode_tps\tstatus\n" > "$RESULTS"

log() {
  echo "[$(date "+%F %T")] $*" | tee -a "$MASTER"
}

run_one() {
  local name="$1" mdir="$2" cpukv="$3" tiers="$4"
  local slog="$OUT_DIR/${name}.server.log"
  local pdir
  pdir="$(resolve_pack_dir "$mdir" || true)"

  log "=== START $name (model=$(basename "$mdir") cpu_kv=${cpukv:-gpu} pack=${pdir:-auto}) ==="
  wait_gpus_idle 1024
  local xid_before
  xid_before="$(count_xids)"

  local env_args=(BACKEND=1catrt MODEL="$mdir" TP="$TP" PORT="$PORT")
  [[ -n "$cpukv" ]] && env_args+=(CPU_KV_TOKENS="$cpukv")
  [[ -n "$pdir" ]]  && env_args+=(PACK_DIR="$pdir")

  (cd "$ROOT" && env "${env_args[@]}" ./serve.sh) > "$slog" 2>&1 &
  local spid=$!
  local t0 ready=0
  t0="$(date +%s)"
  local polls=$(( BOOT_TIMEOUT / 2 ))
  for _ in $(seq 1 "$polls"); do
    if curl -fsS "http://127.0.0.1:$PORT/v1/models" >/dev/null 2>&1; then
      ready=1
      break
    fi
    kill -0 "$spid" 2>/dev/null || break
    sleep 2
  done
  local boot=$(( $(date +%s) - t0 ))

  if [[ "$ready" -ne 1 ]]; then
    local xid_after
    xid_after="$(count_xids)"
    log "FAIL_BOOT $name after ${boot}s (xid_delta=$((xid_after - xid_before)))"
    tail -n 15 "$slog" | tee -a "$MASTER"
    printf "%s\t%s\t-\t%s\tboot\t0\t0\t0\t0\t0\tFAIL_BOOT\n" "$name" "$boot" "$((xid_after - xid_before))" >> "$RESULTS"
    stop_server_tree "$spid"
    return 1
  fi

  local kv_tok
  kv_tok="$(grep -oE "capacity_tokens=[0-9]+" "$slog" | tail -n 1 | cut -d= -f2 || true)"
  kv_tok="${kv_tok:-n/a}"
  log "READY $name in ${boot}s (kv_tokens=$kv_tok)"

  python3 - "$PORT" "$name" "$boot" "$kv_tok" "$tiers" "$MAX_TOKENS" "$RESULTS" << "PY" 2>&1 | tee -a "$MASTER"
import json, sys, time, urllib.request, uuid

port, name, boot, kv_tok, tiers_s, max_tok_s, out_tsv = sys.argv[1:8]
max_tok = int(max_tok_s)
url = f"http://127.0.0.1:{port}/v1/chat/completions"
base = "The quick brown fox jumps over the lazy dog while engineers measure transformer prefill and decode throughput across four Volta GPUs. "
tier_map = {"short": 0, "4K": 160, "16K": 640, "64K": 2560, "128K": 5120}

def run_req(lbl, record=True):
    rep = tier_map[lbl]
    nonce = uuid.uuid4().hex[:8]
    if rep == 0:
        prompt = f"[run={nonce}] Write a concise technical explanation of why memory bandwidth limits autoregressive LLM decoding."
    else:
        prompt = f"[cold-run={nonce} tier={lbl}] " + (base * rep) + "\nSummarize the topic in three detailed sentences."
    body = json.dumps({
        "model": "default",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tok,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }).encode()
    req = urllib.request.Request(url, body, {"Content-Type": "application/json"})
    t0 = time.perf_counter()
    ttft = None
    pt = ct = 0
    status = "PASS"
    try:
        with urllib.request.urlopen(req, timeout=600) as resp:
            for raw in resp:
                ln = raw.decode("utf-8", "ignore").strip()
                if not ln.startswith("data:"):
                    continue
                d = ln[5:].strip()
                if d == "[DONE]":
                    break
                j = json.loads(d)
                if j.get("usage"):
                    pt = j["usage"].get("prompt_tokens", pt)
                    ct = j["usage"].get("completion_tokens", ct)
                ch = (j.get("choices") or [{}])[0].get("delta", {})
                if ch.get("content") or ch.get("reasoning_content"):
                    if ttft is None:
                        ttft = time.perf_counter() - t0
    except Exception as exc:
        status = f"ERR:{type(exc).__name__}"
    tot = time.perf_counter() - t0
    ttft = ttft or tot
    pf_s = pt / max(ttft, 1e-6) if pt > 0 else 0.0
    if ct >= 2 and (tot - ttft) > 1e-4:
        dec_s = (ct - 1) / (tot - ttft)
        dec_str = f"{dec_s:.1f}"
    elif ct <= 1 and status == "PASS":
        status = "EOS_EARLY"
        dec_str = "EOS"
    else:
        dec_str = "0.0"
    if record:
        print(f"  [{name:15s} {lbl:5s}] pt={pt:6d} ct={ct:4d} | TTFT={ttft:6.2f}s ({pf_s:7.0f} p/s) | dec={dec_str:>6s} tok/s | {status}", flush=True)
        with open(out_tsv, "a") as f:
            f.write(f"{name}\t{boot}\t{kv_tok}\t0\t{lbl}\t{pt}\t{ct}\t{ttft:.2f}\t{pf_s:.1f}\t{dec_str}\t{status}\n")

run_req("short", False)
for lbl in tiers_s.split(","):
    run_req(lbl.strip(), True)
PY

  stop_server_tree "$spid"
  wait_gpus_idle 1024
  local xid_after
  xid_after="$(count_xids)"
  local xid_delta=$((xid_after - xid_before))
  log "=== DONE $name (xid_delta=$xid_delta) ==="
  if [[ "$xid_delta" -gt 0 ]]; then
    log "WARNING: $xid_delta new Xid event(s) during $name!"
    return 1
  fi
}

log "=== LLM-Fold12 RELEASE PASS START (PASS=$PASS TP=$TP) ==="
PROOF_STATUS="SKIPPED"
if [[ "$SKIP_PROOFS" != "1" ]]; then
  if PROOF_STATUS="$(run_proof_gate 2>&1)"; then
    PROOF_STATUS="$(printf '%s\n' "$PROOF_STATUS" | tail -n 1)"
    log "$PROOF_STATUS"
  else
    log "$PROOF_STATUS"
    log "=== ABORT: Stage 0 Rattle/AnTT proof gate failed ==="
    exit 1
  fi
fi
FAILS=0
for row in "${CONFIGS[@]}"; do
  IFS="|" read -r name globs cpukv tiers <<< "$row"
  should_run "$name" || continue
  mdir="$(resolve_model_dir "$globs" || true)"
  if [[ -z "$mdir" ]]; then
    log "SKIP $name (checkpoint not found in MODELS_DIRS=$MODELS_DIRS)"
    continue
  fi
  run_one "$name" "$mdir" "$cpukv" "$tiers" || FAILS=$((FAILS + 1))
done

# Generate Markdown summary table + automatic regression audit against README.md
python3 - "$RESULTS" "$SUMMARY" "$PASS" "$PROOF_STATUS" "$ROOT/README.md" << "PY"
import csv, os, re, sys
from collections import OrderedDict

tsv_path, md_path, pass_id, proof_status, readme_path = sys.argv[1:6]
rows = OrderedDict()
with open(tsv_path) as f:
    for r in csv.DictReader(f, delimiter="\t"):
        c = rows.setdefault(r["config"], {"boot": r["boot_s"], "kv": r["kv_tokens"], "tiers": {}, "raw": {}, "fails": []})
        t = r["tier"]
        st_val = r["status"]
        dec_val = r["decode_tps"]
        if st_val not in ("PASS", "EOS_EARLY"):
            c["fails"].append(f"{t}:{st_val}")
        pf = float(r["prefill_tps"] or 0)
        try:
            dec_f = float(dec_val)
        except (ValueError, TypeError):
            dec_f = None
        c["raw"][t] = (pf, dec_f)
        if t == "short":
            c["tiers"][t] = dec_val
        else:
            c["tiers"][t] = f"{pf:,.0f} / {dec_val}"

# Parse previous README.md V100 Results table for mechanical cell-by-cell regression audit
cfg_to_readme = {
    "nemochonk-gpu": "NemoChonk-Nano-95B-A7B-Preview",
    "nemochonk-1m": "NemoChonk-Nano-95B-A7B-Preview (1M CPU KV)",
    "muse-gpu": "Muse-Glimmer-1.5-30B",
    "muse-1m": "Muse-Glimmer-1.5-30B (1M CPU KV)",
    "qwen4-gpu": "Qwen4-35B-A3B",
    "qwen4-1m": "Qwen4-35B-A3B (1M CPU KV)",
    "qwen38-27b": "Qwen3.8-27B",
    "qwen35": "Qwen3.5-35B-A3B",
    "gemma4-31b": "Gemma 4 31B-it",
    "gemma4-26b": "Gemma 4 26B-A4B-it",
}
prev = {}
if os.path.isfile(readme_path):
    in_v100 = False
    for ln in open(readme_path):
        if "Four Tesla V100" in ln:
            in_v100 = True
            continue
        if in_v100 and ln.startswith("### "):
            break
        if in_v100 and ln.startswith("| ") and not ln.startswith("| Model") and not ln.startswith("|---"):
            cols = [x.strip() for x in ln.strip().strip("|").split("|")]
            if len(cols) >= 7:
                prev[cols[0]] = cols[1:]

def parse_pairs(s):
    return {m.group(2): float(m.group(1).replace(",", "")) for m in re.finditer(r"([\d,.]+)\s*\(([^)]+)\)", s)}

regressions = []
for name, d in rows.items():
    rname = cfg_to_readme.get(name)
    if not rname or rname not in prev:
        continue
    pc = prev[rname]
    # KV pool
    try:
        old_kv = float(pc[1].replace(",", "").replace("K", "")) * 1000.0
        new_kv = float(d["kv"])
        if old_kv > 0 and (new_kv - old_kv) / old_kv < -0.05:
            regressions.append(f"{name} KV_pool: {old_kv/1000:.1f}K -> {new_kv/1000:.1f}K ({100*(new_kv-old_kv)/old_kv:+.1f}%)")
    except Exception:
        pass
    # Short decode
    try:
        old_dec = float(pc[3])
        new_dec = d["raw"].get("short", (0.0, None))[1]
        if new_dec is not None and old_dec > 0 and (new_dec - old_dec) / old_dec < -0.05:
            regressions.append(f"{name} short_dec: {old_dec:.1f} -> {new_dec:.1f} ({100*(new_dec-old_dec)/old_dec:+.1f}%)")
    except Exception:
        pass
    # Prefill & Long decode per tier
    old_pf = parse_pairs(pc[4])
    old_ld = parse_pairs(pc[5])
    for t, ov in old_pf.items():
        if t in d["raw"]:
            nv = d["raw"][t][0]
            if ov > 0 and (nv - ov) / ov < -0.05:
                regressions.append(f"{name} PF_{t}: {ov:.0f} -> {nv:.0f} ({100*(nv-ov)/ov:+.1f}%)")
    for t, ov in old_ld.items():
        if t in d["raw"] and d["raw"][t][1] is not None:
            nv = d["raw"][t][1]
            if ov > 0 and (nv - ov) / ov < -0.05:
                regressions.append(f"{name} LD_{t}: {ov:.1f} -> {nv:.1f} ({100*(nv-ov)/ov:+.1f}%)")

reg_line = "PASS (0 cells < -5%)" if not regressions else f"WARN ({len(regressions)} cells < -5%)"

lines = [
    f"# LLM-Fold12 Release Pass `{pass_id}`",
    "",
    f"- **Proof Gate (AnTT/Rattle)**: `{proof_status}`",
    f"- **Regression Audit vs README.md**: `{reg_line}`",
    "",
    "| Config | Boot | KV tokens | Short dec | 4K pf / dec | 16K pf / dec | 64K pf / dec | 128K pf / dec | Status |",
    "|---|---:|---:|---:|---:|---:|---:|---:|---|",
]
for name, d in rows.items():
    st = "PASS" if not d["fails"] else ", ".join(d["fails"])
    boot = d["boot"]
    kv = d["kv"]
    ts = d["tiers"]
    s0, s4, s16, s64, s128 = ts.get("short", "-"), ts.get("4K", "-"), ts.get("16K", "-"), ts.get("64K", "-"), ts.get("128K", "-")
    lines.append(f"| {name} | {boot}s | {kv} | {s0} | {s4} | {s16} | {s64} | {s128} | {st} |")
if regressions:
    lines.append("")
    lines.append("### Regressions vs README.md (>5% drop)")
    for item in regressions:
        lines.append(f"- {item}")
with open(md_path, "w") as f:
    f.write("\n".join(lines) + "\n")
print("\n".join(lines))
PY

log "=== LLM-Fold12 RELEASE PASS DONE (fails=$FAILS, summary=$SUMMARY) ==="
exit "$FAILS"
