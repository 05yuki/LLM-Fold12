#!/usr/bin/env bash
# Universal model-agnostic & GPU-agnostic launcher for unmodified BF16 models on NVIDIA GPUs
# (SM70 Volta / SM75 Turing / SM80+ Ampere / Ada / Hopper / Blackwell).
#
# Usage:
#   MODEL=/path/to/any-hf-bf16-model ./serve.sh
#
# Auto-detected by default:
#   - Compute capability: SM70/SM75 -> --dtype half + TRITON_ATTN + SM70 FlashDecoding/GEMM prefill
#                         SM80+     -> --dtype bfloat16 (native BF16 decode + prefill) + default FA2/FA3
#   - Architecture:       MoE / Vision-Language / Hybrid (GDN/Mamba) / PLE / QSA from config.json
#   - Launch plan:        UTIL, CHUNK, OVERFLOW_KV_GB, CUDA graph mode, host MemoryMax guard
#   - GPU count:          TP up to 4 (override with TP=...)
#
# Common overrides:
#   TP, DTYPE, ATTN, KVD (default: auto/float16), CTX (32768), OVERFLOW_KV_GB (auto),
#   UTIL (auto), CHUNK (auto), SEQS (1), TEXT_ONLY (1), MTP (0), MTP_MODEL,
#   P12_CACHE (0), MEM_GUARD (1), MEM_MAX_GIB (auto), MEM_MIN_FREE_GIB (auto),
#   SERVED_NAME, HOST (127.0.0.1), PORT (8000), EXTRA.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BACKEND="${BACKEND:-auto}"
ONECAT_BIN="${ONECAT_BIN:-$(command -v onecat 2>/dev/null || echo "$HOME/.local/bin/onecat")}"
if [[ "$BACKEND" == "auto" && -x "$ONECAT_BIN" ]]; then
  BACKEND="1catrt"
fi
if [[ "$BACKEND" == "1catrt" ]]; then
  MODEL="${MODEL:?Set MODEL=/path/to/hf-bf16-checkpoint}"
  TP="${TP:-4}"
  PORT="${PORT:-8000}"
  KVD="${KVD:-int8}"
  if [[ -n "${CPU_KV_TOKENS:-}" ]]; then
    export LLM_FOLD12_CPU_KV_TOKENS="$CPU_KV_TOKENS"
    SEQS="${SEQS:-1}"
  else
    SEQS="${SEQS:-4}"
  fi
  export LLM_FOLD12_LIB_DIR="${LLM_FOLD12_LIB_DIR:-$ROOT/csrc}"
if [ -d "$HOME/1CatRT/build/cpp" ]; then export LD_LIBRARY_PATH="$HOME/1CatRT/build/cpp:${LD_LIBRARY_PATH:-}"; fi
  export LLM_FOLD12_TEXT_ONLY="${TEXT_ONLY:-1}"
  _P_ARGS=(--model "$MODEL" --tp "$TP" --kv-codec "$KVD" --max-concurrency "$SEQS")
  [[ -n "${CHUNK:-}" ]] && _P_ARGS+=(--prefill-chunk "$CHUNK")
  [[ -n "${MTP_MODEL:-}" ]] && _P_ARGS+=(--assistant "$MTP_MODEL")
  python3 "$ROOT/tools/plan_1catrt.py" "${_P_ARGS[@]}"
  _JSON="$(python3 "$ROOT/tools/plan_1catrt.py" "${_P_ARGS[@]}" --json)"
  read -r _PACK_DIR _CHUNK _UTIL _CONC _ASSIST _AKIND < <(python3 -c 'import json,sys; d=json.loads(sys.argv[1]); print(d["pack_dir"], d["prefill_chunk"], d["gpu_memory_util"], d["max_concurrency"], d["assistant_path"] or "-", d["assistant_kind"])' "$_JSON")
  _PACK_DIR="${PACK_DIR:-$_PACK_DIR}"
  _UTIL="${UTIL:-$_UTIL}"
  _CONC="${SEQS_OVERRIDE:-$_CONC}"
  if [[ ! -f "$_PACK_DIR/pack_meta.json" || ! -f "$_PACK_DIR/rank0.1cw" ]]; then
    echo "[LLM-Fold12 / 1CatRT MOD] Packing -> $_PACK_DIR"
    _PACK_CMD=("$ONECAT_BIN" pack --model "$MODEL" --out "$_PACK_DIR" --tp "$TP" --p12 true)
    if [[ "$_ASSIST" != "-" && "$_AKIND" == "dflash2" ]]; then
      _PACK_CMD+=(--dflash2-dir "$_ASSIST")
    fi
    "${_PACK_CMD[@]}"
  fi
  exec "$ONECAT_BIN" serve --model "$_PACK_DIR" --tp "$TP" --kv-codec "$KVD" --max-concurrency "$_CONC" --prefill-chunk "$_CHUNK" --gpu-memory-util "$_UTIL" --port "$PORT" ${EXTRA:-}
fi
MODEL="${MODEL:?Set MODEL=/path/to/hf-bf16-checkpoint}"
SERVED_NAME="${SERVED_NAME:-$(basename "$MODEL")}"

if [[ ! -f "$ROOT/csrc/libp12_v2.so" || ! -f "$ROOT/csrc/libp12_moe.so" || ! -f "$ROOT/csrc/libp12_kv.so" || ! -f "$ROOT/csrc/libp12_ple.so" || ! -f "$ROOT/csrc/libsm70_fp8_decode.so" ]]; then
  echo "Compiled kernels not found in $ROOT/csrc — run ./setup.sh first." >&2
  exit 1
fi

CC="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -n 1 | tr -d " ." || true)"
CC="${CC:-70}"
if ! [[ "$CC" =~ ^[0-9]+$ ]]; then CC=70; fi
if [[ -z "${TP:-}" ]]; then
  NGPU="$(nvidia-smi --query-gpu=index --format=csv,noheader 2>/dev/null | grep -c "^[0-9]" || true)"
  NGPU="${NGPU:-1}"
  if ! [[ "$NGPU" =~ ^[0-9]+$ ]] || [[ "$NGPU" -lt 1 ]]; then NGPU=1; fi
  TP=$(( NGPU > 4 ? 4 : NGPU ))
fi

read -r IS_MOE IS_VL IS_HYBRID IS_PLE IS_QSA HAS_CUSTOM_CODE HAS_COMPAT_TPL < <(python3 - "$MODEL" << 'PY'
import json, os, sys
from pathlib import Path
mdir = Path(sys.argv[1])
cfg = json.loads((mdir / "config.json").read_text())
tc = cfg.get("text_config", cfg)
is_moe = int((tc.get("num_experts") or tc.get("num_local_experts") or 0) > 1)
is_vl = int("vision_config" in cfg)
ltypes = tc.get("layer_types") or []
is_hybrid = int("linear_attention" in ltypes or "mamba" in str(cfg.get("model_type", "")).lower())
is_ple = int(bool(tc.get("ple_layer_ids")))
is_qsa = int(tc.get("indexer_n_heads") is not None)
has_custom = int("auto_map" in cfg or any(mdir.glob("*.py")))
if not has_custom:
    for fn in ("tokenizer_config.json", "processor_config.json"):
        fp = mdir / fn
        if fp.exists():
            try:
                if "auto_map" in json.loads(fp.read_text()):
                    has_custom = 1
                    break
            except Exception:
                pass
has_tpl = int((mdir / "tokenizer-compat" / "chat_template.jinja").is_file())
print(is_moe, is_vl, is_hybrid, is_ple, is_qsa, has_custom, has_tpl)
PY
)

export PYTHONPATH="$ROOT/python${PYTHONPATH:+:$PYTHONPATH}"
export LLM_FOLD12=1 YUZURI_1CAT=1
for key in "${!LLM_FOLD12_@}"; do
  export "YUZURI_1CAT_${key#LLM_FOLD12_}=${!key}"
  unset "$key"  # keep model-specific overrides in downstream workers
done
export PYTORCH_ALLOC_CONF="${PYTORCH_ALLOC_CONF:-expandable_segments:True}"
MTP="${MTP:-0}"
if [[ "$MTP" -gt 0 && -z "${MTP_MODEL:-}" && -f "${MODEL%/}-assistant/config.json" ]]; then
  MTP_MODEL="${MODEL%/}-assistant"
  echo "[LLM-Fold12] Auto-detected sibling assistant checkpoint: $MTP_MODEL"
fi
AUTO_PLAN="${AUTO_PLAN:-1}"
_P_CGMODE=""
_P_CGSIZES=""
_P_MEM_MAX=""
_P_MEM_MIN=""
if [[ "$AUTO_PLAN" == "1" && -f "$ROOT/tools/plan_launch.py" ]]; then
  _PLAN_ARGS=(--model "$MODEL" --tp "$TP" --max-model-len "${CTX:-32768}" --max-num-seqs "${SEQS:-1}" --mtp "$MTP" --json)
  if [[ "${TEXT_ONLY:-1}" == "0" ]]; then _PLAN_ARGS+=(--vision); fi
  if [[ -n "${MTP_MODEL:-}" ]]; then _PLAN_ARGS+=(--mtp-model "$MTP_MODEL"); fi
  _PLAN_JSON="$(python3 "$ROOT/tools/plan_launch.py" "${_PLAN_ARGS[@]}" 2>/dev/null || true)"
  if [[ -n "$_PLAN_JSON" ]]; then
    read -r _P_UTIL _P_BT _P_CGM _P_EMB _P_VIS _P_VMM _P_OVF _P_KB _P_QSTAGE _P_CGMODE _P_CGSIZES _P_MEM_MAX _P_MEM_MIN _P_CACHE < <(python3 -c "import json,sys; d=json.loads(sys.argv[1]); print(d[\"gpu_memory_utilization\"], d[\"max_num_batched_tokens\"], d.get(\"vllm_v2_cudagraph_mem_mib\",64), int(d[\"p12_embed_uva\"]), int(d[\"on_demand_vision\"]), int(d.get(\"vmm_lend_mtp\", False)), d.get(\"cpu_overflow_gib\", 0), d.get(\"gemm_attn_kb\", 1024), d.get(\"qsa_stage_mib\", 0), d.get(\"cudagraph_mode\",\"FULL_DECODE_ONLY\"), json.dumps(d.get(\"cudagraph_capture_sizes\",[1,2,4,8]), separators=(\",\",\":\")), d.get(\"mem_max_gib\", 48), d.get(\"mem_min_free_gib\", 8), d.get(\"vllm_cache_root\") or \"-\")" "$_PLAN_JSON")
    UTIL="${UTIL:-$_P_UTIL}"
    CHUNK="${CHUNK:-$_P_BT}"
    OVERFLOW_KV_GB="${OVERFLOW_KV_GB:-$_P_OVF}"
    export YUZURI_1CAT_GEMM_ATTN_KB="${YUZURI_1CAT_GEMM_ATTN_KB:-$_P_KB}"
    if [[ "${_P_QSTAGE:-0}" -gt 0 ]]; then
      export YUZURI_1CAT_QSA_STAGE_MIB="${YUZURI_1CAT_QSA_STAGE_MIB:-$_P_QSTAGE}"
    fi
    export VLLM_V2_CUDAGRAPH_MEM_MIB="${VLLM_V2_CUDAGRAPH_MEM_MIB:-$_P_CGM}"
    export YUZURI_1CAT_P12_EMBED_UVA="${YUZURI_1CAT_P12_EMBED_UVA:-$_P_EMB}"
    export YUZURI_1CAT_ON_DEMAND_VISION="${YUZURI_1CAT_ON_DEMAND_VISION:-$_P_VIS}"
    export YUZURI_1CAT_VMM_LEND_MTP="${YUZURI_1CAT_VMM_LEND_MTP:-$_P_VMM}"
    if [[ "$_P_CACHE" != "-" && -z "${VLLM_CACHE_ROOT:-}" ]]; then
      mkdir -p "$_P_CACHE"
      export VLLM_CACHE_ROOT="$_P_CACHE"
    fi
    echo "[LLM-Fold12:auto] util=$UTIL chunk=$CHUNK cg_mem_mib=$VLLM_V2_CUDAGRAPH_MEM_MIB embed_uva=$YUZURI_1CAT_P12_EMBED_UVA od_vision=$YUZURI_1CAT_ON_DEMAND_VISION vmm_lend_mtp=$YUZURI_1CAT_VMM_LEND_MTP overflow_gib=$OVERFLOW_KV_GB cg=${_P_CGMODE}$_P_CGSIZES mem_guard=${_P_MEM_MAX}G/${_P_MEM_MIN}G"
  fi
fi

# Desktop-safe memory guard (MemoryMax + MemorySwapMax=0 + choom + MemAvailable watchdog)
MEM_GUARD="${MEM_GUARD:-1}"
if [[ "$MEM_GUARD" == "1" && "${_LLM_FOLD12_GUARDED:-0}" != "1" ]]; then
  export XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-/run/user/$(id -u)}"
  export DBUS_SESSION_BUS_ADDRESS="${DBUS_SESSION_BUS_ADDRESS:-unix:path=$XDG_RUNTIME_DIR/bus}"
  if command -v systemd-run >/dev/null 2>&1 && systemd-run --user --scope --quiet -- true 2>/dev/null; then
    _G_MAX="${MEM_MAX_GIB:-${_P_MEM_MAX:-auto}}"
    _G_MIN="${MEM_MIN_FREE_GIB:-${_P_MEM_MIN:-auto}}"
    if [[ "$_G_MIN" == "auto" ]]; then
      _G_TOT="$(awk '/^MemTotal:/ {print int($2/1048576)}' /proc/meminfo)"
      _G_MIN=$(( _G_TOT / 10 ))
      [[ "$_G_MIN" -lt 8 ]] && _G_MIN=8
    fi
    if [[ "$_G_MAX" == "auto" ]]; then
      _G_AVAIL="$(awk '/^MemAvailable:/ {print int($2/1048576)}' /proc/meminfo)"
      _G_MAX=$(( _G_AVAIL - _G_MIN ))
      [[ "$_G_MAX" -lt 8 ]] && _G_MAX=8
    fi
    _G_UNIT="${MEM_GUARD_UNIT:-llm-fold12-p${PORT:-8000}-$$}"
    (
      for _ in $(seq 50); do systemctl --user is-active -q "${_G_UNIT}.scope" 2>/dev/null && break; sleep 0.1; done
      while systemctl --user is-active -q "${_G_UNIT}.scope" 2>/dev/null; do
        _av="$(awk '/^MemAvailable:/ {print int($2/1048576)}' /proc/meminfo)"
        if [[ "$_av" -lt "$_G_MIN" ]]; then
          echo "[LLM-Fold12:guard] ${_av} GiB available < ${_G_MIN} GiB: killing ${_G_UNIT}" >&2
          systemctl --user kill -s KILL "${_G_UNIT}.scope" 2>/dev/null || true
          exit 0
        fi
        sleep 0.2
      done
    ) >/dev/null &
    exec env _LLM_FOLD12_GUARDED=1 \
      systemd-run --user --scope --quiet --unit="$_G_UNIT" \
      -p "MemoryMax=${_G_MAX}G" -p MemorySwapMax=0 \
      choom -n 1000 -- "$0" "$@"
  fi
fi

if [[ "${P12_CACHE:-0}" == "1" && -z "${YUZURI_1CAT_P12_CACHE_DIR:-}" ]]; then
  export YUZURI_1CAT_P12_CACHE_DIR="$(dirname "$MODEL")/.p12-cache/$(basename "$MODEL")-tp${TP}"
fi
if [[ -z "${CUDA_HOME:-}" ]]; then
  _NVCC_BIN="$(command -v nvcc 2>/dev/null || true)"
  if [[ -n "$_NVCC_BIN" ]]; then
    _CUDA_DIR="$(dirname "$(dirname "$_NVCC_BIN")")"
  else
    _CUDA_DIR="$(ls -d /usr/local/cuda /usr/local/cuda-* "$HOME"/cuda-12.* "$HOME"/cuda-* 2>/dev/null | head -n 1 || true)"
  fi
  if [[ -n "$_CUDA_DIR" && -x "$_CUDA_DIR/bin/nvcc" ]]; then
    export CUDA_HOME="$_CUDA_DIR"
    export CUDA_PATH="$_CUDA_DIR"
    export PATH="$_CUDA_DIR/bin:$PATH"
  fi
fi
export YUZURI_1CAT_P12_LINEAR="${YUZURI_1CAT_P12_LINEAR:-1}"
export YUZURI_1CAT_P12_MOE="${YUZURI_1CAT_P12_MOE:-$IS_MOE}"
export YUZURI_1CAT_P12_PLE="${YUZURI_1CAT_P12_PLE:-$IS_PLE}"
if [[ "$YUZURI_1CAT_P12_PLE" == "1" ]]; then
  export VLLM_PLE_CPU_OFFLOAD="${VLLM_PLE_CPU_OFFLOAD:-0}"
  export VLLM_PLE_DISK_OFFLOAD="${VLLM_PLE_DISK_OFFLOAD:-0}"
fi
export YUZURI_1CAT_P12_LIB="$ROOT/csrc/libp12_v2.so"
export YUZURI_1CAT_P12_MOE_LIB="$ROOT/csrc/libp12_moe.so"
export YUZURI_1CAT_P12_KV_LIB="$ROOT/csrc/libp12_kv.so"
export YUZURI_1CAT_P12_PLE_LIB="$ROOT/csrc/libp12_ple.so"
export YUZURI_1CAT_SM70_FP8_DECODE_LIB="$ROOT/csrc/libsm70_fp8_decode.so"

OVERFLOW="${OVERFLOW_KV_GB:-0}"
export YUZURI_1CAT_CPU_OVERFLOW_GIB="$OVERFLOW"
HAS_OVERFLOW=0
if awk "BEGIN{exit !((${OVERFLOW:-0} + 0) > 0)}" 2>/dev/null; then
  HAS_OVERFLOW=1
fi

EXTRA_ARGS=()
if [[ "$CC" -lt 80 ]]; then
  DTYPE="${DTYPE:-half}"
  KVD="${KVD:-float16}"
  if [[ "$IS_QSA" == "1" ]]; then
    ATTN="${ATTN:-}"
    export YUZURI_1CAT_P12_KV="${P12_KV:-0}"
  else
    ATTN="${ATTN:-TRITON_ATTN}"
  fi
  export YUZURI_1CAT_SM70_FP8_DECODE="${YUZURI_1CAT_SM70_FP8_DECODE:-1}"
  export VLLM_SM70_ADMISSION_MODE="${VLLM_SM70_ADMISSION_MODE:-warn}"
  if [[ "$HAS_OVERFLOW" == "1" ]]; then
    if [[ "${P12_KV:-0}" == "1" ]]; then
      echo "[LLM-Fold12] Note: P12_KV=1 is mutually exclusive with OVERFLOW_KV_GB=${OVERFLOW}; disabling p12-KV." >&2
    fi
    export YUZURI_1CAT_P12_KV=0
  elif [[ "$IS_QSA" != "1" && ( "$KVD" == "float16" || "$KVD" == "auto" || "$KVD" == "bfloat16" ) ]]; then
    export YUZURI_1CAT_P12_KV="${P12_KV:-${YUZURI_1CAT_P12_KV:-1}}"
  fi
  export YUZURI_1CAT_GEMM_ATTN="${YUZURI_1CAT_GEMM_ATTN:-1}"
  export YUZURI_1CAT_GEMM_ATTN_KB="${YUZURI_1CAT_GEMM_ATTN_KB:-1024}"
  export VLLM_SM70_TRITON_ATTN_NUM_WARPS="${VLLM_SM70_TRITON_ATTN_NUM_WARPS:-8}"
  if [[ -n "${ATTN:-}" ]]; then
    EXTRA_ARGS+=(--attention-backend "$ATTN")
  fi
else
  DTYPE="${DTYPE:-bfloat16}"
  KVD="${KVD:-auto}"
  export YUZURI_1CAT_SM70_FP8_DECODE="${YUZURI_1CAT_SM70_FP8_DECODE:-0}"
  export YUZURI_1CAT_GEMM_ATTN="${YUZURI_1CAT_GEMM_ATTN:-0}"
  if [[ "$HAS_OVERFLOW" == "1" ]]; then
    if [[ "${P12_KV:-0}" == "1" ]]; then
      echo "[LLM-Fold12] Note: P12_KV=1 is mutually exclusive with OVERFLOW_KV_GB=${OVERFLOW}; disabling p12-KV." >&2
    fi
    export YUZURI_1CAT_P12_KV=0
  elif [[ "${P12_KV:-0}" == "1" ]]; then
    ATTN="${ATTN:-TRITON_ATTN}"
    export YUZURI_1CAT_P12_KV=1
  fi
  if [[ -n "${ATTN:-}" ]]; then
    EXTRA_ARGS+=(--attention-backend "$ATTN")
  fi
fi

if [[ "${TEXT_ONLY:-1}" == "1" && "$IS_VL" == "1" ]]; then
  EXTRA_ARGS+=(--language-model-only)
fi

if [[ "${TRUST_REMOTE_CODE:-$HAS_CUSTOM_CODE}" == "1" ]]; then
  EXTRA_ARGS+=(--trust-remote-code)
fi
if [[ "$HAS_COMPAT_TPL" == "1" && "${EXTRA:-}" != *"--chat-template"* ]]; then
  EXTRA_ARGS+=(--chat-template "$MODEL/tokenizer-compat/chat_template.jinja")
fi

MTP="${MTP:-0}"
if [[ "$MTP" -gt 0 ]]; then
  _SPEC_ATTN=""
  if [[ "${YUZURI_1CAT_P12_KV:-0}" == "1" && -n "${ATTN:-}" ]]; then
    _SPEC_ATTN=",\"attention_backend\":\"${ATTN}\""
  fi
  if [[ -n "${MTP_MODEL:-}" ]]; then
    EXTRA_ARGS+=(--speculative-config "{\"method\":\"mtp\",\"model\":\"$MTP_MODEL\",\"num_speculative_tokens\":$MTP${_SPEC_ATTN}}")
  else
    EXTRA_ARGS+=(--speculative-config "{\"method\":\"mtp\",\"num_speculative_tokens\":$MTP${_SPEC_ATTN}}")
  fi
fi

if [[ "${EAGER:-0}" == "1" ]]; then
  EXTRA_ARGS+=(--enforce-eager)
elif [[ "${CUDAGRAPH:-1}" == "0" ]]; then
  EXTRA_ARGS+=(--compilation-config "{\"cudagraph_mode\":\"NONE\"}")
elif [[ "$MTP" -gt 0 ]]; then
  if [[ "$IS_HYBRID" == "1" && "$IS_QSA" == "0" && "$CC" -lt 80 ]]; then
    export VLLM_SM70_DFLASH2_FUSED_GDN_COMBINED_SPLIT=0
    export VLLM_SM70_DFLASH2_FUSED_GDN_NORM=0
    export VLLM_SM70_DFLASH2_FUSED_GDN_SPLIT=0
  fi
  _CG_MODE="${_P_CGMODE:-$([[ "$IS_QSA" == "1" || "$IS_HYBRID" == "0" ]] && echo FULL_AND_PIECEWISE || echo FULL_DECODE_ONLY)}"
  _CG_SIZES="${_P_CGSIZES:-$([[ "$MTP" -ge 2 ]] && echo "[1,2,$((MTP+1))]" || echo "[1,2]")}"
  EXTRA_ARGS+=(--compilation-config "{\"cudagraph_mode\":\"${_CG_MODE}\",\"cudagraph_capture_sizes\":${_CG_SIZES}}")
else
  EXTRA_ARGS+=(--compilation-config "{\"cudagraph_mode\":\"FULL_DECODE_ONLY\",\"cudagraph_capture_sizes\":[1,2,4,8]}")
fi

if [[ "$HAS_OVERFLOW" == "1" && "$IS_HYBRID" == "1" ]]; then
  if [[ "${MTP:-0}" -gt 0 ]]; then
    EXTRA_ARGS+=(--no-enable-prefix-caching)
  else
    EXTRA_ARGS+=(--mamba-cache-mode none --no-enable-prefix-caching)
  fi
else
  EXTRA_ARGS+=(--enable-prefix-caching)
fi

echo "[LLM-Fold12] sm_${CC} model=$SERVED_NAME dtype=$DTYPE tp=$TP moe=$IS_MOE vl=$IS_VL hybrid=$IS_HYBRID ple=$IS_PLE qsa=$IS_QSA kvd=$KVD ctx=${CTX:-32768} overflow=${OVERFLOW}GiB guard=${_LLM_FOLD12_GUARDED:-0}"

exec "${VLLM_BIN:-vllm}" serve "$MODEL" \
  --served-model-name "$SERVED_NAME" \
  --host "${HOST:-127.0.0.1}" --port "${PORT:-8000}" \
  --tensor-parallel-size "$TP" \
  --dtype "$DTYPE" \
  --kv-cache-dtype "$KVD" \
  --max-model-len "${CTX:-32768}" \
  --max-num-seqs "${SEQS:-1}" \
  --max-num-batched-tokens "${CHUNK:-1024}" \
  --gpu-memory-utilization "${UTIL:-0.92}" \
  --no-enable-log-requests \
  "${EXTRA_ARGS[@]}" \
  ${EXTRA:-}
