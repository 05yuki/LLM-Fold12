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
#   - GPU count:          TP up to 4 (override with TP=...)
#
# Common overrides:
#   TP, DTYPE, ATTN, KVD (default: auto/float16), CTX (131072), OVERFLOW_KV_GB (0),
#   UTIL (0.92), CHUNK (1024), SEQS (1), TEXT_ONLY (1), MTP (0), MTP_MODEL,
#   SERVED_NAME, HOST (127.0.0.1), PORT (8000), EXTRA.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODEL="${MODEL:?Set MODEL=/path/to/hf-bf16-checkpoint}"
SERVED_NAME="${SERVED_NAME:-$(basename "$MODEL")}"

if [[ ! -f "$ROOT/csrc/libp12_v2.so" || ! -f "$ROOT/csrc/libp12_moe.so" || ! -f "$ROOT/csrc/libp12_kv.so" || ! -f "$ROOT/csrc/libp12_ple.so" || ! -f "$ROOT/csrc/libsm70_fp8_decode.so" ]]; then
  echo "Compiled kernels not found in $ROOT/csrc — run ./setup.sh first." >&2
  exit 1
fi

CC="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -n 1 | tr -d ' .' || true)"
CC="${CC:-70}"
if ! [[ "$CC" =~ ^[0-9]+$ ]]; then CC=70; fi
if [[ -z "${TP:-}" ]]; then
  NGPU="$(nvidia-smi --query-gpu=index --format=csv,noheader 2>/dev/null | grep -c '^[0-9]' || true)"
  NGPU="${NGPU:-1}"
  if ! [[ "$NGPU" =~ ^[0-9]+$ ]] || [[ "$NGPU" -lt 1 ]]; then NGPU=1; fi
  TP=$(( NGPU > 4 ? 4 : NGPU ))
fi

read -r IS_MOE IS_VL IS_HYBRID IS_PLE IS_QSA IS_QWEN4 < <(python3 - "$MODEL" << 'PY'
import json, os, sys
cfg = json.load(open(os.path.join(sys.argv[1], "config.json")))
tc = cfg.get("text_config", cfg)
is_moe = int((tc.get("num_experts") or tc.get("num_local_experts") or 0) > 1)
is_vl = int("vision_config" in cfg)
ltypes = tc.get("layer_types") or []
is_hybrid = int("linear_attention" in ltypes or "mamba" in str(cfg.get("model_type", "")).lower())
is_ple = int(bool(tc.get("ple_layer_ids")))
is_qsa = int(tc.get("indexer_n_heads") is not None)
is_qwen4 = int("qwen4" in str(cfg.get("model_type", "")).lower())
print(is_moe, is_vl, is_hybrid, is_ple, is_qsa, is_qwen4)
PY
)

export PYTHONPATH="$ROOT/python${PYTHONPATH:+:$PYTHONPATH}"
export YUZURI_1CAT=1
AUTO_PLAN="${AUTO_PLAN:-1}"
if [[ "$AUTO_PLAN" == "1" && -f "$ROOT/tools/plan_launch.py" ]]; then
  _VIS_FLAG=""
  if [[ "${TEXT_ONLY:-1}" == "0" ]]; then _VIS_FLAG="--vision"; fi
  _PLAN_JSON="$(python3 "$ROOT/tools/plan_launch.py" --model "$MODEL" --tp "$TP" --max-model-len "${CTX:-32768}" --max-num-seqs "${SEQS:-1}" --mtp "${MTP:-0}" $_VIS_FLAG --json 2>/dev/null || true)"
  if [[ -n "$_PLAN_JSON" ]]; then
    read -r _P_UTIL _P_BT _P_CGM _P_EMB _P_VIS _P_CACHE < <(python3 -c "import json,sys; d=json.loads(sys.argv[1]); print(d['gpu_memory_utilization'], d['max_num_batched_tokens'], d.get('vllm_v2_cudagraph_mem_mib',64), int(d['p12_embed_uva']), int(d['on_demand_vision']), d.get('vllm_cache_root') or '-')" "$_PLAN_JSON")
    UTIL="${UTIL:-$_P_UTIL}"
    CHUNK="${CHUNK:-$_P_BT}"
    export VLLM_V2_CUDAGRAPH_MEM_MIB="${VLLM_V2_CUDAGRAPH_MEM_MIB:-$_P_CGM}"
    export YUZURI_1CAT_P12_EMBED_UVA="${YUZURI_1CAT_P12_EMBED_UVA:-$_P_EMB}"
    export YUZURI_1CAT_ON_DEMAND_VISION="${YUZURI_1CAT_ON_DEMAND_VISION:-$_P_VIS}"
    if [[ "$_P_CACHE" != "-" && -z "${VLLM_CACHE_ROOT:-}" ]]; then
      mkdir -p "$_P_CACHE"
      export VLLM_CACHE_ROOT="$_P_CACHE"
    fi
    echo "[yuzuri-1cat:auto] util=$UTIL chunk=$CHUNK cg_mem_mib=$VLLM_V2_CUDAGRAPH_MEM_MIB embed_uva=$YUZURI_1CAT_P12_EMBED_UVA od_vision=$YUZURI_1CAT_ON_DEMAND_VISION"
  fi
fi
export YUZURI_1CAT_P12_LINEAR="${YUZURI_1CAT_P12_LINEAR:-1}"
export YUZURI_1CAT_P12_MOE="${YUZURI_1CAT_P12_MOE:-$IS_MOE}"
export YUZURI_1CAT_P12_PLE="${YUZURI_1CAT_P12_PLE:-$IS_PLE}"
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

if [[ "$IS_QWEN4" == "1" ]]; then
  EXTRA_ARGS+=(--trust-remote-code)
  if [[ -f "$MODEL/tokenizer-compat/chat_template.jinja" && "${EXTRA:-}" != *"--chat-template"* ]]; then
    EXTRA_ARGS+=(--chat-template "$MODEL/tokenizer-compat/chat_template.jinja")
  fi
fi

MTP="${MTP:-0}"
if [[ -n "${MTP_MODEL:-}" ]]; then
  MTP_N="${MTP:-3}"
  [[ "$MTP_N" == "0" ]] && MTP_N=3
  EXTRA_ARGS+=(--speculative-config "{\"method\":\"mtp\",\"model\":\"${MTP_MODEL}\",\"num_speculative_tokens\":${MTP_N}}")
  EXTRA_ARGS+=(--compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[1,2,4,8]}')
elif [[ "$MTP" -gt 0 ]]; then
  if [[ "$IS_HYBRID" == "1" && "$CC" -lt 80 ]]; then
    export VLLM_SM70_DFLASH2_FUSED_GDN_COMBINED_SPLIT=0
    export VLLM_SM70_DFLASH2_FUSED_GDN_NORM=0
    export VLLM_SM70_DFLASH2_FUSED_GDN_SPLIT=0
    EXTRA_ARGS+=(--compilation-config '{"cudagraph_mode":"PIECEWISE","cudagraph_capture_sizes":[1,2,4,8]}')
  else
    EXTRA_ARGS+=(--compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[1,2,4,8]}')
  fi
  EXTRA_ARGS+=(--speculative-config "{\"method\":\"mtp\",\"num_speculative_tokens\":${MTP}}")
fi

if [[ "$HAS_OVERFLOW" == "1" && "$IS_HYBRID" == "1" ]]; then
  EXTRA_ARGS+=(--mamba-cache-mode none --no-enable-prefix-caching)
else
  EXTRA_ARGS+=(--enable-prefix-caching)
fi

echo "[LLM-Fold12] sm_${CC} model=$SERVED_NAME dtype=$DTYPE tp=$TP moe=$IS_MOE vl=$IS_VL hybrid=$IS_HYBRID ple=$IS_PLE qsa=$IS_QSA kvd=$KVD ctx=${CTX:-131072} overflow=${OVERFLOW}GiB"

exec vllm serve "$MODEL" \
  --served-model-name "$SERVED_NAME" \
  --host "${HOST:-127.0.0.1}" --port "${PORT:-8000}" \
  --tensor-parallel-size "$TP" \
  --dtype "$DTYPE" \
  --kv-cache-dtype "$KVD" \
  --max-model-len "${CTX:-131072}" \
  --gpu-memory-utilization "${UTIL:-0.92}" \
  --max-num-batched-tokens "${CHUNK:-1024}" \
  --max-num-seqs "${SEQS:-1}" \
  "${EXTRA_ARGS[@]}" \
  ${EXTRA:-}
