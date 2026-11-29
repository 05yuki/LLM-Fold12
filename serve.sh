#!/usr/bin/env bash
# Universal model-agnostic launcher for unmodified BF16 models on Tesla V100 (SM70).
#
# Usage:
#   MODEL=/path/to/any-hf-bf16-model ./serve.sh
#
# Common overrides:
#   TP              Tensor parallel size (default: auto-detect GPU count, capped at 4)
#   KVD             KV cache dtype: float16 (default) or fp8_e5m2
#   CTX             --max-model-len (default: 131072)
#   OVERFLOW_KV_GB  Emergency pinned-RAM KV overflow GiB/GPU (default: 0 = GPU-only)
#   UTIL            --gpu-memory-utilization (default: 0.92)
#   CHUNK           --max-num-batched-tokens (default: 1024; use 512 for tight VRAM)
#   SEQS            --max-num-seqs (default: 1)
#   TEXT_ONLY       1 (default) skips vision encoder on VL models (--language-model-only)
#   MTP             Built-in MTP speculative tokens (default: 0 = off, e.g. 3 for Qwen3.8)
#   MTP_MODEL       Optional external MTP drafter path (e.g. google/gemma-4-31B-it-assistant)
#   SERVED_NAME     OpenAI model name (default: basename of MODEL)
#   HOST / PORT     Bind address (default: 127.0.0.1:8000)
#   EXTRA           Extra vLLM flags (e.g. tool/reasoning parser flags)
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODEL="${MODEL:?Set MODEL=/path/to/hf-bf16-checkpoint}"
SERVED_NAME="${SERVED_NAME:-$(basename "$MODEL")}"

if [[ ! -f "$ROOT/csrc/libp12_v2.so" || ! -f "$ROOT/csrc/libp12_moe.so" || ! -f "$ROOT/csrc/libsm70_fp8_decode.so" ]]; then
  echo "Compiled kernels not found in $ROOT/csrc — run ./setup.sh first." >&2
  exit 1
fi

if [[ -z "${TP:-}" ]]; then
  NGPU="$(nvidia-smi --query-gpu=index --format=csv,noheader 2>/dev/null | wc -l || echo 1)"
  TP=$(( NGPU > 4 ? 4 : (NGPU < 1 ? 1 : NGPU) ))
fi

# Inspect config.json to auto-detect MoE / multimodal / hybrid attributes cleanly.
read -r IS_MOE IS_VL IS_HYBRID < <(python3 - "$MODEL" << 'PY'
import json, os, sys
cfg = json.load(open(os.path.join(sys.argv[1], "config.json")))
tc = cfg.get("text_config", cfg)
is_moe = int((tc.get("num_experts") or tc.get("num_local_experts") or 0) > 1)
is_vl = int("vision_config" in cfg)
ltypes = tc.get("layer_types") or []
is_hybrid = int("linear_attention" in ltypes or "mamba" in str(cfg.get("model_type", "")).lower())
print(is_moe, is_vl, is_hybrid)
PY
)

export PYTHONPATH="$ROOT/python${PYTHONPATH:+:$PYTHONPATH}"
export YUZURI_1CAT=1
export YUZURI_1CAT_P12_LINEAR="${YUZURI_1CAT_P12_LINEAR:-1}"
export YUZURI_1CAT_P12_MOE="${YUZURI_1CAT_P12_MOE:-$IS_MOE}"
export YUZURI_1CAT_P12_LIB="$ROOT/csrc/libp12_v2.so"
export YUZURI_1CAT_P12_MOE_LIB="$ROOT/csrc/libp12_moe.so"
export YUZURI_1CAT_SM70_FP8_DECODE="${YUZURI_1CAT_SM70_FP8_DECODE:-1}"
export YUZURI_1CAT_SM70_FP8_DECODE_LIB="$ROOT/csrc/libsm70_fp8_decode.so"
export YUZURI_1CAT_GEMM_ATTN="${YUZURI_1CAT_GEMM_ATTN:-1}"
export YUZURI_1CAT_GEMM_ATTN_KB="${YUZURI_1CAT_GEMM_ATTN_KB:-1024}"
export VLLM_SM70_TRITON_ATTN_NUM_WARPS="${VLLM_SM70_TRITON_ATTN_NUM_WARPS:-8}"

OVERFLOW="${OVERFLOW_KV_GB:-0}"
export YUZURI_1CAT_CPU_OVERFLOW_GIB="$OVERFLOW"

EXTRA_ARGS=()
if [[ "${TEXT_ONLY:-1}" == "1" && "$IS_VL" == "1" ]]; then
  EXTRA_ARGS+=(--language-model-only)
fi

MTP="${MTP:-0}"
if [[ -n "${MTP_MODEL:-}" ]]; then
  MTP_N="${MTP:-3}"
  [[ "$MTP_N" == "0" ]] && MTP_N=3
  EXTRA_ARGS+=(--speculative-config "{\"method\":\"mtp\",\"model\":\"${MTP_MODEL}\",\"num_speculative_tokens\":${MTP_N}}")
  EXTRA_ARGS+=(--compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[1,2,4,8]}')
elif [[ "$MTP" -gt 0 ]]; then
  if [[ "$IS_HYBRID" == "1" ]]; then
    export VLLM_SM70_DFLASH2_FUSED_GDN_COMBINED_SPLIT=0
    export VLLM_SM70_DFLASH2_FUSED_GDN_NORM=0
    export VLLM_SM70_DFLASH2_FUSED_GDN_SPLIT=0
    EXTRA_ARGS+=(--compilation-config '{"cudagraph_mode":"PIECEWISE","cudagraph_capture_sizes":[1,2,4,8]}')
  else
    EXTRA_ARGS+=(--compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[1,2,4,8]}')
  fi
  EXTRA_ARGS+=(--speculative-config "{\"method\":\"mtp\",\"num_speculative_tokens\":${MTP}}")
fi

if [[ "$OVERFLOW" != "0" && "$OVERFLOW" != "0.0" && "$IS_HYBRID" == "1" ]]; then
  EXTRA_ARGS+=(--mamba-cache-mode none --no-enable-prefix-caching)
else
  EXTRA_ARGS+=(--enable-prefix-caching)
fi

echo "[v100-p12-bf16] model=$SERVED_NAME tp=$TP moe=$IS_MOE vl=$IS_VL hybrid=$IS_HYBRID kvd=${KVD:-float16} ctx=${CTX:-131072} overflow=${OVERFLOW}GiB"

exec vllm serve "$MODEL" \
  --served-model-name "$SERVED_NAME" \
  --host "${HOST:-127.0.0.1}" --port "${PORT:-8000}" \
  --tensor-parallel-size "$TP" \
  --dtype half \
  --attention-backend "${ATTN:-TRITON_ATTN}" \
  --kv-cache-dtype "${KVD:-float16}" \
  --max-model-len "${CTX:-131072}" \
  --gpu-memory-utilization "${UTIL:-0.92}" \
  --max-num-batched-tokens "${CHUNK:-1024}" \
  --max-num-seqs "${SEQS:-1}" \
  "${EXTRA_ARGS[@]}" \
  ${EXTRA:-}
