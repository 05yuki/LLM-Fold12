#!/usr/bin/env bash
# Build all CUDA kernels (libp12_v2.so, libp12_moe.so, libp12_kv.so, libsm70_fp8_decode.so)
# and run the full CPU + GPU bit-exact test suite.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
NVCC="${NVCC:-$CUDA_HOME/bin/nvcc}"
if ! command -v "$NVCC" >/dev/null 2>&1; then
  NVCC="$(command -v nvcc || true)"
fi
if [[ -z "$NVCC" ]]; then
  echo "ERROR: nvcc not found. Install CUDA Toolkit or set CUDA_HOME." >&2
  exit 1
fi

if [[ -z "${CUDA_ARCH:-}" ]]; then
  if command -v nvidia-smi >/dev/null 2>&1; then
    CC="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n 1 | tr -d ' .')"
    CUDA_ARCH="sm_${CC:-70}"
  else
    CUDA_ARCH="sm_70"
  fi
fi

echo "Building CUDA kernels for ${CUDA_ARCH} with ${NVCC}..."
"$NVCC" -O3 -arch="${CUDA_ARCH}" --shared -Xcompiler -fPIC \
  "$ROOT/csrc/p12_v2.cu" -o "$ROOT/csrc/libp12_v2.so"
"$NVCC" -O3 -arch="${CUDA_ARCH}" --shared -Xcompiler -fPIC \
  "$ROOT/csrc/p12_moe.cu" -o "$ROOT/csrc/libp12_moe.so"
"$NVCC" -O3 -arch="${CUDA_ARCH}" --shared -Xcompiler -fPIC \
  "$ROOT/csrc/p12_kv.cu" -o "$ROOT/csrc/libp12_kv.so"
"$NVCC" -O3 -arch="${CUDA_ARCH}" --shared -Xcompiler -fPIC \
  "$ROOT/csrc/sm70_fp8_decode.cu" -o "$ROOT/csrc/libsm70_fp8_decode.so"

echo "Built:"
ls -lh "$ROOT/csrc/libp12_v2.so" "$ROOT/csrc/libp12_moe.so" "$ROOT/csrc/libp12_kv.so" "$ROOT/csrc/libsm70_fp8_decode.so"

echo ""
echo "Running unit tests (CPU + GPU bit-exact when CUDA is available)..."
PYTHONPATH="$ROOT/python" "${PYTHON:-python3}" -m unittest discover -s "$ROOT/tests" -v
