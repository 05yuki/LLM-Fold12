#!/usr/bin/env bash
# Build all CUDA kernels (libp12_v2.so, libp12_moe.so, libp12_kv.so, libp12_ple.so, libsm70_fp8_decode.so)
# and run the full CPU + GPU bit-exact test suite.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
NVCC="${NVCC:-$CUDA_HOME/bin/nvcc}"
if ! command -v "$NVCC" >/dev/null 2>&1; then
  NVCC="$(command -v nvcc || true)"
fi
if [[ -n "$NVCC" ]]; then
  if [[ -z "${CUDA_ARCH:-}" ]]; then
    if command -v nvidia-smi >/dev/null 2>&1; then
      CC="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n 1 | tr -d ' .')"
      CUDA_ARCH="sm_${CC:-70}"
    else
      CUDA_ARCH="sm_70"
    fi
  fi

  echo "Building CUDA kernels for ${CUDA_ARCH} with ${NVCC}..."
  "$NVCC" -O3 -arch="${CUDA_ARCH}" --shared --cudart shared -Xcompiler -fPIC \
    "$ROOT/csrc/p12_v2.cu" -o "$ROOT/csrc/libp12_v2.so"
  "$NVCC" -O3 -arch="${CUDA_ARCH}" --shared --cudart shared -Xcompiler -fPIC \
    "$ROOT/csrc/p12_moe.cu" -o "$ROOT/csrc/libp12_moe.so"
  "$NVCC" -O3 -arch="${CUDA_ARCH}" --shared --cudart shared -Xcompiler -fPIC \
    "$ROOT/csrc/p12_kv.cu" -o "$ROOT/csrc/libp12_kv.so"
  "$NVCC" -O3 -arch="${CUDA_ARCH}" --shared --cudart shared -Xcompiler "-fPIC -fopenmp" \
    "$ROOT/csrc/p12_ple.cu" -o "$ROOT/csrc/libp12_ple.so"
  "$NVCC" -O3 -arch="${CUDA_ARCH}" --shared --cudart shared -Xcompiler -fPIC \
    "$ROOT/csrc/sm70_fp8_decode.cu" -o "$ROOT/csrc/libsm70_fp8_decode.so"
else
  echo "NOTE: nvcc not found; skipping CUDA kernels and building CPU packer (libp12_cpu.so) only." >&2
fi

if ! "${CC_BIN:-cc}" -O3 -march=native -fopenmp -shared -fPIC \
    "$ROOT/csrc/p12_cpu.c" -o "$ROOT/csrc/libp12_cpu.so" 2>/dev/null; then
  echo "NOTE: OpenMP build failed (e.g. Apple clang); building scalar libp12_cpu.so without -fopenmp." >&2
  "${CC_BIN:-cc}" -O3 -shared -fPIC \
    "$ROOT/csrc/p12_cpu.c" -o "$ROOT/csrc/libp12_cpu.so"
fi

mkdir -p "$ROOT/python/yuzuri_1cat/_libs"
BUILT_LIBS=("$ROOT/csrc/libp12_cpu.so")
if [[ -n "$NVCC" ]]; then
  BUILT_LIBS+=(
    "$ROOT/csrc/libp12_v2.so" "$ROOT/csrc/libp12_moe.so"
    "$ROOT/csrc/libp12_kv.so" "$ROOT/csrc/libp12_ple.so"
    "$ROOT/csrc/libsm70_fp8_decode.so"
  )
fi
echo "Built:"
ls -lh "${BUILT_LIBS[@]}"
cp -f "${BUILT_LIBS[@]}" "$ROOT/python/yuzuri_1cat/_libs/"

if [[ -z "${PYTHON:-}" ]]; then
  if [[ -n "${VIRTUAL_ENV:-}" && -x "$VIRTUAL_ENV/bin/python" ]]; then
    PYTHON="$VIRTUAL_ENV/bin/python"
  else
    PYTHON="python3"
  fi
fi

if [[ "${INSTALL_PLUGIN:-0}" == "1" ]]; then
  echo ""
  echo "Installing LLM-Fold12 as a vLLM plugin (vllm.general_plugins: llm_fold12)..."
  if "$PYTHON" -m pip --version >/dev/null 2>&1; then
    "$PYTHON" -m pip install --no-build-isolation --no-deps -e "$ROOT"
  elif command -v uv >/dev/null 2>&1; then
    uv pip install --python "$PYTHON" --no-build-isolation --no-deps -e "$ROOT"
  else
    echo "ERROR: neither pip nor uv found for $PYTHON." >&2
    exit 1
  fi
fi

echo ""
echo "Using Python: $PYTHON"
if ! "$PYTHON" -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)" 2>/dev/null; then
  echo "WARNING: $PYTHON does not have CUDA-enabled PyTorch; GPU kernel tests will be SKIPPED!" >&2
  echo "         Set PYTHON=/path/to/venv/bin/python to run the full CUDA bit-exact test suite." >&2
fi
echo "Running unit tests..."
PYTHONPATH="$ROOT/python" "$PYTHON" -m unittest discover -s "$ROOT/tests" -v
echo ""
echo "Tip: install as a vLLM plugin (no PYTHONPATH needed) with:"
echo "  pip install --no-build-isolation --no-deps -e $ROOT"
