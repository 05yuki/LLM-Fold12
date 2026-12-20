#!/usr/bin/env bash
set -euo pipefail
MOD_DIR="$(cd "$(dirname "$0")" && pwd)"
FOLD12_ROOT="$(cd "$MOD_DIR/.." && pwd)"
TARGET="${1:-$HOME/1CatRT}"
echo "[1catrt_mod] Applying patch + overlay to $TARGET (base $(cat "$MOD_DIR/base_commit.txt"))"
git -C "$TARGET" apply --check "$MOD_DIR/1catrt_p12_mod.patch"
git -C "$TARGET" apply "$MOD_DIR/1catrt_p12_mod.patch"
if [[ -d "$MOD_DIR/overlay" ]]; then
  cp -a "$MOD_DIR/overlay/." "$TARGET/"
fi
cp -f "$FOLD12_ROOT/csrc/p12_moe.cu" "$TARGET/csrc/sm70/kernels/moe/p12_moe_kernel.cuh"
cp -f "$FOLD12_ROOT/csrc/p12_common.cuh" "$TARGET/csrc/sm70/kernels/moe/p12_common.cuh"
echo "[1catrt_mod] Done. Rebuild lib1cat_sm70.so and cargo build --release --bin onecat."
