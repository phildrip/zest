#!/usr/bin/env bash
# Rebuilds website/wasm/zest_demo.wasm from Core .zest (zest_demo.zest) + wasm_abi.zig
# and verifies the strict -fzest unit tests.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
ZIG="${ZIG:-${ROOT_DIR}/zig-out/bin/zig}"

echo "==> Running Core .zest (-fzest) unit tests..."
"${ZIG}" test -j4 -fzest "${SCRIPT_DIR}/zest_demo.zest"

echo "==> Compiling zest_demo.wasm (wasm32-freestanding, ReleaseSmall)..."
"${ZIG}" build-exe -j4 \
  -target wasm32-freestanding \
  -fno-entry \
  -rdynamic \
  -fno-compiler-rt \
  -OReleaseSmall \
  -femit-bin="${SCRIPT_DIR}/zest_demo.wasm" \
  "${SCRIPT_DIR}/wasm_abi.zig"

ls -lh "${SCRIPT_DIR}/zest_demo.wasm"
file "${SCRIPT_DIR}/zest_demo.wasm"
