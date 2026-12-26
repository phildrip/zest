#!/usr/bin/env bash
# Compiles all 4 Real-World Hetero Soak Core Zest (`-fzest`) GPU kernels zero-LLVM to
# AMD AMDGCN `gfx90c` ELF64 `.hsaco` (`ZEST_SSA_AMDGCN=1`), rejecting any backend
# fallback or VGPR scratch spill (`scratch=[1-9]`).
#
# Usage:
#   ZEST=/path/to/zest ./benchmarks/build_hetero_soak_kernels.sh [OUT_DIR]
#
# Environment variables (no hardcoded user paths):
#   ZEST    — path to `zest` compiler (default: <repo>/zest-out/bin/zest or $PATH)
#   OUT_DIR — output directory if $1 is not provided (default: $TMPDIR/zest-hetero-soak-kernels)
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
if [ -z "${ZEST:-}" ]; then
  if [ -x "${REPO_ROOT}/zest-out/bin/zest" ]; then
    ZEST="${REPO_ROOT}/zest-out/bin/zest"
  else
    ZEST="$(command -v zest || true)"
  fi
fi
if [ -z "$ZEST" ] || [ ! -x "$ZEST" ]; then
  echo "error: zest compiler not found; set ZEST=/path/to/zest" >&2
  exit 1
fi

OUT_DIR="${1:-${OUT_DIR:-${TMPDIR:-/tmp}/zest-hetero-soak-kernels}}"
LIB_DIR="${REPO_ROOT}/lib"
SRC_DIR="${REPO_ROOT}/benchmarks/gpu_kernels_src/hetero"

mkdir -p "$OUT_DIR"

echo "=== Building Real-World Hetero Soak Core Zest GPU Kernels (gfx90c .hsaco) ==="
echo "ZEST=${ZEST}"
echo "OUT_DIR=${OUT_DIR}"

amd_ok=0
amd_total=0

compile_amd() {
  local name="$1"
  local src="${SRC_DIR}/${name}.zest"
  local out_h="${OUT_DIR}/${name}.hsaco"
  amd_total=$((amd_total + 1))

  local stats
  if stats=$(ZEST_SSA_STATS=1 ZEST_SSA_AMDGCN=1 "$ZEST" build-obj -fzest -fno-llvm -target spirv64-vulkan-none -O ReleaseFast --zig-lib-dir "$LIB_DIR" "$src" -femit-bin="$out_h" 2>&1); then
    if [ -s "$out_h" ] && ! echo "$stats" | grep -q 'ZEST_SSA fallback'; then
      local ainfo
      ainfo="$(echo "$stats" | grep 'ZEST_SSA compiled' || true)"
      if echo "$ainfo" | grep -qE 'scratch=[1-9][0-9]*'; then
        echo "  [AMDGCN] ${name}: FAIL (scratch spill!) ${ainfo}"
        rm -f "$out_h"
        return 1
      fi
      amd_ok=$((amd_ok + 1))
      local bytes
      bytes=$(wc -c < "$out_h")
      echo "  [AMDGCN] ${name}: OK (${bytes} B) ${ainfo}"
    else
      echo "  [AMDGCN] ${name}: FAIL (fallback/empty) $(echo "$stats" | head -n 8)"
      rm -f "$out_h"
      return 1
    fi
  else
    echo "  [AMDGCN] ${name}: FAIL $(echo "$stats" | head -n 16)"
    rm -f "$out_h"
    return 1
  fi
}

for k in \
  hetero_img_filter \
  hetero_cosine_sim \
  hetero_stencil_2d \
  hetero_mel_proj; do
  compile_amd "$k"
done

echo "=== Summary: AMDGCN=${amd_ok}/${amd_total} (0 fallbacks, 0 spills) ==="
if [ "$amd_ok" -ne "$amd_total" ]; then
  exit 1
fi
