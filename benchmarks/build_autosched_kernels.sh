#!/usr/bin/env bash
# Compiles the 8-entry GEMM schedule bank from ONE unchanged Core Zest source
# (`benchmarks/gpu_kernels_src/gemm_portable.zest`) across AMDGCN, SPIR-V, PTX,
# and MSL into an external output directory (keeping git free of binary blobs).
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

OUT_DIR="${OUT_DIR:-${TMPDIR:-/tmp}/zest-autosched-gen}"
PTXAS="${PTXAS:-$(command -v ptxas || true)}"
PTXAS_ARCH="${PTXAS_ARCH:-sm_89}"
LIB_DIR="${REPO_ROOT}/lib"
KERNEL_MOD="${REPO_ROOT}/benchmarks/gpu_kernels_src/gemm_portable.zest"
NUM_SCHEDS=8

mkdir -p "$OUT_DIR"

echo "=== Compiling ${NUM_SCHEDS} GEMM schedules from gemm_portable.zest ==="
echo "ZEST=${ZEST}"
echo "OUT_DIR=${OUT_DIR}"
echo "PTXAS=${PTXAS:-<none>} (arch=${PTXAS_ARCH})"

amd_ok=0
spv_ok=0
ptx_ok=0
msl_ok=0

for i in $(seq 0 $((NUM_SCHEDS - 1))); do
  WRAP="${OUT_DIR}/k_${i}.zest"
  cat > "$WRAP" <<EOF
const sched = @import("std").zest.gpu.schedule;
const portable = @import("gemm_portable");
const K = portable.Kernel(sched.default_gemm_schedules[${i}]);
export fn main() callconv(.{ .spirv_kernel = .{ .x = K.workgroup_x, .y = K.workgroup_y, .z = K.workgroup_z } }) void {
    K.run();
}
EOF

  echo "--- Schedule ${i} ---"

  if stats=$(ZEST_SSA_STATS=1 ZEST_SSA_AMDGCN=1 "$ZEST" build-obj -fzest -fno-llvm -target spirv64-vulkan-none -O ReleaseFast --zig-lib-dir "$LIB_DIR" --dep gemm_portable -Mroot="$WRAP" -Mgemm_portable="$KERNEL_MOD" -femit-bin="${OUT_DIR}/k_${i}.hsaco" 2>&1); then
    if [ -s "${OUT_DIR}/k_${i}.hsaco" ] && ! echo "$stats" | grep -q 'ZEST_SSA fallback'; then
      echo "  AMDGCN: OK  $(echo "$stats" | grep 'ZEST_SSA compiled' || true)"
      amd_ok=$((amd_ok + 1))
    else
      echo "  AMDGCN: FAIL (fallback or empty) $(echo "$stats" | head -n 1)"
      rm -f "${OUT_DIR}/k_${i}.hsaco"
    fi
  else
    echo "  AMDGCN: FAIL $(echo "$stats" | head -n 1)"
    rm -f "${OUT_DIR}/k_${i}.hsaco"
  fi

  if stats=$(ZEST_SSA_STATS=1 ZEST_SSA_SPIRV=1 "$ZEST" build-obj -fzest -fno-llvm -target spirv64-vulkan-none -O ReleaseFast --zig-lib-dir "$LIB_DIR" --dep gemm_portable -Mroot="$WRAP" -Mgemm_portable="$KERNEL_MOD" -femit-bin="${OUT_DIR}/k_${i}.spv" 2>&1); then
    if [ -s "${OUT_DIR}/k_${i}.spv" ] && ! echo "$stats" | grep -q 'ZEST_SSA fallback'; then
      echo "  SPIRV : OK  $(echo "$stats" | grep 'ZEST_SSA compiled' || true)"
      spv_ok=$((spv_ok + 1))
    else
      echo "  SPIRV : FAIL (fallback or empty) $(echo "$stats" | head -n 1)"
      rm -f "${OUT_DIR}/k_${i}.spv"
    fi
  else
    echo "  SPIRV : FAIL $(echo "$stats" | head -n 1)"
    rm -f "${OUT_DIR}/k_${i}.spv"
  fi

  if stats=$(ZEST_SSA_STATS=1 ZEST_SSA_PTX=1 "$ZEST" build-obj -fzest -fno-llvm -target spirv64-vulkan-none -O ReleaseFast --zig-lib-dir "$LIB_DIR" --dep gemm_portable -Mroot="$WRAP" -Mgemm_portable="$KERNEL_MOD" -femit-bin="${OUT_DIR}/k_${i}.ptx" 2>&1); then
    if [ -s "${OUT_DIR}/k_${i}.ptx" ] && ! echo "$stats" | grep -q 'ZEST_SSA fallback'; then
      ptx_info="$(echo "$stats" | grep 'ZEST_SSA compiled' || true)"
      if [ -n "$PTXAS" ] && [ -x "$PTXAS" ]; then
        if ptxas_out=$("$PTXAS" "--gpu-name=${PTXAS_ARCH}" -v "${OUT_DIR}/k_${i}.ptx" -o "${OUT_DIR}/k_${i}.cubin" 2>&1); then
          reg_line="$(echo "$ptxas_out" | grep -E 'Used [0-9]+ registers|spill' | tr '\n' ' ' | sed 's/  */ /g')"
          echo "  PTX   : OK  ${ptx_info} | ptxas(${PTXAS_ARCH}): ${reg_line}"
          ptx_ok=$((ptx_ok + 1))
        else
          echo "  PTX   : FAIL (ptxas) ${ptxas_out}"
          rm -f "${OUT_DIR}/k_${i}.ptx" "${OUT_DIR}/k_${i}.cubin"
        fi
      else
        echo "  PTX   : OK  ${ptx_info}"
        ptx_ok=$((ptx_ok + 1))
      fi
    else
      echo "  PTX   : FAIL (fallback or empty) $(echo "$stats" | head -n 1)"
      rm -f "${OUT_DIR}/k_${i}.ptx"
    fi
  else
    echo "  PTX   : FAIL $(echo "$stats" | head -n 1)"
    rm -f "${OUT_DIR}/k_${i}.ptx"
  fi

  if stats=$(ZEST_SSA_STATS=1 ZEST_SSA_MSL=1 "$ZEST" build-obj -fzest -fno-llvm -target spirv64-vulkan-none -O ReleaseFast --zig-lib-dir "$LIB_DIR" --dep gemm_portable -Mroot="$WRAP" -Mgemm_portable="$KERNEL_MOD" -femit-bin="${OUT_DIR}/k_${i}.metal" 2>&1); then
    if [ -s "${OUT_DIR}/k_${i}.metal" ] && ! echo "$stats" | grep -q 'ZEST_SSA fallback'; then
      echo "  MSL   : OK  $(echo "$stats" | grep 'ZEST_SSA compiled' || true)"
      msl_ok=$((msl_ok + 1))
    else
      echo "  MSL   : FAIL (fallback or empty) $(echo "$stats" | head -n 1)"
      rm -f "${OUT_DIR}/k_${i}.metal"
    fi
  else
    echo "  MSL   : FAIL $(echo "$stats" | head -n 1)"
    rm -f "${OUT_DIR}/k_${i}.metal"
  fi
done

echo "=== Summary: AMDGCN=${amd_ok}/${NUM_SCHEDS} SPIRV=${spv_ok}/${NUM_SCHEDS} PTX=${ptx_ok}/${NUM_SCHEDS} MSL=${msl_ok}/${NUM_SCHEDS} (total=$((amd_ok + spv_ok + ptx_ok + msl_ok))/$((NUM_SCHEDS * 4))) ==="

# Emit a tiny Zig manifest so gpu_autosched_bench.zig can @embedFile all compiled
# schedule artifacts cleanly while keeping zero binary blobs in git.
MANIFEST="${OUT_DIR}/manifest.zig"
{
  echo "// Auto-generated by benchmarks/build_autosched_kernels.sh — do not edit."
  echo "pub const count: usize = ${NUM_SCHEDS};"
  echo "pub const hsaco: [count]?[]const u8 = .{"
  for i in $(seq 0 $((NUM_SCHEDS - 1))); do
    if [ -s "${OUT_DIR}/k_${i}.hsaco" ]; then
      echo "    @embedFile(\"k_${i}.hsaco\"),"
    else
      echo "    null,"
    fi
  done
  echo "};"
  echo "pub const spv: [count]?[]const u8 = .{"
  for i in $(seq 0 $((NUM_SCHEDS - 1))); do
    if [ -s "${OUT_DIR}/k_${i}.spv" ]; then
      echo "    @embedFile(\"k_${i}.spv\"),"
    else
      echo "    null,"
    fi
  done
  echo "};"
  echo "pub const ptx_z: [count]?[:0]const u8 = .{"
  for i in $(seq 0 $((NUM_SCHEDS - 1))); do
    if [ -s "${OUT_DIR}/k_${i}.ptx" ]; then
      echo "    @embedFile(\"k_${i}.ptx\"),"
    else
      echo "    null,"
    fi
  done
  echo "};"
} > "$MANIFEST"
echo "=== Wrote ${MANIFEST} ==="
