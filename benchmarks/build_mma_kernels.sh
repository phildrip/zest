#!/usr/bin/env bash
# Compiles the 32-entry Tensor Core `m16n8k16` FP16->FP32 GEMM schedule bank from
# ONE unchanged Core Zest source (`benchmarks/gpu_kernels_src/gemm_mma_f16.zest`) plus
# the deterministic Split-K reduction kernel (`benchmarks/gpu_kernels_src/splitk_reduce.zest`)
# via zero-LLVM `ZEST_SSA_PTX=1` and validates every kernel with `ptxas` for
# both `sm_86` and `sm_89` when `ptxas` is installed.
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

OUT_DIR="${OUT_DIR:-${TMPDIR:-/tmp}/zest-mma-gen}"
PTXAS="${PTXAS:-$(command -v ptxas || true)}"
LIB_DIR="${REPO_ROOT}/lib"
KERNEL_MOD="${REPO_ROOT}/benchmarks/gpu_kernels_src/gemm_mma_f16.zest"
REDUCE_SRC="${REPO_ROOT}/benchmarks/gpu_kernels_src/splitk_reduce.zest"
NUM_SCHEDS=32

mkdir -p "$OUT_DIR"

echo "=== Compiling ${NUM_SCHEDS} Tensor Core MMA GEMM schedules from gemm_mma_f16.zest ==="
echo "ZEST=${ZEST}"
echo "OUT_DIR=${OUT_DIR}"
echo "PTXAS=${PTXAS:-<none>}"

ptx_ok=0
ptxas_pass=0
ptxas_total=0
declare -a DYN_SMEM_ARR

for i in $(seq 0 $((NUM_SCHEDS - 1))); do
  DYN_SMEM_ARR[$i]=0
  WRAP="${OUT_DIR}/mma_${i}.zest"
  cat > "$WRAP" <<EOF
const sched = @import("std").zest.gpu.schedule;
const mma_gemm = @import("gemm_mma_f16");
const K = mma_gemm.Kernel(sched.default_mma_gemm_schedules[${i}]);
export fn main() callconv(.{ .spirv_kernel = .{ .x = K.workgroup_x, .y = K.workgroup_y, .z = K.workgroup_z } }) void {
    K.run();
}
EOF

  echo "--- MMA Schedule ${i} ---"
  if stats=$(ZEST_SSA_STATS=1 ZEST_SSA_PTX=1 "$ZEST" build-obj -fzest -fno-llvm -target spirv64-vulkan-none -O ReleaseFast --zig-lib-dir "$LIB_DIR" --dep gemm_mma_f16 -Mroot="$WRAP" -Mgemm_mma_f16="$KERNEL_MOD" -femit-bin="${OUT_DIR}/mma_${i}.ptx" 2>&1); then
    if [ -s "${OUT_DIR}/mma_${i}.ptx" ] && ! echo "$stats" | grep -q 'ZEST_SSA fallback'; then
      mma_cnt=$(grep -c 'mma\.sync\.aligned\.m16n8k16\.row\.col\.f32\.f16\.f16\.f32' "${OUT_DIR}/mma_${i}.ptx" || true)
      cp_cnt=$(grep -c 'cp\.async\.cg\.shared\.global\.L2::128B' "${OUT_DIR}/mma_${i}.ptx" || true)
      ldm_cnt=$(grep -c 'ldmatrix\.sync\.aligned\.m8n8\.' "${OUT_DIR}/mma_${i}.ptx" || true)
      target_line=$(grep -m1 '^\.target ' "${OUT_DIR}/mma_${i}.ptx" || true)
      ptx_info="$(echo "$stats" | grep 'ZEST_SSA compiled' || true)"
      if echo "$ptx_info" | grep -q 'smem=[0-9]*B(dynamic)'; then
        dyn_bytes="$(echo "$ptx_info" | sed -n 's/.*smem=\([0-9]*\)B(dynamic).*/\1/p')"
        DYN_SMEM_ARR[$i]="${dyn_bytes:-0}"
      fi
      echo "  PTX   : OK  ${target_line} mma=${mma_cnt} cp_async=${cp_cnt} ldmatrix=${ldm_cnt} dyn_smem=${DYN_SMEM_ARR[$i]}B ${ptx_info}"
      if [ "$mma_cnt" -eq 0 ]; then
        echo "  PTX   : FAIL (no mma.sync emitted)"
        rm -f "${OUT_DIR}/mma_${i}.ptx"
        continue
      fi
      ptx_ok=$((ptx_ok + 1))

      if [ -n "$PTXAS" ] && [ -x "$PTXAS" ]; then
        for arch in sm_86 sm_89; do
          ptxas_total=$((ptxas_total + 1))
          if ptxas_out=$("$PTXAS" "--gpu-name=${arch}" -v "${OUT_DIR}/mma_${i}.ptx" -o "${OUT_DIR}/mma_${i}_${arch}.cubin" 2>&1); then
            if echo "$ptxas_out" | grep -qiE 'warning|[1-9][0-9]* bytes (stack frame|spill stores|spill loads)'; then
              echo "  ptxas(${arch}): FAIL (warning or spill) ${ptxas_out}"
            else
              reg_line="$(echo "$ptxas_out" | grep -E 'Used [0-9]+ registers' | tr '\n' ' ' | sed 's/  */ /g')"
              echo "  ptxas(${arch}): PASS ${reg_line}"
              ptxas_pass=$((ptxas_pass + 1))
            fi
          else
            echo "  ptxas(${arch}): FAIL ${ptxas_out}"
          fi
        done
      fi
    else
      echo "  PTX   : FAIL (fallback or empty) $(echo "$stats" | head -n 5)"
      rm -f "${OUT_DIR}/mma_${i}.ptx"
    fi
  else
    echo "  PTX   : FAIL $(echo "$stats" | head -n 10)"
    rm -f "${OUT_DIR}/mma_${i}.ptx"
  fi
done

echo "--- Split-K Reduction Kernel (splitk_reduce.zest) ---"
reduce_ok=0
if stats=$(ZEST_SSA_STATS=1 ZEST_SSA_PTX=1 "$ZEST" build-obj -fzest -fno-llvm -target spirv64-vulkan-none -O ReleaseFast --zig-lib-dir "$LIB_DIR" "$REDUCE_SRC" -femit-bin="${OUT_DIR}/splitk_reduce.ptx" 2>&1); then
  if [ -s "${OUT_DIR}/splitk_reduce.ptx" ] && ! echo "$stats" | grep -q 'ZEST_SSA fallback'; then
    ptx_info="$(echo "$stats" | grep 'ZEST_SSA compiled' || true)"
    echo "  PTX   : OK  ${ptx_info}"
    reduce_ok=1
    if [ -n "$PTXAS" ] && [ -x "$PTXAS" ]; then
      for arch in sm_86 sm_89; do
        ptxas_total=$((ptxas_total + 1))
        if ptxas_out=$("$PTXAS" "--gpu-name=${arch}" -v "${OUT_DIR}/splitk_reduce.ptx" -o "${OUT_DIR}/splitk_reduce_${arch}.cubin" 2>&1); then
          if echo "$ptxas_out" | grep -qiE 'warning|[1-9][0-9]* bytes (stack frame|spill stores|spill loads)'; then
            echo "  ptxas(${arch}): FAIL (warning or spill) ${ptxas_out}"
          else
            reg_line="$(echo "$ptxas_out" | grep -E 'Used [0-9]+ registers' | tr '\n' ' ' | sed 's/  */ /g')"
            echo "  ptxas(${arch}): PASS ${reg_line}"
            ptxas_pass=$((ptxas_pass + 1))
          fi
        else
          echo "  ptxas(${arch}): FAIL ${ptxas_out}"
        fi
      done
    fi
  else
    echo "  PTX   : FAIL (fallback or empty) $(echo "$stats" | head -n 5)"
    rm -f "${OUT_DIR}/splitk_reduce.ptx"
  fi
else
  echo "  PTX   : FAIL $(echo "$stats" | head -n 10)"
  rm -f "${OUT_DIR}/splitk_reduce.ptx"
fi

if [ -n "$PTXAS" ] && [ -x "$PTXAS" ]; then
  echo "=== Summary: PTX=${ptx_ok}/${NUM_SCHEDS} reduce=${reduce_ok}/1 ptxas=${ptxas_pass}/${ptxas_total} ==="
  if [ "$ptx_ok" -ne "$NUM_SCHEDS" ] || [ "$reduce_ok" -ne 1 ] || [ "$ptxas_pass" -ne "$ptxas_total" ]; then
    exit 1
  fi
else
  echo "=== Summary: PTX=${ptx_ok}/${NUM_SCHEDS} reduce=${reduce_ok}/1 (ptxas not installed on this host) ==="
  if [ "$ptx_ok" -ne "$NUM_SCHEDS" ] || [ "$reduce_ok" -ne 1 ]; then
    exit 1
  fi
fi

MANIFEST="${OUT_DIR}/manifest.zig"
{
  echo "// Auto-generated by benchmarks/build_mma_kernels.sh — do not edit."
  echo "pub const count: usize = ${NUM_SCHEDS};"
  echo "pub const ptx_z: [count]?[:0]const u8 = .{"
  for i in $(seq 0 $((NUM_SCHEDS - 1))); do
    if [ -s "${OUT_DIR}/mma_${i}.ptx" ]; then
      echo "    @embedFile(\"mma_${i}.ptx\"),"
    else
      echo "    null,"
    fi
  done
  echo "};"
  echo "pub const dynamic_shared_bytes: [count]u32 = .{"
  for i in $(seq 0 $((NUM_SCHEDS - 1))); do
    echo "    ${DYN_SMEM_ARR[$i]},"
  done
  echo "};"
  echo "pub const splitk_reduce_ptx_z: [:0]const u8 = @embedFile(\"splitk_reduce.ptx\");"
} > "$MANIFEST"
echo "=== Wrote ${MANIFEST} ==="
