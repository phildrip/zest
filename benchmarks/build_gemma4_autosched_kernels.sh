#!/usr/bin/env bash
# Compiles all schedule variants for the 3 hottest Gemma-4 26B-A4B Core Zest kernels
# (`gemma4_q4_gemv`, `gemma4_moe_gate_up_geglu`, `gemma4_moe_down_sum`) plus the 7
# remaining default kernels into an external output directory.
#
# Single source of truth: generated wrappers read `(rows_per_wg, wg_x)` directly from
# `std.zest.gpu.schedule.default_*_schedules[idx]` instead of duplicating tuples in bash.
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

OUT_DIR="${OUT_DIR:-${TMPDIR:-/tmp}/zest-gemma4-autosched}"
PTXAS="${PTXAS:-$(command -v ptxas || true)}"
PTXAS_ARCH="${PTXAS_ARCH:-sm_89}"
LIB_DIR="${REPO_ROOT}/lib"
SRC_DIR="${REPO_ROOT}/benchmarks/gpu_kernels_src/gemma4"

mkdir -p "$OUT_DIR"

echo "=== Compiling Gemma-4 26B-A4B Auto-Scheduled Kernels ==="
echo "ZEST=${ZEST}"
echo "OUT_DIR=${OUT_DIR}"
echo "PTXAS=${PTXAS:-<none>} (arch=${PTXAS_ARCH})"

compile_amdgcn_standalone() {
  local name="$1"
  local src="${SRC_DIR}/${name}.zest"
  local out="${OUT_DIR}/${name}.hsaco"
  local stats
  if stats=$(ZEST_SSA_STATS=1 ZEST_SSA_AMDGCN=1 "$ZEST" build-obj -fzest -fno-llvm -target spirv64-vulkan-none -O ReleaseFast --zig-lib-dir "$LIB_DIR" "$src" -femit-bin="$out" 2>&1); then
    if [ -s "$out" ] && ! echo "$stats" | grep -q 'ZEST_SSA fallback'; then
      echo "  [AMDGCN] ${name}: OK  $(echo "$stats" | grep 'ZEST_SSA compiled' || true)"
    else
      echo "  [AMDGCN] ${name}: FAIL (fallback) $(echo "$stats" | head -n 1)"
      rm -f "$out"
      return 1
    fi
  else
    echo "  [AMDGCN] ${name}: FAIL $(echo "$stats" | head -n 1)"
    rm -f "$out"
    return 1
  fi
}

compile_variant() {
  local kind="$1"       # gemma4_q4_gemv | gemma4_moe_gate_up_geglu | gemma4_moe_down_sum
  local bank_name="$2"  # default_q4_gemv_schedules | default_moe_gate_up_schedules | default_moe_down_schedules
  local idx="$3"
  local do_amd="$4"     # 1 = compile AMDGCN .hsaco
  local do_ptx="$5"     # 1 = compile PTX .ptx
  local wrap="${OUT_DIR}/${kind}_s${idx}.zest"
  cat > "$wrap" <<EOF
const sched = @import("std").zest.gpu.schedule;
const kmod = @import("kmod");
const S = sched.${bank_name}[${idx}];
const K = kmod.Kernel(S.rows_per_wg, S.wg_x);
export fn main() callconv(.{ .spirv_kernel = .{ .x = K.workgroup_x, .y = 1, .z = 1 } }) void {
    K.run();
}
EOF

  if [ "$do_amd" = "1" ]; then
    local out_h="${OUT_DIR}/${kind}_s${idx}.hsaco"
    local stats
    if stats=$(ZEST_SSA_STATS=1 ZEST_SSA_AMDGCN=1 "$ZEST" build-obj -fzest -fno-llvm -target spirv64-vulkan-none -O ReleaseFast --zig-lib-dir "$LIB_DIR" --dep kmod -Mroot="$wrap" -Mkmod="${SRC_DIR}/${kind}.zest" -femit-bin="$out_h" 2>&1); then
      if [ -s "$out_h" ] && ! echo "$stats" | grep -q 'ZEST_SSA fallback'; then
        echo "  [AMDGCN] ${kind}_s${idx}: OK  $(echo "$stats" | grep 'ZEST_SSA compiled' || true)"
      else
        echo "  [AMDGCN] ${kind}_s${idx}: FAIL (fallback) $(echo "$stats" | head -n 1)"
        rm -f "$out_h"
      fi
    else
      echo "  [AMDGCN] ${kind}_s${idx}: FAIL $(echo "$stats" | head -n 1)"
      rm -f "$out_h"
    fi
  fi

  if [ "$do_ptx" = "1" ]; then
    local out_p="${OUT_DIR}/${kind}_s${idx}.ptx"
    local out_c="${OUT_DIR}/${kind}_s${idx}.cubin"
    local stats
    if stats=$(ZEST_SSA_STATS=1 ZEST_SSA_PTX=1 "$ZEST" build-obj -fzest -fno-llvm -target spirv64-vulkan-none -O ReleaseFast --zig-lib-dir "$LIB_DIR" --dep kmod -Mroot="$wrap" -Mkmod="${SRC_DIR}/${kind}.zest" -femit-bin="$out_p" 2>&1); then
      if [ -s "$out_p" ] && ! echo "$stats" | grep -q 'ZEST_SSA fallback'; then
        local pinfo
        pinfo="$(echo "$stats" | grep 'ZEST_SSA compiled' || true)"
        if [ -n "$PTXAS" ] && [ -x "$PTXAS" ]; then
          local pout
          if pout=$("$PTXAS" "--gpu-name=${PTXAS_ARCH}" -v "$out_p" -o "$out_c" 2>&1); then
            local rline
            rline="$(echo "$pout" | grep -E 'Used [0-9]+ registers|spill' | tr '\n' ' ' | sed 's/  */ /g')"
            echo "  [PTX   ] ${kind}_s${idx}: OK  ${pinfo} | ptxas(${PTXAS_ARCH}): ${rline}"
          else
            echo "  [PTX   ] ${kind}_s${idx}: FAIL (ptxas) ${pout}"
            rm -f "$out_p" "$out_c"
          fi
        else
          echo "  [PTX   ] ${kind}_s${idx}: OK  ${pinfo}"
        fi
      else
        echo "  [PTX   ] ${kind}_s${idx}: FAIL (fallback) $(echo "$stats" | head -n 1)"
        rm -f "$out_p"
      fi
    else
      echo "  [PTX   ] ${kind}_s${idx}: FAIL $(echo "$stats" | head -n 1)"
      rm -f "$out_p"
    fi
  fi
}

echo "--- Default 12 Gemma-4 Kernels (AMDGCN) ---"
for k in \
  gemma4_q4_gemv \
  gemma4_moe_gate_up_geglu \
  gemma4_moe_down_sum \
  gemma4_rmsnorm \
  gemma4_rope_qknorm \
  gemma4_attn_decode \
  gemma4_geglu \
  gemma4_router_top8 \
  gemma4_residual_scale \
  gemma4_argmax \
  gemma4_res_triple_rmsnorm \
  gemma4_ffn_post_fuse; do
  compile_amdgcn_standalone "$k"
done

echo "--- gemma4_q4_gemv Schedule Bank (13 variants; Wave32 indices 8..9 = PTX only) ---"
for i in $(seq 0 7); do compile_variant gemma4_q4_gemv default_q4_gemv_schedules "$i" 1 1; done
for i in 8 9; do compile_variant gemma4_q4_gemv default_q4_gemv_schedules "$i" 0 1; done
for i in 10 11 12; do compile_variant gemma4_q4_gemv default_q4_gemv_schedules "$i" 1 1; done

echo "--- gemma4_moe_gate_up_geglu Schedule Bank (6 variants) ---"
for i in $(seq 0 5); do compile_variant gemma4_moe_gate_up_geglu default_moe_gate_up_schedules "$i" 1 0; done

echo "--- gemma4_moe_down_sum Schedule Bank (9 variants) ---"
for i in $(seq 0 8); do compile_variant gemma4_moe_down_sum default_moe_down_schedules "$i" 1 0; done

echo "=== Done: ${OUT_DIR} ==="
