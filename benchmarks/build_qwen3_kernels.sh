#!/usr/bin/env bash
# Compiles all pure Core Zest (`-fzest`) Qwen3 GPU kernels zero-LLVM to BOTH:
#   - NVIDIA PTX 7.8 (`ZEST_SSA_PTX=1`), validated with `ptxas` on `sm_86` & `sm_89` (0 spills!)
#   - AMD AMDGCN `gfx90c` ELF64 `.hsaco` (`ZEST_SSA_AMDGCN=1`)
# and emits a self-contained `qwen3_manifest.zig` embedding every PTX & HSACO artifact.
#
# Environment variables (no hardcoded user paths):
#   ZEST    — path to `zest` compiler (default: <repo>/zest-out/bin/zest or $PATH)
#   PTXAS   — path to NVIDIA `ptxas` for cubin verification (optional if absent)
#   OUT_DIR — output directory for compiled kernels + manifest (default: $TMPDIR/zest-qwen3-kernels)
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

OUT_DIR="${OUT_DIR:-${TMPDIR:-/tmp}/zest-qwen3-kernels}"
PTXAS="${PTXAS:-$(command -v ptxas || true)}"
LIB_DIR="${REPO_ROOT}/lib"
SRC_DIR="${REPO_ROOT}/benchmarks/gpu_kernels_src/qwen3"

mkdir -p "$OUT_DIR"

echo "=== Building Qwen3 Cross-Backend Core Zest GPU Kernels ==="
echo "ZEST=${ZEST}"
echo "OUT_DIR=${OUT_DIR}"
echo "PTXAS=${PTXAS:-<none>}"

ptx_ok=0
ptx_total=0
ptxas_ok=0
ptxas_total=0
amd_ok=0
amd_total=0

compile_ptx() {
  local name="$1"
  shift
  local out_p="${OUT_DIR}/${name}.ptx"
  ptx_total=$((ptx_total + 1))

  local stats
  if stats=$(ZEST_SSA_STATS=1 ZEST_SSA_PTX=1 "$ZEST" build-obj -fzest -fno-llvm -target spirv64-vulkan-none -O ReleaseFast --zig-lib-dir "$LIB_DIR" "$@" -femit-bin="$out_p" 2>&1); then
    if [ -s "$out_p" ] && ! echo "$stats" | grep -q 'ZEST_SSA fallback'; then
      local pinfo
      pinfo="$(echo "$stats" | grep 'ZEST_SSA compiled' || true)"
      ptx_ok=$((ptx_ok + 1))
      if [ -n "$PTXAS" ] && [ -x "$PTXAS" ]; then
        local arch_summary=""
        for arch in sm_86 sm_89; do
          ptxas_total=$((ptxas_total + 1))
          local pout
          if pout=$("$PTXAS" "--gpu-name=${arch}" -v "$out_p" -o "${OUT_DIR}/${name}_${arch}.cubin" 2>&1); then
            if echo "$pout" | grep -qiE 'warning|[1-9][0-9]* bytes (stack frame|spill stores|spill loads)'; then
              echo "  [PTX   ] ${name} (${arch}): FAIL (warning/spill) ${pout}"
              rm -f "$out_p" "${OUT_DIR}/${name}_${arch}.cubin"
              return 1
            else
              local regs
              regs="$(echo "$pout" | grep -oE 'Used [0-9]+ registers' | head -n 1 || true)"
              local smem
              smem="$(echo "$pout" | grep -oE '[0-9]+ bytes smem' | head -n 1 || echo '0B smem')"
              arch_summary="${arch_summary} ${arch}=[${regs}, ${smem}, 0 spills]"
              ptxas_ok=$((ptxas_ok + 1))
            fi
          else
            echo "  [PTX   ] ${name} (${arch}): FAIL (ptxas) ${pout}"
            rm -f "$out_p" "${OUT_DIR}/${name}_${arch}.cubin"
            return 1
          fi
        done
        echo "  [PTX   ] ${name}: OK  ${pinfo} |${arch_summary}"
      else
        echo "  [PTX   ] ${name}: OK  ${pinfo}"
      fi
    else
      echo "  [PTX   ] ${name}: FAIL (fallback/empty) $(echo "$stats" | head -n 6)"
      rm -f "$out_p"
      return 1
    fi
  else
    echo "  [PTX   ] ${name}: FAIL $(echo "$stats" | head -n 12)"
    rm -f "$out_p"
    return 1
  fi
}

compile_amd() {
  local name="$1"
  shift
  local out_h="${OUT_DIR}/${name}.hsaco"
  amd_total=$((amd_total + 1))

  local stats
  if stats=$(ZEST_SSA_STATS=1 ZEST_SSA_AMDGCN=1 "$ZEST" build-obj -fzest -fno-llvm -target spirv64-vulkan-none -O ReleaseFast --zig-lib-dir "$LIB_DIR" "$@" -femit-bin="$out_h" 2>&1); then
    if [ -s "$out_h" ] && ! echo "$stats" | grep -q 'ZEST_SSA fallback'; then
      local ainfo
      ainfo="$(echo "$stats" | grep 'ZEST_SSA compiled' || true)"
      if echo "$ainfo" | grep -qE 'scratch=[1-9][0-9]*'; then
        echo "  [AMDGCN] ${name}: FAIL (scratch spill!) ${ainfo}"
        rm -f "$out_h"
        return 1
      fi
      amd_ok=$((amd_ok + 1))
      echo "  [AMDGCN] ${name}: OK  ${ainfo}"
    else
      echo "  [AMDGCN] ${name}: FAIL (fallback/empty) $(echo "$stats" | head -n 6)"
      rm -f "$out_h"
      return 1
    fi
  else
    echo "  [AMDGCN] ${name}: FAIL $(echo "$stats" | head -n 12)"
    rm -f "$out_h"
    return 1
  fi
}

echo "--- 1. Standalone Portable Kernels (PTX 7.8 + AMDGCN gfx90c) ---"
for k in \
  qwen3_embed_rmsnorm \
  qwen3_rmsnorm \
  qwen3_qknorm_rope_kv \
  qwen3_silu_mul \
  qwen3_f32_to_f16 \
  qwen3_argmax; do
  compile_ptx "$k" "${SRC_DIR}/${k}.zest"
  compile_amd "$k" "${SRC_DIR}/${k}.zest"
done

echo "--- 2. Subgroup-Specialized Decode & Attention Kernels ---"
make_wrap() {
  local path="$1"
  local body="$2"
  printf '%s\n' "$body" > "$path"
}

# GEMV overwrite & add_residual (PTX Wave32: 8 rows/CTA; AMDGCN Wave64: 4 rows/WG)
for mode in overwrite add_residual; do
  short="$mode"
  [ "$mode" = "add_residual" ] && short="add"

  w_ptx="${OUT_DIR}/wrap_gemv_${short}_ptx.zest"
  make_wrap "$w_ptx" "const kmod = @import(\"kmod\");
const K = kmod.Kernel(.${mode}, 256, 32);
export fn main() callconv(.{ .spirv_kernel = .{ .x = K.workgroup_x, .y = 1, .z = 1 } }) void {
    K.run();
}"
  compile_ptx "qwen3_f16_gemv_${short}" --dep kmod "-Mroot=${w_ptx}" "-Mkmod=${SRC_DIR}/qwen3_f16_gemv.zest"

  w_amd="${OUT_DIR}/wrap_gemv_${short}_amd.zest"
  make_wrap "$w_amd" "const kmod = @import(\"kmod\");
const K = kmod.Kernel(.${mode}, 256, 64);
export fn main() callconv(.{ .spirv_kernel = .{ .x = K.workgroup_x, .y = 1, .z = 1 } }) void {
    K.run();
}"
  compile_amd "qwen3_f16_gemv_${short}" --dep kmod "-Mroot=${w_amd}" "-Mkmod=${SRC_DIR}/qwen3_f16_gemv.zest"
done

# Fused Gate+Up+SwiGLU decode
w_gu_ptx="${OUT_DIR}/wrap_gate_up_ptx.zest"
make_wrap "$w_gu_ptx" 'const kmod = @import("kmod");
const K = kmod.Kernel(256, 32);
export fn main() callconv(.{ .spirv_kernel = .{ .x = K.workgroup_x, .y = 1, .z = 1 } }) void {
    K.run();
}'
compile_ptx "qwen3_f16_gate_up_swiglu" --dep kmod "-Mroot=${w_gu_ptx}" "-Mkmod=${SRC_DIR}/qwen3_f16_gate_up_swiglu.zest"

w_gu_amd="${OUT_DIR}/wrap_gate_up_amd.zest"
make_wrap "$w_gu_amd" 'const kmod = @import("kmod");
const K = kmod.Kernel(256, 64);
export fn main() callconv(.{ .spirv_kernel = .{ .x = K.workgroup_x, .y = 1, .z = 1 } }) void {
    K.run();
}'
compile_amd "qwen3_f16_gate_up_swiglu" --dep kmod "-Mroot=${w_gu_amd}" "-Mkmod=${SRC_DIR}/qwen3_f16_gate_up_swiglu.zest"

# Online-softmax causal GQA attention (PTX Wave32: wg=32; AMDGCN Wave64: wg=64)
w_attn_ptx="${OUT_DIR}/wrap_attn_ptx.zest"
make_wrap "$w_attn_ptx" 'const kmod = @import("kmod");
const K = kmod.Kernel(32);
export fn main() callconv(.{ .spirv_kernel = .{ .x = K.workgroup_x, .y = 1, .z = 1 } }) void {
    K.run();
}'
compile_ptx "qwen3_gqa_attn" --dep kmod "-Mroot=${w_attn_ptx}" "-Mkmod=${SRC_DIR}/qwen3_gqa_attn.zest"

w_attn_amd="${OUT_DIR}/wrap_attn_amd.zest"
make_wrap "$w_attn_amd" 'const kmod = @import("kmod");
const K = kmod.Kernel(64);
export fn main() callconv(.{ .spirv_kernel = .{ .x = K.workgroup_x, .y = 1, .z = 1 } }) void {
    K.run();
}'
compile_amd "qwen3_gqa_attn" --dep kmod "-Mroot=${w_attn_amd}" "-Mkmod=${SRC_DIR}/qwen3_gqa_attn.zest"

echo "--- 3. Prefill NT-GEMM & Tensor Core FlashAttention-2 Kernels ---"
compile_ptx "qwen3_flash_attn_mma" "${SRC_DIR}/qwen3_flash_attn_mma.zest"
for sz in small large; do
  for mode in overwrite add_residual; do
    short="$mode"
    [ "$mode" = "add_residual" ] && short="add"
    w_mma="${OUT_DIR}/wrap_mma_${sz}_${short}.zest"
    make_wrap "$w_mma" "const kmod = @import(\"kmod\");
const K = kmod.Kernel(kmod.sched_${sz}, .${mode});
export fn main() callconv(.{ .spirv_kernel = .{ .x = K.workgroup_x, .y = 1, .z = 1 } }) void {
    K.run();
}"
    compile_ptx "qwen3_f16_gemm_nt_mma_${sz}_${short}" --dep kmod "-Mroot=${w_mma}" "-Mkmod=${SRC_DIR}/qwen3_f16_gemm_nt_mma.zest"
  done
done

for mode in overwrite add_residual; do
  short="$mode"
  [ "$mode" = "add_residual" ] && short="add"
  w_port="${OUT_DIR}/wrap_port_${short}.zest"
  make_wrap "$w_port" "const kmod = @import(\"kmod\");
const K = kmod.Kernel(kmod.default_sched, .${mode});
export fn main() callconv(.{ .spirv_kernel = .{ .x = K.workgroup_x, .y = 1, .z = 1 } }) void {
    K.run();
}"
  compile_ptx "qwen3_f16_gemm_nt_portable_${short}" --dep kmod "-Mroot=${w_port}" "-Mkmod=${SRC_DIR}/qwen3_f16_gemm_nt_portable.zest"
  compile_amd "qwen3_f16_gemm_nt_portable_${short}" --dep kmod "-Mroot=${w_port}" "-Mkmod=${SRC_DIR}/qwen3_f16_gemm_nt_portable.zest"
done

echo "=== Summary: PTX=${ptx_ok}/${ptx_total} ptxas=${ptxas_ok}/${ptxas_total} AMDGCN=${amd_ok}/${amd_total} ==="
if [ "$ptx_ok" -ne "$ptx_total" ] || [ "$amd_ok" -ne "$amd_total" ] || [ "$ptxas_ok" -ne "$ptxas_total" ]; then
  exit 1
fi

MANIFEST="${OUT_DIR}/qwen3_manifest.zig"
cat > "$MANIFEST" <<'EOF'
//! Auto-generated by benchmarks/build_qwen3_kernels.sh — do not edit.

pub const ptx = struct {
    pub const embed_rmsnorm: [:0]const u8 = @embedFile("qwen3_embed_rmsnorm.ptx");
    pub const rmsnorm: [:0]const u8 = @embedFile("qwen3_rmsnorm.ptx");
    pub const f16_gemv_overwrite: [:0]const u8 = @embedFile("qwen3_f16_gemv_overwrite.ptx");
    pub const f16_gemv_add: [:0]const u8 = @embedFile("qwen3_f16_gemv_add.ptx");
    pub const f16_gate_up_swiglu: [:0]const u8 = @embedFile("qwen3_f16_gate_up_swiglu.ptx");
    pub const qknorm_rope_kv: [:0]const u8 = @embedFile("qwen3_qknorm_rope_kv.ptx");
    pub const gqa_attn: [:0]const u8 = @embedFile("qwen3_gqa_attn.ptx");
    pub const flash_attn_mma: [:0]const u8 = @embedFile("qwen3_flash_attn_mma.ptx");
    pub const silu_mul: [:0]const u8 = @embedFile("qwen3_silu_mul.ptx");
    pub const f32_to_f16: [:0]const u8 = @embedFile("qwen3_f32_to_f16.ptx");
    pub const argmax: [:0]const u8 = @embedFile("qwen3_argmax.ptx");
    pub const gemm_nt_mma_small_overwrite: [:0]const u8 = @embedFile("qwen3_f16_gemm_nt_mma_small_overwrite.ptx");
    pub const gemm_nt_mma_small_add: [:0]const u8 = @embedFile("qwen3_f16_gemm_nt_mma_small_add.ptx");
    pub const gemm_nt_mma_large_overwrite: [:0]const u8 = @embedFile("qwen3_f16_gemm_nt_mma_large_overwrite.ptx");
    pub const gemm_nt_mma_large_add: [:0]const u8 = @embedFile("qwen3_f16_gemm_nt_mma_large_add.ptx");
    pub const gemm_nt_portable_overwrite: [:0]const u8 = @embedFile("qwen3_f16_gemm_nt_portable_overwrite.ptx");
    pub const gemm_nt_portable_add: [:0]const u8 = @embedFile("qwen3_f16_gemm_nt_portable_add.ptx");
};

pub const hsaco = struct {
    pub const embed_rmsnorm: []const u8 = @embedFile("qwen3_embed_rmsnorm.hsaco");
    pub const rmsnorm: []const u8 = @embedFile("qwen3_rmsnorm.hsaco");
    pub const f16_gemv_overwrite: []const u8 = @embedFile("qwen3_f16_gemv_overwrite.hsaco");
    pub const f16_gemv_add: []const u8 = @embedFile("qwen3_f16_gemv_add.hsaco");
    pub const f16_gate_up_swiglu: []const u8 = @embedFile("qwen3_f16_gate_up_swiglu.hsaco");
    pub const qknorm_rope_kv: []const u8 = @embedFile("qwen3_qknorm_rope_kv.hsaco");
    pub const gqa_attn: []const u8 = @embedFile("qwen3_gqa_attn.hsaco");
    pub const silu_mul: []const u8 = @embedFile("qwen3_silu_mul.hsaco");
    pub const f32_to_f16: []const u8 = @embedFile("qwen3_f32_to_f16.hsaco");
    pub const argmax: []const u8 = @embedFile("qwen3_argmax.hsaco");
    pub const gemm_nt_portable_overwrite: []const u8 = @embedFile("qwen3_f16_gemm_nt_portable_overwrite.hsaco");
    pub const gemm_nt_portable_add: []const u8 = @embedFile("qwen3_f16_gemm_nt_portable_add.hsaco");
};
EOF

echo "=== Wrote ${MANIFEST} ==="
