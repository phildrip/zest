//! Thin GPU synchronization, subgroup collective, and subgroup built-in intrinsics
//! lowered directly by ZestSSA (`lower_air.zig` -> `.gpu_barrier` / `.gpu_subgroup` /
//! `.gpu_builtin` -> SPIR-V 1.6) when targeting `spirv64-vulkan-none` under `ZEST_SSA_SPIRV=1`.
//!
//! Why: Exposes Vulkan/SPIR-V subgroup collectives and workgroup/subgroup barriers to
//! plain `.zig` compute kernels without adding new language keywords or compiler builtins.
//! Every wrapper is `inline` over a unique `__zest_gpu_*` extern symbol so `lower_air.zig`
//! intercepts the direct call and emits zero external function calls into the SPIR-V module.

extern fn __zest_gpu_barrier_wg() void;
extern fn __zest_gpu_barrier_sg() void;
extern fn __zest_gpu_subgroup_fadd(x: f32) f32;
extern fn __zest_gpu_subgroup_fmax(x: f32) f32;
extern fn __zest_gpu_quad_fadd(x: f32) f32;
extern fn __zest_gpu_quad_fmax(x: f32) f32;
extern fn __zest_gpu_subgroup_lane_id() u32;
extern fn __zest_gpu_subgroup_id() u32;
extern fn __zest_gpu_num_subgroups() u32;
extern fn __zest_gpu_subgroup_size() u32;
extern fn __zest_gpu_f16_to_f32(bits: u32) f32;
extern fn __zest_gpu_f16_to_f32_u16(bits: u16) f32;
extern fn __zest_gpu_pack_f16x2(lo: f32, hi: f32) u32;
extern fn __zest_gpu_pk_fma_f16(a: u32, b: u32, c: u32) u32;
extern fn __zest_gpu_wg_atomic_add(ptr: *addrspace(.physical_storage_buffer) u32, val: u32) u32;
extern fn __zest_gpu_mma_m16n8k16_f16_f32(
    a0: u32,
    a1: u32,
    a2: u32,
    a3: u32,
    b0: u32,
    b1: u32,
    c0: f32,
    c1: f32,
    c2: f32,
    c3: f32,
) u64;
extern fn __zest_gpu_mma_extract_f32(tok: u64, lane: u32) f32;
extern fn __zest_gpu_cp_async_16_l2_128b(
    dst_shared: *addrspace(.shared) u32,
    src_global: *addrspace(.physical_storage_buffer) const u16,
) void;
extern fn __zest_gpu_cp_async_commit_group() void;
extern fn __zest_gpu_cp_async_wait_group(count: u32) void;
extern fn __zest_gpu_ldmatrix_m8n8_x4(ptr: *addrspace(.shared) const u32) u64;
extern fn __zest_gpu_ldmatrix_m8n8_x4_trans(ptr: *addrspace(.shared) const u32) u64;
extern fn __zest_gpu_ldmatrix_m8n8_x2(ptr: *addrspace(.shared) const u32) u64;
extern fn __zest_gpu_ldmatrix_m8n8_x2_trans(ptr: *addrspace(.shared) const u32) u64;
extern fn __zest_gpu_ldmatrix_extract_u32(tok: u64, lane: u32) u32;

/// Synchronizes execution and workgroup-shared memory visibility across all invocations
/// in the current workgroup (`OpControlBarrier Workgroup Workgroup AcquireRelease|WorkgroupMemory`).
/// Must only be called in group-uniform control flow (enforced statically by `gpu_uniformity`).
pub inline fn barrierWorkgroup() void {
    __zest_gpu_barrier_wg();
}

/// Synchronizes execution and subgroup memory visibility across all invocations
/// in the current subgroup (`OpControlBarrier Subgroup Subgroup AcquireRelease|SubgroupMemory`).
pub inline fn barrierSubgroup() void {
    __zest_gpu_barrier_sg();
}

/// Reduces `x` via floating-point addition across all active lanes in the current subgroup.
pub inline fn subgroupAdd(x: f32) f32 {
    return __zest_gpu_subgroup_fadd(x);
}

/// Reduces `x` via floating-point maximum across all active lanes in the current subgroup.
pub inline fn subgroupMax(x: f32) f32 {
    return __zest_gpu_subgroup_fmax(x);
}

/// Reduces `x` via floating-point sum across the caller's 4-lane MMA quad (`lanes 4*g..4*g+3`, PTX only).
pub inline fn quadAdd(x: f32) f32 {
    return __zest_gpu_quad_fadd(x);
}

/// Reduces `x` via floating-point maximum across the caller's 4-lane MMA quad (`lanes 4*g..4*g+3`, PTX only).
pub inline fn quadMax(x: f32) f32 {
    return __zest_gpu_quad_fmax(x);
}

/// Returns the caller's lane index (`0..subgroupSize()-1`) within the current subgroup.
pub inline fn laneId() u32 {
    return __zest_gpu_subgroup_lane_id();
}

/// Returns the caller's subgroup index (`0..numSubgroups()-1`) within the current workgroup.
pub inline fn subgroupId() u32 {
    return __zest_gpu_subgroup_id();
}

/// Returns the number of subgroups in the current workgroup.
pub inline fn numSubgroups() u32 {
    return __zest_gpu_num_subgroups();
}

/// Returns the hardware subgroup width (e.g. 64 on AMD RADV wave64, 32 on wave32/NVIDIA).
pub inline fn subgroupSize() u32 {
    return __zest_gpu_subgroup_size();
}

/// Converts IEEE-754 binary16 in the low 16 bits of `bits` to `f32` via hardware
/// `v_cvt_f32_f16` on AMDGCN (upper 16 bits are ignored).
pub inline fn f16ToF32(bits: u32) f32 {
    return __zest_gpu_f16_to_f32(bits);
}

/// Converts a `u16` IEEE-754 binary16 bit pattern directly to `f32` via hardware
/// `v_cvt_f32_f16` without emitting a redundant `u16 -> u32` zero-extension.
pub inline fn f16ToF32U16(bits: u16) f32 {
    return __zest_gpu_f16_to_f32_u16(bits);
}

/// Packs two `f32` scalars `(lo, hi)` into one IEEE-754 `f16x2` (`u32`, `lo` in bits `[15:0]`,
/// `hi` in bits `[31:16]`) via hardware `cvt.rn.f16x2.f32` (`sm_80+` PTX only).
pub inline fn packF16x2(lo: f32, hi: f32) u32 {
    return __zest_gpu_pack_f16x2(lo, hi);
}

/// Packed 2×FP16 fused multiply-add (`lo = a_lo*b_lo + c_lo`, `hi = a_hi*b_hi + c_hi`)
/// lowered directly to GFX9 `v_pk_fma_f16` on AMDGCN.
pub inline fn pkFmaF16(a: u32, b: u32, c: u32) u32 {
    return __zest_gpu_pk_fma_f16(a, b, c);
}

/// Workgroup-uniform global `u32` atomic add: thread 0 executes `global_atomic_add glc slc`
/// and broadcasts the previous value across all waves in the workgroup via a reserved LDS slot.
pub inline fn wgAtomicAdd(ptr: *addrspace(.physical_storage_buffer) u32, val: u32) u32 {
    return __zest_gpu_wg_atomic_add(ptr, val);
}

/// Executes warp-synchronous `mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32`
/// returning an opaque token consumed solely by `mmaExtractF32(tok, 0..3)`.
///
/// Must only be called in warp-uniform control flow (`gpu_uniformity` rejects divergent calls).
pub inline fn mmaM16N8K16F16F32(
    a0: u32,
    a1: u32,
    a2: u32,
    a3: u32,
    b0: u32,
    b1: u32,
    c0: f32,
    c1: f32,
    c2: f32,
    c3: f32,
) u64 {
    return __zest_gpu_mma_m16n8k16_f16_f32(a0, a1, a2, a3, b0, b1, c0, c1, c2, c3);
}

/// Extracts FP32 accumulator lane `lane` (`0..3`, comptime constant) from a `.gpu_mma` token.
/// Lowers to a zero-instruction virtual-register alias in `emit_ptx`.
pub inline fn mmaExtractF32(tok: u64, comptime lane: u32) f32 {
    comptime {
        if (lane >= 4) @compileError("mmaExtractF32 lane must be in 0..3");
    }
    return __zest_gpu_mma_extract_f32(tok, lane);
}

/// Issues a 16-byte hardware async global->shared DMA copy (`cp.async.cg.shared.global.L2::128B`)
/// on NVIDIA `sm_80+`. Both addresses must be 16-byte aligned.
pub inline fn cpAsync16L2_128B(
    dst_shared: *addrspace(.shared) u32,
    src_global: *addrspace(.physical_storage_buffer) const u16,
) void {
    __zest_gpu_cp_async_16_l2_128b(dst_shared, src_global);
}

/// Seals all prior uncommitted `cp.async` transfers by this thread into one async group.
/// Must be called in warp-uniform control flow (`gpu_uniformity` rejects divergent calls).
pub inline fn cpAsyncCommitGroup() void {
    __zest_gpu_cp_async_commit_group();
}

/// Blocks until at most `count` committed `cp.async` groups remain in flight.
/// Must be called in warp-uniform control flow (`gpu_uniformity` rejects divergent calls).
pub inline fn cpAsyncWaitGroup(comptime count: u8) void {
    __zest_gpu_cp_async_wait_group(count);
}

/// Executes warp-collective `ldmatrix.sync.aligned.m8n8.x4.shared.b16` (`sm_75+`), returning
/// an opaque token consumed solely by `ldmatrixExtractU32(tok, 0..3)`.
pub inline fn ldmatrixM8N8X4(ptr: *addrspace(.shared) const u32) u64 {
    return __zest_gpu_ldmatrix_m8n8_x4(ptr);
}

/// Executes warp-collective `ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16` (`sm_75+`),
/// transposing each `8x8` FP16 matrix on load and returning an opaque token for `0..3`.
pub inline fn ldmatrixM8N8X4Trans(ptr: *addrspace(.shared) const u32) u64 {
    return __zest_gpu_ldmatrix_m8n8_x4_trans(ptr);
}

/// Executes warp-collective `ldmatrix.sync.aligned.m8n8.x2.shared.b16` (`sm_75+`), returning
/// an opaque token consumed solely by `ldmatrixExtractU32(tok, 0..1)`.
pub inline fn ldmatrixM8N8X2(ptr: *addrspace(.shared) const u32) u64 {
    return __zest_gpu_ldmatrix_m8n8_x2(ptr);
}

/// Executes warp-collective `ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16` (`sm_75+`),
/// transposing each `8x8` FP16 matrix on load and returning an opaque token for `0..1`.
pub inline fn ldmatrixM8N8X2Trans(ptr: *addrspace(.shared) const u32) u64 {
    return __zest_gpu_ldmatrix_m8n8_x2_trans(ptr);
}

/// Extracts packed `u32` (`f16x2`) register `lane` (`0..3` for x4, `0..1` for x2) from a
/// `.gpu_ldmatrix` token. Lowers to a zero-instruction virtual-register alias in `emit_ptx`.
pub inline fn ldmatrixExtractU32(tok: u64, comptime lane: u32) u32 {
    comptime {
        if (lane >= 4) @compileError("ldmatrixExtractU32 lane must be in 0..3");
    }
    return __zest_gpu_ldmatrix_extract_u32(tok, lane);
}
