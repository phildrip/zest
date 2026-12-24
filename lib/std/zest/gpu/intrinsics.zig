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
extern fn __zest_gpu_subgroup_lane_id() u32;
extern fn __zest_gpu_subgroup_id() u32;
extern fn __zest_gpu_num_subgroups() u32;
extern fn __zest_gpu_subgroup_size() u32;
extern fn __zest_gpu_f16_to_f32(bits: u32) f32;
extern fn __zest_gpu_f16_to_f32_u16(bits: u16) f32;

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
