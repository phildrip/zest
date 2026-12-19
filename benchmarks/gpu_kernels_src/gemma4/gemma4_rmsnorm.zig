//! Gemma-4 RMSNorm compute kernel supporting direct weights (`v * inv_rms * w`),
//! unit-weight mode (`has_weight == 0`, used for `rms_norm_noscale`), and an
//! optional fused post-scale (`extra_scale`, e.g. `1 / sqrt(2816)` for router input).
//! Compiled zero-LLVM via ZestSSA -> SPIR-V 1.6.
//!
//! Safe for in-place execution (`x_ptr == out_ptr`) because every thread only
//! loads and writes its own disjoint strided indices across both loops.

const gi = @import("std").zest.gpu.intrinsics;

const Gemma4RmsNormPush = extern struct {
    x_ptr: [*]addrspace(.physical_storage_buffer) const f32,
    w_ptr: [*]addrspace(.physical_storage_buffer) const f32,
    out_ptr: [*]addrspace(.physical_storage_buffer) f32,
    n: u32,
    eps: f32,
    has_weight: u32,
    extra_scale: f32,
};

const pc = @extern(*addrspace(.push_constant) const Gemma4RmsNormPush, .{ .name = "pc" });
const smem = @extern(*addrspace(.shared) [16]f32, .{ .name = "smem" });

export fn main() callconv(.{ .spirv_kernel = .{ .x = 64, .y = 1, .z = 1 } }) void {
    const row = @workGroupId(0);
    const tid = @workItemId(0);
    const wg_size = @workGroupSize(0);
    const n_sg = gi.numSubgroups();
    const bad = (@intFromBool(pc.n == 0) | @intFromBool(n_sg == 0) | @intFromBool(n_sg > 16)) != 0;
    if (bad) return;

    const row_base = row * pc.n;
    var ss: f32 = 0.0;
    var i: u32 = tid;
    while (i < pc.n) : (i += wg_size) {
        const v = pc.x_ptr[row_base + i];
        ss += v * v;
    }

    const sg_sum = gi.subgroupAdd(ss);
    if (gi.laneId() == 0) {
        smem[gi.subgroupId()] = sg_sum;
    }
    gi.barrierWorkgroup();

    var total: f32 = 0.0;
    var s: u32 = 0;
    while (s < n_sg) : (s += 1) {
        total += smem[s];
    }
    const factor: f32 = (1.0 / @sqrt(total / @as(f32, @floatFromInt(pc.n)) + pc.eps)) * pc.extra_scale;

    i = tid;
    while (i < pc.n) : (i += wg_size) {
        const v = pc.x_ptr[row_base + i] * factor;
        pc.out_ptr[row_base + i] = if (pc.has_weight != 0) v * pc.w_ptr[i] else v;
    }
}
