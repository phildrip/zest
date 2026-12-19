//! Plain Zig RMSNorm compute kernel using `addrspace(.shared)`, `subgroupAdd`,
//! `barrierWorkgroup`, and `@sqrt`, compiled via ZestSSA -> SPIR-V 1.6 (zero LLVM).

const gi = @import("std").zest.gpu.intrinsics;

const RmsNormPush = extern struct {
    x_ptr: [*]addrspace(.physical_storage_buffer) const f32,
    w_ptr: [*]addrspace(.physical_storage_buffer) const f32,
    out_ptr: [*]addrspace(.physical_storage_buffer) f32,
    n: u32,
    eps: f32,
};

const pc = @extern(*addrspace(.push_constant) const RmsNormPush, .{ .name = "pc" });
const smem = @extern(*addrspace(.shared) [16]f32, .{ .name = "smem" });

export fn main() callconv(.{ .spirv_kernel = .{ .x = 64, .y = 1, .z = 1 } }) void {
    const row = @workGroupId(0);
    const tid = @workItemId(0);
    const wg_size = @workGroupSize(0);
    const n_sg = gi.numSubgroups();
    // Combine uniform guards into a single exit branch for structured SPIR-V CFG.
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

    // Every invocation sums the small subgroup partial array directly to avoid a second barrier.
    var total: f32 = 0.0;
    var s: u32 = 0;
    while (s < n_sg) : (s += 1) {
        total += smem[s];
    }
    const inv_rms: f32 = 1.0 / @sqrt(total / @as(f32, @floatFromInt(pc.n)) + pc.eps);

    i = tid;
    while (i < pc.n) : (i += wg_size) {
        pc.out_ptr[row_base + i] = pc.x_ptr[row_base + i] * inv_rms * pc.w_ptr[i];
    }
}
