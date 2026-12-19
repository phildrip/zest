//! Negative uniformity test kernel: places `barrierWorkgroup()` inside divergent
//! control flow so `ZEST_SSA_SPIRV=1` statically rejects it via `gpu_uniformity.verify`.

const gi = @import("std").zest.gpu.intrinsics;

export fn main() callconv(.{ .spirv_kernel = .{ .x = 64, .y = 1, .z = 1 } }) void {
    if (@workItemId(0) < 32) {
        gi.barrierWorkgroup();
    }
}
