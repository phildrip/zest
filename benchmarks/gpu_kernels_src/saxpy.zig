//! Plain Zig SAXPY compute kernel compiled via ZestSSA -> SPIR-V 1.6 (zero LLVM).

const SaxpyPush = extern struct {
    x_ptr: [*]addrspace(.physical_storage_buffer) const f32,
    y_ptr: [*]addrspace(.physical_storage_buffer) f32,
    a: f32,
    n: u32,
};

const pc = @extern(*addrspace(.push_constant) const SaxpyPush, .{ .name = "pc" });

export fn main() callconv(.{ .spirv_kernel = .{ .x = 64, .y = 1, .z = 1 } }) void {
    const idx = @workGroupId(0) * @workGroupSize(0) + @workItemId(0);
    if (idx >= pc.n) return;
    pc.y_ptr[idx] = pc.a * pc.x_ptr[idx] + pc.y_ptr[idx];
}
