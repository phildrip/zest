//! Plain Zig SwiGLU compute kernel compiled via ZestSSA -> SPIR-V 1.6 (zero LLVM).

const SwiGluPush = extern struct {
    gate_ptr: [*]addrspace(.physical_storage_buffer) const f32,
    up_ptr: [*]addrspace(.physical_storage_buffer) const f32,
    out_ptr: [*]addrspace(.physical_storage_buffer) f32,
    n: u32,
    pad: u32 = 0,
};

const pc = @extern(*addrspace(.push_constant) const SwiGluPush, .{ .name = "pc" });

export fn main() callconv(.{ .spirv_kernel = .{ .x = 64, .y = 1, .z = 1 } }) void {
    const idx = @workGroupId(0) * @workGroupSize(0) + @workItemId(0);
    if (idx >= pc.n) return;
    const g = pc.gate_ptr[idx];
    const silu = g / (1.0 + @exp(-g));
    pc.out_ptr[idx] = silu * pc.up_ptr[idx];
}
