//! Elementwise residual add with optional scalar multiply loaded directly from
//! device memory (`scalar_ptr[0]`, e.g. Gemma-4's `layer_scalar`).
//! Compiled zero-LLVM via ZestSSA -> SPIR-V 1.6.
//!
//! Safe for in-place execution (`a_ptr == out_ptr` or `b_ptr == out_ptr`).

const Gemma4ResidualScalePush = extern struct {
    a_ptr: [*]addrspace(.physical_storage_buffer) const f32,
    b_ptr: [*]addrspace(.physical_storage_buffer) const f32,
    scalar_ptr: [*]addrspace(.physical_storage_buffer) const f32,
    out_ptr: [*]addrspace(.physical_storage_buffer) f32,
    n: u32,
    use_scalar: u32,
};

const pc = @extern(*addrspace(.push_constant) const Gemma4ResidualScalePush, .{ .name = "pc" });

export fn main() callconv(.{ .spirv_kernel = .{ .x = 64, .y = 1, .z = 1 } }) void {
    const idx = @workGroupId(0) * @workGroupSize(0) + @workItemId(0);
    if (idx >= pc.n) return;
    const sum = pc.a_ptr[idx] + pc.b_ptr[idx];
    pc.out_ptr[idx] = if (pc.use_scalar != 0) sum * pc.scalar_ptr[0] else sum;
}
