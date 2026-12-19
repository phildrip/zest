//! Elementwise quick-GeGLU kernel matching `model_speculative_moe.mojo`:
//! `out[i] = (gate[i] / (1.0 + exp(-1.702 * gate[i]))) * up[i]`.
//! Compiled zero-LLVM via ZestSSA -> SPIR-V 1.6.

const Gemma4GeGluPush = extern struct {
    gate_ptr: [*]addrspace(.physical_storage_buffer) const f32,
    up_ptr: [*]addrspace(.physical_storage_buffer) const f32,
    out_ptr: [*]addrspace(.physical_storage_buffer) f32,
    n: u32,
    pad: u32 = 0,
};

const pc = @extern(*addrspace(.push_constant) const Gemma4GeGluPush, .{ .name = "pc" });

export fn main() callconv(.{ .spirv_kernel = .{ .x = 64, .y = 1, .z = 1 } }) void {
    const idx = @workGroupId(0) * @workGroupSize(0) + @workItemId(0);
    if (idx >= pc.n) return;
    const g = pc.gate_ptr[idx];
    const sig = 1.0 / (1.0 + @exp(-1.702 * g));
    pc.out_ptr[idx] = (g * sig) * pc.up_ptr[idx];
}
