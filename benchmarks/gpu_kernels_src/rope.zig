//! Plain Zig in-place half-split Rotary Position Embedding (RoPE) kernel for Q and K heads,
//! compiled via ZestSSA -> SPIR-V 1.6 (zero LLVM).
//!
//! Uses GLSL.std.450 `Exp` for frequency scaling and Cody-Waite `pi/2` quadrant reduction
//! with degree-9/8 Taylor polynomials so no lookup tables or `Float64` are required.

const RopePush = extern struct {
    q_ptr: [*]addrspace(.physical_storage_buffer) f32,
    k_ptr: [*]addrspace(.physical_storage_buffer) f32,
    n_q_heads: u32,
    n_k_heads: u32,
    head_dim: u32,
    pos: u32,
    inv_theta_log: f32,
    pad: u32 = 0,
};

const pc = @extern(*addrspace(.push_constant) const RopePush, .{ .name = "pc" });

export fn main() callconv(.{ .spirv_kernel = .{ .x = 64, .y = 1, .z = 1 } }) void {
    const gid = @workGroupId(0) * @workGroupSize(0) + @workItemId(0);
    const half_dim = pc.head_dim >> 1;
    if (half_dim == 0) return;

    const total_heads = pc.n_q_heads + pc.n_k_heads;
    const total_pairs = total_heads * half_dim;
    if (gid >= total_pairs) return;

    const head_global = gid / half_dim;
    const i = gid - head_global * half_dim;

    const freq = @exp(@as(f32, @floatFromInt(i)) * pc.inv_theta_log);
    const angle = @as(f32, @floatFromInt(pc.pos)) * freq;

    // Cody-Waite reduction of `angle >= 0` onto `[-pi/4, pi/4]` modulo `pi/2`.
    const inv_half_pi: f32 = 0.6366197723675814;
    const q_i: i32 = @intFromFloat(angle * inv_half_pi + 0.5);
    const q_f: f32 = @floatFromInt(q_i);
    const half_pi_hi: f32 = 1.570796012878418;
    const half_pi_lo: f32 = 3.139164732601784e-07;
    const r = (angle - q_f * half_pi_hi) - q_f * half_pi_lo;
    const r2 = r * r;

    const sin_r = r * (1.0 + r2 * (-1.666666716337204e-01 + r2 * (8.333333767950535e-03 + r2 * (-1.984127011382952e-04 + r2 * 2.755731922398589e-06))));
    const cos_r = 1.0 + r2 * (-0.5 + r2 * (4.166666790843010e-02 + r2 * (-1.388888922519982e-03 + r2 * (2.480158764228690e-05 - r2 * 2.755731922398589e-07))));

    const quad: u32 = @as(u32, @bitCast(q_i)) & 3;
    const even_quad = (quad & 1) == 0;
    const neg_c = (@intFromBool(quad == 1) | @intFromBool(quad == 2)) != 0;
    const neg_s = quad >= 2;
    const abs_c: f32 = if (even_quad) cos_r else sin_r;
    const abs_s: f32 = if (even_quad) sin_r else cos_r;
    const c: f32 = if (neg_c) -abs_c else abs_c;
    const s: f32 = if (neg_s) -abs_s else abs_s;

    if (head_global < pc.n_q_heads) {
        const base = head_global * pc.head_dim;
        const x0 = pc.q_ptr[base + i];
        const x1 = pc.q_ptr[base + i + half_dim];
        pc.q_ptr[base + i] = x0 * c - x1 * s;
        pc.q_ptr[base + i + half_dim] = x0 * s + x1 * c;
    } else {
        const k_head = head_global - pc.n_q_heads;
        const base = k_head * pc.head_dim;
        const x0 = pc.k_ptr[base + i];
        const x1 = pc.k_ptr[base + i + half_dim];
        pc.k_ptr[base + i] = x0 * c - x1 * s;
        pc.k_ptr[base + i + half_dim] = x0 * s + x1 * c;
    }
}
