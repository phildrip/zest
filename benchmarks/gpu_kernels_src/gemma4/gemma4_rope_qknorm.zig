//! Fused Q/K/V per-head RMSNorm + Q/K half-split RoPE + KV cache write kernel
//! for Gemma-4 26B-A4B MoE, compiled zero-LLVM via ZestSSA -> SPIR-V 1.6.
//!
//! Why: Collapses 3 head-norm dispatches, 1 RoPE dispatch, and 2 KV-cache copies
//! into a single workgroup-per-head launch (`grid = (n_q_heads + 2 * n_kv_heads)`).
//! Supports both sliding layers (`head_dim = 256, rotary_pairs = 128`) and global
//! layers (`head_dim = 512, rotary_pairs = 64`).
//!
//! How: All three head classes (Q, K, V) follow identical barrier structure so
//! every `barrierWorkgroup` stays strictly group-uniform. Branches avoid chained
//! `else if` / short-circuit `or`/`and` to keep structured SPIR-V selections
//! strictly dominated by their headers.

const gi = @import("std").zest.gpu.intrinsics;

const Gemma4RopeQkNormPush = extern struct {
    q_ptr: [*]addrspace(.physical_storage_buffer) f32,
    k_ptr: [*]addrspace(.physical_storage_buffer) const f32,
    v_ptr: [*]addrspace(.physical_storage_buffer) const f32,
    q_norm_ptr: [*]addrspace(.physical_storage_buffer) const f32,
    k_norm_ptr: [*]addrspace(.physical_storage_buffer) const f32,
    k_cache_ptr: [*]addrspace(.physical_storage_buffer) f32,
    v_cache_ptr: [*]addrspace(.physical_storage_buffer) f32,
    n_q_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    rotary_pairs: u32,
    pos: u32,
    eps: f32,
    inv_theta_log: f32,
    pad: u32 = 0,
};

const pc = @extern(*addrspace(.push_constant) const Gemma4RopeQkNormPush, .{ .name = "pc" });
const smem_head = @extern(*addrspace(.shared) [512]f32, .{ .name = "smem_head" });
const smem_red = @extern(*addrspace(.shared) [16]f32, .{ .name = "smem_red" });

export fn main() callconv(.{ .spirv_kernel = .{ .x = 64, .y = 1, .z = 1 } }) void {
    const wg = @workGroupId(0);
    const tid = @workItemId(0);
    const wg_size = @workGroupSize(0);
    const n_sg = gi.numSubgroups();
    const max_kv_heads = (0xffff_ffff - pc.n_q_heads) >> 1;
    const qk_heads = pc.n_q_heads + pc.n_kv_heads;
    const total_heads = qk_heads + pc.n_kv_heads;
    const half_dim = pc.head_dim >> 1;
    const bad = (@intFromBool(pc.n_kv_heads > max_kv_heads) |
        @intFromBool(wg >= total_heads) |
        @intFromBool(pc.head_dim == 0) |
        @intFromBool(pc.head_dim > 512) |
        @intFromBool((pc.head_dim & 1) != 0) |
        @intFromBool(pc.rotary_pairs > half_dim) |
        @intFromBool(n_sg == 0) |
        @intFromBool(n_sg > 16)) != 0;
    if (bad) return;

    const is_q = wg < pc.n_q_heads;
    const is_v = wg >= qk_heads;
    const is_k = (@intFromBool(!is_q) & @intFromBool(!is_v)) != 0;
    const head_idx = if (is_q) wg else if (is_k) (wg - pc.n_q_heads) else (wg - qk_heads);
    const src_base = head_idx * pc.head_dim;

    // Separate flat loops per head class hoist the workgroup-uniform branch out
    // of the inner loop, prevent any OOB read across Q/K/V or norm buffers, and
    // keep structured SPIR-V selections strictly dominated by their headers.
    var ss: f32 = 0.0;
    if (is_q) {
        var i: u32 = tid;
        while (i < pc.head_dim) : (i += wg_size) {
            const v = pc.q_ptr[src_base + i];
            smem_head[i] = v;
            ss += v * v;
        }
    }
    if (is_k) {
        var i: u32 = tid;
        while (i < pc.head_dim) : (i += wg_size) {
            const v = pc.k_ptr[src_base + i];
            smem_head[i] = v;
            ss += v * v;
        }
    }
    if (is_v) {
        var i: u32 = tid;
        while (i < pc.head_dim) : (i += wg_size) {
            const v = pc.v_ptr[src_base + i];
            smem_head[i] = v;
            ss += v * v;
        }
    }

    const sg_sum = gi.subgroupAdd(ss);
    if (gi.laneId() == 0) {
        smem_red[gi.subgroupId()] = sg_sum;
    }
    gi.barrierWorkgroup();

    var total: f32 = 0.0;
    var s: u32 = 0;
    while (s < n_sg) : (s += 1) {
        total += smem_red[s];
    }
    const inv_rms: f32 = 1.0 / @sqrt(total / @as(f32, @floatFromInt(pc.head_dim)) + pc.eps);

    if (is_q) {
        var i: u32 = tid;
        while (i < pc.head_dim) : (i += wg_size) {
            smem_head[i] = smem_head[i] * inv_rms * pc.q_norm_ptr[i];
        }
    }
    if (is_k) {
        var i: u32 = tid;
        while (i < pc.head_dim) : (i += wg_size) {
            smem_head[i] = smem_head[i] * inv_rms * pc.k_norm_ptr[i];
        }
    }
    if (is_v) {
        var i: u32 = tid;
        while (i < pc.head_dim) : (i += wg_size) {
            smem_head[i] = smem_head[i] * inv_rms;
        }
    }
    gi.barrierWorkgroup();

    const kv_dim = pc.n_kv_heads * pc.head_dim;
    const kv_dst_base = pc.pos * kv_dim + src_base;

    if (!is_v) {
        var p: u32 = tid;
        while (p < half_dim) : (p += wg_size) {
            const x0 = smem_head[p];
            const x1 = smem_head[p + half_dim];
            // Zero angle for dimensions past `rotary_pairs` (global partial RoPE) so
            // Cody-Waite produces `(cos, sin) = (1, 0)` without a nested branch.
            // Also clamp invalid/huge angles before `@intFromFloat` to avoid SPIR-V UB.
            const eff_pos: f32 = if (p < pc.rotary_pairs) @as(f32, @floatFromInt(pc.pos)) else 0.0;
            const freq = @exp(@as(f32, @floatFromInt(p)) * pc.inv_theta_log);
            const raw_angle = eff_pos * freq;
            const angle_ok = (@intFromBool(raw_angle >= 0.0) & @intFromBool(raw_angle < 1.0e8)) != 0;
            const angle = if (angle_ok) raw_angle else 0.0;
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
            const sn: f32 = if (neg_s) -abs_s else abs_s;

            const y0 = x0 * c - x1 * sn;
            const y1 = x1 * c + x0 * sn;
            if (is_q) {
                pc.q_ptr[src_base + p] = y0;
                pc.q_ptr[src_base + p + half_dim] = y1;
            } else {
                pc.k_cache_ptr[kv_dst_base + p] = y0;
                pc.k_cache_ptr[kv_dst_base + p + half_dim] = y1;
            }
        }
    } else {
        var i: u32 = tid;
        while (i < pc.head_dim) : (i += wg_size) {
            pc.v_cache_ptr[kv_dst_base + i] = smem_head[i];
        }
    }
}
