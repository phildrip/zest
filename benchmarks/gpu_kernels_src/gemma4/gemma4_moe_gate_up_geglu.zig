//! Fused dynamic Top-K expert Gate+Up Q4_0 GEMV + quick-GeGLU kernel for
//! Gemma-4 26B-A4B MoE, compiled zero-LLVM via ZestSSA -> SPIR-V 1.6.
//!
//! Why: Reads winning expert IDs and routing weights straight from GPU memory
//! via 64-bit BDA (`top_idx_ptr`, `top_weights_ptr`) with zero CPU sync and zero
//! padding across the 128 experts. Fusing Gate, Up, and quick-GeGLU cuts input
//! `moe_in` reads in half and eliminates the `[top_k][2 * expert_mlp_dim]` buffer.
//!
//! How: Grid is `(ceil(expert_mlp_dim / 4), top_k, 1)`. Each workgroup handles
//! 4 Gate rows and their matching 4 Up rows (`row + expert_mlp_dim`) for one
//! routing slot. Pruned experts (`w_e == 0.0`) skip all weight DRAM reads and
//! emit zeroed activations while keeping the workgroup barrier unconditional.
//!
//! Precondition: Expert table fits in `u32` word offsets (`< 16 GiB` packed
//! bytes, `expert_mlp_dim < 2^31`) so indexing stays in 32-bit VGPRs.

const gi = @import("std").zest.gpu.intrinsics;

const MoeGateUpPush = extern struct {
    packed_ptr: [*]addrspace(.physical_storage_buffer) const u32,
    scales_ptr: [*]addrspace(.physical_storage_buffer) const f32,
    x_ptr: [*]addrspace(.physical_storage_buffer) const f32,
    top_idx_ptr: [*]addrspace(.physical_storage_buffer) const u32,
    top_weights_ptr: [*]addrspace(.physical_storage_buffer) const f32,
    act_out_ptr: [*]addrspace(.physical_storage_buffer) f32,
    expert_mlp_dim: u32,
    embed_dim: u32,
    top_k: u32,
    num_experts: u32,
};

const pc = @extern(*addrspace(.push_constant) const MoeGateUpPush, .{ .name = "pc" });
const rows_per_wg: u32 = 4;
// Slots [0..64) hold Gate subgroup partials; [64..128) hold Up subgroup partials.
const smem = @extern(*addrspace(.shared) [128]f32, .{ .name = "smem" });

export fn main() callconv(.{ .spirv_kernel = .{ .x = 64, .y = 1, .z = 1 } }) void {
    const row_base = @workGroupId(0) * rows_per_wg;
    const exp_slot = @workGroupId(1);
    const tid = @workItemId(0);
    const wg_size = @workGroupSize(0);
    const n_sg = gi.numSubgroups();
    const bad = (@intFromBool(row_base >= pc.expert_mlp_dim) |
        @intFromBool(exp_slot >= pc.top_k) |
        @intFromBool(pc.embed_dim == 0) |
        @intFromBool((pc.embed_dim & 31) != 0) |
        @intFromBool(n_sg == 0) |
        @intFromBool(n_sg > 16)) != 0;
    if (bad) return;

    const w_e = pc.top_weights_ptr[exp_slot];
    const expert_id = pc.top_idx_ptr[exp_slot];
    const active = (w_e != 0.0) and (expert_id < pc.num_experts);

    var gate_acc: [rows_per_wg]f32 = .{ 0.0, 0.0, 0.0, 0.0 };
    var up_acc: [rows_per_wg]f32 = .{ 0.0, 0.0, 0.0, 0.0 };

    // Keep the reduction barrier unconditional so static uniformity verification
    // never depends on proving PSB loads group-uniform.
    if (active) {
        const row_words = pc.embed_dim >> 3;
        const n_blocks = pc.embed_dim >> 5;
        const rows_per_expert = pc.expert_mlp_dim << 1;
        const exp_word_base = expert_id * rows_per_expert * row_words;
        const exp_blk_base = expert_id * rows_per_expert * n_blocks;
        const max_row = pc.expert_mlp_dim - 1;

        var g_word_bases: [rows_per_wg]u32 = undefined;
        var u_word_bases: [rows_per_wg]u32 = undefined;
        var g_blk_bases: [rows_per_wg]u32 = undefined;
        var u_blk_bases: [rows_per_wg]u32 = undefined;
        inline for (0..rows_per_wg) |r| {
            const gr = @min(row_base + @as(u32, r), max_row);
            const ur = gr + pc.expert_mlp_dim;
            g_word_bases[r] = exp_word_base + gr * row_words;
            u_word_bases[r] = exp_word_base + ur * row_words;
            g_blk_bases[r] = exp_blk_base + gr * n_blocks;
            u_blk_bases[r] = exp_blk_base + ur * n_blocks;
        }

        var w_idx: u32 = tid;
        while (w_idx < row_words) : (w_idx += wg_size) {
            const blk = w_idx >> 2;
            const x_base = w_idx << 3;
            var xv: [8]f32 = undefined;
            var x_sum: f32 = 0.0;
            inline for (0..8) |j| {
                const v = pc.x_ptr[x_base + @as(u32, j)];
                xv[j] = v;
                x_sum += v;
            }
            const neg_8_x = 8.0 * x_sum;

            inline for (0..rows_per_wg) |r| {
                const g_packed = pc.packed_ptr[g_word_bases[r] + w_idx];
                const g_scale = pc.scales_ptr[g_blk_bases[r] + blk];
                var g_dot: f32 = 0.0;
                inline for (0..8) |j| {
                    const q: f32 = @floatFromInt((g_packed >> @as(u5, j * 4)) & 0xf);
                    g_dot += q * xv[j];
                }
                gate_acc[r] += (g_dot - neg_8_x) * g_scale;

                const u_packed = pc.packed_ptr[u_word_bases[r] + w_idx];
                const u_scale = pc.scales_ptr[u_blk_bases[r] + blk];
                var u_dot: f32 = 0.0;
                inline for (0..8) |j| {
                    const q: f32 = @floatFromInt((u_packed >> @as(u5, j * 4)) & 0xf);
                    u_dot += q * xv[j];
                }
                up_acc[r] += (u_dot - neg_8_x) * u_scale;
            }
        }
    }

    const sg_id = gi.subgroupId();
    const lane = gi.laneId();
    inline for (0..rows_per_wg) |r| {
        const g_sg = gi.subgroupAdd(gate_acc[r]);
        const u_sg = gi.subgroupAdd(up_acc[r]);
        if (lane == 0) {
            smem[@as(u32, r) * 16 + sg_id] = g_sg;
            smem[64 + @as(u32, r) * 16 + sg_id] = u_sg;
        }
    }
    gi.barrierWorkgroup();

    if (tid == 0) {
        const out_slot_base = exp_slot * pc.expert_mlp_dim;
        inline for (0..rows_per_wg) |r| {
            const row = row_base + @as(u32, r);
            if (row < pc.expert_mlp_dim) {
                if (active) {
                    var g_tot: f32 = 0.0;
                    var u_tot: f32 = 0.0;
                    var s: u32 = 0;
                    while (s < n_sg) : (s += 1) {
                        g_tot += smem[@as(u32, r) * 16 + s];
                        u_tot += smem[64 + @as(u32, r) * 16 + s];
                    }
                    // Matches `model_speculative_moe.mojo` quick-GeGLU approximation.
                    const sig = 1.0 / (1.0 + @exp(-1.702 * g_tot));
                    pc.act_out_ptr[out_slot_base + row] = (g_tot * sig) * u_tot;
                } else {
                    pc.act_out_ptr[out_slot_base + row] = 0.0;
                }
            }
        }
    }
}
