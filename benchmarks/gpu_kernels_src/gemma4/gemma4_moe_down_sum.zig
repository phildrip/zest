//! Fused dynamic Top-K expert Down-projection + weighted sum kernel for
//! Gemma-4 26B-A4B MoE, compiled zero-LLVM via ZestSSA -> SPIR-V 1.6.
//!
//! Why: Eliminates the `[top_k][embed_dim]` intermediate buffer, atomic adds,
//! and a separate combine dispatch by accumulating all active winning experts
//! for `rows_per_wg = 8` output channels directly into registers in deterministic
//! `slot = 0..top_k` order.
//!
//! How: Reads `top_idx[slot]` and `top_weights[slot]` via 64-bit BDA. Pruned
//! slots (`w_e == 0.0`) or out-of-range expert IDs are skipped with zero DRAM
//! traffic. Each lane streams consecutive `u32` weight words (stride-1 coalesced).
//!
//! Precondition: Expert table fits in `u32` word offsets (`< 16 GiB` packed
//! bytes) so indexing stays in 32-bit VGPRs.

const gi = @import("std").zest.gpu.intrinsics;

const MoeDownSumPush = extern struct {
    packed_ptr: [*]addrspace(.physical_storage_buffer) const u32,
    scales_ptr: [*]addrspace(.physical_storage_buffer) const f32,
    act_ptr: [*]addrspace(.physical_storage_buffer) const f32,
    top_idx_ptr: [*]addrspace(.physical_storage_buffer) const u32,
    top_weights_ptr: [*]addrspace(.physical_storage_buffer) const f32,
    out_ptr: [*]addrspace(.physical_storage_buffer) f32,
    embed_dim: u32,
    expert_mlp_dim: u32,
    top_k: u32,
    num_experts: u32,
};

const pc = @extern(*addrspace(.push_constant) const MoeDownSumPush, .{ .name = "pc" });
const rows_per_wg: u32 = 8;
const smem = @extern(*addrspace(.shared) [128]f32, .{ .name = "smem" });

export fn main() callconv(.{ .spirv_kernel = .{ .x = 64, .y = 1, .z = 1 } }) void {
    const row_base = @workGroupId(0) * rows_per_wg;
    const tid = @workItemId(0);
    const wg_size = @workGroupSize(0);
    const n_sg = gi.numSubgroups();
    const bad = (@intFromBool(row_base >= pc.embed_dim) |
        @intFromBool(pc.expert_mlp_dim == 0) |
        @intFromBool((pc.expert_mlp_dim & 31) != 0) |
        @intFromBool(n_sg == 0) |
        @intFromBool(n_sg > 16)) != 0;
    if (bad) return;

    const row_words = pc.expert_mlp_dim >> 3;
    const n_blocks = pc.expert_mlp_dim >> 5;
    const exp_word_stride = pc.embed_dim * row_words;
    const exp_blk_stride = pc.embed_dim * n_blocks;
    const max_row = pc.embed_dim - 1;

    var acc: [rows_per_wg]f32 = .{ 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 };
    var slot: u32 = 0;
    while (slot < pc.top_k) : (slot += 1) {
        const w_e = pc.top_weights_ptr[slot];
        const expert_id = pc.top_idx_ptr[slot];
        const active = (@intFromBool(w_e != 0.0) & @intFromBool(expert_id < pc.num_experts)) != 0;
        if (active) {
            const exp_word_base = expert_id * exp_word_stride;
            const exp_blk_base = expert_id * exp_blk_stride;
            const act_slot_base = slot * pc.expert_mlp_dim;

            var row_word_bases: [rows_per_wg]u32 = undefined;
            var row_blk_bases: [rows_per_wg]u32 = undefined;
            inline for (0..rows_per_wg) |r| {
                const rr = @min(row_base + @as(u32, r), max_row);
                row_word_bases[r] = exp_word_base + rr * row_words;
                row_blk_bases[r] = exp_blk_base + rr * n_blocks;
            }

            var slot_acc: [rows_per_wg]f32 = .{ 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 };
            var w_idx: u32 = tid;
            while (w_idx < row_words) : (w_idx += wg_size) {
                const blk = w_idx >> 2;
                const x_base = act_slot_base + (w_idx << 3);
                var xv: [8]f32 = undefined;
                var x_sum: f32 = 0.0;
                inline for (0..8) |j| {
                    const v = pc.act_ptr[x_base + @as(u32, j)];
                    xv[j] = v;
                    x_sum += v;
                }
                const neg_8_x = 8.0 * x_sum;

                inline for (0..rows_per_wg) |r| {
                    const packed_q = pc.packed_ptr[row_word_bases[r] + w_idx];
                    const scale = pc.scales_ptr[row_blk_bases[r] + blk];
                    var q_dot: f32 = 0.0;
                    inline for (0..8) |j| {
                        const q: f32 = @floatFromInt((packed_q >> @as(u5, j * 4)) & 0xf);
                        q_dot += q * xv[j];
                    }
                    slot_acc[r] += (q_dot - neg_8_x) * scale;
                }
            }

            inline for (0..rows_per_wg) |r| {
                acc[r] += w_e * slot_acc[r];
            }
        }
    }

    const sg_id = gi.subgroupId();
    const lane = gi.laneId();
    inline for (0..rows_per_wg) |r| {
        const sg_sum = gi.subgroupAdd(acc[r]);
        if (lane == 0) {
            smem[@as(u32, r) * 16 + sg_id] = sg_sum;
        }
    }
    gi.barrierWorkgroup();

    if (tid == 0) {
        inline for (0..rows_per_wg) |r| {
            const row = row_base + @as(u32, r);
            if (row < pc.embed_dim) {
                var total: f32 = 0.0;
                var s: u32 = 0;
                while (s < n_sg) : (s += 1) {
                    total += smem[@as(u32, r) * 16 + s];
                }
                pc.out_ptr[row] = total;
            }
        }
    }
}
