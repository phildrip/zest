//! Single-workgroup Gemma-4 MoE router softmax + Top-K selection + renormalization
//! + `< prune_thresh` pruning + `router_per_expert_scale`, compiled zero-LLVM
//! via ZestSSA -> SPIR-V 1.6.
//!
//! Why: Matches `model_speculative_moe.mojo` lines 866-880 identically on GPU so
//! downstream MoE expert kernels consume `top_idx[0..top_k]` and `top_weights[0..top_k]`
//! directly through 64-bit BDA with zero CPU round-trip.
//!
//! How: Computes softmax probabilities into `smem_probs` using subgroup max/add
//! reductions with disjoint `smem_red[0..16)` and `[16..32)` slots, then lane 0
//! performs the exact strict-`>` insertion sort across `0..num_experts` so ties
//! break identically to CPU (lower expert ID wins).

const gi = @import("std").zest.gpu.intrinsics;

const Gemma4RouterPush = extern struct {
    logits_ptr: [*]addrspace(.physical_storage_buffer) const f32,
    per_expert_scale_ptr: [*]addrspace(.physical_storage_buffer) const f32,
    top_idx_ptr: [*]addrspace(.physical_storage_buffer) u32,
    top_weights_ptr: [*]addrspace(.physical_storage_buffer) f32,
    num_experts: u32,
    top_k: u32,
    prune_thresh: f32,
    softmax_eps: f32,
};

const pc = @extern(*addrspace(.push_constant) const Gemma4RouterPush, .{ .name = "pc" });
const smem_probs = @extern(*addrspace(.shared) [256]f32, .{ .name = "smem_probs" });
const smem_red = @extern(*addrspace(.shared) [32]f32, .{ .name = "smem_red" });
const smem_top_idx = @extern(*addrspace(.shared) [8]u32, .{ .name = "smem_top_idx" });
const smem_top_val = @extern(*addrspace(.shared) [8]f32, .{ .name = "smem_top_val" });

export fn main() callconv(.{ .spirv_kernel = .{ .x = 64, .y = 1, .z = 1 } }) void {
    const tid = @workItemId(0);
    const wg_size = @workGroupSize(0);
    const n_sg = gi.numSubgroups();
    const bad = (@intFromBool(pc.num_experts == 0) |
        @intFromBool(pc.num_experts > 256) |
        @intFromBool(pc.top_k == 0) |
        @intFromBool(pc.top_k > pc.num_experts) |
        @intFromBool(pc.top_k > 8) |
        @intFromBool(n_sg == 0) |
        @intFromBool(n_sg > 16)) != 0;
    if (bad) return;

    var local_max: f32 = -3.402823466e+38;
    var i: u32 = tid;
    while (i < pc.num_experts) : (i += wg_size) {
        local_max = @max(local_max, pc.logits_ptr[i]);
    }
    const sg_max = gi.subgroupMax(local_max);
    if (gi.laneId() == 0) {
        smem_red[gi.subgroupId()] = sg_max;
    }
    gi.barrierWorkgroup();

    var global_max: f32 = -3.402823466e+38;
    var s: u32 = 0;
    while (s < n_sg) : (s += 1) {
        global_max = @max(global_max, smem_red[s]);
    }

    var local_sum: f32 = 0.0;
    i = tid;
    while (i < pc.num_experts) : (i += wg_size) {
        const e = @exp(pc.logits_ptr[i] - global_max);
        smem_probs[i] = e;
        local_sum += e;
    }
    const sg_sum = gi.subgroupAdd(local_sum);
    if (gi.laneId() == 0) {
        smem_red[16 + gi.subgroupId()] = sg_sum;
    }
    gi.barrierWorkgroup();

    var total_sum: f32 = 0.0;
    s = 0;
    while (s < n_sg) : (s += 1) {
        total_sum += smem_red[16 + s];
    }
    const inv_sum: f32 = 1.0 / (total_sum + pc.softmax_eps);

    i = tid;
    while (i < pc.num_experts) : (i += wg_size) {
        smem_probs[i] = smem_probs[i] * inv_sum;
    }
    gi.barrierWorkgroup();

    if (tid == 0) {
        var init_k: u32 = 0;
        while (init_k < pc.top_k) : (init_k += 1) {
            smem_top_idx[init_k] = 0;
            smem_top_val[init_k] = -1.0;
        }

        var e_idx: u32 = 0;
        while (e_idx < pc.num_experts) : (e_idx += 1) {
            var curr_val = smem_probs[e_idx];
            var curr_idx = e_idx;
            var j: u32 = 0;
            while (j < pc.top_k) : (j += 1) {
                const slot_val = smem_top_val[j];
                if (curr_val > slot_val) {
                    const tmp_idx = smem_top_idx[j];
                    smem_top_val[j] = curr_val;
                    smem_top_idx[j] = curr_idx;
                    curr_val = slot_val;
                    curr_idx = tmp_idx;
                }
            }
        }

        var sum_top: f32 = 0.0;
        var k: u32 = 0;
        while (k < pc.top_k) : (k += 1) {
            const tv = smem_top_val[k];
            sum_top += if (tv > 0.0) tv else 0.0;
        }
        // Guard all-NaN / zero-probability inputs so sentinel values never produce bogus `1/top_k` weights.
        const valid_sum = sum_top > 0.0;
        const inv_top: f32 = if (valid_sum) 1.0 / (sum_top + pc.softmax_eps) else 0.0;

        k = 0;
        while (k < pc.top_k) : (k += 1) {
            const idx = smem_top_idx[k];
            const tv = smem_top_val[k];
            const norm_prob = if (valid_sum) (if (tv > 0.0) tv * inv_top else 0.0) else 0.0;
            pc.top_idx_ptr[k] = idx;
            pc.top_weights_ptr[k] = if (norm_prob < pc.prune_thresh)
                0.0
            else
                norm_prob * pc.per_expert_scale_ptr[idx];
        }
    }
}
