//! Plain Zig single-token GQA/MHA decode attention kernel over KV cache,
//! compiled via ZestSSA -> SPIR-V 1.6 (zero LLVM).
//!
//! Exercises two distinct `addrspace(.shared)` workgroup arrays (`smem_scores` and
//! `smem_red`), `subgroupMax`, `@exp`, `subgroupAdd`, and `barrierWorkgroup`.
//! `smem_red` partitions max partials at `[0..16)` and sum partials at `[16..32)`
//! so the second reduction can never race against threads still reading the first.

const gi = @import("std").zest.gpu.intrinsics;

const AttnDecodePush = extern struct {
    q_ptr: [*]addrspace(.physical_storage_buffer) const f32,
    k_cache_ptr: [*]addrspace(.physical_storage_buffer) const f32,
    v_cache_ptr: [*]addrspace(.physical_storage_buffer) const f32,
    out_ptr: [*]addrspace(.physical_storage_buffer) f32,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    seq_len: u32,
    scale: f32,
    pad: u32 = 0,
};

const pc = @extern(*addrspace(.push_constant) const AttnDecodePush, .{ .name = "pc" });
const smem_scores = @extern(*addrspace(.shared) [1024]f32, .{ .name = "smem_scores" });
const smem_red = @extern(*addrspace(.shared) [32]f32, .{ .name = "smem_red" });

export fn main() callconv(.{ .spirv_kernel = .{ .x = 64, .y = 1, .z = 1 } }) void {
    const q_head = @workGroupId(0);
    const tid = @workItemId(0);
    const wg_size = @workGroupSize(0);
    const n_sg = gi.numSubgroups();
    // Combine uniform guards into a single exit branch for structured SPIR-V CFG.
    const safe_n_kv = @max(pc.n_kv_heads, 1);
    const bad = (@intFromBool(q_head >= pc.n_heads) |
        @intFromBool(pc.head_dim == 0) |
        @intFromBool(pc.seq_len == 0) |
        @intFromBool(pc.seq_len > 1024) |
        @intFromBool(pc.n_kv_heads == 0) |
        @intFromBool(pc.n_kv_heads > pc.n_heads) |
        @intFromBool((pc.n_heads % safe_n_kv) != 0) |
        @intFromBool(n_sg == 0) |
        @intFromBool(n_sg > 16)) != 0;
    if (bad) return;

    const group_ratio = pc.n_heads / pc.n_kv_heads;
    const kv_head = q_head / group_ratio;
    const kv_dim = pc.n_kv_heads * pc.head_dim;
    const q_base = q_head * pc.head_dim;
    const kv_head_off = kv_head * pc.head_dim;

    // Pass 1: dot(Q, K[t]) * scale stored in workgroup SRAM while tracking local max.
    var local_max: f32 = -3.402823466e+38;
    var t: u32 = tid;
    while (t < pc.seq_len) : (t += wg_size) {
        const k_base = t * kv_dim + kv_head_off;
        var dot: f32 = 0.0;
        var d: u32 = 0;
        while (d < pc.head_dim) : (d += 1) {
            dot += pc.q_ptr[q_base + d] * pc.k_cache_ptr[k_base + d];
        }
        const score = dot * pc.scale;
        smem_scores[t] = score;
        local_max = @max(local_max, score);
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

    // Pass 2: numerically stable exp(score - max) and sum reduction in disjoint `smem_red[16..]`.
    var local_sum: f32 = 0.0;
    t = tid;
    while (t < pc.seq_len) : (t += wg_size) {
        const e = @exp(smem_scores[t] - global_max);
        smem_scores[t] = e;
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
    const inv_sum: f32 = 1.0 / total_sum;

    // Pass 3: weighted sum of V vectors across the cached sequence.
    var d: u32 = tid;
    while (d < pc.head_dim) : (d += wg_size) {
        var acc: f32 = 0.0;
        var ti: u32 = 0;
        while (ti < pc.seq_len) : (ti += 1) {
            acc += smem_scores[ti] * pc.v_cache_ptr[ti * kv_dim + kv_head_off + d];
        }
        pc.out_ptr[q_base + d] = acc * inv_sum;
    }
}
