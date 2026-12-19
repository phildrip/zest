//! Plain Zig row-major split-plane Q4_0 GEMV for Gemma-4 26B-A4B MoE weights,
//! compiled zero-LLVM via ZestSSA -> SPIR-V 1.6.
//!
//! Why: Reads `convert_gemma4_moe.py` weights straight out of the zero-copy UMA
//! buffer with zero repacking and zero `Int8` capability. Because every matrix
//! row has `cols` divisible by 256, `packed_ptr` is 16-byte aligned and each
//! 32-weight block occupies 4 contiguous `u32` words (low nibble = even element,
//! high nibble = odd element, bias `+8`) paired with one `f32` scale.
//!
//! How: Assigns one workgroup lane per `u32` word (stride-1 coalesced 4-byte reads
//! across wave64) and processes `rows_per_wg = 8` output rows simultaneously so each
//! 8-element chunk of `x` and its zero-point sum `8 * sum(x)` are loaded once.

const gi = @import("std").zest.gpu.intrinsics;

const Gemma4Q4GemvPush = extern struct {
    packed_ptr: [*]addrspace(.physical_storage_buffer) const u32,
    scales_ptr: [*]addrspace(.physical_storage_buffer) const f32,
    x_ptr: [*]addrspace(.physical_storage_buffer) const f32,
    out_ptr: [*]addrspace(.physical_storage_buffer) f32,
    rows: u32,
    cols: u32,
};

const pc = @extern(*addrspace(.push_constant) const Gemma4Q4GemvPush, .{ .name = "pc" });
const rows_per_wg: u32 = 8;
const smem = @extern(*addrspace(.shared) [128]f32, .{ .name = "smem" });

export fn main() callconv(.{ .spirv_kernel = .{ .x = 64, .y = 1, .z = 1 } }) void {
    const row_base = @workGroupId(0) * rows_per_wg;
    const tid = @workItemId(0);
    const wg_size = @workGroupSize(0);
    const n_sg = gi.numSubgroups();
    // Combine all uniform guards into one exit branch for structured SPIR-V CFG.
    const bad = (@intFromBool(row_base >= pc.rows) |
        @intFromBool(pc.cols == 0) |
        @intFromBool((pc.cols & 31) != 0) |
        @intFromBool(n_sg == 0) |
        @intFromBool(n_sg > 16)) != 0;
    if (bad) return;

    const row_words = pc.cols >> 3;
    const n_blocks = pc.cols >> 5;
    // Clamp tail rows when `rows` is not a multiple of 8 so all lanes stay uniform.
    const max_row = pc.rows - 1;
    var row_word_bases: [rows_per_wg]u32 = undefined;
    var row_blk_bases: [rows_per_wg]u32 = undefined;
    inline for (0..rows_per_wg) |r| {
        const rr = @min(row_base + @as(u32, r), max_row);
        row_blk_bases[r] = rr * n_blocks;
        row_word_bases[r] = rr * row_words;
    }

    var acc: [rows_per_wg]f32 = .{ 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 };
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
            const packed_q = pc.packed_ptr[row_word_bases[r] + w_idx];
            const scale = pc.scales_ptr[row_blk_bases[r] + blk];
            var q_dot: f32 = 0.0;
            inline for (0..8) |j| {
                const q: f32 = @floatFromInt((packed_q >> @as(u5, j * 4)) & 0xf);
                q_dot += q * xv[j];
            }
            acc[r] += (q_dot - neg_8_x) * scale;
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
            if (row < pc.rows) {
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
