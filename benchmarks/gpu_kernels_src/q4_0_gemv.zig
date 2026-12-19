//! Plain Zig branchless Q4_0 matrix-vector multiply (with optional residual add)
//! compiled via ZestSSA -> SPIR-V 1.6 (zero LLVM).
//!
//! Layout: exact 18 bytes per 32-weight block (4.5 bpw) with zero unaligned loads
//! and zero `Int8`/`Int16` SPIR-V capabilities:
//!   - `qs`: `[n_out][4][n_blocks]u32` (16B/block; lane-coalesced word `w` packs
//!     8 consecutive 4-bit unsigned nibbles `q = w_i + 8` for cols `blk*32 + w*8 + j`).
//!   - `scales`: `[ceil(n_out * n_blocks / 2)]u32` (2B/block; IEEE binary16 scale `d`).

const gi = @import("std").zest.gpu.intrinsics;

const Q4GemvPush = extern struct {
    qs_ptr: [*]addrspace(.physical_storage_buffer) const u32,
    scales_ptr: [*]addrspace(.physical_storage_buffer) const u32,
    x_ptr: [*]addrspace(.physical_storage_buffer) const f32,
    residual_ptr: [*]addrspace(.physical_storage_buffer) const f32,
    out_ptr: [*]addrspace(.physical_storage_buffer) f32,
    n_in: u32,
    n_out: u32,
    add_residual: u32,
    pad: u32 = 0,
};

const pc = @extern(*addrspace(.push_constant) const Q4GemvPush, .{ .name = "pc" });
const rows_per_wg: u32 = 8;
const smem = @extern(*addrspace(.shared) [128]f32, .{ .name = "smem" });

/// Decodes IEEE-754 binary16 bits in the low 16 bits of `h` to `f32` without
/// requiring SPIR-V `Float16` or `Int16` capabilities.
inline fn f16BitsToF32(h: u32) f32 {
    const sign: u32 = (h & 0x8000) << 16;
    const exp: u32 = (h >> 10) & 0x1f;
    const mant: u32 = h & 0x03ff;
    const normal_val: f32 = @bitCast(sign | ((exp + 112) << 23) | (mant << 13));
    const sub_mag: f32 = @as(f32, @floatFromInt(mant)) * @as(f32, @bitCast(@as(u32, 0x33800000)));
    const sub_val: f32 = @bitCast(sign | @as(u32, @bitCast(sub_mag)));
    const inf_nan: f32 = @bitCast(sign | 0x7f800000 | (mant << 13));
    return if (exp == 0) sub_val else if (exp == 31) inf_nan else normal_val;
}

export fn main() callconv(.{ .spirv_kernel = .{ .x = 64, .y = 1, .z = 1 } }) void {
    const row_base = @workGroupId(0) * rows_per_wg;
    const tid = @workItemId(0);
    const wg_size = @workGroupSize(0);
    const n_sg = gi.numSubgroups();
    // Combine uniform guards into a single exit branch for structured SPIR-V CFG.
    const bad = (@intFromBool(row_base >= pc.n_out) | @intFromBool(n_sg == 0) | @intFromBool(n_sg > 16)) != 0;
    if (bad) return;

    const n_blocks = pc.n_in >> 5;
    // Clamp trailing rows for non-multiple `n_out` so all 4 lanes issue safe loads without diverging.
    const max_row = pc.n_out - 1;
    var row_blk_bases: [rows_per_wg]u32 = undefined;
    var row_qs_bases: [rows_per_wg]u32 = undefined;
    inline for (0..rows_per_wg) |r| {
        const rr = @min(row_base + @as(u32, r), max_row);
        row_blk_bases[r] = rr * n_blocks;
        row_qs_bases[r] = row_blk_bases[r] << 2;
    }

    var acc: [rows_per_wg]f32 = .{ 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 };
    var blk: u32 = tid;
    while (blk < n_blocks) : (blk += wg_size) {
        var d: [rows_per_wg]f32 = undefined;
        var q_dot: [rows_per_wg]f32 = .{ 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 };
        var x_sum: f32 = 0.0;
        const blk_x_base = blk << 5;

        inline for (0..rows_per_wg) |r| {
            const global_blk = row_blk_bases[r] + blk;
            const scale_word = pc.scales_ptr[global_blk >> 1];
            const half_word = if ((global_blk & 1) == 0) scale_word else (scale_word >> 16);
            d[r] = f16BitsToF32(half_word & 0xffff);
        }

        // Load each 8-float chunk of `x` once into registers and reuse it across all 4 rows,
        // cutting redundant `x` global loads and zero-point sums by 4x.
        inline for (0..4) |w| {
            const x_base = blk_x_base + @as(u32, w * 8);
            var xv: [8]f32 = undefined;
            inline for (0..8) |j| {
                xv[j] = pc.x_ptr[x_base + @as(u32, j)];
                x_sum += xv[j];
            }
            const w_off = @as(u32, w) * n_blocks + blk;
            // Plane-major `w * n_blocks + blk` makes all 64 lanes issue contiguous `u32` reads.
            inline for (0..rows_per_wg) |r| {
                const packed_q = pc.qs_ptr[row_qs_bases[r] + w_off];
                inline for (0..8) |j| {
                    const q: f32 = @floatFromInt((packed_q >> @as(u5, j * 4)) & 0xf);
                    q_dot[r] += q * xv[j];
                }
            }
        }
        // Factor out the constant zero-point (-8) once per block per row instead of 32 subtractions.
        const neg_8_x = 8.0 * x_sum;
        inline for (0..rows_per_wg) |r| {
            acc[r] += (q_dot[r] - neg_8_x) * d[r];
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
            if (row < pc.n_out) {
                var total: f32 = 0.0;
                var s: u32 = 0;
                while (s < n_sg) : (s += 1) {
                    total += smem[@as(u32, r) * 16 + s];
                }
                if (pc.add_residual != 0) {
                    total += pc.residual_ptr[row];
                }
                pc.out_ptr[row] = total;
            }
        }
    }
}
