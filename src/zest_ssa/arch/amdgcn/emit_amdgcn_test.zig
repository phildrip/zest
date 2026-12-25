//! TDD unit tests and live AMD Cezanne `gfx90c` `/dev/kfd` verification suite for
//! Zest's pure-Zig, zero-LLVM, zero-Mesa, zero-ROCm `ZestSSA -> AMDGCN (gfx90c)` backend.
//!
//! Runs with zero `-lc`, zero Vulkan, and zero external assembler:
//!   `timeout -k 2s 120s ./zest-out/bin/zest test --zig-lib-dir lib src/zest_ssa/amdgcn_test.zig`

const std = @import("std");
const builtin = @import("builtin");
const linux = std.os.linux;
const testing = std.testing;

const kfd = std.zest.gpu.kfd;

const ir = @import("../../ir.zig");
const cfg_mod = @import("../../cfg.zig");
const verify_mod = @import("../../verify.zig");
const gvn = @import("../../gvn.zig");
const licm = @import("../../licm.zig");
const gpu_uniformity = @import("../../gpu_uniformity.zig");
const emit_amdgcn = @import("emit_amdgcn.zig");

const Func = ir.Func;
const Cfg = cfg_mod.Cfg;
const MemFlags = ir.MemFlags;
const TargetConfig = ir.TargetConfig;

const gpu_target: TargetConfig = .{ .ptr_bits = 64, .endian = .little };

/// Push-constant / kernarg layout for `saxpy_f32`.
const SaxpyArgs = extern struct {
    x_ptr: u64,
    y_ptr: u64,
    a: f32,
    n: u32,
};

/// Push-constant / kernarg layout for `relu_scale_f32`.
const ReluScaleArgs = extern struct {
    x_ptr: u64,
    y_ptr: u64,
    scale: f32,
    bias: f32,
    n: u32,
    pad: u32 = 0,
};

/// Push-constant / kernarg layout for Gemma-4 split-plane `q4_0_gemv`.
const Q4SplitArgs = extern struct {
    packed_ptr: u64,
    scales_ptr: u64,
    x_ptr: u64,
    y_ptr: u64,
    m: u32,
    k: u32,
};

/// Push-constant / kernarg layout for the combined edge-case hardware kernel.
const EdgeArgs = extern struct {
    in_ptr: u64,
    out_ptr: u64,
    n: u32,
    pad: u32 = 0,
};

comptime {
    std.debug.assert(@sizeOf(SaxpyArgs) == 24);
    std.debug.assert(@sizeOf(ReluScaleArgs) == 32);
    std.debug.assert(@sizeOf(Q4SplitArgs) == 40);
    std.debug.assert(@sizeOf(EdgeArgs) == 24);
}

/// Returns monotonic wall clock time in nanoseconds via raw Linux syscall.
fn nowNs() u64 {
    var ts: linux.timespec = undefined;
    const rc = linux.clock_gettime(.MONOTONIC, &ts);
    if (linux.errno(rc) != .SUCCESS) return 0;
    return @as(u64, @intCast(@max(ts.sec, 0))) * 1_000_000_000 + @as(u64, @intCast(@max(ts.nsec, 0)));
}

/// Allocates page-aligned anonymous cached host RAM for zero-copy `USERPTR` UMA.
fn mmapHostPages(byte_len: usize) ![]align(4096) u8 {
    const rc = linux.mmap(
        null,
        byte_len,
        .{ .READ = true, .WRITE = true },
        .{ .TYPE = .PRIVATE, .ANONYMOUS = true },
        -1,
        0,
    );
    if (linux.errno(rc) != .SUCCESS) return error.OutOfMemory;
    const ptr: [*]align(4096) u8 = @ptrFromInt(rc);
    return ptr[0..byte_len];
}

/// Releases anonymous pages allocated by `mmapHostPages`.
fn munmapHostPages(slice: []align(4096) u8) void {
    _ = linux.munmap(slice.ptr, slice.len);
}

/// Checks whether `/dev/kfd` is accessible on this Linux host.
fn kfdAvailable() bool {
    if (builtin.target.os.tag != .linux) return false;
    const rc = linux.open("/dev/kfd", .{ .ACCMODE = .RDWR, .CLOEXEC = true }, 0);
    if (linux.errno(rc) != .SUCCESS) return false;
    _ = linux.close(@intCast(rc));
    return true;
}

/// Builds `MemFlags` for a `.global` memory operation with the given power-of-two alignment.
fn globalMemFlags(align_bytes: u32) MemFlags {
    var flags = MemFlags.fromAlign(align_bytes);
    flags.addr_space = .global;
    return flags;
}

/// Runs `verify -> gvn -> licm -> verify -> gpu_uniformity.verify` on `func`.
fn optimizeAndVerify(gpa: std.mem.Allocator, func: *Func) !void {
    try verify_mod.verify(gpa, func);
    var cfg = try Cfg.compute(gpa, func);
    defer cfg.deinit(gpa);
    _ = try gvn.run(gpa, func, &cfg);
    var cfg2 = try Cfg.compute(gpa, func);
    defer cfg2.deinit(gpa);
    _ = try licm.run(gpa, func, &cfg2);
    try verify_mod.verify(gpa, func);
    var cfg3 = try Cfg.compute(gpa, func);
    defer cfg3.deinit(gpa);
    try gpu_uniformity.verify(gpa, func, &cfg3);
}

/// Builds `saxpy_f32`: `if (gid.x < n) y[gid.x] = a * x[gid.x] + y[gid.x];`.
fn buildSaxpyIr(gpa: std.mem.Allocator) !Func {
    var f = Func.init("saxpy_f32", gpu_target);
    errdefer f.deinit(gpa);

    const bb_entry = try f.addBlock(gpa);
    const bb_body = try f.addBlock(gpa);
    const bb_exit = try f.addBlock(gpa);

    const gid_x = try f.appendInst(gpa, bb_entry, .gpu_builtin, .i32, .{ .gpu_builtin = .global_id_x });
    const n = try f.appendInst(gpa, bb_entry, .gpu_push_const, .i32, .{ .gpu_push_const = @offsetOf(SaxpyArgs, "n") });
    const in_bounds = try f.appendInst(gpa, bb_entry, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = gid_x, .b = n } });
    _ = try f.addBrIf(gpa, bb_entry, in_bounds, bb_body, &.{}, bb_exit, &.{});

    const x_base = try f.appendInst(gpa, bb_body, .gpu_push_const, .ptr, .{ .gpu_push_const = @offsetOf(SaxpyArgs, "x_ptr") });
    const y_base = try f.appendInst(gpa, bb_body, .gpu_push_const, .ptr, .{ .gpu_push_const = @offsetOf(SaxpyArgs, "y_ptr") });
    const a = try f.appendInst(gpa, bb_body, .gpu_push_const, .f32, .{ .gpu_push_const = @offsetOf(SaxpyArgs, "a") });
    const gid_u64 = try f.appendInst(gpa, bb_body, .zext, .i64, .{ .un = .{ .a = gid_x } });
    const four = try f.addIconst(gpa, bb_body, .i64, 4);
    const byte_off = try f.appendInst(gpa, bb_body, .mul, .i64, .{ .bin = .{ .a = gid_u64, .b = four } });
    const x_ptr = try f.appendInst(gpa, bb_body, .ptr_add, .ptr, .{ .bin = .{ .a = x_base, .b = byte_off } });
    const y_ptr = try f.appendInst(gpa, bb_body, .ptr_add, .ptr, .{ .bin = .{ .a = y_base, .b = byte_off } });
    const flags4 = globalMemFlags(4);
    const xv = try f.appendInst(gpa, bb_body, .load, .f32, .{ .load = .{ .ptr = x_ptr, .off = 0, .flags = flags4 } });
    const yv = try f.appendInst(gpa, bb_body, .load, .f32, .{ .load = .{ .ptr = y_ptr, .off = 0, .flags = flags4 } });
    const ax = try f.appendInst(gpa, bb_body, .fmul, .f32, .{ .bin = .{ .a = a, .b = xv } });
    const res = try f.appendInst(gpa, bb_body, .fadd, .f32, .{ .bin = .{ .a = ax, .b = yv } });
    _ = try f.appendInst(gpa, bb_body, .store, .void, .{ .store = .{ .ptr = y_ptr, .val = res, .off = 0, .flags = flags4 } });
    _ = try f.addJmp(gpa, bb_body, bb_exit, &.{});

    _ = try f.addRet(gpa, bb_exit, &.{});
    return f;
}

/// Builds `relu_scale_f32`:
/// `if (gid.x < n) { v = x[gid.x] * scale + bias; y[gid.x] = (v > 0.0) ? v : 0.0; }`.
fn buildReluScaleIr(gpa: std.mem.Allocator) !Func {
    var f = Func.init("relu_scale_f32", gpu_target);
    errdefer f.deinit(gpa);

    const bb_entry = try f.addBlock(gpa);
    const bb_body = try f.addBlock(gpa);
    const bb_exit = try f.addBlock(gpa);

    const gid_x = try f.appendInst(gpa, bb_entry, .gpu_builtin, .i32, .{ .gpu_builtin = .global_id_x });
    const n = try f.appendInst(gpa, bb_entry, .gpu_push_const, .i32, .{ .gpu_push_const = @offsetOf(ReluScaleArgs, "n") });
    const in_bounds = try f.appendInst(gpa, bb_entry, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = gid_x, .b = n } });
    _ = try f.addBrIf(gpa, bb_entry, in_bounds, bb_body, &.{}, bb_exit, &.{});

    const x_base = try f.appendInst(gpa, bb_body, .gpu_push_const, .ptr, .{ .gpu_push_const = @offsetOf(ReluScaleArgs, "x_ptr") });
    const y_base = try f.appendInst(gpa, bb_body, .gpu_push_const, .ptr, .{ .gpu_push_const = @offsetOf(ReluScaleArgs, "y_ptr") });
    const scale = try f.appendInst(gpa, bb_body, .gpu_push_const, .f32, .{ .gpu_push_const = @offsetOf(ReluScaleArgs, "scale") });
    const bias = try f.appendInst(gpa, bb_body, .gpu_push_const, .f32, .{ .gpu_push_const = @offsetOf(ReluScaleArgs, "bias") });
    const zero_f = try f.addFconst(gpa, bb_body, .f32, @as(u32, @bitCast(@as(f32, 0.0))));

    const gid_u64 = try f.appendInst(gpa, bb_body, .zext, .i64, .{ .un = .{ .a = gid_x } });
    const four = try f.addIconst(gpa, bb_body, .i64, 4);
    const byte_off = try f.appendInst(gpa, bb_body, .mul, .i64, .{ .bin = .{ .a = gid_u64, .b = four } });
    const x_ptr = try f.appendInst(gpa, bb_body, .ptr_add, .ptr, .{ .bin = .{ .a = x_base, .b = byte_off } });
    const y_ptr = try f.appendInst(gpa, bb_body, .ptr_add, .ptr, .{ .bin = .{ .a = y_base, .b = byte_off } });
    const flags4 = globalMemFlags(4);

    const xv = try f.appendInst(gpa, bb_body, .load, .f32, .{ .load = .{ .ptr = x_ptr, .off = 0, .flags = flags4 } });
    const scaled = try f.appendInst(gpa, bb_body, .fmul, .f32, .{ .bin = .{ .a = xv, .b = scale } });
    const biased = try f.appendInst(gpa, bb_body, .fadd, .f32, .{ .bin = .{ .a = scaled, .b = bias } });
    const pos = try f.appendInst(gpa, bb_body, .fcmp, .i1, .{ .fcmp = .{ .cond = .ogt, .a = biased, .b = zero_f } });
    const out_v = try f.appendInst(gpa, bb_body, .select, .f32, .{ .select = .{ .cond = pos, .t = biased, .f = zero_f } });
    _ = try f.appendInst(gpa, bb_body, .store, .void, .{ .store = .{ .ptr = y_ptr, .val = out_v, .off = 0, .flags = flags4 } });
    _ = try f.addJmp(gpa, bb_body, bb_exit, &.{});

    _ = try f.addRet(gpa, bb_exit, &.{});
    return f;
}

/// Builds Gemma-4 split-plane `q4_0_gemv`: 1 Wave64 workgroup per output row (`grid = M * 64`, `local = 64`).
///
/// Each 32-weight block stores 4 contiguous `u32` words in `packed_ptr` (nibble `j` holds
/// weight `x[w_idx * 8 + j] + 8` for `j = 0..7`) paired with one `f32` scale in `scales_ptr`.
fn buildQ4SplitGemvIr(gpa: std.mem.Allocator) !Func {
    var f = Func.init("q4_0_gemv", gpu_target);
    errdefer f.deinit(gpa);

    const bb_entry = try f.addBlock(gpa);
    const bb_loop = try f.addBlock(gpa);
    const bb_body = try f.addBlock(gpa);
    const bb_done = try f.addBlock(gpa);
    const bb_write = try f.addBlock(gpa);
    const bb_exit = try f.addBlock(gpa);

    const row = try f.appendInst(gpa, bb_entry, .gpu_builtin, .i32, .{ .gpu_builtin = .group_id_x });
    const tid = try f.appendInst(gpa, bb_entry, .gpu_builtin, .i32, .{ .gpu_builtin = .local_id_x });
    const wg_size = try f.appendInst(gpa, bb_entry, .gpu_builtin, .i32, .{ .gpu_builtin = .workgroup_size_x });
    const packed_base = try f.appendInst(gpa, bb_entry, .gpu_push_const, .ptr, .{ .gpu_push_const = @offsetOf(Q4SplitArgs, "packed_ptr") });
    const scales_base = try f.appendInst(gpa, bb_entry, .gpu_push_const, .ptr, .{ .gpu_push_const = @offsetOf(Q4SplitArgs, "scales_ptr") });
    const x_base = try f.appendInst(gpa, bb_entry, .gpu_push_const, .ptr, .{ .gpu_push_const = @offsetOf(Q4SplitArgs, "x_ptr") });
    const y_base = try f.appendInst(gpa, bb_entry, .gpu_push_const, .ptr, .{ .gpu_push_const = @offsetOf(Q4SplitArgs, "y_ptr") });
    const k = try f.appendInst(gpa, bb_entry, .gpu_push_const, .i32, .{ .gpu_push_const = @offsetOf(Q4SplitArgs, "k") });

    const c0_i32 = try f.addIconst(gpa, bb_entry, .i32, 0);
    const c2_i32 = try f.addIconst(gpa, bb_entry, .i32, 2);
    const c3_i32 = try f.addIconst(gpa, bb_entry, .i32, 3);
    const c5_i32 = try f.addIconst(gpa, bb_entry, .i32, 5);
    const c0f_mask = try f.addIconst(gpa, bb_entry, .i32, 0x0f);
    const c8_f = try f.addFconst(gpa, bb_entry, .f32, @as(u32, @bitCast(@as(f32, 8.0))));
    const c0_f = try f.addFconst(gpa, bb_entry, .f32, @as(u32, @bitCast(@as(f32, 0.0))));
    const c4_i64 = try f.addIconst(gpa, bb_entry, .i64, 4);
    const flags4 = globalMemFlags(4);

    const row_words = try f.appendInst(gpa, bb_entry, .shr_u, .i32, .{ .bin = .{ .a = k, .b = c3_i32 } });
    const n_blocks = try f.appendInst(gpa, bb_entry, .shr_u, .i32, .{ .bin = .{ .a = k, .b = c5_i32 } });

    const row_word_base = try f.appendInst(gpa, bb_entry, .mul, .i32, .{ .bin = .{ .a = row, .b = row_words } });
    const row_word_base64 = try f.appendInst(gpa, bb_entry, .zext, .i64, .{ .un = .{ .a = row_word_base } });
    const row_word_off = try f.appendInst(gpa, bb_entry, .mul, .i64, .{ .bin = .{ .a = row_word_base64, .b = c4_i64 } });
    const packed_row_ptr = try f.appendInst(gpa, bb_entry, .ptr_add, .ptr, .{ .bin = .{ .a = packed_base, .b = row_word_off } });

    const row_blk_base = try f.appendInst(gpa, bb_entry, .mul, .i32, .{ .bin = .{ .a = row, .b = n_blocks } });
    const row_blk_base64 = try f.appendInst(gpa, bb_entry, .zext, .i64, .{ .un = .{ .a = row_blk_base } });
    const row_blk_off = try f.appendInst(gpa, bb_entry, .mul, .i64, .{ .bin = .{ .a = row_blk_base64, .b = c4_i64 } });
    const scales_row_ptr = try f.appendInst(gpa, bb_entry, .ptr_add, .ptr, .{ .bin = .{ .a = scales_base, .b = row_blk_off } });

    _ = try f.addJmp(gpa, bb_entry, bb_loop, &.{ tid, c0_f });

    const w_idx = try f.addBlockParam(gpa, bb_loop, .i32);
    const acc = try f.addBlockParam(gpa, bb_loop, .f32);
    const more = try f.appendInst(gpa, bb_loop, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = w_idx, .b = row_words } });
    _ = try f.addBrIf(gpa, bb_loop, more, bb_body, &.{}, bb_done, &.{});

    const w_idx64 = try f.appendInst(gpa, bb_body, .zext, .i64, .{ .un = .{ .a = w_idx } });
    const w_off = try f.appendInst(gpa, bb_body, .mul, .i64, .{ .bin = .{ .a = w_idx64, .b = c4_i64 } });
    const p_ptr = try f.appendInst(gpa, bb_body, .ptr_add, .ptr, .{ .bin = .{ .a = packed_row_ptr, .b = w_off } });
    const packed_q = try f.appendInst(gpa, bb_body, .load, .i32, .{ .load = .{ .ptr = p_ptr, .off = 0, .flags = flags4 } });

    const blk = try f.appendInst(gpa, bb_body, .shr_u, .i32, .{ .bin = .{ .a = w_idx, .b = c2_i32 } });
    const blk64 = try f.appendInst(gpa, bb_body, .zext, .i64, .{ .un = .{ .a = blk } });
    const blk_off = try f.appendInst(gpa, bb_body, .mul, .i64, .{ .bin = .{ .a = blk64, .b = c4_i64 } });
    const s_ptr = try f.appendInst(gpa, bb_body, .ptr_add, .ptr, .{ .bin = .{ .a = scales_row_ptr, .b = blk_off } });
    const scale = try f.appendInst(gpa, bb_body, .load, .f32, .{ .load = .{ .ptr = s_ptr, .off = 0, .flags = flags4 } });

    const x_idx0 = try f.appendInst(gpa, bb_body, .shl, .i32, .{ .bin = .{ .a = w_idx, .b = c3_i32 } });
    const x_idx0_64 = try f.appendInst(gpa, bb_body, .zext, .i64, .{ .un = .{ .a = x_idx0 } });
    const x_off0 = try f.appendInst(gpa, bb_body, .mul, .i64, .{ .bin = .{ .a = x_idx0_64, .b = c4_i64 } });
    const x_ptr0 = try f.appendInst(gpa, bb_body, .ptr_add, .ptr, .{ .bin = .{ .a = x_base, .b = x_off0 } });

    var q_dot = c0_f;
    var x_sum = c0_f;
    inline for (0..8) |j| {
        const shift = try f.addIconst(gpa, bb_body, .i32, j * 4);
        const shifted = try f.appendInst(gpa, bb_body, .shr_u, .i32, .{ .bin = .{ .a = packed_q, .b = shift } });
        const nib = try f.appendInst(gpa, bb_body, .bit_and, .i32, .{ .bin = .{ .a = shifted, .b = c0f_mask } });
        const q_f = try f.appendInst(gpa, bb_body, .int_to_float_u, .f32, .{ .un = .{ .a = nib } });
        const xv = try f.appendInst(gpa, bb_body, .load, .f32, .{ .load = .{ .ptr = x_ptr0, .off = @intCast(j * 4), .flags = flags4 } });
        const prod = try f.appendInst(gpa, bb_body, .fmul, .f32, .{ .bin = .{ .a = q_f, .b = xv } });
        q_dot = try f.appendInst(gpa, bb_body, .fadd, .f32, .{ .bin = .{ .a = q_dot, .b = prod } });
        x_sum = try f.appendInst(gpa, bb_body, .fadd, .f32, .{ .bin = .{ .a = x_sum, .b = xv } });
    }
    const zero_bias = try f.appendInst(gpa, bb_body, .fmul, .f32, .{ .bin = .{ .a = c8_f, .b = x_sum } });
    const centered = try f.appendInst(gpa, bb_body, .fsub, .f32, .{ .bin = .{ .a = q_dot, .b = zero_bias } });
    const scaled = try f.appendInst(gpa, bb_body, .fmul, .f32, .{ .bin = .{ .a = centered, .b = scale } });
    const next_acc = try f.appendInst(gpa, bb_body, .fadd, .f32, .{ .bin = .{ .a = acc, .b = scaled } });
    const next_w = try f.appendInst(gpa, bb_body, .add, .i32, .{ .bin = .{ .a = w_idx, .b = wg_size } });
    _ = try f.addJmp(gpa, bb_body, bb_loop, &.{ next_w, next_acc });

    const row_sum = try f.appendInst(gpa, bb_done, .gpu_subgroup, .f32, .{ .gpu_subgroup = .{ .op = .fadd, .a = acc } });
    const is_lane0 = try f.appendInst(gpa, bb_done, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = tid, .b = c0_i32 } });
    _ = try f.addBrIf(gpa, bb_done, is_lane0, bb_write, &.{}, bb_exit, &.{});

    const row64 = try f.appendInst(gpa, bb_write, .zext, .i64, .{ .un = .{ .a = row } });
    const y_off = try f.appendInst(gpa, bb_write, .mul, .i64, .{ .bin = .{ .a = row64, .b = c4_i64 } });
    const y_ptr = try f.appendInst(gpa, bb_write, .ptr_add, .ptr, .{ .bin = .{ .a = y_base, .b = y_off } });
    _ = try f.appendInst(gpa, bb_write, .store, .void, .{ .store = .{ .ptr = y_ptr, .val = row_sum, .off = 0, .flags = flags4 } });
    _ = try f.addJmp(gpa, bb_write, bb_exit, &.{});

    _ = try f.addRet(gpa, bb_exit, &.{});
    return f;
}

/// Builds a partial-wave / barrier / merge-phi / ALU coverage kernel.
///
/// For `tid < n`:
///   `v = (tid & 1) == 0 ? fma(in[tid], 2.0, 1.0) : fsqrt(in[tid] + 4.0)`
///   (via real divergent `if / else / merge` block parameter!)
///   `barrier(.workgroup)`
///   `sum = gpu_subgroup(.fadd, v)` (under full `exec` after merge, testing `subgroup_lane_id` and `subgroup_size`)
///   `out[0] = sum`, `out[tid + 1] = v`, `out[65] = float(subgroup_size)`.
fn buildEdgeCoverageIr(gpa: std.mem.Allocator) !Func {
    var f = Func.init("edge_cov", gpu_target);
    errdefer f.deinit(gpa);

    const bb_entry = try f.addBlock(gpa);
    const bb_then = try f.addBlock(gpa);
    const bb_else = try f.addBlock(gpa);
    const bb_merge = try f.addBlock(gpa);
    const bb_write = try f.addBlock(gpa);
    const bb_exit = try f.addBlock(gpa);

    const tid = try f.appendInst(gpa, bb_entry, .gpu_builtin, .i32, .{ .gpu_builtin = .local_id_x });
    const lane = try f.appendInst(gpa, bb_entry, .gpu_builtin, .i32, .{ .gpu_builtin = .subgroup_lane_id });
    const sg_sz = try f.appendInst(gpa, bb_entry, .gpu_builtin, .i32, .{ .gpu_builtin = .subgroup_size });
    const in_base = try f.appendInst(gpa, bb_entry, .gpu_push_const, .ptr, .{ .gpu_push_const = @offsetOf(EdgeArgs, "in_ptr") });
    const out_base = try f.appendInst(gpa, bb_entry, .gpu_push_const, .ptr, .{ .gpu_push_const = @offsetOf(EdgeArgs, "out_ptr") });
    const c0_i32 = try f.addIconst(gpa, bb_entry, .i32, 0);
    const c1_i32 = try f.addIconst(gpa, bb_entry, .i32, 1);
    const c4_i64 = try f.addIconst(gpa, bb_entry, .i64, 4);
    const c1_f = try f.addFconst(gpa, bb_entry, .f32, @as(u32, @bitCast(@as(f32, 1.0))));
    const c2_f = try f.addFconst(gpa, bb_entry, .f32, @as(u32, @bitCast(@as(f32, 2.0))));
    const c4_f = try f.addFconst(gpa, bb_entry, .f32, @as(u32, @bitCast(@as(f32, 4.0))));
    const flags4 = globalMemFlags(4);

    const tid64 = try f.appendInst(gpa, bb_entry, .zext, .i64, .{ .un = .{ .a = tid } });
    const in_off = try f.appendInst(gpa, bb_entry, .mul, .i64, .{ .bin = .{ .a = tid64, .b = c4_i64 } });
    const in_ptr = try f.appendInst(gpa, bb_entry, .ptr_add, .ptr, .{ .bin = .{ .a = in_base, .b = in_off } });
    const iv = try f.appendInst(gpa, bb_entry, .load, .f32, .{ .load = .{ .ptr = in_ptr, .off = 0, .flags = flags4 } });
    const is_odd_bits = try f.appendInst(gpa, bb_entry, .bit_and, .i32, .{ .bin = .{ .a = lane, .b = c1_i32 } });
    const is_even = try f.appendInst(gpa, bb_entry, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = is_odd_bits, .b = c0_i32 } });
    _ = try f.addBrIf(gpa, bb_entry, is_even, bb_then, &.{}, bb_else, &.{});

    const t_val = try f.appendInst(gpa, bb_then, .fma, .f32, .{ .fma = .{ .a = iv, .b = c2_f, .c = c1_f } });
    _ = try f.addJmp(gpa, bb_then, bb_merge, &.{t_val});

    const e_in = try f.appendInst(gpa, bb_else, .fadd, .f32, .{ .bin = .{ .a = iv, .b = c4_f } });
    const e_sq = try f.appendInst(gpa, bb_else, .fsqrt, .f32, .{ .un = .{ .a = e_in } });
    const e_val = try f.appendInst(gpa, bb_else, .fneg, .f32, .{ .un = .{ .a = e_sq } });
    _ = try f.addJmp(gpa, bb_else, bb_merge, &.{e_val});

    const merged_v = try f.addBlockParam(gpa, bb_merge, .f32);
    _ = try f.appendInst(gpa, bb_merge, .gpu_barrier, .void, .{ .gpu_barrier = .workgroup });
    const sg_sum = try f.appendInst(gpa, bb_merge, .gpu_subgroup, .f32, .{ .gpu_subgroup = .{ .op = .fadd, .a = merged_v } });
    const out_ptr = try f.appendInst(gpa, bb_merge, .ptr_add, .ptr, .{ .bin = .{ .a = out_base, .b = in_off } });
    _ = try f.appendInst(gpa, bb_merge, .store, .void, .{ .store = .{ .ptr = out_ptr, .val = merged_v, .off = 4, .flags = flags4 } });
    const is_l0 = try f.appendInst(gpa, bb_merge, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = tid, .b = c0_i32 } });
    _ = try f.addBrIf(gpa, bb_merge, is_l0, bb_write, &.{}, bb_exit, &.{});

    _ = try f.appendInst(gpa, bb_write, .store, .void, .{ .store = .{ .ptr = out_base, .val = sg_sum, .off = 0, .flags = flags4 } });
    const sg_sz_f = try f.appendInst(gpa, bb_write, .int_to_float_u, .f32, .{ .un = .{ .a = sg_sz } });
    _ = try f.appendInst(gpa, bb_write, .store, .void, .{ .store = .{ .ptr = out_base, .val = sg_sz_f, .off = 65 * 4, .flags = flags4 } });
    _ = try f.addJmp(gpa, bb_write, bb_exit, &.{});

    _ = try f.addRet(gpa, bb_exit, &.{});
    return f;
}

test "amdgcn: ELF64 .hsaco format, kernel descriptor, and negative guard tests" {
    const gpa = testing.allocator;

    // 1. Valid SAXPY compilation -> kfd.parseHsaco validates ELF64, PT_LOAD, .kd, entry_byte_offset = 256.
    {
        var f = try buildSaxpyIr(gpa);
        defer f.deinit(gpa);
        try optimizeAndVerify(gpa, &f);

        var res = try emit_amdgcn.emitHsacoWithStats(gpa, &f, .{
            .workgroup_size = .{ 256, 1, 1 },
            .push_const_size = @sizeOf(SaxpyArgs),
            .entry_name = "saxpy_f32",
        });
        defer res.deinit(gpa);

        var parsed = try kfd.parseHsaco(gpa, res.hsaco);
        defer parsed.deinit(gpa);
        try testing.expectEqual(@as(usize, 1), parsed.kernels.len);
        const name = parsed.name_slab[parsed.kernels[0].name_offset .. parsed.kernels[0].name_offset + parsed.kernels[0].name_len];
        try testing.expectEqualStrings("saxpy_f32", name);
        try testing.expectEqual(@as(i64, 256), parsed.kernels[0].kernel.entry_byte_offset);
        try testing.expectEqual(@as(u32, @sizeOf(SaxpyArgs)), parsed.kernels[0].kernel.kernarg_size);
        try testing.expectEqual(@as(u32, 0), parsed.kernels[0].kernel.private_segment_size);
        try testing.expectEqual(@as(u32, 0), parsed.kernels[0].kernel.group_segment_size);
        try testing.expect(res.vgpr_count >= 1 and res.vgpr_count <= 256);
        try testing.expect(res.sgpr_count >= 5 and res.sgpr_count <= 102);
        try testing.expect(res.code_bytes >= 4 and (res.code_bytes % 4) == 0);

        // Verify exact `compute_pgm_rsrc1` / `rsrc2` / `kernel_code_properties` fields in `.kd` at 0x100.
        const kd_off: usize = parsed.kernels[0].kernel.kd_offset;
        const rsrc1 = std.mem.readInt(u32, res.hsaco[kd_off + 0x30 ..][0..4], .little);
        const rsrc2 = std.mem.readInt(u32, res.hsaco[kd_off + 0x34 ..][0..4], .little);
        const props = std.mem.readInt(u32, res.hsaco[kd_off + 0x38 ..][0..4], .little);
        try testing.expectEqual(@as(u32, 0x00af0000), rsrc1 & 0xffff_fc00);
        try testing.expectEqual(@as(u32, 0x88), rsrc2 & 0x0000_00ff); // user_sgpr_count=4 | enable_workgroup_id_x
        try testing.expectEqual(@as(u32, 0x0a), props); // dispatch_ptr | kernarg_segment_ptr
    }

    // 2. Reject divergent workgroup barrier via `gpu_uniformity.verify`.
    {
        var f = Func.init("div_barrier", gpu_target);
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const bb_t = try f.addBlock(gpa);
        const bb_e = try f.addBlock(gpa);
        const tid = try f.appendInst(gpa, bb0, .gpu_builtin, .i32, .{ .gpu_builtin = .local_id_x });
        const z = try f.addIconst(gpa, bb0, .i32, 0);
        const cond = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = tid, .b = z } });
        _ = try f.addBrIf(gpa, bb0, cond, bb_t, &.{}, bb_e, &.{});
        _ = try f.appendInst(gpa, bb_t, .gpu_barrier, .void, .{ .gpu_barrier = .workgroup });
        _ = try f.addJmp(gpa, bb_t, bb_e, &.{});
        _ = try f.addRet(gpa, bb_e, &.{});
        try testing.expectError(error.DivergentWorkgroupBarrier, emit_amdgcn.emitHsaco(gpa, &f, .{
            .workgroup_size = .{ 64, 1, 1 },
            .push_const_size = 0,
        }));
    }

    // 3. Reject unsupported scalar type (`f64`).
    {
        var f = Func.init("bad_f64", gpu_target);
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const c = try f.addFconst(gpa, bb0, .f64, @bitCast(@as(f64, 1.5)));
        _ = try f.appendInst(gpa, bb0, .fneg, .f64, .{ .un = .{ .a = c } });
        _ = try f.addRet(gpa, bb0, &.{});
        try testing.expectError(error.Unsupported, emit_amdgcn.emitHsaco(gpa, &f, .{
            .workgroup_size = .{ 64, 1, 1 },
            .push_const_size = 0,
        }));
    }

    // 4. Reject out-of-bounds push constant offset.
    {
        var f = Func.init("bad_pc", gpu_target);
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        _ = try f.appendInst(gpa, bb0, .gpu_push_const, .ptr, .{ .gpu_push_const = 12 });
        _ = try f.addRet(gpa, bb0, &.{});
        try testing.expectError(error.InvalidPushConstantOffset, emit_amdgcn.emitHsaco(gpa, &f, .{
            .workgroup_size = .{ 64, 1, 1 },
            .push_const_size = 16,
        }));
    }

    // 5. Reject unsupported `gpu_atomic` variants (`.xchg`, `.i64`, `.shared`).
    {
        var f = Func.init("bad_atomic_op", gpu_target);
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const p = try f.appendInst(gpa, bb0, .gpu_push_const, .ptr, .{ .gpu_push_const = 0 });
        const one = try f.addIconst(gpa, bb0, .i32, 1);
        var fl = globalMemFlags(4);
        fl.is_atomic = true;
        _ = try f.appendInst(gpa, bb0, .gpu_atomic, .i32, .{ .gpu_atomic = .{ .op = .xchg, .flags = fl, .ptr = p, .val = one } });
        _ = try f.addRet(gpa, bb0, &.{});
        try testing.expectError(error.Unsupported, emit_amdgcn.emitHsaco(gpa, &f, .{
            .workgroup_size = .{ 64, 1, 1 },
            .push_const_size = 8,
        }));
    }
    {
        var f = Func.init("bad_atomic_i64", gpu_target);
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const p = try f.appendInst(gpa, bb0, .gpu_push_const, .ptr, .{ .gpu_push_const = 0 });
        const one = try f.addIconst(gpa, bb0, .i64, 1);
        var fl = globalMemFlags(8);
        fl.is_atomic = true;
        _ = try f.appendInst(gpa, bb0, .gpu_atomic, .i64, .{ .gpu_atomic = .{ .op = .add, .flags = fl, .ptr = p, .val = one } });
        _ = try f.addRet(gpa, bb0, &.{});
        try testing.expectError(error.Unsupported, emit_amdgcn.emitHsaco(gpa, &f, .{
            .workgroup_size = .{ 64, 1, 1 },
            .push_const_size = 8,
        }));
    }
    {
        var f = Func.init("bad_atomic_shared", gpu_target);
        defer f.deinit(gpa);
        const slot = try f.addGpuSharedSlot(gpa, .{ .elem_ty = .i32, .len = 16, .alignment = 4 });
        const bb0 = try f.addBlock(gpa);
        const sp = try f.appendInst(gpa, bb0, .gpu_shared_ptr, .ptr, .{ .slot_off = .{ .slot = slot, .off = 0 } });
        const one = try f.addIconst(gpa, bb0, .i32, 1);
        const fl: ir.MemFlags = .{ .align_log2 = 2, .addr_space = .shared, .is_atomic = true };
        _ = try f.appendInst(gpa, bb0, .gpu_atomic, .i32, .{ .gpu_atomic = .{ .op = .add, .flags = fl, .ptr = sp, .val = one } });
        _ = try f.addRet(gpa, bb0, &.{});
        try testing.expectError(error.Unsupported, emit_amdgcn.emitHsaco(gpa, &f, .{
            .workgroup_size = .{ 64, 1, 1 },
            .push_const_size = 8,
        }));
    }

    // 6. Reject empty entry name, embedded NUL, and unsupported 2D/3D workgroup sizes.
    {
        var f = try buildSaxpyIr(gpa);
        defer f.deinit(gpa);
        try testing.expectError(error.Unsupported, emit_amdgcn.emitHsaco(gpa, &f, .{
            .workgroup_size = .{ 256, 1, 1 },
            .push_const_size = @sizeOf(SaxpyArgs),
            .entry_name = "",
        }));
        try testing.expectError(error.Unsupported, emit_amdgcn.emitHsaco(gpa, &f, .{
            .workgroup_size = .{ 256, 1, 1 },
            .push_const_size = @sizeOf(SaxpyArgs),
            .entry_name = "bad\x00name",
        }));
        try testing.expectError(error.Unsupported, emit_amdgcn.emitHsaco(gpa, &f, .{
            .workgroup_size = .{ 64, 2, 1 },
            .push_const_size = @sizeOf(SaxpyArgs),
        }));
    }

    // 7. Reject `buildHsacoElf` overflow and embedded NUL directly, and verify `gfx90c` `gran_sgpr`
    //    accounts for `+4` SGPRs (+2 `xnack_mask`, +2 `vcc`) matching `llvm-mc -mcpu=gfx90c`.
    {
        try testing.expectError(error.Unsupported, emit_amdgcn.buildHsacoElf(gpa, "a\x00b", &.{0xbf810000}, 0, 0, 4, 8));
        try testing.expectError(error.OutOfRegisters, emit_amdgcn.buildHsacoElf(gpa, "k", &.{0xbf810000}, 0, std.math.maxInt(u32), 4, 8));
        try testing.expectError(error.OutOfRegisters, emit_amdgcn.buildHsacoElf(gpa, "k", &.{0xbf810000}, 0, 0, 4, 103));

        const gran_cases = [_]struct { sgpr: u32, expected: u32 }{
            .{ .sgpr = 5, .expected = 1 },
            .{ .sgpr = 6, .expected = 1 },
            .{ .sgpr = 13, .expected = 2 },
            .{ .sgpr = 14, .expected = 2 },
            .{ .sgpr = 101, .expected = 13 },
            .{ .sgpr = 102, .expected = 13 },
        };
        for (gran_cases) |tc| {
            const elf = try emit_amdgcn.buildHsacoElf(gpa, "g", &.{0xbf810000}, 0, 0, 4, tc.sgpr);
            defer gpa.free(elf);
            const rsrc1 = std.mem.readInt(u32, elf[0x100 + 0x30 ..][0..4], .little);
            const got_gran = (rsrc1 >> 6) & 0xf;
            try testing.expectEqual(tc.expected, got_gran);
        }
    }

    // 8. Reject push-constant offset >= 1 MiB (SMEM u20 limit), ordered i1 icmp, atomic/volatile load, invalid casts.
    {
        var f = Func.init("bad_smem_off", gpu_target);
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        _ = try f.appendInst(gpa, bb0, .gpu_push_const, .i32, .{ .gpu_push_const = 1 << 20 });
        _ = try f.addRet(gpa, bb0, &.{});
        try testing.expectError(error.InvalidPushConstantOffset, emit_amdgcn.emitHsaco(gpa, &f, .{
            .workgroup_size = .{ 64, 1, 1 },
            .push_const_size = (1 << 20) + 4,
        }));
    }
    {
        var f = Func.init("bad_i1_icmp", gpu_target);
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const t = try f.addIconst(gpa, bb0, .i1, 1);
        const z = try f.addIconst(gpa, bb0, .i1, 0);
        _ = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = t, .b = z } });
        _ = try f.addRet(gpa, bb0, &.{});
        try testing.expectError(error.Unsupported, emit_amdgcn.emitHsaco(gpa, &f, .{
            .workgroup_size = .{ 64, 1, 1 },
            .push_const_size = 0,
        }));
    }
    {
        var f = Func.init("bad_volatile_load", gpu_target);
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const p = try f.appendInst(gpa, bb0, .gpu_push_const, .ptr, .{ .gpu_push_const = 0 });
        var fl = globalMemFlags(4);
        fl.is_volatile = true;
        _ = try f.appendInst(gpa, bb0, .load, .i32, .{ .load = .{ .ptr = p, .off = 0, .flags = fl } });
        _ = try f.addRet(gpa, bb0, &.{});
        try testing.expectError(error.Unsupported, emit_amdgcn.emitHsaco(gpa, &f, .{
            .workgroup_size = .{ 64, 1, 1 },
            .push_const_size = 8,
        }));
    }
    {
        var f = Func.init("bad_sext_same_width", gpu_target);
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const x = try f.addIconst(gpa, bb0, .i32, 1);
        _ = try f.appendInst(gpa, bb0, .sext, .i32, .{ .un = .{ .a = x } });
        _ = try f.addRet(gpa, bb0, &.{});
        try testing.expectError(error.Unsupported, emit_amdgcn.emitHsaco(gpa, &f, .{
            .workgroup_size = .{ 64, 1, 1 },
            .push_const_size = 0,
        }));
    }
    {
        var f = Func.init("bad_zext_ptr", gpu_target);
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const p = try f.appendInst(gpa, bb0, .gpu_push_const, .ptr, .{ .gpu_push_const = 0 });
        _ = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = p } });
        _ = try f.addRet(gpa, bb0, &.{});
        try testing.expectError(error.Unsupported, emit_amdgcn.emitHsaco(gpa, &f, .{
            .workgroup_size = .{ 64, 1, 1 },
            .push_const_size = 8,
        }));
    }
    {
        var f = Func.init("bad_bitcast_i1", gpu_target);
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const c = try f.addIconst(gpa, bb0, .i1, 1);
        _ = try f.appendInst(gpa, bb0, .bitcast, .i32, .{ .un = .{ .a = c } });
        _ = try f.addRet(gpa, bb0, &.{});
        try testing.expectError(error.Unsupported, emit_amdgcn.emitHsaco(gpa, &f, .{
            .workgroup_size = .{ 64, 1, 1 },
            .push_const_size = 0,
        }));
    }

    // 9. Reject non-hammock shared DAG (short-circuit `if (c1 || c2)`), nested early-return
    //    sharing an exit block, break inside divergent `if`, loop-exiting hammock, and
    //    `then_in && else_in` loop headers.
    {
        // Defect #3: bb_t reached from both bb0 and bb_check2 before bb_m.
        var f = Func.init("bad_shared_dag", gpu_target);
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const bb_check2 = try f.addBlock(gpa);
        const bb_t = try f.addBlock(gpa);
        const bb_c = try f.addBlock(gpa);
        const bb_m = try f.addBlock(gpa);
        const c1 = try f.appendInst(gpa, bb0, .gpu_push_const, .i32, .{ .gpu_push_const = 0 });
        const z = try f.addIconst(gpa, bb0, .i32, 0);
        const p1 = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = c1, .b = z } });
        _ = try f.addBrIf(gpa, bb0, p1, bb_t, &.{}, bb_check2, &.{});
        const c2 = try f.appendInst(gpa, bb_check2, .gpu_push_const, .i32, .{ .gpu_push_const = 4 });
        const p2 = try f.appendInst(gpa, bb_check2, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = c2, .b = z } });
        _ = try f.addBrIf(gpa, bb_check2, p2, bb_t, &.{}, bb_c, &.{});
        _ = try f.addJmp(gpa, bb_t, bb_m, &.{});
        _ = try f.addJmp(gpa, bb_c, bb_m, &.{});
        _ = try f.addRet(gpa, bb_m, &.{});
        try testing.expectError(error.Unsupported, emit_amdgcn.emitHsaco(gpa, &f, .{
            .workgroup_size = .{ 64, 1, 1 },
            .push_const_size = 8,
        }));
    }
    {
        // Defect #4: nested early-return sharing non-empty `bb_end` with outer else arm.
        var f = Func.init("bad_early_ret_shared", gpu_target);
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const bb1 = try f.addBlock(gpa);
        const bb_ret = try f.addBlock(gpa);
        const bb_x = try f.addBlock(gpa);
        const bb_end = try f.addBlock(gpa);
        const out_p = try f.appendInst(gpa, bb0, .gpu_push_const, .ptr, .{ .gpu_push_const = 0 });
        const tid = try f.appendInst(gpa, bb0, .gpu_builtin, .i32, .{ .gpu_builtin = .local_id_x });
        const z = try f.addIconst(gpa, bb0, .i32, 0);
        const one = try f.addIconst(gpa, bb0, .i32, 1);
        const c0 = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = tid, .b = z } });
        _ = try f.addBrIf(gpa, bb0, c0, bb1, &.{}, bb_end, &.{});
        const c1 = try f.appendInst(gpa, bb1, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = tid, .b = one } });
        _ = try f.addBrIf(gpa, bb1, c1, bb_ret, &.{}, bb_x, &.{});
        _ = try f.addRet(gpa, bb_ret, &.{});
        _ = try f.addJmp(gpa, bb_x, bb_end, &.{});
        _ = try f.appendInst(gpa, bb_end, .store, .void, .{ .store = .{ .ptr = out_p, .val = one, .off = 0, .flags = globalMemFlags(4) } });
        _ = try f.addRet(gpa, bb_end, &.{});
        try testing.expectError(error.Unsupported, emit_amdgcn.emitHsaco(gpa, &f, .{
            .workgroup_size = .{ 64, 1, 1 },
            .push_const_size = 8,
        }));
    }
    {
        // Defect #5: divergent `break` inside nested divergent `if` (`div_if_depth > 0`) inside a loop.
        var f = Func.init("bad_div_break", gpu_target);
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const bb_h = try f.addBlock(gpa);
        const bb_b = try f.addBlock(gpa);
        const bb_inner = try f.addBlock(gpa);
        const bb_merge = try f.addBlock(gpa);
        const bb_exit = try f.addBlock(gpa);
        const tid = try f.appendInst(gpa, bb0, .gpu_builtin, .i32, .{ .gpu_builtin = .local_id_x });
        const z = try f.addIconst(gpa, bb0, .i32, 0);
        const one = try f.addIconst(gpa, bb0, .i32, 1);
        const c4 = try f.addIconst(gpa, bb0, .i32, 4);
        const c32 = try f.addIconst(gpa, bb0, .i32, 32);
        _ = try f.addJmp(gpa, bb0, bb_h, &.{z});
        const i = try f.addBlockParam(gpa, bb_h, .i32);
        const keep = try f.appendInst(gpa, bb_h, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = i, .b = c4 } });
        _ = try f.addBrIf(gpa, bb_h, keep, bb_b, &.{}, bb_exit, &.{});
        const outer_div = try f.appendInst(gpa, bb_b, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = tid, .b = c32 } });
        _ = try f.addBrIf(gpa, bb_b, outer_div, bb_inner, &.{}, bb_merge, &.{});
        const brk = try f.appendInst(gpa, bb_inner, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = tid, .b = i } });
        _ = try f.addBrIf(gpa, bb_inner, brk, bb_exit, &.{}, bb_merge, &.{});
        const ni = try f.appendInst(gpa, bb_merge, .add, .i32, .{ .bin = .{ .a = i, .b = one } });
        _ = try f.addJmp(gpa, bb_merge, bb_h, &.{ni});
        _ = try f.addRet(gpa, bb_exit, &.{});
        try testing.expectError(error.Unsupported, emit_amdgcn.emitHsaco(gpa, &f, .{
            .workgroup_size = .{ 64, 1, 1 },
            .push_const_size = 0,
        }));
    }
    {
        // Defect #9: loop header where both `then` and `else` stay inside the loop.
        var f = Func.init("bad_loop_hdr_both_in", gpu_target);
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const bb_h = try f.addBlock(gpa);
        const bb_a = try f.addBlock(gpa);
        const bb_b = try f.addBlock(gpa);
        const bb_l = try f.addBlock(gpa);
        const bb_exit = try f.addBlock(gpa);
        const z = try f.addIconst(gpa, bb0, .i32, 0);
        const one = try f.addIconst(gpa, bb0, .i32, 1);
        const c4 = try f.addIconst(gpa, bb0, .i32, 4);
        _ = try f.addJmp(gpa, bb0, bb_h, &.{z});
        const i = try f.addBlockParam(gpa, bb_h, .i32);
        const ev = try f.appendInst(gpa, bb_h, .bit_and, .i32, .{ .bin = .{ .a = i, .b = one } });
        const cond = try f.appendInst(gpa, bb_h, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = ev, .b = z } });
        _ = try f.addBrIf(gpa, bb_h, cond, bb_a, &.{}, bb_b, &.{});
        _ = try f.addJmp(gpa, bb_a, bb_l, &.{});
        _ = try f.addJmp(gpa, bb_b, bb_l, &.{});
        const ni = try f.appendInst(gpa, bb_l, .add, .i32, .{ .bin = .{ .a = i, .b = one } });
        const keep = try f.appendInst(gpa, bb_l, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = ni, .b = c4 } });
        _ = try f.addBrIf(gpa, bb_l, keep, bb_h, &.{ni}, bb_exit, &.{});
        _ = try f.addRet(gpa, bb_exit, &.{});
        try testing.expectError(error.Unsupported, emit_amdgcn.emitHsaco(gpa, &f, .{
            .workgroup_size = .{ 64, 1, 1 },
            .push_const_size = 0,
        }));
    }
    {
        // Reject inner loop exiting directly to outer loop header from inside a divergent `if`.
        var f = Func.init("bad_div_if_inner_loop_continue", gpu_target);
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const bb_ho = try f.addBlock(gpa);
        const bb_body = try f.addBlock(gpa);
        const bb_hi = try f.addBlock(gpa);
        const bb_bi = try f.addBlock(gpa);
        const bb_else = try f.addBlock(gpa);
        const bb_exit = try f.addBlock(gpa);
        const tid = try f.appendInst(gpa, bb0, .gpu_builtin, .i32, .{ .gpu_builtin = .local_id_x });
        const z = try f.addIconst(gpa, bb0, .i32, 0);
        const one = try f.addIconst(gpa, bb0, .i32, 1);
        const c4 = try f.addIconst(gpa, bb0, .i32, 4);
        _ = try f.addJmp(gpa, bb0, bb_ho, &.{z});
        const oi = try f.addBlockParam(gpa, bb_ho, .i32);
        const okeep = try f.appendInst(gpa, bb_ho, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = oi, .b = c4 } });
        _ = try f.addBrIf(gpa, bb_ho, okeep, bb_body, &.{}, bb_exit, &.{});
        const noi = try f.appendInst(gpa, bb_body, .add, .i32, .{ .bin = .{ .a = oi, .b = one } });
        const cond = try f.appendInst(gpa, bb_body, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = tid, .b = z } });
        _ = try f.addBrIf(gpa, bb_body, cond, bb_hi, &.{z}, bb_else, &.{});
        const ij = try f.addBlockParam(gpa, bb_hi, .i32);
        const ikeep = try f.appendInst(gpa, bb_hi, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = ij, .b = c4 } });
        _ = try f.addBrIf(gpa, bb_hi, ikeep, bb_bi, &.{}, bb_ho, &.{noi});
        const nij = try f.appendInst(gpa, bb_bi, .add, .i32, .{ .bin = .{ .a = ij, .b = one } });
        _ = try f.addJmp(gpa, bb_bi, bb_hi, &.{nij});
        _ = try f.addJmp(gpa, bb_else, bb_ho, &.{noi});
        _ = try f.addRet(gpa, bb_exit, &.{});
        try testing.expectError(error.Unsupported, emit_amdgcn.emitHsaco(gpa, &f, .{
            .workgroup_size = .{ 64, 1, 1 },
            .push_const_size = 0,
        }));
    }

    // 10. Reject LDS overflow (> 65536 bytes) and address-space mismatches on `.shared`.
    {
        var f = Func.init("bad_lds_overflow", gpu_target);
        defer f.deinit(gpa);
        const slot = try f.addGpuSharedSlot(gpa, .{ .elem_ty = .f32, .len = 16385, .alignment = 4 });
        const bb0 = try f.addBlock(gpa);
        _ = try f.appendInst(gpa, bb0, .gpu_shared_ptr, .ptr, .{ .slot_off = .{ .slot = slot, .off = 0 } });
        _ = try f.addRet(gpa, bb0, &.{});
        try testing.expectError(error.Unsupported, emit_amdgcn.emitHsaco(gpa, &f, .{
            .workgroup_size = .{ 64, 1, 1 },
            .push_const_size = 0,
        }));
    }
    {
        var f = Func.init("bad_shared_as_global", gpu_target);
        defer f.deinit(gpa);
        const slot = try f.addGpuSharedSlot(gpa, .{ .elem_ty = .f32, .len = 16, .alignment = 4 });
        const bb0 = try f.addBlock(gpa);
        const sp = try f.appendInst(gpa, bb0, .gpu_shared_ptr, .ptr, .{ .slot_off = .{ .slot = slot, .off = 0 } });
        _ = try f.appendInst(gpa, bb0, .load, .f32, .{ .load = .{ .ptr = sp, .off = 0, .flags = globalMemFlags(4) } });
        _ = try f.addRet(gpa, bb0, &.{});
        try testing.expectError(error.Unsupported, emit_amdgcn.emitHsaco(gpa, &f, .{
            .workgroup_size = .{ 64, 1, 1 },
            .push_const_size = 0,
        }));
    }

    // 11. Adversarial Round 1 regressions:
    //     - Defect #1: nested loops sharing an external exit block must not OOB `cfg.block_loop`.
    //     - Defect #2: storing a `.shared` pointer value into memory must be rejected.
    //     - Defect #3: `bitcast(i64 -> ptr)` mixed with `.shared` via `select` must be rejected.
    //     - Defect #5: non-void return types must be rejected before `cloneWithSingleExit`.
    //     - Defect #6: >= 18 sequential early returns must normalize cleanly without hitting a 16-split cap.
    {
        // Defect #1: outer loop L0 ({H0, H1, B1}) and inner loop L1 ({H1, B1}) both exit to M.
        var f = Func.init("nested_shared_loop_exit", gpu_target);
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const bb_h0 = try f.addBlock(gpa);
        const bb_h1 = try f.addBlock(gpa);
        const bb_b1 = try f.addBlock(gpa);
        const bb_m = try f.addBlock(gpa);

        const c0_v = try f.appendInst(gpa, bb0, .gpu_push_const, .i32, .{ .gpu_push_const = 0 });
        const z = try f.addIconst(gpa, bb0, .i32, 0);
        const p0 = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = c0_v, .b = z } });
        _ = try f.addBrIf(gpa, bb0, p0, bb_h0, &.{}, bb_m, &.{});

        _ = try f.addJmp(gpa, bb_h0, bb_h1, &.{});

        const p1 = try f.appendInst(gpa, bb_h1, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = c0_v, .b = z } });
        _ = try f.addBrIf(gpa, bb_h1, p1, bb_b1, &.{}, bb_m, &.{});

        const p2 = try f.appendInst(gpa, bb_b1, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = c0_v, .b = z } });
        _ = try f.addBrIf(gpa, bb_b1, p2, bb_h1, &.{}, bb_h0, &.{});

        _ = try f.addRet(gpa, bb_m, &.{});

        // Must never OOB-crash; returns either valid HSACO or clean error.Unsupported.
        if (emit_amdgcn.emitHsaco(gpa, &f, .{
            .workgroup_size = .{ 64, 1, 1 },
            .push_const_size = 4,
        })) |hsaco| {
            gpa.free(hsaco);
        } else |err| {
            try testing.expectEqual(error.Unsupported, err);
        }
    }
    {
        // Defect #2: storing a `.shared` pointer value into global memory escapes address space.
        var f = Func.init("bad_store_shared_ptr", gpu_target);
        defer f.deinit(gpa);
        const slot = try f.addGpuSharedSlot(gpa, .{ .elem_ty = .f32, .len = 16, .alignment = 4 });
        const bb0 = try f.addBlock(gpa);
        const gbuf = try f.appendInst(gpa, bb0, .gpu_push_const, .ptr, .{ .gpu_push_const = 0 });
        const sp = try f.appendInst(gpa, bb0, .gpu_shared_ptr, .ptr, .{ .slot_off = .{ .slot = slot, .off = 0 } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = gbuf, .val = sp, .off = 0, .flags = globalMemFlags(8) } });
        _ = try f.addRet(gpa, bb0, &.{});
        try testing.expectError(error.Unsupported, emit_amdgcn.emitHsaco(gpa, &f, .{
            .workgroup_size = .{ 64, 1, 1 },
            .push_const_size = 8,
        }));
    }
    {
        // Defect #3: `bitcast(i64 -> ptr)` must be tracked as global so `select(cond, g2, sp)` rejects.
        var f = Func.init("bad_bitcast_mixed_prov", gpu_target);
        defer f.deinit(gpa);
        const slot = try f.addGpuSharedSlot(gpa, .{ .elem_ty = .f32, .len = 16, .alignment = 4 });
        const bb0 = try f.addBlock(gpa);
        const g = try f.appendInst(gpa, bb0, .gpu_push_const, .ptr, .{ .gpu_push_const = 0 });
        const gi = try f.appendInst(gpa, bb0, .ptr_to_int, .i64, .{ .un = .{ .a = g } });
        const g2 = try f.appendInst(gpa, bb0, .bitcast, .ptr, .{ .un = .{ .a = gi } });
        const sp = try f.appendInst(gpa, bb0, .gpu_shared_ptr, .ptr, .{ .slot_off = .{ .slot = slot, .off = 0 } });
        const tid = try f.appendInst(gpa, bb0, .gpu_builtin, .i32, .{ .gpu_builtin = .local_id_x });
        const z = try f.addIconst(gpa, bb0, .i32, 0);
        const cond = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = tid, .b = z } });
        const mux = try f.appendInst(gpa, bb0, .select, .ptr, .{ .select = .{ .cond = cond, .t = g2, .f = sp } });
        var gen_fl = ir.MemFlags.fromAlign(4);
        gen_fl.addr_space = .generic;
        _ = try f.appendInst(gpa, bb0, .load, .f32, .{ .load = .{ .ptr = mux, .off = 0, .flags = gen_fl } });
        _ = try f.addRet(gpa, bb0, &.{});
        try testing.expectError(error.Unsupported, emit_amdgcn.emitHsaco(gpa, &f, .{
            .workgroup_size = .{ 64, 1, 1 },
            .push_const_size = 8,
        }));
    }
    {
        // Defect #5: non-void return function must be rejected rather than stripping return values.
        var f = Func.init("bad_nonvoid_ret", gpu_target);
        defer f.deinit(gpa);
        try f.ret_types.append(gpa, .i32);
        const bb0 = try f.addBlock(gpa);
        const bb1 = try f.addBlock(gpa);
        const bb2 = try f.addBlock(gpa);
        const v0 = try f.addIconst(gpa, bb0, .i32, 1);
        const v1 = try f.addIconst(gpa, bb0, .i32, 2);
        const cond = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = v0, .b = v1 } });
        _ = try f.addBrIf(gpa, bb0, cond, bb1, &.{}, bb2, &.{});
        _ = try f.addRet(gpa, bb1, &.{v0});
        _ = try f.addRet(gpa, bb2, &.{v1});
        try testing.expectError(error.Unsupported, emit_amdgcn.emitHsaco(gpa, &f, .{
            .workgroup_size = .{ 64, 1, 1 },
            .push_const_size = 0,
        }));
    }
    {
        // Defect #6: 20 sequential early-return guards must normalize cleanly past the old 16-round cap.
        var f = Func.init("many_early_returns", gpu_target);
        defer f.deinit(gpa);
        var cur_bb = try f.addBlock(gpa);
        const x = try f.appendInst(gpa, cur_bb, .gpu_push_const, .i32, .{ .gpu_push_const = 0 });
        for (0..20) |i| {
            const ret_bb = try f.addBlock(gpa);
            const next_bb = try f.addBlock(gpa);
            const ci = try f.addIconst(gpa, cur_bb, .i32, i);
            const cmp = try f.appendInst(gpa, cur_bb, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = x, .b = ci } });
            _ = try f.addBrIf(gpa, cur_bb, cmp, ret_bb, &.{}, next_bb, &.{});
            _ = try f.addRet(gpa, ret_bb, &.{});
            cur_bb = next_bb;
        }
        _ = try f.addRet(gpa, cur_bb, &.{});
        var compiled = try emit_amdgcn.emitHsacoWithStats(gpa, &f, .{
            .workgroup_size = .{ 64, 1, 1 },
            .push_const_size = 4,
            .entry_name = "many_early_returns",
        });
        defer compiled.deinit(gpa);
        try testing.expect(compiled.code_bytes >= 4);
    }
}

test "amdgcn: golden gfx90c instruction encodings (cross-checked with llvm-mc)" {
    const enc = emit_amdgcn.enc;
    // SOPP
    try testing.expectEqual(@as(u32, 0xbf810000), enc.sopp(enc.Sopp.endpgm, 0));
    try testing.expectEqual(@as(u32, 0xbf8a0000), enc.sopp(enc.Sopp.barrier, 0));
    try testing.expectEqual(@as(u32, 0xbf8c0f70), enc.sopp(enc.Sopp.waitcnt, enc.waitcntImm(0, 7, 0xf)));
    try testing.expectEqual(@as(u32, 0xbf8c0f71), enc.sopp(enc.Sopp.waitcnt, enc.waitcntImm(1, 7, 0xf)));
    try testing.expectEqual(@as(u32, 0xbf8c0f72), enc.sopp(enc.Sopp.waitcnt, enc.waitcntImm(2, 7, 0xf)));
    try testing.expectEqual(@as(u32, 0xbf8c0f7f), enc.sopp(enc.Sopp.waitcnt, enc.waitcntImm(15, 7, 0xf)));
    try testing.expectEqual(@as(u32, 0xbf8c4f70), enc.sopp(enc.Sopp.waitcnt, enc.waitcntImm(16, 7, 0xf)));
    try testing.expectEqual(@as(u32, 0xbf8c4f7f), enc.sopp(enc.Sopp.waitcnt, enc.waitcntImm(31, 7, 0xf)));
    try testing.expectEqual(@as(u32, 0xbf8ccf7f), enc.sopp(enc.Sopp.waitcnt, enc.waitcntImm(63, 7, 0xf)));
    try testing.expectEqual(@as(u32, 0xbf8cc07f), enc.sopp(enc.Sopp.waitcnt, enc.waitcntImm(0x3f, 7, 0)));
    try testing.expectEqual(@as(u32, 0xbf8c0070), enc.sopp(enc.Sopp.waitcnt, enc.waitcntImm(0, 7, 0)));
    try testing.expectEqual(@as(u32, 0xbf820004), enc.sopp(enc.Sopp.branch, 4));
    try testing.expectEqual(@as(u32, 0xbf840004), enc.sopp(enc.Sopp.cbranch_scc0, 4));
    try testing.expectEqual(@as(u32, 0xbf850004), enc.sopp(enc.Sopp.cbranch_scc1, 4));
    try testing.expectEqual(@as(u32, 0xbf880004), enc.sopp(enc.Sopp.cbranch_execz, 4));
    try testing.expectEqual(@as(u32, 0xbf890004), enc.sopp(enc.Sopp.cbranch_execnz, 4));
    try testing.expectEqual(@as(u32, 0xbf800000), enc.sopp(enc.Sopp.nop, 0));

    // SOP1 / SOP2 / SOPC / SMEM
    try testing.expectEqual(@as(u32, 0xbe850004), enc.sop1(enc.Sop1.mov_b32, 5, 4));
    try testing.expectEqual(@as(u32, 0xbefe01c1), enc.sop1(enc.Sop1.mov_b64, @intCast(enc.src_exec_lo), @intCast(enc.src_neg1)));
    try testing.expectEqual(@as(u32, 0xbe86206a), enc.sop1(enc.Sop1.and_saveexec_b64, 6, @intCast(enc.src_vcc_lo)));
    try testing.expectEqual(@as(u32, 0x80050604), enc.sop2(enc.Sop2.add_u32, 5, 4, 6));
    try testing.expectEqual(@as(u32, 0x80850604), enc.sop2(enc.Sop2.sub_u32, 5, 4, 6));
    try testing.expectEqual(@as(u32, 0x82050604), enc.sop2(enc.Sop2.addc_u32, 5, 4, 6));
    try testing.expectEqual(@as(u32, 0x82850604), enc.sop2(enc.Sop2.subb_u32, 5, 4, 6));
    try testing.expectEqual(@as(u32, 0x85050604), enc.sop2(enc.Sop2.cselect_b32, 5, 4, 6));
    try testing.expectEqual(@as(u32, 0x85860a08), enc.sop2(enc.Sop2.cselect_b64, 6, 8, 10));
    try testing.expectEqual(@as(u32, 0x88860a08), enc.sop2(enc.Sop2.xor_b64, 6, 8, 10));
    try testing.expectEqual(@as(u32, 0x89860806), enc.sop2(enc.Sop2.andn2_b64, 6, 6, 8));
    try testing.expectEqual(@as(u32, 0x8e058204), enc.sop2(enc.Sop2.lshl_b32, 5, 4, enc.inlineConst(2).?));
    try testing.expectEqual(@as(u32, 0x8e860a08), enc.sop2(enc.Sop2.lshl_b64, 6, 8, 10));
    try testing.expectEqual(@as(u32, 0x8e868208), enc.sop2(enc.Sop2.lshl_b64, 6, 8, enc.inlineConst(2).?));
    try testing.expectEqual(@as(u32, 0x8f058204), enc.sop2(enc.Sop2.lshr_b32, 5, 4, enc.inlineConst(2).?));
    try testing.expectEqual(@as(u32, 0x8f860a08), enc.sop2(enc.Sop2.lshr_b64, 6, 8, 10));
    try testing.expectEqual(@as(u32, 0x90058204), enc.sop2(enc.Sop2.ashr_i32, 5, 4, enc.inlineConst(2).?));
    try testing.expectEqual(@as(u32, 0x90860a08), enc.sop2(enc.Sop2.ashr_i64, 6, 8, 10));
    try testing.expectEqual(@as(u32, 0x92050604), enc.sop2(enc.Sop2.mul_i32, 5, 4, 6));
    try testing.expectEqual(@as(u32, 0xbf060504), enc.sopc(enc.Sopc.eq_u32, 4, 5));
    try testing.expectEqual(@as(u32, 0xbf0a0504), enc.sopc(enc.Sopc.lt_u32, 4, 5));
    try testing.expectEqual([2]u32{ 0xc0020140, 0x00000004 }, enc.smemLoad(enc.Smem.load_dword, 5, 0, 4));
    try testing.expectEqual([2]u32{ 0xc0060181, 0x00000010 }, enc.smemLoad(enc.Smem.load_dwordx2, 6, 2, 16));

    // VOP1 / VOP2 / VOP2-DPP / VOP3A / VOP3B / VOPC-e64 / FLAT_GLOBAL
    try testing.expectEqual(@as(u32, 0x7e0202f2), enc.vop1(enc.Vop1.mov_b32, 1, enc.inlineConst(@bitCast(@as(f32, 1.0))).?));
    try testing.expectEqual(@as(u32, 0x7e020b00), enc.vop1(enc.Vop1.cvt_f32_i32, 1, enc.vgpr(0)));
    try testing.expectEqual(@as(u32, 0x7e020d00), enc.vop1(enc.Vop1.cvt_f32_u32, 1, enc.vgpr(0)));
    try testing.expectEqual(@as(u32, 0x7e020f00), enc.vop1(enc.Vop1.cvt_u32_f32, 1, enc.vgpr(0)));
    try testing.expectEqual(@as(u32, 0x7e021100), enc.vop1(enc.Vop1.cvt_i32_f32, 1, enc.vgpr(0)));
    try testing.expectEqual(@as(u32, 0x7e024f00), enc.vop1(enc.Vop1.sqrt_f32, 1, enc.vgpr(0)));
    try testing.expectEqual(@as(u32, 0x68020004), enc.vop2(enc.Vop2.add_u32, 1, enc.sgpr(4), 0));
    try testing.expectEqual(@as(u32, 0x24020082), enc.vop2(enc.Vop2.lshlrev_b32, 1, enc.inlineConst(2).?, 0));
    try testing.expectEqual(@as(u32, 0x02020500), enc.vop2(enc.Vop2.add_f32, 1, enc.vgpr(0), 2));
    try testing.expectEqual(@as(u32, 0x0a020004), enc.vop2(enc.Vop2.mul_f32, 1, enc.sgpr(4), 0));
    try testing.expectEqual(@as(u32, 0x2a0200ff), enc.vop2(enc.Vop2.xor_b32, 1, enc.src_literal, 0));
    try testing.expectEqual(@as(u32, 0x260200ff), enc.vop2(enc.Vop2.and_b32, 1, enc.src_literal, 0));
    try testing.expectEqual([2]u32{ 0x020202fa, 0xaf094201 }, enc.vop2Dpp(enc.Vop2.add_f32, 1, 1, 1, enc.Dpp.row_bcast_15, 0xa, 0xf, true));
    try testing.expectEqual([2]u32{ 0x020202fa, 0x8f094301 }, enc.vop2Dpp(enc.Vop2.add_f32, 1, 1, 1, enc.Dpp.row_bcast_31, 0x8, 0xf, true));
    try testing.expectEqual([2]u32{ 0xd1cb0001, 0x040e0500 }, enc.vop3a(enc.Vop3.fma_f32, 1, enc.vgpr(0), enc.vgpr(2), enc.vgpr(3)));
    try testing.expectEqual([2]u32{ 0xd2850001, 0x00020500 }, enc.vop3a(enc.Vop3.mul_lo_u32, 1, enc.vgpr(0), enc.vgpr(2), 0));
    try testing.expectEqual([2]u32{ 0xd1190601, 0x00020500 }, enc.vop3b(enc.Vop3.add_co_u32, 1, 6, enc.vgpr(0), enc.vgpr(2), 0));
    try testing.expectEqual([2]u32{ 0xd11c0603, 0x001a0b04 }, enc.vop3b(enc.Vop3.addc_co_u32, 3, 6, enc.vgpr(4), enc.vgpr(5), enc.sgpr(6)));
    try testing.expectEqual([2]u32{ 0xd1000002, 0x001a0903 }, enc.vop3a(enc.Vop3.cndmask_b32, 2, enc.vgpr(3), enc.vgpr(4), enc.sgpr(6)));
    try testing.expectEqual([2]u32{ 0xd2890004, 0x00017f01 }, enc.vop3a(enc.Vop3.readlane_b32, 4, enc.vgpr(1), enc.inlineConst(63).?, 0));
    try testing.expectEqual([2]u32{ 0xd1c90001, 0x02210100 }, enc.vop3a(enc.Vop3.bfe_i32, 1, enc.vgpr(0), enc.src_zero, enc.inlineConst(8).?));
    try testing.expectEqual([2]u32{ 0xd1c80001, 0x02210100 }, enc.vop3a(enc.Vop3.bfe_u32, 1, enc.vgpr(0), enc.src_zero, enc.inlineConst(8).?));
    try testing.expectEqual([2]u32{ 0xd28f0002, 0x00020082 }, enc.vop3a(enc.Vop3.lshlrev_b64, 2, enc.inlineConst(2).?, enc.vgpr(0), 0));
    try testing.expectEqual([2]u32{ 0xd0440006, 0x00020300 }, enc.vopcE64(enc.vopcFCmp32(.ogt), 6, enc.vgpr(0), enc.vgpr(1)));
    try testing.expectEqual([2]u32{ 0xd0cc0006, 0x00020004 }, enc.vopcE64(enc.vopcICmp32(.ugt), 6, enc.sgpr(4), enc.vgpr(0)));
    try testing.expectEqual([2]u32{ 0xd0e90006, 0x00020500 }, enc.vopcE64(enc.vopcICmp64(.ult), 6, enc.vgpr(0), enc.vgpr(2)));
    try testing.expectEqual([2]u32{ 0xdc508010, 0x027f0000 }, enc.globalLoad(enc.Global.load_dword, 2, 0, 0x7f, 16));
    try testing.expectEqual([2]u32{ 0xdc548000, 0x027f0000 }, enc.globalLoad(enc.Global.load_dwordx2, 2, 0, 0x7f, 0));
    try testing.expectEqual([2]u32{ 0xdc708010, 0x007f0200 }, enc.globalStore(enc.Global.store_dword, 0, 2, 0x7f, 16));
    try testing.expectEqual([2]u32{ 0xdc748000, 0x007f0200 }, enc.globalStore(enc.Global.store_dwordx2, 0, 2, 0x7f, 0));

    // DS (LDS) read/write, transcendental VOP1, IEEE fdiv VOP3, and VOP2-DPP max_f32 (bound_ctrl=false)
    try testing.expectEqual([2]u32{ 0xd86c0000, 0x01000002 }, enc.dsRead(enc.Ds.read_b32, 1, 2, 0));
    try testing.expectEqual([2]u32{ 0xd86c0010, 0x01000002 }, enc.dsRead(enc.Ds.read_b32, 1, 2, 16));
    try testing.expectEqual([2]u32{ 0xd86cfffc, 0x01000002 }, enc.dsRead(enc.Ds.read_b32, 1, 2, 65532));
    try testing.expectEqual([2]u32{ 0xd81a0000, 0x00000102 }, enc.dsWrite(enc.Ds.write_b32, 2, 1, 0));
    try testing.expectEqual([2]u32{ 0xd81a0010, 0x00000102 }, enc.dsWrite(enc.Ds.write_b32, 2, 1, 16));
    try testing.expectEqual([2]u32{ 0xd8740000, 0x01000002 }, enc.dsRead(enc.Ds.read_u8, 1, 2, 0));
    try testing.expectEqual([2]u32{ 0xd8780000, 0x01000002 }, enc.dsRead(enc.Ds.read_u16, 1, 2, 0));
    try testing.expectEqual([2]u32{ 0xd8ec0000, 0x02000004 }, enc.dsRead(enc.Ds.read_b64, 2, 4, 0));
    try testing.expectEqual([2]u32{ 0xd83c0000, 0x00000102 }, enc.dsWrite(enc.Ds.write_b8, 2, 1, 0));
    try testing.expectEqual([2]u32{ 0xd83e0000, 0x00000102 }, enc.dsWrite(enc.Ds.write_b16, 2, 1, 0));
    try testing.expectEqual([2]u32{ 0xd89a0000, 0x00000204 }, enc.dsWrite(enc.Ds.write_b64, 4, 2, 0));
    try testing.expectEqual(@as(u32, 0x7e024102), enc.vop1(enc.Vop1.exp_f32, 1, enc.vgpr(2)));
    try testing.expectEqual(@as(u32, 0x7e024002), enc.vop1(enc.Vop1.exp_f32, 1, enc.sgpr(2)));
    try testing.expectEqual(@as(u32, 0x7e024502), enc.vop1(enc.Vop1.rcp_f32, 1, enc.vgpr(2)));
    try testing.expectEqual(@as(u32, 0x7e024702), enc.vop1(enc.Vop1.rcp_iflag_f32, 1, enc.vgpr(2)));
    try testing.expectEqual([2]u32{ 0xd1e06a0a, 0x04060502 }, enc.vop3b(enc.Vop3.div_scale_f32, 10, @intCast(enc.src_vcc_lo), enc.vgpr(2), enc.vgpr(2), enc.vgpr(1)));
    try testing.expectEqual([2]u32{ 0xd1e2000d, 0x0436170e }, enc.vop3a(enc.Vop3.div_fmas_f32, 13, enc.vgpr(14), enc.vgpr(11), enc.vgpr(13)));
    try testing.expectEqual([2]u32{ 0xd1de0003, 0x0406050d }, enc.vop3a(enc.Vop3.div_fixup_f32, 3, enc.vgpr(13), enc.vgpr(2), enc.vgpr(1)));
    try testing.expectEqual([2]u32{ 0xd1cb000c, 0x23ca170a }, enc.vop3aNeg(enc.Vop3.fma_f32, 12, enc.vgpr(10), enc.vgpr(11), enc.inlineConst(@bitCast(@as(f32, 1.0))).?, 0b001));
    try testing.expectEqual([2]u32{ 0x160202fa, 0xff011101 }, enc.vop2Dpp(enc.Vop2.max_f32, 1, 1, 1, enc.Dpp.row_shr_1, 0xf, 0xf, false));
}

test "amdgcn: live gfx90c /dev/kfd suite (SAXPY, ReLU-scale, Q4_0 split-plane GEMV, edge cases)" {
    if (!kfdAvailable()) return error.SkipZigTest;
    const gpa = testing.allocator;

    var dev = try kfd.KfdDevice.init(gpa);
    defer dev.deinit();

    // Keep all loaded `.hsaco` modules live until test teardown so `munmap` never
    // recycles a code VA behind `gfx90c`'s SQI instruction cache while the queue is active.
    var live_mods: std.ArrayListUnmanaged(kfd.HsacoModule) = .empty;
    defer {
        for (live_mods.items) |*m| m.deinit(&dev);
        live_mods.deinit(gpa);
    }

    var gfx_buf: [16]u8 = undefined;
    const target_name = dev.topology.gfxTargetName(&gfx_buf);
    if (!std.mem.eql(u8, target_name, "gfx90c")) return error.SkipZigTest;

    // --- 1. Live `saxpy_f32` (N = 1,048,576, 100% bit-exact) ---
    {
        const n: u32 = 1_048_576;
        const buf_bytes: usize = @as(usize, n) * @sizeOf(f32);
        const a_scalar: f32 = 2.75;

        var f = try buildSaxpyIr(gpa);
        defer f.deinit(gpa);
        const t_c0 = nowNs();
        try optimizeAndVerify(gpa, &f);
        var compiled = try emit_amdgcn.emitHsacoWithStats(gpa, &f, .{
            .workgroup_size = .{ 256, 1, 1 },
            .push_const_size = @sizeOf(SaxpyArgs),
            .entry_name = "saxpy_f32",
        });
        const compile_us = @as(f64, @floatFromInt(nowNs() - t_c0)) / 1.0e3;
        defer compiled.deinit(gpa);

        const mod = try dev.loadHsaco(compiled.hsaco);
        try live_mods.append(gpa, mod);
        const kern = try live_mods.items[live_mods.items.len - 1].getKernel("saxpy_f32");

        const x_pages = try mmapHostPages(buf_bytes);
        defer munmapHostPages(x_pages);
        const y_pages = try mmapHostPages(buf_bytes);
        defer munmapHostPages(y_pages);
        const x_f32: []f32 = @as([*]f32, @ptrCast(@alignCast(x_pages.ptr)))[0..n];
        const y_f32: []f32 = @as([*]f32, @ptrCast(@alignCast(y_pages.ptr)))[0..n];
        const y_init = try gpa.alloc(f32, n);
        defer gpa.free(y_init);

        for (0..n) |i| {
            const fi: f32 = @floatFromInt(@as(i32, @intCast(i % 1024)) - 512);
            x_f32[i] = fi * 0.25 + 1.0;
            const yv: f32 = @as(f32, @floatFromInt(i % 251)) * 0.5;
            y_f32[i] = yv;
            y_init[i] = yv;
        }

        var x_gpu = try dev.registerUserPtr(x_pages);
        defer dev.freeBuffer(&x_gpu);
        var y_gpu = try dev.registerUserPtr(y_pages);
        defer dev.freeBuffer(&y_gpu);

        const args: SaxpyArgs = .{
            .x_ptr = x_gpu.va_addr,
            .y_ptr = y_gpu.va_addr,
            .a = a_scalar,
            .n = n,
        };
        try dev.dispatchSync(kern, .{ n, 1, 1 }, .{ 256, 1, 1 }, std.mem.asBytes(&args), false);

        for (0..n) |i| {
            const exp: f32 = a_scalar * x_f32[i] + y_init[i];
            try testing.expectEqual(@as(u32, @bitCast(exp)), @as(u32, @bitCast(y_f32[i])));
        }

        const iters: usize = 20;
        const t0 = nowNs();
        for (0..iters) |_| {
            try dev.dispatchSync(kern, .{ n, 1, 1 }, .{ 256, 1, 1 }, std.mem.asBytes(&args), false);
        }
        const steady_us = @as(f64, @floatFromInt(nowNs() - t0)) / (@as(f64, iters) * 1.0e3);
        const eff_gbs = (@as(f64, @floatFromInt(buf_bytes)) * 3.0 / 1.0e9) / (steady_us / 1.0e6);
        std.debug.print(
            "\n[AMDGCN LIVE] saxpy_f32 N={d}: compile={d:.1} us | code={d}B vgpr={d} sgpr={d} | latency={d:.2} us | bw={d:.2} GB/s | bit-exact=OK\n",
            .{ n, compile_us, compiled.code_bytes, compiled.vgpr_count, compiled.sgpr_count, steady_us, eff_gbs },
        );
    }

    // --- 2. Live `relu_scale_f32` (N = 262,144, fcmp + v_cndmask_b32, 100% bit-exact) ---
    {
        const n: u32 = 262_144;
        const buf_bytes: usize = @as(usize, n) * @sizeOf(f32);
        const scale: f32 = 1.5;
        const bias: f32 = -0.75;

        var f = try buildReluScaleIr(gpa);
        defer f.deinit(gpa);
        const t_c0 = nowNs();
        try optimizeAndVerify(gpa, &f);
        var compiled = try emit_amdgcn.emitHsacoWithStats(gpa, &f, .{
            .workgroup_size = .{ 256, 1, 1 },
            .push_const_size = @sizeOf(ReluScaleArgs),
            .entry_name = "relu_scale_f32",
        });
        const compile_us = @as(f64, @floatFromInt(nowNs() - t_c0)) / 1.0e3;
        defer compiled.deinit(gpa);

        const mod = try dev.loadHsaco(compiled.hsaco);
        try live_mods.append(gpa, mod);
        const kern = try live_mods.items[live_mods.items.len - 1].getKernel("relu_scale_f32");

        const x_pages = try mmapHostPages(buf_bytes);
        defer munmapHostPages(x_pages);
        const y_pages = try mmapHostPages(buf_bytes);
        defer munmapHostPages(y_pages);
        const x_f32: []f32 = @as([*]f32, @ptrCast(@alignCast(x_pages.ptr)))[0..n];
        const y_f32: []f32 = @as([*]f32, @ptrCast(@alignCast(y_pages.ptr)))[0..n];

        for (0..n) |i| {
            const iv: i32 = @as(i32, @intCast(i % 257)) - 128;
            x_f32[i] = @as(f32, @floatFromInt(iv)) * 0.125;
            y_f32[i] = -99.0;
        }
        // Inject IEEE edge cases: NaN, -Inf, +Inf, -0.0, +0.0.
        x_f32[0] = std.math.nan(f32);
        x_f32[1] = -std.math.inf(f32);
        x_f32[2] = std.math.inf(f32);
        x_f32[3] = -0.0;
        x_f32[4] = 0.0;

        var x_gpu = try dev.registerUserPtr(x_pages);
        defer dev.freeBuffer(&x_gpu);
        var y_gpu = try dev.registerUserPtr(y_pages);
        defer dev.freeBuffer(&y_gpu);

        const args: ReluScaleArgs = .{
            .x_ptr = x_gpu.va_addr,
            .y_ptr = y_gpu.va_addr,
            .scale = scale,
            .bias = bias,
            .n = n,
        };
        try dev.dispatchSync(kern, .{ n, 1, 1 }, .{ 256, 1, 1 }, std.mem.asBytes(&args), false);

        for (0..n) |i| {
            const v = x_f32[i] * scale + bias;
            const exp: f32 = if (v > 0.0) v else 0.0;
            try testing.expectEqual(@as(u32, @bitCast(exp)), @as(u32, @bitCast(y_f32[i])));
        }

        const iters: usize = 20;
        const t0 = nowNs();
        for (0..iters) |_| {
            try dev.dispatchSync(kern, .{ n, 1, 1 }, .{ 256, 1, 1 }, std.mem.asBytes(&args), false);
        }
        const steady_us = @as(f64, @floatFromInt(nowNs() - t0)) / (@as(f64, iters) * 1.0e3);
        const eff_gbs = (@as(f64, @floatFromInt(buf_bytes)) * 2.0 / 1.0e9) / (steady_us / 1.0e6);
        std.debug.print(
            "[AMDGCN LIVE] relu_scale_f32 N={d}: compile={d:.1} us | code={d}B vgpr={d} sgpr={d} | latency={d:.2} us | bw={d:.2} GB/s | bit-exact=OK\n",
            .{ n, compile_us, compiled.code_bytes, compiled.vgpr_count, compiled.sgpr_count, steady_us, eff_gbs },
        );
    }

    // --- 3. Live Gemma-4 split-plane `q4_0_gemv` (M = 256, K = 1024, max_err = 0.00e0) ---
    {
        var f = try buildQ4SplitGemvIr(gpa);
        defer f.deinit(gpa);
        const t_c0 = nowNs();
        try optimizeAndVerify(gpa, &f);
        var compiled = try emit_amdgcn.emitHsacoWithStats(gpa, &f, .{
            .workgroup_size = .{ 64, 1, 1 },
            .push_const_size = @sizeOf(Q4SplitArgs),
            .entry_name = "q4_0_gemv",
        });
        const compile_us = @as(f64, @floatFromInt(nowNs() - t_c0)) / 1.0e3;
        defer compiled.deinit(gpa);

        const mod = try dev.loadHsaco(compiled.hsaco);
        try live_mods.append(gpa, mod);
        const kern = try live_mods.items[live_mods.items.len - 1].getKernel("q4_0_gemv");

        // Run both exact multiple-of-64-word K=1024 AND divergent-loop-tail K=1056!
        const cases = [_]struct { m: u32, k: u32, bench: bool }{
            .{ .m = 256, .k = 1024, .bench = true },
            .{ .m = 16, .k = 1056, .bench = false },
        };
        for (cases) |tc| {
            const m = tc.m;
            const k = tc.k;
            const n_blocks: usize = k / 32;
            const row_words: usize = k / 8;
            const packed_bytes = try kfd.alignUp4096(@as(usize, m) * row_words * @sizeOf(u32));
            const scales_bytes = try kfd.alignUp4096(@as(usize, m) * n_blocks * @sizeOf(f32));
            const x_bytes = try kfd.alignUp4096(@as(usize, k) * @sizeOf(f32));
            const y_bytes = try kfd.alignUp4096(@as(usize, m) * @sizeOf(f32));

            const packed_pages = try mmapHostPages(packed_bytes);
            defer munmapHostPages(packed_pages);
            const scales_pages = try mmapHostPages(scales_bytes);
            defer munmapHostPages(scales_pages);
            const x_pages = try mmapHostPages(x_bytes);
            defer munmapHostPages(x_pages);
            const y_pages = try mmapHostPages(y_bytes);
            defer munmapHostPages(y_pages);

            const packed_u32: []u32 = @as([*]u32, @ptrCast(@alignCast(packed_pages.ptr)))[0 .. m * row_words];
            const scales_f32: []f32 = @as([*]f32, @ptrCast(@alignCast(scales_pages.ptr)))[0 .. m * n_blocks];
            const x_f32: []f32 = @as([*]f32, @ptrCast(@alignCast(x_pages.ptr)))[0..k];
            const y_f32: []f32 = @as([*]f32, @ptrCast(@alignCast(y_pages.ptr)))[0..m];

            var rng = std.Random.DefaultPrng.init(0xC0DEC0DE);
            const rand = rng.random();
            for (0..k) |col| {
                x_f32[col] = @as(f32, @floatFromInt(rand.intRangeAtMost(i32, -16, 16))) * 0.0625;
            }
            for (0..m * n_blocks) |bi| {
                scales_f32[bi] = @as(f32, @floatFromInt(rand.intRangeAtMost(i32, 1, 15))) * 0.03125;
            }
            for (0..m * row_words) |wi| {
                var w: u32 = 0;
                for (0..8) |j| {
                    const q: u32 = rand.intRangeAtMost(u32, 0, 15);
                    w |= q << @intCast(j * 4);
                }
                packed_u32[wi] = w;
            }
            @memset(y_f32, -999.0);

            var p_gpu = try dev.registerUserPtr(packed_pages);
            defer dev.freeBuffer(&p_gpu);
            var s_gpu = try dev.registerUserPtr(scales_pages);
            defer dev.freeBuffer(&s_gpu);
            var x_gpu = try dev.registerUserPtr(x_pages);
            defer dev.freeBuffer(&x_gpu);
            var y_gpu = try dev.registerUserPtr(y_pages);
            defer dev.freeBuffer(&y_gpu);

            const args: Q4SplitArgs = .{
                .packed_ptr = p_gpu.va_addr,
                .scales_ptr = s_gpu.va_addr,
                .x_ptr = x_gpu.va_addr,
                .y_ptr = y_gpu.va_addr,
                .m = m,
                .k = k,
            };
            try dev.dispatchSync(kern, .{ m * 64, 1, 1 }, .{ 64, 1, 1 }, std.mem.asBytes(&args), false);

            var max_err: f32 = 0.0;
            for (0..m) |row| {
                var ref_sum: f64 = 0.0;
                for (0..row_words) |wi| {
                    const w = packed_u32[row * row_words + wi];
                    const sc = scales_f32[row * n_blocks + (wi >> 2)];
                    var q_dot: f64 = 0.0;
                    var x_sum: f64 = 0.0;
                    for (0..8) |j| {
                        const q: f64 = @floatFromInt((w >> @intCast(j * 4)) & 0x0f);
                        const xv: f64 = x_f32[wi * 8 + j];
                        q_dot += q * xv;
                        x_sum += xv;
                    }
                    ref_sum += (q_dot - 8.0 * x_sum) * @as(f64, sc);
                }
                const err = @abs(y_f32[row] - @as(f32, @floatCast(ref_sum)));
                if (err > max_err) max_err = err;
                try testing.expectEqual(@as(f32, @floatCast(ref_sum)), y_f32[row]);
            }

            if (tc.bench) {
                const iters: usize = 20;
                const t0 = nowNs();
                for (0..iters) |_| {
                    try dev.dispatchSync(kern, .{ m * 64, 1, 1 }, .{ 64, 1, 1 }, std.mem.asBytes(&args), false);
                }
                const steady_us = @as(f64, @floatFromInt(nowNs() - t0)) / (@as(f64, iters) * 1.0e3);
                const bytes_touched: f64 = @floatFromInt((m * row_words + m * n_blocks + k + m) * @sizeOf(f32));
                const eff_gbs = (bytes_touched / 1.0e9) / (steady_us / 1.0e6);
                std.debug.print(
                    "[AMDGCN LIVE] q4_0_gemv M={d} K={d}: compile={d:.1} us | code={d}B vgpr={d} sgpr={d} | max_err={e:.2} | latency={d:.2} us | bw={d:.2} GB/s\n",
                    .{ m, k, compile_us, compiled.code_bytes, compiled.vgpr_count, compiled.sgpr_count, max_err, steady_us, eff_gbs },
                );
            } else {
                std.debug.print(
                    "[AMDGCN LIVE] q4_0_gemv (divergent tail) M={d} K={d}: max_err={e:.2} | bit-exact=OK\n",
                    .{ m, k, max_err },
                );
            }
        }
    }

    // --- 4. Live edge coverage (divergent if/else merge-phi, fma, fsqrt, fneg, barrier, Wave64 DPP) ---
    {
        var f = try buildEdgeCoverageIr(gpa);
        defer f.deinit(gpa);
        try optimizeAndVerify(gpa, &f);
        var compiled = try emit_amdgcn.emitHsacoWithStats(gpa, &f, .{
            .workgroup_size = .{ 64, 1, 1 },
            .push_const_size = @sizeOf(EdgeArgs),
            .entry_name = "edge_cov",
        });
        defer compiled.deinit(gpa);

        const mod = try dev.loadHsaco(compiled.hsaco);
        try live_mods.append(gpa, mod);
        const kern = try live_mods.items[live_mods.items.len - 1].getKernel("edge_cov");

        const in_pages = try mmapHostPages(4096);
        defer munmapHostPages(in_pages);
        const out_pages = try mmapHostPages(4096);
        defer munmapHostPages(out_pages);
        const in_f: []f32 = @as([*]f32, @ptrCast(@alignCast(in_pages.ptr)))[0..64];
        const out_f: []f32 = @as([*]f32, @ptrCast(@alignCast(out_pages.ptr)))[0..66];
        @memset(out_f, -777.0);
        for (0..64) |i| {
            in_f[i] = @as(f32, @floatFromInt(i % 16)) * 0.25;
        }

        var in_gpu = try dev.registerUserPtr(in_pages);
        defer dev.freeBuffer(&in_gpu);
        var out_gpu = try dev.registerUserPtr(out_pages);
        defer dev.freeBuffer(&out_gpu);

        const args: EdgeArgs = .{ .in_ptr = in_gpu.va_addr, .out_ptr = out_gpu.va_addr, .n = 64 };
        try dev.dispatchSync(kern, .{ 64, 1, 1 }, .{ 64, 1, 1 }, std.mem.asBytes(&args), false);

        var expected_sum: f64 = 0.0;
        for (0..64) |i| {
            const exp: f32 = if ((i & 1) == 0)
                @mulAdd(f32, in_f[i], 2.0, 1.0)
            else
                -@sqrt(in_f[i] + 4.0);
            try testing.expect(@abs(out_f[i + 1] - exp) <= 1e-6);
            expected_sum += exp;
        }
        try testing.expect(@abs(out_f[0] - @as(f32, @floatCast(expected_sum))) <= 1e-4);
        try testing.expectEqual(@as(f32, 64.0), out_f[65]);
        std.debug.print("[AMDGCN LIVE] edge_cov (if/else phi, fma, fsqrt, fneg, barrier, DPP, sg_size=64): OK\n", .{});
    }

    // --- 5. Live regression tests for Round 1 adversarial findings (#1, #2, #6, #7) +
    //        partial-wave DPP (local=32), K=0 zero-trip loop, i64 mul/sub/shift/neg/squaring,
    //        i8/i16 dirty-upper-bit shifts, global addr |off| > 4095, and latch-exit loop ---
    {
        // 5a. Partial-wave DPP reduction (`workgroup_size = 32` < Wave64!).
        var f = Func.init("partial_wave_sg", gpu_target);
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const bb_w = try f.addBlock(gpa);
        const bb_e = try f.addBlock(gpa);
        const tid = try f.appendInst(gpa, bb0, .gpu_builtin, .i32, .{ .gpu_builtin = .local_id_x });
        const out_base = try f.appendInst(gpa, bb0, .gpu_push_const, .ptr, .{ .gpu_push_const = 0 });
        const c0 = try f.addIconst(gpa, bb0, .i32, 0);
        const tid_f = try f.appendInst(gpa, bb0, .int_to_float_u, .f32, .{ .un = .{ .a = tid } });
        const wg_sum = try f.appendInst(gpa, bb0, .gpu_subgroup, .f32, .{ .gpu_subgroup = .{ .op = .fadd, .a = tid_f } });
        const is_0 = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = tid, .b = c0 } });
        _ = try f.addBrIf(gpa, bb0, is_0, bb_w, &.{}, bb_e, &.{});
        _ = try f.appendInst(gpa, bb_w, .store, .void, .{ .store = .{ .ptr = out_base, .val = wg_sum, .off = 0, .flags = globalMemFlags(4) } });
        _ = try f.addJmp(gpa, bb_w, bb_e, &.{});
        _ = try f.addRet(gpa, bb_e, &.{});

        try optimizeAndVerify(gpa, &f);
        var compiled = try emit_amdgcn.emitHsacoWithStats(gpa, &f, .{
            .workgroup_size = .{ 32, 1, 1 },
            .push_const_size = 8,
            .entry_name = "partial_wave_sg",
        });
        defer compiled.deinit(gpa);
        const mod = try dev.loadHsaco(compiled.hsaco);
        try live_mods.append(gpa, mod);
        const kern = try live_mods.items[live_mods.items.len - 1].getKernel("partial_wave_sg");

        const out_pages = try mmapHostPages(4096);
        defer munmapHostPages(out_pages);
        const out_f: []f32 = @as([*]f32, @ptrCast(@alignCast(out_pages.ptr)))[0..4];
        out_f[0] = -1.0;
        var out_gpu = try dev.registerUserPtr(out_pages);
        defer dev.freeBuffer(&out_gpu);
        const p_args: [1]u64 = .{out_gpu.va_addr};
        try dev.dispatchSync(kern, .{ 32, 1, 1 }, .{ 32, 1, 1 }, std.mem.asBytes(&p_args), false);
        try testing.expectEqual(@as(f32, 496.0), out_f[0]); // sum(0..31) == 31 * 32 / 2
    }

    {
        // 5b. Defect #1 (multiple `workgroup_size_x` uses across branches), Defect #2 (`i1`
        //     block-param swap cycle), Defect #6 (sub-32 `i8`/`i16` dirty-upper-bit shifts),
        //     Defect #7 (`trunc i64 -> i1`), `i64` `mul(x, x)` + `sub` + `shl`/`shr_u`/`shr_s`/`neg`,
        //     `|off| > 4095`, `fabs`/`fmin`/`fmax`/`fsub`, and latch-exit uniform loop with `exit_args`.
        var f = Func.init("round1_regs", gpu_target);
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const bb_t = try f.addBlock(gpa);
        const bb_f = try f.addBlock(gpa);
        const bb_m = try f.addBlock(gpa);
        const bb_lh = try f.addBlock(gpa);
        const bb_after = try f.addBlock(gpa);

        const out_base = try f.appendInst(gpa, bb0, .gpu_push_const, .ptr, .{ .gpu_push_const = 0 });
        const wg0 = try f.appendInst(gpa, bb0, .gpu_builtin, .i32, .{ .gpu_builtin = .workgroup_size_x });
        const gid = try f.appendInst(gpa, bb0, .gpu_builtin, .i32, .{ .gpu_builtin = .global_id_x });
        const c0_i32 = try f.addIconst(gpa, bb0, .i32, 0);
        const c1_i32 = try f.addIconst(gpa, bb0, .i32, 1);
        const c_flag = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = gid, .b = c0_i32 } });
        _ = try f.addBrIf(gpa, bb0, c_flag, bb_t, &.{}, bb_f, &.{});

        // Use `workgroup_size_x` inside both arms (tests dedicated dominating SGPR).
        const wgt = try f.appendInst(gpa, bb_t, .gpu_builtin, .i32, .{ .gpu_builtin = .workgroup_size_x });
        const sum_t = try f.appendInst(gpa, bb_t, .add, .i32, .{ .bin = .{ .a = wg0, .b = wgt } });
        _ = try f.addJmp(gpa, bb_t, bb_m, &.{sum_t});

        const wgf = try f.appendInst(gpa, bb_f, .gpu_builtin, .i32, .{ .gpu_builtin = .workgroup_size_x });
        _ = try f.addJmp(gpa, bb_f, bb_m, &.{wgf});

        const wg_merged = try f.addBlockParam(gpa, bb_m, .i32);
        // Dirty-upper-bit `i8` shifts: (200 + 100) >>_u 1 == 22, (0xff as i8) >>_s 1 == 0xff (-1 -> -1).
        const c200_i8 = try f.addIconst(gpa, bb_m, .i8, 200);
        const c100_i8 = try f.addIconst(gpa, bb_m, .i8, 100);
        const c1_i8 = try f.addIconst(gpa, bb_m, .i8, 1);
        const sum_i8 = try f.appendInst(gpa, bb_m, .add, .i8, .{ .bin = .{ .a = c200_i8, .b = c100_i8 } });
        const shru_i8 = try f.appendInst(gpa, bb_m, .shr_u, .i8, .{ .bin = .{ .a = sum_i8, .b = c1_i8 } });
        const shru_i32 = try f.appendInst(gpa, bb_m, .zext, .i32, .{ .un = .{ .a = shru_i8 } });
        const neg1_i8 = try f.addIconst(gpa, bb_m, .i8, 0xff);
        const shrs_i8 = try f.appendInst(gpa, bb_m, .shr_s, .i8, .{ .bin = .{ .a = neg1_i8, .b = c1_i8 } });
        const shrs_i32 = try f.appendInst(gpa, bb_m, .sext, .i32, .{ .un = .{ .a = shrs_i8 } });

        // `i64` arithmetic + squaring `x * x` + `trunc i64 -> i1`.
        const c_x64 = try f.addIconst(gpa, bb_m, .i64, 0x1_0000_0003);
        const sq64 = try f.appendInst(gpa, bb_m, .mul, .i64, .{ .bin = .{ .a = c_x64, .b = c_x64 } });
        const lo_odd = try f.appendInst(gpa, bb_m, .trunc, .i1, .{ .un = .{ .a = sq64 } });
        const lo_odd_u32 = try f.appendInst(gpa, bb_m, .zext, .i32, .{ .un = .{ .a = lo_odd } });

        // Latch-exit uniform loop swapping two `i1` block params (`a, b = b, a`) for 1 iteration
        // and passing `a` out via `exit_args`!
        const b_true = try f.addIconst(gpa, bb_m, .i1, 1);
        const b_false = try f.addIconst(gpa, bb_m, .i1, 0);
        _ = try f.addJmp(gpa, bb_m, bb_lh, &.{ c0_i32, b_true, b_false });

        const li = try f.addBlockParam(gpa, bb_lh, .i32);
        const pa = try f.addBlockParam(gpa, bb_lh, .i1);
        const pb = try f.addBlockParam(gpa, bb_lh, .i1);
        const nli = try f.appendInst(gpa, bb_lh, .add, .i32, .{ .bin = .{ .a = li, .b = c1_i32 } });
        const c2_i32 = try f.addIconst(gpa, bb_lh, .i32, 2);
        const keep2 = try f.appendInst(gpa, bb_lh, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = nli, .b = c2_i32 } });
        _ = try f.addBrIf(gpa, bb_lh, keep2, bb_lh, &.{ nli, pb, pa }, bb_after, &.{pb});

        const exit_b = try f.addBlockParam(gpa, bb_after, .i1);
        const exit_b_u32 = try f.appendInst(gpa, bb_after, .zext, .i32, .{ .un = .{ .a = exit_b } });

        // Store results only from lane 0, including an offset > 4095 (tests `prepareGlobalAddr` fallback).
        const bb_w0 = try f.addBlock(gpa);
        const bb_done = try f.addBlock(gpa);
        _ = try f.addBrIf(gpa, bb_after, c_flag, bb_w0, &.{}, bb_done, &.{});
        const fl4 = globalMemFlags(4);
        const fl8 = globalMemFlags(8);
        _ = try f.appendInst(gpa, bb_w0, .store, .void, .{ .store = .{ .ptr = out_base, .val = wg_merged, .off = 0, .flags = fl4 } });
        _ = try f.appendInst(gpa, bb_w0, .store, .void, .{ .store = .{ .ptr = out_base, .val = shru_i32, .off = 4, .flags = fl4 } });
        _ = try f.appendInst(gpa, bb_w0, .store, .void, .{ .store = .{ .ptr = out_base, .val = shrs_i32, .off = 8, .flags = fl4 } });
        _ = try f.appendInst(gpa, bb_w0, .store, .void, .{ .store = .{ .ptr = out_base, .val = lo_odd_u32, .off = 12, .flags = fl4 } });
        _ = try f.appendInst(gpa, bb_w0, .store, .void, .{ .store = .{ .ptr = out_base, .val = exit_b_u32, .off = 16, .flags = fl4 } });
        _ = try f.appendInst(gpa, bb_w0, .store, .void, .{ .store = .{ .ptr = out_base, .val = sq64, .off = 4104, .flags = fl8 } });
        _ = try f.addJmp(gpa, bb_w0, bb_done, &.{});
        _ = try f.addRet(gpa, bb_done, &.{});

        // Emit directly without GVN folding constants so every instruction path runs live on `gfx90c`.
        try verify_mod.verify(gpa, &f);
        var compiled = try emit_amdgcn.emitHsacoWithStats(gpa, &f, .{
            .workgroup_size = .{ 64, 1, 1 },
            .push_const_size = 8,
            .entry_name = "round1_regs",
        });
        defer compiled.deinit(gpa);
        const mod = try dev.loadHsaco(compiled.hsaco);
        try live_mods.append(gpa, mod);
        const kern = try live_mods.items[live_mods.items.len - 1].getKernel("round1_regs");

        const out_pages = try mmapHostPages(8192);
        defer munmapHostPages(out_pages);
        @memset(out_pages, 0xaa);
        var out_gpu = try dev.registerUserPtr(out_pages);
        defer dev.freeBuffer(&out_gpu);
        const r_args: [1]u64 = .{out_gpu.va_addr};
        try dev.dispatchSync(kern, .{ 64, 1, 1 }, .{ 64, 1, 1 }, std.mem.asBytes(&r_args), false);

        const out_u32: []u32 = @as([*]u32, @ptrCast(@alignCast(out_pages.ptr)))[0..1030];
        try testing.expectEqual(@as(u32, 128), out_u32[0]); // 64 + 64
        try testing.expectEqual(@as(u32, 22), out_u32[1]); // ((200+100) & 0xff) >> 1
        try testing.expectEqual(@as(u32, 0xffff_ffff), out_u32[2]); // sext(-1 >>_s 1)
        try testing.expectEqual(@as(u32, 1), out_u32[3]); // trunc_i1(0x1_0000_0003^2)
        try testing.expectEqual(@as(u32, 1), out_u32[4]); // after 1 swap (1,0)->(0,1), exit_b = pb = 1
        const sq_got = std.mem.readInt(u64, out_pages[4104..4112], .little);
        const sq_exp: u64 = @as(u64, 0x1_0000_0003) *% 0x1_0000_0003;
        try testing.expectEqual(sq_exp, sq_got);
        std.debug.print("[AMDGCN LIVE] round1_regs (partial-wave DPP, wg_size_x, i1 swap, i8 shift, i64 mul/trunc, off>4095): OK\n", .{});
    }

    // --- 6. Live regression tests for Round 1 Neon High CRITICAL defects (#2a, #2b, #3, #4, #5, #6) ---

    // 6a. Defect #2a: Nested loop whose inner loop exits directly to the outer loop header.
    {
        var f = Func.init("nested_inner_to_outer_hdr", gpu_target);
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const bb_outer = try f.addBlock(gpa);
        const bb_inner = try f.addBlock(gpa);
        const bb_inner_body = try f.addBlock(gpa);
        const bb_done = try f.addBlock(gpa);
        const bb_w = try f.addBlock(gpa);
        const bb_exit = try f.addBlock(gpa);

        const out_base = try f.appendInst(gpa, bb0, .gpu_push_const, .ptr, .{ .gpu_push_const = 0 });
        const tid = try f.appendInst(gpa, bb0, .gpu_builtin, .i32, .{ .gpu_builtin = .local_id_x });
        const c0 = try f.addIconst(gpa, bb0, .i32, 0);
        const c1 = try f.addIconst(gpa, bb0, .i32, 1);
        const c3 = try f.addIconst(gpa, bb0, .i32, 3);
        const c4 = try f.addIconst(gpa, bb0, .i32, 4);
        _ = try f.addJmp(gpa, bb0, bb_outer, &.{ c0, c0 });

        const oi = try f.addBlockParam(gpa, bb_outer, .i32);
        const oacc = try f.addBlockParam(gpa, bb_outer, .i32);
        const noi = try f.appendInst(gpa, bb_outer, .add, .i32, .{ .bin = .{ .a = oi, .b = c1 } });
        const okeep = try f.appendInst(gpa, bb_outer, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = oi, .b = c4 } });
        _ = try f.addBrIf(gpa, bb_outer, okeep, bb_inner, &.{ c0, oacc }, bb_done, &.{});

        const ij = try f.addBlockParam(gpa, bb_inner, .i32);
        const iacc = try f.addBlockParam(gpa, bb_inner, .i32);
        const ikeep = try f.appendInst(gpa, bb_inner, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = ij, .b = c3 } });
        // Inner loop exits directly to `bb_outer` (enclosing loop header)!
        _ = try f.addBrIf(gpa, bb_inner, ikeep, bb_inner_body, &.{}, bb_outer, &.{ noi, iacc });

        const nij = try f.appendInst(gpa, bb_inner_body, .add, .i32, .{ .bin = .{ .a = ij, .b = c1 } });
        const niacc = try f.appendInst(gpa, bb_inner_body, .add, .i32, .{ .bin = .{ .a = iacc, .b = c1 } });
        _ = try f.addJmp(gpa, bb_inner_body, bb_inner, &.{ nij, niacc });

        const is0 = try f.appendInst(gpa, bb_done, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = tid, .b = c0 } });
        _ = try f.addBrIf(gpa, bb_done, is0, bb_w, &.{}, bb_exit, &.{});
        _ = try f.appendInst(gpa, bb_w, .store, .void, .{ .store = .{ .ptr = out_base, .val = oacc, .off = 0, .flags = globalMemFlags(4) } });
        _ = try f.addJmp(gpa, bb_w, bb_exit, &.{});
        _ = try f.addRet(gpa, bb_exit, &.{});

        try verify_mod.verify(gpa, &f);
        var compiled = try emit_amdgcn.emitHsacoWithStats(gpa, &f, .{
            .workgroup_size = .{ 64, 1, 1 },
            .push_const_size = 8,
            .entry_name = "nested_inner_to_outer_hdr",
        });
        defer compiled.deinit(gpa);
        const mod = try dev.loadHsaco(compiled.hsaco);
        try live_mods.append(gpa, mod);
        const kern = try live_mods.items[live_mods.items.len - 1].getKernel("nested_inner_to_outer_hdr");

        const out_pages = try mmapHostPages(4096);
        defer munmapHostPages(out_pages);
        const out_u32: []u32 = @as([*]u32, @ptrCast(@alignCast(out_pages.ptr)))[0..4];
        out_u32[0] = 0xdeadbeef;
        var out_gpu = try dev.registerUserPtr(out_pages);
        defer dev.freeBuffer(&out_gpu);
        const p_args: [1]u64 = .{out_gpu.va_addr};
        try dev.dispatchSync(kern, .{ 64, 1, 1 }, .{ 64, 1, 1 }, std.mem.asBytes(&p_args), false);
        try testing.expectEqual(@as(u32, 12), out_u32[0]); // 4 outer * 3 inner
        std.debug.print("[AMDGCN LIVE] nested_inner_to_outer_hdr (Defect #2a): OK\n", .{});
    }

    // 6b. Defect #2b: `br_if` inside a loop whose `merge_bb == active_loop.header` (`if (c) continue; else ...`).
    {
        var f = Func.init("loop_br_if_merge_hdr", gpu_target);
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const bb_h = try f.addBlock(gpa);
        const bb_body = try f.addBlock(gpa);
        const bb_odd = try f.addBlock(gpa);
        const bb_done = try f.addBlock(gpa);
        const bb_w = try f.addBlock(gpa);
        const bb_exit = try f.addBlock(gpa);

        const out_base = try f.appendInst(gpa, bb0, .gpu_push_const, .ptr, .{ .gpu_push_const = 0 });
        const tid = try f.appendInst(gpa, bb0, .gpu_builtin, .i32, .{ .gpu_builtin = .local_id_x });
        const c0 = try f.addIconst(gpa, bb0, .i32, 0);
        const c1 = try f.addIconst(gpa, bb0, .i32, 1);
        const c6 = try f.addIconst(gpa, bb0, .i32, 6);
        _ = try f.addJmp(gpa, bb0, bb_h, &.{ c0, c0 });

        const i = try f.addBlockParam(gpa, bb_h, .i32);
        const acc = try f.addBlockParam(gpa, bb_h, .i32);
        const keep = try f.appendInst(gpa, bb_h, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = i, .b = c6 } });
        _ = try f.addBrIf(gpa, bb_h, keep, bb_body, &.{}, bb_done, &.{});

        const ni = try f.appendInst(gpa, bb_body, .add, .i32, .{ .bin = .{ .a = i, .b = c1 } });
        const lsb = try f.appendInst(gpa, bb_body, .bit_and, .i32, .{ .bin = .{ .a = i, .b = c1 } });
        const is_even = try f.appendInst(gpa, bb_body, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = lsb, .b = c0 } });
        // `ipdom[bb_body] == bb_h` (merge directly at enclosing loop header!).
        _ = try f.addBrIf(gpa, bb_body, is_even, bb_h, &.{ ni, acc }, bb_odd, &.{});

        const acc2 = try f.appendInst(gpa, bb_odd, .add, .i32, .{ .bin = .{ .a = acc, .b = i } });
        _ = try f.addJmp(gpa, bb_odd, bb_h, &.{ ni, acc2 });

        const is0 = try f.appendInst(gpa, bb_done, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = tid, .b = c0 } });
        _ = try f.addBrIf(gpa, bb_done, is0, bb_w, &.{}, bb_exit, &.{});
        _ = try f.appendInst(gpa, bb_w, .store, .void, .{ .store = .{ .ptr = out_base, .val = acc, .off = 0, .flags = globalMemFlags(4) } });
        _ = try f.addJmp(gpa, bb_w, bb_exit, &.{});
        _ = try f.addRet(gpa, bb_exit, &.{});

        try verify_mod.verify(gpa, &f);
        var compiled = try emit_amdgcn.emitHsacoWithStats(gpa, &f, .{
            .workgroup_size = .{ 64, 1, 1 },
            .push_const_size = 8,
            .entry_name = "loop_br_if_merge_hdr",
        });
        defer compiled.deinit(gpa);
        const mod = try dev.loadHsaco(compiled.hsaco);
        try live_mods.append(gpa, mod);
        const kern = try live_mods.items[live_mods.items.len - 1].getKernel("loop_br_if_merge_hdr");

        const out_pages = try mmapHostPages(4096);
        defer munmapHostPages(out_pages);
        const out_u32: []u32 = @as([*]u32, @ptrCast(@alignCast(out_pages.ptr)))[0..4];
        out_u32[0] = 0xdeadbeef;
        var out_gpu = try dev.registerUserPtr(out_pages);
        defer dev.freeBuffer(&out_gpu);
        const p_args: [1]u64 = .{out_gpu.va_addr};
        try dev.dispatchSync(kern, .{ 64, 1, 1 }, .{ 64, 1, 1 }, std.mem.asBytes(&p_args), false);
        try testing.expectEqual(@as(u32, 9), out_u32[0]); // 1 + 3 + 5
        std.debug.print("[AMDGCN LIVE] loop_br_if_merge_hdr (Defect #2b): OK\n", .{});
    }

    // 6c. Defect #3: Divergent loop exiting with swapped `i1` (`mask64`) exit args (true SGPR/`mask64`
    //     parallel-copy cycle across `emitLoopExitBranch` must not corrupt `exec`!).
    {
        var f = Func.init("div_loop_exit_i1_swap", gpu_target);
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const bb_outer = try f.addBlock(gpa);
        const bb_inner = try f.addBlock(gpa);
        const bb_inner_body = try f.addBlock(gpa);
        const bb_done = try f.addBlock(gpa);

        const out_base = try f.appendInst(gpa, bb0, .gpu_push_const, .ptr, .{ .gpu_push_const = 0 });
        const tid = try f.appendInst(gpa, bb0, .gpu_builtin, .i32, .{ .gpu_builtin = .local_id_x });
        const c0 = try f.addIconst(gpa, bb0, .i32, 0);
        const c1 = try f.addIconst(gpa, bb0, .i32, 1);
        const c2 = try f.addIconst(gpa, bb0, .i32, 2);
        const c3 = try f.addIconst(gpa, bb0, .i32, 3);
        const c4_64 = try f.addIconst(gpa, bb0, .i64, 4);
        const b0 = try f.appendInst(gpa, bb0, .bit_and, .i32, .{ .bin = .{ .a = tid, .b = c1 } });
        const init_p0 = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = b0, .b = c0 } });
        const b1 = try f.appendInst(gpa, bb0, .bit_and, .i32, .{ .bin = .{ .a = tid, .b = c2 } });
        const init_p1 = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = b1, .b = c0 } });
        const tid_m3 = try f.appendInst(gpa, bb0, .bit_and, .i32, .{ .bin = .{ .a = tid, .b = c3 } });
        const inner_lim = try f.appendInst(gpa, bb0, .add, .i32, .{ .bin = .{ .a = tid_m3, .b = c1 } });
        _ = try f.addJmp(gpa, bb0, bb_outer, &.{ c0, c0, init_p0, init_p1 });

        const oi = try f.addBlockParam(gpa, bb_outer, .i32);
        const oacc = try f.addBlockParam(gpa, bb_outer, .i32);
        const p0 = try f.addBlockParam(gpa, bb_outer, .i1);
        const p1 = try f.addBlockParam(gpa, bb_outer, .i1);
        const noi = try f.appendInst(gpa, bb_outer, .add, .i32, .{ .bin = .{ .a = oi, .b = c1 } });
        const okeep = try f.appendInst(gpa, bb_outer, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = oi, .b = c3 } });
        _ = try f.addBrIf(gpa, bb_outer, okeep, bb_inner, &.{ c0, oacc }, bb_done, &.{});

        const k = try f.addBlockParam(gpa, bb_inner, .i32);
        const iacc = try f.addBlockParam(gpa, bb_inner, .i32);
        const ikeep = try f.appendInst(gpa, bb_inner, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = k, .b = inner_lim } });
        // Divergent inner loop exits directly to `bb_outer` swapping `(p0, p1) -> (p1, p0)`!
        _ = try f.addBrIf(gpa, bb_inner, ikeep, bb_inner_body, &.{}, bb_outer, &.{ noi, iacc, p1, p0 });

        const nk = try f.appendInst(gpa, bb_inner_body, .add, .i32, .{ .bin = .{ .a = k, .b = c1 } });
        const niacc = try f.appendInst(gpa, bb_inner_body, .add, .i32, .{ .bin = .{ .a = iacc, .b = c1 } });
        _ = try f.addJmp(gpa, bb_inner_body, bb_inner, &.{ nk, niacc });

        const p0_u = try f.appendInst(gpa, bb_done, .zext, .i32, .{ .un = .{ .a = p0 } });
        const p1_u = try f.appendInst(gpa, bb_done, .zext, .i32, .{ .un = .{ .a = p1 } });
        const p1_s = try f.appendInst(gpa, bb_done, .shl, .i32, .{ .bin = .{ .a = p1_u, .b = c1 } });
        const acc_s = try f.appendInst(gpa, bb_done, .shl, .i32, .{ .bin = .{ .a = oacc, .b = c2 } });
        const flags = try f.appendInst(gpa, bb_done, .bit_or, .i32, .{ .bin = .{ .a = p0_u, .b = p1_s } });
        const packed_v = try f.appendInst(gpa, bb_done, .bit_or, .i32, .{ .bin = .{ .a = acc_s, .b = flags } });
        const tid64 = try f.appendInst(gpa, bb_done, .zext, .i64, .{ .un = .{ .a = tid } });
        const off = try f.appendInst(gpa, bb_done, .mul, .i64, .{ .bin = .{ .a = tid64, .b = c4_64 } });
        const ptr = try f.appendInst(gpa, bb_done, .ptr_add, .ptr, .{ .bin = .{ .a = out_base, .b = off } });
        _ = try f.appendInst(gpa, bb_done, .store, .void, .{ .store = .{ .ptr = ptr, .val = packed_v, .off = 0, .flags = globalMemFlags(4) } });
        _ = try f.addRet(gpa, bb_done, &.{});

        try verify_mod.verify(gpa, &f);
        var compiled = try emit_amdgcn.emitHsacoWithStats(gpa, &f, .{
            .workgroup_size = .{ 64, 1, 1 },
            .push_const_size = 8,
            .entry_name = "div_loop_exit_i1_swap",
        });
        defer compiled.deinit(gpa);
        const mod = try dev.loadHsaco(compiled.hsaco);
        try live_mods.append(gpa, mod);
        const kern = try live_mods.items[live_mods.items.len - 1].getKernel("div_loop_exit_i1_swap");

        const out_pages = try mmapHostPages(4096);
        defer munmapHostPages(out_pages);
        const out_u32: []u32 = @as([*]u32, @ptrCast(@alignCast(out_pages.ptr)))[0..64];
        @memset(out_u32, 0xdeadbeef);
        var out_gpu = try dev.registerUserPtr(out_pages);
        defer dev.freeBuffer(&out_gpu);
        const p_args: [1]u64 = .{out_gpu.va_addr};
        try dev.dispatchSync(kern, .{ 64, 1, 1 }, .{ 64, 1, 1 }, std.mem.asBytes(&p_args), false);

        for (0..64) |lane| {
            const exp_acc: u32 = 3 * (@as(u32, @intCast(lane & 3)) + 1);
            // 3 swaps => p0 == init_p1, p1 == init_p0
            const exp_p0: u32 = @intFromBool((lane & 2) == 0);
            const exp_p1: u32 = @intFromBool((lane & 1) == 0);
            const exp: u32 = (exp_acc << 2) | (exp_p1 << 1) | exp_p0;
            try testing.expectEqual(exp, out_u32[lane]);
        }
        std.debug.print("[AMDGCN LIVE] div_loop_exit_i1_swap (Defect #3): OK\n", .{});
    }

    // 6d. Defect #4: Latch-exit divergent loop with an `i1` exit block param AND multiple `i1`
    //     temporaries in the header.
    {
        var f = Func.init("div_latch_exit_i1_param", gpu_target);
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const bb_h = try f.addBlock(gpa);
        const bb_latch = try f.addBlock(gpa);
        const bb_exit = try f.addBlock(gpa);

        const out_base = try f.appendInst(gpa, bb0, .gpu_push_const, .ptr, .{ .gpu_push_const = 0 });
        const tid = try f.appendInst(gpa, bb0, .gpu_builtin, .i32, .{ .gpu_builtin = .local_id_x });
        const c0 = try f.addIconst(gpa, bb0, .i32, 0);
        const c1 = try f.addIconst(gpa, bb0, .i32, 1);
        const c7 = try f.addIconst(gpa, bb0, .i32, 7);
        const c99 = try f.addIconst(gpa, bb0, .i32, 99);
        const c100 = try f.addIconst(gpa, bb0, .i32, 100);
        const c101 = try f.addIconst(gpa, bb0, .i32, 101);
        const c102 = try f.addIconst(gpa, bb0, .i32, 102);
        const c4_64 = try f.addIconst(gpa, bb0, .i64, 4);
        const tid_m7 = try f.appendInst(gpa, bb0, .bit_and, .i32, .{ .bin = .{ .a = tid, .b = c7 } });
        const lim = try f.appendInst(gpa, bb0, .add, .i32, .{ .bin = .{ .a = tid_m7, .b = c1 } });
        _ = try f.addJmp(gpa, bb0, bb_h, &.{c0});

        // Header with multiple short-lived `i1` temporaries (dead before `bb_latch`).
        const i = try f.addBlockParam(gpa, bb_h, .i32);
        const t0 = try f.appendInst(gpa, bb_h, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = i, .b = c99 } });
        const t1 = try f.appendInst(gpa, bb_h, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = i, .b = c100 } });
        const t2 = try f.appendInst(gpa, bb_h, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = i, .b = c101 } });
        const t3 = try f.appendInst(gpa, bb_h, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = i, .b = c102 } });
        const m01 = try f.appendInst(gpa, bb_h, .bit_or, .i1, .{ .bin = .{ .a = t0, .b = t1 } });
        const m23 = try f.appendInst(gpa, bb_h, .bit_or, .i1, .{ .bin = .{ .a = t2, .b = t3 } });
        const mix = try f.appendInst(gpa, bb_h, .bit_xor, .i1, .{ .bin = .{ .a = m01, .b = m23 } });
        const mix_u = try f.appendInst(gpa, bb_h, .zext, .i32, .{ .un = .{ .a = mix } });
        const di = try f.appendInst(gpa, bb_h, .add, .i32, .{ .bin = .{ .a = i, .b = mix_u } });
        _ = try f.addJmp(gpa, bb_h, bb_latch, &.{di});

        const d = try f.addBlockParam(gpa, bb_latch, .i32);
        const ni = try f.appendInst(gpa, bb_latch, .add, .i32, .{ .bin = .{ .a = d, .b = c1 } });
        const exited_iter0 = try f.appendInst(gpa, bb_latch, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = d, .b = c0 } });
        const keep = try f.appendInst(gpa, bb_latch, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = ni, .b = lim } });
        _ = try f.addBrIf(gpa, bb_latch, keep, bb_h, &.{ni}, bb_exit, &.{exited_iter0});

        const out_flag = try f.addBlockParam(gpa, bb_exit, .i1);
        const out_val = try f.appendInst(gpa, bb_exit, .zext, .i32, .{ .un = .{ .a = out_flag } });
        const tid64 = try f.appendInst(gpa, bb_exit, .zext, .i64, .{ .un = .{ .a = tid } });
        const off = try f.appendInst(gpa, bb_exit, .mul, .i64, .{ .bin = .{ .a = tid64, .b = c4_64 } });
        const ptr = try f.appendInst(gpa, bb_exit, .ptr_add, .ptr, .{ .bin = .{ .a = out_base, .b = off } });
        _ = try f.appendInst(gpa, bb_exit, .store, .void, .{ .store = .{ .ptr = ptr, .val = out_val, .off = 0, .flags = globalMemFlags(4) } });
        _ = try f.addRet(gpa, bb_exit, &.{});

        try verify_mod.verify(gpa, &f);
        var compiled = try emit_amdgcn.emitHsacoWithStats(gpa, &f, .{
            .workgroup_size = .{ 64, 1, 1 },
            .push_const_size = 8,
            .entry_name = "div_latch_exit_i1_param",
        });
        defer compiled.deinit(gpa);
        const mod = try dev.loadHsaco(compiled.hsaco);
        try live_mods.append(gpa, mod);
        const kern = try live_mods.items[live_mods.items.len - 1].getKernel("div_latch_exit_i1_param");

        const out_pages = try mmapHostPages(4096);
        defer munmapHostPages(out_pages);
        const out_u32: []u32 = @as([*]u32, @ptrCast(@alignCast(out_pages.ptr)))[0..64];
        @memset(out_u32, 0xdeadbeef);
        var out_gpu = try dev.registerUserPtr(out_pages);
        defer dev.freeBuffer(&out_gpu);
        const p_args: [1]u64 = .{out_gpu.va_addr};
        try dev.dispatchSync(kern, .{ 64, 1, 1 }, .{ 64, 1, 1 }, std.mem.asBytes(&p_args), false);

        for (0..64) |lane| {
            const exp: u32 = @intFromBool((lane & 7) == 0);
            try testing.expectEqual(exp, out_u32[lane]);
        }
        std.debug.print("[AMDGCN LIVE] div_latch_exit_i1_param (Defect #4): OK\n", .{});
    }

    // 6e. Defect #5: Non-param `i1` (`mask64`) values defined inside a divergent loop and used
    //     after the loop must preserve bits of already-exited lanes across all `mask64` producers.
    {
        var f = Func.init("div_loop_nonparam_i1_escape", gpu_target);
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const bb_h = try f.addBlock(gpa);
        const bb_body = try f.addBlock(gpa);
        const bb_exit = try f.addBlock(gpa);

        const out_base = try f.appendInst(gpa, bb0, .gpu_push_const, .ptr, .{ .gpu_push_const = 0 });
        const tid = try f.appendInst(gpa, bb0, .gpu_builtin, .i32, .{ .gpu_builtin = .local_id_x });
        const c0 = try f.addIconst(gpa, bb0, .i32, 0);
        const c1 = try f.addIconst(gpa, bb0, .i32, 1);
        const c2 = try f.addIconst(gpa, bb0, .i32, 2);
        const c3 = try f.addIconst(gpa, bb0, .i32, 3);
        const c4 = try f.addIconst(gpa, bb0, .i32, 4);
        const c5 = try f.addIconst(gpa, bb0, .i32, 5);
        const c6 = try f.addIconst(gpa, bb0, .i32, 6);
        const c2_f = try f.addFconst(gpa, bb0, .f32, @as(u32, @bitCast(@as(f32, 2.0))));
        const c4_64 = try f.addIconst(gpa, bb0, .i64, 4);
        _ = try f.addJmp(gpa, bb0, bb_h, &.{c0});

        const i = try f.addBlockParam(gpa, bb_h, .i32);
        const flag_icmp = try f.appendInst(gpa, bb_h, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = i, .b = c1 } });
        const flag_not = try f.appendInst(gpa, bb_h, .bit_not, .i1, .{ .un = .{ .a = flag_icmp } });
        const flag_trunc = try f.appendInst(gpa, bb_h, .trunc, .i1, .{ .un = .{ .a = i } });
        const i_f = try f.appendInst(gpa, bb_h, .int_to_float_u, .f32, .{ .un = .{ .a = i } });
        const flag_fcmp = try f.appendInst(gpa, bb_h, .fcmp, .i1, .{ .fcmp = .{ .cond = .oeq, .a = i_f, .b = c2_f } });
        const flag_or = try f.appendInst(gpa, bb_h, .bit_or, .i1, .{ .bin = .{ .a = flag_icmp, .b = flag_fcmp } });
        const flag_sel = try f.appendInst(gpa, bb_h, .select, .i1, .{ .select = .{ .cond = flag_icmp, .t = flag_trunc, .f = flag_fcmp } });
        const flag_const = try f.addIconst(gpa, bb_h, .i1, 1);
        const keep = try f.appendInst(gpa, bb_h, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = i, .b = tid } });
        _ = try f.addBrIf(gpa, bb_h, keep, bb_body, &.{}, bb_exit, &.{});

        const ni = try f.appendInst(gpa, bb_body, .add, .i32, .{ .bin = .{ .a = i, .b = c1 } });
        _ = try f.addJmp(gpa, bb_body, bb_h, &.{ni});

        const b0 = try f.appendInst(gpa, bb_exit, .zext, .i32, .{ .un = .{ .a = flag_icmp } });
        const b1 = try f.appendInst(gpa, bb_exit, .shl, .i32, .{ .bin = .{ .a = try f.appendInst(gpa, bb_exit, .zext, .i32, .{ .un = .{ .a = flag_not } }), .b = c1 } });
        const b2 = try f.appendInst(gpa, bb_exit, .shl, .i32, .{ .bin = .{ .a = try f.appendInst(gpa, bb_exit, .zext, .i32, .{ .un = .{ .a = flag_trunc } }), .b = c2 } });
        const b3 = try f.appendInst(gpa, bb_exit, .shl, .i32, .{ .bin = .{ .a = try f.appendInst(gpa, bb_exit, .zext, .i32, .{ .un = .{ .a = flag_fcmp } }), .b = c3 } });
        const b4 = try f.appendInst(gpa, bb_exit, .shl, .i32, .{ .bin = .{ .a = try f.appendInst(gpa, bb_exit, .zext, .i32, .{ .un = .{ .a = flag_or } }), .b = c4 } });
        const b5 = try f.appendInst(gpa, bb_exit, .shl, .i32, .{ .bin = .{ .a = try f.appendInst(gpa, bb_exit, .zext, .i32, .{ .un = .{ .a = flag_sel } }), .b = c5 } });
        const b6 = try f.appendInst(gpa, bb_exit, .shl, .i32, .{ .bin = .{ .a = try f.appendInst(gpa, bb_exit, .zext, .i32, .{ .un = .{ .a = flag_const } }), .b = c6 } });
        var acc_bits = try f.appendInst(gpa, bb_exit, .bit_or, .i32, .{ .bin = .{ .a = b0, .b = b1 } });
        acc_bits = try f.appendInst(gpa, bb_exit, .bit_or, .i32, .{ .bin = .{ .a = acc_bits, .b = b2 } });
        acc_bits = try f.appendInst(gpa, bb_exit, .bit_or, .i32, .{ .bin = .{ .a = acc_bits, .b = b3 } });
        acc_bits = try f.appendInst(gpa, bb_exit, .bit_or, .i32, .{ .bin = .{ .a = acc_bits, .b = b4 } });
        acc_bits = try f.appendInst(gpa, bb_exit, .bit_or, .i32, .{ .bin = .{ .a = acc_bits, .b = b5 } });
        acc_bits = try f.appendInst(gpa, bb_exit, .bit_or, .i32, .{ .bin = .{ .a = acc_bits, .b = b6 } });
        const tid64 = try f.appendInst(gpa, bb_exit, .zext, .i64, .{ .un = .{ .a = tid } });
        const off = try f.appendInst(gpa, bb_exit, .mul, .i64, .{ .bin = .{ .a = tid64, .b = c4_64 } });
        const ptr = try f.appendInst(gpa, bb_exit, .ptr_add, .ptr, .{ .bin = .{ .a = out_base, .b = off } });
        _ = try f.appendInst(gpa, bb_exit, .store, .void, .{ .store = .{ .ptr = ptr, .val = acc_bits, .off = 0, .flags = globalMemFlags(4) } });
        _ = try f.addRet(gpa, bb_exit, &.{});

        try verify_mod.verify(gpa, &f);
        var compiled = try emit_amdgcn.emitHsacoWithStats(gpa, &f, .{
            .workgroup_size = .{ 64, 1, 1 },
            .push_const_size = 8,
            .entry_name = "div_loop_nonparam_i1_escape",
        });
        defer compiled.deinit(gpa);
        const mod = try dev.loadHsaco(compiled.hsaco);
        try live_mods.append(gpa, mod);
        const kern = try live_mods.items[live_mods.items.len - 1].getKernel("div_loop_nonparam_i1_escape");

        const out_pages = try mmapHostPages(4096);
        defer munmapHostPages(out_pages);
        const out_u32: []u32 = @as([*]u32, @ptrCast(@alignCast(out_pages.ptr)))[0..64];
        @memset(out_u32, 0xdeadbeef);
        var out_gpu = try dev.registerUserPtr(out_pages);
        defer dev.freeBuffer(&out_gpu);
        const p_args: [1]u64 = .{out_gpu.va_addr};
        try dev.dispatchSync(kern, .{ 64, 1, 1 }, .{ 64, 1, 1 }, std.mem.asBytes(&p_args), false);

        for (0..64) |lane| {
            const f_icmp: u32 = @intFromBool(lane == 1);
            const f_not: u32 = @intFromBool(lane != 1);
            const f_trunc: u32 = @intCast(lane & 1);
            const f_fcmp: u32 = @intFromBool(lane == 2);
            const f_or: u32 = @intFromBool(lane == 1 or lane == 2);
            const f_sel: u32 = if (lane == 1) f_trunc else f_fcmp;
            const f_const: u32 = 1;
            const exp: u32 = f_icmp | (f_not << 1) | (f_trunc << 2) | (f_fcmp << 3) | (f_or << 4) | (f_sel << 5) | (f_const << 6);
            try testing.expectEqual(exp, out_u32[lane]);
        }
        std.debug.print("[AMDGCN LIVE] div_loop_nonparam_i1_escape (Defect #5): OK\n", .{});
    }

    // 6f. Defect #6: Latch `br_if` exits to `bb_exit` (which reads `H_loop`'s block param `p`
    //     directly) and loops back to `H_loop(next_p)` (visiting `bb_exit` before `H_loop` so
    //     liveness must never erase `p` from `live_out[bb_latch]`).
    {
        var f = Func.init("latch_exit_reads_hdr_param", gpu_target);
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const bb_h = try f.addBlock(gpa);
        const bb_latch = try f.addBlock(gpa);
        const bb_exit = try f.addBlock(gpa);

        const out_base = try f.appendInst(gpa, bb0, .gpu_push_const, .ptr, .{ .gpu_push_const = 0 });
        const tid = try f.appendInst(gpa, bb0, .gpu_builtin, .i32, .{ .gpu_builtin = .local_id_x });
        const c0 = try f.addIconst(gpa, bb0, .i32, 0);
        const c1 = try f.addIconst(gpa, bb0, .i32, 1);
        const c7 = try f.addIconst(gpa, bb0, .i32, 7);
        const c10 = try f.addIconst(gpa, bb0, .i32, 10);
        const c4_64 = try f.addIconst(gpa, bb0, .i64, 4);
        const lim = try f.appendInst(gpa, bb0, .bit_and, .i32, .{ .bin = .{ .a = tid, .b = c7 } });
        _ = try f.addJmp(gpa, bb0, bb_h, &.{ c0, tid });

        const cnt = try f.addBlockParam(gpa, bb_h, .i32);
        const p = try f.addBlockParam(gpa, bb_h, .i32);
        _ = try f.addJmp(gpa, bb_h, bb_latch, &.{});

        const next_cnt = try f.appendInst(gpa, bb_latch, .add, .i32, .{ .bin = .{ .a = cnt, .b = c1 } });
        const next_p = try f.appendInst(gpa, bb_latch, .add, .i32, .{ .bin = .{ .a = p, .b = c10 } });
        const done = try f.appendInst(gpa, bb_latch, .icmp, .i1, .{ .icmp = .{ .cond = .uge, .a = cnt, .b = lim } });
        // `then_bb = bb_exit` (reads `p` directly!), `else_bb = bb_h` (redefines `p`).
        _ = try f.addBrIf(gpa, bb_latch, done, bb_exit, &.{}, bb_h, &.{ next_cnt, next_p });

        const tid64 = try f.appendInst(gpa, bb_exit, .zext, .i64, .{ .un = .{ .a = tid } });
        const off = try f.appendInst(gpa, bb_exit, .mul, .i64, .{ .bin = .{ .a = tid64, .b = c4_64 } });
        const ptr = try f.appendInst(gpa, bb_exit, .ptr_add, .ptr, .{ .bin = .{ .a = out_base, .b = off } });
        _ = try f.appendInst(gpa, bb_exit, .store, .void, .{ .store = .{ .ptr = ptr, .val = p, .off = 0, .flags = globalMemFlags(4) } });
        _ = try f.addRet(gpa, bb_exit, &.{});

        try verify_mod.verify(gpa, &f);
        var compiled = try emit_amdgcn.emitHsacoWithStats(gpa, &f, .{
            .workgroup_size = .{ 64, 1, 1 },
            .push_const_size = 8,
            .entry_name = "latch_exit_reads_hdr_param",
        });
        defer compiled.deinit(gpa);
        const mod = try dev.loadHsaco(compiled.hsaco);
        try live_mods.append(gpa, mod);
        const kern = try live_mods.items[live_mods.items.len - 1].getKernel("latch_exit_reads_hdr_param");

        const out_pages = try mmapHostPages(4096);
        defer munmapHostPages(out_pages);
        const out_u32: []u32 = @as([*]u32, @ptrCast(@alignCast(out_pages.ptr)))[0..64];
        @memset(out_u32, 0xdeadbeef);
        var out_gpu = try dev.registerUserPtr(out_pages);
        defer dev.freeBuffer(&out_gpu);
        const p_args: [1]u64 = .{out_gpu.va_addr};
        try dev.dispatchSync(kern, .{ 64, 1, 1 }, .{ 64, 1, 1 }, std.mem.asBytes(&p_args), false);

        for (0..64) |lane| {
            const exp: u32 = @intCast(lane + 10 * (lane & 7));
            try testing.expectEqual(exp, out_u32[lane]);
        }
        std.debug.print("[AMDGCN LIVE] latch_exit_reads_hdr_param (Defect #6): OK\n", .{});
    }

    // --- 7. Live Phase 1 Gemma-4 primitives: LDS (.shared), fexp, IEEE fdiv, exact div_u/rem_u,
    //        subgroup fmax (all-negative & partial-wave), group_id_y/subgroup_id/num_subgroups,
    //        and structured CFG normalizations (multi-early-ret, same-target br_if, shared loop exit). ---

    // 7a. LDS `.shared` multi-slot (`[64]f32` + `[32]u32`), `ds_write_b32`/`ds_read_b32`, `s_barrier`.
    {
        var f = Func.init("lds_multi_slot", gpu_target);
        defer f.deinit(gpa);
        const slot_f = try f.addGpuSharedSlot(gpa, .{ .elem_ty = .f32, .len = 64, .alignment = 4 });
        const slot_u = try f.addGpuSharedSlot(gpa, .{ .elem_ty = .i32, .len = 32, .alignment = 4 });

        const bb0 = try f.addBlock(gpa);
        const in_base = try f.appendInst(gpa, bb0, .gpu_push_const, .ptr, .{ .gpu_push_const = 0 });
        const out_base = try f.appendInst(gpa, bb0, .gpu_push_const, .ptr, .{ .gpu_push_const = 8 });
        const tid = try f.appendInst(gpa, bb0, .gpu_builtin, .i32, .{ .gpu_builtin = .local_id_x });
        const c63 = try f.addIconst(gpa, bb0, .i32, 63);
        const c31 = try f.addIconst(gpa, bb0, .i32, 31);
        const c1 = try f.addIconst(gpa, bb0, .i32, 1);
        const c4_64 = try f.addIconst(gpa, bb0, .i64, 4);
        const tid64 = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = tid } });
        const byte_off = try f.appendInst(gpa, bb0, .mul, .i64, .{ .bin = .{ .a = tid64, .b = c4_64 } });

        var sh_fl = ir.MemFlags.fromAlign(4);
        sh_fl.addr_space = .shared;

        const in_ptr = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = in_base, .b = byte_off } });
        const val_f = try f.appendInst(gpa, bb0, .load, .f32, .{ .load = .{ .ptr = in_ptr, .off = 0, .flags = globalMemFlags(4) } });

        const sf_base = try f.appendInst(gpa, bb0, .gpu_shared_ptr, .ptr, .{ .slot_off = .{ .slot = slot_f, .off = 0 } });
        const sf_wr = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = sf_base, .b = byte_off } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = sf_wr, .val = val_f, .off = 0, .flags = sh_fl } });

        const su_idx = try f.appendInst(gpa, bb0, .bit_and, .i32, .{ .bin = .{ .a = tid, .b = c31 } });
        const su_off = try f.appendInst(gpa, bb0, .mul, .i64, .{ .bin = .{ .a = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = su_idx } }), .b = c4_64 } });
        const su_base = try f.appendInst(gpa, bb0, .gpu_shared_ptr, .ptr, .{ .slot_off = .{ .slot = slot_u, .off = 0 } });
        const su_wr = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = su_base, .b = su_off } });
        const tag = try f.appendInst(gpa, bb0, .add, .i32, .{ .bin = .{ .a = su_idx, .b = c1 } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = su_wr, .val = tag, .off = 0, .flags = sh_fl } });

        _ = try f.appendInst(gpa, bb0, .gpu_barrier, .void, .{ .gpu_barrier = .workgroup });

        // Reverse-read slot_f[63 - tid] and add f32(slot_u[tid & 31]).
        const rev = try f.appendInst(gpa, bb0, .sub, .i32, .{ .bin = .{ .a = c63, .b = tid } });
        const rev_off = try f.appendInst(gpa, bb0, .mul, .i64, .{ .bin = .{ .a = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = rev } }), .b = c4_64 } });
        const sf_rd = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = sf_base, .b = rev_off } });
        const rd_f = try f.appendInst(gpa, bb0, .load, .f32, .{ .load = .{ .ptr = sf_rd, .off = 0, .flags = sh_fl } });
        const rd_u = try f.appendInst(gpa, bb0, .load, .i32, .{ .load = .{ .ptr = su_wr, .off = 0, .flags = sh_fl } });
        const rd_uf = try f.appendInst(gpa, bb0, .int_to_float_u, .f32, .{ .un = .{ .a = rd_u } });
        const sum_f = try f.appendInst(gpa, bb0, .fadd, .f32, .{ .bin = .{ .a = rd_f, .b = rd_uf } });

        const out_ptr = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = out_base, .b = byte_off } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = out_ptr, .val = sum_f, .off = 0, .flags = globalMemFlags(4) } });
        _ = try f.addRet(gpa, bb0, &.{});

        try verify_mod.verify(gpa, &f);
        var compiled = try emit_amdgcn.emitHsacoWithStats(gpa, &f, .{
            .workgroup_size = .{ 64, 1, 1 },
            .push_const_size = 16,
            .entry_name = "lds_multi_slot",
        });
        defer compiled.deinit(gpa);
        try testing.expectEqual(@as(u32, 64 * 4 + 32 * 4), compiled.group_segment_size);

        const mod = try dev.loadHsaco(compiled.hsaco);
        try live_mods.append(gpa, mod);
        const kern = try live_mods.items[live_mods.items.len - 1].getKernel("lds_multi_slot");
        try testing.expectEqual(@as(u32, 384), kern.group_segment_size);

        const pages = try mmapHostPages(4096);
        defer munmapHostPages(pages);
        const in_f32: []f32 = @as([*]f32, @ptrCast(@alignCast(pages.ptr)))[0..64];
        const out_f32: []f32 = @as([*]f32, @ptrCast(@alignCast(pages.ptr + 1024)))[0..64];
        for (0..64) |i| in_f32[i] = @as(f32, @floatFromInt(i)) * 0.5 - 10.0;
        @memset(out_f32, -999.0);
        var gpu_buf = try dev.registerUserPtr(pages);
        defer dev.freeBuffer(&gpu_buf);
        const args: [2]u64 = .{ gpu_buf.va_addr, gpu_buf.va_addr + 1024 };
        try dev.dispatchSync(kern, .{ 64, 1, 1 }, .{ 64, 1, 1 }, std.mem.asBytes(&args), false);
        for (0..64) |i| {
            const expected = in_f32[63 - i] + @as(f32, @floatFromInt((i & 31) + 1));
            try testing.expectEqual(expected, out_f32[i]);
        }
        std.debug.print("[AMDGCN LIVE] lds_multi_slot (384B LDS, ds_read/write_b32 + s_barrier): OK\n", .{});
    }

    // 7b. Live `.fexp`, IEEE `.fdiv` (incl. `1.0 / +Inf == 0.0`, `1.0 / 0.0 == +Inf`, `0/0 == NaN`,
    //     quick-GeGLU at `g = -100.0`), and exact `.div_u` / `.rem_u` across 64 adversarial pairs.
    {
        var f = Func.init("math_exp_fdiv_udiv", gpu_target);
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const in_a = try f.appendInst(gpa, bb0, .gpu_push_const, .ptr, .{ .gpu_push_const = 0 });
        const in_b = try f.appendInst(gpa, bb0, .gpu_push_const, .ptr, .{ .gpu_push_const = 8 });
        const out_fdiv = try f.appendInst(gpa, bb0, .gpu_push_const, .ptr, .{ .gpu_push_const = 16 });
        const out_geglu = try f.appendInst(gpa, bb0, .gpu_push_const, .ptr, .{ .gpu_push_const = 24 });
        const in_ua = try f.appendInst(gpa, bb0, .gpu_push_const, .ptr, .{ .gpu_push_const = 32 });
        const in_ub = try f.appendInst(gpa, bb0, .gpu_push_const, .ptr, .{ .gpu_push_const = 40 });
        const out_uq = try f.appendInst(gpa, bb0, .gpu_push_const, .ptr, .{ .gpu_push_const = 48 });
        const out_ur = try f.appendInst(gpa, bb0, .gpu_push_const, .ptr, .{ .gpu_push_const = 56 });

        const tid = try f.appendInst(gpa, bb0, .gpu_builtin, .i32, .{ .gpu_builtin = .local_id_x });
        const c4_64 = try f.addIconst(gpa, bb0, .i64, 4);
        const off = try f.appendInst(gpa, bb0, .mul, .i64, .{ .bin = .{ .a = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = tid } }), .b = c4_64 } });
        const fl = globalMemFlags(4);

        const fa = try f.appendInst(gpa, bb0, .load, .f32, .{ .load = .{ .ptr = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = in_a, .b = off } }), .off = 0, .flags = fl } });
        const fb = try f.appendInst(gpa, bb0, .load, .f32, .{ .load = .{ .ptr = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = in_b, .b = off } }), .off = 0, .flags = fl } });
        const fdiv_r = try f.appendInst(gpa, bb0, .fdiv, .f32, .{ .bin = .{ .a = fa, .b = fb } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = out_fdiv, .b = off } }), .val = fdiv_r, .off = 0, .flags = fl } });

        // Quick-GeGLU sigmoid: `1.0 / (1.0 + exp(-1.702 * fa))`
        const c_k = try f.addFconst(gpa, bb0, .f32, @as(u32, @bitCast(@as(f32, -1.702))));
        const c_1 = try f.addFconst(gpa, bb0, .f32, @as(u32, @bitCast(@as(f32, 1.0))));
        const prod = try f.appendInst(gpa, bb0, .fmul, .f32, .{ .bin = .{ .a = c_k, .b = fa } });
        const ex = try f.appendInst(gpa, bb0, .fexp, .f32, .{ .un = .{ .a = prod } });
        const denom = try f.appendInst(gpa, bb0, .fadd, .f32, .{ .bin = .{ .a = c_1, .b = ex } });
        const sig = try f.appendInst(gpa, bb0, .fdiv, .f32, .{ .bin = .{ .a = c_1, .b = denom } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = out_geglu, .b = off } }), .val = sig, .off = 0, .flags = fl } });

        // Exact u32 div_u & rem_u
        const ua = try f.appendInst(gpa, bb0, .load, .i32, .{ .load = .{ .ptr = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = in_ua, .b = off } }), .off = 0, .flags = fl } });
        const ub = try f.appendInst(gpa, bb0, .load, .i32, .{ .load = .{ .ptr = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = in_ub, .b = off } }), .off = 0, .flags = fl } });
        const uq = try f.appendInst(gpa, bb0, .div_u, .i32, .{ .bin = .{ .a = ua, .b = ub } });
        const ur = try f.appendInst(gpa, bb0, .rem_u, .i32, .{ .bin = .{ .a = ua, .b = ub } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = out_uq, .b = off } }), .val = uq, .off = 0, .flags = fl } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = out_ur, .b = off } }), .val = ur, .off = 0, .flags = fl } });
        _ = try f.addRet(gpa, bb0, &.{});

        try verify_mod.verify(gpa, &f);
        var compiled = try emit_amdgcn.emitHsacoWithStats(gpa, &f, .{
            .workgroup_size = .{ 64, 1, 1 },
            .push_const_size = 64,
            .entry_name = "math_exp_fdiv_udiv",
        });
        defer compiled.deinit(gpa);
        const mod = try dev.loadHsaco(compiled.hsaco);
        try live_mods.append(gpa, mod);
        const kern = try live_mods.items[live_mods.items.len - 1].getKernel("math_exp_fdiv_udiv");

        const pages = try mmapHostPages(8192);
        defer munmapHostPages(pages);
        const fa_s: []f32 = @as([*]f32, @ptrCast(@alignCast(pages.ptr + 0)))[0..64];
        const fb_s: []f32 = @as([*]f32, @ptrCast(@alignCast(pages.ptr + 256)))[0..64];
        const fd_s: []f32 = @as([*]f32, @ptrCast(@alignCast(pages.ptr + 512)))[0..64];
        const sg_s: []f32 = @as([*]f32, @ptrCast(@alignCast(pages.ptr + 768)))[0..64];
        const ua_s: []u32 = @as([*]u32, @ptrCast(@alignCast(pages.ptr + 1024)))[0..64];
        const ub_s: []u32 = @as([*]u32, @ptrCast(@alignCast(pages.ptr + 1280)))[0..64];
        const uq_s: []u32 = @as([*]u32, @ptrCast(@alignCast(pages.ptr + 1536)))[0..64];
        const ur_s: []u32 = @as([*]u32, @ptrCast(@alignCast(pages.ptr + 1792)))[0..64];

        const fdiv_cases = [_][2]f32{
            .{ 1.0, std.math.inf(f32) },
            .{ 1.0, -std.math.inf(f32) },
            .{ 1.0, 0.0 },
            .{ -1.0, 0.0 },
            .{ 0.0, 0.0 },
            .{ -100.0, 3.0 }, // quick-GeGLU overflow -> exp(+170.2) = +Inf -> sig = 0.0!
            .{ 100.0, 7.0 },
            .{ 1.0e-40, 1.0e-40 }, // subnormals
            .{ 1.0e38, 1.0e-38 }, // overflow
            .{ 3.1415927, 2.7182817 },
        };
        const udiv_cases = [_][2]u32{
            .{ 16, 8 },
            .{ 16, 2 },
            .{ 15, 2 },
            .{ 0, 1 },
            .{ 0xffff_ffff, 1 },
            .{ 0xffff_ffff, 2 },
            .{ 0xffff_ffff, 3 },
            .{ 0xffff_ffff, 0xffff_ffff },
            .{ 0xffff_fffe, 0xffff_ffff },
            .{ 0x0100_0001, 0x0100_0001 },
            .{ 0xffff_ffff, 0x0100_0001 },
            .{ 0xffff_ffff, 0x0100_0000 },
            .{ 0xffff_ffff, 0x00ff_ffff },
            .{ 0xffff_ffff, 0x8000_007f },
            .{ 0x8000_007f, 0x8000_007f },
            .{ 0x8000_007e, 0x8000_007f },
            .{ 123456789, 7 },
            .{ 0x7fff_ffff, 65535 },
            .{ 0x8000_0000, 65536 },
            .{ 999999937, 999999929 },
        };
        for (0..64) |i| {
            if (i < fdiv_cases.len) {
                fa_s[i] = fdiv_cases[i][0];
                fb_s[i] = fdiv_cases[i][1];
            } else {
                fa_s[i] = @as(f32, @floatFromInt(@as(i32, @intCast(i)) - 32)) * 0.25;
                fb_s[i] = @as(f32, @floatFromInt(i + 1)) * 0.37;
            }
            if (i < udiv_cases.len) {
                ua_s[i] = udiv_cases[i][0];
                ub_s[i] = udiv_cases[i][1];
            } else {
                ua_s[i] = @as(u32, @intCast(i)) *% 2654435761 +% 17;
                ub_s[i] = (@as(u32, @intCast(i)) *% 40503 +% 3) | 1;
            }
        }
        var gpu_buf = try dev.registerUserPtr(pages);
        defer dev.freeBuffer(&gpu_buf);
        const args = [8]u64{
            gpu_buf.va_addr + 0,
            gpu_buf.va_addr + 256,
            gpu_buf.va_addr + 512,
            gpu_buf.va_addr + 768,
            gpu_buf.va_addr + 1024,
            gpu_buf.va_addr + 1280,
            gpu_buf.va_addr + 1536,
            gpu_buf.va_addr + 1792,
        };
        try dev.dispatchSync(kern, .{ 64, 1, 1 }, .{ 64, 1, 1 }, std.mem.asBytes(&args), false);

        for (0..64) |i| {
            const exp_fd = fa_s[i] / fb_s[i];
            if (std.math.isNan(exp_fd)) {
                try testing.expect(std.math.isNan(fd_s[i]));
            } else {
                try testing.expectEqual(@as(u32, @bitCast(exp_fd)), @as(u32, @bitCast(fd_s[i])));
            }
            if (!std.math.isNan(fa_s[i]) and !std.math.isInf(fa_s[i])) {
                const exp_sig: f32 = 1.0 / (1.0 + @exp(-1.702 * fa_s[i]));
                try testing.expect(!std.math.isNan(sg_s[i]));
                try testing.expectApproxEqAbs(exp_sig, sg_s[i], 1e-5);
            }
            try testing.expectEqual(ua_s[i] / ub_s[i], uq_s[i]);
            try testing.expectEqual(ua_s[i] % ub_s[i], ur_s[i]);
        }
        std.debug.print("[AMDGCN LIVE] math_exp_fdiv_udiv (IEEE fdiv bit-exact + fexp + exact u32 div/rem): OK\n", .{});
    }

    // 7c. Live `gpu_subgroup(.fmax)` on all-negative values AND partial wave (`grid = 13, wg = 64`),
    //     plus `group_id_y`, `subgroup_id`, `num_subgroups` on 2D grid `(128, 4, 1)` with `wg = (128, 1, 1)`.
    {
        var f = Func.init("sg_fmax_and_builtins", gpu_target);
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const out_base = try f.appendInst(gpa, bb0, .gpu_push_const, .ptr, .{ .gpu_push_const = 0 });
        const tid = try f.appendInst(gpa, bb0, .gpu_builtin, .i32, .{ .gpu_builtin = .local_id_x });
        const gy = try f.appendInst(gpa, bb0, .gpu_builtin, .i32, .{ .gpu_builtin = .group_id_y });
        const sg_id = try f.appendInst(gpa, bb0, .gpu_builtin, .i32, .{ .gpu_builtin = .subgroup_id });
        const n_sg = try f.appendInst(gpa, bb0, .gpu_builtin, .i32, .{ .gpu_builtin = .num_subgroups });

        // All-negative per-lane float: `-100.0 + f32(tid) - f32(gy) * 100.0` (always strictly negative!)
        const c_neg100 = try f.addFconst(gpa, bb0, .f32, @as(u32, @bitCast(@as(f32, -100.0))));
        const tid_f = try f.appendInst(gpa, bb0, .int_to_float_u, .f32, .{ .un = .{ .a = tid } });
        const gy_f = try f.appendInst(gpa, bb0, .int_to_float_u, .f32, .{ .un = .{ .a = gy } });
        const gy_off = try f.appendInst(gpa, bb0, .fmul, .f32, .{ .bin = .{ .a = gy_f, .b = c_neg100 } });
        const v0 = try f.appendInst(gpa, bb0, .fadd, .f32, .{ .bin = .{ .a = c_neg100, .b = tid_f } });
        const neg_val = try f.appendInst(gpa, bb0, .fadd, .f32, .{ .bin = .{ .a = v0, .b = gy_off } });
        const sg_max = try f.appendInst(gpa, bb0, .gpu_subgroup, .f32, .{ .gpu_subgroup = .{ .op = .fmax, .a = neg_val } });

        // Pack result at `out[gy * 256 + tid * 2 + 0] = sg_max`, `+1 = f32(sg_id * 100 + n_sg * 10 + gy)`.
        const c256 = try f.addIconst(gpa, bb0, .i32, 256);
        const c2 = try f.addIconst(gpa, bb0, .i32, 2);
        const c100 = try f.addIconst(gpa, bb0, .i32, 100);
        const c10 = try f.addIconst(gpa, bb0, .i32, 10);
        const c4_64 = try f.addIconst(gpa, bb0, .i64, 4);

        const base_idx = try f.appendInst(gpa, bb0, .add, .i32, .{ .bin = .{
            .a = try f.appendInst(gpa, bb0, .mul, .i32, .{ .bin = .{ .a = gy, .b = c256 } }),
            .b = try f.appendInst(gpa, bb0, .mul, .i32, .{ .bin = .{ .a = tid, .b = c2 } }),
        } });
        const off = try f.appendInst(gpa, bb0, .mul, .i64, .{ .bin = .{ .a = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = base_idx } }), .b = c4_64 } });
        const p0 = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = out_base, .b = off } });
        const meta = try f.appendInst(gpa, bb0, .add, .i32, .{ .bin = .{
            .a = try f.appendInst(gpa, bb0, .add, .i32, .{ .bin = .{
                .a = try f.appendInst(gpa, bb0, .mul, .i32, .{ .bin = .{ .a = sg_id, .b = c100 } }),
                .b = try f.appendInst(gpa, bb0, .mul, .i32, .{ .bin = .{ .a = n_sg, .b = c10 } }),
            } }),
            .b = gy,
        } });
        const meta_f = try f.appendInst(gpa, bb0, .int_to_float_u, .f32, .{ .un = .{ .a = meta } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = p0, .val = sg_max, .off = 0, .flags = globalMemFlags(4) } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = p0, .val = meta_f, .off = 4, .flags = globalMemFlags(4) } });
        _ = try f.addRet(gpa, bb0, &.{});

        try verify_mod.verify(gpa, &f);
        var compiled = try emit_amdgcn.emitHsacoWithStats(gpa, &f, .{
            .workgroup_size = .{ 128, 1, 1 },
            .push_const_size = 8,
            .entry_name = "sg_fmax_and_builtins",
        });
        defer compiled.deinit(gpa);
        // Verify `rsrc2` has `enable_sgpr_workgroup_id_y` (bit 8) set!
        const rsrc2 = std.mem.readInt(u32, compiled.hsaco[0x100 + 0x34 ..][0..4], .little);
        try testing.expect((rsrc2 & (1 << 8)) != 0);

        const mod = try dev.loadHsaco(compiled.hsaco);
        try live_mods.append(gpa, mod);
        const kern = try live_mods.items[live_mods.items.len - 1].getKernel("sg_fmax_and_builtins");

        const pages = try mmapHostPages(8192);
        defer munmapHostPages(pages);
        const out_f: []f32 = @as([*]f32, @ptrCast(@alignCast(pages.ptr)))[0..1024];
        @memset(out_f, 999.0);
        var gpu_buf = try dev.registerUserPtr(pages);
        defer dev.freeBuffer(&gpu_buf);
        const args: [1]u64 = .{gpu_buf.va_addr};
        try dev.dispatchSync(kern, .{ 128, 4, 1 }, .{ 128, 1, 1 }, std.mem.asBytes(&args), false);

        for (0..4) |gy_i| {
            for (0..128) |tid_i| {
                const sg_i = tid_i / 64;
                const max_lane: f32 = @floatFromInt(sg_i * 64 + 63);
                const exp_max: f32 = -100.0 + max_lane - @as(f32, @floatFromInt(gy_i)) * 100.0;
                const exp_meta: f32 = @floatFromInt(sg_i * 100 + 2 * 10 + gy_i);
                try testing.expectEqual(exp_max, out_f[gy_i * 256 + tid_i * 2 + 0]);
                try testing.expectEqual(exp_meta, out_f[gy_i * 256 + tid_i * 2 + 1]);
            }
        }
        // Also test partial wave (`grid_x = 13, wg = 64`) on all-negative values: max must be `-100 + 12 = -88.0`!
        @memset(out_f, 999.0);
        try dev.dispatchSync(kern, .{ 13, 1, 1 }, .{ 64, 1, 1 }, std.mem.asBytes(&args), false);
        for (0..13) |tid_i| {
            try testing.expectEqual(@as(f32, -88.0), out_f[tid_i * 2 + 0]);
            try testing.expectEqual(@as(f32, 10.0), out_f[tid_i * 2 + 1]); // sg=0, n_sg=1, gy=0
        }
        std.debug.print("[AMDGCN LIVE] sg_fmax_and_builtins (all-neg & partial-wave fmax, group_id_y, sg_id, n_sg): OK\n", .{});
    }

    // 7d. Structured CFG normalizations: sequential early returns + same-target br_if + shared loop exit.
    {
        var f = Func.init("cfg_norm_suite", gpu_target);
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const bb_ret1 = try f.addBlock(gpa);
        const bb_chk2 = try f.addBlock(gpa);
        const bb_ret2 = try f.addBlock(gpa);
        const bb_mux = try f.addBlock(gpa);
        const bb_if = try f.addBlock(gpa);
        const bb_lh = try f.addBlock(gpa);
        const bb_lb = try f.addBlock(gpa);
        const bb_join = try f.addBlock(gpa);

        const out_base = try f.appendInst(gpa, bb0, .gpu_push_const, .ptr, .{ .gpu_push_const = 0 });
        const limit = try f.appendInst(gpa, bb0, .gpu_push_const, .i32, .{ .gpu_push_const = 8 });
        const tid = try f.appendInst(gpa, bb0, .gpu_builtin, .i32, .{ .gpu_builtin = .local_id_x });
        const c0 = try f.addIconst(gpa, bb0, .i32, 0);
        const c1 = try f.addIconst(gpa, bb0, .i32, 1);
        const c10 = try f.addIconst(gpa, bb0, .i32, 10);
        const c20 = try f.addIconst(gpa, bb0, .i32, 20);
        const c4_64 = try f.addIconst(gpa, bb0, .i64, 4);

        const bad1 = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = limit, .b = c0 } });
        _ = try f.addBrIf(gpa, bb0, bad1, bb_ret1, &.{}, bb_chk2, &.{});
        _ = try f.addRet(gpa, bb_ret1, &.{});

        const bad2 = try f.appendInst(gpa, bb_chk2, .icmp, .i1, .{ .icmp = .{ .cond = .uge, .a = tid, .b = limit } });
        _ = try f.addBrIf(gpa, bb_chk2, bad2, bb_ret2, &.{}, bb_mux, &.{});
        _ = try f.addRet(gpa, bb_ret2, &.{});

        // Same-target br_if with differing args -> lowered to select + jmp.
        const is_even = try f.appendInst(gpa, bb_mux, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = try f.appendInst(gpa, bb_mux, .bit_and, .i32, .{ .bin = .{ .a = tid, .b = c1 } }), .b = c0 } });
        _ = try f.addBrIf(gpa, bb_mux, is_even, bb_if, &.{c10}, bb_if, &.{c20});

        // Shared loop exit: `if (tid < 4) { while (i < tid) sum += 1; } -> bb_join(sum)`.
        const base_v = try f.addBlockParam(gpa, bb_if, .i32);
        const c4 = try f.addIconst(gpa, bb_if, .i32, 4);
        const do_loop = try f.appendInst(gpa, bb_if, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = tid, .b = c4 } });
        _ = try f.addBrIf(gpa, bb_if, do_loop, bb_lh, &.{ c0, base_v }, bb_join, &.{base_v});

        const li = try f.addBlockParam(gpa, bb_lh, .i32);
        const ls = try f.addBlockParam(gpa, bb_lh, .i32);
        const lkeep = try f.appendInst(gpa, bb_lh, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = li, .b = tid } });
        _ = try f.addBrIf(gpa, bb_lh, lkeep, bb_lb, &.{}, bb_join, &.{ls});

        const nli = try f.appendInst(gpa, bb_lb, .add, .i32, .{ .bin = .{ .a = li, .b = c1 } });
        const nls = try f.appendInst(gpa, bb_lb, .add, .i32, .{ .bin = .{ .a = ls, .b = c1 } });
        _ = try f.addJmp(gpa, bb_lb, bb_lh, &.{ nli, nls });

        const final_v = try f.addBlockParam(gpa, bb_join, .i32);
        const off = try f.appendInst(gpa, bb_join, .mul, .i64, .{ .bin = .{ .a = try f.appendInst(gpa, bb_join, .zext, .i64, .{ .un = .{ .a = tid } }), .b = c4_64 } });
        const p = try f.appendInst(gpa, bb_join, .ptr_add, .ptr, .{ .bin = .{ .a = out_base, .b = off } });
        _ = try f.appendInst(gpa, bb_join, .store, .void, .{ .store = .{ .ptr = p, .val = final_v, .off = 0, .flags = globalMemFlags(4) } });
        _ = try f.addRet(gpa, bb_join, &.{});

        try verify_mod.verify(gpa, &f);
        var compiled = try emit_amdgcn.emitHsacoWithStats(gpa, &f, .{
            .workgroup_size = .{ 64, 1, 1 },
            .push_const_size = 12,
            .entry_name = "cfg_norm_suite",
        });
        defer compiled.deinit(gpa);
        const mod = try dev.loadHsaco(compiled.hsaco);
        try live_mods.append(gpa, mod);
        const kern = try live_mods.items[live_mods.items.len - 1].getKernel("cfg_norm_suite");

        const pages = try mmapHostPages(4096);
        defer munmapHostPages(pages);
        const out_u: []u32 = @as([*]u32, @ptrCast(@alignCast(pages.ptr)))[0..64];
        @memset(out_u, 0xdeadbeef);
        var gpu_buf = try dev.registerUserPtr(pages);
        defer dev.freeBuffer(&gpu_buf);
        const CfgArgs = extern struct { out_ptr: u64, lim: u32, pad: u32 = 0 };
        const args: CfgArgs = .{ .out_ptr = gpu_buf.va_addr, .lim = 16 };
        try dev.dispatchSync(kern, .{ 64, 1, 1 }, .{ 64, 1, 1 }, std.mem.asBytes(&args), false);

        for (0..64) |lane| {
            if (lane >= 16) {
                try testing.expectEqual(@as(u32, 0xdeadbeef), out_u[lane]);
            } else {
                const base_val: u32 = if ((lane & 1) == 0) 10 else 20;
                const extra: u32 = if (lane < 4) @intCast(lane) else 0;
                try testing.expectEqual(base_val + extra, out_u[lane]);
            }
        }
        std.debug.print("[AMDGCN LIVE] cfg_norm_suite (multi-ret + same-target br_if + shared loop exit): OK\n", .{});
    }

    // -------------------------------------------------------------------------
    // Live Wave64 Hardware Tracing: 16 WGs across CUs, trace_ptr=0 skip, 2D multi-wave
    // -------------------------------------------------------------------------
    {
        const trace = std.zest.gpu.trace;
        const dev_trace = &dev;

        // 1D kernel writing `gid` into `out[gid]` with `trace_waves = true`.
        var f1 = Func.init("trace_1d", gpu_target);
        defer f1.deinit(gpa);
        const bb0 = try f1.addBlock(gpa);
        const out_p = try f1.appendInst(gpa, bb0, .gpu_push_const, .ptr, .{ .gpu_push_const = 0 });
        const gid = try f1.appendInst(gpa, bb0, .gpu_builtin, .i32, .{ .gpu_builtin = .global_id_x });
        const gid64 = try f1.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = gid } });
        const c4 = try f1.addIconst(gpa, bb0, .i64, 4);
        const off = try f1.appendInst(gpa, bb0, .mul, .i64, .{ .bin = .{ .a = gid64, .b = c4 } });
        const addr = try f1.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = out_p, .b = off } });
        _ = try f1.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = addr, .val = gid, .off = 0, .flags = globalMemFlags(4) } });
        _ = try f1.addRet(gpa, bb0, &.{});
        try verify_mod.verify(gpa, &f1);

        var c_untraced = try emit_amdgcn.emitHsacoWithStats(gpa, &f1, .{
            .workgroup_size = .{ 64, 1, 1 },
            .push_const_size = 8,
            .entry_name = "trace_1d",
            .trace_waves = false,
        });
        defer c_untraced.deinit(gpa);

        var c_traced = try emit_amdgcn.emitHsacoWithStats(gpa, &f1, .{
            .workgroup_size = .{ 64, 1, 1 },
            .push_const_size = 8,
            .entry_name = "trace_1d",
            .trace_waves = true,
        });
        defer c_traced.deinit(gpa);
        // Verify kernarg_size increased by exactly 24 bytes (align8(8) + 24 = 32).
        try testing.expectEqual(@as(u32, 8), std.mem.readInt(u32, c_untraced.hsaco[0x108..0x10c], .little));
        try testing.expectEqual(@as(u32, 32), std.mem.readInt(u32, c_traced.hsaco[0x108..0x10c], .little));

        const mod1 = try dev_trace.loadHsaco(c_traced.hsaco);
        try live_mods.append(gpa, mod1);
        const kern1 = try live_mods.items[live_mods.items.len - 1].getKernel("trace_1d");

        const out_pages = try mmapHostPages(4096);
        defer munmapHostPages(out_pages);
        const out_u32: []u32 = @as([*]u32, @ptrCast(@alignCast(out_pages.ptr)))[0 .. 16 * 64];
        @memset(out_u32, 0xdeadbeef);
        var out_gpu = try dev_trace.registerUserPtr(out_pages);
        defer dev_trace.freeBuffer(&out_gpu);

        const trace_pages = try mmapHostPages(4096 * 4);
        defer munmapHostPages(trace_pages);
        @memset(trace_pages, 0);
        const records: []trace.WaveRecord = @as([*]trace.WaveRecord, @ptrCast(@alignCast(trace_pages.ptr)))[0..64];
        var trace_gpu = try dev_trace.registerUserPtr(trace_pages);
        defer dev_trace.freeBuffer(&trace_gpu);

        const Args1 = extern struct {
            out_ptr: u64,
            trailer: trace.KernargTrailer,
        };
        // 16 workgroups across all 8 CUs on gfx90c.
        const args1: Args1 = .{
            .out_ptr = out_gpu.va_addr,
            .trailer = .{
                .trace_ptr = trace_gpu.va_addr,
                .base_slot = 0,
                .dispatch_id = 42,
                .grid_x = 16,
                .waves_per_wg = 1,
            },
        };
        try dev_trace.dispatchSync(kern1, .{ 16 * 64, 1, 1 }, .{ 64, 1, 1 }, std.mem.asBytes(&args1), false);

        for (0..16 * 64) |i| try testing.expectEqual(@as(u32, @intCast(i)), out_u32[i]);

        var cu_seen: u64 = 0;
        for (0..16) |wg| {
            const r = records[wg];
            try testing.expect(!r.isEmpty());
            try testing.expectEqual(@as(u32, 42), r.dispatch_id);
            try testing.expectEqual(@as(u32, @intCast(wg)), r.wg_id);
            try testing.expectEqual(@as(u32, 0), r.wave_in_wg);
            try testing.expect(r.cuId() < 16);
            try testing.expect(r.simdId() < 4);
            try testing.expect(r.t_start != 0);
            try testing.expect(r.t_end >= r.t_start);
            if (r.globalCuId() < 64) cu_seen |= (@as(u64, 1) << @intCast(r.globalCuId()));
        }
        try testing.expect(records[16].isEmpty()); // untouched slot past grid
        try testing.expect(@popCount(cu_seen) >= 2); // multiple hardware CUs participated

        // Dispatch with `trace_ptr = 0` must skip writes cleanly with zero faults.
        @memset(out_u32, 0);
        const args_zero: Args1 = .{
            .out_ptr = out_gpu.va_addr,
            .trailer = .{ .trace_ptr = 0, .base_slot = 0, .dispatch_id = 99, .grid_x = 16, .waves_per_wg = 1 },
        };
        try dev_trace.dispatchSync(kern1, .{ 16 * 64, 1, 1 }, .{ 64, 1, 1 }, std.mem.asBytes(&args_zero), false);
        for (0..16 * 64) |i| try testing.expectEqual(@as(u32, @intCast(i)), out_u32[i]);
        try testing.expectEqual(@as(u32, 42), records[0].dispatch_id); // untouched

        std.debug.print("[AMDGCN LIVE] trace_waves 1D (16 WGs, {d} distinct CUs, dt_ticks={d}, trace_ptr=0 OK)\n", .{
            @popCount(cu_seen),
            records[0].t_end - records[0].t_start,
        });

        // 2D multi-wave test: wg_size_x = 128 (waves_per_wg = 2), grid = 3x2 workgroups (12 waves).
        var f2 = Func.init("trace_2d_mw", gpu_target);
        defer f2.deinit(gpa);
        const b2 = try f2.addBlock(gpa);
        const op2 = try f2.appendInst(gpa, b2, .gpu_push_const, .ptr, .{ .gpu_push_const = 0 });
        const gx = try f2.appendInst(gpa, b2, .gpu_builtin, .i32, .{ .gpu_builtin = .group_id_x });
        const gy = try f2.appendInst(gpa, b2, .gpu_builtin, .i32, .{ .gpu_builtin = .group_id_y });
        const lx = try f2.appendInst(gpa, b2, .gpu_builtin, .i32, .{ .gpu_builtin = .local_id_x });
        const c3 = try f2.addIconst(gpa, b2, .i32, 3);
        const c128 = try f2.addIconst(gpa, b2, .i32, 128);
        const wgy = try f2.appendInst(gpa, b2, .mul, .i32, .{ .bin = .{ .a = gy, .b = c3 } });
        const wgid = try f2.appendInst(gpa, b2, .add, .i32, .{ .bin = .{ .a = wgy, .b = gx } });
        const base_idx = try f2.appendInst(gpa, b2, .mul, .i32, .{ .bin = .{ .a = wgid, .b = c128 } });
        const idx = try f2.appendInst(gpa, b2, .add, .i32, .{ .bin = .{ .a = base_idx, .b = lx } });
        const idx64 = try f2.appendInst(gpa, b2, .zext, .i64, .{ .un = .{ .a = idx } });
        const c4_2 = try f2.addIconst(gpa, b2, .i64, 4);
        const off2 = try f2.appendInst(gpa, b2, .mul, .i64, .{ .bin = .{ .a = idx64, .b = c4_2 } });
        const addr2 = try f2.appendInst(gpa, b2, .ptr_add, .ptr, .{ .bin = .{ .a = op2, .b = off2 } });
        _ = try f2.appendInst(gpa, b2, .store, .void, .{ .store = .{ .ptr = addr2, .val = idx, .off = 0, .flags = globalMemFlags(4) } });
        _ = try f2.addRet(gpa, b2, &.{});
        try verify_mod.verify(gpa, &f2);

        var c2 = try emit_amdgcn.emitHsacoWithStats(gpa, &f2, .{
            .workgroup_size = .{ 128, 1, 1 },
            .push_const_size = 8,
            .entry_name = "trace_2d_mw",
            .trace_waves = true,
        });
        defer c2.deinit(gpa);
        const mod2 = try dev_trace.loadHsaco(c2.hsaco);
        try live_mods.append(gpa, mod2);
        const kern2 = try live_mods.items[live_mods.items.len - 1].getKernel("trace_2d_mw");

        @memset(trace_pages, 0);
        @memset(out_u32, 0);
        const args2: Args1 = .{
            .out_ptr = out_gpu.va_addr,
            .trailer = .{
                .trace_ptr = trace_gpu.va_addr,
                .base_slot = 4,
                .dispatch_id = 77,
                .grid_x = 3,
                .waves_per_wg = 2,
            },
        };
        try dev_trace.dispatchSync(kern2, .{ 3 * 128, 2, 1 }, .{ 128, 1, 1 }, std.mem.asBytes(&args2), false);
        for (0..3 * 2 * 128) |i| try testing.expectEqual(@as(u32, @intCast(i)), out_u32[i]);

        for (0..6) |wg| {
            for (0..2) |wiw| {
                const slot = 4 + wg * 2 + wiw;
                const r = records[slot];
                try testing.expect(!r.isEmpty());
                try testing.expectEqual(@as(u32, 77), r.dispatch_id);
                try testing.expectEqual(@as(u32, @intCast(wg)), r.wg_id);
                try testing.expectEqual(@as(u32, @intCast(wiw)), r.wave_in_wg);
                try testing.expect(r.t_end >= r.t_start);
            }
        }
        std.debug.print("[AMDGCN LIVE] trace_waves 2D multi-wave (3x2 WGs, wg=128, base_slot=4): OK\n", .{});
    }

    // --- 15. Phase 3A live checks: hoisted vmcnt(N), store-load aliasing, uniform-load SGPR ---
    {
        // (a) Hoisted 4x global_load + deferred vmcnt(N) sum executes bit-exact.
        var f = Func.init("live_hoist_vmcnt", gpu_target);
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const x_p = try f.appendInst(gpa, bb0, .gpu_push_const, .ptr, .{ .gpu_push_const = 0 });
        const out_p = try f.appendInst(gpa, bb0, .gpu_push_const, .ptr, .{ .gpu_push_const = 8 });
        const tid = try f.appendInst(gpa, bb0, .gpu_builtin, .i32, .{ .gpu_builtin = .global_id_x });
        const c4 = try f.appendInst(gpa, bb0, .iconst, .i32, .{ .imm64 = 4 });
        const base_idx = try f.appendInst(gpa, bb0, .mul, .i32, .{ .bin = .{ .a = tid, .b = c4 } });
        const c2_64 = try f.appendInst(gpa, bb0, .iconst, .i64, .{ .imm64 = 2 });
        var acc = try f.appendInst(gpa, bb0, .fconst, .f32, .{ .imm64 = 0 });
        for (0..4) |j| {
            const cj = try f.appendInst(gpa, bb0, .iconst, .i32, .{ .imm64 = @intCast(j) });
            const idx = try f.appendInst(gpa, bb0, .add, .i32, .{ .bin = .{ .a = base_idx, .b = cj } });
            const idx64 = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = idx } });
            const off = try f.appendInst(gpa, bb0, .shl, .i64, .{ .bin = .{ .a = idx64, .b = c2_64 } });
            const ptr = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = x_p, .b = off } });
            const v = try f.appendInst(gpa, bb0, .load, .f32, .{ .load = .{ .ptr = ptr, .off = 0, .flags = globalMemFlags(4) } });
            acc = try f.appendInst(gpa, bb0, .fadd, .f32, .{ .bin = .{ .a = acc, .b = v } });
        }
        const tid64 = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = tid } });
        const out_off = try f.appendInst(gpa, bb0, .shl, .i64, .{ .bin = .{ .a = tid64, .b = c2_64 } });
        const dst_ptr = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = out_p, .b = out_off } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = dst_ptr, .val = acc, .off = 0, .flags = globalMemFlags(4) } });
        _ = try f.addRet(gpa, bb0, &.{});
        try verify_mod.verify(gpa, &f);

        var compiled = try emit_amdgcn.emitHsacoWithStats(gpa, &f, .{
            .workgroup_size = .{ 64, 1, 1 },
            .push_const_size = 16,
            .entry_name = "live_hoist_vmcnt",
        });
        defer compiled.deinit(gpa);
        try live_mods.append(gpa, try dev.loadHsaco(compiled.hsaco));
        const kern = try live_mods.items[live_mods.items.len - 1].getKernel("live_hoist_vmcnt");

        var x_gpu = try dev.allocGtt(64 * 4 * 4);
        defer dev.freeBuffer(&x_gpu);
        var out_gpu = try dev.allocGtt(64 * 4);
        defer dev.freeBuffer(&out_gpu);
        const x_h: [*]f32 = @ptrFromInt(@as(usize, @intCast(x_gpu.cpu_addr)));
        const out_h: [*]f32 = @ptrFromInt(@as(usize, @intCast(out_gpu.cpu_addr)));
        for (0..256) |idx| x_h[idx] = @as(f32, @floatFromInt(idx + 1)) * 0.25;
        const Push = extern struct { xp: u64, op: u64 };
        const push: Push = .{ .xp = x_gpu.va_addr, .op = out_gpu.va_addr };
        try dev.dispatchSync(kern, .{ 64, 1, 1 }, .{ 64, 1, 1 }, std.mem.asBytes(&push), true);
        for (0..64) |idx| {
            const exp = x_h[idx * 4 + 0] + x_h[idx * 4 + 1] + x_h[idx * 4 + 2] + x_h[idx * 4 + 3];
            try testing.expectEqual(@as(u32, @bitCast(exp)), @as(u32, @bitCast(out_h[idx])));
        }
    }
    {
        // (b) Store-load aliasing safety: load -> store(v+7) -> reload -> store(v2*2).
        var f = Func.init("live_store_alias", gpu_target);
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const buf_p = try f.appendInst(gpa, bb0, .gpu_push_const, .ptr, .{ .gpu_push_const = 0 });
        const tid = try f.appendInst(gpa, bb0, .gpu_builtin, .i32, .{ .gpu_builtin = .global_id_x });
        const c2_64 = try f.appendInst(gpa, bb0, .iconst, .i64, .{ .imm64 = 2 });
        const tid64 = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = tid } });
        const off = try f.appendInst(gpa, bb0, .shl, .i64, .{ .bin = .{ .a = tid64, .b = c2_64 } });
        const ptr = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = buf_p, .b = off } });
        const v0 = try f.appendInst(gpa, bb0, .load, .i32, .{ .load = .{ .ptr = ptr, .off = 0, .flags = globalMemFlags(4) } });
        const c7 = try f.appendInst(gpa, bb0, .iconst, .i32, .{ .imm64 = 7 });
        const v1 = try f.appendInst(gpa, bb0, .add, .i32, .{ .bin = .{ .a = v0, .b = c7 } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = ptr, .val = v1, .off = 0, .flags = globalMemFlags(4) } });
        const v2 = try f.appendInst(gpa, bb0, .load, .i32, .{ .load = .{ .ptr = ptr, .off = 0, .flags = globalMemFlags(4) } });
        const v3 = try f.appendInst(gpa, bb0, .add, .i32, .{ .bin = .{ .a = v2, .b = v2 } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = ptr, .val = v3, .off = 0, .flags = globalMemFlags(4) } });
        _ = try f.addRet(gpa, bb0, &.{});
        try verify_mod.verify(gpa, &f);

        var compiled = try emit_amdgcn.emitHsacoWithStats(gpa, &f, .{
            .workgroup_size = .{ 64, 1, 1 },
            .push_const_size = 8,
            .entry_name = "live_store_alias",
        });
        defer compiled.deinit(gpa);
        try live_mods.append(gpa, try dev.loadHsaco(compiled.hsaco));
        const kern = try live_mods.items[live_mods.items.len - 1].getKernel("live_store_alias");

        var buf_gpu = try dev.allocGtt(64 * 4);
        defer dev.freeBuffer(&buf_gpu);
        const data: [*]u32 = @ptrFromInt(@as(usize, @intCast(buf_gpu.cpu_addr)));
        for (0..64) |idx| data[idx] = @intCast(idx + 1);
        const Push = extern struct { ptr: u64 };
        const push: Push = .{ .ptr = buf_gpu.va_addr };
        try dev.dispatchSync(kern, .{ 64, 1, 1 }, .{ 64, 1, 1 }, std.mem.asBytes(&push), true);
        for (0..64) |idx| {
            try testing.expectEqual((@as(u32, @intCast(idx + 1)) + 7) * 2, data[idx]);
        }
    }
    {
        // (c) Uniform-address global load (`idx_p[group_id_y]`) promoted via `v_readfirstlane_b32`.
        var f = Func.init("live_uniform_load", gpu_target);
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const bb_then = try f.addBlock(gpa);
        const bb_merge = try f.addBlock(gpa);
        const p_res = try f.addBlockParam(gpa, bb_merge, .i32);

        const idx_p = try f.appendInst(gpa, bb0, .gpu_push_const, .ptr, .{ .gpu_push_const = 0 });
        const out_p = try f.appendInst(gpa, bb0, .gpu_push_const, .ptr, .{ .gpu_push_const = 8 });
        const wg_y = try f.appendInst(gpa, bb0, .gpu_builtin, .i32, .{ .gpu_builtin = .group_id_y });
        const tid = try f.appendInst(gpa, bb0, .gpu_builtin, .i32, .{ .gpu_builtin = .local_id_x });
        const c2_64 = try f.appendInst(gpa, bb0, .iconst, .i64, .{ .imm64 = 2 });
        const wgy64 = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = wg_y } });
        const idx_off = try f.appendInst(gpa, bb0, .shl, .i64, .{ .bin = .{ .a = wgy64, .b = c2_64 } });
        const idx_ptr = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = idx_p, .b = idx_off } });
        const eid = try f.appendInst(gpa, bb0, .load, .i32, .{ .load = .{ .ptr = idx_ptr, .off = 0, .flags = globalMemFlags(4) } });
        const c0 = try f.appendInst(gpa, bb0, .iconst, .i32, .{ .imm64 = 0 });
        const cond = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = eid, .b = c0 } });
        _ = try f.addBrIf(gpa, bb0, cond, bb_then, &.{}, bb_merge, &.{c0});

        const c100 = try f.appendInst(gpa, bb_then, .iconst, .i32, .{ .imm64 = 100 });
        const prod = try f.appendInst(gpa, bb_then, .mul, .i32, .{ .bin = .{ .a = eid, .b = c100 } });
        const sum = try f.appendInst(gpa, bb_then, .add, .i32, .{ .bin = .{ .a = prod, .b = tid } });
        _ = try f.addJmp(gpa, bb_then, bb_merge, &.{sum});

        const c64 = try f.appendInst(gpa, bb_merge, .iconst, .i32, .{ .imm64 = 64 });
        const row = try f.appendInst(gpa, bb_merge, .mul, .i32, .{ .bin = .{ .a = wg_y, .b = c64 } });
        const dst_idx = try f.appendInst(gpa, bb_merge, .add, .i32, .{ .bin = .{ .a = row, .b = tid } });
        const dst64 = try f.appendInst(gpa, bb_merge, .zext, .i64, .{ .un = .{ .a = dst_idx } });
        const dst_off = try f.appendInst(gpa, bb_merge, .shl, .i64, .{ .bin = .{ .a = dst64, .b = c2_64 } });
        const dst_ptr = try f.appendInst(gpa, bb_merge, .ptr_add, .ptr, .{ .bin = .{ .a = out_p, .b = dst_off } });
        _ = try f.appendInst(gpa, bb_merge, .store, .void, .{ .store = .{ .ptr = dst_ptr, .val = p_res, .off = 0, .flags = globalMemFlags(4) } });
        _ = try f.addRet(gpa, bb_merge, &.{});
        try verify_mod.verify(gpa, &f);

        var compiled = try emit_amdgcn.emitHsacoWithStats(gpa, &f, .{
            .workgroup_size = .{ 64, 1, 1 },
            .push_const_size = 16,
            .entry_name = "live_uniform_load",
        });
        defer compiled.deinit(gpa);
        try live_mods.append(gpa, try dev.loadHsaco(compiled.hsaco));
        const kern = try live_mods.items[live_mods.items.len - 1].getKernel("live_uniform_load");

        var idx_gpu = try dev.allocGtt(4 * 4);
        defer dev.freeBuffer(&idx_gpu);
        var out_gpu = try dev.allocGtt(4 * 64 * 4);
        defer dev.freeBuffer(&out_gpu);
        const idx_host: [*]u32 = @ptrFromInt(@as(usize, @intCast(idx_gpu.cpu_addr)));
        const out_host: [*]u32 = @ptrFromInt(@as(usize, @intCast(out_gpu.cpu_addr)));
        idx_host[0] = 3;
        idx_host[1] = 0;
        idx_host[2] = 7;
        idx_host[3] = 0;
        @memset(out_host[0 .. 4 * 64], 0xdeadbeef);
        const Push = extern struct { idx_p: u64, out_p: u64 };
        const push: Push = .{ .idx_p = idx_gpu.va_addr, .out_p = out_gpu.va_addr };
        try dev.dispatchSync(kern, .{ 64, 4, 1 }, .{ 64, 1, 1 }, std.mem.asBytes(&push), true);
        for (0..4) |y| {
            for (0..64) |lane| {
                const expected: u32 = if (idx_host[y] == 0) 0 else idx_host[y] * 100 + @as(u32, @intCast(lane));
                try testing.expectEqual(expected, out_host[y * 64 + lane]);
            }
        }
        std.debug.print("[AMDGCN LIVE] phase3a (hoist vmcnt(N), store-load alias, uniform-load SGPR): OK\n", .{});
    }
    {
        // (d) Neon R1 Defect #1 reproducer: loop body computes `next_acc = acc + 1`, then
        // conditionally takes a backedge passing OLD `acc` (`i != 0`) vs `next_acc` (`i == 0`).
        // In-place coalescing MUST NOT overwrite `acc` before `bb_old` reads it!
        var f = Func.init("live_r1_backedge_old_hp", gpu_target);
        defer f.deinit(gpa);
        const bb_entry = try f.addBlock(gpa);
        const bb_hdr = try f.addBlock(gpa);
        const bb_body = try f.addBlock(gpa);
        const bb_new = try f.addBlock(gpa);
        const bb_old = try f.addBlock(gpa);
        const bb_exit = try f.addBlock(gpa);

        const p_acc = try f.addBlockParam(gpa, bb_hdr, .i32);
        const p_i = try f.addBlockParam(gpa, bb_hdr, .i32);
        const p_res = try f.addBlockParam(gpa, bb_exit, .i32);

        const out_p = try f.appendInst(gpa, bb_entry, .gpu_push_const, .ptr, .{ .gpu_push_const = 0 });
        const tid = try f.appendInst(gpa, bb_entry, .gpu_builtin, .i32, .{ .gpu_builtin = .local_id_x });
        const c0 = try f.appendInst(gpa, bb_entry, .iconst, .i32, .{ .imm64 = 0 });
        const c1 = try f.appendInst(gpa, bb_entry, .iconst, .i32, .{ .imm64 = 1 });
        const c4 = try f.appendInst(gpa, bb_entry, .iconst, .i32, .{ .imm64 = 4 });
        const c2_64 = try f.appendInst(gpa, bb_entry, .iconst, .i64, .{ .imm64 = 2 });
        // Uniform loop (`p_i = 0..4`) with VGPR accumulator `p_acc` initialized to `tid`.
        _ = try f.addJmp(gpa, bb_entry, bb_hdr, &.{ tid, c0 });

        const stay = try f.appendInst(gpa, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = p_i, .b = c4 } });
        _ = try f.addBrIf(gpa, bb_hdr, stay, bb_body, &.{}, bb_exit, &.{p_acc});

        const next_acc = try f.appendInst(gpa, bb_body, .add, .i32, .{ .bin = .{ .a = p_acc, .b = c1 } });
        const next_i = try f.appendInst(gpa, bb_body, .add, .i32, .{ .bin = .{ .a = p_i, .b = c1 } });
        const is_first = try f.appendInst(gpa, bb_body, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = p_i, .b = c0 } });
        _ = try f.addBrIf(gpa, bb_body, is_first, bb_new, &.{}, bb_old, &.{});

        // `bb_new` runs only on `i == 0` -> passes `next_acc` (`tid + 1`);
        // `bb_old` runs on `i = 1..3` -> passes OLD `p_acc` (must remain `tid + 1`, NOT `tid + 4`!).
        _ = try f.addJmp(gpa, bb_new, bb_hdr, &.{ next_acc, next_i });
        _ = try f.addJmp(gpa, bb_old, bb_hdr, &.{ p_acc, next_i });

        const tid64 = try f.appendInst(gpa, bb_exit, .zext, .i64, .{ .un = .{ .a = tid } });
        const off = try f.appendInst(gpa, bb_exit, .shl, .i64, .{ .bin = .{ .a = tid64, .b = c2_64 } });
        const dst_ptr = try f.appendInst(gpa, bb_exit, .ptr_add, .ptr, .{ .bin = .{ .a = out_p, .b = off } });
        _ = try f.appendInst(gpa, bb_exit, .store, .void, .{ .store = .{ .ptr = dst_ptr, .val = p_res, .off = 0, .flags = globalMemFlags(4) } });
        _ = try f.addRet(gpa, bb_exit, &.{});
        try verify_mod.verify(gpa, &f);

        var compiled = try emit_amdgcn.emitHsacoWithStats(gpa, &f, .{
            .workgroup_size = .{ 64, 1, 1 },
            .push_const_size = 8,
            .entry_name = "live_r1_backedge_old_hp",
        });
        defer compiled.deinit(gpa);
        try live_mods.append(gpa, try dev.loadHsaco(compiled.hsaco));
        const kern = try live_mods.items[live_mods.items.len - 1].getKernel("live_r1_backedge_old_hp");

        var out_gpu = try dev.allocGtt(64 * 4);
        defer dev.freeBuffer(&out_gpu);
        const out_h: [*]u32 = @ptrFromInt(@as(usize, @intCast(out_gpu.cpu_addr)));
        @memset(out_h[0..64], 0xdeadbeef);
        const Push = extern struct { op: u64 };
        const push: Push = .{ .op = out_gpu.va_addr };
        try dev.dispatchSync(kern, .{ 64, 1, 1 }, .{ 64, 1, 1 }, std.mem.asBytes(&push), true);
        for (0..64) |lane| {
            // Only `i == 0` increments `acc` (`tid -> tid + 1`); iterations 1..3 pass old `acc`.
            try testing.expectEqual(@as(u32, @intCast(lane)) + 1, out_h[lane]);
        }
        std.debug.print("[AMDGCN LIVE] r1_backedge_old_hp (Neon Defect #1): OK\n", .{});
    }
    {
        // (e) Neon R1 Defect #2 reproducer: bypass edge `bb_fast -> bb_exit(fast_val)` shares
        // `bb_exit` with loop `bb_hdr -> bb_exit(acc)` while `bb_pre` computes live temps before
        // entering the loop. Both `c == true` and `c == false` lanes must keep exact results.
        var f = Func.init("live_r1_bypass_exit", gpu_target);
        defer f.deinit(gpa);
        const bb_entry = try f.addBlock(gpa);
        const bb_fast = try f.addBlock(gpa);
        const bb_pre = try f.addBlock(gpa);
        const bb_hdr = try f.addBlock(gpa);
        const bb_body = try f.addBlock(gpa);
        const bb_exit = try f.addBlock(gpa);

        const p_acc = try f.addBlockParam(gpa, bb_hdr, .i32);
        const p_i = try f.addBlockParam(gpa, bb_hdr, .i32);
        const p_res = try f.addBlockParam(gpa, bb_exit, .i32);

        const out_p = try f.appendInst(gpa, bb_entry, .gpu_push_const, .ptr, .{ .gpu_push_const = 0 });
        const tid = try f.appendInst(gpa, bb_entry, .gpu_builtin, .i32, .{ .gpu_builtin = .local_id_x });
        const c0 = try f.appendInst(gpa, bb_entry, .iconst, .i32, .{ .imm64 = 0 });
        const c1 = try f.appendInst(gpa, bb_entry, .iconst, .i32, .{ .imm64 = 1 });
        const c5 = try f.appendInst(gpa, bb_entry, .iconst, .i32, .{ .imm64 = 5 });
        const c32 = try f.appendInst(gpa, bb_entry, .iconst, .i32, .{ .imm64 = 32 });
        const c1000 = try f.appendInst(gpa, bb_entry, .iconst, .i32, .{ .imm64 = 1000 });
        const c2_64 = try f.appendInst(gpa, bb_entry, .iconst, .i64, .{ .imm64 = 2 });
        const take_fast = try f.appendInst(gpa, bb_entry, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = tid, .b = c32 } });
        _ = try f.addBrIf(gpa, bb_entry, take_fast, bb_fast, &.{}, bb_pre, &.{});

        const fast_val = try f.appendInst(gpa, bb_fast, .add, .i32, .{ .bin = .{ .a = tid, .b = c1000 } });
        _ = try f.addJmp(gpa, bb_fast, bb_exit, &.{fast_val});

        // `bb_pre` computes multiple temps before initializing loop header params.
        const t1 = try f.appendInst(gpa, bb_pre, .add, .i32, .{ .bin = .{ .a = tid, .b = c5 } });
        const t2 = try f.appendInst(gpa, bb_pre, .mul, .i32, .{ .bin = .{ .a = t1, .b = c5 } });
        const t3 = try f.appendInst(gpa, bb_pre, .bit_xor, .i32, .{ .bin = .{ .a = t2, .b = tid } });
        const init_acc = try f.appendInst(gpa, bb_pre, .add, .i32, .{ .bin = .{ .a = t3, .b = c1 } });
        _ = try f.addJmp(gpa, bb_pre, bb_hdr, &.{ init_acc, c0 });

        const stay = try f.appendInst(gpa, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = p_i, .b = c5 } });
        _ = try f.addBrIf(gpa, bb_hdr, stay, bb_body, &.{}, bb_exit, &.{p_acc});

        const next_acc = try f.appendInst(gpa, bb_body, .add, .i32, .{ .bin = .{ .a = p_acc, .b = tid } });
        const next_i = try f.appendInst(gpa, bb_body, .add, .i32, .{ .bin = .{ .a = p_i, .b = c1 } });
        _ = try f.addJmp(gpa, bb_body, bb_hdr, &.{ next_acc, next_i });

        const tid64 = try f.appendInst(gpa, bb_exit, .zext, .i64, .{ .un = .{ .a = tid } });
        const off = try f.appendInst(gpa, bb_exit, .shl, .i64, .{ .bin = .{ .a = tid64, .b = c2_64 } });
        const dst_ptr = try f.appendInst(gpa, bb_exit, .ptr_add, .ptr, .{ .bin = .{ .a = out_p, .b = off } });
        _ = try f.appendInst(gpa, bb_exit, .store, .void, .{ .store = .{ .ptr = dst_ptr, .val = p_res, .off = 0, .flags = globalMemFlags(4) } });
        _ = try f.addRet(gpa, bb_exit, &.{});
        try verify_mod.verify(gpa, &f);

        var compiled = try emit_amdgcn.emitHsacoWithStats(gpa, &f, .{
            .workgroup_size = .{ 64, 1, 1 },
            .push_const_size = 8,
            .entry_name = "live_r1_bypass_exit",
        });
        defer compiled.deinit(gpa);
        try live_mods.append(gpa, try dev.loadHsaco(compiled.hsaco));
        const kern = try live_mods.items[live_mods.items.len - 1].getKernel("live_r1_bypass_exit");

        var out_gpu = try dev.allocGtt(64 * 4);
        defer dev.freeBuffer(&out_gpu);
        const out_h: [*]u32 = @ptrFromInt(@as(usize, @intCast(out_gpu.cpu_addr)));
        @memset(out_h[0..64], 0xdeadbeef);
        const Push = extern struct { op: u64 };
        const push: Push = .{ .op = out_gpu.va_addr };
        try dev.dispatchSync(kern, .{ 64, 1, 1 }, .{ 64, 1, 1 }, std.mem.asBytes(&push), true);
        for (0..64) |lane| {
            const t: u32 = @intCast(lane);
            const expected: u32 = if (t < 32)
                t +% 1000
            else blk: {
                const init_v = (((t +% 5) *% 5) ^ t) +% 1;
                break :blk init_v +% 5 *% t;
            };
            try testing.expectEqual(expected, out_h[lane]);
        }
        std.debug.print("[AMDGCN LIVE] r1_bypass_exit (Neon Defect #2): OK\n", .{});
    }

    // --- 18. Phase 3B live fusions (v_bfe_u32, v_mac/v_mad_f32, saddr+imm13, LDS offset) ---
    {
        var f = try buildPhase3bFusionsIr(gpa);
        defer f.deinit(gpa);
        var compiled = try emit_amdgcn.emitHsacoWithStats(gpa, &f, .{
            .workgroup_size = .{ 64, 1, 1 },
            .push_const_size = 24,
            .entry_name = "phase3b_fusions",
        });
        defer compiled.deinit(gpa);

        const mod = try dev.loadHsaco(compiled.hsaco);
        try live_mods.append(gpa, mod);
        const kern = try live_mods.items[live_mods.items.len - 1].getKernel("phase3b_fusions");

        const pages = try mmapHostPages(4096);
        defer munmapHostPages(pages);
        @memset(pages, 0);
        var gpu_buf = try dev.registerUserPtr(pages);
        defer dev.freeBuffer(&gpu_buf);

        const words_s: []u32 = @as([*]u32, @ptrCast(@alignCast(pages.ptr)))[0..64];
        const x_s: []f32 = @as([*]f32, @ptrCast(@alignCast(pages.ptr + 256)))[0..256];
        const out_s: []f32 = @as([*]f32, @ptrCast(@alignCast(pages.ptr + 1536)))[0..64];

        for (0..64) |t| {
            words_s[t] = @as(u32, @intCast(t)) *% 0x1357_9bdf +% 0x2468_ace1;
            for (0..4) |j| {
                x_s[t * 4 + j] = @as(f32, @floatFromInt(@as(i32, @intCast(t * 4 + j)) - 120)) * 0.25;
            }
        }
        const Args = extern struct { w: u64, x: u64, o: u64 };
        const args: Args = .{
            .w = gpu_buf.va_addr,
            .x = gpu_buf.va_addr + 256,
            .o = gpu_buf.va_addr + 1536,
        };
        try dev.dispatchSync(kern, .{ 64, 1, 1 }, .{ 64, 1, 1 }, std.mem.asBytes(&args), false);

        var init_vals: [64]f32 = undefined;
        for (0..64) |t| {
            const w = words_s[t];
            const b1 = (w >> 4) & 0xf;
            const b2 = (w >> 20) & 0x7f;
            const s12 = w >> 12;
            const btot = b1 +% b2 +% (s12 +% (s12 & 0xf));
            const bf: f32 = @floatFromInt(btot);
            const x0 = x_s[t * 4 + 0];
            const x1 = x_s[t * 4 + 1];
            const x2 = x_s[t * 4 + 2];
            const x3 = x_s[t * 4 + 3];
            init_vals[t] = (x0 * x1 - x2) + (x3 - x0 * bf);
        }
        for (0..64) |t| {
            var acc = init_vals[t ^ 1];
            const x0 = x_s[t * 4 + 0];
            for (0..4) |iter| {
                acc += x0 * @as(f32, @floatFromInt(iter));
            }
            try testing.expectEqual(@as(u32, @bitCast(acc)), @as(u32, @bitCast(out_s[t])));
        }
        std.debug.print("[AMDGCN LIVE] phase3b_fusions (bfe/mac/mad/saddr/imm13/ds256, vgpr={d}, bit-exact): OK\n", .{compiled.vgpr_count});
    }

    try runZestH002LiveTests(gpa, &dev, &live_mods);
}

test "emit_amdgcn trace instructions match llvm-mc gfx90c bit-for-bit" {
    const enc = emit_amdgcn.enc;
    // All expected words verified directly via `llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx90c -show-encoding`.
    try testing.expectEqual([2]u32{ 0xc0941600, 0x00000000 }, enc.smemMemRealTime(88));
    try testing.expectEqual(@as(u32, 0xb8daf804), enc.sopk(enc.Sopk.getreg_b32, 90, enc.hwreg_hw_id));
    try testing.expectEqual(@as(u32, 0xbf128054), enc.sopc(enc.Sopc.eq_u64, 84, @intCast(enc.src_zero)));
    try testing.expectEqual([2]u32{ 0xc04b142a, 0x00000010 }, enc.smemStore(enc.Smem.store_dwordx4, 80, 84, 0x10, true));
    try testing.expectEqual([2]u32{ 0xc04a142a, 0x00000000 }, enc.smemStore(enc.Smem.store_dwordx4, 80, 84, 0x00, false));
    try testing.expectEqual([2]u32{ 0xc0840000, 0x00000000 }, enc.smemNoArg(enc.Smem.dcache_wb));
    try testing.expectEqual([2]u32{ 0xdc7d8010, 0x00540402 }, enc.globalStoreGlc(enc.Global.store_dwordx4, 2, 4, 84, 16, true));
    try testing.expectEqual([2]u32{ 0xdc7c8010, 0x00540402 }, enc.globalStoreGlc(enc.Global.store_dwordx4, 2, 4, 84, 16, false));
    try testing.expectEqual(@as(u32, 0x7eb60500), enc.vop1ReadFirstLane(91, 0));
    try testing.expectEqual(@as(u32, 0xbf800000), enc.sopp(enc.Sopp.nop, 0));
}

test "emit_amdgcn trace epilogue emits s_nop 0 immediately after global_store_dwordx4 (GFX9 WAR hazard)" {
    const gpa = testing.allocator;
    var f = Func.init("trace_war_nop", gpu_target);
    defer f.deinit(gpa);
    const bb0 = try f.addBlock(gpa);
    const out_p = try f.appendInst(gpa, bb0, .gpu_push_const, .ptr, .{ .gpu_push_const = 0 });
    const gid = try f.appendInst(gpa, bb0, .gpu_builtin, .i32, .{ .gpu_builtin = .global_id_x });
    _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = out_p, .val = gid, .off = 0, .flags = globalMemFlags(4) } });
    _ = try f.addRet(gpa, bb0, &.{});
    try verify_mod.verify(gpa, &f);

    var compiled = try emit_amdgcn.emitHsacoWithStats(gpa, &f, .{
        .workgroup_size = .{ 64, 1, 1 },
        .push_const_size = 8,
        .entry_name = "trace_war_nop",
        .trace_waves = true,
    });
    defer compiled.deinit(gpa);

    // `.text` resides at fixed offset `0x200` with byte length `compiled.code_bytes`.
    const text_off: usize = 0x200;
    const text_bytes = compiled.hsaco[text_off .. text_off + compiled.code_bytes];
    const n_words = text_bytes.len / 4;
    const st_hi_word0 = emit_amdgcn.enc.globalStoreGlc(emit_amdgcn.enc.Global.store_dwordx4, 0, 0, 0, 16, true)[0];
    try testing.expectEqual(@as(u32, 0xdc7d8010), st_hi_word0);

    var found_st_hi = false;
    var i: usize = 0;
    while (i + 2 < n_words) : (i += 1) {
        const w = std.mem.readInt(u32, text_bytes[i * 4 ..][0..4], .little);
        if (w == st_hi_word0) {
            const next_inst = std.mem.readInt(u32, text_bytes[(i + 2) * 4 ..][0..4], .little);
            try testing.expectEqual(@as(u32, 0xbf800000), next_inst); // `s_nop 0`
            found_st_hi = true;
            break;
        }
    }
    try testing.expect(found_st_hi);
}

test "emit_amdgcn rejects 2D and 3D workgroups when trace_waves is enabled" {
    const gpa = testing.allocator;
    var f = Func.init("trace_2d_wg_reject", gpu_target);
    defer f.deinit(gpa);
    const bb0 = try f.addBlock(gpa);
    _ = try f.addRet(gpa, bb0, &.{});
    try verify_mod.verify(gpa, &f);

    var why: ?[]const u8 = null;
    try testing.expectError(error.Unsupported, emit_amdgcn.emitHsacoWithStats(gpa, &f, .{
        .workgroup_size = .{ 16, 8, 1 },
        .push_const_size = 8,
        .entry_name = "trace_2d_wg_reject",
        .trace_waves = true,
        .why_out = &why,
    }));
    try testing.expect(why != null);

    why = null;
    try testing.expectError(error.Unsupported, emit_amdgcn.emitHsacoWithStats(gpa, &f, .{
        .workgroup_size = .{ 16, 1, 2 },
        .push_const_size = 8,
        .entry_name = "trace_2d_wg_reject",
        .trace_waves = true,
        .why_out = &why,
    }));
    try testing.expect(why != null);
}

test "emit_amdgcn hoists independent global_loads and emits deferred s_waitcnt vmcnt(N>0)" {
    const gpa = testing.allocator;
    var f = Func.init("hoist_vmcnt_n", gpu_target);
    defer f.deinit(gpa);
    const bb0 = try f.addBlock(gpa);
    const x_p = try f.appendInst(gpa, bb0, .gpu_push_const, .ptr, .{ .gpu_push_const = 0 });
    const out_p = try f.appendInst(gpa, bb0, .gpu_push_const, .ptr, .{ .gpu_push_const = 8 });
    const tid = try f.appendInst(gpa, bb0, .gpu_builtin, .i32, .{ .gpu_builtin = .global_id_x });
    const c4 = try f.appendInst(gpa, bb0, .iconst, .i32, .{ .imm64 = 4 });
    const base_idx = try f.appendInst(gpa, bb0, .mul, .i32, .{ .bin = .{ .a = tid, .b = c4 } });
    const c2_64 = try f.appendInst(gpa, bb0, .iconst, .i64, .{ .imm64 = 2 });

    // Interleaved `load x[j]; sum += x[j]` pattern (exact structure of Q4 GEMV x_sum).
    var acc = try f.appendInst(gpa, bb0, .fconst, .f32, .{ .imm64 = 0 });
    for (0..4) |j| {
        const cj = try f.appendInst(gpa, bb0, .iconst, .i32, .{ .imm64 = @intCast(j) });
        const idx = try f.appendInst(gpa, bb0, .add, .i32, .{ .bin = .{ .a = base_idx, .b = cj } });
        const idx64 = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = idx } });
        const off = try f.appendInst(gpa, bb0, .shl, .i64, .{ .bin = .{ .a = idx64, .b = c2_64 } });
        const ptr = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = x_p, .b = off } });
        const v = try f.appendInst(gpa, bb0, .load, .f32, .{ .load = .{ .ptr = ptr, .off = 0, .flags = globalMemFlags(4) } });
        acc = try f.appendInst(gpa, bb0, .fadd, .f32, .{ .bin = .{ .a = acc, .b = v } });
    }
    const tid64 = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = tid } });
    const out_off = try f.appendInst(gpa, bb0, .shl, .i64, .{ .bin = .{ .a = tid64, .b = c2_64 } });
    const dst_ptr = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = out_p, .b = out_off } });
    _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = dst_ptr, .val = acc, .off = 0, .flags = globalMemFlags(4) } });
    _ = try f.addRet(gpa, bb0, &.{});
    try verify_mod.verify(gpa, &f);

    var compiled = try emit_amdgcn.emitHsacoWithStats(gpa, &f, .{
        .workgroup_size = .{ 64, 1, 1 },
        .push_const_size = 16,
        .entry_name = "hoist_vmcnt_n",
    });
    defer compiled.deinit(gpa);

    const enc = emit_amdgcn.enc;
    const text = compiled.hsaco[0x200 .. 0x200 + compiled.code_bytes];
    const n_words = text.len / 4;
    var wait_vmcnt_nonzero: usize = 0;
    var wait_vmcnt_zero: usize = 0;
    var i: usize = 0;
    while (i < n_words) : (i += 1) {
        const w = std.mem.readInt(u32, text[i * 4 ..][0..4], .little);
        if ((w >> 16) == ((@as(u32, 0b101111111) << 7) | @as(u32, enc.Sopp.waitcnt))) {
            const vmcnt: u6 = @intCast(((w >> 14) & 0x3) << 4 | (w & 0xf));
            if (vmcnt == 0) wait_vmcnt_zero += 1 else if (vmcnt < 63) wait_vmcnt_nonzero += 1;
        }
    }
    // All 4 loads hoisted back-to-back -> must emit deferred `vmcnt(3)`, `vmcnt(2)`, `vmcnt(1)`!
    try testing.expect(wait_vmcnt_nonzero >= 3);
    try testing.expect(wait_vmcnt_zero <= 2);
}

test "emit_amdgcn respects store-load aliasing and mixes store+load with safe vmcnt(0)" {
    const gpa = testing.allocator;
    var f = Func.init("store_alias_safety", gpu_target);
    defer f.deinit(gpa);
    const bb0 = try f.addBlock(gpa);
    const buf_p = try f.appendInst(gpa, bb0, .gpu_push_const, .ptr, .{ .gpu_push_const = 0 });
    const tid = try f.appendInst(gpa, bb0, .gpu_builtin, .i32, .{ .gpu_builtin = .global_id_x });
    const c2_64 = try f.appendInst(gpa, bb0, .iconst, .i64, .{ .imm64 = 2 });
    const tid64 = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = tid } });
    const off = try f.appendInst(gpa, bb0, .shl, .i64, .{ .bin = .{ .a = tid64, .b = c2_64 } });
    const ptr = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = buf_p, .b = off } });

    // Load original value, store `v + 7`, then reload same address and store `v2 * 2`.
    // Load hoisting MUST NOT cross the intervening store!
    const v0 = try f.appendInst(gpa, bb0, .load, .i32, .{ .load = .{ .ptr = ptr, .off = 0, .flags = globalMemFlags(4) } });
    const c7 = try f.appendInst(gpa, bb0, .iconst, .i32, .{ .imm64 = 7 });
    const v1 = try f.appendInst(gpa, bb0, .add, .i32, .{ .bin = .{ .a = v0, .b = c7 } });
    _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = ptr, .val = v1, .off = 0, .flags = globalMemFlags(4) } });
    const v2 = try f.appendInst(gpa, bb0, .load, .i32, .{ .load = .{ .ptr = ptr, .off = 0, .flags = globalMemFlags(4) } });
    const v3 = try f.appendInst(gpa, bb0, .add, .i32, .{ .bin = .{ .a = v2, .b = v2 } });
    _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = ptr, .val = v3, .off = 0, .flags = globalMemFlags(4) } });
    _ = try f.addRet(gpa, bb0, &.{});
    try verify_mod.verify(gpa, &f);

    var compiled = try emit_amdgcn.emitHsacoWithStats(gpa, &f, .{
        .workgroup_size = .{ 64, 1, 1 },
        .push_const_size = 8,
        .entry_name = "store_alias_safety",
    });
    defer compiled.deinit(gpa);

    // Verify `global_load` -> `global_store` -> `global_load` emits `vmcnt(0)` before the second load
    // (never hoisting the second load across the store).
    const enc = emit_amdgcn.enc;
    const text = compiled.hsaco[0x200 .. 0x200 + compiled.code_bytes];
    var seen_store = false;
    var wait0_after_store = false;
    var load_after_store = false;
    var i: usize = 0;
    while (i < text.len / 4) : (i += 1) {
        const w = std.mem.readInt(u32, text[i * 4 ..][0..4], .little);
        if ((w >> 26) == 0b110111 and ((w >> 18) & 0xff) == enc.Global.store_dword) {
            seen_store = true;
            i += 1;
        } else if (seen_store and !load_after_store and w == enc.sopp(enc.Sopp.waitcnt, enc.waitcntImm(0, 7, 0xf))) {
            wait0_after_store = true;
        } else if (seen_store and (w >> 26) == 0b110111 and ((w >> 18) & 0xff) == enc.Global.load_dword) {
            load_after_store = true;
            i += 1;
        }
    }
    try testing.expect(seen_store);
    try testing.expect(wait0_after_store);
    try testing.expect(load_after_store);
}

test "emit_amdgcn promotes uniform-address global load to SGPR and executes live on /dev/kfd" {
    const gpa = testing.allocator;
    var f = Func.init("uniform_load_branch", gpu_target);
    defer f.deinit(gpa);
    const bb0 = try f.addBlock(gpa);
    const bb_then = try f.addBlock(gpa);
    const bb_merge = try f.addBlock(gpa);
    const p_res = try f.addBlockParam(gpa, bb_merge, .i32);

    const idx_p = try f.appendInst(gpa, bb0, .gpu_push_const, .ptr, .{ .gpu_push_const = 0 });
    const out_p = try f.appendInst(gpa, bb0, .gpu_push_const, .ptr, .{ .gpu_push_const = 8 });
    const wg_y = try f.appendInst(gpa, bb0, .gpu_builtin, .i32, .{ .gpu_builtin = .group_id_y });
    const tid = try f.appendInst(gpa, bb0, .gpu_builtin, .i32, .{ .gpu_builtin = .local_id_x });
    const c2_64 = try f.appendInst(gpa, bb0, .iconst, .i64, .{ .imm64 = 2 });
    const wgy64 = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = wg_y } });
    const idx_off = try f.appendInst(gpa, bb0, .shl, .i64, .{ .bin = .{ .a = wgy64, .b = c2_64 } });
    const idx_ptr = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = idx_p, .b = idx_off } });
    // Uniform-address global load: `eid = idx_p[group_id_y]`.
    const eid = try f.appendInst(gpa, bb0, .load, .i32, .{ .load = .{ .ptr = idx_ptr, .off = 0, .flags = globalMemFlags(4) } });
    const c0 = try f.appendInst(gpa, bb0, .iconst, .i32, .{ .imm64 = 0 });
    const cond = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = eid, .b = c0 } });
    _ = try f.addBrIf(gpa, bb0, cond, bb_then, &.{}, bb_merge, &.{c0});

    const c100 = try f.appendInst(gpa, bb_then, .iconst, .i32, .{ .imm64 = 100 });
    const prod = try f.appendInst(gpa, bb_then, .mul, .i32, .{ .bin = .{ .a = eid, .b = c100 } });
    const sum = try f.appendInst(gpa, bb_then, .add, .i32, .{ .bin = .{ .a = prod, .b = tid } });
    _ = try f.addJmp(gpa, bb_then, bb_merge, &.{sum});

    const c64 = try f.appendInst(gpa, bb_merge, .iconst, .i32, .{ .imm64 = 64 });
    const row = try f.appendInst(gpa, bb_merge, .mul, .i32, .{ .bin = .{ .a = wg_y, .b = c64 } });
    const dst_idx = try f.appendInst(gpa, bb_merge, .add, .i32, .{ .bin = .{ .a = row, .b = tid } });
    const dst64 = try f.appendInst(gpa, bb_merge, .zext, .i64, .{ .un = .{ .a = dst_idx } });
    const dst_off = try f.appendInst(gpa, bb_merge, .shl, .i64, .{ .bin = .{ .a = dst64, .b = c2_64 } });
    const dst_ptr = try f.appendInst(gpa, bb_merge, .ptr_add, .ptr, .{ .bin = .{ .a = out_p, .b = dst_off } });
    _ = try f.appendInst(gpa, bb_merge, .store, .void, .{ .store = .{ .ptr = dst_ptr, .val = p_res, .off = 0, .flags = globalMemFlags(4) } });
    _ = try f.addRet(gpa, bb_merge, &.{});
    try verify_mod.verify(gpa, &f);

    var compiled = try emit_amdgcn.emitHsacoWithStats(gpa, &f, .{
        .workgroup_size = .{ 64, 1, 1 },
        .push_const_size = 16,
        .entry_name = "uniform_load_branch",
    });
    defer compiled.deinit(gpa);

    // Must contain `v_readfirstlane_b32` (opcode bits `0111111_xxxxxxx_00000010_xxxxxxxxx`).
    const text = compiled.hsaco[0x200 .. 0x200 + compiled.code_bytes];
    var found_readfirstlane = false;
    var i: usize = 0;
    while (i < text.len / 4) : (i += 1) {
        const w = std.mem.readInt(u32, text[i * 4 ..][0..4], .little);
        if (((w >> 25) == 0b0111111) and (((w >> 9) & 0xff) == 0x02)) {
            found_readfirstlane = true;
            break;
        }
    }
    try testing.expect(found_readfirstlane);
}

test "emit_amdgcn Phase 3B golden llvm-mc encodings (mac_f32, mad_f32, bfe_u32, addc_co_u32, global saddr+offset)" {
    const enc = emit_amdgcn.enc;

    // Verified verbatim against `llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx90c -show-encoding`.
    try testing.expectEqual(@as(u32, 0x2c06_0b04), enc.vop2(enc.Vop2.mac_f32, 3, enc.vgpr(4), 5));
    try testing.expectEqual(@as(u32, 0x2c06_0a0a), enc.vop2(enc.Vop2.mac_f32, 3, enc.sgpr(10), 5));
    try testing.expectEqual(@as(u32, 0x3230_342e), enc.vop2(enc.Vop2.add_co_u32, 24, enc.sgpr(46), 26));
    try testing.expectEqual(@as(u32, 0x3832_3715), enc.vop2(enc.Vop2.addc_co_u32, 25, enc.vgpr(21), 27));

    try testing.expectEqual(
        [2]u32{ 0xd1c1_0003, 0x041a_0b04 },
        enc.vop3a(enc.Vop3.mad_f32, 3, enc.vgpr(4), enc.vgpr(5), enc.vgpr(6)),
    );
    try testing.expectEqual(
        [2]u32{ 0xd1c1_0003, 0x841a_0b04 },
        enc.vop3aNeg(enc.Vop3.mad_f32, 3, enc.vgpr(4), enc.vgpr(5), enc.vgpr(6), 0b100),
    );
    try testing.expectEqual(
        [2]u32{ 0xd1c8_001d, 0x0211_0915 },
        enc.vop3a(enc.Vop3.bfe_u32, 29, enc.vgpr(21), enc.inlineConst(4).?, enc.inlineConst(4).?),
    );

    try testing.expectEqual(
        [2]u32{ 0xdc50_8004, 0x030a_0004 },
        enc.globalLoad(enc.Global.load_dword, 3, 4, 10, 4),
    );
    try testing.expectEqual(
        [2]u32{ 0xdc50_9ffc, 0x030a_0004 },
        enc.globalLoad(enc.Global.load_dword, 3, 4, 10, -4),
    );
    try testing.expectEqual(
        [2]u32{ 0xdc70_8008, 0x000a_0504 },
        enc.globalStore(enc.Global.store_dword, 4, 5, 10, 8),
    );
}

fn buildPhase3bFusionsIr(gpa: std.mem.Allocator) !Func {
    var f = Func.init("phase3b_fusions", gpu_target);
    errdefer f.deinit(gpa);
    const slot0 = try f.addGpuSharedSlot(gpa, .{ .elem_ty = .f32, .len = 64, .alignment = 4 }); // bytes [0..256)
    _ = slot0;
    const slot1 = try f.addGpuSharedSlot(gpa, .{ .elem_ty = .f32, .len = 64, .alignment = 4 }); // bytes [256..512)

    const bb0 = try f.addBlock(gpa);
    const bb_hdr = try f.addBlock(gpa);
    const p_i = try f.addBlockParam(gpa, bb_hdr, .i32);
    const p_acc = try f.addBlockParam(gpa, bb_hdr, .f32);
    const bb_body = try f.addBlock(gpa);
    const bb_exit = try f.addBlock(gpa);
    const p_exit_acc = try f.addBlockParam(gpa, bb_exit, .f32);

    const words_p = try f.appendInst(gpa, bb0, .gpu_push_const, .ptr, .{ .gpu_push_const = 0 });
    const x_p = try f.appendInst(gpa, bb0, .gpu_push_const, .ptr, .{ .gpu_push_const = 8 });
    const out_p = try f.appendInst(gpa, bb0, .gpu_push_const, .ptr, .{ .gpu_push_const = 16 });
    const tid = try f.appendInst(gpa, bb0, .gpu_builtin, .i32, .{ .gpu_builtin = .local_id_x });
    const c2_64 = try f.appendInst(gpa, bb0, .iconst, .i64, .{ .imm64 = 2 });

    // `words[tid]` via `local_id_x` -> `saddr` mode (`knownLeadingZeros32 >= 22`)!
    const tid64 = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = tid } });
    const w_off = try f.appendInst(gpa, bb0, .shl, .i64, .{ .bin = .{ .a = tid64, .b = c2_64 } });
    const w_ptr = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = words_p, .b = w_off } });
    const word = try f.appendInst(gpa, bb0, .load, .i32, .{ .load = .{ .ptr = w_ptr, .off = 0, .flags = globalMemFlags(4) } });

    // Fused `v_bfe_u32`: `(word >> 4) & 0xf` and `(word >> 20) & 0x7f`.
    const c4 = try f.appendInst(gpa, bb0, .iconst, .i32, .{ .imm64 = 4 });
    const c15 = try f.appendInst(gpa, bb0, .iconst, .i32, .{ .imm64 = 15 });
    const sh4 = try f.appendInst(gpa, bb0, .shr_u, .i32, .{ .bin = .{ .a = word, .b = c4 } });
    const nib1 = try f.appendInst(gpa, bb0, .bit_and, .i32, .{ .bin = .{ .a = sh4, .b = c15 } });
    const c20 = try f.appendInst(gpa, bb0, .iconst, .i32, .{ .imm64 = 20 });
    const c127 = try f.appendInst(gpa, bb0, .iconst, .i32, .{ .imm64 = 127 });
    const sh20 = try f.appendInst(gpa, bb0, .shr_u, .i32, .{ .bin = .{ .a = word, .b = c20 } });
    const fld2 = try f.appendInst(gpa, bb0, .bit_and, .i32, .{ .bin = .{ .a = sh20, .b = c127 } });

    // Unfused multi-use `shr_u`: `sh12` used twice (must NOT fuse).
    const c12 = try f.appendInst(gpa, bb0, .iconst, .i32, .{ .imm64 = 12 });
    const sh12 = try f.appendInst(gpa, bb0, .shr_u, .i32, .{ .bin = .{ .a = word, .b = c12 } });
    const m1 = try f.appendInst(gpa, bb0, .bit_and, .i32, .{ .bin = .{ .a = sh12, .b = c15 } });
    const m2 = try f.appendInst(gpa, bb0, .add, .i32, .{ .bin = .{ .a = sh12, .b = m1 } });

    const bfe_sum = try f.appendInst(gpa, bb0, .add, .i32, .{ .bin = .{ .a = nib1, .b = fld2 } });
    const bfe_tot = try f.appendInst(gpa, bb0, .add, .i32, .{ .bin = .{ .a = bfe_sum, .b = m2 } });
    const bfe_f = try f.appendInst(gpa, bb0, .int_to_float_u, .f32, .{ .un = .{ .a = bfe_tot } });

    // Contiguous 4-float loads `x[(tid << 2) + 0..3]` -> `offset:0, 4, 8, 12` + `saddr`!
    const c2_32 = try f.appendInst(gpa, bb0, .iconst, .i32, .{ .imm64 = 2 });
    const x_base = try f.appendInst(gpa, bb0, .shl, .i32, .{ .bin = .{ .a = tid, .b = c2_32 } });
    var xv: [4]ir.InstId = undefined;
    for (0..4) |j| {
        const cj = try f.appendInst(gpa, bb0, .iconst, .i32, .{ .imm64 = @intCast(j) });
        const xi = try f.appendInst(gpa, bb0, .add, .i32, .{ .bin = .{ .a = x_base, .b = cj } });
        const xi64 = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = xi } });
        const xoff = try f.appendInst(gpa, bb0, .shl, .i64, .{ .bin = .{ .a = xi64, .b = c2_64 } });
        const xp = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = x_p, .b = xoff } });
        xv[j] = try f.appendInst(gpa, bb0, .load, .f32, .{ .load = .{ .ptr = xp, .off = 0, .flags = globalMemFlags(4) } });
    }
    const p01 = try f.appendInst(gpa, bb0, .fmul, .f32, .{ .bin = .{ .a = xv[0], .b = xv[1] } });
    const d1 = try f.appendInst(gpa, bb0, .fsub, .f32, .{ .bin = .{ .a = p01, .b = xv[2] } });
    const p0b = try f.appendInst(gpa, bb0, .fmul, .f32, .{ .bin = .{ .a = xv[0], .b = bfe_f } });
    const d2 = try f.appendInst(gpa, bb0, .fsub, .f32, .{ .bin = .{ .a = xv[3], .b = p0b } });
    const init_acc = try f.appendInst(gpa, bb0, .fadd, .f32, .{ .bin = .{ .a = d1, .b = d2 } });

    // Store `init_acc` into `slot1[tid]` (`offset:256`), barrier, read back `slot1[tid ^ 1]`.
    const sh_flags = MemFlags{ .align_log2 = 2, .addr_space = .shared };
    const s1_base = try f.appendInst(gpa, bb0, .gpu_shared_ptr, .ptr, .{ .slot_off = .{ .slot = slot1, .off = 0 } });
    const st_z = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = tid } });
    const st_o = try f.appendInst(gpa, bb0, .shl, .i64, .{ .bin = .{ .a = st_z, .b = c2_64 } });
    const st_p = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = s1_base, .b = st_o } });
    _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = st_p, .val = init_acc, .off = 0, .flags = sh_flags } });
    _ = try f.appendInst(gpa, bb0, .gpu_barrier, .void, .{ .gpu_barrier = .workgroup });
    const c1_32 = try f.appendInst(gpa, bb0, .iconst, .i32, .{ .imm64 = 1 });
    const peer = try f.appendInst(gpa, bb0, .bit_xor, .i32, .{ .bin = .{ .a = tid, .b = c1_32 } });
    const ld_z = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = peer } });
    const ld_o = try f.appendInst(gpa, bb0, .shl, .i64, .{ .bin = .{ .a = ld_z, .b = c2_64 } });
    const ld_p = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = s1_base, .b = ld_o } });
    const peer_val = try f.appendInst(gpa, bb0, .load, .f32, .{ .load = .{ .ptr = ld_p, .off = 0, .flags = sh_flags } });

    const c0 = try f.appendInst(gpa, bb0, .iconst, .i32, .{ .imm64 = 0 });
    _ = try f.addJmp(gpa, bb0, bb_hdr, &.{ c0, peer_val });

    const cond = try f.appendInst(gpa, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = p_i, .b = c4 } });
    _ = try f.addBrIf(gpa, bb_hdr, cond, bb_body, &.{}, bb_exit, &.{p_acc});

    const fi = try f.appendInst(gpa, bb_body, .int_to_float_u, .f32, .{ .un = .{ .a = p_i } });
    const term = try f.appendInst(gpa, bb_body, .fmul, .f32, .{ .bin = .{ .a = xv[0], .b = fi } });
    const next_acc = try f.appendInst(gpa, bb_body, .fadd, .f32, .{ .bin = .{ .a = p_acc, .b = term } });
    const next_i = try f.appendInst(gpa, bb_body, .add, .i32, .{ .bin = .{ .a = p_i, .b = c1_32 } });
    _ = try f.addJmp(gpa, bb_body, bb_hdr, &.{ next_i, next_acc });

    const out_z = try f.appendInst(gpa, bb_exit, .zext, .i64, .{ .un = .{ .a = tid } });
    const out_o = try f.appendInst(gpa, bb_exit, .shl, .i64, .{ .bin = .{ .a = out_z, .b = c2_64 } });
    const out_ptr = try f.appendInst(gpa, bb_exit, .ptr_add, .ptr, .{ .bin = .{ .a = out_p, .b = out_o } });
    _ = try f.appendInst(gpa, bb_exit, .store, .void, .{ .store = .{ .ptr = out_ptr, .val = p_exit_acc, .off = 0, .flags = globalMemFlags(4) } });
    _ = try f.addRet(gpa, bb_exit, &.{});
    try verify_mod.verify(gpa, &f);
    return f;
}

test "emit_amdgcn Phase 3B fusions emit v_bfe_u32, v_mac/v_mad_f32, saddr+imm13, and LDS offset" {
    const gpa = testing.allocator;
    var f = try buildPhase3bFusionsIr(gpa);
    defer f.deinit(gpa);

    var compiled = try emit_amdgcn.emitHsacoWithStats(gpa, &f, .{
        .workgroup_size = .{ 64, 1, 1 },
        .push_const_size = 24,
        .entry_name = "phase3b_fusions",
    });
    defer compiled.deinit(gpa);

    const enc = emit_amdgcn.enc;
    const text = compiled.hsaco[0x200 .. 0x200 + compiled.code_bytes];
    var saw_bfe: usize = 0;
    var saw_mac: usize = 0;
    var saw_mad: usize = 0;
    var saw_saddr_load: usize = 0;
    var saw_off12_load: usize = 0;
    var saw_ds_off256: usize = 0;
    var wi: usize = 0;
    while (wi < text.len / 4) : (wi += 1) {
        const w0 = std.mem.readInt(u32, text[wi * 4 ..][0..4], .little);
        if ((w0 >> 25) == enc.Vop2.mac_f32) {
            saw_mac += 1;
        } else if ((w0 >> 26) == 0b110100) {
            const op10: u10 = @truncate((w0 >> 16) & 0x3ff);
            if (op10 == enc.Vop3.bfe_u32) saw_bfe += 1;
            if (op10 == enc.Vop3.mad_f32) saw_mad += 1;
            wi += 1;
        } else if ((w0 >> 26) == 0b110111 and wi + 1 < text.len / 4) {
            const w1 = std.mem.readInt(u32, text[(wi + 1) * 4 ..][0..4], .little);
            const gop: u8 = @truncate((w0 >> 18) & 0xff);
            const saddr: u7 = @truncate((w1 >> 16) & 0x7f);
            const off13: u13 = @truncate(w0 & 0x1fff);
            if (gop == enc.Global.load_dword and saddr != 0x7f) saw_saddr_load += 1;
            if (gop == enc.Global.load_dword and off13 == 12) saw_off12_load += 1;
            wi += 1;
        } else if ((w0 >> 26) == 0b110110) {
            const ds_off: u16 = @truncate(w0 & 0xffff);
            if (ds_off == 256) saw_ds_off256 += 1;
            wi += 1;
        }
    }
    try testing.expect(saw_bfe >= 2);
    try testing.expect(saw_mac >= 1);
    try testing.expect(saw_mad >= 2);
    try testing.expect(saw_saddr_load >= 1);
    try testing.expect(saw_off12_load >= 1);
    try testing.expect(saw_ds_off256 >= 2);
}

fn runZestH002LiveTests(
    gpa: std.mem.Allocator,
    dev: *kfd.KfdDevice,
    live_mods: *std.ArrayListUnmanaged(kfd.HsacoModule),
) !void {

    const n: u32 = 64;
    var out_buf = try dev.allocGtt(n * @sizeOf(u32));
    defer dev.freeBuffer(&out_buf);
    const out_u32: []u32 = @as([*]u32, @ptrFromInt(@as(usize, @intCast(out_buf.cpu_addr))))[0..n];

    // A. Divergent 2-exit loop with distinct exit block params AND a loop-defined escaped SSA value
    // whose defining block (`bb_body`) does not dominate the header's exit edge.
    {
        var f = Func.init("multi_exit_2way", gpu_target);
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const bb_hdr = try f.addBlock(gpa);
        const bb_body = try f.addBlock(gpa);
        const bb_exit_a = try f.addBlock(gpa);
        const bb_exit_b = try f.addBlock(gpa);
        const bb_done = try f.addBlock(gpa);

        const out_p = try f.appendInst(gpa, bb0, .gpu_push_const, .ptr, .{ .gpu_push_const = 0 });
        const tid = try f.appendInst(gpa, bb0, .gpu_builtin, .i32, .{ .gpu_builtin = .local_id_x });
        const c0 = try f.addIconst(gpa, bb0, .i32, 0);
        const c1 = try f.addIconst(gpa, bb0, .i32, 1);
        const c2 = try f.addIconst(gpa, bb0, .i32, 2);
        const c3 = try f.addIconst(gpa, bb0, .i32, 3);
        const c5 = try f.addIconst(gpa, bb0, .i32, 5);
        const c7 = try f.addIconst(gpa, bb0, .i32, 7);
        const c10 = try f.addIconst(gpa, bb0, .i32, 10);
        const c100 = try f.addIconst(gpa, bb0, .i32, 100);
        const c2_64 = try f.addIconst(gpa, bb0, .i64, 2);
        const tid_mod8 = try f.appendInst(gpa, bb0, .bit_and, .i32, .{ .bin = .{ .a = tid, .b = c7 } });
        _ = try f.addJmp(gpa, bb0, bb_hdr, &.{c0});

        // Header: exit A when i >= 5 (lanes with tid%8 >= 5 take exit A; lanes with tid%8 < 5 take exit B).
        const p_i = try f.addBlockParam(gpa, bb_hdr, .i32);
        const keep_going = try f.appendInst(gpa, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = p_i, .b = c5 } });
        const a_arg = try f.appendInst(gpa, bb_hdr, .add, .i32, .{ .bin = .{ .a = tid, .b = c10 } });
        _ = try f.addBrIf(gpa, bb_hdr, keep_going, bb_body, &.{}, bb_exit_a, &.{a_arg});

        // Body: define `esc = tid * 3 + p_i`; exit B when p_i == (tid & 7).
        const t3 = try f.appendInst(gpa, bb_body, .mul, .i32, .{ .bin = .{ .a = tid, .b = c3 } });
        const esc = try f.appendInst(gpa, bb_body, .add, .i32, .{ .bin = .{ .a = t3, .b = p_i } });
        const hit_b = try f.appendInst(gpa, bb_body, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = p_i, .b = tid_mod8 } });
        const b_arg = try f.appendInst(gpa, bb_body, .mul, .i32, .{ .bin = .{ .a = p_i, .b = c100 } });
        const next_i = try f.appendInst(gpa, bb_body, .add, .i32, .{ .bin = .{ .a = p_i, .b = c1 } });
        _ = try f.addBrIf(gpa, bb_body, hit_b, bb_exit_b, &.{b_arg}, bb_hdr, &.{next_i});

        const pa = try f.addBlockParam(gpa, bb_exit_a, .i32);
        const ra = try f.appendInst(gpa, bb_exit_a, .add, .i32, .{ .bin = .{ .a = pa, .b = c1 } });
        _ = try f.addJmp(gpa, bb_exit_a, bb_done, &.{ra});

        const pb = try f.addBlockParam(gpa, bb_exit_b, .i32);
        const pb_esc = try f.appendInst(gpa, bb_exit_b, .add, .i32, .{ .bin = .{ .a = pb, .b = esc } });
        const rb = try f.appendInst(gpa, bb_exit_b, .add, .i32, .{ .bin = .{ .a = pb_esc, .b = c2 } });
        _ = try f.addJmp(gpa, bb_exit_b, bb_done, &.{rb});

        const p_res = try f.addBlockParam(gpa, bb_done, .i32);
        const z_tid = try f.appendInst(gpa, bb_done, .zext, .i64, .{ .un = .{ .a = tid } });
        const off = try f.appendInst(gpa, bb_done, .shl, .i64, .{ .bin = .{ .a = z_tid, .b = c2_64 } });
        const ptr = try f.appendInst(gpa, bb_done, .ptr_add, .ptr, .{ .bin = .{ .a = out_p, .b = off } });
        _ = try f.appendInst(gpa, bb_done, .store, .void, .{ .store = .{ .ptr = ptr, .val = p_res, .off = 0, .flags = globalMemFlags(4) } });
        _ = try f.addRet(gpa, bb_done, &.{});
        try verify_mod.verify(gpa, &f);

        var compiled = try emit_amdgcn.emitHsacoWithStats(gpa, &f, .{
            .workgroup_size = .{ 64, 1, 1 },
            .push_const_size = 8,
            .entry_name = "multi_exit_2way",
        });
        defer compiled.deinit(gpa);
        var mod = try dev.loadHsaco(compiled.hsaco);
        errdefer mod.deinit(dev);
        try live_mods.append(gpa, mod);
        const kern = try live_mods.items[live_mods.items.len - 1].getKernel("multi_exit_2way");

        @memset(out_u32, 0);
        const Args = extern struct { out: u64 };
        const args: Args = .{ .out = out_buf.va_addr };
        try dev.dispatchSync(kern, .{ 64, 1, 1 }, .{ 64, 1, 1 }, std.mem.asBytes(&args), false);

        for (0..64) |i| {
            const t: u32 = @intCast(i);
            const m = t & 7;
            const exp: u32 = if (m < 5) (m * 100 + (t * 3 + m) + 2) else (t + 10 + 1);
            try testing.expectEqual(exp, out_u32[i]);
        }
    }

    // B. Divergent 3-exit loop (`K == 3`, testing `i32` exit-tag dispatch chain).
    {
        var f = Func.init("multi_exit_3way", gpu_target);
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const bb_hdr = try f.addBlock(gpa);
        const bb_b1 = try f.addBlock(gpa);
        const bb_b2 = try f.addBlock(gpa);
        const bb_e0 = try f.addBlock(gpa);
        const bb_e1 = try f.addBlock(gpa);
        const bb_e2 = try f.addBlock(gpa);
        const bb_done = try f.addBlock(gpa);

        const out_p = try f.appendInst(gpa, bb0, .gpu_push_const, .ptr, .{ .gpu_push_const = 0 });
        const tid = try f.appendInst(gpa, bb0, .gpu_builtin, .i32, .{ .gpu_builtin = .local_id_x });
        const c0 = try f.addIconst(gpa, bb0, .i32, 0);
        const c1 = try f.addIconst(gpa, bb0, .i32, 1);
        const c2 = try f.addIconst(gpa, bb0, .i32, 2);
        const c3 = try f.addIconst(gpa, bb0, .i32, 3);
        const c4 = try f.addIconst(gpa, bb0, .i32, 4);
        const c1000 = try f.addIconst(gpa, bb0, .i32, 1000);
        const c2000 = try f.addIconst(gpa, bb0, .i32, 2000);
        const c3000 = try f.addIconst(gpa, bb0, .i32, 3000);
        const c2_64 = try f.addIconst(gpa, bb0, .i64, 2);
        const lane_kind = try f.appendInst(gpa, bb0, .bit_and, .i32, .{ .bin = .{ .a = tid, .b = c3 } });
        _ = try f.addJmp(gpa, bb0, bb_hdr, &.{c0});

        const p_i = try f.addBlockParam(gpa, bb_hdr, .i32);
        const c_hdr = try f.appendInst(gpa, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = p_i, .b = c4 } });
        _ = try f.addBrIf(gpa, bb_hdr, c_hdr, bb_b1, &.{}, bb_e0, &.{});

        // Exit 1: lane_kind == 0 and p_i == 1.
        const is_k0 = try f.appendInst(gpa, bb_b1, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = lane_kind, .b = c0 } });
        const is_i1 = try f.appendInst(gpa, bb_b1, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = p_i, .b = c1 } });
        const hit1 = try f.appendInst(gpa, bb_b1, .bit_and, .i1, .{ .bin = .{ .a = is_k0, .b = is_i1 } });
        _ = try f.addBrIf(gpa, bb_b1, hit1, bb_e1, &.{}, bb_b2, &.{});

        // Exit 2: lane_kind == 1 and p_i == 2.
        const is_k1 = try f.appendInst(gpa, bb_b2, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = lane_kind, .b = c1 } });
        const is_i2 = try f.appendInst(gpa, bb_b2, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = p_i, .b = c2 } });
        const hit2 = try f.appendInst(gpa, bb_b2, .bit_and, .i1, .{ .bin = .{ .a = is_k1, .b = is_i2 } });
        const next_i = try f.appendInst(gpa, bb_b2, .add, .i32, .{ .bin = .{ .a = p_i, .b = c1 } });
        _ = try f.addBrIf(gpa, bb_b2, hit2, bb_e2, &.{}, bb_hdr, &.{next_i});

        const v0 = try f.appendInst(gpa, bb_e0, .add, .i32, .{ .bin = .{ .a = c1000, .b = tid } });
        _ = try f.addJmp(gpa, bb_e0, bb_done, &.{v0});
        const v1 = try f.appendInst(gpa, bb_e1, .add, .i32, .{ .bin = .{ .a = c2000, .b = tid } });
        _ = try f.addJmp(gpa, bb_e1, bb_done, &.{v1});
        const v2 = try f.appendInst(gpa, bb_e2, .add, .i32, .{ .bin = .{ .a = c3000, .b = tid } });
        _ = try f.addJmp(gpa, bb_e2, bb_done, &.{v2});

        const p_res = try f.addBlockParam(gpa, bb_done, .i32);
        const z_tid = try f.appendInst(gpa, bb_done, .zext, .i64, .{ .un = .{ .a = tid } });
        const off = try f.appendInst(gpa, bb_done, .shl, .i64, .{ .bin = .{ .a = z_tid, .b = c2_64 } });
        const ptr = try f.appendInst(gpa, bb_done, .ptr_add, .ptr, .{ .bin = .{ .a = out_p, .b = off } });
        _ = try f.appendInst(gpa, bb_done, .store, .void, .{ .store = .{ .ptr = ptr, .val = p_res, .off = 0, .flags = globalMemFlags(4) } });
        _ = try f.addRet(gpa, bb_done, &.{});
        try verify_mod.verify(gpa, &f);

        var compiled = try emit_amdgcn.emitHsacoWithStats(gpa, &f, .{
            .workgroup_size = .{ 64, 1, 1 },
            .push_const_size = 8,
            .entry_name = "multi_exit_3way",
        });
        defer compiled.deinit(gpa);
        var mod = try dev.loadHsaco(compiled.hsaco);
        errdefer mod.deinit(dev);
        try live_mods.append(gpa, mod);
        const kern = try live_mods.items[live_mods.items.len - 1].getKernel("multi_exit_3way");

        @memset(out_u32, 0);
        const Args = extern struct { out: u64 };
        const args: Args = .{ .out = out_buf.va_addr };
        try dev.dispatchSync(kern, .{ 64, 1, 1 }, .{ 64, 1, 1 }, std.mem.asBytes(&args), false);

        for (0..64) |i| {
            const t: u32 = @intCast(i);
            const exp: u32 = switch (t & 3) {
                0 => 2000 + t,
                1 => 3000 + t,
                else => 1000 + t,
            };
            try testing.expectEqual(exp, out_u32[i]);
        }
    }

    // C. Checked-mode `trap` + early `ret` + chained parameterized merge (gemma4_attn_decode/router_top8 shape).
    {
        var f = Func.init("trap_and_param_merge", gpu_target);
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const bb_t1 = try f.addBlock(gpa);
        const bb_g2 = try f.addBlock(gpa);
        const bb_r2 = try f.addBlock(gpa);
        const bb_g3 = try f.addBlock(gpa);
        const bb_t3 = try f.addBlock(gpa);
        const bb_c1 = try f.addBlock(gpa);
        const bb_c2 = try f.addBlock(gpa);
        const bb_c3 = try f.addBlock(gpa);
        const bb_m = try f.addBlock(gpa);

        const out_p = try f.appendInst(gpa, bb0, .gpu_push_const, .ptr, .{ .gpu_push_const = 0 });
        const flag = try f.appendInst(gpa, bb0, .gpu_push_const, .i32, .{ .gpu_push_const = 8 });
        const tid = try f.appendInst(gpa, bb0, .gpu_builtin, .i32, .{ .gpu_builtin = .local_id_x });
        const c0 = try f.addIconst(gpa, bb0, .i32, 0);
        const c16 = try f.addIconst(gpa, bb0, .i32, 16);
        const c32 = try f.addIconst(gpa, bb0, .i32, 32);
        const c48 = try f.addIconst(gpa, bb0, .i32, 48);
        const v10 = try f.addIconst(gpa, bb0, .i32, 10);
        const v20 = try f.addIconst(gpa, bb0, .i32, 20);
        const v30 = try f.addIconst(gpa, bb0, .i32, 30);
        const v40 = try f.addIconst(gpa, bb0, .i32, 40);
        const c2_64 = try f.addIconst(gpa, bb0, .i64, 2);

        const bad = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = flag, .b = c0 } });
        _ = try f.addBrIf(gpa, bb0, bad, bb_t1, &.{}, bb_g2, &.{});
        _ = try f.appendInst(gpa, bb_t1, .trap, .void, .{ .none = {} });

        _ = try f.addBrIf(gpa, bb_g2, bad, bb_r2, &.{}, bb_g3, &.{});
        _ = try f.addRet(gpa, bb_r2, &.{});

        _ = try f.addBrIf(gpa, bb_g3, bad, bb_t3, &.{}, bb_c1, &.{});
        _ = try f.appendInst(gpa, bb_t3, .trap, .void, .{ .none = {} });

        const lt16 = try f.appendInst(gpa, bb_c1, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = tid, .b = c16 } });
        _ = try f.addBrIf(gpa, bb_c1, lt16, bb_m, &.{v10}, bb_c2, &.{});

        const lt32 = try f.appendInst(gpa, bb_c2, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = tid, .b = c32 } });
        _ = try f.addBrIf(gpa, bb_c2, lt32, bb_m, &.{v20}, bb_c3, &.{});

        const lt48 = try f.appendInst(gpa, bb_c3, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = tid, .b = c48 } });
        _ = try f.addBrIf(gpa, bb_c3, lt48, bb_m, &.{v30}, bb_m, &.{v40});

        const p_val = try f.addBlockParam(gpa, bb_m, .i32);
        const sum = try f.appendInst(gpa, bb_m, .add, .i32, .{ .bin = .{ .a = p_val, .b = tid } });
        const z_tid = try f.appendInst(gpa, bb_m, .zext, .i64, .{ .un = .{ .a = tid } });
        const off = try f.appendInst(gpa, bb_m, .shl, .i64, .{ .bin = .{ .a = z_tid, .b = c2_64 } });
        const ptr = try f.appendInst(gpa, bb_m, .ptr_add, .ptr, .{ .bin = .{ .a = out_p, .b = off } });
        _ = try f.appendInst(gpa, bb_m, .store, .void, .{ .store = .{ .ptr = ptr, .val = sum, .off = 0, .flags = globalMemFlags(4) } });
        _ = try f.addRet(gpa, bb_m, &.{});
        try verify_mod.verify(gpa, &f);

        var compiled = try emit_amdgcn.emitHsacoWithStats(gpa, &f, .{
            .workgroup_size = .{ 64, 1, 1 },
            .push_const_size = 12,
            .entry_name = "trap_and_param_merge",
        });
        defer compiled.deinit(gpa);
        var mod = try dev.loadHsaco(compiled.hsaco);
        errdefer mod.deinit(dev);
        try live_mods.append(gpa, mod);
        const kern = try live_mods.items[live_mods.items.len - 1].getKernel("trap_and_param_merge");

        @memset(out_u32, 0);
        const Args = extern struct { out: u64, flag: u32 };
        const args: Args = .{ .out = out_buf.va_addr, .flag = 0 };
        try dev.dispatchSync(kern, .{ 64, 1, 1 }, .{ 64, 1, 1 }, std.mem.asBytes(&args), false);

        for (0..64) |i| {
            const t: u32 = @intCast(i);
            const base: u32 = if (t < 16) 10 else if (t < 32) 20 else if (t < 48) 30 else 40;
            try testing.expectEqual(base + t, out_u32[i]);
        }
    }

    // D. High-register-pressure stress test: 128 simultaneously live scalar `i32` values (> 102 SGPR limit)
    // + 16 simultaneously live vector `tid`-dependent `i32` values -> SGPR-to-VGPR demotion live on /dev/kfd!
    {
        var f = Func.init("sgpr_pressure_128", gpu_target);
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);

        const out_p = try f.appendInst(gpa, bb0, .gpu_push_const, .ptr, .{ .gpu_push_const = 0 });
        const seed = try f.appendInst(gpa, bb0, .gpu_push_const, .i32, .{ .gpu_push_const = 8 });
        const tid = try f.appendInst(gpa, bb0, .gpu_builtin, .i32, .{ .gpu_builtin = .local_id_x });
        const c2_64 = try f.addIconst(gpa, bb0, .i64, 2);

        const num_scalars = 128;
        const num_vecs = 16;
        var s_vals: [num_scalars]ir.InstId = undefined;
        var v_vals: [num_vecs]ir.InstId = undefined;

        for (0..num_scalars) |k| {
            const ck = try f.addIconst(gpa, bb0, .i32, @intCast(1000 + k * 7));
            s_vals[k] = try f.appendInst(gpa, bb0, .add, .i32, .{ .bin = .{ .a = seed, .b = ck } });
        }
        for (0..num_vecs) |k| {
            const ck = try f.addIconst(gpa, bb0, .i32, @intCast(500 + k * 11));
            v_vals[k] = try f.appendInst(gpa, bb0, .add, .i32, .{ .bin = .{ .a = tid, .b = ck } });
        }

        // Reduce in reverse order so all 128 scalars + 16 vectors stay simultaneously live.
        var acc = s_vals[num_scalars - 1];
        var k: usize = num_scalars - 1;
        while (k > 0) {
            k -= 1;
            acc = try f.appendInst(gpa, bb0, .add, .i32, .{ .bin = .{ .a = acc, .b = s_vals[k] } });
        }
        var vk: usize = num_vecs;
        while (vk > 0) {
            vk -= 1;
            acc = try f.appendInst(gpa, bb0, .add, .i32, .{ .bin = .{ .a = acc, .b = v_vals[vk] } });
        }

        const z_tid = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = tid } });
        const off = try f.appendInst(gpa, bb0, .shl, .i64, .{ .bin = .{ .a = z_tid, .b = c2_64 } });
        const ptr = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = out_p, .b = off } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = ptr, .val = acc, .off = 0, .flags = globalMemFlags(4) } });
        _ = try f.addRet(gpa, bb0, &.{});
        try verify_mod.verify(gpa, &f);

        var compiled = try emit_amdgcn.emitHsacoWithStats(gpa, &f, .{
            .workgroup_size = .{ 64, 1, 1 },
            .push_const_size = 12,
            .entry_name = "sgpr_pressure_128",
        });
        defer compiled.deinit(gpa);
        try testing.expect(compiled.sgpr_count <= 102);
        try testing.expect(compiled.vgpr_count <= 256);

        var mod = try dev.loadHsaco(compiled.hsaco);
        errdefer mod.deinit(dev);
        try live_mods.append(gpa, mod);
        const kern = try live_mods.items[live_mods.items.len - 1].getKernel("sgpr_pressure_128");

        @memset(out_u32, 0);
        const Args = extern struct { out: u64, seed: u32 };
        const seed_val: u32 = 42;
        const args: Args = .{ .out = out_buf.va_addr, .seed = seed_val };
        try dev.dispatchSync(kern, .{ 64, 1, 1 }, .{ 64, 1, 1 }, std.mem.asBytes(&args), false);

        var exp_scalar: u32 = 0;
        for (0..num_scalars) |j| exp_scalar +%= seed_val +% @as(u32, @intCast(1000 + j * 7));
        for (0..64) |i| {
            const t: u32 = @intCast(i);
            var exp_vec: u32 = 0;
            for (0..num_vecs) |j| exp_vec +%= t +% @as(u32, @intCast(500 + j * 11));
            try testing.expectEqual(exp_scalar +% exp_vec, out_u32[i]);
        }
        std.debug.print(
            "[AMDGCN LIVE] zest-h00.2 (2/3-exit div loops, trap+param merge, 128-scalar+16-vec demotion sgpr={d} vgpr={d}): OK\n",
            .{ compiled.sgpr_count, compiled.vgpr_count },
        );
    }

    // 13. Hardware `v_cvt_f32_f16` converting ALL 65,536 IEEE-754 binary16 bit patterns
    //     bit-exact on live `/dev/kfd` via both dirty-upper-16-bit `u32` packed words and
    //     direct `u16` `global_load_ushort` (shares the single PASID-safe `dev`/`live_mods`).
    {
        var f = Func.init("cvt_f32_f16_all", gpu_target);
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const in_p = try f.appendInst(gpa, bb0, .gpu_push_const, .ptr, .{ .gpu_push_const = 0 });
        const out_p = try f.appendInst(gpa, bb0, .gpu_push_const, .ptr, .{ .gpu_push_const = 8 });
        const in16_p = try f.appendInst(gpa, bb0, .gpu_push_const, .ptr, .{ .gpu_push_const = 16 });
        const out16_p = try f.appendInst(gpa, bb0, .gpu_push_const, .ptr, .{ .gpu_push_const = 24 });

        const gid = try f.appendInst(gpa, bb0, .gpu_builtin, .i32, .{ .gpu_builtin = .global_id_x });
        const c2_64 = try f.addIconst(gpa, bb0, .i64, 2);
        const c1_64 = try f.addIconst(gpa, bb0, .i64, 1);
        const c16_32 = try f.addIconst(gpa, bb0, .i32, 16);
        const z_gid = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = gid } });

        const off4 = try f.appendInst(gpa, bb0, .shl, .i64, .{ .bin = .{ .a = z_gid, .b = c2_64 } });
        const off2 = try f.appendInst(gpa, bb0, .shl, .i64, .{ .bin = .{ .a = z_gid, .b = c1_64 } });
        const off8 = try f.appendInst(gpa, bb0, .shl, .i64, .{ .bin = .{ .a = z_gid, .b = try f.addIconst(gpa, bb0, .i64, 3) } });

        // Dual-packed u32 path: lo = word[15:0] (dirty upper 16 bits), hi = word >> 16.
        const w_ptr = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = in_p, .b = off4 } });
        const word = try f.appendInst(gpa, bb0, .load, .i32, .{ .load = .{ .ptr = w_ptr, .off = 0, .flags = globalMemFlags(4) } });
        const lo_f = try f.appendInst(gpa, bb0, .f16_to_f32, .f32, .{ .un = .{ .a = word } });
        const hi_u = try f.appendInst(gpa, bb0, .shr_u, .i32, .{ .bin = .{ .a = word, .b = c16_32 } });
        const hi_f = try f.appendInst(gpa, bb0, .f16_to_f32, .f32, .{ .un = .{ .a = hi_u } });
        const out_ptr = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = out_p, .b = off8 } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = out_ptr, .val = lo_f, .off = 0, .flags = globalMemFlags(4) } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = out_ptr, .val = hi_f, .off = 4, .flags = globalMemFlags(4) } });

        // Direct u16 load path (`global_load_ushort` -> `v_cvt_f32_f16`).
        const h_ptr = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = in16_p, .b = off2 } });
        const h16 = try f.appendInst(gpa, bb0, .load, .i16, .{ .load = .{ .ptr = h_ptr, .off = 0, .flags = globalMemFlags(2) } });
        const h_f = try f.appendInst(gpa, bb0, .f16_to_f32, .f32, .{ .un = .{ .a = h16 } });
        const o16_ptr = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = out16_p, .b = off4 } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = o16_ptr, .val = h_f, .off = 0, .flags = globalMemFlags(4) } });

        _ = try f.addRet(gpa, bb0, &.{});
        try verify_mod.verify(gpa, &f);

        var compiled = try emit_amdgcn.emitHsacoWithStats(gpa, &f, .{
            .workgroup_size = .{ 64, 1, 1 },
            .push_const_size = 32,
            .entry_name = "cvt_f32_f16_all",
        });
        defer compiled.deinit(gpa);

        var mod = try dev.loadHsaco(compiled.hsaco);
        errdefer mod.deinit(dev);
        try live_mods.append(gpa, mod);
        const kern = try live_mods.items[live_mods.items.len - 1].getKernel("cvt_f32_f16_all");

        const n_f16: usize = 65536;
        const in_pages = try mmapHostPages(n_f16 * 4);
        defer munmapHostPages(in_pages);
        const out_pages = try mmapHostPages(n_f16 * 8);
        defer munmapHostPages(out_pages);
        const in16_pages = try mmapHostPages(n_f16 * 2);
        defer munmapHostPages(in16_pages);
        const out16_pages = try mmapHostPages(n_f16 * 4);
        defer munmapHostPages(out16_pages);

        const in_u32: []u32 = @as([*]u32, @ptrCast(@alignCast(in_pages.ptr)))[0..n_f16];
        const in_u16: []u16 = @as([*]u16, @ptrCast(@alignCast(in16_pages.ptr)))[0..n_f16];
        const out_f16_u32: []u32 = @as([*]u32, @ptrCast(@alignCast(out_pages.ptr)))[0 .. n_f16 * 2];
        const out16_u32: []u32 = @as([*]u32, @ptrCast(@alignCast(out16_pages.ptr)))[0..n_f16];
        for (0..n_f16) |i| {
            const lo: u16 = @intCast(i);
            const hi: u16 = @intCast(n_f16 - 1 - i);
            in_u32[i] = @as(u32, lo) | (@as(u32, hi) << 16);
            in_u16[i] = lo;
        }
        @memset(out_f16_u32, 0);
        @memset(out16_u32, 0);

        var in_buf = try dev.registerUserPtr(in_pages);
        defer dev.freeBuffer(&in_buf);
        var out_f16_buf = try dev.registerUserPtr(out_pages);
        defer dev.freeBuffer(&out_f16_buf);
        var in16_buf = try dev.registerUserPtr(in16_pages);
        defer dev.freeBuffer(&in16_buf);
        var out16_buf = try dev.registerUserPtr(out16_pages);
        defer dev.freeBuffer(&out16_buf);

        const Args = extern struct { in_p: u64, out_p: u64, in16_p: u64, out16_p: u64 };
        const args: Args = .{
            .in_p = in_buf.va_addr,
            .out_p = out_f16_buf.va_addr,
            .in16_p = in16_buf.va_addr,
            .out16_p = out16_buf.va_addr,
        };
        try dev.dispatchSync(kern, .{ @intCast(n_f16), 1, 1 }, .{ 64, 1, 1 }, std.mem.asBytes(&args), false);

        for (0..n_f16) |i| {
            const lo: u16 = @intCast(i);
            const hi: u16 = @intCast(n_f16 - 1 - i);
            const lo_h: f16 = @bitCast(lo);
            const hi_h: f16 = @bitCast(hi);
            const exp_lo: u32 = @bitCast(@as(f32, @floatCast(lo_h)));
            const exp_hi: u32 = @bitCast(@as(f32, @floatCast(hi_h)));

            if (std.math.isNan(lo_h)) {
                const got_lo_f: f32 = @bitCast(out_f16_u32[i * 2 + 0]);
                const got_16_f: f32 = @bitCast(out16_u32[i]);
                try testing.expect(std.math.isNan(got_lo_f));
                try testing.expect(std.math.isNan(got_16_f));
            } else {
                try testing.expectEqual(exp_lo, out_f16_u32[i * 2 + 0]);
                try testing.expectEqual(exp_lo, out16_u32[i]);
            }
            if (std.math.isNan(hi_h)) {
                const got_hi_f: f32 = @bitCast(out_f16_u32[i * 2 + 1]);
                try testing.expect(std.math.isNan(got_hi_f));
            } else {
                try testing.expectEqual(exp_hi, out_f16_u32[i * 2 + 1]);
            }
        }
        std.debug.print("[AMDGCN LIVE] v_cvt_f32_f16 (65536/65536 binary16, u32-packed + u16): BIT-EXACT OK\n", .{});
    }

    // 14. Regression (Neon R1 #1): 32-bit float inline constants `240..247` (`0x3f80_0000`,
    //     `0xbf00_0000`, `0x4080_0000`) MUST be materialized via `v_mov_b32` before
    //     `v_cvt_f32_f16_e32` so GFX9 does not misinterpret `0xf0..0xf7` as FP16 constants!
    {
        var f = Func.init("cvt_f32_f16_inline_f32_bits", gpu_target);
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const out_p = try f.appendInst(gpa, bb0, .gpu_push_const, .ptr, .{ .gpu_push_const = 0 });
        const bits_list = [_]u32{ 0x3f80_0000, 0xbf00_0000, 0x4080_0000 };
        inline for (bits_list, 0..) |b, idx| {
            const c = try f.addIconst(gpa, bb0, .i32, b);
            const cvt = try f.appendInst(gpa, bb0, .f16_to_f32, .f32, .{ .un = .{ .a = c } });
            _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{
                .ptr = out_p,
                .val = cvt,
                .off = @intCast(idx * 4),
                .flags = globalMemFlags(4),
            } });
        }
        _ = try f.addRet(gpa, bb0, &.{});
        try verify_mod.verify(gpa, &f);

        var compiled = try emit_amdgcn.emitHsacoWithStats(gpa, &f, .{
            .workgroup_size = .{ 64, 1, 1 },
            .push_const_size = 8,
            .entry_name = "cvt_f32_f16_inline_f32_bits",
        });
        defer compiled.deinit(gpa);

        // Verify no emitted word is `v_cvt_f32_f16_e32 vDst, 0xf0..0xf7` (`op=0x0b`, `src0=240..247`).
        const code_bytes = compiled.hsaco[0x200 .. 0x200 + compiled.code_bytes];
        var wi: usize = 0;
        while (wi + 4 <= code_bytes.len) : (wi += 4) {
            const word = std.mem.readInt(u32, code_bytes[wi..][0..4], .little);
            const is_vop1_cvt_f32_f16 = (word & 0xfe01_fe00) == ((0b0111111 << 25) | (@as(u32, emit_amdgcn.enc.Vop1.cvt_f32_f16) << 9));
            if (is_vop1_cvt_f32_f16) {
                const src0 = word & 0x1ff;
                try testing.expect(src0 < 240 or src0 > 247);
            }
        }

        var mod = try dev.loadHsaco(compiled.hsaco);
        errdefer mod.deinit(dev);
        try live_mods.append(gpa, mod);
        const kern = try live_mods.items[live_mods.items.len - 1].getKernel("cvt_f32_f16_inline_f32_bits");

        const pages = try mmapHostPages(4096);
        defer munmapHostPages(pages);
        const out_bits: []u32 = @as([*]u32, @ptrCast(@alignCast(pages.ptr)))[0..3];
        @memset(out_bits, 0xdead_beef);
        var buf = try dev.registerUserPtr(pages);
        defer dev.freeBuffer(&buf);
        const args: [1]u64 = .{buf.va_addr};
        try dev.dispatchSync(kern, .{ 64, 1, 1 }, .{ 64, 1, 1 }, std.mem.asBytes(&args), false);
        try testing.expectEqual(@as(u32, 0x0000_0000), out_bits[0]);
        try testing.expectEqual(@as(u32, 0x0000_0000), out_bits[1]);
        try testing.expectEqual(@as(u32, 0x0000_0000), out_bits[2]);
        std.debug.print("[AMDGCN LIVE] v_cvt_f32_f16 inline FP32-bit constants (0xf0..0xf7): OK\n", .{});
    }
}

test "amdgcn: v_cvt_f32_f16 encoding matches gfx90c" {
    // Exact hardware encoding verified against `llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx90c`.
    const enc = emit_amdgcn.enc;
    try testing.expectEqual(@as(u32, 0x7e02_1700), enc.vop1(enc.Vop1.cvt_f32_f16, 1, enc.vgpr(0)));
    try testing.expectEqual(@as(u32, 0x7e02_1600), enc.vop1(enc.Vop1.cvt_f32_f16, 1, enc.sgpr(0)));
}

test "amdgcn: global_atomic_add encoding and hsaco emission match gfx90c" {
    const enc = emit_amdgcn.enc;
    // Verified against `llvm-mc -triple=amdgcn -mcpu=gfx90c -show-encoding`.
    try testing.expectEqual([2]u32{ 0xdd0b8000, 0x027f0300 }, enc.globalAtomic(enc.Global.atomic_add, 2, 0, 3, 0x7f, 0, true, true));
    try testing.expectEqual([2]u32{ 0xdd0b8000, 0x02040300 }, enc.globalAtomic(enc.Global.atomic_add, 2, 0, 3, 4, 0, true, true));
    try testing.expectEqual([2]u32{ 0xdd0b8010, 0x02040300 }, enc.globalAtomic(enc.Global.atomic_add, 2, 0, 3, 4, 16, true, true));
    try testing.expectEqual([2]u32{ 0xdd0b9ffc, 0x02040300 }, enc.globalAtomic(enc.Global.atomic_add, 2, 0, 3, 4, -4, true, true));
    try testing.expectEqual([2]u32{ 0xdd098000, 0x02040300 }, enc.globalAtomic(enc.Global.atomic_add, 2, 0, 3, 4, 0, true, false));

    // Full SSA -> .hsaco compile check: both returned old value AND discarded return value.
    const gpa = testing.allocator;
    var f = Func.init("atomic_add_u32", gpu_target);
    defer f.deinit(gpa);
    const bb0 = try f.addBlock(gpa);
    const bb_then = try f.addBlock(gpa);
    const bb_exit = try f.addBlock(gpa);

    const q_ptr = try f.appendInst(gpa, bb0, .gpu_push_const, .ptr, .{ .gpu_push_const = 0 });
    const out_ptr = try f.appendInst(gpa, bb0, .gpu_push_const, .ptr, .{ .gpu_push_const = 8 });
    const tid = try f.appendInst(gpa, bb0, .gpu_builtin, .i32, .{ .gpu_builtin = .local_id_x });
    const c0 = try f.addIconst(gpa, bb0, .i32, 0);
    const c1 = try f.addIconst(gpa, bb0, .i32, 1);
    const is0 = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = tid, .b = c0 } });
    _ = try f.addBrIf(gpa, bb0, is0, bb_then, &.{}, bb_exit, &.{});

    var fl = globalMemFlags(4);
    fl.is_atomic = true;
    const old = try f.appendInst(gpa, bb_then, .gpu_atomic, .i32, .{
        .gpu_atomic = .{ .op = .add, .flags = fl, .ptr = q_ptr, .val = c1 },
    });
    _ = try f.appendInst(gpa, bb_then, .store, .void, .{
        .store = .{ .ptr = out_ptr, .val = old, .off = 0, .flags = globalMemFlags(4) },
    });
    // Also exercise discarded return value (dst.kind == .none).
    _ = try f.appendInst(gpa, bb_then, .gpu_atomic, .i32, .{
        .gpu_atomic = .{ .op = .add, .flags = fl, .ptr = q_ptr, .val = c1 },
    });
    _ = try f.addJmp(gpa, bb_then, bb_exit, &.{});
    _ = try f.addRet(gpa, bb_exit, &.{});

    var compiled = try emit_amdgcn.emitHsacoWithStats(gpa, &f, .{
        .workgroup_size = .{ 64, 1, 1 },
        .push_const_size = 16,
        .entry_name = "atomic_add_u32",
    });
    defer compiled.deinit(gpa);
    var parsed = try kfd.parseHsaco(gpa, compiled.hsaco);
    defer parsed.deinit(gpa);
    try testing.expectEqual(@as(u32, 0), parsed.kernels[0].kernel.private_segment_size);

    // Inspect emitted words: must contain 2 `global_atomic_add ... glc slc`
    // immediately followed by `s_waitcnt vmcnt(0)`.
    const text = compiled.hsaco[0x200 .. 0x200 + compiled.code_bytes];
    const n_words = text.len / 4;
    const wait_vm0 = enc.sopp(enc.Sopp.waitcnt, enc.waitcntImm(0, 7, 0xf));
    var found_atomics: usize = 0;
    var i: usize = 0;
    while (i + 2 < n_words) : (i += 1) {
        const w0 = std.mem.readInt(u32, text[i * 4 ..][0..4], .little);
        if ((w0 & 0xffff_e000) == 0xdd0b_8000) {
            const w_wait = std.mem.readInt(u32, text[(i + 2) * 4 ..][0..4], .little);
            try testing.expectEqual(wait_vm0, w_wait);
            found_atomics += 1;
            i += 2;
        }
    }
    try testing.expectEqual(@as(usize, 2), found_atomics);
}

test "amdgcn: v_pk_fma_f16 encoding and hsaco emission match gfx90c" {
    const enc = emit_amdgcn.enc;
    // Verified against `llvm-mc -triple=amdgcn -mcpu=gfx90c -show-encoding`.
    try testing.expectEqual([2]u32{ 0xd38e4002, 0x1c0e0300 }, enc.vop3pPkFmaF16(2, enc.vgpr(0), enc.vgpr(1), enc.vgpr(3)));
    try testing.expectEqual([2]u32{ 0xd38e4002, 0x18120300 }, enc.vop3pPkFmaF16(2, enc.vgpr(0), enc.vgpr(1), enc.sgpr(4)));
    try testing.expectEqual([2]u32{ 0xd38e4002, 0x1c0e0204 }, enc.vop3pPkFmaF16(2, enc.sgpr(4), enc.vgpr(1), enc.vgpr(3)));
    try testing.expectEqual([2]u32{ 0xd38e4002, 0x1c0e0280 }, enc.vop3pPkFmaF16(2, enc.src_zero, enc.vgpr(1), enc.vgpr(3)));
    try testing.expectEqual([2]u32{ 0xd38e4002, 0x1a020300 }, enc.vop3pPkFmaF16(2, enc.vgpr(0), enc.vgpr(1), enc.src_zero));

    // Full SSA -> .hsaco compile check with `gpu_pk_fma_f16` inside a loop and with 0xf0..0xf7 const.
    const gpa = testing.allocator;
    var f = Func.init("pk_fma_f16_kern", gpu_target);
    defer f.deinit(gpa);
    const bb0 = try f.addBlock(gpa);
    const bb_hdr = try f.addBlock(gpa);
    const bb_body = try f.addBlock(gpa);
    const bb_exit = try f.addBlock(gpa);

    const a_ptr = try f.appendInst(gpa, bb0, .gpu_push_const, .ptr, .{ .gpu_push_const = 0 });
    const b_ptr = try f.appendInst(gpa, bb0, .gpu_push_const, .ptr, .{ .gpu_push_const = 8 });
    const c_ptr = try f.appendInst(gpa, bb0, .gpu_push_const, .ptr, .{ .gpu_push_const = 16 });
    const n_val = try f.appendInst(gpa, bb0, .gpu_push_const, .i32, .{ .gpu_push_const = 24 });
    const tid = try f.appendInst(gpa, bb0, .gpu_builtin, .i32, .{ .gpu_builtin = .local_id_x });
    const c0 = try f.addIconst(gpa, bb0, .i32, 0);
    const c1 = try f.addIconst(gpa, bb0, .i32, 1);
    const c_fp32_one = try f.addIconst(gpa, bb0, .i32, 0x3f80_0000);
    const tid64 = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = tid } });
    const c4_64 = try f.addIconst(gpa, bb0, .i64, 4);
    const off = try f.appendInst(gpa, bb0, .mul, .i64, .{ .bin = .{ .a = tid64, .b = c4_64 } });
    const ap = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = a_ptr, .b = off } });
    const bp = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = b_ptr, .b = off } });
    const cp = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = c_ptr, .b = off } });
    const av = try f.appendInst(gpa, bb0, .load, .i32, .{ .load = .{ .ptr = ap, .off = 0, .flags = globalMemFlags(4) } });
    const bv = try f.appendInst(gpa, bb0, .load, .i32, .{ .load = .{ .ptr = bp, .off = 0, .flags = globalMemFlags(4) } });
    _ = try f.addJmp(gpa, bb0, bb_hdr, &.{ c0, c0 });

    const iv = try f.addBlockParam(gpa, bb_hdr, .i32);
    const acc = try f.addBlockParam(gpa, bb_hdr, .i32);
    const cond = try f.appendInst(gpa, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = iv, .b = n_val } });
    _ = try f.addBrIf(gpa, bb_hdr, cond, bb_body, &.{}, bb_exit, &.{});

    const acc1 = try f.appendInst(gpa, bb_body, .gpu_pk_fma_f16, .i32, .{ .fma = .{ .a = av, .b = bv, .c = acc } });
    // Also exercise raw 0x3f80_0000 (inline code 242 / 0xf2) operand safety.
    const acc2 = try f.appendInst(gpa, bb_body, .gpu_pk_fma_f16, .i32, .{ .fma = .{ .a = c_fp32_one, .b = bv, .c = acc1 } });
    const next_i = try f.appendInst(gpa, bb_body, .add, .i32, .{ .bin = .{ .a = iv, .b = c1 } });
    _ = try f.addJmp(gpa, bb_body, bb_hdr, &.{ next_i, acc2 });

    _ = try f.appendInst(gpa, bb_exit, .store, .void, .{
        .store = .{ .ptr = cp, .val = acc, .off = 0, .flags = globalMemFlags(4) },
    });
    _ = try f.addRet(gpa, bb_exit, &.{});

    var compiled = try emit_amdgcn.emitHsacoWithStats(gpa, &f, .{
        .workgroup_size = .{ 64, 1, 1 },
        .push_const_size = 28,
        .entry_name = "pk_fma_f16_kern",
    });
    defer compiled.deinit(gpa);
    var parsed = try kfd.parseHsaco(gpa, compiled.hsaco);
    defer parsed.deinit(gpa);
    try testing.expectEqual(@as(u32, 0), parsed.kernels[0].kernel.private_segment_size);

    const text = compiled.hsaco[0x200 .. 0x200 + compiled.code_bytes];
    const n_words = text.len / 4;
    var pk_fma_count: usize = 0;
    var i: usize = 0;
    while (i + 1 < n_words) : (i += 1) {
        const w0 = std.mem.readInt(u32, text[i * 4 ..][0..4], .little);
        if ((w0 & 0xffff_ff00) == 0xd38e_4000) {
            pk_fma_count += 1;
            i += 1;
        }
    }
    try testing.expectEqual(@as(usize, 2), pk_fma_count);
}

test "amdgcn: workgroupAtomicAdd reserves LDS broadcast slot, stays group_uniform, and rejects 2D wg" {
    const gpa = testing.allocator;
    var f = Func.init("wg_atomic_loop", gpu_target);
    defer f.deinit(gpa);
    const bb0 = try f.addBlock(gpa);
    const bb_hdr = try f.addBlock(gpa);
    const bb_body = try f.addBlock(gpa);
    const bb_exit = try f.addBlock(gpa);

    const q_ptr = try f.appendInst(gpa, bb0, .gpu_push_const, .ptr, .{ .gpu_push_const = 0 });
    const limit = try f.appendInst(gpa, bb0, .gpu_push_const, .i32, .{ .gpu_push_const = 8 });
    const c1 = try f.addIconst(gpa, bb0, .i32, 1);
    _ = try f.addJmp(gpa, bb0, bb_hdr, &.{});

    var fl = globalMemFlags(4);
    fl.is_atomic = true;
    fl.is_wg_uniform = true;
    const tile_id = try f.appendInst(gpa, bb_hdr, .gpu_atomic, .i32, .{
        .gpu_atomic = .{ .op = .add, .flags = fl, .ptr = q_ptr, .val = c1 },
    });
    const cont = try f.appendInst(gpa, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = tile_id, .b = limit } });
    _ = try f.addBrIf(gpa, bb_hdr, cont, bb_body, &.{}, bb_exit, &.{});

    // A workgroup barrier inside the loop MUST pass uniformity verification.
    _ = try f.appendInst(gpa, bb_body, .gpu_barrier, .void, .{ .gpu_barrier = .workgroup });
    _ = try f.addJmp(gpa, bb_body, bb_hdr, &.{});
    _ = try f.addRet(gpa, bb_exit, &.{});

    var compiled = try emit_amdgcn.emitHsacoWithStats(gpa, &f, .{
        .workgroup_size = .{ 256, 1, 1 },
        .push_const_size = 12,
        .entry_name = "wg_atomic_loop",
    });
    defer compiled.deinit(gpa);
    try testing.expectEqual(@as(u32, 4), compiled.group_segment_size);

    // 2D workgroup must be rejected because `local_id_x == 0` is not unique per workgroup.
    try testing.expectError(error.Unsupported, emit_amdgcn.emitHsaco(gpa, &f, .{
        .workgroup_size = .{ 16, 16, 1 },
        .push_const_size = 12,
        .entry_name = "wg_atomic_loop",
    }));

    // Calling workgroupAtomicAdd inside a divergent branch must be rejected.
    var f_div = Func.init("wg_atomic_div", gpu_target);
    defer f_div.deinit(gpa);
    const d0 = try f_div.addBlock(gpa);
    const d_then = try f_div.addBlock(gpa);
    const d_exit = try f_div.addBlock(gpa);
    const dq = try f_div.appendInst(gpa, d0, .gpu_push_const, .ptr, .{ .gpu_push_const = 0 });
    const dtid = try f_div.appendInst(gpa, d0, .gpu_builtin, .i32, .{ .gpu_builtin = .local_id_x });
    const dc0 = try f_div.addIconst(gpa, d0, .i32, 0);
    const dc1 = try f_div.addIconst(gpa, d0, .i32, 1);
    const dis0 = try f_div.appendInst(gpa, d0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = dtid, .b = dc0 } });
    _ = try f_div.addBrIf(gpa, d0, dis0, d_then, &.{}, d_exit, &.{});
    _ = try f_div.appendInst(gpa, d_then, .gpu_atomic, .i32, .{
        .gpu_atomic = .{ .op = .add, .flags = fl, .ptr = dq, .val = dc1 },
    });
    _ = try f_div.addJmp(gpa, d_then, d_exit, &.{});
    _ = try f_div.addRet(gpa, d_exit, &.{});
    try testing.expectError(error.DivergentWorkgroupBarrier, emit_amdgcn.emitHsaco(gpa, &f_div, .{
        .workgroup_size = .{ 64, 1, 1 },
        .push_const_size = 8,
    }));
}

test "amdgcn: scheduleBlockLoads treats gpu_atomic as barrier (does not hoist later load)" {
    const gpa = testing.allocator;
    const enc = emit_amdgcn.enc;
    var f = Func.init("atomic_load_barrier", gpu_target);
    defer f.deinit(gpa);
    const bb0 = try f.addBlock(gpa);

    const p1 = try f.appendInst(gpa, bb0, .gpu_push_const, .ptr, .{ .gpu_push_const = 0 });
    const p2 = try f.appendInst(gpa, bb0, .gpu_push_const, .ptr, .{ .gpu_push_const = 8 });
    const out = try f.appendInst(gpa, bb0, .gpu_push_const, .ptr, .{ .gpu_push_const = 16 });
    const tid = try f.appendInst(gpa, bb0, .gpu_builtin, .i32, .{ .gpu_builtin = .local_id_x });
    const tid64 = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = tid } });
    const c4 = try f.addIconst(gpa, bb0, .i64, 4);
    const off = try f.appendInst(gpa, bb0, .mul, .i64, .{ .bin = .{ .a = tid64, .b = c4 } });
    const q1 = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = p1, .b = off } });
    const q2 = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = p2, .b = off } });
    const qo = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = out, .b = off } });
    const c1 = try f.addIconst(gpa, bb0, .i32, 1);

    const v1 = try f.appendInst(gpa, bb0, .load, .i32, .{ .load = .{ .ptr = q1, .off = 0, .flags = globalMemFlags(4) } });
    var afl = globalMemFlags(4);
    afl.is_atomic = true;
    const old = try f.appendInst(gpa, bb0, .gpu_atomic, .i32, .{ .gpu_atomic = .{ .op = .add, .flags = afl, .ptr = q2, .val = c1 } });
    const v2 = try f.appendInst(gpa, bb0, .load, .i32, .{ .load = .{ .ptr = q2, .off = 0, .flags = globalMemFlags(4) } });
    const s1 = try f.appendInst(gpa, bb0, .add, .i32, .{ .bin = .{ .a = v1, .b = old } });
    const s2 = try f.appendInst(gpa, bb0, .add, .i32, .{ .bin = .{ .a = s1, .b = v2 } });
    _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = qo, .val = s2, .off = 0, .flags = globalMemFlags(4) } });
    _ = try f.addRet(gpa, bb0, &.{});

    var compiled = try emit_amdgcn.emitHsacoWithStats(gpa, &f, .{
        .workgroup_size = .{ 64, 1, 1 },
        .push_const_size = 24,
        .entry_name = "atomic_load_barrier",
    });
    defer compiled.deinit(gpa);

    const text = compiled.hsaco[0x200 .. 0x200 + compiled.code_bytes];
    const n_words = text.len / 4;
    var first_load_idx: ?usize = null;
    var atomic_idx: ?usize = null;
    var second_load_idx: ?usize = null;
    var i: usize = 0;
    while (i + 1 < n_words) : (i += 1) {
        const w0 = std.mem.readInt(u32, text[i * 4 ..][0..4], .little);
        if ((w0 & 0xffff_e000) == 0xdd0b_8000) {
            if (atomic_idx == null) atomic_idx = i;
            i += 1;
        } else if (((w0 >> 26) == 0b110111) and (((w0 >> 18) & 0xff) == enc.Global.load_dword)) {
            if (first_load_idx == null) first_load_idx = i else if (second_load_idx == null) second_load_idx = i;
            i += 1;
        }
    }
    try testing.expect(first_load_idx != null);
    try testing.expect(atomic_idx != null);
    try testing.expect(second_load_idx != null);
    try testing.expect(first_load_idx.? < atomic_idx.?);
    try testing.expect(atomic_idx.? < second_load_idx.?);
}

test "amdgcn: coalesceLoopAccums does not clobber hp live on internal loop edge" {
    const gpa = testing.allocator;
    const enc = emit_amdgcn.enc;
    var f = Func.init("no_coalesce_internal_edge", gpu_target);
    defer f.deinit(gpa);

    const bb_entry = try f.addBlock(gpa);
    const bb_hdr = try f.addBlock(gpa);
    const bb_body = try f.addBlock(gpa);
    const bb_arm_a = try f.addBlock(gpa);
    const bb_arm_b = try f.addBlock(gpa);
    const bb_merge = try f.addBlock(gpa);
    const bb_exit = try f.addBlock(gpa);
    const bb_after = try f.addBlock(gpa);

    const out_ptr = try f.appendInst(gpa, bb_entry, .gpu_push_const, .ptr, .{ .gpu_push_const = 0 });
    const n_val = try f.appendInst(gpa, bb_entry, .gpu_push_const, .i32, .{ .gpu_push_const = 8 });
    const tid = try f.appendInst(gpa, bb_entry, .gpu_builtin, .i32, .{ .gpu_builtin = .local_id_x });
    const c0 = try f.addIconst(gpa, bb_entry, .i32, 0);
    const c1 = try f.addIconst(gpa, bb_entry, .i32, 1);
    const c1f = try f.addFconst(gpa, bb_entry, .f32, 1.0);
    const c0f = try f.addFconst(gpa, bb_entry, .f32, 0.0);
    const tid64 = try f.appendInst(gpa, bb_entry, .zext, .i64, .{ .un = .{ .a = tid } });
    const c4 = try f.addIconst(gpa, bb_entry, .i64, 4);
    const off = try f.appendInst(gpa, bb_entry, .mul, .i64, .{ .bin = .{ .a = tid64, .b = c4 } });
    const op = try f.appendInst(gpa, bb_entry, .ptr_add, .ptr, .{ .bin = .{ .a = out_ptr, .b = off } });
    _ = try f.addJmp(gpa, bb_entry, bb_hdr, &.{ c0, c0f });

    const iv = try f.addBlockParam(gpa, bb_hdr, .i32);
    const hp = try f.addBlockParam(gpa, bb_hdr, .f32);
    const loop_cond = try f.appendInst(gpa, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = iv, .b = n_val } });
    _ = try f.addBrIf(gpa, bb_hdr, loop_cond, bb_body, &.{}, bb_exit, &.{});

    const cand = try f.appendInst(gpa, bb_body, .fadd, .f32, .{ .bin = .{ .a = hp, .b = c1f } });
    const cond2 = try f.appendInst(gpa, bb_body, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = iv, .b = c0 } });
    _ = try f.addBrIf(gpa, bb_body, cond2, bb_arm_a, &.{}, bb_arm_b, &.{});

    // `arm_a` passes the OLD `hp` to an internal merge block AFTER `cand` has already executed!
    // `arm_b` falls through to `bb_merge` which loops back passing `cand`, so without the
    // internal-edge guard in `coalesceLoopAccums`, `cand` would overwrite `hp` in place.
    _ = try f.addJmp(gpa, bb_arm_a, bb_merge, &.{hp});
    _ = try f.addJmp(gpa, bb_arm_b, bb_merge, &.{c0f});

    const merged = try f.addBlockParam(gpa, bb_merge, .f32);
    _ = try f.appendInst(gpa, bb_merge, .store, .void, .{ .store = .{ .ptr = op, .val = merged, .off = 0, .flags = globalMemFlags(4) } });
    const next_iv = try f.appendInst(gpa, bb_merge, .add, .i32, .{ .bin = .{ .a = iv, .b = c1 } });
    _ = try f.addJmp(gpa, bb_merge, bb_hdr, &.{ next_iv, cand });

    _ = try f.addJmp(gpa, bb_exit, bb_after, &.{hp});
    const final_v = try f.addBlockParam(gpa, bb_after, .f32);
    _ = try f.appendInst(gpa, bb_after, .store, .void, .{ .store = .{ .ptr = op, .val = final_v, .off = 0, .flags = globalMemFlags(4) } });
    _ = try f.addRet(gpa, bb_after, &.{});

    var compiled = try emit_amdgcn.emitHsacoWithStats(gpa, &f, .{
        .workgroup_size = .{ 64, 1, 1 },
        .push_const_size = 12,
        .entry_name = "no_coalesce_internal_edge",
    });
    defer compiled.deinit(gpa);

    // Every emitted `v_add_f32` (cand = hp + 1.0) must NOT write directly into its source VGPR `hp`.
    const text = compiled.hsaco[0x200 .. 0x200 + compiled.code_bytes];
    const n_words = text.len / 4;
    var saw_fadd = false;
    var i: usize = 0;
    while (i < n_words) : (i += 1) {
        const w = std.mem.readInt(u32, text[i * 4 ..][0..4], .little);
        if ((w >> 25) == enc.Vop2.add_f32) {
            const vdst: u8 = @intCast((w >> 17) & 0xff);
            const vsrc1: u8 = @intCast((w >> 9) & 0xff);
            const src0: u9 = @intCast(w & 0x1ff);
            saw_fadd = true;
            try testing.expect(vdst != vsrc1);
            if (src0 >= 256) try testing.expect(vdst != @as(u8, @intCast(src0 - 256)));
        }
    }
    try testing.expect(saw_fadd);
}

test "amdgcn: knownLeadingZeros32 folds shared_addr offsets and reuses addr_cache shift" {
    const gpa = testing.allocator;
    const enc = emit_amdgcn.enc;
    var f = Func.init("shared_addr_lz_fold", gpu_target);
    defer f.deinit(gpa);

    const bb_entry = try f.addBlock(gpa);
    const bb_hdr = try f.addBlock(gpa);
    const bb_body = try f.addBlock(gpa);
    const bb_exit = try f.addBlock(gpa);

    const out_ptr = try f.appendInst(gpa, bb_entry, .gpu_push_const, .ptr, .{ .gpu_push_const = 0 });
    const tid = try f.appendInst(gpa, bb_entry, .gpu_builtin, .i32, .{ .gpu_builtin = .local_id_x });
    const c0 = try f.addIconst(gpa, bb_entry, .i32, 0);
    const c1 = try f.addIconst(gpa, bb_entry, .i32, 1);
    const c4_64 = try f.addIconst(gpa, bb_entry, .i64, 4);
    const c16 = try f.addIconst(gpa, bb_entry, .i32, 16);
    const c32 = try f.addIconst(gpa, bb_entry, .i32, 32);
    const c48 = try f.addIconst(gpa, bb_entry, .i32, 48);
    const c65 = try f.addIconst(gpa, bb_entry, .i32, 65);
    const c4 = try f.addIconst(gpa, bb_entry, .i32, 4);

    const slot_a = try f.addGpuSharedSlot(gpa, .{ .elem_ty = .i32, .len = 1024, .alignment = 4 });
    const slot_b = try f.addGpuSharedSlot(gpa, .{ .elem_ty = .i32, .len = 1040, .alignment = 4 });
    const sa_base = try f.appendInst(gpa, bb_entry, .gpu_shared_ptr, .ptr, .{ .slot_off = .{ .slot = slot_a, .off = 0 } });
    const sb_base = try f.appendInst(gpa, bb_entry, .gpu_shared_ptr, .ptr, .{ .slot_off = .{ .slot = slot_b, .off = 0 } });

    const ty = try f.appendInst(gpa, bb_entry, .div_u, .i32, .{ .bin = .{ .a = tid, .b = c16 } });
    const tx = try f.appendInst(gpa, bb_entry, .rem_u, .i32, .{ .bin = .{ .a = tid, .b = c16 } });
    const ty16 = try f.appendInst(gpa, bb_entry, .shl, .i32, .{ .bin = .{ .a = ty, .b = c4 } });

    const tid64 = try f.appendInst(gpa, bb_entry, .zext, .i64, .{ .un = .{ .a = tid } });
    const out_off = try f.appendInst(gpa, bb_entry, .mul, .i64, .{ .bin = .{ .a = tid64, .b = c4_64 } });
    const out_p = try f.appendInst(gpa, bb_entry, .ptr_add, .ptr, .{ .bin = .{ .a = out_ptr, .b = out_off } });

    // Initialize LDS slots so they are live and valid.
    var sh_fl = ir.MemFlags.fromAlign(4);
    sh_fl.addr_space = .shared;
    const sa_init = try f.appendInst(gpa, bb_entry, .ptr_add, .ptr, .{ .bin = .{ .a = sa_base, .b = out_off } });
    const sb_init = try f.appendInst(gpa, bb_entry, .ptr_add, .ptr, .{ .bin = .{ .a = sb_base, .b = out_off } });
    _ = try f.appendInst(gpa, bb_entry, .store, .void, .{ .store = .{ .ptr = sa_init, .val = tid, .off = 0, .flags = sh_fl } });
    _ = try f.appendInst(gpa, bb_entry, .store, .void, .{ .store = .{ .ptr = sb_init, .val = tid, .off = 0, .flags = sh_fl } });
    _ = try f.appendInst(gpa, bb_entry, .gpu_barrier, .void, .{ .gpu_barrier = .workgroup });
    _ = try f.addJmp(gpa, bb_entry, bb_hdr, &.{ c0, c0 });

    const kk = try f.addBlockParam(gpa, bb_hdr, .i32);
    const acc = try f.addBlockParam(gpa, bb_hdr, .i32);
    const cond = try f.appendInst(gpa, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = kk, .b = c16 } });
    _ = try f.addBrIf(gpa, bb_hdr, cond, bb_body, &.{}, bb_exit, &.{});

    // b_row = kk * 65 + tx (tz == 0, proven no-carry via lz: kk < 16, 65 const, tx = tid % 16)
    const kk65 = try f.appendInst(gpa, bb_body, .mul, .i32, .{ .bin = .{ .a = kk, .b = c65 } });
    const b_row = try f.appendInst(gpa, bb_body, .add, .i32, .{ .bin = .{ .a = kk65, .b = tx } });
    const b0_idx = b_row;
    const b1_idx = try f.appendInst(gpa, bb_body, .add, .i32, .{ .bin = .{ .a = b_row, .b = c16 } });
    const b2_idx = try f.appendInst(gpa, bb_body, .add, .i32, .{ .bin = .{ .a = b_row, .b = c32 } });
    const b3_idx = try f.appendInst(gpa, bb_body, .add, .i32, .{ .bin = .{ .a = b_row, .b = c48 } });

    const b0_p = try f.appendInst(gpa, bb_body, .ptr_add, .ptr, .{ .bin = .{ .a = sb_base, .b = try f.appendInst(gpa, bb_body, .mul, .i64, .{ .bin = .{ .a = try f.appendInst(gpa, bb_body, .zext, .i64, .{ .un = .{ .a = b0_idx } }), .b = c4_64 } }) } });
    const b1_p = try f.appendInst(gpa, bb_body, .ptr_add, .ptr, .{ .bin = .{ .a = sb_base, .b = try f.appendInst(gpa, bb_body, .mul, .i64, .{ .bin = .{ .a = try f.appendInst(gpa, bb_body, .zext, .i64, .{ .un = .{ .a = b1_idx } }), .b = c4_64 } }) } });
    const b2_p = try f.appendInst(gpa, bb_body, .ptr_add, .ptr, .{ .bin = .{ .a = sb_base, .b = try f.appendInst(gpa, bb_body, .mul, .i64, .{ .bin = .{ .a = try f.appendInst(gpa, bb_body, .zext, .i64, .{ .un = .{ .a = b2_idx } }), .b = c4_64 } }) } });
    const b3_p = try f.appendInst(gpa, bb_body, .ptr_add, .ptr, .{ .bin = .{ .a = sb_base, .b = try f.appendInst(gpa, bb_body, .mul, .i64, .{ .bin = .{ .a = try f.appendInst(gpa, bb_body, .zext, .i64, .{ .un = .{ .a = b3_idx } }), .b = c4_64 } }) } });

    const b0 = try f.appendInst(gpa, bb_body, .load, .i32, .{ .load = .{ .ptr = b0_p, .off = 0, .flags = sh_fl } });
    const b1 = try f.appendInst(gpa, bb_body, .load, .i32, .{ .load = .{ .ptr = b1_p, .off = 0, .flags = sh_fl } });
    const b2 = try f.appendInst(gpa, bb_body, .load, .i32, .{ .load = .{ .ptr = b2_p, .off = 0, .flags = sh_fl } });
    const b3 = try f.appendInst(gpa, bb_body, .load, .i32, .{ .load = .{ .ptr = b3_p, .off = 0, .flags = sh_fl } });

    // a_base = (ty << 4) + kk (tz == 0, proven no-carry via lz: ty = tid / 16, shl 4, kk < 16)
    const a_base = try f.appendInst(gpa, bb_body, .add, .i32, .{ .bin = .{ .a = ty16, .b = kk } });
    const a0_p = try f.appendInst(gpa, bb_body, .ptr_add, .ptr, .{ .bin = .{ .a = sa_base, .b = try f.appendInst(gpa, bb_body, .mul, .i64, .{ .bin = .{ .a = try f.appendInst(gpa, bb_body, .zext, .i64, .{ .un = .{ .a = a_base } }), .b = c4_64 } }) } });
    const a0 = try f.appendInst(gpa, bb_body, .load, .i32, .{ .load = .{ .ptr = a0_p, .off = 0, .flags = sh_fl } });
    const c256 = try f.addIconst(gpa, bb_body, .i32, 256);
    const a1_idx = try f.appendInst(gpa, bb_body, .add, .i32, .{ .bin = .{ .a = a_base, .b = c256 } });
    const a1_p = try f.appendInst(gpa, bb_body, .ptr_add, .ptr, .{ .bin = .{ .a = sa_base, .b = try f.appendInst(gpa, bb_body, .mul, .i64, .{ .bin = .{ .a = try f.appendInst(gpa, bb_body, .zext, .i64, .{ .un = .{ .a = a1_idx } }), .b = c4_64 } }) } });
    const a1 = try f.appendInst(gpa, bb_body, .load, .i32, .{ .load = .{ .ptr = a1_p, .off = 0, .flags = sh_fl } });
    const c512 = try f.addIconst(gpa, bb_body, .i32, 512);
    const a2_idx = try f.appendInst(gpa, bb_body, .add, .i32, .{ .bin = .{ .a = a_base, .b = c512 } });
    const a2_p = try f.appendInst(gpa, bb_body, .ptr_add, .ptr, .{ .bin = .{ .a = sa_base, .b = try f.appendInst(gpa, bb_body, .mul, .i64, .{ .bin = .{ .a = try f.appendInst(gpa, bb_body, .zext, .i64, .{ .un = .{ .a = a2_idx } }), .b = c4_64 } }) } });
    const a2 = try f.appendInst(gpa, bb_body, .load, .i32, .{ .load = .{ .ptr = a2_p, .off = 0, .flags = sh_fl } });
    const c768 = try f.addIconst(gpa, bb_body, .i32, 768);
    const a3_idx = try f.appendInst(gpa, bb_body, .add, .i32, .{ .bin = .{ .a = a_base, .b = c768 } });
    const a3_p = try f.appendInst(gpa, bb_body, .ptr_add, .ptr, .{ .bin = .{ .a = sa_base, .b = try f.appendInst(gpa, bb_body, .mul, .i64, .{ .bin = .{ .a = try f.appendInst(gpa, bb_body, .zext, .i64, .{ .un = .{ .a = a3_idx } }), .b = c4_64 } }) } });
    const a3 = try f.appendInst(gpa, bb_body, .load, .i32, .{ .load = .{ .ptr = a3_p, .off = 0, .flags = sh_fl } });

    var next_acc = try f.appendInst(gpa, bb_body, .add, .i32, .{ .bin = .{ .a = acc, .b = b0 } });
    next_acc = try f.appendInst(gpa, bb_body, .add, .i32, .{ .bin = .{ .a = next_acc, .b = b1 } });
    next_acc = try f.appendInst(gpa, bb_body, .add, .i32, .{ .bin = .{ .a = next_acc, .b = b2 } });
    next_acc = try f.appendInst(gpa, bb_body, .add, .i32, .{ .bin = .{ .a = next_acc, .b = b3 } });
    next_acc = try f.appendInst(gpa, bb_body, .add, .i32, .{ .bin = .{ .a = next_acc, .b = a0 } });
    next_acc = try f.appendInst(gpa, bb_body, .add, .i32, .{ .bin = .{ .a = next_acc, .b = a1 } });
    next_acc = try f.appendInst(gpa, bb_body, .add, .i32, .{ .bin = .{ .a = next_acc, .b = a2 } });
    next_acc = try f.appendInst(gpa, bb_body, .add, .i32, .{ .bin = .{ .a = next_acc, .b = a3 } });

    const next_kk = try f.appendInst(gpa, bb_body, .add, .i32, .{ .bin = .{ .a = kk, .b = c1 } });
    _ = try f.addJmp(gpa, bb_body, bb_hdr, &.{ next_kk, next_acc });

    _ = try f.appendInst(gpa, bb_exit, .store, .void, .{ .store = .{ .ptr = out_p, .val = acc, .off = 0, .flags = globalMemFlags(4) } });
    _ = try f.addRet(gpa, bb_exit, &.{});

    var compiled = try emit_amdgcn.emitHsacoWithStats(gpa, &f, .{
        .workgroup_size = .{ 256, 1, 1 },
        .push_const_size = 8,
        .entry_name = "shared_addr_lz_fold",
    });
    defer compiled.deinit(gpa);

    const text = compiled.hsaco[0x200 .. 0x200 + compiled.code_bytes];
    const n_words = text.len / 4;
    var ds_reads: u32 = 0;
    var lshl_in_body: u32 = 0;
    var saw_b_offsets: u8 = 0;
    var saw_a_offsets: u8 = 0;
    var in_ds_burst = false;
    var saw_cbranch_trampoline = false;
    var i: usize = 0;
    while (i < n_words) : (i += 1) {
        const w0 = std.mem.readInt(u32, text[i * 4 ..][0..4], .little);
        // Detect `s_cbranch_scc0 +1; s_branch +1; s_branch <target>` trampoline.
        if (i + 2 < n_words) {
            const w1 = std.mem.readInt(u32, text[(i + 1) * 4 ..][0..4], .little);
            const w2 = std.mem.readInt(u32, text[(i + 2) * 4 ..][0..4], .little);
            if (w0 == enc.sopp(enc.Sopp.cbranch_scc0, 1) and
                w1 == enc.sopp(enc.Sopp.branch, 1) and
                (w2 >> 16) == ((@as(u32, 0b101111111) << 7) | enc.Sopp.branch))
            {
                saw_cbranch_trampoline = true;
            }
        }
        // Check DS instructions (64-bit).
        if ((w0 >> 26) == 0b110110) {
            const op: u8 = @intCast((w0 >> 17) & 0xff);
            const off: u16 = @intCast(w0 & 0xffff);
            if (op == enc.Ds.read_b32) {
                ds_reads += 1;
                in_ds_burst = true;
                switch (off) {
                    4096 => saw_b_offsets |= 1,
                    4160 => saw_b_offsets |= 2,
                    4224 => saw_b_offsets |= 4,
                    4288 => saw_b_offsets |= 8,
                    0 => saw_a_offsets |= 1,
                    1024 => saw_a_offsets |= 2,
                    2048 => saw_a_offsets |= 4,
                    3072 => saw_a_offsets |= 8,
                    else => {},
                }
            }
            i += 1;
            continue;
        }
        if (in_ds_burst and (w0 >> 25) == enc.Vop2.lshlrev_b32) {
            lshl_in_body += 1;
        }
    }
    try testing.expectEqual(@as(u32, 8), ds_reads);
    try testing.expectEqual(@as(u8, 0b1111), saw_b_offsets);
    try testing.expectEqual(@as(u8, 0b1111), saw_a_offsets);
    // Only 1 shift for `a_base` after the first `b0` read (b0 shifted before `in_ds_burst`, then reused for b1..b3; a0 shifts once, reused for a1..a3).
    try testing.expectEqual(@as(u32, 1), lshl_in_body);
    try testing.expect(!saw_cbranch_trampoline);
}

test "amdgcn: knownLeadingZeros32 does not fold unguarded wrapping add into shared_addr" {
    const gpa = testing.allocator;
    const enc = emit_amdgcn.enc;
    var f = Func.init("shared_addr_no_fold_wrap", gpu_target);
    defer f.deinit(gpa);

    const bb0 = try f.addBlock(gpa);
    const out_ptr = try f.appendInst(gpa, bb0, .gpu_push_const, .ptr, .{ .gpu_push_const = 0 });
    const raw_idx = try f.appendInst(gpa, bb0, .gpu_push_const, .i32, .{ .gpu_push_const = 8 });
    const tid = try f.appendInst(gpa, bb0, .gpu_builtin, .i32, .{ .gpu_builtin = .local_id_x });
    const c16 = try f.addIconst(gpa, bb0, .i32, 16);
    const c4_64 = try f.addIconst(gpa, bb0, .i64, 4);
    const slot = try f.addGpuSharedSlot(gpa, .{ .elem_ty = .i32, .len = 256, .alignment = 4 });
    const sb = try f.appendInst(gpa, bb0, .gpu_shared_ptr, .ptr, .{ .slot_off = .{ .slot = slot, .off = 0 } });
    var sh_fl = ir.MemFlags.fromAlign(4);
    sh_fl.addr_space = .shared;

    // `base = raw_idx + tid` has lz == 0 and tz == 0, so `base + 16` can wrap u32 and MUST NOT fold.
    const base = try f.appendInst(gpa, bb0, .add, .i32, .{ .bin = .{ .a = raw_idx, .b = tid } });
    const idx_p16 = try f.appendInst(gpa, bb0, .add, .i32, .{ .bin = .{ .a = base, .b = c16 } });
    const p = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = sb, .b = try f.appendInst(gpa, bb0, .mul, .i64, .{ .bin = .{ .a = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = idx_p16 } }), .b = c4_64 } }) } });
    const v = try f.appendInst(gpa, bb0, .load, .i32, .{ .load = .{ .ptr = p, .off = 0, .flags = sh_fl } });
    const out_p = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = out_ptr, .b = try f.appendInst(gpa, bb0, .mul, .i64, .{ .bin = .{ .a = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = tid } }), .b = c4_64 } }) } });
    _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = out_p, .val = v, .off = 0, .flags = globalMemFlags(4) } });
    _ = try f.addRet(gpa, bb0, &.{});

    var compiled = try emit_amdgcn.emitHsacoWithStats(gpa, &f, .{
        .workgroup_size = .{ 64, 1, 1 },
        .push_const_size = 12,
        .entry_name = "shared_addr_no_fold_wrap",
    });
    defer compiled.deinit(gpa);

    const text = compiled.hsaco[0x200 .. 0x200 + compiled.code_bytes];
    const n_words = text.len / 4;
    var saw_ds_read = false;
    var i: usize = 0;
    while (i + 1 < n_words) : (i += 1) {
        const w0 = std.mem.readInt(u32, text[i * 4 ..][0..4], .little);
        if ((w0 >> 26) == 0b110110) {
            const op: u8 = @intCast((w0 >> 17) & 0xff);
            const off: u16 = @intCast(w0 & 0xffff);
            if (op == enc.Ds.read_b32) {
                saw_ds_read = true;
                try testing.expectEqual(@as(u16, 0), off);
            }
            i += 1;
        }
    }
    try testing.expect(saw_ds_read);
}

test "amdgcn: branchUpperBoundLz32 supports flipped ugt and false-edge uge guards" {
    const gpa = testing.allocator;
    const enc = emit_amdgcn.enc;
    var f = Func.init("shared_addr_branch_guard_variants", gpu_target);
    defer f.deinit(gpa);

    const bb_entry = try f.addBlock(gpa);
    const bb_guard1 = try f.addBlock(gpa);
    const bb_body = try f.addBlock(gpa);
    const bb_exit = try f.addBlock(gpa);

    const out_ptr = try f.appendInst(gpa, bb_entry, .gpu_push_const, .ptr, .{ .gpu_push_const = 0 });
    const x = try f.appendInst(gpa, bb_entry, .gpu_push_const, .i32, .{ .gpu_push_const = 8 });
    const tid = try f.appendInst(gpa, bb_entry, .gpu_builtin, .i32, .{ .gpu_builtin = .local_id_x });
    const c16 = try f.addIconst(gpa, bb_entry, .i32, 16);
    const c32 = try f.addIconst(gpa, bb_entry, .i32, 32);
    const c4_64 = try f.addIconst(gpa, bb_entry, .i64, 4);
    const slot = try f.addGpuSharedSlot(gpa, .{ .elem_ty = .i32, .len = 256, .alignment = 4 });
    const sb = try f.appendInst(gpa, bb_entry, .gpu_shared_ptr, .ptr, .{ .slot_off = .{ .slot = slot, .off = 0 } });
    var sh_fl = ir.MemFlags.fromAlign(4);
    sh_fl.addr_space = .shared;

    // Guard 1: false edge of `x >= 16` => `x < 16` (`lz(x) >= 28`).
    const ge16 = try f.appendInst(gpa, bb_entry, .icmp, .i1, .{ .icmp = .{ .cond = .uge, .a = x, .b = c16 } });
    _ = try f.addBrIf(gpa, bb_entry, ge16, bb_exit, &.{}, bb_guard1, &.{});

    // Guard 2: true edge of `32 > tid` => `tid < 32`.
    const gt_tid = try f.appendInst(gpa, bb_guard1, .icmp, .i1, .{ .icmp = .{ .cond = .ugt, .a = c32, .b = tid } });
    _ = try f.addBrIf(gpa, bb_guard1, gt_tid, bb_body, &.{}, bb_exit, &.{});

    const base = try f.appendInst(gpa, bb_body, .add, .i32, .{ .bin = .{ .a = x, .b = tid } });
    const idx_p16 = try f.appendInst(gpa, bb_body, .add, .i32, .{ .bin = .{ .a = base, .b = c16 } });
    const p = try f.appendInst(gpa, bb_body, .ptr_add, .ptr, .{ .bin = .{ .a = sb, .b = try f.appendInst(gpa, bb_body, .mul, .i64, .{ .bin = .{ .a = try f.appendInst(gpa, bb_body, .zext, .i64, .{ .un = .{ .a = idx_p16 } }), .b = c4_64 } }) } });
    const v = try f.appendInst(gpa, bb_body, .load, .i32, .{ .load = .{ .ptr = p, .off = 0, .flags = sh_fl } });
    const out_p = try f.appendInst(gpa, bb_body, .ptr_add, .ptr, .{ .bin = .{ .a = out_ptr, .b = try f.appendInst(gpa, bb_body, .mul, .i64, .{ .bin = .{ .a = try f.appendInst(gpa, bb_body, .zext, .i64, .{ .un = .{ .a = tid } }), .b = c4_64 } }) } });
    _ = try f.appendInst(gpa, bb_body, .store, .void, .{ .store = .{ .ptr = out_p, .val = v, .off = 0, .flags = globalMemFlags(4) } });
    _ = try f.addJmp(gpa, bb_body, bb_exit, &.{});
    _ = try f.addRet(gpa, bb_exit, &.{});

    var compiled = try emit_amdgcn.emitHsacoWithStats(gpa, &f, .{
        .workgroup_size = .{ 64, 1, 1 },
        .push_const_size = 12,
        .entry_name = "shared_addr_branch_guard_variants",
    });
    defer compiled.deinit(gpa);

    const text = compiled.hsaco[0x200 .. 0x200 + compiled.code_bytes];
    const n_words = text.len / 4;
    var saw_off64 = false;
    var i: usize = 0;
    while (i + 1 < n_words) : (i += 1) {
        const w0 = std.mem.readInt(u32, text[i * 4 ..][0..4], .little);
        if ((w0 >> 26) == 0b110110) {
            const op: u8 = @intCast((w0 >> 17) & 0xff);
            const off: u16 = @intCast(w0 & 0xffff);
            if (op == enc.Ds.read_b32 and off == 64) saw_off64 = true;
            i += 1;
        }
    }
    try testing.expect(saw_off64);
}

test "amdgcn: shared_addr addr_cache invalidates across intervening ALU op" {
    const gpa = testing.allocator;
    const enc = emit_amdgcn.enc;
    var f = Func.init("shared_addr_cache_invalidate", gpu_target);
    defer f.deinit(gpa);

    const bb0 = try f.addBlock(gpa);
    const out_ptr = try f.appendInst(gpa, bb0, .gpu_push_const, .ptr, .{ .gpu_push_const = 0 });
    const tid = try f.appendInst(gpa, bb0, .gpu_builtin, .i32, .{ .gpu_builtin = .local_id_x });
    const c16 = try f.addIconst(gpa, bb0, .i32, 16);
    const c32 = try f.addIconst(gpa, bb0, .i32, 32);
    const c4_64 = try f.addIconst(gpa, bb0, .i64, 4);
    const slot = try f.addGpuSharedSlot(gpa, .{ .elem_ty = .i32, .len = 2048, .alignment = 4 });
    const sb = try f.appendInst(gpa, bb0, .gpu_shared_ptr, .ptr, .{ .slot_off = .{ .slot = slot, .off = 0 } });
    var sh_fl = ir.MemFlags.fromAlign(4);
    sh_fl.addr_space = .shared;

    const p0 = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = sb, .b = try f.appendInst(gpa, bb0, .mul, .i64, .{ .bin = .{ .a = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = tid } }), .b = c4_64 } }) } });
    const p1 = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = sb, .b = try f.appendInst(gpa, bb0, .mul, .i64, .{ .bin = .{ .a = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = try f.appendInst(gpa, bb0, .add, .i32, .{ .bin = .{ .a = tid, .b = c16 } }) } }), .b = c4_64 } }) } });
    const p2 = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = sb, .b = try f.appendInst(gpa, bb0, .mul, .i64, .{ .bin = .{ .a = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = try f.appendInst(gpa, bb0, .add, .i32, .{ .bin = .{ .a = tid, .b = c32 } }) } }), .b = c4_64 } }) } });

    const v0 = try f.appendInst(gpa, bb0, .load, .i32, .{ .load = .{ .ptr = p0, .off = 0, .flags = sh_fl } });
    const v1 = try f.appendInst(gpa, bb0, .load, .i32, .{ .load = .{ .ptr = p1, .off = 0, .flags = sh_fl } });
    // Intervening non-fused ALU op must invalidate `addr_cache` (could clobber `sc_v2`).
    const mix = try f.appendInst(gpa, bb0, .add, .i32, .{ .bin = .{ .a = v0, .b = v1 } });
    const v2 = try f.appendInst(gpa, bb0, .load, .i32, .{ .load = .{ .ptr = p2, .off = 0, .flags = sh_fl } });
    const sum = try f.appendInst(gpa, bb0, .add, .i32, .{ .bin = .{ .a = mix, .b = v2 } });
    const out_p = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = out_ptr, .b = try f.appendInst(gpa, bb0, .mul, .i64, .{ .bin = .{ .a = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = tid } }), .b = c4_64 } }) } });
    _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = out_p, .val = sum, .off = 0, .flags = globalMemFlags(4) } });
    _ = try f.addRet(gpa, bb0, &.{});

    var compiled = try emit_amdgcn.emitHsacoWithStats(gpa, &f, .{
        .workgroup_size = .{ 64, 1, 1 },
        .push_const_size = 8,
        .entry_name = "shared_addr_cache_invalidate",
    });
    defer compiled.deinit(gpa);

    const text = compiled.hsaco[0x200 .. 0x200 + compiled.code_bytes];
    const n_words = text.len / 4;
    var lshl_before_last_ds: u32 = 0;
    var ds_read_count: u32 = 0;
    var lshl_between_1_2: u32 = 0;
    var lshl_between_2_3: u32 = 0;
    var i: usize = 0;
    while (i < n_words) : (i += 1) {
        const w0 = std.mem.readInt(u32, text[i * 4 ..][0..4], .little);
        if ((w0 >> 26) == 0b110110) {
            if (((w0 >> 17) & 0xff) == enc.Ds.read_b32) ds_read_count += 1;
            i += 1;
            continue;
        }
        if ((w0 >> 25) == enc.Vop2.lshlrev_b32) {
            if (ds_read_count < 3) lshl_before_last_ds += 1;
            if (ds_read_count == 1) lshl_between_1_2 += 1;
            if (ds_read_count == 2) lshl_between_2_3 += 1;
        }
    }
    try testing.expectEqual(@as(u32, 3), ds_read_count);
    // Shift #1 for v0 (reused by v1), invalidated by `mix = v0 + v1`, Shift #2 for v2.
    try testing.expectEqual(@as(u32, 2), lshl_before_last_ds);
    try testing.expectEqual(@as(u32, 0), lshl_between_1_2);
    try testing.expectEqual(@as(u32, 1), lshl_between_2_3);
}

test "amdgcn: branchUpperBoundLz32 does not walk backedge into entry block bb0" {
    const gpa = testing.allocator;
    const enc = emit_amdgcn.enc;
    var f = Func.init("branch_guard_no_entry_backedge", gpu_target);
    defer f.deinit(gpa);

    // Entry block `bb0` is a do-while loop header whose sole explicit predecessor is latch `bb1`.
    // Wait: `bb0` cannot have block params in ZestSSA entry? Use a single push-const `x` whose
    // latch `bb1` checks `x < 16` and jumps back to `bb0` (iteration 0 can have ANY `x`!).
    const bb0 = try f.addBlock(gpa);
    const bb1 = try f.addBlock(gpa);
    const bb_exit = try f.addBlock(gpa);

    const out_ptr = try f.appendInst(gpa, bb0, .gpu_push_const, .ptr, .{ .gpu_push_const = 0 });
    const x = try f.appendInst(gpa, bb0, .gpu_push_const, .i32, .{ .gpu_push_const = 8 });
    const tid = try f.appendInst(gpa, bb0, .gpu_builtin, .i32, .{ .gpu_builtin = .local_id_x });
    const c16 = try f.addIconst(gpa, bb0, .i32, 16);
    const c4_64 = try f.addIconst(gpa, bb0, .i64, 4);
    const slot = try f.addGpuSharedSlot(gpa, .{ .elem_ty = .i32, .len = 256, .alignment = 4 });
    const sb = try f.appendInst(gpa, bb0, .gpu_shared_ptr, .ptr, .{ .slot_off = .{ .slot = slot, .off = 0 } });
    var sh_fl = ir.MemFlags.fromAlign(4);
    sh_fl.addr_space = .shared;

    // `base = x + tid` has lz == 0 and tz == 0 on entry (iteration 0), so `base + 16` may wrap u32.
    const base = try f.appendInst(gpa, bb0, .add, .i32, .{ .bin = .{ .a = x, .b = tid } });
    const idx_p16 = try f.appendInst(gpa, bb0, .add, .i32, .{ .bin = .{ .a = base, .b = c16 } });
    const p = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = sb, .b = try f.appendInst(gpa, bb0, .mul, .i64, .{ .bin = .{ .a = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = idx_p16 } }), .b = c4_64 } }) } });
    const v = try f.appendInst(gpa, bb0, .load, .i32, .{ .load = .{ .ptr = p, .off = 0, .flags = sh_fl } });
    const out_p = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = out_ptr, .b = try f.appendInst(gpa, bb0, .mul, .i64, .{ .bin = .{ .a = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = tid } }), .b = c4_64 } }) } });
    _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = out_p, .val = v, .off = 0, .flags = globalMemFlags(4) } });
    _ = try f.addJmp(gpa, bb0, bb1, &.{});

    // Latch `bb1`: branches back to `bb0` on `x < 16` (does NOT dominate iteration 0 of `bb0`!).
    const lt16 = try f.appendInst(gpa, bb1, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = x, .b = c16 } });
    _ = try f.addBrIf(gpa, bb1, lt16, bb0, &.{}, bb_exit, &.{});
    _ = try f.addRet(gpa, bb_exit, &.{});

    var compiled = try emit_amdgcn.emitHsacoWithStats(gpa, &f, .{
        .workgroup_size = .{ 64, 1, 1 },
        .push_const_size = 12,
        .entry_name = "branch_guard_no_entry_backedge",
    });
    defer compiled.deinit(gpa);

    const text = compiled.hsaco[0x200 .. 0x200 + compiled.code_bytes];
    const n_words = text.len / 4;
    var saw_ds_read = false;
    var i: usize = 0;
    while (i + 1 < n_words) : (i += 1) {
        const w0 = std.mem.readInt(u32, text[i * 4 ..][0..4], .little);
        if ((w0 >> 26) == 0b110110) {
            const op: u8 = @intCast((w0 >> 17) & 0xff);
            const off: u16 = @intCast(w0 & 0xffff);
            if (op == enc.Ds.read_b32) {
                saw_ds_read = true;
                try testing.expectEqual(@as(u16, 0), off);
            }
            i += 1;
        }
    }
    try testing.expect(saw_ds_read);
}

test "amdgcn: shared_addr fusion preserves non-inline iconst still used elsewhere" {
    const gpa = testing.allocator;
    const enc = emit_amdgcn.enc;
    var f = Func.init("shared_addr_keep_live_iconst", gpu_target);
    defer f.deinit(gpa);

    const bb0 = try f.addBlock(gpa);
    const out_ptr = try f.appendInst(gpa, bb0, .gpu_push_const, .ptr, .{ .gpu_push_const = 0 });
    const tid = try f.appendInst(gpa, bb0, .gpu_builtin, .i32, .{ .gpu_builtin = .local_id_x });
    const c256 = try f.addIconst(gpa, bb0, .i32, 256);
    const c4_64 = try f.addIconst(gpa, bb0, .i64, 4);
    const slot = try f.addGpuSharedSlot(gpa, .{ .elem_ty = .i32, .len = 1024, .alignment = 4 });
    const sb = try f.appendInst(gpa, bb0, .gpu_shared_ptr, .ptr, .{ .slot_off = .{ .slot = slot, .off = 0 } });
    var sh_fl = ir.MemFlags.fromAlign(4);
    sh_fl.addr_space = .shared;

    // `c256` is folded into `ds_read_b32 offset:1024` AND still used by `add(v, c256)`.
    const idx_p256 = try f.appendInst(gpa, bb0, .add, .i32, .{ .bin = .{ .a = tid, .b = c256 } });
    const p = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = sb, .b = try f.appendInst(gpa, bb0, .mul, .i64, .{ .bin = .{ .a = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = idx_p256 } }), .b = c4_64 } }) } });
    const v = try f.appendInst(gpa, bb0, .load, .i32, .{ .load = .{ .ptr = p, .off = 0, .flags = sh_fl } });
    const res = try f.appendInst(gpa, bb0, .add, .i32, .{ .bin = .{ .a = v, .b = c256 } });
    const out_p = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = out_ptr, .b = try f.appendInst(gpa, bb0, .mul, .i64, .{ .bin = .{ .a = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = tid } }), .b = c4_64 } }) } });
    _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = out_p, .val = res, .off = 0, .flags = globalMemFlags(4) } });
    _ = try f.addRet(gpa, bb0, &.{});

    var compiled = try emit_amdgcn.emitHsacoWithStats(gpa, &f, .{
        .workgroup_size = .{ 64, 1, 1 },
        .push_const_size = 8,
        .entry_name = "shared_addr_keep_live_iconst",
    });
    defer compiled.deinit(gpa);

    const text = compiled.hsaco[0x200 .. 0x200 + compiled.code_bytes];
    const n_words = text.len / 4;
    var saw_off1024 = false;
    var saw_lit256 = false;
    var i: usize = 0;
    while (i < n_words) : (i += 1) {
        const w0 = std.mem.readInt(u32, text[i * 4 ..][0..4], .little);
        if ((w0 >> 26) == 0b110110) {
            if (((w0 >> 17) & 0xff) == enc.Ds.read_b32 and @as(u16, @intCast(w0 & 0xffff)) == 1024) {
                saw_off1024 = true;
            }
            i += 1;
            continue;
        }
        // `s_mov_b32 sN, lit` (SOP1: 0b101111101, op=0, src0=255) followed by literal 256.
        if (i + 1 < n_words and (w0 >> 23) == 0b101111101 and ((w0 >> 8) & 0xff) == 0 and (w0 & 0xff) == 0xff) {
            const lit = std.mem.readInt(u32, text[(i + 1) * 4 ..][0..4], .little);
            if (lit == 256) saw_lit256 = true;
            i += 1;
        }
    }
    try testing.expect(saw_off1024);
    try testing.expect(saw_lit256);
}

fn skipExtraWord(w0: u32) bool {
    // 64-bit encodings: DS(110110), FLAT/GLOBAL(110111), VOP3(110100), SMEM(110000).
    const top6 = w0 >> 26;
    if (top6 == 0b110110 or top6 == 0b110111 or top6 == 0b110100 or top6 == 0b110000) return true;
    // VOP1 (`0b0111111`), VOPC (`0b0111110`), VOP2 (`bit31==0`, op<`0x3e`) with literal `0xff` or DPP `0xfa`.
    if ((w0 >> 25) == 0b0111111 and ((w0 & 0x1ff) == 0xff or (w0 & 0x1ff) == 0xfa)) return true;
    if ((w0 >> 25) == 0b0111110 and ((w0 & 0x1ff) == 0xff or (w0 & 0x1ff) == 0xfa)) return true;
    if ((w0 >> 31) == 0 and ((w0 >> 25) & 0x3f) < 0x3e and ((w0 & 0x1ff) == 0xff or (w0 & 0x1ff) == 0xfa)) return true;
    // SOP1 (`0b101111101`), SOPC (`0b101111110`), SOP2 (`0b10`, op<`0x3c`) with literal `0xff`.
    if ((w0 >> 23) == 0b101111101 and (w0 & 0xff) == 0xff) return true;
    if ((w0 >> 23) == 0b101111110 and ((w0 & 0xff) == 0xff or ((w0 >> 8) & 0xff) == 0xff)) return true;
    if ((w0 >> 30) == 0b10 and ((w0 >> 23) & 0x7f) < 0x3c and ((w0 & 0xff) == 0xff or ((w0 >> 8) & 0xff) == 0xff)) return true;
    return false;
}

fn hasSmovInlineImm(text: []const u8, imm: u32) bool {
    const enc = emit_amdgcn.enc;
    const src_code = enc.inlineConst(imm) orelse return false;
    const n_words = text.len / 4;
    var i: usize = 0;
    while (i < n_words) : (i += 1) {
        const w0 = std.mem.readInt(u32, text[i * 4 ..][0..4], .little);
        if ((w0 >> 23) == 0b101111101 and ((w0 >> 8) & 0xff) == 0 and (w0 & 0xff) == src_code) {
            return true;
        }
        if (skipExtraWord(w0)) i += 1;
    }
    return false;
}

fn hasVop2AndLit(text: []const u8, lit_val: u32) bool {
    const n_words = text.len / 4;
    var i: usize = 0;
    while (i < n_words) : (i += 1) {
        const w0 = std.mem.readInt(u32, text[i * 4 ..][0..4], .little);
        if (i + 1 < n_words and (w0 >> 25) == 0x13 and (w0 & 0x1ff) == 0xff) {
            const lit = std.mem.readInt(u32, text[(i + 1) * 4 ..][0..4], .little);
            if (lit == lit_val) return true;
            i += 1;
        } else if (skipExtraWord(w0)) {
            i += 1;
        }
    }
    return false;
}

fn countNonPrologueVgprMovs(text: []const u8) u32 {
    var cnt: u32 = 0;
    const n_words = text.len / 4;
    var i: usize = 0;
    while (i < n_words) : (i += 1) {
        const w0 = std.mem.readInt(u32, text[i * 4 ..][0..4], .little);
        if ((w0 >> 25) == 0b0111111 and ((w0 >> 9) & 0xff) == 0x01 and (w0 & 0x1ff) > 256) {
            cnt += 1;
        }
        if (skipExtraWord(w0)) i += 1;
    }
    return cnt;
}

fn countVgprMovCopies(text: []const u8) u32 {
    var cnt: u32 = 0;
    const n_words = text.len / 4;
    var i: usize = 0;
    while (i < n_words) : (i += 1) {
        const w0 = std.mem.readInt(u32, text[i * 4 ..][0..4], .little);
        // VOP1 `v_mov_b32 vdst, vsrc`: bit31=0, bits[24:17]=0x3f, op(bits[16:9])=0x01, src0(bits[8:0])>=256.
        if ((w0 >> 25) == 0b0111111 and ((w0 >> 9) & 0xff) == 0x01 and (w0 & 0x1ff) >= 256) {
            cnt += 1;
        }
        if (skipExtraWord(w0)) i += 1;
    }
    return cnt;
}

fn hasVop3Op(text: []const u8, target_op: u10) bool {
    const n_words = text.len / 4;
    var i: usize = 0;
    while (i < n_words) : (i += 1) {
        const w0 = std.mem.readInt(u32, text[i * 4 ..][0..4], .little);
        // VOP3A/B prefix is `0b110100` (bits 31..26); opcode is bits 25..16.
        if ((w0 >> 26) == 0b110100) {
            const op: u10 = @intCast((w0 >> 16) & 0x3ff);
            if (op == target_op) return true;
            i += 1;
        } else if (skipExtraWord(w0)) {
            i += 1;
        }
    }
    return false;
}

test "amdgcn: nested loop outer-inner accumulator coalescing eliminates header copies and shrinks VGPRs" {
    const gpa = testing.allocator;
    var f = Func.init("nested_accum_coalesce", gpu_target);
    defer f.deinit(gpa);

    const bb0 = try f.addBlock(gpa);
    const outer_hdr = try f.addBlock(gpa);
    const outer_body = try f.addBlock(gpa);
    const inner_hdr = try f.addBlock(gpa);
    const inner_body = try f.addBlock(gpa);
    const outer_latch = try f.addBlock(gpa);
    const exit_bb = try f.addBlock(gpa);

    const out_ptr = try f.appendInst(gpa, bb0, .gpu_push_const, .ptr, .{ .gpu_push_const = 0 });
    const k_lim = try f.appendInst(gpa, bb0, .gpu_push_const, .i32, .{ .gpu_push_const = 8 });
    const tid = try f.appendInst(gpa, bb0, .gpu_builtin, .i32, .{ .gpu_builtin = .local_id_x });
    const c0 = try f.addIconst(gpa, bb0, .i32, 0);
    const c1 = try f.addIconst(gpa, bb0, .i32, 1);
    const c4_64 = try f.addIconst(gpa, bb0, .i64, 4);
    const f0 = try f.addFconst(gpa, bb0, .f32, 0.0);
    const f1 = try f.addFconst(gpa, bb0, .f32, 1.0);
    const f2 = try f.addFconst(gpa, bb0, .f32, 2.0);
    const tid_f = try f.appendInst(gpa, bb0, .int_to_float_s, .f32, .{ .un = .{ .a = tid } });

    const N: usize = 8;
    var init_outer: [N + 1]ir.InstId = undefined;
    init_outer[0] = c0;
    for (0..N) |j| init_outer[j + 1] = f0;
    _ = try f.addJmp(gpa, bb0, outer_hdr, &init_outer);

    const o_tk = try f.addBlockParam(gpa, outer_hdr, .i32);
    var o_accs: [N]ir.InstId = undefined;
    for (0..N) |j| o_accs[j] = try f.addBlockParam(gpa, outer_hdr, .f32);
    const o_cond = try f.appendInst(gpa, outer_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = o_tk, .b = k_lim } });
    var o_exit_args: [N]ir.InstId = undefined;
    for (0..N) |j| o_exit_args[j] = o_accs[j];
    _ = try f.addBrIf(gpa, outer_hdr, o_cond, outer_body, &.{}, exit_bb, &o_exit_args);

    var init_inner: [N + 1]ir.InstId = undefined;
    init_inner[0] = c0;
    for (0..N) |j| init_inner[j + 1] = o_accs[j];
    _ = try f.addJmp(gpa, outer_body, inner_hdr, &init_inner);

    const i_kk = try f.addBlockParam(gpa, inner_hdr, .i32);
    var i_accs: [N]ir.InstId = undefined;
    for (0..N) |j| i_accs[j] = try f.addBlockParam(gpa, inner_hdr, .f32);
    const i_cond = try f.appendInst(gpa, inner_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = i_kk, .b = k_lim } });
    var i_exit_args: [N]ir.InstId = undefined;
    for (0..N) |j| i_exit_args[j] = i_accs[j];
    _ = try f.addBrIf(gpa, inner_hdr, i_cond, inner_body, &.{}, outer_latch, &i_exit_args);

    const i_kk_next = try f.appendInst(gpa, inner_body, .add, .i32, .{ .bin = .{ .a = i_kk, .b = c1 } });
    var next_inner: [N + 1]ir.InstId = undefined;
    next_inner[0] = i_kk_next;
    for (0..N) |j| {
        const scale = if ((j & 1) == 0) f1 else f2;
        const term = try f.appendInst(gpa, inner_body, .fmul, .f32, .{ .bin = .{ .a = tid_f, .b = scale } });
        next_inner[j + 1] = try f.appendInst(gpa, inner_body, .fadd, .f32, .{ .bin = .{ .a = i_accs[j], .b = term } });
    }
    _ = try f.addJmp(gpa, inner_body, inner_hdr, &next_inner);

    var l_accs: [N]ir.InstId = undefined;
    for (0..N) |j| l_accs[j] = try f.addBlockParam(gpa, outer_latch, .f32);
    const o_tk_next = try f.appendInst(gpa, outer_latch, .add, .i32, .{ .bin = .{ .a = o_tk, .b = c1 } });
    var next_outer: [N + 1]ir.InstId = undefined;
    next_outer[0] = o_tk_next;
    for (0..N) |j| next_outer[j + 1] = l_accs[j];
    _ = try f.addJmp(gpa, outer_latch, outer_hdr, &next_outer);

    var e_accs: [N]ir.InstId = undefined;
    for (0..N) |j| e_accs[j] = try f.addBlockParam(gpa, exit_bb, .f32);
    var sum = e_accs[0];
    for (1..N) |j| {
        sum = try f.appendInst(gpa, exit_bb, .fadd, .f32, .{ .bin = .{ .a = sum, .b = e_accs[j] } });
    }
    const off = try f.appendInst(gpa, exit_bb, .mul, .i64, .{ .bin = .{ .a = try f.appendInst(gpa, exit_bb, .zext, .i64, .{ .un = .{ .a = tid } }), .b = c4_64 } });
    const dst_p = try f.appendInst(gpa, exit_bb, .ptr_add, .ptr, .{ .bin = .{ .a = out_ptr, .b = off } });
    _ = try f.appendInst(gpa, exit_bb, .store, .void, .{ .store = .{ .ptr = dst_p, .val = sum, .off = 0, .flags = globalMemFlags(4) } });
    _ = try f.addRet(gpa, exit_bb, &.{});

    var compiled = try emit_amdgcn.emitHsacoWithStats(gpa, &f, .{
        .workgroup_size = .{ 64, 1, 1 },
        .push_const_size = 16,
        .entry_name = "nested_accum_coalesce",
    });
    defer compiled.deinit(gpa);

    const text = compiled.hsaco[0x200 .. 0x200 + compiled.code_bytes];
    // Count VGPR->VGPR moves excluding prologue `v1, v0` (local_id_x capture).
    var accum_movs: u32 = 0;
    const nw = text.len / 4;
    var ii: usize = 0;
    while (ii < nw) : (ii += 1) {
        const w0 = std.mem.readInt(u32, text[ii * 4 ..][0..4], .little);
        if ((w0 >> 25) == 0b0111111 and ((w0 >> 9) & 0xff) == 0x01 and (w0 & 0x1ff) > 256) {
            accum_movs += 1;
        }
        if (skipExtraWord(w0)) ii += 1;
    }
    // With outer<->inner<->exit coalescing, all 8 accumulators stay in 8 single VGPRs with 0 header/exit v_mov_b32 copies!
    try testing.expectEqual(@as(u32, 0), accum_movs);
    // Total VGPRs: v0 (tid) + v1 (tid copy) + v2 (tid_f) + 8 accs + scratch <= 18 (without nested coalescing: >= 24).
    try testing.expect(compiled.vgpr_count <= 18);
}

test "amdgcn: nested loop does not coalesce outer_hp when outer_hp is still read after inner loop" {
    const gpa = testing.allocator;
    var f = Func.init("nested_accum_no_clobber", gpu_target);
    defer f.deinit(gpa);

    const bb0 = try f.addBlock(gpa);
    const outer_hdr = try f.addBlock(gpa);
    const inner_hdr = try f.addBlock(gpa);
    const inner_body = try f.addBlock(gpa);
    const outer_latch = try f.addBlock(gpa);
    const exit_bb = try f.addBlock(gpa);

    const out_ptr = try f.appendInst(gpa, bb0, .gpu_push_const, .ptr, .{ .gpu_push_const = 0 });
    const k_lim = try f.appendInst(gpa, bb0, .gpu_push_const, .i32, .{ .gpu_push_const = 8 });
    const tid = try f.appendInst(gpa, bb0, .gpu_builtin, .i32, .{ .gpu_builtin = .local_id_x });
    const c0 = try f.addIconst(gpa, bb0, .i32, 0);
    const c1 = try f.addIconst(gpa, bb0, .i32, 1);
    const c4_64 = try f.addIconst(gpa, bb0, .i64, 4);
    const f0 = try f.addFconst(gpa, bb0, .f32, 0.0);
    const tid_f = try f.appendInst(gpa, bb0, .int_to_float_s, .f32, .{ .un = .{ .a = tid } });

    _ = try f.addJmp(gpa, bb0, outer_hdr, &.{ c0, f0 });

    const o_tk = try f.addBlockParam(gpa, outer_hdr, .i32);
    const o_acc = try f.addBlockParam(gpa, outer_hdr, .f32);
    const o_cond = try f.appendInst(gpa, outer_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = o_tk, .b = k_lim } });
    _ = try f.addBrIf(gpa, outer_hdr, o_cond, inner_hdr, &.{ c0, o_acc }, exit_bb, &.{o_acc});

    const i_kk = try f.addBlockParam(gpa, inner_hdr, .i32);
    const i_acc = try f.addBlockParam(gpa, inner_hdr, .f32);
    const i_cond = try f.appendInst(gpa, inner_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = i_kk, .b = k_lim } });
    _ = try f.addBrIf(gpa, inner_hdr, i_cond, inner_body, &.{}, outer_latch, &.{i_acc});

    const i_kk_next = try f.appendInst(gpa, inner_body, .add, .i32, .{ .bin = .{ .a = i_kk, .b = c1 } });
    const i_acc_next = try f.appendInst(gpa, inner_body, .fadd, .f32, .{ .bin = .{ .a = i_acc, .b = tid_f } });
    _ = try f.addJmp(gpa, inner_body, inner_hdr, &.{ i_kk_next, i_acc_next });

    const l_acc = try f.addBlockParam(gpa, outer_latch, .f32);
    const o_tk_next = try f.appendInst(gpa, outer_latch, .add, .i32, .{ .bin = .{ .a = o_tk, .b = c1 } });
    // `o_acc` is still read AFTER the inner loop completes -> MUST NOT coalesce `i_acc -> o_acc`!
    const o_acc_next = try f.appendInst(gpa, outer_latch, .fadd, .f32, .{ .bin = .{ .a = l_acc, .b = o_acc } });
    _ = try f.addJmp(gpa, outer_latch, outer_hdr, &.{ o_tk_next, o_acc_next });

    const e_acc = try f.addBlockParam(gpa, exit_bb, .f32);
    const off = try f.appendInst(gpa, exit_bb, .mul, .i64, .{ .bin = .{ .a = try f.appendInst(gpa, exit_bb, .zext, .i64, .{ .un = .{ .a = tid } }), .b = c4_64 } });
    const dst_p = try f.appendInst(gpa, exit_bb, .ptr_add, .ptr, .{ .bin = .{ .a = out_ptr, .b = off } });
    _ = try f.appendInst(gpa, exit_bb, .store, .void, .{ .store = .{ .ptr = dst_p, .val = e_acc, .off = 0, .flags = globalMemFlags(4) } });
    _ = try f.addRet(gpa, exit_bb, &.{});

    var compiled = try emit_amdgcn.emitHsacoWithStats(gpa, &f, .{
        .workgroup_size = .{ 64, 1, 1 },
        .push_const_size = 16,
        .entry_name = "nested_accum_no_clobber",
    });
    defer compiled.deinit(gpa);

    const text = compiled.hsaco[0x200 .. 0x200 + compiled.code_bytes];
    // Because `o_acc` is live across the inner loop, a VGPR-to-VGPR copy MUST exist entering `inner_hdr`.
    try testing.expect(countVgprMovCopies(text) >= 1);
}

test "amdgcn: extract_hi32 fuses trunc(shr_u(x64, 32)) into single v_mov_b32 without v_lshrrev_b64" {
    const gpa = testing.allocator;
    const enc = emit_amdgcn.enc;
    var f = Func.init("extract_hi32_test", gpu_target);
    defer f.deinit(gpa);

    const bb0 = try f.addBlock(gpa);
    const in_ptr = try f.appendInst(gpa, bb0, .gpu_push_const, .ptr, .{ .gpu_push_const = 0 });
    const out_ptr = try f.appendInst(gpa, bb0, .gpu_push_const, .ptr, .{ .gpu_push_const = 8 });
    const tid = try f.appendInst(gpa, bb0, .gpu_builtin, .i32, .{ .gpu_builtin = .local_id_x });
    const c32_64 = try f.addIconst(gpa, bb0, .i64, 32);
    const c4_64 = try f.addIconst(gpa, bb0, .i64, 4);
    const c8_64 = try f.addIconst(gpa, bb0, .i64, 8);
    const tid64_in = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = tid } });
    const in_p = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = in_ptr, .b = try f.appendInst(gpa, bb0, .mul, .i64, .{ .bin = .{ .a = tid64_in, .b = c8_64 } }) } });
    const q = try f.appendInst(gpa, bb0, .load, .i64, .{ .load = .{ .ptr = in_p, .off = 0, .flags = globalMemFlags(8) } });
    const lo = try f.appendInst(gpa, bb0, .trunc, .i32, .{ .un = .{ .a = q } });
    const sh = try f.appendInst(gpa, bb0, .shr_u, .i64, .{ .bin = .{ .a = q, .b = c32_64 } });
    const hi = try f.appendInst(gpa, bb0, .trunc, .i32, .{ .un = .{ .a = sh } });
    const sum = try f.appendInst(gpa, bb0, .add, .i32, .{ .bin = .{ .a = lo, .b = hi } });
    const tid64_out = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = tid } });
    const out_p = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = out_ptr, .b = try f.appendInst(gpa, bb0, .mul, .i64, .{ .bin = .{ .a = tid64_out, .b = c4_64 } }) } });
    _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = out_p, .val = sum, .off = 0, .flags = globalMemFlags(4) } });
    _ = try f.addRet(gpa, bb0, &.{});

    var compiled = try emit_amdgcn.emitHsacoWithStats(gpa, &f, .{
        .workgroup_size = .{ 64, 1, 1 },
        .push_const_size = 16,
        .entry_name = "extract_hi32_test",
    });
    defer compiled.deinit(gpa);

    const text = compiled.hsaco[0x200 .. 0x200 + compiled.code_bytes];
    try testing.expect(!hasVop3Op(text, enc.Vop3.lshrrev_b64));
    // Zero-cost sub-register aliasing reads `q.lo` and `q.hi` directly with 0 non-prologue v_mov_b32 copies!
    var non_prologue_movs: u32 = 0;
    const nw = text.len / 4;
    var ii: usize = 0;
    while (ii < nw) : (ii += 1) {
        const w0 = std.mem.readInt(u32, text[ii * 4 ..][0..4], .little);
        if ((w0 >> 25) == 0b0111111 and ((w0 >> 9) & 0xff) == 0x01 and (w0 & 0x1ff) > 256) {
            non_prologue_movs += 1;
        }
        if (skipExtraWord(w0)) ii += 1;
    }
    try testing.expectEqual(@as(u32, 0), non_prologue_movs);
}

test "amdgcn: pack_u64 fuses bit_or(shl(zext(hi), 32), zext(lo)) in both operand orders" {
    const gpa = testing.allocator;
    const enc = emit_amdgcn.enc;
    inline for (0..2) |order| {
        var f = Func.init(if (order == 0) "pack_u64_hi_lo" else "pack_u64_lo_hi", gpu_target);
        defer f.deinit(gpa);

        const bb0 = try f.addBlock(gpa);
        const out_ptr = try f.appendInst(gpa, bb0, .gpu_push_const, .ptr, .{ .gpu_push_const = 0 });
        const tid = try f.appendInst(gpa, bb0, .gpu_builtin, .i32, .{ .gpu_builtin = .local_id_x });
        const c7 = try f.addIconst(gpa, bb0, .i32, 7);
        const c32_64 = try f.addIconst(gpa, bb0, .i64, 32);
        const c8_64 = try f.addIconst(gpa, bb0, .i64, 8);
        const lo32 = try f.appendInst(gpa, bb0, .add, .i32, .{ .bin = .{ .a = tid, .b = c7 } });
        const hi32 = try f.appendInst(gpa, bb0, .bit_xor, .i32, .{ .bin = .{ .a = tid, .b = c7 } });
        const z_lo = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = lo32 } });
        const z_hi = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = hi32 } });
        const hi_sh = try f.appendInst(gpa, bb0, .shl, .i64, .{ .bin = .{ .a = z_hi, .b = c32_64 } });
        const packed64 = try f.appendInst(gpa, bb0, .bit_or, .i64, .{
            .bin = if (order == 0) .{ .a = hi_sh, .b = z_lo } else .{ .a = z_lo, .b = hi_sh },
        });
        const tid64 = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = tid } });
        const out_p = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = out_ptr, .b = try f.appendInst(gpa, bb0, .mul, .i64, .{ .bin = .{ .a = tid64, .b = c8_64 } }) } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = out_p, .val = packed64, .off = 0, .flags = globalMemFlags(8) } });
        _ = try f.addRet(gpa, bb0, &.{});

        var compiled = try emit_amdgcn.emitHsacoWithStats(gpa, &f, .{
            .workgroup_size = .{ 64, 1, 1 },
            .push_const_size = 8,
            .entry_name = if (order == 0) "pack_u64_hi_lo" else "pack_u64_lo_hi",
        });
        defer compiled.deinit(gpa);

        const text = compiled.hsaco[0x200 .. 0x200 + compiled.code_bytes];
        try testing.expect(!hasVop3Op(text, enc.Vop3.lshlrev_b64));
        var saw_store_x2 = false;
        const n_words = text.len / 4;
        var i: usize = 0;
        while (i < n_words) : (i += 1) {
            const w0 = std.mem.readInt(u32, text[i * 4 ..][0..4], .little);
            if ((w0 >> 26) == 0b110111 and ((w0 >> 18) & 0x7f) == enc.Global.store_dwordx2) {
                saw_store_x2 = true;
            }
            if (skipExtraWord(w0)) i += 1;
        }
        try testing.expect(saw_store_x2);
    }
}

test "amdgcn: zext of i16 load omits redundant 0xffff mask" {
    const gpa = testing.allocator;
    var f = Func.init("zext_u16_load_nomask", gpu_target);
    defer f.deinit(gpa);

    const bb0 = try f.addBlock(gpa);
    const in_ptr = try f.appendInst(gpa, bb0, .gpu_push_const, .ptr, .{ .gpu_push_const = 0 });
    const out_ptr = try f.appendInst(gpa, bb0, .gpu_push_const, .ptr, .{ .gpu_push_const = 8 });
    const tid = try f.appendInst(gpa, bb0, .gpu_builtin, .i32, .{ .gpu_builtin = .local_id_x });
    const c2_64 = try f.addIconst(gpa, bb0, .i64, 2);
    const c4_64 = try f.addIconst(gpa, bb0, .i64, 4);
    const tid64 = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = tid } });
    const in_p = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = in_ptr, .b = try f.appendInst(gpa, bb0, .mul, .i64, .{ .bin = .{ .a = tid64, .b = c2_64 } }) } });
    const h = try f.appendInst(gpa, bb0, .load, .i16, .{ .load = .{ .ptr = in_p, .off = 0, .flags = globalMemFlags(2) } });
    const z = try f.appendInst(gpa, bb0, .zext, .i32, .{ .un = .{ .a = h } });
    const out_p = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = out_ptr, .b = try f.appendInst(gpa, bb0, .mul, .i64, .{ .bin = .{ .a = tid64, .b = c4_64 } }) } });
    _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = out_p, .val = z, .off = 0, .flags = globalMemFlags(4) } });
    _ = try f.addRet(gpa, bb0, &.{});

    var compiled = try emit_amdgcn.emitHsacoWithStats(gpa, &f, .{
        .workgroup_size = .{ 64, 1, 1 },
        .push_const_size = 16,
        .entry_name = "zext_u16_load_nomask",
    });
    defer compiled.deinit(gpa);

    const text = compiled.hsaco[0x200 .. 0x200 + compiled.code_bytes];
    const n_words = text.len / 4;
    var saw_lit_ffff = false;
    var i: usize = 0;
    while (i < n_words) : (i += 1) {
        const w0 = std.mem.readInt(u32, text[i * 4 ..][0..4], .little);
        // VOP2 `v_and_b32 vdst, lit(0xff), vsrc` -> bits[31]=0, bits[30:25]=0x13, bits[8:0]=0xff.
        if (i + 1 < n_words and (w0 >> 25) == 0x13 and (w0 & 0x1ff) == 0xff) {
            const lit = std.mem.readInt(u32, text[(i + 1) * 4 ..][0..4], .little);
            if (lit == 0xffff) saw_lit_ffff = true;
            i += 1;
        } else if (skipExtraWord(w0)) {
            i += 1;
        }
    }
    try testing.expect(!saw_lit_ffff);
}

test "amdgcn: coalesceLoopAccums coalesces multi-step unrolled in-place ALU chains" {
    const gpa = testing.allocator;
    var f = Func.init("nested_unroll2_chain", gpu_target);
    defer f.deinit(gpa);

    const bb0 = try f.addBlock(gpa);
    const outer_hdr = try f.addBlock(gpa);
    const outer_body = try f.addBlock(gpa);
    const inner_hdr = try f.addBlock(gpa);
    const inner_body = try f.addBlock(gpa);
    const outer_latch = try f.addBlock(gpa);
    const exit_bb = try f.addBlock(gpa);

    const out_ptr = try f.appendInst(gpa, bb0, .gpu_push_const, .ptr, .{ .gpu_push_const = 0 });
    const k_lim = try f.appendInst(gpa, bb0, .gpu_push_const, .i32, .{ .gpu_push_const = 8 });
    const tid = try f.appendInst(gpa, bb0, .gpu_builtin, .i32, .{ .gpu_builtin = .local_id_x });
    const c0 = try f.addIconst(gpa, bb0, .i32, 0);
    const c2 = try f.addIconst(gpa, bb0, .i32, 2);
    const c4_64 = try f.addIconst(gpa, bb0, .i64, 4);
    const f0 = try f.addFconst(gpa, bb0, .f32, 0.0);
    const f1 = try f.addFconst(gpa, bb0, .f32, 1.0);
    const f2 = try f.addFconst(gpa, bb0, .f32, 2.0);
    const tid_f = try f.appendInst(gpa, bb0, .int_to_float_s, .f32, .{ .un = .{ .a = tid } });

    const N: usize = 8;
    var init_outer: [N + 1]ir.InstId = undefined;
    init_outer[0] = c0;
    for (0..N) |j| init_outer[j + 1] = f0;
    _ = try f.addJmp(gpa, bb0, outer_hdr, &init_outer);

    const o_tk = try f.addBlockParam(gpa, outer_hdr, .i32);
    var o_accs: [N]ir.InstId = undefined;
    for (0..N) |j| o_accs[j] = try f.addBlockParam(gpa, outer_hdr, .f32);
    const o_cond = try f.appendInst(gpa, outer_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = o_tk, .b = k_lim } });
    var o_exit_args: [N]ir.InstId = undefined;
    for (0..N) |j| o_exit_args[j] = o_accs[j];
    _ = try f.addBrIf(gpa, outer_hdr, o_cond, outer_body, &.{}, exit_bb, &o_exit_args);

    var init_inner: [N + 1]ir.InstId = undefined;
    init_inner[0] = c0;
    for (0..N) |j| init_inner[j + 1] = o_accs[j];
    _ = try f.addJmp(gpa, outer_body, inner_hdr, &init_inner);

    const i_kk = try f.addBlockParam(gpa, inner_hdr, .i32);
    var i_accs: [N]ir.InstId = undefined;
    for (0..N) |j| i_accs[j] = try f.addBlockParam(gpa, inner_hdr, .f32);
    const i_cond = try f.appendInst(gpa, inner_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = i_kk, .b = k_lim } });
    var i_exit_args: [N]ir.InstId = undefined;
    for (0..N) |j| i_exit_args[j] = i_accs[j];
    _ = try f.addBrIf(gpa, inner_hdr, i_cond, inner_body, &.{}, outer_latch, &i_exit_args);

    const i_kk_next = try f.appendInst(gpa, inner_body, .add, .i32, .{ .bin = .{ .a = i_kk, .b = c2 } });
    var next_inner: [N + 1]ir.InstId = undefined;
    next_inner[0] = i_kk_next;
    for (0..N) |j| {
        const term0 = try f.appendInst(gpa, inner_body, .fmul, .f32, .{ .bin = .{ .a = tid_f, .b = f1 } });
        const mid = try f.appendInst(gpa, inner_body, .fadd, .f32, .{ .bin = .{ .a = i_accs[j], .b = term0 } });
        const term1 = try f.appendInst(gpa, inner_body, .fmul, .f32, .{ .bin = .{ .a = tid_f, .b = f2 } });
        next_inner[j + 1] = try f.appendInst(gpa, inner_body, .fadd, .f32, .{ .bin = .{ .a = mid, .b = term1 } });
    }
    _ = try f.addJmp(gpa, inner_body, inner_hdr, &next_inner);

    var l_accs: [N]ir.InstId = undefined;
    for (0..N) |j| l_accs[j] = try f.addBlockParam(gpa, outer_latch, .f32);
    const o_tk_next = try f.appendInst(gpa, outer_latch, .add, .i32, .{ .bin = .{ .a = o_tk, .b = c2 } });
    var next_outer: [N + 1]ir.InstId = undefined;
    next_outer[0] = o_tk_next;
    for (0..N) |j| next_outer[j + 1] = l_accs[j];
    _ = try f.addJmp(gpa, outer_latch, outer_hdr, &next_outer);

    var e_accs: [N]ir.InstId = undefined;
    for (0..N) |j| e_accs[j] = try f.addBlockParam(gpa, exit_bb, .f32);
    var sum = e_accs[0];
    for (1..N) |j| sum = try f.appendInst(gpa, exit_bb, .fadd, .f32, .{ .bin = .{ .a = sum, .b = e_accs[j] } });
    const off = try f.appendInst(gpa, exit_bb, .mul, .i64, .{ .bin = .{ .a = try f.appendInst(gpa, exit_bb, .zext, .i64, .{ .un = .{ .a = tid } }), .b = c4_64 } });
    const dst_p = try f.appendInst(gpa, exit_bb, .ptr_add, .ptr, .{ .bin = .{ .a = out_ptr, .b = off } });
    _ = try f.appendInst(gpa, exit_bb, .store, .void, .{ .store = .{ .ptr = dst_p, .val = sum, .off = 0, .flags = globalMemFlags(4) } });
    _ = try f.addRet(gpa, exit_bb, &.{});

    var compiled = try emit_amdgcn.emitHsacoWithStats(gpa, &f, .{
        .workgroup_size = .{ 64, 1, 1 },
        .push_const_size = 16,
        .entry_name = "nested_unroll2_chain",
    });
    defer compiled.deinit(gpa);

    const text = compiled.hsaco[0x200 .. 0x200 + compiled.code_bytes];
    var accum_movs: u32 = 0;
    const nw = text.len / 4;
    var ii: usize = 0;
    while (ii < nw) : (ii += 1) {
        const w0 = std.mem.readInt(u32, text[ii * 4 ..][0..4], .little);
        if ((w0 >> 25) == 0b0111111 and ((w0 >> 9) & 0xff) == 0x01 and (w0 & 0x1ff) > 256) {
            accum_movs += 1;
        }
        if (skipExtraWord(w0)) ii += 1;
    }
    try testing.expectEqual(@as(u32, 0), accum_movs);
    try testing.expect(compiled.vgpr_count <= 18);
}

test "amdgcn: extract_hi32 and pack_u64 eliminate dead iconst 32 : i64 and keep live ones" {
    const gpa = testing.allocator;
    // Case 1: dead iconst 32 in extract_hi32 -> no `s_mov_b32 sN, 32`.
    {
        var f = Func.init("extract_hi32_dead_c32", gpu_target);
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const in_ptr = try f.appendInst(gpa, bb0, .gpu_push_const, .ptr, .{ .gpu_push_const = 0 });
        const out_ptr = try f.appendInst(gpa, bb0, .gpu_push_const, .ptr, .{ .gpu_push_const = 8 });
        const tid = try f.appendInst(gpa, bb0, .gpu_builtin, .i32, .{ .gpu_builtin = .local_id_x });
        const c32_64 = try f.addIconst(gpa, bb0, .i64, 32);
        const c4_64 = try f.addIconst(gpa, bb0, .i64, 4);
        const c8_64 = try f.addIconst(gpa, bb0, .i64, 8);
        const in_p = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = in_ptr, .b = try f.appendInst(gpa, bb0, .mul, .i64, .{ .bin = .{ .a = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = tid } }), .b = c8_64 } }) } });
        const q = try f.appendInst(gpa, bb0, .load, .i64, .{ .load = .{ .ptr = in_p, .off = 0, .flags = globalMemFlags(8) } });
        const hi = try f.appendInst(gpa, bb0, .trunc, .i32, .{ .un = .{ .a = try f.appendInst(gpa, bb0, .shr_u, .i64, .{ .bin = .{ .a = q, .b = c32_64 } }) } });
        const out_p = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = out_ptr, .b = try f.appendInst(gpa, bb0, .mul, .i64, .{ .bin = .{ .a = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = tid } }), .b = c4_64 } }) } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = out_p, .val = hi, .off = 0, .flags = globalMemFlags(4) } });
        _ = try f.addRet(gpa, bb0, &.{});
        var compiled = try emit_amdgcn.emitHsacoWithStats(gpa, &f, .{ .workgroup_size = .{ 64, 1, 1 }, .push_const_size = 16, .entry_name = "extract_hi32_dead_c32" });
        defer compiled.deinit(gpa);
        const text = compiled.hsaco[0x200 .. 0x200 + compiled.code_bytes];
        try testing.expect(!hasSmovInlineImm(text, 32));
    }
    // Case 2: dead iconst 32 in pack_u64 -> no `s_mov_b32 sN, 32`.
    {
        var f = Func.init("pack_u64_dead_c32", gpu_target);
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const out_ptr = try f.appendInst(gpa, bb0, .gpu_push_const, .ptr, .{ .gpu_push_const = 0 });
        const tid = try f.appendInst(gpa, bb0, .gpu_builtin, .i32, .{ .gpu_builtin = .local_id_x });
        const c32_64 = try f.addIconst(gpa, bb0, .i64, 32);
        const c8_64 = try f.addIconst(gpa, bb0, .i64, 8);
        const z_lo = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = tid } });
        const z_hi = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = tid } });
        const packed64 = try f.appendInst(gpa, bb0, .bit_or, .i64, .{ .bin = .{ .a = try f.appendInst(gpa, bb0, .shl, .i64, .{ .bin = .{ .a = z_hi, .b = c32_64 } }), .b = z_lo } });
        const out_p = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = out_ptr, .b = try f.appendInst(gpa, bb0, .mul, .i64, .{ .bin = .{ .a = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = tid } }), .b = c8_64 } }) } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = out_p, .val = packed64, .off = 0, .flags = globalMemFlags(8) } });
        _ = try f.addRet(gpa, bb0, &.{});
        var compiled = try emit_amdgcn.emitHsacoWithStats(gpa, &f, .{ .workgroup_size = .{ 64, 1, 1 }, .push_const_size = 8, .entry_name = "pack_u64_dead_c32" });
        defer compiled.deinit(gpa);
        const text = compiled.hsaco[0x200 .. 0x200 + compiled.code_bytes];
        try testing.expect(!hasSmovInlineImm(text, 32));
    }
    // Case 3: live iconst 32 still used by an unfused add -> `s_mov_b32 sN, 32` preserved.
    {
        var f = Func.init("extract_hi32_live_c32", gpu_target);
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const in_ptr = try f.appendInst(gpa, bb0, .gpu_push_const, .ptr, .{ .gpu_push_const = 0 });
        const out_ptr = try f.appendInst(gpa, bb0, .gpu_push_const, .ptr, .{ .gpu_push_const = 8 });
        const tid = try f.appendInst(gpa, bb0, .gpu_builtin, .i32, .{ .gpu_builtin = .local_id_x });
        const c32_64 = try f.addIconst(gpa, bb0, .i64, 32);
        const c4_64 = try f.addIconst(gpa, bb0, .i64, 4);
        const c8_64 = try f.addIconst(gpa, bb0, .i64, 8);
        const in_p = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = in_ptr, .b = try f.appendInst(gpa, bb0, .mul, .i64, .{ .bin = .{ .a = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = tid } }), .b = c8_64 } }) } });
        const q = try f.appendInst(gpa, bb0, .load, .i64, .{ .load = .{ .ptr = in_p, .off = 0, .flags = globalMemFlags(8) } });
        const hi = try f.appendInst(gpa, bb0, .trunc, .i32, .{ .un = .{ .a = try f.appendInst(gpa, bb0, .shr_u, .i64, .{ .bin = .{ .a = q, .b = c32_64 } }) } });
        const live_add = try f.appendInst(gpa, bb0, .trunc, .i32, .{ .un = .{ .a = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = q, .b = c32_64 } }) } });
        const res = try f.appendInst(gpa, bb0, .add, .i32, .{ .bin = .{ .a = hi, .b = live_add } });
        const out_p = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = out_ptr, .b = try f.appendInst(gpa, bb0, .mul, .i64, .{ .bin = .{ .a = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = tid } }), .b = c4_64 } }) } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = out_p, .val = res, .off = 0, .flags = globalMemFlags(4) } });
        _ = try f.addRet(gpa, bb0, &.{});
        var compiled = try emit_amdgcn.emitHsacoWithStats(gpa, &f, .{ .workgroup_size = .{ 64, 1, 1 }, .push_const_size = 16, .entry_name = "extract_hi32_live_c32" });
        defer compiled.deinit(gpa);
        const text = compiled.hsaco[0x200 .. 0x200 + compiled.code_bytes];
        try testing.expect(hasSmovInlineImm(text, 32));
    }
}

test "amdgcn: extract_hi32 narrow i16/i8 masks and cross-block does not subreg-alias" {
    const gpa = testing.allocator;
    const enc = emit_amdgcn.enc;
    // Narrow i16 and i8 targets must emit 0xffff / 0xff masks (and zero v_lshrrev_b64).
    inline for (.{ .{ ir.ScalarType.i16, @as(u32, 0xffff) }, .{ ir.ScalarType.i8, @as(u32, 0xff) } }) |pair| {
        const dst_ty = pair[0];
        const expected_mask = pair[1];
        var f = Func.init("extract_hi32_narrow", gpu_target);
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const in_ptr = try f.appendInst(gpa, bb0, .gpu_push_const, .ptr, .{ .gpu_push_const = 0 });
        const out_ptr = try f.appendInst(gpa, bb0, .gpu_push_const, .ptr, .{ .gpu_push_const = 8 });
        const tid = try f.appendInst(gpa, bb0, .gpu_builtin, .i32, .{ .gpu_builtin = .local_id_x });
        const c32_64 = try f.addIconst(gpa, bb0, .i64, 32);
        const c4_64 = try f.addIconst(gpa, bb0, .i64, 4);
        const c8_64 = try f.addIconst(gpa, bb0, .i64, 8);
        const in_p = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = in_ptr, .b = try f.appendInst(gpa, bb0, .mul, .i64, .{ .bin = .{ .a = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = tid } }), .b = c8_64 } }) } });
        const q = try f.appendInst(gpa, bb0, .load, .i64, .{ .load = .{ .ptr = in_p, .off = 0, .flags = globalMemFlags(8) } });
        const hi_n = try f.appendInst(gpa, bb0, .trunc, dst_ty, .{ .un = .{ .a = try f.appendInst(gpa, bb0, .shr_u, .i64, .{ .bin = .{ .a = q, .b = c32_64 } }) } });
        const z = try f.appendInst(gpa, bb0, .zext, .i32, .{ .un = .{ .a = hi_n } });
        const out_p = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = out_ptr, .b = try f.appendInst(gpa, bb0, .mul, .i64, .{ .bin = .{ .a = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = tid } }), .b = c4_64 } }) } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = out_p, .val = z, .off = 0, .flags = globalMemFlags(4) } });
        _ = try f.addRet(gpa, bb0, &.{});
        var compiled = try emit_amdgcn.emitHsacoWithStats(gpa, &f, .{ .workgroup_size = .{ 64, 1, 1 }, .push_const_size = 16, .entry_name = "extract_hi32_narrow" });
        defer compiled.deinit(gpa);
        const text = compiled.hsaco[0x200 .. 0x200 + compiled.code_bytes];
        try testing.expect(!hasVop3Op(text, enc.Vop3.lshrrev_b64));
        try testing.expect(hasVop2AndLit(text, expected_mask));
    }
    // Cross-block extract_hi32 (q in bb0, shr_u+trunc in bb1) must NOT subreg-alias (must emit v_mov_b32).
    {
        var f = Func.init("extract_hi32_xblk", gpu_target);
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const bb1 = try f.addBlock(gpa);
        const in_ptr = try f.appendInst(gpa, bb0, .gpu_push_const, .ptr, .{ .gpu_push_const = 0 });
        const out_ptr = try f.appendInst(gpa, bb0, .gpu_push_const, .ptr, .{ .gpu_push_const = 8 });
        const tid = try f.appendInst(gpa, bb0, .gpu_builtin, .i32, .{ .gpu_builtin = .local_id_x });
        const c32_64 = try f.addIconst(gpa, bb0, .i64, 32);
        const c4_64 = try f.addIconst(gpa, bb0, .i64, 4);
        const c8_64 = try f.addIconst(gpa, bb0, .i64, 8);
        const in_p = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = in_ptr, .b = try f.appendInst(gpa, bb0, .mul, .i64, .{ .bin = .{ .a = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = tid } }), .b = c8_64 } }) } });
        const q = try f.appendInst(gpa, bb0, .load, .i64, .{ .load = .{ .ptr = in_p, .off = 0, .flags = globalMemFlags(8) } });
        _ = try f.addJmp(gpa, bb0, bb1, &.{});
        const hi = try f.appendInst(gpa, bb1, .trunc, .i32, .{ .un = .{ .a = try f.appendInst(gpa, bb1, .shr_u, .i64, .{ .bin = .{ .a = q, .b = c32_64 } }) } });
        const out_p = try f.appendInst(gpa, bb1, .ptr_add, .ptr, .{ .bin = .{ .a = out_ptr, .b = try f.appendInst(gpa, bb1, .mul, .i64, .{ .bin = .{ .a = try f.appendInst(gpa, bb1, .zext, .i64, .{ .un = .{ .a = tid } }), .b = c4_64 } }) } });
        _ = try f.appendInst(gpa, bb1, .store, .void, .{ .store = .{ .ptr = out_p, .val = hi, .off = 0, .flags = globalMemFlags(4) } });
        _ = try f.addRet(gpa, bb1, &.{});
        var compiled = try emit_amdgcn.emitHsacoWithStats(gpa, &f, .{ .workgroup_size = .{ 64, 1, 1 }, .push_const_size = 16, .entry_name = "extract_hi32_xblk" });
        defer compiled.deinit(gpa);
        const text = compiled.hsaco[0x200 .. 0x200 + compiled.code_bytes];
        try testing.expect(!hasVop3Op(text, enc.Vop3.lshrrev_b64));
        try testing.expect(countNonPrologueVgprMovs(text) >= 1);
    }
}

test "amdgcn: pack_u64 rejects sub-32 i16 inputs" {
    const gpa = testing.allocator;
    const enc = emit_amdgcn.enc;
    var f = Func.init("pack_u64_reject_i16", gpu_target);
    defer f.deinit(gpa);
    const bb0 = try f.addBlock(gpa);
    const out_ptr = try f.appendInst(gpa, bb0, .gpu_push_const, .ptr, .{ .gpu_push_const = 0 });
    const tid = try f.appendInst(gpa, bb0, .gpu_builtin, .i32, .{ .gpu_builtin = .local_id_x });
    const c32_64 = try f.addIconst(gpa, bb0, .i64, 32);
    const c8_64 = try f.addIconst(gpa, bb0, .i64, 8);
    const lo16 = try f.appendInst(gpa, bb0, .trunc, .i16, .{ .un = .{ .a = tid } });
    const hi16 = try f.appendInst(gpa, bb0, .trunc, .i16, .{ .un = .{ .a = tid } });
    const z_lo = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = lo16 } });
    const z_hi = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = hi16 } });
    const packed64 = try f.appendInst(gpa, bb0, .bit_or, .i64, .{ .bin = .{ .a = try f.appendInst(gpa, bb0, .shl, .i64, .{ .bin = .{ .a = z_hi, .b = c32_64 } }), .b = z_lo } });
    const out_p = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = out_ptr, .b = try f.appendInst(gpa, bb0, .mul, .i64, .{ .bin = .{ .a = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = tid } }), .b = c8_64 } }) } });
    _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = out_p, .val = packed64, .off = 0, .flags = globalMemFlags(8) } });
    _ = try f.addRet(gpa, bb0, &.{});
    var compiled = try emit_amdgcn.emitHsacoWithStats(gpa, &f, .{ .workgroup_size = .{ 64, 1, 1 }, .push_const_size = 8, .entry_name = "pack_u64_reject_i16" });
    defer compiled.deinit(gpa);
    const text = compiled.hsaco[0x200 .. 0x200 + compiled.code_bytes];
    try testing.expect(hasVop3Op(text, enc.Vop3.lshlrev_b64));
}

test "amdgcn: zext of non-load i16 still emits 0xffff mask" {
    const gpa = testing.allocator;
    var f = Func.init("zext_non_load_i16", gpu_target);
    defer f.deinit(gpa);
    const bb0 = try f.addBlock(gpa);
    const in_ptr = try f.appendInst(gpa, bb0, .gpu_push_const, .ptr, .{ .gpu_push_const = 0 });
    const out_ptr = try f.appendInst(gpa, bb0, .gpu_push_const, .ptr, .{ .gpu_push_const = 8 });
    const tid = try f.appendInst(gpa, bb0, .gpu_builtin, .i32, .{ .gpu_builtin = .local_id_x });
    const c2_64 = try f.addIconst(gpa, bb0, .i64, 2);
    const c4_64 = try f.addIconst(gpa, bb0, .i64, 4);
    const c1_16 = try f.addIconst(gpa, bb0, .i16, 1);
    const in_p = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = in_ptr, .b = try f.appendInst(gpa, bb0, .mul, .i64, .{ .bin = .{ .a = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = tid } }), .b = c2_64 } }) } });
    const h = try f.appendInst(gpa, bb0, .load, .i16, .{ .load = .{ .ptr = in_p, .off = 0, .flags = globalMemFlags(2) } });
    const h_add = try f.appendInst(gpa, bb0, .add, .i16, .{ .bin = .{ .a = h, .b = c1_16 } });
    const z = try f.appendInst(gpa, bb0, .zext, .i32, .{ .un = .{ .a = h_add } });
    const out_p = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = out_ptr, .b = try f.appendInst(gpa, bb0, .mul, .i64, .{ .bin = .{ .a = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = tid } }), .b = c4_64 } }) } });
    _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = out_p, .val = z, .off = 0, .flags = globalMemFlags(4) } });
    _ = try f.addRet(gpa, bb0, &.{});
    var compiled = try emit_amdgcn.emitHsacoWithStats(gpa, &f, .{ .workgroup_size = .{ 64, 1, 1 }, .push_const_size = 16, .entry_name = "zext_non_load_i16" });
    defer compiled.deinit(gpa);
    const text = compiled.hsaco[0x200 .. 0x200 + compiled.code_bytes];
    try testing.expect(hasVop2AndLit(text, 0xffff));
}

test "amdgcn: coalesceLoopAccums refuses chain with multi-use intermediate node" {
    const gpa = testing.allocator;
    var f = Func.init("chain_multiuse_reject", gpu_target);
    defer f.deinit(gpa);
    const bb0 = try f.addBlock(gpa);
    const hdr = try f.addBlock(gpa);
    const body = try f.addBlock(gpa);
    const exit_bb = try f.addBlock(gpa);
    const out_ptr = try f.appendInst(gpa, bb0, .gpu_push_const, .ptr, .{ .gpu_push_const = 0 });
    const k_lim = try f.appendInst(gpa, bb0, .gpu_push_const, .i32, .{ .gpu_push_const = 8 });
    const tid = try f.appendInst(gpa, bb0, .gpu_builtin, .i32, .{ .gpu_builtin = .local_id_x });
    const c0 = try f.addIconst(gpa, bb0, .i32, 0);
    const c2 = try f.addIconst(gpa, bb0, .i32, 2);
    const c4_64 = try f.addIconst(gpa, bb0, .i64, 4);
    const f0 = try f.addFconst(gpa, bb0, .f32, 0.0);
    const tid_f = try f.appendInst(gpa, bb0, .int_to_float_s, .f32, .{ .un = .{ .a = tid } });
    _ = try f.addJmp(gpa, bb0, hdr, &.{ c0, f0 });
    const idx = try f.addBlockParam(gpa, hdr, .i32);
    const acc = try f.addBlockParam(gpa, hdr, .f32);
    const cond = try f.appendInst(gpa, hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = idx, .b = k_lim } });
    _ = try f.addBrIf(gpa, hdr, cond, body, &.{}, exit_bb, &.{acc});
    const idx_next = try f.appendInst(gpa, body, .add, .i32, .{ .bin = .{ .a = idx, .b = c2 } });
    const mid = try f.appendInst(gpa, body, .fadd, .f32, .{ .bin = .{ .a = acc, .b = tid_f } });
    // `mid` has use_count == 2 (used by both operands of `acc_next`) -> chain MUST NOT coalesce!
    const acc_next = try f.appendInst(gpa, body, .fadd, .f32, .{ .bin = .{ .a = mid, .b = mid } });
    _ = try f.addJmp(gpa, body, hdr, &.{ idx_next, acc_next });
    const e_acc = try f.addBlockParam(gpa, exit_bb, .f32);
    const out_p = try f.appendInst(gpa, exit_bb, .ptr_add, .ptr, .{ .bin = .{ .a = out_ptr, .b = try f.appendInst(gpa, exit_bb, .mul, .i64, .{ .bin = .{ .a = try f.appendInst(gpa, exit_bb, .zext, .i64, .{ .un = .{ .a = tid } }), .b = c4_64 } }) } });
    _ = try f.appendInst(gpa, exit_bb, .store, .void, .{ .store = .{ .ptr = out_p, .val = e_acc, .off = 0, .flags = globalMemFlags(4) } });
    _ = try f.addRet(gpa, exit_bb, &.{});
    var compiled = try emit_amdgcn.emitHsacoWithStats(gpa, &f, .{ .workgroup_size = .{ 64, 1, 1 }, .push_const_size = 16, .entry_name = "chain_multiuse_reject" });
    defer compiled.deinit(gpa);
    const text = compiled.hsaco[0x200 .. 0x200 + compiled.code_bytes];
    try testing.expect(countNonPrologueVgprMovs(text) >= 1);
}
