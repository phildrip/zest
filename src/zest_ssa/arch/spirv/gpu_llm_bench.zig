//! Live AMD RADV GPU LLM kernel suite (`q4_0_gemv`, `rmsnorm_f32`, `rope_f32`, `swiglu_f32`).
//!
//! Why: Exercises the full `ZestSSA -> verify -> gvn -> licm -> gpu_uniformity -> emit_spv
//! -> std.zest.gpu` compilation and execution pipeline on real Vulkan 1.4 hardware across
//! core LLM inference primitives inspired by `llm-mojo`.

const std = @import("std");
const builtin = @import("builtin");
const testing = std.testing;

const gpu = std.zest.gpu;
const Device = gpu.Device;
const DevicePtr = gpu.DevicePtr;
const DispatchDims = gpu.DispatchDims;
const GpuArena = gpu.GpuArena;

const ir = @import("../../ir.zig");
const cfg_mod = @import("../../cfg.zig");
const verify_mod = @import("../../verify.zig");
const gvn = @import("../../gvn.zig");
const licm = @import("../../licm.zig");
const emit_spv = @import("emit_spv.zig");

const Func = ir.Func;
const Cfg = cfg_mod.Cfg;
const MemFlags = ir.MemFlags;
const TargetConfig = ir.TargetConfig;

const gpu_target: TargetConfig = .{ .ptr_bits = 64, .endian = .little };

/// Packed 4-bit quantized weight block storing 32 weights per 20 bytes.
const Q4_0Block = extern struct {
    scale: f32,
    qs: [16]u8,
};

const Q4GemvPush = extern struct {
    w_ptr: DevicePtr(Q4_0Block),
    x_ptr: DevicePtr(f32),
    y_ptr: DevicePtr(f32),
    m: u32,
    k: u32,
};

const RmsNormPush = extern struct {
    x_ptr: DevicePtr(f32),
    w_ptr: DevicePtr(f32),
    out_ptr: DevicePtr(f32),
    rows: u32,
    hidden: u32,
    eps: f32,
    pad: u32 = 0,
};

const RopePush = extern struct {
    x_ptr: DevicePtr(f32),
    cos_ptr: DevicePtr(f32),
    sin_ptr: DevicePtr(f32),
    out_ptr: DevicePtr(f32),
    n_heads: u32,
    head_dim: u32,
};

const SwiGluPush = extern struct {
    gate_ptr: DevicePtr(f32),
    up_ptr: DevicePtr(f32),
    out_ptr: DevicePtr(f32),
    n: u32,
    pad: u32 = 0,
};

comptime {
    std.debug.assert(@sizeOf(Q4_0Block) == 20);
    std.debug.assert(@sizeOf(Q4GemvPush) == 32);
    std.debug.assert(@sizeOf(RmsNormPush) == 40);
    std.debug.assert(@sizeOf(RopePush) == 40);
    std.debug.assert(@sizeOf(SwiGluPush) == 32);
}

fn nowNs() u64 {
    var ts: std.os.linux.timespec = undefined;
    _ = std.os.linux.clock_gettime(.MONOTONIC, &ts);
    return @as(u64, @intCast(ts.sec)) * 1_000_000_000 + @as(u64, @intCast(ts.nsec));
}

fn globalMemFlags(align_bytes: u32) MemFlags {
    var flags = MemFlags.fromAlign(align_bytes);
    flags.addr_space = .global;
    return flags;
}

fn sharedMemFlags(align_bytes: u32) MemFlags {
    var flags = MemFlags.fromAlign(align_bytes);
    flags.addr_space = .shared;
    return flags;
}

fn optimizeAndVerify(gpa: std.mem.Allocator, func: *Func) !void {
    try verify_mod.verify(gpa, func);
    var cfg = try Cfg.compute(gpa, func);
    defer cfg.deinit(gpa);
    _ = try gvn.run(gpa, func, &cfg);
    var cfg2 = try Cfg.compute(gpa, func);
    defer cfg2.deinit(gpa);
    _ = try licm.run(gpa, func, &cfg2);
    try verify_mod.verify(gpa, func);
}

/// Runs warmup dispatches followed by `iters` timed submit+await dispatches and returns average ns.
fn benchDispatch(
    dev: *Device,
    pipe: gpu.Pipeline,
    grid: DispatchDims,
    push: anytype,
    warmup: usize,
    iters: usize,
) !f64 {
    for (0..warmup) |_| {
        var cmd = try dev.beginCmd();
        try cmd.dispatch(pipe, grid, push);
        try dev.endCmd(&cmd);
        try dev.awaitTimeline(try dev.submit(&cmd));
    }
    const t0 = nowNs();
    for (0..iters) |_| {
        var cmd = try dev.beginCmd();
        try cmd.dispatch(pipe, grid, push);
        try dev.endCmd(&cmd);
        try dev.awaitTimeline(try dev.submit(&cmd));
    }
    return @as(f64, @floatFromInt(nowNs() - t0)) / @as(f64, @floatFromInt(iters));
}

/// Builds branchless `q4_0_gemv` (`grid = M`, `local = 64`).
///
/// Requires `k` to be a multiple of 32 (full `Q4_0Block` rows). Each lane strides across
/// packed 32-bit nibble words (`words_per_row = (k / 32) * 4`), dequantizes 8 weights per
/// word branchlessly, reduces within each subgroup via `gpu_subgroup(.fadd)`, and combines
/// subgroup partials through a 64-element workgroup-shared slot so results remain exact on
/// Wave64, Wave32, and narrower SIMD subgroup sizes alike.
fn buildQ4GemvIr(gpa: std.mem.Allocator) !Func {
    var f = Func.init("llm_q4_0_gemv", gpu_target);
    errdefer f.deinit(gpa);

    // Covers any subgroup_size >= 1 within a 64-thread workgroup.
    const sh_slot = try f.addGpuSharedSlot(gpa, .{ .elem_ty = .f32, .len = 64, .alignment = 4 });

    const bb_entry = try f.addBlock(gpa);
    const bb_loop = try f.addBlock(gpa);
    const bb_body = try f.addBlock(gpa);
    const bb_done = try f.addBlock(gpa);
    const bb_sh_store = try f.addBlock(gpa);
    const bb_barrier = try f.addBlock(gpa);
    const bb_red_hdr = try f.addBlock(gpa);
    const bb_red_body = try f.addBlock(gpa);
    const bb_write = try f.addBlock(gpa);
    const bb_exit = try f.addBlock(gpa);

    const row = try f.appendInst(gpa, bb_entry, .gpu_builtin, .i32, .{ .gpu_builtin = .group_id_x });
    const tid = try f.appendInst(gpa, bb_entry, .gpu_builtin, .i32, .{ .gpu_builtin = .local_id_x });
    const wg_size = try f.appendInst(gpa, bb_entry, .gpu_builtin, .i32, .{ .gpu_builtin = .workgroup_size_x });
    const lane = try f.appendInst(gpa, bb_entry, .gpu_builtin, .i32, .{ .gpu_builtin = .subgroup_lane_id });
    const sg_size = try f.appendInst(gpa, bb_entry, .gpu_builtin, .i32, .{ .gpu_builtin = .subgroup_size });
    const w_base = try f.appendInst(gpa, bb_entry, .gpu_push_const, .ptr, .{ .gpu_push_const = @offsetOf(Q4GemvPush, "w_ptr") });
    const x_base = try f.appendInst(gpa, bb_entry, .gpu_push_const, .ptr, .{ .gpu_push_const = @offsetOf(Q4GemvPush, "x_ptr") });
    const y_base = try f.appendInst(gpa, bb_entry, .gpu_push_const, .ptr, .{ .gpu_push_const = @offsetOf(Q4GemvPush, "y_ptr") });
    const k = try f.appendInst(gpa, bb_entry, .gpu_push_const, .i32, .{ .gpu_push_const = @offsetOf(Q4GemvPush, "k") });
    const sh_base = try f.appendInst(gpa, bb_entry, .gpu_shared_ptr, .ptr, .{ .slot_off = .{ .slot = sh_slot, .off = 0 } });

    const c0_i32 = try f.addIconst(gpa, bb_entry, .i32, 0);
    const c1_i32 = try f.addIconst(gpa, bb_entry, .i32, 1);
    const c2_i32 = try f.addIconst(gpa, bb_entry, .i32, 2);
    const c3_i32 = try f.addIconst(gpa, bb_entry, .i32, 3);
    const c5_i32 = try f.addIconst(gpa, bb_entry, .i32, 5);
    const c64_i32 = try f.addIconst(gpa, bb_entry, .i32, 64);
    const c0f_mask = try f.addIconst(gpa, bb_entry, .i32, 0x0f);
    const c8_f = try f.addFconst(gpa, bb_entry, .f32, @as(u32, @bitCast(@as(f32, 8.0))));
    const c0_f = try f.addFconst(gpa, bb_entry, .f32, @as(u32, @bitCast(@as(f32, 0.0))));
    const c20_i64 = try f.addIconst(gpa, bb_entry, .i64, 20);
    const c4_i64 = try f.addIconst(gpa, bb_entry, .i64, 4);
    const flags4 = globalMemFlags(4);
    const sflags4 = sharedMemFlags(4);

    const blocks_per_row = try f.appendInst(gpa, bb_entry, .shr_u, .i32, .{ .bin = .{ .a = k, .b = c5_i32 } });
    const words_per_row = try f.appendInst(gpa, bb_entry, .shl, .i32, .{ .bin = .{ .a = blocks_per_row, .b = c2_i32 } });
    const row64 = try f.appendInst(gpa, bb_entry, .zext, .i64, .{ .un = .{ .a = row } });
    const bpr64 = try f.appendInst(gpa, bb_entry, .zext, .i64, .{ .un = .{ .a = blocks_per_row } });
    const row_bytes = try f.appendInst(gpa, bb_entry, .mul, .i64, .{ .bin = .{ .a = row64, .b = bpr64 } });
    const row_off = try f.appendInst(gpa, bb_entry, .mul, .i64, .{ .bin = .{ .a = row_bytes, .b = c20_i64 } });
    const w_row_ptr = try f.appendInst(gpa, bb_entry, .ptr_add, .ptr, .{ .bin = .{ .a = w_base, .b = row_off } });
    _ = try f.addJmp(gpa, bb_entry, bb_loop, &.{ tid, c0_f });

    const wi = try f.addBlockParam(gpa, bb_loop, .i32);
    const acc = try f.addBlockParam(gpa, bb_loop, .f32);
    const more = try f.appendInst(gpa, bb_loop, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = wi, .b = words_per_row } });
    _ = try f.addBrIf(gpa, bb_loop, more, bb_body, &.{}, bb_done, &.{});

    const blk_idx = try f.appendInst(gpa, bb_body, .shr_u, .i32, .{ .bin = .{ .a = wi, .b = c2_i32 } });
    const sub_w = try f.appendInst(gpa, bb_body, .bit_and, .i32, .{ .bin = .{ .a = wi, .b = c3_i32 } });
    const blk64 = try f.appendInst(gpa, bb_body, .zext, .i64, .{ .un = .{ .a = blk_idx } });
    const blk_off = try f.appendInst(gpa, bb_body, .mul, .i64, .{ .bin = .{ .a = blk64, .b = c20_i64 } });
    const blk_ptr = try f.appendInst(gpa, bb_body, .ptr_add, .ptr, .{ .bin = .{ .a = w_row_ptr, .b = blk_off } });
    const scale = try f.appendInst(gpa, bb_body, .load, .f32, .{ .load = .{ .ptr = blk_ptr, .off = 0, .flags = flags4 } });
    const sub_w64 = try f.appendInst(gpa, bb_body, .zext, .i64, .{ .un = .{ .a = sub_w } });
    const sub_off = try f.appendInst(gpa, bb_body, .mul, .i64, .{ .bin = .{ .a = sub_w64, .b = c4_i64 } });
    const qs_ptr = try f.appendInst(gpa, bb_body, .ptr_add, .ptr, .{ .bin = .{ .a = blk_ptr, .b = sub_off } });
    const packed_w = try f.appendInst(gpa, bb_body, .load, .i32, .{ .load = .{ .ptr = qs_ptr, .off = 4, .flags = flags4 } });

    const blk_x_base = try f.appendInst(gpa, bb_body, .shl, .i32, .{ .bin = .{ .a = blk_idx, .b = c5_i32 } });
    const sub_x_base = try f.appendInst(gpa, bb_body, .shl, .i32, .{ .bin = .{ .a = sub_w, .b = c2_i32 } });
    const x_idx0 = try f.appendInst(gpa, bb_body, .add, .i32, .{ .bin = .{ .a = blk_x_base, .b = sub_x_base } });
    const x_idx0_64 = try f.appendInst(gpa, bb_body, .zext, .i64, .{ .un = .{ .a = x_idx0 } });
    const x_off0 = try f.appendInst(gpa, bb_body, .mul, .i64, .{ .bin = .{ .a = x_idx0_64, .b = c4_i64 } });
    const x_lo_ptr = try f.appendInst(gpa, bb_body, .ptr_add, .ptr, .{ .bin = .{ .a = x_base, .b = x_off0 } });

    var local_dot = c0_f;
    inline for (0..4) |bi| {
        const shift_lo = try f.addIconst(gpa, bb_body, .i32, bi * 8);
        const shift_hi = try f.addIconst(gpa, bb_body, .i32, bi * 8 + 4);
        const s_lo = try f.appendInst(gpa, bb_body, .shr_u, .i32, .{ .bin = .{ .a = packed_w, .b = shift_lo } });
        const s_hi = try f.appendInst(gpa, bb_body, .shr_u, .i32, .{ .bin = .{ .a = packed_w, .b = shift_hi } });
        const n_lo = try f.appendInst(gpa, bb_body, .bit_and, .i32, .{ .bin = .{ .a = s_lo, .b = c0f_mask } });
        const n_hi = try f.appendInst(gpa, bb_body, .bit_and, .i32, .{ .bin = .{ .a = s_hi, .b = c0f_mask } });
        const f_lo_u = try f.appendInst(gpa, bb_body, .int_to_float_u, .f32, .{ .un = .{ .a = n_lo } });
        const f_hi_u = try f.appendInst(gpa, bb_body, .int_to_float_u, .f32, .{ .un = .{ .a = n_hi } });
        const f_lo = try f.appendInst(gpa, bb_body, .fsub, .f32, .{ .bin = .{ .a = f_lo_u, .b = c8_f } });
        const f_hi = try f.appendInst(gpa, bb_body, .fsub, .f32, .{ .bin = .{ .a = f_hi_u, .b = c8_f } });
        const x_lo = try f.appendInst(gpa, bb_body, .load, .f32, .{ .load = .{ .ptr = x_lo_ptr, .off = @intCast(bi * 4), .flags = flags4 } });
        const x_hi = try f.appendInst(gpa, bb_body, .load, .f32, .{ .load = .{ .ptr = x_lo_ptr, .off = @intCast(64 + bi * 4), .flags = flags4 } });
        const p_lo = try f.appendInst(gpa, bb_body, .fmul, .f32, .{ .bin = .{ .a = f_lo, .b = x_lo } });
        const p_hi = try f.appendInst(gpa, bb_body, .fmul, .f32, .{ .bin = .{ .a = f_hi, .b = x_hi } });
        const pair = try f.appendInst(gpa, bb_body, .fadd, .f32, .{ .bin = .{ .a = p_lo, .b = p_hi } });
        local_dot = try f.appendInst(gpa, bb_body, .fadd, .f32, .{ .bin = .{ .a = local_dot, .b = pair } });
    }
    const scaled = try f.appendInst(gpa, bb_body, .fmul, .f32, .{ .bin = .{ .a = local_dot, .b = scale } });
    const next_acc = try f.appendInst(gpa, bb_body, .fadd, .f32, .{ .bin = .{ .a = acc, .b = scaled } });
    const next_wi = try f.appendInst(gpa, bb_body, .add, .i32, .{ .bin = .{ .a = wi, .b = c64_i32 } });
    _ = try f.addJmp(gpa, bb_body, bb_loop, &.{ next_wi, next_acc });

    const sg_sum = try f.appendInst(gpa, bb_done, .gpu_subgroup, .f32, .{ .gpu_subgroup = .{ .op = .fadd, .a = acc } });
    const is_sg_lane0 = try f.appendInst(gpa, bb_done, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = lane, .b = c0_i32 } });
    _ = try f.addBrIf(gpa, bb_done, is_sg_lane0, bb_sh_store, &.{}, bb_barrier, &.{});

    const sg_id = try f.appendInst(gpa, bb_sh_store, .div_u, .i32, .{ .bin = .{ .a = tid, .b = sg_size } });
    const sg_id64 = try f.appendInst(gpa, bb_sh_store, .zext, .i64, .{ .un = .{ .a = sg_id } });
    const sh_w_off = try f.appendInst(gpa, bb_sh_store, .mul, .i64, .{ .bin = .{ .a = sg_id64, .b = c4_i64 } });
    const sh_w_ptr = try f.appendInst(gpa, bb_sh_store, .ptr_add, .ptr, .{ .bin = .{ .a = sh_base, .b = sh_w_off } });
    _ = try f.appendInst(gpa, bb_sh_store, .store, .void, .{ .store = .{ .ptr = sh_w_ptr, .val = sg_sum, .off = 0, .flags = sflags4 } });
    _ = try f.addJmp(gpa, bb_sh_store, bb_barrier, &.{});

    _ = try f.appendInst(gpa, bb_barrier, .gpu_barrier, .void, .{ .gpu_barrier = .workgroup });
    const num_sg = try f.appendInst(gpa, bb_barrier, .div_u, .i32, .{ .bin = .{ .a = wg_size, .b = sg_size } });
    const is_lane0 = try f.appendInst(gpa, bb_barrier, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = tid, .b = c0_i32 } });
    _ = try f.addBrIf(gpa, bb_barrier, is_lane0, bb_red_hdr, &.{ c0_i32, c0_f }, bb_exit, &.{});

    const s_idx = try f.addBlockParam(gpa, bb_red_hdr, .i32);
    const total_acc = try f.addBlockParam(gpa, bb_red_hdr, .f32);
    const more_s = try f.appendInst(gpa, bb_red_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = s_idx, .b = num_sg } });
    _ = try f.addBrIf(gpa, bb_red_hdr, more_s, bb_red_body, &.{}, bb_write, &.{});

    const s_idx64 = try f.appendInst(gpa, bb_red_body, .zext, .i64, .{ .un = .{ .a = s_idx } });
    const sh_r_off = try f.appendInst(gpa, bb_red_body, .mul, .i64, .{ .bin = .{ .a = s_idx64, .b = c4_i64 } });
    const sh_r_ptr = try f.appendInst(gpa, bb_red_body, .ptr_add, .ptr, .{ .bin = .{ .a = sh_base, .b = sh_r_off } });
    const sh_val = try f.appendInst(gpa, bb_red_body, .load, .f32, .{ .load = .{ .ptr = sh_r_ptr, .off = 0, .flags = sflags4 } });
    const next_total = try f.appendInst(gpa, bb_red_body, .fadd, .f32, .{ .bin = .{ .a = total_acc, .b = sh_val } });
    const next_s = try f.appendInst(gpa, bb_red_body, .add, .i32, .{ .bin = .{ .a = s_idx, .b = c1_i32 } });
    _ = try f.addJmp(gpa, bb_red_body, bb_red_hdr, &.{ next_s, next_total });

    const y_off = try f.appendInst(gpa, bb_write, .mul, .i64, .{ .bin = .{ .a = row64, .b = c4_i64 } });
    const y_ptr = try f.appendInst(gpa, bb_write, .ptr_add, .ptr, .{ .bin = .{ .a = y_base, .b = y_off } });
    _ = try f.appendInst(gpa, bb_write, .store, .void, .{ .store = .{ .ptr = y_ptr, .val = total_acc, .off = 0, .flags = flags4 } });
    _ = try f.addJmp(gpa, bb_write, bb_exit, &.{});

    _ = try f.addRet(gpa, bb_exit, &.{});
    return f;
}

/// Builds `rmsnorm_f32` (`local = 256`, `grid = rows`) combining Wave64 subgroup reduction,
/// workgroup-shared memory reduction across subgroups, `gpu_barrier(.workgroup)`, `fsqrt`,
/// and elementwise weight scaling.
fn buildRmsNormIr(gpa: std.mem.Allocator) !Func {
    var f = Func.init("llm_rmsnorm_f32", gpu_target);
    errdefer f.deinit(gpa);

    // Holds up to 256 subgroup partial sums (safe for any subgroup_size >= 1 at local = 256).
    const sh_slot = try f.addGpuSharedSlot(gpa, .{ .elem_ty = .f32, .len = 256, .alignment = 4 });

    const bb_entry = try f.addBlock(gpa);
    const bb_sum_hdr = try f.addBlock(gpa);
    const bb_sum_body = try f.addBlock(gpa);
    const bb_sg_red = try f.addBlock(gpa);
    const bb_sh_store = try f.addBlock(gpa);
    const bb_barrier = try f.addBlock(gpa);
    const bb_sh_hdr = try f.addBlock(gpa);
    const bb_sh_body = try f.addBlock(gpa);
    const bb_inv = try f.addBlock(gpa);
    const bb_out_hdr = try f.addBlock(gpa);
    const bb_out_body = try f.addBlock(gpa);
    const bb_exit = try f.addBlock(gpa);

    const row = try f.appendInst(gpa, bb_entry, .gpu_builtin, .i32, .{ .gpu_builtin = .group_id_x });
    const tid = try f.appendInst(gpa, bb_entry, .gpu_builtin, .i32, .{ .gpu_builtin = .local_id_x });
    const wg_size = try f.appendInst(gpa, bb_entry, .gpu_builtin, .i32, .{ .gpu_builtin = .workgroup_size_x });
    const lane = try f.appendInst(gpa, bb_entry, .gpu_builtin, .i32, .{ .gpu_builtin = .subgroup_lane_id });
    const sg_size = try f.appendInst(gpa, bb_entry, .gpu_builtin, .i32, .{ .gpu_builtin = .subgroup_size });
    const x_base = try f.appendInst(gpa, bb_entry, .gpu_push_const, .ptr, .{ .gpu_push_const = @offsetOf(RmsNormPush, "x_ptr") });
    const w_base = try f.appendInst(gpa, bb_entry, .gpu_push_const, .ptr, .{ .gpu_push_const = @offsetOf(RmsNormPush, "w_ptr") });
    const out_base = try f.appendInst(gpa, bb_entry, .gpu_push_const, .ptr, .{ .gpu_push_const = @offsetOf(RmsNormPush, "out_ptr") });
    const hidden = try f.appendInst(gpa, bb_entry, .gpu_push_const, .i32, .{ .gpu_push_const = @offsetOf(RmsNormPush, "hidden") });
    const eps = try f.appendInst(gpa, bb_entry, .gpu_push_const, .f32, .{ .gpu_push_const = @offsetOf(RmsNormPush, "eps") });
    const sh_base = try f.appendInst(gpa, bb_entry, .gpu_shared_ptr, .ptr, .{ .slot_off = .{ .slot = sh_slot, .off = 0 } });

    const c0_i32 = try f.addIconst(gpa, bb_entry, .i32, 0);
    const c4_i64 = try f.addIconst(gpa, bb_entry, .i64, 4);
    const c0_f = try f.addFconst(gpa, bb_entry, .f32, @as(u32, @bitCast(@as(f32, 0.0))));
    const c1_f = try f.addFconst(gpa, bb_entry, .f32, @as(u32, @bitCast(@as(f32, 1.0))));
    const gflags = globalMemFlags(4);
    const sflags = sharedMemFlags(4);

    const row64 = try f.appendInst(gpa, bb_entry, .zext, .i64, .{ .un = .{ .a = row } });
    const hid64 = try f.appendInst(gpa, bb_entry, .zext, .i64, .{ .un = .{ .a = hidden } });
    const row_elems = try f.appendInst(gpa, bb_entry, .mul, .i64, .{ .bin = .{ .a = row64, .b = hid64 } });
    const row_bytes = try f.appendInst(gpa, bb_entry, .mul, .i64, .{ .bin = .{ .a = row_elems, .b = c4_i64 } });
    const x_row_ptr = try f.appendInst(gpa, bb_entry, .ptr_add, .ptr, .{ .bin = .{ .a = x_base, .b = row_bytes } });
    const out_row_ptr = try f.appendInst(gpa, bb_entry, .ptr_add, .ptr, .{ .bin = .{ .a = out_base, .b = row_bytes } });
    _ = try f.addJmp(gpa, bb_entry, bb_sum_hdr, &.{ tid, c0_f });

    // Phase 1: per-thread sum-of-squares accumulation across the row.
    const col1 = try f.addBlockParam(gpa, bb_sum_hdr, .i32);
    const sq_acc = try f.addBlockParam(gpa, bb_sum_hdr, .f32);
    const more1 = try f.appendInst(gpa, bb_sum_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = col1, .b = hidden } });
    _ = try f.addBrIf(gpa, bb_sum_hdr, more1, bb_sum_body, &.{}, bb_sg_red, &.{});

    const col1_64 = try f.appendInst(gpa, bb_sum_body, .zext, .i64, .{ .un = .{ .a = col1 } });
    const off1 = try f.appendInst(gpa, bb_sum_body, .mul, .i64, .{ .bin = .{ .a = col1_64, .b = c4_i64 } });
    const xp1 = try f.appendInst(gpa, bb_sum_body, .ptr_add, .ptr, .{ .bin = .{ .a = x_row_ptr, .b = off1 } });
    const xv1 = try f.appendInst(gpa, bb_sum_body, .load, .f32, .{ .load = .{ .ptr = xp1, .off = 0, .flags = gflags } });
    const x_sq = try f.appendInst(gpa, bb_sum_body, .fmul, .f32, .{ .bin = .{ .a = xv1, .b = xv1 } });
    const next_sq = try f.appendInst(gpa, bb_sum_body, .fadd, .f32, .{ .bin = .{ .a = sq_acc, .b = x_sq } });
    const next_col1 = try f.appendInst(gpa, bb_sum_body, .add, .i32, .{ .bin = .{ .a = col1, .b = wg_size } });
    _ = try f.addJmp(gpa, bb_sum_body, bb_sum_hdr, &.{ next_col1, next_sq });

    // Phase 2: Wave64 subgroup reduction; lane 0 publishes subgroup sum to shared memory.
    const sg_sum = try f.appendInst(gpa, bb_sg_red, .gpu_subgroup, .f32, .{ .gpu_subgroup = .{ .op = .fadd, .a = sq_acc } });
    const is_lane0 = try f.appendInst(gpa, bb_sg_red, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = lane, .b = c0_i32 } });
    _ = try f.addBrIf(gpa, bb_sg_red, is_lane0, bb_sh_store, &.{}, bb_barrier, &.{});

    const sg_id = try f.appendInst(gpa, bb_sh_store, .div_u, .i32, .{ .bin = .{ .a = tid, .b = sg_size } });
    const sg_id64 = try f.appendInst(gpa, bb_sh_store, .zext, .i64, .{ .un = .{ .a = sg_id } });
    const sh_w_off = try f.appendInst(gpa, bb_sh_store, .mul, .i64, .{ .bin = .{ .a = sg_id64, .b = c4_i64 } });
    const sh_w_ptr = try f.appendInst(gpa, bb_sh_store, .ptr_add, .ptr, .{ .bin = .{ .a = sh_base, .b = sh_w_off } });
    _ = try f.appendInst(gpa, bb_sh_store, .store, .void, .{ .store = .{ .ptr = sh_w_ptr, .val = sg_sum, .off = 0, .flags = sflags } });
    _ = try f.addJmp(gpa, bb_sh_store, bb_barrier, &.{});

    // Phase 3: uniform post-dominator barrier, then sum all subgroup partials uniformly.
    _ = try f.appendInst(gpa, bb_barrier, .gpu_barrier, .void, .{ .gpu_barrier = .workgroup });
    const num_sg = try f.appendInst(gpa, bb_barrier, .div_u, .i32, .{ .bin = .{ .a = wg_size, .b = sg_size } });
    const c1_i32 = try f.addIconst(gpa, bb_barrier, .i32, 1);
    _ = try f.addJmp(gpa, bb_barrier, bb_sh_hdr, &.{ c0_i32, c0_f });

    const s_idx = try f.addBlockParam(gpa, bb_sh_hdr, .i32);
    const total_acc = try f.addBlockParam(gpa, bb_sh_hdr, .f32);
    const more_s = try f.appendInst(gpa, bb_sh_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = s_idx, .b = num_sg } });
    _ = try f.addBrIf(gpa, bb_sh_hdr, more_s, bb_sh_body, &.{}, bb_inv, &.{});

    const s_idx64 = try f.appendInst(gpa, bb_sh_body, .zext, .i64, .{ .un = .{ .a = s_idx } });
    const sh_r_off = try f.appendInst(gpa, bb_sh_body, .mul, .i64, .{ .bin = .{ .a = s_idx64, .b = c4_i64 } });
    const sh_r_ptr = try f.appendInst(gpa, bb_sh_body, .ptr_add, .ptr, .{ .bin = .{ .a = sh_base, .b = sh_r_off } });
    const sh_val = try f.appendInst(gpa, bb_sh_body, .load, .f32, .{ .load = .{ .ptr = sh_r_ptr, .off = 0, .flags = sflags } });
    const next_total = try f.appendInst(gpa, bb_sh_body, .fadd, .f32, .{ .bin = .{ .a = total_acc, .b = sh_val } });
    const next_s = try f.appendInst(gpa, bb_sh_body, .add, .i32, .{ .bin = .{ .a = s_idx, .b = c1_i32 } });
    _ = try f.addJmp(gpa, bb_sh_body, bb_sh_hdr, &.{ next_s, next_total });

    const hidden_f = try f.appendInst(gpa, bb_inv, .int_to_float_u, .f32, .{ .un = .{ .a = hidden } });
    const mean_sq = try f.appendInst(gpa, bb_inv, .fdiv, .f32, .{ .bin = .{ .a = total_acc, .b = hidden_f } });
    const var_eps = try f.appendInst(gpa, bb_inv, .fadd, .f32, .{ .bin = .{ .a = mean_sq, .b = eps } });
    const rms = try f.appendInst(gpa, bb_inv, .fsqrt, .f32, .{ .un = .{ .a = var_eps } });
    const inv_rms = try f.appendInst(gpa, bb_inv, .fdiv, .f32, .{ .bin = .{ .a = c1_f, .b = rms } });
    _ = try f.addJmp(gpa, bb_inv, bb_out_hdr, &.{tid});

    // Phase 4: normalize and scale by weight vector.
    const col2 = try f.addBlockParam(gpa, bb_out_hdr, .i32);
    const more2 = try f.appendInst(gpa, bb_out_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = col2, .b = hidden } });
    _ = try f.addBrIf(gpa, bb_out_hdr, more2, bb_out_body, &.{}, bb_exit, &.{});

    const col2_64 = try f.appendInst(gpa, bb_out_body, .zext, .i64, .{ .un = .{ .a = col2 } });
    const off2 = try f.appendInst(gpa, bb_out_body, .mul, .i64, .{ .bin = .{ .a = col2_64, .b = c4_i64 } });
    const xp2 = try f.appendInst(gpa, bb_out_body, .ptr_add, .ptr, .{ .bin = .{ .a = x_row_ptr, .b = off2 } });
    const wp2 = try f.appendInst(gpa, bb_out_body, .ptr_add, .ptr, .{ .bin = .{ .a = w_base, .b = off2 } });
    const op2 = try f.appendInst(gpa, bb_out_body, .ptr_add, .ptr, .{ .bin = .{ .a = out_row_ptr, .b = off2 } });
    const xv2 = try f.appendInst(gpa, bb_out_body, .load, .f32, .{ .load = .{ .ptr = xp2, .off = 0, .flags = gflags } });
    const wv2 = try f.appendInst(gpa, bb_out_body, .load, .f32, .{ .load = .{ .ptr = wp2, .off = 0, .flags = gflags } });
    const norm = try f.appendInst(gpa, bb_out_body, .fmul, .f32, .{ .bin = .{ .a = xv2, .b = inv_rms } });
    const scaled = try f.appendInst(gpa, bb_out_body, .fmul, .f32, .{ .bin = .{ .a = norm, .b = wv2 } });
    _ = try f.appendInst(gpa, bb_out_body, .store, .void, .{ .store = .{ .ptr = op2, .val = scaled, .off = 0, .flags = gflags } });
    const next_col2 = try f.appendInst(gpa, bb_out_body, .add, .i32, .{ .bin = .{ .a = col2, .b = wg_size } });
    _ = try f.addJmp(gpa, bb_out_body, bb_out_hdr, &.{next_col2});

    _ = try f.addRet(gpa, bb_exit, &.{});
    return f;
}

/// Builds `rope_f32` (`grid = (n_heads, seq, 1)`, `local = 64`) applying half-rotated
/// rotary position embeddings using precomputed `cos`/`sin` tables.
///
/// Strides across `half_dim = head_dim / 2` in steps of `workgroup_size_x` so `head_dim > 128`
/// is supported, and widens element index arithmetic to `i64` to avoid 32-bit overflow.
fn buildRopeIr(gpa: std.mem.Allocator) !Func {
    var f = Func.init("llm_rope_f32", gpu_target);
    errdefer f.deinit(gpa);

    const bb_entry = try f.addBlock(gpa);
    const bb_loop = try f.addBlock(gpa);
    const bb_body = try f.addBlock(gpa);
    const bb_exit = try f.addBlock(gpa);

    const head = try f.appendInst(gpa, bb_entry, .gpu_builtin, .i32, .{ .gpu_builtin = .group_id_x });
    const pos = try f.appendInst(gpa, bb_entry, .gpu_builtin, .i32, .{ .gpu_builtin = .group_id_y });
    const tid = try f.appendInst(gpa, bb_entry, .gpu_builtin, .i32, .{ .gpu_builtin = .local_id_x });
    const wg_size = try f.appendInst(gpa, bb_entry, .gpu_builtin, .i32, .{ .gpu_builtin = .workgroup_size_x });
    const n_heads = try f.appendInst(gpa, bb_entry, .gpu_push_const, .i32, .{ .gpu_push_const = @offsetOf(RopePush, "n_heads") });
    const head_dim = try f.appendInst(gpa, bb_entry, .gpu_push_const, .i32, .{ .gpu_push_const = @offsetOf(RopePush, "head_dim") });
    const x_base = try f.appendInst(gpa, bb_entry, .gpu_push_const, .ptr, .{ .gpu_push_const = @offsetOf(RopePush, "x_ptr") });
    const cos_base = try f.appendInst(gpa, bb_entry, .gpu_push_const, .ptr, .{ .gpu_push_const = @offsetOf(RopePush, "cos_ptr") });
    const sin_base = try f.appendInst(gpa, bb_entry, .gpu_push_const, .ptr, .{ .gpu_push_const = @offsetOf(RopePush, "sin_ptr") });
    const out_base = try f.appendInst(gpa, bb_entry, .gpu_push_const, .ptr, .{ .gpu_push_const = @offsetOf(RopePush, "out_ptr") });
    const c1 = try f.addIconst(gpa, bb_entry, .i32, 1);
    const c4_i64 = try f.addIconst(gpa, bb_entry, .i64, 4);
    const flags4 = globalMemFlags(4);

    const half_dim = try f.appendInst(gpa, bb_entry, .shr_u, .i32, .{ .bin = .{ .a = head_dim, .b = c1 } });
    const pos64 = try f.appendInst(gpa, bb_entry, .zext, .i64, .{ .un = .{ .a = pos } });
    const head64 = try f.appendInst(gpa, bb_entry, .zext, .i64, .{ .un = .{ .a = head } });
    const nh64 = try f.appendInst(gpa, bb_entry, .zext, .i64, .{ .un = .{ .a = n_heads } });
    const hd64 = try f.appendInst(gpa, bb_entry, .zext, .i64, .{ .un = .{ .a = head_dim } });
    const half64 = try f.appendInst(gpa, bb_entry, .zext, .i64, .{ .un = .{ .a = half_dim } });

    const pos_nh = try f.appendInst(gpa, bb_entry, .mul, .i64, .{ .bin = .{ .a = pos64, .b = nh64 } });
    const row_h = try f.appendInst(gpa, bb_entry, .add, .i64, .{ .bin = .{ .a = pos_nh, .b = head64 } });
    const base_elem = try f.appendInst(gpa, bb_entry, .mul, .i64, .{ .bin = .{ .a = row_h, .b = hd64 } });
    const cs_row = try f.appendInst(gpa, bb_entry, .mul, .i64, .{ .bin = .{ .a = pos64, .b = half64 } });
    _ = try f.addJmp(gpa, bb_entry, bb_loop, &.{tid});

    const d = try f.addBlockParam(gpa, bb_loop, .i32);
    const in_bounds = try f.appendInst(gpa, bb_loop, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = d, .b = half_dim } });
    _ = try f.addBrIf(gpa, bb_loop, in_bounds, bb_body, &.{}, bb_exit, &.{});

    const d64 = try f.appendInst(gpa, bb_body, .zext, .i64, .{ .un = .{ .a = d } });
    const idx0_64 = try f.appendInst(gpa, bb_body, .add, .i64, .{ .bin = .{ .a = base_elem, .b = d64 } });
    const idx1_64 = try f.appendInst(gpa, bb_body, .add, .i64, .{ .bin = .{ .a = idx0_64, .b = half64 } });
    const off0 = try f.appendInst(gpa, bb_body, .mul, .i64, .{ .bin = .{ .a = idx0_64, .b = c4_i64 } });
    const off1 = try f.appendInst(gpa, bb_body, .mul, .i64, .{ .bin = .{ .a = idx1_64, .b = c4_i64 } });

    const cs_64 = try f.appendInst(gpa, bb_body, .add, .i64, .{ .bin = .{ .a = cs_row, .b = d64 } });
    const cs_off = try f.appendInst(gpa, bb_body, .mul, .i64, .{ .bin = .{ .a = cs_64, .b = c4_i64 } });

    const x0_ptr = try f.appendInst(gpa, bb_body, .ptr_add, .ptr, .{ .bin = .{ .a = x_base, .b = off0 } });
    const x1_ptr = try f.appendInst(gpa, bb_body, .ptr_add, .ptr, .{ .bin = .{ .a = x_base, .b = off1 } });
    const c_ptr = try f.appendInst(gpa, bb_body, .ptr_add, .ptr, .{ .bin = .{ .a = cos_base, .b = cs_off } });
    const s_ptr = try f.appendInst(gpa, bb_body, .ptr_add, .ptr, .{ .bin = .{ .a = sin_base, .b = cs_off } });
    const o0_ptr = try f.appendInst(gpa, bb_body, .ptr_add, .ptr, .{ .bin = .{ .a = out_base, .b = off0 } });
    const o1_ptr = try f.appendInst(gpa, bb_body, .ptr_add, .ptr, .{ .bin = .{ .a = out_base, .b = off1 } });

    const x0 = try f.appendInst(gpa, bb_body, .load, .f32, .{ .load = .{ .ptr = x0_ptr, .off = 0, .flags = flags4 } });
    const x1 = try f.appendInst(gpa, bb_body, .load, .f32, .{ .load = .{ .ptr = x1_ptr, .off = 0, .flags = flags4 } });
    const cv = try f.appendInst(gpa, bb_body, .load, .f32, .{ .load = .{ .ptr = c_ptr, .off = 0, .flags = flags4 } });
    const sv = try f.appendInst(gpa, bb_body, .load, .f32, .{ .load = .{ .ptr = s_ptr, .off = 0, .flags = flags4 } });

    const x0c = try f.appendInst(gpa, bb_body, .fmul, .f32, .{ .bin = .{ .a = x0, .b = cv } });
    const x1s = try f.appendInst(gpa, bb_body, .fmul, .f32, .{ .bin = .{ .a = x1, .b = sv } });
    const y0 = try f.appendInst(gpa, bb_body, .fsub, .f32, .{ .bin = .{ .a = x0c, .b = x1s } });
    const x0s = try f.appendInst(gpa, bb_body, .fmul, .f32, .{ .bin = .{ .a = x0, .b = sv } });
    const x1c = try f.appendInst(gpa, bb_body, .fmul, .f32, .{ .bin = .{ .a = x1, .b = cv } });
    const y1 = try f.appendInst(gpa, bb_body, .fadd, .f32, .{ .bin = .{ .a = x0s, .b = x1c } });

    _ = try f.appendInst(gpa, bb_body, .store, .void, .{ .store = .{ .ptr = o0_ptr, .val = y0, .off = 0, .flags = flags4 } });
    _ = try f.appendInst(gpa, bb_body, .store, .void, .{ .store = .{ .ptr = o1_ptr, .val = y1, .off = 0, .flags = flags4 } });
    const next_d = try f.appendInst(gpa, bb_body, .add, .i32, .{ .bin = .{ .a = d, .b = wg_size } });
    _ = try f.addJmp(gpa, bb_body, bb_loop, &.{next_d});

    _ = try f.addRet(gpa, bb_exit, &.{});
    return f;
}

/// Builds `swiglu_f32`: `out[i] = (gate[i] / (1 + exp(-gate[i]))) * up[i]` using `.fexp`.
fn buildSwiGluIr(gpa: std.mem.Allocator) !Func {
    var f = Func.init("llm_swiglu_f32", gpu_target);
    errdefer f.deinit(gpa);

    const bb_entry = try f.addBlock(gpa);
    const bb_body = try f.addBlock(gpa);
    const bb_exit = try f.addBlock(gpa);

    const gid = try f.appendInst(gpa, bb_entry, .gpu_builtin, .i32, .{ .gpu_builtin = .global_id_x });
    const n = try f.appendInst(gpa, bb_entry, .gpu_push_const, .i32, .{ .gpu_push_const = @offsetOf(SwiGluPush, "n") });
    const in_bounds = try f.appendInst(gpa, bb_entry, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = gid, .b = n } });
    _ = try f.addBrIf(gpa, bb_entry, in_bounds, bb_body, &.{}, bb_exit, &.{});

    const gate_base = try f.appendInst(gpa, bb_body, .gpu_push_const, .ptr, .{ .gpu_push_const = @offsetOf(SwiGluPush, "gate_ptr") });
    const up_base = try f.appendInst(gpa, bb_body, .gpu_push_const, .ptr, .{ .gpu_push_const = @offsetOf(SwiGluPush, "up_ptr") });
    const out_base = try f.appendInst(gpa, bb_body, .gpu_push_const, .ptr, .{ .gpu_push_const = @offsetOf(SwiGluPush, "out_ptr") });
    const c4_i64 = try f.addIconst(gpa, bb_body, .i64, 4);
    const c1_f = try f.addFconst(gpa, bb_body, .f32, @as(u32, @bitCast(@as(f32, 1.0))));
    const flags4 = globalMemFlags(4);

    const gid64 = try f.appendInst(gpa, bb_body, .zext, .i64, .{ .un = .{ .a = gid } });
    const off = try f.appendInst(gpa, bb_body, .mul, .i64, .{ .bin = .{ .a = gid64, .b = c4_i64 } });
    const g_ptr = try f.appendInst(gpa, bb_body, .ptr_add, .ptr, .{ .bin = .{ .a = gate_base, .b = off } });
    const u_ptr = try f.appendInst(gpa, bb_body, .ptr_add, .ptr, .{ .bin = .{ .a = up_base, .b = off } });
    const o_ptr = try f.appendInst(gpa, bb_body, .ptr_add, .ptr, .{ .bin = .{ .a = out_base, .b = off } });

    const g = try f.appendInst(gpa, bb_body, .load, .f32, .{ .load = .{ .ptr = g_ptr, .off = 0, .flags = flags4 } });
    const u = try f.appendInst(gpa, bb_body, .load, .f32, .{ .load = .{ .ptr = u_ptr, .off = 0, .flags = flags4 } });
    const neg_g = try f.appendInst(gpa, bb_body, .fneg, .f32, .{ .un = .{ .a = g } });
    const exp_ng = try f.appendInst(gpa, bb_body, .fexp, .f32, .{ .un = .{ .a = neg_g } });
    const denom = try f.appendInst(gpa, bb_body, .fadd, .f32, .{ .bin = .{ .a = c1_f, .b = exp_ng } });
    const silu = try f.appendInst(gpa, bb_body, .fdiv, .f32, .{ .bin = .{ .a = g, .b = denom } });
    const out = try f.appendInst(gpa, bb_body, .fmul, .f32, .{ .bin = .{ .a = silu, .b = u } });
    _ = try f.appendInst(gpa, bb_body, .store, .void, .{ .store = .{ .ptr = o_ptr, .val = out, .off = 0, .flags = flags4 } });
    _ = try f.addJmp(gpa, bb_body, bb_exit, &.{});

    _ = try f.addRet(gpa, bb_exit, &.{});
    return f;
}

test "llm-bench: live AMD RADV q4_0_gemv M=2048 K=2048" {
    if (builtin.os.tag != .linux) return error.SkipZigTest;
    const gpa = testing.allocator;

    var f = try buildQ4GemvIr(gpa);
    defer f.deinit(gpa);
    try optimizeAndVerify(gpa, &f);

    const spv = try emit_spv.emit(gpa, &f, .{
        .workgroup_size = .{ 64, 1, 1 },
        .push_const_size = @sizeOf(Q4GemvPush),
    });
    defer gpa.free(spv);

    var dev = try Device.initVulkan(gpa, .{});
    defer dev.deinit();

    const m: u32 = 2048;
    const k: u32 = 2048;
    try testing.expect(k % 32 == 0);
    const blocks_per_row: usize = k / 32;
    const total_blocks: usize = @as(usize, m) * blocks_per_row;
    const slab_bytes: usize = total_blocks * @sizeOf(Q4_0Block) + k * @sizeOf(f32) + m * @sizeOf(f32) + 64;
    var arena = try GpuArena.initAlloc(&dev, slab_bytes, 16, .{});
    defer arena.deinit(&dev);

    const w_sl = try arena.alloc(Q4_0Block, total_blocks);
    const x_sl = try arena.alloc(f32, k);
    const y_sl = try arena.alloc(f32, m);

    var rng = std.Random.DefaultPrng.init(0xA11CE42);
    const rand = rng.random();
    for (0..k) |col| {
        x_sl.host[col] = @as(f32, @floatFromInt(rand.intRangeAtMost(i32, -16, 16))) * 0.0625;
    }
    for (0..total_blocks) |bi| {
        w_sl.host[bi].scale = @as(f32, @floatFromInt(rand.intRangeAtMost(i32, 1, 15))) * 0.03125;
        for (0..16) |j| {
            const lo: u8 = rand.intRangeAtMost(u8, 0, 15);
            const hi: u8 = rand.intRangeAtMost(u8, 0, 15);
            w_sl.host[bi].qs[j] = lo | (hi << 4);
        }
    }
    @memset(y_sl.host, -999.0);

    var pipe = try dev.createComputePipeline(.{
        .spirv = .{ .words = spv, .entry_point = "main", .push_const_size = @sizeOf(Q4GemvPush) },
    });
    defer dev.destroyPipeline(&pipe);

    const push: Q4GemvPush = .{
        .w_ptr = w_sl.ptr,
        .x_ptr = x_sl.ptr,
        .y_ptr = y_sl.ptr,
        .m = m,
        .k = k,
    };
    const avg_ns = try benchDispatch(&dev, pipe, DispatchDims.linear(m), push, 5, 30);
    const bytes_touched: f64 = @floatFromInt(total_blocks * @sizeOf(Q4_0Block) + k * @sizeOf(f32) + m * @sizeOf(f32));
    const eff_gbps = bytes_touched / avg_ns;

    var max_err: f32 = 0.0;
    for (0..m) |row| {
        var ref_sum: f64 = 0.0;
        for (0..blocks_per_row) |b| {
            const blk = w_sl.host[row * blocks_per_row + b];
            var blk_dot: f64 = 0.0;
            for (0..16) |j| {
                const lo: f32 = @as(f32, @floatFromInt(blk.qs[j] & 0x0f)) - 8.0;
                const hi: f32 = @as(f32, @floatFromInt(blk.qs[j] >> 4)) - 8.0;
                blk_dot += @as(f64, lo) * @as(f64, x_sl.host[b * 32 + j]);
                blk_dot += @as(f64, hi) * @as(f64, x_sl.host[b * 32 + j + 16]);
            }
            ref_sum += blk_dot * @as(f64, blk.scale);
        }
        const err = @abs(y_sl.host[row] - @as(f32, @floatCast(ref_sum)));
        if (err > max_err) max_err = err;
        try testing.expect(err < 1e-4);
    }
    std.debug.print(
        "\n[LLM BENCH] q4_0_gemv M={d} K={d} ({d} words): avg_us={d:.1}, eff_bw={d:.2} GB/s, max_err={e:.2}\n",
        .{ m, k, spv.len, avg_ns / 1000.0, eff_gbps, max_err },
    );
}

test "llm-bench: live AMD RADV rmsnorm_f32 rows=64 hidden=2048" {
    if (builtin.os.tag != .linux) return error.SkipZigTest;
    const gpa = testing.allocator;

    var f = try buildRmsNormIr(gpa);
    defer f.deinit(gpa);
    try optimizeAndVerify(gpa, &f);

    const spv = try emit_spv.emit(gpa, &f, .{
        .workgroup_size = .{ 256, 1, 1 },
        .push_const_size = @sizeOf(RmsNormPush),
    });
    defer gpa.free(spv);

    var dev = try Device.initVulkan(gpa, .{});
    defer dev.deinit();

    const rows: u32 = 64;
    const hidden: u32 = 2048;
    const eps: f32 = 1e-5;
    const total: usize = @as(usize, rows) * hidden;
    const slab_bytes: usize = (2 * total + hidden) * @sizeOf(f32) + 64;
    var arena = try GpuArena.initAlloc(&dev, slab_bytes, 16, .{});
    defer arena.deinit(&dev);

    const x_sl = try arena.alloc(f32, total);
    const w_sl = try arena.alloc(f32, hidden);
    const out_sl = try arena.alloc(f32, total);

    var rng = std.Random.DefaultPrng.init(0xB00B1E5);
    const rand = rng.random();
    for (0..total) |i| {
        x_sl.host[i] = @as(f32, @floatFromInt(rand.intRangeAtMost(i32, -200, 200))) * 0.01;
    }
    for (0..hidden) |i| {
        w_sl.host[i] = 0.5 + @as(f32, @floatFromInt(rand.intRangeAtMost(i32, 0, 100))) * 0.01;
    }
    @memset(out_sl.host, -999.0);

    var pipe = try dev.createComputePipeline(.{
        .spirv = .{ .words = spv, .entry_point = "main", .push_const_size = @sizeOf(RmsNormPush) },
    });
    defer dev.destroyPipeline(&pipe);

    const push: RmsNormPush = .{
        .x_ptr = x_sl.ptr,
        .w_ptr = w_sl.ptr,
        .out_ptr = out_sl.ptr,
        .rows = rows,
        .hidden = hidden,
        .eps = eps,
    };
    const avg_ns = try benchDispatch(&dev, pipe, DispatchDims.linear(rows), push, 5, 30);
    const bytes_touched: f64 = @floatFromInt((2 * total + hidden) * @sizeOf(f32));
    const eff_gbps = bytes_touched / avg_ns;

    var max_err: f32 = 0.0;
    for (0..rows) |r| {
        var sq: f64 = 0.0;
        const base = r * hidden;
        for (0..hidden) |c| {
            const v: f64 = x_sl.host[base + c];
            sq += v * v;
        }
        const inv: f64 = 1.0 / @sqrt(sq / @as(f64, hidden) + @as(f64, eps));
        for (0..hidden) |c| {
            const ref: f32 = @floatCast(@as(f64, x_sl.host[base + c]) * inv * @as(f64, w_sl.host[c]));
            const err = @abs(out_sl.host[base + c] - ref);
            if (err > max_err) max_err = err;
            try testing.expect(err < 1e-4);
        }
    }
    std.debug.print(
        "[LLM BENCH] rmsnorm_f32 rows={d} hidden={d} ({d} words): avg_us={d:.1}, eff_bw={d:.2} GB/s, max_err={e:.2}\n",
        .{ rows, hidden, spv.len, avg_ns / 1000.0, eff_gbps, max_err },
    );
}

test "llm-bench: live AMD RADV rope_f32 seq=128 n_heads=16 head_dim=128" {
    if (builtin.os.tag != .linux) return error.SkipZigTest;
    const gpa = testing.allocator;

    var f = try buildRopeIr(gpa);
    defer f.deinit(gpa);
    try optimizeAndVerify(gpa, &f);

    const spv = try emit_spv.emit(gpa, &f, .{
        .workgroup_size = .{ 64, 1, 1 },
        .push_const_size = @sizeOf(RopePush),
    });
    defer gpa.free(spv);

    var dev = try Device.initVulkan(gpa, .{});
    defer dev.deinit();

    const seq: u32 = 128;
    const n_heads: u32 = 16;
    const head_dim: u32 = 128;
    const half_dim: u32 = head_dim / 2;
    const total: usize = @as(usize, seq) * n_heads * head_dim;
    const tbl_len: usize = @as(usize, seq) * half_dim;
    const slab_bytes: usize = (2 * total + 2 * tbl_len) * @sizeOf(f32) + 64;
    var arena = try GpuArena.initAlloc(&dev, slab_bytes, 16, .{});
    defer arena.deinit(&dev);

    const x_sl = try arena.alloc(f32, total);
    const cos_sl = try arena.alloc(f32, tbl_len);
    const sin_sl = try arena.alloc(f32, tbl_len);
    const out_sl = try arena.alloc(f32, total);

    var rng = std.Random.DefaultPrng.init(0xC051510);
    const rand = rng.random();
    for (0..total) |i| {
        x_sl.host[i] = @as(f32, @floatFromInt(rand.intRangeAtMost(i32, -256, 256))) * 0.015625;
    }
    for (0..seq) |p| {
        for (0..half_dim) |d| {
            const freq = 1.0 / std.math.pow(f64, 10000.0, @as(f64, @floatFromInt(2 * d)) / @as(f64, @floatFromInt(head_dim)));
            const angle = @as(f64, @floatFromInt(p)) * freq;
            cos_sl.host[p * half_dim + d] = @floatCast(@cos(angle));
            sin_sl.host[p * half_dim + d] = @floatCast(@sin(angle));
        }
    }
    @memset(out_sl.host, -999.0);

    var pipe = try dev.createComputePipeline(.{
        .spirv = .{ .words = spv, .entry_point = "main", .push_const_size = @sizeOf(RopePush) },
    });
    defer dev.destroyPipeline(&pipe);

    const push: RopePush = .{
        .x_ptr = x_sl.ptr,
        .cos_ptr = cos_sl.ptr,
        .sin_ptr = sin_sl.ptr,
        .out_ptr = out_sl.ptr,
        .n_heads = n_heads,
        .head_dim = head_dim,
    };
    const avg_ns = try benchDispatch(&dev, pipe, DispatchDims.init(n_heads, seq, 1), push, 5, 30);
    const bytes_touched: f64 = @floatFromInt((2 * total + 2 * tbl_len) * @sizeOf(f32));
    const eff_gbps = bytes_touched / avg_ns;

    var max_err: f32 = 0.0;
    for (0..seq) |p| {
        for (0..n_heads) |h| {
            const base = (p * n_heads + h) * head_dim;
            for (0..half_dim) |d| {
                const x0 = x_sl.host[base + d];
                const x1 = x_sl.host[base + d + half_dim];
                const c = cos_sl.host[p * half_dim + d];
                const s = sin_sl.host[p * half_dim + d];
                const e0 = @abs(out_sl.host[base + d] - (x0 * c - x1 * s));
                const e1 = @abs(out_sl.host[base + d + half_dim] - (x0 * s + x1 * c));
                if (e0 > max_err) max_err = e0;
                if (e1 > max_err) max_err = e1;
                try testing.expect(e0 < 1e-5);
                try testing.expect(e1 < 1e-5);
            }
        }
    }
    std.debug.print(
        "[LLM BENCH] rope_f32 seq={d} heads={d} dim={d} ({d} words): avg_us={d:.1}, eff_bw={d:.2} GB/s, max_err={e:.2}\n",
        .{ seq, n_heads, head_dim, spv.len, avg_ns / 1000.0, eff_gbps, max_err },
    );
}

test "llm-bench: live AMD RADV swiglu_f32 N=360448 via .fexp (GLSL.std.450 Exp)" {
    if (builtin.os.tag != .linux) return error.SkipZigTest;
    const gpa = testing.allocator;

    var f = try buildSwiGluIr(gpa);
    defer f.deinit(gpa);
    try optimizeAndVerify(gpa, &f);

    const spv = try emit_spv.emit(gpa, &f, .{
        .workgroup_size = .{ 64, 1, 1 },
        .push_const_size = @sizeOf(SwiGluPush),
    });
    defer gpa.free(spv);

    var dev = try Device.initVulkan(gpa, .{});
    defer dev.deinit();

    const n: u32 = 5632 * 64;
    const slab_bytes: usize = 3 * @as(usize, n) * @sizeOf(f32) + 64;
    var arena = try GpuArena.initAlloc(&dev, slab_bytes, 16, .{});
    defer arena.deinit(&dev);

    const gate_sl = try arena.alloc(f32, n);
    const up_sl = try arena.alloc(f32, n);
    const out_sl = try arena.alloc(f32, n);

    var rng = std.Random.DefaultPrng.init(0x571610);
    const rand = rng.random();
    for (0..n) |i| {
        gate_sl.host[i] = @as(f32, @floatFromInt(rand.intRangeAtMost(i32, -800, 800))) * 0.01;
        up_sl.host[i] = @as(f32, @floatFromInt(rand.intRangeAtMost(i32, -200, 200))) * 0.01;
    }
    @memset(out_sl.host, -999.0);

    var pipe = try dev.createComputePipeline(.{
        .spirv = .{ .words = spv, .entry_point = "main", .push_const_size = @sizeOf(SwiGluPush) },
    });
    defer dev.destroyPipeline(&pipe);

    const push: SwiGluPush = .{
        .gate_ptr = gate_sl.ptr,
        .up_ptr = up_sl.ptr,
        .out_ptr = out_sl.ptr,
        .n = n,
    };
    const avg_ns = try benchDispatch(&dev, pipe, DispatchDims.linear(@divCeil(n, 64)), push, 5, 30);
    const bytes_touched: f64 = @floatFromInt(3 * @as(usize, n) * @sizeOf(f32));
    const eff_gbps = bytes_touched / avg_ns;

    var max_err: f32 = 0.0;
    for (0..n) |i| {
        const g: f32 = gate_sl.host[i];
        const ref: f32 = (g / (1.0 + @exp(-g))) * up_sl.host[i];
        const err = @abs(out_sl.host[i] - ref);
        if (err > max_err) max_err = err;
        try testing.expect(err < 1e-5);
    }
    std.debug.print(
        "[LLM BENCH] swiglu_f32 N={d} ({d} words): avg_us={d:.1}, eff_bw={d:.2} GB/s, max_err={e:.2}\n",
        .{ n, spv.len, avg_ns / 1000.0, eff_gbps, max_err },
    );
}
