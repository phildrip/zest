//! TDD & live AMD RADV Vulkan 1.4 verification suite for the ZestSSA -> SPIR-V 1.6 emitter.
//!
//! Tests:
//! 1. `saxpy_f32` (`N = 1,048,576`): ZestSSA -> verify -> GVN -> LICM -> emit_spv -> live RADV (bit-exact).
//! 2. `reduce_sum_f32` (`N = 65,536`): workgroup shared-memory tree reduction with counted loop + `gpu_barrier(.workgroup)`.
//! 3. `subgroup_reduce_f32`: Wave64 `gpu_subgroup(.fadd)` + `gpu_builtin(.subgroup_lane_id)` + `subgroup_size`.
//! 4. `q4_0_gemv` (`M = 256, K = 1024`, block size 32): branchless 4-bit quantized matvec on live RADV with latency & GB/s.
//! 5. `atomic_add_u32`: 16,384 threads issuing global `gpu_atomic(.add)` on live RADV.
//! 6. Compiler guards: capability minimization, irreducible CFG rejection, verifier checks,
//!    barrier preservation across GVN/LICM, and CPU ISel (`x86_64` / `aarch64`) `error.Unsupported`.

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
const a64_isel = @import("../aarch64/isel.zig");
const emit_spv = @import("emit_spv.zig");

const Func = ir.Func;
const Cfg = cfg_mod.Cfg;
const MemFlags = ir.MemFlags;
const TargetConfig = ir.TargetConfig;

const gpu_target: TargetConfig = .{ .ptr_bits = 64, .endian = .little };

const SaxpyPush = extern struct {
    x_ptr: DevicePtr(f32),
    y_ptr: DevicePtr(f32),
    a: f32,
    n: u32,
};

const ReducePush = extern struct {
    in_ptr: DevicePtr(f32),
    out_ptr: DevicePtr(f32),
    n: u32,
    pad: u32 = 0,
};

const SubgroupPush = extern struct {
    in_ptr: DevicePtr(f32),
    out_sum_ptr: DevicePtr(f32),
    out_lane_ptr: DevicePtr(u32),
    out_sg_size_ptr: DevicePtr(u32),
};

const Q4GemvPush = extern struct {
    w_ptr: DevicePtr(Q4_0Block),
    x_ptr: DevicePtr(f32),
    y_ptr: DevicePtr(f32),
    m: u32,
    k: u32,
};

const AtomicPush = extern struct {
    counter_ptr: DevicePtr(u32),
};

const Q4_0Block = extern struct {
    scale: f32,
    qs: [16]u8,
};

comptime {
    std.debug.assert(@sizeOf(SaxpyPush) == 24);
    std.debug.assert(@sizeOf(ReducePush) == 24);
    std.debug.assert(@sizeOf(SubgroupPush) == 32);
    std.debug.assert(@sizeOf(Q4GemvPush) == 32);
    std.debug.assert(@sizeOf(AtomicPush) == 8);
    std.debug.assert(@sizeOf(Q4_0Block) == 20);
}

fn nowNs() u64 {
    var ts: std.os.linux.timespec = undefined;
    _ = std.os.linux.clock_gettime(.MONOTONIC, &ts);
    return @as(u64, @intCast(ts.sec)) * 1_000_000_000 + @as(u64, @intCast(ts.nsec));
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

fn spirvHasCapability(words: []const u32, want_cap: u32) bool {
    var i: usize = 5;
    while (i < words.len) {
        const header = words[i];
        const wc: usize = header >> 16;
        const op: u16 = @truncate(header);
        if (wc == 0 or i + wc > words.len) break;
        if (op == 17 and wc == 2 and words[i + 1] == want_cap) return true;
        i += wc;
    }
    return false;
}

fn spirvHasOpcode(words: []const u32, want_op: u16) bool {
    var i: usize = 5;
    while (i < words.len) {
        const header = words[i];
        const wc: usize = header >> 16;
        const op: u16 = @truncate(header);
        if (wc == 0 or i + wc > words.len) break;
        if (op == want_op) return true;
        i += wc;
    }
    return false;
}

/// Inspects a SPIR-V module to verify:
/// - No two `OpSelectionMerge` / `OpLoopMerge` instructions claim the same merge block ID.
/// - No `OpSelectionMerge` targets any `OpLoopMerge` continue target ID.
/// - No `OpBitcast` consumes or produces `OpTypeBool`.
/// - Every `OpLoad`/`OpStore` on a `Workgroup` pointer carries `Volatile (0x1)` when expected.
fn spirvAuditInvariants(gpa: std.mem.Allocator, words: []const u32) !struct {
    merge_count: usize,
    loop_count: usize,
    saw_volatile_access: bool,
    bool_uconvert_bad: bool,
    bool_bitcast_bad: bool,
    duplicate_phi_pred: bool,
} {
    var bool_ty_id: u32 = 0;
    var bool_ids: std.AutoHashMapUnmanaged(u32, void) = .empty;
    defer bool_ids.deinit(gpa);
    var merge_ids: std.AutoHashMapUnmanaged(u32, void) = .empty;
    defer merge_ids.deinit(gpa);
    var cont_ids: std.AutoHashMapUnmanaged(u32, void) = .empty;
    defer cont_ids.deinit(gpa);

    var merge_count: usize = 0;
    var loop_count: usize = 0;
    var saw_volatile_access = false;
    var bool_uconvert_bad = false;
    var bool_bitcast_bad = false;
    var duplicate_phi_pred = false;

    var i: usize = 5;
    while (i < words.len) {
        const header = words[i];
        const wc: usize = header >> 16;
        const op: u16 = @truncate(header);
        if (wc == 0 or i + wc > words.len) break;
        const inst = words[i .. i + wc];
        switch (op) {
            20 => { // OpTypeBool
                bool_ty_id = inst[1];
            },
            41, 42 => { // OpConstantTrue / OpConstantFalse
                try bool_ids.put(gpa, inst[2], {});
            },
            170, 171, 172, 173, 174, 175, 176, 177, 178, 179, 164, 165, 166, 167, 168 => {
                if (inst[1] == bool_ty_id) try bool_ids.put(gpa, inst[2], {});
            },
            113, 114 => { // OpUConvert / OpSConvert
                if (inst[1] == bool_ty_id or bool_ids.contains(inst[3])) bool_uconvert_bad = true;
            },
            124 => { // OpBitcast
                if (inst[1] == bool_ty_id or bool_ids.contains(inst[3])) bool_bitcast_bad = true;
            },
            61 => { // OpLoad
                if (inst.len >= 5 and (inst[4] & 0x1) != 0) saw_volatile_access = true;
            },
            62 => { // OpStore
                if (inst.len >= 4 and (inst[3] & 0x1) != 0) saw_volatile_access = true;
            },
            245 => { // OpPhi
                var seen_preds: std.AutoHashMapUnmanaged(u32, void) = .empty;
                defer seen_preds.deinit(gpa);
                var k: usize = 3;
                while (k + 1 < inst.len) : (k += 2) {
                    const gop = try seen_preds.getOrPut(gpa, inst[k + 1]);
                    if (gop.found_existing) duplicate_phi_pred = true;
                }
            },
            246 => { // OpLoopMerge
                loop_count += 1;
                merge_count += 1;
                const m = inst[1];
                const c = inst[2];
                const gm = try merge_ids.getOrPut(gpa, m);
                try testing.expect(!gm.found_existing);
                try cont_ids.put(gpa, c, {});
            },
            247 => { // OpSelectionMerge
                merge_count += 1;
                const m = inst[1];
                const gm = try merge_ids.getOrPut(gpa, m);
                try testing.expect(!gm.found_existing);
                try testing.expect(!cont_ids.contains(m));
            },
            else => {},
        }
        i += wc;
    }
    return .{
        .merge_count = merge_count,
        .loop_count = loop_count,
        .saw_volatile_access = saw_volatile_access,
        .bool_uconvert_bad = bool_uconvert_bad,
        .bool_bitcast_bad = bool_bitcast_bad,
        .duplicate_phi_pred = duplicate_phi_pred,
    };
}

/// Builds `saxpy_f32`: `if (gid.x < n) y[gid.x] = a * x[gid.x] + y[gid.x];` in ZestSSA IR.
fn buildSaxpyIr(gpa: std.mem.Allocator) !Func {
    var f = Func.init("saxpy_f32", gpu_target);
    errdefer f.deinit(gpa);

    const bb_entry = try f.addBlock(gpa);
    const bb_body = try f.addBlock(gpa);
    const bb_exit = try f.addBlock(gpa);

    const gid_x = try f.appendInst(gpa, bb_entry, .gpu_builtin, .i32, .{ .gpu_builtin = .global_id_x });
    const n = try f.appendInst(gpa, bb_entry, .gpu_push_const, .i32, .{ .gpu_push_const = @offsetOf(SaxpyPush, "n") });
    const in_bounds = try f.appendInst(gpa, bb_entry, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = gid_x, .b = n } });
    _ = try f.addBrIf(gpa, bb_entry, in_bounds, bb_body, &.{}, bb_exit, &.{});

    const x_base = try f.appendInst(gpa, bb_body, .gpu_push_const, .ptr, .{ .gpu_push_const = @offsetOf(SaxpyPush, "x_ptr") });
    const y_base = try f.appendInst(gpa, bb_body, .gpu_push_const, .ptr, .{ .gpu_push_const = @offsetOf(SaxpyPush, "y_ptr") });
    const a = try f.appendInst(gpa, bb_body, .gpu_push_const, .f32, .{ .gpu_push_const = @offsetOf(SaxpyPush, "a") });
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

/// Builds workgroup shared-memory tree reduction `reduce_sum_f32` (LocalSize = 64).
fn buildReduceSumIr(gpa: std.mem.Allocator) !Func {
    var f = Func.init("reduce_sum_f32", gpu_target);
    errdefer f.deinit(gpa);

    const sh_slot = try f.addGpuSharedSlot(gpa, .{ .elem_ty = .f32, .len = 64, .alignment = 4 });

    const bb_entry = try f.addBlock(gpa);
    const bb_load = try f.addBlock(gpa);
    const bb_store_sh = try f.addBlock(gpa);
    const bb_loop = try f.addBlock(gpa);
    const bb_active = try f.addBlock(gpa);
    const bb_latch = try f.addBlock(gpa);
    const bb_after_loop = try f.addBlock(gpa);
    const bb_write_out = try f.addBlock(gpa);
    const bb_exit = try f.addBlock(gpa);

    const tid = try f.appendInst(gpa, bb_entry, .gpu_builtin, .i32, .{ .gpu_builtin = .local_id_x });
    const gid = try f.appendInst(gpa, bb_entry, .gpu_builtin, .i32, .{ .gpu_builtin = .global_id_x });
    const group_id = try f.appendInst(gpa, bb_entry, .gpu_builtin, .i32, .{ .gpu_builtin = .group_id_x });
    const wg_size = try f.appendInst(gpa, bb_entry, .gpu_builtin, .i32, .{ .gpu_builtin = .workgroup_size_x });
    const n = try f.appendInst(gpa, bb_entry, .gpu_push_const, .i32, .{ .gpu_push_const = @offsetOf(ReducePush, "n") });
    const in_base = try f.appendInst(gpa, bb_entry, .gpu_push_const, .ptr, .{ .gpu_push_const = @offsetOf(ReducePush, "in_ptr") });
    const out_base = try f.appendInst(gpa, bb_entry, .gpu_push_const, .ptr, .{ .gpu_push_const = @offsetOf(ReducePush, "out_ptr") });
    const sh_base = try f.appendInst(gpa, bb_entry, .gpu_shared_ptr, .ptr, .{ .slot_off = .{ .slot = sh_slot, .off = 0 } });

    const zero_f = try f.addFconst(gpa, bb_entry, .f32, @as(u32, @bitCast(@as(f32, 0.0))));
    const in_bounds = try f.appendInst(gpa, bb_entry, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = gid, .b = n } });
    _ = try f.addBrIf(gpa, bb_entry, in_bounds, bb_load, &.{}, bb_store_sh, &.{zero_f});

    const four64 = try f.addIconst(gpa, bb_load, .i64, 4);
    const gid64 = try f.appendInst(gpa, bb_load, .zext, .i64, .{ .un = .{ .a = gid } });
    const in_off = try f.appendInst(gpa, bb_load, .mul, .i64, .{ .bin = .{ .a = gid64, .b = four64 } });
    const in_ptr = try f.appendInst(gpa, bb_load, .ptr_add, .ptr, .{ .bin = .{ .a = in_base, .b = in_off } });
    const loaded_val = try f.appendInst(gpa, bb_load, .load, .f32, .{ .load = .{ .ptr = in_ptr, .off = 0, .flags = globalMemFlags(4) } });
    _ = try f.addJmp(gpa, bb_load, bb_store_sh, &.{loaded_val});

    const p_val = try f.addBlockParam(gpa, bb_store_sh, .f32);
    const tid64 = try f.appendInst(gpa, bb_store_sh, .zext, .i64, .{ .un = .{ .a = tid } });
    const four_sh = try f.addIconst(gpa, bb_store_sh, .i64, 4);
    const tid_off = try f.appendInst(gpa, bb_store_sh, .mul, .i64, .{ .bin = .{ .a = tid64, .b = four_sh } });
    const sh_tid_ptr = try f.appendInst(gpa, bb_store_sh, .ptr_add, .ptr, .{ .bin = .{ .a = sh_base, .b = tid_off } });
    _ = try f.appendInst(gpa, bb_store_sh, .store, .void, .{ .store = .{ .ptr = sh_tid_ptr, .val = p_val, .off = 0, .flags = sharedMemFlags(4) } });
    _ = try f.appendInst(gpa, bb_store_sh, .gpu_barrier, .void, .{ .gpu_barrier = .workgroup });
    const c_one = try f.addIconst(gpa, bb_store_sh, .i32, 1);
    const init_stride = try f.appendInst(gpa, bb_store_sh, .shr_u, .i32, .{ .bin = .{ .a = wg_size, .b = c_one } });
    const c_zero = try f.addIconst(gpa, bb_store_sh, .i32, 0);
    _ = try f.addJmp(gpa, bb_store_sh, bb_loop, &.{init_stride});

    // Loop header: while (stride > 0) { if (tid < stride) sh[tid] += sh[tid + stride]; barrier(); stride >>= 1; }
    const stride = try f.addBlockParam(gpa, bb_loop, .i32);
    const cond_active = try f.appendInst(gpa, bb_loop, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = tid, .b = stride } });
    _ = try f.addBrIf(gpa, bb_loop, cond_active, bb_active, &.{}, bb_latch, &.{});

    const peer_idx = try f.appendInst(gpa, bb_active, .add, .i32, .{ .bin = .{ .a = tid, .b = stride } });
    const peer64 = try f.appendInst(gpa, bb_active, .zext, .i64, .{ .un = .{ .a = peer_idx } });
    const peer_off = try f.appendInst(gpa, bb_active, .mul, .i64, .{ .bin = .{ .a = peer64, .b = four_sh } });
    const sh_peer_ptr = try f.appendInst(gpa, bb_active, .ptr_add, .ptr, .{ .bin = .{ .a = sh_base, .b = peer_off } });
    const lhs = try f.appendInst(gpa, bb_active, .load, .f32, .{ .load = .{ .ptr = sh_tid_ptr, .off = 0, .flags = sharedMemFlags(4) } });
    const rhs = try f.appendInst(gpa, bb_active, .load, .f32, .{ .load = .{ .ptr = sh_peer_ptr, .off = 0, .flags = sharedMemFlags(4) } });
    const sum = try f.appendInst(gpa, bb_active, .fadd, .f32, .{ .bin = .{ .a = lhs, .b = rhs } });
    _ = try f.appendInst(gpa, bb_active, .store, .void, .{ .store = .{ .ptr = sh_tid_ptr, .val = sum, .off = 0, .flags = sharedMemFlags(4) } });
    _ = try f.addJmp(gpa, bb_active, bb_latch, &.{});

    _ = try f.appendInst(gpa, bb_latch, .gpu_barrier, .void, .{ .gpu_barrier = .workgroup });
    const next_stride = try f.appendInst(gpa, bb_latch, .shr_u, .i32, .{ .bin = .{ .a = stride, .b = c_one } });
    const keep_going = try f.appendInst(gpa, bb_latch, .icmp, .i1, .{ .icmp = .{ .cond = .ugt, .a = next_stride, .b = c_zero } });
    _ = try f.addBrIf(gpa, bb_latch, keep_going, bb_loop, &.{next_stride}, bb_after_loop, &.{});

    const is_lane0 = try f.appendInst(gpa, bb_after_loop, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = tid, .b = c_zero } });
    _ = try f.addBrIf(gpa, bb_after_loop, is_lane0, bb_write_out, &.{}, bb_exit, &.{});

    const total = try f.appendInst(gpa, bb_write_out, .load, .f32, .{ .load = .{ .ptr = sh_base, .off = 0, .flags = sharedMemFlags(4) } });
    const grp64 = try f.appendInst(gpa, bb_write_out, .zext, .i64, .{ .un = .{ .a = group_id } });
    const out_off = try f.appendInst(gpa, bb_write_out, .mul, .i64, .{ .bin = .{ .a = grp64, .b = four_sh } });
    const out_ptr = try f.appendInst(gpa, bb_write_out, .ptr_add, .ptr, .{ .bin = .{ .a = out_base, .b = out_off } });
    _ = try f.appendInst(gpa, bb_write_out, .store, .void, .{ .store = .{ .ptr = out_ptr, .val = total, .off = 0, .flags = globalMemFlags(4) } });
    _ = try f.addJmp(gpa, bb_write_out, bb_exit, &.{});

    _ = try f.addRet(gpa, bb_exit, &.{});
    return f;
}

/// Builds `subgroup_reduce_f32`: records `subgroup_lane_id`, `subgroup_size`, and `gpu_subgroup(.fadd)`.
fn buildSubgroupReduceIr(gpa: std.mem.Allocator) !Func {
    var f = Func.init("subgroup_reduce_f32", gpu_target);
    errdefer f.deinit(gpa);

    const bb_entry = try f.addBlock(gpa);
    const bb_write_sum = try f.addBlock(gpa);
    const bb_exit = try f.addBlock(gpa);

    const lane = try f.appendInst(gpa, bb_entry, .gpu_builtin, .i32, .{ .gpu_builtin = .subgroup_lane_id });
    const sg_size = try f.appendInst(gpa, bb_entry, .gpu_builtin, .i32, .{ .gpu_builtin = .subgroup_size });
    const in_base = try f.appendInst(gpa, bb_entry, .gpu_push_const, .ptr, .{ .gpu_push_const = @offsetOf(SubgroupPush, "in_ptr") });
    const sum_base = try f.appendInst(gpa, bb_entry, .gpu_push_const, .ptr, .{ .gpu_push_const = @offsetOf(SubgroupPush, "out_sum_ptr") });
    const lane_base = try f.appendInst(gpa, bb_entry, .gpu_push_const, .ptr, .{ .gpu_push_const = @offsetOf(SubgroupPush, "out_lane_ptr") });
    const sg_base = try f.appendInst(gpa, bb_entry, .gpu_push_const, .ptr, .{ .gpu_push_const = @offsetOf(SubgroupPush, "out_sg_size_ptr") });

    const four64 = try f.addIconst(gpa, bb_entry, .i64, 4);
    const lane64 = try f.appendInst(gpa, bb_entry, .zext, .i64, .{ .un = .{ .a = lane } });
    const off = try f.appendInst(gpa, bb_entry, .mul, .i64, .{ .bin = .{ .a = lane64, .b = four64 } });
    const flags4 = globalMemFlags(4);

    const in_ptr = try f.appendInst(gpa, bb_entry, .ptr_add, .ptr, .{ .bin = .{ .a = in_base, .b = off } });
    const val = try f.appendInst(gpa, bb_entry, .load, .f32, .{ .load = .{ .ptr = in_ptr, .off = 0, .flags = flags4 } });
    const reduced = try f.appendInst(gpa, bb_entry, .gpu_subgroup, .f32, .{ .gpu_subgroup = .{ .op = .fadd, .a = val } });

    const lane_ptr = try f.appendInst(gpa, bb_entry, .ptr_add, .ptr, .{ .bin = .{ .a = lane_base, .b = off } });
    const sg_ptr = try f.appendInst(gpa, bb_entry, .ptr_add, .ptr, .{ .bin = .{ .a = sg_base, .b = off } });
    _ = try f.appendInst(gpa, bb_entry, .store, .void, .{ .store = .{ .ptr = lane_ptr, .val = lane, .off = 0, .flags = flags4 } });
    _ = try f.appendInst(gpa, bb_entry, .store, .void, .{ .store = .{ .ptr = sg_ptr, .val = sg_size, .off = 0, .flags = flags4 } });

    const c_zero = try f.addIconst(gpa, bb_entry, .i32, 0);
    const is_lane0 = try f.appendInst(gpa, bb_entry, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = lane, .b = c_zero } });
    _ = try f.addBrIf(gpa, bb_entry, is_lane0, bb_write_sum, &.{}, bb_exit, &.{});

    _ = try f.appendInst(gpa, bb_write_sum, .store, .void, .{ .store = .{ .ptr = sum_base, .val = reduced, .off = 0, .flags = flags4 } });
    _ = try f.addJmp(gpa, bb_write_sum, bb_exit, &.{});

    _ = try f.addRet(gpa, bb_exit, &.{});
    return f;
}

/// Builds branchless `q4_0_gemv`: 1 Wave64 workgroup per output row (`grid = M`, `local = 64`).
///
/// Each Q4_0 block is 20 bytes: `[scale: f32, qs: [16]u8]` representing 32 quantized weights
/// where low nibble of `qs[j]` is weight `j` and high nibble of `qs[j]` is weight `j + 16`,
/// dequantized branchlessly as `scale * (float(nibble) - 8.0)`.
///
/// Each lane strides across `blocks_per_row = k / 32` blocks in steps of 64 (or when `k = 1024`,
/// 32 blocks * 4 `u32` words = 128 `u32` words -> 2 words per lane in Wave64!), accumulates
/// completely branchlessly, reduces with `gpu_subgroup(.fadd)`, and lane 0 stores `y[row]`.
fn buildQ4GemvIr(gpa: std.mem.Allocator) !Func {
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
    const w_base = try f.appendInst(gpa, bb_entry, .gpu_push_const, .ptr, .{ .gpu_push_const = @offsetOf(Q4GemvPush, "w_ptr") });
    const x_base = try f.appendInst(gpa, bb_entry, .gpu_push_const, .ptr, .{ .gpu_push_const = @offsetOf(Q4GemvPush, "x_ptr") });
    const y_base = try f.appendInst(gpa, bb_entry, .gpu_push_const, .ptr, .{ .gpu_push_const = @offsetOf(Q4GemvPush, "y_ptr") });
    const k = try f.appendInst(gpa, bb_entry, .gpu_push_const, .i32, .{ .gpu_push_const = @offsetOf(Q4GemvPush, "k") });

    const c0_i32 = try f.addIconst(gpa, bb_entry, .i32, 0);
    const c2_i32 = try f.addIconst(gpa, bb_entry, .i32, 2);
    const c3_i32 = try f.addIconst(gpa, bb_entry, .i32, 3);
    const c4_i32 = try f.addIconst(gpa, bb_entry, .i32, 4);
    const c5_i32 = try f.addIconst(gpa, bb_entry, .i32, 5);
    const c64_i32 = try f.addIconst(gpa, bb_entry, .i32, 64);
    const c0f_mask = try f.addIconst(gpa, bb_entry, .i32, 0x0f);
    const c8_f = try f.addFconst(gpa, bb_entry, .f32, @as(u32, @bitCast(@as(f32, 8.0))));
    const c0_f = try f.addFconst(gpa, bb_entry, .f32, @as(u32, @bitCast(@as(f32, 0.0))));
    const c20_i64 = try f.addIconst(gpa, bb_entry, .i64, 20);
    const c4_i64 = try f.addIconst(gpa, bb_entry, .i64, 4);
    const flags4 = globalMemFlags(4);

    // Total 4-byte packed-nibble words per row = (k / 32) * 4 = k >> 3.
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

    // Block index `blk_idx = wi >> 2`, word within block `sub_w = wi & 3` (0..3).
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

    // Base element index in x for the 4 low nibbles: blk_idx * 32 + sub_w * 4.
    const blk_x_base = try f.appendInst(gpa, bb_body, .shl, .i32, .{ .bin = .{ .a = blk_idx, .b = c5_i32 } });
    const sub_x_base = try f.appendInst(gpa, bb_body, .shl, .i32, .{ .bin = .{ .a = sub_w, .b = c2_i32 } });
    const x_idx0 = try f.appendInst(gpa, bb_body, .add, .i32, .{ .bin = .{ .a = blk_x_base, .b = sub_x_base } });
    const x_idx0_64 = try f.appendInst(gpa, bb_body, .zext, .i64, .{ .un = .{ .a = x_idx0 } });
    const x_off0 = try f.appendInst(gpa, bb_body, .mul, .i64, .{ .bin = .{ .a = x_idx0_64, .b = c4_i64 } });
    const x_lo_ptr = try f.appendInst(gpa, bb_body, .ptr_add, .ptr, .{ .bin = .{ .a = x_base, .b = x_off0 } });
    // High nibbles correspond to elements `x_idx0 + 16..19` (+64 bytes).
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

    _ = c4_i32;
    const row_sum = try f.appendInst(gpa, bb_done, .gpu_subgroup, .f32, .{ .gpu_subgroup = .{ .op = .fadd, .a = acc } });
    const is_lane0 = try f.appendInst(gpa, bb_done, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = tid, .b = c0_i32 } });
    _ = try f.addBrIf(gpa, bb_done, is_lane0, bb_write, &.{}, bb_exit, &.{});

    const y_off = try f.appendInst(gpa, bb_write, .mul, .i64, .{ .bin = .{ .a = row64, .b = c4_i64 } });
    const y_ptr = try f.appendInst(gpa, bb_write, .ptr_add, .ptr, .{ .bin = .{ .a = y_base, .b = y_off } });
    _ = try f.appendInst(gpa, bb_write, .store, .void, .{ .store = .{ .ptr = y_ptr, .val = row_sum, .off = 0, .flags = flags4 } });
    _ = try f.addJmp(gpa, bb_write, bb_exit, &.{});

    _ = try f.addRet(gpa, bb_exit, &.{});
    return f;
}

/// Builds `atomic_add_u32`: every invocation performs `gpu_atomic(.add)` on `counter_ptr`.
fn buildAtomicAddIr(gpa: std.mem.Allocator) !Func {
    var f = Func.init("atomic_add_u32", gpu_target);
    errdefer f.deinit(gpa);

    const bb_entry = try f.addBlock(gpa);
    const ptr = try f.appendInst(gpa, bb_entry, .gpu_push_const, .ptr, .{ .gpu_push_const = @offsetOf(AtomicPush, "counter_ptr") });
    const one = try f.addIconst(gpa, bb_entry, .i32, 1);
    var flags = globalMemFlags(4);
    flags.is_atomic = true;
    _ = try f.appendInst(gpa, bb_entry, .gpu_atomic, .i32, .{ .gpu_atomic = .{ .op = .add, .flags = flags, .ptr = ptr, .val = one } });
    _ = try f.addRet(gpa, bb_entry, &.{});
    return f;
}

test "spirv: live AMD RADV saxpy_f32 N=1048576 bit-exact via ZestSSA -> GVN -> LICM -> emit_spv" {
    if (builtin.os.tag != .linux) return error.SkipZigTest;
    const gpa = testing.allocator;

    var f = try buildSaxpyIr(gpa);
    defer f.deinit(gpa);
    try optimizeAndVerify(gpa, &f);

    const spv = try emit_spv.emit(gpa, &f, .{
        .workgroup_size = .{ 64, 1, 1 },
        .push_const_size = @sizeOf(SaxpyPush),
    });
    defer gpa.free(spv);

    try testing.expectEqual(@as(u32, 0x07230203), spv[0]);
    try testing.expectEqual(@as(u32, 0x00010600), spv[1]);
    // Capability minimization: SAXPY must not pull unused caps.
    try testing.expect(spirvHasCapability(spv, 1)); // Shader
    try testing.expect(spirvHasCapability(spv, 11)); // Int64
    try testing.expect(spirvHasCapability(spv, 5347)); // PhysicalStorageBufferAddresses
    try testing.expect(!spirvHasCapability(spv, 10)); // Float64
    try testing.expect(!spirvHasCapability(spv, 39)); // Int8
    try testing.expect(!spirvHasCapability(spv, 22)); // Int16
    try testing.expect(!spirvHasCapability(spv, 61)); // GroupNonUniform

    var dev = try Device.initVulkan(gpa, .{});
    defer dev.deinit();
    const info = dev.deviceInfo();
    try testing.expect(std.mem.indexOf(u8, info.name(), "llvmpipe") == null);

    const n: u32 = 1_048_576;
    const a_scalar: f32 = 2.375;
    var arena = try GpuArena.initAlloc(&dev, 2 * @as(usize, n) * @sizeOf(f32), 16, .{});
    defer arena.deinit(&dev);
    const x_sl = try arena.alloc(f32, n);
    const y_sl = try arena.alloc(f32, n);

    for (0..n) |i| {
        x_sl.host[i] = @as(f32, @floatFromInt(@as(i32, @intCast(i % 2048)) - 1024)) * 0.125 + 0.5;
        y_sl.host[i] = @as(f32, @floatFromInt(i % 997)) * 0.25 - 10.0;
    }

    var pipe = try dev.createComputePipeline(.{
        .spirv = .{
            .words = spv,
            .entry_point = "main",
            .push_const_size = @sizeOf(SaxpyPush),
        },
    });
    defer dev.destroyPipeline(&pipe);

    var cmd = try dev.beginCmd();
    try cmd.dispatch(pipe, DispatchDims.linear(@divCeil(n, 64)), SaxpyPush{
        .x_ptr = x_sl.ptr,
        .y_ptr = y_sl.ptr,
        .a = a_scalar,
        .n = n,
    });
    try dev.endCmd(&cmd);
    const t0 = nowNs();
    const ticket = try dev.submit(&cmd);
    try dev.awaitTimeline(ticket);
    const elapsed_us = @as(f64, @floatFromInt(nowNs() - t0)) / 1000.0;

    for (0..n) |i| {
        const y0: f32 = @as(f32, @floatFromInt(i % 997)) * 0.25 - 10.0;
        const exp: f32 = a_scalar * x_sl.host[i] + y0;
        try testing.expectEqual(@as(u32, @bitCast(exp)), @as(u32, @bitCast(y_sl.host[i])));
    }
    std.debug.print(
        "\n[SPIRV LIVE] {s}: saxpy_f32 N={d} ({d} words, {d:.1} us) 100% bit-exact!\n",
        .{ info.name(), n, spv.len, elapsed_us },
    );
}

test "spirv: live AMD RADV reduce_sum_f32 workgroup shared-memory tree reduction" {
    if (builtin.os.tag != .linux) return error.SkipZigTest;
    const gpa = testing.allocator;

    var f = try buildReduceSumIr(gpa);
    defer f.deinit(gpa);
    try optimizeAndVerify(gpa, &f);

    const spv = try emit_spv.emit(gpa, &f, .{
        .workgroup_size = .{ 64, 1, 1 },
        .push_const_size = @sizeOf(ReducePush),
    });
    defer gpa.free(spv);

    var dev = try Device.initVulkan(gpa, .{});
    defer dev.deinit();

    const n: u32 = 65_536;
    const groups: u32 = n / 64;
    var arena = try GpuArena.initAlloc(&dev, (@as(usize, n) + groups) * @sizeOf(f32), 16, .{});
    defer arena.deinit(&dev);
    const in_sl = try arena.alloc(f32, n);
    const out_sl = try arena.alloc(f32, groups);

    var cpu_total: f64 = 0.0;
    for (0..n) |i| {
        const v: f32 = @as(f32, @floatFromInt(@as(i32, @intCast(i % 97)) - 48)) * 0.01;
        in_sl.host[i] = v;
        cpu_total += v;
    }
    @memset(out_sl.host, -999.0);

    var pipe = try dev.createComputePipeline(.{
        .spirv = .{
            .words = spv,
            .entry_point = "main",
            .push_const_size = @sizeOf(ReducePush),
        },
    });
    defer dev.destroyPipeline(&pipe);

    var cmd = try dev.beginCmd();
    try cmd.dispatch(pipe, DispatchDims.linear(groups), ReducePush{
        .in_ptr = in_sl.ptr,
        .out_ptr = out_sl.ptr,
        .n = n,
    });
    try dev.endCmd(&cmd);
    const ticket = try dev.submit(&cmd);
    try dev.awaitTimeline(ticket);

    var gpu_total: f64 = 0.0;
    for (0..groups) |g| {
        var grp_cpu: f32 = 0.0;
        for (0..64) |t| grp_cpu += in_sl.host[g * 64 + t];
        try testing.expect(@abs(out_sl.host[g] - grp_cpu) < 1e-4);
        gpu_total += out_sl.host[g];
    }
    try testing.expect(@abs(gpu_total - cpu_total) < 1e-4);
    std.debug.print(
        "[SPIRV LIVE] reduce_sum_f32 N={d} groups={d} ({d} words): gpu={d:.6} cpu={d:.6} err={e:.2}\n",
        .{ n, groups, spv.len, gpu_total, cpu_total, @abs(gpu_total - cpu_total) },
    );
}

test "spirv: live AMD RADV Wave64 subgroup_reduce_f32" {
    if (builtin.os.tag != .linux) return error.SkipZigTest;
    const gpa = testing.allocator;

    var f = try buildSubgroupReduceIr(gpa);
    defer f.deinit(gpa);
    try optimizeAndVerify(gpa, &f);

    const spv = try emit_spv.emit(gpa, &f, .{
        .workgroup_size = .{ 64, 1, 1 },
        .push_const_size = @sizeOf(SubgroupPush),
    });
    defer gpa.free(spv);

    try testing.expect(spirvHasCapability(spv, 61)); // GroupNonUniform
    try testing.expect(spirvHasCapability(spv, 63)); // GroupNonUniformArithmetic
    try testing.expect(!spirvHasCapability(spv, 64)); // GroupNonUniformBallot not used

    var dev = try Device.initVulkan(gpa, .{});
    defer dev.deinit();

    var arena = try GpuArena.initAlloc(&dev, 64 * 16 + 16, 16, .{});
    defer arena.deinit(&dev);
    const in_sl = try arena.alloc(f32, 64);
    const sum_sl = try arena.alloc(f32, 1);
    const lane_sl = try arena.alloc(u32, 64);
    const sg_sl = try arena.alloc(u32, 64);

    // Exact dyadic integers so IEEE-754 Wave64 sum is 100% bit-exact regardless of reduction tree order.
    var expected: f32 = 0.0;
    for (0..64) |i| {
        const v: f32 = @floatFromInt(i + 1);
        in_sl.host[i] = v;
        expected += v;
    }
    sum_sl.host[0] = -1.0;
    @memset(lane_sl.host, 0xffff);
    @memset(sg_sl.host, 0);

    var pipe = try dev.createComputePipeline(.{
        .spirv = .{
            .words = spv,
            .entry_point = "main",
            .push_const_size = @sizeOf(SubgroupPush),
        },
    });
    defer dev.destroyPipeline(&pipe);

    var cmd = try dev.beginCmd();
    try cmd.dispatch(pipe, DispatchDims.linear(1), SubgroupPush{
        .in_ptr = in_sl.ptr,
        .out_sum_ptr = sum_sl.ptr,
        .out_lane_ptr = lane_sl.ptr,
        .out_sg_size_ptr = sg_sl.ptr,
    });
    try dev.endCmd(&cmd);
    const ticket = try dev.submit(&cmd);
    try dev.awaitTimeline(ticket);

    try testing.expectEqual(@as(u32, @bitCast(expected)), @as(u32, @bitCast(sum_sl.host[0])));
    for (0..64) |i| {
        try testing.expectEqual(@as(u32, @intCast(i)), lane_sl.host[i]);
        try testing.expectEqual(@as(u32, 64), sg_sl.host[i]);
    }
    std.debug.print(
        "[SPIRV LIVE] subgroup_reduce_f32 Wave64 ({d} words): sum={d:.1} exact (expected {d:.1})\n",
        .{ spv.len, sum_sl.host[0], expected },
    );
}

test "spirv: live AMD RADV q4_0_gemv M=256 K=1024 branchless 4-bit quantized matvec" {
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

    const m: u32 = 256;
    const k: u32 = 1024;
    const blocks_per_row: usize = k / 32;
    const total_blocks: usize = @as(usize, m) * blocks_per_row;
    const slab_bytes: usize = total_blocks * @sizeOf(Q4_0Block) + k * @sizeOf(f32) + m * @sizeOf(f32) + 64;
    var arena = try GpuArena.initAlloc(&dev, slab_bytes, 16, .{});
    defer arena.deinit(&dev);

    const w_sl = try arena.alloc(Q4_0Block, total_blocks);
    const x_sl = try arena.alloc(f32, k);
    const y_sl = try arena.alloc(f32, m);

    var rng = std.Random.DefaultPrng.init(0xC0DEC0DE);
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
        .spirv = .{
            .words = spv,
            .entry_point = "main",
            .push_const_size = @sizeOf(Q4GemvPush),
        },
    });
    defer dev.destroyPipeline(&pipe);

    const push: Q4GemvPush = .{
        .w_ptr = w_sl.ptr,
        .x_ptr = x_sl.ptr,
        .y_ptr = y_sl.ptr,
        .m = m,
        .k = k,
    };

    // Warmup dispatch.
    {
        var cmd = try dev.beginCmd();
        try cmd.dispatch(pipe, DispatchDims.linear(m), push);
        try dev.endCmd(&cmd);
        try dev.awaitTimeline(try dev.submit(&cmd));
    }

    // Timed dispatches.
    const iters: usize = 20;
    const t0 = nowNs();
    for (0..iters) |_| {
        var cmd = try dev.beginCmd();
        try cmd.dispatch(pipe, DispatchDims.linear(m), push);
        try dev.endCmd(&cmd);
        try dev.awaitTimeline(try dev.submit(&cmd));
    }
    const avg_ns = @as(f64, @floatFromInt(nowNs() - t0)) / @as(f64, @floatFromInt(iters));
    const bytes_touched: f64 = @floatFromInt(total_blocks * @sizeOf(Q4_0Block) + k * @sizeOf(f32) + m * @sizeOf(f32));
    const eff_gbps = bytes_touched / avg_ns; // bytes/ns == GB/s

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
        "[SPIRV LIVE] q4_0_gemv M={d} K={d} ({d} words): max_err={e:.2}, avg_latency={d:.1} us, eff_bw={d:.2} GB/s\n",
        .{ m, k, spv.len, max_err, avg_ns / 1000.0, eff_gbps },
    );
}

test "spirv: live AMD RADV global gpu_atomic(.add)" {
    if (builtin.os.tag != .linux) return error.SkipZigTest;
    const gpa = testing.allocator;

    var f = try buildAtomicAddIr(gpa);
    defer f.deinit(gpa);
    try optimizeAndVerify(gpa, &f);

    const spv = try emit_spv.emit(gpa, &f, .{
        .workgroup_size = .{ 64, 1, 1 },
        .push_const_size = @sizeOf(AtomicPush),
    });
    defer gpa.free(spv);

    var dev = try Device.initVulkan(gpa, .{});
    defer dev.deinit();

    var counter = try dev.allocBuffer(u32, 1, .{});
    defer dev.freeBuffer(u32, &counter);
    counter.mappedSlice()[0] = 0;

    var pipe = try dev.createComputePipeline(.{
        .spirv = .{
            .words = spv,
            .entry_point = "main",
            .push_const_size = @sizeOf(AtomicPush),
        },
    });
    defer dev.destroyPipeline(&pipe);

    var cmd = try dev.beginCmd();
    try cmd.dispatch(pipe, DispatchDims.linear(256), AtomicPush{ .counter_ptr = counter.devicePtr() });
    try dev.endCmd(&cmd);
    try dev.awaitTimeline(try dev.submit(&cmd));
    try testing.expectEqual(@as(u32, 256 * 64), counter.mappedSlice()[0]);
    std.debug.print("[SPIRV LIVE] atomic_add_u32 (256x64=16384 threads): got {d}\n", .{counter.mappedSlice()[0]});
}

test "spirv: verifier, capability gating, barrier preservation, irreducible CFG, and CPU ISel rejection" {
    const gpa = testing.allocator;

    // 1. CPU backends reject GPU kernels cleanly with error.Unsupported.
    {
        var f = try buildReduceSumIr(gpa);
        defer f.deinit(gpa);
        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        try testing.expectError(error.Unsupported, a64_isel.select(gpa, &f, &cfg, .{}));
    }

    // 2. Irreducible CFG rejected cleanly with error.Unsupported.
    {
        var f = Func.init("irreducible", gpu_target);
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const bb1 = try f.addBlock(gpa);
        const bb2 = try f.addBlock(gpa);
        const bb3 = try f.addBlock(gpa);
        const c = try f.appendInst(gpa, bb0, .gpu_builtin, .i32, .{ .gpu_builtin = .local_id_x });
        const z = try f.addIconst(gpa, bb0, .i32, 0);
        const p = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = c, .b = z } });
        _ = try f.addBrIf(gpa, bb0, p, bb1, &.{}, bb2, &.{});
        _ = try f.addBrIf(gpa, bb1, p, bb2, &.{}, bb3, &.{});
        _ = try f.addBrIf(gpa, bb2, p, bb1, &.{}, bb3, &.{});
        _ = try f.addRet(gpa, bb3, &.{});
        try verify_mod.verify(gpa, &f);
        try testing.expectError(error.Unsupported, emit_spv.emit(gpa, &f, .{
            .workgroup_size = .{ 64, 1, 1 },
            .push_const_size = 0,
        }));
    }

    // 3. Optional capabilities (Float64, Int8, Int16, GroupNonUniformBallot) emitted only when used.
    {
        var f = Func.init("caps_test", gpu_target);
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const d = try f.addFconst(gpa, bb0, .f64, @as(u64, @bitCast(@as(f64, 1.5))));
        const b8 = try f.addIconst(gpa, bb0, .i8, 7);
        const b16 = try f.addIconst(gpa, bb0, .i16, 9);
        _ = try f.appendInst(gpa, bb0, .zext, .i32, .{ .un = .{ .a = b8 } });
        _ = try f.appendInst(gpa, bb0, .zext, .i32, .{ .un = .{ .a = b16 } });
        _ = try f.appendInst(gpa, bb0, .gpu_subgroup, .f64, .{ .gpu_subgroup = .{ .op = .broadcast_first, .a = d } });
        _ = try f.addRet(gpa, bb0, &.{});
        try verify_mod.verify(gpa, &f);
        const spv = try emit_spv.emit(gpa, &f, .{
            .workgroup_size = .{ 64, 1, 1 },
            .push_const_size = 0,
        });
        defer gpa.free(spv);
        try testing.expect(spirvHasCapability(spv, 10)); // Float64
        try testing.expect(spirvHasCapability(spv, 39)); // Int8
        try testing.expect(spirvHasCapability(spv, 22)); // Int16
        try testing.expect(spirvHasCapability(spv, 61)); // GroupNonUniform
        try testing.expect(spirvHasCapability(spv, 64)); // GroupNonUniformBallot
    }

    // 4. GVN/LICM must not delete gpu_barrier/gpu_subgroup/gpu_atomic or forward shared loads across barriers.
    {
        var f = Func.init("barrier_guard", gpu_target);
        defer f.deinit(gpa);
        const slot = try f.addGpuSharedSlot(gpa, .{ .elem_ty = .i32, .len = 4, .alignment = 4 });
        const bb0 = try f.addBlock(gpa);
        const sp = try f.appendInst(gpa, bb0, .gpu_shared_ptr, .ptr, .{ .slot_off = .{ .slot = slot, .off = 0 } });
        const v1 = try f.addIconst(gpa, bb0, .i32, 42);
        const flags = sharedMemFlags(4);
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = sp, .val = v1, .off = 0, .flags = flags } });
        _ = try f.appendInst(gpa, bb0, .gpu_barrier, .void, .{ .gpu_barrier = .workgroup });
        const after_load = try f.appendInst(gpa, bb0, .load, .i32, .{ .load = .{ .ptr = sp, .off = 0, .flags = flags } });
        const sg_val = try f.appendInst(gpa, bb0, .gpu_subgroup, .i32, .{ .gpu_subgroup = .{ .op = .iadd, .a = after_load } });
        _ = try f.appendInst(gpa, bb0, .gpu_atomic, .i32, .{ .gpu_atomic = .{ .op = .add, .flags = flags, .ptr = sp, .val = sg_val } });
        _ = try f.addRet(gpa, bb0, &.{});
        try optimizeAndVerify(gpa, &f);

        var saw_barrier = false;
        var saw_subgroup = false;
        var saw_atomic = false;
        var saw_load = false;
        for (f.blockConst(bb0).insts.items) |iid| {
            switch (f.instConst(iid).op) {
                .gpu_barrier => saw_barrier = true,
                .gpu_subgroup => saw_subgroup = true,
                .gpu_atomic => saw_atomic = true,
                .load => saw_load = true,
                else => {},
            }
        }
        try testing.expect(saw_barrier and saw_subgroup and saw_atomic and saw_load);
    }

    // 5. Verifier catches invalid GPU instruction types and slot indices.
    {
        var f = Func.init("bad_builtin", gpu_target);
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        _ = try f.appendInst(gpa, bb0, .gpu_builtin, .f32, .{ .gpu_builtin = .global_id_x });
        _ = try f.addRet(gpa, bb0, &.{});
        try testing.expectError(error.TypeMismatch, verify_mod.verify(gpa, &f));
    }
    {
        var f = Func.init("bad_slot", gpu_target);
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        _ = try f.appendInst(gpa, bb0, .gpu_shared_ptr, .ptr, .{ .slot_off = .{ .slot = ir.SlotId.fromIndex(0), .off = 0 } });
        _ = try f.addRet(gpa, bb0, &.{});
        try testing.expectError(error.InvalidSlotRef, verify_mod.verify(gpa, &f));
    }
}

test "spirv: Round 1 regression suite (nested loops, caps, bounds, bool/shared/volatile/phi)" {
    const gpa = testing.allocator;

    // Finding 1 & 2: Inner loop directly latching outer header is rejected (non-dominated loop merge),
    // while a structured nested loop with an inner if/else rejoining at `bb_inner_latch` succeeds live on RADV.
    {
        var f = Func.init("nested_non_dom_exit", gpu_target);
        defer f.deinit(gpa);
        const bb_entry = try f.addBlock(gpa);
        const bb_outer = try f.addBlock(gpa);
        const bb_inner = try f.addBlock(gpa);
        const bb_inner_latch = try f.addBlock(gpa);
        const bb_exit = try f.addBlock(gpa);

        const c0 = try f.addIconst(gpa, bb_entry, .i32, 0);
        const c1 = try f.addIconst(gpa, bb_entry, .i32, 1);
        const c4 = try f.addIconst(gpa, bb_entry, .i32, 4);
        _ = try f.addJmp(gpa, bb_entry, bb_outer, &.{c0});

        const outer_i = try f.addBlockParam(gpa, bb_outer, .i32);
        const outer_ok = try f.appendInst(gpa, bb_outer, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = outer_i, .b = c4 } });
        _ = try f.addBrIf(gpa, bb_outer, outer_ok, bb_inner, &.{c0}, bb_exit, &.{});

        const inner_j = try f.addBlockParam(gpa, bb_inner, .i32);
        _ = try f.addJmp(gpa, bb_inner, bb_inner_latch, &.{});
        const next_j = try f.appendInst(gpa, bb_inner_latch, .add, .i32, .{ .bin = .{ .a = inner_j, .b = c1 } });
        const inner_more = try f.appendInst(gpa, bb_inner_latch, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = next_j, .b = c4 } });
        const next_i = try f.appendInst(gpa, bb_inner_latch, .add, .i32, .{ .bin = .{ .a = outer_i, .b = c1 } });
        _ = try f.addBrIf(gpa, bb_inner_latch, inner_more, bb_inner, &.{next_j}, bb_outer, &.{next_i});

        _ = try f.addRet(gpa, bb_exit, &.{});
        try verify_mod.verify(gpa, &f);
        try testing.expectError(error.Unsupported, emit_spv.emit(gpa, &f, .{
            .workgroup_size = .{ 64, 1, 1 },
            .push_const_size = 0,
        }));
    }
    {
        var f = Func.init("nested_structured_live", gpu_target);
        defer f.deinit(gpa);
        const bb_entry = try f.addBlock(gpa);
        const bb_outer = try f.addBlock(gpa);
        const bb_inner = try f.addBlock(gpa);
        const bb_then = try f.addBlock(gpa);
        const bb_else = try f.addBlock(gpa);
        const bb_inner_latch = try f.addBlock(gpa);
        const bb_outer_latch = try f.addBlock(gpa);
        const bb_exit = try f.addBlock(gpa);

        const c0 = try f.addIconst(gpa, bb_entry, .i32, 0);
        const c1 = try f.addIconst(gpa, bb_entry, .i32, 1);
        const c4 = try f.addIconst(gpa, bb_entry, .i32, 4);
        const out_base = try f.appendInst(gpa, bb_entry, .gpu_push_const, .ptr, .{ .gpu_push_const = 0 });
        _ = try f.addJmp(gpa, bb_entry, bb_outer, &.{ c0, c0 });

        const outer_i = try f.addBlockParam(gpa, bb_outer, .i32);
        const outer_acc = try f.addBlockParam(gpa, bb_outer, .i32);
        const outer_ok = try f.appendInst(gpa, bb_outer, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = outer_i, .b = c4 } });
        _ = try f.addBrIf(gpa, bb_outer, outer_ok, bb_inner, &.{ c0, outer_acc }, bb_exit, &.{outer_acc});

        // Inner loop header splits because it enters an inner if/else rejoining at `bb_inner_latch`.
        const inner_j = try f.addBlockParam(gpa, bb_inner, .i32);
        const inner_acc = try f.addBlockParam(gpa, bb_inner, .i32);
        const is_even = try f.appendInst(gpa, bb_inner, .bit_and, .i32, .{ .bin = .{ .a = inner_j, .b = c1 } });
        const eq0 = try f.appendInst(gpa, bb_inner, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = is_even, .b = c0 } });
        _ = try f.addBrIf(gpa, bb_inner, eq0, bb_then, &.{}, bb_else, &.{});

        const add_even = try f.appendInst(gpa, bb_then, .add, .i32, .{ .bin = .{ .a = inner_acc, .b = c1 } });
        _ = try f.addJmp(gpa, bb_then, bb_inner_latch, &.{add_even});

        const add_odd = try f.appendInst(gpa, bb_else, .add, .i32, .{ .bin = .{ .a = inner_acc, .b = c4 } });
        _ = try f.addJmp(gpa, bb_else, bb_inner_latch, &.{add_odd});

        const latch_acc = try f.addBlockParam(gpa, bb_inner_latch, .i32);
        const next_j = try f.appendInst(gpa, bb_inner_latch, .add, .i32, .{ .bin = .{ .a = inner_j, .b = c1 } });
        const inner_more = try f.appendInst(gpa, bb_inner_latch, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = next_j, .b = c4 } });
        _ = try f.addBrIf(gpa, bb_inner_latch, inner_more, bb_inner, &.{ next_j, latch_acc }, bb_outer_latch, &.{latch_acc});

        const o_acc = try f.addBlockParam(gpa, bb_outer_latch, .i32);
        const next_i = try f.appendInst(gpa, bb_outer_latch, .add, .i32, .{ .bin = .{ .a = outer_i, .b = c1 } });
        _ = try f.addJmp(gpa, bb_outer_latch, bb_outer, &.{ next_i, o_acc });

        const final_acc = try f.addBlockParam(gpa, bb_exit, .i32);
        _ = try f.appendInst(gpa, bb_exit, .store, .void, .{ .store = .{ .ptr = out_base, .val = final_acc, .off = 0, .flags = globalMemFlags(4) } });
        _ = try f.addRet(gpa, bb_exit, &.{});

        try verify_mod.verify(gpa, &f);
        const spv = try emit_spv.emit(gpa, &f, .{
            .workgroup_size = .{ 64, 1, 1 },
            .push_const_size = 8,
        });
        defer gpa.free(spv);
        const audit = try spirvAuditInvariants(gpa, spv);
        try testing.expectEqual(@as(usize, 2), audit.loop_count);
        try testing.expect(!audit.duplicate_phi_pred);

        // Live dispatch on AMD RADV: 4 outer iters * (2 even * +1 + 2 odd * +4) = 4 * 10 = 40!
        if (builtin.os.tag == .linux) {
            var dev = try Device.initVulkan(gpa, .{});
            defer dev.deinit();
            var out_buf = try dev.allocBuffer(u32, 1, .{});
            defer dev.freeBuffer(u32, &out_buf);
            out_buf.mappedSlice()[0] = 0;
            var pipe = try dev.createComputePipeline(.{
                .spirv = .{ .words = spv, .entry_point = "main", .push_const_size = 8 },
            });
            defer dev.destroyPipeline(&pipe);
            var cmd = try dev.beginCmd();
            try cmd.dispatch(pipe, DispatchDims.linear(1), out_buf.devicePtr());
            try dev.endCmd(&cmd);
            try dev.awaitTimeline(try dev.submit(&cmd));
            try testing.expectEqual(@as(u32, 40), out_buf.mappedSlice()[0]);
        }
    }

    // Finding 1 (updated for Spike 6 nesting): sequential if-else-if sharing a zero-param
    // merge block is now legalized via a forwarding trampoline into valid nested SPIR-V 1.6.
    {
        var f = Func.init("shared_merge_nested", gpu_target);
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const bb_t1 = try f.addBlock(gpa);
        const bb_elif = try f.addBlock(gpa);
        const bb_t2 = try f.addBlock(gpa);
        const bb_merge = try f.addBlock(gpa);
        const tid = try f.appendInst(gpa, bb0, .gpu_builtin, .i32, .{ .gpu_builtin = .local_id_x });
        const c0 = try f.addIconst(gpa, bb0, .i32, 0);
        const c1 = try f.addIconst(gpa, bb0, .i32, 1);
        const p0 = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = tid, .b = c0 } });
        _ = try f.addBrIf(gpa, bb0, p0, bb_t1, &.{}, bb_elif, &.{});
        _ = try f.addJmp(gpa, bb_t1, bb_merge, &.{});
        const p1 = try f.appendInst(gpa, bb_elif, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = tid, .b = c1 } });
        _ = try f.addBrIf(gpa, bb_elif, p1, bb_t2, &.{}, bb_merge, &.{});
        _ = try f.addJmp(gpa, bb_t2, bb_merge, &.{});
        _ = try f.addRet(gpa, bb_merge, &.{});
        try verify_mod.verify(gpa, &f);
        const spv = try emit_spv.emit(gpa, &f, .{
            .workgroup_size = .{ 64, 1, 1 },
            .push_const_size = 0,
        });
        defer gpa.free(spv);
        try testing.expectEqual(@as(u32, 0x07230203), spv[0]);
        try testing.expectEqual(@as(u32, 0x00010600), spv[1]);
        const audit = try spirvAuditInvariants(gpa, spv);
        try testing.expect(!audit.duplicate_phi_pred);
    }

    // Spike 6 R1 Finding 2: non-nestable short-circuit `if (a and b)` where inner branch
    // escapes `dom(bb1)` to `bb_x` must be rejected cleanly with zero orphan trampolines.
    {
        var f = Func.init("shared_merge_escape_reject", gpu_target);
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const bb1 = try f.addBlock(gpa);
        const bb_x = try f.addBlock(gpa);
        const bb_merge = try f.addBlock(gpa);
        const tid = try f.appendInst(gpa, bb0, .gpu_builtin, .i32, .{ .gpu_builtin = .local_id_x });
        const c0 = try f.addIconst(gpa, bb0, .i32, 0);
        const c1 = try f.addIconst(gpa, bb0, .i32, 1);
        const p0 = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = tid, .b = c0 } });
        _ = try f.addBrIf(gpa, bb0, p0, bb1, &.{}, bb_x, &.{});
        const p1 = try f.appendInst(gpa, bb1, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = tid, .b = c1 } });
        _ = try f.addBrIf(gpa, bb1, p1, bb_merge, &.{}, bb_x, &.{});
        _ = try f.addJmp(gpa, bb_x, bb_merge, &.{});
        _ = try f.addRet(gpa, bb_merge, &.{});
        try verify_mod.verify(gpa, &f);
        var why: ?[]const u8 = null;
        try testing.expectError(error.Unsupported, emit_spv.emit(gpa, &f, .{
            .workgroup_size = .{ 64, 1, 1 },
            .push_const_size = 0,
            .why_out = &why,
        }));
        try testing.expectEqualStrings("sel_not_dom", why.?);
    }

    // Spike 6 R1 Finding 1: `ptr_add(gpu_shared_ptr, 4)` passed into a block parameter
    // must be rejected via `phi_shared_ptr` rather than emitting an unallocated SPIR-V ID.
    {
        var f = Func.init("phi_derived_shared_reject", gpu_target);
        defer f.deinit(gpa);
        const slot = try f.addGpuSharedSlot(gpa, .{ .elem_ty = .f32, .len = 16, .alignment = 4 });
        const bb0 = try f.addBlock(gpa);
        const bb_t = try f.addBlock(gpa);
        const bb_e = try f.addBlock(gpa);
        const bb_m = try f.addBlock(gpa);
        _ = try f.addBlockParam(gpa, bb_m, .ptr);
        const tid = try f.appendInst(gpa, bb0, .gpu_builtin, .i32, .{ .gpu_builtin = .local_id_x });
        const c0 = try f.addIconst(gpa, bb0, .i32, 0);
        const cond = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = tid, .b = c0 } });
        _ = try f.addBrIf(gpa, bb0, cond, bb_t, &.{}, bb_e, &.{});

        const base_t = try f.appendInst(gpa, bb_t, .gpu_shared_ptr, .ptr, .{ .slot_off = .{ .slot = slot, .off = 0 } });
        const off4 = try f.addIconst(gpa, bb_t, .i64, 4);
        const der_t = try f.appendInst(gpa, bb_t, .ptr_add, .ptr, .{ .bin = .{ .a = base_t, .b = off4 } });
        _ = try f.addJmp(gpa, bb_t, bb_m, &.{der_t});

        const base_e = try f.appendInst(gpa, bb_e, .gpu_shared_ptr, .ptr, .{ .slot_off = .{ .slot = slot, .off = 0 } });
        const off8 = try f.addIconst(gpa, bb_e, .i64, 8);
        const der_e = try f.appendInst(gpa, bb_e, .ptr_add, .ptr, .{ .bin = .{ .a = base_e, .b = off8 } });
        _ = try f.addJmp(gpa, bb_e, bb_m, &.{der_e});
        _ = try f.addRet(gpa, bb_m, &.{});
        try verify_mod.verify(gpa, &f);
        var why: ?[]const u8 = null;
        try testing.expectError(error.Unsupported, emit_spv.emit(gpa, &f, .{
            .workgroup_size = .{ 64, 1, 1 },
            .push_const_size = 0,
            .why_out = &why,
        }));
        try testing.expectEqualStrings("phi_shared_ptr", why.?);
    }

    // Finding 3: `br_if` with `then_bb == else_bb`: same args deduplicated; differing args rejected.
    {
        var f = Func.init("same_tgt_dedup", gpu_target);
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const bb1 = try f.addBlock(gpa);
        const c0 = try f.addIconst(gpa, bb0, .i32, 0);
        const c1 = try f.addIconst(gpa, bb0, .i32, 1);
        const p = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = c0, .b = c1 } });
        _ = try f.addBrIf(gpa, bb0, p, bb1, &.{c1}, bb1, &.{c1});
        _ = try f.addBlockParam(gpa, bb1, .i32);
        _ = try f.addRet(gpa, bb1, &.{});
        try verify_mod.verify(gpa, &f);
        const spv = try emit_spv.emit(gpa, &f, .{ .workgroup_size = .{ 64, 1, 1 }, .push_const_size = 0 });
        defer gpa.free(spv);
        const audit = try spirvAuditInvariants(gpa, spv);
        try testing.expect(!audit.duplicate_phi_pred);
    }
    {
        var f = Func.init("same_tgt_diff_args", gpu_target);
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const bb1 = try f.addBlock(gpa);
        const c0 = try f.addIconst(gpa, bb0, .i32, 0);
        const c1 = try f.addIconst(gpa, bb0, .i32, 1);
        const p = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = c0, .b = c1 } });
        _ = try f.addBrIf(gpa, bb0, p, bb1, &.{c0}, bb1, &.{c1});
        _ = try f.addBlockParam(gpa, bb1, .i32);
        _ = try f.addRet(gpa, bb1, &.{});
        try verify_mod.verify(gpa, &f);
        // Spike 6: same-target `br_if` with differing non-pointer args now lowers via `OpSelect` + `OpBranch`.
        const spv = try emit_spv.emit(gpa, &f, .{ .workgroup_size = .{ 64, 1, 1 }, .push_const_size = 0 });
        defer gpa.free(spv);
        try testing.expectEqual(@as(u32, 0x07230203), spv[0]);
        try testing.expectEqual(@as(u32, 0x00010600), spv[1]);
        const audit = try spirvAuditInvariants(gpa, spv);
        try testing.expect(!audit.duplicate_phi_pred);
    }

    // Finding 4: `subgroup_lane_id` and `subgroup_size` alone must emit `GroupNonUniform` (61).
    for ([_]ir.GpuBuiltin{ .subgroup_lane_id, .subgroup_size }) |bi| {
        var f = Func.init("sg_builtin_cap", gpu_target);
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        _ = try f.appendInst(gpa, bb0, .gpu_builtin, .i32, .{ .gpu_builtin = bi });
        _ = try f.addRet(gpa, bb0, &.{});
        try verify_mod.verify(gpa, &f);
        const spv = try emit_spv.emit(gpa, &f, .{ .workgroup_size = .{ 64, 1, 1 }, .push_const_size = 0 });
        defer gpa.free(spv);
        try testing.expect(spirvHasCapability(spv, 61));
    }

    // Finding 5: `i64` `gpu_atomic` must emit `Int64Atomics` (12).
    {
        var f = Func.init("atomic_i64_cap", gpu_target);
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const ptr = try f.appendInst(gpa, bb0, .gpu_push_const, .ptr, .{ .gpu_push_const = 0 });
        const one = try f.addIconst(gpa, bb0, .i64, 1);
        var flags = globalMemFlags(8);
        flags.is_atomic = true;
        _ = try f.appendInst(gpa, bb0, .gpu_atomic, .i64, .{ .gpu_atomic = .{ .op = .add, .flags = flags, .ptr = ptr, .val = one } });
        _ = try f.addRet(gpa, bb0, &.{});
        try verify_mod.verify(gpa, &f);
        const spv = try emit_spv.emit(gpa, &f, .{ .workgroup_size = .{ 64, 1, 1 }, .push_const_size = 8 });
        defer gpa.free(spv);
        try testing.expect(spirvHasCapability(spv, 12));
    }

    // Finding 6: `gpu_push_const` offset `0xFFFF_FFFC` must fail cleanly without overflow.
    {
        var f = Func.init("pc_overflow", gpu_target);
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        _ = try f.appendInst(gpa, bb0, .gpu_push_const, .ptr, .{ .gpu_push_const = 0xFFFF_FFFC });
        _ = try f.addRet(gpa, bb0, &.{});
        try verify_mod.verify(gpa, &f);
        try testing.expectError(error.InvalidPushConstantOffset, emit_spv.emit(gpa, &f, .{
            .workgroup_size = .{ 64, 1, 1 },
            .push_const_size = 16,
        }));
    }

    // Finding 7: Storing a `.shared` pointer value must fail with `error.Unsupported`.
    {
        var f = Func.init("store_shared_ptr", gpu_target);
        defer f.deinit(gpa);
        const slot = try f.addGpuSharedSlot(gpa, .{ .elem_ty = .ptr, .len = 4, .alignment = 8 });
        const bb0 = try f.addBlock(gpa);
        const sp = try f.appendInst(gpa, bb0, .gpu_shared_ptr, .ptr, .{ .slot_off = .{ .slot = slot, .off = 0 } });
        const dst = try f.appendInst(gpa, bb0, .gpu_push_const, .ptr, .{ .gpu_push_const = 0 });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = dst, .val = sp, .off = 0, .flags = globalMemFlags(8) } });
        _ = try f.addRet(gpa, bb0, &.{});
        try verify_mod.verify(gpa, &f);
        try testing.expectError(error.Unsupported, emit_spv.emit(gpa, &f, .{ .workgroup_size = .{ 64, 1, 1 }, .push_const_size = 8 }));
    }

    // Finding 8 & 9: `.shared` `.i1` load/store uses bool conversions (no OpBitcast), emits Volatile when set,
    // and rejects misaligned offsets and plain `is_atomic` load/store.
    {
        var f = Func.init("shared_i1_volatile", gpu_target);
        defer f.deinit(gpa);
        const slot = try f.addGpuSharedSlot(gpa, .{ .elem_ty = .i8, .len = 8, .alignment = 1 });
        const bb0 = try f.addBlock(gpa);
        const sp = try f.appendInst(gpa, bb0, .gpu_shared_ptr, .ptr, .{ .slot_off = .{ .slot = slot, .off = 1 } });
        const c_true = try f.addIconst(gpa, bb0, .i1, 1);
        var flags = sharedMemFlags(1);
        flags.is_volatile = true;
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = sp, .val = c_true, .off = 0, .flags = flags } });
        _ = try f.appendInst(gpa, bb0, .load, .i1, .{ .load = .{ .ptr = sp, .off = 0, .flags = flags } });
        _ = try f.addRet(gpa, bb0, &.{});
        try verify_mod.verify(gpa, &f);
        const spv = try emit_spv.emit(gpa, &f, .{ .workgroup_size = .{ 64, 1, 1 }, .push_const_size = 0 });
        defer gpa.free(spv);
        const audit = try spirvAuditInvariants(gpa, spv);
        try testing.expect(!audit.bool_bitcast_bad);
        try testing.expect(audit.saw_volatile_access);
    }
    {
        var f = Func.init("shared_misaligned_slot_off", gpu_target);
        defer f.deinit(gpa);
        const slot = try f.addGpuSharedSlot(gpa, .{ .elem_ty = .i32, .len = 4, .alignment = 4 });
        const bb0 = try f.addBlock(gpa);
        _ = try f.appendInst(gpa, bb0, .gpu_shared_ptr, .ptr, .{ .slot_off = .{ .slot = slot, .off = 2 } });
        _ = try f.addRet(gpa, bb0, &.{});
        try verify_mod.verify(gpa, &f);
        try testing.expectError(error.Unsupported, emit_spv.emit(gpa, &f, .{ .workgroup_size = .{ 64, 1, 1 }, .push_const_size = 0 }));
    }
    {
        var f = Func.init("shared_misaligned_ld_off", gpu_target);
        defer f.deinit(gpa);
        const slot = try f.addGpuSharedSlot(gpa, .{ .elem_ty = .i32, .len = 4, .alignment = 4 });
        const bb0 = try f.addBlock(gpa);
        const sp = try f.appendInst(gpa, bb0, .gpu_shared_ptr, .ptr, .{ .slot_off = .{ .slot = slot, .off = 0 } });
        _ = try f.appendInst(gpa, bb0, .load, .i32, .{ .load = .{ .ptr = sp, .off = 3, .flags = sharedMemFlags(4) } });
        _ = try f.addRet(gpa, bb0, &.{});
        try verify_mod.verify(gpa, &f);
        try testing.expectError(error.Unsupported, emit_spv.emit(gpa, &f, .{ .workgroup_size = .{ 64, 1, 1 }, .push_const_size = 0 }));
    }
    {
        var f = Func.init("atomic_load_reject", gpu_target);
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const ptr = try f.appendInst(gpa, bb0, .gpu_push_const, .ptr, .{ .gpu_push_const = 0 });
        var flags = globalMemFlags(4);
        flags.is_atomic = true;
        _ = try f.appendInst(gpa, bb0, .load, .i32, .{ .load = .{ .ptr = ptr, .off = 0, .flags = flags } });
        _ = try f.addRet(gpa, bb0, &.{});
        try verify_mod.verify(gpa, &f);
        try testing.expectError(error.Unsupported, emit_spv.emit(gpa, &f, .{ .workgroup_size = .{ 64, 1, 1 }, .push_const_size = 8 }));
    }
    {
        var f = Func.init("atomic_store_reject", gpu_target);
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const ptr = try f.appendInst(gpa, bb0, .gpu_push_const, .ptr, .{ .gpu_push_const = 0 });
        const v = try f.addIconst(gpa, bb0, .i32, 7);
        var flags = globalMemFlags(4);
        flags.is_atomic = true;
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = ptr, .val = v, .off = 0, .flags = flags } });
        _ = try f.addRet(gpa, bb0, &.{});
        try verify_mod.verify(gpa, &f);
        try testing.expectError(error.Unsupported, emit_spv.emit(gpa, &f, .{ .workgroup_size = .{ 64, 1, 1 }, .push_const_size = 8 }));
    }

    // Finding 10: `i1` `ptr_to_int`, `int_to_ptr`, and signed `icmp(.slt)` emit no `OpUConvert` on `OpTypeBool`.
    {
        var f = Func.init("i1_ptr_and_signed_icmp", gpu_target);
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const p = try f.appendInst(gpa, bb0, .gpu_push_const, .ptr, .{ .gpu_push_const = 0 });
        const b = try f.appendInst(gpa, bb0, .ptr_to_int, .i1, .{ .un = .{ .a = p } });
        const p2 = try f.appendInst(gpa, bb0, .int_to_ptr, .ptr, .{ .un = .{ .a = b } });
        const c_false = try f.addIconst(gpa, bb0, .i1, 0);
        const slt = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .slt, .a = b, .b = c_false } });
        const slt_i32 = try f.appendInst(gpa, bb0, .zext, .i32, .{ .un = .{ .a = slt } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = p2, .val = slt_i32, .off = 0, .flags = globalMemFlags(4) } });
        _ = try f.addRet(gpa, bb0, &.{});
        try verify_mod.verify(gpa, &f);
        const spv = try emit_spv.emit(gpa, &f, .{ .workgroup_size = .{ 64, 1, 1 }, .push_const_size = 8 });
        defer gpa.free(spv);
        const audit = try spirvAuditInvariants(gpa, spv);
        try testing.expect(!audit.bool_uconvert_bad);
        try testing.expect(!audit.bool_bitcast_bad);

        // Live verify `true < false` in signed i1 (1 -> -1, 0 -> 0 -> slt = 1!)
        if (builtin.os.tag == .linux) {
            var dev = try Device.initVulkan(gpa, .{});
            defer dev.deinit();
            const c_true = try f.addIconst(gpa, bb0, .i1, 1);
            _ = c_true;
            // Quick pure-i1 signed icmp live test using push_const address.
            var f2 = Func.init("i1_slt_live", gpu_target);
            defer f2.deinit(gpa);
            const eb = try f2.addBlock(gpa);
            const out_p = try f2.appendInst(gpa, eb, .gpu_push_const, .ptr, .{ .gpu_push_const = 0 });
            const t_v = try f2.addIconst(gpa, eb, .i1, 1);
            const f_v = try f2.addIconst(gpa, eb, .i1, 0);
            const cmp_s = try f2.appendInst(gpa, eb, .icmp, .i1, .{ .icmp = .{ .cond = .slt, .a = t_v, .b = f_v } });
            const res_i32 = try f2.appendInst(gpa, eb, .zext, .i32, .{ .un = .{ .a = cmp_s } });
            _ = try f2.appendInst(gpa, eb, .store, .void, .{ .store = .{ .ptr = out_p, .val = res_i32, .off = 0, .flags = globalMemFlags(4) } });
            _ = try f2.addRet(gpa, eb, &.{});
            const spv2 = try emit_spv.emit(gpa, &f2, .{ .workgroup_size = .{ 64, 1, 1 }, .push_const_size = 8 });
            defer gpa.free(spv2);
            var out_buf = try dev.allocBuffer(u32, 1, .{});
            defer dev.freeBuffer(u32, &out_buf);
            out_buf.mappedSlice()[0] = 99;
            var pipe = try dev.createComputePipeline(.{
                .spirv = .{ .words = spv2, .entry_point = "main", .push_const_size = 8 },
            });
            defer dev.destroyPipeline(&pipe);
            var cmd = try dev.beginCmd();
            try cmd.dispatch(pipe, DispatchDims.linear(1), out_buf.devicePtr());
            try dev.endCmd(&cmd);
            try dev.awaitTimeline(try dev.submit(&cmd));
            try testing.expectEqual(@as(u32, 1), out_buf.mappedSlice()[0]);
        }
    }

    // Round 1 finding #5: `.fexp` on `.f64` must be rejected (GLSL.std.450 Exp only supports 16/32-bit float).
    {
        var f = Func.init("fexp_f64_reject", gpu_target);
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const x = try f.addFconst(gpa, bb0, .f64, @as(u64, @bitCast(@as(f64, 1.0))));
        _ = try f.appendInst(gpa, bb0, .fexp, .f64, .{ .un = .{ .a = x } });
        _ = try f.addRet(gpa, bb0, &.{});
        try verify_mod.verify(gpa, &f);
        try testing.expectError(error.Unsupported, emit_spv.emit(gpa, &f, .{
            .workgroup_size = .{ 64, 1, 1 },
            .push_const_size = 0,
        }));
    }

    // Spike 5 Round 1 finding #3: `.i1` push-constant loads must mask to low byte (`raw & 0xFF != 0`).
    {
        const BoolPush = extern struct {
            out_ptr: DevicePtr(u32),
            flag: u8,
            pad0: u8,
            pad1: u8,
            pad2: u8,
            pad_tail: u32 = 0,
        };
        comptime std.debug.assert(@sizeOf(BoolPush) == 16);

        var f = Func.init("push_const_i1_mask", gpu_target);
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const out_p = try f.appendInst(gpa, bb0, .gpu_push_const, .ptr, .{ .gpu_push_const = 0 });
        const flag_b = try f.appendInst(gpa, bb0, .gpu_push_const, .i1, .{ .gpu_push_const = 8 });
        const flag_u32 = try f.appendInst(gpa, bb0, .zext, .i32, .{ .un = .{ .a = flag_b } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = out_p, .val = flag_u32, .off = 0, .flags = globalMemFlags(4) } });
        _ = try f.addRet(gpa, bb0, &.{});
        try verify_mod.verify(gpa, &f);

        const spv = try emit_spv.emit(gpa, &f, .{
            .workgroup_size = .{ 64, 1, 1 },
            .push_const_size = @sizeOf(BoolPush),
        });
        defer gpa.free(spv);
        try testing.expect(spirvHasOpcode(spv, 199)); // OpBitwiseAnd

        if (builtin.os.tag == .linux) {
            var dev = try Device.initVulkan(gpa, .{});
            defer dev.deinit();
            var out_buf = try dev.allocBuffer(u32, 1, .{});
            defer dev.freeBuffer(u32, &out_buf);
            var pipe = try dev.createComputePipeline(.{
                .spirv = .{ .words = spv, .entry_point = "main", .push_const_size = @sizeOf(BoolPush) },
            });
            defer dev.destroyPipeline(&pipe);

            // Adjacent non-zero padding bytes must NOT bleed into a false `.i1` load.
            out_buf.mappedSlice()[0] = 99;
            var cmd0 = try dev.beginCmd();
            try cmd0.dispatch(pipe, DispatchDims.linear(1), BoolPush{
                .out_ptr = out_buf.devicePtr(),
                .flag = 0x00,
                .pad0 = 0xAA,
                .pad1 = 0xBB,
                .pad2 = 0xCC,
            });
            try dev.endCmd(&cmd0);
            try dev.awaitTimeline(try dev.submit(&cmd0));
            try testing.expectEqual(@as(u32, 0), out_buf.mappedSlice()[0]);

            var cmd1 = try dev.beginCmd();
            try cmd1.dispatch(pipe, DispatchDims.linear(1), BoolPush{
                .out_ptr = out_buf.devicePtr(),
                .flag = 0x01,
                .pad0 = 0x00,
                .pad1 = 0x00,
                .pad2 = 0x00,
            });
            try dev.endCmd(&cmd1);
            try dev.awaitTimeline(try dev.submit(&cmd1));
            try testing.expectEqual(@as(u32, 1), out_buf.mappedSlice()[0]);
        }
    }
}

test "emit_spv: zest-h00.2 live structured CFG normalization (multi-exit loop + trap/param merges)" {
    const gpa = testing.allocator;

    // 1. Divergent 2-exit loop with block params + escaped loop-body SSA value.
    const spv_loop = blk: {
        var f = Func.init("spv_multi_exit_2way", gpu_target);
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

        const p_i = try f.addBlockParam(gpa, bb_hdr, .i32);
        const keep_going = try f.appendInst(gpa, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = p_i, .b = c5 } });
        const a_arg = try f.appendInst(gpa, bb_hdr, .add, .i32, .{ .bin = .{ .a = tid, .b = c10 } });
        _ = try f.addBrIf(gpa, bb_hdr, keep_going, bb_body, &.{}, bb_exit_a, &.{a_arg});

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
        break :blk try emit_spv.emit(gpa, &f, .{ .workgroup_size = .{ 64, 1, 1 }, .push_const_size = 8 });
    };
    defer gpa.free(spv_loop);

    // 2. Checked-mode `trap` + early `ret` + chained parameterized merge (`sel_ipdom_exit` + `sel_not_dom`).
    const TrapPush = extern struct { out_ptr: DevicePtr(u32), flag: u32, pad: u32 = 0 };
    const spv_trap = blk: {
        var f = Func.init("spv_trap_and_param_merge", gpu_target);
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const bb_t1 = try f.addBlock(gpa);
        const bb_g2 = try f.addBlock(gpa);
        const bb_r2 = try f.addBlock(gpa);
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

        _ = try f.addBrIf(gpa, bb_g2, bad, bb_r2, &.{}, bb_c1, &.{});
        _ = try f.addRet(gpa, bb_r2, &.{});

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
        break :blk try emit_spv.emit(gpa, &f, .{ .workgroup_size = .{ 64, 1, 1 }, .push_const_size = @sizeOf(TrapPush) });
    };
    defer gpa.free(spv_trap);

    if (builtin.os.tag == .linux) {
        var dev = try Device.initVulkan(gpa, .{});
        defer dev.deinit();
        var out_buf = try dev.allocBuffer(u32, 64, .{});
        defer dev.freeBuffer(u32, &out_buf);

        {
            var pipe = try dev.createComputePipeline(.{
                .spirv = .{ .words = spv_loop, .entry_point = "main", .push_const_size = 8 },
            });
            defer dev.destroyPipeline(&pipe);
            @memset(out_buf.mappedSlice(), 0);
            var cmd = try dev.beginCmd();
            try cmd.dispatch(pipe, DispatchDims.linear(1), out_buf.devicePtr());
            try dev.endCmd(&cmd);
            try dev.awaitTimeline(try dev.submit(&cmd));
            for (0..64) |i| {
                const t: u32 = @intCast(i);
                const m = t & 7;
                const exp: u32 = if (m < 5) (m * 100 + (t * 3 + m) + 2) else (t + 10 + 1);
                try testing.expectEqual(exp, out_buf.mappedSlice()[i]);
            }
        }
        {
            var pipe = try dev.createComputePipeline(.{
                .spirv = .{ .words = spv_trap, .entry_point = "main", .push_const_size = @sizeOf(TrapPush) },
            });
            defer dev.destroyPipeline(&pipe);
            @memset(out_buf.mappedSlice(), 0);
            var cmd = try dev.beginCmd();
            try cmd.dispatch(pipe, DispatchDims.linear(1), TrapPush{ .out_ptr = out_buf.devicePtr(), .flag = 0 });
            try dev.endCmd(&cmd);
            try dev.awaitTimeline(try dev.submit(&cmd));
            for (0..64) |i| {
                const t: u32 = @intCast(i);
                const base: u32 = if (t < 16) 10 else if (t < 32) 20 else if (t < 48) 30 else 40;
                try testing.expectEqual(base + t, out_buf.mappedSlice()[i]);
            }
        }
        std.debug.print("[SPIRV LIVE] zest-h00.2 (multi-exit div loop + trap/param merges): OK\n", .{});
    }
}

test "spirv: workgroupAtomicAdd lowers to thread-0 diamond with valid OpPhi edges" {
    const gpa = testing.allocator;

    // 1. Negative guards: reject non-.add, .i64, and .shared is_wg_uniform atomics.
    {
        var f = Func.init("atomic_wg_uniform_reject_op", gpu_target);
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const ptr = try f.appendInst(gpa, bb0, .gpu_push_const, .ptr, .{ .gpu_push_const = 0 });
        const one = try f.addIconst(gpa, bb0, .i32, 1);
        var flags = globalMemFlags(4);
        flags.is_atomic = true;
        flags.is_wg_uniform = true;
        _ = try f.appendInst(gpa, bb0, .gpu_atomic, .i32, .{ .gpu_atomic = .{ .op = .min, .flags = flags, .ptr = ptr, .val = one } });
        _ = try f.addRet(gpa, bb0, &.{});
        try verify_mod.verify(gpa, &f);
        try testing.expectError(error.Unsupported, emit_spv.emit(gpa, &f, .{ .workgroup_size = .{ 64, 1, 1 }, .push_const_size = 8 }));
    }
    {
        var f = Func.init("atomic_wg_uniform_reject_i64", gpu_target);
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const ptr = try f.appendInst(gpa, bb0, .gpu_push_const, .ptr, .{ .gpu_push_const = 0 });
        const one = try f.addIconst(gpa, bb0, .i64, 1);
        var flags = globalMemFlags(8);
        flags.is_atomic = true;
        flags.is_wg_uniform = true;
        _ = try f.appendInst(gpa, bb0, .gpu_atomic, .i64, .{ .gpu_atomic = .{ .op = .add, .flags = flags, .ptr = ptr, .val = one } });
        _ = try f.addRet(gpa, bb0, &.{});
        try verify_mod.verify(gpa, &f);
        try testing.expectError(error.Unsupported, emit_spv.emit(gpa, &f, .{ .workgroup_size = .{ 64, 1, 1 }, .push_const_size = 8 }));
    }
    {
        var f = Func.init("atomic_wg_uniform_reject_shared", gpu_target);
        defer f.deinit(gpa);
        const slot = try f.addGpuSharedSlot(gpa, .{ .elem_ty = .i32, .len = 4, .alignment = 4 });
        const bb0 = try f.addBlock(gpa);
        const sp = try f.appendInst(gpa, bb0, .gpu_shared_ptr, .ptr, .{ .slot_off = .{ .slot = slot, .off = 0 } });
        const one = try f.addIconst(gpa, bb0, .i32, 1);
        const flags: MemFlags = .{ .align_log2 = 2, .addr_space = .shared, .is_atomic = true, .is_wg_uniform = true };
        _ = try f.appendInst(gpa, bb0, .gpu_atomic, .i32, .{ .gpu_atomic = .{ .op = .add, .flags = flags, .ptr = sp, .val = one } });
        _ = try f.addRet(gpa, bb0, &.{});
        try verify_mod.verify(gpa, &f);
        try testing.expectError(error.Unsupported, emit_spv.emit(gpa, &f, .{ .workgroup_size = .{ 64, 1, 1 }, .push_const_size = 0 }));
    }

    // 2. Positive test: single-block self-loop calling workgroupAtomicAdd AND branching to exit block with OpPhi!
    var f = Func.init("wg_atomic_loop_spv", gpu_target);
    defer f.deinit(gpa);
    const bb_entry = try f.addBlock(gpa);
    const bb_hdr = try f.addBlock(gpa);
    const bb_exit = try f.addBlock(gpa);
    const ctr_ptr = try f.appendInst(gpa, bb_entry, .gpu_push_const, .ptr, .{ .gpu_push_const = 0 });
    const out_ptr = try f.appendInst(gpa, bb_entry, .gpu_push_const, .ptr, .{ .gpu_push_const = 8 });
    const c0 = try f.addIconst(gpa, bb_entry, .i32, 0);
    const c1 = try f.addIconst(gpa, bb_entry, .i32, 1);
    const c4 = try f.addIconst(gpa, bb_entry, .i32, 4);
    _ = try f.addJmp(gpa, bb_entry, bb_hdr, &.{c0});

    const iter = try f.addBlockParam(gpa, bb_hdr, .i32);
    var flags = globalMemFlags(4);
    flags.is_atomic = true;
    flags.is_wg_uniform = true;
    const ticket = try f.appendInst(gpa, bb_hdr, .gpu_atomic, .i32, .{ .gpu_atomic = .{ .op = .add, .flags = flags, .ptr = ctr_ptr, .val = c1 } });
    const next_iter = try f.appendInst(gpa, bb_hdr, .add, .i32, .{ .bin = .{ .a = iter, .b = c1 } });
    const cond = try f.appendInst(gpa, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = next_iter, .b = c4 } });
    _ = try f.addBrIf(gpa, bb_hdr, cond, bb_hdr, &.{next_iter}, bb_exit, &.{ticket});

    const final_ticket = try f.addBlockParam(gpa, bb_exit, .i32);
    _ = try f.appendInst(gpa, bb_exit, .store, .void, .{ .store = .{ .ptr = out_ptr, .val = final_ticket, .off = 0, .flags = globalMemFlags(4) } });
    _ = try f.addRet(gpa, bb_exit, &.{});
    try verify_mod.verify(gpa, &f);

    const words = try emit_spv.emit(gpa, &f, .{ .workgroup_size = .{ 64, 1, 1 }, .push_const_size = 16 });
    defer gpa.free(words);

    try testing.expectEqual(@as(u32, 0x07230203), words[0]);
    const bound = words[3];
    // Walk instructions to verify opcodes, entry point interface vars, and OpPhi predecessor labels.
    var sel_merge_count: u32 = 0;
    var barrier_count: u32 = 0;
    var atomic_add_count: u32 = 0;
    var local_inv_idx_var: u32 = 0;
    var wg_var_ids: std.ArrayListUnmanaged(u32) = .empty;
    defer wg_var_ids.deinit(gpa);
    var entry_iface_ids: std.ArrayListUnmanaged(u32) = .empty;
    defer entry_iface_ids.deinit(gpa);
    var phi_preds: std.ArrayListUnmanaged(struct { phi_blk: u32, pred: u32 }) = .empty;
    defer phi_preds.deinit(gpa);
    var edge_preds: std.AutoHashMapUnmanaged(u64, void) = .empty;
    defer edge_preds.deinit(gpa);

    var cur_lbl: u32 = 0;
    var wi: usize = 5;
    while (wi < words.len) {
        const wc = words[wi] >> 16;
        const op = words[wi] & 0xffff;
        try testing.expect(wc >= 1 and wi + wc <= words.len);
        const ops = words[wi + 1 .. wi + wc];
        switch (op) {
            15 => { // OpEntryPoint: model, fn_id, name..., iface_ids...
                var name_end: usize = 2;
                while (name_end < ops.len) : (name_end += 1) {
                    const w = ops[name_end];
                    if ((w & 0xff) == 0 or ((w >> 8) & 0xff) == 0 or ((w >> 16) & 0xff) == 0 or ((w >> 24) & 0xff) == 0) {
                        name_end += 1;
                        break;
                    }
                }
                for (ops[name_end..]) |iface| try entry_iface_ids.append(gpa, iface);
            },
            59 => { // OpVariable: res_ty, res_id, storage_class
                if (ops[2] == 4) try wg_var_ids.append(gpa, ops[1]); // Workgroup
            },
            71 => { // OpDecorate: target, decoration, ...
                if (ops.len == 3 and ops[1] == 11 and ops[2] == 29) local_inv_idx_var = ops[0]; // BuiltIn LocalInvocationIndex
            },
            224 => barrier_count += 1, // OpControlBarrier
            234 => atomic_add_count += 1, // OpAtomicIAdd
            245 => { // OpPhi: ty, id, val0, pred0, ...
                var pi: usize = 2;
                while (pi + 1 < ops.len) : (pi += 2) {
                    try phi_preds.append(gpa, .{ .phi_blk = cur_lbl, .pred = ops[pi + 1] });
                }
            },
            247 => sel_merge_count += 1, // OpSelectionMerge
            248 => cur_lbl = ops[0], // OpLabel
            249 => { // OpBranch
                const key: u64 = (@as(u64, cur_lbl) << 32) | ops[0];
                try edge_preds.put(gpa, key, {});
            },
            250 => { // OpBranchConditional
                const k1: u64 = (@as(u64, cur_lbl) << 32) | ops[1];
                const k2: u64 = (@as(u64, cur_lbl) << 32) | ops[2];
                try edge_preds.put(gpa, k1, {});
                try edge_preds.put(gpa, k2, {});
            },
            else => {},
        }
        wi += wc;
    }
    try testing.expectEqual(@as(u32, 3), barrier_count);
    try testing.expectEqual(@as(u32, 1), atomic_add_count);
    try testing.expect(sel_merge_count >= 1);
    try testing.expect(local_inv_idx_var != 0 and local_inv_idx_var < bound);
    try testing.expect(wg_var_ids.items.len >= 1);
    try testing.expect(std.mem.indexOfScalar(u32, entry_iface_ids.items, local_inv_idx_var) != null);
    for (wg_var_ids.items) |wv| {
        try testing.expect(std.mem.indexOfScalar(u32, entry_iface_ids.items, wv) != null);
    }
    // CRITICAL SPIR-V CFG invariant: every OpPhi incoming `(pred -> phi_blk)` MUST be a real branch edge!
    try testing.expect(phi_preds.items.len >= 3); // entry->hdr, cont->hdr, wga_merge->exit
    for (phi_preds.items) |pp| {
        const key: u64 = (@as(u64, pp.pred) << 32) | pp.phi_blk;
        try testing.expect(edge_preds.contains(key));
    }
}

test "spirv: gpu_pk_fma_f16 lowers via GLSL.std.450 UnpackHalf2x16/Fma/PackHalf2x16" {
    const gpa = testing.allocator;
    var f = Func.init("pk_fma_spv", gpu_target);
    defer f.deinit(gpa);
    const bb0 = try f.addBlock(gpa);
    const out_ptr = try f.appendInst(gpa, bb0, .gpu_push_const, .ptr, .{ .gpu_push_const = 0 });
    const a = try f.appendInst(gpa, bb0, .gpu_push_const, .i32, .{ .gpu_push_const = 8 });
    const b = try f.appendInst(gpa, bb0, .gpu_push_const, .i32, .{ .gpu_push_const = 12 });
    const c = try f.appendInst(gpa, bb0, .gpu_push_const, .i32, .{ .gpu_push_const = 16 });
    const res = try f.appendInst(gpa, bb0, .gpu_pk_fma_f16, .i32, .{ .fma = .{ .a = a, .b = b, .c = c } });
    _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = out_ptr, .val = res, .off = 0, .flags = globalMemFlags(4) } });
    _ = try f.addRet(gpa, bb0, &.{});
    try verify_mod.verify(gpa, &f);

    const words = try emit_spv.emit(gpa, &f, .{ .workgroup_size = .{ 32, 1, 1 }, .push_const_size = 20 });
    defer gpa.free(words);

    var saw_glsl_import = false;
    var unpack_cnt: u32 = 0;
    var fma_cnt: u32 = 0;
    var pack_cnt: u32 = 0;
    var wi: usize = 5;
    while (wi < words.len) {
        const wc = words[wi] >> 16;
        const op = words[wi] & 0xffff;
        try testing.expect(wc >= 1 and wi + wc <= words.len);
        const ops = words[wi + 1 .. wi + wc];
        if (op == 11) saw_glsl_import = true; // OpExtInstImport
        if (op == 12 and ops.len >= 4) { // OpExtInst
            if (ops[3] == 62) unpack_cnt += 1; // UnpackHalf2x16
            if (ops[3] == 50) fma_cnt += 1; // Fma
            if (ops[3] == 58) pack_cnt += 1; // PackHalf2x16
        }
        wi += wc;
    }
    try testing.expect(saw_glsl_import);
    try testing.expectEqual(@as(u32, 3), unpack_cnt);
    try testing.expectEqual(@as(u32, 1), fma_cnt);
    try testing.expectEqual(@as(u32, 1), pack_cnt);

    // Negative: non-i32 operand fails closed.
    var fbad = Func.init("pk_fma_bad_spv", gpu_target);
    defer fbad.deinit(gpa);
    const b0 = try fbad.addBlock(gpa);
    const af = try fbad.appendInst(gpa, b0, .gpu_push_const, .f32, .{ .gpu_push_const = 0 });
    const bi = try fbad.appendInst(gpa, b0, .gpu_push_const, .i32, .{ .gpu_push_const = 4 });
    const ci = try fbad.appendInst(gpa, b0, .gpu_push_const, .i32, .{ .gpu_push_const = 8 });
    _ = try fbad.appendInst(gpa, b0, .gpu_pk_fma_f16, .i32, .{ .fma = .{ .a = af, .b = bi, .c = ci } });
    _ = try fbad.addRet(gpa, b0, &.{});
    try testing.expectError(error.Unsupported, emit_spv.emit(gpa, &fbad, .{ .workgroup_size = .{ 32, 1, 1 }, .push_const_size = 12 }));
}

test "spirv: two workgroupAtomicAdds in persistent multi-block loop have exact MemSem and OpPhi edges" {
    const gpa = testing.allocator;
    // bb_entry -> bb_hdr -> (bb_body -> bb_hdr, bb_exit) with TWO workgroupAtomicAdds in bb_body.
    var f = Func.init("wg_atomic_two_persistent_spv", gpu_target);
    defer f.deinit(gpa);
    const bb_entry = try f.addBlock(gpa);
    const bb_hdr = try f.addBlock(gpa);
    const bb_body = try f.addBlock(gpa);
    const bb_exit = try f.addBlock(gpa);

    const ctr_ptr = try f.appendInst(gpa, bb_entry, .gpu_push_const, .ptr, .{ .gpu_push_const = 0 });
    const out_ptr = try f.appendInst(gpa, bb_entry, .gpu_push_const, .ptr, .{ .gpu_push_const = 8 });
    const c0 = try f.addIconst(gpa, bb_entry, .i32, 0);
    const c1 = try f.addIconst(gpa, bb_entry, .i32, 1);
    const c8 = try f.addIconst(gpa, bb_entry, .i32, 8);
    _ = try f.addJmp(gpa, bb_entry, bb_hdr, &.{ c0, c0 });

    const acc = try f.addBlockParam(gpa, bb_hdr, .i32);
    const step = try f.addBlockParam(gpa, bb_hdr, .i32);
    const cond = try f.appendInst(gpa, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = step, .b = c8 } });
    _ = try f.addBrIf(gpa, bb_hdr, cond, bb_body, &.{}, bb_exit, &.{acc});

    var flags = globalMemFlags(4);
    flags.is_atomic = true;
    flags.is_wg_uniform = true;
    const t0 = try f.appendInst(gpa, bb_body, .gpu_atomic, .i32, .{ .gpu_atomic = .{ .op = .add, .flags = flags, .ptr = ctr_ptr, .val = c1 } });
    const t1 = try f.appendInst(gpa, bb_body, .gpu_atomic, .i32, .{ .gpu_atomic = .{ .op = .add, .flags = flags, .ptr = ctr_ptr, .val = c1 } });
    const sum_t = try f.appendInst(gpa, bb_body, .add, .i32, .{ .bin = .{ .a = t0, .b = t1 } });
    const next_acc = try f.appendInst(gpa, bb_body, .add, .i32, .{ .bin = .{ .a = acc, .b = sum_t } });
    const next_step = try f.appendInst(gpa, bb_body, .add, .i32, .{ .bin = .{ .a = step, .b = c1 } });
    _ = try f.addJmp(gpa, bb_body, bb_hdr, &.{ next_acc, next_step });

    const final_acc = try f.addBlockParam(gpa, bb_exit, .i32);
    _ = try f.appendInst(gpa, bb_exit, .store, .void, .{ .store = .{ .ptr = out_ptr, .val = final_acc, .off = 0, .flags = globalMemFlags(4) } });
    _ = try f.addRet(gpa, bb_exit, &.{});
    try verify_mod.verify(gpa, &f);

    const words = try emit_spv.emit(gpa, &f, .{ .workgroup_size = .{ 64, 1, 1 }, .push_const_size = 16 });
    defer gpa.free(words);

    // Map OpConstant u32 IDs to literal values so we can inspect exact MemSem operands.
    var u32_consts: std.AutoHashMapUnmanaged(u32, u32) = .empty;
    defer u32_consts.deinit(gpa);
    var phi_preds: std.ArrayListUnmanaged(struct { phi_blk: u32, pred: u32 }) = .empty;
    defer phi_preds.deinit(gpa);
    var edge_preds: std.AutoHashMapUnmanaged(u64, void) = .empty;
    defer edge_preds.deinit(gpa);
    var barrier_sems: std.ArrayListUnmanaged(u32) = .empty;
    defer barrier_sems.deinit(gpa);
    var atomic_sems: std.ArrayListUnmanaged(u32) = .empty;
    defer atomic_sems.deinit(gpa);
    var ty_i32_id: u32 = 0;

    var cur_lbl: u32 = 0;
    var wi: usize = 5;
    while (wi < words.len) {
        const wc = words[wi] >> 16;
        const op = words[wi] & 0xffff;
        try testing.expect(wc >= 1 and wi + wc <= words.len);
        const ops = words[wi + 1 .. wi + wc];
        switch (op) {
            21 => if (ops[1] == 32 and ops[2] == 0) { // OpTypeInt 32 0
                ty_i32_id = ops[0];
            },
            43 => if (ops[0] == ty_i32_id and ops.len == 3) { // OpConstant u32
                try u32_consts.put(gpa, ops[1], ops[2]);
            },
            224 => try barrier_sems.append(gpa, u32_consts.get(ops[2]).?), // OpControlBarrier sem
            234 => try atomic_sems.append(gpa, u32_consts.get(ops[4]).?), // OpAtomicIAdd sem
            245 => {
                var pi: usize = 2;
                while (pi + 1 < ops.len) : (pi += 2) {
                    try phi_preds.append(gpa, .{ .phi_blk = cur_lbl, .pred = ops[pi + 1] });
                }
            },
            248 => cur_lbl = ops[0],
            249 => try edge_preds.put(gpa, (@as(u64, cur_lbl) << 32) | ops[0], {}),
            250 => {
                try edge_preds.put(gpa, (@as(u64, cur_lbl) << 32) | ops[1], {});
                try edge_preds.put(gpa, (@as(u64, cur_lbl) << 32) | ops[2], {});
            },
            else => {},
        }
        wi += wc;
    }

    // Two atomics -> 6 barriers: [0x148, 0x148, 0x108, 0x148, 0x148, 0x108]; 2 atomics: [0x48, 0x48].
    try testing.expectEqualSlices(u32, &.{ 0x148, 0x148, 0x108, 0x148, 0x148, 0x108 }, barrier_sems.items);
    try testing.expectEqualSlices(u32, &.{ 0x48, 0x48 }, atomic_sems.items);
    try testing.expect(phi_preds.items.len >= 5); // 2x (entry->hdr, cont->hdr) + hdr->exit
    for (phi_preds.items) |pp| {
        try testing.expect(edge_preds.contains((@as(u64, pp.pred) << 32) | pp.phi_blk));
    }
}
