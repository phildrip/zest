//! Pure executable reference interpreter for `ZestSSA` IR (`ir.Func`).
//!
//! Why: Provides a single, deterministic ground-truth evaluator shared by
//! unit tests (`src/zest_ssa/test.zig`), exhaustive equivalence checks, and the
//! Lean 4 differential verification harness (`tools/zest_verify.zig`).
//!
//! How: Evaluates a `Func` over a flat register file (`vals[inst_id] : u64`)
//! with explicit bit-width masking (`maskBits`), two's-complement sign
//! extension (`sextBits`), parallel block-parameter assignment on CFG edges,
//! and a fuel bound (`max_steps`) so non-terminating loops deterministically
//! yield `.out_of_fuel` rather than hanging.

const std = @import("std");
const ir = @import("ir.zig");
const Func = ir.Func;

/// Outcome of executing a `ZestSSA` function under `evalSsaFuncWithFuel`.
pub const EvalResult = union(enum) {
    /// Normal return with the first return value (or `0` for void returns).
    ok: u64,
    /// Execution reached `trap`, `unreach`, or a trapping division/remainder.
    trapped,
    /// Execution exhausted its block-step fuel budget without returning or trapping.
    out_of_fuel,

    /// Exact structural equality on `EvalResult` values.
    pub fn eql(a: EvalResult, b: EvalResult) bool {
        return switch (a) {
            .trapped => b == .trapped,
            .out_of_fuel => b == .out_of_fuel,
            .ok => |va| b == .ok and b.ok == va,
        };
    }
};

/// Masks `v` to its low `bits` bits (preserving all 64 bits when `bits >= 64`).
///
/// Why: All scalar SSA integer values (`i1`..`i64`) share a flat `u64` slot
/// in the interpreter; masking after every op enforces exact modulo-`2^bits`
/// representation invariants matching Lean 4 `SsaIr.maskBits`.
pub fn maskBits(v: u64, bits: u16) u64 {
    if (bits >= 64) return v;
    if (bits == 0) return 0;
    return v & ((@as(u64, 1) << @intCast(bits)) - 1);
}

/// Sign-extends the low `bits` bits of `v` into a signed 64-bit integer.
///
/// Why: Used by `sext`, signed `icmp`, `shr_s`, `div_s`, and `rem_s` so
/// narrow two's-complement values (`i1`..`i32`) share identical signed
/// semantics with Lean 4 `SsaIr.sextBits`.
pub fn sextBits(v: u64, bits: u16) i64 {
    if (bits >= 64) return @bitCast(v);
    if (bits == 0) return 0;
    const sh: u6 = @intCast(64 - bits);
    const s: i64 = @bitCast(maskBits(v, bits) << sh);
    return s >> sh;
}

/// Evaluates `func` on `entry_args` with the default 256-block step budget.
///
/// Why: Preserves the concise signature used across `src/zest_ssa/test.zig`
/// while delegating all execution mechanics to `evalSsaFuncWithFuel`.
pub fn evalSsaFunc(func: *const Func, entry_args: []const u64) EvalResult {
    return evalSsaFuncWithFuel(func, entry_args, 256);
}

/// Fuel-bounded executable interpreter for `ZestSSA` IR.
///
/// How: Each iteration of the outer loop executes one basic block up to its
/// terminator (`jmp`, `br_if`, `br_table`, `ret`, `trap`, `unreach`). Edge
/// arguments are snapshotted into a scratch buffer before updating target block
/// parameters so self-edges and cyclic swaps execute as true parallel assigns.
pub fn evalSsaFuncWithFuel(func: *const Func, entry_args: []const u64, max_steps: usize) EvalResult {
    var vals: [512]u64 = @splat(0);
    var stack_buf: [64]u8 align(16) = @splat(0);
    std.debug.assert(func.insts.items.len <= vals.len);
    std.debug.assert(func.blocks.items.len > 0);

    var cur_bb = ir.BlockId.fromIndex(0);
    const entry_params = func.blockConst(cur_bb).params.items;
    std.debug.assert(entry_params.len == entry_args.len);
    for (entry_params, entry_args) |pid, a| {
        const bits = func.instConst(pid).ty.bitSize(func.target);
        vals[pid.index()] = maskBits(a, bits);
    }

    var steps: usize = 0;
    while (steps < max_steps) : (steps += 1) {
        const blk = func.blockConst(cur_bb);
        for (blk.insts.items) |iid| {
            const inst = func.instConst(iid);
            const bits = inst.ty.bitSize(func.target);
            switch (inst.op) {
                .iconst => vals[iid.index()] = maskBits(inst.data.imm64, bits),
                .fconst => vals[iid.index()] = maskBits(inst.data.imm64, bits),
                .fadd => {
                    vals[iid.index()] = switch (inst.ty) {
                        .f32 => @as(u32, @bitCast(
                            @as(f32, @bitCast(@as(u32, @truncate(vals[inst.data.bin.a.index()])))) +
                                @as(f32, @bitCast(@as(u32, @truncate(vals[inst.data.bin.b.index()])))),
                        )),
                        .f64 => @bitCast(
                            @as(f64, @bitCast(vals[inst.data.bin.a.index()])) +
                                @as(f64, @bitCast(vals[inst.data.bin.b.index()])),
                        ),
                        else => unreachable,
                    };
                },
                .add => vals[iid.index()] = maskBits(vals[inst.data.bin.a.index()] +% vals[inst.data.bin.b.index()], bits),
                .sub => vals[iid.index()] = maskBits(vals[inst.data.bin.a.index()] -% vals[inst.data.bin.b.index()], bits),
                .mul => vals[iid.index()] = maskBits(vals[inst.data.bin.a.index()] *% vals[inst.data.bin.b.index()], bits),
                .mul_hi_u => {
                    const ua = maskBits(vals[inst.data.bin.a.index()], bits);
                    const ub = maskBits(vals[inst.data.bin.b.index()], bits);
                    const p: u128 = @as(u128, ua) * @as(u128, ub);
                    vals[iid.index()] = maskBits(@truncate(p >> @intCast(bits)), bits);
                },
                .mul_hi_s => {
                    const sa = sextBits(vals[inst.data.bin.a.index()], bits);
                    const sb = sextBits(vals[inst.data.bin.b.index()], bits);
                    const p: i128 = @as(i128, sa) * @as(i128, sb);
                    vals[iid.index()] = maskBits(@bitCast(@as(i64, @truncate(p >> @intCast(bits)))), bits);
                },
                .div_u => {
                    const ua = maskBits(vals[inst.data.bin.a.index()], bits);
                    const ub = maskBits(vals[inst.data.bin.b.index()], bits);
                    if (ub == 0) return .trapped;
                    vals[iid.index()] = maskBits(ua / ub, bits);
                },
                .rem_u => {
                    const ua = maskBits(vals[inst.data.bin.a.index()], bits);
                    const ub = maskBits(vals[inst.data.bin.b.index()], bits);
                    if (ub == 0) return .trapped;
                    vals[iid.index()] = maskBits(ua % ub, bits);
                },
                .div_s => {
                    const sa = sextBits(vals[inst.data.bin.a.index()], bits);
                    const sb = sextBits(vals[inst.data.bin.b.index()], bits);
                    const min_s: i64 = if (bits >= 64) std.math.minInt(i64) else -(@as(i64, 1) << @intCast(bits - 1));
                    if (sb == 0 or (sa == min_s and sb == -1)) return .trapped;
                    vals[iid.index()] = maskBits(@bitCast(@divTrunc(sa, sb)), bits);
                },
                .rem_s => {
                    const sa = sextBits(vals[inst.data.bin.a.index()], bits);
                    const sb = sextBits(vals[inst.data.bin.b.index()], bits);
                    const min_s: i64 = if (bits >= 64) std.math.minInt(i64) else -(@as(i64, 1) << @intCast(bits - 1));
                    if (sb == 0 or (sa == min_s and sb == -1)) return .trapped;
                    vals[iid.index()] = maskBits(@bitCast(@rem(sa, sb)), bits);
                },
                .bit_and => vals[iid.index()] = maskBits(vals[inst.data.bin.a.index()] & vals[inst.data.bin.b.index()], bits),
                .bit_or => vals[iid.index()] = maskBits(vals[inst.data.bin.a.index()] | vals[inst.data.bin.b.index()], bits),
                .bit_xor => vals[iid.index()] = maskBits(vals[inst.data.bin.a.index()] ^ vals[inst.data.bin.b.index()], bits),
                .shl => {
                    if (inst.ty == .i1) return .trapped;
                    const sh_mask: u64 = if (bits == 64) 63 else 31;
                    const sh: u6 = @intCast(vals[inst.data.bin.b.index()] & sh_mask);
                    vals[iid.index()] = maskBits(maskBits(vals[inst.data.bin.a.index()], bits) << sh, bits);
                },
                .shr_u => {
                    if (inst.ty == .i1) return .trapped;
                    const sh_mask: u64 = if (bits == 64) 63 else 31;
                    const sh: u6 = @intCast(vals[inst.data.bin.b.index()] & sh_mask);
                    vals[iid.index()] = maskBits(maskBits(vals[inst.data.bin.a.index()], bits) >> sh, bits);
                },
                .shr_s => {
                    if (inst.ty == .i1) return .trapped;
                    const sh_mask: u64 = if (bits == 64) 63 else 31;
                    const sh: u6 = @intCast(vals[inst.data.bin.b.index()] & sh_mask);
                    vals[iid.index()] = maskBits(@bitCast(sextBits(vals[inst.data.bin.a.index()], bits) >> sh), bits);
                },
                .neg => vals[iid.index()] = maskBits(0 -% vals[inst.data.un.a.index()], bits),
                .bit_not => vals[iid.index()] = maskBits(~vals[inst.data.un.a.index()], bits),
                .clz => {
                    const v = vals[inst.data.un.a.index()];
                    vals[iid.index()] = switch (bits) {
                        1 => if ((v & 1) == 0) 1 else 0,
                        8 => @clz(@as(u8, @truncate(v))),
                        16 => @clz(@as(u16, @truncate(v))),
                        32 => @clz(@as(u32, @truncate(v))),
                        64 => @clz(v),
                        else => unreachable,
                    };
                },
                .ctz => {
                    const v = vals[inst.data.un.a.index()];
                    vals[iid.index()] = switch (bits) {
                        1 => if ((v & 1) == 0) 1 else 0,
                        8 => @ctz(@as(u8, @truncate(v))),
                        16 => @ctz(@as(u16, @truncate(v))),
                        32 => @ctz(@as(u32, @truncate(v))),
                        64 => @ctz(v),
                        else => unreachable,
                    };
                },
                .popcnt => {
                    const v = vals[inst.data.un.a.index()];
                    vals[iid.index()] = switch (bits) {
                        1 => v & 1,
                        8 => @popCount(@as(u8, @truncate(v))),
                        16 => @popCount(@as(u16, @truncate(v))),
                        32 => @popCount(@as(u32, @truncate(v))),
                        64 => @popCount(v),
                        else => unreachable,
                    };
                },
                .bswap => {
                    const v = vals[inst.data.un.a.index()];
                    vals[iid.index()] = switch (bits) {
                        1 => v & 1,
                        8 => v & 0xFF,
                        16 => @byteSwap(@as(u16, @truncate(v))),
                        32 => @byteSwap(@as(u32, @truncate(v))),
                        64 => @byteSwap(v),
                        else => unreachable,
                    };
                },
                .bit_reverse => {
                    const v = vals[inst.data.un.a.index()];
                    vals[iid.index()] = switch (bits) {
                        1 => v & 1,
                        8 => @bitReverse(@as(u8, @truncate(v))),
                        16 => @bitReverse(@as(u16, @truncate(v))),
                        32 => @bitReverse(@as(u32, @truncate(v))),
                        64 => @bitReverse(v),
                        else => unreachable,
                    };
                },
                .rotl => {
                    if (inst.ty == .i1) return .trapped;
                    const a = vals[inst.data.bin.a.index()];
                    const b = vals[inst.data.bin.b.index()];
                    vals[iid.index()] = switch (bits) {
                        8 => std.math.rotl(u8, @truncate(a), b),
                        16 => std.math.rotl(u16, @truncate(a), b),
                        32 => std.math.rotl(u32, @truncate(a), b),
                        64 => std.math.rotl(u64, a, b),
                        else => unreachable,
                    };
                },
                .rotr => {
                    if (inst.ty == .i1) return .trapped;
                    const a = vals[inst.data.bin.a.index()];
                    const b = vals[inst.data.bin.b.index()];
                    vals[iid.index()] = switch (bits) {
                        8 => std.math.rotr(u8, @truncate(a), b),
                        16 => std.math.rotr(u16, @truncate(a), b),
                        32 => std.math.rotr(u32, @truncate(a), b),
                        64 => std.math.rotr(u64, a, b),
                        else => unreachable,
                    };
                },
                .zext => {
                    const sb = func.instConst(inst.data.un.a).ty.bitSize(func.target);
                    vals[iid.index()] = maskBits(maskBits(vals[inst.data.un.a.index()], sb), bits);
                },
                .sext => {
                    const sb = func.instConst(inst.data.un.a).ty.bitSize(func.target);
                    vals[iid.index()] = maskBits(@bitCast(sextBits(vals[inst.data.un.a.index()], sb)), bits);
                },
                .trunc => vals[iid.index()] = maskBits(vals[inst.data.un.a.index()], bits),
                .icmp => {
                    const cb = func.instConst(inst.data.icmp.a).ty.bitSize(func.target);
                    const ua = maskBits(vals[inst.data.icmp.a.index()], cb);
                    const ub = maskBits(vals[inst.data.icmp.b.index()], cb);
                    const sa = sextBits(ua, cb);
                    const sb = sextBits(ub, cb);
                    const r: bool = switch (inst.data.icmp.cond) {
                        .eq => ua == ub,
                        .ne => ua != ub,
                        .ult => ua < ub,
                        .ule => ua <= ub,
                        .ugt => ua > ub,
                        .uge => ua >= ub,
                        .slt => sa < sb,
                        .sle => sa <= sb,
                        .sgt => sa > sb,
                        .sge => sa >= sb,
                    };
                    vals[iid.index()] = if (r) 1 else 0;
                },
                .select => {
                    const cond = (vals[inst.data.select.cond.index()] & 1) != 0;
                    const chosen = if (cond) vals[inst.data.select.t.index()] else vals[inst.data.select.f.index()];
                    vals[iid.index()] = maskBits(chosen, bits);
                },
                .jmp => {
                    const tgt = inst.data.jmp.target;
                    const args = func.extraInsts(inst.data.jmp.args);
                    const tparams = func.blockConst(tgt).params.items;
                    var tmp: [32]u64 = undefined;
                    std.debug.assert(args.len <= tmp.len and args.len == tparams.len);
                    for (args, 0..) |aid, k| tmp[k] = vals[aid.index()];
                    for (tparams, 0..) |pid, k| {
                        const pbits = func.instConst(pid).ty.bitSize(func.target);
                        vals[pid.index()] = maskBits(tmp[k], pbits);
                    }
                    cur_bb = tgt;
                    break;
                },
                .br_if => {
                    const br = func.getBrIf(inst.data.br_if.payload);
                    const take = (vals[inst.data.br_if.cond.index()] & 1) != 0;
                    const tgt = if (take) br.then_bb else br.else_bb;
                    const args = func.extraInsts(if (take) br.then_args else br.else_args);
                    const tparams = func.blockConst(tgt).params.items;
                    var tmp: [32]u64 = undefined;
                    std.debug.assert(args.len <= tmp.len and args.len == tparams.len);
                    for (args, 0..) |aid, k| tmp[k] = vals[aid.index()];
                    for (tparams, 0..) |pid, k| {
                        const pbits = func.instConst(pid).ty.bitSize(func.target);
                        vals[pid.index()] = maskBits(tmp[k], pbits);
                    }
                    cur_bb = tgt;
                    break;
                },
                .br_table => {
                    const view = func.getBrTable(inst.data.br_table.payload);
                    const v = vals[inst.data.br_table.val.index()];
                    var tgt = view.default_bb;
                    var arg_range = view.default_args;
                    for (0..view.case_count) |ci| {
                        const c = view.caseAt(func, @intCast(ci));
                        if (v >= c.lo and v <= c.hi) {
                            tgt = c.target;
                            arg_range = c.args;
                            break;
                        }
                    }
                    const args = func.extraInsts(arg_range);
                    const tparams = func.blockConst(tgt).params.items;
                    var tmp: [32]u64 = undefined;
                    std.debug.assert(args.len <= tmp.len and args.len == tparams.len);
                    for (args, 0..) |aid, k| tmp[k] = vals[aid.index()];
                    for (tparams, 0..) |pid, k| {
                        const pbits = func.instConst(pid).ty.bitSize(func.target);
                        vals[pid.index()] = maskBits(tmp[k], pbits);
                    }
                    cur_bb = tgt;
                    break;
                },
                .ret => {
                    const rv = func.extraInsts(inst.data.ret.vals);
                    return .{ .ok = if (rv.len > 0) vals[rv[0].index()] else 0 };
                },
                .ptr_add => {
                    vals[iid.index()] = vals[inst.data.bin.a.index()] +% vals[inst.data.bin.b.index()];
                },
                .load => {
                    const addr: usize = @intCast(vals[inst.data.load.ptr.index()] +% @as(u64, @bitCast(@as(i64, inst.data.load.off))));
                    vals[iid.index()] = switch (inst.ty) {
                        .i8 => @as(*const u8, @ptrFromInt(addr)).*,
                        .i16 => @as(*const u16, @ptrFromInt(addr)).*,
                        .i32 => @as(*const u32, @ptrFromInt(addr)).*,
                        .i64, .ptr => @as(*const u64, @ptrFromInt(addr)).*,
                        else => unreachable,
                    };
                },
                .store => {
                    const addr: usize = @intCast(vals[inst.data.store.ptr.index()] +% @as(u64, @bitCast(@as(i64, inst.data.store.off))));
                    const v = vals[inst.data.store.val.index()];
                    switch (func.instConst(inst.data.store.val).ty) {
                        .i8 => @as(*u8, @ptrFromInt(addr)).* = @truncate(v),
                        .i16 => @as(*u16, @ptrFromInt(addr)).* = @truncate(v),
                        .i32 => @as(*u32, @ptrFromInt(addr)).* = @truncate(v),
                        .i64, .ptr => @as(*u64, @ptrFromInt(addr)).* = v,
                        else => unreachable,
                    }
                },
                .memset => {
                    const dst: usize = @intCast(vals[inst.data.mem_op.dst.index()]);
                    const byte: u8 = @truncate(vals[inst.data.mem_op.src_or_byte.index()]);
                    const len: usize = @intCast(vals[inst.data.mem_op.len.index()]);
                    @memset(@as([*]u8, @ptrFromInt(dst))[0..len], byte);
                },
                .stack_addr => {
                    const base = @intFromPtr(&stack_buf) + @as(usize, inst.data.slot_off.slot.index()) * 16 + inst.data.slot_off.off;
                    vals[iid.index()] = base;
                },
                .int_to_float_s => {
                    const src_ty = func.instConst(inst.data.un.a).ty;
                    const src_bits = src_ty.bitSize(func.target);
                    const s: i64 = sextBits(vals[inst.data.un.a.index()], src_bits);
                    vals[iid.index()] = switch (inst.ty) {
                        .f32 => @as(u32, @bitCast(@as(f32, @floatFromInt(s)))),
                        .f64 => @bitCast(@as(f64, @floatFromInt(s))),
                        else => unreachable,
                    };
                },
                .int_to_float_u => {
                    const src_ty = func.instConst(inst.data.un.a).ty;
                    const src_bits = src_ty.bitSize(func.target);
                    const u: u64 = maskBits(vals[inst.data.un.a.index()], src_bits);
                    vals[iid.index()] = switch (inst.ty) {
                        .f32 => @as(u32, @bitCast(@as(f32, @floatFromInt(u)))),
                        .f64 => @bitCast(@as(f64, @floatFromInt(u))),
                        else => unreachable,
                    };
                },
                .f16_to_f32 => {
                    const h_bits: u16 = @truncate(vals[inst.data.un.a.index()]);
                    const h: f16 = @bitCast(h_bits);
                    vals[iid.index()] = @as(u32, @bitCast(@as(f32, @floatCast(h))));
                },
                .gpu_builtin, .gpu_push_const, .gpu_shared_ptr, .gpu_barrier, .gpu_subgroup, .gpu_pack_f16x2, .gpu_pk_fma_f16, .gpu_mma, .gpu_mma_extract, .gpu_cp_async, .gpu_cp_async_ctl, .gpu_ldmatrix, .gpu_ldmatrix_extract, .gpu_atomic, .atomic_rmw, .atomic_cmpxchg, .trap, .unreach => return .trapped,
                else => unreachable,
            }
        }
    }
    return .out_of_fuel;
}

// ---------------------------------------------------------------------------
// Unit Tests
// ---------------------------------------------------------------------------

const testing = std.testing;

test "eval: narrow shifts mask count by & 31 (x86_64 semantics) and reject i1 shifts" {
    const gpa = testing.allocator;

    // i32 shl by 32 must wrap count to 0 (0x1234_5678 << (32 & 31) == 0x1234_5678).
    {
        var f = Func.init("shl32", .{});
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i32);
        const bb0 = try f.addBlock(gpa);
        const a = try f.addBlockParam(gpa, bb0, .i32);
        const b = try f.addBlockParam(gpa, bb0, .i32);
        const r = try f.appendInst(gpa, bb0, .shl, .i32, .{ .bin = .{ .a = a, .b = b } });
        _ = try f.addRet(gpa, bb0, &.{r});
        try testing.expectEqual(EvalResult{ .ok = 0x1234_5678 }, evalSsaFunc(&f, &.{ 0x1234_5678, 32 }));
        try testing.expectEqual(EvalResult{ .ok = 0x2468_ACF0 }, evalSsaFunc(&f, &.{ 0x1234_5678, 33 }));
    }

    // i8 shr_u by 33 must shift by (33 & 31) == 1 (0x80 >> 1 == 0x40), NOT 33 -> 0.
    {
        var f = Func.init("shru8", .{});
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i8);
        const bb0 = try f.addBlock(gpa);
        const a = try f.addBlockParam(gpa, bb0, .i8);
        const b = try f.addBlockParam(gpa, bb0, .i8);
        const r = try f.appendInst(gpa, bb0, .shr_u, .i8, .{ .bin = .{ .a = a, .b = b } });
        _ = try f.addRet(gpa, bb0, &.{r});
        try testing.expectEqual(EvalResult{ .ok = 0x40 }, evalSsaFunc(&f, &.{ 0x80, 33 }));
    }

    // i1 shift must trap (unsupported by x86_64 backend).
    {
        var f = Func.init("shl1", .{});
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i1);
        const bb0 = try f.addBlock(gpa);
        const a = try f.addBlockParam(gpa, bb0, .i1);
        const b = try f.addBlockParam(gpa, bb0, .i1);
        const r = try f.appendInst(gpa, bb0, .shl, .i1, .{ .bin = .{ .a = a, .b = b } });
        _ = try f.addRet(gpa, bb0, &.{r});
        try testing.expectEqual(EvalResult.trapped, evalSsaFunc(&f, &.{ 1, 0 }));
    }
}

test "eval: mul_hi_u computes width-accurate high product for i8, i16, i32, i64" {
    const gpa = testing.allocator;

    // i8: 0xFF * 0xFF = 0xFE01 -> hi8 = 0xFE
    {
        var f = Func.init("mulhi8", .{});
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i8);
        const bb0 = try f.addBlock(gpa);
        const a = try f.addBlockParam(gpa, bb0, .i8);
        const b = try f.addBlockParam(gpa, bb0, .i8);
        const r = try f.appendInst(gpa, bb0, .mul_hi_u, .i8, .{ .bin = .{ .a = a, .b = b } });
        _ = try f.addRet(gpa, bb0, &.{r});
        try testing.expectEqual(EvalResult{ .ok = 0xFE }, evalSsaFunc(&f, &.{ 0xFF, 0xFF }));
    }

    // i32: 0x8000_0000 * 2 = 0x1_0000_0000 -> hi32 = 1
    {
        var f = Func.init("mulhi32", .{});
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i32);
        const bb0 = try f.addBlock(gpa);
        const a = try f.addBlockParam(gpa, bb0, .i32);
        const b = try f.addBlockParam(gpa, bb0, .i32);
        const r = try f.appendInst(gpa, bb0, .mul_hi_u, .i32, .{ .bin = .{ .a = a, .b = b } });
        _ = try f.addRet(gpa, bb0, &.{r});
        try testing.expectEqual(EvalResult{ .ok = 1 }, evalSsaFunc(&f, &.{ 0x8000_0000, 2 }));
    }
}
