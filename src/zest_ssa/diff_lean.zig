//! Differential equivalence harness between Zest's SSA interpreter (`eval.zig`)
//! and Lean 4's formal executable semantics (`ZestProofs.SsaIr.evalFunc`).
//!
//! Why: Even a theorem proved about `SsaIr.evalFunc` only applies to ZestSSA if
//! `SsaIr.evalFunc` faithfully matches Zest's actual IR semantics. Running both
//! evaluators differentially across diverse opcodes, boundary inputs, traps,
//! loops, and real `gvn`/`simplify_cfg`-optimized `(before, after)` pairs
//! catches any semantic drift bit-for-bit.
//!
//! Usage:
//!   zig run src/zest_ssa/diff_lean.zig -- --proofs-dir proofs/lean4 --work-dir /home/phil/scratch/zest-work/lean-diff
//!   zig run src/zest_ssa/diff_lean.zig -- --dump-validation /path/to/pairs.lean

const std = @import("std");
const ir = @import("ir.zig");
const cfg_mod = @import("cfg.zig");
const verify_mod = @import("verify.zig");
const gvn = @import("gvn.zig");
const simplify_cfg = @import("simplify_cfg.zig");
const eval = @import("eval.zig");
const export_lean = @import("export_lean.zig");

const Func = ir.Func;
const Allocator = std.mem.Allocator;
const Io = std.Io;
const Dir = Io.Dir;

/// One `(func, input_vectors)` entry in the differential test suite.
pub const DiffEntry = struct {
    lean_name: []const u8,
    func: Func,
    inputs: []const []const u64,
};

/// A real compiler-pass `(before, after)` pair for translation validation.
pub const ValidationPair = struct {
    pair_name: []const u8,
    before: Func,
    after: Func,
    inputs: []const []const u64,
};

const boundary_1arg: []const []const u64 = &.{
    &.{0},
    &.{1},
    &.{2},
    &.{7},
    &.{0x41},
    &.{0x5A},
    &.{0x61},
    &.{0x7A},
    &.{0x7F},
    &.{0x80},
    &.{0xFF},
    &.{0x7FFF_FFFF},
    &.{0x8000_0000},
    &.{0xFFFF_FFFF},
    &.{0x7FFF_FFFF_FFFF_FFFF},
    &.{0x8000_0000_0000_0000},
    &.{0xFFFF_FFFF_FFFF_FFFF},
};

const boundary_2arg: []const []const u64 = &.{
    &.{ 0, 0 },
    &.{ 0, 1 },
    &.{ 1, 0 },
    &.{ 7, 3 },
    &.{ 0x7FFF_FFFF, 0x8000_0000 },
    &.{ 0x8000_0000, 0xFFFF_FFFF },
    &.{ 0xFFFF_FFFF, 1 },
    &.{ 0x7FFF_FFFF_FFFF_FFFF, 1 },
    &.{ 0x8000_0000_0000_0000, 0xFFFF_FFFF_FFFF_FFFF },
    &.{ 0xFFFF_FFFF_FFFF_FFFF, 0xFFFF_FFFF_FFFF_FFFF },
    &.{ 0x1234_5678_9ABC_DEF0, 65 },
    &.{ 0xDEAD_BEEF_CAFE_BABE, 31 },
};

const loop_inputs: []const []const u64 = &.{
    &.{0},
    &.{1},
    &.{5},
    &.{10},
    &.{20},
};

const switch_inputs: []const []const u64 = &.{
    &.{0},
    &.{1},
    &.{2},
    &.{3},
    &.{4},
    &.{10},
    &.{15},
    &.{16},
    &.{99},
    &.{0xFFFF_FFFF_FFFF_FFFF},
};

/// Straight-line 64-bit ALU & bitwise ops.
fn buildAlu64(gpa: Allocator) !Func {
    var f = Func.init("diff_alu64", .{});
    errdefer f.deinit(gpa);
    try f.addRetType(gpa, .i64);
    const bb0 = try f.addBlock(gpa);
    const a = try f.addBlockParam(gpa, bb0, .i64);
    const b = try f.addBlockParam(gpa, bb0, .i64);
    const s = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = a, .b = b } });
    const d = try f.appendInst(gpa, bb0, .sub, .i64, .{ .bin = .{ .a = s, .b = a } });
    const p = try f.appendInst(gpa, bb0, .mul, .i64, .{ .bin = .{ .a = d, .b = a } });
    const n = try f.appendInst(gpa, bb0, .neg, .i64, .{ .un = .{ .a = p } });
    const bn = try f.appendInst(gpa, bb0, .bit_not, .i64, .{ .un = .{ .a = b } });
    const x = try f.appendInst(gpa, bb0, .bit_xor, .i64, .{ .bin = .{ .a = n, .b = bn } });
    const o = try f.appendInst(gpa, bb0, .bit_or, .i64, .{ .bin = .{ .a = x, .b = s } });
    const res = try f.appendInst(gpa, bb0, .bit_and, .i64, .{ .bin = .{ .a = o, .b = x } });
    _ = try f.addRet(gpa, bb0, &.{res});
    try verify_mod.verify(gpa, &f);
    return f;
}

/// Unsigned and signed division/remainder including trap boundary cases (`b == 0`, `INT_MIN / -1`).
fn buildDivRemTrap(gpa: Allocator) !Func {
    var f = Func.init("diff_div_rem", .{});
    errdefer f.deinit(gpa);
    try f.addRetType(gpa, .i64);
    const bb0 = try f.addBlock(gpa);
    const a = try f.addBlockParam(gpa, bb0, .i64);
    const b = try f.addBlockParam(gpa, bb0, .i64);
    const du = try f.appendInst(gpa, bb0, .div_u, .i64, .{ .bin = .{ .a = a, .b = b } });
    const ru = try f.appendInst(gpa, bb0, .rem_u, .i64, .{ .bin = .{ .a = a, .b = b } });
    const ds = try f.appendInst(gpa, bb0, .div_s, .i64, .{ .bin = .{ .a = a, .b = b } });
    const rs = try f.appendInst(gpa, bb0, .rem_s, .i64, .{ .bin = .{ .a = a, .b = b } });
    const t1 = try f.appendInst(gpa, bb0, .bit_xor, .i64, .{ .bin = .{ .a = du, .b = ru } });
    const t2 = try f.appendInst(gpa, bb0, .bit_xor, .i64, .{ .bin = .{ .a = ds, .b = rs } });
    const res = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = t1, .b = t2 } });
    _ = try f.addRet(gpa, bb0, &.{res});
    try verify_mod.verify(gpa, &f);
    return f;
}

/// Masked shifts (`& 63`), rotates, and bit-counting intrinsics (`clz`, `ctz`, `popcnt`).
fn buildShiftsBitops(gpa: Allocator) !Func {
    var f = Func.init("diff_shifts_bitops", .{});
    errdefer f.deinit(gpa);
    try f.addRetType(gpa, .i64);
    const bb0 = try f.addBlock(gpa);
    const a = try f.addBlockParam(gpa, bb0, .i64);
    const b = try f.addBlockParam(gpa, bb0, .i64);
    const s1 = try f.appendInst(gpa, bb0, .shl, .i64, .{ .bin = .{ .a = a, .b = b } });
    const s2 = try f.appendInst(gpa, bb0, .shr_u, .i64, .{ .bin = .{ .a = a, .b = b } });
    const s3 = try f.appendInst(gpa, bb0, .shr_s, .i64, .{ .bin = .{ .a = a, .b = b } });
    const r1 = try f.appendInst(gpa, bb0, .rotl, .i64, .{ .bin = .{ .a = a, .b = b } });
    const r2 = try f.appendInst(gpa, bb0, .rotr, .i64, .{ .bin = .{ .a = a, .b = b } });
    const lz = try f.appendInst(gpa, bb0, .clz, .i64, .{ .un = .{ .a = a } });
    const tz = try f.appendInst(gpa, bb0, .ctz, .i64, .{ .un = .{ .a = a } });
    const pc = try f.appendInst(gpa, bb0, .popcnt, .i64, .{ .un = .{ .a = a } });
    const x1 = try f.appendInst(gpa, bb0, .bit_xor, .i64, .{ .bin = .{ .a = s1, .b = s2 } });
    const x2 = try f.appendInst(gpa, bb0, .bit_xor, .i64, .{ .bin = .{ .a = s3, .b = r1 } });
    const x3 = try f.appendInst(gpa, bb0, .bit_xor, .i64, .{ .bin = .{ .a = r2, .b = lz } });
    const x4 = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = tz, .b = pc } });
    const y1 = try f.appendInst(gpa, bb0, .bit_xor, .i64, .{ .bin = .{ .a = x1, .b = x2 } });
    const y2 = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = x3, .b = x4 } });
    const res = try f.appendInst(gpa, bb0, .bit_xor, .i64, .{ .bin = .{ .a = y1, .b = y2 } });
    _ = try f.addRet(gpa, bb0, &.{res});
    try verify_mod.verify(gpa, &f);
    return f;
}

/// Width casts (`sext`, `zext`, `trunc`) and `bswap32`.
fn buildCastsBswap32(gpa: Allocator) !Func {
    var f = Func.init("diff_casts_bswap32", .{});
    errdefer f.deinit(gpa);
    try f.addRetType(gpa, .i64);
    const bb0 = try f.addBlock(gpa);
    const x = try f.addBlockParam(gpa, bb0, .i64);
    const x32 = try f.appendInst(gpa, bb0, .trunc, .i32, .{ .un = .{ .a = x } });
    const sw = try f.appendInst(gpa, bb0, .bswap, .i32, .{ .un = .{ .a = x32 } });
    const sx = try f.appendInst(gpa, bb0, .sext, .i64, .{ .un = .{ .a = sw } });
    const x8 = try f.appendInst(gpa, bb0, .trunc, .i8, .{ .un = .{ .a = x } });
    const zx = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = x8 } });
    const res = try f.appendInst(gpa, bb0, .bit_xor, .i64, .{ .bin = .{ .a = sx, .b = zx } });
    _ = try f.addRet(gpa, bb0, &.{res});
    try verify_mod.verify(gpa, &f);
    return f;
}

/// Signed and unsigned `icmp` + `select` across 32-bit and 64-bit operands.
fn buildIcmpSelect(gpa: Allocator) !Func {
    var f = Func.init("diff_icmp_select", .{});
    errdefer f.deinit(gpa);
    try f.addRetType(gpa, .i64);
    const bb0 = try f.addBlock(gpa);
    const a = try f.addBlockParam(gpa, bb0, .i64);
    const b = try f.addBlockParam(gpa, bb0, .i64);
    const a32 = try f.appendInst(gpa, bb0, .trunc, .i32, .{ .un = .{ .a = a } });
    const b32 = try f.appendInst(gpa, bb0, .trunc, .i32, .{ .un = .{ .a = b } });
    const slt = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .slt, .a = a32, .b = b32 } });
    const ult = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = a, .b = b } });
    const sel1 = try f.appendInst(gpa, bb0, .select, .i64, .{ .select = .{ .cond = slt, .t = a, .f = b } });
    const sel2 = try f.appendInst(gpa, bb0, .select, .i64, .{ .select = .{ .cond = ult, .t = sel1, .f = a } });
    _ = try f.addRet(gpa, bb0, &.{sel2});
    try verify_mod.verify(gpa, &f);
    return f;
}

/// Bitmask membership `br_if` pattern (the exact SSA IR fused into `br_if_bt` on x86_64).
fn buildBitmaskBrIf(gpa: Allocator) !Func {
    var f = Func.init("diff_bitmask_br_if", .{});
    errdefer f.deinit(gpa);
    try f.addRetType(gpa, .i64);
    const bb0 = try f.addBlock(gpa);
    const bb_t = try f.addBlock(gpa);
    const bb_f = try f.addBlock(gpa);

    const d = try f.addBlockParam(gpa, bb0, .i64);
    const c_span = try f.addIconst(gpa, bb0, .i64, 55);
    const c_63 = try f.addIconst(gpa, bb0, .i64, 63);
    const c_mask = try f.addIconst(gpa, bb0, .i64, 0x008000010003ff0d);
    const c_1 = try f.addIconst(gpa, bb0, .i64, 1);
    const c_0 = try f.addIconst(gpa, bb0, .i64, 0);

    const in_range = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ule, .a = d, .b = c_span } });
    const d_safe = try f.appendInst(gpa, bb0, .bit_and, .i64, .{ .bin = .{ .a = d, .b = c_63 } });
    const shifted = try f.appendInst(gpa, bb0, .shr_u, .i64, .{ .bin = .{ .a = c_mask, .b = d_safe } });
    const bit_val = try f.appendInst(gpa, bb0, .bit_and, .i64, .{ .bin = .{ .a = shifted, .b = c_1 } });
    const bit_set = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = bit_val, .b = c_0 } });
    const cond = try f.appendInst(gpa, bb0, .bit_and, .i1, .{ .bin = .{ .a = in_range, .b = bit_set } });
    _ = try f.addBrIf(gpa, bb0, cond, bb_t, &.{}, bb_f, &.{});

    const r1 = try f.addIconst(gpa, bb_t, .i64, 1);
    _ = try f.addRet(gpa, bb_t, &.{r1});
    const r0 = try f.addIconst(gpa, bb_f, .i64, 0);
    _ = try f.addRet(gpa, bb_f, &.{r0});
    try verify_mod.verify(gpa, &f);
    return f;
}

/// `br_table` multi-range dispatch passing block parameters to a shared exit block.
fn buildBrTableSwitch(gpa: Allocator) !Func {
    var f = Func.init("diff_br_table", .{});
    errdefer f.deinit(gpa);
    try f.addRetType(gpa, .i64);
    const bb0 = try f.addBlock(gpa);
    const bb_a = try f.addBlock(gpa);
    const bb_b = try f.addBlock(gpa);
    const bb_def = try f.addBlock(gpa);
    const bb_exit = try f.addBlock(gpa);

    const x = try f.addBlockParam(gpa, bb0, .i64);
    const c10 = try f.addIconst(gpa, bb0, .i64, 10);
    const c20 = try f.addIconst(gpa, bb0, .i64, 20);
    const c99 = try f.addIconst(gpa, bb0, .i64, 99);
    _ = try f.addBrTable(gpa, bb0, x, bb_def, &.{c99}, &.{
        .{ .lo = 0, .hi = 2, .target = bb_a, .args = &.{c10} },
        .{ .lo = 10, .hi = 15, .target = bb_b, .args = &.{c20} },
    });

    const pa = try f.addBlockParam(gpa, bb_a, .i64);
    const ra = try f.appendInst(gpa, bb_a, .add, .i64, .{ .bin = .{ .a = pa, .b = x } });
    _ = try f.addJmp(gpa, bb_a, bb_exit, &.{ra});

    const pb = try f.addBlockParam(gpa, bb_b, .i64);
    const rb = try f.appendInst(gpa, bb_b, .mul, .i64, .{ .bin = .{ .a = pb, .b = x } });
    _ = try f.addJmp(gpa, bb_b, bb_exit, &.{rb});

    const pd = try f.addBlockParam(gpa, bb_def, .i64);
    _ = try f.addJmp(gpa, bb_def, bb_exit, &.{pd});

    const out_v = try f.addBlockParam(gpa, bb_exit, .i64);
    _ = try f.addRet(gpa, bb_exit, &.{out_v});
    try verify_mod.verify(gpa, &f);
    return f;
}

/// Counted loop (`sum_{i=0}^{n-1} i`) exercising cyclic block-parameter parallel assignment.
fn buildCountedLoop(gpa: Allocator) !Func {
    var f = Func.init("diff_counted_loop", .{});
    errdefer f.deinit(gpa);
    try f.addRetType(gpa, .i64);
    const bb0 = try f.addBlock(gpa);
    const bb1 = try f.addBlock(gpa);
    const bb2 = try f.addBlock(gpa);
    const bb3 = try f.addBlock(gpa);

    const n = try f.addBlockParam(gpa, bb0, .i64);
    const c0 = try f.addIconst(gpa, bb0, .i64, 0);
    const c1 = try f.addIconst(gpa, bb0, .i64, 1);
    _ = try f.addJmp(gpa, bb0, bb1, &.{ c0, c0 });

    const idx = try f.addBlockParam(gpa, bb1, .i64);
    const acc = try f.addBlockParam(gpa, bb1, .i64);
    const cmp = try f.appendInst(gpa, bb1, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = idx, .b = n } });
    _ = try f.addBrIf(gpa, bb1, cmp, bb2, &.{}, bb3, &.{acc});

    const next_acc = try f.appendInst(gpa, bb2, .add, .i64, .{ .bin = .{ .a = acc, .b = idx } });
    const next_idx = try f.appendInst(gpa, bb2, .add, .i64, .{ .bin = .{ .a = idx, .b = c1 } });
    _ = try f.addJmp(gpa, bb2, bb1, &.{ next_idx, next_acc });

    const res = try f.addBlockParam(gpa, bb3, .i64);
    _ = try f.addRet(gpa, bb3, &.{res});
    try verify_mod.verify(gpa, &f);
    return f;
}

/// Real `gvn.run` pair #1: algebraic cancellation `(a + b) - a` -> `b`.
fn buildPairGvnAddSubCancel(gpa: Allocator) !ValidationPair {
    const build = struct {
        fn make(alloc: Allocator) !Func {
            var f = Func.init("tv_gvn_add_sub_cancel", .{});
            errdefer f.deinit(alloc);
            try f.addRetType(alloc, .i64);
            const bb0 = try f.addBlock(alloc);
            const a = try f.addBlockParam(alloc, bb0, .i64);
            const b = try f.addBlockParam(alloc, bb0, .i64);
            const sum = try f.appendInst(alloc, bb0, .add, .i64, .{ .bin = .{ .a = a, .b = b } });
            const diff = try f.appendInst(alloc, bb0, .sub, .i64, .{ .bin = .{ .a = sum, .b = a } });
            _ = try f.addRet(alloc, bb0, &.{diff});
            return f;
        }
    }.make;

    var before = try build(gpa);
    errdefer before.deinit(gpa);
    var after = try build(gpa);
    errdefer after.deinit(gpa);

    var cfg = try cfg_mod.Cfg.compute(gpa, &after);
    defer cfg.deinit(gpa);
    _ = try gvn.run(gpa, &after, &cfg);
    try verify_mod.verify(gpa, &before);
    try verify_mod.verify(gpa, &after);

    return .{
        .pair_name = "gvnAddSubCancel",
        .before = before,
        .after = after,
        .inputs = boundary_2arg,
    };
}

/// Real `gvn.run` pair #2: constant folding + bitwise identity `(x ^ x) + (6 * 7)` -> `42`.
fn buildPairGvnConstFold(gpa: Allocator) !ValidationPair {
    const build = struct {
        fn make(alloc: Allocator) !Func {
            var f = Func.init("tv_gvn_const_fold", .{});
            errdefer f.deinit(alloc);
            try f.addRetType(alloc, .i64);
            const bb0 = try f.addBlock(alloc);
            const x = try f.addBlockParam(alloc, bb0, .i64);
            const c6 = try f.addIconst(alloc, bb0, .i64, 6);
            const c7 = try f.addIconst(alloc, bb0, .i64, 7);
            const zero = try f.appendInst(alloc, bb0, .bit_xor, .i64, .{ .bin = .{ .a = x, .b = x } });
            const prod = try f.appendInst(alloc, bb0, .mul, .i64, .{ .bin = .{ .a = c6, .b = c7 } });
            const res = try f.appendInst(alloc, bb0, .add, .i64, .{ .bin = .{ .a = zero, .b = prod } });
            _ = try f.addRet(alloc, bb0, &.{res});
            return f;
        }
    }.make;

    var before = try build(gpa);
    errdefer before.deinit(gpa);
    var after = try build(gpa);
    errdefer after.deinit(gpa);

    var cfg = try cfg_mod.Cfg.compute(gpa, &after);
    defer cfg.deinit(gpa);
    _ = try gvn.run(gpa, &after, &cfg);
    try verify_mod.verify(gpa, &before);
    try verify_mod.verify(gpa, &after);

    return .{
        .pair_name = "gvnConstFold",
        .before = before,
        .after = after,
        .inputs = boundary_1arg,
    };
}

/// Real `simplify_cfg.run` pair #3: constant branch folding + dead-block elimination.
fn buildPairSimplifyCfgConstBranch(gpa: Allocator) !ValidationPair {
    const build = struct {
        fn make(alloc: Allocator) !Func {
            var f = Func.init("tv_simplify_cfg_const_br", .{});
            errdefer f.deinit(alloc);
            try f.addRetType(alloc, .i64);
            const bb0 = try f.addBlock(alloc);
            const bb_t = try f.addBlock(alloc);
            const bb_f = try f.addBlock(alloc);
            const bb_exit = try f.addBlock(alloc);

            const x = try f.addBlockParam(alloc, bb0, .i64);
            const c1 = try f.addIconst(alloc, bb0, .i1, 1);
            const k1 = try f.addIconst(alloc, bb0, .i64, 1);
            const k99 = try f.addIconst(alloc, bb0, .i64, 99);
            _ = try f.addBrIf(alloc, bb0, c1, bb_t, &.{}, bb_f, &.{});

            const vt = try f.appendInst(alloc, bb_t, .add, .i64, .{ .bin = .{ .a = x, .b = k1 } });
            _ = try f.addJmp(alloc, bb_t, bb_exit, &.{vt});

            const vf = try f.appendInst(alloc, bb_f, .add, .i64, .{ .bin = .{ .a = x, .b = k99 } });
            _ = try f.addJmp(alloc, bb_f, bb_exit, &.{vf});

            const out_v = try f.addBlockParam(alloc, bb_exit, .i64);
            _ = try f.addRet(alloc, bb_exit, &.{out_v});
            return f;
        }
    }.make;

    var before = try build(gpa);
    errdefer before.deinit(gpa);
    var after = try build(gpa);
    errdefer after.deinit(gpa);

    _ = try simplify_cfg.run(gpa, &after);
    try verify_mod.verify(gpa, &before);
    try verify_mod.verify(gpa, &after);

    return .{
        .pair_name = "simplifyCfgConstBranch",
        .before = before,
        .after = after,
        .inputs = boundary_1arg,
    };
}

/// Real `simplify_cfg.run` pair #4: value-level range check `(x >= 0x41) & (x <= 0x5A)` -> `(x - 0x41) <=u 25`.
fn buildPairSimplifyCfgRangeFold(gpa: Allocator) !ValidationPair {
    const build = struct {
        fn make(alloc: Allocator) !Func {
            var f = Func.init("tv_simplify_cfg_range_fold", .{});
            errdefer f.deinit(alloc);
            try f.addRetType(alloc, .i1);
            const bb0 = try f.addBlock(alloc);
            const x = try f.addBlockParam(alloc, bb0, .i8);
            const lo = try f.addIconst(alloc, bb0, .i8, 0x41);
            const hi = try f.addIconst(alloc, bb0, .i8, 0x5A);
            const ge = try f.appendInst(alloc, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .uge, .a = x, .b = lo } });
            const le = try f.appendInst(alloc, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ule, .a = x, .b = hi } });
            const both = try f.appendInst(alloc, bb0, .bit_and, .i1, .{ .bin = .{ .a = ge, .b = le } });
            _ = try f.addRet(alloc, bb0, &.{both});
            return f;
        }
    }.make;

    var before = try build(gpa);
    errdefer before.deinit(gpa);
    var after = try build(gpa);
    errdefer after.deinit(gpa);

    _ = try simplify_cfg.run(gpa, &after);
    try verify_mod.verify(gpa, &before);
    try verify_mod.verify(gpa, &after);

    return .{
        .pair_name = "simplifyCfgRangeFold",
        .before = before,
        .after = after,
        .inputs = boundary_1arg,
    };
}

const narrow_shift_inputs: []const []const u64 = &.{
    &.{ 0x80, 0 },
    &.{ 0x80, 1 },
    &.{ 0x80, 7 },
    &.{ 0x80, 31 },
    &.{ 0x80, 32 },
    &.{ 0x80, 33 },
    &.{ 0x80, 63 },
    &.{ 0x8000_0001, 32 },
    &.{ 0x8000_0001, 33 },
    &.{ 0x1234_5678, 63 },
};

/// Narrow-width (`i8`, `i16`, `i32`) shifts testing x86_64 `& 31` shift-count masking.
fn buildNarrowShifts(gpa: Allocator) !Func {
    var f = Func.init("diff_narrow_shifts", .{});
    errdefer f.deinit(gpa);
    try f.addRetType(gpa, .i64);
    const bb0 = try f.addBlock(gpa);
    const a = try f.addBlockParam(gpa, bb0, .i64);
    const b = try f.addBlockParam(gpa, bb0, .i64);

    const a8 = try f.appendInst(gpa, bb0, .trunc, .i8, .{ .un = .{ .a = a } });
    const b8 = try f.appendInst(gpa, bb0, .trunc, .i8, .{ .un = .{ .a = b } });
    const shl8 = try f.appendInst(gpa, bb0, .shl, .i8, .{ .bin = .{ .a = a8, .b = b8 } });
    const shru8 = try f.appendInst(gpa, bb0, .shr_u, .i8, .{ .bin = .{ .a = a8, .b = b8 } });
    const shrs8 = try f.appendInst(gpa, bb0, .shr_s, .i8, .{ .bin = .{ .a = a8, .b = b8 } });

    const a16 = try f.appendInst(gpa, bb0, .trunc, .i16, .{ .un = .{ .a = a } });
    const b16 = try f.appendInst(gpa, bb0, .trunc, .i16, .{ .un = .{ .a = b } });
    const shl16 = try f.appendInst(gpa, bb0, .shl, .i16, .{ .bin = .{ .a = a16, .b = b16 } });
    const shrs16 = try f.appendInst(gpa, bb0, .shr_s, .i16, .{ .bin = .{ .a = a16, .b = b16 } });

    const a32 = try f.appendInst(gpa, bb0, .trunc, .i32, .{ .un = .{ .a = a } });
    const b32 = try f.appendInst(gpa, bb0, .trunc, .i32, .{ .un = .{ .a = b } });
    const shl32 = try f.appendInst(gpa, bb0, .shl, .i32, .{ .bin = .{ .a = a32, .b = b32 } });
    const shru32 = try f.appendInst(gpa, bb0, .shr_u, .i32, .{ .bin = .{ .a = a32, .b = b32 } });
    const shrs32 = try f.appendInst(gpa, bb0, .shr_s, .i32, .{ .bin = .{ .a = a32, .b = b32 } });

    const z1 = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = shl8 } });
    const z2 = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = shru8 } });
    const z3 = try f.appendInst(gpa, bb0, .sext, .i64, .{ .un = .{ .a = shrs8 } });
    const z4 = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = shl16 } });
    const z5 = try f.appendInst(gpa, bb0, .sext, .i64, .{ .un = .{ .a = shrs16 } });
    const z6 = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = shl32 } });
    const z7 = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = shru32 } });
    const z8 = try f.appendInst(gpa, bb0, .sext, .i64, .{ .un = .{ .a = shrs32 } });

    const t1 = try f.appendInst(gpa, bb0, .bit_xor, .i64, .{ .bin = .{ .a = z1, .b = z2 } });
    const t2 = try f.appendInst(gpa, bb0, .bit_xor, .i64, .{ .bin = .{ .a = z3, .b = z4 } });
    const t3 = try f.appendInst(gpa, bb0, .bit_xor, .i64, .{ .bin = .{ .a = z5, .b = z6 } });
    const t4 = try f.appendInst(gpa, bb0, .bit_xor, .i64, .{ .bin = .{ .a = z7, .b = z8 } });
    const m1 = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = t1, .b = t2 } });
    const m2 = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = t3, .b = t4 } });
    const res = try f.appendInst(gpa, bb0, .bit_xor, .i64, .{ .bin = .{ .a = m1, .b = m2 } });
    _ = try f.addRet(gpa, bb0, &.{res});
    try verify_mod.verify(gpa, &f);
    return f;
}

/// Builds the full suite of standalone differential functions and real pass pairs.
pub const Suite = struct {
    entries: std.ArrayListUnmanaged(DiffEntry) = .empty,
    pairs: std.ArrayListUnmanaged(ValidationPair) = .empty,

    pub fn build(gpa: Allocator) !Suite {
        var s: Suite = .{};
        errdefer s.deinit(gpa);

        try s.entries.append(gpa, .{ .lean_name = "diffAlu64", .func = try buildAlu64(gpa), .inputs = boundary_2arg });
        try s.entries.append(gpa, .{ .lean_name = "diffDivRemTrap", .func = try buildDivRemTrap(gpa), .inputs = boundary_2arg });
        try s.entries.append(gpa, .{ .lean_name = "diffShiftsBitops", .func = try buildShiftsBitops(gpa), .inputs = boundary_2arg });
        try s.entries.append(gpa, .{ .lean_name = "diffNarrowShifts", .func = try buildNarrowShifts(gpa), .inputs = narrow_shift_inputs });
        try s.entries.append(gpa, .{ .lean_name = "diffCastsBswap32", .func = try buildCastsBswap32(gpa), .inputs = boundary_1arg });
        try s.entries.append(gpa, .{ .lean_name = "diffIcmpSelect", .func = try buildIcmpSelect(gpa), .inputs = boundary_2arg });
        try s.entries.append(gpa, .{ .lean_name = "diffBitmaskBrIf", .func = try buildBitmaskBrIf(gpa), .inputs = boundary_1arg });
        try s.entries.append(gpa, .{ .lean_name = "diffBrTableSwitch", .func = try buildBrTableSwitch(gpa), .inputs = switch_inputs });
        try s.entries.append(gpa, .{ .lean_name = "diffCountedLoop", .func = try buildCountedLoop(gpa), .inputs = loop_inputs });

        try s.pairs.append(gpa, try buildPairGvnAddSubCancel(gpa));
        try s.pairs.append(gpa, try buildPairGvnConstFold(gpa));
        try s.pairs.append(gpa, try buildPairSimplifyCfgConstBranch(gpa));
        try s.pairs.append(gpa, try buildPairSimplifyCfgRangeFold(gpa));

        return s;
    }

    pub fn deinit(self: *Suite, gpa: Allocator) void {
        for (self.entries.items) |*e| e.func.deinit(gpa);
        self.entries.deinit(gpa);
        for (self.pairs.items) |*p| {
            p.before.deinit(gpa);
            p.after.deinit(gpa);
        }
        self.pairs.deinit(gpa);
    }
};

fn writeLeanExpected(w: *std.Io.Writer, res: eval.EvalResult) !void {
    switch (res) {
        .ok => |v| try w.print(".ok 0x{x}#64", .{v}),
        .trapped => try w.writeAll(".trapped"),
        .out_of_fuel => try w.writeAll(".outOfFuel"),
    }
}

fn writeLeanArgs(w: *std.Io.Writer, args: []const u64) !void {
    try w.writeByte('[');
    for (args, 0..) |a, i| {
        if (i > 0) try w.writeAll(", ");
        try w.print("0x{x}#64", .{a});
    }
    try w.writeByte(']');
}

/// Generates the Lean 4 differential test harness checking every `(func, input)`
/// pair against `eval.evalSsaFuncWithFuel(..., 256)`. Returns total case count.
pub fn generateDiffHarness(gpa: Allocator, suite: *const Suite) !struct { src: []u8, total_cases: usize, total_funcs: usize } {
    var out = std.Io.Writer.Allocating.init(gpa);
    errdefer out.deinit();
    const w = &out.writer;

    try w.writeAll(
        \\import ZestProofs.SsaIr
        \\open ZestProofs.SsaIr
        \\
        \\
    );

    var total_funcs: usize = 0;
    for (suite.entries.items) |*e| {
        try export_lean.exportFunc(w, e.lean_name, &e.func);
        try w.writeByte('\n');
        total_funcs += 1;
    }
    for (suite.pairs.items) |*p| {
        try export_lean.exportTranslationValidationPair(w, p.pair_name, &p.before, &p.after);
        try w.writeByte('\n');
        total_funcs += 2;
    }

    try w.writeAll(
        \\def checkCase (label : String) (f : Func) (args : List (BitVec 64)) (expected : EvalResult) : IO Unit := do
        \\  let actual := evalFunc f args 256
        \\  if actual != expected then
        \\    IO.eprintln s!"DIFF MISMATCH [{label}]: args={repr args} expected={repr expected} actual={repr actual}"
        \\    IO.Process.exit 1
        \\
        \\def main : IO Unit := do
        \\
    );

    var total_cases: usize = 0;
    for (suite.entries.items) |*e| {
        for (e.inputs, 0..) |inp, ci| {
            const expected = eval.evalSsaFuncWithFuel(&e.func, inp, 256);
            try w.print("  checkCase \"{s}#{d}\" {s} ", .{ e.lean_name, ci, e.lean_name });
            try writeLeanArgs(w, inp);
            try w.writeAll(" (");
            try writeLeanExpected(w, expected);
            try w.writeAll(")\n");
            total_cases += 1;
        }
    }
    for (suite.pairs.items) |*p| {
        for (p.inputs, 0..) |inp, ci| {
            const exp_b = eval.evalSsaFuncWithFuel(&p.before, inp, 256);
            const exp_a = eval.evalSsaFuncWithFuel(&p.after, inp, 256);
            if (!exp_b.eql(exp_a)) return error.ZigPassMismatch;

            try w.print("  checkCase \"{s}_before#{d}\" {s}_before ", .{ p.pair_name, ci, p.pair_name });
            try writeLeanArgs(w, inp);
            try w.writeAll(" (");
            try writeLeanExpected(w, exp_b);
            try w.writeAll(")\n");

            try w.print("  checkCase \"{s}_after#{d}\" {s}_after ", .{ p.pair_name, ci, p.pair_name });
            try writeLeanArgs(w, inp);
            try w.writeAll(" (");
            try writeLeanExpected(w, exp_a);
            try w.writeAll(")\n");
            total_cases += 2;
        }
    }

    try w.print("  IO.println \"LEAN_DIFF_PASS cases={d} funcs={d}\"\n", .{ total_cases, total_funcs });

    return .{
        .src = try out.toOwnedSlice(),
        .total_cases = total_cases,
        .total_funcs = total_funcs,
    };
}

/// Resolves the `lake` executable path, checking `$HOME/.elan/bin/lake` as a fallback.
fn resolveLakeBin(arena: Allocator, io: Io, env_map: *const std.process.Environ.Map) []const u8 {
    if (env_map.get("HOME")) |home| {
        const candidate = std.fmt.allocPrint(arena, "{s}/.elan/bin/lake", .{home}) catch return "lake";
        if (Dir.cwd().statFile(io, candidate, .{})) |_| {
            return candidate;
        } else |_| {}
    }
    return "lake";
}

/// Parsed CLI options for `diff_lean`.
pub const CliConfig = struct {
    proofs_dir: []const u8 = "proofs/lean4",
    work_dir: []const u8 = "/home/phil/scratch/zest-work/lean-diff",
    dump_validation: ?[]const u8 = null,
};

/// Parses CLI arguments fail-closed, rejecting unknown flags or missing values.
pub fn parseArgs(args: []const []const u8) error{ UnknownFlag, MissingFlagValue }!CliConfig {
    var cfg: CliConfig = .{};
    var i: usize = 1;
    while (i < args.len) : (i += 1) {
        if (std.mem.eql(u8, args[i], "--proofs-dir")) {
            if (i + 1 >= args.len) return error.MissingFlagValue;
            i += 1;
            cfg.proofs_dir = args[i];
        } else if (std.mem.eql(u8, args[i], "--work-dir")) {
            if (i + 1 >= args.len) return error.MissingFlagValue;
            i += 1;
            cfg.work_dir = args[i];
        } else if (std.mem.eql(u8, args[i], "--dump-validation")) {
            if (i + 1 >= args.len) return error.MissingFlagValue;
            i += 1;
            cfg.dump_validation = args[i];
        } else {
            return error.UnknownFlag;
        }
    }
    return cfg;
}

pub fn main(init: std.process.Init) !void {
    const arena = init.arena.allocator();
    const io = init.io;
    const args = try init.minimal.args.toSlice(arena);

    const cfg = parseArgs(args) catch |err| {
        std.log.err("invalid arguments ({s}): usage: diff_lean [--proofs-dir <dir>] [--work-dir <dir>] [--dump-validation <out.lean>]", .{@errorName(err)});
        std.process.exit(1);
    };

    var suite = try Suite.build(arena);
    defer suite.deinit(arena);

    if (cfg.dump_validation) |out_path| {
        var buf = std.Io.Writer.Allocating.init(arena);
        defer buf.deinit();
        for (suite.pairs.items) |*p| {
            try export_lean.exportTranslationValidationPair(&buf.writer, p.pair_name, &p.before, &p.after);
            try buf.writer.writeByte('\n');
        }
        try Dir.cwd().writeFile(io, .{ .sub_path = out_path, .data = buf.written() });
        return;
    }

    const gen = try generateDiffHarness(arena, &suite);
    try Dir.cwd().createDirPath(io, cfg.work_dir);
    // Resolve work_dir to an absolute path so `lake env lean` (which runs with cwd = proofs_dir) finds the harness.
    const abs_work_dir = try Dir.cwd().realPathFileAlloc(io, cfg.work_dir, arena);
    const harness_path = try std.fmt.allocPrint(arena, "{s}/DiffHarness.lean", .{abs_work_dir});
    try Dir.cwd().writeFile(io, .{ .sub_path = harness_path, .data = gen.src });

    const lake_bin = resolveLakeBin(arena, io, init.environ_map);
    const res = try std.process.run(arena, io, .{
        .argv = &.{ lake_bin, "env", "lean", "--run", harness_path },
        .cwd = .{ .path = cfg.proofs_dir },
        .environ_map = init.environ_map,
    });
    switch (res.term) {
        .exited => |code| {
            if (code != 0 or std.mem.indexOf(u8, res.stdout, "LEAN_DIFF_PASS") == null) {
                std.log.err("Lean differential harness failed (exit {d}):\n{s}\n{s}", .{ code, res.stdout, res.stderr });
                std.process.exit(1);
            }
        },
        else => {
            std.log.err("Lean differential harness crashed:\n{s}", .{res.stderr});
            std.process.exit(1);
        },
    }

    var stdout_buf: [256]u8 = undefined;
    var stdout_w = Io.File.stdout().writer(io, &stdout_buf);
    try stdout_w.interface.print("DIFF_OK cases={d} funcs={d}\n", .{ gen.total_cases, gen.total_funcs });
    try stdout_w.interface.flush();
}

// ---------------------------------------------------------------------------
// Unit Tests
// ---------------------------------------------------------------------------

const testing = std.testing;

test "diff_lean: builds full suite (including narrow shifts), verifies pass equivalence, and generates harness with zero leaks" {
    const gpa = testing.allocator;
    var suite = try Suite.build(gpa);
    defer suite.deinit(gpa);

    try testing.expectEqual(@as(usize, 9), suite.entries.items.len);
    try testing.expectEqual(@as(usize, 4), suite.pairs.items.len);

    const gen = try generateDiffHarness(gpa, &suite);
    defer gpa.free(gen.src);

    try testing.expect(gen.total_cases >= 230);
    try testing.expectEqual(@as(usize, 17), gen.total_funcs);
    try testing.expect(std.mem.indexOf(u8, gen.src, "def diffNarrowShifts") != null);
    try testing.expect(std.mem.indexOf(u8, gen.src, "def gvnAddSubCancel_before") != null);
    try testing.expect(std.mem.indexOf(u8, gen.src, "def simplifyCfgRangeFold_after") != null);
}

test "diff_lean: parseArgs rejects unknown flags and missing flag values" {
    try testing.expectError(error.UnknownFlag, parseArgs(&.{ "diff_lean", "--bogus" }));
    try testing.expectError(error.MissingFlagValue, parseArgs(&.{ "diff_lean", "--proofs-dir" }));
    try testing.expectError(error.MissingFlagValue, parseArgs(&.{ "diff_lean", "--work-dir" }));
    const ok = try parseArgs(&.{ "diff_lean", "--proofs-dir", "p", "--work-dir", "w" });
    try testing.expectEqualStrings("p", ok.proofs_dir);
    try testing.expectEqualStrings("w", ok.work_dir);
}
