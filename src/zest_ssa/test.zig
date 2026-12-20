//! Fast standalone unit tests for ZestSSA (M1: IR/CFG/Verify/Print, M3: Mach/RegAlloc).

const std = @import("std");
const testing = std.testing;

const ir = @import("ir.zig");
const cfg_mod = @import("cfg.zig");
const verify_mod = @import("verify.zig");
const print_mod = @import("print.zig");
const mem2reg = @import("mem2reg.zig");
const simplify_cfg = @import("simplify_cfg.zig");
const gvn = @import("gvn.zig");
const range = @import("range.zig");
const licm = @import("licm.zig");
const vec_loop = @import("vec_loop.zig");
const schedule = @import("schedule.zig");
const mach = @import("mach.zig");
const mach_licm = @import("mach_licm.zig");
const regalloc = @import("regalloc.zig");
const stack_budget = @import("stack_budget.zig");
const func_cache = @import("func_cache.zig");
const eval_mod = @import("eval.zig");
const export_lean = @import("export_lean.zig");
const frame_layout = @import("arch/x86_64/frame_layout.zig");
const a64_target = @import("arch/aarch64/target.zig");
const a64_frame_layout = @import("arch/aarch64/frame_layout.zig");
const a64_isel = @import("arch/aarch64/isel.zig");
const gpu_uniformity = @import("gpu_uniformity.zig");
const gpu_cfg_norm = @import("gpu_cfg_norm.zig");

test {
    testing.refAllDecls(stack_budget);
    testing.refAllDecls(func_cache);
    testing.refAllDecls(eval_mod);
    testing.refAllDecls(export_lean);
    testing.refAllDecls(gpu_uniformity);
    testing.refAllDecls(gpu_cfg_norm);
}

const Func = ir.Func;
const Cfg = cfg_mod.Cfg;
const TargetConfig = ir.TargetConfig;
const MemFlags = ir.MemFlags;

test "M1: TargetConfig, ScalarType, ICmpCond/FCmpCond, and MemFlags" {
    const t64: TargetConfig = .{ .ptr_bits = 64, .endian = .little };
    const t32: TargetConfig = .{ .ptr_bits = 32, .endian = .big };

    try testing.expectEqual(@as(u32, 8), t64.ptrBytes());
    try testing.expectEqual(ir.ScalarType.i64, t64.ptrIntType());
    try testing.expectEqual(@as(u32, 4), t32.ptrBytes());
    try testing.expectEqual(ir.ScalarType.i32, t32.ptrIntType());

    try testing.expectEqual(@as(u16, 64), ir.ScalarType.ptr.bitSize(t64));
    try testing.expectEqual(@as(u16, 32), ir.ScalarType.ptr.bitSize(t32));
    try testing.expectEqual(@as(u32, 16), ir.ScalarType.i128.byteSize(t64));
    try testing.expectEqual(@as(u32, 32), ir.ScalarType.v256.byteSize(t64));

    for (std.meta.tags(ir.ICmpCond)) |c| {
        try testing.expectEqual(c, c.invert().invert());
        try testing.expectEqual(c, c.swap().swap());
    }
    for (std.meta.tags(ir.FCmpCond)) |c| {
        try testing.expectEqual(c, c.invert().invert());
        try testing.expectEqual(c, c.swap().swap());
    }

    const mf = MemFlags.fromAlign(16);
    try testing.expectEqual(@as(u32, 16), mf.alignment());
    try testing.expect(!mf.is_volatile);
}

test "M1: sum_loop IR construction, verification, CFG/DomTree/LoopInfo, and printer" {
    const gpa = testing.allocator;
    var f = Func.init("sum_loop", .{ .ptr_bits = 64, .endian = .little });
    defer f.deinit(gpa);
    try f.addRetType(gpa, .i64);
    const ss0 = try f.addSlot(gpa, .{ .size = 16, .alignment = 8 });

    const bb0 = try f.addBlock(gpa);
    const bb1 = try f.addBlock(gpa);
    const bb2 = try f.addBlock(gpa);
    const bb3 = try f.addBlock(gpa);

    // bb0(v0: ptr, v1: i64):
    const p_base = try f.addBlockParam(gpa, bb0, .ptr);
    const p_len = try f.addBlockParam(gpa, bb0, .i64);
    const c0 = try f.addIconst(gpa, bb0, .i64, 0);
    const c8 = try f.addIconst(gpa, bb0, .i64, 8);
    const c1 = try f.addIconst(gpa, bb0, .i64, 1);
    const saddr = try f.appendInst(gpa, bb0, .stack_addr, .ptr, .{ .slot_off = .{ .slot = ss0, .off = 0 } });
    _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = saddr, .val = c0, .off = 0, .flags = MemFlags.fromAlign(8) } });
    _ = try f.addJmp(gpa, bb0, bb1, &.{ c0, c0 });

    // bb1(idx: i64, acc: i64):
    const idx = try f.addBlockParam(gpa, bb1, .i64);
    const acc = try f.addBlockParam(gpa, bb1, .i64);
    const cmp = try f.appendInst(gpa, bb1, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = idx, .b = p_len } });
    _ = try f.addBrIf(gpa, bb1, cmp, bb2, &.{}, bb3, &.{acc});

    // bb2:
    const byte_off = try f.appendInst(gpa, bb2, .mul, .i64, .{ .bin = .{ .a = idx, .b = c8 } });
    const elem_ptr = try f.appendInst(gpa, bb2, .ptr_add, .ptr, .{ .bin = .{ .a = p_base, .b = byte_off } });
    const elem = try f.appendInst(gpa, bb2, .load, .i64, .{ .load = .{ .ptr = elem_ptr, .off = 0, .flags = MemFlags.fromAlign(8) } });
    const next_acc = try f.appendInst(gpa, bb2, .add, .i64, .{ .bin = .{ .a = acc, .b = elem } });
    const next_idx = try f.appendInst(gpa, bb2, .add, .i64, .{ .bin = .{ .a = idx, .b = c1 } });
    _ = try f.addJmp(gpa, bb2, bb1, &.{ next_idx, next_acc });

    // bb3(result: i64):
    const result = try f.addBlockParam(gpa, bb3, .i64);
    _ = try f.addRet(gpa, bb3, &.{result});

    try verify_mod.verify(gpa, &f);

    var cfg = try Cfg.compute(gpa, &f);
    defer cfg.deinit(gpa);

    try testing.expect(!cfg.is_irreducible);
    try testing.expectEqual(@as(usize, 4), cfg.rpo.len);
    try testing.expectEqual(bb0, cfg.rpo[0]);
    try testing.expectEqual(bb1, cfg.rpo[1]);

    // Dominators: bb0 -> bb1 -> {bb2, bb3}
    try testing.expectEqual(ir.BlockId.none, cfg.idom[bb0.index()]);
    try testing.expectEqual(bb0, cfg.idom[bb1.index()]);
    try testing.expectEqual(bb1, cfg.idom[bb2.index()]);
    try testing.expectEqual(bb1, cfg.idom[bb3.index()]);
    try testing.expect(cfg.dominates(bb0, bb2));
    try testing.expect(cfg.strictlyDominates(bb1, bb3));
    try testing.expect(!cfg.dominates(bb2, bb3));
    try testing.expect(!cfg.dominates(bb3, bb2));

    // LoopInfo: single natural loop {bb1, bb2} with header bb1, latch bb2
    try testing.expectEqual(@as(usize, 1), cfg.loops.len);
    try testing.expectEqual(bb1, cfg.loops[0].header);
    try testing.expectEqual(cfg_mod.LoopId.none, cfg.loops[0].parent);
    try testing.expectEqual(@as(u32, 1), cfg.loops[0].depth);
    try testing.expectEqual(@as(u32, 0), cfg.loop_depth[bb0.index()]);
    try testing.expectEqual(@as(u32, 1), cfg.loop_depth[bb1.index()]);
    try testing.expectEqual(@as(u32, 1), cfg.loop_depth[bb2.index()]);
    try testing.expectEqual(@as(u32, 0), cfg.loop_depth[bb3.index()]);
    try testing.expectEqual(@as(usize, 2), cfg.loopBlocks(cfg_mod.LoopId.fromIndex(0)).len);
    try testing.expectEqual(@as(usize, 1), cfg.loopLatches(cfg_mod.LoopId.fromIndex(0)).len);

    // Printer smoke check
    var out = std.Io.Writer.Allocating.init(gpa);
    defer out.deinit();
    try print_mod.writeFunc(&out.writer, &f, &cfg);
    const text = out.written();
    try testing.expect(std.mem.indexOf(u8, text, "fn @sum_loop") != null);
    try testing.expect(std.mem.indexOf(u8, text, "loop_depth=1") != null);
    try testing.expect(std.mem.indexOf(u8, text, "ss0: size=16 align=8") != null);
}

test "M1: nested loops, multi-latch header, diamond, br_table, and unreachable block" {
    const gpa = testing.allocator;
    var f = Func.init("nested_and_switch", .{ .ptr_bits = 64, .endian = .little });
    defer f.deinit(gpa);
    try f.addRetType(gpa, .i32);

    const bb0 = try f.addBlock(gpa); // entry
    const bb1 = try f.addBlock(gpa); // outer header (2 latches: bb4, bb5)
    const bb2 = try f.addBlock(gpa); // inner header
    const bb3 = try f.addBlock(gpa); // inner body
    const bb4 = try f.addBlock(gpa); // outer latch A
    const bb5 = try f.addBlock(gpa); // outer latch B
    const bb6 = try f.addBlock(gpa); // exit
    const bb7 = try f.addBlock(gpa); // unreachable block

    const x = try f.addBlockParam(gpa, bb0, .i32);
    const c0 = try f.addIconst(gpa, bb0, .i32, 0);
    const c1 = try f.addIconst(gpa, bb0, .i32, 1);
    _ = try f.addJmp(gpa, bb0, bb1, &.{x});

    // bb1 (outer header)
    const oi = try f.addBlockParam(gpa, bb1, .i32);
    const ocmp = try f.appendInst(gpa, bb1, .icmp, .i1, .{ .icmp = .{ .cond = .sgt, .a = oi, .b = c0 } });
    _ = try f.addBrIf(gpa, bb1, ocmp, bb2, &.{oi}, bb6, &.{oi});

    // bb2 (inner header)
    const ii = try f.addBlockParam(gpa, bb2, .i32);
    const icmp = try f.appendInst(gpa, bb2, .icmp, .i1, .{ .icmp = .{ .cond = .sgt, .a = ii, .b = c0 } });
    _ = try f.addBrIf(gpa, bb2, icmp, bb3, &.{}, bb4, &.{});

    // bb3 (inner body) -> br_table to bb2 (inner latch), bb4, or bb5 (second outer latch)
    const ii_next = try f.appendInst(gpa, bb3, .sub, .i32, .{ .bin = .{ .a = ii, .b = c1 } });
    _ = try f.addBrTable(gpa, bb3, ii_next, bb2, &.{ii_next}, &.{
        .{ .lo = 0, .hi = 0, .target = bb4, .args = &.{} },
        .{ .lo = 1, .hi = 3, .target = bb5, .args = &.{} },
    });

    // bb4 -> bb1 (latch A)
    const oi_a = try f.appendInst(gpa, bb4, .sub, .i32, .{ .bin = .{ .a = oi, .b = c1 } });
    _ = try f.addJmp(gpa, bb4, bb1, &.{oi_a});

    // bb5 -> bb1 (latch B)
    const oi_b = try f.appendInst(gpa, bb5, .sub, .i32, .{ .bin = .{ .a = oi, .b = c1 } });
    _ = try f.addJmp(gpa, bb5, bb1, &.{oi_b});

    // bb6 (exit)
    const out_v = try f.addBlockParam(gpa, bb6, .i32);
    _ = try f.addRet(gpa, bb6, &.{out_v});

    // bb7 (unreachable)
    _ = try f.appendInst(gpa, bb7, .trap, .void, .{ .none = {} });

    try verify_mod.verify(gpa, &f);

    var cfg = try Cfg.compute(gpa, &f);
    defer cfg.deinit(gpa);

    try testing.expect(!cfg.is_irreducible);
    try testing.expect(!cfg.isReachable(bb7));
    try testing.expectEqual(@as(usize, 7), cfg.rpo.len);
    try testing.expectEqual(@as(usize, 2), cfg.loops.len);

    // Outer loop (bb1) encloses inner loop (bb2)
    try testing.expectEqual(bb1, cfg.loops[0].header);
    try testing.expectEqual(@as(u32, 1), cfg.loops[0].depth);
    try testing.expectEqual(@as(usize, 2), cfg.loopLatches(cfg_mod.LoopId.fromIndex(0)).len);
    try testing.expectEqual(bb2, cfg.loops[1].header);
    try testing.expectEqual(cfg_mod.LoopId.fromIndex(0), cfg.loops[1].parent);
    try testing.expectEqual(@as(u32, 2), cfg.loops[1].depth);

    try testing.expectEqual(@as(u32, 1), cfg.loop_depth[bb1.index()]);
    try testing.expectEqual(@as(u32, 2), cfg.loop_depth[bb2.index()]);
    try testing.expectEqual(@as(u32, 2), cfg.loop_depth[bb3.index()]);
    try testing.expectEqual(@as(u32, 1), cfg.loop_depth[bb4.index()]);
    try testing.expectEqual(@as(u32, 1), cfg.loop_depth[bb5.index()]);
    try testing.expectEqual(@as(u32, 0), cfg.loop_depth[bb6.index()]);
}

test "M1: irreducible 2-entry loop detected accurately" {
    const gpa = testing.allocator;
    var f = Func.init("irreducible", .{ .ptr_bits = 64, .endian = .little });
    defer f.deinit(gpa);

    const bb0 = try f.addBlock(gpa);
    const bb1 = try f.addBlock(gpa);
    const bb2 = try f.addBlock(gpa);
    const bb3 = try f.addBlock(gpa);

    const cond = try f.addBlockParam(gpa, bb0, .i1);
    _ = try f.addBrIf(gpa, bb0, cond, bb1, &.{}, bb2, &.{});
    _ = try f.addJmp(gpa, bb1, bb2, &.{});
    _ = try f.addBrIf(gpa, bb2, cond, bb1, &.{}, bb3, &.{});
    _ = try f.addRet(gpa, bb3, &.{});

    try verify_mod.verify(gpa, &f);

    var cfg = try Cfg.compute(gpa, &f);
    defer cfg.deinit(gpa);

    try testing.expect(cfg.is_irreducible);
    try testing.expectEqual(bb0, cfg.idom[bb1.index()]);
    try testing.expectEqual(bb0, cfg.idom[bb2.index()]);
    try testing.expectEqual(bb2, cfg.idom[bb3.index()]);
    try testing.expectEqual(@as(usize, 0), cfg.loops.len);
}

test "M1: verifier rejects malformed IR (all negative invariants)" {
    const gpa = testing.allocator;

    // 1. Empty function
    {
        var f = Func.init("empty", .{});
        defer f.deinit(gpa);
        try testing.expectError(error.EmptyFunction, verify_mod.verify(gpa, &f));
    }

    // 2. Entry block with predecessor
    {
        var f = Func.init("entry_pred", .{});
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        _ = try f.addJmp(gpa, bb0, bb0, &.{});
        try testing.expectError(error.EntryBlockHasPredecessor, verify_mod.verify(gpa, &f));
    }

    // 3. Missing terminator
    {
        var f = Func.init("no_term", .{});
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        _ = try f.addIconst(gpa, bb0, .i64, 1);
        try testing.expectError(error.MissingTerminator, verify_mod.verify(gpa, &f));
    }

    // 4. Mid-block terminator
    {
        var f = Func.init("mid_term", .{});
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        _ = try f.addRet(gpa, bb0, &.{});
        _ = try f.addRet(gpa, bb0, &.{});
        try testing.expectError(error.MidBlockTerminator, verify_mod.verify(gpa, &f));
    }

    // 5. Block arg count mismatch
    {
        var f = Func.init("arg_count", .{});
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const bb1 = try f.addBlock(gpa);
        _ = try f.addBlockParam(gpa, bb1, .i64);
        _ = try f.addJmp(gpa, bb0, bb1, &.{});
        _ = try f.addRet(gpa, bb1, &.{});
        try testing.expectError(error.BlockArgCountMismatch, verify_mod.verify(gpa, &f));
    }

    // 6. Block arg type mismatch
    {
        var f = Func.init("arg_type", .{});
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const bb1 = try f.addBlock(gpa);
        const c = try f.addIconst(gpa, bb0, .i32, 7);
        _ = try f.addBlockParam(gpa, bb1, .i64);
        _ = try f.addJmp(gpa, bb0, bb1, &.{c});
        _ = try f.addRet(gpa, bb1, &.{});
        try testing.expectError(error.BlockArgTypeMismatch, verify_mod.verify(gpa, &f));
    }

    // 7. Non-dominating cross-block use (sibling branch)
    {
        var f = Func.init("non_dom", .{});
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const bb1 = try f.addBlock(gpa);
        const bb2 = try f.addBlock(gpa);
        const cond = try f.addBlockParam(gpa, bb0, .i1);
        _ = try f.addBrIf(gpa, bb0, cond, bb1, &.{}, bb2, &.{});
        const v_only_in_bb1 = try f.addIconst(gpa, bb1, .i64, 42);
        _ = try f.addRet(gpa, bb1, &.{v_only_in_bb1});
        _ = try f.addRet(gpa, bb2, &.{v_only_in_bb1}); // illegal: bb1 does not dominate bb2!
        try testing.expectError(error.UseDoesNotDominate, verify_mod.verify(gpa, &f));
    }

    // 8. Same-block use-before-def
    {
        var f = Func.init("use_before_def", .{});
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const c1 = try f.addIconst(gpa, bb0, .i64, 1);
        const sum = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = c1, .b = c1 } });
        // Swap order in bb0 so `sum` precedes `c1`!
        f.blocks.items[0].insts.items[0] = sum;
        f.blocks.items[0].insts.items[1] = c1;
        _ = try f.addRet(gpa, bb0, &.{});
        try testing.expectError(error.UseDoesNotDominate, verify_mod.verify(gpa, &f));
    }

    // 9. Target-aware type mismatch: ptr_add with i64 offset on 32-bit target
    {
        var f = Func.init("ptr_add_32", .{ .ptr_bits = 32, .endian = .little });
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const off64 = try f.addIconst(gpa, bb0, .i64, 4);
        _ = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = p, .b = off64 } });
        _ = try f.addRet(gpa, bb0, &.{});
        try testing.expectError(error.TypeMismatch, verify_mod.verify(gpa, &f));
    }

    // 10. Invalid zext (narrowing), invalid SlotId, invalid switch range, ret arity mismatch
    {
        var f = Func.init("bad_zext", .{});
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const a = try f.addIconst(gpa, bb0, .i64, 1);
        _ = try f.appendInst(gpa, bb0, .zext, .i32, .{ .un = .{ .a = a } });
        _ = try f.addRet(gpa, bb0, &.{});
        try testing.expectError(error.TypeMismatch, verify_mod.verify(gpa, &f));
    }
    {
        var f = Func.init("bad_slot", .{});
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        _ = try f.appendInst(gpa, bb0, .stack_addr, .ptr, .{ .slot_off = .{ .slot = ir.SlotId.fromIndex(0), .off = 0 } });
        _ = try f.addRet(gpa, bb0, &.{});
        try testing.expectError(error.InvalidSlotRef, verify_mod.verify(gpa, &f));
    }
    {
        var f = Func.init("bad_switch", .{});
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const bb1 = try f.addBlock(gpa);
        const k = try f.addBlockParam(gpa, bb0, .i32);
        _ = try f.addBrTable(gpa, bb0, k, bb1, &.{}, &.{
            .{ .lo = 5, .hi = 2, .target = bb1, .args = &.{} },
        });
        _ = try f.addRet(gpa, bb1, &.{});
        try testing.expectError(error.InvalidSwitchCaseRange, verify_mod.verify(gpa, &f));
    }
    {
        var f = Func.init("bad_ret", .{});
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        _ = try f.addRet(gpa, bb0, &.{});
        try testing.expectError(error.RetArityMismatch, verify_mod.verify(gpa, &f));
    }
}

test "M1: adversarial review regressions (unreachable verify, br_table bounds/overlap, bitcast/atomic/target, print)" {
    const gpa = testing.allocator;

    // Finding 1a: unreachable block jumping to entry block bb0 must fail EntryBlockHasPredecessor.
    {
        var f = Func.init("unreach_entry_pred", .{});
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const bb1 = try f.addBlock(gpa);
        _ = try f.addRet(gpa, bb0, &.{});
        _ = try f.addJmp(gpa, bb1, bb0, &.{});
        try testing.expectError(error.EntryBlockHasPredecessor, verify_mod.verify(gpa, &f));
    }

    // Finding 1b: unreachable block with invalid operand ref / bad slot / bad types must fail verify.
    {
        var f = Func.init("unreach_bad_op", .{});
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const bb1 = try f.addBlock(gpa);
        _ = try f.addRet(gpa, bb0, &.{});
        _ = try f.appendInst(gpa, bb1, .add, .i64, .{ .bin = .{ .a = .none, .b = .none } });
        _ = try f.addRet(gpa, bb1, &.{});
        try testing.expectError(error.InvalidInstRef, verify_mod.verify(gpa, &f));
    }
    {
        var f = Func.init("unreach_bad_slot", .{});
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const bb1 = try f.addBlock(gpa);
        _ = try f.addRet(gpa, bb0, &.{});
        _ = try f.appendInst(gpa, bb1, .stack_addr, .ptr, .{
            .slot_off = .{ .slot = ir.SlotId.fromIndex(99), .off = 0 },
        });
        _ = try f.addRet(gpa, bb1, &.{});
        try testing.expectError(error.InvalidSlotRef, verify_mod.verify(gpa, &f));
    }

    // Finding 2 & 3: negative load/store offset prints `[v0-8]`, 0-case br_table has no leading comma,
    // and printer safely formats `.none` IDs without panicking.
    {
        var f = Func.init("print_edges", .{});
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const bb1 = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const k = try f.addBlockParam(gpa, bb0, .i32);
        const v = try f.appendInst(gpa, bb0, .load, .i64, .{
            .load = .{ .ptr = p, .off = -8, .flags = MemFlags.fromAlign(8) },
        });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{
            .store = .{ .ptr = p, .val = v, .off = -16, .flags = MemFlags.fromAlign(8) },
        });
        _ = try f.addBrTable(gpa, bb0, k, bb1, &.{}, &.{});
        _ = try f.addRet(gpa, bb1, &.{});
        try verify_mod.verify(gpa, &f);

        var out = std.Io.Writer.Allocating.init(gpa);
        defer out.deinit();
        try print_mod.writeFunc(&out.writer, &f, null);
        const text = out.written();
        try testing.expect(std.mem.indexOf(u8, text, "[v0-8]") != null);
        try testing.expect(std.mem.indexOf(u8, text, "[v0-16]") != null);
        try testing.expect(std.mem.indexOf(u8, text, "+-") == null);
        try testing.expect(std.mem.indexOf(u8, text, "[_=>bb1()]") != null);
    }
    {
        var f = Func.init("print_none_safe", .{});
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        _ = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = .none, .b = .none } });
        _ = try f.addRet(gpa, bb0, &.{});
        var out = std.Io.Writer.Allocating.init(gpa);
        defer out.deinit();
        try print_mod.writeFunc(&out.writer, &f, null);
        try testing.expect(std.mem.indexOf(u8, out.written(), "v_none") != null);
    }

    // Finding 4: br_table out-of-range for i8, i128 discriminant, and overlapping cases.
    {
        var f = Func.init("switch_oob", .{});
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const bb1 = try f.addBlock(gpa);
        const k = try f.addBlockParam(gpa, bb0, .i8);
        _ = try f.addBrTable(gpa, bb0, k, bb1, &.{}, &.{
            .{ .lo = 0, .hi = 300, .target = bb1, .args = &.{} },
        });
        _ = try f.addRet(gpa, bb1, &.{});
        try testing.expectError(error.InvalidSwitchCaseRange, verify_mod.verify(gpa, &f));
    }
    {
        var f = Func.init("switch_i128", .{});
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const bb1 = try f.addBlock(gpa);
        const k = try f.addBlockParam(gpa, bb0, .i128);
        _ = try f.addBrTable(gpa, bb0, k, bb1, &.{}, &.{});
        _ = try f.addRet(gpa, bb1, &.{});
        try testing.expectError(error.TypeMismatch, verify_mod.verify(gpa, &f));
    }
    {
        var f = Func.init("switch_overlap", .{});
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const bb1 = try f.addBlock(gpa);
        const k = try f.addBlockParam(gpa, bb0, .i32);
        _ = try f.addBrTable(gpa, bb0, k, bb1, &.{}, &.{
            .{ .lo = 0, .hi = 5, .target = bb1, .args = &.{} },
            .{ .lo = 3, .hi = 8, .target = bb1, .args = &.{} },
        });
        _ = try f.addRet(gpa, bb1, &.{});
        try testing.expectError(error.InvalidSwitchCaseRange, verify_mod.verify(gpa, &f));
    }

    // Finding 5: bitcast ptr, same-type float_cast, invalid atomics, invalid slot alignment.
    {
        var f = Func.init("bitcast_ptr", .{});
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        _ = try f.appendInst(gpa, bb0, .bitcast, .i64, .{ .un = .{ .a = p } });
        _ = try f.addRet(gpa, bb0, &.{});
        try testing.expectError(error.TypeMismatch, verify_mod.verify(gpa, &f));
    }
    {
        var f = Func.init("same_float_cast", .{});
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const x = try f.addBlockParam(gpa, bb0, .f64);
        _ = try f.appendInst(gpa, bb0, .float_cast, .f64, .{ .un = .{ .a = x } });
        _ = try f.addRet(gpa, bb0, &.{});
        try testing.expectError(error.TypeMismatch, verify_mod.verify(gpa, &f));
    }
    {
        var f = Func.init("unaligned_atomic", .{});
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        _ = try f.appendInst(gpa, bb0, .load, .i64, .{
            .load = .{ .ptr = p, .off = 0, .flags = .{ .is_atomic = true, .align_log2 = 0 } },
        });
        _ = try f.addRet(gpa, bb0, &.{});
        try testing.expectError(error.TypeMismatch, verify_mod.verify(gpa, &f));
    }
    {
        var f = Func.init("atomic_memcpy", .{});
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const dst = try f.addBlockParam(gpa, bb0, .ptr);
        const src = try f.addBlockParam(gpa, bb0, .ptr);
        const len = try f.addBlockParam(gpa, bb0, .i64);
        _ = try f.appendInst(gpa, bb0, .memcpy, .void, .{
            .mem_op = .{ .dst = dst, .src_or_byte = src, .len = len, .flags = .{ .is_atomic = true } },
        });
        _ = try f.addRet(gpa, bb0, &.{});
        try testing.expectError(error.TypeMismatch, verify_mod.verify(gpa, &f));
    }
    {
        var f = Func.init("bad_slot_align", .{});
        defer f.deinit(gpa);
        try f.slots.append(gpa, .{ .size = 8, .alignment = 3 });
        const bb0 = try f.addBlock(gpa);
        _ = try f.addRet(gpa, bb0, &.{});
        try testing.expectError(error.InvalidSlotRef, verify_mod.verify(gpa, &f));
    }

    // Finding 6: invalid TargetConfig.ptr_bits must return VerifyError (not panic).
    {
        var f: Func = .{
            .name = "bad_target",
            .target = .{ .ptr_bits = 16, .endian = .little },
        };
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        _ = try f.addRet(gpa, bb0, &.{});
        try testing.expectError(error.InvalidTargetConfig, verify_mod.verify(gpa, &f));
    }

    // Self-loop + duplicate outgoing edge `br_if c, bb1(x), bb1(y)`
    {
        var f = Func.init("self_loop_dup_edge", .{});
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const bb1 = try f.addBlock(gpa);
        const bb2 = try f.addBlock(gpa);
        const cond = try f.addBlockParam(gpa, bb0, .i1);
        const a = try f.addIconst(gpa, bb0, .i64, 1);
        const b = try f.addIconst(gpa, bb0, .i64, 2);
        _ = try f.addBrIf(gpa, bb0, cond, bb1, &.{a}, bb1, &.{b});
        const v = try f.addBlockParam(gpa, bb1, .i64);
        _ = try f.addBrIf(gpa, bb1, cond, bb1, &.{v}, bb2, &.{v});
        const out_v = try f.addBlockParam(gpa, bb2, .i64);
        _ = try f.addRet(gpa, bb2, &.{out_v});
        try verify_mod.verify(gpa, &f);

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        try testing.expect(!cfg.is_irreducible);
        try testing.expectEqual(@as(usize, 1), cfg.loops.len);
        try testing.expectEqual(bb1, cfg.loops[0].header);
        try testing.expectEqual(@as(usize, 1), cfg.loopBlocks(cfg_mod.LoopId.fromIndex(0)).len);
        try testing.expectEqual(@as(usize, 1), cfg.loopLatches(cfg_mod.LoopId.fromIndex(0)).len);
        try testing.expectEqual(@as(usize, 2), cfg.preds(bb1).len); // bb0 (deduped) and bb1
    }

    // M2 Neon Finding 5: iconst imm64 must fit in inst.ty bit width.
    {
        var f = Func.init("unmasked_i8_iconst", .{});
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        _ = try f.addIconst(gpa, bb0, .i8, @as(u64, @bitCast(@as(i64, -1))));
        _ = try f.addRet(gpa, bb0, &.{});
        try testing.expectError(error.InvalidImmediate, verify_mod.verify(gpa, &f));
    }
    {
        var f = Func.init("unmasked_i1_iconst", .{});
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        _ = try f.addIconst(gpa, bb0, .i1, 2);
        _ = try f.addRet(gpa, bb0, &.{});
        try testing.expectError(error.InvalidImmediate, verify_mod.verify(gpa, &f));
    }
}

// ============================================================================
// M3: Target-Independent Machine Layer (`mach.zig`) & Linear-Scan RA (`regalloc.zig`)
// ============================================================================

const MockOp = enum(u16) {
    entry_args, // defs: incoming ABI args
    mov_imm, // def0 = payload (u64)
    add2, // 2-address: def0 (tied(0)) = use0 + use1
    sub2, // 2-address: def0 (tied(0)) = use0 - use1
    mul2, // 2-address: def0 (tied(0)) = use0 * use1
    add3, // 3-address: def0 = use0 + use1
    madd3, // 3-address 3-input: def0 = use0 * use1 + use2
    early_mix, // early_def0 = use0 ^ (use1 * 7)
    divmod, // fixed x86-style: use0(r0), use1(r2) -> def0(r0)=quot, def1(r1)=rem
    call_fn, // fixed args(r0, r1) -> def0(r0) = use0 * 10 + use1, clobbers caller-saved!
    fmov_imm, // FP def0 = payload
    fadd3, // FP def0 = use0 + use1
    cmp_lt, // def0 = (use0 < use1) ? 1 : 0
    br_if, // terminator: use0 != 0 -> succ[0] else succ[1]
    jmp, // terminator: -> succ[0]
    ret_gp, // terminator: fixed use0(r0) -> return value
    ret_fp, // terminator: fixed use0(fp0) -> return value
};

/// Tiny 2-address x86-style mock target:
/// - 4 allocatable GPRs: r0, r1 (caller-saved), r2, r3 (callee-saved); r4 = scratch GP
/// - 4 allocatable FPRs: f0, f1 (caller-saved), f2, f3 (callee-saved); f4 = scratch FP
const mock_x86_target: mach.TargetDesc = .{
    .gp_allocatable = 0b0000_1111,
    .fp_allocatable = 0b0000_1111,
    .gp_caller_saved = 0b0000_0011,
    .gp_callee_saved = 0b0000_1100,
    .fp_caller_saved = 0b0000_0011,
    .fp_callee_saved = 0b0000_1100,
    .scratch_gp = mach.PhysReg.fromIndex(4),
    .scratch_fp = mach.PhysReg.fromIndex(4),
};

/// 3-address ARM64-style mock target:
/// - 6 allocatable GPRs: r0..r2 (caller-saved), r3..r5 (callee-saved); r6 = scratch GP
/// - 4 allocatable FPRs: f0..f1 (caller-saved), f2..f3 (callee-saved); f4 = scratch FP
const mock_arm64_target: mach.TargetDesc = .{
    .gp_allocatable = 0b0011_1111,
    .fp_allocatable = 0b0000_1111,
    .gp_caller_saved = 0b0000_0111,
    .gp_callee_saved = 0b0011_1000,
    .fp_caller_saved = 0b0000_0011,
    .fp_callee_saved = 0b0000_1100,
    .scratch_gp = mach.PhysReg.fromIndex(6),
    .scratch_fp = mach.PhysReg.fromIndex(4),
};

fn execEdits(vfunc: ?*const mach.VFunc, edits: []const regalloc.Edit, gp: *[64]u64, fp: *[64]u64, spills: []u64) void {
    for (edits) |ed| {
        switch (ed) {
            .move_reg => |m| switch (m.class) {
                .gp => gp[m.dst.index()] = gp[m.src.index()],
                .fp => fp[m.dst.index()] = fp[m.src.index()],
            },
            .load_spill => |l| switch (l.class) {
                .gp => gp[l.dst.index()] = spills[l.slot.index()],
                .fp => fp[l.dst.index()] = spills[l.slot.index()],
            },
            .store_spill => |s| switch (s.class) {
                .gp => spills[s.slot.index()] = gp[s.src.index()],
                .fp => spills[s.slot.index()] = fp[s.src.index()],
            },
            .remat => |r| {
                const inst = vfunc.?.insts.items[r.inst.index()];
                const op: MockOp = @fromBackingInt(@intCast(inst.arch_op));
                switch (op) {
                    .mov_imm => gp[r.dst.index()] = inst.payload,
                    .fmov_imm => fp[r.dst.index()] = inst.payload,
                    else => unreachable,
                }
            },
        }
    }
}

/// Verifies EVERY operand constraint on every reachable instruction AND executes
/// the allocated `VFunc + AllocResult` on a concrete register+spill machine with
/// clobber poisoning (`0xDEAD_BEEF_CAFE_BABE`)!
fn verifyAndRunAllocated(
    gpa: std.mem.Allocator,
    vfunc: *const mach.VFunc,
    alloc: *const regalloc.AllocResult,
    init_gp: []const u64,
    init_fp: []const u64,
) !u64 {
    const POISON: u64 = 0xDEAD_BEEF_CAFE_BABE;
    const target = vfunc.target;

    // 1. Static constraint verification on every reachable instruction.
    for (alloc.rpo_blocks) |bid| {
        const blk = vfunc.blockConst(bid);
        for (blk.insts.items) |iid| {
            if (alloc.isInstRematSkipped(vfunc, iid)) continue;
            const inst = vfunc.insts.items[iid.index()];
            const r = inst.operands;
            const ops = vfunc.operands.items[r.start .. r.start + r.len];
            const regs = alloc.operand_regs[r.start .. r.start + r.len];

            var def_gp: u64 = 0;
            var def_fp: u64 = 0;
            var use_gp: u64 = 0;
            var use_fp: u64 = 0;

            for (ops, regs) |op, pr| {
                try testing.expect(pr != .none and pr.isValid());
                const rc = vfunc.vregInfo(op.vreg).class;
                const ok_mask = target.allocatableMask(rc) | target.scratchReg(rc).mask();
                try testing.expect((ok_mask & pr.mask()) != 0);

                switch (op.constraint) {
                    .any => {},
                    .fixed => |want| try testing.expectEqual(want, pr),
                    .tied => |use_idx| try testing.expectEqual(regs[use_idx], pr),
                }

                if (op.kind == .use) {
                    if (rc == .gp) use_gp |= pr.mask() else use_fp |= pr.mask();
                } else {
                    const dm = if (rc == .gp) &def_gp else &def_fp;
                    try testing.expect((dm.* & pr.mask()) == 0); // distinct defs!
                    dm.* |= pr.mask();
                }
            }
            for (ops, regs) |op, pr| {
                if (op.kind == .early_def) {
                    const um = if (vfunc.vregInfo(op.vreg).class == .gp) use_gp else use_fp;
                    try testing.expect((um & pr.mask()) == 0); // early_def must not alias any use!
                }
            }
        }
    }

    // 2. Concrete execution on physical register files + spill memory.
    var gp: [64]u64 = @splat(POISON);
    var fp: [64]u64 = @splat(POISON);
    for (init_gp, 0..) |v, i| gp[i] = v;
    for (init_fp, 0..) |v, i| fp[i] = v;

    const spills = try gpa.alloc(u64, alloc.spill_slots.len);
    defer gpa.free(spills);
    @memset(spills, POISON);

    var cur_bb = mach.MBlockId.fromIndex(0);
    var pending_entry_edits: []const regalloc.Edit = &.{};
    var steps: usize = 0;

    while (steps < 10_000) : (steps += 1) {
        if (pending_entry_edits.len > 0) {
            execEdits(vfunc, pending_entry_edits, &gp, &fp, spills);
            pending_entry_edits = &.{};
        }

        const blk = vfunc.blockConst(cur_bb);
        var chosen_succ: ?usize = null;
        var ran_before_term_edge_edits = false;

        for (blk.insts.items) |iid| {
            if (alloc.isInstRematSkipped(vfunc, iid)) continue;
            const inst = vfunc.insts.items[iid.index()];
            const r = inst.operands;
            const regs = alloc.operand_regs[r.start .. r.start + r.len];

            // Match real codegen: for 1-succ blocks, emit `.before_terminator` edge edits
            // immediately BEFORE the terminator instruction.
            if (inst.flags.is_terminator and blk.succs.items.len == 1 and
                regalloc.AllocResult.edgePlacement(vfunc, cur_bb) == .before_terminator)
            {
                execEdits(vfunc, alloc.edgeEdits(cur_bb, 0), &gp, &fp, spills);
                ran_before_term_edge_edits = true;
            }

            execEdits(vfunc, alloc.beforeInstEdits(iid), &gp, &fp, spills);

            // Execute instruction semantics (poison clobbers AFTER reading inputs, BEFORE writing defs).
            const op: MockOp = @fromBackingInt(@intCast(inst.arch_op));
            switch (op) {
                .entry_args => {
                    // Inputs are already in fixed ABI regs `gp[0..]`, `fp[0..]`.
                },
                .mov_imm => {
                    gp[regs[0].index()] = inst.payload;
                },
                .fmov_imm => {
                    fp[regs[0].index()] = inst.payload;
                },
                .add2 => {
                    const a = gp[regs[1].index()];
                    const b = gp[regs[2].index()];
                    gp[regs[0].index()] = a +% b;
                },
                .sub2 => {
                    const a = gp[regs[1].index()];
                    const b = gp[regs[2].index()];
                    gp[regs[0].index()] = a -% b;
                },
                .mul2 => {
                    const a = gp[regs[1].index()];
                    const b = gp[regs[2].index()];
                    gp[regs[0].index()] = a *% b;
                },
                .add3 => {
                    const a = gp[regs[1].index()];
                    const b = gp[regs[2].index()];
                    gp[regs[0].index()] = a +% b;
                },
                .madd3 => {
                    const a = gp[regs[1].index()];
                    const b = gp[regs[2].index()];
                    const c = gp[regs[3].index()];
                    gp[regs[0].index()] = a *% b +% c;
                },
                .early_mix => {
                    // Intentionally writes early_def BEFORE reading use1 to catch aliasing bugs!
                    const a = gp[regs[1].index()];
                    gp[regs[0].index()] = a ^ 0x55;
                    const b = gp[regs[2].index()];
                    gp[regs[0].index()] = gp[regs[0].index()] +% (b *% 7);
                },
                .divmod => {
                    const num = gp[regs[2].index()];
                    const den = gp[regs[3].index()];
                    poisonMask(&gp, inst.clobbers_gp, POISON);
                    gp[regs[0].index()] = num / den;
                    gp[regs[1].index()] = num % den;
                },
                .call_fn => {
                    const a = gp[regs[1].index()];
                    const b = gp[regs[2].index()];
                    poisonMask(&gp, inst.clobbers_gp, POISON);
                    poisonMask(&fp, inst.clobbers_fp, POISON);
                    gp[regs[0].index()] = a *% 10 +% b;
                },
                .fadd3 => {
                    const a = fp[regs[1].index()];
                    const b = fp[regs[2].index()];
                    fp[regs[0].index()] = a +% b;
                },
                .cmp_lt => {
                    const a = gp[regs[1].index()];
                    const b = gp[regs[2].index()];
                    gp[regs[0].index()] = if (a < b) 1 else 0;
                },
                .br_if => {
                    const c = gp[regs[0].index()];
                    chosen_succ = if (c != 0) 0 else 1;
                },
                .jmp => {
                    chosen_succ = 0;
                },
                .ret_gp => {
                    return gp[regs[0].index()];
                },
                .ret_fp => {
                    return fp[regs[0].index()];
                },
            }

            execEdits(vfunc, alloc.afterInstEdits(iid), &gp, &fp, spills);
        }

        // Trampoline or single-succ fallthrough block.
        const si = chosen_succ orelse blk: {
            try testing.expectEqual(@as(usize, 1), blk.succs.items.len);
            break :blk 0;
        };
        const edge_eds = alloc.edgeEdits(cur_bb, si);
        switch (regalloc.AllocResult.edgePlacement(vfunc, cur_bb)) {
            .before_terminator => if (!ran_before_term_edge_edits) execEdits(vfunc, edge_eds, &gp, &fp, spills),
            .at_target_entry => pending_entry_edits = edge_eds,
        }
        cur_bb = blk.succs.items[si].target;
    }
    return error.InfiniteLoop;
}

fn poisonMask(regs: *[64]u64, mask: u64, poison: u64) void {
    var m = mask;
    while (m != 0) {
        const idx: usize = @ctz(m);
        m &= m - 1;
        regs[idx] = poison;
    }
}

test "M3: 2-address x86-style RA (heavy spill, tied reuse/preserve, fixed divmod, call clobbers, swap cycles)" {
    const gpa = testing.allocator;
    const r0 = mach.PhysReg.fromIndex(0);
    const r1 = mach.PhysReg.fromIndex(1);
    const r2 = mach.PhysReg.fromIndex(2);

    // 1. Heavy pressure (6 live values in 4 GPRs) + 2-address tied ops + same-vreg add + divmod + call + early_def
    {
        var vf = mach.VFunc.init("x86_stress", mock_x86_target);
        defer vf.deinit(gpa);

        const bb0 = try vf.addBlock(gpa);
        const a = try vf.addVReg(gpa, .gp, 8);
        const b = try vf.addVReg(gpa, .gp, 8);
        _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.entry_args), &.{
            .{ .vreg = a, .kind = .def, .constraint = .{ .fixed = r0 } },
            .{ .vreg = b, .kind = .def, .constraint = .{ .fixed = r1 } },
        }, .{});

        // Create 6 simultaneously live values (> 4 allocatable GPRs -> guarantees spills + evictions!).
        const c1 = try vf.addVReg(gpa, .gp, 8);
        const c2 = try vf.addVReg(gpa, .gp, 8);
        const c3 = try vf.addVReg(gpa, .gp, 8);
        const c4 = try vf.addVReg(gpa, .gp, 8);
        _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.mov_imm), &.{.{ .vreg = c1, .kind = .def }}, .{ .payload = 11 });
        _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.mov_imm), &.{.{ .vreg = c2, .kind = .def }}, .{ .payload = 22 });
        _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.mov_imm), &.{.{ .vreg = c3, .kind = .def }}, .{ .payload = 33 });
        _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.mov_imm), &.{.{ .vreg = c4, .kind = .def }}, .{ .payload = 44 });

        // 2-address tied add where `a` stays live after! (def0 tied to use0=op[1])
        const ab = try vf.addVReg(gpa, .gp, 8);
        _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.add2), &.{
            .{ .vreg = ab, .kind = .def, .constraint = .{ .tied = 1 } },
            .{ .vreg = a, .kind = .use },
            .{ .vreg = b, .kind = .use },
        }, .{});

        // 2-address same-vreg add: `dbl = ab + ab` while `ab` also stays live.
        const dbl = try vf.addVReg(gpa, .gp, 8);
        _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.add2), &.{
            .{ .vreg = dbl, .kind = .def, .constraint = .{ .tied = 1 } },
            .{ .vreg = ab, .kind = .use },
            .{ .vreg = ab, .kind = .use },
        }, .{});

        // Call with SWAPPED fixed ABI args: pass (b in r0, a in r1)! Clobbers caller-saved (r0, r1).
        const call_res = try vf.addVReg(gpa, .gp, 8);
        _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.call_fn), &.{
            .{ .vreg = call_res, .kind = .def, .constraint = .{ .fixed = r0 } },
            .{ .vreg = b, .kind = .use, .constraint = .{ .fixed = r0 } },
            .{ .vreg = a, .kind = .use, .constraint = .{ .fixed = r1 } },
        }, .{
            .flags = .{ .is_call = true },
            .clobbers_gp = mock_x86_target.gp_caller_saved,
            .clobbers_fp = mock_x86_target.fp_caller_saved,
        });

        // Fixed-reg divmod: call_res (r0) / c1 (r2) -> quot(r0), rem(r1).
        const quot = try vf.addVReg(gpa, .gp, 8);
        const rem = try vf.addVReg(gpa, .gp, 8);
        _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.divmod), &.{
            .{ .vreg = quot, .kind = .def, .constraint = .{ .fixed = r0 } },
            .{ .vreg = rem, .kind = .def, .constraint = .{ .fixed = r1 } },
            .{ .vreg = call_res, .kind = .use, .constraint = .{ .fixed = r0 } },
            .{ .vreg = c1, .kind = .use, .constraint = .{ .fixed = r2 } },
        }, .{ .clobbers_gp = r0.mask() | r1.mask() });

        // early_def test: must NOT alias c2 or c3!
        const mixed = try vf.addVReg(gpa, .gp, 8);
        _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.early_mix), &.{
            .{ .vreg = mixed, .kind = .early_def },
            .{ .vreg = c2, .kind = .use },
            .{ .vreg = c3, .kind = .use },
        }, .{});

        // Sum EVERYTHING (forces all 6+ live values including pre-call a, b, c2, c3, c4, ab, dbl to survive!).
        const s1 = try vf.addVReg(gpa, .gp, 8);
        const s2 = try vf.addVReg(gpa, .gp, 8);
        const s3 = try vf.addVReg(gpa, .gp, 8);
        const s4 = try vf.addVReg(gpa, .gp, 8);
        const s5 = try vf.addVReg(gpa, .gp, 8);
        const s6 = try vf.addVReg(gpa, .gp, 8);
        const s7 = try vf.addVReg(gpa, .gp, 8);
        _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.add2), &.{ .{ .vreg = s1, .kind = .def, .constraint = .{ .tied = 1 } }, .{ .vreg = quot, .kind = .use }, .{ .vreg = rem, .kind = .use } }, .{});
        _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.add2), &.{ .{ .vreg = s2, .kind = .def, .constraint = .{ .tied = 1 } }, .{ .vreg = s1, .kind = .use }, .{ .vreg = mixed, .kind = .use } }, .{});
        _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.add2), &.{ .{ .vreg = s3, .kind = .def, .constraint = .{ .tied = 1 } }, .{ .vreg = s2, .kind = .use }, .{ .vreg = c4, .kind = .use } }, .{});
        _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.add2), &.{ .{ .vreg = s4, .kind = .def, .constraint = .{ .tied = 1 } }, .{ .vreg = s3, .kind = .use }, .{ .vreg = dbl, .kind = .use } }, .{});
        _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.add2), &.{ .{ .vreg = s5, .kind = .def, .constraint = .{ .tied = 1 } }, .{ .vreg = s4, .kind = .use }, .{ .vreg = ab, .kind = .use } }, .{});
        _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.add2), &.{ .{ .vreg = s6, .kind = .def, .constraint = .{ .tied = 1 } }, .{ .vreg = s5, .kind = .use }, .{ .vreg = a, .kind = .use } }, .{});
        _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.add2), &.{ .{ .vreg = s7, .kind = .def, .constraint = .{ .tied = 1 } }, .{ .vreg = s6, .kind = .use }, .{ .vreg = b, .kind = .use } }, .{});

        _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.ret_gp), &.{
            .{ .vreg = s7, .kind = .use, .constraint = .{ .fixed = r0 } },
        }, .{ .flags = .{ .is_terminator = true, .is_ret = true } });

        var alloc = try regalloc.allocate(gpa, &vf);
        defer alloc.deinit(gpa);

        // Must have used callee-saved regs AND allocated spill slots under 4-GPR pressure!
        try testing.expect(alloc.used_callee_saved_gp != 0);
        try testing.expect(alloc.spill_slots.len > 0);

        const got = try verifyAndRunAllocated(gpa, &vf, &alloc, &.{ 5, 17 }, &.{});
        // Expected: a=5, b=17 -> ab=22, dbl=44, call=17*10+5=175, quot=175/11=15, rem=175%11=10,
        // mixed=(22^0x55)+33*7 = 67+231 = 298, c4=44 -> sum = 15+10+298+44+44+22+5+17 = 455.
        try testing.expectEqual(@as(u64, 455), got);
    }

    // 2. Loop with block-param swap cycle (including spill-to-spill swap!) + duplicate critical edge!
    {
        var vf = mach.VFunc.init("x86_loop_swap_and_dup_edge", mock_x86_target);
        defer vf.deinit(gpa);

        const bb0 = try vf.addBlock(gpa);
        const bb_hdr = try vf.addBlock(gpa);
        const bb_body = try vf.addBlock(gpa);
        const bb_exit = try vf.addBlock(gpa);
        vf.block(bb_hdr).loop_depth = 1;
        vf.block(bb_body).loop_depth = 1;

        const n = try vf.addVReg(gpa, .gp, 8);
        const x0 = try vf.addVReg(gpa, .gp, 8);
        _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.entry_args), &.{
            .{ .vreg = n, .kind = .def, .constraint = .{ .fixed = r0 } },
            .{ .vreg = x0, .kind = .def, .constraint = .{ .fixed = r1 } },
        }, .{});
        const zero = try vf.addVReg(gpa, .gp, 8);
        const one = try vf.addVReg(gpa, .gp, 8);
        const p2_init = try vf.addVReg(gpa, .gp, 8);
        const p3_init = try vf.addVReg(gpa, .gp, 8);
        const p4_init = try vf.addVReg(gpa, .gp, 8);
        const p5_init = try vf.addVReg(gpa, .gp, 8);
        _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.mov_imm), &.{.{ .vreg = zero, .kind = .def }}, .{ .payload = 0 });
        _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.mov_imm), &.{.{ .vreg = one, .kind = .def }}, .{ .payload = 1 });
        _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.mov_imm), &.{.{ .vreg = p2_init, .kind = .def }}, .{ .payload = 100 });
        _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.mov_imm), &.{.{ .vreg = p3_init, .kind = .def }}, .{ .payload = 200 });
        _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.mov_imm), &.{.{ .vreg = p4_init, .kind = .def }}, .{ .payload = 300 });
        _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.mov_imm), &.{.{ .vreg = p5_init, .kind = .def }}, .{ .payload = 400 });

        // 6 loop-carried params (> 4 GPRs -> guarantees spilled loop params swapped on backedge!).
        const i_p = try vf.addBlockParam(gpa, bb_hdr, .gp, 8);
        const a_p = try vf.addBlockParam(gpa, bb_hdr, .gp, 8);
        const b_p = try vf.addBlockParam(gpa, bb_hdr, .gp, 8);
        const c_p = try vf.addBlockParam(gpa, bb_hdr, .gp, 8);
        const d_p = try vf.addBlockParam(gpa, bb_hdr, .gp, 8);
        const e_p = try vf.addBlockParam(gpa, bb_hdr, .gp, 8);

        _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.jmp), &.{}, .{ .flags = .{ .is_terminator = true } });
        try vf.addEdge(gpa, bb0, bb_hdr, &.{ zero, x0, p2_init, p3_init, p4_init, p5_init });

        const cond = try vf.addVReg(gpa, .gp, 8);
        _ = try vf.appendInst(gpa, bb_hdr, @backingInt(MockOp.cmp_lt), &.{
            .{ .vreg = cond, .kind = .def },
            .{ .vreg = i_p, .kind = .use },
            .{ .vreg = n, .kind = .use },
        }, .{});
        _ = try vf.appendInst(gpa, bb_hdr, @backingInt(MockOp.br_if), &.{
            .{ .vreg = cond, .kind = .use },
        }, .{ .flags = .{ .is_terminator = true } });
        try vf.addEdge(gpa, bb_hdr, bb_body, &.{});
        try vf.addEdge(gpa, bb_hdr, bb_exit, &.{ a_p, b_p });

        // Body: increment i, rotate (a,b,c,d,e) -> (b,c,d,e,a+1) on backedge!
        const i_next = try vf.addVReg(gpa, .gp, 8);
        _ = try vf.appendInst(gpa, bb_body, @backingInt(MockOp.add2), &.{
            .{ .vreg = i_next, .kind = .def, .constraint = .{ .tied = 1 } },
            .{ .vreg = i_p, .kind = .use },
            .{ .vreg = one, .kind = .use },
        }, .{});
        const a_plus = try vf.addVReg(gpa, .gp, 8);
        _ = try vf.appendInst(gpa, bb_body, @backingInt(MockOp.add2), &.{
            .{ .vreg = a_plus, .kind = .def, .constraint = .{ .tied = 1 } },
            .{ .vreg = a_p, .kind = .use },
            .{ .vreg = one, .kind = .use },
        }, .{});
        // Rotate 5-cycle across reg + spill locations!
        _ = try vf.appendInst(gpa, bb_body, @backingInt(MockOp.jmp), &.{}, .{ .flags = .{ .is_terminator = true } });
        try vf.addEdge(gpa, bb_body, bb_hdr, &.{ i_next, b_p, c_p, d_p, e_p, a_plus });

        // Exit: return (out_a * 1000 + out_b).
        const out_a = try vf.addBlockParam(gpa, bb_exit, .gp, 8);
        const out_b = try vf.addBlockParam(gpa, bb_exit, .gp, 8);
        const k1000 = try vf.addVReg(gpa, .gp, 8);
        const scaled = try vf.addVReg(gpa, .gp, 8);
        const total = try vf.addVReg(gpa, .gp, 8);
        _ = try vf.appendInst(gpa, bb_exit, @backingInt(MockOp.mov_imm), &.{.{ .vreg = k1000, .kind = .def }}, .{ .payload = 1000 });
        _ = try vf.appendInst(gpa, bb_exit, @backingInt(MockOp.mul2), &.{ .{ .vreg = scaled, .kind = .def, .constraint = .{ .tied = 1 } }, .{ .vreg = out_a, .kind = .use }, .{ .vreg = k1000, .kind = .use } }, .{});
        _ = try vf.appendInst(gpa, bb_exit, @backingInt(MockOp.add2), &.{ .{ .vreg = total, .kind = .def, .constraint = .{ .tied = 1 } }, .{ .vreg = scaled, .kind = .use }, .{ .vreg = out_b, .kind = .use } }, .{});
        _ = try vf.appendInst(gpa, bb_exit, @backingInt(MockOp.ret_gp), &.{
            .{ .vreg = total, .kind = .use, .constraint = .{ .fixed = r0 } },
        }, .{ .flags = .{ .is_terminator = true, .is_ret = true } });

        var alloc = try regalloc.allocate(gpa, &vf);
        defer alloc.deinit(gpa);

        // Start: (50, 100, 200, 300, 400). After 7 iterations of (b, c, d, e, a+1):
        // iter 1: (100, 200, 300, 400, 51)
        // iter 2: (200, 300, 400, 51, 101)
        // iter 3: (300, 400, 51, 101, 201)
        // iter 4: (400, 51, 101, 201, 301)
        // iter 5: (51, 101, 201, 301, 401)
        // iter 6: (101, 201, 301, 401, 52)
        // iter 7: (201, 301, 401, 52, 102) -> out_a=201, out_b=301 -> 201301!
        const got = try verifyAndRunAllocated(gpa, &vf, &alloc, &.{ 7, 50 }, &.{});
        try testing.expectEqual(@as(u64, 201301), got);
    }

    // 3. Duplicate critical edge `br_if cond, join(x, y), join(y, x)`!
    {
        var vf = mach.VFunc.init("dup_critical_edge", mock_x86_target);
        defer vf.deinit(gpa);

        const bb0 = try vf.addBlock(gpa);
        const bb_join = try vf.addBlock(gpa);
        const cond = try vf.addVReg(gpa, .gp, 8);
        const x = try vf.addVReg(gpa, .gp, 8);
        const y = try vf.addVReg(gpa, .gp, 8);
        _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.entry_args), &.{
            .{ .vreg = cond, .kind = .def, .constraint = .{ .fixed = r0 } },
            .{ .vreg = x, .kind = .def, .constraint = .{ .fixed = r1 } },
            .{ .vreg = y, .kind = .def, .constraint = .{ .fixed = r2 } },
        }, .{});
        _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.br_if), &.{
            .{ .vreg = cond, .kind = .use },
        }, .{ .flags = .{ .is_terminator = true } });

        const ja = try vf.addBlockParam(gpa, bb_join, .gp, 8);
        const jb = try vf.addBlockParam(gpa, bb_join, .gp, 8);
        try vf.addEdge(gpa, bb0, bb_join, &.{ x, y });
        try vf.addEdge(gpa, bb0, bb_join, &.{ y, x });

        const res = try vf.addVReg(gpa, .gp, 8);
        _ = try vf.appendInst(gpa, bb_join, @backingInt(MockOp.sub2), &.{
            .{ .vreg = res, .kind = .def, .constraint = .{ .tied = 1 } },
            .{ .vreg = ja, .kind = .use },
            .{ .vreg = jb, .kind = .use },
        }, .{});
        _ = try vf.appendInst(gpa, bb_join, @backingInt(MockOp.ret_gp), &.{
            .{ .vreg = res, .kind = .use, .constraint = .{ .fixed = r0 } },
        }, .{ .flags = .{ .is_terminator = true, .is_ret = true } });

        var alloc = try regalloc.allocate(gpa, &vf);
        defer alloc.deinit(gpa);

        // Both duplicate edges must have been split into trampoline blocks!
        try testing.expectEqual(@as(usize, 4), vf.blocks.items.len);
        try testing.expectEqual(@as(u64, 30), try verifyAndRunAllocated(gpa, &vf, &alloc, &.{ 1, 50, 20 }, &.{}));
        try testing.expectEqual(@as(u64, 0 -% @as(u64, 30)), try verifyAndRunAllocated(gpa, &vf, &alloc, &.{ 0, 50, 20 }, &.{}));
    }
}

test "M3: 3-address ARM64-style RA (3-input madd3 all spilled, mixed GP+FP loop, call)" {
    const gpa = testing.allocator;
    const r0 = mach.PhysReg.fromIndex(0);
    const r1 = mach.PhysReg.fromIndex(1);
    const f0 = mach.PhysReg.fromIndex(0);

    var vf = mach.VFunc.init("arm64_3addr_mixed_gp_fp", mock_arm64_target);
    defer vf.deinit(gpa);

    const bb0 = try vf.addBlock(gpa);
    const bb_hdr = try vf.addBlock(gpa);
    const bb_exit = try vf.addBlock(gpa);
    vf.block(bb_hdr).loop_depth = 1;

    const n = try vf.addVReg(gpa, .gp, 8);
    const base = try vf.addVReg(gpa, .gp, 8);
    const fp_init = try vf.addVReg(gpa, .fp, 8);
    _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.entry_args), &.{
        .{ .vreg = n, .kind = .def, .constraint = .{ .fixed = r0 } },
        .{ .vreg = base, .kind = .def, .constraint = .{ .fixed = r1 } },
        .{ .vreg = fp_init, .kind = .def, .constraint = .{ .fixed = f0 } },
    }, .{});

    // Create 7 GP constants (> 6 ARM64 mock GPRs) so some MUST spill, then feed 3 of them into `madd3`.
    var cs: [7]mach.VReg = undefined;
    for (0..7) |i| {
        cs[i] = try vf.addVReg(gpa, .gp, 8);
        _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.mov_imm), &.{
            .{ .vreg = cs[i], .kind = .def },
        }, .{ .payload = @intCast(i + 2) });
    }
    const fstep = try vf.addVReg(gpa, .fp, 8);
    _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.fmov_imm), &.{.{ .vreg = fstep, .kind = .def }}, .{ .payload = 3 });

    const zero = try vf.addVReg(gpa, .gp, 8);
    const one = try vf.addVReg(gpa, .gp, 8);
    _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.mov_imm), &.{.{ .vreg = zero, .kind = .def }}, .{ .payload = 0 });
    _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.mov_imm), &.{.{ .vreg = one, .kind = .def }}, .{ .payload = 1 });

    // Call clobbers r0..r2 and f0..f1; fp_init, fstep, n, base, cs[0..7] all live across it!
    const c_res = try vf.addVReg(gpa, .gp, 8);
    _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.call_fn), &.{
        .{ .vreg = c_res, .kind = .def, .constraint = .{ .fixed = r0 } },
        .{ .vreg = base, .kind = .use, .constraint = .{ .fixed = r0 } },
        .{ .vreg = cs[0], .kind = .use, .constraint = .{ .fixed = r1 } },
    }, .{
        .flags = .{ .is_call = true },
        .clobbers_gp = mock_arm64_target.gp_caller_saved,
        .clobbers_fp = mock_arm64_target.fp_caller_saved,
    });

    // 3-input 3-address madd3 using values that were forced to spill!
    const m1 = try vf.addVReg(gpa, .gp, 8);
    const m2 = try vf.addVReg(gpa, .gp, 8);
    _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.madd3), &.{
        .{ .vreg = m1, .kind = .def },
        .{ .vreg = cs[4], .kind = .use },
        .{ .vreg = cs[5], .kind = .use },
        .{ .vreg = cs[6], .kind = .use },
    }, .{});
    _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.madd3), &.{
        .{ .vreg = m2, .kind = .def },
        .{ .vreg = cs[1], .kind = .use },
        .{ .vreg = cs[2], .kind = .use },
        .{ .vreg = cs[3], .kind = .use },
    }, .{});
    const init_sum = try vf.addVReg(gpa, .gp, 8);
    const init_sum2 = try vf.addVReg(gpa, .gp, 8);
    _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.add3), &.{ .{ .vreg = init_sum, .kind = .def }, .{ .vreg = m1, .kind = .use }, .{ .vreg = m2, .kind = .use } }, .{});
    _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.add3), &.{ .{ .vreg = init_sum2, .kind = .def }, .{ .vreg = init_sum, .kind = .use }, .{ .vreg = c_res, .kind = .use } }, .{});

    const i_p = try vf.addBlockParam(gpa, bb_hdr, .gp, 8);
    const g_acc = try vf.addBlockParam(gpa, bb_hdr, .gp, 8);
    const f_acc = try vf.addBlockParam(gpa, bb_hdr, .fp, 8);

    _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.jmp), &.{}, .{ .flags = .{ .is_terminator = true } });
    try vf.addEdge(gpa, bb0, bb_hdr, &.{ zero, init_sum2, fp_init });

    // Self-loop with mixed GP + FP accumulators!
    const g_next = try vf.addVReg(gpa, .gp, 8);
    const f_next = try vf.addVReg(gpa, .fp, 8);
    const i_next = try vf.addVReg(gpa, .gp, 8);
    const cond = try vf.addVReg(gpa, .gp, 8);
    _ = try vf.appendInst(gpa, bb_hdr, @backingInt(MockOp.add3), &.{ .{ .vreg = g_next, .kind = .def }, .{ .vreg = g_acc, .kind = .use }, .{ .vreg = i_p, .kind = .use } }, .{});
    _ = try vf.appendInst(gpa, bb_hdr, @backingInt(MockOp.fadd3), &.{ .{ .vreg = f_next, .kind = .def }, .{ .vreg = f_acc, .kind = .use }, .{ .vreg = fstep, .kind = .use } }, .{});
    _ = try vf.appendInst(gpa, bb_hdr, @backingInt(MockOp.add3), &.{ .{ .vreg = i_next, .kind = .def }, .{ .vreg = i_p, .kind = .use }, .{ .vreg = one, .kind = .use } }, .{});
    _ = try vf.appendInst(gpa, bb_hdr, @backingInt(MockOp.cmp_lt), &.{ .{ .vreg = cond, .kind = .def }, .{ .vreg = i_next, .kind = .use }, .{ .vreg = n, .kind = .use } }, .{});
    _ = try vf.appendInst(gpa, bb_hdr, @backingInt(MockOp.br_if), &.{.{ .vreg = cond, .kind = .use }}, .{ .flags = .{ .is_terminator = true } });
    try vf.addEdge(gpa, bb_hdr, bb_hdr, &.{ i_next, g_next, f_next });
    try vf.addEdge(gpa, bb_hdr, bb_exit, &.{f_next});

    const f_out = try vf.addBlockParam(gpa, bb_exit, .fp, 8);
    _ = try vf.appendInst(gpa, bb_exit, @backingInt(MockOp.ret_fp), &.{
        .{ .vreg = f_out, .kind = .use, .constraint = .{ .fixed = f0 } },
    }, .{ .flags = .{ .is_terminator = true, .is_ret = true } });

    var alloc = try regalloc.allocate(gpa, &vf);
    defer alloc.deinit(gpa);

    try testing.expect(alloc.used_callee_saved_fp != 0);
    // fp_init=100, n=5 iterations adding fstep=3 -> 115!
    const got = try verifyAndRunAllocated(gpa, &vf, &alloc, &.{ 5, 7 }, &.{100});
    try testing.expectEqual(@as(u64, 115), got);
}

test "M3: TargetDesc validation, parallel-copy spill-only cycle, and negative checks" {
    const gpa = testing.allocator;

    // Invalid TargetDesc: scratch overlaps allocatable
    {
        var bad = mock_x86_target;
        bad.scratch_gp = mach.PhysReg.fromIndex(0);
        try testing.expectError(error.InvalidTargetDesc, bad.validate());
    }
    // Invalid TargetDesc: caller/callee overlap
    {
        var bad = mock_x86_target;
        bad.gp_callee_saved |= 1;
        try testing.expectError(error.InvalidTargetDesc, bad.validate());
    }
    // Direct unit test of pure spill-to-spill 3-cycle in resolveParallelCopies!
    {
        var slots: std.ArrayListUnmanaged(regalloc.SpillSlotInfo) = .empty;
        defer slots.deinit(gpa);
        try slots.appendSlice(gpa, &.{
            .{ .size = 8, .alignment = 8 },
            .{ .size = 8, .alignment = 8 },
            .{ .size = 8, .alignment = 8 },
        });
        var tmp_slot: mach.SpillSlot = .none;
        var edits: std.ArrayListUnmanaged(regalloc.Edit) = .empty;
        defer edits.deinit(gpa);

        const s0 = mach.SpillSlot.fromIndex(0);
        const s1 = mach.SpillSlot.fromIndex(1);
        const s2 = mach.SpillSlot.fromIndex(2);
        try regalloc.resolveParallelCopies(gpa, mock_x86_target, &.{
            .{ .class = .gp, .dst = .{ .spill = s0 }, .src = .{ .spill = s1 }, .byte_size = 8 },
            .{ .class = .gp, .dst = .{ .spill = s1 }, .src = .{ .spill = s2 }, .byte_size = 8 },
            .{ .class = .gp, .dst = .{ .spill = s2 }, .src = .{ .spill = s0 }, .byte_size = 8 },
        }, &slots, &tmp_slot, &edits);

        // Execute edits on concrete spill memory and verify exact 3-cycle rotation!
        var gp: [64]u64 = @splat(0);
        var fp: [64]u64 = @splat(0);
        const mem = try gpa.alloc(u64, slots.items.len);
        defer gpa.free(mem);
        mem[0] = 111;
        mem[1] = 222;
        mem[2] = 333;
        execEdits(null, edits.items, &gp, &fp, mem);
        try testing.expectEqual(@as(u64, 222), mem[0]);
        try testing.expectEqual(@as(u64, 333), mem[1]);
        try testing.expectEqual(@as(u64, 111), mem[2]);
    }
    // Negative: tied constraint pointing to non-use operand
    {
        var vf = mach.VFunc.init("bad_tied", mock_x86_target);
        defer vf.deinit(gpa);
        const bb0 = try vf.addBlock(gpa);
        const v0 = try vf.addVReg(gpa, .gp, 8);
        _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.add2), &.{
            .{ .vreg = v0, .kind = .def, .constraint = .{ .tied = 0 } },
        }, .{});
        try testing.expectError(error.InvalidOperand, regalloc.allocate(gpa, &vf));
    }
}

test "M3: Neon adversarial review regressions (all 7 findings)" {
    const gpa = testing.allocator;
    const r0 = mach.PhysReg.fromIndex(0);
    const r1 = mach.PhysReg.fromIndex(1);
    const r2 = mach.PhysReg.fromIndex(2);
    const r3 = mach.PhysReg.fromIndex(3);
    const r4_scratch = mock_x86_target.scratch_gp;

    // Finding 1: resolveParallelCopies must NOT overwrite src before writing dst == scratch!
    {
        var slots: std.ArrayListUnmanaged(regalloc.SpillSlotInfo) = .empty;
        defer slots.deinit(gpa);
        try slots.append(gpa, .{ .size = 8, .alignment = 8 });
        var tmp_slot: mach.SpillSlot = .none;
        var edits: std.ArrayListUnmanaged(regalloc.Edit) = .empty;
        defer edits.deinit(gpa);

        // r0 <- spill0, scratch <- r0: scratch MUST get old r0 (100), r0 MUST get spill0 (200)!
        try regalloc.resolveParallelCopies(gpa, mock_x86_target, &.{
            .{ .class = .gp, .dst = .{ .reg = r0 }, .src = .{ .spill = mach.SpillSlot.fromIndex(0) }, .byte_size = 8 },
            .{ .class = .gp, .dst = .{ .reg = r4_scratch }, .src = .{ .reg = r0 }, .byte_size = 8 },
        }, &slots, &tmp_slot, &edits);

        var gp: [64]u64 = @splat(0);
        var fp: [64]u64 = @splat(0);
        const mem = try gpa.alloc(u64, slots.items.len);
        defer gpa.free(mem);
        gp[0] = 100;
        mem[0] = 200;
        execEdits(null, edits.items, &gp, &fp, mem);
        try testing.expectEqual(@as(u64, 200), gp[0]);
        try testing.expectEqual(@as(u64, 100), gp[r4_scratch.index()]);
    }
    {
        // Cycle r0 <-> r1 PLUS scratch <- r0!
        var slots: std.ArrayListUnmanaged(regalloc.SpillSlotInfo) = .empty;
        defer slots.deinit(gpa);
        var tmp_slot: mach.SpillSlot = .none;
        var edits: std.ArrayListUnmanaged(regalloc.Edit) = .empty;
        defer edits.deinit(gpa);

        try regalloc.resolveParallelCopies(gpa, mock_x86_target, &.{
            .{ .class = .gp, .dst = .{ .reg = r0 }, .src = .{ .reg = r1 }, .byte_size = 8 },
            .{ .class = .gp, .dst = .{ .reg = r1 }, .src = .{ .reg = r0 }, .byte_size = 8 },
            .{ .class = .gp, .dst = .{ .reg = r4_scratch }, .src = .{ .reg = r0 }, .byte_size = 8 },
        }, &slots, &tmp_slot, &edits);

        var gp: [64]u64 = @splat(0);
        var fp: [64]u64 = @splat(0);
        const mem = try gpa.alloc(u64, @max(slots.items.len, 1));
        defer gpa.free(mem);
        gp[0] = 11;
        gp[1] = 22;
        execEdits(null, edits.items, &gp, &fp, mem);
        try testing.expectEqual(@as(u64, 22), gp[0]);
        try testing.expectEqual(@as(u64, 11), gp[1]);
        try testing.expectEqual(@as(u64, 11), gp[r4_scratch.index()]);
    }

    // Finding 2: early_def must NOT be assigned a register clobbered by its own instruction!
    {
        var vf = mach.VFunc.init("early_def_clobber", mock_x86_target);
        defer vf.deinit(gpa);
        const bb0 = try vf.addBlock(gpa);
        const a = try vf.addVReg(gpa, .gp, 8);
        const b = try vf.addVReg(gpa, .gp, 8);
        const out = try vf.addVReg(gpa, .gp, 8);
        _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.entry_args), &.{
            .{ .vreg = a, .kind = .def, .constraint = .{ .fixed = r0 } },
            .{ .vreg = b, .kind = .def, .constraint = .{ .fixed = r1 } },
        }, .{});
        // Clobbers r0, r1, r2 — only r3 is safe for early_def `out`!
        const mix_id = try vf.appendInst(gpa, bb0, @backingInt(MockOp.early_mix), &.{
            .{ .vreg = out, .kind = .early_def },
            .{ .vreg = a, .kind = .use },
            .{ .vreg = b, .kind = .use },
        }, .{ .clobbers_gp = r0.mask() | r1.mask() | r2.mask() });
        _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.ret_gp), &.{
            .{ .vreg = out, .kind = .use, .constraint = .{ .fixed = r0 } },
        }, .{ .flags = .{ .is_terminator = true, .is_ret = true } });

        var alloc = try regalloc.allocate(gpa, &vf);
        defer alloc.deinit(gpa);
        const mix_op_start = vf.insts.items[mix_id.index()].operands.start;
        try testing.expectEqual(r3, alloc.operand_regs[mix_op_start]);
        try testing.expectEqual(@as(u64, (10 ^ 0x55) + 3 * 7), try verifyAndRunAllocated(gpa, &vf, &alloc, &.{ 10, 3 }, &.{}));
    }

    // Finding 3: used_callee_saved_gp must include callee-saved regs clobbered via inst.clobbers_gp!
    {
        var vf = mach.VFunc.init("clobber_callee_saved", mock_x86_target);
        defer vf.deinit(gpa);
        const bb0 = try vf.addBlock(gpa);
        const a = try vf.addVReg(gpa, .gp, 8);
        _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.mov_imm), &.{
            .{ .vreg = a, .kind = .def, .constraint = .{ .fixed = r0 } },
        }, .{ .payload = 7, .clobbers_gp = r3.mask() }); // r3 is callee-saved!
        _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.ret_gp), &.{
            .{ .vreg = a, .kind = .use, .constraint = .{ .fixed = r0 } },
        }, .{ .flags = .{ .is_terminator = true, .is_ret = true } });

        var alloc = try regalloc.allocate(gpa, &vf);
        defer alloc.deinit(gpa);
        try testing.expect((alloc.used_callee_saved_gp & r3.mask()) != 0);
    }

    // Finding 4: splitCriticalEdges must count implicit function-entry edge into bb0!
    {
        var vf = mach.VFunc.init("backedge_to_bb0", mock_x86_target);
        defer vf.deinit(gpa);
        const bb0 = try vf.addBlock(gpa);
        const bb_exit = try vf.addBlock(gpa);
        const c = try vf.addBlockParam(gpa, bb0, .gp, 8);
        _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.br_if), &.{
            .{ .vreg = c, .kind = .use },
        }, .{ .flags = .{ .is_terminator = true } });
        try vf.addEdge(gpa, bb0, bb0, &.{c});
        try vf.addEdge(gpa, bb0, bb_exit, &.{});
        const zero = try vf.addVReg(gpa, .gp, 8);
        _ = try vf.appendInst(gpa, bb_exit, @backingInt(MockOp.mov_imm), &.{.{ .vreg = zero, .kind = .def }}, .{ .payload = 0 });
        _ = try vf.appendInst(gpa, bb_exit, @backingInt(MockOp.ret_gp), &.{
            .{ .vreg = zero, .kind = .use, .constraint = .{ .fixed = r0 } },
        }, .{ .flags = .{ .is_terminator = true, .is_ret = true } });

        const splits = try mach.splitCriticalEdges(gpa, &vf);
        try testing.expectEqual(@as(u32, 1), splits);
        try testing.expect(vf.blockConst(bb0).succs.items[0].target != bb0);
    }

    // Finding 5: u32 addition overflow in validateVFunc must return error, not panic/wrap!
    {
        var vf = mach.VFunc.init("u32_overflow_ops", mock_x86_target);
        defer vf.deinit(gpa);
        const bb0 = try vf.addBlock(gpa);
        try vf.insts.append(gpa, .{
            .arch_op = @backingInt(MockOp.jmp),
            .operands = .{ .start = std.math.maxInt(u32), .len = 2 },
        });
        try vf.block(bb0).insts.append(gpa, mach.VInstId.fromIndex(0));
        try testing.expectError(error.InvalidOperand, regalloc.allocate(gpa, &vf));
    }
    {
        var vf = mach.VFunc.init("u32_overflow_edge", mock_x86_target);
        defer vf.deinit(gpa);
        const bb0 = try vf.addBlock(gpa);
        try vf.block(bb0).succs.append(gpa, .{
            .target = bb0,
            .args = .{ .start = std.math.maxInt(u32), .len = 2 },
        });
        try testing.expectError(error.InvalidEdge, regalloc.allocate(gpa, &vf));
    }

    // Finding 6: 1-succ block whose terminator has `.use` operands + non-empty edge_args must split!
    {
        var vf = mach.VFunc.init("single_succ_term_use", mock_x86_target);
        defer vf.deinit(gpa);
        const bb0 = try vf.addBlock(gpa);
        const bb1 = try vf.addBlock(gpa);
        const x = try vf.addVReg(gpa, .gp, 8);
        const p = try vf.addBlockParam(gpa, bb1, .gp, 8);
        _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.mov_imm), &.{.{ .vreg = x, .kind = .def }}, .{ .payload = 1 });
        _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.br_if), &.{.{ .vreg = x, .kind = .use }}, .{ .flags = .{ .is_terminator = true } });
        try vf.addEdge(gpa, bb0, bb1, &.{x});
        _ = try vf.appendInst(gpa, bb1, @backingInt(MockOp.ret_gp), &.{
            .{ .vreg = p, .kind = .use, .constraint = .{ .fixed = r0 } },
        }, .{ .flags = .{ .is_terminator = true, .is_ret = true } });

        const splits = try mach.splitCriticalEdges(gpa, &vf);
        try testing.expectEqual(@as(u32, 1), splits);
        try testing.expect(vf.blockConst(bb0).succs.items[0].target != bb1);
    }

    // Finding 7: validateVFunc must reject tied-to-fixed vs fixed-def collision AND duplicate def of same VReg (before mutating vfunc)!
    {
        var vf = mach.VFunc.init("tied_fixed_def_collision", mock_x86_target);
        defer vf.deinit(gpa);
        const bb0 = try vf.addBlock(gpa);
        const bb1 = try vf.addBlock(gpa);
        const in0 = try vf.addVReg(gpa, .gp, 8);
        const d1 = try vf.addVReg(gpa, .gp, 8);
        const d2 = try vf.addVReg(gpa, .gp, 8);
        _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.mov_imm), &.{.{ .vreg = in0, .kind = .def }}, .{ .payload = 1 });
        _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.divmod), &.{
            .{ .vreg = d1, .kind = .def, .constraint = .{ .fixed = r0 } },
            .{ .vreg = in0, .kind = .use, .constraint = .{ .fixed = r0 } },
            .{ .vreg = d2, .kind = .def, .constraint = .{ .tied = 1 } },
        }, .{});
        try vf.addEdge(gpa, bb0, bb1, &.{});
        try vf.addEdge(gpa, bb0, bb1, &.{});
        const blocks_before = vf.blocks.items.len;
        try testing.expectError(error.InvalidOperand, regalloc.allocate(gpa, &vf));
        try testing.expectEqual(blocks_before, vf.blocks.items.len); // must not mutate vfunc!
    }
    {
        var vf = mach.VFunc.init("dup_def_same_vreg", mock_x86_target);
        defer vf.deinit(gpa);
        const bb0 = try vf.addBlock(gpa);
        const v0 = try vf.addVReg(gpa, .gp, 8);
        _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.entry_args), &.{
            .{ .vreg = v0, .kind = .def, .constraint = .{ .fixed = r0 } },
            .{ .vreg = v0, .kind = .def, .constraint = .{ .fixed = r1 } },
        }, .{});
        try testing.expectError(error.InvalidOperand, regalloc.allocate(gpa, &vf));
    }

    // M4 Neon Finding 6: mixed-size parallel-copy cycle (f32 byte_size=4 <-> f64 byte_size=8)
    // must save the overwritten location using the MAX byte_size of readers of that location!
    {
        var slots: std.ArrayListUnmanaged(regalloc.SpillSlotInfo) = .empty;
        defer slots.deinit(gpa);
        var tmp_slot: mach.SpillSlot = .none;
        var edits: std.ArrayListUnmanaged(regalloc.Edit) = .empty;
        defer edits.deinit(gpa);

        const f0 = mach.PhysReg.fromIndex(0);
        const f1 = mach.PhysReg.fromIndex(1);
        // f0 <- f1 (f32, 4B), f1 <- f0 (f64, 8B): saving f0 into scratch MUST copy 8 bytes, not 4!
        try regalloc.resolveParallelCopies(gpa, mock_x86_target, &.{
            .{ .class = .fp, .dst = .{ .reg = f0 }, .src = .{ .reg = f1 }, .byte_size = 4 },
            .{ .class = .fp, .dst = .{ .reg = f1 }, .src = .{ .reg = f0 }, .byte_size = 8 },
        }, &slots, &tmp_slot, &edits);

        // First edit saves f0 -> scratch; its byte_size MUST be 8 (the reader's size), NOT 4!
        try testing.expect(edits.items.len >= 3);
        try testing.expectEqual(@as(u8, 8), edits.items[0].move_reg.byte_size);
    }
}

// ============================================================================
// M5: Target-Independent Byte-Slice SROA + Braun SSA Construction (`mem2reg.zig`)
// ============================================================================

test "M5: mem2reg loop promotion, byte-slice SROA, cross-var swap, trivial-phi elim, and uninit undef" {
    const gpa = testing.allocator;

    // 1. Classic scalar loop (`i`, `acc`, and loop-invariant `step` in StackSlots!)
    //    `i` and `acc` become 2 loop-header block params; `step` gets trivial-phi eliminated!
    {
        var f = Func.init("m5_loop_promote", .{});
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);

        const s_i = try f.addSlot(gpa, .{ .size = 8, .alignment = 8 });
        const s_acc = try f.addSlot(gpa, .{ .size = 8, .alignment = 8 });
        const s_step = try f.addSlot(gpa, .{ .size = 8, .alignment = 8 });

        const bb0 = try f.addBlock(gpa);
        const bb_hdr = try f.addBlock(gpa);
        const bb_body = try f.addBlock(gpa);
        const bb_exit = try f.addBlock(gpa);

        const n = try f.addBlockParam(gpa, bb0, .i64);
        const p_i = try f.appendInst(gpa, bb0, .stack_addr, .ptr, .{ .slot_off = .{ .slot = s_i, .off = 0 } });
        const p_acc = try f.appendInst(gpa, bb0, .stack_addr, .ptr, .{ .slot_off = .{ .slot = s_acc, .off = 0 } });
        const p_step = try f.appendInst(gpa, bb0, .stack_addr, .ptr, .{ .slot_off = .{ .slot = s_step, .off = 0 } });
        const zero = try f.addIconst(gpa, bb0, .i64, 0);
        const one = try f.addIconst(gpa, bb0, .i64, 1);
        const step_c = try f.addIconst(gpa, bb0, .i64, 3);
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = p_i, .val = zero, .off = 0, .flags = .{} } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = p_acc, .val = zero, .off = 0, .flags = .{} } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = p_step, .val = step_c, .off = 0, .flags = .{} } });
        _ = try f.addJmp(gpa, bb0, bb_hdr, &.{});

        const cur_i = try f.appendInst(gpa, bb_hdr, .load, .i64, .{ .load = .{ .ptr = p_i, .off = 0, .flags = .{} } });
        const cmp = try f.appendInst(gpa, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = cur_i, .b = n } });
        _ = try f.addBrIf(gpa, bb_hdr, cmp, bb_body, &.{}, bb_exit, &.{});

        const cur_acc = try f.appendInst(gpa, bb_body, .load, .i64, .{ .load = .{ .ptr = p_acc, .off = 0, .flags = .{} } });
        const cur_step = try f.appendInst(gpa, bb_body, .load, .i64, .{ .load = .{ .ptr = p_step, .off = 0, .flags = .{} } });
        const next_acc = try f.appendInst(gpa, bb_body, .add, .i64, .{ .bin = .{ .a = cur_acc, .b = cur_step } });
        const next_i = try f.appendInst(gpa, bb_body, .add, .i64, .{ .bin = .{ .a = cur_i, .b = one } });
        _ = try f.appendInst(gpa, bb_body, .store, .void, .{ .store = .{ .ptr = p_acc, .val = next_acc, .off = 0, .flags = .{} } });
        _ = try f.appendInst(gpa, bb_body, .store, .void, .{ .store = .{ .ptr = p_i, .val = next_i, .off = 0, .flags = .{} } });
        _ = try f.addJmp(gpa, bb_body, bb_hdr, &.{});

        const final_acc = try f.appendInst(gpa, bb_exit, .load, .i64, .{ .load = .{ .ptr = p_acc, .off = 0, .flags = .{} } });
        _ = try f.addRet(gpa, bb_exit, &.{final_acc});

        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);

        const st = try mem2reg.run(gpa, &f, &cfg);
        try verify_mod.verify(gpa, &f);

        try testing.expectEqual(@as(u32, 3), st.slots_promoted);
        try testing.expectEqual(@as(u32, 3), st.vars_created);
        try testing.expectEqual(@as(u32, 4), st.loads_eliminated);
        try testing.expectEqual(@as(u32, 5), st.stores_eliminated);
        // Only `i` and `acc` need block params on `bb_hdr`; loop-invariant `step` must NOT get one!
        try testing.expectEqual(@as(u32, 2), st.block_params_added);
        try testing.expectEqual(@as(usize, 2), f.blockConst(bb_hdr).params.items.len);
        // All 3 stack slots reclaimed to size 0!
        for (f.slots.items) |slot| try testing.expectEqual(@as(u32, 0), slot.size);
    }

    // 2. Multi-field byte-slice SROA (16B slice/struct slot: field0 at +0: ptr, field1 at +8: i64 via ptr_add + load.off)
    {
        var f = Func.init("m5_byte_slice_sroa", .{});
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);

        const s_pair = try f.addSlot(gpa, .{ .size = 16, .alignment = 8 });
        const bb0 = try f.addBlock(gpa);
        const bb_t = try f.addBlock(gpa);
        const bb_f = try f.addBlock(gpa);
        const bb_j = try f.addBlock(gpa);

        const cond = try f.addBlockParam(gpa, bb0, .i1);
        const p_in = try f.addBlockParam(gpa, bb0, .ptr);
        const a_in = try f.addBlockParam(gpa, bb0, .i64);
        const b_in = try f.addBlockParam(gpa, bb0, .i64);

        const base = try f.appendInst(gpa, bb0, .stack_addr, .ptr, .{ .slot_off = .{ .slot = s_pair, .off = 0 } });
        const off8 = try f.addIconst(gpa, bb0, .i64, 8);
        const f1_ptr = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = base, .b = off8 } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = base, .val = p_in, .off = 0, .flags = .{} } });
        _ = try f.addBrIf(gpa, bb0, cond, bb_t, &.{}, bb_f, &.{});

        _ = try f.appendInst(gpa, bb_t, .store, .void, .{ .store = .{ .ptr = f1_ptr, .val = a_in, .off = 0, .flags = .{} } });
        _ = try f.addJmp(gpa, bb_t, bb_j, &.{});

        _ = try f.appendInst(gpa, bb_f, .store, .void, .{ .store = .{ .ptr = base, .val = b_in, .off = 8, .flags = .{} } });
        _ = try f.addJmp(gpa, bb_f, bb_j, &.{});

        const ld_ptr = try f.appendInst(gpa, bb_j, .load, .ptr, .{ .load = .{ .ptr = base, .off = 0, .flags = .{} } });
        const ld_len = try f.appendInst(gpa, bb_j, .load, .i64, .{ .load = .{ .ptr = f1_ptr, .off = 0, .flags = .{} } });
        const p_int = try f.appendInst(gpa, bb_j, .ptr_to_int, .i64, .{ .un = .{ .a = ld_ptr } });
        const sum = try f.appendInst(gpa, bb_j, .add, .i64, .{ .bin = .{ .a = p_int, .b = ld_len } });
        _ = try f.addRet(gpa, bb_j, &.{sum});

        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);

        const st = try mem2reg.run(gpa, &f, &cfg);
        try verify_mod.verify(gpa, &f);

        try testing.expectEqual(@as(u32, 1), st.slots_promoted);
        try testing.expectEqual(@as(u32, 2), st.vars_created);
        // Only field1 (+8) differs between bb_t and bb_f -> exactly 1 block param on bb_j!
        try testing.expectEqual(@as(u32, 1), st.block_params_added);
        try testing.expectEqual(@as(u32, 0), f.slots.items[0].size);
    }

    // 3. Mutually-recursive cross-variable swap in a self-loop (`a, b = b, a`) + unreachable pred!
    {
        var f = Func.init("m5_cross_var_swap_and_unreach", .{});
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);

        const sa = try f.addSlot(gpa, .{ .size = 8, .alignment = 8 });
        const sb = try f.addSlot(gpa, .{ .size = 8, .alignment = 8 });
        const bb0 = try f.addBlock(gpa);
        const bb_loop = try f.addBlock(gpa);
        const bb_exit = try f.addBlock(gpa);
        const bb_dead = try f.addBlock(gpa); // unreachable pred targeting bb_loop!

        const cond = try f.addBlockParam(gpa, bb0, .i1);
        const x = try f.addBlockParam(gpa, bb0, .i64);
        const y = try f.addBlockParam(gpa, bb0, .i64);
        const pa = try f.appendInst(gpa, bb0, .stack_addr, .ptr, .{ .slot_off = .{ .slot = sa, .off = 0 } });
        const pb = try f.appendInst(gpa, bb0, .stack_addr, .ptr, .{ .slot_off = .{ .slot = sb, .off = 0 } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = pa, .val = x, .off = 0, .flags = .{} } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = pb, .val = y, .off = 0, .flags = .{} } });
        _ = try f.addJmp(gpa, bb0, bb_loop, &.{});

        const la = try f.appendInst(gpa, bb_loop, .load, .i64, .{ .load = .{ .ptr = pa, .off = 0, .flags = .{} } });
        const lb = try f.appendInst(gpa, bb_loop, .load, .i64, .{ .load = .{ .ptr = pb, .off = 0, .flags = .{} } });
        _ = try f.appendInst(gpa, bb_loop, .store, .void, .{ .store = .{ .ptr = pa, .val = lb, .off = 0, .flags = .{} } });
        _ = try f.appendInst(gpa, bb_loop, .store, .void, .{ .store = .{ .ptr = pb, .val = la, .off = 0, .flags = .{} } });
        _ = try f.addBrIf(gpa, bb_loop, cond, bb_loop, &.{}, bb_exit, &.{});

        const out_a = try f.appendInst(gpa, bb_exit, .load, .i64, .{ .load = .{ .ptr = pa, .off = 0, .flags = .{} } });
        _ = try f.addRet(gpa, bb_exit, &.{out_a});

        // Unreachable block jumping into `bb_loop` must also receive updated edge args!
        _ = try f.addJmp(gpa, bb_dead, bb_loop, &.{});

        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);

        const st = try mem2reg.run(gpa, &f, &cfg);
        try verify_mod.verify(gpa, &f);

        try testing.expectEqual(@as(u32, 2), st.slots_promoted);
        try testing.expectEqual(@as(u32, 2), st.block_params_added);
        try testing.expectEqual(@as(usize, 2), f.blockConst(bb_loop).params.items.len);
    }

    // 4. Uninitialized read before store emits entry `undef` and verifies cleanly.
    {
        var f = Func.init("m5_uninit_read", .{});
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);

        const s = try f.addSlot(gpa, .{ .size = 8, .alignment = 8 });
        const bb0 = try f.addBlock(gpa);
        const p = try f.appendInst(gpa, bb0, .stack_addr, .ptr, .{ .slot_off = .{ .slot = s, .off = 0 } });
        const v = try f.appendInst(gpa, bb0, .load, .i64, .{ .load = .{ .ptr = p, .off = 0, .flags = .{} } });
        _ = try f.addRet(gpa, bb0, &.{v});

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        const st = try mem2reg.run(gpa, &f, &cfg);
        try verify_mod.verify(gpa, &f);
        try testing.expectEqual(@as(u32, 1), st.slots_promoted);
        try testing.expectEqual(@as(u32, 1), st.loads_eliminated);
    }
}

test "M5: mem2reg escape & alias safety (volatile, atomic, addr-stored, partial overlap, type pun)" {
    const gpa = testing.allocator;

    // 1. Volatile access must NOT be promoted.
    {
        var f = Func.init("m5_volatile_no_promote", .{});
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const s = try f.addSlot(gpa, .{ .size = 8, .alignment = 8 });
        const bb0 = try f.addBlock(gpa);
        const p = try f.appendInst(gpa, bb0, .stack_addr, .ptr, .{ .slot_off = .{ .slot = s, .off = 0 } });
        const c = try f.addIconst(gpa, bb0, .i64, 42);
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = p, .val = c, .off = 0, .flags = .{ .is_volatile = true } } });
        const v = try f.appendInst(gpa, bb0, .load, .i64, .{ .load = .{ .ptr = p, .off = 0, .flags = .{} } });
        _ = try f.addRet(gpa, bb0, &.{v});

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        const st = try mem2reg.run(gpa, &f, &cfg);
        try verify_mod.verify(gpa, &f);
        try testing.expectEqual(@as(u32, 0), st.slots_promoted);
        try testing.expectEqual(@as(u32, 8), f.slots.items[0].size);
    }

    // 2. Storing slot address into an external pointer genuinely escapes that slot!
    {
        var f = Func.init("m5_store_addr_escapes", .{});
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const s_inner = try f.addSlot(gpa, .{ .size = 8, .alignment = 8 });
        const bb0 = try f.addBlock(gpa);
        const ext_ptr = try f.addBlockParam(gpa, bb0, .ptr);
        const p_inner = try f.appendInst(gpa, bb0, .stack_addr, .ptr, .{ .slot_off = .{ .slot = s_inner, .off = 0 } });
        const c = try f.addIconst(gpa, bb0, .i64, 7);
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = p_inner, .val = c, .off = 0, .flags = .{} } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = ext_ptr, .val = p_inner, .off = 0, .flags = .{} } });
        const v = try f.appendInst(gpa, bb0, .load, .i64, .{ .load = .{ .ptr = p_inner, .off = 0, .flags = .{} } });
        _ = try f.addRet(gpa, bb0, &.{v});

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        const st = try mem2reg.run(gpa, &f, &cfg);
        try verify_mod.verify(gpa, &f);
        // `s_inner` escaped through `ext_ptr` and MUST NOT be promoted!
        try testing.expectEqual(@as(u32, 0), st.slots_promoted);
        try testing.expectEqual(@as(u32, 8), f.slots.items[0].size);
    }

    // 3. Partial byte-slice overlap (u32 at +0, u8 at +1) must NOT promote!
    {
        var f = Func.init("m5_partial_overlap", .{});
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i8);
        const s = try f.addSlot(gpa, .{ .size = 4, .alignment = 4 });
        const bb0 = try f.addBlock(gpa);
        const p = try f.appendInst(gpa, bb0, .stack_addr, .ptr, .{ .slot_off = .{ .slot = s, .off = 0 } });
        const c = try f.addIconst(gpa, bb0, .i32, 0x1234);
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = p, .val = c, .off = 0, .flags = .{} } });
        const b1 = try f.appendInst(gpa, bb0, .load, .i8, .{ .load = .{ .ptr = p, .off = 1, .flags = .{} } });
        _ = try f.addRet(gpa, bb0, &.{b1});

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        const st = try mem2reg.run(gpa, &f, &cfg);
        try verify_mod.verify(gpa, &f);
        try testing.expectEqual(@as(u32, 0), st.slots_promoted);
        try testing.expectEqual(@as(u32, 4), f.slots.items[0].size);
    }

    // 4. Mismatched ScalarType at same offset (store i64, load f64) must NOT promote!
    {
        var f = Func.init("m5_type_pun", .{});
        defer f.deinit(gpa);
        try f.addRetType(gpa, .f64);
        const s = try f.addSlot(gpa, .{ .size = 8, .alignment = 8 });
        const bb0 = try f.addBlock(gpa);
        const p = try f.appendInst(gpa, bb0, .stack_addr, .ptr, .{ .slot_off = .{ .slot = s, .off = 0 } });
        const c = try f.addIconst(gpa, bb0, .i64, 0x3ff0_0000_0000_0000);
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = p, .val = c, .off = 0, .flags = .{} } });
        const v = try f.appendInst(gpa, bb0, .load, .f64, .{ .load = .{ .ptr = p, .off = 0, .flags = .{} } });
        _ = try f.addRet(gpa, bb0, &.{v});

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        const st = try mem2reg.run(gpa, &f, &cfg);
        try verify_mod.verify(gpa, &f);
        try testing.expectEqual(@as(u32, 0), st.slots_promoted);
        try testing.expectEqual(@as(u32, 8), f.slots.items[0].size);
    }

    // 5. M5 Neon Finding 2: deep 3000-block single-predecessor chain must not overflow stack!
    {
        var f = Func.init("m5_deep_chain", .{});
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const s = try f.addSlot(gpa, .{ .size = 8, .alignment = 8 });
        const bb0 = try f.addBlock(gpa);
        const x = try f.addBlockParam(gpa, bb0, .i64);
        const p = try f.appendInst(gpa, bb0, .stack_addr, .ptr, .{ .slot_off = .{ .slot = s, .off = 0 } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = p, .val = x, .off = 0, .flags = .{} } });

        var prev = bb0;
        for (0..3000) |_| {
            const next = try f.addBlock(gpa);
            _ = try f.addJmp(gpa, prev, next, &.{});
            prev = next;
        }
        const loaded = try f.appendInst(gpa, prev, .load, .i64, .{ .load = .{ .ptr = p, .off = 0, .flags = .{} } });
        _ = try f.addRet(gpa, prev, &.{loaded});

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        const st = try mem2reg.run(gpa, &f, &cfg);
        try verify_mod.verify(gpa, &f);
        try testing.expectEqual(@as(u32, 1), st.slots_promoted);
        try testing.expectEqual(@as(u32, 0), st.block_params_added);
        try testing.expectEqual(@as(u32, 0), f.slots.items[0].size);
    }
}

// ============================================================================
// M6: Target-Independent SimplifyCFG + Jump Threading + DomTree GVN/InstCombine
// ============================================================================

test "M6: simplify_cfg (unreach fold vs trap preserve, bounce forwarding, block merge, jump threading)" {
    const gpa = testing.allocator;

    // 1. Pure `.unreach` arm MUST fold to unconditional jmp, while `.trap` MUST be preserved!
    {
        var f = Func.init("m6_unreach_vs_trap", .{});
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const bb_unreach = try f.addBlock(gpa);
        const bb_mid = try f.addBlock(gpa);
        const bb_trap = try f.addBlock(gpa);
        const bb_ok = try f.addBlock(gpa);

        const c1 = try f.addBlockParam(gpa, bb0, .i1);
        const c2 = try f.addBlockParam(gpa, bb0, .i1);
        const x = try f.addBlockParam(gpa, bb0, .i64);
        _ = try f.addBrIf(gpa, bb0, c1, bb_unreach, &.{}, bb_mid, &.{});
        _ = try f.appendInst(gpa, bb_unreach, .unreach, .void, .{ .none = {} });
        _ = try f.addBrIf(gpa, bb_mid, c2, bb_trap, &.{}, bb_ok, &.{});
        _ = try f.appendInst(gpa, bb_trap, .trap, .void, .{ .none = {} });
        _ = try f.addRet(gpa, bb_ok, &.{x});

        const st = try simplify_cfg.run(gpa, &f);
        try verify_mod.verify(gpa, &f);
        try testing.expectEqual(@as(u32, 1), st.unreach_folded);
        // bb0 merged with bb_mid, bb_unreach compacted away; bb_trap & bb_ok remain!
        try testing.expectEqual(@as(usize, 3), f.blocks.items.len);
        // Ensure `.trap` survived!
        var saw_trap = false;
        for (f.blocks.items) |*blk| {
            for (blk.insts.items) |iid| {
                if (f.instConst(iid).op == .trap) saw_trap = true;
            }
        }
        try testing.expect(saw_trap);
    }

    // 2. Jump threading (`found_existing: i1` block param specialized along constant edges!)
    {
        var f = Func.init("m6_jump_threading", .{});
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const bb_a = try f.addBlock(gpa);
        const bb_b = try f.addBlock(gpa);
        const bb_dispatch = try f.addBlock(gpa);
        const bb_found = try f.addBlock(gpa);
        const bb_missing = try f.addBlock(gpa);

        const cond = try f.addBlockParam(gpa, bb0, .i1);
        const v_in = try f.addBlockParam(gpa, bb0, .i64);
        _ = try f.addBrIf(gpa, bb0, cond, bb_a, &.{}, bb_b, &.{});

        const t1 = try f.addIconst(gpa, bb_a, .i1, 1);
        const k10 = try f.addIconst(gpa, bb_a, .i64, 10);
        const va = try f.appendInst(gpa, bb_a, .add, .i64, .{ .bin = .{ .a = v_in, .b = k10 } });
        _ = try f.addJmp(gpa, bb_a, bb_dispatch, &.{ t1, va });

        const f0 = try f.addIconst(gpa, bb_b, .i1, 0);
        const k20 = try f.addIconst(gpa, bb_b, .i64, 20);
        const vb = try f.appendInst(gpa, bb_b, .add, .i64, .{ .bin = .{ .a = v_in, .b = k20 } });
        _ = try f.addJmp(gpa, bb_b, bb_dispatch, &.{ f0, vb });

        const p_found = try f.addBlockParam(gpa, bb_dispatch, .i1);
        const p_val = try f.addBlockParam(gpa, bb_dispatch, .i64);
        _ = try f.addBrIf(gpa, bb_dispatch, p_found, bb_found, &.{p_val}, bb_missing, &.{p_val});

        const fp = try f.addBlockParam(gpa, bb_found, .i64);
        const k1 = try f.addIconst(gpa, bb_found, .i64, 1);
        const rf = try f.appendInst(gpa, bb_found, .add, .i64, .{ .bin = .{ .a = fp, .b = k1 } });
        _ = try f.addRet(gpa, bb_found, &.{rf});

        const mp = try f.addBlockParam(gpa, bb_missing, .i64);
        const k2 = try f.addIconst(gpa, bb_missing, .i64, 2);
        const rm = try f.appendInst(gpa, bb_missing, .sub, .i64, .{ .bin = .{ .a = mp, .b = k2 } });
        _ = try f.addRet(gpa, bb_missing, &.{rm});

        const st = try simplify_cfg.run(gpa, &f);
        try verify_mod.verify(gpa, &f);
        // Both bb_a and bb_b threaded straight through bb_dispatch, then merged with bb_found/bb_missing!
        try testing.expect(st.jumps_threaded >= 2);
        try testing.expectEqual(@as(usize, 3), f.blocks.items.len); // bb0, bb_a+bb_found, bb_b+bb_missing!
    }
}

test "M6: gvn (domtree CSE, constant fold, mul->shl, rem_u->and, rotate recognition, pure DCE)" {
    const gpa = testing.allocator;

    var f = Func.init("m6_gvn_instcombine", .{});
    defer f.deinit(gpa);
    try f.addRetType(gpa, .i64);

    const bb0 = try f.addBlock(gpa);
    const bb1 = try f.addBlock(gpa);
    const x = try f.addBlockParam(gpa, bb0, .i64);

    // 1. Constant folding: (3 + 5) * 2 = 16
    const c3 = try f.addIconst(gpa, bb0, .i64, 3);
    const c5 = try f.addIconst(gpa, bb0, .i64, 5);
    const c2 = try f.addIconst(gpa, bb0, .i64, 2);
    const sum35 = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = c3, .b = c5 } });
    const prod16 = try f.appendInst(gpa, bb0, .mul, .i64, .{ .bin = .{ .a = sum35, .b = c2 } });

    // 2. Strength reduction: `mul x, 8` -> `shl x, 3`; `rem_u x, 16` -> `bit_and x, 15`
    const c8 = try f.addIconst(gpa, bb0, .i64, 8);
    const m8 = try f.appendInst(gpa, bb0, .mul, .i64, .{ .bin = .{ .a = x, .b = c8 } });
    const r16 = try f.appendInst(gpa, bb0, .rem_u, .i64, .{ .bin = .{ .a = m8, .b = prod16 } });

    // 3. Rotate recognition: `(x << 13) | (x >> 51)` -> `rotl(x, 13)`
    const k13 = try f.addIconst(gpa, bb0, .i64, 13);
    const k51 = try f.addIconst(gpa, bb0, .i64, 51);
    const sl = try f.appendInst(gpa, bb0, .shl, .i64, .{ .bin = .{ .a = x, .b = k13 } });
    const sr = try f.appendInst(gpa, bb0, .shr_u, .i64, .{ .bin = .{ .a = x, .b = k51 } });
    const rot = try f.appendInst(gpa, bb0, .bit_or, .i64, .{ .bin = .{ .a = sl, .b = sr } });

    // 4. Dead pure computation (must be DCE'd!)
    const dead_sub = try f.appendInst(gpa, bb0, .sub, .i64, .{ .bin = .{ .a = x, .b = c5 } });
    _ = dead_sub;

    _ = try f.addJmp(gpa, bb0, bb1, &.{});

    // 5. Dominating GVN CSE across blocks: duplicate `mul x, 8` (commutative `8 * x`) in bb1!
    const c8_dup = try f.addIconst(gpa, bb1, .i64, 8);
    const m8_dup = try f.appendInst(gpa, bb1, .mul, .i64, .{ .bin = .{ .a = c8_dup, .b = x } });
    const s1 = try f.appendInst(gpa, bb1, .add, .i64, .{ .bin = .{ .a = r16, .b = rot } });
    const s2 = try f.appendInst(gpa, bb1, .add, .i64, .{ .bin = .{ .a = s1, .b = m8_dup } });
    _ = try f.addRet(gpa, bb1, &.{s2});

    try verify_mod.verify(gpa, &f);
    var cfg = try Cfg.compute(gpa, &f);
    defer cfg.deinit(gpa);

    const st = try gvn.run(gpa, &f, &cfg);
    try verify_mod.verify(gpa, &f);

    try testing.expect(st.consts_folded >= 2);
    try testing.expect(st.insts_simplified >= 3);
    try testing.expect(st.gvn_hits >= 1);
    try testing.expect(st.dce_removed >= 3);

    // Verify zero `.mul` and zero `.rem_u` remain, and `.rotl` was synthesized!
    var saw_mul = false;
    var saw_rem = false;
    var saw_rotl = false;
    for (f.blocks.items) |*blk| {
        for (blk.insts.items) |iid| {
            const op = f.instConst(iid).op;
            if (op == .mul) saw_mul = true;
            if (op == .rem_u) saw_rem = true;
            if (op == .rotl) saw_rotl = true;
        }
    }
    try testing.expect(!saw_mul);
    try testing.expect(!saw_rem);
    try testing.expect(saw_rotl);
}

test "M6 Neon regression: tryFoldRotate u64 overflow & x86_64 isel rejects i1 shifts/rotates & mergeLinearBlocks cycle guard" {
    const gpa = testing.allocator;

    // 1. Finding #1: `(x << 13) | (x >> (maxInt(u64) - 12))` must NOT overflow u64 addition in `tryFoldRotate`.
    {
        var f = Func.init("m6_neon_rot_overflow", .{});
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);

        const bb0 = try f.addBlock(gpa);
        const x = try f.addBlockParam(gpa, bb0, .i64);
        const k13 = try f.addIconst(gpa, bb0, .i64, 13);
        // 13 + (maxInt(u64) - 12) wraps u64!
        const khuge = try f.addIconst(gpa, bb0, .i64, std.math.maxInt(u64) - 12);
        const sl = try f.appendInst(gpa, bb0, .shl, .i64, .{ .bin = .{ .a = x, .b = k13 } });
        const sr = try f.appendInst(gpa, bb0, .shr_u, .i64, .{ .bin = .{ .a = x, .b = khuge } });
        const res = try f.appendInst(gpa, bb0, .bit_or, .i64, .{ .bin = .{ .a = sl, .b = sr } });
        _ = try f.addRet(gpa, bb0, &.{res});

        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);

        _ = try gvn.run(gpa, &f, &cfg);
        try verify_mod.verify(gpa, &f);
        for (f.blocks.items[0].insts.items) |iid| {
            try testing.expect(f.instConst(iid).op != .rotl);
        }
    }

    // 2. Finding #3: unreachable cyclic block-param chain must not hang `simplify_cfg`.
    {
        var f = Func.init("m6_neon_unreach_cycle", .{});
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);

        const bb0 = try f.addBlock(gpa);
        const bb_a = try f.addBlock(gpa);
        const bb_b = try f.addBlock(gpa);
        const c0 = try f.addIconst(gpa, bb0, .i64, 0);
        _ = try f.addRet(gpa, bb0, &.{c0});

        const pa = try f.addBlockParam(gpa, bb_a, .i64);
        const pb = try f.addBlockParam(gpa, bb_b, .i64);
        _ = try f.addJmp(gpa, bb_a, bb_b, &.{pa});
        _ = try f.addJmp(gpa, bb_b, bb_a, &.{pb});

        try verify_mod.verify(gpa, &f);
        _ = try simplify_cfg.run(gpa, &f);
        try verify_mod.verify(gpa, &f);
        try testing.expectEqual(@as(usize, 1), f.blocks.items.len);
    }
}

test "M7: IR/verify/print/gvn/mem2reg for uav, arg_addr, call_arg_addr, call_ret2, vzero/vbin/vreduce" {
    const gpa = testing.allocator;

    var f = Func.init("m7_new_ops", .{});
    defer f.deinit(gpa);
    try f.addRetType(gpa, .i64);
    f.call_stack_bytes = 24;
    f.call_stack_align = 16;

    const uav_id = try f.addUav(gpa, 123, 456);
    const bb0 = try f.addBlock(gpa);

    const uav_ptr = try f.appendInst(gpa, bb0, .sym_addr, .ptr, .{ .sym = .{ .kind = .uav, .id = uav_id } });
    const arg_p = try f.appendInst(gpa, bb0, .arg_addr, .ptr, .{ .param_index = 0 });
    const carg_p = try f.appendInst(gpa, bb0, .call_arg_addr, .ptr, .{ .param_index = 0 });

    const c_in = try f.appendInst(gpa, bb0, .load, .i64, .{ .load = .{ .ptr = arg_p, .off = 0, .flags = MemFlags.fromAlign(8) } });
    _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = carg_p, .val = c_in, .off = 0, .flags = MemFlags.fromAlign(8) } });

    // 2-reg slice-returning call with fused `.call_ret2`.
    const call_id = try f.addCall(gpa, bb0, .ptr, .nav, 77, 0, &.{uav_ptr});
    const call_len = try f.appendInst(gpa, bb0, .call_ret2, .i64, .{ .un = .{ .a = call_id } });

    // Vector slot promoted by mem2reg + vzero + vbin + vreduce.
    const vslot = try f.addSlot(gpa, .{ .size = 32, .alignment = 32 });
    const vptr = try f.appendInst(gpa, bb0, .stack_addr, .ptr, .{ .slot_off = .{ .slot = vslot, .off = 0 } });
    const vz = try f.appendInst(gpa, bb0, .vzero, .v256, .{ .none = {} });
    _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = vptr, .val = vz, .off = 0, .flags = MemFlags.fromAlign(32) } });
    const vld = try f.appendInst(gpa, bb0, .load, .v256, .{ .load = .{ .ptr = vptr, .off = 0, .flags = MemFlags.fromAlign(32) } });
    const vsum = try f.appendInst(gpa, bb0, .vbin, .v256, .{ .vbin = .{ .op = .add, .elem = .i64, .a = vld, .b = vz } });
    const vred = try f.appendInst(gpa, bb0, .vreduce, .i64, .{ .vred = .{ .op = .add, .elem = .i64, .a = vsum } });

    const out = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = call_len, .b = vred } });
    _ = try f.addRet(gpa, bb0, &.{out});

    try verify_mod.verify(gpa, &f);
    var cfg = try Cfg.compute(gpa, &f);
    defer cfg.deinit(gpa);

    const m2r = try mem2reg.run(gpa, &f, &cfg);
    try testing.expectEqual(@as(u32, 1), m2r.slots_promoted);
    _ = try gvn.run(gpa, &f, &cfg);
    _ = try simplify_cfg.run(gpa, &f);
    try verify_mod.verify(gpa, &f);

    var aw: std.Io.Writer.Allocating = .init(gpa);
    defer aw.deinit();
    try print_mod.writeFunc(&aw.writer, &f, null);
    const printed = aw.written();
    try testing.expect(std.mem.indexOf(u8, printed, "uav#0") != null);
    try testing.expect(std.mem.indexOf(u8, printed, "arg_addr +0") != null);
    try testing.expect(std.mem.indexOf(u8, printed, "call_ret2") != null);
    try testing.expect(std.mem.indexOf(u8, printed, "vreduce add.i64") != null);
}

test "M8: BasicAA + nocapture local load forwarding, dead store elimination, and alias safety" {
    const gpa = testing.allocator;

    var f = Func.init("m8_local_mem_opt", .{});
    defer f.deinit(gpa);
    try f.addRetType(gpa, .i64);

    const s_local = try f.addSlot(gpa, .{ .size = 16, .alignment = 8 });
    const s_cap = try f.addSlot(gpa, .{ .size = 8, .alignment = 8 });
    const bb0 = try f.addBlock(gpa);
    const ext_ptr = try f.addBlockParam(gpa, bb0, .ptr);
    const v_a = try f.addBlockParam(gpa, bb0, .i64);
    const v_b = try f.addBlockParam(gpa, bb0, .i64);

    const p_local0 = try f.appendInst(gpa, bb0, .stack_addr, .ptr, .{ .slot_off = .{ .slot = s_local, .off = 0 } });
    const p_local8 = try f.appendInst(gpa, bb0, .stack_addr, .ptr, .{ .slot_off = .{ .slot = s_local, .off = 8 } });
    const p_cap = try f.appendInst(gpa, bb0, .stack_addr, .ptr, .{ .slot_off = .{ .slot = s_cap, .off = 0 } });

    // Pass `p_local0` to a `nocapture` call (does NOT capture `s_local`), and `p_cap` to a capturing call!
    const c_nc = try f.addCall(gpa, bb0, .void, .nav, 10, 0, &.{p_local0});
    f.instPtr(c_nc).data.call.nocapture_mask = 1;
    _ = try f.addCall(gpa, bb0, .void, .nav, 11, 0, &.{p_cap});

    // Dead store to `s_local[0]` immediately overwritten by another store to `s_local[0]`!
    _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = p_local0, .val = v_a, .off = 0, .flags = MemFlags.fromAlign(8) } });
    _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = p_local0, .val = v_b, .off = 0, .flags = MemFlags.fromAlign(8) } });

    // Store to `ext_ptr` (cannot alias non-captured `s_local`, MAY alias captured `s_cap`!)
    // and store to `s_local[8]` (disjoint offset from `s_local[0]`).
    _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = p_cap, .val = v_a, .off = 0, .flags = MemFlags.fromAlign(8) } });
    _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = ext_ptr, .val = v_a, .off = 0, .flags = MemFlags.fromAlign(8) } });
    _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = p_local8, .val = v_a, .off = 0, .flags = MemFlags.fromAlign(8) } });

    // Unrelated call (does NOT receive `s_local`): `s_local[0]` MUST survive and forward `v_b`!
    _ = try f.addCall(gpa, bb0, .void, .nav, 12, 0, &.{ext_ptr});

    // Load `s_local[0]` -> MUST forward `v_b`!
    const ld_local = try f.appendInst(gpa, bb0, .load, .i64, .{ .load = .{ .ptr = p_local0, .off = 0, .flags = MemFlags.fromAlign(8) } });
    // Load `s_cap[0]` -> MUST NOT forward (captured + `ext_ptr` store + call)!
    const ld_cap = try f.appendInst(gpa, bb0, .load, .i64, .{ .load = .{ .ptr = p_cap, .off = 0, .flags = MemFlags.fromAlign(8) } });

    const sum = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = ld_local, .b = ld_cap } });
    _ = try f.addRet(gpa, bb0, &.{sum});

    try verify_mod.verify(gpa, &f);
    var cfg = try Cfg.compute(gpa, &f);
    defer cfg.deinit(gpa);

    const stats = try licm.run(gpa, &f, &cfg);
    try verify_mod.verify(gpa, &f);

    try testing.expectEqual(@as(u32, 1), stats.dead_stores_removed);
    try testing.expectEqual(@as(u32, 1), stats.loads_forwarded);
    // `sum.a` must now be `v_b`, while `sum.b` must remain `ld_cap`!
    try testing.expectEqual(v_b, f.instConst(sum).data.bin.a);
    try testing.expectEqual(ld_cap, f.instConst(sum).data.bin.b);
}

test "M8: LICM hoists non-zero fconst, pure ops, and alias-free slot loads; blocks trapping header load" {
    const gpa = testing.allocator;

    // 1. Positive LICM test: `br_if` preheader creation + fconst + pure op + non-captured slot load across heap store.
    {
        var f = Func.init("m8_licm_hoist", .{});
        defer f.deinit(gpa);
        try f.addRetType(gpa, .f64);

        const s_map = try f.addSlot(gpa, .{ .size = 16, .alignment = 8 });
        const bb0 = try f.addBlock(gpa);
        const bb_hdr = try f.addBlock(gpa);
        const bb_exit = try f.addBlock(gpa);

        const n = try f.addBlockParam(gpa, bb0, .i64);
        const heap_ptr = try f.addBlockParam(gpa, bb0, .ptr);
        const init_v = try f.addBlockParam(gpa, bb0, .f64);

        const map_ptr = try f.appendInst(gpa, bb0, .stack_addr, .ptr, .{ .slot_off = .{ .slot = s_map, .off = 0 } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = map_ptr, .val = init_v, .off = 0, .flags = MemFlags.fromAlign(8) } });
        // Pass `map_ptr` to a `nocapture` setup call before the loop!
        const setup_call = try f.addCall(gpa, bb0, .void, .nav, 20, 0, &.{map_ptr});
        f.instPtr(setup_call).data.call.nocapture_mask = 1;

        const c0 = try f.appendInst(gpa, bb0, .iconst, .i64, .{ .imm64 = 0 });
        const gt0 = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .sgt, .a = n, .b = c0 } });
        _ = try f.addBrIf(gpa, bb0, gt0, bb_hdr, &.{ c0, init_v }, bb_exit, &.{init_v});

        const i_p = try f.addBlockParam(gpa, bb_hdr, .i64);
        const acc_p = try f.addBlockParam(gpa, bb_hdr, .f64);

        // Inside loop: heap store (does NOT alias non-captured `s_map`), non-zero fconst, invariant slot load, fadd!
        _ = try f.appendInst(gpa, bb_hdr, .store, .void, .{ .store = .{ .ptr = heap_ptr, .val = i_p, .off = 0, .flags = MemFlags.fromAlign(8) } });
        const k_half = try f.appendInst(gpa, bb_hdr, .fconst, .f64, .{ .imm64 = @bitCast(@as(f64, 0.5)) });
        const ld_map = try f.appendInst(gpa, bb_hdr, .load, .f64, .{ .load = .{ .ptr = map_ptr, .off = 0, .flags = MemFlags.fromAlign(8) } });
        const inv_sum = try f.appendInst(gpa, bb_hdr, .fadd, .f64, .{ .bin = .{ .a = ld_map, .b = k_half } });
        const acc_next = try f.appendInst(gpa, bb_hdr, .fadd, .f64, .{ .bin = .{ .a = acc_p, .b = inv_sum } });
        const c1 = try f.appendInst(gpa, bb_hdr, .iconst, .i64, .{ .imm64 = 1 });
        const i_next = try f.appendInst(gpa, bb_hdr, .add, .i64, .{ .bin = .{ .a = i_p, .b = c1 } });
        const cond = try f.appendInst(gpa, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .slt, .a = i_next, .b = n } });
        _ = try f.addBrIf(gpa, bb_hdr, cond, bb_hdr, &.{ i_next, acc_next }, bb_exit, &.{acc_next});

        const out_p = try f.addBlockParam(gpa, bb_exit, .f64);
        _ = try f.addRet(gpa, bb_exit, &.{out_p});

        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);

        const stats = try licm.run(gpa, &f, &cfg);
        try verify_mod.verify(gpa, &f);

        try testing.expectEqual(@as(u32, 1), stats.preheaders_created);
        try testing.expectEqual(@as(u32, 1), stats.loads_hoisted);
        try testing.expect(stats.insts_hoisted >= 3); // k_half, ld_map, inv_sum!
        try testing.expect(f.instConst(k_half).block != bb_hdr);
        try testing.expect(f.instConst(ld_map).block != bb_hdr);
        try testing.expect(f.instConst(inv_sum).block != bb_hdr);
    }

    // 2. Negative LICM test: non-StackSlot load AFTER a potentially-trapping `div_u` in header MUST NOT hoist!
    {
        var f = Func.init("m8_licm_trap_guard", .{});
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);

        const bb0 = try f.addBlock(gpa);
        const bb_hdr = try f.addBlock(gpa);
        const bb_exit = try f.addBlock(gpa);

        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const denom = try f.addBlockParam(gpa, bb0, .i64);
        const n = try f.addBlockParam(gpa, bb0, .i64);
        const c0 = try f.appendInst(gpa, bb0, .iconst, .i64, .{ .imm64 = 0 });
        _ = try f.addJmp(gpa, bb0, bb_hdr, &.{ c0, c0 });

        const i_p = try f.addBlockParam(gpa, bb_hdr, .i64);
        const acc_p = try f.addBlockParam(gpa, bb_hdr, .i64);
        const q = try f.appendInst(gpa, bb_hdr, .div_u, .i64, .{ .bin = .{ .a = i_p, .b = denom } });
        const ld_p = try f.appendInst(gpa, bb_hdr, .load, .i64, .{ .load = .{ .ptr = p, .off = 0, .flags = MemFlags.fromAlign(8) } });
        const s1 = try f.appendInst(gpa, bb_hdr, .add, .i64, .{ .bin = .{ .a = acc_p, .b = q } });
        const acc_next = try f.appendInst(gpa, bb_hdr, .add, .i64, .{ .bin = .{ .a = s1, .b = ld_p } });
        const c1 = try f.appendInst(gpa, bb_hdr, .iconst, .i64, .{ .imm64 = 1 });
        const i_next = try f.appendInst(gpa, bb_hdr, .add, .i64, .{ .bin = .{ .a = i_p, .b = c1 } });
        const cond = try f.appendInst(gpa, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .slt, .a = i_next, .b = n } });
        _ = try f.addBrIf(gpa, bb_hdr, cond, bb_hdr, &.{ i_next, acc_next }, bb_exit, &.{acc_next});

        const out_p = try f.addBlockParam(gpa, bb_exit, .i64);
        _ = try f.addRet(gpa, bb_exit, &.{out_p});

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);

        const stats = try licm.run(gpa, &f, &cfg);
        try verify_mod.verify(gpa, &f);
        try testing.expectEqual(@as(u32, 0), stats.loads_hoisted);
        try testing.expectEqual(bb_hdr, f.instConst(ld_p).block);
    }
}

test "M8: SSA-sound Loop Unswitching clones loop, specializes br_if, and simplifies cleanly" {
    const gpa = testing.allocator;

    var f = Func.init("m8_loop_unswitch", .{});
    defer f.deinit(gpa);
    try f.addRetType(gpa, .i64);

    const bb0 = try f.addBlock(gpa);
    const bb_hdr = try f.addBlock(gpa);
    const bb_then = try f.addBlock(gpa);
    const bb_else = try f.addBlock(gpa);
    const bb_latch = try f.addBlock(gpa);
    const bb_exit = try f.addBlock(gpa);

    const n = try f.addBlockParam(gpa, bb0, .i64);
    const flag = try f.addBlockParam(gpa, bb0, .i1);
    const c0 = try f.appendInst(gpa, bb0, .iconst, .i64, .{ .imm64 = 0 });
    _ = try f.addJmp(gpa, bb0, bb_hdr, &.{ c0, c0 });

    const i_p = try f.addBlockParam(gpa, bb_hdr, .i64);
    const acc_p = try f.addBlockParam(gpa, bb_hdr, .i64);
    _ = try f.addBrIf(gpa, bb_hdr, flag, bb_then, &.{}, bb_else, &.{});

    const k3 = try f.appendInst(gpa, bb_then, .iconst, .i64, .{ .imm64 = 3 });
    const a_t = try f.appendInst(gpa, bb_then, .add, .i64, .{ .bin = .{ .a = acc_p, .b = k3 } });
    _ = try f.addJmp(gpa, bb_then, bb_latch, &.{a_t});

    const k7 = try f.appendInst(gpa, bb_else, .iconst, .i64, .{ .imm64 = 7 });
    const a_e = try f.appendInst(gpa, bb_else, .add, .i64, .{ .bin = .{ .a = acc_p, .b = k7 } });
    _ = try f.addJmp(gpa, bb_else, bb_latch, &.{a_e});

    const acc_next = try f.addBlockParam(gpa, bb_latch, .i64);
    const k1 = try f.appendInst(gpa, bb_latch, .iconst, .i64, .{ .imm64 = 1 });
    const i_next = try f.appendInst(gpa, bb_latch, .add, .i64, .{ .bin = .{ .a = i_p, .b = k1 } });
    const cond = try f.appendInst(gpa, bb_latch, .icmp, .i1, .{ .icmp = .{ .cond = .slt, .a = i_next, .b = n } });
    _ = try f.addBrIf(gpa, bb_latch, cond, bb_hdr, &.{ i_next, acc_next }, bb_exit, &.{acc_next});

    const out_p = try f.addBlockParam(gpa, bb_exit, .i64);
    _ = try f.addRet(gpa, bb_exit, &.{out_p});

    try verify_mod.verify(gpa, &f);
    var cfg = try Cfg.compute(gpa, &f);
    defer cfg.deinit(gpa);

    const stats = try licm.run(gpa, &f, &cfg);
    try verify_mod.verify(gpa, &f);
    try testing.expectEqual(@as(u32, 1), stats.loops_unswitched);

    // Post-unswitch simplify_cfg + gvn should collapse the invariant branches inside BOTH loops!
    const scfg = try simplify_cfg.run(gpa, &f);
    try testing.expect(scfg.branches_folded >= 2);
    cfg.deinit(gpa);
    cfg = try Cfg.compute(gpa, &f);
    _ = try gvn.run(gpa, &f, &cfg);
    _ = try simplify_cfg.run(gpa, &f);
    try verify_mod.verify(gpa, &f);

    // Entry block `bb0` should now branch on `flag`, and there should be 2 specialized loops!
    cfg.deinit(gpa);
    cfg = try Cfg.compute(gpa, &f);
    try testing.expectEqual(@as(usize, 2), cfg.loops.len);
}

test "M8: Virtual-register mach_licm hoists hoistable ops on x86 and ARM64 mock targets" {
    const gpa = testing.allocator;
    const r0 = mach.PhysReg.fromIndex(0);
    const f0 = mach.PhysReg.fromIndex(0);

    // 1. ARM64 3-addr mock target: hoist an `is_hoistable` `fmov_imm` out of a call-free loop!
    {
        var vf = mach.VFunc.init("m8_mach_licm_arm64", mock_arm64_target);
        defer vf.deinit(gpa);

        const bb0 = try vf.addBlock(gpa);
        const bb_hdr = try vf.addBlock(gpa);
        const bb_exit = try vf.addBlock(gpa);
        vf.block(bb_hdr).loop_depth = 1;

        const n = try vf.addVReg(gpa, .gp, 8);
        const f_init = try vf.addVReg(gpa, .fp, 8);
        _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.entry_args), &.{
            .{ .vreg = n, .kind = .def, .constraint = .{ .fixed = r0 } },
            .{ .vreg = f_init, .kind = .def, .constraint = .{ .fixed = f0 } },
        }, .{});
        const zero = try vf.addVReg(gpa, .gp, 8);
        const one = try vf.addVReg(gpa, .gp, 8);
        _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.mov_imm), &.{.{ .vreg = zero, .kind = .def }}, .{ .payload = 0 });
        _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.mov_imm), &.{.{ .vreg = one, .kind = .def }}, .{ .payload = 1 });
        _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.jmp), &.{}, .{ .flags = .{ .is_terminator = true } });
        try vf.addEdge(gpa, bb0, bb_hdr, &.{ zero, f_init });

        const i_p = try vf.addBlockParam(gpa, bb_hdr, .gp, 8);
        const acc_p = try vf.addBlockParam(gpa, bb_hdr, .fp, 8);
        const k_fp = try vf.addVReg(gpa, .fp, 8);
        const acc_next = try vf.addVReg(gpa, .fp, 8);
        const i_next = try vf.addVReg(gpa, .gp, 8);
        const cond = try vf.addVReg(gpa, .gp, 8);
        const k_inst = try vf.appendInst(gpa, bb_hdr, @backingInt(MockOp.fmov_imm), &.{
            .{ .vreg = k_fp, .kind = .def },
        }, .{ .flags = .{ .is_hoistable = true }, .payload = 7 });
        _ = try vf.appendInst(gpa, bb_hdr, @backingInt(MockOp.fadd3), &.{
            .{ .vreg = acc_next, .kind = .def },
            .{ .vreg = acc_p, .kind = .use },
            .{ .vreg = k_fp, .kind = .use },
        }, .{});
        _ = try vf.appendInst(gpa, bb_hdr, @backingInt(MockOp.add3), &.{
            .{ .vreg = i_next, .kind = .def },
            .{ .vreg = i_p, .kind = .use },
            .{ .vreg = one, .kind = .use },
        }, .{});
        _ = try vf.appendInst(gpa, bb_hdr, @backingInt(MockOp.cmp_lt), &.{
            .{ .vreg = cond, .kind = .def },
            .{ .vreg = i_next, .kind = .use },
            .{ .vreg = n, .kind = .use },
        }, .{});
        _ = try vf.appendInst(gpa, bb_hdr, @backingInt(MockOp.br_if), &.{
            .{ .vreg = cond, .kind = .use },
        }, .{ .flags = .{ .is_terminator = true } });
        try vf.addEdge(gpa, bb_hdr, bb_hdr, &.{ i_next, acc_next });
        try vf.addEdge(gpa, bb_hdr, bb_exit, &.{acc_next});

        const out_fp = try vf.addBlockParam(gpa, bb_exit, .fp, 8);
        _ = try vf.appendInst(gpa, bb_exit, @backingInt(MockOp.ret_fp), &.{
            .{ .vreg = out_fp, .kind = .use, .constraint = .{ .fixed = f0 } },
        }, .{ .flags = .{ .is_terminator = true, .is_ret = true } });

        const st = try mach_licm.run(gpa, &vf);
        try testing.expectEqual(@as(u32, 1), st.insts_hoisted);
        // Verify `k_inst` is now in `bb0` before `jmp`!
        const bb0_insts = vf.blockConst(bb0).insts.items;
        try testing.expectEqual(k_inst, bb0_insts[bb0_insts.len - 2]);

        var alloc = try regalloc.allocate(gpa, &vf);
        defer alloc.deinit(gpa);
        // f_init=10 + 5 * 7 = 45!
        const got = try verifyAndRunAllocated(gpa, &vf, &alloc, &.{5}, &.{10});
        try testing.expectEqual(@as(u64, 45), got);
    }

    // 2. Call-containing loop: `mach_licm` must NOT hoist across a call!
    {
        var vf = mach.VFunc.init("m8_mach_licm_call_skip", mock_x86_target);
        defer vf.deinit(gpa);

        const bb0 = try vf.addBlock(gpa);
        const bb_hdr = try vf.addBlock(gpa);
        const bb_exit = try vf.addBlock(gpa);
        vf.block(bb_hdr).loop_depth = 1;

        const n = try vf.addVReg(gpa, .gp, 8);
        _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.entry_args), &.{
            .{ .vreg = n, .kind = .def, .constraint = .{ .fixed = r0 } },
        }, .{});
        const zero = try vf.addVReg(gpa, .gp, 8);
        _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.mov_imm), &.{.{ .vreg = zero, .kind = .def }}, .{ .payload = 0 });
        _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.jmp), &.{}, .{ .flags = .{ .is_terminator = true } });
        try vf.addEdge(gpa, bb0, bb_hdr, &.{zero});

        const i_p = try vf.addBlockParam(gpa, bb_hdr, .gp, 8);
        const k = try vf.addVReg(gpa, .gp, 8);
        const c_res = try vf.addVReg(gpa, .gp, 8);
        _ = try vf.appendInst(gpa, bb_hdr, @backingInt(MockOp.mov_imm), &.{
            .{ .vreg = k, .kind = .def },
        }, .{ .flags = .{ .is_hoistable = true }, .payload = 42 });
        _ = try vf.appendInst(gpa, bb_hdr, @backingInt(MockOp.call_fn), &.{
            .{ .vreg = c_res, .kind = .def, .constraint = .{ .fixed = r0 } },
            .{ .vreg = i_p, .kind = .use, .constraint = .{ .fixed = r0 } },
            .{ .vreg = k, .kind = .use, .constraint = .{ .fixed = mach.PhysReg.fromIndex(1) } },
        }, .{
            .flags = .{ .is_call = true },
            .clobbers_gp = mock_x86_target.gp_caller_saved,
        });
        const cond = try vf.addVReg(gpa, .gp, 8);
        _ = try vf.appendInst(gpa, bb_hdr, @backingInt(MockOp.cmp_lt), &.{
            .{ .vreg = cond, .kind = .def },
            .{ .vreg = c_res, .kind = .use },
            .{ .vreg = n, .kind = .use },
        }, .{});
        _ = try vf.appendInst(gpa, bb_hdr, @backingInt(MockOp.br_if), &.{
            .{ .vreg = cond, .kind = .use },
        }, .{ .flags = .{ .is_terminator = true } });
        try vf.addEdge(gpa, bb_hdr, bb_hdr, &.{c_res});
        try vf.addEdge(gpa, bb_hdr, bb_exit, &.{c_res});

        const out_p = try vf.addBlockParam(gpa, bb_exit, .gp, 8);
        _ = try vf.appendInst(gpa, bb_exit, @backingInt(MockOp.ret_gp), &.{
            .{ .vreg = out_p, .kind = .use, .constraint = .{ .fixed = r0 } },
        }, .{ .flags = .{ .is_terminator = true, .is_ret = true } });

        const st = try mach_licm.run(gpa, &vf);
        try testing.expectEqual(@as(u32, 0), st.insts_hoisted);
    }
}

test "M8 Neon regressions: atomic/volatile load barrier, 32-bit negative ptr_add, icmp capture, escaped/arg_area slots" {
    const gpa = testing.allocator;

    // 1. [Critical] Atomic/volatile load must invalidate load-forwarding entries in runLocalMemOpt!
    {
        var f = Func.init("m8_neon_atomic_load_barrier", .{});
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);

        const bb0 = try f.addBlock(gpa);
        const data_p = try f.addBlockParam(gpa, bb0, .ptr);
        const flag_p = try f.addBlockParam(gpa, bb0, .ptr);

        const pre = try f.appendInst(gpa, bb0, .load, .i64, .{ .load = .{ .ptr = data_p, .off = 0, .flags = MemFlags.fromAlign(8) } });
        _ = try f.appendInst(gpa, bb0, .load, .i32, .{ .load = .{ .ptr = flag_p, .off = 0, .flags = .{ .align_log2 = 2, .is_atomic = true } } });
        const post = try f.appendInst(gpa, bb0, .load, .i64, .{ .load = .{ .ptr = data_p, .off = 0, .flags = MemFlags.fromAlign(8) } });
        const sum = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = pre, .b = post } });
        _ = try f.addRet(gpa, bb0, &.{sum});

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        const stats = try licm.run(gpa, &f, &cfg);
        try verify_mod.verify(gpa, &f);

        try testing.expectEqual(@as(u32, 0), stats.loads_forwarded);
        try testing.expectEqual(post, f.instConst(sum).data.bin.b);
    }

    // 2. [High] 32-bit target negative `ptr_add` offset (`0xffff_fffc` == -4) must alias `slot + 4`!
    {
        var f = Func.init("m8_neon_ptr32_neg_offset", .{ .ptr_bits = 32, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i32);

        const s0 = try f.addSlot(gpa, .{ .size = 16, .alignment = 4 });
        const bb0 = try f.addBlock(gpa);
        const v1 = try f.addBlockParam(gpa, bb0, .i32);
        const v2 = try f.addBlockParam(gpa, bb0, .i32);

        const p8 = try f.appendInst(gpa, bb0, .stack_addr, .ptr, .{ .slot_off = .{ .slot = s0, .off = 8 } });
        const neg4 = try f.appendInst(gpa, bb0, .iconst, .i32, .{ .imm64 = 0xffff_fffc });
        const p4_via_sub = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = p8, .b = neg4 } });
        const p4_direct = try f.appendInst(gpa, bb0, .stack_addr, .ptr, .{ .slot_off = .{ .slot = s0, .off = 4 } });

        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = p4_direct, .val = v1, .off = 0, .flags = MemFlags.fromAlign(4) } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = p4_via_sub, .val = v2, .off = 0, .flags = MemFlags.fromAlign(4) } });
        const ld = try f.appendInst(gpa, bb0, .load, .i32, .{ .load = .{ .ptr = p4_direct, .off = 0, .flags = MemFlags.fromAlign(4) } });
        _ = try f.addRet(gpa, bb0, &.{ld});

        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);

        var aa = try licm.AliasCtx.compute(gpa, &f, &cfg);
        defer aa.deinit(gpa);
        try testing.expect(aa.mayAlias(p4_via_sub, 0, 4, p4_direct, 0, 4));
        try testing.expect(aa.sameExactLoc(p4_via_sub, 0, p4_direct, 0));

        _ = try licm.run(gpa, &f, &cfg);
        try verify_mod.verify(gpa, &f);
        const ret_id = f.blockConst(bb0).terminator().?;
        // Must return `v2` (from `p4_via_sub`), NEVER stale `v1`!
        try testing.expectEqual(v2, f.extraInsts(f.instConst(ret_id).data.ret.vals)[0]);
    }

    // 3. [High] Non-null pointer `icmp` must mark stack slot captured (null check does not)!
    {
        var f = Func.init("m8_neon_icmp_capture", .{});
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);

        const s_cmp = try f.addSlot(gpa, .{ .size = 8, .alignment = 8 });
        const s_null = try f.addSlot(gpa, .{ .size = 8, .alignment = 8 });
        const bb0 = try f.addBlock(gpa);
        const guess = try f.addBlockParam(gpa, bb0, .ptr);
        const v1 = try f.addBlockParam(gpa, bb0, .i64);
        const v2 = try f.addBlockParam(gpa, bb0, .i64);

        const p_cmp = try f.appendInst(gpa, bb0, .stack_addr, .ptr, .{ .slot_off = .{ .slot = s_cmp, .off = 0 } });
        const p_null = try f.appendInst(gpa, bb0, .stack_addr, .ptr, .{ .slot_off = .{ .slot = s_null, .off = 0 } });
        const zero_p = try f.appendInst(gpa, bb0, .iconst, .ptr, .{ .imm64 = 0 });

        _ = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = p_cmp, .b = guess } });
        _ = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = p_null, .b = zero_p } });

        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = p_cmp, .val = v1, .off = 0, .flags = MemFlags.fromAlign(8) } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = guess, .val = v2, .off = 0, .flags = MemFlags.fromAlign(8) } });
        const ld = try f.appendInst(gpa, bb0, .load, .i64, .{ .load = .{ .ptr = p_cmp, .off = 0, .flags = MemFlags.fromAlign(8) } });
        _ = try f.addRet(gpa, bb0, &.{ld});

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var aa = try licm.AliasCtx.compute(gpa, &f, &cfg);
        defer aa.deinit(gpa);
        try testing.expect(aa.slot_captured[s_cmp.index()]);
        try testing.expect(!aa.slot_captured[s_null.index()]);
        try testing.expect(aa.mayAlias(p_cmp, 0, 8, guess, 0, 8));

        const stats = try licm.run(gpa, &f, &cfg);
        try testing.expectEqual(@as(u32, 0), stats.loads_forwarded);
    }

    // 4. [Medium] `StackSlot.escaped` and `StackSlot.is_arg_area` must be treated as captured!
    {
        var f = Func.init("m8_neon_slot_flags", .{});
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);

        const s_esc = try f.addSlot(gpa, .{ .size = 8, .alignment = 8, .escaped = true });
        const s_arg = try f.addSlot(gpa, .{ .size = 8, .alignment = 8, .is_arg_area = true });
        const bb0 = try f.addBlock(gpa);
        const unk = try f.addBlockParam(gpa, bb0, .ptr);

        const p_esc = try f.appendInst(gpa, bb0, .stack_addr, .ptr, .{ .slot_off = .{ .slot = s_esc, .off = 0 } });
        const p_arg = try f.appendInst(gpa, bb0, .stack_addr, .ptr, .{ .slot_off = .{ .slot = s_arg, .off = 0 } });
        const p_area = try f.appendInst(gpa, bb0, .arg_addr, .ptr, .{ .param_index = 0 });
        const v_esc = try f.appendInst(gpa, bb0, .load, .i64, .{ .load = .{ .ptr = p_esc, .off = 0, .flags = MemFlags.fromAlign(8) } });
        const v_arg = try f.appendInst(gpa, bb0, .load, .i64, .{ .load = .{ .ptr = p_arg, .off = 0, .flags = MemFlags.fromAlign(8) } });
        const sum = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = v_esc, .b = v_arg } });
        _ = try f.addRet(gpa, bb0, &.{sum});

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var aa = try licm.AliasCtx.compute(gpa, &f, &cfg);
        defer aa.deinit(gpa);

        try testing.expect(aa.slot_captured[s_esc.index()]);
        try testing.expect(aa.slot_captured[s_arg.index()]);
        try testing.expect(aa.mayAlias(p_esc, 0, 8, unk, 0, 8));
        try testing.expect(aa.mayAlias(p_arg, 0, 8, p_area, 0, 8));
    }
}

test "M9: RegAlloc hot-loop RPO layout, block-param coalescing, and zero-spill rematerialization" {
    const gpa = testing.allocator;
    const r0 = mach.PhysReg.fromIndex(0);

    // 1. Hot-loop RPO layout: loop body (`loop_depth=1`) MUST be placed immediately after header before exit (`loop_depth=0`)!
    //    AND 6 rematerializable constants in 4-GPR mock x86 target MUST allocate with ZERO spill slots!
    {
        var vf = mach.VFunc.init("m9_remat_and_rpo", mock_x86_target);
        defer vf.deinit(gpa);

        const bb0 = try vf.addBlock(gpa);
        const bb_hdr = try vf.addBlock(gpa);
        const bb_body = try vf.addBlock(gpa);
        const bb_exit = try vf.addBlock(gpa);
        vf.block(bb_hdr).loop_depth = 1;
        vf.block(bb_body).loop_depth = 1;

        const n = try vf.addVReg(gpa, .gp, 8);
        _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.entry_args), &.{
            .{ .vreg = n, .kind = .def, .constraint = .{ .fixed = r0 } },
        }, .{});

        // 6 `is_remat` constants (> 4 GPRs!) live all the way into `bb_exit`!
        var ks: [6]mach.VReg = undefined;
        for (0..6) |i| {
            ks[i] = try vf.addVReg(gpa, .gp, 8);
            _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.mov_imm), &.{
                .{ .vreg = ks[i], .kind = .def },
            }, .{ .flags = .{ .is_remat = true }, .payload = @intCast(10 + i) });
        }
        const zero = try vf.addVReg(gpa, .gp, 8);
        _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.mov_imm), &.{
            .{ .vreg = zero, .kind = .def },
        }, .{ .flags = .{ .is_remat = true }, .payload = 0 });
        _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.jmp), &.{}, .{ .flags = .{ .is_terminator = true } });
        try vf.addEdge(gpa, bb0, bb_hdr, &.{ zero, zero });

        const i_p = try vf.addBlockParam(gpa, bb_hdr, .gp, 8);
        const acc_p = try vf.addBlockParam(gpa, bb_hdr, .gp, 8);
        const cond = try vf.addVReg(gpa, .gp, 8);
        _ = try vf.appendInst(gpa, bb_hdr, @backingInt(MockOp.cmp_lt), &.{
            .{ .vreg = cond, .kind = .def },
            .{ .vreg = i_p, .kind = .use },
            .{ .vreg = n, .kind = .use },
        }, .{});
        _ = try vf.appendInst(gpa, bb_hdr, @backingInt(MockOp.br_if), &.{
            .{ .vreg = cond, .kind = .use },
        }, .{ .flags = .{ .is_terminator = true } });
        try vf.addEdge(gpa, bb_hdr, bb_body, &.{});
        try vf.addEdge(gpa, bb_hdr, bb_exit, &.{acc_p});

        const one = try vf.addVReg(gpa, .gp, 8);
        _ = try vf.appendInst(gpa, bb_body, @backingInt(MockOp.mov_imm), &.{
            .{ .vreg = one, .kind = .def },
        }, .{ .flags = .{ .is_remat = true }, .payload = 1 });
        const acc_next = try vf.addVReg(gpa, .gp, 8);
        const i_next = try vf.addVReg(gpa, .gp, 8);
        _ = try vf.appendInst(gpa, bb_body, @backingInt(MockOp.add2), &.{
            .{ .vreg = acc_next, .kind = .def, .constraint = .{ .tied = 1 } },
            .{ .vreg = acc_p, .kind = .use },
            .{ .vreg = one, .kind = .use },
        }, .{});
        _ = try vf.appendInst(gpa, bb_body, @backingInt(MockOp.add2), &.{
            .{ .vreg = i_next, .kind = .def, .constraint = .{ .tied = 1 } },
            .{ .vreg = i_p, .kind = .use },
            .{ .vreg = one, .kind = .use },
        }, .{});
        _ = try vf.appendInst(gpa, bb_body, @backingInt(MockOp.jmp), &.{}, .{ .flags = .{ .is_terminator = true } });
        try vf.addEdge(gpa, bb_body, bb_hdr, &.{ i_next, acc_next });

        // Exit: sum all 6 rematerializable constants into `out_acc`!
        const out_acc = try vf.addBlockParam(gpa, bb_exit, .gp, 8);
        var cur_v = out_acc;
        for (0..6) |i| {
            const nxt = try vf.addVReg(gpa, .gp, 8);
            _ = try vf.appendInst(gpa, bb_exit, @backingInt(MockOp.add2), &.{
                .{ .vreg = nxt, .kind = .def, .constraint = .{ .tied = 1 } },
                .{ .vreg = cur_v, .kind = .use },
                .{ .vreg = ks[i], .kind = .use },
            }, .{});
            cur_v = nxt;
        }
        _ = try vf.appendInst(gpa, bb_exit, @backingInt(MockOp.ret_gp), &.{
            .{ .vreg = cur_v, .kind = .use, .constraint = .{ .fixed = r0 } },
        }, .{ .flags = .{ .is_terminator = true, .is_ret = true } });

        var alloc = try regalloc.allocate(gpa, &vf);
        defer alloc.deinit(gpa);

        // Hot-loop RPO layout: bb0, bb_hdr, bb_body, bb_exit (body immediately after hdr!).
        try testing.expectEqual(bb_hdr, alloc.rpo_blocks[1]);
        try testing.expectEqual(bb_body, alloc.rpo_blocks[2]);
        try testing.expectEqual(bb_exit, alloc.rpo_blocks[3]);

        // Zero spill slots allocated: all excess `is_remat` constants rematerialized!
        try testing.expectEqual(@as(usize, 0), alloc.spill_slots.len);
        var remat_count: usize = 0;
        for (alloc.vreg_homes) |h| {
            if (h == .remat) remat_count += 1;
        }
        try testing.expect(remat_count >= 5);

        // Verify concrete execution: 5 * 1 + (10+11+12+13+14+15) = 5 + 75 = 80!
        const got = try verifyAndRunAllocated(gpa, &vf, &alloc, &.{5}, &.{});
        try testing.expectEqual(@as(u64, 80), got);
    }

    // 2. ARM64 3-addr mock target: block-param coalescing eliminates backedge moves!
    {
        var vf = mach.VFunc.init("m9_arm64_coalesce", mock_arm64_target);
        defer vf.deinit(gpa);

        const bb0 = try vf.addBlock(gpa);
        const bb_hdr = try vf.addBlock(gpa);
        const bb_exit = try vf.addBlock(gpa);
        vf.block(bb_hdr).loop_depth = 1;

        const n = try vf.addVReg(gpa, .gp, 8);
        _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.entry_args), &.{
            .{ .vreg = n, .kind = .def, .constraint = .{ .fixed = r0 } },
        }, .{});
        const zero = try vf.addVReg(gpa, .gp, 8);
        const one = try vf.addVReg(gpa, .gp, 8);
        _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.mov_imm), &.{.{ .vreg = zero, .kind = .def }}, .{ .flags = .{ .is_remat = true }, .payload = 0 });
        _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.mov_imm), &.{.{ .vreg = one, .kind = .def }}, .{ .flags = .{ .is_remat = true }, .payload = 1 });
        _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.jmp), &.{}, .{ .flags = .{ .is_terminator = true } });
        try vf.addEdge(gpa, bb0, bb_hdr, &.{ zero, zero });

        const i_p = try vf.addBlockParam(gpa, bb_hdr, .gp, 8);
        const acc_p = try vf.addBlockParam(gpa, bb_hdr, .gp, 8);
        const acc_next = try vf.addVReg(gpa, .gp, 8);
        const i_next = try vf.addVReg(gpa, .gp, 8);
        const cond = try vf.addVReg(gpa, .gp, 8);
        _ = try vf.appendInst(gpa, bb_hdr, @backingInt(MockOp.add3), &.{
            .{ .vreg = acc_next, .kind = .def },
            .{ .vreg = acc_p, .kind = .use },
            .{ .vreg = i_p, .kind = .use },
        }, .{});
        _ = try vf.appendInst(gpa, bb_hdr, @backingInt(MockOp.add3), &.{
            .{ .vreg = i_next, .kind = .def },
            .{ .vreg = i_p, .kind = .use },
            .{ .vreg = one, .kind = .use },
        }, .{});
        _ = try vf.appendInst(gpa, bb_hdr, @backingInt(MockOp.cmp_lt), &.{
            .{ .vreg = cond, .kind = .def },
            .{ .vreg = i_next, .kind = .use },
            .{ .vreg = n, .kind = .use },
        }, .{});
        _ = try vf.appendInst(gpa, bb_hdr, @backingInt(MockOp.br_if), &.{
            .{ .vreg = cond, .kind = .use },
        }, .{ .flags = .{ .is_terminator = true } });
        try vf.addEdge(gpa, bb_hdr, bb_hdr, &.{ i_next, acc_next });
        try vf.addEdge(gpa, bb_hdr, bb_exit, &.{acc_next});

        const out_p = try vf.addBlockParam(gpa, bb_exit, .gp, 8);
        _ = try vf.appendInst(gpa, bb_exit, @backingInt(MockOp.ret_gp), &.{
            .{ .vreg = out_p, .kind = .use, .constraint = .{ .fixed = r0 } },
        }, .{ .flags = .{ .is_terminator = true, .is_ret = true } });

        var alloc = try regalloc.allocate(gpa, &vf);
        defer alloc.deinit(gpa);

        // 0+1+2+3+4+5 = 15!
        const got = try verifyAndRunAllocated(gpa, &vf, &alloc, &.{6}, &.{});
        try testing.expectEqual(@as(u64, 15), got);
    }

    // 3. Lifetime-hole coalescing: `i_p` is live in `bb_exit` (post-loop), so its flat interval
    //    spans past `bb_body`, yet `i_next` MUST coalesce into `i_p`'s reg (0 backedge moves!)
    //    while `v_keep` (used AFTER `v_new` in `bb_body`) MUST NOT be clobbered!
    {
        var vf = mach.VFunc.init("m9_lifetime_hole_coalesce", mock_arm64_target);
        defer vf.deinit(gpa);

        const bb0 = try vf.addBlock(gpa);
        const bb_hdr = try vf.addBlock(gpa);
        const bb_body = try vf.addBlock(gpa);
        const bb_exit = try vf.addBlock(gpa);
        vf.block(bb_hdr).loop_depth = 1;
        vf.block(bb_body).loop_depth = 1;

        const n = try vf.addVReg(gpa, .gp, 8);
        _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.entry_args), &.{
            .{ .vreg = n, .kind = .def, .constraint = .{ .fixed = r0 } },
        }, .{});
        const zero = try vf.addVReg(gpa, .gp, 8);
        const one = try vf.addVReg(gpa, .gp, 8);
        _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.mov_imm), &.{.{ .vreg = zero, .kind = .def }}, .{ .flags = .{ .is_remat = true }, .payload = 0 });
        _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.mov_imm), &.{.{ .vreg = one, .kind = .def }}, .{ .flags = .{ .is_remat = true }, .payload = 1 });
        _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.jmp), &.{}, .{ .flags = .{ .is_terminator = true } });
        try vf.addEdge(gpa, bb0, bb_hdr, &.{ zero, zero });

        const i_p = try vf.addBlockParam(gpa, bb_hdr, .gp, 8);
        const acc_p = try vf.addBlockParam(gpa, bb_hdr, .gp, 8);
        const cond = try vf.addVReg(gpa, .gp, 8);
        _ = try vf.appendInst(gpa, bb_hdr, @backingInt(MockOp.cmp_lt), &.{
            .{ .vreg = cond, .kind = .def },
            .{ .vreg = i_p, .kind = .use },
            .{ .vreg = n, .kind = .use },
        }, .{});
        _ = try vf.appendInst(gpa, bb_hdr, @backingInt(MockOp.br_if), &.{
            .{ .vreg = cond, .kind = .use },
        }, .{ .flags = .{ .is_terminator = true } });
        try vf.addEdge(gpa, bb_hdr, bb_body, &.{});
        // Pass BOTH `i_p` and `acc_p` to `bb_exit` so their flat intervals extend past `bb_body`!
        try vf.addEdge(gpa, bb_hdr, bb_exit, &.{ i_p, acc_p });

        const acc_next = try vf.addVReg(gpa, .gp, 8);
        const i_next = try vf.addVReg(gpa, .gp, 8);
        _ = try vf.appendInst(gpa, bb_body, @backingInt(MockOp.add3), &.{
            .{ .vreg = acc_next, .kind = .def },
            .{ .vreg = acc_p, .kind = .use },
            .{ .vreg = i_p, .kind = .use },
        }, .{});
        _ = try vf.appendInst(gpa, bb_body, @backingInt(MockOp.add3), &.{
            .{ .vreg = i_next, .kind = .def },
            .{ .vreg = i_p, .kind = .use },
            .{ .vreg = one, .kind = .use },
        }, .{});
        _ = try vf.appendInst(gpa, bb_body, @backingInt(MockOp.jmp), &.{}, .{ .flags = .{ .is_terminator = true } });
        try vf.addEdge(gpa, bb_body, bb_hdr, &.{ i_next, acc_next });

        const exit_i = try vf.addBlockParam(gpa, bb_exit, .gp, 8);
        const exit_acc = try vf.addBlockParam(gpa, bb_exit, .gp, 8);
        const final_sum = try vf.addVReg(gpa, .gp, 8);
        _ = try vf.appendInst(gpa, bb_exit, @backingInt(MockOp.add3), &.{
            .{ .vreg = final_sum, .kind = .def },
            .{ .vreg = exit_i, .kind = .use },
            .{ .vreg = exit_acc, .kind = .use },
        }, .{});
        _ = try vf.appendInst(gpa, bb_exit, @backingInt(MockOp.ret_gp), &.{
            .{ .vreg = final_sum, .kind = .use, .constraint = .{ .fixed = r0 } },
        }, .{ .flags = .{ .is_terminator = true, .is_ret = true } });

        var alloc = try regalloc.allocate(gpa, &vf);
        defer alloc.deinit(gpa);

        // Both `i_next` and `acc_next` MUST coalesce into `i_p` and `acc_p` -> 0 backedge edits!
        try testing.expect(alloc.vreg_homes[i_next.index()].eql(alloc.vreg_homes[i_p.index()]));
        try testing.expect(alloc.vreg_homes[acc_next.index()].eql(alloc.vreg_homes[acc_p.index()]));
        try testing.expectEqual(@as(usize, 0), alloc.edgeEdits(bb_body, 0).len);

        // n=6: exit_i=6, exit_acc=0+1+2+3+4+5=15 -> 21!
        const got = try verifyAndRunAllocated(gpa, &vf, &alloc, &.{6}, &.{});
        try testing.expectEqual(@as(u64, 21), got);
        // n=0: exit_i=0, exit_acc=0 -> 0!
        const got0 = try verifyAndRunAllocated(gpa, &vf, &alloc, &.{0}, &.{});
        try testing.expectEqual(@as(u64, 0), got0);
    }

    // 4. Neon M9 #2: `resolveParallelCopies` with `scratch <- spill_0` blocking `spill_0 <- remat`
    //    and `spill_0 <- spill_1` must terminate and preserve `scratch` without clobbering it!
    {
        var vf = mach.VFunc.init("m9_neon_pcopy_scratch_remat", mock_x86_target);
        defer vf.deinit(gpa);
        const bb0 = try vf.addBlock(gpa);
        const k42 = try vf.addVReg(gpa, .gp, 8);
        const remat_iid = try vf.appendInst(gpa, bb0, @backingInt(MockOp.mov_imm), &.{
            .{ .vreg = k42, .kind = .def },
        }, .{ .flags = .{ .is_remat = true }, .payload = 42 });

        var slots: std.ArrayListUnmanaged(regalloc.SpillSlotInfo) = .empty;
        defer slots.deinit(gpa);
        try slots.append(gpa, .{ .size = 8, .alignment = 8 });
        try slots.append(gpa, .{ .size = 8, .alignment = 8 });
        var tmp_slot: mach.SpillSlot = .none;
        var edits: std.ArrayListUnmanaged(regalloc.Edit) = .empty;
        defer edits.deinit(gpa);

        const scratch = mock_x86_target.scratch_gp;
        const s0 = mach.SpillSlot.fromIndex(0);
        const s1 = mach.SpillSlot.fromIndex(1);

        // Case A: `{ scratch <- s0, s0 <- remat(42) }`
        try regalloc.resolveParallelCopies(gpa, mock_x86_target, &.{
            .{ .class = .gp, .dst = .{ .reg = scratch }, .src = .{ .spill = s0 }, .byte_size = 8 },
            .{ .class = .gp, .dst = .{ .spill = s0 }, .src = .{ .remat = remat_iid }, .byte_size = 8 },
        }, &slots, &tmp_slot, &edits);

        var gp: [64]u64 = @splat(0);
        var fp: [64]u64 = @splat(0);
        const mem = try gpa.alloc(u64, slots.items.len);
        defer gpa.free(mem);
        @memset(mem, 0);
        mem[0] = 777;
        mem[1] = 888;
        execEdits(&vf, edits.items, &gp, &fp, mem);
        try testing.expectEqual(@as(u64, 777), gp[scratch.index()]);
        try testing.expectEqual(@as(u64, 42), mem[0]);

        // Case B: `{ scratch <- s0, s0 <- s1 }`
        edits.clearRetainingCapacity();
        try regalloc.resolveParallelCopies(gpa, mock_x86_target, &.{
            .{ .class = .gp, .dst = .{ .reg = scratch }, .src = .{ .spill = s0 }, .byte_size = 8 },
            .{ .class = .gp, .dst = .{ .spill = s0 }, .src = .{ .spill = s1 }, .byte_size = 8 },
        }, &slots, &tmp_slot, &edits);

        const mem2 = try gpa.alloc(u64, slots.items.len);
        defer gpa.free(mem2);
        @memset(mem2, 0);
        mem2[0] = 555;
        mem2[1] = 999;
        execEdits(&vf, edits.items, &gp, &fp, mem2);
        try testing.expectEqual(@as(u64, 555), gp[scratch.index()]);
        try testing.expectEqual(@as(u64, 999), mem2[0]);
    }
}

test "HashMap push: GVN folds redundant bit_and after shr_u and trunc(shr_u) (preserving narrower mask and shr_s)" {
    const gpa = testing.allocator;

    // Case 1: trunc(i8, shr_u(x: i64, 57)) & 127 -> trunc(i8, shr_u(x, 57)) (top 7 bits already zero-extended!)
    {
        var f = Func.init("gvn_shr_u_trunc_mask", .{});
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i8);

        const bb0 = try f.addBlock(gpa);
        const x = try f.addBlockParam(gpa, bb0, .i64);
        const c57 = try f.addIconst(gpa, bb0, .i64, 57);
        const sh = try f.appendInst(gpa, bb0, .shr_u, .i64, .{ .bin = .{ .a = x, .b = c57 } });
        const tr = try f.appendInst(gpa, bb0, .trunc, .i8, .{ .un = .{ .a = sh } });
        const c127 = try f.addIconst(gpa, bb0, .i8, 127);
        const masked = try f.appendInst(gpa, bb0, .bit_and, .i8, .{ .bin = .{ .a = tr, .b = c127 } });
        _ = try f.addRet(gpa, bb0, &.{masked});

        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        const stats = try gvn.run(gpa, &f, &cfg);
        try verify_mod.verify(gpa, &f);

        try testing.expect(stats.insts_simplified >= 1);
        for (f.blockConst(bb0).insts.items) |iid| {
            try testing.expect(f.instConst(iid).op != .bit_and);
        }
    }

    // Case 2: narrower mask (63) must NOT be folded away!
    {
        var f = Func.init("gvn_shr_u_narrow_mask", .{});
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i8);

        const bb0 = try f.addBlock(gpa);
        const x = try f.addBlockParam(gpa, bb0, .i64);
        const c57 = try f.addIconst(gpa, bb0, .i64, 57);
        const sh = try f.appendInst(gpa, bb0, .shr_u, .i64, .{ .bin = .{ .a = x, .b = c57 } });
        const tr = try f.appendInst(gpa, bb0, .trunc, .i8, .{ .un = .{ .a = sh } });
        const c63 = try f.addIconst(gpa, bb0, .i8, 63);
        const masked = try f.appendInst(gpa, bb0, .bit_and, .i8, .{ .bin = .{ .a = tr, .b = c63 } });
        _ = try f.addRet(gpa, bb0, &.{masked});

        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        _ = try gvn.run(gpa, &f, &cfg);
        try verify_mod.verify(gpa, &f);

        var has_and = false;
        for (f.blockConst(bb0).insts.items) |iid| {
            if (f.instConst(iid).op == .bit_and) has_and = true;
        }
        try testing.expect(has_and);
    }

    // Case 3: signed `shr_s` sign-extends top bits -> mask 127 must NOT be folded away!
    {
        var f = Func.init("gvn_shr_s_mask_kept", .{});
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i8);

        const bb0 = try f.addBlock(gpa);
        const x = try f.addBlockParam(gpa, bb0, .i64);
        const c57 = try f.addIconst(gpa, bb0, .i64, 57);
        const sh = try f.appendInst(gpa, bb0, .shr_s, .i64, .{ .bin = .{ .a = x, .b = c57 } });
        const tr = try f.appendInst(gpa, bb0, .trunc, .i8, .{ .un = .{ .a = sh } });
        const c127 = try f.addIconst(gpa, bb0, .i8, 127);
        const masked = try f.appendInst(gpa, bb0, .bit_and, .i8, .{ .bin = .{ .a = tr, .b = c127 } });
        _ = try f.addRet(gpa, bb0, &.{masked});

        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        _ = try gvn.run(gpa, &f, &cfg);
        try verify_mod.verify(gpa, &f);

        var has_and = false;
        for (f.blockConst(bb0).insts.items) |iid| {
            if (f.instConst(iid).op == .bit_and) has_and = true;
        }
        try testing.expect(has_and);
    }
}

test "HashMap Push: LCSSA-on-demand loop unswitching when loop header param escapes to single exit" {
    const gpa = testing.allocator;
    var f = Func.init("lcssa_unswitch", .{});
    defer f.deinit(gpa);
    try f.addRetType(gpa, .i64);

    // bb0(n, cond): jmp bb_hdr(0, 0)
    // bb_hdr(acc, i): if i < n goto bb_body else goto bb_exit
    // bb_body: if cond goto bb_t else bb_f
    // bb_t: jmp bb_latch(acc + 1)
    // bb_f: jmp bb_latch(acc + 2)
    // bb_latch(next_acc): jmp bb_hdr(next_acc, i + 1)
    // bb_exit: ret acc   <-- `acc` defined inside loop escapes directly to bb_exit!
    const bb0 = try f.addBlock(gpa);
    const bb_hdr = try f.addBlock(gpa);
    const bb_body = try f.addBlock(gpa);
    const bb_t = try f.addBlock(gpa);
    const bb_f = try f.addBlock(gpa);
    const bb_latch = try f.addBlock(gpa);
    const bb_exit = try f.addBlock(gpa);

    const n = try f.addBlockParam(gpa, bb0, .i64);
    const cond = try f.addBlockParam(gpa, bb0, .i1);
    const c0 = try f.addIconst(gpa, bb0, .i64, 0);
    const c1 = try f.addIconst(gpa, bb0, .i64, 1);
    const c2 = try f.addIconst(gpa, bb0, .i64, 2);
    _ = try f.addJmp(gpa, bb0, bb_hdr, &.{ c0, c0 });

    const acc = try f.addBlockParam(gpa, bb_hdr, .i64);
    const i = try f.addBlockParam(gpa, bb_hdr, .i64);
    const cmp = try f.appendInst(gpa, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = i, .b = n } });
    _ = try f.addBrIf(gpa, bb_hdr, cmp, bb_body, &.{}, bb_exit, &.{});

    _ = try f.addBrIf(gpa, bb_body, cond, bb_t, &.{}, bb_f, &.{});

    const acc_t = try f.appendInst(gpa, bb_t, .add, .i64, .{ .bin = .{ .a = acc, .b = c1 } });
    _ = try f.addJmp(gpa, bb_t, bb_latch, &.{acc_t});

    const acc_f = try f.appendInst(gpa, bb_f, .add, .i64, .{ .bin = .{ .a = acc, .b = c2 } });
    _ = try f.addJmp(gpa, bb_f, bb_latch, &.{acc_f});

    const next_acc = try f.addBlockParam(gpa, bb_latch, .i64);
    const next_i = try f.appendInst(gpa, bb_latch, .add, .i64, .{ .bin = .{ .a = i, .b = c1 } });
    _ = try f.addJmp(gpa, bb_latch, bb_hdr, &.{ next_acc, next_i });

    // Direct use of loop-defined `acc` in post-exit block!
    const final_val = try f.appendInst(gpa, bb_exit, .add, .i64, .{ .bin = .{ .a = acc, .b = c1 } });
    _ = try f.addRet(gpa, bb_exit, &.{final_val});

    try verify_mod.verify(gpa, &f);
    var cfg = try Cfg.compute(gpa, &f);
    defer cfg.deinit(gpa);

    const st = try licm.run(gpa, &f, &cfg);
    try verify_mod.verify(gpa, &f);
    try testing.expectEqual(@as(u32, 1), st.loops_unswitched);
    // bb_exit should now have 1 LCSSA block param receiving `acc` from both loops.
    try testing.expectEqual(@as(usize, 1), f.blockConst(bb_exit).params.items.len);
}

test "HashMap Push: pure instruction sinking across diamond to LCA use block" {
    const gpa = testing.allocator;
    var f = Func.init("sink_pure_diamond", .{});
    defer f.deinit(gpa);
    try f.addRetType(gpa, .i64);

    // bb0(x, y, cond):
    //   c7 = iconst 7
    //   m = mul x, c7          <-- only used in bb_merge (via a)!
    //   a = add m, y           <-- only used in bb_merge!
    //   br_if cond, bb_cold(), bb_merge()
    // bb_cold: jmp bb_merge()
    // bb_merge: ret a
    const bb0 = try f.addBlock(gpa);
    const bb_cold = try f.addBlock(gpa);
    const bb_merge = try f.addBlock(gpa);

    const x = try f.addBlockParam(gpa, bb0, .i64);
    const y = try f.addBlockParam(gpa, bb0, .i64);
    const cond = try f.addBlockParam(gpa, bb0, .i1);
    const c7 = try f.addIconst(gpa, bb0, .i64, 7);
    const m = try f.appendInst(gpa, bb0, .mul, .i64, .{ .bin = .{ .a = x, .b = c7 } });
    const a = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = m, .b = y } });
    _ = try f.addBrIf(gpa, bb0, cond, bb_cold, &.{}, bb_merge, &.{});
    _ = try f.addJmp(gpa, bb_cold, bb_merge, &.{});
    _ = try f.addRet(gpa, bb_merge, &.{a});

    try verify_mod.verify(gpa, &f);
    var cfg = try Cfg.compute(gpa, &f);
    defer cfg.deinit(gpa);

    const sunk = try licm.sinkPureInsts(gpa, &f, &cfg);
    try verify_mod.verify(gpa, &f);
    try testing.expect(sunk >= 2);
    try testing.expectEqual(bb_merge, f.instConst(a).block);
    try testing.expectEqual(bb_merge, f.instConst(m).block);
}

test "HashMap Push: redundant ptr_add(inv_base, idx_param) loop param elimination" {
    const gpa = testing.allocator;
    var f = Func.init("elim_derived_ptr_param", .{});
    defer f.deinit(gpa);
    try f.addRetType(gpa, .i64);

    // bb0(base, idx0, n):
    //   p0 = ptr_add base, idx0
    //   jmp bb_hdr(p0, idx0)
    // bb_hdr(p, idx):
    //   v = load [p]
    //   c = icmp ult idx, n
    //   br_if c, bb_body(), bb_exit()
    // bb_body:
    //   next_idx = add idx, 1
    //   next_p = ptr_add base, next_idx
    //   jmp bb_hdr(next_p, next_idx)
    // bb_exit: ret idx
    const bb0 = try f.addBlock(gpa);
    const bb_hdr = try f.addBlock(gpa);
    const bb_body = try f.addBlock(gpa);
    const bb_exit = try f.addBlock(gpa);

    const base = try f.addBlockParam(gpa, bb0, .ptr);
    const idx0 = try f.addBlockParam(gpa, bb0, .i64);
    const n = try f.addBlockParam(gpa, bb0, .i64);
    const c1 = try f.addIconst(gpa, bb0, .i64, 1);
    const p0 = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = base, .b = idx0 } });
    _ = try f.addJmp(gpa, bb0, bb_hdr, &.{ p0, idx0 });

    const p = try f.addBlockParam(gpa, bb_hdr, .ptr);
    const idx = try f.addBlockParam(gpa, bb_hdr, .i64);
    const ld = try f.appendInst(gpa, bb_hdr, .load, .i8, .{ .load = .{ .ptr = p, .off = 0, .flags = .{} } });
    const zld = try f.appendInst(gpa, bb_hdr, .zext, .i64, .{ .un = .{ .a = ld } });
    const cmp = try f.appendInst(gpa, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = idx, .b = n } });
    _ = try f.addBrIf(gpa, bb_hdr, cmp, bb_body, &.{}, bb_exit, &.{zld});

    const next_idx = try f.appendInst(gpa, bb_body, .add, .i64, .{ .bin = .{ .a = idx, .b = c1 } });
    const next_p = try f.appendInst(gpa, bb_body, .ptr_add, .ptr, .{ .bin = .{ .a = base, .b = next_idx } });
    _ = try f.addJmp(gpa, bb_body, bb_hdr, &.{ next_p, next_idx });

    const out = try f.addBlockParam(gpa, bb_exit, .i64);
    _ = try f.addRet(gpa, bb_exit, &.{out});

    try verify_mod.verify(gpa, &f);
    var cfg = try Cfg.compute(gpa, &f);
    defer cfg.deinit(gpa);

    const gvn_st = try gvn.run(gpa, &f, &cfg);
    _ = try simplify_cfg.run(gpa, &f);
    try verify_mod.verify(gpa, &f);
    try testing.expect(gvn_st.insts_simplified >= 1);
    // The redundant pointer param `p` should be gone, leaving only `idx` on bb_hdr!
    try testing.expectEqual(@as(usize, 1), f.blockConst(bb_hdr).params.items.len);
}

test "HashMap Push: multi-param br_if(param) diamond jump threading" {
    const gpa = testing.allocator;
    var f = Func.init("diamond_param_thread", .{});
    defer f.deinit(gpa);
    try f.addRetType(gpa, .i64);

    // bb0(cond, kp1, vp1, kp2, vp2, key):
    //   br_if cond, bb_hit(), bb_miss()
    // bb_hit:  jmp bb_disp(1, kp1, vp1)
    // bb_miss: jmp bb_disp(0, kp2, vp2)
    // bb_disp(found, kp, vp): br_if found, bb_done(), bb_write()
    // bb_write: store [kp], key; jmp bb_done()
    // bb_done:  v = load [vp]; ret v
    const bb0 = try f.addBlock(gpa);
    const bb_hit = try f.addBlock(gpa);
    const bb_miss = try f.addBlock(gpa);
    const bb_disp = try f.addBlock(gpa);
    const bb_write = try f.addBlock(gpa);
    const bb_done = try f.addBlock(gpa);

    const cond = try f.addBlockParam(gpa, bb0, .i1);
    const kp1 = try f.addBlockParam(gpa, bb0, .ptr);
    const vp1 = try f.addBlockParam(gpa, bb0, .ptr);
    const kp2 = try f.addBlockParam(gpa, bb0, .ptr);
    const vp2 = try f.addBlockParam(gpa, bb0, .ptr);
    const key = try f.addBlockParam(gpa, bb0, .i64);
    const c1 = try f.addIconst(gpa, bb0, .i1, 1);
    const c0 = try f.addIconst(gpa, bb0, .i1, 0);
    _ = try f.addBrIf(gpa, bb0, cond, bb_hit, &.{}, bb_miss, &.{});

    _ = try f.addJmp(gpa, bb_hit, bb_disp, &.{ c1, kp1, vp1 });
    _ = try f.addJmp(gpa, bb_miss, bb_disp, &.{ c0, kp2, vp2 });

    const found = try f.addBlockParam(gpa, bb_disp, .i1);
    const kp = try f.addBlockParam(gpa, bb_disp, .ptr);
    const vp = try f.addBlockParam(gpa, bb_disp, .ptr);
    _ = try f.addBrIf(gpa, bb_disp, found, bb_done, &.{}, bb_write, &.{});

    _ = try f.appendInst(gpa, bb_write, .store, .void, .{ .store = .{ .ptr = kp, .val = key, .off = 0, .flags = .{} } });
    _ = try f.addJmp(gpa, bb_write, bb_done, &.{});

    const v = try f.appendInst(gpa, bb_done, .load, .i64, .{ .load = .{ .ptr = vp, .off = 0, .flags = .{} } });
    _ = try f.addRet(gpa, bb_done, &.{v});

    try verify_mod.verify(gpa, &f);
    const st = try simplify_cfg.run(gpa, &f);
    try verify_mod.verify(gpa, &f);
    try testing.expect(st.jumps_threaded >= 2);
    // bb_disp, bb_hit, and bb_miss should all be bypassed/merged/compacted -> only 3 blocks remain!
    try testing.expectEqual(@as(usize, 3), f.blocks.items.len);
}

test "HashMap Push: mach_licm localizes hoistable+remat constants into call-free loop preheaders" {
    const gpa = testing.allocator;
    var vf = mach.VFunc.init("mach_licm_localize_const", mock_x86_target);
    defer vf.deinit(gpa);

    const bb0 = try vf.addBlock(gpa);
    const bb_pre = try vf.addBlock(gpa);
    const bb_hdr = try vf.addBlock(gpa);
    const bb_exit = try vf.addBlock(gpa);

    const c_big = try vf.addVReg(gpa, .gp, 8);
    const n = try vf.addVReg(gpa, .gp, 8);
    const acc = try vf.addBlockParam(gpa, bb_hdr, .gp, 8);
    const next_acc = try vf.addVReg(gpa, .gp, 8);

    // bb0 defines hoistable+remat constant `c_big`, then makes a call (which would force
    // `c_big` to be evicted/rematerialized inside `bb_hdr` if not localized into `bb_pre`).
    _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.mov_imm), &.{
        .{ .vreg = c_big, .kind = .def },
    }, .{ .flags = .{ .is_remat = true, .is_hoistable = true }, .payload = 42 });
    _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.call_fn), &.{
        .{ .vreg = n, .kind = .def, .constraint = .{ .fixed = mach.PhysReg.fromIndex(0) } },
    }, .{ .flags = .{ .is_call = true }, .clobbers_gp = mock_x86_target.gp_caller_saved });
    _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.jmp), &.{}, .{ .flags = .{ .is_terminator = true } });
    try vf.addEdge(gpa, bb0, bb_pre, &.{});

    // Dedicated preheader bb_pre -> bb_hdr(n)
    _ = try vf.appendInst(gpa, bb_pre, @backingInt(MockOp.jmp), &.{}, .{ .flags = .{ .is_terminator = true } });
    try vf.addEdge(gpa, bb_pre, bb_hdr, &.{n});

    // Call-free loop bb_hdr uses `c_big`
    _ = try vf.appendInst(gpa, bb_hdr, @backingInt(MockOp.add2), &.{
        .{ .vreg = next_acc, .kind = .def, .constraint = .{ .tied = 1 } },
        .{ .vreg = acc, .kind = .use },
        .{ .vreg = c_big, .kind = .use },
    }, .{});
    _ = try vf.appendInst(gpa, bb_hdr, @backingInt(MockOp.br_if), &.{
        .{ .vreg = next_acc, .kind = .use },
    }, .{ .flags = .{ .is_terminator = true } });
    try vf.addEdge(gpa, bb_hdr, bb_hdr, &.{next_acc});
    try vf.addEdge(gpa, bb_hdr, bb_exit, &.{});

    _ = try vf.appendInst(gpa, bb_exit, @backingInt(MockOp.ret_gp), &.{
        .{ .vreg = next_acc, .kind = .use, .constraint = .{ .fixed = mach.PhysReg.fromIndex(0) } },
    }, .{ .flags = .{ .is_terminator = true, .is_ret = true } });

    const st = try mach_licm.run(gpa, &vf);
    try testing.expectEqual(@as(u32, 1), st.insts_hoisted);
    // bb_pre now holds the localized constant before its jmp!
    try testing.expectEqual(@as(usize, 2), vf.blockConst(bb_pre).insts.items.len);
    // And bb_hdr's add2 no longer uses the cross-call `c_big`!
    const add_ops = vf.instOperands(vf.blockConst(bb_hdr).insts.items[0]);
    try testing.expect(add_ops[2].vreg != c_big);
}

test "Neon #1 regression: mach_licm nested call-free loops must not OOB when localizing constants" {
    const gpa = testing.allocator;
    var vf = mach.VFunc.init("mach_licm_nested_localize", mock_x86_target);
    defer vf.deinit(gpa);

    const bb0 = try vf.addBlock(gpa);
    const bb_outer_pre = try vf.addBlock(gpa);
    const bb_outer_hdr = try vf.addBlock(gpa);
    const bb_inner_pre = try vf.addBlock(gpa);
    const bb_inner_hdr = try vf.addBlock(gpa);
    const bb_outer_latch = try vf.addBlock(gpa);
    const bb_exit = try vf.addBlock(gpa);

    const c_big = try vf.addVReg(gpa, .gp, 8);
    const n = try vf.addVReg(gpa, .gp, 8);
    const outer_acc = try vf.addBlockParam(gpa, bb_outer_hdr, .gp, 8);
    const inner_acc = try vf.addBlockParam(gpa, bb_inner_hdr, .gp, 8);
    const next_inner = try vf.addVReg(gpa, .gp, 8);
    const next_outer = try vf.addVReg(gpa, .gp, 8);

    // bb0 defines hoistable+remat `c_big` and makes a call, then enters nested call-free loops.
    _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.mov_imm), &.{
        .{ .vreg = c_big, .kind = .def },
    }, .{ .flags = .{ .is_remat = true, .is_hoistable = true }, .payload = 99 });
    _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.call_fn), &.{
        .{ .vreg = n, .kind = .def, .constraint = .{ .fixed = mach.PhysReg.fromIndex(0) } },
    }, .{ .flags = .{ .is_call = true }, .clobbers_gp = mock_x86_target.gp_caller_saved });
    _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.jmp), &.{}, .{ .flags = .{ .is_terminator = true } });
    try vf.addEdge(gpa, bb0, bb_outer_pre, &.{});

    // Outer preheader -> outer header
    _ = try vf.appendInst(gpa, bb_outer_pre, @backingInt(MockOp.jmp), &.{}, .{ .flags = .{ .is_terminator = true } });
    try vf.addEdge(gpa, bb_outer_pre, bb_outer_hdr, &.{n});

    // Outer header -> inner preheader (inside outer loop!)
    _ = try vf.appendInst(gpa, bb_outer_hdr, @backingInt(MockOp.jmp), &.{}, .{ .flags = .{ .is_terminator = true } });
    try vf.addEdge(gpa, bb_outer_hdr, bb_inner_pre, &.{});

    // Inner preheader (inside outer loop) -> inner header
    _ = try vf.appendInst(gpa, bb_inner_pre, @backingInt(MockOp.jmp), &.{}, .{ .flags = .{ .is_terminator = true } });
    try vf.addEdge(gpa, bb_inner_pre, bb_inner_hdr, &.{outer_acc});

    // Inner loop uses `c_big`
    _ = try vf.appendInst(gpa, bb_inner_hdr, @backingInt(MockOp.add2), &.{
        .{ .vreg = next_inner, .kind = .def, .constraint = .{ .tied = 1 } },
        .{ .vreg = inner_acc, .kind = .use },
        .{ .vreg = c_big, .kind = .use },
    }, .{});
    _ = try vf.appendInst(gpa, bb_inner_hdr, @backingInt(MockOp.br_if), &.{
        .{ .vreg = next_inner, .kind = .use },
    }, .{ .flags = .{ .is_terminator = true } });
    try vf.addEdge(gpa, bb_inner_hdr, bb_inner_hdr, &.{next_inner});
    try vf.addEdge(gpa, bb_inner_hdr, bb_outer_latch, &.{});

    // Outer latch -> outer header or exit
    _ = try vf.appendInst(gpa, bb_outer_latch, @backingInt(MockOp.add2), &.{
        .{ .vreg = next_outer, .kind = .def, .constraint = .{ .tied = 1 } },
        .{ .vreg = next_inner, .kind = .use },
        .{ .vreg = n, .kind = .use },
    }, .{});
    _ = try vf.appendInst(gpa, bb_outer_latch, @backingInt(MockOp.br_if), &.{
        .{ .vreg = next_outer, .kind = .use },
    }, .{ .flags = .{ .is_terminator = true } });
    try vf.addEdge(gpa, bb_outer_latch, bb_outer_hdr, &.{next_outer});
    try vf.addEdge(gpa, bb_outer_latch, bb_exit, &.{});

    _ = try vf.appendInst(gpa, bb_exit, @backingInt(MockOp.ret_gp), &.{
        .{ .vreg = next_outer, .kind = .use, .constraint = .{ .fixed = mach.PhysReg.fromIndex(0) } },
    }, .{ .flags = .{ .is_terminator = true, .is_ret = true } });

    // Must not panic OOB when outer loop processes localized vreg created by inner loop!
    const st = try mach_licm.run(gpa, &vf);
    try testing.expect(st.insts_hoisted >= 1);
}

test "Stage3 regression: threadDiamondConstantParamBlocks with empty-jump successor must not crash forwardEmptyJumpBlocks" {
    const gpa = testing.allocator;
    var f = Func.init("diamond_empty_jmp_succ", .{});
    defer f.deinit(gpa);
    try f.addRetType(gpa, .i64);

    // bb0(cond, x1, x2):
    //   br_if cond, bb_a(), bb_b()
    // bb_a: jmp bb_disp(1, x1)
    // bb_b: jmp bb_disp(0, x2)
    // bb_disp(flag, val): br_if flag, bb_empty_then(), bb_else()
    // bb_empty_then: jmp bb_out(val)   <-- empty jump block using `val`!
    // bb_else:       v2 = add val, 1; jmp bb_out(v2)
    // bb_out(res):   ret res
    const bb0 = try f.addBlock(gpa);
    const bb_a = try f.addBlock(gpa);
    const bb_b = try f.addBlock(gpa);
    const bb_disp = try f.addBlock(gpa);
    const bb_empty_then = try f.addBlock(gpa);
    const bb_else = try f.addBlock(gpa);
    const bb_out = try f.addBlock(gpa);

    const cond = try f.addBlockParam(gpa, bb0, .i1);
    const x1 = try f.addBlockParam(gpa, bb0, .i64);
    const x2 = try f.addBlockParam(gpa, bb0, .i64);
    const c1_i1 = try f.addIconst(gpa, bb0, .i1, 1);
    const c0_i1 = try f.addIconst(gpa, bb0, .i1, 0);
    const c1_64 = try f.addIconst(gpa, bb0, .i64, 1);
    _ = try f.addBrIf(gpa, bb0, cond, bb_a, &.{}, bb_b, &.{});

    _ = try f.addJmp(gpa, bb_a, bb_disp, &.{ c1_i1, x1 });
    _ = try f.addJmp(gpa, bb_b, bb_disp, &.{ c0_i1, x2 });

    const flag = try f.addBlockParam(gpa, bb_disp, .i1);
    const val = try f.addBlockParam(gpa, bb_disp, .i64);
    _ = try f.addBrIf(gpa, bb_disp, flag, bb_empty_then, &.{}, bb_else, &.{});

    _ = try f.addJmp(gpa, bb_empty_then, bb_out, &.{val});

    const v2 = try f.appendInst(gpa, bb_else, .add, .i64, .{ .bin = .{ .a = val, .b = c1_64 } });
    _ = try f.addJmp(gpa, bb_else, bb_out, &.{v2});

    const res = try f.addBlockParam(gpa, bb_out, .i64);
    _ = try f.addRet(gpa, bb_out, &.{res});

    try verify_mod.verify(gpa, &f);
    _ = try simplify_cfg.run(gpa, &f);
    try verify_mod.verify(gpa, &f);
}

test "ReleaseSafe range: redundant bounds check and unsigned add/sub overflow check elimination (positive + negative)" {
    const gpa = testing.allocator;

    // 1. Positive: `for (0..n) |i| { if (i >= n) trap; i = i + 1 (ovf check) }`
    //    Both redundant bounds check AND `i + 1` overflow check must be eliminated!
    {
        var f = Func.init("range_loop_bounds_ovf", .{});
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);

        const bb0 = try f.addBlock(gpa);
        const bb_hdr = try f.addBlock(gpa);
        const bb_chk = try f.addBlock(gpa);
        const bb_body = try f.addBlock(gpa);
        const bb_oob = try f.addBlock(gpa);
        const bb_ovf = try f.addBlock(gpa);
        const bb_exit = try f.addBlock(gpa);

        const n = try f.addBlockParam(gpa, bb0, .i64);
        const c0 = try f.addIconst(gpa, bb0, .i64, 0);
        const c1 = try f.addIconst(gpa, bb0, .i64, 1);
        _ = try f.addJmp(gpa, bb0, bb_hdr, &.{ c0, c0 });

        const i = try f.addBlockParam(gpa, bb_hdr, .i64);
        const acc = try f.addBlockParam(gpa, bb_hdr, .i64);
        const cond = try f.appendInst(gpa, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = i, .b = n } });
        _ = try f.addBrIf(gpa, bb_hdr, cond, bb_chk, &.{}, bb_exit, &.{acc});

        // Duplicate bounds check reusing `cond` (exact ReleaseSafe slice indexing shape!)
        _ = try f.addBrIf(gpa, bb_chk, cond, bb_body, &.{}, bb_oob, &.{});

        // Body with `i + 1` overflow check (`ult(i + 1, i)`):
        const next_acc = try f.appendInst(gpa, bb_body, .add, .i64, .{ .bin = .{ .a = acc, .b = i } });
        const next_i = try f.appendInst(gpa, bb_body, .add, .i64, .{ .bin = .{ .a = i, .b = c1 } });
        const ovf = try f.appendInst(gpa, bb_body, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = next_i, .b = i } });
        _ = try f.addBrIf(gpa, bb_body, ovf, bb_ovf, &.{}, bb_hdr, &.{ next_i, next_acc });

        _ = try f.appendInst(gpa, bb_oob, .trap, .void, .{ .none = {} });
        _ = try f.appendInst(gpa, bb_ovf, .trap, .void, .{ .none = {} });
        const res = try f.addBlockParam(gpa, bb_exit, .i64);
        _ = try f.addRet(gpa, bb_exit, &.{res});

        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);

        const st = try range.run(gpa, &f, &cfg);
        _ = try simplify_cfg.run(gpa, &f);
        try verify_mod.verify(gpa, &f);
        try testing.expect(st.branches_folded >= 1);
        try testing.expect(st.overflows_eliminated >= 1);

        // Both trap blocks should be completely gone!
        for (f.blocks.items) |*b| {
            for (b.insts.items) |iid| {
                try testing.expect(f.instConst(iid).op != .trap);
            }
        }
    }

    // 2. Negative: unguarded `x + 1` overflow check MUST NOT be eliminated (x could be maxInt(u64))!
    {
        var f = Func.init("range_unguarded_ovf_kept", .{});
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);

        const bb0 = try f.addBlock(gpa);
        const bb_ovf = try f.addBlock(gpa);
        const bb_ok = try f.addBlock(gpa);

        const x = try f.addBlockParam(gpa, bb0, .i64);
        const c1 = try f.addIconst(gpa, bb0, .i64, 1);
        const s = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = x, .b = c1 } });
        const ovf = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = s, .b = x } });
        _ = try f.addBrIf(gpa, bb0, ovf, bb_ovf, &.{}, bb_ok, &.{});
        _ = try f.appendInst(gpa, bb_ovf, .trap, .void, .{ .none = {} });
        _ = try f.addRet(gpa, bb_ok, &.{s});

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        const st = try range.run(gpa, &f, &cfg);
        try verify_mod.verify(gpa, &f);
        try testing.expect(!st.changedAny());
    }

    // 3. Signed add/sub overflow checks: guarded `0 <= x < 100` eliminates both `x + 1` and `x - 1` signed ovf!
    {
        var f = Func.init("range_signed_ovf", .{});
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i32);

        const bb0 = try f.addBlock(gpa);
        const bb1 = try f.addBlock(gpa);
        const bb2 = try f.addBlock(gpa);
        const bb_exit = try f.addBlock(gpa);

        const x = try f.addBlockParam(gpa, bb0, .i32);
        const c0 = try f.addIconst(gpa, bb0, .i32, 0);
        const c1 = try f.addIconst(gpa, bb0, .i32, 1);
        const c100 = try f.addIconst(gpa, bb0, .i32, 100);
        const ge0 = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .sge, .a = x, .b = c0 } });
        _ = try f.addBrIf(gpa, bb0, ge0, bb1, &.{}, bb_exit, &.{c0});

        const lt100 = try f.appendInst(gpa, bb1, .icmp, .i1, .{ .icmp = .{ .cond = .slt, .a = x, .b = c100 } });
        _ = try f.addBrIf(gpa, bb1, lt100, bb2, &.{}, bb_exit, &.{c0});

        // Signed add overflow pattern: `((s ^ x) & (s ^ 1)) <s 0`
        const s = try f.appendInst(gpa, bb2, .add, .i32, .{ .bin = .{ .a = x, .b = c1 } });
        const xa = try f.appendInst(gpa, bb2, .bit_xor, .i32, .{ .bin = .{ .a = s, .b = x } });
        const xb = try f.appendInst(gpa, bb2, .bit_xor, .i32, .{ .bin = .{ .a = s, .b = c1 } });
        const both = try f.appendInst(gpa, bb2, .bit_and, .i32, .{ .bin = .{ .a = xa, .b = xb } });
        const s_ovf = try f.appendInst(gpa, bb2, .icmp, .i1, .{ .icmp = .{ .cond = .slt, .a = both, .b = c0 } });
        const out_v = try f.appendInst(gpa, bb2, .select, .i32, .{ .select = .{ .cond = s_ovf, .t = c0, .f = s } });
        _ = try f.addJmp(gpa, bb2, bb_exit, &.{out_v});

        const res = try f.addBlockParam(gpa, bb_exit, .i32);
        _ = try f.addRet(gpa, bb_exit, &.{res});

        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        const st = try range.run(gpa, &f, &cfg);
        try verify_mod.verify(gpa, &f);
        try testing.expectEqual(@as(u32, 1), st.overflows_eliminated);
        try testing.expectEqual(ir.Opcode.iconst, f.instConst(s_ovf).op);
        try testing.expectEqual(@as(u64, 0), f.instConst(s_ovf).data.imm64);
    }

    // 4. Unsigned sub underflow (`n != 0 => n - 1` cannot underflow) + offset-1 (`i <u n => i + 1 <=u n`)
    {
        var f = Func.init("range_sub_and_offset1", .{});
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i1);

        const bb0 = try f.addBlock(gpa);
        const bb1 = try f.addBlock(gpa);
        const bb2 = try f.addBlock(gpa);

        const i = try f.addBlockParam(gpa, bb0, .i64);
        const n = try f.addBlockParam(gpa, bb0, .i64);
        const c1 = try f.addIconst(gpa, bb0, .i64, 1);
        const c0_1 = try f.addIconst(gpa, bb0, .i1, 0);
        const cond = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = i, .b = n } });
        _ = try f.addBrIf(gpa, bb0, cond, bb1, &.{}, bb2, &.{c0_1});

        // Since `i <u n`, `n >= 1` (so `n < 1` underflow check is FALSE!) and `i + 1 <=u n` is TRUE!
        const sub_ovf = try f.appendInst(gpa, bb1, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = n, .b = c1 } });
        const ip1 = try f.appendInst(gpa, bb1, .add, .i64, .{ .bin = .{ .a = i, .b = c1 } });
        const le_n = try f.appendInst(gpa, bb1, .icmp, .i1, .{ .icmp = .{ .cond = .ule, .a = ip1, .b = n } });
        const res_b = try f.appendInst(gpa, bb1, .bit_or, .i1, .{ .bin = .{ .a = sub_ovf, .b = le_n } });
        _ = try f.addJmp(gpa, bb1, bb2, &.{res_b});

        const out = try f.addBlockParam(gpa, bb2, .i1);
        _ = try f.addRet(gpa, bb2, &.{out});

        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        const st = try range.run(gpa, &f, &cfg);
        try verify_mod.verify(gpa, &f);
        try testing.expect(st.icmps_folded >= 2);
        try testing.expectEqual(@as(u64, 0), f.instConst(sub_ovf).data.imm64);
        try testing.expectEqual(@as(u64, 1), f.instConst(le_n).data.imm64);
    }
}

test "ReleaseSafe regalloc: noreturn cold panic call does not force caller-saved spills in hot loop" {
    const gpa = testing.allocator;
    var vf = mach.VFunc.init("noreturn_panic_no_spill", mock_x86_target);
    defer vf.deinit(gpa);

    const bb0 = try vf.addBlock(gpa);
    const bb_hdr = try vf.addBlock(gpa);
    const bb_panic = try vf.addBlock(gpa);
    const bb_exit = try vf.addBlock(gpa);
    vf.blocks.items[bb_hdr.index()].loop_depth = 1;
    vf.blocks.items[bb_panic.index()].is_cold = true;

    const a = try vf.addVReg(gpa, .gp, 8);
    const b = try vf.addVReg(gpa, .gp, 8);
    const c = try vf.addVReg(gpa, .gp, 8);
    const d = try vf.addVReg(gpa, .gp, 8);
    const acc = try vf.addBlockParam(gpa, bb_hdr, .gp, 8);
    const next_acc = try vf.addVReg(gpa, .gp, 8);

    // Define 4 live values (fills ALL 4 GPRs: 2 caller-saved + 2 callee-saved!).
    // If the cold panic call clobbered caller-saved regs, 2 of these would have to spill!
    _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.mov_imm), &.{.{ .vreg = a, .kind = .def }}, .{ .payload = 1 });
    _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.mov_imm), &.{.{ .vreg = b, .kind = .def }}, .{ .payload = 2 });
    _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.mov_imm), &.{.{ .vreg = c, .kind = .def }}, .{ .payload = 3 });
    _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.mov_imm), &.{.{ .vreg = d, .kind = .def }}, .{ .payload = 4 });
    _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.jmp), &.{}, .{ .flags = .{ .is_terminator = true } });
    try vf.addEdge(gpa, bb0, bb_hdr, &.{a});

    _ = try vf.appendInst(gpa, bb_hdr, @backingInt(MockOp.add2), &.{
        .{ .vreg = next_acc, .kind = .def, .constraint = .{ .tied = 1 } },
        .{ .vreg = acc, .kind = .use },
        .{ .vreg = b, .kind = .use },
    }, .{});
    _ = try vf.appendInst(gpa, bb_hdr, @backingInt(MockOp.br_if), &.{
        .{ .vreg = c, .kind = .use },
    }, .{ .flags = .{ .is_terminator = true } });
    try vf.addEdge(gpa, bb_hdr, bb_panic, &.{});
    try vf.addEdge(gpa, bb_hdr, bb_exit, &.{});

    // Cold 0-succ panic block with noreturn call (no uses after call!)
    _ = try vf.appendInst(gpa, bb_panic, @backingInt(MockOp.call_fn), &.{
        .{ .vreg = b, .kind = .use, .constraint = .{ .fixed = mach.PhysReg.fromIndex(0) } },
        .{ .vreg = c, .kind = .use, .constraint = .{ .fixed = mach.PhysReg.fromIndex(1) } },
    }, .{ .flags = .{ .is_call = true }, .clobbers_gp = mock_x86_target.gp_caller_saved });

    const out = try vf.addVReg(gpa, .gp, 8);
    _ = try vf.appendInst(gpa, bb_exit, @backingInt(MockOp.add3), &.{
        .{ .vreg = out, .kind = .def },
        .{ .vreg = next_acc, .kind = .use },
        .{ .vreg = d, .kind = .use },
    }, .{});
    _ = try vf.appendInst(gpa, bb_exit, @backingInt(MockOp.ret_gp), &.{
        .{ .vreg = out, .kind = .use, .constraint = .{ .fixed = mach.PhysReg.fromIndex(0) } },
    }, .{ .flags = .{ .is_terminator = true, .is_ret = true } });

    var res = try regalloc.allocate(gpa, &vf);
    defer res.deinit(gpa);
    // Cold panic block must be sunk to the end of RPO, and 0 spill slots needed!
    try testing.expectEqual(bb_panic, res.rpo_blocks[res.rpo_blocks.len - 1]);
    try testing.expectEqual(@as(usize, 0), res.spill_slots.len);
}

test "simplify_cfg: single-predecessor br_if block param elimination unlocks range check fold" {
    const gpa = testing.allocator;
    var f = Func.init("single_pred_param_range", .{ .ptr_bits = 64, .endian = .little });
    defer f.deinit(gpa);
    try f.ret_types.append(gpa, .i64);

    const bb0 = try f.addBlock(gpa);
    const bb_ok = try f.addBlock(gpa);
    const bb_panic = try f.addBlock(gpa);
    const bb_ret = try f.addBlock(gpa);

    const i = try f.addBlockParam(gpa, bb0, .i64);
    const n = try f.addBlockParam(gpa, bb0, .i64);
    const one = try f.addIconst(gpa, bb0, .i64, 1);
    const next = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = i, .b = one } });
    const cmp1 = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = next, .b = n } });
    _ = try f.addBrIf(gpa, bb0, cmp1, bb_ok, &.{next}, bb_panic, &.{});

    // bb_ok has ONLY 1 incoming edge (from bb0's br_if) passing `next` into `p_next`.
    // Eliminating single-pred param `p_next` exposes `next <u n` so `cmp2` folds to true!
    const p_next = try f.addBlockParam(gpa, bb_ok, .i64);
    const cmp2 = try f.appendInst(gpa, bb_ok, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = p_next, .b = n } });
    _ = try f.addBrIf(gpa, bb_ok, cmp2, bb_ret, &.{p_next}, bb_panic, &.{});

    _ = try f.appendInst(gpa, bb_panic, .trap, .void, .{ .none = {} });

    const r = try f.addBlockParam(gpa, bb_ret, .i64);
    _ = try f.addRet(gpa, bb_ret, &.{r});

    try verify_mod.verify(gpa, &f);
    const scfg = try simplify_cfg.run(gpa, &f);
    try verify_mod.verify(gpa, &f);
    try testing.expect(scfg.params_removed >= 1);
    try testing.expectEqual(@as(usize, 0), f.blockConst(bb_ok).params.items.len);

    var cfg = try Cfg.compute(gpa, &f);
    defer cfg.deinit(gpa);
    const rst = try range.run(gpa, &f, &cfg);
    try verify_mod.verify(gpa, &f);
    try testing.expect(rst.icmps_folded >= 1);
}

test "mem2reg: multi-round fixpoint promotes pointee slot after pointer-to-slot local is promoted" {
    const gpa = testing.allocator;
    var f = Func.init("mem2reg_nested_self_ptr", .{ .ptr_bits = 64, .endian = .little });
    defer f.deinit(gpa);
    try f.ret_types.append(gpa, .i64);

    // Models inlined `self: *Kalman` where ss0 is the struct and ss1 holds `*ss0`.
    const ss_obj = try f.addSlot(gpa, .{ .size = 8, .alignment = 8 });
    const ss_ptr = try f.addSlot(gpa, .{ .size = 8, .alignment = 8 });

    const bb0 = try f.addBlock(gpa);
    const x = try f.addBlockParam(gpa, bb0, .i64);
    const p_obj = try f.appendInst(gpa, bb0, .stack_addr, .ptr, .{ .slot_off = .{ .slot = ss_obj, .off = 0 } });
    const p_ptr = try f.appendInst(gpa, bb0, .stack_addr, .ptr, .{ .slot_off = .{ .slot = ss_ptr, .off = 0 } });
    _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = p_obj, .val = x, .off = 0, .flags = .{} } });
    _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = p_ptr, .val = p_obj, .off = 0, .flags = .{} } });
    const loaded_ptr = try f.appendInst(gpa, bb0, .load, .ptr, .{ .load = .{ .ptr = p_ptr, .off = 0, .flags = .{} } });
    const loaded_val = try f.appendInst(gpa, bb0, .load, .i64, .{ .load = .{ .ptr = loaded_ptr, .off = 0, .flags = .{} } });
    _ = try f.addRet(gpa, bb0, &.{loaded_val});

    try verify_mod.verify(gpa, &f);
    var cfg = try Cfg.compute(gpa, &f);
    defer cfg.deinit(gpa);
    const st = try mem2reg.run(gpa, &f, &cfg);
    try verify_mod.verify(gpa, &f);
    // Both ss_ptr AND ss_obj must be promoted!
    try testing.expectEqual(@as(u32, 2), st.slots_promoted);
}

// ============================================================================
// Exhaustive & Boundary Soundness Verifier for `range.zig` (Layer 2)
// ============================================================================

const EvalResult = eval_mod.EvalResult;
const maskBits = eval_mod.maskBits;
const sextBits = eval_mod.sextBits;
const evalSsaFunc = eval_mod.evalSsaFunc;

/// Runs `range.run` on `opt_f`, verifies SSA integrity, and asserts `orig_f` and `opt_f`
/// produce IDENTICAL `.ok(val)` or `.trapped` results across ALL 256×256 `u8` pairs!
fn expectExhaustiveU8PairEquiv(
    gpa: std.mem.Allocator,
    orig_f: *const Func,
    opt_f: *Func,
    expected_min_folds: u32,
    expected_max_folds: u32,
) !void {
    try verify_mod.verify(gpa, opt_f);
    var cfg = try Cfg.compute(gpa, opt_f);
    defer cfg.deinit(gpa);
    const st = try range.run(gpa, opt_f, &cfg);
    try verify_mod.verify(gpa, opt_f);
    const total_folds = st.icmps_folded + st.branches_folded;
    try testing.expect(total_folds >= expected_min_folds);
    try testing.expect(total_folds <= expected_max_folds);

    var a: u32 = 0;
    while (a < 256) : (a += 1) {
        var b: u32 = 0;
        while (b < 256) : (b += 1) {
            const before = evalSsaFunc(orig_f, &.{ a, b });
            const after = evalSsaFunc(opt_f, &.{ a, b });
            if (!before.eql(after)) {
                std.debug.print("SOUNDNESS MISMATCH on ({d}, {d}): before={any} after={any}\n", .{ a, b, before, after });
                return error.TestUnexpectedResult;
            }
        }
    }
}

fn expectExhaustiveU8SingleEquiv(
    gpa: std.mem.Allocator,
    orig_f: *const Func,
    opt_f: *Func,
    expected_min_folds: u32,
    expected_max_folds: u32,
) !void {
    try verify_mod.verify(gpa, opt_f);
    var cfg = try Cfg.compute(gpa, opt_f);
    defer cfg.deinit(gpa);
    const st = try range.run(gpa, opt_f, &cfg);
    try verify_mod.verify(gpa, opt_f);
    const total_folds = st.icmps_folded + st.branches_folded;
    try testing.expect(total_folds >= expected_min_folds);
    try testing.expect(total_folds <= expected_max_folds);

    var a: u32 = 0;
    while (a < 256) : (a += 1) {
        const before = evalSsaFunc(orig_f, &.{a});
        const after = evalSsaFunc(opt_f, &.{a});
        if (!before.eql(after)) {
            std.debug.print("SOUNDNESS MISMATCH on ({d}): before={any} after={any}\n", .{ a, before, after });
            return error.TestUnexpectedResult;
        }
    }
}

test "range exhaustive 8-bit: unsigned add/sub, signed add/sub, modular shift, clz, div_u, mul, offset-1, DomTree isolation" {
    const gpa = testing.allocator;

    // 1. Exhaustive 65,536 pairs: `a <u b => a + 1` (MUST fold) vs `a <=u b => a + 1` (MUST NOT fold!)
    inline for (.{
        .{ .guard = ir.ICmpCond.ult, .min_f = @as(u32, 1), .max_f = @as(u32, 4) },
        .{ .guard = ir.ICmpCond.ule, .min_f = @as(u32, 0), .max_f = @as(u32, 0) },
    }) |tc| {
        const buildFn = struct {
            fn build(alloc: std.mem.Allocator) !Func {
                var f = Func.init("exh_uadd", .{ .ptr_bits = 64, .endian = .little });
                try f.ret_types.append(alloc, .i8);
                const bb0 = try f.addBlock(alloc);
                const bb_ok = try f.addBlock(alloc);
                const bb_trap = try f.addBlock(alloc);
                const bb_done = try f.addBlock(alloc);
                const a = try f.addBlockParam(alloc, bb0, .i8);
                const b = try f.addBlockParam(alloc, bb0, .i8);
                const g = try f.appendInst(alloc, bb0, .icmp, .i1, .{ .icmp = .{ .cond = tc.guard, .a = a, .b = b } });
                _ = try f.addBrIf(alloc, bb0, g, bb_ok, &.{}, bb_done, &.{a});
                const one = try f.addIconst(alloc, bb_ok, .i8, 1);
                const sum = try f.appendInst(alloc, bb_ok, .add, .i8, .{ .bin = .{ .a = a, .b = one } });
                const ovf = try f.appendInst(alloc, bb_ok, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = sum, .b = a } });
                _ = try f.addBrIf(alloc, bb_ok, ovf, bb_trap, &.{}, bb_done, &.{sum});
                _ = try f.appendInst(alloc, bb_trap, .trap, .void, .{ .none = {} });
                const r = try f.addBlockParam(alloc, bb_done, .i8);
                _ = try f.addRet(alloc, bb_done, &.{r});
                return f;
            }
        };
        var orig = try buildFn.build(gpa);
        defer orig.deinit(gpa);
        var opt = try buildFn.build(gpa);
        defer opt.deinit(gpa);
        try expectExhaustiveU8PairEquiv(gpa, &orig, &opt, tc.min_f, tc.max_f);
    }

    // 2. Exhaustive 65,536 pairs: signed `a <s b => a + 1` (MUST fold) vs `a <=s b => a + 1` (MUST NOT fold!)
    //    and signed `a >s b => a - 1` (MUST fold) vs `a >=s b => a - 1` (MUST NOT fold!)
    inline for (.{
        .{ .guard = ir.ICmpCond.slt, .is_sub = false, .min_f = @as(u32, 1), .max_f = @as(u32, 4) },
        .{ .guard = ir.ICmpCond.sle, .is_sub = false, .min_f = @as(u32, 0), .max_f = @as(u32, 0) },
        .{ .guard = ir.ICmpCond.sgt, .is_sub = true, .min_f = @as(u32, 1), .max_f = @as(u32, 4) },
        .{ .guard = ir.ICmpCond.sge, .is_sub = true, .min_f = @as(u32, 0), .max_f = @as(u32, 0) },
    }) |tc| {
        const buildFn = struct {
            fn build(alloc: std.mem.Allocator) !Func {
                var f = Func.init("exh_sadd_sub", .{ .ptr_bits = 64, .endian = .little });
                try f.ret_types.append(alloc, .i8);
                const bb0 = try f.addBlock(alloc);
                const bb_ok = try f.addBlock(alloc);
                const bb_trap = try f.addBlock(alloc);
                const bb_done = try f.addBlock(alloc);
                const a = try f.addBlockParam(alloc, bb0, .i8);
                const b = try f.addBlockParam(alloc, bb0, .i8);
                const g = try f.appendInst(alloc, bb0, .icmp, .i1, .{ .icmp = .{ .cond = tc.guard, .a = a, .b = b } });
                _ = try f.addBrIf(alloc, bb0, g, bb_ok, &.{}, bb_done, &.{a});
                const one = try f.addIconst(alloc, bb_ok, .i8, 1);
                const zero = try f.addIconst(alloc, bb_ok, .i8, 0);
                const res = try f.appendInst(alloc, bb_ok, if (tc.is_sub) .sub else .add, .i8, .{ .bin = .{ .a = a, .b = one } });
                const x1 = try f.appendInst(alloc, bb_ok, .bit_xor, .i8, .{ .bin = if (tc.is_sub) .{ .a = a, .b = one } else .{ .a = res, .b = a } });
                const x2 = try f.appendInst(alloc, bb_ok, .bit_xor, .i8, .{ .bin = if (tc.is_sub) .{ .a = a, .b = res } else .{ .a = res, .b = one } });
                const xand = try f.appendInst(alloc, bb_ok, .bit_and, .i8, .{ .bin = .{ .a = x1, .b = x2 } });
                const ovf = try f.appendInst(alloc, bb_ok, .icmp, .i1, .{ .icmp = .{ .cond = .slt, .a = xand, .b = zero } });
                _ = try f.addBrIf(alloc, bb_ok, ovf, bb_trap, &.{}, bb_done, &.{res});
                _ = try f.appendInst(alloc, bb_trap, .trap, .void, .{ .none = {} });
                const r = try f.addBlockParam(alloc, bb_done, .i8);
                _ = try f.addRet(alloc, bb_done, &.{r});
                return f;
            }
        };
        var orig = try buildFn.build(gpa);
        defer orig.deinit(gpa);
        var opt = try buildFn.build(gpa);
        defer opt.deinit(gpa);
        try expectExhaustiveU8PairEquiv(gpa, &orig, &opt, tc.min_f, tc.max_f);
    }

    // 3. Exhaustive 256 values: Modular range-shift `(a -% C) <=u K => a >=u C` (and wrapping negative!)
    //    - C=48, K=9  (48+9=57 <= 255): MUST fold `a <u 48` -> false
    //    - C=246, K=9 (246+9=255 == 255): MUST fold `a <u 246` -> false
    //    - C=246, K=10 (246+10=256 > 255): MUST NOT fold! (`a=0` wraps to `10 <= 10` yet `0 < 246`!)
    //    - C=250, K=10 (250+10=260 > 255): MUST NOT fold! (`a=2` wraps to `8 <= 10` yet `2 < 250`!)
    inline for (.{
        .{ .c = @as(u64, 48), .k = @as(u64, 9), .min_f = @as(u32, 1), .max_f = @as(u32, 4) },
        .{ .c = @as(u64, 246), .k = @as(u64, 9), .min_f = @as(u32, 1), .max_f = @as(u32, 4) },
        .{ .c = @as(u64, 246), .k = @as(u64, 10), .min_f = @as(u32, 0), .max_f = @as(u32, 0) },
        .{ .c = @as(u64, 250), .k = @as(u64, 10), .min_f = @as(u32, 0), .max_f = @as(u32, 0) },
    }) |tc| {
        const buildFn = struct {
            fn build(alloc: std.mem.Allocator) !Func {
                var f = Func.init("exh_mod_shift", .{ .ptr_bits = 64, .endian = .little });
                try f.ret_types.append(alloc, .i8);
                const bb0 = try f.addBlock(alloc);
                const bb_ok = try f.addBlock(alloc);
                const bb_trap = try f.addBlock(alloc);
                const bb_done = try f.addBlock(alloc);
                const a = try f.addBlockParam(alloc, bb0, .i8);
                const cc = try f.addIconst(alloc, bb0, .i8, tc.c);
                const kk = try f.addIconst(alloc, bb0, .i8, tc.k);
                const diff = try f.appendInst(alloc, bb0, .sub, .i8, .{ .bin = .{ .a = a, .b = cc } });
                const g = try f.appendInst(alloc, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ule, .a = diff, .b = kk } });
                _ = try f.addBrIf(alloc, bb0, g, bb_ok, &.{}, bb_done, &.{a});
                const underflow = try f.appendInst(alloc, bb_ok, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = a, .b = cc } });
                _ = try f.addBrIf(alloc, bb_ok, underflow, bb_trap, &.{}, bb_done, &.{diff});
                _ = try f.appendInst(alloc, bb_trap, .trap, .void, .{ .none = {} });
                const r = try f.addBlockParam(alloc, bb_done, .i8);
                _ = try f.addRet(alloc, bb_done, &.{r});
                return f;
            }
        };
        var orig = try buildFn.build(gpa);
        defer orig.deinit(gpa);
        var opt = try buildFn.build(gpa);
        defer opt.deinit(gpa);
        try expectExhaustiveU8SingleEquiv(gpa, &orig, &opt, tc.min_f, tc.max_f);
    }

    // 4. Exhaustive 256 values: `clz(a) <= 8`, `div_u(a, 10) + 230` safe vs `+ 231` MUST trap!
    inline for (.{
        .{ .add_k = @as(u64, 230), .min_f = @as(u32, 2), .max_f = @as(u32, 6) },
        .{ .add_k = @as(u64, 231), .min_f = @as(u32, 1), .max_f = @as(u32, 3) }, // clz folds, div+231 MUST NOT fold!
    }) |tc| {
        const buildFn = struct {
            fn build(alloc: std.mem.Allocator) !Func {
                var f = Func.init("exh_clz_div", .{ .ptr_bits = 64, .endian = .little });
                try f.ret_types.append(alloc, .i8);
                const bb0 = try f.addBlock(alloc);
                const bb1 = try f.addBlock(alloc);
                const bb_trap = try f.addBlock(alloc);
                const bb_done = try f.addBlock(alloc);
                const a = try f.addBlockParam(alloc, bb0, .i8);
                const lz = try f.appendInst(alloc, bb0, .clz, .i8, .{ .un = .{ .a = a } });
                const eight = try f.addIconst(alloc, bb0, .i8, 8);
                const lz_oob = try f.appendInst(alloc, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ugt, .a = lz, .b = eight } });
                _ = try f.addBrIf(alloc, bb0, lz_oob, bb_trap, &.{}, bb1, &.{});
                const ten = try f.addIconst(alloc, bb1, .i8, 10);
                const q = try f.appendInst(alloc, bb1, .div_u, .i8, .{ .bin = .{ .a = a, .b = ten } });
                const k = try f.addIconst(alloc, bb1, .i8, tc.add_k);
                const sum = try f.appendInst(alloc, bb1, .add, .i8, .{ .bin = .{ .a = q, .b = k } });
                const ovf = try f.appendInst(alloc, bb1, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = sum, .b = q } });
                _ = try f.addBrIf(alloc, bb1, ovf, bb_trap, &.{}, bb_done, &.{sum});
                _ = try f.appendInst(alloc, bb_trap, .trap, .void, .{ .none = {} });
                const r = try f.addBlockParam(alloc, bb_done, .i8);
                _ = try f.addRet(alloc, bb_done, &.{r});
                return f;
            }
        };
        var orig = try buildFn.build(gpa);
        defer orig.deinit(gpa);
        var opt = try buildFn.build(gpa);
        defer opt.deinit(gpa);
        try expectExhaustiveU8SingleEquiv(gpa, &orig, &opt, tc.min_f, tc.max_f);
    }

    // 5. Exhaustive 65,536 pairs: `mul(a & 15, b & 15) + 30` (max 225+30=255, safe) vs `+ 31` (256, MUST trap!)
    inline for (.{
        .{ .add_k = @as(u64, 30), .min_f = @as(u32, 1), .max_f = @as(u32, 4) },
        .{ .add_k = @as(u64, 31), .min_f = @as(u32, 0), .max_f = @as(u32, 0) },
    }) |tc| {
        const buildFn = struct {
            fn build(alloc: std.mem.Allocator) !Func {
                var f = Func.init("exh_mul_range", .{ .ptr_bits = 64, .endian = .little });
                try f.ret_types.append(alloc, .i8);
                const bb0 = try f.addBlock(alloc);
                const bb_trap = try f.addBlock(alloc);
                const bb_done = try f.addBlock(alloc);
                const a = try f.addBlockParam(alloc, bb0, .i8);
                const b = try f.addBlockParam(alloc, bb0, .i8);
                const m15 = try f.addIconst(alloc, bb0, .i8, 15);
                const am = try f.appendInst(alloc, bb0, .bit_and, .i8, .{ .bin = .{ .a = a, .b = m15 } });
                const bm = try f.appendInst(alloc, bb0, .bit_and, .i8, .{ .bin = .{ .a = b, .b = m15 } });
                const prod = try f.appendInst(alloc, bb0, .mul, .i8, .{ .bin = .{ .a = am, .b = bm } });
                const k = try f.addIconst(alloc, bb0, .i8, tc.add_k);
                const sum = try f.appendInst(alloc, bb0, .add, .i8, .{ .bin = .{ .a = prod, .b = k } });
                const ovf = try f.appendInst(alloc, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = sum, .b = prod } });
                _ = try f.addBrIf(alloc, bb0, ovf, bb_trap, &.{}, bb_done, &.{sum});
                _ = try f.appendInst(alloc, bb_trap, .trap, .void, .{ .none = {} });
                const r = try f.addBlockParam(alloc, bb_done, .i8);
                _ = try f.addRet(alloc, bb_done, &.{r});
                return f;
            }
        };
        var orig = try buildFn.build(gpa);
        defer orig.deinit(gpa);
        var opt = try buildFn.build(gpa);
        defer opt.deinit(gpa);
        try expectExhaustiveU8PairEquiv(gpa, &orig, &opt, tc.min_f, tc.max_f);
    }

    // 6. Exhaustive 65,536 pairs: Offset-1 relational checks (`a <u b => a+1 <=u b`, `a <s b => a+1 <=s b`)
    //    AND negative `a <=u b => a+1 <=u b` MUST NOT fold!
    inline for (.{
        .{ .guard = ir.ICmpCond.ult, .chk = ir.ICmpCond.ule, .min_f = @as(u32, 1), .max_f = @as(u32, 4) },
        .{ .guard = ir.ICmpCond.slt, .chk = ir.ICmpCond.sle, .min_f = @as(u32, 1), .max_f = @as(u32, 4) },
        .{ .guard = ir.ICmpCond.ule, .chk = ir.ICmpCond.ule, .min_f = @as(u32, 0), .max_f = @as(u32, 0) },
    }) |tc| {
        const buildFn = struct {
            fn build(alloc: std.mem.Allocator) !Func {
                var f = Func.init("exh_off1", .{ .ptr_bits = 64, .endian = .little });
                try f.ret_types.append(alloc, .i8);
                const bb0 = try f.addBlock(alloc);
                const bb_ok = try f.addBlock(alloc);
                const bb_trap = try f.addBlock(alloc);
                const bb_done = try f.addBlock(alloc);
                const a = try f.addBlockParam(alloc, bb0, .i8);
                const b = try f.addBlockParam(alloc, bb0, .i8);
                const g = try f.appendInst(alloc, bb0, .icmp, .i1, .{ .icmp = .{ .cond = tc.guard, .a = a, .b = b } });
                _ = try f.addBrIf(alloc, bb0, g, bb_ok, &.{}, bb_done, &.{a});
                const one = try f.addIconst(alloc, bb_ok, .i8, 1);
                const next = try f.appendInst(alloc, bb_ok, .add, .i8, .{ .bin = .{ .a = a, .b = one } });
                const chk = try f.appendInst(alloc, bb_ok, .icmp, .i1, .{ .icmp = .{ .cond = tc.chk, .a = next, .b = b } });
                _ = try f.addBrIf(alloc, bb_ok, chk, bb_done, &.{next}, bb_trap, &.{});
                _ = try f.appendInst(alloc, bb_trap, .trap, .void, .{ .none = {} });
                const r = try f.addBlockParam(alloc, bb_done, .i8);
                _ = try f.addRet(alloc, bb_done, &.{r});
                return f;
            }
        };
        var orig = try buildFn.build(gpa);
        defer orig.deinit(gpa);
        var opt = try buildFn.build(gpa);
        defer opt.deinit(gpa);
        try expectExhaustiveU8PairEquiv(gpa, &orig, &opt, tc.min_f, tc.max_f);
    }

    // 7. DomTree scope isolation: fact learned on `then_bb` (`a < 10`) MUST NOT leak into `join_bb`!
    {
        const buildFn = struct {
            fn build(alloc: std.mem.Allocator) !Func {
                var f = Func.init("exh_dom_isolation", .{ .ptr_bits = 64, .endian = .little });
                try f.ret_types.append(alloc, .i8);
                const bb0 = try f.addBlock(alloc);
                const bb_then = try f.addBlock(alloc);
                const bb_else = try f.addBlock(alloc);
                const bb_join = try f.addBlock(alloc);
                const bb_trap = try f.addBlock(alloc);
                const bb_done = try f.addBlock(alloc);
                const a = try f.addBlockParam(alloc, bb0, .i8);
                const ten = try f.addIconst(alloc, bb0, .i8, 10);
                const g = try f.appendInst(alloc, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = a, .b = ten } });
                _ = try f.addBrIf(alloc, bb0, g, bb_then, &.{}, bb_else, &.{});
                _ = try f.addJmp(alloc, bb_then, bb_join, &.{a});
                _ = try f.addJmp(alloc, bb_else, bb_join, &.{a});
                const p = try f.addBlockParam(alloc, bb_join, .i8);
                // At join, `a` can be 255 (from else_bb), so `a + 1` MUST NOT fold!
                const one = try f.addIconst(alloc, bb_join, .i8, 1);
                const sum = try f.appendInst(alloc, bb_join, .add, .i8, .{ .bin = .{ .a = a, .b = one } });
                const ovf = try f.appendInst(alloc, bb_join, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = sum, .b = a } });
                const out = try f.appendInst(alloc, bb_join, .bit_xor, .i8, .{ .bin = .{ .a = sum, .b = p } });
                _ = try f.addBrIf(alloc, bb_join, ovf, bb_trap, &.{}, bb_done, &.{out});
                _ = try f.appendInst(alloc, bb_trap, .trap, .void, .{ .none = {} });
                const r = try f.addBlockParam(alloc, bb_done, .i8);
                _ = try f.addRet(alloc, bb_done, &.{r});
                return f;
            }
        };
        var orig = try buildFn.build(gpa);
        defer orig.deinit(gpa);
        var opt = try buildFn.build(gpa);
        defer opt.deinit(gpa);
        try expectExhaustiveU8SingleEquiv(gpa, &orig, &opt, 0, 0);
    }
}

test "licm: same-size ptr/i64 and little-endian sub-word i64->i32 store-to-load forwarding" {
    const gpa = testing.allocator;
    var f = Func.init("local_subword_fwd", .{ .ptr_bits = 64, .endian = .little });
    defer f.deinit(gpa);
    try f.ret_types.append(gpa, .i64);

    const ss = try f.addSlot(gpa, .{ .size = 16, .alignment = 8 });
    const bb0 = try f.addBlock(gpa);
    const p_val = try f.addBlockParam(gpa, bb0, .i64);
    const packed_val = try f.addBlockParam(gpa, bb0, .i64);

    const base = try f.appendInst(gpa, bb0, .stack_addr, .ptr, .{ .slot_off = .{ .slot = ss, .off = 0 } });
    _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = base, .val = p_val, .off = 0, .flags = .{} } });
    _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = base, .val = packed_val, .off = 8, .flags = .{} } });

    // Load back as `ptr` (same size 8B at +0) and as two `i32`s at +8 and +12!
    const lp = try f.appendInst(gpa, bb0, .load, .ptr, .{ .load = .{ .ptr = base, .off = 0, .flags = .{} } });
    const lo32 = try f.appendInst(gpa, bb0, .load, .i32, .{ .load = .{ .ptr = base, .off = 8, .flags = .{} } });
    const hi32 = try f.appendInst(gpa, bb0, .load, .i32, .{ .load = .{ .ptr = base, .off = 12, .flags = .{} } });

    const pi = try f.appendInst(gpa, bb0, .ptr_to_int, .i64, .{ .un = .{ .a = lp } });
    const lo64 = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = lo32 } });
    const hi64 = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = hi32 } });
    const s1 = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = pi, .b = lo64 } });
    const s2 = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = s1, .b = hi64 } });
    _ = try f.addRet(gpa, bb0, &.{s2});

    try verify_mod.verify(gpa, &f);
    var cfg = try Cfg.compute(gpa, &f);
    defer cfg.deinit(gpa);
    const st = try licm.run(gpa, &f, &cfg);
    try verify_mod.verify(gpa, &f);
    try testing.expectEqual(@as(u32, 3), st.loads_forwarded);
}

test "Neon F1: regalloc sinks 0-succ non-ret panic/trap block even when placed as then-arm (si == 0) without manual is_cold" {
    const gpa = testing.allocator;
    var vf = mach.VFunc.init("neon_f1_cold_trap_sink", mock_x86_target);
    defer vf.deinit(gpa);

    const bb0 = try vf.addBlock(gpa);
    const bb_trap = try vf.addBlock(gpa);
    const bb_ok = try vf.addBlock(gpa);

    const x = try vf.addVReg(gpa, .gp, 8);
    const res = try vf.addVReg(gpa, .gp, 8);
    _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.mov_imm), &.{.{ .vreg = x, .kind = .def }}, .{ .payload = 1 });
    _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.br_if), &.{.{ .vreg = x, .kind = .use }}, .{ .flags = .{ .is_terminator = true } });
    // Deliberately put `bb_trap` FIRST (`si == 0`) with default `is_cold = false`, matching ReleaseSafe `br_if ovf, panic, ok`!
    try vf.addEdge(gpa, bb0, bb_trap, &.{});
    try vf.addEdge(gpa, bb0, bb_ok, &.{});

    // `bb_trap`: 0 successors, noreturn call (NOT `is_ret`).
    _ = try vf.appendInst(gpa, bb_trap, @backingInt(MockOp.call_fn), &.{
        .{ .vreg = x, .kind = .use, .constraint = .{ .fixed = mach.PhysReg.fromIndex(0) } },
    }, .{ .flags = .{ .is_call = true }, .clobbers_gp = mock_x86_target.gp_caller_saved });

    // `bb_ok`: normal hot continuation returning `res`.
    _ = try vf.appendInst(gpa, bb_ok, @backingInt(MockOp.mov_imm), &.{.{ .vreg = res, .kind = .def }}, .{ .payload = 2 });
    _ = try vf.appendInst(gpa, bb_ok, @backingInt(MockOp.ret_gp), &.{
        .{ .vreg = res, .kind = .use, .constraint = .{ .fixed = mach.PhysReg.fromIndex(0) } },
    }, .{ .flags = .{ .is_terminator = true, .is_ret = true } });

    var alloc = try regalloc.allocate(gpa, &vf);
    defer alloc.deinit(gpa);
    try testing.expectEqual(bb_ok, alloc.rpo_blocks[1]);
    try testing.expectEqual(bb_trap, alloc.rpo_blocks[alloc.rpo_blocks.len - 1]);
}

test "Neon F3: mem2reg does not inflate slots_promoted on unreachable-block-only unused slot" {
    const gpa = testing.allocator;
    var f = Func.init("neon_f3_unreach_slot", .{ .ptr_bits = 64, .endian = .little });
    defer f.deinit(gpa);
    try f.ret_types.append(gpa, .i64);

    const ss_unreach = try f.addSlot(gpa, .{ .size = 8, .alignment = 8 });
    const bb0 = try f.addBlock(gpa);
    const bb_dead = try f.addBlock(gpa);

    const c = try f.addIconst(gpa, bb0, .i64, 42);
    _ = try f.addRet(gpa, bb0, &.{c});

    // Unreachable block holding a `stack_addr` to `ss_unreach` (0 reachable accesses).
    const p = try f.appendInst(gpa, bb_dead, .stack_addr, .ptr, .{ .slot_off = .{ .slot = ss_unreach, .off = 0 } });
    _ = try f.appendInst(gpa, bb_dead, .store, .void, .{ .store = .{ .ptr = p, .val = c, .off = 0, .flags = .{} } });
    _ = try f.appendInst(gpa, bb_dead, .unreach, .void, .{ .none = {} });

    try verify_mod.verify(gpa, &f);
    var cfg = try Cfg.compute(gpa, &f);
    defer cfg.deinit(gpa);
    const st = try mem2reg.run(gpa, &f, &cfg);
    try verify_mod.verify(gpa, &f);
    // Slot was NOT reclaimed (still referenced in dead block) so `slots_promoted` must be 0 (not 4!).
    try testing.expectEqual(@as(u32, 0), st.slots_promoted);
}

test "Neon F4: licm subword_le forwarding skips i128 stores" {
    const gpa = testing.allocator;
    var f = Func.init("neon_f4_no_i128_subword", .{ .ptr_bits = 64, .endian = .little });
    defer f.deinit(gpa);
    try f.ret_types.append(gpa, .i64);

    const ss = try f.addSlot(gpa, .{ .size = 16, .alignment = 16 });
    const bb0 = try f.addBlock(gpa);
    const big = try f.addBlockParam(gpa, bb0, .i128);
    const p = try f.appendInst(gpa, bb0, .stack_addr, .ptr, .{ .slot_off = .{ .slot = ss, .off = 0 } });
    _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = p, .val = big, .off = 0, .flags = .{} } });
    const hi = try f.appendInst(gpa, bb0, .load, .i64, .{ .load = .{ .ptr = p, .off = 8, .flags = .{} } });
    _ = try f.addRet(gpa, bb0, &.{hi});

    try verify_mod.verify(gpa, &f);
    var cfg = try Cfg.compute(gpa, &f);
    defer cfg.deinit(gpa);
    const st = try licm.run(gpa, &f, &cfg);
    try verify_mod.verify(gpa, &f);
    // Must NOT forward `.i128` via `.shr_u .i128` + `.trunc .i128`!
    try testing.expectEqual(@as(u32, 0), st.loads_forwarded);
}

test "range: zero_bits pointer alignment propagation, aligned ptr_add, and DomTree isolation" {
    const gpa = testing.allocator;

    // 1. Positive: stack_addr align=8 + aligned ptr_add(p, 16) proves (ptr & 7) == 0,
    //    while unaligned ptr_add(p, 4) MUST NOT fold (ptr & 7) == 0!
    {
        var f = Func.init("range_align_stack", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.ret_types.append(gpa, .i1);

        const ss = try f.addSlot(gpa, .{ .size = 32, .alignment = 8 });
        const bb0 = try f.addBlock(gpa);
        const p = try f.appendInst(gpa, bb0, .stack_addr, .ptr, .{ .slot_off = .{ .slot = ss, .off = 0 } });
        const c16 = try f.addIconst(gpa, bb0, .i64, 16);
        const c4 = try f.addIconst(gpa, bb0, .i64, 4);
        const m7 = try f.addIconst(gpa, bb0, .i64, 7);
        const z0 = try f.addIconst(gpa, bb0, .i64, 0);

        const p16 = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = p, .b = c16 } });
        const i16_v = try f.appendInst(gpa, bb0, .ptr_to_int, .i64, .{ .un = .{ .a = p16 } });
        const a16 = try f.appendInst(gpa, bb0, .bit_and, .i64, .{ .bin = .{ .a = i16_v, .b = m7 } });
        const ok16 = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = a16, .b = z0 } });

        const p4 = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = p, .b = c4 } });
        const i4_v = try f.appendInst(gpa, bb0, .ptr_to_int, .i64, .{ .un = .{ .a = p4 } });
        const a4 = try f.appendInst(gpa, bb0, .bit_and, .i64, .{ .bin = .{ .a = i4_v, .b = m7 } });
        const ok4 = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = a4, .b = z0 } });

        const out = try f.appendInst(gpa, bb0, .bit_and, .i1, .{ .bin = .{ .a = ok16, .b = ok4 } });
        _ = try f.addRet(gpa, bb0, &.{out});

        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        const st = try range.run(gpa, &f, &cfg);
        try verify_mod.verify(gpa, &f);
        try testing.expect(st.icmps_folded >= 1);
        try testing.expectEqual(ir.Opcode.iconst, f.instConst(ok16).op);
        try testing.expectEqual(@as(u64, 1), f.instConst(ok16).data.imm64);
        // `p + 4` is NOT 8-byte aligned (actually proven false or unfolded, MUST NOT fold to 1!)
        if (f.instConst(ok4).op == .iconst) {
            try testing.expectEqual(@as(u64, 0), f.instConst(ok4).data.imm64);
        }
    }

    // 2. Dominating `(ptr_to_int(p) & 7) == 0` proves `(ptr_to_int(ptr_add(p, -8)) & 7) == 0`
    //    in `then_bb`, and MUST NOT leak into `else_bb`!
    {
        var f = Func.init("range_align_dom", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.ret_types.append(gpa, .i1);

        const bb0 = try f.addBlock(gpa);
        const bb_then = try f.addBlock(gpa);
        const bb_else = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const m7 = try f.addIconst(gpa, bb0, .i64, 7);
        const z0 = try f.addIconst(gpa, bb0, .i64, 0);
        const pi = try f.appendInst(gpa, bb0, .ptr_to_int, .i64, .{ .un = .{ .a = p } });
        const masked = try f.appendInst(gpa, bb0, .bit_and, .i64, .{ .bin = .{ .a = pi, .b = m7 } });
        const aligned = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = masked, .b = z0 } });
        _ = try f.addBrIf(gpa, bb0, aligned, bb_then, &.{}, bb_else, &.{});

        const neg8 = try f.addIconst(gpa, bb_then, .i64, @bitCast(@as(i64, -8)));
        const p_prev = try f.appendInst(gpa, bb_then, .ptr_add, .ptr, .{ .bin = .{ .a = p, .b = neg8 } });
        const pi2 = try f.appendInst(gpa, bb_then, .ptr_to_int, .i64, .{ .un = .{ .a = p_prev } });
        const m2 = try f.appendInst(gpa, bb_then, .bit_and, .i64, .{ .bin = .{ .a = pi2, .b = m7 } });
        const aligned2 = try f.appendInst(gpa, bb_then, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = m2, .b = z0 } });
        _ = try f.addRet(gpa, bb_then, &.{aligned2});

        const m3 = try f.appendInst(gpa, bb_else, .bit_and, .i64, .{ .bin = .{ .a = pi, .b = m7 } });
        const aligned3 = try f.appendInst(gpa, bb_else, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = m3, .b = z0 } });
        _ = try f.addRet(gpa, bb_else, &.{aligned3});

        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        _ = try range.run(gpa, &f, &cfg);
        try verify_mod.verify(gpa, &f);
        try testing.expectEqual(ir.Opcode.iconst, f.instConst(aligned2).op);
        try testing.expectEqual(@as(u64, 1), f.instConst(aligned2).data.imm64);
        // In `else_bb`, `aligned` was FALSE, so `aligned3` MUST NOT fold to 1!
        if (f.instConst(aligned3).op == .iconst) {
            try testing.expectEqual(@as(u64, 0), f.instConst(aligned3).data.imm64);
        }
    }
}

test "range: 1-hop transitive RelMap (a <u b && b <=u c => a <u c, negative a <=u b && b <=u c)" {
    const gpa = testing.allocator;

    // Positive: `a <u b` and `b <=u c` => `a <u c` folds to 1!
    // Negative: `a <=u b` and `b <=u c` => `a <u c` MUST NOT fold!
    inline for (.{
        .{ .c1 = ir.ICmpCond.ult, .c2 = ir.ICmpCond.ule, .expect_fold = true },
        .{ .c1 = ir.ICmpCond.ule, .c2 = ir.ICmpCond.ult, .expect_fold = true },
        .{ .c1 = ir.ICmpCond.ule, .c2 = ir.ICmpCond.ule, .expect_fold = false },
        .{ .c1 = ir.ICmpCond.slt, .c2 = ir.ICmpCond.sle, .expect_fold = true },
        .{ .c1 = ir.ICmpCond.sle, .c2 = ir.ICmpCond.sle, .expect_fold = false },
    }) |tc| {
        var f = Func.init("range_trans_rel", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.ret_types.append(gpa, .i1);

        const bb0 = try f.addBlock(gpa);
        const bb1 = try f.addBlock(gpa);
        const bb2 = try f.addBlock(gpa);
        const bb_exit = try f.addBlock(gpa);
        const a = try f.addBlockParam(gpa, bb0, .i64);
        const b = try f.addBlockParam(gpa, bb0, .i64);
        const c = try f.addBlockParam(gpa, bb0, .i64);
        const f0 = try f.addIconst(gpa, bb0, .i1, 0);
        const g1 = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = tc.c1, .a = a, .b = b } });
        _ = try f.addBrIf(gpa, bb0, g1, bb1, &.{}, bb_exit, &.{f0});

        const g2 = try f.appendInst(gpa, bb1, .icmp, .i1, .{ .icmp = .{ .cond = tc.c2, .a = b, .b = c } });
        _ = try f.addBrIf(gpa, bb1, g2, bb2, &.{}, bb_exit, &.{f0});

        const chk_cond: ir.ICmpCond = if (tc.c1 == .slt or tc.c1 == .sle) .slt else .ult;
        const chk = try f.appendInst(gpa, bb2, .icmp, .i1, .{ .icmp = .{ .cond = chk_cond, .a = a, .b = c } });
        _ = try f.addJmp(gpa, bb2, bb_exit, &.{chk});

        const r = try f.addBlockParam(gpa, bb_exit, .i1);
        _ = try f.addRet(gpa, bb_exit, &.{r});

        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        _ = try range.run(gpa, &f, &cfg);
        try verify_mod.verify(gpa, &f);
        if (tc.expect_fold) {
            try testing.expectEqual(ir.Opcode.iconst, f.instConst(chk).op);
            try testing.expectEqual(@as(u64, 1), f.instConst(chk).data.imm64);
        } else {
            try testing.expectEqual(ir.Opcode.icmp, f.instConst(chk).op);
        }
    }
}

test "licm: DomTree load forwarding across read-only diamond (and negative on aliasing store in branch)" {
    const gpa = testing.allocator;

    // 1. Positive: load [p] in bb0, read-only diamond {bb1, bb2} -> bb3, reload [p] in bb3 MUST forward!
    // 2. Negative: store [q] in bb1 (may alias p) -> reload [p] in bb3 MUST NOT forward!
    inline for (.{ false, true }) |has_store_in_branch| {
        var f = Func.init("dom_diamond_load_fwd", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.ret_types.append(gpa, .i64);

        const bb0 = try f.addBlock(gpa);
        const bb1 = try f.addBlock(gpa);
        const bb2 = try f.addBlock(gpa);
        const bb3 = try f.addBlock(gpa);

        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const q = try f.addBlockParam(gpa, bb0, .ptr);
        const cond = try f.addBlockParam(gpa, bb0, .i1);

        const v1 = try f.appendInst(gpa, bb0, .load, .i64, .{ .load = .{ .ptr = p, .off = 0, .flags = .{} } });
        _ = try f.addBrIf(gpa, bb0, cond, bb1, &.{}, bb2, &.{});

        if (has_store_in_branch) {
            const c99 = try f.addIconst(gpa, bb1, .i64, 99);
            _ = try f.appendInst(gpa, bb1, .store, .void, .{ .store = .{ .ptr = q, .val = c99, .off = 0, .flags = .{} } });
        }
        _ = try f.addJmp(gpa, bb1, bb3, &.{});
        _ = try f.addJmp(gpa, bb2, bb3, &.{});

        const v2 = try f.appendInst(gpa, bb3, .load, .i64, .{ .load = .{ .ptr = p, .off = 0, .flags = .{} } });
        const sum = try f.appendInst(gpa, bb3, .add, .i64, .{ .bin = .{ .a = v1, .b = v2 } });
        _ = try f.addRet(gpa, bb3, &.{sum});

        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        const st = try licm.run(gpa, &f, &cfg);
        try verify_mod.verify(gpa, &f);
        if (has_store_in_branch) {
            try testing.expectEqual(@as(u32, 0), st.loads_forwarded);
        } else {
            try testing.expectEqual(@as(u32, 1), st.loads_forwarded);
        }
    }

    // 3. Negative: `call` in diamond branch or loop header MUST NOT forward!
    {
        var f = Func.init("dom_diamond_call_barrier", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.ret_types.append(gpa, .i64);

        const bb0 = try f.addBlock(gpa);
        const bb1 = try f.addBlock(gpa);
        const bb2 = try f.addBlock(gpa);
        const bb3 = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const cond = try f.addBlockParam(gpa, bb0, .i1);
        const v1 = try f.appendInst(gpa, bb0, .load, .i64, .{ .load = .{ .ptr = p, .off = 0, .flags = .{} } });
        _ = try f.addBrIf(gpa, bb0, cond, bb1, &.{}, bb2, &.{});
        _ = try f.addCall(gpa, bb1, .void, .nav, 99, 0, &.{p});
        _ = try f.addJmp(gpa, bb1, bb3, &.{});
        _ = try f.addJmp(gpa, bb2, bb3, &.{});
        const v2 = try f.appendInst(gpa, bb3, .load, .i64, .{ .load = .{ .ptr = p, .off = 0, .flags = .{} } });
        const sum = try f.appendInst(gpa, bb3, .add, .i64, .{ .bin = .{ .a = v1, .b = v2 } });
        _ = try f.addRet(gpa, bb3, &.{sum});

        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        const st = try licm.run(gpa, &f, &cfg);
        try verify_mod.verify(gpa, &f);
        try testing.expectEqual(@as(u32, 0), st.loads_forwarded);
    }
}

test "range exhaustive 8-bit: zero_bits alignment & 1-hop transitive RelMap soundness" {
    const gpa = testing.allocator;

    // 1. Exhaustive 256 values: `((a & 248) + 16) & 7 == 0` MUST fold to true,
    //    `((a & 248) + 4) & 7 == 0` MUST NOT fold to true (always false -> traps)!
    inline for (.{
        .{ .delta = @as(u64, 16), .min_f = @as(u32, 1), .max_f = @as(u32, 4) },
        .{ .delta = @as(u64, 4), .min_f = @as(u32, 0), .max_f = @as(u32, 0) },
    }) |tc| {
        const buildFn = struct {
            fn build(alloc: std.mem.Allocator) !Func {
                var f = Func.init("exh_zero_bits", .{ .ptr_bits = 64, .endian = .little });
                try f.ret_types.append(alloc, .i8);
                const bb0 = try f.addBlock(alloc);
                const bb_ok = try f.addBlock(alloc);
                const bb_trap = try f.addBlock(alloc);
                const a = try f.addBlockParam(alloc, bb0, .i8);
                const m248 = try f.addIconst(alloc, bb0, .i8, 248);
                const d = try f.addIconst(alloc, bb0, .i8, tc.delta);
                const m7 = try f.addIconst(alloc, bb0, .i8, 7);
                const z0 = try f.addIconst(alloc, bb0, .i8, 0);
                const aligned = try f.appendInst(alloc, bb0, .bit_and, .i8, .{ .bin = .{ .a = a, .b = m248 } });
                const shifted = try f.appendInst(alloc, bb0, .add, .i8, .{ .bin = .{ .a = aligned, .b = d } });
                const rem = try f.appendInst(alloc, bb0, .bit_and, .i8, .{ .bin = .{ .a = shifted, .b = m7 } });
                const chk = try f.appendInst(alloc, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = rem, .b = z0 } });
                _ = try f.addBrIf(alloc, bb0, chk, bb_ok, &.{}, bb_trap, &.{});
                _ = try f.addRet(alloc, bb_ok, &.{shifted});
                _ = try f.appendInst(alloc, bb_trap, .trap, .void, .{ .none = {} });
                return f;
            }
        };
        var orig = try buildFn.build(gpa);
        defer orig.deinit(gpa);
        var opt = try buildFn.build(gpa);
        defer opt.deinit(gpa);
        try expectExhaustiveU8SingleEquiv(gpa, &orig, &opt, tc.min_f, tc.max_f);
    }

    // 2. Exhaustive 65,536 pairs: `a <u b && b <=u 200 => a <u 200` (MUST fold)
    //    vs `a <=u b && b <=u 200 => a <u 200` (MUST NOT fold; a=200, b=200 traps!).
    inline for (.{
        .{ .c1 = ir.ICmpCond.ult, .min_f = @as(u32, 1), .max_f = @as(u32, 4) },
        .{ .c1 = ir.ICmpCond.ule, .min_f = @as(u32, 0), .max_f = @as(u32, 0) },
    }) |tc| {
        const buildFn = struct {
            fn build(alloc: std.mem.Allocator) !Func {
                var f = Func.init("exh_trans_rel", .{ .ptr_bits = 64, .endian = .little });
                try f.ret_types.append(alloc, .i8);
                const bb0 = try f.addBlock(alloc);
                const bb1 = try f.addBlock(alloc);
                const bb2 = try f.addBlock(alloc);
                const bb_trap = try f.addBlock(alloc);
                const bb_done = try f.addBlock(alloc);
                const a = try f.addBlockParam(alloc, bb0, .i8);
                const b = try f.addBlockParam(alloc, bb0, .i8);
                const c200 = try f.addIconst(alloc, bb0, .i8, 200);
                const g1 = try f.appendInst(alloc, bb0, .icmp, .i1, .{ .icmp = .{ .cond = tc.c1, .a = a, .b = b } });
                _ = try f.addBrIf(alloc, bb0, g1, bb1, &.{}, bb_done, &.{a});
                const g2 = try f.appendInst(alloc, bb1, .icmp, .i1, .{ .icmp = .{ .cond = .ule, .a = b, .b = c200 } });
                _ = try f.addBrIf(alloc, bb1, g2, bb2, &.{}, bb_done, &.{b});
                const chk = try f.appendInst(alloc, bb2, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = a, .b = c200 } });
                _ = try f.addBrIf(alloc, bb2, chk, bb_done, &.{a}, bb_trap, &.{});
                _ = try f.appendInst(alloc, bb_trap, .trap, .void, .{ .none = {} });
                const r = try f.addBlockParam(alloc, bb_done, .i8);
                _ = try f.addRet(alloc, bb_done, &.{r});
                return f;
            }
        };
        var orig = try buildFn.build(gpa);
        defer orig.deinit(gpa);
        var opt = try buildFn.build(gpa);
        defer opt.deinit(gpa);
        try expectExhaustiveU8PairEquiv(gpa, &orig, &opt, tc.min_f, tc.max_f);
    }
}

/// Compact vector+memory SSA interpreter for proving bit-exact scalar vs vectorized equivalence.
const VecEvalVal = union(enum) {
    scalar: u64,
    vec: [32]u8,
};

fn readScalarMem(mem: []const u8, addr: u64, ty: ir.ScalarType) u64 {
    const off: usize = @intCast(addr);
    return switch (ty) {
        .i1, .i8 => mem[off],
        .i16 => std.mem.readInt(u16, mem[off..][0..2], .little),
        .i32, .f32 => std.mem.readInt(u32, mem[off..][0..4], .little),
        .i64, .f64, .ptr => std.mem.readInt(u64, mem[off..][0..8], .little),
        else => unreachable,
    };
}

fn writeScalarMem(mem: []u8, addr: u64, ty: ir.ScalarType, v: u64) void {
    const off: usize = @intCast(addr);
    switch (ty) {
        .i1, .i8 => mem[off] = @truncate(v),
        .i16 => std.mem.writeInt(u16, mem[off..][0..2], @truncate(v), .little),
        .i32, .f32 => std.mem.writeInt(u32, mem[off..][0..4], @truncate(v), .little),
        .i64, .f64, .ptr => std.mem.writeInt(u64, mem[off..][0..8], v, .little),
        else => unreachable,
    }
}

fn signExtendBits(val: u64, bits: u7) i64 {
    return switch (bits) {
        1 => @as(i64, @as(i1, @bitCast(@as(u1, @truncate(val))))),
        8 => @as(i64, @as(i8, @bitCast(@as(u8, @truncate(val))))),
        16 => @as(i64, @as(i16, @bitCast(@as(u16, @truncate(val))))),
        32 => @as(i64, @as(i32, @bitCast(@as(u32, @truncate(val))))),
        64 => @bitCast(val),
        else => unreachable,
    };
}

fn evalFCmpLane(elem: ir.VecElem, cond: ir.FCmpCond, a_bits: u64, b_bits: u64) bool {
    const is_nan: bool, const eq: bool, const lt: bool, const gt: bool = if (elem == .f32) blk: {
        const fa: f32 = @bitCast(@as(u32, @truncate(a_bits)));
        const fb: f32 = @bitCast(@as(u32, @truncate(b_bits)));
        const nan = std.math.isNan(fa) or std.math.isNan(fb);
        break :blk .{ nan, !nan and fa == fb, !nan and fa < fb, !nan and fa > fb };
    } else blk: {
        const fa: f64 = @bitCast(a_bits);
        const fb: f64 = @bitCast(b_bits);
        const nan = std.math.isNan(fa) or std.math.isNan(fb);
        break :blk .{ nan, !nan and fa == fb, !nan and fa < fb, !nan and fa > fb };
    };
    return switch (cond) {
        .oeq => eq,
        .one => !is_nan and !eq,
        .olt => lt,
        .ole => lt or eq,
        .ogt => gt,
        .oge => gt or eq,
        .ord => !is_nan,
        .ueq => is_nan or eq,
        .une => is_nan or !eq,
        .ult => is_nan or lt,
        .ule => is_nan or lt or eq,
        .ugt => is_nan or gt,
        .uge => is_nan or gt or eq,
        .uno => is_nan,
    };
}

fn evalVecSsa(func: *const Func, mem: []u8, entry_args: []const u64) u64 {
    var vals: [512]VecEvalVal = undefined;
    @memset(&vals, .{ .scalar = 0 });
    var cur_bb = ir.BlockId.fromIndex(0);
    const entry_blk = func.blockConst(cur_bb);
    for (entry_blk.params.items, 0..) |pid, i| {
        vals[pid.index()] = .{ .scalar = entry_args[i] };
    }
    var steps: usize = 0;
    while (steps < 200_000) : (steps += 1) {
        const blk = func.blockConst(cur_bb);
        for (blk.insts.items) |iid| {
            const inst = func.instConst(iid);
            switch (inst.op) {
                .iconst, .fconst => vals[iid.index()] = .{ .scalar = inst.data.imm64 },
                .vzero => vals[iid.index()] = .{ .vec = @splat(0) },
                .vsplat => {
                    const elem = inst.data.vsplat.elem;
                    const s = vals[inst.data.vsplat.a.index()].scalar;
                    const eb = elem.byteSize();
                    const total: usize = if (inst.ty == .v256) 32 else 16;
                    var out: [32]u8 = @splat(0);
                    var pos: usize = 0;
                    while (pos < total) : (pos += eb) {
                        writeScalarMem(&out, pos, elem.scalarType(), s);
                    }
                    vals[iid.index()] = .{ .vec = out };
                },
                .vbin => {
                    const vb = inst.data.vbin;
                    const va = vals[vb.a.index()].vec;
                    const vbv = vals[vb.b.index()].vec;
                    const eb = vb.elem.byteSize();
                    const total: usize = if (inst.ty == .v256) 32 else 16;
                    var out: [32]u8 = @splat(0);
                    var pos: usize = 0;
                    while (pos < total) : (pos += eb) {
                        const la = readScalarMem(&va, pos, vb.elem.scalarType());
                        const lb = readScalarMem(&vbv, pos, vb.elem.scalarType());
                        const lr: u64 = switch (vb.elem) {
                            .f32 => blk_f32: {
                                const fa: f32 = @bitCast(@as(u32, @truncate(la)));
                                const fb: f32 = @bitCast(@as(u32, @truncate(lb)));
                                const fr: f32 = switch (vb.op) {
                                    .add => fa + fb,
                                    .sub => fa - fb,
                                    .mul => fa * fb,
                                    else => unreachable,
                                };
                                break :blk_f32 @as(u32, @bitCast(fr));
                            },
                            .f64 => blk_f64: {
                                const fa: f64 = @bitCast(la);
                                const fb: f64 = @bitCast(lb);
                                const fr: f64 = switch (vb.op) {
                                    .add => fa + fb,
                                    .sub => fa - fb,
                                    .mul => fa * fb,
                                    else => unreachable,
                                };
                                break :blk_f64 @bitCast(fr);
                            },
                            else => blk_int: {
                                const elem_bits: u7 = @intCast(vb.elem.byteSize() * 8);
                                const sa: i64 = signExtendBits(la, elem_bits);
                                const sb: i64 = signExtendBits(lb, elem_bits);
                                break :blk_int switch (vb.op) {
                                    .add => la +% lb,
                                    .sub => la -% lb,
                                    .mul => la *% lb,
                                    .bit_and => la & lb,
                                    .bit_or => la | lb,
                                    .bit_xor => la ^ lb,
                                    .smin => if (sa < sb) la else lb,
                                    .smax => if (sa > sb) la else lb,
                                    .umin => if (la < lb) la else lb,
                                    .umax => if (la > lb) la else lb,
                                };
                            },
                        };
                        writeScalarMem(&out, pos, vb.elem.scalarType(), lr);
                    }
                    vals[iid.index()] = .{ .vec = out };
                },
                .vreduce => {
                    const vr = inst.data.vred;
                    const va = vals[vr.a.index()].vec;
                    const src_ty = func.instConst(vr.a).ty;
                    const eb = vr.elem.byteSize();
                    const total: usize = if (src_ty == .v256) 32 else 16;
                    const elem_bits: u7 = @intCast(eb * 8);
                    var acc: u64 = readScalarMem(&va, 0, vr.elem.scalarType());
                    var pos: usize = eb;
                    while (pos < total) : (pos += eb) {
                        const lv = readScalarMem(&va, pos, vr.elem.scalarType());
                        const sa = signExtendBits(acc, elem_bits);
                        const sb = signExtendBits(lv, elem_bits);
                        acc = switch (vr.op) {
                            .add => acc +% lv,
                            .bit_and => acc & lv,
                            .bit_or => acc | lv,
                            .bit_xor => acc ^ lv,
                            .smin => if (sb < sa) lv else acc,
                            .smax => if (sb > sa) lv else acc,
                            .umin => if (lv < acc) lv else acc,
                            .umax => if (lv > acc) lv else acc,
                        };
                    }
                    const mask: u64 = switch (vr.elem) {
                        .i8 => 0xff,
                        .i16 => 0xffff,
                        .i32 => 0xffff_ffff,
                        .i64 => 0xffff_ffff_ffff_ffff,
                        else => unreachable,
                    };
                    vals[iid.index()] = .{ .scalar = acc & mask };
                },
                .vextract => {
                    const vx = inst.data.vextract;
                    const va = vals[vx.a.index()].vec;
                    const pos: usize = @as(usize, vx.lane) * vx.elem.byteSize();
                    vals[iid.index()] = .{ .scalar = readScalarMem(&va, pos, vx.elem.scalarType()) };
                },
                .vinsert => {
                    const vi = inst.data.vinsert;
                    var out = vals[vi.vec.index()].vec;
                    const pos: usize = @as(usize, vi.lane) * vi.elem.byteSize();
                    writeScalarMem(&out, pos, vi.elem.scalarType(), vals[vi.val.index()].scalar);
                    vals[iid.index()] = .{ .vec = out };
                },
                .vload_ext => {
                    const vl = inst.data.vload_ext;
                    const base = vals[vl.ptr.index()].scalar;
                    const addr = base +% @as(u64, @bitCast(@as(i64, vl.off)));
                    const total: usize = if (inst.ty == .v256) 32 else 16;
                    const src_eb = vl.src_elem.byteSize();
                    const dst_eb = vl.dst_elem.byteSize();
                    const lanes = total / dst_eb;
                    const src_bits: u7 = @intCast(src_eb * 8);
                    var out: [32]u8 = @splat(0);
                    for (0..lanes) |li| {
                        const raw = readScalarMem(mem, addr + li * src_eb, vl.src_elem.scalarType());
                        const ext: u64 = if (vl.signed) @bitCast(signExtendBits(raw, src_bits)) else raw;
                        writeScalarMem(&out, li * dst_eb, vl.dst_elem.scalarType(), ext);
                    }
                    vals[iid.index()] = .{ .vec = out };
                },
                .vfma => {
                    const vf = inst.data.vfma;
                    const va = vals[vf.a.index()].vec;
                    const vbv = vals[vf.b.index()].vec;
                    const vcv = vals[vf.c.index()].vec;
                    const eb = vf.elem.byteSize();
                    const total: usize = if (inst.ty == .v256) 32 else 16;
                    var out: [32]u8 = @splat(0);
                    var pos: usize = 0;
                    while (pos < total) : (pos += eb) {
                        const la = readScalarMem(&va, pos, vf.elem.scalarType());
                        const lb = readScalarMem(&vbv, pos, vf.elem.scalarType());
                        const lc = readScalarMem(&vcv, pos, vf.elem.scalarType());
                        const lr: u64 = if (vf.elem == .f32) blk_f32: {
                            const fa: f32 = @bitCast(@as(u32, @truncate(la)));
                            const fb: f32 = @bitCast(@as(u32, @truncate(lb)));
                            const fc: f32 = @bitCast(@as(u32, @truncate(lc)));
                            break :blk_f32 @as(u32, @bitCast(@mulAdd(f32, fa, fb, fc)));
                        } else blk_f64: {
                            const fa: f64 = @bitCast(la);
                            const fb: f64 = @bitCast(lb);
                            const fc: f64 = @bitCast(lc);
                            break :blk_f64 @bitCast(@mulAdd(f64, fa, fb, fc));
                        };
                        writeScalarMem(&out, pos, vf.elem.scalarType(), lr);
                    }
                    vals[iid.index()] = .{ .vec = out };
                },
                .vcmp => {
                    const vc = inst.data.vcmp;
                    const va = vals[vc.a.index()].vec;
                    const vbv = vals[vc.b.index()].vec;
                    const eb = vc.elem.byteSize();
                    const total: usize = if (inst.ty == .v256) 32 else 16;
                    var out: [32]u8 = @splat(0);
                    var pos: usize = 0;
                    while (pos < total) : (pos += eb) {
                        const la = readScalarMem(&va, pos, vc.elem.scalarType());
                        const lb = readScalarMem(&vbv, pos, vc.elem.scalarType());
                        const hit: bool = if (!vc.is_float) blk_i: {
                            const elem_bits: u7 = @intCast(eb * 8);
                            const sa = signExtendBits(la, elem_bits);
                            const sb = signExtendBits(lb, elem_bits);
                            const ic: ir.ICmpCond = @fromBackingInt(vc.cond);
                            break :blk_i switch (ic) {
                                .eq => la == lb,
                                .ne => la != lb,
                                .slt => sa < sb,
                                .sle => sa <= sb,
                                .sgt => sa > sb,
                                .sge => sa >= sb,
                                .ult => la < lb,
                                .ule => la <= lb,
                                .ugt => la > lb,
                                .uge => la >= lb,
                            };
                        } else evalFCmpLane(vc.elem, @fromBackingInt(vc.cond), la, lb);
                        const mask_val: u64 = if (hit) std.math.maxInt(u64) else 0;
                        writeScalarMem(&out, pos, vc.elem.scalarType(), mask_val);
                    }
                    vals[iid.index()] = .{ .vec = out };
                },
                .vselect => {
                    const vs = inst.data.vselect;
                    const vm = vals[vs.mask.index()].vec;
                    const vt = vals[vs.t.index()].vec;
                    const vf = vals[vs.f.index()].vec;
                    const eb = vs.elem.byteSize();
                    const total: usize = if (inst.ty == .v256) 32 else 16;
                    var out: [32]u8 = @splat(0);
                    var pos: usize = 0;
                    while (pos < total) : (pos += eb) {
                        const msb = (vm[pos + eb - 1] & 0x80) != 0;
                        const src = if (msb) vt else vf;
                        @memcpy(out[pos..][0..eb], src[pos..][0..eb]);
                    }
                    vals[iid.index()] = .{ .vec = out };
                },
                .vmovemask => {
                    const src_inst = func.instConst(inst.data.un.a);
                    const v = vals[inst.data.un.a.index()].vec;
                    const total: usize = if (src_inst.ty == .v256) 32 else 16;
                    var mask: u32 = 0;
                    for (0..total) |lane| {
                        if ((v[lane] & 0x80) != 0) mask |= (@as(u32, 1) << @intCast(lane));
                    }
                    vals[iid.index()] = .{ .scalar = mask };
                },
                .vshufb => {
                    const va = vals[inst.data.bin.a.index()].vec;
                    const vb = vals[inst.data.bin.b.index()].vec;
                    const total: usize = if (inst.ty == .v256) 32 else 16;
                    var out: [32]u8 = @splat(0);
                    var lane_base: usize = 0;
                    while (lane_base < total) : (lane_base += 16) {
                        for (0..16) |j| {
                            const ctrl = vb[lane_base + j];
                            out[lane_base + j] = if ((ctrl & 0x80) != 0) 0 else va[lane_base + (ctrl & 0x0f)];
                        }
                    }
                    vals[iid.index()] = .{ .vec = out };
                },
                .gpu_builtin, .gpu_push_const, .gpu_shared_ptr, .gpu_barrier, .gpu_subgroup, .gpu_atomic => unreachable,
                .load => {
                    const base = vals[inst.data.load.ptr.index()].scalar;
                    const addr = base +% @as(u64, @bitCast(@as(i64, inst.data.load.off)));
                    if (inst.ty.isVector()) {
                        const sz: usize = if (inst.ty == .v256) 32 else 16;
                        var out: [32]u8 = @splat(0);
                        @memcpy(out[0..sz], mem[@intCast(addr)..][0..sz]);
                        vals[iid.index()] = .{ .vec = out };
                    } else {
                        vals[iid.index()] = .{ .scalar = readScalarMem(mem, addr, inst.ty) };
                    }
                },
                .store => {
                    const base = vals[inst.data.store.ptr.index()].scalar;
                    const addr = base +% @as(u64, @bitCast(@as(i64, inst.data.store.off)));
                    const vty = func.instConst(inst.data.store.val).ty;
                    if (vty.isVector()) {
                        const sz: usize = if (vty == .v256) 32 else 16;
                        const vv = vals[inst.data.store.val.index()].vec;
                        @memcpy(mem[@intCast(addr)..][0..sz], vv[0..sz]);
                    } else {
                        writeScalarMem(mem, addr, vty, vals[inst.data.store.val.index()].scalar);
                    }
                },
                .ptr_add => {
                    const a = vals[inst.data.bin.a.index()].scalar;
                    const b = vals[inst.data.bin.b.index()].scalar;
                    vals[iid.index()] = .{ .scalar = a +% b };
                },
                .ptr_to_int, .int_to_ptr => {
                    vals[iid.index()] = .{ .scalar = vals[inst.data.un.a.index()].scalar };
                },
                .add, .sub, .mul, .bit_and, .bit_or, .bit_xor, .shl => {
                    const a = vals[inst.data.bin.a.index()].scalar;
                    const b = vals[inst.data.bin.b.index()].scalar;
                    const mask: u64 = switch (inst.ty) {
                        .i1 => 1,
                        .i8 => 0xff,
                        .i16 => 0xffff,
                        .i32 => 0xffff_ffff,
                        .i64 => 0xffff_ffff_ffff_ffff,
                        else => unreachable,
                    };
                    const r: u64 = switch (inst.op) {
                        .add => a +% b,
                        .sub => a -% b,
                        .mul => a *% b,
                        .bit_and => a & b,
                        .bit_or => a | b,
                        .bit_xor => a ^ b,
                        .shl => a << @truncate(b),
                        else => unreachable,
                    };
                    vals[iid.index()] = .{ .scalar = r & mask };
                },
                .fadd, .fsub, .fmul => {
                    const a = vals[inst.data.bin.a.index()].scalar;
                    const b = vals[inst.data.bin.b.index()].scalar;
                    if (inst.ty == .f32) {
                        const fa: f32 = @bitCast(@as(u32, @truncate(a)));
                        const fb: f32 = @bitCast(@as(u32, @truncate(b)));
                        const fr: f32 = switch (inst.op) {
                            .fadd => fa + fb,
                            .fsub => fa - fb,
                            .fmul => fa * fb,
                            else => unreachable,
                        };
                        vals[iid.index()] = .{ .scalar = @as(u32, @bitCast(fr)) };
                    } else {
                        const fa: f64 = @bitCast(a);
                        const fb: f64 = @bitCast(b);
                        const fr: f64 = switch (inst.op) {
                            .fadd => fa + fb,
                            .fsub => fa - fb,
                            .fmul => fa * fb,
                            else => unreachable,
                        };
                        vals[iid.index()] = .{ .scalar = @bitCast(fr) };
                    }
                },
                .fma => {
                    const a = vals[inst.data.fma.a.index()].scalar;
                    const b = vals[inst.data.fma.b.index()].scalar;
                    const c = vals[inst.data.fma.c.index()].scalar;
                    if (inst.ty == .f32) {
                        const fa: f32 = @bitCast(@as(u32, @truncate(a)));
                        const fb: f32 = @bitCast(@as(u32, @truncate(b)));
                        const fc: f32 = @bitCast(@as(u32, @truncate(c)));
                        vals[iid.index()] = .{ .scalar = @as(u32, @bitCast(@mulAdd(f32, fa, fb, fc))) };
                    } else {
                        const fa: f64 = @bitCast(a);
                        const fb: f64 = @bitCast(b);
                        const fc: f64 = @bitCast(c);
                        vals[iid.index()] = .{ .scalar = @bitCast(@mulAdd(f64, fa, fb, fc)) };
                    }
                },
                .zext => {
                    vals[iid.index()] = .{ .scalar = vals[inst.data.un.a.index()].scalar };
                },
                .sext => {
                    const src_ty = func.instConst(inst.data.un.a).ty;
                    const src_bits: u7 = @intCast(src_ty.bitSize(func.target));
                    const dst_mask: u64 = switch (inst.ty) {
                        .i16 => 0xffff,
                        .i32 => 0xffff_ffff,
                        .i64 => 0xffff_ffff_ffff_ffff,
                        else => unreachable,
                    };
                    const sv: u64 = @bitCast(signExtendBits(vals[inst.data.un.a.index()].scalar, src_bits));
                    vals[iid.index()] = .{ .scalar = sv & dst_mask };
                },
                .icmp => {
                    const ic = inst.data.icmp;
                    const a = vals[ic.a.index()].scalar;
                    const b = vals[ic.b.index()].scalar;
                    const op_bits: u7 = @intCast(func.instConst(ic.a).ty.bitSize(func.target));
                    const sa = signExtendBits(a, op_bits);
                    const sb = signExtendBits(b, op_bits);
                    const res: bool = switch (ic.cond) {
                        .eq => a == b,
                        .ne => a != b,
                        .slt => sa < sb,
                        .sle => sa <= sb,
                        .sgt => sa > sb,
                        .sge => sa >= sb,
                        .ult => a < b,
                        .ule => a <= b,
                        .ugt => a > b,
                        .uge => a >= b,
                    };
                    vals[iid.index()] = .{ .scalar = @intFromBool(res) };
                },
                .fcmp => {
                    const fc = inst.data.fcmp;
                    const a = vals[fc.a.index()].scalar;
                    const b = vals[fc.b.index()].scalar;
                    const elem: ir.VecElem = if (func.instConst(fc.a).ty == .f32) .f32 else .f64;
                    vals[iid.index()] = .{ .scalar = @intFromBool(evalFCmpLane(elem, fc.cond, a, b)) };
                },
                .select => {
                    const sel = inst.data.select;
                    const take = (vals[sel.cond.index()].scalar & 1) != 0;
                    vals[iid.index()] = vals[(if (take) sel.t else sel.f).index()];
                },
                .jmp => {
                    const dst = inst.data.jmp.target;
                    const args = func.extraInsts(inst.data.jmp.args);
                    var tmp: [16]VecEvalVal = undefined;
                    for (args, 0..) |a, idx| tmp[idx] = vals[a.index()];
                    const dst_params = func.blockConst(dst).params.items;
                    for (dst_params, 0..) |p, idx| vals[p.index()] = tmp[idx];
                    cur_bb = dst;
                    break;
                },
                .br_if => {
                    const p = func.getBrIf(inst.data.br_if.payload);
                    const take = (vals[inst.data.br_if.cond.index()].scalar & 1) != 0;
                    const dst = if (take) p.then_bb else p.else_bb;
                    const args = func.extraInsts(if (take) p.then_args else p.else_args);
                    var tmp: [16]VecEvalVal = undefined;
                    for (args, 0..) |a, idx| tmp[idx] = vals[a.index()];
                    const dst_params = func.blockConst(dst).params.items;
                    for (dst_params, 0..) |dp, idx| vals[dp.index()] = tmp[idx];
                    cur_bb = dst;
                    break;
                },
                .ret => {
                    const rvals = func.extraInsts(inst.data.ret.vals);
                    return if (rvals.len > 0) vals[rvals[0].index()].scalar else 0;
                },
                else => unreachable,
            }
        }
    }
    unreachable;
}

test "vec_loop: integer reduction auto-vectorization (i8..i64, add/xor/or/and, v128+v256) bit-exact" {
    const gpa = testing.allocator;

    const specs = [_]struct { ty: ir.ScalarType, shift: u64, op: ir.Opcode }{
        .{ .ty = .i64, .shift = 3, .op = .add },
        .{ .ty = .i32, .shift = 2, .op = .add },
        .{ .ty = .i16, .shift = 1, .op = .add },
        .{ .ty = .i8, .shift = 0, .op = .add },
        .{ .ty = .i64, .shift = 3, .op = .bit_xor },
        .{ .ty = .i32, .shift = 2, .op = .bit_or },
        .{ .ty = .i64, .shift = 3, .op = .bit_and },
    };

    const cfgs = [_]vec_loop.VecConfig{
        .{ .vec_bytes = 32, .unroll_factor = 4, .has_int_mul_i16 = true, .has_int_mul_i32 = true, .has_float_vec = true },
        .{ .vec_bytes = 16, .unroll_factor = 2, .has_int_mul_i16 = true, .has_int_mul_i32 = false, .has_float_vec = true },
    };

    var mem_buf: [1024]u8 = undefined;
    for (&mem_buf, 0..) |*b, idx| {
        b.* = @truncate(idx *% 73 +% 19);
    }

    for (specs) |sp| {
        for (cfgs) |vc| {
            const buildRed = struct {
                fn build(alloc: std.mem.Allocator, ty: ir.ScalarType, shift: u64, op: ir.Opcode) !Func {
                    var f = Func.init("vec_red_test", .{ .ptr_bits = 64, .endian = .little });
                    try f.addRetType(alloc, ty);
                    const bb0 = try f.addBlock(alloc);
                    const bb_hdr = try f.addBlock(alloc);
                    const bb_body = try f.addBlock(alloc);
                    const bb_exit = try f.addBlock(alloc);

                    const base = try f.addBlockParam(alloc, bb0, .ptr);
                    const start = try f.addBlockParam(alloc, bb0, .i64);
                    const limit = try f.addBlockParam(alloc, bb0, .i64);
                    const init_acc = try f.addBlockParam(alloc, bb0, ty);
                    const c1 = try f.addIconst(alloc, bb0, .i64, 1);
                    const csh = if (shift > 0) try f.addIconst(alloc, bb0, .i64, shift) else ir.InstId.none;
                    _ = try f.addJmp(alloc, bb0, bb_hdr, &.{ start, init_acc });

                    const iv = try f.addBlockParam(alloc, bb_hdr, .i64);
                    const acc = try f.addBlockParam(alloc, bb_hdr, ty);
                    const cond = try f.appendInst(alloc, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = iv, .b = limit } });
                    _ = try f.addBrIf(alloc, bb_hdr, cond, bb_body, &.{}, bb_exit, &.{});

                    const off = if (shift > 0)
                        try f.appendInst(alloc, bb_body, .shl, .i64, .{ .bin = .{ .a = iv, .b = csh } })
                    else
                        iv;
                    const ptr = try f.appendInst(alloc, bb_body, .ptr_add, .ptr, .{ .bin = .{ .a = base, .b = off } });
                    const ld = try f.appendInst(alloc, bb_body, .load, ty, .{ .load = .{ .ptr = ptr, .off = 0, .flags = MemFlags.fromAlign(1) } });
                    const acc_next = try f.appendInst(alloc, bb_body, op, ty, .{ .bin = .{ .a = acc, .b = ld } });
                    const iv_next = try f.appendInst(alloc, bb_body, .add, .i64, .{ .bin = .{ .a = iv, .b = c1 } });
                    _ = try f.addJmp(alloc, bb_body, bb_hdr, &.{ iv_next, acc_next });

                    _ = try f.addRet(alloc, bb_exit, &.{acc});
                    return f;
                }
            };

            var orig = try buildRed.build(gpa, sp.ty, sp.shift, sp.op);
            defer orig.deinit(gpa);
            var opt = try buildRed.build(gpa, sp.ty, sp.shift, sp.op);
            defer opt.deinit(gpa);

            try verify_mod.verify(gpa, &opt);
            var c = try Cfg.compute(gpa, &opt);
            defer c.deinit(gpa);
            const st = try vec_loop.run(gpa, &opt, &c, vc);
            try verify_mod.verify(gpa, &opt);
            try testing.expectEqual(@as(u32, 1), st.loops_vectorized);
            try testing.expectEqual(@as(u32, 1), st.reductions_vectorized);

            const starts = [_]u64{ 0, 1, 3, 7 };
            const inits = [_]u64{ 0, 0x5a, 0xdeadbeef_cafebabe };
            const mask: u64 = switch (sp.ty) {
                .i8 => 0xff,
                .i16 => 0xffff,
                .i32 => 0xffff_ffff,
                .i64 => 0xffff_ffff_ffff_ffff,
                else => unreachable,
            };
            for (starts) |s_idx| {
                for (inits) |raw_init| {
                    const init_v = raw_init & mask;
                    var len: u64 = 0;
                    while (len <= 67) : (len += 1) {
                        const lim = s_idx + len;
                        const r_orig = evalVecSsa(&orig, &mem_buf, &.{ 0, s_idx, lim, init_v });
                        const r_opt = evalVecSsa(&opt, &mem_buf, &.{ 0, s_idx, lim, init_v });
                        try testing.expectEqual(r_orig, r_opt);
                    }
                }
            }
            // Also test start > limit (0-trip inverted range)
            try testing.expectEqual(
                evalVecSsa(&orig, &mem_buf, &.{ 0, 10, 3, 42 & mask }),
                evalVecSsa(&opt, &mem_buf, &.{ 0, 10, 3, 42 & mask }),
            );
        }
    }
}

test "vec_loop: elementwise f64 AXPY & integer map with runtime overlap/alias safety" {
    const gpa = testing.allocator;
    const vc: vec_loop.VecConfig = .{
        .vec_bytes = 32,
        .unroll_factor = 4,
        .has_int_mul_i16 = true,
        .has_int_mul_i32 = true,
        .has_float_vec = true,
    };

    // dst[i] = a[i] +% b[i] (u32) — test disjoint, in-place (dst==a), and ALL overlapping offsets!
    const buildAddMap = struct {
        fn build(alloc: std.mem.Allocator) !Func {
            var f = Func.init("vec_add_map", .{ .ptr_bits = 64, .endian = .little });
            const bb0 = try f.addBlock(alloc);
            const bb_hdr = try f.addBlock(alloc);
            const bb_body = try f.addBlock(alloc);
            const bb_exit = try f.addBlock(alloc);

            const dst_p = try f.addBlockParam(alloc, bb0, .ptr);
            const a_p = try f.addBlockParam(alloc, bb0, .ptr);
            const b_p = try f.addBlockParam(alloc, bb0, .ptr);
            const lim = try f.addBlockParam(alloc, bb0, .i64);
            const c0 = try f.addIconst(alloc, bb0, .i64, 0);
            const c1 = try f.addIconst(alloc, bb0, .i64, 1);
            const c2 = try f.addIconst(alloc, bb0, .i64, 2);
            _ = try f.addJmp(alloc, bb0, bb_hdr, &.{c0});

            const iv = try f.addBlockParam(alloc, bb_hdr, .i64);
            const cond = try f.appendInst(alloc, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = iv, .b = lim } });
            _ = try f.addBrIf(alloc, bb_hdr, cond, bb_body, &.{}, bb_exit, &.{});

            const off = try f.appendInst(alloc, bb_body, .shl, .i64, .{ .bin = .{ .a = iv, .b = c2 } });
            const ap = try f.appendInst(alloc, bb_body, .ptr_add, .ptr, .{ .bin = .{ .a = a_p, .b = off } });
            const bp = try f.appendInst(alloc, bb_body, .ptr_add, .ptr, .{ .bin = .{ .a = b_p, .b = off } });
            const dp = try f.appendInst(alloc, bb_body, .ptr_add, .ptr, .{ .bin = .{ .a = dst_p, .b = off } });
            const va = try f.appendInst(alloc, bb_body, .load, .i32, .{ .load = .{ .ptr = ap, .off = 0, .flags = MemFlags.fromAlign(4) } });
            const vb = try f.appendInst(alloc, bb_body, .load, .i32, .{ .load = .{ .ptr = bp, .off = 0, .flags = MemFlags.fromAlign(4) } });
            const sum = try f.appendInst(alloc, bb_body, .add, .i32, .{ .bin = .{ .a = va, .b = vb } });
            _ = try f.appendInst(alloc, bb_body, .store, .void, .{ .store = .{ .ptr = dp, .val = sum, .off = 0, .flags = MemFlags.fromAlign(4) } });
            const iv_next = try f.appendInst(alloc, bb_body, .add, .i64, .{ .bin = .{ .a = iv, .b = c1 } });
            _ = try f.addJmp(alloc, bb_body, bb_hdr, &.{iv_next});

            _ = try f.addRet(alloc, bb_exit, &.{});
            return f;
        }
    };

    var orig = try buildAddMap.build(gpa);
    defer orig.deinit(gpa);
    var opt = try buildAddMap.build(gpa);
    defer opt.deinit(gpa);

    var c = try Cfg.compute(gpa, &opt);
    defer c.deinit(gpa);
    const st = try vec_loop.run(gpa, &opt, &c, vc);
    try verify_mod.verify(gpa, &opt);
    try testing.expectEqual(@as(u32, 1), st.loops_vectorized);
    try testing.expectEqual(@as(u32, 1), st.maps_vectorized);

    var mem_a: [1024]u8 = undefined;
    var mem_b: [1024]u8 = undefined;
    // Test disjoint, in-place (dst==a), and overlapping offsets (-16..+16 bytes)
    const dst_offs = [_]u64{ 512, 64, 60, 68, 66, 72, 96 };
    for (dst_offs) |doff| {
        var len: u64 = 0;
        while (len <= 35) : (len += 1) {
            for (&mem_a, 0..) |*x, i| x.* = @truncate(i *% 31 +% 7);
            mem_b = mem_a;
            _ = evalVecSsa(&orig, &mem_a, &.{ doff, 64, 256, len });
            _ = evalVecSsa(&opt, &mem_b, &.{ doff, 64, 256, len });
            try testing.expectEqualSlices(u8, &mem_a, &mem_b);
        }
    }
}

test "vec_loop negative: float reduction and volatile load must NOT vectorize" {
    const gpa = testing.allocator;
    const vc: vec_loop.VecConfig = .{
        .vec_bytes = 32,
        .unroll_factor = 4,
        .has_int_mul_i16 = true,
        .has_int_mul_i32 = true,
        .has_float_vec = true,
    };

    // 1. Float reduction (fadd is NOT associative in IEEE-754) -> MUST NOT vectorize!
    {
        var f = Func.init("vec_neg_fadd_red", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .f64);
        const bb0 = try f.addBlock(gpa);
        const bb_hdr = try f.addBlock(gpa);
        const bb_body = try f.addBlock(gpa);
        const bb_exit = try f.addBlock(gpa);
        const base = try f.addBlockParam(gpa, bb0, .ptr);
        const lim = try f.addBlockParam(gpa, bb0, .i64);
        const c0 = try f.addIconst(gpa, bb0, .i64, 0);
        const f0 = try f.appendInst(gpa, bb0, .fconst, .f64, .{ .imm64 = 0 });
        const c1 = try f.addIconst(gpa, bb0, .i64, 1);
        const c3 = try f.addIconst(gpa, bb0, .i64, 3);
        _ = try f.addJmp(gpa, bb0, bb_hdr, &.{ c0, f0 });

        const iv = try f.addBlockParam(gpa, bb_hdr, .i64);
        const acc = try f.addBlockParam(gpa, bb_hdr, .f64);
        const cond = try f.appendInst(gpa, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = iv, .b = lim } });
        _ = try f.addBrIf(gpa, bb_hdr, cond, bb_body, &.{}, bb_exit, &.{});

        const off = try f.appendInst(gpa, bb_body, .shl, .i64, .{ .bin = .{ .a = iv, .b = c3 } });
        const ptr = try f.appendInst(gpa, bb_body, .ptr_add, .ptr, .{ .bin = .{ .a = base, .b = off } });
        const ld = try f.appendInst(gpa, bb_body, .load, .f64, .{ .load = .{ .ptr = ptr, .off = 0, .flags = MemFlags.fromAlign(8) } });
        const acc_next = try f.appendInst(gpa, bb_body, .fadd, .f64, .{ .bin = .{ .a = acc, .b = ld } });
        const iv_next = try f.appendInst(gpa, bb_body, .add, .i64, .{ .bin = .{ .a = iv, .b = c1 } });
        _ = try f.addJmp(gpa, bb_body, bb_hdr, &.{ iv_next, acc_next });
        _ = try f.addRet(gpa, bb_exit, &.{acc});

        var c = try Cfg.compute(gpa, &f);
        defer c.deinit(gpa);
        const st = try vec_loop.run(gpa, &f, &c, vc);
        try testing.expectEqual(@as(u32, 0), st.loops_vectorized);
    }

    // 2. Volatile load -> MUST NOT vectorize!
    {
        var f = Func.init("vec_neg_volatile", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const bb_hdr = try f.addBlock(gpa);
        const bb_body = try f.addBlock(gpa);
        const bb_exit = try f.addBlock(gpa);
        const base = try f.addBlockParam(gpa, bb0, .ptr);
        const lim = try f.addBlockParam(gpa, bb0, .i64);
        const c0 = try f.addIconst(gpa, bb0, .i64, 0);
        const c1 = try f.addIconst(gpa, bb0, .i64, 1);
        const c3 = try f.addIconst(gpa, bb0, .i64, 3);
        _ = try f.addJmp(gpa, bb0, bb_hdr, &.{ c0, c0 });

        const iv = try f.addBlockParam(gpa, bb_hdr, .i64);
        const acc = try f.addBlockParam(gpa, bb_hdr, .i64);
        const cond = try f.appendInst(gpa, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = iv, .b = lim } });
        _ = try f.addBrIf(gpa, bb_hdr, cond, bb_body, &.{}, bb_exit, &.{});

        const off = try f.appendInst(gpa, bb_body, .shl, .i64, .{ .bin = .{ .a = iv, .b = c3 } });
        const ptr = try f.appendInst(gpa, bb_body, .ptr_add, .ptr, .{ .bin = .{ .a = base, .b = off } });
        const ld = try f.appendInst(gpa, bb_body, .load, .i64, .{ .load = .{ .ptr = ptr, .off = 0, .flags = .{ .is_volatile = true, .align_log2 = 3 } } });
        const acc_next = try f.appendInst(gpa, bb_body, .add, .i64, .{ .bin = .{ .a = acc, .b = ld } });
        const iv_next = try f.appendInst(gpa, bb_body, .add, .i64, .{ .bin = .{ .a = iv, .b = c1 } });
        _ = try f.addJmp(gpa, bb_body, bb_hdr, &.{ iv_next, acc_next });
        _ = try f.addRet(gpa, bb_exit, &.{acc});

        var c = try Cfg.compute(gpa, &f);
        defer c.deinit(gpa);
        const st = try vec_loop.run(gpa, &f, &c, vc);
        try testing.expectEqual(@as(u32, 0), st.loops_vectorized);
    }

    // 3. Neon F3 regression: dead non-volatile `.load` in loop body MUST NOT be dropped
    //    by vectorizing the loop around only the live store/reduction!
    {
        var f = Func.init("vec_neg_dead_load", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const bb_hdr = try f.addBlock(gpa);
        const bb_body = try f.addBlock(gpa);
        const bb_exit = try f.addBlock(gpa);
        const dst_p = try f.addBlockParam(gpa, bb0, .ptr);
        const src_p = try f.addBlockParam(gpa, bb0, .ptr);
        const bad_p = try f.addBlockParam(gpa, bb0, .ptr);
        const lim = try f.addBlockParam(gpa, bb0, .i64);
        const c0 = try f.addIconst(gpa, bb0, .i64, 0);
        const c1 = try f.addIconst(gpa, bb0, .i64, 1);
        const c2 = try f.addIconst(gpa, bb0, .i64, 2);
        _ = try f.addJmp(gpa, bb0, bb_hdr, &.{c0});

        const iv = try f.addBlockParam(gpa, bb_hdr, .i64);
        const cond = try f.appendInst(gpa, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = iv, .b = lim } });
        _ = try f.addBrIf(gpa, bb_hdr, cond, bb_body, &.{}, bb_exit, &.{});

        const off = try f.appendInst(gpa, bb_body, .shl, .i64, .{ .bin = .{ .a = iv, .b = c2 } });
        const bp = try f.appendInst(gpa, bb_body, .ptr_add, .ptr, .{ .bin = .{ .a = bad_p, .b = off } });
        // Dead side-effecting load (e.g. after `x ^ x -> 0` in GVN)
        _ = try f.appendInst(gpa, bb_body, .load, .i32, .{ .load = .{ .ptr = bp, .off = 0, .flags = MemFlags.fromAlign(4) } });
        const sp = try f.appendInst(gpa, bb_body, .ptr_add, .ptr, .{ .bin = .{ .a = src_p, .b = off } });
        const dp = try f.appendInst(gpa, bb_body, .ptr_add, .ptr, .{ .bin = .{ .a = dst_p, .b = off } });
        const sv = try f.appendInst(gpa, bb_body, .load, .i32, .{ .load = .{ .ptr = sp, .off = 0, .flags = MemFlags.fromAlign(4) } });
        _ = try f.appendInst(gpa, bb_body, .store, .void, .{ .store = .{ .ptr = dp, .val = sv, .off = 0, .flags = MemFlags.fromAlign(4) } });
        const iv_next = try f.appendInst(gpa, bb_body, .add, .i64, .{ .bin = .{ .a = iv, .b = c1 } });
        _ = try f.addJmp(gpa, bb_body, bb_hdr, &.{iv_next});
        _ = try f.addRet(gpa, bb_exit, &.{});

        var c = try Cfg.compute(gpa, &f);
        defer c.deinit(gpa);
        const st = try vec_loop.run(gpa, &f, &c, vc);
        try testing.expectEqual(@as(u32, 0), st.loops_vectorized);
    }
}

test "zest-2m3.3: simplify_cfg threads const param to 0-succ panic sink even when param escapes to hot continuation" {
    const gpa = testing.allocator;

    // Positive: `bb0 -> br_if(is_null, bb_cap(0), bb_nonnull)`,
    // `bb_nonnull -> jmp bb_cap(loaded_cap)`,
    // `bb_cap(c) -> br_if(c < 1, bb_panic(), bb_use())`,
    // `bb_use -> ret (c - 1)` (so `c` escapes `bb_cap`, but `bb_panic` is 0-succ and doesn't use `c`!).
    {
        var f = Func.init("thread_panic_sink_pos", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i32);

        const bb0 = try f.addBlock(gpa);
        const bb_nonnull = try f.addBlock(gpa);
        const bb_cap = try f.addBlock(gpa);
        const bb_panic = try f.addBlock(gpa);
        const bb_use = try f.addBlock(gpa);

        const is_null = try f.addBlockParam(gpa, bb0, .i1);
        const loaded_cap = try f.addBlockParam(gpa, bb0, .i32);
        const c0 = try f.addIconst(gpa, bb0, .i32, 0);
        const c1 = try f.addIconst(gpa, bb0, .i32, 1);
        _ = try f.addBrIf(gpa, bb0, is_null, bb_cap, &.{c0}, bb_nonnull, &.{});

        _ = try f.addJmp(gpa, bb_nonnull, bb_cap, &.{loaded_cap});

        const c_param = try f.addBlockParam(gpa, bb_cap, .i32);
        const mask = try f.appendInst(gpa, bb_cap, .sub, .i32, .{ .bin = .{ .a = c_param, .b = c1 } });
        const lt1 = try f.appendInst(gpa, bb_cap, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = c_param, .b = c1 } });
        _ = try f.addBrIf(gpa, bb_cap, lt1, bb_panic, &.{}, bb_use, &.{});

        _ = try f.appendInst(gpa, bb_panic, .trap, .void, .{ .none = {} });

        _ = try f.addRet(gpa, bb_use, &.{mask});

        try verify_mod.verify(gpa, &f);
        const st = try simplify_cfg.run(gpa, &f);
        try verify_mod.verify(gpa, &f);
        try testing.expect(st.jumps_threaded >= 1);
    }

    // Negative: if 0-succ target `bb_ret` DOES use `c_param` directly (not passed as a block param),
    // threading `bb0 -> bb_ret` would violate SSA dominance and MUST NOT happen!
    {
        var f = Func.init("thread_panic_sink_neg", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i32);

        const bb0 = try f.addBlock(gpa);
        const bb_nonnull = try f.addBlock(gpa);
        const bb_cap = try f.addBlock(gpa);
        const bb_ret = try f.addBlock(gpa);
        const bb_use = try f.addBlock(gpa);

        const is_null = try f.addBlockParam(gpa, bb0, .i1);
        const loaded_cap = try f.addBlockParam(gpa, bb0, .i32);
        const c0 = try f.addIconst(gpa, bb0, .i32, 0);
        const c1 = try f.addIconst(gpa, bb0, .i32, 1);
        _ = try f.addBrIf(gpa, bb0, is_null, bb_cap, &.{c0}, bb_nonnull, &.{});

        _ = try f.addJmp(gpa, bb_nonnull, bb_cap, &.{loaded_cap});

        const c_param = try f.addBlockParam(gpa, bb_cap, .i32);
        const lt1 = try f.appendInst(gpa, bb_cap, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = c_param, .b = c1 } });
        _ = try f.addBrIf(gpa, bb_cap, lt1, bb_ret, &.{}, bb_use, &.{});

        // `bb_ret` directly references `c_param` (not via block param) -> threading would break dominance!
        _ = try f.addRet(gpa, bb_ret, &.{c_param});

        const mask = try f.appendInst(gpa, bb_use, .sub, .i32, .{ .bin = .{ .a = c_param, .b = c1 } });
        _ = try f.addRet(gpa, bb_use, &.{mask});

        try verify_mod.verify(gpa, &f);
        const st = try simplify_cfg.run(gpa, &f);
        try verify_mod.verify(gpa, &f);
        try testing.expectEqual(@as(u32, 0), st.jumps_threaded);
    }
}

test "zest-2m3.3: licm alias-aware DomTree load forwarding across disjoint field stores & read-only loops" {
    const gpa = testing.allocator;

    // 1. Positive: disjoint struct-field store `[p+8]` must NOT block forwarding `[p+0]`!
    {
        var f = Func.init("dom_fwd_disjoint_field", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);

        const bb0 = try f.addBlock(gpa);
        const bb1 = try f.addBlock(gpa);
        const bb2 = try f.addBlock(gpa);
        const bb3 = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const cond = try f.addBlockParam(gpa, bb0, .i1);
        const c1 = try f.addIconst(gpa, bb0, .i64, 1);

        const v1 = try f.appendInst(gpa, bb0, .load, .i64, .{ .load = .{ .ptr = p, .off = 0, .flags = MemFlags.fromAlign(8) } });
        _ = try f.addBrIf(gpa, bb0, cond, bb1, &.{}, bb2, &.{});

        _ = try f.appendInst(gpa, bb1, .store, .void, .{ .store = .{ .ptr = p, .val = c1, .off = 8, .flags = MemFlags.fromAlign(8) } });
        _ = try f.addJmp(gpa, bb1, bb3, &.{});
        _ = try f.addJmp(gpa, bb2, bb3, &.{});

        const v2 = try f.appendInst(gpa, bb3, .load, .i64, .{ .load = .{ .ptr = p, .off = 0, .flags = MemFlags.fromAlign(8) } });
        const sum = try f.appendInst(gpa, bb3, .add, .i64, .{ .bin = .{ .a = v1, .b = v2 } });
        _ = try f.addRet(gpa, bb3, &.{sum});

        var c = try Cfg.compute(gpa, &f);
        defer c.deinit(gpa);
        const st = try licm.run(gpa, &f, &c);
        try verify_mod.verify(gpa, &f);
        try testing.expectEqual(@as(u32, 1), st.loads_forwarded);
    }

    // 2. Positive: read-only inner loop between dom load and exit load MUST forward!
    {
        var f = Func.init("dom_fwd_ro_loop", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);

        const bb0 = try f.addBlock(gpa);
        const bb_lp = try f.addBlock(gpa);
        const bb_exit = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const lim = try f.addBlockParam(gpa, bb0, .i64);
        const c0 = try f.addIconst(gpa, bb0, .i64, 0);
        const c1 = try f.addIconst(gpa, bb0, .i64, 1);

        const v1 = try f.appendInst(gpa, bb0, .load, .i64, .{ .load = .{ .ptr = p, .off = 0, .flags = MemFlags.fromAlign(8) } });
        _ = try f.addJmp(gpa, bb0, bb_lp, &.{c0});

        const iv = try f.addBlockParam(gpa, bb_lp, .i64);
        const iv_n = try f.appendInst(gpa, bb_lp, .add, .i64, .{ .bin = .{ .a = iv, .b = c1 } });
        const cont = try f.appendInst(gpa, bb_lp, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = iv_n, .b = lim } });
        _ = try f.addBrIf(gpa, bb_lp, cont, bb_lp, &.{iv_n}, bb_exit, &.{});

        const v2 = try f.appendInst(gpa, bb_exit, .load, .i64, .{ .load = .{ .ptr = p, .off = 0, .flags = MemFlags.fromAlign(8) } });
        const sum = try f.appendInst(gpa, bb_exit, .add, .i64, .{ .bin = .{ .a = v1, .b = v2 } });
        _ = try f.addRet(gpa, bb_exit, &.{sum});

        var c = try Cfg.compute(gpa, &f);
        defer c.deinit(gpa);
        const st = try licm.run(gpa, &f, &c);
        try verify_mod.verify(gpa, &f);
        try testing.expectEqual(@as(u32, 1), st.loads_forwarded);
    }

    // 3. Negative: load inside loop followed by aliasing store in the SAME loop block MUST NOT forward!
    {
        var f = Func.init("dom_fwd_loop_self_clobber", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);

        const bb0 = try f.addBlock(gpa);
        const bb_lp = try f.addBlock(gpa);
        const bb_exit = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const lim = try f.addBlockParam(gpa, bb0, .i64);
        const c0 = try f.addIconst(gpa, bb0, .i64, 0);
        const c1 = try f.addIconst(gpa, bb0, .i64, 1);
        const c99 = try f.addIconst(gpa, bb0, .i64, 99);

        const v1 = try f.appendInst(gpa, bb0, .load, .i64, .{ .load = .{ .ptr = p, .off = 0, .flags = MemFlags.fromAlign(8) } });
        _ = try f.addJmp(gpa, bb0, bb_lp, &.{ c0, v1 });

        const iv = try f.addBlockParam(gpa, bb_lp, .i64);
        const acc = try f.addBlockParam(gpa, bb_lp, .i64);
        const v2 = try f.appendInst(gpa, bb_lp, .load, .i64, .{ .load = .{ .ptr = p, .off = 0, .flags = MemFlags.fromAlign(8) } });
        _ = try f.appendInst(gpa, bb_lp, .store, .void, .{ .store = .{ .ptr = p, .val = c99, .off = 0, .flags = MemFlags.fromAlign(8) } });
        const acc_n = try f.appendInst(gpa, bb_lp, .add, .i64, .{ .bin = .{ .a = acc, .b = v2 } });
        const iv_n = try f.appendInst(gpa, bb_lp, .add, .i64, .{ .bin = .{ .a = iv, .b = c1 } });
        const cont = try f.appendInst(gpa, bb_lp, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = iv_n, .b = lim } });
        _ = try f.addBrIf(gpa, bb_lp, cont, bb_lp, &.{ iv_n, acc_n }, bb_exit, &.{acc_n});

        const res = try f.addBlockParam(gpa, bb_exit, .i64);
        _ = try f.addRet(gpa, bb_exit, &.{res});

        var c = try Cfg.compute(gpa, &f);
        defer c.deinit(gpa);
        const st = try licm.run(gpa, &f, &c);
        try verify_mod.verify(gpa, &f);
        // `v2` MUST NOT be naively forwarded to `v1` across the backedge store `store [p], c99`:
        // it is promoted to a 3rd loop-header block param receiving `v1` on entry and `c99` on backedge!
        try testing.expectEqual(@as(u32, 1), st.loads_promoted);
        try testing.expectEqual(@as(usize, 3), f.blockConst(bb_lp).params.items.len);
        const lp_phi = f.blockConst(bb_lp).params.items[2];
        try testing.expectEqual(lp_phi, f.instConst(acc_n).data.bin.b);
        const br_lp = f.getBrIf(f.instConst(f.blockConst(bb_lp).terminator().?).data.br_if.payload);
        try testing.expectEqual(c99, f.extraInsts(br_lp.then_args)[2]);
    }

    // 4. Negative: overlapping field store `[p+4] i32` vs `[p+0] i64` MUST NOT forward!
    {
        var f = Func.init("dom_fwd_overlap_field", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);

        const bb0 = try f.addBlock(gpa);
        const bb1 = try f.addBlock(gpa);
        const bb2 = try f.addBlock(gpa);
        const bb3 = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const cond = try f.addBlockParam(gpa, bb0, .i1);
        const c1 = try f.addIconst(gpa, bb0, .i32, 1);

        const v1 = try f.appendInst(gpa, bb0, .load, .i64, .{ .load = .{ .ptr = p, .off = 0, .flags = MemFlags.fromAlign(8) } });
        _ = try f.addBrIf(gpa, bb0, cond, bb1, &.{}, bb2, &.{});

        _ = try f.appendInst(gpa, bb1, .store, .void, .{ .store = .{ .ptr = p, .val = c1, .off = 4, .flags = MemFlags.fromAlign(4) } });
        _ = try f.addJmp(gpa, bb1, bb3, &.{});
        _ = try f.addJmp(gpa, bb2, bb3, &.{});

        const v2 = try f.appendInst(gpa, bb3, .load, .i64, .{ .load = .{ .ptr = p, .off = 0, .flags = MemFlags.fromAlign(8) } });
        const sum = try f.appendInst(gpa, bb3, .add, .i64, .{ .bin = .{ .a = v1, .b = v2 } });
        _ = try f.addRet(gpa, bb3, &.{sum});

        var c = try Cfg.compute(gpa, &f);
        defer c.deinit(gpa);
        const st = try licm.run(gpa, &f, &c);
        try verify_mod.verify(gpa, &f);
        try testing.expectEqual(@as(u32, 0), st.loads_forwarded);
    }
}

test "zest-2m3.3: range exhaustive 8-bit: unsigned add no-overflow (a +% C >=u a) implies sum >=u C" {
    const gpa = testing.allocator;

    // Positive: `s = a +% 48; if (s <u a) trap; if (s <u 48) trap;` -> second check MUST fold to false!
    // Negative: `s = a +% 48; if (s <u a) trap; if (s <u 49) trap;` -> second check MUST NOT fold (a=0 => s=48 < 49 traps)!
    inline for (.{
        .{ .lim = @as(u64, 48), .min_f = @as(u32, 1), .max_f = @as(u32, 4) },
        .{ .lim = @as(u64, 49), .min_f = @as(u32, 0), .max_f = @as(u32, 0) },
    }) |tc| {
        const buildFn = struct {
            fn build(alloc: std.mem.Allocator) !Func {
                var f = Func.init("exh_uadd_noovf", .{ .ptr_bits = 64, .endian = .little });
                try f.ret_types.append(alloc, .i8);
                const bb0 = try f.addBlock(alloc);
                const bb_ok = try f.addBlock(alloc);
                const bb_trap = try f.addBlock(alloc);
                const bb_done = try f.addBlock(alloc);
                const a = try f.addBlockParam(alloc, bb0, .i8);
                const c48 = try f.addIconst(alloc, bb0, .i8, 48);
                const clim = try f.addIconst(alloc, bb0, .i8, tc.lim);
                const s = try f.appendInst(alloc, bb0, .add, .i8, .{ .bin = .{ .a = a, .b = c48 } });
                const ovf = try f.appendInst(alloc, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = s, .b = a } });
                _ = try f.addBrIf(alloc, bb0, ovf, bb_trap, &.{}, bb_ok, &.{});
                const dead_chk = try f.appendInst(alloc, bb_ok, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = s, .b = clim } });
                _ = try f.addBrIf(alloc, bb_ok, dead_chk, bb_trap, &.{}, bb_done, &.{});
                _ = try f.addRet(alloc, bb_done, &.{s});
                _ = try f.appendInst(alloc, bb_trap, .trap, .void, .{ .none = {} });
                return f;
            }
        };
        var orig = try buildFn.build(gpa);
        defer orig.deinit(gpa);
        var opt = try buildFn.build(gpa);
        defer opt.deinit(gpa);
        try expectExhaustiveU8SingleEquiv(gpa, &orig, &opt, tc.min_f, tc.max_f);
    }
}

fn countBlockSpillEdits(vfunc: *const mach.VFunc, alloc: *const regalloc.AllocResult, bid: mach.MBlockId) usize {
    var count: usize = 0;
    const blk = vfunc.blockConst(bid);
    for (blk.insts.items) |iid| {
        for (alloc.beforeInstEdits(iid)) |ed| {
            if (ed == .load_spill or ed == .store_spill) count += 1;
        }
        for (alloc.afterInstEdits(iid)) |ed| {
            if (ed == .load_spill or ed == .store_spill) count += 1;
        }
    }
    return count;
}

test "zest-2m3.4: exact segmented live ranges avoid false call-clobber spills across cold panic holes" {
    const gpa = testing.allocator;
    const r0 = mach.PhysReg.fromIndex(0);
    const r1 = mach.PhysReg.fromIndex(1);

    // 4-GPR mock_x86_target (2 caller-saved r0,r1 + 2 callee-saved r2,r3).
    // Two values `k0, k1` live across a call -> occupy BOTH callee-saved regs (r2, r3).
    // A short temporary `tmp = k0 + k1` is tested and ONLY used again in a cold exit
    // block laid out AFTER the call block. With flat [start, end], `tmp` falsely spans
    // the call and spills; with exact segmented live ranges, `tmp` lives in a caller-saved
    // register with 0 spills!
    var vf = mach.VFunc.init("hole_cold_panic", mock_x86_target);
    defer vf.deinit(gpa);

    const bb0 = try vf.addBlock(gpa);
    const bb_hot = try vf.addBlock(gpa);
    const bb_cold = try vf.addBlock(gpa);
    vf.block(bb_cold).is_cold = true;

    const k0 = try vf.addVReg(gpa, .gp, 8);
    const k1 = try vf.addVReg(gpa, .gp, 8);
    _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.entry_args), &.{
        .{ .vreg = k0, .kind = .def, .constraint = .{ .fixed = r0 } },
        .{ .vreg = k1, .kind = .def, .constraint = .{ .fixed = r1 } },
    }, .{});

    const tmp = try vf.addVReg(gpa, .gp, 8);
    _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.add2), &.{
        .{ .vreg = tmp, .kind = .def, .constraint = .{ .tied = 1 } },
        .{ .vreg = k0, .kind = .use },
        .{ .vreg = k1, .kind = .use },
    }, .{});
    const lim = try vf.addVReg(gpa, .gp, 8);
    _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.mov_imm), &.{.{ .vreg = lim, .kind = .def }}, .{ .payload = 100 });
    const cond = try vf.addVReg(gpa, .gp, 8);
    _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.cmp_lt), &.{
        .{ .vreg = cond, .kind = .def },
        .{ .vreg = tmp, .kind = .use },
        .{ .vreg = lim, .kind = .use },
    }, .{});
    _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.br_if), &.{.{ .vreg = cond, .kind = .use }}, .{
        .flags = .{ .is_terminator = true },
    });
    try vf.addEdge(gpa, bb0, bb_hot, &.{});
    try vf.addEdge(gpa, bb0, bb_cold, &.{});

    // Hot path has a call clobbering all caller-saved regs while k0 and k1 stay live.
    const cres = try vf.addVReg(gpa, .gp, 8);
    _ = try vf.appendInst(gpa, bb_hot, @backingInt(MockOp.call_fn), &.{
        .{ .vreg = cres, .kind = .def, .constraint = .{ .fixed = r0 } },
        .{ .vreg = k0, .kind = .use, .constraint = .{ .fixed = r0 } },
        .{ .vreg = k1, .kind = .use, .constraint = .{ .fixed = r1 } },
    }, .{
        .flags = .{ .is_call = true },
        .clobbers_gp = mock_x86_target.gp_caller_saved,
        .clobbers_fp = mock_x86_target.fp_caller_saved,
    });
    const h1 = try vf.addVReg(gpa, .gp, 8);
    _ = try vf.appendInst(gpa, bb_hot, @backingInt(MockOp.add2), &.{
        .{ .vreg = h1, .kind = .def, .constraint = .{ .tied = 1 } },
        .{ .vreg = cres, .kind = .use },
        .{ .vreg = k0, .kind = .use },
    }, .{});
    const h2 = try vf.addVReg(gpa, .gp, 8);
    _ = try vf.appendInst(gpa, bb_hot, @backingInt(MockOp.add2), &.{
        .{ .vreg = h2, .kind = .def, .constraint = .{ .tied = 1 } },
        .{ .vreg = h1, .kind = .use },
        .{ .vreg = k1, .kind = .use },
    }, .{});
    _ = try vf.appendInst(gpa, bb_hot, @backingInt(MockOp.ret_gp), &.{
        .{ .vreg = h2, .kind = .use, .constraint = .{ .fixed = r0 } },
    }, .{ .flags = .{ .is_terminator = true, .is_ret = true } });

    // Cold block (placed after bb_hot in RPO) uses `tmp`!
    _ = try vf.appendInst(gpa, bb_cold, @backingInt(MockOp.ret_gp), &.{
        .{ .vreg = tmp, .kind = .use, .constraint = .{ .fixed = r0 } },
    }, .{ .flags = .{ .is_terminator = true, .is_ret = true } });

    var alloc = try regalloc.allocate(gpa, &vf);
    defer alloc.deinit(gpa);

    // Zero spills anywhere in the function (`tmp` is dead across bb_hot's call!).
    try testing.expectEqual(@as(usize, 0), countBlockSpillEdits(&vf, &alloc, bb0));
    try testing.expectEqual(@as(usize, 0), alloc.spill_slots.len);

    // Hot path: (3*10 + 4) + 3 + 4 = 41; Cold path: 60 + 50 = 110.
    try testing.expectEqual(@as(u64, 41), try verifyAndRunAllocated(gpa, &vf, &alloc, &.{ 3, 4 }, &.{}));
    try testing.expectEqual(@as(u64, 110), try verifyAndRunAllocated(gpa, &vf, &alloc, &.{ 60, 50 }, &.{}));
}

test "zest-2m3.4: call-free inner loop splits off outer call so inner loop has zero spills" {
    const gpa = testing.allocator;
    const r0 = mach.PhysReg.fromIndex(0);
    const r1 = mach.PhysReg.fromIndex(1);

    // 6-GPR mock_arm64_target (3 caller-saved r0..r2, 3 callee-saved r3..r5).
    // 4 values `a, b, c, d` are live across an outer `call_fn` after a hot call-free loop `L`.
    // Only 3 callee-saved regs exist, so >= 1 of {a, b, c, d} MUST spill across the call.
    // With loop/call-boundary splitting, inside the call-free loop `L` all 4 values + loop
    // accumulator + compare temp (6 values in 6 GPRs!) live in registers with ZERO spills!
    var vf = mach.VFunc.init("split_call_free_loop", mock_arm64_target);
    defer vf.deinit(gpa);

    const bb_entry = try vf.addBlock(gpa);
    const bb_loop = try vf.addBlock(gpa);
    const bb_exit = try vf.addBlock(gpa);
    vf.block(bb_loop).loop_depth = 1;

    const a = try vf.addVReg(gpa, .gp, 8);
    const b = try vf.addVReg(gpa, .gp, 8);
    _ = try vf.appendInst(gpa, bb_entry, @backingInt(MockOp.entry_args), &.{
        .{ .vreg = a, .kind = .def, .constraint = .{ .fixed = r0 } },
        .{ .vreg = b, .kind = .def, .constraint = .{ .fixed = r1 } },
    }, .{});
    const c = try vf.addVReg(gpa, .gp, 8);
    _ = try vf.appendInst(gpa, bb_entry, @backingInt(MockOp.mov_imm), &.{.{ .vreg = c, .kind = .def }}, .{ .payload = 7 });
    const d = try vf.addVReg(gpa, .gp, 8);
    _ = try vf.appendInst(gpa, bb_entry, @backingInt(MockOp.mov_imm), &.{.{ .vreg = d, .kind = .def }}, .{ .payload = 50 });
    const init_acc = try vf.addVReg(gpa, .gp, 8);
    _ = try vf.appendInst(gpa, bb_entry, @backingInt(MockOp.mov_imm), &.{.{ .vreg = init_acc, .kind = .def }}, .{ .payload = 0 });
    _ = try vf.appendInst(gpa, bb_entry, @backingInt(MockOp.jmp), &.{}, .{ .flags = .{ .is_terminator = true } });
    try vf.addEdge(gpa, bb_entry, bb_loop, &.{init_acc});

    // Hot call-free loop uses a, b, c, d, acc, cond (6 values in 6 GPRs -> 0 spills if split!).
    const acc = try vf.addBlockParam(gpa, bb_loop, .gp, 8);
    const t1 = try vf.addVReg(gpa, .gp, 8);
    _ = try vf.appendInst(gpa, bb_loop, @backingInt(MockOp.add3), &.{
        .{ .vreg = t1, .kind = .def },
        .{ .vreg = acc, .kind = .use },
        .{ .vreg = a, .kind = .use },
    }, .{});
    const t2 = try vf.addVReg(gpa, .gp, 8);
    _ = try vf.appendInst(gpa, bb_loop, @backingInt(MockOp.add3), &.{
        .{ .vreg = t2, .kind = .def },
        .{ .vreg = t1, .kind = .use },
        .{ .vreg = b, .kind = .use },
    }, .{});
    const next_acc = try vf.addVReg(gpa, .gp, 8);
    _ = try vf.appendInst(gpa, bb_loop, @backingInt(MockOp.add3), &.{
        .{ .vreg = next_acc, .kind = .def },
        .{ .vreg = t2, .kind = .use },
        .{ .vreg = c, .kind = .use },
    }, .{});
    const cond = try vf.addVReg(gpa, .gp, 8);
    _ = try vf.appendInst(gpa, bb_loop, @backingInt(MockOp.cmp_lt), &.{
        .{ .vreg = cond, .kind = .def },
        .{ .vreg = next_acc, .kind = .use },
        .{ .vreg = d, .kind = .use },
    }, .{});
    _ = try vf.appendInst(gpa, bb_loop, @backingInt(MockOp.br_if), &.{.{ .vreg = cond, .kind = .use }}, .{
        .flags = .{ .is_terminator = true },
    });
    try vf.addEdge(gpa, bb_loop, bb_loop, &.{next_acc});
    try vf.addEdge(gpa, bb_loop, bb_exit, &.{next_acc});

    // Exit block has a call with a, b, c, d ALL live across it (> 3 callee-saved regs!).
    const out_acc = try vf.addBlockParam(gpa, bb_exit, .gp, 8);
    const cres = try vf.addVReg(gpa, .gp, 8);
    _ = try vf.appendInst(gpa, bb_exit, @backingInt(MockOp.call_fn), &.{
        .{ .vreg = cres, .kind = .def, .constraint = .{ .fixed = r0 } },
        .{ .vreg = out_acc, .kind = .use, .constraint = .{ .fixed = r0 } },
        .{ .vreg = a, .kind = .use, .constraint = .{ .fixed = r1 } },
    }, .{
        .flags = .{ .is_call = true },
        .clobbers_gp = mock_arm64_target.gp_caller_saved,
        .clobbers_fp = mock_arm64_target.fp_caller_saved,
    });
    const s1 = try vf.addVReg(gpa, .gp, 8);
    _ = try vf.appendInst(gpa, bb_exit, @backingInt(MockOp.add3), &.{ .{ .vreg = s1, .kind = .def }, .{ .vreg = cres, .kind = .use }, .{ .vreg = a, .kind = .use } }, .{});
    const s2 = try vf.addVReg(gpa, .gp, 8);
    _ = try vf.appendInst(gpa, bb_exit, @backingInt(MockOp.add3), &.{ .{ .vreg = s2, .kind = .def }, .{ .vreg = s1, .kind = .use }, .{ .vreg = b, .kind = .use } }, .{});
    const s3 = try vf.addVReg(gpa, .gp, 8);
    _ = try vf.appendInst(gpa, bb_exit, @backingInt(MockOp.add3), &.{ .{ .vreg = s3, .kind = .def }, .{ .vreg = s2, .kind = .use }, .{ .vreg = c, .kind = .use } }, .{});
    const s4 = try vf.addVReg(gpa, .gp, 8);
    _ = try vf.appendInst(gpa, bb_exit, @backingInt(MockOp.add3), &.{ .{ .vreg = s4, .kind = .def }, .{ .vreg = s3, .kind = .use }, .{ .vreg = d, .kind = .use } }, .{});
    _ = try vf.appendInst(gpa, bb_exit, @backingInt(MockOp.ret_gp), &.{
        .{ .vreg = s4, .kind = .use, .constraint = .{ .fixed = r0 } },
    }, .{ .flags = .{ .is_terminator = true, .is_ret = true } });

    var alloc = try regalloc.allocate(gpa, &vf);
    defer alloc.deinit(gpa);

    // Inside the call-free loop, ALL of {a, b, c, d, acc, cond} must stay in registers (0 spills!).
    try testing.expectEqual(@as(usize, 0), countBlockSpillEdits(&vf, &alloc, bb_loop));

    // Exact semantics: a=3, b=2, c=7, d=50 -> step=12 -> 5 iters: acc=60 >= 50 -> call_fn(60, 3) = 603 -> 603+3+2+7+50 = 665.
    try testing.expectEqual(@as(u64, 665), try verifyAndRunAllocated(gpa, &vf, &alloc, &.{ 3, 2 }, &.{}));
}

test "zest-2m3.4: live-through outer values split around high-pressure inner loop" {
    const gpa = testing.allocator;
    const r0 = mach.PhysReg.fromIndex(0);
    const r1 = mach.PhysReg.fromIndex(1);

    // 4-GPR mock_arm64_target (3-address).
    // Outer loop `bb_outer` uses `o0, o1, o2` on every outer iteration; inner loop `bb_inner`
    // uses `i, s1, s2, n` (all 4 GPRs!) and does NOT use `o0, o1, o2`.
    // With loop-aware live-range splitting, `o0, o1, o2` live in registers in `bb_outer` and
    // spill ONLY across `bb_inner`, so BOTH `bb_inner` AND `bb_outer` have 0 in-block spills!
    var vf = mach.VFunc.init("split_live_through_loop", mock_arm64_target);
    defer vf.deinit(gpa);

    const bb_entry = try vf.addBlock(gpa);
    const bb_outer = try vf.addBlock(gpa);
    const bb_inner = try vf.addBlock(gpa);
    const bb_outer_latch = try vf.addBlock(gpa);
    const bb_exit = try vf.addBlock(gpa);
    vf.block(bb_outer).loop_depth = 1;
    vf.block(bb_inner).loop_depth = 2;
    vf.block(bb_outer_latch).loop_depth = 1;

    const n = try vf.addVReg(gpa, .gp, 8);
    const seed = try vf.addVReg(gpa, .gp, 8);
    _ = try vf.appendInst(gpa, bb_entry, @backingInt(MockOp.entry_args), &.{
        .{ .vreg = n, .kind = .def, .constraint = .{ .fixed = r0 } },
        .{ .vreg = seed, .kind = .def, .constraint = .{ .fixed = r1 } },
    }, .{});
    const z0 = try vf.addVReg(gpa, .gp, 8);
    _ = try vf.appendInst(gpa, bb_entry, @backingInt(MockOp.mov_imm), &.{.{ .vreg = z0, .kind = .def }}, .{ .payload = 0 });
    _ = try vf.appendInst(gpa, bb_entry, @backingInt(MockOp.jmp), &.{}, .{ .flags = .{ .is_terminator = true } });
    try vf.addEdge(gpa, bb_entry, bb_outer, &.{ z0, seed, seed });

    // Outer loop computes o0, o1 from outer params (not used in inner loop, used in outer latch).
    const oi = try vf.addBlockParam(gpa, bb_outer, .gp, 8);
    const o0 = try vf.addBlockParam(gpa, bb_outer, .gp, 8);
    const o1 = try vf.addBlockParam(gpa, bb_outer, .gp, 8);
    const c1 = try vf.addVReg(gpa, .gp, 8);
    _ = try vf.appendInst(gpa, bb_outer, @backingInt(MockOp.mov_imm), &.{.{ .vreg = c1, .kind = .def }}, .{ .payload = 1, .flags = .{ .is_remat = true } });
    const o0_u = try vf.addVReg(gpa, .gp, 8);
    _ = try vf.appendInst(gpa, bb_outer, @backingInt(MockOp.add3), &.{ .{ .vreg = o0_u, .kind = .def }, .{ .vreg = o0, .kind = .use }, .{ .vreg = c1, .kind = .use } }, .{});
    const o1_u = try vf.addVReg(gpa, .gp, 8);
    _ = try vf.appendInst(gpa, bb_outer, @backingInt(MockOp.add3), &.{ .{ .vreg = o1_u, .kind = .def }, .{ .vreg = o1, .kind = .use }, .{ .vreg = o0_u, .kind = .use } }, .{});
    const iz0 = try vf.addVReg(gpa, .gp, 8);
    _ = try vf.appendInst(gpa, bb_outer, @backingInt(MockOp.mov_imm), &.{.{ .vreg = iz0, .kind = .def }}, .{ .payload = 0, .flags = .{ .is_remat = true } });
    _ = try vf.appendInst(gpa, bb_outer, @backingInt(MockOp.jmp), &.{}, .{ .flags = .{ .is_terminator = true } });
    try vf.addEdge(gpa, bb_outer, bb_inner, &.{ iz0, iz0, iz0 });

    // Inner loop uses 4 simultaneous values: `i, s1, s2, n` (all 4 GPRs!).
    const i_p = try vf.addBlockParam(gpa, bb_inner, .gp, 8);
    const s1_p = try vf.addBlockParam(gpa, bb_inner, .gp, 8);
    const s2_p = try vf.addBlockParam(gpa, bb_inner, .gp, 8);
    const s1_n = try vf.addVReg(gpa, .gp, 8);
    _ = try vf.appendInst(gpa, bb_inner, @backingInt(MockOp.add3), &.{ .{ .vreg = s1_n, .kind = .def }, .{ .vreg = s1_p, .kind = .use }, .{ .vreg = i_p, .kind = .use } }, .{});
    const s2_n = try vf.addVReg(gpa, .gp, 8);
    _ = try vf.appendInst(gpa, bb_inner, @backingInt(MockOp.add3), &.{ .{ .vreg = s2_n, .kind = .def }, .{ .vreg = s2_p, .kind = .use }, .{ .vreg = s1_n, .kind = .use } }, .{});
    const one = try vf.addVReg(gpa, .gp, 8);
    _ = try vf.appendInst(gpa, bb_inner, @backingInt(MockOp.mov_imm), &.{.{ .vreg = one, .kind = .def }}, .{ .payload = 1, .flags = .{ .is_remat = true } });
    const i_n = try vf.addVReg(gpa, .gp, 8);
    _ = try vf.appendInst(gpa, bb_inner, @backingInt(MockOp.add3), &.{ .{ .vreg = i_n, .kind = .def }, .{ .vreg = i_p, .kind = .use }, .{ .vreg = one, .kind = .use } }, .{});
    const cond = try vf.addVReg(gpa, .gp, 8);
    _ = try vf.appendInst(gpa, bb_inner, @backingInt(MockOp.cmp_lt), &.{ .{ .vreg = cond, .kind = .def }, .{ .vreg = i_n, .kind = .use }, .{ .vreg = n, .kind = .use } }, .{});
    _ = try vf.appendInst(gpa, bb_inner, @backingInt(MockOp.br_if), &.{.{ .vreg = cond, .kind = .use }}, .{ .flags = .{ .is_terminator = true } });
    try vf.addEdge(gpa, bb_inner, bb_inner, &.{ i_n, s1_n, s2_n });
    try vf.addEdge(gpa, bb_inner, bb_outer_latch, &.{ s1_n, s2_n });

    // Outer latch combines inner result with outer-loop values o0_u, o1_u.
    const out1 = try vf.addBlockParam(gpa, bb_outer_latch, .gp, 8);
    const out2 = try vf.addBlockParam(gpa, bb_outer_latch, .gp, 8);
    const o0_next = try vf.addVReg(gpa, .gp, 8);
    _ = try vf.appendInst(gpa, bb_outer_latch, @backingInt(MockOp.add3), &.{ .{ .vreg = o0_next, .kind = .def }, .{ .vreg = o0_u, .kind = .use }, .{ .vreg = out1, .kind = .use } }, .{});
    const o1_next = try vf.addVReg(gpa, .gp, 8);
    _ = try vf.appendInst(gpa, bb_outer_latch, @backingInt(MockOp.add3), &.{ .{ .vreg = o1_next, .kind = .def }, .{ .vreg = o1_u, .kind = .use }, .{ .vreg = out2, .kind = .use } }, .{});
    const oi_one = try vf.addVReg(gpa, .gp, 8);
    _ = try vf.appendInst(gpa, bb_outer_latch, @backingInt(MockOp.mov_imm), &.{.{ .vreg = oi_one, .kind = .def }}, .{ .payload = 1, .flags = .{ .is_remat = true } });
    const oi_next = try vf.addVReg(gpa, .gp, 8);
    _ = try vf.appendInst(gpa, bb_outer_latch, @backingInt(MockOp.add3), &.{ .{ .vreg = oi_next, .kind = .def }, .{ .vreg = oi, .kind = .use }, .{ .vreg = oi_one, .kind = .use } }, .{});
    const o_cond = try vf.addVReg(gpa, .gp, 8);
    _ = try vf.appendInst(gpa, bb_outer_latch, @backingInt(MockOp.cmp_lt), &.{ .{ .vreg = o_cond, .kind = .def }, .{ .vreg = oi_next, .kind = .use }, .{ .vreg = n, .kind = .use } }, .{});
    _ = try vf.appendInst(gpa, bb_outer_latch, @backingInt(MockOp.br_if), &.{.{ .vreg = o_cond, .kind = .use }}, .{ .flags = .{ .is_terminator = true } });
    try vf.addEdge(gpa, bb_outer_latch, bb_outer, &.{ oi_next, o0_next, o1_next });
    try vf.addEdge(gpa, bb_outer_latch, bb_exit, &.{ o0_next, o1_next });

    const fin0 = try vf.addBlockParam(gpa, bb_exit, .gp, 8);
    const fin1 = try vf.addBlockParam(gpa, bb_exit, .gp, 8);
    const ret_v = try vf.addVReg(gpa, .gp, 8);
    _ = try vf.appendInst(gpa, bb_exit, @backingInt(MockOp.add3), &.{ .{ .vreg = ret_v, .kind = .def }, .{ .vreg = fin0, .kind = .use }, .{ .vreg = fin1, .kind = .use } }, .{});
    _ = try vf.appendInst(gpa, bb_exit, @backingInt(MockOp.ret_gp), &.{.{ .vreg = ret_v, .kind = .use, .constraint = .{ .fixed = r0 } }}, .{ .flags = .{ .is_terminator = true, .is_ret = true } });

    var alloc = try regalloc.allocate(gpa, &vf);
    defer alloc.deinit(gpa);

    // Hot inner loop AND outer loop header must have ZERO in-block spill loads/stores!
    try testing.expectEqual(@as(usize, 0), countBlockSpillEdits(&vf, &alloc, bb_inner));
    try testing.expectEqual(@as(usize, 0), countBlockSpillEdits(&vf, &alloc, bb_outer));

    // Reference computation for n=3, seed=2:
    var ro0: u64 = 2;
    var ro1: u64 = 2;
    for (0..3) |_| {
        ro0 +%= 1;
        ro1 +%= ro0;
        var s1: u64 = 0;
        var s2: u64 = 0;
        for (0..3) |ii| {
            s1 +%= ii;
            s2 +%= s1;
        }
        ro0 +%= s1;
        ro1 +%= s2;
    }
    try testing.expectEqual(ro0 +% ro1, try verifyAndRunAllocated(gpa, &vf, &alloc, &.{ 3, 2 }, &.{}));
}

test "zest-2m3.4: disjoint spilled live ranges reuse spill slots" {
    const gpa = testing.allocator;
    const r0 = mach.PhysReg.fromIndex(0);
    const r1 = mach.PhysReg.fromIndex(1);

    // Two sequential regions on 4-GPR target, each with 6 simultaneously live values ->
    // 2 spills per region (4 spilled vregs total), but regions are disjoint so <= 2 spill slots!
    var vf = mach.VFunc.init("spill_slot_reuse", mock_arm64_target);
    defer vf.deinit(gpa);

    const bb0 = try vf.addBlock(gpa);
    const a = try vf.addVReg(gpa, .gp, 8);
    const b = try vf.addVReg(gpa, .gp, 8);
    _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.entry_args), &.{
        .{ .vreg = a, .kind = .def, .constraint = .{ .fixed = r0 } },
        .{ .vreg = b, .kind = .def, .constraint = .{ .fixed = r1 } },
    }, .{});

    var acc = a;
    for (0..4) |phase| {
        var vs: [8]mach.VReg = undefined;
        for (0..8) |k| {
            vs[k] = try vf.addVReg(gpa, .gp, 8);
            const k_imm = try vf.addVReg(gpa, .gp, 8);
            _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.mov_imm), &.{.{ .vreg = k_imm, .kind = .def }}, .{ .payload = @intCast(phase * 10 + k + 1) });
            _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.add3), &.{ .{ .vreg = vs[k], .kind = .def }, .{ .vreg = acc, .kind = .use }, .{ .vreg = k_imm, .kind = .use } }, .{});
        }
        // Keep all 8 live simultaneously before folding them into `acc`.
        for (0..8) |k| {
            const next = try vf.addVReg(gpa, .gp, 8);
            _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.add3), &.{ .{ .vreg = next, .kind = .def }, .{ .vreg = acc, .kind = .use }, .{ .vreg = vs[k], .kind = .use } }, .{});
            acc = next;
        }
    }
    const final = try vf.addVReg(gpa, .gp, 8);
    _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.add3), &.{ .{ .vreg = final, .kind = .def }, .{ .vreg = acc, .kind = .use }, .{ .vreg = b, .kind = .use } }, .{});
    _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.ret_gp), &.{.{ .vreg = final, .kind = .use, .constraint = .{ .fixed = r0 } }}, .{ .flags = .{ .is_terminator = true, .is_ret = true } });

    var alloc = try regalloc.allocate(gpa, &vf);
    defer alloc.deinit(gpa);

    // Without spill-slot reuse, 4 phases x >=4 spills = >=16 slots; with reuse, <= 6 slots!
    try testing.expect(alloc.spill_slots.len <= 6);

    // Compute expected value directly.
    var exp: u64 = 5;
    for (0..4) |phase| {
        const base = exp;
        for (0..8) |k| exp +%= base +% (phase * 10 + k + 1);
    }
    exp +%= 7;
    try testing.expectEqual(exp, try verifyAndRunAllocated(gpa, &vf, &alloc, &.{ 5, 7 }, &.{}));
}

test "zest-2m3.4: intra-block redundant spill-reload elimination kills back-to-back reloads" {
    const gpa = testing.allocator;
    const r0 = mach.PhysReg.fromIndex(0);
    const r1 = mach.PhysReg.fromIndex(1);

    // 4-GPR mock_x86_target (2 caller-saved r0,r1 + 2 callee-saved r2,r3).
    // `k1, k2, sp` are all live across a `call_fn` inside `bb0`, so >= 1 (`sp`) MUST spill.
    // Right after the call, `r0, r1` are free — `u1` reloads `sp` ONCE, and `u2` (immediately
    // after `u1` using `sp` again!) must NOT emit a second `load_spill`!
    var vf = mach.VFunc.init("redundant_reload_elim", mock_x86_target);
    defer vf.deinit(gpa);

    const bb0 = try vf.addBlock(gpa);
    const k1 = try vf.addVReg(gpa, .gp, 8);
    const k2 = try vf.addVReg(gpa, .gp, 8);
    _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.entry_args), &.{
        .{ .vreg = k1, .kind = .def, .constraint = .{ .fixed = r0 } },
        .{ .vreg = k2, .kind = .def, .constraint = .{ .fixed = r1 } },
    }, .{});
    const sp = try vf.addVReg(gpa, .gp, 8);
    _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.mov_imm), &.{.{ .vreg = sp, .kind = .def }}, .{ .payload = 7 });

    // Call clobbers r0, r1; k1 and k2 (higher use weight) take callee-saved r2, r3, so `sp` spills.
    const cres = try vf.addVReg(gpa, .gp, 8);
    _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.call_fn), &.{
        .{ .vreg = cres, .kind = .def, .constraint = .{ .fixed = r0 } },
        .{ .vreg = k1, .kind = .use, .constraint = .{ .fixed = r0 } },
        .{ .vreg = k2, .kind = .use, .constraint = .{ .fixed = r1 } },
    }, .{
        .flags = .{ .is_call = true },
        .clobbers_gp = mock_x86_target.gp_caller_saved,
        .clobbers_fp = mock_x86_target.fp_caller_saved,
    });

    // Two back-to-back uses of `sp` while `r1` is free!
    const v_u1 = try vf.addVReg(gpa, .gp, 8);
    _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.add2), &.{
        .{ .vreg = v_u1, .kind = .def, .constraint = .{ .tied = 1 } },
        .{ .vreg = cres, .kind = .use },
        .{ .vreg = sp, .kind = .use },
    }, .{});
    const v_u2 = try vf.addVReg(gpa, .gp, 8);
    const u2_iid = try vf.appendInst(gpa, bb0, @backingInt(MockOp.add2), &.{
        .{ .vreg = v_u2, .kind = .def, .constraint = .{ .tied = 1 } },
        .{ .vreg = v_u1, .kind = .use },
        .{ .vreg = sp, .kind = .use },
    }, .{});

    // Multiple uses of k1 and k2 so they strictly beat `sp` for callee-saved regs.
    const t1 = try vf.addVReg(gpa, .gp, 8);
    const t2 = try vf.addVReg(gpa, .gp, 8);
    const t3 = try vf.addVReg(gpa, .gp, 8);
    const t4 = try vf.addVReg(gpa, .gp, 8);
    _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.add2), &.{ .{ .vreg = t1, .kind = .def, .constraint = .{ .tied = 1 } }, .{ .vreg = v_u2, .kind = .use }, .{ .vreg = k1, .kind = .use } }, .{});
    _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.add2), &.{ .{ .vreg = t2, .kind = .def, .constraint = .{ .tied = 1 } }, .{ .vreg = t1, .kind = .use }, .{ .vreg = k1, .kind = .use } }, .{});
    _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.add2), &.{ .{ .vreg = t3, .kind = .def, .constraint = .{ .tied = 1 } }, .{ .vreg = t2, .kind = .use }, .{ .vreg = k2, .kind = .use } }, .{});
    _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.add2), &.{ .{ .vreg = t4, .kind = .def, .constraint = .{ .tied = 1 } }, .{ .vreg = t3, .kind = .use }, .{ .vreg = k2, .kind = .use } }, .{});
    _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.ret_gp), &.{.{ .vreg = t4, .kind = .use, .constraint = .{ .fixed = r0 } }}, .{ .flags = .{ .is_terminator = true, .is_ret = true } });

    var alloc = try regalloc.allocate(gpa, &vf);
    defer alloc.deinit(gpa);

    // Confirm `sp` was indeed spilled, and the second back-to-back use `u2_iid` eliminated its `load_spill`!
    try testing.expect(alloc.vreg_homes[sp.index()] == .spill);
    var u2_loads: usize = 0;
    for (alloc.beforeInstEdits(u2_iid)) |ed| {
        if (ed == .load_spill) u2_loads += 1;
    }
    try testing.expectEqual(@as(usize, 0), u2_loads);

    // Expected: k1=3, k2=4 => call_fn(3,4)=34; +7+7=48; +3+3+4+4 = 62.
    try testing.expectEqual(@as(u64, 62), try verifyAndRunAllocated(gpa, &vf, &alloc, &.{ 3, 4 }, &.{}));
}

test "zest-2m3.4: multi-use terminator under full live-through pressure never returns InsufficientRegisters" {
    const gpa = testing.allocator;
    const r0 = mach.PhysReg.fromIndex(0);
    const r1 = mach.PhysReg.fromIndex(1);

    // 4-GPR mock_x86_target: 4 hot inner-loop values `h0..h3` are live-through `bb0` into `bb_loop`,
    // occupying ALL 4 GPRs. Meanwhile `bb0` ends in a 2-use terminator (`br_if` with 2 distinct
    // uses simulated via `ret_gp`? Wait: use a 2-use terminator inst: `br_if` with 2 uses!).
    // Even if both terminator uses are lower-weight than `h0..h3`, regalloc MUST leave enough
    // headroom at the terminator so legalization never fails with `InsufficientRegisters`!
    var vf = mach.VFunc.init("multi_use_term_pressure", mock_x86_target);
    defer vf.deinit(gpa);

    const bb0 = try vf.addBlock(gpa);
    const bb_loop = try vf.addBlock(gpa);
    const bb_exit = try vf.addBlock(gpa);
    vf.block(bb_loop).loop_depth = 2;

    const a = try vf.addVReg(gpa, .gp, 8);
    const b = try vf.addVReg(gpa, .gp, 8);
    _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.entry_args), &.{
        .{ .vreg = a, .kind = .def, .constraint = .{ .fixed = r0 } },
        .{ .vreg = b, .kind = .def, .constraint = .{ .fixed = r1 } },
    }, .{});
    const h0 = try vf.addVReg(gpa, .gp, 8);
    const h1 = try vf.addVReg(gpa, .gp, 8);
    const h2 = try vf.addVReg(gpa, .gp, 8);
    const h3 = try vf.addVReg(gpa, .gp, 8);
    _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.mov_imm), &.{.{ .vreg = h0, .kind = .def }}, .{ .payload = 1 });
    _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.mov_imm), &.{.{ .vreg = h1, .kind = .def }}, .{ .payload = 2 });
    _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.mov_imm), &.{.{ .vreg = h2, .kind = .def }}, .{ .payload = 3 });
    _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.mov_imm), &.{.{ .vreg = h3, .kind = .def }}, .{ .payload = 4 });
    // 2-use terminator (like x86_64 `cmp_br(a, b)`): both `a` and `b` are low-weight uses!
    _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.br_if), &.{
        .{ .vreg = a, .kind = .use },
        .{ .vreg = b, .kind = .use },
    }, .{ .flags = .{ .is_terminator = true } });
    try vf.addEdge(gpa, bb0, bb_loop, &.{});
    try vf.addEdge(gpa, bb0, bb_exit, &.{});

    // Hot depth-2 loop uses all 4 of h0..h3 heavily (beats a and b by > 1000x!).
    const s0 = try vf.addVReg(gpa, .gp, 8);
    const s1 = try vf.addVReg(gpa, .gp, 8);
    const s2 = try vf.addVReg(gpa, .gp, 8);
    _ = try vf.appendInst(gpa, bb_loop, @backingInt(MockOp.add2), &.{ .{ .vreg = s0, .kind = .def, .constraint = .{ .tied = 1 } }, .{ .vreg = h0, .kind = .use }, .{ .vreg = h1, .kind = .use } }, .{});
    _ = try vf.appendInst(gpa, bb_loop, @backingInt(MockOp.add2), &.{ .{ .vreg = s1, .kind = .def, .constraint = .{ .tied = 1 } }, .{ .vreg = s0, .kind = .use }, .{ .vreg = h2, .kind = .use } }, .{});
    _ = try vf.appendInst(gpa, bb_loop, @backingInt(MockOp.add2), &.{ .{ .vreg = s2, .kind = .def, .constraint = .{ .tied = 1 } }, .{ .vreg = s1, .kind = .use }, .{ .vreg = h3, .kind = .use } }, .{});
    _ = try vf.appendInst(gpa, bb_loop, @backingInt(MockOp.ret_gp), &.{.{ .vreg = s2, .kind = .use, .constraint = .{ .fixed = r0 } }}, .{ .flags = .{ .is_terminator = true, .is_ret = true } });

    _ = try vf.appendInst(gpa, bb_exit, @backingInt(MockOp.ret_gp), &.{.{ .vreg = h0, .kind = .use, .constraint = .{ .fixed = r0 } }}, .{ .flags = .{ .is_terminator = true, .is_ret = true } });

    var alloc = try regalloc.allocate(gpa, &vf);
    defer alloc.deinit(gpa);
    try testing.expectEqual(@as(u64, 10), try verifyAndRunAllocated(gpa, &vf, &alloc, &.{ 1, 99 }, &.{}));
    try testing.expectEqual(@as(u64, 1), try verifyAndRunAllocated(gpa, &vf, &alloc, &.{ 0, 99 }, &.{}));
}

test "zest-2m3.4 Neon regressions: F1 (1-succ terminator with use), F2 (scratch not cached), F3 (OOM safety), and empty-range OOB" {
    const gpa = testing.allocator;
    const r0 = mach.PhysReg.fromIndex(0);
    const r1 = mach.PhysReg.fromIndex(1);

    // 1. Neon F1: 1-succ block whose terminator has a `.use` operand (`br_if` with 1 succ,
    //    like x86_64 0-case `br_table` / indirect branch). `edgePlacement` MUST return
    //    `.at_target_entry` so split-reconciliation edits on `bb0 -> tramp` run AFTER the
    //    terminator rather than clobbering its `.use` register.
    {
        var vf = mach.VFunc.init("neon_f1_1succ_term_use", mock_x86_target);
        defer vf.deinit(gpa);

        const bb0 = try vf.addBlock(gpa);
        const bb1 = try vf.addBlock(gpa);
        const a = try vf.addVReg(gpa, .gp, 8);
        const b = try vf.addVReg(gpa, .gp, 8);
        _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.entry_args), &.{
            .{ .vreg = a, .kind = .def, .constraint = .{ .fixed = r0 } },
            .{ .vreg = b, .kind = .def, .constraint = .{ .fixed = r1 } },
        }, .{});
        // 1-succ terminator with `.use` operand `a`!
        _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.br_if), &.{.{ .vreg = a, .kind = .use }}, .{
            .flags = .{ .is_terminator = true },
        });
        try vf.addEdge(gpa, bb0, bb1, &.{});
        _ = try vf.appendInst(gpa, bb1, @backingInt(MockOp.ret_gp), &.{
            .{ .vreg = b, .kind = .use, .constraint = .{ .fixed = r0 } },
        }, .{ .flags = .{ .is_terminator = true, .is_ret = true } });

        var alloc = try regalloc.allocate(gpa, &vf);
        defer alloc.deinit(gpa);
        try testing.expectEqual(regalloc.EdgePlacement.at_target_entry, regalloc.AllocResult.edgePlacement(&vf, bb0));
        try testing.expectEqual(@as(u64, 42), try verifyAndRunAllocated(gpa, &vf, &alloc, &.{ 1, 42 }, &.{}));
    }

    // 2. Stage2 ReleaseSafe OOB regression: when `optimizeBlockSpillReloads` deletes a
    //    redundant `load_spill`, all empty `before_inst` / `after_inst` / `edge_edits`
    //    ranges must have `start <= edits.len` (never panicking on `beforeInstEdits`).
    {
        var vf = mach.VFunc.init("neon_empty_range_oob", mock_x86_target);
        defer vf.deinit(gpa);

        const bb0 = try vf.addBlock(gpa);
        const k1 = try vf.addVReg(gpa, .gp, 8);
        const k2 = try vf.addVReg(gpa, .gp, 8);
        _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.entry_args), &.{
            .{ .vreg = k1, .kind = .def, .constraint = .{ .fixed = r0 } },
            .{ .vreg = k2, .kind = .def, .constraint = .{ .fixed = r1 } },
        }, .{});
        const sp = try vf.addVReg(gpa, .gp, 8);
        _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.mov_imm), &.{.{ .vreg = sp, .kind = .def }}, .{ .payload = 9 });
        const cres = try vf.addVReg(gpa, .gp, 8);
        _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.call_fn), &.{
            .{ .vreg = cres, .kind = .def, .constraint = .{ .fixed = r0 } },
            .{ .vreg = k1, .kind = .use, .constraint = .{ .fixed = r0 } },
            .{ .vreg = k2, .kind = .use, .constraint = .{ .fixed = r1 } },
        }, .{
            .flags = .{ .is_call = true },
            .clobbers_gp = mock_x86_target.gp_caller_saved,
            .clobbers_fp = mock_x86_target.fp_caller_saved,
        });
        const v1 = try vf.addVReg(gpa, .gp, 8);
        _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.add2), &.{ .{ .vreg = v1, .kind = .def, .constraint = .{ .tied = 1 } }, .{ .vreg = cres, .kind = .use }, .{ .vreg = sp, .kind = .use } }, .{});
        const v2 = try vf.addVReg(gpa, .gp, 8);
        _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.add2), &.{ .{ .vreg = v2, .kind = .def, .constraint = .{ .tied = 1 } }, .{ .vreg = v1, .kind = .use }, .{ .vreg = sp, .kind = .use } }, .{});
        const t1 = try vf.addVReg(gpa, .gp, 8);
        const t2 = try vf.addVReg(gpa, .gp, 8);
        const t3 = try vf.addVReg(gpa, .gp, 8);
        const t4 = try vf.addVReg(gpa, .gp, 8);
        _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.add2), &.{ .{ .vreg = t1, .kind = .def, .constraint = .{ .tied = 1 } }, .{ .vreg = v2, .kind = .use }, .{ .vreg = k1, .kind = .use } }, .{});
        _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.add2), &.{ .{ .vreg = t2, .kind = .def, .constraint = .{ .tied = 1 } }, .{ .vreg = t1, .kind = .use }, .{ .vreg = k1, .kind = .use } }, .{});
        _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.add2), &.{ .{ .vreg = t3, .kind = .def, .constraint = .{ .tied = 1 } }, .{ .vreg = t2, .kind = .use }, .{ .vreg = k2, .kind = .use } }, .{});
        _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.add2), &.{ .{ .vreg = t4, .kind = .def, .constraint = .{ .tied = 1 } }, .{ .vreg = t3, .kind = .use }, .{ .vreg = k2, .kind = .use } }, .{});
        // Last instruction has 0 before/after edits at old_edits.len -> must not panic!
        _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.ret_gp), &.{.{ .vreg = t4, .kind = .use, .constraint = .{ .fixed = r0 } }}, .{ .flags = .{ .is_terminator = true, .is_ret = true } });

        var alloc = try regalloc.allocate(gpa, &vf);
        defer alloc.deinit(gpa);
        for (0..vf.insts.items.len) |i| {
            const iid = mach.VInstId.fromIndex(@intCast(i));
            _ = alloc.beforeInstEdits(iid);
            _ = alloc.afterInstEdits(iid);
            try testing.expect(alloc.before_inst[i].start <= alloc.edits.len);
            try testing.expect(alloc.after_inst[i].start <= alloc.edits.len);
        }
    }

    // 3. Neon F3: Exhaustive OOM injection across splitting + spilling allocation must have
    //    zero leaks and zero double-frees!
    const oomRunner = struct {
        fn run(alloc_mem: std.mem.Allocator) !void {
            var vf = mach.VFunc.init("neon_f3_oom", mock_arm64_target);
            defer vf.deinit(alloc_mem);

            const bb_entry = try vf.addBlock(alloc_mem);
            const bb_loop = try vf.addBlock(alloc_mem);
            const bb_exit = try vf.addBlock(alloc_mem);
            vf.block(bb_loop).loop_depth = 1;

            const a = try vf.addVReg(alloc_mem, .gp, 8);
            const b = try vf.addVReg(alloc_mem, .gp, 8);
            _ = try vf.appendInst(alloc_mem, bb_entry, @backingInt(MockOp.entry_args), &.{
                .{ .vreg = a, .kind = .def, .constraint = .{ .fixed = r0 } },
                .{ .vreg = b, .kind = .def, .constraint = .{ .fixed = r1 } },
            }, .{});
            const c = try vf.addVReg(alloc_mem, .gp, 8);
            const d = try vf.addVReg(alloc_mem, .gp, 8);
            const z = try vf.addVReg(alloc_mem, .gp, 8);
            _ = try vf.appendInst(alloc_mem, bb_entry, @backingInt(MockOp.mov_imm), &.{.{ .vreg = c, .kind = .def }}, .{ .payload = 7 });
            _ = try vf.appendInst(alloc_mem, bb_entry, @backingInt(MockOp.mov_imm), &.{.{ .vreg = d, .kind = .def }}, .{ .payload = 50 });
            _ = try vf.appendInst(alloc_mem, bb_entry, @backingInt(MockOp.mov_imm), &.{.{ .vreg = z, .kind = .def }}, .{ .payload = 0 });
            _ = try vf.appendInst(alloc_mem, bb_entry, @backingInt(MockOp.jmp), &.{}, .{ .flags = .{ .is_terminator = true } });
            try vf.addEdge(alloc_mem, bb_entry, bb_loop, &.{z});

            const acc = try vf.addBlockParam(alloc_mem, bb_loop, .gp, 8);
            const t1 = try vf.addVReg(alloc_mem, .gp, 8);
            const t2 = try vf.addVReg(alloc_mem, .gp, 8);
            const next_acc = try vf.addVReg(alloc_mem, .gp, 8);
            const cond = try vf.addVReg(alloc_mem, .gp, 8);
            _ = try vf.appendInst(alloc_mem, bb_loop, @backingInt(MockOp.add3), &.{ .{ .vreg = t1, .kind = .def }, .{ .vreg = acc, .kind = .use }, .{ .vreg = a, .kind = .use } }, .{});
            _ = try vf.appendInst(alloc_mem, bb_loop, @backingInt(MockOp.add3), &.{ .{ .vreg = t2, .kind = .def }, .{ .vreg = t1, .kind = .use }, .{ .vreg = b, .kind = .use } }, .{});
            _ = try vf.appendInst(alloc_mem, bb_loop, @backingInt(MockOp.add3), &.{ .{ .vreg = next_acc, .kind = .def }, .{ .vreg = t2, .kind = .use }, .{ .vreg = c, .kind = .use } }, .{});
            _ = try vf.appendInst(alloc_mem, bb_loop, @backingInt(MockOp.cmp_lt), &.{ .{ .vreg = cond, .kind = .def }, .{ .vreg = next_acc, .kind = .use }, .{ .vreg = d, .kind = .use } }, .{});
            _ = try vf.appendInst(alloc_mem, bb_loop, @backingInt(MockOp.br_if), &.{.{ .vreg = cond, .kind = .use }}, .{ .flags = .{ .is_terminator = true } });
            try vf.addEdge(alloc_mem, bb_loop, bb_loop, &.{next_acc});
            try vf.addEdge(alloc_mem, bb_loop, bb_exit, &.{next_acc});

            const out_acc = try vf.addBlockParam(alloc_mem, bb_exit, .gp, 8);
            const cres = try vf.addVReg(alloc_mem, .gp, 8);
            _ = try vf.appendInst(alloc_mem, bb_exit, @backingInt(MockOp.call_fn), &.{
                .{ .vreg = cres, .kind = .def, .constraint = .{ .fixed = r0 } },
                .{ .vreg = out_acc, .kind = .use, .constraint = .{ .fixed = r0 } },
                .{ .vreg = a, .kind = .use, .constraint = .{ .fixed = r1 } },
            }, .{
                .flags = .{ .is_call = true },
                .clobbers_gp = mock_arm64_target.gp_caller_saved,
                .clobbers_fp = mock_arm64_target.fp_caller_saved,
            });
            const s1 = try vf.addVReg(alloc_mem, .gp, 8);
            const s2 = try vf.addVReg(alloc_mem, .gp, 8);
            const s3 = try vf.addVReg(alloc_mem, .gp, 8);
            const s4 = try vf.addVReg(alloc_mem, .gp, 8);
            _ = try vf.appendInst(alloc_mem, bb_exit, @backingInt(MockOp.add3), &.{ .{ .vreg = s1, .kind = .def }, .{ .vreg = cres, .kind = .use }, .{ .vreg = a, .kind = .use } }, .{});
            _ = try vf.appendInst(alloc_mem, bb_exit, @backingInt(MockOp.add3), &.{ .{ .vreg = s2, .kind = .def }, .{ .vreg = s1, .kind = .use }, .{ .vreg = b, .kind = .use } }, .{});
            _ = try vf.appendInst(alloc_mem, bb_exit, @backingInt(MockOp.add3), &.{ .{ .vreg = s3, .kind = .def }, .{ .vreg = s2, .kind = .use }, .{ .vreg = c, .kind = .use } }, .{});
            _ = try vf.appendInst(alloc_mem, bb_exit, @backingInt(MockOp.add3), &.{ .{ .vreg = s4, .kind = .def }, .{ .vreg = s3, .kind = .use }, .{ .vreg = d, .kind = .use } }, .{});
            _ = try vf.appendInst(alloc_mem, bb_exit, @backingInt(MockOp.ret_gp), &.{.{ .vreg = s4, .kind = .use, .constraint = .{ .fixed = r0 } }}, .{ .flags = .{ .is_terminator = true, .is_ret = true } });

            var alloc = try regalloc.allocate(alloc_mem, &vf);
            alloc.deinit(alloc_mem);
        }
    };
    try testing.checkAllAllocationFailures(gpa, oomRunner.run, .{});
}

test "zest-2m3.5: range narrows non-negative int_to_float_u to int_to_float_s (positive and negative)" {
    const gpa = testing.allocator;

    // Positive: `x & 15` has proven range [0, 15] <= maxInt(i64) -> int_to_float_u becomes int_to_float_s!
    {
        var f = Func.init("u2f_narrow_pos", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.ret_types.append(gpa, .f64);

        const bb0 = try f.addBlock(gpa);
        const x = try f.addBlockParam(gpa, bb0, .i64);
        const c15 = try f.addIconst(gpa, bb0, .i64, 15);
        const m = try f.appendInst(gpa, bb0, .bit_and, .i64, .{ .bin = .{ .a = x, .b = c15 } });
        const flt = try f.appendInst(gpa, bb0, .int_to_float_u, .f64, .{ .un = .{ .a = m } });
        _ = try f.addRet(gpa, bb0, &.{flt});

        var c = try Cfg.compute(gpa, &f);
        defer c.deinit(gpa);
        _ = try range.run(gpa, &f, &c);
        try verify_mod.verify(gpa, &f);
        try testing.expectEqual(ir.Opcode.int_to_float_s, f.instConst(flt).op);
    }

    // Negative: unconstrained `x: i64` may have bit 63 set -> MUST remain int_to_float_u!
    {
        var f = Func.init("u2f_narrow_neg", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.ret_types.append(gpa, .f64);

        const bb0 = try f.addBlock(gpa);
        const x = try f.addBlockParam(gpa, bb0, .i64);
        const flt = try f.appendInst(gpa, bb0, .int_to_float_u, .f64, .{ .un = .{ .a = x } });
        _ = try f.addRet(gpa, bb0, &.{flt});

        var c = try Cfg.compute(gpa, &f);
        defer c.deinit(gpa);
        _ = try range.run(gpa, &f, &c);
        try verify_mod.verify(gpa, &f);
        try testing.expectEqual(ir.Opcode.int_to_float_u, f.instConst(flt).op);
    }
}

test "zest-2m3.5: schedule hoists high-latency fdiv chain ahead of independent work while preserving memory order" {
    const gpa = testing.allocator;

    var f = Func.init("sched_fdiv_kalman", .{ .ptr_bits = 64, .endian = .little });
    defer f.deinit(gpa);
    try f.ret_types.append(gpa, .f64);

    const bb0 = try f.addBlock(gpa);
    const i = try f.addBlockParam(gpa, bb0, .i64);
    const err_cov = try f.addBlockParam(gpa, bb0, .f64);
    const q = try f.addBlockParam(gpa, bb0, .f64);
    const r = try f.addBlockParam(gpa, bb0, .f64);
    const half = try f.addBlockParam(gpa, bb0, .f64);
    const base = try f.addBlockParam(gpa, bb0, .f64);

    // Independent low-latency chain placed BEFORE the critical fdiv chain!
    const c15 = try f.addIconst(gpa, bb0, .i64, 15);
    const masked = try f.appendInst(gpa, bb0, .bit_and, .i64, .{ .bin = .{ .a = i, .b = c15 } });
    const z_i = try f.appendInst(gpa, bb0, .int_to_float_s, .f64, .{ .un = .{ .a = masked } });
    const z_s = try f.appendInst(gpa, bb0, .fmul, .f64, .{ .bin = .{ .a = z_i, .b = half } });
    const z = try f.appendInst(gpa, bb0, .fadd, .f64, .{ .bin = .{ .a = base, .b = z_s } });

    // Critical high-latency fdiv chain!
    const pred = try f.appendInst(gpa, bb0, .fadd, .f64, .{ .bin = .{ .a = err_cov, .b = q } });
    const denom = try f.appendInst(gpa, bb0, .fadd, .f64, .{ .bin = .{ .a = pred, .b = r } });
    const k = try f.appendInst(gpa, bb0, .fdiv, .f64, .{ .bin = .{ .a = pred, .b = denom } });
    const res = try f.appendInst(gpa, bb0, .fmul, .f64, .{ .bin = .{ .a = k, .b = z } });
    _ = try f.addRet(gpa, bb0, &.{res});

    const st = try schedule.run(gpa, &f);
    try verify_mod.verify(gpa, &f);
    try testing.expect(st.blocks_scheduled >= 1);

    // Verify `k` (fdiv) is now scheduled BEFORE `z` (the end of the independent chain)!
    const insts = f.blockConst(bb0).insts.items;
    var k_pos: usize = 0;
    var z_pos: usize = 0;
    for (insts, 0..) |iid, idx| {
        if (iid == k) k_pos = idx;
        if (iid == z) z_pos = idx;
    }
    try testing.expect(k_pos < z_pos);
}

test "zest-2m3.5: simplify_cfg if-converts pure diamond and binary-search triangle to select (and rejects trapping arm)" {
    const gpa = testing.allocator;

    // 1. Pure diamond: `if (c) (x - 12) else 0` -> single block with `select`!
    {
        var f = Func.init("ifconv_diamond", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.ret_types.append(gpa, .i64);

        const bb0 = try f.addBlock(gpa);
        const bb_t = try f.addBlock(gpa);
        const bb_f = try f.addBlock(gpa);
        const bb_j = try f.addBlock(gpa);

        const x = try f.addBlockParam(gpa, bb0, .i64);
        const c12 = try f.addIconst(gpa, bb0, .i64, 12);
        const cond = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ugt, .a = x, .b = c12 } });
        _ = try f.addBrIf(gpa, bb0, cond, bb_t, &.{}, bb_f, &.{});

        const sub_v = try f.appendInst(gpa, bb_t, .sub, .i64, .{ .bin = .{ .a = x, .b = c12 } });
        _ = try f.addJmp(gpa, bb_t, bb_j, &.{sub_v});

        const z0 = try f.addIconst(gpa, bb_f, .i64, 0);
        _ = try f.addJmp(gpa, bb_f, bb_j, &.{z0});

        const res = try f.addBlockParam(gpa, bb_j, .i64);
        _ = try f.addRet(gpa, bb_j, &.{res});

        const st = try simplify_cfg.run(gpa, &f);
        try verify_mod.verify(gpa, &f);
        try testing.expect(st.changedAny());
        var has_select = false;
        for (f.blockConst(bb0).insts.items) |iid| {
            if (f.instConst(iid).op == .select) has_select = true;
        }
        try testing.expect(has_select);
    }

    // 2. Binary-search pure triangle (like sort.block.findFirstForward):
    //    `bb0: br_if cond, bb_arm(), bb_join(base)`
    //    `bb_arm: adj = base + step; jmp bb_join(adj)`
    {
        var f = Func.init("ifconv_triangle", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.ret_types.append(gpa, .i64);

        const bb0 = try f.addBlock(gpa);
        const bb_arm = try f.addBlock(gpa);
        const bb_join = try f.addBlock(gpa);

        const cond = try f.addBlockParam(gpa, bb0, .i1);
        const base = try f.addBlockParam(gpa, bb0, .i64);
        const step = try f.addBlockParam(gpa, bb0, .i64);
        _ = try f.addBrIf(gpa, bb0, cond, bb_arm, &.{}, bb_join, &.{base});

        const adj = try f.appendInst(gpa, bb_arm, .add, .i64, .{ .bin = .{ .a = base, .b = step } });
        _ = try f.addJmp(gpa, bb_arm, bb_join, &.{adj});

        const out = try f.addBlockParam(gpa, bb_join, .i64);
        _ = try f.addRet(gpa, bb_join, &.{out});

        const st = try simplify_cfg.run(gpa, &f);
        try verify_mod.verify(gpa, &f);
        try testing.expect(st.changedAny());
        var has_select = false;
        for (f.blockConst(bb0).insts.items) |iid| {
            if (f.instConst(iid).op == .select) has_select = true;
        }
        try testing.expect(has_select);
    }

    // 3. Negative: arm contains trapping `udiv` -> MUST NOT if-convert!
    {
        var f = Func.init("ifconv_neg_udiv", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.ret_types.append(gpa, .i64);

        const bb0 = try f.addBlock(gpa);
        const bb_arm = try f.addBlock(gpa);
        const bb_join = try f.addBlock(gpa);

        const a = try f.addBlockParam(gpa, bb0, .i64);
        const b = try f.addBlockParam(gpa, bb0, .i64);
        const z0 = try f.addIconst(gpa, bb0, .i64, 0);
        const cond = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = b, .b = z0 } });
        _ = try f.addBrIf(gpa, bb0, cond, bb_arm, &.{}, bb_join, &.{z0});

        const q = try f.appendInst(gpa, bb_arm, .div_u, .i64, .{ .bin = .{ .a = a, .b = b } });
        _ = try f.addJmp(gpa, bb_arm, bb_join, &.{q});

        const out = try f.addBlockParam(gpa, bb_join, .i64);
        _ = try f.addRet(gpa, bb_join, &.{out});

        _ = try simplify_cfg.run(gpa, &f);
        try verify_mod.verify(gpa, &f);
        for (f.blockConst(bb0).insts.items) |iid| {
            try testing.expect(f.instConst(iid).op != .select);
        }
    }
}

test "Neon zest-2m3.5 regressions: schedule call_ret2/volatile/atomic/zext-load & range u2f_narrowed stats" {
    const gpa = testing.allocator;

    // F1: `schedule.run` MUST preserve strict `call` -> `call_ret2` adjacency even when a pure chain
    //     depending on `call` has higher critical-path height than `call_ret2`!
    {
        var f = Func.init("neon_sched_call_ret2", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);

        const bb0 = try f.addBlock(gpa);
        const bb1 = try f.addBlock(gpa);
        const x = try f.addBlockParam(gpa, bb0, .f64);
        const y = try f.addBlockParam(gpa, bb0, .f64);
        const k1 = try f.addIconst(gpa, bb0, .i64, 1);
        const call_args = try f.addInstList(gpa, &.{});
        const c = try f.appendInst(gpa, bb0, .call, .ptr, .{ .call = .{
            .sym_kind = .nav,
            .sym_id = 1,
            .args = call_args,
            .cc = 0,
        } });
        const c2 = try f.appendInst(gpa, bb0, .call_ret2, .i64, .{ .un = .{ .a = c } });
        // Long pure chain depending on `c` (height > height[c2] = 1).
        const p = try f.appendInst(gpa, bb0, .ptr_to_int, .i64, .{ .un = .{ .a = c } });
        const q = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = p, .b = k1 } });
        const r = try f.appendInst(gpa, bb0, .mul, .i64, .{ .bin = .{ .a = q, .b = k1 } });
        // Trigger scheduler with a high-latency fdiv.
        const d = try f.appendInst(gpa, bb0, .fdiv, .f64, .{ .bin = .{ .a = x, .b = y } });
        const di = try f.appendInst(gpa, bb0, .float_to_int_s, .i64, .{ .un = .{ .a = d } });
        const sum = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = r, .b = di } });
        _ = try f.addJmp(gpa, bb0, bb1, &.{ c2, sum });

        const p_len = try f.addBlockParam(gpa, bb1, .i64);
        const p_sum = try f.addBlockParam(gpa, bb1, .i64);
        const out = try f.appendInst(gpa, bb1, .add, .i64, .{ .bin = .{ .a = p_len, .b = p_sum } });
        _ = try f.addRet(gpa, bb1, &.{out});

        try verify_mod.verify(gpa, &f);
        _ = try schedule.run(gpa, &f);
        // Verifier checks strict `call` -> `call_ret2` adjacency!
        try verify_mod.verify(gpa, &f);

        const insts = f.blockConst(bb0).insts.items;
        var call_pos: usize = std.math.maxInt(usize);
        var ret2_pos: usize = std.math.maxInt(usize);
        for (insts, 0..) |iid, idx| {
            if (iid == c) call_pos = idx;
            if (iid == c2) ret2_pos = idx;
        }
        try testing.expectEqual(call_pos + 1, ret2_pos);
    }

    // F2a: `schedule.run` MUST NOT reorder volatile loads relative to each other.
    {
        var f = Func.init("neon_sched_volatile_load", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .f64);

        const bb0 = try f.addBlock(gpa);
        const ptr = try f.addBlockParam(gpa, bb0, .ptr);
        const scale = try f.addBlockParam(gpa, bb0, .f64);
        var vflags = MemFlags.fromAlign(8);
        vflags.is_volatile = true;
        const ld0 = try f.appendInst(gpa, bb0, .load, .f64, .{ .load = .{ .ptr = ptr, .off = 0, .flags = vflags } });
        const ld1 = try f.appendInst(gpa, bb0, .load, .f64, .{ .load = .{ .ptr = ptr, .off = 8, .flags = vflags } });
        const div1 = try f.appendInst(gpa, bb0, .fdiv, .f64, .{ .bin = .{ .a = ld1, .b = scale } });
        const res = try f.appendInst(gpa, bb0, .fadd, .f64, .{ .bin = .{ .a = ld0, .b = div1 } });
        _ = try f.addRet(gpa, bb0, &.{res});

        try verify_mod.verify(gpa, &f);
        _ = try schedule.run(gpa, &f);
        try verify_mod.verify(gpa, &f);

        const insts = f.blockConst(bb0).insts.items;
        var p0: usize = 0;
        var p1: usize = 0;
        for (insts, 0..) |iid, idx| {
            if (iid == ld0) p0 = idx;
            if (iid == ld1) p1 = idx;
        }
        try testing.expect(p0 < p1);
    }

    // F2b: `schedule.run` MUST NOT hoist a normal load above an atomic load.
    {
        var f = Func.init("neon_sched_atomic_load", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .f64);

        const bb0 = try f.addBlock(gpa);
        const flag_ptr = try f.addBlockParam(gpa, bb0, .ptr);
        const data_ptr = try f.addBlockParam(gpa, bb0, .ptr);
        const denom = try f.addBlockParam(gpa, bb0, .f64);
        var aflags = MemFlags.fromAlign(8);
        aflags.is_atomic = true;
        const flag = try f.appendInst(gpa, bb0, .load, .i64, .{ .load = .{ .ptr = flag_ptr, .off = 0, .flags = aflags } });
        const val = try f.appendInst(gpa, bb0, .load, .f64, .{ .load = .{ .ptr = data_ptr, .off = 0, .flags = MemFlags.fromAlign(8) } });
        const q = try f.appendInst(gpa, bb0, .fdiv, .f64, .{ .bin = .{ .a = val, .b = denom } });
        const ff = try f.appendInst(gpa, bb0, .int_to_float_s, .f64, .{ .un = .{ .a = flag } });
        const sum = try f.appendInst(gpa, bb0, .fadd, .f64, .{ .bin = .{ .a = q, .b = ff } });
        _ = try f.addRet(gpa, bb0, &.{sum});

        try verify_mod.verify(gpa, &f);
        _ = try schedule.run(gpa, &f);
        try verify_mod.verify(gpa, &f);

        const insts = f.blockConst(bb0).insts.items;
        var pf: usize = 0;
        var pv: usize = 0;
        for (insts, 0..) |iid, idx| {
            if (iid == flag) pf = idx;
            if (iid == val) pv = idx;
        }
        try testing.expect(pf < pv);
    }

    // F3: `range.run` narrowing `int_to_float_u -> int_to_float_s` MUST report `changedAny() == true`.
    {
        var f = Func.init("neon_range_u2f_stats", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .f64);

        const bb0 = try f.addBlock(gpa);
        const x = try f.addBlockParam(gpa, bb0, .i64);
        const m15 = try f.addIconst(gpa, bb0, .i64, 15);
        const masked = try f.appendInst(gpa, bb0, .bit_and, .i64, .{ .bin = .{ .a = x, .b = m15 } });
        const flt = try f.appendInst(gpa, bb0, .int_to_float_u, .f64, .{ .un = .{ .a = masked } });
        _ = try f.addRet(gpa, bb0, &.{flt});

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        const st = try range.run(gpa, &f, &cfg);
        try verify_mod.verify(gpa, &f);
        try testing.expect(st.changedAny());
        try testing.expectEqual(@as(u32, 1), st.u2f_narrowed);
        try testing.expectEqual(ir.Opcode.int_to_float_s, f.instConst(flt).op);
    }

    // F4: `schedule.run` preserves `load(i8/i16/i32)` -> `zext` adjacency for `isel` `fused_zext_load`.
    {
        var f = Func.init("neon_sched_zext_load", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .f64);

        const bb0 = try f.addBlock(gpa);
        const ptr = try f.addBlockParam(gpa, bb0, .ptr);
        const x = try f.addBlockParam(gpa, bb0, .f64);
        const y = try f.addBlockParam(gpa, bb0, .f64);
        const ld = try f.appendInst(gpa, bb0, .load, .i8, .{ .load = .{ .ptr = ptr, .off = 0, .flags = MemFlags.fromAlign(1) } });
        const zx = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = ld } });
        const d = try f.appendInst(gpa, bb0, .fdiv, .f64, .{ .bin = .{ .a = x, .b = y } });
        const zf = try f.appendInst(gpa, bb0, .int_to_float_s, .f64, .{ .un = .{ .a = zx } });
        const out = try f.appendInst(gpa, bb0, .fadd, .f64, .{ .bin = .{ .a = d, .b = zf } });
        _ = try f.addRet(gpa, bb0, &.{out});

        try verify_mod.verify(gpa, &f);
        _ = try schedule.run(gpa, &f);
        try verify_mod.verify(gpa, &f);

        const insts = f.blockConst(bb0).insts.items;
        var p_ld: usize = 0;
        var p_zx: usize = 0;
        for (insts, 0..) |iid, idx| {
            if (iid == ld) p_ld = idx;
            if (iid == zx) p_zx = idx;
        }
        try testing.expectEqual(p_ld + 1, p_zx);
    }
}

test "zest-2m3.7: LICM dominating-deref load hoisting & loop-carried header load promotion (with safety negatives)" {
    const gpa = testing.allocator;

    // 1. Positive: `load [v0]` in loop body (non-header) where `pre_bb` already dereferenced `[v0]`
    //    with no intervening call -> MUST hoist `load [v0]` out of loop!
    //    Also `load [v0 + 16]` in header with exact-loc `store [v0 + 16], v_next` in latch ->
    //    MUST promote header load to a loop-carried block param (zero `load [v0 + 16]` inside loop)!
    {
        var f = Func.init("licm_skipws_promote", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);

        const bb0 = try f.addBlock(gpa);
        const bb_hdr = try f.addBlock(gpa);
        const bb_body = try f.addBlock(gpa);
        const bb_exit = try f.addBlock(gpa);

        const self_p = try f.addBlockParam(gpa, bb0, .ptr);
        const other_p = try f.addBlockParam(gpa, bb0, .ptr);
        const c8 = try f.addIconst(gpa, bb0, .i64, 8);
        const c16 = try f.addIconst(gpa, bb0, .i64, 16);
        const len_p = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = self_p, .b = c8 } });
        const pos_p = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = self_p, .b = c16 } });
        // Preheader dereferences `[self_p]` before a may-alias store `[other_p]` (which blocks
        // DomTree load-fwd, while `[self_p]` stays proven mapped for LICM hoisting!).
        const pre_bits = try f.appendInst(gpa, bb0, .load, .ptr, .{ .load = .{ .ptr = self_p, .off = 0, .flags = MemFlags.fromAlign(8) } });
        _ = pre_bits;
        const c1 = try f.addIconst(gpa, bb0, .i64, 1);
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = other_p, .off = 0, .val = c1, .flags = MemFlags.fromAlign(8) } });
        const len = try f.appendInst(gpa, bb0, .load, .i64, .{ .load = .{ .ptr = len_p, .off = 0, .flags = MemFlags.fromAlign(8) } });
        const c32 = try f.addIconst(gpa, bb0, .i8, 32);
        _ = try f.addJmp(gpa, bb0, bb_hdr, &.{});

        const pos = try f.appendInst(gpa, bb_hdr, .load, .i64, .{ .load = .{ .ptr = pos_p, .off = 0, .flags = MemFlags.fromAlign(8) } });
        const cond = try f.appendInst(gpa, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = pos, .b = len } });
        _ = try f.addBrIf(gpa, bb_hdr, cond, bb_body, &.{}, bb_exit, &.{pos});

        // Body loads `[self_p]` (non-header!), reads byte, increments & stores `[pos_p]`.
        const data_ptr = try f.appendInst(gpa, bb_body, .load, .ptr, .{ .load = .{ .ptr = self_p, .off = 0, .flags = MemFlags.fromAlign(8) } });
        const elem_p = try f.appendInst(gpa, bb_body, .ptr_add, .ptr, .{ .bin = .{ .a = data_ptr, .b = pos } });
        const ch = try f.appendInst(gpa, bb_body, .load, .i8, .{ .load = .{ .ptr = elem_p, .off = 0, .flags = MemFlags.fromAlign(1) } });
        const next_pos = try f.appendInst(gpa, bb_body, .add, .i64, .{ .bin = .{ .a = pos, .b = c1 } });
        _ = try f.appendInst(gpa, bb_body, .store, .void, .{ .store = .{ .ptr = pos_p, .off = 0, .val = next_pos, .flags = MemFlags.fromAlign(8) } });
        const is_sp = try f.appendInst(gpa, bb_body, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = ch, .b = c32 } });
        _ = try f.addBrIf(gpa, bb_body, is_sp, bb_hdr, &.{}, bb_exit, &.{next_pos});

        const res = try f.addBlockParam(gpa, bb_exit, .i64);
        _ = try f.addRet(gpa, bb_exit, &.{res});

        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        const st = try licm.run(gpa, &f, &cfg);
        try verify_mod.verify(gpa, &f);

        try testing.expect(st.loads_hoisted >= 1);
        // `data_ptr` must have been hoisted out of `bb_body` into `bb0`!
        try testing.expectEqual(bb0, f.instConst(data_ptr).block);
        // `bb_hdr` must now carry `pos` as a block param, with ZERO `load` instructions left in `bb_hdr`!
        try testing.expect(f.blockConst(bb_hdr).params.items.len >= 1);
        for (f.blockConst(bb_hdr).insts.items) |iid| {
            try testing.expect(f.instConst(iid).op != .load);
        }
    }

    // 2. Negative: intervening `call` between preheader deref and loop MUST prevent hoisting
    //    non-header `load [self_p]` (call could have freed `self_p`)!
    {
        var f = Func.init("licm_neg_call_before_loop", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);

        const bb0 = try f.addBlock(gpa);
        const bb_hdr = try f.addBlock(gpa);
        const bb_body = try f.addBlock(gpa);
        const bb_exit = try f.addBlock(gpa);

        const self_p = try f.addBlockParam(gpa, bb0, .ptr);
        const n = try f.addBlockParam(gpa, bb0, .i64);
        const c0 = try f.addIconst(gpa, bb0, .i64, 0);
        const c1 = try f.addIconst(gpa, bb0, .i64, 1);
        _ = try f.appendInst(gpa, bb0, .load, .i64, .{ .load = .{ .ptr = self_p, .off = 0, .flags = MemFlags.fromAlign(8) } });
        const call_args = try f.addInstList(gpa, &.{self_p});
        _ = try f.appendInst(gpa, bb0, .call, .void, .{ .call = .{ .sym_kind = .nav, .sym_id = 7, .args = call_args, .cc = 0 } });
        _ = try f.addJmp(gpa, bb0, bb_hdr, &.{ c0, c0 });

        const i = try f.addBlockParam(gpa, bb_hdr, .i64);
        const acc = try f.addBlockParam(gpa, bb_hdr, .i64);
        const cond = try f.appendInst(gpa, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = i, .b = n } });
        _ = try f.addBrIf(gpa, bb_hdr, cond, bb_body, &.{}, bb_exit, &.{acc});

        const v = try f.appendInst(gpa, bb_body, .load, .i64, .{ .load = .{ .ptr = self_p, .off = 0, .flags = MemFlags.fromAlign(8) } });
        const next_acc = try f.appendInst(gpa, bb_body, .add, .i64, .{ .bin = .{ .a = acc, .b = v } });
        const next_i = try f.appendInst(gpa, bb_body, .add, .i64, .{ .bin = .{ .a = i, .b = c1 } });
        _ = try f.addJmp(gpa, bb_body, bb_hdr, &.{ next_i, next_acc });

        const out = try f.addBlockParam(gpa, bb_exit, .i64);
        _ = try f.addRet(gpa, bb_exit, &.{out});

        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        _ = try licm.run(gpa, &f, &cfg);
        try verify_mod.verify(gpa, &f);
        // `v` MUST stay inside `bb_body`!
        try testing.expectEqual(bb_body, f.instConst(v).block);
    }

    // 3. Negative: aliasing store to unknown pointer inside loop MUST prevent loop header load promotion!
    {
        var f = Func.init("licm_neg_alias_promote", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);

        const bb0 = try f.addBlock(gpa);
        const bb_hdr = try f.addBlock(gpa);
        const bb_body = try f.addBlock(gpa);
        const bb_exit = try f.addBlock(gpa);

        const p1 = try f.addBlockParam(gpa, bb0, .ptr);
        const p2 = try f.addBlockParam(gpa, bb0, .ptr);
        const n = try f.addBlockParam(gpa, bb0, .i64);
        const c1 = try f.addIconst(gpa, bb0, .i64, 1);
        _ = try f.addJmp(gpa, bb0, bb_hdr, &.{});

        const v = try f.appendInst(gpa, bb_hdr, .load, .i64, .{ .load = .{ .ptr = p1, .off = 0, .flags = MemFlags.fromAlign(8) } });
        const cond = try f.appendInst(gpa, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = v, .b = n } });
        _ = try f.addBrIf(gpa, bb_hdr, cond, bb_body, &.{}, bb_exit, &.{v});

        const nv = try f.appendInst(gpa, bb_body, .add, .i64, .{ .bin = .{ .a = v, .b = c1 } });
        // Store to `p2` (may alias `p1`!)
        _ = try f.appendInst(gpa, bb_body, .store, .void, .{ .store = .{ .ptr = p2, .off = 0, .val = nv, .flags = MemFlags.fromAlign(8) } });
        _ = try f.addJmp(gpa, bb_body, bb_hdr, &.{});

        const out = try f.addBlockParam(gpa, bb_exit, .i64);
        _ = try f.addRet(gpa, bb_exit, &.{out});

        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        _ = try licm.run(gpa, &f, &cfg);
        try verify_mod.verify(gpa, &f);
        // Header load MUST remain in `bb_hdr` (no promotion)!
        try testing.expectEqual(@as(usize, 0), f.blockConst(bb_hdr).params.items.len);
        try testing.expectEqual(bb_hdr, f.instConst(v).block);
    }

    // 4. Neon zest-2m3.7 Finding 1 regression: atomic release store or volatile load in `pre_bb`
    //    MUST stop `isLocationDereferencedBeforePreheader` from hoisting a non-header loop load!
    {
        var f = Func.init("neon_licm_atomic_release_before_loop", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);

        const bb0 = try f.addBlock(gpa);
        const bb_hdr = try f.addBlock(gpa);
        const bb_body = try f.addBlock(gpa);
        const bb_exit = try f.addBlock(gpa);

        const node_p = try f.addBlockParam(gpa, bb0, .ptr);
        const lock_p = try f.addBlockParam(gpa, bb0, .ptr);
        const n = try f.addBlockParam(gpa, bb0, .i64);
        const c0 = try f.addIconst(gpa, bb0, .i64, 0);
        const c1 = try f.addIconst(gpa, bb0, .i64, 1);
        _ = try f.appendInst(gpa, bb0, .load, .i64, .{ .load = .{ .ptr = node_p, .off = 0, .flags = MemFlags.fromAlign(8) } });
        var aflags = MemFlags.fromAlign(8);
        aflags.is_atomic = true;
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = lock_p, .off = 0, .val = c0, .flags = aflags } });
        _ = try f.addJmp(gpa, bb0, bb_hdr, &.{ c0, c0 });

        const i = try f.addBlockParam(gpa, bb_hdr, .i64);
        const acc = try f.addBlockParam(gpa, bb_hdr, .i64);
        const cond = try f.appendInst(gpa, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = i, .b = n } });
        _ = try f.addBrIf(gpa, bb_hdr, cond, bb_body, &.{}, bb_exit, &.{acc});

        const v = try f.appendInst(gpa, bb_body, .load, .i64, .{ .load = .{ .ptr = node_p, .off = 0, .flags = MemFlags.fromAlign(8) } });
        const next_acc = try f.appendInst(gpa, bb_body, .add, .i64, .{ .bin = .{ .a = acc, .b = v } });
        const next_i = try f.appendInst(gpa, bb_body, .add, .i64, .{ .bin = .{ .a = i, .b = c1 } });
        _ = try f.addJmp(gpa, bb_body, bb_hdr, &.{ next_i, next_acc });

        const out = try f.addBlockParam(gpa, bb_exit, .i64);
        _ = try f.addRet(gpa, bb_exit, &.{out});

        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        _ = try licm.run(gpa, &f, &cfg);
        try verify_mod.verify(gpa, &f);
        // `v` MUST NOT be hoisted across the atomic release store!
        try testing.expectEqual(bb_body, f.instConst(v).block);
    }
}

test "zest-ico: LICM fault-safe pure multi-block diamond hoisting (positives & negatives)" {
    const gpa = testing.allocator;

    // 1a. Positive (triangle): loop-header null-guarded load diamond (`if (p == null) 0 else load [p - 8]`)
    //     in a read-only loop -> MUST hoist diamond out of loop to preheader and pass `verify`!
    {
        var f = Func.init("licm_diamond_triangle_pos", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);

        const bb0 = try f.addBlock(gpa);
        const bb_hdr = try f.addBlock(gpa);
        const bb_nonnull = try f.addBlock(gpa);
        const bb_join = try f.addBlock(gpa);
        const bb_exit = try f.addBlock(gpa);

        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const n = try f.addBlockParam(gpa, bb0, .i64);
        const c0 = try f.addIconst(gpa, bb0, .i64, 0);
        const c1 = try f.addIconst(gpa, bb0, .i64, 1);
        const c_null = try f.appendInst(gpa, bb0, .int_to_ptr, .ptr, .{ .un = .{ .a = c0 } });
        _ = try f.addJmp(gpa, bb0, bb_hdr, &.{ c0, c0 });

        const i = try f.addBlockParam(gpa, bb_hdr, .i64);
        const acc = try f.addBlockParam(gpa, bb_hdr, .i64);
        const c0_in = try f.addIconst(gpa, bb_hdr, .i32, 0);
        const is_null = try f.appendInst(gpa, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = p, .b = c_null } });
        _ = try f.addBrIf(gpa, bb_hdr, is_null, bb_join, &.{c0_in}, bb_nonnull, &.{});

        const c_neg8 = try f.addIconst(gpa, bb_nonnull, .i64, @bitCast(@as(i64, -8)));
        const hdr_p = try f.appendInst(gpa, bb_nonnull, .ptr_add, .ptr, .{ .bin = .{ .a = p, .b = c_neg8 } });
        const cap_ld = try f.appendInst(gpa, bb_nonnull, .load, .i32, .{ .load = .{ .ptr = hdr_p, .off = 0, .flags = MemFlags.fromAlign(4) } });
        _ = try f.addJmp(gpa, bb_nonnull, bb_join, &.{cap_ld});

        const cap_val = try f.addBlockParam(gpa, bb_join, .i32);
        const cap_64 = try f.appendInst(gpa, bb_join, .zext, .i64, .{ .un = .{ .a = cap_val } });
        const next_acc = try f.appendInst(gpa, bb_join, .add, .i64, .{ .bin = .{ .a = acc, .b = cap_64 } });
        const next_i = try f.appendInst(gpa, bb_join, .add, .i64, .{ .bin = .{ .a = i, .b = c1 } });
        const cont = try f.appendInst(gpa, bb_join, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = next_i, .b = n } });
        _ = try f.addBrIf(gpa, bb_join, cont, bb_hdr, &.{ next_i, next_acc }, bb_exit, &.{next_acc});

        const out = try f.addBlockParam(gpa, bb_exit, .i64);
        _ = try f.addRet(gpa, bb_exit, &.{out});

        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        const st = try licm.run(gpa, &f, &cfg);
        try verify_mod.verify(gpa, &f);

        try testing.expect(st.diamonds_hoisted >= 1);
        // `bb_nonnull` and `cap_val` must now be OUTSIDE the loop!
        try testing.expect(cfg.block_loop[bb_nonnull.index()] == .none);
        try testing.expect(cfg.block_loop[f.instConst(cap_val).block.index()] == .none);
        // `cap_64 = zext cap_val` should also have been hoisted out of the loop!
        try testing.expect(cfg.block_loop[f.instConst(cap_64).block.index()] == .none);
    }

    // 1b. Positive (full diamond): both `arm_a` and `arm_b` non-empty in `loop.header`.
    {
        var f = Func.init("licm_diamond_full_pos", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);

        const bb0 = try f.addBlock(gpa);
        const bb_hdr = try f.addBlock(gpa);
        const bb_t = try f.addBlock(gpa);
        const bb_e = try f.addBlock(gpa);
        const bb_join = try f.addBlock(gpa);
        const bb_exit = try f.addBlock(gpa);

        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const flag = try f.addBlockParam(gpa, bb0, .i1);
        const n = try f.addBlockParam(gpa, bb0, .i64);
        const c0 = try f.addIconst(gpa, bb0, .i64, 0);
        const c1 = try f.addIconst(gpa, bb0, .i64, 1);
        _ = try f.addJmp(gpa, bb0, bb_hdr, &.{ c0, c0 });

        const i = try f.addBlockParam(gpa, bb_hdr, .i64);
        const acc = try f.addBlockParam(gpa, bb_hdr, .i64);
        _ = try f.addBrIf(gpa, bb_hdr, flag, bb_t, &.{}, bb_e, &.{});

        const v_t = try f.appendInst(gpa, bb_t, .load, .i64, .{ .load = .{ .ptr = p, .off = 0, .flags = MemFlags.fromAlign(8) } });
        _ = try f.addJmp(gpa, bb_t, bb_join, &.{v_t});

        const c42 = try f.addIconst(gpa, bb_e, .i64, 42);
        const v_e = try f.appendInst(gpa, bb_e, .add, .i64, .{ .bin = .{ .a = n, .b = c42 } });
        _ = try f.addJmp(gpa, bb_e, bb_join, &.{v_e});

        const dval = try f.addBlockParam(gpa, bb_join, .i64);
        const next_acc = try f.appendInst(gpa, bb_join, .add, .i64, .{ .bin = .{ .a = acc, .b = dval } });
        const next_i = try f.appendInst(gpa, bb_join, .add, .i64, .{ .bin = .{ .a = i, .b = c1 } });
        const cont = try f.appendInst(gpa, bb_join, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = next_i, .b = n } });
        _ = try f.addBrIf(gpa, bb_join, cont, bb_hdr, &.{ next_i, next_acc }, bb_exit, &.{next_acc});

        const out = try f.addBlockParam(gpa, bb_exit, .i64);
        _ = try f.addRet(gpa, bb_exit, &.{out});

        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        const st = try licm.run(gpa, &f, &cfg);
        try verify_mod.verify(gpa, &f);

        try testing.expect(st.diamonds_hoisted >= 1);
        try testing.expect(cfg.block_loop[bb_t.index()] == .none);
        try testing.expect(cfg.block_loop[bb_e.index()] == .none);
        try testing.expect(cfg.block_loop[f.instConst(dval).block.index()] == .none);
    }

    // 2. Negative (aliasing): same null-guarded load diamond when loop body stores to aliasing pointer -> MUST NOT hoist!
    {
        var f = Func.init("licm_diamond_neg_alias", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);

        const bb0 = try f.addBlock(gpa);
        const bb_hdr = try f.addBlock(gpa);
        const bb_nonnull = try f.addBlock(gpa);
        const bb_join = try f.addBlock(gpa);
        const bb_exit = try f.addBlock(gpa);

        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const q = try f.addBlockParam(gpa, bb0, .ptr);
        const n = try f.addBlockParam(gpa, bb0, .i64);
        const c0 = try f.addIconst(gpa, bb0, .i64, 0);
        const c1 = try f.addIconst(gpa, bb0, .i64, 1);
        const c0_32 = try f.addIconst(gpa, bb0, .i32, 0);
        const c_null = try f.appendInst(gpa, bb0, .int_to_ptr, .ptr, .{ .un = .{ .a = c0 } });
        _ = try f.addJmp(gpa, bb0, bb_hdr, &.{ c0, c0 });

        const i = try f.addBlockParam(gpa, bb_hdr, .i64);
        const acc = try f.addBlockParam(gpa, bb_hdr, .i64);
        const is_null = try f.appendInst(gpa, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = p, .b = c_null } });
        _ = try f.addBrIf(gpa, bb_hdr, is_null, bb_join, &.{c0_32}, bb_nonnull, &.{});

        const cap_ld = try f.appendInst(gpa, bb_nonnull, .load, .i32, .{ .load = .{ .ptr = p, .off = 0, .flags = MemFlags.fromAlign(4) } });
        _ = try f.addJmp(gpa, bb_nonnull, bb_join, &.{cap_ld});

        const cap_val = try f.addBlockParam(gpa, bb_join, .i32);
        // Aliasing store to `q` inside loop!
        const next_cap = try f.appendInst(gpa, bb_join, .trunc, .i32, .{ .un = .{ .a = i } });
        _ = try f.appendInst(gpa, bb_join, .store, .void, .{ .store = .{ .ptr = q, .off = 0, .val = next_cap, .flags = MemFlags.fromAlign(4) } });
        const cap_64 = try f.appendInst(gpa, bb_join, .zext, .i64, .{ .un = .{ .a = cap_val } });
        const next_acc = try f.appendInst(gpa, bb_join, .add, .i64, .{ .bin = .{ .a = acc, .b = cap_64 } });
        const next_i = try f.appendInst(gpa, bb_join, .add, .i64, .{ .bin = .{ .a = i, .b = c1 } });
        const cont = try f.appendInst(gpa, bb_join, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = next_i, .b = n } });
        _ = try f.addBrIf(gpa, bb_join, cont, bb_hdr, &.{ next_i, next_acc }, bb_exit, &.{next_acc});

        const out = try f.addBlockParam(gpa, bb_exit, .i64);
        _ = try f.addRet(gpa, bb_exit, &.{out});

        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        const st = try licm.run(gpa, &f, &cfg);
        try verify_mod.verify(gpa, &f);

        try testing.expectEqual(@as(u32, 0), st.diamonds_hoisted);
        try testing.expect(cfg.block_loop[bb_nonnull.index()] != .none);
    }

    // 3. Negative (0-trip fault safety): null-guarded load diamond AFTER a conditional loop exit
    //    (`i < n`) when `p` is NOT proven dereferenceable before preheader -> MUST NOT hoist!
    //    (On `n == 0` with an unmapped non-null `p`, hoisting would segfault!)
    {
        var f = Func.init("licm_diamond_neg_zero_trip_fault", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);

        const bb0 = try f.addBlock(gpa);
        const bb_hdr = try f.addBlock(gpa);
        const bb_body = try f.addBlock(gpa);
        const bb_nonnull = try f.addBlock(gpa);
        const bb_join = try f.addBlock(gpa);
        const bb_exit = try f.addBlock(gpa);

        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const n = try f.addBlockParam(gpa, bb0, .i64);
        const c0 = try f.addIconst(gpa, bb0, .i64, 0);
        const c1 = try f.addIconst(gpa, bb0, .i64, 1);
        const c0_32 = try f.addIconst(gpa, bb0, .i32, 0);
        const c_null = try f.appendInst(gpa, bb0, .int_to_ptr, .ptr, .{ .un = .{ .a = c0 } });
        _ = try f.addJmp(gpa, bb0, bb_hdr, &.{ c0, c0 });

        const i = try f.addBlockParam(gpa, bb_hdr, .i64);
        const acc = try f.addBlockParam(gpa, bb_hdr, .i64);
        const cond_i = try f.appendInst(gpa, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = i, .b = n } });
        _ = try f.addBrIf(gpa, bb_hdr, cond_i, bb_body, &.{}, bb_exit, &.{acc});

        const is_null = try f.appendInst(gpa, bb_body, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = p, .b = c_null } });
        _ = try f.addBrIf(gpa, bb_body, is_null, bb_join, &.{c0_32}, bb_nonnull, &.{});

        const cap_ld = try f.appendInst(gpa, bb_nonnull, .load, .i32, .{ .load = .{ .ptr = p, .off = 0, .flags = MemFlags.fromAlign(4) } });
        _ = try f.addJmp(gpa, bb_nonnull, bb_join, &.{cap_ld});

        const cap_val = try f.addBlockParam(gpa, bb_join, .i32);
        const cap_64 = try f.appendInst(gpa, bb_join, .zext, .i64, .{ .un = .{ .a = cap_val } });
        const next_acc = try f.appendInst(gpa, bb_join, .add, .i64, .{ .bin = .{ .a = acc, .b = cap_64 } });
        const next_i = try f.appendInst(gpa, bb_join, .add, .i64, .{ .bin = .{ .a = i, .b = c1 } });
        _ = try f.addJmp(gpa, bb_join, bb_hdr, &.{ next_i, next_acc });

        const out = try f.addBlockParam(gpa, bb_exit, .i64);
        _ = try f.addRet(gpa, bb_exit, &.{out});

        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        const st = try licm.run(gpa, &f, &cfg);
        try verify_mod.verify(gpa, &f);

        try testing.expectEqual(@as(u32, 0), st.diamonds_hoisted);
        // `cap_ld` must stay inside a loop block (not hoisted to preheader!).
        try testing.expect(cfg.block_loop[f.instConst(cap_ld).block.index()] != .none);
    }

    // 4a. Negative (volatile load): diamond with volatile load in loop header -> MUST NOT hoist!
    {
        var f = Func.init("licm_diamond_neg_volatile", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);

        const bb0 = try f.addBlock(gpa);
        const bb_hdr = try f.addBlock(gpa);
        const bb_nonnull = try f.addBlock(gpa);
        const bb_join = try f.addBlock(gpa);
        const bb_exit = try f.addBlock(gpa);

        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const n = try f.addBlockParam(gpa, bb0, .i64);
        const c0 = try f.addIconst(gpa, bb0, .i64, 0);
        const c1 = try f.addIconst(gpa, bb0, .i64, 1);
        const c0_32 = try f.addIconst(gpa, bb0, .i32, 0);
        const c_null = try f.appendInst(gpa, bb0, .int_to_ptr, .ptr, .{ .un = .{ .a = c0 } });
        _ = try f.addJmp(gpa, bb0, bb_hdr, &.{ c0, c0 });

        const i = try f.addBlockParam(gpa, bb_hdr, .i64);
        const acc = try f.addBlockParam(gpa, bb_hdr, .i64);
        const is_null = try f.appendInst(gpa, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = p, .b = c_null } });
        _ = try f.addBrIf(gpa, bb_hdr, is_null, bb_join, &.{c0_32}, bb_nonnull, &.{});

        var vflags = MemFlags.fromAlign(4);
        vflags.is_volatile = true;
        const cap_ld = try f.appendInst(gpa, bb_nonnull, .load, .i32, .{ .load = .{ .ptr = p, .off = 0, .flags = vflags } });
        _ = try f.addJmp(gpa, bb_nonnull, bb_join, &.{cap_ld});

        const cap_val = try f.addBlockParam(gpa, bb_join, .i32);
        const cap_64 = try f.appendInst(gpa, bb_join, .zext, .i64, .{ .un = .{ .a = cap_val } });
        const next_acc = try f.appendInst(gpa, bb_join, .add, .i64, .{ .bin = .{ .a = acc, .b = cap_64 } });
        const next_i = try f.appendInst(gpa, bb_join, .add, .i64, .{ .bin = .{ .a = i, .b = c1 } });
        const cont = try f.appendInst(gpa, bb_join, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = next_i, .b = n } });
        _ = try f.addBrIf(gpa, bb_join, cont, bb_hdr, &.{ next_i, next_acc }, bb_exit, &.{next_acc});

        const out = try f.addBlockParam(gpa, bb_exit, .i64);
        _ = try f.addRet(gpa, bb_exit, &.{out});

        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        const st = try licm.run(gpa, &f, &cfg);
        try verify_mod.verify(gpa, &f);

        try testing.expectEqual(@as(u32, 0), st.diamonds_hoisted);
        try testing.expect(cfg.block_loop[bb_nonnull.index()] != .none);
    }

    // 4b. Negative (atomic load): diamond with atomic load in loop header -> MUST NOT hoist!
    {
        var f = Func.init("licm_diamond_neg_atomic", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);

        const bb0 = try f.addBlock(gpa);
        const bb_hdr = try f.addBlock(gpa);
        const bb_nonnull = try f.addBlock(gpa);
        const bb_join = try f.addBlock(gpa);
        const bb_exit = try f.addBlock(gpa);

        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const n = try f.addBlockParam(gpa, bb0, .i64);
        const c0 = try f.addIconst(gpa, bb0, .i64, 0);
        const c1 = try f.addIconst(gpa, bb0, .i64, 1);
        const c0_32 = try f.addIconst(gpa, bb0, .i32, 0);
        const c_null = try f.appendInst(gpa, bb0, .int_to_ptr, .ptr, .{ .un = .{ .a = c0 } });
        _ = try f.addJmp(gpa, bb0, bb_hdr, &.{ c0, c0 });

        const i = try f.addBlockParam(gpa, bb_hdr, .i64);
        const acc = try f.addBlockParam(gpa, bb_hdr, .i64);
        const is_null = try f.appendInst(gpa, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = p, .b = c_null } });
        _ = try f.addBrIf(gpa, bb_hdr, is_null, bb_join, &.{c0_32}, bb_nonnull, &.{});

        var aflags = MemFlags.fromAlign(4);
        aflags.is_atomic = true;
        const cap_ld = try f.appendInst(gpa, bb_nonnull, .load, .i32, .{ .load = .{ .ptr = p, .off = 0, .flags = aflags } });
        _ = try f.addJmp(gpa, bb_nonnull, bb_join, &.{cap_ld});

        const cap_val = try f.addBlockParam(gpa, bb_join, .i32);
        const cap_64 = try f.appendInst(gpa, bb_join, .zext, .i64, .{ .un = .{ .a = cap_val } });
        const next_acc = try f.appendInst(gpa, bb_join, .add, .i64, .{ .bin = .{ .a = acc, .b = cap_64 } });
        const next_i = try f.appendInst(gpa, bb_join, .add, .i64, .{ .bin = .{ .a = i, .b = c1 } });
        const cont = try f.appendInst(gpa, bb_join, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = next_i, .b = n } });
        _ = try f.addBrIf(gpa, bb_join, cont, bb_hdr, &.{ next_i, next_acc }, bb_exit, &.{next_acc});

        const out = try f.addBlockParam(gpa, bb_exit, .i64);
        _ = try f.addRet(gpa, bb_exit, &.{out});

        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        const st = try licm.run(gpa, &f, &cfg);
        try verify_mod.verify(gpa, &f);

        try testing.expectEqual(@as(u32, 0), st.diamonds_hoisted);
        try testing.expect(cfg.block_loop[bb_nonnull.index()] != .none);
    }

    // 4c. Negative (trapping division): diamond with `div_u` -> MUST NOT hoist!
    {
        var f = Func.init("licm_diamond_neg_div", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);

        const bb0 = try f.addBlock(gpa);
        const bb_hdr = try f.addBlock(gpa);
        const bb_nz = try f.addBlock(gpa);
        const bb_join = try f.addBlock(gpa);
        const bb_exit = try f.addBlock(gpa);

        const num = try f.addBlockParam(gpa, bb0, .i64);
        const den = try f.addBlockParam(gpa, bb0, .i64);
        const n = try f.addBlockParam(gpa, bb0, .i64);
        const c0 = try f.addIconst(gpa, bb0, .i64, 0);
        const c1 = try f.addIconst(gpa, bb0, .i64, 1);
        _ = try f.addJmp(gpa, bb0, bb_hdr, &.{ c0, c0 });

        const i = try f.addBlockParam(gpa, bb_hdr, .i64);
        const acc = try f.addBlockParam(gpa, bb_hdr, .i64);
        const is_zero = try f.appendInst(gpa, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = den, .b = c0 } });
        _ = try f.addBrIf(gpa, bb_hdr, is_zero, bb_join, &.{c0}, bb_nz, &.{});

        const qv = try f.appendInst(gpa, bb_nz, .div_u, .i64, .{ .bin = .{ .a = num, .b = den } });
        _ = try f.addJmp(gpa, bb_nz, bb_join, &.{qv});

        const dval = try f.addBlockParam(gpa, bb_join, .i64);
        const next_acc = try f.appendInst(gpa, bb_join, .add, .i64, .{ .bin = .{ .a = acc, .b = dval } });
        const next_i = try f.appendInst(gpa, bb_join, .add, .i64, .{ .bin = .{ .a = i, .b = c1 } });
        const cont = try f.appendInst(gpa, bb_join, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = next_i, .b = n } });
        _ = try f.addBrIf(gpa, bb_join, cont, bb_hdr, &.{ next_i, next_acc }, bb_exit, &.{next_acc});

        const out = try f.addBlockParam(gpa, bb_exit, .i64);
        _ = try f.addRet(gpa, bb_exit, &.{out});

        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        const st = try licm.run(gpa, &f, &cfg);
        try verify_mod.verify(gpa, &f);

        try testing.expectEqual(@as(u32, 0), st.diamonds_hoisted);
        try testing.expect(cfg.block_loop[bb_nz.index()] != .none);
    }

    // 5. Neon Round 1 Finding 1 regression: unreachable block jumping to `join_bb(arg)` MUST
    //    prevent `hoistPureDiamonds` from clearing `join_bb.params` and breaking `verify.verify`!
    {
        var f = Func.init("neon_diamond_unreachable_pred", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);

        const bb0 = try f.addBlock(gpa);
        const bb_hdr = try f.addBlock(gpa);
        const bb_nonnull = try f.addBlock(gpa);
        const bb_join = try f.addBlock(gpa);
        const bb_exit = try f.addBlock(gpa);
        const bb_dead = try f.addBlock(gpa);

        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const n = try f.addBlockParam(gpa, bb0, .i64);
        const c0 = try f.addIconst(gpa, bb0, .i64, 0);
        const c1 = try f.addIconst(gpa, bb0, .i64, 1);
        const c0_32 = try f.addIconst(gpa, bb0, .i32, 0);
        const c_null = try f.appendInst(gpa, bb0, .int_to_ptr, .ptr, .{ .un = .{ .a = c0 } });
        _ = try f.addJmp(gpa, bb0, bb_hdr, &.{ c0, c0 });

        const i = try f.addBlockParam(gpa, bb_hdr, .i64);
        const acc = try f.addBlockParam(gpa, bb_hdr, .i64);
        const is_null = try f.appendInst(gpa, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = p, .b = c_null } });
        _ = try f.addBrIf(gpa, bb_hdr, is_null, bb_join, &.{c0_32}, bb_nonnull, &.{});

        const cap_ld = try f.appendInst(gpa, bb_nonnull, .load, .i32, .{ .load = .{ .ptr = p, .off = 0, .flags = MemFlags.fromAlign(4) } });
        _ = try f.addJmp(gpa, bb_nonnull, bb_join, &.{cap_ld});

        const cap_val = try f.addBlockParam(gpa, bb_join, .i32);
        const cap_64 = try f.appendInst(gpa, bb_join, .zext, .i64, .{ .un = .{ .a = cap_val } });
        const next_acc = try f.appendInst(gpa, bb_join, .add, .i64, .{ .bin = .{ .a = acc, .b = cap_64 } });
        const next_i = try f.appendInst(gpa, bb_join, .add, .i64, .{ .bin = .{ .a = i, .b = c1 } });
        const cont = try f.appendInst(gpa, bb_join, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = next_i, .b = n } });
        _ = try f.addBrIf(gpa, bb_join, cont, bb_hdr, &.{ next_i, next_acc }, bb_exit, &.{next_acc});

        const out = try f.addBlockParam(gpa, bb_exit, .i64);
        _ = try f.addRet(gpa, bb_exit, &.{out});

        // Unreachable block targeting `bb_join` with 1 arg: `verify.verify` validates all blocks!
        _ = try f.addJmp(gpa, bb_dead, bb_join, &.{c0_32});

        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        const st = try licm.run(gpa, &f, &cfg);
        try verify_mod.verify(gpa, &f);
        try testing.expectEqual(@as(u32, 0), st.diamonds_hoisted);
    }

    // 6. Neon Round 1 Finding 2 regression: `float_to_int_s` (and non-slot `.load`) in `loop_hdr`
    //    MUST stop `isLocationDereferencedBeforePreheader` (and `runLicm`) from treating a later
    //    `load [p]` in `loop_hdr` as a safe dominating dereference!
    {
        var f = Func.init("neon_diamond_hdr_f2i_barrier", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);

        const bb0 = try f.addBlock(gpa);
        const bb_hdr = try f.addBlock(gpa);
        const bb_body = try f.addBlock(gpa);
        const bb_nonnull = try f.addBlock(gpa);
        const bb_join = try f.addBlock(gpa);
        const bb_exit = try f.addBlock(gpa);

        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const fv = try f.addBlockParam(gpa, bb0, .f64);
        const n = try f.addBlockParam(gpa, bb0, .i64);
        const c0 = try f.addIconst(gpa, bb0, .i64, 0);
        const c1 = try f.addIconst(gpa, bb0, .i64, 1);
        const c0_32 = try f.addIconst(gpa, bb0, .i32, 0);
        const c_null = try f.appendInst(gpa, bb0, .int_to_ptr, .ptr, .{ .un = .{ .a = c0 } });
        _ = try f.addJmp(gpa, bb0, bb_hdr, &.{ c0, c0 });

        const i = try f.addBlockParam(gpa, bb_hdr, .i64);
        const acc = try f.addBlockParam(gpa, bb_hdr, .i64);
        // Potentially-trapping `float_to_int_s` before `load [p]` in `bb_hdr`:
        const fi = try f.appendInst(gpa, bb_hdr, .float_to_int_s, .i64, .{ .un = .{ .a = fv } });
        const hdr_ld = try f.appendInst(gpa, bb_hdr, .load, .i32, .{ .load = .{ .ptr = p, .off = 0, .flags = MemFlags.fromAlign(4) } });
        const hdr_sum = try f.appendInst(gpa, bb_hdr, .zext, .i64, .{ .un = .{ .a = hdr_ld } });
        const acc_hdr = try f.appendInst(gpa, bb_hdr, .add, .i64, .{ .bin = .{ .a = acc, .b = fi } });
        const acc_hdr2 = try f.appendInst(gpa, bb_hdr, .add, .i64, .{ .bin = .{ .a = acc_hdr, .b = hdr_sum } });
        const cond_i = try f.appendInst(gpa, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = i, .b = n } });
        _ = try f.addBrIf(gpa, bb_hdr, cond_i, bb_body, &.{}, bb_exit, &.{acc_hdr2});

        const is_null = try f.appendInst(gpa, bb_body, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = p, .b = c_null } });
        _ = try f.addBrIf(gpa, bb_body, is_null, bb_join, &.{c0_32}, bb_nonnull, &.{});

        const cap_ld = try f.appendInst(gpa, bb_nonnull, .load, .i32, .{ .load = .{ .ptr = p, .off = 0, .flags = MemFlags.fromAlign(4) } });
        _ = try f.addJmp(gpa, bb_nonnull, bb_join, &.{cap_ld});

        const cap_val = try f.addBlockParam(gpa, bb_join, .i32);
        const cap_64 = try f.appendInst(gpa, bb_join, .zext, .i64, .{ .un = .{ .a = cap_val } });
        const next_acc = try f.appendInst(gpa, bb_join, .add, .i64, .{ .bin = .{ .a = acc_hdr2, .b = cap_64 } });
        const next_i = try f.appendInst(gpa, bb_join, .add, .i64, .{ .bin = .{ .a = i, .b = c1 } });
        _ = try f.addJmp(gpa, bb_join, bb_hdr, &.{ next_i, next_acc });

        const out = try f.addBlockParam(gpa, bb_exit, .i64);
        _ = try f.addRet(gpa, bb_exit, &.{out});

        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        const st = try licm.run(gpa, &f, &cfg);
        try verify_mod.verify(gpa, &f);

        try testing.expectEqual(@as(u32, 0), st.diamonds_hoisted);
        // `hdr_ld` must also NOT be hoisted ahead of `float_to_int_s`!
        try testing.expectEqual(bb_hdr, f.instConst(hdr_ld).block);
    }

    // 6b. Neon Round 1 Finding 2 regression: non-slot `load [q]` in `loop_hdr` MUST also stop
    //     `isLocationDereferencedBeforePreheader` from trusting a later `load [p]` in `loop_hdr`!
    {
        var f = Func.init("neon_diamond_hdr_load_barrier", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);

        const bb0 = try f.addBlock(gpa);
        const bb_hdr = try f.addBlock(gpa);
        const bb_body = try f.addBlock(gpa);
        const bb_nonnull = try f.addBlock(gpa);
        const bb_join = try f.addBlock(gpa);
        const bb_exit = try f.addBlock(gpa);

        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const q = try f.addBlockParam(gpa, bb0, .ptr);
        const n = try f.addBlockParam(gpa, bb0, .i64);
        const c0 = try f.addIconst(gpa, bb0, .i64, 0);
        const c1 = try f.addIconst(gpa, bb0, .i64, 1);
        const c0_32 = try f.addIconst(gpa, bb0, .i32, 0);
        const c_null = try f.appendInst(gpa, bb0, .int_to_ptr, .ptr, .{ .un = .{ .a = c0 } });
        _ = try f.addJmp(gpa, bb0, bb_hdr, &.{ c0, c0 });

        const i = try f.addBlockParam(gpa, bb_hdr, .i64);
        const acc = try f.addBlockParam(gpa, bb_hdr, .i64);
        // Loop-variant pointer `q + i`: non-slot load that may fault before `load [p]`!
        const qi = try f.appendInst(gpa, bb_hdr, .ptr_add, .ptr, .{ .bin = .{ .a = q, .b = i } });
        const q_ld = try f.appendInst(gpa, bb_hdr, .load, .i8, .{ .load = .{ .ptr = qi, .off = 0, .flags = MemFlags.fromAlign(1) } });
        const q_64 = try f.appendInst(gpa, bb_hdr, .zext, .i64, .{ .un = .{ .a = q_ld } });
        // Saturate `runLicm`'s 12-inst budget so `p_ld` remains in `bb_hdr` after `q_ld`
        // when `hoistPureDiamonds` inspects `isLocationDereferencedBeforePreheader` step 1!
        var mix = q_64;
        for (0..12) |k| {
            const ck = try f.addIconst(gpa, bb_hdr, .i64, @intCast(k + 3));
            const inv_op = try f.appendInst(gpa, bb_hdr, .mul, .i64, .{ .bin = .{ .a = n, .b = ck } });
            mix = try f.appendInst(gpa, bb_hdr, .add, .i64, .{ .bin = .{ .a = mix, .b = inv_op } });
        }
        const p_ld = try f.appendInst(gpa, bb_hdr, .load, .i32, .{ .load = .{ .ptr = p, .off = 0, .flags = MemFlags.fromAlign(4) } });
        const p_64 = try f.appendInst(gpa, bb_hdr, .zext, .i64, .{ .un = .{ .a = p_ld } });
        const acc_hdr = try f.appendInst(gpa, bb_hdr, .add, .i64, .{ .bin = .{ .a = acc, .b = mix } });
        const acc_hdr2 = try f.appendInst(gpa, bb_hdr, .add, .i64, .{ .bin = .{ .a = acc_hdr, .b = p_64 } });
        const cond_i = try f.appendInst(gpa, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = i, .b = n } });
        _ = try f.addBrIf(gpa, bb_hdr, cond_i, bb_body, &.{}, bb_exit, &.{acc_hdr2});

        const is_null = try f.appendInst(gpa, bb_body, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = p, .b = c_null } });
        _ = try f.addBrIf(gpa, bb_body, is_null, bb_join, &.{c0_32}, bb_nonnull, &.{});

        const cap_ld = try f.appendInst(gpa, bb_nonnull, .load, .i32, .{ .load = .{ .ptr = p, .off = 0, .flags = MemFlags.fromAlign(4) } });
        _ = try f.addJmp(gpa, bb_nonnull, bb_join, &.{cap_ld});

        const cap_val = try f.addBlockParam(gpa, bb_join, .i32);
        const cap_64 = try f.appendInst(gpa, bb_join, .zext, .i64, .{ .un = .{ .a = cap_val } });
        const next_acc = try f.appendInst(gpa, bb_join, .add, .i64, .{ .bin = .{ .a = acc_hdr2, .b = cap_64 } });
        const next_i = try f.appendInst(gpa, bb_join, .add, .i64, .{ .bin = .{ .a = i, .b = c1 } });
        _ = try f.addJmp(gpa, bb_join, bb_hdr, &.{ next_i, next_acc });

        const out = try f.addBlockParam(gpa, bb_exit, .i64);
        _ = try f.addRet(gpa, bb_exit, &.{out});

        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        const st = try licm.run(gpa, &f, &cfg);
        try verify_mod.verify(gpa, &f);

        // `p_ld` remained in `bb_hdr` after non-slot `q_ld`, so `isLocationDereferencedBeforePreheader`
        // MUST break at `q_ld` and refuse to hoist `bb_body`'s diamond!
        try testing.expectEqual(bb_hdr, f.instConst(p_ld).block);
        try testing.expectEqual(@as(u32, 0), st.diamonds_hoisted);
    }
}

// ============================================================================
// Regalloc v2 (`zest-2m3.6`): Intra-Block Call Splitting, Foldable Reload Flag,
// Affinity Bundle Coalescing, and Bounded Eviction
// ============================================================================

test "Regalloc v2: intra-block call-boundary live-range splitting (x86 2-addr & ARM64 3-addr)" {
    const gpa = testing.allocator;
    const r0 = mach.PhysReg.fromIndex(0);
    const r1 = mach.PhysReg.fromIndex(1);
    const r2 = mach.PhysReg.fromIndex(2);

    // 1. x86 2-addr mock target (4 GPRs: r0,r1 caller-saved; r2,r3 callee-saved):
    //    `k0` and `k1` occupy both callee-saved regs across the in-block call (higher use weight),
    //    while `v_hot` is used 4x BEFORE the call and 4x AFTER the call in the SAME single block!
    //    Without intra-block call splitting, `v_hot` spills for the entire block (>= 4+ reloads).
    //    With intra-block call splitting, `v_hot` gets a caller-saved reg before AND after the call
    //    (at most 1 store before call + 1 load after call!).
    {
        var vf = mach.VFunc.init("ra_v2_intrablock_call_split_x86", mock_x86_target);
        defer vf.deinit(gpa);

        const bb0 = try vf.addBlock(gpa);
        const k0 = try vf.addVReg(gpa, .gp, 8);
        const k1 = try vf.addVReg(gpa, .gp, 8);
        const v_hot = try vf.addVReg(gpa, .gp, 8);
        _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.entry_args), &.{
            .{ .vreg = k0, .kind = .def, .constraint = .{ .fixed = r0 } },
            .{ .vreg = k1, .kind = .def, .constraint = .{ .fixed = r1 } },
            .{ .vreg = v_hot, .kind = .def, .constraint = .{ .fixed = r2 } },
        }, .{});

        // Give `k0` and `k1` heavier total use weight than `v_hot` so `k0` & `k1` win r2 & r3!
        var acc = try vf.addVReg(gpa, .gp, 8);
        _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.mov_imm), &.{.{ .vreg = acc, .kind = .def }}, .{ .payload = 1 });

        for (0..6) |_| {
            const n1 = try vf.addVReg(gpa, .gp, 8);
            _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.add2), &.{
                .{ .vreg = n1, .kind = .def, .constraint = .{ .tied = 1 } },
                .{ .vreg = acc, .kind = .use },
                .{ .vreg = k0, .kind = .use },
            }, .{});
            const n2 = try vf.addVReg(gpa, .gp, 8);
            _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.add2), &.{
                .{ .vreg = n2, .kind = .def, .constraint = .{ .tied = 1 } },
                .{ .vreg = n1, .kind = .use },
                .{ .vreg = k1, .kind = .use },
            }, .{});
            acc = n2;
        }

        // Pre-call hot uses of `v_hot` (4 uses, interleaved with other ops so reload-cache alone can't hide all!).
        var pre_insts: [4]mach.VInstId = undefined;
        for (0..4) |i| {
            const n1 = try vf.addVReg(gpa, .gp, 8);
            pre_insts[i] = try vf.appendInst(gpa, bb0, @backingInt(MockOp.add2), &.{
                .{ .vreg = n1, .kind = .def, .constraint = .{ .tied = 1 } },
                .{ .vreg = acc, .kind = .use },
                .{ .vreg = v_hot, .kind = .use },
            }, .{});
            acc = n1;
        }

        // In-block call: uses `v_hot` as a fixed call arg AND `acc` as the other arg, clobbering caller-saved r0|r1!
        const call_res = try vf.addVReg(gpa, .gp, 8);
        _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.call_fn), &.{
            .{ .vreg = call_res, .kind = .def, .constraint = .{ .fixed = r0 } },
            .{ .vreg = acc, .kind = .use, .constraint = .{ .fixed = r0 } },
            .{ .vreg = v_hot, .kind = .use, .constraint = .{ .fixed = r1 } },
        }, .{
            .flags = .{ .is_call = true },
            .clobbers_gp = mock_x86_target.gp_caller_saved,
            .clobbers_fp = mock_x86_target.fp_caller_saved,
        });

        acc = call_res;
        // Post-call hot uses of `v_hot` (4 uses) + `k0` and `k1` (keeping k0, k1 live across call!).
        for (0..4) |_| {
            const n1 = try vf.addVReg(gpa, .gp, 8);
            _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.add2), &.{
                .{ .vreg = n1, .kind = .def, .constraint = .{ .tied = 1 } },
                .{ .vreg = acc, .kind = .use },
                .{ .vreg = v_hot, .kind = .use },
            }, .{});
            acc = n1;
        }
        for (0..4) |_| {
            const n1 = try vf.addVReg(gpa, .gp, 8);
            _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.add2), &.{
                .{ .vreg = n1, .kind = .def, .constraint = .{ .tied = 1 } },
                .{ .vreg = acc, .kind = .use },
                .{ .vreg = k0, .kind = .use },
            }, .{});
            const n2 = try vf.addVReg(gpa, .gp, 8);
            _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.add2), &.{
                .{ .vreg = n2, .kind = .def, .constraint = .{ .tied = 1 } },
                .{ .vreg = n1, .kind = .use },
                .{ .vreg = k1, .kind = .use },
            }, .{});
            acc = n2;
        }

        _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.ret_gp), &.{
            .{ .vreg = acc, .kind = .use, .constraint = .{ .fixed = r0 } },
        }, .{ .flags = .{ .is_terminator = true, .is_ret = true } });

        var alloc = try regalloc.allocate(gpa, &vf);
        defer alloc.deinit(gpa);

        // Count `load_spill` edits across the whole function: with intra-block call splitting,
        // `v_hot` is kept in a caller-saved reg pre-call and post-call -> at most 1 reload after the call!
        var total_loads: usize = 0;
        for (alloc.edits) |ed| {
            if (ed == .load_spill) total_loads += 1;
        }
        try testing.expect(total_loads <= 1);

        // Verify exact VM execution with aggressive call-clobber poisoning!
        // k0=3, k1=5, v_hot=7:
        // pre: acc = 1 + 6*(3+5) + 4*7 = 1 + 48 + 28 = 77
        // call(77, 7) = 77*10 + 7 = 777
        // post: 777 + 4*7 + 4*(3+5) = 777 + 28 + 32 = 837
        const got = try verifyAndRunAllocated(gpa, &vf, &alloc, &.{ 3, 5, 7 }, &.{});
        try testing.expectEqual(@as(u64, 837), got);
    }

    // 2. ARM64 3-addr mock target (6 GPRs: r0..r2 caller-saved, r3..r5 callee-saved):
    //    3 callee-saved values `k0, k1, k2` + 2 calls in the SAME block + `v_hot` used before,
    //    between, and after BOTH calls AND live out to a second block!
    {
        var vf = mach.VFunc.init("ra_v2_intrablock_multi_call_arm64", mock_arm64_target);
        defer vf.deinit(gpa);

        const bb0 = try vf.addBlock(gpa);
        const bb1 = try vf.addBlock(gpa);
        const k0 = try vf.addVReg(gpa, .gp, 8);
        const k1 = try vf.addVReg(gpa, .gp, 8);
        const k2 = try vf.addVReg(gpa, .gp, 8);
        const v_hot = try vf.addVReg(gpa, .gp, 8);
        _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.entry_args), &.{
            .{ .vreg = k0, .kind = .def, .constraint = .{ .fixed = r0 } },
            .{ .vreg = k1, .kind = .def, .constraint = .{ .fixed = r1 } },
            .{ .vreg = k2, .kind = .def, .constraint = .{ .fixed = r2 } },
        }, .{});
        _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.add3), &.{
            .{ .vreg = v_hot, .kind = .def },
            .{ .vreg = k0, .kind = .use },
            .{ .vreg = k1, .kind = .use },
        }, .{});

        var acc = try vf.addVReg(gpa, .gp, 8);
        _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.mov_imm), &.{.{ .vreg = acc, .kind = .def }}, .{ .payload = 0 });

        // Heavy uses of k0, k1, k2 so they take all 3 callee-saved regs (r3, r4, r5).
        for (0..6) |_| {
            const t1 = try vf.addVReg(gpa, .gp, 8);
            const t2 = try vf.addVReg(gpa, .gp, 8);
            const t3 = try vf.addVReg(gpa, .gp, 8);
            _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.add3), &.{ .{ .vreg = t1, .kind = .def }, .{ .vreg = acc, .kind = .use }, .{ .vreg = k0, .kind = .use } }, .{});
            _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.add3), &.{ .{ .vreg = t2, .kind = .def }, .{ .vreg = t1, .kind = .use }, .{ .vreg = k1, .kind = .use } }, .{});
            _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.add3), &.{ .{ .vreg = t3, .kind = .def }, .{ .vreg = t2, .kind = .use }, .{ .vreg = k2, .kind = .use } }, .{});
            acc = t3;
        }
        // Pre-call1 uses of v_hot (3 uses).
        for (0..3) |_| {
            const t = try vf.addVReg(gpa, .gp, 8);
            _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.add3), &.{ .{ .vreg = t, .kind = .def }, .{ .vreg = acc, .kind = .use }, .{ .vreg = v_hot, .kind = .use } }, .{});
            acc = t;
        }

        // Call 1
        const c1 = try vf.addVReg(gpa, .gp, 8);
        _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.call_fn), &.{
            .{ .vreg = c1, .kind = .def, .constraint = .{ .fixed = r0 } },
            .{ .vreg = acc, .kind = .use, .constraint = .{ .fixed = r0 } },
            .{ .vreg = k0, .kind = .use, .constraint = .{ .fixed = r1 } },
        }, .{
            .flags = .{ .is_call = true },
            .clobbers_gp = mock_arm64_target.gp_caller_saved,
            .clobbers_fp = mock_arm64_target.fp_caller_saved,
        });
        acc = c1;

        // Mid-block uses of v_hot between Call 1 and Call 2 (3 uses).
        for (0..3) |_| {
            const t = try vf.addVReg(gpa, .gp, 8);
            _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.add3), &.{ .{ .vreg = t, .kind = .def }, .{ .vreg = acc, .kind = .use }, .{ .vreg = v_hot, .kind = .use } }, .{});
            acc = t;
        }

        // Call 2
        const c2 = try vf.addVReg(gpa, .gp, 8);
        _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.call_fn), &.{
            .{ .vreg = c2, .kind = .def, .constraint = .{ .fixed = r0 } },
            .{ .vreg = acc, .kind = .use, .constraint = .{ .fixed = r0 } },
            .{ .vreg = k1, .kind = .use, .constraint = .{ .fixed = r1 } },
        }, .{
            .flags = .{ .is_call = true },
            .clobbers_gp = mock_arm64_target.gp_caller_saved,
            .clobbers_fp = mock_arm64_target.fp_caller_saved,
        });
        acc = c2;

        // Post-call2 uses of v_hot (3 uses) + k0, k1, k2.
        for (0..3) |_| {
            const t = try vf.addVReg(gpa, .gp, 8);
            _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.add3), &.{ .{ .vreg = t, .kind = .def }, .{ .vreg = acc, .kind = .use }, .{ .vreg = v_hot, .kind = .use } }, .{});
            acc = t;
        }
        const t_k = try vf.addVReg(gpa, .gp, 8);
        _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.madd3), &.{
            .{ .vreg = t_k, .kind = .def },
            .{ .vreg = k0, .kind = .use },
            .{ .vreg = k1, .kind = .use },
            .{ .vreg = k2, .kind = .use },
        }, .{});
        const t_end = try vf.addVReg(gpa, .gp, 8);
        _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.add3), &.{ .{ .vreg = t_end, .kind = .def }, .{ .vreg = acc, .kind = .use }, .{ .vreg = t_k, .kind = .use } }, .{});

        // Pass `t_end` to bb1 while `v_hot` is ALSO live-through across edge `bb0 -> bb1`!
        const p_sum = try vf.addBlockParam(gpa, bb1, .gp, 8);
        _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.jmp), &.{}, .{ .flags = .{ .is_terminator = true } });
        try vf.addEdge(gpa, bb0, bb1, &.{t_end});

        const final_res = try vf.addVReg(gpa, .gp, 8);
        _ = try vf.appendInst(gpa, bb1, @backingInt(MockOp.add3), &.{
            .{ .vreg = final_res, .kind = .def },
            .{ .vreg = p_sum, .kind = .use },
            .{ .vreg = v_hot, .kind = .use },
        }, .{});
        _ = try vf.appendInst(gpa, bb1, @backingInt(MockOp.ret_gp), &.{
            .{ .vreg = final_res, .kind = .use, .constraint = .{ .fixed = r0 } },
        }, .{ .flags = .{ .is_terminator = true, .is_ret = true } });

        var alloc = try regalloc.allocate(gpa, &vf);
        defer alloc.deinit(gpa);

        // With intra-block splitting across both calls, `v_hot` reloads at most once per call (<= 2 reloads)!
        var total_loads: usize = 0;
        for (alloc.edits) |ed| {
            if (ed == .load_spill) total_loads += 1;
        }
        try testing.expect(total_loads <= 2);

        // k0=2, k1=3, k2=4 -> v_hot = 5.
        // 6*(2+3+4) = 54; + 3*5 = 69.
        // c1 = 69*10 + 2 = 692; + 3*5 = 707.
        // c2 = 707*10 + 3 = 7073; + 3*5 = 7088.
        // t_k = 2*3 + 4 = 10 -> t_end = 7098 -> final_res = 7098 + 5 = 7103!
        const got = try verifyAndRunAllocated(gpa, &vf, &alloc, &.{ 2, 3, 4 }, &.{});
        try testing.expectEqual(@as(u64, 7103), got);
    }
}

test "Regalloc v2: bounded eviction rescues hot loop range from outer live-throughs & terminates cleanly" {
    const gpa = testing.allocator;
    const r0 = mach.PhysReg.fromIndex(0);
    const r1 = mach.PhysReg.fromIndex(1);

    // 1. 4 outer values `c0..c3` are heavily used in `bb_loop1` (depth 1, 8 uses each -> weight > 1000)
    //    and `bb_loop3` (depth 1, 8 uses each -> weight > 1000), and merely LIVE-THROUGH `bb_loop2`
    //    (0 uses in `bb_loop2`!). Inside `bb_loop2` (depth 1), a single-block hot loop value `r_hot`
    //    is used 4 times (weight = 512, much higher spill density than `c0..c3`).
    //    With bounded eviction, `r_hot` evicts one of `c0..c3` in `bb_loop2`, giving ZERO spills
    //    inside `bb_loop2`!
    {
        var vf = mach.VFunc.init("ra_v2_eviction_hot_loop", mock_x86_target);
        defer vf.deinit(gpa);

        const bb0 = try vf.addBlock(gpa);
        const bb_loop1 = try vf.addBlock(gpa);
        const bb_mid = try vf.addBlock(gpa);
        const bb_loop2 = try vf.addBlock(gpa);
        const bb_mid2 = try vf.addBlock(gpa);
        const bb_loop3 = try vf.addBlock(gpa);
        const bb_exit = try vf.addBlock(gpa);
        vf.block(bb_loop1).loop_depth = 1;
        vf.block(bb_loop2).loop_depth = 1;
        vf.block(bb_loop3).loop_depth = 1;

        const n = try vf.addVReg(gpa, .gp, 8);
        const seed = try vf.addVReg(gpa, .gp, 8);
        _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.entry_args), &.{
            .{ .vreg = n, .kind = .def, .constraint = .{ .fixed = r0 } },
            .{ .vreg = seed, .kind = .def, .constraint = .{ .fixed = r1 } },
        }, .{});

        // 4 outer values (matching all 4 allocatable GPRs of mock_x86_target!).
        var cs: [4]mach.VReg = undefined;
        for (0..4) |i| {
            cs[i] = try vf.addVReg(gpa, .gp, 8);
            const k = try vf.addVReg(gpa, .gp, 8);
            _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.mov_imm), &.{.{ .vreg = k, .kind = .def }}, .{ .payload = @intCast(i + 1) });
            _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.add2), &.{
                .{ .vreg = cs[i], .kind = .def, .constraint = .{ .tied = 1 } },
                .{ .vreg = k, .kind = .use },
                .{ .vreg = seed, .kind = .use },
            }, .{});
        }
        const zero = try vf.addVReg(gpa, .gp, 8);
        const one = try vf.addVReg(gpa, .gp, 8);
        _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.mov_imm), &.{.{ .vreg = zero, .kind = .def }}, .{ .payload = 0 });
        _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.mov_imm), &.{.{ .vreg = one, .kind = .def }}, .{ .payload = 1 });
        _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.jmp), &.{}, .{ .flags = .{ .is_terminator = true } });
        try vf.addEdge(gpa, bb0, bb_loop1, &.{ zero, zero });

        // Loop 1: heavily uses all 4 outer values `cs[0..4]` (5 uses each!).
        const idx1 = try vf.addBlockParam(gpa, bb_loop1, .gp, 8);
        const a1 = try vf.addBlockParam(gpa, bb_loop1, .gp, 8);
        var cur1 = a1;
        for (0..5) |_| {
            for (cs) |cv| {
                const nxt = try vf.addVReg(gpa, .gp, 8);
                _ = try vf.appendInst(gpa, bb_loop1, @backingInt(MockOp.add2), &.{
                    .{ .vreg = nxt, .kind = .def, .constraint = .{ .tied = 1 } },
                    .{ .vreg = cur1, .kind = .use },
                    .{ .vreg = cv, .kind = .use },
                }, .{});
                cur1 = nxt;
            }
        }
        const i1_next = try vf.addVReg(gpa, .gp, 8);
        const cnd1 = try vf.addVReg(gpa, .gp, 8);
        _ = try vf.appendInst(gpa, bb_loop1, @backingInt(MockOp.add2), &.{ .{ .vreg = i1_next, .kind = .def, .constraint = .{ .tied = 1 } }, .{ .vreg = idx1, .kind = .use }, .{ .vreg = one, .kind = .use } }, .{});
        _ = try vf.appendInst(gpa, bb_loop1, @backingInt(MockOp.cmp_lt), &.{ .{ .vreg = cnd1, .kind = .def }, .{ .vreg = i1_next, .kind = .use }, .{ .vreg = n, .kind = .use } }, .{});
        _ = try vf.appendInst(gpa, bb_loop1, @backingInt(MockOp.br_if), &.{.{ .vreg = cnd1, .kind = .use }}, .{ .flags = .{ .is_terminator = true } });
        try vf.addEdge(gpa, bb_loop1, bb_loop1, &.{ i1_next, cur1 });
        try vf.addEdge(gpa, bb_loop1, bb_mid, &.{cur1});

        // Mid block bridging loop1 -> loop2.
        const mid_acc = try vf.addBlockParam(gpa, bb_mid, .gp, 8);
        _ = try vf.appendInst(gpa, bb_mid, @backingInt(MockOp.jmp), &.{}, .{ .flags = .{ .is_terminator = true } });
        try vf.addEdge(gpa, bb_mid, bb_loop2, &.{ zero, mid_acc });

        // Loop 2: DOES NOT USE `cs[0..4]` AT ALL (all 4 are 0-weight live-throughs here!).
        // Uses `idx2`, `a2`, `r_hot` (4 uses), `one`, `n`!
        const idx2 = try vf.addBlockParam(gpa, bb_loop2, .gp, 8);
        const a2 = try vf.addBlockParam(gpa, bb_loop2, .gp, 8);
        const r_hot = try vf.addVReg(gpa, .gp, 8);
        _ = try vf.appendInst(gpa, bb_loop2, @backingInt(MockOp.add2), &.{
            .{ .vreg = r_hot, .kind = .def, .constraint = .{ .tied = 1 } },
            .{ .vreg = idx2, .kind = .use },
            .{ .vreg = one, .kind = .use },
        }, .{});
        var cur2 = a2;
        for (0..4) |_| {
            const nxt = try vf.addVReg(gpa, .gp, 8);
            _ = try vf.appendInst(gpa, bb_loop2, @backingInt(MockOp.add2), &.{
                .{ .vreg = nxt, .kind = .def, .constraint = .{ .tied = 1 } },
                .{ .vreg = cur2, .kind = .use },
                .{ .vreg = r_hot, .kind = .use },
            }, .{});
            cur2 = nxt;
        }
        const cnd2 = try vf.addVReg(gpa, .gp, 8);
        _ = try vf.appendInst(gpa, bb_loop2, @backingInt(MockOp.cmp_lt), &.{ .{ .vreg = cnd2, .kind = .def }, .{ .vreg = r_hot, .kind = .use }, .{ .vreg = n, .kind = .use } }, .{});
        _ = try vf.appendInst(gpa, bb_loop2, @backingInt(MockOp.br_if), &.{.{ .vreg = cnd2, .kind = .use }}, .{ .flags = .{ .is_terminator = true } });
        try vf.addEdge(gpa, bb_loop2, bb_loop2, &.{ r_hot, cur2 });
        try vf.addEdge(gpa, bb_loop2, bb_mid2, &.{cur2});

        // Mid2 block bridging loop2 -> loop3.
        const mid2_acc = try vf.addBlockParam(gpa, bb_mid2, .gp, 8);
        _ = try vf.appendInst(gpa, bb_mid2, @backingInt(MockOp.jmp), &.{}, .{ .flags = .{ .is_terminator = true } });
        try vf.addEdge(gpa, bb_mid2, bb_loop3, &.{ zero, mid2_acc });

        // Loop 3: heavily uses all 4 outer values `cs[0..4]` again (5 uses each!).
        const idx3 = try vf.addBlockParam(gpa, bb_loop3, .gp, 8);
        const a3 = try vf.addBlockParam(gpa, bb_loop3, .gp, 8);
        var cur3 = a3;
        for (0..5) |_| {
            for (cs) |cv| {
                const nxt = try vf.addVReg(gpa, .gp, 8);
                _ = try vf.appendInst(gpa, bb_loop3, @backingInt(MockOp.add2), &.{
                    .{ .vreg = nxt, .kind = .def, .constraint = .{ .tied = 1 } },
                    .{ .vreg = cur3, .kind = .use },
                    .{ .vreg = cv, .kind = .use },
                }, .{});
                cur3 = nxt;
            }
        }
        const i3_next = try vf.addVReg(gpa, .gp, 8);
        const cnd3 = try vf.addVReg(gpa, .gp, 8);
        _ = try vf.appendInst(gpa, bb_loop3, @backingInt(MockOp.add2), &.{ .{ .vreg = i3_next, .kind = .def, .constraint = .{ .tied = 1 } }, .{ .vreg = idx3, .kind = .use }, .{ .vreg = one, .kind = .use } }, .{});
        _ = try vf.appendInst(gpa, bb_loop3, @backingInt(MockOp.cmp_lt), &.{ .{ .vreg = cnd3, .kind = .def }, .{ .vreg = i3_next, .kind = .use }, .{ .vreg = n, .kind = .use } }, .{});
        _ = try vf.appendInst(gpa, bb_loop3, @backingInt(MockOp.br_if), &.{.{ .vreg = cnd3, .kind = .use }}, .{ .flags = .{ .is_terminator = true } });
        try vf.addEdge(gpa, bb_loop3, bb_loop3, &.{ i3_next, cur3 });
        try vf.addEdge(gpa, bb_loop3, bb_exit, &.{cur3});

        const out = try vf.addBlockParam(gpa, bb_exit, .gp, 8);
        _ = try vf.appendInst(gpa, bb_exit, @backingInt(MockOp.ret_gp), &.{
            .{ .vreg = out, .kind = .use, .constraint = .{ .fixed = r0 } },
        }, .{ .flags = .{ .is_terminator = true, .is_ret = true } });

        var alloc = try regalloc.allocate(gpa, &vf);
        defer alloc.deinit(gpa);

        // Count `load_spill`/`store_spill` edits inside `bb_loop2`!
        // With bounded eviction, `r_hot`, `a2`, `cur2`, `i2` evict the 0-weight outer live-throughs
        // `cs[0..4]` out of `bb_loop2`, so `bb_loop2` has at most 2 spill ops (vs 6+ without eviction!).
        var loop2_spills: usize = 0;
        for (vf.blockConst(bb_loop2).insts.items) |iid| {
            for (alloc.beforeInstEdits(iid)) |ed| {
                if (ed == .load_spill or ed == .store_spill) loop2_spills += 1;
            }
            for (alloc.afterInstEdits(iid)) |ed| {
                if (ed == .load_spill or ed == .store_spill) loop2_spills += 1;
            }
        }
        try testing.expect(loop2_spills <= 2);

        // n=3, seed=10 -> cs = {11, 12, 13, 14}, sum(cs)=50.
        // Loop1: 3 * 5 * 50 = 750.
        // Loop2: i=0->r_hot=1 (+4), i=1->r_hot=2 (+8), i=2->r_hot=3 (+12) -> +24 -> 774.
        // Loop3: 3 * 5 * 50 = 750 -> total = 1524!
        const got = try verifyAndRunAllocated(gpa, &vf, &alloc, &.{ 3, 10 }, &.{});
        try testing.expectEqual(@as(u64, 1524), got);
    }

    // 2. Adversarial eviction-cycle / tight-pressure test: 10 heavily overlapping ranges across
    //    nested loops and calls on 4-GPR mock_x86_target -> must terminate cleanly and compute exact result!
    {
        var vf = mach.VFunc.init("ra_v2_adversarial_eviction_stress", mock_x86_target);
        defer vf.deinit(gpa);

        const bb0 = try vf.addBlock(gpa);
        const bb_outer = try vf.addBlock(gpa);
        const bb_inner = try vf.addBlock(gpa);
        const bb_latch = try vf.addBlock(gpa);
        const bb_exit = try vf.addBlock(gpa);
        vf.block(bb_outer).loop_depth = 1;
        vf.block(bb_inner).loop_depth = 2;
        vf.block(bb_latch).loop_depth = 1;

        const n = try vf.addVReg(gpa, .gp, 8);
        const base = try vf.addVReg(gpa, .gp, 8);
        _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.entry_args), &.{
            .{ .vreg = n, .kind = .def, .constraint = .{ .fixed = r0 } },
            .{ .vreg = base, .kind = .def, .constraint = .{ .fixed = r1 } },
        }, .{});
        const zero = try vf.addVReg(gpa, .gp, 8);
        const one = try vf.addVReg(gpa, .gp, 8);
        _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.mov_imm), &.{.{ .vreg = zero, .kind = .def }}, .{ .payload = 0 });
        _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.mov_imm), &.{.{ .vreg = one, .kind = .def }}, .{ .payload = 1 });

        var vals: [6]mach.VReg = undefined;
        for (0..6) |i| {
            vals[i] = try vf.addVReg(gpa, .gp, 8);
            _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.mov_imm), &.{.{ .vreg = vals[i], .kind = .def }}, .{ .payload = @intCast(i + 1) });
        }
        _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.jmp), &.{}, .{ .flags = .{ .is_terminator = true } });
        try vf.addEdge(gpa, bb0, bb_outer, &.{ zero, base });

        const oi = try vf.addBlockParam(gpa, bb_outer, .gp, 8);
        const oacc = try vf.addBlockParam(gpa, bb_outer, .gp, 8);
        // Outer loop uses vals[0..3]
        var oa = oacc;
        for (0..3) |i| {
            const t = try vf.addVReg(gpa, .gp, 8);
            _ = try vf.appendInst(gpa, bb_outer, @backingInt(MockOp.add2), &.{ .{ .vreg = t, .kind = .def, .constraint = .{ .tied = 1 } }, .{ .vreg = oa, .kind = .use }, .{ .vreg = vals[i], .kind = .use } }, .{});
            oa = t;
        }
        _ = try vf.appendInst(gpa, bb_outer, @backingInt(MockOp.jmp), &.{}, .{ .flags = .{ .is_terminator = true } });
        try vf.addEdge(gpa, bb_outer, bb_inner, &.{ zero, oa });

        // Inner loop (depth 2): uses vals[3..6] + tied chain!
        const ii = try vf.addBlockParam(gpa, bb_inner, .gp, 8);
        const iacc = try vf.addBlockParam(gpa, bb_inner, .gp, 8);
        var ia = iacc;
        for (3..6) |i| {
            const t = try vf.addVReg(gpa, .gp, 8);
            _ = try vf.appendInst(gpa, bb_inner, @backingInt(MockOp.add2), &.{ .{ .vreg = t, .kind = .def, .constraint = .{ .tied = 1 } }, .{ .vreg = ia, .kind = .use }, .{ .vreg = vals[i], .kind = .use } }, .{});
            ia = t;
        }
        const ii_next = try vf.addVReg(gpa, .gp, 8);
        const icnd = try vf.addVReg(gpa, .gp, 8);
        _ = try vf.appendInst(gpa, bb_inner, @backingInt(MockOp.add2), &.{ .{ .vreg = ii_next, .kind = .def, .constraint = .{ .tied = 1 } }, .{ .vreg = ii, .kind = .use }, .{ .vreg = one, .kind = .use } }, .{});
        _ = try vf.appendInst(gpa, bb_inner, @backingInt(MockOp.cmp_lt), &.{ .{ .vreg = icnd, .kind = .def }, .{ .vreg = ii_next, .kind = .use }, .{ .vreg = n, .kind = .use } }, .{});
        _ = try vf.appendInst(gpa, bb_inner, @backingInt(MockOp.br_if), &.{.{ .vreg = icnd, .kind = .use }}, .{ .flags = .{ .is_terminator = true } });
        try vf.addEdge(gpa, bb_inner, bb_inner, &.{ ii_next, ia });
        try vf.addEdge(gpa, bb_inner, bb_latch, &.{ia});

        const lacc = try vf.addBlockParam(gpa, bb_latch, .gp, 8);
        const oi_next = try vf.addVReg(gpa, .gp, 8);
        const ocnd = try vf.addVReg(gpa, .gp, 8);
        _ = try vf.appendInst(gpa, bb_latch, @backingInt(MockOp.add2), &.{ .{ .vreg = oi_next, .kind = .def, .constraint = .{ .tied = 1 } }, .{ .vreg = oi, .kind = .use }, .{ .vreg = one, .kind = .use } }, .{});
        _ = try vf.appendInst(gpa, bb_latch, @backingInt(MockOp.cmp_lt), &.{ .{ .vreg = ocnd, .kind = .def }, .{ .vreg = oi_next, .kind = .use }, .{ .vreg = n, .kind = .use } }, .{});
        _ = try vf.appendInst(gpa, bb_latch, @backingInt(MockOp.br_if), &.{.{ .vreg = ocnd, .kind = .use }}, .{ .flags = .{ .is_terminator = true } });
        try vf.addEdge(gpa, bb_latch, bb_outer, &.{ oi_next, lacc });
        try vf.addEdge(gpa, bb_latch, bb_exit, &.{lacc});

        const out = try vf.addBlockParam(gpa, bb_exit, .gp, 8);
        _ = try vf.appendInst(gpa, bb_exit, @backingInt(MockOp.ret_gp), &.{
            .{ .vreg = out, .kind = .use, .constraint = .{ .fixed = r0 } },
        }, .{ .flags = .{ .is_terminator = true, .is_ret = true } });

        var alloc = try regalloc.allocate(gpa, &vf);
        defer alloc.deinit(gpa);

        // n=4, base=100: each outer iter adds (1+2+3)=6 + 4*(4+5+6)=60 = 66 -> 100 + 4*66 = 364!
        const got = try verifyAndRunAllocated(gpa, &vf, &alloc, &.{ 4, 100 }, &.{});
        try testing.expectEqual(@as(u64, 364), got);
    }
}

test "Regalloc v2: Edit.load_spill.foldable flag invariants (single-use vs reload-cache vs split/restore)" {
    const gpa = testing.allocator;
    const r0 = mach.PhysReg.fromIndex(0);
    const r1 = mach.PhysReg.fromIndex(1);

    // Build a single call-free block where `sp` spills because 4 other values (`h0, h1, h2, tmp`)
    // are simultaneously live across `sp`'s definition; then `tmp` DIES, freeing a register so
    // `u1` reloads `sp` into that free reg and `u2` HITS the reload cache! Then `killer` uses all
    // registers / overwrites the cache before isolated final use `u3`!
    // Expected:
    // - `u1`'s `load_spill` MUST have `foldable == false` (because `u2` hit the reload cache!).
    // - `u2` has 0 `load_spill`s (cache hit!).
    // - `u3`'s `load_spill` MUST have `foldable == true` (single-use reload, never cached/reused!).
    // - Every `after_inst` and `edge_edits` `load_spill` MUST have `foldable == false`!
    var vf = mach.VFunc.init("ra_v2_foldable_invariants", mock_x86_target);
    defer vf.deinit(gpa);

    const bb0 = try vf.addBlock(gpa);
    const a = try vf.addVReg(gpa, .gp, 8);
    const b = try vf.addVReg(gpa, .gp, 8);
    _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.entry_args), &.{
        .{ .vreg = a, .kind = .def, .constraint = .{ .fixed = r0 } },
        .{ .vreg = b, .kind = .def, .constraint = .{ .fixed = r1 } },
    }, .{});

    // `h0`, `h1`, `tmp`, and `a` occupy all 4 GPRs while `sp` is defined, forcing `sp` to spill.
    const h0 = try vf.addVReg(gpa, .gp, 8);
    const h1 = try vf.addVReg(gpa, .gp, 8);
    const tmp = try vf.addVReg(gpa, .gp, 8);
    const sp = try vf.addVReg(gpa, .gp, 8);
    _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.mov_imm), &.{.{ .vreg = h0, .kind = .def }}, .{ .payload = 10 });
    _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.mov_imm), &.{.{ .vreg = h1, .kind = .def }}, .{ .payload = 11 });
    _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.mov_imm), &.{.{ .vreg = tmp, .kind = .def }}, .{ .payload = 12 });
    _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.mov_imm), &.{.{ .vreg = sp, .kind = .def }}, .{ .payload = 99 });

    // Heavily use `h0`, `h1`, `tmp`, `b` so all 4 win registers over `sp` (which has only 3 uses).
    var acc = a;
    for (0..4) |_| {
        for ([_]mach.VReg{ h0, h1, tmp, b }) |v| {
            const t = try vf.addVReg(gpa, .gp, 8);
            _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.add2), &.{ .{ .vreg = t, .kind = .def, .constraint = .{ .tied = 1 } }, .{ .vreg = acc, .kind = .use }, .{ .vreg = v, .kind = .use } }, .{});
            acc = t;
        }
    }
    // `tmp` and `b` are now DEAD! Only `h0`, `h1`, and `acc` occupy 3 of 4 GPRs -> 1 GPR is FREE!

    // Back-to-back uses `u1` and `u2` of spilled `sp`: `u1` reloads `sp` into the free GPR,
    // and `u2` hits the reload cache -> MUST pin `u1`'s `load_spill.foldable = false`!
    const u1_def = try vf.addVReg(gpa, .gp, 8);
    const u1_iid = try vf.appendInst(gpa, bb0, @backingInt(MockOp.add2), &.{
        .{ .vreg = u1_def, .kind = .def, .constraint = .{ .tied = 1 } },
        .{ .vreg = acc, .kind = .use },
        .{ .vreg = sp, .kind = .use },
    }, .{});
    const u2_def = try vf.addVReg(gpa, .gp, 8);
    const u2_iid = try vf.appendInst(gpa, bb0, @backingInt(MockOp.add2), &.{
        .{ .vreg = u2_def, .kind = .def, .constraint = .{ .tied = 1 } },
        .{ .vreg = u1_def, .kind = .use },
        .{ .vreg = sp, .kind = .use },
    }, .{});

    // Overwrite all caller-saved regs via a non-call clobbering `divmod` (clears reload cache without call-splitting!).
    const q = try vf.addVReg(gpa, .gp, 8);
    const rem = try vf.addVReg(gpa, .gp, 8);
    _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.divmod), &.{
        .{ .vreg = q, .kind = .def, .constraint = .{ .fixed = r0 } },
        .{ .vreg = rem, .kind = .def, .constraint = .{ .fixed = r1 } },
        .{ .vreg = u2_def, .kind = .use, .constraint = .{ .fixed = r0 } },
        .{ .vreg = h0, .kind = .use, .constraint = .{ .fixed = mach.PhysReg.fromIndex(2) } },
    }, .{ .clobbers_gp = r0.mask() | r1.mask() });

    const s1 = try vf.addVReg(gpa, .gp, 8);
    const s2 = try vf.addVReg(gpa, .gp, 8);
    const s3 = try vf.addVReg(gpa, .gp, 8);
    _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.add2), &.{ .{ .vreg = s1, .kind = .def, .constraint = .{ .tied = 1 } }, .{ .vreg = q, .kind = .use }, .{ .vreg = rem, .kind = .use } }, .{});
    _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.add2), &.{ .{ .vreg = s2, .kind = .def, .constraint = .{ .tied = 1 } }, .{ .vreg = s1, .kind = .use }, .{ .vreg = h0, .kind = .use } }, .{});
    _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.add2), &.{ .{ .vreg = s3, .kind = .def, .constraint = .{ .tied = 1 } }, .{ .vreg = s2, .kind = .use }, .{ .vreg = h1, .kind = .use } }, .{});

    // Single isolated final use `u3` of spilled `sp`: MUST have `foldable == true`!
    const u3_def = try vf.addVReg(gpa, .gp, 8);
    const u3_iid = try vf.appendInst(gpa, bb0, @backingInt(MockOp.add2), &.{
        .{ .vreg = u3_def, .kind = .def, .constraint = .{ .tied = 1 } },
        .{ .vreg = s3, .kind = .use },
        .{ .vreg = sp, .kind = .use },
    }, .{});
    _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.ret_gp), &.{
        .{ .vreg = u3_def, .kind = .use, .constraint = .{ .fixed = r0 } },
    }, .{ .flags = .{ .is_terminator = true, .is_ret = true } });

    var alloc = try regalloc.allocate(gpa, &vf);
    defer alloc.deinit(gpa);

    // 1. No `after_inst` or `edge_edits` `load_spill` may ever be `foldable`.
    for (vf.blocks.items, 0..) |*blk, bi| {
        for (blk.insts.items) |iid| {
            for (alloc.afterInstEdits(iid)) |ed| {
                if (ed == .load_spill) try testing.expect(!ed.load_spill.foldable);
            }
        }
        for (0..blk.succs.items.len) |si| {
            for (alloc.edgeEdits(mach.MBlockId.fromIndex(@intCast(bi)), si)) |ed| {
                if (ed == .load_spill) try testing.expect(!ed.load_spill.foldable);
            }
        }
    }

    // 2. Confirm `sp` spilled, `u2` hit the reload cache (0 loads), `u1`'s reload was pinned
    //    `foldable == false`, and `u3`'s isolated reload is `foldable == true`!
    try testing.expect(alloc.vreg_homes[sp.index()] == .spill);
    var u1_loads: usize = 0;
    for (alloc.beforeInstEdits(u1_iid)) |ed| {
        if (ed == .load_spill) {
            try testing.expect(!ed.load_spill.foldable);
            u1_loads += 1;
        }
    }
    try testing.expectEqual(@as(usize, 1), u1_loads);

    var u2_loads: usize = 0;
    for (alloc.beforeInstEdits(u2_iid)) |ed| {
        if (ed == .load_spill) u2_loads += 1;
    }
    try testing.expectEqual(@as(usize, 0), u2_loads);

    var u3_foldable_loads: usize = 0;
    for (alloc.beforeInstEdits(u3_iid)) |ed| {
        if (ed == .load_spill and ed.load_spill.foldable) u3_foldable_loads += 1;
    }
    try testing.expectEqual(@as(usize, 1), u3_foldable_loads);

    // Exact VM execution check!
    // a=2, b=5, h0=10, h1=11, tmp=12 -> 4*(10+11+12+5) = 152; acc = 2+152 = 154.
    // u1 = 154+99 = 253; u2 = 253+99 = 352; divmod(352, 10) = (35, 2).
    // s1 = 37; s2 = 47; s3 = 58; u3 = 58 + 99 = 157!
    const got = try verifyAndRunAllocated(gpa, &vf, &alloc, &.{ 2, 5 }, &.{});
    try testing.expectEqual(@as(u64, 157), got);
}

test "Regalloc v2: pre-allocation phi/copy affinity bundle coalescing eliminates loop backedge copies" {
    const gpa = testing.allocator;
    const r0 = mach.PhysReg.fromIndex(0);
    const r1 = mach.PhysReg.fromIndex(1);

    // Build a hot loop with a 3-step tied chain (`p_acc -> s1 -> s2 -> s3 -> backedge p_acc`)
    // where `s1` has higher weight (via extra reads) than `p_acc` and `s3`, so `s1` allocates
    // FIRST. With affinity bundle coalescing, `p_acc`, `s1`, `s2`, and `s3` share one affinity
    // group and coalesce onto the SAME physical register -> ZERO `move_reg` edits on the backedge!
    var vf = mach.VFunc.init("ra_v2_affinity_coalesce", mock_x86_target);
    defer vf.deinit(gpa);

    const bb0 = try vf.addBlock(gpa);
    const bb_hdr = try vf.addBlock(gpa);
    const bb_exit = try vf.addBlock(gpa);
    vf.block(bb_hdr).loop_depth = 1;

    const n = try vf.addVReg(gpa, .gp, 8);
    const init_v = try vf.addVReg(gpa, .gp, 8);
    _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.entry_args), &.{
        .{ .vreg = n, .kind = .def, .constraint = .{ .fixed = r0 } },
        .{ .vreg = init_v, .kind = .def, .constraint = .{ .fixed = r1 } },
    }, .{});
    const zero = try vf.addVReg(gpa, .gp, 8);
    const one = try vf.addVReg(gpa, .gp, 8);
    _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.mov_imm), &.{.{ .vreg = zero, .kind = .def }}, .{ .payload = 0 });
    _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.mov_imm), &.{.{ .vreg = one, .kind = .def }}, .{ .payload = 1 });
    _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.jmp), &.{}, .{ .flags = .{ .is_terminator = true } });
    try vf.addEdge(gpa, bb0, bb_hdr, &.{ zero, init_v });

    const i_p = try vf.addBlockParam(gpa, bb_hdr, .gp, 8);
    const acc_p = try vf.addBlockParam(gpa, bb_hdr, .gp, 8);
    const s1 = try vf.addVReg(gpa, .gp, 8);
    const s2 = try vf.addVReg(gpa, .gp, 8);
    const s3 = try vf.addVReg(gpa, .gp, 8);
    const i_next = try vf.addVReg(gpa, .gp, 8);
    const cnd = try vf.addVReg(gpa, .gp, 8);

    _ = try vf.appendInst(gpa, bb_hdr, @backingInt(MockOp.add2), &.{ .{ .vreg = s1, .kind = .def, .constraint = .{ .tied = 1 } }, .{ .vreg = acc_p, .kind = .use }, .{ .vreg = i_p, .kind = .use } }, .{});
    _ = try vf.appendInst(gpa, bb_hdr, @backingInt(MockOp.add2), &.{ .{ .vreg = s2, .kind = .def, .constraint = .{ .tied = 1 } }, .{ .vreg = s1, .kind = .use }, .{ .vreg = one, .kind = .use } }, .{});
    _ = try vf.appendInst(gpa, bb_hdr, @backingInt(MockOp.add2), &.{ .{ .vreg = s3, .kind = .def, .constraint = .{ .tied = 1 } }, .{ .vreg = s2, .kind = .use }, .{ .vreg = one, .kind = .use } }, .{});
    _ = try vf.appendInst(gpa, bb_hdr, @backingInt(MockOp.add2), &.{ .{ .vreg = i_next, .kind = .def, .constraint = .{ .tied = 1 } }, .{ .vreg = i_p, .kind = .use }, .{ .vreg = one, .kind = .use } }, .{});
    _ = try vf.appendInst(gpa, bb_hdr, @backingInt(MockOp.cmp_lt), &.{ .{ .vreg = cnd, .kind = .def }, .{ .vreg = i_next, .kind = .use }, .{ .vreg = n, .kind = .use } }, .{});
    _ = try vf.appendInst(gpa, bb_hdr, @backingInt(MockOp.br_if), &.{.{ .vreg = cnd, .kind = .use }}, .{ .flags = .{ .is_terminator = true } });
    try vf.addEdge(gpa, bb_hdr, bb_hdr, &.{ i_next, s3 });
    try vf.addEdge(gpa, bb_hdr, bb_exit, &.{s3});

    const out = try vf.addBlockParam(gpa, bb_exit, .gp, 8);
    _ = try vf.appendInst(gpa, bb_exit, @backingInt(MockOp.ret_gp), &.{
        .{ .vreg = out, .kind = .use, .constraint = .{ .fixed = r0 } },
    }, .{ .flags = .{ .is_terminator = true, .is_ret = true } });

    var alloc = try regalloc.allocate(gpa, &vf);
    defer alloc.deinit(gpa);

    // `acc_p` and `s3` (and `i_p` and `i_next`) must coalesce onto the same physical registers!
    try testing.expect(alloc.vreg_homes[acc_p.index()].eql(alloc.vreg_homes[s3.index()]));
    try testing.expect(alloc.vreg_homes[i_p.index()].eql(alloc.vreg_homes[i_next.index()]));

    // n=5, init_v=10: sum_{i=0..4} (i + 2) = 2+3+4+5+6 = 20 -> 10 + 20 = 30!
    const got = try verifyAndRunAllocated(gpa, &vf, &alloc, &.{ 5, 10 }, &.{});
    try testing.expectEqual(@as(u64, 30), got);
}

test "Regalloc v2 Neon Round 1 regression: bounded eviction must not evict multi-block remat VReg via split path" {
    const gpa = testing.allocator;
    const r0 = mach.PhysReg.fromIndex(0);
    const r1 = mach.PhysReg.fromIndex(1);

    // 4-GPR mock_x86_target:
    // - `c0, c1, c2` are heavily used across `bb_loop1`, `bb_loop2`, and `bb_loop3` (occupying 3 GPRs
    //   with high local overlap weight in `bb_loop2`, so they are not evictable in `bb_loop2`).
    // - `rm` is a multi-block rematerializable VReg (`is_remat = true`, `prio_weight = weight / 8`)
    //   heavily used in `bb_loop1` (24 uses) and `bb_loop3` (24 uses) -> `prio_weight = 768`,
    //   and 0-use live-through `bb_loop2` (`rm.density` is low because it spans all 3 loops!).
    // - `r_hot` is a short single-block VReg in `bb_loop2` with 3 uses (`prio_weight = 512`,
    //   higher density than `rm`!).
    // Because Step 2 never splits remat VRegs, Step 1.5 MUST NOT evict `rm` via the partial-split
    // cost path (`rec_can_split` must require `remat_insts[rec.vreg] == .none`): `rm` must stay
    // in a physical register (NOT `.remat` across all 3 loops)!
    var vf = mach.VFunc.init("ra_v2_neon_remat_no_split_evict", mock_x86_target);
    defer vf.deinit(gpa);

    const bb0 = try vf.addBlock(gpa);
    const bb_loop1 = try vf.addBlock(gpa);
    const bb_mid1 = try vf.addBlock(gpa);
    const bb_loop2 = try vf.addBlock(gpa);
    const bb_mid2 = try vf.addBlock(gpa);
    const bb_loop3 = try vf.addBlock(gpa);
    const bb_exit = try vf.addBlock(gpa);
    vf.block(bb_loop1).loop_depth = 1;
    vf.block(bb_loop2).loop_depth = 1;
    vf.block(bb_loop3).loop_depth = 1;

    const n = try vf.addVReg(gpa, .gp, 8);
    const seed = try vf.addVReg(gpa, .gp, 8);
    _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.entry_args), &.{
        .{ .vreg = n, .kind = .def, .constraint = .{ .fixed = r0 } },
        .{ .vreg = seed, .kind = .def, .constraint = .{ .fixed = r1 } },
    }, .{});

    var cs: [3]mach.VReg = undefined;
    for (0..3) |i| {
        cs[i] = try vf.addVReg(gpa, .gp, 8);
        const k = try vf.addVReg(gpa, .gp, 8);
        _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.mov_imm), &.{.{ .vreg = k, .kind = .def }}, .{ .payload = @intCast(i + 2) });
        _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.add2), &.{
            .{ .vreg = cs[i], .kind = .def, .constraint = .{ .tied = 1 } },
            .{ .vreg = k, .kind = .use },
            .{ .vreg = seed, .kind = .use },
        }, .{});
    }
    // Rematerializable VReg `rm` (`is_remat = true`)!
    const rm = try vf.addVReg(gpa, .gp, 8);
    _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.mov_imm), &.{.{ .vreg = rm, .kind = .def }}, .{
        .flags = .{ .is_remat = true },
        .payload = 7,
    });
    const zero = try vf.addVReg(gpa, .gp, 8);
    const one = try vf.addVReg(gpa, .gp, 8);
    _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.mov_imm), &.{.{ .vreg = zero, .kind = .def }}, .{ .payload = 0 });
    _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.mov_imm), &.{.{ .vreg = one, .kind = .def }}, .{ .payload = 1 });
    _ = try vf.appendInst(gpa, bb0, @backingInt(MockOp.jmp), &.{}, .{ .flags = .{ .is_terminator = true } });
    try vf.addEdge(gpa, bb0, bb_loop1, &.{ zero, zero });

    // Loop 1: 24 uses of `rm` + 10 uses of each `cs[0..3]`.
    const idx1 = try vf.addBlockParam(gpa, bb_loop1, .gp, 8);
    const a1 = try vf.addBlockParam(gpa, bb_loop1, .gp, 8);
    var cur1 = a1;
    for (0..10) |_| {
        for (cs) |cv| {
            const nxt = try vf.addVReg(gpa, .gp, 8);
            _ = try vf.appendInst(gpa, bb_loop1, @backingInt(MockOp.add2), &.{ .{ .vreg = nxt, .kind = .def, .constraint = .{ .tied = 1 } }, .{ .vreg = cur1, .kind = .use }, .{ .vreg = cv, .kind = .use } }, .{});
            cur1 = nxt;
        }
    }
    for (0..24) |_| {
        const nxt = try vf.addVReg(gpa, .gp, 8);
        _ = try vf.appendInst(gpa, bb_loop1, @backingInt(MockOp.add2), &.{ .{ .vreg = nxt, .kind = .def, .constraint = .{ .tied = 1 } }, .{ .vreg = cur1, .kind = .use }, .{ .vreg = rm, .kind = .use } }, .{});
        cur1 = nxt;
    }
    const i1_next = try vf.addVReg(gpa, .gp, 8);
    const cnd1 = try vf.addVReg(gpa, .gp, 8);
    _ = try vf.appendInst(gpa, bb_loop1, @backingInt(MockOp.add2), &.{ .{ .vreg = i1_next, .kind = .def, .constraint = .{ .tied = 1 } }, .{ .vreg = idx1, .kind = .use }, .{ .vreg = one, .kind = .use } }, .{});
    _ = try vf.appendInst(gpa, bb_loop1, @backingInt(MockOp.cmp_lt), &.{ .{ .vreg = cnd1, .kind = .def }, .{ .vreg = i1_next, .kind = .use }, .{ .vreg = n, .kind = .use } }, .{});
    _ = try vf.appendInst(gpa, bb_loop1, @backingInt(MockOp.br_if), &.{.{ .vreg = cnd1, .kind = .use }}, .{ .flags = .{ .is_terminator = true } });
    try vf.addEdge(gpa, bb_loop1, bb_loop1, &.{ i1_next, cur1 });
    try vf.addEdge(gpa, bb_loop1, bb_mid1, &.{cur1});

    const m1 = try vf.addBlockParam(gpa, bb_mid1, .gp, 8);
    _ = try vf.appendInst(gpa, bb_mid1, @backingInt(MockOp.jmp), &.{}, .{ .flags = .{ .is_terminator = true } });
    try vf.addEdge(gpa, bb_mid1, bb_loop2, &.{ zero, m1 });

    // Loop 2: 0 uses of `rm`! Heavy uses of `cs[0..3]` (6 uses each -> overlap_w >= 768 so cs[0..3]
    // cannot be evicted!) + short high-density `r_hot` (def + 3 uses -> prio_weight = 512 < rm's 768!).
    const idx2 = try vf.addBlockParam(gpa, bb_loop2, .gp, 8);
    const a2 = try vf.addBlockParam(gpa, bb_loop2, .gp, 8);
    var cur2 = a2;
    for (0..6) |_| {
        for (cs) |cv| {
            const nxt = try vf.addVReg(gpa, .gp, 8);
            _ = try vf.appendInst(gpa, bb_loop2, @backingInt(MockOp.add2), &.{ .{ .vreg = nxt, .kind = .def, .constraint = .{ .tied = 1 } }, .{ .vreg = cur2, .kind = .use }, .{ .vreg = cv, .kind = .use } }, .{});
            cur2 = nxt;
        }
    }
    const r_hot = try vf.addVReg(gpa, .gp, 8);
    _ = try vf.appendInst(gpa, bb_loop2, @backingInt(MockOp.add2), &.{
        .{ .vreg = r_hot, .kind = .def, .constraint = .{ .tied = 1 } },
        .{ .vreg = idx2, .kind = .use },
        .{ .vreg = one, .kind = .use },
    }, .{});
    for (0..2) |_| {
        const nxt = try vf.addVReg(gpa, .gp, 8);
        _ = try vf.appendInst(gpa, bb_loop2, @backingInt(MockOp.add2), &.{
            .{ .vreg = nxt, .kind = .def, .constraint = .{ .tied = 1 } },
            .{ .vreg = cur2, .kind = .use },
            .{ .vreg = r_hot, .kind = .use },
        }, .{});
        cur2 = nxt;
    }
    const cnd2 = try vf.addVReg(gpa, .gp, 8);
    _ = try vf.appendInst(gpa, bb_loop2, @backingInt(MockOp.cmp_lt), &.{ .{ .vreg = cnd2, .kind = .def }, .{ .vreg = r_hot, .kind = .use }, .{ .vreg = n, .kind = .use } }, .{});
    _ = try vf.appendInst(gpa, bb_loop2, @backingInt(MockOp.br_if), &.{.{ .vreg = cnd2, .kind = .use }}, .{ .flags = .{ .is_terminator = true } });
    try vf.addEdge(gpa, bb_loop2, bb_loop2, &.{ r_hot, cur2 });
    try vf.addEdge(gpa, bb_loop2, bb_mid2, &.{cur2});

    const m2 = try vf.addBlockParam(gpa, bb_mid2, .gp, 8);
    _ = try vf.appendInst(gpa, bb_mid2, @backingInt(MockOp.jmp), &.{}, .{ .flags = .{ .is_terminator = true } });
    try vf.addEdge(gpa, bb_mid2, bb_loop3, &.{ zero, m2 });

    // Loop 3: 24 uses of `rm` + 10 uses of each `cs[0..3]`.
    const idx3 = try vf.addBlockParam(gpa, bb_loop3, .gp, 8);
    const a3 = try vf.addBlockParam(gpa, bb_loop3, .gp, 8);
    var cur3 = a3;
    for (0..10) |_| {
        for (cs) |cv| {
            const nxt = try vf.addVReg(gpa, .gp, 8);
            _ = try vf.appendInst(gpa, bb_loop3, @backingInt(MockOp.add2), &.{ .{ .vreg = nxt, .kind = .def, .constraint = .{ .tied = 1 } }, .{ .vreg = cur3, .kind = .use }, .{ .vreg = cv, .kind = .use } }, .{});
            cur3 = nxt;
        }
    }
    for (0..24) |_| {
        const nxt = try vf.addVReg(gpa, .gp, 8);
        _ = try vf.appendInst(gpa, bb_loop3, @backingInt(MockOp.add2), &.{ .{ .vreg = nxt, .kind = .def, .constraint = .{ .tied = 1 } }, .{ .vreg = cur3, .kind = .use }, .{ .vreg = rm, .kind = .use } }, .{});
        cur3 = nxt;
    }
    const i3_next = try vf.addVReg(gpa, .gp, 8);
    const cnd3 = try vf.addVReg(gpa, .gp, 8);
    _ = try vf.appendInst(gpa, bb_loop3, @backingInt(MockOp.add2), &.{ .{ .vreg = i3_next, .kind = .def, .constraint = .{ .tied = 1 } }, .{ .vreg = idx3, .kind = .use }, .{ .vreg = one, .kind = .use } }, .{});
    _ = try vf.appendInst(gpa, bb_loop3, @backingInt(MockOp.cmp_lt), &.{ .{ .vreg = cnd3, .kind = .def }, .{ .vreg = i3_next, .kind = .use }, .{ .vreg = n, .kind = .use } }, .{});
    _ = try vf.appendInst(gpa, bb_loop3, @backingInt(MockOp.br_if), &.{.{ .vreg = cnd3, .kind = .use }}, .{ .flags = .{ .is_terminator = true } });
    try vf.addEdge(gpa, bb_loop3, bb_loop3, &.{ i3_next, cur3 });
    try vf.addEdge(gpa, bb_loop3, bb_exit, &.{cur3});

    const out = try vf.addBlockParam(gpa, bb_exit, .gp, 8);
    _ = try vf.appendInst(gpa, bb_exit, @backingInt(MockOp.ret_gp), &.{
        .{ .vreg = out, .kind = .use, .constraint = .{ .fixed = r0 } },
    }, .{ .flags = .{ .is_terminator = true, .is_ret = true } });

    var alloc = try regalloc.allocate(gpa, &vf);
    defer alloc.deinit(gpa);

    // `rm` MUST stay in a physical register (NOT evicted via partial-split cost path into `.remat`!).
    try testing.expect(alloc.vreg_homes[rm.index()] == .reg);

    // n=2, seed=10 -> cs={12,13,14}, sum(cs)=39, rm=7.
    // Loop1: 2 * (10*39 + 24*7) = 2 * (390 + 168) = 1116.
    // Loop2: iter0 (6*39 + 2*1)=236, iter1 (6*39 + 2*2)=238 -> 474.
    // Loop3: 1116 -> total = 2706!
    const got = try verifyAndRunAllocated(gpa, &vf, &alloc, &.{ 2, 10 }, &.{});
    try testing.expectEqual(@as(u64, 2706), got);
}

// ============================================================================
// Core Zest (`-fzest`) SSA Optimization Tests (`zest-3p1`)
// ============================================================================

test "zest-3p1: zest_verified noalias LICM & store-to-load invariance" {
    const gpa = testing.allocator;

    const buildLoop = struct {
        fn build(alloc: std.mem.Allocator, zest_verified: bool) !Func {
            var f = Func.init("zest_noalias_licm", .{ .ptr_bits = 64, .endian = .little });
            errdefer f.deinit(alloc);
            const bb0 = try f.addBlock(alloc);
            const bb_hdr = try f.addBlock(alloc);
            const bb_body = try f.addBlock(alloc);
            const bb_exit = try f.addBlock(alloc);

            const dst_p = try f.addBlockParam(alloc, bb0, .ptr); // param 0: mut_noalias
            const src_p = try f.addBlockParam(alloc, bb0, .ptr); // param 1: const_ro
            const n = try f.addBlockParam(alloc, bb0, .i64); // param 2
            if (zest_verified) {
                f.zest_verified = true;
                f.param_mut_noalias_mask = @as(u64, 1) << 0;
                f.param_const_ro_mask = @as(u64, 1) << 1;
            }

            const c0 = try f.addIconst(alloc, bb0, .i64, 0);
            const c1 = try f.addIconst(alloc, bb0, .i64, 1);
            const c2 = try f.addIconst(alloc, bb0, .i64, 2);
            _ = try f.addJmp(alloc, bb0, bb_hdr, &.{c0});

            const iv = try f.addBlockParam(alloc, bb_hdr, .i64);
            // Loop-invariant load in header prefix (fault-safe to hoist if alias-safe).
            const k = try f.appendInst(alloc, bb_hdr, .load, .i32, .{ .load = .{ .ptr = src_p, .off = 0, .flags = MemFlags.fromAlign(4) } });
            const cond = try f.appendInst(alloc, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = iv, .b = n } });
            _ = try f.addBrIf(alloc, bb_hdr, cond, bb_body, &.{}, bb_exit, &.{});

            const off = try f.appendInst(alloc, bb_body, .shl, .i64, .{ .bin = .{ .a = iv, .b = c2 } });
            const dp = try f.appendInst(alloc, bb_body, .ptr_add, .ptr, .{ .bin = .{ .a = dst_p, .b = off } });
            _ = try f.appendInst(alloc, bb_body, .store, .void, .{ .store = .{ .ptr = dp, .val = k, .off = 0, .flags = MemFlags.fromAlign(4) } });
            const iv_next = try f.appendInst(alloc, bb_body, .add, .i64, .{ .bin = .{ .a = iv, .b = c1 } });
            _ = try f.addJmp(alloc, bb_body, bb_hdr, &.{iv_next});

            _ = try f.addRet(alloc, bb_exit, &.{});
            return f;
        }
    };

    // Plain Zig (`zest_verified = false`): `dst` and `src` may alias, so `load [src]` MUST NOT hoist.
    {
        var f = try buildLoop.build(gpa, false);
        defer f.deinit(gpa);
        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        const st = try licm.run(gpa, &f, &cfg);
        try verify_mod.verify(gpa, &f);
        try testing.expectEqual(@as(u32, 0), st.loads_hoisted);
    }

    // Core Zest (`zest_verified = true`): `dst` (mut_noalias) and `src` (const_ro) are disjoint -> hoists!
    {
        var f = try buildLoop.build(gpa, true);
        defer f.deinit(gpa);
        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        const st = try licm.run(gpa, &f, &cfg);
        try verify_mod.verify(gpa, &f);
        try testing.expect(st.loads_hoisted >= 1);
    }
}

test "zest-3p1: zest_verified const_ro load forwarding & LICM across calls" {
    const gpa = testing.allocator;

    // 1. Straight-line cross-call load forwarding: `a = load [cfg]; call bar(); b = load [cfg]; return a + b`.
    const buildCrossCallFwd = struct {
        fn build(alloc: std.mem.Allocator, zest_verified: bool) !Func {
            var f = Func.init("zest_const_ro_call_fwd", .{ .ptr_bits = 64, .endian = .little });
            errdefer f.deinit(alloc);
            try f.addRetType(alloc, .i32);
            const bb0 = try f.addBlock(alloc);
            const cfg_p = try f.addBlockParam(alloc, bb0, .ptr);
            if (zest_verified) {
                f.zest_verified = true;
                f.param_const_ro_mask = @as(u64, 1) << 0;
            }
            const a = try f.appendInst(alloc, bb0, .load, .i32, .{ .load = .{ .ptr = cfg_p, .off = 0, .flags = MemFlags.fromAlign(4) } });
            _ = try f.addCall(alloc, bb0, .void, .nav, 42, 0, &.{});
            const b = try f.appendInst(alloc, bb0, .load, .i32, .{ .load = .{ .ptr = cfg_p, .off = 0, .flags = MemFlags.fromAlign(4) } });
            const sum = try f.appendInst(alloc, bb0, .add, .i32, .{ .bin = .{ .a = a, .b = b } });
            _ = try f.addRet(alloc, bb0, &.{sum});
            return f;
        }
    };

    {
        var f = try buildCrossCallFwd.build(gpa, false);
        defer f.deinit(gpa);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        const st = try licm.run(gpa, &f, &cfg);
        try verify_mod.verify(gpa, &f);
        try testing.expectEqual(@as(u32, 0), st.loads_forwarded);
    }
    {
        var f = try buildCrossCallFwd.build(gpa, true);
        defer f.deinit(gpa);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        const st = try licm.run(gpa, &f, &cfg);
        try verify_mod.verify(gpa, &f);
        try testing.expect(st.loads_forwarded >= 1);
    }

    // 2. Loop-invariant `const_ro` load hoisting across a call in the loop body.
    const buildCrossCallLicm = struct {
        fn build(alloc: std.mem.Allocator, zest_verified: bool) !Func {
            var f = Func.init("zest_const_ro_call_licm", .{ .ptr_bits = 64, .endian = .little });
            errdefer f.deinit(alloc);
            try f.addRetType(alloc, .i64);
            const bb0 = try f.addBlock(alloc);
            const bb_hdr = try f.addBlock(alloc);
            const bb_body = try f.addBlock(alloc);
            const bb_exit = try f.addBlock(alloc);

            const cfg_p = try f.addBlockParam(alloc, bb0, .ptr);
            const n = try f.addBlockParam(alloc, bb0, .i64);
            if (zest_verified) {
                f.zest_verified = true;
                f.param_const_ro_mask = @as(u64, 1) << 0;
            }
            const c0 = try f.addIconst(alloc, bb0, .i64, 0);
            const c1 = try f.addIconst(alloc, bb0, .i64, 1);
            _ = try f.addJmp(alloc, bb0, bb_hdr, &.{ c0, c0 });

            const iv = try f.addBlockParam(alloc, bb_hdr, .i64);
            const acc = try f.addBlockParam(alloc, bb_hdr, .i64);
            const scale = try f.appendInst(alloc, bb_hdr, .load, .i64, .{ .load = .{ .ptr = cfg_p, .off = 0, .flags = MemFlags.fromAlign(8) } });
            const cond = try f.appendInst(alloc, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = iv, .b = n } });
            _ = try f.addBrIf(alloc, bb_hdr, cond, bb_body, &.{}, bb_exit, &.{acc});

            _ = try f.addCall(alloc, bb_body, .void, .nav, 99, 0, &.{});
            const next_acc = try f.appendInst(alloc, bb_body, .add, .i64, .{ .bin = .{ .a = acc, .b = scale } });
            const next_iv = try f.appendInst(alloc, bb_body, .add, .i64, .{ .bin = .{ .a = iv, .b = c1 } });
            _ = try f.addJmp(alloc, bb_body, bb_hdr, &.{ next_iv, next_acc });

            const out = try f.addBlockParam(alloc, bb_exit, .i64);
            _ = try f.addRet(alloc, bb_exit, &.{out});
            return f;
        }
    };

    {
        var f = try buildCrossCallLicm.build(gpa, false);
        defer f.deinit(gpa);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        const st = try licm.run(gpa, &f, &cfg);
        try verify_mod.verify(gpa, &f);
        try testing.expectEqual(@as(u32, 0), st.loads_hoisted);
    }
    {
        var f = try buildCrossCallLicm.build(gpa, true);
        defer f.deinit(gpa);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        const st = try licm.run(gpa, &f, &cfg);
        try verify_mod.verify(gpa, &f);
        try testing.expect(st.loads_hoisted >= 1);
    }
}

test "zest-3p1: per-call nocapture on local stack slot invalidates own call but not unrelated call" {
    const gpa = testing.allocator;

    var f = Func.init("zest_nocapture_slot_per_call", .{ .ptr_bits = 64, .endian = .little });
    defer f.deinit(gpa);
    f.zest_verified = true;
    try f.addRetType(gpa, .i64);

    const slot = try f.addSlot(gpa, .{ .size = 8, .alignment = 8 });
    const bb0 = try f.addBlock(gpa);
    const sp = try f.appendInst(gpa, bb0, .stack_addr, .ptr, .{ .slot_off = .{ .slot = slot, .off = 0 } });
    const c10 = try f.addIconst(gpa, bb0, .i64, 10);
    _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = sp, .val = c10, .off = 0, .flags = MemFlags.fromAlign(8) } });

    // `foo(&x)` with `nocapture_mask = 1`: does NOT capture `x`, but MAY mutate `x`!
    const call_foo = try f.addCall(gpa, bb0, .void, .nav, 10, 0, &.{sp});
    f.instPtr(call_foo).data.call.nocapture_mask = 1;

    // `v1 = load [sp]`: MUST NOT forward `c10` across `foo(&x)`!
    const v1 = try f.appendInst(gpa, bb0, .load, .i64, .{ .load = .{ .ptr = sp, .off = 0, .flags = MemFlags.fromAlign(8) } });

    // `bar()` does NOT take `sp`, and `slot` was NOT captured -> MUST NOT clobber `v1`!
    _ = try f.addCall(gpa, bb0, .void, .nav, 20, 0, &.{});

    // `v2 = load [sp]`: MUST forward `v1` across `bar()`!
    const v2 = try f.appendInst(gpa, bb0, .load, .i64, .{ .load = .{ .ptr = sp, .off = 0, .flags = MemFlags.fromAlign(8) } });
    const sum = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = v1, .b = v2 } });
    _ = try f.addRet(gpa, bb0, &.{sum});

    try verify_mod.verify(gpa, &f);
    var cfg = try Cfg.compute(gpa, &f);
    defer cfg.deinit(gpa);
    const st = try licm.run(gpa, &f, &cfg);
    try verify_mod.verify(gpa, &f);

    // Exactly 1 load forwarded (`v2 -> v1`), while `v1` MUST remain live (not replaced by `c10`)!
    try testing.expectEqual(@as(u32, 1), st.loads_forwarded);
    try testing.expectEqual(bb0, f.instConst(v1).block);
    try testing.expectEqual(ir.BlockId.none, f.instConst(v2).block);
    try testing.expectEqual(v1, f.instConst(sum).data.bin.a);
    try testing.expectEqual(v1, f.instConst(sum).data.bin.b);
}

test "zest-3p1: vec_loop elides runtime overlap guard for zest_verified disjoint params" {
    const gpa = testing.allocator;
    const vc: vec_loop.VecConfig = .{
        .vec_bytes = 32,
        .unroll_factor = 4,
        .has_int_mul_i16 = true,
        .has_int_mul_i32 = true,
        .has_float_vec = true,
    };

    const buildAddMap = struct {
        fn build(alloc: std.mem.Allocator, zest_verified: bool) !Func {
            var f = Func.init("zest_vec_add_map", .{ .ptr_bits = 64, .endian = .little });
            errdefer f.deinit(alloc);
            const bb0 = try f.addBlock(alloc);
            const bb_hdr = try f.addBlock(alloc);
            const bb_body = try f.addBlock(alloc);
            const bb_exit = try f.addBlock(alloc);

            const dst_p = try f.addBlockParam(alloc, bb0, .ptr); // 0: mut_noalias
            const a_p = try f.addBlockParam(alloc, bb0, .ptr); // 1: const_ro
            const b_p = try f.addBlockParam(alloc, bb0, .ptr); // 2: const_ro
            const lim = try f.addBlockParam(alloc, bb0, .i64); // 3
            if (zest_verified) {
                f.zest_verified = true;
                f.param_mut_noalias_mask = @as(u64, 1) << 0;
                f.param_const_ro_mask = (@as(u64, 1) << 1) | (@as(u64, 1) << 2);
            }
            const c0 = try f.addIconst(alloc, bb0, .i64, 0);
            const c1 = try f.addIconst(alloc, bb0, .i64, 1);
            const c2 = try f.addIconst(alloc, bb0, .i64, 2);
            _ = try f.addJmp(alloc, bb0, bb_hdr, &.{c0});

            const iv = try f.addBlockParam(alloc, bb_hdr, .i64);
            const cond = try f.appendInst(alloc, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = iv, .b = lim } });
            _ = try f.addBrIf(alloc, bb_hdr, cond, bb_body, &.{}, bb_exit, &.{});

            const off = try f.appendInst(alloc, bb_body, .shl, .i64, .{ .bin = .{ .a = iv, .b = c2 } });
            const ap = try f.appendInst(alloc, bb_body, .ptr_add, .ptr, .{ .bin = .{ .a = a_p, .b = off } });
            const bp = try f.appendInst(alloc, bb_body, .ptr_add, .ptr, .{ .bin = .{ .a = b_p, .b = off } });
            const dp = try f.appendInst(alloc, bb_body, .ptr_add, .ptr, .{ .bin = .{ .a = dst_p, .b = off } });
            const va = try f.appendInst(alloc, bb_body, .load, .i32, .{ .load = .{ .ptr = ap, .off = 0, .flags = MemFlags.fromAlign(4) } });
            const vb = try f.appendInst(alloc, bb_body, .load, .i32, .{ .load = .{ .ptr = bp, .off = 0, .flags = MemFlags.fromAlign(4) } });
            const sum = try f.appendInst(alloc, bb_body, .add, .i32, .{ .bin = .{ .a = va, .b = vb } });
            _ = try f.appendInst(alloc, bb_body, .store, .void, .{ .store = .{ .ptr = dp, .val = sum, .off = 0, .flags = MemFlags.fromAlign(4) } });
            const iv_next = try f.appendInst(alloc, bb_body, .add, .i64, .{ .bin = .{ .a = iv, .b = c1 } });
            _ = try f.addJmp(alloc, bb_body, bb_hdr, &.{iv_next});

            _ = try f.addRet(alloc, bb_exit, &.{});
            return f;
        }

        fn countPtrToInt(func: *const Func) u32 {
            var n: u32 = 0;
            for (func.blocks.items) |*blk| {
                for (blk.insts.items) |iid| {
                    if (func.instConst(iid).op == .ptr_to_int) n += 1;
                }
            }
            return n;
        }
    };

    // Plain Zig (`zest_verified = false`): MUST emit runtime overlap checks (`ptr_to_int` for dst, a, b).
    {
        var f = try buildAddMap.build(gpa, false);
        defer f.deinit(gpa);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        const st = try vec_loop.run(gpa, &f, &cfg, vc);
        try verify_mod.verify(gpa, &f);
        try testing.expectEqual(@as(u32, 1), st.maps_vectorized);
        try testing.expect(buildAddMap.countPtrToInt(&f) >= 3);
    }

    // Core Zest (`zest_verified = true`): ZERO runtime overlap checks, bit-exact results!
    {
        var orig = try buildAddMap.build(gpa, true);
        defer orig.deinit(gpa);
        var opt = try buildAddMap.build(gpa, true);
        defer opt.deinit(gpa);
        var cfg = try Cfg.compute(gpa, &opt);
        defer cfg.deinit(gpa);
        const st = try vec_loop.run(gpa, &opt, &cfg, vc);
        try verify_mod.verify(gpa, &opt);
        try testing.expectEqual(@as(u32, 1), st.maps_vectorized);
        try testing.expectEqual(@as(u32, 0), buildAddMap.countPtrToInt(&opt));

        var mem_a: [1024]u8 = undefined;
        var mem_b: [1024]u8 = undefined;
        var len: u64 = 0;
        while (len <= 35) : (len += 1) {
            for (&mem_a, 0..) |*x, i| x.* = @truncate(i *% 19 +% 3);
            mem_b = mem_a;
            _ = evalVecSsa(&orig, &mem_a, &.{ 512, 64, 256, len });
            _ = evalVecSsa(&opt, &mem_b, &.{ 512, 64, 256, len });
            try testing.expectEqualSlices(u8, &mem_a, &mem_b);
        }
    }
}

test "zest-3p1: DSE eliminates dead trailing store to uncaptured local slot before ret" {
    const gpa = testing.allocator;

    // 1. Uncaptured local slot store right before `ret` -> eliminated!
    {
        var f = Func.init("zest_dse_before_ret", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        f.zest_verified = true;
        try f.addRetType(gpa, .i64);

        const slot = try f.addSlot(gpa, .{ .size = 8, .alignment = 8 });
        const bb0 = try f.addBlock(gpa);
        const sp = try f.appendInst(gpa, bb0, .stack_addr, .ptr, .{ .slot_off = .{ .slot = slot, .off = 0 } });
        const c42 = try f.addIconst(gpa, bb0, .i64, 42);
        const st_id = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = sp, .val = c42, .off = 0, .flags = MemFlags.fromAlign(8) } });
        _ = try f.addRet(gpa, bb0, &.{c42});

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        const st = try licm.run(gpa, &f, &cfg);
        try verify_mod.verify(gpa, &f);
        try testing.expectEqual(@as(u32, 1), st.dead_stores_removed);
        try testing.expectEqual(ir.BlockId.none, f.instConst(st_id).block);
    }

    // 2. Negative: `is_arg_area` slot or volatile store MUST NOT be eliminated before `ret`!
    {
        var f = Func.init("zest_dse_before_ret_neg", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        f.zest_verified = true;

        const s_arg = try f.addSlot(gpa, .{ .size = 8, .alignment = 8, .is_arg_area = true });
        const s_vol = try f.addSlot(gpa, .{ .size = 8, .alignment = 8 });
        const bb0 = try f.addBlock(gpa);
        const p_arg = try f.appendInst(gpa, bb0, .stack_addr, .ptr, .{ .slot_off = .{ .slot = s_arg, .off = 0 } });
        const p_vol = try f.appendInst(gpa, bb0, .stack_addr, .ptr, .{ .slot_off = .{ .slot = s_vol, .off = 0 } });
        const c7 = try f.addIconst(gpa, bb0, .i64, 7);
        var vflags = MemFlags.fromAlign(8);
        vflags.is_volatile = true;
        const st1 = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = p_arg, .val = c7, .off = 0, .flags = MemFlags.fromAlign(8) } });
        const st2 = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = p_vol, .val = c7, .off = 0, .flags = vflags } });
        _ = try f.addRet(gpa, bb0, &.{});

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        const st = try licm.run(gpa, &f, &cfg);
        try verify_mod.verify(gpa, &f);
        try testing.expectEqual(@as(u32, 0), st.dead_stores_removed);
        try testing.expectEqual(bb0, f.instConst(st1).block);
        try testing.expectEqual(bb0, f.instConst(st2).block);
    }
}

test "zest-3p1 negative safety: const_ro alias, atomic/volatile barriers, self-store, plain Zig" {
    const gpa = testing.allocator;

    // 1. Two `const_ro` params `a` & `b` CAN alias each other; `mut_noalias` `dst` CAN alias itself
    //    at unknown offsets (`dst[i]` vs `dst[j]`); non-`const_ro` param `raw` MAY be clobbered by
    //    an unknown store; atomic/volatile loads on `const_ro` MUST NOT be forwarded or hoisted.
    {
        var f = Func.init("zest_neg_aa", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        f.zest_verified = true;
        try f.addRetType(gpa, .i32);

        const bb0 = try f.addBlock(gpa);
        const a_p = try f.addBlockParam(gpa, bb0, .ptr); // 0: const_ro
        const b_p = try f.addBlockParam(gpa, bb0, .ptr); // 1: const_ro
        const dst_p = try f.addBlockParam(gpa, bb0, .ptr); // 2: mut_noalias
        const raw_p = try f.addBlockParam(gpa, bb0, .ptr); // 3: unmarked (e.g. *const AtomicBox)
        const idx = try f.addBlockParam(gpa, bb0, .i64); // 4
        f.param_const_ro_mask = (@as(u64, 1) << 0) | (@as(u64, 1) << 1);
        f.param_mut_noalias_mask = @as(u64, 1) << 2;

        const unk = try f.appendInst(gpa, bb0, .load, .ptr, .{ .load = .{ .ptr = raw_p, .off = 0, .flags = MemFlags.fromAlign(8) } });
        const dst_i = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = dst_p, .b = idx } });
        const dst_j = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = dst_p, .b = idx } });
        var aflags = MemFlags.fromAlign(4);
        aflags.is_atomic = true;
        const ld1 = try f.appendInst(gpa, bb0, .load, .i32, .{ .load = .{ .ptr = a_p, .off = 0, .flags = aflags } });
        _ = try f.addCall(gpa, bb0, .void, .nav, 1, 0, &.{});
        const ld2 = try f.appendInst(gpa, bb0, .load, .i32, .{ .load = .{ .ptr = a_p, .off = 0, .flags = aflags } });
        const sum = try f.appendInst(gpa, bb0, .add, .i32, .{ .bin = .{ .a = ld1, .b = ld2 } });
        _ = try f.addRet(gpa, bb0, &.{sum});

        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var aa = try licm.AliasCtx.compute(gpa, &f, &cfg);
        defer aa.deinit(gpa);

        // Two const_ro params MAY alias each other!
        try testing.expect(aa.mayAlias(a_p, 0, 4, b_p, 0, 4));
        // const_ro vs unknown ptr MAY alias symmetrically!
        try testing.expect(aa.mayAlias(a_p, 0, 4, unk, 0, 4));
        // Unmarked param (`*const AtomicBox`) MUST be clobbered by unknown store!
        try testing.expect(aa.mayStoreClobber(unk, 0, 4, raw_p, 0, 4, MemFlags.fromAlign(4)));
        // Atomic load on `const_ro` MUST NOT be treated as store/call-clobber-free!
        try testing.expect(aa.mayStoreClobber(dst_p, 0, 4, a_p, 0, 4, aflags));
        // `mut_noalias` vs itself at unknown offset MAY alias!
        try testing.expect(aa.mayAlias(dst_i, 0, 4, dst_j, 0, 4));
        // `mut_noalias` vs distinct `const_ro` or `raw_p` is strictly disjoint!
        try testing.expect(!aa.mayAlias(dst_p, 0, 4, a_p, 0, 4));
        try testing.expect(!aa.mayAlias(dst_p, 0, 4, raw_p, 0, 4));

        // Atomic loads on `const_ro` across call MUST NOT forward!
        const st = try licm.run(gpa, &f, &cfg);
        try testing.expectEqual(@as(u32, 0), st.loads_forwarded);
    }

    // 2. Same-base shifted `vec_loop` (`dst[i] = dst[i + 1] + 1`) MUST KEEP runtime overlap check
    //    even when `dst` is `mut_noalias` in a `zest_verified` function!
    {
        var f = Func.init("zest_vec_self_shift", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        f.zest_verified = true;
        const bb0 = try f.addBlock(gpa);
        const bb_hdr = try f.addBlock(gpa);
        const bb_body = try f.addBlock(gpa);
        const bb_exit = try f.addBlock(gpa);

        const dst_p = try f.addBlockParam(gpa, bb0, .ptr);
        const lim = try f.addBlockParam(gpa, bb0, .i64);
        f.param_mut_noalias_mask = @as(u64, 1) << 0;
        const c0 = try f.addIconst(gpa, bb0, .i64, 0);
        const c1 = try f.addIconst(gpa, bb0, .i64, 1);
        const c2 = try f.addIconst(gpa, bb0, .i64, 2);
        const c1_32 = try f.addIconst(gpa, bb0, .i32, 1);
        _ = try f.addJmp(gpa, bb0, bb_hdr, &.{c0});

        const iv = try f.addBlockParam(gpa, bb_hdr, .i64);
        const cond = try f.appendInst(gpa, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = iv, .b = lim } });
        _ = try f.addBrIf(gpa, bb_hdr, cond, bb_body, &.{}, bb_exit, &.{});

        const off = try f.appendInst(gpa, bb_body, .shl, .i64, .{ .bin = .{ .a = iv, .b = c2 } });
        const dp = try f.appendInst(gpa, bb_body, .ptr_add, .ptr, .{ .bin = .{ .a = dst_p, .b = off } });
        const v_next = try f.appendInst(gpa, bb_body, .load, .i32, .{ .load = .{ .ptr = dp, .off = 4, .flags = MemFlags.fromAlign(4) } });
        const v_inc = try f.appendInst(gpa, bb_body, .add, .i32, .{ .bin = .{ .a = v_next, .b = c1_32 } });
        _ = try f.appendInst(gpa, bb_body, .store, .void, .{ .store = .{ .ptr = dp, .val = v_inc, .off = 0, .flags = MemFlags.fromAlign(4) } });
        const iv_next = try f.appendInst(gpa, bb_body, .add, .i64, .{ .bin = .{ .a = iv, .b = c1 } });
        _ = try f.addJmp(gpa, bb_body, bb_hdr, &.{iv_next});
        _ = try f.addRet(gpa, bb_exit, &.{});

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        const vc: vec_loop.VecConfig = .{ .vec_bytes = 16, .unroll_factor = 1, .has_int_mul_i16 = true, .has_int_mul_i32 = true, .has_float_vec = true };
        const st = try vec_loop.run(gpa, &f, &cfg, vc);
        try verify_mod.verify(gpa, &f);
        try testing.expectEqual(@as(u32, 1), st.maps_vectorized);
        var p2i: u32 = 0;
        for (f.blocks.items) |*blk| {
            for (blk.insts.items) |iid| {
                if (f.instConst(iid).op == .ptr_to_int) p2i += 1;
            }
        }
        try testing.expect(p2i >= 2);
    }

    // 3. Verifier rejects overlapping or non-zest-verified masks!
    {
        var f = Func.init("zest_bad_meta", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        _ = try f.addBlockParam(gpa, bb0, .ptr);
        _ = try f.addRet(gpa, bb0, &.{});

        f.zest_verified = false;
        f.param_const_ro_mask = 1;
        try testing.expectError(error.InvalidZestMetadata, verify_mod.verify(gpa, &f));

        f.zest_verified = true;
        f.param_mut_noalias_mask = 1;
        try testing.expectError(error.InvalidZestMetadata, verify_mod.verify(gpa, &f));

        // Non-zero `align_log2` with zero `bytes` is malformed `param_deref` metadata!
        f.param_mut_noalias_mask = 0;
        f.param_const_ro_mask = 0;
        f.param_deref[0] = .{ .bytes = 0, .align_log2 = 3 };
        try testing.expectError(error.InvalidZestMetadata, verify_mod.verify(gpa, &f));
    }

    // 3b. `AliasCtx.mayCallClobber` MUST fail closed (`true`) when a call argument has an
    //     `InstId` beyond `aa.origins.len` (e.g. a newly appended inst after `AliasCtx.compute`).
    {
        var f = Func.init("zest_may_call_clobber_oob_arg", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        f.zest_verified = true;
        try f.addRetType(gpa, .i64);

        const slot = try f.addSlot(gpa, .{ .size = 8, .alignment = 8 });
        const bb0 = try f.addBlock(gpa);
        const sp = try f.appendInst(gpa, bb0, .stack_addr, .ptr, .{ .slot_off = .{ .slot = slot, .off = 0 } });
        const v = try f.appendInst(gpa, bb0, .load, .i64, .{ .load = .{ .ptr = sp, .off = 0, .flags = MemFlags.fromAlign(8) } });
        _ = try f.addRet(gpa, bb0, &.{v});

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var aa = try licm.AliasCtx.compute(gpa, &f, &cfg);
        defer aa.deinit(gpa);

        // Append a new pointer inst & call AFTER `AliasCtx.compute` so `new_arg.index() >= aa.origins.len`.
        const new_arg = try f.appendInst(gpa, bb0, .stack_addr, .ptr, .{ .slot_off = .{ .slot = slot, .off = 0 } });
        const call_id = try f.addCall(gpa, bb0, .void, .nav, 77, 0, &.{new_arg});
        try testing.expect(new_arg.index() >= aa.origins.len);
        try testing.expect(aa.mayCallClobber(&f, f.instConst(call_id), sp, 0, 8, MemFlags.fromAlign(8)));
    }

    // 4. `param_deref` fault-safe hoisting from 0-trip loop body:
    //    in-bounds aligned load on `*const Config` hoists across a call;
    //    out-of-bounds offset, over-aligned load, or slice (`param_deref = 0`) MUST NOT hoist!
    {
        const runBodyHoist = struct {
            fn go(alloc: std.mem.Allocator, deref: ir.ParamDerefInfo, load_off: i32, load_align: u32) !u32 {
                var f = Func.init("zest_param_deref_body", .{ .ptr_bits = 64, .endian = .little });
                defer f.deinit(alloc);
                f.zest_verified = true;
                f.param_const_ro_mask = 1;
                f.param_deref[0] = deref;
                try f.addRetType(alloc, .i64);

                const bb0 = try f.addBlock(alloc);
                const bb_hdr = try f.addBlock(alloc);
                const bb_body = try f.addBlock(alloc);
                const bb_exit = try f.addBlock(alloc);

                const cfg_p = try f.addBlockParam(alloc, bb0, .ptr);
                const n = try f.addBlockParam(alloc, bb0, .i64);
                const c0 = try f.addIconst(alloc, bb0, .i64, 0);
                const c1 = try f.addIconst(alloc, bb0, .i64, 1);
                _ = try f.addJmp(alloc, bb0, bb_hdr, &.{ c0, c0 });

                const iv = try f.addBlockParam(alloc, bb_hdr, .i64);
                const acc = try f.addBlockParam(alloc, bb_hdr, .i64);
                const cond = try f.appendInst(alloc, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = iv, .b = n } });
                _ = try f.addBrIf(alloc, bb_hdr, cond, bb_body, &.{}, bb_exit, &.{acc});

                const v = try f.appendInst(alloc, bb_body, .load, .i64, .{
                    .load = .{ .ptr = cfg_p, .off = load_off, .flags = MemFlags.fromAlign(load_align) },
                });
                _ = try f.addCall(alloc, bb_body, .void, .nav, 7, 0, &.{});
                const next_acc = try f.appendInst(alloc, bb_body, .add, .i64, .{ .bin = .{ .a = acc, .b = v } });
                const next_iv = try f.appendInst(alloc, bb_body, .add, .i64, .{ .bin = .{ .a = iv, .b = c1 } });
                _ = try f.addJmp(alloc, bb_body, bb_hdr, &.{ next_iv, next_acc });

                const out = try f.addBlockParam(alloc, bb_exit, .i64);
                _ = try f.addRet(alloc, bb_exit, &.{out});

                try verify_mod.verify(alloc, &f);
                var cfg = try Cfg.compute(alloc, &f);
                defer cfg.deinit(alloc);
                const st = try licm.run(alloc, &f, &cfg);
                try verify_mod.verify(alloc, &f);
                return st.loads_hoisted;
            }
        };

        // Valid `*const Config` (24B, align 8), load at +8 align 8 -> hoists!
        try testing.expectEqual(@as(u32, 1), try runBodyHoist.go(gpa, .{ .bytes = 24, .align_log2 = 3 }, 8, 8));
        // Slice (`bytes = 0`): 0-trip loop might have dangling ptr -> MUST NOT hoist!
        try testing.expectEqual(@as(u32, 0), try runBodyHoist.go(gpa, .{}, 0, 8));
        // Out-of-bounds offset (+20 + 8 = 28 > 24) -> MUST NOT hoist!
        try testing.expectEqual(@as(u32, 0), try runBodyHoist.go(gpa, .{ .bytes = 24, .align_log2 = 3 }, 20, 4));
        // Over-aligned load (align 16 > ptr align 8) -> MUST NOT hoist!
        try testing.expectEqual(@as(u32, 0), try runBodyHoist.go(gpa, .{ .bytes = 24, .align_log2 = 3 }, 0, 16));
    }
}

test "zest-ok9: LICM treats .uav sym_addr as read-only even without zest_verified" {
    const gpa = testing.allocator;
    var f = Func.init("uav_ro_hoist", .{});
    defer f.deinit(gpa);
    try f.addRetType(gpa, .i32);

    const uav_id = try f.addUav(gpa, 42, 99);
    const bb0 = try f.addBlock(gpa);
    const bb_hdr = try f.addBlock(gpa);
    const bb_body = try f.addBlock(gpa);
    const bb_exit = try f.addBlock(gpa);

    const dst = try f.addBlockParam(gpa, bb0, .ptr);
    const n = try f.addBlockParam(gpa, bb0, .i64);
    const c0 = try f.addIconst(gpa, bb0, .i64, 0);
    const c1 = try f.addIconst(gpa, bb0, .i64, 1);
    const c0_32 = try f.addIconst(gpa, bb0, .i32, 0);
    _ = try f.addJmp(gpa, bb0, bb_hdr, &.{ c0, c0_32 });

    const iv = try f.addBlockParam(gpa, bb_hdr, .i64);
    const acc = try f.addBlockParam(gpa, bb_hdr, .i32);
    // Load from UAV in header (guaranteed to execute) despite a store + call in body!
    const uav_p = try f.appendInst(gpa, bb_hdr, .sym_addr, .ptr, .{ .sym = .{ .kind = .uav, .id = uav_id } });
    const k = try f.appendInst(gpa, bb_hdr, .load, .i32, .{
        .load = .{ .ptr = uav_p, .off = 0, .flags = MemFlags.fromAlign(4) },
    });
    const cond = try f.appendInst(gpa, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = iv, .b = n } });
    _ = try f.addBrIf(gpa, bb_hdr, cond, bb_body, &.{}, bb_exit, &.{acc});

    const next_acc = try f.appendInst(gpa, bb_body, .add, .i32, .{ .bin = .{ .a = acc, .b = k } });
    _ = try f.appendInst(gpa, bb_body, .store, .void, .{
        .store = .{ .ptr = dst, .val = next_acc, .off = 0, .flags = MemFlags.fromAlign(4) },
    });
    _ = try f.addCall(gpa, bb_body, .void, .nav, 7, 0, &.{});
    const next_iv = try f.appendInst(gpa, bb_body, .add, .i64, .{ .bin = .{ .a = iv, .b = c1 } });
    _ = try f.addJmp(gpa, bb_body, bb_hdr, &.{ next_iv, next_acc });

    const out = try f.addBlockParam(gpa, bb_exit, .i32);
    _ = try f.addRet(gpa, bb_exit, &.{out});

    try verify_mod.verify(gpa, &f);
    var cfg = try Cfg.compute(gpa, &f);
    defer cfg.deinit(gpa);
    const st = try licm.run(gpa, &f, &cfg);
    try verify_mod.verify(gpa, &f);

    try testing.expectEqual(@as(u32, 1), st.loads_hoisted);
}

test "zest-ok9: GVN folds exact IEEE-754 fmul(x, 2.0) to fadd(x, x) for f32 and f64" {
    const gpa = testing.allocator;
    inline for (.{ ir.ScalarType.f32, ir.ScalarType.f64 }) |fty| {
        var f = Func.init("fmul_two", .{});
        defer f.deinit(gpa);
        try f.addRetType(gpa, fty);
        const bb0 = try f.addBlock(gpa);
        const x = try f.addBlockParam(gpa, bb0, fty);
        const two_bits: u64 = if (fty == .f32) @as(u32, @bitCast(@as(f32, 2.0))) else @bitCast(@as(f64, 2.0));
        const c2 = try f.addFconst(gpa, bb0, fty, two_bits);
        const m = try f.appendInst(gpa, bb0, .fmul, fty, .{ .bin = .{ .a = c2, .b = x } });
        _ = try f.addRet(gpa, bb0, &.{m});

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        const st = try gvn.run(gpa, &f, &cfg);
        try verify_mod.verify(gpa, &f);

        try testing.expect(st.insts_simplified >= 1);
        var saw_fadd = false;
        var saw_fmul = false;
        for (f.blockConst(bb0).insts.items) |iid| {
            const inst = f.instConst(iid);
            if (inst.op == .fadd and inst.data.bin.a == x and inst.data.bin.b == x) saw_fadd = true;
            if (inst.op == .fmul) saw_fmul = true;
        }
        try testing.expect(saw_fadd);
        try testing.expect(!saw_fmul);
    }
}

test "zest-ok9: vec_loop SLP lane-parallel 4-way f64 dot product is 100% IEEE-754 bit-exact on v256 and v128" {
    const gpa = testing.allocator;

    const buildDot4 = struct {
        fn build(alloc: std.mem.Allocator) !Func {
            var f = Func.init("dot4_f64", .{});
            errdefer f.deinit(alloc);
            try f.addRetType(alloc, .f64);

            const bb0 = try f.addBlock(alloc);
            const bb_hdr = try f.addBlock(alloc);
            const bb_body = try f.addBlock(alloc);
            const bb_exit = try f.addBlock(alloc);

            const a_ptr = try f.addBlockParam(alloc, bb0, .ptr);
            const b_ptr = try f.addBlockParam(alloc, bb0, .ptr);
            const n = try f.addBlockParam(alloc, bb0, .i64);
            const c0 = try f.addIconst(alloc, bb0, .i64, 0);
            const c1 = try f.addIconst(alloc, bb0, .i64, 1);
            const c2 = try f.addIconst(alloc, bb0, .i64, 2);
            const c3 = try f.addIconst(alloc, bb0, .i64, 3);
            const c4 = try f.addIconst(alloc, bb0, .i64, 4);
            const csh3 = try f.addIconst(alloc, bb0, .i64, 3);
            const f0 = try f.addFconst(alloc, bb0, .f64, 0);
            _ = try f.addJmp(alloc, bb0, bb_hdr, &.{ c0, f0, f0, f0, f0 });

            const iv = try f.addBlockParam(alloc, bb_hdr, .i64);
            const s0 = try f.addBlockParam(alloc, bb_hdr, .f64);
            const s1 = try f.addBlockParam(alloc, bb_hdr, .f64);
            const s2 = try f.addBlockParam(alloc, bb_hdr, .f64);
            const s3 = try f.addBlockParam(alloc, bb_hdr, .f64);
            const iv_p4 = try f.appendInst(alloc, bb_hdr, .add, .i64, .{ .bin = .{ .a = iv, .b = c4 } });
            const cond = try f.appendInst(alloc, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ule, .a = iv_p4, .b = n } });
            _ = try f.addBrIf(alloc, bb_hdr, cond, bb_body, &.{}, bb_exit, &.{ s0, s1, s2, s3 });

            // Lane 0: a[i] * b[i]
            const sh0 = try f.appendInst(alloc, bb_body, .shl, .i64, .{ .bin = .{ .a = iv, .b = csh3 } });
            const pa0 = try f.appendInst(alloc, bb_body, .ptr_add, .ptr, .{ .bin = .{ .a = a_ptr, .b = sh0 } });
            const pb0 = try f.appendInst(alloc, bb_body, .ptr_add, .ptr, .{ .bin = .{ .a = b_ptr, .b = sh0 } });
            const la0 = try f.appendInst(alloc, bb_body, .load, .f64, .{ .load = .{ .ptr = pa0, .off = 0, .flags = MemFlags.fromAlign(8) } });
            const lb0 = try f.appendInst(alloc, bb_body, .load, .f64, .{ .load = .{ .ptr = pb0, .off = 0, .flags = MemFlags.fromAlign(8) } });
            const m0 = try f.appendInst(alloc, bb_body, .fmul, .f64, .{ .bin = .{ .a = la0, .b = lb0 } });
            const ns0 = try f.appendInst(alloc, bb_body, .fadd, .f64, .{ .bin = .{ .a = s0, .b = m0 } });

            // Lane 1: a[i + 1] * b[i + 1]
            const idx1 = try f.appendInst(alloc, bb_body, .add, .i64, .{ .bin = .{ .a = iv, .b = c1 } });
            const sh1 = try f.appendInst(alloc, bb_body, .shl, .i64, .{ .bin = .{ .a = idx1, .b = csh3 } });
            const pa1 = try f.appendInst(alloc, bb_body, .ptr_add, .ptr, .{ .bin = .{ .a = a_ptr, .b = sh1 } });
            const pb1 = try f.appendInst(alloc, bb_body, .ptr_add, .ptr, .{ .bin = .{ .a = b_ptr, .b = sh1 } });
            const la1 = try f.appendInst(alloc, bb_body, .load, .f64, .{ .load = .{ .ptr = pa1, .off = 0, .flags = MemFlags.fromAlign(8) } });
            const lb1 = try f.appendInst(alloc, bb_body, .load, .f64, .{ .load = .{ .ptr = pb1, .off = 0, .flags = MemFlags.fromAlign(8) } });
            const m1 = try f.appendInst(alloc, bb_body, .fmul, .f64, .{ .bin = .{ .a = la1, .b = lb1 } });
            const ns1 = try f.appendInst(alloc, bb_body, .fadd, .f64, .{ .bin = .{ .a = s1, .b = m1 } });

            // Lane 2: a[i + 2] * b[i + 2]
            const idx2 = try f.appendInst(alloc, bb_body, .add, .i64, .{ .bin = .{ .a = iv, .b = c2 } });
            const sh2 = try f.appendInst(alloc, bb_body, .shl, .i64, .{ .bin = .{ .a = idx2, .b = csh3 } });
            const pa2 = try f.appendInst(alloc, bb_body, .ptr_add, .ptr, .{ .bin = .{ .a = a_ptr, .b = sh2 } });
            const pb2 = try f.appendInst(alloc, bb_body, .ptr_add, .ptr, .{ .bin = .{ .a = b_ptr, .b = sh2 } });
            const la2 = try f.appendInst(alloc, bb_body, .load, .f64, .{ .load = .{ .ptr = pa2, .off = 0, .flags = MemFlags.fromAlign(8) } });
            const lb2 = try f.appendInst(alloc, bb_body, .load, .f64, .{ .load = .{ .ptr = pb2, .off = 0, .flags = MemFlags.fromAlign(8) } });
            const m2 = try f.appendInst(alloc, bb_body, .fmul, .f64, .{ .bin = .{ .a = la2, .b = lb2 } });
            const ns2 = try f.appendInst(alloc, bb_body, .fadd, .f64, .{ .bin = .{ .a = s2, .b = m2 } });

            // Lane 3: a[i + 3] * b[i + 3]
            const idx3 = try f.appendInst(alloc, bb_body, .add, .i64, .{ .bin = .{ .a = iv, .b = c3 } });
            const sh3 = try f.appendInst(alloc, bb_body, .shl, .i64, .{ .bin = .{ .a = idx3, .b = csh3 } });
            const pa3 = try f.appendInst(alloc, bb_body, .ptr_add, .ptr, .{ .bin = .{ .a = a_ptr, .b = sh3 } });
            const pb3 = try f.appendInst(alloc, bb_body, .ptr_add, .ptr, .{ .bin = .{ .a = b_ptr, .b = sh3 } });
            const la3 = try f.appendInst(alloc, bb_body, .load, .f64, .{ .load = .{ .ptr = pa3, .off = 0, .flags = MemFlags.fromAlign(8) } });
            const lb3 = try f.appendInst(alloc, bb_body, .load, .f64, .{ .load = .{ .ptr = pb3, .off = 0, .flags = MemFlags.fromAlign(8) } });
            const m3 = try f.appendInst(alloc, bb_body, .fmul, .f64, .{ .bin = .{ .a = la3, .b = lb3 } });
            const ns3 = try f.appendInst(alloc, bb_body, .fadd, .f64, .{ .bin = .{ .a = s3, .b = m3 } });

            _ = try f.addJmp(alloc, bb_body, bb_hdr, &.{ iv_p4, ns0, ns1, ns2, ns3 });

            const es0 = try f.addBlockParam(alloc, bb_exit, .f64);
            const es1 = try f.addBlockParam(alloc, bb_exit, .f64);
            const es2 = try f.addBlockParam(alloc, bb_exit, .f64);
            const es3 = try f.addBlockParam(alloc, bb_exit, .f64);
            const s01 = try f.appendInst(alloc, bb_exit, .fadd, .f64, .{ .bin = .{ .a = es0, .b = es1 } });
            const s23 = try f.appendInst(alloc, bb_exit, .fadd, .f64, .{ .bin = .{ .a = es2, .b = es3 } });
            const sum = try f.appendInst(alloc, bb_exit, .fadd, .f64, .{ .bin = .{ .a = s01, .b = s23 } });
            _ = try f.addRet(alloc, bb_exit, &.{sum});
            return f;
        }
    };

    var mem: [2048]u8 = @splat(0);
    for (0..64) |idx| {
        const av: f64 = @as(f64, @floatFromInt(@as(i32, @intCast(idx % 29)) - 14)) * 0.137;
        const bv: f64 = @as(f64, @floatFromInt(@as(i32, @intCast((idx * 7 + 3) % 31)) - 15)) * 0.271;
        writeScalarMem(&mem, idx * 8, .f64, @bitCast(av));
        writeScalarMem(&mem, 512 + idx * 8, .f64, @bitCast(bv));
    }

    for ([_]u8{ 16, 32 }) |vb| {
        var orig = try buildDot4.build(gpa);
        defer orig.deinit(gpa);
        var opt = try buildDot4.build(gpa);
        defer opt.deinit(gpa);

        var c = try Cfg.compute(gpa, &opt);
        defer c.deinit(gpa);
        const st = try vec_loop.run(gpa, &opt, &c, .{
            .vec_bytes = vb,
            .unroll_factor = 4,
            .has_float_vec = true,
        });
        _ = try simplify_cfg.run(gpa, &opt);
        try verify_mod.verify(gpa, &opt);
        try testing.expectEqual(@as(u32, 1), st.loops_vectorized);

        for ([_]u64{ 0, 1, 3, 4, 7, 8, 12, 15, 32, 64 }) |n_val| {
            const want = evalVecSsa(&orig, &mem, &.{ 0, 512, n_val });
            const got = evalVecSsa(&opt, &mem, &.{ 0, 512, n_val });
            try testing.expectEqual(want, got);
        }
    }
}

test "zest-ok9: vec_loop supports int smin/smax/umin/umax reductions, widened loads, vfma, and branchless vselect" {
    const gpa = testing.allocator;
    const vc: vec_loop.VecConfig = .{
        .vec_bytes = 32,
        .unroll_factor = 2,
        .has_int_mul_i16 = true,
        .has_int_mul_i32 = true,
        .has_float_vec = true,
        .has_int_minmax = true,
        .has_load_ext = true,
        .has_fma = true,
        .has_vselect = true,
    };

    // 1. Integer `smin` reduction over `i32` array with negative values.
    {
        const buildSmin = struct {
            fn build(alloc: std.mem.Allocator) !Func {
                var f = Func.init("smin_i32", .{});
                errdefer f.deinit(alloc);
                try f.addRetType(alloc, .i32);
                const bb0 = try f.addBlock(alloc);
                const bb_hdr = try f.addBlock(alloc);
                const bb_body = try f.addBlock(alloc);
                const bb_exit = try f.addBlock(alloc);
                const ptr = try f.addBlockParam(alloc, bb0, .ptr);
                const n = try f.addBlockParam(alloc, bb0, .i64);
                const init_acc = try f.addBlockParam(alloc, bb0, .i32);
                const c0 = try f.addIconst(alloc, bb0, .i64, 0);
                const c1 = try f.addIconst(alloc, bb0, .i64, 1);
                const c2 = try f.addIconst(alloc, bb0, .i64, 2);
                _ = try f.addJmp(alloc, bb0, bb_hdr, &.{ c0, init_acc });

                const iv = try f.addBlockParam(alloc, bb_hdr, .i64);
                const acc = try f.addBlockParam(alloc, bb_hdr, .i32);
                const cond = try f.appendInst(alloc, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = iv, .b = n } });
                _ = try f.addBrIf(alloc, bb_hdr, cond, bb_body, &.{}, bb_exit, &.{acc});

                const off = try f.appendInst(alloc, bb_body, .shl, .i64, .{ .bin = .{ .a = iv, .b = c2 } });
                const ep = try f.appendInst(alloc, bb_body, .ptr_add, .ptr, .{ .bin = .{ .a = ptr, .b = off } });
                const v = try f.appendInst(alloc, bb_body, .load, .i32, .{ .load = .{ .ptr = ep, .off = 0, .flags = MemFlags.fromAlign(4) } });
                const lt = try f.appendInst(alloc, bb_body, .icmp, .i1, .{ .icmp = .{ .cond = .slt, .a = v, .b = acc } });
                const next_acc = try f.appendInst(alloc, bb_body, .select, .i32, .{ .select = .{ .cond = lt, .t = v, .f = acc } });
                const next_iv = try f.appendInst(alloc, bb_body, .add, .i64, .{ .bin = .{ .a = iv, .b = c1 } });
                _ = try f.addJmp(alloc, bb_body, bb_hdr, &.{ next_iv, next_acc });

                const out = try f.addBlockParam(alloc, bb_exit, .i32);
                _ = try f.addRet(alloc, bb_exit, &.{out});
                return f;
            }
        };
        var orig = try buildSmin.build(gpa);
        defer orig.deinit(gpa);
        var opt = try buildSmin.build(gpa);
        defer opt.deinit(gpa);
        var c = try Cfg.compute(gpa, &opt);
        defer c.deinit(gpa);
        const st = try vec_loop.run(gpa, &opt, &c, vc);
        try verify_mod.verify(gpa, &opt);
        try testing.expectEqual(@as(u32, 1), st.reductions_vectorized);

        var mem: [512]u8 = @splat(0);
        for (0..40) |i| {
            const val: i32 = @as(i32, @intCast((i * 19) % 50)) - 25;
            writeScalarMem(&mem, i * 4, .i32, @as(u32, @bitCast(val)));
        }
        for ([_]u64{ 0, 1, 7, 8, 15, 16, 33, 40 }) |n_val| {
            const want = evalVecSsa(&orig, &mem, &.{ 0, n_val, 100 });
            const got = evalVecSsa(&opt, &mem, &.{ 0, n_val, 100 });
            try testing.expectEqual(want, got);
        }
    }

    // 2. Widened load reduction: `sum += @as(i32, @intCast(bytes[i]))` (zext u8 -> i32).
    {
        const buildWiden = struct {
            fn build(alloc: std.mem.Allocator) !Func {
                var f = Func.init("widen_u8_sum", .{});
                errdefer f.deinit(alloc);
                try f.addRetType(alloc, .i32);
                const bb0 = try f.addBlock(alloc);
                const bb_hdr = try f.addBlock(alloc);
                const bb_body = try f.addBlock(alloc);
                const bb_exit = try f.addBlock(alloc);
                const ptr = try f.addBlockParam(alloc, bb0, .ptr);
                const n = try f.addBlockParam(alloc, bb0, .i64);
                const c0 = try f.addIconst(alloc, bb0, .i64, 0);
                const c1 = try f.addIconst(alloc, bb0, .i64, 1);
                const c0_32 = try f.addIconst(alloc, bb0, .i32, 0);
                _ = try f.addJmp(alloc, bb0, bb_hdr, &.{ c0, c0_32 });

                const iv = try f.addBlockParam(alloc, bb_hdr, .i64);
                const acc = try f.addBlockParam(alloc, bb_hdr, .i32);
                const cond = try f.appendInst(alloc, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = iv, .b = n } });
                _ = try f.addBrIf(alloc, bb_hdr, cond, bb_body, &.{}, bb_exit, &.{acc});

                const ep = try f.appendInst(alloc, bb_body, .ptr_add, .ptr, .{ .bin = .{ .a = ptr, .b = iv } });
                const b8 = try f.appendInst(alloc, bb_body, .load, .i8, .{ .load = .{ .ptr = ep, .off = 0, .flags = MemFlags.fromAlign(1) } });
                const w32 = try f.appendInst(alloc, bb_body, .zext, .i32, .{ .un = .{ .a = b8 } });
                const next_acc = try f.appendInst(alloc, bb_body, .add, .i32, .{ .bin = .{ .a = acc, .b = w32 } });
                const next_iv = try f.appendInst(alloc, bb_body, .add, .i64, .{ .bin = .{ .a = iv, .b = c1 } });
                _ = try f.addJmp(alloc, bb_body, bb_hdr, &.{ next_iv, next_acc });

                const out = try f.addBlockParam(alloc, bb_exit, .i32);
                _ = try f.addRet(alloc, bb_exit, &.{out});
                return f;
            }
        };
        var orig = try buildWiden.build(gpa);
        defer orig.deinit(gpa);
        var opt = try buildWiden.build(gpa);
        defer opt.deinit(gpa);
        var c = try Cfg.compute(gpa, &opt);
        defer c.deinit(gpa);
        const st = try vec_loop.run(gpa, &opt, &c, vc);
        try verify_mod.verify(gpa, &opt);
        try testing.expectEqual(@as(u32, 1), st.reductions_vectorized);

        var mem: [256]u8 = undefined;
        for (&mem, 0..) |*b, i| b.* = @truncate((i * 37 + 13) & 0xff);
        for ([_]u64{ 0, 1, 7, 8, 15, 16, 33, 64 }) |n_val| {
            const want = evalVecSsa(&orig, &mem, &.{ 0, n_val });
            const got = evalVecSsa(&opt, &mem, &.{ 0, n_val });
            try testing.expectEqual(want, got);
        }
    }

    // 3. FMA + branchless select in f64 map loop: `dst[i] = if (a[i] > 0.0) fma(a[i], k, b[i]) else b[i]`.
    {
        const buildFmaSel = struct {
            fn build(alloc: std.mem.Allocator) !Func {
                var f = Func.init("fma_select_f64", .{});
                errdefer f.deinit(alloc);
                const bb0 = try f.addBlock(alloc);
                const bb_hdr = try f.addBlock(alloc);
                const bb_body = try f.addBlock(alloc);
                const bb_exit = try f.addBlock(alloc);
                const dst = try f.addBlockParam(alloc, bb0, .ptr);
                const a_ptr = try f.addBlockParam(alloc, bb0, .ptr);
                const b_ptr = try f.addBlockParam(alloc, bb0, .ptr);
                const k = try f.addBlockParam(alloc, bb0, .f64);
                const n = try f.addBlockParam(alloc, bb0, .i64);
                const c0 = try f.addIconst(alloc, bb0, .i64, 0);
                const c1 = try f.addIconst(alloc, bb0, .i64, 1);
                const c3 = try f.addIconst(alloc, bb0, .i64, 3);
                const f0 = try f.addFconst(alloc, bb0, .f64, 0);
                _ = try f.addJmp(alloc, bb0, bb_hdr, &.{c0});

                const iv = try f.addBlockParam(alloc, bb_hdr, .i64);
                const cond = try f.appendInst(alloc, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = iv, .b = n } });
                _ = try f.addBrIf(alloc, bb_hdr, cond, bb_body, &.{}, bb_exit, &.{});

                const off = try f.appendInst(alloc, bb_body, .shl, .i64, .{ .bin = .{ .a = iv, .b = c3 } });
                const pa = try f.appendInst(alloc, bb_body, .ptr_add, .ptr, .{ .bin = .{ .a = a_ptr, .b = off } });
                const pb = try f.appendInst(alloc, bb_body, .ptr_add, .ptr, .{ .bin = .{ .a = b_ptr, .b = off } });
                const pd = try f.appendInst(alloc, bb_body, .ptr_add, .ptr, .{ .bin = .{ .a = dst, .b = off } });
                const va = try f.appendInst(alloc, bb_body, .load, .f64, .{ .load = .{ .ptr = pa, .off = 0, .flags = MemFlags.fromAlign(8) } });
                const vb = try f.appendInst(alloc, bb_body, .load, .f64, .{ .load = .{ .ptr = pb, .off = 0, .flags = MemFlags.fromAlign(8) } });
                const fma_v = try f.appendInst(alloc, bb_body, .fma, .f64, .{ .fma = .{ .a = va, .b = k, .c = vb } });
                const gt0 = try f.appendInst(alloc, bb_body, .fcmp, .i1, .{ .fcmp = .{ .cond = .ogt, .a = va, .b = f0 } });
                const sel = try f.appendInst(alloc, bb_body, .select, .f64, .{ .select = .{ .cond = gt0, .t = fma_v, .f = vb } });
                _ = try f.appendInst(alloc, bb_body, .store, .void, .{ .store = .{ .ptr = pd, .val = sel, .off = 0, .flags = MemFlags.fromAlign(8) } });
                const next_iv = try f.appendInst(alloc, bb_body, .add, .i64, .{ .bin = .{ .a = iv, .b = c1 } });
                _ = try f.addJmp(alloc, bb_body, bb_hdr, &.{next_iv});

                _ = try f.addRet(alloc, bb_exit, &.{});
                return f;
            }
        };
        var orig = try buildFmaSel.build(gpa);
        defer orig.deinit(gpa);
        var opt = try buildFmaSel.build(gpa);
        defer opt.deinit(gpa);
        var c = try Cfg.compute(gpa, &opt);
        defer c.deinit(gpa);
        const st = try vec_loop.run(gpa, &opt, &c, vc);
        try verify_mod.verify(gpa, &opt);
        try testing.expectEqual(@as(u32, 1), st.maps_vectorized);

        var mem1: [1024]u8 = @splat(0);
        var mem2: [1024]u8 = @splat(0);
        for (0..25) |i| {
            const av: f64 = @as(f64, @floatFromInt(@as(i32, @intCast(i % 9)) - 4)) * 0.75;
            const bv: f64 = @as(f64, @floatFromInt(i)) * 0.25;
            writeScalarMem(&mem1, 256 + i * 8, .f64, @bitCast(av));
            writeScalarMem(&mem1, 512 + i * 8, .f64, @bitCast(bv));
        }
        mem2 = mem1;
        const k_bits: u64 = @bitCast(@as(f64, 1.5));
        _ = evalVecSsa(&orig, &mem1, &.{ 0, 256, 512, k_bits, 25 });
        _ = evalVecSsa(&opt, &mem2, &.{ 0, 256, 512, k_bits, 25 });
        try testing.expectEqualSlices(u8, mem1[0 .. 25 * 8], mem2[0 .. 25 * 8]);
    }
}

test "zest-ok9: range eliminates stride-K ReleaseSafe bounds checks when no_ovf(i + K) && i + K <= min(len_a, len_b)" {
    const gpa = testing.allocator;
    var f = Func.init("stride4_bce", .{});
    defer f.deinit(gpa);
    try f.addRetType(gpa, .i64);

    const bb0 = try f.addBlock(gpa);
    const bb_cmp = try f.addBlock(gpa);
    const bb_body = try f.addBlock(gpa);
    const bb_trap = try f.addBlock(gpa);
    const bb_exit = try f.addBlock(gpa);

    const i = try f.addBlockParam(gpa, bb0, .i64);
    const len_a = try f.addBlockParam(gpa, bb0, .i64);
    const len_b = try f.addBlockParam(gpa, bb0, .i64);
    const c1 = try f.addIconst(gpa, bb0, .i64, 1);
    const c3 = try f.addIconst(gpa, bb0, .i64, 3);
    const c4 = try f.addIconst(gpa, bb0, .i64, 4);

    // n = @min(len_a, len_b)
    const lt_ab = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = len_a, .b = len_b } });
    const n = try f.appendInst(gpa, bb0, .select, .i64, .{ .select = .{ .cond = lt_ab, .t = len_a, .f = len_b } });

    // Overflow guard: `s = i + 4; if (s < i) trap`
    const s = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = i, .b = c4 } });
    const ovf = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = s, .b = i } });
    _ = try f.addBrIf(gpa, bb0, ovf, bb_trap, &.{}, bb_cmp, &.{});

    // Loop bound: `if (s <= n) goto body else exit`
    const in_bound = try f.appendInst(gpa, bb_cmp, .icmp, .i1, .{ .icmp = .{ .cond = .ule, .a = s, .b = n } });
    _ = try f.addBrIf(gpa, bb_cmp, in_bound, bb_body, &.{}, bb_exit, &.{c1});

    // Inside body: check `i < len_a`, `i + 1 < len_b`, `i + 3 < len_a` (all MUST fold to true = 1!).
    const chk0 = try f.appendInst(gpa, bb_body, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = i, .b = len_a } });
    const ip1 = try f.appendInst(gpa, bb_body, .add, .i64, .{ .bin = .{ .a = i, .b = c1 } });
    const chk1 = try f.appendInst(gpa, bb_body, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = ip1, .b = len_b } });
    const ip3 = try f.appendInst(gpa, bb_body, .add, .i64, .{ .bin = .{ .a = i, .b = c3 } });
    const chk3 = try f.appendInst(gpa, bb_body, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = ip3, .b = len_a } });
    const all01 = try f.appendInst(gpa, bb_body, .bit_and, .i1, .{ .bin = .{ .a = chk0, .b = chk1 } });
    const all = try f.appendInst(gpa, bb_body, .bit_and, .i1, .{ .bin = .{ .a = all01, .b = chk3 } });
    const ext = try f.appendInst(gpa, bb_body, .zext, .i64, .{ .un = .{ .a = all } });
    _ = try f.addJmp(gpa, bb_body, bb_exit, &.{ext});

    _ = try f.appendInst(gpa, bb_trap, .trap, .void, .{ .none = {} });
    const out = try f.addBlockParam(gpa, bb_exit, .i64);
    _ = try f.addRet(gpa, bb_exit, &.{out});

    try verify_mod.verify(gpa, &f);
    var cfg = try Cfg.compute(gpa, &f);
    defer cfg.deinit(gpa);
    const st = try range.run(gpa, &f, &cfg);
    try verify_mod.verify(gpa, &f);

    try testing.expect(st.icmps_folded >= 3);
    try testing.expectEqual(ir.Opcode.iconst, f.instConst(chk0).op);
    try testing.expectEqual(@as(u64, 1), f.instConst(chk0).data.imm64);
    try testing.expectEqual(ir.Opcode.iconst, f.instConst(chk1).op);
    try testing.expectEqual(@as(u64, 1), f.instConst(chk1).data.imm64);
    try testing.expectEqual(ir.Opcode.iconst, f.instConst(chk3).op);
    try testing.expectEqual(@as(u64, 1), f.instConst(chk3).data.imm64);
}

test "zest-ok9 Neon #1: SLP skips loop when header br_if passes non-param header inst as exit arg" {
    const gpa = testing.allocator;
    var f = Func.init("slp_hdr_nonparam_exit_arg", .{});
    defer f.deinit(gpa);
    try f.addRetType(gpa, .i64);

    const bb0 = try f.addBlock(gpa);
    const bb_hdr = try f.addBlock(gpa);
    const bb_body = try f.addBlock(gpa);
    const bb_exit = try f.addBlock(gpa);

    const a_ptr = try f.addBlockParam(gpa, bb0, .ptr);
    const n = try f.addBlockParam(gpa, bb0, .i64);
    const c0 = try f.addIconst(gpa, bb0, .i64, 0);
    const c1 = try f.addIconst(gpa, bb0, .i64, 1);
    const c2 = try f.addIconst(gpa, bb0, .i64, 2);
    const csh3 = try f.addIconst(gpa, bb0, .i64, 3);
    const f0 = try f.addFconst(gpa, bb0, .f64, 0);
    _ = try f.addJmp(gpa, bb0, bb_hdr, &.{ c0, f0, f0 });

    const iv = try f.addBlockParam(gpa, bb_hdr, .i64);
    const s0 = try f.addBlockParam(gpa, bb_hdr, .f64);
    const s1 = try f.addBlockParam(gpa, bb_hdr, .f64);
    const iv_p2 = try f.appendInst(gpa, bb_hdr, .add, .i64, .{ .bin = .{ .a = iv, .b = c2 } });
    const cond = try f.appendInst(gpa, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ule, .a = iv_p2, .b = n } });
    // Pass non-param header instruction `iv_p2` directly as an exit block argument!
    _ = try f.addBrIf(gpa, bb_hdr, cond, bb_body, &.{}, bb_exit, &.{ iv_p2, s0, s1 });

    const sh0 = try f.appendInst(gpa, bb_body, .shl, .i64, .{ .bin = .{ .a = iv, .b = csh3 } });
    const pa0 = try f.appendInst(gpa, bb_body, .ptr_add, .ptr, .{ .bin = .{ .a = a_ptr, .b = sh0 } });
    const la0 = try f.appendInst(gpa, bb_body, .load, .f64, .{ .load = .{ .ptr = pa0, .off = 0, .flags = MemFlags.fromAlign(8) } });
    const ns0 = try f.appendInst(gpa, bb_body, .fadd, .f64, .{ .bin = .{ .a = s0, .b = la0 } });

    const idx1 = try f.appendInst(gpa, bb_body, .add, .i64, .{ .bin = .{ .a = iv, .b = c1 } });
    const sh1 = try f.appendInst(gpa, bb_body, .shl, .i64, .{ .bin = .{ .a = idx1, .b = csh3 } });
    const pa1 = try f.appendInst(gpa, bb_body, .ptr_add, .ptr, .{ .bin = .{ .a = a_ptr, .b = sh1 } });
    const la1 = try f.appendInst(gpa, bb_body, .load, .f64, .{ .load = .{ .ptr = pa1, .off = 0, .flags = MemFlags.fromAlign(8) } });
    const ns1 = try f.appendInst(gpa, bb_body, .fadd, .f64, .{ .bin = .{ .a = s1, .b = la1 } });
    _ = try f.addJmp(gpa, bb_body, bb_hdr, &.{ iv_p2, ns0, ns1 });

    const e_ivp2 = try f.addBlockParam(gpa, bb_exit, .i64);
    const es0 = try f.addBlockParam(gpa, bb_exit, .f64);
    const es1 = try f.addBlockParam(gpa, bb_exit, .f64);
    const fsum = try f.appendInst(gpa, bb_exit, .fadd, .f64, .{ .bin = .{ .a = es0, .b = es1 } });
    const fbits = try f.appendInst(gpa, bb_exit, .bitcast, .i64, .{ .un = .{ .a = fsum } });
    const out = try f.appendInst(gpa, bb_exit, .add, .i64, .{ .bin = .{ .a = e_ivp2, .b = fbits } });
    _ = try f.addRet(gpa, bb_exit, &.{out});

    try verify_mod.verify(gpa, &f);
    var cfg = try Cfg.compute(gpa, &f);
    defer cfg.deinit(gpa);
    const st = try vec_loop.run(gpa, &f, &cfg, .{ .vec_bytes = 16, .has_float_vec = true });
    _ = try simplify_cfg.run(gpa, &f);
    try verify_mod.verify(gpa, &f);
    try testing.expectEqual(@as(u32, 0), st.loops_vectorized);
}

test "zest-ok9 Neon #2a: back-to-back SLP loops where L2 is processed before L1 exiting into L2.header" {
    const gpa = testing.allocator;

    const buildTwoSlp = struct {
        fn build(alloc: std.mem.Allocator) !Func {
            var f = Func.init("two_slp_l1_to_l2", .{});
            errdefer f.deinit(alloc);
            try f.addRetType(alloc, .f64);

            const bb0 = try f.addBlock(alloc);
            const bb_l2_hdr = try f.addBlock(alloc);
            const bb_l2_body = try f.addBlock(alloc);
            const bb_mid = try f.addBlock(alloc);
            const bb_l1_hdr = try f.addBlock(alloc);
            const bb_l1_body = try f.addBlock(alloc);
            const bb_exit = try f.addBlock(alloc);

            const a_ptr = try f.addBlockParam(alloc, bb0, .ptr);
            const n = try f.addBlockParam(alloc, bb0, .i64);
            const go_l1 = try f.addBlockParam(alloc, bb0, .i1);
            const c0 = try f.addIconst(alloc, bb0, .i64, 0);
            const c1 = try f.addIconst(alloc, bb0, .i64, 1);
            const c2 = try f.addIconst(alloc, bb0, .i64, 2);
            const csh3 = try f.addIconst(alloc, bb0, .i64, 3);
            const f0 = try f.addFconst(alloc, bb0, .f64, 0);
            // Outer mutual cycle: bb0 -> L2 / L1; L2 -> bb_mid -> (L1 | bb_exit); L1 -> L2.
            // Because DFS visits L2 -> bb_mid -> L1 -> (gray L2), L1 finishes before L2,
            // so RPO(L2) < RPO(L1): vec_loop processes L2 BEFORE L1 while L1 exits into L2.header!
            _ = try f.addBrIf(alloc, bb0, go_l1, bb_l2_hdr, &.{ c0, f0, f0 }, bb_l1_hdr, &.{ c0, f0, f0 });

            // L2: 2-lane f64 SLP sum -> bb_mid (unique pred so bb_mid uses a2_0, a2_1 directly!)
            const iv2 = try f.addBlockParam(alloc, bb_l2_hdr, .i64);
            const a2_0 = try f.addBlockParam(alloc, bb_l2_hdr, .f64);
            const a2_1 = try f.addBlockParam(alloc, bb_l2_hdr, .f64);
            const iv2_p2 = try f.appendInst(alloc, bb_l2_hdr, .add, .i64, .{ .bin = .{ .a = iv2, .b = c2 } });
            const cond2 = try f.appendInst(alloc, bb_l2_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ule, .a = iv2_p2, .b = n } });
            _ = try f.addBrIf(alloc, bb_l2_hdr, cond2, bb_l2_body, &.{}, bb_mid, &.{});

            const sh2_0 = try f.appendInst(alloc, bb_l2_body, .shl, .i64, .{ .bin = .{ .a = iv2, .b = csh3 } });
            const p2_0 = try f.appendInst(alloc, bb_l2_body, .ptr_add, .ptr, .{ .bin = .{ .a = a_ptr, .b = sh2_0 } });
            const l2_0 = try f.appendInst(alloc, bb_l2_body, .load, .f64, .{ .load = .{ .ptr = p2_0, .off = 0, .flags = MemFlags.fromAlign(8) } });
            const na2_0 = try f.appendInst(alloc, bb_l2_body, .fadd, .f64, .{ .bin = .{ .a = a2_0, .b = l2_0 } });
            const idx2_1 = try f.appendInst(alloc, bb_l2_body, .add, .i64, .{ .bin = .{ .a = iv2, .b = c1 } });
            const sh2_1 = try f.appendInst(alloc, bb_l2_body, .shl, .i64, .{ .bin = .{ .a = idx2_1, .b = csh3 } });
            const p2_1 = try f.appendInst(alloc, bb_l2_body, .ptr_add, .ptr, .{ .bin = .{ .a = a_ptr, .b = sh2_1 } });
            const l2_1 = try f.appendInst(alloc, bb_l2_body, .load, .f64, .{ .load = .{ .ptr = p2_1, .off = 0, .flags = MemFlags.fromAlign(8) } });
            const na2_1 = try f.appendInst(alloc, bb_l2_body, .fadd, .f64, .{ .bin = .{ .a = a2_1, .b = l2_1 } });
            _ = try f.addJmp(alloc, bb_l2_body, bb_l2_hdr, &.{ iv2_p2, na2_0, na2_1 });

            // bb_mid: uses L2's header params directly (rewritten to L2_unpack_bb by L2),
            // and branches either to bb_exit (when go_l1 == 1, terminating after L1->L2) or L1 (only when a2_0 < 0, never taken at runtime).
            const sum2 = try f.appendInst(alloc, bb_mid, .fadd, .f64, .{ .bin = .{ .a = a2_0, .b = a2_1 } });
            const is_neg = try f.appendInst(alloc, bb_mid, .fcmp, .i1, .{ .fcmp = .{ .cond = .olt, .a = sum2, .b = f0 } });
            _ = try f.addBrIf(alloc, bb_mid, is_neg, bb_l1_hdr, &.{ c0, a2_0, a2_1 }, bb_exit, &.{sum2});

            // L1: 2-lane f64 SLP sum exiting directly into `bb_l2_hdr`!
            const iv1 = try f.addBlockParam(alloc, bb_l1_hdr, .i64);
            const a1_0 = try f.addBlockParam(alloc, bb_l1_hdr, .f64);
            const a1_1 = try f.addBlockParam(alloc, bb_l1_hdr, .f64);
            const iv1_p2 = try f.appendInst(alloc, bb_l1_hdr, .add, .i64, .{ .bin = .{ .a = iv1, .b = c2 } });
            const cond1 = try f.appendInst(alloc, bb_l1_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ule, .a = iv1_p2, .b = n } });
            _ = try f.addBrIf(alloc, bb_l1_hdr, cond1, bb_l1_body, &.{}, bb_l2_hdr, &.{ c0, a1_0, a1_1 });

            const sh1_0 = try f.appendInst(alloc, bb_l1_body, .shl, .i64, .{ .bin = .{ .a = iv1, .b = csh3 } });
            const p1_0 = try f.appendInst(alloc, bb_l1_body, .ptr_add, .ptr, .{ .bin = .{ .a = a_ptr, .b = sh1_0 } });
            const l1_0 = try f.appendInst(alloc, bb_l1_body, .load, .f64, .{ .load = .{ .ptr = p1_0, .off = 0, .flags = MemFlags.fromAlign(8) } });
            const na1_0 = try f.appendInst(alloc, bb_l1_body, .fadd, .f64, .{ .bin = .{ .a = a1_0, .b = l1_0 } });
            const idx1_1 = try f.appendInst(alloc, bb_l1_body, .add, .i64, .{ .bin = .{ .a = iv1, .b = c1 } });
            const sh1_1 = try f.appendInst(alloc, bb_l1_body, .shl, .i64, .{ .bin = .{ .a = idx1_1, .b = csh3 } });
            const p1_1 = try f.appendInst(alloc, bb_l1_body, .ptr_add, .ptr, .{ .bin = .{ .a = a_ptr, .b = sh1_1 } });
            const l1_1 = try f.appendInst(alloc, bb_l1_body, .load, .f64, .{ .load = .{ .ptr = p1_1, .off = 0, .flags = MemFlags.fromAlign(8) } });
            const na1_1 = try f.appendInst(alloc, bb_l1_body, .fadd, .f64, .{ .bin = .{ .a = a1_1, .b = l1_1 } });
            _ = try f.addJmp(alloc, bb_l1_body, bb_l1_hdr, &.{ iv1_p2, na1_0, na1_1 });

            const res = try f.addBlockParam(alloc, bb_exit, .f64);
            _ = try f.addRet(alloc, bb_exit, &.{res});
            return f;
        }
    };

    var orig = try buildTwoSlp.build(gpa);
    defer orig.deinit(gpa);
    var opt = try buildTwoSlp.build(gpa);
    defer opt.deinit(gpa);

    var cfg = try Cfg.compute(gpa, &opt);
    defer cfg.deinit(gpa);
    const st = try vec_loop.run(gpa, &opt, &cfg, .{ .vec_bytes = 16, .has_float_vec = true });
    _ = try simplify_cfg.run(gpa, &opt);
    try verify_mod.verify(gpa, &opt);
    try testing.expectEqual(@as(u32, 2), st.slp_vectorized);

    var mem: [256]u8 = @splat(0);
    for (0..16) |idx| {
        const v: f64 = @as(f64, @floatFromInt(idx + 1)) * 0.5;
        writeScalarMem(&mem, idx * 8, .f64, @bitCast(v));
    }
    for ([_]u64{ 0, 1 }) |skip| {
        const want = evalVecSsa(&orig, &mem, &.{ 0, 10, skip });
        const got = evalVecSsa(&opt, &mem, &.{ 0, 10, skip });
        try testing.expectEqual(want, got);
    }
}

test "zest-ok9 Neon #2b: SLP L1 header param used directly as L2 limit_id and invariant broadcast" {
    const gpa = testing.allocator;

    const buildChained = struct {
        fn build(alloc: std.mem.Allocator) !Func {
            var f = Func.init("slp_l1_feeds_l2_direct", .{});
            errdefer f.deinit(alloc);
            try f.addRetType(alloc, .f64);

            const bb0 = try f.addBlock(alloc);
            const bb_l1_hdr = try f.addBlock(alloc);
            const bb_l1_body = try f.addBlock(alloc);
            const bb_mid = try f.addBlock(alloc);
            const bb_l2_hdr = try f.addBlock(alloc);
            const bb_l2_body = try f.addBlock(alloc);
            const bb_exit = try f.addBlock(alloc);

            const a_ptr = try f.addBlockParam(alloc, bb0, .ptr);
            const dst_ptr = try f.addBlockParam(alloc, bb0, .ptr);
            const n = try f.addBlockParam(alloc, bb0, .i64);
            const c0 = try f.addIconst(alloc, bb0, .i64, 0);
            const c1 = try f.addIconst(alloc, bb0, .i64, 1);
            const c2 = try f.addIconst(alloc, bb0, .i64, 2);
            const csh3 = try f.addIconst(alloc, bb0, .i64, 3);
            const f0 = try f.addFconst(alloc, bb0, .f64, 0);
            _ = try f.addJmp(alloc, bb0, bb_l1_hdr, &.{ c0, f0, f0 });

            // L1: 2-lane f64 SLP sum. `bb_mid` has `bb_l1_hdr` as sole pred and uses `iv1` & `s0` directly!
            const iv1 = try f.addBlockParam(alloc, bb_l1_hdr, .i64);
            const s0 = try f.addBlockParam(alloc, bb_l1_hdr, .f64);
            const s1 = try f.addBlockParam(alloc, bb_l1_hdr, .f64);
            const iv1_p2 = try f.appendInst(alloc, bb_l1_hdr, .add, .i64, .{ .bin = .{ .a = iv1, .b = c2 } });
            const cond1 = try f.appendInst(alloc, bb_l1_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ule, .a = iv1_p2, .b = n } });
            _ = try f.addBrIf(alloc, bb_l1_hdr, cond1, bb_l1_body, &.{}, bb_mid, &.{});

            const sh1_0 = try f.appendInst(alloc, bb_l1_body, .shl, .i64, .{ .bin = .{ .a = iv1, .b = csh3 } });
            const p1_0 = try f.appendInst(alloc, bb_l1_body, .ptr_add, .ptr, .{ .bin = .{ .a = a_ptr, .b = sh1_0 } });
            const l1_0 = try f.appendInst(alloc, bb_l1_body, .load, .f64, .{ .load = .{ .ptr = p1_0, .off = 0, .flags = MemFlags.fromAlign(8) } });
            const ns0 = try f.appendInst(alloc, bb_l1_body, .fadd, .f64, .{ .bin = .{ .a = s0, .b = l1_0 } });
            const idx1_1 = try f.appendInst(alloc, bb_l1_body, .add, .i64, .{ .bin = .{ .a = iv1, .b = c1 } });
            const sh1_1 = try f.appendInst(alloc, bb_l1_body, .shl, .i64, .{ .bin = .{ .a = idx1_1, .b = csh3 } });
            const p1_1 = try f.appendInst(alloc, bb_l1_body, .ptr_add, .ptr, .{ .bin = .{ .a = a_ptr, .b = sh1_1 } });
            const l1_1 = try f.appendInst(alloc, bb_l1_body, .load, .f64, .{ .load = .{ .ptr = p1_1, .off = 0, .flags = MemFlags.fromAlign(8) } });
            const ns1 = try f.appendInst(alloc, bb_l1_body, .fadd, .f64, .{ .bin = .{ .a = s1, .b = l1_1 } });
            _ = try f.addJmp(alloc, bb_l1_body, bb_l1_hdr, &.{ iv1_p2, ns0, ns1 });

            // Mid block jumps straight to L2 where `limit_id == iv1` and broadcast operand == `s0`!
            _ = try f.addJmp(alloc, bb_mid, bb_l2_hdr, &.{c0});

            const iv2 = try f.addBlockParam(alloc, bb_l2_hdr, .i64);
            const cond2 = try f.appendInst(alloc, bb_l2_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = iv2, .b = iv1 } });
            _ = try f.addBrIf(alloc, bb_l2_hdr, cond2, bb_l2_body, &.{}, bb_exit, &.{});

            const sh2 = try f.appendInst(alloc, bb_l2_body, .shl, .i64, .{ .bin = .{ .a = iv2, .b = csh3 } });
            const pd2 = try f.appendInst(alloc, bb_l2_body, .ptr_add, .ptr, .{ .bin = .{ .a = dst_ptr, .b = sh2 } });
            _ = try f.appendInst(alloc, bb_l2_body, .store, .void, .{ .store = .{ .ptr = pd2, .val = s0, .off = 0, .flags = MemFlags.fromAlign(8) } });
            const iv2_next = try f.appendInst(alloc, bb_l2_body, .add, .i64, .{ .bin = .{ .a = iv2, .b = c1 } });
            _ = try f.addJmp(alloc, bb_l2_body, bb_l2_hdr, &.{iv2_next});

            const ret_v = try f.appendInst(alloc, bb_exit, .fadd, .f64, .{ .bin = .{ .a = s0, .b = s1 } });
            _ = try f.addRet(alloc, bb_exit, &.{ret_v});
            return f;
        }
    };

    var orig = try buildChained.build(gpa);
    defer orig.deinit(gpa);
    var opt = try buildChained.build(gpa);
    defer opt.deinit(gpa);

    var cfg = try Cfg.compute(gpa, &opt);
    defer cfg.deinit(gpa);
    const st = try vec_loop.run(gpa, &opt, &cfg, .{ .vec_bytes = 16, .has_float_vec = true });
    _ = try simplify_cfg.run(gpa, &opt);
    try verify_mod.verify(gpa, &opt);
    try testing.expectEqual(@as(u32, 2), st.loops_vectorized);

    var mem1: [512]u8 = @splat(0);
    var mem2: [512]u8 = @splat(0);
    for (0..12) |idx| {
        const v: f64 = @as(f64, @floatFromInt(idx + 1)) * 0.25;
        writeScalarMem(&mem1, idx * 8, .f64, @bitCast(v));
    }
    mem2 = mem1;
    const want = evalVecSsa(&orig, &mem1, &.{ 0, 256, 10 });
    const got = evalVecSsa(&opt, &mem2, &.{ 0, 256, 10 });
    try testing.expectEqual(want, got);
    try testing.expectEqualSlices(u8, mem1[256 .. 256 + 10 * 8], mem2[256 .. 256 + 10 * 8]);
}

test "zest-ok9 Neon #3: LICM treats .vload_ext as potentially faulting in diamond hoisting guard" {
    const gpa = testing.allocator;
    var f = Func.init("licm_vload_ext_fault_guard", .{});
    defer f.deinit(gpa);
    try f.addRetType(gpa, .i64);

    const bb0 = try f.addBlock(gpa);
    const bb_hdr = try f.addBlock(gpa);
    const bb_body = try f.addBlock(gpa);
    const bb_then = try f.addBlock(gpa);
    const bb_else = try f.addBlock(gpa);
    const bb_join = try f.addBlock(gpa);
    const bb_exit = try f.addBlock(gpa);

    const p_vec = try f.addBlockParam(gpa, bb0, .ptr);
    const p_inv = try f.addBlockParam(gpa, bb0, .ptr);
    const cond_inv = try f.addBlockParam(gpa, bb0, .i1);
    const n = try f.addBlockParam(gpa, bb0, .i64);
    const c0 = try f.addIconst(gpa, bb0, .i64, 0);
    const c1 = try f.addIconst(gpa, bb0, .i64, 1);
    _ = try f.addJmp(gpa, bb0, bb_hdr, &.{ c0, c0 });

    const iv = try f.addBlockParam(gpa, bb_hdr, .i64);
    const acc = try f.addBlockParam(gpa, bb_hdr, .i64);
    // Potentially-faulting `.vload_ext` precedes the diamond in `bb_hdr` -> diamond MUST NOT hoist before it!
    const vl = try f.appendInst(gpa, bb_hdr, .vload_ext, .v128, .{
        .vload_ext = .{ .src_elem = .i8, .dst_elem = .i32, .signed = false, .flags = MemFlags.fromAlign(1), .ptr = p_vec, .off = 0 },
    });
    const vl_red = try f.appendInst(gpa, bb_hdr, .vreduce, .i32, .{ .vred = .{ .op = .add, .elem = .i32, .a = vl } });
    const vl_ext = try f.appendInst(gpa, bb_hdr, .zext, .i64, .{ .un = .{ .a = vl_red } });
    _ = try f.addBrIf(gpa, bb_hdr, cond_inv, bb_then, &.{}, bb_else, &.{});

    const ld_inv = try f.appendInst(gpa, bb_then, .load, .i64, .{ .load = .{ .ptr = p_inv, .off = 0, .flags = MemFlags.fromAlign(8) } });
    _ = try f.addJmp(gpa, bb_then, bb_join, &.{ld_inv});
    _ = try f.addJmp(gpa, bb_else, bb_join, &.{c0});

    const jv = try f.addBlockParam(gpa, bb_join, .i64);
    const loop_cond = try f.appendInst(gpa, bb_join, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = iv, .b = n } });
    _ = try f.addBrIf(gpa, bb_join, loop_cond, bb_body, &.{}, bb_exit, &.{acc});

    const acc1 = try f.appendInst(gpa, bb_body, .add, .i64, .{ .bin = .{ .a = acc, .b = jv } });
    const next_acc = try f.appendInst(gpa, bb_body, .add, .i64, .{ .bin = .{ .a = acc1, .b = vl_ext } });
    const next_iv = try f.appendInst(gpa, bb_body, .add, .i64, .{ .bin = .{ .a = iv, .b = c1 } });
    _ = try f.addJmp(gpa, bb_body, bb_hdr, &.{ next_iv, next_acc });

    const out = try f.addBlockParam(gpa, bb_exit, .i64);
    _ = try f.addRet(gpa, bb_exit, &.{out});

    try verify_mod.verify(gpa, &f);
    var cfg = try Cfg.compute(gpa, &f);
    defer cfg.deinit(gpa);
    const st = try licm.run(gpa, &f, &cfg);
    try verify_mod.verify(gpa, &f);
    // Diamond contains a load from `p_inv` after a potentially-faulting `.vload_ext` in `bb_hdr`:
    // hoisting it above `bb_hdr` would fault before `p_vec`!
    try testing.expectEqual(@as(u32, 0), st.diamonds_hoisted);
}

fn defaultTestCacheConfig() func_cache.CacheConfig {
    return .{
        .compiler_version = "0.17.0-zest-test",
        .mir_schema_hash = @splat(0x5a),
        .optimize_mode = .fast,
        .pic = false,
        .strip = false,
        .any_error_tracing = false,
        .allow_jump_table = true,
        .needs_stack_probe = false,
        .arch = .x86_64,
        .os_tag = .linux,
        .abi = .gnu,
        .ofmt = .elf,
        .cpu_features = .empty,
        .vec_cfg = .{
            .vec_bytes = 32,
            .unroll_factor = 4,
            .has_int_mul_i16 = true,
            .has_int_mul_i32 = true,
            .has_float_vec = true,
            .has_int_minmax = true,
            .has_load_ext = true,
            .has_fma = true,
            .has_vselect = true,
        },
        .isel_opts = .{
            .any_error_tracing = false,
            .has_lzcnt = true,
            .has_bmi = true,
            .has_bmi2 = true,
            .has_popcnt = true,
            .has_ssse3 = true,
            .has_sse4_1 = true,
            .has_avx = true,
            .has_avx2 = true,
            .has_fma = true,
            .needs_stack_probe = false,
        },
    };
}

fn buildCacheTestFunc(
    gpa: std.mem.Allocator,
    nav_a: u32,
    nav_b: u32,
    const_val: u64,
    slot_size: u32,
    call_cc: u8,
    nocapture_mask: u32,
) !Func {
    var f = Func.init("cache_test_fn", .{ .ptr_bits = 64, .endian = .little });
    errdefer f.deinit(gpa);
    try f.addRetType(gpa, .i64);
    const s0 = try f.addSlot(gpa, .{ .size = slot_size, .alignment = 8 });
    const uav0 = try f.addUav(gpa, 1111, 2222);
    const bb0 = try f.addBlock(gpa);
    const p0 = try f.addBlockParam(gpa, bb0, .i64);
    const c = try f.addIconst(gpa, bb0, .i64, const_val);
    const sp = try f.appendInst(gpa, bb0, .stack_addr, .ptr, .{ .slot_off = .{ .slot = s0, .off = 0 } });
    const up = try f.appendInst(gpa, bb0, .sym_addr, .ptr, .{ .sym = .{ .kind = .uav, .id = uav0 } });
    const np = try f.appendInst(gpa, bb0, .sym_addr, .ptr, .{ .sym = .{ .kind = .nav, .id = nav_a } });
    _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = sp, .val = p0, .off = 0, .flags = MemFlags.fromAlign(8) } });
    const r_call = try f.addCall(gpa, bb0, .i64, .nav, nav_b, call_cc, &.{ c, up, np });
    f.instPtr(r_call).data.call.nocapture_mask = nocapture_mask;
    _ = try f.addRet(gpa, bb0, &.{r_call});
    return f;
}

test "func_cache: Nav normalization produces identical key across shifted InternPool IDs" {
    const gpa = testing.allocator;
    const cfg = defaultTestCacheConfig();

    // Two compilations with completely different raw Nav.Index IDs (100, 200 vs 9001, 7777)
    // and different UAV InternPool IDs must hash identically.
    var f1 = try buildCacheTestFunc(gpa, 100, 200, 42, 16, 0, 0b10);
    defer f1.deinit(gpa);
    var f2 = try buildCacheTestFunc(gpa, 9001, 7777, 42, 16, 0, 0b10);
    defer f2.deinit(gpa);
    f2.uavs.items[0] = .{ .val = 88888, .orig_ty = 99999 };
    f2.name = "different_generic_monomorph_name";

    var k1 = try func_cache.computeKey(gpa, &f1, cfg);
    defer k1.deinit(gpa);
    var k2 = try func_cache.computeKey(gpa, &f2, cfg);
    defer k2.deinit(gpa);

    try testing.expectEqualSlices(u8, &k1.digest, &k2.digest);
    try testing.expectEqualSlices(u32, &.{ 100, 200 }, k1.nav_table.raw_navs.items);
    try testing.expectEqualSlices(u32, &.{ 9001, 7777 }, k2.nav_table.raw_navs.items);

    // Changing the equivalence relation (nav_a == nav_b vs nav_a != nav_b) MUST invalidate the key.
    var f_same = try buildCacheTestFunc(gpa, 100, 100, 42, 16, 0, 0b10);
    defer f_same.deinit(gpa);
    var k_same = try func_cache.computeKey(gpa, &f_same, cfg);
    defer k_same.deinit(gpa);
    try testing.expect(!std.mem.eql(u8, &k1.digest, &k_same.digest));
}

test "func_cache: key invalidates on IR body, optimize_mode, CPU features, slot layout, and callee signature" {
    const gpa = testing.allocator;
    const base_cfg = defaultTestCacheConfig();

    var f_base = try buildCacheTestFunc(gpa, 10, 20, 42, 16, 0, 0);
    defer f_base.deinit(gpa);
    var k_base = try func_cache.computeKey(gpa, &f_base, base_cfg);
    defer k_base.deinit(gpa);

    // 1. IR body change (constant 42 -> 43)
    var f_body = try buildCacheTestFunc(gpa, 10, 20, 43, 16, 0, 0);
    defer f_body.deinit(gpa);
    var k_body = try func_cache.computeKey(gpa, &f_body, base_cfg);
    defer k_body.deinit(gpa);
    try testing.expect(!std.mem.eql(u8, &k_base.digest, &k_body.digest));

    // 2. optimize_mode change (.release_fast -> .release_safe)
    var cfg_safe = base_cfg;
    cfg_safe.optimize_mode = .safe;
    var k_safe = try func_cache.computeKey(gpa, &f_base, cfg_safe);
    defer k_safe.deinit(gpa);
    try testing.expect(!std.mem.eql(u8, &k_base.digest, &k_safe.digest));

    // 3. Target CPU feature change
    var cfg_cpu = base_cfg;
    cfg_cpu.cpu_features.ints[0] ^= 1;
    var k_cpu = try func_cache.computeKey(gpa, &f_base, cfg_cpu);
    defer k_cpu.deinit(gpa);
    try testing.expect(!std.mem.eql(u8, &k_base.digest, &k_cpu.digest));

    // 4. Struct / stack slot layout change (16B -> 24B)
    var f_slot = try buildCacheTestFunc(gpa, 10, 20, 42, 24, 0, 0);
    defer f_slot.deinit(gpa);
    var k_slot = try func_cache.computeKey(gpa, &f_slot, base_cfg);
    defer k_slot.deinit(gpa);
    try testing.expect(!std.mem.eql(u8, &k_base.digest, &k_slot.digest));

    // 5. Callee calling convention change (0 -> 1)
    var f_cc = try buildCacheTestFunc(gpa, 10, 20, 42, 16, 1, 0);
    defer f_cc.deinit(gpa);
    var k_cc = try func_cache.computeKey(gpa, &f_cc, base_cfg);
    defer k_cc.deinit(gpa);
    try testing.expect(!std.mem.eql(u8, &k_base.digest, &k_cc.digest));

    // 6. Callee nocapture mask change (0 -> 1)
    var f_nc = try buildCacheTestFunc(gpa, 10, 20, 42, 16, 0, 1);
    defer f_nc.deinit(gpa);
    var k_nc = try func_cache.computeKey(gpa, &f_nc, base_cfg);
    defer k_nc.deinit(gpa);
    try testing.expect(!std.mem.eql(u8, &k_base.digest, &k_nc.digest));

    // 7. zest_verified toggle
    var f_zv = try buildCacheTestFunc(gpa, 10, 20, 42, 16, 0, 0);
    defer f_zv.deinit(gpa);
    f_zv.zest_verified = true;
    var k_zv = try func_cache.computeKey(gpa, &f_zv, base_cfg);
    defer k_zv.deinit(gpa);
    try testing.expect(!std.mem.eql(u8, &k_base.digest, &k_zv.digest));

    // 8. compiler_version change (Finding 1)
    var cfg_ver = base_cfg;
    cfg_ver.compiler_version = "0.17.0-zest-test-v2";
    var k_ver = try func_cache.computeKey(gpa, &f_base, cfg_ver);
    defer k_ver.deinit(gpa);
    try testing.expect(!std.mem.eql(u8, &k_base.digest, &k_ver.digest));

    // 9. mir_schema_hash change (Finding 1)
    var cfg_schema = base_cfg;
    cfg_schema.mir_schema_hash[0] ^= 0x01;
    var k_schema = try func_cache.computeKey(gpa, &f_base, cfg_schema);
    defer k_schema.deinit(gpa);
    try testing.expect(!std.mem.eql(u8, &k_base.digest, &k_schema.digest));

    // 10. All 4 previously omitted vec_cfg fields (Finding 2)
    inline for (.{ "has_int_minmax", "has_load_ext", "has_fma", "has_vselect" }) |field_name| {
        var cfg_vec = base_cfg;
        @field(cfg_vec.vec_cfg, field_name) = !@field(cfg_vec.vec_cfg, field_name);
        var k_vec = try func_cache.computeKey(gpa, &f_base, cfg_vec);
        defer k_vec.deinit(gpa);
        try testing.expect(!std.mem.eql(u8, &k_base.digest, &k_vec.digest));
    }

    // 11. param_slice_len metadata change
    var f_sl = try buildCacheTestFunc(gpa, 10, 20, 42, 16, 0, 0);
    defer f_sl.deinit(gpa);
    f_sl.param_slice_len[0] = 1;
    var k_sl = try func_cache.computeKey(gpa, &f_sl, base_cfg);
    defer k_sl.deinit(gpa);
    try testing.expect(!std.mem.eql(u8, &k_base.digest, &k_sl.digest));
}

test "func_cache: disk round-trip and corrupt/truncated file recovery" {
    const gpa = testing.allocator;
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();

    var f = try buildCacheTestFunc(gpa, 10, 20, 42, 16, 0, 0);
    defer f.deinit(gpa);
    var key = try func_cache.computeKey(gpa, &f, defaultTestCacheConfig());
    defer key.deinit(gpa);

    // Cold cache must return null.
    const miss = try func_cache.loadFromDir(gpa, io, tmp.dir, &key.digest, 2, 1);
    try testing.expect(miss == null);

    var tags = [_]u8{ 1, 2, 3, 4 };
    var ops = [_]u8{ 10, 20, 30, 40 };
    var data = [_][func_cache.INST_DATA_WIRE_SIZE]u8{
        .{ 1, 2, 3, 4, 5, 6, 7, 8 },
        .{ 9, 10, 11, 12, 13, 14, 15, 16 },
        .{ 0, 0, 0, 0, 0, 0, 0, 0 },
        .{ 255, 0, 1, 0, 2, 0, 3, 0 },
    };
    var extra = [_]u32{ 0x1111, 0, 0x2222, 0, 0x3333, 0, 0x4444, 0 };
    var table = [_]u32{ 0, 2, 3 };
    var patches = [_]func_cache.SymPatch{
        .{ .kind = .inst_nav, .site_index = 2, .sym_index = 1 },
        .{ .kind = .extra_mem_nav, .site_index = 0, .sym_index = 0 },
        .{ .kind = .extra_mem_uav, .site_index = 4, .sym_index = 0 },
    };
    const orig_blob: func_cache.CachedMirBlob = .{
        .total_stack_bytes = 64,
        .tags = &tags,
        .ops = &ops,
        .data = &data,
        .extra = &extra,
        .table = &table,
        .patches = &patches,
    };

    try func_cache.saveToDir(gpa, io, tmp.dir, &key.digest, &orig_blob);

    // Warm hit must produce byte-identical data.
    var hit = (try func_cache.loadFromDir(gpa, io, tmp.dir, &key.digest, 2, 1)) orelse
        return error.TestExpectedCacheHit;
    defer hit.deinit(gpa);

    try testing.expectEqual(@as(u32, 64), hit.total_stack_bytes);
    try testing.expectEqualSlices(u8, &tags, hit.tags);
    try testing.expectEqualSlices(u8, &ops, hit.ops);
    for (data, hit.data) |exp_d, got_d| {
        try testing.expectEqualSlices(u8, &exp_d, &got_d);
    }
    try testing.expectEqualSlices(u32, &extra, hit.extra);
    try testing.expectEqualSlices(u32, &table, hit.table);
    try testing.expectEqual(patches.len, hit.patches.len);
    for (patches, hit.patches) |exp_p, got_p| {
        try testing.expectEqual(exp_p, got_p);
    }

    // Out-of-bounds max_nav_count must reject cleanly as miss (0 leaks).
    try testing.expect((try func_cache.loadFromDir(gpa, io, tmp.dir, &key.digest, 1, 1)) == null);

    // Corrupt file: bit-flip in payload must be caught by BLAKE3 checksum -> clean miss.
    var rel_buf: [96]u8 = undefined;
    const rel_path = func_cache.formatCacheRelPath(&key.digest, &rel_buf);
    const raw = try tmp.dir.readFileAlloc(io, rel_path, gpa, .limited(1024 * 1024));
    defer gpa.free(raw);

    const flipped = try gpa.dupe(u8, raw);
    defer gpa.free(flipped);
    flipped[func_cache.HEADER_SIZE] ^= 0x01;
    try tmp.dir.writeFile(io, .{ .sub_path = rel_path, .data = flipped });
    try testing.expect((try func_cache.loadFromDir(gpa, io, tmp.dir, &key.digest, 2, 1)) == null);

    // Truncated file -> clean miss.
    try tmp.dir.writeFile(io, .{ .sub_path = rel_path, .data = raw[0 .. func_cache.HEADER_SIZE - 5] });
    try testing.expect((try func_cache.loadFromDir(gpa, io, tmp.dir, &key.digest, 2, 1)) == null);

    // Bad magic -> clean miss.
    const bad_magic = try gpa.dupe(u8, raw);
    defer gpa.free(bad_magic);
    bad_magic[0] = 'X';
    try tmp.dir.writeFile(io, .{ .sub_path = rel_path, .data = bad_magic });
    try testing.expect((try func_cache.loadFromDir(gpa, io, tmp.dir, &key.digest, 2, 1)) == null);

    // Header tamper: bit-flip in total_stack_bytes (bytes[12..16]) must be rejected by BLAKE3 (Finding 4).
    const bad_stack = try gpa.dupe(u8, raw);
    defer gpa.free(bad_stack);
    bad_stack[12] ^= 0x01;
    try tmp.dir.writeFile(io, .{ .sub_path = rel_path, .data = bad_stack });
    try testing.expect((try func_cache.loadFromDir(gpa, io, tmp.dir, &key.digest, 2, 1)) == null);

    // Header tamper: length-preserving count swap (inst_count - 2 = -20B, extra_count + 5 = +20B)
    // must be rejected by BLAKE3 (Finding 4).
    const bad_counts = try gpa.dupe(u8, raw);
    defer gpa.free(bad_counts);
    std.mem.writeInt(u32, bad_counts[16..20], @intCast(tags.len - 2), .little);
    std.mem.writeInt(u32, bad_counts[20..24], @intCast(extra.len + 5), .little);
    try tmp.dir.writeFile(io, .{ .sub_path = rel_path, .data = bad_counts });
    try testing.expect((try func_cache.loadFromDir(gpa, io, tmp.dir, &key.digest, 2, 1)) == null);

    // Overwriting corrupt file via saveToDir recovers cleanly.
    try func_cache.saveToDir(gpa, io, tmp.dir, &key.digest, &orig_blob);
    var recovered = (try func_cache.loadFromDir(gpa, io, tmp.dir, &key.digest, 2, 1)) orelse
        return error.TestExpectedCacheHit;
    defer recovered.deinit(gpa);
    try testing.expectEqual(@as(u32, 64), recovered.total_stack_bytes);
}

test "zest-ahp: vmovemask and vshufb verify, GVN, interpret, and invalidate func_cache on ISA flags" {
    const gpa = testing.allocator;

    // 1. Build a function using v256 vshufb + vmovemask and verify + interpret it.
    var f = Func.init("avx2_shufb_movemask", .{ .ptr_bits = 64, .endian = .little });
    defer f.deinit(gpa);
    try f.addRetType(gpa, .i32);
    const bb0 = try f.addBlock(gpa);
    const ptr = try f.addBlockParam(gpa, bb0, .ptr);
    const v_data = try f.appendInst(gpa, bb0, .load, .v256, .{ .load = .{ .ptr = ptr, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });
    const v_ctrl = try f.appendInst(gpa, bb0, .load, .v256, .{ .load = .{ .ptr = ptr, .off = 32, .flags = ir.MemFlags.fromAlign(1) } });
    const sh1 = try f.appendInst(gpa, bb0, .vshufb, .v256, .{ .bin = .{ .a = v_data, .b = v_ctrl } });
    const sh2 = try f.appendInst(gpa, bb0, .vshufb, .v256, .{ .bin = .{ .a = v_data, .b = v_ctrl } });
    const mm1 = try f.appendInst(gpa, bb0, .vmovemask, .i32, .{ .un = .{ .a = sh1 } });
    const mm2 = try f.appendInst(gpa, bb0, .vmovemask, .i32, .{ .un = .{ .a = sh2 } });
    const out = try f.appendInst(gpa, bb0, .bit_or, .i32, .{ .bin = .{ .a = mm1, .b = mm2 } });
    _ = try f.addRet(gpa, bb0, &.{out});

    try verify_mod.verify(gpa, &f);

    // Prepare 64B memory: lane 0 has 0x80 at index 3, lane 1 has 0x80 at index 5;
    // control picks index 3 at pos 0, 0x80 (zero) at pos 1, index 5 at pos 16+2 = 18.
    var mem: [64]u8 = @splat(0);
    mem[3] = 0x80;
    mem[16 + 5] = 0x80;
    mem[32 + 0] = 3; // lane 0 pos 0 -> 0x80 (bit 0)
    mem[32 + 1] = 0x83; // high bit set -> 0 (not bit 1!)
    mem[32 + 16 + 2] = 5; // lane 1 pos 2 (global byte 18) -> 0x80 (bit 18)
    const expected_mask: u64 = (@as(u64, 1) << 0) | (@as(u64, 1) << 18);

    const before = evalVecSsa(&f, &mem, &.{0});
    try testing.expectEqual(expected_mask, before);

    var cfg = try Cfg.compute(gpa, &f);
    defer cfg.deinit(gpa);
    _ = try gvn.run(gpa, &f, &cfg);
    try verify_mod.verify(gpa, &f);

    const after = evalVecSsa(&f, &mem, &.{0});
    try testing.expectEqual(expected_mask, after);

    // 2. func_cache key must invalidate when has_ssse3 / has_bmi / has_bmi2 / has_avx2 change.
    const cfg_base = defaultTestCacheConfig();
    var k_base = try func_cache.computeKey(gpa, &f, cfg_base);
    defer k_base.deinit(gpa);

    var cfg_no_ssse3 = cfg_base;
    cfg_no_ssse3.isel_opts.has_ssse3 = false;
    var k_no_ssse3 = try func_cache.computeKey(gpa, &f, cfg_no_ssse3);
    defer k_no_ssse3.deinit(gpa);
    try testing.expect(!std.mem.eql(u8, &k_base.digest, &k_no_ssse3.digest));

    var cfg_no_bmi2 = cfg_base;
    cfg_no_bmi2.isel_opts.has_bmi2 = false;
    var k_no_bmi2 = try func_cache.computeKey(gpa, &f, cfg_no_bmi2);
    defer k_no_bmi2.deinit(gpa);
    try testing.expect(!std.mem.eql(u8, &k_base.digest, &k_no_bmi2.digest));
}

test "zest-306: GVN DCE eliminates dead non-volatile in-bounds stack loads & preserves volatile/OOB/param loads" {
    const gpa = testing.allocator;
    var f = Func.init("dead_stack_load", .{});
    defer f.deinit(gpa);

    try f.ret_types.append(gpa, .i64);
    const bb0 = try f.addBlock(gpa);
    const p_ext = try f.addBlockParam(gpa, bb0, .ptr);

    const slot = try f.addSlot(gpa, .{ .size = 16, .alignment = 16 });
    const saddr = try f.appendInst(gpa, bb0, .stack_addr, .ptr, .{ .slot_off = .{ .slot = slot, .off = 0 } });
    const c42 = try f.addIconst(gpa, bb0, .i64, 42);
    _ = try f.appendInst(gpa, bb0, .store, .void, .{
        .store = .{ .ptr = saddr, .val = c42, .off = 0, .flags = .{ .align_log2 = 3 } },
    });

    // 1. Dead non-volatile in-bounds stack loads (direct & via ptr_add(stack_addr, iconst)) -> MUST be removed.
    const dead_ok = try f.appendInst(gpa, bb0, .load, .i8, .{
        .load = .{ .ptr = saddr, .off = 15, .flags = .{ .align_log2 = 0 } },
    });
    const c5 = try f.addIconst(gpa, bb0, .i64, 5);
    const saddr_p5 = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = saddr, .b = c5 } });
    const dead_ok_ptr_add = try f.appendInst(gpa, bb0, .load, .i8, .{
        .load = .{ .ptr = saddr_p5, .off = 0, .flags = .{ .align_log2 = 0 } },
    });
    // 2. Dead volatile stack load -> MUST NOT be removed.
    const dead_vol = try f.appendInst(gpa, bb0, .load, .i8, .{
        .load = .{ .ptr = saddr, .off = 0, .flags = .{ .align_log2 = 0, .is_volatile = true } },
    });
    // 2b. Dead atomic (non-volatile) stack load -> MUST NOT be removed.
    const dead_atomic = try f.appendInst(gpa, bb0, .load, .i8, .{
        .load = .{ .ptr = saddr, .off = 1, .flags = .{ .align_log2 = 0, .is_atomic = true } },
    });
    // 3. Dead out-of-bounds stack load (off=16, size=1 > slot.size=16) -> MUST NOT be removed.
    const dead_oob = try f.appendInst(gpa, bb0, .load, .i8, .{
        .load = .{ .ptr = saddr, .off = 16, .flags = .{ .align_log2 = 0 } },
    });
    // 4. Dead load from arbitrary pointer parameter -> MUST NOT be removed (may fault).
    const dead_ext = try f.appendInst(gpa, bb0, .load, .i8, .{
        .load = .{ .ptr = p_ext, .off = 0, .flags = .{ .align_log2 = 0 } },
    });

    _ = try f.addRet(gpa, bb0, &.{c42});

    var cfg = try Cfg.compute(gpa, &f);
    defer cfg.deinit(gpa);
    _ = try gvn.run(gpa, &f, &cfg);
    try verify_mod.verify(gpa, &f);

    try testing.expectEqual(ir.BlockId.none, f.instConst(dead_ok).block);
    try testing.expectEqual(ir.BlockId.none, f.instConst(dead_ok_ptr_add).block);
    try testing.expect(f.instConst(dead_vol).block != .none);
    try testing.expect(f.instConst(dead_atomic).block != .none);
    try testing.expect(f.instConst(dead_oob).block != .none);
    try testing.expect(f.instConst(dead_ext).block != .none);
}

test "zest-306: SysV CC hashes into func_cache key" {
    const gpa = testing.allocator;
    var f = Func.init("sysv_add", .{});
    defer f.deinit(gpa);

    try f.ret_types.append(gpa, .i64);
    const bb0 = try f.addBlock(gpa);
    const a = try f.addBlockParam(gpa, bb0, .i64);
    const b = try f.addBlockParam(gpa, bb0, .i64);
    const sum = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = a, .b = b } });
    _ = try f.addRet(gpa, bb0, &.{sum});

    // func_cache key MUST differ between .auto, .sysv, and .win64.
    const cfg_base = defaultTestCacheConfig();
    var k_auto = try func_cache.computeKey(gpa, &f, cfg_base);
    defer k_auto.deinit(gpa);
    f.abi_cc = .sysv;
    var k_sysv = try func_cache.computeKey(gpa, &f, cfg_base);
    defer k_sysv.deinit(gpa);
    f.abi_cc = .win64;
    var k_win64 = try func_cache.computeKey(gpa, &f, cfg_base);
    defer k_win64.deinit(gpa);
    try testing.expect(!std.mem.eql(u8, &k_auto.digest, &k_sysv.digest));
    try testing.expect(!std.mem.eql(u8, &k_auto.digest, &k_win64.digest));
    try testing.expect(!std.mem.eql(u8, &k_sysv.digest, &k_win64.digest));
}

test "zest-8o9: Win64 ABI TargetDesc, regalloc callee-saved xmm6..xmm14, frame_layout & >4KB stack probe" {
    const gpa = testing.allocator;

    // 1. Verify exact Win64 TargetDesc register partition (mirrors `arch/x86_64/target.zig:win64_target_desc`).
    const win64_desc: mach.TargetDesc = .{
        .gp_allocatable = 0b11_1110_1111_1111, // bits 0..7 and 9..13 (excludes scratch bit 8 = r10)
        .fp_allocatable = 0b0111_1111_1111_1111, // bits 0..14 (excludes scratch bit 15 = xmm15)
        .gp_caller_saved = 0b00_0010_1100_1011, // rax, rdx, rcx, r8, r9, r11
        .gp_callee_saved = 0b11_1100_0011_0100, // rbx, rsi, rdi, r14, r15, r12, r13
        .fp_caller_saved = 0b0000_0000_0011_1111, // xmm0..xmm5
        .fp_callee_saved = 0b0111_1111_1100_0000, // xmm6..xmm14
        .scratch_gp = mach.PhysReg.fromIndex(8),
        .scratch_fp = mach.PhysReg.fromIndex(15),
    };
    try win64_desc.validate();
    try testing.expectEqual(@as(u32, 7), @popCount(win64_desc.gp_callee_saved));
    try testing.expectEqual(@as(u32, 9), @popCount(win64_desc.fp_callee_saved));

    // 2a. Regalloc on Win64: a leaf Win64 function with 8 simultaneously live FP values
    //     allocates into callee-saved `xmm6..xmm14` and reports them in `used_callee_saved_fp`
    //     so prologue/epilogue saves and restores them for Win64 callers.
    {
        var vf = mach.VFunc.init("win64_xmm_callee_saved_leaf", win64_desc);
        defer vf.deinit(gpa);
        const bb0 = try vf.addBlock(gpa);
        var fregs: [8]mach.VReg = undefined;
        for (0..8) |i| {
            fregs[i] = try vf.addVReg(gpa, .fp, 8);
            _ = try vf.appendInst(gpa, bb0, 1, &.{
                .{ .vreg = fregs[i], .kind = .def },
            }, .{});
        }
        var acc = fregs[0];
        for (1..8) |i| {
            const next = try vf.addVReg(gpa, .fp, 8);
            _ = try vf.appendInst(gpa, bb0, 2, &.{
                .{ .vreg = next, .kind = .def },
                .{ .vreg = acc, .kind = .use },
                .{ .vreg = fregs[i], .kind = .use },
            }, .{});
            acc = next;
        }
        _ = try vf.appendInst(gpa, bb0, 3, &.{
            .{ .vreg = acc, .kind = .use, .constraint = .{ .fixed = mach.PhysReg.fromIndex(0) } },
        }, .{ .flags = .{ .is_terminator = true } });

        var alloc = try regalloc.allocate(gpa, &vf);
        defer alloc.deinit(gpa);
        try testing.expect(alloc.used_callee_saved_fp != 0);
        try testing.expectEqual(@as(usize, 0), alloc.spill_slots.len);
        try testing.expectEqual(@as(u64, 0), alloc.used_callee_saved_fp & win64_desc.fp_caller_saved);
    }

    // 2b. Regalloc on Win64 outgoing call: because upstream `CodeGen.zig` fallback Win64
    //     callees do not preserve `xmm6..xmm15`, outgoing calls clobber all `xmm0..xmm15`
    //     (`fp_allocatable | scratch_fp`) so any FP value live across the call is safely spilled.
    {
        var vf = mach.VFunc.init("win64_xmm_live_across_call", win64_desc);
        defer vf.deinit(gpa);
        const bb0 = try vf.addBlock(gpa);
        const f0 = try vf.addVReg(gpa, .fp, 8);
        const f1 = try vf.addVReg(gpa, .fp, 8);
        const g0 = try vf.addVReg(gpa, .gp, 8);
        // Win64 positional params: slot 0 = rcx (idx 3), slot 1 = xmm1 (idx 1)
        _ = try vf.appendInst(gpa, bb0, 0, &.{
            .{ .vreg = g0, .kind = .def, .constraint = .{ .fixed = mach.PhysReg.fromIndex(3) } },
            .{ .vreg = f0, .kind = .def, .constraint = .{ .fixed = mach.PhysReg.fromIndex(1) } },
        }, .{});
        // Outgoing Win64 call conservatively clobbering all XMM0..XMM15 (`auto_call_clobbers_fp`).
        _ = try vf.appendInst(gpa, bb0, 1, &.{
            .{ .vreg = f1, .kind = .def, .constraint = .{ .fixed = mach.PhysReg.fromIndex(0) } },
            .{ .vreg = g0, .kind = .use, .constraint = .{ .fixed = mach.PhysReg.fromIndex(3) } },
        }, .{
            .flags = .{ .is_call = true },
            .clobbers_gp = win64_desc.gp_caller_saved | win64_desc.scratch_gp.mask(),
            .clobbers_fp = win64_desc.fp_allocatable | win64_desc.scratch_fp.mask(),
        });
        const fsum = try vf.addVReg(gpa, .fp, 8);
        _ = try vf.appendInst(gpa, bb0, 2, &.{
            .{ .vreg = fsum, .kind = .def },
            .{ .vreg = f0, .kind = .use },
            .{ .vreg = f1, .kind = .use },
        }, .{});
        _ = try vf.appendInst(gpa, bb0, 3, &.{
            .{ .vreg = fsum, .kind = .use, .constraint = .{ .fixed = mach.PhysReg.fromIndex(0) } },
        }, .{ .flags = .{ .is_terminator = true } });

        var alloc = try regalloc.allocate(gpa, &vf);
        defer alloc.deinit(gpa);
        try testing.expect(alloc.spill_slots.len >= 1);
    }

    // 3. FrameLayout: odd callee-saved GP (1 -> 8B) + 3 callee-saved XMMs (48B) + 32B Win64 shadow space
    //    must place saved XMMs at 16B-aligned negative rbp offsets and reserve >= 32B call stack.
    {
        var f = Func.init("win64_frame", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        f.abi_cc = .win64;
        f.call_stack_bytes = 32; // mandatory Win64 32B shadow space
        _ = try f.addSlot(gpa, .{ .size = 8192, .alignment = 16 }); // > 4096B stack frame requiring Windows stack probe

        var layout = try frame_layout.compute(gpa, &f, .{
            .used_callee_saved_gp = @as(u64, 1) << 2, // rbx (1 GP -> 8B)
            .used_callee_saved_fp = (@as(u64, 1) << 6) | (@as(u64, 1) << 7) | (@as(u64, 1) << 15), // xmm6, xmm7, xmm15
            .has_calls = true,
            .has_avx = false,
            .needs_stack_probe = true,
        });
        defer layout.deinit(gpa);

        try testing.expect(layout.has_frame);
        try testing.expectEqual(@as(u8, 1), layout.saved_gp_count);
        try testing.expectEqual(@as(u8, 3), layout.saved_fp_count);
        // saved_bytes = 8 -> aligned to 16 -> first XMM slot at [rbp - 32], then -48, -64.
        try testing.expectEqual(@as(i32, -32), layout.saved_fp_base_disp);
        try testing.expectEqual(@as(i32, 0), @rem(layout.saved_fp_base_disp, 16));
        try testing.expectEqual(@as(u32, 32), layout.call_stack_aligned);
        // 8192B local slot must NOT fail with error.Unsupported when needs_stack_probe=true.
        try testing.expect(layout.sub_rsp_bytes >= 8192 + 48);
        try testing.expectEqual(@as(u32, 0), (layout.saved_bytes + layout.sub_rsp_bytes) % 16);
    }
}

test "zest-68t: emitConstEqlBytes lowers 0..16B to overlapping unaligned loads and folds rodata immediates" {
    const gpa = testing.allocator;

    // 1. All lengths 0..16 with runtime pointers produce valid IR with 0 calls and exact expected load counts.
    const expected_loads = [_]usize{
        0, // len 0 -> iconst(1)
        2, // len 1 -> 1x i8 per side
        2, // len 2 -> 1x i16 per side
        4, // len 3 -> 2x i16 per side
        2, // len 4 -> 1x i32 per side
        4, // len 5 -> 2x i32 per side
        4, // len 6 -> 2x i32 per side
        4, // len 7 -> 2x i32 per side
        2, // len 8 -> 1x i64 per side
        4, // len 9 -> 2x i64 per side
        4, // len 10
        4, // len 11
        4, // len 12
        4, // len 13
        4, // len 14
        4, // len 15
        4, // len 16 -> 2x i64 per side
    };
    for (0..17) |n| {
        var f = Func.init("const_eql_rt", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i1);
        const bb0 = try f.addBlock(gpa);
        const p1 = try f.addBlockParam(gpa, bb0, .ptr);
        const p2 = try f.addBlockParam(gpa, bb0, .ptr);

        const eq = try ir.emitConstEqlBytes(&f, gpa, bb0, p1, p2, n, null, null);
        _ = try f.addRet(gpa, bb0, &.{eq});
        try verify_mod.verify(gpa, &f);

        var loads: usize = 0;
        var calls: usize = 0;
        for (f.insts.items) |inst| {
            if (inst.op == .load) loads += 1;
            if (inst.op == .call or inst.op == .call_indirect) calls += 1;
        }
        try testing.expectEqual(@as(usize, 0), calls);
        try testing.expectEqual(expected_loads[n], loads);
    }

    // 2. When rhs is a constant literal (e.g. "const "), only lhs is loaded (2 loads, not 4)
    //    and rhs chunks are folded to immediates.
    {
        var f = Func.init("const_eql_lit", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i1);
        const bb0 = try f.addBlock(gpa);
        const p1 = try f.addBlockParam(gpa, bb0, .ptr);
        const p2 = try f.addBlockParam(gpa, bb0, .ptr);

        const eq = try ir.emitConstEqlBytes(&f, gpa, bb0, p1, p2, 6, null, "const ");
        _ = try f.addRet(gpa, bb0, &.{eq});
        try verify_mod.verify(gpa, &f);

        var loads: usize = 0;
        var saw_lo = false;
        var saw_hi = false;
        const exp_lo: u64 = std.mem.readInt(u32, "cons", .little);
        const exp_hi: u64 = std.mem.readInt(u32, "nst ", .little);
        for (f.insts.items) |inst| {
            if (inst.op == .load) loads += 1;
            if (inst.op == .iconst and inst.ty == .i32) {
                if (inst.data.imm64 == exp_lo) saw_lo = true;
                if (inst.data.imm64 == exp_hi) saw_hi = true;
            }
        }
        try testing.expectEqual(@as(usize, 2), loads);
        try testing.expect(saw_lo and saw_hi);
    }

    // 3. When both sides are constant literals, folds directly to a constant i1 with 0 loads.
    {
        var f = Func.init("const_eql_both", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i1);
        const bb0 = try f.addBlock(gpa);
        const p1 = try f.addBlockParam(gpa, bb0, .ptr);
        const p2 = try f.addBlockParam(gpa, bb0, .ptr);

        const eq_t = try ir.emitConstEqlBytes(&f, gpa, bb0, p1, p2, 5, "hello", "hello");
        const eq_f = try ir.emitConstEqlBytes(&f, gpa, bb0, p1, p2, 5, "hello", "world");
        try testing.expectEqual(@as(u64, 1), f.instConst(eq_t).data.imm64);
        try testing.expectEqual(@as(u64, 0), f.instConst(eq_f).data.imm64);
        _ = try f.addRet(gpa, bb0, &.{eq_t});
        try verify_mod.verify(gpa, &f);
    }

    // 4. Post-GVN `simplify_cfg.lowerConstEqlBytesCalls` lowers tagged calls (0..16B and
    //    mismatched const lengths), skips untagged calls, and `func_cache` hashes the tag.
    {
        var f = Func.init("const_eql_pass", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i1);
        const bb0 = try f.addBlock(gpa);
        const p1 = try f.addBlockParam(gpa, bb0, .ptr);
        const p2 = try f.addBlockParam(gpa, bb0, .ptr);
        const c6a = try f.addIconst(gpa, bb0, .i64, 6);
        const c6b = try f.addIconst(gpa, bb0, .i64, 6);
        const cid = try f.addCall(gpa, bb0, .i1, .nav, 99, 0, &.{ p1, c6a, p2, c6b });
        _ = try f.addRet(gpa, bb0, &.{cid});

        // Cache key MUST differ between untagged call and `is_std_eql_bytes = true`.
        const cfg_base = defaultTestCacheConfig();
        var k_plain = try func_cache.computeKey(gpa, &f, cfg_base);
        defer k_plain.deinit(gpa);
        f.instPtr(cid).data.call.is_std_eql_bytes = true;
        var k_eql = try func_cache.computeKey(gpa, &f, cfg_base);
        defer k_eql.deinit(gpa);
        try testing.expect(!std.mem.eql(u8, &k_plain.digest, &k_eql.digest));

        // Now run `lowerConstEqlBytesCalls` -> call is eliminated and replaced with 4 i32 loads!
        const n_lowered = try simplify_cfg.lowerConstEqlBytesCalls(gpa, &f);
        try testing.expectEqual(@as(usize, 1), n_lowered);
        try verify_mod.verify(gpa, &f);
        try testing.expectEqual(ir.BlockId.none, f.instConst(cid).block);
        var loads: usize = 0;
        for (f.blockConst(bb0).insts.items) |iid| {
            const inst = f.instConst(iid);
            try testing.expect(inst.op != .call);
            if (inst.op == .load) loads += 1;
        }
        try testing.expectEqual(@as(usize, 4), loads);
    }
}

test "Wave P1: br_table jump threading with escaping loop-carried block params" {
    const gpa = testing.allocator;

    // Synthetic labeled-switch state machine (like `std.zig.Tokenizer.next`):
    //   bb0 -> bb_dispatch(state=0, tag=10, start=x)
    //   bb_dispatch(p_state, p_tag, p_start): br_table(p_state, 0 -> arm_start, 1 -> arm_ident, default -> arm_eof)
    //   arm_start: if (p_start == 0) -> bb_exit else -> bb_dispatch(1, 20, p_start + 1)
    //   arm_ident: if (p_start == 1) -> bb_dispatch(2, p_tag, p_start + 10) else -> bb_exit
    //   arm_eof:   jmp bb_exit
    //   bb_exit:   ret (p_tag + p_start)  -- directly uses `bb_dispatch`'s escaping params!
    var f = Func.init("br_table_escaping_params", .{ .ptr_bits = 64, .endian = .little });
    defer f.deinit(gpa);
    try f.addRetType(gpa, .i64);

    const bb0 = try f.addBlock(gpa);
    const bb_dispatch = try f.addBlock(gpa);
    const arm_start = try f.addBlock(gpa);
    const arm_ident = try f.addBlock(gpa);
    const arm_eof = try f.addBlock(gpa);
    const bb_exit = try f.addBlock(gpa);

    const x = try f.addBlockParam(gpa, bb0, .i64);
    const s0 = try f.addIconst(gpa, bb0, .i8, 0);
    const s1 = try f.addIconst(gpa, bb0, .i8, 1);
    const s2 = try f.addIconst(gpa, bb0, .i8, 2);
    const c0 = try f.addIconst(gpa, bb0, .i64, 0);
    const c1 = try f.addIconst(gpa, bb0, .i64, 1);
    const c10 = try f.addIconst(gpa, bb0, .i64, 10);
    const c20 = try f.addIconst(gpa, bb0, .i64, 20);
    _ = try f.addJmp(gpa, bb0, bb_dispatch, &.{ s0, c10, x });

    const p_state = try f.addBlockParam(gpa, bb_dispatch, .i8);
    const p_tag = try f.addBlockParam(gpa, bb_dispatch, .i64);
    const p_start = try f.addBlockParam(gpa, bb_dispatch, .i64);
    _ = try f.addBrTable(gpa, bb_dispatch, p_state, arm_eof, &.{}, &.{
        .{ .lo = 0, .hi = 0, .target = arm_start, .args = &.{} },
        .{ .lo = 1, .hi = 1, .target = arm_ident, .args = &.{} },
    });

    const is_zero = try f.appendInst(gpa, arm_start, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = p_start, .b = c0 } });
    const start_plus_1 = try f.appendInst(gpa, arm_start, .add, .i64, .{ .bin = .{ .a = p_start, .b = c1 } });
    _ = try f.addBrIf(gpa, arm_start, is_zero, bb_exit, &.{}, bb_dispatch, &.{ s1, c20, start_plus_1 });

    const is_one = try f.appendInst(gpa, arm_ident, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = p_start, .b = c1 } });
    const start_plus_10 = try f.appendInst(gpa, arm_ident, .add, .i64, .{ .bin = .{ .a = p_start, .b = c10 } });
    _ = try f.addBrIf(gpa, arm_ident, is_one, bb_dispatch, &.{ s2, p_tag, start_plus_10 }, bb_exit, &.{});

    _ = try f.addJmp(gpa, arm_eof, bb_exit, &.{});

    const res = try f.appendInst(gpa, bb_exit, .add, .i64, .{ .bin = .{ .a = p_tag, .b = p_start } });
    _ = try f.addRet(gpa, bb_exit, &.{res});

    try verify_mod.verify(gpa, &f);

    // Evaluate semantics before optimization:
    // x = 0 -> arm_start -> bb_exit -> 10 + 0 = 10
    // x = 5 -> arm_start -> arm_ident (tag=20, start=6) -> bb_exit -> 20 + 6 = 26
    // x = maxInt(u64) -> arm_start (start+1 = 0) -> arm_ident (start=0 != 1) -> bb_exit -> 20 + 0 = 20
    const inputs = [_]u64{ 0, 1, 5, std.math.maxInt(u64) };
    var before_vals: [inputs.len]u64 = undefined;
    for (inputs, 0..) |inp, i| {
        before_vals[i] = evalSsaFunc(&f, &.{inp}).ok;
    }

    const st = try simplify_cfg.run(gpa, &f);
    try verify_mod.verify(gpa, &f);

    try testing.expect(st.jumps_threaded >= 2);
    // All constant-state edges should have threaded through `bb_dispatch`, leaving zero `br_table`!
    var br_table_count: usize = 0;
    for (f.blocks.items) |*blk| {
        for (blk.insts.items) |iid| {
            if (f.instConst(iid).op == .br_table) br_table_count += 1;
        }
    }
    try testing.expectEqual(@as(usize, 0), br_table_count);

    // Verify 100% semantic equivalence after threading!
    for (inputs, 0..) |inp, i| {
        const after_val = evalSsaFunc(&f, &.{inp}).ok;
        try testing.expectEqual(before_vals[i], after_val);
    }
}

test "Wave P1: GVN algebraic (x + y) - x -> y and disjoint bitfield conjunction fusion" {
    const gpa = testing.allocator;

    // 1. Algebraic `sub(add(x, y), x) -> y` and `sub(add(y, x), x) -> y`.
    {
        var f = Func.init("gvn_sub_add_cancel", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const x = try f.addBlockParam(gpa, bb0, .i64);
        const y = try f.addBlockParam(gpa, bb0, .i64);
        const sum1 = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = x, .b = y } });
        const diff1 = try f.appendInst(gpa, bb0, .sub, .i64, .{ .bin = .{ .a = sum1, .b = x } });
        const sum2 = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = y, .b = x } });
        const diff2 = try f.appendInst(gpa, bb0, .sub, .i64, .{ .bin = .{ .a = sum2, .b = x } });
        const out = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = diff1, .b = diff2 } });
        _ = try f.addRet(gpa, bb0, &.{out});

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        _ = try gvn.run(gpa, &f, &cfg);
        try verify_mod.verify(gpa, &f);

        for (f.blockConst(bb0).insts.items) |iid| {
            try testing.expect(f.instConst(iid).op != .sub);
        }
        try testing.expectEqual(@as(u64, 84), evalSsaFunc(&f, &.{ 12345, 42 }).ok);
    }

    // 2. Branchless disjoint bitfield conjunction fusion in GVN:
    //    `((m & 0x80) != 0) & ((m & 0x7f) == fp)` (where `fp = h & 0x7f`) -> `m == (fp | 0x80)`.
    {
        var f = Func.init("gvn_bitfield_conj_pos", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i1);
        const bb0 = try f.addBlock(gpa);
        const m = try f.addBlockParam(gpa, bb0, .i8);
        const h = try f.addBlockParam(gpa, bb0, .i8);
        const c80 = try f.addIconst(gpa, bb0, .i8, 0x80);
        const c7f = try f.addIconst(gpa, bb0, .i8, 0x7f);
        const c0 = try f.addIconst(gpa, bb0, .i8, 0);

        const fp = try f.appendInst(gpa, bb0, .bit_and, .i8, .{ .bin = .{ .a = h, .b = c7f } });
        const m_hi = try f.appendInst(gpa, bb0, .bit_and, .i8, .{ .bin = .{ .a = m, .b = c80 } });
        const is_used = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = m_hi, .b = c0 } });
        const m_lo = try f.appendInst(gpa, bb0, .bit_and, .i8, .{ .bin = .{ .a = m, .b = c7f } });
        const fp_eq = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = m_lo, .b = fp } });
        const both = try f.appendInst(gpa, bb0, .bit_and, .i1, .{ .bin = .{ .a = is_used, .b = fp_eq } });
        _ = try f.addRet(gpa, bb0, &.{both});

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        _ = try gvn.run(gpa, &f, &cfg);
        try verify_mod.verify(gpa, &f);

        var icmp_count: usize = 0;
        var bit_or_count: usize = 0;
        for (f.blockConst(bb0).insts.items) |iid| {
            const inst = f.instConst(iid);
            if (inst.op == .icmp) icmp_count += 1;
            if (inst.op == .bit_or) bit_or_count += 1;
            try testing.expect(!(inst.op == .bit_and and inst.ty == .i1));
        }
        try testing.expectEqual(@as(usize, 1), icmp_count);
        try testing.expectEqual(@as(usize, 1), bit_or_count);

        // Exhaustive spot check across edge values!
        try testing.expectEqual(@as(u64, 1), evalSsaFunc(&f, &.{ 0x85, 0x05 }).ok);
        try testing.expectEqual(@as(u64, 0), evalSsaFunc(&f, &.{ 0x05, 0x05 }).ok);
        try testing.expectEqual(@as(u64, 0), evalSsaFunc(&f, &.{ 0x86, 0x05 }).ok);
        try testing.expectEqual(@as(u64, 1), evalSsaFunc(&f, &.{ 0x85, 0x85 }).ok);
    }

    // 3. Negative soundness test: `fp` does NOT have bit 7 proven 0 -> MUST NOT fuse!
    //    If `m = 0x85` and `fp = 0x85`: original `(0x85 & 0x7f) == 0x85` is FALSE,
    //    whereas fused `0x85 == (0x85 | 0x80)` would wrongly return TRUE!
    {
        var f = Func.init("gvn_bitfield_conj_neg", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i1);
        const bb0 = try f.addBlock(gpa);
        const m = try f.addBlockParam(gpa, bb0, .i8);
        const fp_unmasked = try f.addBlockParam(gpa, bb0, .i8);
        const c80 = try f.addIconst(gpa, bb0, .i8, 0x80);
        const c7f = try f.addIconst(gpa, bb0, .i8, 0x7f);
        const c0 = try f.addIconst(gpa, bb0, .i8, 0);

        const m_hi = try f.appendInst(gpa, bb0, .bit_and, .i8, .{ .bin = .{ .a = m, .b = c80 } });
        const is_used = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = m_hi, .b = c0 } });
        const m_lo = try f.appendInst(gpa, bb0, .bit_and, .i8, .{ .bin = .{ .a = m, .b = c7f } });
        const fp_eq = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = m_lo, .b = fp_unmasked } });
        const both = try f.appendInst(gpa, bb0, .bit_and, .i1, .{ .bin = .{ .a = is_used, .b = fp_eq } });
        _ = try f.addRet(gpa, bb0, &.{both});

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        _ = try gvn.run(gpa, &f, &cfg);
        try verify_mod.verify(gpa, &f);

        try testing.expectEqual(@as(u64, 0), evalSsaFunc(&f, &.{ 0x85, 0x85 }).ok);
    }

    // 4. Short-circuit CFG `if (m <s 0 and (m & 0x7f) == fp)` (exact `std.hash_map.getIndex` pattern):
    //    `simplify_cfg` + `gvn` MUST fuse the 2 branches into 1 `br_if` comparing `m == (fp | 0x80)`!
    {
        var f = Func.init("cfg_bitfield_branch_fuse", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const bb1 = try f.addBlock(gpa);
        const bb_hit = try f.addBlock(gpa);
        const bb_miss = try f.addBlock(gpa);

        const m = try f.addBlockParam(gpa, bb0, .i8);
        const h = try f.addBlockParam(gpa, bb0, .i8);
        const c0 = try f.addIconst(gpa, bb0, .i8, 0);
        const c7f = try f.addIconst(gpa, bb0, .i8, 0x7f);
        const fp = try f.appendInst(gpa, bb0, .bit_and, .i8, .{ .bin = .{ .a = h, .b = c7f } });
        const is_used = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .slt, .a = m, .b = c0 } });
        _ = try f.addBrIf(gpa, bb0, is_used, bb1, &.{}, bb_miss, &.{});

        const m_lo = try f.appendInst(gpa, bb1, .bit_and, .i8, .{ .bin = .{ .a = m, .b = c7f } });
        const fp_eq = try f.appendInst(gpa, bb1, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = m_lo, .b = fp } });
        _ = try f.addBrIf(gpa, bb1, fp_eq, bb_hit, &.{}, bb_miss, &.{});

        const r_hit = try f.addIconst(gpa, bb_hit, .i64, 1);
        _ = try f.addRet(gpa, bb_hit, &.{r_hit});
        const r_miss = try f.addIconst(gpa, bb_miss, .i64, 0);
        _ = try f.addRet(gpa, bb_miss, &.{r_miss});

        _ = try simplify_cfg.run(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        _ = try gvn.run(gpa, &f, &cfg);
        _ = try simplify_cfg.run(gpa, &f);
        try verify_mod.verify(gpa, &f);

        var br_if_count: usize = 0;
        for (f.blocks.items) |*blk| {
            for (blk.insts.items) |iid| {
                if (f.instConst(iid).op == .br_if) br_if_count += 1;
            }
        }
        try testing.expectEqual(@as(usize, 1), br_if_count);
        try testing.expectEqual(@as(u64, 1), evalSsaFunc(&f, &.{ 0x85, 0x05 }).ok);
        try testing.expectEqual(@as(u64, 0), evalSsaFunc(&f, &.{ 0x05, 0x05 }).ok);
        try testing.expectEqual(@as(u64, 0), evalSsaFunc(&f, &.{ 0x86, 0x05 }).ok);
    }
}

test "wave P2: simplify_cfg range-check folding (x >= lo && x <= hi) -> (x - lo) <=u (hi - lo)" {
    const gpa = testing.allocator;

    // 1. Short-circuit CFG unsigned range `'a' <= c && c <= 'z'` -> 1 `br_if` with `sub` + `icmp(.ule, ..., 25)`.
    {
        var f = Func.init("cfg_range_fold_az", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const bb1 = try f.addBlock(gpa);
        const bb_t = try f.addBlock(gpa);
        const bb_f = try f.addBlock(gpa);

        const c = try f.addBlockParam(gpa, bb0, .i8);
        const ca = try f.addIconst(gpa, bb0, .i8, 'a');
        const ge_a = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .uge, .a = c, .b = ca } });
        _ = try f.addBrIf(gpa, bb0, ge_a, bb1, &.{}, bb_f, &.{});

        const cz = try f.addIconst(gpa, bb1, .i8, 'z');
        const le_z = try f.appendInst(gpa, bb1, .icmp, .i1, .{ .icmp = .{ .cond = .ule, .a = c, .b = cz } });
        _ = try f.addBrIf(gpa, bb1, le_z, bb_t, &.{}, bb_f, &.{});

        const r1 = try f.addIconst(gpa, bb_t, .i64, 1);
        _ = try f.addRet(gpa, bb_t, &.{r1});
        const r0 = try f.addIconst(gpa, bb_f, .i64, 0);
        _ = try f.addRet(gpa, bb_f, &.{r0});

        _ = try simplify_cfg.run(gpa, &f);
        try verify_mod.verify(gpa, &f);

        var br_if_count: usize = 0;
        var has_ule_25 = false;
        for (f.blocks.items) |*blk| {
            for (blk.insts.items) |iid| {
                const inst = f.instConst(iid);
                if (inst.op == .br_if) br_if_count += 1;
                if (inst.op == .icmp and inst.data.icmp.cond == .ule) {
                    const rhs = f.instConst(inst.data.icmp.b);
                    if (rhs.op == .iconst and rhs.data.imm64 == 25) has_ule_25 = true;
                }
            }
        }
        try testing.expectEqual(@as(usize, 1), br_if_count);
        try testing.expect(has_ule_25);

        for (0..256) |b| {
            const want: u64 = if (b >= 'a' and b <= 'z') 1 else 0;
            try testing.expectEqual(want, evalSsaFunc(&f, &.{b}).ok);
        }
    }

    // 2. Signed range check `x >=s -5 && x <=s 10` on `.i8` -> unsigned `(x - 0xfb) <=u 15`.
    {
        var f = Func.init("cfg_range_fold_signed", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const bb1 = try f.addBlock(gpa);
        const bb_t = try f.addBlock(gpa);
        const bb_f = try f.addBlock(gpa);

        const x = try f.addBlockParam(gpa, bb0, .i8);
        const clo = try f.addIconst(gpa, bb0, .i8, @as(u8, @bitCast(@as(i8, -5))));
        const ge_lo = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .sge, .a = x, .b = clo } });
        _ = try f.addBrIf(gpa, bb0, ge_lo, bb1, &.{}, bb_f, &.{});

        const chi = try f.addIconst(gpa, bb1, .i8, 10);
        const le_hi = try f.appendInst(gpa, bb1, .icmp, .i1, .{ .icmp = .{ .cond = .sle, .a = x, .b = chi } });
        _ = try f.addBrIf(gpa, bb1, le_hi, bb_t, &.{}, bb_f, &.{});

        const r1 = try f.addIconst(gpa, bb_t, .i64, 1);
        _ = try f.addRet(gpa, bb_t, &.{r1});
        const r0 = try f.addIconst(gpa, bb_f, .i64, 0);
        _ = try f.addRet(gpa, bb_f, &.{r0});

        _ = try simplify_cfg.run(gpa, &f);
        try verify_mod.verify(gpa, &f);

        var br_if_count: usize = 0;
        for (f.blocks.items) |*blk| {
            for (blk.insts.items) |iid| {
                if (f.instConst(iid).op == .br_if) br_if_count += 1;
            }
        }
        try testing.expectEqual(@as(usize, 1), br_if_count);

        for (0..256) |b| {
            const s: i8 = @bitCast(@as(u8, @intCast(b)));
            const want: u64 = if (s >= -5 and s <= 10) 1 else 0;
            try testing.expectEqual(want, evalSsaFunc(&f, &.{b}).ok);
        }
    }

    // 3. Value-level `.i1` `bit_and(c >= 'a', c <= 'z')` -> single `icmp(.ule, sub(c, 'a'), 25)`.
    {
        var f = Func.init("val_range_fold_az", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i1);
        const bb0 = try f.addBlock(gpa);
        const c = try f.addBlockParam(gpa, bb0, .i8);
        const ca = try f.addIconst(gpa, bb0, .i8, 'a');
        const cz = try f.addIconst(gpa, bb0, .i8, 'z');
        const ge_a = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .uge, .a = c, .b = ca } });
        const le_z = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ule, .a = c, .b = cz } });
        const both = try f.appendInst(gpa, bb0, .bit_and, .i1, .{ .bin = .{ .a = ge_a, .b = le_z } });
        _ = try f.addRet(gpa, bb0, &.{both});

        _ = try simplify_cfg.run(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        _ = try gvn.run(gpa, &f, &cfg);
        try verify_mod.verify(gpa, &f);

        var icmp_count: usize = 0;
        for (f.blocks.items[0].insts.items) |iid| {
            if (f.instConst(iid).op == .icmp) icmp_count += 1;
        }
        try testing.expectEqual(@as(usize, 1), icmp_count);

        for (0..256) |b| {
            const want: u64 = if (b >= 'a' and b <= 'z') 1 else 0;
            try testing.expectEqual(want, evalSsaFunc(&f, &.{b}).ok);
        }
    }
}

test "wave P2: simplify_cfg multi-constant or-chain -> 64-bit bitmask test" {
    const gpa = testing.allocator;

    // 1. Short-circuit CFG JSON number chars:
    //    `c == '-' || (c >= '0' && c <= '9') || c == '.' || c == 'e' || c == 'E' || c == '+'`
    //    6 sequential branches MUST fold into 1 `br_if` using 64-bit bitmask!
    {
        var f = Func.init("cfg_bitmask_json_num", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const bb_ge0 = try f.addBlock(gpa);
        const bb_le9 = try f.addBlock(gpa);
        const bb_dot = try f.addBlock(gpa);
        const bb_e = try f.addBlock(gpa);
        const bb_E = try f.addBlock(gpa);
        const bb_plus = try f.addBlock(gpa);
        const bb_t = try f.addBlock(gpa);
        const bb_f = try f.addBlock(gpa);

        const c = try f.addBlockParam(gpa, bb0, .i8);
        const c_minus = try f.addIconst(gpa, bb0, .i8, '-');
        const eq_minus = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = c, .b = c_minus } });
        _ = try f.addBrIf(gpa, bb0, eq_minus, bb_t, &.{}, bb_ge0, &.{});

        const c0 = try f.addIconst(gpa, bb_ge0, .i8, '0');
        const ge0 = try f.appendInst(gpa, bb_ge0, .icmp, .i1, .{ .icmp = .{ .cond = .uge, .a = c, .b = c0 } });
        _ = try f.addBrIf(gpa, bb_ge0, ge0, bb_le9, &.{}, bb_dot, &.{});

        const c9 = try f.addIconst(gpa, bb_le9, .i8, '9');
        const le9 = try f.appendInst(gpa, bb_le9, .icmp, .i1, .{ .icmp = .{ .cond = .ule, .a = c, .b = c9 } });
        _ = try f.addBrIf(gpa, bb_le9, le9, bb_t, &.{}, bb_dot, &.{});

        const c_dot = try f.addIconst(gpa, bb_dot, .i8, '.');
        const eq_dot = try f.appendInst(gpa, bb_dot, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = c, .b = c_dot } });
        _ = try f.addBrIf(gpa, bb_dot, eq_dot, bb_t, &.{}, bb_e, &.{});

        const c_e = try f.addIconst(gpa, bb_e, .i8, 'e');
        const eq_e = try f.appendInst(gpa, bb_e, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = c, .b = c_e } });
        _ = try f.addBrIf(gpa, bb_e, eq_e, bb_t, &.{}, bb_E, &.{});

        const c_E = try f.addIconst(gpa, bb_E, .i8, 'E');
        const eq_E = try f.appendInst(gpa, bb_E, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = c, .b = c_E } });
        _ = try f.addBrIf(gpa, bb_E, eq_E, bb_t, &.{}, bb_plus, &.{});

        const c_plus = try f.addIconst(gpa, bb_plus, .i8, '+');
        const eq_plus = try f.appendInst(gpa, bb_plus, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = c, .b = c_plus } });
        _ = try f.addBrIf(gpa, bb_plus, eq_plus, bb_t, &.{}, bb_f, &.{});

        const r1 = try f.addIconst(gpa, bb_t, .i64, 1);
        _ = try f.addRet(gpa, bb_t, &.{r1});
        const r0 = try f.addIconst(gpa, bb_f, .i64, 0);
        _ = try f.addRet(gpa, bb_f, &.{r0});

        _ = try simplify_cfg.run(gpa, &f);
        try verify_mod.verify(gpa, &f);

        var br_if_count: usize = 0;
        var has_shr = false;
        for (f.blocks.items) |*blk| {
            for (blk.insts.items) |iid| {
                const inst = f.instConst(iid);
                if (inst.op == .br_if) br_if_count += 1;
                if (inst.op == .shr_u) has_shr = true;
            }
        }
        try testing.expectEqual(@as(usize, 1), br_if_count);
        try testing.expect(has_shr);

        for (0..256) |b| {
            const want: u64 = if (b == '-' or (b >= '0' and b <= '9') or b == '.' or b == 'e' or b == 'E' or b == '+') 1 else 0;
            try testing.expectEqual(want, evalSsaFunc(&f, &.{b}).ok);
        }
    }

    // 2. Value-level `.i1` `bit_or` chain for ASCII whitespace `' ' || '\t' || '\n' || '\r'`:
    {
        var f = Func.init("val_bitmask_ws", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i1);
        const bb0 = try f.addBlock(gpa);
        const c = try f.addBlockParam(gpa, bb0, .i8);
        const c_sp = try f.addIconst(gpa, bb0, .i8, ' ');
        const c_tab = try f.addIconst(gpa, bb0, .i8, '\t');
        const c_nl = try f.addIconst(gpa, bb0, .i8, '\n');
        const c_cr = try f.addIconst(gpa, bb0, .i8, '\r');
        const e1 = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = c, .b = c_sp } });
        const e2 = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = c, .b = c_tab } });
        const e3 = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = c, .b = c_nl } });
        const e4 = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = c, .b = c_cr } });
        const o1 = try f.appendInst(gpa, bb0, .bit_or, .i1, .{ .bin = .{ .a = e1, .b = e2 } });
        const o2 = try f.appendInst(gpa, bb0, .bit_or, .i1, .{ .bin = .{ .a = o1, .b = e3 } });
        const o3 = try f.appendInst(gpa, bb0, .bit_or, .i1, .{ .bin = .{ .a = o2, .b = e4 } });
        _ = try f.addRet(gpa, bb0, &.{o3});

        _ = try simplify_cfg.run(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        _ = try gvn.run(gpa, &f, &cfg);
        try verify_mod.verify(gpa, &f);

        var has_shr = false;
        for (f.blocks.items[0].insts.items) |iid| {
            if (f.instConst(iid).op == .shr_u) has_shr = true;
        }
        try testing.expect(has_shr);

        for (0..256) |b| {
            const want: u64 = if (b == ' ' or b == '\t' or b == '\n' or b == '\r') 1 else 0;
            try testing.expectEqual(want, evalSsaFunc(&f, &.{b}).ok);
        }
    }
}

test "wave P2: licm.rotateLoops rotates top-tested while loops into bottom-tested latches" {
    const gpa = testing.allocator;

    // 1. `while (data[i] < pivot) i += 1;` (Spot #5 quicksortU64 inner scan loop):
    //    Top-tested header with load + icmp + br_if must rotate so the loop has
    //    1 conditional backedge (`br_if -> body`) and 0 unconditional `jmp` inside the loop.
    {
        var f = Func.init("rotate_qsort_scan", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);

        const bb_pre = try f.addBlock(gpa);
        const bb_hdr = try f.addBlock(gpa);
        const bb_body = try f.addBlock(gpa);
        const bb_exit = try f.addBlock(gpa);

        const base = try f.addBlockParam(gpa, bb_pre, .ptr);
        const pivot = try f.addBlockParam(gpa, bb_pre, .i64);
        const c0 = try f.addIconst(gpa, bb_pre, .i64, 0);
        const c1 = try f.addIconst(gpa, bb_pre, .i64, 1);
        const c8 = try f.addIconst(gpa, bb_pre, .i64, 8);
        _ = try f.addJmp(gpa, bb_pre, bb_hdr, &.{c0});

        const p_i = try f.addBlockParam(gpa, bb_hdr, .i64);
        const off = try f.appendInst(gpa, bb_hdr, .mul, .i64, .{ .bin = .{ .a = p_i, .b = c8 } });
        const elem_ptr = try f.appendInst(gpa, bb_hdr, .ptr_add, .ptr, .{ .bin = .{ .a = base, .b = off } });
        const elem = try f.appendInst(gpa, bb_hdr, .load, .i64, .{ .load = .{
            .ptr = elem_ptr,
            .off = 0,
            .flags = .{ .align_log2 = 3 },
        } });
        const cond = try f.appendInst(gpa, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = elem, .b = pivot } });
        _ = try f.addBrIf(gpa, bb_hdr, cond, bb_body, &.{}, bb_exit, &.{p_i});

        const i_next = try f.appendInst(gpa, bb_body, .add, .i64, .{ .bin = .{ .a = p_i, .b = c1 } });
        _ = try f.addJmp(gpa, bb_body, bb_hdr, &.{i_next});

        const res = try f.addBlockParam(gpa, bb_exit, .i64);
        _ = try f.addRet(gpa, bb_exit, &.{res});

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        const rotated = try licm.rotateLoops(gpa, &f, &cfg);
        try testing.expectEqual(@as(u32, 1), rotated);
        _ = try simplify_cfg.run(gpa, &f);
        try verify_mod.verify(gpa, &f);

        // Verify loop shape: 0 unconditional `jmp` in the function, and 1 self-backedge `br_if`.
        var jmp_count: usize = 0;
        var self_br_if_count: usize = 0;
        for (f.blocks.items, 0..) |*blk, bi| {
            const bid = ir.BlockId.fromIndex(@intCast(bi));
            if (blk.terminator()) |tid| {
                const term = f.instConst(tid);
                if (term.op == .jmp) jmp_count += 1;
                if (term.op == .br_if) {
                    const br = f.getBrIf(term.data.br_if.payload);
                    if (br.then_bb == bid or br.else_bb == bid) self_br_if_count += 1;
                }
            }
        }
        try testing.expectEqual(@as(usize, 0), jmp_count);
        try testing.expectEqual(@as(usize, 1), self_br_if_count);

        // Semantic equivalence via IR interpreter (0, 1, and 4 iterations).
        var arr = [_]u64{ 10, 20, 30, 40, 50, 100 };
        const base_addr = @intFromPtr(&arr[0]);
        try testing.expectEqual(@as(u64, 0), evalSsaFunc(&f, &.{ base_addr, 5 }).ok);
        try testing.expectEqual(@as(u64, 1), evalSsaFunc(&f, &.{ base_addr, 15 }).ok);
        try testing.expectEqual(@as(u64, 4), evalSsaFunc(&f, &.{ base_addr, 45 }).ok);
    }

    // 2. Top-tested loop where header block param `i` escapes directly into `bb_exit` (no exit_args):
    //    `while (i < n) i += 1; return i;`
    {
        var f = Func.init("rotate_escaping_header_param", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);

        const bb_pre = try f.addBlock(gpa);
        const bb_hdr = try f.addBlock(gpa);
        const bb_body = try f.addBlock(gpa);
        const bb_exit = try f.addBlock(gpa);

        const n = try f.addBlockParam(gpa, bb_pre, .i64);
        const c0 = try f.addIconst(gpa, bb_pre, .i64, 0);
        const c1 = try f.addIconst(gpa, bb_pre, .i64, 1);
        _ = try f.addJmp(gpa, bb_pre, bb_hdr, &.{c0});

        const p_i = try f.addBlockParam(gpa, bb_hdr, .i64);
        const cond = try f.appendInst(gpa, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = p_i, .b = n } });
        _ = try f.addBrIf(gpa, bb_hdr, cond, bb_body, &.{}, bb_exit, &.{});

        const i_next = try f.appendInst(gpa, bb_body, .add, .i64, .{ .bin = .{ .a = p_i, .b = c1 } });
        _ = try f.addJmp(gpa, bb_body, bb_hdr, &.{i_next});

        _ = try f.addRet(gpa, bb_exit, &.{p_i});

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        const rotated = try licm.rotateLoops(gpa, &f, &cfg);
        try testing.expectEqual(@as(u32, 1), rotated);
        _ = try simplify_cfg.run(gpa, &f);
        try verify_mod.verify(gpa, &f);

        try testing.expectEqual(@as(u64, 0), evalSsaFunc(&f, &.{0}).ok);
        try testing.expectEqual(@as(u64, 1), evalSsaFunc(&f, &.{1}).ok);
        try testing.expectEqual(@as(u64, 7), evalSsaFunc(&f, &.{7}).ok);
    }
}

test "wave P2 Neon R1: rotateLoops skips irreducible CFG and non-2-pred headers" {
    const gpa = testing.allocator;

    // Irreducible CFG: `bb0 -> bb_hdr` and `bb0 -> bb_alt`, where `bb_alt` and `bb_body`
    // both enter `bb_hdr` (creating a 2-entry irreducible cycle), so `bb_hdr` has 3 preds
    // (`bb0`, `bb_alt`, `bb_body`) and `cfg.is_irreducible == true`.
    // `rotateLoops` MUST skip it cleanly without detaching `bb_hdr` or breaking `verify`.
    var f = Func.init("rotate_irreducible_skip", .{ .ptr_bits = 64, .endian = .little });
    defer f.deinit(gpa);
    try f.addRetType(gpa, .i64);

    const bb0 = try f.addBlock(gpa);
    const bb_pre = try f.addBlock(gpa);
    const bb_alt = try f.addBlock(gpa);
    const bb_hdr = try f.addBlock(gpa);
    const bb_body = try f.addBlock(gpa);
    const bb_exit = try f.addBlock(gpa);

    const flag = try f.addBlockParam(gpa, bb0, .i1);
    const n = try f.addBlockParam(gpa, bb0, .i64);
    const c0 = try f.addIconst(gpa, bb0, .i64, 0);
    const c1 = try f.addIconst(gpa, bb0, .i64, 1);
    _ = try f.addBrIf(gpa, bb0, flag, bb_pre, &.{}, bb_alt, &.{});

    _ = try f.addJmp(gpa, bb_pre, bb_hdr, &.{c0});
    _ = try f.addJmp(gpa, bb_alt, bb_body, &.{});

    const p_i = try f.addBlockParam(gpa, bb_hdr, .i64);
    const cond = try f.appendInst(gpa, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = p_i, .b = n } });
    _ = try f.addBrIf(gpa, bb_hdr, cond, bb_body, &.{}, bb_exit, &.{p_i});

    // Irreducible second entry: `bb_alt -> bb_body -> bb_hdr(c1)` while `bb_hdr -> bb_body`.
    _ = try f.addJmp(gpa, bb_body, bb_hdr, &.{c1});

    const res = try f.addBlockParam(gpa, bb_exit, .i64);
    _ = try f.addRet(gpa, bb_exit, &.{res});

    var cfg = try Cfg.compute(gpa, &f);
    defer cfg.deinit(gpa);
    try testing.expect(cfg.is_irreducible);

    const rotated = try licm.rotateLoops(gpa, &f, &cfg);
    try testing.expectEqual(@as(u32, 0), rotated);
    try verify_mod.verify(gpa, &f);
}

test "wave P2 Neon R1: range/bitmask folding preserves local values forwarded in terminator edge args" {
    const gpa = testing.allocator;

    // 1. `foldRangeCheckBranches`: `bb1` defines local `v = add(c, 1)` and forwards `v` in `succ_args`
    //    to `bb_t(v)`. Must NOT detach `bb1` (leaving `v` with `block == .none`)!
    {
        var f = Func.init("range_fold_local_edge_arg", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const bb1 = try f.addBlock(gpa);
        const bb_t = try f.addBlock(gpa);
        const bb_f = try f.addBlock(gpa);

        const c = try f.addBlockParam(gpa, bb0, .i8);
        const ca = try f.addIconst(gpa, bb0, .i8, 'a');
        const ge_a = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .uge, .a = c, .b = ca } });
        _ = try f.addBrIf(gpa, bb0, ge_a, bb1, &.{}, bb_f, &.{});

        const cz = try f.addIconst(gpa, bb1, .i8, 'z');
        const le_z = try f.appendInst(gpa, bb1, .icmp, .i1, .{ .icmp = .{ .cond = .ule, .a = c, .b = cz } });
        const v_local = try f.appendInst(gpa, bb1, .zext, .i64, .{ .un = .{ .a = c } });
        _ = try f.addBrIf(gpa, bb1, le_z, bb_t, &.{v_local}, bb_f, &.{});

        const tp = try f.addBlockParam(gpa, bb_t, .i64);
        _ = try f.addRet(gpa, bb_t, &.{tp});
        const r0 = try f.addIconst(gpa, bb_f, .i64, 0);
        _ = try f.addRet(gpa, bb_f, &.{r0});

        _ = try simplify_cfg.run(gpa, &f);
        try verify_mod.verify(gpa, &f);
        try testing.expectEqual(@as(u64, 'm'), evalSsaFunc(&f, &.{'m'}).ok);
        try testing.expectEqual(@as(u64, 0), evalSsaFunc(&f, &.{'A'}).ok);
    }

    // 2. `foldOrChainToBitmaskBranches`: last chain block `bb2` defines local `v_local` and forwards
    //    it in `false_args` to `bb_f(v_local)`. Must NOT detach `bb2`!
    {
        var f = Func.init("bitmask_fold_local_false_arg", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const bb1 = try f.addBlock(gpa);
        const bb2 = try f.addBlock(gpa);
        const bb_t = try f.addBlock(gpa);
        const bb_f = try f.addBlock(gpa);

        const c = try f.addBlockParam(gpa, bb0, .i8);
        const k1 = try f.addIconst(gpa, bb0, .i8, 'a');
        const e1 = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = c, .b = k1 } });
        _ = try f.addBrIf(gpa, bb0, e1, bb_t, &.{}, bb1, &.{});

        const k2 = try f.addIconst(gpa, bb1, .i8, 'b');
        const e2 = try f.appendInst(gpa, bb1, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = c, .b = k2 } });
        _ = try f.addBrIf(gpa, bb1, e2, bb_t, &.{}, bb2, &.{});

        const k3 = try f.addIconst(gpa, bb2, .i8, 'c');
        const e3 = try f.appendInst(gpa, bb2, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = c, .b = k3 } });
        const v_local = try f.appendInst(gpa, bb2, .zext, .i64, .{ .un = .{ .a = c } });
        _ = try f.addBrIf(gpa, bb2, e3, bb_t, &.{}, bb_f, &.{v_local});

        const r1 = try f.addIconst(gpa, bb_t, .i64, 999);
        _ = try f.addRet(gpa, bb_t, &.{r1});
        const fp = try f.addBlockParam(gpa, bb_f, .i64);
        _ = try f.addRet(gpa, bb_f, &.{fp});

        _ = try simplify_cfg.run(gpa, &f);
        try verify_mod.verify(gpa, &f);
        try testing.expectEqual(@as(u64, 999), evalSsaFunc(&f, &.{'b'}).ok);
        try testing.expectEqual(@as(u64, 'z'), evalSsaFunc(&f, &.{'z'}).ok);
    }
}

test "wave P2 Neon R1: 64-bit bitmask folding handles maxInt(u64) without overflow" {
    const gpa = testing.allocator;
    const umax = std.math.maxInt(u64);
    const vals_to_test = [_]u64{ 0, 1, umax - 3, umax - 2, umax - 1, umax };

    // 1. Short-circuit CFG `or`-chain on `.i64`: `x == umax-2 || x == umax-1 || x == umax`
    {
        var f = Func.init("cfg_bitmask_u64_max", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const bb1 = try f.addBlock(gpa);
        const bb2 = try f.addBlock(gpa);
        const bb_t = try f.addBlock(gpa);
        const bb_f = try f.addBlock(gpa);

        const x = try f.addBlockParam(gpa, bb0, .i64);
        const k1 = try f.addIconst(gpa, bb0, .i64, umax - 2);
        const e1 = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = x, .b = k1 } });
        _ = try f.addBrIf(gpa, bb0, e1, bb_t, &.{}, bb1, &.{});

        const k2 = try f.addIconst(gpa, bb1, .i64, umax - 1);
        const e2 = try f.appendInst(gpa, bb1, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = x, .b = k2 } });
        _ = try f.addBrIf(gpa, bb1, e2, bb_t, &.{}, bb2, &.{});

        const k3 = try f.addIconst(gpa, bb2, .i64, umax);
        const e3 = try f.appendInst(gpa, bb2, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = x, .b = k3 } });
        _ = try f.addBrIf(gpa, bb2, e3, bb_t, &.{}, bb_f, &.{});

        const r1 = try f.addIconst(gpa, bb_t, .i64, 1);
        _ = try f.addRet(gpa, bb_t, &.{r1});
        const r0 = try f.addIconst(gpa, bb_f, .i64, 0);
        _ = try f.addRet(gpa, bb_f, &.{r0});

        _ = try simplify_cfg.run(gpa, &f);
        try verify_mod.verify(gpa, &f);

        for (vals_to_test) |v| {
            const want: u64 = if (v >= umax - 2) 1 else 0;
            try testing.expectEqual(want, evalSsaFunc(&f, &.{v}).ok);
        }
    }

    // 2. Value-level `.i1` `bit_or` chain on `.i64`: `x == umax-2 | x == umax-1 | x == umax`
    {
        var f = Func.init("val_bitmask_u64_max", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i1);
        const bb0 = try f.addBlock(gpa);
        const x = try f.addBlockParam(gpa, bb0, .i64);
        const k1 = try f.addIconst(gpa, bb0, .i64, umax - 2);
        const k2 = try f.addIconst(gpa, bb0, .i64, umax - 1);
        const k3 = try f.addIconst(gpa, bb0, .i64, umax);
        const e1 = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = x, .b = k1 } });
        const e2 = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = x, .b = k2 } });
        const e3 = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = x, .b = k3 } });
        const o1 = try f.appendInst(gpa, bb0, .bit_or, .i1, .{ .bin = .{ .a = e1, .b = e2 } });
        const o2 = try f.appendInst(gpa, bb0, .bit_or, .i1, .{ .bin = .{ .a = o1, .b = e3 } });
        _ = try f.addRet(gpa, bb0, &.{o2});

        _ = try simplify_cfg.run(gpa, &f);
        try verify_mod.verify(gpa, &f);

        for (vals_to_test) |v| {
            const want: u64 = if (v >= umax - 2) 1 else 0;
            try testing.expectEqual(want, evalSsaFunc(&f, &.{v}).ok);
        }
    }
}

test "wave P3: licm.unrollCountedLoops unrolls cyclic shift-register and non-cyclic counted loops" {
    const gpa = testing.allocator;

    // 1. 4-variable cyclic shift-register loop (N = 16, K = 4):
    //    `d' = c; c' = b; b' = a; a' = (a +% d) ^ i; i' = i + 1; while (i' < 16)`
    //    Must pick U = 4 and preserve exact semantics.
    {
        var f = Func.init("unroll_cyclic_4", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i32);

        const bb0 = try f.addBlock(gpa);
        const bb_loop = try f.addBlock(gpa);
        const bb_exit = try f.addBlock(gpa);

        const a0 = try f.addBlockParam(gpa, bb0, .i32);
        const b0 = try f.addBlockParam(gpa, bb0, .i32);
        const c0 = try f.addBlockParam(gpa, bb0, .i32);
        const d0 = try f.addBlockParam(gpa, bb0, .i32);
        const iv0 = try f.addIconst(gpa, bb0, .i32, 0);
        const c1 = try f.addIconst(gpa, bb0, .i32, 1);
        const c16 = try f.addIconst(gpa, bb0, .i32, 16);
        _ = try f.addJmp(gpa, bb0, bb_loop, &.{ iv0, a0, b0, c0, d0 });

        const p_i = try f.addBlockParam(gpa, bb_loop, .i32);
        const p_a = try f.addBlockParam(gpa, bb_loop, .i32);
        const p_b = try f.addBlockParam(gpa, bb_loop, .i32);
        const p_c = try f.addBlockParam(gpa, bb_loop, .i32);
        const p_d = try f.addBlockParam(gpa, bb_loop, .i32);

        const sum_ad = try f.appendInst(gpa, bb_loop, .add, .i32, .{ .bin = .{ .a = p_a, .b = p_d } });
        const next_a = try f.appendInst(gpa, bb_loop, .bit_xor, .i32, .{ .bin = .{ .a = sum_ad, .b = p_i } });
        const next_i = try f.appendInst(gpa, bb_loop, .add, .i32, .{ .bin = .{ .a = p_i, .b = c1 } });
        const cond = try f.appendInst(gpa, bb_loop, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = next_i, .b = c16 } });
        _ = try f.addBrIf(gpa, bb_loop, cond, bb_loop, &.{ next_i, next_a, p_a, p_b, p_c }, bb_exit, &.{next_a});

        const res = try f.addBlockParam(gpa, bb_exit, .i32);
        _ = try f.addRet(gpa, bb_exit, &.{res});

        const before_val = evalSsaFunc(&f, &.{ 1, 2, 3, 4 }).ok;
        const orig_insts = f.blockConst(bb_loop).insts.items.len;

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        const unrolled = try licm.unrollCountedLoops(gpa, &f, &cfg);
        try testing.expectEqual(@as(u32, 1), unrolled);
        try verify_mod.verify(gpa, &f);

        // Body was cloned 4x so inst count grew substantially.
        try testing.expect(f.blockConst(bb_loop).insts.items.len >= orig_insts * 3);
        const after_val = evalSsaFunc(&f, &.{ 1, 2, 3, 4 }).ok;
        try testing.expectEqual(before_val, after_val);
    }

    // 2. Non-cyclic counted loop with stack-array recurrence `w[i] = w[i-2] + 1` (i = 2..18, N = 16):
    //    After `unrollCountedLoops` (U = 4) + `gvn.run`, local store-to-load forwarding must
    //    forward `w[i]` (iter 0) -> `w[(i+2)-2]` (iter 2) and `w[i+1]` (iter 1) -> `w[(i+3)-2]` (iter 3),
    //    cutting the 4 loads in the unrolled body down to 2!
    {
        var f = Func.init("unroll_stl_forward", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i32);

        const slot = try f.addSlot(gpa, .{ .size = 18 * 4, .alignment = 4 });
        const bb0 = try f.addBlock(gpa);
        const bb_loop = try f.addBlock(gpa);
        const bb_exit = try f.addBlock(gpa);

        const v0 = try f.addBlockParam(gpa, bb0, .i32);
        const v1 = try f.addBlockParam(gpa, bb0, .i32);
        const base = try f.appendInst(gpa, bb0, .stack_addr, .ptr, .{ .slot_off = .{ .slot = slot, .off = 0 } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = base, .val = v0, .off = 0, .flags = MemFlags.fromAlign(4) } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = base, .val = v1, .off = 4, .flags = MemFlags.fromAlign(4) } });

        const c2 = try f.addIconst(gpa, bb0, .i64, 2);
        const c1_64 = try f.addIconst(gpa, bb0, .i64, 1);
        const c1_32 = try f.addIconst(gpa, bb0, .i32, 1);
        const c18 = try f.addIconst(gpa, bb0, .i64, 18);
        const sh2 = try f.addIconst(gpa, bb0, .i64, 2);
        _ = try f.addJmp(gpa, bb0, bb_loop, &.{c2});

        const p_i = try f.addBlockParam(gpa, bb_loop, .i64);
        const im2 = try f.appendInst(gpa, bb_loop, .sub, .i64, .{ .bin = .{ .a = p_i, .b = c2 } });
        const off_r = try f.appendInst(gpa, bb_loop, .shl, .i64, .{ .bin = .{ .a = im2, .b = sh2 } });
        const ptr_r = try f.appendInst(gpa, bb_loop, .ptr_add, .ptr, .{ .bin = .{ .a = base, .b = off_r } });
        const ld = try f.appendInst(gpa, bb_loop, .load, .i32, .{ .load = .{ .ptr = ptr_r, .off = 0, .flags = MemFlags.fromAlign(4) } });
        const val = try f.appendInst(gpa, bb_loop, .add, .i32, .{ .bin = .{ .a = ld, .b = c1_32 } });
        const off_w = try f.appendInst(gpa, bb_loop, .shl, .i64, .{ .bin = .{ .a = p_i, .b = sh2 } });
        const ptr_w = try f.appendInst(gpa, bb_loop, .ptr_add, .ptr, .{ .bin = .{ .a = base, .b = off_w } });
        _ = try f.appendInst(gpa, bb_loop, .store, .void, .{ .store = .{ .ptr = ptr_w, .val = val, .off = 0, .flags = MemFlags.fromAlign(4) } });
        const next_i = try f.appendInst(gpa, bb_loop, .add, .i64, .{ .bin = .{ .a = p_i, .b = c1_64 } });
        const cond = try f.appendInst(gpa, bb_loop, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = next_i, .b = c18 } });
        _ = try f.addBrIf(gpa, bb_loop, cond, bb_loop, &.{next_i}, bb_exit, &.{val});

        const res = try f.addBlockParam(gpa, bb_exit, .i32);
        _ = try f.addRet(gpa, bb_exit, &.{res});

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        const unrolled = try licm.unrollCountedLoops(gpa, &f, &cfg);
        try testing.expectEqual(@as(u32, 1), unrolled);
        _ = try gvn.run(gpa, &f, &cfg);
        try verify_mod.verify(gpa, &f);

        // 4 iterations unrolled -> iter 2 and iter 3 loads must be forwarded from iter 0 and iter 1 stores!
        var loop_loads: usize = 0;
        for (f.blockConst(bb_loop).insts.items) |iid| {
            if (f.instConst(iid).op == .load) loop_loads += 1;
        }
        try testing.expectEqual(@as(usize, 2), loop_loads);
    }
}

test "wave P3: gvn.run distributive factoring (a & b) ^ (a & c) -> a & (b ^ c)" {
    const gpa = testing.allocator;
    var f = Func.init("distributive_xor_and", .{ .ptr_bits = 64, .endian = .little });
    defer f.deinit(gpa);
    try f.addRetType(gpa, .i32);

    const bb0 = try f.addBlock(gpa);
    const a = try f.addBlockParam(gpa, bb0, .i32);
    const b = try f.addBlockParam(gpa, bb0, .i32);
    const c = try f.addBlockParam(gpa, bb0, .i32);
    // SHA-256 maj = ((a & b) ^ (a & c)) ^ (b & c)
    const ab = try f.appendInst(gpa, bb0, .bit_and, .i32, .{ .bin = .{ .a = a, .b = b } });
    const ac = try f.appendInst(gpa, bb0, .bit_and, .i32, .{ .bin = .{ .a = c, .b = a } }); // swapped operand order
    const bc = try f.appendInst(gpa, bb0, .bit_and, .i32, .{ .bin = .{ .a = b, .b = c } });
    const x1 = try f.appendInst(gpa, bb0, .bit_xor, .i32, .{ .bin = .{ .a = ab, .b = ac } });
    const maj = try f.appendInst(gpa, bb0, .bit_xor, .i32, .{ .bin = .{ .a = x1, .b = bc } });
    _ = try f.addRet(gpa, bb0, &.{maj});

    const before_val = evalSsaFunc(&f, &.{ 0x12345678, 0x9abcdef0, 0x0fedcba9 }).ok;
    var cfg = try Cfg.compute(gpa, &f);
    defer cfg.deinit(gpa);
    _ = try gvn.run(gpa, &f, &cfg);
    try verify_mod.verify(gpa, &f);

    // Must fold `(a & b) ^ (c & a)` into `a & (b ^ c)` -> total `bit_and` count drops from 3 to 2!
    var and_count: usize = 0;
    for (f.blockConst(bb0).insts.items) |iid| {
        if (f.instConst(iid).op == .bit_and) and_count += 1;
    }
    try testing.expectEqual(@as(usize, 2), and_count);
    try testing.expectEqual(before_val, evalSsaFunc(&f, &.{ 0x12345678, 0x9abcdef0, 0x0fedcba9 }).ok);
}

test "wave P3: gvn.run recognizes 4-byte big-endian load idiom as bswap(load32)" {
    const gpa = testing.allocator;

    // 1. Clean 4-byte BE load -> must fold to `bswap(load32(p))` and remove dead byte loads.
    {
        var f = Func.init("be_load32_fold", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i32);

        const bb0 = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const c1 = try f.addIconst(gpa, bb0, .i64, 1);
        const c2 = try f.addIconst(gpa, bb0, .i64, 2);
        const c3 = try f.addIconst(gpa, bb0, .i64, 3);
        const s24 = try f.addIconst(gpa, bb0, .i32, 24);
        const s16 = try f.addIconst(gpa, bb0, .i32, 16);
        const s8 = try f.addIconst(gpa, bb0, .i32, 8);

        const b0 = try f.appendInst(gpa, bb0, .load, .i8, .{ .load = .{ .ptr = p, .off = 0, .flags = MemFlags.fromAlign(1) } });
        const z0 = try f.appendInst(gpa, bb0, .zext, .i32, .{ .un = .{ .a = b0 } });
        const sh0 = try f.appendInst(gpa, bb0, .shl, .i32, .{ .bin = .{ .a = z0, .b = s24 } });

        const p1 = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = p, .b = c1 } });
        const b1 = try f.appendInst(gpa, bb0, .load, .i8, .{ .load = .{ .ptr = p1, .off = 0, .flags = MemFlags.fromAlign(1) } });
        const z1 = try f.appendInst(gpa, bb0, .zext, .i32, .{ .un = .{ .a = b1 } });
        const sh1 = try f.appendInst(gpa, bb0, .shl, .i32, .{ .bin = .{ .a = z1, .b = s16 } });

        const p2 = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = p, .b = c2 } });
        const b2 = try f.appendInst(gpa, bb0, .load, .i8, .{ .load = .{ .ptr = p2, .off = 0, .flags = MemFlags.fromAlign(1) } });
        const z2 = try f.appendInst(gpa, bb0, .zext, .i32, .{ .un = .{ .a = b2 } });
        const sh2 = try f.appendInst(gpa, bb0, .shl, .i32, .{ .bin = .{ .a = z2, .b = s8 } });

        const p3 = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = p, .b = c3 } });
        const b3 = try f.appendInst(gpa, bb0, .load, .i8, .{ .load = .{ .ptr = p3, .off = 0, .flags = MemFlags.fromAlign(1) } });
        const z3 = try f.appendInst(gpa, bb0, .zext, .i32, .{ .un = .{ .a = b3 } });

        const o01 = try f.appendInst(gpa, bb0, .bit_or, .i32, .{ .bin = .{ .a = sh0, .b = sh1 } });
        const o012 = try f.appendInst(gpa, bb0, .bit_or, .i32, .{ .bin = .{ .a = o01, .b = sh2 } });
        const o0123 = try f.appendInst(gpa, bb0, .bit_or, .i32, .{ .bin = .{ .a = o012, .b = z3 } });
        _ = try f.addRet(gpa, bb0, &.{o0123});

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        _ = try gvn.run(gpa, &f, &cfg);
        try verify_mod.verify(gpa, &f);

        var bswap_count: usize = 0;
        var load32_count: usize = 0;
        var load8_count: usize = 0;
        for (f.blockConst(bb0).insts.items) |iid| {
            const inst = f.instConst(iid);
            if (inst.op == .bswap and inst.ty == .i32) bswap_count += 1;
            if (inst.op == .load and inst.ty == .i32) load32_count += 1;
            if (inst.op == .load and inst.ty == .i8) load8_count += 1;
        }
        try testing.expectEqual(@as(usize, 1), bswap_count);
        try testing.expectEqual(@as(usize, 1), load32_count);
        try testing.expectEqual(@as(usize, 0), load8_count);
    }

    // 2. Intervening store between byte 0 and byte 3 MUST inhibit folding!
    {
        var f = Func.init("be_load32_inhibited", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i32);

        const bb0 = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const q = try f.addBlockParam(gpa, bb0, .ptr);
        const zbyte = try f.addIconst(gpa, bb0, .i8, 0);
        const s24 = try f.addIconst(gpa, bb0, .i32, 24);
        const s16 = try f.addIconst(gpa, bb0, .i32, 16);
        const s8 = try f.addIconst(gpa, bb0, .i32, 8);

        const b0 = try f.appendInst(gpa, bb0, .load, .i8, .{ .load = .{ .ptr = p, .off = 0, .flags = MemFlags.fromAlign(1) } });
        const z0 = try f.appendInst(gpa, bb0, .zext, .i32, .{ .un = .{ .a = b0 } });
        const sh0 = try f.appendInst(gpa, bb0, .shl, .i32, .{ .bin = .{ .a = z0, .b = s24 } });

        // Intervening potentially-aliasing store!
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = q, .val = zbyte, .off = 0, .flags = MemFlags.fromAlign(1) } });

        const b1 = try f.appendInst(gpa, bb0, .load, .i8, .{ .load = .{ .ptr = p, .off = 1, .flags = MemFlags.fromAlign(1) } });
        const z1 = try f.appendInst(gpa, bb0, .zext, .i32, .{ .un = .{ .a = b1 } });
        const sh1 = try f.appendInst(gpa, bb0, .shl, .i32, .{ .bin = .{ .a = z1, .b = s16 } });
        const b2 = try f.appendInst(gpa, bb0, .load, .i8, .{ .load = .{ .ptr = p, .off = 2, .flags = MemFlags.fromAlign(1) } });
        const z2 = try f.appendInst(gpa, bb0, .zext, .i32, .{ .un = .{ .a = b2 } });
        const sh2 = try f.appendInst(gpa, bb0, .shl, .i32, .{ .bin = .{ .a = z2, .b = s8 } });
        const b3 = try f.appendInst(gpa, bb0, .load, .i8, .{ .load = .{ .ptr = p, .off = 3, .flags = MemFlags.fromAlign(1) } });
        const z3 = try f.appendInst(gpa, bb0, .zext, .i32, .{ .un = .{ .a = b3 } });

        const o01 = try f.appendInst(gpa, bb0, .bit_or, .i32, .{ .bin = .{ .a = sh0, .b = sh1 } });
        const o012 = try f.appendInst(gpa, bb0, .bit_or, .i32, .{ .bin = .{ .a = o01, .b = sh2 } });
        const o0123 = try f.appendInst(gpa, bb0, .bit_or, .i32, .{ .bin = .{ .a = o012, .b = z3 } });
        _ = try f.addRet(gpa, bb0, &.{o0123});

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        _ = try gvn.run(gpa, &f, &cfg);
        try verify_mod.verify(gpa, &f);

        var bswap_count: usize = 0;
        for (f.blockConst(bb0).insts.items) |iid| {
            if (f.instConst(iid).op == .bswap) bswap_count += 1;
        }
        try testing.expectEqual(@as(usize, 0), bswap_count);
    }
}

test "wave P3: licm.rotateLoops handles multi-latch loops and br_if preheaders" {
    const gpa = testing.allocator;

    // 1. Multi-latch loop (3 latches ending in `jmp hdr`, like `scanJsonFnv1a` string loop):
    //    hdr(i, acc): if (i < n) goto body else goto exit(acc)
    //    body: if ((i & 1) == 0) goto latch_even else goto latch_odd_check
    //    latch_odd_check: if ((i & 3) == 1) goto latch_odd1 else goto latch_odd3
    //    All 3 latches jump back to `hdr` with different `(next_i, next_acc)`.
    {
        var f = Func.init("rotate_multi_latch_3", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);

        const bb0 = try f.addBlock(gpa);
        const bb_hdr = try f.addBlock(gpa);
        const bb_body = try f.addBlock(gpa);
        const bb_l0 = try f.addBlock(gpa);
        const bb_odd = try f.addBlock(gpa);
        const bb_l1 = try f.addBlock(gpa);
        const bb_l2 = try f.addBlock(gpa);
        const bb_exit = try f.addBlock(gpa);

        const n = try f.addBlockParam(gpa, bb0, .i64);
        const c0 = try f.addIconst(gpa, bb0, .i64, 0);
        const c1 = try f.addIconst(gpa, bb0, .i64, 1);
        const c2 = try f.addIconst(gpa, bb0, .i64, 2);
        const c3 = try f.addIconst(gpa, bb0, .i64, 3);
        const c10 = try f.addIconst(gpa, bb0, .i64, 10);
        _ = try f.addJmp(gpa, bb0, bb_hdr, &.{ c0, c0 });

        const p_i = try f.addBlockParam(gpa, bb_hdr, .i64);
        const p_acc = try f.addBlockParam(gpa, bb_hdr, .i64);
        const cond = try f.appendInst(gpa, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = p_i, .b = n } });
        _ = try f.addBrIf(gpa, bb_hdr, cond, bb_body, &.{}, bb_exit, &.{p_acc});

        const low1 = try f.appendInst(gpa, bb_body, .bit_and, .i64, .{ .bin = .{ .a = p_i, .b = c1 } });
        const is_even = try f.appendInst(gpa, bb_body, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = low1, .b = c0 } });
        _ = try f.addBrIf(gpa, bb_body, is_even, bb_l0, &.{}, bb_odd, &.{});

        // Latch 0 (even)
        const l0_i = try f.appendInst(gpa, bb_l0, .add, .i64, .{ .bin = .{ .a = p_i, .b = c1 } });
        const l0_acc = try f.appendInst(gpa, bb_l0, .add, .i64, .{ .bin = .{ .a = p_acc, .b = c1 } });
        _ = try f.addJmp(gpa, bb_l0, bb_hdr, &.{ l0_i, l0_acc });

        const low3 = try f.appendInst(gpa, bb_odd, .bit_and, .i64, .{ .bin = .{ .a = p_i, .b = c3 } });
        const is_1 = try f.appendInst(gpa, bb_odd, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = low3, .b = c1 } });
        _ = try f.addBrIf(gpa, bb_odd, is_1, bb_l1, &.{}, bb_l2, &.{});

        // Latch 1 (i % 4 == 1)
        const l1_i = try f.appendInst(gpa, bb_l1, .add, .i64, .{ .bin = .{ .a = p_i, .b = c2 } });
        const l1_acc = try f.appendInst(gpa, bb_l1, .add, .i64, .{ .bin = .{ .a = p_acc, .b = c10 } });
        _ = try f.addJmp(gpa, bb_l1, bb_hdr, &.{ l1_i, l1_acc });

        // Latch 2 (i % 4 == 3)
        const l2_i = try f.appendInst(gpa, bb_l2, .add, .i64, .{ .bin = .{ .a = p_i, .b = c1 } });
        const l2_acc = try f.appendInst(gpa, bb_l2, .add, .i64, .{ .bin = .{ .a = p_acc, .b = c3 } });
        _ = try f.addJmp(gpa, bb_l2, bb_hdr, &.{ l2_i, l2_acc });

        const res = try f.addBlockParam(gpa, bb_exit, .i64);
        _ = try f.addRet(gpa, bb_exit, &.{res});

        const before_0 = evalSsaFunc(&f, &.{0}).ok;
        const before_11 = evalSsaFunc(&f, &.{11}).ok;

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        const rotated = try licm.rotateLoops(gpa, &f, &cfg);
        try testing.expectEqual(@as(u32, 1), rotated);

        // Original header must be detached; all 3 latches must now end in `br_if`!
        try testing.expectEqual(@as(usize, 0), f.blockConst(bb_hdr).insts.items.len);
        try testing.expectEqual(ir.Opcode.br_if, f.instConst(f.blockConst(bb_l0).terminator().?).op);
        try testing.expectEqual(ir.Opcode.br_if, f.instConst(f.blockConst(bb_l1).terminator().?).op);
        try testing.expectEqual(ir.Opcode.br_if, f.instConst(f.blockConst(bb_l2).terminator().?).op);

        _ = try simplify_cfg.run(gpa, &f);
        try verify_mod.verify(gpa, &f);

        try testing.expectEqual(before_0, evalSsaFunc(&f, &.{0}).ok);
        try testing.expectEqual(before_11, evalSsaFunc(&f, &.{11}).ok);
    }

    // 2. Single-latch loop entered via `br_if` preheader (`bb0: br_if(flag, hdr, done)`):
    {
        var f = Func.init("rotate_br_if_preheader", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);

        const bb0 = try f.addBlock(gpa);
        const bb_hdr = try f.addBlock(gpa);
        const bb_body = try f.addBlock(gpa);
        const bb_exit = try f.addBlock(gpa);

        const flag = try f.addBlockParam(gpa, bb0, .i1);
        const n = try f.addBlockParam(gpa, bb0, .i64);
        const c0 = try f.addIconst(gpa, bb0, .i64, 0);
        const c1 = try f.addIconst(gpa, bb0, .i64, 1);
        _ = try f.addBrIf(gpa, bb0, flag, bb_hdr, &.{c0}, bb_exit, &.{c0});

        const p_i = try f.addBlockParam(gpa, bb_hdr, .i64);
        const cond = try f.appendInst(gpa, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = p_i, .b = n } });
        _ = try f.addBrIf(gpa, bb_hdr, cond, bb_body, &.{}, bb_exit, &.{p_i});

        const next_i = try f.appendInst(gpa, bb_body, .add, .i64, .{ .bin = .{ .a = p_i, .b = c1 } });
        _ = try f.addJmp(gpa, bb_body, bb_hdr, &.{next_i});

        const res = try f.addBlockParam(gpa, bb_exit, .i64);
        _ = try f.addRet(gpa, bb_exit, &.{res});

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        const rotated = try licm.rotateLoops(gpa, &f, &cfg);
        try testing.expectEqual(@as(u32, 1), rotated);
        _ = try simplify_cfg.run(gpa, &f);
        try verify_mod.verify(gpa, &f);

        try testing.expectEqual(@as(u64, 0), evalSsaFunc(&f, &.{ 0, 5 }).ok);
        try testing.expectEqual(@as(u64, 0), evalSsaFunc(&f, &.{ 1, 0 }).ok);
        try testing.expectEqual(@as(u64, 5), evalSsaFunc(&f, &.{ 1, 5 }).ok);
    }
}

test "wave P3: mach_licm hoists GP is_hoistable across br_if preheader without hoisting FP/YMM" {
    const gpa = testing.allocator;
    const dummy_target: mach.TargetDesc = .{
        .gp_allocatable = 0x00ff,
        .fp_allocatable = 0xff00,
        .gp_caller_saved = 0x00ff,
        .gp_callee_saved = 0,
        .fp_caller_saved = 0xff00,
        .fp_callee_saved = 0,
        .scratch_gp = mach.PhysReg.fromIndex(16),
        .scratch_fp = mach.PhysReg.fromIndex(17),
    };

    var vf = mach.VFunc.init("mach_licm_br_if_pre", dummy_target);
    defer vf.deinit(gpa);

    const bb_pre = try vf.addBlock(gpa);
    const bb_loop = try vf.addBlock(gpa);
    const bb_exit = try vf.addBlock(gpa);

    const v_gp_hoist = try vf.addVReg(gpa, .gp, 8);
    const v_fp_hoist = try vf.addVReg(gpa, .fp, 32);
    const v_cond = try vf.addVReg(gpa, .gp, 1);

    // Preheader ends in `br_if` (2 successors: bb_loop and bb_exit)
    _ = try vf.appendInst(gpa, bb_pre, 1, &.{.{ .vreg = v_cond, .kind = .def }}, .{});
    _ = try vf.appendInst(gpa, bb_pre, 2, &.{.{ .vreg = v_cond, .kind = .use }}, .{ .flags = .{ .is_terminator = true } });
    try vf.addEdge(gpa, bb_pre, bb_loop, &.{});
    try vf.addEdge(gpa, bb_pre, bb_exit, &.{});

    // Loop body has one GP is_hoistable (e.g. lea_table_base/sym_addr) and one 32B FP is_hoistable (YMM)
    const gp_iid = try vf.appendInst(gpa, bb_loop, 10, &.{.{ .vreg = v_gp_hoist, .kind = .def }}, .{ .flags = .{ .is_hoistable = true } });
    const fp_iid = try vf.appendInst(gpa, bb_loop, 11, &.{.{ .vreg = v_fp_hoist, .kind = .def }}, .{ .flags = .{ .is_hoistable = true } });
    _ = try vf.appendInst(gpa, bb_loop, 2, &.{.{ .vreg = v_cond, .kind = .use }}, .{ .flags = .{ .is_terminator = true } });
    try vf.addEdge(gpa, bb_loop, bb_loop, &.{});
    try vf.addEdge(gpa, bb_loop, bb_exit, &.{});

    _ = try vf.appendInst(gpa, bb_exit, 3, &.{}, .{ .flags = .{ .is_terminator = true, .is_ret = true } });

    const stats = try mach_licm.run(gpa, &vf);
    try testing.expectEqual(@as(u32, 1), stats.insts_hoisted);

    // GP hoistable inst moved to bb_pre; 32B FP/YMM hoistable inst stayed in bb_loop!
    var gp_in_pre = false;
    for (vf.blockConst(bb_pre).insts.items) |iid| {
        if (iid == gp_iid) gp_in_pre = true;
    }
    var fp_in_loop = false;
    for (vf.blockConst(bb_loop).insts.items) |iid| {
        if (iid == fp_iid) fp_in_loop = true;
    }
    try testing.expect(gp_in_pre);
    try testing.expect(fp_in_loop);
}

test "wave P3: gvn bswap32 on scaled+offset addresses and rotateLoops on br_if latches" {
    const gpa = testing.allocator;

    // 1. `block[i * 4 + 0..3]` using `ptr_add(p, add(shl(i, 2), k))` must fold to `bswap(load32)`.
    {
        var f = Func.init("be_load32_scaled_off", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i32);

        const bb0 = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const i = try f.addBlockParam(gpa, bb0, .i64);
        const sh2 = try f.addIconst(gpa, bb0, .i64, 2);
        const c1 = try f.addIconst(gpa, bb0, .i64, 1);
        const c2 = try f.addIconst(gpa, bb0, .i64, 2);
        const c3 = try f.addIconst(gpa, bb0, .i64, 3);
        const s24 = try f.addIconst(gpa, bb0, .i32, 24);
        const s16 = try f.addIconst(gpa, bb0, .i32, 16);
        const s8 = try f.addIconst(gpa, bb0, .i32, 8);

        const off0 = try f.appendInst(gpa, bb0, .shl, .i64, .{ .bin = .{ .a = i, .b = sh2 } });
        const p0 = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = p, .b = off0 } });
        const b0 = try f.appendInst(gpa, bb0, .load, .i8, .{ .load = .{ .ptr = p0, .off = 0, .flags = MemFlags.fromAlign(1) } });
        const z0 = try f.appendInst(gpa, bb0, .zext, .i32, .{ .un = .{ .a = b0 } });
        const sh0 = try f.appendInst(gpa, bb0, .shl, .i32, .{ .bin = .{ .a = z0, .b = s24 } });

        const off1 = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = off0, .b = c1 } });
        const p1 = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = p, .b = off1 } });
        const b1 = try f.appendInst(gpa, bb0, .load, .i8, .{ .load = .{ .ptr = p1, .off = 0, .flags = MemFlags.fromAlign(1) } });
        const z1 = try f.appendInst(gpa, bb0, .zext, .i32, .{ .un = .{ .a = b1 } });
        const sh1 = try f.appendInst(gpa, bb0, .shl, .i32, .{ .bin = .{ .a = z1, .b = s16 } });

        const off2 = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = off0, .b = c2 } });
        const p2 = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = p, .b = off2 } });
        const b2 = try f.appendInst(gpa, bb0, .load, .i8, .{ .load = .{ .ptr = p2, .off = 0, .flags = MemFlags.fromAlign(1) } });
        const z2 = try f.appendInst(gpa, bb0, .zext, .i32, .{ .un = .{ .a = b2 } });
        const sh2_v = try f.appendInst(gpa, bb0, .shl, .i32, .{ .bin = .{ .a = z2, .b = s8 } });

        const off3 = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = off0, .b = c3 } });
        const p3 = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = p, .b = off3 } });
        const b3 = try f.appendInst(gpa, bb0, .load, .i8, .{ .load = .{ .ptr = p3, .off = 0, .flags = MemFlags.fromAlign(1) } });
        const z3 = try f.appendInst(gpa, bb0, .zext, .i32, .{ .un = .{ .a = b3 } });

        const o01 = try f.appendInst(gpa, bb0, .bit_or, .i32, .{ .bin = .{ .a = sh0, .b = sh1 } });
        const o012 = try f.appendInst(gpa, bb0, .bit_or, .i32, .{ .bin = .{ .a = o01, .b = sh2_v } });
        const o0123 = try f.appendInst(gpa, bb0, .bit_or, .i32, .{ .bin = .{ .a = o012, .b = z3 } });
        _ = try f.addRet(gpa, bb0, &.{o0123});

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        _ = try gvn.run(gpa, &f, &cfg);
        try verify_mod.verify(gpa, &f);

        var bswap_count: usize = 0;
        var load8_count: usize = 0;
        for (f.blockConst(bb0).insts.items) |iid| {
            const inst = f.instConst(iid);
            if (inst.op == .bswap) bswap_count += 1;
            if (inst.op == .load and inst.ty == .i8) load8_count += 1;
        }
        try testing.expectEqual(@as(usize, 1), bswap_count);
        try testing.expectEqual(@as(usize, 0), load8_count);
    }

    // 2. Multi-latch loop where one latch ends in `br_if(..., hdr)` (like `scanJsonFnv1a` escape-eof):
    {
        var f = Func.init("rotate_br_if_latch", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);

        const bb0 = try f.addBlock(gpa);
        const bb_hdr = try f.addBlock(gpa);
        const bb_body = try f.addBlock(gpa);
        const bb_esc = try f.addBlock(gpa);
        const bb_esc_in = try f.addBlock(gpa);
        const bb_norm = try f.addBlock(gpa);
        const bb_exit = try f.addBlock(gpa);

        const n = try f.addBlockParam(gpa, bb0, .i64);
        const c0 = try f.addIconst(gpa, bb0, .i64, 0);
        const c1 = try f.addIconst(gpa, bb0, .i64, 1);
        const c2 = try f.addIconst(gpa, bb0, .i64, 2);
        const c7 = try f.addIconst(gpa, bb0, .i64, 7);
        _ = try f.addJmp(gpa, bb0, bb_hdr, &.{ c0, c0 });

        const p_i = try f.addBlockParam(gpa, bb_hdr, .i64);
        const p_acc = try f.addBlockParam(gpa, bb_hdr, .i64);
        const cond = try f.appendInst(gpa, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = p_i, .b = n } });
        _ = try f.addBrIf(gpa, bb_hdr, cond, bb_body, &.{}, bb_exit, &.{p_acc});

        const next_i = try f.appendInst(gpa, bb_body, .add, .i64, .{ .bin = .{ .a = p_i, .b = c1 } });
        const low1 = try f.appendInst(gpa, bb_body, .bit_and, .i64, .{ .bin = .{ .a = p_i, .b = c1 } });
        const is_esc = try f.appendInst(gpa, bb_body, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = low1, .b = c1 } });
        _ = try f.addBrIf(gpa, bb_body, is_esc, bb_esc, &.{}, bb_norm, &.{});

        // `bb_esc` ends in `br_if(next_i < n, bb_esc_in, bb_hdr(next_i, p_acc))` — a `br_if` latch!
        const has_more = try f.appendInst(gpa, bb_esc, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = next_i, .b = n } });
        _ = try f.addBrIf(gpa, bb_esc, has_more, bb_esc_in, &.{}, bb_hdr, &.{ next_i, p_acc });

        const esc_i = try f.appendInst(gpa, bb_esc_in, .add, .i64, .{ .bin = .{ .a = next_i, .b = c1 } });
        const esc_acc = try f.appendInst(gpa, bb_esc_in, .add, .i64, .{ .bin = .{ .a = p_acc, .b = c7 } });
        _ = try f.addJmp(gpa, bb_esc_in, bb_hdr, &.{ esc_i, esc_acc });

        const norm_acc = try f.appendInst(gpa, bb_norm, .add, .i64, .{ .bin = .{ .a = p_acc, .b = c2 } });
        _ = try f.addJmp(gpa, bb_norm, bb_hdr, &.{ next_i, norm_acc });

        const res = try f.addBlockParam(gpa, bb_exit, .i64);
        _ = try f.addRet(gpa, bb_exit, &.{res});

        const before_5 = evalSsaFunc(&f, &.{5}).ok;
        const before_6 = evalSsaFunc(&f, &.{6}).ok;

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        const rotated = try licm.rotateLoops(gpa, &f, &cfg);
        try testing.expectEqual(@as(u32, 1), rotated);
        _ = try simplify_cfg.run(gpa, &f);
        try verify_mod.verify(gpa, &f);

        try testing.expectEqual(before_5, evalSsaFunc(&f, &.{5}).ok);
        try testing.expectEqual(before_6, evalSsaFunc(&f, &.{6}).ok);
    }
}

test "wave P3 Neon R1: nested rotateLoops recomputes CFG per loop, 32-bit ptr wraparound aliasing, and volatile vload_ext barrier" {
    const gpa = testing.allocator;

    // Finding 1: Nested outer + inner loops where outer has a `br_if` latch that creates a
    // `split_bb` referencing an inner-loop value; `rotateLoops` must recompute `Cfg` after
    // each rotated loop so `cfg.rpo` never misses `split_bb`.
    {
        var f = Func.init("rotate_nested_br_if_latch", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);

        const bb0 = try f.addBlock(gpa);
        const bb_ohdr = try f.addBlock(gpa);
        const bb_obody = try f.addBlock(gpa);
        const bb_ihdr = try f.addBlock(gpa);
        const bb_ibody = try f.addBlock(gpa);
        const bb_iexit = try f.addBlock(gpa);
        const bb_oalt = try f.addBlock(gpa);
        const bb_oexit = try f.addBlock(gpa);

        const n = try f.addBlockParam(gpa, bb0, .i64);
        const c0 = try f.addIconst(gpa, bb0, .i64, 0);
        const c1 = try f.addIconst(gpa, bb0, .i64, 1);
        const c2 = try f.addIconst(gpa, bb0, .i64, 2);
        _ = try f.addJmp(gpa, bb0, bb_ohdr, &.{ c0, c0 });

        // Outer header
        const oi = try f.addBlockParam(gpa, bb_ohdr, .i64);
        const oacc = try f.addBlockParam(gpa, bb_ohdr, .i64);
        const ocond = try f.appendInst(gpa, bb_ohdr, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = oi, .b = n } });
        _ = try f.addBrIf(gpa, bb_ohdr, ocond, bb_obody, &.{}, bb_oexit, &.{oacc});

        // Outer body enters inner loop
        _ = try f.addJmp(gpa, bb_obody, bb_ihdr, &.{ c0, oacc });

        // Inner header
        const ii = try f.addBlockParam(gpa, bb_ihdr, .i64);
        const iacc = try f.addBlockParam(gpa, bb_ihdr, .i64);
        const icond = try f.appendInst(gpa, bb_ihdr, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = ii, .b = c2 } });
        _ = try f.addBrIf(gpa, bb_ihdr, icond, bb_ibody, &.{}, bb_iexit, &.{});

        // Inner body
        const ii_next = try f.appendInst(gpa, bb_ibody, .add, .i64, .{ .bin = .{ .a = ii, .b = c1 } });
        const iacc_next = try f.appendInst(gpa, bb_ibody, .add, .i64, .{ .bin = .{ .a = iacc, .b = c1 } });
        _ = try f.addJmp(gpa, bb_ibody, bb_ihdr, &.{ ii_next, iacc_next });

        // Inner exit uses `iacc` (defined in `bb_ihdr`!) directly in a `br_if` backedge to `bb_ohdr`!
        const oi_next = try f.appendInst(gpa, bb_iexit, .add, .i64, .{ .bin = .{ .a = oi, .b = c1 } });
        const low1 = try f.appendInst(gpa, bb_iexit, .bit_and, .i64, .{ .bin = .{ .a = oi, .b = c1 } });
        const is_even = try f.appendInst(gpa, bb_iexit, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = low1, .b = c0 } });
        _ = try f.addBrIf(gpa, bb_iexit, is_even, bb_ohdr, &.{ oi_next, iacc }, bb_oalt, &.{});

        const oalt_acc = try f.appendInst(gpa, bb_oalt, .add, .i64, .{ .bin = .{ .a = iacc, .b = c2 } });
        _ = try f.addJmp(gpa, bb_oalt, bb_ohdr, &.{ oi_next, oalt_acc });

        const ores = try f.addBlockParam(gpa, bb_oexit, .i64);
        _ = try f.addRet(gpa, bb_oexit, &.{ores});

        const before_3 = evalSsaFunc(&f, &.{3}).ok;
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        const rotated = try licm.rotateLoops(gpa, &f, &cfg);
        try testing.expectEqual(@as(u32, 2), rotated);
        _ = try simplify_cfg.run(gpa, &f);
        try verify_mod.verify(gpa, &f);
        try testing.expectEqual(before_3, evalSsaFunc(&f, &.{3}).ok);
    }

    // Finding 4: On 32-bit targets (`ptr_bits = 32`), `add(.i32, i, 0xffff_ffff)` and
    // `sub(.i32, i, 1)` are identical mod 2^32 (aliasing!). Storing to `p2` between two loads
    // from `p1` MUST NOT treat them as disjoint or forward the stale first load!
    {
        var f = Func.init("gvn_ptr32_wrap_alias", .{ .ptr_bits = 32, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i32);

        const bb0 = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const i = try f.addBlockParam(gpa, bb0, .i32);
        const val = try f.addBlockParam(gpa, bb0, .i32);
        const c_max32 = try f.addIconst(gpa, bb0, .i32, 0xffff_ffff);
        const c_1 = try f.addIconst(gpa, bb0, .i32, 1);

        const idx1 = try f.appendInst(gpa, bb0, .add, .i32, .{ .bin = .{ .a = i, .b = c_max32 } });
        const p1 = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = p, .b = idx1 } });
        const ld1 = try f.appendInst(gpa, bb0, .load, .i32, .{ .load = .{ .ptr = p1, .off = 0, .flags = MemFlags.fromAlign(4) } });

        const idx2 = try f.appendInst(gpa, bb0, .sub, .i32, .{ .bin = .{ .a = i, .b = c_1 } });
        const p2 = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = p, .b = idx2 } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = p2, .val = val, .off = 0, .flags = MemFlags.fromAlign(4) } });

        const ld2 = try f.appendInst(gpa, bb0, .load, .i32, .{ .load = .{ .ptr = p1, .off = 0, .flags = MemFlags.fromAlign(4) } });
        const sum = try f.appendInst(gpa, bb0, .add, .i32, .{ .bin = .{ .a = ld1, .b = ld2 } });
        _ = try f.addRet(gpa, bb0, &.{sum});

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        _ = try gvn.run(gpa, &f, &cfg);
        try verify_mod.verify(gpa, &f);

        // `ld2` MUST NOT be forwarded to `ld1` (which would leave `sum = add(ld1, ld1)`)!
        const sum_inst = f.instConst(sum);
        try testing.expect(sum_inst.data.bin.a != sum_inst.data.bin.b or sum_inst.data.bin.a != ld1);
    }

    // Finding 5: Volatile `.vload_ext` acts as a memory barrier that must inhibit BOTH
    // intra-block store-to-load forwarding AND `tryFoldBeLoad32` coalescing across it!
    {
        var f = Func.init("gvn_volatile_vload_ext_barrier", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i32);

        const bb0 = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const q = try f.addBlockParam(gpa, bb0, .ptr);
        const v_in = try f.addBlockParam(gpa, bb0, .i32);
        const s24 = try f.addIconst(gpa, bb0, .i32, 24);
        const s16 = try f.addIconst(gpa, bb0, .i32, 16);
        const s8 = try f.addIconst(gpa, bb0, .i32, 8);

        // Store `v_in` to `p`, load byte 0, then execute volatile `.vload_ext`, then load `p` and bytes 1..3.
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = p, .val = v_in, .off = 0, .flags = MemFlags.fromAlign(4) } });
        const b0 = try f.appendInst(gpa, bb0, .load, .i8, .{ .load = .{ .ptr = p, .off = 0, .flags = MemFlags.fromAlign(1) } });
        const z0 = try f.appendInst(gpa, bb0, .zext, .i32, .{ .un = .{ .a = b0 } });
        const sh0 = try f.appendInst(gpa, bb0, .shl, .i32, .{ .bin = .{ .a = z0, .b = s24 } });

        var vflags = MemFlags.fromAlign(1);
        vflags.is_volatile = true;
        _ = try f.appendInst(gpa, bb0, .vload_ext, .v128, .{ .vload_ext = .{
            .ptr = q,
            .off = 0,
            .src_elem = .i8,
            .dst_elem = .i32,
            .signed = false,
            .flags = vflags,
        } });

        // This load from `p` MUST NOT be forwarded to `v_in` across volatile `vload_ext`!
        const ld_after = try f.appendInst(gpa, bb0, .load, .i32, .{ .load = .{ .ptr = p, .off = 0, .flags = MemFlags.fromAlign(4) } });

        const b1 = try f.appendInst(gpa, bb0, .load, .i8, .{ .load = .{ .ptr = p, .off = 1, .flags = MemFlags.fromAlign(1) } });
        const z1 = try f.appendInst(gpa, bb0, .zext, .i32, .{ .un = .{ .a = b1 } });
        const sh1 = try f.appendInst(gpa, bb0, .shl, .i32, .{ .bin = .{ .a = z1, .b = s16 } });
        const b2 = try f.appendInst(gpa, bb0, .load, .i8, .{ .load = .{ .ptr = p, .off = 2, .flags = MemFlags.fromAlign(1) } });
        const z2 = try f.appendInst(gpa, bb0, .zext, .i32, .{ .un = .{ .a = b2 } });
        const sh2 = try f.appendInst(gpa, bb0, .shl, .i32, .{ .bin = .{ .a = z2, .b = s8 } });
        const b3 = try f.appendInst(gpa, bb0, .load, .i8, .{ .load = .{ .ptr = p, .off = 3, .flags = MemFlags.fromAlign(1) } });
        const z3 = try f.appendInst(gpa, bb0, .zext, .i32, .{ .un = .{ .a = b3 } });

        const o01 = try f.appendInst(gpa, bb0, .bit_or, .i32, .{ .bin = .{ .a = sh0, .b = sh1 } });
        const o012 = try f.appendInst(gpa, bb0, .bit_or, .i32, .{ .bin = .{ .a = o01, .b = sh2 } });
        const o0123 = try f.appendInst(gpa, bb0, .bit_or, .i32, .{ .bin = .{ .a = o012, .b = z3 } });
        const ret_v = try f.appendInst(gpa, bb0, .add, .i32, .{ .bin = .{ .a = ld_after, .b = o0123 } });
        _ = try f.addRet(gpa, bb0, &.{ret_v});

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        _ = try gvn.run(gpa, &f, &cfg);
        try verify_mod.verify(gpa, &f);

        var has_ld_after = false;
        var bswap_count: usize = 0;
        for (f.blockConst(bb0).insts.items) |iid| {
            if (iid == ld_after) has_ld_after = true;
            if (f.instConst(iid).op == .bswap) bswap_count += 1;
        }
        try testing.expect(has_ld_after);
        try testing.expectEqual(@as(usize, 0), bswap_count);
    }
}

test "wave P3 Neon R2: rotateLoops terminates in 1 round on 2-exit loops and 32-bit isProvenDisjoint handles i32 end wrap" {
    const gpa = testing.allocator;

    // Finding 1: 2-exit loop (`while (i < n) { if (i == target) break; i += 1; }`).
    // After 1 rotation, all latches are `.br_if`; `rotateLoops` MUST stop at 1 rotation
    // (NOT ping-pong 64 rounds creating 128 split blocks!).
    {
        var f = Func.init("rotate_2exit_no_pingpong", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);

        const bb0 = try f.addBlock(gpa);
        const bb_hdr = try f.addBlock(gpa);
        const bb_body = try f.addBlock(gpa);
        const bb_latch = try f.addBlock(gpa);
        const bb_exit = try f.addBlock(gpa);

        const n = try f.addBlockParam(gpa, bb0, .i64);
        const target = try f.addBlockParam(gpa, bb0, .i64);
        const c0 = try f.addIconst(gpa, bb0, .i64, 0);
        const c1 = try f.addIconst(gpa, bb0, .i64, 1);
        _ = try f.addJmp(gpa, bb0, bb_hdr, &.{c0});

        const p_i = try f.addBlockParam(gpa, bb_hdr, .i64);
        const cond = try f.appendInst(gpa, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = p_i, .b = n } });
        _ = try f.addBrIf(gpa, bb_hdr, cond, bb_body, &.{}, bb_exit, &.{p_i});

        const eq_t = try f.appendInst(gpa, bb_body, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = p_i, .b = target } });
        _ = try f.addBrIf(gpa, bb_body, eq_t, bb_exit, &.{p_i}, bb_latch, &.{});

        const next_i = try f.appendInst(gpa, bb_latch, .add, .i64, .{ .bin = .{ .a = p_i, .b = c1 } });
        _ = try f.addJmp(gpa, bb_latch, bb_hdr, &.{next_i});

        const res = try f.addBlockParam(gpa, bb_exit, .i64);
        _ = try f.addRet(gpa, bb_exit, &.{res});

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        const rotated = try licm.rotateLoops(gpa, &f, &cfg);
        try testing.expectEqual(@as(u32, 1), rotated);
        _ = try simplify_cfg.run(gpa, &f);
        try verify_mod.verify(gpa, &f);
        try testing.expect(f.blocks.items.len <= 8);
        try testing.expectEqual(@as(u64, 4), evalSsaFunc(&f, &.{ 10, 4 }).ok);
        try testing.expectEqual(@as(u64, 10), evalSsaFunc(&f, &.{ 10, 99 }).ok);
    }

    // Finding 2: On 32-bit targets (`ptr_bits = 32`), `p + 0x7fff_fffe` (size 4, wraps to
    // `0x8000_0002`) overlaps `p + 0x8000_0000` (signed `-0x8000_0000`, size 4).
    // `CanonAddr.isProvenDisjoint` MUST NOT treat them as disjoint or forward stale `ld1`!
    {
        var f = Func.init("gvn_ptr32_end_wrap_overlap", .{ .ptr_bits = 32, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i32);

        const bb0 = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const val = try f.addBlockParam(gpa, bb0, .i32);
        const off_a = try f.addIconst(gpa, bb0, .i32, 0x7fff_fffe);
        const off_b = try f.addIconst(gpa, bb0, .i32, 0x8000_0000);

        const pa = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = p, .b = off_a } });
        const pb = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = p, .b = off_b } });

        const ld1 = try f.appendInst(gpa, bb0, .load, .i32, .{ .load = .{ .ptr = pa, .off = 0, .flags = MemFlags.fromAlign(1) } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = pb, .val = val, .off = 0, .flags = MemFlags.fromAlign(1) } });
        const ld2 = try f.appendInst(gpa, bb0, .load, .i32, .{ .load = .{ .ptr = pa, .off = 0, .flags = MemFlags.fromAlign(1) } });
        const sum = try f.appendInst(gpa, bb0, .add, .i32, .{ .bin = .{ .a = ld1, .b = ld2 } });
        _ = try f.addRet(gpa, bb0, &.{sum});

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        _ = try gvn.run(gpa, &f, &cfg);
        try verify_mod.verify(gpa, &f);

        const sum_inst = f.instConst(sum);
        try testing.expect(sum_inst.data.bin.a != sum_inst.data.bin.b);
    }
}

test "licm: P4 promoteLoopMemory, br_table promotion, and per-loop reducibility" {
    const gpa = testing.allocator;

    // 1. Full scalar promotion: uncaptured stack slot loaded & stored unconditionally in a loop
    //    with a shared exit block. Must hoist initial load to preheader, remove both load & store
    //    from the loop body, sink the store to the loop exit edge, and preserve exact semantics.
    {
        var f = Func.init("p4_promote_mem_slot", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);

        const slot = try f.addSlot(gpa, .{ .size = 8, .alignment = 8 });
        const bb0 = try f.addBlock(gpa);
        const bb_pre = try f.addBlock(gpa);
        const bb_hdr = try f.addBlock(gpa);
        const bb_exit = try f.addBlock(gpa);

        const n = try f.addBlockParam(gpa, bb0, .i64);
        const c0 = try f.addIconst(gpa, bb0, .i64, 0);
        const c1 = try f.addIconst(gpa, bb0, .i64, 1);
        const addr = try f.appendInst(gpa, bb0, .stack_addr, .ptr, .{ .slot_off = .{ .slot = slot, .off = 0 } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = addr, .val = c0, .off = 0, .flags = MemFlags.fromAlign(8) } });
        const enter_cond = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ugt, .a = n, .b = c0 } });
        _ = try f.addBrIf(gpa, bb0, enter_cond, bb_pre, &.{}, bb_exit, &.{});

        _ = try f.addJmp(gpa, bb_pre, bb_hdr, &.{});

        const v_ld = try f.appendInst(gpa, bb_hdr, .load, .i64, .{ .load = .{ .ptr = addr, .off = 0, .flags = MemFlags.fromAlign(8) } });
        const v_next = try f.appendInst(gpa, bb_hdr, .add, .i64, .{ .bin = .{ .a = v_ld, .b = c1 } });
        _ = try f.appendInst(gpa, bb_hdr, .store, .void, .{ .store = .{ .ptr = addr, .val = v_next, .off = 0, .flags = MemFlags.fromAlign(8) } });
        const loop_cond = try f.appendInst(gpa, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = v_next, .b = n } });
        _ = try f.addBrIf(gpa, bb_hdr, loop_cond, bb_hdr, &.{}, bb_exit, &.{});

        const res = try f.appendInst(gpa, bb_exit, .load, .i64, .{ .load = .{ .ptr = addr, .off = 0, .flags = MemFlags.fromAlign(8) } });
        _ = try f.addRet(gpa, bb_exit, &.{res});

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        _ = try licm.run(gpa, &f, &cfg);
        try verify_mod.verify(gpa, &f);

        // `bb_hdr` must have 0 loads and 0 stores after full scalar promotion!
        var hdr_loads: usize = 0;
        var hdr_stores: usize = 0;
        for (f.blockConst(bb_hdr).insts.items) |iid| {
            const op = f.instConst(iid).op;
            if (op == .load) hdr_loads += 1;
            if (op == .store) hdr_stores += 1;
        }
        try testing.expectEqual(@as(usize, 0), hdr_loads);
        try testing.expectEqual(@as(usize, 0), hdr_stores);
        try testing.expectEqual(@as(u64, 0), evalSsaFunc(&f, &.{0}).ok);
        try testing.expectEqual(@as(u64, 7), evalSsaFunc(&f, &.{7}).ok);
    }

    // 2. `br_table` backedge loop (Tokenizer.next identifier pattern):
    //    `load [self + 16]`, `add 1`, `store [self + 16]`, `load [buf + v1]`, `br_table` back to `hdr`.
    //    Even when `[buf + v1]` may alias `[self + 16]`, header load promotion MUST eliminate the
    //    reload of `[self + 16]` in `hdr` while keeping the store for alias soundness!
    {
        var f = Func.init("p4_br_table_header_load_promote", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);

        const bb0 = try f.addBlock(gpa);
        const bb_hdr = try f.addBlock(gpa);
        const bb_exit = try f.addBlock(gpa);

        const self_ptr = try f.addBlockParam(gpa, bb0, .ptr);
        const buf_ptr = try f.addBlockParam(gpa, bb0, .ptr);
        const c1 = try f.addIconst(gpa, bb0, .i64, 1);
        _ = try f.addJmp(gpa, bb0, bb_hdr, &.{});

        const v_idx = try f.appendInst(gpa, bb_hdr, .load, .i64, .{ .load = .{ .ptr = self_ptr, .off = 16, .flags = MemFlags.fromAlign(8) } });
        const v_next = try f.appendInst(gpa, bb_hdr, .add, .i64, .{ .bin = .{ .a = v_idx, .b = c1 } });
        _ = try f.appendInst(gpa, bb_hdr, .store, .void, .{ .store = .{ .ptr = self_ptr, .val = v_next, .off = 16, .flags = MemFlags.fromAlign(8) } });
        const ch_ptr = try f.appendInst(gpa, bb_hdr, .ptr_add, .ptr, .{ .bin = .{ .a = buf_ptr, .b = v_next } });
        const ch = try f.appendInst(gpa, bb_hdr, .load, .i8, .{ .load = .{ .ptr = ch_ptr, .off = 0, .flags = MemFlags.fromAlign(1) } });
        _ = try f.addBrTable(gpa, bb_hdr, ch, bb_exit, &.{}, &.{
            .{ .lo = 'a', .hi = 'z', .target = bb_hdr, .args = &.{} },
            .{ .lo = 'A', .hi = 'Z', .target = bb_hdr, .args = &.{} },
        });

        const final_idx = try f.appendInst(gpa, bb_exit, .load, .i64, .{ .load = .{ .ptr = self_ptr, .off = 16, .flags = MemFlags.fromAlign(8) } });
        _ = try f.addRet(gpa, bb_exit, &.{final_idx});

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        _ = try licm.run(gpa, &f, &cfg);
        try verify_mod.verify(gpa, &f);

        // `bb_hdr` must have ONLY 1 load (the byte load `ch`), NOT the reload of `[self + 16]`!
        var hdr_i64_loads: usize = 0;
        var hdr_stores: usize = 0;
        for (f.blockConst(bb_hdr).insts.items) |iid| {
            const inst = f.instConst(iid);
            if (inst.op == .load and inst.ty == .i64) hdr_i64_loads += 1;
            if (inst.op == .store) hdr_stores += 1;
        }
        try testing.expectEqual(@as(usize, 0), hdr_i64_loads);
        try testing.expectEqual(@as(usize, 1), hdr_stores);
    }

    // 3. Per-loop reducibility: a function containing BOTH an irreducible cycle (`bb_irr1 <-> bb_irr2`)
    //    AND a separate reducible single-entry natural loop (`bb_loop`) must STILL hoist invariant
    //    loads out of `bb_loop`!
    {
        var f = Func.init("p4_irreducible_sibling_licm", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);

        const bb0 = try f.addBlock(gpa);
        const bb_irr1 = try f.addBlock(gpa);
        const bb_irr2 = try f.addBlock(gpa);
        const bb_pre = try f.addBlock(gpa);
        const bb_loop = try f.addBlock(gpa);
        const bb_exit = try f.addBlock(gpa);

        const mode = try f.addBlockParam(gpa, bb0, .i64);
        const self_ptr = try f.addBlockParam(gpa, bb0, .ptr);
        const n = try f.addBlockParam(gpa, bb0, .i64);
        const c0 = try f.addIconst(gpa, bb0, .i64, 0);
        const c1 = try f.addIconst(gpa, bb0, .i64, 1);
        _ = try f.addBrTable(gpa, bb0, mode, bb_pre, &.{}, &.{
            .{ .lo = 1, .hi = 1, .target = bb_irr1, .args = &.{} },
            .{ .lo = 2, .hi = 2, .target = bb_irr2, .args = &.{} },
        });

        // Irreducible cycle: bb_irr1 <-> bb_irr2, both entered from bb0.
        const cond1 = try f.appendInst(gpa, bb_irr1, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = n, .b = c0 } });
        _ = try f.addBrIf(gpa, bb_irr1, cond1, bb_exit, &.{c0}, bb_irr2, &.{});
        const cond2 = try f.appendInst(gpa, bb_irr2, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = n, .b = c1 } });
        _ = try f.addBrIf(gpa, bb_irr2, cond2, bb_exit, &.{c1}, bb_irr1, &.{});

        // Reducible single-entry loop: loads `[self_ptr + 0]` (invariant!) while storing `[self_ptr + 16]`.
        _ = try f.addJmp(gpa, bb_pre, bb_loop, &.{c0});
        const p_i = try f.addBlockParam(gpa, bb_loop, .i64);
        const inv_val = try f.appendInst(gpa, bb_loop, .load, .i64, .{ .load = .{ .ptr = self_ptr, .off = 0, .flags = MemFlags.fromAlign(8) } });
        const i_next = try f.appendInst(gpa, bb_loop, .add, .i64, .{ .bin = .{ .a = p_i, .b = c1 } });
        _ = try f.appendInst(gpa, bb_loop, .store, .void, .{ .store = .{ .ptr = self_ptr, .val = i_next, .off = 16, .flags = MemFlags.fromAlign(8) } });
        const lcond = try f.appendInst(gpa, bb_loop, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = i_next, .b = n } });
        _ = try f.addBrIf(gpa, bb_loop, lcond, bb_loop, &.{i_next}, bb_exit, &.{inv_val});

        const ret_val = try f.addBlockParam(gpa, bb_exit, .i64);
        _ = try f.addRet(gpa, bb_exit, &.{ret_val});

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        try testing.expect(cfg.is_irreducible);

        const stats = try licm.run(gpa, &f, &cfg);
        try verify_mod.verify(gpa, &f);
        try testing.expect(stats.loads_hoisted >= 1);
        // `inv_val` must have been hoisted out of `bb_loop` into `bb_pre`!
        try testing.expectEqual(bb_pre, f.instConst(inv_val).block);
    }

    // 4. Negative safety: DO NOT sink store when an exit edge is NOT dominated by a store!
    {
        var f = Func.init("p4_no_speculative_exit_store", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);

        const slot = try f.addSlot(gpa, .{ .size = 8, .alignment = 8 });
        const bb0 = try f.addBlock(gpa);
        const bb_hdr = try f.addBlock(gpa);
        const bb_store = try f.addBlock(gpa);
        const bb_exit = try f.addBlock(gpa);

        const n = try f.addBlockParam(gpa, bb0, .i64);
        const c0 = try f.addIconst(gpa, bb0, .i64, 0);
        const c1 = try f.addIconst(gpa, bb0, .i64, 1);
        const addr = try f.appendInst(gpa, bb0, .stack_addr, .ptr, .{ .slot_off = .{ .slot = slot, .off = 0 } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = addr, .val = c0, .off = 0, .flags = MemFlags.fromAlign(8) } });
        _ = try f.addJmp(gpa, bb0, bb_hdr, &.{});

        // Exit directly from `bb_hdr` BEFORE any store!
        const v_ld = try f.appendInst(gpa, bb_hdr, .load, .i64, .{ .load = .{ .ptr = addr, .off = 0, .flags = MemFlags.fromAlign(8) } });
        const cond = try f.appendInst(gpa, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = v_ld, .b = n } });
        _ = try f.addBrIf(gpa, bb_hdr, cond, bb_store, &.{}, bb_exit, &.{});

        const v_next = try f.appendInst(gpa, bb_store, .add, .i64, .{ .bin = .{ .a = v_ld, .b = c1 } });
        _ = try f.appendInst(gpa, bb_store, .store, .void, .{ .store = .{ .ptr = addr, .val = v_next, .off = 0, .flags = MemFlags.fromAlign(8) } });
        _ = try f.addJmp(gpa, bb_store, bb_hdr, &.{});

        const res = try f.appendInst(gpa, bb_exit, .load, .i64, .{ .load = .{ .ptr = addr, .off = 0, .flags = MemFlags.fromAlign(8) } });
        _ = try f.addRet(gpa, bb_exit, &.{res});

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        _ = try licm.run(gpa, &f, &cfg);
        try verify_mod.verify(gpa, &f);

        // Store must NOT be sunk onto `bb_hdr -> bb_exit` (which didn't store); `bb_store` still stores!
        var store_count_in_bb_store: usize = 0;
        for (f.blockConst(bb_store).insts.items) |iid| {
            if (f.instConst(iid).op == .store) store_count_in_bb_store += 1;
        }
        try testing.expectEqual(@as(usize, 1), store_count_in_bb_store);
        try testing.expectEqual(@as(u64, 0), evalSsaFunc(&f, &.{0}).ok);
        try testing.expectEqual(@as(u64, 5), evalSsaFunc(&f, &.{5}).ok);
    }
}

test "licm: P4 Neon R1 findings (nested loop store sink, trap-load guards, min align, unreachable pred)" {
    const gpa = testing.allocator;

    // Finding 1: Nested outer loop L0 + inner loop L1 where L1 sinks a store onto a split
    // exit edge targeting L0.header! Must NOT continue to L0 with stale Cfg.
    {
        var f = Func.init("p4_r1_nested_store_sink", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);

        const slot0 = try f.addSlot(gpa, .{ .size = 8, .alignment = 8 });
        const slot1 = try f.addSlot(gpa, .{ .size = 8, .alignment = 8 });
        const bb0 = try f.addBlock(gpa);
        const bb_l0 = try f.addBlock(gpa);
        const bb_l1_pre = try f.addBlock(gpa);
        const bb_l1 = try f.addBlock(gpa);
        const bb_exit = try f.addBlock(gpa);

        const n = try f.addBlockParam(gpa, bb0, .i64);
        const c0 = try f.addIconst(gpa, bb0, .i64, 0);
        const c1 = try f.addIconst(gpa, bb0, .i64, 1);
        const a0 = try f.appendInst(gpa, bb0, .stack_addr, .ptr, .{ .slot_off = .{ .slot = slot0, .off = 0 } });
        const a1 = try f.appendInst(gpa, bb0, .stack_addr, .ptr, .{ .slot_off = .{ .slot = slot1, .off = 0 } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = a0, .val = c0, .off = 0, .flags = MemFlags.fromAlign(8) } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = a1, .val = c0, .off = 0, .flags = MemFlags.fromAlign(8) } });
        _ = try f.addJmp(gpa, bb0, bb_l0, &.{});

        // Outer loop L0: loads & stores slot0, then enters inner loop L1 or exits.
        const v0 = try f.appendInst(gpa, bb_l0, .load, .i64, .{ .load = .{ .ptr = a0, .off = 0, .flags = MemFlags.fromAlign(8) } });
        const v0_next = try f.appendInst(gpa, bb_l0, .add, .i64, .{ .bin = .{ .a = v0, .b = c1 } });
        _ = try f.appendInst(gpa, bb_l0, .store, .void, .{ .store = .{ .ptr = a0, .val = v0_next, .off = 0, .flags = MemFlags.fromAlign(8) } });
        const l0_cond = try f.appendInst(gpa, bb_l0, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = v0_next, .b = n } });
        _ = try f.addBrIf(gpa, bb_l0, l0_cond, bb_l1_pre, &.{}, bb_exit, &.{});

        _ = try f.addJmp(gpa, bb_l1_pre, bb_l1, &.{});

        // Inner loop L1: loads & stores slot1, exits directly back to L0.header (`bb_l0`)!
        const v1 = try f.appendInst(gpa, bb_l1, .load, .i64, .{ .load = .{ .ptr = a1, .off = 0, .flags = MemFlags.fromAlign(8) } });
        const v1_next = try f.appendInst(gpa, bb_l1, .add, .i64, .{ .bin = .{ .a = v1, .b = c1 } });
        _ = try f.appendInst(gpa, bb_l1, .store, .void, .{ .store = .{ .ptr = a1, .val = v1_next, .off = 0, .flags = MemFlags.fromAlign(8) } });
        const l1_cond = try f.appendInst(gpa, bb_l1, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = v1_next, .b = v0_next } });
        _ = try f.addBrIf(gpa, bb_l1, l1_cond, bb_l1, &.{}, bb_l0, &.{});

        const r0 = try f.appendInst(gpa, bb_exit, .load, .i64, .{ .load = .{ .ptr = a0, .off = 0, .flags = MemFlags.fromAlign(8) } });
        const r1 = try f.appendInst(gpa, bb_exit, .load, .i64, .{ .load = .{ .ptr = a1, .off = 0, .flags = MemFlags.fromAlign(8) } });
        const sum = try f.appendInst(gpa, bb_exit, .add, .i64, .{ .bin = .{ .a = r0, .b = r1 } });
        _ = try f.addRet(gpa, bb_exit, &.{sum});

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        _ = try licm.run(gpa, &f, &cfg);
        try verify_mod.verify(gpa, &f);
        try testing.expectEqual(@as(u64, 7), evalSsaFunc(&f, &.{4}).ok);
    }

    // Finding 4a: Non-slot (Core Zest `mut_noalias` param) store before a potentially-faulting
    // load of another pointer must NOT sink the store past the potentially-faulting load!
    {
        var f = Func.init("p4_r1_no_sink_past_fault_load", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        f.zest_verified = true;
        f.param_mut_noalias_mask = 1 << 0; // param 0 (`p_out`) is noalias with param 1 (`p_in`)
        try f.addRetType(gpa, .i64);

        const bb0 = try f.addBlock(gpa);
        const bb_hdr = try f.addBlock(gpa);
        const bb_exit = try f.addBlock(gpa);

        const p_out = try f.addBlockParam(gpa, bb0, .ptr);
        const p_in = try f.addBlockParam(gpa, bb0, .ptr);
        const n = try f.addBlockParam(gpa, bb0, .i64);
        const c1 = try f.addIconst(gpa, bb0, .i64, 1);
        _ = try f.addJmp(gpa, bb0, bb_hdr, &.{});

        const v = try f.appendInst(gpa, bb_hdr, .load, .i64, .{ .load = .{ .ptr = p_out, .off = 0, .flags = MemFlags.fromAlign(8) } });
        const v_next = try f.appendInst(gpa, bb_hdr, .add, .i64, .{ .bin = .{ .a = v, .b = c1 } });
        _ = try f.appendInst(gpa, bb_hdr, .store, .void, .{ .store = .{ .ptr = p_out, .val = v_next, .off = 0, .flags = MemFlags.fromAlign(8) } });
        // Potentially-faulting load from `p_in` (not proven dereferenceable)!
        const other_ld = try f.appendInst(gpa, bb_hdr, .load, .i64, .{ .load = .{ .ptr = p_in, .off = 0, .flags = MemFlags.fromAlign(8) } });
        const cond = try f.appendInst(gpa, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = other_ld, .b = n } });
        _ = try f.addBrIf(gpa, bb_hdr, cond, bb_hdr, &.{}, bb_exit, &.{v_next});

        const res = try f.addBlockParam(gpa, bb_exit, .i64);
        _ = try f.addRet(gpa, bb_exit, &.{res});

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        _ = try licm.run(gpa, &f, &cfg);
        try verify_mod.verify(gpa, &f);

        // Store to `p_out` MUST remain in `bb_hdr` (cannot sink past potentially-faulting `other_ld`)!
        var hdr_stores: usize = 0;
        for (f.blockConst(bb_hdr).insts.items) |iid| {
            if (f.instConst(iid).op == .store) hdr_stores += 1;
        }
        try testing.expectEqual(@as(usize, 1), hdr_stores);
    }

    // Finding 4b: A candidate load in `hdr` AFTER an unproven-dereferenceable load must NOT be
    // hoisted into `pre_bb` (would speculate a load before a potentially-faulting load)!
    {
        var f = Func.init("p4_r1_no_hoist_past_fault_load", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);

        const bb0 = try f.addBlock(gpa);
        const bb_hdr = try f.addBlock(gpa);
        const bb_exit = try f.addBlock(gpa);

        const p_guard = try f.addBlockParam(gpa, bb0, .ptr);
        const p_acc = try f.addBlockParam(gpa, bb0, .ptr);
        const n = try f.addBlockParam(gpa, bb0, .i64);
        const c1 = try f.addIconst(gpa, bb0, .i64, 1);
        _ = try f.addJmp(gpa, bb0, bb_hdr, &.{});

        // Potentially-faulting load FIRST in `bb_hdr`!
        const g_ld = try f.appendInst(gpa, bb_hdr, .load, .i64, .{ .load = .{ .ptr = p_guard, .off = 0, .flags = MemFlags.fromAlign(8) } });
        const v = try f.appendInst(gpa, bb_hdr, .load, .i64, .{ .load = .{ .ptr = p_acc, .off = 0, .flags = MemFlags.fromAlign(8) } });
        const v_next = try f.appendInst(gpa, bb_hdr, .add, .i64, .{ .bin = .{ .a = v, .b = c1 } });
        _ = try f.appendInst(gpa, bb_hdr, .store, .void, .{ .store = .{ .ptr = p_acc, .val = v_next, .off = 0, .flags = MemFlags.fromAlign(8) } });
        const cond = try f.appendInst(gpa, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = g_ld, .b = n } });
        _ = try f.addBrIf(gpa, bb_hdr, cond, bb_hdr, &.{}, bb_exit, &.{v_next});

        const res = try f.addBlockParam(gpa, bb_exit, .i64);
        _ = try f.addRet(gpa, bb_exit, &.{res});

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        const stats = try licm.run(gpa, &f, &cfg);
        try verify_mod.verify(gpa, &f);
        try testing.expectEqual(@as(u32, 0), stats.loads_promoted);
    }

    // Finding 4c: Mixed-alignment stores to the promoted slot must sink with minimum `align_log2`!
    {
        var f = Func.init("p4_r1_min_align_sunk_store", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);

        const slot = try f.addSlot(gpa, .{ .size = 8, .alignment = 1 });
        const bb0 = try f.addBlock(gpa);
        const bb_hdr = try f.addBlock(gpa);
        const bb_exit = try f.addBlock(gpa);

        const n = try f.addBlockParam(gpa, bb0, .i64);
        const c0 = try f.addIconst(gpa, bb0, .i64, 0);
        const c1 = try f.addIconst(gpa, bb0, .i64, 1);
        const addr = try f.appendInst(gpa, bb0, .stack_addr, .ptr, .{ .slot_off = .{ .slot = slot, .off = 0 } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = addr, .val = c0, .off = 0, .flags = MemFlags.fromAlign(1) } });
        _ = try f.addJmp(gpa, bb0, bb_hdr, &.{});

        const v_ld = try f.appendInst(gpa, bb_hdr, .load, .i64, .{ .load = .{ .ptr = addr, .off = 0, .flags = MemFlags.fromAlign(1) } });
        const v1 = try f.appendInst(gpa, bb_hdr, .add, .i64, .{ .bin = .{ .a = v_ld, .b = c1 } });
        // First store has align 8, second store has align 1 -> sunk store MUST use align 1!
        _ = try f.appendInst(gpa, bb_hdr, .store, .void, .{ .store = .{ .ptr = addr, .val = v1, .off = 0, .flags = MemFlags.fromAlign(8) } });
        const v2 = try f.appendInst(gpa, bb_hdr, .add, .i64, .{ .bin = .{ .a = v1, .b = c1 } });
        _ = try f.appendInst(gpa, bb_hdr, .store, .void, .{ .store = .{ .ptr = addr, .val = v2, .off = 0, .flags = MemFlags.fromAlign(1) } });
        const cond = try f.appendInst(gpa, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = v2, .b = n } });
        _ = try f.addBrIf(gpa, bb_hdr, cond, bb_hdr, &.{}, bb_exit, &.{});

        const res = try f.appendInst(gpa, bb_exit, .load, .i64, .{ .load = .{ .ptr = addr, .off = 0, .flags = MemFlags.fromAlign(1) } });
        _ = try f.addRet(gpa, bb_exit, &.{res});

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        const stats = try licm.run(gpa, &f, &cfg);
        try verify_mod.verify(gpa, &f);
        try testing.expect(stats.stores_sunk > 0);
        // Every remaining store outside `bb0` must have `align_log2 == 0` (1-byte alignment)!
        for (f.blocks.items, 0..) |*blk, bi| {
            if (bi == bb0.index()) continue;
            for (blk.insts.items) |iid| {
                const inst = f.instConst(iid);
                if (inst.op == .store) {
                    try testing.expectEqual(@as(u4, 0), inst.data.store.flags.align_log2);
                }
            }
        }
    }

    // Finding 4d: Unreachable predecessor block targeting `loop.header` must skip `promoteLoopMemory`
    // cleanly instead of leaving `BlockArgCountMismatch` in `verify`!
    {
        var f = Func.init("p4_r1_unreachable_pred_to_hdr", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);

        const slot = try f.addSlot(gpa, .{ .size = 8, .alignment = 8 });
        const bb0 = try f.addBlock(gpa);
        const bb_dead = try f.addBlock(gpa);
        const bb_hdr = try f.addBlock(gpa);
        const bb_exit = try f.addBlock(gpa);

        const n = try f.addBlockParam(gpa, bb0, .i64);
        const c0 = try f.addIconst(gpa, bb0, .i64, 0);
        const c1 = try f.addIconst(gpa, bb0, .i64, 1);
        const addr = try f.appendInst(gpa, bb0, .stack_addr, .ptr, .{ .slot_off = .{ .slot = slot, .off = 0 } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = addr, .val = c0, .off = 0, .flags = MemFlags.fromAlign(8) } });
        _ = try f.addJmp(gpa, bb0, bb_hdr, &.{});

        // Unreachable block `bb_dead` jumps directly to `bb_hdr`!
        _ = try f.addJmp(gpa, bb_dead, bb_hdr, &.{});

        const v_ld = try f.appendInst(gpa, bb_hdr, .load, .i64, .{ .load = .{ .ptr = addr, .off = 0, .flags = MemFlags.fromAlign(8) } });
        const v_next = try f.appendInst(gpa, bb_hdr, .add, .i64, .{ .bin = .{ .a = v_ld, .b = c1 } });
        _ = try f.appendInst(gpa, bb_hdr, .store, .void, .{ .store = .{ .ptr = addr, .val = v_next, .off = 0, .flags = MemFlags.fromAlign(8) } });
        const cond = try f.appendInst(gpa, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = v_next, .b = n } });
        _ = try f.addBrIf(gpa, bb_hdr, cond, bb_hdr, &.{}, bb_exit, &.{});

        const res = try f.appendInst(gpa, bb_exit, .load, .i64, .{ .load = .{ .ptr = addr, .off = 0, .flags = MemFlags.fromAlign(8) } });
        _ = try f.addRet(gpa, bb_exit, &.{res});

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        _ = try licm.run(gpa, &f, &cfg);
        try verify_mod.verify(gpa, &f);
    }
}

test "AArch64 Wave A1: TargetDesc excludes x18/x16/x17/fp/lr and validates AAPCS64 banks" {
    const td = a64_target.aapcs64_target_desc;
    try td.validate();
    // x18 (Darwin platform register) MUST NEVER be allocatable or clobbered.
    try testing.expectEqual(@as(u64, 0), td.gp_allocatable & a64_target.gp.x18.mask());
    try testing.expectEqual(@as(u64, 0), a64_target.call_clobbers_gp & a64_target.gp.x18.mask());
    // x16 (RA scratch), x17 (emitter scratch), x29 (fp), x30 (lr) excluded from allocatable GP.
    try testing.expectEqual(@as(u64, 0), td.gp_allocatable & a64_target.gp.x16.mask());
    try testing.expectEqual(@as(u64, 0), td.gp_allocatable & a64_target.gp.x17.mask());
    try testing.expectEqual(@as(u64, 0), td.gp_allocatable & (@as(u64, 1) << 29));
    try testing.expectEqual(@as(u64, 0), td.gp_allocatable & (@as(u64, 1) << 30));
    // 26 allocatable GP (16 caller-saved x0..x15 + 10 callee-saved x19..x28).
    try testing.expectEqual(@as(u7, 26), @popCount(td.gp_allocatable));
    try testing.expectEqual(@as(u7, 16), @popCount(td.gp_caller_saved));
    try testing.expectEqual(@as(u7, 10), @popCount(td.gp_callee_saved));
    // 30 allocatable FP (22 caller-saved v0..v7, v16..v29 + 8 callee-saved v8..v15).
    try testing.expectEqual(@as(u7, 30), @popCount(td.fp_allocatable));
    try testing.expectEqual(@as(u7, 22), @popCount(td.fp_caller_saved));
    try testing.expectEqual(@as(u7, 8), @popCount(td.fp_callee_saved));
    try testing.expectEqual(@as(u64, 0), td.fp_allocatable & a64_target.fp.v30.mask());
    try testing.expectEqual(@as(u64, 0), td.fp_allocatable & a64_target.fp.v31.mask());
}

test "AArch64 Wave A1: frame_layout enforces 16-byte alignment and non-overlapping positive offsets" {
    const gpa = testing.allocator;

    // 1. Frameless leaf: 0 bytes total frame.
    {
        var f = Func.init("a64_leaf", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        var layout = try a64_frame_layout.compute(gpa, &f, .{});
        defer layout.deinit(gpa);
        try testing.expect(!layout.has_frame);
        try testing.expectEqual(@as(u32, 0), layout.total_frame_bytes);
        try testing.expectEqual(@as(u32, 0), layout.totalStackBytes());
        try testing.expectEqual(@as(u32, 16), try layout.incomingArgOffset(16));
    }

    // 2. Full frame with outgoing call stack, locals, spills, callee-saved GP & FP.
    {
        var f = Func.init("a64_full_frame", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        f.call_stack_bytes = 24; // rounds up to 32B
        _ = try f.addSlot(gpa, .{ .size = 12, .alignment = 4 });
        _ = try f.addSlot(gpa, .{ .size = 16, .alignment = 16 });
        const spills = [_]regalloc.SpillSlotInfo{
            .{ .size = 8, .alignment = 8 },
            .{ .size = 4, .alignment = 4 },
        };
        const used_gp = a64_target.gp.x19.mask() | a64_target.gp.x20.mask() | a64_target.gp.x21.mask();
        const used_fp = a64_target.fp.v8.mask() | a64_target.fp.v9.mask();
        var layout = try a64_frame_layout.compute(gpa, &f, .{
            .used_callee_saved_gp = used_gp,
            .used_callee_saved_fp = used_fp,
            .spill_slots = &spills,
            .has_calls = true,
        });
        defer layout.deinit(gpa);
        try testing.expect(layout.has_frame);
        try testing.expectEqual(@as(u32, 0), layout.total_frame_bytes % 16);
        try testing.expectEqual(@as(u32, 0), layout.fp_record_offset % 16);
        try testing.expectEqual(@as(u32, 32), layout.call_stack_aligned);
        try testing.expect(layout.slot_offsets[0] >= 32);
        try testing.expectEqual(@as(u32, 0), layout.slot_offsets[1] % 16);
        try testing.expect(layout.slot_offsets[1] >= layout.slot_offsets[0] + 12);
        try testing.expect(layout.spill_offsets[0] >= layout.slot_offsets[1] + 16);
        try testing.expect(layout.fp_save_offset >= layout.spill_offsets[1] + 4);
        try testing.expect(layout.gp_save_offset >= layout.fp_save_offset + 16);
        try testing.expect(layout.fp_record_offset >= layout.gp_save_offset + 24);
        try testing.expectEqual(layout.fp_record_offset + 16, layout.total_frame_bytes);
        try testing.expectEqual(layout.total_frame_bytes + 8, try layout.incomingArgOffset(8));
    }

    // 3. Over-aligned (>16B) stack slot triggers dynamic realignment; >32 KiB or non-power-of-two returns error.Unsupported.
    {
        var f = Func.init("a64_overalign", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        _ = try f.addSlot(gpa, .{ .size = 32, .alignment = 32 });
        var layout = try a64_frame_layout.compute(gpa, &f, .{});
        defer layout.deinit(gpa);
        try testing.expect(layout.has_frame);
        try testing.expect(layout.isRealigned());
        try testing.expectEqual(@as(u32, 32), layout.stack_align);
        try testing.expectEqual(@as(u32, 0), layout.slot_offsets[0] % 32);
        try testing.expectEqual(@as(u32, 0), layout.total_frame_bytes % 16);
        try testing.expectEqual(@as(u32, 16 + 8), try layout.incomingArgFpOffset(8));
        try testing.expectEqual(layout.total_frame_bytes + 32, layout.totalStackBytes());
    }
    {
        var f = Func.init("a64_overalign_nonpow2", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.slots.append(gpa, .{ .size = 48, .alignment = 48 });
        try testing.expectError(error.Unsupported, a64_frame_layout.compute(gpa, &f, .{}));
    }
}

test "AArch64 Wave A1: isel + regalloc on straight-line ALU, loop, br_table, and calls" {
    const gpa = testing.allocator;

    // 1. Loop with icmp+br_if fusion and immediate add.
    {
        var f = Func.init("a64_sum_loop", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const bb1 = try f.addBlock(gpa);
        const bb2 = try f.addBlock(gpa);

        const n = try f.addBlockParam(gpa, bb0, .i64);
        const c0 = try f.addIconst(gpa, bb0, .i64, 0);
        const c1 = try f.addIconst(gpa, bb0, .i64, 1);
        _ = try f.addJmp(gpa, bb0, bb1, &.{ c0, c0 });

        const i = try f.addBlockParam(gpa, bb1, .i64);
        const acc = try f.addBlockParam(gpa, bb1, .i64);
        const next_acc = try f.appendInst(gpa, bb1, .add, .i64, .{ .bin = .{ .a = acc, .b = i } });
        const next_i = try f.appendInst(gpa, bb1, .add, .i64, .{ .bin = .{ .a = i, .b = c1 } });
        const cond = try f.appendInst(gpa, bb1, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = next_i, .b = n } });
        _ = try f.addBrIf(gpa, bb1, cond, bb1, &.{ next_i, next_acc }, bb2, &.{next_acc});

        const res = try f.addBlockParam(gpa, bb2, .i64);
        _ = try f.addRet(gpa, bb2, &.{res});

        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);

        var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        _ = try mach_licm.run(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        try testing.expectEqual(@as(usize, 0), alloc.spill_slots.len);
        // Verify x18 was never allocated to any operand.
        for (alloc.operand_regs) |pr| {
            try testing.expect(pr != a64_target.gp.x18);
        }
    }

    // 2. Call with live values across call -> uses callee-saved GP & FP regs, never x18.
    {
        var f = Func.init("a64_call_callee_saved", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .f64);
        const bb0 = try f.addBlock(gpa);
        const p0 = try f.addBlockParam(gpa, bb0, .i64);
        const p1 = try f.addBlockParam(gpa, bb0, .f64);
        const call_res = try f.addCall(gpa, bb0, .i64, .nav, 42, 0, &.{p0});
        const sum_i = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = call_res, .b = p0 } });
        const sum_f = try f.appendInst(gpa, bb0, .int_to_float_s, .f64, .{ .un = .{ .a = sum_i } });
        const out_f = try f.appendInst(gpa, bb0, .fadd, .f64, .{ .bin = .{ .a = sum_f, .b = p1 } });
        _ = try f.addRet(gpa, bb0, &.{out_f});

        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);

        var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        try testing.expect(isel_res.has_calls);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        // Both `p0` (GP) and `p1` (FP) are live across the call, so RA allocates callee-saved GP & FP regs!
        try testing.expect(alloc.used_callee_saved_gp != 0);
        try testing.expect(alloc.used_callee_saved_fp != 0);
        try testing.expectEqual(@as(u64, 0), alloc.used_callee_saved_gp & a64_target.gp.x18.mask());
    }

    // 3. br_table with single value and range cases.
    {
        var f = Func.init("a64_br_table", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const bb_a = try f.addBlock(gpa);
        const bb_b = try f.addBlock(gpa);
        const bb_def = try f.addBlock(gpa);

        const v = try f.addBlockParam(gpa, bb0, .i32);
        const cases = [_]ir.Func.SwitchCaseInput{
            .{ .lo = 0, .hi = 0, .target = bb_a, .args = &.{} },
            .{ .lo = 10, .hi = 20, .target = bb_b, .args = &.{} },
        };
        _ = try f.addBrTable(gpa, bb0, v, bb_def, &.{}, &cases);

        const ca = try f.addIconst(gpa, bb_a, .i64, 100);
        _ = try f.addRet(gpa, bb_a, &.{ca});
        const cb = try f.addIconst(gpa, bb_b, .i64, 200);
        _ = try f.addRet(gpa, bb_b, &.{cb});
        const cd = try f.addIconst(gpa, bb_def, .i64, 300);
        _ = try f.addRet(gpa, bb_def, &.{cd});

        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);

        var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        try testing.expectEqual(@as(usize, 1), isel_res.br_tables.items.len);
        try testing.expectEqual(@as(usize, 2), isel_res.br_table_cases.items.len);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
    }
}

test "AArch64 NEON: v128 regClass/byteSize, vec_loop -> isel + regalloc, and AAPCS64 v8..v15 call-clobber safety" {
    const gpa = testing.allocator;

    // 1. v128 maps to 16-byte .fp; v256 remains unsupported on AArch64 NEON.
    try testing.expectEqual(@as(?mach.RegClass, .fp), a64_isel.scalarRegClass(.v128));
    try testing.expectEqual(@as(?u8, 16), a64_isel.scalarByteSize(.v128));
    try testing.expectEqual(@as(?mach.RegClass, null), a64_isel.scalarRegClass(.v256));
    try testing.expectEqual(@as(?u8, null), a64_isel.scalarByteSize(.v256));

    // 2. End-to-end vec_loop (v128) -> AArch64 isel -> regalloc on integer reduction + float FMA map.
    {
        var f = Func.init("a64_neon_vec_ops", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i32);
        const bb0 = try f.addBlock(gpa);
        const p_a = try f.addBlockParam(gpa, bb0, .ptr);
        const p_b = try f.addBlockParam(gpa, bb0, .ptr);
        const p_dst = try f.addBlockParam(gpa, bb0, .ptr);
        const s_f = try f.addBlockParam(gpa, bb0, .f32);
        const s_i = try f.addBlockParam(gpa, bb0, .i32);

        const vz = try f.appendInst(gpa, bb0, .vzero, .v128, .{ .none = {} });
        const vs_f = try f.appendInst(gpa, bb0, .vsplat, .v128, .{ .vsplat = .{ .elem = .f32, .a = s_f } });
        const vs_i = try f.appendInst(gpa, bb0, .vsplat, .v128, .{ .vsplat = .{ .elem = .i32, .a = s_i } });
        const va = try f.appendInst(gpa, bb0, .load, .v128, .{ .load = .{ .ptr = p_a, .off = 0, .flags = ir.MemFlags.fromAlign(4) } });
        const vb = try f.appendInst(gpa, bb0, .load, .v128, .{ .load = .{ .ptr = p_b, .off = 16, .flags = ir.MemFlags.fromAlign(4) } });
        const vfma = try f.appendInst(gpa, bb0, .vfma, .v128, .{ .vfma = .{ .elem = .f32, .a = va, .b = vs_f, .c = vb } });
        const vmask = try f.appendInst(gpa, bb0, .vcmp, .v128, .{ .vcmp = .{ .elem = .f32, .is_float = true, .cond = @intFromEnum(ir.FCmpCond.ogt), .a = vfma, .b = vz } });
        const vsel = try f.appendInst(gpa, bb0, .vselect, .v128, .{ .vselect = .{ .elem = .f32, .mask = vmask, .t = vfma, .f = vb } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = p_dst, .val = vsel, .off = 0, .flags = ir.MemFlags.fromAlign(4) } });

        const vext = try f.appendInst(gpa, bb0, .vload_ext, .v128, .{
            .vload_ext = .{ .src_elem = .i8, .dst_elem = .i32, .signed = false, .flags = ir.MemFlags.fromAlign(1), .ptr = p_a, .off = 32 },
        });
        const vadd = try f.appendInst(gpa, bb0, .vbin, .v128, .{ .vbin = .{ .op = .add, .elem = .i32, .a = vext, .b = vs_i } });
        const vmm = try f.appendInst(gpa, bb0, .vbin, .v128, .{ .vbin = .{ .op = .smax, .elem = .i32, .a = vadd, .b = vs_i } });
        const vins = try f.appendInst(gpa, bb0, .vinsert, .v128, .{ .vinsert = .{ .elem = .i32, .lane = 2, .vec = vmm, .val = s_i } });
        const lane1 = try f.appendInst(gpa, bb0, .vextract, .i32, .{ .vextract = .{ .elem = .i32, .lane = 1, .a = vins } });
        const red = try f.appendInst(gpa, bb0, .vreduce, .i32, .{ .vred = .{ .op = .add, .elem = .i32, .a = vins } });
        const out = try f.appendInst(gpa, bb0, .add, .i32, .{ .bin = .{ .a = red, .b = lane1 } });
        _ = try f.addRet(gpa, bb0, &.{out});

        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);

        var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
    }

    // 3. AAPCS64 upper-64-bit safety: a v128 live across a call MUST be spilled (NOT kept in v8..v15,
    // because AAPCS64 callees only preserve d8..d15 and are free to clobber bits 64..127 of v8..v15).
    {
        var f = Func.init("a64_neon_v128_across_call", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i32);
        const bb0 = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const v0 = try f.appendInst(gpa, bb0, .load, .v128, .{ .load = .{ .ptr = p, .off = 0, .flags = ir.MemFlags.fromAlign(16) } });
        const c = try f.addCall(gpa, bb0, .i32, .nav, 99, 0, &.{p});
        const r = try f.appendInst(gpa, bb0, .vreduce, .i32, .{ .vred = .{ .op = .add, .elem = .i32, .a = v0 } });
        const sum = try f.appendInst(gpa, bb0, .add, .i32, .{ .bin = .{ .a = r, .b = c } });
        _ = try f.addRet(gpa, bb0, &.{sum});

        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);

        var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        // Must have a 16-byte spill slot for `v0` across the call and zero bogus d8..d15 saves!
        var has_16b_spill = false;
        for (alloc.spill_slots) |ss| {
            if (ss.size == 16 and ss.alignment == 16) has_16b_spill = true;
        }
        try testing.expect(has_16b_spill);
        try testing.expectEqual(@as(u64, 0), alloc.used_callee_saved_fp);
    }
}

test "AArch64 NEON: full vec_loop -> a64_isel -> regalloc (reduction, saxpy fma, SLP dot, vload_ext + vselect)" {
    const gpa = testing.allocator;
    const neon_cfg: vec_loop.VecConfig = .{
        .vec_bytes = 16,
        .unroll_factor = 4,
        .has_int_mul_i16 = true,
        .has_int_mul_i32 = true,
        .has_float_vec = true,
        .has_int_minmax = true,
        .has_load_ext = true,
        .has_fma = true,
        .has_vselect = true,
    };

    // 1. Contiguous integer reductions across widths and ops (4x unrolled `v128`).
    const RedSpec = struct { ty: ir.ScalarType, shift: u64, op: ir.Opcode };
    const red_specs = [_]RedSpec{
        .{ .ty = .i8, .shift = 0, .op = .bit_xor },
        .{ .ty = .i16, .shift = 1, .op = .bit_or },
        .{ .ty = .i32, .shift = 2, .op = .add },
        .{ .ty = .i64, .shift = 3, .op = .add },
    };
    for (red_specs) |sp| {
        var f = Func.init("a64_neon_red", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, sp.ty);
        const bb0 = try f.addBlock(gpa);
        const bb_hdr = try f.addBlock(gpa);
        const bb_body = try f.addBlock(gpa);
        const bb_exit = try f.addBlock(gpa);

        const base = try f.addBlockParam(gpa, bb0, .ptr);
        const limit = try f.addBlockParam(gpa, bb0, .i64);
        const c0 = try f.addIconst(gpa, bb0, .i64, 0);
        const c1 = try f.addIconst(gpa, bb0, .i64, 1);
        const init_acc = try f.addIconst(gpa, bb0, sp.ty, 0);
        const csh = if (sp.shift > 0) try f.addIconst(gpa, bb0, .i64, sp.shift) else ir.InstId.none;
        _ = try f.addJmp(gpa, bb0, bb_hdr, &.{ c0, init_acc });

        const iv = try f.addBlockParam(gpa, bb_hdr, .i64);
        const acc = try f.addBlockParam(gpa, bb_hdr, sp.ty);
        const cond = try f.appendInst(gpa, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = iv, .b = limit } });
        _ = try f.addBrIf(gpa, bb_hdr, cond, bb_body, &.{}, bb_exit, &.{});

        const off = if (sp.shift > 0) try f.appendInst(gpa, bb_body, .shl, .i64, .{ .bin = .{ .a = iv, .b = csh } }) else iv;
        const ptr = try f.appendInst(gpa, bb_body, .ptr_add, .ptr, .{ .bin = .{ .a = base, .b = off } });
        const ld = try f.appendInst(gpa, bb_body, .load, sp.ty, .{ .load = .{ .ptr = ptr, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });
        const acc_next = try f.appendInst(gpa, bb_body, sp.op, sp.ty, .{ .bin = .{ .a = acc, .b = ld } });
        const iv_next = try f.appendInst(gpa, bb_body, .add, .i64, .{ .bin = .{ .a = iv, .b = c1 } });
        _ = try f.addJmp(gpa, bb_body, bb_hdr, &.{ iv_next, acc_next });
        _ = try f.addRet(gpa, bb_exit, &.{acc});

        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        const st = try vec_loop.run(gpa, &f, &cfg, neon_cfg);
        try testing.expectEqual(@as(u32, 1), st.loops_vectorized);
        try testing.expectEqual(@as(u32, 1), st.reductions_vectorized);
        _ = try simplify_cfg.run(gpa, &f);
        try verify_mod.verify(gpa, &f);
        cfg.deinit(gpa);
        cfg = try Cfg.compute(gpa, &f);

        var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        _ = try mach_licm.run(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
    }

    // 2. `f32` SAXPY store-map loop with packed FMA (`y[i] = a * x[i] + y[i]`).
    {
        var f = Func.init("a64_neon_saxpy_f32", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const bb_hdr = try f.addBlock(gpa);
        const bb_body = try f.addBlock(gpa);
        const bb_exit = try f.addBlock(gpa);

        const x_ptr = try f.addBlockParam(gpa, bb0, .ptr);
        const y_ptr = try f.addBlockParam(gpa, bb0, .ptr);
        const a_val = try f.addBlockParam(gpa, bb0, .f32);
        const n = try f.addBlockParam(gpa, bb0, .i64);
        const c0 = try f.addIconst(gpa, bb0, .i64, 0);
        const c1 = try f.addIconst(gpa, bb0, .i64, 1);
        const csh2 = try f.addIconst(gpa, bb0, .i64, 2);
        _ = try f.addJmp(gpa, bb0, bb_hdr, &.{c0});

        const iv = try f.addBlockParam(gpa, bb_hdr, .i64);
        const cond = try f.appendInst(gpa, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = iv, .b = n } });
        _ = try f.addBrIf(gpa, bb_hdr, cond, bb_body, &.{}, bb_exit, &.{});

        const off = try f.appendInst(gpa, bb_body, .shl, .i64, .{ .bin = .{ .a = iv, .b = csh2 } });
        const px = try f.appendInst(gpa, bb_body, .ptr_add, .ptr, .{ .bin = .{ .a = x_ptr, .b = off } });
        const py = try f.appendInst(gpa, bb_body, .ptr_add, .ptr, .{ .bin = .{ .a = y_ptr, .b = off } });
        const lx = try f.appendInst(gpa, bb_body, .load, .f32, .{ .load = .{ .ptr = px, .off = 0, .flags = ir.MemFlags.fromAlign(4) } });
        const ly = try f.appendInst(gpa, bb_body, .load, .f32, .{ .load = .{ .ptr = py, .off = 0, .flags = ir.MemFlags.fromAlign(4) } });
        const res = try f.appendInst(gpa, bb_body, .fma, .f32, .{ .fma = .{ .a = a_val, .b = lx, .c = ly } });
        _ = try f.appendInst(gpa, bb_body, .store, .void, .{ .store = .{ .ptr = py, .val = res, .off = 0, .flags = ir.MemFlags.fromAlign(4) } });
        const iv_next = try f.appendInst(gpa, bb_body, .add, .i64, .{ .bin = .{ .a = iv, .b = c1 } });
        _ = try f.addJmp(gpa, bb_body, bb_hdr, &.{iv_next});
        _ = try f.addRet(gpa, bb_exit, &.{});

        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        const st = try vec_loop.run(gpa, &f, &cfg, neon_cfg);
        try testing.expectEqual(@as(u32, 1), st.loops_vectorized);
        try testing.expectEqual(@as(u32, 1), st.maps_vectorized);
        _ = try simplify_cfg.run(gpa, &f);
        try verify_mod.verify(gpa, &f);
        cfg.deinit(gpa);
        cfg = try Cfg.compute(gpa, &f);

        var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        var saw_vfma = false;
        for (isel_res.vfunc.insts.items) |vi| {
            if (@as(a64_isel.A64Op, @fromBackingInt(vi.arch_op)) == .vfma) saw_vfma = true;
        }
        try testing.expect(saw_vfma);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        _ = try mach_licm.run(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
    }

    // 3. `f64` SLP 2-lane dot product (`vzero`, `vinsert`, `vfma`, `vextract`).
    {
        var f = Func.init("a64_neon_dot_f64_slp", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .f64);
        const bb0 = try f.addBlock(gpa);
        const bb_hdr = try f.addBlock(gpa);
        const bb_body = try f.addBlock(gpa);
        const bb_exit = try f.addBlock(gpa);

        const a_ptr = try f.addBlockParam(gpa, bb0, .ptr);
        const b_ptr = try f.addBlockParam(gpa, bb0, .ptr);
        const n = try f.addBlockParam(gpa, bb0, .i64);
        const c0 = try f.addIconst(gpa, bb0, .i64, 0);
        const c1 = try f.addIconst(gpa, bb0, .i64, 1);
        const c2 = try f.addIconst(gpa, bb0, .i64, 2);
        const csh3 = try f.addIconst(gpa, bb0, .i64, 3);
        const f0 = try f.addFconst(gpa, bb0, .f64, 0);
        _ = try f.addJmp(gpa, bb0, bb_hdr, &.{ c0, f0, f0 });

        const iv = try f.addBlockParam(gpa, bb_hdr, .i64);
        const s0 = try f.addBlockParam(gpa, bb_hdr, .f64);
        const s1 = try f.addBlockParam(gpa, bb_hdr, .f64);
        const cond = try f.appendInst(gpa, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = iv, .b = n } });
        _ = try f.addBrIf(gpa, bb_hdr, cond, bb_body, &.{}, bb_exit, &.{ s0, s1 });

        const sh0 = try f.appendInst(gpa, bb_body, .shl, .i64, .{ .bin = .{ .a = iv, .b = csh3 } });
        const pa0 = try f.appendInst(gpa, bb_body, .ptr_add, .ptr, .{ .bin = .{ .a = a_ptr, .b = sh0 } });
        const pb0 = try f.appendInst(gpa, bb_body, .ptr_add, .ptr, .{ .bin = .{ .a = b_ptr, .b = sh0 } });
        const la0 = try f.appendInst(gpa, bb_body, .load, .f64, .{ .load = .{ .ptr = pa0, .off = 0, .flags = ir.MemFlags.fromAlign(8) } });
        const lb0 = try f.appendInst(gpa, bb_body, .load, .f64, .{ .load = .{ .ptr = pb0, .off = 0, .flags = ir.MemFlags.fromAlign(8) } });
        const p0 = try f.appendInst(gpa, bb_body, .fmul, .f64, .{ .bin = .{ .a = la0, .b = lb0 } });
        const ns0 = try f.appendInst(gpa, bb_body, .fadd, .f64, .{ .bin = .{ .a = s0, .b = p0 } });

        const iv1 = try f.appendInst(gpa, bb_body, .add, .i64, .{ .bin = .{ .a = iv, .b = c1 } });
        const sh1 = try f.appendInst(gpa, bb_body, .shl, .i64, .{ .bin = .{ .a = iv1, .b = csh3 } });
        const pa1 = try f.appendInst(gpa, bb_body, .ptr_add, .ptr, .{ .bin = .{ .a = a_ptr, .b = sh1 } });
        const pb1 = try f.appendInst(gpa, bb_body, .ptr_add, .ptr, .{ .bin = .{ .a = b_ptr, .b = sh1 } });
        const la1 = try f.appendInst(gpa, bb_body, .load, .f64, .{ .load = .{ .ptr = pa1, .off = 0, .flags = ir.MemFlags.fromAlign(8) } });
        const lb1 = try f.appendInst(gpa, bb_body, .load, .f64, .{ .load = .{ .ptr = pb1, .off = 0, .flags = ir.MemFlags.fromAlign(8) } });
        const p1 = try f.appendInst(gpa, bb_body, .fmul, .f64, .{ .bin = .{ .a = la1, .b = lb1 } });
        const ns1 = try f.appendInst(gpa, bb_body, .fadd, .f64, .{ .bin = .{ .a = s1, .b = p1 } });
        const iv_next = try f.appendInst(gpa, bb_body, .add, .i64, .{ .bin = .{ .a = iv, .b = c2 } });
        _ = try f.addJmp(gpa, bb_body, bb_hdr, &.{ iv_next, ns0, ns1 });

        const es0 = try f.addBlockParam(gpa, bb_exit, .f64);
        const es1 = try f.addBlockParam(gpa, bb_exit, .f64);
        const total = try f.appendInst(gpa, bb_exit, .fadd, .f64, .{ .bin = .{ .a = es0, .b = es1 } });
        _ = try f.addRet(gpa, bb_exit, &.{total});

        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        const st = try vec_loop.run(gpa, &f, &cfg, neon_cfg);
        try testing.expectEqual(@as(u32, 1), st.loops_vectorized);
        try testing.expectEqual(@as(u32, 1), st.slp_vectorized);
        _ = try simplify_cfg.run(gpa, &f);
        try verify_mod.verify(gpa, &f);
        cfg.deinit(gpa);
        cfg = try Cfg.compute(gpa, &f);

        var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        _ = try mach_licm.run(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
    }

    // 4. `i8 -> i32` widened load + `smax` + branchless `vcmp`/`vselect` store-map loop.
    {
        var f = Func.init("a64_neon_widen_select", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const bb_hdr = try f.addBlock(gpa);
        const bb_body = try f.addBlock(gpa);
        const bb_exit = try f.addBlock(gpa);

        const src = try f.addBlockParam(gpa, bb0, .ptr);
        const dst = try f.addBlockParam(gpa, bb0, .ptr);
        const n = try f.addBlockParam(gpa, bb0, .i64);
        const c0 = try f.addIconst(gpa, bb0, .i64, 0);
        const c1 = try f.addIconst(gpa, bb0, .i64, 1);
        const csh2 = try f.addIconst(gpa, bb0, .i64, 2);
        const thresh = try f.addIconst(gpa, bb0, .i32, 10);
        const zero32 = try f.addIconst(gpa, bb0, .i32, 0);
        _ = try f.addJmp(gpa, bb0, bb_hdr, &.{c0});

        const iv = try f.addBlockParam(gpa, bb_hdr, .i64);
        const cond = try f.appendInst(gpa, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = iv, .b = n } });
        _ = try f.addBrIf(gpa, bb_hdr, cond, bb_body, &.{}, bb_exit, &.{});

        const ps = try f.appendInst(gpa, bb_body, .ptr_add, .ptr, .{ .bin = .{ .a = src, .b = iv } });
        const lb = try f.appendInst(gpa, bb_body, .load, .i8, .{ .load = .{ .ptr = ps, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });
        const ext = try f.appendInst(gpa, bb_body, .sext, .i32, .{ .un = .{ .a = lb } });
        const gt = try f.appendInst(gpa, bb_body, .icmp, .i1, .{ .icmp = .{ .cond = .sgt, .a = ext, .b = thresh } });
        const sel = try f.appendInst(gpa, bb_body, .select, .i32, .{ .select = .{ .cond = gt, .t = ext, .f = zero32 } });
        const doff = try f.appendInst(gpa, bb_body, .shl, .i64, .{ .bin = .{ .a = iv, .b = csh2 } });
        const pd = try f.appendInst(gpa, bb_body, .ptr_add, .ptr, .{ .bin = .{ .a = dst, .b = doff } });
        _ = try f.appendInst(gpa, bb_body, .store, .void, .{ .store = .{ .ptr = pd, .val = sel, .off = 0, .flags = ir.MemFlags.fromAlign(4) } });
        const iv_next = try f.appendInst(gpa, bb_body, .add, .i64, .{ .bin = .{ .a = iv, .b = c1 } });
        _ = try f.addJmp(gpa, bb_body, bb_hdr, &.{iv_next});
        _ = try f.addRet(gpa, bb_exit, &.{});

        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        const st = try vec_loop.run(gpa, &f, &cfg, neon_cfg);
        try testing.expectEqual(@as(u32, 1), st.loops_vectorized);
        try testing.expectEqual(@as(u32, 1), st.maps_vectorized);
        _ = try simplify_cfg.run(gpa, &f);
        try verify_mod.verify(gpa, &f);
        cfg.deinit(gpa);
        cfg = try Cfg.compute(gpa, &f);

        var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        var saw_vload_ext = false;
        var saw_vcmp = false;
        var saw_vselect = false;
        for (isel_res.vfunc.insts.items) |vi| {
            switch (@as(a64_isel.A64Op, @fromBackingInt(vi.arch_op))) {
                .vload_ext => saw_vload_ext = true,
                .vcmp => saw_vcmp = true,
                .vselect => saw_vselect = true,
                else => {},
            }
        }
        try testing.expect(saw_vload_ext);
        try testing.expect(saw_vcmp);
        try testing.expect(saw_vselect);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        _ = try mach_licm.run(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
    }
}

test "AArch64 NEON: isel edge-case guards and tied-operand constraints" {
    const gpa = testing.allocator;

    // 1. `vbin.mul` on `.i64` must be rejected cleanly (no `MUL v.2d` on NEON).
    {
        var f = Func.init("a64_reject_v64_mul", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const v = try f.appendInst(gpa, bb0, .load, .v128, .{ .load = .{ .ptr = p, .off = 0, .flags = ir.MemFlags.fromAlign(16) } });
        const m = try f.appendInst(gpa, bb0, .vbin, .v128, .{ .vbin = .{ .op = .mul, .elem = .i64, .a = v, .b = v } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = p, .val = m, .off = 0, .flags = ir.MemFlags.fromAlign(16) } });
        _ = try f.addRet(gpa, bb0, &.{});
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        try testing.expectError(error.Unsupported, a64_isel.select(gpa, &f, &cfg, .{}));
    }

    // 2. Scalar `select` on `.v128` must be rejected cleanly (`fcsel` cannot select `q` regs).
    {
        var f = Func.init("a64_reject_scalar_v128_sel", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const c = try f.addBlockParam(gpa, bb0, .i1);
        const v = try f.appendInst(gpa, bb0, .load, .v128, .{ .load = .{ .ptr = p, .off = 0, .flags = ir.MemFlags.fromAlign(16) } });
        const z = try f.appendInst(gpa, bb0, .vzero, .v128, .{ .none = {} });
        const s = try f.appendInst(gpa, bb0, .select, .v128, .{ .select = .{ .cond = c, .t = v, .f = z } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = p, .val = s, .off = 0, .flags = ir.MemFlags.fromAlign(16) } });
        _ = try f.addRet(gpa, bb0, &.{});
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        try testing.expectError(error.Unsupported, a64_isel.select(gpa, &f, &cfg, .{}));
    }

    // 3. Mixed `v128 <-> f64` bitcast rejected; identity `v128 <-> v128` bitcast accepted.
    {
        var f = Func.init("a64_reject_mixed_bitcast", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const v = try f.appendInst(gpa, bb0, .load, .v128, .{ .load = .{ .ptr = p, .off = 0, .flags = ir.MemFlags.fromAlign(16) } });
        const b = try f.appendInst(gpa, bb0, .bitcast, .f64, .{ .un = .{ .a = v } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = p, .val = b, .off = 0, .flags = ir.MemFlags.fromAlign(8) } });
        _ = try f.addRet(gpa, bb0, &.{});
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        try testing.expectError(error.Unsupported, a64_isel.select(gpa, &f, &cfg, .{}));
    }

    // 4. `.v128` entry block_param live across a call sets `clobbers_fp == 0xffff_ffff` and spills 16B/16-align.
    {
        var f = Func.init("a64_v128_param_call", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const vp = try f.addBlockParam(gpa, bb0, .v128);
        _ = try f.addCall(gpa, bb0, .void, .nav, 77, 0, &.{p});
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = p, .val = vp, .off = 0, .flags = ir.MemFlags.fromAlign(16) } });
        _ = try f.addRet(gpa, bb0, &.{});
        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);

        var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        var checked_call = false;
        for (isel_res.vfunc.insts.items) |vi| {
            if (vi.flags.is_call) {
                try testing.expectEqual(a64_target.call_clobbers_fp, vi.clobbers_fp);
                checked_call = true;
            }
        }
        try testing.expect(checked_call);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var has_16b_spill = false;
        for (alloc.spill_slots) |ss| {
            if (ss.size == 16 and ss.alignment == 16) has_16b_spill = true;
        }
        try testing.expect(has_16b_spill);
        // No bogus `d8..d15` prologue/epilogue saves when only a `v128` crosses the call.
        try testing.expectEqual(@as(u64, 0), alloc.used_callee_saved_fp);
    }

    // 4b. Scalar `f64` live across a call alongside a `v128` live across the call:
    //     `v128` spills to a 16B/16-align slot while `f64` stays in `d8..d15` with zero 8B FP spills.
    {
        var f = Func.init("a64_v128_and_f64_across_call", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .f64);
        const bb0 = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const vp = try f.addBlockParam(gpa, bb0, .v128);
        const fs = try f.addBlockParam(gpa, bb0, .f64);
        _ = try f.addCall(gpa, bb0, .void, .nav, 78, 0, &.{p});
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = p, .val = vp, .off = 0, .flags = ir.MemFlags.fromAlign(16) } });
        _ = try f.addRet(gpa, bb0, &.{fs});
        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);

        var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        var has_16b_spill = false;
        var has_8b_spill = false;
        for (alloc.spill_slots) |ss| {
            if (ss.size == 16 and ss.alignment == 16) has_16b_spill = true;
            if (ss.size == 8) has_8b_spill = true;
        }
        try testing.expect(has_16b_spill);
        try testing.expect(!has_8b_spill);
        try testing.expect(alloc.used_callee_saved_fp != 0);
    }

    // 4c. Float `vbin` with integer-only op (`smax`) must be rejected cleanly by ISel.
    {
        var f = Func.init("a64_reject_fp_smax", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const v = try f.appendInst(gpa, bb0, .load, .v128, .{ .load = .{ .ptr = p, .off = 0, .flags = ir.MemFlags.fromAlign(16) } });
        const bad = try f.appendInst(gpa, bb0, .vbin, .v128, .{ .vbin = .{ .op = .smax, .elem = .f32, .a = v, .b = v } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = p, .val = bad, .off = 0, .flags = ir.MemFlags.fromAlign(16) } });
        _ = try f.addRet(gpa, bb0, &.{});
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        try testing.expectError(error.Unsupported, a64_isel.select(gpa, &f, &cfg, .{}));
    }

    // 5. Verify exact `.tied` constraints on `vfma` (c=3), `vinsert` (vec=1), `vselect` (mask=1).
    {
        var f = Func.init("a64_neon_tied_check", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const s = try f.addBlockParam(gpa, bb0, .f32);
        const va = try f.appendInst(gpa, bb0, .load, .v128, .{ .load = .{ .ptr = p, .off = 0, .flags = ir.MemFlags.fromAlign(16) } });
        const vb = try f.appendInst(gpa, bb0, .load, .v128, .{ .load = .{ .ptr = p, .off = 16, .flags = ir.MemFlags.fromAlign(16) } });
        const vc = try f.appendInst(gpa, bb0, .load, .v128, .{ .load = .{ .ptr = p, .off = 32, .flags = ir.MemFlags.fromAlign(16) } });
        const fm = try f.appendInst(gpa, bb0, .vfma, .v128, .{ .vfma = .{ .elem = .f32, .a = va, .b = vb, .c = vc } });
        const ins = try f.appendInst(gpa, bb0, .vinsert, .v128, .{ .vinsert = .{ .elem = .f32, .lane = 1, .vec = fm, .val = s } });
        const msk = try f.appendInst(gpa, bb0, .vcmp, .v128, .{ .vcmp = .{ .elem = .f32, .is_float = true, .cond = @backingInt(ir.FCmpCond.one), .a = ins, .b = va } });
        const sel = try f.appendInst(gpa, bb0, .vselect, .v128, .{ .vselect = .{ .elem = .f32, .mask = msk, .t = ins, .f = vb } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = p, .val = sel, .off = 48, .flags = ir.MemFlags.fromAlign(16) } });
        _ = try f.addRet(gpa, bb0, &.{});
        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);

        var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        const vf = &isel_res.vfunc;
        for (vf.insts.items) |vi| {
            const ops = vf.operands.items[vi.operands.start .. vi.operands.start + vi.operands.len];
            switch (@as(a64_isel.A64Op, @fromBackingInt(vi.arch_op))) {
                .vfma => try testing.expectEqual(mach.RegConstraint{ .tied = 3 }, ops[0].constraint),
                .vinsert => try testing.expectEqual(mach.RegConstraint{ .tied = 1 }, ops[0].constraint),
                .vselect => try testing.expectEqual(mach.RegConstraint{ .tied = 1 }, ops[0].constraint),
                else => {},
            }
        }
    }
}

test "zest-hlo: vec_loop speculative stride-1 fast-arm vectorization (UTF-8 ASCII fast-path, bit-exact eval + AArch64 NEON)" {
    const gpa = testing.allocator;

    const buildUtf8Like = struct {
        fn build(alloc: std.mem.Allocator, volatile_load: bool) !Func {
            var f = Func.init("utf8_fast_arm_test", .{ .ptr_bits = 64, .endian = .little });
            errdefer f.deinit(alloc);
            try f.addRetType(alloc, .i64);

            const bb0 = try f.addBlock(alloc);
            const bb1 = try f.addBlock(alloc);
            const bb2 = try f.addBlock(alloc);
            const bb3 = try f.addBlock(alloc);
            const bb4 = try f.addBlock(alloc);
            const bb5 = try f.addBlock(alloc);
            const bb6 = try f.addBlock(alloc);
            const bb7 = try f.addBlock(alloc);
            const bb_err = try f.addBlock(alloc);

            const base = try f.addBlockParam(alloc, bb0, .ptr);
            const len = try f.addBlockParam(alloc, bb0, .i64);
            const c0 = try f.addIconst(alloc, bb0, .i64, 0);
            const c1 = try f.addIconst(alloc, bb0, .i64, 1);
            const c2 = try f.addIconst(alloc, bb0, .i64, 2);
            const c128 = try f.addIconst(alloc, bb0, .i8, 128);
            const c194 = try f.addIconst(alloc, bb0, .i8, 0xC2);
            const c192 = try f.addIconst(alloc, bb0, .i8, 0xC0);
            const has_any = try f.appendInst(alloc, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ugt, .a = len, .b = c0 } });
            _ = try f.addBrIf(alloc, bb0, has_any, bb2, &.{ c0, c0 }, bb1, &.{c0});

            const res = try f.addBlockParam(alloc, bb1, .i64);
            _ = try f.addRet(alloc, bb1, &.{res});

            const i = try f.addBlockParam(alloc, bb2, .i64);
            const cp = try f.addBlockParam(alloc, bb2, .i64);
            const p = try f.appendInst(alloc, bb2, .ptr_add, .ptr, .{ .bin = .{ .a = base, .b = i } });
            var mf = ir.MemFlags.fromAlign(1);
            mf.is_volatile = volatile_load;
            const b0 = try f.appendInst(alloc, bb2, .load, .i8, .{ .load = .{ .ptr = p, .off = 0, .flags = mf } });
            const is_ascii = try f.appendInst(alloc, bb2, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = b0, .b = c128 } });
            _ = try f.addBrIf(alloc, bb2, is_ascii, bb3, &.{}, bb4, &.{});

            const i_next1 = try f.appendInst(alloc, bb3, .add, .i64, .{ .bin = .{ .a = i, .b = c1 } });
            const cp_next1 = try f.appendInst(alloc, bb3, .add, .i64, .{ .bin = .{ .a = cp, .b = c1 } });
            const more1 = try f.appendInst(alloc, bb3, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = i_next1, .b = len } });
            _ = try f.addBrIf(alloc, bb3, more1, bb2, &.{ i_next1, cp_next1 }, bb1, &.{cp_next1});

            const bad_lead = try f.appendInst(alloc, bb4, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = b0, .b = c194 } });
            _ = try f.addBrIf(alloc, bb4, bad_lead, bb_err, &.{}, bb5, &.{});

            const i_p1 = try f.appendInst(alloc, bb5, .add, .i64, .{ .bin = .{ .a = i, .b = c1 } });
            const oob = try f.appendInst(alloc, bb5, .icmp, .i1, .{ .icmp = .{ .cond = .uge, .a = i_p1, .b = len } });
            _ = try f.addBrIf(alloc, bb5, oob, bb_err, &.{}, bb6, &.{});

            const p1 = try f.appendInst(alloc, bb6, .ptr_add, .ptr, .{ .bin = .{ .a = base, .b = i_p1 } });
            const b1 = try f.appendInst(alloc, bb6, .load, .i8, .{ .load = .{ .ptr = p1, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });
            const masked = try f.appendInst(alloc, bb6, .bit_and, .i8, .{ .bin = .{ .a = b1, .b = c192 } });
            const bad_cont = try f.appendInst(alloc, bb6, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = masked, .b = c128 } });
            _ = try f.addBrIf(alloc, bb6, bad_cont, bb_err, &.{}, bb7, &.{});

            const i_next2 = try f.appendInst(alloc, bb7, .add, .i64, .{ .bin = .{ .a = i, .b = c2 } });
            const cp_next2 = try f.appendInst(alloc, bb7, .add, .i64, .{ .bin = .{ .a = cp, .b = c1 } });
            const more2 = try f.appendInst(alloc, bb7, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = i_next2, .b = len } });
            _ = try f.addBrIf(alloc, bb7, more2, bb2, &.{ i_next2, cp_next2 }, bb1, &.{cp_next2});

            _ = try f.addRet(alloc, bb_err, &.{c0});

            f.param_slice_len[0] = 1; // models `data: []const u8`
            try verify_mod.verify(alloc, &f);
            return f;
        }
    }.build;

    // 1. Positive: vectorizes for v128 (NEON) and v256 (AVX2), bit-exact across edge cases.
    const vec_widths = [_]u8{ 16, 32 };
    for (vec_widths) |vw| {
        var orig = try buildUtf8Like(gpa, false);
        defer orig.deinit(gpa);
        var opt = try buildUtf8Like(gpa, false);
        defer opt.deinit(gpa);

        var cfg = try Cfg.compute(gpa, &opt);
        defer cfg.deinit(gpa);
        const st = try vec_loop.run(gpa, &opt, &cfg, .{
            .vec_bytes = vw,
            .unroll_factor = 4,
            .has_int_minmax = true,
            .has_vselect = true,
        });
        try testing.expect(st.loops_vectorized >= 1);
        try testing.expectEqual(@as(u32, 1), st.fast_arms_vectorized);
        try verify_mod.verify(gpa, &opt);

        const samples = [_][]const u8{
            "",
            "A",
            "0123456789abcde",
            "0123456789abcdef",
            "0123456789abcdefX",
            "The quick brown fox jumps over the lazy dog. Caf\xc3\xa9 na\xc3\xafve r\xc3\xa9sum\xc3\xa9!",
            "\xc3\xa9\xc3\xaf\xc3\xa9\xc3\xaf",
            "The quick brown fox jumps over the lazy dog.\x80bad",
            "\xff",
        };
        var mem_buf: [256]u8 = @splat(0);
        for (samples) |s| {
            @memset(&mem_buf, 0xaa);
            @memcpy(mem_buf[0..s.len], s);
            const r_orig = evalVecSsa(&orig, &mem_buf, &.{ 0, s.len });
            const r_opt = evalVecSsa(&opt, &mem_buf, &.{ 0, s.len });
            try testing.expectEqual(r_orig, r_opt);
        }

        if (vw == 16) {
            var cfg_post = try Cfg.compute(gpa, &opt);
            defer cfg_post.deinit(gpa);
            var isel_res = try a64_isel.select(gpa, &opt, &cfg_post, .{});
            defer isel_res.deinit(gpa);
            _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
            var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
            defer alloc.deinit(gpa);
        }
    }

    // 2. Negative: volatile byte load MUST NOT vectorize.
    {
        var vol = try buildUtf8Like(gpa, true);
        defer vol.deinit(gpa);
        var cfg = try Cfg.compute(gpa, &vol);
        defer cfg.deinit(gpa);
        const st = try vec_loop.run(gpa, &vol, &cfg, .{
            .vec_bytes = 16,
            .unroll_factor = 4,
            .has_int_minmax = true,
            .has_vselect = true,
        });
        try testing.expectEqual(@as(u32, 0), st.loops_vectorized);
    }
}

test "zest-hlo: vec_loop speculative stride-1 fast-arm predicates, top-tested form, and safety guards" {
    const gpa = testing.allocator;

    const ScannerOpts = struct {
        top_tested: bool = false,
        cond: ir.ICmpCond = .ult,
        thresh: u8 = 0x80,
        commuted: bool = false,
        invert_branch: bool = false,
        store_in_fast_arm: bool = false,
        non_const_step: bool = false,
        non_const_thresh: bool = false,
        pass_param_before_on_exit: bool = false,
        direct_exit_use_in_top_tested: bool = false,
        hoisted_back_arg_exit: bool = false,
        local_const_limit: ?u64 = null,
        min_capped_limit: ?u64 = null,
        raw_ptr_unbounded: bool = false,
        narrow_acc_step: ?u8 = null,
        extra_load_before_byte: bool = false,
        early_ret_slow: bool = false,
    };

    const buildScanner = struct {
        fn build(alloc: std.mem.Allocator, opts: ScannerOpts) !Func {
            var f = Func.init("fast_arm_scanner_test", .{ .ptr_bits = 64, .endian = .little });
            errdefer f.deinit(alloc);
            try f.addRetType(alloc, .i64);

            const bb0 = try f.addBlock(alloc);
            const bb_exit = try f.addBlock(alloc);
            const bb_hdr = try f.addBlock(alloc);
            const bb_body = if (opts.top_tested) try f.addBlock(alloc) else bb_hdr;
            const bb_fast = try f.addBlock(alloc);
            const bb_slow = try f.addBlock(alloc);

            const base = try f.addBlockParam(alloc, bb0, .ptr);
            const len = try f.addBlockParam(alloc, bb0, .i64);
            if (!opts.raw_ptr_unbounded) {
                f.param_slice_len[0] = 1; // models `data: []const u8`
            }
            const dyn_step = if (opts.non_const_step) try f.addBlockParam(alloc, bb0, .i64) else ir.InstId.none;
            const dyn_thresh = if (opts.non_const_thresh) try f.addBlockParam(alloc, bb0, .i8) else ir.InstId.none;
            const c0 = try f.addIconst(alloc, bb0, .i64, 0);
            const c1 = try f.addIconst(alloc, bb0, .i64, 1);
            const c2 = try f.addIconst(alloc, bb0, .i64, 2);
            const acc_ty: ir.ScalarType = if (opts.narrow_acc_step != null) .i8 else .i64;
            const acc_init = try f.addIconst(alloc, bb0, acc_ty, 0);
            const c_step = if (opts.narrow_acc_step) |ns|
                try f.addIconst(alloc, bb0, .i8, ns)
            else if (opts.non_const_step)
                dyn_step
            else
                c1;
            const c_thresh = if (opts.non_const_thresh)
                dyn_thresh
            else
                try f.addIconst(alloc, bb0, .i8, opts.thresh);

            const capped_limit: ir.InstId = if (opts.min_capped_limit) |cap| blk: {
                const c_cap = try f.addIconst(alloc, bb0, .i64, cap);
                const lt = try f.appendInst(alloc, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = len, .b = c_cap } });
                break :blk try f.appendInst(alloc, bb0, .select, .i64, .{ .select = .{ .cond = lt, .t = len, .f = c_cap } });
            } else len;

            if (opts.top_tested) {
                _ = try f.addJmp(alloc, bb0, bb_hdr, &.{ c0, acc_init });
            } else {
                const eff_len = if (opts.local_const_limit) |lm| try f.addIconst(alloc, bb0, .i64, lm) else capped_limit;
                const has_any = try f.appendInst(alloc, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ugt, .a = eff_len, .b = c0 } });
                _ = try f.addBrIf(alloc, bb0, has_any, bb_hdr, &.{ c0, acc_init }, bb_exit, &.{acc_init});
            }

            const i = try f.addBlockParam(alloc, bb_hdr, .i64);
            const acc = try f.addBlockParam(alloc, bb_hdr, acc_ty);
            if (opts.direct_exit_use_in_top_tested) {
                const rv = if (acc_ty == .i8)
                    try f.appendInst(alloc, bb_exit, .zext, .i64, .{ .un = .{ .a = acc } })
                else
                    acc;
                _ = try f.addRet(alloc, bb_exit, &.{rv});
            } else {
                const res = try f.addBlockParam(alloc, bb_exit, acc_ty);
                const rv = if (acc_ty == .i8)
                    try f.appendInst(alloc, bb_exit, .zext, .i64, .{ .un = .{ .a = res } })
                else
                    res;
                _ = try f.addRet(alloc, bb_exit, &.{rv});
            }

            const hoisted_acc_next = if (opts.hoisted_back_arg_exit)
                try f.appendInst(alloc, bb_hdr, .add, acc_ty, .{ .bin = .{ .a = acc, .b = c_step } })
            else
                ir.InstId.none;

            const hdr_limit = if (opts.local_const_limit) |lm|
                try f.addIconst(alloc, bb_hdr, .i64, lm)
            else
                capped_limit;
            if (opts.top_tested) {
                const more = try f.appendInst(alloc, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = i, .b = hdr_limit } });
                if (opts.direct_exit_use_in_top_tested) {
                    _ = try f.addBrIf(alloc, bb_hdr, more, bb_body, &.{}, bb_exit, &.{});
                } else {
                    const exit_arg = if (opts.hoisted_back_arg_exit) hoisted_acc_next else acc;
                    _ = try f.addBrIf(alloc, bb_hdr, more, bb_body, &.{}, bb_exit, &.{exit_arg});
                }
            }

            if (opts.extra_load_before_byte) {
                _ = try f.appendInst(alloc, bb_body, .load, .i8, .{ .load = .{ .ptr = base, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });
            }
            const p = try f.appendInst(alloc, bb_body, .ptr_add, .ptr, .{ .bin = .{ .a = base, .b = i } });
            const b = try f.appendInst(alloc, bb_body, .load, .i8, .{ .load = .{ .ptr = p, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });
            const cmp_a = if (opts.commuted) c_thresh else b;
            const cmp_b = if (opts.commuted) b else c_thresh;
            const raw_cond = try f.appendInst(alloc, bb_body, .icmp, .i1, .{ .icmp = .{ .cond = opts.cond, .a = cmp_a, .b = cmp_b } });
            if (opts.invert_branch) {
                _ = try f.addBrIf(alloc, bb_body, raw_cond, bb_slow, &.{}, bb_fast, &.{});
            } else {
                _ = try f.addBrIf(alloc, bb_body, raw_cond, bb_fast, &.{}, bb_slow, &.{});
            }

            if (opts.store_in_fast_arm) {
                _ = try f.appendInst(alloc, bb_fast, .store, .void, .{
                    .store = .{ .ptr = base, .val = b, .off = 0, .flags = ir.MemFlags.fromAlign(1) },
                });
            }
            const i_next1 = try f.appendInst(alloc, bb_fast, .add, .i64, .{ .bin = .{ .a = i, .b = c1 } });
            const acc_next1 = if (opts.hoisted_back_arg_exit)
                hoisted_acc_next
            else
                try f.appendInst(alloc, bb_fast, .add, acc_ty, .{ .bin = .{ .a = acc, .b = c_step } });
            if (opts.top_tested) {
                _ = try f.addJmp(alloc, bb_fast, bb_hdr, &.{ i_next1, acc_next1 });
            } else {
                const fast_limit = if (opts.local_const_limit) |lm|
                    try f.addIconst(alloc, bb_fast, .i64, lm)
                else
                    capped_limit;
                const more1 = try f.appendInst(alloc, bb_fast, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = i_next1, .b = fast_limit } });
                const exit_val = if (opts.pass_param_before_on_exit) acc else acc_next1;
                _ = try f.addBrIf(alloc, bb_fast, more1, bb_hdr, &.{ i_next1, acc_next1 }, bb_exit, &.{exit_val});
            }

            // Slow arm: either early-return current `acc` (for `limit == maxInt(u64)` testing)
            // or skip 2 bytes and add 3 (1 for narrow `i8`) so slow vs fast paths differ.
            if (opts.early_ret_slow) {
                _ = try f.addRet(alloc, bb_slow, &.{acc});
            } else {
                const i_next2 = try f.appendInst(alloc, bb_slow, .add, .i64, .{ .bin = .{ .a = i, .b = c2 } });
                const slow_step = if (acc_ty == .i8)
                    try f.addIconst(alloc, bb_slow, .i8, 1)
                else
                    try f.addIconst(alloc, bb_slow, .i64, 3);
                const acc_next2 = try f.appendInst(alloc, bb_slow, .add, acc_ty, .{ .bin = .{ .a = acc, .b = slow_step } });
                if (opts.top_tested) {
                    _ = try f.addJmp(alloc, bb_slow, bb_hdr, &.{ i_next2, acc_next2 });
                } else {
                    const slow_limit = if (opts.local_const_limit) |lm|
                        try f.addIconst(alloc, bb_slow, .i64, lm)
                    else
                        capped_limit;
                    const more2 = try f.appendInst(alloc, bb_slow, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = i_next2, .b = slow_limit } });
                    const exit_val = if (opts.pass_param_before_on_exit) acc else acc_next2;
                    _ = try f.addBrIf(alloc, bb_slow, more2, bb_hdr, &.{ i_next2, acc_next2 }, bb_exit, &.{exit_val});
                }
            }

            try verify_mod.verify(alloc, &f);
            return f;
        }
    }.build;

    const verifyPositive = struct {
        fn check(alloc: std.mem.Allocator, opts: ScannerOpts, samples: []const []const u8, vec_widths: []const u8) !void {
            for (vec_widths) |vw| {
                var orig = try buildScanner(alloc, opts);
                defer orig.deinit(alloc);
                var opt = try buildScanner(alloc, opts);
                defer opt.deinit(alloc);

                var cfg = try Cfg.compute(alloc, &opt);
                defer cfg.deinit(alloc);
                const st = try vec_loop.run(alloc, &opt, &cfg, .{
                    .vec_bytes = vw,
                    .unroll_factor = 4,
                    .has_int_minmax = true,
                    .has_vselect = true,
                });
                try testing.expect(st.loops_vectorized >= 1);
                try testing.expectEqual(@as(u32, 1), st.fast_arms_vectorized);
                try verify_mod.verify(alloc, &opt);

                var mem_buf: [256]u8 = @splat(0);
                for (samples) |s| {
                    @memset(&mem_buf, 0xaa);
                    @memcpy(mem_buf[0..s.len], s);
                    const lim = opts.local_const_limit orelse s.len;
                    const r_orig = evalVecSsa(&orig, &mem_buf, &.{ 0, lim });
                    const r_opt = evalVecSsa(&opt, &mem_buf, &.{ 0, lim });
                    try testing.expectEqual(r_orig, r_opt);
                }

                if (vw == 16) {
                    var cfg_post = try Cfg.compute(alloc, &opt);
                    defer cfg_post.deinit(alloc);
                    var isel_res = try a64_isel.select(alloc, &opt, &cfg_post, .{});
                    defer isel_res.deinit(alloc);
                    _ = try mach.splitCriticalEdges(alloc, &isel_res.vfunc);
                    var reg = try regalloc.allocate(alloc, &isel_res.vfunc);
                    defer reg.deinit(alloc);
                }
            }
        }
    }.check;

    const widths = [_]u8{ 16, 32 };
    const nl_samples = [_][]const u8{
        "a",
        "0123456789abcde",
        "0123456789abcdef",
        "0123456789abcdefX",
        "line1_with_more_than_thirty_two_chars_no_nl\nnext\n",
        "\n\n0123456789abcdef0123456789abcdef0123456789abcdef",
    };
    const ge_samples = [_][]const u8{
        "Z",
        "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789",
        "0123456789012345678901234567890123456789!end",
        "!!ABCDEFGHIJKLMNOPQRSTUVWXYZ01234567890123456789",
    };

    // 1. `b != '\n'` (direct `ne` and inverted `==` -> `ne`).
    try verifyPositive(gpa, .{ .cond = .ne, .thresh = '\n' }, &nl_samples, &widths);
    try verifyPositive(gpa, .{ .cond = .eq, .thresh = '\n', .invert_branch = true }, &nl_samples, &widths);

    // 2. `b >= '0'` (direct `uge` and commuted `'0' <= b` -> `b >= '0'`).
    try verifyPositive(gpa, .{ .cond = .uge, .thresh = '0' }, &ge_samples, &widths);
    try verifyPositive(gpa, .{ .cond = .ule, .thresh = '0', .commuted = true }, &ge_samples, &widths);

    // 3. Top-tested loop forms: both direct exit (`exit_args`) and header-param use in `exit_bb`.
    try verifyPositive(gpa, .{ .top_tested = true, .cond = .ult, .thresh = 0x80 }, &nl_samples, &widths);
    try verifyPositive(gpa, .{ .top_tested = true, .cond = .ne, .thresh = '\n', .direct_exit_use_in_top_tested = true }, &nl_samples, &widths);

    // 4. Bottom-tested exit passing `header` param directly (pre-increment `param_before`).
    try verifyPositive(gpa, .{ .cond = .ult, .thresh = 0x80, .pass_param_before_on_exit = true }, &nl_samples, &widths);

    // 5. `@min(slice.len, 40)` clamped bound IS proven dereferenceable and vectorizes cleanly.
    try verifyPositive(gpa, .{ .cond = .ne, .thresh = '\n', .min_capped_limit = 40 }, &[_][]const u8{
        "0123456789012345678901234567890123456789",
        "01234567890123456789012345678901\n3456789",
        "short",
    }, &widths);

    // 5b. Finding 1 regression: top-tested loop with `header`-hoisted `acc_next = add acc, 1`
    //     passed in `exit_args` must fall back to `vec_step -> header` (exact at len=1 and len=17).
    try verifyPositive(gpa, .{ .top_tested = true, .cond = .ult, .thresh = 0x80, .hoisted_back_arg_exit = true }, &[_][]const u8{
        "A",
        "0123456789abcdefX",
        "0123456789abcdef0123456789abcdefX",
    }, &widths);

    // 6. Narrow `i8` accumulator wrapping increment `W *% step` (e.g. `32 *% 10 = 64 mod 256`).
    try verifyPositive(gpa, .{ .cond = .ult, .thresh = 0x80, .narrow_acc_step = 10 }, &[_][]const u8{
        "0123456789012345678901234567890123456789",
        "01234567890123456789\xc0\xc101234567890123456789",
    }, &widths);

    // 6b. Boundary thresholds `C = 0` and `C = 255` across all 5 predicates.
    const boundary_bytes = [_]u8{
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x01, 0x7f, 0x80, 0xfe, 0xff, 0xff, 0xff,
        0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
        0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
    };
    const all_ones: [40]u8 = @splat(0xff);
    const all_zeros: [40]u8 = @splat(0x00);
    const b_samples = [_][]const u8{ &boundary_bytes, &all_ones, &all_zeros };
    inline for (.{ ir.ICmpCond.ult, ir.ICmpCond.ule, ir.ICmpCond.ugt, ir.ICmpCond.uge, ir.ICmpCond.ne }) |pcond| {
        try verifyPositive(gpa, .{ .cond = pcond, .thresh = 0 }, &b_samples, &widths);
        try verifyPositive(gpa, .{ .cond = pcond, .thresh = 255 }, &b_samples, &widths);
    }

    // 6c. Wraparound check: `limit == maxInt(u64)` with early-returning mismatch inside `mem_buf`
    //     exercises `fast_arm -> vec_guard -> vec_body -> vec_step` without underflow or overflow.
    for (widths) |vw| {
        const wopts: ScannerOpts = .{ .cond = .ne, .thresh = 0xff, .early_ret_slow = true };
        var orig = try buildScanner(gpa, wopts);
        defer orig.deinit(gpa);
        var opt = try buildScanner(gpa, wopts);
        defer opt.deinit(gpa);
        var cfg = try Cfg.compute(gpa, &opt);
        defer cfg.deinit(gpa);
        const st = try vec_loop.run(gpa, &opt, &cfg, .{
            .vec_bytes = vw,
            .unroll_factor = 4,
            .has_int_minmax = true,
            .has_vselect = true,
        });
        try testing.expectEqual(@as(u32, 1), st.fast_arms_vectorized);
        try verify_mod.verify(gpa, &opt);

        var mem_buf: [256]u8 = @splat('A');
        mem_buf[40] = 0xff;
        const r_orig = evalVecSsa(&orig, &mem_buf, &.{ 0, std.math.maxInt(u64) });
        const r_opt = evalVecSsa(&opt, &mem_buf, &.{ 0, std.math.maxInt(u64) });
        try testing.expectEqual(@as(u64, 40), r_orig);
        try testing.expectEqual(r_orig, r_opt);
    }

    // 7. Negative: `ne` requires `has_vselect`.
    {
        var f = try buildScanner(gpa, .{ .cond = .ne, .thresh = '\n' });
        defer f.deinit(gpa);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        const st = try vec_loop.run(gpa, &f, &cfg, .{
            .vec_bytes = 16,
            .unroll_factor = 4,
            .has_int_minmax = true,
            .has_vselect = false,
        });
        try testing.expectEqual(@as(u32, 0), st.loops_vectorized);
        try testing.expectEqual(@as(u32, 0), st.fast_arms_vectorized);
    }

    // 8. Negative safety guards: store in fast arm, non-const step, non-const threshold,
    //    extra load before byte, raw unbounded pointer (`param_slice_len[0] == 0xff`),
    //    and unprovable local constant limit (`40` vs unconstrained `slice.len`).
    const neg_cases = [_]ScannerOpts{
        .{ .store_in_fast_arm = true },
        .{ .non_const_step = true },
        .{ .non_const_thresh = true },
        .{ .extra_load_before_byte = true },
        .{ .raw_ptr_unbounded = true },
        .{ .cond = .ne, .thresh = '\n', .local_const_limit = 40 },
    };
    for (neg_cases) |neg| {
        var f = try buildScanner(gpa, neg);
        defer f.deinit(gpa);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        const st = try vec_loop.run(gpa, &f, &cfg, .{
            .vec_bytes = 16,
            .unroll_factor = 4,
            .has_int_minmax = true,
            .has_vselect = true,
        });
        try testing.expectEqual(@as(u32, 0), st.loops_vectorized);
        try testing.expectEqual(@as(u32, 0), st.fast_arms_vectorized);
    }
}

test "zest-hlo: vectorizeSlpLoop remaps fast_arm invariant exit args" {
    const gpa = testing.allocator;

    const buildCombo = struct {
        fn build(alloc: std.mem.Allocator) !Func {
            var f = Func.init("slp_feeds_fast_arm", .{ .ptr_bits = 64, .endian = .little });
            errdefer f.deinit(alloc);
            try f.addRetType(alloc, .i64);

            const bb0 = try f.addBlock(alloc);
            const bb_slp_hdr = try f.addBlock(alloc);
            const bb_slp_body = try f.addBlock(alloc);
            const bb_fast_entry = try f.addBlock(alloc);
            const bb_fast_hdr = try f.addBlock(alloc);
            const bb_fast_arm = try f.addBlock(alloc);
            const bb_fast_slow = try f.addBlock(alloc);
            const bb_ret = try f.addBlock(alloc);

            const byte_base = try f.addBlockParam(alloc, bb0, .ptr);
            const byte_len = try f.addBlockParam(alloc, bb0, .i64);
            const slp_base = try f.addBlockParam(alloc, bb0, .ptr);
            const slp_len = try f.addBlockParam(alloc, bb0, .i64);
            f.param_slice_len[0] = 1;

            const c0 = try f.addIconst(alloc, bb0, .i64, 0);
            const c1 = try f.addIconst(alloc, bb0, .i64, 1);
            const c2 = try f.addIconst(alloc, bb0, .i64, 2);
            const c8 = try f.addIconst(alloc, bb0, .i64, 8);
            const c128 = try f.addIconst(alloc, bb0, .i8, 128);
            _ = try f.addJmp(alloc, bb0, bb_slp_hdr, &.{ c0, c0, c0 });

            // Loop 1: 2-lane `i64` SLP accumulator (`exit_unique_pred = true` into `bb_fast_entry`).
            const k = try f.addBlockParam(alloc, bb_slp_hdr, .i64);
            const s0 = try f.addBlockParam(alloc, bb_slp_hdr, .i64);
            const s1 = try f.addBlockParam(alloc, bb_slp_hdr, .i64);
            const slp_more = try f.appendInst(alloc, bb_slp_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = k, .b = slp_len } });
            _ = try f.addBrIf(alloc, bb_slp_hdr, slp_more, bb_slp_body, &.{}, bb_fast_entry, &.{});

            const k_sh = try f.appendInst(alloc, bb_slp_body, .shl, .i64, .{ .bin = .{ .a = k, .b = try f.addIconst(alloc, bb_slp_body, .i64, 3) } });
            const p0 = try f.appendInst(alloc, bb_slp_body, .ptr_add, .ptr, .{ .bin = .{ .a = slp_base, .b = k_sh } });
            const p1 = try f.appendInst(alloc, bb_slp_body, .ptr_add, .ptr, .{ .bin = .{ .a = p0, .b = c8 } });
            const v0 = try f.appendInst(alloc, bb_slp_body, .load, .i64, .{ .load = .{ .ptr = p0, .off = 0, .flags = ir.MemFlags.fromAlign(8) } });
            const v1 = try f.appendInst(alloc, bb_slp_body, .load, .i64, .{ .load = .{ .ptr = p1, .off = 0, .flags = ir.MemFlags.fromAlign(8) } });
            const s0_n = try f.appendInst(alloc, bb_slp_body, .add, .i64, .{ .bin = .{ .a = s0, .b = v0 } });
            const s1_n = try f.appendInst(alloc, bb_slp_body, .add, .i64, .{ .bin = .{ .a = s1, .b = v1 } });
            const k_n = try f.appendInst(alloc, bb_slp_body, .add, .i64, .{ .bin = .{ .a = k, .b = c2 } });
            _ = try f.addJmp(alloc, bb_slp_body, bb_slp_hdr, &.{ k_n, s0_n, s1_n });

            // Entry into Loop 2 uses `s0` directly (direct external use of SLP header param).
            const has_bytes = try f.appendInst(alloc, bb_fast_entry, .icmp, .i1, .{ .icmp = .{ .cond = .ugt, .a = byte_len, .b = c0 } });
            _ = try f.addBrIf(alloc, bb_fast_entry, has_bytes, bb_fast_hdr, &.{ c0, c0 }, bb_ret, &.{ s0, c0 });

            // Loop 2: bottom-tested fast-arm scanner passing `s0` as an `.invariant` exit arg!
            const i = try f.addBlockParam(alloc, bb_fast_hdr, .i64);
            const acc = try f.addBlockParam(alloc, bb_fast_hdr, .i64);
            const bp = try f.appendInst(alloc, bb_fast_hdr, .ptr_add, .ptr, .{ .bin = .{ .a = byte_base, .b = i } });
            const b = try f.appendInst(alloc, bb_fast_hdr, .load, .i8, .{ .load = .{ .ptr = bp, .off = 0, .flags = ir.MemFlags.fromAlign(1) } });
            const is_ascii = try f.appendInst(alloc, bb_fast_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = b, .b = c128 } });
            _ = try f.addBrIf(alloc, bb_fast_hdr, is_ascii, bb_fast_arm, &.{}, bb_fast_slow, &.{});

            const i_n1 = try f.appendInst(alloc, bb_fast_arm, .add, .i64, .{ .bin = .{ .a = i, .b = c1 } });
            const acc1 = try f.appendInst(alloc, bb_fast_arm, .add, .i64, .{ .bin = .{ .a = acc, .b = c1 } });
            const more1 = try f.appendInst(alloc, bb_fast_arm, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = i_n1, .b = byte_len } });
            _ = try f.addBrIf(alloc, bb_fast_arm, more1, bb_fast_hdr, &.{ i_n1, acc1 }, bb_ret, &.{ s0, acc1 });

            const i_n2 = try f.appendInst(alloc, bb_fast_slow, .add, .i64, .{ .bin = .{ .a = i, .b = c2 } });
            const acc2 = try f.appendInst(alloc, bb_fast_slow, .add, .i64, .{ .bin = .{ .a = acc, .b = c1 } });
            const more2 = try f.appendInst(alloc, bb_fast_slow, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = i_n2, .b = byte_len } });
            _ = try f.addBrIf(alloc, bb_fast_slow, more2, bb_fast_hdr, &.{ i_n2, acc2 }, bb_ret, &.{ s0, acc2 });

            const ret_s0 = try f.addBlockParam(alloc, bb_ret, .i64);
            const ret_acc = try f.addBlockParam(alloc, bb_ret, .i64);
            const total = try f.appendInst(alloc, bb_ret, .add, .i64, .{ .bin = .{ .a = ret_s0, .b = ret_acc } });
            _ = try f.addRet(alloc, bb_ret, &.{total});

            try verify_mod.verify(alloc, &f);
            return f;
        }
    }.build;

    var orig = try buildCombo(gpa);
    defer orig.deinit(gpa);
    var opt = try buildCombo(gpa);
    defer opt.deinit(gpa);

    var cfg = try Cfg.compute(gpa, &opt);
    defer cfg.deinit(gpa);
    const st = try vec_loop.run(gpa, &opt, &cfg, .{
        .vec_bytes = 16,
        .unroll_factor = 4,
        .has_int_minmax = true,
        .has_load_ext = true,
        .has_vselect = true,
    });
    try testing.expectEqual(@as(u32, 1), st.slp_vectorized);
    try testing.expectEqual(@as(u32, 1), st.fast_arms_vectorized);
    try verify_mod.verify(gpa, &opt);

    var mem_buf: [256]u8 = @splat(0);
    const msg = "0123456789abcdef0123456789abcdefX";
    @memcpy(mem_buf[0..msg.len], msg);
    // Store 4 `i64` values `[10, 20, 30, 40]` at offset 128 (`s0 = 10 + 30 = 40`).
    const slp_vals = [_]u64{ 10, 20, 30, 40 };
    for (slp_vals, 0..) |val, idx| {
        std.mem.writeInt(u64, mem_buf[128 + idx * 8 ..][0..8], val, .little);
    }
    const r_orig = evalVecSsa(&orig, &mem_buf, &.{ 0, msg.len, 128, slp_vals.len });
    const r_opt = evalVecSsa(&opt, &mem_buf, &.{ 0, msg.len, 128, slp_vals.len });
    try testing.expectEqual(@as(u64, 40 + msg.len), r_orig);
    try testing.expectEqual(r_orig, r_opt);
}

test "GPU middle-end: LICM must not unswitch gpu_barrier loops; GVN preserves addr_space in bswap-load fold" {
    const gpa = testing.allocator;
    const gpu_t: TargetConfig = .{ .ptr_bits = 64, .endian = .little };

    // Finding 11: Loop with invariant `local_id_x < 32` branch AND `gpu_barrier(.workgroup)`
    // must NOT be unswitched (barrier count must stay 1, no duplicated loop).
    {
        var f = Func.init("no_unswitch_barrier", gpu_t);
        defer f.deinit(gpa);
        const bb_entry = try f.addBlock(gpa);
        const bb_hdr = try f.addBlock(gpa);
        const bb_then = try f.addBlock(gpa);
        const bb_latch = try f.addBlock(gpa);
        const bb_exit = try f.addBlock(gpa);

        const tid = try f.appendInst(gpa, bb_entry, .gpu_builtin, .i32, .{ .gpu_builtin = .local_id_x });
        const c0 = try f.addIconst(gpa, bb_entry, .i32, 0);
        const c1 = try f.addIconst(gpa, bb_entry, .i32, 1);
        const c4 = try f.addIconst(gpa, bb_entry, .i32, 4);
        const c32 = try f.addIconst(gpa, bb_entry, .i32, 32);
        const inv_cond = try f.appendInst(gpa, bb_entry, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = tid, .b = c32 } });
        _ = try f.addJmp(gpa, bb_entry, bb_hdr, &.{c0});

        const i = try f.addBlockParam(gpa, bb_hdr, .i32);
        _ = try f.addBrIf(gpa, bb_hdr, inv_cond, bb_then, &.{}, bb_latch, &.{});
        _ = try f.appendInst(gpa, bb_then, .gpu_barrier, .void, .{ .gpu_barrier = .workgroup });
        _ = try f.addJmp(gpa, bb_then, bb_latch, &.{});
        const next_i = try f.appendInst(gpa, bb_latch, .add, .i32, .{ .bin = .{ .a = i, .b = c1 } });
        const more = try f.appendInst(gpa, bb_latch, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = next_i, .b = c4 } });
        _ = try f.addBrIf(gpa, bb_latch, more, bb_hdr, &.{next_i}, bb_exit, &.{});
        _ = try f.addRet(gpa, bb_exit, &.{});

        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        const st = try licm.run(gpa, &f, &cfg);
        try verify_mod.verify(gpa, &f);
        try testing.expectEqual(@as(u32, 0), st.loops_unswitched);
        var barrier_count: usize = 0;
        for (cfg.rpo) |bb| {
            for (f.blockConst(bb).insts.items) |iid| {
                if (f.instConst(iid).op == .gpu_barrier) barrier_count += 1;
            }
        }
        try testing.expectEqual(@as(usize, 1), barrier_count);
    }

    // Finding 12: `tryFoldBswapLoad` skips `.shared`, skips mixed address spaces, and preserves `.global`.
    const makeBeLoad = struct {
        fn build(alloc: std.mem.Allocator, f0: ir.AddrSpace, f1: ir.AddrSpace) !Func {
            var f = Func.init("bswap_as", gpu_t);
            errdefer f.deinit(alloc);
            const bb = try f.addBlock(alloc);
            const p = try f.addBlockParam(alloc, bb, .ptr);
            const sh8 = try f.addIconst(alloc, bb, .i32, 8);
            const sh16 = try f.addIconst(alloc, bb, .i32, 16);
            const sh24 = try f.addIconst(alloc, bb, .i32, 24);
            var fl0 = MemFlags.fromAlign(1);
            fl0.addr_space = f0;
            var fl1 = MemFlags.fromAlign(1);
            fl1.addr_space = f1;
            const b0 = try f.appendInst(alloc, bb, .load, .i8, .{ .load = .{ .ptr = p, .off = 0, .flags = fl0 } });
            const b1 = try f.appendInst(alloc, bb, .load, .i8, .{ .load = .{ .ptr = p, .off = 1, .flags = fl1 } });
            const b2 = try f.appendInst(alloc, bb, .load, .i8, .{ .load = .{ .ptr = p, .off = 2, .flags = fl1 } });
            const b3 = try f.appendInst(alloc, bb, .load, .i8, .{ .load = .{ .ptr = p, .off = 3, .flags = fl1 } });
            const z0 = try f.appendInst(alloc, bb, .zext, .i32, .{ .un = .{ .a = b0 } });
            const z1 = try f.appendInst(alloc, bb, .zext, .i32, .{ .un = .{ .a = b1 } });
            const z2 = try f.appendInst(alloc, bb, .zext, .i32, .{ .un = .{ .a = b2 } });
            const z3 = try f.appendInst(alloc, bb, .zext, .i32, .{ .un = .{ .a = b3 } });
            const s0 = try f.appendInst(alloc, bb, .shl, .i32, .{ .bin = .{ .a = z0, .b = sh24 } });
            const s1 = try f.appendInst(alloc, bb, .shl, .i32, .{ .bin = .{ .a = z1, .b = sh16 } });
            const s2 = try f.appendInst(alloc, bb, .shl, .i32, .{ .bin = .{ .a = z2, .b = sh8 } });
            const o01 = try f.appendInst(alloc, bb, .bit_or, .i32, .{ .bin = .{ .a = s0, .b = s1 } });
            const o23 = try f.appendInst(alloc, bb, .bit_or, .i32, .{ .bin = .{ .a = s2, .b = z3 } });
            const all = try f.appendInst(alloc, bb, .bit_or, .i32, .{ .bin = .{ .a = o01, .b = o23 } });
            try f.addRetType(alloc, .i32);
            _ = try f.addRet(alloc, bb, &.{all});
            return f;
        }
    }.build;

    for ([_]struct { a: ir.AddrSpace, b: ir.AddrSpace, expect_fold: bool }{
        .{ .a = .shared, .b = .shared, .expect_fold = false },
        .{ .a = .global, .b = .generic, .expect_fold = false },
        .{ .a = .global, .b = .global, .expect_fold = true },
    }) |tc| {
        var f = try makeBeLoad(gpa, tc.a, tc.b);
        defer f.deinit(gpa);
        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        _ = try gvn.run(gpa, &f, &cfg);
        try verify_mod.verify(gpa, &f);

        var folded_as: ?ir.AddrSpace = null;
        for (f.blockConst(ir.BlockId.fromIndex(0)).insts.items) |iid| {
            const inst = f.instConst(iid);
            if (inst.op == .load and inst.ty == .i32) {
                folded_as = inst.data.load.flags.addr_space;
            }
        }
        if (tc.expect_fold) {
            try testing.expectEqual(@as(?ir.AddrSpace, .global), folded_as);
        } else {
            try testing.expectEqual(@as(?ir.AddrSpace, null), folded_as);
        }
    }
}

test "GPU uniformity: 3-point lattice allows uniform/merge/group_uniform and rejects divergent barriers & subgroups" {
    const gpa = testing.allocator;
    const gpu_t: TargetConfig = .{ .ptr_bits = 64, .endian = .little };

    // Lattice join order.
    try testing.expectEqual(gpu_uniformity.Uniformity.grid_uniform, gpu_uniformity.Uniformity.grid_uniform.join(.grid_uniform));
    try testing.expectEqual(gpu_uniformity.Uniformity.group_uniform, gpu_uniformity.Uniformity.grid_uniform.join(.group_uniform));
    try testing.expectEqual(gpu_uniformity.Uniformity.divergent, gpu_uniformity.Uniformity.group_uniform.join(.divergent));

    // 1. Uniform if (push_const > 0) gpu_barrier(.workgroup) -> PASS.
    {
        var f = Func.init("uniform_barrier", gpu_t);
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const bb_then = try f.addBlock(gpa);
        const bb_exit = try f.addBlock(gpa);
        const pc = try f.appendInst(gpa, bb0, .gpu_push_const, .i32, .{ .gpu_push_const = 0 });
        const c0 = try f.addIconst(gpa, bb0, .i32, 0);
        const cond = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .sgt, .a = pc, .b = c0 } });
        _ = try f.addBrIf(gpa, bb0, cond, bb_then, &.{}, bb_exit, &.{});
        _ = try f.appendInst(gpa, bb_then, .gpu_barrier, .void, .{ .gpu_barrier = .workgroup });
        _ = try f.addJmp(gpa, bb_then, bb_exit, &.{});
        _ = try f.addRet(gpa, bb_exit, &.{});
        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        try gpu_uniformity.verify(gpa, &f, &cfg);
    }

    // 2. Group-uniform if (group_id_x == 0) gpu_barrier(.workgroup) -> PASS.
    {
        var f = Func.init("group_uniform_barrier", gpu_t);
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const bb_then = try f.addBlock(gpa);
        const bb_exit = try f.addBlock(gpa);
        const gid = try f.appendInst(gpa, bb0, .gpu_builtin, .i32, .{ .gpu_builtin = .group_id_x });
        const c0 = try f.addIconst(gpa, bb0, .i32, 0);
        const cond = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = gid, .b = c0 } });
        _ = try f.addBrIf(gpa, bb0, cond, bb_then, &.{}, bb_exit, &.{});
        _ = try f.appendInst(gpa, bb_then, .gpu_barrier, .void, .{ .gpu_barrier = .workgroup });
        _ = try f.addJmp(gpa, bb_then, bb_exit, &.{});
        _ = try f.addRet(gpa, bb_exit, &.{});
        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try gpu_uniformity.analyze(gpa, &f, &cfg);
        defer res.deinit(gpa);
        try testing.expectEqual(gpu_uniformity.Uniformity.group_uniform, res.ctrl_uni[bb_then.index()]);
        try res.check(&f, &cfg);
    }

    // 3. Uniform reduction loop with divergent inner if; gpu_barrier at post-dominator merge -> PASS.
    {
        var f = Func.init("uniform_loop_merge_barrier", gpu_t);
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const bb_loop = try f.addBlock(gpa);
        const bb_active = try f.addBlock(gpa);
        const bb_latch = try f.addBlock(gpa);
        const bb_exit = try f.addBlock(gpa);
        const tid = try f.appendInst(gpa, bb0, .gpu_builtin, .i32, .{ .gpu_builtin = .local_id_x });
        const c0 = try f.addIconst(gpa, bb0, .i32, 0);
        const c1 = try f.addIconst(gpa, bb0, .i32, 1);
        const c32 = try f.addIconst(gpa, bb0, .i32, 32);
        _ = try f.addJmp(gpa, bb0, bb_loop, &.{c32});
        const stride = try f.addBlockParam(gpa, bb_loop, .i32);
        const active = try f.appendInst(gpa, bb_loop, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = tid, .b = stride } });
        _ = try f.addBrIf(gpa, bb_loop, active, bb_active, &.{}, bb_latch, &.{});
        _ = try f.addJmp(gpa, bb_active, bb_latch, &.{});
        _ = try f.appendInst(gpa, bb_latch, .gpu_barrier, .void, .{ .gpu_barrier = .workgroup });
        const next_stride = try f.appendInst(gpa, bb_latch, .shr_u, .i32, .{ .bin = .{ .a = stride, .b = c1 } });
        const more = try f.appendInst(gpa, bb_latch, .icmp, .i1, .{ .icmp = .{ .cond = .ugt, .a = next_stride, .b = c0 } });
        _ = try f.addBrIf(gpa, bb_latch, more, bb_loop, &.{next_stride}, bb_exit, &.{});
        _ = try f.addRet(gpa, bb_exit, &.{});
        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try gpu_uniformity.analyze(gpa, &f, &cfg);
        defer res.deinit(gpa);
        try testing.expectEqual(gpu_uniformity.Uniformity.divergent, res.ctrl_uni[bb_active.index()]);
        try testing.expectEqual(gpu_uniformity.Uniformity.grid_uniform, res.ctrl_uni[bb_latch.index()]);
        try res.check(&f, &cfg);
    }

    // 4. Divergent if (local_id_x < 32) { gpu_barrier(.workgroup); } -> DivergentWorkgroupBarrier.
    {
        var f = Func.init("div_wg_barrier", gpu_t);
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const bb_then = try f.addBlock(gpa);
        const bb_exit = try f.addBlock(gpa);
        const tid = try f.appendInst(gpa, bb0, .gpu_builtin, .i32, .{ .gpu_builtin = .local_id_x });
        const c32 = try f.addIconst(gpa, bb0, .i32, 32);
        const cond = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = tid, .b = c32 } });
        _ = try f.addBrIf(gpa, bb0, cond, bb_then, &.{}, bb_exit, &.{});
        _ = try f.appendInst(gpa, bb_then, .gpu_barrier, .void, .{ .gpu_barrier = .workgroup });
        _ = try f.addJmp(gpa, bb_then, bb_exit, &.{});
        _ = try f.addRet(gpa, bb_exit, &.{});
        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        try testing.expectError(error.DivergentWorkgroupBarrier, gpu_uniformity.verify(gpa, &f, &cfg));
    }

    // 5. Divergent if (local_id_x < 32) { _ = gpu_subgroup(.fadd, x); } -> DivergentSubgroupOp.
    {
        var f = Func.init("div_subgroup_op", gpu_t);
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const bb_then = try f.addBlock(gpa);
        const bb_exit = try f.addBlock(gpa);
        const tid = try f.appendInst(gpa, bb0, .gpu_builtin, .i32, .{ .gpu_builtin = .local_id_x });
        const c32 = try f.addIconst(gpa, bb0, .i32, 32);
        const x = try f.addFconst(gpa, bb0, .f32, @as(u32, @bitCast(@as(f32, 1.0))));
        const cond = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = tid, .b = c32 } });
        _ = try f.addBrIf(gpa, bb0, cond, bb_then, &.{}, bb_exit, &.{});
        _ = try f.appendInst(gpa, bb_then, .gpu_subgroup, .f32, .{ .gpu_subgroup = .{ .op = .fadd, .a = x } });
        _ = try f.addJmp(gpa, bb_then, bb_exit, &.{});
        _ = try f.addRet(gpa, bb_exit, &.{});
        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        try testing.expectError(error.DivergentSubgroupOp, gpu_uniformity.verify(gpa, &f, &cfg));
    }

    // 6. Divergent gpu_barrier(.subgroup) -> DivergentSubgroupOp.
    {
        var f = Func.init("div_sg_barrier", gpu_t);
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const bb_then = try f.addBlock(gpa);
        const bb_exit = try f.addBlock(gpa);
        const tid = try f.appendInst(gpa, bb0, .gpu_builtin, .i32, .{ .gpu_builtin = .subgroup_lane_id });
        const c16 = try f.addIconst(gpa, bb0, .i32, 16);
        const cond = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = tid, .b = c16 } });
        _ = try f.addBrIf(gpa, bb0, cond, bb_then, &.{}, bb_exit, &.{});
        _ = try f.appendInst(gpa, bb_then, .gpu_barrier, .void, .{ .gpu_barrier = .subgroup });
        _ = try f.addJmp(gpa, bb_then, bb_exit, &.{});
        _ = try f.addRet(gpa, bb_exit, &.{});
        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        try testing.expectError(error.DivergentSubgroupOp, gpu_uniformity.verify(gpa, &f, &cfg));
    }

    // 7. Divergent-trip-count loop while (i < local_id_x) { gpu_barrier(.workgroup); i += 1; } -> DivergentWorkgroupBarrier.
    {
        var f = Func.init("div_trip_loop_barrier", gpu_t);
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const bb_hdr = try f.addBlock(gpa);
        const bb_body = try f.addBlock(gpa);
        const bb_exit = try f.addBlock(gpa);
        const tid = try f.appendInst(gpa, bb0, .gpu_builtin, .i32, .{ .gpu_builtin = .local_id_x });
        const c0 = try f.addIconst(gpa, bb0, .i32, 0);
        const c1 = try f.addIconst(gpa, bb0, .i32, 1);
        _ = try f.addJmp(gpa, bb0, bb_hdr, &.{c0});
        const i = try f.addBlockParam(gpa, bb_hdr, .i32);
        const cond = try f.appendInst(gpa, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = i, .b = tid } });
        _ = try f.addBrIf(gpa, bb_hdr, cond, bb_body, &.{}, bb_exit, &.{});
        _ = try f.appendInst(gpa, bb_body, .gpu_barrier, .void, .{ .gpu_barrier = .workgroup });
        const next_i = try f.appendInst(gpa, bb_body, .add, .i32, .{ .bin = .{ .a = i, .b = c1 } });
        _ = try f.addJmp(gpa, bb_body, bb_hdr, &.{next_i});
        _ = try f.addRet(gpa, bb_exit, &.{});
        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        try testing.expectError(error.DivergentWorkgroupBarrier, gpu_uniformity.verify(gpa, &f, &cfg));
    }

    // 8. Value derived from divergent if via merge block_param used to guard a second if with gpu_barrier -> DivergentWorkgroupBarrier.
    {
        var f = Func.init("div_phi_barrier", gpu_t);
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const bb_then = try f.addBlock(gpa);
        const bb_else = try f.addBlock(gpa);
        const bb_merge = try f.addBlock(gpa);
        const bb_bar = try f.addBlock(gpa);
        const bb_exit = try f.addBlock(gpa);
        const tid = try f.appendInst(gpa, bb0, .gpu_builtin, .i32, .{ .gpu_builtin = .local_id_x });
        const c0 = try f.addIconst(gpa, bb0, .i32, 0);
        const c1 = try f.addIconst(gpa, bb0, .i32, 1);
        const c32 = try f.addIconst(gpa, bb0, .i32, 32);
        const cond1 = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = tid, .b = c32 } });
        _ = try f.addBrIf(gpa, bb0, cond1, bb_then, &.{}, bb_else, &.{});
        _ = try f.addJmp(gpa, bb_then, bb_merge, &.{c1});
        _ = try f.addJmp(gpa, bb_else, bb_merge, &.{c0});
        const flag = try f.addBlockParam(gpa, bb_merge, .i32);
        const cond2 = try f.appendInst(gpa, bb_merge, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = flag, .b = c0 } });
        _ = try f.addBrIf(gpa, bb_merge, cond2, bb_bar, &.{}, bb_exit, &.{});
        _ = try f.appendInst(gpa, bb_bar, .gpu_barrier, .void, .{ .gpu_barrier = .workgroup });
        _ = try f.addJmp(gpa, bb_bar, bb_exit, &.{});
        _ = try f.addRet(gpa, bb_exit, &.{});
        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        try testing.expectError(error.DivergentWorkgroupBarrier, gpu_uniformity.verify(gpa, &f, &cfg));
    }

    // 9. Divergent early return before gpu_barrier(.workgroup) -> DivergentWorkgroupBarrier.
    {
        var f = Func.init("div_early_ret_barrier", gpu_t);
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const bb_ret = try f.addBlock(gpa);
        const bb_cont = try f.addBlock(gpa);
        const tid = try f.appendInst(gpa, bb0, .gpu_builtin, .i32, .{ .gpu_builtin = .local_id_x });
        const c32 = try f.addIconst(gpa, bb0, .i32, 32);
        const cond = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = tid, .b = c32 } });
        _ = try f.addBrIf(gpa, bb0, cond, bb_ret, &.{}, bb_cont, &.{});
        _ = try f.addRet(gpa, bb_ret, &.{});
        _ = try f.appendInst(gpa, bb_cont, .gpu_barrier, .void, .{ .gpu_barrier = .workgroup });
        _ = try f.addRet(gpa, bb_cont, &.{});
        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        try testing.expectError(error.DivergentWorkgroupBarrier, gpu_uniformity.verify(gpa, &f, &cfg));
    }

    // 10. Divergent branch nested with a uniform loop containing a barrier -> DivergentWorkgroupBarrier.
    {
        var f = Func.init("div_if_uniform_loop_barrier", gpu_t);
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const bb_hdr = try f.addBlock(gpa);
        const bb_body = try f.addBlock(gpa);
        const bb_exit = try f.addBlock(gpa);
        const tid = try f.appendInst(gpa, bb0, .gpu_builtin, .i32, .{ .gpu_builtin = .local_id_x });
        const c0 = try f.addIconst(gpa, bb0, .i32, 0);
        const c1 = try f.addIconst(gpa, bb0, .i32, 1);
        const c4 = try f.addIconst(gpa, bb0, .i32, 4);
        const c32 = try f.addIconst(gpa, bb0, .i32, 32);
        const div_cond = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = tid, .b = c32 } });
        _ = try f.addBrIf(gpa, bb0, div_cond, bb_hdr, &.{c0}, bb_exit, &.{});
        const i = try f.addBlockParam(gpa, bb_hdr, .i32);
        const uni_cond = try f.appendInst(gpa, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = i, .b = c4 } });
        _ = try f.addBrIf(gpa, bb_hdr, uni_cond, bb_body, &.{}, bb_exit, &.{});
        _ = try f.appendInst(gpa, bb_body, .gpu_barrier, .void, .{ .gpu_barrier = .workgroup });
        const next_i = try f.appendInst(gpa, bb_body, .add, .i32, .{ .bin = .{ .a = i, .b = c1 } });
        _ = try f.addJmp(gpa, bb_body, bb_hdr, &.{next_i});
        _ = try f.addRet(gpa, bb_exit, &.{});
        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        try testing.expectError(error.DivergentWorkgroupBarrier, gpu_uniformity.verify(gpa, &f, &cfg));
    }

    // 11. Global load value makes branch divergent -> DivergentWorkgroupBarrier.
    {
        var f = Func.init("load_div_barrier", gpu_t);
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const bb_then = try f.addBlock(gpa);
        const bb_exit = try f.addBlock(gpa);
        const p = try f.appendInst(gpa, bb0, .gpu_push_const, .ptr, .{ .gpu_push_const = 0 });
        var flags = MemFlags.fromAlign(4);
        flags.addr_space = .global;
        const v = try f.appendInst(gpa, bb0, .load, .i32, .{ .load = .{ .ptr = p, .off = 0, .flags = flags } });
        const c0 = try f.addIconst(gpa, bb0, .i32, 0);
        const cond = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = v, .b = c0 } });
        _ = try f.addBrIf(gpa, bb0, cond, bb_then, &.{}, bb_exit, &.{});
        _ = try f.appendInst(gpa, bb_then, .gpu_barrier, .void, .{ .gpu_barrier = .workgroup });
        _ = try f.addJmp(gpa, bb_then, bb_exit, &.{});
        _ = try f.addRet(gpa, bb_exit, &.{});
        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        try testing.expectError(error.DivergentWorkgroupBarrier, gpu_uniformity.verify(gpa, &f, &cfg));
    }

    // Round 1 finding #1a: divergent branch where one arm loops forever and the other hits barrier -> DivergentWorkgroupBarrier.
    {
        var f = Func.init("div_inf_loop_arm", gpu_t);
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const bb_inf = try f.addBlock(gpa);
        const bb_b = try f.addBlock(gpa);
        const tid = try f.appendInst(gpa, bb0, .gpu_builtin, .i32, .{ .gpu_builtin = .local_id_x });
        const c32 = try f.addIconst(gpa, bb0, .i32, 32);
        const cond = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = tid, .b = c32 } });
        _ = try f.addBrIf(gpa, bb0, cond, bb_inf, &.{}, bb_b, &.{});
        _ = try f.addJmp(gpa, bb_inf, bb_inf, &.{});
        _ = try f.appendInst(gpa, bb_b, .gpu_barrier, .void, .{ .gpu_barrier = .workgroup });
        _ = try f.addRet(gpa, bb_b, &.{});
        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        try testing.expectError(error.DivergentWorkgroupBarrier, gpu_uniformity.verify(gpa, &f, &cfg));
    }

    // Round 1 finding #1b: nested infinite loop inside divergent branch arm -> merge barrier rejected.
    {
        var f = Func.init("div_nested_inf_loop_arm", gpu_t);
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const bb_a = try f.addBlock(gpa);
        const bb_b = try f.addBlock(gpa);
        const bb_inf = try f.addBlock(gpa);
        const bb_merge = try f.addBlock(gpa);
        const tid = try f.appendInst(gpa, bb0, .gpu_builtin, .i32, .{ .gpu_builtin = .local_id_x });
        const pc = try f.appendInst(gpa, bb0, .gpu_push_const, .i32, .{ .gpu_push_const = 0 });
        const c0 = try f.addIconst(gpa, bb0, .i32, 0);
        const c32 = try f.addIconst(gpa, bb0, .i32, 32);
        const dcond = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = tid, .b = c32 } });
        const ucond = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = pc, .b = c0 } });
        _ = try f.addBrIf(gpa, bb0, dcond, bb_a, &.{}, bb_b, &.{});
        _ = try f.addBrIf(gpa, bb_a, ucond, bb_inf, &.{}, bb_merge, &.{});
        _ = try f.addJmp(gpa, bb_b, bb_merge, &.{});
        _ = try f.addJmp(gpa, bb_inf, bb_inf, &.{});
        _ = try f.appendInst(gpa, bb_merge, .gpu_barrier, .void, .{ .gpu_barrier = .workgroup });
        _ = try f.addRet(gpa, bb_merge, &.{});
        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        try testing.expectError(error.DivergentWorkgroupBarrier, gpu_uniformity.verify(gpa, &f, &cfg));
    }

    // Round 1 finding #2: br_if with then_bb == else_bb and differing block-param args taints the phi.
    {
        var f = Func.init("div_same_tgt_diff_phi", gpu_t);
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const bb_merge = try f.addBlock(gpa);
        const bb_bar = try f.addBlock(gpa);
        const bb_exit = try f.addBlock(gpa);
        const tid = try f.appendInst(gpa, bb0, .gpu_builtin, .i32, .{ .gpu_builtin = .local_id_x });
        const c0 = try f.addIconst(gpa, bb0, .i32, 0);
        const c1 = try f.addIconst(gpa, bb0, .i32, 1);
        const c32 = try f.addIconst(gpa, bb0, .i32, 32);
        const dcond = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = tid, .b = c32 } });
        _ = try f.addBrIf(gpa, bb0, dcond, bb_merge, &.{c1}, bb_merge, &.{c0});
        const flag = try f.addBlockParam(gpa, bb_merge, .i32);
        const cond2 = try f.appendInst(gpa, bb_merge, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = flag, .b = c0 } });
        _ = try f.addBrIf(gpa, bb_merge, cond2, bb_bar, &.{}, bb_exit, &.{});
        _ = try f.appendInst(gpa, bb_bar, .gpu_barrier, .void, .{ .gpu_barrier = .workgroup });
        _ = try f.addJmp(gpa, bb_bar, bb_exit, &.{});
        _ = try f.addRet(gpa, bb_exit, &.{});
        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        try testing.expectError(error.DivergentWorkgroupBarrier, gpu_uniformity.verify(gpa, &f, &cfg));
    }

    // Round 1 finding #3: gpu_subgroup result is divergent on the 3-point lattice even with a uniform operand.
    {
        var f = Func.init("sg_result_div_barrier", gpu_t);
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const bb_bar = try f.addBlock(gpa);
        const bb_exit = try f.addBlock(gpa);
        const one = try f.addFconst(gpa, bb0, .f32, @as(u32, @bitCast(@as(f32, 1.0))));
        const c64 = try f.addFconst(gpa, bb0, .f32, @as(u32, @bitCast(@as(f32, 64.0))));
        const s = try f.appendInst(gpa, bb0, .gpu_subgroup, .f32, .{ .gpu_subgroup = .{ .op = .fadd, .a = one } });
        const cond = try f.appendInst(gpa, bb0, .fcmp, .i1, .{ .fcmp = .{ .cond = .oeq, .a = s, .b = c64 } });
        _ = try f.addBrIf(gpa, bb0, cond, bb_bar, &.{}, bb_exit, &.{});
        _ = try f.appendInst(gpa, bb_bar, .gpu_barrier, .void, .{ .gpu_barrier = .workgroup });
        _ = try f.addJmp(gpa, bb_bar, bb_exit, &.{});
        _ = try f.addRet(gpa, bb_exit, &.{});
        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        try testing.expectError(error.DivergentWorkgroupBarrier, gpu_uniformity.verify(gpa, &f, &cfg));
    }

    // 15. 4-point lattice: branching on gpu_subgroup result (reconverged from divergent input)
    // is subgroup_uniform — allows nested gpu_subgroup & gpu_barrier(.subgroup), still rejects workgroup barrier.
    {
        var f = Func.init("sg_uniform_allows_sg_op", gpu_t);
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const bb_trap = try f.addBlock(gpa);
        const bb_cont = try f.addBlock(gpa);
        const tid = try f.appendInst(gpa, bb0, .gpu_builtin, .i32, .{ .gpu_builtin = .local_id_x });
        const tid_f = try f.appendInst(gpa, bb0, .int_to_float_u, .f32, .{ .un = .{ .a = tid } });
        const zero_f = try f.addFconst(gpa, bb0, .f32, 0);
        const sg_max = try f.appendInst(gpa, bb0, .gpu_subgroup, .f32, .{ .gpu_subgroup = .{ .op = .fmax, .a = tid_f } });
        const ok = try f.appendInst(gpa, bb0, .fcmp, .i1, .{ .fcmp = .{ .cond = .oge, .a = sg_max, .b = zero_f } });
        _ = try f.addBrIf(gpa, bb0, ok, bb_cont, &.{}, bb_trap, &.{});
        _ = try f.appendInst(gpa, bb_trap, .trap, .void, .{ .none = {} });
        _ = try f.appendInst(gpa, bb_cont, .gpu_barrier, .void, .{ .gpu_barrier = .subgroup });
        _ = try f.appendInst(gpa, bb_cont, .gpu_subgroup, .f32, .{ .gpu_subgroup = .{ .op = .fadd, .a = tid_f } });
        _ = try f.addRet(gpa, bb_cont, &.{});
        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try gpu_uniformity.analyze(gpa, &f, &cfg);
        defer res.deinit(gpa);
        try testing.expectEqual(gpu_uniformity.Uniformity.subgroup_uniform, res.val_uni[sg_max.index()]);
        try testing.expectEqual(gpu_uniformity.Uniformity.subgroup_uniform, res.ctrl_uni[bb_cont.index()]);
        try res.check(&f, &cfg);
    }

    // 16. Branching on subgroup_id allows gpu_subgroup but rejects gpu_barrier(.workgroup).
    {
        var f = Func.init("sg_id_rejects_wg_barrier", gpu_t);
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const bb_then = try f.addBlock(gpa);
        const bb_exit = try f.addBlock(gpa);
        const sg_id = try f.appendInst(gpa, bb0, .gpu_builtin, .i32, .{ .gpu_builtin = .subgroup_id });
        const z = try f.addIconst(gpa, bb0, .i32, 0);
        const cond = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = sg_id, .b = z } });
        _ = try f.addBrIf(gpa, bb0, cond, bb_then, &.{}, bb_exit, &.{});
        _ = try f.appendInst(gpa, bb_then, .gpu_barrier, .void, .{ .gpu_barrier = .workgroup });
        _ = try f.addJmp(gpa, bb_then, bb_exit, &.{});
        _ = try f.addRet(gpa, bb_exit, &.{});
        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        try testing.expectError(error.DivergentWorkgroupBarrier, gpu_uniformity.verify(gpa, &f, &cfg));
    }

    // 17. Reverse-RPO cyclic phi chain escalating across all 3 lattice transitions
    // (grid_uniform -> group_uniform -> subgroup_uniform -> divergent) converges cleanly.
    {
        var f = Func.init("reverse_rpo_4pt_phi_chain", gpu_t);
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const bb_hdr = try f.addBlock(gpa);
        const bb_b1 = try f.addBlock(gpa);
        const bb_b2 = try f.addBlock(gpa);
        const bb_b3 = try f.addBlock(gpa);
        const bb_exit = try f.addBlock(gpa);

        const c0 = try f.addIconst(gpa, bb0, .i32, 0);
        const c1 = try f.addIconst(gpa, bb0, .i32, 1);
        const c4 = try f.addIconst(gpa, bb0, .i32, 4);
        const g_id = try f.appendInst(gpa, bb0, .gpu_builtin, .i32, .{ .gpu_builtin = .group_id_x });
        const sg_id = try f.appendInst(gpa, bb0, .gpu_builtin, .i32, .{ .gpu_builtin = .subgroup_id });
        const tid = try f.appendInst(gpa, bb0, .gpu_builtin, .i32, .{ .gpu_builtin = .local_id_x });
        _ = try f.addJmp(gpa, bb0, bb_hdr, &.{ c0, c0, c0, c0 });

        // Each backedge shifts values right-to-left so each phi escalates step-by-step across RPO iterations:
        // p0: grid_uniform -> group_uniform -> subgroup_uniform -> divergent.
        const p_i = try f.addBlockParam(gpa, bb_hdr, .i32);
        const p0 = try f.addBlockParam(gpa, bb_hdr, .i32);
        const p1 = try f.addBlockParam(gpa, bb_hdr, .i32);
        const p2 = try f.addBlockParam(gpa, bb_hdr, .i32);
        const keep = try f.appendInst(gpa, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = p_i, .b = c4 } });
        _ = try f.addBrIf(gpa, bb_hdr, keep, bb_b1, &.{}, bb_exit, &.{});

        const next_i = try f.appendInst(gpa, bb_b1, .add, .i32, .{ .bin = .{ .a = p_i, .b = c1 } });
        const step0 = try f.appendInst(gpa, bb_b1, .add, .i32, .{ .bin = .{ .a = p0, .b = g_id } });
        const c_b1 = try f.appendInst(gpa, bb_b1, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = p_i, .b = c0 } });
        _ = try f.addBrIf(gpa, bb_b1, c_b1, bb_hdr, &.{ next_i, step0, p1, p2 }, bb_b2, &.{});

        const step1 = try f.appendInst(gpa, bb_b2, .add, .i32, .{ .bin = .{ .a = p1, .b = sg_id } });
        const c_b2 = try f.appendInst(gpa, bb_b2, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = p_i, .b = c1 } });
        _ = try f.addBrIf(gpa, bb_b2, c_b2, bb_hdr, &.{ next_i, step1, step1, p2 }, bb_b3, &.{});

        const step2 = try f.appendInst(gpa, bb_b3, .add, .i32, .{ .bin = .{ .a = p2, .b = tid } });
        _ = try f.addJmp(gpa, bb_b3, bb_hdr, &.{ next_i, p1, step2, step2 });

        _ = try f.addRet(gpa, bb_exit, &.{});
        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var res = try gpu_uniformity.analyze(gpa, &f, &cfg);
        defer res.deinit(gpa);
        try testing.expectEqual(gpu_uniformity.Uniformity.divergent, res.val_uni[p0.index()]);
        try testing.expectEqual(gpu_uniformity.Uniformity.divergent, res.val_uni[p1.index()]);
        try testing.expectEqual(gpu_uniformity.Uniformity.divergent, res.val_uni[p2.index()]);
    }
}

test "gpu_cfg_norm: FailingAllocator OOM sweep on multi-exit loop + br_table shared loop exit rejection" {
    const gpa = testing.allocator;
    const gpu_t: TargetConfig = .{ .ptr_bits = 64, .endian = .little };

    // 1. OOM sweep over `gpu_cfg_norm.normalize` on a multi-exit loop with params & escaped SSA value:
    // every failing allocation index must return `error.OutOfMemory` cleanly with zero panics and zero leaks.
    {
        var f = Func.init("oom_multi_exit", gpu_t);
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const bb_hdr = try f.addBlock(gpa);
        const bb_body = try f.addBlock(gpa);
        const bb_ea = try f.addBlock(gpa);
        const bb_eb = try f.addBlock(gpa);
        const bb_done = try f.addBlock(gpa);

        const tid = try f.appendInst(gpa, bb0, .gpu_builtin, .i32, .{ .gpu_builtin = .local_id_x });
        const c0 = try f.addIconst(gpa, bb0, .i32, 0);
        const c1 = try f.addIconst(gpa, bb0, .i32, 1);
        const c4 = try f.addIconst(gpa, bb0, .i32, 4);
        _ = try f.addJmp(gpa, bb0, bb_hdr, &.{c0});

        const p_i = try f.addBlockParam(gpa, bb_hdr, .i32);
        const keep = try f.appendInst(gpa, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = p_i, .b = c4 } });
        _ = try f.addBrIf(gpa, bb_hdr, keep, bb_body, &.{}, bb_ea, &.{p_i});

        const esc = try f.appendInst(gpa, bb_body, .add, .i32, .{ .bin = .{ .a = tid, .b = p_i } });
        const brk = try f.appendInst(gpa, bb_body, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = tid, .b = p_i } });
        const next_i = try f.appendInst(gpa, bb_body, .add, .i32, .{ .bin = .{ .a = p_i, .b = c1 } });
        _ = try f.addBrIf(gpa, bb_body, brk, bb_eb, &.{next_i}, bb_hdr, &.{next_i});

        const pa = try f.addBlockParam(gpa, bb_ea, .i32);
        _ = try f.addJmp(gpa, bb_ea, bb_done, &.{pa});

        const pb = try f.addBlockParam(gpa, bb_eb, .i32);
        const sum = try f.appendInst(gpa, bb_eb, .add, .i32, .{ .bin = .{ .a = pb, .b = esc } });
        _ = try f.addJmp(gpa, bb_eb, bb_done, &.{sum});

        _ = try f.addBlockParam(gpa, bb_done, .i32);
        _ = try f.addRet(gpa, bb_done, &.{});
        try verify_mod.verify(gpa, &f);

        var fail_idx: usize = 0;
        while (fail_idx < 512) : (fail_idx += 1) {
            var fa = testing.FailingAllocator.init(gpa, .{ .fail_index = fail_idx });
            if (gpu_cfg_norm.normalize(fa.allocator(), &f, .{})) |norm_val| {
                var n = norm_val;
                defer n.deinit(fa.allocator());
                try verify_mod.verify(gpa, n.activeFunc(&f));
                break;
            } else |err| {
                try testing.expectEqual(error.OutOfMemory, err);
            }
        }
        try testing.expect(fail_idx > 0 and fail_idx < 512);
    }

    // 2. Single-exit loop whose latch exits via `.br_table` into a merge block shared with
    // an external predecessor must return `error.Unsupported` cleanly (never silently miss rewriting).
    {
        var f = Func.init("shared_loop_exit_br_table", gpu_t);
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const bb_hdr = try f.addBlock(gpa);
        const bb_merge = try f.addBlock(gpa);

        const tid = try f.appendInst(gpa, bb0, .gpu_builtin, .i32, .{ .gpu_builtin = .local_id_x });
        const c0 = try f.addIconst(gpa, bb0, .i32, 0);
        const c1 = try f.addIconst(gpa, bb0, .i32, 1);
        const enter = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = tid, .b = c0 } });
        _ = try f.addBrIf(gpa, bb0, enter, bb_hdr, &.{c0}, bb_merge, &.{});

        const p_i = try f.addBlockParam(gpa, bb_hdr, .i32);
        const next_i = try f.appendInst(gpa, bb_hdr, .add, .i32, .{ .bin = .{ .a = p_i, .b = c1 } });
        const cases = [_]Func.SwitchCaseInput{
            .{ .lo = 0, .hi = 0, .target = bb_hdr, .args = &.{next_i} },
            .{ .lo = 1, .hi = 1, .target = bb_merge, .args = &.{} },
        };
        _ = try f.addBrTable(gpa, bb_hdr, p_i, bb_merge, &.{}, &cases);

        _ = try f.addRet(gpa, bb_merge, &.{});
        try verify_mod.verify(gpa, &f);

        try testing.expectError(error.Unsupported, gpu_cfg_norm.normalize(gpa, &f, .{}));
    }
}

test "AArch64 Phase 1: x8 indirect sret entry/call and x0:x1 double_integer return" {
    const gpa = testing.allocator;

    // 1. Function with `a64_sret = true`: entry param 0 is fixed to `x8`, param 1 starts at `x0`
    // (NOT `x1`), and `x8` survives across an inner call without ever touching `x18`.
    {
        var f = Func.init("a64_sret_entry", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        f.a64_sret = true;
        const bb0 = try f.addBlock(gpa);
        const sret_p = try f.addBlockParam(gpa, bb0, .ptr);
        const arg0 = try f.addBlockParam(gpa, bb0, .i64);
        const inner = try f.addCall(gpa, bb0, .i64, .nav, 77, 0, &.{arg0});
        _ = try f.appendInst(gpa, bb0, .store, .void, .{
            .store = .{ .ptr = sret_p, .val = inner, .off = 0, .flags = ir.MemFlags.fromAlign(8) },
        });
        _ = try f.addRet(gpa, bb0, &.{});

        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);

        var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);

        // Verify `entry_args` maps param 0 -> x8 and param 1 -> x0.
        const entry_blk = &isel_res.vfunc.blocks.items[0];
        const entry_inst = isel_res.vfunc.insts.items[entry_blk.insts.items[0].index()];
        try testing.expectEqual(@backingInt(a64_isel.A64Op.entry_args), entry_inst.arch_op);
        const ops = isel_res.vfunc.operands.items[entry_inst.operands.start .. entry_inst.operands.start + entry_inst.operands.len];
        try testing.expectEqual(@as(usize, 2), ops.len);
        try testing.expectEqual(a64_target.gp.x8, ops[0].constraint.fixed);
        try testing.expectEqual(a64_target.gp.x0, ops[1].constraint.fixed);

        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
        // `sret_p` must be saved in a callee-saved GP reg (or spilled) across the call, never in x18.
        try testing.expect(alloc.used_callee_saved_gp != 0);
        try testing.expectEqual(@as(u64, 0), alloc.used_callee_saved_gp & a64_target.gp.x18.mask());
    }

    // 2. Outgoing `call` with `is_a64_sret = true`: arg 0 (`sret_slot_ptr`) is fixed to `x8`
    // and arg 1 starts at `x0` (NOT `x1`).
    {
        var f = Func.init("a64_sret_call", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const slot = try f.addSlot(gpa, .{ .size = 32, .alignment = 8 });
        const arg0 = try f.addBlockParam(gpa, bb0, .i64);
        const sret_slot_ptr = try f.appendInst(gpa, bb0, .stack_addr, .ptr, .{ .slot_off = .{ .slot = slot, .off = 0 } });
        const cid = try f.addCall(gpa, bb0, .void, .nav, 88, 0, &.{ sret_slot_ptr, arg0 });
        f.instPtr(cid).data.call.is_a64_sret = true;
        _ = try f.addRet(gpa, bb0, &.{});

        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);

        var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);

        var found_call = false;
        for (isel_res.vfunc.insts.items) |vi| {
            if (vi.arch_op == @backingInt(a64_isel.A64Op.call_direct)) {
                found_call = true;
                const ops = isel_res.vfunc.operands.items[vi.operands.start .. vi.operands.start + vi.operands.len];
                try testing.expectEqual(@as(usize, 2), ops.len);
                try testing.expectEqual(a64_target.gp.x8, ops[0].constraint.fixed);
                try testing.expectEqual(a64_target.gp.x0, ops[1].constraint.fixed);
            }
        }
        try testing.expect(found_call);
    }

    // 3. `call` + `call_ret2` returning `double_integer` / `gp_pair` in `x0:x1`, returned in `x0:x1`.
    {
        var f = Func.init("a64_pair_ret", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const a = try f.addBlockParam(gpa, bb0, .i64);
        const b = try f.addBlockParam(gpa, bb0, .i64);
        const lo = try f.addCall(gpa, bb0, .i64, .nav, 99, 0, &.{ a, b });
        const hi = try f.appendInst(gpa, bb0, .call_ret2, .i64, .{ .un = .{ .a = lo } });
        _ = try f.addRet(gpa, bb0, &.{ lo, hi });

        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);

        var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        var found_pair_call = false;
        for (isel_res.vfunc.insts.items) |vi| {
            if (vi.arch_op == @backingInt(a64_isel.A64Op.call_direct)) {
                found_pair_call = true;
                const ops = isel_res.vfunc.operands.items[vi.operands.start .. vi.operands.start + vi.operands.len];
                try testing.expectEqual(@as(usize, 4), ops.len);
                try testing.expectEqual(a64_target.gp.x0, ops[0].constraint.fixed);
                try testing.expectEqual(a64_target.gp.x1, ops[1].constraint.fixed);
                try testing.expectEqual(mach.OperandKind.def, ops[2].kind);
                try testing.expectEqual(a64_target.gp.x0, ops[2].constraint.fixed);
                try testing.expectEqual(mach.OperandKind.def, ops[3].kind);
                try testing.expectEqual(a64_target.gp.x1, ops[3].constraint.fixed);
            }
        }
        try testing.expect(found_pair_call);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
    }

    // 4. Indirect call with `is_a64_sret = true`: `callee` is unconstrained (does not overlap
    //    `x8` or `x0` after regalloc), `sret_slot_ptr` is fixed to `x8`, `arg0` is fixed to `x0`.
    {
        var f = Func.init("a64_sret_call_indirect", .{ .ptr_bits = 64, .endian = .little });
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const slot = try f.addSlot(gpa, .{ .size = 32, .alignment = 8 });
        const callee = try f.addBlockParam(gpa, bb0, .ptr);
        const arg0 = try f.addBlockParam(gpa, bb0, .i64);
        const sret_slot_ptr = try f.appendInst(gpa, bb0, .stack_addr, .ptr, .{ .slot_off = .{ .slot = slot, .off = 0 } });
        const args = try f.addInstList(gpa, &.{ callee, sret_slot_ptr, arg0 });
        const cid = try f.appendInst(gpa, bb0, .call_indirect, .void, .{
            .call = .{ .sym_kind = .nav, .sym_id = 0, .args = args, .cc = 0, .is_a64_sret = true },
        });
        _ = cid;
        _ = try f.addRet(gpa, bb0, &.{});

        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);

        var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);

        var found_indirect = false;
        for (isel_res.vfunc.insts.items) |vi| {
            if (vi.arch_op == @backingInt(a64_isel.A64Op.call_indirect)) {
                found_indirect = true;
                const ops = isel_res.vfunc.operands.items[vi.operands.start .. vi.operands.start + vi.operands.len];
                const pregs = alloc.operand_regs[vi.operands.start .. vi.operands.start + vi.operands.len];
                try testing.expectEqual(@as(usize, 3), ops.len);
                try testing.expectEqual(a64_target.gp.x8, ops[1].constraint.fixed);
                try testing.expectEqual(a64_target.gp.x0, ops[2].constraint.fixed);
                try testing.expect(pregs[0] != a64_target.gp.x8);
                try testing.expect(pregs[0] != a64_target.gp.x0);
                try testing.expect(pregs[0] != a64_target.gp.x18);
            }
        }
        try testing.expect(found_indirect);
    }

    // 5. `func_cache` key divergence for `a64_sret`, `.call` `is_a64_sret`, and `.call_indirect` `is_a64_sret`.
    {
        const cfg_base = defaultTestCacheConfig();

        // 5a. `func.a64_sret`
        var f_entry = Func.init("a64_cache_entry", .{ .ptr_bits = 64, .endian = .little });
        defer f_entry.deinit(gpa);
        const ebb = try f_entry.addBlock(gpa);
        _ = try f_entry.addBlockParam(gpa, ebb, .ptr);
        _ = try f_entry.addRet(gpa, ebb, &.{});
        var k_e0 = try func_cache.computeKey(gpa, &f_entry, cfg_base);
        defer k_e0.deinit(gpa);
        f_entry.a64_sret = true;
        var k_e1 = try func_cache.computeKey(gpa, &f_entry, cfg_base);
        defer k_e1.deinit(gpa);
        try testing.expect(!std.mem.eql(u8, &k_e0.digest, &k_e1.digest));

        // 5b. `.call` `is_a64_sret`
        var f_call = Func.init("a64_cache_call", .{ .ptr_bits = 64, .endian = .little });
        defer f_call.deinit(gpa);
        const cbb = try f_call.addBlock(gpa);
        const cp = try f_call.addBlockParam(gpa, cbb, .ptr);
        const cid = try f_call.addCall(gpa, cbb, .void, .nav, 42, 0, &.{cp});
        _ = try f_call.addRet(gpa, cbb, &.{});
        var k_c0 = try func_cache.computeKey(gpa, &f_call, cfg_base);
        defer k_c0.deinit(gpa);
        f_call.instPtr(cid).data.call.is_a64_sret = true;
        var k_c1 = try func_cache.computeKey(gpa, &f_call, cfg_base);
        defer k_c1.deinit(gpa);
        try testing.expect(!std.mem.eql(u8, &k_c0.digest, &k_c1.digest));

        // 5c. `.call_indirect` `is_a64_sret`
        var f_ind = Func.init("a64_cache_call_ind", .{ .ptr_bits = 64, .endian = .little });
        defer f_ind.deinit(gpa);
        const ibb = try f_ind.addBlock(gpa);
        const ic = try f_ind.addBlockParam(gpa, ibb, .ptr);
        const ip = try f_ind.addBlockParam(gpa, ibb, .ptr);
        const iargs = try f_ind.addInstList(gpa, &.{ ic, ip });
        const icid = try f_ind.appendInst(gpa, ibb, .call_indirect, .void, .{
            .call = .{ .sym_kind = .nav, .sym_id = 0, .args = iargs, .cc = 0 },
        });
        _ = try f_ind.addRet(gpa, ibb, &.{});
        var k_i0 = try func_cache.computeKey(gpa, &f_ind, cfg_base);
        defer k_i0.deinit(gpa);
        f_ind.instPtr(icid).data.call.is_a64_sret = true;
        var k_i1 = try func_cache.computeKey(gpa, &f_ind, cfg_base);
        defer k_i1.deinit(gpa);
        try testing.expect(!std.mem.eql(u8, &k_i0.digest, &k_i1.digest));
    }
}

test "AArch64 Phase 2: HFA merge/classification parity with Select.zig" {
    const foldFields = struct {
        fn run(fields: []const ?a64_target.HfaBase) ?a64_target.HfaBase {
            var common: ?a64_target.HfaBase = null;
            for (fields) |fdt| {
                if (!a64_target.mergeHfaField(&common, fdt)) return null;
            }
            return common;
        }
    }.run;

    // Non-HFA mixed-float structs where the float comes first: e.g. `Frexp(f64)` / `Frexp(f32)`.
    try testing.expectEqual(@as(?a64_target.HfaBase, null), foldFields(&.{ .double, null }));
    try testing.expect(!a64_target.isHfaFromBase(16, foldFields(&.{ .double, null })));
    try testing.expectEqual(@as(?a64_target.HfaBase, null), foldFields(&.{ .single, null }));
    try testing.expect(!a64_target.isHfaFromBase(8, foldFields(&.{ .single, null })));

    // Leading non-float before float: matches `Select.zig:12413-12424` verbatim so ZestSSA
    // defers `{ i32, f64 }` / `{ i32, f32 }` to `Select.zig` instead of disagreeing on regs.
    try testing.expectEqual(@as(?a64_target.HfaBase, .double), foldFields(&.{ null, .double }));
    try testing.expect(a64_target.isHfaFromBase(16, foldFields(&.{ null, .double })));
    try testing.expectEqual(@as(?a64_target.HfaBase, .single), foldFields(&.{ null, .single }));
    try testing.expect(a64_target.isHfaFromBase(8, foldFields(&.{ null, .single })));

    // Leading non-float followed by mismatched floats still yields non-HFA.
    try testing.expectEqual(@as(?a64_target.HfaBase, null), foldFields(&.{ null, .single, .double }));
    try testing.expect(!a64_target.isHfaFromBase(16, foldFields(&.{ null, .single, .double })));

    // True HFAs (<= 4 elements, <= 64 bytes) vs >4 elements.
    try testing.expectEqual(@as(?a64_target.HfaBase, .single), foldFields(&.{ .single, .single }));
    try testing.expect(a64_target.isHfaFromBase(8, foldFields(&.{ .single, .single })));
    try testing.expect(a64_target.isHfaFromBase(16, foldFields(&.{ .single, .single, .single, .single })));
    try testing.expect(!a64_target.isHfaFromBase(20, foldFields(&.{ .single, .single, .single, .single, .single })));
    try testing.expect(a64_target.isHfaFromBase(64, .vector128));
    try testing.expect(!a64_target.isHfaFromBase(80, .vector128));

    // All-zero-bit / zero-size / non-multiple-size edge cases.
    try testing.expectEqual(@as(?a64_target.HfaBase, null), foldFields(&.{}));
    try testing.expect(!a64_target.isHfaFromBase(0, .single));
    try testing.expect(!a64_target.isHfaFromBase(0, null));
    try testing.expect(a64_target.isHfaFromBase(10, .single)); // Conservative defer on odd size.
}

test "AArch64 Phase 2: odd-width unsigned clz/ctz/popcnt IR semantics" {
    const gpa = testing.allocator;
    const Case = struct {
        ob: u6,
        src_sty: ir.ScalarType,
        dst_sty: ir.ScalarType,
    };
    const cases = [_]Case{
        .{ .ob = 7, .src_sty = .i8, .dst_sty = .i8 },
        .{ .ob = 15, .src_sty = .i16, .dst_sty = .i8 }, // trunc dst
        .{ .ob = 24, .src_sty = .i32, .dst_sty = .i64 }, // zext dst
        .{ .ob = 52, .src_sty = .i64, .dst_sty = .i32 }, // frexp(f64) mantissa shape
        .{ .ob = 63, .src_sty = .i64, .dst_sty = .i64 },
    };

    const t64: TargetConfig = .{ .ptr_bits = 64, .endian = .little };
    for (cases) |c| {
        const mask: u64 = (@as(u64, 1) << c.ob) - 1;
        const container_bits = c.src_sty.bitSize(t64);
        const pad: u64 = container_bits - c.ob;
        const sentinel: u64 = @as(u64, 1) << c.ob;
        // Include high garbage bits above `ob` to verify masking protects clz/ctz/popcnt.
        const inputs = [_]u64{
            0,
            ~mask & (if (container_bits == 64) std.math.maxInt(u64) else (@as(u64, 1) << @intCast(container_bits)) - 1),
            1,
            (@as(u64, 1) << (c.ob - 1)),
            0b1010 & mask,
            mask,
        };

        for ([_]ir.Opcode{ .clz, .ctz, .popcnt }) |op| {
            var f = Func.init("odd_bitcnt", t64);
            defer f.deinit(gpa);
            try f.addRetType(gpa, c.dst_sty);
            const bb = try f.addBlock(gpa);
            const p = try f.addBlockParam(gpa, bb, c.src_sty);
            const m_c = try f.addIconst(gpa, bb, c.src_sty, mask);
            const a = try f.appendInst(gpa, bb, .bit_and, c.src_sty, .{ .bin = .{ .a = p, .b = m_c } });
            const raw = switch (op) {
                .clz => blk: {
                    const lead = try f.appendInst(gpa, bb, .clz, c.src_sty, .{ .un = .{ .a = a } });
                    const pad_c = try f.addIconst(gpa, bb, c.src_sty, pad);
                    break :blk try f.appendInst(gpa, bb, .sub, c.src_sty, .{ .bin = .{ .a = lead, .b = pad_c } });
                },
                .ctz => blk: {
                    const sent_c = try f.addIconst(gpa, bb, c.src_sty, sentinel);
                    const ws = try f.appendInst(gpa, bb, .bit_or, c.src_sty, .{ .bin = .{ .a = a, .b = sent_c } });
                    break :blk try f.appendInst(gpa, bb, .ctz, c.src_sty, .{ .un = .{ .a = ws } });
                },
                .popcnt => try f.appendInst(gpa, bb, .popcnt, c.src_sty, .{ .un = .{ .a = a } }),
                else => unreachable,
            };
            const res = if (c.dst_sty == c.src_sty)
                raw
            else if (c.dst_sty.bitSize(t64) < container_bits)
                try f.appendInst(gpa, bb, .trunc, c.dst_sty, .{ .un = .{ .a = raw } })
            else
                try f.appendInst(gpa, bb, .zext, c.dst_sty, .{ .un = .{ .a = raw } });
            _ = try f.addRet(gpa, bb, &.{res});
            try verify_mod.verify(gpa, &f);

            for (inputs) |inp| {
                const masked = inp & mask;
                const expected: u64 = switch (op) {
                    .clz => @clz(masked) - (64 - @as(u64, c.ob)),
                    .ctz => if (masked == 0) c.ob else @ctz(masked),
                    .popcnt => @popCount(masked),
                    else => unreachable,
                };
                const got = eval_mod.evalSsaFunc(&f, &.{inp});
                try testing.expect(eval_mod.EvalResult.eql(.{ .ok = expected }, got));
            }
        }
    }
}

test "aarch64: f16/f128 v128 bit-unpack and repack via vextract/vsplat/vinsert" {
    const gpa = testing.allocator;
    const t64: TargetConfig = .{ .ptr_bits = 64 };

    // f16: v128 -> vextract(.i16, 0) -> bit_xor sign bit -> vsplat(.i16) -> v128
    {
        var f = Func.init("a64_f16_neg_bits", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .v128);
        const bb = try f.addBlock(gpa);
        const vp = try f.addBlockParam(gpa, bb, .v128);
        const bits = try f.appendInst(gpa, bb, .vextract, .i16, .{
            .vextract = .{ .a = vp, .elem = .i16, .lane = 0 },
        });
        const sign_mask = try f.addIconst(gpa, bb, .i16, 0x8000);
        const flipped = try f.appendInst(gpa, bb, .bit_xor, .i16, .{
            .bin = .{ .a = bits, .b = sign_mask },
        });
        const packed_v = try f.appendInst(gpa, bb, .vsplat, .v128, .{
            .vsplat = .{ .a = flipped, .elem = .i16 },
        });
        _ = try f.addRet(gpa, bb, &.{packed_v});
        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var ir_mir = try a64_isel.select(gpa, &f, &cfg, .{});
        defer ir_mir.deinit(gpa);
        try testing.expect(ir_mir.vfunc.insts.items.len > 0);
        var alloc = try regalloc.allocate(gpa, &ir_mir.vfunc);
        defer alloc.deinit(gpa);
        try testing.expectEqual(@as(usize, 0), alloc.spill_slots.len);
    }

    // f128: v128 -> vextract(.i64, 0/1) -> bit_xor sign bit in hi -> vsplat(.i64) + vinsert(.i64, 1) -> v128
    {
        var f = Func.init("a64_f128_neg_bits", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .v128);
        const bb = try f.addBlock(gpa);
        const vp = try f.addBlockParam(gpa, bb, .v128);
        const lo = try f.appendInst(gpa, bb, .vextract, .i64, .{
            .vextract = .{ .a = vp, .elem = .i64, .lane = 0 },
        });
        const hi = try f.appendInst(gpa, bb, .vextract, .i64, .{
            .vextract = .{ .a = vp, .elem = .i64, .lane = 1 },
        });
        const sign_mask = try f.addIconst(gpa, bb, .i64, 0x8000_0000_0000_0000);
        const hi_flip = try f.appendInst(gpa, bb, .bit_xor, .i64, .{
            .bin = .{ .a = hi, .b = sign_mask },
        });
        const v0 = try f.appendInst(gpa, bb, .vsplat, .v128, .{
            .vsplat = .{ .a = lo, .elem = .i64 },
        });
        const packed_v = try f.appendInst(gpa, bb, .vinsert, .v128, .{
            .vinsert = .{ .vec = v0, .val = hi_flip, .elem = .i64, .lane = 1 },
        });
        _ = try f.addRet(gpa, bb, &.{packed_v});
        try verify_mod.verify(gpa, &f);

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var ir_mir = try a64_isel.select(gpa, &f, &cfg, .{});
        defer ir_mir.deinit(gpa);
        try testing.expect(ir_mir.vfunc.insts.items.len > 0);
        var alloc = try regalloc.allocate(gpa, &ir_mir.vfunc);
        defer alloc.deinit(gpa);
        try testing.expectEqual(@as(usize, 0), alloc.spill_slots.len);
    }

    // f80: 10-byte store (u64 lo + trunc u16 hi) + load (u64 lo + zext u16 hi) preserves low 80 bits.
    {
        var f = Func.init("a64_f80_roundtrip_hi", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb = try f.addBlock(gpa);
        const lo = try f.addBlockParam(gpa, bb, .i64);
        const hi = try f.addBlockParam(gpa, bb, .i64);
        const slot = try f.addSlot(gpa, .{ .size = 16, .alignment = 16 });
        const ptr = try f.appendInst(gpa, bb, .stack_addr, .ptr, .{ .slot_off = .{ .slot = slot, .off = 0 } });
        _ = try f.appendInst(gpa, bb, .store, .void, .{
            .store = .{ .ptr = ptr, .val = lo, .off = 0, .flags = .{ .align_log2 = 4 } },
        });
        const hi16 = try f.appendInst(gpa, bb, .trunc, .i16, .{ .un = .{ .a = hi } });
        _ = try f.appendInst(gpa, bb, .store, .void, .{
            .store = .{ .ptr = ptr, .val = hi16, .off = 8, .flags = .{ .align_log2 = 3 } },
        });
        const ld_hi16 = try f.appendInst(gpa, bb, .load, .i16, .{
            .load = .{ .ptr = ptr, .off = 8, .flags = .{ .align_log2 = 3 } },
        });
        const ld_hi = try f.appendInst(gpa, bb, .zext, .i64, .{ .un = .{ .a = ld_hi16 } });
        _ = try f.addRet(gpa, bb, &.{ld_hi});
        try verify_mod.verify(gpa, &f);

        const got = eval_mod.evalSsaFunc(&f, &.{ 0x1122_3344_5566_7788, 0xDEAD_BEEF_CAFE_3FFF });
        try testing.expect(eval_mod.EvalResult.eql(.{ .ok = 0x3FFF }, got));
    }
}

test "aarch64: f16/f128 v128 call return unpacking and ret packing" {
    const gpa = testing.allocator;
    const t64: TargetConfig = .{ .ptr_bits = 64 };

    // Call returning f16 in v0 (.v128) -> vextract(.i16, 0) -> vsplat(.i16) -> ret v0 (.v128)
    {
        var f = Func.init("a64_f16_call_ret", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .v128);
        const bb = try f.addBlock(gpa);
        const vp = try f.addBlockParam(gpa, bb, .v128);
        const call_id = try f.addCall(gpa, bb, .v128, .nav, 42, 0, &.{vp});
        const h0 = try f.appendInst(gpa, bb, .vextract, .i16, .{
            .vextract = .{ .a = call_id, .elem = .i16, .lane = 0 },
        });
        const packed_v = try f.appendInst(gpa, bb, .vsplat, .v128, .{
            .vsplat = .{ .a = h0, .elem = .i16 },
        });
        _ = try f.addRet(gpa, bb, &.{packed_v});
        try verify_mod.verify(gpa, &f);

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var ir_mir = try a64_isel.select(gpa, &f, &cfg, .{});
        defer ir_mir.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &ir_mir.vfunc);
        defer alloc.deinit(gpa);
        try testing.expectEqual(@as(usize, 0), alloc.spill_slots.len);
    }

    // Call returning f128 in v0 (.v128) -> vextract(.i64, 0/1) -> vsplat(.i64) + vinsert(.i64, 1) -> ret v0 (.v128)
    {
        var f = Func.init("a64_f128_call_ret", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .v128);
        const bb = try f.addBlock(gpa);
        const vp = try f.addBlockParam(gpa, bb, .v128);
        const call_id = try f.addCall(gpa, bb, .v128, .nav, 43, 0, &.{vp});
        const lo = try f.appendInst(gpa, bb, .vextract, .i64, .{
            .vextract = .{ .a = call_id, .elem = .i64, .lane = 0 },
        });
        const hi = try f.appendInst(gpa, bb, .vextract, .i64, .{
            .vextract = .{ .a = call_id, .elem = .i64, .lane = 1 },
        });
        const v0 = try f.appendInst(gpa, bb, .vsplat, .v128, .{
            .vsplat = .{ .a = lo, .elem = .i64 },
        });
        const packed_v = try f.appendInst(gpa, bb, .vinsert, .v128, .{
            .vinsert = .{ .vec = v0, .val = hi, .elem = .i64, .lane = 1 },
        });
        _ = try f.addRet(gpa, bb, &.{packed_v});
        try verify_mod.verify(gpa, &f);

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var ir_mir = try a64_isel.select(gpa, &f, &cfg, .{});
        defer ir_mir.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &ir_mir.vfunc);
        defer alloc.deinit(gpa);
        try testing.expectEqual(@as(usize, 0), alloc.spill_slots.len);
    }

    // f80 return in x0:x1 (.gp_pair): lo + hi masked to low 16 bits so upper 48 bits cannot leak.
    {
        var f = Func.init("a64_f80_call_ret", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        try f.addRetType(gpa, .i64);
        const bb = try f.addBlock(gpa);
        const lo = try f.addBlockParam(gpa, bb, .i64);
        const hi = try f.addBlockParam(gpa, bb, .i64);
        const call_id = try f.addCall(gpa, bb, .i64, .nav, 44, 0, &.{ lo, hi });
        const raw_hi_ret = try f.appendInst(gpa, bb, .call_ret2, .i64, .{ .un = .{ .a = call_id } });
        const mask = try f.addIconst(gpa, bb, .i64, 0xFFFF);
        const hi_ret = try f.appendInst(gpa, bb, .bit_and, .i64, .{ .bin = .{ .a = raw_hi_ret, .b = mask } });
        _ = try f.addRet(gpa, bb, &.{ call_id, hi_ret });
        try verify_mod.verify(gpa, &f);

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var ir_mir = try a64_isel.select(gpa, &f, &cfg, .{});
        defer ir_mir.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &ir_mir.vfunc);
        defer alloc.deinit(gpa);
        try testing.expectEqual(@as(usize, 0), alloc.spill_slots.len);
    }

    // Verify masking semantics directly: upper 48 bits of f80 return exponent word are zeroed.
    {
        var f = Func.init("a64_f80_ret_hi_mask", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb = try f.addBlock(gpa);
        const hi = try f.addBlockParam(gpa, bb, .i64);
        const mask = try f.addIconst(gpa, bb, .i64, 0xFFFF);
        const hi_masked = try f.appendInst(gpa, bb, .bit_and, .i64, .{ .bin = .{ .a = hi, .b = mask } });
        _ = try f.addRet(gpa, bb, &.{hi_masked});
        try verify_mod.verify(gpa, &f);

        const got = eval_mod.evalSsaFunc(&f, &.{0xDEAD_BEEF_CAFE_BFFF});
        try testing.expect(eval_mod.EvalResult.eql(.{ .ok = 0xBFFF }, got));
    }
}

test "aarch64 i96/u96 canonicalization and safe add/sub overflow" {
    const gpa = testing.allocator;
    const t64: TargetConfig = .{ .ptr_bits = 64 };

    // Signed i96 hi canonicalization (trunc i32 + sext i64) matches 32-bit sign extension.
    {
        var f = Func.init("a64_i96_canon_hi", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb = try f.addBlock(gpa);
        const hi = try f.addBlockParam(gpa, bb, .i64);
        const h32 = try f.appendInst(gpa, bb, .trunc, .i32, .{ .un = .{ .a = hi } });
        const canon = try f.appendInst(gpa, bb, .sext, .i64, .{ .un = .{ .a = h32 } });
        _ = try f.addRet(gpa, bb, &.{canon});
        try verify_mod.verify(gpa, &f);

        try testing.expect(eval_mod.EvalResult.eql(.{ .ok = @bitCast(@as(i64, -1)) }, eval_mod.evalSsaFunc(&f, &.{0x0000_0000_FFFF_FFFF})));
        try testing.expect(eval_mod.EvalResult.eql(.{ .ok = 0x7FFF_FFFF }, eval_mod.evalSsaFunc(&f, &.{0xDEAD_BEEF_7FFF_FFFF})));

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var ir_mir = try a64_isel.select(gpa, &f, &cfg, .{});
        defer ir_mir.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &ir_mir.vfunc);
        defer alloc.deinit(gpa);
        try testing.expectEqual(@as(usize, 0), alloc.spill_slots.len);
    }

    // Unsigned u96 hi canonicalization (trunc i32 + zext i64) zeroes upper 32 bits.
    {
        var f = Func.init("a64_u96_canon_hi", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb = try f.addBlock(gpa);
        const hi = try f.addBlockParam(gpa, bb, .i64);
        const h32 = try f.appendInst(gpa, bb, .trunc, .i32, .{ .un = .{ .a = hi } });
        const canon = try f.appendInst(gpa, bb, .zext, .i64, .{ .un = .{ .a = h32 } });
        _ = try f.addRet(gpa, bb, &.{canon});
        try verify_mod.verify(gpa, &f);

        try testing.expect(eval_mod.EvalResult.eql(.{ .ok = 0xFFFF_FFFF }, eval_mod.evalSsaFunc(&f, &.{0xFFFF_FFFF_FFFF_FFFF})));
        try testing.expect(eval_mod.EvalResult.eql(.{ .ok = 0x1234_5678 }, eval_mod.evalSsaFunc(&f, &.{0xABCD_EF01_1234_5678})));
    }

    // Signed i96 add_safe overflow check: raw_hi != sext32(raw_hi) traps on overflow.
    {
        var f = Func.init("a64_i96_add_safe", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        try f.addRetType(gpa, .i64);
        const bb = try f.addBlock(gpa);
        const a_lo = try f.addBlockParam(gpa, bb, .i64);
        const a_hi = try f.addBlockParam(gpa, bb, .i64);
        const b_lo = try f.addBlockParam(gpa, bb, .i64);
        const b_hi = try f.addBlockParam(gpa, bb, .i64);
        const lo = try f.appendInst(gpa, bb, .add, .i64, .{ .bin = .{ .a = a_lo, .b = b_lo } });
        const c1 = try f.appendInst(gpa, bb, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = lo, .b = a_lo } });
        const carry = try f.appendInst(gpa, bb, .zext, .i64, .{ .un = .{ .a = c1 } });
        const hi0 = try f.appendInst(gpa, bb, .add, .i64, .{ .bin = .{ .a = a_hi, .b = b_hi } });
        const raw_hi = try f.appendInst(gpa, bb, .add, .i64, .{ .bin = .{ .a = hi0, .b = carry } });
        const h32 = try f.appendInst(gpa, bb, .trunc, .i32, .{ .un = .{ .a = raw_hi } });
        const canon_hi = try f.appendInst(gpa, bb, .sext, .i64, .{ .un = .{ .a = h32 } });
        const ovf = try f.appendInst(gpa, bb, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = raw_hi, .b = canon_hi } });
        const trap_bb = try f.addBlock(gpa);
        const ok_bb = try f.addBlock(gpa);
        _ = try f.addBrIf(gpa, bb, ovf, trap_bb, &.{}, ok_bb, &.{});
        _ = try f.appendInst(gpa, trap_bb, .trap, .void, .{ .none = {} });
        _ = try f.addRet(gpa, ok_bb, &.{ lo, canon_hi });
        try verify_mod.verify(gpa, &f);

        // No overflow: (MAX_U64, 0) + (1, 0) = (0, 1)
        const ok_res = eval_mod.evalSsaFunc(&f, &.{ 0xFFFF_FFFF_FFFF_FFFF, 0, 1, 0 });
        try testing.expect(eval_mod.EvalResult.eql(.{ .ok = 0 }, ok_res));
        // Overflow: (0, 0x7FFF_FFFF) + (0, 1) traps!
        const ovf_res = eval_mod.evalSsaFunc(&f, &.{ 0, 0x7FFF_FFFF, 0, 1 });
        try testing.expect(ovf_res == .trapped);

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var ir_mir = try a64_isel.select(gpa, &f, &cfg, .{});
        defer ir_mir.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &ir_mir.vfunc);
        defer alloc.deinit(gpa);
        try testing.expectEqual(@as(usize, 0), alloc.spill_slots.len);
    }

    // Signed i96 sub_safe overflow check: raw_hi != sext32(raw_hi) traps on underflow.
    {
        var f = Func.init("a64_i96_sub_safe", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        try f.addRetType(gpa, .i64);
        const bb = try f.addBlock(gpa);
        const a_lo = try f.addBlockParam(gpa, bb, .i64);
        const a_hi = try f.addBlockParam(gpa, bb, .i64);
        const b_lo = try f.addBlockParam(gpa, bb, .i64);
        const b_hi = try f.addBlockParam(gpa, bb, .i64);
        const b1 = try f.appendInst(gpa, bb, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = a_lo, .b = b_lo } });
        const borrow = try f.appendInst(gpa, bb, .zext, .i64, .{ .un = .{ .a = b1 } });
        const lo = try f.appendInst(gpa, bb, .sub, .i64, .{ .bin = .{ .a = a_lo, .b = b_lo } });
        const hi0 = try f.appendInst(gpa, bb, .sub, .i64, .{ .bin = .{ .a = a_hi, .b = b_hi } });
        const raw_hi = try f.appendInst(gpa, bb, .sub, .i64, .{ .bin = .{ .a = hi0, .b = borrow } });
        const h32 = try f.appendInst(gpa, bb, .trunc, .i32, .{ .un = .{ .a = raw_hi } });
        const canon_hi = try f.appendInst(gpa, bb, .sext, .i64, .{ .un = .{ .a = h32 } });
        const ovf = try f.appendInst(gpa, bb, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = raw_hi, .b = canon_hi } });
        const trap_bb = try f.addBlock(gpa);
        const ok_bb = try f.addBlock(gpa);
        _ = try f.addBrIf(gpa, bb, ovf, trap_bb, &.{}, ok_bb, &.{});
        _ = try f.appendInst(gpa, trap_bb, .trap, .void, .{ .none = {} });
        _ = try f.addRet(gpa, ok_bb, &.{ lo, canon_hi });
        try verify_mod.verify(gpa, &f);

        // No underflow: (0, 0) - (1, 0) = (MAX_U64, -1)
        const ok_res = eval_mod.evalSsaFunc(&f, &.{ 0, 0, 1, 0 });
        try testing.expect(eval_mod.EvalResult.eql(.{ .ok = 0xFFFF_FFFF_FFFF_FFFF }, ok_res));
        // Underflow: (0, -0x8000_0000) - (1, 0) traps!
        const min_hi: u64 = @bitCast(@as(i64, -0x8000_0000));
        const ovf_res = eval_mod.evalSsaFunc(&f, &.{ 0, min_hi, 1, 0 });
        try testing.expect(ovf_res == .trapped);
    }

    // u96 `.not` canonicalization: ~0 keeps hi == 0xFFFF_FFFF so subsequent add_safe + 0 does not trap.
    {
        var f = Func.init("a64_u96_not_add_safe", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb = try f.addBlock(gpa);
        const a_hi = try f.addBlockParam(gpa, bb, .i64);
        const raw_not = try f.appendInst(gpa, bb, .bit_not, .i64, .{ .un = .{ .a = a_hi } });
        const h32 = try f.appendInst(gpa, bb, .trunc, .i32, .{ .un = .{ .a = raw_not } });
        const canon_hi = try f.appendInst(gpa, bb, .zext, .i64, .{ .un = .{ .a = h32 } });
        const zero = try f.addIconst(gpa, bb, .i64, 0);
        const sum_hi = try f.appendInst(gpa, bb, .add, .i64, .{ .bin = .{ .a = canon_hi, .b = zero } });
        const sum_h32 = try f.appendInst(gpa, bb, .trunc, .i32, .{ .un = .{ .a = sum_hi } });
        const sum_canon = try f.appendInst(gpa, bb, .zext, .i64, .{ .un = .{ .a = sum_h32 } });
        const ovf = try f.appendInst(gpa, bb, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = sum_hi, .b = sum_canon } });
        const trap_bb = try f.addBlock(gpa);
        const ok_bb = try f.addBlock(gpa);
        _ = try f.addBrIf(gpa, bb, ovf, trap_bb, &.{}, ok_bb, &.{});
        _ = try f.appendInst(gpa, trap_bb, .trap, .void, .{ .none = {} });
        _ = try f.addRet(gpa, ok_bb, &.{sum_canon});
        try verify_mod.verify(gpa, &f);

        try testing.expect(eval_mod.EvalResult.eql(.{ .ok = 0xFFFF_FFFF }, eval_mod.evalSsaFunc(&f, &.{0})));
    }

    // Unsigned u96 add_safe overflow and sub_safe underflow.
    {
        var f = Func.init("a64_u96_add_safe", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb = try f.addBlock(gpa);
        const a_lo = try f.addBlockParam(gpa, bb, .i64);
        const a_hi = try f.addBlockParam(gpa, bb, .i64);
        const b_lo = try f.addBlockParam(gpa, bb, .i64);
        const b_hi = try f.addBlockParam(gpa, bb, .i64);
        const lo = try f.appendInst(gpa, bb, .add, .i64, .{ .bin = .{ .a = a_lo, .b = b_lo } });
        const c1 = try f.appendInst(gpa, bb, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = lo, .b = a_lo } });
        const carry = try f.appendInst(gpa, bb, .zext, .i64, .{ .un = .{ .a = c1 } });
        const hi0 = try f.appendInst(gpa, bb, .add, .i64, .{ .bin = .{ .a = a_hi, .b = b_hi } });
        const raw_hi = try f.appendInst(gpa, bb, .add, .i64, .{ .bin = .{ .a = hi0, .b = carry } });
        const h32 = try f.appendInst(gpa, bb, .trunc, .i32, .{ .un = .{ .a = raw_hi } });
        const canon_hi = try f.appendInst(gpa, bb, .zext, .i64, .{ .un = .{ .a = h32 } });
        const ovf = try f.appendInst(gpa, bb, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = raw_hi, .b = canon_hi } });
        const trap_bb = try f.addBlock(gpa);
        const ok_bb = try f.addBlock(gpa);
        _ = try f.addBrIf(gpa, bb, ovf, trap_bb, &.{}, ok_bb, &.{});
        _ = try f.appendInst(gpa, trap_bb, .trap, .void, .{ .none = {} });
        _ = try f.addRet(gpa, ok_bb, &.{canon_hi});
        try verify_mod.verify(gpa, &f);

        try testing.expect(eval_mod.EvalResult.eql(.{ .ok = 0xFFFF_FFFF }, eval_mod.evalSsaFunc(&f, &.{ 0xFFFF_FFFF_FFFF_FFFE, 0xFFFF_FFFF, 1, 0 })));
        try testing.expect(eval_mod.evalSsaFunc(&f, &.{ 0xFFFF_FFFF_FFFF_FFFF, 0xFFFF_FFFF, 1, 0 }) == .trapped);
        try testing.expect(eval_mod.evalSsaFunc(&f, &.{ 0, 0xFFFF_FFFF, 0, 1 }) == .trapped);
    }
    {
        var f = Func.init("a64_u96_sub_safe", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb = try f.addBlock(gpa);
        const a_lo = try f.addBlockParam(gpa, bb, .i64);
        const a_hi = try f.addBlockParam(gpa, bb, .i64);
        const b_lo = try f.addBlockParam(gpa, bb, .i64);
        const b_hi = try f.addBlockParam(gpa, bb, .i64);
        const b1 = try f.appendInst(gpa, bb, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = a_lo, .b = b_lo } });
        const borrow = try f.appendInst(gpa, bb, .zext, .i64, .{ .un = .{ .a = b1 } });
        const hi0 = try f.appendInst(gpa, bb, .sub, .i64, .{ .bin = .{ .a = a_hi, .b = b_hi } });
        const raw_hi = try f.appendInst(gpa, bb, .sub, .i64, .{ .bin = .{ .a = hi0, .b = borrow } });
        const h32 = try f.appendInst(gpa, bb, .trunc, .i32, .{ .un = .{ .a = raw_hi } });
        const canon_hi = try f.appendInst(gpa, bb, .zext, .i64, .{ .un = .{ .a = h32 } });
        const ovf = try f.appendInst(gpa, bb, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = raw_hi, .b = canon_hi } });
        const trap_bb = try f.addBlock(gpa);
        const ok_bb = try f.addBlock(gpa);
        _ = try f.addBrIf(gpa, bb, ovf, trap_bb, &.{}, ok_bb, &.{});
        _ = try f.appendInst(gpa, trap_bb, .trap, .void, .{ .none = {} });
        _ = try f.addRet(gpa, ok_bb, &.{canon_hi});
        try verify_mod.verify(gpa, &f);

        try testing.expect(eval_mod.EvalResult.eql(.{ .ok = 0 }, eval_mod.evalSsaFunc(&f, &.{ 0, 1, 1, 0 })));
        try testing.expect(eval_mod.evalSsaFunc(&f, &.{ 0, 0, 1, 0 }) == .trapped);
        try testing.expect(eval_mod.evalSsaFunc(&f, &.{ 5, 0, 6, 0 }) == .trapped);
    }

    // Signed i128 and unsigned u128 add_safe/sub_safe with carry/borrow into hi.
    {
        var f = Func.init("a64_i128_add_safe", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb = try f.addBlock(gpa);
        const a_lo = try f.addBlockParam(gpa, bb, .i64);
        const a_hi = try f.addBlockParam(gpa, bb, .i64);
        const b_lo = try f.addBlockParam(gpa, bb, .i64);
        const b_hi = try f.addBlockParam(gpa, bb, .i64);
        const lo = try f.appendInst(gpa, bb, .add, .i64, .{ .bin = .{ .a = a_lo, .b = b_lo } });
        const c1 = try f.appendInst(gpa, bb, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = lo, .b = a_lo } });
        const carry = try f.appendInst(gpa, bb, .zext, .i64, .{ .un = .{ .a = c1 } });
        const hi0 = try f.appendInst(gpa, bb, .add, .i64, .{ .bin = .{ .a = a_hi, .b = b_hi } });
        const raw_hi = try f.appendInst(gpa, bb, .add, .i64, .{ .bin = .{ .a = hi0, .b = carry } });
        const zero = try f.addIconst(gpa, bb, .i64, 0);
        const x1 = try f.appendInst(gpa, bb, .bit_xor, .i64, .{ .bin = .{ .a = raw_hi, .b = a_hi } });
        const x2 = try f.appendInst(gpa, bb, .bit_xor, .i64, .{ .bin = .{ .a = raw_hi, .b = b_hi } });
        const both = try f.appendInst(gpa, bb, .bit_and, .i64, .{ .bin = .{ .a = x1, .b = x2 } });
        const ovf = try f.appendInst(gpa, bb, .icmp, .i1, .{ .icmp = .{ .cond = .slt, .a = both, .b = zero } });
        const trap_bb = try f.addBlock(gpa);
        const ok_bb = try f.addBlock(gpa);
        _ = try f.addBrIf(gpa, bb, ovf, trap_bb, &.{}, ok_bb, &.{});
        _ = try f.appendInst(gpa, trap_bb, .trap, .void, .{ .none = {} });
        _ = try f.addRet(gpa, ok_bb, &.{raw_hi});
        try verify_mod.verify(gpa, &f);

        const max_i64: u64 = 0x7FFF_FFFF_FFFF_FFFF;
        const max_u64: u64 = 0xFFFF_FFFF_FFFF_FFFF;
        // a.hi = max_i64, b.hi = 0, carry = 1 -> signed i128 overflow!
        try testing.expect(eval_mod.evalSsaFunc(&f, &.{ max_u64, max_i64, 1, 0 }) == .trapped);
        // a.hi = max_i64, b.hi = 0, carry = 0 -> OK.
        try testing.expect(eval_mod.EvalResult.eql(.{ .ok = max_i64 }, eval_mod.evalSsaFunc(&f, &.{ max_u64 - 1, max_i64, 1, 0 })));
        // a.hi = max_i64, b.hi = -1, carry = 1 -> raw_hi = max_i64, no overflow!
        try testing.expect(eval_mod.EvalResult.eql(.{ .ok = max_i64 }, eval_mod.evalSsaFunc(&f, &.{ max_u64, max_i64, 1, max_u64 })));
    }
    {
        var f = Func.init("a64_u128_add_safe", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb = try f.addBlock(gpa);
        const a_lo = try f.addBlockParam(gpa, bb, .i64);
        const a_hi = try f.addBlockParam(gpa, bb, .i64);
        const b_lo = try f.addBlockParam(gpa, bb, .i64);
        const b_hi = try f.addBlockParam(gpa, bb, .i64);
        const lo = try f.appendInst(gpa, bb, .add, .i64, .{ .bin = .{ .a = a_lo, .b = b_lo } });
        const c1 = try f.appendInst(gpa, bb, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = lo, .b = a_lo } });
        const carry = try f.appendInst(gpa, bb, .zext, .i64, .{ .un = .{ .a = c1 } });
        const hi0 = try f.appendInst(gpa, bb, .add, .i64, .{ .bin = .{ .a = a_hi, .b = b_hi } });
        const raw_hi = try f.appendInst(gpa, bb, .add, .i64, .{ .bin = .{ .a = hi0, .b = carry } });
        const hi_lt = try f.appendInst(gpa, bb, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = raw_hi, .b = a_hi } });
        const hi_eq = try f.appendInst(gpa, bb, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = raw_hi, .b = a_hi } });
        const lo_lt = try f.appendInst(gpa, bb, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = lo, .b = a_lo } });
        const eq_and_lo = try f.appendInst(gpa, bb, .bit_and, .i1, .{ .bin = .{ .a = hi_eq, .b = lo_lt } });
        const ovf = try f.appendInst(gpa, bb, .bit_or, .i1, .{ .bin = .{ .a = hi_lt, .b = eq_and_lo } });
        const trap_bb = try f.addBlock(gpa);
        const ok_bb = try f.addBlock(gpa);
        _ = try f.addBrIf(gpa, bb, ovf, trap_bb, &.{}, ok_bb, &.{});
        _ = try f.appendInst(gpa, trap_bb, .trap, .void, .{ .none = {} });
        _ = try f.addRet(gpa, ok_bb, &.{raw_hi});
        try verify_mod.verify(gpa, &f);

        const max_u64: u64 = 0xFFFF_FFFF_FFFF_FFFF;
        try testing.expect(eval_mod.evalSsaFunc(&f, &.{ max_u64, max_u64, 1, 0 }) == .trapped);
        // hi_eq && lo_lt edge case: b.hi = max_u64, carry = 1 -> raw_hi == a.hi with wrap!
        try testing.expect(eval_mod.evalSsaFunc(&f, &.{ max_u64, 0, 1, max_u64 }) == .trapped);
        try testing.expect(eval_mod.EvalResult.eql(.{ .ok = 1 }, eval_mod.evalSsaFunc(&f, &.{ max_u64, 0, 1, 0 })));
    }
    {
        var f = Func.init("a64_u128_sub_safe", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb = try f.addBlock(gpa);
        const a_lo = try f.addBlockParam(gpa, bb, .i64);
        const a_hi = try f.addBlockParam(gpa, bb, .i64);
        const b_lo = try f.addBlockParam(gpa, bb, .i64);
        const b_hi = try f.addBlockParam(gpa, bb, .i64);
        const b1 = try f.appendInst(gpa, bb, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = a_lo, .b = b_lo } });
        const borrow = try f.appendInst(gpa, bb, .zext, .i64, .{ .un = .{ .a = b1 } });
        const hi0 = try f.appendInst(gpa, bb, .sub, .i64, .{ .bin = .{ .a = a_hi, .b = b_hi } });
        const raw_hi = try f.appendInst(gpa, bb, .sub, .i64, .{ .bin = .{ .a = hi0, .b = borrow } });
        const hi_lt = try f.appendInst(gpa, bb, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = a_hi, .b = b_hi } });
        const hi_eq = try f.appendInst(gpa, bb, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = a_hi, .b = b_hi } });
        const lo_lt = try f.appendInst(gpa, bb, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = a_lo, .b = b_lo } });
        const eq_and_lo = try f.appendInst(gpa, bb, .bit_and, .i1, .{ .bin = .{ .a = hi_eq, .b = lo_lt } });
        const ovf = try f.appendInst(gpa, bb, .bit_or, .i1, .{ .bin = .{ .a = hi_lt, .b = eq_and_lo } });
        const trap_bb = try f.addBlock(gpa);
        const ok_bb = try f.addBlock(gpa);
        _ = try f.addBrIf(gpa, bb, ovf, trap_bb, &.{}, ok_bb, &.{});
        _ = try f.appendInst(gpa, trap_bb, .trap, .void, .{ .none = {} });
        _ = try f.addRet(gpa, ok_bb, &.{raw_hi});
        try verify_mod.verify(gpa, &f);

        try testing.expect(eval_mod.evalSsaFunc(&f, &.{ 0, 5, 1, 5 }) == .trapped);
        try testing.expect(eval_mod.EvalResult.eql(.{ .ok = 0 }, eval_mod.evalSsaFunc(&f, &.{ 0, 5, 1, 4 })));
    }
    {
        var f = Func.init("a64_i128_sub_safe", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb = try f.addBlock(gpa);
        const a_lo = try f.addBlockParam(gpa, bb, .i64);
        const a_hi = try f.addBlockParam(gpa, bb, .i64);
        const b_lo = try f.addBlockParam(gpa, bb, .i64);
        const b_hi = try f.addBlockParam(gpa, bb, .i64);
        const b1 = try f.appendInst(gpa, bb, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = a_lo, .b = b_lo } });
        const borrow = try f.appendInst(gpa, bb, .zext, .i64, .{ .un = .{ .a = b1 } });
        const hi0 = try f.appendInst(gpa, bb, .sub, .i64, .{ .bin = .{ .a = a_hi, .b = b_hi } });
        const raw_hi = try f.appendInst(gpa, bb, .sub, .i64, .{ .bin = .{ .a = hi0, .b = borrow } });
        const zero = try f.addIconst(gpa, bb, .i64, 0);
        const x1 = try f.appendInst(gpa, bb, .bit_xor, .i64, .{ .bin = .{ .a = a_hi, .b = b_hi } });
        const x2 = try f.appendInst(gpa, bb, .bit_xor, .i64, .{ .bin = .{ .a = a_hi, .b = raw_hi } });
        const both = try f.appendInst(gpa, bb, .bit_and, .i64, .{ .bin = .{ .a = x1, .b = x2 } });
        const ovf = try f.appendInst(gpa, bb, .icmp, .i1, .{ .icmp = .{ .cond = .slt, .a = both, .b = zero } });
        const trap_bb = try f.addBlock(gpa);
        const ok_bb = try f.addBlock(gpa);
        _ = try f.addBrIf(gpa, bb, ovf, trap_bb, &.{}, ok_bb, &.{});
        _ = try f.appendInst(gpa, trap_bb, .trap, .void, .{ .none = {} });
        _ = try f.addRet(gpa, ok_bb, &.{raw_hi});
        try verify_mod.verify(gpa, &f);

        const min_i64: u64 = 0x8000_0000_0000_0000;
        try testing.expect(eval_mod.evalSsaFunc(&f, &.{ 0, min_i64, 1, 0 }) == .trapped);
        try testing.expect(eval_mod.EvalResult.eql(.{ .ok = min_i64 }, eval_mod.evalSsaFunc(&f, &.{ 1, min_i64, 1, 0 })));
    }

    // Scalar signed/unsigned add_safe/sub_safe across i8/i16/i32/i64 and u8/u16/u32/u64.
    inline for ([_]ir.ScalarType{ .i8, .i16, .i32, .i64 }) |sty| {
        const bits = sty.bitSize(t64);
        const max_signed: u64 = (@as(u64, 1) << @intCast(bits - 1)) - 1;
        const min_signed: u64 = @as(u64, 1) << @intCast(bits - 1);
        const max_unsigned: u64 = if (bits == 64) 0xFFFF_FFFF_FFFF_FFFF else (@as(u64, 1) << @intCast(bits)) - 1;

        // signed add_safe
        {
            var f = Func.init("a64_scalar_sadd_safe", t64);
            defer f.deinit(gpa);
            try f.addRetType(gpa, sty);
            const bb = try f.addBlock(gpa);
            const a = try f.addBlockParam(gpa, bb, sty);
            const b = try f.addBlockParam(gpa, bb, sty);
            const s = try f.appendInst(gpa, bb, .add, sty, .{ .bin = .{ .a = a, .b = b } });
            const xa = try f.appendInst(gpa, bb, .bit_xor, sty, .{ .bin = .{ .a = s, .b = a } });
            const xb = try f.appendInst(gpa, bb, .bit_xor, sty, .{ .bin = .{ .a = s, .b = b } });
            const both = try f.appendInst(gpa, bb, .bit_and, sty, .{ .bin = .{ .a = xa, .b = xb } });
            const zero = try f.addIconst(gpa, bb, sty, 0);
            const ovf = try f.appendInst(gpa, bb, .icmp, .i1, .{ .icmp = .{ .cond = .slt, .a = both, .b = zero } });
            const trap_bb = try f.addBlock(gpa);
            const ok_bb = try f.addBlock(gpa);
            _ = try f.addBrIf(gpa, bb, ovf, trap_bb, &.{}, ok_bb, &.{});
            _ = try f.appendInst(gpa, trap_bb, .trap, .void, .{ .none = {} });
            _ = try f.addRet(gpa, ok_bb, &.{s});
            try verify_mod.verify(gpa, &f);

            try testing.expect(eval_mod.EvalResult.eql(.{ .ok = max_signed }, eval_mod.evalSsaFunc(&f, &.{ max_signed - 1, 1 })));
            try testing.expect(eval_mod.evalSsaFunc(&f, &.{ max_signed, 1 }) == .trapped);
        }
        // signed sub_safe
        {
            var f = Func.init("a64_scalar_ssub_safe", t64);
            defer f.deinit(gpa);
            try f.addRetType(gpa, sty);
            const bb = try f.addBlock(gpa);
            const a = try f.addBlockParam(gpa, bb, sty);
            const b = try f.addBlockParam(gpa, bb, sty);
            const s = try f.appendInst(gpa, bb, .sub, sty, .{ .bin = .{ .a = a, .b = b } });
            const xab = try f.appendInst(gpa, bb, .bit_xor, sty, .{ .bin = .{ .a = a, .b = b } });
            const xas = try f.appendInst(gpa, bb, .bit_xor, sty, .{ .bin = .{ .a = a, .b = s } });
            const both = try f.appendInst(gpa, bb, .bit_and, sty, .{ .bin = .{ .a = xab, .b = xas } });
            const zero = try f.addIconst(gpa, bb, sty, 0);
            const ovf = try f.appendInst(gpa, bb, .icmp, .i1, .{ .icmp = .{ .cond = .slt, .a = both, .b = zero } });
            const trap_bb = try f.addBlock(gpa);
            const ok_bb = try f.addBlock(gpa);
            _ = try f.addBrIf(gpa, bb, ovf, trap_bb, &.{}, ok_bb, &.{});
            _ = try f.appendInst(gpa, trap_bb, .trap, .void, .{ .none = {} });
            _ = try f.addRet(gpa, ok_bb, &.{s});
            try verify_mod.verify(gpa, &f);

            try testing.expect(eval_mod.EvalResult.eql(.{ .ok = min_signed }, eval_mod.evalSsaFunc(&f, &.{ min_signed + 1, 1 })));
            try testing.expect(eval_mod.evalSsaFunc(&f, &.{ min_signed, 1 }) == .trapped);
        }
        // unsigned add_safe
        {
            var f = Func.init("a64_scalar_uadd_safe", t64);
            defer f.deinit(gpa);
            try f.addRetType(gpa, sty);
            const bb = try f.addBlock(gpa);
            const a = try f.addBlockParam(gpa, bb, sty);
            const b = try f.addBlockParam(gpa, bb, sty);
            const s = try f.appendInst(gpa, bb, .add, sty, .{ .bin = .{ .a = a, .b = b } });
            const ovf = try f.appendInst(gpa, bb, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = s, .b = a } });
            const trap_bb = try f.addBlock(gpa);
            const ok_bb = try f.addBlock(gpa);
            _ = try f.addBrIf(gpa, bb, ovf, trap_bb, &.{}, ok_bb, &.{});
            _ = try f.appendInst(gpa, trap_bb, .trap, .void, .{ .none = {} });
            _ = try f.addRet(gpa, ok_bb, &.{s});
            try verify_mod.verify(gpa, &f);

            try testing.expect(eval_mod.EvalResult.eql(.{ .ok = max_unsigned }, eval_mod.evalSsaFunc(&f, &.{ max_unsigned - 1, 1 })));
            try testing.expect(eval_mod.evalSsaFunc(&f, &.{ max_unsigned, 1 }) == .trapped);
        }
        // unsigned sub_safe
        {
            var f = Func.init("a64_scalar_usub_safe", t64);
            defer f.deinit(gpa);
            try f.addRetType(gpa, sty);
            const bb = try f.addBlock(gpa);
            const a = try f.addBlockParam(gpa, bb, sty);
            const b = try f.addBlockParam(gpa, bb, sty);
            const s = try f.appendInst(gpa, bb, .sub, sty, .{ .bin = .{ .a = a, .b = b } });
            const ovf = try f.appendInst(gpa, bb, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = a, .b = b } });
            const trap_bb = try f.addBlock(gpa);
            const ok_bb = try f.addBlock(gpa);
            _ = try f.addBrIf(gpa, bb, ovf, trap_bb, &.{}, ok_bb, &.{});
            _ = try f.appendInst(gpa, trap_bb, .trap, .void, .{ .none = {} });
            _ = try f.addRet(gpa, ok_bb, &.{s});
            try verify_mod.verify(gpa, &f);

            try testing.expect(eval_mod.EvalResult.eql(.{ .ok = 0 }, eval_mod.evalSsaFunc(&f, &.{ 1, 1 })));
            try testing.expect(eval_mod.evalSsaFunc(&f, &.{ 0, 1 }) == .trapped);
        }
    }
}

test "aarch64 atomic_rmw IR verify and scalar mul_safe overflow" {
    const gpa = testing.allocator;
    const t64: TargetConfig = .{ .ptr_bits = 64 };

    // Verify `atomic_rmw` across all sizes (1/2/4/8 bytes) and ops, plus AArch64 isel.
    const sizes = [_]ir.ScalarType{ .i8, .i16, .i32, .i64 };
    const ops = [_]ir.AtomicRmwOp{ .xchg, .add, .sub, .bit_and, .bit_nand, .bit_or, .bit_xor, .max_s, .min_s, .max_u, .min_u };
    for (sizes) |sty| {
        for (ops) |op| {
            var f = Func.init("a64_atomic_rmw_op", t64);
            defer f.deinit(gpa);
            try f.addRetType(gpa, sty);
            const bb = try f.addBlock(gpa);
            const ptr = try f.addBlockParam(gpa, bb, .ptr);
            const val = try f.addBlockParam(gpa, bb, sty);
            var flags = ir.MemFlags.fromAlign(sty.byteSize(t64));
            flags.is_atomic = true;
            const old = try f.appendInst(gpa, bb, .atomic_rmw, sty, .{
                .atomic_rmw = .{ .op = op, .flags = flags, .ptr = ptr, .val = val },
            });
            _ = try f.addRet(gpa, bb, &.{old});
            try verify_mod.verify(gpa, &f);

            var cfg = try Cfg.compute(gpa, &f);
            defer cfg.deinit(gpa);
            var ir_mir = try a64_isel.select(gpa, &f, &cfg, .{});
            defer ir_mir.deinit(gpa);
            var alloc = try regalloc.allocate(gpa, &ir_mir.vfunc);
            defer alloc.deinit(gpa);
        }
    }

    // Scalar `mul_safe` overflow check (both signed and unsigned, 32-bit and 64-bit).
    {
        var f = Func.init("a64_umul64_safe", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb = try f.addBlock(gpa);
        const a = try f.addBlockParam(gpa, bb, .i64);
        const b = try f.addBlockParam(gpa, bb, .i64);
        const p = try f.appendInst(gpa, bb, .mul, .i64, .{ .bin = .{ .a = a, .b = b } });
        const hi = try f.appendInst(gpa, bb, .mul_hi_u, .i64, .{ .bin = .{ .a = a, .b = b } });
        const z = try f.addIconst(gpa, bb, .i64, 0);
        const ovf = try f.appendInst(gpa, bb, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = hi, .b = z } });
        const trap_bb = try f.addBlock(gpa);
        const ok_bb = try f.addBlock(gpa);
        _ = try f.addBrIf(gpa, bb, ovf, trap_bb, &.{}, ok_bb, &.{});
        _ = try f.appendInst(gpa, trap_bb, .trap, .void, .{ .none = {} });
        _ = try f.addRet(gpa, ok_bb, &.{p});
        try verify_mod.verify(gpa, &f);

        try testing.expect(eval_mod.EvalResult.eql(.{ .ok = 42 }, eval_mod.evalSsaFunc(&f, &.{ 6, 7 })));
        try testing.expect(eval_mod.evalSsaFunc(&f, &.{ std.math.maxInt(u64), 2 }) == .trapped);
    }
    {
        var f = Func.init("a64_smul64_safe", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb = try f.addBlock(gpa);
        const a = try f.addBlockParam(gpa, bb, .i64);
        const b = try f.addBlockParam(gpa, bb, .i64);
        const p = try f.appendInst(gpa, bb, .mul, .i64, .{ .bin = .{ .a = a, .b = b } });
        const hi = try f.appendInst(gpa, bb, .mul_hi_s, .i64, .{ .bin = .{ .a = a, .b = b } });
        const c63 = try f.addIconst(gpa, bb, .i64, 63);
        const exp = try f.appendInst(gpa, bb, .shr_s, .i64, .{ .bin = .{ .a = p, .b = c63 } });
        const ovf = try f.appendInst(gpa, bb, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = hi, .b = exp } });
        const trap_bb = try f.addBlock(gpa);
        const ok_bb = try f.addBlock(gpa);
        _ = try f.addBrIf(gpa, bb, ovf, trap_bb, &.{}, ok_bb, &.{});
        _ = try f.appendInst(gpa, trap_bb, .trap, .void, .{ .none = {} });
        _ = try f.addRet(gpa, ok_bb, &.{p});
        try verify_mod.verify(gpa, &f);

        try testing.expect(eval_mod.EvalResult.eql(.{ .ok = @bitCast(@as(i64, -42)) }, eval_mod.evalSsaFunc(&f, &.{ @bitCast(@as(i64, -6)), 7 })));
        try testing.expect(eval_mod.evalSsaFunc(&f, &.{ std.math.maxInt(i64), 2 }) == .trapped);
    }
}

test "aarch64 atomic_cmpxchg IR verify and isel" {
    const gpa = testing.allocator;
    const t64: TargetConfig = .{ .ptr_bits = 64 };

    const sizes = [_]ir.ScalarType{ .i8, .i16, .i32, .i64 };
    const weak_flags = [_]bool{ false, true };
    for (sizes) |sty| {
        for (weak_flags) |is_weak| {
            var f = Func.init("a64_atomic_cmpxchg_op", t64);
            defer f.deinit(gpa);
            try f.addRetType(gpa, sty);
            const bb = try f.addBlock(gpa);
            const ptr = try f.addBlockParam(gpa, bb, .ptr);
            const expected = try f.addBlockParam(gpa, bb, sty);
            const new_val = try f.addBlockParam(gpa, bb, sty);
            var flags = ir.MemFlags.fromAlign(sty.byteSize(t64));
            flags.is_atomic = true;
            const old = try f.appendInst(gpa, bb, .atomic_cmpxchg, sty, .{
                .atomic_cmpxchg = .{
                    .is_weak = is_weak,
                    .flags = flags,
                    .ptr = ptr,
                    .expected = expected,
                    .new_val = new_val,
                },
            });
            _ = try f.addRet(gpa, bb, &.{old});
            try verify_mod.verify(gpa, &f);

            var cfg = try Cfg.compute(gpa, &f);
            defer cfg.deinit(gpa);
            var ir_mir = try a64_isel.select(gpa, &f, &cfg, .{});
            defer ir_mir.deinit(gpa);
            var alloc = try regalloc.allocate(gpa, &ir_mir.vfunc);
            defer alloc.deinit(gpa);
        }
    }

    // Reject under-aligned atomic_cmpxchg in verify.
    {
        var f = Func.init("a64_atomic_cmpxchg_unaligned", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i32);
        const bb = try f.addBlock(gpa);
        const ptr = try f.addBlockParam(gpa, bb, .ptr);
        const expected = try f.addBlockParam(gpa, bb, .i32);
        const new_val = try f.addBlockParam(gpa, bb, .i32);
        var flags = ir.MemFlags.fromAlign(2);
        flags.is_atomic = true;
        const old = try f.appendInst(gpa, bb, .atomic_cmpxchg, .i32, .{
            .atomic_cmpxchg = .{
                .is_weak = false,
                .flags = flags,
                .ptr = ptr,
                .expected = expected,
                .new_val = new_val,
            },
        });
        _ = try f.addRet(gpa, bb, &.{old});
        try testing.expectError(error.TypeMismatch, verify_mod.verify(gpa, &f));
    }

    // Reject non-atomic flag on atomic_cmpxchg in verify.
    {
        var f = Func.init("a64_atomic_cmpxchg_nonatomic", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i32);
        const bb = try f.addBlock(gpa);
        const ptr = try f.addBlockParam(gpa, bb, .ptr);
        const expected = try f.addBlockParam(gpa, bb, .i32);
        const new_val = try f.addBlockParam(gpa, bb, .i32);
        const flags = ir.MemFlags.fromAlign(4);
        const old = try f.appendInst(gpa, bb, .atomic_cmpxchg, .i32, .{
            .atomic_cmpxchg = .{
                .is_weak = true,
                .flags = flags,
                .ptr = ptr,
                .expected = expected,
                .new_val = new_val,
            },
        });
        _ = try f.addRet(gpa, bb, &.{old});
        try testing.expectError(error.TypeMismatch, verify_mod.verify(gpa, &f));
    }

    // Verify func_cache key distinguishes `is_weak` and operands cleanly.
    {
        var f1 = Func.init("a64_cmpxchg_key", t64);
        defer f1.deinit(gpa);
        try f1.addRetType(gpa, .i32);
        const bb1 = try f1.addBlock(gpa);
        const p1 = try f1.addBlockParam(gpa, bb1, .ptr);
        const e1 = try f1.addBlockParam(gpa, bb1, .i32);
        const n1 = try f1.addBlockParam(gpa, bb1, .i32);
        var fl = ir.MemFlags.fromAlign(4);
        fl.is_atomic = true;
        const o1 = try f1.appendInst(gpa, bb1, .atomic_cmpxchg, .i32, .{
            .atomic_cmpxchg = .{ .is_weak = false, .flags = fl, .ptr = p1, .expected = e1, .new_val = n1 },
        });
        _ = try f1.addRet(gpa, bb1, &.{o1});

        var f2 = Func.init("a64_cmpxchg_key", t64);
        defer f2.deinit(gpa);
        try f2.addRetType(gpa, .i32);
        const bb2 = try f2.addBlock(gpa);
        const p2 = try f2.addBlockParam(gpa, bb2, .ptr);
        const e2 = try f2.addBlockParam(gpa, bb2, .i32);
        const n2 = try f2.addBlockParam(gpa, bb2, .i32);
        const o2 = try f2.appendInst(gpa, bb2, .atomic_cmpxchg, .i32, .{
            .atomic_cmpxchg = .{ .is_weak = true, .flags = fl, .ptr = p2, .expected = e2, .new_val = n2 },
        });
        _ = try f2.addRet(gpa, bb2, &.{o2});

        const cfg = defaultTestCacheConfig();
        var k1 = try func_cache.computeKey(gpa, &f1, cfg);
        defer k1.deinit(gpa);
        var k2 = try func_cache.computeKey(gpa, &f2, cfg);
        defer k2.deinit(gpa);
        try testing.expect(!std.mem.eql(u8, &k1.digest, &k2.digest));
    }
}

test "div_floor, div_ceil, mod scalar and i96/i128 const-u32 lowering semantics" {
    const gpa = testing.allocator;
    const t64: TargetConfig = .{ .ptr_bits = 64 };

    // Scalar i64: div_floor, div_ceil, mod across signs, exact multiples, MIN_INT / -1, and / 0.
    const ScalarCase = struct { a: i64, b: i64 };
    const cases_i64 = [_]ScalarCase{
        .{ .a = 0, .b = 3 },
        .{ .a = 0, .b = -3 },
        .{ .a = 7, .b = 3 },
        .{ .a = 6, .b = 3 },
        .{ .a = -7, .b = 3 },
        .{ .a = -6, .b = 3 },
        .{ .a = 7, .b = -3 },
        .{ .a = 6, .b = -3 },
        .{ .a = -7, .b = -3 },
        .{ .a = -6, .b = -3 },
        .{ .a = std.math.minInt(i64), .b = 2 },
        .{ .a = std.math.minInt(i64), .b = 3 },
        .{ .a = std.math.minInt(i64), .b = -2 },
        .{ .a = std.math.minInt(i64), .b = -3 },
        .{ .a = std.math.maxInt(i64), .b = 2 },
        .{ .a = std.math.maxInt(i64), .b = -2 },
        .{ .a = std.math.minInt(i64), .b = 1 },
        .{ .a = std.math.maxInt(i64), .b = -1 },
    };
    const signed_kinds = [_]ir.DivModKind{ .floor, .ceil, .mod };
    for (signed_kinds) |kind| {
        var f = Func.init("scalar_sdiv_mod", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb = try f.addBlock(gpa);
        const a = try f.addBlockParam(gpa, bb, .i64);
        const b = try f.addBlockParam(gpa, bb, .i64);
        const res = try f.emitScalarDivMod(gpa, bb, .i64, true, kind, a, b);
        _ = try f.addRet(gpa, bb, &.{res});
        try verify_mod.verify(gpa, &f);

        for (cases_i64) |c| {
            const expected: i64 = switch (kind) {
                .floor => @divFloor(c.a, c.b),
                .ceil => @divCeil(c.a, c.b),
                .mod => @mod(c.a, c.b),
                else => unreachable,
            };
            const got = eval_mod.evalSsaFunc(&f, &.{ @bitCast(c.a), @bitCast(c.b) });
            try testing.expect(eval_mod.EvalResult.eql(.{ .ok = @bitCast(expected) }, got));
        }
        // Traps on / 0 and MIN_INT / -1.
        try testing.expect(eval_mod.evalSsaFunc(&f, &.{ 7, 0 }) == .trapped);
        try testing.expect(eval_mod.evalSsaFunc(&f, &.{ @bitCast(@as(i64, std.math.minInt(i64))), @bitCast(@as(i64, -1)) }) == .trapped);

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var ir_mir = try a64_isel.select(gpa, &f, &cfg, .{});
        defer ir_mir.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &ir_mir.vfunc);
        defer alloc.deinit(gpa);
    }

    // Scalar i8/u8 edge cases (including MIN_I8 / -1 and unsigned ceil of odd values).
    {
        var f = Func.init("scalar_i8_div_floor", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i8);
        const bb = try f.addBlock(gpa);
        const a = try f.addBlockParam(gpa, bb, .i8);
        const b = try f.addBlockParam(gpa, bb, .i8);
        const res = try f.emitScalarDivMod(gpa, bb, .i8, true, .floor, a, b);
        _ = try f.addRet(gpa, bb, &.{res});
        try verify_mod.verify(gpa, &f);

        const got_neg = eval_mod.evalSsaFunc(&f, &.{ @as(u8, @bitCast(@as(i8, -127))), 3 });
        try testing.expect(eval_mod.EvalResult.eql(.{ .ok = @as(u8, @bitCast(@as(i8, -43))) }, got_neg));
        const got_min = eval_mod.evalSsaFunc(&f, &.{ @as(u8, @bitCast(@as(i8, -128))), 3 });
        try testing.expect(eval_mod.EvalResult.eql(.{ .ok = @as(u8, @bitCast(@as(i8, -43))) }, got_min));
        try testing.expect(eval_mod.evalSsaFunc(&f, &.{ @as(u8, @bitCast(@as(i8, -128))), @as(u8, @bitCast(@as(i8, -1))) }) == .trapped);
        try testing.expect(eval_mod.evalSsaFunc(&f, &.{ 5, 0 }) == .trapped);
    }
    {
        var f = Func.init("scalar_u8_div_ceil", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i8);
        const bb = try f.addBlock(gpa);
        const a = try f.addBlockParam(gpa, bb, .i8);
        const b = try f.addBlockParam(gpa, bb, .i8);
        const res = try f.emitScalarDivMod(gpa, bb, .i8, false, .ceil, a, b);
        _ = try f.addRet(gpa, bb, &.{res});
        try verify_mod.verify(gpa, &f);

        try testing.expect(eval_mod.EvalResult.eql(.{ .ok = 0 }, eval_mod.evalSsaFunc(&f, &.{ 0, 5 })));
        try testing.expect(eval_mod.EvalResult.eql(.{ .ok = 128 }, eval_mod.evalSsaFunc(&f, &.{ 255, 2 })));
        try testing.expect(eval_mod.EvalResult.eql(.{ .ok = 51 }, eval_mod.evalSsaFunc(&f, &.{ 255, 5 })));
        try testing.expect(eval_mod.evalSsaFunc(&f, &.{ 5, 0 }) == .trapped);
    }

    // i96 & i128 div_floor / mod / div_ceil / div_trunc / rem by positive u32 constant (1_000_000_000).
    const ns_per_s: u32 = 1_000_000_000;
    const cases_i96 = [_]i96{
        0,
        1,
        ns_per_s - 1,
        ns_per_s,
        ns_per_s + 1,
        -1,
        -(@as(i96, ns_per_s) - 1),
        -@as(i96, ns_per_s),
        -(@as(i96, ns_per_s) + 1),
        (@as(i96, 1) << 64),
        -(@as(i96, 1) << 64),
        (@as(i96, 1) << 64) + 1,
        -(@as(i96, 1) << 64) - 1,
        std.math.minInt(i96),
        std.math.maxInt(i96),
    };
    const all_kinds = [_]ir.DivModKind{ .trunc, .floor, .ceil, .rem, .mod };
    for (all_kinds) |kind| {
        var f = Func.init("i96_divmod_ns", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb = try f.addBlock(gpa);
        const a_lo = try f.addBlockParam(gpa, bb, .i64);
        const a_hi = try f.addBlockParam(gpa, bb, .i64);
        const want_hi = try f.addBlockParam(gpa, bb, .i1);
        const out = try f.emitPairDivModConstU32(gpa, bb, a_lo, a_hi, 96, true, kind, ns_per_s);
        const sel = try f.appendInst(gpa, bb, .select, .i64, .{ .select = .{ .cond = want_hi, .t = out.hi, .f = out.lo } });
        _ = try f.addRet(gpa, bb, &.{sel});
        try verify_mod.verify(gpa, &f);

        for (cases_i96) |v| {
            const exp: i96 = switch (kind) {
                .trunc => @divTrunc(v, ns_per_s),
                .floor => @divFloor(v, ns_per_s),
                .ceil => @divCeil(v, ns_per_s),
                .rem => @rem(v, ns_per_s),
                .mod => @mod(v, ns_per_s),
            };
            const v128: u128 = @bitCast(@as(i128, v));
            const exp128: u128 = @bitCast(@as(i128, exp));
            const v_lo: u64 = @truncate(v128);
            const v_hi: u64 = @truncate(v128 >> 64);
            const e_lo: u64 = @truncate(exp128);
            const e_hi: u64 = @truncate(exp128 >> 64);
            try testing.expect(eval_mod.EvalResult.eql(.{ .ok = e_lo }, eval_mod.evalSsaFunc(&f, &.{ v_lo, v_hi, 0 })));
            try testing.expect(eval_mod.EvalResult.eql(.{ .ok = e_hi }, eval_mod.evalSsaFunc(&f, &.{ v_lo, v_hi, 1 })));
        }

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var ir_mir = try a64_isel.select(gpa, &f, &cfg, .{});
        defer ir_mir.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &ir_mir.vfunc);
        defer alloc.deinit(gpa);
    }

    // i128 MIN/MAX with d = 1_000_000_000 and d = 1.
    const cases_i128 = [_]i128{
        0,
        -1,
        -(@as(i128, ns_per_s) + 1),
        std.math.minInt(i128),
        std.math.maxInt(i128),
    };
    for ([_]u32{ 1, ns_per_s }) |d| {
        for ([_]ir.DivModKind{ .floor, .mod, .ceil }) |kind| {
            var f = Func.init("i128_divmod_const", t64);
            defer f.deinit(gpa);
            try f.addRetType(gpa, .i64);
            const bb = try f.addBlock(gpa);
            const a_lo = try f.addBlockParam(gpa, bb, .i64);
            const a_hi = try f.addBlockParam(gpa, bb, .i64);
            const want_hi = try f.addBlockParam(gpa, bb, .i1);
            const out = try f.emitPairDivModConstU32(gpa, bb, a_lo, a_hi, 128, true, kind, d);
            const sel = try f.appendInst(gpa, bb, .select, .i64, .{ .select = .{ .cond = want_hi, .t = out.hi, .f = out.lo } });
            _ = try f.addRet(gpa, bb, &.{sel});
            try verify_mod.verify(gpa, &f);

            for (cases_i128) |v| {
                const exp: i128 = switch (kind) {
                    .floor => @divFloor(v, d),
                    .mod => @mod(v, d),
                    .ceil => @divCeil(v, d),
                    else => unreachable,
                };
                const v128: u128 = @bitCast(v);
                const exp128: u128 = @bitCast(exp);
                try testing.expect(eval_mod.EvalResult.eql(.{ .ok = @truncate(exp128) }, eval_mod.evalSsaFunc(&f, &.{ @truncate(v128), @truncate(v128 >> 64), 0 })));
                try testing.expect(eval_mod.EvalResult.eql(.{ .ok = @truncate(exp128 >> 64) }, eval_mod.evalSsaFunc(&f, &.{ @truncate(v128), @truncate(v128 >> 64), 1 })));
            }
        }
    }

    // u128 MAX div_ceil / floor / mod by 1_000_000_000.
    for ([_]ir.DivModKind{ .floor, .ceil, .mod }) |kind| {
        var f = Func.init("u128_divmod_const", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb = try f.addBlock(gpa);
        const a_lo = try f.addBlockParam(gpa, bb, .i64);
        const a_hi = try f.addBlockParam(gpa, bb, .i64);
        const want_hi = try f.addBlockParam(gpa, bb, .i1);
        const out = try f.emitPairDivModConstU32(gpa, bb, a_lo, a_hi, 128, false, kind, ns_per_s);
        const sel = try f.appendInst(gpa, bb, .select, .i64, .{ .select = .{ .cond = want_hi, .t = out.hi, .f = out.lo } });
        _ = try f.addRet(gpa, bb, &.{sel});
        try verify_mod.verify(gpa, &f);

        const u_max: u128 = std.math.maxInt(u128);
        const exp: u128 = switch (kind) {
            .floor => u_max / ns_per_s,
            .ceil => std.math.divCeil(u128, u_max, ns_per_s) catch unreachable,
            .mod => u_max % ns_per_s,
            else => unreachable,
        };
        try testing.expect(eval_mod.EvalResult.eql(.{ .ok = @truncate(exp) }, eval_mod.evalSsaFunc(&f, &.{ @truncate(u_max), @truncate(u_max >> 64), 0 })));
        try testing.expect(eval_mod.EvalResult.eql(.{ .ok = @truncate(exp >> 64) }, eval_mod.evalSsaFunc(&f, &.{ @truncate(u_max), @truncate(u_max >> 64), 1 })));
    }
}

test "aarch64 emitPairSafeMul for u96, i96, u128, i128" {
    const gpa = testing.allocator;
    const t64: TargetConfig = .{ .ptr_bits = 64, .endian = .little };

    // Helper: builds a function taking (a_lo, a_hi, b_lo, b_hi, sel) where
    // sel == 0 -> res.lo, sel == 1 -> res.hi, sel == 2 -> zext(ovf).
    const buildFn = struct {
        fn build(alloc: std.mem.Allocator, target: TargetConfig, bits: u16, signed: bool) !Func {
            var f = Func.init("pair_safe_mul", target);
            errdefer f.deinit(alloc);
            try f.addRetType(alloc, .i64);
            const bb = try f.addBlock(alloc);
            const a_lo = try f.addBlockParam(alloc, bb, .i64);
            const a_hi = try f.addBlockParam(alloc, bb, .i64);
            const b_lo = try f.addBlockParam(alloc, bb, .i64);
            const b_hi = try f.addBlockParam(alloc, bb, .i64);
            const sel = try f.addBlockParam(alloc, bb, .i64);
            const res = try f.emitPairSafeMul(alloc, bb, a_lo, a_hi, b_lo, b_hi, bits, signed);
            const ovf64 = try f.appendInst(alloc, bb, .zext, .i64, .{ .un = .{ .a = res.ovf } });
            const c0 = try f.addIconst(alloc, bb, .i64, 0);
            const c1 = try f.addIconst(alloc, bb, .i64, 1);
            const is0 = try f.appendInst(alloc, bb, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = sel, .b = c0 } });
            const is1 = try f.appendInst(alloc, bb, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = sel, .b = c1 } });
            const hi_or_ovf = try f.appendInst(alloc, bb, .select, .i64, .{ .select = .{ .cond = is1, .t = res.hi, .f = ovf64 } });
            const out = try f.appendInst(alloc, bb, .select, .i64, .{ .select = .{ .cond = is0, .t = res.lo, .f = hi_or_ovf } });
            _ = try f.addRet(alloc, bb, &.{out});
            try verify_mod.verify(alloc, &f);
            return f;
        }
    }.build;

    // Unsigned u96 and u128 cases.
    inline for (.{ u96, u128 }) |T| {
        const bits: u16 = @bitSizeOf(T);
        var f = try buildFn(gpa, t64, bits, false);
        defer f.deinit(gpa);

        const max_v: T = std.math.maxInt(T);
        const half_lo: T = @as(T, 1) << (bits / 2);
        const cases = [_][2]T{
            .{ 0, 0 },
            .{ 0, max_v },
            .{ max_v, 0 },
            .{ 1, max_v },
            .{ max_v, 1 },
            .{ max_v, 2 }, // overflow
            .{ max_v, max_v }, // overflow
            .{ half_lo, half_lo - 1 }, // exact max? 2^half * (2^half - 1) = 2^bits - 2^half (fits!)
            .{ half_lo, half_lo }, // 2^bits (overflow by 1!)
            .{ (@as(T, 1) << 64) - 1, (@as(T, 1) << 31) }, // cross-term boundary
            .{ (@as(T, 1) << 64), (@as(T, 1) << (bits - 64)) - 1 }, // exact fit with a_hi != 0, b_hi != 0
            .{ (@as(T, 1) << 64), (@as(T, 1) << (bits - 64)) }, // overflow with a_hi != 0, b_hi != 0
            .{ 1_000_000_000, 123_456_789_012_345 },
        };
        for (cases) |pair| {
            const a = pair[0];
            const b = pair[1];
            const a128: u128 = a;
            const b128: u128 = b;
            const a_lo: u64 = @truncate(a128);
            const a_hi: u64 = @truncate(a128 >> 64);
            const b_lo: u64 = @truncate(b128);
            const b_hi: u64 = @truncate(b128 >> 64);
            const ovf_res = @mulWithOverflow(a, b);
            const exp_ovf: u64 = ovf_res[1];
            try testing.expect(eval_mod.EvalResult.eql(.{ .ok = exp_ovf }, eval_mod.evalSsaFunc(&f, &.{ a_lo, a_hi, b_lo, b_hi, 2 })));
            if (exp_ovf == 0) {
                const exp128: u128 = ovf_res[0];
                try testing.expect(eval_mod.EvalResult.eql(.{ .ok = @truncate(exp128) }, eval_mod.evalSsaFunc(&f, &.{ a_lo, a_hi, b_lo, b_hi, 0 })));
                try testing.expect(eval_mod.EvalResult.eql(.{ .ok = @truncate(exp128 >> 64) }, eval_mod.evalSsaFunc(&f, &.{ a_lo, a_hi, b_lo, b_hi, 1 })));
            }
        }

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var ir_mir = try a64_isel.select(gpa, &f, &cfg, .{});
        defer ir_mir.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &ir_mir.vfunc);
        defer alloc.deinit(gpa);
    }

    // Signed i96 and i128 cases.
    inline for (.{ i96, i128 }) |T| {
        const bits: u16 = @bitSizeOf(T);
        var f = try buildFn(gpa, t64, bits, true);
        defer f.deinit(gpa);

        const min_v: T = std.math.minInt(T);
        const max_v: T = std.math.maxInt(T);
        const neg_one_shift: T = -(@as(T, 1) << (bits - 2));
        const cases = [_][2]T{
            .{ 0, 0 },
            .{ 0, min_v },
            .{ min_v, 0 },
            .{ 0, max_v },
            .{ 1, min_v },
            .{ min_v, 1 },
            .{ -1, min_v }, // overflow: -MIN_INT
            .{ min_v, -1 }, // overflow: -MIN_INT
            .{ 1, max_v },
            .{ -1, max_v }, // -MAX_INT (fits!)
            .{ max_v, 2 }, // overflow
            .{ max_v, -2 }, // overflow (-2^bits + 2)
            .{ min_v, 2 }, // overflow
            .{ min_v, -2 }, // overflow
            .{ min_v, min_v }, // overflow
            .{ max_v, max_v }, // overflow
            .{ neg_one_shift, 4 }, // exactly MIN_INT (fits!)
            .{ neg_one_shift, -4 }, // exactly -MIN_INT (overflow!)
            .{ (@as(T, 1) << (bits - 2)) - 1, 2 }, // 2^(bits-1) - 2 (fits!)
            .{ (@as(T, 1) << 64), -1 },
            .{ -(@as(T, 1) << 64), -(@as(T, 1) << (bits - 66)) }, // negative * negative fits
            .{ -(@as(T, 1) << 64), (@as(T, 1) << (bits - 65)) }, // exact MIN_INT!
            .{ -(@as(T, 1) << 64) - 1, (@as(T, 1) << (bits - 65)) }, // overflow just past MIN_INT
            .{ -1_000_000_000, 123_456_789_012_345 },
            .{ -1_000_000_000, -123_456_789_012_345 },
        };
        for (cases) |pair| {
            const a = pair[0];
            const b = pair[1];
            const a128: u128 = @bitCast(@as(i128, a));
            const b128: u128 = @bitCast(@as(i128, b));
            const a_lo: u64 = @truncate(a128);
            const a_hi: u64 = @truncate(a128 >> 64);
            const b_lo: u64 = @truncate(b128);
            const b_hi: u64 = @truncate(b128 >> 64);
            const ovf_res = @mulWithOverflow(a, b);
            const exp_ovf: u64 = ovf_res[1];
            try testing.expect(eval_mod.EvalResult.eql(.{ .ok = exp_ovf }, eval_mod.evalSsaFunc(&f, &.{ a_lo, a_hi, b_lo, b_hi, 2 })));
            if (exp_ovf == 0) {
                const exp128: u128 = @bitCast(@as(i128, ovf_res[0]));
                try testing.expect(eval_mod.EvalResult.eql(.{ .ok = @truncate(exp128) }, eval_mod.evalSsaFunc(&f, &.{ a_lo, a_hi, b_lo, b_hi, 0 })));
                try testing.expect(eval_mod.EvalResult.eql(.{ .ok = @truncate(exp128 >> 64) }, eval_mod.evalSsaFunc(&f, &.{ a_lo, a_hi, b_lo, b_hi, 1 })));
            }
        }

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var ir_mir = try a64_isel.select(gpa, &f, &cfg, .{});
        defer ir_mir.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &ir_mir.vfunc);
        defer alloc.deinit(gpa);
    }
}

test "Phase 10: ret_addr verifies, passes optimizer passes, and selects on AArch64" {
    const gpa = testing.allocator;

    var f = Func.init("p10_ret_addr", .{});
    defer f.deinit(gpa);
    try f.addRetType(gpa, .ptr);

    const bb0 = try f.addBlock(gpa);
    const ra = try f.appendInst(gpa, bb0, .ret_addr, .ptr, .{ .none = {} });
    _ = try f.addRet(gpa, bb0, &.{ra});

    try verify_mod.verify(gpa, &f);

    var cfg = try Cfg.compute(gpa, &f);
    defer cfg.deinit(gpa);
    _ = try gvn.run(gpa, &f, &cfg);
    try verify_mod.verify(gpa, &f);

    var ir_mir = try a64_isel.select(gpa, &f, &cfg, .{});
    defer ir_mir.deinit(gpa);
    var alloc = try regalloc.allocate(gpa, &ir_mir.vfunc);
    defer alloc.deinit(gpa);
    try testing.expect(!ir_mir.has_calls);

    // Rejects wrong result type.
    var bad = Func.init("p10_ret_addr_bad_ty", .{});
    defer bad.deinit(gpa);
    try bad.addRetType(gpa, .i64);
    const b0 = try bad.addBlock(gpa);
    const bad_ra = try bad.appendInst(gpa, b0, .ret_addr, .i64, .{ .none = {} });
    _ = try bad.addRet(gpa, b0, &.{bad_ra});
    try testing.expectError(error.TypeMismatch, verify_mod.verify(gpa, &bad));
}

test "phase 11: aarch64 ptr atomic_rmw, atomic_cmpxchg, and atomic load/store" {
    const gpa = testing.allocator;
    const t64: TargetConfig = .{ .ptr_bits = 64, .endian = .little };

    // 1. `.ptr` `atomic_rmw` with `.xchg` verifies and selects cleanly.
    {
        var f = Func.init("p11_atomic_rmw_ptr_xchg", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .ptr);
        const bb = try f.addBlock(gpa);
        const ptr = try f.addBlockParam(gpa, bb, .ptr);
        const val = try f.addBlockParam(gpa, bb, .ptr);
        var flags = ir.MemFlags.fromAlign(8);
        flags.is_atomic = true;
        const old = try f.appendInst(gpa, bb, .atomic_rmw, .ptr, .{
            .atomic_rmw = .{ .op = .xchg, .flags = flags, .ptr = ptr, .val = val },
        });
        _ = try f.addRet(gpa, bb, &.{old});
        try verify_mod.verify(gpa, &f);

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var ir_mir = try a64_isel.select(gpa, &f, &cfg, .{});
        defer ir_mir.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &ir_mir.vfunc);
        defer alloc.deinit(gpa);
    }

    // 2. Non-`.xchg` `atomic_rmw` ops on `.ptr` must be rejected by both `verify` and `a64_isel`.
    const non_xchg_ops = [_]ir.AtomicRmwOp{
        .add, .sub, .bit_and, .bit_nand, .bit_or, .bit_xor, .max_s, .min_s, .max_u, .min_u,
    };
    for (non_xchg_ops) |op| {
        var f = Func.init("p11_atomic_rmw_ptr_bad_op", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .ptr);
        const bb = try f.addBlock(gpa);
        const ptr = try f.addBlockParam(gpa, bb, .ptr);
        const val = try f.addBlockParam(gpa, bb, .ptr);
        var flags = ir.MemFlags.fromAlign(8);
        flags.is_atomic = true;
        const old = try f.appendInst(gpa, bb, .atomic_rmw, .ptr, .{
            .atomic_rmw = .{ .op = op, .flags = flags, .ptr = ptr, .val = val },
        });
        _ = try f.addRet(gpa, bb, &.{old});
        try testing.expectError(error.TypeMismatch, verify_mod.verify(gpa, &f));

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        try testing.expectError(error.Unsupported, a64_isel.select(gpa, &f, &cfg, .{}));
    }

    // 3. `.ptr` `atomic_cmpxchg` (strong and weak) verifies and selects cleanly.
    for ([_]bool{ false, true }) |is_weak| {
        var f = Func.init("p11_atomic_cmpxchg_ptr", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .ptr);
        const bb = try f.addBlock(gpa);
        const ptr = try f.addBlockParam(gpa, bb, .ptr);
        const exp = try f.addBlockParam(gpa, bb, .ptr);
        const new_val = try f.addBlockParam(gpa, bb, .ptr);
        var flags = ir.MemFlags.fromAlign(8);
        flags.is_atomic = true;
        const old = try f.appendInst(gpa, bb, .atomic_cmpxchg, .ptr, .{
            .atomic_cmpxchg = .{
                .is_weak = is_weak,
                .flags = flags,
                .ptr = ptr,
                .expected = exp,
                .new_val = new_val,
            },
        });
        _ = try f.addRet(gpa, bb, &.{old});
        try verify_mod.verify(gpa, &f);

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var ir_mir = try a64_isel.select(gpa, &f, &cfg, .{});
        defer ir_mir.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &ir_mir.vfunc);
        defer alloc.deinit(gpa);
    }

    // 4. `.ptr` atomic `load` and `store` (8B-aligned) verify and select cleanly; under-aligned fails isel.
    {
        var f = Func.init("p11_atomic_ldst_ptr", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .ptr);
        const bb = try f.addBlock(gpa);
        const ptr = try f.addBlockParam(gpa, bb, .ptr);
        const val = try f.addBlockParam(gpa, bb, .ptr);
        var flags = ir.MemFlags.fromAlign(8);
        flags.is_atomic = true;
        _ = try f.appendInst(gpa, bb, .store, .void, .{
            .store = .{ .ptr = ptr, .val = val, .off = 0, .flags = flags },
        });
        const loaded = try f.appendInst(gpa, bb, .load, .ptr, .{
            .load = .{ .ptr = ptr, .off = 0, .flags = flags },
        });
        _ = try f.addRet(gpa, bb, &.{loaded});
        try verify_mod.verify(gpa, &f);

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var ir_mir = try a64_isel.select(gpa, &f, &cfg, .{});
        defer ir_mir.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &ir_mir.vfunc);
        defer alloc.deinit(gpa);
    }
    {
        var f = Func.init("p11_atomic_load_ptr_unaligned", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .ptr);
        const bb = try f.addBlock(gpa);
        const ptr = try f.addBlockParam(gpa, bb, .ptr);
        var flags = ir.MemFlags.fromAlign(4);
        flags.is_atomic = true;
        const loaded = try f.appendInst(gpa, bb, .load, .ptr, .{
            .load = .{ .ptr = ptr, .off = 0, .flags = flags },
        });
        _ = try f.addRet(gpa, bb, &.{loaded});
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        try testing.expectError(error.Unsupported, a64_isel.select(gpa, &f, &cfg, .{}));
    }
    {
        var f = Func.init("p11_atomic_store_ptr_unaligned", t64);
        defer f.deinit(gpa);
        const bb = try f.addBlock(gpa);
        const ptr = try f.addBlockParam(gpa, bb, .ptr);
        const val = try f.addBlockParam(gpa, bb, .ptr);
        var flags = ir.MemFlags.fromAlign(4);
        flags.is_atomic = true;
        _ = try f.appendInst(gpa, bb, .store, .void, .{
            .store = .{ .ptr = ptr, .val = val, .off = 0, .flags = flags },
        });
        _ = try f.addRet(gpa, bb, &.{});
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        try testing.expectError(error.Unsupported, a64_isel.select(gpa, &f, &cfg, .{}));
    }
}

test "Phase 12 AArch64: atomic i1 load via i8+trunc, sym_addr nav, and Darwin vararg stack slot" {
    const gpa = testing.allocator;
    const t64: ir.TargetConfig = .{ .ptr_bits = 64, .endian = .little };

    // 1. Atomic `i1` load lowers as atomic `.i8` load followed by `.trunc` to `.i1`.
    {
        var f = Func.init("p12_atomic_load_i1", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i1);
        const bb = try f.addBlock(gpa);
        const ptr = try f.addBlockParam(gpa, bb, .ptr);
        var flags = ir.MemFlags.fromAlign(1);
        flags.is_atomic = true;
        const ld = try f.appendInst(gpa, bb, .load, .i8, .{
            .load = .{ .ptr = ptr, .off = 0, .flags = flags },
        });
        const tr = try f.appendInst(gpa, bb, .trunc, .i1, .{
            .un = .{ .a = ld },
        });
        _ = try f.addRet(gpa, bb, &.{tr});
        try verify_mod.verify(gpa, &f);

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var ir_mir = try a64_isel.select(gpa, &f, &cfg, .{});
        defer ir_mir.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &ir_mir.vfunc);
        defer alloc.deinit(gpa);
    }

    // 2. `.sym_addr` with `.kind = .nav` (used by `.runtime_nav_ptr`).
    {
        var f = Func.init("p12_runtime_nav_ptr", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .ptr);
        const bb = try f.addBlock(gpa);
        const addr = try f.appendInst(gpa, bb, .sym_addr, .ptr, .{
            .sym = .{ .kind = .nav, .id = 7 },
        });
        _ = try f.addRet(gpa, bb, &.{addr});
        try verify_mod.verify(gpa, &f);

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var ir_mir = try a64_isel.select(gpa, &f, &cfg, .{});
        defer ir_mir.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &ir_mir.vfunc);
        defer alloc.deinit(gpa);
    }

    // 3. Darwin AArch64 vararg call places variadic args in 8-byte aligned 8-byte stack slots,
    //    extending 32-bit `i32`/`u32` and odd-width `u24` (masked) to full `.i64` before storing.
    {
        var f = Func.init("p12_darwin_vararg_call", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i32);
        const bb = try f.addBlock(gpa);
        const fd = try f.addBlockParam(gpa, bb, .i32);
        const cmd = try f.addBlockParam(gpa, bb, .i32);
        const arg_s32 = try f.addBlockParam(gpa, bb, .i32);
        const arg_u32 = try f.addBlockParam(gpa, bb, .i32);
        const arg_u24 = try f.addBlockParam(gpa, bb, .i32);
        const arg_u64 = try f.addBlockParam(gpa, bb, .i64);

        const slot0 = try f.appendInst(gpa, bb, .call_arg_addr, .ptr, .{ .param_index = 0 });
        const ext_s32 = try f.appendInst(gpa, bb, .sext, .i64, .{ .un = .{ .a = arg_s32 } });
        _ = try f.appendInst(gpa, bb, .store, .void, .{
            .store = .{ .ptr = slot0, .val = ext_s32, .off = 0, .flags = ir.MemFlags.fromAlign(8) },
        });

        const slot1 = try f.appendInst(gpa, bb, .call_arg_addr, .ptr, .{ .param_index = 8 });
        const ext_u32 = try f.appendInst(gpa, bb, .zext, .i64, .{ .un = .{ .a = arg_u32 } });
        _ = try f.appendInst(gpa, bb, .store, .void, .{
            .store = .{ .ptr = slot1, .val = ext_u32, .off = 0, .flags = ir.MemFlags.fromAlign(8) },
        });

        const slot2 = try f.appendInst(gpa, bb, .call_arg_addr, .ptr, .{ .param_index = 16 });
        const mask24 = try f.addIconst(gpa, bb, .i32, 0x00ff_ffff);
        const masked_u24 = try f.appendInst(gpa, bb, .bit_and, .i32, .{ .bin = .{ .a = arg_u24, .b = mask24 } });
        const ext_u24 = try f.appendInst(gpa, bb, .zext, .i64, .{ .un = .{ .a = masked_u24 } });
        _ = try f.appendInst(gpa, bb, .store, .void, .{
            .store = .{ .ptr = slot2, .val = ext_u24, .off = 0, .flags = ir.MemFlags.fromAlign(8) },
        });

        const slot3 = try f.appendInst(gpa, bb, .call_arg_addr, .ptr, .{ .param_index = 24 });
        _ = try f.appendInst(gpa, bb, .store, .void, .{
            .store = .{ .ptr = slot3, .val = arg_u64, .off = 0, .flags = ir.MemFlags.fromAlign(8) },
        });

        const call = try f.addCall(gpa, bb, .i32, .nav, 9, 0, &.{ fd, cmd });
        f.call_stack_bytes = 32;
        f.call_stack_align = 8;
        _ = try f.addRet(gpa, bb, &.{call});
        try verify_mod.verify(gpa, &f);

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var ir_mir = try a64_isel.select(gpa, &f, &cfg, .{});
        defer ir_mir.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &ir_mir.vfunc);
        defer alloc.deinit(gpa);
    }
}

test "Phase 13 AArch64: atomic i1 store via zext+stlrb and odd-width unsigned saturating ops" {
    const gpa = testing.allocator;
    const t64: ir.TargetConfig = .{ .ptr_bits = 64, .endian = .little };

    // 1. Atomic `i1` store lowers as `.zext` to `.i8` followed by atomic `.i8` `.store`.
    {
        var f = Func.init("p13_atomic_store_i1", t64);
        defer f.deinit(gpa);
        const bb = try f.addBlock(gpa);
        const ptr = try f.addBlockParam(gpa, bb, .ptr);
        const val = try f.addBlockParam(gpa, bb, .i1);
        var flags = ir.MemFlags.fromAlign(1);
        flags.is_atomic = true;
        const ext = try f.appendInst(gpa, bb, .zext, .i8, .{
            .un = .{ .a = val },
        });
        _ = try f.appendInst(gpa, bb, .store, .void, .{
            .store = .{ .ptr = ptr, .val = ext, .off = 0, .flags = flags },
        });
        _ = try f.addRet(gpa, bb, &.{});
        try verify_mod.verify(gpa, &f);

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var ir_mir = try a64_isel.select(gpa, &f, &cfg, .{});
        defer ir_mir.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &ir_mir.vfunc);
        defer alloc.deinit(gpa);
    }

    // 2. Odd-width unsigned `sub_sat` / `add_sat` on `u13` (held in `.i16`).
    {
        var f = Func.init("p13_sat_odd_u13", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i16);
        const bb = try f.addBlock(gpa);
        const raw_a = try f.addBlockParam(gpa, bb, .i16);
        const raw_b = try f.addBlockParam(gpa, bb, .i16);
        const mask13 = try f.addIconst(gpa, bb, .i16, 0x1fff);
        const a = try f.appendInst(gpa, bb, .bit_and, .i16, .{ .bin = .{ .a = raw_a, .b = mask13 } });
        const b = try f.appendInst(gpa, bb, .bit_and, .i16, .{ .bin = .{ .a = raw_b, .b = mask13 } });
        const d = try f.appendInst(gpa, bb, .sub, .i16, .{ .bin = .{ .a = a, .b = b } });
        const under = try f.appendInst(gpa, bb, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = a, .b = b } });
        const zero = try f.addIconst(gpa, bb, .i16, 0);
        const sub_sat = try f.appendInst(gpa, bb, .select, .i16, .{ .select = .{ .cond = under, .t = zero, .f = d } });
        const s = try f.appendInst(gpa, bb, .add, .i16, .{ .bin = .{ .a = sub_sat, .b = b } });
        const over = try f.appendInst(gpa, bb, .icmp, .i1, .{ .icmp = .{ .cond = .ugt, .a = s, .b = mask13 } });
        const add_sat = try f.appendInst(gpa, bb, .select, .i16, .{ .select = .{ .cond = over, .t = mask13, .f = s } });
        _ = try f.addRet(gpa, bb, &.{add_sat});
        try verify_mod.verify(gpa, &f);

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var ir_mir = try a64_isel.select(gpa, &f, &cfg, .{});
        defer ir_mir.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &ir_mir.vfunc);
        defer alloc.deinit(gpa);
    }

    // 3. Odd-width unsigned `mul_sat` on `u45` (held in `.i64`).
    {
        var f = Func.init("p13_mul_sat_odd_u45", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb = try f.addBlock(gpa);
        const raw_a = try f.addBlockParam(gpa, bb, .i64);
        const raw_b = try f.addBlockParam(gpa, bb, .i64);
        const mask45: u64 = (@as(u64, 1) << 45) - 1;
        const max_c = try f.addIconst(gpa, bb, .i64, mask45);
        const a = try f.appendInst(gpa, bb, .bit_and, .i64, .{ .bin = .{ .a = raw_a, .b = max_c } });
        const b = try f.appendInst(gpa, bb, .bit_and, .i64, .{ .bin = .{ .a = raw_b, .b = max_c } });
        const p = try f.appendInst(gpa, bb, .mul, .i64, .{ .bin = .{ .a = a, .b = b } });
        const hi = try f.appendInst(gpa, bb, .mul_hi_u, .i64, .{ .bin = .{ .a = a, .b = b } });
        const zero = try f.addIconst(gpa, bb, .i64, 0);
        const hi_ovf = try f.appendInst(gpa, bb, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = hi, .b = zero } });
        const lo_ovf = try f.appendInst(gpa, bb, .icmp, .i1, .{ .icmp = .{ .cond = .ugt, .a = p, .b = max_c } });
        const ovf = try f.appendInst(gpa, bb, .bit_or, .i1, .{ .bin = .{ .a = hi_ovf, .b = lo_ovf } });
        const mul_sat = try f.appendInst(gpa, bb, .select, .i64, .{ .select = .{ .cond = ovf, .t = max_c, .f = p } });
        _ = try f.addRet(gpa, bb, &.{mul_sat});
        try verify_mod.verify(gpa, &f);

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var ir_mir = try a64_isel.select(gpa, &f, &cfg, .{});
        defer ir_mir.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &ir_mir.vfunc);
        defer alloc.deinit(gpa);
    }
}

test "Phase 14 AArch64: odd-width unsigned add_safe and sub_safe (u7, u13, u45)" {
    const gpa = testing.allocator;
    const t64: ir.TargetConfig = .{ .ptr_bits = 64, .endian = .little };

    const Case = struct {
        name: []const u8,
        sty: ir.ScalarType,
        bits: u6,
        dirty_mask: u64,
    };
    const cases = [_]Case{
        .{ .name = "u7", .sty = .i8, .bits = 7, .dirty_mask = 0x80 },
        .{ .name = "u13", .sty = .i16, .bits = 13, .dirty_mask = 0xE000 },
        .{ .name = "u45", .sty = .i64, .bits = 45, .dirty_mask = 0xFFFF_E000_0000_0000 },
    };

    for (cases) |c| {
        const all_ones: u64 = (@as(u64, 1) << c.bits) - 1;

        // add_safe: mask a and b, s = a + b, ovf = s >u all_ones, br_if ovf, trap_bb, ok_bb
        {
            var f = Func.init("p14_add_safe_odd", t64);
            defer f.deinit(gpa);
            try f.addRetType(gpa, c.sty);
            const bb = try f.addBlock(gpa);
            const raw_a = try f.addBlockParam(gpa, bb, c.sty);
            const raw_b = try f.addBlockParam(gpa, bb, c.sty);
            const mask_c = try f.addIconst(gpa, bb, c.sty, all_ones);
            const a = try f.appendInst(gpa, bb, .bit_and, c.sty, .{ .bin = .{ .a = raw_a, .b = mask_c } });
            const b = try f.appendInst(gpa, bb, .bit_and, c.sty, .{ .bin = .{ .a = raw_b, .b = mask_c } });
            const s = try f.appendInst(gpa, bb, .add, c.sty, .{ .bin = .{ .a = a, .b = b } });
            const ovf = try f.appendInst(gpa, bb, .icmp, .i1, .{ .icmp = .{ .cond = .ugt, .a = s, .b = mask_c } });
            const trap_bb = try f.addBlock(gpa);
            const ok_bb = try f.addBlock(gpa);
            _ = try f.addBrIf(gpa, bb, ovf, trap_bb, &.{}, ok_bb, &.{});
            _ = try f.appendInst(gpa, trap_bb, .trap, .void, .{ .none = {} });
            _ = try f.addRet(gpa, ok_bb, &.{s});
            try verify_mod.verify(gpa, &f);

            // Exact boundary fit (clean operands)
            try testing.expect(eval_mod.EvalResult.eql(.{ .ok = all_ones }, eval_mod.evalSsaFunc(&f, &.{ all_ones - 1, 1 })));
            try testing.expect(eval_mod.EvalResult.eql(.{ .ok = all_ones }, eval_mod.evalSsaFunc(&f, &.{ all_ones, 0 })));
            // Dirty upper bits ignored
            try testing.expect(eval_mod.EvalResult.eql(.{ .ok = 5 }, eval_mod.evalSsaFunc(&f, &.{ 2 | c.dirty_mask, 3 | c.dirty_mask })));
            try testing.expect(eval_mod.EvalResult.eql(.{ .ok = all_ones }, eval_mod.evalSsaFunc(&f, &.{ (all_ones - 1) | c.dirty_mask, 1 | c.dirty_mask })));
            // Overflow traps (both clean and dirty operands)
            try testing.expect(eval_mod.evalSsaFunc(&f, &.{ all_ones, 1 }) == .trapped);
            try testing.expect(eval_mod.evalSsaFunc(&f, &.{ all_ones, all_ones }) == .trapped);
            try testing.expect(eval_mod.evalSsaFunc(&f, &.{ all_ones | c.dirty_mask, 1 | c.dirty_mask }) == .trapped);

            var cfg = try Cfg.compute(gpa, &f);
            defer cfg.deinit(gpa);
            var ir_mir = try a64_isel.select(gpa, &f, &cfg, .{});
            defer ir_mir.deinit(gpa);
            var alloc = try regalloc.allocate(gpa, &ir_mir.vfunc);
            defer alloc.deinit(gpa);
        }

        // sub_safe: mask a and b, s = a - b, ovf = a <u b, br_if ovf, trap_bb, ok_bb
        {
            var f = Func.init("p14_sub_safe_odd", t64);
            defer f.deinit(gpa);
            try f.addRetType(gpa, c.sty);
            const bb = try f.addBlock(gpa);
            const raw_a = try f.addBlockParam(gpa, bb, c.sty);
            const raw_b = try f.addBlockParam(gpa, bb, c.sty);
            const mask_c = try f.addIconst(gpa, bb, c.sty, all_ones);
            const a = try f.appendInst(gpa, bb, .bit_and, c.sty, .{ .bin = .{ .a = raw_a, .b = mask_c } });
            const b = try f.appendInst(gpa, bb, .bit_and, c.sty, .{ .bin = .{ .a = raw_b, .b = mask_c } });
            const s = try f.appendInst(gpa, bb, .sub, c.sty, .{ .bin = .{ .a = a, .b = b } });
            const ovf = try f.appendInst(gpa, bb, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = a, .b = b } });
            const trap_bb = try f.addBlock(gpa);
            const ok_bb = try f.addBlock(gpa);
            _ = try f.addBrIf(gpa, bb, ovf, trap_bb, &.{}, ok_bb, &.{});
            _ = try f.appendInst(gpa, trap_bb, .trap, .void, .{ .none = {} });
            _ = try f.addRet(gpa, ok_bb, &.{s});
            try verify_mod.verify(gpa, &f);

            // Exact boundary fit (clean operands)
            try testing.expect(eval_mod.EvalResult.eql(.{ .ok = 0 }, eval_mod.evalSsaFunc(&f, &.{ 0, 0 })));
            try testing.expect(eval_mod.EvalResult.eql(.{ .ok = 0 }, eval_mod.evalSsaFunc(&f, &.{ all_ones, all_ones })));
            try testing.expect(eval_mod.EvalResult.eql(.{ .ok = all_ones }, eval_mod.evalSsaFunc(&f, &.{ all_ones, 0 })));
            // Dirty upper bits ignored
            try testing.expect(eval_mod.EvalResult.eql(.{ .ok = 4 }, eval_mod.evalSsaFunc(&f, &.{ 7 | c.dirty_mask, 3 | c.dirty_mask })));
            try testing.expect(eval_mod.EvalResult.eql(.{ .ok = 0 }, eval_mod.evalSsaFunc(&f, &.{ 5 | c.dirty_mask, 5 })));
            // Underflow traps (both clean and dirty operands)
            try testing.expect(eval_mod.evalSsaFunc(&f, &.{ 0, 1 }) == .trapped);
            try testing.expect(eval_mod.evalSsaFunc(&f, &.{ all_ones - 1, all_ones }) == .trapped);
            try testing.expect(eval_mod.evalSsaFunc(&f, &.{ 2 | c.dirty_mask, 3 }) == .trapped);

            var cfg = try Cfg.compute(gpa, &f);
            defer cfg.deinit(gpa);
            var ir_mir = try a64_isel.select(gpa, &f, &cfg, .{});
            defer ir_mir.deinit(gpa);
            var alloc = try regalloc.allocate(gpa, &ir_mir.vfunc);
            defer alloc.deinit(gpa);
        }
    }
}

test "Phase 15 AArch64: auto pair split across x7 and stack" {
    const gpa = testing.allocator;
    const t64: ir.TargetConfig = .{ .ptr_bits = 64, .endian = .little };
    const A64Op = a64_isel.A64Op;

    const emitChunkedCopy = struct {
        fn run(
            f: *Func,
            alloc_gpa: std.mem.Allocator,
            bb: ir.BlockId,
            dst_ptr: ir.InstId,
            src_ptr: ir.InstId,
            size: u64,
            dst_align: u8,
            src_align: u8,
        ) !struct { bytes: u64, last_val: ir.InstId } {
            var off: u64 = 0;
            var last_val: ir.InstId = undefined;
            while (off < size) {
                const rem = size - off;
                const chunk: u64, const sty: ir.ScalarType = if (rem >= 8)
                    .{ 8, .i64 }
                else if (rem >= 4)
                    .{ 4, .i32 }
                else if (rem >= 2)
                    .{ 2, .i16 }
                else
                    .{ 1, .i8 };
                const off_i32: i32 = @intCast(off);
                const v = try f.appendInst(alloc_gpa, bb, .load, sty, .{
                    .load = .{ .ptr = src_ptr, .off = off_i32, .flags = ir.MemFlags.fromAlign(src_align) },
                });
                _ = try f.appendInst(alloc_gpa, bb, .store, .void, .{
                    .store = .{ .ptr = dst_ptr, .val = v, .off = off_i32, .flags = ir.MemFlags.fromAlign(dst_align) },
                });
                last_val = v;
                off += chunk;
            }
            return .{ .bytes = off, .last_val = last_val };
        }
    }.run;

    // Cover every split aggregate size 9..16 (hi_size = 1..8), including odd byte counts.
    var abi_size: u64 = 9;
    while (abi_size <= 16) : (abi_size += 1) {
        const hi_size: u64 = abi_size - 8;

        // Callee shape: x0..x6 (7 GP params), x7 (part 0, 8B),
        // arg_addr(0) (part 1, `hi_size` bytes copied strictly within `abi_size`).
        var callee = Func.init("p15_pair_split_callee", t64);
        defer callee.deinit(gpa);
        callee.abi_cc = .auto;
        try callee.addRetType(gpa, .i64);
        const bb = try callee.addBlock(gpa);
        var i: usize = 0;
        while (i < 7) : (i += 1) {
            _ = try callee.addBlockParam(gpa, bb, .i64);
        }
        const lo = try callee.addBlockParam(gpa, bb, .i64);
        const hi_ptr = try callee.appendInst(gpa, bb, .arg_addr, .ptr, .{ .param_index = 0 });
        const slot = try callee.addSlot(gpa, .{ .size = @intCast(abi_size), .alignment = 8 });
        const slot_ptr = try callee.appendInst(gpa, bb, .stack_addr, .ptr, .{ .slot_off = .{ .slot = slot, .off = 0 } });
        _ = try callee.appendInst(gpa, bb, .store, .void, .{
            .store = .{ .ptr = slot_ptr, .val = lo, .off = 0, .flags = ir.MemFlags.fromAlign(8) },
        });
        const eight = try callee.addIconst(gpa, bb, .i64, 8);
        const hi_dst = try callee.appendInst(gpa, bb, .ptr_add, .ptr, .{
            .bin = .{ .a = slot_ptr, .b = eight },
        });
        const callee_copy = try emitChunkedCopy(&callee, gpa, bb, hi_dst, hi_ptr, hi_size, 1, 1);
        try testing.expectEqual(hi_size, callee_copy.bytes);

        const ret_lo = try callee.appendInst(gpa, bb, .load, .i64, .{
            .load = .{ .ptr = slot_ptr, .off = 0, .flags = ir.MemFlags.fromAlign(8) },
        });
        const tail_sty = callee.instPtr(callee_copy.last_val).ty;
        const ret_hi = try callee.appendInst(gpa, bb, .load, tail_sty, .{
            .load = .{ .ptr = hi_dst, .off = @intCast(hi_size - (switch (tail_sty) {
                .i64 => @as(u64, 8),
                .i32 => 4,
                .i16 => 2,
                .i8 => 1,
                else => unreachable,
            })), .flags = ir.MemFlags.fromAlign(1) },
        });
        const ret_hi64 = if (tail_sty == .i64)
            ret_hi
        else
            try callee.appendInst(gpa, bb, .zext, .i64, .{ .un = .{ .a = ret_hi } });
        const sum = try callee.appendInst(gpa, bb, .add, .i64, .{ .bin = .{ .a = ret_lo, .b = ret_hi64 } });
        _ = try callee.addRet(gpa, bb, &.{sum});
        try verify_mod.verify(gpa, &callee);

        var callee_cfg = try Cfg.compute(gpa, &callee);
        defer callee_cfg.deinit(gpa);
        var callee_mir = try a64_isel.select(gpa, &callee, &callee_cfg, .{});
        defer callee_mir.deinit(gpa);
        var callee_alloc = try regalloc.allocate(gpa, &callee_mir.vfunc);
        defer callee_alloc.deinit(gpa);

        // Assert ISel + regalloc actually bind param 7 (`lo`) to x7 and incoming part 1 to offset 0.
        var saw_entry_args = false;
        var saw_arg_addr = false;
        for (callee_mir.vfunc.insts.items) |mi| {
            const op: A64Op = @fromBackingInt(@intCast(mi.arch_op));
            if (op == .entry_args) {
                saw_entry_args = true;
                try testing.expectEqual(@as(usize, 8), mi.operands.len);
                const op7 = callee_mir.vfunc.operands.items[mi.operands.start + 7];
                try testing.expect(op7.constraint == .fixed and op7.constraint.fixed == a64_target.gp.x7);
                try testing.expectEqual(a64_target.gp.x7, callee_alloc.operand_regs[mi.operands.start + 7]);
            } else if (op == .arg_addr) {
                saw_arg_addr = true;
                try testing.expectEqual(@as(u32, 0), mi.payload);
            }
        }
        try testing.expect(saw_entry_args);
        try testing.expect(saw_arg_addr);

        // Caller shape: passes x0..x6 + split part 0 in x7 + part 1 (`hi_size` bytes)
        // at `call_arg_addr(0)`.
        var caller = Func.init("p15_pair_split_caller", t64);
        defer caller.deinit(gpa);
        caller.abi_cc = .auto;
        try caller.addRetType(gpa, .i64);
        const cbb = try caller.addBlock(gpa);
        const src_slot = try caller.addSlot(gpa, .{ .size = @intCast(abi_size), .alignment = 8 });
        const src_ptr = try caller.appendInst(gpa, cbb, .stack_addr, .ptr, .{ .slot_off = .{ .slot = src_slot, .off = 0 } });
        const lo_val = try caller.appendInst(gpa, cbb, .load, .i64, .{
            .load = .{ .ptr = src_ptr, .off = 0, .flags = ir.MemFlags.fromAlign(8) },
        });
        const hi_dst_arg = try caller.appendInst(gpa, cbb, .call_arg_addr, .ptr, .{ .param_index = 0 });
        const c_eight = try caller.addIconst(gpa, cbb, .i64, 8);
        const hi_src = try caller.appendInst(gpa, cbb, .ptr_add, .ptr, .{
            .bin = .{ .a = src_ptr, .b = c_eight },
        });
        const caller_copy = try emitChunkedCopy(&caller, gpa, cbb, hi_dst_arg, hi_src, hi_size, 1, 1);
        try testing.expectEqual(hi_size, caller_copy.bytes);

        var call_args: [8]ir.InstId = undefined;
        for (0..7) |k| call_args[k] = try caller.addIconst(gpa, cbb, .i64, k);
        call_args[7] = lo_val;
        const res = try caller.addCall(gpa, cbb, .i64, .nav, 1, 0, &call_args);
        caller.call_stack_bytes = @intCast(hi_size);
        caller.call_stack_align = 8;
        _ = try caller.addRet(gpa, cbb, &.{res});
        try verify_mod.verify(gpa, &caller);

        var caller_cfg = try Cfg.compute(gpa, &caller);
        defer caller_cfg.deinit(gpa);
        var caller_mir = try a64_isel.select(gpa, &caller, &caller_cfg, .{});
        defer caller_mir.deinit(gpa);
        var caller_alloc = try regalloc.allocate(gpa, &caller_mir.vfunc);
        defer caller_alloc.deinit(gpa);

        // Assert ISel + regalloc actually pass arg 7 (`lo`) in x7 and outgoing part 1 at offset 0.
        var saw_call_arg_addr = false;
        var saw_call = false;
        for (caller_mir.vfunc.insts.items) |mi| {
            const op: A64Op = @fromBackingInt(@intCast(mi.arch_op));
            if (op == .call_arg_addr) {
                saw_call_arg_addr = true;
                try testing.expectEqual(@as(u32, 0), mi.payload);
            } else if (op == .call_direct) {
                saw_call = true;
                var fixed_x7_uses: usize = 0;
                for (0..mi.operands.len) |oi| {
                    const oper = caller_mir.vfunc.operands.items[mi.operands.start + oi];
                    if (oper.kind == .use and oper.constraint == .fixed and oper.constraint.fixed == a64_target.gp.x7) {
                        try testing.expectEqual(a64_target.gp.x7, caller_alloc.operand_regs[mi.operands.start + oi]);
                        fixed_x7_uses += 1;
                    }
                }
                try testing.expectEqual(@as(usize, 1), fixed_x7_uses);
            }
        }
        try testing.expect(saw_call_arg_addr);
        try testing.expect(saw_call);
    }
}

test "Phase 16 AArch64: memmove and slice_ty" {
    const gpa = testing.allocator;
    const t64: ir.TargetConfig = .{ .ptr_bits = 64, .endian = .little };
    const A64Op = a64_isel.A64Op;

    // 1. Variable-length `.memmove` verifies cleanly, lowers through AArch64 ISel + regalloc,
    //    and reserves x9/x10/x11 as emitter-owned loop temps.
    {
        var f = Func.init("p16_memmove_var", t64);
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const dst = try f.addBlockParam(gpa, bb0, .ptr);
        const src = try f.addBlockParam(gpa, bb0, .ptr);
        const len = try f.addBlockParam(gpa, bb0, .i64);
        _ = try f.appendInst(gpa, bb0, .memmove, .void, .{ .mem_op = .{
            .dst = dst,
            .src_or_byte = src,
            .len = len,
            .flags = ir.MemFlags.fromAlign(1),
        } });
        _ = try f.addRet(gpa, bb0, &.{});
        try verify_mod.verify(gpa, &f);

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);

        const want_clobber = a64_target.gp.x9.mask() | a64_target.gp.x10.mask() | a64_target.gp.x11.mask();
        var saw_memmove = false;
        for (isel_res.vfunc.insts.items) |mi| {
            const op: A64Op = @fromBackingInt(@intCast(mi.arch_op));
            if (op == .memmove) {
                saw_memmove = true;
                try testing.expectEqual(want_clobber, mi.clobbers_gp);
                try testing.expectEqual(@as(usize, 3), mi.operands.len);
                // Operands must never be allocated to clobbered loop temps.
                for (0..mi.operands.len) |oi| {
                    const pr = alloc.operand_regs[mi.operands.start + oi];
                    try testing.expect((want_clobber & pr.mask()) == 0);
                }
            }
        }
        try testing.expect(saw_memmove);
    }

    // 1b. Constant-length `.memmove` preserves the exact byte count imm64, reserves
    //     x9/x10/x11 as clobbers, and assigns non-aliasing operand registers.
    {
        var f = Func.init("p16_memmove_const", t64);
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const dst = try f.addBlockParam(gpa, bb0, .ptr);
        const src = try f.addBlockParam(gpa, bb0, .ptr);
        const const_len: u64 = 17;
        const len_c = try f.addIconst(gpa, bb0, .i64, const_len);
        _ = try f.appendInst(gpa, bb0, .memmove, .void, .{ .mem_op = .{
            .dst = dst,
            .src_or_byte = src,
            .len = len_c,
            .flags = ir.MemFlags.fromAlign(1),
        } });
        _ = try f.addRet(gpa, bb0, &.{});
        try verify_mod.verify(gpa, &f);

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);

        const want_clobber = a64_target.gp.x9.mask() | a64_target.gp.x10.mask() | a64_target.gp.x11.mask();
        var saw_len_imm = false;
        var saw_memmove = false;
        for (isel_res.vfunc.insts.items) |mi| {
            const op: A64Op = @fromBackingInt(@intCast(mi.arch_op));
            if (op == .mov_imm and isel_res.imms.items[mi.payload] == const_len) {
                saw_len_imm = true;
            } else if (op == .memmove) {
                saw_memmove = true;
                try testing.expectEqual(want_clobber, mi.clobbers_gp);
                try testing.expectEqual(@as(usize, 3), mi.operands.len);
                const r0 = alloc.operand_regs[mi.operands.start + 0];
                const r1 = alloc.operand_regs[mi.operands.start + 1];
                const r2 = alloc.operand_regs[mi.operands.start + 2];
                for ([_]mach.PhysReg{ r0, r1, r2 }) |pr| {
                    try testing.expect((want_clobber & pr.mask()) == 0);
                }
                // Distinct operands must not alias in regs.
                try testing.expect(r0 != r1);
                try testing.expect(r0 != r2);
                try testing.expect(r1 != r2);
            }
        }
        try testing.expect(saw_len_imm);
        try testing.expect(saw_memmove);
    }

    // 2. Atomic `.memmove` fails closed on AArch64 ISel.
    {
        var f = Func.init("p16_memmove_atomic_reject", t64);
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const dst = try f.addBlockParam(gpa, bb0, .ptr);
        const src = try f.addBlockParam(gpa, bb0, .ptr);
        const len = try f.addBlockParam(gpa, bb0, .i64);
        var flags = ir.MemFlags.fromAlign(8);
        flags.is_atomic = true;
        _ = try f.appendInst(gpa, bb0, .memmove, .void, .{ .mem_op = .{
            .dst = dst,
            .src_or_byte = src,
            .len = len,
            .flags = flags,
        } });
        _ = try f.addRet(gpa, bb0, &.{});
        try testing.expectError(error.TypeMismatch, verify_mod.verify(gpa, &f));

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        try testing.expectError(error.Unsupported, a64_isel.select(gpa, &f, &cfg, .{}));
    }

    // 3. Optional-slice (`?[]T`) return shape: `{ ptr, len }` pair returned in (x0, x1),
    //    matching Sema's `.slice` emission for `@ptrCast` to `?[]T` in `mem.Allocator.remap`.
    {
        var f = Func.init("p16_opt_slice_ret", t64);
        defer f.deinit(gpa);
        f.abi_cc = .auto;
        try f.addRetType(gpa, .ptr);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const ptr_param = try f.addBlockParam(gpa, bb0, .ptr);
        const len_param = try f.addBlockParam(gpa, bb0, .i64);
        _ = try f.addRet(gpa, bb0, &.{ ptr_param, len_param });
        try verify_mod.verify(gpa, &f);

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);

        var saw_ret = false;
        for (isel_res.vfunc.insts.items) |mi| {
            const op: A64Op = @fromBackingInt(@intCast(mi.arch_op));
            if (op == .ret) {
                saw_ret = true;
                try testing.expectEqual(@as(usize, 2), mi.operands.len);
                const op0 = isel_res.vfunc.operands.items[mi.operands.start + 0];
                const op1 = isel_res.vfunc.operands.items[mi.operands.start + 1];
                try testing.expect(op0.kind == .use and op0.constraint == .fixed and op0.constraint.fixed == a64_target.gp.x0);
                try testing.expect(op1.kind == .use and op1.constraint == .fixed and op1.constraint.fixed == a64_target.gp.x1);
                try testing.expectEqual(a64_target.gp.x0, alloc.operand_regs[mi.operands.start + 0]);
                try testing.expectEqual(a64_target.gp.x1, alloc.operand_regs[mi.operands.start + 1]);
            }
        }
        try testing.expect(saw_ret);
    }
}

test "Phase 17 AArch64: dynamic 96/128-bit shifts (shift128_dyn)" {
    const gpa = testing.allocator;
    const t64: ir.TargetConfig = .{ .ptr_bits = 64, .endian = .little };

    // Mirror the exact branchless sequence emitted by `lower_air.zig:lowerShift128`.
    const Helper = struct {
        fn build(
            alloc_gpa: std.mem.Allocator,
            name: []const u8,
            target_cfg: ir.TargetConfig,
            is_left: bool,
            signed: bool,
            is96: bool,
        ) !Func {
            var f = Func.init(name, target_cfg);
            errdefer f.deinit(alloc_gpa);
            try f.addRetType(alloc_gpa, .i64);
            const bb0 = try f.addBlock(alloc_gpa);
            const a_lo = try f.addBlockParam(alloc_gpa, bb0, .i64);
            const a_hi = try f.addBlockParam(alloc_gpa, bb0, .i64);
            const sh = try f.addBlockParam(alloc_gpa, bb0, .i64);
            const want_hi = try f.addBlockParam(alloc_gpa, bb0, .i1);

            const zero = try f.addIconst(alloc_gpa, bb0, .i64, 0);
            const one = try f.addIconst(alloc_gpa, bb0, .i64, 1);
            const c63 = try f.addIconst(alloc_gpa, bb0, .i64, 63);
            const c64 = try f.addIconst(alloc_gpa, bb0, .i64, 64);

            const sh64 = try f.appendInst(alloc_gpa, bb0, .bit_and, .i64, .{ .bin = .{ .a = sh, .b = c63 } });
            const inv = try f.appendInst(alloc_gpa, bb0, .sub, .i64, .{ .bin = .{ .a = c63, .b = sh64 } });
            const is_zero = try f.appendInst(alloc_gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = sh64, .b = zero } });
            const is_big = try f.appendInst(alloc_gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .uge, .a = sh, .b = c64 } });

            const lo, const hi = if (is_left) blk: {
                const lo_small = try f.appendInst(alloc_gpa, bb0, .shl, .i64, .{ .bin = .{ .a = a_lo, .b = sh64 } });
                const lo_shr1 = try f.appendInst(alloc_gpa, bb0, .shr_u, .i64, .{ .bin = .{ .a = a_lo, .b = one } });
                const carry_raw = try f.appendInst(alloc_gpa, bb0, .shr_u, .i64, .{ .bin = .{ .a = lo_shr1, .b = inv } });
                const carry = try f.appendInst(alloc_gpa, bb0, .select, .i64, .{ .select = .{ .cond = is_zero, .t = zero, .f = carry_raw } });
                const hi_shift = try f.appendInst(alloc_gpa, bb0, .shl, .i64, .{ .bin = .{ .a = a_hi, .b = sh64 } });
                const hi_small = try f.appendInst(alloc_gpa, bb0, .bit_or, .i64, .{ .bin = .{ .a = hi_shift, .b = carry } });
                const lo_res = try f.appendInst(alloc_gpa, bb0, .select, .i64, .{ .select = .{ .cond = is_big, .t = zero, .f = lo_small } });
                const raw_hi = try f.appendInst(alloc_gpa, bb0, .select, .i64, .{ .select = .{ .cond = is_big, .t = lo_small, .f = hi_small } });
                const hi_res = if (is96) canon: {
                    const h32 = try f.appendInst(alloc_gpa, bb0, .trunc, .i32, .{ .un = .{ .a = raw_hi } });
                    break :canon try f.appendInst(alloc_gpa, bb0, if (signed) .sext else .zext, .i64, .{ .un = .{ .a = h32 } });
                } else raw_hi;
                break :blk .{ lo_res, hi_res };
            } else blk: {
                const shr_op: ir.Opcode = if (signed) .shr_s else .shr_u;
                const hi_in = if (is96) canon: {
                    const h32 = try f.appendInst(alloc_gpa, bb0, .trunc, .i32, .{ .un = .{ .a = a_hi } });
                    break :canon try f.appendInst(alloc_gpa, bb0, if (signed) .sext else .zext, .i64, .{ .un = .{ .a = h32 } });
                } else a_hi;
                const sign_fill = if (signed)
                    try f.appendInst(alloc_gpa, bb0, .shr_s, .i64, .{ .bin = .{ .a = hi_in, .b = c63 } })
                else
                    zero;
                const hi_small = try f.appendInst(alloc_gpa, bb0, shr_op, .i64, .{ .bin = .{ .a = hi_in, .b = sh64 } });
                const hi_shl1 = try f.appendInst(alloc_gpa, bb0, .shl, .i64, .{ .bin = .{ .a = hi_in, .b = one } });
                const carry_raw = try f.appendInst(alloc_gpa, bb0, .shl, .i64, .{ .bin = .{ .a = hi_shl1, .b = inv } });
                const carry = try f.appendInst(alloc_gpa, bb0, .select, .i64, .{ .select = .{ .cond = is_zero, .t = zero, .f = carry_raw } });
                const lo_shift = try f.appendInst(alloc_gpa, bb0, .shr_u, .i64, .{ .bin = .{ .a = a_lo, .b = sh64 } });
                const lo_small = try f.appendInst(alloc_gpa, bb0, .bit_or, .i64, .{ .bin = .{ .a = lo_shift, .b = carry } });
                const lo_res = try f.appendInst(alloc_gpa, bb0, .select, .i64, .{ .select = .{ .cond = is_big, .t = hi_small, .f = lo_small } });
                const hi_res = try f.appendInst(alloc_gpa, bb0, .select, .i64, .{ .select = .{ .cond = is_big, .t = sign_fill, .f = hi_small } });
                break :blk .{ lo_res, hi_res };
            };

            const out = try f.appendInst(alloc_gpa, bb0, .select, .i64, .{ .select = .{ .cond = want_hi, .t = hi, .f = lo } });
            _ = try f.addRet(alloc_gpa, bb0, &.{out});
            return f;
        }
    };

    const shifts_128 = [_]u7{ 0, 1, 7, 63, 64, 65, 127 };
    const shifts_96 = [_]u7{ 0, 1, 31, 63, 64, 65, 95 };

    // 1. u128 / i128: shl, shr_u, shr_s (including MSB-set and negative inputs).
    const v128_hi_msb: u128 = 0xFEDC_BA98_7654_3210_0123_4567_89AB_CDEF;
    const v128_neg: i128 = @bitCast(v128_hi_msb);
    inline for (.{
        .{ "p17_u128_shl", true, false },
        .{ "p17_i128_shl", true, true },
        .{ "p17_u128_shr", false, false },
        .{ "p17_i128_shr", false, true },
    }) |spec| {
        var f = try Helper.build(gpa, spec[0], t64, spec[1], spec[2], false);
        defer f.deinit(gpa);
        try verify_mod.verify(gpa, &f);

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);

        const in_lo: u64 = @truncate(v128_hi_msb);
        const in_hi: u64 = @truncate(v128_hi_msb >> 64);
        for (shifts_128) |sh| {
            const exp: u128 = if (spec[1])
                v128_hi_msb << sh
            else if (spec[2])
                @bitCast(v128_neg >> sh)
            else
                v128_hi_msb >> sh;
            const exp_lo: u64 = @truncate(exp);
            const exp_hi: u64 = @truncate(exp >> 64);
            try testing.expectEqual(exp_lo, evalSsaFunc(&f, &.{ in_lo, in_hi, sh, 0 }).ok);
            try testing.expectEqual(exp_hi, evalSsaFunc(&f, &.{ in_lo, in_hi, sh, 1 }).ok);
        }
    }

    // 2. u96 / i96: shl, shr_u, shr_s with upper-32-bit canonicalization checks on `hi`.
    //    Feed non-canonical junk bits into upper 32 bits of `a_hi` to verify right shifts canonicalize input too.
    const v96_raw: u96 = 0xDEADBEEF_01234567_89ABCDEF;
    const v96_neg: i96 = @bitCast(v96_raw);
    const raw_lo: u64 = @truncate(v96_raw);
    const raw_hi_junk: u64 = (@as(u64, 0xCAFE_BABE) << 32) | @as(u64, @truncate(v96_raw >> 64));
    inline for (.{
        .{ "p17_u96_shl", true, false },
        .{ "p17_i96_shl", true, true },
        .{ "p17_u96_shr", false, false },
        .{ "p17_i96_shr", false, true },
    }) |spec| {
        var f = try Helper.build(gpa, spec[0], t64, spec[1], spec[2], true);
        defer f.deinit(gpa);
        try verify_mod.verify(gpa, &f);

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);

        for (shifts_96) |sh| {
            const exp_lo: u64, const exp_hi: u64 = if (spec[1]) blk: {
                const r: u96 = v96_raw << sh;
                const h32: u32 = @truncate(r >> 64);
                const h64: u64 = if (spec[2]) @bitCast(@as(i64, @as(i32, @bitCast(h32)))) else h32;
                break :blk .{ @truncate(r), h64 };
            } else if (spec[2]) blk: {
                const r: i96 = v96_neg >> sh;
                const ru: u96 = @bitCast(r);
                const h32: u32 = @truncate(ru >> 64);
                const h64: u64 = @bitCast(@as(i64, @as(i32, @bitCast(h32))));
                break :blk .{ @truncate(ru), h64 };
            } else blk: {
                const r: u96 = v96_raw >> sh;
                break :blk .{ @truncate(r), @truncate(r >> 64) };
            };
            const in_hi = if (spec[1]) (@as(u64, @truncate(v96_raw >> 64))) else raw_hi_junk;
            try testing.expectEqual(exp_lo, evalSsaFunc(&f, &.{ raw_lo, in_hi, sh, 0 }).ok);
            try testing.expectEqual(exp_hi, evalSsaFunc(&f, &.{ raw_lo, in_hi, sh, 1 }).ok);
        }
    }
}

test "Phase 18 AArch64: Darwin Mach-O TLV (tls_addr)" {
    const gpa = testing.allocator;
    const t64: ir.TargetConfig = .{ .ptr_bits = 64, .endian = .little };

    // 1. IR verifier rejects non-`.ptr` result type and non-`.nav` symbol kinds.
    {
        var f = Func.init("p18_tls_bad_ty", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb = try f.addBlock(gpa);
        const addr = try f.appendInst(gpa, bb, .tls_addr, .i64, .{
            .sym = .{ .kind = .nav, .id = 3 },
        });
        _ = try f.addRet(gpa, bb, &.{addr});
        try testing.expectError(error.TypeMismatch, verify_mod.verify(gpa, &f));
    }
    {
        var f = Func.init("p18_tls_bad_kind", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .ptr);
        const bb = try f.addBlock(gpa);
        const addr = try f.appendInst(gpa, bb, .tls_addr, .ptr, .{
            .sym = .{ .kind = .uav, .id = 0 },
        });
        _ = try f.addRet(gpa, bb, &.{addr});
        try testing.expectError(error.InvalidInstRef, verify_mod.verify(gpa, &f));
    }

    // 2. Valid `.tls_addr` passes verify, sets `has_calls = true`, pins def in `x0`,
    //    and clobbers caller-saved GP+FP regs while explicitly excluding `x18`.
    {
        var f = Func.init("p18_tls_addr", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .ptr);
        const bb = try f.addBlock(gpa);
        const addr = try f.appendInst(gpa, bb, .tls_addr, .ptr, .{
            .sym = .{ .kind = .nav, .id = 42 },
        });
        _ = try f.addRet(gpa, bb, &.{addr});
        try verify_mod.verify(gpa, &f);

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);

        try testing.expect(isel_res.has_calls);
        var found_tls = false;
        for (isel_res.vfunc.insts.items) |vi| {
            if (vi.arch_op == @backingInt(a64_isel.A64Op.tls_addr)) {
                found_tls = true;
                try testing.expect(vi.flags.is_call);
                try testing.expect(!vi.flags.is_remat);
                try testing.expect(!vi.flags.is_hoistable);
                try testing.expectEqual(a64_target.call_clobbers_gp, vi.clobbers_gp);
                try testing.expectEqual(a64_target.call_clobbers_fp, vi.clobbers_fp);
                try testing.expectEqual(@as(u64, 0), vi.clobbers_gp & a64_target.gp.x18.mask());
                const ops = isel_res.vfunc.operands.items[vi.operands.start .. vi.operands.start + vi.operands.len];
                try testing.expectEqual(@as(usize, 1), ops.len);
                try testing.expectEqual(mach.OperandKind.def, ops[0].kind);
                try testing.expectEqual(a64_target.gp.x0, ops[0].constraint.fixed);
            }
        }
        try testing.expect(found_tls);

        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
    }
}

test "Phase 19 AArch64: bitcast_ty (zero-padded odd-width, pair96, f80, odd bswap)" {
    const gpa = testing.allocator;
    const t64: ir.TargetConfig = .{ .ptr_bits = 64, .endian = .little };

    // 1. `[3]u8` (3B) -> `u24` (4B): pre-fill slot with garbage 0xDEAD_BEEF, zero-pad via memset,
    //    write 3 bytes [0xAA, 0xBB, 0xCC], load `.i32`, mask 0x00FF_FFFF -> exact 0x00CC_BBAA.
    {
        var f = Func.init("p19_arr3_to_u24", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i32);

        const bb = try f.addBlock(gpa);
        const b0 = try f.addBlockParam(gpa, bb, .i8);
        const b1 = try f.addBlockParam(gpa, bb, .i8);
        const b2 = try f.addBlockParam(gpa, bb, .i8);

        const ss = try f.addSlot(gpa, .{ .size = 4, .alignment = 4 });
        const ptr = try f.appendInst(gpa, bb, .stack_addr, .ptr, .{ .slot_off = .{ .slot = ss, .off = 0 } });
        const junk = try f.addIconst(gpa, bb, .i32, 0xDEAD_BEEF);
        _ = try f.appendInst(gpa, bb, .store, .void, .{ .store = .{ .ptr = ptr, .val = junk, .off = 0, .flags = .{} } });
        const z = try f.addIconst(gpa, bb, .i8, 0);
        const len4 = try f.addIconst(gpa, bb, .i64, 4);
        _ = try f.appendInst(gpa, bb, .memset, .void, .{ .mem_op = .{ .dst = ptr, .src_or_byte = z, .len = len4, .flags = .{} } });
        _ = try f.appendInst(gpa, bb, .store, .void, .{ .store = .{ .ptr = ptr, .val = b0, .off = 0, .flags = .{} } });
        _ = try f.appendInst(gpa, bb, .store, .void, .{ .store = .{ .ptr = ptr, .val = b1, .off = 1, .flags = .{} } });
        _ = try f.appendInst(gpa, bb, .store, .void, .{ .store = .{ .ptr = ptr, .val = b2, .off = 2, .flags = .{} } });
        const ld = try f.appendInst(gpa, bb, .load, .i32, .{ .load = .{ .ptr = ptr, .off = 0, .flags = .{} } });
        const mask = try f.addIconst(gpa, bb, .i32, 0x00FF_FFFF);
        const out = try f.appendInst(gpa, bb, .bit_and, .i32, .{ .bin = .{ .a = ld, .b = mask } });
        _ = try f.addRet(gpa, bb, &.{out});

        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);

        try testing.expectEqual(@as(u64, 0x00CC_BBAA), evalSsaFunc(&f, &.{ 0xAA, 0xBB, 0xCC }).ok);
        try testing.expectEqual(@as(u64, 0x00FF_FFFF), evalSsaFunc(&f, &.{ 0xFF, 0xFF, 0xFF }).ok);
    }

    // 2. `[3]u32` (12B) -> `u96` / `i96` (`pair128`): garbage in bytes [12..16] must NEVER leak
    //    into `hi`, and `hi` must be zero-extended for `u96` and sign-extended for `i96`.
    inline for (.{
        .{ "p19_arr3u32_to_u96", false },
        .{ "p19_arr3u32_to_i96", true },
    }) |spec| {
        var f = Func.init(spec[0], t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);

        const bb = try f.addBlock(gpa);
        const w0 = try f.addBlockParam(gpa, bb, .i32);
        const w1 = try f.addBlockParam(gpa, bb, .i32);
        const w2 = try f.addBlockParam(gpa, bb, .i32);
        const want_hi = try f.addBlockParam(gpa, bb, .i1);

        const ss = try f.addSlot(gpa, .{ .size = 16, .alignment = 8 });
        const ptr = try f.appendInst(gpa, bb, .stack_addr, .ptr, .{ .slot_off = .{ .slot = ss, .off = 0 } });
        const junk = try f.addIconst(gpa, bb, .i32, 0xCAFE_BABE);
        _ = try f.appendInst(gpa, bb, .store, .void, .{ .store = .{ .ptr = ptr, .val = junk, .off = 12, .flags = .{} } });
        _ = try f.appendInst(gpa, bb, .store, .void, .{ .store = .{ .ptr = ptr, .val = w0, .off = 0, .flags = .{} } });
        _ = try f.appendInst(gpa, bb, .store, .void, .{ .store = .{ .ptr = ptr, .val = w1, .off = 4, .flags = .{} } });
        _ = try f.appendInst(gpa, bb, .store, .void, .{ .store = .{ .ptr = ptr, .val = w2, .off = 8, .flags = .{} } });
        const lo = try f.appendInst(gpa, bb, .load, .i64, .{ .load = .{ .ptr = ptr, .off = 0, .flags = .{} } });
        const hi32 = try f.appendInst(gpa, bb, .load, .i32, .{ .load = .{ .ptr = ptr, .off = 8, .flags = .{} } });
        const hi = try f.appendInst(gpa, bb, if (spec[1]) .sext else .zext, .i64, .{ .un = .{ .a = hi32 } });
        const out = try f.appendInst(gpa, bb, .select, .i64, .{ .select = .{ .cond = want_hi, .t = hi, .f = lo } });
        _ = try f.addRet(gpa, bb, &.{out});

        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);

        const exp_hi: u64 = if (spec[1]) 0xFFFF_FFFF_8000_0001 else 0x0000_0000_8000_0001;
        try testing.expectEqual(@as(u64, 0x2222_2222_1111_1111), evalSsaFunc(&f, &.{ 0x1111_1111, 0x2222_2222, 0x8000_0001, 0 }).ok);
        try testing.expectEqual(exp_hi, evalSsaFunc(&f, &.{ 0x1111_1111, 0x2222_2222, 0x8000_0001, 1 }).ok);
    }

    // 3. `[10]u8` (10B) -> `f80` (16B `pair128`): garbage in bytes [10..16] must NEVER leak;
    //    `hi` is zero-extended `i16` (`0x0000..0xFFFF`).
    {
        var f = Func.init("p19_arr10_to_f80", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);

        const bb = try f.addBlock(gpa);
        const lo_in = try f.addBlockParam(gpa, bb, .i64);
        const hi_in = try f.addBlockParam(gpa, bb, .i16);
        const want_hi = try f.addBlockParam(gpa, bb, .i1);

        const ss = try f.addSlot(gpa, .{ .size = 16, .alignment = 8 });
        const ptr = try f.appendInst(gpa, bb, .stack_addr, .ptr, .{ .slot_off = .{ .slot = ss, .off = 0 } });
        const junk = try f.addIconst(gpa, bb, .i64, 0xDEAD_BEEF_CAFE_BABE);
        _ = try f.appendInst(gpa, bb, .store, .void, .{ .store = .{ .ptr = ptr, .val = junk, .off = 8, .flags = .{} } });
        _ = try f.appendInst(gpa, bb, .store, .void, .{ .store = .{ .ptr = ptr, .val = lo_in, .off = 0, .flags = .{} } });
        _ = try f.appendInst(gpa, bb, .store, .void, .{ .store = .{ .ptr = ptr, .val = hi_in, .off = 8, .flags = .{} } });
        const lo = try f.appendInst(gpa, bb, .load, .i64, .{ .load = .{ .ptr = ptr, .off = 0, .flags = .{} } });
        const hi16 = try f.appendInst(gpa, bb, .load, .i16, .{ .load = .{ .ptr = ptr, .off = 8, .flags = .{} } });
        const hi = try f.appendInst(gpa, bb, .zext, .i64, .{ .un = .{ .a = hi16 } });
        const out = try f.appendInst(gpa, bb, .select, .i64, .{ .select = .{ .cond = want_hi, .t = hi, .f = lo } });
        _ = try f.addRet(gpa, bb, &.{out});

        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);

        try testing.expectEqual(@as(u64, 0x8000_0000_0000_0000), evalSsaFunc(&f, &.{ 0x8000_0000_0000_0000, 0xBFFF, 0 }).ok);
        try testing.expectEqual(@as(u64, 0x0000_0000_0000_BFFF), evalSsaFunc(&f, &.{ 0x8000_0000_0000_0000, 0xBFFF, 1 }).ok);
    }

    // 4. Odd-width byte-swap (`u24` in `.i32`, `u40` in `.i64`, `u48` in `.i64`, `u56` in `.i64`):
    //    `shr_u(bswap(x), container_bits - ob)` swaps bytes and zeroes upper bits even with junk input.
    inline for (.{
        .{ "p19_bswap_u24", ir.ScalarType.i32, @as(u64, 8), @as(u64, 0xFF_112233), @as(u64, 0x00_332211) },
        .{ "p19_bswap_u40", ir.ScalarType.i64, @as(u64, 24), @as(u64, 0xDEADBE_1122334455), @as(u64, 0x000000_5544332211) },
        .{ "p19_bswap_u48", ir.ScalarType.i64, @as(u64, 16), @as(u64, 0xDEAD_112233445566), @as(u64, 0x0000_665544332211) },
        .{ "p19_bswap_u56", ir.ScalarType.i64, @as(u64, 8), @as(u64, 0xFF_11223344556677), @as(u64, 0x00_77665544332211) },
    }) |spec| {
        var f = Func.init(spec[0], t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, spec[1]);

        const bb = try f.addBlock(gpa);
        const x = try f.addBlockParam(gpa, bb, spec[1]);
        const sw = try f.appendInst(gpa, bb, .bswap, spec[1], .{ .un = .{ .a = x } });
        const sh = try f.addIconst(gpa, bb, spec[1], spec[2]);
        const out = try f.appendInst(gpa, bb, .shr_u, spec[1], .{ .bin = .{ .a = sw, .b = sh } });
        _ = try f.addRet(gpa, bb, &.{out});

        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);

        try testing.expectEqual(spec[4], evalSsaFunc(&f, &.{spec[3]}).ok);
    }
}

test "Phase 20 AArch64: shift_ty (u65/i72 pair shifts and canonPairHi)" {
    const gpa = testing.allocator;
    const t64: ir.TargetConfig = .{ .ptr_bits = 64, .endian = .little };

    // 1. Dynamic `u65` left shift mirroring `std.math.ceilPowerOfTwoPromote(u64, v)`:
    //    `hi` is canonicalized with `& 0x1` (`(1 << (65 - 64)) - 1`), so shifting `lo` past
    //    bit 64 sets bit 0 of `hi` while discarding bits 65..127.
    {
        var f = Func.init("p20_u65_shl_dyn", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);

        const bb = try f.addBlock(gpa);
        const a_lo = try f.addBlockParam(gpa, bb, .i64);
        const a_hi = try f.addBlockParam(gpa, bb, .i64);
        const sh_in = try f.addBlockParam(gpa, bb, .i64);
        const want_hi = try f.addBlockParam(gpa, bb, .i1);

        const zero = try f.addIconst(gpa, bb, .i64, 0);
        const one = try f.addIconst(gpa, bb, .i64, 1);
        const c63 = try f.addIconst(gpa, bb, .i64, 63);
        const c64 = try f.addIconst(gpa, bb, .i64, 64);

        const sh64 = try f.appendInst(gpa, bb, .bit_and, .i64, .{ .bin = .{ .a = sh_in, .b = c63 } });
        const inv = try f.appendInst(gpa, bb, .sub, .i64, .{ .bin = .{ .a = c63, .b = sh64 } });
        const is_zero = try f.appendInst(gpa, bb, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = sh64, .b = zero } });
        const is_big = try f.appendInst(gpa, bb, .icmp, .i1, .{ .icmp = .{ .cond = .uge, .a = sh_in, .b = c64 } });

        const lo_small = try f.appendInst(gpa, bb, .shl, .i64, .{ .bin = .{ .a = a_lo, .b = sh64 } });
        const lo_shr1 = try f.appendInst(gpa, bb, .shr_u, .i64, .{ .bin = .{ .a = a_lo, .b = one } });
        const carry_raw = try f.appendInst(gpa, bb, .shr_u, .i64, .{ .bin = .{ .a = lo_shr1, .b = inv } });
        const carry = try f.appendInst(gpa, bb, .select, .i64, .{ .select = .{ .cond = is_zero, .t = zero, .f = carry_raw } });
        const hi_shift = try f.appendInst(gpa, bb, .shl, .i64, .{ .bin = .{ .a = a_hi, .b = sh64 } });
        const hi_small = try f.appendInst(gpa, bb, .bit_or, .i64, .{ .bin = .{ .a = hi_shift, .b = carry } });
        const lo = try f.appendInst(gpa, bb, .select, .i64, .{ .select = .{ .cond = is_big, .t = zero, .f = lo_small } });
        const raw_hi = try f.appendInst(gpa, bb, .select, .i64, .{ .select = .{ .cond = is_big, .t = lo_small, .f = hi_small } });
        const mask1 = try f.addIconst(gpa, bb, .i64, 1);
        const hi = try f.appendInst(gpa, bb, .bit_and, .i64, .{ .bin = .{ .a = raw_hi, .b = mask1 } });
        const out = try f.appendInst(gpa, bb, .select, .i64, .{ .select = .{ .cond = want_hi, .t = hi, .f = lo } });
        _ = try f.addRet(gpa, bb, &.{out});

        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);

        // `1 << 0` == 1
        try testing.expectEqual(@as(u64, 1), evalSsaFunc(&f, &.{ 1, 0, 0, 0 }).ok);
        try testing.expectEqual(@as(u64, 0), evalSsaFunc(&f, &.{ 1, 0, 0, 1 }).ok);
        // `1 << 63` == 0x8000_0000_0000_0000
        try testing.expectEqual(@as(u64, 0x8000_0000_0000_0000), evalSsaFunc(&f, &.{ 1, 0, 63, 0 }).ok);
        try testing.expectEqual(@as(u64, 0), evalSsaFunc(&f, &.{ 1, 0, 63, 1 }).ok);
        // `1 << 64` == (lo=0, hi=1) — overflow bit detected by `ceilPowerOfTwo`
        try testing.expectEqual(@as(u64, 0), evalSsaFunc(&f, &.{ 1, 0, 64, 0 }).ok);
        try testing.expectEqual(@as(u64, 1), evalSsaFunc(&f, &.{ 1, 0, 64, 1 }).ok);
        // `3 << 64` == (lo=0, hi=1) — bit 65 is masked out by `canonPairHi`
        try testing.expectEqual(@as(u64, 0), evalSsaFunc(&f, &.{ 3, 0, 64, 0 }).ok);
        try testing.expectEqual(@as(u64, 1), evalSsaFunc(&f, &.{ 3, 0, 64, 1 }).ok);
        // `0x8000_0000_0000_0001 << 1` == (lo=2, hi=1)
        try testing.expectEqual(@as(u64, 2), evalSsaFunc(&f, &.{ 0x8000_0000_0000_0001, 0, 1, 0 }).ok);
        try testing.expectEqual(@as(u64, 1), evalSsaFunc(&f, &.{ 0x8000_0000_0000_0001, 0, 1, 1 }).ok);
    }

    // 2. Signed `i72` upper-lane canonicalization (`shl` + `shr_s` by `64 - 8 = 56`)
    //    followed by `shr_u` / `shr_s` dynamic shift.
    {
        var f = Func.init("p20_i72_canon_shr", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);

        const bb = try f.addBlock(gpa);
        const raw_hi = try f.addBlockParam(gpa, bb, .i64);
        const sh = try f.addIconst(gpa, bb, .i64, 56);
        const tmp = try f.appendInst(gpa, bb, .shl, .i64, .{ .bin = .{ .a = raw_hi, .b = sh } });
        const canon = try f.appendInst(gpa, bb, .shr_s, .i64, .{ .bin = .{ .a = tmp, .b = sh } });
        _ = try f.addRet(gpa, bb, &.{canon});

        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);

        try testing.expectEqual(@as(u64, 0xFFFF_FFFF_FFFF_FF80), evalSsaFunc(&f, &.{0x1280}).ok);
        try testing.expectEqual(@as(u64, 0x0000_0000_0000_007F), evalSsaFunc(&f, &.{0xFF7F}).ok);
        try testing.expectEqual(@as(u64, 0xFFFF_FFFF_FFFF_FFFF), evalSsaFunc(&f, &.{0x00FF}).ok);
    }

    // 3. Dynamic `u65` right shift: uncanonicalized junk in bits 65..127 is masked
    //    before shifting so `hi >> 1` yields `0` and bit 64 shifts into bit 63 of `lo`.
    {
        var f = Func.init("p20_u65_shr_dyn", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);

        const bb = try f.addBlock(gpa);
        const a_lo = try f.addBlockParam(gpa, bb, .i64);
        const a_hi_raw = try f.addBlockParam(gpa, bb, .i64);
        const sh_in = try f.addBlockParam(gpa, bb, .i64);
        const want_hi = try f.addBlockParam(gpa, bb, .i1);

        const zero = try f.addIconst(gpa, bb, .i64, 0);
        const one = try f.addIconst(gpa, bb, .i64, 1);
        const c63 = try f.addIconst(gpa, bb, .i64, 63);
        const c64 = try f.addIconst(gpa, bb, .i64, 64);

        const a_hi = try f.appendInst(gpa, bb, .bit_and, .i64, .{ .bin = .{ .a = a_hi_raw, .b = one } });
        const sh64 = try f.appendInst(gpa, bb, .bit_and, .i64, .{ .bin = .{ .a = sh_in, .b = c63 } });
        const inv = try f.appendInst(gpa, bb, .sub, .i64, .{ .bin = .{ .a = c63, .b = sh64 } });
        const is_zero = try f.appendInst(gpa, bb, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = sh64, .b = zero } });
        const is_big = try f.appendInst(gpa, bb, .icmp, .i1, .{ .icmp = .{ .cond = .uge, .a = sh_in, .b = c64 } });

        const hi_small = try f.appendInst(gpa, bb, .shr_u, .i64, .{ .bin = .{ .a = a_hi, .b = sh64 } });
        const hi_shl1 = try f.appendInst(gpa, bb, .shl, .i64, .{ .bin = .{ .a = a_hi, .b = one } });
        const carry_raw = try f.appendInst(gpa, bb, .shl, .i64, .{ .bin = .{ .a = hi_shl1, .b = inv } });
        const carry = try f.appendInst(gpa, bb, .select, .i64, .{ .select = .{ .cond = is_zero, .t = zero, .f = carry_raw } });
        const lo_shift = try f.appendInst(gpa, bb, .shr_u, .i64, .{ .bin = .{ .a = a_lo, .b = sh64 } });
        const lo_small = try f.appendInst(gpa, bb, .bit_or, .i64, .{ .bin = .{ .a = lo_shift, .b = carry } });
        const lo = try f.appendInst(gpa, bb, .select, .i64, .{ .select = .{ .cond = is_big, .t = hi_small, .f = lo_small } });
        const hi = try f.appendInst(gpa, bb, .select, .i64, .{ .select = .{ .cond = is_big, .t = zero, .f = hi_small } });
        const out = try f.appendInst(gpa, bb, .select, .i64, .{ .select = .{ .cond = want_hi, .t = hi, .f = lo } });
        _ = try f.addRet(gpa, bb, &.{out});

        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);

        // `(0xDEAD_0001:0x10) >> 1` canonicalizes hi to `1`, yielding `(0x8000_0000_0000_0008, 0)`.
        try testing.expectEqual(@as(u64, 0x8000_0000_0000_0008), evalSsaFunc(&f, &.{ 0x10, 0xDEAD_0001, 1, 0 }).ok);
        try testing.expectEqual(@as(u64, 0), evalSsaFunc(&f, &.{ 0x10, 0xDEAD_0001, 1, 1 }).ok);
        // `(0xDEAD_0001:0x10) >> 64` yields `(1, 0)`.
        try testing.expectEqual(@as(u64, 1), evalSsaFunc(&f, &.{ 0x10, 0xDEAD_0001, 64, 0 }).ok);
        try testing.expectEqual(@as(u64, 0), evalSsaFunc(&f, &.{ 0x10, 0xDEAD_0001, 64, 1 }).ok);
    }
}

test "Phase 21 AArch64: inline asm ops (asm_barrier, a64_isb, a64_xpaclri, a64_capture_context)" {
    const gpa = testing.allocator;
    const t64: ir.TargetConfig = .{ .ptr_bits = 64, .endian = .little };

    // 1. All 4 ops verify, pass optimizer passes, preserve side effects, and select on AArch64.
    {
        var f = Func.init("p21_all_asm_ops", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb = try f.addBlock(gpa);
        const p_val = try f.addBlockParam(gpa, bb, .i64);
        const p_ctx = try f.addBlockParam(gpa, bb, .ptr);

        _ = try f.appendInst(gpa, bb, .asm_barrier, .void, .{ .un = .{ .a = p_val } });
        _ = try f.appendInst(gpa, bb, .a64_isb, .void, .{ .none = {} });
        const stripped = try f.appendInst(gpa, bb, .a64_xpaclri, .i64, .{ .un = .{ .a = p_val } });
        _ = try f.appendInst(gpa, bb, .a64_capture_context, .void, .{ .un = .{ .a = p_ctx } });
        _ = try f.addRet(gpa, bb, &.{stripped});

        try verify_mod.verify(gpa, &f);
        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        try testing.expect(f.instConst(f.blockConst(bb).insts.items[0]).op == .asm_barrier);
        try testing.expect(f.instConst(f.blockConst(bb).insts.items[1]).op == .a64_isb);
        try testing.expect(f.instConst(f.blockConst(bb).insts.items[2]).op == .a64_xpaclri);
        try testing.expect(f.instConst(f.blockConst(bb).insts.items[3]).op == .a64_capture_context);

        var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
    }

    // 2. Verifier rejects type mismatches for each op.
    {
        var bad = Func.init("p21_bad_isb", t64);
        defer bad.deinit(gpa);
        const b0 = try bad.addBlock(gpa);
        _ = try bad.appendInst(gpa, b0, .a64_isb, .i64, .{ .none = {} });
        _ = try bad.addRet(gpa, b0, &.{});
        try testing.expectError(error.TypeMismatch, verify_mod.verify(gpa, &bad));
    }
    {
        var bad = Func.init("p21_bad_barrier_ty", t64);
        defer bad.deinit(gpa);
        const b0 = try bad.addBlock(gpa);
        const v = try bad.addBlockParam(gpa, b0, .i64);
        _ = try bad.appendInst(gpa, b0, .asm_barrier, .i64, .{ .un = .{ .a = v } });
        _ = try bad.addRet(gpa, b0, &.{});
        try testing.expectError(error.TypeMismatch, verify_mod.verify(gpa, &bad));
    }
    {
        var bad = Func.init("p21_bad_xpac_ty", t64);
        defer bad.deinit(gpa);
        const b0 = try bad.addBlock(gpa);
        const v = try bad.addBlockParam(gpa, b0, .i32);
        _ = try bad.appendInst(gpa, b0, .a64_xpaclri, .i32, .{ .un = .{ .a = v } });
        _ = try bad.addRet(gpa, b0, &.{});
        try testing.expectError(error.TypeMismatch, verify_mod.verify(gpa, &bad));
    }
    {
        var bad = Func.init("p21_bad_capture_non_ptr", t64);
        defer bad.deinit(gpa);
        const b0 = try bad.addBlock(gpa);
        const v = try bad.addBlockParam(gpa, b0, .i64);
        _ = try bad.appendInst(gpa, b0, .a64_capture_context, .void, .{ .un = .{ .a = v } });
        _ = try bad.addRet(gpa, b0, &.{});
        try testing.expectError(error.TypeMismatch, verify_mod.verify(gpa, &bad));
    }

    // 3. GVN and LICM must treat asm_barrier, a64_isb, and a64_capture_context as full
    //    memory/ordering barriers: never forward loads across them, never DSE stores before
    //    them, and never delete the barrier ops themselves.
    const barrier_ops = [_]ir.Opcode{ .asm_barrier, .a64_isb, .a64_capture_context };
    for (barrier_ops) |bop| {
        var f = Func.init("p21_barrier_ordering", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb, .ptr);
        const v1 = try f.addBlockParam(gpa, bb, .i64);
        const v2 = try f.addBlockParam(gpa, bb, .i64);

        _ = try f.appendInst(gpa, bb, .store, .void, .{ .store = .{ .ptr = p, .val = v1, .off = 0, .flags = .{ .align_log2 = 3 } } });
        switch (bop) {
            .a64_isb => _ = try f.appendInst(gpa, bb, .a64_isb, .void, .{ .none = {} }),
            else => _ = try f.appendInst(gpa, bb, bop, .void, .{ .un = .{ .a = p } }),
        }
        const reloaded = try f.appendInst(gpa, bb, .load, .i64, .{ .load = .{ .ptr = p, .off = 0, .flags = .{ .align_log2 = 3 } } });
        _ = try f.appendInst(gpa, bb, .store, .void, .{ .store = .{ .ptr = p, .val = v2, .off = 0, .flags = .{ .align_log2 = 3 } } });
        _ = try f.addRet(gpa, bb, &.{reloaded});

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        _ = try gvn.run(gpa, &f, &cfg);
        _ = try licm.run(gpa, &f, &cfg);
        try verify_mod.verify(gpa, &f);

        var stores: usize = 0;
        var loads: usize = 0;
        var barriers: usize = 0;
        for (f.blockConst(bb).insts.items) |iid| {
            const op = f.instConst(iid).op;
            if (op == .store) stores += 1;
            if (op == .load) loads += 1;
            if (op == bop) barriers += 1;
        }
        try testing.expectEqual(@as(usize, 2), stores);
        try testing.expectEqual(@as(usize, 1), loads);
        try testing.expectEqual(@as(usize, 1), barriers);
    }
}

test "Phase 23 AArch64: odd-width unsigned mul_safe and *_with_overflow (u7, u13, u45)" {
    const gpa = testing.allocator;
    const t64: ir.TargetConfig = .{ .ptr_bits = 64, .endian = .little };
    const Case = struct {
        name: []const u8,
        sty: ir.ScalarType,
        ob: u6,
        dirty_hi: u64,
        fit_a: u64,
        fit_b: u64,
        ovf_a: u64,
        ovf_b: u64,
    };
    const cases = [_]Case{
        // u7: all_ones = 0x7f (127)
        .{ .name = "u7", .sty = .i8, .ob = 7, .dirty_hi = 0x80, .fit_a = 127, .fit_b = 1, .ovf_a = 16, .ovf_b = 8 },
        // u13: all_ones = 0x1fff (8191)
        .{ .name = "u13", .sty = .i16, .ob = 13, .dirty_hi = 0xE000, .fit_a = 8191, .fit_b = 1, .ovf_a = 100, .ovf_b = 100 },
        // u45: all_ones = (1<<45)-1
        .{
            .name = "u45",
            .sty = .i64,
            .ob = 45,
            .dirty_hi = 0xFFFF_E000_0000_0000,
            .fit_a = (@as(u64, 1) << 45) - 1,
            .fit_b = 1,
            .ovf_a = (@as(u64, 1) << 30),
            .ovf_b = (@as(u64, 1) << 20),
        },
    };

    const emitMulOvf = struct {
        fn emit(f: *Func, bb: ir.BlockId, sty: ir.ScalarType, ob: u6, a: ir.InstId, b: ir.InstId) !struct { lo: ir.InstId, ovf: ir.InstId } {
            const all_ones: u64 = (@as(u64, 1) << ob) - 1;
            if (ob <= 31) {
                const a64 = try f.appendInst(gpa, bb, .zext, .i64, .{ .un = .{ .a = a } });
                const b64 = try f.appendInst(gpa, bb, .zext, .i64, .{ .un = .{ .a = b } });
                const p64 = try f.appendInst(gpa, bb, .mul, .i64, .{ .bin = .{ .a = a64, .b = b64 } });
                const max_c64 = try f.addIconst(gpa, bb, .i64, all_ones);
                const ovf = try f.appendInst(gpa, bb, .icmp, .i1, .{ .icmp = .{ .cond = .ugt, .a = p64, .b = max_c64 } });
                const lo = if (sty == .i64) p64 else try f.appendInst(gpa, bb, .trunc, sty, .{ .un = .{ .a = p64 } });
                return .{ .lo = lo, .ovf = ovf };
            }
            const lo = try f.appendInst(gpa, bb, .mul, .i64, .{ .bin = .{ .a = a, .b = b } });
            const hi = try f.appendInst(gpa, bb, .mul_hi_u, .i64, .{ .bin = .{ .a = a, .b = b } });
            const zero = try f.addIconst(gpa, bb, .i64, 0);
            const max_c = try f.addIconst(gpa, bb, .i64, all_ones);
            const hi_nz = try f.appendInst(gpa, bb, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = hi, .b = zero } });
            const lo_gt = try f.appendInst(gpa, bb, .icmp, .i1, .{ .icmp = .{ .cond = .ugt, .a = lo, .b = max_c } });
            const ovf = try f.appendInst(gpa, bb, .bit_or, .i1, .{ .bin = .{ .a = hi_nz, .b = lo_gt } });
            return .{ .lo = lo, .ovf = ovf };
        }
    }.emit;

    for (cases) |c| {
        const all_ones: u64 = (@as(u64, 1) << c.ob) - 1;

        // 1. mul_safe
        {
            var f = Func.init(c.name, t64);
            defer f.deinit(gpa);
            try f.addRetType(gpa, c.sty);
            const bb0 = try f.addBlock(gpa);
            const raw_a = try f.addBlockParam(gpa, bb0, c.sty);
            const raw_b = try f.addBlockParam(gpa, bb0, c.sty);
            const max_c = try f.addIconst(gpa, bb0, c.sty, all_ones);
            const am = try f.appendInst(gpa, bb0, .bit_and, c.sty, .{ .bin = .{ .a = raw_a, .b = max_c } });
            const bm = try f.appendInst(gpa, bb0, .bit_and, c.sty, .{ .bin = .{ .a = raw_b, .b = max_c } });
            const m = try emitMulOvf(&f, bb0, c.sty, c.ob, am, bm);
            const trap_bb = try f.addBlock(gpa);
            const ok_bb = try f.addBlock(gpa);
            _ = try f.addBrIf(gpa, bb0, m.ovf, trap_bb, &.{}, ok_bb, &.{});
            _ = try f.appendInst(gpa, trap_bb, .trap, .void, .{ .none = {} });
            _ = try f.addRet(gpa, ok_bb, &.{m.lo});

            try verify_mod.verify(gpa, &f);
            // Boundary fit: res == all_ones
            try testing.expect(EvalResult.eql(.{ .ok = all_ones }, evalSsaFunc(&f, &.{ c.fit_a, c.fit_b })));
            // Dirty upper bits ignored
            try testing.expect(EvalResult.eql(.{ .ok = all_ones }, evalSsaFunc(&f, &.{ c.fit_a | c.dirty_hi, c.fit_b | c.dirty_hi })));
            // Overflow traps
            try testing.expect(EvalResult.eql(.trapped, evalSsaFunc(&f, &.{ c.ovf_a, c.ovf_b })));
            // Dirty upper bits on 0 * anything still fit
            try testing.expect(EvalResult.eql(.{ .ok = 0 }, evalSsaFunc(&f, &.{ c.dirty_hi, all_ones | c.dirty_hi })));
            // For u45, also test hi_nz-only overflow: (1 << 32) * (1 << 32) = 1 << 64 (hi == 1, lo == 0 <= all_ones)
            if (c.ob == 45) {
                const p32 = (@as(u64, 1) << 32);
                try testing.expect(EvalResult.eql(.trapped, evalSsaFunc(&f, &.{ p32, p32 })));
                const big = (@as(u64, 1) << 40);
                try testing.expect(EvalResult.eql(.trapped, evalSsaFunc(&f, &.{ big, big })));
            }

            var cfg = try Cfg.compute(gpa, &f);
            defer cfg.deinit(gpa);
            var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
            defer isel_res.deinit(gpa);
            var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
            defer alloc.deinit(gpa);
        }

        // 2. add_with_overflow, sub_with_overflow, mul_with_overflow
        const OvfKind = enum { add, sub, mul };
        inline for ([_]OvfKind{ .add, .sub, .mul }) |kind| {
            var f = Func.init(c.name, t64);
            defer f.deinit(gpa);
            // Pack (res << 1) | ovf into i64 return value so evalSsaFunc checks both simultaneously.
            try f.addRetType(gpa, .i64);
            const bb0 = try f.addBlock(gpa);
            const raw_a = try f.addBlockParam(gpa, bb0, c.sty);
            const raw_b = try f.addBlockParam(gpa, bb0, c.sty);
            const max_c = try f.addIconst(gpa, bb0, c.sty, all_ones);
            const am = try f.appendInst(gpa, bb0, .bit_and, c.sty, .{ .bin = .{ .a = raw_a, .b = max_c } });
            const bm = try f.appendInst(gpa, bb0, .bit_and, c.sty, .{ .bin = .{ .a = raw_b, .b = max_c } });
            const res: ir.InstId, const ovf: ir.InstId = switch (kind) {
                .add => blk: {
                    const s = try f.appendInst(gpa, bb0, .add, c.sty, .{ .bin = .{ .a = am, .b = bm } });
                    const o = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ugt, .a = s, .b = max_c } });
                    const r = try f.appendInst(gpa, bb0, .bit_and, c.sty, .{ .bin = .{ .a = s, .b = max_c } });
                    break :blk .{ r, o };
                },
                .sub => blk: {
                    const d = try f.appendInst(gpa, bb0, .sub, c.sty, .{ .bin = .{ .a = am, .b = bm } });
                    const o = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = am, .b = bm } });
                    const r = try f.appendInst(gpa, bb0, .bit_and, c.sty, .{ .bin = .{ .a = d, .b = max_c } });
                    break :blk .{ r, o };
                },
                .mul => blk: {
                    const m = try emitMulOvf(&f, bb0, c.sty, c.ob, am, bm);
                    const r = try f.appendInst(gpa, bb0, .bit_and, c.sty, .{ .bin = .{ .a = m.lo, .b = max_c } });
                    break :blk .{ r, m.ovf };
                },
            };
            const res64 = if (c.sty == .i64) res else try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = res } });
            const ovf64 = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = ovf } });
            const one64 = try f.addIconst(gpa, bb0, .i64, 1);
            const sh = try f.appendInst(gpa, bb0, .shl, .i64, .{ .bin = .{ .a = res64, .b = one64 } });
            const packed_ret = try f.appendInst(gpa, bb0, .bit_or, .i64, .{ .bin = .{ .a = sh, .b = ovf64 } });
            _ = try f.addRet(gpa, bb0, &.{packed_ret});

            try verify_mod.verify(gpa, &f);

            switch (kind) {
                .add => {
                    // Exact fit: all_ones + 0 -> (all_ones, 0)
                    try testing.expect(EvalResult.eql(.{ .ok = (all_ones << 1) | 0 }, evalSsaFunc(&f, &.{ all_ones | c.dirty_hi, 0 | c.dirty_hi })));
                    // Overflow wrap: all_ones + 1 -> (0, 1)
                    try testing.expect(EvalResult.eql(.{ .ok = (0 << 1) | 1 }, evalSsaFunc(&f, &.{ all_ones | c.dirty_hi, 1 | c.dirty_hi })));
                    // Overflow wrap: all_ones + all_ones -> (all_ones - 1, 1)
                    try testing.expect(EvalResult.eql(.{ .ok = ((all_ones - 1) << 1) | 1 }, evalSsaFunc(&f, &.{ all_ones, all_ones })));
                },
                .sub => {
                    // Exact fit: all_ones - all_ones -> (0, 0)
                    try testing.expect(EvalResult.eql(.{ .ok = (0 << 1) | 0 }, evalSsaFunc(&f, &.{ all_ones | c.dirty_hi, all_ones | c.dirty_hi })));
                    // Underflow wrap: 0 - 1 -> (all_ones, 1)
                    try testing.expect(EvalResult.eql(.{ .ok = (all_ones << 1) | 1 }, evalSsaFunc(&f, &.{ 0 | c.dirty_hi, 1 | c.dirty_hi })));
                },
                .mul => {
                    // Exact fit: all_ones * 1 -> (all_ones, 0)
                    try testing.expect(EvalResult.eql(.{ .ok = (all_ones << 1) | 0 }, evalSsaFunc(&f, &.{ c.fit_a | c.dirty_hi, c.fit_b | c.dirty_hi })));
                    // Overflow wrap with masked result in 0..all_ones and ovf == 1
                    const expected_lo = (@as(u128, c.ovf_a) * @as(u128, c.ovf_b)) & all_ones;
                    try testing.expect(EvalResult.eql(.{ .ok = (@as(u64, @intCast(expected_lo)) << 1) | 1 }, evalSsaFunc(&f, &.{ c.ovf_a | c.dirty_hi, c.ovf_b | c.dirty_hi })));
                    // For u45, also test hi_nz-only overflow: (1 << 32) * (1 << 32) = 1 << 64 (hi == 1, lo == 0 <= all_ones)
                    if (c.ob == 45) {
                        const p32 = (@as(u64, 1) << 32);
                        try testing.expect(EvalResult.eql(.{ .ok = (0 << 1) | 1 }, evalSsaFunc(&f, &.{ p32 | c.dirty_hi, p32 | c.dirty_hi })));
                    }
                },
            }

            var cfg = try Cfg.compute(gpa, &f);
            defer cfg.deinit(gpa);
            var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
            defer isel_res.deinit(gpa);
            var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
            defer alloc.deinit(gpa);
        }
    }
}

test "Phase 24 AArch64: 3-byte packed host load/store preserves sentinel byte +3" {
    const gpa = testing.allocator;
    const t64: TargetConfig = .{ .ptr_bits = 64, .endian = .little };
    var f = Func.init("p24_packed3_rmw", t64);
    defer f.deinit(gpa);
    try f.addRetType(gpa, .i64);

    const bb0 = try f.addBlock(gpa);
    const p_in = try f.addBlockParam(gpa, bb0, .i32); // 24-bit initial word (bits 24..31 ignored)
    const p_mid = try f.addBlockParam(gpa, bb0, .i32); // new byte for bits 8..15

    // 4-byte slot where byte +3 holds sentinel 0xDE that must remain untouched.
    const slot = try f.addSlot(gpa, .{ .size = 4, .alignment = 4 });
    const base = try f.appendInst(gpa, bb0, .stack_addr, .ptr, .{ .slot_off = .{ .slot = slot, .off = 0 } });
    const flags = ir.MemFlags.fromAlign(1);
    const flags2 = ir.MemFlags.fromAlign(1);

    // Seed byte +3 with sentinel 0xDE.
    const sent = try f.addIconst(gpa, bb0, .i8, 0xDE);
    _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = base, .val = sent, .off = 3, .flags = flags } });

    // Store initial 3-byte host value (same IR as emitStoreHostInt host_bytes==3).
    const sh16 = try f.addIconst(gpa, bb0, .i32, 16);
    const init_lo = try f.appendInst(gpa, bb0, .trunc, .i16, .{ .un = .{ .a = p_in } });
    _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = base, .val = init_lo, .off = 0, .flags = flags } });
    const init_hi_s = try f.appendInst(gpa, bb0, .shr_u, .i32, .{ .bin = .{ .a = p_in, .b = sh16 } });
    const init_hi = try f.appendInst(gpa, bb0, .trunc, .i8, .{ .un = .{ .a = init_hi_s } });
    _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = base, .val = init_hi, .off = 2, .flags = flags2 } });

    // RMW bits 8..15 via 3-byte load + mask + or + 3-byte store (same IR as lowerPackedStore).
    const old_lo16 = try f.appendInst(gpa, bb0, .load, .i16, .{ .load = .{ .ptr = base, .off = 0, .flags = flags } });
    const old_lo32 = try f.appendInst(gpa, bb0, .zext, .i32, .{ .un = .{ .a = old_lo16 } });
    const old_hi8 = try f.appendInst(gpa, bb0, .load, .i8, .{ .load = .{ .ptr = base, .off = 2, .flags = flags2 } });
    const old_hi32 = try f.appendInst(gpa, bb0, .zext, .i32, .{ .un = .{ .a = old_hi8 } });
    const old_hi_s = try f.appendInst(gpa, bb0, .shl, .i32, .{ .bin = .{ .a = old_hi32, .b = sh16 } });
    const old24 = try f.appendInst(gpa, bb0, .bit_or, .i32, .{ .bin = .{ .a = old_lo32, .b = old_hi_s } });

    const clear_m = try f.addIconst(gpa, bb0, .i32, 0x00FF00FF);
    const cleared = try f.appendInst(gpa, bb0, .bit_and, .i32, .{ .bin = .{ .a = old24, .b = clear_m } });
    const m255 = try f.addIconst(gpa, bb0, .i32, 0xFF);
    const mid_m = try f.appendInst(gpa, bb0, .bit_and, .i32, .{ .bin = .{ .a = p_mid, .b = m255 } });
    const sh8 = try f.addIconst(gpa, bb0, .i32, 8);
    const placed = try f.appendInst(gpa, bb0, .shl, .i32, .{ .bin = .{ .a = mid_m, .b = sh8 } });
    const new24 = try f.appendInst(gpa, bb0, .bit_or, .i32, .{ .bin = .{ .a = cleared, .b = placed } });

    const new_lo = try f.appendInst(gpa, bb0, .trunc, .i16, .{ .un = .{ .a = new24 } });
    _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = base, .val = new_lo, .off = 0, .flags = flags } });
    const new_hi_s = try f.appendInst(gpa, bb0, .shr_u, .i32, .{ .bin = .{ .a = new24, .b = sh16 } });
    const new_hi = try f.appendInst(gpa, bb0, .trunc, .i8, .{ .un = .{ .a = new_hi_s } });
    _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = base, .val = new_hi, .off = 2, .flags = flags2 } });

    // Read full 32-bit word back to verify byte +3 sentinel is still 0xDE.
    const full32 = try f.appendInst(gpa, bb0, .load, .i32, .{ .load = .{ .ptr = base, .off = 0, .flags = ir.MemFlags.fromAlign(4) } });
    const ret64 = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = full32 } });
    _ = try f.addRet(gpa, bb0, &.{ret64});

    try verify_mod.verify(gpa, &f);

    // Initial 0xAA_123456 (upper byte 0xAA must be ignored), replace middle byte with 0xBC => 0xDE_12BC56.
    try testing.expect(EvalResult.eql(.{ .ok = 0xDE12BC56 }, evalSsaFunc(&f, &.{ 0xAA123456, 0x1BC })));
    // Initial 0x00_000001, replace middle byte with 0xFF => 0xDE_00FF01.
    try testing.expect(EvalResult.eql(.{ .ok = 0xDE00FF01 }, evalSsaFunc(&f, &.{ 0x00000001, 0xFF })));

    var cfg = try Cfg.compute(gpa, &f);
    defer cfg.deinit(gpa);
    var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
    defer isel_res.deinit(gpa);
    var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
    defer alloc.deinit(gpa);
}

test "Phase 24 AArch64: optional scalar equality diamond CFG (?u7 masked)" {
    const gpa = testing.allocator;
    const t64: TargetConfig = .{ .ptr_bits = 64, .endian = .little };
    for ([_]bool{ true, false }) |is_eq| {
        var f = Func.init(if (is_eq) "p24_opt_eq" else "p24_opt_ne", t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);

        const bb0 = try f.addBlock(gpa);
        const a_nn = try f.addBlockParam(gpa, bb0, .i1);
        const a_val = try f.addBlockParam(gpa, bb0, .i8);
        const b_nn = try f.addBlockParam(gpa, bb0, .i1);
        const b_val = try f.addBlockParam(gpa, bb0, .i8);

        const sa = try f.addSlot(gpa, .{ .size = 2, .alignment = 1 });
        const sb = try f.addSlot(gpa, .{ .size = 2, .alignment = 1 });
        const pa = try f.appendInst(gpa, bb0, .stack_addr, .ptr, .{ .slot_off = .{ .slot = sa, .off = 0 } });
        const pb = try f.appendInst(gpa, bb0, .stack_addr, .ptr, .{ .slot_off = .{ .slot = sb, .off = 0 } });
        const fl = ir.MemFlags.fromAlign(1);
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = pa, .val = a_val, .off = 0, .flags = fl } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = pb, .val = b_val, .off = 0, .flags = fl } });

        const same_tag = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = a_nn, .b = b_nn } });
        const both_nn = try f.appendInst(gpa, bb0, .bit_and, .i1, .{ .bin = .{ .a = a_nn, .b = b_nn } });
        const bb_pay = try f.addBlock(gpa);
        const bb_tag = try f.addBlock(gpa);
        const bb_merge = try f.addBlock(gpa);
        const res_p = try f.addBlockParam(gpa, bb_merge, .i1);
        _ = try f.addBrIf(gpa, bb0, both_nn, bb_pay, &.{}, bb_tag, &.{});

        // Tag-only path.
        const tag_res = if (is_eq) same_tag else blk: {
            const one = try f.addIconst(gpa, bb_tag, .i1, 1);
            break :blk try f.appendInst(gpa, bb_tag, .bit_xor, .i1, .{ .bin = .{ .a = same_tag, .b = one } });
        };
        _ = try f.addJmp(gpa, bb_tag, bb_merge, &.{tag_res});

        // Payload path: mask to u7 (0x7F) before comparison.
        const a_ld = try f.appendInst(gpa, bb_pay, .load, .i8, .{ .load = .{ .ptr = pa, .off = 0, .flags = fl } });
        const b_ld = try f.appendInst(gpa, bb_pay, .load, .i8, .{ .load = .{ .ptr = pb, .off = 0, .flags = fl } });
        const m7 = try f.addIconst(gpa, bb_pay, .i8, 0x7F);
        const a_m = try f.appendInst(gpa, bb_pay, .bit_and, .i8, .{ .bin = .{ .a = a_ld, .b = m7 } });
        const b_m = try f.appendInst(gpa, bb_pay, .bit_and, .i8, .{ .bin = .{ .a = b_ld, .b = m7 } });
        const pay_res = try f.appendInst(gpa, bb_pay, .icmp, .i1, .{
            .icmp = .{ .cond = if (is_eq) .eq else .ne, .a = a_m, .b = b_m },
        });
        _ = try f.addJmp(gpa, bb_pay, bb_merge, &.{pay_res});

        const out64 = try f.appendInst(gpa, bb_merge, .zext, .i64, .{ .un = .{ .a = res_p } });
        _ = try f.addRet(gpa, bb_merge, &.{out64});

        try verify_mod.verify(gpa, &f);

        const eq_val: u64 = if (is_eq) 1 else 0;
        const ne_val: u64 = if (is_eq) 0 else 1;

        // null vs null (different poison payloads must NOT be compared)
        try testing.expect(EvalResult.eql(.{ .ok = eq_val }, evalSsaFunc(&f, &.{ 0, 0xAA, 0, 0x55 })));
        // null vs Some(42)
        try testing.expect(EvalResult.eql(.{ .ok = ne_val }, evalSsaFunc(&f, &.{ 0, 42, 1, 42 })));
        // Some(42) vs null
        try testing.expect(EvalResult.eql(.{ .ok = ne_val }, evalSsaFunc(&f, &.{ 1, 42, 0, 42 })));
        // Some(0x85) vs Some(0x05) -> both equal 5 as u7
        try testing.expect(EvalResult.eql(.{ .ok = eq_val }, evalSsaFunc(&f, &.{ 1, 0x85, 1, 0x05 })));
        // Some(5) vs Some(6)
        try testing.expect(EvalResult.eql(.{ .ok = ne_val }, evalSsaFunc(&f, &.{ 1, 5, 1, 6 })));

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
    }
}

test "Phase 25 AArch64: error_name lazy_sym table lookup selects cleanly" {
    const gpa = testing.allocator;
    const target: ir.TargetConfig = .{};
    var f = Func.init("error_name_p25", target);
    defer f.deinit(gpa);

    try f.addRetType(gpa, .ptr);
    try f.addRetType(gpa, .i64);
    const bb0 = try f.addBlock(gpa);
    const err_p = try f.addBlockParam(gpa, bb0, .i16);

    const lazy_id = try f.addLazySym(gpa, 1, 42);
    // Deduplication: adding the same (kind, ty) must return the same dense id.
    try testing.expectEqual(lazy_id, try f.addLazySym(gpa, 1, 42));
    // Distinct kind must allocate a distinct id.
    try testing.expect(lazy_id != try f.addLazySym(gpa, 0, 42));

    const err_i64 = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = err_p } });
    const base = try f.appendInst(gpa, bb0, .sym_addr, .ptr, .{ .sym = .{ .kind = .lazy_sym, .id = lazy_id } });
    const sh2 = try f.addIconst(gpa, bb0, .i64, 2);
    const entry_off = try f.appendInst(gpa, bb0, .shl, .i64, .{ .bin = .{ .a = err_i64, .b = sh2 } });
    const entry_ptr = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = base, .b = entry_off } });
    const start_u32 = try f.appendInst(gpa, bb0, .load, .i32, .{ .load = .{ .ptr = entry_ptr, .off = 0, .flags = ir.MemFlags.fromAlign(4) } });
    const end_u32 = try f.appendInst(gpa, bb0, .load, .i32, .{ .load = .{ .ptr = entry_ptr, .off = 4, .flags = ir.MemFlags.fromAlign(4) } });
    const start_i64 = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = start_u32 } });
    const name_ptr = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = base, .b = start_i64 } });
    const one = try f.addIconst(gpa, bb0, .i32, 1);
    const end_m1 = try f.appendInst(gpa, bb0, .sub, .i32, .{ .bin = .{ .a = end_u32, .b = one } });
    const len_u32 = try f.appendInst(gpa, bb0, .sub, .i32, .{ .bin = .{ .a = end_m1, .b = start_u32 } });
    const name_len = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = len_u32 } });
    _ = try f.addRet(gpa, bb0, &.{ name_ptr, name_len });

    try verify_mod.verify(gpa, &f);

    var cfg = try Cfg.compute(gpa, &f);
    defer cfg.deinit(gpa);
    var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
    defer isel_res.deinit(gpa);
    try testing.expectEqual(@as(usize, 1), isel_res.syms.items.len);
    try testing.expectEqual(ir.SymKind.lazy_sym, isel_res.syms.items[0].kind);
    try testing.expectEqual(lazy_id, isel_res.syms.items[0].id);
    var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
    defer alloc.deinit(gpa);
}

test "Phase 25 AArch64: tag_name branchless select chain over uav slices" {
    const gpa = testing.allocator;
    const target: ir.TargetConfig = .{};
    var f = Func.init("tag_name_p25", target);
    defer f.deinit(gpa);

    try f.addRetType(gpa, .ptr);
    try f.addRetType(gpa, .i64);
    const bb0 = try f.addBlock(gpa);
    const tag_p = try f.addBlockParam(gpa, bb0, .i8);

    const uav0 = try f.addUav(gpa, 100, 200);
    const uav1 = try f.addUav(gpa, 101, 201);
    const uav2 = try f.addUav(gpa, 102, 202);
    var acc_ptr = try f.appendInst(gpa, bb0, .sym_addr, .ptr, .{ .sym = .{ .kind = .uav, .id = uav0 } });
    var acc_len = try f.addIconst(gpa, bb0, .i64, 3);

    const cands = [_]struct { tag: u64, uav: u32, len: u64 }{
        .{ .tag = 1, .uav = uav1, .len = 5 },
        .{ .tag = 2, .uav = uav2, .len = 7 },
    };
    for (cands) |cand| {
        const cp = try f.appendInst(gpa, bb0, .sym_addr, .ptr, .{ .sym = .{ .kind = .uav, .id = cand.uav } });
        const cl = try f.addIconst(gpa, bb0, .i64, cand.len);
        const ct = try f.addIconst(gpa, bb0, .i8, cand.tag);
        const is_eq = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = tag_p, .b = ct } });
        acc_ptr = try f.appendInst(gpa, bb0, .select, .ptr, .{ .select = .{ .cond = is_eq, .t = cp, .f = acc_ptr } });
        acc_len = try f.appendInst(gpa, bb0, .select, .i64, .{ .select = .{ .cond = is_eq, .t = cl, .f = acc_len } });
    }
    _ = try f.addRet(gpa, bb0, &.{ acc_ptr, acc_len });

    try verify_mod.verify(gpa, &f);

    var cfg = try Cfg.compute(gpa, &f);
    defer cfg.deinit(gpa);
    var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
    defer isel_res.deinit(gpa);
    try testing.expectEqual(@as(usize, 3), isel_res.syms.items.len);
    var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
    defer alloc.deinit(gpa);
}

test "Phase 25 AArch64: signed i7 canonicalization matches LEB128 sign extension and fits check" {
    const gpa = testing.allocator;
    const target: ir.TargetConfig = .{};
    var f = Func.init("i7_leb128_p25", target);
    defer f.deinit(gpa);

    try f.addRetType(gpa, .i64);
    const bb0 = try f.addBlock(gpa);
    const raw_byte = try f.addBlockParam(gpa, bb0, .i8);
    // Shift amount simulating `bits_overflowed` in `takeLeb128` (in 0..6)
    const ovf_sh = try f.addBlockParam(gpa, bb0, .i8);
    const rem_sh = try f.addBlockParam(gpa, bb0, .i8);

    // Canonicalize raw byte -> i7 via `(x << 1) >>s 1`.
    const c1 = try f.addIconst(gpa, bb0, .i8, 1);
    const c6 = try f.addIconst(gpa, bb0, .i8, 6);
    const shl1 = try f.appendInst(gpa, bb0, .shl, .i8, .{ .bin = .{ .a = raw_byte, .b = c1 } });
    const bits = try f.appendInst(gpa, bb0, .shr_s, .i8, .{ .bin = .{ .a = shl1, .b = c1 } });

    // `shifted_bits: i7 = bits << ovf_sh`, re-canonicalized to i7.
    const sh_raw = try f.appendInst(gpa, bb0, .shl, .i8, .{ .bin = .{ .a = bits, .b = ovf_sh } });
    const sh_l1 = try f.appendInst(gpa, bb0, .shl, .i8, .{ .bin = .{ .a = sh_raw, .b = c1 } });
    const shifted = try f.appendInst(gpa, bb0, .shr_s, .i8, .{ .bin = .{ .a = sh_l1, .b = c1 } });

    const value_sign = try f.appendInst(gpa, bb0, .shr_s, .i8, .{ .bin = .{ .a = shifted, .b = c6 } });
    const bits_sign = try f.appendInst(gpa, bb0, .shr_s, .i8, .{ .bin = .{ .a = bits, .b = rem_sh } });
    const fits = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = bits_sign, .b = value_sign } });

    // Pack `(fits << 8) | (value_sign & 0xff)` for verification.
    const fits64 = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = fits } });
    const sh8 = try f.addIconst(gpa, bb0, .i64, 8);
    const hi = try f.appendInst(gpa, bb0, .shl, .i64, .{ .bin = .{ .a = fits64, .b = sh8 } });
    const lo = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = value_sign } });
    const out = try f.appendInst(gpa, bb0, .bit_or, .i64, .{ .bin = .{ .a = hi, .b = lo } });
    _ = try f.addRet(gpa, bb0, &.{out});

    try verify_mod.verify(gpa, &f);

    // raw=0x7F (i7 = -1), ovf=3 (4 bits remaining): shifted=-8 -> value_sign=-1, bits_sign=-1 -> fits=1
    try testing.expect(EvalResult.eql(.{ .ok = (1 << 8) | 0xFF }, evalSsaFunc(&f, &.{ 0x7F, 3, 4 })));
    // raw=0xFF (dirty MSB, still i7 = -1): must match 0x7F!
    try testing.expect(EvalResult.eql(.{ .ok = (1 << 8) | 0xFF }, evalSsaFunc(&f, &.{ 0xFF, 3, 4 })));
    // raw=0x80 (dirty MSB, i7 = 0): value_sign=0, bits_sign=0 -> fits=1
    try testing.expect(EvalResult.eql(.{ .ok = (1 << 8) | 0x00 }, evalSsaFunc(&f, &.{ 0x80, 3, 4 })));
    // raw=0x3F (i7 = 63), ovf=3 (4 bits remaining): bit3=1 so value_sign=-1, bits_sign=3 -> fits=0
    try testing.expect(EvalResult.eql(.{ .ok = (0 << 8) | 0xFF }, evalSsaFunc(&f, &.{ 0x3F, 3, 4 })));
    // raw=0x07 (i7 = 7), ovf=3: bit3=0 -> value_sign=0, bits_sign=0 -> fits=1
    try testing.expect(EvalResult.eql(.{ .ok = (1 << 8) | 0x00 }, evalSsaFunc(&f, &.{ 0x07, 3, 4 })));

    var cfg = try Cfg.compute(gpa, &f);
    defer cfg.deinit(gpa);
    var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
    defer isel_res.deinit(gpa);
    var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
    defer alloc.deinit(gpa);
}

test "Phase 25 Round 2: verify rejects out-of-bounds lazy_sym and i7 canon equality/abs" {
    const gpa = testing.allocator;
    const target: ir.TargetConfig = .{};

    // Out-of-bounds `.lazy_sym` id must fail verification with `error.InvalidInstRef`.
    {
        var f = Func.init("bad_lazy_sym_p25r2", target);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .ptr);
        const bb0 = try f.addBlock(gpa);
        const p = try f.appendInst(gpa, bb0, .sym_addr, .ptr, .{ .sym = .{ .kind = .lazy_sym, .id = 0 } });
        _ = try f.addRet(gpa, bb0, &.{p});
        try testing.expectError(error.InvalidInstRef, verify_mod.verify(gpa, &f));
    }

    // `i7` canonicalization equality: dirty-MSB `0xFF` (-1) equals clean `0x7F` (-1),
    // and `abs` on canonicalized `i7` returns exact magnitude including `abs(-64) == 64`.
    {
        var f = Func.init("i7_canon_eq_abs_p25r2", target);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb0 = try f.addBlock(gpa);
        const raw_a = try f.addBlockParam(gpa, bb0, .i8);
        const raw_b = try f.addBlockParam(gpa, bb0, .i8);

        const c1 = try f.addIconst(gpa, bb0, .i8, 1);
        const c0 = try f.addIconst(gpa, bb0, .i8, 0);
        const a_shl = try f.appendInst(gpa, bb0, .shl, .i8, .{ .bin = .{ .a = raw_a, .b = c1 } });
        const a_c = try f.appendInst(gpa, bb0, .shr_s, .i8, .{ .bin = .{ .a = a_shl, .b = c1 } });
        const b_shl = try f.appendInst(gpa, bb0, .shl, .i8, .{ .bin = .{ .a = raw_b, .b = c1 } });
        const b_c = try f.appendInst(gpa, bb0, .shr_s, .i8, .{ .bin = .{ .a = b_shl, .b = c1 } });

        const eq = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = a_c, .b = b_c } });
        const is_neg = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .slt, .a = a_c, .b = c0 } });
        const neg_a = try f.appendInst(gpa, bb0, .neg, .i8, .{ .un = .{ .a = a_c } });
        const abs_a = try f.appendInst(gpa, bb0, .select, .i8, .{ .select = .{ .cond = is_neg, .t = neg_a, .f = a_c } });

        const eq64 = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = eq } });
        const sh8 = try f.addIconst(gpa, bb0, .i64, 8);
        const hi = try f.appendInst(gpa, bb0, .shl, .i64, .{ .bin = .{ .a = eq64, .b = sh8 } });
        const lo = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = abs_a } });
        const out = try f.appendInst(gpa, bb0, .bit_or, .i64, .{ .bin = .{ .a = hi, .b = lo } });
        _ = try f.addRet(gpa, bb0, &.{out});

        try verify_mod.verify(gpa, &f);

        // 0x7F (-1) vs 0xFF (-1): equal=1, abs=1
        try testing.expect(EvalResult.eql(.{ .ok = (1 << 8) | 1 }, evalSsaFunc(&f, &.{ 0x7F, 0xFF })));
        // 0xC0 (-64) vs 0x40 (-64): equal=1, abs=64
        try testing.expect(EvalResult.eql(.{ .ok = (1 << 8) | 64 }, evalSsaFunc(&f, &.{ 0xC0, 0x40 })));
        // 0xBF (63) vs 0x7F (-1): equal=0, abs=63
        try testing.expect(EvalResult.eql(.{ .ok = (0 << 8) | 63 }, evalSsaFunc(&f, &.{ 0xBF, 0x7F })));
    }
}

test "Phase 26 AArch64: odd-width pair load/store and byte_swap (u72, u80, u120, u128)" {
    const gpa = testing.allocator;
    const t64: ir.TargetConfig = .{ .ptr_bits = 64, .endian = .little };

    const emitLoadBytesToU64 = struct {
        fn call(
            f: *Func,
            a: std.mem.Allocator,
            bb: ir.BlockId,
            ptr_id: ir.InstId,
            base_off: i32,
            byte_count: u64,
        ) !ir.InstId {
            var off: u64 = 0;
            var acc: ?ir.InstId = null;
            while (off < byte_count) {
                const rem = byte_count - off;
                const chunk: u64, const sty: ir.ScalarType = if (rem >= 8)
                    .{ 8, .i64 }
                else if (rem >= 4)
                    .{ 4, .i32 }
                else if (rem >= 2)
                    .{ 2, .i16 }
                else
                    .{ 1, .i8 };
                const raw = try f.appendInst(a, bb, .load, sty, .{
                    .load = .{ .ptr = ptr_id, .off = base_off + @as(i32, @intCast(off)), .flags = ir.MemFlags.fromAlign(1) },
                });
                const ext = if (sty == .i64)
                    raw
                else
                    try f.appendInst(a, bb, .zext, .i64, .{ .un = .{ .a = raw } });
                const part = if (off == 0) ext else blk: {
                    const sh_c = try f.addIconst(a, bb, .i64, off * 8);
                    break :blk try f.appendInst(a, bb, .shl, .i64, .{ .bin = .{ .a = ext, .b = sh_c } });
                };
                acc = if (acc) |prev|
                    try f.appendInst(a, bb, .bit_or, .i64, .{ .bin = .{ .a = prev, .b = part } })
                else
                    part;
                off += chunk;
            }
            return acc.?;
        }
    }.call;

    const emitStoreU64Bytes = struct {
        fn call(
            f: *Func,
            a: std.mem.Allocator,
            bb: ir.BlockId,
            ptr_id: ir.InstId,
            base_off: i32,
            val: ir.InstId,
            byte_count: u64,
        ) !void {
            var off: u64 = 0;
            while (off < byte_count) {
                const rem = byte_count - off;
                const chunk: u64, const sty: ir.ScalarType = if (rem >= 8)
                    .{ 8, .i64 }
                else if (rem >= 4)
                    .{ 4, .i32 }
                else if (rem >= 2)
                    .{ 2, .i16 }
                else
                    .{ 1, .i8 };
                const shifted = if (off == 0) val else blk: {
                    const sh_c = try f.addIconst(a, bb, .i64, off * 8);
                    break :blk try f.appendInst(a, bb, .shr_u, .i64, .{ .bin = .{ .a = val, .b = sh_c } });
                };
                const part = if (sty == .i64)
                    shifted
                else
                    try f.appendInst(a, bb, .trunc, sty, .{ .un = .{ .a = shifted } });
                _ = try f.appendInst(a, bb, .store, .void, .{
                    .store = .{ .ptr = ptr_id, .val = part, .off = base_off + @as(i32, @intCast(off)), .flags = ir.MemFlags.fromAlign(1) },
                });
                off += chunk;
            }
        }
    }.call;

    const emitCanonHi = struct {
        fn call(f: *Func, a: std.mem.Allocator, bb: ir.BlockId, hi: ir.InstId, bits: u16, signed: bool) !ir.InstId {
            if (bits == 128) return hi;
            const hi_bits: u6 = @intCast(bits - 64);
            if (!signed) {
                const mask: u64 = (@as(u64, 1) << hi_bits) - 1;
                const m_c = try f.addIconst(a, bb, .i64, mask);
                return f.appendInst(a, bb, .bit_and, .i64, .{ .bin = .{ .a = hi, .b = m_c } });
            }
            const sh: u64 = 64 - @as(u64, hi_bits);
            const sh_c = try f.addIconst(a, bb, .i64, sh);
            const tmp = try f.appendInst(a, bb, .shl, .i64, .{ .bin = .{ .a = hi, .b = sh_c } });
            return f.appendInst(a, bb, .shr_s, .i64, .{ .bin = .{ .a = tmp, .b = sh_c } });
        }
    }.call;

    // 1. Odd-width pair store + load with sentinel guard bytes after defined width.
    const rw_specs = [_]struct {
        name: []const u8,
        bits: u16,
        signed: bool,
        in_hi: u64,
        expect_hi: u64,
    }{
        .{ .name = "p26_rw_u72", .bits = 72, .signed = false, .in_hi = 0xDEAD_BEEF_CAFE_00AB, .expect_hi = 0xAB },
        .{ .name = "p26_rw_i80", .bits = 80, .signed = true, .in_hi = 0x0000_0000_0000_8001, .expect_hi = 0xFFFF_FFFF_FFFF_8001 },
        .{ .name = "p26_rw_u88", .bits = 88, .signed = false, .in_hi = 0xFFFF_FFFF_FF_112233, .expect_hi = 0x0000_0000_00_112233 },
        .{ .name = "p26_rw_u104", .bits = 104, .signed = false, .in_hi = 0xFFFFFF_1122334455, .expect_hi = 0x000000_1122334455 },
        .{ .name = "p26_rw_u112", .bits = 112, .signed = false, .in_hi = 0xFFFF_112233445566, .expect_hi = 0x0000_112233445566 },
        .{ .name = "p26_rw_u120", .bits = 120, .signed = false, .in_hi = 0xFF_11223344556677, .expect_hi = 0x00_11223344556677 },
        .{ .name = "p26_rw_i65", .bits = 65, .signed = true, .in_hi = 0x0000_0000_0000_00FE, .expect_hi = 0x0000_0000_0000_0000 },
        .{ .name = "p26_rw_i65_neg", .bits = 65, .signed = true, .in_hi = 0x0000_0000_0000_0001, .expect_hi = 0xFFFF_FFFF_FFFF_FFFF },
    };
    for (rw_specs) |spec| {
        const hi_bytes: u64 = (@as(u64, spec.bits - 64) + 7) / 8;
        var f = Func.init(spec.name, t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb = try f.addBlock(gpa);
        const in_lo = try f.addBlockParam(gpa, bb, .i64);
        const in_hi = try f.addBlockParam(gpa, bb, .i64);

        const ss0 = try f.addSlot(gpa, .{ .size = 16, .alignment = 16 });
        const slot = try f.appendInst(gpa, bb, .stack_addr, .ptr, .{ .slot_off = .{ .slot = ss0, .off = 0 } });
        // Pre-fill upper 8 bytes with sentinel 0xCC so untouched tail bytes are verifiable.
        const sent = try f.addIconst(gpa, bb, .i64, 0xCCCC_CCCC_CCCC_CCCC);
        _ = try f.appendInst(gpa, bb, .store, .void, .{
            .store = .{ .ptr = slot, .val = sent, .off = 8, .flags = ir.MemFlags.fromAlign(8) },
        });
        _ = try f.appendInst(gpa, bb, .store, .void, .{
            .store = .{ .ptr = slot, .val = in_lo, .off = 0, .flags = ir.MemFlags.fromAlign(8) },
        });
        const hi_store_c = try emitCanonHi(&f, gpa, bb, in_hi, spec.bits, spec.signed);
        try emitStoreU64Bytes(&f, gpa, bb, slot, 8, hi_store_c, hi_bytes);

        const raw_hi = try emitLoadBytesToU64(&f, gpa, bb, slot, 8, hi_bytes);
        const loaded_hi = try emitCanonHi(&f, gpa, bb, raw_hi, spec.bits, spec.signed);
        // Check that sentinel bytes at [8 + hi_bytes .. 16] were never overwritten.
        const raw_q = try f.appendInst(gpa, bb, .load, .i64, .{
            .load = .{ .ptr = slot, .off = 8, .flags = ir.MemFlags.fromAlign(8) },
        });
        const keep_mask: u64 = if (hi_bytes == 8) 0 else (@as(u64, 0xFFFF_FFFF_FFFF_FFFF) << @intCast(hi_bytes * 8));
        const km_c = try f.addIconst(gpa, bb, .i64, keep_mask);
        const tail_actual = try f.appendInst(gpa, bb, .bit_and, .i64, .{ .bin = .{ .a = raw_q, .b = km_c } });
        const tail_expect = try f.addIconst(gpa, bb, .i64, 0xCCCC_CCCC_CCCC_CCCC & keep_mask);
        const tail_ok = try f.appendInst(gpa, bb, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = tail_actual, .b = tail_expect } });
        const zero = try f.addIconst(gpa, bb, .i64, 0xBAD);
        const out = try f.appendInst(gpa, bb, .select, .i64, .{ .select = .{ .cond = tail_ok, .t = loaded_hi, .f = zero } });
        _ = try f.addRet(gpa, bb, &.{out});

        try verify_mod.verify(gpa, &f);
        try testing.expect(EvalResult.eql(.{ .ok = spec.expect_hi }, evalSsaFunc(&f, &.{ 0x0123_4567_89AB_CDEF, spec.in_hi })));

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
    }

    // 2. Pair byte_swap for u72, u80, u120, u128 (with junk upper bits in hi for < 128).
    const bswap_specs = [_]struct {
        name: []const u8,
        bits: u16,
        in_lo: u64,
        in_hi: u64,
        exp_lo: u64,
        exp_hi: u64,
    }{
        .{
            .name = "p26_bswap_u72",
            .bits = 72,
            .in_lo = 0x1122_3344_5566_7788,
            .in_hi = 0xDEAD_BEEF_CAFE_BFAA,
            .exp_lo = 0x7766_5544_3322_11AA,
            .exp_hi = 0x0000_0000_0000_0088,
        },
        .{
            .name = "p26_bswap_u80",
            .bits = 80,
            .in_lo = 0x1122_3344_5566_7788,
            .in_hi = 0xDEAD_BEEF_CAFE_99AA,
            .exp_lo = 0x6655_4433_2211_AA99,
            .exp_hi = 0x0000_0000_0000_8877,
        },
        .{
            .name = "p26_bswap_u120",
            .bits = 120,
            .in_lo = 0x1122_3344_5566_7788,
            .in_hi = 0xFF_99AA_BBCC_DDEE00,
            .exp_lo = 0x1100_EEDD_CCBB_AA99,
            .exp_hi = 0x0088_7766_5544_3322,
        },
        .{
            .name = "p26_bswap_u128",
            .bits = 128,
            .in_lo = 0x1122_3344_5566_7788,
            .in_hi = 0x99AA_BBCC_DDEE_FF00,
            .exp_lo = 0x00FF_EEDD_CCBB_AA99,
            .exp_hi = 0x8877_6655_4433_2211,
        },
    };
    for (bswap_specs) |spec| {
        var f = Func.init(spec.name, t64);
        defer f.deinit(gpa);
        try f.addRetType(gpa, .i64);
        const bb = try f.addBlock(gpa);
        const in_lo = try f.addBlockParam(gpa, bb, .i64);
        const in_hi = try f.addBlockParam(gpa, bb, .i64);
        const want_hi = try f.addBlockParam(gpa, bb, .i1);

        const new_lo_full = try f.appendInst(gpa, bb, .bswap, .i64, .{ .un = .{ .a = in_hi } });
        const new_hi_full = try f.appendInst(gpa, bb, .bswap, .i64, .{ .un = .{ .a = in_lo } });
        var out_lo = new_lo_full;
        var out_hi = new_hi_full;
        if (spec.bits < 128) {
            const shift: u64 = 128 - @as(u64, spec.bits);
            const inv_shift: u64 = 64 - shift;
            const sh_c = try f.addIconst(gpa, bb, .i64, shift);
            const inv_c = try f.addIconst(gpa, bb, .i64, inv_shift);
            const lo_part = try f.appendInst(gpa, bb, .shr_u, .i64, .{ .bin = .{ .a = new_lo_full, .b = sh_c } });
            const carry = try f.appendInst(gpa, bb, .shl, .i64, .{ .bin = .{ .a = new_hi_full, .b = inv_c } });
            out_lo = try f.appendInst(gpa, bb, .bit_or, .i64, .{ .bin = .{ .a = lo_part, .b = carry } });
            out_hi = try f.appendInst(gpa, bb, .shr_u, .i64, .{ .bin = .{ .a = new_hi_full, .b = sh_c } });
        }
        const out = try f.appendInst(gpa, bb, .select, .i64, .{ .select = .{ .cond = want_hi, .t = out_hi, .f = out_lo } });
        _ = try f.addRet(gpa, bb, &.{out});

        try verify_mod.verify(gpa, &f);
        try testing.expect(EvalResult.eql(.{ .ok = spec.exp_lo }, evalSsaFunc(&f, &.{ spec.in_lo, spec.in_hi, 0 })));
        try testing.expect(EvalResult.eql(.{ .ok = spec.exp_hi }, evalSsaFunc(&f, &.{ spec.in_lo, spec.in_hi, 1 })));

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
    }
}

test "Phase 27 AArch64: C.8 odd-ngrn padding param aligns GP pair to even register pair" {
    const gpa = testing.allocator;
    const t64: TargetConfig = .{ .ptr_bits = 64, .endian = .little };
    const A64Op = a64_isel.A64Op;

    // Case 1: 1 prior GP arg (x0), 1 unused .i64 pad (x1), 16B GP pair (x2, x3).
    {
        var f = Func.init("p27_c8_odd_ngrn_x2_x3", t64);
        defer f.deinit(gpa);
        f.abi_cc = .auto;
        try f.addRetType(gpa, .i64);

        const bb0 = try f.addBlock(gpa);
        const bb1 = try f.addBlock(gpa);
        const p0 = try f.addBlockParam(gpa, bb0, .i64);
        const pad = try f.addBlockParam(gpa, bb0, .i64);
        const lo = try f.addBlockParam(gpa, bb0, .i64);
        const hi = try f.addBlockParam(gpa, bb0, .i64);
        _ = pad;
        _ = try f.addJmp(gpa, bb0, bb1, &.{});

        const s0 = try f.appendInst(gpa, bb1, .add, .i64, .{ .bin = .{ .a = p0, .b = lo } });
        const s1 = try f.appendInst(gpa, bb1, .add, .i64, .{ .bin = .{ .a = s0, .b = hi } });
        _ = try f.addRet(gpa, bb1, &.{s1});

        // Verify simplify_cfg preserves the unused entry block padding parameter.
        _ = try simplify_cfg.run(gpa, &f);
        try verify_mod.verify(gpa, &f);
        try testing.expectEqual(@as(usize, 4), f.blockConst(ir.BlockId.fromIndex(0)).params.items.len);

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);

        var saw_entry_args = false;
        for (isel_res.vfunc.insts.items) |mi| {
            const op: A64Op = @fromBackingInt(@intCast(mi.arch_op));
            if (op == .entry_args) {
                saw_entry_args = true;
                try testing.expectEqual(@as(usize, 4), mi.operands.len);
                const expected = [_]mach.PhysReg{
                    a64_target.gp.x0,
                    a64_target.gp.x1,
                    a64_target.gp.x2,
                    a64_target.gp.x3,
                };
                for (expected, 0..) |exp_reg, idx| {
                    const vop = isel_res.vfunc.operands.items[mi.operands.start + idx];
                    try testing.expect(vop.constraint == .fixed and vop.constraint.fixed == exp_reg);
                    try testing.expectEqual(exp_reg, alloc.operand_regs[mi.operands.start + idx]);
                }
            }
        }
        try testing.expect(saw_entry_args);
    }

    // Case 2: 7 prior GP args (x0..x6), 1 unused .i64 pad (x7) -> ngrn == 8, pair spills to stack.
    {
        var f = Func.init("p27_c8_odd_ngrn_spill", t64);
        defer f.deinit(gpa);
        f.abi_cc = .auto;
        try f.addRetType(gpa, .i64);

        const bb0 = try f.addBlock(gpa);
        var p0: ir.InstId = .none;
        for (0..7) |i| {
            const p = try f.addBlockParam(gpa, bb0, .i64);
            if (i == 0) p0 = p;
        }
        // Padding param consumes x7 so the 16B pair spills to incoming stack offset 0.
        const pad = try f.addBlockParam(gpa, bb0, .i64);
        _ = pad;

        const arg_p = try f.appendInst(gpa, bb0, .arg_addr, .ptr, .{ .param_index = 0 });
        const lo = try f.appendInst(gpa, bb0, .load, .i64, .{
            .load = .{ .ptr = arg_p, .off = 0, .flags = ir.MemFlags.fromAlign(16) },
        });
        const hi = try f.appendInst(gpa, bb0, .load, .i64, .{
            .load = .{ .ptr = arg_p, .off = 8, .flags = ir.MemFlags.fromAlign(8) },
        });
        const s0 = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = p0, .b = lo } });
        const s1 = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = s0, .b = hi } });
        _ = try f.addRet(gpa, bb0, &.{s1});

        _ = try simplify_cfg.run(gpa, &f);
        try verify_mod.verify(gpa, &f);
        try testing.expectEqual(@as(usize, 8), f.blockConst(ir.BlockId.fromIndex(0)).params.items.len);

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);

        var saw_entry_args = false;
        var saw_arg_addr = false;
        for (isel_res.vfunc.insts.items) |mi| {
            const op: A64Op = @fromBackingInt(@intCast(mi.arch_op));
            if (op == .entry_args) {
                saw_entry_args = true;
                try testing.expectEqual(@as(usize, 8), mi.operands.len);
                const op7 = isel_res.vfunc.operands.items[mi.operands.start + 7];
                try testing.expect(op7.constraint == .fixed and op7.constraint.fixed == a64_target.gp.x7);
                try testing.expectEqual(a64_target.gp.x7, alloc.operand_regs[mi.operands.start + 7]);
            } else if (op == .arg_addr) {
                saw_arg_addr = true;
                try testing.expectEqual(@as(u32, 0), mi.payload);
            }
        }
        try testing.expect(saw_entry_args);
        try testing.expect(saw_arg_addr);
    }
}

test "Phase 28 AArch64: aapcs64 non-HFA 16B aggregate params (f80.Abi / f128.Abi)" {
    const gpa = testing.allocator;
    const t64: TargetConfig = .{ .ptr_bits = 64, .endian = .little };
    const A64Op = a64_isel.A64Op;

    // Two 16B 8B-aligned non-HFA aapcs64 params (a: f128.Abi, b: f80.Abi) unpacked
    // from (x0, x1) and (x2, x3) into stack slots, then fields loaded and combined.
    {
        var f = Func.init("p28_aapcs64_f128_f80_abi", t64);
        defer f.deinit(gpa);
        f.abi_cc = .aapcs64;
        try f.addRetType(gpa, .i64);

        const bb0 = try f.addBlock(gpa);
        const a_lo = try f.addBlockParam(gpa, bb0, .i64);
        const a_hi = try f.addBlockParam(gpa, bb0, .i64);
        const b_lo = try f.addBlockParam(gpa, bb0, .i64);
        const b_hi = try f.addBlockParam(gpa, bb0, .i64);

        const flags8 = ir.MemFlags.fromAlign(8);
        const slot_a = try f.addSlot(gpa, .{ .size = 16, .alignment = 8 });
        const ptr_a = try f.appendInst(gpa, bb0, .stack_addr, .ptr, .{ .slot_off = .{ .slot = slot_a, .off = 0 } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = ptr_a, .val = a_lo, .off = 0, .flags = flags8 } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = ptr_a, .val = a_hi, .off = 8, .flags = flags8 } });

        // f80.Abi: extern struct { mantissa: u64, exponent: u16 } (16B, align 8)
        const slot_b = try f.addSlot(gpa, .{ .size = 16, .alignment = 8 });
        const ptr_b = try f.appendInst(gpa, bb0, .stack_addr, .ptr, .{ .slot_off = .{ .slot = slot_b, .off = 0 } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = ptr_b, .val = b_lo, .off = 0, .flags = flags8 } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = ptr_b, .val = b_hi, .off = 8, .flags = flags8 } });

        const a0 = try f.appendInst(gpa, bb0, .load, .i64, .{ .load = .{ .ptr = ptr_a, .off = 0, .flags = flags8 } });
        const a1 = try f.appendInst(gpa, bb0, .load, .i64, .{ .load = .{ .ptr = ptr_a, .off = 8, .flags = flags8 } });
        const b0 = try f.appendInst(gpa, bb0, .load, .i64, .{ .load = .{ .ptr = ptr_b, .off = 0, .flags = flags8 } });
        const b_exp16 = try f.appendInst(gpa, bb0, .load, .i16, .{ .load = .{ .ptr = ptr_b, .off = 8, .flags = ir.MemFlags.fromAlign(2) } });
        const b_exp = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = b_exp16 } });

        const s0 = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = a0, .b = a1 } });
        const s1 = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = b0, .b = b_exp } });
        const s2 = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = s0, .b = s1 } });
        _ = try f.addRet(gpa, bb0, &.{s2});

        try verify_mod.verify(gpa, &f);

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);

        var saw_entry_args = false;
        for (isel_res.vfunc.insts.items) |mi| {
            const op: A64Op = @fromBackingInt(@intCast(mi.arch_op));
            if (op == .entry_args) {
                saw_entry_args = true;
                try testing.expectEqual(@as(usize, 4), mi.operands.len);
                const expected = [_]mach.PhysReg{
                    a64_target.gp.x0,
                    a64_target.gp.x1,
                    a64_target.gp.x2,
                    a64_target.gp.x3,
                };
                for (expected, 0..) |exp_reg, idx| {
                    const vop = isel_res.vfunc.operands.items[mi.operands.start + idx];
                    try testing.expect(vop.constraint == .fixed and vop.constraint.fixed == exp_reg);
                    try testing.expectEqual(exp_reg, alloc.operand_regs[mi.operands.start + idx]);
                }
            }
        }
        try testing.expect(saw_entry_args);
    }

    // >16B non-HFA aapcs64 composite passed by indirect pointer in x0 (AAPCS64 B.4).
    {
        var f = Func.init("p28_aapcs64_indirect_agg", t64);
        defer f.deinit(gpa);
        f.abi_cc = .aapcs64;
        try f.addRetType(gpa, .i64);

        const bb0 = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .ptr);
        const v0 = try f.appendInst(gpa, bb0, .load, .i64, .{ .load = .{ .ptr = p, .off = 0, .flags = ir.MemFlags.fromAlign(8) } });
        const v2 = try f.appendInst(gpa, bb0, .load, .i64, .{ .load = .{ .ptr = p, .off = 16, .flags = ir.MemFlags.fromAlign(8) } });
        const s = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = v0, .b = v2 } });
        _ = try f.addRet(gpa, bb0, &.{s});

        try verify_mod.verify(gpa, &f);

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);

        var saw_entry_args = false;
        for (isel_res.vfunc.insts.items) |mi| {
            const op: A64Op = @fromBackingInt(@intCast(mi.arch_op));
            if (op == .entry_args) {
                saw_entry_args = true;
                try testing.expectEqual(@as(usize, 1), mi.operands.len);
                const vop = isel_res.vfunc.operands.items[mi.operands.start];
                try testing.expect(vop.constraint == .fixed and vop.constraint.fixed == a64_target.gp.x0);
                try testing.expectEqual(a64_target.gp.x0, alloc.operand_regs[mi.operands.start]);
            }
        }
        try testing.expect(saw_entry_args);
    }
}

test "Phase 29 AArch64: sfp_ptr_ty (host_size 10 and 16 packed windows, guard bytes)" {
    const gpa = testing.allocator;
    const t64: TargetConfig = .{ .ptr_bits = 64, .endian = .little };

    // 1. f80.Repr layout (host_size == 10): mantissa u64 at +0, exponent u16 at +8.
    //    Sentinel guard bytes before [0..8) and after [18..24) in a 24-byte stack slot.
    {
        var f = Func.init("p29_f80_packed_rw", t64);
        defer f.deinit(gpa);
        f.abi_cc = .aapcs64;
        try f.addRetType(gpa, .i64);

        const bb0 = try f.addBlock(gpa);
        const mant = try f.addBlockParam(gpa, bb0, .i64);
        const exp = try f.addBlockParam(gpa, bb0, .i16);

        const slot = try f.addSlot(gpa, .{ .size = 24, .alignment = 8 });
        const slot_base = try f.appendInst(gpa, bb0, .stack_addr, .ptr, .{ .slot_off = .{ .slot = slot, .off = 0 } });
        // Fill all 24 bytes with 0xA5 guard pattern.
        const guard64 = try f.addIconst(gpa, bb0, .i64, 0xa5a5_a5a5_a5a5_a5a5);
        const flags8 = ir.MemFlags.fromAlign(8);
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = slot_base, .val = guard64, .off = 0, .flags = flags8 } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = slot_base, .val = guard64, .off = 8, .flags = flags8 } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = slot_base, .val = guard64, .off = 16, .flags = flags8 } });

        // Base pointer to 10-byte host at slot_base + 8 (align 8; exponent at +8 has subFlags align 8).
        const off8 = try f.addIconst(gpa, bb0, .i64, 8);
        const p = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = slot_base, .b = off8 } });
        const p_exp = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = p, .b = off8 } });

        // Exact IR emitted by lowerPackedStore for byte-aligned scalar fields (clear_mask == 0).
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = p, .val = mant, .off = 0, .flags = flags8 } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = p_exp, .val = exp, .off = 0, .flags = flags8 } });

        // Exact IR emitted by lowerPackedLoad for mantissa + exponent.
        const ld_mant = try f.appendInst(gpa, bb0, .load, .i64, .{ .load = .{ .ptr = p, .off = 0, .flags = flags8 } });
        const ld_exp16 = try f.appendInst(gpa, bb0, .load, .i16, .{ .load = .{ .ptr = p_exp, .off = 0, .flags = flags8 } });
        const ld_exp64 = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = ld_exp16 } });

        // Check guard bytes before [0..8), [18..20), and [20..24) remain 0xA5.
        const pre_guard = try f.appendInst(gpa, bb0, .load, .i64, .{ .load = .{ .ptr = slot_base, .off = 0, .flags = flags8 } });
        const post_g16 = try f.appendInst(gpa, bb0, .load, .i16, .{ .load = .{ .ptr = slot_base, .off = 18, .flags = ir.MemFlags.fromAlign(2) } });
        const post_g32 = try f.appendInst(gpa, bb0, .load, .i32, .{ .load = .{ .ptr = slot_base, .off = 20, .flags = ir.MemFlags.fromAlign(4) } });
        const exp_post16 = try f.addIconst(gpa, bb0, .i16, 0xa5a5);
        const exp_post32 = try f.addIconst(gpa, bb0, .i32, 0xa5a5_a5a5);
        const pre_ok = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = pre_guard, .b = guard64 } });
        const post16_ok = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = post_g16, .b = exp_post16 } });
        const post32_ok = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = post_g32, .b = exp_post32 } });
        const post_ok = try f.appendInst(gpa, bb0, .bit_and, .i1, .{ .bin = .{ .a = post16_ok, .b = post32_ok } });
        const guards_ok = try f.appendInst(gpa, bb0, .bit_and, .i1, .{ .bin = .{ .a = pre_ok, .b = post_ok } });
        const payload = try f.appendInst(gpa, bb0, .bit_xor, .i64, .{ .bin = .{ .a = ld_mant, .b = ld_exp64 } });
        const sentinel = try f.addIconst(gpa, bb0, .i64, 0xdead);
        const out = try f.appendInst(gpa, bb0, .select, .i64, .{ .select = .{ .cond = guards_ok, .t = payload, .f = sentinel } });
        _ = try f.addRet(gpa, bb0, &.{out});

        try verify_mod.verify(gpa, &f);

        const test_mant: u64 = 0x8000_1234_5678_9abc;
        const test_exp: u16 = 0xc001;
        try testing.expect(EvalResult.eql(.{ .ok = test_mant ^ @as(u64, test_exp) }, evalSsaFunc(&f, &.{ test_mant, test_exp })));

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
    }

    // 2. f128.Repr layout (host_size == 16): lo u64 at +0, hi u64 at +8.
    //    Sentinel guard bytes before [0..8) and after [24..32) in a 32-byte stack slot.
    {
        var f = Func.init("p29_f128_packed_rw", t64);
        defer f.deinit(gpa);
        f.abi_cc = .aapcs64;
        try f.addRetType(gpa, .i64);

        const bb0 = try f.addBlock(gpa);
        const lo = try f.addBlockParam(gpa, bb0, .i64);
        const hi = try f.addBlockParam(gpa, bb0, .i64);

        const slot = try f.addSlot(gpa, .{ .size = 32, .alignment = 16 });
        const slot_base = try f.appendInst(gpa, bb0, .stack_addr, .ptr, .{ .slot_off = .{ .slot = slot, .off = 0 } });
        const guard64 = try f.addIconst(gpa, bb0, .i64, 0x5a5a_5a5a_5a5a_5a5a);
        const flags8 = ir.MemFlags.fromAlign(8);
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = slot_base, .val = guard64, .off = 0, .flags = flags8 } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = slot_base, .val = guard64, .off = 8, .flags = flags8 } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = slot_base, .val = guard64, .off = 16, .flags = flags8 } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = slot_base, .val = guard64, .off = 24, .flags = flags8 } });

        const off8 = try f.addIconst(gpa, bb0, .i64, 8);
        const p = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = slot_base, .b = off8 } });
        const p_hi = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = p, .b = off8 } });

        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = p, .val = lo, .off = 0, .flags = flags8 } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = p_hi, .val = hi, .off = 0, .flags = flags8 } });
        const ld_lo = try f.appendInst(gpa, bb0, .load, .i64, .{ .load = .{ .ptr = p, .off = 0, .flags = flags8 } });
        const ld_hi = try f.appendInst(gpa, bb0, .load, .i64, .{ .load = .{ .ptr = p_hi, .off = 0, .flags = flags8 } });

        const pre_g = try f.appendInst(gpa, bb0, .load, .i64, .{ .load = .{ .ptr = slot_base, .off = 0, .flags = flags8 } });
        const post_g = try f.appendInst(gpa, bb0, .load, .i64, .{ .load = .{ .ptr = slot_base, .off = 24, .flags = flags8 } });
        const pre_ok = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = pre_g, .b = guard64 } });
        const post_ok = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = post_g, .b = guard64 } });
        const guards_ok = try f.appendInst(gpa, bb0, .bit_and, .i1, .{ .bin = .{ .a = pre_ok, .b = post_ok } });
        const payload = try f.appendInst(gpa, bb0, .bit_xor, .i64, .{ .bin = .{ .a = ld_lo, .b = ld_hi } });
        const sentinel = try f.addIconst(gpa, bb0, .i64, 0xbeef);
        const out = try f.appendInst(gpa, bb0, .select, .i64, .{ .select = .{ .cond = guards_ok, .t = payload, .f = sentinel } });
        _ = try f.addRet(gpa, bb0, &.{out});

        try verify_mod.verify(gpa, &f);

        const test_lo: u64 = 0x1122_3344_5566_7788;
        const test_hi: u64 = 0x99aa_bbcc_ddee_ff00;
        try testing.expect(EvalResult.eql(.{ .ok = test_lo ^ test_hi }, evalSsaFunc(&f, &.{ test_lo, test_hi })));

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
    }

    // 3. Non-byte-aligned fields inside host_size == 10:
    //    - signed i15 at bit_offset 64 (window byte_off=8, win_bytes=2, local_bit_off=0)
    //    - unsigned u1 sign bit at bit_offset 79 (window byte_off=9, win_bytes=1, local_bit_off=7)
    //    Verifies RMW preserves neighboring bits, sign-extension works, and bytes outside [0..10) stay untouched.
    {
        var f = Func.init("p29_f80_subword_rmw", t64);
        defer f.deinit(gpa);
        f.abi_cc = .aapcs64;
        try f.addRetType(gpa, .i64);

        const bb0 = try f.addBlock(gpa);
        const new_exp = try f.addBlockParam(gpa, bb0, .i16); // low 15 bits = signed i15

        const slot = try f.addSlot(gpa, .{ .size = 16, .alignment = 8 });
        const slot_base = try f.appendInst(gpa, bb0, .stack_addr, .ptr, .{ .slot_off = .{ .slot = slot, .off = 0 } });
        const guard64 = try f.addIconst(gpa, bb0, .i64, 0xcccc_cccc_cccc_cccc);
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = slot_base, .val = guard64, .off = 0, .flags = ir.MemFlags.fromAlign(8) } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = slot_base, .val = guard64, .off = 8, .flags = ir.MemFlags.fromAlign(8) } });

        // 10-byte host lives at slot_base + 2 (bytes [2..12)).
        const off2 = try f.addIconst(gpa, bb0, .i64, 2);
        const p = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = slot_base, .b = off2 } });
        const off8 = try f.addIconst(gpa, bb0, .i64, 8);
        const off9 = try f.addIconst(gpa, bb0, .i64, 9);
        const p8 = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = p, .b = off8 } });
        const p9 = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = p, .b = off9 } });

        const flags2 = ir.MemFlags.fromAlign(2);
        const flags1 = ir.MemFlags.fromAlign(1);

        // Seed host exponent field at +8 (bytes [10..12)) with sign bit 79 = 1 (0x8000).
        const seed = try f.addIconst(gpa, bb0, .i16, 0x8000);
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = p8, .val = seed, .off = 0, .flags = flags2 } });

        // RMW bits 64..79 (i15) in 2-byte window at +8, preserving bit 79.
        const fmask = try f.addIconst(gpa, bb0, .i16, 0x7fff);
        const masked = try f.appendInst(gpa, bb0, .bit_and, .i16, .{ .bin = .{ .a = new_exp, .b = fmask } });
        const old = try f.appendInst(gpa, bb0, .load, .i16, .{ .load = .{ .ptr = p8, .off = 0, .flags = flags2 } });
        const cmask = try f.addIconst(gpa, bb0, .i16, 0x8000);
        const cleared = try f.appendInst(gpa, bb0, .bit_and, .i16, .{ .bin = .{ .a = old, .b = cmask } });
        const merged = try f.appendInst(gpa, bb0, .bit_or, .i16, .{ .bin = .{ .a = cleared, .b = masked } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = p8, .val = merged, .off = 0, .flags = flags2 } });

        // Load i15 back and sign-extend from bit 14 to i16.
        const ld16 = try f.appendInst(gpa, bb0, .load, .i16, .{ .load = .{ .ptr = p8, .off = 0, .flags = flags2 } });
        const sh1 = try f.addIconst(gpa, bb0, .i16, 1);
        const up = try f.appendInst(gpa, bb0, .shl, .i16, .{ .bin = .{ .a = ld16, .b = sh1 } });
        const sexp = try f.appendInst(gpa, bb0, .shr_s, .i16, .{ .bin = .{ .a = up, .b = sh1 } });
        const sexp64 = try f.appendInst(gpa, bb0, .sext, .i64, .{ .un = .{ .a = sexp } });

        // Load sign bit (bit 79) via 1-byte window at +9, local_bit_off=7.
        const ld8 = try f.appendInst(gpa, bb0, .load, .i8, .{ .load = .{ .ptr = p9, .off = 0, .flags = flags1 } });
        const sh7 = try f.addIconst(gpa, bb0, .i8, 7);
        const sbit = try f.appendInst(gpa, bb0, .shr_u, .i8, .{ .bin = .{ .a = ld8, .b = sh7 } });
        const sbit64 = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = sbit } });

        // Verify mantissa bytes [2..10) and trailing guard bytes [12..16) are untouched (all 0xCC).
        const pre_g = try f.appendInst(gpa, bb0, .load, .i64, .{ .load = .{ .ptr = slot_base, .off = 0, .flags = ir.MemFlags.fromAlign(8) } });
        const post_g = try f.appendInst(gpa, bb0, .load, .i32, .{ .load = .{ .ptr = slot_base, .off = 12, .flags = ir.MemFlags.fromAlign(4) } });
        const exp_post = try f.addIconst(gpa, bb0, .i32, 0xcccc_cccc);
        const pre_ok = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = pre_g, .b = guard64 } });
        const post_ok = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = post_g, .b = exp_post } });
        const guards_ok = try f.appendInst(gpa, bb0, .bit_and, .i1, .{ .bin = .{ .a = pre_ok, .b = post_ok } });

        const sh32 = try f.addIconst(gpa, bb0, .i64, 32);
        const sbit_hi = try f.appendInst(gpa, bb0, .shl, .i64, .{ .bin = .{ .a = sbit64, .b = sh32 } });
        const low32 = try f.addIconst(gpa, bb0, .i64, 0xffff_ffff);
        const sexp_lo = try f.appendInst(gpa, bb0, .bit_and, .i64, .{ .bin = .{ .a = sexp64, .b = low32 } });
        const payload = try f.appendInst(gpa, bb0, .bit_or, .i64, .{ .bin = .{ .a = sbit_hi, .b = sexp_lo } });
        const sentinel = try f.addIconst(gpa, bb0, .i64, 0xcafe);
        const out = try f.appendInst(gpa, bb0, .select, .i64, .{ .select = .{ .cond = guards_ok, .t = payload, .f = sentinel } });
        _ = try f.addRet(gpa, bb0, &.{out});

        try verify_mod.verify(gpa, &f);

        // Store i15 = -1 (0x7fff); expect sign bit preserved (1) and sign-extended i15 == -1 (0xffffffff).
        try testing.expect(EvalResult.eql(.{ .ok = (@as(u64, 1) << 32) | 0xffff_ffff }, evalSsaFunc(&f, &.{0x7fff})));
        // Store i15 = +42 (0x002a); expect sign bit preserved (1) and i15 == +42.
        try testing.expect(EvalResult.eql(.{ .ok = (@as(u64, 1) << 32) | 42 }, evalSsaFunc(&f, &.{42})));

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
    }
}

test "Phase 30 AArch64: packed struct pair128 (f80.Repr / f128.Repr) load, store, field, init" {
    const gpa = testing.allocator;
    const t64: TargetConfig = .{ .ptr_bits = 64, .endian = .little };

    // 1. 10-byte f80.Repr (packed struct { mantissa: u64, exponent: u16 }, backing int u80):
    //    Store lo (i64) + trunc hi to i16 at +8, reload lo (i64) + zext i16 at +8 -> i64,
    //    and verify sentinel guard bytes before [0..8) and after [18..20), [20..24) stay untouched.
    {
        var f = Func.init("p30_f80_repr_pair_rw", t64);
        defer f.deinit(gpa);
        f.abi_cc = .aapcs64;
        try f.addRetType(gpa, .i64);

        const bb0 = try f.addBlock(gpa);
        const mant = try f.addBlockParam(gpa, bb0, .i64);
        const exp_raw = try f.addBlockParam(gpa, bb0, .i64);

        const slot = try f.addSlot(gpa, .{ .size = 24, .alignment = 8 });
        const slot_base = try f.appendInst(gpa, bb0, .stack_addr, .ptr, .{ .slot_off = .{ .slot = slot, .off = 0 } });
        const guard64 = try f.addIconst(gpa, bb0, .i64, 0xa5a5_a5a5_a5a5_a5a5);
        const flags8 = ir.MemFlags.fromAlign(8);
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = slot_base, .val = guard64, .off = 0, .flags = flags8 } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = slot_base, .val = guard64, .off = 8, .flags = flags8 } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = slot_base, .val = guard64, .off = 16, .flags = flags8 } });

        // Exact IR emitted by emitStoreVal / emitLoadVal for pairIntBits == 80 (unsigned):
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = slot_base, .val = mant, .off = 8, .flags = flags8 } });
        const hi16_st = try f.appendInst(gpa, bb0, .trunc, .i16, .{ .un = .{ .a = exp_raw } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = slot_base, .val = hi16_st, .off = 16, .flags = flags8 } });

        const ld_lo = try f.appendInst(gpa, bb0, .load, .i64, .{ .load = .{ .ptr = slot_base, .off = 8, .flags = flags8 } });
        const ld_hi16 = try f.appendInst(gpa, bb0, .load, .i16, .{ .load = .{ .ptr = slot_base, .off = 16, .flags = flags8 } });
        const ld_hi = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = ld_hi16 } });

        // Verify hi is canonically zero-extended to 16 bits even when caller passed garbage upper 48 bits.
        const sign_flip = try f.addIconst(gpa, bb0, .i64, 0x8000);
        const flipped_hi = try f.appendInst(gpa, bb0, .bit_xor, .i64, .{ .bin = .{ .a = ld_hi, .b = sign_flip } });

        const pre_g = try f.appendInst(gpa, bb0, .load, .i64, .{ .load = .{ .ptr = slot_base, .off = 0, .flags = flags8 } });
        const post_g16 = try f.appendInst(gpa, bb0, .load, .i16, .{ .load = .{ .ptr = slot_base, .off = 18, .flags = ir.MemFlags.fromAlign(2) } });
        const post_g32 = try f.appendInst(gpa, bb0, .load, .i32, .{ .load = .{ .ptr = slot_base, .off = 20, .flags = ir.MemFlags.fromAlign(4) } });
        const exp_post16 = try f.addIconst(gpa, bb0, .i16, 0xa5a5);
        const exp_post32 = try f.addIconst(gpa, bb0, .i32, 0xa5a5_a5a5);
        const pre_ok = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = pre_g, .b = guard64 } });
        const post16_ok = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = post_g16, .b = exp_post16 } });
        const post32_ok = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = post_g32, .b = exp_post32 } });
        const post_ok = try f.appendInst(gpa, bb0, .bit_and, .i1, .{ .bin = .{ .a = post16_ok, .b = post32_ok } });
        const guards_ok = try f.appendInst(gpa, bb0, .bit_and, .i1, .{ .bin = .{ .a = pre_ok, .b = post_ok } });

        const payload = try f.appendInst(gpa, bb0, .bit_xor, .i64, .{ .bin = .{ .a = ld_lo, .b = flipped_hi } });
        const sentinel = try f.addIconst(gpa, bb0, .i64, 0xdead);
        const out = try f.appendInst(gpa, bb0, .select, .i64, .{ .select = .{ .cond = guards_ok, .t = payload, .f = sentinel } });
        _ = try f.addRet(gpa, bb0, &.{out});

        try verify_mod.verify(gpa, &f);

        const mant_val: u64 = 0x8000_0000_0000_0001;
        // Upper 48 bits 0xdead_beef_cafe must be masked out by trunc.i16 + zext.i64.
        const exp_garbage: u64 = 0xdead_beef_cafe_3fff;
        try testing.expect(EvalResult.eql(.{ .ok = mant_val ^ 0xbfff }, evalSsaFunc(&f, &.{ mant_val, exp_garbage })));

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
    }

    // 2. 16-byte f128.Repr (packed struct { lo: u64, hi: u64 }, backing int u128):
    //    Store/load 16B surrounded by sentinel guard qwords, flip sign bit (bit 127).
    {
        var f = Func.init("p30_f128_repr_pair_rw", t64);
        defer f.deinit(gpa);
        f.abi_cc = .aapcs64;
        try f.addRetType(gpa, .i64);

        const bb0 = try f.addBlock(gpa);
        const lo = try f.addBlockParam(gpa, bb0, .i64);
        const hi = try f.addBlockParam(gpa, bb0, .i64);

        const slot = try f.addSlot(gpa, .{ .size = 32, .alignment = 16 });
        const slot_base = try f.appendInst(gpa, bb0, .stack_addr, .ptr, .{ .slot_off = .{ .slot = slot, .off = 0 } });
        const guard64 = try f.addIconst(gpa, bb0, .i64, 0x5a5a_5a5a_5a5a_5a5a);
        const flags8 = ir.MemFlags.fromAlign(8);
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = slot_base, .val = guard64, .off = 0, .flags = flags8 } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = slot_base, .val = guard64, .off = 24, .flags = flags8 } });

        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = slot_base, .val = lo, .off = 8, .flags = flags8 } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = slot_base, .val = hi, .off = 16, .flags = flags8 } });
        const ld_lo = try f.appendInst(gpa, bb0, .load, .i64, .{ .load = .{ .ptr = slot_base, .off = 8, .flags = flags8 } });
        const ld_hi = try f.appendInst(gpa, bb0, .load, .i64, .{ .load = .{ .ptr = slot_base, .off = 16, .flags = flags8 } });

        const sign_mask = try f.addIconst(gpa, bb0, .i64, 0x8000_0000_0000_0000);
        const neg_hi = try f.appendInst(gpa, bb0, .bit_xor, .i64, .{ .bin = .{ .a = ld_hi, .b = sign_mask } });

        const pre_g = try f.appendInst(gpa, bb0, .load, .i64, .{ .load = .{ .ptr = slot_base, .off = 0, .flags = flags8 } });
        const post_g = try f.appendInst(gpa, bb0, .load, .i64, .{ .load = .{ .ptr = slot_base, .off = 24, .flags = flags8 } });
        const pre_ok = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = pre_g, .b = guard64 } });
        const post_ok = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = post_g, .b = guard64 } });
        const guards_ok = try f.appendInst(gpa, bb0, .bit_and, .i1, .{ .bin = .{ .a = pre_ok, .b = post_ok } });
        const payload = try f.appendInst(gpa, bb0, .bit_xor, .i64, .{ .bin = .{ .a = ld_lo, .b = neg_hi } });
        const sentinel = try f.addIconst(gpa, bb0, .i64, 0xbeef);
        const out = try f.appendInst(gpa, bb0, .select, .i64, .{ .select = .{ .cond = guards_ok, .t = payload, .f = sentinel } });
        _ = try f.addRet(gpa, bb0, &.{out});

        try verify_mod.verify(gpa, &f);

        const lo_val: u64 = 0x0123_4567_89ab_cdef;
        const hi_val: u64 = 0x3fff_0000_0000_0000;
        try testing.expect(EvalResult.eql(.{ .ok = lo_val ^ 0xbfff_0000_0000_0000 }, evalSsaFunc(&f, &.{ lo_val, hi_val })));

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
    }

    // 3. Cross-boundary packed field extract (bit_off = 60, width = 8) + signed i80 canonPairHi:
    //    Matches lowerAggFieldVal / lowerAggregateInit IR sequence for fields spanning bit 64.
    {
        var f = Func.init("p30_packed_pair_cross64_and_i80_sext", t64);
        defer f.deinit(gpa);
        f.abi_cc = .aapcs64;
        try f.addRetType(gpa, .i64);

        const bb0 = try f.addBlock(gpa);
        const lo = try f.addBlockParam(gpa, bb0, .i64);
        const hi = try f.addBlockParam(gpa, bb0, .i64);

        // Extract u8 at bit_off = 60: (lo >> 60) | (hi << 4), trunc.i8, zext.i64.
        const c60 = try f.addIconst(gpa, bb0, .i64, 60);
        const c4 = try f.addIconst(gpa, bb0, .i64, 4);
        const lo_part = try f.appendInst(gpa, bb0, .shr_u, .i64, .{ .bin = .{ .a = lo, .b = c60 } });
        const hi_part = try f.appendInst(gpa, bb0, .shl, .i64, .{ .bin = .{ .a = hi, .b = c4 } });
        const combined = try f.appendInst(gpa, bb0, .bit_or, .i64, .{ .bin = .{ .a = lo_part, .b = hi_part } });
        const field8 = try f.appendInst(gpa, bb0, .trunc, .i8, .{ .un = .{ .a = combined } });
        const field64 = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = field8 } });

        // Signed i80 canonPairHi: trunc.i16 + sext.i64.
        const h16 = try f.appendInst(gpa, bb0, .trunc, .i16, .{ .un = .{ .a = hi } });
        const hi_sext = try f.appendInst(gpa, bb0, .sext, .i64, .{ .un = .{ .a = h16 } });
        const out = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = field64, .b = hi_sext } });
        _ = try f.addRet(gpa, bb0, &.{out});

        try verify_mod.verify(gpa, &f);

        // lo[60..64] = 0xa, hi[0..4] = 0xb => cross-boundary u8 = 0xba;
        // hi[0..16] = 0x800b => sext.i64 = -32757; 0xba + (-32757) = -32571.
        const lo_val: u64 = 0xa000_0000_0000_0000;
        const hi_val: u64 = 0x1234_5678_0000_800b;
        const expected: i64 = @as(i64, 0xba) + @as(i64, @as(i16, @bitCast(@as(u16, 0x800b))));
        try testing.expect(EvalResult.eql(.{ .ok = @bitCast(expected) }, evalSsaFunc(&f, &.{ lo_val, hi_val })));

        var cfg = try Cfg.compute(gpa, &f);
        defer cfg.deinit(gpa);
        var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
        defer isel_res.deinit(gpa);
        var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
        defer alloc.deinit(gpa);
    }
}

test "Phase 31 AArch64: soft-float f128/f80 IEEE-754 comparisons" {
    const gpa = testing.allocator;
    const t64: TargetConfig = .{ .ptr_bits = 64, .endian = .little };

    const Rel = enum { eq, neq, lt, lte, gt, gte };

    const emitSoftFloatCmp = struct {
        fn run(
            gpa_: std.mem.Allocator,
            f: *Func,
            bb: ir.BlockId,
            rel: Rel,
            a_nan: ir.InstId,
            b_nan: ir.InstId,
            a_zero: ir.InstId,
            b_zero: ir.InstId,
            a_sign: ir.InstId,
            b_sign: ir.InstId,
            mag_eq: ir.InstId,
            mag_lt: ir.InstId,
            mag_gt: ir.InstId,
        ) !ir.InstId {
            const one = try f.addIconst(gpa_, bb, .i1, 1);
            const either_nan = try f.appendInst(gpa_, bb, .bit_or, .i1, .{ .bin = .{ .a = a_nan, .b = b_nan } });
            const no_nan = try f.appendInst(gpa_, bb, .bit_xor, .i1, .{ .bin = .{ .a = either_nan, .b = one } });
            const both_zero = try f.appendInst(gpa_, bb, .bit_and, .i1, .{ .bin = .{ .a = a_zero, .b = b_zero } });
            const same_sign = try f.appendInst(gpa_, bb, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = a_sign, .b = b_sign } });
            const diff_sign = try f.appendInst(gpa_, bb, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = a_sign, .b = b_sign } });

            const emitEq = struct {
                fn go(g: std.mem.Allocator, f_: *Func, bb_: ir.BlockId, no_nan_: ir.InstId, both_zero_: ir.InstId, same_sign_: ir.InstId, mag_eq_: ir.InstId) !ir.InstId {
                    const same_bits = try f_.appendInst(g, bb_, .bit_and, .i1, .{ .bin = .{ .a = mag_eq_, .b = same_sign_ } });
                    const raw_eq = try f_.appendInst(g, bb_, .bit_or, .i1, .{ .bin = .{ .a = both_zero_, .b = same_bits } });
                    return f_.appendInst(g, bb_, .bit_and, .i1, .{ .bin = .{ .a = no_nan_, .b = raw_eq } });
                }
            }.go;

            const emitOrd = struct {
                fn go(
                    g: std.mem.Allocator,
                    f_: *Func,
                    bb_: ir.BlockId,
                    no_nan_: ir.InstId,
                    both_zero_: ir.InstId,
                    diff_sign_: ir.InstId,
                    one_: ir.InstId,
                    first_sign: ir.InstId,
                    first_mag_lt: ir.InstId,
                    first_mag_gt: ir.InstId,
                ) !ir.InstId {
                    const not_both_zero = try f_.appendInst(g, bb_, .bit_xor, .i1, .{ .bin = .{ .a = both_zero_, .b = one_ } });
                    const ordered = try f_.appendInst(g, bb_, .bit_and, .i1, .{ .bin = .{ .a = no_nan_, .b = not_both_zero } });
                    const same_sign_lt = try f_.appendInst(g, bb_, .select, .i1, .{
                        .select = .{ .cond = first_sign, .t = first_mag_gt, .f = first_mag_lt },
                    });
                    const raw_lt = try f_.appendInst(g, bb_, .select, .i1, .{
                        .select = .{ .cond = diff_sign_, .t = first_sign, .f = same_sign_lt },
                    });
                    return f_.appendInst(g, bb_, .bit_and, .i1, .{ .bin = .{ .a = ordered, .b = raw_lt } });
                }
            }.go;

            return switch (rel) {
                .eq => emitEq(gpa_, f, bb, no_nan, both_zero, same_sign, mag_eq),
                .neq => blk: {
                    const eq = try emitEq(gpa_, f, bb, no_nan, both_zero, same_sign, mag_eq);
                    break :blk f.appendInst(gpa_, bb, .bit_xor, .i1, .{ .bin = .{ .a = eq, .b = one } });
                },
                .lt => emitOrd(gpa_, f, bb, no_nan, both_zero, diff_sign, one, a_sign, mag_lt, mag_gt),
                .lte => blk: {
                    const lt = try emitOrd(gpa_, f, bb, no_nan, both_zero, diff_sign, one, a_sign, mag_lt, mag_gt);
                    const eq = try emitEq(gpa_, f, bb, no_nan, both_zero, same_sign, mag_eq);
                    break :blk f.appendInst(gpa_, bb, .bit_or, .i1, .{ .bin = .{ .a = lt, .b = eq } });
                },
                .gt => emitOrd(gpa_, f, bb, no_nan, both_zero, diff_sign, one, b_sign, mag_gt, mag_lt),
                .gte => blk: {
                    const gt = try emitOrd(gpa_, f, bb, no_nan, both_zero, diff_sign, one, b_sign, mag_gt, mag_lt);
                    const eq = try emitEq(gpa_, f, bb, no_nan, both_zero, same_sign, mag_eq);
                    break :blk f.appendInst(gpa_, bb, .bit_or, .i1, .{ .bin = .{ .a = gt, .b = eq } });
                },
            };
        }
    }.run;

    const emitPairMag = struct {
        fn run(gpa_: std.mem.Allocator, f: *Func, bb: ir.BlockId, a_hi: ir.InstId, a_lo: ir.InstId, b_hi: ir.InstId, b_lo: ir.InstId) !struct { eq: ir.InstId, lt: ir.InstId, gt: ir.InstId } {
            const hi_eq = try f.appendInst(gpa_, bb, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = a_hi, .b = b_hi } });
            const lo_eq = try f.appendInst(gpa_, bb, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = a_lo, .b = b_lo } });
            const mag_eq = try f.appendInst(gpa_, bb, .bit_and, .i1, .{ .bin = .{ .a = hi_eq, .b = lo_eq } });
            const hi_lt = try f.appendInst(gpa_, bb, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = a_hi, .b = b_hi } });
            const lo_lt = try f.appendInst(gpa_, bb, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = a_lo, .b = b_lo } });
            const mag_lt = try f.appendInst(gpa_, bb, .select, .i1, .{ .select = .{ .cond = hi_eq, .t = lo_lt, .f = hi_lt } });
            const hi_gt = try f.appendInst(gpa_, bb, .icmp, .i1, .{ .icmp = .{ .cond = .ugt, .a = a_hi, .b = b_hi } });
            const lo_gt = try f.appendInst(gpa_, bb, .icmp, .i1, .{ .icmp = .{ .cond = .ugt, .a = a_lo, .b = b_lo } });
            const mag_gt = try f.appendInst(gpa_, bb, .select, .i1, .{ .select = .{ .cond = hi_eq, .t = lo_gt, .f = hi_gt } });
            return .{ .eq = mag_eq, .lt = mag_lt, .gt = mag_gt };
        }
    }.run;

    const Case = struct {
        a_lo: u64,
        a_hi: u64,
        b_lo: u64,
        b_hi: u64,
        exp: [6]u64, // eq, neq, lt, lte, gt, gte
    };

    const all_rels = [_]Rel{ .eq, .neq, .lt, .lte, .gt, .gte };

    // 1. Binary128 (f128):
    {
        const pzero_hi: u64 = 0x0000_0000_0000_0000;
        const nzero_hi: u64 = 0x8000_0000_0000_0000;
        const pone_hi: u64 = 0x3fff_0000_0000_0000;
        const ptwo_hi: u64 = 0x4000_0000_0000_0000;
        const none_hi: u64 = 0xbfff_0000_0000_0000;
        const ntwo_hi: u64 = 0xc000_0000_0000_0000;
        const pinf_hi: u64 = 0x7fff_0000_0000_0000;
        const ninf_hi: u64 = 0xffff_0000_0000_0000;
        const qnan_hi: u64 = 0x7fff_8000_0000_0000;

        const cases = [_]Case{
            .{ .a_lo = 0, .a_hi = pzero_hi, .b_lo = 0, .b_hi = nzero_hi, .exp = .{ 1, 0, 0, 1, 0, 1 } },
            .{ .a_lo = 0, .a_hi = ntwo_hi, .b_lo = 0, .b_hi = none_hi, .exp = .{ 0, 1, 1, 1, 0, 0 } },
            .{ .a_lo = 0, .a_hi = none_hi, .b_lo = 0, .b_hi = pone_hi, .exp = .{ 0, 1, 1, 1, 0, 0 } },
            .{ .a_lo = 0, .a_hi = pone_hi, .b_lo = 0, .b_hi = ptwo_hi, .exp = .{ 0, 1, 1, 1, 0, 0 } },
            .{ .a_lo = 0, .a_hi = pinf_hi, .b_lo = 0, .b_hi = ninf_hi, .exp = .{ 0, 1, 0, 0, 1, 1 } },
            .{ .a_lo = 0, .a_hi = pinf_hi, .b_lo = 0, .b_hi = pinf_hi, .exp = .{ 1, 0, 0, 1, 0, 1 } },
            .{ .a_lo = 0, .a_hi = qnan_hi, .b_lo = 0, .b_hi = pone_hi, .exp = .{ 0, 1, 0, 0, 0, 0 } },
            .{ .a_lo = 0, .a_hi = qnan_hi, .b_lo = 0, .b_hi = qnan_hi, .exp = .{ 0, 1, 0, 0, 0, 0 } },
        };

        for (all_rels, 0..) |rel, ri| {
            var f = Func.init("p31_f128_cmp", t64);
            defer f.deinit(gpa);
            f.abi_cc = .aapcs64;
            try f.addRetType(gpa, .i64);

            const bb0 = try f.addBlock(gpa);
            const a_lo = try f.addBlockParam(gpa, bb0, .i64);
            const a_hi = try f.addBlockParam(gpa, bb0, .i64);
            const b_lo = try f.addBlockParam(gpa, bb0, .i64);
            const b_hi = try f.addBlockParam(gpa, bb0, .i64);

            const zero = try f.addIconst(gpa, bb0, .i64, 0);
            const abs_mask = try f.addIconst(gpa, bb0, .i64, 0x7FFF_FFFF_FFFF_FFFF);
            const mant_mask = try f.addIconst(gpa, bb0, .i64, 0x0000_FFFF_FFFF_FFFF);
            const exp_inf = try f.addIconst(gpa, bb0, .i64, 0x7FFF);
            const sh_sign = try f.addIconst(gpa, bb0, .i64, 63);
            const sh_exp = try f.addIconst(gpa, bb0, .i64, 48);

            const a_sign = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = try f.appendInst(gpa, bb0, .shr_u, .i64, .{ .bin = .{ .a = a_hi, .b = sh_sign } }), .b = zero } });
            const b_sign = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = try f.appendInst(gpa, bb0, .shr_u, .i64, .{ .bin = .{ .a = b_hi, .b = sh_sign } }), .b = zero } });
            const a_abs_hi = try f.appendInst(gpa, bb0, .bit_and, .i64, .{ .bin = .{ .a = a_hi, .b = abs_mask } });
            const b_abs_hi = try f.appendInst(gpa, bb0, .bit_and, .i64, .{ .bin = .{ .a = b_hi, .b = abs_mask } });
            const a_exp = try f.appendInst(gpa, bb0, .shr_u, .i64, .{ .bin = .{ .a = a_abs_hi, .b = sh_exp } });
            const b_exp = try f.appendInst(gpa, bb0, .shr_u, .i64, .{ .bin = .{ .a = b_abs_hi, .b = sh_exp } });
            const a_mant = try f.appendInst(gpa, bb0, .bit_or, .i64, .{ .bin = .{ .a = try f.appendInst(gpa, bb0, .bit_and, .i64, .{ .bin = .{ .a = a_abs_hi, .b = mant_mask } }), .b = a_lo } });
            const b_mant = try f.appendInst(gpa, bb0, .bit_or, .i64, .{ .bin = .{ .a = try f.appendInst(gpa, bb0, .bit_and, .i64, .{ .bin = .{ .a = b_abs_hi, .b = mant_mask } }), .b = b_lo } });
            const a_nan = try f.appendInst(gpa, bb0, .bit_and, .i1, .{
                .bin = .{
                    .a = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = a_exp, .b = exp_inf } }),
                    .b = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = a_mant, .b = zero } }),
                },
            });
            const b_nan = try f.appendInst(gpa, bb0, .bit_and, .i1, .{
                .bin = .{
                    .a = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = b_exp, .b = exp_inf } }),
                    .b = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = b_mant, .b = zero } }),
                },
            });
            const a_zero = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = try f.appendInst(gpa, bb0, .bit_or, .i64, .{ .bin = .{ .a = a_abs_hi, .b = a_lo } }), .b = zero } });
            const b_zero = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = try f.appendInst(gpa, bb0, .bit_or, .i64, .{ .bin = .{ .a = b_abs_hi, .b = b_lo } }), .b = zero } });
            const mag = try emitPairMag(gpa, &f, bb0, a_abs_hi, a_lo, b_abs_hi, b_lo);
            const res = try emitSoftFloatCmp(gpa, &f, bb0, rel, a_nan, b_nan, a_zero, b_zero, a_sign, b_sign, mag.eq, mag.lt, mag.gt);
            const out = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = res } });
            _ = try f.addRet(gpa, bb0, &.{out});

            try verify_mod.verify(gpa, &f);
            for (cases) |c| {
                try testing.expect(EvalResult.eql(.{ .ok = c.exp[ri] }, evalSsaFunc(&f, &.{ c.a_lo, c.a_hi, c.b_lo, c.b_hi })));
            }

            var cfg = try Cfg.compute(gpa, &f);
            defer cfg.deinit(gpa);
            var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
            defer isel_res.deinit(gpa);
            var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
            defer alloc.deinit(gpa);
        }
    }

    // 2. Extended80 (f80) with junk upper 48 bits in `hi` (must be masked by 0xFFFF):
    {
        const junk_a: u64 = 0xdead_beef_cafe_0000;
        const junk_b: u64 = 0x1234_5678_9abc_0000;
        const int_bit: u64 = 0x8000_0000_0000_0000;

        const cases = [_]Case{
            .{ .a_lo = 0, .a_hi = junk_a | 0x0000, .b_lo = 0, .b_hi = junk_b | 0x8000, .exp = .{ 1, 0, 0, 1, 0, 1 } },
            .{ .a_lo = int_bit, .a_hi = junk_a | 0xc000, .b_lo = int_bit, .b_hi = junk_b | 0xbfff, .exp = .{ 0, 1, 1, 1, 0, 0 } },
            .{ .a_lo = int_bit, .a_hi = junk_a | 0xbfff, .b_lo = int_bit, .b_hi = junk_b | 0x3fff, .exp = .{ 0, 1, 1, 1, 0, 0 } },
            .{ .a_lo = int_bit, .a_hi = junk_a | 0x3fff, .b_lo = int_bit, .b_hi = junk_b | 0x4000, .exp = .{ 0, 1, 1, 1, 0, 0 } },
            .{ .a_lo = int_bit, .a_hi = junk_a | 0x7fff, .b_lo = int_bit, .b_hi = junk_b | 0xffff, .exp = .{ 0, 1, 0, 0, 1, 1 } },
            .{ .a_lo = int_bit, .a_hi = junk_a | 0x7fff, .b_lo = int_bit, .b_hi = junk_b | 0x7fff, .exp = .{ 1, 0, 0, 1, 0, 1 } },
            .{ .a_lo = 0xc000_0000_0000_0000, .a_hi = junk_a | 0x7fff, .b_lo = int_bit, .b_hi = junk_b | 0x3fff, .exp = .{ 0, 1, 0, 0, 0, 0 } },
            .{ .a_lo = 0xc000_0000_0000_0000, .a_hi = junk_a | 0x7fff, .b_lo = 0xc000_0000_0000_0000, .b_hi = junk_b | 0x7fff, .exp = .{ 0, 1, 0, 0, 0, 0 } },
        };

        for (all_rels, 0..) |rel, ri| {
            var f = Func.init("p31_f80_cmp", t64);
            defer f.deinit(gpa);
            f.abi_cc = .aapcs64;
            try f.addRetType(gpa, .i64);

            const bb0 = try f.addBlock(gpa);
            const a_lo = try f.addBlockParam(gpa, bb0, .i64);
            const a_hi = try f.addBlockParam(gpa, bb0, .i64);
            const b_lo = try f.addBlockParam(gpa, bb0, .i64);
            const b_hi = try f.addBlockParam(gpa, bb0, .i64);

            const zero = try f.addIconst(gpa, bb0, .i64, 0);
            const es_mask = try f.addIconst(gpa, bb0, .i64, 0xFFFF);
            const exp_mask = try f.addIconst(gpa, bb0, .i64, 0x7FFF);
            const frac_mask = try f.addIconst(gpa, bb0, .i64, 0x7FFF_FFFF_FFFF_FFFF);
            const sh_sign = try f.addIconst(gpa, bb0, .i64, 15);

            const a_es = try f.appendInst(gpa, bb0, .bit_and, .i64, .{ .bin = .{ .a = a_hi, .b = es_mask } });
            const b_es = try f.appendInst(gpa, bb0, .bit_and, .i64, .{ .bin = .{ .a = b_hi, .b = es_mask } });
            const a_sign = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = try f.appendInst(gpa, bb0, .shr_u, .i64, .{ .bin = .{ .a = a_es, .b = sh_sign } }), .b = zero } });
            const b_sign = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = try f.appendInst(gpa, bb0, .shr_u, .i64, .{ .bin = .{ .a = b_es, .b = sh_sign } }), .b = zero } });
            const a_exp = try f.appendInst(gpa, bb0, .bit_and, .i64, .{ .bin = .{ .a = a_es, .b = exp_mask } });
            const b_exp = try f.appendInst(gpa, bb0, .bit_and, .i64, .{ .bin = .{ .a = b_es, .b = exp_mask } });
            const a_frac = try f.appendInst(gpa, bb0, .bit_and, .i64, .{ .bin = .{ .a = a_lo, .b = frac_mask } });
            const b_frac = try f.appendInst(gpa, bb0, .bit_and, .i64, .{ .bin = .{ .a = b_lo, .b = frac_mask } });
            const a_nan = try f.appendInst(gpa, bb0, .bit_and, .i1, .{
                .bin = .{
                    .a = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = a_exp, .b = exp_mask } }),
                    .b = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = a_frac, .b = zero } }),
                },
            });
            const b_nan = try f.appendInst(gpa, bb0, .bit_and, .i1, .{
                .bin = .{
                    .a = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = b_exp, .b = exp_mask } }),
                    .b = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = b_frac, .b = zero } }),
                },
            });
            const a_zero = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = try f.appendInst(gpa, bb0, .bit_or, .i64, .{ .bin = .{ .a = a_exp, .b = a_lo } }), .b = zero } });
            const b_zero = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = try f.appendInst(gpa, bb0, .bit_or, .i64, .{ .bin = .{ .a = b_exp, .b = b_lo } }), .b = zero } });
            const mag = try emitPairMag(gpa, &f, bb0, a_exp, a_lo, b_exp, b_lo);
            const res = try emitSoftFloatCmp(gpa, &f, bb0, rel, a_nan, b_nan, a_zero, b_zero, a_sign, b_sign, mag.eq, mag.lt, mag.gt);
            const out = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = res } });
            _ = try f.addRet(gpa, bb0, &.{out});

            try verify_mod.verify(gpa, &f);
            for (cases) |c| {
                try testing.expect(EvalResult.eql(.{ .ok = c.exp[ri] }, evalSsaFunc(&f, &.{ c.a_lo, c.a_hi, c.b_lo, c.b_hi })));
            }

            var cfg = try Cfg.compute(gpa, &f);
            defer cfg.deinit(gpa);
            var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
            defer isel_res.deinit(gpa);
            var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
            defer alloc.deinit(gpa);
        }
    }

    // 3. Binary16 (f16):
    {
        const F16Case = struct { a: u16, b: u16, exp: [6]u64 };
        const cases = [_]F16Case{
            .{ .a = 0x0000, .b = 0x8000, .exp = .{ 1, 0, 0, 1, 0, 1 } },
            .{ .a = 0xc000, .b = 0xbc00, .exp = .{ 0, 1, 1, 1, 0, 0 } },
            .{ .a = 0xbc00, .b = 0x3c00, .exp = .{ 0, 1, 1, 1, 0, 0 } },
            .{ .a = 0x3c00, .b = 0x4000, .exp = .{ 0, 1, 1, 1, 0, 0 } },
            .{ .a = 0x7c00, .b = 0xfc00, .exp = .{ 0, 1, 0, 0, 1, 1 } },
            .{ .a = 0x7c00, .b = 0x7c00, .exp = .{ 1, 0, 0, 1, 0, 1 } },
            .{ .a = 0x7e00, .b = 0x3c00, .exp = .{ 0, 1, 0, 0, 0, 0 } },
            .{ .a = 0x7e00, .b = 0x7e00, .exp = .{ 0, 1, 0, 0, 0, 0 } },
        };

        for (all_rels, 0..) |rel, ri| {
            var f = Func.init("p31_f16_cmp", t64);
            defer f.deinit(gpa);
            f.abi_cc = .aapcs64;
            try f.addRetType(gpa, .i64);

            const bb0 = try f.addBlock(gpa);
            const a = try f.addBlockParam(gpa, bb0, .i16);
            const b = try f.addBlockParam(gpa, bb0, .i16);

            const zero = try f.addIconst(gpa, bb0, .i16, 0);
            const abs_mask = try f.addIconst(gpa, bb0, .i16, 0x7FFF);
            const inf_bits = try f.addIconst(gpa, bb0, .i16, 0x7C00);
            const sh_sign = try f.addIconst(gpa, bb0, .i16, 15);

            const a_sign = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = try f.appendInst(gpa, bb0, .shr_u, .i16, .{ .bin = .{ .a = a, .b = sh_sign } }), .b = zero } });
            const b_sign = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = try f.appendInst(gpa, bb0, .shr_u, .i16, .{ .bin = .{ .a = b, .b = sh_sign } }), .b = zero } });
            const a_abs = try f.appendInst(gpa, bb0, .bit_and, .i16, .{ .bin = .{ .a = a, .b = abs_mask } });
            const b_abs = try f.appendInst(gpa, bb0, .bit_and, .i16, .{ .bin = .{ .a = b, .b = abs_mask } });
            const a_nan = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ugt, .a = a_abs, .b = inf_bits } });
            const b_nan = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ugt, .a = b_abs, .b = inf_bits } });
            const a_zero = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = a_abs, .b = zero } });
            const b_zero = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = b_abs, .b = zero } });
            const mag_eq = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = a_abs, .b = b_abs } });
            const mag_lt = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = a_abs, .b = b_abs } });
            const mag_gt = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ugt, .a = a_abs, .b = b_abs } });
            const res = try emitSoftFloatCmp(gpa, &f, bb0, rel, a_nan, b_nan, a_zero, b_zero, a_sign, b_sign, mag_eq, mag_lt, mag_gt);
            const out = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = res } });
            _ = try f.addRet(gpa, bb0, &.{out});

            try verify_mod.verify(gpa, &f);
            for (cases) |c| {
                try testing.expect(EvalResult.eql(.{ .ok = c.exp[ri] }, evalSsaFunc(&f, &.{ c.a, c.b })));
            }

            var cfg = try Cfg.compute(gpa, &f);
            defer cfg.deinit(gpa);
            var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
            defer isel_res.deinit(gpa);
            var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
            defer alloc.deinit(gpa);
        }
    }
}

test "Phase 32 AArch64: pair clz/ctz/popcount (u80, u96, u128) and soft-float abs/neg (f16, f80, f128)" {
    const gpa = testing.allocator;
    const t64: TargetConfig = .{ .ptr_bits = 64, .endian = .little };

    // 1. Pair clz / ctz / popcount for u80, u96, u128.
    const BitCase = struct { lo: u64, hi: u64, clz: u64, ctz: u64, pop: u64 };
    const WidthSpec = struct { bits: u16, hi_mask: u64, junk_hi: u64, cases: []const BitCase };

    const u80_cases = [_]BitCase{
        .{ .lo = 0, .hi = 0, .clz = 80, .ctz = 80, .pop = 0 },
        .{ .lo = 1, .hi = 0, .clz = 79, .ctz = 0, .pop = 1 },
        .{ .lo = @as(u64, 1) << 63, .hi = 0, .clz = 16, .ctz = 63, .pop = 1 },
        .{ .lo = 0, .hi = 1, .clz = 15, .ctz = 64, .pop = 1 },
        .{ .lo = 0, .hi = @as(u64, 1) << 15, .clz = 0, .ctz = 79, .pop = 1 },
        .{ .lo = 0xA5A5_0000_0000_F0F0, .hi = 0x55AA, .clz = 1, .ctz = 4, .pop = 24 },
        .{ .lo = ~@as(u64, 0), .hi = 0xFFFF, .clz = 0, .ctz = 0, .pop = 80 },
    };
    const u96_cases = [_]BitCase{
        .{ .lo = 0, .hi = 0, .clz = 96, .ctz = 96, .pop = 0 },
        .{ .lo = 1, .hi = 0, .clz = 95, .ctz = 0, .pop = 1 },
        .{ .lo = @as(u64, 1) << 63, .hi = 0, .clz = 32, .ctz = 63, .pop = 1 },
        .{ .lo = 0, .hi = 1, .clz = 31, .ctz = 64, .pop = 1 },
        .{ .lo = 0, .hi = @as(u64, 1) << 31, .clz = 0, .ctz = 95, .pop = 1 },
        .{ .lo = 0x0F0F_0F0F_0000_0000, .hi = 0x00FF_1234, .clz = 8, .ctz = 32, .pop = 29 },
        .{ .lo = ~@as(u64, 0), .hi = 0xFFFF_FFFF, .clz = 0, .ctz = 0, .pop = 96 },
    };
    const u128_cases = [_]BitCase{
        .{ .lo = 0, .hi = 0, .clz = 128, .ctz = 128, .pop = 0 },
        .{ .lo = 1, .hi = 0, .clz = 127, .ctz = 0, .pop = 1 },
        .{ .lo = @as(u64, 1) << 63, .hi = 0, .clz = 64, .ctz = 63, .pop = 1 },
        .{ .lo = 0, .hi = 1, .clz = 63, .ctz = 64, .pop = 1 },
        .{ .lo = 0, .hi = @as(u64, 1) << 63, .clz = 0, .ctz = 127, .pop = 1 },
        .{ .lo = 0x00FF_00FF_0000_0008, .hi = 0x0001_0000_0000_0001, .clz = 15, .ctz = 3, .pop = 19 },
        .{ .lo = ~@as(u64, 0), .hi = ~@as(u64, 0), .clz = 0, .ctz = 0, .pop = 128 },
    };

    const specs = [_]WidthSpec{
        .{ .bits = 80, .hi_mask = 0xFFFF, .junk_hi = 0xDEAD_BEEF_CAFE_0000, .cases = &u80_cases },
        .{ .bits = 96, .hi_mask = 0xFFFF_FFFF, .junk_hi = 0xFEED_FACE_0000_0000, .cases = &u96_cases },
        .{ .bits = 128, .hi_mask = ~@as(u64, 0), .junk_hi = 0, .cases = &u128_cases },
    };

    for (specs) |spec| {
        for ([_]ir.Opcode{ .clz, .ctz, .popcnt }) |op| {
            var f = Func.init("p32_pair_bitcnt", t64);
            defer f.deinit(gpa);
            f.abi_cc = .aapcs64;
            try f.addRetType(gpa, .i8);

            const bb0 = try f.addBlock(gpa);
            const lo = try f.addBlockParam(gpa, bb0, .i64);
            const raw_hi = try f.addBlockParam(gpa, bb0, .i64);

            // Mirror `lower_air.zig` unsigned canonicalization + pair bit-count sequence.
            const hi = if (spec.bits == 128) raw_hi else blk: {
                const mask_c = try f.addIconst(gpa, bb0, .i64, spec.hi_mask);
                break :blk try f.appendInst(gpa, bb0, .bit_and, .i64, .{ .bin = .{ .a = raw_hi, .b = mask_c } });
            };

            const raw: ir.InstId = switch (op) {
                .clz => blk: {
                    const zero = try f.addIconst(gpa, bb0, .i64, 0);
                    const c64 = try f.addIconst(gpa, bb0, .i64, 64);
                    const hi_clz = try f.appendInst(gpa, bb0, .clz, .i64, .{ .un = .{ .a = hi } });
                    const lo_clz = try f.appendInst(gpa, bb0, .clz, .i64, .{ .un = .{ .a = lo } });
                    const lo_plus_64 = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = lo_clz, .b = c64 } });
                    const hi_zero = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = hi, .b = zero } });
                    const clz128 = try f.appendInst(gpa, bb0, .select, .i64, .{ .select = .{ .cond = hi_zero, .t = lo_plus_64, .f = hi_clz } });
                    if (spec.bits == 128) break :blk clz128;
                    const pad_c = try f.addIconst(gpa, bb0, .i64, 128 - @as(u64, spec.bits));
                    break :blk try f.appendInst(gpa, bb0, .sub, .i64, .{ .bin = .{ .a = clz128, .b = pad_c } });
                },
                .ctz => blk: {
                    const zero = try f.addIconst(gpa, bb0, .i64, 0);
                    const c64 = try f.addIconst(gpa, bb0, .i64, 64);
                    const lo_ctz = try f.appendInst(gpa, bb0, .ctz, .i64, .{ .un = .{ .a = lo } });
                    const hi_ctz = try f.appendInst(gpa, bb0, .ctz, .i64, .{ .un = .{ .a = hi } });
                    const hi_plus_64 = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = hi_ctz, .b = c64 } });
                    const lo_zero = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = lo, .b = zero } });
                    const ctz128 = try f.appendInst(gpa, bb0, .select, .i64, .{ .select = .{ .cond = lo_zero, .t = hi_plus_64, .f = lo_ctz } });
                    if (spec.bits == 128) break :blk ctz128;
                    const hi_zero = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = hi, .b = zero } });
                    const both_zero = try f.appendInst(gpa, bb0, .bit_and, .i1, .{ .bin = .{ .a = lo_zero, .b = hi_zero } });
                    const bits_c = try f.addIconst(gpa, bb0, .i64, @as(u64, spec.bits));
                    break :blk try f.appendInst(gpa, bb0, .select, .i64, .{ .select = .{ .cond = both_zero, .t = bits_c, .f = ctz128 } });
                },
                .popcnt => blk: {
                    const lo_pop = try f.appendInst(gpa, bb0, .popcnt, .i64, .{ .un = .{ .a = lo } });
                    const hi_pop = try f.appendInst(gpa, bb0, .popcnt, .i64, .{ .un = .{ .a = hi } });
                    break :blk try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = lo_pop, .b = hi_pop } });
                },
                else => unreachable,
            };

            const out = try f.appendInst(gpa, bb0, .trunc, .i8, .{ .un = .{ .a = raw } });
            _ = try f.addRet(gpa, bb0, &.{out});

            try verify_mod.verify(gpa, &f);
            for (spec.cases) |c| {
                const expected: u64 = switch (op) {
                    .clz => c.clz,
                    .ctz => c.ctz,
                    .popcnt => c.pop,
                    else => unreachable,
                };
                try testing.expect(EvalResult.eql(.{ .ok = expected }, evalSsaFunc(&f, &.{ c.lo, c.hi | spec.junk_hi })));
            }

            var cfg = try Cfg.compute(gpa, &f);
            defer cfg.deinit(gpa);
            var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
            defer isel_res.deinit(gpa);
            var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
            defer alloc.deinit(gpa);
        }
    }

    // 2. Soft-float abs/neg on f16.
    {
        const F16Case = struct { in: u16, abs_exp: u16, neg_exp: u16 };
        const cases = [_]F16Case{
            .{ .in = 0x3C00, .abs_exp = 0x3C00, .neg_exp = 0xBC00 }, // +1.0
            .{ .in = 0xBC00, .abs_exp = 0x3C00, .neg_exp = 0x3C00 }, // -1.0
            .{ .in = 0x0000, .abs_exp = 0x0000, .neg_exp = 0x8000 }, // +0.0
            .{ .in = 0x8000, .abs_exp = 0x0000, .neg_exp = 0x0000 }, // -0.0
            .{ .in = 0x7C00, .abs_exp = 0x7C00, .neg_exp = 0xFC00 }, // +inf
            .{ .in = 0xFC00, .abs_exp = 0x7C00, .neg_exp = 0x7C00 }, // -inf
            .{ .in = 0xFEAB, .abs_exp = 0x7EAB, .neg_exp = 0x7EAB }, // -qNaN (payload 0x2AB preserved)
        };
        for ([_]bool{ true, false }) |is_abs| {
            var f = Func.init(if (is_abs) "p32_f16_abs" else "p32_f16_neg", t64);
            defer f.deinit(gpa);
            f.abi_cc = .aapcs64;
            try f.addRetType(gpa, .i16);
            const bb0 = try f.addBlock(gpa);
            const a = try f.addBlockParam(gpa, bb0, .i16);
            const mask = try f.addIconst(gpa, bb0, .i16, if (is_abs) 0x7FFF else 0x8000);
            const op: ir.Opcode = if (is_abs) .bit_and else .bit_xor;
            const out = try f.appendInst(gpa, bb0, op, .i16, .{ .bin = .{ .a = a, .b = mask } });
            _ = try f.addRet(gpa, bb0, &.{out});
            try verify_mod.verify(gpa, &f);
            for (cases) |c| {
                const exp: u64 = if (is_abs) c.abs_exp else c.neg_exp;
                try testing.expect(EvalResult.eql(.{ .ok = exp }, evalSsaFunc(&f, &.{c.in})));
            }
            var cfg = try Cfg.compute(gpa, &f);
            defer cfg.deinit(gpa);
            var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
            defer isel_res.deinit(gpa);
            var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
            defer alloc.deinit(gpa);
        }
    }

    // 3. Soft-float abs/neg on f80 (with junk upper 48 bits in hi).
    {
        const junk: u64 = 0xDEAD_BEEF_CAFE_0000;
        const F80Case = struct { lo: u64, hi: u64, abs_hi: u64, neg_hi: u64 };
        const cases = [_]F80Case{
            .{ .lo = 0x8000_0000_0000_0000, .hi = junk | 0x3FFF, .abs_hi = 0x3FFF, .neg_hi = 0xBFFF }, // +1.0
            .{ .lo = 0x8000_0000_0000_0000, .hi = junk | 0xBFFF, .abs_hi = 0x3FFF, .neg_hi = 0x3FFF }, // -1.0
            .{ .lo = 0, .hi = junk | 0x0000, .abs_hi = 0x0000, .neg_hi = 0x8000 }, // +0.0
            .{ .lo = 0, .hi = junk | 0x8000, .abs_hi = 0x0000, .neg_hi = 0x0000 }, // -0.0
            .{ .lo = 0x8000_0000_0000_0000, .hi = junk | 0x7FFF, .abs_hi = 0x7FFF, .neg_hi = 0xFFFF }, // +inf
            .{ .lo = 0xC000_1234_5678_9ABC, .hi = junk | 0xFFFF, .abs_hi = 0x7FFF, .neg_hi = 0x7FFF }, // -qNaN (payload preserved)
        };
        for ([_]bool{ true, false }) |is_abs| {
            var f = Func.init(if (is_abs) "p32_f80_abs" else "p32_f80_neg", t64);
            defer f.deinit(gpa);
            f.abi_cc = .aapcs64;
            try f.addRetType(gpa, .i64);
            const bb0 = try f.addBlock(gpa);
            const lo = try f.addBlockParam(gpa, bb0, .i64);
            const hi = try f.addBlockParam(gpa, bb0, .i64);
            const out_hi = if (is_abs) blk: {
                const m = try f.addIconst(gpa, bb0, .i64, 0x7FFF);
                break :blk try f.appendInst(gpa, bb0, .bit_and, .i64, .{ .bin = .{ .a = hi, .b = m } });
            } else blk: {
                const hi_m = try f.addIconst(gpa, bb0, .i64, 0xFFFF);
                const hi16 = try f.appendInst(gpa, bb0, .bit_and, .i64, .{ .bin = .{ .a = hi, .b = hi_m } });
                const s_m = try f.addIconst(gpa, bb0, .i64, 0x8000);
                break :blk try f.appendInst(gpa, bb0, .bit_xor, .i64, .{ .bin = .{ .a = hi16, .b = s_m } });
            };
            // Return hi directly in evaluator test while keeping lo live for pair ISel coverage.
            const zero = try f.addIconst(gpa, bb0, .i64, 0);
            const lo_keep = try f.appendInst(gpa, bb0, .bit_and, .i64, .{ .bin = .{ .a = lo, .b = zero } });
            const out = try f.appendInst(gpa, bb0, .bit_or, .i64, .{ .bin = .{ .a = out_hi, .b = lo_keep } });
            _ = try f.addRet(gpa, bb0, &.{out});
            try verify_mod.verify(gpa, &f);
            for (cases) |c| {
                const exp = if (is_abs) c.abs_hi else c.neg_hi;
                try testing.expect(EvalResult.eql(.{ .ok = exp }, evalSsaFunc(&f, &.{ c.lo, c.hi })));
            }
            var cfg = try Cfg.compute(gpa, &f);
            defer cfg.deinit(gpa);
            var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
            defer isel_res.deinit(gpa);
            var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
            defer alloc.deinit(gpa);
        }
    }

    // 4. Soft-float abs/neg on f128.
    {
        const F128Case = struct { lo: u64, hi: u64, abs_hi: u64, neg_hi: u64 };
        const cases = [_]F128Case{
            .{ .lo = 0, .hi = 0x3FFF_0000_0000_0000, .abs_hi = 0x3FFF_0000_0000_0000, .neg_hi = 0xBFFF_0000_0000_0000 }, // +1.0
            .{ .lo = 0, .hi = 0xBFFF_0000_0000_0000, .abs_hi = 0x3FFF_0000_0000_0000, .neg_hi = 0x3FFF_0000_0000_0000 }, // -1.0
            .{ .lo = 0, .hi = 0x0000_0000_0000_0000, .abs_hi = 0x0000_0000_0000_0000, .neg_hi = 0x8000_0000_0000_0000 }, // +0.0
            .{ .lo = 0, .hi = 0x8000_0000_0000_0000, .abs_hi = 0x0000_0000_0000_0000, .neg_hi = 0x0000_0000_0000_0000 }, // -0.0
            .{ .lo = 0, .hi = 0x7FFF_0000_0000_0000, .abs_hi = 0x7FFF_0000_0000_0000, .neg_hi = 0xFFFF_0000_0000_0000 }, // +inf
            .{ .lo = 0x1234_5678_9ABC_DEF0, .hi = 0xFFFF_8000_0000_0001, .abs_hi = 0x7FFF_8000_0000_0001, .neg_hi = 0x7FFF_8000_0000_0001 }, // -qNaN
        };
        for ([_]bool{ true, false }) |is_abs| {
            var f = Func.init(if (is_abs) "p32_f128_abs" else "p32_f128_neg", t64);
            defer f.deinit(gpa);
            f.abi_cc = .aapcs64;
            try f.addRetType(gpa, .i64);
            const bb0 = try f.addBlock(gpa);
            const lo = try f.addBlockParam(gpa, bb0, .i64);
            const hi = try f.addBlockParam(gpa, bb0, .i64);
            const mask = try f.addIconst(gpa, bb0, .i64, if (is_abs) 0x7FFF_FFFF_FFFF_FFFF else 0x8000_0000_0000_0000);
            const op: ir.Opcode = if (is_abs) .bit_and else .bit_xor;
            const out_hi = try f.appendInst(gpa, bb0, op, .i64, .{ .bin = .{ .a = hi, .b = mask } });
            const zero = try f.addIconst(gpa, bb0, .i64, 0);
            const lo_keep = try f.appendInst(gpa, bb0, .bit_and, .i64, .{ .bin = .{ .a = lo, .b = zero } });
            const out = try f.appendInst(gpa, bb0, .bit_or, .i64, .{ .bin = .{ .a = out_hi, .b = lo_keep } });
            _ = try f.addRet(gpa, bb0, &.{out});
            try verify_mod.verify(gpa, &f);
            for (cases) |c| {
                const exp = if (is_abs) c.abs_hi else c.neg_hi;
                try testing.expect(EvalResult.eql(.{ .ok = exp }, evalSsaFunc(&f, &.{ c.lo, c.hi })));
            }
            var cfg = try Cfg.compute(gpa, &f);
            defer cfg.deinit(gpa);
            var isel_res = try a64_isel.select(gpa, &f, &cfg, .{});
            defer isel_res.deinit(gpa);
            var alloc = try regalloc.allocate(gpa, &isel_res.vfunc);
            defer alloc.deinit(gpa);
        }
    }
}
