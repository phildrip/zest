//! Fast standalone unit tests for ZestSSA (M1: IR, CFG/DomTree/LoopInfo, Verifier, Printer).

const std = @import("std");
const testing = std.testing;

const ir = @import("ir.zig");
const cfg_mod = @import("cfg.zig");
const verify_mod = @import("verify.zig");
const print_mod = @import("print.zig");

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
