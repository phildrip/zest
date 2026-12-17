//! Fail-closed mechanical exporter from `ZestSSA` IR (`ir.Func`) to Lean 4
//! `ZestProofs.SsaIr.Func` definitions.
//!
//! Why: Eliminates manual transcription between Zest's compiler IR and Lean 4
//! formal proofs. Every exported Lean `SsaIr.Func` is mechanically derived from
//! the exact `ir.Func` data structure manipulated by ZestSSA passes (`gvn`,
//! `simplify_cfg`, `range`), shrinking the verification TCB.
//!
//! How: Performs a zero-allocation `validateExportable` pre-pass before writing
//! any bytes so unsupported opcodes, terminators, or scalar types fail closed
//! atomically without emitting partial or stubbed Lean code.

const std = @import("std");
const ir = @import("ir.zig");
const Func = ir.Func;
const Allocator = std.mem.Allocator;

pub const ExportError = error{
    UnsupportedOp,
    UnsupportedTerm,
    UnsupportedType,
    EmptyFunction,
    MissingTerminator,
    UnexpectedBlockParam,
    MalformedFunc,
    InvalidIdentifier,
} || std.Io.Writer.Error || Allocator.Error;

/// Maps a modeled `ir.ScalarType` to its Lean `SsaIr.Ty` constructor name.
/// Returns `error.UnsupportedType` for non-scalar or unmodeled types (`void`, `i128`, floats, `ptr`, vectors).
fn leanTyName(ty: ir.ScalarType) ExportError![]const u8 {
    return switch (ty) {
        .i1 => ".i1",
        .i8 => ".i8",
        .i16 => ".i16",
        .i32 => ".i32",
        .i64 => ".i64",
        else => error.UnsupportedType,
    };
}

/// Maps `ir.ICmpCond` 1-to-1 to its Lean `SsaIr.Cond` constructor name.
fn leanCondName(cond: ir.ICmpCond) []const u8 {
    return switch (cond) {
        .eq => ".eq",
        .ne => ".ne",
        .slt => ".slt",
        .sle => ".sle",
        .sgt => ".sgt",
        .sge => ".sge",
        .ult => ".ult",
        .ule => ".ule",
        .ugt => ".ugt",
        .uge => ".uge",
    };
}

/// Validates that `name` is a non-empty ASCII Lean 4 identifier (`[A-Za-z_][A-Za-z0-9_]*`)
/// fitting within `max_len` bytes.
fn validateIdentifier(name: []const u8, max_len: usize) ExportError!void {
    if (name.len == 0 or name.len > max_len) return error.InvalidIdentifier;
    if (!(std.ascii.isAlphabetic(name[0]) or name[0] == '_')) return error.InvalidIdentifier;
    for (name[1..]) |ch| {
        if (!(std.ascii.isAlphanumeric(ch) or ch == '_')) return error.InvalidIdentifier;
    }
}

/// Bounds-checked `InstId` lookup returning `error.MalformedFunc` instead of panicking.
fn getInstChecked(func: *const Func, iid: ir.InstId) ExportError!*const ir.Inst {
    if (iid == .none) return error.MalformedFunc;
    const idx = iid.index();
    if (idx >= func.insts.items.len) return error.MalformedFunc;
    return &func.insts.items[idx];
}

/// Bounds-checked `BlockId` lookup returning `error.MalformedFunc` instead of panicking.
fn getBlockChecked(func: *const Func, bbid: ir.BlockId) ExportError!*const ir.Block {
    if (bbid == .none) return error.MalformedFunc;
    const idx = bbid.index();
    if (idx >= func.blocks.items.len) return error.MalformedFunc;
    return &func.blocks.items[idx];
}

/// Validates an `ExtraRange` slice of `InstId`s and checks that every referenced
/// instruction exists and matches `target_blk`'s parameter list (when non-null).
fn validateEdgeArgs(func: *const Func, range: ir.ExtraRange, target_blk: ?*const ir.Block) ExportError!void {
    const end = @as(u64, range.start) + @as(u64, range.len);
    if (end > func.extra.items.len) return error.MalformedFunc;
    const args = func.extraInsts(range);
    if (target_blk) |tblk| {
        if (args.len != tblk.params.items.len) return error.MalformedFunc;
        for (args, tblk.params.items) |aid, pid| {
            const ainst = try getInstChecked(func, aid);
            const pinst = try getInstChecked(func, pid);
            _ = try leanTyName(ainst.ty);
            if (ainst.ty != pinst.ty) return error.UnsupportedType;
        }
    } else {
        for (args) |aid| {
            const ainst = try getInstChecked(func, aid);
            _ = try leanTyName(ainst.ty);
        }
    }
}

/// Validates a single non-terminator instruction against the `SsaIr` formal subset.
fn validateInst(func: *const Func, iid: ir.InstId) ExportError!void {
    const inst = try getInstChecked(func, iid);
    if (inst.op == .block_param) return error.UnexpectedBlockParam;
    if (inst.op.isTerminator()) return error.UnsupportedTerm;

    switch (inst.op) {
        .iconst => {
            _ = try leanTyName(inst.ty);
        },
        .add,
        .sub,
        .mul,
        .div_u,
        .div_s,
        .rem_u,
        .rem_s,
        .bit_and,
        .bit_or,
        .bit_xor,
        => {
            _ = try leanTyName(inst.ty);
            const a = try getInstChecked(func, inst.data.bin.a);
            const b = try getInstChecked(func, inst.data.bin.b);
            if (a.ty != inst.ty or b.ty != inst.ty) return error.UnsupportedType;
        },
        .shl, .shr_u, .shr_s, .rotl, .rotr => {
            _ = try leanTyName(inst.ty);
            if (inst.ty == .i1) return error.UnsupportedType;
            const a = try getInstChecked(func, inst.data.bin.a);
            const b = try getInstChecked(func, inst.data.bin.b);
            if (a.ty != inst.ty or b.ty != inst.ty) return error.UnsupportedType;
        },
        .mul_hi_u => {
            if (inst.ty != .i64) return error.UnsupportedType;
            const a = try getInstChecked(func, inst.data.bin.a);
            const b = try getInstChecked(func, inst.data.bin.b);
            if (a.ty != .i64 or b.ty != .i64) return error.UnsupportedType;
        },
        .neg, .bit_not, .clz, .ctz, .popcnt, .bswap => {
            _ = try leanTyName(inst.ty);
            const a = try getInstChecked(func, inst.data.un.a);
            if (a.ty != inst.ty) return error.UnsupportedType;
        },
        .zext, .sext => {
            _ = try leanTyName(inst.ty);
            const a = try getInstChecked(func, inst.data.un.a);
            _ = try leanTyName(a.ty);
            if (a.ty.bitSize(func.target) >= inst.ty.bitSize(func.target)) return error.UnsupportedType;
        },
        .trunc => {
            _ = try leanTyName(inst.ty);
            const a = try getInstChecked(func, inst.data.un.a);
            _ = try leanTyName(a.ty);
            if (a.ty.bitSize(func.target) <= inst.ty.bitSize(func.target)) return error.UnsupportedType;
        },
        .icmp => {
            if (inst.ty != .i1) return error.UnsupportedType;
            const a = try getInstChecked(func, inst.data.icmp.a);
            const b = try getInstChecked(func, inst.data.icmp.b);
            _ = try leanTyName(a.ty);
            if (a.ty != b.ty) return error.UnsupportedType;
        },
        .select => {
            _ = try leanTyName(inst.ty);
            const c = try getInstChecked(func, inst.data.select.cond);
            const t = try getInstChecked(func, inst.data.select.t);
            const f = try getInstChecked(func, inst.data.select.f);
            if (c.ty != .i1 or t.ty != inst.ty or f.ty != inst.ty) return error.UnsupportedType;
        },
        else => return error.UnsupportedOp,
    }
}

/// Validates a block terminator against the `SsaIr.Term` formal subset.
fn validateTerm(func: *const Func, iid: ir.InstId) ExportError!void {
    const inst = try getInstChecked(func, iid);
    switch (inst.op) {
        .jmp => {
            const tblk = try getBlockChecked(func, inst.data.jmp.target);
            try validateEdgeArgs(func, inst.data.jmp.args, tblk);
        },
        .br_if => {
            const c = try getInstChecked(func, inst.data.br_if.cond);
            if (c.ty != .i1) return error.UnsupportedType;
            if (@as(u64, inst.data.br_if.payload) + 6 > func.extra.items.len) return error.MalformedFunc;
            const br = func.getBrIf(inst.data.br_if.payload);
            const then_blk = try getBlockChecked(func, br.then_bb);
            const else_blk = try getBlockChecked(func, br.else_bb);
            try validateEdgeArgs(func, br.then_args, then_blk);
            try validateEdgeArgs(func, br.else_args, else_blk);
        },
        .br_table => {
            const val = try getInstChecked(func, inst.data.br_table.val);
            _ = try leanTyName(val.ty);
            if (@as(u64, inst.data.br_table.payload) + 4 > func.extra.items.len) return error.MalformedFunc;
            const view = func.getBrTable(inst.data.br_table.payload);
            const def_blk = try getBlockChecked(func, view.default_bb);
            try validateEdgeArgs(func, view.default_args, def_blk);
            const cases_end = @as(u64, view.cases_base) + @as(u64, view.case_count) * 7;
            if (cases_end > func.extra.items.len) return error.MalformedFunc;
            for (0..view.case_count) |ci| {
                const c = view.caseAt(func, @intCast(ci));
                const tblk = try getBlockChecked(func, c.target);
                try validateEdgeArgs(func, c.args, tblk);
            }
        },
        .ret => {
            const end = @as(u64, inst.data.ret.vals.start) + @as(u64, inst.data.ret.vals.len);
            if (end > func.extra.items.len) return error.MalformedFunc;
            const vals = func.extraInsts(inst.data.ret.vals);
            if (vals.len > 1) return error.UnsupportedTerm;
            try validateEdgeArgs(func, inst.data.ret.vals, null);
        },
        .trap, .unreach => {},
        else => return error.UnsupportedTerm,
    }
}

/// Validates that `func` lies entirely within the scalar integer/CFG subset
/// modeled by `ZestProofs.SsaIr`.
///
/// Why: Running this zero-allocation pre-pass before writing guarantees
/// fail-closed atomicity — unsupported or malformed functions never emit
/// partial Lean code and never panic on invalid indices.
pub fn validateExportable(func: *const Func) ExportError!void {
    if (func.blocks.items.len == 0) return error.EmptyFunction;
    for (func.ret_types.items) |rt| {
        _ = try leanTyName(rt);
    }
    for (func.blocks.items) |*blk| {
        for (blk.params.items) |pid| {
            const pinst = try getInstChecked(func, pid);
            if (pinst.op != .block_param) return error.UnexpectedBlockParam;
            _ = try leanTyName(pinst.ty);
        }
        if (blk.insts.items.len == 0) return error.MissingTerminator;
        const term_id = blk.insts.items[blk.insts.items.len - 1];
        const term_inst = try getInstChecked(func, term_id);
        if (!term_inst.op.isTerminator()) return error.MissingTerminator;
        for (blk.insts.items[0 .. blk.insts.items.len - 1]) |iid| {
            try validateInst(func, iid);
        }
        try validateTerm(func, term_id);
    }
}

/// Writes a Lean 4 string literal with `\` and `"` escaped.
fn writeLeanString(writer: *std.Io.Writer, s: []const u8) std.Io.Writer.Error!void {
    try writer.writeByte('"');
    for (s) |ch| {
        switch (ch) {
            '\\' => try writer.writeAll("\\\\"),
            '"' => try writer.writeAll("\\\""),
            '\n' => try writer.writeAll("\\n"),
            '\r' => try writer.writeAll("\\r"),
            '\t' => try writer.writeAll("\\t"),
            else => try writer.writeByte(ch),
        }
    }
    try writer.writeByte('"');
}

/// Writes a Lean `List Nat` of `InstId` indices (`[0, 1, 2]`).
fn writeInstIdList(writer: *std.Io.Writer, ids: []const ir.InstId) std.Io.Writer.Error!void {
    try writer.writeByte('[');
    for (ids, 0..) |id, i| {
        if (i > 0) try writer.writeAll(", ");
        try writer.print("{d}", .{id.index()});
    }
    try writer.writeByte(']');
}

/// Writes one `SsaIr.Inst` literal (`{ id := ..., ty := ..., op := ... }`).
fn writeInst(writer: *std.Io.Writer, func: *const Func, iid: ir.InstId) ExportError!void {
    const inst = func.instConst(iid);
    const ty_s = try leanTyName(inst.ty);
    try writer.print("{{ id := {d}, ty := {s}, op := ", .{ iid.index(), ty_s });
    switch (inst.op) {
        .iconst => try writer.print(".iconst 0x{x}#64", .{inst.data.imm64}),
        .add => try writer.print(".add {d} {d}", .{ inst.data.bin.a.index(), inst.data.bin.b.index() }),
        .sub => try writer.print(".sub {d} {d}", .{ inst.data.bin.a.index(), inst.data.bin.b.index() }),
        .mul => try writer.print(".mul {d} {d}", .{ inst.data.bin.a.index(), inst.data.bin.b.index() }),
        .mul_hi_u => try writer.print(".mulHiU {d} {d}", .{ inst.data.bin.a.index(), inst.data.bin.b.index() }),
        .div_u => try writer.print(".divU {d} {d}", .{ inst.data.bin.a.index(), inst.data.bin.b.index() }),
        .div_s => try writer.print(".divS {d} {d}", .{ inst.data.bin.a.index(), inst.data.bin.b.index() }),
        .rem_u => try writer.print(".remU {d} {d}", .{ inst.data.bin.a.index(), inst.data.bin.b.index() }),
        .rem_s => try writer.print(".remS {d} {d}", .{ inst.data.bin.a.index(), inst.data.bin.b.index() }),
        .bit_and => try writer.print(".bitAnd {d} {d}", .{ inst.data.bin.a.index(), inst.data.bin.b.index() }),
        .bit_or => try writer.print(".bitOr {d} {d}", .{ inst.data.bin.a.index(), inst.data.bin.b.index() }),
        .bit_xor => try writer.print(".bitXor {d} {d}", .{ inst.data.bin.a.index(), inst.data.bin.b.index() }),
        .shl => try writer.print(".shl {d} {d}", .{ inst.data.bin.a.index(), inst.data.bin.b.index() }),
        .shr_u => try writer.print(".shrU {d} {d}", .{ inst.data.bin.a.index(), inst.data.bin.b.index() }),
        .shr_s => try writer.print(".shrS {d} {d}", .{ inst.data.bin.a.index(), inst.data.bin.b.index() }),
        .neg => try writer.print(".neg {d}", .{inst.data.un.a.index()}),
        .bit_not => try writer.print(".bitNot {d}", .{inst.data.un.a.index()}),
        .clz => try writer.print(".clz {d}", .{inst.data.un.a.index()}),
        .ctz => try writer.print(".ctz {d}", .{inst.data.un.a.index()}),
        .popcnt => try writer.print(".popcnt {d}", .{inst.data.un.a.index()}),
        .bswap => try writer.print(".bswap {d}", .{inst.data.un.a.index()}),
        .rotl => try writer.print(".rotl {d} {d}", .{ inst.data.bin.a.index(), inst.data.bin.b.index() }),
        .rotr => try writer.print(".rotr {d} {d}", .{ inst.data.bin.a.index(), inst.data.bin.b.index() }),
        .zext => {
            const src_ty = try leanTyName(func.instConst(inst.data.un.a).ty);
            try writer.print(".zext {s} {d}", .{ src_ty, inst.data.un.a.index() });
        },
        .sext => {
            const src_ty = try leanTyName(func.instConst(inst.data.un.a).ty);
            try writer.print(".sext {s} {d}", .{ src_ty, inst.data.un.a.index() });
        },
        .trunc => try writer.print(".trunc {d}", .{inst.data.un.a.index()}),
        .icmp => {
            const op_ty = try leanTyName(func.instConst(inst.data.icmp.a).ty);
            try writer.print(".icmp {s} {s} {d} {d}", .{
                leanCondName(inst.data.icmp.cond),
                op_ty,
                inst.data.icmp.a.index(),
                inst.data.icmp.b.index(),
            });
        },
        .select => try writer.print(".select {d} {d} {d}", .{
            inst.data.select.cond.index(),
            inst.data.select.t.index(),
            inst.data.select.f.index(),
        }),
        else => return error.UnsupportedOp,
    }
    try writer.writeAll(" }");
}

/// Writes one `SsaIr.Term` literal for a basic-block terminator.
fn writeTerm(writer: *std.Io.Writer, func: *const Func, iid: ir.InstId) ExportError!void {
    const inst = func.instConst(iid);
    switch (inst.op) {
        .jmp => {
            try writer.print(".jmp {d} ", .{inst.data.jmp.target.index()});
            try writeInstIdList(writer, func.extraInsts(inst.data.jmp.args));
        },
        .br_if => {
            const br = func.getBrIf(inst.data.br_if.payload);
            try writer.print(".brIf {d} {d} ", .{ inst.data.br_if.cond.index(), br.then_bb.index() });
            try writeInstIdList(writer, func.extraInsts(br.then_args));
            try writer.print(" {d} ", .{br.else_bb.index()});
            try writeInstIdList(writer, func.extraInsts(br.else_args));
        },
        .br_table => {
            const view = func.getBrTable(inst.data.br_table.payload);
            try writer.print(".brTable {d} {d} ", .{ inst.data.br_table.val.index(), view.default_bb.index() });
            try writeInstIdList(writer, func.extraInsts(view.default_args));
            try writer.writeAll(" [");
            for (0..view.case_count) |ci| {
                if (ci > 0) try writer.writeAll(", ");
                const c = view.caseAt(func, @intCast(ci));
                try writer.print("{{ lo := 0x{x}#64, hi := 0x{x}#64, target := {d}, args := ", .{
                    c.lo,
                    c.hi,
                    c.target.index(),
                });
                try writeInstIdList(writer, func.extraInsts(c.args));
                try writer.writeAll(" }");
            }
            try writer.writeByte(']');
        },
        .ret => {
            try writer.writeAll(".ret ");
            try writeInstIdList(writer, func.extraInsts(inst.data.ret.vals));
        },
        .trap => try writer.writeAll(".trap"),
        .unreach => try writer.writeAll(".unreach"),
        else => return error.UnsupportedTerm,
    }
}

/// Writes a Lean 4 `def <def_name> : ZestProofs.SsaIr.Func := ...` definition
/// for `func` into `writer`. Fails closed with zero bytes written if any block,
/// instruction, terminator, or type is unsupported.
pub fn exportFunc(writer: *std.Io.Writer, def_name: []const u8, func: *const Func) ExportError!void {
    try validateIdentifier(def_name, 128);
    try validateExportable(func);

    try writer.print("def {s} : ZestProofs.SsaIr.Func := {{\n  name := ", .{def_name});
    try writeLeanString(writer, func.name);
    try writer.writeAll(",\n  blocks := [\n");

    for (func.blocks.items, 0..) |*blk, bi| {
        try writer.writeAll("    { params := [");
        for (blk.params.items, 0..) |pid, pi| {
            if (pi > 0) try writer.writeAll(", ");
            const pty = try leanTyName(func.instConst(pid).ty);
            try writer.print("{{ id := {d}, ty := {s} }}", .{ pid.index(), pty });
        }
        try writer.writeAll("],\n      insts := [\n");

        const body_len = blk.insts.items.len - 1;
        for (blk.insts.items[0..body_len], 0..) |iid, ii| {
            try writer.writeAll("        ");
            try writeInst(writer, func, iid);
            if (ii + 1 < body_len) try writer.writeByte(',');
            try writer.writeByte('\n');
        }
        try writer.writeAll("      ],\n      term := ");
        try writeTerm(writer, func, blk.insts.items[body_len]);
        try writer.writeAll(" }");
        if (bi + 1 < func.blocks.items.len) try writer.writeByte(',');
        try writer.writeByte('\n');
    }

    try writer.writeAll("  ]\n}\n");
}

/// Convenience wrapper that allocates and returns the exported Lean 4 definition.
pub fn exportFuncAlloc(gpa: Allocator, def_name: []const u8, func: *const Func) ExportError![]u8 {
    var out = std.Io.Writer.Allocating.init(gpa);
    errdefer out.deinit();
    try exportFunc(&out.writer, def_name, func);
    return out.toOwnedSlice();
}

/// Writes a `(before, after)` pair of `ZestProofs.SsaIr.Func` definitions
/// (`<pair_name>_before` and `<pair_name>_after`) for translation validation.
///
/// Why: Validates both functions before writing any output so a failure in
/// `after_func` never leaves a dangling `before_func` in the output stream.
pub fn exportTranslationValidationPair(
    writer: *std.Io.Writer,
    pair_name: []const u8,
    before_func: *const Func,
    after_func: *const Func,
) ExportError!void {
    try validateIdentifier(pair_name, 120);
    try validateExportable(before_func);
    try validateExportable(after_func);

    var before_name_buf: [128]u8 = undefined;
    var after_name_buf: [128]u8 = undefined;
    const before_name = std.fmt.bufPrint(&before_name_buf, "{s}_before", .{pair_name}) catch return error.InvalidIdentifier;
    const after_name = std.fmt.bufPrint(&after_name_buf, "{s}_after", .{pair_name}) catch return error.InvalidIdentifier;

    try exportFunc(writer, before_name, before_func);
    try writer.writeByte('\n');
    try exportFunc(writer, after_name, after_func);
}

// ---------------------------------------------------------------------------
// Unit Tests
// ---------------------------------------------------------------------------

const testing = std.testing;

test "export_lean: straight-line ALU, shifts, bswap, casts" {
    const gpa = testing.allocator;
    var f = Func.init("alu_sample", .{});
    defer f.deinit(gpa);
    try f.addRetType(gpa, .i32);

    const bb0 = try f.addBlock(gpa);
    const x = try f.addBlockParam(gpa, bb0, .i32);
    const y = try f.addBlockParam(gpa, bb0, .i32);
    const sum = try f.appendInst(gpa, bb0, .add, .i32, .{ .bin = .{ .a = x, .b = y } });
    const sw = try f.appendInst(gpa, bb0, .bswap, .i32, .{ .un = .{ .a = sum } });
    const wide = try f.appendInst(gpa, bb0, .sext, .i64, .{ .un = .{ .a = sw } });
    const back = try f.appendInst(gpa, bb0, .trunc, .i32, .{ .un = .{ .a = wide } });
    _ = try f.addRet(gpa, bb0, &.{back});

    const lean = try exportFuncAlloc(gpa, "aluSample", &f);
    defer gpa.free(lean);

    try testing.expect(std.mem.indexOf(u8, lean, "def aluSample : ZestProofs.SsaIr.Func :=") != null);
    try testing.expect(std.mem.indexOf(u8, lean, ".add 0 1") != null);
    try testing.expect(std.mem.indexOf(u8, lean, ".bswap 2") != null);
    try testing.expect(std.mem.indexOf(u8, lean, ".sext .i32 3") != null);
    try testing.expect(std.mem.indexOf(u8, lean, ".trunc 4") != null);
    try testing.expect(std.mem.indexOf(u8, lean, ".ret [5]") != null);
}

test "export_lean: icmp + select + br_if + br_table + counted loop with block params" {
    const gpa = testing.allocator;
    var f = Func.init("loop_and_switch", .{});
    defer f.deinit(gpa);
    try f.addRetType(gpa, .i64);

    const bb0 = try f.addBlock(gpa);
    const bb1 = try f.addBlock(gpa);
    const bb2 = try f.addBlock(gpa);
    const bb3 = try f.addBlock(gpa);

    const n = try f.addBlockParam(gpa, bb0, .i64);
    const c0 = try f.addIconst(gpa, bb0, .i64, 0);
    const c1 = try f.addIconst(gpa, bb0, .i64, 1);
    const is_zero = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = n, .b = c0 } });
    const init_acc = try f.appendInst(gpa, bb0, .select, .i64, .{ .select = .{ .cond = is_zero, .t = c1, .f = c0 } });
    _ = try f.addBrTable(gpa, bb0, n, bb1, &.{ c0, init_acc }, &.{
        .{ .lo = 0, .hi = 0, .target = bb3, .args = &.{init_acc} },
    });

    const idx = try f.addBlockParam(gpa, bb1, .i64);
    const acc = try f.addBlockParam(gpa, bb1, .i64);
    const cmp = try f.appendInst(gpa, bb1, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = idx, .b = n } });
    _ = try f.addBrIf(gpa, bb1, cmp, bb2, &.{}, bb3, &.{acc});

    const next_acc = try f.appendInst(gpa, bb2, .add, .i64, .{ .bin = .{ .a = acc, .b = idx } });
    const next_idx = try f.appendInst(gpa, bb2, .add, .i64, .{ .bin = .{ .a = idx, .b = c1 } });
    _ = try f.addJmp(gpa, bb2, bb1, &.{ next_idx, next_acc });

    const out_v = try f.addBlockParam(gpa, bb3, .i64);
    _ = try f.addRet(gpa, bb3, &.{out_v});

    const lean = try exportFuncAlloc(gpa, "loopAndSwitch", &f);
    defer gpa.free(lean);

    try testing.expect(std.mem.indexOf(u8, lean, ".select ") != null);
    try testing.expect(std.mem.indexOf(u8, lean, ".brTable ") != null);
    try testing.expect(std.mem.indexOf(u8, lean, ".brIf ") != null);
    try testing.expect(std.mem.indexOf(u8, lean, ".jmp 1 ") != null);
}

test "export_lean: exportTranslationValidationPair emits both before and after" {
    const gpa = testing.allocator;
    var f1 = Func.init("tv_before", .{});
    defer f1.deinit(gpa);
    try f1.addRetType(gpa, .i64);
    const b1 = try f1.addBlock(gpa);
    const x1 = try f1.addBlockParam(gpa, b1, .i64);
    const c0 = try f1.addIconst(gpa, b1, .i64, 0);
    const s1 = try f1.appendInst(gpa, b1, .add, .i64, .{ .bin = .{ .a = x1, .b = c0 } });
    _ = try f1.addRet(gpa, b1, &.{s1});

    var f2 = Func.init("tv_after", .{});
    defer f2.deinit(gpa);
    try f2.addRetType(gpa, .i64);
    const b2 = try f2.addBlock(gpa);
    const x2 = try f2.addBlockParam(gpa, b2, .i64);
    _ = try f2.addRet(gpa, b2, &.{x2});

    var out = std.Io.Writer.Allocating.init(gpa);
    defer out.deinit();
    try exportTranslationValidationPair(&out.writer, "addZero", &f1, &f2);
    const text = out.written();
    try testing.expect(std.mem.indexOf(u8, text, "def addZero_before : ZestProofs.SsaIr.Func :=") != null);
    try testing.expect(std.mem.indexOf(u8, text, "def addZero_after : ZestProofs.SsaIr.Func :=") != null);
}

test "export_lean: fails closed atomically on unsupported ops, types, and malformed blocks" {
    const gpa = testing.allocator;

    // 1. Empty function
    {
        var f = Func.init("empty", .{});
        defer f.deinit(gpa);
        try testing.expectError(error.EmptyFunction, exportFuncAlloc(gpa, "empty", &f));
    }

    // 2. Unsupported op: call
    {
        var f = Func.init("has_call", .{});
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const res = try f.addCall(gpa, bb0, .i64, .extern_sym, 0, 0, &.{});
        _ = try f.addRet(gpa, bb0, &.{res});
        var out = std.Io.Writer.Allocating.init(gpa);
        defer out.deinit();
        try testing.expectError(error.UnsupportedOp, exportFunc(&out.writer, "hasCall", &f));
        try testing.expectEqual(@as(usize, 0), out.written().len);
    }

    // 3. Unsupported op: load
    {
        var f = Func.init("has_load", .{});
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .i64);
        const v = try f.appendInst(gpa, bb0, .load, .i64, .{ .load = .{ .ptr = p, .off = 0, .flags = .{} } });
        _ = try f.addRet(gpa, bb0, &.{v});
        try testing.expectError(error.UnsupportedOp, exportFuncAlloc(gpa, "hasLoad", &f));
    }

    // 4. Unsupported op: store
    {
        var f = Func.init("has_store", .{});
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const p = try f.addBlockParam(gpa, bb0, .i64);
        const v = try f.addIconst(gpa, bb0, .i64, 1);
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = p, .val = v, .off = 0, .flags = .{} } });
        _ = try f.addRet(gpa, bb0, &.{});
        try testing.expectError(error.UnsupportedOp, exportFuncAlloc(gpa, "hasStore", &f));
    }

    // 5. Unsupported op/type: fadd / f32
    {
        var f = Func.init("has_fadd", .{});
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const a = try f.addBlockParam(gpa, bb0, .f32);
        const b = try f.addBlockParam(gpa, bb0, .f32);
        const s = try f.appendInst(gpa, bb0, .fadd, .f32, .{ .bin = .{ .a = a, .b = b } });
        _ = try f.addRet(gpa, bb0, &.{s});
        try testing.expectError(error.UnsupportedType, exportFuncAlloc(gpa, "hasFadd", &f));
    }

    // 6. Missing terminator
    {
        var f = Func.init("no_term", .{});
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        _ = try f.addIconst(gpa, bb0, .i64, 7);
        try testing.expectError(error.MissingTerminator, exportFuncAlloc(gpa, "noTerm", &f));
    }
}

test "export_lean: rejects i1 shifts, malformed IDs, mismatched operand types, and invalid identifiers" {
    const gpa = testing.allocator;

    // 1. i1 shift rejected
    {
        var f = Func.init("i1_shl", .{});
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const a = try f.addBlockParam(gpa, bb0, .i1);
        const b = try f.addBlockParam(gpa, bb0, .i1);
        const s = try f.appendInst(gpa, bb0, .shl, .i1, .{ .bin = .{ .a = a, .b = b } });
        _ = try f.addRet(gpa, bb0, &.{s});
        try testing.expectError(error.UnsupportedType, exportFuncAlloc(gpa, "i1Shl", &f));
    }

    // 2. Malformed InstId (.none / OOB) returns MalformedFunc instead of panicking
    {
        var f = Func.init("oob_ref", .{});
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const a = try f.addBlockParam(gpa, bb0, .i64);
        const s = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = a, .b = .none } });
        _ = try f.addRet(gpa, bb0, &.{s});
        try testing.expectError(error.MalformedFunc, exportFuncAlloc(gpa, "oobRef", &f));
    }

    // 3. OOB BlockId in jmp returns MalformedFunc
    {
        var f = Func.init("oob_bb", .{});
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        _ = try f.addJmp(gpa, bb0, ir.BlockId.fromIndex(99), &.{});
        try testing.expectError(error.MalformedFunc, exportFuncAlloc(gpa, "oobBb", &f));
    }

    // 4. trunc on non-narrowing width (i32 -> i64) rejected
    {
        var f = Func.init("bad_trunc", .{});
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const a = try f.addBlockParam(gpa, bb0, .i32);
        const t = try f.appendInst(gpa, bb0, .trunc, .i64, .{ .un = .{ .a = a } });
        _ = try f.addRet(gpa, bb0, &.{t});
        try testing.expectError(error.UnsupportedType, exportFuncAlloc(gpa, "badTrunc", &f));
    }

    // 5. icmp with mismatched operand types rejected
    {
        var f = Func.init("bad_icmp", .{});
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const a = try f.addBlockParam(gpa, bb0, .i32);
        const b = try f.addBlockParam(gpa, bb0, .i64);
        const c = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = a, .b = b } });
        _ = try f.addRet(gpa, bb0, &.{c});
        try testing.expectError(error.UnsupportedType, exportFuncAlloc(gpa, "badIcmp", &f));
    }

    // 6. select with non-i1 condition rejected
    {
        var f = Func.init("bad_select", .{});
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const c = try f.addBlockParam(gpa, bb0, .i32);
        const t = try f.addBlockParam(gpa, bb0, .i64);
        const fv = try f.addBlockParam(gpa, bb0, .i64);
        const s = try f.appendInst(gpa, bb0, .select, .i64, .{ .select = .{ .cond = c, .t = t, .f = fv } });
        _ = try f.addRet(gpa, bb0, &.{s});
        try testing.expectError(error.UnsupportedType, exportFuncAlloc(gpa, "badSelect", &f));
    }

    // 7. Invalid Lean identifier returns InvalidIdentifier
    {
        var f = Func.init("valid_fn", .{});
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const a = try f.addBlockParam(gpa, bb0, .i64);
        _ = try f.addRet(gpa, bb0, &.{a});
        try testing.expectError(error.InvalidIdentifier, exportFuncAlloc(gpa, "", &f));
        try testing.expectError(error.InvalidIdentifier, exportFuncAlloc(gpa, "1bad", &f));
        try testing.expectError(error.InvalidIdentifier, exportFuncAlloc(gpa, "bad name", &f));
        const long_name: [125]u8 = @splat('a');
        var out = std.Io.Writer.Allocating.init(gpa);
        defer out.deinit();
        try testing.expectError(error.InvalidIdentifier, exportTranslationValidationPair(&out.writer, &long_name, &f, &f));
    }
}
