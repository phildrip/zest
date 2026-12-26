//! Strict TDD unit tests, structural PTX 7.8 validator, and end-to-end Core `.zest`
//! compilation tests for the zero-LLVM `ZestSSA -> NVIDIA PTX 7.8 (sm_75+)` backend.
//!
//! Runs with zero LLVM and zero external CUDA toolkit:
//!   `zest test -fno-llvm --zig-lib-dir lib src/zest_ssa/ptx_test.zig`
//!
//! Because `ptxas` is not installed on this host, `validatePtx` enforces the real PTX 7.8
//! / `ptxas` (`sm_75`) structural rules: header/target/address-size directives, balanced
//! braces, terminating semicolons, exact virtual register declaration bounds, register-class
//! agreement (including `.b32` operands on `shfl.sync` and `.u32` shift counts on 64-bit
//! shifts), special-register isolation, `[__zest_pc+off]` bounds/alignment checks, shared
//! memory symbol declarations, unique labels, resolved `bra` targets, and warp masks.

const std = @import("std");
const testing = std.testing;

const ir = @import("../../ir.zig");
const cfg_mod = @import("../../cfg.zig");
const verify_mod = @import("../../verify.zig");
const emit_ptx = @import("emit_ptx.zig");

const Func = ir.Func;
const MemFlags = ir.MemFlags;
const TargetConfig = ir.TargetConfig;
const gpu_target: TargetConfig = .{ .ptr_bits = 64, .endian = .little };

// --- Strict structural PTX 7.8 / sm_75 validator ---

const ValidatedStats = struct {
    pred_decls: u32 = 0,
    b32_decls: u32 = 0,
    b64_decls: u32 = 0,
    f32_decls: u32 = 0,
    f64_decls: u32 = 0,
    b16_decls: u32 = 0,
    param_size: ?u32 = null,
    shared_size: ?u32 = null,
    shared_align: ?u32 = null,
    extern_shared_align: ?u32 = null,
    has_wg_atomic_slot: bool = false,
    bar_sync_count: u32 = 0,
    bar_warp_count: u32 = 0,
    shfl_count: u32 = 0,
    mma_count: u32 = 0,
    cp_async_count: u32 = 0,
    cp_async_commit_count: u32 = 0,
    cp_async_wait_count: u32 = 0,
    ldmatrix_count: u32 = 0,
    target_sm: u32 = 0,
    ret_count: u32 = 0,
    label_count: u32 = 0,
    branch_count: u32 = 0,
};

fn isSpecialReg(tok: []const u8) bool {
    const allowed = [_][]const u8{
        "%tid.x",    "%tid.y",    "%tid.z",
        "%ntid.x",   "%ntid.y",   "%ntid.z",
        "%ctaid.x",  "%ctaid.y",  "%ctaid.z",
        "%nctaid.x", "%nctaid.y", "%nctaid.z",
        "%laneid",
    };
    for (allowed) |s| {
        if (std.mem.eql(u8, tok, s)) return true;
    }
    return false;
}

fn parseVirtReg(tok: []const u8) ?struct { class: enum { pred, b32, b64, f32, f64, b16 }, idx: u32 } {
    if (tok.len < 3 or tok[0] != '%') return null;
    if (std.mem.startsWith(u8, tok, "%rd")) {
        const n = std.fmt.parseInt(u32, tok[3..], 10) catch return null;
        return .{ .class = .b64, .idx = n };
    }
    if (std.mem.startsWith(u8, tok, "%fd")) {
        const n = std.fmt.parseInt(u32, tok[3..], 10) catch return null;
        return .{ .class = .f64, .idx = n };
    }
    if (tok[1] == 'p') {
        const n = std.fmt.parseInt(u32, tok[2..], 10) catch return null;
        return .{ .class = .pred, .idx = n };
    }
    if (tok[1] == 'r') {
        const n = std.fmt.parseInt(u32, tok[2..], 10) catch return null;
        return .{ .class = .b32, .idx = n };
    }
    if (tok[1] == 'f') {
        const n = std.fmt.parseInt(u32, tok[2..], 10) catch return null;
        return .{ .class = .f32, .idx = n };
    }
    if (tok[1] == 'h') {
        const n = std.fmt.parseInt(u32, tok[2..], 10) catch return null;
        return .{ .class = .b16, .idx = n };
    }
    return null;
}

fn parseRegDeclCount(line: []const u8, prefix: []const u8) ?u32 {
    if (!std.mem.startsWith(u8, line, prefix)) return null;
    const rest = line[prefix.len..];
    const gt = std.mem.indexOfScalar(u8, rest, '>') orelse return null;
    return std.fmt.parseInt(u32, rest[0..gt], 10) catch null;
}

fn cleanOperandToken(raw: []const u8) []const u8 {
    return std.mem.trim(u8, raw, " \t\r,;{()}[]");
}

fn checkRegInBounds(stats: *const ValidatedStats, tok: []const u8) !void {
    if (tok.len == 0 or tok[0] != '%') return;
    if (isSpecialReg(tok)) return;
    const vr = parseVirtReg(tok) orelse {
        std.debug.print("PTX validator: unknown register '{s}'\n", .{tok});
        return error.InvalidPtxRegister;
    };
    const limit: u32 = switch (vr.class) {
        .pred => stats.pred_decls,
        .b32 => stats.b32_decls,
        .b64 => stats.b64_decls,
        .f32 => stats.f32_decls,
        .f64 => stats.f64_decls,
        .b16 => stats.b16_decls,
    };
    if (vr.idx >= limit) {
        std.debug.print("PTX validator: register '{s}' out of bounds (declared {d})\n", .{ tok, limit });
        return error.PtxRegisterOutOfBounds;
    }
}

fn validatePtx(gpa: std.mem.Allocator, ptx: []const u8, expected_entry: []const u8) !ValidatedStats {
    var stats: ValidatedStats = .{};
    var saw_version = false;
    var saw_target = false;
    var saw_addr64 = false;
    var saw_entry = false;
    var brace_depth: i32 = 0;
    var in_entry_body = false;

    var defined_labels: std.StringHashMapUnmanaged(void) = .empty;
    defer defined_labels.deinit(gpa);
    var branch_targets: std.ArrayListUnmanaged([]const u8) = .empty;
    defer branch_targets.deinit(gpa);

    var lines = std.mem.splitScalar(u8, ptx, '\n');
    while (lines.next()) |raw_line| {
        const no_comment = if (std.mem.indexOf(u8, raw_line, "//")) |idx| raw_line[0..idx] else raw_line;
        const line = std.mem.trim(u8, no_comment, " \t\r");
        if (line.len == 0) continue;

        if (std.mem.startsWith(u8, line, ".version ")) {
            saw_version = true;
            continue;
        }
        if (std.mem.startsWith(u8, line, ".target sm_")) {
            saw_target = true;
            const sm_str = line[".target sm_".len..];
            stats.target_sm = try std.fmt.parseInt(u32, sm_str, 10);
            continue;
        }
        if (std.mem.eql(u8, line, ".address_size 64")) {
            saw_addr64 = true;
            continue;
        }
        if (std.mem.startsWith(u8, line, ".extern .shared .align ")) {
            try testing.expect(!in_entry_body);
            try testing.expect(std.mem.endsWith(u8, line, ".b8 __zest_smem[];"));
            const after_align = line[".extern .shared .align ".len..];
            const sp = std.mem.indexOfScalar(u8, after_align, ' ') orelse return error.InvalidPtxShared;
            const sh_align = try std.fmt.parseInt(u32, after_align[0..sp], 10);
            try testing.expect(sh_align >= 16 and std.math.isPowerOfTwo(sh_align));
            stats.extern_shared_align = sh_align;
            continue;
        }
        if (std.mem.startsWith(u8, line, ".visible .entry ")) {
            const after = line[".visible .entry ".len..];
            const paren = std.mem.indexOfScalar(u8, after, '(') orelse return error.InvalidPtxEntry;
            try testing.expectEqualStrings(expected_entry, after[0..paren]);
            saw_entry = true;
            continue;
        }
        if (std.mem.startsWith(u8, line, ".param .align 8 .b8 __zest_pc[")) {
            const after = line[".param .align 8 .b8 __zest_pc[".len..];
            const close = std.mem.indexOfScalar(u8, after, ']') orelse return error.InvalidPtxParam;
            stats.param_size = try std.fmt.parseInt(u32, after[0..close], 10);
            continue;
        }
        if (std.mem.startsWith(u8, line, ".reqntid ")) {
            continue;
        }
        if (std.mem.eql(u8, line, ")")) {
            continue;
        }
        if (std.mem.eql(u8, line, "{")) {
            brace_depth += 1;
            if (saw_entry and brace_depth == 1) in_entry_body = true;
            continue;
        }
        if (std.mem.eql(u8, line, "}")) {
            brace_depth -= 1;
            try testing.expect(brace_depth >= 0);
            if (brace_depth == 0) in_entry_body = false;
            continue;
        }

        try testing.expect(in_entry_body);

        // Register declarations
        if (parseRegDeclCount(line, ".reg .pred %p<")) |n| {
            try testing.expect(std.mem.endsWith(u8, line, ">;"));
            stats.pred_decls = n;
            continue;
        }
        if (parseRegDeclCount(line, ".reg .b32 %r<")) |n| {
            try testing.expect(std.mem.endsWith(u8, line, ">;"));
            stats.b32_decls = n;
            continue;
        }
        if (parseRegDeclCount(line, ".reg .b64 %rd<")) |n| {
            try testing.expect(std.mem.endsWith(u8, line, ">;"));
            stats.b64_decls = n;
            continue;
        }
        if (parseRegDeclCount(line, ".reg .f32 %f<")) |n| {
            try testing.expect(std.mem.endsWith(u8, line, ">;"));
            stats.f32_decls = n;
            continue;
        }
        if (parseRegDeclCount(line, ".reg .f64 %fd<")) |n| {
            try testing.expect(std.mem.endsWith(u8, line, ">;"));
            stats.f64_decls = n;
            continue;
        }
        if (parseRegDeclCount(line, ".reg .b16 %h<")) |n| {
            try testing.expect(std.mem.endsWith(u8, line, ">;"));
            stats.b16_decls = n;
            continue;
        }
        if (std.mem.startsWith(u8, line, ".shared .align ")) {
            if (std.mem.eql(u8, line, ".shared .align 4 .b32 __zest_wg_atomic_slot;")) {
                try testing.expect(!stats.has_wg_atomic_slot);
                stats.has_wg_atomic_slot = true;
                continue;
            }
            try testing.expect(std.mem.endsWith(u8, line, "];"));
            const after_align = line[".shared .align ".len..];
            const sp = std.mem.indexOfScalar(u8, after_align, ' ') orelse return error.InvalidPtxShared;
            const sh_align = try std.fmt.parseInt(u32, after_align[0..sp], 10);
            try testing.expect(sh_align >= 16 and std.math.isPowerOfTwo(sh_align));
            const rest = after_align[sp + 1 ..];
            try testing.expect(std.mem.startsWith(u8, rest, ".b8 __zest_smem["));
            const after = rest[".b8 __zest_smem[".len..];
            const close = std.mem.indexOfScalar(u8, after, ']') orelse return error.InvalidPtxShared;
            stats.shared_size = try std.fmt.parseInt(u32, after[0..close], 10);
            stats.shared_align = sh_align;
            try testing.expect(stats.shared_size.? > 0);
            try testing.expect((stats.shared_size.? % sh_align) == 0);
            continue;
        }

        // Labels
        if (std.mem.endsWith(u8, line, ":")) {
            const label = line[0 .. line.len - 1];
            try testing.expect(label.len > 0);
            try testing.expect(std.mem.indexOfScalar(u8, label, ' ') == null);
            const gop = try defined_labels.getOrPut(gpa, label);
            if (gop.found_existing) {
                std.debug.print("PTX validator: duplicate label '{s}'\n", .{label});
                return error.DuplicatePtxLabel;
            }
            stats.label_count += 1;
            continue;
        }

        // Every instruction line must end with `;`
        if (!std.mem.endsWith(u8, line, ";")) {
            std.debug.print("PTX validator: missing semicolon on '{s}'\n", .{line});
            return error.MissingSemicolon;
        }

        // Forbid classic ptxas bugs.
        if (std.mem.indexOf(u8, line, "selp.pred") != null) return error.ForbiddenSelpPred;
        if (std.mem.indexOf(u8, line, "mov.u64 ") != null and std.mem.indexOf(u8, line, "__zest_smem") != null) {
            return error.ForbiddenSharedMovU64;
        }
        if (std.mem.indexOf(u8, line, ".xchg.") != null) return error.ForbiddenAtomicXchgSpelling;
        if (std.mem.indexOf(u8, line, "ld.global.volatile") != null or
            std.mem.indexOf(u8, line, "st.global.volatile") != null or
            std.mem.indexOf(u8, line, "ld.shared.volatile") != null or
            std.mem.indexOf(u8, line, "st.shared.volatile") != null)
        {
            return error.ForbiddenVolatilePlacement;
        }

        // Strip optional leading predicate guard `@%pX ` or `@!%pX `
        var inst_line = line[0 .. line.len - 1];
        if (std.mem.startsWith(u8, inst_line, "@")) {
            const sp = std.mem.indexOfScalar(u8, inst_line, ' ') orelse return error.InvalidPredicateGuard;
            var raw_pred = std.mem.trim(u8, inst_line[1..sp], " \t");
            if (raw_pred.len > 0 and raw_pred[0] == '!') raw_pred = raw_pred[1..];
            const pred_tok = cleanOperandToken(raw_pred);
            try checkRegInBounds(&stats, pred_tok);
            const vr = parseVirtReg(pred_tok) orelse return error.InvalidPredicateGuard;
            try testing.expectEqual(.pred, vr.class);
            inst_line = std.mem.trimStart(u8, inst_line[sp + 1 ..], " \t");
        }

        // Reject `!` negation on any instruction operand (only valid on leading `@!` guards).
        if (std.mem.indexOfScalar(u8, inst_line, '!') != null) {
            std.debug.print("PTX validator: forbidden operand negation in '{s}'\n", .{line});
            return error.ForbiddenOperandNegation;
        }

        // Split opcode and operands
        const sp_idx = std.mem.indexOfScalar(u8, inst_line, ' ');
        const opcode = if (sp_idx) |i| inst_line[0..i] else inst_line;
        const ops_str = if (sp_idx) |i| std.mem.trimStart(u8, inst_line[i + 1 ..], " \t") else "";

        // Validate every `%` token in operands
        var tok_it = std.mem.tokenizeAny(u8, ops_str, " \t,{}[]+-");
        var tok_list: std.ArrayListUnmanaged([]const u8) = .empty;
        defer tok_list.deinit(gpa);
        while (tok_it.next()) |raw_tok| {
            const cleaned = cleanOperandToken(raw_tok);
            if (cleaned.len == 0) continue;
            try checkRegInBounds(&stats, cleaned);
            try tok_list.append(gpa, cleaned);
        }

        // Special registers may only be read by `mov.u32` (never written, never in arithmetic).
        for (tok_list.items, 0..) |t, ti| {
            if (isSpecialReg(t)) {
                try testing.expect(ti > 0);
                try testing.expectEqualStrings("mov.u32", opcode);
            }
        }

        // Specific instruction checks
        if (std.mem.eql(u8, opcode, "bar.sync")) {
            try testing.expectEqualStrings("0", ops_str);
            stats.bar_sync_count += 1;
        } else if (std.mem.eql(u8, opcode, "bar.warp.sync")) {
            try testing.expectEqualStrings("0xffffffff", ops_str);
            stats.bar_warp_count += 1;
        } else if (std.mem.eql(u8, opcode, "shfl.sync.bfly.b32")) {
            stats.shfl_count += 1;
            try testing.expectEqual(@as(usize, 5), tok_list.items.len);
            try testing.expectEqual(.b32, parseVirtReg(tok_list.items[0]).?.class);
            try testing.expectEqual(.b32, parseVirtReg(tok_list.items[1]).?.class);
            try testing.expectEqualStrings("0x1f", tok_list.items[3]);
            try testing.expectEqualStrings("0xffffffff", tok_list.items[4]);
        } else if (std.mem.eql(u8, opcode, "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32")) {
            stats.mma_count += 1;
            try testing.expect(stats.target_sm >= 80);
            try testing.expectEqual(@as(usize, 14), tok_list.items.len);
            for (0..4) |di| try testing.expectEqual(.f32, parseVirtReg(tok_list.items[di]).?.class);
            for (4..8) |ai| try testing.expectEqual(.b32, parseVirtReg(tok_list.items[ai]).?.class);
            for (8..10) |bi| try testing.expectEqual(.b32, parseVirtReg(tok_list.items[bi]).?.class);
            for (10..14) |ci| try testing.expectEqual(.f32, parseVirtReg(tok_list.items[ci]).?.class);
        } else if (std.mem.eql(u8, opcode, "cp.async.cg.shared.global.L2::128B")) {
            stats.cp_async_count += 1;
            try testing.expect(stats.target_sm >= 80);
            try testing.expect(stats.shared_size != null or stats.extern_shared_align != null);
            try testing.expectEqual(@as(usize, 3), tok_list.items.len);
            try testing.expectEqual(.b64, parseVirtReg(tok_list.items[0]).?.class);
            try testing.expectEqual(.b64, parseVirtReg(tok_list.items[1]).?.class);
            try testing.expectEqualStrings("16", tok_list.items[2]);
        } else if (std.mem.eql(u8, opcode, "cp.async.commit_group")) {
            stats.cp_async_commit_count += 1;
            try testing.expect(stats.target_sm >= 80);
            try testing.expectEqual(@as(usize, 0), tok_list.items.len);
        } else if (std.mem.eql(u8, opcode, "cp.async.wait_group")) {
            stats.cp_async_wait_count += 1;
            try testing.expect(stats.target_sm >= 80);
            try testing.expectEqual(@as(usize, 1), tok_list.items.len);
        } else if (std.mem.eql(u8, opcode, "ldmatrix.sync.aligned.m8n8.x4.shared.b16") or
            std.mem.eql(u8, opcode, "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16"))
        {
            stats.ldmatrix_count += 1;
            try testing.expect(stats.shared_size != null or stats.extern_shared_align != null);
            try testing.expectEqual(@as(usize, 5), tok_list.items.len);
            for (0..4) |ri| try testing.expectEqual(.b32, parseVirtReg(tok_list.items[ri]).?.class);
            try testing.expectEqual(.b64, parseVirtReg(tok_list.items[4]).?.class);
        } else if (std.mem.eql(u8, opcode, "ldmatrix.sync.aligned.m8n8.x2.shared.b16") or
            std.mem.eql(u8, opcode, "ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16"))
        {
            stats.ldmatrix_count += 1;
            try testing.expect(stats.shared_size != null or stats.extern_shared_align != null);
            try testing.expectEqual(@as(usize, 3), tok_list.items.len);
            for (0..2) |ri| try testing.expectEqual(.b32, parseVirtReg(tok_list.items[ri]).?.class);
            try testing.expectEqual(.b64, parseVirtReg(tok_list.items[2]).?.class);
        } else if (std.mem.eql(u8, opcode, "shfl.sync.idx.b32")) {
            stats.shfl_count += 1;
            try testing.expectEqual(@as(usize, 5), tok_list.items.len);
            try testing.expectEqual(.b32, parseVirtReg(tok_list.items[0]).?.class);
            try testing.expectEqual(.b32, parseVirtReg(tok_list.items[1]).?.class);
        } else if (std.mem.eql(u8, opcode, "bra")) {
            try testing.expectEqual(@as(usize, 1), tok_list.items.len);
            try branch_targets.append(gpa, tok_list.items[0]);
            stats.branch_count += 1;
        } else if (std.mem.eql(u8, opcode, "ret")) {
            stats.ret_count += 1;
        } else if (std.mem.eql(u8, opcode, "shl.b64") or std.mem.eql(u8, opcode, "shr.u64") or std.mem.eql(u8, opcode, "shr.s64")) {
            // PTX requires 64-bit shift amounts to be `.u32` (never `.b64`).
            try testing.expectEqual(@as(usize, 3), tok_list.items.len);
            try testing.expectEqual(.b64, parseVirtReg(tok_list.items[0]).?.class);
            try testing.expectEqual(.b64, parseVirtReg(tok_list.items[1]).?.class);
            if (parseVirtReg(tok_list.items[2])) |cnt_vr| {
                try testing.expectEqual(.b32, cnt_vr.class);
            }
        } else if (std.mem.startsWith(u8, opcode, "ld.param.")) {
            const psize = stats.param_size orelse return error.MissingParamDecl;
            const width: u32 = if (std.mem.endsWith(u8, opcode, ".u8"))
                1
            else if (std.mem.endsWith(u8, opcode, ".u16"))
                2
            else if (std.mem.endsWith(u8, opcode, ".u32") or std.mem.endsWith(u8, opcode, ".b32") or std.mem.endsWith(u8, opcode, ".f32"))
                4
            else if (std.mem.endsWith(u8, opcode, ".u64") or std.mem.endsWith(u8, opcode, ".b64") or std.mem.endsWith(u8, opcode, ".f64"))
                8
            else
                return error.InvalidParamLoadType;
            const pc_pos = std.mem.indexOf(u8, ops_str, "[__zest_pc") orelse return error.InvalidParamLoadAddr;
            const rest = ops_str[pc_pos + "[__zest_pc".len ..];
            const off: u32 = if (rest[0] == '+') blk: {
                const close = std.mem.indexOfScalar(u8, rest, ']') orelse return error.InvalidParamLoadAddr;
                break :blk try std.fmt.parseInt(u32, rest[1..close], 10);
            } else 0;
            try testing.expect(off % width == 0);
            try testing.expect(off + width <= psize);
        } else if (std.mem.startsWith(u8, opcode, "ld.shared.") or std.mem.startsWith(u8, opcode, "st.shared.") or std.mem.startsWith(u8, opcode, "atom.shared.") or
            std.mem.startsWith(u8, opcode, "ld.volatile.shared.") or std.mem.startsWith(u8, opcode, "st.volatile.shared."))
        {
            if (std.mem.indexOf(u8, ops_str, "[__zest_wg_atomic_slot]") != null) {
                try testing.expect(stats.has_wg_atomic_slot);
            } else {
                try testing.expect(stats.shared_size != null or stats.extern_shared_align != null);
            }
        } else if (std.mem.startsWith(u8, opcode, "atom.") and std.mem.indexOf(u8, opcode, ".exch.") != null) {
            try testing.expectEqual(@as(usize, 3), tok_list.items.len);
            const want_class = if (std.mem.endsWith(u8, opcode, ".b64")) @TypeOf(parseVirtReg("%rd0").?.class).b64 else .b32;
            try testing.expectEqual(want_class, parseVirtReg(tok_list.items[0]).?.class);
            try testing.expectEqual(want_class, parseVirtReg(tok_list.items[2]).?.class);
        } else if (std.mem.eql(u8, opcode, "cvta.shared.u64")) {
            try testing.expect(stats.shared_size != null or stats.extern_shared_align != null);
            try testing.expectEqual(.b64, parseVirtReg(tok_list.items[0]).?.class);
        } else if (std.mem.startsWith(u8, opcode, "setp.")) {
            try testing.expectEqual(@as(usize, 3), tok_list.items.len);
            try testing.expectEqual(.pred, parseVirtReg(tok_list.items[0]).?.class);
            // PTX forbids two immediate source operands on `setp.*`.
            const src0_is_reg = tok_list.items[1].len > 0 and tok_list.items[1][0] == '%';
            const src1_is_reg = tok_list.items[2].len > 0 and tok_list.items[2][0] == '%';
            if (!src0_is_reg and !src1_is_reg) {
                std.debug.print("PTX validator: two immediate sources in '{s}'\n", .{line});
                return error.ForbiddenDualImmediateSetp;
            }
        } else if (std.mem.startsWith(u8, opcode, "ld.global.f32") or std.mem.startsWith(u8, opcode, "ld.shared.f32")) {
            try testing.expectEqual(.f32, parseVirtReg(tok_list.items[0]).?.class);
        } else if (std.mem.startsWith(u8, opcode, "ld.global.f64") or std.mem.startsWith(u8, opcode, "ld.shared.f64")) {
            try testing.expectEqual(.f64, parseVirtReg(tok_list.items[0]).?.class);
        } else if (std.mem.startsWith(u8, opcode, "ld.global.b64") or std.mem.startsWith(u8, opcode, "ld.shared.b64")) {
            try testing.expectEqual(.b64, parseVirtReg(tok_list.items[0]).?.class);
        }
    }

    try testing.expect(saw_version);
    try testing.expect(saw_target);
    try testing.expect(saw_addr64);
    try testing.expect(saw_entry);
    try testing.expectEqual(@as(i32, 0), brace_depth);
    try testing.expect(stats.ret_count >= 1);

    for (branch_targets.items) |tgt| {
        if (!defined_labels.contains(tgt)) {
            std.debug.print("PTX validator: undefined branch target '{s}'\n", .{tgt});
            return error.UndefinedPtxBranchTarget;
        }
    }
    return stats;
}

// --- Unit tests ---

test "ptx: saxpy IR emits valid PTX 7.8 sm_75 with push-const unpacking and bounds branch" {
    const gpa = testing.allocator;
    var f = Func.init("saxpy", gpu_target);
    defer f.deinit(gpa);

    const bb0 = try f.addBlock(gpa);
    const bb_body = try f.addBlock(gpa);
    const bb_exit = try f.addBlock(gpa);

    const x_ptr = try f.appendInst(gpa, bb0, .gpu_push_const, .ptr, .{ .gpu_push_const = 0 });
    const y_ptr = try f.appendInst(gpa, bb0, .gpu_push_const, .ptr, .{ .gpu_push_const = 8 });
    const a_val = try f.appendInst(gpa, bb0, .gpu_push_const, .f32, .{ .gpu_push_const = 16 });
    const n_val = try f.appendInst(gpa, bb0, .gpu_push_const, .i32, .{ .gpu_push_const = 20 });
    const gid = try f.appendInst(gpa, bb0, .gpu_builtin, .i32, .{ .gpu_builtin = .global_id_x });
    const in_bounds = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = gid, .b = n_val } });
    _ = try f.addBrIf(gpa, bb0, in_bounds, bb_body, &.{}, bb_exit, &.{});

    const gid64 = try f.appendInst(gpa, bb_body, .zext, .i64, .{ .un = .{ .a = gid } });
    const c4 = try f.addIconst(gpa, bb_body, .i64, 4);
    const byte_off = try f.appendInst(gpa, bb_body, .mul, .i64, .{ .bin = .{ .a = gid64, .b = c4 } });
    const xp = try f.appendInst(gpa, bb_body, .ptr_add, .ptr, .{ .bin = .{ .a = x_ptr, .b = byte_off } });
    const yp = try f.appendInst(gpa, bb_body, .ptr_add, .ptr, .{ .bin = .{ .a = y_ptr, .b = byte_off } });
    const xv = try f.appendInst(gpa, bb_body, .load, .f32, .{ .load = .{ .ptr = xp, .off = 0, .flags = MemFlags.fromAlign(4) } });
    const yv = try f.appendInst(gpa, bb_body, .load, .f32, .{ .load = .{ .ptr = yp, .off = 0, .flags = MemFlags.fromAlign(4) } });
    const res = try f.appendInst(gpa, bb_body, .fma, .f32, .{ .fma = .{ .a = a_val, .b = xv, .c = yv } });
    _ = try f.appendInst(gpa, bb_body, .store, .void, .{ .store = .{ .ptr = yp, .val = res, .off = 0, .flags = MemFlags.fromAlign(4) } });
    _ = try f.addJmp(gpa, bb_body, bb_exit, &.{});

    _ = try f.addRet(gpa, bb_exit, &.{});
    try verify_mod.verify(gpa, &f);

    var out = try emit_ptx.emitPtxWithStats(gpa, &f, .{
        .workgroup_size = .{ 64, 1, 1 },
        .push_const_size = 24,
        .entry_name = "saxpy",
    });
    defer out.deinit(gpa);

    const v = try validatePtx(gpa, out.ptx, "saxpy");
    try testing.expectEqual(@as(?u32, 24), v.param_size);
    try testing.expectEqual(@as(?u32, null), v.shared_size);
    try testing.expect(std.mem.indexOf(u8, out.ptx, ".version 7.8") != null);
    try testing.expect(std.mem.indexOf(u8, out.ptx, ".target sm_75") != null);
    try testing.expect(std.mem.indexOf(u8, out.ptx, ".address_size 64") != null);
    try testing.expect(std.mem.indexOf(u8, out.ptx, "ld.param.u64 ") != null);
    try testing.expect(std.mem.indexOf(u8, out.ptx, "ld.param.f32 ") != null);
    try testing.expect(std.mem.indexOf(u8, out.ptx, "ld.param.u32 ") != null);
    try testing.expect(std.mem.indexOf(u8, out.ptx, "mad.lo.u32 ") != null);
    try testing.expect(std.mem.indexOf(u8, out.ptx, "ld.global.f32 ") != null);
    try testing.expect(std.mem.indexOf(u8, out.ptx, "fma.rn.f32 ") != null);
    try testing.expect(std.mem.indexOf(u8, out.ptx, "st.global.f32 ") != null);
}

test "ptx: all scalar integer, bitwise, cast, shift-64, and narrow i8/i16 ops" {
    const gpa = testing.allocator;
    var f = Func.init("int_ops", gpu_target);
    defer f.deinit(gpa);

    const bb0 = try f.addBlock(gpa);
    const out_ptr = try f.appendInst(gpa, bb0, .gpu_push_const, .ptr, .{ .gpu_push_const = 0 });
    const a32 = try f.appendInst(gpa, bb0, .gpu_push_const, .i32, .{ .gpu_push_const = 8 });
    const b32 = try f.appendInst(gpa, bb0, .gpu_push_const, .i32, .{ .gpu_push_const = 12 });
    const a64 = try f.appendInst(gpa, bb0, .gpu_push_const, .i64, .{ .gpu_push_const = 16 });
    const b64 = try f.appendInst(gpa, bb0, .gpu_push_const, .i64, .{ .gpu_push_const = 24 });
    const flag = try f.appendInst(gpa, bb0, .gpu_push_const, .i1, .{ .gpu_push_const = 32 });
    const s8 = try f.appendInst(gpa, bb0, .gpu_push_const, .i8, .{ .gpu_push_const = 36 });
    const s16 = try f.appendInst(gpa, bb0, .gpu_push_const, .i16, .{ .gpu_push_const = 40 });

    const r_add = try f.appendInst(gpa, bb0, .add, .i32, .{ .bin = .{ .a = a32, .b = b32 } });
    const r_sub = try f.appendInst(gpa, bb0, .sub, .i32, .{ .bin = .{ .a = r_add, .b = b32 } });
    const r_mul = try f.appendInst(gpa, bb0, .mul, .i32, .{ .bin = .{ .a = r_sub, .b = b32 } });
    const r_divu = try f.appendInst(gpa, bb0, .div_u, .i32, .{ .bin = .{ .a = r_mul, .b = b32 } });
    const r_divs = try f.appendInst(gpa, bb0, .div_s, .i32, .{ .bin = .{ .a = r_divu, .b = b32 } });
    const r_remu = try f.appendInst(gpa, bb0, .rem_u, .i32, .{ .bin = .{ .a = r_divs, .b = b32 } });
    const r_rems = try f.appendInst(gpa, bb0, .rem_s, .i32, .{ .bin = .{ .a = r_remu, .b = b32 } });
    const r_and = try f.appendInst(gpa, bb0, .bit_and, .i32, .{ .bin = .{ .a = r_rems, .b = b32 } });
    const r_or = try f.appendInst(gpa, bb0, .bit_or, .i32, .{ .bin = .{ .a = r_and, .b = b32 } });
    const r_xor = try f.appendInst(gpa, bb0, .bit_xor, .i32, .{ .bin = .{ .a = r_or, .b = b32 } });
    const r_shl = try f.appendInst(gpa, bb0, .shl, .i32, .{ .bin = .{ .a = r_xor, .b = b32 } });
    const r_shru = try f.appendInst(gpa, bb0, .shr_u, .i32, .{ .bin = .{ .a = r_shl, .b = b32 } });
    const r_shrs = try f.appendInst(gpa, bb0, .shr_s, .i32, .{ .bin = .{ .a = r_shru, .b = b32 } });
    const r_neg = try f.appendInst(gpa, bb0, .neg, .i32, .{ .un = .{ .a = r_shrs } });
    const r_not = try f.appendInst(gpa, bb0, .bit_not, .i32, .{ .un = .{ .a = r_neg } });
    const r_clz = try f.appendInst(gpa, bb0, .clz, .i32, .{ .un = .{ .a = r_not } });
    const r_ctz = try f.appendInst(gpa, bb0, .ctz, .i32, .{ .un = .{ .a = r_clz } });
    const r_pop = try f.appendInst(gpa, bb0, .popcnt, .i32, .{ .un = .{ .a = r_ctz } });
    const r_bsw = try f.appendInst(gpa, bb0, .bswap, .i32, .{ .un = .{ .a = r_pop } });
    const r_rev = try f.appendInst(gpa, bb0, .bit_reverse, .i32, .{ .un = .{ .a = r_bsw } });

    const r64_shl = try f.appendInst(gpa, bb0, .shl, .i64, .{ .bin = .{ .a = a64, .b = b64 } });
    const r64_shru = try f.appendInst(gpa, bb0, .shr_u, .i64, .{ .bin = .{ .a = r64_shl, .b = b64 } });
    const r64_shrs = try f.appendInst(gpa, bb0, .shr_s, .i64, .{ .bin = .{ .a = r64_shru, .b = b64 } });
    const r64_hi = try f.appendInst(gpa, bb0, .mul_hi_u, .i64, .{ .bin = .{ .a = r64_shrs, .b = b64 } });
    const r64_pop = try f.appendInst(gpa, bb0, .popcnt, .i64, .{ .un = .{ .a = r64_hi } });
    const r64_tr = try f.appendInst(gpa, bb0, .trunc, .i32, .{ .un = .{ .a = r64_pop } });

    const s8_ext = try f.appendInst(gpa, bb0, .sext, .i32, .{ .un = .{ .a = s8 } });
    const s16_sw = try f.appendInst(gpa, bb0, .bswap, .i16, .{ .un = .{ .a = s16 } });
    const s16_ext = try f.appendInst(gpa, bb0, .zext, .i32, .{ .un = .{ .a = s16_sw } });
    const n_mix = try f.appendInst(gpa, bb0, .add, .i32, .{ .bin = .{ .a = s8_ext, .b = s16_ext } });
    const p_inv = try f.appendInst(gpa, bb0, .bit_not, .i1, .{ .un = .{ .a = flag } });
    const p_sel = try f.appendInst(gpa, bb0, .select, .i1, .{ .select = .{ .cond = flag, .t = flag, .f = p_inv } });
    const sel_v = try f.appendInst(gpa, bb0, .select, .i32, .{ .select = .{ .cond = p_sel, .t = r_rev, .f = n_mix } });
    const final_v = try f.appendInst(gpa, bb0, .add, .i32, .{ .bin = .{ .a = sel_v, .b = r64_tr } });
    _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = out_ptr, .val = final_v, .off = 0, .flags = MemFlags.fromAlign(4) } });
    _ = try f.addRet(gpa, bb0, &.{});
    try verify_mod.verify(gpa, &f);

    const ptx = try emit_ptx.emitPtx(gpa, &f, .{
        .workgroup_size = .{ 32, 1, 1 },
        .push_const_size = 44,
        .entry_name = "int_ops",
    });
    defer gpa.free(ptx);

    _ = try validatePtx(gpa, ptx, "int_ops");
    try testing.expect(std.mem.indexOf(u8, ptx, "cvt.u32.u64 ") != null);
    try testing.expect(std.mem.indexOf(u8, ptx, "shl.b64 ") != null);
    try testing.expect(std.mem.indexOf(u8, ptx, "shr.u64 ") != null);
    try testing.expect(std.mem.indexOf(u8, ptx, "shr.s64 ") != null);
    try testing.expect(std.mem.indexOf(u8, ptx, "mul.hi.u64 ") != null);
    try testing.expect(std.mem.indexOf(u8, ptx, "prmt.b32 ") != null);
    try testing.expect(std.mem.indexOf(u8, ptx, ", 0, 0x4401;") != null);
    try testing.expect(std.mem.indexOf(u8, ptx, ", 0, 0x0123;") != null);
    try testing.expect(std.mem.indexOf(u8, ptx, "popc.b32 ") != null);
    try testing.expect(std.mem.indexOf(u8, ptx, "popc.b64 ") != null);
    try testing.expect(std.mem.indexOf(u8, ptx, "brev.b32 ") != null);
    try testing.expect(std.mem.indexOf(u8, ptx, "clz.b32 ") != null);
    try testing.expect(std.mem.indexOf(u8, ptx, "selp.b32 ") != null);
}

test "ptx: all FP32/FP64 ops, unaligned i64 push_const, and FCmpCond variants" {
    const gpa = testing.allocator;
    var f = Func.init("fp_ops", gpu_target);
    defer f.deinit(gpa);

    const bb0 = try f.addBlock(gpa);
    const out_ptr = try f.appendInst(gpa, bb0, .gpu_push_const, .ptr, .{ .gpu_push_const = 0 });
    const a = try f.appendInst(gpa, bb0, .gpu_push_const, .f32, .{ .gpu_push_const = 8 });
    const b = try f.appendInst(gpa, bb0, .gpu_push_const, .f32, .{ .gpu_push_const = 12 });
    // Intentionally 4-byte-aligned (not 8-byte-aligned) f64 push constant.
    const d_unaligned = try f.appendInst(gpa, bb0, .gpu_push_const, .f64, .{ .gpu_push_const = 20 });

    const f_add = try f.appendInst(gpa, bb0, .fadd, .f32, .{ .bin = .{ .a = a, .b = b } });
    const f_sub = try f.appendInst(gpa, bb0, .fsub, .f32, .{ .bin = .{ .a = f_add, .b = b } });
    const f_mul = try f.appendInst(gpa, bb0, .fmul, .f32, .{ .bin = .{ .a = f_sub, .b = b } });
    const f_div = try f.appendInst(gpa, bb0, .fdiv, .f32, .{ .bin = .{ .a = f_mul, .b = b } });
    const f_sq = try f.appendInst(gpa, bb0, .fsqrt, .f32, .{ .un = .{ .a = f_div } });
    const f_ex = try f.appendInst(gpa, bb0, .fexp, .f32, .{ .un = .{ .a = f_sq } });
    const f_mn = try f.appendInst(gpa, bb0, .fmin, .f32, .{ .bin = .{ .a = f_ex, .b = b } });
    const f_mx = try f.appendInst(gpa, bb0, .fmax, .f32, .{ .bin = .{ .a = f_mn, .b = b } });
    const f_ab = try f.appendInst(gpa, bb0, .fabs, .f32, .{ .un = .{ .a = f_mx } });
    const f_ng = try f.appendInst(gpa, bb0, .fneg, .f32, .{ .un = .{ .a = f_ab } });
    const f_fl = try f.appendInst(gpa, bb0, .ffloor, .f32, .{ .un = .{ .a = f_ng } });
    const f_cl = try f.appendInst(gpa, bb0, .fceil, .f32, .{ .un = .{ .a = f_fl } });
    const f_tr = try f.appendInst(gpa, bb0, .ftrunc, .f32, .{ .un = .{ .a = f_cl } });
    const f_re = try f.appendInst(gpa, bb0, .fround_even, .f32, .{ .un = .{ .a = f_tr } });
    const f_d = try f.appendInst(gpa, bb0, .float_cast, .f64, .{ .un = .{ .a = f_re } });
    const d_sum = try f.appendInst(gpa, bb0, .fadd, .f64, .{ .bin = .{ .a = f_d, .b = d_unaligned } });
    const d_cmp = try f.appendInst(gpa, bb0, .fcmp, .i1, .{ .fcmp = .{ .cond = .uno, .a = d_sum, .b = d_unaligned } });
    const d_ord = try f.appendInst(gpa, bb0, .fcmp, .i1, .{ .fcmp = .{ .cond = .ord, .a = d_sum, .b = d_unaligned } });
    const c_and = try f.appendInst(gpa, bb0, .bit_and, .i1, .{ .bin = .{ .a = d_cmp, .b = d_ord } });
    const back_f = try f.appendInst(gpa, bb0, .float_cast, .f32, .{ .un = .{ .a = d_sum } });
    const c0 = try f.addFconst(gpa, bb0, .f32, 0.0);
    const chosen = try f.appendInst(gpa, bb0, .select, .f32, .{ .select = .{ .cond = c_and, .t = c0, .f = back_f } });
    _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = out_ptr, .val = chosen, .off = 0, .flags = MemFlags.fromAlign(4) } });
    _ = try f.addRet(gpa, bb0, &.{});
    try verify_mod.verify(gpa, &f);

    const ptx = try emit_ptx.emitPtx(gpa, &f, .{
        .workgroup_size = .{ 32, 1, 1 },
        .push_const_size = 28,
        .entry_name = "fp_ops",
    });
    defer gpa.free(ptx);

    _ = try validatePtx(gpa, ptx, "fp_ops");
    try testing.expect(std.mem.indexOf(u8, ptx, "ex2.approx.f32 ") != null);
    try testing.expect(std.mem.indexOf(u8, ptx, "sqrt.rn.f32 ") != null);
    try testing.expect(std.mem.indexOf(u8, ptx, "div.rn.f32 ") != null);
    try testing.expect(std.mem.indexOf(u8, ptx, "setp.nan.f64 ") != null);
    try testing.expect(std.mem.indexOf(u8, ptx, "setp.num.f64 ") != null);
    try testing.expect(std.mem.indexOf(u8, ptx, "cvt.f64.f32 ") != null);
    try testing.expect(std.mem.indexOf(u8, ptx, "cvt.rn.f32.f64 ") != null);
}

test "ptx: shared memory, workgroup barrier, warp shuffle reduction, and atomics" {
    const gpa = testing.allocator;
    var f = Func.init("warp_smem", gpu_target);
    defer f.deinit(gpa);

    const sh_slot = try f.addGpuSharedSlot(gpa, .{ .elem_ty = .f32, .len = 16, .alignment = 4 });
    const bb0 = try f.addBlock(gpa);
    const bb_store = try f.addBlock(gpa);
    const bb_after = try f.addBlock(gpa);

    const out_ptr = try f.appendInst(gpa, bb0, .gpu_push_const, .ptr, .{ .gpu_push_const = 0 });
    const x_val = try f.appendInst(gpa, bb0, .gpu_push_const, .f32, .{ .gpu_push_const = 8 });
    const cnt_ptr = try f.appendInst(gpa, bb0, .gpu_push_const, .ptr, .{ .gpu_push_const = 16 });
    const tid = try f.appendInst(gpa, bb0, .gpu_builtin, .i32, .{ .gpu_builtin = .local_id_x });
    const lane = try f.appendInst(gpa, bb0, .gpu_builtin, .i32, .{ .gpu_builtin = .subgroup_lane_id });
    const sg_id = try f.appendInst(gpa, bb0, .gpu_builtin, .i32, .{ .gpu_builtin = .subgroup_id });
    const c1 = try f.addIconst(gpa, bb0, .i32, 1);
    const c0 = try f.addIconst(gpa, bb0, .i32, 0);
    const c4_64 = try f.addIconst(gpa, bb0, .i64, 4);

    const sg_sum = try f.appendInst(gpa, bb0, .gpu_subgroup, .f32, .{ .gpu_subgroup = .{ .op = .fadd, .a = x_val } });
    const sg_bcast = try f.appendInst(gpa, bb0, .gpu_subgroup, .f32, .{ .gpu_subgroup = .{ .op = .broadcast_first, .a = sg_sum } });
    const is_lane0 = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = lane, .b = c0 } });
    _ = try f.addBrIf(gpa, bb0, is_lane0, bb_store, &.{}, bb_after, &.{});

    const sh_base = try f.appendInst(gpa, bb_store, .gpu_shared_ptr, .ptr, .{ .slot_off = .{ .slot = sh_slot, .off = 0 } });
    const sg64 = try f.appendInst(gpa, bb_store, .zext, .i64, .{ .un = .{ .a = sg_id } });
    const sh_off = try f.appendInst(gpa, bb_store, .mul, .i64, .{ .bin = .{ .a = sg64, .b = c4_64 } });
    const sh_ptr = try f.appendInst(gpa, bb_store, .ptr_add, .ptr, .{ .bin = .{ .a = sh_base, .b = sh_off } });
    _ = try f.appendInst(gpa, bb_store, .store, .void, .{ .store = .{ .ptr = sh_ptr, .val = sg_bcast, .off = 0, .flags = .{ .align_log2 = 2, .addr_space = .shared } } });
    _ = try f.addJmp(gpa, bb_store, bb_after, &.{});

    _ = try f.appendInst(gpa, bb_after, .gpu_barrier, .void, .{ .gpu_barrier = .workgroup });
    _ = try f.appendInst(gpa, bb_after, .gpu_barrier, .void, .{ .gpu_barrier = .subgroup });
    const sh_base2 = try f.appendInst(gpa, bb_after, .gpu_shared_ptr, .ptr, .{ .slot_off = .{ .slot = sh_slot, .off = 0 } });
    const sh_val = try f.appendInst(gpa, bb_after, .load, .f32, .{ .load = .{ .ptr = sh_base2, .off = 0, .flags = .{ .align_log2 = 2, .addr_space = .shared } } });
    const tid_f = try f.appendInst(gpa, bb_after, .int_to_float_u, .f32, .{ .un = .{ .a = tid } });
    const sum_f = try f.appendInst(gpa, bb_after, .fadd, .f32, .{ .bin = .{ .a = sh_val, .b = tid_f } });
    _ = try f.appendInst(gpa, bb_after, .store, .void, .{ .store = .{ .ptr = out_ptr, .val = sum_f, .off = 0, .flags = MemFlags.fromAlign(4) } });
    _ = try f.appendInst(gpa, bb_after, .gpu_atomic, .i32, .{ .gpu_atomic = .{ .op = .xchg, .flags = .{ .align_log2 = 2, .addr_space = .global }, .ptr = cnt_ptr, .val = c1 } });
    _ = try f.addRet(gpa, bb_after, &.{});
    try verify_mod.verify(gpa, &f);

    var stats = try emit_ptx.emitPtxWithStats(gpa, &f, .{
        .workgroup_size = .{ 64, 1, 1 },
        .push_const_size = 24,
        .entry_name = "warp_smem",
    });
    defer stats.deinit(gpa);

    const v = try validatePtx(gpa, stats.ptx, "warp_smem");
    try testing.expectEqual(@as(?u32, 64), v.shared_size);
    try testing.expectEqual(@as(u32, 1), v.bar_sync_count);
    try testing.expectEqual(@as(u32, 1), v.bar_warp_count);
    try testing.expect(v.shfl_count >= 6); // 5 bfly + 1 broadcast_first idx
    try testing.expect(stats.has_barrier);
    try testing.expect(stats.has_warp_ops);
    try testing.expect(std.mem.indexOf(u8, stats.ptx, "%laneid") != null);
    try testing.expect(std.mem.indexOf(u8, stats.ptx, "cvta.shared.u64 ") != null);
    try testing.expect(std.mem.indexOf(u8, stats.ptx, "cvta.to.shared.u64 ") != null);
    try testing.expect(std.mem.indexOf(u8, stats.ptx, "st.shared.f32 ") != null);
    try testing.expect(std.mem.indexOf(u8, stats.ptx, "ld.shared.f32 ") != null);
    try testing.expect(std.mem.indexOf(u8, stats.ptx, "atom.global.exch.b32 ") != null);
}

test "ptx: phi parallel copy lowers swap cycle without clobbering" {
    const gpa = testing.allocator;
    var f = Func.init("phi_swap", gpu_target);
    defer f.deinit(gpa);

    const bb0 = try f.addBlock(gpa);
    const bb_hdr = try f.addBlock(gpa);
    const bb_body = try f.addBlock(gpa);
    const bb_exit = try f.addBlock(gpa);

    const out_ptr = try f.appendInst(gpa, bb0, .gpu_push_const, .ptr, .{ .gpu_push_const = 0 });
    const n_val = try f.appendInst(gpa, bb0, .gpu_push_const, .i32, .{ .gpu_push_const = 8 });
    const c0 = try f.addIconst(gpa, bb0, .i32, 0);
    const c1 = try f.addIconst(gpa, bb0, .i32, 1);
    const c42 = try f.addIconst(gpa, bb0, .i32, 42);
    _ = try f.addJmp(gpa, bb0, bb_hdr, &.{ c0, c1, c42 });

    // Swap cycle: (a, b) <- (b, a) on every loop iteration!
    const i_p = try f.addBlockParam(gpa, bb_hdr, .i32);
    const a_p = try f.addBlockParam(gpa, bb_hdr, .i32);
    const b_p = try f.addBlockParam(gpa, bb_hdr, .i32);
    const cond = try f.appendInst(gpa, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = i_p, .b = n_val } });
    _ = try f.addBrIf(gpa, bb_hdr, cond, bb_body, &.{}, bb_exit, &.{a_p});

    const i_next = try f.appendInst(gpa, bb_body, .add, .i32, .{ .bin = .{ .a = i_p, .b = c1 } });
    _ = try f.addJmp(gpa, bb_body, bb_hdr, &.{ i_next, b_p, a_p });

    const out_v = try f.addBlockParam(gpa, bb_exit, .i32);
    _ = try f.appendInst(gpa, bb_exit, .store, .void, .{ .store = .{ .ptr = out_ptr, .val = out_v, .off = 0, .flags = MemFlags.fromAlign(4) } });
    _ = try f.addRet(gpa, bb_exit, &.{});
    try verify_mod.verify(gpa, &f);

    const ptx = try emit_ptx.emitPtx(gpa, &f, .{
        .workgroup_size = .{ 32, 1, 1 },
        .push_const_size = 12,
        .entry_name = "phi_swap",
    });
    defer gpa.free(ptx);

    _ = try validatePtx(gpa, ptx, "phi_swap");

    // Verify semantically that the swap in bb_body uses a temporary register so neither
    // value is overwritten before being read (i.e. >= 3 mov.b32 instructions for a 2-cycle).
    var mov_count: usize = 0;
    var it = std.mem.splitScalar(u8, ptx, '\n');
    while (it.next()) |line| {
        const tr = std.mem.trim(u8, line, " \t\r");
        if (std.mem.startsWith(u8, tr, "mov.b32 ")) mov_count += 1;
    }
    try testing.expect(mov_count >= 3);
}

test "ptx: divergent workgroup barrier and divergent subgroup op rejected by uniformity" {
    const gpa = testing.allocator;

    // 1. Divergent workgroup barrier inside `if (local_id_x == 0)`
    {
        var f = Func.init("div_wg_bar", gpu_target);
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const bb_t = try f.addBlock(gpa);
        const bb_e = try f.addBlock(gpa);
        const tid = try f.appendInst(gpa, bb0, .gpu_builtin, .i32, .{ .gpu_builtin = .local_id_x });
        const c0 = try f.addIconst(gpa, bb0, .i32, 0);
        const cond = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = tid, .b = c0 } });
        _ = try f.addBrIf(gpa, bb0, cond, bb_t, &.{}, bb_e, &.{});
        _ = try f.appendInst(gpa, bb_t, .gpu_barrier, .void, .{ .gpu_barrier = .workgroup });
        _ = try f.addJmp(gpa, bb_t, bb_e, &.{});
        _ = try f.addRet(gpa, bb_e, &.{});
        try verify_mod.verify(gpa, &f);

        try testing.expectError(error.DivergentWorkgroupBarrier, emit_ptx.emitPtx(gpa, &f, .{
            .workgroup_size = .{ 64, 1, 1 },
            .push_const_size = 0,
            .entry_name = "div_wg_bar",
        }));
    }

    // 2. Divergent subgroup collective inside `if (local_id_x < 16)`
    {
        var f = Func.init("div_sg_add", gpu_target);
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const bb_t = try f.addBlock(gpa);
        const bb_e = try f.addBlock(gpa);
        const tid = try f.appendInst(gpa, bb0, .gpu_builtin, .i32, .{ .gpu_builtin = .local_id_x });
        const c16 = try f.addIconst(gpa, bb0, .i32, 16);
        const c1f = try f.addFconst(gpa, bb0, .f32, 1.0);
        const cond = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = tid, .b = c16 } });
        _ = try f.addBrIf(gpa, bb0, cond, bb_t, &.{}, bb_e, &.{});
        _ = try f.appendInst(gpa, bb_t, .gpu_subgroup, .f32, .{ .gpu_subgroup = .{ .op = .fadd, .a = c1f } });
        _ = try f.addJmp(gpa, bb_t, bb_e, &.{});
        _ = try f.addRet(gpa, bb_e, &.{});
        try verify_mod.verify(gpa, &f);

        try testing.expectError(error.DivergentSubgroupOp, emit_ptx.emitPtx(gpa, &f, .{
            .workgroup_size = .{ 64, 1, 1 },
            .push_const_size = 0,
            .entry_name = "div_sg_add",
        }));
    }
}

/// Resolves the Zest compiler binary for end-to-end PTX tests without hardcoded user paths.
/// Checks `ZEST_BIN` first, then standard local build outputs (`./zest-out/bin/zest`,
/// `./zig-out/bin/zest`), skipping cleanly if no compiler binary is staged.
fn resolveZestBin(gpa: std.mem.Allocator, io: std.Io) ![]u8 {
    const cwd = std.Io.Dir.cwd();
    var env_map = try testing.environ.createMap(gpa);
    defer env_map.deinit();

    if (env_map.get("ZEST_BIN")) |override| {
        if (override.len > 0) {
            cwd.access(io, override, .{}) catch return error.SkipZigTest;
            return try gpa.dupe(u8, override);
        }
    }

    const exe = if (@import("builtin").os.tag == .windows) "zest.exe" else "zest";
    const candidates = [_][]const u8{
        "./zest-out/bin/" ++ exe,
        "./zig-out/bin/" ++ exe,
    };
    for (candidates) |cand| {
        cwd.access(io, cand, .{}) catch continue;
        return try gpa.dupe(u8, cand);
    }
    return error.SkipZigTest;
}

test "ptx: end-to-end Core .zest kernels compile zero-LLVM via ZEST_SSA_PTX=1" {
    const gpa = testing.allocator;
    const io = testing.io;
    const ptx_bin = try resolveZestBin(gpa, io);
    defer gpa.free(ptx_bin);

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const out_dir = try tmp.dir.realPathFileAlloc(io, ".", gpa);
    defer gpa.free(out_dir);
    const cache_dir = try std.fmt.allocPrint(gpa, "{s}/zig-cache", .{out_dir});
    defer gpa.free(cache_dir);

    const Case = struct {
        name: []const u8,
        src: []const u8,
        want_smem: bool,
        want_barrier: bool,
        want_shfl: bool,
        want_exp: bool,
    };
    const cases = [_]Case{
        .{
            .name = "saxpy",
            .src = "benchmarks/gpu_kernels_src/saxpy.zest",
            .want_smem = false,
            .want_barrier = false,
            .want_shfl = false,
            .want_exp = false,
        },
        .{
            .name = "swiglu",
            .src = "benchmarks/gpu_kernels_src/swiglu.zest",
            .want_smem = false,
            .want_barrier = false,
            .want_shfl = false,
            .want_exp = true,
        },
        .{
            .name = "rmsnorm",
            .src = "benchmarks/gpu_kernels_src/rmsnorm.zest",
            .want_smem = true,
            .want_barrier = true,
            .want_shfl = true,
            .want_exp = false,
        },
    };

    const opt_modes = [_][]const u8{ "-OReleaseFast", "-OReleaseSafe", "-ODebug" };
    for (cases) |c| {
        for (opt_modes) |opt_flag| {
            var env_map: std.process.Environ.Map = .init(gpa);
            defer env_map.deinit();
            try env_map.put("ZEST_SSA_PTX", "1");
            try env_map.put("ZEST_SSA_STATS", "1");

            const out_path = try std.fmt.allocPrint(gpa, "{s}/{s}_{s}.ptx", .{ out_dir, c.name, opt_flag[2..] });
            defer gpa.free(out_path);
            const emit_arg = try std.fmt.allocPrint(gpa, "-femit-bin={s}", .{out_path});
            defer gpa.free(emit_arg);

            const res = try std.process.run(gpa, io, .{
                .argv = &.{
                    ptx_bin,
                    "build-obj",
                    "-target",
                    "spirv64-vulkan-none",
                    opt_flag,
                    "-fzest",
                    "--zig-lib-dir",
                    "lib",
                    "--cache-dir",
                    cache_dir,
                    "--global-cache-dir",
                    cache_dir,
                    emit_arg,
                    c.src,
                },
                .environ_map = &env_map,
            });
            defer gpa.free(res.stdout);
            defer gpa.free(res.stderr);

            const ok = switch (res.term) {
                .exited => |code| code == 0,
                else => false,
            };
            if (!ok) {
                std.debug.print("PTX compile failed for {s} ({s}):\n{s}\n", .{ c.src, opt_flag, res.stderr });
                return error.PtxCompileFailed;
            }
            try testing.expect(std.mem.indexOf(u8, res.stderr, "ZEST_SSA compiled (ptx)") != null);

            const ptx = try std.Io.Dir.cwd().readFileAlloc(io, out_path, gpa, .limited(4 * 1024 * 1024));
            defer gpa.free(ptx);

            const v = try validatePtx(gpa, ptx, "main");
            try testing.expectEqual(c.want_smem, v.shared_size != null);
            try testing.expectEqual(c.want_barrier, v.bar_sync_count > 0);
            try testing.expectEqual(c.want_shfl, v.shfl_count > 0);
            if (c.want_exp) try testing.expect(std.mem.indexOf(u8, ptx, "ex2.approx.f32 ") != null);
        }
    }
}

test "ptx: br_table, fround, rotl/rotr, 64-bit warp reduction, and option validation" {
    const gpa = testing.allocator;

    // 1. br_table + fround + rotl/rotr + f64 warp fadd
    {
        var f = Func.init("misc_ops", gpu_target);
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const bb1 = try f.addBlock(gpa);
        const bb2 = try f.addBlock(gpa);
        const bb_exit = try f.addBlock(gpa);

        const out_ptr = try f.appendInst(gpa, bb0, .gpu_push_const, .ptr, .{ .gpu_push_const = 0 });
        const sel = try f.appendInst(gpa, bb0, .gpu_push_const, .i32, .{ .gpu_push_const = 8 });
        const x = try f.appendInst(gpa, bb0, .gpu_push_const, .i32, .{ .gpu_push_const = 12 });
        const d = try f.appendInst(gpa, bb0, .gpu_push_const, .f64, .{ .gpu_push_const = 16 });
        _ = try f.addBrTable(gpa, bb0, sel, bb2, &.{}, &.{
            .{ .lo = 0, .hi = 0, .target = bb1, .args = &.{} },
            .{ .lo = 1, .hi = 3, .target = bb1, .args = &.{} },
        });

        const rl = try f.appendInst(gpa, bb1, .rotl, .i32, .{ .bin = .{ .a = x, .b = sel } });
        const rr = try f.appendInst(gpa, bb1, .rotr, .i32, .{ .bin = .{ .a = rl, .b = sel } });
        _ = try f.addJmp(gpa, bb1, bb_exit, &.{rr});

        const fval = try f.appendInst(gpa, bb2, .int_to_float_s, .f32, .{ .un = .{ .a = x } });
        const frnd = try f.appendInst(gpa, bb2, .fround, .f32, .{ .un = .{ .a = fval } });
        const fint = try f.appendInst(gpa, bb2, .float_to_int_s, .i32, .{ .un = .{ .a = frnd } });
        const dsum = try f.appendInst(gpa, bb2, .gpu_subgroup, .f64, .{ .gpu_subgroup = .{ .op = .fadd, .a = d } });
        const d2i = try f.appendInst(gpa, bb2, .float_to_int_s, .i32, .{ .un = .{ .a = dsum } });
        const mix = try f.appendInst(gpa, bb2, .add, .i32, .{ .bin = .{ .a = fint, .b = d2i } });
        _ = try f.addJmp(gpa, bb2, bb_exit, &.{mix});

        const res = try f.addBlockParam(gpa, bb_exit, .i32);
        _ = try f.appendInst(gpa, bb_exit, .store, .void, .{ .store = .{ .ptr = out_ptr, .val = res, .off = 0, .flags = MemFlags.fromAlign(4) } });
        _ = try f.addRet(gpa, bb_exit, &.{});
        try verify_mod.verify(gpa, &f);

        const ptx = try emit_ptx.emitPtx(gpa, &f, .{
            .workgroup_size = .{ 32, 1, 1 },
            .push_const_size = 24,
            .entry_name = "misc_ops",
        });
        defer gpa.free(ptx);

        const v = try validatePtx(gpa, ptx, "misc_ops");
        try testing.expect(v.shfl_count == 10); // 5 deltas * 2 halves for f64
        try testing.expect(std.mem.indexOf(u8, ptx, "shf.l.wrap.b32 ") != null);
        try testing.expect(std.mem.indexOf(u8, ptx, "shf.r.wrap.b32 ") != null);
        try testing.expect(std.mem.indexOf(u8, ptx, "copysign.f32 ") != null);
    }

    // 2. Option & error rejection paths
    {
        var f = Func.init("simple", gpu_target);
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        _ = try f.addRet(gpa, bb0, &.{});

        try testing.expectError(error.Unsupported, emit_ptx.emitPtx(gpa, &f, .{
            .workgroup_size = .{ 32, 1, 1 },
            .push_const_size = 0,
            .entry_name = "bad-name",
        }));
        try testing.expectError(error.Unsupported, emit_ptx.emitPtx(gpa, &f, .{
            .workgroup_size = .{ 32, 1, 1 },
            .push_const_size = 0,
            .target_sm = "gfx90c",
        }));
        try testing.expectError(error.InvalidPushConstantOffset, emit_ptx.emitPtx(gpa, &f, .{
            .workgroup_size = .{ 32, 1, 1 },
            .push_const_size = 6,
        }));
    }

    // 3. fexp on f64 cleanly rejected on sm_75
    {
        var f = Func.init("bad_fexp64", gpu_target);
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const d = try f.appendInst(gpa, bb0, .gpu_push_const, .f64, .{ .gpu_push_const = 0 });
        _ = try f.appendInst(gpa, bb0, .fexp, .f64, .{ .un = .{ .a = d } });
        _ = try f.addRet(gpa, bb0, &.{});
        try verify_mod.verify(gpa, &f);

        try testing.expectError(error.Unsupported, emit_ptx.emitPtx(gpa, &f, .{
            .workgroup_size = .{ 32, 1, 1 },
            .push_const_size = 8,
            .entry_name = "bad_fexp64",
        }));
    }
}

test "ptx: neon round 1 regressions (pred select, volatile order, i1 const, narrow mul_hi, partial warp, fp atom exch, shared align, limits)" {
    const gpa = testing.allocator;

    // 1. Volatile global/shared loads & stores place `.volatile` BEFORE state space.
    {
        var f = Func.init("vol_mem", gpu_target);
        defer f.deinit(gpa);
        const sh_slot = try f.addGpuSharedSlot(gpa, .{ .elem_ty = .f32, .len = 1, .alignment = 64 });
        const bb0 = try f.addBlock(gpa);
        const gptr = try f.appendInst(gpa, bb0, .gpu_push_const, .ptr, .{ .gpu_push_const = 0 });
        const sh_ptr = try f.appendInst(gpa, bb0, .gpu_shared_ptr, .ptr, .{ .slot_off = .{ .slot = sh_slot, .off = 0 } });
        const vol_g: MemFlags = .{ .is_volatile = true, .align_log2 = 2, .addr_space = .global };
        const vol_s: MemFlags = .{ .is_volatile = true, .align_log2 = 2, .addr_space = .shared };
        const gv = try f.appendInst(gpa, bb0, .load, .f32, .{ .load = .{ .ptr = gptr, .off = 0, .flags = vol_g } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = sh_ptr, .val = gv, .off = 0, .flags = vol_s } });
        const sv = try f.appendInst(gpa, bb0, .load, .f32, .{ .load = .{ .ptr = sh_ptr, .off = 0, .flags = vol_s } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = gptr, .val = sv, .off = 0, .flags = vol_g } });
        _ = try f.addRet(gpa, bb0, &.{});
        try verify_mod.verify(gpa, &f);

        const ptx = try emit_ptx.emitPtx(gpa, &f, .{
            .workgroup_size = .{ 32, 1, 1 },
            .push_const_size = 8,
            .entry_name = "vol_mem",
        });
        defer gpa.free(ptx);

        const v = try validatePtx(gpa, ptx, "vol_mem");
        try testing.expectEqual(@as(?u32, 64), v.shared_align);
        try testing.expectEqual(@as(?u32, 64), v.shared_size);
        try testing.expect(std.mem.indexOf(u8, ptx, "ld.volatile.global.f32 ") != null);
        try testing.expect(std.mem.indexOf(u8, ptx, "st.volatile.global.f32 ") != null);
        try testing.expect(std.mem.indexOf(u8, ptx, "ld.volatile.shared.f32 ") != null);
        try testing.expect(std.mem.indexOf(u8, ptx, "st.volatile.shared.f32 ") != null);
    }

    // 2. .iconst .i1 and .undef .i1 materialize without dual-immediate setp.
    {
        var f = Func.init("pred_consts", gpu_target);
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const out_ptr = try f.appendInst(gpa, bb0, .gpu_push_const, .ptr, .{ .gpu_push_const = 0 });
        const pt = try f.addIconst(gpa, bb0, .i1, 1);
        const pf = try f.addIconst(gpa, bb0, .i1, 0);
        const pu = try f.appendInst(gpa, bb0, .undef, .i1, .{ .none = {} });
        const sel = try f.appendInst(gpa, bb0, .select, .i1, .{ .select = .{ .cond = pt, .t = pf, .f = pu } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = out_ptr, .val = sel, .off = 0, .flags = MemFlags.fromAlign(1) } });
        _ = try f.addRet(gpa, bb0, &.{});
        try verify_mod.verify(gpa, &f);

        const ptx = try emit_ptx.emitPtx(gpa, &f, .{
            .workgroup_size = .{ 32, 1, 1 },
            .push_const_size = 8,
            .entry_name = "pred_consts",
        });
        defer gpa.free(ptx);

        _ = try validatePtx(gpa, ptx, "pred_consts");
        try testing.expect(std.mem.indexOf(u8, ptx, "not.pred ") != null);
    }

    // 3. Narrow i8/i16 mul_hi_u and mul_hi_s use mul.lo + shr.u32 (not mul.hi.u32/s32).
    {
        var f = Func.init("narrow_mulhi", gpu_target);
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const out_ptr = try f.appendInst(gpa, bb0, .gpu_push_const, .ptr, .{ .gpu_push_const = 0 });
        const a8 = try f.appendInst(gpa, bb0, .gpu_push_const, .i8, .{ .gpu_push_const = 8 });
        const b8 = try f.appendInst(gpa, bb0, .gpu_push_const, .i8, .{ .gpu_push_const = 12 });
        const a16 = try f.appendInst(gpa, bb0, .gpu_push_const, .i16, .{ .gpu_push_const = 16 });
        const b16 = try f.appendInst(gpa, bb0, .gpu_push_const, .i16, .{ .gpu_push_const = 20 });
        const u8h = try f.appendInst(gpa, bb0, .mul_hi_u, .i8, .{ .bin = .{ .a = a8, .b = b8 } });
        const s8h = try f.appendInst(gpa, bb0, .mul_hi_s, .i8, .{ .bin = .{ .a = a8, .b = b8 } });
        const u16h = try f.appendInst(gpa, bb0, .mul_hi_u, .i16, .{ .bin = .{ .a = a16, .b = b16 } });
        const s16h = try f.appendInst(gpa, bb0, .mul_hi_s, .i16, .{ .bin = .{ .a = a16, .b = b16 } });
        const e0 = try f.appendInst(gpa, bb0, .zext, .i32, .{ .un = .{ .a = u8h } });
        const e1 = try f.appendInst(gpa, bb0, .sext, .i32, .{ .un = .{ .a = s8h } });
        const e2 = try f.appendInst(gpa, bb0, .zext, .i32, .{ .un = .{ .a = u16h } });
        const e3 = try f.appendInst(gpa, bb0, .sext, .i32, .{ .un = .{ .a = s16h } });
        const s0 = try f.appendInst(gpa, bb0, .add, .i32, .{ .bin = .{ .a = e0, .b = e1 } });
        const s1 = try f.appendInst(gpa, bb0, .add, .i32, .{ .bin = .{ .a = e2, .b = e3 } });
        const tot = try f.appendInst(gpa, bb0, .add, .i32, .{ .bin = .{ .a = s0, .b = s1 } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = out_ptr, .val = tot, .off = 0, .flags = MemFlags.fromAlign(4) } });
        _ = try f.addRet(gpa, bb0, &.{});
        try verify_mod.verify(gpa, &f);

        const ptx = try emit_ptx.emitPtx(gpa, &f, .{
            .workgroup_size = .{ 32, 1, 1 },
            .push_const_size = 24,
            .entry_name = "narrow_mulhi",
        });
        defer gpa.free(ptx);

        _ = try validatePtx(gpa, ptx, "narrow_mulhi");
        try testing.expect(std.mem.indexOf(u8, ptx, "mul.hi.u32 ") == null);
        try testing.expect(std.mem.indexOf(u8, ptx, "mul.hi.s32 ") == null);
        try testing.expect(std.mem.indexOf(u8, ptx, "mul.lo.u32 ") != null);
        try testing.expect(std.mem.indexOf(u8, ptx, "mul.lo.s32 ") != null);
        try testing.expect(std.mem.indexOf(u8, ptx, ", 8;") != null);
        try testing.expect(std.mem.indexOf(u8, ptx, ", 16;") != null);
    }

    // 4. Partial warp (wg size not divisible by 32) rejects bar.warp.sync & butterfly shfl.sync.
    {
        var f_bar = Func.init("partial_warp_bar", gpu_target);
        defer f_bar.deinit(gpa);
        const bb0 = try f_bar.addBlock(gpa);
        _ = try f_bar.appendInst(gpa, bb0, .gpu_barrier, .void, .{ .gpu_barrier = .subgroup });
        _ = try f_bar.addRet(gpa, bb0, &.{});
        try verify_mod.verify(gpa, &f_bar);

        try testing.expectError(error.Unsupported, emit_ptx.emitPtx(gpa, &f_bar, .{
            .workgroup_size = .{ 16, 1, 1 },
            .push_const_size = 0,
            .entry_name = "partial_warp_bar",
        }));

        var f_red = Func.init("partial_warp_red", gpu_target);
        defer f_red.deinit(gpa);
        const bb1 = try f_red.addBlock(gpa);
        const c1 = try f_red.addFconst(gpa, bb1, .f32, 1.0);
        _ = try f_red.appendInst(gpa, bb1, .gpu_subgroup, .f32, .{ .gpu_subgroup = .{ .op = .fadd, .a = c1 } });
        _ = try f_red.addRet(gpa, bb1, &.{});
        try verify_mod.verify(gpa, &f_red);

        try testing.expectError(error.Unsupported, emit_ptx.emitPtx(gpa, &f_red, .{
            .workgroup_size = .{ 16, 1, 1 },
            .push_const_size = 0,
            .entry_name = "partial_warp_red",
        }));
    }

    // 5. atom.global.exch.{b32,b64} with f32/f64 bitcasts through .b32/.b64 temps.
    {
        var f = Func.init("fp_atom_exch", gpu_target);
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const p32 = try f.appendInst(gpa, bb0, .gpu_push_const, .ptr, .{ .gpu_push_const = 0 });
        const p64 = try f.appendInst(gpa, bb0, .gpu_push_const, .ptr, .{ .gpu_push_const = 8 });
        const vf = try f.appendInst(gpa, bb0, .gpu_push_const, .f32, .{ .gpu_push_const = 16 });
        const vd = try f.appendInst(gpa, bb0, .gpu_push_const, .f64, .{ .gpu_push_const = 24 });
        const old_f = try f.appendInst(gpa, bb0, .gpu_atomic, .f32, .{ .gpu_atomic = .{ .op = .xchg, .flags = .{ .align_log2 = 2, .addr_space = .global }, .ptr = p32, .val = vf } });
        const old_d = try f.appendInst(gpa, bb0, .gpu_atomic, .f64, .{ .gpu_atomic = .{ .op = .xchg, .flags = .{ .align_log2 = 3, .addr_space = .global }, .ptr = p64, .val = vd } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = p32, .val = old_f, .off = 0, .flags = MemFlags.fromAlign(4) } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = p64, .val = old_d, .off = 0, .flags = MemFlags.fromAlign(8) } });
        _ = try f.addRet(gpa, bb0, &.{});
        // `verify.zig` currently restricts `.gpu_atomic` to `.i32`/`.i64`; exercise direct emitter bitcasting too.

        const ptx = try emit_ptx.emitPtx(gpa, &f, .{
            .workgroup_size = .{ 32, 1, 1 },
            .push_const_size = 32,
            .entry_name = "fp_atom_exch",
        });
        defer gpa.free(ptx);

        _ = try validatePtx(gpa, ptx, "fp_atom_exch");
        try testing.expect(std.mem.indexOf(u8, ptx, "atom.global.exch.b32 ") != null);
        try testing.expect(std.mem.indexOf(u8, ptx, "atom.global.exch.b64 ") != null);
    }

    // `is_wg_uniform` atomics only allow `.add` on `.i32` global pointers.
    {
        var f = Func.init("atomic_wg_uniform_reject_op", gpu_target);
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const ptr = try f.appendInst(gpa, bb0, .gpu_push_const, .ptr, .{ .gpu_push_const = 0 });
        const one = try f.addIconst(gpa, bb0, .i32, 1);
        const flags: MemFlags = .{ .align_log2 = 2, .addr_space = .global, .is_atomic = true, .is_wg_uniform = true };
        _ = try f.appendInst(gpa, bb0, .gpu_atomic, .i32, .{ .gpu_atomic = .{ .op = .min, .flags = flags, .ptr = ptr, .val = one } });
        _ = try f.addRet(gpa, bb0, &.{});
        try testing.expectError(error.Unsupported, emit_ptx.emitPtx(gpa, &f, .{
            .workgroup_size = .{ 32, 1, 1 },
            .push_const_size = 8,
            .entry_name = "atomic_wg_uniform_reject_op",
        }));
    }
    {
        var f = Func.init("atomic_wg_uniform_reject_i64", gpu_target);
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const ptr = try f.appendInst(gpa, bb0, .gpu_push_const, .ptr, .{ .gpu_push_const = 0 });
        const one = try f.addIconst(gpa, bb0, .i64, 1);
        const flags: MemFlags = .{ .align_log2 = 3, .addr_space = .global, .is_atomic = true, .is_wg_uniform = true };
        _ = try f.appendInst(gpa, bb0, .gpu_atomic, .i32, .{ .gpu_atomic = .{ .op = .add, .flags = flags, .ptr = ptr, .val = one } });
        _ = try f.addRet(gpa, bb0, &.{});
        try testing.expectError(error.Unsupported, emit_ptx.emitPtx(gpa, &f, .{
            .workgroup_size = .{ 32, 1, 1 },
            .push_const_size = 8,
            .entry_name = "atomic_wg_uniform_reject_i64",
        }));
    }
    {
        var f = Func.init("atomic_wg_uniform_reject_i64_ty", gpu_target);
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const ptr = try f.appendInst(gpa, bb0, .gpu_push_const, .ptr, .{ .gpu_push_const = 0 });
        const one = try f.addIconst(gpa, bb0, .i64, 1);
        const flags: MemFlags = .{ .align_log2 = 3, .addr_space = .global, .is_atomic = true, .is_wg_uniform = true };
        _ = try f.appendInst(gpa, bb0, .gpu_atomic, .i64, .{ .gpu_atomic = .{ .op = .add, .flags = flags, .ptr = ptr, .val = one } });
        _ = try f.addRet(gpa, bb0, &.{});
        try testing.expectError(error.Unsupported, emit_ptx.emitPtx(gpa, &f, .{
            .workgroup_size = .{ 32, 1, 1 },
            .push_const_size = 8,
            .entry_name = "atomic_wg_uniform_reject_i64_ty",
        }));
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
        try testing.expectError(error.Unsupported, emit_ptx.emitPtx(gpa, &f, .{
            .workgroup_size = .{ 32, 1, 1 },
            .push_const_size = 0,
            .entry_name = "atomic_wg_uniform_reject_shared",
        }));
    }

    // 6. sm_75 .reqntid bounds and single-character "_" / "$" identifiers rejected.
    {
        var f = Func.init("limits", gpu_target);
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        _ = try f.addRet(gpa, bb0, &.{});

        try testing.expectError(error.Unsupported, emit_ptx.emitPtx(gpa, &f, .{
            .workgroup_size = .{ 32, 1, 1 },
            .push_const_size = 0,
            .entry_name = "_",
        }));
        try testing.expectError(error.Unsupported, emit_ptx.emitPtx(gpa, &f, .{
            .workgroup_size = .{ 32, 1, 1 },
            .push_const_size = 0,
            .entry_name = "$",
        }));
        try testing.expectError(error.Unsupported, emit_ptx.emitPtx(gpa, &f, .{
            .workgroup_size = .{ 2048, 1, 1 },
            .push_const_size = 0,
            .entry_name = "too_wide",
        }));
        try testing.expectError(error.Unsupported, emit_ptx.emitPtx(gpa, &f, .{
            .workgroup_size = .{ 1, 1, 128 },
            .push_const_size = 0,
            .entry_name = "too_deep",
        }));
        try testing.expectError(error.Unsupported, emit_ptx.emitPtx(gpa, &f, .{
            .workgroup_size = .{ 32, 32, 2 },
            .push_const_size = 0,
            .entry_name = "too_many_threads",
        }));
    }
}

test "ptx: GPU atomic_rmw rejects non-monotonic orderings and non-global address spaces" {
    const gpa = testing.allocator;
    const io = testing.io;
    const ptx_bin = try resolveZestBin(gpa, io);
    defer gpa.free(ptx_bin);

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const out_dir = try tmp.dir.realPathFileAlloc(io, ".", gpa);
    defer gpa.free(out_dir);
    const cache_dir = try std.fmt.allocPrint(gpa, "{s}/zig-cache", .{out_dir});
    defer gpa.free(cache_dir);

    const Probe = struct {
        name: []const u8,
        src: []const u8,
        want_err: []const u8,
    };
    const probes = [_]Probe{
        .{
            .name = "order_acq_rel",
            .src =
            \\const gk = @import("std").zest.gpu.kernel;
            \\const Push = extern struct { out: gk.GlobalSlice(u32) };
            \\const pc = gk.PushRoot(Push, "pc");
            \\export fn main() callconv(.{ .spirv_kernel = .{ .x = 32, .y = 1, .z = 1 } }) void {
            \\    const out = pc.field("out");
            \\    const ptr: [*]addrspace(.physical_storage_buffer) u32 = @ptrFromInt(out.addr);
            \\    _ = @atomicRmw(u32, &ptr[0], .Add, 1, .acq_rel);
            \\}
            ,
            .want_err = "atomic_rmw_gpu_ordering",
        },
        .{
            .name = "order_seq_cst",
            .src =
            \\const gk = @import("std").zest.gpu.kernel;
            \\const Push = extern struct { out: gk.GlobalSlice(u32) };
            \\const pc = gk.PushRoot(Push, "pc");
            \\export fn main() callconv(.{ .spirv_kernel = .{ .x = 32, .y = 1, .z = 1 } }) void {
            \\    const out = pc.field("out");
            \\    const ptr: [*]addrspace(.physical_storage_buffer) u32 = @ptrFromInt(out.addr);
            \\    _ = @atomicRmw(u32, &ptr[0], .Add, 1, .seq_cst);
            \\}
            ,
            .want_err = "atomic_rmw_gpu_ordering",
        },
        .{
            .name = "addrspace_local",
            .src =
            \\const gk = @import("std").zest.gpu.kernel;
            \\const Push = extern struct { out: gk.GlobalSlice(u32) };
            \\const pc = gk.PushRoot(Push, "pc");
            \\export fn main() callconv(.{ .spirv_kernel = .{ .x = 32, .y = 1, .z = 1 } }) void {
            \\    var local: u32 = 0;
            \\    const v = @atomicRmw(u32, &local, .Add, 1, .monotonic);
            \\    pc.field("out").store(0, v);
            \\}
            ,
            .want_err = "atomic_rmw_gpu_addrspace",
        },
    };

    for (probes) |p| {
        const src_path = try std.fmt.allocPrint(gpa, "{s}/{s}.zig", .{ out_dir, p.name });
        defer gpa.free(src_path);
        const out_path = try std.fmt.allocPrint(gpa, "{s}/{s}.ptx", .{ out_dir, p.name });
        defer gpa.free(out_path);
        const emit_arg = try std.fmt.allocPrint(gpa, "-femit-bin={s}", .{out_path});
        defer gpa.free(emit_arg);
        try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = src_path, .data = p.src });

        var env_map: std.process.Environ.Map = .init(gpa);
        defer env_map.deinit();
        try env_map.put("ZEST_SSA_PTX", "1");
        try env_map.put("ZEST_SSA_STATS", "1");

        const res = try std.process.run(gpa, io, .{
            .argv = &.{
                ptx_bin,
                "build-obj",
                "-target",
                "spirv64-vulkan-none",
                "-OReleaseFast",
                "--zig-lib-dir",
                "lib",
                "--cache-dir",
                cache_dir,
                "--global-cache-dir",
                cache_dir,
                emit_arg,
                src_path,
            },
            .environ_map = &env_map,
        });
        defer gpa.free(res.stdout);
        defer gpa.free(res.stderr);

        const exited_ok = switch (res.term) {
            .exited => |code| code == 0,
            else => false,
        };
        try testing.expect(!exited_ok);
        try testing.expect(std.mem.indexOf(u8, res.stderr, p.want_err) != null);
    }
}

test "emit_ptx: f16_to_f32 lowers i16 and i32 IEEE-754 binary16 via cvt.f32.f16" {
    const gpa = testing.allocator;
    var func = Func.init("f16_to_f32_kernel", gpu_target);
    defer func.deinit(gpa);

    const bb0 = try func.addBlock(gpa);
    const base_u64 = try func.appendInst(gpa, bb0, .gpu_push_const, .ptr, .{ .gpu_push_const = 0 });
    const out_u64 = try func.appendInst(gpa, bb0, .gpu_push_const, .ptr, .{ .gpu_push_const = 8 });
    const h_u32 = try func.appendInst(gpa, bb0, .gpu_push_const, .i32, .{ .gpu_push_const = 16 });
    const v16 = try func.appendInst(gpa, bb0, .load, .i16, .{ .load = .{ .ptr = base_u64, .off = 0, .flags = MemFlags.fromAlign(2) } });
    const f_from_16 = try func.appendInst(gpa, bb0, .f16_to_f32, .f32, .{ .un = .{ .a = v16 } });
    const f_from_32 = try func.appendInst(gpa, bb0, .f16_to_f32, .f32, .{ .un = .{ .a = h_u32 } });
    const sum = try func.appendInst(gpa, bb0, .fadd, .f32, .{ .bin = .{ .a = f_from_16, .b = f_from_32 } });
    _ = try func.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = out_u64, .val = sum, .off = 0, .flags = MemFlags.fromAlign(4) } });
    _ = try func.addRet(gpa, bb0, &.{});
    try verify_mod.verify(gpa, &func);

    var stats = try emit_ptx.emitPtxWithStats(gpa, &func, .{
        .entry_name = "main",
        .push_const_size = 20,
        .workgroup_size = .{ 32, 1, 1 },
        .target_sm = "sm_89",
    });
    defer stats.deinit(gpa);

    const v = try validatePtx(gpa, stats.ptx, "main");
    try testing.expectEqual(@as(u32, 2), v.b16_decls);
    try testing.expect(std.mem.indexOf(u8, stats.ptx, "cvt.u16.u32") != null);
    try testing.expect(std.mem.indexOf(u8, stats.ptx, "cvt.f32.f16") != null);
}

test "emit_ptx: gpu_mma + gpu_mma_extract emits sm_80 mma.sync with zero-move aliases" {
    const gpa = testing.allocator;
    var func = Func.init("mma_kernel", gpu_target);
    defer func.deinit(gpa);

    const bb0 = try func.addBlock(gpa);
    const out_ptr = try func.appendInst(gpa, bb0, .gpu_push_const, .ptr, .{ .gpu_push_const = 0 });
    const a0 = try func.appendInst(gpa, bb0, .gpu_push_const, .i32, .{ .gpu_push_const = 8 });
    const b0 = try func.appendInst(gpa, bb0, .gpu_push_const, .i32, .{ .gpu_push_const = 12 });
    const c0 = try func.addFconst(gpa, bb0, .f32, 0);

    const args1 = try func.addInstList(gpa, &.{ a0, a0, a0, a0, b0, b0, c0, c0, c0, c0 });
    const m1 = try func.appendInst(gpa, bb0, .gpu_mma, .i64, .{
        .gpu_mma = .{ .kind = .m16n8k16_f16_f32, .args = args1 },
    });
    const d0 = try func.appendInst(gpa, bb0, .gpu_mma_extract, .f32, .{ .gpu_mma_extract = .{ .mma = m1, .lane = 0 } });
    const d1 = try func.appendInst(gpa, bb0, .gpu_mma_extract, .f32, .{ .gpu_mma_extract = .{ .mma = m1, .lane = 1 } });
    const d2 = try func.appendInst(gpa, bb0, .gpu_mma_extract, .f32, .{ .gpu_mma_extract = .{ .mma = m1, .lane = 2 } });
    const d3 = try func.appendInst(gpa, bb0, .gpu_mma_extract, .f32, .{ .gpu_mma_extract = .{ .mma = m1, .lane = 3 } });

    // Chain a second MMA consuming m1 outputs so we verify fresh output regs (no live clobber).
    const args2 = try func.addInstList(gpa, &.{ a0, a0, a0, a0, b0, b0, d0, d1, d2, d3 });
    const m2 = try func.appendInst(gpa, bb0, .gpu_mma, .i64, .{
        .gpu_mma = .{ .kind = .m16n8k16_f16_f32, .args = args2 },
    });
    const e0 = try func.appendInst(gpa, bb0, .gpu_mma_extract, .f32, .{ .gpu_mma_extract = .{ .mma = m2, .lane = 0 } });
    const e3 = try func.appendInst(gpa, bb0, .gpu_mma_extract, .f32, .{ .gpu_mma_extract = .{ .mma = m2, .lane = 3 } });
    const sum = try func.appendInst(gpa, bb0, .fadd, .f32, .{ .bin = .{ .a = e0, .b = e3 } });
    _ = try func.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = out_ptr, .val = sum, .off = 0, .flags = MemFlags.fromAlign(4) } });
    _ = try func.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = out_ptr, .val = d0, .off = 4, .flags = MemFlags.fromAlign(4) } });
    _ = try func.addRet(gpa, bb0, &.{});
    try verify_mod.verify(gpa, &func);

    // Default sm_75 target must auto-upgrade to sm_80 when gpu_mma is reachable.
    var stats = try emit_ptx.emitPtxWithStats(gpa, &func, .{
        .entry_name = "main",
        .push_const_size = 16,
        .workgroup_size = .{ 128, 1, 1 },
        .target_sm = "sm_75",
    });
    defer stats.deinit(gpa);

    const v = try validatePtx(gpa, stats.ptx, "main");
    try testing.expectEqual(@as(u32, 80), v.target_sm);
    try testing.expectEqual(@as(u32, 2), v.mma_count);
    try testing.expect(stats.has_warp_ops);

    // Explicit sm_89 target is preserved.
    var stats89 = try emit_ptx.emitPtxWithStats(gpa, &func, .{
        .entry_name = "main",
        .push_const_size = 16,
        .workgroup_size = .{ 128, 1, 1 },
        .target_sm = "sm_89",
    });
    defer stats89.deinit(gpa);
    const v89 = try validatePtx(gpa, stats89.ptx, "main");
    try testing.expectEqual(@as(u32, 89), v89.target_sm);
    try testing.expectEqual(@as(u32, 2), v89.mma_count);

    // Workgroup size not divisible by 32 is rejected cleanly.
    try testing.expectError(error.Unsupported, emit_ptx.emitPtxWithStats(gpa, &func, .{
        .entry_name = "main",
        .push_const_size = 16,
        .workgroup_size = .{ 16, 1, 1 },
    }));
}

test "emit_ptx: divergent gpu_mma is statically rejected with error.DivergentSubgroupOp" {
    const gpa = testing.allocator;
    var func = Func.init("mma_div_ptx", gpu_target);
    defer func.deinit(gpa);

    const bb0 = try func.addBlock(gpa);
    const bb_then = try func.addBlock(gpa);
    const bb_merge = try func.addBlock(gpa);
    const tid = try func.appendInst(gpa, bb0, .gpu_builtin, .i32, .{ .gpu_builtin = .local_id_x });
    const c16 = try func.addIconst(gpa, bb0, .i32, 16);
    const cond = try func.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = tid, .b = c16 } });
    _ = try func.addBrIf(gpa, bb0, cond, bb_then, &.{}, bb_merge, &.{});
    const a0 = try func.addIconst(gpa, bb_then, .i32, 0);
    const z0 = try func.addFconst(gpa, bb_then, .f32, 0);
    const args = try func.addInstList(gpa, &.{ a0, a0, a0, a0, a0, a0, z0, z0, z0, z0 });
    _ = try func.appendInst(gpa, bb_then, .gpu_mma, .i64, .{ .gpu_mma = .{ .kind = .m16n8k16_f16_f32, .args = args } });
    _ = try func.addJmp(gpa, bb_then, bb_merge, &.{});
    _ = try func.addRet(gpa, bb_merge, &.{});

    try testing.expectError(error.DivergentSubgroupOp, emit_ptx.emitPtxWithStats(gpa, &func, .{
        .entry_name = "main",
        .push_const_size = 0,
        .workgroup_size = .{ 64, 1, 1 },
    }));
}

test "emit_ptx: rejects escaping gpu_mma token and mismatched operand reg classes (Neon R1 #2)" {
    const gpa = testing.allocator;

    // 1. Escaping token consumed by `add` must return error.Unsupported instead of panicking.
    {
        var func = Func.init("mma_escape_ptx", gpu_target);
        defer func.deinit(gpa);
        const bb0 = try func.addBlock(gpa);
        const a0 = try func.addIconst(gpa, bb0, .i32, 0);
        const z0 = try func.addFconst(gpa, bb0, .f32, 0);
        const one64 = try func.addIconst(gpa, bb0, .i64, 1);
        const args = try func.addInstList(gpa, &.{ a0, a0, a0, a0, a0, a0, z0, z0, z0, z0 });
        const tok = try func.appendInst(gpa, bb0, .gpu_mma, .i64, .{ .gpu_mma = .{ .kind = .m16n8k16_f16_f32, .args = args } });
        _ = try func.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = tok, .b = one64 } });
        _ = try func.addRet(gpa, bb0, &.{});
        try testing.expectError(error.Unsupported, emit_ptx.emitPtxWithStats(gpa, &func, .{
            .entry_name = "main",
            .push_const_size = 0,
            .workgroup_size = .{ 32, 1, 1 },
        }));
    }

    // 2. Escaping token passed across block edge must return error.Unsupported instead of panicking.
    {
        var func = Func.init("mma_escape_edge_ptx", gpu_target);
        defer func.deinit(gpa);
        const bb0 = try func.addBlock(gpa);
        const bb1 = try func.addBlock(gpa);
        _ = try func.addBlockParam(gpa, bb1, .i64);
        const a0 = try func.addIconst(gpa, bb0, .i32, 0);
        const z0 = try func.addFconst(gpa, bb0, .f32, 0);
        const args = try func.addInstList(gpa, &.{ a0, a0, a0, a0, a0, a0, z0, z0, z0, z0 });
        const tok = try func.appendInst(gpa, bb0, .gpu_mma, .i64, .{ .gpu_mma = .{ .kind = .m16n8k16_f16_f32, .args = args } });
        _ = try func.addJmp(gpa, bb0, bb1, &.{tok});
        _ = try func.addRet(gpa, bb1, &.{});
        try testing.expectError(error.Unsupported, emit_ptx.emitPtxWithStats(gpa, &func, .{
            .entry_name = "main",
            .push_const_size = 0,
            .workgroup_size = .{ 32, 1, 1 },
        }));
    }

    // 3. Mismatched operand reg class (.f32 in slot 0 instead of .b32) must return error.Unsupported.
    {
        var func = Func.init("mma_bad_rc_ptx", gpu_target);
        defer func.deinit(gpa);
        const bb0 = try func.addBlock(gpa);
        const a0 = try func.addIconst(gpa, bb0, .i32, 0);
        const z0 = try func.addFconst(gpa, bb0, .f32, 0);
        const args = try func.addInstList(gpa, &.{ z0, a0, a0, a0, a0, a0, z0, z0, z0, z0 });
        _ = try func.appendInst(gpa, bb0, .gpu_mma, .i64, .{ .gpu_mma = .{ .kind = .m16n8k16_f16_f32, .args = args } });
        _ = try func.addRet(gpa, bb0, &.{});
        try testing.expectError(error.Unsupported, emit_ptx.emitPtxWithStats(gpa, &func, .{
            .entry_name = "main",
            .push_const_size = 0,
            .workgroup_size = .{ 32, 1, 1 },
        }));
    }
}

test "emit_ptx: cp.async, ldmatrix (x4/x4.trans/x2/x2.trans), dynamic >48KiB smem, and negative guards" {
    const gpa = testing.allocator;

    // 1. Positive: cp.async + commit + wait + all 4 ldmatrix kinds + zero-move extract aliases.
    {
        var f = Func.init("cp_async_ldm", gpu_target);
        defer f.deinit(gpa);
        const slot = try f.addGpuSharedSlot(gpa, .{ .elem_ty = .i32, .len = 256, .alignment = 16 });
        const bb0 = try f.addBlock(gpa);
        const gl_in = try f.appendInst(gpa, bb0, .gpu_push_const, .ptr, .{ .gpu_push_const = 0 });
        const gl_out = try f.appendInst(gpa, bb0, .gpu_push_const, .ptr, .{ .gpu_push_const = 8 });
        const sh = try f.appendInst(gpa, bb0, .gpu_shared_ptr, .ptr, .{ .slot_off = .{ .slot = slot, .off = 0 } });
        _ = try f.appendInst(gpa, bb0, .gpu_cp_async, .void, .{ .gpu_cp_async = .{ .dst_shared = sh, .src_global = gl_in, .mode = .cg_16_l2_128b } });
        _ = try f.appendInst(gpa, bb0, .gpu_cp_async_ctl, .void, .{ .gpu_cp_async_ctl = .{ .op = .commit_group, .count = 0 } });
        _ = try f.appendInst(gpa, bb0, .gpu_cp_async_ctl, .void, .{ .gpu_cp_async_ctl = .{ .op = .wait_group, .count = 0 } });
        _ = try f.appendInst(gpa, bb0, .gpu_barrier, .void, .{ .gpu_barrier = .workgroup });

        const t_x4 = try f.appendInst(gpa, bb0, .gpu_ldmatrix, .i64, .{ .gpu_ldmatrix = .{ .ptr = sh, .kind = .m8n8_x4 } });
        const t_x4t = try f.appendInst(gpa, bb0, .gpu_ldmatrix, .i64, .{ .gpu_ldmatrix = .{ .ptr = sh, .kind = .m8n8_x4_trans } });
        const t_x2 = try f.appendInst(gpa, bb0, .gpu_ldmatrix, .i64, .{ .gpu_ldmatrix = .{ .ptr = sh, .kind = .m8n8_x2 } });
        const t_x2t = try f.appendInst(gpa, bb0, .gpu_ldmatrix, .i64, .{ .gpu_ldmatrix = .{ .ptr = sh, .kind = .m8n8_x2_trans } });

        const a0 = try f.appendInst(gpa, bb0, .gpu_ldmatrix_extract, .i32, .{ .gpu_ldmatrix_extract = .{ .tok = t_x4, .lane = 0 } });
        const a3 = try f.appendInst(gpa, bb0, .gpu_ldmatrix_extract, .i32, .{ .gpu_ldmatrix_extract = .{ .tok = t_x4, .lane = 3 } });
        const b2 = try f.appendInst(gpa, bb0, .gpu_ldmatrix_extract, .i32, .{ .gpu_ldmatrix_extract = .{ .tok = t_x4t, .lane = 2 } });
        const c1 = try f.appendInst(gpa, bb0, .gpu_ldmatrix_extract, .i32, .{ .gpu_ldmatrix_extract = .{ .tok = t_x2, .lane = 1 } });
        const d0 = try f.appendInst(gpa, bb0, .gpu_ldmatrix_extract, .i32, .{ .gpu_ldmatrix_extract = .{ .tok = t_x2t, .lane = 0 } });

        const s0 = try f.appendInst(gpa, bb0, .add, .i32, .{ .bin = .{ .a = a0, .b = a3 } });
        const s1 = try f.appendInst(gpa, bb0, .add, .i32, .{ .bin = .{ .a = b2, .b = c1 } });
        const s2 = try f.appendInst(gpa, bb0, .add, .i32, .{ .bin = .{ .a = s0, .b = s1 } });
        const s3 = try f.appendInst(gpa, bb0, .add, .i32, .{ .bin = .{ .a = s2, .b = d0 } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = gl_out, .val = s3, .off = 0, .flags = MemFlags.fromAlign(4) } });
        _ = try f.addRet(gpa, bb0, &.{});
        try verify_mod.verify(gpa, &f);

        var stats = try emit_ptx.emitPtxWithStats(gpa, &f, .{
            .entry_name = "main",
            .push_const_size = 16,
            .workgroup_size = .{ 128, 1, 1 },
            .target_sm = "sm_75",
        });
        defer stats.deinit(gpa);

        const v = try validatePtx(gpa, stats.ptx, "main");
        try testing.expectEqual(@as(u32, 80), v.target_sm); // auto-upgraded for cp.async
        try testing.expectEqual(emit_ptx.SharedMemMode.static, stats.shared_mode);
        try testing.expectEqual(@as(u32, 1), v.cp_async_count);
        try testing.expectEqual(@as(u32, 1), v.cp_async_commit_count);
        try testing.expectEqual(@as(u32, 1), v.cp_async_wait_count);
        try testing.expectEqual(@as(u32, 4), v.ldmatrix_count);
    }

    // 2. Positive: ldmatrix alone keeps sm_75 (no unnecessary sm_80 upgrade).
    {
        var f = Func.init("ldm_sm75", gpu_target);
        defer f.deinit(gpa);
        const slot = try f.addGpuSharedSlot(gpa, .{ .elem_ty = .i32, .len = 64, .alignment = 16 });
        const bb0 = try f.addBlock(gpa);
        const gl_out = try f.appendInst(gpa, bb0, .gpu_push_const, .ptr, .{ .gpu_push_const = 0 });
        const sh = try f.appendInst(gpa, bb0, .gpu_shared_ptr, .ptr, .{ .slot_off = .{ .slot = slot, .off = 0 } });
        const tok = try f.appendInst(gpa, bb0, .gpu_ldmatrix, .i64, .{ .gpu_ldmatrix = .{ .ptr = sh, .kind = .m8n8_x2 } });
        const r0 = try f.appendInst(gpa, bb0, .gpu_ldmatrix_extract, .i32, .{ .gpu_ldmatrix_extract = .{ .tok = tok, .lane = 0 } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = gl_out, .val = r0, .off = 0, .flags = MemFlags.fromAlign(4) } });
        _ = try f.addRet(gpa, bb0, &.{});
        try verify_mod.verify(gpa, &f);

        var stats = try emit_ptx.emitPtxWithStats(gpa, &f, .{
            .entry_name = "main",
            .push_const_size = 8,
            .workgroup_size = .{ 64, 1, 1 },
            .target_sm = "sm_75",
        });
        defer stats.deinit(gpa);
        const v = try validatePtx(gpa, stats.ptx, "main");
        try testing.expectEqual(@as(u32, 75), v.target_sm);
        try testing.expectEqual(@as(u32, 1), v.ldmatrix_count);
    }

    // 3. Positive: >48 KiB (64 KiB) emits module-scoped `.extern .shared` and sets shared_mode = .dynamic.
    {
        var f = Func.init("dyn_smem_64k", gpu_target);
        defer f.deinit(gpa);
        const slot = try f.addGpuSharedSlot(gpa, .{ .elem_ty = .i32, .len = 16384, .alignment = 16 }); // 65536 B
        const bb0 = try f.addBlock(gpa);
        const gl_out = try f.appendInst(gpa, bb0, .gpu_push_const, .ptr, .{ .gpu_push_const = 0 });
        const sh = try f.appendInst(gpa, bb0, .gpu_shared_ptr, .ptr, .{ .slot_off = .{ .slot = slot, .off = 0 } });
        const v0 = try f.appendInst(gpa, bb0, .load, .i32, .{ .load = .{ .ptr = sh, .off = 0, .flags = MemFlags.fromAlign(4) } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = gl_out, .val = v0, .off = 0, .flags = MemFlags.fromAlign(4) } });
        _ = try f.addRet(gpa, bb0, &.{});
        try verify_mod.verify(gpa, &f);

        var stats = try emit_ptx.emitPtxWithStats(gpa, &f, .{
            .entry_name = "main",
            .push_const_size = 8,
            .workgroup_size = .{ 128, 1, 1 },
            .target_sm = "sm_89",
        });
        defer stats.deinit(gpa);
        const v = try validatePtx(gpa, stats.ptx, "main");
        try testing.expectEqual(emit_ptx.SharedMemMode.dynamic, stats.shared_mode);
        try testing.expectEqual(@as(u32, 65536), stats.shared_bytes);
        try testing.expectEqual(@as(?u32, null), v.shared_size);
        try testing.expectEqual(@as(?u32, 16), v.extern_shared_align);
    }

    // 4. Negative: >99 KiB (102 KiB) shared memory rejected cleanly.
    {
        var f = Func.init("smem_too_big", gpu_target);
        defer f.deinit(gpa);
        _ = try f.addGpuSharedSlot(gpa, .{ .elem_ty = .i32, .len = 26112, .alignment = 16 }); // 104448 B > 101376 B
        const bb0 = try f.addBlock(gpa);
        _ = try f.addRet(gpa, bb0, &.{});
        try testing.expectError(error.Unsupported, emit_ptx.emitPtxWithStats(gpa, &f, .{
            .entry_name = "main",
            .push_const_size = 0,
            .workgroup_size = .{ 128, 1, 1 },
        }));
    }

    // 5. Negative: non-shared ptr to cp.async dst or ldmatrix rejected cleanly.
    {
        var f = Func.init("cp_bad_dst", gpu_target);
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const gl = try f.appendInst(gpa, bb0, .gpu_push_const, .ptr, .{ .gpu_push_const = 0 });
        _ = try f.appendInst(gpa, bb0, .gpu_cp_async, .void, .{ .gpu_cp_async = .{ .dst_shared = gl, .src_global = gl, .mode = .cg_16_l2_128b } });
        _ = try f.addRet(gpa, bb0, &.{});
        try testing.expectError(error.Unsupported, emit_ptx.emitPtxWithStats(gpa, &f, .{
            .entry_name = "main",
            .push_const_size = 8,
            .workgroup_size = .{ 64, 1, 1 },
        }));
    }
    {
        var f = Func.init("ldm_bad_ptr", gpu_target);
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const gl = try f.appendInst(gpa, bb0, .gpu_push_const, .ptr, .{ .gpu_push_const = 0 });
        _ = try f.appendInst(gpa, bb0, .gpu_ldmatrix, .i64, .{ .gpu_ldmatrix = .{ .ptr = gl, .kind = .m8n8_x4 } });
        _ = try f.addRet(gpa, bb0, &.{});
        try testing.expectError(error.Unsupported, emit_ptx.emitPtxWithStats(gpa, &f, .{
            .entry_name = "main",
            .push_const_size = 8,
            .workgroup_size = .{ 64, 1, 1 },
        }));
    }

    // 6. Negative: escaping ldmatrix token and divergent ldmatrix rejected cleanly.
    {
        var f = Func.init("ldm_escape_ptx", gpu_target);
        defer f.deinit(gpa);
        const slot = try f.addGpuSharedSlot(gpa, .{ .elem_ty = .i32, .len = 64, .alignment = 16 });
        const bb0 = try f.addBlock(gpa);
        const sh = try f.appendInst(gpa, bb0, .gpu_shared_ptr, .ptr, .{ .slot_off = .{ .slot = slot, .off = 0 } });
        const tok = try f.appendInst(gpa, bb0, .gpu_ldmatrix, .i64, .{ .gpu_ldmatrix = .{ .ptr = sh, .kind = .m8n8_x4 } });
        const one = try f.addIconst(gpa, bb0, .i64, 1);
        _ = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = tok, .b = one } });
        _ = try f.addRet(gpa, bb0, &.{});
        try testing.expectError(error.Unsupported, emit_ptx.emitPtxWithStats(gpa, &f, .{
            .entry_name = "main",
            .push_const_size = 0,
            .workgroup_size = .{ 32, 1, 1 },
        }));
    }
    {
        var f = Func.init("ldm_div_ptx", gpu_target);
        defer f.deinit(gpa);
        const slot = try f.addGpuSharedSlot(gpa, .{ .elem_ty = .i32, .len = 64, .alignment = 16 });
        const bb0 = try f.addBlock(gpa);
        const bb_then = try f.addBlock(gpa);
        const bb_merge = try f.addBlock(gpa);
        const tid = try f.appendInst(gpa, bb0, .gpu_builtin, .i32, .{ .gpu_builtin = .local_id_x });
        const c16 = try f.addIconst(gpa, bb0, .i32, 16);
        const cond = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = tid, .b = c16 } });
        _ = try f.addBrIf(gpa, bb0, cond, bb_then, &.{}, bb_merge, &.{});
        const sh = try f.appendInst(gpa, bb_then, .gpu_shared_ptr, .ptr, .{ .slot_off = .{ .slot = slot, .off = 0 } });
        _ = try f.appendInst(gpa, bb_then, .gpu_ldmatrix, .i64, .{ .gpu_ldmatrix = .{ .ptr = sh, .kind = .m8n8_x4 } });
        _ = try f.addJmp(gpa, bb_then, bb_merge, &.{});
        _ = try f.addRet(gpa, bb_merge, &.{});
        try testing.expectError(error.DivergentSubgroupOp, emit_ptx.emitPtxWithStats(gpa, &f, .{
            .entry_name = "main",
            .push_const_size = 0,
            .workgroup_size = .{ 64, 1, 1 },
        }));
    }

    // 7. Negative: OOB .gpu_mma ExtraRange fails closed with error.Unsupported before gpu_uniformity walks operands.
    {
        var f = Func.init("mma_oob_extra_ptx", gpu_target);
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        _ = try f.appendInst(gpa, bb0, .gpu_mma, .i64, .{
            .gpu_mma = .{ .kind = .m16n8k16_f16_f32, .args = .{ .start = 999, .len = 10 } },
        });
        _ = try f.addRet(gpa, bb0, &.{});
        try testing.expectError(error.Unsupported, emit_ptx.emitPtxWithStats(gpa, &f, .{
            .entry_name = "main",
            .push_const_size = 0,
            .workgroup_size = .{ 32, 1, 1 },
        }));
    }
}

test "emit_ptx: quad_add, quad_max (deltas 2,1) and gpu_pack_f16x2 (cvt.rn.f16x2.f32 hi, lo)" {
    const gpa = testing.allocator;
    var func = Func.init("quad_and_pack_ptx", gpu_target);
    defer func.deinit(gpa);

    const bb0 = try func.addBlock(gpa);
    const out_ptr = try func.appendInst(gpa, bb0, .gpu_push_const, .ptr, .{ .gpu_push_const = 0 });
    const lo_val = try func.appendInst(gpa, bb0, .gpu_push_const, .f32, .{ .gpu_push_const = 8 });
    const hi_val = try func.appendInst(gpa, bb0, .gpu_push_const, .f32, .{ .gpu_push_const = 12 });

    const q_max = try func.appendInst(gpa, bb0, .gpu_subgroup, .f32, .{ .gpu_subgroup = .{ .op = .quad_max, .a = lo_val } });
    const q_sum = try func.appendInst(gpa, bb0, .gpu_subgroup, .f32, .{ .gpu_subgroup = .{ .op = .quad_add, .a = hi_val } });
    const packed_h = try func.appendInst(gpa, bb0, .gpu_pack_f16x2, .i32, .{ .bin = .{ .a = q_max, .b = q_sum } });
    _ = try func.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = out_ptr, .val = packed_h, .off = 0, .flags = MemFlags.fromAlign(4) } });
    _ = try func.addRet(gpa, bb0, &.{});
    try verify_mod.verify(gpa, &func);

    // Explicitly request sm_75 to confirm gpu_pack_f16x2 auto-promotes target to sm_80.
    var stats = try emit_ptx.emitPtxWithStats(gpa, &func, .{
        .entry_name = "main",
        .push_const_size = 16,
        .workgroup_size = .{ 32, 1, 1 },
        .target_sm = "sm_75",
    });
    defer stats.deinit(gpa);

    _ = try validatePtx(gpa, stats.ptx, "main");
    try testing.expect(std.mem.indexOf(u8, stats.ptx, ".target sm_80") != null);
    // Quad reductions emit ONLY deltas 2 and 1 (never 16, 8, or 4).
    try testing.expect(std.mem.indexOf(u8, stats.ptx, "shfl.sync.bfly.b32") != null);
    try testing.expect(std.mem.indexOf(u8, stats.ptx, ", 2, 0x1f, 0xffffffff;") != null);
    try testing.expect(std.mem.indexOf(u8, stats.ptx, ", 1, 0x1f, 0xffffffff;") != null);
    try testing.expect(std.mem.indexOf(u8, stats.ptx, ", 4, 0x1f, 0xffffffff;") == null);
    try testing.expect(std.mem.indexOf(u8, stats.ptx, ", 8, 0x1f, 0xffffffff;") == null);
    try testing.expect(std.mem.indexOf(u8, stats.ptx, ", 16, 0x1f, 0xffffffff;") == null);
    try testing.expect(std.mem.indexOf(u8, stats.ptx, "max.f32") != null);
    try testing.expect(std.mem.indexOf(u8, stats.ptx, "add.f32") != null);

    // Verify `cvt.rn.f16x2.f32 dst, hi, lo` operand order: q_sum (%f_hi) is 1st source, q_max (%f_lo) is 2nd.
    const cvt_pos = std.mem.indexOf(u8, stats.ptx, "cvt.rn.f16x2.f32 ") orelse return error.MissingCvt;
    const line_end = std.mem.indexOfScalarPos(u8, stats.ptx, cvt_pos, '\n') orelse stats.ptx.len;
    const cvt_line = stats.ptx[cvt_pos..line_end];
    // Extract the two %f source register numbers and verify 1st > 2nd (q_sum was allocated after q_max).
    const first_f = std.mem.indexOf(u8, cvt_line, "%f") orelse return error.MissingReg;
    const first_comma = std.mem.indexOfScalarPos(u8, cvt_line, first_f, ',') orelse return error.MissingReg;
    const second_f = std.mem.indexOfPos(u8, cvt_line, first_comma, "%f") orelse return error.MissingReg;
    const second_semi = std.mem.indexOfScalarPos(u8, cvt_line, second_f, ';') orelse return error.MissingReg;
    const hi_reg = try std.fmt.parseInt(u32, cvt_line[first_f + 2 .. first_comma], 10);
    const lo_reg = try std.fmt.parseInt(u32, cvt_line[second_f + 2 .. second_semi], 10);
    try testing.expect(hi_reg > lo_reg);

    // Negative: branching on `quad_max` (divergent across quads!) before a barrier must be rejected by gpu_uniformity.
    {
        var fdiv = Func.init("quad_divergent_barrier", gpu_target);
        defer fdiv.deinit(gpa);
        const b0 = try fdiv.addBlock(gpa);
        const bt = try fdiv.addBlock(gpa);
        const bm = try fdiv.addBlock(gpa);
        const x = try fdiv.appendInst(gpa, b0, .gpu_push_const, .f32, .{ .gpu_push_const = 0 });
        const qm = try fdiv.appendInst(gpa, b0, .gpu_subgroup, .f32, .{ .gpu_subgroup = .{ .op = .quad_max, .a = x } });
        const z = try fdiv.addFconst(gpa, b0, .f32, 0);
        const c = try fdiv.appendInst(gpa, b0, .fcmp, .i1, .{ .fcmp = .{ .cond = .ogt, .a = qm, .b = z } });
        _ = try fdiv.addBrIf(gpa, b0, c, bt, &.{}, bm, &.{});
        _ = try fdiv.appendInst(gpa, bt, .gpu_barrier, .void, .{ .gpu_barrier = .workgroup });
        _ = try fdiv.addJmp(gpa, bt, bm, &.{});
        _ = try fdiv.addRet(gpa, bm, &.{});
        try testing.expectError(error.DivergentWorkgroupBarrier, emit_ptx.emitPtxWithStats(gpa, &fdiv, .{
            .entry_name = "main",
            .push_const_size = 4,
            .workgroup_size = .{ 32, 1, 1 },
        }));
    }
}

test "emit_ptx: workgroupAtomicAdd lowers to bar.sync + thread-0 sys global atomic + shared broadcast" {
    const gpa = testing.allocator;
    var func = Func.init("wg_atomic_ptx", gpu_target);
    defer func.deinit(gpa);

    const bb0 = try func.addBlock(gpa);
    const ctr_ptr = try func.appendInst(gpa, bb0, .gpu_push_const, .ptr, .{ .gpu_push_const = 0 });
    const out_ptr = try func.appendInst(gpa, bb0, .gpu_push_const, .ptr, .{ .gpu_push_const = 8 });
    const one = try func.addIconst(gpa, bb0, .i32, 1);
    const flags: MemFlags = .{ .align_log2 = 2, .addr_space = .global, .is_atomic = true, .is_wg_uniform = true };
    const old = try func.appendInst(gpa, bb0, .gpu_atomic, .i32, .{ .gpu_atomic = .{ .op = .add, .flags = flags, .ptr = ctr_ptr, .val = one } });
    _ = try func.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = out_ptr, .val = old, .off = 0, .flags = MemFlags.fromAlign(4) } });
    _ = try func.addRet(gpa, bb0, &.{});
    try verify_mod.verify(gpa, &func);

    var stats = try emit_ptx.emitPtxWithStats(gpa, &func, .{
        .entry_name = "main",
        .push_const_size = 16,
        .workgroup_size = .{ 8, 4, 2 },
        .target_sm = "sm_60",
    });
    defer stats.deinit(gpa);

    const v = try validatePtx(gpa, stats.ptx, "main");
    try testing.expect(v.bar_sync_count >= 3);
    // Finding 2: 4-byte __zest_wg_atomic_slot is counted in EmitStats.shared_bytes.
    try testing.expectEqual(@as(u32, 4), stats.shared_bytes);
    try testing.expectEqual(emit_ptx.SharedMemMode.static, stats.shared_mode);
    // Finding 3: atom.acq_rel.sys.global.add.u32 requires sm_70+.
    try testing.expectEqual(@as(u32, 70), v.target_sm);
    try testing.expect(std.mem.indexOf(u8, stats.ptx, ".target sm_70") != null);
    try testing.expect(std.mem.indexOf(u8, stats.ptx, ".shared .align 4 .b32 __zest_wg_atomic_slot;") != null);
    try testing.expect(std.mem.indexOf(u8, stats.ptx, "%tid.x") != null);
    try testing.expect(std.mem.indexOf(u8, stats.ptx, "%tid.y") != null);
    try testing.expect(std.mem.indexOf(u8, stats.ptx, "%tid.z") != null);
    try testing.expect(std.mem.indexOf(u8, stats.ptx, "atom.acq_rel.sys.global.add.u32 ") != null);
    try testing.expect(std.mem.indexOf(u8, stats.ptx, "st.shared.u32 [__zest_wg_atomic_slot], ") != null);
    try testing.expect(std.mem.indexOf(u8, stats.ptx, "ld.shared.u32 ") != null);
    try testing.expect(std.mem.indexOf(u8, stats.ptx, ", [__zest_wg_atomic_slot];") != null);

    // Finding 2: 49152 B user smem + 4 B slot promotes __zest_smem to `.dynamic`.
    {
        var f_dyn = Func.init("wg_atomic_smem_dyn", gpu_target);
        defer f_dyn.deinit(gpa);
        _ = try f_dyn.addGpuSharedSlot(gpa, .{ .elem_ty = .i32, .len = 12288, .alignment = 16 });
        const b0 = try f_dyn.addBlock(gpa);
        const gp = try f_dyn.appendInst(gpa, b0, .gpu_push_const, .ptr, .{ .gpu_push_const = 0 });
        const c1 = try f_dyn.addIconst(gpa, b0, .i32, 1);
        _ = try f_dyn.appendInst(gpa, b0, .gpu_atomic, .i32, .{ .gpu_atomic = .{ .op = .add, .flags = flags, .ptr = gp, .val = c1 } });
        _ = try f_dyn.addRet(gpa, b0, &.{});
        var s_dyn = try emit_ptx.emitPtxWithStats(gpa, &f_dyn, .{
            .entry_name = "main_dyn",
            .push_const_size = 8,
            .workgroup_size = .{ 32, 1, 1 },
        });
        defer s_dyn.deinit(gpa);
        _ = try validatePtx(gpa, s_dyn.ptx, "main_dyn");
        try testing.expectEqual(emit_ptx.SharedMemMode.dynamic, s_dyn.shared_mode);
        try testing.expectEqual(@as(u32, 49156), s_dyn.shared_bytes);
        try testing.expect(std.mem.indexOf(u8, s_dyn.ptx, ".extern .shared .align 16 .b8 __zest_smem[];") != null);
    }
    // Finding 2: 101376 B user smem + 4 B slot overflows 99 KiB opt-in limit.
    {
        var f_ov = Func.init("wg_atomic_smem_ov", gpu_target);
        defer f_ov.deinit(gpa);
        _ = try f_ov.addGpuSharedSlot(gpa, .{ .elem_ty = .i32, .len = 25344, .alignment = 16 });
        const b0 = try f_ov.addBlock(gpa);
        const gp = try f_ov.appendInst(gpa, b0, .gpu_push_const, .ptr, .{ .gpu_push_const = 0 });
        const c1 = try f_ov.addIconst(gpa, b0, .i32, 1);
        _ = try f_ov.appendInst(gpa, b0, .gpu_atomic, .i32, .{ .gpu_atomic = .{ .op = .add, .flags = flags, .ptr = gp, .val = c1 } });
        _ = try f_ov.addRet(gpa, b0, &.{});
        try testing.expectError(error.Unsupported, emit_ptx.emitPtxWithStats(gpa, &f_ov, .{
            .entry_name = "main_ov",
            .push_const_size = 8,
            .workgroup_size = .{ 32, 1, 1 },
        }));
    }
}

test "emit_ptx: gpu_pk_fma_f16 emits fma.rn.f16x2 and rejects non-i32 operands" {
    const gpa = testing.allocator;
    var func = Func.init("pk_fma_ptx", gpu_target);
    defer func.deinit(gpa);

    const bb0 = try func.addBlock(gpa);
    const out_ptr = try func.appendInst(gpa, bb0, .gpu_push_const, .ptr, .{ .gpu_push_const = 0 });
    const a = try func.appendInst(gpa, bb0, .gpu_push_const, .i32, .{ .gpu_push_const = 8 });
    const b = try func.appendInst(gpa, bb0, .gpu_push_const, .i32, .{ .gpu_push_const = 12 });
    const c = try func.appendInst(gpa, bb0, .gpu_push_const, .i32, .{ .gpu_push_const = 16 });
    const res = try func.appendInst(gpa, bb0, .gpu_pk_fma_f16, .i32, .{ .fma = .{ .a = a, .b = b, .c = c } });
    _ = try func.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = out_ptr, .val = res, .off = 0, .flags = MemFlags.fromAlign(4) } });
    _ = try func.addRet(gpa, bb0, &.{});
    try verify_mod.verify(gpa, &func);

    var stats = try emit_ptx.emitPtxWithStats(gpa, &func, .{
        .entry_name = "main",
        .push_const_size = 20,
        .workgroup_size = .{ 32, 1, 1 },
        .target_sm = "sm_50",
    });
    defer stats.deinit(gpa);

    const v = try validatePtx(gpa, stats.ptx, "main");
    // Finding 3: fma.rn.f16x2 requires sm_53+.
    try testing.expectEqual(@as(u32, 53), v.target_sm);
    try testing.expect(std.mem.indexOf(u8, stats.ptx, ".target sm_53") != null);
    try testing.expect(std.mem.indexOf(u8, stats.ptx, "fma.rn.f16x2 ") != null);

    // Negative: non-i32 operand fails closed.
    var fbad = Func.init("pk_fma_bad", gpu_target);
    defer fbad.deinit(gpa);
    const b0 = try fbad.addBlock(gpa);
    const af = try fbad.appendInst(gpa, b0, .gpu_push_const, .f32, .{ .gpu_push_const = 0 });
    const bi = try fbad.appendInst(gpa, b0, .gpu_push_const, .i32, .{ .gpu_push_const = 4 });
    const ci = try fbad.appendInst(gpa, b0, .gpu_push_const, .i32, .{ .gpu_push_const = 8 });
    _ = try fbad.appendInst(gpa, b0, .gpu_pk_fma_f16, .i32, .{ .fma = .{ .a = af, .b = bi, .c = ci } });
    _ = try fbad.addRet(gpa, b0, &.{});
    try testing.expectError(error.Unsupported, emit_ptx.emitPtx(gpa, &fbad, .{
        .entry_name = "main",
        .push_const_size = 12,
        .workgroup_size = .{ 32, 1, 1 },
    }));
}
