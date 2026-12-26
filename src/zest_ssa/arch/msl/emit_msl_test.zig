//! Strict TDD unit tests and structural MSL 2.4+ validator for the zero-LLVM
//! `ZestSSA -> Apple Metal Shading Language (MSL 2.4+)` compute backend.
//!
//! Runs with zero LLVM and zero macOS SDK:
//!   `zest test -fno-llvm --zig-lib-dir lib src/zest_ssa/msl_test.zig`

const std = @import("std");
const testing = std.testing;

const ir = @import("../../ir.zig");
const cfg_mod = @import("../../cfg.zig");
const verify_mod = @import("../../verify.zig");
const emit_msl = @import("emit_msl.zig");

const Func = ir.Func;
const MemFlags = ir.MemFlags;
const TargetConfig = ir.TargetConfig;
const gpu_target: TargetConfig = .{ .ptr_bits = 64, .endian = .little };

const ValidatedMsl = struct {
    has_header: bool = false,
    has_using_ns: bool = false,
    has_kernel_entry: bool = false,
    has_switch_loop: bool = false,
    has_shared_decl: bool = false,
    barrier_count: u32 = 0,
    simd_barrier_count: u32 = 0,
    simd_op_count: u32 = 0,
};

fn containsWord(haystack: []const u8, word: []const u8) bool {
    var pos: usize = 0;
    while (std.mem.indexOfPos(u8, haystack, pos, word)) |idx| {
        const before_ok = idx == 0 or (!std.ascii.isAlphanumeric(haystack[idx - 1]) and haystack[idx - 1] != '_');
        const end = idx + word.len;
        const after_ok = end == haystack.len or (!std.ascii.isAlphanumeric(haystack[end]) and haystack[end] != '_');
        if (before_ok and after_ok) return true;
        pos = idx + 1;
    }
    return false;
}

/// Enforces structural MSL 2.4+ invariants on emitted source text:
/// - `#include <metal_stdlib>` and `using namespace metal;`
/// - ZERO `goto` statements (hard compile error in Apple Metal)
/// - ZERO `double` types (unsupported on Metal 2.4)
/// - Balanced braces and parentheses
/// - Expected sanitized kernel entry declaration
fn validateMsl(msl: []const u8, expected_entry: []const u8) !ValidatedMsl {
    var out: ValidatedMsl = .{};
    out.has_header = std.mem.indexOf(u8, msl, "#include <metal_stdlib>") != null;
    out.has_using_ns = std.mem.indexOf(u8, msl, "using namespace metal;") != null;
    try testing.expect(out.has_header);
    try testing.expect(out.has_using_ns);

    // Apple MSL strictly forbids `goto` anywhere in shader code.
    var line_it = std.mem.splitScalar(u8, msl, '\n');
    while (line_it.next()) |raw_line| {
        const line = std.mem.trim(u8, raw_line, " \t\r");
        if (std.mem.startsWith(u8, line, "//")) continue;
        if (containsWord(line, "goto")) {
            std.debug.print("MSL validator: forbidden 'goto' in line: {s}\n", .{line});
            return error.ForbiddenGoto;
        }
        if (containsWord(line, "double")) {
            std.debug.print("MSL validator: unsupported 'double' in line: {s}\n", .{line});
            return error.UnsupportedDouble;
        }
    }

    var entry_buf: [256]u8 = undefined;
    const entry_needle = try std.fmt.bufPrint(&entry_buf, "kernel void {s}(", .{expected_entry});
    out.has_kernel_entry = std.mem.indexOf(u8, msl, entry_needle) != null;
    try testing.expect(out.has_kernel_entry);
    // MSL §1.5.4 forbids naming a kernel entry function `main`.
    try testing.expect(std.mem.indexOf(u8, msl, "kernel void main(") == null);

    var brace_depth: i32 = 0;
    var paren_depth: i32 = 0;
    for (msl) |c| {
        switch (c) {
            '{' => brace_depth += 1,
            '}' => {
                brace_depth -= 1;
                try testing.expect(brace_depth >= 0);
            },
            '(' => paren_depth += 1,
            ')' => {
                paren_depth -= 1;
                try testing.expect(paren_depth >= 0);
            },
            else => {},
        }
    }
    try testing.expectEqual(@as(i32, 0), brace_depth);
    try testing.expectEqual(@as(i32, 0), paren_depth);

    out.has_switch_loop = std.mem.indexOf(u8, msl, "while (true)") != null and
        std.mem.indexOf(u8, msl, "switch (__bb)") != null;
    out.has_shared_decl = std.mem.indexOf(u8, msl, "alignas(") != null and
        std.mem.indexOf(u8, msl, "threadgroup uchar __zest_smem[") != null;

    var p: usize = 0;
    while (std.mem.indexOfPos(u8, msl, p, "threadgroup_barrier(")) |idx| {
        out.barrier_count += 1;
        p = idx + 1;
    }
    p = 0;
    while (std.mem.indexOfPos(u8, msl, p, "simdgroup_barrier(")) |idx| {
        out.simd_barrier_count += 1;
        p = idx + 1;
    }
    inline for (.{ "simd_sum(", "simd_min(", "simd_max(", "simd_broadcast_first(" }) |needle| {
        p = 0;
        while (std.mem.indexOfPos(u8, msl, p, needle)) |idx| {
            out.simd_op_count += 1;
            p = idx + 1;
        }
    }

    return out;
}

test "MSL: single-block integer arithmetic, shifts, mul_hi, bit ops, and no switch loop" {
    const gpa = testing.allocator;
    var f = Func.init("int_ops", gpu_target);
    defer f.deinit(gpa);

    const bb0 = try f.addBlock(gpa);
    const out_ptr = try f.appendInst(gpa, bb0, .gpu_push_const, .ptr, .{ .gpu_push_const = 0 });
    const a = try f.appendInst(gpa, bb0, .gpu_push_const, .i32, .{ .gpu_push_const = 8 });
    const b = try f.appendInst(gpa, bb0, .gpu_push_const, .i32, .{ .gpu_push_const = 12 });
    const a64 = try f.appendInst(gpa, bb0, .gpu_push_const, .i64, .{ .gpu_push_const = 16 });
    const b64 = try f.appendInst(gpa, bb0, .gpu_push_const, .i64, .{ .gpu_push_const = 24 });

    const s_add = try f.appendInst(gpa, bb0, .add, .i32, .{ .bin = .{ .a = a, .b = b } });
    const s_sub = try f.appendInst(gpa, bb0, .sub, .i32, .{ .bin = .{ .a = s_add, .b = b } });
    const s_mul = try f.appendInst(gpa, bb0, .mul, .i32, .{ .bin = .{ .a = s_sub, .b = a } });
    const s_mhu = try f.appendInst(gpa, bb0, .mul_hi_u, .i32, .{ .bin = .{ .a = s_mul, .b = b } });
    const s_mhs = try f.appendInst(gpa, bb0, .mul_hi_s, .i32, .{ .bin = .{ .a = s_mhu, .b = a } });
    const s_du = try f.appendInst(gpa, bb0, .div_u, .i32, .{ .bin = .{ .a = s_mhs, .b = b } });
    const s_ds = try f.appendInst(gpa, bb0, .div_s, .i32, .{ .bin = .{ .a = s_du, .b = a } });
    const s_ru = try f.appendInst(gpa, bb0, .rem_u, .i32, .{ .bin = .{ .a = s_ds, .b = b } });
    const s_rs = try f.appendInst(gpa, bb0, .rem_s, .i32, .{ .bin = .{ .a = s_ru, .b = a } });
    const s_shl = try f.appendInst(gpa, bb0, .shl, .i32, .{ .bin = .{ .a = s_rs, .b = b } });
    const s_lshr = try f.appendInst(gpa, bb0, .shr_u, .i32, .{ .bin = .{ .a = s_shl, .b = a } });
    const s_ashr = try f.appendInst(gpa, bb0, .shr_s, .i32, .{ .bin = .{ .a = s_lshr, .b = b } });
    const s_rl = try f.appendInst(gpa, bb0, .rotl, .i32, .{ .bin = .{ .a = s_ashr, .b = a } });
    const s_rr = try f.appendInst(gpa, bb0, .rotr, .i32, .{ .bin = .{ .a = s_rl, .b = b } });
    const s_clz = try f.appendInst(gpa, bb0, .clz, .i32, .{ .un = .{ .a = s_rr } });
    const s_ctz = try f.appendInst(gpa, bb0, .ctz, .i32, .{ .un = .{ .a = s_clz } });
    const s_pop = try f.appendInst(gpa, bb0, .popcnt, .i32, .{ .un = .{ .a = s_ctz } });
    const s_bsw = try f.appendInst(gpa, bb0, .bswap, .i32, .{ .un = .{ .a = s_pop } });
    const s_rev = try f.appendInst(gpa, bb0, .bit_reverse, .i32, .{ .un = .{ .a = s_bsw } });
    const s_neg = try f.appendInst(gpa, bb0, .neg, .i32, .{ .un = .{ .a = s_rev } });
    const s_not = try f.appendInst(gpa, bb0, .bit_not, .i32, .{ .un = .{ .a = s_neg } });
    const s_and = try f.appendInst(gpa, bb0, .bit_and, .i32, .{ .bin = .{ .a = s_not, .b = a } });
    const s_or = try f.appendInst(gpa, bb0, .bit_or, .i32, .{ .bin = .{ .a = s_and, .b = b } });
    const s_xor = try f.appendInst(gpa, bb0, .bit_xor, .i32, .{ .bin = .{ .a = s_or, .b = a } });

    const s_mhu64 = try f.appendInst(gpa, bb0, .mul_hi_u, .i64, .{ .bin = .{ .a = a64, .b = b64 } });
    const s_clz64 = try f.appendInst(gpa, bb0, .clz, .i64, .{ .un = .{ .a = s_mhu64 } });
    const s_ctz64 = try f.appendInst(gpa, bb0, .ctz, .i64, .{ .un = .{ .a = s_clz64 } });
    const s_pop64 = try f.appendInst(gpa, bb0, .popcnt, .i64, .{ .un = .{ .a = s_ctz64 } });
    const s_rev64 = try f.appendInst(gpa, bb0, .bit_reverse, .i64, .{ .un = .{ .a = s_pop64 } });
    const s_bsw64 = try f.appendInst(gpa, bb0, .bswap, .i64, .{ .un = .{ .a = s_rev64 } });
    const s_mix = try f.appendInst(gpa, bb0, .trunc, .i32, .{ .un = .{ .a = s_bsw64 } });
    const s_fin = try f.appendInst(gpa, bb0, .add, .i32, .{ .bin = .{ .a = s_xor, .b = s_mix } });

    _ = try f.appendInst(gpa, bb0, .store, .void, .{
        .store = .{ .ptr = out_ptr, .val = s_fin, .off = 0, .flags = MemFlags.fromAlign(4) },
    });
    _ = try f.addRet(gpa, bb0, &.{});
    try verify_mod.verify(gpa, &f);

    var stats = try emit_msl.emitMslWithStats(gpa, &f, .{
        .workgroup_size = .{ 64, 1, 1 },
        .push_const_size = 32,
        .entry_name = "int_ops",
    });
    defer stats.deinit(gpa);

    const v = try validateMsl(stats.msl, "int_ops");
    try testing.expect(!v.has_switch_loop);
    try testing.expect(std.mem.indexOf(u8, stats.msl, "metal::mulhi(") != null);
    try testing.expect(std.mem.indexOf(u8, stats.msl, "metal::clz(") != null);
    try testing.expect(std.mem.indexOf(u8, stats.msl, "metal::ctz(") != null);
    try testing.expect(std.mem.indexOf(u8, stats.msl, "metal::popcount(") != null);
    try testing.expect(std.mem.indexOf(u8, stats.msl, "metal::reverse_bits(") != null);
    try testing.expect(std.mem.indexOf(u8, stats.msl, "& 31u") != null);
}

test "MSL: float math, bitcast via as_type, fcmp NaN ordering, and select" {
    const gpa = testing.allocator;
    var f = Func.init("float_ops", gpu_target);
    defer f.deinit(gpa);

    const bb0 = try f.addBlock(gpa);
    const out_ptr = try f.appendInst(gpa, bb0, .gpu_push_const, .ptr, .{ .gpu_push_const = 0 });
    const x = try f.appendInst(gpa, bb0, .gpu_push_const, .f32, .{ .gpu_push_const = 8 });
    const y = try f.appendInst(gpa, bb0, .gpu_push_const, .f32, .{ .gpu_push_const = 12 });
    const c_half = try f.appendInst(gpa, bb0, .fconst, .f32, .{ .imm64 = @as(u32, @bitCast(@as(f32, 0.5))) });

    const r0 = try f.appendInst(gpa, bb0, .fadd, .f32, .{ .bin = .{ .a = x, .b = y } });
    const r1 = try f.appendInst(gpa, bb0, .fsub, .f32, .{ .bin = .{ .a = r0, .b = c_half } });
    const r2 = try f.appendInst(gpa, bb0, .fmul, .f32, .{ .bin = .{ .a = r1, .b = y } });
    const r3 = try f.appendInst(gpa, bb0, .fdiv, .f32, .{ .bin = .{ .a = r2, .b = x } });
    const r4 = try f.appendInst(gpa, bb0, .fma, .f32, .{ .fma = .{ .a = r3, .b = x, .c = y } });
    const r5 = try f.appendInst(gpa, bb0, .fmin, .f32, .{ .bin = .{ .a = r4, .b = y } });
    const r6 = try f.appendInst(gpa, bb0, .fmax, .f32, .{ .bin = .{ .a = r5, .b = x } });
    const r7 = try f.appendInst(gpa, bb0, .fneg, .f32, .{ .un = .{ .a = r6 } });
    const r8 = try f.appendInst(gpa, bb0, .fabs, .f32, .{ .un = .{ .a = r7 } });
    const r9 = try f.appendInst(gpa, bb0, .fsqrt, .f32, .{ .un = .{ .a = r8 } });
    const r10 = try f.appendInst(gpa, bb0, .fexp, .f32, .{ .un = .{ .a = r9 } });
    const r11 = try f.appendInst(gpa, bb0, .ffloor, .f32, .{ .un = .{ .a = r10 } });
    const r12 = try f.appendInst(gpa, bb0, .fceil, .f32, .{ .un = .{ .a = r11 } });
    const r13 = try f.appendInst(gpa, bb0, .ftrunc, .f32, .{ .un = .{ .a = r12 } });
    const r14 = try f.appendInst(gpa, bb0, .fround, .f32, .{ .un = .{ .a = r13 } });
    const r15 = try f.appendInst(gpa, bb0, .fround_even, .f32, .{ .un = .{ .a = r14 } });

    const bits = try f.appendInst(gpa, bb0, .bitcast, .i32, .{ .un = .{ .a = r15 } });
    const back = try f.appendInst(gpa, bb0, .bitcast, .f32, .{ .un = .{ .a = bits } });
    const c_ueq = try f.appendInst(gpa, bb0, .fcmp, .i1, .{ .fcmp = .{ .cond = .ueq, .a = x, .b = y } });
    const c_one = try f.appendInst(gpa, bb0, .fcmp, .i1, .{ .fcmp = .{ .cond = .one, .a = x, .b = y } });
    const c_ord = try f.appendInst(gpa, bb0, .fcmp, .i1, .{ .fcmp = .{ .cond = .ord, .a = x, .b = y } });
    const c_uno = try f.appendInst(gpa, bb0, .fcmp, .i1, .{ .fcmp = .{ .cond = .uno, .a = x, .b = y } });
    const c_any = try f.appendInst(gpa, bb0, .bit_or, .i1, .{ .bin = .{ .a = c_ueq, .b = c_one } });
    const c_all = try f.appendInst(gpa, bb0, .bit_and, .i1, .{ .bin = .{ .a = c_ord, .b = c_uno } });
    const c_fin = try f.appendInst(gpa, bb0, .bit_xor, .i1, .{ .bin = .{ .a = c_any, .b = c_all } });
    const picked = try f.appendInst(gpa, bb0, .select, .f32, .{ .select = .{ .cond = c_fin, .t = back, .f = y } });

    _ = try f.appendInst(gpa, bb0, .store, .void, .{
        .store = .{ .ptr = out_ptr, .val = picked, .off = 0, .flags = MemFlags.fromAlign(4) },
    });
    _ = try f.addRet(gpa, bb0, &.{});
    try verify_mod.verify(gpa, &f);

    const msl = try emit_msl.emitMsl(gpa, &f, .{
        .workgroup_size = .{ 64, 1, 1 },
        .push_const_size = 16,
        .entry_name = "float_ops",
    });
    defer gpa.free(msl);

    _ = try validateMsl(msl, "float_ops");
    try testing.expect(std.mem.indexOf(u8, msl, "as_type<float>(0x3F000000u)") != null);
    try testing.expect(std.mem.indexOf(u8, msl, "as_type<uint>(") != null);
    try testing.expect(std.mem.indexOf(u8, msl, "as_type<float>(") != null);
    try testing.expect(std.mem.indexOf(u8, msl, "metal::exp(") != null);
    try testing.expect(std.mem.indexOf(u8, msl, "metal::sqrt(") != null);
    try testing.expect(std.mem.indexOf(u8, msl, "metal::fma(") != null);
    try testing.expect(std.mem.indexOf(u8, msl, "metal::rint(") != null);
    try testing.expect(std.mem.indexOf(u8, msl, "metal::round(") != null);
}

test "MSL: cyclic parallel-copy phis and br_table emit switch loop without goto" {
    const gpa = testing.allocator;
    var f = Func.init("cyclic_phi", gpu_target);
    defer f.deinit(gpa);

    const bb0 = try f.addBlock(gpa);
    const bb_hdr = try f.addBlock(gpa);
    const bb_swap = try f.addBlock(gpa);
    const bb_alt = try f.addBlock(gpa);
    const bb_exit = try f.addBlock(gpa);
    const bb_sw_a = try f.addBlock(gpa);
    const bb_sw_b = try f.addBlock(gpa);
    const bb_sw_def = try f.addBlock(gpa);
    const bb_done = try f.addBlock(gpa);

    const out_ptr = try f.appendInst(gpa, bb0, .gpu_push_const, .ptr, .{ .gpu_push_const = 0 });
    const n = try f.appendInst(gpa, bb0, .gpu_push_const, .i32, .{ .gpu_push_const = 8 });
    const c0 = try f.addIconst(gpa, bb0, .i32, 0);
    const c1 = try f.addIconst(gpa, bb0, .i32, 1);
    const c10 = try f.addIconst(gpa, bb0, .i32, 10);
    const c20 = try f.addIconst(gpa, bb0, .i32, 20);
    _ = try f.addJmp(gpa, bb0, bb_hdr, &.{ c0, c10, c20 });

    const i = try f.addBlockParam(gpa, bb_hdr, .i32);
    const a = try f.addBlockParam(gpa, bb_hdr, .i32);
    const b = try f.addBlockParam(gpa, bb_hdr, .i32);
    const i_next = try f.appendInst(gpa, bb_hdr, .add, .i32, .{ .bin = .{ .a = i, .b = c1 } });
    const cond = try f.appendInst(gpa, bb_hdr, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = i, .b = n } });
    _ = try f.addBrIf(gpa, bb_hdr, cond, bb_swap, &.{}, bb_exit, &.{a});

    const is_even = try f.appendInst(gpa, bb_swap, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = i, .b = c0 } });
    _ = try f.addBrIf(gpa, bb_swap, is_even, bb_hdr, &.{ i_next, b, a }, bb_alt, &.{}); // cyclic swap!

    const sum = try f.appendInst(gpa, bb_alt, .add, .i32, .{ .bin = .{ .a = a, .b = b } });
    _ = try f.addJmp(gpa, bb_alt, bb_hdr, &.{ i_next, b, sum });

    const final_a = try f.addBlockParam(gpa, bb_exit, .i32);
    _ = try f.addBrTable(gpa, bb_exit, final_a, bb_sw_def, &.{final_a}, &.{
        .{ .lo = 0, .hi = 0, .target = bb_sw_a, .args = &.{final_a} },
        .{ .lo = 2, .hi = 5, .target = bb_sw_b, .args = &.{final_a} },
    });
    const va = try f.addBlockParam(gpa, bb_sw_a, .i32);
    const ra = try f.appendInst(gpa, bb_sw_a, .add, .i32, .{ .bin = .{ .a = va, .b = c10 } });
    _ = try f.addJmp(gpa, bb_sw_a, bb_done, &.{ra});
    const vb = try f.addBlockParam(gpa, bb_sw_b, .i32);
    const rb = try f.appendInst(gpa, bb_sw_b, .add, .i32, .{ .bin = .{ .a = vb, .b = c20 } });
    _ = try f.addJmp(gpa, bb_sw_b, bb_done, &.{rb});
    const vd = try f.addBlockParam(gpa, bb_sw_def, .i32);
    _ = try f.addJmp(gpa, bb_sw_def, bb_done, &.{vd});

    const out_val = try f.addBlockParam(gpa, bb_done, .i32);
    _ = try f.appendInst(gpa, bb_done, .store, .void, .{
        .store = .{ .ptr = out_ptr, .val = out_val, .off = 0, .flags = MemFlags.fromAlign(4) },
    });
    _ = try f.addRet(gpa, bb_done, &.{});
    try verify_mod.verify(gpa, &f);

    var stats = try emit_msl.emitMslWithStats(gpa, &f, .{
        .workgroup_size = .{ 64, 1, 1 },
        .push_const_size = 16,
        .entry_name = "cyclic_phi",
    });
    defer stats.deinit(gpa);

    const v = try validateMsl(stats.msl, "cyclic_phi");
    try testing.expect(v.has_switch_loop);
    try testing.expect(std.mem.indexOf(u8, stats.msl, "__phi_t") != null);
    try testing.expect(std.mem.indexOf(u8, stats.msl, ">= 2u") != null);
    try testing.expect(std.mem.indexOf(u8, stats.msl, "<= 5u") != null);
}

test "MSL: GPU builtins, shared memory, barrier, subgroup collectives, and atomics" {
    const gpa = testing.allocator;
    var f = Func.init("gpu_features", gpu_target);
    defer f.deinit(gpa);

    const slot = try f.addGpuSharedSlot(gpa, .{ .elem_ty = .f32, .len = 16, .alignment = 32 });
    const islot = try f.addGpuSharedSlot(gpa, .{ .elem_ty = .i32, .len = 4, .alignment = 4 });
    const bb0 = try f.addBlock(gpa);

    const out_ptr = try f.appendInst(gpa, bb0, .gpu_push_const, .ptr, .{ .gpu_push_const = 0 });
    const gid = try f.appendInst(gpa, bb0, .gpu_builtin, .i32, .{ .gpu_builtin = .global_id_x });
    const lid = try f.appendInst(gpa, bb0, .gpu_builtin, .i32, .{ .gpu_builtin = .local_id_x });
    const tgid = try f.appendInst(gpa, bb0, .gpu_builtin, .i32, .{ .gpu_builtin = .group_id_x });
    const tgsz = try f.appendInst(gpa, bb0, .gpu_builtin, .i32, .{ .gpu_builtin = .workgroup_size_x });
    const ntg = try f.appendInst(gpa, bb0, .gpu_builtin, .i32, .{ .gpu_builtin = .num_workgroups_x });
    const lane = try f.appendInst(gpa, bb0, .gpu_builtin, .i32, .{ .gpu_builtin = .subgroup_lane_id });
    const sg_sz = try f.appendInst(gpa, bb0, .gpu_builtin, .i32, .{ .gpu_builtin = .subgroup_size });
    const sg_id = try f.appendInst(gpa, bb0, .gpu_builtin, .i32, .{ .gpu_builtin = .subgroup_id });
    const n_sg = try f.appendInst(gpa, bb0, .gpu_builtin, .i32, .{ .gpu_builtin = .num_subgroups });

    const fv = try f.appendInst(gpa, bb0, .int_to_float_u, .f32, .{ .un = .{ .a = gid } });
    const ssum = try f.appendInst(gpa, bb0, .gpu_subgroup, .f32, .{ .gpu_subgroup = .{ .op = .fadd, .a = fv } });
    const smin = try f.appendInst(gpa, bb0, .gpu_subgroup, .f32, .{ .gpu_subgroup = .{ .op = .fmin, .a = ssum } });
    const smax = try f.appendInst(gpa, bb0, .gpu_subgroup, .f32, .{ .gpu_subgroup = .{ .op = .fmax, .a = smin } });
    const bcast = try f.appendInst(gpa, bb0, .gpu_subgroup, .f32, .{ .gpu_subgroup = .{ .op = .broadcast_first, .a = smax } });

    const sptr = try f.appendInst(gpa, bb0, .gpu_shared_ptr, .ptr, .{ .slot_off = .{ .slot = slot, .off = 0 } });
    _ = try f.appendInst(gpa, bb0, .store, .void, .{
        .store = .{ .ptr = sptr, .val = bcast, .off = 0, .flags = .{ .align_log2 = 2, .addr_space = .shared } },
    });
    _ = try f.appendInst(gpa, bb0, .gpu_barrier, .void, .{ .gpu_barrier = .workgroup });
    _ = try f.appendInst(gpa, bb0, .gpu_barrier, .void, .{ .gpu_barrier = .subgroup });
    const reloaded = try f.appendInst(gpa, bb0, .load, .f32, .{
        .load = .{ .ptr = sptr, .off = 0, .flags = .{ .align_log2 = 2, .addr_space = .shared, .is_volatile = true } },
    });

    const isptr = try f.appendInst(gpa, bb0, .gpu_shared_ptr, .ptr, .{ .slot_off = .{ .slot = islot, .off = 0 } });
    const c1 = try f.addIconst(gpa, bb0, .i32, 1);
    const old0 = try f.appendInst(gpa, bb0, .gpu_atomic, .i32, .{
        .gpu_atomic = .{ .op = .add, .flags = .{ .align_log2 = 2, .addr_space = .shared }, .ptr = isptr, .val = c1 },
    });
    const old1 = try f.appendInst(gpa, bb0, .gpu_atomic, .i32, .{
        .gpu_atomic = .{ .op = .min, .flags = .{ .align_log2 = 2, .addr_space = .global }, .ptr = out_ptr, .val = old0 },
    });
    const old2 = try f.appendInst(gpa, bb0, .gpu_atomic, .i32, .{
        .gpu_atomic = .{ .op = .max, .flags = .{ .align_log2 = 2, .addr_space = .global }, .ptr = out_ptr, .val = old1 },
    });
    const old3 = try f.appendInst(gpa, bb0, .gpu_atomic, .i32, .{
        .gpu_atomic = .{ .op = .xchg, .flags = .{ .align_log2 = 2, .addr_space = .global }, .ptr = out_ptr, .val = old2 },
    });

    const m0 = try f.appendInst(gpa, bb0, .add, .i32, .{ .bin = .{ .a = lid, .b = tgid } });
    const m1 = try f.appendInst(gpa, bb0, .add, .i32, .{ .bin = .{ .a = tgsz, .b = ntg } });
    const m2 = try f.appendInst(gpa, bb0, .add, .i32, .{ .bin = .{ .a = lane, .b = sg_sz } });
    const m3 = try f.appendInst(gpa, bb0, .add, .i32, .{ .bin = .{ .a = sg_id, .b = n_sg } });
    const m4 = try f.appendInst(gpa, bb0, .add, .i32, .{ .bin = .{ .a = m0, .b = m1 } });
    const m5 = try f.appendInst(gpa, bb0, .add, .i32, .{ .bin = .{ .a = m2, .b = m3 } });
    const m6 = try f.appendInst(gpa, bb0, .add, .i32, .{ .bin = .{ .a = m4, .b = m5 } });
    const m7 = try f.appendInst(gpa, bb0, .add, .i32, .{ .bin = .{ .a = m6, .b = old3 } });
    const rf = try f.appendInst(gpa, bb0, .float_to_int_u, .i32, .{ .un = .{ .a = reloaded } });
    const fin = try f.appendInst(gpa, bb0, .add, .i32, .{ .bin = .{ .a = m7, .b = rf } });
    _ = try f.appendInst(gpa, bb0, .store, .void, .{
        .store = .{ .ptr = out_ptr, .val = fin, .off = -4, .flags = MemFlags.fromAlign(4) },
    });
    _ = try f.addRet(gpa, bb0, &.{});
    try verify_mod.verify(gpa, &f);

    var stats = try emit_msl.emitMslWithStats(gpa, &f, .{
        .workgroup_size = .{ 64, 1, 1 },
        .push_const_size = 8,
        .entry_name = "gpu_features",
    });
    defer stats.deinit(gpa);

    const v = try validateMsl(stats.msl, "gpu_features");
    try testing.expect(v.has_shared_decl);
    try testing.expectEqual(@as(u32, 1), v.barrier_count);
    try testing.expectEqual(@as(u32, 1), v.simd_barrier_count);
    try testing.expectEqual(@as(u32, 4), v.simd_op_count);
    try testing.expect(stats.has_barrier);
    try testing.expect(stats.has_simd_ops);
    try testing.expect(stats.shared_bytes >= 64);
    try testing.expect(std.mem.indexOf(u8, stats.msl, "alignas(32) threadgroup uchar __zest_smem[") != null);
    try testing.expect(std.mem.indexOf(u8, stats.msl, "atomic_fetch_add_explicit(") != null);
    try testing.expect(std.mem.indexOf(u8, stats.msl, "atomic_fetch_min_explicit(") != null);
    try testing.expect(std.mem.indexOf(u8, stats.msl, "atomic_fetch_max_explicit(") != null);
    try testing.expect(std.mem.indexOf(u8, stats.msl, "atomic_exchange_explicit(") != null);
    try testing.expect(std.mem.indexOf(u8, stats.msl, "[[threads_per_simdgroup]]") != null);
    try testing.expect(std.mem.indexOf(u8, stats.msl, "__zest_sgsz") != null);
    try testing.expect(std.mem.indexOf(u8, stats.msl, "volatile float*") != null);
}

test "MSL: CPU-style atomic_rmw and atomic_cmpxchg on i32 emit MSL atomics" {
    const gpa = testing.allocator;
    var f = Func.init("rmw_ops", gpu_target);
    defer f.deinit(gpa);

    const bb0 = try f.addBlock(gpa);
    const p = try f.appendInst(gpa, bb0, .gpu_push_const, .ptr, .{ .gpu_push_const = 0 });
    const v = try f.appendInst(gpa, bb0, .gpu_push_const, .i32, .{ .gpu_push_const = 8 });
    const flags: MemFlags = .{ .align_log2 = 2, .addr_space = .global, .is_atomic = true };

    const r0 = try f.appendInst(gpa, bb0, .atomic_rmw, .i32, .{ .atomic_rmw = .{ .op = .add, .flags = flags, .ptr = p, .val = v } });
    const r1 = try f.appendInst(gpa, bb0, .atomic_rmw, .i32, .{ .atomic_rmw = .{ .op = .sub, .flags = flags, .ptr = p, .val = r0 } });
    const r2 = try f.appendInst(gpa, bb0, .atomic_rmw, .i32, .{ .atomic_rmw = .{ .op = .bit_and, .flags = flags, .ptr = p, .val = r1 } });
    const r3 = try f.appendInst(gpa, bb0, .atomic_rmw, .i32, .{ .atomic_rmw = .{ .op = .bit_or, .flags = flags, .ptr = p, .val = r2 } });
    const r4 = try f.appendInst(gpa, bb0, .atomic_rmw, .i32, .{ .atomic_rmw = .{ .op = .bit_xor, .flags = flags, .ptr = p, .val = r3 } });
    const r5 = try f.appendInst(gpa, bb0, .atomic_cmpxchg, .i32, .{ .atomic_cmpxchg = .{ .is_weak = true, .flags = flags, .ptr = p, .expected = r4, .new_val = v } });
    const r6 = try f.appendInst(gpa, bb0, .atomic_cmpxchg, .i32, .{ .atomic_cmpxchg = .{ .is_weak = false, .flags = flags, .ptr = p, .expected = r5, .new_val = v } });
    _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = p, .val = r6, .off = 0, .flags = MemFlags.fromAlign(4) } });
    _ = try f.addRet(gpa, bb0, &.{});
    try verify_mod.verify(gpa, &f);

    const msl = try emit_msl.emitMsl(gpa, &f, .{
        .workgroup_size = .{ 32, 1, 1 },
        .push_const_size = 16,
        .entry_name = "rmw_ops",
    });
    defer gpa.free(msl);

    _ = try validateMsl(msl, "rmw_ops");
    try testing.expect(std.mem.indexOf(u8, msl, "atomic_fetch_sub_explicit(") != null);
    try testing.expect(std.mem.indexOf(u8, msl, "atomic_fetch_and_explicit(") != null);
    try testing.expect(std.mem.indexOf(u8, msl, "atomic_fetch_or_explicit(") != null);
    try testing.expect(std.mem.indexOf(u8, msl, "atomic_fetch_xor_explicit(") != null);
    // Both weak and strong CAS must loop on spurious weak failures until success or value mismatch.
    var loop_count: usize = 0;
    var sp: usize = 0;
    while (std.mem.indexOfPos(u8, msl, sp, "while (!atomic_compare_exchange_weak_explicit(")) |idx| {
        loop_count += 1;
        sp = idx + 1;
    }
    try testing.expectEqual(@as(usize, 2), loop_count);
}

test "MSL: fail-closed validation (ident sanitize, wg bounds, smem, float atomics, f64, push const)" {
    const gpa = testing.allocator;

    // 1. Entry identifier sanitization ($/invalid chars, leading digit, keyword)
    {
        var f = Func.init("sanitized", gpu_target);
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        _ = try f.addRet(gpa, bb0, &.{});
        const msl1 = try emit_msl.emitMsl(gpa, &f, .{
            .workgroup_size = .{ 64, 1, 1 },
            .push_const_size = 0,
            .entry_name = "my$bad-kernel.1",
        });
        defer gpa.free(msl1);
        _ = try validateMsl(msl1, "my_bad_kernel_1");

        const msl2 = try emit_msl.emitMsl(gpa, &f, .{
            .workgroup_size = .{ 64, 1, 1 },
            .push_const_size = 0,
            .entry_name = "9start",
        });
        defer gpa.free(msl2);
        _ = try validateMsl(msl2, "_k_9start");

        const msl3 = try emit_msl.emitMsl(gpa, &f, .{
            .workgroup_size = .{ 64, 1, 1 },
            .push_const_size = 0,
            .entry_name = "kernel",
        });
        defer gpa.free(msl3);
        _ = try validateMsl(msl3, "kernel_k");

        const msl4 = try emit_msl.emitMsl(gpa, &f, .{
            .workgroup_size = .{ 64, 1, 1 },
            .push_const_size = 0,
            .entry_name = "main",
        });
        defer gpa.free(msl4);
        _ = try validateMsl(msl4, "main_k");

        const msl5 = try emit_msl.emitMsl(gpa, &f, .{
            .workgroup_size = .{ 64, 1, 1 },
            .push_const_size = 0,
            .entry_name = "signed",
        });
        defer gpa.free(msl5);
        _ = try validateMsl(msl5, "signed_k");

        const msl6 = try emit_msl.emitMsl(gpa, &f, .{
            .workgroup_size = .{ 64, 1, 1 },
            .push_const_size = 0,
            .entry_name = "__zest_mulhi_u64",
        });
        defer gpa.free(msl6);
        _ = try validateMsl(msl6, "k___zest_mulhi_u64");

        try testing.expectError(error.Unsupported, emit_msl.emitMsl(gpa, &f, .{
            .workgroup_size = .{ 64, 1, 1 },
            .push_const_size = 0,
            .entry_name = "",
        }));
    }

    // 2. Workgroup size overflow / bounds rejection
    {
        var f = Func.init("wg_bad", gpu_target);
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        _ = try f.addRet(gpa, bb0, &.{});
        try testing.expectError(error.Unsupported, emit_msl.emitMsl(gpa, &f, .{
            .workgroup_size = .{ 0, 1, 1 },
            .push_const_size = 0,
        }));
        try testing.expectError(error.Unsupported, emit_msl.emitMsl(gpa, &f, .{
            .workgroup_size = .{ 1025, 1, 1 },
            .push_const_size = 0,
        }));
        try testing.expectError(error.Unsupported, emit_msl.emitMsl(gpa, &f, .{
            .workgroup_size = .{ 64, 64, 1 },
            .push_const_size = 0,
        }));
        try testing.expectError(error.Unsupported, emit_msl.emitMsl(gpa, &f, .{
            .workgroup_size = .{ std.math.maxInt(u32), std.math.maxInt(u32), 2 },
            .push_const_size = 0,
        }));
    }

    // 3. Shared memory > 32768 and non-power-of-two alignment rejected
    {
        var f = Func.init("smem_big", gpu_target);
        defer f.deinit(gpa);
        _ = try f.addGpuSharedSlot(gpa, .{ .elem_ty = .f32, .len = 8193, .alignment = 16 });
        const bb0 = try f.addBlock(gpa);
        _ = try f.addRet(gpa, bb0, &.{});
        try testing.expectError(error.Unsupported, emit_msl.emitMsl(gpa, &f, .{
            .workgroup_size = .{ 64, 1, 1 },
            .push_const_size = 0,
        }));
    }
    {
        var f = Func.init("smem_bad_align", gpu_target);
        defer f.deinit(gpa);
        try f.gpu_shared_slots.append(gpa, .{ .elem_ty = .f32, .len = 16, .alignment = 3 });
        const bb0 = try f.addBlock(gpa);
        _ = try f.addRet(gpa, bb0, &.{});
        try testing.expectError(error.Unsupported, emit_msl.emitMsl(gpa, &f, .{
            .workgroup_size = .{ 64, 1, 1 },
            .push_const_size = 0,
        }));
    }

    // 4. Float atomics fail closed
    {
        var f = Func.init("float_atomic", gpu_target);
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const p = try f.appendInst(gpa, bb0, .gpu_push_const, .ptr, .{ .gpu_push_const = 0 });
        const v = try f.appendInst(gpa, bb0, .fconst, .f32, .{ .imm64 = 0x3f800000 });
        _ = try f.appendInst(gpa, bb0, .gpu_atomic, .f32, .{
            .gpu_atomic = .{ .op = .add, .flags = .{ .align_log2 = 2, .addr_space = .global }, .ptr = p, .val = v },
        });
        _ = try f.addRet(gpa, bb0, &.{});
        try testing.expectError(error.Unsupported, emit_msl.emitMsl(gpa, &f, .{
            .workgroup_size = .{ 64, 1, 1 },
            .push_const_size = 8,
        }));
    }
    {
        var f = Func.init("i64_atomic", gpu_target);
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const p = try f.appendInst(gpa, bb0, .gpu_push_const, .ptr, .{ .gpu_push_const = 0 });
        const v = try f.addIconst(gpa, bb0, .i64, 1);
        _ = try f.appendInst(gpa, bb0, .gpu_atomic, .i64, .{
            .gpu_atomic = .{ .op = .add, .flags = .{ .align_log2 = 3, .addr_space = .global }, .ptr = p, .val = v },
        });
        _ = try f.addRet(gpa, bb0, &.{});
        try verify_mod.verify(gpa, &f);
        try testing.expectError(error.Unsupported, emit_msl.emitMsl(gpa, &f, .{
            .workgroup_size = .{ 64, 1, 1 },
            .push_const_size = 8,
        }));
    }

    // 5. f64 / double fails closed
    {
        var f = Func.init("f64_bad", gpu_target);
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        _ = try f.appendInst(gpa, bb0, .fconst, .f64, .{ .imm64 = 0 });
        _ = try f.addRet(gpa, bb0, &.{});
        try testing.expectError(error.Unsupported, emit_msl.emitMsl(gpa, &f, .{
            .workgroup_size = .{ 64, 1, 1 },
            .push_const_size = 0,
        }));
    }

    // 6. Push constant out of bounds rejected
    {
        var f = Func.init("pc_oob", gpu_target);
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        _ = try f.appendInst(gpa, bb0, .gpu_push_const, .ptr, .{ .gpu_push_const = 4 });
        _ = try f.addRet(gpa, bb0, &.{});
        try testing.expectError(error.InvalidPushConstantOffset, emit_msl.emitMsl(gpa, &f, .{
            .workgroup_size = .{ 64, 1, 1 },
            .push_const_size = 8,
        }));
    }

    // 7. ptr_to_int on shared pointer rejected
    {
        var f = Func.init("shared_p2i", gpu_target);
        defer f.deinit(gpa);
        const slot = try f.addGpuSharedSlot(gpa, .{ .elem_ty = .i32, .len = 4, .alignment = 4 });
        const bb0 = try f.addBlock(gpa);
        const sp = try f.appendInst(gpa, bb0, .gpu_shared_ptr, .ptr, .{ .slot_off = .{ .slot = slot, .off = 0 } });
        _ = try f.appendInst(gpa, bb0, .ptr_to_int, .i64, .{ .un = .{ .a = sp } });
        _ = try f.addRet(gpa, bb0, &.{});
        try testing.expectError(error.Unsupported, emit_msl.emitMsl(gpa, &f, .{
            .workgroup_size = .{ 64, 1, 1 },
            .push_const_size = 0,
        }));
    }

    // 8. 4-byte-aligned 64-bit push constant reassembly
    {
        var f = Func.init("pc_unaligned64", gpu_target);
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const p = try f.appendInst(gpa, bb0, .gpu_push_const, .ptr, .{ .gpu_push_const = 4 });
        const c1 = try f.addIconst(gpa, bb0, .i32, 1);
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = p, .val = c1, .off = 0, .flags = MemFlags.fromAlign(4) } });
        _ = try f.addRet(gpa, bb0, &.{});
        const msl = try emit_msl.emitMsl(gpa, &f, .{
            .workgroup_size = .{ 64, 1, 1 },
            .push_const_size = 16,
            .entry_name = "pc_unaligned64",
        });
        defer gpa.free(msl);
        _ = try validateMsl(msl, "pc_unaligned64");
        try testing.expect(std.mem.indexOf(u8, msl, "<< 32u") != null);
    }

    // 9. Divergent workgroup barrier fails closed via gpu_uniformity
    {
        var f = Func.init("div_barrier", gpu_target);
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const bb_then = try f.addBlock(gpa);
        const bb_else = try f.addBlock(gpa);
        const tid = try f.appendInst(gpa, bb0, .gpu_builtin, .i32, .{ .gpu_builtin = .local_id_x });
        const c0 = try f.addIconst(gpa, bb0, .i32, 0);
        const cond = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = tid, .b = c0 } });
        _ = try f.addBrIf(gpa, bb0, cond, bb_then, &.{}, bb_else, &.{});
        _ = try f.appendInst(gpa, bb_then, .gpu_barrier, .void, .{ .gpu_barrier = .workgroup });
        _ = try f.addRet(gpa, bb_then, &.{});
        _ = try f.addRet(gpa, bb_else, &.{});
        try testing.expectError(error.DivergentWorkgroupBarrier, emit_msl.emitMsl(gpa, &f, .{
            .workgroup_size = .{ 64, 1, 1 },
            .push_const_size = 0,
        }));
    }
}

test "MSL R1 regressions: entry params, self-loop, provenance holes, signed ptr icmp, subgroup/bitcast/dead ops" {
    const gpa = testing.allocator;

    // Finding 3: single-block self-loop must NOT use straight-line mode (must emit switch loop).
    {
        var f = Func.init("self_loop", gpu_target);
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const cond = try f.appendInst(gpa, bb0, .gpu_push_const, .i1, .{ .gpu_push_const = 0 });
        _ = try f.addBrIf(gpa, bb0, cond, bb0, &.{}, bb0, &.{});
        var stats = try emit_msl.emitMslWithStats(gpa, &f, .{
            .workgroup_size = .{ 64, 1, 1 },
            .push_const_size = 4,
            .entry_name = "self_loop",
            .check_uniformity = false,
        });
        defer stats.deinit(gpa);
        const v = try validateMsl(stats.msl, "self_loop");
        try testing.expect(v.has_switch_loop);
    }

    // Finding 4: entry block with parameters must fail closed.
    {
        var f = Func.init("entry_params", gpu_target);
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        _ = try f.addBlockParam(gpa, bb0, .i32);
        _ = try f.addRet(gpa, bb0, &.{});
        try testing.expectError(error.Unsupported, emit_msl.emitMsl(gpa, &f, .{
            .workgroup_size = .{ 64, 1, 1 },
            .push_const_size = 0,
        }));
    }

    // Finding 5a: zero-length shared slot and gpu_shared_ptr offset past shared.total_bytes.
    {
        var f = Func.init("smem_zero", gpu_target);
        defer f.deinit(gpa);
        try f.gpu_shared_slots.append(gpa, .{ .elem_ty = .f32, .len = 0, .alignment = 4 });
        const bb0 = try f.addBlock(gpa);
        _ = try f.addRet(gpa, bb0, &.{});
        try testing.expectError(error.Unsupported, emit_msl.emitMsl(gpa, &f, .{
            .workgroup_size = .{ 64, 1, 1 },
            .push_const_size = 0,
        }));
    }
    {
        var f = Func.init("smem_off_oob", gpu_target);
        defer f.deinit(gpa);
        const slot = try f.addGpuSharedSlot(gpa, .{ .elem_ty = .i32, .len = 4, .alignment = 4 });
        const bb0 = try f.addBlock(gpa);
        _ = try f.appendInst(gpa, bb0, .gpu_shared_ptr, .ptr, .{ .slot_off = .{ .slot = slot, .off = 64 } });
        _ = try f.addRet(gpa, bb0, &.{});
        try testing.expectError(error.Unsupported, emit_msl.emitMsl(gpa, &f, .{
            .workgroup_size = .{ 64, 1, 1 },
            .push_const_size = 0,
        }));
    }

    // Finding 5b: address-space mismatch checks on load/store/gpu_atomic.
    {
        // .shared flag on global pointer
        var f = Func.init("as_sh_on_gl", gpu_target);
        defer f.deinit(gpa);
        _ = try f.addGpuSharedSlot(gpa, .{ .elem_ty = .i32, .len = 4, .alignment = 4 });
        const bb0 = try f.addBlock(gpa);
        const gp = try f.appendInst(gpa, bb0, .gpu_push_const, .ptr, .{ .gpu_push_const = 0 });
        _ = try f.appendInst(gpa, bb0, .load, .i32, .{ .load = .{ .ptr = gp, .off = 0, .flags = .{ .align_log2 = 2, .addr_space = .shared } } });
        _ = try f.addRet(gpa, bb0, &.{});
        try testing.expectError(error.Unsupported, emit_msl.emitMsl(gpa, &f, .{ .workgroup_size = .{ 64, 1, 1 }, .push_const_size = 8 }));
    }
    {
        // .global flag on shared pointer
        var f = Func.init("as_gl_on_sh", gpu_target);
        defer f.deinit(gpa);
        const slot = try f.addGpuSharedSlot(gpa, .{ .elem_ty = .i32, .len = 4, .alignment = 4 });
        const bb0 = try f.addBlock(gpa);
        const sp = try f.appendInst(gpa, bb0, .gpu_shared_ptr, .ptr, .{ .slot_off = .{ .slot = slot, .off = 0 } });
        const c1 = try f.addIconst(gpa, bb0, .i32, 1);
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = sp, .val = c1, .off = 0, .flags = .{ .align_log2 = 2, .addr_space = .global } } });
        _ = try f.addRet(gpa, bb0, &.{});
        try testing.expectError(error.Unsupported, emit_msl.emitMsl(gpa, &f, .{ .workgroup_size = .{ 64, 1, 1 }, .push_const_size = 0 }));
    }
    {
        // .push_constant / .private addr_space rejected
        var f = Func.init("as_private", gpu_target);
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const gp = try f.appendInst(gpa, bb0, .gpu_push_const, .ptr, .{ .gpu_push_const = 0 });
        _ = try f.appendInst(gpa, bb0, .load, .i32, .{ .load = .{ .ptr = gp, .off = 0, .flags = .{ .align_log2 = 2, .addr_space = .private } } });
        _ = try f.addRet(gpa, bb0, &.{});
        try testing.expectError(error.Unsupported, emit_msl.emitMsl(gpa, &f, .{ .workgroup_size = .{ 64, 1, 1 }, .push_const_size = 8 }));
    }
    {
        // .shared flag on atomic when shared.total_bytes == 0
        var f = Func.init("as_sh_atomic_empty", gpu_target);
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const gp = try f.appendInst(gpa, bb0, .gpu_push_const, .ptr, .{ .gpu_push_const = 0 });
        const c1 = try f.addIconst(gpa, bb0, .i32, 1);
        _ = try f.appendInst(gpa, bb0, .gpu_atomic, .i32, .{ .gpu_atomic = .{ .op = .add, .flags = .{ .align_log2 = 2, .addr_space = .shared }, .ptr = gp, .val = c1 } });
        _ = try f.addRet(gpa, bb0, &.{});
        try testing.expectError(error.Unsupported, emit_msl.emitMsl(gpa, &f, .{ .workgroup_size = .{ 64, 1, 1 }, .push_const_size = 8 }));
    }
    // `is_wg_uniform` atomics only allow `.add` on `.i32` global pointers.
    {
        var f = Func.init("atomic_wg_uniform_reject_op", gpu_target);
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const gp = try f.appendInst(gpa, bb0, .gpu_push_const, .ptr, .{ .gpu_push_const = 0 });
        const c1 = try f.addIconst(gpa, bb0, .i32, 1);
        _ = try f.appendInst(gpa, bb0, .gpu_atomic, .i32, .{ .gpu_atomic = .{ .op = .min, .flags = .{ .align_log2 = 2, .addr_space = .global, .is_atomic = true, .is_wg_uniform = true }, .ptr = gp, .val = c1 } });
        _ = try f.addRet(gpa, bb0, &.{});
        try testing.expectError(error.Unsupported, emit_msl.emitMsl(gpa, &f, .{ .workgroup_size = .{ 64, 1, 1 }, .push_const_size = 8 }));
    }
    {
        var f = Func.init("atomic_wg_uniform_reject_i64", gpu_target);
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const gp = try f.appendInst(gpa, bb0, .gpu_push_const, .ptr, .{ .gpu_push_const = 0 });
        const c1 = try f.addIconst(gpa, bb0, .i64, 1);
        _ = try f.appendInst(gpa, bb0, .gpu_atomic, .i64, .{ .gpu_atomic = .{ .op = .add, .flags = .{ .align_log2 = 3, .addr_space = .global, .is_atomic = true, .is_wg_uniform = true }, .ptr = gp, .val = c1 } });
        _ = try f.addRet(gpa, bb0, &.{});
        try testing.expectError(error.Unsupported, emit_msl.emitMsl(gpa, &f, .{ .workgroup_size = .{ 64, 1, 1 }, .push_const_size = 8 }));
    }
    {
        var f = Func.init("atomic_wg_uniform_reject_shared", gpu_target);
        defer f.deinit(gpa);
        const slot = try f.addGpuSharedSlot(gpa, .{ .elem_ty = .i32, .len = 4, .alignment = 4 });
        const bb0 = try f.addBlock(gpa);
        const sp = try f.appendInst(gpa, bb0, .gpu_shared_ptr, .ptr, .{ .slot_off = .{ .slot = slot, .off = 0 } });
        const c1 = try f.addIconst(gpa, bb0, .i32, 1);
        _ = try f.appendInst(gpa, bb0, .gpu_atomic, .i32, .{ .gpu_atomic = .{ .op = .add, .flags = .{ .align_log2 = 2, .addr_space = .shared, .is_atomic = true, .is_wg_uniform = true }, .ptr = sp, .val = c1 } });
        _ = try f.addRet(gpa, bb0, &.{});
        try testing.expectError(error.Unsupported, emit_msl.emitMsl(gpa, &f, .{ .workgroup_size = .{ 64, 1, 1 }, .push_const_size = 0 }));
    }

    // Finding 5c: storing a shared pointer value fails closed.
    {
        var f = Func.init("store_sh_ptr", gpu_target);
        defer f.deinit(gpa);
        const slot = try f.addGpuSharedSlot(gpa, .{ .elem_ty = .i32, .len = 4, .alignment = 4 });
        const bb0 = try f.addBlock(gpa);
        const gp = try f.appendInst(gpa, bb0, .gpu_push_const, .ptr, .{ .gpu_push_const = 0 });
        const sp = try f.appendInst(gpa, bb0, .gpu_shared_ptr, .ptr, .{ .slot_off = .{ .slot = slot, .off = 0 } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = gp, .val = sp, .off = 0, .flags = MemFlags.fromAlign(8) } });
        _ = try f.addRet(gpa, bb0, &.{});
        try testing.expectError(error.Unsupported, emit_msl.emitMsl(gpa, &f, .{ .workgroup_size = .{ 64, 1, 1 }, .push_const_size = 8 }));
    }

    // Finding 5d: comparing shared vs global pointer via icmp fails closed.
    {
        var f = Func.init("cmp_sh_gl", gpu_target);
        defer f.deinit(gpa);
        const slot = try f.addGpuSharedSlot(gpa, .{ .elem_ty = .i32, .len = 4, .alignment = 4 });
        const bb0 = try f.addBlock(gpa);
        const gp = try f.appendInst(gpa, bb0, .gpu_push_const, .ptr, .{ .gpu_push_const = 0 });
        const sp = try f.appendInst(gpa, bb0, .gpu_shared_ptr, .ptr, .{ .slot_off = .{ .slot = slot, .off = 0 } });
        const cmp = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = gp, .b = sp } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = gp, .val = cmp, .off = 0, .flags = MemFlags.fromAlign(1) } });
        _ = try f.addRet(gpa, bb0, &.{});
        try testing.expectError(error.Unsupported, emit_msl.emitMsl(gpa, &f, .{ .workgroup_size = .{ 64, 1, 1 }, .push_const_size = 8 }));
    }

    // Mixed global/shared provenance through select and block params fails closed.
    {
        var f = Func.init("mixed_select", gpu_target);
        defer f.deinit(gpa);
        const slot = try f.addGpuSharedSlot(gpa, .{ .elem_ty = .i32, .len = 4, .alignment = 4 });
        const bb0 = try f.addBlock(gpa);
        const c = try f.appendInst(gpa, bb0, .gpu_push_const, .i1, .{ .gpu_push_const = 0 });
        const gp = try f.appendInst(gpa, bb0, .gpu_push_const, .ptr, .{ .gpu_push_const = 8 });
        const sp = try f.appendInst(gpa, bb0, .gpu_shared_ptr, .ptr, .{ .slot_off = .{ .slot = slot, .off = 0 } });
        _ = try f.appendInst(gpa, bb0, .select, .ptr, .{ .select = .{ .cond = c, .t = gp, .f = sp } });
        _ = try f.addRet(gpa, bb0, &.{});
        try testing.expectError(error.Unsupported, emit_msl.emitMsl(gpa, &f, .{ .workgroup_size = .{ 64, 1, 1 }, .push_const_size = 16 }));
    }
    {
        var f = Func.init("mixed_phi", gpu_target);
        defer f.deinit(gpa);
        const slot = try f.addGpuSharedSlot(gpa, .{ .elem_ty = .i32, .len = 4, .alignment = 4 });
        const bb0 = try f.addBlock(gpa);
        const bb_merge = try f.addBlock(gpa);
        const c = try f.appendInst(gpa, bb0, .gpu_push_const, .i1, .{ .gpu_push_const = 0 });
        const gp = try f.appendInst(gpa, bb0, .gpu_push_const, .ptr, .{ .gpu_push_const = 8 });
        const sp = try f.appendInst(gpa, bb0, .gpu_shared_ptr, .ptr, .{ .slot_off = .{ .slot = slot, .off = 0 } });
        _ = try f.addBrIf(gpa, bb0, c, bb_merge, &.{gp}, bb_merge, &.{sp});
        _ = try f.addBlockParam(gpa, bb_merge, .ptr);
        _ = try f.addRet(gpa, bb_merge, &.{});
        try testing.expectError(error.Unsupported, emit_msl.emitMsl(gpa, &f, .{ .workgroup_size = .{ 64, 1, 1 }, .push_const_size = 16 }));
    }

    // Finding 6: signed icmp on .ptr must succeed without panic and emit static_cast<long>.
    {
        var f = Func.init("ptr_signed_icmp", gpu_target);
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const p0 = try f.appendInst(gpa, bb0, .gpu_push_const, .ptr, .{ .gpu_push_const = 0 });
        const p1 = try f.appendInst(gpa, bb0, .gpu_push_const, .ptr, .{ .gpu_push_const = 8 });
        const cmp = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .slt, .a = p0, .b = p1 } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = p0, .val = cmp, .off = 0, .flags = MemFlags.fromAlign(1) } });
        _ = try f.addRet(gpa, bb0, &.{});
        const msl = try emit_msl.emitMsl(gpa, &f, .{ .workgroup_size = .{ 64, 1, 1 }, .push_const_size = 16, .entry_name = "ptr_signed_icmp" });
        defer gpa.free(msl);
        _ = try validateMsl(msl, "ptr_signed_icmp");
        try testing.expect(std.mem.indexOf(u8, msl, "static_cast<long>(") != null);
    }

    // Finding 8: invalid bitcast pairs, subgroup op/type mismatches, and dead unsupported opcodes.
    {
        var f = Func.init("bad_bitcast_pair", gpu_target);
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const x = try f.addIconst(gpa, bb0, .i32, 1);
        const bc = try f.appendInst(gpa, bb0, .bitcast, .i32, .{ .un = .{ .a = x } });
        const p = try f.appendInst(gpa, bb0, .gpu_push_const, .ptr, .{ .gpu_push_const = 0 });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = p, .val = bc, .off = 0, .flags = MemFlags.fromAlign(4) } });
        _ = try f.addRet(gpa, bb0, &.{});
        try testing.expectError(error.Unsupported, emit_msl.emitMsl(gpa, &f, .{ .workgroup_size = .{ 64, 1, 1 }, .push_const_size = 8 }));
    }
    {
        var f = Func.init("bad_bitcast_64", gpu_target);
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const x = try f.addIconst(gpa, bb0, .i64, 1);
        const bc = try f.appendInst(gpa, bb0, .bitcast, .ptr, .{ .un = .{ .a = x } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = bc, .val = x, .off = 0, .flags = MemFlags.fromAlign(8) } });
        _ = try f.addRet(gpa, bb0, &.{});
        try testing.expectError(error.Unsupported, emit_msl.emitMsl(gpa, &f, .{ .workgroup_size = .{ 64, 1, 1 }, .push_const_size = 0 }));
    }
    {
        var f = Func.init("bad_sg_fadd_int", gpu_target);
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const x = try f.addIconst(gpa, bb0, .i32, 1);
        _ = try f.appendInst(gpa, bb0, .gpu_subgroup, .i32, .{ .gpu_subgroup = .{ .op = .fadd, .a = x } });
        _ = try f.addRet(gpa, bb0, &.{});
        try testing.expectError(error.Unsupported, emit_msl.emitMsl(gpa, &f, .{ .workgroup_size = .{ 64, 1, 1 }, .push_const_size = 0 }));
    }
    {
        var f = Func.init("bad_sg_iadd_f32", gpu_target);
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const x = try f.appendInst(gpa, bb0, .fconst, .f32, .{ .imm64 = 0x3f800000 });
        _ = try f.appendInst(gpa, bb0, .gpu_subgroup, .f32, .{ .gpu_subgroup = .{ .op = .iadd, .a = x } });
        _ = try f.addRet(gpa, bb0, &.{});
        try testing.expectError(error.Unsupported, emit_msl.emitMsl(gpa, &f, .{ .workgroup_size = .{ 64, 1, 1 }, .push_const_size = 0 }));
    }
    inline for (.{ ir.Opcode.stack_addr, ir.Opcode.sym_addr, ir.Opcode.tls_addr, ir.Opcode.arg_addr, ir.Opcode.ret_addr }) |bad_op| {
        var f = Func.init("dead_bad_op", gpu_target);
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        _ = try f.appendInst(gpa, bb0, bad_op, .ptr, .{ .none = {} });
        _ = try f.addRet(gpa, bb0, &.{});
        try testing.expectError(error.Unsupported, emit_msl.emitMsl(gpa, &f, .{ .workgroup_size = .{ 64, 1, 1 }, .push_const_size = 0 }));
    }
}

test "MSL R1 regressions: unaligned load/store byte reassembly, volatile fail-closed, narrow i8/i16/i1 ops" {
    const gpa = testing.allocator;

    // Finding 9a: unaligned non-volatile load/store uses byte-wise uchar reassembly/decomposition.
    {
        var f = Func.init("unaligned_mem", gpu_target);
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const p = try f.appendInst(gpa, bb0, .gpu_push_const, .ptr, .{ .gpu_push_const = 0 });
        const v32 = try f.appendInst(gpa, bb0, .load, .i32, .{ .load = .{ .ptr = p, .off = 1, .flags = .{ .align_log2 = 0, .addr_space = .global } } });
        const v64 = try f.appendInst(gpa, bb0, .load, .i64, .{ .load = .{ .ptr = p, .off = 5, .flags = .{ .align_log2 = 0, .addr_space = .global } } });
        const vf = try f.appendInst(gpa, bb0, .load, .f32, .{ .load = .{ .ptr = p, .off = 13, .flags = .{ .align_log2 = 0, .addr_space = .global } } });
        const v16 = try f.appendInst(gpa, bb0, .load, .i16, .{ .load = .{ .ptr = p, .off = 17, .flags = .{ .align_log2 = 0, .addr_space = .global } } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = p, .val = v32, .off = 21, .flags = .{ .align_log2 = 0, .addr_space = .global } } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = p, .val = v64, .off = 25, .flags = .{ .align_log2 = 0, .addr_space = .global } } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = p, .val = vf, .off = 33, .flags = .{ .align_log2 = 0, .addr_space = .global } } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = p, .val = v16, .off = 37, .flags = .{ .align_log2 = 0, .addr_space = .global } } });
        _ = try f.addRet(gpa, bb0, &.{});
        try verify_mod.verify(gpa, &f);

        const msl = try emit_msl.emitMsl(gpa, &f, .{ .workgroup_size = .{ 64, 1, 1 }, .push_const_size = 8, .entry_name = "unaligned_mem" });
        defer gpa.free(msl);
        _ = try validateMsl(msl, "unaligned_mem");
        // Must NOT cast to misaligned `device uint*` / `device ulong*` / `device float*` / `device ushort*`.
        try testing.expect(std.mem.indexOf(u8, msl, "reinterpret_cast<device const uint*>") == null);
        try testing.expect(std.mem.indexOf(u8, msl, "reinterpret_cast<device uint*>") == null);
        try testing.expect(std.mem.indexOf(u8, msl, "reinterpret_cast<device const ulong*>") == null);
        try testing.expect(std.mem.indexOf(u8, msl, "reinterpret_cast<device const float*>") == null);
        try testing.expect(std.mem.indexOf(u8, msl, "reinterpret_cast<device const ushort*>") == null);
        try testing.expect(std.mem.indexOf(u8, msl, "reinterpret_cast<device const uchar*>") != null);
        try testing.expect(std.mem.indexOf(u8, msl, "reinterpret_cast<device uchar*>") != null);
    }
    // Unaligned volatile load/store must fail closed.
    {
        var f = Func.init("unaligned_vol_load", gpu_target);
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const p = try f.appendInst(gpa, bb0, .gpu_push_const, .ptr, .{ .gpu_push_const = 0 });
        _ = try f.appendInst(gpa, bb0, .load, .i32, .{ .load = .{ .ptr = p, .off = 0, .flags = .{ .align_log2 = 0, .is_volatile = true, .addr_space = .global } } });
        _ = try f.addRet(gpa, bb0, &.{});
        try testing.expectError(error.Unsupported, emit_msl.emitMsl(gpa, &f, .{ .workgroup_size = .{ 64, 1, 1 }, .push_const_size = 8 }));
    }
    {
        var f = Func.init("unaligned_vol_store", gpu_target);
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const p = try f.appendInst(gpa, bb0, .gpu_push_const, .ptr, .{ .gpu_push_const = 0 });
        const c1 = try f.addIconst(gpa, bb0, .i32, 1);
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = p, .val = c1, .off = 0, .flags = .{ .align_log2 = 0, .is_volatile = true, .addr_space = .global } } });
        _ = try f.addRet(gpa, bb0, &.{});
        try testing.expectError(error.Unsupported, emit_msl.emitMsl(gpa, &f, .{ .workgroup_size = .{ 64, 1, 1 }, .push_const_size = 8 }));
    }

    // Finding 9b: comprehensive i8 / i16 / i1 coverage.
    {
        var f = Func.init("narrow_ops", gpu_target);
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const p = try f.appendInst(gpa, bb0, .gpu_push_const, .ptr, .{ .gpu_push_const = 0 });
        const a8 = try f.appendInst(gpa, bb0, .load, .i8, .{ .load = .{ .ptr = p, .off = 0, .flags = MemFlags.fromAlign(1) } });
        const b8 = try f.appendInst(gpa, bb0, .load, .i8, .{ .load = .{ .ptr = p, .off = 1, .flags = MemFlags.fromAlign(1) } });
        const a16 = try f.appendInst(gpa, bb0, .load, .i16, .{ .load = .{ .ptr = p, .off = 2, .flags = MemFlags.fromAlign(2) } });
        const b16 = try f.appendInst(gpa, bb0, .load, .i16, .{ .load = .{ .ptr = p, .off = 4, .flags = MemFlags.fromAlign(2) } });

        const x8_0 = try f.appendInst(gpa, bb0, .add, .i8, .{ .bin = .{ .a = a8, .b = b8 } });
        const x8_1 = try f.appendInst(gpa, bb0, .shl, .i8, .{ .bin = .{ .a = x8_0, .b = b8 } });
        const x8_2 = try f.appendInst(gpa, bb0, .shr_s, .i8, .{ .bin = .{ .a = x8_1, .b = b8 } });
        const x8_3 = try f.appendInst(gpa, bb0, .mul_hi_s, .i8, .{ .bin = .{ .a = x8_2, .b = b8 } });
        const x8_4 = try f.appendInst(gpa, bb0, .div_s, .i8, .{ .bin = .{ .a = x8_3, .b = b8 } });
        const x8_5 = try f.appendInst(gpa, bb0, .rem_s, .i8, .{ .bin = .{ .a = x8_4, .b = b8 } });
        const x8_6 = try f.appendInst(gpa, bb0, .clz, .i8, .{ .un = .{ .a = x8_5 } });
        const x8_7 = try f.appendInst(gpa, bb0, .ctz, .i8, .{ .un = .{ .a = x8_6 } });
        const x8_8 = try f.appendInst(gpa, bb0, .popcnt, .i8, .{ .un = .{ .a = x8_7 } });
        const x8_9 = try f.appendInst(gpa, bb0, .bswap, .i8, .{ .un = .{ .a = x8_8 } });
        const x8_10 = try f.appendInst(gpa, bb0, .bit_reverse, .i8, .{ .un = .{ .a = x8_9 } });
        const x8_11 = try f.appendInst(gpa, bb0, .gpu_subgroup, .i8, .{ .gpu_subgroup = .{ .op = .iadd, .a = x8_10 } });
        const x8_12 = try f.appendInst(gpa, bb0, .gpu_subgroup, .i8, .{ .gpu_subgroup = .{ .op = .smax, .a = x8_11 } });
        const x8_13 = try f.appendInst(gpa, bb0, .gpu_subgroup, .i8, .{ .gpu_subgroup = .{ .op = .umax, .a = x8_12 } });
        const x8_16 = try f.appendInst(gpa, bb0, .sext, .i16, .{ .un = .{ .a = x8_13 } });
        const x8_16z = try f.appendInst(gpa, bb0, .zext, .i16, .{ .un = .{ .a = x8_13 } });

        const x16_0 = try f.appendInst(gpa, bb0, .add, .i16, .{ .bin = .{ .a = x8_16, .b = a16 } });
        const x16_1 = try f.appendInst(gpa, bb0, .mul_hi_u, .i16, .{ .bin = .{ .a = x16_0, .b = b16 } });
        const x16_2 = try f.appendInst(gpa, bb0, .bswap, .i16, .{ .un = .{ .a = x16_1 } });
        const x16_3 = try f.appendInst(gpa, bb0, .add, .i16, .{ .bin = .{ .a = x16_2, .b = x8_16z } });
        const c8 = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .slt, .a = a8, .b = b8 } });
        const c16 = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = a16, .b = b16 } });
        const c_xor = try f.appendInst(gpa, bb0, .add, .i1, .{ .bin = .{ .a = c8, .b = c16 } });
        const c_tr = try f.appendInst(gpa, bb0, .trunc, .i1, .{ .un = .{ .a = x16_3 } });
        const c_fin = try f.appendInst(gpa, bb0, .mul, .i1, .{ .bin = .{ .a = c_xor, .b = c_tr } });
        const x16_tr = try f.appendInst(gpa, bb0, .trunc, .i8, .{ .un = .{ .a = x16_3 } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = p, .val = x16_tr, .off = 6, .flags = MemFlags.fromAlign(1) } });
        _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = p, .val = c_fin, .off = 7, .flags = MemFlags.fromAlign(1) } });
        _ = try f.addRet(gpa, bb0, &.{});
        try verify_mod.verify(gpa, &f);

        const msl = try emit_msl.emitMsl(gpa, &f, .{ .workgroup_size = .{ 64, 1, 1 }, .push_const_size = 8, .entry_name = "narrow_ops" });
        defer gpa.free(msl);
        _ = try validateMsl(msl, "narrow_ops");
        try testing.expect(std.mem.indexOf(u8, msl, "& 0xffu") != null);
        try testing.expect(std.mem.indexOf(u8, msl, "& 0xffffu") != null);
    }
}

/// Resolves `ZEST_BIN` or local build output binary, skipping cleanly when absent.
fn resolveZestBinMsl(gpa: std.mem.Allocator, io: std.Io) ![]u8 {
    const cwd = std.Io.Dir.cwd();
    var env_map = try testing.environ.createMap(gpa);
    defer env_map.deinit();

    if (env_map.get("ZEST_BIN")) |override| {
        if (override.len > 0) {
            cwd.access(io, override, .{}) catch return error.SkipZigTest;
            return try gpa.dupe(u8, override);
        }
    }
    const candidates = [_][]const u8{
        "./zest-out/bin/zest",
        "./zig-out/bin/zest",
    };
    for (candidates) |cand| {
        cwd.access(io, cand, .{}) catch continue;
        return try gpa.dupe(u8, cand);
    }
    return error.SkipZigTest;
}

/// Portable C++20 `metal_stdlib` compatibility header implementing real IEEE-754
/// binary16 conversions, `simdgroup_half8x8`/`simdgroup_float8x8`, and race-free
/// multi-threaded `threadgroup_barrier`/`simdgroup_barrier` via `std::barrier<>`.
const metal_cpp20_stub =
    \\#pragma once
    \\#include <algorithm>
    \\#include <atomic>
    \\#include <barrier>
    \\#include <bit>
    \\#include <cmath>
    \\#include <cstdint>
    \\#include <cstring>
    \\#include <thread>
    \\#include <vector>
    \\using zest_host_thread = std::thread;
    \\
    \\#define kernel
    \\#define device
    \\#define constant const
    \\#define thread
    \\#define threadgroup
    \\
    \\namespace metal {
    \\using uchar = uint8_t;
    \\using ushort = uint16_t;
    \\using uint = uint32_t;
    \\using ulong = uint64_t;
    \\
    \\struct uint3 { uint x, y, z; };
    \\
    \\struct half {
    \\    uint16_t bits = 0;
    \\    constexpr half() = default;
    \\    explicit constexpr half(uint16_t b) : bits(b) {}
    \\    explicit operator float() const noexcept {
    \\        uint32_t s = static_cast<uint32_t>(bits & 0x8000u) << 16u;
    \\        uint32_t e = (bits >> 10u) & 0x1fu;
    \\        uint32_t m = bits & 0x03ffu;
    \\        uint32_t out = 0;
    \\        if (e == 0u) {
    \\            if (m == 0u) { out = s; }
    \\            else {
    \\                int exp = -14;
    \\                while ((m & 0x0400u) == 0u) { m <<= 1u; exp--; }
    \\                m &= 0x03ffu;
    \\                out = s | (static_cast<uint32_t>(exp + 127) << 23u) | (m << 13u);
    \\            }
    \\        } else if (e == 31u) {
    \\            out = s | 0x7f800000u | (m << 13u);
    \\        } else {
    \\            out = s | ((e + 112u) << 23u) | (m << 13u);
    \\        }
    \\        return std::bit_cast<float>(out);
    \\    }
    \\};
    \\static_assert(sizeof(half) == 2);
    \\
    \\struct half2 {
    \\    half x, y;
    \\};
    \\static_assert(sizeof(half2) == 4);
    \\
    \\inline half float_to_half_rn(float f) noexcept {
    \\    uint32_t x = std::bit_cast<uint32_t>(f);
    \\    uint32_t sign = (x >> 16u) & 0x8000u;
    \\    int exp = static_cast<int>((x >> 23u) & 0xffu) - 127 + 15;
    \\    uint32_t mant = x & 0x7fffffu;
    \\    if (exp <= 0) {
    \\        if (exp < -10) return half(static_cast<uint16_t>(sign));
    \\        mant |= 0x800000u;
    \\        uint32_t shift = static_cast<uint32_t>(14 - exp);
    \\        uint32_t h_m = mant >> shift;
    \\        uint32_t rem = mant & ((1u << shift) - 1u);
    \\        uint32_t halfway = 1u << (shift - 1u);
    \\        if (rem > halfway || (rem == halfway && (h_m & 1u) != 0u)) h_m++;
    \\        return half(static_cast<uint16_t>(sign | h_m));
    \\    }
    \\    if (exp >= 31) {
    \\        if (((x >> 23u) & 0xffu) == 0xffu && mant != 0u) return half(static_cast<uint16_t>(sign | 0x7e00u));
    \\        return half(static_cast<uint16_t>(sign | 0x7c00u));
    \\    }
    \\    uint32_t h_m = mant >> 13u;
    \\    uint32_t rem = mant & 0x1fffu;
    \\    if (rem > 0x1000u || (rem == 0x1000u && (h_m & 1u) != 0u)) {
    \\        h_m++;
    \\        if (h_m == 0x400u) { h_m = 0u; exp++; if (exp >= 31) return half(static_cast<uint16_t>(sign | 0x7c00u)); }
    \\    }
    \\    return half(static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10u) | h_m));
    \\}
    \\
    \\inline half2 fma(half2 a, half2 b, half2 c) noexcept {
    \\    return half2{
    \\        float_to_half_rn(std::fma(static_cast<float>(a.x), static_cast<float>(b.x), static_cast<float>(c.x))),
    \\        float_to_half_rn(std::fma(static_cast<float>(a.y), static_cast<float>(b.y), static_cast<float>(c.y))),
    \\    };
    \\}
    \\
    \\using atomic_uint = std::atomic<uint>;
    \\inline constexpr std::memory_order memory_order_relaxed = std::memory_order_relaxed;
    \\inline uint atomic_fetch_add_explicit(atomic_uint* p, uint v, std::memory_order mo) noexcept {
    \\    return p->fetch_add(v, mo);
    \\}
    \\
    \\template <typename To, typename From>
    \\inline To as_type(From v) noexcept { return std::bit_cast<To>(v); }
    \\
    \\namespace mem_flags {
    \\inline constexpr uint mem_device = 1u;
    \\inline constexpr uint mem_threadgroup = 2u;
    \\}
    \\
    \\inline std::barrier<>* g_tg_bar = nullptr;
    \\inline std::vector<std::barrier<>*>* g_sg_bars = nullptr;
    \\inline thread_local uint g_sg_id = 0;
    \\inline thread_local uint g_lane_id = 0;
    \\
    \\inline void threadgroup_barrier(uint) { if (g_tg_bar) g_tg_bar->arrive_and_wait(); }
    \\inline void simdgroup_barrier(uint) { if (g_sg_bars) (*g_sg_bars)[g_sg_id]->arrive_and_wait(); }
    \\
    \\struct simdgroup_half8x8 { half m[8][8]{}; };
    \\struct simdgroup_float8x8 { float m[8][8]{}; };
    \\
    \\inline void simdgroup_load(simdgroup_half8x8& dst, const half* src, uint stride) {
    \\    for (uint r = 0; r < 8; ++r)
    \\        for (uint c = 0; c < 8; ++c)
    \\            dst.m[r][c] = src[r * stride + c];
    \\}
    \\inline void simdgroup_load(simdgroup_float8x8& dst, const float* src, uint stride) {
    \\    for (uint r = 0; r < 8; ++r)
    \\        for (uint c = 0; c < 8; ++c)
    \\            dst.m[r][c] = src[r * stride + c];
    \\}
    \\inline void simdgroup_store(const simdgroup_float8x8& src, float* dst, uint stride) {
    \\    if (g_lane_id == 0u) {
    \\        for (uint r = 0; r < 8; ++r)
    \\            for (uint c = 0; c < 8; ++c)
    \\                dst[r * stride + c] = src.m[r][c];
    \\    }
    \\}
    \\inline void simdgroup_multiply_accumulate(
    \\    simdgroup_float8x8& d,
    \\    const simdgroup_half8x8& a,
    \\    const simdgroup_half8x8& b,
    \\    const simdgroup_float8x8& c
    \\) {
    \\    simdgroup_float8x8 out{};
    \\    for (uint r = 0; r < 8; ++r) {
    \\        for (uint n = 0; n < 8; ++n) {
    \\            float acc = c.m[r][n];
    \\            for (uint k = 0; k < 8; ++k)
    \\                acc += static_cast<float>(a.m[r][k]) * static_cast<float>(b.m[k][n]);
    \\            out.m[r][n] = acc;
    \\        }
    \\    }
    \\    d = out;
    \\}
    \\inline uint clz(uint x) { return x ? static_cast<uint>(__builtin_clz(x)) : 32u; }
    \\inline uint ctz(uint x) { return x ? static_cast<uint>(__builtin_ctz(x)) : 32u; }
    \\inline uint popcount(uint x) { return static_cast<uint>(__builtin_popcount(x)); }
    \\} // namespace metal
    \\
;

/// Writes `metal_stdlib` + `driver_cpp` into `tmp`, compiles with `clang++-17 -std=c++20 -Wall -Wextra -Werror`,
/// and executes the resulting binary, verifying exit code `0`.
fn compileAndRunMslCpp20(
    gpa: std.mem.Allocator,
    io: std.Io,
    dir_path: []const u8,
    msl_src: []const u8,
    driver_src: []const u8,
) !void {
    const stub_path = try std.fs.path.join(gpa, &.{ dir_path, "metal_stdlib" });
    defer gpa.free(stub_path);
    const shader_path = try std.fs.path.join(gpa, &.{ dir_path, "shader.inc" });
    defer gpa.free(shader_path);
    const driver_path = try std.fs.path.join(gpa, &.{ dir_path, "driver.cpp" });
    defer gpa.free(driver_path);
    const exe_path = try std.fs.path.join(gpa, &.{ dir_path, "driver_bin" });
    defer gpa.free(exe_path);

    const cwd = std.Io.Dir.cwd();
    // Make kernel-local `threadgroup` arrays `static` strictly in the C++20 host copy so
    // multiple `std::thread`s share one threadgroup memory bank while keeping emitted MSL pure.
    const tmp1 = try std.mem.replaceOwned(u8, gpa, msl_src, "    alignas(16) threadgroup uchar __zest_smem[", "    alignas(16) static uchar __zest_smem[");
    defer gpa.free(tmp1);
    const tmp2 = try std.mem.replaceOwned(u8, gpa, tmp1, "    threadgroup half _zest_mma_", "    static half _zest_mma_");
    defer gpa.free(tmp2);
    const tmp3 = try std.mem.replaceOwned(u8, gpa, tmp2, "    threadgroup float _zest_mma_", "    static float _zest_mma_");
    defer gpa.free(tmp3);
    const host_msl = try std.mem.replaceOwned(u8, gpa, tmp3, "    threadgroup uint __zest_wg_atomic_slot;", "    static uint __zest_wg_atomic_slot;");
    defer gpa.free(host_msl);

    try cwd.writeFile(io, .{ .sub_path = stub_path, .data = metal_cpp20_stub });
    try cwd.writeFile(io, .{ .sub_path = shader_path, .data = host_msl });
    try cwd.writeFile(io, .{ .sub_path = driver_path, .data = driver_src });

    const inc_flag = try std.fmt.allocPrint(gpa, "-I{s}", .{dir_path});
    defer gpa.free(inc_flag);

    const cc = std.process.run(gpa, io, .{
        .argv = &.{
            "clang++-17",
            "-std=c++20",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-Wno-unknown-attributes",
            "-pthread",
            inc_flag,
            driver_path,
            "-o",
            exe_path,
        },
        .stdout_limit = .limited(256 * 1024),
        .stderr_limit = .limited(256 * 1024),
    }) catch return error.SkipZigTest;
    defer gpa.free(cc.stdout);
    defer gpa.free(cc.stderr);
    switch (cc.term) {
        .exited => |code| if (code != 0) {
            std.debug.print("clang++-17 failed (code={d}):\n{s}\n", .{ code, cc.stderr });
            return error.MslCppCompileFailed;
        },
        else => return error.MslCppCompileFailed,
    }

    const run = try std.process.run(gpa, io, .{
        .argv = &.{exe_path},
        .stdout_limit = .limited(256 * 1024),
        .stderr_limit = .limited(256 * 1024),
    });
    defer gpa.free(run.stdout);
    defer gpa.free(run.stderr);
    switch (run.term) {
        .exited => |code| if (code != 0) {
            std.debug.print("MSL host sim failed (code={d}):\nstdout: {s}\nstderr: {s}\n", .{ code, run.stdout, run.stderr });
            return error.MslHostSimFailed;
        },
        else => return error.MslHostSimFailed,
    }
}

test "MSL: gpu_mma + gpu_mma_extract + f16_to_f32 lower to simdgroup_multiply_accumulate with exact parity" {
    const gpa = testing.allocator;
    const io = testing.io;
    var f = Func.init("mma_msl_unit", gpu_target);
    defer f.deinit(gpa);

    const bb0 = try f.addBlock(gpa);
    const a_ptr = try f.appendInst(gpa, bb0, .gpu_push_const, .ptr, .{ .gpu_push_const = 0 });
    const b_ptr = try f.appendInst(gpa, bb0, .gpu_push_const, .ptr, .{ .gpu_push_const = 8 });
    const c_ptr = try f.appendInst(gpa, bb0, .gpu_push_const, .ptr, .{ .gpu_push_const = 16 });
    const h_bits = try f.appendInst(gpa, bb0, .gpu_push_const, .i32, .{ .gpu_push_const = 24 });
    const lane = try f.appendInst(gpa, bb0, .gpu_builtin, .i32, .{ .gpu_builtin = .subgroup_lane_id });
    const sgid = try f.appendInst(gpa, bb0, .gpu_builtin, .i32, .{ .gpu_builtin = .subgroup_id });
    const c4 = try f.addIconst(gpa, bb0, .i32, 4);
    const c16 = try f.addIconst(gpa, bb0, .i32, 16);
    const c32 = try f.addIconst(gpa, bb0, .i32, 32);
    const c64 = try f.addIconst(gpa, bb0, .i32, 64);
    const c128 = try f.addIconst(gpa, bb0, .i32, 128);
    const z0 = try f.addFconst(gpa, bb0, .f32, 0);

    // Each simdgroup reads its own 16x16 A (offset sg*1024 B) and 16x8 B (offset sg*512 B).
    const sg_a_off = try f.appendInst(gpa, bb0, .mul, .i32, .{ .bin = .{ .a = sgid, .b = try f.addIconst(gpa, bb0, .i32, 512) } });
    const sg_b_off = try f.appendInst(gpa, bb0, .mul, .i32, .{ .bin = .{ .a = sgid, .b = try f.addIconst(gpa, bb0, .i32, 256) } });
    const sg_c_off = try f.appendInst(gpa, bb0, .mul, .i32, .{ .bin = .{ .a = sgid, .b = try f.addIconst(gpa, bb0, .i32, 512) } });
    const lane_b = try f.appendInst(gpa, bb0, .mul, .i32, .{ .bin = .{ .a = lane, .b = c4 } });
    const a_off64 = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = try f.appendInst(gpa, bb0, .add, .i32, .{ .bin = .{ .a = sg_a_off, .b = lane_b } }) } });
    const b_off64 = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = try f.appendInst(gpa, bb0, .add, .i32, .{ .bin = .{ .a = sg_b_off, .b = lane_b } }) } });
    const c_off64 = try f.appendInst(gpa, bb0, .zext, .i64, .{ .un = .{ .a = try f.appendInst(gpa, bb0, .add, .i32, .{ .bin = .{ .a = sg_c_off, .b = lane_b } }) } });
    const a_base = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = a_ptr, .b = a_off64 } });
    const b_base = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = b_ptr, .b = b_off64 } });
    const c_base = try f.appendInst(gpa, bb0, .ptr_add, .ptr, .{ .bin = .{ .a = c_ptr, .b = c_off64 } });

    const a0 = try f.appendInst(gpa, bb0, .load, .i32, .{ .load = .{ .ptr = a_base, .off = 0, .flags = MemFlags.fromAlign(4) } });
    const a1 = try f.appendInst(gpa, bb0, .load, .i32, .{ .load = .{ .ptr = a_base, .off = 128, .flags = MemFlags.fromAlign(4) } });
    const a2 = try f.appendInst(gpa, bb0, .load, .i32, .{ .load = .{ .ptr = a_base, .off = 256, .flags = MemFlags.fromAlign(4) } });
    const a3 = try f.appendInst(gpa, bb0, .load, .i32, .{ .load = .{ .ptr = a_base, .off = 384, .flags = MemFlags.fromAlign(4) } });
    const b0 = try f.appendInst(gpa, bb0, .load, .i32, .{ .load = .{ .ptr = b_base, .off = 0, .flags = MemFlags.fromAlign(4) } });
    const b1 = try f.appendInst(gpa, bb0, .load, .i32, .{ .load = .{ .ptr = b_base, .off = 128, .flags = MemFlags.fromAlign(4) } });
    _ = c16;
    _ = c32;
    _ = c64;
    _ = c128;

    const h_f32 = try f.appendInst(gpa, bb0, .f16_to_f32, .f32, .{ .un = .{ .a = h_bits } });
    const args = try f.addInstList(gpa, &.{ a0, a1, a2, a3, b0, b1, h_f32, z0, z0, z0 });
    const tok = try f.appendInst(gpa, bb0, .gpu_mma, .i64, .{ .gpu_mma = .{ .kind = .m16n8k16_f16_f32, .args = args } });
    const d0 = try f.appendInst(gpa, bb0, .gpu_mma_extract, .f32, .{ .gpu_mma_extract = .{ .mma = tok, .lane = 0 } });
    const d1 = try f.appendInst(gpa, bb0, .gpu_mma_extract, .f32, .{ .gpu_mma_extract = .{ .mma = tok, .lane = 1 } });
    const d2 = try f.appendInst(gpa, bb0, .gpu_mma_extract, .f32, .{ .gpu_mma_extract = .{ .mma = tok, .lane = 2 } });
    const d3 = try f.appendInst(gpa, bb0, .gpu_mma_extract, .f32, .{ .gpu_mma_extract = .{ .mma = tok, .lane = 3 } });

    _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = c_base, .val = d0, .off = 0, .flags = MemFlags.fromAlign(4) } });
    _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = c_base, .val = d1, .off = 128, .flags = MemFlags.fromAlign(4) } });
    _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = c_base, .val = d2, .off = 256, .flags = MemFlags.fromAlign(4) } });
    _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = c_base, .val = d3, .off = 384, .flags = MemFlags.fromAlign(4) } });
    _ = try f.addRet(gpa, bb0, &.{});
    try verify_mod.verify(gpa, &f);

    // Reject non-32-divisible workgroup_size cleanly.
    try testing.expectError(error.Unsupported, emit_msl.emitMsl(gpa, &f, .{
        .workgroup_size = .{ 16, 1, 1 },
        .push_const_size = 28,
        .entry_name = "mma_msl_unit",
    }));

    var stats = try emit_msl.emitMslWithStats(gpa, &f, .{
        .workgroup_size = .{ 64, 1, 1 },
        .push_const_size = 28,
        .entry_name = "mma_msl_unit",
    });
    defer stats.deinit(gpa);
    const msl = stats.msl;
    _ = try validateMsl(msl, "mma_msl_unit");
    // EmitStats.shared_bytes must include per-simdgroup MMA staging (2 * 1280 B = 2560 B).
    try testing.expectEqual(@as(u32, 2 * 1280), stats.shared_bytes);
    try testing.expect(std.mem.indexOf(u8, msl, "metal::simdgroup_multiply_accumulate(") != null);
    try testing.expect(std.mem.indexOf(u8, msl, "as_type<half>(static_cast<ushort>(") != null);
    // Assert WAR barrier exists between `simdgroup_load(d_b, ...)` and `simdgroup_store(d_t, ...)`.
    const load_db_pos = std.mem.indexOf(u8, msl, "metal::simdgroup_load(d_b, smem_d + 64u, 8u);") orelse return error.MissingLoadDb;
    const store_dt_pos = std.mem.indexOfPos(u8, msl, load_db_pos, "metal::simdgroup_store(d_t, smem_d + 0u, 8u);") orelse return error.MissingStoreDt;
    try testing.expect(std.mem.indexOf(u8, msl[load_db_pos..store_dt_pos], "metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);") != null);

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var dir_buf: [512]u8 = undefined;
    const dir_path = try std.fmt.bufPrint(&dir_buf, "{s}/{s}", .{ testing.TmpDir.parent_dir_path, tmp.sub_path });

    const driver =
        \\#include "shader.inc"
        \\#include <cstdio>
        \\#include <cstdlib>
        \\static uint16_t f32_to_f16(float x) {
        \\    uint32_t f = std::bit_cast<uint32_t>(x);
        \\    uint32_t s = (f >> 16u) & 0x8000u;
        \\    int32_t e = static_cast<int32_t>((f >> 23u) & 0xffu) - 127 + 15;
        \\    uint32_t m = f & 0x007fffffu;
        \\    if (e <= 0) return static_cast<uint16_t>(s);
        \\    if (e >= 31) return static_cast<uint16_t>(s | 0x7c00u);
        \\    return static_cast<uint16_t>(s | (static_cast<uint32_t>(e) << 10u) | (m >> 13u));
        \\}
        \\static float h2f(uint16_t h) { return static_cast<float>(metal::half(h)); }
        \\int main() {
        \\    constexpr uint32_t SG = 2;
        \\    std::vector<uint32_t> a(SG * 128), b(SG * 64);
        \\    std::vector<float> c(SG * 128, 0.0f);
        \\    uint16_t A[SG][16][16], B[SG][16][8];
        \\    for (uint32_t s = 0; s < SG; ++s) {
        \\        for (uint32_t r = 0; r < 16; ++r)
        \\            for (uint32_t k = 0; k < 16; ++k)
        \\                A[s][r][k] = f32_to_f16(((int)(s*7 + r*3 + k) % 9 - 4) * 0.25f);
        \\        for (uint32_t k = 0; k < 16; ++k)
        \\            for (uint32_t n = 0; n < 8; ++n)
        \\                B[s][k][n] = f32_to_f16(((int)(s*5 + k*2 + n*3) % 7 - 3) * 0.25f);
        \\        for (uint32_t l = 0; l < 32; ++l) {
        \\            uint32_t g = l >> 2u, t = l & 3u, kl = t << 1u, kh = kl + 8u;
        \\            a[s*128 + l]      = uint32_t(A[s][g][kl])     | (uint32_t(A[s][g][kl+1]) << 16u);
        \\            a[s*128 + 32 + l] = uint32_t(A[s][g+8][kl])   | (uint32_t(A[s][g+8][kl+1]) << 16u);
        \\            a[s*128 + 64 + l] = uint32_t(A[s][g][kh])     | (uint32_t(A[s][g][kh+1]) << 16u);
        \\            a[s*128 + 96 + l] = uint32_t(A[s][g+8][kh])   | (uint32_t(A[s][g+8][kh+1]) << 16u);
        \\            b[s*64 + l]       = uint32_t(B[s][kl][g])     | (uint32_t(B[s][kl+1][g]) << 16u);
        \\            b[s*64 + 32 + l]  = uint32_t(B[s][kh][g])     | (uint32_t(B[s][kh+1][g]) << 16u);
        \\        }
        \\    }
        \\    struct PC { uint64_t ap, bp, cp; uint32_t hb; } pc{
        \\        reinterpret_cast<uint64_t>(a.data()),
        \\        reinterpret_cast<uint64_t>(b.data()),
        \\        reinterpret_cast<uint64_t>(c.data()),
        \\        0xdead3e00u /* dirty upper 16 bits; low 16 bits 0x3e00 = 1.5f in binary16 */
        \\    };
        \\    std::barrier<> tg_bar(64);
        \\    std::barrier<> sg0(32), sg1(32);
        \\    std::vector<std::barrier<>*> sgs{&sg0, &sg1};
        \\    metal::g_tg_bar = &tg_bar;
        \\    metal::g_sg_bars = &sgs;
        \\    std::vector<zest_host_thread> ths;
        \\    for (uint32_t i = 0; i < 64; ++i) {
        \\        ths.emplace_back([&, i]() {
        \\            metal::g_sg_id = i / 32;
        \\            metal::g_lane_id = i % 32;
        \\            mma_msl_unit(reinterpret_cast<const uchar*>(&pc), i % 32, i / 32);
        \\        });
        \\    }
        \\    for (auto& t : ths) t.join();
        \\    double max_err = 0.0;
        \\    for (uint32_t s = 0; s < SG; ++s) {
        \\        for (uint32_t l = 0; l < 32; ++l) {
        \\            uint32_t g = l >> 2u, t = l & 3u, col = t << 1u;
        \\            uint32_t rs[4] = {g, g, g + 8, g + 8};
        \\            uint32_t cs[4] = {col, col + 1, col, col + 1};
        \\            for (uint32_t j = 0; j < 4; ++j) {
        \\                double ref = (j == 0) ? 1.5 : 0.0;
        \\                for (uint32_t k = 0; k < 16; ++k) ref += double(h2f(A[s][rs[j]][k])) * double(h2f(B[s][k][cs[j]]));
        \\                double got = c[s*128 + j*32 + l];
        \\                max_err = std::max(max_err, std::abs(got - ref));
        \\            }
        \\        }
        \\    }
        \\    if (max_err > 1e-4) { std::fprintf(stderr, "max_err=%e\n", max_err); return 1; }
        \\    return 0;
        \\}
    ;
    try compileAndRunMslCpp20(gpa, io, dir_path, msl, driver);
}

test "MSL: end-to-end gemm_mma_f16.zest S0 compiles via ZEST_SSA_MSL=1 and passes 32x32x32 + odd 19x17x21 parity" {
    const gpa = testing.allocator;
    const io = testing.io;
    const zest_bin = try resolveZestBinMsl(gpa, io);
    defer gpa.free(zest_bin);

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var dir_buf: [512]u8 = undefined;
    const dir_path = try std.fmt.bufPrint(&dir_buf, "{s}/{s}", .{ testing.TmpDir.parent_dir_path, tmp.sub_path });
    const wrap_path = try std.fs.path.join(gpa, &.{ dir_path, "mma_s0_msl.zest" });
    defer gpa.free(wrap_path);
    const out_path = try std.fs.path.join(gpa, &.{ dir_path, "mma_s0.metal" });
    defer gpa.free(out_path);

    const wrap_src =
        \\const sched = @import("std").zest.gpu.schedule;
        \\const mma_gemm = @import("gemm_mma_f16");
        \\const K = mma_gemm.Kernel(sched.default_mma_gemm_schedules[0]);
        \\export fn main() callconv(.{ .spirv_kernel = .{ .x = K.workgroup_x, .y = K.workgroup_y, .z = K.workgroup_z } }) void {
        \\    K.run();
        \\}
    ;
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = wrap_path, .data = wrap_src });

    var env_map = try testing.environ.createMap(gpa);
    defer env_map.deinit();
    try env_map.put("ZEST_SSA_MSL", "1");

    const dep_mod = try std.fmt.allocPrint(gpa, "-Mgemm_mma_f16=benchmarks/gpu_kernels_src/gemm_mma_f16.zest", .{});
    defer gpa.free(dep_mod);
    const root_mod = try std.fmt.allocPrint(gpa, "-Mroot={s}", .{wrap_path});
    defer gpa.free(root_mod);
    const emit_flag = try std.fmt.allocPrint(gpa, "-femit-bin={s}", .{out_path});
    defer gpa.free(emit_flag);

    const res = try std.process.run(gpa, io, .{
        .argv = &.{
            zest_bin,
            "build-obj",
            "-fzest",
            "-fno-llvm",
            "-target",
            "spirv64-vulkan-none",
            "-O",
            "ReleaseFast",
            "--zig-lib-dir",
            "lib",
            "--dep",
            "gemm_mma_f16",
            root_mod,
            dep_mod,
            emit_flag,
        },
        .environ_map = &env_map,
        .stdout_limit = .limited(256 * 1024),
        .stderr_limit = .limited(256 * 1024),
    });
    defer gpa.free(res.stdout);
    defer gpa.free(res.stderr);
    switch (res.term) {
        .exited => |code| if (code != 0) {
            std.debug.print("ZEST_SSA_MSL compile failed:\n{s}\n", .{res.stderr});
            return error.MslCompileFailed;
        },
        else => return error.MslCompileFailed,
    }

    const msl = try std.Io.Dir.cwd().readFileAlloc(io, out_path, gpa, .limited(2 * 1024 * 1024));
    defer gpa.free(msl);
    _ = try validateMsl(msl, "main_k");
    try testing.expect(std.mem.indexOf(u8, msl, "metal::simdgroup_multiply_accumulate(") != null);

    const driver =
        \\#include "shader.inc"
        \\#include <cstdio>
        \\static uint16_t f32_to_f16(float x) {
        \\    uint32_t f = std::bit_cast<uint32_t>(x);
        \\    uint32_t s = (f >> 16u) & 0x8000u;
        \\    int32_t e = static_cast<int32_t>((f >> 23u) & 0xffu) - 127 + 15;
        \\    uint32_t m = f & 0x007fffffu;
        \\    if (e <= 0) return static_cast<uint16_t>(s);
        \\    if (e >= 31) return static_cast<uint16_t>(s | 0x7c00u);
        \\    return static_cast<uint16_t>(s | (static_cast<uint32_t>(e) << 10u) | (m >> 13u));
        \\}
        \\static float h2f(uint16_t h) { return static_cast<float>(metal::half(h)); }
        \\static int run_case(uint32_t M, uint32_t N, uint32_t K) {
        \\    std::vector<uint16_t> a(M * K), b(K * N);
        \\    std::vector<float> c(M * N, -999.0f);
        \\    for (uint32_t i = 0; i < M * K; ++i) a[i] = f32_to_f16(((int)(i * 13 + 3) % 11 - 5) * 0.25f);
        \\    for (uint32_t i = 0; i < K * N; ++i) b[i] = f32_to_f16(((int)(i * 7 + 5) % 9 - 4) * 0.25f);
        \\    struct PC {
        \\        uint64_t aa; uint32_t al; uint32_t ap;
        \\        uint64_t ba; uint32_t bl; uint32_t bp;
        \\        uint64_t ca; uint32_t cl; uint32_t cp;
        \\        uint32_t m, n, k, pad;
        \\    } pc{
        \\        reinterpret_cast<uint64_t>(a.data()), M * K, 0,
        \\        reinterpret_cast<uint64_t>(b.data()), K * N, 0,
        \\        reinterpret_cast<uint64_t>(c.data()), M * N, 0,
        \\        M, N, K, 0
        \\    };
        \\    std::barrier<> tg_bar(128);
        \\    std::barrier<> sg0(32), sg1(32), sg2(32), sg3(32);
        \\    std::vector<std::barrier<>*> sgs{&sg0, &sg1, &sg2, &sg3};
        \\    metal::g_tg_bar = &tg_bar;
        \\    metal::g_sg_bars = &sgs;
        \\    std::vector<zest_host_thread> ths;
        \\    for (uint32_t i = 0; i < 128; ++i) {
        \\        ths.emplace_back([&, i]() {
        \\            metal::g_sg_id = i / 32;
        \\            metal::g_lane_id = i % 32;
        \\            main_k(reinterpret_cast<const uchar*>(&pc), metal::uint3{i, 0, 0}, metal::uint3{0, 0, 0}, i % 32, i / 32);
        \\        });
        \\    }
        \\    for (auto& t : ths) t.join();
        \\    double max_err = 0.0;
        \\    for (uint32_t r = 0; r < M; ++r) {
        \\        for (uint32_t n = 0; n < N; ++n) {
        \\            double ref = 0.0;
        \\            for (uint32_t k = 0; k < K; ++k) ref += double(h2f(a[r * K + k])) * double(h2f(b[k * N + n]));
        \\            double got = c[r * N + n];
        \\            if (!std::isfinite(got)) return 1;
        \\            max_err = std::max(max_err, std::abs(got - ref));
        \\        }
        \\    }
        \\    if (max_err > 1e-4) { std::fprintf(stderr, "%ux%ux%u max_err=%e\n", M, N, K, max_err); return 1; }
        \\    return 0;
        \\}
        \\int main() {
        \\    if (run_case(32, 32, 32) != 0) return 1;
        \\    if (run_case(19, 17, 21) != 0) return 1;
        \\    return 0;
        \\}
    ;
    try compileAndRunMslCpp20(gpa, io, dir_path, msl, driver);
}

test "MSL: dead gpu_mma in multi-block CFG, OOB ExtraRange, escaping token, and 32 KiB staging overflow" {
    const gpa = testing.allocator;
    const io = testing.io;

    // 1. Dead .gpu_mma (0 .gpu_mma_extract consumers) inside multi-block CFG must still declare
    // `_zest_mma_d*_0..3` and compile cleanly under `clang++-17 -std=c++20 -Wall -Wextra -Werror`.
    {
        var f = Func.init("mma_dead_multiblock", gpu_target);
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const bb_then = try f.addBlock(gpa);
        const bb_exit = try f.addBlock(gpa);
        const flag = try f.appendInst(gpa, bb0, .gpu_push_const, .i32, .{ .gpu_push_const = 0 });
        const c0 = try f.addIconst(gpa, bb0, .i32, 0);
        const cond = try f.appendInst(gpa, bb0, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = flag, .b = c0 } });
        _ = try f.addBrIf(gpa, bb0, cond, bb_then, &.{}, bb_exit, &.{});
        const a0 = try f.addIconst(gpa, bb_then, .i32, 0);
        const z0 = try f.addFconst(gpa, bb_then, .f32, 0);
        const args = try f.addInstList(gpa, &.{ a0, a0, a0, a0, a0, a0, z0, z0, z0, z0 });
        _ = try f.appendInst(gpa, bb_then, .gpu_mma, .i64, .{ .gpu_mma = .{ .kind = .m16n8k16_f16_f32, .args = args } });
        _ = try f.addJmp(gpa, bb_then, bb_exit, &.{});
        _ = try f.addRet(gpa, bb_exit, &.{});
        try verify_mod.verify(gpa, &f);

        var stats = try emit_msl.emitMslWithStats(gpa, &f, .{
            .workgroup_size = .{ 32, 1, 1 },
            .push_const_size = 4,
            .entry_name = "mma_dead_mb",
        });
        defer stats.deinit(gpa);
        try testing.expectEqual(@as(u32, 1280), stats.shared_bytes);
        _ = try validateMsl(stats.msl, "mma_dead_mb");

        var tmp = testing.tmpDir(.{});
        defer tmp.cleanup();
        var dir_buf: [512]u8 = undefined;
        const dir_path = try std.fmt.bufPrint(&dir_buf, "{s}/{s}", .{ testing.TmpDir.parent_dir_path, tmp.sub_path });
        const driver =
            \\#include "shader.inc"
            \\int main() { return 0; }
        ;
        try compileAndRunMslCpp20(gpa, io, dir_path, stats.msl, driver);
    }

    // 2. OOB .gpu_mma ExtraRange must return error.Unsupported instead of panicking in computeUsedValues.
    {
        var f = Func.init("mma_oob_msl", gpu_target);
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        _ = try f.appendInst(gpa, bb0, .gpu_mma, .i64, .{
            .gpu_mma = .{ .kind = .m16n8k16_f16_f32, .args = .{ .start = 999, .len = 10 } },
        });
        _ = try f.addRet(gpa, bb0, &.{});
        try testing.expectError(error.Unsupported, emit_msl.emitMsl(gpa, &f, .{
            .workgroup_size = .{ 32, 1, 1 },
            .push_const_size = 0,
        }));
    }

    // 3. Escaping .gpu_mma token consumed by `add` must fail closed with error.Unsupported.
    {
        var f = Func.init("mma_escape_msl", gpu_target);
        defer f.deinit(gpa);
        const bb0 = try f.addBlock(gpa);
        const a0 = try f.addIconst(gpa, bb0, .i32, 0);
        const z0 = try f.addFconst(gpa, bb0, .f32, 0);
        const one64 = try f.addIconst(gpa, bb0, .i64, 1);
        const args = try f.addInstList(gpa, &.{ a0, a0, a0, a0, a0, a0, z0, z0, z0, z0 });
        const tok = try f.appendInst(gpa, bb0, .gpu_mma, .i64, .{ .gpu_mma = .{ .kind = .m16n8k16_f16_f32, .args = args } });
        _ = try f.appendInst(gpa, bb0, .add, .i64, .{ .bin = .{ .a = tok, .b = one64 } });
        _ = try f.addRet(gpa, bb0, &.{});
        try testing.expectError(error.Unsupported, emit_msl.emitMsl(gpa, &f, .{
            .workgroup_size = .{ 32, 1, 1 },
            .push_const_size = 0,
        }));
    }

    // 4. Threadgroup shared memory + MMA staging exceeding 32 KiB must fail closed.
    {
        var f = Func.init("mma_smem_overflow_msl", gpu_target);
        defer f.deinit(gpa);
        // 28 KiB static shared memory + 8 simdgroups * 1280 B (10 KiB) = 38 KiB > 32 KiB.
        _ = try f.addGpuSharedSlot(gpa, .{ .elem_ty = .i32, .len = 7 * 1024, .alignment = 16 });
        const bb0 = try f.addBlock(gpa);
        const a0 = try f.addIconst(gpa, bb0, .i32, 0);
        const z0 = try f.addFconst(gpa, bb0, .f32, 0);
        const args = try f.addInstList(gpa, &.{ a0, a0, a0, a0, a0, a0, z0, z0, z0, z0 });
        _ = try f.appendInst(gpa, bb0, .gpu_mma, .i64, .{ .gpu_mma = .{ .kind = .m16n8k16_f16_f32, .args = args } });
        _ = try f.addRet(gpa, bb0, &.{});
        try testing.expectError(error.Unsupported, emit_msl.emitMsl(gpa, &f, .{
            .workgroup_size = .{ 256, 1, 1 },
            .push_const_size = 0,
        }));
    }
}

test "MSL: end-to-end gemm_mma_f16.zest stages=2 (64x64x16) passes k=16, k=17, k=49 parity" {
    const gpa = testing.allocator;
    const io = testing.io;
    const zest_bin = try resolveZestBinMsl(gpa, io);
    defer gpa.free(zest_bin);

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var dir_buf: [512]u8 = undefined;
    const dir_path = try std.fmt.bufPrint(&dir_buf, "{s}/{s}", .{ testing.TmpDir.parent_dir_path, tmp.sub_path });
    const wrap_path = try std.fs.path.join(gpa, &.{ dir_path, "mma_s2_msl.zest" });
    defer gpa.free(wrap_path);
    const out_path = try std.fs.path.join(gpa, &.{ dir_path, "mma_s2.metal" });
    defer gpa.free(out_path);

    const wrap_src =
        \\const sched = @import("std").zest.gpu.schedule;
        \\const mma_gemm = @import("gemm_mma_f16");
        \\const s2: sched.MmaGemmSchedule = .{ .bm = 64, .bn = 64, .bk = 16, .warps_m = 2, .warps_n = 2, .smem_pad_u32 = 4, .stages = 2, .pipeline = .staged2_reg_prefetch };
        \\const K = mma_gemm.Kernel(s2);
        \\export fn main() callconv(.{ .spirv_kernel = .{ .x = K.workgroup_x, .y = K.workgroup_y, .z = K.workgroup_z } }) void {
        \\    K.run();
        \\}
    ;
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = wrap_path, .data = wrap_src });

    var env_map = try testing.environ.createMap(gpa);
    defer env_map.deinit();
    try env_map.put("ZEST_SSA_MSL", "1");

    const root_mod = try std.fmt.allocPrint(gpa, "-Mroot={s}", .{wrap_path});
    defer gpa.free(root_mod);
    const emit_flag = try std.fmt.allocPrint(gpa, "-femit-bin={s}", .{out_path});
    defer gpa.free(emit_flag);

    const res = try std.process.run(gpa, io, .{
        .argv = &.{
            zest_bin,
            "build-obj",
            "-fzest",
            "-fno-llvm",
            "-target",
            "spirv64-vulkan-none",
            "-O",
            "ReleaseFast",
            "--zig-lib-dir",
            "lib",
            "--dep",
            "gemm_mma_f16",
            root_mod,
            "-Mgemm_mma_f16=benchmarks/gpu_kernels_src/gemm_mma_f16.zest",
            emit_flag,
        },
        .environ_map = &env_map,
        .stdout_limit = .limited(256 * 1024),
        .stderr_limit = .limited(256 * 1024),
    });
    defer gpa.free(res.stdout);
    defer gpa.free(res.stderr);
    switch (res.term) {
        .exited => |code| if (code != 0) {
            std.debug.print("ZEST_SSA_MSL stages=2 compile failed:\n{s}\n", .{res.stderr});
            return error.MslCompileFailed;
        },
        else => return error.MslCompileFailed,
    }

    const msl = try std.Io.Dir.cwd().readFileAlloc(io, out_path, gpa, .limited(2 * 1024 * 1024));
    defer gpa.free(msl);
    _ = try validateMsl(msl, "main_k");
    try testing.expect(std.mem.indexOf(u8, msl, "metal::simdgroup_multiply_accumulate(") != null);

    const driver =
        \\#include "shader.inc"
        \\#include <cstdio>
        \\static uint16_t f32_to_f16(float x) {
        \\    uint32_t f = std::bit_cast<uint32_t>(x);
        \\    uint32_t s = (f >> 16u) & 0x8000u;
        \\    int32_t e = static_cast<int32_t>((f >> 23u) & 0xffu) - 127 + 15;
        \\    uint32_t m = f & 0x007fffffu;
        \\    if (e <= 0) return static_cast<uint16_t>(s);
        \\    if (e >= 31) return static_cast<uint16_t>(s | 0x7c00u);
        \\    return static_cast<uint16_t>(s | (static_cast<uint32_t>(e) << 10u) | (m >> 13u));
        \\}
        \\static float h2f(uint16_t h) { return static_cast<float>(metal::half(h)); }
        \\static int run_case(uint32_t M, uint32_t N, uint32_t K) {
        \\    std::vector<uint16_t> a(M * K), b(K * N);
        \\    std::vector<float> c(M * N, -999.0f);
        \\    for (uint32_t i = 0; i < M * K; ++i) a[i] = f32_to_f16(((int)(i * 11 + 5) % 9 - 4) * 0.25f);
        \\    for (uint32_t i = 0; i < K * N; ++i) b[i] = f32_to_f16(((int)(i * 7 + 3) % 7 - 3) * 0.25f);
        \\    struct PC {
        \\        uint64_t aa; uint32_t al; uint32_t ap;
        \\        uint64_t ba; uint32_t bl; uint32_t bp;
        \\        uint64_t ca; uint32_t cl; uint32_t cp;
        \\        uint32_t m, n, k, pad;
        \\    } pc{
        \\        reinterpret_cast<uint64_t>(a.data()), M * K, 0,
        \\        reinterpret_cast<uint64_t>(b.data()), K * N, 0,
        \\        reinterpret_cast<uint64_t>(c.data()), M * N, 0,
        \\        M, N, K, 0
        \\    };
        \\    std::barrier<> tg_bar(128);
        \\    std::barrier<> sg0(32), sg1(32), sg2(32), sg3(32);
        \\    std::vector<std::barrier<>*> sgs{&sg0, &sg1, &sg2, &sg3};
        \\    metal::g_tg_bar = &tg_bar;
        \\    metal::g_sg_bars = &sgs;
        \\    std::vector<zest_host_thread> ths;
        \\    for (uint32_t i = 0; i < 128; ++i) {
        \\        ths.emplace_back([&, i]() {
        \\            metal::g_sg_id = i / 32;
        \\            metal::g_lane_id = i % 32;
        \\            main_k(reinterpret_cast<const uchar*>(&pc), metal::uint3{i, 0, 0}, metal::uint3{0, 0, 0}, i % 32, i / 32);
        \\        });
        \\    }
        \\    for (auto& t : ths) t.join();
        \\    double max_err = 0.0;
        \\    for (uint32_t r = 0; r < M; ++r) {
        \\        for (uint32_t n = 0; n < N; ++n) {
        \\            double ref = 0.0;
        \\            for (uint32_t k = 0; k < K; ++k) ref += double(h2f(a[r * K + k])) * double(h2f(b[k * N + n]));
        \\            double got = c[r * N + n];
        \\            if (!std::isfinite(got)) return 1;
        \\            max_err = std::max(max_err, std::abs(got - ref));
        \\        }
        \\    }
        \\    if (max_err > 1e-4) { std::fprintf(stderr, "s2 %ux%ux%u max_err=%e\n", M, N, K, max_err); return 1; }
        \\    return 0;
        \\}
        \\int main() {
        \\    if (run_case(32, 32, 16) != 0) return 1;
        \\    if (run_case(19, 17, 17) != 0) return 1;
        \\    if (run_case(23, 29, 49) != 0) return 1;
        \\    return 0;
        \\}
    ;
    try compileAndRunMslCpp20(gpa, io, dir_path, msl, driver);
}

test "emit_msl: workgroupAtomicAdd lowers to threadgroup barrier broadcast with 64-thread parity" {
    const gpa = testing.allocator;
    var f = Func.init("wg_atomic_msl", gpu_target);
    defer f.deinit(gpa);

    const bb_entry = try f.addBlock(gpa);
    const bb_loop = try f.addBlock(gpa);
    const bb_done = try f.addBlock(gpa);

    const ctr_ptr = try f.appendInst(gpa, bb_entry, .gpu_push_const, .ptr, .{ .gpu_push_const = 0 });
    const out_ptr = try f.appendInst(gpa, bb_entry, .gpu_push_const, .ptr, .{ .gpu_push_const = 8 });
    const tid = try f.appendInst(gpa, bb_entry, .gpu_builtin, .i32, .{ .gpu_builtin = .local_id_x });
    const c0 = try f.addIconst(gpa, bb_entry, .i32, 0);
    const c1 = try f.addIconst(gpa, bb_entry, .i32, 1);
    const c4 = try f.addIconst(gpa, bb_entry, .i32, 4);
    _ = try f.addJmp(gpa, bb_entry, bb_loop, &.{c0});

    const iter = try f.addBlockParam(gpa, bb_loop, .i32);
    const wga_flags: MemFlags = .{ .align_log2 = 2, .addr_space = .global, .is_atomic = true, .is_wg_uniform = true };
    const ticket = try f.appendInst(gpa, bb_loop, .gpu_atomic, .i32, .{ .gpu_atomic = .{ .op = .add, .flags = wga_flags, .ptr = ctr_ptr, .val = c1 } });
    // out[iter * 64 + tid] = ticket
    const c64 = try f.addIconst(gpa, bb_loop, .i32, 64);
    const base = try f.appendInst(gpa, bb_loop, .mul, .i32, .{ .bin = .{ .a = iter, .b = c64 } });
    const idx = try f.appendInst(gpa, bb_loop, .add, .i32, .{ .bin = .{ .a = base, .b = tid } });
    const idx64 = try f.appendInst(gpa, bb_loop, .zext, .i64, .{ .un = .{ .a = idx } });
    const off_bytes = try f.appendInst(gpa, bb_loop, .shl, .i64, .{ .bin = .{ .a = idx64, .b = try f.addIconst(gpa, bb_loop, .i64, 2) } });
    const dst = try f.appendInst(gpa, bb_loop, .ptr_add, .ptr, .{ .bin = .{ .a = out_ptr, .b = off_bytes } });
    _ = try f.appendInst(gpa, bb_loop, .store, .void, .{ .store = .{ .ptr = dst, .val = ticket, .off = 0, .flags = MemFlags.fromAlign(4) } });
    const next_iter = try f.appendInst(gpa, bb_loop, .add, .i32, .{ .bin = .{ .a = iter, .b = c1 } });
    const more = try f.appendInst(gpa, bb_loop, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = next_iter, .b = c4 } });
    _ = try f.addBrIf(gpa, bb_loop, more, bb_loop, &.{next_iter}, bb_done, &.{});
    _ = try f.addRet(gpa, bb_done, &.{});
    try verify_mod.verify(gpa, &f);

    var stats = try emit_msl.emitMslWithStats(gpa, &f, .{
        .entry_name = "main_wga",
        .push_const_size = 16,
        .workgroup_size = .{ 64, 1, 1 },
    });
    defer stats.deinit(gpa);
    const msl = stats.msl;

    // Finding 1: slot must be declared inside `kernel void`, never at program scope, and exactly once.
    const slot_decl = "threadgroup uint __zest_wg_atomic_slot;";
    const kernel_pos = std.mem.indexOf(u8, msl, "kernel void ") orelse return error.MissingKernelEntry;
    const first_slot = std.mem.indexOf(u8, msl, slot_decl) orelse return error.MissingWgAtomicSlot;
    try testing.expect(first_slot > kernel_pos);
    try testing.expect(std.mem.indexOfPos(u8, msl, first_slot + slot_decl.len, slot_decl) == null);
    // Finding 4: 4-byte __zest_wg_atomic_slot counted in EmitStats.shared_bytes.
    try testing.expectEqual(@as(u32, 4), stats.shared_bytes);
    // Finding 5: leading and broadcast barriers include mem_device | mem_threadgroup.
    const dev_bar = "threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);";
    var dev_bar_cnt: u32 = 0;
    var bar_scan: usize = 0;
    while (std.mem.indexOfPos(u8, msl, bar_scan, dev_bar)) |p| {
        dev_bar_cnt += 1;
        bar_scan = p + dev_bar.len;
    }
    try testing.expect(dev_bar_cnt >= 2);
    try testing.expect(std.mem.indexOf(u8, msl, "uint3 __zest_lid [[thread_position_in_threadgroup]]") != null);
    try testing.expect(std.mem.indexOf(u8, msl, "(__zest_lid.x == 0u && __zest_lid.y == 0u && __zest_lid.z == 0u)") != null);
    try testing.expect(std.mem.indexOf(u8, msl, "atomic_fetch_add_explicit(") != null);
    try testing.expect(std.mem.indexOf(u8, msl, "memory_order_relaxed") != null);

    // Finding 4: 32768 B user threadgroup memory + 4 B __zest_wg_atomic_slot overflows 32 KiB limit.
    {
        var f_full = Func.init("wg_atomic_smem_overflow", gpu_target);
        defer f_full.deinit(gpa);
        _ = try f_full.addGpuSharedSlot(gpa, .{ .elem_ty = .i32, .len = 8192, .alignment = 16 });
        const b0 = try f_full.addBlock(gpa);
        const gp = try f_full.appendInst(gpa, b0, .gpu_push_const, .ptr, .{ .gpu_push_const = 0 });
        const one = try f_full.addIconst(gpa, b0, .i32, 1);
        _ = try f_full.appendInst(gpa, b0, .gpu_atomic, .i32, .{ .gpu_atomic = .{ .op = .add, .flags = wga_flags, .ptr = gp, .val = one } });
        _ = try f_full.addRet(gpa, b0, &.{});
        try testing.expectError(error.Unsupported, emit_msl.emitMsl(gpa, &f_full, .{
            .entry_name = "main_overflow",
            .push_const_size = 8,
            .workgroup_size = .{ 64, 1, 1 },
        }));
    }

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const io = testing.io;
    var dir_buf: [512]u8 = undefined;
    const dir_path = try std.fmt.bufPrint(&dir_buf, "{s}/{s}", .{ testing.TmpDir.parent_dir_path, tmp.sub_path });

    const driver =
        \\#include "shader.inc"
        \\#include <array>
        \\#include <cstdio>
        \\int main() {
        \\    std::atomic<uint32_t> ctr{0};
        \\    std::array<uint32_t, 4 * 64> out{};
        \\    struct PC { uint64_t ctr_p, out_p; } pc{
        \\        reinterpret_cast<uint64_t>(&ctr),
        \\        reinterpret_cast<uint64_t>(out.data()),
        \\    };
        \\    std::barrier<> tg_bar(64);
        \\    metal::g_tg_bar = &tg_bar;
        \\    std::vector<zest_host_thread> ths;
        \\    for (uint32_t i = 0; i < 64; ++i) {
        \\        ths.emplace_back([&, i]() {
        \\            main_wga(reinterpret_cast<const uchar*>(&pc), metal::uint3{i, 0, 0});
        \\        });
        \\    }
        \\    for (auto& t : ths) t.join();
        \\    if (ctr.load() != 4u) {
        \\        std::fprintf(stderr, "ctr=%u expected 4\n", ctr.load());
        \\        return 1;
        \\    }
        \\    for (uint32_t it = 0; it < 4; ++it) {
        \\        for (uint32_t t = 0; t < 64; ++t) {
        \\            if (out[it * 64 + t] != it) {
        \\                std::fprintf(stderr, "out[%u][%u]=%u expected %u\n", it, t, out[it * 64 + t], it);
        \\                return 1;
        \\            }
        \\        }
        \\    }
        \\    return 0;
        \\}
    ;
    try compileAndRunMslCpp20(gpa, io, dir_path, msl, driver);
}

test "emit_msl: gpu_pk_fma_f16 emits half2 metal::fma with C++20 parity and rejects non-i32" {
    const gpa = testing.allocator;
    var f = Func.init("pk_fma_msl", gpu_target);
    defer f.deinit(gpa);

    const bb0 = try f.addBlock(gpa);
    const out_ptr = try f.appendInst(gpa, bb0, .gpu_push_const, .ptr, .{ .gpu_push_const = 0 });
    const a = try f.appendInst(gpa, bb0, .gpu_push_const, .i32, .{ .gpu_push_const = 8 });
    const b = try f.appendInst(gpa, bb0, .gpu_push_const, .i32, .{ .gpu_push_const = 12 });
    const c = try f.appendInst(gpa, bb0, .gpu_push_const, .i32, .{ .gpu_push_const = 16 });
    const res = try f.appendInst(gpa, bb0, .gpu_pk_fma_f16, .i32, .{ .fma = .{ .a = a, .b = b, .c = c } });
    _ = try f.appendInst(gpa, bb0, .store, .void, .{ .store = .{ .ptr = out_ptr, .val = res, .off = 0, .flags = MemFlags.fromAlign(4) } });
    _ = try f.addRet(gpa, bb0, &.{});
    try verify_mod.verify(gpa, &f);

    const msl = try emit_msl.emitMsl(gpa, &f, .{
        .entry_name = "main_pkfma",
        .push_const_size = 20,
        .workgroup_size = .{ 32, 1, 1 },
    });
    defer gpa.free(msl);

    try testing.expect(std.mem.indexOf(u8, msl, "as_type<uint>(metal::fma(as_type<half2>(") != null);

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const io = testing.io;
    var dir_buf: [512]u8 = undefined;
    const dir_path = try std.fmt.bufPrint(&dir_buf, "{s}/{s}", .{ testing.TmpDir.parent_dir_path, tmp.sub_path });

    const driver =
        \\#include "shader.inc"
        \\#include <cstdio>
        \\static uint32_t pack2(float lo, float hi) {
        \\    uint16_t h0 = metal::float_to_half_rn(lo).bits;
        \\    uint16_t h1 = metal::float_to_half_rn(hi).bits;
        \\    return uint32_t(h0) | (uint32_t(h1) << 16u);
        \\}
        \\int main() {
        \\    uint32_t out = 0;
        \\    struct PC { uint64_t out_p; uint32_t a, b, c; } pc{
        \\        reinterpret_cast<uint64_t>(&out),
        \\        pack2(1.5f, -2.0f),
        \\        pack2(2.0f, 3.5f),
        \\        pack2(0.25f, 1.0f),
        \\    };
        \\    main_pkfma(reinterpret_cast<const uchar*>(&pc));
        \\    uint32_t expected = pack2(3.25f, -6.0f);
        \\    if (out != expected) {
        \\        std::fprintf(stderr, "out=0x%08x expected=0x%08x\n", out, expected);
        \\        return 1;
        \\    }
        \\    return 0;
        \\}
    ;
    try compileAndRunMslCpp20(gpa, io, dir_path, msl, driver);

    // Negative: non-i32 operand fails closed.
    var fbad = Func.init("pk_fma_bad_msl", gpu_target);
    defer fbad.deinit(gpa);
    const b0 = try fbad.addBlock(gpa);
    const af = try fbad.appendInst(gpa, b0, .gpu_push_const, .f32, .{ .gpu_push_const = 0 });
    const bi = try fbad.appendInst(gpa, b0, .gpu_push_const, .i32, .{ .gpu_push_const = 4 });
    const ci = try fbad.appendInst(gpa, b0, .gpu_push_const, .i32, .{ .gpu_push_const = 8 });
    _ = try fbad.appendInst(gpa, b0, .gpu_pk_fma_f16, .i32, .{ .fma = .{ .a = af, .b = bi, .c = ci } });
    _ = try fbad.addRet(gpa, b0, &.{});
    try testing.expectError(error.Unsupported, emit_msl.emitMsl(gpa, &fbad, .{
        .entry_name = "main_bad",
        .push_const_size = 12,
        .workgroup_size = .{ 32, 1, 1 },
    }));
}
