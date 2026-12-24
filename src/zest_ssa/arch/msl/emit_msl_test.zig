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
