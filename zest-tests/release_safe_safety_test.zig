//! Live `-OReleaseSafe` Panic-Preservation & Soundness Test Suite (Layer 3).
//!
//! Designed to be compiled with `-OReleaseSafe` by BOTH ZestSSA and LLVM (`-fllvm`),
//! then invoked once per case name as `argv[1]`.
//!
//! Guarantees that ZestSSA's `range.zig`, `simplify_cfg.zig`, `mem2reg.zig`,
//! `licm.zig`, `lower_air.zig`, and `regalloc.zig` NEVER silently delete a needed
//! runtime safety check (16 MUST-PANIC cases) and preserve exact behavior on all
//! valid boundary inputs (8 MUST-SUCCEED cases).

const std = @import("std");

fn rt(comptime T: type, v: T) T {
    var x: T = v;
    std.mem.doNotOptimizeAway(&x);
    return x;
}

const DenseEnum = enum(u8) { zero, one, two };

const SparseEnum = enum(u32) {
    a = 0,
    b = 2,
    c = 10,
    d = 0xffff,
};

const SignedEnum = enum(i8) {
    neg = -1,
    zero = 0,
    pos = 1,
};

// ============================================================================
// 16 MUST-PANIC CASES (each MUST abort/panic in `-OReleaseSafe`)
// ============================================================================

noinline fn caseUaddOvfMax(a: u64) u64 {
    return a + 1;
}

noinline fn caseUaddOvfLeGuard(i: u64, n: u64) u64 {
    // Off-by-one guard `i <= n` does NOT prevent `i + 1` overflow when `i == n == maxInt(u64)`!
    if (i <= n) return i + 1;
    return i;
}

noinline fn caseUaddOvfU8(a: u8) u8 {
    return a + 1;
}

noinline fn caseUsubOvfZero(a: u64) u64 {
    return a - 1;
}

noinline fn caseUsubOvfWrappingShift(x: u8) u8 {
    // CRITICAL NEGATIVE TEST for modular range-shift rule:
    // `250 + 10 = 260 > 255` wraps! For `x = 2`, `(2 -% 250) = 8 <= 10`,
    // yet checked `x - 250` MUST STILL UNDERFLOW AND PANIC!
    if ((x -% 250) <= 10) return x - 250;
    return x;
}

noinline fn caseSaddOvfMaxI32(a: i32) i32 {
    return a + 1;
}

noinline fn caseSaddOvfLeGuardI32(a: i32, b: i32) i32 {
    // Off-by-one signed guard `a <= b` does NOT prevent `a + 1` overflow when `a == b == maxInt(i32)`!
    if (a <= b) return a + 1;
    return a;
}

noinline fn caseSaddOvfMinI32(a: i32, b: i32) i32 {
    return a + b;
}

noinline fn caseSsubOvfMinI32(a: i32) i32 {
    return a - 1;
}

noinline fn caseSsubOvfMinI64(a: i64) i64 {
    return a - 1;
}

noinline fn caseUmulOvfU64(a: u64, b: u64) u64 {
    return a * b;
}

noinline fn caseSliceOobAtLen(s: []const u64, idx: usize) u64 {
    return s[idx];
}

noinline fn caseSliceOobPlus1(s: []const u64, i: usize) u64 {
    // `i < s.len` proves `i + 1 <= s.len`, NOT `i + 1 < s.len`!
    // Must panic when `i == s.len - 1`.
    if (i < s.len) return s[i + 1];
    return 0;
}

noinline fn caseEnumInvalidDense(raw: u8) DenseEnum {
    return @fromBackingInt(@intCast(raw));
}

noinline fn caseEnumInvalidSparse(raw: u32) SparseEnum {
    return @fromBackingInt(@intCast(raw));
}

noinline fn caseEnumInvalidSigned(raw: i8) SignedEnum {
    return @fromBackingInt(@intCast(raw));
}

noinline fn caseAlignBadPtrCast(base: [*]const u8, off: usize) u64 {
    // Unaligned pointer cast (`off = 4`) MUST panic on `@alignCast` in `-OReleaseSafe`!
    const p: *align(8) const u64 = @ptrCast(@alignCast(base + off));
    return p.*;
}

noinline fn caseTransRelLeLeTrap(s: []const u64, a: usize, b: usize, c: usize) u64 {
    // `a <= b and b <= c` with `c == s.len` does NOT prove `a < s.len`!
    if (a <= b and b <= c and c <= s.len) return s[a];
    return 0;
}

// ============================================================================
// 8 MUST-SUCCEED CASES (valid boundary inputs exercising eliminated checks)
// ============================================================================

noinline fn caseOkUaddLtGuard(i: u64, n: u64) u64 {
    if (i < n) return i + 1;
    return 0;
}

noinline fn caseOkUsubGeGuard(a: u64, b: u64) u64 {
    if (a >= b) return a - b;
    return 999;
}

noinline fn caseOkUsubAsciiShift(c: u8) u8 {
    if ((c -% '0') <= 9) return c - '0';
    return 255;
}

noinline fn caseOkSaddLtGuard(a: i32, b: i32) i32 {
    if (a < b) return a + 1;
    return a;
}

noinline fn caseOkSsubGtGuard(a: i32, b: i32) i32 {
    if (a > b) return a - 1;
    return a;
}

noinline fn caseOkUmulU32Wide(a: u32, b: u32) u64 {
    return @as(u64, a) * @as(u64, b);
}

noinline fn caseOkSliceLoop(s: []const u64) u64 {
    var acc: u64 = 0;
    for (0..s.len) |i| {
        acc +%= s[i];
    }
    return acc;
}

noinline fn caseOkEnumValid(d: u8, sp: u32, sg: i8) u64 {
    const e1: DenseEnum = @fromBackingInt(@intCast(d));
    const e2: SparseEnum = @fromBackingInt(@intCast(sp));
    const e3: SignedEnum = @fromBackingInt(@intCast(sg));
    return @as(u64, @backingInt(e1)) + @as(u64, @backingInt(e2)) + @as(u64, @intCast(@as(i64, @backingInt(e3)) + 10));
}

noinline fn caseOkUndefPoisonStoreSafe() u8 {
    // Verify `store_safe(..., undefined)` still fills `0xaa` poison bytes in `-OReleaseSafe`!
    var x: u64 = undefined;
    std.mem.doNotOptimizeAway(&x);
    const bytes: *const [8]u8 = @ptrCast(&x);
    return bytes[0];
}

noinline fn caseOkUndefPoisonBlk() u8 {
    // Neon F5a: non-interned block expression folding to `undefined` must still write `0xaa`!
    var x: u64 = blk: {
        if (true) break :blk undefined;
        break :blk 1;
    };
    std.mem.doNotOptimizeAway(&x);
    const bytes: *const [8]u8 = @ptrCast(&x);
    return bytes[0];
}

const PartialUndefStruct = struct { a: u64, b: u64 };

noinline fn caseOkUndefPoisonPartialStruct(v: u64) u8 {
    // Neon F5b: partial-undefined aggregate `store_safe` must still write `0xaa` into `.b`!
    var s: PartialUndefStruct = .{ .a = v, .b = undefined };
    std.mem.doNotOptimizeAway(&s);
    const bytes: *const [8]u8 = @ptrCast(&s.b);
    return bytes[0];
}

const SwapRec = struct { a: u64, b: u64, c: u32, d: u32 };

noinline fn caseOkSwapWidenSafe(k: u64) u64 {
    var x: SwapRec = .{ .a = k, .b = k + 1, .c = 11, .d = 22 };
    var y: SwapRec = .{ .a = k + 100, .b = k + 200, .c = 33, .d = 44 };
    std.mem.swap(SwapRec, &x, &y);
    // Also exercise self-swap (overlapping equal pointers)!
    std.mem.swap(SwapRec, &x, &x);
    return x.a + x.b + x.c + x.d + y.a + y.b + y.c + y.d;
}

pub fn main(init: std.process.Init) !void {
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    if (args.len < 2) return error.MissingCaseArg;
    const name = args[1];

    var arr = [4]u64{ 10, 20, 30, 40 };
    std.mem.doNotOptimizeAway(&arr);
    const slice: []const u64 = arr[0..rt(usize, 4)];

    // --- 16 MUST-PANIC cases ---
    if (std.mem.eql(u8, name, "uadd_ovf_max")) {
        std.debug.print("UNEXPECTED:{d}\n", .{caseUaddOvfMax(rt(u64, std.math.maxInt(u64)))});
        return;
    }
    if (std.mem.eql(u8, name, "uadd_ovf_le_guard")) {
        std.debug.print("UNEXPECTED:{d}\n", .{caseUaddOvfLeGuard(rt(u64, std.math.maxInt(u64)), rt(u64, std.math.maxInt(u64)))});
        return;
    }
    if (std.mem.eql(u8, name, "uadd_ovf_u8")) {
        std.debug.print("UNEXPECTED:{d}\n", .{caseUaddOvfU8(rt(u8, 255))});
        return;
    }
    if (std.mem.eql(u8, name, "usub_ovf_zero")) {
        std.debug.print("UNEXPECTED:{d}\n", .{caseUsubOvfZero(rt(u64, 0))});
        return;
    }
    if (std.mem.eql(u8, name, "usub_ovf_wrapping_shift")) {
        std.debug.print("UNEXPECTED:{d}\n", .{caseUsubOvfWrappingShift(rt(u8, 2))});
        return;
    }
    if (std.mem.eql(u8, name, "sadd_ovf_max_i32")) {
        std.debug.print("UNEXPECTED:{d}\n", .{caseSaddOvfMaxI32(rt(i32, std.math.maxInt(i32)))});
        return;
    }
    if (std.mem.eql(u8, name, "sadd_ovf_le_guard_i32")) {
        std.debug.print("UNEXPECTED:{d}\n", .{caseSaddOvfLeGuardI32(rt(i32, std.math.maxInt(i32)), rt(i32, std.math.maxInt(i32)))});
        return;
    }
    if (std.mem.eql(u8, name, "sadd_ovf_min_i32")) {
        std.debug.print("UNEXPECTED:{d}\n", .{caseSaddOvfMinI32(rt(i32, std.math.minInt(i32)), rt(i32, -1))});
        return;
    }
    if (std.mem.eql(u8, name, "ssub_ovf_min_i32")) {
        std.debug.print("UNEXPECTED:{d}\n", .{caseSsubOvfMinI32(rt(i32, std.math.minInt(i32)))});
        return;
    }
    if (std.mem.eql(u8, name, "ssub_ovf_min_i64")) {
        std.debug.print("UNEXPECTED:{d}\n", .{caseSsubOvfMinI64(rt(i64, std.math.minInt(i64)))});
        return;
    }
    if (std.mem.eql(u8, name, "umul_ovf_u64")) {
        std.debug.print("UNEXPECTED:{d}\n", .{caseUmulOvfU64(rt(u64, 1 << 32), rt(u64, 1 << 32))});
        return;
    }
    if (std.mem.eql(u8, name, "slice_oob_at_len")) {
        std.debug.print("UNEXPECTED:{d}\n", .{caseSliceOobAtLen(slice, rt(usize, 4))});
        return;
    }
    if (std.mem.eql(u8, name, "slice_oob_plus1")) {
        std.debug.print("UNEXPECTED:{d}\n", .{caseSliceOobPlus1(slice, rt(usize, 3))});
        return;
    }
    if (std.mem.eql(u8, name, "enum_invalid_dense")) {
        std.debug.print("UNEXPECTED:{d}\n", .{@backingInt(caseEnumInvalidDense(rt(u8, 3)))});
        return;
    }
    if (std.mem.eql(u8, name, "enum_invalid_sparse")) {
        std.debug.print("UNEXPECTED:{d}\n", .{@backingInt(caseEnumInvalidSparse(rt(u32, 5)))});
        return;
    }
    if (std.mem.eql(u8, name, "enum_invalid_signed")) {
        std.debug.print("UNEXPECTED:{d}\n", .{@backingInt(caseEnumInvalidSigned(rt(i8, -2)))});
        return;
    }
    if (std.mem.eql(u8, name, "align_bad_ptr_cast")) {
        var buf: [32]u8 align(8) = @splat(0x55);
        std.mem.doNotOptimizeAway(&buf);
        std.debug.print("UNEXPECTED:{d}\n", .{caseAlignBadPtrCast(&buf, rt(usize, 4))});
        return;
    }
    if (std.mem.eql(u8, name, "trans_rel_le_le_trap")) {
        std.debug.print("UNEXPECTED:{d}\n", .{caseTransRelLeLeTrap(slice, rt(usize, 4), rt(usize, 4), rt(usize, 4))});
        return;
    }

    // --- 8 MUST-SUCCEED cases ---
    if (std.mem.eql(u8, name, "ok_uadd_lt_guard")) {
        const v = caseOkUaddLtGuard(rt(u64, std.math.maxInt(u64) - 1), rt(u64, std.math.maxInt(u64)));
        std.debug.print("OK:{d}\n", .{v});
        return;
    }
    if (std.mem.eql(u8, name, "ok_usub_ge_guard")) {
        const v = caseOkUsubGeGuard(rt(u64, 42), rt(u64, 42));
        std.debug.print("OK:{d}\n", .{v});
        return;
    }
    if (std.mem.eql(u8, name, "ok_usub_ascii_shift")) {
        var sum: u64 = 0;
        var c: u8 = '0';
        while (c <= '9') : (c += 1) {
            sum += caseOkUsubAsciiShift(rt(u8, c));
        }
        std.debug.print("OK:{d}\n", .{sum});
        return;
    }
    if (std.mem.eql(u8, name, "ok_sadd_lt_guard")) {
        const v1 = caseOkSaddLtGuard(rt(i32, std.math.minInt(i32)), rt(i32, std.math.maxInt(i32)));
        const v2 = caseOkSaddLtGuard(rt(i32, std.math.maxInt(i32) - 1), rt(i32, std.math.maxInt(i32)));
        std.debug.print("OK:{d},{d}\n", .{ v1, v2 });
        return;
    }
    if (std.mem.eql(u8, name, "ok_ssub_gt_guard")) {
        const v = caseOkSsubGtGuard(rt(i32, std.math.minInt(i32) + 1), rt(i32, std.math.minInt(i32)));
        std.debug.print("OK:{d}\n", .{v});
        return;
    }
    if (std.mem.eql(u8, name, "ok_umul_u32_wide")) {
        const v = caseOkUmulU32Wide(rt(u32, std.math.maxInt(u32)), rt(u32, std.math.maxInt(u32)));
        std.debug.print("OK:{d}\n", .{v});
        return;
    }
    if (std.mem.eql(u8, name, "ok_slice_loop")) {
        const v1 = caseOkSliceLoop(slice);
        const v2 = caseOkSliceLoop(slice[0..0]);
        std.debug.print("OK:{d},{d}\n", .{ v1, v2 });
        return;
    }
    if (std.mem.eql(u8, name, "ok_enum_valid")) {
        const v = caseOkEnumValid(rt(u8, 2), rt(u32, 0xffff), rt(i8, -1));
        std.debug.print("OK:{d}\n", .{v});
        return;
    }
    if (std.mem.eql(u8, name, "ok_undef_poison_store_safe")) {
        const v = caseOkUndefPoisonStoreSafe();
        std.debug.print("OK:0x{x:0>2}\n", .{v});
        return;
    }
    if (std.mem.eql(u8, name, "ok_undef_poison_blk")) {
        const v = caseOkUndefPoisonBlk();
        std.debug.print("OK:0x{x:0>2}\n", .{v});
        return;
    }
    if (std.mem.eql(u8, name, "ok_undef_poison_partial_struct")) {
        const v = caseOkUndefPoisonPartialStruct(rt(u64, 123));
        std.debug.print("OK:0x{x:0>2}\n", .{v});
        return;
    }
    if (std.mem.eql(u8, name, "ok_swap_widen_safe")) {
        const v = caseOkSwapWidenSafe(rt(u64, 7));
        std.debug.print("OK:{d}\n", .{v});
        return;
    }

    return error.UnknownCase;
}
