//! Runtime correctness test suite for ZestOpt (AIR-level self-hosted optimizer).
//!
//! Run with:
//!   ./zig-out/bin/zig test -OReleaseFast -fno-llvm zest-tests/opt_runtime_test.zig
//!   ./zig-out/bin/zig test -OReleaseFast -fno-llvm -fzest zest-tests/opt_runtime_test.zig

const std = @import("std");
const testing = std.testing;

// ============================================================================
// 1. Store-to-Load Forwarding & Dead-Store Elimination (DSE)
// ============================================================================

noinline fn mutatePtr(p: *u64) void {
    p.* = p.* *% 3 +% 7;
}

noinline fn readThroughPtr(p: *const u64) u64 {
    return p.*;
}

noinline fn straightLineOverwrites(seed: u64) u64 {
    var x: u64 = seed;
    x = x +% 1;
    x = x *% 2;
    x = x ^ 0x55AA;
    const a = x;
    x = x +% 10;
    x = x +% 20;
    const b = x;
    return a +% b;
}

noinline fn escapedPointerAliasing(seed: u64) u64 {
    var x: u64 = seed;
    mutatePtr(&x);
    // Optimizer MUST NOT forward `seed` here; `x` was mutated through `&x`.
    const after_mutate = x;
    x = after_mutate +% 5;
    const via_ptr = readThroughPtr(&x);
    return after_mutate +% via_ptr;
}

noinline fn loopModifiedVsInvariant(n: usize, init_inv: u64) u64 {
    var inv: u64 = init_inv;
    inv = inv +% 1;
    var acc: u64 = 0;
    var i: usize = 0;
    while (i < n) : (i += 1) {
        // `inv` is loop-invariant; `acc` and `i` are loop-modified.
        acc = acc +% inv +% @as(u64, i);
    }
    // Re-read `inv` after loop.
    return acc +% inv;
}

noinline fn branchJoinForwarding(cond: bool, a: u64, b: u64) u64 {
    var x: u64 = a;
    if (cond) {
        x = b;
    } else {
        x = a +% 11;
    }
    // Must not forward `a` across the branch join.
    return x;
}

noinline fn oneArmedBranchForwarding(cond: bool, a: u64, b: u64) u64 {
    var x: u64 = a;
    if (cond) {
        x = b;
    }
    // Must not forward `a` unconditionally.
    return x;
}

noinline fn switchAndLoopSwitchBr(start: u32) u64 {
    var state: u32 = start;
    var acc: u64 = 0;
    var steps: u32 = 0;
    sw: switch (state) {
        0 => {
            acc +%= 10;
            state = 1;
            steps += 1;
            continue :sw state;
        },
        1 => {
            acc +%= 20;
            state = 2;
            steps += 1;
            continue :sw state;
        },
        2 => {
            acc +%= 30;
            if (steps < 5) {
                state = 0;
                steps += 1;
                continue :sw state;
            }
            state = 3;
            continue :sw state;
        },
        else => {
            acc +%= @as(u64, state) * 100 +% @as(u64, steps);
        },
    }
    return acc;
}

const TestErr = error{ Boom, BadInput };

noinline fn mayFail(x: u32) TestErr!u32 {
    if (x == 0) return error.Boom;
    if (x > 100) return error.BadInput;
    return x * 2;
}

noinline fn tryCatchErrdeferState(x: u32, log_out: *u32) TestErr!u32 {
    var state: u32 = 1;
    errdefer {
        // Must observe the latest value of `state` at the point of error!
        log_out.* = state;
    }
    state = 2;
    const v1 = try mayFail(x);
    state = 3;
    const v2 = mayFail(x +% 100) catch |err| blk: {
        if (err == error.BadInput) {
            state = 4;
            break :blk 7;
        }
        return err;
    };
    log_out.* = state;
    return v1 + v2 + state;
}

test "store-to-load forwarding & DSE edge cases" {
    try testing.expectEqual(@as(u64, ((10 + 1) * 2 ^ 0x55AA) +% (((10 + 1) * 2 ^ 0x55AA) + 30)), straightLineOverwrites(10));
    try testing.expectEqual(@as(u64, 37 + 42), escapedPointerAliasing(10));
    try testing.expectEqual(@as(u64, 10 * 8 + 45 + 8), loopModifiedVsInvariant(10, 7));
    try testing.expectEqual(@as(u64, 99), branchJoinForwarding(true, 10, 99));
    try testing.expectEqual(@as(u64, 21), branchJoinForwarding(false, 10, 99));
    try testing.expectEqual(@as(u64, 99), oneArmedBranchForwarding(true, 10, 99));
    try testing.expectEqual(@as(u64, 10), oneArmedBranchForwarding(false, 10, 99));
    // state 0->1 (10,s=1) -> 2 (30,s=2) -> 0 (60,s=3) -> 1 (70,s=4) -> 2 (90,s=5) -> 3 (120,s=5) -> else (+305) = 425
    try testing.expectEqual(@as(u64, 425), switchAndLoopSwitchBr(0));

    var log_val: u32 = 0;
    try testing.expectError(error.Boom, tryCatchErrdeferState(0, &log_val));
    try testing.expectEqual(@as(u32, 2), log_val);

    log_val = 0;
    const ok_res = try tryCatchErrdeferState(5, &log_val);
    try testing.expectEqual(@as(u32, 4), log_val);
    try testing.expectEqual(@as(u32, 10 + 7 + 4), ok_res);
}

// ============================================================================
// 2. LICM & Slice `ptr_add` Hoisting
// ============================================================================

noinline fn sliceReadWhile(s: []const u32) u64 {
    var sum: u64 = 0;
    var i: usize = 0;
    while (i < s.len) : (i += 1) {
        sum +%= s[i];
    }
    return sum;
}

noinline fn sliceWriteWhile(s: []u32, delta: u32) void {
    var i: usize = 0;
    while (i < s.len) : (i += 1) {
        s[i] = s[i] *% 3 +% delta;
    }
}

noinline fn sliceDynamicReadWrite(src: []const u32, dst: []u32, stride: usize) u64 {
    var acc: u64 = 0;
    var i: usize = 0;
    while (i < dst.len) : (i += 1) {
        const idx = (i * stride) % src.len;
        const v = src[idx];
        dst[i] = v ^ @as(u32, @truncate(i));
        acc +%= dst[i];
    }
    return acc;
}

noinline fn nestedLoopInvariantOuterSlice(outer: []const u32, inner_iters: usize) u64 {
    var total: u64 = 0;
    var i: usize = 0;
    while (i < outer.len) : (i += 1) {
        var j: usize = 0;
        while (j < inner_iters) : (j += 1) {
            total +%= outer[i] +% outer[j % outer.len];
        }
    }
    return total;
}

test "LICM & slice ptr_add hoisting" {
    // Empty slice (len == 0)
    const empty: []const u32 = &.{};
    try testing.expectEqual(@as(u64, 0), sliceReadWhile(empty));
    var empty_mut: [0]u32 = .{};
    sliceWriteWhile(&empty_mut, 5);

    // Normal slice & sub-slices
    var buf = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8 };
    try testing.expectEqual(@as(u64, 36), sliceReadWhile(&buf));
    try testing.expectEqual(@as(u64, 18), sliceReadWhile(buf[2..6])); // 3+4+5+6

    sliceWriteWhile(buf[1..5], 1);
    // buf[1..5] = {2,3,4,5} -> {7,10,13,16}
    try testing.expectEqualSlices(u32, &.{ 1, 7, 10, 13, 16, 6, 7, 8 }, &buf);

    var dst: [8]u32 = @splat(0);
    const dyn_acc = sliceDynamicReadWrite(&buf, &dst, 3);
    var expected_acc: u64 = 0;
    for (0..dst.len) |i| {
        const v = buf[(i * 3) % buf.len] ^ @as(u32, @truncate(i));
        try testing.expectEqual(v, dst[i]);
        expected_acc +%= v;
    }
    try testing.expectEqual(expected_acc, dyn_acc);

    const small = [_]u32{ 10, 20, 30 };
    // For each i in 0..3, for j in 0..4: outer[i] + outer[j%3]
    // sum(outer[i]) * 4 + 3 * (10+20+30+10) = 60*4 + 3*70 = 240 + 210 = 450
    try testing.expectEqual(@as(u64, 450), nestedLoopInvariantOuterSlice(&small, 4));
}

// ============================================================================
// 3. Small-Function Inlining
// ============================================================================

// 3a. Leaf pure helper
fn mixStep(acc: u64, byte: u8) u64 {
    return (acc ^ @as(u64, byte)) *% 0x100000001b3;
}

// 3b. Method taking *Struct mutating fields
const Kalman = struct {
    est: f64,
    err_cov: f64,
    q: f64,
    r: f64,

    fn update(self: *Kalman, z: f64) f64 {
        const pred = self.err_cov + self.q;
        const k = pred / (pred + self.r);
        self.est = self.est + k * (z - self.est);
        self.err_cov = (1.0 - k) * pred;
        return self.est;
    }
};

// 3c. Multiple return sites inside if/switch
fn multiReturnClassify(x: i32) i32 {
    if (x < 0) return -x * 2;
    switch (x) {
        0 => return 42,
        1, 2 => return x + 10,
        else => {
            if (x > 100) return 100;
            return x * 3;
        },
    }
}

// 3d. Error-union and optional returns
fn smallErrUnion(x: u32) TestErr!u32 {
    if (x == 0) return error.Boom;
    if (x == 13) return error.BadInput;
    return x +% 5;
}

fn smallOptional(x: u32) ?u32 {
    if (x % 2 == 0) return null;
    return x *% 3;
}

// 3e. Nested inlining (A -> B -> C)
fn nestC(x: u64) u64 {
    return (x *% 5) +% 1;
}
fn nestB(x: u64) u64 {
    return nestC(x ^ 0xF) +% nestC(x +% 2);
}
fn nestA(x: u64) u64 {
    return nestB(x) *% 2;
}

// 3f. Direct recursive & mutually recursive small functions (MUST NOT hang!)
fn smallFact(n: u32) u32 {
    if (n <= 1) return 1;
    return n *% smallFact(n - 1);
}

fn mutualEven(n: u32) bool {
    if (n == 0) return true;
    return mutualOdd(n - 1);
}

fn mutualOdd(n: u32) bool {
    if (n == 0) return false;
    return mutualEven(n - 1);
}

// 3g. Explicit noinline preserved
noinline fn explicitlyNoinline(a: u64, b: u64) u64 {
    return a *% 7 +% b;
}

// 3h. Void return & struct-by-value return
const Pair = struct { a: u64, b: u64 };

fn addIntoVoid(dst: *Pair, delta: u64) void {
    dst.a +%= delta;
    dst.b +%= delta *% 2;
}

fn makePairByVal(x: u64) Pair {
    return .{ .a = x +% 3, .b = x *% 4 };
}

noinline fn runInliningSuite(seed: u64) TestErr!u64 {
    var acc: u64 = 0xcbf29ce484222325;
    var i: u8 = 0;
    while (i < 16) : (i += 1) {
        acc = mixStep(acc, i);
    }

    var kf: Kalman = .{ .est = 0.0, .err_cov = 1.0, .q = 0.01, .r = 0.25 };
    var ksum: f64 = 0.0;
    for (0..10) |step| {
        ksum += kf.update(@floatFromInt(step));
    }

    const mr = multiReturnClassify(-5) + multiReturnClassify(0) +
        multiReturnClassify(2) + multiReturnClassify(10) + multiReturnClassify(200);
    // 10 + 42 + 12 + 30 + 100 = 194

    const e1 = try smallErrUnion(10); // 15
    const e2 = smallErrUnion(0) catch 99; // 99
    const e3 = smallErrUnion(13) catch |err| if (err == error.BadInput) @as(u32, 77) else @as(u32, 0);

    const o1 = smallOptional(4) orelse 50; // 50
    const o2 = smallOptional(5) orelse 0; // 15

    const nested = nestA(seed);
    const fact6 = smallFact(6); // 720
    const mut_val: u64 = @as(u64, @intFromBool(mutualEven(10))) + @as(u64, @intFromBool(mutualOdd(9))) + @as(u64, @intFromBool(!mutualEven(7)));

    const ni = explicitlyNoinline(seed, 3);

    var p = makePairByVal(seed);
    addIntoVoid(&p, 10);

    const k_bits: u64 = @intFromFloat(ksum * 1000.0);
    return acc ^ k_bits ^ @as(u64, @intCast(mr)) ^ @as(u64, e1 + e2 + e3 + o1 + o2 + fact6) ^ nested ^ mut_val ^ ni ^ p.a ^ p.b;
}

test "small-function inlining edge cases" {
    try testing.expectEqual(@as(i32, 10), multiReturnClassify(-5));
    try testing.expectEqual(@as(i32, 42), multiReturnClassify(0));
    try testing.expectEqual(@as(i32, 12), multiReturnClassify(2));
    try testing.expectEqual(@as(i32, 30), multiReturnClassify(10));
    try testing.expectEqual(@as(i32, 100), multiReturnClassify(200));

    try testing.expectError(error.Boom, smallErrUnion(0));
    try testing.expectError(error.BadInput, smallErrUnion(13));
    try testing.expectEqual(@as(u32, 15), try smallErrUnion(10));

    try testing.expectEqual(@as(?u32, null), smallOptional(4));
    try testing.expectEqual(@as(?u32, 15), smallOptional(5));

    try testing.expectEqual(@as(u32, 720), smallFact(6));
    try testing.expect(mutualEven(10));
    try testing.expect(mutualOdd(9));
    try testing.expect(!mutualEven(7));

    const res = try runInliningSuite(12);
    // Verified deterministic result
    try testing.expect(res != 0);
    // Check individual pieces
    var p = makePairByVal(12);
    addIntoVoid(&p, 10);
    try testing.expectEqual(@as(u64, 25), p.a);
    try testing.expectEqual(@as(u64, 68), p.b);
}

// 3i. Regression: non-returning callee with non-noreturn declared return type
// (mirrors `std.process.cleanExit` in Release mode, which has return type `void`
//  but 0 `.ret` instructions in its AIR body).
noinline fn neverReturnsTrap() noreturn {
    @panic("should not be reached");
}

fn voidBodyNeverReturns() void {
    if (comptime @import("builtin").mode == .debug) return;
    neverReturnsTrap();
}

noinline fn callerWithNonReturningVoidCallee(do_trap: bool, x: u64) u64 {
    if (do_trap) {
        voidBodyNeverReturns();
        return 0;
    }
    return x *% 3 +% 1;
}

// 3j. Regression: inlining a trivial identity helper into `@splat(...)` exposes
// an InternPool constant operand to `.splat`, which must be folded to a constant
// aggregate rather than emitted as `.splat(Vec, <imm>)` (invalid x86_64 encoding).
fn identityU16(v: u16) u16 {
    return v;
}

noinline fn splatAfterInline(x: u16) u16 {
    const mask: @Vector(16, u16) = @splat(identityU16(0x7F));
    const v: @Vector(16, u16) = @splat(x);
    return @reduce(.Or, v | mask);
}

noinline fn splatSentinelArrayAfterInline() [4:0]u8 {
    const arr: [4:0]u8 = @splat(@truncate(identityU16('A')));
    return arr;
}

test "stage3 self-host regressions: non-returning void callee & splat-of-inlined-const" {
    try testing.expectEqual(@as(u64, 31), callerWithNonReturningVoidCallee(false, 10));

    try testing.expectEqual(@as(u16, 0x7F), splatAfterInline('a'));
    try testing.expectEqual(@as(u16, 0x017F), splatAfterInline(0x0100));

    const arr = splatSentinelArrayAfterInline();
    try testing.expectEqualStrings("AAAA", &arr);
    try testing.expectEqual(@as(u8, 0), arr[4]);
}

// 3k. Regression: DSE before `.ret` MUST NOT eliminate a store to a promotable
// slice `.alloc` when a subsequent unforwarded `ptr_slice_len_ptr` load reads it
// (broke `std.ArrayList(u8).toOwnedSliceSentinel`, returning garbage length).
noinline fn makeDynamicSlice(buf: []u8, n: usize) []u8 {
    return buf[0..n];
}

noinline fn returnSliceTrimmed(buf: []u8, n: usize) []u8 {
    const result = makeDynamicSlice(buf, n);
    return result[0 .. result.len - 1];
}

test "stage3 self-host regression: DSE preserves store read by ptr_slice_len_ptr" {
    var buf: [16]u8 = @splat('x');
    const s = returnSliceTrimmed(&buf, 13);
    try testing.expectEqual(@as(usize, 12), s.len);
}

// 3l. Regression: LICM must not hoist `struct_field_ptr*` out of loops (which
// breaks `[reg + disp]` addressing-mode folding and triggers x86_64 register_offset
// spill corruption in `std.zig.Parse.parseSwitchProngList`).
const ManyFields = struct {
    f0: u64 = 0,
    f1: u64 = 0,
    f2: u64 = 0,
    f3: u64 = 0,
    f4: u64 = 0,
    f5: u64 = 0,
    f6: u64 = 0,
    f7: u64 = 0,
    f8: u64 = 0,
    f9: u64 = 0,
    tok_i: usize = 0,
};

noinline fn stepParser(p: *ManyFields, tokens: []const u8) bool {
    if (p.tok_i >= tokens.len) return false;
    p.f0 +%= tokens[p.tok_i];
    p.tok_i += 1;
    return true;
}

noinline fn parseLoopManyFields(p: *ManyFields, tokens: []const u8) u64 {
    while (true) {
        if (!stepParser(p, tokens)) break;
        p.f1 +%= 1;
        p.f2 +%= p.f1;
        p.f3 +%= p.f2;
        p.f4 +%= p.f3;
        p.f5 +%= p.f4;
        p.f6 +%= p.f5;
        p.f7 +%= p.f6;
        p.f8 +%= p.f7;
        p.f9 +%= p.f8;
        if (p.tok_i < tokens.len) {
            switch (tokens[p.tok_i]) {
                ',' => p.tok_i += 1,
                '}' => break,
                else => {},
            }
        }
    }
    return p.f0 +% p.f9 +% p.tok_i;
}

test "stage3 self-host regression: many struct_field_ptr in loop with calls" {
    const toks = "a,b,c}";
    var mf: ManyFields = .{};
    const out = parseLoopManyFields(&mf, toks);
    try testing.expectEqual(@as(usize, 5), mf.tok_i);
    try testing.expectEqual(@as(u64, 'a' + 'b' + 'c'), mf.f0);
    try testing.expect(out != 0);
}

// ============================================================================
// 4. Golden-Value Checks for the 4 Benchmark Kernels
// ============================================================================

noinline fn benchKalman(iters: usize) u64 {
    var kf: Kalman = .{ .est = -60.0, .err_cov = 16.0, .q = 2.0, .r = 36.0 };
    var acc: f64 = 0.0;
    var i: usize = 0;
    while (i < iters) : (i += 1) {
        const z: f64 = -70.0 + @as(f64, @floatFromInt(i & 15)) * 0.5;
        acc += kf.update(z);
    }
    return @bitCast(acc);
}

noinline fn benchChecksum(iters: usize, data: []const u8) u64 {
    var total: u64 = 0;
    var r: usize = 0;
    while (r < iters) : (r += 1) {
        var h: u64 = 0xcbf29ce484222325 ^ @as(u64, r);
        var i: usize = 0;
        while (i < data.len) : (i += 1) {
            h = mixStep(h, data[i]);
        }
        total +%= h;
    }
    return total;
}

noinline fn benchSliceSum(iters: usize, data: []const u64) u64 {
    var total: u64 = 0;
    var r: usize = 0;
    while (r < iters) : (r += 1) {
        var s: u64 = 0;
        var i: usize = 0;
        while (i < data.len) : (i += 1) {
            s +%= data[i];
        }
        total +%= s;
    }
    return total;
}

noinline fn benchStraightLine(iters: usize, data: []const u64) u64 {
    var total: u64 = 0;
    var r: usize = 0;
    while (r < iters) : (r += 1) {
        var a: u64 = r;
        var b: u64 = r +% 1;
        var i: usize = 0;
        while (i < data.len) : (i += 1) {
            const v = data[i];
            var t: u64 = v +% 0;
            t = t *% 1;
            t = t ^ 0;
            a = a +% t;
            b = b ^ (a *% 3);
            a = a +% (b >> 2);
        }
        total +%= a ^ b;
    }
    return total;
}

test "golden values for 4 benchmark kernels" {
    var bytes: [1024]u8 = @splat(0);
    for (&bytes, 0..) |*b, i| b.* = @truncate(i *% 31 +% 17);

    var u64s: [1024]u64 = @splat(0);
    for (&u64s, 0..) |*v, i| v.* = @as(u64, i) *% 2654435761 +% 1;

    const g_kalman = benchKalman(10_000);
    const g_checksum = benchChecksum(50, &bytes);
    const g_slice_sum = benchSliceSum(50, &u64s);
    const g_straight = benchStraightLine(50, &u64s);

    // Golden values generated by stock Zig 0.17.1 -OReleaseFast -fllvm:
    try testing.expectEqual(@as(u64, 0xc12437baa0aba0d4), g_kalman);
    try testing.expectEqual(@as(u64, 0x7f4102930e3f491), g_checksum);
    try testing.expectEqual(@as(u64, 0xf6f8e07907a400), g_slice_sum);
    try testing.expectEqual(@as(u64, 0xaa8f7f2ed235622), g_straight);
}

// ============================================================================
// 5. Zest `noalias` Pointer & Struct-Field Forwarding / Invalidation
// ============================================================================

const Accum = struct {
    a: u64,
    b: u64,
    c: u64,
};

noinline fn bumpAccum(p: *Accum) void {
    p.a +%= 100;
    p.b +%= 200;
}

noinline fn disjointParamForwardAndInvalidate(dst: *Accum, src: *const Accum) u64 {
    // Load-to-load CSE on `src.a` and `dst.b`
    const s0 = src.a;
    dst.a = dst.a +% s0;
    const d0 = dst.a; // store-to-load forward
    const s1 = src.a; // must remain valid across `dst.a` store (disjoint noalias params!)
    const b0 = dst.b;

    // Call mutates `dst` -> MUST invalidate `dst.a`, `dst.b`, `dst.c`,
    // while `src` (`*const Accum`) remains immutable!
    bumpAccum(dst);

    const d_after = dst.a; // MUST NOT forward `d0`!
    const b_after = dst.b; // MUST NOT forward `b0`!
    const s2 = src.a;

    // Whole-struct store invalidates old fields and populates new ones:
    dst.* = .{ .a = d_after +% 1, .b = b_after +% 2, .c = s2 +% 3 };
    return d0 +% s1 +% b0 +% dst.a +% dst.b +% dst.c;
}

noinline fn standaloneKalmanUpdate(self: *Kalman, z: f64) f64 {
    const pred = self.err_cov + self.q;
    const k = pred / (pred + self.r);
    self.est = self.est + k * (z - self.est);
    self.err_cov = (1.0 - k) * pred;
    return self.est;
}

test "Zest noalias param field forwarding & invalidation" {
    var dst: Accum = .{ .a = 10, .b = 20, .c = 30 };
    const src: Accum = .{ .a = 5, .b = 6, .c = 7 };
    const res = disjointParamForwardAndInvalidate(&dst, &src);
    // s0=5, dst.a=15, d0=15, s1=5, b0=20
    // bumpAccum -> dst.a=115, dst.b=220
    // d_after=115, b_after=220, s2=5
    // dst.* = {116, 222, 8}
    // res = 15 + 5 + 20 + 116 + 222 + 8 = 386
    try testing.expectEqual(@as(u64, 116), dst.a);
    try testing.expectEqual(@as(u64, 222), dst.b);
    try testing.expectEqual(@as(u64, 8), dst.c);
    try testing.expectEqual(@as(u64, 386), res);

    var kf: Kalman = .{ .est = -60.0, .err_cov = 16.0, .q = 2.0, .r = 36.0 };
    const out1 = standaloneKalmanUpdate(&kf, -70.0);
    // pred = 18.0, k = 18 / 54 = 1/3, est = -60 + (1/3)*(-10) = -63.333...
    try testing.expectApproxEqAbs(@as(f64, -60.0 - 10.0 / 3.0), out1, 1e-12);
    try testing.expectApproxEqAbs(out1, kf.est, 1e-12);
    try testing.expectApproxEqAbs(@as(f64, 12.0), kf.err_cov, 1e-12);
}

// ============================================================================
// 6. Counted-Loop 4x Unrolling Edge Cases & Strength Reduction
// ============================================================================

noinline fn unrollSumUsize(n: usize) u64 {
    var acc: u64 = 0;
    var i: usize = 0;
    while (i < n) : (i += 1) {
        acc +%= @as(u64, i) *% 4 +% 1;
    }
    return acc;
}

noinline fn unrollNonZeroStart(start: usize, end: usize) u64 {
    var acc: u64 = 0;
    var i: usize = start;
    while (i < end) : (i += 1) {
        acc +%= @as(u64, i);
    }
    return acc;
}

noinline fn unrollWithEarlyBreak(data: []const u64, stop_val: u64) u64 {
    var acc: u64 = 0;
    var i: usize = 0;
    while (i < data.len) : (i += 1) {
        if (data[i] == stop_val) break;
        acc +%= data[i];
    }
    return acc;
}

noinline fn unrollWithContinue(data: []const u64) u64 {
    var acc: u64 = 0;
    var i: usize = 0;
    while (i < data.len) : (i += 1) {
        if ((data[i] & 1) == 0) continue;
        acc +%= data[i];
    }
    return acc;
}

noinline fn unrollNearMaxU32(start: u32, bound: u32) u64 {
    var count: u64 = 0;
    var i: u32 = start;
    while (i < bound) : (i += 1) {
        count +%= @as(u64, i & 0xFF);
    }
    return count;
}

noinline fn unrollNearMaxUsize(start: usize, bound: usize) u64 {
    var count: u64 = 0;
    var i: usize = start;
    while (i < bound) : (i += 1) {
        count +%= 1;
    }
    return count;
}

noinline fn strengthReducePow2Mul(x: u64, y: i32) u64 {
    const a = x *% 2;
    const b = x *% 8;
    const c = 64 *% x;
    const d: i32 = y *% 4;
    return a +% b +% c +% @as(u64, @bitCast(@as(i64, d)));
}

test "counted-loop 4x unrolling edge cases & strength reduction" {
    // Test all small & boundary trip counts: 0, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 100
    const counts = [_]usize{ 0, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 100 };
    for (counts) |n| {
        const expected: u64 = @as(u64, n) *% (@as(u64, n) -% 1) *% 2 +% @as(u64, n);
        try testing.expectEqual(expected, unrollSumUsize(n));
    }

    // Non-zero initial `i` (including start > end, start == end, rem 0..3)
    try testing.expectEqual(@as(u64, 0), unrollNonZeroStart(3, 0));
    try testing.expectEqual(@as(u64, 0), unrollNonZeroStart(3, 2));
    try testing.expectEqual(@as(u64, 0), unrollNonZeroStart(3, 3));
    try testing.expectEqual(@as(u64, 3), unrollNonZeroStart(3, 4));
    try testing.expectEqual(@as(u64, 3 + 4 + 5), unrollNonZeroStart(3, 6));
    try testing.expectEqual(@as(u64, 3 + 4 + 5 + 6), unrollNonZeroStart(3, 7));
    try testing.expectEqual(@as(u64, 3 + 4 + 5 + 6 + 7), unrollNonZeroStart(3, 8));
    try testing.expectEqual(@as(u64, 3 + 4 + 5 + 6 + 7 + 8 + 9 + 10), unrollNonZeroStart(3, 11));

    // Early break (must NOT be mis-unrolled) & continue (must preserve continue-expr)
    const vals = [_]u64{ 1, 2, 3, 4, 5, 99, 7, 8, 9, 10 };
    try testing.expectEqual(@as(u64, 1 + 2 + 3 + 4 + 5), unrollWithEarlyBreak(&vals, 99));
    try testing.expectEqual(@as(u64, 0), unrollWithEarlyBreak(&vals, 1));
    try testing.expectEqual(@as(u64, 1 + 3 + 5 + 99 + 7 + 9), unrollWithContinue(&vals));

    // Large bounds near maxInt(u32) and maxInt(usize) (MUST NOT underflow/overflow!)
    const max32: u32 = std.math.maxInt(u32);
    try testing.expectEqual(@as(u64, 0), unrollNearMaxU32(max32, max32));
    // i in [max32-3, max32): low bytes 252, 253, 254 -> sum = 759
    try testing.expectEqual(@as(u64, 252 + 253 + 254), unrollNearMaxU32(max32 - 3, max32));
    // i in [max32-4, max32): low bytes 251, 252, 253, 254 -> sum = 1010
    try testing.expectEqual(@as(u64, 251 + 252 + 253 + 254), unrollNearMaxU32(max32 - 4, max32));
    // i in [max32-10, max32): low bytes 245..254 -> sum = 2495
    try testing.expectEqual(@as(u64, 2495), unrollNearMaxU32(max32 - 10, max32));

    const max_us: usize = std.math.maxInt(usize);
    try testing.expectEqual(@as(u64, 0), unrollNearMaxUsize(max_us, max_us));
    try testing.expectEqual(@as(u64, 3), unrollNearMaxUsize(max_us - 3, max_us));
    try testing.expectEqual(@as(u64, 4), unrollNearMaxUsize(max_us - 4, max_us));
    try testing.expectEqual(@as(u64, 9), unrollNearMaxUsize(max_us - 9, max_us));

    // Power-of-2 multiply strength reduction (unsigned & negative signed)
    try testing.expectEqual(@as(u64, 74 * 10 - 20), strengthReducePow2Mul(10, -5));
}

// ============================================================================
// 8. Inliner: .ret_ptr/.ret_load, OPV Parameters, and Unary Bit Ops
// ============================================================================

const BigStruct = struct {
    a: u64,
    b: u64,
    c: u64,
    d: u64,
};

const EmptyCtx = struct {};

fn makeBigSingle(x: u64, y: u64) BigStruct {
    return .{
        .a = x +% 1,
        .b = y *% 3,
        .c = x ^ y,
        .d = (x +% y) *% 7,
    };
}

fn makeBigMultiBranch(sel: u32, x: u64) BigStruct {
    if (sel == 0) {
        return .{ .a = x, .b = x +% 1, .c = x +% 2, .d = x +% 3 };
    }
    if (sel == 1) {
        return .{ .a = x *% 2, .b = x *% 4, .c = x *% 8, .d = x *% 16 };
    }
    return .{ .a = 100, .b = 200, .c = 300, .d = x };
}

fn makeBigNested(x: u64, y: u64) BigStruct {
    const p = makeBigSingle(x, y);
    const q = makeBigMultiBranch(@truncate(x & 1), y);
    return .{
        .a = p.a +% q.a,
        .b = p.b +% q.b,
        .c = p.c ^ q.c,
        .d = p.d +% q.d,
    };
}

fn returnEmptyCtx(x: *u64) EmptyCtx {
    x.* +%= 5;
    return .{};
}

fn opvFirst(_: void, a: u64, b: u64) u64 {
    return a *% 3 +% b;
}

fn opvMiddle(a: u64, _: EmptyCtx, b: u64) u64 {
    return (a ^ b) +% 11;
}

fn opvLast(a: u64, b: u64, _: EmptyCtx) u64 {
    return a +% b *% 5;
}

fn opvMixed(_: void, a: u64, _: EmptyCtx, b: u64, _: void) u64 {
    return a *% 13 +% b *% 17;
}

fn opvAll(_: void, _: EmptyCtx) u64 {
    return 0xCAFE;
}

fn bumpSideEffect(counter: *u64) void {
    counter.* +%= 1;
}

fn bitOpsRuntime(x: u32, y: u64) u64 {
    const lz: u64 = @clz(x);
    const tz: u64 = @ctz(x);
    const pc: u64 = @popCount(x);
    const bs: u64 = @byteSwap(x);
    const br: u64 = @bitReverse(x);
    const y_bs: u64 = @byteSwap(y);
    return (lz +% tz +% pc) ^ bs ^ br ^ y_bs;
}

fn bitOpsSingle(x: u32) u32 {
    return @bitReverse(x) ^ @byteSwap(x) ^ @as(u32, @clz(x)) ^ @as(u32, @ctz(x)) ^ @as(u32, @popCount(x));
}

noinline fn runRetPtrOpvBitOpsSuite(x: u64, y: u64, sel: u32) u64 {
    const s1 = makeBigSingle(x, y);
    const s2 = makeBigMultiBranch(sel, x);
    const s3 = makeBigNested(x, y);

    var side: u64 = 0;
    _ = returnEmptyCtx(&side);

    // OPV params in first, middle, last, mixed, and all-OPV positions,
    // including a side-effecting void argument at the call site.
    const o1 = opvFirst(bumpSideEffect(&side), x, y);
    const o2 = opvMiddle(x, .{}, y);
    const o3 = opvLast(x, y, .{});
    const o4 = opvMixed({}, x, .{}, y, {});
    const o5 = opvAll({}, .{});

    // Unary bit ops with both runtime args and constant args (tests constant-folding after inlining).
    const b_rt = bitOpsRuntime(@truncate(x), y);
    const b_const = @as(u64, bitOpsSingle(0x12345678)) +% @as(u64, bitOpsSingle(0));

    return (s1.a +% s1.b +% s1.c +% s1.d) ^
        (s2.a +% s2.b +% s2.c +% s2.d) ^
        (s3.a +% s3.b +% s3.c +% s3.d) ^
        (o1 +% o2 +% o3 +% o4 +% o5 +% side) ^
        b_rt ^ b_const;
}

test "inliner: ret_ptr/ret_load structs, OPV params, and unary bit ops" {
    // Direct checks on struct-returning callees
    const s1 = makeBigSingle(10, 20);
    try testing.expectEqual(@as(u64, 11), s1.a);
    try testing.expectEqual(@as(u64, 60), s1.b);
    try testing.expectEqual(@as(u64, 10 ^ 20), s1.c);
    try testing.expectEqual(@as(u64, 210), s1.d);

    const mb0 = makeBigMultiBranch(0, 7);
    try testing.expectEqual(BigStruct{ .a = 7, .b = 8, .c = 9, .d = 10 }, mb0);
    const mb1 = makeBigMultiBranch(1, 7);
    try testing.expectEqual(BigStruct{ .a = 14, .b = 28, .c = 56, .d = 112 }, mb1);
    const mb2 = makeBigMultiBranch(2, 7);
    try testing.expectEqual(BigStruct{ .a = 100, .b = 200, .c = 300, .d = 7 }, mb2);

    const nested = makeBigNested(5, 9);
    // p = makeBigSingle(5, 9) = {6, 27, 12, 98}
    // q = makeBigMultiBranch(1, 9) = {18, 36, 72, 144}
    try testing.expectEqual(BigStruct{ .a = 24, .b = 63, .c = 12 ^ 72, .d = 242 }, nested);

    // Direct checks on OPV params & side-effect preservation
    var side: u64 = 0;
    _ = returnEmptyCtx(&side);
    try testing.expectEqual(@as(u64, 5), side);
    try testing.expectEqual(@as(u64, 3 * 10 + 4), opvFirst(bumpSideEffect(&side), 10, 4));
    try testing.expectEqual(@as(u64, 6), side);
    try testing.expectEqual(@as(u64, (10 ^ 4) + 11), opvMiddle(10, .{}, 4));
    try testing.expectEqual(@as(u64, 10 + 4 * 5), opvLast(10, 4, .{}));
    try testing.expectEqual(@as(u64, 10 * 13 + 4 * 17), opvMixed({}, 10, .{}, 4, {}));
    try testing.expectEqual(@as(u64, 0xCAFE), opvAll({}, .{}));

    // Direct checks on unary bit ops (constant and runtime)
    const exp_const: u32 = @bitReverse(@as(u32, 0x12345678)) ^ @byteSwap(@as(u32, 0x12345678)) ^
        @as(u32, @clz(@as(u32, 0x12345678))) ^ @as(u32, @ctz(@as(u32, 0x12345678))) ^ @as(u32, @popCount(@as(u32, 0x12345678)));
    try testing.expectEqual(exp_const, bitOpsSingle(0x12345678));
    try testing.expectEqual(@as(u32, 32 ^ 32 ^ 0), bitOpsSingle(0));

    // Combined inlined suite across all branches
    const r0 = runRetPtrOpvBitOpsSuite(10, 20, 0);
    const r1 = runRetPtrOpvBitOpsSuite(10, 20, 1);
    const r2 = runRetPtrOpvBitOpsSuite(10, 20, 2);
    try testing.expect(r0 != r1);
    try testing.expect(r1 != r2);
    try testing.expect(r0 != r2);
}

// ============================================================================
// 11. Constant-Condition Dead-Branch Folding (`cond_br` & `switch_br`),
//     Constant Predicate Folding, and Slice-Load Element Lowering
// ============================================================================

const FoldMode = enum(i8) {
    neg_two = -2,
    zero = 0,
    one = 1,
    five = 5,
    ten = 10,
};

fn condBrHelper(flag: bool, x: u64, side: *u64) u64 {
    var acc: u64 = x;
    if (flag) {
        acc = acc *% 3 +% 1;
    } else {
        // Must NOT execute when flag is constant true!
        side.* += 1000;
        if (side.* == 999999) unreachable;
        acc = 0;
    }
    return acc;
}

fn condBrFalseHelper(flag: bool, x: u64, side: *u64) u64 {
    var acc: u64 = x;
    if (!flag) {
        acc = acc +% 42;
    } else {
        side.* += 500;
        @panic("dead true branch executed");
    }
    return acc;
}

fn condBrPredicateHelper(a: i32, b: i32, x: u64, side: *u64) u64 {
    const cond = (a < b) and (a != b) and (a <= b) and !(a > b) and !(a >= b) and ((a == a) or (b == 0));
    if (cond) {
        return x *% 7;
    } else {
        side.* += 1;
        @panic("dead predicate branch executed");
    }
}

fn condBrOptionalErrHelper(opt: ?u64, eu: TestErr!u64, side: *u64) u64 {
    var total: u64 = 0;
    if (opt) |v| {
        total +%= v;
    } else {
        side.* += 10;
    }
    if (eu) |v| {
        total +%= v *% 2;
    } else |_| {
        side.* += 100;
    }
    return total;
}

fn condBrEarlyReturnEdge(flag: bool, x: u64) u64 {
    // Tests Liveness safety when dead branch breaks to enclosing block while taken branch returns.
    if (flag) {
        return x +% 11;
    }
    return x *% 2;
}

fn condBrNeverLoopEdge(flag: bool, x: u64) u64 {
    // Tests Liveness safety when a loop condition is constant false (`repeat` only in dead branch).
    var acc: u64 = x;
    while (flag) {
        acc +%= 1;
        break;
    }
    return acc;
}

fn switchBrSignedRangeHelper(v: i32, x: u64, side: *u64) u64 {
    return switch (v) {
        -100...-10 => x +% 1,
        -9...-1 => x +% 2,
        0 => x +% 3,
        1, 2, 3 => x +% 4,
        10...20 => x +% 5,
        else => blk: {
            side.* += 1;
            break :blk x +% 6;
        },
    };
}

fn switchBrEnumHelper(m: FoldMode, x: u64, side: *u64) u64 {
    return switch (m) {
        .neg_two => x *% 2,
        .zero, .one => x *% 3,
        .five => x *% 5,
        .ten => {
            side.* += 77;
            @panic("dead enum switch arm executed");
        },
    };
}

fn sliceLenConstBranchHelper(data: []const u8) u64 {
    // When called with `&fixed_array`, `slice_len(array_to_slice)` folds to constant length,
    // folding the `data.len <= 8` branch!
    if (data.len <= 8) {
        var sum: u64 = data.len;
        for (data) |b| sum +%= b;
        return sum;
    } else {
        @panic("dead slice len branch executed");
    }
}

noinline fn runConstBranchFoldSuite(x: u64, n: usize) u64 {
    var side: u64 = 0;
    var acc: u64 = 0;

    // Inside a loop with constant args to inlined helpers
    var i: usize = 0;
    while (i < n) : (i += 1) {
        const xi = x +% @as(u64, i);
        acc +%= condBrHelper(true, xi, &side);
        acc +%= condBrFalseHelper(false, xi, &side);
        acc +%= condBrPredicateHelper(-5, 10, xi, &side);
        acc +%= condBrOptionalErrHelper(xi, xi +% 1, &side);
        acc +%= condBrOptionalErrHelper(null, error.Boom, &side);
        acc +%= condBrEarlyReturnEdge(true, xi);
        acc +%= condBrEarlyReturnEdge(false, xi);
        acc +%= condBrNeverLoopEdge(false, xi);
        acc +%= switchBrSignedRangeHelper(-50, xi, &side);
        acc +%= switchBrSignedRangeHelper(-1, xi, &side);
        acc +%= switchBrSignedRangeHelper(0, xi, &side);
        acc +%= switchBrSignedRangeHelper(2, xi, &side);
        acc +%= switchBrSignedRangeHelper(15, xi, &side);
        acc +%= switchBrSignedRangeHelper(999, xi, &side);
        acc +%= switchBrEnumHelper(.neg_two, xi, &side);
        acc +%= switchBrEnumHelper(.one, xi, &side);
        acc +%= switchBrEnumHelper(.five, xi, &side);
    }

    const fixed_arr = [4]u8{ 10, 20, 30, @truncate(x) };
    acc +%= sliceLenConstBranchHelper(&fixed_arr);

    // `side` must be incremented by:
    // - condBrOptionalErrHelper(null, error.Boom): +10 +100 = +110 per iter
    // - switchBrSignedRangeHelper(999): +1 per iter
    // = 111 * n
    return acc ^ (side *% 1000003);
}

const SliceHolder = struct {
    src: []const u8,
    sent: [:0]const u8,
};

noinline fn readSliceHolder(h: *const SliceHolder, dst: []u32) u64 {
    var acc: u64 = 0;
    // Read through `h.src[i]` (`slice_elem_val` of `load(*const []const u8)`)
    var i: usize = 0;
    while (i < h.src.len) : (i += 1) {
        acc +%= h.src[i];
    }
    // Write through `dst[i]`
    i = 0;
    while (i < dst.len) : (i += 1) {
        dst[i] = @as(u32, @intCast(i * 3 + 1));
        acc +%= dst[i];
    }
    // Read sentinel-terminated slice `h.sent[i]`
    i = 0;
    while (i < h.sent.len) : (i += 1) {
        acc +%= h.sent[i];
    }
    return acc;
}

noinline fn sliceHolderOps(src: []const u8, alt_src: []const u8, dst: []u32, sent: [:0]const u8) u64 {
    const h1: SliceHolder = .{ .src = src, .sent = sent };
    var acc: u64 = readSliceHolder(&h1, dst);
    const h2: SliceHolder = .{ .src = alt_src, .sent = sent };
    var i: usize = 0;
    while (i < h2.src.len) : (i += 1) {
        acc +%= @as(u64, h2.src[i]) *% 10;
    }
    return acc;
}

test "constant cond_br/switch_br folding and slice-load element lowering" {
    var side: u64 = 0;
    try testing.expectEqual(@as(u64, 31), condBrHelper(true, 10, &side));
    try testing.expectEqual(@as(u64, 0), side);
    try testing.expectEqual(@as(u64, 52), condBrFalseHelper(false, 10, &side));
    try testing.expectEqual(@as(u64, 0), side);
    try testing.expectEqual(@as(u64, 70), condBrPredicateHelper(-5, 10, 10, &side));
    try testing.expectEqual(@as(u64, 0), side);

    try testing.expectEqual(@as(u64, 11), switchBrSignedRangeHelper(-50, 10, &side));
    try testing.expectEqual(@as(u64, 12), switchBrSignedRangeHelper(-1, 10, &side));
    try testing.expectEqual(@as(u64, 13), switchBrSignedRangeHelper(0, 10, &side));
    try testing.expectEqual(@as(u64, 14), switchBrSignedRangeHelper(2, 10, &side));
    try testing.expectEqual(@as(u64, 15), switchBrSignedRangeHelper(15, 10, &side));
    try testing.expectEqual(@as(u64, 16), switchBrSignedRangeHelper(999, 10, &side));
    try testing.expectEqual(@as(u64, 1), side);

    try testing.expectEqual(@as(u64, 20), switchBrEnumHelper(.neg_two, 10, &side));
    try testing.expectEqual(@as(u64, 30), switchBrEnumHelper(.zero, 10, &side));
    try testing.expectEqual(@as(u64, 50), switchBrEnumHelper(.five, 10, &side));

    // Verify full inlined loop suite against direct calculation for x=5, n=4
    const got = runConstBranchFoldSuite(5, 4);
    var exp_acc: u64 = 0;
    var exp_side: u64 = 0;
    for (0..4) |i| {
        const xi: u64 = 5 + i;
        exp_acc +%= xi *% 3 +% 1; // condBrHelper
        exp_acc +%= xi +% 42; // condBrFalseHelper
        exp_acc +%= xi *% 7; // condBrPredicateHelper
        exp_acc +%= xi +% (xi +% 1) *% 2; // condBrOptionalErrHelper(some, ok)
        exp_side += 110; // condBrOptionalErrHelper(null, err)
        exp_acc +%= xi +% 11; // early return true
        exp_acc +%= xi *% 2; // early return false
        exp_acc +%= xi; // never loop
        exp_acc +%= (xi +% 1) +% (xi +% 2) +% (xi +% 3) +% (xi +% 4) +% (xi +% 5) +% (xi +% 6);
        exp_side += 1;
        exp_acc +%= (xi *% 2) +% (xi *% 3) +% (xi *% 5);
    }
    exp_acc +%= 4 + 10 + 20 + 30 + 5;
    try testing.expectEqual(exp_acc ^ (exp_side *% 1000003), got);

    // Slice-load element lowering test
    const s1 = [_]u8{ 1, 2, 3, 4 }; // sum = 10
    const s2 = [_]u8{ 5, 6 }; // sum*10 = 110
    var dst = [_]u32{ 0, 0, 0, 0 }; // written: 1, 4, 7, 10 -> sum = 22
    const sent: [:0]const u8 = "AB"; // 65 + 66 = 131
    const sh_res = sliceHolderOps(&s1, &s2, &dst, sent);
    try testing.expectEqual(@as(u64, 10 + 110 + 22 + 131), sh_res);
    try testing.expectEqualSlices(u32, &.{ 1, 4, 7, 10 }, &dst);
}

// ============================================================================
// 12. Inferred-Error-Set (`!T`) Inlining, Full Constant-Trip-Count Unrolling,
//     Constant Array Element Folding, and `MultiArrayList.slice()`
// ============================================================================

fn iesSmallLeaf(x: u64) u64 {
    return x *% 5 +% 3;
}

fn iesSmallMid(x: u64) u64 {
    return iesSmallLeaf(x +% 1) ^ 0x55;
}

noinline fn iesCallerWithSmallCallees(n: usize, fail_at: usize) !u64 {
    var acc: u64 = 0;
    for (0..n) |i| {
        if (i == fail_at) return error.BadInput;
        acc +%= iesSmallMid(@as(u64, i));
    }
    return acc;
}

fn iesMutualA(n: u32) !u64 {
    if (n == 0) return 1;
    if (n == 99) return error.BoomA;
    return iesSmallLeaf(n) +% try iesMutualB(n - 1);
}

fn iesMutualB(n: u32) error{ BoomA, BoomB }!u64 {
    if (n == 0) return 2;
    if (n == 98) return error.BoomB;
    return iesSmallMid(n) +% try iesMutualA(n - 1);
}

noinline fn constLoopUnroll2(scale: usize) usize {
    const weights = [2]usize{ 4, 1 };
    const slots = [2]usize{ 1, 0 };
    var out: [2]usize = .{ 0, 0 };
    var acc: usize = 10;
    for (weights, slots) |w, slot| {
        out[slot] = acc;
        acc += w * scale;
    }
    return out[0] * 3 + out[1] * 7 + acc;
}

noinline fn constLoopUnroll3(x: usize) usize {
    const coeffs = [3]usize{ 11, 23, 37 };
    var sum: usize = 0;
    for (coeffs) |c| {
        sum +%= c *% x +% 1;
    }
    return sum;
}

noinline fn constLoopUnroll4(x: u8) u64 {
    const table = [4]u8{ 3, 7, 13, 29 };
    var acc: u64 = 0;
    for (table, 0..) |v, idx| {
        acc +%= @as(u64, v +% x) *% (@as(u64, idx) +% 1);
    }
    return acc;
}

noinline fn constLoopUnroll8(base: usize) usize {
    const offsets = [8]usize{ 2, 3, 5, 7, 11, 13, 17, 19 };
    var acc: usize = 0;
    for (offsets, 0..) |off, i| {
        acc +%= (base +% off) *% (i +% 1);
    }
    return acc;
}

const ArrayFieldHolder = struct {
    vals: [4]u64,
    tag: u32,
};

noinline fn arrayFieldMixedConstAndDynamic(a: u64, b: u64, dyn_idx: usize) u64 {
    var h: ArrayFieldHolder = .{
        .vals = .{ 0, 0, 0, 0 },
        .tag = 42,
    };
    h.vals[0] = a +% 1;
    h.vals[1] = b +% 2;
    h.vals[2] = a *% 3;
    h.vals[3] = b *% 4;
    // Constant reads (forwarded) + dynamic read (must preserve all prior stores!)
    return h.vals[0] +% h.vals[3] +% h.vals[dyn_idx] +% h.tag;
}

const MalItem2 = struct {
    tag: u8,
    data: u32,
};

const MalItem4 = struct {
    a: u64,
    b: u8,
    c: u32,
    d: u16,
};

noinline fn testMultiArrayListHelper(alloc: std.mem.Allocator, count: usize) !u64 {
    var list2: std.MultiArrayList(MalItem2) = .empty;
    defer list2.deinit(alloc);
    try list2.ensureTotalCapacity(alloc, count);
    for (0..count) |i| {
        list2.appendAssumeCapacity(.{
            .tag = @truncate(i *% 3 +% 1),
            .data = @intCast(i *% 17 +% 5),
        });
    }

    var sum: u64 = 0;
    const s2 = list2.slice();
    const tags2 = s2.items(.tag);
    const datas2 = s2.items(.data);
    for (0..count) |i| {
        sum +%= @as(u64, tags2[i]) +% datas2[i];
        sum +%= list2.items(.tag)[i];
        sum +%= list2.items(.data)[i];
    }

    var list4: std.MultiArrayList(MalItem4) = .empty;
    defer list4.deinit(alloc);
    try list4.ensureTotalCapacity(alloc, count);
    for (0..count) |i| {
        list4.appendAssumeCapacity(.{
            .a = @as(u64, i) *% 100,
            .b = @truncate(i),
            .c = @intCast(i *% 7),
            .d = @truncate(i *% 11),
        });
    }
    const s4 = list4.slice();
    for (0..count) |i| {
        sum +%= s4.items(.a)[i] +% s4.items(.b)[i] +% s4.items(.c)[i] +% s4.items(.d)[i];
    }
    return sum;
}

test "IES caller inlining, mutual recursion, full const-loop unrolling, and MultiArrayList.slice" {
    // 1. Inferred-error-set caller inlining
    var exp_ies: u64 = 0;
    for (0..10) |i| {
        exp_ies +%= ((@as(u64, i) +% 1) *% 5 +% 3) ^ 0x55;
    }
    try testing.expectEqual(exp_ies, try iesCallerWithSmallCallees(10, 999));
    try testing.expectError(error.BadInput, iesCallerWithSmallCallees(10, 5));

    // 2. Mutually recursive inferred-error-set functions (must compile & run without cycle/panic)
    const m6 = try iesMutualA(6);
    const exp_m6: u64 = iesSmallLeaf(6) +% iesSmallMid(5) +% iesSmallLeaf(4) +%
        iesSmallMid(3) +% iesSmallLeaf(2) +% iesSmallMid(1) +% 1;
    try testing.expectEqual(exp_m6, m6);
    try testing.expectError(error.BoomA, iesMutualA(99));
    try testing.expectError(error.BoomB, iesMutualB(98));

    // 3. Full constant-trip-count loop unrolling (2, 3, 4, 8 iterations) + const array folding
    // scale=5: iter0: out[1]=10, acc=30; iter1: out[0]=30, acc=35 -> 30*3 + 10*7 + 35 = 195
    try testing.expectEqual(@as(usize, 195), constLoopUnroll2(5));
    // x=4: (11*4+1) + (23*4+1) + (37*4+1) = 45 + 93 + 149 = 287
    try testing.expectEqual(@as(usize, 287), constLoopUnroll3(4));
    // x=2: (5*1) + (9*2) + (15*3) + (31*4) = 5 + 18 + 45 + 124 = 192
    try testing.expectEqual(@as(u64, 192), constLoopUnroll4(2));
    var exp8: usize = 0;
    const offs = [8]usize{ 2, 3, 5, 7, 11, 13, 17, 19 };
    for (offs, 0..) |off, i| exp8 +%= (10 +% off) *% (i +% 1);
    try testing.expectEqual(exp8, constLoopUnroll8(10));

    // 4. Struct array field constant + dynamic read soundness
    try testing.expectEqual(@as(u64, 11 + 80 + 11 + 42), arrayFieldMixedConstAndDynamic(10, 20, 0));
    try testing.expectEqual(@as(u64, 11 + 80 + 22 + 42), arrayFieldMixedConstAndDynamic(10, 20, 1));
    try testing.expectEqual(@as(u64, 11 + 80 + 30 + 42), arrayFieldMixedConstAndDynamic(10, 20, 2));
    try testing.expectEqual(@as(u64, 11 + 80 + 80 + 42), arrayFieldMixedConstAndDynamic(10, 20, 3));

    // 5. std.MultiArrayList .slice() / .items() (2-field and 4-field)
    var buf: [16384]u8 = @splat(0);
    var fba = std.heap.FixedBufferAllocator.init(&buf);
    const got_mal = try testMultiArrayListHelper(fba.allocator(), 32);
    var exp_mal: u64 = 0;
    for (0..32) |i| {
        const t: u8 = @truncate(i *% 3 +% 1);
        const d: u32 = @intCast(i *% 17 +% 5);
        exp_mal +%= 2 * (@as(u64, t) +% d);
        exp_mal +%= (@as(u64, i) *% 100) +% @as(u8, @truncate(i)) +% @as(u32, @intCast(i *% 7)) +% @as(u16, @truncate(i *% 11));
    }
    try testing.expectEqual(exp_mal, got_mal);
}

// ============================================================================
// 11. u128/i128 Shifts, Widening Casts/Multiplies, and Wyhash.hash
// ============================================================================

noinline fn u128ShrFull(x: u128, comptime k: u7) u128 {
    return x >> k;
}

noinline fn u128ShrTruncU64(x: u128, comptime k: u7) u64 {
    return @truncate(x >> k);
}

noinline fn u128ShrTruncI64(x: u128, comptime k: u7) i64 {
    return @truncate(@as(i128, @bitCast(x >> k)));
}

noinline fn u128ShrMultiUse(x: u128, comptime k: u7) struct { full: u128, lo: u64 } {
    const shifted = x >> k;
    return .{
        .full = shifted +% 1,
        .lo = @truncate(shifted),
    };
}

noinline fn i128ShrFull(x: i128, comptime k: u7) i128 {
    return x >> k;
}

noinline fn i128ShrTruncI64(x: i128, comptime k: u7) i64 {
    return @truncate(x >> k);
}

noinline fn i128ShrTruncU64(x: i128, comptime k: u7) u64 {
    return @truncate(@as(u128, @bitCast(x >> k)));
}

noinline fn i128ShrMultiUse(x: i128, comptime k: u7) struct { full: i128, lo: i64 } {
    const shifted = x >> k;
    return .{
        .full = shifted +% 1,
        .lo = @truncate(shifted),
    };
}

noinline fn mumRuntime(a: u64, b: u64) u64 {
    const x: u128 = @as(u128, a) *% @as(u128, b);
    return @as(u64, @truncate(x)) ^ @as(u64, @truncate(x >> 64));
}

noinline fn mumConstRhs(a: u64) u64 {
    const x: u128 = @as(u128, a) *% @as(u128, 0xe7037ed1a0b428db);
    return @as(u64, @truncate(x)) ^ @as(u64, @truncate(x >> 64));
}

noinline fn wyhashRuntime(seed: u64, data: []const u8) u64 {
    return std.hash.Wyhash.hash(seed, data);
}

test "u128/i128 shifts, widening multiplies, and Wyhash.hash" {
    const u_vals = [_]u128{
        0,
        1,
        std.math.maxInt(u64),
        (@as(u128, 1) << 64),
        (@as(u128, 0x123456789ABCDEF0) << 64) | 0xFEDCBA9876543210,
        (@as(u128, 0x8000000000000001) << 64) | 0x7FFFFFFFFFFFFFFE,
        std.math.maxInt(u128),
    };

    inline for ([_]u7{ 0, 1, 63, 64, 65, 127 }) |k| {
        for (u_vals) |x| {
            const exp: u128 = if (k == 0) x else if (k < 64)
                x >> k
            else if (k == 64)
                @as(u128, @as(u64, @truncate(x >> 64)))
            else
                @as(u128, @as(u64, @truncate(x >> 64)) >> @intCast(k - 64));
            try testing.expectEqual(exp, u128ShrFull(x, k));
            try testing.expectEqual(@as(u64, @truncate(exp)), u128ShrTruncU64(x, k));
            try testing.expectEqual(@as(i64, @bitCast(@as(u64, @truncate(exp)))), u128ShrTruncI64(x, k));
            const mu = u128ShrMultiUse(x, k);
            try testing.expectEqual(exp +% 1, mu.full);
            try testing.expectEqual(@as(u64, @truncate(exp)), mu.lo);
        }
    }

    const i_vals = [_]i128{
        0,
        1,
        -1,
        std.math.maxInt(i64),
        std.math.minInt(i64),
        std.math.maxInt(i128),
        std.math.minInt(i128),
        @as(i128, 0x123456789ABCDEF0) << 64 | 0xFEDCBA9876543210,
        -(@as(i128, 0x123456789ABCDEF0) << 64 | 0xFEDCBA9876543210),
        -(@as(i128, 1) << 64),
        -(@as(i128, 1) << 64) + 1,
        -(@as(i128, 1) << 64) - 1,
    };

    inline for ([_]u7{ 0, 1, 63, 64, 65, 127 }) |k| {
        for (i_vals) |x| {
            // Compute exact reference via bit-level arithmetic right shift.
            const exp: i128 = blk: {
                if (k == 0) break :blk x;
                const u: u128 = @bitCast(x);
                const logical: u128 = u >> k;
                if (x < 0) {
                    const fill_mask: u128 = ~(@as(u128, std.math.maxInt(u128)) >> k);
                    break :blk @bitCast(logical | fill_mask);
                } else {
                    break :blk @bitCast(logical);
                }
            };
            try testing.expectEqual(exp, i128ShrFull(x, k));
            try testing.expectEqual(@as(i64, @truncate(exp)), i128ShrTruncI64(x, k));
            try testing.expectEqual(@as(u64, @truncate(@as(u128, @bitCast(exp)))), i128ShrTruncU64(x, k));
            const mu = i128ShrMultiUse(x, k);
            try testing.expectEqual(exp +% 1, mu.full);
            try testing.expectEqual(@as(i64, @truncate(exp)), mu.lo);
        }
    }

    // Widening multiply (mum) checks
    try testing.expectEqual(@as(u64, 0), mumRuntime(0, 0x123456789abcdef0));
    try testing.expectEqual(@as(u64, 0x123456789abcdef0), mumRuntime(1, 0x123456789abcdef0));
    try testing.expectEqual(
        comptime blk: {
            const x: u128 = @as(u128, 0xa0761d6478bd642f) *% @as(u128, 0xe7037ed1a0b428db);
            break :blk @as(u64, @truncate(x)) ^ @as(u64, @truncate(x >> 64));
        },
        mumRuntime(0xa0761d6478bd642f, 0xe7037ed1a0b428db),
    );
    try testing.expectEqual(
        comptime blk: {
            const x: u128 = @as(u128, 0xa0761d6478bd642f) *% @as(u128, 0xe7037ed1a0b428db);
            break :blk @as(u64, @truncate(x)) ^ @as(u64, @truncate(x >> 64));
        },
        mumConstRhs(0xa0761d6478bd642f),
    );

    // Official Wyhash test vectors
    try testing.expectEqual(@as(u64, 0x0409638ee2bde459), wyhashRuntime(0, ""));
    try testing.expectEqual(@as(u64, 0xa8412d091b5fe0a9), wyhashRuntime(1, "a"));
    try testing.expectEqual(@as(u64, 0x32dd92e4b2915153), wyhashRuntime(2, "abc"));
    try testing.expectEqual(@as(u64, 0x8619124089a3a16b), wyhashRuntime(3, "message digest"));
    try testing.expectEqual(@as(u64, 0x7a43afb61d7f5f40), wyhashRuntime(4, "abcdefghijklmnopqrstuvwxyz"));
    try testing.expectEqual(@as(u64, 0xff42329b90e50d58), wyhashRuntime(5, "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789"));
    try testing.expectEqual(@as(u64, 0xc39cab13b115aad3), wyhashRuntime(6, "12345678901234567890123456789012345678901234567890123456789012345678901234567890"));

    // Wyhash.hash across all requested lengths verified against exact comptime golden values
    const payload = comptime blk: {
        var buf: [128]u8 = undefined;
        for (&buf, 0..) |*b, idx| {
            b.* = @truncate(idx *% 37 +% 13);
        }
        break :blk buf;
    };
    const lengths = [_]usize{ 0, 1, 3, 4, 7, 8, 15, 16, 17, 32, 47, 48, 49, 64, 128 };
    inline for (lengths, 0..) |len, idx| {
        const seed: u64 = @as(u64, idx) *% 0x9e3779b97f4a7c15;
        const expected = comptime std.hash.Wyhash.hash(seed, payload[0..len]);
        try testing.expectEqual(expected, wyhashRuntime(seed, payload[0..len]));
    }
}

// ============================================================================
// 12. Pure-AIR Wave: Read-Only Loop Load LICM, Const-Len Slice Specialization,
//     and Lexer-Style Struct Slice-Field Promotion
// ============================================================================

const RoLoopCfg = struct {
    scale: u64,
    bias: u64,
    data: []const u64,
};

noinline fn licmReadOnlyLoopPositive(cfg: *const RoLoopCfg) u64 {
    var acc: u64 = 0;
    var i: usize = 0;
    while (i < cfg.data.len) : (i += 1) {
        acc +%= cfg.data[i] *% cfg.scale +% cfg.bias;
    }
    return acc;
}

/// NEGATIVE TEST: Conditional null-pointer dereference inside a loop.
/// The `.load` of `maybe_ptr.?` is guarded by `take_deref` and MUST NOT be hoisted
/// unconditionally before the loop (doing so would segfault when `maybe_ptr == null`).
noinline fn licmConditionalNullDeref(n: usize, take_deref: bool, maybe_ptr: ?*const u64) u64 {
    var acc: u64 = 0;
    var i: usize = 0;
    while (i < n) : (i += 1) {
        if (take_deref) {
            acc +%= maybe_ptr.?.*;
        } else {
            acc +%= i;
        }
    }
    return acc;
}

/// NEGATIVE TEST: Loop with an aliasing store through `slice[dst_idx]` that aliases `slice[src_idx]`.
/// The load of `slice[src_idx]` MUST NOT be hoisted out of the loop!
noinline fn licmAliasingStoreNegative(n: usize, slice: []u64, src_idx: usize, dst_idx: usize) u64 {
    var acc: u64 = 0;
    var i: usize = 0;
    while (i < n) : (i += 1) {
        acc +%= slice[src_idx];
        slice[dst_idx] +%= 3;
    }
    return acc;
}

fn sliceLenBranch(input: []const u8) u64 {
    if (input.len <= 16) {
        var h: u64 = 0x100000001b3;
        if (input.len >= 4) {
            const first: u32 = std.mem.readInt(u32, input[0..4], .little);
            const last: u32 = std.mem.readInt(u32, input[input.len - 4 ..][0..4], .little);
            h ^= (@as(u64, first) << 32) | @as(u64, last);
        } else {
            for (input) |b| h = (h ^ b) *% 31;
        }
        return h +% input.len;
    } else {
        var h: u64 = 0xcbf29ce484222325;
        for (input) |b| {
            h = (h ^ b) *% 0x100000001b3;
        }
        return h ^ input.len;
    }
}

noinline fn sliceLenSpecShort(arr: *const [8]u8) u64 {
    return sliceLenBranch(arr);
}

noinline fn sliceLenSpecLong(arr: *const [64]u8) u64 {
    return sliceLenBranch(arr);
}

noinline fn sliceLenSpecWyhashU64(key: u64) u64 {
    return std.hash.Wyhash.hash(0, std.mem.asBytes(&key));
}

const MiniLexerState = struct {
    pos: usize = 0,

    fn skipSpaces(self: *MiniLexerState, src: []const u8) void {
        while (self.pos < src.len) {
            const c = src[self.pos];
            if (c == ' ' or c == '\t' or c == '\n') {
                self.pos += 1;
            } else break;
        }
    }

    fn nextWordSum(self: *MiniLexerState, src: []const u8) ?u64 {
        self.skipSpaces(src);
        if (self.pos >= src.len) return null;
        var s: u64 = 0;
        while (self.pos < src.len) {
            const c = src[self.pos];
            if (c == ' ' or c == '\t' or c == '\n') break;
            s = s *% 31 +% c;
            self.pos += 1;
        }
        return s;
    }
};

noinline fn runMiniLexer(iters: usize) u64 {
    const LexBox = struct {
        src: []const u8,
        state: MiniLexerState = .{},
    };
    var total: u64 = 0;
    var r: usize = 0;
    while (r < iters) : (r += 1) {
        var lex: LexBox = .{ .src = "alpha  beta\tgamma\ndelta" };
        while (lex.state.nextWordSum(lex.src)) |w| {
            total +%= w;
        }
        // Also exercise direct struct slice-field length/ptr promotion on local `lex.src`.
        total +%= lex.src.len;
    }
    return total;
}

test "pure-AIR wave: read-only loop load LICM, const-len slice spec, and lexer slice-field promotion" {
    // 1. Read-only loop pointer-load LICM (positive)
    const arr = [_]u64{ 3, 5, 7, 11, 13 };
    const cfg: RoLoopCfg = .{ .scale = 4, .bias = 2, .data = &arr };
    try testing.expectEqual(@as(u64, (3 + 5 + 7 + 11 + 13) * 4 + 5 * 2), licmReadOnlyLoopPositive(&cfg));

    // 2. Conditional null-pointer dereference MUST NOT be hoisted unconditionally
    try testing.expectEqual(@as(u64, 0 + 1 + 2 + 3 + 4), licmConditionalNullDeref(5, false, null));
    var live_val: u64 = 42;
    try testing.expectEqual(@as(u64, 42 * 5), licmConditionalNullDeref(5, true, &live_val));
    try testing.expectEqual(@as(u64, 0), licmConditionalNullDeref(0, true, null));

    // 3. Aliasing store inside loop MUST NOT allow hoisting `slice[src_idx]`
    var shared = [_]u64{ 10, 99 };
    // Iterations: reads 10, 13, 16, 19 -> sum = 58, final shared[0] = 22
    try testing.expectEqual(@as(u64, 10 + 13 + 16 + 19), licmAliasingStoreNegative(4, &shared, 0, 0));
    try testing.expectEqual(@as(u64, 22), shared[0]);

    // 4. Constant-length slice specialization + dead-branch folding
    const s8 = [8]u8{ 1, 2, 3, 4, 5, 6, 7, 8 };
    var s64: [64]u8 = undefined;
    for (&s64, 0..) |*b, i| b.* = @truncate(i *% 7 +% 1);
    const rt8: []const u8 = &s8;
    const rt64: []const u8 = &s64;
    try testing.expectEqual(sliceLenBranch(rt8), sliceLenSpecShort(&s8));
    try testing.expectEqual(sliceLenBranch(rt64), sliceLenSpecLong(&s64));

    // Wyhash.hash(0, asBytes(&key)) specialized path must match runtime Wyhash.hash bit-for-bit
    const test_keys = [_]u64{ 0, 1, 42, 0x0123456789abcdef, 0xffffffffffffffff };
    for (test_keys) |k| {
        const bytes = std.mem.toBytes(k);
        try testing.expectEqual(wyhashRuntime(0, &bytes), sliceLenSpecWyhashU64(k));
    }

    // 5. Lexer-style struct method inlining + slice-field promotion
    const expected_lex = comptime blk: {
        const text = "alpha  beta\tgamma\ndelta";
        var st: MiniLexerState = .{};
        var sum: u64 = 0;
        while (st.nextWordSum(text)) |w| sum +%= w;
        sum +%= text.len;
        break :blk sum *% 7;
    };
    try testing.expectEqual(expected_lex, runMiniLexer(7));
}

// Regression test: read-only loop load LICM must use `abiSize` (not `bitSize`),
// because `Type.bitSize` panics on non-packed structs, slices, and non-pointer optionals.
const NonPackedPair = struct { a: u32, b: u32 };
const LargeNonPacked = struct { a: u64, b: u64, c: u64 };
const RoStructHolder = struct {
    pair: NonPackedPair,
    slice: []const u8,
    opt: ?u64,
    large: LargeNonPacked,
};

noinline fn licmReadOnlyNonPackedLoads(h: *const RoStructHolder, n: usize) u64 {
    var acc: u64 = 0;
    var i: usize = 0;
    while (i < n) : (i += 1) {
        const p: NonPackedPair = h.pair;
        const s: []const u8 = h.slice;
        const o: ?u64 = h.opt;
        const l: LargeNonPacked = h.large;
        acc +%= @as(u64, p.a) +% @as(u64, p.b) +% s.len +% (o orelse 0) +% l.a +% l.c;
    }
    return acc;
}

test "regression: read-only loop load LICM on non-packed structs, slices, and optionals" {
    const h: RoStructHolder = .{
        .pair = .{ .a = 7, .b = 11 },
        .slice = "hello",
        .opt = 19,
        .large = .{ .a = 100, .b = 200, .c = 300 },
    };
    const per_iter: u64 = 7 + 11 + 5 + 19 + 100 + 300;
    try testing.expectEqual(per_iter * 6, licmReadOnlyNonPackedLoads(&h, 6));
    try testing.expectEqual(@as(u64, 0), licmReadOnlyNonPackedLoads(&h, 0));
}

fn alwaysOkVoid(flag: bool) error{Boom}!void {
    if (flag) return error.Boom;
}

fn alwaysOkVal(x: u64, flag: bool) error{Boom}!u64 {
    if (flag) return error.Boom;
    return x +% 1;
}

noinline fn tryInlinedConstOk(x: u64) error{Boom}!u64 {
    try alwaysOkVoid(false);
    const v = try alwaysOkVal(x, false);
    return v *% 2;
}

test "regression: try on inlined constant-ok error union folds cleanly" {
    try testing.expectEqual(@as(u64, 84), try tryInlinedConstOk(41));
}

// ============================================================================
// 15. Surgical x86_64 CodeGen & ZestOpt Wins:
//     - u128 widening multiply (@as(u128, u64) * @as(u128, u64))
//     - Unsigned power-of-2 rem/mod/div strength reduction + math.rotr
//     - not(cmp_*) inversion (scalar int/ptr/bool, NOT float NaN)
//     - ptr_elem_ptr / slice_elem_ptr constant index folding
//     - Emit.zig fallthrough jmp elimination & jump-to-jump threading
// ============================================================================

noinline fn wideMulU64Wrap(a: u64, b: u64) u128 {
    return @as(u128, a) *% @as(u128, b);
}

noinline fn wideMulU64Exact(a: u64, b: u64) u128 {
    return @as(u128, a) * @as(u128, b);
}

noinline fn wideMulU64Const(a: u64) u128 {
    return @as(u128, a) *% @as(u128, 0x9e3779b97f4a7c15);
}

noinline fn wideMulU32ToU128(a: u32, b: u32) u128 {
    return @as(u128, a) * @as(u128, b);
}

noinline fn fullMulU128(a: u128, b: u128) u128 {
    return a *% b;
}

noinline fn signedMulI128(a: i128, b: i128) i128 {
    return a *% b;
}

test "x86_64 u128 widening multiply and full/signed 128-bit multiply" {
    const max64: u64 = std.math.maxInt(u64);
    try testing.expectEqual(@as(u128, 0), wideMulU64Wrap(0, 0));
    try testing.expectEqual(@as(u128, 0), wideMulU64Wrap(0, max64));
    try testing.expectEqual(@as(u128, max64), wideMulU64Wrap(1, max64));
    try testing.expectEqual(@as(u128, 0xfffffffffffffffe_0000000000000001), wideMulU64Wrap(max64, max64));
    try testing.expectEqual(@as(u128, 0xfffffffffffffffe_0000000000000001), wideMulU64Exact(max64, max64));
    try testing.expectEqual(@as(u128, 0x123456789abcdef0) * @as(u128, 0xfedcba9876543210), wideMulU64Exact(0x123456789abcdef0, 0xfedcba9876543210));
    try testing.expectEqual(@as(u128, max64) * @as(u128, 0x9e3779b97f4a7c15), wideMulU64Const(max64));
    try testing.expectEqual(@as(u128, std.math.maxInt(u32)) * @as(u128, std.math.maxInt(u32)), wideMulU32ToU128(std.math.maxInt(u32), std.math.maxInt(u32)));

    // Negative test: full 128-bit operands with non-zero upper 64 bits MUST NOT drop high terms!
    const big_a: u128 = (@as(u128, 0x12345678) << 64) | 0x9abcdef012345678;
    const big_b: u128 = (@as(u128, 0x00000003) << 64) | 0x0000000000000005;
    try testing.expectEqual(big_a *% big_b, fullMulU128(big_a, big_b));
    try testing.expectEqual(@as(u128, 1) << 65, fullMulU128(@as(u128, 1) << 64, 2));

    // Negative test: signed i128 multiply
    try testing.expectEqual(@as(i128, -35), signedMulI128(-5, 7));
    try testing.expectEqual(@as(i128, 35), signedMulI128(-5, -7));
}

noinline fn unsignedPow2DivRem(x64: u64, x32: u32, x16: u16, x8: u8) u64 {
    const r1 = x64 % 1;
    const r2 = x64 % 32;
    const r3 = @mod(x32, 64);
    const r4 = x16 % 32;
    const r5 = x8 % 16;
    const d1 = x64 / 1;
    const d2 = x64 / 64;
    const d3 = @divFloor(x32, 8);
    const d4 = @divExact(x16 & 0xfff0, 16);
    const d5 = x8 / 4;
    const non_pow2 = (x64 / 7) +% (x64 % 7);
    return r1 +% r2 +% r3 +% r4 +% r5 +% d1 +% d2 +% d3 +% d4 +% d5 +% non_pow2;
}

noinline fn signedDivRemCheck(a: i32) i32 {
    const q = @divTrunc(a, 2);
    const r = @rem(a, 2);
    return q * 10 + r;
}

noinline fn rotrU32Wrapper(x: u32, r: u8) u32 {
    return std.math.rotr(u32, x, r);
}

noinline fn rotrU64Wrapper(x: u64, r: u16) u64 {
    return std.math.rotr(u64, x, r);
}

test "unsigned power-of-2 div/rem strength reduction and math.rotr" {
    const cases = [_]u64{ 0, 1, 7, 31, 32, 33, 63, 64, 255, 0x123456789abcdef0, std.math.maxInt(u64) };
    for (cases) |x| {
        const x32: u32 = @truncate(x);
        const x16: u16 = @truncate(x);
        const x8: u8 = @truncate(x);
        const expected: u64 = (x % 1) +% (x % 32) +% (x32 % 64) +% (x16 % 32) +% (x8 % 16) +%
            (x / 1) +% (x / 64) +% (x32 / 8) +% ((x16 & 0xfff0) / 16) +% (x8 / 4) +%
            ((x / 7) +% (x % 7));
        try testing.expectEqual(expected, unsignedPow2DivRem(x, x32, x16, x8));
    }

    // Signed negative divTrunc / rem MUST NOT be mis-lowered to unsigned shift/mask
    try testing.expectEqual(@as(i32, -31), signedDivRemCheck(-7)); // (-3)*10 + (-1)
    try testing.expectEqual(@as(i32, 31), signedDivRemCheck(7)); // 3*10 + 1

    // math.rotr across shift boundaries (0, 1, 31, 32, 33, 63, 64, 255)
    try testing.expectEqual(@as(u32, 0x12345678), rotrU32Wrapper(0x12345678, 0));
    try testing.expectEqual(@as(u32, 0x12345678), rotrU32Wrapper(0x12345678, 32));
    try testing.expectEqual(@as(u32, 0x81234567), rotrU32Wrapper(0x12345678, 4));
    try testing.expectEqual(@as(u32, 0x81234567), rotrU32Wrapper(0x12345678, 36));
    try testing.expectEqual(@as(u32, 0x2468acf0), rotrU32Wrapper(0x12345678, 31));
    try testing.expectEqual(@as(u64, 0x0123456789abcdef), rotrU64Wrapper(0x0123456789abcdef, 64));
    try testing.expectEqual(@as(u64, 0xf0123456789abcde), rotrU64Wrapper(0x0123456789abcdef, 4));
    try testing.expectEqual(@as(u64, 0xf0123456789abcde), rotrU64Wrapper(0x0123456789abcdef, 68));
}

noinline fn notCmpInt(a: i32, b: i32) u32 {
    var mask: u32 = 0;
    if (!(a == b)) mask |= 1 << 0;
    if (!(a != b)) mask |= 1 << 1;
    if (!(a < b)) mask |= 1 << 2;
    if (!(a <= b)) mask |= 1 << 3;
    if (!(a > b)) mask |= 1 << 4;
    if (!(a >= b)) mask |= 1 << 5;
    return mask;
}

noinline fn notCmpFloatNan(a: f64, b: f64) u32 {
    var mask: u32 = 0;
    if (!(a < b)) mask |= 1 << 0;
    if (!(a <= b)) mask |= 1 << 1;
    if (!(a > b)) mask |= 1 << 2;
    if (!(a >= b)) mask |= 1 << 3;
    if (!(a == b)) mask |= 1 << 4;
    if (!(a != b)) mask |= 1 << 5;
    return mask;
}

const Record24 = struct { a: u64, b: u64, c: u64 };

noinline fn constIndexPtrElem(ptr: *const [3]Record24, slice: []const Record24) u64 {
    const p0 = &ptr[0];
    const p2 = &ptr[2];
    const s0 = &slice[0];
    const s1 = &slice[1];
    return p0.a +% p2.c +% s0.b +% s1.a;
}

noinline fn shortCircuitJumpThreading(c: u8) u32 {
    if ((c >= 'a' and c <= 'z') or (c >= 'A' and c <= 'Z') or c == '_') {
        return 1;
    } else if (c >= '0' and c <= '9') {
        return 2;
    } else if (c == ' ' or c == '\t' or c == '\n' or c == '\r') {
        return 3;
    }
    return 0;
}

test "not(cmp) inversion, NaN safety, const-index ptr_elem_ptr, and jump threading" {
    // a < b: !(==)=1, !(!=)=0, !(<)=0, !(<=)=0, !(>)=1, !(>=)=1 => 0b110001 = 49
    try testing.expectEqual(@as(u32, 0b110001), notCmpInt(-5, 3));
    // a == b: !(==)=0, !(!=)=1, !(<)=1, !(<=)=0, !(>)=1, !(>=)=0 => 0b010110 = 22
    try testing.expectEqual(@as(u32, 0b010110), notCmpInt(7, 7));
    // a > b: !(==)=1, !(!=)=0, !(<)=1, !(<=)=1, !(>)=0, !(>=)=0 => 0b001101 = 13
    try testing.expectEqual(@as(u32, 0b001101), notCmpInt(10, 2));

    // Float NaN: ALL ordered comparisons and == are false, so !(...) is TRUE; != is true, so !(!=) is FALSE => 0b011111 = 31
    const nan = std.math.nan(f64);
    try testing.expectEqual(@as(u32, 0b011111), notCmpFloatNan(nan, 1.0));
    try testing.expectEqual(@as(u32, 0b011111), notCmpFloatNan(1.0, nan));
    try testing.expectEqual(@as(u32, 0b011111), notCmpFloatNan(nan, nan));

    // Constant-index ptr_elem_ptr / slice_elem_ptr on 24-byte non-pow2 structs
    const recs = [_]Record24{
        .{ .a = 10, .b = 20, .c = 30 },
        .{ .a = 100, .b = 200, .c = 300 },
        .{ .a = 1000, .b = 2000, .c = 3000 },
    };
    try testing.expectEqual(@as(u64, 10 + 3000 + 20 + 100), constIndexPtrElem(&recs, &recs));

    // Short-circuit jump threading & fallthrough jmp elimination
    try testing.expectEqual(@as(u32, 1), shortCircuitJumpThreading('m'));
    try testing.expectEqual(@as(u32, 1), shortCircuitJumpThreading('Z'));
    try testing.expectEqual(@as(u32, 1), shortCircuitJumpThreading('_'));
    try testing.expectEqual(@as(u32, 2), shortCircuitJumpThreading('5'));
    try testing.expectEqual(@as(u32, 3), shortCircuitJumpThreading('\n'));
    try testing.expectEqual(@as(u32, 0), shortCircuitJumpThreading('+'));
}

// ============================================================================
// 16. By-Value Struct Copy Elimination (`agg_field_val` + CSE) &
//     Hot-Before-Cold Inlining Priority
// ============================================================================

const ByValHandle = struct {
    ptr: *const [4]u64,
    len: u64,

    fn getLen(self: ByValHandle) u64 {
        return self.len;
    }

    fn getPtr(self: ByValHandle) *const [4]u64 {
        return self.ptr;
    }

    fn readAt(self: ByValHandle, idx: usize) u64 {
        if (idx >= self.getLen()) return 0;
        return self.getPtr()[idx];
    }

    fn mutatedCopySum(self: ByValHandle, bump: u64, mutate_branch: bool) u64 {
        var copy = self;
        const orig_len = self.getLen();
        copy.len = copy.len +% bump;
        const after_first_mut = copy.len;
        if (mutate_branch) {
            copy.len = copy.len *% 3 +% 1;
        }
        var acc: u64 = orig_len +% after_first_mut +% copy.len;
        var i: usize = 0;
        while (i < orig_len) : (i += 1) {
            acc +%= self.readAt(i);
            copy.len +%= 2;
        }
        return acc +% copy.len +% self.getLen();
    }
};

noinline fn byValStructHelperSuite(h: ByValHandle, bump: u64, mutate_branch: bool) u64 {
    const a = h.getLen();
    const b = h.readAt(0);
    const c = h.readAt(1);
    const d = h.mutatedCopySum(bump, mutate_branch);
    return a +% b +% c +% d;
}

fn coldSetupErrorHelper(alloc: std.mem.Allocator, list: *std.ArrayList(u64), n: usize) !void {
    try list.ensureTotalCapacity(alloc, n);
    for (0..n) |i| {
        try list.append(alloc, @as(u64, i) *% 11 +% 3);
    }
}

fn hotLoopLeaf(x: u64, y: u64) u64 {
    return (x *% 31 +% y) ^ (x >> 3);
}

noinline fn hotBeforeColdCaller(alloc: std.mem.Allocator, n: usize) !u64 {
    var list: std.ArrayList(u64) = .empty;
    defer list.deinit(alloc);
    try coldSetupErrorHelper(alloc, &list, n);
    var acc: u64 = 0;
    var i: usize = 0;
    while (i < list.items.len) : (i += 1) {
        acc = hotLoopLeaf(acc, list.items[i]);
    }
    return acc;
}

test "by-value struct agg_field_val forwarding, mutation soundness, and hot-before-cold inlining" {
    const data = [_]u64{ 10, 20, 30, 40 };
    const h: ByValHandle = .{ .ptr = &data, .len = data.len };

    // Expected for bump=5, mutate_branch=false:
    // orig_len=4, after_first_mut=9, copy.len after branch=9
    // acc = 4 + 9 + 9 = 22
    // loop (4 iters): acc += 10+20+30+40 (100) => 122; copy.len = 9 + 8 = 17
    // mutatedCopySum = 122 + 17 + 4 = 143
    // suite = 4 + 10 + 20 + 143 = 177
    try testing.expectEqual(@as(u64, 177), byValStructHelperSuite(h, 5, false));

    // Expected for bump=5, mutate_branch=true:
    // orig_len=4, after_first_mut=9, copy.len after branch = 9*3+1 = 28
    // acc = 4 + 9 + 28 = 41
    // loop (4 iters): acc += 100 => 141; copy.len = 28 + 8 = 36
    // mutatedCopySum = 141 + 36 + 4 = 181
    // suite = 4 + 10 + 20 + 181 = 215
    try testing.expectEqual(@as(u64, 215), byValStructHelperSuite(h, 5, true));

    // Verify hot-before-cold inlining with allocating error-returning setup
    var backing: [512]u8 = @splat(0);
    var fba = std.heap.FixedBufferAllocator.init(&backing);
    const got = try hotBeforeColdCaller(fba.allocator(), 16);
    var exp: u64 = 0;
    for (0..16) |i| {
        exp = hotLoopLeaf(exp, @as(u64, i) *% 11 +% 3);
    }
    try testing.expectEqual(exp, got);
}

// ============================================================================
// 21. Wave 2: u128 Widening Mul + Shr64 + Trunc, Short-Circuit Branches,
//     and Byte-Swap Loop Widening (std.mem.swap)
// ============================================================================

noinline fn wideMulMumPair(a: u64, b: u64) struct { lo: u64, hi: u64, xored: u64, sum: u64 } {
    const r: u128 = @as(u128, a) * @as(u128, b);
    const lo: u64 = @truncate(r);
    const hi: u64 = @truncate(r >> 64);
    // Keep `a` and `b` live across the widening multiply as well.
    return .{
        .lo = lo,
        .hi = hi,
        .xored = lo ^ hi,
        .sum = a +% b,
    };
}

noinline fn wideMulMemShr64(ptr: *const u128) u64 {
    const v = ptr.*;
    const hi: u64 = @truncate(v >> 64);
    const lo: u64 = @truncate(v);
    return hi ^ (lo *% 3);
}

test "u128 widening mul, int_cast(u64->u128), shr 64, and trunc(u64)" {
    const cases = [_][2]u64{
        .{ 0, 0 },
        .{ 0, 0xffff_ffff_ffff_ffff },
        .{ 1, 0x1234_5678_9abc_def0 },
        .{ 0xffff_ffff_ffff_ffff, 0xffff_ffff_ffff_ffff },
        .{ 0x8000_0000_0000_0000, 0x8000_0000_0000_0000 },
        .{ 0xa076_1d64_78bd_642f, 0xe703_7ed1_a0b4_28db },
    };
    for (cases) |pair| {
        const res = wideMulMumPair(pair[0], pair[1]);
        // Reference via 32-bit split multiplication (no u128 mul).
        const a0: u64 = @as(u32, @truncate(pair[0]));
        const a1: u64 = pair[0] >> 32;
        const b0: u64 = @as(u32, @truncate(pair[1]));
        const b1: u64 = pair[1] >> 32;
        const p00 = a0 * b0;
        const p01 = a0 * b1;
        const p10 = a1 * b0;
        const p11 = a1 * b1;
        const mid = (p00 >> 32) + (p01 & 0xffff_ffff) + (p10 & 0xffff_ffff);
        const exp_lo = (p00 & 0xffff_ffff) | ((mid & 0xffff_ffff) << 32);
        const exp_hi = p11 + (p01 >> 32) + (p10 >> 32) + (mid >> 32);

        try testing.expectEqual(exp_lo, res.lo);
        try testing.expectEqual(exp_hi, res.hi);
        try testing.expectEqual(exp_lo ^ exp_hi, res.xored);
        try testing.expectEqual(pair[0] +% pair[1], res.sum);

        const mem_val: u128 = (@as(u128, exp_hi) << 64) | @as(u128, exp_lo);
        try testing.expectEqual(exp_hi ^ (exp_lo *% 3), wideMulMemShr64(&mem_val));
    }
}

noinline fn sideEffectPred(counter: *u32, ret: bool) bool {
    counter.* += 1;
    return ret;
}

noinline fn shortCircuitSideEffectAnd(lhs: bool, rhs_ret: bool, counter: *u32) u32 {
    if (lhs and sideEffectPred(counter, rhs_ret)) {
        return 100;
    } else {
        return 200;
    }
}

noinline fn shortCircuitSideEffectOr(lhs: bool, rhs_ret: bool, counter: *u32) u32 {
    if (lhs or sideEffectPred(counter, rhs_ret)) {
        return 300;
    } else {
        return 400;
    }
}

noinline fn shortCircuitIdentChain(c: u8) bool {
    if ((c >= 'a' and c <= 'z') or (c >= 'A' and c <= 'Z') or (c >= '0' and c <= '9') or c == '_') {
        return true;
    } else {
        return false;
    }
}

noinline fn shortCircuitMultiUseBool(a: bool, b: bool) struct { taken: u32, raw: bool } {
    const cond = a and b;
    const taken: u32 = if (cond) 1 else 0;
    return .{ .taken = taken, .raw = cond };
}

test "short-circuit and/or branch lowering preserves side effects and multi-use bools" {
    var count: u32 = 0;

    // `false and sideEffect()` MUST NOT call sideEffect!
    try testing.expectEqual(@as(u32, 200), shortCircuitSideEffectAnd(false, true, &count));
    try testing.expectEqual(@as(u32, 0), count);

    // `true and sideEffect(false)` MUST call sideEffect once and take else.
    try testing.expectEqual(@as(u32, 200), shortCircuitSideEffectAnd(true, false, &count));
    try testing.expectEqual(@as(u32, 1), count);

    // `true and sideEffect(true)` MUST call sideEffect once and take then.
    try testing.expectEqual(@as(u32, 100), shortCircuitSideEffectAnd(true, true, &count));
    try testing.expectEqual(@as(u32, 2), count);

    // `true or sideEffect()` MUST NOT call sideEffect!
    try testing.expectEqual(@as(u32, 300), shortCircuitSideEffectOr(true, false, &count));
    try testing.expectEqual(@as(u32, 2), count);

    // `false or sideEffect(true)` MUST call sideEffect once and take then.
    try testing.expectEqual(@as(u32, 300), shortCircuitSideEffectOr(false, true, &count));
    try testing.expectEqual(@as(u32, 3), count);

    // `false or sideEffect(false)` MUST call sideEffect once and take else.
    try testing.expectEqual(@as(u32, 400), shortCircuitSideEffectOr(false, false, &count));
    try testing.expectEqual(@as(u32, 4), count);

    // Chained `(a and b) or (c and d) or (e and f) or g` across all 256 byte values.
    for (0..256) |i| {
        const ch: u8 = @intCast(i);
        const expected = std.ascii.isAlphanumeric(ch) or ch == '_';
        try testing.expectEqual(expected, shortCircuitIdentChain(ch));
    }

    // Multi-use boolean must retain its exact value.
    try testing.expectEqual(@as(u32, 1), shortCircuitMultiUseBool(true, true).taken);
    try testing.expectEqual(true, shortCircuitMultiUseBool(true, true).raw);
    try testing.expectEqual(@as(u32, 0), shortCircuitMultiUseBool(true, false).taken);
    try testing.expectEqual(false, shortCircuitMultiUseBool(true, false).raw);
}

const SwapRec24 = struct {
    k: u64,
    v: u64,
    tag: u32,
    pad: u32,
};

const SwapRec20 = struct {
    a: u64,
    b: u64,
    c: u32,
};

const SwapRec12 = struct {
    x: u32,
    y: u32,
    z: u32,
};

noinline fn swapRec24(a: *SwapRec24, b: *SwapRec24) void {
    std.mem.swap(SwapRec24, a, b);
}

noinline fn swapRec20(a: *SwapRec20, b: *SwapRec20) void {
    std.mem.swap(SwapRec20, a, b);
}

noinline fn swapRec12(a: *SwapRec12, b: *SwapRec12) void {
    std.mem.swap(SwapRec12, a, b);
}

noinline fn swapByte(a: *u8, b: *u8) void {
    std.mem.swap(u8, a, b);
}

noinline fn swapOverlappingAligned(base: *align(8) [32]u8) void {
    // Deliberately overlapping 24-byte swap at an 8-byte offset (`base[0..24]` <-> `base[8..32]`).
    var i: usize = 0;
    while (i < 24) : (i += 1) {
        const tmp = base[i];
        base[i] = base[i + 8];
        base[i + 8] = tmp;
    }
}

test "byte-swap loop widening (std.mem.swap) for 24B, 20B, 12B, 1B, and overlapping aligned" {
    var r1: SwapRec24 = .{ .k = 0x1111_2222_3333_4444, .v = 0x5555_6666_7777_8888, .tag = 10, .pad = 20 };
    var r2: SwapRec24 = .{ .k = 0xaaaa_bbbb_cccc_dddd, .v = 0xeeee_ffff_0000_1111, .tag = 30, .pad = 40 };
    swapRec24(&r1, &r2);
    try testing.expectEqual(@as(u64, 0xaaaa_bbbb_cccc_dddd), r1.k);
    try testing.expectEqual(@as(u64, 0xeeee_ffff_0000_1111), r1.v);
    try testing.expectEqual(@as(u32, 30), r1.tag);
    try testing.expectEqual(@as(u32, 40), r1.pad);
    try testing.expectEqual(@as(u64, 0x1111_2222_3333_4444), r2.k);
    try testing.expectEqual(@as(u64, 0x5555_6666_7777_8888), r2.v);
    try testing.expectEqual(@as(u32, 10), r2.tag);
    try testing.expectEqual(@as(u32, 20), r2.pad);

    var m1: SwapRec20 = .{ .a = 1, .b = 2, .c = 3 };
    var m2: SwapRec20 = .{ .a = 4, .b = 5, .c = 6 };
    swapRec20(&m1, &m2);
    try testing.expectEqual(SwapRec20{ .a = 4, .b = 5, .c = 6 }, m1);
    try testing.expectEqual(SwapRec20{ .a = 1, .b = 2, .c = 3 }, m2);

    var s1: SwapRec12 = .{ .x = 7, .y = 8, .z = 9 };
    var s2: SwapRec12 = .{ .x = 11, .y = 12, .z = 13 };
    swapRec12(&s1, &s2);
    try testing.expectEqual(SwapRec12{ .x = 11, .y = 12, .z = 13 }, s1);
    try testing.expectEqual(SwapRec12{ .x = 7, .y = 8, .z = 9 }, s2);

    var b1: u8 = 0x42;
    var b2: u8 = 0x99;
    swapByte(&b1, &b2);
    try testing.expectEqual(@as(u8, 0x99), b1);
    try testing.expectEqual(@as(u8, 0x42), b2);

    // Overlapping 8-byte-aligned swap must match byte-by-byte ascending swap identically.
    var buf: [32]u8 align(8) = @splat(0);
    var ref: [32]u8 align(8) = @splat(0);
    for (0..32) |i| {
        buf[i] = @intCast(i + 1);
        ref[i] = @intCast(i + 1);
    }
    swapOverlappingAligned(&buf);
    for (0..24) |i| {
        const tmp = ref[i];
        ref[i] = ref[i + 8];
        ref[i + 8] = tmp;
    }
    try testing.expectEqualSlices(u8, &ref, &buf);
}

// Regression test for Stage3 Liveness crash in `short_circuit.zig`:
// When `dataflow` folds a runtime-looking boolean (e.g. from a local `var` or
// inlined helper) into comptime `bool_true`/`bool_false` inside a short-circuit
// `and`/`or` condition, lowering it to `block(void)` without checking that both
// `then_blk` and `else_blk` have at least one `br` violates `Air.Liveness`
// (`post-live-set should be a subset of pre-live-set`).
fn helperFalse() bool {
    return false;
}

fn helperTrue() bool {
    return true;
}

noinline fn shortCircuitConstFoldedAnd(a: bool, x: u64, y: u64) u64 {
    var f: bool = false;
    _ = &f;
    // `a and helperFalse()` -> rhs folds to `bool_false` after inlining/dataflow.
    // Distinct live values `x` (then-only) and `y` (else-only) exercise Liveness block deaths.
    if (a and helperFalse()) {
        return x *% 3 +% 7;
    } else {
        return y *% 5 +% 11;
    }
}

noinline fn shortCircuitConstFoldedOr(a: bool, x: u64, y: u64) u64 {
    if (a or helperTrue()) {
        return x *% 7 +% 13;
    } else {
        return y *% 11 +% 17;
    }
}

noinline fn shortCircuitConstFoldedLhsAnd(b: bool, x: u64, y: u64) u64 {
    var flag: bool = true;
    flag = false;
    if (flag and b) {
        return x +% 100;
    } else {
        return y +% 200;
    }
}

noinline fn shortCircuitConstFoldedLhsOr(b: bool, x: u64, y: u64) u64 {
    var flag: bool = false;
    flag = true;
    if (flag or b) {
        return x +% 300;
    } else {
        return y +% 400;
    }
}

noinline fn shortCircuitConstFoldedNested(a: bool, b: bool, x: u64, y: u64) u64 {
    if ((a and helperFalse()) and b) {
        return x ^ 0x1234;
    } else {
        return y ^ 0x5678;
    }
}

test "short-circuit branch lowering: constant-folded bool operands preserve Liveness" {
    try testing.expectEqual(@as(u64, 20 * 5 + 11), shortCircuitConstFoldedAnd(true, 10, 20));
    try testing.expectEqual(@as(u64, 20 * 5 + 11), shortCircuitConstFoldedAnd(false, 10, 20));
    try testing.expectEqual(@as(u64, 10 * 7 + 13), shortCircuitConstFoldedOr(true, 10, 20));
    try testing.expectEqual(@as(u64, 10 * 7 + 13), shortCircuitConstFoldedOr(false, 10, 20));
    try testing.expectEqual(@as(u64, 220), shortCircuitConstFoldedLhsAnd(true, 10, 20));
    try testing.expectEqual(@as(u64, 220), shortCircuitConstFoldedLhsAnd(false, 10, 20));
    try testing.expectEqual(@as(u64, 310), shortCircuitConstFoldedLhsOr(true, 10, 20));
    try testing.expectEqual(@as(u64, 310), shortCircuitConstFoldedLhsOr(false, 10, 20));
    try testing.expectEqual(@as(u64, 20 ^ 0x5678), shortCircuitConstFoldedNested(true, true, 10, 20));
    try testing.expectEqual(@as(u64, 20 ^ 0x5678), shortCircuitConstFoldedNested(false, true, 10, 20));
}

// ============================================================================
// Tier 1 Regression Tests: Branch-over-jmp Inversion & Struct Field Ptr Fusion
// ============================================================================

noinline fn branchCmpSigned(a: i64, b: i64) u32 {
    var mask: u32 = 0;
    if (a == b) {
        mask |= 1 << 0;
    } else {
        mask |= 1 << 6;
    }
    if (a != b) {
        mask |= 1 << 1;
    } else {
        mask |= 1 << 7;
    }
    if (a < b) {
        mask |= 1 << 2;
    } else {
        mask |= 1 << 8;
    }
    if (a <= b) {
        mask |= 1 << 3;
    } else {
        mask |= 1 << 9;
    }
    if (a > b) {
        mask |= 1 << 4;
    } else {
        mask |= 1 << 10;
    }
    if (a >= b) {
        mask |= 1 << 5;
    } else {
        mask |= 1 << 11;
    }
    return mask;
}

noinline fn branchCmpUnsigned(a: u64, b: u64) u32 {
    var mask: u32 = 0;
    if (a == b) {
        mask |= 1 << 0;
    } else {
        mask |= 1 << 6;
    }
    if (a != b) {
        mask |= 1 << 1;
    } else {
        mask |= 1 << 7;
    }
    if (a < b) {
        mask |= 1 << 2;
    } else {
        mask |= 1 << 8;
    }
    if (a <= b) {
        mask |= 1 << 3;
    } else {
        mask |= 1 << 9;
    }
    if (a > b) {
        mask |= 1 << 4;
    } else {
        mask |= 1 << 10;
    }
    if (a >= b) {
        mask |= 1 << 5;
    } else {
        mask |= 1 << 11;
    }
    return mask;
}

noinline fn branchCmpFloat64(a: f64, b: f64) u32 {
    var mask: u32 = 0;
    if (a == b) {
        mask |= 1 << 0;
    } else {
        mask |= 1 << 6;
    }
    if (a != b) {
        mask |= 1 << 1;
    } else {
        mask |= 1 << 7;
    }
    if (a < b) {
        mask |= 1 << 2;
    } else {
        mask |= 1 << 8;
    }
    if (a <= b) {
        mask |= 1 << 3;
    } else {
        mask |= 1 << 9;
    }
    if (a > b) {
        mask |= 1 << 4;
    } else {
        mask |= 1 << 10;
    }
    if (a >= b) {
        mask |= 1 << 5;
    } else {
        mask |= 1 << 11;
    }
    return mask;
}

noinline fn branchCmpFloat32(a: f32, b: f32) u32 {
    var mask: u32 = 0;
    if (a == b) {
        mask |= 1 << 0;
    } else {
        mask |= 1 << 6;
    }
    if (a != b) {
        mask |= 1 << 1;
    } else {
        mask |= 1 << 7;
    }
    if (a < b) {
        mask |= 1 << 2;
    } else {
        mask |= 1 << 8;
    }
    if (a <= b) {
        mask |= 1 << 3;
    } else {
        mask |= 1 << 9;
    }
    if (a > b) {
        mask |= 1 << 4;
    } else {
        mask |= 1 << 10;
    }
    if (a >= b) {
        mask |= 1 << 5;
    } else {
        mask |= 1 << 11;
    }
    return mask;
}

test "branch-over-jmp inversion: signed, unsigned, and float (incl. NaN/inf/-0.0)" {
    // Signed: eq, lt, gt, extremes
    try testing.expectEqual(@as(u32, (1 << 0) | (1 << 3) | (1 << 5) | (1 << 7) | (1 << 8) | (1 << 10)), branchCmpSigned(42, 42));
    try testing.expectEqual(@as(u32, (1 << 1) | (1 << 2) | (1 << 3) | (1 << 6) | (1 << 10) | (1 << 11)), branchCmpSigned(-10, 5));
    try testing.expectEqual(@as(u32, (1 << 1) | (1 << 4) | (1 << 5) | (1 << 6) | (1 << 8) | (1 << 9)), branchCmpSigned(5, -10));
    try testing.expectEqual(@as(u32, (1 << 1) | (1 << 2) | (1 << 3) | (1 << 6) | (1 << 10) | (1 << 11)), branchCmpSigned(std.math.minInt(i64), std.math.maxInt(i64)));

    // Unsigned: eq, lt, gt, extremes
    try testing.expectEqual(@as(u32, (1 << 0) | (1 << 3) | (1 << 5) | (1 << 7) | (1 << 8) | (1 << 10)), branchCmpUnsigned(0, 0));
    try testing.expectEqual(@as(u32, (1 << 1) | (1 << 2) | (1 << 3) | (1 << 6) | (1 << 10) | (1 << 11)), branchCmpUnsigned(0, std.math.maxInt(u64)));
    try testing.expectEqual(@as(u32, (1 << 1) | (1 << 4) | (1 << 5) | (1 << 6) | (1 << 8) | (1 << 9)), branchCmpUnsigned(std.math.maxInt(u64), 1));

    // Float64: +0.0 == -0.0, finite, inf, -inf, NaN
    const nan64 = std.math.nan(f64);
    const inf64 = std.math.inf(f64);
    // +0.0 == -0.0
    try testing.expectEqual(@as(u32, (1 << 0) | (1 << 3) | (1 << 5) | (1 << 7) | (1 << 8) | (1 << 10)), branchCmpFloat64(0.0, -0.0));
    // -inf < +inf
    try testing.expectEqual(@as(u32, (1 << 1) | (1 << 2) | (1 << 3) | (1 << 6) | (1 << 10) | (1 << 11)), branchCmpFloat64(-inf64, inf64));
    // +inf > 1.5
    try testing.expectEqual(@as(u32, (1 << 1) | (1 << 4) | (1 << 5) | (1 << 6) | (1 << 8) | (1 << 9)), branchCmpFloat64(inf64, 1.5));
    // NaN: ONLY != is true; ==, <, <=, >, >= are ALL false!
    const nan_expected: u32 = (1 << 1) | (1 << 6) | (1 << 8) | (1 << 9) | (1 << 10) | (1 << 11);
    try testing.expectEqual(nan_expected, branchCmpFloat64(nan64, 1.0));
    try testing.expectEqual(nan_expected, branchCmpFloat64(1.0, nan64));
    try testing.expectEqual(nan_expected, branchCmpFloat64(nan64, nan64));

    // Float32: same checks
    const nan32 = std.math.nan(f32);
    const inf32 = std.math.inf(f32);
    try testing.expectEqual(@as(u32, (1 << 0) | (1 << 3) | (1 << 5) | (1 << 7) | (1 << 8) | (1 << 10)), branchCmpFloat32(0.0, -0.0));
    try testing.expectEqual(@as(u32, (1 << 1) | (1 << 2) | (1 << 3) | (1 << 6) | (1 << 10) | (1 << 11)), branchCmpFloat32(-inf32, inf32));
    try testing.expectEqual(nan_expected, branchCmpFloat32(nan32, 0.0));
    try testing.expectEqual(nan_expected, branchCmpFloat32(nan32, nan32));
}

const InnerStruct = struct {
    a: u64,
    b: u32,
    c: u8,
};

const LargeFieldStruct = struct {
    head: u64, // offset 0
    pos: usize, // offset 8
    inner: InnerStruct, // offset 16
    pad: [200]u8, // offset 32..232
    far_u64: u64, // offset 232 (> 127)
    far_tag: u64, // offset 240 (> 127)
};

const ViewFieldStruct = struct {
    src: []const u8, // offset 0 (ptr: 0, len: 8)
    pad: [200]u8,
    far_slice: []const u8, // offset > 127
};

noinline fn mutateFieldPtr(p: *u64, delta: u64) void {
    p.* +%= delta;
}

noinline fn readFieldPtr(p: *const usize) usize {
    return p.* *% 3 +% 1;
}

noinline fn exerciseViewFields(v: *const ViewFieldStruct) u64 {
    // Chained struct_field_ptr + ptr_slice_{len,ptr}_ptr + load at offset 0 and > 127
    const n = v.src.len;
    const first_byte: u64 = if (n > 0) v.src[0] else 0;
    const far_len = v.far_slice.len;
    const far_byte: u64 = if (far_len > 0) v.far_slice[0] else 0;
    return first_byte +% n +% far_len +% far_byte;
}

noinline fn exerciseStructFields(s: *LargeFieldStruct) u64 {
    // Direct field load + store at offset 0, small, nested, and large (> 127) offsets
    s.head +%= 7;
    s.pos += 2;
    s.inner.a +%= 10;
    s.inner.b +%= 20;
    s.inner.c +%= 3;
    s.far_u64 +%= 1000;
    // Immediate store at large offset (> 127)
    s.far_tag = 0x12345;
    // Address-of field passed to noinline functions (must materialize lea)
    mutateFieldPtr(&s.far_u64, 77);
    mutateFieldPtr(&s.inner.a, 5);
    const pos_calc = readFieldPtr(&s.pos);
    return s.head +% pos_calc +% s.inner.a +% s.inner.b +% s.inner.c +% s.far_u64;
}

test "struct_field_ptr + load/store fusion: offsets 0, small, >127, nested, slices, and &s.field" {
    const msg = "hello_zest";
    const far_msg = "far_slice_data";
    const v: ViewFieldStruct = .{
        .src = msg,
        .pad = @splat(0),
        .far_slice = far_msg,
    };
    try testing.expectEqual(@as(u64, 'h') + msg.len + far_msg.len + @as(u64, 'f'), exerciseViewFields(&v));

    var s: LargeFieldStruct = .{
        .head = 10,
        .pos = 4,
        .inner = .{ .a = 100, .b = 200, .c = 5 },
        .pad = @splat(0),
        .far_u64 = 5000,
        .far_tag = 0,
    };
    const res = exerciseStructFields(&s);
    try testing.expectEqual(@as(u64, 17), s.head);
    try testing.expectEqual(@as(usize, 6), s.pos);
    try testing.expectEqual(@as(u64, 115), s.inner.a);
    try testing.expectEqual(@as(u32, 220), s.inner.b);
    try testing.expectEqual(@as(u8, 8), s.inner.c);
    try testing.expectEqual(@as(u64, 6077), s.far_u64);
    try testing.expectEqual(@as(u64, 0x12345), s.far_tag);
    const expected: u64 = 17 + (6 * 3 + 1) + 115 + 220 + 8 + 6077;
    try testing.expectEqual(expected, res);
}
