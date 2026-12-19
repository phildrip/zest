//! Runtime correctness test suite for ZestOpt (AIR-level self-hosted optimizer).
//!
//! Run with:
//!   ./zest-out/bin/zest test -OReleaseFast -fno-llvm zest-tests/opt_runtime_test.zig
//!   ./zest-out/bin/zest test -OReleaseFast -fno-llvm -fzest zest-tests/opt_runtime_test.zig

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

// ============================================================================
// Tier 2: Callee-Saved Register Pinning & Scalar `.alloc` Promotion Tests
// ============================================================================

noinline fn clobberScratchAndReturn(x: u64) u64 {
    var acc: u64 = x ^ 0x55aa55aa12345678;
    var i: usize = 0;
    while (i < 5) : (i += 1) {
        acc = (acc *% 0x9e3779b97f4a7c15) ^ (acc >> 13);
    }
    return acc;
}

noinline fn mutateEscapedU64(p: *u64, delta: u64) void {
    p.* +%= delta;
}

noinline fn exercisePinnedScalarsAcrossCalls(data: []const u64) u64 {
    var acc_u8: u8 = 1;
    var acc_i8: i8 = -3;
    var acc_u16: u16 = 100;
    var acc_i16: i16 = -200;
    var acc_u32: u32 = 1000;
    var acc_i32: i32 = -2000;
    var acc_u64: u64 = 0;
    var acc_i64: i64 = -7;
    var flag: bool = false;
    const elem_ref: *const u64 = &data[0];
    var opt_val: u64 = 0;

    var outer: usize = 0;
    while (outer < 4) : (outer += 1) {
        var i: usize = 0;
        while (i < data.len) : (i += 1) {
            const v = data[i];
            const mix = clobberScratchAndReturn(v +% outer);
            acc_u8 +%= @truncate(mix);
            acc_i8 +%= @as(i8, @bitCast(@as(u8, @truncate(mix >> 8))));
            acc_u16 +%= @truncate(mix >> 16);
            acc_i16 -%= @as(i16, @bitCast(@as(u16, @truncate(mix >> 24))));
            acc_u32 +%= @truncate(mix >> 32);
            acc_i32 +%= @as(i32, @bitCast(@as(u32, @truncate(mix))));
            acc_u64 +%= mix ^ elem_ref.* ^ data[(i + outer) % data.len];
            acc_i64 -%= @as(i64, @bitCast(v));
            flag = !flag;
            if (flag) opt_val = data[(i + outer) % data.len];
        }
    }
    return acc_u64 +%
        @as(u64, acc_u8) +%
        @as(u64, @bitCast(@as(i64, acc_i8))) +%
        @as(u64, acc_u16) +%
        @as(u64, @bitCast(@as(i64, acc_i16))) +%
        @as(u64, acc_u32) +%
        @as(u64, @bitCast(@as(i64, acc_i32))) +%
        @as(u64, @bitCast(acc_i64)) +%
        @as(u64, @intFromBool(flag)) +%
        opt_val;
}

noinline fn exerciseEscapedAndDisjointLoops(data: []const u64) u64 {
    var escaped: u64 = 10;
    var sum1: u64 = 0;
    var i: usize = 0;
    while (i < data.len) : (i += 1) {
        sum1 +%= data[i] *% 3;
        mutateEscapedU64(&escaped, data[i]);
    }
    // Disjoint second loop reusing the same callee-saved register pool
    var sum2: u64 = 0;
    var j: usize = 0;
    while (j < data.len) : (j += 1) {
        const old = sum2;
        sum2 = old +% data[j] ^ escaped;
        if (old > sum2) sum2 +%= 1;
    }
    // Disjoint third loop
    var sum3: u64 = 0;
    var k: usize = 0;
    while (k < data.len) : (k += 1) {
        sum3 ^= (data[k] +% sum1 +% sum2);
    }
    return escaped +% sum1 +% sum2 +% sum3;
}

noinline fn exerciseHighRegisterPressure(data: []const u64, dst: []u8, src: []const u8) u64 {
    var a0: u64 = 1;
    var a1: u64 = 2;
    var a2: u64 = 3;
    var a3: u64 = 4;
    var a4: u64 = 5;
    var a5: u64 = 6;
    var a6: u64 = 7;
    var a7: u64 = 8;
    var i: usize = 0;
    while (i < data.len) : (i += 1) {
        const v = data[i];
        const shift: u6 = @truncate(v & 31);
        const prod: u128 = @as(u128, v) * @as(u128, a0 +% 17);
        const lo: u64 = @truncate(prod);
        const hi: u64 = @truncate(prod >> 64);
        const denom: u64 = (v & 63) + 1;
        const q = lo / denom;
        const r = lo % denom;
        const s1 = (v << shift) ^ (hi >> shift);
        if (dst.len == src.len and dst.len > 0) {
            @memcpy(dst, src);
        }
        a0 +%= q +% s1;
        a1 ^= r +% a0;
        a2 +%= a1 +% v;
        a3 ^= a2 -% hi;
        a4 +%= a3 +% lo;
        a5 ^= a4 +% @as(u64, dst[i % dst.len]);
        a6 +%= a5 +% q;
        a7 ^= a6 +% r;
    }
    return a0 +% a1 +% a2 +% a3 +% a4 +% a5 +% a6 +% a7;
}

test "tier 2 register pinning: scalar alloc widths, calls, escaped allocs, disjoint loops, high pressure" {
    const data = [_]u64{ 11, 23, 37, 53, 71, 97, 131, 173 };
    const r1 = exercisePinnedScalarsAcrossCalls(&data);
    // Re-compute expected in a simple reference check via determinism + non-zero sanity
    const r1_again = exercisePinnedScalarsAcrossCalls(&data);
    try testing.expectEqual(r1, r1_again);
    try testing.expect(r1 != 0);

    // Verify exact value for escaped + disjoint loops
    var ref_escaped: u64 = 10;
    var ref_sum1: u64 = 0;
    for (data) |v| {
        ref_sum1 +%= v *% 3;
        ref_escaped +%= v;
    }
    var ref_sum2: u64 = 0;
    for (data) |v| {
        const old = ref_sum2;
        ref_sum2 = old +% v ^ ref_escaped;
        if (old > ref_sum2) ref_sum2 +%= 1;
    }
    var ref_sum3: u64 = 0;
    for (data) |v| {
        ref_sum3 ^= (v +% ref_sum1 +% ref_sum2);
    }
    try testing.expectEqual(ref_escaped +% ref_sum1 +% ref_sum2 +% ref_sum3, exerciseEscapedAndDisjointLoops(&data));

    var dst: [16]u8 = @splat(0);
    const src = "0123456789abcdef";
    const r3 = exerciseHighRegisterPressure(&data, &dst, src);
    try testing.expectEqualStrings(src, &dst);
    try testing.expect(r3 != 0);
    try testing.expectEqual(r3, exerciseHighRegisterPressure(&data, &dst, src));
}

// ============================================================================
// 26. Scalar Replacement of Aggregates (SROA) & Field-Load Splitting
// ============================================================================

const SroaEmpty = struct {};

const SroaPairWithZero = struct {
    x: u64,
    z0: void = {},
    y: u32,
    z1: SroaEmpty = .{},

    fn readSum(self: *const SroaPairWithZero) u64 {
        return self.x +% @as(u64, self.y);
    }
};

const SroaQuad = struct {
    a: u64,
    b: u64,
    c: u32,
    d: u16,
};

const SroaOuter = struct {
    inner: SroaPairWithZero,
    tag: u8,
};

noinline fn sroaConsumePair(p: SroaPairWithZero) u64 {
    return p.x *% 3 +% @as(u64, p.y) *% 5;
}

noinline fn sroaMutatePairPtr(p: *SroaPairWithZero) void {
    p.x +%= 100;
    p.y +%= 7;
}

const SroaParent = struct {
    header: u64,
    child: u64,
    footer: u64,
};

noinline fn sroaMutateFieldPtr(child_ptr: *u64) void {
    child_ptr.* +%= 50;
}

noinline fn sroaExerciseCopyAndConstMethod(n: u64) SroaPairWithZero {
    var a: SroaPairWithZero = .{ .x = n +% 1, .y = @truncate(n *% 3) };
    var b = a;
    b.x +%= 10;
    b.y +%= 20;

    // Loop modifying both `a` and `b` independently + `*const` method calls (`ptr_cast`).
    var i: u64 = 0;
    while (i < 8) : (i += 1) {
        a.x +%= i;
        b.y +%= @truncate(i *% 2);
        if ((i & 1) == 0) {
            a.y +%= @truncate(b.readSum() & 0xff);
        }
    }

    // Pass SROA'd struct by value to a `noinline` callee and verify `a` was not mutated by `b`.
    const from_b = sroaConsumePair(b);
    return .{
        .x = a.x ^ from_b,
        .y = a.y,
    };
}

noinline fn sroaExerciseQuadAndNested(seed: u64) u64 {
    var q: SroaQuad = .{
        .a = seed,
        .b = seed +% 1,
        .c = @truncate(seed +% 2),
        .d = @truncate(seed +% 3),
    };
    var outer: SroaOuter = .{
        .inner = .{ .x = seed *% 5, .y = @truncate(seed *% 7) },
        .tag = @truncate(seed),
    };

    var i: u64 = 0;
    while (i < 16) : (i += 1) {
        q.a +%= q.b ^ i;
        q.b +%= @as(u64, q.c);
        q.c +%= @as(u32, q.d);
        q.d +%= 1;

        outer.inner.x +%= q.a & 0xff;
        outer.inner.y +%= @truncate(outer.tag);
        outer.tag +%= 3;
    }
    return q.a ^ q.b ^ @as(u64, q.c) ^ @as(u64, q.d) ^ outer.inner.readSum() ^ @as(u64, outer.tag);
}

noinline fn sroaExerciseEscaped(seed: u64) u64 {
    // Escapes via `noinline` pointer mutator (must NOT be mis-split).
    var p: SroaPairWithZero = .{ .x = seed, .y = @truncate(seed +% 1) };
    sroaMutatePairPtr(&p);
    const r1 = p.readSum();

    // Field pointer escapes to a `noinline` mutator (must NOT be mis-split!).
    var parent: SroaParent = .{
        .header = seed *% 11,
        .child = seed *% 13,
        .footer = seed *% 17,
    };
    sroaMutateFieldPtr(&parent.child);
    const r2 = parent.header +% parent.child +% parent.footer;
    return r1 +% r2;
}

test "sroa: 2/3/4-field structs, zero-sized fields, copies, const methods, nested, and escapes" {
    // 1. Copy independence + `*const` method + return + `noinline` by-value pass
    const res = sroaExerciseCopyAndConstMethod(42);
    // Compute expected directly without optimization ambiguity
    var ref_a_x: u64 = 43;
    var ref_a_y: u32 = 126;
    const ref_b_x: u64 = 53;
    var ref_b_y: u32 = 146;
    var i: u64 = 0;
    while (i < 8) : (i += 1) {
        ref_a_x +%= i;
        ref_b_y +%= @truncate(i *% 2);
        if ((i & 1) == 0) {
            ref_a_y +%= @truncate((ref_b_x +% @as(u64, ref_b_y)) & 0xff);
        }
    }
    const ref_from_b = ref_b_x *% 3 +% @as(u64, ref_b_y) *% 5;
    try testing.expectEqual(ref_a_x ^ ref_from_b, res.x);
    try testing.expectEqual(ref_a_y, res.y);

    // 2. 4-field struct + nested struct with zero-sized fields
    var qa: u64 = 19;
    var qb: u64 = 20;
    var qc: u32 = 21;
    var qd: u16 = 22;
    var ox: u64 = 95;
    var oy: u32 = 133;
    var otag: u8 = 19;
    for (0..16) |k| {
        qa +%= qb ^ k;
        qb +%= @as(u64, qc);
        qc +%= @as(u32, qd);
        qd +%= 1;
        ox +%= qa & 0xff;
        oy +%= @as(u32, otag);
        otag +%= 3;
    }
    const expected_qn = qa ^ qb ^ @as(u64, qc) ^ @as(u64, qd) ^ (ox +% @as(u64, oy)) ^ @as(u64, otag);
    try testing.expectEqual(expected_qn, sroaExerciseQuadAndNested(19));

    // 3. Escaped structs (`noinline` struct pointer & field pointer mutators)
    const seed: u64 = 77;
    const expected_esc = ((seed +% 100) +% @as(u64, @as(u32, @truncate(seed +% 1)) +% 7)) +%
        (seed *% 11 +% (seed *% 13 +% 50) +% seed *% 17);
    try testing.expectEqual(expected_esc, sroaExerciseEscaped(seed));
}

// ============================================================================
// 29. UnwrapBlock: block(!T)+try/catch and block(?T)+is_non_null/is_null
// ============================================================================

const UnwrapErr = error{ FailA, FailB, OutOfRange };

const UnwrapBig = struct {
    k: u64,
    v: u64,
    tag: u32,
    found: bool,
};

noinline fn unwrapExternalMaybeFail(x: u64) UnwrapErr!UnwrapBig {
    if (x == 13) return error.FailB;
    if (x == 99) return error.OutOfRange;
    return .{ .k = x, .v = x *% 11, .tag = @truncate(x ^ 0x55), .found = (x & 1) != 0 };
}

fn unwrapLayer1(x: u64) UnwrapErr!UnwrapBig {
    if (x == 7) return error.FailA;
    if (x >= 10) return unwrapExternalMaybeFail(x); // runtime !T passthrough!
    return .{ .k = x +% 1, .v = x *% 3, .tag = @truncate(x), .found = true };
}

fn unwrapLayer2(x: u64) UnwrapErr!UnwrapBig {
    var r = try unwrapLayer1(x);
    r.v +%= 5;
    return r;
}

fn unwrapLayer3(x: u64) UnwrapErr!UnwrapBig {
    var r = try unwrapLayer2(x);
    r.k ^= 0xaa;
    return r;
}

noinline fn unwrapNestedTryCaller(x: u64) UnwrapErr!u64 {
    const r = try unwrapLayer3(x);
    return r.k +% r.v +% @as(u64, r.tag) +% @intFromBool(r.found);
}

fn unwrapVoidInner(x: u64, out: *u64) UnwrapErr!void {
    if (x == 0) return error.FailA;
    if (x == 1) return error.FailB;
    out.* +%= x *% 7;
}

noinline fn unwrapVoidTryAndCatch(x: u64, out: *u64) UnwrapErr!u64 {
    try unwrapVoidInner(x, out);
    // Also exercise `block(!T) + is_non_err/is_err + cond_br` via `catch`.
    const caught: u64 = blk: {
        const res: UnwrapErr!u64 = if (x == 2) error.OutOfRange else x +% 100;
        break :blk res catch |err| switch (err) {
            error.OutOfRange => 999,
            else => 888,
        };
    };
    return out.* +% caught;
}

noinline fn unwrapExternalOpt(x: u64) ?UnwrapBig {
    if ((x & 3) == 0) return null;
    return .{ .k = x, .v = x *% 5, .tag = @truncate(x), .found = true };
}

fn unwrapFindIndex(slice: []const u64, needle: u64) ?usize {
    for (slice, 0..) |item, idx| {
        if (item == needle) return idx;
    }
    return null;
}

fn unwrapFindPtr(slice: []u64, needle: u64) ?*u64 {
    if (unwrapFindIndex(slice, needle)) |idx| {
        return &slice[idx];
    }
    return null;
}

noinline fn unwrapOptPatterns(slice: []u64, needle: u64, x: u64, side_log: *u64) u64 {
    var acc: u64 = 0;

    // 1. `block(?*u64)` + `is_non_null` (exercises `ptr_cast(?*T, *T)` + nested `block(?usize)`!)
    if (unwrapFindPtr(slice, needle)) |ptr| {
        ptr.* +%= 10;
        side_log.* +%= 1;
        acc +%= ptr.*;
    } else {
        side_log.* +%= 100;
        acc +%= 7;
    }

    // 2. `block(?BigStruct)` with `is_null` (negated condition) + runtime `?T` passthrough
    const maybe_big: ?UnwrapBig = blk: {
        if (x == 1) break :blk null;
        if (x == 2) break :blk .{ .k = 20, .v = 30, .tag = 4, .found = false };
        break :blk unwrapExternalOpt(x);
    };
    if (maybe_big == null) {
        side_log.* +%= 1000;
        acc +%= 33;
    } else {
        const b = maybe_big.?;
        side_log.* +%= 10;
        acc +%= b.k +% b.v +% @as(u64, b.tag);
    }

    return acc;
}

fn unwrapAlwaysOk(x: u64) UnwrapErr!u64 {
    if ((x & 1) == 0) return x +% 11;
    return x +% 22;
}

fn unwrapAlwaysNonNull(x: u64) ?u64 {
    if ((x & 1) == 0) return x *% 3;
    return x *% 5;
}

noinline fn unwrapSingleSidedBlocks(x: u64) UnwrapErr!u64 {
    // All-OK `!u64` block inside a function that CAN error elsewhere (stresses Air.Liveness!)
    if (x == 42) return error.FailA;
    const a = try unwrapAlwaysOk(x);
    // All-non-null `?u64` block
    const b: u64 = if (unwrapAlwaysNonNull(x)) |v| v +% 1 else 0xdead;
    return a +% b;
}

test "unwrap_block: nested !BigStruct try, !void try/catch, ?usize/?*u64/?BigStruct, single-sided" {
    // 1. Nested !BigStruct + try + runtime !T passthrough
    try testing.expectError(error.FailA, unwrapNestedTryCaller(7));
    try testing.expectError(error.FailB, unwrapNestedTryCaller(13));
    try testing.expectError(error.OutOfRange, unwrapNestedTryCaller(99));

    // x = 4: layer1 -> {5, 12, 4, true}, layer2 -> v=17, layer3 -> k=5^0xaa=175
    try testing.expectEqual(@as(u64, (5 ^ 0xaa) + 17 + 4 + 1), try unwrapNestedTryCaller(4));
    // x = 20 (passthrough OK): {20, 220, 20^0x55, false} -> v=225, k=20^0xaa
    try testing.expectEqual(@as(u64, (20 ^ 0xaa) + 225 + (20 ^ 0x55) + 0), try unwrapNestedTryCaller(20));

    // 2. !void + try + catch
    var out: u64 = 10;
    try testing.expectError(error.FailA, unwrapVoidTryAndCatch(0, &out));
    try testing.expectEqual(@as(u64, 10), out);
    try testing.expectError(error.FailB, unwrapVoidTryAndCatch(1, &out));
    try testing.expectEqual(@as(u64, 10), out);
    try testing.expectEqual(@as(u64, (10 + 14) + 999), try unwrapVoidTryAndCatch(2, &out));
    try testing.expectEqual(@as(u64, 24), out);
    try testing.expectEqual(@as(u64, (24 + 35) + 105), try unwrapVoidTryAndCatch(5, &out));

    // 3. ?usize + ?*u64 (ptr_cast) + ?BigStruct (is_null + passthrough)
    var buf = [_]u64{ 10, 20, 30, 40 };
    var log: u64 = 0;
    // Hit needle=30 (becomes 40), x=1 (null)
    try testing.expectEqual(@as(u64, 40 + 33), unwrapOptPatterns(&buf, 30, 1, &log));
    try testing.expectEqual(@as(u64, 40), buf[2]);
    try testing.expectEqual(@as(u64, 1 + 1000), log);

    // Miss needle=99, x=2 (inline non-null)
    log = 0;
    try testing.expectEqual(@as(u64, 7 + 20 + 30 + 4), unwrapOptPatterns(&buf, 99, 2, &log));
    try testing.expectEqual(@as(u64, 100 + 10), log);

    // Hit needle=10 (becomes 20), x=8 (passthrough null: 8&3==0)
    log = 0;
    try testing.expectEqual(@as(u64, 20 + 33), unwrapOptPatterns(&buf, 10, 8, &log));
    try testing.expectEqual(@as(u64, 1 + 1000), log);

    // Miss needle=99, x=9 (passthrough non-null: {9, 45, 9, true})
    log = 0;
    try testing.expectEqual(@as(u64, 7 + 9 + 45 + 9), unwrapOptPatterns(&buf, 99, 9, &log));
    try testing.expectEqual(@as(u64, 100 + 10), log);

    // 4. All-OK !T and all-non-null ?T single-sided blocks
    try testing.expectError(error.FailA, unwrapSingleSidedBlocks(42));
    try testing.expectEqual(@as(u64, (6 + 11) + (6 * 3 + 1)), try unwrapSingleSidedBlocks(6));
    try testing.expectEqual(@as(u64, (7 + 22) + (7 * 5 + 1)), try unwrapSingleSidedBlocks(7));
}

// ============================================================================
// 26. Cross-Call Callee-Saved Pinning + Tagged-Union Load Splitting + ?Union Unwrap
// ============================================================================

const TestTreeNode = union(enum) {
    lit: i64,
    add: struct { lhs: u32, rhs: u32 },
    sub: struct { lhs: u32, rhs: u32 },
    mux: struct { cond: u32, t: u32, f: u32 },
};

const TestTreeErr = error{OutOfBounds};

noinline fn evalTestTree(nodes: []const TestTreeNode, idx: u32) TestTreeErr!i64 {
    if (idx >= nodes.len) return error.OutOfBounds;
    return switch (nodes[idx]) {
        .lit => |v| v,
        .add => |b| (try evalTestTree(nodes, b.lhs)) +% (try evalTestTree(nodes, b.rhs)),
        .sub => |b| (try evalTestTree(nodes, b.lhs)) -% (try evalTestTree(nodes, b.rhs)),
        .mux => |m| if ((try evalTestTree(nodes, m.cond)) & 1 != 0)
            try evalTestTree(nodes, m.t)
        else
            try evalTestTree(nodes, m.f),
    };
}

/// Alias-safety regression test: mutates `nodes[idx]` AFTER loading `const node = nodes[idx]`.
/// Tagged-union load splitting MUST NOT move tag/payload loads past the intervening store!
noinline fn unionLoadAliasSafety(nodes: []TestTreeNode, idx: usize) i64 {
    const node = nodes[idx];
    nodes[idx] = .{ .lit = -999999 };
    return switch (node) {
        .lit => |v| v,
        .add => |b| @as(i64, b.lhs) + @as(i64, b.rhs),
        .sub => |b| @as(i64, b.lhs) - @as(i64, b.rhs),
        .mux => |m| @as(i64, m.cond) + @as(i64, m.t) + @as(i64, m.f),
    };
}

const MiniTok = union(enum) {
    ident: u32,
    num: u64,
    sym: u8,
};

fn miniScanNext(buf: []const u8, pos: *usize) ?MiniTok {
    if (pos.* >= buf.len) return null;
    const c = buf[pos.*];
    pos.* += 1;
    if (c >= 'a' and c <= 'z') return .{ .ident = @as(u32, c) *% 31 };
    if (c >= '0' and c <= '9') return .{ .num = @as(u64, c - '0') *% 100 };
    return .{ .sym = c };
}

noinline fn runMiniScanner(input: []const u8) u64 {
    var pos: usize = 0;
    var acc: u64 = 0;
    while (miniScanNext(input, &pos)) |tok| {
        switch (tok) {
            .ident => |h| acc +%= h,
            .num => |n| acc ^= n,
            .sym => |s| acc +%= s,
        }
    }
    return acc;
}

fn maybeOverwriteNull(x: u32) ?MiniTok {
    var res: ?MiniTok = .{ .ident = x };
    if ((x & 1) != 0) {
        res = null;
    }
    return res;
}

noinline fn runMaybeOverwriteNull(x: u32) u64 {
    if (maybeOverwriteNull(x)) |tok| {
        return switch (tok) {
            .ident => |h| h + 10,
            .num => |n| n,
            .sym => |s| s,
        };
    }
    return 777;
}

test "cross-call pinning, tagged-union load splitting (alias-safe), and ?Union unwrap" {
    // 1. Recursive tree eval (exercises cross-call slice+scalar pinning and union load splitting)
    const tree = [_]TestTreeNode{
        .{ .lit = 10 }, // 0
        .{ .lit = 25 }, // 1
        .{ .lit = 7 }, // 2 (odd)
        .{ .lit = 4 }, // 3 (even)
        .{ .add = .{ .lhs = 0, .rhs = 1 } }, // 4: 35
        .{ .sub = .{ .lhs = 4, .rhs = 2 } }, // 5: 28
        .{ .mux = .{ .cond = 2, .t = 5, .f = 0 } }, // 6: odd -> 28
        .{ .mux = .{ .cond = 3, .t = 5, .f = 1 } }, // 7: even -> 25
        .{ .add = .{ .lhs = 6, .rhs = 7 } }, // 8: 53
        .{ .add = .{ .lhs = 0, .rhs = 99 } }, // 9: OOB error
    };
    try testing.expectEqual(@as(i64, 10), try evalTestTree(&tree, 0));
    try testing.expectEqual(@as(i64, 35), try evalTestTree(&tree, 4));
    try testing.expectEqual(@as(i64, 28), try evalTestTree(&tree, 5));
    try testing.expectEqual(@as(i64, 28), try evalTestTree(&tree, 6));
    try testing.expectEqual(@as(i64, 25), try evalTestTree(&tree, 7));
    try testing.expectEqual(@as(i64, 53), try evalTestTree(&tree, 8));
    try testing.expectError(error.OutOfBounds, evalTestTree(&tree, 9));
    try testing.expectError(error.OutOfBounds, evalTestTree(&tree, 100));

    // 2. Tagged-union load splitting alias-safety: mutation after load MUST NOT be observed
    var mut_nodes = [_]TestTreeNode{
        .{ .lit = 12345 },
        .{ .add = .{ .lhs = 40, .rhs = 60 } },
        .{ .mux = .{ .cond = 3, .t = 4, .f = 5 } },
    };
    try testing.expectEqual(@as(i64, 12345), unionLoadAliasSafety(&mut_nodes, 0));
    try testing.expectEqual(@as(i64, 100), unionLoadAliasSafety(&mut_nodes, 1));
    try testing.expectEqual(@as(i64, 12), unionLoadAliasSafety(&mut_nodes, 2));
    // Verify the mutations actually happened
    try testing.expectEqual(@as(i64, -999999), mut_nodes[0].lit);
    try testing.expectEqual(@as(i64, -999999), mut_nodes[1].lit);
    try testing.expectEqual(@as(i64, -999999), mut_nodes[2].lit);

    // 3. ?MiniTok unwrap_block payload-ptr recognition + overwrite-with-null safety
    const expected_scan: u64 = ((@as(u64, 'a') * 31) ^ 500) + '!' + (@as(u64, 'z') * 31);
    try testing.expectEqual(expected_scan, runMiniScanner("a5!z"));
    try testing.expectEqual(@as(u64, 0), runMiniScanner(""));
    try testing.expectEqual(@as(u64, 14), runMaybeOverwriteNull(4));
    try testing.expectEqual(@as(u64, 777), runMaybeOverwriteNull(5));
}

// ============================================================================
// 26. Tagged-Union Block Threading, Small-Array SROA, and Small-Struct Block Scalarization
// ============================================================================

const MixedTag = enum(u8) { empty, small_int, pair, big_val };

const MixedUnion = union(MixedTag) {
    empty: void,
    small_int: u16,
    pair: struct { a: u32, flag: bool },
    big_val: u64,
};

fn buildMixedUnion(sel: u32, x: u64) MixedUnion {
    return switch (sel & 3) {
        0 => .empty,
        1 => .{ .small_int = @truncate(x +% 7) },
        2 => .{ .pair = .{ .a = @truncate(x *% 3), .flag = (x & 1) != 0 } },
        else => .{ .big_val = x *% 11 +% 5 },
    };
}

noinline fn testMixedUnionSwitch(sel: u32, x: u64) u64 {
    var acc: u64 = 0;
    const u = buildMixedUnion(sel, x);
    // Intervening independent local update between union production and switch
    acc +%= @as(u64, sel) *% 2;
    const delta: u64 = switch (u) {
        .empty => 42,
        .small_int => |v| @as(u64, v) +% 100,
        .pair => |p| @as(u64, p.a) *% 5 +% @intFromBool(p.flag),
        .big_val => |b| b ^ 0xFF,
    };
    return acc +% delta;
}

noinline fn testUnionMultiTagAndElse(sel: u32, x: u64) u64 {
    const u: MixedUnion = blk: {
        if (sel == 0) break :blk .empty;
        if (sel == 1) break :blk .{ .small_int = @truncate(x) };
        if (sel == 2) break :blk .{ .pair = .{ .a = @truncate(x), .flag = true } };
        break :blk .{ .big_val = x +% 9 };
    };
    return switch (u) {
        .empty, .small_int => 111,
        .big_val => |b| b *% 2,
        else => 999,
    };
}

noinline fn testUnionSingleReachableTag(x: u64) u64 {
    const u: MixedUnion = blk: {
        if (x > 10) {
            break :blk .{ .big_val = x +% 1 };
        }
        break :blk .{ .big_val = x *% 2 };
    };
    return switch (u) {
        .empty => 0,
        .small_int => |v| v,
        .pair => |p| p.a,
        .big_val => |b| b +% 3,
    };
}

const FakeSlice = struct {
    ptrs: [2]*[4]u8,
    len: usize,
    cap: usize,
};

noinline fn testSmallArraySroaStruct(buf0: *[4]u8, buf1: *[4]u8, n: usize) u64 {
    var s: FakeSlice = .{
        .ptrs = undefined,
        .len = n,
        .cap = n * 2,
    };
    s.ptrs[0] = buf0;
    s.ptrs[1] = buf1;
    var acc: u64 = 0;
    for (0..s.len) |i| {
        acc +%= @as(u64, s.ptrs[0][i]) +% @as(u64, s.ptrs[1][i]) *% 3;
    }
    return acc +% s.cap;
}

noinline fn testSmallArraySroaConstAndDynamic(seed: u64, dyn_idx: usize) u64 {
    // Constant-indexed `[4]u64` (eligible for small-array SROA)
    var c_arr: [4]u64 = .{ seed, seed +% 1, seed +% 2, seed +% 3 };
    c_arr[1] +%= 10;
    c_arr[3] ^= 0x55;
    const c_sum = c_arr[0] +% c_arr[1] +% c_arr[2] +% c_arr[3];

    // Dynamically-indexed `[4]u64` (MUST NOT be mis-split!)
    var d_arr: [4]u64 = .{ seed *% 2, seed *% 3, seed *% 5, seed *% 7 };
    d_arr[dyn_idx & 3] +%= 100;
    const d_val = d_arr[(dyn_idx +% 1) & 3] +% d_arr[dyn_idx & 3];

    return c_sum ^ d_val;
}

const ThreeField24 = struct {
    key_val: u64,
    val: u64,
    found: bool,
};

noinline fn testStructBlockScalarize(a: u64, b: u64, mode: u32) u64 {
    // Nested 24-byte 3-field struct blocks where `key_val` is unused at outer level
    // and `found` + `val` are used on all paths.
    var bonus: u64 = 0;
    const outer: ThreeField24 = outer_blk: {
        const inner: ThreeField24 = inner_blk: {
            if (mode == 0) {
                break :inner_blk .{ .key_val = a, .val = b, .found = true };
            }
            if (mode == 1) {
                break :inner_blk .{ .key_val = b, .val = a, .found = false };
            }
            break :inner_blk .{ .key_val = a +% b, .val = a *% 2, .found = true };
        };
        if (!inner.found) {
            bonus +%= inner.key_val +% 5;
        }
        break :outer_blk inner;
    };
    return outer.val +% bonus +% (if (outer.found) @as(u64, 10) else @as(u64, 20));
}

test "tagged-union block threading, small-array SROA, and small-struct block scalarization" {
    // 1. 4-way tagged union (void, u16, struct, u64) + intervening local update
    try testing.expectEqual(@as(u64, 0 + 42), testMixedUnionSwitch(0, 10));
    try testing.expectEqual(@as(u64, 2 + (17 + 100)), testMixedUnionSwitch(1, 10));
    try testing.expectEqual(@as(u64, 4 + (33 * 5 + 1)), testMixedUnionSwitch(2, 11));
    try testing.expectEqual(@as(u64, 6 + ((10 * 11 + 5) ^ 0xFF)), testMixedUnionSwitch(3, 10));

    // 2. Multi-tag case & else case
    try testing.expectEqual(@as(u64, 111), testUnionMultiTagAndElse(0, 5));
    try testing.expectEqual(@as(u64, 111), testUnionMultiTagAndElse(1, 5));
    try testing.expectEqual(@as(u64, 999), testUnionMultiTagAndElse(2, 5));
    try testing.expectEqual(@as(u64, (5 + 9) * 2), testUnionMultiTagAndElse(3, 5));

    // 3. Single reachable tag (k == 1)
    try testing.expectEqual(@as(u64, 20 + 1 + 3), testUnionSingleReachableTag(20));
    try testing.expectEqual(@as(u64, 4 * 2 + 3), testUnionSingleReachableTag(4));

    // 4. Small-array SROA inside struct ([2][*]u8) + const/dynamic [4]u64
    var b0 = [_]u8{ 1, 2, 3, 4 };
    var b1 = [_]u8{ 10, 20, 30, 40 };
    // sum(b0) = 10, sum(b1)*3 = 300, cap = 8 => 318
    try testing.expectEqual(@as(u64, 318), testSmallArraySroaStruct(&b0, &b1, 4));

    for (0..4) |di| {
        const seed: u64 = 17;
        const c_sum: u64 = seed +% (seed +% 1 +% 10) +% (seed +% 2) +% ((seed +% 3) ^ 0x55);
        var exp_d = [4]u64{ seed *% 2, seed *% 3, seed *% 5, seed *% 7 };
        exp_d[di] +%= 100;
        const d_val = exp_d[(di + 1) & 3] +% exp_d[di];
        try testing.expectEqual(c_sum ^ d_val, testSmallArraySroaConstAndDynamic(seed, di));
    }

    // 5. 24-byte 3-field block(SmallStruct) scalarization
    try testing.expectEqual(@as(u64, 210), testStructBlockScalarize(100, 200, 0));
    try testing.expectEqual(@as(u64, 100 + 205 + 20), testStructBlockScalarize(100, 200, 1));
    try testing.expectEqual(@as(u64, 200 + 10), testStructBlockScalarize(100, 200, 2));
}

// ============================================================================
// Return-Block Tail Distribution, Packed-Struct Bit-Test & Mask Folding,
// Range Check / Dual-Range / Constant-Set Bitmask Folding
// ============================================================================

const RetBlockErr = error{ OutOfBounds, BadOp };

const RetEvalNode = union(enum) {
    lit: i64,
    add: struct { lhs: u32, rhs: u32 },
    sub: struct { lhs: u32, rhs: u32 },
    fail: void,
};

noinline fn retBlockEval(nodes: []const RetEvalNode, idx: u32) RetBlockErr!i64 {
    if (idx >= nodes.len) return error.OutOfBounds;
    return switch (nodes[idx]) {
        .lit => |v| v,
        .add => |b| (try retBlockEval(nodes, b.lhs)) +% (try retBlockEval(nodes, b.rhs)),
        .sub => |b| (try retBlockEval(nodes, b.lhs)) -% (try retBlockEval(nodes, b.rhs)),
        .fail => error.BadOp,
    };
}

const BigRetStruct = struct {
    a: u64,
    b: u64,
    c: u64,
    d: u64,
};

noinline fn retBlockBigStruct(sel: u32, seed: u64) BigRetStruct {
    return switch (sel) {
        0 => .{ .a = seed, .b = seed +% 1, .c = seed +% 2, .d = seed +% 3 },
        1 => .{ .a = seed *% 2, .b = seed *% 3, .c = seed *% 5, .d = seed *% 7 },
        else => blk: {
            if ((seed & 1) == 0) break :blk .{ .a = 10, .b = 20, .c = 30, .d = 40 };
            break :blk .{ .a = 11, .b = 22, .c = 33, .d = 44 };
        },
    };
}

const PackedMeta = packed struct(u8) {
    fingerprint: u7 = 0,
    used: u1 = 0,

    fn isUsed(self: PackedMeta) bool {
        return self.used == 1;
    }

    fn isFree(self: PackedMeta) bool {
        return self.used == 0;
    }
};

noinline fn testBitMaskAndSignFoldU8(x: u8) u8 {
    var out: u8 = 0;
    const m: PackedMeta = @bitCast(x);
    if (m.isUsed()) out |= 1;
    if (m.isFree()) out |= 2;
    // Redundant mask after unsigned shift: (x >> 7) & 1
    if (((x >> 7) & 1) == 1) out |= 4;
    if (((x >> 7) & 1) == 0) out |= 8;
    // Non-MSB bit test (must NOT be misfolded!)
    if (@as(u1, @truncate(x >> 4)) == 1) out |= 16;
    if (((x >> 4) & 0x0f) == 0) out |= 32;
    return out;
}

noinline fn testBitMaskAndSignFoldU64(x: u64) u8 {
    var out: u8 = 0;
    if (((x >> 63) & 1) == 1) out |= 1;
    if ((x >> 63) == 0) out |= 2;
    if (((x >> 56) & 0xff) == 0) out |= 4;
    return out;
}

noinline fn testRangeCheckU8(c: u8) u8 {
    var mask: u8 = 0;
    if (c >= 'a' and c <= 'z') mask |= 1;
    if (c >= '0' and c <= '9') mask |= 2;
    if ((c >= 'a' and c <= 'z') or (c >= 'A' and c <= 'Z')) mask |= 4;
    if ((c >= 'a' and c <= 'z') or (c >= 'A' and c <= 'Z') or (c >= '0' and c <= '9') or c == '_') mask |= 8;
    if (c == ' ' or c == '\t' or c == '\n' or c == '\r') mask |= 16;
    return mask;
}

noinline fn testRangeCheckI8(x: i8) u8 {
    var mask: u8 = 0;
    if (x >= -10 and x <= 10) mask |= 1;
    if (x > -5 and x < 5) mask |= 2;
    if (x >= -128 and x <= -120) mask |= 4;
    if (x >= 120 and x <= 127) mask |= 8;
    return mask;
}

test "return-block tail distribution, packed-struct bit-test folding, and range/bitmask folding" {
    // 1. Return-block tail distribution (`!i64` recursive eval + `BigRetStruct`)
    const nodes = [_]RetEvalNode{
        .{ .lit = 10 },
        .{ .lit = 32 },
        .{ .add = .{ .lhs = 0, .rhs = 1 } }, // 42
        .{ .sub = .{ .lhs = 2, .rhs = 0 } }, // 32
        .{ .fail = {} },
        .{ .add = .{ .lhs = 0, .rhs = 4 } }, // propagates BadOp
        .{ .add = .{ .lhs = 0, .rhs = 99 } }, // propagates OutOfBounds
    };
    try testing.expectEqual(@as(i64, 10), try retBlockEval(&nodes, 0));
    try testing.expectEqual(@as(i64, 42), try retBlockEval(&nodes, 2));
    try testing.expectEqual(@as(i64, 32), try retBlockEval(&nodes, 3));
    try testing.expectError(error.BadOp, retBlockEval(&nodes, 4));
    try testing.expectError(error.BadOp, retBlockEval(&nodes, 5));
    try testing.expectError(error.OutOfBounds, retBlockEval(&nodes, 6));
    try testing.expectError(error.OutOfBounds, retBlockEval(&nodes, 7));

    const bs0 = retBlockBigStruct(0, 100);
    try testing.expectEqual(BigRetStruct{ .a = 100, .b = 101, .c = 102, .d = 103 }, bs0);
    const bs1 = retBlockBigStruct(1, 10);
    try testing.expectEqual(BigRetStruct{ .a = 20, .b = 30, .c = 50, .d = 70 }, bs1);
    try testing.expectEqual(BigRetStruct{ .a = 10, .b = 20, .c = 30, .d = 40 }, retBlockBigStruct(2, 4));
    try testing.expectEqual(BigRetStruct{ .a = 11, .b = 22, .c = 33, .d = 44 }, retBlockBigStruct(2, 5));

    // 2. Packed-struct bit-test & mask folding (exhaustive over all 256 u8 values + u64 edges)
    for (0..256) |v_usize| {
        const x: u8 = @intCast(v_usize);
        var exp: u8 = 0;
        if ((x & 0x80) != 0) exp |= 1 | 4 else exp |= 2 | 8;
        if (((x >> 4) & 1) == 1) exp |= 16;
        if (x < 16) exp |= 32;
        try testing.expectEqual(exp, testBitMaskAndSignFoldU8(x));
    }
    try testing.expectEqual(@as(u8, 2 | 4), testBitMaskAndSignFoldU64(0));
    try testing.expectEqual(@as(u8, 2 | 4), testBitMaskAndSignFoldU64(0x00ff_ffff_ffff_ffff));
    try testing.expectEqual(@as(u8, 2), testBitMaskAndSignFoldU64(0x7fff_ffff_ffff_ffff));
    try testing.expectEqual(@as(u8, 1), testBitMaskAndSignFoldU64(0x8000_0000_0000_0000));
    try testing.expectEqual(@as(u8, 1), testBitMaskAndSignFoldU64(0xffff_ffff_ffff_ffff));

    // 3. Range check, dual-range case-mask, and constant-set bitmask folding (exhaustive over all 256 u8 values)
    for (0..256) |v_usize| {
        const c: u8 = @intCast(v_usize);
        const is_lower = (v_usize >= 'a') and (v_usize <= 'z');
        const is_upper = (v_usize >= 'A') and (v_usize <= 'Z');
        const is_digit = (v_usize >= '0') and (v_usize <= '9');
        const is_ws = (v_usize == ' ') or (v_usize == '\t') or (v_usize == '\n') or (v_usize == '\r');
        var exp: u8 = 0;
        if (is_lower) exp |= 1;
        if (is_digit) exp |= 2;
        if (is_lower or is_upper) exp |= 4;
        if (is_lower or is_upper or is_digit or v_usize == '_') exp |= 8;
        if (is_ws) exp |= 16;
        try testing.expectEqual(exp, testRangeCheckU8(c));
    }

    // 4. Signed range check folding (exhaustive over all 256 i8 values including min/max)
    for (0..256) |v_usize| {
        const x: i8 = @bitCast(@as(u8, @intCast(v_usize)));
        const xi: i32 = x;
        var exp: u8 = 0;
        if (xi >= -10 and xi <= 10) exp |= 1;
        if (xi > -5 and xi < 5) exp |= 2;
        if (xi >= -128 and xi <= -120) exp |= 4;
        if (xi >= 120 and xi <= 127) exp |= 8;
        try testing.expectEqual(exp, testRangeCheckI8(x));
    }
}

// ============================================================================
// 23. x86_64 LEA Mul-by-3/5/9, 4-Way Associative Reduction Splitting,
//     and Sunk >16B Struct Field Loads (with alias-safety mutation check)
// ============================================================================

noinline fn mulLeaU32(x: u32) [6]u32 {
    return .{ x *% 3, 3 *% x, x *% 5, 5 *% x, x *% 9, 9 *% x };
}

noinline fn mulLeaI32(x: i32) [6]i32 {
    return .{ x *% 3, 3 *% x, x *% 5, 5 *% x, x *% 9, 9 *% x };
}

noinline fn mulLeaU64(x: u64) [6]u64 {
    return .{ x *% 3, 3 *% x, x *% 5, 5 *% x, x *% 9, 9 *% x };
}

noinline fn mulLeaI64(x: i64) [6]i64 {
    return .{ x *% 3, 3 *% x, x *% 5, 5 *% x, x *% 9, 9 *% x };
}

noinline fn mulExactLeaI64(x: i64) i64 {
    return (x * 3) + (5 * x) + (x * 9);
}

noinline fn reduceAddWrapU64(data: []const u64, init: u64) u64 {
    var acc: u64 = init;
    var i: usize = 0;
    while (i < data.len) : (i += 1) {
        acc +%= data[i];
    }
    return acc;
}

noinline fn reduceXorU64(data: []const u64, init: u64) u64 {
    var acc: u64 = init;
    var i: usize = 0;
    while (i < data.len) : (i += 1) {
        acc ^= data[i];
    }
    return acc;
}

noinline fn reduceBitOrU32(data: []const u32, init: u32) u32 {
    var acc: u32 = init;
    var i: usize = 0;
    while (i < data.len) : (i += 1) {
        acc |= data[i];
    }
    return acc;
}

noinline fn reduceBitAndI32(data: []const i32, init: i32) i32 {
    var acc: i32 = init;
    var i: usize = 0;
    while (i < data.len) : (i += 1) {
        acc &= data[i];
    }
    return acc;
}

const BigRecord24 = struct {
    key: u64,
    val: u64,
    tag: u32,
    flags: u32,
};

noinline fn bigRecordLessThan(a_ptr: *const BigRecord24, b_ptr: *const BigRecord24) bool {
    const a = a_ptr.*;
    const b = b_ptr.*;
    if (a.key != b.key) return a.key < b.key;
    return a.tag < b.tag;
}

noinline fn bigRecordLoadThenMutate(rec: *BigRecord24) u64 {
    // Whole-struct load BEFORE mutation: must NOT sink field loads past the store!
    const snap = rec.*;
    rec.key = 0xdeadbeef;
    rec.tag = 0xbad0cafe;
    return snap.key +% @as(u64, snap.tag);
}

test "x86_64 LEA mul 3/5/9, 4-way associative reductions, and sunk >16B field loads" {
    // 1. LEA mul by 3, 5, 9 on u32, i32, u64, i64 (including wraparound / min / max)
    const u32_cases = [_]u32{ 0, 1, 2, 7, 0x5555_5555, 0x8000_0000, std.math.maxInt(u32) };
    for (u32_cases) |x| {
        const got = mulLeaU32(x);
        const w: u64 = x;
        const e3: u32 = @truncate(w * 3);
        const e5: u32 = @truncate(w * 5);
        const e9: u32 = @truncate(w * 9);
        try testing.expectEqual([6]u32{ e3, e3, e5, e5, e9, e9 }, got);
    }

    const i32_cases = [_]i32{ 0, 1, -1, -7, 42, std.math.minInt(i32), std.math.maxInt(i32) };
    for (i32_cases) |x| {
        const got = mulLeaI32(x);
        const w: i64 = x;
        const e3: i32 = @truncate(w * 3);
        const e5: i32 = @truncate(w * 5);
        const e9: i32 = @truncate(w * 9);
        try testing.expectEqual([6]i32{ e3, e3, e5, e5, e9, e9 }, got);
    }

    const u64_cases = [_]u64{ 0, 1, 2, 13, 0x5555_5555_5555_5555, 0x8000_0000_0000_0000, std.math.maxInt(u64) };
    for (u64_cases) |x| {
        const got = mulLeaU64(x);
        const w: u128 = x;
        const e3: u64 = @truncate(w * 3);
        const e5: u64 = @truncate(w * 5);
        const e9: u64 = @truncate(w * 9);
        try testing.expectEqual([6]u64{ e3, e3, e5, e5, e9, e9 }, got);
    }

    const i64_cases = [_]i64{ 0, 1, -1, -19, 1234567, std.math.minInt(i64), std.math.maxInt(i64) };
    for (i64_cases) |x| {
        const got = mulLeaI64(x);
        const w: i128 = x;
        const e3: i64 = @truncate(w * 3);
        const e5: i64 = @truncate(w * 5);
        const e9: i64 = @truncate(w * 9);
        try testing.expectEqual([6]i64{ e3, e3, e5, e5, e9, e9 }, got);
    }
    try testing.expectEqual(@as(i64, -170), mulExactLeaI64(-10));
    try testing.expectEqual(@as(i64, 1700), mulExactLeaI64(100));

    // 2. 4-way associative reduction splitting across edge lengths
    var data64: [100]u64 = @splat(0);
    var data32: [100]u32 = @splat(0);
    var datai32: [100]i32 = @splat(0);
    for (0..100) |i| {
        const v = (@as(u64, i) *% 0x9e3779b97f4a7c15) ^ 0x1234_5678_9abc_def0;
        data64[i] = v;
        data32[i] = @truncate(v);
        datai32[i] = @bitCast(@as(u32, 0xffff_ff00) | @as(u32, @intCast(i)));
    }
    const lens = [_]usize{ 0, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 100 };
    for (lens) |n| {
        var exp_add: u64 = 0xfeed_face;
        var exp_xor: u64 = 0xcafe_babe;
        var exp_or: u32 = 0x1001;
        var exp_and: i32 = -1;
        for (0..n) |i| {
            exp_add +%= data64[i];
            exp_xor ^= data64[i];
            exp_or |= data32[i];
            exp_and &= datai32[i];
        }
        try testing.expectEqual(exp_add, reduceAddWrapU64(data64[0..n], 0xfeed_face));
        try testing.expectEqual(exp_xor, reduceXorU64(data64[0..n], 0xcafe_babe));
        try testing.expectEqual(exp_or, reduceBitOrU32(data32[0..n], 0x1001));
        try testing.expectEqual(exp_and, reduceBitAndI32(datai32[0..n], -1));
    }

    // 3. Sunk >16B struct field loads + alias-safety mutation test
    const r1: BigRecord24 = .{ .key = 10, .val = 111, .tag = 5, .flags = 1 };
    const r2: BigRecord24 = .{ .key = 20, .val = 222, .tag = 1, .flags = 2 };
    const r3: BigRecord24 = .{ .key = 10, .val = 333, .tag = 9, .flags = 3 };
    try testing.expect(bigRecordLessThan(&r1, &r2));
    try testing.expect(!bigRecordLessThan(&r2, &r1));
    try testing.expect(bigRecordLessThan(&r1, &r3));
    try testing.expect(!bigRecordLessThan(&r3, &r1));
    try testing.expect(!bigRecordLessThan(&r1, &r1));

    var mut_rec: BigRecord24 = .{ .key = 42, .val = 999, .tag = 7, .flags = 3 };
    try testing.expectEqual(@as(u64, 49), bigRecordLoadThenMutate(&mut_rec));
    try testing.expectEqual(@as(u64, 0xdeadbeef), mut_rec.key);
    try testing.expectEqual(@as(u32, 0xbad0cafe), mut_rec.tag);
}

// ============================================================================
// Push 2 regression tests:
// 1. Overlap-safe direct `load + store` fusion (12B, 16B, 24B, 32B, >32B)
// 2. `mul` by `{3, 5, 9} * 2^k` (u32, i32, u64, i64 + ptr_elem_ptr strides)
// 3. `.is_null` / `.is_non_null` & `.optional_payload` register fast paths
// 4. `pinned_load_alias` + `tryFusePinnedRegRmw` (interval-sharing & clobber safety)
// 5. Constant-size `.memcpy` inline fast path (0..=64 bytes)
// ============================================================================

const Copy12 = extern struct { a: u32, b: u32, c: u32 };
const Copy16 = extern struct { a: u64, b: u64 };
const Copy24 = extern struct { a: u64, b: u64, c: u64 };
const Copy32 = extern struct { a: u64, b: u64, c: u64, d: u64 };
const Copy48 = extern struct { a: u64, b: u64, c: u64, d: u64, e: u64, f: u64 };

noinline fn copyOverlap12(b: []u32, dst_off: usize, src_off: usize) void {
    b[dst_off..][0..3].* = b[src_off..][0..3].*;
}
noinline fn copyOverlap16(b: []u64, dst_off: usize, src_off: usize) void {
    b[dst_off..][0..2].* = b[src_off..][0..2].*;
}
noinline fn copyOverlap24(b: []u64, dst_off: usize, src_off: usize) void {
    b[dst_off..][0..3].* = b[src_off..][0..3].*;
}
noinline fn copyOverlap32(b: []u64, dst_off: usize, src_off: usize) void {
    b[dst_off..][0..4].* = b[src_off..][0..4].*;
}
noinline fn copyAgg24Self(p: *[3]u64) void {
    p.* = p.*;
}
noinline fn copyAgg48Local(src: *const Copy48) u64 {
    var local: Copy48 = src.*;
    local.a +%= local.f;
    return local.a +% local.c +% local.e;
}

noinline fn mulScaleShiftU32(x: u32) [10]u32 {
    return .{
        x *% 6,  x *% 10, x *% 12, x *% 18, x *% 20,
        x *% 24, x *% 36, x *% 40, x *% 48, x *% 72,
    };
}

noinline fn mulScaleShiftI32(x: i32) [10]i32 {
    return .{
        x *% 6,  x *% 10, x *% 12, x *% 18, x *% 20,
        x *% 24, x *% 36, x *% 40, x *% 48, x *% 72,
    };
}

noinline fn mulScaleShiftU64(x: u64) [10]u64 {
    return .{
        x *% 6,  x *% 10, x *% 12, x *% 18, x *% 20,
        x *% 24, x *% 36, x *% 40, x *% 48, x *% 72,
    };
}

noinline fn mulScaleShiftI64(x: i64) [10]i64 {
    return .{
        x *% 6,  x *% 10, x *% 12, x *% 18, x *% 20,
        x *% 24, x *% 36, x *% 40, x *% 48, x *% 72,
    };
}

noinline fn strideIndexSum12(slice: []const Copy12, idx: usize) u64 {
    const e = slice[idx];
    return @as(u64, e.a) +% @as(u64, e.b) +% @as(u64, e.c);
}

noinline fn strideIndexSum24(slice: []const Copy24, idx: usize) u64 {
    const e = slice[idx];
    return e.a +% e.b +% e.c;
}

noinline fn strideIndexSum48(slice: []const Copy48, idx: usize) u64 {
    const e = slice[idx];
    return e.a +% e.d +% e.f;
}

noinline fn optPtrAndSliceLoop(p0: ?*const u64, p1: ?*const u64, s0: ?[]const u64, s1: ?[]const u64, n: usize) u64 {
    var sum: u64 = 0;
    var i: usize = 0;
    while (i < n) : (i += 1) {
        const mp: ?*const u64 = if ((i & 1) == 0) p0 else p1;
        if (mp != null) {
            sum +%= mp.?.*;
        } else {
            sum +%= 1;
        }
        const ms: ?[]const u64 = if ((i & 1) == 0) s0 else s1;
        if (ms) |s| {
            for (s) |v| sum +%= v;
        } else {
            sum +%= 7;
        }
    }
    return sum;
}

noinline fn pinnedAliasClobberAndSequentialLoops(n: usize) u64 {
    var i: usize = 0;
    var acc: u64 = 0;
    var last_old: u64 = 0;
    while (i < n) {
        const old = i;
        i += 1;
        // `old` is used AFTER `i` is incremented — must NOT alias `i`'s pinned reg!
        acc +%= @as(u64, old) *% 3 +% @as(u64, i);
        last_old = old;
    }
    // Second disjoint loop reusing callee-saved registers while `last_old` stays live!
    var j: usize = 0;
    var xor_acc: u64 = 0x55aa;
    while (j < n) : (j += 1) {
        xor_acc ^= (@as(u64, j) +% 17);
    }
    return acc +% xor_acc +% last_old;
}

noinline fn constMemcpySizes(dst: []u8, src: []const u8) void {
    @memcpy(dst[0..0], src[0..0]);
    @memcpy(dst[0..1], src[0..1]);
    @memcpy(dst[1..3], src[1..3]);
    @memcpy(dst[3..7], src[3..7]);
    @memcpy(dst[7..15], src[7..15]);
    @memcpy(dst[15..27], src[15..27]);
    @memcpy(dst[27..43], src[27..43]);
    @memcpy(dst[43..67], src[43..67]);
    @memcpy(dst[67..99], src[67..99]);
    @memcpy(dst[99..163], src[99..163]);
}

test "Push 2: overlap-safe load+store fusion, mul {3,5,9}*2^k, opt ptr/slice reg fast path, pinned alias/rmw, const memcpy" {
    // 1. Overlap-safe load+store fusion: non-overlapping, self, forward (+8B), backward (-8B)
    {
        var buf: [10]u64 = .{ 0x10, 0x20, 0x30, 0x40, 0x50, 0x60, 0x70, 0x80, 0x90, 0xa0 };

        // 12B forward overlap (+4B) and backward overlap (-4B)
        var b12: [6]u32 = .{ 1, 2, 3, 4, 5, 6 };
        copyOverlap12(&b12, 1, 0);
        try testing.expectEqual([6]u32{ 1, 1, 2, 3, 5, 6 }, b12);
        copyOverlap12(&b12, 0, 2);
        try testing.expectEqual([6]u32{ 2, 3, 5, 3, 5, 6 }, b12);

        // 16B forward (+8B) and backward (-8B)
        copyOverlap16(&buf, 1, 0);
        try testing.expectEqual([4]u64{ 0x10, 0x10, 0x20, 0x40 }, buf[0..4].*);
        copyOverlap16(&buf, 0, 1);
        try testing.expectEqual([4]u64{ 0x10, 0x20, 0x20, 0x40 }, buf[0..4].*);

        // 24B forward (+8B), backward (-8B), and self-copy
        buf = .{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10 };
        copyOverlap24(&buf, 1, 0);
        try testing.expectEqual([5]u64{ 1, 1, 2, 3, 5 }, buf[0..5].*);
        buf = .{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10 };
        copyOverlap24(&buf, 0, 1);
        try testing.expectEqual([5]u64{ 2, 3, 4, 4, 5 }, buf[0..5].*);
        copyAgg24Self(buf[2..5]);
        try testing.expectEqual([5]u64{ 2, 3, 4, 4, 5 }, buf[0..5].*);

        // 32B forward (+8B) and backward (-8B)
        buf = .{ 11, 22, 33, 44, 55, 66, 77, 88, 99, 110 };
        copyOverlap32(&buf, 1, 0);
        try testing.expectEqual([6]u64{ 11, 11, 22, 33, 44, 66 }, buf[0..6].*);
        buf = .{ 11, 22, 33, 44, 55, 66, 77, 88, 99, 110 };
        copyOverlap32(&buf, 0, 1);
        try testing.expectEqual([6]u64{ 22, 33, 44, 55, 55, 66 }, buf[0..6].*);

        // >32B (48B) local alloc copy
        const c48: Copy48 = .{ .a = 10, .b = 20, .c = 30, .d = 40, .e = 50, .f = 60 };
        try testing.expectEqual(@as(u64, 150), copyAgg48Local(&c48));
    }

    // 2. mul by {3, 5, 9} * 2^k on u32, i32, u64, i64 + stride ptr_elem_ptr
    {
        const factors = [_]u64{ 6, 10, 12, 18, 20, 24, 36, 40, 48, 72 };
        for ([_]u32{ 0, 1, 7, 1000, 0x1234_5678, 0xffff_ffff }) |x| {
            const got = mulScaleShiftU32(x);
            for (factors, 0..) |f, k| try testing.expectEqual(x *% @as(u32, @intCast(f)), got[k]);
        }
        for ([_]i32{ 0, 1, -1, -42, 123456, std.math.minInt(i32), std.math.maxInt(i32) }) |x| {
            const got = mulScaleShiftI32(x);
            const w: i64 = x;
            for (factors, 0..) |f, k| try testing.expectEqual(@as(i32, @truncate(w * @as(i64, @intCast(f)))), got[k]);
        }
        for ([_]u64{ 0, 1, 9, 0x0123_4567_89ab_cdef, 0xffff_ffff_ffff_ffff }) |x| {
            const got = mulScaleShiftU64(x);
            for (factors, 0..) |f, k| try testing.expectEqual(x *% f, got[k]);
        }
        for ([_]i64{ 0, 1, -1, -99, 0x0123_4567_89ab, std.math.minInt(i64), std.math.maxInt(i64) }) |x| {
            const got = mulScaleShiftI64(x);
            const w: i128 = x;
            for (factors, 0..) |f, k| try testing.expectEqual(@as(i64, @truncate(w * @as(i128, @intCast(f)))), got[k]);
        }

        const arr12 = [_]Copy12{ .{ .a = 1, .b = 2, .c = 3 }, .{ .a = 10, .b = 20, .c = 30 }, .{ .a = 7, .b = 8, .c = 9 } };
        try testing.expectEqual(@as(u64, 60), strideIndexSum12(&arr12, 1));
        try testing.expectEqual(@as(u64, 24), strideIndexSum12(&arr12, 2));
        const arr24 = [_]Copy24{ .{ .a = 1, .b = 2, .c = 3 }, .{ .a = 100, .b = 200, .c = 300 } };
        try testing.expectEqual(@as(u64, 600), strideIndexSum24(&arr24, 1));
        const arr48 = [_]Copy48{ .{ .a = 1, .b = 2, .c = 3, .d = 4, .e = 5, .f = 6 }, .{ .a = 10, .b = 20, .c = 30, .d = 40, .e = 50, .f = 60 } };
        try testing.expectEqual(@as(u64, 110), strideIndexSum48(&arr48, 1));
    }

    // 3. Optional ptr & optional slice register fast paths
    {
        const v1: u64 = 100;
        const s1 = [_]u64{ 10, 20, 30 };
        try testing.expectEqual(@as(u64, (100 + 60) * 2 + (1 + 7) * 2), optPtrAndSliceLoop(&v1, null, &s1, null, 4));
    }

    // 4. pinned_load_alias clobber & interval-sharing safety + tryFusePinnedRegRmw
    {
        var exp_acc: u64 = 0;
        var exp_last: u64 = 0;
        for (0..25) |i| {
            exp_acc +%= @as(u64, i) *% 3 +% @as(u64, i + 1);
            exp_last = i;
        }
        var exp_xor: u64 = 0x55aa;
        for (0..25) |j| exp_xor ^= (@as(u64, j) +% 17);
        try testing.expectEqual(exp_acc +% exp_xor +% exp_last, pinnedAliasClobberAndSequentialLoops(25));
    }

    // 5. Constant-size inline .memcpy (0..=64 bytes)
    {
        var src: [163]u8 = undefined;
        var dst: [163]u8 = @splat(0);
        for (&src, 0..) |*b, i| b.* = @truncate(i *% 13 +% 5);
        constMemcpySizes(&dst, &src);
        try testing.expectEqualSlices(u8, &src, &dst);
    }
}

// ============================================================================
// Push 3 regression tests:
//   1. Zero-spill widening u64 * u64 -> (lo, hi) (`tryFuseWideU128Mul` / Wyhash.mum)
//   2. `asBytes(&key)` scalar sub-word forwarding (+ negative mutation test)
//   3. Pure-AIR `@Vector(4, T)` associative reduction vectorization
//   4. Indexed SIB `ptr_elem_ptr` / `slice_elem_ptr` / `ptr_add` + `load`/`store` fusion
// ============================================================================

noinline fn wideMulLoHi(a: u64, b: u64) struct { lo: u64, hi: u64 } {
    const x: u128 = @as(u128, a) *% @as(u128, b);
    return .{ .lo = @truncate(x), .hi = @truncate(x >> 64) };
}

noinline fn wideMulHiLo(a: u64, b: u64) struct { lo: u64, hi: u64 } {
    const x: u128 = @as(u128, a) *% @as(u128, b);
    const hi: u64 = @truncate(x >> 64);
    const lo: u64 = @truncate(x);
    return .{ .lo = lo, .hi = hi };
}

noinline fn wideMulHiOnly(a: u64, b: u64) u64 {
    const x: u128 = @as(u128, a) *% @as(u128, b);
    return @truncate(x >> 64);
}

noinline fn wideMulSquareAndKeep(a: u64) u64 {
    const x: u128 = @as(u128, a) *% @as(u128, a);
    const lo: u64 = @truncate(x);
    const hi: u64 = @truncate(x >> 64);
    return (lo ^ hi) +% a;
}

noinline fn wyhashKeyU64(key: u64) u64 {
    return std.hash.Wyhash.hash(0, std.mem.asBytes(&key));
}

noinline fn subwordReadU64(key: u64) u64 {
    const bytes = std.mem.asBytes(&key);
    const lo32 = std.mem.readInt(u32, bytes[0..4], .little);
    const hi32 = std.mem.readInt(u32, bytes[4..8], .little);
    const w0 = std.mem.readInt(u16, bytes[0..2], .little);
    const w1 = std.mem.readInt(u16, bytes[2..4], .little);
    const w2 = std.mem.readInt(u16, bytes[4..6], .little);
    const w3 = std.mem.readInt(u16, bytes[6..8], .little);
    var bsum: u64 = 0;
    inline for (0..8) |i| {
        bsum +%= std.mem.readInt(u8, bytes[i..][0..1], .little);
    }
    return (@as(u64, hi32) << 32) | @as(u64, lo32) ^
        (@as(u64, w0) +% (@as(u64, w1) << 16) +% (@as(u64, w2) << 32) +% (@as(u64, w3) << 48)) ^
        bsum;
}

noinline fn subwordMutateNegative(init_key: u64, patch_byte: u8) u64 {
    var key: u64 = init_key;
    const lo32: u32, const hi32: u32, const b3: u8 = blk: {
        const bytes = std.mem.asBytes(&key);
        bytes[3] = patch_byte;
        break :blk .{
            std.mem.readInt(u32, bytes[0..4], .little),
            std.mem.readInt(u32, bytes[4..8], .little),
            bytes[3],
        };
    };
    return key ^ ((@as(u64, hi32) << 32) | lo32) ^ @as(u64, b3);
}

noinline fn vecRedAddU64(data: []const u64) u64 {
    var s: u64 = 0;
    var i: usize = 0;
    while (i < data.len) : (i += 1) s +%= data[i];
    return s;
}

noinline fn vecRedXorU64(data: []const u64) u64 {
    var s: u64 = 0x1234_5678_9abc_def0;
    var i: usize = 0;
    while (i < data.len) : (i += 1) s ^= data[i];
    return s;
}

noinline fn vecRedOrU32(data: []const u32) u32 {
    var s: u32 = 0;
    var i: usize = 0;
    while (i < data.len) : (i += 1) s |= data[i];
    return s;
}

noinline fn vecRedAndI32(data: []const i32) i32 {
    var s: i32 = -1;
    var i: usize = 0;
    while (i < data.len) : (i += 1) s &= data[i];
    return s;
}

noinline fn vecRedAddI64(data: []const i64) i64 {
    var s: i64 = 0;
    var i: usize = 0;
    while (i < data.len) : (i += 1) s +%= data[i];
    return s;
}

const sib_global_bytes = "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ!@";

noinline fn sibIndexedOps(
    b8: []u8,
    b16: []u16,
    b32: []u32,
    b64: []u64,
    n: usize,
) u64 {
    var acc: u64 = 0;
    var i: usize = 0;
    while (i < n) : (i += 1) {
        const g = sib_global_bytes[i & 63];
        b8[i] = g;
        b16[i] = @as(u16, g) *% 3;
        b32[i] = @as(u32, g) *% 7;
        b64[i] = @as(u64, g) *% 11;
    }
    i = 0;
    while (i < n) : (i += 1) {
        acc +%= @as(u64, b8[i]) +% @as(u64, b16[i]) +% @as(u64, b32[i]) +% b64[i];
    }
    return acc;
}

test "Push 3: wide u128 mul, asBytes sub-word forwarding, SIMD reduction, SIB indexed load/store" {
    // 1. Widening u64 * u64 -> (lo, hi)
    const vals = [_]u64{
        0,
        1,
        2,
        0xffff_ffff,
        0x8000_0000_0000_0000,
        0xdead_beef_cafe_babe,
        std.math.maxInt(u64),
    };
    for (vals) |a| {
        for (vals) |b| {
            const ref: u128 = @as(u128, a) * @as(u128, b);
            const exp_lo: u64 = @truncate(ref);
            const exp_hi: u64 = @truncate(ref >> 64);
            const r1 = wideMulLoHi(a, b);
            const r2 = wideMulHiLo(a, b);
            try testing.expectEqual(exp_lo, r1.lo);
            try testing.expectEqual(exp_hi, r1.hi);
            try testing.expectEqual(exp_lo, r2.lo);
            try testing.expectEqual(exp_hi, r2.hi);
            try testing.expectEqual(exp_hi, wideMulHiOnly(a, b));
        }
        const sq: u128 = @as(u128, a) * @as(u128, a);
        try testing.expectEqual((@as(u64, @truncate(sq)) ^ @as(u64, @truncate(sq >> 64))) +% a, wideMulSquareAndKeep(a));
    }

    // 2. asBytes(&key) sub-word forwarding + Wyhash + negative mutation test
    for (vals) |k| {
        var bytes: [8]u8 = undefined;
        std.mem.writeInt(u64, &bytes, k, .little);
        try testing.expectEqual(std.hash.Wyhash.hash(0, &bytes), wyhashKeyU64(k));

        const lo32 = std.mem.readInt(u32, bytes[0..4], .little);
        const hi32 = std.mem.readInt(u32, bytes[4..8], .little);
        const w0 = std.mem.readInt(u16, bytes[0..2], .little);
        const w1 = std.mem.readInt(u16, bytes[2..4], .little);
        const w2 = std.mem.readInt(u16, bytes[4..6], .little);
        const w3 = std.mem.readInt(u16, bytes[6..8], .little);
        var bsum: u64 = 0;
        for (bytes) |b| bsum +%= b;
        const exp = (@as(u64, hi32) << 32) | @as(u64, lo32) ^
            (@as(u64, w0) +% (@as(u64, w1) << 16) +% (@as(u64, w2) << 32) +% (@as(u64, w3) << 48)) ^
            bsum;
        try testing.expectEqual(exp, subwordReadU64(k));

        var patched = bytes;
        patched[3] = 0xAA;
        const patched_u64 = std.mem.readInt(u64, &patched, .little);
        try testing.expectEqual(patched_u64 ^ patched_u64 ^ 0xAA, subwordMutateNegative(k, 0xAA));
    }

    // 3. Vectorized associative reductions across all edge lengths + unaligned sub-slices
    var u64_buf: [1025]u64 = @splat(0);
    var i64_buf: [1025]i64 = @splat(0);
    var u32_buf: [1025]u32 = @splat(0);
    var i32_buf: [1025]i32 = @splat(0);
    for (0..1025) |i| {
        const v: u64 = @as(u64, i) *% 0x9e37_79b9_7f4a_7c15 +% 13;
        const v32: u32 = @truncate(v);
        u64_buf[i] = v;
        i64_buf[i] = @bitCast(v);
        u32_buf[i] = v32;
        i32_buf[i] = @bitCast(v32 | 0x0f0f_0f0f);
    }
    const lengths = [_]usize{ 0, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 63, 64, 65, 1024 };
    for (lengths) |len| {
        // Test both aligned [0..len] and unaligned [1..len+1]
        for ([2]usize{ 0, 1 }) |off| {
            var exp_add_u64: u64 = 0;
            var exp_xor_u64: u64 = 0x1234_5678_9abc_def0;
            var exp_add_i64: i64 = 0;
            var exp_or_u32: u32 = 0;
            var exp_and_i32: i32 = -1;
            for (0..len) |k| {
                exp_add_u64 +%= u64_buf[off + k];
                exp_xor_u64 ^= u64_buf[off + k];
                exp_add_i64 +%= i64_buf[off + k];
                exp_or_u32 |= u32_buf[off + k];
                exp_and_i32 &= i32_buf[off + k];
            }
            try testing.expectEqual(exp_add_u64, vecRedAddU64(u64_buf[off .. off + len]));
            try testing.expectEqual(exp_xor_u64, vecRedXorU64(u64_buf[off .. off + len]));
            try testing.expectEqual(exp_add_i64, vecRedAddI64(i64_buf[off .. off + len]));
            try testing.expectEqual(exp_or_u32, vecRedOrU32(u32_buf[off .. off + len]));
            try testing.expectEqual(exp_and_i32, vecRedAndI32(i32_buf[off .. off + len]));
        }
    }

    // 4. Indexed SIB load/store fusion
    var s8: [64]u8 = @splat(0);
    var s16: [64]u16 = @splat(0);
    var s32: [64]u32 = @splat(0);
    var s64: [64]u64 = @splat(0);
    var exp_sib: u64 = 0;
    for (0..64) |i| {
        const g: u64 = sib_global_bytes[i];
        exp_sib +%= g +% (g * 3) +% (g * 7) +% (g * 11);
    }
    try testing.expectEqual(exp_sib, sibIndexedOps(&s8, &s16, &s32, &s64, 64));
}

// ============================================================================
// 24. Push 4 Regressions:
//     - Leaf scalar f32/f64 XMM pinning (nested loops, mixed f32/f64 + int, exact bits)
//     - Global-symbol SIB indexed loads/stores (u8/u16/u32/u64)
//     - switch_br 64-bit bitmask test (zero-based, shifted, enum, boundary values)
//     - Large-field (<=64B) SROA + dead aggregate_init DCE + early-exit block flattening
//     - Dominance-scoped general load-to-load CSE + store invalidation
// ============================================================================

noinline fn leafScalarFpPinning(n: usize) struct { d_bits: u64, f_bits: u32 } {
    var x: f64 = 0.0;
    var p: f64 = 1.0;
    var acc_d: f64 = 0.0;
    var acc_f: f32 = 0.5;
    var scale_f: f32 = 0.99;
    var i: usize = 0;
    while (i < n) : (i += 1) {
        const z: f64 = @as(f64, @floatFromInt(i & 15)) * 0.25 + 1.0;
        const p_pred = p + 0.01;
        const k = p_pred / (p_pred + 0.1);
        x = x + k * (z - x);
        p = (1.0 - k) * p_pred;
        acc_d += x;
        var j: usize = 0;
        while (j < 3) : (j += 1) {
            acc_f = acc_f * scale_f + @as(f32, @floatFromInt((i + j) & 7)) * 0.125;
        }
        scale_f = 0.995 - @as(f32, @floatFromInt(i & 3)) * 0.001;
    }
    return .{ .d_bits = @bitCast(acc_d), .f_bits = @bitCast(acc_f) };
}

const sym_sib_u8: [16]u8 = .{ 3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5, 8, 9, 7, 9, 3 };
const sym_sib_u16: [16]u16 = .{ 100, 200, 300, 400, 500, 600, 700, 800, 900, 1000, 1100, 1200, 1300, 1400, 1500, 1600 };
const sym_sib_u32: [16]u32 = .{ 10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 130, 140, 150, 160 };
const sym_sib_u64: [16]u64 = .{ 1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768 };

noinline fn symSibIndexedSum(n: usize, out: []u32) u64 {
    var acc: u64 = 0;
    var i: usize = 0;
    while (i < n) : (i += 1) {
        const idx = i & 15;
        const a: u64 = sym_sib_u8[idx];
        const b: u64 = sym_sib_u16[idx];
        const c: u64 = sym_sib_u32[idx];
        const d: u64 = sym_sib_u64[idx];
        out[idx] = @truncate(a +% b +% c);
        acc +%= a +% b +% c +% d +% out[idx];
    }
    return acc;
}

noinline fn switchBitmaskClassify(c: u8) u32 {
    return switch (c) {
        ' ', '\t', '\n', '\r' => 1,
        100, 115, 130, 163 => 2,
        else => 0,
    };
}

const Push4UnionKey = union(enum) {
    a: struct { bits: u16, flag: bool },
    b: struct { id: u32, flag: bool },
    c: u32,
};

noinline fn hashUnionKeyPush4(k: Push4UnionKey) u64 {
    var h = std.hash.Wyhash.init(0);
    std.hash.autoHash(&h, k);
    return h.final();
}

const LoadCseBox = struct {
    a: u64,
    b: u64,
};

noinline fn loadCseReadAndMutate(box: *LoadCseBox, delta: u64) u64 {
    const x1 = box.a;
    const x2 = box.a; // CSE hit
    box.a = x1 +% delta; // invalidates cached load of box.a!
    const x3 = box.a; // MUST observe updated value
    return x1 +% x2 +% x3 +% box.b;
}

test "Push 4: leaf scalar FP XMM pinning, global-symbol SIB, switch bitmask, Wyhash SROA, load CSE" {
    // 1. Leaf scalar f32/f64 XMM pinning (exact bit parity)
    const fp_res = leafScalarFpPinning(256);
    var ref_x: f64 = 0.0;
    var ref_p: f64 = 1.0;
    var ref_acc_d: f64 = 0.0;
    var ref_acc_f: f32 = 0.5;
    var ref_scale_f: f32 = 0.99;
    for (0..256) |i| {
        const z: f64 = @as(f64, @floatFromInt(i & 15)) * 0.25 + 1.0;
        const p_pred = ref_p + 0.01;
        const k = p_pred / (p_pred + 0.1);
        ref_x = ref_x + k * (z - ref_x);
        ref_p = (1.0 - k) * p_pred;
        ref_acc_d += ref_x;
        for (0..3) |j| {
            ref_acc_f = ref_acc_f * ref_scale_f + @as(f32, @floatFromInt((i + j) & 7)) * 0.125;
        }
        ref_scale_f = 0.995 - @as(f32, @floatFromInt(i & 3)) * 0.001;
    }
    try testing.expectEqual(@as(u64, @bitCast(ref_acc_d)), fp_res.d_bits);
    try testing.expectEqual(@as(u32, @bitCast(ref_acc_f)), fp_res.f_bits);

    // 2. Global-symbol SIB indexed loads & stores
    var exp_sym: u64 = 0;
    for (0..64) |i| {
        const idx = i & 15;
        const a: u64 = sym_sib_u8[idx];
        const b: u64 = sym_sib_u16[idx];
        const c: u64 = sym_sib_u32[idx];
        const d: u64 = sym_sib_u64[idx];
        const m: u32 = @truncate(a +% b +% c);
        exp_sym +%= a +% b +% c +% d +% m;
    }
    var sym_out: [16]u32 = @splat(0);
    try testing.expectEqual(exp_sym, symSibIndexedSum(64, &sym_out));

    // 3. switch_br 64-bit bitmask test across all 256 u8 values
    for (0..256) |v| {
        const c: u8 = @intCast(v);
        const exp: u32 = if (c == ' ' or c == '\t' or c == '\n' or c == '\r')
            1
        else if (c == 100 or c == 115 or c == 130 or c == 163)
            2
        else
            0;
        try testing.expectEqual(exp, switchBitmaskClassify(c));
    }

    // 4. Wyhash SROA + autoHash on tagged union (all 3 arms produce distinct stable hashes)
    const h0 = hashUnionKeyPush4(.{ .a = .{ .bits = 32, .flag = true } });
    const h1 = hashUnionKeyPush4(.{ .b = .{ .id = 42, .flag = false } });
    const h2 = hashUnionKeyPush4(.{ .c = 99 });
    try testing.expect(h0 != h1 and h1 != h2 and h0 != h2);
    try testing.expectEqual(h0, hashUnionKeyPush4(.{ .a = .{ .bits = 32, .flag = true } }));

    // 5. General load-to-load CSE + store invalidation
    var box: LoadCseBox = .{ .a = 10, .b = 7 };
    try testing.expectEqual(@as(u64, 10 + 10 + 15 + 7), loadCseReadAndMutate(&box, 5));
    try testing.expectEqual(@as(u64, 15), box.a);
}

// ============================================================================
// Push 5: Cross-branch MemLoadMap (`ptr_elem_val`/`ptr_elem_ptr`) CSE,
//         Leaf-function caller-saved GPR pinning (`r10`/`r9`/`r8`),
//         `slice_ptr`/`ptr_elem_ptr` CSE, and small-copy `Temp.memcpy`
// ============================================================================

noinline fn crossBranchMemLoadCse(ptr: []u8, idx: usize, flag: bool, mutate: bool) u64 {
    // Load before `if` via `ptr[0]` (`ptr_elem_val`) and `ptr[idx]`.
    const a0: u64 = ptr[0];
    const ai: u64 = ptr[idx];
    var res: u64 = a0 +% ai;
    if (flag) {
        // Positive CSE: both `ptr[0]` and `ptr[idx]` must see the pre-branch values.
        res +%= @as(u64, ptr[0]) *% 3 +% @as(u64, ptr[idx]) *% 5;
    } else {
        res +%= @as(u64, ptr[0]) *% 7 +% @as(u64, ptr[idx]) *% 11;
    }
    // Negative CSE: store inside `if` must invalidate subsequent loads!
    if (mutate) {
        ptr[0] = @truncate(a0 +% 13);
        ptr[idx] = @truncate(ai +% 17);
    }
    res +%= @as(u64, ptr[0]) *% 19 +% @as(u64, ptr[idx]) *% 23;
    return res;
}

noinline fn leafExtraGprPinningStress(n: usize, seed: u64) u64 {
    var v0: u64 = seed ^ 0x1111;
    var v1: u64 = seed +% 0x2222;
    var v2: u64 = seed ^ 0x3333;
    var v3: u64 = seed +% 0x4444;
    var v4: u64 = seed ^ 0x5555;
    var v5: u64 = seed +% 0x6666;
    var v6: u64 = seed ^ 0x7777;
    var v7: u64 = seed +% 0x8888;
    var i: usize = 0;
    while (i < n) : (i += 1) {
        const sh: u6 = @truncate((v0 ^ i) & 31);
        const denom: u64 = (v1 & 0xFF) + 1;
        const q = (v2 +% v3) / denom;
        const prod: u128 = @as(u128, v4 | 1) * @as(u128, v5 | 1);
        const hi: u64 = @truncate(prod >> 64);
        const lo: u64 = @truncate(prod);
        v0 = (v0 +% q) ^ (v6 << sh);
        v1 = (v1 +% lo) ^ (v7 >> sh);
        v2 +%= hi ^ v0;
        v3 = (v3 *% 3) +% (v1 & 0xFFFF);
        v4 ^= v2 +% 7;
        v5 +%= v3 ^ 11;
        v6 = (v6 +% v4) ^ (q << 1);
        v7 = (v7 +% v5) ^ hi;
    }
    return v0 ^ v1 ^ v2 ^ v3 ^ v4 ^ v5 ^ v6 ^ v7;
}

const Push5Rec = struct {
    key: u64,
    val: u64,
    tag: u32,
    flags: u32,
};

noinline fn slicePtrAndPtrElemCseMerge(from: []const Push5Rec, into: []Push5Rec, mid: usize) u64 {
    var ai: usize = 0;
    var bi: usize = mid;
    var di: usize = 0;
    while (ai < mid and bi < from.len) {
        if (from[ai].key <= from[bi].key) {
            into[di] = from[ai];
            ai += 1;
        } else {
            into[di] = from[bi];
            bi += 1;
        }
        di += 1;
    }
    if (ai < mid) {
        @memcpy(into[di..][0 .. mid - ai], from[ai..mid]);
        di += mid - ai;
    }
    if (bi < from.len) {
        @memcpy(into[di..][0 .. from.len - bi], from[bi..]);
        di += from.len - bi;
    }
    var sum: u64 = 0;
    for (into[0..di]) |r| sum +%= r.key ^ r.val ^ r.tag;
    return sum;
}

noinline fn smallCopyUnderRegPressure(src: []const u8, dst: []u8, a: u64, b: u64, c: u64, d: u64, e: u64, f: u64) u64 {
    // 1-byte and 6-byte copies with 6 live GPRs to exercise Temp.memcpy's fast path.
    @memcpy(dst[0..1], src[0..1]);
    @memcpy(dst[1..7], src[1..7]);
    return (a +% b +% c +% d +% e +% f) ^ @as(u64, dst[0]) ^ (@as(u64, dst[6]) << 8);
}

test "Push 5: cross-branch MemLoadMap CSE, leaf GPR pinning, slice_ptr/ptr_elem_ptr CSE, small memcpy" {
    // 1. Cross-branch MemLoadMap CSE (positive & negative invalidation)
    var buf = [_]u8{ 10, 20, 30, 40 };
    const r1 = crossBranchMemLoadCse(&buf, 2, true, false);
    try testing.expectEqual(@as(u64, (10 + 30) + (10 * 3 + 30 * 5) + (10 * 19 + 30 * 23)), r1);
    const r2 = crossBranchMemLoadCse(&buf, 2, false, true);
    try testing.expectEqual(@as(u64, (10 + 30) + (10 * 7 + 30 * 11) + (23 * 19 + 47 * 23)), r2);
    try testing.expectEqual(@as(u8, 23), buf[0]);
    try testing.expectEqual(@as(u8, 47), buf[2]);

    // 2. Leaf extra GPR pinning stress (8 hot vars + div + variable shift + u128 mul)
    const got_leaf = leafExtraGprPinningStress(64, 0x123456789abcdef0);
    // Compute reference via volatile-shielded loop
    var rv0: u64 = 0x123456789abcdef0 ^ 0x1111;
    var rv1: u64 = 0x123456789abcdef0 +% 0x2222;
    var rv2: u64 = 0x123456789abcdef0 ^ 0x3333;
    var rv3: u64 = 0x123456789abcdef0 +% 0x4444;
    var rv4: u64 = 0x123456789abcdef0 ^ 0x5555;
    var rv5: u64 = 0x123456789abcdef0 +% 0x6666;
    var rv6: u64 = 0x123456789abcdef0 ^ 0x7777;
    var rv7: u64 = 0x123456789abcdef0 +% 0x8888;
    for (0..64) |i| {
        const sh: u6 = @truncate((rv0 ^ i) & 31);
        const denom: u64 = (rv1 & 0xFF) + 1;
        const q = (rv2 +% rv3) / denom;
        const prod: u128 = @as(u128, rv4 | 1) * @as(u128, rv5 | 1);
        const hi: u64 = @truncate(prod >> 64);
        const lo: u64 = @truncate(prod);
        rv0 = (rv0 +% q) ^ (rv6 << sh);
        rv1 = (rv1 +% lo) ^ (rv7 >> sh);
        rv2 +%= hi ^ rv0;
        rv3 = (rv3 *% 3) +% (rv1 & 0xFFFF);
        rv4 ^= rv2 +% 7;
        rv5 +%= rv3 ^ 11;
        rv6 = (rv6 +% rv4) ^ (q << 1);
        rv7 = (rv7 +% rv5) ^ hi;
    }
    try testing.expectEqual(rv0 ^ rv1 ^ rv2 ^ rv3 ^ rv4 ^ rv5 ^ rv6 ^ rv7, got_leaf);

    // 3. slice_ptr / ptr_elem_ptr CSE merge
    const src_recs = [_]Push5Rec{
        .{ .key = 2, .val = 20, .tag = 1, .flags = 0 },
        .{ .key = 5, .val = 50, .tag = 2, .flags = 0 },
        .{ .key = 9, .val = 90, .tag = 3, .flags = 0 },
        .{ .key = 1, .val = 10, .tag = 4, .flags = 0 },
        .{ .key = 6, .val = 60, .tag = 5, .flags = 0 },
        .{ .key = 8, .val = 80, .tag = 6, .flags = 0 },
    };
    var dst_recs: [6]Push5Rec = @splat(.{ .key = 0, .val = 0, .tag = 0, .flags = 0 });
    const msum = slicePtrAndPtrElemCseMerge(&src_recs, &dst_recs, 3);
    try testing.expectEqual(@as(u64, 1), dst_recs[0].key);
    try testing.expectEqual(@as(u64, 2), dst_recs[1].key);
    try testing.expectEqual(@as(u64, 5), dst_recs[2].key);
    try testing.expectEqual(@as(u64, 6), dst_recs[3].key);
    try testing.expectEqual(@as(u64, 8), dst_recs[4].key);
    try testing.expectEqual(@as(u64, 9), dst_recs[5].key);
    var exp_msum: u64 = 0;
    for (src_recs) |r| exp_msum +%= r.key ^ r.val ^ r.tag;
    try testing.expectEqual(exp_msum, msum);

    // 4. Small copy under register pressure
    const s_bytes = [_]u8{ 0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77 };
    var d_bytes: [7]u8 = @splat(0);
    const sc = smallCopyUnderRegPressure(&s_bytes, &d_bytes, 1, 2, 3, 4, 5, 6);
    try testing.expectEqual(@as(u64, 21 ^ 0x11 ^ (0x77 << 8)), sc);
    try testing.expectEqualSlices(u8, &s_bytes, &d_bytes);
}

// ============================================================================
// Push 6 regression tests:
// 1. 1B/2B/4B/8B packed-struct `subword_ptr_of` forwarding + mutation safety
// 2. `usize`/`isize` cmp `bit_cast`/`int_cast` stripping + pinned-reg RMW (`xor`+`mul_wrap`, CSE'd alias)
// 3. 1B/2B/4B/8B const-len `.memcpy` lowering + `bool`/`u1`/`enum` `asBytes` forwarding
// ============================================================================

const Push6Meta8 = packed struct {
    fingerprint: u7 = 0,
    used: u1 = 0,
};

const Push6Pack16 = packed struct {
    lo: u5,
    mid: u6,
    hi: u5,
};

const Push6Pack32 = packed struct {
    a: u8,
    b: u8,
    c: u15,
    msb: u1,
};

const Push6Pack64 = packed struct {
    tag: u8,
    payload: u48,
    flags: u7,
    valid: u1,
};

noinline fn push6ProbePacked8(meta: []const Push6Meta8, target_fp: u7) u64 {
    var acc: u64 = 0;
    for (meta, 0..) |m, i| {
        if (@as(u8, @bitCast(m)) == 0) break;
        if (m.used == 1) {
            if (m.fingerprint == target_fp) {
                acc +%= @as(u64, i) *% 17 +% 1;
            } else {
                acc +%= m.fingerprint;
            }
        }
    }
    return acc;
}

noinline fn push6MutatePacked8(initial: Push6Meta8, new_fp: u7) u8 {
    var m = initial;
    const before: u8 = if (m.used == 1) m.fingerprint else 0;
    m.used = 1;
    m.fingerprint = new_fp;
    const after: u8 = if (m.used == 1) m.fingerprint else 0;
    return before ^ after ^ @as(u8, @bitCast(m));
}

noinline fn push6ReadPacked16_32_64(p16: Push6Pack16, p32: Push6Pack32, p64: Push6Pack64) u64 {
    const m16 = p16;
    const m32 = p32;
    const m64 = p64;
    var acc: u64 = 0;
    acc +%= @as(u64, m16.lo) + (@as(u64, m16.mid) << 5) + (@as(u64, m16.hi) << 11);
    acc ^= (@as(u64, m32.a) | (@as(u64, m32.b) << 8) | (@as(u64, m32.c) << 16)) +% (if (m32.msb == 1) @as(u64, 0x8000_0000) else 0);
    acc +%= (@as(u64, m64.tag) ^ m64.payload ^ (@as(u64, m64.flags) << 48)) +% (if (m64.valid == 1) @as(u64, 1) else 0);
    return acc;
}

noinline fn push6Fnv1aIdentScan(src: []const u8) u64 {
    var pos: usize = 0;
    var total: u64 = 0;
    while (pos < src.len) {
        const c0 = src[pos];
        if ((c0 >= 'a' and c0 <= 'z') or (c0 >= 'A' and c0 <= 'Z') or c0 == '_') {
            var h: u32 = 0x811c9dc5;
            while (pos < src.len) {
                const c = src[pos];
                if (!((c >= 'a' and c <= 'z') or (c >= 'A' and c <= 'Z') or (c >= '0' and c <= '9') or c == '_')) break;
                h = (h ^ c) *% 0x01000193;
                pos += 1;
            }
            total +%= h;
        } else {
            pos += 1;
        }
    }
    return total;
}

noinline fn push6SignedIsizeCmp(a: isize, b: isize) u32 {
    var r: u32 = 0;
    if (a < b) r |= 1;
    if (a <= -1) r |= 2;
    if (a >= 0) r |= 4;
    if (b > a) r |= 8;
    return r;
}

noinline fn push6SmallMemcpyUnaligned(
    v8: u8,
    v16: u16,
    v32: u32,
    v64: u64,
    out: *[17]u8,
) void {
    const t_v8 = v8;
    const t_v16 = v16;
    const t_v32 = v32;
    const t_v64 = v64;
    // Unaligned offsets 1, 4, 6, 9 -> covers 1B, 2B, 4B, 8B const-len memcpy!
    @memcpy(out[1..2], std.mem.asBytes(&t_v8));
    @memcpy(out[4..6], std.mem.asBytes(&t_v16));
    @memcpy(out[6..10], std.mem.asBytes(&t_v32));
    @memcpy(out[9..17], std.mem.asBytes(&t_v64));
}

test "Push 6: packed-struct subword promotion, usize/isize cmp fold, pinned FNV RMW, small memcpy" {
    // 1. 1B packed struct probe + mutation safety
    const metas = [_]Push6Meta8{
        .{ .fingerprint = 0x15, .used = 1 },
        .{ .fingerprint = 0x2a, .used = 0 },
        .{ .fingerprint = 0x15, .used = 1 },
        .{ .fingerprint = 0x7f, .used = 1 },
        .{ .fingerprint = 0, .used = 0 }, // sentinel 0 breaks loop
        .{ .fingerprint = 0x15, .used = 1 },
    };
    const expected_probe: u64 = (0 * 17 + 1) + (2 * 17 + 1) + 0x7f;
    try testing.expectEqual(expected_probe, push6ProbePacked8(&metas, 0x15));

    // Mutation of local packed struct must NOT forward stale pre-mutation value
    const mut_got = push6MutatePacked8(.{ .fingerprint = 0x12, .used = 1 }, 0x55);
    const mut_exp: u8 = 0x12 ^ 0x55 ^ (@as(u8, 0x55) | 0x80);
    try testing.expectEqual(mut_exp, mut_got);

    // 2B / 4B / 8B packed structs (both bit-offset and byte-aligned fields)
    const p16: Push6Pack16 = .{ .lo = 19, .mid = 43, .hi = 27 };
    const p32: Push6Pack32 = .{ .a = 0xab, .b = 0xcd, .c = 0x5678, .msb = 1 };
    const p64: Push6Pack64 = .{ .tag = 0x42, .payload = 0x1234_5678_9abc, .flags = 0x5a, .valid = 1 };
    const exp_16_32_64: u64 =
        ((@as(u64, 19) + (@as(u64, 43) << 5) + (@as(u64, 27) << 11)) ^
            ((@as(u64, 0xab) | (@as(u64, 0xcd) << 8) | (@as(u64, 0x5678) << 16)) +% 0x8000_0000)) +%
        ((@as(u64, 0x42) ^ 0x1234_5678_9abc ^ (@as(u64, 0x5a) << 48)) +% 1);
    try testing.expectEqual(exp_16_32_64, push6ReadPacked16_32_64(p16, p32, p64));

    // 2. Pinned FNV-1a RMW + usize cmp fold
    const sample = "const foo_1 = bar2 + _baz;";
    var exp_fnv: u64 = 0;
    const words = [_][]const u8{ "const", "foo_1", "bar2", "_baz" };
    for (words) |w| {
        var h: u32 = 0x811c9dc5;
        for (w) |c| h = (h ^ c) *% 0x01000193;
        exp_fnv +%= h;
    }
    try testing.expectEqual(exp_fnv, push6Fnv1aIdentScan(sample));

    // Signed isize boundary comparisons
    try testing.expectEqual(@as(u32, 1 | 2 | 8), push6SignedIsizeCmp(std.math.minInt(isize), 0));
    try testing.expectEqual(@as(u32, 4), push6SignedIsizeCmp(std.math.maxInt(isize), -1));
    try testing.expectEqual(@as(u32, 1 | 2 | 8), push6SignedIsizeCmp(-5, -1));
    try testing.expectEqual(@as(u32, 4), push6SignedIsizeCmp(0, 0));

    // 3. Small 1B/2B/4B/8B const-len memcpy + u8/u16/u32/u64 asBytes forwarding
    var out: [17]u8 = @splat(0xee);
    push6SmallMemcpyUnaligned(0x22, 0xabcd, 0xdeadbeef, 0x0123456789abcdef, &out);
    try testing.expectEqual(@as(u8, 0xee), out[0]);
    try testing.expectEqual(@as(u8, 0x22), out[1]);
    try testing.expectEqual(@as(u8, 0xee), out[2]);
    try testing.expectEqual(@as(u8, 0xee), out[3]);
    try testing.expectEqual(@as(u16, 0xabcd), std.mem.readInt(u16, out[4..6], .little));
    // Note: out[9..17] overwrote out[9] (MSB of v32) with LSB of v64 (0xef), preserving out[6..9]
    try testing.expectEqual(@as(u8, 0xef), out[6]);
    try testing.expectEqual(@as(u8, 0xbe), out[7]);
    try testing.expectEqual(@as(u8, 0xad), out[8]);
    try testing.expectEqual(@as(u64, 0x0123456789abcdef), std.mem.readInt(u64, out[9..17], .little));
}

// ============================================================================
// Push 7: Cold-growth inlining filter, early-return branch_select + not(%blk),
//         block_exit_calls pinning safety, and bitmask-first switch ordering
// ============================================================================

fn push7ColdAllocHelper(gpa: std.mem.Allocator, list: *std.ArrayList(u64), new_cap: usize) !void {
    if (list.capacity >= new_cap) return;
    try list.ensureTotalCapacity(gpa, new_cap);
}

fn push7FastInsertWithOomFallback(gpa: std.mem.Allocator, list: *std.ArrayList(u64), val: u64) !u64 {
    push7ColdAllocHelper(gpa, list, list.items.len + 1) catch |err| {
        // Cold `catch |err|` (`is_err` branch) fallback: if `val` already exists, succeed!
        for (list.items) |existing| {
            if (existing == val) return existing;
        }
        return err;
    };
    list.appendAssumeCapacity(val);
    return val;
}

noinline fn push7ColdGrowthAndOomRecovery(scratch: []u8, count: usize) !u64 {
    var fba = std.heap.FixedBufferAllocator.init(scratch);
    const alloc = fba.allocator();
    var list: std.ArrayList(u64) = .empty;

    var sum: u64 = 0;
    for (0..count) |i| {
        const v: u64 = @intCast(i *% 3 +% 1);
        sum +%= try push7FastInsertWithOomFallback(alloc, &list, v);
    }

    // Fill until `fba` is naturally exhausted so the next brand-new element hits `error.OutOfMemory`
    // while an existing element succeeds via the `catch |err|` (`is_err`) fallback!
    var extra: u64 = 10_000;
    var hit_oom = false;
    while (extra < 100_000) : (extra += 1) {
        if (push7FastInsertWithOomFallback(alloc, &list, extra)) |_| {} else |err| {
            if (err != error.OutOfMemory) return err;
            hit_oom = true;
            break;
        }
    }
    if (!hit_oom) return error.ExpectedOom;

    const found = try push7FastInsertWithOomFallback(alloc, &list, 4); // i=1 -> 1*3+1=4
    if (found != 4) return error.UnexpectedMissingKey;
    sum +%= found;

    return sum;
}

const Push7Rec = struct {
    primary: u64,
    secondary: u32,
    payload: u32,

    /// Case A: `then` early-returns, `else` falls through.
    fn lessThanCaseA(_: void, a: Push7Rec, b: Push7Rec) bool {
        if (a.primary != b.primary) return a.primary < b.primary;
        return a.secondary < b.secondary;
    }

    /// Case B: `else` early-returns, `then` falls through.
    fn lessThanCaseB(a: Push7Rec, b: Push7Rec) bool {
        if (a.primary == b.primary) {} else return a.primary < b.primary;
        return a.secondary < b.secondary;
    }
};

noinline fn push7TestBranchSelectDirectAndNegated(recs: []const Push7Rec) u64 {
    var score: u64 = 0;
    for (0..recs.len - 1) |i| {
        const a = recs[i];
        const b = recs[i + 1];
        if (Push7Rec.lessThanCaseA({}, a, b)) score +%= 1;
        if (!Push7Rec.lessThanCaseA({}, a, b)) score +%= 10;
        if (Push7Rec.lessThanCaseB(a, b)) score +%= 100;
        if (!Push7Rec.lessThanCaseB(a, b)) score +%= 1000;
    }
    return score;
}

noinline fn push7ExternalClobber(x: u64, y: u64) u64 {
    return (x *% 0x9e3779b97f4a7c15) ^ (y +% 0x517cc1b727220a95);
}

/// Verifies `block_exit_calls` in x86_64 CodeGen:
/// 1. A call inside a block that actually `br`s out MUST still be tracked as crossing a call
///    so live values (`keep_a`, `keep_b`, `keep_c`, `keep_d`) are NOT clobbered!
/// 2. A call inside an early-return/exit path MUST NOT poison subsequent loop paths.
noinline fn push7BlockExitCallsPreservation(n: usize, seed: u64) u64 {
    var keep_a: u64 = seed +% 1;
    var keep_b: u64 = seed +% 2;
    var keep_c: u64 = seed +% 3;
    var keep_d: u64 = seed +% 4;
    var i: usize = 0;
    while (i < n) : (i += 1) {
        const tmp_live = keep_a ^ keep_b +% @as(u64, i);
        // Block where ONE arm calls and breaks out to after the block (call DOES cross into post-block!),
        // and ONE arm returns immediately (call does NOT reach post-block).
        const delta: u64 = blk: {
            if (i == n - 1 and (seed & 0xff) == 0xfe) {
                return push7ExternalClobber(keep_c, keep_d);
            }
            if ((i & 3) == 0) {
                break :blk push7ExternalClobber(keep_a, @as(u64, i));
            }
            break :blk keep_c +% @as(u64, i);
        };
        // `tmp_live` MUST survive `push7ExternalClobber` when `(i & 3) == 0`!
        keep_a +%= tmp_live ^ delta;
        keep_b +%= keep_c +% 7;
        keep_c ^= keep_d +% delta;
        keep_d +%= @as(u64, i) *% 3 +% 1;
    }
    return keep_a +% keep_b +% keep_c +% keep_d;
}

noinline fn push7BitmaskFirstSwitch(c: u8) u8 {
    return switch (c) {
        '/' => 1,
        ' ', '\t', '\n', '\r' => 2,
        '0'...'9' => 3,
        'a', 'e', 'i', 'o', 'u' => 4,
        '_' => 5,
        else => 6,
    };
}

noinline fn push7FloatOrderChain(item: f32) u8 {
    const a: f32 = -33.4;
    if (a == item) {
        return 2;
    } else if (a < item) {
        return 1;
    } else if (a > item) {
        return 0;
    } else {
        return 3;
    }
}

noinline fn push7FloatNotEqChain(item: f64) u8 {
    const a: f64 = 12.5;
    if (a != item) {
        if (a < item) return 10;
        if (a > item) return 20;
        return 30;
    }
    return 40;
}

test "Push 7: cold-growth inlining/OOM, early-return branch_select, block_exit_calls, bitmask-first switch, Emit float jcc" {
    // 1. Cold-growth inlining filter + `catch |err|` (`is_err`) OOM recovery path
    var scratch: [4096]u8 = @splat(0);
    const growth_sum = try push7ColdGrowthAndOomRecovery(&scratch, 200);
    // Sum of (i*3 + 1) for i in 0..200 = 3*(200*199/2) + 200 = 59900, plus found=4 -> 59904
    try testing.expectEqual(@as(u64, 59904), growth_sum);

    // 2. Early-return `branch_select` + `not(%blk)` (Case A, Case B, direct, negated, and std.mem.sort)
    var recs = [_]Push7Rec{
        .{ .primary = 10, .secondary = 5, .payload = 1 },
        .{ .primary = 10, .secondary = 2, .payload = 2 },
        .{ .primary = 5, .secondary = 9, .payload = 3 },
        .{ .primary = 20, .secondary = 1, .payload = 4 },
        .{ .primary = 10, .secondary = 2, .payload = 5 },
    };
    // Pairs: (10,5)vs(10,2)=false, (10,2)vs(5,9)=false, (5,9)vs(20,1)=true, (20,1)vs(10,2)=false -> 1 true, 3 false
    try testing.expectEqual(@as(u64, 1 * (1 + 100) + 3 * (10 + 1000)), push7TestBranchSelectDirectAndNegated(&recs));

    std.mem.sort(Push7Rec, &recs, {}, Push7Rec.lessThanCaseA);
    try testing.expectEqual(@as(u64, 5), recs[0].primary);
    try testing.expectEqual(@as(u64, 10), recs[1].primary);
    try testing.expectEqual(@as(u32, 2), recs[1].secondary);
    try testing.expectEqual(@as(u64, 10), recs[2].primary);
    try testing.expectEqual(@as(u32, 2), recs[2].secondary);
    try testing.expectEqual(@as(u64, 10), recs[3].primary);
    try testing.expectEqual(@as(u32, 5), recs[3].secondary);
    try testing.expectEqual(@as(u64, 20), recs[4].primary);

    // 3. `block_exit_calls` register preservation across actual block-exit calls
    const got_calls = push7BlockExitCallsPreservation(20, 42);
    // Compute exact reference in comptime/simple loop
    var ra: u64 = 43;
    var rb: u64 = 44;
    var rc: u64 = 45;
    var rd: u64 = 46;
    for (0..20) |i| {
        const tl = ra ^ rb +% @as(u64, i);
        const d: u64 = if ((i & 3) == 0)
            ((ra *% 0x9e3779b97f4a7c15) ^ (@as(u64, i) +% 0x517cc1b727220a95))
        else
            rc +% @as(u64, i);
        ra +%= tl ^ d;
        rb +%= rc +% 7;
        rc ^= rd +% d;
        rd +%= @as(u64, i) *% 3 +% 1;
    }
    try testing.expectEqual(ra +% rb +% rc +% rd, got_calls);

    // 4. Exhaustive bitmask-first switch over all 256 byte values
    for (0..256) |v| {
        const c: u8 = @intCast(v);
        const expected: u8 = if (c == '/')
            1
        else if (c == ' ' or c == '\t' or c == '\n' or c == '\r')
            2
        else if (c >= '0' and c <= '9')
            3
        else if (c == 'a' or c == 'e' or c == 'i' or c == 'o' or c == 'u')
            4
        else if (c == '_')
            5
        else
            6;
        try testing.expectEqual(expected, push7BitmaskFirstSwitch(c));
    }

    // 5. Emit.zig float pseudo_j_nz_or_p_inst / pseudo_j_z_and_np_inst + after_uncond_jmp regression
    try testing.expectEqual(@as(u8, 0), push7FloatOrderChain(-54.2));
    try testing.expectEqual(@as(u8, 2), push7FloatOrderChain(-33.4));
    try testing.expectEqual(@as(u8, 1), push7FloatOrderChain(-26.7));
    try testing.expectEqual(@as(u8, 3), push7FloatOrderChain(std.math.nan(f32)));

    try testing.expectEqual(@as(u8, 20), push7FloatNotEqChain(5.0));
    try testing.expectEqual(@as(u8, 40), push7FloatNotEqChain(12.5));
    try testing.expectEqual(@as(u8, 10), push7FloatNotEqChain(25.0));
    try testing.expectEqual(@as(u8, 30), push7FloatNotEqChain(std.math.nan(f64)));

    const F32Cmp = struct {
        fn cmp(ctx: f32, item: f32) std.math.Order {
            return std.math.order(ctx, item);
        }
    };
    const f32_sorted = [_]f32{ -54.2, -26.7, 0.0, 56.55, 100.1, 322.0 };
    try testing.expectEqual(@as(usize, 1), std.sort.upperBound(f32, &f32_sorted, @as(f32, -33.4), F32Cmp.cmp));
    try testing.expectEqual(@as(usize, 3), std.sort.upperBound(f32, &f32_sorted, @as(f32, 0.0), F32Cmp.cmp));
    try testing.expectEqual(@as(usize, 6), std.sort.upperBound(f32, &f32_sorted, @as(f32, 500.0), F32Cmp.cmp));
}

// ============================================================================
// Stage3 regression test: jump-table switch else-path register spill
// ============================================================================

const DenseEnum30 = enum(u5) {
    e0,
    e1,
    e2,
    e3,
    e4,
    e5,
    e6,
    e7,
    e8,
    e9,
    e10,
    e11,
    e12,
    e13,
    e14,
    e15,
    e16,
    e17,
    e18,
    e19,
    e20,
    e21,
    e22,
    e23,
    e24,
    e25,
    e26,
    e27,
    e28,
    e29,

    fn hasA(id: DenseEnum30) bool {
        return switch (id) {
            .e0, .e1, .e2, .e3, .e4, .e7, .e10, .e12, .e16, .e19 => false,
            else => true,
        };
    }

    fn hasB(id: DenseEnum30) bool {
        return switch (id) {
            .e0, .e1, .e2, .e3, .e4, .e5, .e7, .e8, .e10, .e12, .e16, .e19 => false,
            else => true,
        };
    }

    fn hasC(id: DenseEnum30) bool {
        return switch (id) {
            .e10, .e11, .e12, .e13, .e22, .e23, .e24, .e25 => false,
            else => true,
        };
    }

    fn bucket(id: DenseEnum30) u8 {
        return switch (id) {
            .e10, .e11, .e12, .e13, .e22, .e23, .e24, .e25 => 1,
            .e14, .e15, .e26, .e27, .e28, .e29 => 2,
            else => 0,
        };
    }
};

noinline fn jumpTableElseSpillPressure(
    raw: u8,
    a: u64,
    b: u64,
    c: u64,
    d: u64,
    e: u64,
    f: u64,
    g: u64,
    h: u64,
) u64 {
    const id: DenseEnum30 = @fromBackingInt(@as(u5, @truncate(raw)));
    const p1 = a +% b +% c;
    const p2 = d +% e +% f;
    const p3 = g ^ h ^ p1;
    const fa: u64 = if (id.hasA()) 1 else 0;
    const fb: u64 = if (id.hasB()) 2 else 0;
    const fc: u64 = if (id.hasC()) 4 else 0;
    const bkt: u64 = id.bucket();
    const raw_back: u64 = @backingInt(id);
    return (fa | fb | fc) *% 1000 +% bkt *% 100 +% raw_back +% (p1 ^ p2 ^ p3);
}

test "Stage3 regression: jump-table else-path register spill" {
    // Back-to-back jump-table switches with live `enum(u5)` condition across `else`
    // under high register pressure (exact `AstGen.setDeclaration` `Flags.Id` pattern).
    const p1: u64 = 11 +% 22 +% 33;
    const p2: u64 = 44 +% 55 +% 66;
    const p3: u64 = 77 ^ 88 ^ p1;
    for (0..30) |i| {
        const id: DenseEnum30 = @fromBackingInt(@as(u5, @intCast(i)));
        const fa: u64 = if (id.hasA()) 1 else 0;
        const fb: u64 = if (id.hasB()) 2 else 0;
        const fc: u64 = if (id.hasC()) 4 else 0;
        const bkt: u64 = id.bucket();
        const expected = (fa | fb | fc) *% 1000 +% bkt *% 100 +% @as(u64, i) +% (p1 ^ p2 ^ p3);
        try testing.expectEqual(expected, jumpTableElseSpillPressure(@intCast(i), 11, 22, 33, 44, 55, 66, 77, 88));
    }
}

// ============================================================================
// LLVM InstCombine ports: bit-repack identity, rotate fusion, assoc-const fold
// ============================================================================

noinline fn instCombineRepackIdentityU64(x: u64) u64 {
    const lo: u32 = @truncate(x);
    const hi: u32 = @truncate(x >> 32);
    return (@as(u64, hi) << 32) | @as(u64, lo);
}

noinline fn instCombineRepackIdentityMaskU64(x: u64) u64 {
    return ((x >> 17) << 17) | (x & ((@as(u64, 1) << 17) - 1));
}

noinline fn instCombineRepackSwap32U64(x: u64) u64 {
    const lo: u32 = @truncate(x);
    const hi: u32 = @truncate(x >> 32);
    return (@as(u64, lo) << 32) | @as(u64, hi);
}

noinline fn instCombineRotateU64(x: u64) u64 {
    const r1 = (x << 13) | (x >> 51);
    const r2 = (r1 >> 29) | (r1 << 35);
    return r2;
}

noinline fn instCombineRotateU32(x: u32) u32 {
    const r1 = (x << 7) | (x >> 25);
    const r2 = (r1 >> 16) | (r1 << 16);
    return r2;
}

noinline fn instCombineNonRotateNegative(x: u64) u64 {
    // S1 + S2 != 64: MUST NOT fold to rotate or identity!
    const a = (x << 13) | (x >> 50);
    // K + M < 64 (16 + 32 = 48 < 64): MUST NOT drop trunc(u32)!
    const b: u64 = @as(u32, @truncate(x >> 16));
    // S + M < 64 (16 + 32 = 48 < 64): MUST NOT drop trunc(u32)!
    const c: u64 = @as(u64, @as(u32, @truncate(x))) << 16;
    return a ^ b ^ c;
}

noinline fn instCombineAssocConstFold(x: u64, y: u32) u64 {
    const a = (x ^ 0xa0761d6478bd642f) ^ 8;
    const b = (a & 0xffffffff_00ff00ff) & 0x0f0f0f0f_ffff00ff;
    const c = (b | 0x00000000_12340000) | 0x00000000_00005678;
    const d = (c +% 100) +% 250;
    const e = ((y ^ 0x12345678) ^ 0x87654321) +% 7;
    return d +% e;
}

noinline fn instCombineWyhashU64(k: u64) u64 {
    return std.hash.Wyhash.hash(0, std.mem.asBytes(&k));
}

test "LLVM InstCombine ports: bit-repack identity, rotate fusion, assoc-const fold" {
    const samples = [_]u64{
        0,
        1,
        0xffffffff,
        0xffffffff_00000000,
        0x01234567_89abcdef,
        0xfedcba98_76543210,
        0x80000000_00000001,
        std.math.maxInt(u64),
    };
    for (samples) |x| {
        try testing.expectEqual(x, instCombineRepackIdentityU64(x));
        try testing.expectEqual(x, instCombineRepackIdentityMaskU64(x));
        try testing.expectEqual(std.math.rotr(u64, x, 32), instCombineRepackSwap32U64(x));

        const exp_r64 = std.math.rotr(u64, std.math.rotl(u64, x, 13), 29);
        try testing.expectEqual(exp_r64, instCombineRotateU64(x));

        const x32: u32 = @truncate(x);
        const exp_r32 = std.math.rotr(u32, std.math.rotl(u32, x32, 7), 16);
        try testing.expectEqual(exp_r32, instCombineRotateU32(x32));

        const exp_neg = ((x << 13) | (x >> 50)) ^ @as(u64, @as(u32, @truncate(x >> 16))) ^ (@as(u64, @as(u32, @truncate(x))) << 16);
        try testing.expectEqual(exp_neg, instCombineNonRotateNegative(x));

        const ea = (x ^ 0xa0761d6478bd642f) ^ 8;
        const eb = (ea & 0xffffffff_00ff00ff) & 0x0f0f0f0f_ffff00ff;
        const ec = (eb | 0x00000000_12340000) | 0x00000000_00005678;
        const ed = (ec +% 100) +% 250;
        const ee = ((x32 ^ 0x12345678) ^ 0x87654321) +% 7;
        try testing.expectEqual(ed +% ee, instCombineAssocConstFold(x, x32));
    }
    // Verify Wyhash on u64 matches comptime golden values
    const exp_h0 = comptime std.hash.Wyhash.hash(0, std.mem.asBytes(&@as(u64, 0)));
    const exp_h1 = comptime std.hash.Wyhash.hash(0, std.mem.asBytes(&@as(u64, 0x01234567_89abcdef)));
    try testing.expectEqual(exp_h0, instCombineWyhashU64(0));
    try testing.expectEqual(exp_h1, instCombineWyhashU64(0x01234567_89abcdef));
}

// ============================================================================
// 42. LLVM ConstantRange / CVP (Value-Range Propagation across Block/Switch Joins)
// ============================================================================

const CvpUnionKey = union(enum(u8)) {
    int_type: struct { bits: u16, signed: bool },
    ptr_type: struct { child: u32, is_const: bool },
    int_val: u32,
    struct_type: u32,
};

noinline fn cvpSwitchRangeFold(tag: u8) u64 {
    var len: usize = 0;
    switch (tag & 3) {
        0 => len = 4,
        1 => len = 6,
        2 => len = 5,
        else => len = 5,
    }
    var acc: u64 = 0;
    // Guaranteed true/false via [4, 6]
    if (len <= 16) acc += 1;
    if (len >= 4) acc += 2;
    if (len < 4) acc += 100;
    if (len > 16) acc += 200;
    if (len == 3) acc += 400;
    if (len != 7) acc += 4;
    // Boundary/interior checks that MUST NOT fold away
    if (len == 4) acc += 8;
    if (len == 5) acc += 16;
    if (len == 6) acc += 32;
    if (len < 5) acc += 64;
    if (len <= 5) acc += 128;
    if (len > 5) acc += 256;
    return acc;
}

noinline fn cvpSignedMustNotUseUnsignedRange(flag: bool) u64 {
    var x: i32 = 0;
    if (flag) {
        x = -1;
    } else {
        x = 5;
    }
    var acc: u64 = 0;
    if (x < 0) acc += 1;
    if (x >= 0) acc += 2;
    if (x > 3) acc += 4;
    if (x < 10) acc += 8;
    return acc;
}

noinline fn cvpLoopMustInvalidateRange(n: usize) u64 {
    var len: usize = 4;
    var i: usize = 0;
    while (i < n) : (i += 1) {
        len += 5;
    }
    var acc: u64 = 0;
    if (len <= 16) acc += 1;
    if (len > 16) acc += 2;
    return acc;
}

noinline fn cvpEarlyExitBlockJoin(a: u8, b: u8) u64 {
    var len: usize = 4;
    blk: {
        if (a == 0) {
            len = 25;
            break :blk;
        }
        if (b == 0) {
            len = 5;
        } else {
            len = 6;
        }
    }
    var acc: u64 = 0;
    // Range MUST be [5, 25], so `len <= 16` MUST NOT fold to true!
    if (len <= 16) acc += 1;
    if (len >= 5) acc += 2;
    if (len > 25) acc += 100;
    return acc;
}

noinline fn cvpAutoHashUnion(key: CvpUnionKey) u64 {
    var hasher = std.hash.Wyhash.init(0);
    std.hash.autoHash(&hasher, key);
    return hasher.final();
}

test "LLVM ConstantRange / CVP: switch joins, signed safety, loop invalidation, autoHash union" {
    // tag 0 -> len=4: 1+2+4 + 8 + 64 + 128 = 207
    try testing.expectEqual(@as(u64, 207), cvpSwitchRangeFold(0));
    // tag 1 -> len=6: 1+2+4 + 32 + 256 = 295
    try testing.expectEqual(@as(u64, 295), cvpSwitchRangeFold(1));
    // tag 2,3 -> len=5: 1+2+4 + 16 + 128 = 151
    try testing.expectEqual(@as(u64, 151), cvpSwitchRangeFold(2));
    try testing.expectEqual(@as(u64, 151), cvpSwitchRangeFold(3));

    // Signed safety: -1 < 0 and < 10 -> 1 + 8 = 9; 5 >= 0, > 3, < 10 -> 2 + 4 + 8 = 14
    try testing.expectEqual(@as(u64, 9), cvpSignedMustNotUseUnsignedRange(true));
    try testing.expectEqual(@as(u64, 14), cvpSignedMustNotUseUnsignedRange(false));

    // Loop invalidation: n=0 -> len=4 (<=16 -> 1); n=5 -> len=29 (>16 -> 2)
    try testing.expectEqual(@as(u64, 1), cvpLoopMustInvalidateRange(0));
    try testing.expectEqual(@as(u64, 2), cvpLoopMustInvalidateRange(5));

    // Early exit block join: a==0 -> len=25 (2); a!=0,b==0 -> len=5 (3); a!=0,b!=0 -> len=6 (3)
    try testing.expectEqual(@as(u64, 2), cvpEarlyExitBlockJoin(0, 0));
    try testing.expectEqual(@as(u64, 3), cvpEarlyExitBlockJoin(1, 0));
    try testing.expectEqual(@as(u64, 3), cvpEarlyExitBlockJoin(1, 1));

    // Wyhash autoHash on tagged union (exact match with comptime reference)
    const keys = [_]CvpUnionKey{
        .{ .int_type = .{ .bits = 32, .signed = true } },
        .{ .int_type = .{ .bits = 8, .signed = false } },
        .{ .ptr_type = .{ .child = 42, .is_const = true } },
        .{ .int_val = 0xdeadbeef },
        .{ .struct_type = 999 },
    };
    inline for (keys) |k| {
        const expected = comptime blk: {
            var h = std.hash.Wyhash.init(0);
            std.hash.autoHash(&h, k);
            break :blk h.final();
        };
        try testing.expectEqual(expected, cvpAutoHashUnion(k));
    }
}

// ============================================================================
// 43. LLVM EarlyCSE: Read-Only Loop Mem-Load Preservation, Pure Cond-Load CSE,
//     and Packed-Struct Field Forwarding from Cached Whole-Struct Load
// ============================================================================

const EarlyCseHeader = struct {
    values: usize,
    keys: usize,
    capacity: u32,
};

const EarlyCseMeta = packed struct(u8) {
    fingerprint: u7 = 0,
    used: u1 = 0,

    fn isUsed(self: EarlyCseMeta) bool {
        return self.used == 1;
    }

    fn isFree(self: EarlyCseMeta) bool {
        return @as(u8, @bitCast(self)) == 0;
    }
};

const EarlyCseMap = struct {
    hdr: ?*EarlyCseHeader,
    meta: []const EarlyCseMeta,

    fn capacity(self: EarlyCseMap) u32 {
        if (self.hdr == null) return 0;
        return self.hdr.?.capacity;
    }
};

noinline fn earlyCseCondLoadAndReadOnlyLoop(map: EarlyCseMap, n: usize, needle_fp: u7) u64 {
    const c1 = map.capacity();
    if (c1 == 0) return 0;
    // Duplicate capacity() before loop
    var acc: u64 = map.capacity();
    var i: usize = 0;
    // Read-only loop (only mutates local `i`, `acc`)
    while (i < n) : (i += 1) {
        // Duplicate capacity() inside read-only loop
        if (i == map.capacity()) break;
        const m_ptr = &map.meta[i];
        // Whole packed-struct load followed by packed field load (.fingerprint)
        if (m_ptr.*.isUsed() and m_ptr.fingerprint == needle_fp) {
            acc += @as(u64, m_ptr.fingerprint) + 10;
        } else if (m_ptr.*.isFree()) {
            acc += 1;
        }
    }
    // Duplicate capacity() after read-only loop
    acc += map.capacity();
    return acc;
}

noinline fn earlyCseCondLoadInvalidatedByStore(hdr: *EarlyCseHeader, meta: []const EarlyCseMeta) u64 {
    const map: EarlyCseMap = .{ .hdr = hdr, .meta = meta };
    const before = map.capacity();
    map.hdr.?.capacity = before + 17;
    const after = map.capacity();
    return @as(u64, before) * 1000 + @as(u64, after);
}

noinline fn earlyCseMutatingLoopMustInvalidate(hdr: *EarlyCseHeader, n: usize) u64 {
    const before = hdr.capacity;
    var i: usize = 0;
    var sum: u64 = before;
    while (i < n) : (i += 1) {
        hdr.capacity += 1;
        sum += hdr.capacity;
    }
    sum += hdr.capacity;
    return sum;
}

noinline fn earlyCsePackedFieldMutation(m: *EarlyCseMeta) u64 {
    const was_used = m.*.isUsed();
    const fp1 = m.fingerprint;
    m.* = .{ .fingerprint = fp1 ^ 0x55, .used = 1 };
    const is_used_now = m.*.isUsed();
    const fp2 = m.fingerprint;
    return (@as(u64, @intFromBool(was_used)) << 16) | (@as(u64, fp1) << 8) | (@as(u64, @intFromBool(is_used_now)) << 7) | @as(u64, fp2);
}

test "LLVM EarlyCSE: read-only loop mem_loads, pure cond-load CSE, packed-struct field forwarding" {
    var hdr: EarlyCseHeader = .{ .values = 0, .keys = 0, .capacity = 8 };
    var metas = [_]EarlyCseMeta{
        .{ .fingerprint = 0, .used = 0 }, // free -> +1
        .{ .fingerprint = 0x2a, .used = 1 }, // used + match -> +42+10 = +52
        .{ .fingerprint = 0x7f, .used = 1 }, // used + no match -> +0
        .{ .fingerprint = 0x2a, .used = 0 }, // tombstone (not used, not free) -> +0
        .{ .fingerprint = 0x2a, .used = 1 }, // used + match -> +52
        .{ .fingerprint = 0, .used = 0 }, // free -> +1
        .{ .fingerprint = 0x55, .used = 1 }, // used + no match -> +0
        .{ .fingerprint = 0x2a, .used = 1 }, // used + match -> +52
    };
    const map: EarlyCseMap = .{ .hdr = &hdr, .meta = &metas };
    // acc = cap(8) + (1 + 52 + 0 + 0 + 52 + 1 + 0 + 52) + cap(8) = 16 + 158 = 174
    try testing.expectEqual(@as(u64, 174), earlyCseCondLoadAndReadOnlyLoop(map, 8, 0x2a));
    // Null header must return 0 safely without dereferencing
    const null_map: EarlyCseMap = .{ .hdr = null, .meta = &metas };
    try testing.expectEqual(@as(u64, 0), earlyCseCondLoadAndReadOnlyLoop(null_map, 8, 0x2a));

    // Store MUST invalidate cond_load cache
    var hdr2: EarlyCseHeader = .{ .values = 0, .keys = 0, .capacity = 16 };
    try testing.expectEqual(@as(u64, 16 * 1000 + 33), earlyCseCondLoadInvalidatedByStore(&hdr2, &metas));

    // Mutating loop MUST invalidate mem_loads (start=10: +11+12+13 + final 13 = 10+36+13 = 59)
    var hdr3: EarlyCseHeader = .{ .values = 0, .keys = 0, .capacity = 10 };
    try testing.expectEqual(@as(u64, 59), earlyCseMutatingLoopMustInvalidate(&hdr3, 3));

    // Packed struct mutation MUST invalidate cached whole-struct load
    var m: EarlyCseMeta = .{ .fingerprint = 0x13, .used = 0 };
    const exp_m: u64 = (0 << 16) | (@as(u64, 0x13) << 8) | (1 << 7) | (@as(u64, 0x13 ^ 0x55));
    try testing.expectEqual(exp_m, earlyCsePackedFieldMutation(&m));
}

// ============================================================================
// 44. LLVM LICM (Dereferenceable Stack Load + Pure Block Hoist),
//     Read-Only Array Copy Elimination, and Store-to-Load + (a|C1)&C2 Fold
// ============================================================================

const LicmBlockHolder = struct {
    buf: []const u32,
    cap: usize,

    fn slice(self: *const LicmBlockHolder) []const u32 {
        if (self.cap == 0) return &.{};
        return self.buf;
    }
};

noinline fn licmStackLoadPureBlockAndArrayCopy(data: []const u32, reps: usize) u64 {
    var holder: LicmBlockHolder = .{
        .buf = data,
        .cap = data.len,
    };
    var indices: [32]u32 = undefined;
    for (0..32) |i| {
        indices[i] = @intCast(i % data.len);
    }
    var sum: u64 = 0;
    for (0..reps) |_| {
        // Read-only by-value array iteration (must NOT copy 128 bytes per iter!)
        for (indices) |idx| {
            const s = holder.slice();
            sum +%= s[idx];
        }
    }
    return sum;
}

noinline fn arrayCopyMutatedDuringLoopMustKeepCopy(seed: u32) u64 {
    var arr: [32]u32 = undefined;
    for (0..32) |i| arr[i] = seed +% @as(u32, @intCast(i));
    var sum: u64 = 0;
    // `arr` is iterated BY VALUE and mutated inside the loop: MUST read snapshot values!
    for (arr, 0..) |v, i| {
        sum +%= v;
        if (i + 1 < 32) arr[i + 1] = 999999;
    }
    return sum;
}

noinline fn packedFillStoreForwardAndDse(m: *EarlyCseMeta, fp: u7) u8 {
    m.used = 1;
    m.fingerprint = fp;
    return @bitCast(m.*);
}

noinline fn storeForwardInterveningReadMustKeepFirstStore(buf: []u8, wi: usize, ri: usize, v1: u8, v2: u8) u16 {
    buf[wi] = v1;
    const mid = buf[ri]; // May alias `buf[wi]`! MUST NOT DSE `buf[wi] = v1`!
    buf[wi] = v2;
    return (@as(u16, mid) << 8) | @as(u16, buf[wi]);
}

test "LLVM LICM stack-load/pure-block hoist, read-only array copy elim, store-to-load DSE" {
    const data = [_]u32{ 10, 20, 30, 40, 50, 60, 70, 80 };
    // 32 indices cycle 0..7 four times: sum(10..80) = 360 * 4 = 1440 per rep; * 3 = 4320
    try testing.expectEqual(@as(u64, 4320), licmStackLoadPureBlockAndArrayCopy(&data, 3));
    // 0 reps must NOT fault even if holder.cap == 0 or loop never executes
    try testing.expectEqual(@as(u64, 0), licmStackLoadPureBlockAndArrayCopy(&data, 0));

    // Mutating source array during by-value `for (arr)` MUST observe original snapshot!
    // sum(100 + i for i in 0..32) = 32*100 + 31*32/2 = 3200 + 496 = 3696
    try testing.expectEqual(@as(u64, 3696), arrayCopyMutatedDuringLoopMustKeepCopy(100));

    // Packed struct fill: `m.used = 1; m.fingerprint = fp` -> `0x80 | fp`
    var meta: EarlyCseMeta = .{ .fingerprint = 0x55, .used = 0 };
    try testing.expectEqual(@as(u8, 0x80 | 0x2a), packedFillStoreForwardAndDse(&meta, 0x2a));
    try testing.expectEqual(@as(u8, 0x80 | 0x00), packedFillStoreForwardAndDse(&meta, 0x00));
    try testing.expectEqual(@as(u8, 0x80 | 0x7f), packedFillStoreForwardAndDse(&meta, 0x7f));

    // Aliasing read between two stores MUST keep first store!
    var buf = [_]u8{ 0, 0 };
    try testing.expectEqual(@as(u16, (0x12 << 8) | 0x34), storeForwardInterveningReadMustKeepFirstStore(&buf, 0, 0, 0x12, 0x34));
}

// ============================================================================
// 45. x86_64 Caller-Saved Interval Pinning (r10/r9/r8) in Non-Leaf Functions
// ============================================================================

noinline fn clobberSixArgs(a: u64, b: u64, c: u64, d: u64, e: u64, f: u64) u64 {
    // 6-arg function exercises rdi/rsi/rdx/rcx/r8/r9 and mixes them so r8/r9/r10 are clobbered.
    var x = a ^ (b *% 0x9e3779b97f4a7c15);
    var y = c +% (d *% 0xbf58476d1ce4e5b9);
    var z = e ^ (f *% 0x94d049bb133111eb);
    var k: usize = 0;
    while (k < 4) : (k += 1) {
        x = (x ^ y) *% 3 +% z;
        y = (y ^ z) *% 5 +% x;
        z = (z ^ x) *% 7 +% y;
    }
    return x ^ y ^ z;
}

const BigRet9 = struct { v: [9]u64 };

noinline fn makeBigRet9(seed: u64) BigRet9 {
    var out: BigRet9 = .{ .v = @splat(0) };
    for (0..9) |i| {
        out.v[i] = seed +% @as(u64, @intCast(i)) *% 17;
    }
    return out;
}

noinline fn nonLeafCallerSavedPinStress(data: []const u64, trigger: usize) u64 {
    // Outer variables cross `clobberSixArgs` (must stay callee-saved!)
    var outer_sum: u64 = 0;
    var outer_xor: u64 = 0x12345678;
    var outer_mul: u64 = 1;
    var i: usize = 0;
    while (i < data.len) : (i += 1) {
        // Call-free inner loop with 7 live values -> can pin in r10/r9/r8 + callee-saved!
        var a: u64 = data[i] +% 1;
        var b: u64 = data[i] ^ 0x55aa;
        var c: u64 = data[i] *% 3;
        var d: u64 = outer_sum +% 7;
        var e: u64 = outer_xor +% 11;
        var j: usize = 0;
        while (j < 8) : (j += 1) {
            const t = a +% b;
            a = b ^ c;
            b = c +% d;
            c = d ^ e;
            d = e +% t;
            e = t ^ (@as(u64, @intCast(j)) *% 13);
        }
        outer_sum +%= a +% b;
        outer_xor ^= c +% d;
        outer_mul = outer_mul *% 31 +% e;

        if (i == trigger) {
            // 6-arg call uses r8/r9 as args and clobbers r8/r9/r10!
            outer_sum +%= clobberSixArgs(outer_sum, outer_xor, outer_mul, a, b, c);
        }
    }

    // Second sequential call-free loop AFTER the call -> reuses caller-saved pinned regs!
    var p: u64 = outer_sum;
    var q: u64 = outer_xor;
    var r: u64 = outer_mul;
    var s: u64 = 0xdeadbeef;
    var k: usize = 0;
    while (k < data.len) : (k += 1) {
        const v = data[k];
        p = (p +% v) ^ q;
        q = (q +% r) ^ s;
        r = (r +% s) ^ p;
        s = (s +% p) ^ v;
    }
    return p ^ q ^ r ^ s;
}

noinline fn nonLeafIndirectRetWithCall(data: []const u64, seed: u64) BigRet9 {
    // Indirect return pointer (`ret_ptr`) MUST survive `clobberSixArgs` AND `makeBigRet9`!
    var base = makeBigRet9(seed);
    var acc: u64 = 0;
    var i: usize = 0;
    while (i < data.len) : (i += 1) {
        acc +%= data[i] *% (@as(u64, @intCast(i)) +% 1);
    }
    const mixed = clobberSixArgs(acc, seed, base.v[0], base.v[1], base.v[2], base.v[3]);
    for (0..9) |idx| {
        base.v[idx] +%= mixed +% acc;
    }
    return base;
}

noinline fn nonLeafMemcpyBarrierPin(data: []const u64, dst: []u8, src: []const u8) u64 {
    var a: u64 = 1;
    var b: u64 = 2;
    var c: u64 = 3;
    var d: u64 = 4;
    var e: u64 = 5;
    for (data) |v| {
        a +%= v;
        b ^= a;
        c +%= b;
        d ^= c;
        e +%= d;
    }
    // Dynamic-length @memcpy calls libc/compiler_rt memcpy (clobbering caller-saved regs!)
    @memcpy(dst, src);
    var sum: u64 = a +% b +% c +% d +% e;
    for (dst) |byte| sum +%= byte;
    return sum;
}

test "x86_64 caller-saved interval pinning (r10/r9/r8) in non-leaf functions" {
    const data = [_]u64{ 3, 11, 29, 47, 83, 131, 211, 307 };
    // Reference computation computed purely in-line with independent scalar values
    const got1 = nonLeafCallerSavedPinStress(&data, 3);
    const got2 = nonLeafCallerSavedPinStress(&data, 999);
    try testing.expect(got1 != got2);
    // Re-compute expected for trigger=3
    var exp_sum: u64 = 0;
    var exp_xor: u64 = 0x12345678;
    var exp_mul: u64 = 1;
    for (data, 0..) |dv, idx| {
        var a: u64 = dv +% 1;
        var b: u64 = dv ^ 0x55aa;
        var c: u64 = dv *% 3;
        var d: u64 = exp_sum +% 7;
        var e: u64 = exp_xor +% 11;
        for (0..8) |j| {
            const t = a +% b;
            a = b ^ c;
            b = c +% d;
            c = d ^ e;
            d = e +% t;
            e = t ^ (@as(u64, @intCast(j)) *% 13);
        }
        exp_sum +%= a +% b;
        exp_xor ^= c +% d;
        exp_mul = exp_mul *% 31 +% e;
        if (idx == 3) {
            exp_sum +%= clobberSixArgs(exp_sum, exp_xor, exp_mul, a, b, c);
        }
    }
    var p: u64 = exp_sum;
    var q: u64 = exp_xor;
    var r: u64 = exp_mul;
    var s: u64 = 0xdeadbeef;
    for (data) |v| {
        p = (p +% v) ^ q;
        q = (q +% r) ^ s;
        r = (r +% s) ^ p;
        s = (s +% p) ^ v;
    }
    try testing.expectEqual(p ^ q ^ r ^ s, got1);

    // Indirect large-struct return surviving calls
    const big = nonLeafIndirectRetWithCall(&data, 100);
    var exp_acc: u64 = 0;
    for (data, 0..) |v, idx| exp_acc +%= v *% (@as(u64, @intCast(idx)) +% 1);
    const exp_mixed = clobberSixArgs(exp_acc, 100, 100, 117, 134, 151);
    for (0..9) |idx| {
        const exp_v = (100 +% @as(u64, @intCast(idx)) *% 17) +% exp_mixed +% exp_acc;
        try testing.expectEqual(exp_v, big.v[idx]);
    }

    // Dynamic @memcpy barrier across pinned vars
    var dst_buf: [64]u8 = @splat(0);
    var src_buf: [64]u8 = @splat(0);
    for (0..64) |idx| src_buf[idx] = @intCast((idx * 7 + 3) & 0xff);
    const mc_res = nonLeafMemcpyBarrierPin(&data, dst_buf[0..48], src_buf[0..48]);
    var ta: u64 = 1;
    var tb: u64 = 2;
    var tc: u64 = 3;
    var td: u64 = 4;
    var te: u64 = 5;
    for (data) |v| {
        ta +%= v;
        tb ^= ta;
        tc +%= tb;
        td ^= tc;
        te +%= td;
    }
    var exp_mc: u64 = ta +% tb +% tc +% td +% te;
    for (0..48) |idx| exp_mc +%= src_buf[idx];
    try testing.expectEqual(exp_mc, mc_res);
}

// ============================================================================
// 46. x86_64 BMI2 `mulx` Wide u64*u64 -> u128 Fusion (Wyhash & Hi-Only & Square)
// ============================================================================

noinline fn wideMulHiLoChain(a: u64, b: u64, n: usize) u64 {
    var x = a;
    var y = b;
    var keep = a ^ b;
    var i: usize = 0;
    while (i < n) : (i += 1) {
        const p1 = @as(u128, x) * @as(u128, y);
        const lo1: u64 = @truncate(p1);
        const hi1: u64 = @truncate(p1 >> 64);
        // Second chained wide mul (mirrors Wyhash mum)
        const p2 = @as(u128, lo1 ^ 0xa0761d6478bd6427) * @as(u128, hi1 ^ 0xe7037ed1a0b428db);
        const lo2: u64 = @truncate(p2);
        const hi2: u64 = @truncate(p2 >> 64);
        // Live operand + hi-only multiply (mirrors magic-constant division)
        const p3 = @as(u128, keep) * @as(u128, 0x28f5c28f5c28f5d);
        const hi3: u64 = @truncate(p3 >> 64);
        // Squaring (`a_ref == b_ref`, same operand twice)
        const sq = @as(u128, lo2) * @as(u128, lo2);
        const sq_lo: u64 = @truncate(sq);
        const sq_hi: u64 = @truncate(sq >> 64);
        x = lo2 ^ hi2 ^ hi3;
        y = sq_lo +% sq_hi +% keep;
        keep +%= 0x9e3779b97f4a7c15;
    }
    return x ^ y ^ keep;
}

test "x86_64 BMI2 mulx wide u128 multiply fusion (hi+lo, hi-only, squaring, live inputs)" {
    // Reference computation with runtime-volatile barrier so optimizer cannot fold the loop
    const ref_fn = struct {
        fn run(a: u64, b: u64, n: usize) u64 {
            var x = a;
            var y = b;
            var keep = a ^ b;
            for (0..n) |_| {
                const p1 = @as(u128, x) * @as(u128, y);
                const lo1: u64 = @truncate(p1);
                const hi1: u64 = @truncate(p1 >> 64);
                const p2 = @as(u128, lo1 ^ 0xa0761d6478bd6427) * @as(u128, hi1 ^ 0xe7037ed1a0b428db);
                const lo2: u64 = @truncate(p2);
                const hi2: u64 = @truncate(p2 >> 64);
                const p3 = @as(u128, keep) * @as(u128, 0x28f5c28f5c28f5d);
                const hi3: u64 = @truncate(p3 >> 64);
                const sq = @as(u128, lo2) * @as(u128, lo2);
                const sq_lo: u64 = @truncate(sq);
                const sq_hi: u64 = @truncate(sq >> 64);
                x = lo2 ^ hi2 ^ hi3;
                y = sq_lo +% sq_hi +% keep;
                keep +%= 0x9e3779b97f4a7c15;
            }
            return x ^ y ^ keep;
        }
    };
    const expected_0 = comptime ref_fn.run(0x123456789abcdef0, 0xfedcba9876543210, 16);
    const expected_1 = comptime ref_fn.run(0xffffffffffffffff, 0xffffffffffffffff, 8);
    const expected_2 = comptime ref_fn.run(0, 1, 5);
    try testing.expectEqual(expected_0, wideMulHiLoChain(0x123456789abcdef0, 0xfedcba9876543210, 16));
    try testing.expectEqual(expected_1, wideMulHiLoChain(0xffffffffffffffff, 0xffffffffffffffff, 8));
    try testing.expectEqual(expected_2, wideMulHiLoChain(0, 1, 5));
}

// ============================================================================
// 47. x86_64 CodeGen Spike: Zero-Bounce airBr, Pinned-Reg BitCast Alias,
//     Const Ptr-Offset Load Fusion, and SIB Indexed Load Fusion
// ============================================================================

const HeaderBeforeData = struct {
    values: []const u64,
    keys: []const u64,
    cap: u32,
    pad: u32 = 0,
};

noinline fn codegenPtrOffsetAndBranchMerge(
    maybe_hdr: ?*const HeaderBeforeData,
    meta_bytes: []const u8,
    keys_buf: []const u64,
    reps: usize,
) u64 {
    var acc: u64 = 0;
    var i: usize = 0;
    while (i < reps) : (i += 1) {
        // Exercises `airBr` where the non-first branch value is loaded into the same reg,
        // PLUS `struct_field_ptr` + `load`!
        const cap: u32 = if (maybe_hdr) |h| h.cap else 0;
        if (cap == 0) {
            acc +%= 7;
            continue;
        }
        const mask = @as(usize, cap - 1);
        const idx = i & mask;
        // Exercises pinned-reg alias + SIB indexed load `ptr_elem_ptr` + `load`!
        const h = maybe_hdr.?;
        const tag_byte = meta_bytes[idx];
        const k_ptr = &h.keys[idx];
        const v_ptr = &h.values[idx];
        const k = k_ptr.*;
        const v = v_ptr.*;
        // Multiple uses of `k` and `keys_buf[idx]` with `bit_cast` / `ptr_elem_ptr`
        const k_i64: i64 = @bitCast(k);
        const k_u64: u64 = @bitCast(k_i64);
        acc +%= @as(u64, tag_byte) +% k_u64 +% v +% keys_buf[idx];
    }
    return acc;
}

noinline fn airBrSameRegBothLive(cond: bool, a: u64, b: u64) u64 {
    // Both `a` and `b` are still live AFTER the `if` expression (tests `!operandDies` safety!).
    const chosen: u64 = if (cond) a +% 1 else b;
    return chosen *% 3 +% a +% b;
}

test "x86_64 CodeGen spike: airBr zero-bounce, pinned alias, ptr-offset & SIB load fusion" {
    const keys = [_]u64{ 10, 20, 30, 40, 50, 60, 70, 80 };
    const vals = [_]u64{ 100, 200, 300, 400, 500, 600, 700, 800 };
    const meta = [_]u8{ 1, 2, 3, 4, 5, 6, 7, 8 };
    const hdr: HeaderBeforeData = .{ .values = &vals, .keys = &keys, .cap = 8 };

    // 1. Null header -> else arm returns 0 -> adds 7 each rep
    try testing.expectEqual(@as(u64, 7 * 5), codegenPtrOffsetAndBranchMerge(null, &meta, &keys, 5));

    // 2. Non-null header -> exercises airBr zero-bounce + pinned alias + SIB load fusion
    var exp: u64 = 0;
    for (0..16) |i| {
        const idx = i & 7;
        exp +%= @as(u64, meta[idx]) +% keys[idx] +% vals[idx] +% keys[idx];
    }
    try testing.expectEqual(exp, codegenPtrOffsetAndBranchMerge(&hdr, &meta, &keys, 16));

    // 3. `airBr` where both branch operands remain live after the merge
    try testing.expectEqual(@as(u64, (10 + 1) * 3 + 10 + 25), airBrSameRegBothLive(true, 10, 25));
    try testing.expectEqual(@as(u64, 25 * 3 + 10 + 25), airBrSameRegBothLive(false, 10, 25));
}

// ============================================================================
// 48. Pure-AIR Spike #2: Struct-Field Pointer Store-to-Load Forwarding
// ============================================================================

const HeapEntry = struct {
    value: u64,
    version: u32,
    flags: u32,
};

noinline fn fieldStoreToLoadForward(entries: []HeapEntry, idxs: []const usize) u64 {
    var total: u64 = 0;
    for (idxs) |idx| {
        const e = &entries[idx];
        e.value +%= 1;
        total +%= e.value;
        e.version +%= 2;
        total +%= @as(u64, e.version);
    }
    return total;
}

noinline fn fieldStoreAliasedInvalidate(entries: []HeapEntry, i: usize, j: usize) u64 {
    entries[i].value = 10;
    entries[j].value = 25; // May alias `entries[i]` when `i == j`! Must invalidate cache.
    return entries[i].value +% entries[j].value;
}

test "pure-AIR spike #2: struct-field pointer store-to-load forwarding & alias safety" {
    var entries = [_]HeapEntry{
        .{ .value = 10, .version = 1, .flags = 0 },
        .{ .value = 20, .version = 5, .flags = 0 },
    };
    const idxs = [_]usize{ 0, 1, 0 };
    // iter 0 (idx 0): value=11, version=3 -> total += 14
    // iter 1 (idx 1): value=21, version=7 -> total += 28
    // iter 2 (idx 0): value=12, version=5 -> total += 17
    try testing.expectEqual(@as(u64, 14 + 28 + 17), fieldStoreToLoadForward(&entries, &idxs));
    try testing.expectEqual(@as(u64, 12), entries[0].value);
    try testing.expectEqual(@as(u32, 5), entries[0].version);

    // Aliasing elements (`i == j`): must NOT forward stale `10` across `entries[j].value = 25`!
    try testing.expectEqual(@as(u64, 50), fieldStoreAliasedInvalidate(&entries, 0, 0));
    try testing.expectEqual(@as(u64, 35), fieldStoreAliasedInvalidate(&entries, 0, 1));
}

// ============================================================================
// 49. x86_64 Spike #3: Zero-Ext Shr Trunc, Read-Only SIB Index, Pinned-Reg
//     Last-Load / Zero-Offset Field Alias, and SIB Load+Cmp Fusion
// ============================================================================

const Spike3Meta = packed struct(u8) {
    fingerprint: u7 = 0,
    used: u1 = 0,
};

noinline fn spike3ShrTruncCheck(x: u64, y: u32) u64 {
    // Positive: 64 - 57 == 7 <= 7 -> no `and $0x7f` needed!
    const fp7: u7 = @truncate(x >> 57);
    // Positive: 32 - 28 == 4 <= 4 -> no `and $0x0f` needed!
    const hi4: u4 = @truncate(y >> 28);
    // Negative: 64 - 56 == 8 > 7 -> MUST still mask bit 7!
    const masked7: u7 = @truncate(x >> 56);
    // Negative: signed shift -> MUST still sign-extend / mask!
    const sx: i64 = @bitCast(x);
    const s7: i7 = @truncate(sx >> 57);
    return @as(u64, fp7) +% (@as(u64, hi4) << 8) +% (@as(u64, masked7) << 16) +% @as(u64, @as(u8, @bitCast(@as(i8, s7))));
}

noinline fn spike3ProbeAndCmp(
    metas: []const Spike3Meta,
    keys: []const u64,
    entries: []const HeapEntry,
    target: u64,
    start_idx: usize,
) u64 {
    const mask = keys.len - 1;
    const fp: u7 = @truncate(target >> 57);
    var idx = start_idx & mask;
    var limit = keys.len;
    while (limit > 0) : (limit -= 1) {
        const m = metas[idx];
        if (m.used == 1 and m.fingerprint == fp) {
            // Exercises SIB `cmp (%base, %idx, 8), %target` + non-dying `idx`!
            if (keys[idx] == target) {
                return entries[idx].value +% @as(u64, entries[idx].version);
            }
        }
        idx = (idx + 1) & mask;
    }
    return 0;
}

test "x86_64 spike #3: zero-ext shr trunc, read-only SIB idx, pinned alias, and SIB cmp" {
    // 1. Shr+trunc positive & negative cases (including high bits set!)
    const samples = [_]u64{
        0x0000_0000_0000_0000,
        0xffff_ffff_ffff_ffff,
        0xfe00_0000_0000_0000,
        0x8100_0000_0000_0000,
        0x7f80_0000_0000_0000,
        0xa5a5_5a5a_1234_5678,
    };
    for (samples) |x| {
        const y: u32 = @truncate(x ^ (x >> 32));
        const fp7: u7 = @truncate(x >> 57);
        const hi4: u4 = @truncate(y >> 28);
        const masked7: u7 = @truncate(x >> 56);
        const sx: i64 = @bitCast(x);
        const s7: i7 = @truncate(sx >> 57);
        const expected = @as(u64, fp7) +% (@as(u64, hi4) << 8) +% (@as(u64, masked7) << 16) +% @as(u64, @as(u8, @bitCast(@as(i8, s7))));
        try testing.expectEqual(expected, spike3ShrTruncCheck(x, y));
    }

    // 2. HashMap-style probe loop with packed metadata + SIB key cmp + struct field read
    const keys = [_]u64{
        0xaa00_0000_0000_0001,
        0xaa00_0000_0000_0002,
        0x5500_0000_0000_0003,
        0x0000_0000_0000_0000,
    };
    const metas = [_]Spike3Meta{
        .{ .fingerprint = @truncate(keys[0] >> 57), .used = 1 },
        .{ .fingerprint = @truncate(keys[1] >> 57), .used = 1 },
        .{ .fingerprint = @truncate(keys[2] >> 57), .used = 1 },
        .{ .fingerprint = 0, .used = 0 },
    };
    const entries = [_]HeapEntry{
        .{ .value = 100, .version = 1, .flags = 0 },
        .{ .value = 200, .version = 2, .flags = 0 },
        .{ .value = 300, .version = 3, .flags = 0 },
        .{ .value = 0, .version = 0, .flags = 0 },
    };
    // Fingerprint collision on slot 0 -> must continue probing and find slot 1!
    try testing.expectEqual(@as(u64, 202), spike3ProbeAndCmp(&metas, &keys, &entries, keys[1], 0));
    try testing.expectEqual(@as(u64, 303), spike3ProbeAndCmp(&metas, &keys, &entries, keys[2], 1));
    try testing.expectEqual(@as(u64, 0), spike3ProbeAndCmp(&metas, &keys, &entries, 0xaa00_0000_0000_9999, 0));
}

// ============================================================================
// 50. Spike #5A: Guarded Read-Only Block LICM, ptr_elem_ptr(p, 0) Pinned Alias,
//     and Packed High-Bit + Low-Field `and` Fold (`m.used == 1 and m.fp == fp`)
// ============================================================================

const GuardedCapHdr = struct {
    cap: u32,
    scale: u32,
};

noinline fn guardedCapReadOnlyLoop(maybe_hdr: ?*const GuardedCapHdr, vals: []const u64) u64 {
    var acc: u64 = 0;
    var i: usize = 0;
    while (i < vals.len) : (i += 1) {
        const cap: u32 = if (maybe_hdr) |h| h.cap else 0;
        if (i < cap) {
            acc +%= vals[i];
        }
    }
    return acc;
}

noinline fn guardedCapMutatedLoop(hdr: *GuardedCapHdr, vals: []const u64) u64 {
    var acc: u64 = 0;
    var i: usize = 0;
    while (i < vals.len) : (i += 1) {
        const cap: u32 = if (hdr.scale != 0) hdr.cap else 0;
        if (i < cap) {
            acc +%= vals[i];
        }
        // Mutates `hdr.cap` inside the loop — MUST NOT hoist `cap`!
        hdr.cap += 1;
    }
    return acc;
}

noinline fn packedUsedAndFingerprintMatch(raw: u8, fp: u7) bool {
    const m: Spike3Meta = @bitCast(raw);
    return m.used == 1 and m.fingerprint == fp;
}

test "spike #5A: guarded RO block LICM, packed high-bit+low-field fold, and zero-idx alias" {
    // 1. Guarded RO block LICM (null and non-null, plus mutated negative test)
    const vals = [_]u64{ 10, 20, 30, 40, 50 };
    const hdr: GuardedCapHdr = .{ .cap = 3, .scale = 1 };
    try testing.expectEqual(@as(u64, 0), guardedCapReadOnlyLoop(null, &vals));
    try testing.expectEqual(@as(u64, 60), guardedCapReadOnlyLoop(&hdr, &vals));

    var mut_hdr: GuardedCapHdr = .{ .cap = 1, .scale = 1 };
    // i=0: cap=1 (0<1 -> +10), cap->2; i=1: cap=2 (1<2 -> +20), cap->3; ... all 5 added!
    try testing.expectEqual(@as(u64, 150), guardedCapMutatedLoop(&mut_hdr, &vals));
    try testing.expectEqual(@as(u32, 6), mut_hdr.cap);

    // 2. Exhaustive 256 x 5 verification of `m.used == 1 and m.fingerprint == fp`
    const fps = [_]u7{ 0, 1, 42, 126, 127 };
    for (fps) |fp| {
        for (0..256) |b| {
            const raw: u8 = @intCast(b);
            const expected = (raw >= 0x80) and ((raw & 0x7f) == @as(u8, fp));
            try testing.expectEqual(expected, packedUsedAndFingerprintMatch(raw, fp));
        }
    }
}

// ============================================================================
// 51. Spike #5B: Loop-Backedge Read-Only CSE/LICM (Exit-Only Writes)
// ============================================================================

const ProbeHeader = struct {
    bit_index: u6,
    count: u32,
};

noinline fn probeWithExitOnlyWrites(hdr: *ProbeHeader, slots: []u32, target: u32) u32 {
    const cap = @as(usize, 1) << hdr.bit_index;
    var i: usize = 0;
    while (i < cap) : (i += 1) {
        // Re-reads `hdr.bit_index` inside loop (like ArrayHashMap `header.constrainIndex`).
        // The ONLY writes in this loop are on `return` paths (never reach `repeat`).
        const mask = (@as(usize, 1) << hdr.bit_index) - 1;
        const slot = (i +% target) & mask;
        if (slots[slot] == 0) {
            slots[slot] = target;
            hdr.count += 1;
            return @intCast(slot);
        }
        if (slots[slot] == target) {
            return @intCast(slot);
        }
    }
    return 0xffff;
}

noinline fn probeWithBackedgeWrite(hdr: *ProbeHeader, slots: []u32) u32 {
    // Negative test: mutates `hdr.bit_index` on a CONTINUING path that reaches `repeat`!
    // MUST NOT treat `hdr.bit_index` as loop-invariant!
    var acc: u32 = 0;
    var i: usize = 0;
    while (i < 4) : (i += 1) {
        const mask = (@as(usize, 1) << hdr.bit_index) - 1;
        acc +%= slots[i & mask];
        if (i == 1) {
            hdr.bit_index = 2; // Changes mask from 1 (mod 2) to 3 (mod 4)!
        }
    }
    return acc;
}

test "spike #5B: loop-backedge read-only CSE/LICM with exit-only writes vs backedge writes" {
    var hdr: ProbeHeader = .{ .bit_index = 3, .count = 0 };
    var slots: [8]u32 = @splat(0);
    const s1 = probeWithExitOnlyWrites(&hdr, &slots, 10);
    const s2 = probeWithExitOnlyWrites(&hdr, &slots, 18); // collides with 10 mod 8!
    const s3 = probeWithExitOnlyWrites(&hdr, &slots, 10); // finds existing!
    try testing.expectEqual(@as(u32, 2), s1);
    try testing.expectEqual(@as(u32, 3), s2);
    try testing.expectEqual(@as(u32, 2), s3);
    try testing.expectEqual(@as(u32, 2), hdr.count);

    // Negative test: bit_index changes from 1 -> 2 after i=1.
    // i=0: idx 0 -> 10; i=1: idx 1 -> 20 (then bit_index=2); i=2: idx 2 -> 30; i=3: idx 3 -> 40
    var hdr2: ProbeHeader = .{ .bit_index = 1, .count = 0 };
    var slots2 = [_]u32{ 10, 20, 30, 40 };
    try testing.expectEqual(@as(u32, 100), probeWithBackedgeWrite(&hdr2, &slots2));
}

// ============================================================================
// 52. Spike #6A: Slice Block (`block([]T)`) Scalarization
// ============================================================================

noinline fn sliceBlockPtrOnly(buf: []const u32, len: usize, capacity: usize, idx: usize) u32 {
    // `.len` is completely dead in ReleaseFast; only `[idx]` (`.slice_elem_val`) is used.
    const arr: []const u32 = if (capacity == 0) &[_]u32{} else buf[0..len];
    if (capacity == 0) return 0;
    return arr[idx] +% arr[idx ^ 1];
}

noinline fn sliceBlockElemPtr(flag: bool, a: []const u32, b: []const u32, idx: usize) u32 {
    // Exercises `.slice_elem_ptr` + `.slice_elem_val` with dead `.len`.
    const arr: []const u32 = if (flag) a else b;
    const p: *const u32 = &arr[idx];
    return p.* +% arr[idx ^ 1];
}

noinline fn sliceBlockPtrAndLen(flag: bool, a: *const [4]u32, b: []const u32, idx: usize) u64 {
    // Exercises `.array_to_slice` on one branch and a general SSA slice on the other,
    // using BOTH `.len` and `[idx]`.
    const chosen: []const u32 = if (flag) a[0..] else b;
    var acc: u64 = chosen.len;
    if (idx < chosen.len) {
        acc +%= chosen[idx];
    }
    return acc;
}

test "spike #6A: slice block scalarization (dead len, array_to_slice, ptr/elem_ptr/elem_val)" {
    const buf = [_]u32{ 10, 20, 30, 40 };
    const alt = [_]u32{ 5, 15, 25, 35 };

    try testing.expectEqual(@as(u32, 0), sliceBlockPtrOnly(&buf, 0, 0, 0));
    try testing.expectEqual(@as(u32, 30), sliceBlockPtrOnly(&buf, buf.len, buf.len, 0));
    try testing.expectEqual(@as(u32, 30), sliceBlockElemPtr(true, &buf, &alt, 1));
    try testing.expectEqual(@as(u32, 60), sliceBlockElemPtr(false, &buf, &alt, 2));

    const other = [_]u32{ 100, 200 };
    try testing.expectEqual(@as(u64, 4 + 30), sliceBlockPtrAndLen(true, &buf, &other, 2));
    try testing.expectEqual(@as(u64, 2 + 200), sliceBlockPtrAndLen(false, &buf, &other, 1));
    try testing.expectEqual(@as(u64, 2), sliceBlockPtrAndLen(false, &buf, &other, 5));
}

// ============================================================================
// 53. Spike #7A: SimplifyCFG Unreachable-Branch Folding (`assert` DCE)
// ============================================================================

noinline fn sumWithAsserts(xs: []const u64, limit: usize) u64 {
    std.debug.assert(limit <= xs.len);
    var acc: u64 = 0;
    var i: usize = 0;
    while (i < limit) : (i += 1) {
        std.debug.assert(i < xs.len);
        acc +%= xs[i];
    }
    return acc;
}

test "spike #7A: unreachable-branch folding preserves results in all modes" {
    const vals = [_]u64{ 3, 5, 7, 11, 13 };
    try testing.expectEqual(@as(u64, 0), sumWithAsserts(&vals, 0));
    try testing.expectEqual(@as(u64, 15), sumWithAsserts(&vals, 3));
    try testing.expectEqual(@as(u64, 39), sumWithAsserts(&vals, 5));
}

// ============================================================================
// 54. Spike #7B: Direct Per-Field `store(dst, aggregate_init)` Lowering
// ============================================================================

const AggStoreRec = struct {
    val: u64,
    lo: u32,
    hi: u32,
};

inline fn writeAggStoreRec(dst: *AggStoreRec, v: AggStoreRec) void {
    dst.* = v;
}

noinline fn updateAggStoreSelfRef(dst: *AggStoreRec) void {
    // Passing by value avoids Zig RLS and emits `aggregate_init` + `store(dst, %agg)`.
    // Per-field store MUST preserve SSA evaluation order (reads happen before stores).
    writeAggStoreRec(dst, .{
        .val = dst.val +% @as(u64, dst.lo) +% @as(u64, dst.hi),
        .lo = dst.hi,
        .hi = dst.lo,
    });
}

noinline fn fillAggStoreSlice(entries: []AggStoreRec, seed: u64) void {
    for (entries, 0..) |*e, i| {
        writeAggStoreRec(e, .{
            .val = @as(u64, i) *% 7 +% seed,
            .lo = @truncate(i),
            .hi = @truncate(seed),
        });
    }
}

test "spike #7B: direct per-field store(dst, aggregate_init) lowering" {
    var rec: AggStoreRec = .{ .val = 100, .lo = 11, .hi = 29 };
    updateAggStoreSelfRef(&rec);
    try testing.expectEqual(@as(u64, 140), rec.val);
    try testing.expectEqual(@as(u32, 29), rec.lo);
    try testing.expectEqual(@as(u32, 11), rec.hi);

    var arr: [4]AggStoreRec = @splat(.{ .val = 0, .lo = 0, .hi = 0 });
    fillAggStoreSlice(&arr, 5);
    try testing.expectEqual(@as(u64, 5), arr[0].val);
    try testing.expectEqual(@as(u32, 0), arr[0].lo);
    try testing.expectEqual(@as(u32, 5), arr[0].hi);
    try testing.expectEqual(@as(u64, 26), arr[3].val);
    try testing.expectEqual(@as(u32, 3), arr[3].lo);
    try testing.expectEqual(@as(u32, 5), arr[3].hi);
}

// ============================================================================
// 55. Spike #7C: Load-Cmp Fusion, Pinned ptr_add / (x+1)&mask RMW, int_cast CSE
// ============================================================================

noinline fn countHighBitBytes(bytes: []const u8) usize {
    var count: usize = 0;
    var i: usize = 0;
    while (i < bytes.len) : (i += 1) {
        const p: *const u8 = &bytes[i];
        if (p.* >= 0x80) count += 1;
    }
    return count;
}

noinline fn cmpLoadSignedAndUnsigned(
    pu8: *const u8,
    pi8: *const i8,
    pu64: *const u64,
    pi64: *const i64,
    key: u64,
) u32 {
    var mask: u32 = 0;
    if (pu8.* >= 0x80) mask |= 1 << 0;
    if (0x80 <= pu8.*) mask |= 1 << 1;
    if (pi8.* < 0) mask |= 1 << 2;
    if (0 > pi8.*) mask |= 1 << 3;
    if (pu64.* == 0x8000_0000) mask |= 1 << 4; // Must NOT sign-extend to 0xffffffff80000000!
    if (pi64.* < -5) mask |= 1 << 5;
    if (key == pu64.*) mask |= 1 << 6;
    if (pu64.* < key) mask |= 1 << 7;
    if (key < pu64.*) mask |= 1 << 8;
    return mask;
}

noinline fn linearProbeWrap(slots: []const u64, start: usize, target: u64) usize {
    const mask = slots.len - 1;
    var idx = start & mask;
    var steps: usize = 0;
    while (steps < slots.len) : (steps += 1) {
        if (slots[idx] == target) return idx;
        idx = (idx + 1) & mask;
    }
    return slots.len;
}

noinline fn selfMaskGuard(start: u64, n: usize) u64 {
    // Negative test for chained `& mask` guard: `x = (x + 1) & x` reads `x` AFTER `x + 1`!
    var x = start;
    var i: usize = 0;
    while (i < n) : (i += 1) {
        x = (x +% 1) & x;
    }
    return x;
}

test "spike #7C: load-cmp fusion (mem-imm & reg-mem), pinned (x+1)&mask RMW, and self-mask guard" {
    const bytes = [_]u8{ 0x00, 0x7f, 0x80, 0x81, 0xff, 0x01 };
    try testing.expectEqual(@as(usize, 3), countHighBitBytes(&bytes));

    const u8_hi: u8 = 0x80;
    const i8_neg: i8 = -1;
    const u64_big: u64 = 0x8000_0000;
    const i64_neg: i64 = -10;
    try testing.expectEqual(
        @as(u32, (1 << 0) | (1 << 1) | (1 << 2) | (1 << 3) | (1 << 4) | (1 << 5) | (1 << 6)),
        cmpLoadSignedAndUnsigned(&u8_hi, &i8_neg, &u64_big, &i64_neg, 0x8000_0000),
    );
    const u8_lo: u8 = 0x7f;
    const i8_pos: i8 = 5;
    const u64_neg_sext: u64 = 0xffff_ffff_8000_0000;
    const i64_pos: i64 = 3;
    try testing.expectEqual(
        @as(u32, (1 << 8)),
        cmpLoadSignedAndUnsigned(&u8_lo, &i8_pos, &u64_neg_sext, &i64_pos, 100),
    );

    const slots = [_]u64{ 10, 20, 30, 40, 50, 60, 70, 80 };
    try testing.expectEqual(@as(usize, 1), linearProbeWrap(&slots, 6, 20));
    try testing.expectEqual(@as(usize, 8), linearProbeWrap(&slots, 3, 999));

    // selfMaskGuard(7, 2): 7 -> (8 & 7)=0 -> (1 & 0)=0; selfMaskGuard(6, 1): (7 & 6)=6!
    try testing.expectEqual(@as(u64, 0), selfMaskGuard(7, 2));
    try testing.expectEqual(@as(u64, 6), selfMaskGuard(6, 1));
}

// ============================================================================
// ZestSSA M2 AIR-lowering edge-case regressions (Neon adversarial findings)
// ============================================================================

const SignedTag = enum(i8) {
    neg = -1,
    zero = 0,
    pos = 1,
};

noinline fn zssaSignedEnumSwitch(t: SignedTag) i64 {
    return switch (t) {
        .neg => -10,
        .zero => 0,
        .pos => 10,
    };
}

noinline fn zssaSignedEnumConst(flag: bool) SignedTag {
    return if (flag) .neg else .pos;
}

noinline fn zssaFloatDivTrunc(a: f64, b: f64) f64 {
    return @divTrunc(a, b);
}

noinline fn zssaVecElemPtr(v: @Vector(4, u32)) u32 {
    var local = v;
    const p = &local[2];
    p.* += 5;
    return local[2];
}

noinline fn zssaOverAlignedAlloc(x: u32) usize {
    var aligned_val: u32 align(64) = x;
    const p: *align(64) u32 = &aligned_val;
    return @intFromPtr(p) & 63;
}

noinline fn zssaZstAllocNonNull() bool {
    var empty: void = {};
    const opt: ?*void = &empty;
    return opt != null and @intFromPtr(&empty) != 0;
}

noinline fn zssaNegNarrowConst(x: i8, y: i32) i32 {
    const a: i8 = x +% -1;
    const b: i32 = y +% -7;
    return @as(i32, a) + b;
}

noinline fn zssaSignedI1(x: i1) i8 {
    return @as(i8, x);
}

noinline fn zssaOverAlignedSliceElem(s: []align(16) const u32, idx: usize) u32 {
    return s[idx];
}

noinline fn zssaOverAlignedSlicePtr(p: *align(16) const []const u8) usize {
    return p.*.len;
}

noinline fn zssaDirectCallee(a: i64, b: i64) i64 {
    return a *% 3 +% b;
}

noinline fn zssaDirectCaller(x: i64, y: i64) i64 {
    return zssaDirectCallee(x, y) +% 1;
}

noinline fn zssaStoreSafeUndef(cond: bool, val: u64) u64 {
    var x: u64 = undefined;
    if (cond) x = val;
    return if (cond) x else 42;
}

test "ZestSSA M2 lowering edge cases: signed enum, float divTrunc, vec elem ptr, align(64), ZST ptr, i1, slice align, direct call" {
    try testing.expectEqual(@as(i64, -10), zssaSignedEnumSwitch(.neg));
    try testing.expectEqual(@as(i64, 0), zssaSignedEnumSwitch(.zero));
    try testing.expectEqual(@as(i64, 10), zssaSignedEnumSwitch(.pos));
    try testing.expectEqual(SignedTag.neg, zssaSignedEnumConst(true));
    try testing.expectEqual(SignedTag.pos, zssaSignedEnumConst(false));
    try testing.expectEqual(@as(f64, 2.0), zssaFloatDivTrunc(5.0, 2.0));
    try testing.expectEqual(@as(u32, 35), zssaVecElemPtr(.{ 10, 20, 30, 40 }));
    try testing.expectEqual(@as(usize, 0), zssaOverAlignedAlloc(7));
    try testing.expect(zssaZstAllocNonNull());
    try testing.expectEqual(@as(i32, 12), zssaNegNarrowConst(10, 10));
    try testing.expectEqual(@as(i8, -1), zssaSignedI1(-1));
    var arr align(16) = [_]u32{ 11, 22, 33, 44 };
    try testing.expectEqual(@as(u32, 22), zssaOverAlignedSliceElem(&arr, 1));
    var sl align(16) = @as([]const u8, "hello");
    try testing.expectEqual(@as(usize, 5), zssaOverAlignedSlicePtr(&sl));
    try testing.expectEqual(@as(i64, 22), zssaDirectCaller(5, 6));
    try testing.expectEqual(@as(u64, 99), zssaStoreSafeUndef(true, 99));
    try testing.expectEqual(@as(u64, 42), zssaStoreSafeUndef(false, 99));
}

// ============================================================================
// ZestSSA M4 x86_64 codegen regressions (Neon adversarial findings)
// ============================================================================

noinline fn zssaU1WrapArith(a: u1, b: u1) u8 {
    const s: u1 = a +% b;
    const d: u1 = a -% b;
    const n: u1 = -%a;
    const eq: bool = (s == 0);
    return @as(u8, s) | (@as(u8, d) << 2) | (@as(u8, n) << 4) | (@as(u8, @intFromBool(eq)) << 6);
}

noinline fn zssaHighPressureLeaf(a: u64, b: u64, c: u64, d: u64) u64 {
    // Uses >= 10 live GP values so ReleaseSafe MUST NOT clobber err_ret_trace_reg (r9)!
    const v1 = a +% 1;
    const v2 = b +% 2;
    const v3 = c +% 3;
    const v4 = d +% 4;
    const v5 = v1 *% 3 +% v2;
    const v6 = v2 *% 5 +% v3;
    const v7 = v3 *% 7 +% v4;
    const v8 = v4 *% 11 +% v1;
    const v9 = v5 ^ v6;
    const v10 = v7 ^ v8;
    const v11 = v9 +% v10 +% v1 +% v2 +% v3 +% v4;
    return v11 +% v5 +% v6 +% v7 +% v8;
}

noinline fn zssaErrTraceCaller(fail: bool, a: u64) !u64 {
    const x = zssaHighPressureLeaf(a, a +% 1, a +% 2, a +% 3);
    if (fail) return error.Boom;
    return x;
}

noinline fn zssaHighPressureBrTable(sel: u64, a: u64, b: u64) u64 {
    // >13 live GP values across a switch with ranges + large 64-bit case!
    const v0 = a +% 1;
    const v1 = a +% 2;
    const v2 = a +% 3;
    const v3 = a +% 4;
    const v4 = a +% 5;
    const v5 = b +% 6;
    const v6 = b +% 7;
    const v7 = b +% 8;
    const v8 = b +% 9;
    const v9 = b +% 10;
    const v10 = v0 ^ v5;
    const v11 = v1 ^ v6;
    const v12 = v2 ^ v7;
    const v13 = v3 ^ v8;
    const v14 = v4 ^ v9;
    const extra: u64 = switch (sel) {
        0...3 => 100,
        4...9 => 200,
        0x1_0000_0000 => 300,
        else => 400,
    };
    return extra +% v0 +% v1 +% v2 +% v3 +% v4 +% v5 +% v6 +% v7 +% v8 +% v9 +% v10 +% v11 +% v12 +% v13 +% v14;
}

noinline fn zssaHighPressureBrIf(x: u64, y: u64) u64 {
    // >15 live GP values across a compare-and-branch!
    const v0 = x +% 1;
    const v1 = x +% 2;
    const v2 = x +% 3;
    const v3 = x +% 4;
    const v4 = x +% 5;
    const v5 = x +% 6;
    const v6 = x +% 7;
    const v7 = y +% 8;
    const v8 = y +% 9;
    const v9 = y +% 10;
    const v10 = y +% 11;
    const v11 = y +% 12;
    const v12 = y +% 13;
    const v13 = y +% 14;
    const v14 = v0 +% v7;
    const v15 = v1 +% v8;
    const bonus: u64 = if (v14 < v15) 77 else 33;
    return bonus +% v0 +% v1 +% v2 +% v3 +% v4 +% v5 +% v6 +% v7 +% v8 +% v9 +% v10 +% v11 +% v12 +% v13 +% v14 +% v15;
}

test "ZestSSA M4 x86_64 regressions: u1 wrap arith, err_ret_trace r9, high-pressure br_table & br_if" {
    // 1 +% 1 = 0, 1 -% 1 = 0, -% 1 = 1, eq = true -> 0 | 0 | (1<<4) | (1<<6) = 0x50
    try testing.expectEqual(@as(u8, 0x50), zssaU1WrapArith(1, 1));
    // 0 +% 1 = 1, 0 -% 1 = 1, -% 0 = 0, eq = false -> 1 | (1<<2) | 0 | 0 = 0x05
    try testing.expectEqual(@as(u8, 0x05), zssaU1WrapArith(0, 1));
    // 1 +% 0 = 1, 1 -% 0 = 1, -% 1 = 1, eq = false -> 1 | (1<<2) | (1<<4) = 0x15
    try testing.expectEqual(@as(u8, 0x15), zssaU1WrapArith(1, 0));

    try testing.expectError(error.Boom, zssaErrTraceCaller(true, 10));
    try testing.expectEqual(zssaHighPressureLeaf(10, 11, 12, 13), try zssaErrTraceCaller(false, 10));

    const base_br = zssaHighPressureBrTable(99, 5, 9) -% 400;
    try testing.expectEqual(base_br +% 100, zssaHighPressureBrTable(2, 5, 9));
    try testing.expectEqual(base_br +% 200, zssaHighPressureBrTable(7, 5, 9));
    try testing.expectEqual(base_br +% 300, zssaHighPressureBrTable(0x1_0000_0000, 5, 9));
    try testing.expectEqual(base_br +% 400, zssaHighPressureBrTable(50, 5, 9));

    try testing.expect(zssaHighPressureBrIf(3, 4) > 0);
}

noinline fn zssaRotPattern64(x: u64) u64 {
    // Triggers M6 GVN rotate recognition -> `.rotl` -> x86_64 `rol r64, imm8`.
    const r1 = (x << 13) | (x >> 51);
    const r2 = (r1 << 1) | (r1 >> 63);
    return r2;
}

noinline fn zssaRotPattern8(x: u8) u8 {
    // Exercises 8-bit `rol r8, imm8` (and `.unity` shift-by-1).
    const r1 = (x << 3) | (x >> 5);
    return (r1 << 1) | (r1 >> 7);
}

noinline fn zssaU1Shift(x: u1) u8 {
    const sh: u1 = x << 0;
    const sr: u1 = x >> 0;
    return (@as(u8, sh) << 0) | (@as(u8, sr) << 2);
}

test "ZestSSA M6 regressions: rotate recognition (u64/u8) & u1 shift" {
    const x64: u64 = 0x0123_4567_89ab_cdef;
    const expected64 = std.math.rotl(u64, std.math.rotl(u64, x64, 13), 1);
    try testing.expectEqual(expected64, zssaRotPattern64(x64));

    const x8: u8 = 0b1011_0100;
    const expected8 = std.math.rotl(u8, std.math.rotl(u8, x8, 3), 1);
    try testing.expectEqual(expected8, zssaRotPattern8(x8));

    try testing.expectEqual(@as(u8, 0x00), zssaU1Shift(0));
    try testing.expectEqual(@as(u8, 0x05), zssaU1Shift(1));
}

// ============================================================================
// ZestSSA M7 regressions (Neon Findings #1-#4 + ABI/packed/u128/ovf/sat/switch/vec)
// ============================================================================

const ZssaSmallAgg = struct { a: u32, b: u32 };
const ZssaBigAgg = struct { a: u64, b: u64, c: u64 };
const ZssaPackedMeta = packed struct(u8) { fp: u7 = 0, used: u1 = 0 };

noinline fn zssaVecUndefAndCond(x: u64, flag: bool, ptr: [*]const u64) u64 {
    // Exercises M7 Finding #1: `.undef` on `.v256` must NOT emit GP `xor eax, eax` clobbering `x`!
    var acc: @Vector(4, u64) = undefined;
    if (flag) {
        const v: *align(1) const @Vector(4, u64) = @ptrCast(ptr);
        acc = v.*;
    } else {
        acc = acc + @as(@Vector(4, u64), @splat(0));
    }
    return if (flag) x +% @reduce(.Add, acc) else x;
}

noinline fn zssaDirtyStack() u64 {
    var buf: [16]u64 = @splat(0x1122_3344_5566_7788);
    std.mem.doNotOptimizeAway(&buf);
    return buf[0];
}

noinline fn zssaEscapingVecAlign(out_addr: *usize, pad: u64) u64 {
    // Exercises M7 Finding #2: escaping `*align(32) @Vector(4, u64)` MUST be 32-byte aligned!
    var v: @Vector(4, u64) = .{ 0, 0, 0, 0 };
    std.mem.doNotOptimizeAway(&v);
    out_addr.* = @intFromPtr(&v);
    return pad ^ @reduce(.Add, v);
}

noinline fn zssaRetSafeSmallAgg() ZssaSmallAgg {
    // Exercises M7 Finding #4: `ret_safe` on <=8B `.gp_agg` returns 0xaa poison in ReleaseSafe!
    return .{ .a = 0x1234_5678, .b = undefined };
}

noinline fn zssaBigStackArgs(
    a0: u64,
    a1: u64,
    a2: u64,
    a3: u64,
    a4: u64,
    a5: u64,
    a6: u64,
    a7: u64,
    a8: u64,
    big: ZssaBigAgg,
) ZssaBigAgg {
    // Exercises >8 GP args (stack overflow args) + 24B struct arg + sret return!
    return .{
        .a = a0 +% a1 +% a2 +% a3 +% big.a,
        .b = a4 +% a5 +% a6 +% a7 +% big.b,
        .c = a8 +% big.c,
    };
}

noinline fn zssaCallIndirectAndOvf(fn_ptr: *const fn (u64, u64) u64, x: u64, y: u64) u64 {
    const base = fn_ptr(x, y);
    const ao = @addWithOverflow(x, y);
    const mo = @mulWithOverflow(@as(i64, @bitCast(x)), @as(i64, @bitCast(y)));
    const sat = @as(u32, @truncate(x)) +| @as(u32, @truncate(y));
    return base +% ao[0] +% @as(u64, ao[1]) +% @as(u64, @bitCast(mo[0])) +% @as(u64, mo[1]) +% sat;
}

noinline fn zssaIndirectCallee(a: u64, b: u64) u64 {
    return (a *% 31) ^ b;
}

noinline fn zssaSignedRangeAndLoopSwitch(x: i32) i64 {
    const base: i64 = switch (x) {
        -100...-10 => 10,
        -9...9 => 20,
        10...100 => 30,
        else => 40,
    };
    var acc: i64 = base;
    sw: switch (@as(i8, @truncate(x & 3))) {
        0 => {
            acc += 1;
            continue :sw 1;
        },
        1 => {
            acc += 2;
            continue :sw 2;
        },
        2 => acc += 3,
        else => acc += 7,
    }
    return acc;
}

noinline fn zssaPackedFieldPtrs(m: *ZssaPackedMeta, fp: u7, used: u1) u8 {
    m.fp = fp;
    m.used = used;
    return @as(u8, m.fp) | (@as(u8, m.used) << 7);
}

test "ZestSSA M7 regressions: vector undef/align, ret_safe gp_agg poison, sret/stack-args, call_indirect, ovf/sat, signed switch, packed ptrs" {
    const data = [4]u64{ 10, 20, 30, 40 };
    try testing.expectEqual(@as(u64, 107), zssaVecUndefAndCond(7, true, &data));
    try testing.expectEqual(@as(u64, 7), zssaVecUndefAndCond(7, false, &data));

    var addr: usize = 0;
    _ = zssaEscapingVecAlign(&addr, 7);
    try testing.expectEqual(@as(usize, 0), addr % 32);

    _ = zssaDirtyStack();
    const sa = zssaRetSafeSmallAgg();
    try testing.expectEqual(@as(u32, 0x1234_5678), sa.a);
    if (std.debug.runtime_safety) {
        try testing.expectEqual(@as(u32, 0xaaaa_aaaa), sa.b);
    }

    const big_res = zssaBigStackArgs(1, 2, 3, 4, 5, 6, 7, 8, 9, .{ .a = 100, .b = 200, .c = 300 });
    try testing.expectEqual(@as(u64, 110), big_res.a);
    try testing.expectEqual(@as(u64, 226), big_res.b);
    try testing.expectEqual(@as(u64, 309), big_res.c);

    const max64: u64 = std.math.maxInt(u64);
    try testing.expectEqual(
        zssaIndirectCallee(max64, 5) +% (max64 +% 5) +% 1 +% @as(u64, @bitCast(@as(i64, -1) *% 5)) +% 0 +% (@as(u32, std.math.maxInt(u32)) +| 5),
        zssaCallIndirectAndOvf(&zssaIndirectCallee, max64, 5),
    );

    try testing.expectEqual(@as(i64, 16), zssaSignedRangeAndLoopSwitch(-12)); // -12 in -100..-10 => 10; (-12 & 3)==0 => +1+2+3=6
    try testing.expectEqual(@as(i64, 25), zssaSignedRangeAndLoopSwitch(1)); // 1 in -9..9 => 20; 1 => +2+3=5
    try testing.expectEqual(@as(i64, 33), zssaSignedRangeAndLoopSwitch(14)); // 14 in 10..100 => 30; 2 => +3
    try testing.expectEqual(@as(i64, 47), zssaSignedRangeAndLoopSwitch(103)); // 103 else => 40; 3 => +7

    var meta: ZssaPackedMeta = .{};
    try testing.expectEqual(@as(u8, 0xab), zssaPackedFieldPtrs(&meta, 0x2b, 1));
    try testing.expectEqual(@as(u7, 0x2b), meta.fp);
    try testing.expectEqual(@as(u1, 1), meta.used);
}

// ============================================================================
// ZestSSA M8 tests: BasicAA + nocapture, LICM, Loop Unswitching, mach_licm
// ============================================================================

const ZssaM8State = struct {
    factor: u64,
    bias: u64,
};

var zssa_m8_captured_ptr: ?*ZssaM8State = null;

noinline fn zssaM8InitNoCapture(st: *ZssaM8State, f: u64, b: u64) void {
    st.factor = f;
    st.bias = b;
}

noinline fn zssaM8CaptureAndSave(st: *ZssaM8State, f: u64, b: u64) void {
    st.factor = f;
    st.bias = b;
    zssa_m8_captured_ptr = st;
}

noinline fn zssaM8MutateCaptured(delta: u64) void {
    if (zssa_m8_captured_ptr) |p| {
        p.factor +%= delta;
    }
}

noinline fn zssaM8NoCaptureLoop(out: []u64, f: u64, b: u64) u64 {
    var st: ZssaM8State = undefined;
    zssaM8InitNoCapture(&st, f, b);
    var acc: u64 = 0;
    for (out, 0..) |*slot, i| {
        // Heap store to `slot.*` does NOT alias non-captured `st` -> `st.factor` & `st.bias` hoist!
        const v = @as(u64, i) *% st.factor +% st.bias;
        slot.* = v;
        acc +%= v;
    }
    return acc;
}

noinline fn zssaM8CapturedLoop(n: usize, f: u64, b: u64) u64 {
    var st: ZssaM8State = undefined;
    zssaM8CaptureAndSave(&st, f, b);
    var acc: u64 = 0;
    var i: usize = 0;
    while (i < n) : (i += 1) {
        // `st` WAS captured into global `zssa_m8_captured_ptr`, so `zssaM8MutateCaptured`
        // mutates `st.factor` on every iteration; LICM MUST NOT hoist `st.factor`!
        acc +%= st.factor +% st.bias;
        zssaM8MutateCaptured(2);
    }
    zssa_m8_captured_ptr = null;
    return acc;
}

noinline fn zssaM8FloatConstAndUnswitch(xs: []const f64, mode_mul: bool) f64 {
    var acc: f64 = 1.25;
    for (xs) |x| {
        if (mode_mul) {
            acc = acc * 0.5 + x * 3.25 - 1.5;
        } else {
            acc = acc + x * 0.25 + 2.75;
        }
    }
    return acc;
}

test "ZestSSA M8 regressions: BasicAA+nocapture, capture-safety negative, float LICM, and loop unswitching" {
    var buf: [6]u64 = undefined;
    const sum_nc = zssaM8NoCaptureLoop(&buf, 7, 3);
    var exp_nc: u64 = 0;
    for (0..buf.len) |i| {
        const v = @as(u64, i) * 7 + 3;
        try testing.expectEqual(v, buf[i]);
        exp_nc += v;
    }
    try testing.expectEqual(exp_nc, sum_nc);

    // Captured slot mutation inside loop: factor is 10, 12, 14, 16; bias = 5 -> (15+17+19+21) = 72.
    try testing.expectEqual(@as(u64, 72), zssaM8CapturedLoop(4, 10, 5));

    // Float constants + loop unswitching for both true and false arms!
    const xs = [_]f64{ 1.0, 2.0, 3.0, 4.0 };
    var exp_t: f64 = 1.25;
    var exp_f: f64 = 1.25;
    for (xs) |x| {
        exp_t = exp_t * 0.5 + x * 3.25 - 1.5;
        exp_f = exp_f + x * 0.25 + 2.75;
    }
    try testing.expectEqual(exp_t, zssaM8FloatConstAndUnswitch(&xs, true));
    try testing.expectEqual(exp_f, zssaM8FloatConstAndUnswitch(&xs, false));

    // Neon M8 #3: pointer comparison in callee (`p == guess`) must mark arg 0 captured!
    try testing.expectEqual(@as(u64, 20), zssaM8CmpCaptureCaller());
}

var zssa_m8_dummy: u64 = 999;

noinline fn zssaM8MatchOrLeak(p: *u64, guess: *u64) *u64 {
    if (p == guess) return guess;
    return &zssa_m8_dummy;
}

noinline fn zssaM8CmpCaptureCaller() u64 {
    var x: u64 = 10;
    const hint: usize = @intFromPtr(&x);
    const alias = zssaM8MatchOrLeak(&x, @ptrFromInt(hint));
    x = 10;
    alias.* = 20;
    return x;
}

// ============================================================================
// ZestSSA M9 tests: SIB addressing, 3-addr LEA/imul_imm, fused zext(load),
// dense jump tables, emitCopyTyped (.error_union & small struct), hole coalescing
// ============================================================================

const ZssaM9Err = error{ BadInput, Overflow };

const ZssaM9Triple = struct {
    a: u32,
    b: u32,
    c: u32,
};

noinline fn zssaM9SibAndLea(xs: []u64, bs: []const u8, k: u64) u64 {
    var sum: u64 = 0;
    var i: usize = 0;
    while (i + 3 < xs.len and i + 3 < bs.len) : (i += 2) {
        // Exercises scale=8 SIB + disp, scale=1 SIB + disp, fused zext(load.i8),
        // lea_scale (*3, *5, *9), imul_imm (*31), and lea_add_imm!
        const v0 = xs[i] *% 3 +% xs[i + 1] *% 5 +% xs[i + 2] *% 9;
        const bsum: u64 = @as(u64, bs[i]) +% @as(u64, bs[i + 1]) *% 31 +% @as(u64, bs[i + 2]);
        xs[i] = v0 +% bsum +% k;
        sum +%= xs[i];
    }
    return sum +% @as(u64, i);
}

noinline fn zssaM9JumpTableNonZeroMin(x: u32) u64 {
    return switch (x) {
        10 => 101,
        11 => 202,
        12 => 303,
        13 => 404,
        14 => 505,
        16...18 => 707,
        else => 999,
    };
}

noinline fn zssaM9TypedCopyEu(t: ZssaM9Triple, fail_mode: u8) ZssaM9Err!i64 {
    const copy: ZssaM9Triple = t;
    if (fail_mode == 1) return error.BadInput;
    if (fail_mode == 2) return error.Overflow;
    return @as(i64, copy.a) * 3 + @as(i64, copy.b) * 5 + @as(i64, copy.c) * 9;
}

test "ZestSSA M9 regressions: SIB+LEA+imul_imm+zext(load), non-zero min jump table, typed error_union/struct copy" {
    var xs = [_]u64{ 1, 2, 3, 4, 5, 6, 7, 8 };
    const bs = [_]u8{ 10, 20, 30, 40, 50, 60, 70, 80 };
    var exp_xs = xs;
    var exp_sum: u64 = 0;
    var i: usize = 0;
    while (i + 3 < exp_xs.len) : (i += 2) {
        const v0 = exp_xs[i] *% 3 +% exp_xs[i + 1] *% 5 +% exp_xs[i + 2] *% 9;
        const bsum: u64 = @as(u64, bs[i]) +% @as(u64, bs[i + 1]) *% 31 +% @as(u64, bs[i + 2]);
        exp_xs[i] = v0 +% bsum +% 17;
        exp_sum +%= exp_xs[i];
    }
    try testing.expectEqual(exp_sum +% @as(u64, i), zssaM9SibAndLea(&xs, &bs, 17));
    try testing.expectEqualSlices(u64, &exp_xs, &xs);

    // Jump table with min_lo = 10, gap at 15, range 16..18, underflow <10, overflow >18!
    try testing.expectEqual(@as(u64, 999), zssaM9JumpTableNonZeroMin(0));
    try testing.expectEqual(@as(u64, 999), zssaM9JumpTableNonZeroMin(9));
    try testing.expectEqual(@as(u64, 101), zssaM9JumpTableNonZeroMin(10));
    try testing.expectEqual(@as(u64, 202), zssaM9JumpTableNonZeroMin(11));
    try testing.expectEqual(@as(u64, 303), zssaM9JumpTableNonZeroMin(12));
    try testing.expectEqual(@as(u64, 404), zssaM9JumpTableNonZeroMin(13));
    try testing.expectEqual(@as(u64, 505), zssaM9JumpTableNonZeroMin(14));
    try testing.expectEqual(@as(u64, 999), zssaM9JumpTableNonZeroMin(15));
    try testing.expectEqual(@as(u64, 707), zssaM9JumpTableNonZeroMin(16));
    try testing.expectEqual(@as(u64, 707), zssaM9JumpTableNonZeroMin(17));
    try testing.expectEqual(@as(u64, 707), zssaM9JumpTableNonZeroMin(18));
    try testing.expectEqual(@as(u64, 999), zssaM9JumpTableNonZeroMin(19));
    try testing.expectEqual(@as(u64, 999), zssaM9JumpTableNonZeroMin(0xffff_ffff));

    // Typed copy on `.error_union` + `.@"struct"` (ok + both error paths!)
    try testing.expectEqual(@as(i64, 10 * 3 + 20 * 5 + 30 * 9), try zssaM9TypedCopyEu(.{ .a = 10, .b = 20, .c = 30 }, 0));
    try testing.expectError(error.BadInput, zssaM9TypedCopyEu(.{ .a = 1, .b = 2, .c = 3 }, 1));
    try testing.expectError(error.Overflow, zssaM9TypedCopyEu(.{ .a = 1, .b = 2, .c = 3 }, 2));

    // Neon M9 #1: comptime fields inside `.auto` structs and tuples must NOT be copied at runtime!
    var arr: [8]ZssaM9TupleWithComptime = .{ .{1}, .{2}, .{3}, .{4}, .{5}, .{6}, .{7}, .{8} };
    const src_t: ZssaM9TupleWithComptime = .{42};
    zssaM9CopyTuple(&arr[0], &src_t);
    try testing.expectEqual(@as(u8, 42), arr[0][0]);
    try testing.expectEqual(@as(u8, 2), arr[1][0]);
    try testing.expectEqual(@as(u8, 3), arr[2][0]);
    try testing.expectEqual(@as(u8, 7), arr[6][0]);
    try testing.expectEqual(@as(u8, 8), arr[7][0]);

    var ds: ZssaM9StructWithComptime = .{ .a = 0, .b = 0 };
    const ss: ZssaM9StructWithComptime = .{ .a = 9, .b = 1234 };
    zssaM9CopyComptimeStruct(&ds, &ss);
    try testing.expectEqual(@as(u8, 9), ds.a);
    try testing.expectEqual(@as(u16, 1234), ds.b);
}

const ZssaM9TupleWithComptime = struct { u8, comptime u64 = 0xdead_beef };
const ZssaM9StructWithComptime = struct { a: u8, comptime tag: u64 = 0xcafe_babe, b: u16 };

noinline fn zssaM9CopyTuple(dst: *ZssaM9TupleWithComptime, src: *const ZssaM9TupleWithComptime) void {
    dst.* = src.*;
}

noinline fn zssaM9CopyComptimeStruct(dst: *ZssaM9StructWithComptime, src: *const ZssaM9StructWithComptime) void {
    dst.* = src.*;
}

noinline fn zssaM10LoopConstBreak(x: *u32) u32 {
    var flag: bool = true;
    _ = &flag;
    while (true) {
        if (flag) break;
        x.* += 1;
    }
    return x.*;
}

noinline fn zssaM10LoopNestedSingleExitConstBreak(x: *u32) u32 {
    var flag: bool = true;
    _ = &flag;
    while (true) {
        const step: u32 = blk: {
            if (flag) break;
            break :blk 7;
        };
        x.* += step;
    }
    return x.*;
}

noinline fn zssaM10LoopNoSelfExitBlock(x: *u32, c: bool) u32 {
    var out: u32 = 0;
    outer: while (true) {
        blk: {
            if (c) {
                out = x.* + 10;
                break :outer;
            } else {
                out = x.* + 20;
                break :outer;
            }
            break :blk;
        }
        x.* += 1;
    }
    return out;
}

fn zssaM10SmallIntFromPtr(p: *const u64) usize {
    return @intFromPtr(p) & 0xff;
}

noinline fn zssaM10CallIntFromPtr(p: *const u64) usize {
    return zssaM10SmallIntFromPtr(p) +% 1;
}

noinline fn zssaM10ByteSwap16(v: u16) u16 {
    return @byteSwap(v);
}

noinline fn zssaM10ByteSwap32(v: u32) u32 {
    return @byteSwap(v);
}

noinline fn zssaM10ByteSwap64(v: u64) u64 {
    return @byteSwap(v);
}

noinline fn zssaM10LargeSwitch(tag: u16) u64 {
    return switch (tag) {
        0 => 1000,
        1 => 1001,
        2 => 1002,
        3 => 1003,
        4 => 1004,
        5 => 1005,
        6 => 1006,
        7 => 1007,
        8 => 1008,
        9 => 1009,
        10 => 1010,
        11 => 1011,
        12 => 1012,
        13 => 1013,
        14 => 1014,
        15 => 1015,
        16 => 1016,
        17 => 1017,
        18 => 1018,
        19 => 1019,
        20 => 1020,
        21 => 1021,
        22 => 1022,
        23 => 1023,
        24 => 1024,
        25 => 1025,
        26 => 1026,
        27 => 1027,
        28 => 1028,
        29 => 1029,
        30 => 1030,
        31 => 1031,
        32 => 1032,
        33 => 1033,
        34 => 1034,
        35 => 1035,
        36 => 1036,
        37 => 1037,
        38 => 1038,
        39 => 1039,
        40 => 1040,
        41 => 1041,
        42 => 1042,
        43 => 1043,
        44 => 1044,
        45 => 1045,
        46 => 1046,
        47 => 1047,
        48 => 1048,
        49 => 1049,
        50 => 1050,
        51 => 1051,
        52 => 1052,
        53 => 1053,
        54 => 1054,
        55 => 1055,
        56 => 1056,
        57 => 1057,
        58 => 1058,
        59 => 1059,
        60 => 1060,
        61 => 1061,
        62 => 1062,
        63 => 1063,
        64 => 1064,
        65 => 1065,
        66 => 1066,
        67 => 1067,
        68 => 1068,
        69 => 1069,
        70 => 1070,
        71 => 1071,
        72 => 1072,
        73 => 1073,
        74 => 1074,
        75 => 1075,
        76 => 1076,
        77 => 1077,
        78 => 1078,
        79 => 1079,
        80 => 1080,
        else => 9999,
    };
}

test "ZestSSA M10 regressions: loop block-flatten liveness invariant, int_from_ptr & byte_swap" {
    var x: u32 = 5;
    try testing.expectEqual(@as(u32, 5), zssaM10LoopConstBreak(&x));
    try testing.expectEqual(@as(u32, 5), zssaM10LoopNestedSingleExitConstBreak(&x));
    try testing.expectEqual(@as(u32, 15), zssaM10LoopNoSelfExitBlock(&x, true));
    try testing.expectEqual(@as(u32, 25), zssaM10LoopNoSelfExitBlock(&x, false));
    try testing.expectEqual(@as(u32, 5), x);

    var val: u64 = 0x1234;
    try testing.expectEqual((@intFromPtr(&val) & 0xff) +% 1, zssaM10CallIntFromPtr(&val));
    try testing.expectEqual(@as(u16, 0x3412), zssaM10ByteSwap16(0x1234));
    try testing.expectEqual(@as(u32, 0x7856_3412), zssaM10ByteSwap32(0x1234_5678));
    try testing.expectEqual(@as(u64, 0xefcd_ab89_6745_2301), zssaM10ByteSwap64(0x0123_4567_89ab_cdef));
    try testing.expectEqual(@as(u64, 1000), zssaM10LargeSwitch(0));
    try testing.expectEqual(@as(u64, 1065), zssaM10LargeSwitch(65));
    try testing.expectEqual(@as(u64, 1080), zssaM10LargeSwitch(80));
    try testing.expectEqual(@as(u64, 9999), zssaM10LargeSwitch(81));
    try testing.expectEqual(@as(u64, 9999), zssaM10LargeSwitch(500));

    // Neon M10 #1: compile-time/runtime check for noreturn dbg_inline_block in ReleaseSafe
    const fn_ptr: *const fn (bool, u32) u32 = &zssaM10NoReturnDbgInline;
    try testing.expect(@intFromPtr(fn_ptr) != 0);
}

inline fn zssaM10InlineDie(c: bool) noreturn {
    if (c) @trap() else unreachable;
}

noinline fn zssaM10NoReturnDbgInline(c: bool, y: u32) u32 {
    var flag: bool = true;
    _ = &flag;
    const x: u32 = blk: {
        if (flag) zssaM10InlineDie(c) else break :blk y +% 7;
    };
    return x +% 1;
}

// ============================================================================
// ZestSSA HashMap Push Regression Tests
// (mulx/mul_wide, rorx, u8 >= 128 sign-bit test, nocapture alloc_root + negative
// capture escapes, null-ptr LHS/RHS fold, LCSSA unswitch, pure sinking,
// derived ptr_add phi elim, diamond jump threading, cmp_mem / cmp_sib)
// ============================================================================

noinline fn zssaHmMum(a: u64, b: u64) u64 {
    const r: u128 = @as(u128, a) * @as(u128, b);
    return @as(u64, @truncate(r)) ^ @as(u64, @truncate(r >> 64));
}

noinline fn zssaHmMumSquare(a: u64) u64 {
    const r: u128 = @as(u128, a) * @as(u128, a);
    return @as(u64, @truncate(r)) ^ @as(u64, @truncate(r >> 64));
}

noinline fn zssaHmRotates32(x: u32) u32 {
    const a = std.math.rotl(u32, x, 1);
    const b = std.math.rotr(u32, a, 7);
    const c = std.math.rotl(u32, b, 16);
    const d = std.math.rotr(u32, c, 31);
    return d;
}

noinline fn zssaHmRotates64(x: u64) u64 {
    const a = std.math.rotl(u64, x, 32);
    const b = std.math.rotr(u64, a, 1);
    const c = std.math.rotl(u64, b, 63);
    const d = std.math.rotr(u64, c, 19);
    return d;
}

noinline fn zssaHmU8SignBitThresholds(b: u8) u32 {
    var mask: u32 = 0;
    if (b >= 128) mask |= 1 << 0;
    if (b < 128) mask |= 1 << 1;
    if (b > 127) mask |= 1 << 2;
    if (b <= 127) mask |= 1 << 3;
    if (128 <= b) mask |= 1 << 4;
    if (128 > b) mask |= 1 << 5;
    if (127 < b) mask |= 1 << 6;
    if (127 >= b) mask |= 1 << 7;
    return mask;
}

const ZssaHmBox = struct {
    val: u64,
    extra: u32,
};

var zssa_hm_escaped_ptr: ?*ZssaHmBox = null;

noinline fn zssaHmNoCaptureTryHelper(self: *ZssaHmBox, fail: bool) error{Boom}!void {
    const local_copy = self;
    if (fail) return error.Boom;
    local_copy.val +%= 1;
}

noinline fn zssaHmEscapingAllocStoreHelper(self: *ZssaHmBox) void {
    var tmp: *ZssaHmBox = self;
    const p: *const *ZssaHmBox = &tmp;
    zssa_hm_escaped_ptr = p.*;
}

noinline fn zssaHmMutateEscaped() void {
    if (zssa_hm_escaped_ptr) |p| {
        p.val = 0xdead_beef;
    }
}

noinline fn zssaHmNegativeCaptureTest(initial: u64) u64 {
    var box: ZssaHmBox = .{ .val = initial, .extra = 7 };
    zssa_hm_escaped_ptr = null;
    zssaHmEscapingAllocStoreHelper(&box);
    var acc: u64 = 0;
    for (0..4) |i| {
        if (i == 2) zssaHmMutateEscaped();
        acc +%= box.val;
    }
    zssa_hm_escaped_ptr = null;
    return acc;
}

noinline fn zssaHmNullPtrCmp(p: ?*const u64) u32 {
    var mask: u32 = 0;
    if (p == null) mask |= 1;
    if (p != null) mask |= 2;
    if (null == p) mask |= 4;
    if (null != p) mask |= 8;
    return mask;
}

noinline fn zssaHmLcssaUnswitch(n: usize, cond: bool, step: u64) u64 {
    var acc: u64 = 10;
    for (0..n) |i| {
        if (cond) {
            acc +%= i +% step;
        } else {
            acc +%= (i *% 3) ^ step;
        }
    }
    return acc *% 2 +% 5;
}

noinline fn zssaHmCmpSibBothSides(
    arr_u64: []const u64,
    arr_i32: []const i32,
    arr_u16: []const u16,
    arr_u8: []const u8,
    k64: u64,
    k32: i32,
    k16: u16,
    k8: u8,
) u64 {
    var hits: u64 = 0;
    for (0..arr_u64.len) |i| {
        // Both reg-vs-mem and mem-vs-reg orientations for all relational operators!
        if (k64 == arr_u64[i]) hits +%= 1;
        if (arr_u64[i] < k64) hits +%= 2;
        if (k64 < arr_u64[i]) hits +%= 4;
        if (arr_u64[i] >= k64) hits +%= 8;
        if (arr_i32[i] < k32) hits +%= 16;
        if (k32 <= arr_i32[i]) hits +%= 32;
        if (arr_u16[i] > k16) hits +%= 64;
        if (k16 >= arr_u16[i]) hits +%= 128;
        if (arr_u8[i] != k8) hits +%= 256;
        if (k8 < arr_u8[i]) hits +%= 512;
    }
    return hits;
}

test "ZestSSA HashMap push regressions: mulx, rorx, u8 sign-bit, nocapture escape, null-ptr, LCSSA unswitch, cmp_sib" {
    // 1. Wide multiply (mulx / mul_wide_u) edge cases
    try testing.expectEqual(@as(u64, 0), zssaHmMum(0, 0));
    try testing.expectEqual(@as(u64, 0), zssaHmMum(0, std.math.maxInt(u64)));
    try testing.expectEqual(@as(u64, 1), zssaHmMum(1, 1));
    const max64: u64 = std.math.maxInt(u64);
    const max_sq: u128 = @as(u128, max64) * @as(u128, max64);
    try testing.expectEqual(
        @as(u64, @truncate(max_sq)) ^ @as(u64, @truncate(max_sq >> 64)),
        zssaHmMumSquare(max64),
    );
    try testing.expectEqual(
        @as(u64, @truncate(max_sq)) ^ @as(u64, @truncate(max_sq >> 64)),
        zssaHmMum(max64, max64),
    );
    const a_w: u64 = 0xe7037ed1a0b428db;
    const b_w: u64 = 0x1ff5c2923a788d2c;
    const ab_w: u128 = @as(u128, a_w) * @as(u128, b_w);
    try testing.expectEqual(
        @as(u64, @truncate(ab_w)) ^ @as(u64, @truncate(ab_w >> 64)),
        zssaHmMum(a_w, b_w),
    );

    // 2. 32-bit and 64-bit constant rotates (rorx)
    const r32_in: u32 = 0xdead_beef;
    const r32_exp = std.math.rotr(u32, std.math.rotl(u32, std.math.rotr(u32, std.math.rotl(u32, r32_in, 1), 7), 16), 31);
    try testing.expectEqual(r32_exp, zssaHmRotates32(r32_in));
    const r64_in: u64 = 0x0123_4567_89ab_cdef;
    const r64_exp = std.math.rotr(u64, std.math.rotl(u64, std.math.rotr(u64, std.math.rotl(u64, r64_in, 32), 1), 63), 19);
    try testing.expectEqual(r64_exp, zssaHmRotates64(r64_in));

    // 3. Exhaustive u8 >= 128 / < 128 / > 127 / <= 127 across all 256 values
    for (0..256) |v| {
        const b: u8 = @intCast(v);
        const expected: u32 = if (b >= 128)
            ((1 << 0) | (1 << 2) | (1 << 4) | (1 << 6))
        else
            ((1 << 1) | (1 << 3) | (1 << 5) | (1 << 7));
        try testing.expectEqual(expected, zssaHmU8SignBitThresholds(b));
    }

    // 4. nocapture positive (`try` + local alias) and negative (escaped local alloc MUST NOT hoist stale load!)
    var box: ZssaHmBox = .{ .val = 10, .extra = 1 };
    try zssaHmNoCaptureTryHelper(&box, false);
    try testing.expectEqual(@as(u64, 11), box.val);
    try testing.expectError(error.Boom, zssaHmNoCaptureTryHelper(&box, true));
    // Iterations 0,1 read 42; iteration 2 mutates via escaped ptr to 0xdead_beef; iterations 2,3 read 0xdead_beef!
    try testing.expectEqual(@as(u64, 42 + 42 + 0xdead_beef + 0xdead_beef), zssaHmNegativeCaptureTest(42));

    // 5. Null-pointer LHS/RHS comparison
    const dummy: u64 = 123;
    try testing.expectEqual(@as(u32, 1 | 4), zssaHmNullPtrCmp(null));
    try testing.expectEqual(@as(u32, 2 | 8), zssaHmNullPtrCmp(&dummy));

    // 6. LCSSA-on-demand unswitching (empty, true, false)
    try testing.expectEqual(@as(u64, 25), zssaHmLcssaUnswitch(0, true, 7));
    try testing.expectEqual(@as(u64, 25), zssaHmLcssaUnswitch(0, false, 7));
    var exp_t: u64 = 10;
    var exp_f: u64 = 10;
    for (0..17) |i| {
        exp_t +%= i +% 7;
        exp_f +%= (i *% 3) ^ 7;
    }
    try testing.expectEqual(exp_t *% 2 +% 5, zssaHmLcssaUnswitch(17, true, 7));
    try testing.expectEqual(exp_f *% 2 +% 5, zssaHmLcssaUnswitch(17, false, 7));

    // 7. Memory-operand cmp (`br_if_icmp_mem` / `br_if_icmp_sib`) signed & unsigned both orientations
    const a64 = [_]u64{ 0, 5, 10, std.math.maxInt(u64) };
    const a32 = [_]i32{ std.math.minInt(i32), -1, 0, 100 };
    const a16 = [_]u16{ 0, 1000, 32768, 65535 };
    const a8 = [_]u8{ 0, 127, 128, 255 };
    var exp_hits: u64 = 0;
    for (0..4) |i| {
        if (10 == a64[i]) exp_hits +%= 1;
        if (a64[i] < 10) exp_hits +%= 2;
        if (10 < a64[i]) exp_hits +%= 4;
        if (a64[i] >= 10) exp_hits +%= 8;
        if (a32[i] < 0) exp_hits +%= 16;
        if (0 <= a32[i]) exp_hits +%= 32;
        if (a16[i] > 1000) exp_hits +%= 64;
        if (1000 >= a16[i]) exp_hits +%= 128;
        if (a8[i] != 128) exp_hits +%= 256;
        if (128 < a8[i]) exp_hits +%= 512;
    }
    try testing.expectEqual(exp_hits, zssaHmCmpSibBothSides(&a64, &a32, &a16, &a8, 10, 0, 1000, 128));

    // 8. Neon #2 regression: type-punned local alloc ptr_cast + ptrFromInt MUST capture!
    try testing.expectEqual(@as(u64, 77 + 77 + 0xdead_beef + 0xdead_beef), zssaHmNeonPunnedPtrCaptureTest(77));
}

noinline fn zssaHmNeonPunnedPtrEscape(self: *ZssaHmBox, xor_mask: usize) void {
    var local: *ZssaHmBox = self;
    const punned: usize = @as(*const usize, @ptrCast(&local)).*;
    zssa_hm_escaped_ptr = @ptrFromInt(punned ^ xor_mask);
}

noinline fn zssaHmNeonPunnedPtrCaptureTest(initial: u64) u64 {
    var box: ZssaHmBox = .{ .val = initial, .extra = 9 };
    zssa_hm_escaped_ptr = null;
    zssaHmNeonPunnedPtrEscape(&box, 0);
    var acc: u64 = 0;
    for (0..4) |i| {
        if (i == 2) zssaHmMutateEscaped();
        acc +%= box.val;
    }
    zssa_hm_escaped_ptr = null;
    return acc;
}

const NeonF1Union = union(enum) { a: u32, b: u64 };

noinline fn neonF1EarlyExitUnionHoist(cond: bool, flag: bool) u32 {
    var x: u32 = 1;
    var acc: u32 = 0;
    outer: {
        const u: NeonF1Union = u_blk: {
            if (cond) break :outer;
            if (flag) break :u_blk .{ .a = 42 };
            break :u_blk .{ .b = 100 };
        };
        x = 999; // MUST NOT be hoisted before `u_blk` (would corrupt `x` when `cond == true`)!
        switch (u) {
            .a => |v| acc +%= v,
            .b => |v| acc +%= @truncate(v),
        }
    }
    return x +% acc;
}

noinline fn neonF2SwapPostIncSideEffect(a: [*]align(8) u8, b: [*]align(8) u8, side_flag: *u32) void {
    var i: usize = 0;
    while (i < 16) : ({
        side_flag.* = 77;
        i +%= 1;
    }) {
        const tmp = a[i];
        a[i] = b[i];
        b[i] = tmp;
    }
}

test "Neon ReleaseSafe beat-LLVM regressions: early-exit union hoist (F1) & swap post_inc side effect (F2)" {
    // F1: When `cond == true`, `break :outer` skips `x = 999`, so must return 1!
    try testing.expectEqual(@as(u32, 1), neonF1EarlyExitUnionHoist(true, true));
    try testing.expectEqual(@as(u32, 999 + 42), neonF1EarlyExitUnionHoist(false, true));
    try testing.expectEqual(@as(u32, 999 + 100), neonF1EarlyExitUnionHoist(false, false));

    // F2: Single-store side effect in `post_inc` MUST NOT be silently dropped by `swap_widen`!
    var a: [16]u8 align(8) = @splat(1);
    var b: [16]u8 align(8) = @splat(2);
    var flag: u32 = 0;
    neonF2SwapPostIncSideEffect(&a, &b, &flag);
    try testing.expectEqual(@as(u32, 77), flag);
    try testing.expectEqual(@as(u8, 2), a[0]);
    try testing.expectEqual(@as(u8, 1), b[15]);
}

// ============================================================================
// Post-range SSA Auto-Vectorizer (`zest_ssa/vec_loop.zig`) Runtime Suite
// ============================================================================

noinline fn vecSumU64(data: []const u64, init_acc: u64) u64 {
    var acc: u64 = init_acc;
    var i: usize = 0;
    while (i < data.len) : (i += 1) acc +%= data[i];
    return acc;
}

noinline fn vecSumU32(data: []const u32, init_acc: u32) u32 {
    var acc: u32 = init_acc;
    var i: usize = 0;
    while (i < data.len) : (i += 1) acc +%= data[i];
    return acc;
}

noinline fn vecSumU16(data: []const u16, init_acc: u16) u16 {
    var acc: u16 = init_acc;
    var i: usize = 0;
    while (i < data.len) : (i += 1) acc +%= data[i];
    return acc;
}

noinline fn vecSumU8(data: []const u8, init_acc: u8) u8 {
    var acc: u8 = init_acc;
    var i: usize = 0;
    while (i < data.len) : (i += 1) acc +%= data[i];
    return acc;
}

noinline fn vecXorU64(data: []const u64, init_acc: u64) u64 {
    var acc: u64 = init_acc;
    var i: usize = 0;
    while (i < data.len) : (i += 1) acc ^= data[i];
    return acc;
}

noinline fn vecOrU32(data: []const u32, init_acc: u32) u32 {
    var acc: u32 = init_acc;
    var i: usize = 0;
    while (i < data.len) : (i += 1) acc |= data[i];
    return acc;
}

noinline fn vecAndU16(data: []const u16, init_acc: u16) u16 {
    var acc: u16 = init_acc;
    var i: usize = 0;
    while (i < data.len) : (i += 1) acc &= data[i];
    return acc;
}

noinline fn vecAndU8(data: []const u8, init_acc: u8) u8 {
    var acc: u8 = init_acc;
    var i: usize = 0;
    while (i < data.len) : (i += 1) acc &= data[i];
    return acc;
}

noinline fn vecDotI32(a: []const i32, b: []const i32) i32 {
    const n = @min(a.len, b.len);
    var acc: i32 = 0;
    var i: usize = 0;
    while (i < n) : (i += 1) acc +%= a[i] *% b[i];
    return acc;
}

noinline fn vecAxpyF64(dst: []f64, a: []const f64, b: []const f64, scale: f64) void {
    const n = @min(dst.len, @min(a.len, b.len));
    var i: usize = 0;
    while (i < n) : (i += 1) dst[i] = a[i] * scale + b[i];
}

noinline fn vecAxpyF32(dst: []f32, a: []const f32, b: []const f32, scale: f32) void {
    const n = @min(dst.len, @min(a.len, b.len));
    var i: usize = 0;
    while (i < n) : (i += 1) dst[i] = a[i] * scale - b[i];
}

noinline fn vecAddMapU32(dst: []u32, a: []const u32, b: []const u32) void {
    const n = @min(dst.len, @min(a.len, b.len));
    var i: usize = 0;
    while (i < n) : (i += 1) dst[i] = a[i] +% b[i];
}

noinline fn vecCopyAddOneU32(dst: []u32, src: []const u32) void {
    const n = @min(dst.len, src.len);
    var i: usize = 0;
    while (i < n) : (i += 1) dst[i] = src[i] +% 1;
}

noinline fn vecStrictFloatSum(data: []const f64) f64 {
    var acc: f64 = 0.0;
    var i: usize = 0;
    while (i < data.len) : (i += 1) acc += data[i];
    return acc;
}

test "ZestSSA vec_loop: reductions (u8..u64, add/xor/or/and, i32 dot), f32/f64 AXPY, overlap safety, strict float sum" {
    var d64: [70]u64 = undefined;
    var d32: [70]u32 = undefined;
    var d16: [70]u16 = undefined;
    var d8: [70]u8 = undefined;
    var a32: [70]i32 = undefined;
    var b32: [70]i32 = undefined;
    for (0..70) |i| {
        d64[i] = @as(u64, i) *% 0x9e3779b97f4a7c15 +% 0x123456789abcdef1;
        d32[i] = @truncate(d64[i]);
        d16[i] = @truncate((d64[i] >> 7) | 0x5501);
        d8[i] = @truncate((d64[i] >> 13) | 0x05);
        a32[i] = @as(i32, @intCast(i)) * 17 - 500;
        b32[i] = @as(i32, @intCast(i)) * -13 + 211;
    }

    // Test every length 0..70 (hits 0-trip, scalar-only, 1x vector, 4x vector + cleanup + scalar tail!)
    for (0..71) |len| {
        var r64: u64 = 0xdeadbeef_cafebabe;
        var r32: u32 = 0x12345678;
        var r16: u16 = 0xabcd;
        var r8: u8 = 0x5a;
        var rx64: u64 = 0xf00d_cafe;
        var ro32: u32 = 0x0000_0003;
        var ra16: u16 = 0xffff;
        var ra8: u8 = 0xff;
        var rdot: i32 = 0;
        for (0..len) |i| {
            r64 +%= d64[i];
            r32 +%= d32[i];
            r16 +%= d16[i];
            r8 +%= d8[i];
            rx64 ^= d64[i];
            ro32 |= d32[i];
            ra16 &= d16[i];
            ra8 &= d8[i];
            rdot +%= a32[i] *% b32[i];
        }
        try testing.expectEqual(r64, vecSumU64(d64[0..len], 0xdeadbeef_cafebabe));
        try testing.expectEqual(r32, vecSumU32(d32[0..len], 0x12345678));
        try testing.expectEqual(r16, vecSumU16(d16[0..len], 0xabcd));
        try testing.expectEqual(r8, vecSumU8(d8[0..len], 0x5a));
        try testing.expectEqual(rx64, vecXorU64(d64[0..len], 0xf00d_cafe));
        try testing.expectEqual(ro32, vecOrU32(d32[0..len], 0x0000_0003));
        try testing.expectEqual(ra16, vecAndU16(d16[0..len], 0xffff));
        try testing.expectEqual(ra8, vecAndU8(d8[0..len], 0xff));
        try testing.expectEqual(rdot, vecDotI32(a32[0..len], b32[0..len]));
    }

    // f64 and f32 elementwise AXPY (bit-exact IEEE-754)
    var fa64: [45]f64 = undefined;
    var fb64: [45]f64 = undefined;
    var fd64: [45]f64 = undefined;
    var fa32: [45]f32 = undefined;
    var fb32: [45]f32 = undefined;
    var fd32: [45]f32 = undefined;
    for (0..45) |i| {
        const fi: f64 = @floatFromInt(i);
        fa64[i] = fi * 1.375 - 12.25;
        fb64[i] = -fi * 0.625 + 3.5;
        fa32[i] = @floatCast(fa64[i]);
        fb32[i] = @floatCast(fb64[i]);
    }
    for (0..46) |len| {
        vecAxpyF64(fd64[0..len], fa64[0..len], fb64[0..len], 2.75);
        vecAxpyF32(fd32[0..len], fa32[0..len], fb32[0..len], 1.625);
        for (0..len) |i| {
            const exp64: f64 = fa64[i] * 2.75 + fb64[i];
            const exp32: f32 = fa32[i] * 1.625 - fb32[i];
            try testing.expectEqual(@as(u64, @bitCast(exp64)), @as(u64, @bitCast(fd64[i])));
            try testing.expectEqual(@as(u32, @bitCast(exp32)), @as(u32, @bitCast(fd32[i])));
        }
    }

    // Overlapping & in-place map safety:
    // 1. Backward RAW dependence `buf[1..41] = buf[0..40] + 1` (recurrence! MUST take scalar path!)
    var ov: [48]u32 = undefined;
    var ov_ref: [48]u32 = undefined;
    for (0..48) |i| {
        ov[i] = @intCast(i * 3 + 1);
        ov_ref[i] = @intCast(i * 3 + 1);
    }
    vecCopyAddOneU32(ov[1..41], ov[0..40]);
    for (0..40) |i| ov_ref[1 + i] = ov_ref[i] +% 1;
    try testing.expectEqualSlices(u32, &ov_ref, &ov);

    // 2. Forward overlap `buf[0..40] = buf[1..41] + 1`
    for (0..48) |i| {
        ov[i] = @intCast(i * 5 + 2);
        ov_ref[i] = @intCast(i * 5 + 2);
    }
    vecCopyAddOneU32(ov[0..40], ov[1..41]);
    for (0..40) |i| ov_ref[i] = ov_ref[1 + i] +% 1;
    try testing.expectEqualSlices(u32, &ov_ref, &ov);

    // 3. In-place `dst == a`: `buf[0..40] = buf[0..40] +% other[0..40]` (safe to vectorize!)
    for (0..48) |i| {
        ov[i] = @intCast(i * 7 + 3);
        ov_ref[i] = @intCast(i * 7 + 3);
    }
    vecAddMapU32(ov[0..40], ov[0..40], d32[0..40]);
    for (0..40) |i| ov_ref[i] = ov_ref[i] +% d32[i];
    try testing.expectEqualSlices(u32, &ov_ref, &ov);

    // 4. Strict IEEE-754 float reduction MUST NOT reassociate!
    // Left-to-right: (((0.0 + 1e16) + 1.0) + ... + 1.0) + (-1e16) == 0.0 (1.0 absorbed by 1e16).
    // Reassociated vector lanes would sum the 1.0s separately and return non-zero!
    var fstrict: [32]f64 = @splat(1.0);
    fstrict[0] = 1e16;
    fstrict[31] = -1e16;
    try testing.expectEqual(@as(f64, 0.0), vecStrictFloatSum(&fstrict));
}

noinline fn neonUnrollNestedLoopInConstTrip(n: usize) usize {
    var acc: usize = 0;
    for (0..4) |outer| {
        for (0..n) |j| {
            acc +%= j +% outer;
        }
    }
    return acc;
}

test "Neon zest-2m3.3 regression: nested loop inside 1..8 const-trip outer loop in ReleaseSafe/ReleaseFast" {
    try testing.expectEqual(@as(usize, 0), neonUnrollNestedLoopInConstTrip(0));
    try testing.expectEqual(@as(usize, 0 + 1 + 2 + 3), neonUnrollNestedLoopInConstTrip(1));
    // outer in 0..4, j in 0..10: 4*(45) + 10*(0+1+2+3) = 180 + 60 = 240
    try testing.expectEqual(@as(usize, 240), neonUnrollNestedLoopInConstTrip(10));
}

noinline fn fmaScalarF64(a: f64, b: f64, c: f64) f64 {
    return @mulAdd(f64, a, b, c);
}

noinline fn fmaScalarF32(a: f32, b: f32, c: f32) f32 {
    return @mulAdd(f32, a, b, c);
}

noinline fn fmaReuseOperandsF64(a: f64, b: f64, c: f64) f64 {
    // Tests tied-operand safety when inputs are also live after `@mulAdd` or aliased (a*a + a).
    const x = @mulAdd(f64, a, b, c);
    const y = @mulAdd(f64, a, a, a);
    return x + y + a + b + c;
}

noinline fn vexMixedMatMulStep(a: []const f32, b: []const f32, c: []f32, n: usize) f32 {
    var acc_total: f32 = 0.0;
    for (0..n) |i| {
        const ai = a[i];
        const row = c[0..n];
        for (0..n) |j| {
            row[j] += ai * b[j];
        }
        acc_total += row[i] * 0.5 - @as(f32, @floatFromInt(i & 15));
    }
    return acc_total;
}

noinline fn u64ToFloatMixed(x: u64) f64 {
    const small: f64 = @floatFromInt(x & 15);
    const full: f64 = @floatFromInt(x);
    return full + small;
}

noinline fn branchlessLowerBound(haystack: []const u64, key: u64) usize {
    var lo: usize = 0;
    var len: usize = haystack.len;
    while (len > 0) {
        const half = len >> 1;
        const mid = lo + half;
        if (haystack[mid] < key) {
            lo = mid + 1;
            len -= half + 1;
        } else {
            len = half;
        }
    }
    return lo;
}

noinline fn branchlessDiamondClamp(x: u64, limit: u64) u64 {
    const a: u64 = if (x > limit) x - limit else 0;
    const b: u64 = if (a > 7) a + 3 else 7;
    return b;
}

test "zest-2m3.5: exact single-rounding FMA, VEX scalar+AVX2 mix, u64->f64 narrowing, and cmov binary search" {
    // 1. Exact IEEE-754 single-rounding FMA (differs from 2-rounding a*b + c!).
    //    (1 + 2^-27) * (1 - 2^-27) = 1 - 2^-54; 2-rounding rounds product to 1.0 so (a*b)-1 == 0.0,
    //    whereas single-rounding FMA returns exact -2^-54!
    {
        const a64: f64 = 1.0 + 0x1p-27;
        const b64: f64 = 1.0 - 0x1p-27;
        const got64 = fmaScalarF64(a64, b64, -1.0);
        try testing.expectEqual(@as(u64, @bitCast(@as(f64, -0x1p-54))), @as(u64, @bitCast(got64)));

        const a32: f32 = 1.0 + 0x1p-12;
        const b32: f32 = 1.0 - 0x1p-12;
        const got32 = fmaScalarF32(a32, b32, -1.0);
        try testing.expectEqual(@as(u32, @bitCast(@as(f32, -0x1p-24))), @as(u32, @bitCast(got32)));

        try testing.expectEqual(@as(f64, (2.5 * 3.0 + 4.0) + (2.5 * 2.5 + 2.5) + 2.5 + 3.0 + 4.0), fmaReuseOperandsF64(2.5, 3.0, 4.0));
    }

    // 2. Mixed AVX2 inner loop + VEX scalar FP outer loop.
    {
        var a: [35]f32 = undefined;
        var b: [35]f32 = undefined;
        var c: [35]f32 = @splat(0.0);
        var c_ref: [35]f32 = @splat(0.0);
        for (0..35) |i| {
            a[i] = @as(f32, @floatFromInt(i + 1)) * 0.25;
            b[i] = @as(f32, @floatFromInt(35 - i)) * 0.125;
        }
        const got = vexMixedMatMulStep(&a, &b, &c, 35);
        var exp: f32 = 0.0;
        for (0..35) |i| {
            for (0..35) |j| c_ref[j] += a[i] * b[j];
            exp += c_ref[i] * 0.5 - @as(f32, @floatFromInt(i & 15));
        }
        try testing.expectEqual(@as(u32, @bitCast(exp)), @as(u32, @bitCast(got)));
        try testing.expectEqualSlices(f32, &c_ref, &c);
    }

    // 3. Range-narrowed `u64 & 15 -> f64` alongside full high-bit `u64 -> f64` (exact round-to-odd!).
    {
        const hi: u64 = (@as(u64, 1) << 63) + 0x1234_5678_9abc;
        const exp_hi: f64 = @as(f64, @floatFromInt(hi)) + @as(f64, @floatFromInt(hi & 15));
        try testing.expectEqual(@as(u64, @bitCast(exp_hi)), @as(u64, @bitCast(u64ToFloatMixed(hi))));
        // Exact tie-to-even with sticky bit at bit 0 when bit 63 is set!
        const sticky: u64 = (@as(u64, 1) << 63) | (1 << 10) | 1;
        const exp_sticky: f64 = @as(f64, @floatFromInt(sticky)) + 1.0;
        try testing.expectEqual(@as(u64, @bitCast(exp_sticky)), @as(u64, @bitCast(u64ToFloatMixed(sticky))));
    }

    // 4. Branchless cmov binary search & diamond clamp.
    {
        const sorted = [_]u64{ 2, 5, 8, 12, 19, 25, 31, 44, 58, 72, 99, 120, 255 };
        try testing.expectEqual(@as(usize, 0), branchlessLowerBound(&sorted, 0));
        try testing.expectEqual(@as(usize, 0), branchlessLowerBound(&sorted, 2));
        try testing.expectEqual(@as(usize, 4), branchlessLowerBound(&sorted, 19));
        try testing.expectEqual(@as(usize, 5), branchlessLowerBound(&sorted, 20));
        try testing.expectEqual(@as(usize, sorted.len), branchlessLowerBound(&sorted, 999));

        try testing.expectEqual(@as(u64, 7), branchlessDiamondClamp(10, 15));
        try testing.expectEqual(@as(u64, 7), branchlessDiamondClamp(20, 15));
        try testing.expectEqual(@as(u64, 18), branchlessDiamondClamp(30, 15));
    }
}

noinline fn bitmaskSwitchWsOnly(c: u8) u32 {
    return switch (c) {
        ' ', '\t', '\n', '\r' => 1,
        else => 0,
    };
}

noinline fn bitmaskSwitchLexerStyle(c: u8) u32 {
    return switch (c) {
        '/' => 2,
        ' ', '\t', '\n', '\r' => 1,
        else => 0,
    };
}

noinline fn bitmaskSwitchU64(x: u64) u32 {
    return switch (x) {
        3, 9, 17, 63 => 1,
        else => 0,
    };
}

noinline fn sparseJsonTokenSwitch(c: u8) u32 {
    return switch (c) {
        '"' => 1,
        '-', '0'...'9' => 2,
        't' => 3,
        'f' => 4,
        'n' => 5,
        '[' => 6,
        '{' => 7,
        else => 0,
    };
}

const MiniParser = struct {
    src: []const u8,
    pos: usize = 0,

    fn skipWs(self: *MiniParser) void {
        while (self.pos < self.src.len) : (self.pos += 1) {
            switch (self.src[self.pos]) {
                ' ', '\t', '\n', '\r' => {},
                else => return,
            }
        }
    }

    fn expectWord(self: *MiniParser, lit: []const u8) error{Bad}!void {
        if (self.src.len - self.pos < lit.len) return error.Bad;
        for (lit, 0..) |ch, i| {
            if (self.src[self.pos + i] != ch) return error.Bad;
        }
        self.pos += lit.len;
    }

    fn parseNum(self: *MiniParser) error{Bad}!u64 {
        var acc: u64 = 0;
        var n: usize = 0;
        while (self.pos < self.src.len) {
            const c = self.src[self.pos];
            if (c < '0' or c > '9') break;
            acc = acc *% 10 +% (c - '0');
            self.pos += 1;
            n += 1;
        }
        if (n == 0) return error.Bad;
        return acc;
    }

    noinline fn run(self: *MiniParser) error{Bad}!u64 {
        self.skipWs();
        try self.expectWord("val=");
        self.skipWs();
        return try self.parseNum();
    }
};

test "zest-2m3.7: bitmask bt switches, sparse jump tables, and leaf error-helper inlining + pos tracking" {
    // 1. Exhaustive 0..255 check on bitmask switches (especially values >= 64 whose `c & 63` aliases a set bit!).
    for (0..256) |i| {
        const c: u8 = @intCast(i);
        const exp_ws: u32 = if (c == ' ' or c == '\t' or c == '\n' or c == '\r') 1 else 0;
        try testing.expectEqual(exp_ws, bitmaskSwitchWsOnly(c));
        const exp_lex: u32 = if (c == '/') 2 else exp_ws;
        try testing.expectEqual(exp_lex, bitmaskSwitchLexerStyle(c));
        const exp_tok: u32 = switch (c) {
            '"' => 1,
            '-', '0'...'9' => 2,
            't' => 3,
            'f' => 4,
            'n' => 5,
            '[' => 6,
            '{' => 7,
            else => 0,
        };
        try testing.expectEqual(exp_tok, sparseJsonTokenSwitch(c));
    }
    // 2. 64-bit switch values: high bits MUST NOT wrap mod 64 into matching bits!
    try testing.expectEqual(@as(u32, 1), bitmaskSwitchU64(3));
    try testing.expectEqual(@as(u32, 1), bitmaskSwitchU64(63));
    try testing.expectEqual(@as(u32, 0), bitmaskSwitchU64(64 + 3));
    try testing.expectEqual(@as(u32, 0), bitmaskSwitchU64((@as(u64, 1) << 63) | 9));
    try testing.expectEqual(@as(u32, 0), bitmaskSwitchU64(std.math.maxInt(u64)));

    // 3. Leaf error-returning helper inlining + exact `self.pos` on both success and early error!
    var p_ok: MiniParser = .{ .src = "  \t\n val=  4291x" };
    try testing.expectEqual(@as(u64, 4291), try p_ok.run());
    try testing.expectEqual(@as(usize, 15), p_ok.pos);

    var p_err: MiniParser = .{ .src = " \r\n val=   abc" };
    try testing.expectError(error.Bad, p_err.run());
    try testing.expectEqual(@as(usize, 11), p_err.pos);
}

// ============================================================================
// Stage3 Self-Host Regression: Read-Only Array Copy Dead Store Forwarding
// ============================================================================

const LimbBox = struct {
    limbs: [5]u64,
};

noinline fn buildLimbBox(seed: u64) LimbBox {
    var tmp: [5]u64 = undefined;
    tmp[0] = seed +% 1;
    tmp[1] = seed *% 3 +% 2;
    tmp[2] = seed ^ 0x55aa;
    tmp[3] = (seed >> 1) +% 7;
    tmp[4] = seed +% 19;
    // Copy local array into a single-field struct (SROA splits the struct alloc
    // into a field `[5]u64` alloc, then Step 0.5 `eliminateReadOnlyArrayCopies`
    // marks the copy alloc + store + load dead; Step 3 `forwardBody` must skip
    // dead stores so it never forwards a deleted load ref into `aggregate_init`).
    const boxed: LimbBox = .{ .limbs = tmp };
    return boxed;
}

test "dataflow: read-only array copy elimination does not forward dead loads into aggregate_init" {
    const Fe = std.crypto.ecc.Curve25519.Fe;
    var x = Fe.one;
    std.mem.doNotOptimizeAway(&x);
    const y = x.sq();
    try testing.expectEqual(Fe.one.limbs, y.limbs);

    var two: Fe = .{ .limbs = .{ 2, 0, 0, 0, 0 } };
    std.mem.doNotOptimizeAway(&two);
    const four = two.sq();
    const expected_four: Fe = .{ .limbs = .{ 4, 0, 0, 0, 0 } };
    try testing.expectEqual(expected_four.limbs, four.limbs);

    const eight = four.mul(two);
    const expected_eight: Fe = .{ .limbs = .{ 8, 0, 0, 0, 0 } };
    try testing.expectEqual(expected_eight.limbs, eight.limbs);

    const box = buildLimbBox(42);
    try testing.expectEqual(@as(u64, 43), box.limbs[0]);
    try testing.expectEqual(@as(u64, 128), box.limbs[1]);
    try testing.expectEqual(@as(u64, 42 ^ 0x55aa), box.limbs[2]);
    try testing.expectEqual(@as(u64, 28), box.limbs[3]);
    try testing.expectEqual(@as(u64, 61), box.limbs[4]);
}

noinline fn chainedArrayCopyForward(seed: u64) [5]u64 {
    var a: [5]u64 = undefined;
    a[0] = seed +% 1;
    a[1] = seed +% 2;
    a[2] = seed +% 3;
    a[3] = seed +% 4;
    a[4] = seed +% 5;
    const b = a;
    const c = b;
    return c;
}

noinline fn chainedArrayCopyReverseAndPartialMut(seed: u64) [5]u64 {
    // Declare `c` before `b` before `a` so `dst_alloc` indices are visited in reverse order (`c < b < a`).
    var c: [5]u64 = undefined;
    var b: [5]u64 = undefined;
    var a: [5]u64 = .{ seed +% 1, seed +% 2, seed +% 3, seed +% 4, seed +% 5 };
    b = a;
    c = b;
    // Mutate `a` after `c`'s copy: `b` cannot alias `a`, while `c` can still alias `b`.
    a[0] +%= 10;
    return .{ c[0] +% a[0], c[1], c[2], c[3], c[4] };
}

noinline fn subwordLoadAfterJoinAndDse(seed: u64, flag: bool) u64 {
    var seed_box: u64 = seed;
    if (flag) {
        seed_box +%= 0x11223344;
    } else {
        seed_box +%= 0x55667788;
    }
    // `val` is a live `.load` after the `cond_br` join; `store(key, val)` is DSEd by the
    // subsequent overwrite of `key`, leaving `val` referenced only in `prepend_before[hi_byte]`.
    const val = seed_box;
    var key: u64 = val;
    const hi_byte = std.mem.asBytes(&key)[3];
    key = seed ^ 0x1234;
    return @as(u64, hi_byte) +% key;
}

noinline fn subwordSliceLenOnly(seed: u64, n: usize) usize {
    var key: u64 = seed;
    const s: []const u8 = std.mem.asBytes(&key)[0..n];
    const sub = s[2..];
    return sub.len;
}

test "dataflow: chained array copies, prepend_before live uses, and subword slice_len" {
    const fwd = chainedArrayCopyForward(10);
    try testing.expectEqual([5]u64{ 11, 12, 13, 14, 15 }, fwd);

    const rev = chainedArrayCopyReverseAndPartialMut(10);
    try testing.expectEqual([5]u64{ 32, 12, 13, 14, 15 }, rev);

    const exp_t: u64 = ((@as(u64, 0x11223344 + 0x12345678) >> 24) & 0xff) +% (0x12345678 ^ 0x1234);
    const exp_f: u64 = ((@as(u64, 0x55667788 + 0x12345678) >> 24) & 0xff) +% (0x12345678 ^ 0x1234);
    try testing.expectEqual(exp_t, subwordLoadAfterJoinAndDse(0x12345678, true));
    try testing.expectEqual(exp_f, subwordLoadAfterJoinAndDse(0x12345678, false));

    try testing.expectEqual(@as(usize, 4), subwordSliceLenOnly(99, 6));
}

// ============================================================================
// Stage3 Self-Host Regression: Comptime Fields in Structs & Tuples (Offset 0)
// ============================================================================

const ComptimeLast = struct {
    a: u64,
    b: u64,
    comptime tag: u64 = 0xDEADBEEF_CAFEBABE,
};

const ComptimeMid = struct {
    a: u64,
    comptime tag: u64 = 0x11223344_55667788,
    b: u64,
};

const ComptimeFirst = struct {
    comptime label: *const [5:0]u8 = "hello",
    a: u64,
    b: u64,
};

noinline fn formatModuleArg(arena: std.mem.Allocator, name: []const u8, root_path: []const u8) ![]u8 {
    return try arena.print("-M{s}={s}/{s}", .{ name, root_path, std.zig.build_zig_basename });
}

noinline fn buildComptimeLast(x: u64, y: u64) ComptimeLast {
    return .{ .a = x, .b = y };
}

noinline fn buildComptimeMid(x: u64, y: u64) ComptimeMid {
    return .{ .a = x, .b = y };
}

noinline fn buildComptimeFirst(x: u64, y: u64) ComptimeFirst {
    return .{ .a = x, .b = y };
}

noinline fn constComptimeLast(flag: bool) ComptimeLast {
    const c1: ComptimeLast = .{ .a = 0x1001, .b = 0x2002 };
    const c2: ComptimeLast = .{ .a = 0x3003, .b = 0x4004 };
    return if (flag) c1 else c2;
}

noinline fn passComptimeTuple(x: u64, y: u64) u64 {
    return consumeComptimeTuple(.{ x, y, @as(u64, 0xBAD0_BAD0_BAD0_BAD0) });
}

noinline fn consumeComptimeTuple(t: anytype) u64 {
    return t[0] *% 3 +% t[1] *% 5 +% t[2];
}

const SmallWithBigComptime = struct {
    x: u32,
    comptime big: [32]u8 = @splat(0xEE),
};

noinline fn buildSmallWithBigComptime(v: u32) SmallWithBigComptime {
    return .{ .x = v };
}

noinline fn constSmallWithBigComptime(flag: bool) SmallWithBigComptime {
    const a: SmallWithBigComptime = .{ .x = 0x12345678 };
    const b: SmallWithBigComptime = .{ .x = 0x87654321 };
    return if (flag) a else b;
}

const NestedComptimeOuter = struct {
    inner: ComptimeLast,
    comptime prefix: *const [6:0]u8 = "nested",
    tail: u64,
};

noinline fn buildNestedComptime(a: u64, b: u64, tail: u64) NestedComptimeOuter {
    return .{ .inner = .{ .a = a, .b = b }, .tail = tail };
}

noinline fn constNestedComptime(flag: bool) NestedComptimeOuter {
    const x: NestedComptimeOuter = .{ .inner = .{ .a = 10, .b = 20 }, .tail = 30 };
    const y: NestedComptimeOuter = .{ .inner = .{ .a = 40, .b = 50 }, .tail = 60 };
    return if (flag) x else y;
}

const ConstTupleWithComptime = struct { u64, comptime []const u8 = "comptime_elem", u64 };

noinline fn constTupleComptime(flag: bool) ConstTupleWithComptime {
    const t1: ConstTupleWithComptime = .{ 0xAAA1, "comptime_elem", 0xBBB1 };
    const t2: ConstTupleWithComptime = .{ 0xAAA2, "comptime_elem", 0xBBB2 };
    return if (flag) t1 else t2;
}

test "lower_air: comptime fields in structs and tuples must not clobber offset 0" {
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const formatted = try formatModuleArg(
        arena_state.allocator(),
        "test/standalone/simple",
        "test/standalone/simple",
    );
    try testing.expectEqualStrings("-Mtest/standalone/simple=test/standalone/simple/build.zig", formatted);

    const last = buildComptimeLast(0x1111, 0x2222);
    try testing.expectEqual(@as(u64, 0x1111), last.a);
    try testing.expectEqual(@as(u64, 0x2222), last.b);
    try testing.expectEqual(@as(u64, 0xDEADBEEF_CAFEBABE), last.tag);

    const mid = buildComptimeMid(0x3333, 0x4444);
    try testing.expectEqual(@as(u64, 0x3333), mid.a);
    try testing.expectEqual(@as(u64, 0x4444), mid.b);
    try testing.expectEqual(@as(u64, 0x11223344_55667788), mid.tag);

    const first = buildComptimeFirst(0x5555, 0x6666);
    try testing.expectEqual(@as(u64, 0x5555), first.a);
    try testing.expectEqual(@as(u64, 0x6666), first.b);
    try testing.expectEqualStrings("hello", first.label);

    const c_true = constComptimeLast(true);
    try testing.expectEqual(@as(u64, 0x1001), c_true.a);
    try testing.expectEqual(@as(u64, 0x2002), c_true.b);
    const c_false = constComptimeLast(false);
    try testing.expectEqual(@as(u64, 0x3003), c_false.a);
    try testing.expectEqual(@as(u64, 0x4004), c_false.b);

    try testing.expectEqual(@as(u64, 7 * 3 + 11 * 5 + 0xBAD0_BAD0_BAD0_BAD0), passComptimeTuple(7, 11));

    const sb = buildSmallWithBigComptime(0xCAFE_BABE);
    try testing.expectEqual(@as(u32, 0xCAFE_BABE), sb.x);
    try testing.expectEqual(@as(u8, 0xEE), sb.big[31]);
    try testing.expectEqual(@as(u32, 0x12345678), constSmallWithBigComptime(true).x);
    try testing.expectEqual(@as(u32, 0x87654321), constSmallWithBigComptime(false).x);

    const nested_rt = buildNestedComptime(111, 222, 333);
    try testing.expectEqual(@as(u64, 111), nested_rt.inner.a);
    try testing.expectEqual(@as(u64, 222), nested_rt.inner.b);
    try testing.expectEqual(@as(u64, 333), nested_rt.tail);
    try testing.expectEqualStrings("nested", nested_rt.prefix);

    const nested_ct = constNestedComptime(true);
    try testing.expectEqual(@as(u64, 10), nested_ct.inner.a);
    try testing.expectEqual(@as(u64, 20), nested_ct.inner.b);
    try testing.expectEqual(@as(u64, 30), nested_ct.tail);
    const nested_cf = constNestedComptime(false);
    try testing.expectEqual(@as(u64, 40), nested_cf.inner.a);
    try testing.expectEqual(@as(u64, 50), nested_cf.inner.b);
    try testing.expectEqual(@as(u64, 60), nested_cf.tail);

    const ct1 = constTupleComptime(true);
    try testing.expectEqual(@as(u64, 0xAAA1), ct1[0]);
    try testing.expectEqualStrings("comptime_elem", ct1[1]);
    try testing.expectEqual(@as(u64, 0xBBB1), ct1[2]);
    const ct2 = constTupleComptime(false);
    try testing.expectEqual(@as(u64, 0xAAA2), ct2[0]);
    try testing.expectEqual(@as(u64, 0xBBB2), ct2[2]);
}

// ============================================================================
// Stage3 Self-Host Regression: LICM Hoisting From Dead Tail After Folded Branch
// ============================================================================

const MiniLldErr = struct {
    msg: []const u8,
    context_lines: []const []const u8 = &.{},
};

const MiniDiags = struct {
    gpa: std.mem.Allocator,
    lld: std.ArrayList(MiniLldErr) = .empty,

    // Mirrors `link.Diags.parseLldStderr`: inlining `mem.splitSequence(..., "\n")`
    // inside a loop folds `if (delimiter.len == 1) return ...;` to a terminating
    // folded `cond_br`, leaving dead unrewritten tail instructions referencing
    // deleted loads. LICM (`hoistFromLoopBody`) must stop at terminating folded
    // branches / flattened blocks and never hoist zombie instructions from dead tails.
    noinline fn parseLldLike(
        diags: *MiniDiags,
        prefix: []const u8,
        stderr: []const u8,
    ) std.mem.Allocator.Error!void {
        const gpa = diags.gpa;
        var context_lines: std.ArrayList([]const u8) = .empty;
        defer context_lines.deinit(gpa);

        var current_err: ?*MiniLldErr = null;
        var lines = std.mem.splitSequence(u8, stderr, "\n");
        while (lines.next()) |line| {
            if (line.len > prefix.len + ":".len and
                std.mem.eql(u8, line[0..prefix.len], prefix) and line[prefix.len] == ':')
            {
                if (current_err) |err| {
                    err.context_lines = try context_lines.toOwnedSlice(gpa);
                }
                var split = std.mem.splitSequence(u8, line, "error: ");
                _ = split.first();
                try diags.lld.ensureUnusedCapacity(gpa, 1);
                const duped_msg = try std.fmt.allocPrint(gpa, "{s}: {s}", .{ prefix, split.rest() });
                current_err = diags.lld.addOneAssumeCapacity();
                current_err.?.* = .{ .msg = duped_msg };
            } else if (current_err != null) {
                const context_prefix = ">>> ";
                var trimmed = std.mem.trimEnd(u8, line, &std.ascii.whitespace);
                if (std.mem.startsWith(u8, trimmed, context_prefix)) {
                    trimmed = trimmed[context_prefix.len..];
                }
                if (trimmed.len > 0) {
                    try context_lines.ensureUnusedCapacity(gpa, 1);
                    context_lines.appendAssumeCapacity(try gpa.dupe(u8, trimmed));
                }
            }
        }
        if (current_err) |err| {
            err.context_lines = try context_lines.toOwnedSlice(gpa);
        }
    }
};

test "dataflow LICM: never hoist zombie instructions from dead tail after folded branch" {
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    var diags: MiniDiags = .{ .gpa = arena_state.allocator() };
    try diags.parseLldLike(
        "ld.lld",
        "ld.lld: error: undefined symbol: foo\n>>> referenced by main.zig\nld.lld: error: dup\n>>> bar\n",
    );
    try testing.expectEqual(@as(usize, 2), diags.lld.items.len);
    try testing.expectEqualStrings("ld.lld: undefined symbol: foo", diags.lld.items[0].msg);
    try testing.expectEqual(@as(usize, 1), diags.lld.items[0].context_lines.len);
    try testing.expectEqualStrings("referenced by main.zig", diags.lld.items[0].context_lines[0]);
    try testing.expectEqualStrings("ld.lld: dup", diags.lld.items[1].msg);
    try testing.expectEqual(@as(usize, 1), diags.lld.items[1].context_lines.len);
    try testing.expectEqualStrings("bar", diags.lld.items[1].context_lines[0]);
}

noinline fn dataflowNoReturnHelper() noreturn {
    @panic("unexpected noreturn helper call");
}

inline fn dataflowEmptyInlineBlock() void {
    const empty_blk: void = blk: {
        break :blk;
    };
    _ = empty_blk;
}

// Exercises `BodyTermState` (`.empty` / `.fallthrough` / `.terminated`) and
// `isHardTerminator` vs `isTerminatorOrNoReturn` across all post-Step-3 walkers:
// a loop containing a runtime-stored flag folded by dataflow into a constant branch
// with a `noreturn` `.call` (which in ReleaseSafe has a trailing safety check and
// in ReleaseFast terminates directly), an empty flattened block, and a dead tail
// referencing loop-invariant slice ops that must not be hoisted.
noinline fn dataflowNoReturnInFoldedLoop(items: []const u8, trigger_abort: bool) usize {
    var delim: []const u8 = "\n";
    _ = &delim;
    var acc: usize = 0;
    for (items) |b| {
        if (trigger_abort) {
            const flag = delim.len == 1;
            const res: usize = blk: {
                if (flag) {
                    dataflowEmptyInlineBlock();
                    dataflowNoReturnHelper();
                }
                break :blk b;
            };
            // Dead tail when `flag` folds to `true` after flattening `blk`.
            acc += res + delim.len + items.len;
        } else {
            dataflowEmptyInlineBlock();
            acc += b + items.len;
        }
    }
    return acc;
}

test "dataflow: BodyTermState noreturn call and empty flattened block inside loop" {
    const data = "abcd";
    const got = dataflowNoReturnInFoldedLoop(data, false);
    const expected: usize = ('a' + 4) + ('b' + 4) + ('c' + 4) + ('d' + 4);
    try testing.expectEqual(expected, got);
}

// ============================================================================
// Cluster A (@Vector / SIMD & Cross-Error-Set Folding) Regressions (zest-f35.1)
// ============================================================================

fn splatInlineHelper(comptime N: comptime_int, v: anytype) @TypeOf(v) {
    const T = @TypeOf(v);
    var vec: @Vector(N, T) = @splat(v);
    _ = &vec;
    const arr: [N]T = vec;
    return arr[N - 1];
}

noinline fn testVectorPtrCastDistinctLanes(init: @Vector(4, i32)) @Vector(4, i32) {
    var v = init;
    // Distinct comptime lane stores & reads emit `ptr_cast(*align(4:0:4:<lane>) i32, &v)`.
    // Dataflow's `addr_loads` / `const_alias_of` must never alias distinct `vector_index`es!
    v[2] = 42;
    const lane1 = v[1];
    v[3] = -364;
    const lane2 = v[2];
    const lane0 = v[0];
    return .{ lane0, lane1, lane2, v[3] };
}

noinline fn testCrossErrorSetConstFold() bool {
    const BigErr = error{ Alpha, Beta, Gamma };
    var err: BigErr = BigErr.Beta;
    _ = &err;
    const narrowed = switch (err) {
        error.Alpha => unreachable,
        error.Beta => error.Beta,
        error.Gamma => error.Gamma,
    };
    // `narrowed` has type `error{Beta, Gamma}` while `error.Beta` has type `error{Beta}`;
    // constant `cmp_eq` / `cmp_neq` / `switch_br` must compare error names, not InternPool indices.
    const eq_ok = narrowed == error.Beta;
    const neq_ok = narrowed != error.Gamma;
    const any_e: anyerror = narrowed;
    const sw_ok = switch (any_e) {
        error.Beta => true,
        else => false,
    };
    return eq_ok and neq_ok and sw_ok;
}

test "zest-f35.1: vector-index ptr_cast aliasing, inlined 1-elem/N-elem @splat, and cross-error-set folding" {
    // 1. Vector element ptr_cast with distinct vector_index values (load CSE & store-to-load DSE).
    var v2: @Vector(2, u8) = .{ 0x12, 0x34 };
    _ = &v2;
    const p0: *const u8 = @ptrCast(&v2[0]);
    _ = p0;
    try testing.expectEqual(@as(u8, 0x12), v2[0]);
    try testing.expectEqual(@as(u8, 0x34), v2[1]);
    try testing.expectEqual(@Vector(4, i32){ 1, 5, 42, -364 }, testVectorPtrCastDistinctLanes(.{ 1, 5, 3, 9 }));

    // 2. Inlined constant `@splat` (N=1 lowers to `bit_cast(@Vector(1, T), imm)`, N=16 lowers to `.splat`).
    try testing.expectEqual(@as(u8, 0xEE), splatInlineHelper(1, @as(u8, 0xEE)));
    try testing.expectEqual(@as(u16, 0xBEEF), splatInlineHelper(1, @as(u16, 0xBEEF)));
    try testing.expectEqual(@as(u32, 0xDEADBEEF), splatInlineHelper(1, @as(u32, 0xDEADBEEF)));
    try testing.expectEqual(@as(u64, 0xCAFEF00DDEADBEEF), splatInlineHelper(1, @as(u64, 0xCAFEF00DDEADBEEF)));
    try testing.expectEqual(@as(f32, 3.1415), splatInlineHelper(1, @as(f32, 3.1415)));
    try testing.expectEqual(@as(f64, 3.1415), splatInlineHelper(1, @as(f64, 3.1415)));
    try testing.expectEqual(@as(u8, 0xEE), splatInlineHelper(16, @as(u8, 0xEE)));
    try testing.expectEqual(@as(f64, 3.1415), splatInlineHelper(2, @as(f64, 3.1415)));

    // 3. Cross-error-set constant `cmp_eq`, `cmp_neq`, and `switch_br`.
    try testing.expect(testCrossErrorSetConstFold());
}

// ============================================================================
// Cluster B (Constant Error-Union `try` / `unwrap_errunion_err` / `defer`) (zest-f35.2)
// ============================================================================

fn cbGetVoidErr() !void {
    return error.ClusterBFail;
}

noinline fn cbTryIfElseVoidErr() !void {
    var a: u8 = 'c';
    _ = &a;
    try if (a == 'a') cbGetVoidErr() else if (a == 'b') cbGetVoidErr() else cbGetVoidErr();
}

const CbFoo = struct { a: i32 };

fn cbGetOptFooErr() anyerror!?CbFoo {
    return error.ClusterBOptFail;
}

noinline fn cbTryOptFooOrelse() !i32 {
    const x: CbFoo = (try cbGetOptFooErr()) orelse return error.ClusterBOther;
    return x.a;
}

fn cbGetOkU32() anyerror!u32 {
    return 12345;
}

noinline fn cbTryConstOkNested() !u32 {
    var flag: bool = true;
    _ = &flag;
    return if (flag) try cbGetOkU32() else 0;
}

fn cbRunDefers(x: bool, log: *[3]u8, idx: *usize) !bool {
    idx.* = 0;
    defer {
        log[idx.*] = 'a';
        idx.* += 1;
    }
    errdefer {
        log[idx.*] = 'b';
        idx.* += 1;
    }
    defer {
        log[idx.*] = 'c';
        idx.* += 1;
    }
    return if (x) x else error.ClusterBFalse;
}

test "zest-f35.2: constant error-union try (void/payload/defer) and unwrap_errunion_err" {
    try testing.expectError(error.ClusterBFail, cbTryIfElseVoidErr());
    try testing.expectError(error.ClusterBOptFail, cbTryOptFooOrelse());
    try testing.expectEqual(@as(u32, 12345), try cbTryConstOkNested());

    var log: [3]u8 = undefined;
    var idx: usize = 0;
    try testing.expect(cbRunDefers(true, &log, &idx) catch unreachable);
    try testing.expectEqual(@as(usize, 2), idx);
    try testing.expectEqualSlices(u8, "ca", log[0..2]);

    const ok = cbRunDefers(false, &log, &idx) catch |err| blk: {
        try testing.expectEqual(error.ClusterBFalse, err);
        break :blk true;
    };
    try testing.expect(ok);
    try testing.expectEqual(@as(usize, 3), idx);
    try testing.expectEqualSlices(u8, "cba", log[0..3]);
}

// Adversarial regressions for zest-f35.2:
// 1. Un-folded constant-error `try` feeding `cond_br` (bool), `slice_len` ([]const u8), and `load` (*const u32).
// 2. Live EFLAGS across an un-folded constant-ok `try` (spillEflagsIfOccupied must precede jmp).
// 3. `inline fn` with adhoc inferred error set (`!void`) receiving a constant error union.

fn cbGetBoolErr() anyerror!bool {
    return error.ClusterBBoolFail;
}

fn cbGetSliceErr() anyerror![]const u8 {
    return error.ClusterBSliceFail;
}

fn cbGetPtrErr() anyerror!*const u32 {
    return error.ClusterBPtrFail;
}

noinline fn cbUnfoldedConstErrCondBr(cond: bool) !u32 {
    const x: u32 = blk: {
        if (cond) {
            if (try cbGetBoolErr()) break :blk 1 else break :blk 2;
        } else break :blk 3;
    };
    return x;
}

noinline fn cbUnfoldedConstErrSlice(cond: bool) !usize {
    const x: usize = blk: {
        if (cond) {
            break :blk (try cbGetSliceErr()).len;
        } else break :blk 7;
    };
    return x;
}

noinline fn cbUnfoldedConstErrPtr(cond: bool) !u32 {
    const x: u32 = blk: {
        if (cond) {
            break :blk (try cbGetPtrErr()).*;
        } else break :blk 9;
    };
    return x;
}

noinline fn cbLiveEflagsAcrossConstOkTry(a: u32, b: u32, cond: bool) !u32 {
    const lt = a < b;
    const x: u32 = blk: {
        if (cond) {
            break :blk try cbGetOkU32();
        } else break :blk 0;
    };
    return if (lt) x +% 1 else x +% 2;
}

inline fn cbInlineIesHelper(eu: anyerror!void) !void {
    try eu;
}

noinline fn cbCallInlineIesConstErr() !void {
    var cond: bool = true;
    _ = &cond;
    const eu: anyerror!void = if (cond) error.ClusterBInlineIes else {};
    try cbInlineIesHelper(eu);
}

const CbSmallPair = struct { a: u8, b: u8 };

fn cbGetSmallOptU8Err() error{Fail}!?u8 {
    return error.Fail;
}

fn cbGetSmallStructErr() error{Fail}!CbSmallPair {
    return error.Fail;
}

noinline fn cbUnfoldedConstErrSmallOptU8(cond: bool) error{Fail}!u8 {
    const x: u8 = blk: {
        if (cond) {
            break :blk (try cbGetSmallOptU8Err()) orelse 99;
        } else break :blk 11;
    };
    return x;
}

noinline fn cbUnfoldedConstErrSmallStruct(cond: bool) error{Fail}!u8 {
    const x: u8 = blk: {
        if (cond) {
            const p = try cbGetSmallStructErr();
            break :blk p.a +% p.b;
        } else break :blk 22;
    };
    return x;
}

test "zest-f35.2 adversarial: unfolded const-err try uses, live eflags across const-ok try, inline IES error_cast" {
    try testing.expectError(error.ClusterBBoolFail, cbUnfoldedConstErrCondBr(true));
    try testing.expectEqual(@as(u32, 3), try cbUnfoldedConstErrCondBr(false));

    try testing.expectError(error.ClusterBSliceFail, cbUnfoldedConstErrSlice(true));
    try testing.expectEqual(@as(usize, 7), try cbUnfoldedConstErrSlice(false));

    try testing.expectError(error.ClusterBPtrFail, cbUnfoldedConstErrPtr(true));
    try testing.expectEqual(@as(u32, 9), try cbUnfoldedConstErrPtr(false));

    try testing.expectError(error.Fail, cbUnfoldedConstErrSmallOptU8(true));
    try testing.expectEqual(@as(u8, 11), try cbUnfoldedConstErrSmallOptU8(false));

    try testing.expectError(error.Fail, cbUnfoldedConstErrSmallStruct(true));
    try testing.expectEqual(@as(u8, 22), try cbUnfoldedConstErrSmallStruct(false));

    try testing.expectEqual(@as(u32, 12346), try cbLiveEflagsAcrossConstOkTry(1, 2, true));
    try testing.expectEqual(@as(u32, 12347), try cbLiveEflagsAcrossConstOkTry(5, 2, true));
    try testing.expectEqual(@as(u32, 1), try cbLiveEflagsAcrossConstOkTry(1, 2, false));
    try testing.expectEqual(@as(u32, 2), try cbLiveEflagsAcrossConstOkTry(5, 2, false));

    try testing.expectError(error.ClusterBInlineIes, cbCallInlineIesConstErr());
}

// ============================================================================
// Cluster C (`zest-f35.3`): SROA derived ptr_cast, 128-bit atomicRmw Min/Max,
// packed union/struct signed backing int, and ret_safe(undefined) 0xaa poison
// ============================================================================

noinline fn ccReadWidenedBytes(b: u8) u32 {
    var bytes align(4) = [_]u8{ b, b, b, b };
    const ptr = @as(*u32, @ptrCast(&bytes[0]));
    return ptr.*;
}

noinline fn ccElementManyPtrStep() i32 {
    var cases: [2][2]i32 = .{ .{ 10, 20 }, .{ 30, 40 } };
    const many = @as([*][2]i32, @ptrCast(&cases[0]));
    const items: []i32 = &many[1];
    return items[0] + items[1];
}

noinline fn ccExternStructSiblingPtr(a: u32, b: u32) u32 {
    var pair: extern struct { a: u32, b: u32 } = .{ .a = a, .b = b };
    const many = @as([*]u32, @ptrCast(&pair.a));
    return many[0] + many[1];
}

test "zest-f35.3: SROA must not split arrays or extern structs on widening or many-ptr derived ptr_cast" {
    try testing.expectEqual(@as(u32, 0x33333333), ccReadWidenedBytes(0x33));
    try testing.expectEqual(@as(i32, 70), ccElementManyPtrStep());
    try testing.expectEqual(@as(u32, 42), ccExternStructSiblingPtr(17, 25));
}

noinline fn ccAtomicRmw128ConstMinMax() !void {
    var xs: i128 align(16) = -100;
    const prev_max = @atomicRmw(i128, &xs, .Max, @as(i128, 4951760157141521100133367808), .seq_cst);
    try testing.expectEqual(@as(i128, -100), prev_max);
    try testing.expectEqual(@as(i128, 4951760157141521100133367808), xs);
    const prev_min = @atomicRmw(i128, &xs, .Min, @as(i128, -4951760157141521100133367808), .seq_cst);
    try testing.expectEqual(@as(i128, 4951760157141521100133367808), prev_min);
    try testing.expectEqual(@as(i128, -4951760157141521100133367808), xs);

    var xu: u128 align(16) = 5;
    const prev_umax = @atomicRmw(u128, &xu, .Max, @as(u128, 1) << 96, .seq_cst);
    try testing.expectEqual(@as(u128, 5), prev_umax);
    try testing.expectEqual(@as(u128, 1) << 96, xu);
}

test "zest-f35.3: 128-bit atomicRmw Min/Max with propagated constant operand" {
    try ccAtomicRmw128ConstMinMax();
}

test "zest-f35.3: packed union and packed struct with negative signed backing integer" {
    const U = packed union(i32) {
        raw: i32,
        halves: packed struct { low: u16, high: u16 },
        fn check(val: @This()) !void {
            try testing.expectEqual(@as(i32, -2), @as(i32, @bitCast(val)));
            try testing.expectEqual(@as(u32, 0xFFFFFFFE), @as(u32, @bitCast(val)));
            try testing.expectEqual(@as(u16, 0xFFFE), val.halves.low);
            try testing.expectEqual(@as(u16, 0xFFFF), val.halves.high);
        }
    };
    try U.check(.{ .raw = -2 });
}

test "zest-f35.3: ret_safe(undefined) preserves 0xaa poison bytes across inlining and ReleaseFast" {
    const SafeUndef = struct {
        x: f32,
        fn getStruct() @This() {
            @setRuntimeSafety(true);
            return undefined;
        }
        fn getInt() u32 {
            @setRuntimeSafety(true);
            return undefined;
        }
        fn getLocalInt() u32 {
            @setRuntimeSafety(true);
            var v: u32 = undefined;
            _ = &v;
            return v;
        }
    };
    try testing.expectEqual(@as(u32, 0xAAAAAAAA), @as(u32, @bitCast(SafeUndef.getStruct().x)));
    try testing.expectEqual(@as(u32, 0xAAAAAAAA), SafeUndef.getInt());
    try testing.expectEqual(@as(u32, 0xAAAAAAAA), SafeUndef.getLocalInt());
}

const CcOpaque = opaque {};

noinline fn ccReadThroughOpaque(p: *const CcOpaque) u32 {
    const q: *const u32 = @ptrCast(@alignCast(p));
    return q.*;
}

noinline fn ccReadThroughAnyopaque(p: *const anyopaque) u32 {
    const q: *const u32 = @ptrCast(@alignCast(p));
    return q.*;
}

noinline fn ccSroaOpaqueCastFieldAndElem(a: u32, b: u32) u32 {
    var s: struct { a: u32, b: u32 } = .{ .a = a, .b = b };
    const pa: *const anyopaque = @ptrCast(&s.a);
    var arr: [2]u32 = .{ a +% 1, b +% 1 };
    const pb: *const CcOpaque = @ptrCast(&arr[0]);
    // Chained size-erasing cast (`*align(8) u32` -> `*const anyopaque` -> `*const u64`) across
    // contiguous array elements must also disqualify SROA.
    var pair align(8) = [_]u32{ a, b };
    const p_any: *const anyopaque = @ptrCast(&pair[0]);
    const p_u64: *const u64 = @ptrCast(@alignCast(p_any));
    const wide = p_u64.*;
    const lo: u32 = @truncate(wide);
    const hi: u32 = @truncate(wide >> 32);
    return ccReadThroughAnyopaque(pa) +% ccReadThroughOpaque(pb) +% s.b +% arr[1] +% lo +% hi;
}

test "zest-f35.3 adversarial: SROA derived ptr_cast to *anyopaque and *opaque {} must not panic" {
    try testing.expectEqual(@as(u32, 10 + 11 + 20 + 21 + 10 + 20), ccSroaOpaqueCastFieldAndElem(10, 20));
}

fn ccSafeUndefWholeSlice() []u8 {
    @setRuntimeSafety(true);
    return undefined;
}

fn ccSafeUndefZeroLenSlice() []u8 {
    @setRuntimeSafety(true);
    return @as([*]u8, undefined)[0..0];
}

fn ccSafeUndefSplat() [2]u32 {
    @setRuntimeSafety(true);
    return @splat(undefined);
}

test "zest-f35.3 adversarial: ret_safe of .slice and .splat with undefined preserves 0xaa poison" {
    const expected_ptr: usize = if (@sizeOf(usize) == 8) 0xAAAAAAAAAAAAAAAA else 0xAAAAAAAA;
    const w = ccSafeUndefWholeSlice();
    try testing.expectEqual(expected_ptr, @intFromPtr(w.ptr));
    try testing.expectEqual(expected_ptr, w.len);

    const z = ccSafeUndefZeroLenSlice();
    try testing.expectEqual(@as(usize, 0), z.len);
    try testing.expectEqual(expected_ptr, @intFromPtr(z.ptr));

    const arr = ccSafeUndefSplat();
    try testing.expectEqual(@as(u32, 0xAAAAAAAA), arr[0]);
    try testing.expectEqual(@as(u32, 0xAAAAAAAA), arr[1]);
}

inline fn cdReadPtrInline(p: *const u64) u64 {
    return p.* +% 7;
}

inline fn cdSumArrInline(arr: [5]u64) u64 {
    var acc: u64 = 0;
    for (arr) |x| acc +%= x;
    return acc;
}

noinline fn cdDbgVarValLocalPtr(x: u64) u64 {
    var v: u64 = x *% 3;
    v +%= 1;
    const p = &v;
    return p.*;
}

noinline fn cdDbgArgInlineLocalPtr(x: u64) u64 {
    var v: u64 = x *% 5;
    v +%= 2;
    return cdReadPtrInline(&v);
}

noinline fn cdDbgReadOnlyArrayCopy(x: u64) u64 {
    var a: [5]u64 = undefined;
    a[0] = x;
    a[1] = x +% 1;
    a[2] = x +% 2;
    a[3] = x +% 3;
    a[4] = x +% 4;
    const b = a;
    var sum: u64 = 0;
    for (b) |elem| sum +%= elem;
    sum +%= cdSumArrInline(a);
    return sum;
}

test "zest-f35.4 adversarial: dbg_var_val and dbg_arg_inline preserve Pass-0 promotion and read-only array copy elim" {
    try testing.expectEqual(@as(u64, 31), cdDbgVarValLocalPtr(10));
    try testing.expectEqual(@as(u64, 59), cdDbgArgInlineLocalPtr(10));
    try testing.expectEqual(@as(u64, (10 + 11 + 12 + 13 + 14) * 2), cdDbgReadOnlyArrayCopy(10));
}

const IcoRecord = struct {
    key: u64,
    val: u64,
    tag: u32,
    flags: u32,
};

noinline fn icoSwapRecords(a: *IcoRecord, b: *IcoRecord) void {
    std.mem.swap(IcoRecord, a, b);
}

noinline fn icoManualSliceByteSwap(a: []align(8) u8, b: []align(8) u8) void {
    // 24-byte aligned slice swap loop (exercises `.slice_elem_ptr` matching in `swap_widen`).
    var i: usize = 0;
    while (i < 24) : (i += 1) {
        const tmp = a[i];
        a[i] = b[i];
        b[i] = tmp;
    }
}

noinline fn icoVolatileCastSliceByteSwap(a: *[16]u8, b: *[16]u8) void {
    // Neon Round 1 Finding 3 regression: `@volatileCast(ab)` inside a canonical `std.mem.swap`-shaped
    // `for (a_bytes, b_bytes)` loop emits `ptr_cast(*volatile u8, slice_elem_ptr)`.
    // `swap_widen` MUST NOT strip the volatile `ptr_cast` and widen this into non-volatile `u64` accesses!
    const a_bytes: []align(8) u8 = @alignCast(a);
    const b_bytes: []align(8) u8 = @alignCast(b);
    for (a_bytes, b_bytes) |*ab, *bb| {
        const pa: *volatile u8 = @volatileCast(ab);
        const pb: *volatile u8 = @volatileCast(bb);
        const tmp = pa.*;
        pa.* = pb.*;
        pb.* = tmp;
    }
}

noinline fn icoZeroTripGuardedBadPtr(n: usize, bad_ptr: ?*const u32) u64 {
    // When `n == 0`, `bad_ptr` is non-null AND unmapped (`0x1000`): diamond LICM MUST NOT
    // hoist `if (bad_ptr) |p| p.* else 0` above the `i < n` exit check!
    var acc: u64 = 0;
    var i: usize = 0;
    while (i < n) : (i += 1) {
        const cap: u32 = if (bad_ptr) |p| p.* else 0;
        acc +%= @as(u64, cap) +% @as(u64, i);
    }
    return acc;
}

const IcoHeader = struct {
    magic: u32,
    capacity: u32,
};

noinline fn icoNullGuardedCapacityLoop(hdr_opt: ?*const IcoHeader, count: usize) u64 {
    // Null-guarded capacity diamond in a do-while-style header (unconditionally executed on
    // entry when `count > 0` via entry guard, or at loop header directly).
    if (count == 0) return 0;
    var i: usize = 0;
    var acc: u64 = 0;
    while (true) {
        const cap: u32 = if (hdr_opt) |h| h.capacity else 0;
        acc +%= @as(u64, cap) +% @as(u64, i);
        i += 1;
        if (i >= count) break;
    }
    return acc;
}

test "zest-ico: swap_widen slice_elem_ptr, 0-trip diamond fault safety, and null-guarded capacity diamond" {
    var r1: IcoRecord = .{ .key = 0x1122334455667788, .val = 0x99aabbccddeeff00, .tag = 123, .flags = 456 };
    var r2: IcoRecord = .{ .key = 0xdeadbeefcafebabe, .val = 0x0123456789abcdef, .tag = 789, .flags = 1011 };
    icoSwapRecords(&r1, &r2);
    try testing.expectEqual(@as(u64, 0xdeadbeefcafebabe), r1.key);
    try testing.expectEqual(@as(u64, 0x0123456789abcdef), r1.val);
    try testing.expectEqual(@as(u32, 789), r1.tag);
    try testing.expectEqual(@as(u32, 1011), r1.flags);
    try testing.expectEqual(@as(u64, 0x1122334455667788), r2.key);
    try testing.expectEqual(@as(u64, 0x99aabbccddeeff00), r2.val);
    try testing.expectEqual(@as(u32, 123), r2.tag);
    try testing.expectEqual(@as(u32, 456), r2.flags);

    // Self-swap aliasing soundness check
    icoSwapRecords(&r1, &r1);
    try testing.expectEqual(@as(u64, 0xdeadbeefcafebabe), r1.key);
    try testing.expectEqual(@as(u32, 789), r1.tag);

    var buf_a align(8) = [_]u8{ 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23 };
    var buf_b align(8) = [_]u8{ 100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 114, 115, 116, 117, 118, 119, 120, 121, 122, 123 };
    icoManualSliceByteSwap(&buf_a, &buf_b);
    for (0..24) |idx| {
        try testing.expectEqual(@as(u8, @intCast(100 + idx)), buf_a[idx]);
        try testing.expectEqual(@as(u8, @intCast(idx)), buf_b[idx]);
    }

    // 0-trip loop with an unmapped non-null pointer MUST NOT fault!
    const bad_p: *const u32 = @ptrFromInt(0x1000);
    try testing.expectEqual(@as(u64, 0), icoZeroTripGuardedBadPtr(0, bad_p));
    const good_val: u32 = 17;
    try testing.expectEqual(@as(u64, 17 * 4 + 6), icoZeroTripGuardedBadPtr(4, &good_val));
    try testing.expectEqual(@as(u64, 6), icoZeroTripGuardedBadPtr(4, null));

    // Null-guarded capacity diamond in a read-only loop (both null & non-null)
    const hdr: IcoHeader = .{ .magic = 0x55aa, .capacity = 64 };
    try testing.expectEqual(@as(u64, 64 * 5 + 10), icoNullGuardedCapacityLoop(&hdr, 5));
    try testing.expectEqual(@as(u64, 10), icoNullGuardedCapacityLoop(null, 5));

    // Volatile-cast byte swap on aligned slices must preserve volatile byte semantics & correctness.
    var va align(8) = [_]u8{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16 };
    var vb align(8) = [_]u8{ 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36 };
    icoVolatileCastSliceByteSwap(&va, &vb);
    for (0..16) |idx| {
        try testing.expectEqual(@as(u8, @intCast(21 + idx)), va[idx]);
        try testing.expectEqual(@as(u8, @intCast(1 + idx)), vb[idx]);
    }
}

// ============================================================================
// Regalloc v2 (`zest-2m3.6`): x86_64 Spill Memory-Operand Folding & Intra-Block
// Call-Boundary Splitting End-to-End Runtime Tests
// ============================================================================

noinline fn raV2ClobberCall(a: u64, b: u64) u64 {
    return a *% 13 +% b ^ 0x5A5A;
}

noinline fn raV2HeavySpillGpFold(in: *const [18]i64, u_in: *const [18]u64) u64 {
    // Load 18 distinct GP values (> 13 allocatable x86_64 GPRs) and keep ALL live across
    // a call + non-commutative `sub`, `cmp` (`<`, `>`, `<=`, `>=`, `==`, `!=` signed & unsigned),
    // `add`, `and`, `or`, `xor`, `imul`, `imul_imm`, and `zext`/`sext`/`trunc`!
    const s0 = in[0];
    const s1 = in[1];
    const s2 = in[2];
    const s3 = in[3];
    const s4 = in[4];
    const s5 = in[5];
    const s6 = in[6];
    const s7 = in[7];
    const s8 = in[8];
    const s9 = in[9];
    const s10 = in[10];
    const s11 = in[11];
    const s12 = in[12];
    const s13 = in[13];
    const s14 = in[14];
    const s15 = in[15];
    const s16 = in[16];
    const s17 = in[17];

    // Pre-call hot uses of `s16` and `s17` (exercise intra-block call-boundary splitting!).
    var pre: u64 = @bitCast(s16 +% s17);
    pre +%= @as(u64, @bitCast(s16 *% 3));
    pre ^= @as(u64, @bitCast(s16 +% 11));
    pre -%= @as(u64, @bitCast(s17));
    pre +%= @as(u64, @bitCast(s17 *% 5));

    const call_v = raV2ClobberCall(pre, u_in[0]);

    // Post-call hot uses of `s16` and `s17` plus spilled ALU & signed/unsigned cmp directions!
    var acc: u64 = call_v;
    acc +%= @as(u64, @bitCast(s16));
    acc -%= @as(u64, @bitCast(s17));
    acc ^= @as(u64, @bitCast(s16 *% 7));
    acc +%= @as(u64, @bitCast(s17 +% 19));

    // Non-commutative `sub`, `imul`, `imul_imm`, bitwise ops against spilled values.
    var x: i64 = s0;
    x = x -% s1;
    x = x +% s2;
    x = x ^ s3;
    x = x | s4;
    x = x & (s5 | 0xFF);
    x = x *% s6;
    x = x -% (s7 *% 9);
    x = x +% (s8 -% s9);
    x = x ^ (s10 *% s11);
    x = x -% s12;
    x = x +% s13;
    x = x -% s14;
    x = x +% s15;

    // Signed comparisons in BOTH directions (`<`, `>`, `<=`, `>=`, `==`, `!=`) against spilled values!
    var flags: u64 = 0;
    if (s10 < s11) flags |= 1 << 0;
    if (s11 < s10) flags |= 1 << 1;
    if (s10 > s11) flags |= 1 << 2;
    if (s11 > s10) flags |= 1 << 3;
    if (s12 <= s13) flags |= 1 << 4;
    if (s13 <= s12) flags |= 1 << 5;
    if (s12 >= s13) flags |= 1 << 6;
    if (s13 >= s12) flags |= 1 << 7;
    if (s14 == s15) flags |= 1 << 8;
    if (s14 != s15) flags |= 1 << 9;
    if (s0 < 0) flags |= 1 << 10;
    if (s1 > 0) flags |= 1 << 11;

    // Unsigned comparisons with high-bit values (catches signed vs unsigned flag swaps!)
    const uv0 = u_in[0];
    const uv1 = u_in[1];
    const uv2 = u_in[2];
    const uv3 = u_in[3];
    const uv4 = u_in[4];
    const uv5 = u_in[5];
    const uv6 = u_in[6];
    const uv7 = u_in[7];
    const uv8 = u_in[8];
    const uv9 = u_in[9];
    const uv10 = u_in[10];
    const uv11 = u_in[11];
    const uv12 = u_in[12];
    const uv13 = u_in[13];
    const uv14 = u_in[14];
    const uv15 = u_in[15];
    if (uv14 < uv15) flags |= 1 << 12;
    if (uv15 < uv14) flags |= 1 << 13;
    if (uv12 > uv13) flags |= 1 << 14;
    if (uv13 > uv12) flags |= 1 << 15;
    if (uv10 <= uv11) flags |= 1 << 16;
    if (uv11 >= uv10) flags |= 1 << 17;

    // Keep all uv0..uv15 + s0..s17 live until the end so spills genuinely occur!
    var usum: u64 = uv0 -% uv1 +% uv2 -% uv3 +% uv4 -% uv5 +% uv6 -% uv7 +% uv8 -% uv9 +% uv10 -% uv11 +% uv12 -% uv13 +% uv14 -% uv15;
    usum +%= @as(u64, @bitCast(s0 +% s1 +% s2 +% s3 +% s4 +% s5 +% s6 +% s7 +% s8 +% s9 +% s10 +% s11 +% s12 +% s13 +% s14 +% s15 +% s16 +% s17));

    // Exercise trunc + zext + sext on spilled values.
    const t32: u32 = @truncate(@as(u64, @bitCast(s14)));
    const z64: u64 = @as(u64, t32);
    const sx64: i64 = @as(i64, @as(i32, @truncate(s15)));

    return acc +% @as(u64, @bitCast(x)) +% (flags *% 1009) +% usum +% z64 +% @as(u64, @bitCast(sx64));
}

noinline fn raV2HeavySpillFpFold(in: *const [18]f64) f64 {
    // 18 live f64 values (> 15 allocatable XMM regs) -> guarantees FP spills folded into
    // `addsd`/`subsd`/`mulsd`/`divsd`/`ucomisd` (and AVX `vaddsd`/`vsubsd`/`vmulsd`/`vdivsd`/`vucomisd`)!
    const fv0 = in[0];
    const fv1 = in[1];
    const fv2 = in[2];
    const fv3 = in[3];
    const fv4 = in[4];
    const fv5 = in[5];
    const fv6 = in[6];
    const fv7 = in[7];
    const fv8 = in[8];
    const fv9 = in[9];
    const fv10 = in[10];
    const fv11 = in[11];
    const fv12 = in[12];
    const fv13 = in[13];
    const fv14 = in[14];
    const fv15 = in[15];
    const fv16 = in[16];
    const fv17 = in[17];

    // Non-commutative `fsub` and `fdiv` plus `fadd` and `fmul` on spilled operands!
    var acc: f64 = fv0 - fv1;
    acc = (acc + fv2) * fv3;
    acc = (acc - fv4) / fv5;
    acc = (acc + fv6) - fv7;
    acc = (acc * fv8) + fv9;
    acc = (acc - fv10) / fv11;
    acc = (acc + fv12) - fv13;
    acc = (acc + fv14) - fv15;
    acc = (acc + fv16) - fv17;

    // FP comparisons in EVERY direction (`<`, `>`, `<=`, `>=`, `==`, `!=`), including NaN!
    var cmp_bonus: f64 = 0.0;
    if (fv14 < fv15) cmp_bonus += 1.0;
    if (fv15 < fv14) cmp_bonus += 2.0;
    if (fv14 > fv15) cmp_bonus += 4.0;
    if (fv15 > fv14) cmp_bonus += 8.0;
    if (fv16 <= fv17) cmp_bonus += 16.0;
    if (fv17 >= fv16) cmp_bonus += 32.0;
    if (fv16 == fv17) cmp_bonus += 64.0;
    if (fv16 != fv17) cmp_bonus += 128.0;
    // NaN checks (fv17 may be NaN!)
    if (fv17 < fv16) cmp_bonus += 256.0;
    if (fv17 > fv16) cmp_bonus += 512.0;
    if (fv17 == fv17) cmp_bonus += 1024.0;
    if (fv17 != fv17) cmp_bonus += 2048.0;

    // Keep all 18 values live until after comparisons!
    const tail = fv0 + fv1 + fv2 + fv3 + fv4 + fv5 + fv6 + fv7 + fv8 + fv9 + fv10 + fv11 + fv12 + fv13 + fv14 + fv15 + fv16;
    return acc + cmp_bonus + tail;
}

test "zest-2m3.6: x86_64 spill memory-operand folding (GP/FP/cmp/sub/div/NaN) and intra-block call splitting" {
    const s_in: [18]i64 = .{
        -50, 17,  -9,  1024, 33, -77, 3,    5,    -12,
        88,  -40, 100, 77,   77, -1,  -200, 1234, -567,
    };
    const u_in: [18]u64 = .{
        0xFFFF_FFFF_FFFF_FFF0, 5,   100, 200, 300, 400, 500,                   600, 700,
        800,                   900, 900, 10,  20,  1,   0x8000_0000_0000_0001, 42,  99,
    };

    // Compute exact reference in comptime/simple loop to verify zero flag/operand-order bugs!
    const got_gp = raV2HeavySpillGpFold(&s_in, &u_in);
    const exp_gp: u64 = blk: {
        var pre: u64 = @bitCast(s_in[16] +% s_in[17]);
        pre +%= @as(u64, @bitCast(s_in[16] *% 3));
        pre ^= @as(u64, @bitCast(s_in[16] +% 11));
        pre -%= @as(u64, @bitCast(s_in[17]));
        pre +%= @as(u64, @bitCast(s_in[17] *% 5));
        const call_v = pre *% 13 +% u_in[0] ^ 0x5A5A;
        var acc: u64 = call_v;
        acc +%= @as(u64, @bitCast(s_in[16]));
        acc -%= @as(u64, @bitCast(s_in[17]));
        acc ^= @as(u64, @bitCast(s_in[16] *% 7));
        acc +%= @as(u64, @bitCast(s_in[17] +% 19));
        var x: i64 = s_in[0];
        x = x -% s_in[1];
        x = x +% s_in[2];
        x = x ^ s_in[3];
        x = x | s_in[4];
        x = x & (s_in[5] | 0xFF);
        x = x *% s_in[6];
        x = x -% (s_in[7] *% 9);
        x = x +% (s_in[8] -% s_in[9]);
        x = x ^ (s_in[10] *% s_in[11]);
        x = x -% s_in[12];
        x = x +% s_in[13];
        x = x -% s_in[14];
        x = x +% s_in[15];
        var flags: u64 = 0;
        if (s_in[10] < s_in[11]) flags |= 1 << 0;
        if (s_in[11] < s_in[10]) flags |= 1 << 1;
        if (s_in[10] > s_in[11]) flags |= 1 << 2;
        if (s_in[11] > s_in[10]) flags |= 1 << 3;
        if (s_in[12] <= s_in[13]) flags |= 1 << 4;
        if (s_in[13] <= s_in[12]) flags |= 1 << 5;
        if (s_in[12] >= s_in[13]) flags |= 1 << 6;
        if (s_in[13] >= s_in[12]) flags |= 1 << 7;
        if (s_in[14] == s_in[15]) flags |= 1 << 8;
        if (s_in[14] != s_in[15]) flags |= 1 << 9;
        if (s_in[0] < 0) flags |= 1 << 10;
        if (s_in[1] > 0) flags |= 1 << 11;
        if (u_in[14] < u_in[15]) flags |= 1 << 12;
        if (u_in[15] < u_in[14]) flags |= 1 << 13;
        if (u_in[12] > u_in[13]) flags |= 1 << 14;
        if (u_in[13] > u_in[12]) flags |= 1 << 15;
        if (u_in[10] <= u_in[11]) flags |= 1 << 16;
        if (u_in[11] >= u_in[10]) flags |= 1 << 17;
        var usum: u64 = u_in[0] -% u_in[1] +% u_in[2] -% u_in[3] +% u_in[4] -% u_in[5] +% u_in[6] -% u_in[7] +% u_in[8] -% u_in[9] +% u_in[10] -% u_in[11] +% u_in[12] -% u_in[13] +% u_in[14] -% u_in[15];
        var ssum: i64 = 0;
        for (s_in) |sv| ssum +%= sv;
        usum +%= @as(u64, @bitCast(ssum));
        const t32: u32 = @truncate(@as(u64, @bitCast(s_in[14])));
        const z64: u64 = @as(u64, t32);
        const sx64: i64 = @as(i64, @as(i32, @truncate(s_in[15])));
        break :blk acc +% @as(u64, @bitCast(x)) +% (flags *% 1009) +% usum +% z64 +% @as(u64, @bitCast(sx64));
    };
    try testing.expectEqual(exp_gp, got_gp);

    // FP folding test (both finite values and NaN!).
    const fp_finite: [18]f64 = .{
        10.0, 3.0, 5.0, 2.0, 4.0, 2.0, 7.0, 1.0, 1.5,
        2.5,  6.0, 4.0, 8.0, 3.0, 2.0, 9.0, 5.0, 5.0,
    };
    const got_fp = raV2HeavySpillFpFold(&fp_finite);
    const exp_fp: f64 = blk: {
        var acc: f64 = fp_finite[0] - fp_finite[1];
        acc = (acc + fp_finite[2]) * fp_finite[3];
        acc = (acc - fp_finite[4]) / fp_finite[5];
        acc = (acc + fp_finite[6]) - fp_finite[7];
        acc = (acc * fp_finite[8]) + fp_finite[9];
        acc = (acc - fp_finite[10]) / fp_finite[11];
        acc = (acc + fp_finite[12]) - fp_finite[13];
        acc = (acc + fp_finite[14]) - fp_finite[15];
        acc = (acc + fp_finite[16]) - fp_finite[17];
        // f14=2 < f15=9 (+1), f15>f14 (+8), f16==f17==5 (+16+32+64+1024)
        const cmp_bonus: f64 = 1.0 + 8.0 + 16.0 + 32.0 + 64.0 + 1024.0;
        var tail: f64 = 0.0;
        for (fp_finite[0..17]) |fv| tail += fv;
        break :blk acc + cmp_bonus + tail;
    };
    try testing.expectEqual(exp_fp, got_fp);

    // FP with NaN in f17: result must be NaN (acc - NaN is NaN) and must not trap or misbranch!
    var fp_nan = fp_finite;
    fp_nan[17] = std.math.nan(f64);
    try testing.expect(std.math.isNan(raV2HeavySpillFpFold(&fp_nan)));
}
