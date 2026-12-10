//! End-to-end Core Zest (`-fzest`) ZestSSA optimization & soundness runtime tests.
//!
//! Run in both `-OReleaseSafe -fzest -fno-llvm` and `-OReleaseFast -fzest -fno-llvm`
//! with `ZEST_SSA_VERIFY=1` to verify:
//! 1. Disjoint `dst: []u32` / `src: []const u32` SIMD map without runtime overlap guards.
//! 2. Cross-call `*const Config` load forwarding & LICM (and ReleaseSafe BCE across calls).
//! 3. CRITICAL SOUNDNESS: `*const AtomicBox` (containing `std.atomic.Value(u32)`) and
//!    `std.zest.Mutex(u32)` are NEVER marked `const_ro` — callee mutations via mutable
//!    globals MUST always be observed.
//! 4. CRITICAL SOUNDNESS: local `&x` passed to a `nocapture` mutating helper `mutate(&x)`
//!    MUST invalidate cached values of `x` across `mutate(&x)` while preserving `x` across
//!    subsequent unrelated calls.
//! 5. Large `sret` returns and dead trailing stack stores before `ret`.

const std = @import("std");
const testing = std.testing;

const Config = struct {
    scale: u64,
    bias: u64,
    limit: usize,
};

const BigResult = struct {
    a: u64,
    b: u64,
    c: u64,
    d: u64,
};

const AtomicBox = struct {
    counter: std.atomic.Value(u32),
    tag: u32,
};

var g_atomic: std.atomic.Value(u32) = .init(0);

var g_mutex_val: std.zest.Mutex(u32) = .init(0);

var g_side_effect: std.atomic.Value(u64) = .init(0);

noinline fn noopWork(i: usize) void {
    _ = g_side_effect.fetchAdd(@as(u64, i), .monotonic);
}

noinline fn vecAddMap(dst: []u32, a: []const u32, b: []const u32) void {
    const n = @min(dst.len, @min(a.len, b.len));
    var i: usize = 0;
    while (i < n) : (i += 1) {
        dst[i] = a[i] +% b[i];
    }
}

noinline fn fillFromConstFirst(dst: []u32, src: []const u32) void {
    if (src.len == 0) return;
    var i: usize = 0;
    while (i < dst.len) : (i += 1) {
        dst[i] = src[0] +% @as(u32, @truncate(i));
    }
}

noinline fn configSumAcrossCalls(cfg: *const Config, data: []const u32) u64 {
    var acc: u64 = 0;
    const n = @min(cfg.limit, data.len);
    var i: usize = 0;
    while (i < n) : (i += 1) {
        // `cfg.scale` and `cfg.bias` are deeply interior-immutable `*const Config` fields:
        // in `-fzest`, ZestSSA can hoist/keep them live across `noopWork(i)`!
        const s = cfg.scale;
        const b = cfg.bias;
        noopWork(i);
        acc +%= @as(u64, data[i]) *% s +% b +% cfg.scale;
    }
    return acc;
}

noinline fn configStraightLineAcrossCall(cfg: *const Config) u64 {
    const a = cfg.scale;
    noopWork(1);
    const b = cfg.scale;
    return a +% b +% cfg.bias;
}

noinline fn bumpGlobalAtomic() void {
    _ = g_atomic.fetchAdd(1, .monotonic);
}

noinline fn readAtomicAcrossCall(counter: *const std.atomic.Value(u32)) u32 {
    const first = counter.load(.monotonic);
    bumpGlobalAtomic();
    const second = counter.load(.monotonic);
    return first *% 100 +% second;
}

noinline fn readAtomicLoop(counter: *const std.atomic.Value(u32), n: usize) u32 {
    var sum: u32 = 0;
    var i: usize = 0;
    while (i < n) : (i += 1) {
        bumpGlobalAtomic();
        sum +%= counter.load(.monotonic);
    }
    return sum;
}

noinline fn readAtomicBoxTag(box: *const AtomicBox) u32 {
    const a = box.tag;
    noopWork(1);
    const b = box.tag;
    return a +% b +% box.counter.load(.monotonic);
}

fn incLocked(val: *u32, delta: u32) u32 {
    val.* +%= delta;
    return val.*;
}

fn readLocked(val: *u32) u32 {
    return val.*;
}

noinline fn bumpGlobalMutex() void {
    _ = g_mutex_val.withLock(incLocked, @as(u32, 3));
}

noinline fn readMutexAcrossCall(m: *std.zest.Mutex(u32)) u32 {
    const a = m.withLock(readLocked, {});
    bumpGlobalMutex();
    const b = m.withLock(readLocked, {});
    return a *% 100 +% b;
}

noinline fn mutateLocal(x: *u64) void {
    x.* = x.* *% 3 +% 12;
}

noinline fn incLocal(x: *u64) void {
    x.* +%= 1;
}

noinline fn nocaptureLocalMutation(seed: u64) u64 {
    var x: u64 = seed;
    // `mutateLocal(&x)` is a Core Zest void-return call (`nocapture`):
    // it MUST still invalidate cached `seed` for `x`, while the subsequent
    // unrelated `noopWork(0)` MUST NOT invalidate `x`.
    mutateLocal(&x);
    const after_mut = x;
    noopWork(0);
    const after_noop = x;
    return after_mut +% after_noop;
}

noinline fn nocaptureLocalLoop(n: usize) u64 {
    var x: u64 = 0;
    var sum: u64 = 0;
    var i: usize = 0;
    while (i < n) : (i += 1) {
        incLocal(&x);
        noopWork(i);
        sum +%= x;
    }
    return sum;
}

noinline fn computeBigSret(cfg: *const Config, data: []const u32) BigResult {
    var s0: u64 = cfg.bias;
    var s1: u64 = 0;
    var i: usize = 0;
    while (i < data.len) : (i += 1) {
        const v: u64 = data[i];
        s0 +%= v *% cfg.scale;
        s1 ^= v;
    }
    return .{
        .a = s0,
        .b = s1,
        .c = cfg.scale +% cfg.bias,
        .d = data.len,
    };
}

noinline fn deadTrailingLocalStore(x: u64) u64 {
    var tmp: [4]u64 = .{ x, x +% 1, x +% 2, x +% 3 };
    const r = tmp[0] +% tmp[1];
    tmp[2] = x *% 99;
    tmp[3] = x *% 77;
    return r;
}

fn incAtomicWorker(a: *std.atomic.Value(u32)) void {
    _ = a.fetchAdd(1, .monotonic);
}

noinline fn launchInc(sc: *std.zest.Scope, a: *std.atomic.Value(u32)) !void {
    try sc.spawn(incAtomicWorker, .{a});
}

noinline fn scopeCaptureAtomicAfterWait() !u32 {
    var a: std.atomic.Value(u32) = .init(10);
    var sc = std.zest.Scope.init();
    defer sc.deinit();
    // `launchInc` receives `*std.zest.Scope` and spawns a thread capturing `&a` until
    // `sc.waitAll()`. `launchInc` MUST NOT mark `&a` as `nocapture`, otherwise ZestSSA
    // could treat `a` as uncaptured and forward the initial `10` across `sc.waitAll()`!
    try launchInc(&sc, &a);
    sc.waitAll();
    return a.raw;
}

test "zest-3p1 e2e: disjoint slice SIMD map & LICM across lengths 0..67" {
    var a: [67]u32 = @splat(0);
    var b: [67]u32 = @splat(0);
    var dst: [67]u32 = @splat(0);
    var i: usize = 0;
    while (i < a.len) : (i += 1) {
        a[i] = @as(u32, @truncate(i *% 17 +% 3));
        b[i] = @as(u32, @truncate(i *% 29 +% 11));
    }

    var len: usize = 0;
    while (len <= a.len) : (len += 1) {
        @memset(&dst, 0xdeadbeef);
        vecAddMap(dst[0..len], a[0..len], b[0..len]);
        var j: usize = 0;
        while (j < len) : (j += 1) {
            try testing.expectEqual(a[j] +% b[j], dst[j]);
        }
        if (len < dst.len) {
            try testing.expectEqual(@as(u32, 0xdeadbeef), dst[len]);
        }
    }

    var fill_dst: [32]u32 = @splat(0);
    const src_vals: [4]u32 = .{ 100, 200, 300, 400 };
    fillFromConstFirst(&fill_dst, &src_vals);
    var k: usize = 0;
    while (k < fill_dst.len) : (k += 1) {
        try testing.expectEqual(@as(u32, 100 +% @as(u32, @truncate(k))), fill_dst[k]);
    }
}

test "zest-3p1 e2e: const_ro Config load forwarding, LICM, and BCE across calls" {
    const cfg: Config = .{ .scale = 7, .bias = 13, .limit = 16 };
    const data: [16]u32 = .{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16 };

    try testing.expectEqual(@as(u64, 7 + 7 + 13), configStraightLineAcrossCall(&cfg));

    // sum_{k=1..16} (k * 7 + 13 + 7) = 136 * 7 + 16 * 20 = 952 + 320 = 1272
    try testing.expectEqual(@as(u64, 1272), configSumAcrossCalls(&cfg, &data));
}

test "zest-3p1 e2e soundness: *const AtomicBox & std.zest.Mutex mutations across calls MUST be observed" {
    g_atomic.store(10, .monotonic);
    // first = 10, bumpGlobalAtomic() -> 11, second = 11 => 10*100 + 11 = 1011!
    try testing.expectEqual(@as(u32, 1011), readAtomicAcrossCall(&g_atomic));

    g_atomic.store(0, .monotonic);
    // Loop 5x: counter becomes 1, 2, 3, 4, 5 => sum = 15!
    try testing.expectEqual(@as(u32, 15), readAtomicLoop(&g_atomic, 5));

    // Struct wrapping `std.atomic.Value(u32)` MUST NOT receive `const_ro` metadata!
    const box: AtomicBox = .{ .counter = .init(9), .tag = 7 };
    try testing.expectEqual(@as(u32, 23), readAtomicBoxTag(&box));

    // Mutex mutation across call MUST be observed too!
    g_mutex_val.withLock(struct {
        fn reset(v: *u32) void {
            v.* = 5;
        }
    }.reset, {});
    // a = 5, bumpGlobalMutex() -> 8, b = 8 => 5*100 + 8 = 508!
    try testing.expectEqual(@as(u32, 508), readMutexAcrossCall(&g_mutex_val));
}

test "zest-3p1 e2e soundness: nocapture local &x mutation observed while unrelated call preserves x" {
    // seed = 10 -> mutateLocal => 10*3 + 12 = 42 -> 42 + 42 = 84 (NOT 20!)
    try testing.expectEqual(@as(u64, 84), nocaptureLocalMutation(10));
    // sum_{i=1..10} i = 55
    try testing.expectEqual(@as(u64, 55), nocaptureLocalLoop(10));
}

test "zest-3p1 e2e: sret return & dead trailing local store before ret" {
    const cfg: Config = .{ .scale = 3, .bias = 5, .limit = 4 };
    const data: [4]u32 = .{ 2, 4, 6, 8 };
    const res = computeBigSret(&cfg, &data);
    // s0 = 5 + (2+4+6+8)*3 = 65; s1 = 2^4^6^8 = 8
    try testing.expectEqual(@as(u64, 65), res.a);
    try testing.expectEqual(@as(u64, 8), res.b);
    try testing.expectEqual(@as(u64, 8), res.c);
    try testing.expectEqual(@as(u64, 4), res.d);

    try testing.expectEqual(@as(u64, 41), deadTrailingLocalStore(20));
}

test "zest-3p1 e2e soundness: Core Zest helper taking *std.zest.Scope MUST NOT mark pointer args nocapture" {
    try testing.expectEqual(@as(u32, 11), try scopeCaptureAtomicAfterWait());
}
