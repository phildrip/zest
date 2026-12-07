//! Permanent 4-kernel runtime microbenchmark for ZestOpt (`-OReleaseFast -fno-llvm` vs `-fllvm`).
//!
//! Run with:
//!   ./zig-out/bin/zig build-exe -OReleaseFast -fno-llvm zest-tests/bench.zig -femit-bin=/tmp/zest_bench && /tmp/zest_bench
//!   zig build-exe -OReleaseFast -fllvm zest-tests/bench.zig -femit-bin=/tmp/llvm_bench && /tmp/llvm_bench

const std = @import("std");

fn mixStep(acc: u64, byte: u8) u64 {
    return (acc ^ @as(u64, byte)) *% 0x100000001b3;
}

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

fn elapsedMs(io: std.Io, t0: std.Io.Timestamp) i64 {
    const t1 = std.Io.Clock.awake.now(io);
    return @intCast(@divTrunc(t0.durationTo(t1).nanoseconds, std.time.ns_per_ms));
}

pub fn main(init: std.process.Init) !void {
    const io = init.io;
    var bytes: [1024]u8 = @splat(0);
    for (&bytes, 0..) |*b, i| b.* = @truncate(i *% 31 +% 17);

    var u64s: [1024]u64 = @splat(0);
    for (&u64s, 0..) |*v, i| v.* = @as(u64, i) *% 2654435761 +% 1;

    const t_all = std.Io.Clock.awake.now(io);

    const t0 = std.Io.Clock.awake.now(io);
    const r0 = benchKalman(20_000_000);
    const ms0 = elapsedMs(io, t0);

    const t1 = std.Io.Clock.awake.now(io);
    const r1 = benchChecksum(200_000, &bytes);
    const ms1 = elapsedMs(io, t1);

    const t2 = std.Io.Clock.awake.now(io);
    const r2 = benchSliceSum(200_000, &u64s);
    const ms2 = elapsedMs(io, t2);

    const t3 = std.Io.Clock.awake.now(io);
    const r3 = benchStraightLine(100_000, &u64s);
    const ms3 = elapsedMs(io, t3);

    const ms_all = elapsedMs(io, t_all);

    std.debug.print(
        \\benchKalman      : {d:>4} ms  (0x{x:0>16})
        \\benchChecksum    : {d:>4} ms  (0x{x:0>16})
        \\benchSliceSum    : {d:>4} ms  (0x{x:0>16})
        \\benchStraightLine: {d:>4} ms  (0x{x:0>16})
        \\TOTAL            : {d:>4} ms
        \\
    , .{ ms0, r0, ms1, r1, ms2, r2, ms3, r3, ms_all });

    if (r0 != 0xc1d3be794e54c034 or
        r1 != 0x866cae1bd9879960 or
        r2 != 0x12f0b36317628000 or
        r3 != 0x4818c4dbe9613830)
    {
        return error.GoldenMismatch;
    }
}
