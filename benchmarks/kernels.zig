//! Pillar 1: Benchmark driver for the 10-kernel suite (`kernels_core.zig`).
//!
//! Why split into a thin driver + `kernels_core` module:
//! - `kernels_core.zig` is 100% Core-Zest-clean AND 100% standard Zig 0.17.1, so
//!   the exact same source file compiles across Upstream Zig (`LLVM` / `-fno-llvm`),
//!   Zest (`ZestSSA`), and Zest Core (`-fzest` on the `kernels_core` module).
//! - All `mmap` allocations, page-faulting buffer initializations, and `munmap`
//!   teardowns happen strictly OUTSIDE the timed region so every reported timing
//!   measures pure compute.

const std = @import("std");
const k = @import("kernels_core");

fn elapsedNs(io: std.Io, t0: std.Io.Timestamp) u64 {
    const t1 = std.Io.Clock.awake.now(io);
    const ns = t0.durationTo(t1).nanoseconds;
    return if (ns > 0) @intCast(ns) else 0;
}

pub fn main(init: std.process.Init) !void {
    const io = init.io;
    const alloc = std.heap.page_allocator;

    const names = [10][]const u8{
        "dot_f64",
        "saxpy_f32",
        "matmul_f64",
        "mandelbrot",
        "crc32_stream",
        "fnv1a_json_scan",
        "utf8_validate",
        "quicksort_u64",
        "hashmap_churn",
        "sha256_bench",
    };

    var times_ns: [10]u64 = @splat(0);
    var hashes: [10]u64 = @splat(0);

    // 1. dot_f64
    {
        var a: std.ArrayList(f64) = .empty;
        defer a.deinit(alloc);
        try a.resize(alloc, k.dot_len);
        var b: std.ArrayList(f64) = .empty;
        defer b.deinit(alloc);
        try b.resize(alloc, k.dot_len);
        k.initDotF64(a.items, b.items);

        const t0 = std.Io.Clock.awake.now(io);
        hashes[0] = k.runDotF64(a.items, b.items);
        times_ns[0] = elapsedNs(io, t0);
    }

    // 2. saxpy_f32
    {
        var x: std.ArrayList(f32) = .empty;
        defer x.deinit(alloc);
        try x.resize(alloc, k.saxpy_len);
        var y: std.ArrayList(f32) = .empty;
        defer y.deinit(alloc);
        try y.resize(alloc, k.saxpy_len);
        k.initSaxpyF32(x.items, y.items);

        const t0 = std.Io.Clock.awake.now(io);
        hashes[1] = k.runSaxpyF32(y.items, x.items);
        times_ns[1] = elapsedNs(io, t0);
    }

    // 3. matmul_f64
    {
        var a: std.ArrayList(f64) = .empty;
        defer a.deinit(alloc);
        try a.resize(alloc, k.matmul_total);
        var b: std.ArrayList(f64) = .empty;
        defer b.deinit(alloc);
        try b.resize(alloc, k.matmul_total);
        var c: std.ArrayList(f64) = .empty;
        defer c.deinit(alloc);
        try c.resize(alloc, k.matmul_total);
        k.initMatmulF64(a.items, b.items, c.items);

        const t0 = std.Io.Clock.awake.now(io);
        hashes[2] = k.runMatmulF64(c.items, a.items, b.items);
        times_ns[2] = elapsedNs(io, t0);
    }

    // 4. mandelbrot
    {
        const t0 = std.Io.Clock.awake.now(io);
        hashes[3] = k.runMandelbrot();
        times_ns[3] = elapsedNs(io, t0);
    }

    // 5. crc32_stream
    {
        var buf: std.ArrayList(u8) = .empty;
        defer buf.deinit(alloc);
        try buf.resize(alloc, k.crc32_len);
        k.initCrc32Buf(buf.items);

        const t0 = std.Io.Clock.awake.now(io);
        hashes[4] = k.runCrc32Stream(buf.items);
        times_ns[4] = elapsedNs(io, t0);
    }

    // 6. fnv1a_json_scan
    {
        var payload: std.ArrayList(u8) = .empty;
        defer payload.deinit(alloc);
        try payload.resize(alloc, k.json_total_len);
        k.initJsonPayload(payload.items);

        const t0 = std.Io.Clock.awake.now(io);
        hashes[5] = k.runFnv1aJsonScan(payload.items);
        times_ns[5] = elapsedNs(io, t0);
    }

    // 7. utf8_validate
    {
        var buf: std.ArrayList(u8) = .empty;
        defer buf.deinit(alloc);
        try buf.resize(alloc, k.utf8_total_len);
        k.initUtf8Buf(buf.items);

        const t0 = std.Io.Clock.awake.now(io);
        hashes[6] = try k.runUtf8Validate(buf.items);
        times_ns[6] = elapsedNs(io, t0);
    }

    // 8. quicksort_u64
    {
        var data: std.ArrayList(u64) = .empty;
        defer data.deinit(alloc);
        try data.resize(alloc, k.qsort_total);
        k.initQuicksortBuf(data.items);

        const t0 = std.Io.Clock.awake.now(io);
        hashes[7] = try k.runQuicksortU64(data.items);
        times_ns[7] = elapsedNs(io, t0);
    }

    // 9. hashmap_churn
    {
        var map = std.AutoHashMap(u64, u64).init(alloc);
        defer map.deinit();
        try map.ensureTotalCapacity(k.hashmap_capacity);

        const t0 = std.Io.Clock.awake.now(io);
        hashes[8] = try k.runHashmapChurn(&map);
        times_ns[8] = elapsedNs(io, t0);
    }

    // 10. sha256_bench
    {
        var buf: std.ArrayList(u8) = .empty;
        defer buf.deinit(alloc);
        try buf.resize(alloc, k.sha256_len);
        k.initSha256Buf(buf.items);

        const t0 = std.Io.Clock.awake.now(io);
        hashes[9] = k.runSha256(buf.items);
        times_ns[9] = elapsedNs(io, t0);
    }

    var total_ns: u64 = 0;
    for (0..10) |idx| {
        total_ns += times_ns[idx];
        std.debug.print("KERNEL {s:<16} {d:>12} 0x{x:0>16}\n", .{ names[idx], times_ns[idx], hashes[idx] });
    }
    std.debug.print("TOTAL  {d}\n", .{total_ns});
}
