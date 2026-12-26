//! Unit and parity tests for heterogeneous CPU+GPU execution (`std.zest.gpu.cpu_exec`).
//!
//! Verifies host CPU capability detection, cache-blocked SIMD FP32 GEMM parity across
//! odd/small/multi-threaded shapes and partial row slices, 18-byte Q4_0 FP16-scale
//! GEMV and MoE expert parity against scalar references, and concurrent CPU+GPU split
//! coordination including clean thread joining on GPU errors.

const std = @import("std");
const testing = std.testing;
const gpu = std.zest.gpu;
const schedule = gpu.schedule;
const cpu_exec = gpu.cpu_exec;

fn refGemmRows(
    a: []const f32,
    b: []const f32,
    c: []f32,
    m_start: u32,
    m_count: u32,
    n: u32,
    k: u32,
) void {
    const nu: usize = n;
    const ku: usize = k;
    var row: usize = m_start;
    const row_end: usize = @as(usize, m_start) + @as(usize, m_count);
    while (row < row_end) : (row += 1) {
        var col: usize = 0;
        while (col < nu) : (col += 1) {
            var acc: f64 = 0.0;
            var kk: usize = 0;
            while (kk < ku) : (kk += 1) {
                acc += @as(f64, a[row * ku + kk]) * @as(f64, b[kk * nu + col]);
            }
            c[row * nu + col] = @floatCast(acc);
        }
    }
}

fn fillDeterministicMatrix(buf: []f32, seed: u32) void {
    var s: u32 = seed;
    for (buf) |*dst| {
        s = s *% 1664525 +% 1013904223;
        const v: i32 = @as(i32, @intCast((s >> 16) & 0x1f)) - 16;
        dst.* = @as(f32, @floatFromInt(v)) * 0.0625;
    }
}

fn refQ4GemvRows(
    weights_q4: []const u8,
    x: []const f32,
    y: []f32,
    row_start: u32,
    row_count: u32,
    k: u32,
) void {
    const blocks_per_row: usize = @as(usize, k) / 32;
    const row_bytes: usize = blocks_per_row * 18;
    var r: usize = row_start;
    const r_end: usize = @as(usize, row_start) + @as(usize, row_count);
    while (r < r_end) : (r += 1) {
        const row_base = r * row_bytes;
        var acc: f64 = 0.0;
        var b: usize = 0;
        while (b < blocks_per_row) : (b += 1) {
            const blk = weights_q4[row_base + b * 18 ..][0..18];
            const scale_bits = std.mem.readInt(u16, blk[0..2], .little);
            const scale: f64 = @floatCast(@as(f16, @bitCast(scale_bits)));
            const x_base = b * 32;
            var byte_i: usize = 0;
            while (byte_i < 16) : (byte_i += 1) {
                const byte = blk[2 + byte_i];
                const lo: f64 = @floatFromInt(@as(i32, byte & 0xf) - 8);
                const hi: f64 = @floatFromInt(@as(i32, byte >> 4) - 8);
                acc += lo * scale * @as(f64, x[x_base + byte_i * 2]);
                acc += hi * scale * @as(f64, x[x_base + byte_i * 2 + 1]);
            }
        }
        y[r] = @floatCast(acc);
    }
}

fn fillDeterministicQ4(weights_q4: []u8, rows: u32, k: u32, seed: u32) void {
    const blocks_per_row: usize = @as(usize, k) / 32;
    var s: u32 = seed;
    for (0..rows) |r| {
        for (0..blocks_per_row) |b| {
            const off = (r * blocks_per_row + b) * 18;
            s = s *% 1664525 +% 1013904223;
            const scale_f32: f32 = (@as(f32, @floatFromInt((s >> 16) & 0xf)) + 1.0) * 0.03125;
            const scale_f16: f16 = @floatCast(scale_f32);
            std.mem.writeInt(u16, weights_q4[off..][0..2], @bitCast(scale_f16), .little);
            for (0..16) |byte_i| {
                s = s *% 1664525 +% 1013904223;
                weights_q4[off + 2 + byte_i] = @truncate(s >> 16);
            }
        }
    }
}

test "detectHostCpuCaps returns sane core count, SIMD width, and memory domain" {
    const caps = cpu_exec.detectHostCpuCaps();
    try testing.expect(caps.physical_cores >= 1);
    try testing.expect(caps.logical_threads >= caps.physical_cores);
    try testing.expect(caps.simd_width_bits >= 128);
    try testing.expect(caps.simd_width_bits <= 512);
    try testing.expect(caps.l2_cache_bytes > 0);
    try testing.expect(caps.l3_cache_bytes >= caps.l2_cache_bytes);
    try testing.expectEqual(@as(u16, 0), caps.memory_domain_id);
    try testing.expect(caps.effectivePeakGflopsF32() > 0.0);
}

test "gemmF32Rows matches exact reference across tiny odd, medium, and multi-threaded shapes" {
    const shapes = [_]struct { m: u32, n: u32, k: u32, threads: u32 }{
        .{ .m = 17, .n = 19, .k = 23, .threads = 1 },
        .{ .m = 64, .n = 64, .k = 64, .threads = 1 },
        .{ .m = 64, .n = 64, .k = 64, .threads = 4 },
        .{ .m = 257, .n = 131, .k = 97, .threads = 8 },
    };

    for (shapes, 0..) |sh, idx| {
        const a = try testing.allocator.alloc(f32, @as(usize, sh.m) * @as(usize, sh.k));
        defer testing.allocator.free(a);
        const b = try testing.allocator.alloc(f32, @as(usize, sh.k) * @as(usize, sh.n));
        defer testing.allocator.free(b);
        const c_got = try testing.allocator.alloc(f32, @as(usize, sh.m) * @as(usize, sh.n));
        defer testing.allocator.free(c_got);
        const c_ref = try testing.allocator.alloc(f32, @as(usize, sh.m) * @as(usize, sh.n));
        defer testing.allocator.free(c_ref);

        fillDeterministicMatrix(a, @intCast(100 + idx * 17));
        fillDeterministicMatrix(b, @intCast(200 + idx * 31));
        @memset(c_got, -999.0);
        @memset(c_ref, 0.0);

        cpu_exec.gemmF32Rows(a, b, c_got, 0, sh.m, sh.n, sh.k, sh.threads);
        refGemmRows(a, b, c_ref, 0, sh.m, sh.n, sh.k);

        var max_abs: f32 = 0.0;
        for (c_got, c_ref) |got, ref| {
            const diff = @abs(got - ref);
            if (diff > max_abs) max_abs = diff;
        }
        try testing.expect(max_abs <= 1e-4);
    }
}

test "gemmF32Rows partial row slice leaves rows outside [m_start, m_start+m_count) untouched" {
    const m: u32 = 80;
    const n: u32 = 53;
    const k: u32 = 71;
    const m_start: u32 = 21;
    const m_count: u32 = 37;
    const sentinel: f32 = 12345.25;

    const a = try testing.allocator.alloc(f32, @as(usize, m) * @as(usize, k));
    defer testing.allocator.free(a);
    const b = try testing.allocator.alloc(f32, @as(usize, k) * @as(usize, n));
    defer testing.allocator.free(b);
    const c_got = try testing.allocator.alloc(f32, @as(usize, m) * @as(usize, n));
    defer testing.allocator.free(c_got);
    const c_ref = try testing.allocator.alloc(f32, @as(usize, m) * @as(usize, n));
    defer testing.allocator.free(c_ref);

    fillDeterministicMatrix(a, 777);
    fillDeterministicMatrix(b, 888);
    @memset(c_got, sentinel);
    @memset(c_ref, sentinel);

    cpu_exec.gemmF32Rows(a, b, c_got, m_start, m_count, n, k, 4);
    refGemmRows(a, b, c_ref, m_start, m_count, n, k);

    for (0..m) |r| {
        for (0..n) |col| {
            const idx = r * n + col;
            if (r < m_start or r >= m_start + m_count) {
                try testing.expectEqual(sentinel, c_got[idx]);
            } else {
                try testing.expect(@abs(c_got[idx] - c_ref[idx]) <= 1e-4);
            }
        }
    }

    // Zero k zeros target slice cleanly without touching neighbors.
    @memset(c_got, sentinel);
    cpu_exec.gemmF32Rows(a, b, c_got, m_start, m_count, n, 0, 2);
    for (0..m) |r| {
        for (0..n) |col| {
            const idx = r * n + col;
            if (r < m_start or r >= m_start + m_count) {
                try testing.expectEqual(sentinel, c_got[idx]);
            } else {
                try testing.expectEqual(@as(f32, 0.0), c_got[idx]);
            }
        }
    }
}

test "q4GemvRows matches scalar reference across multiple blocks, odd row_count, and partial slice" {
    const total_rows: u32 = 73;
    const k: u32 = 256; // 8 blocks of 32 weights per row
    const blocks_per_row: usize = k / 32;
    const weights = try testing.allocator.alloc(u8, @as(usize, total_rows) * blocks_per_row * 18);
    defer testing.allocator.free(weights);
    const x = try testing.allocator.alloc(f32, k);
    defer testing.allocator.free(x);
    const y_got = try testing.allocator.alloc(f32, total_rows);
    defer testing.allocator.free(y_got);
    const y_ref = try testing.allocator.alloc(f32, total_rows);
    defer testing.allocator.free(y_ref);

    fillDeterministicQ4(weights, total_rows, k, 42);
    fillDeterministicMatrix(x, 99);

    // Full range multi-threaded.
    @memset(y_got, -1.0);
    @memset(y_ref, -1.0);
    cpu_exec.q4GemvRows(weights, x, y_got, 0, total_rows, k, 4);
    refQ4GemvRows(weights, x, y_ref, 0, total_rows, k);
    for (y_got, y_ref) |got, ref| {
        try testing.expect(@abs(got - ref) <= 1e-3);
    }

    // Partial slice leaves neighboring rows untouched.
    const sentinel: f32 = -777.5;
    @memset(y_got, sentinel);
    @memset(y_ref, sentinel);
    cpu_exec.q4GemvRows(weights, x, y_got, 19, 31, k, 4);
    refQ4GemvRows(weights, x, y_ref, 19, 31, k);
    for (0..total_rows) |r| {
        if (r < 19 or r >= 50) {
            try testing.expectEqual(sentinel, y_got[r]);
        } else {
            try testing.expect(@abs(y_got[r] - y_ref[r]) <= 1e-3);
        }
    }
}

test "moeExpertsQ4 computes selected expert slice matching scalar Q4_0 reference" {
    const num_total_experts: u32 = 8;
    const rows_per_expert: u32 = 19;
    const k: u32 = 128;
    const expert_bytes: usize = @as(usize, rows_per_expert) * (k / 32) * 18;
    const experts_q4 = try testing.allocator.alloc(u8, @as(usize, num_total_experts) * expert_bytes);
    defer testing.allocator.free(experts_q4);
    fillDeterministicQ4(experts_q4, num_total_experts * rows_per_expert, k, 314);

    const x = try testing.allocator.alloc(f32, k);
    defer testing.allocator.free(x);
    fillDeterministicMatrix(x, 271);

    const selected = [_]u32{ 5, 1, 7, 2 };
    const y_got = try testing.allocator.alloc(f32, selected.len * rows_per_expert);
    defer testing.allocator.free(y_got);
    const y_ref = try testing.allocator.alloc(f32, selected.len * rows_per_expert);
    defer testing.allocator.free(y_ref);

    const sentinel: f32 = 555.25;
    @memset(y_got, sentinel);
    @memset(y_ref, sentinel);

    // Run experts [1..3) (i.e. selected[1]=1 and selected[2]=7).
    cpu_exec.moeExpertsQ4(experts_q4, &selected, x, y_got, 1, 2, rows_per_expert, k, 4);
    for (1..3) |e| {
        const eid = selected[e];
        const w_slice = experts_q4[eid * expert_bytes ..][0..expert_bytes];
        const out_slice = y_ref[e * rows_per_expert ..][0..rows_per_expert];
        refQ4GemvRows(w_slice, x, out_slice, 0, rows_per_expert, k);
    }

    for (0..selected.len) |e| {
        for (0..rows_per_expert) |r| {
            const idx = e * rows_per_expert + r;
            if (e < 1 or e >= 3) {
                try testing.expectEqual(sentinel, y_got[idx]);
            } else {
                try testing.expect(@abs(y_got[idx] - y_ref[idx]) <= 1e-3);
            }
        }
    }
}

test "runHeteroSplit produces exact GEMM parity across 0%, 25%, 50%, 75%, 100% splits" {
    const m: u32 = 128;
    const n: u32 = 96;
    const k: u32 = 80;

    const a = try testing.allocator.alloc(f32, m * k);
    defer testing.allocator.free(a);
    const b = try testing.allocator.alloc(f32, k * n);
    defer testing.allocator.free(b);
    const c_got = try testing.allocator.alloc(f32, m * n);
    defer testing.allocator.free(c_got);
    const c_ref = try testing.allocator.alloc(f32, m * n);
    defer testing.allocator.free(c_ref);

    fillDeterministicMatrix(a, 11);
    fillDeterministicMatrix(b, 22);
    refGemmRows(a, b, c_ref, 0, m, n, k);

    const MockGpuCtx = struct {
        a: []const f32,
        b: []const f32,
        c: []f32,
        n: u32,
        k: u32,
        rows_executed: u32 = 0,
    };
    const CpuCtx = struct {
        a: []const f32,
        b: []const f32,
        c: []f32,
        n: u32,
        k: u32,
        threads: u32,
        rows_executed: u32 = 0,
    };

    const gpuFn = struct {
        fn run(ctx: *MockGpuCtx, row_start: u32, row_count: u32) anyerror!void {
            ctx.rows_executed += row_count;
            refGemmRows(ctx.a, ctx.b, ctx.c, row_start, row_count, ctx.n, ctx.k);
        }
    }.run;
    const cpuFn = struct {
        fn run(ctx: *CpuCtx, row_start: u32, row_count: u32) void {
            ctx.rows_executed += row_count;
            cpu_exec.gemmF32Rows(ctx.a, ctx.b, ctx.c, row_start, row_count, ctx.n, ctx.k, ctx.threads);
        }
    }.run;

    const shares = [_]u8{ 0, 25, 50, 75, 100 };
    for (shares) |share| {
        @memset(c_got, -123.0);
        const target: schedule.ExecTarget = if (share == 0)
            .cpu_only
        else if (share == 100)
            .gpu_only
        else
            .hetero_split;
        const plan = schedule.HeteroPlan{
            .target = target,
            .gpu_share_pct = share,
            .domain_relation = .same_memory_domain,
            .workload_class = .compute_bound,
            .cpu_threads = if (share == 100) 0 else 4,
        };
        var g_ctx: MockGpuCtx = .{ .a = a, .b = b, .c = c_got, .n = n, .k = k };
        var c_ctx: CpuCtx = .{ .a = a, .b = b, .c = c_got, .n = n, .k = k, .threads = 4 };

        try cpu_exec.runHeteroSplit(*MockGpuCtx, plan, m, 32, &g_ctx, gpuFn, &c_ctx, cpuFn);

        try testing.expectEqual(m, g_ctx.rows_executed + c_ctx.rows_executed);
        if (share == 0) try testing.expectEqual(@as(u32, 0), g_ctx.rows_executed);
        if (share == 100) try testing.expectEqual(@as(u32, 0), c_ctx.rows_executed);
        if (share > 0 and share < 100) {
            try testing.expect(g_ctx.rows_executed > 0);
            try testing.expect(c_ctx.rows_executed > 0);
        }
        for (c_got, c_ref) |got, ref| {
            try testing.expect(@abs(got - ref) <= 1e-4);
        }
    }
}

test "runHeteroSplit propagates GPU error and still joins CPU worker thread cleanly" {
    const FailGpuCtx = struct {
        called: bool = false,
    };
    const TrackCpuCtx = struct {
        finished: std.atomic.Value(u32) = .init(0),
        work_seen: std.atomic.Value(u32) = .init(0),
    };

    const failGpuFn = struct {
        fn run(ctx: *FailGpuCtx, _: u32, _: u32) anyerror!void {
            ctx.called = true;
            return error.DeviceLost;
        }
    }.run;
    const trackCpuFn = struct {
        fn run(ctx: *TrackCpuCtx, _: u32, count: u32) void {
            // Do a bit of deterministic CPU work so GPU fails while CPU is still in flight.
            var acc: u64 = 0;
            for (0..50_000) |i| {
                acc +%= i *% 2654435761;
            }
            std.mem.doNotOptimizeAway(acc);
            ctx.work_seen.store(count, .release);
            ctx.finished.store(1, .release);
        }
    }.run;

    const plan = schedule.HeteroPlan{
        .target = .hetero_split,
        .gpu_share_pct = 50,
        .domain_relation = .same_memory_domain,
        .workload_class = .compute_bound,
        .cpu_threads = 2,
    };
    var g_ctx: FailGpuCtx = .{};
    var c_ctx: TrackCpuCtx = .{};

    try testing.expectError(
        error.DeviceLost,
        cpu_exec.runHeteroSplit(*FailGpuCtx, plan, 128, 32, &g_ctx, failGpuFn, &c_ctx, trackCpuFn),
    );
    // Because runHeteroSplit joined the CPU worker thread before returning error.DeviceLost,
    // `finished` MUST already be 1 and `work_seen` MUST be 64 (zero thread leak / UAF).
    try testing.expect(g_ctx.called);
    try testing.expectEqual(@as(u32, 1), c_ctx.finished.load(.acquire));
    try testing.expectEqual(@as(u32, 64), c_ctx.work_seen.load(.acquire));
}

test "runHeteroSplit propagates failing !void cpu_fn error cleanly in cpu_only and hetero_split modes" {
    const OkGpuCtx = struct {
        finished: std.atomic.Value(u32) = .init(0),
    };
    const FailCpuCtx = struct {
        calls: std.atomic.Value(u32) = .init(0),
    };

    const okGpuFn = struct {
        fn run(ctx: *OkGpuCtx, _: u32, count: u32) anyerror!void {
            ctx.finished.store(count, .release);
        }
    }.run;
    const failCpuFn = struct {
        fn run(ctx: *FailCpuCtx, _: u32, _: u32) anyerror!void {
            _ = ctx.calls.fetchAdd(1, .acq_rel);
            return error.CpuWorkerFailed;
        }
    }.run;

    // 1. cpu_only path propagates error directly without invoking GPU.
    const cpu_only_plan = schedule.HeteroPlan{
        .target = .cpu_only,
        .gpu_share_pct = 0,
        .domain_relation = .same_memory_domain,
        .workload_class = .launch_bound,
        .cpu_threads = 1,
    };
    var g1: OkGpuCtx = .{};
    var c1: FailCpuCtx = .{};
    try testing.expectError(
        error.CpuWorkerFailed,
        cpu_exec.runHeteroSplit(*OkGpuCtx, cpu_only_plan, 64, 16, &g1, okGpuFn, &c1, failCpuFn),
    );
    try testing.expectEqual(@as(u32, 0), g1.finished.load(.acquire));
    try testing.expectEqual(@as(u32, 1), c1.calls.load(.acquire));

    // 2. hetero_split path joins spawned CPU thread, completes GPU work, and propagates CPU error.
    const split_plan = schedule.HeteroPlan{
        .target = .hetero_split,
        .gpu_share_pct = 50,
        .domain_relation = .same_memory_domain,
        .workload_class = .compute_bound,
        .cpu_threads = 2,
    };
    var g2: OkGpuCtx = .{};
    var c2: FailCpuCtx = .{};
    try testing.expectError(
        error.CpuWorkerFailed,
        cpu_exec.runHeteroSplit(*OkGpuCtx, split_plan, 128, 32, &g2, okGpuFn, &c2, failCpuFn),
    );
    try testing.expectEqual(@as(u32, 64), g2.finished.load(.acquire));
    try testing.expectEqual(@as(u32, 1), c2.calls.load(.acquire));
}

test "cpu_exec handles total_work == 0 and num_threads == 0 edge cases cleanly" {
    var a = [_]f32{ 1.0, 2.0, 3.0, 4.0 };
    var b = [_]f32{ 5.0, 6.0, 7.0, 8.0 };
    var c = [_]f32{ -1.0, -1.0, -1.0, -1.0 };

    // num_threads == 0 clamps safely to 1 thread and computes exact GEMM.
    cpu_exec.gemmF32Rows(&a, &b, &c, 0, 2, 2, 2, 0);
    try testing.expectApproxEqAbs(@as(f32, 19.0), c[0], 1e-5);
    try testing.expectApproxEqAbs(@as(f32, 22.0), c[1], 1e-5);
    try testing.expectApproxEqAbs(@as(f32, 43.0), c[2], 1e-5);
    try testing.expectApproxEqAbs(@as(f32, 50.0), c[3], 1e-5);

    // m_count == 0 is a safe no-op leaving c untouched.
    cpu_exec.gemmF32Rows(&a, &b, &c, 0, 0, 2, 2, 0);
    try testing.expectApproxEqAbs(@as(f32, 19.0), c[0], 1e-5);

    // q4GemvRows and moeExpertsQ4 with count == 0 and num_threads == 0.
    var w_q4: [18]u8 = @splat(0);
    var x: [32]f32 = @splat(1.0);
    var y = [_]f32{99.0};
    const eids = [_]u32{0};
    cpu_exec.q4GemvRows(&w_q4, &x, &y, 0, 0, 32, 0);
    try testing.expectEqual(@as(f32, 99.0), y[0]);
    cpu_exec.moeExpertsQ4(&w_q4, &eids, &x, &y, 0, 0, 1, 32, 0);
    try testing.expectEqual(@as(f32, 99.0), y[0]);
    cpu_exec.q4GemvRows(&w_q4, &x, &y, 0, 1, 32, 0);
    try testing.expectEqual(@as(f32, 0.0), y[0]);

    // runHeteroSplit with total_work == 0 invokes neither GPU nor CPU callback.
    const Counter = struct {
        n: u32 = 0,
        fn gpuCb(self: *@This(), _: u32, _: u32) anyerror!void {
            self.n += 1;
        }
        fn cpuCb(self: *@This(), _: u32, _: u32) void {
            self.n += 10;
        }
    };
    var ctr: Counter = .{};
    const plan = schedule.HeteroPlan{
        .target = .hetero_split,
        .gpu_share_pct = 50,
        .domain_relation = .same_memory_domain,
        .workload_class = .compute_bound,
        .cpu_threads = 0,
    };
    try cpu_exec.runHeteroSplit(*Counter, plan, 0, 64, &ctr, Counter.gpuCb, &ctr, Counter.cpuCb);
    try testing.expectEqual(@as(u32, 0), ctr.n);
}

test "q4GemvRows decodes negative, zero, and subnormal FP16 scales identically to IEEE f16" {
    // 6 blocks (k = 192) exercising positive normal, negative normal, +0, -0,
    // smallest positive subnormal (0x0001 = 2^-24), and negative max subnormal (0x83ff).
    const scale_bits_list = [_]u16{
        @bitCast(@as(f16, -0.5)),
        @bitCast(@as(f16, -1.25)),
        0x0000, // +0.0
        0x8000, // -0.0
        0x0001, // smallest positive subnormal (2^-24)
        0x83ff, // largest magnitude negative subnormal
    };
    const rows: u32 = scale_bits_list.len;
    const k: u32 = 32;
    var weights: [rows * 18]u8 = undefined;
    var x: [k]f32 = undefined;
    fillDeterministicMatrix(&x, 2026);
    // Keep x positive and well-scaled so even 2^-24 subnormal scale produces non-zero exact output.
    for (&x, 0..) |*xv, i| {
        xv.* = @as(f32, @floatFromInt(i + 1)) * 16.0;
    }

    for (scale_bits_list, 0..) |bits, r| {
        const off = r * 18;
        std.mem.writeInt(u16, weights[off..][0..2], bits, .little);
        for (0..16) |bi| {
            // Mix low/high nibbles both below and above zero-point 8.
            const lo: u8 = @intCast((bi * 3 + r) & 0xf);
            const hi: u8 = @intCast((bi * 5 + r + 7) & 0xf);
            weights[off + 2 + bi] = lo | (hi << 4);
        }
    }

    var y_got: [rows]f32 = @splat(std.math.nan(f32));
    var y_ref: [rows]f32 = @splat(0.0);
    cpu_exec.q4GemvRows(&weights, &x, &y_got, 0, rows, k, 2);
    refQ4GemvRows(&weights, &x, &y_ref, 0, rows, k);

    for (y_got, y_ref) |got, ref| {
        try testing.expect(std.math.isFinite(got));
        if (@abs(ref) < 1e-4) {
            try testing.expect(@abs(got - ref) <= 1e-7);
        } else {
            try testing.expectApproxEqRel(ref, got, 1e-5);
        }
    }
}

fn fillDeterministicF16(buf: []u16, seed: u32) void {
    var s: u32 = seed;
    for (buf) |*dst| {
        s = s *% 1664525 +% 1013904223;
        const v: i32 = @as(i32, @intCast((s >> 16) & 0x1f)) - 16;
        const f: f32 = @as(f32, @floatFromInt(v)) * 0.0625;
        dst.* = @bitCast(@as(f16, @floatCast(f)));
    }
}

fn refGemmF16NtRect(
    a: []const f32,
    w_f16: []const u16,
    c: []f32,
    m_start: u32,
    m_count: u32,
    n_start: u32,
    n_count: u32,
    n_total: u32,
    k: u32,
    accum: cpu_exec.AccumMode,
) void {
    const nu: usize = n_total;
    const ku: usize = k;
    var row: usize = m_start;
    const row_end: usize = @as(usize, m_start) + @as(usize, m_count);
    const col_end: usize = @as(usize, n_start) + @as(usize, n_count);
    while (row < row_end) : (row += 1) {
        var col: usize = n_start;
        while (col < col_end) : (col += 1) {
            var acc: f64 = switch (accum) {
                .overwrite => 0.0,
                .add_residual => @as(f64, c[row * nu + col]),
            };
            var kk: usize = 0;
            while (kk < ku) : (kk += 1) {
                const w_val: f32 = @floatCast(@as(f16, @bitCast(w_f16[col * ku + kk])));
                acc += @as(f64, a[row * ku + kk]) * @as(f64, w_val);
            }
            c[row * nu + col] = @floatCast(acc);
        }
    }
}

test "gemmF16WeightNtRows matches FP64 reference across odd, multi-threaded, and N-parallel shapes" {
    const shapes = [_]struct { m: u32, n: u32, k: u32, threads: u32 }{
        .{ .m = 17, .n = 19, .k = 23, .threads = 1 },
        .{ .m = 64, .n = 64, .k = 64, .threads = 4 },
        .{ .m = 257, .n = 131, .k = 97, .threads = 8 },
        // N-parallel paths (m_count < num_threads * 4) for LLM prefill shapes
        .{ .m = 24, .n = 640, .k = 192, .threads = 8 },
        .{ .m = 19, .n = 533, .k = 101, .threads = 8 },
        .{ .m = 32, .n = 1024, .k = 128, .threads = 16 },
    };

    for (shapes, 0..) |sh, idx| {
        const a = try testing.allocator.alloc(f32, @as(usize, sh.m) * @as(usize, sh.k));
        defer testing.allocator.free(a);
        const w = try testing.allocator.alloc(u16, @as(usize, sh.n) * @as(usize, sh.k));
        defer testing.allocator.free(w);
        const c_got = try testing.allocator.alloc(f32, @as(usize, sh.m) * @as(usize, sh.n));
        defer testing.allocator.free(c_got);
        const c_ref = try testing.allocator.alloc(f32, @as(usize, sh.m) * @as(usize, sh.n));
        defer testing.allocator.free(c_ref);

        fillDeterministicMatrix(a, @intCast(300 + idx * 17));
        fillDeterministicF16(w, @intCast(400 + idx * 31));

        // 1. Overwrite mode (poisoned with NaN to ensure zero uninitialized reads)
        @memset(c_got, std.math.nan(f32));
        @memset(c_ref, 0.0);
        cpu_exec.gemmF16WeightNtRows(a, w, c_got, 0, sh.m, sh.n, sh.k, sh.threads, .overwrite);
        refGemmF16NtRect(a, w, c_ref, 0, sh.m, 0, sh.n, sh.n, sh.k, .overwrite);

        var max_abs: f32 = 0.0;
        for (c_got, c_ref) |got, ref| {
            try testing.expect(std.math.isFinite(got));
            max_abs = @max(max_abs, @abs(got - ref));
        }
        try testing.expect(max_abs <= 1e-4);

        // 2. Add-residual mode (accumulates directly onto non-zero existing C)
        fillDeterministicMatrix(c_got, @intCast(500 + idx * 13));
        @memcpy(c_ref, c_got);
        cpu_exec.gemmF16WeightNtRows(a, w, c_got, 0, sh.m, sh.n, sh.k, sh.threads, .add_residual);
        refGemmF16NtRect(a, w, c_ref, 0, sh.m, 0, sh.n, sh.n, sh.k, .add_residual);

        max_abs = 0.0;
        for (c_got, c_ref) |got, ref| {
            try testing.expect(std.math.isFinite(got));
            max_abs = @max(max_abs, @abs(got - ref));
        }
        try testing.expect(max_abs <= 1e-4);
    }
}

test "gemmF16WeightNtRows partial row slice leaves neighboring rows untouched and handles k=0" {
    const m: u32 = 72;
    const n: u32 = 521;
    const k: u32 = 89;
    const m_start: u32 = 17;
    const m_count: u32 = 23; // exercises N-parallel path with 8 threads + partial m_start
    const sentinel: f32 = 9876.5;

    const a = try testing.allocator.alloc(f32, @as(usize, m) * @as(usize, k));
    defer testing.allocator.free(a);
    const w = try testing.allocator.alloc(u16, @as(usize, n) * @as(usize, k));
    defer testing.allocator.free(w);
    const c_got = try testing.allocator.alloc(f32, @as(usize, m) * @as(usize, n));
    defer testing.allocator.free(c_got);
    const c_ref = try testing.allocator.alloc(f32, @as(usize, m) * @as(usize, n));
    defer testing.allocator.free(c_ref);

    fillDeterministicMatrix(a, 101);
    fillDeterministicF16(w, 202);

    // Overwrite partial slice
    @memset(c_got, sentinel);
    @memset(c_ref, sentinel);
    cpu_exec.gemmF16WeightNtRows(a, w, c_got, m_start, m_count, n, k, 8, .overwrite);
    refGemmF16NtRect(a, w, c_ref, m_start, m_count, 0, n, n, k, .overwrite);
    for (0..m) |r| {
        for (0..n) |col| {
            const idx = r * n + col;
            if (r < m_start or r >= m_start + m_count) {
                try testing.expectEqual(sentinel, c_got[idx]);
            } else {
                try testing.expect(@abs(c_got[idx] - c_ref[idx]) <= 1e-4);
            }
        }
    }

    // Add-residual partial slice
    fillDeterministicMatrix(c_got, 303);
    for (0..m) |r| {
        if (r < m_start or r >= m_start + m_count) {
            @memset(c_got[r * n ..][0..n], sentinel);
        }
    }
    @memcpy(c_ref, c_got);
    cpu_exec.gemmF16WeightNtRows(a, w, c_got, m_start, m_count, n, k, 8, .add_residual);
    refGemmF16NtRect(a, w, c_ref, m_start, m_count, 0, n, n, k, .add_residual);
    for (0..m) |r| {
        for (0..n) |col| {
            const idx = r * n + col;
            if (r < m_start or r >= m_start + m_count) {
                try testing.expectEqual(sentinel, c_got[idx]);
            } else {
                try testing.expect(@abs(c_got[idx] - c_ref[idx]) <= 1e-4);
            }
        }
    }

    // k == 0: overwrite zeroes target rows only; add_residual leaves target rows intact.
    @memset(c_got, sentinel);
    cpu_exec.gemmF16WeightNtRows(a, w, c_got, m_start, m_count, n, 0, 4, .overwrite);
    for (0..m) |r| {
        for (0..n) |col| {
            const expected: f32 = if (r < m_start or r >= m_start + m_count) sentinel else 0.0;
            try testing.expectEqual(expected, c_got[r * n + col]);
        }
    }
    @memset(c_got, sentinel);
    cpu_exec.gemmF16WeightNtRows(a, w, c_got, m_start, m_count, n, 0, 4, .add_residual);
    for (c_got) |v| try testing.expectEqual(sentinel, v);
}

test "gemmF16WeightNtCols partial column slice matches FP64 reference and preserves outside cols" {
    const m: u32 = 45;
    const n_total: u32 = 311;
    const n_start: u32 = 64;
    const n_count: u32 = 173;
    const k: u32 = 95;
    const sentinel: f32 = -4321.75;

    const a = try testing.allocator.alloc(f32, @as(usize, m) * @as(usize, k));
    defer testing.allocator.free(a);
    const w = try testing.allocator.alloc(u16, @as(usize, n_total) * @as(usize, k));
    defer testing.allocator.free(w);
    const c_got = try testing.allocator.alloc(f32, @as(usize, m) * @as(usize, n_total));
    defer testing.allocator.free(c_got);
    const c_ref = try testing.allocator.alloc(f32, @as(usize, m) * @as(usize, n_total));
    defer testing.allocator.free(c_ref);

    fillDeterministicMatrix(a, 601);
    fillDeterministicF16(w, 702);

    // Overwrite column slice
    @memset(c_got, sentinel);
    @memset(c_ref, sentinel);
    cpu_exec.gemmF16WeightNtCols(a, w, c_got, m, n_start, n_count, n_total, k, 4, .overwrite);
    refGemmF16NtRect(a, w, c_ref, 0, m, n_start, n_count, n_total, k, .overwrite);
    for (0..m) |r| {
        for (0..n_total) |col| {
            const idx = r * n_total + col;
            if (col < n_start or col >= n_start + n_count) {
                try testing.expectEqual(sentinel, c_got[idx]);
            } else {
                try testing.expect(@abs(c_got[idx] - c_ref[idx]) <= 1e-4);
            }
        }
    }

    // Add-residual column slice
    fillDeterministicMatrix(c_got, 803);
    for (0..m) |r| {
        for (0..n_total) |col| {
            if (col < n_start or col >= n_start + n_count) {
                c_got[r * n_total + col] = sentinel;
            }
        }
    }
    @memcpy(c_ref, c_got);
    cpu_exec.gemmF16WeightNtCols(a, w, c_got, m, n_start, n_count, n_total, k, 4, .add_residual);
    refGemmF16NtRect(a, w, c_ref, 0, m, n_start, n_count, n_total, k, .add_residual);
    for (0..m) |r| {
        for (0..n_total) |col| {
            const idx = r * n_total + col;
            if (col < n_start or col >= n_start + n_count) {
                try testing.expectEqual(sentinel, c_got[idx]);
            } else {
                try testing.expect(@abs(c_got[idx] - c_ref[idx]) <= 1e-4);
            }
        }
    }
}

test "gemmF16WeightNtRows decodes subnormal/zero/negative FP16 weights and runs via runHeteroSplit" {
    const m: u32 = 96;
    const n: u32 = 128;
    const k: u32 = 64;

    const a = try testing.allocator.alloc(f32, m * k);
    defer testing.allocator.free(a);
    const w = try testing.allocator.alloc(u16, n * k);
    defer testing.allocator.free(w);
    const c_got = try testing.allocator.alloc(f32, m * n);
    defer testing.allocator.free(c_got);
    const c_ref = try testing.allocator.alloc(f32, m * n);
    defer testing.allocator.free(c_ref);

    fillDeterministicMatrix(a, 911);
    fillDeterministicF16(w, 922);
    // Inject special FP16 encodings (+0, -0, min positive subnormal, max negative subnormal)
    const specials = [_]u16{ 0x0000, 0x8000, 0x0001, 0x83ff, @bitCast(@as(f16, -2.5)), @bitCast(@as(f16, 3.25)) };
    for (0..n) |ni| {
        w[ni * k + (ni % k)] = specials[ni % specials.len];
    }

    const MockGpuCtx = struct {
        a: []const f32,
        w: []const u16,
        c: []f32,
        n: u32,
        k: u32,
        accum: cpu_exec.AccumMode,
    };
    const CpuCtx = struct {
        a: []const f32,
        w: []const u16,
        c: []f32,
        n: u32,
        k: u32,
        threads: u32,
        accum: cpu_exec.AccumMode,
    };
    const gpuFn = struct {
        fn run(ctx: *MockGpuCtx, row_start: u32, row_count: u32) anyerror!void {
            refGemmF16NtRect(ctx.a, ctx.w, ctx.c, row_start, row_count, 0, ctx.n, ctx.n, ctx.k, ctx.accum);
        }
    }.run;
    const cpuFn = struct {
        fn run(ctx: *CpuCtx, row_start: u32, row_count: u32) void {
            cpu_exec.gemmF16WeightNtRows(ctx.a, ctx.w, ctx.c, row_start, row_count, ctx.n, ctx.k, ctx.threads, ctx.accum);
        }
    }.run;

    for ([_]cpu_exec.AccumMode{ .overwrite, .add_residual }) |accum| {
        if (accum == .overwrite) {
            @memset(c_got, std.math.nan(f32));
            @memset(c_ref, 0.0);
        } else {
            fillDeterministicMatrix(c_got, 933);
            @memcpy(c_ref, c_got);
        }
        refGemmF16NtRect(a, w, c_ref, 0, m, 0, n, n, k, accum);

        const plan = schedule.HeteroPlan{
            .target = .hetero_split,
            .gpu_share_pct = 65,
            .domain_relation = .same_memory_domain,
            .workload_class = .compute_bound,
            .cpu_threads = 8,
        };
        var g_ctx: MockGpuCtx = .{ .a = a, .w = w, .c = c_got, .n = n, .k = k, .accum = accum };
        var c_ctx: CpuCtx = .{ .a = a, .w = w, .c = c_got, .n = n, .k = k, .threads = 8, .accum = accum };
        try cpu_exec.runHeteroSplit(*MockGpuCtx, plan, m, 32, &g_ctx, gpuFn, &c_ctx, cpuFn);

        for (c_got, c_ref) |got, ref| {
            try testing.expect(std.math.isFinite(got));
            try testing.expect(@abs(got - ref) <= 1e-4);
        }
    }
}

test "persistent thread pool handles rapid alternating thread counts and clean shutdown/restart" {
    const m: u32 = 32;
    const n: u32 = 256;
    const k: u32 = 64;
    const a = try testing.allocator.alloc(f32, m * k);
    defer testing.allocator.free(a);
    const w = try testing.allocator.alloc(u16, n * k);
    defer testing.allocator.free(w);
    const c_got = try testing.allocator.alloc(f32, m * n);
    defer testing.allocator.free(c_got);
    const c_ref = try testing.allocator.alloc(f32, m * n);
    defer testing.allocator.free(c_ref);

    fillDeterministicMatrix(a, 1234);
    fillDeterministicF16(w, 5678);
    refGemmF16NtRect(a, w, c_ref, 0, m, 0, n, n, k, .overwrite);

    cpu_exec.warmThreadPool(16);
    defer cpu_exec.shutdownThreadPool();

    const seq = [_]u32{ 16, 2, 12, 4, 16, 8, 1, 16, 3, 12 };
    for (0..10) |_| {
        for (seq) |thr| {
            @memset(c_got, std.math.nan(f32));
            cpu_exec.gemmF16WeightNtRows(a, w, c_got, 0, m, n, k, thr, .overwrite);
            for (c_got, c_ref) |got, ref| {
                try testing.expect(std.math.isFinite(got));
                try testing.expect(@abs(got - ref) <= 1e-4);
            }
        }
    }

    // Verify clean shutdown and subsequent restart work identically.
    cpu_exec.shutdownThreadPool();
    @memset(c_got, std.math.nan(f32));
    cpu_exec.gemmF16WeightNtRows(a, w, c_got, 0, m, n, k, 6, .overwrite);
    for (c_got, c_ref) |got, ref| {
        try testing.expect(@abs(got - ref) <= 1e-4);
    }
}

test "kfd.flushCacheRange handles empty, unaligned, multi-line, and single-byte ranges safely" {
    var buf: [256]u8 align(64) = undefined;
    for (&buf, 0..) |*b, i| b.* = @truncate(i *% 37 +% 11);
    const base = @intFromPtr(&buf);

    // Empty range (no-op)
    gpu.kfd.flushCacheRange(base, 0);
    // Single-byte aligned and unaligned
    gpu.kfd.flushCacheRange(base, 1);
    gpu.kfd.flushCacheRange(base + 13, 1);
    // Exact cache line and unaligned multi-line spanning 4 lines
    gpu.kfd.flushCacheRange(base, 64);
    gpu.kfd.flushCacheRange(base + 13, 200);
    // Full buffer
    gpu.kfd.flushCacheRange(base, buf.len);

    // Data remains intact after full mfence+clflush+mfence writeback/invalidate.
    for (buf, 0..) |b, i| {
        try testing.expectEqual(@as(u8, @truncate(i *% 37 +% 11)), b);
    }
}

test "gemmF16WeightNtCols unaligned n_start and tiny-M N-parallel paths match FP64 reference" {
    // 1. Unaligned n_start = 7, n_count = 73 in n_total = 128
    {
        const m: u32 = 29;
        const n_total: u32 = 128;
        const n_start: u32 = 7;
        const n_count: u32 = 73;
        const k: u32 = 53;
        const sentinel: f32 = -3141.5;

        const a = try testing.allocator.alloc(f32, m * k);
        defer testing.allocator.free(a);
        const w = try testing.allocator.alloc(u16, n_total * k);
        defer testing.allocator.free(w);
        const c_got = try testing.allocator.alloc(f32, m * n_total);
        defer testing.allocator.free(c_got);
        const c_ref = try testing.allocator.alloc(f32, m * n_total);
        defer testing.allocator.free(c_ref);

        fillDeterministicMatrix(a, 1701);
        fillDeterministicF16(w, 1702);

        for ([_]cpu_exec.AccumMode{ .overwrite, .add_residual }) |accum| {
            if (accum == .overwrite) {
                @memset(c_got, sentinel);
                @memset(c_ref, sentinel);
            } else {
                fillDeterministicMatrix(c_got, 1703);
                for (0..m) |r| {
                    for (0..n_total) |col| {
                        if (col < n_start or col >= n_start + n_count) c_got[r * n_total + col] = sentinel;
                    }
                }
                @memcpy(c_ref, c_got);
            }
            cpu_exec.gemmF16WeightNtCols(a, w, c_got, m, n_start, n_count, n_total, k, 4, accum);
            refGemmF16NtRect(a, w, c_ref, 0, m, n_start, n_count, n_total, k, accum);
            for (0..m) |r| {
                for (0..n_total) |col| {
                    const idx = r * n_total + col;
                    if (col < n_start or col >= n_start + n_count) {
                        try testing.expectEqual(sentinel, c_got[idx]);
                    } else {
                        try testing.expect(@abs(c_got[idx] - c_ref[idx]) <= 1e-4);
                    }
                }
            }
        }
    }

    // 2. Tiny m_count in {1, 2, 3, 4} with wide n >= 64 exercising N-parallel path
    for ([_]u32{ 1, 2, 3, 4 }) |m_tiny| {
        const n: u32 = 192;
        const k: u32 = 71;
        const a = try testing.allocator.alloc(f32, m_tiny * k);
        defer testing.allocator.free(a);
        const w = try testing.allocator.alloc(u16, n * k);
        defer testing.allocator.free(w);
        const c_got = try testing.allocator.alloc(f32, m_tiny * n);
        defer testing.allocator.free(c_got);
        const c_ref = try testing.allocator.alloc(f32, m_tiny * n);
        defer testing.allocator.free(c_ref);

        fillDeterministicMatrix(a, 1800 + m_tiny);
        fillDeterministicF16(w, 1900 + m_tiny);

        for ([_]cpu_exec.AccumMode{ .overwrite, .add_residual }) |accum| {
            if (accum == .overwrite) {
                @memset(c_got, std.math.nan(f32));
                @memset(c_ref, 0.0);
            } else {
                fillDeterministicMatrix(c_got, 2000 + m_tiny);
                @memcpy(c_ref, c_got);
            }
            cpu_exec.gemmF16WeightNtRows(a, w, c_got, 0, m_tiny, n, k, 8, accum);
            refGemmF16NtRect(a, w, c_ref, 0, m_tiny, 0, n, n, k, accum);
            for (c_got, c_ref) |got, ref| {
                try testing.expect(std.math.isFinite(got));
                try testing.expect(@abs(got - ref) <= 1e-4);
            }
        }
    }
}

test "warmThreadPool under contention guarantees worker spawn and clean shutdown" {
    const m: u32 = 32;
    const n: u32 = 256;
    const k: u32 = 64;
    const a = try testing.allocator.alloc(f32, m * k);
    defer testing.allocator.free(a);
    const w = try testing.allocator.alloc(u16, n * k);
    defer testing.allocator.free(w);
    const c_got = try testing.allocator.alloc(f32, m * n);
    defer testing.allocator.free(c_got);
    const c_ref = try testing.allocator.alloc(f32, m * n);
    defer testing.allocator.free(c_ref);

    fillDeterministicMatrix(a, 2101);
    fillDeterministicF16(w, 2102);
    refGemmF16NtRect(a, w, c_ref, 0, m, 0, n, n, k, .overwrite);

    cpu_exec.shutdownThreadPool();
    defer cpu_exec.shutdownThreadPool();

    const Spinner = struct {
        a: []const f32,
        w: []const u16,
        c: []f32,
        stop: std.atomic.Value(u32) = .init(0),
        iters: std.atomic.Value(u32) = .init(0),

        fn run(self: *@This()) void {
            while (self.stop.load(.acquire) == 0) {
                cpu_exec.gemmF16WeightNtRows(self.a, self.w, self.c, 0, m, n, k, 2, .overwrite);
                _ = self.iters.fetchAdd(1, .release);
            }
        }
    };
    var spinner: Spinner = .{ .a = a, .w = w, .c = c_got };
    const t = try std.Thread.spawn(.{}, Spinner.run, .{&spinner});
    {
        defer {
            spinner.stop.store(1, .release);
            t.join();
        }
        // Spin until background worker is actively contending on g_pool.lock.
        while (spinner.iters.load(.acquire) < 2) {
            std.atomic.spinLoopHint();
        }
        // Must acquire locks cleanly under contention and warm to 8 threads.
        cpu_exec.warmThreadPool(8);
    }

    @memset(c_got, std.math.nan(f32));
    cpu_exec.gemmF16WeightNtRows(a, w, c_got, 0, m, n, k, 8, .overwrite);
    for (c_got, c_ref) |got, ref| {
        try testing.expect(@abs(got - ref) <= 1e-4);
    }
}

test "runHeteroSplit nested and concurrent invocations execute inline under lock contention with exact parity and error propagation" {
    const m: u32 = 64;
    const n: u32 = 64;
    const k: u32 = 64;
    const a = try testing.allocator.alloc(f32, m * k);
    defer testing.allocator.free(a);
    const w = try testing.allocator.alloc(u16, n * k);
    defer testing.allocator.free(w);
    const c_ref = try testing.allocator.alloc(f32, m * n);
    defer testing.allocator.free(c_ref);
    const c_outer = try testing.allocator.alloc(f32, m * n);
    defer testing.allocator.free(c_outer);
    const c_inner = try testing.allocator.alloc(f32, m * n);
    defer testing.allocator.free(c_inner);

    fillDeterministicMatrix(a, 2201);
    fillDeterministicF16(w, 2202);
    refGemmF16NtRect(a, w, c_ref, 0, m, 0, n, n, k, .overwrite);

    const plan = schedule.HeteroPlan{
        .target = .hetero_split,
        .gpu_share_pct = 50,
        .domain_relation = .same_memory_domain,
        .workload_class = .compute_bound,
        .cpu_threads = 2,
    };

    // 1. Nested runHeteroSplit inside cpu_fn (deterministic g_coord.lock contention!)
    const InnerCtx = struct {
        a: []const f32,
        w: []const u16,
        c: []f32,
        fail_gpu: bool = false,
        fail_cpu: bool = false,

        fn gpuFn(self: *@This(), start: u32, count: u32) anyerror!void {
            if (self.fail_gpu) return error.InnerGpuFailed;
            refGemmF16NtRect(self.a, self.w, self.c, start, count, 0, n, n, k, .overwrite);
        }
        fn cpuFn(self: *@This(), start: u32, count: u32) anyerror!void {
            if (self.fail_cpu) return error.InnerCpuFailed;
            cpu_exec.gemmF16WeightNtRows(self.a, self.w, self.c, start, count, n, k, 2, .overwrite);
        }
    };
    const OuterCtx = struct {
        a: []const f32,
        w: []const u16,
        c_outer: []f32,
        inner: *InnerCtx,
        plan: schedule.HeteroPlan,

        fn gpuFn(self: *@This(), start: u32, count: u32) anyerror!void {
            refGemmF16NtRect(self.a, self.w, self.c_outer, start, count, 0, n, n, k, .overwrite);
        }
        fn cpuFn(self: *@This(), start: u32, count: u32) anyerror!void {
            // Nested call while outer holds g_coord.lock -> exercises contended inline fallback!
            try cpu_exec.runHeteroSplit(*InnerCtx, self.plan, m, 16, self.inner, InnerCtx.gpuFn, self.inner, InnerCtx.cpuFn);
            cpu_exec.gemmF16WeightNtRows(self.a, self.w, self.c_outer, start, count, n, k, 2, .overwrite);
        }
    };

    @memset(c_outer, std.math.nan(f32));
    @memset(c_inner, std.math.nan(f32));
    var inner_ok: InnerCtx = .{ .a = a, .w = w, .c = c_inner };
    var outer_ok: OuterCtx = .{ .a = a, .w = w, .c_outer = c_outer, .inner = &inner_ok, .plan = plan };
    try cpu_exec.runHeteroSplit(*OuterCtx, plan, m, 16, &outer_ok, OuterCtx.gpuFn, &outer_ok, OuterCtx.cpuFn);
    for (0..m * n) |i| {
        try testing.expect(@abs(c_outer[i] - c_ref[i]) <= 1e-4);
        try testing.expect(@abs(c_inner[i] - c_ref[i]) <= 1e-4);
    }

    // Error propagation through contended nested path (both GPU and CPU errors)
    var inner_gpu_err: InnerCtx = .{ .a = a, .w = w, .c = c_inner, .fail_gpu = true };
    var outer_gpu_err: OuterCtx = .{ .a = a, .w = w, .c_outer = c_outer, .inner = &inner_gpu_err, .plan = plan };
    try testing.expectError(
        error.InnerGpuFailed,
        cpu_exec.runHeteroSplit(*OuterCtx, plan, m, 16, &outer_gpu_err, OuterCtx.gpuFn, &outer_gpu_err, OuterCtx.cpuFn),
    );

    var inner_cpu_err: InnerCtx = .{ .a = a, .w = w, .c = c_inner, .fail_cpu = true };
    var outer_cpu_err: OuterCtx = .{ .a = a, .w = w, .c_outer = c_outer, .inner = &inner_cpu_err, .plan = plan };
    try testing.expectError(
        error.InnerCpuFailed,
        cpu_exec.runHeteroSplit(*OuterCtx, plan, m, 16, &outer_cpu_err, OuterCtx.gpuFn, &outer_cpu_err, OuterCtx.cpuFn),
    );

    // 2. Two host threads concurrently invoking runHeteroSplit
    const ConcurrentWorker = struct {
        a: []const f32,
        w: []const u16,
        c: []f32,
        plan: schedule.HeteroPlan,
        err: ?anyerror = null,

        fn run(self: *@This()) void {
            var ic: InnerCtx = .{ .a = self.a, .w = self.w, .c = self.c };
            for (0..12) |_| {
                cpu_exec.runHeteroSplit(*InnerCtx, self.plan, m, 16, &ic, InnerCtx.gpuFn, &ic, InnerCtx.cpuFn) catch |e| {
                    self.err = e;
                    return;
                };
            }
        }
    };
    @memset(c_outer, std.math.nan(f32));
    @memset(c_inner, std.math.nan(f32));
    var w1: ConcurrentWorker = .{ .a = a, .w = w, .c = c_outer, .plan = plan };
    var w2: ConcurrentWorker = .{ .a = a, .w = w, .c = c_inner, .plan = plan };
    const th = try std.Thread.spawn(.{}, ConcurrentWorker.run, .{&w2});
    w1.run();
    th.join();
    try testing.expectEqual(@as(?anyerror, null), w1.err);
    try testing.expectEqual(@as(?anyerror, null), w2.err);
    for (0..m * n) |i| {
        try testing.expect(@abs(c_outer[i] - c_ref[i]) <= 1e-4);
        try testing.expect(@abs(c_inner[i] - c_ref[i]) <= 1e-4);
    }
}

fn packF16Cols(src_f16: []const u16, dst_pk: []u32, k: u32, n: u32) void {
    const n_pairs: usize = @as(usize, n) >> 1;
    var kk: usize = 0;
    while (kk < k) : (kk += 1) {
        var p: usize = 0;
        while (p < n_pairs) : (p += 1) {
            const lo: u32 = src_f16[kk * n + p * 2];
            const hi: u32 = src_f16[kk * n + p * 2 + 1];
            dst_pk[kk * n_pairs + p] = lo | (hi << 16);
        }
    }
}

fn refGemmF16PkRect(
    a_f16: []const u16,
    b_pk: []const u32,
    c: []f32,
    m: u32,
    n: u32,
    k: u32,
    tile_row: u32,
    tile_col: u32,
    tile_m: u32,
    tile_n: u32,
) void {
    if (tile_row >= m or tile_col >= n or tile_m == 0 or tile_n == 0) return;
    const r_end: usize = @as(usize, tile_row) + @as(usize, @min(tile_m, m - tile_row));
    const c_end: usize = @as(usize, tile_col) + @as(usize, @min(tile_n, n - tile_col));
    const nu: usize = n;
    const ku: usize = k;
    const n_pairs: usize = nu >> 1;
    var r: usize = tile_row;
    while (r < r_end) : (r += 1) {
        var col: usize = tile_col;
        while (col < c_end) : (col += 1) {
            var acc: f64 = 0.0;
            const pair_col = col >> 1;
            const is_hi = (col & 1) != 0;
            var kk: usize = 0;
            while (kk < ku) : (kk += 1) {
                const av: f32 = @floatCast(@as(f16, @bitCast(a_f16[r * ku + kk])));
                const bp = b_pk[kk * n_pairs + pair_col];
                const b_bits: u16 = @truncate(if (is_hi) bp >> 16 else bp);
                const bv: f32 = @floatCast(@as(f16, @bitCast(b_bits)));
                acc += @as(f64, av) * @as(f64, bv);
            }
            c[r * nu + col] = @floatCast(acc);
        }
    }
}

test "gemmF16PkTile matches FP64 reference across aligned, partial, odd-k, odd-tile_col, k=0, and preserves canaries" {
    const Case = struct {
        m: u32,
        n: u32,
        k: u32,
        tile_row: u32,
        tile_col: u32,
        tile_m: u32,
        tile_n: u32,
    };
    const cases = [_]Case{
        // Aligned exact tile
        .{ .m = 128, .n = 128, .k = 128, .tile_row = 0, .tile_col = 64, .tile_m = 64, .tile_n = 64 },
        // Partial boundary + odd k spanning multiple kc panels
        .{ .m = 100, .n = 94, .k = 139, .tile_row = 64, .tile_col = 64, .tile_m = 64, .tile_n = 64 },
        // Wide tile spanning > 1 nc panel with odd k
        .{ .m = 70, .n = 150, .k = 141, .tile_row = 3, .tile_col = 0, .tile_m = 67, .tile_n = 140 },
        // Odd tile_col and odd tile_n exercising unaligned packed-pair scalar edges
        .{ .m = 40, .n = 76, .k = 37, .tile_row = 7, .tile_col = 13, .tile_m = 19, .tile_n = 31 },
        // Single-column odd tile starting on high half of u32 pair
        .{ .m = 12, .n = 16, .k = 23, .tile_row = 2, .tile_col = 5, .tile_m = 6, .tile_n = 1 },
        // Single-column even tile starting on low half of u32 pair
        .{ .m = 12, .n = 16, .k = 23, .tile_row = 2, .tile_col = 4, .tile_m = 6, .tile_n = 1 },
        // k == 0 zeroes clamped tile only
        .{ .m = 32, .n = 40, .k = 0, .tile_row = 8, .tile_col = 7, .tile_m = 15, .tile_n = 17 },
        // Out-of-bounds / zero-size no-ops
        .{ .m = 32, .n = 32, .k = 16, .tile_row = 32, .tile_col = 0, .tile_m = 16, .tile_n = 16 },
        .{ .m = 32, .n = 32, .k = 16, .tile_row = 0, .tile_col = 32, .tile_m = 16, .tile_n = 16 },
        .{ .m = 32, .n = 32, .k = 16, .tile_row = 0, .tile_col = 0, .tile_m = 0, .tile_n = 16 },
        .{ .m = 32, .n = 32, .k = 16, .tile_row = 0, .tile_col = 0, .tile_m = 16, .tile_n = 0 },
    };

    const canary: f32 = -7777.25;
    for (cases, 0..) |tc, idx| {
        const n_pairs = tc.n >> 1;
        const a_f16 = try testing.allocator.alloc(u16, @as(usize, tc.m) * @as(usize, tc.k));
        defer testing.allocator.free(a_f16);
        const b_f16 = try testing.allocator.alloc(u16, @as(usize, tc.k) * @as(usize, tc.n));
        defer testing.allocator.free(b_f16);
        const b_pk = try testing.allocator.alloc(u32, @as(usize, tc.k) * @as(usize, n_pairs));
        defer testing.allocator.free(b_pk);
        const c_got = try testing.allocator.alloc(f32, @as(usize, tc.m) * @as(usize, tc.n));
        defer testing.allocator.free(c_got);
        const c_ref = try testing.allocator.alloc(f32, @as(usize, tc.m) * @as(usize, tc.n));
        defer testing.allocator.free(c_ref);

        fillDeterministicF16(a_f16, @intCast(3100 + idx * 19));
        fillDeterministicF16(b_f16, @intCast(3200 + idx * 29));
        if (tc.k > 0) packF16Cols(b_f16, b_pk, tc.k, tc.n);

        @memset(c_got, canary);
        @memset(c_ref, canary);

        cpu_exec.gemmF16PkTile(a_f16, b_pk, c_got, tc.m, tc.n, tc.k, tc.tile_row, tc.tile_col, tc.tile_m, tc.tile_n);
        refGemmF16PkRect(a_f16, b_pk, c_ref, tc.m, tc.n, tc.k, tc.tile_row, tc.tile_col, tc.tile_m, tc.tile_n);

        const r_end: usize = if (tc.tile_row >= tc.m or tc.tile_m == 0) 0 else @as(usize, tc.tile_row) + @as(usize, @min(tc.tile_m, tc.m - tc.tile_row));
        const c_end: usize = if (tc.tile_col >= tc.n or tc.tile_n == 0) 0 else @as(usize, tc.tile_col) + @as(usize, @min(tc.tile_n, tc.n - tc.tile_col));

        for (0..tc.m) |r| {
            for (0..tc.n) |col| {
                const off = r * tc.n + col;
                const inside = (tc.tile_m > 0 and tc.tile_n > 0 and tc.tile_row < tc.m and tc.tile_col < tc.n) and
                    (r >= tc.tile_row and r < r_end) and (col >= tc.tile_col and col < c_end);
                if (!inside) {
                    try testing.expectEqual(canary, c_got[off]);
                } else {
                    try testing.expect(std.math.isFinite(c_got[off]));
                    try testing.expect(@abs(c_got[off] - c_ref[off]) <= 1e-4);
                }
            }
        }
    }
}

test "gemmF16PkTile decodes negative, zero, and subnormal FP16 inputs accurately" {
    const m: u32 = 8;
    const n: u32 = 12;
    const k: u32 = 16;
    const specials = [_]u16{
        0x0000, // +0.0
        0x8000, // -0.0
        0x0001, // smallest positive subnormal (2^-24)
        0x83ff, // largest negative subnormal
        @bitCast(@as(f16, -3.5)),
        @bitCast(@as(f16, 2.25)),
        @bitCast(@as(f16, 0.0625)),
        @bitCast(@as(f16, -0.125)),
    };
    var a_f16: [m * k]u16 = undefined;
    var b_f16: [k * n]u16 = undefined;
    var b_pk: [k * (n / 2)]u32 = undefined;
    for (&a_f16, 0..) |*dst, i| dst.* = specials[(i * 3) % specials.len];
    for (&b_f16, 0..) |*dst, i| dst.* = specials[(i * 5 + 1) % specials.len];
    packF16Cols(&b_f16, &b_pk, k, n);

    var c_got: [m * n]f32 = @splat(std.math.nan(f32));
    var c_ref: [m * n]f32 = @splat(0.0);
    cpu_exec.gemmF16PkTile(&a_f16, &b_pk, &c_got, m, n, k, 0, 0, m, n);
    refGemmF16PkRect(&a_f16, &b_pk, &c_ref, m, n, k, 0, 0, m, n);
    for (c_got, c_ref) |got, ref| {
        try testing.expect(std.math.isFinite(got));
        try testing.expect(@abs(got - ref) <= 1e-5);
    }
}

test "gemmF16PkRows matches FP64 reference across multi-threaded, partial row slice, k=0, and num_threads=0" {
    const m: u32 = 149;
    const n: u32 = 194; // even, non-multiple of 64
    const k: u32 = 135; // > 128, odd
    const canary: f32 = 4321.5;

    const a_f16 = try testing.allocator.alloc(u16, @as(usize, m) * @as(usize, k));
    defer testing.allocator.free(a_f16);
    const b_f16 = try testing.allocator.alloc(u16, @as(usize, k) * @as(usize, n));
    defer testing.allocator.free(b_f16);
    const b_pk = try testing.allocator.alloc(u32, @as(usize, k) * @as(usize, n >> 1));
    defer testing.allocator.free(b_pk);
    const c_got = try testing.allocator.alloc(f32, @as(usize, m) * @as(usize, n));
    defer testing.allocator.free(c_got);
    const c_ref = try testing.allocator.alloc(f32, @as(usize, m) * @as(usize, n));
    defer testing.allocator.free(c_ref);

    fillDeterministicF16(a_f16, 4101);
    fillDeterministicF16(b_f16, 4202);
    packF16Cols(b_f16, b_pk, k, n);

    // 1. Full matrix across multiple threads
    @memset(c_got, std.math.nan(f32));
    @memset(c_ref, 0.0);
    cpu_exec.gemmF16PkRows(a_f16, b_pk, c_got, 0, m, n, k, 8);
    refGemmF16PkRect(a_f16, b_pk, c_ref, m, n, k, 0, 0, m, n);
    for (c_got, c_ref) |got, ref| {
        try testing.expect(std.math.isFinite(got));
        try testing.expect(@abs(got - ref) <= 1e-4);
    }

    // 2. Partial row slice preserves surrounding rows
    @memset(c_got, canary);
    @memset(c_ref, canary);
    cpu_exec.gemmF16PkRows(a_f16, b_pk, c_got, 19, 67, n, k, 4);
    refGemmF16PkRect(a_f16, b_pk, c_ref, m, n, k, 19, 0, 67, n);
    for (0..m) |r| {
        for (0..n) |col| {
            const off = r * n + col;
            if (r < 19 or r >= 86) {
                try testing.expectEqual(canary, c_got[off]);
            } else {
                try testing.expect(@abs(c_got[off] - c_ref[off]) <= 1e-4);
            }
        }
    }

    // 3. num_threads == 0 clamps to 1 and k == 0 zeroes slice
    @memset(c_got, canary);
    cpu_exec.gemmF16PkRows(a_f16, b_pk, c_got, 10, 12, n, 0, 0);
    for (0..m) |r| {
        for (0..n) |col| {
            const expected: f32 = if (r >= 10 and r < 22) 0.0 else canary;
            try testing.expectEqual(expected, c_got[r * n + col]);
        }
    }
}

test "gemmF32Tile matches exact reference across aligned, partial, odd-k, k=0, and preserves canaries" {
    const Case = struct {
        m: u32,
        n: u32,
        k: u32,
        tile_row: u32,
        tile_col: u32,
        tile_m: u32,
        tile_n: u32,
    };
    const cases = [_]Case{
        .{ .m = 128, .n = 128, .k = 128, .tile_row = 64, .tile_col = 0, .tile_m = 64, .tile_n = 64 },
        .{ .m = 100, .n = 93, .k = 145, .tile_row = 64, .tile_col = 64, .tile_m = 64, .tile_n = 64 },
        .{ .m = 45, .n = 150, .k = 133, .tile_row = 5, .tile_col = 7, .tile_m = 29, .tile_n = 137 },
        .{ .m = 32, .n = 40, .k = 0, .tile_row = 6, .tile_col = 9, .tile_m = 13, .tile_n = 19 },
        .{ .m = 32, .n = 32, .k = 16, .tile_row = 32, .tile_col = 0, .tile_m = 8, .tile_n = 8 },
        .{ .m = 32, .n = 32, .k = 16, .tile_row = 0, .tile_col = 32, .tile_m = 8, .tile_n = 8 },
        .{ .m = 32, .n = 32, .k = 16, .tile_row = 0, .tile_col = 0, .tile_m = 0, .tile_n = 8 },
        .{ .m = 32, .n = 32, .k = 16, .tile_row = 0, .tile_col = 0, .tile_m = 8, .tile_n = 0 },
    };

    const canary: f32 = 9191.5;
    for (cases, 0..) |tc, idx| {
        const a = try testing.allocator.alloc(f32, @as(usize, tc.m) * @as(usize, tc.k));
        defer testing.allocator.free(a);
        const b = try testing.allocator.alloc(f32, @as(usize, tc.k) * @as(usize, tc.n));
        defer testing.allocator.free(b);
        const c_got = try testing.allocator.alloc(f32, @as(usize, tc.m) * @as(usize, tc.n));
        defer testing.allocator.free(c_got);
        const c_ref = try testing.allocator.alloc(f32, @as(usize, tc.m) * @as(usize, tc.n));
        defer testing.allocator.free(c_ref);

        fillDeterministicMatrix(a, @intCast(5100 + idx * 17));
        fillDeterministicMatrix(b, @intCast(5200 + idx * 31));
        @memset(c_got, canary);
        @memset(c_ref, canary);

        cpu_exec.gemmF32Tile(a, b, c_got, tc.m, tc.n, tc.k, tc.tile_row, tc.tile_col, tc.tile_m, tc.tile_n);

        const active = tc.tile_row < tc.m and tc.tile_col < tc.n and tc.tile_m > 0 and tc.tile_n > 0;
        const r_end: usize = if (!active) 0 else @as(usize, tc.tile_row) + @as(usize, @min(tc.tile_m, tc.m - tc.tile_row));
        const c_end: usize = if (!active) 0 else @as(usize, tc.tile_col) + @as(usize, @min(tc.tile_n, tc.n - tc.tile_col));

        if (active) {
            var r: usize = tc.tile_row;
            while (r < r_end) : (r += 1) {
                var col: usize = tc.tile_col;
                while (col < c_end) : (col += 1) {
                    var acc: f64 = 0.0;
                    var kk: usize = 0;
                    while (kk < tc.k) : (kk += 1) {
                        acc += @as(f64, a[r * tc.k + kk]) * @as(f64, b[kk * tc.n + col]);
                    }
                    c_ref[r * tc.n + col] = @floatCast(acc);
                }
            }
        }

        for (0..tc.m) |r| {
            for (0..tc.n) |col| {
                const off = r * tc.n + col;
                const inside = active and r >= tc.tile_row and r < r_end and col >= tc.tile_col and col < c_end;
                if (!inside) {
                    try testing.expectEqual(canary, c_got[off]);
                } else {
                    try testing.expect(std.math.isFinite(c_got[off]));
                    try testing.expect(@abs(c_got[off] - c_ref[off]) <= 1e-4);
                }
            }
        }
    }
}

test "gemmF16PkRows shallow-M column-split path (ColTask) preserves outside rows and matches FP64 reference" {
    const m: u32 = 12;
    const n: u32 = 194; // even, spans 4 x 64-col blocks across 8 requested threads
    const k: u32 = 91; // > 84, odd
    const m_start: u32 = 5;
    const m_count: u32 = 3; // m_count < num_threads triggers ColTask branch
    const canary: f32 = -6161.25;

    const a_f16 = try testing.allocator.alloc(u16, @as(usize, m) * @as(usize, k));
    defer testing.allocator.free(a_f16);
    const b_f16 = try testing.allocator.alloc(u16, @as(usize, k) * @as(usize, n));
    defer testing.allocator.free(b_f16);
    const b_pk = try testing.allocator.alloc(u32, @as(usize, k) * @as(usize, n >> 1));
    defer testing.allocator.free(b_pk);
    const c_got = try testing.allocator.alloc(f32, @as(usize, m) * @as(usize, n));
    defer testing.allocator.free(c_got);
    const c_ref = try testing.allocator.alloc(f32, @as(usize, m) * @as(usize, n));
    defer testing.allocator.free(c_ref);

    fillDeterministicF16(a_f16, 6101);
    fillDeterministicF16(b_f16, 6202);
    packF16Cols(b_f16, b_pk, k, n);
    @memset(c_got, canary);
    @memset(c_ref, canary);

    cpu_exec.gemmF16PkRows(a_f16, b_pk, c_got, m_start, m_count, n, k, 8);
    refGemmF16PkRect(a_f16, b_pk, c_ref, m, n, k, m_start, 0, m_count, n);

    for (0..m) |r| {
        for (0..n) |col| {
            const off = r * n + col;
            if (r < m_start or r >= m_start + m_count) {
                try testing.expectEqual(canary, c_got[off]);
            } else {
                try testing.expect(std.math.isFinite(c_got[off]));
                try testing.expect(@abs(c_got[off] - c_ref[off]) <= 1e-4);
            }
        }
    }
}

test "gemmF16PkTile SWAR normal boundaries, cross-half specials, Inf/NaN, and maxInt(u32) tile clamping" {
    // 1. SWAR exact boundaries: min/max normal (0x0400, 0x7bff, 0x8400, 0xfbff),
    //    cross-half normal+zero/subnormal in BOTH low and high halves, plus +-Inf and qNaN/sNaN.
    const one_f16: u16 = @bitCast(@as(f16, 1.0));
    const b_cases = [_]u16{
        0x0400, // min positive normal (2^-14)
        0x7bff, // max positive normal (65504.0)
        0x8400, // min-magnitude negative normal (-2^-14)
        0xfbff, // max-magnitude negative normal (-65504.0)
        0x0000, // +0.0 (low half special paired with normal)
        0x0400,
        0x7bff, // normal paired with +0.0 in high half
        0x8000, // -0.0
        0x0001, // min positive subnormal paired with normal
        0x8400,
        0xfbff, // normal paired with max-mag negative subnormal
        0x83ff,
        0x7c00, // +Inf
        0xfc00, // -Inf
        0x7c01, // +sNaN
        0x7e00, // +qNaN
        0xfc01, // -sNaN
        0x0400, // normal paired with -sNaN
    };
    const n: u32 = b_cases.len; // 18 (even)
    const m: u32 = 1;
    const k: u32 = 1;
    var a_one = [_]u16{one_f16};
    var b_pk: [n / 2]u32 = undefined;
    packF16Cols(&b_cases, &b_pk, k, n);
    var c_out: [n]f32 = @splat(0.0);

    cpu_exec.gemmF16PkTile(&a_one, &b_pk, &c_out, m, n, k, 0, 0, m, n);
    for (b_cases, 0..) |hb, col| {
        const expected: f32 = @floatCast(@as(f16, @bitCast(hb)));
        const got = c_out[col];
        if (std.math.isNan(expected)) {
            try testing.expect(std.math.isNan(got));
        } else if (std.math.isInf(expected)) {
            try testing.expect(std.math.isInf(got));
            try testing.expectEqual(std.math.signbit(expected), std.math.signbit(got));
        } else if (expected == 0.0) {
            // IEEE-754: `@mulAdd(f32, 1.0, -0.0, +0.0)` yields +0.0.
            try testing.expectEqual(@as(f32, 0.0), got);
        } else {
            try testing.expectEqual(@as(u32, @bitCast(expected)), @as(u32, @bitCast(got)));
        }
    }

    // 2. Also verify A-row SWAR 4-wide decode preserves Inf, NaN, and boundary normals.
    const a_specials = [_]u16{ 0x0400, 0x7bff, 0x7c00, 0x7e00, 0x8400, 0xfbff, 0xfc00, 0xfc01 };
    var b_ident_pk: [4]u32 = @splat(@as(u32, one_f16) | (@as(u32, one_f16) << 16));
    var c_a: [2]f32 = undefined;
    cpu_exec.gemmF16PkTile(a_specials[0..4], b_ident_pk[0..4], &c_a, 1, 2, 4, 0, 0, 1, 2);
    try testing.expect(std.math.isNan(c_a[0]));
    cpu_exec.gemmF16PkTile(a_specials[4..8], b_ident_pk[0..4], &c_a, 1, 2, 4, 0, 0, 1, 2);
    try testing.expect(std.math.isNan(c_a[0]));

    // 3. maxInt(u32) tile_m/tile_n clamping (zero arithmetic overflow, preserves outside canaries).
    const cm: u32 = 16;
    const cn: u32 = 20;
    const ck: u32 = 13;
    const canary: f32 = 8080.5;
    var a_f16: [cm * ck]u16 = undefined;
    var b_f16: [ck * cn]u16 = undefined;
    var b_pk2: [ck * (cn / 2)]u32 = undefined;
    var c_pk_got: [cm * cn]f32 = @splat(canary);
    var c_pk_ref: [cm * cn]f32 = @splat(canary);
    fillDeterministicF16(&a_f16, 7101);
    fillDeterministicF16(&b_f16, 7202);
    packF16Cols(&b_f16, &b_pk2, ck, cn);

    cpu_exec.gemmF16PkTile(&a_f16, &b_pk2, &c_pk_got, cm, cn, ck, 5, 7, std.math.maxInt(u32), std.math.maxInt(u32));
    refGemmF16PkRect(&a_f16, &b_pk2, &c_pk_ref, cm, cn, ck, 5, 7, cm - 5, cn - 7);
    for (0..cm) |r| {
        for (0..cn) |col| {
            const off = r * cn + col;
            if (r < 5 or col < 7) {
                try testing.expectEqual(canary, c_pk_got[off]);
            } else {
                try testing.expect(@abs(c_pk_got[off] - c_pk_ref[off]) <= 1e-4);
            }
        }
    }

    var a_f32: [cm * ck]f32 = undefined;
    var b_f32: [ck * cn]f32 = undefined;
    var c_f32_got: [cm * cn]f32 = @splat(canary);
    var c_f32_ref: [cm * cn]f32 = @splat(canary);
    fillDeterministicMatrix(&a_f32, 7303);
    fillDeterministicMatrix(&b_f32, 7404);
    cpu_exec.gemmF32Tile(&a_f32, &b_f32, &c_f32_got, cm, cn, ck, 4, 6, std.math.maxInt(u32), std.math.maxInt(u32));
    for (4..cm) |r| {
        for (6..cn) |col| {
            var acc: f64 = 0.0;
            for (0..ck) |kk| acc += @as(f64, a_f32[r * ck + kk]) * @as(f64, b_f32[kk * cn + col]);
            c_f32_ref[r * cn + col] = @floatCast(acc);
        }
    }
    for (0..cm) |r| {
        for (0..cn) |col| {
            const off = r * cn + col;
            if (r < 4 or col < 6) {
                try testing.expectEqual(canary, c_f32_got[off]);
            } else {
                try testing.expect(@abs(c_f32_got[off] - c_f32_ref[off]) <= 1e-4);
            }
        }
    }
}
