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
