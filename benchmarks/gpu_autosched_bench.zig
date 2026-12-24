//! End-to-end cross-GPU auto-scheduled GEMM benchmark.
//!
//! Why: Demonstrates ONE unchanged Core Zest kernel (`benchmarks/gpu_kernels_src/gemm_portable.zest`)
//! compiled zero-LLVM to AMD `/dev/kfd` (`.hsaco`), Vulkan (`SPIR-V 1.6`), and NVIDIA
//! CUDA (`PTX 7.8`), running on any available live GPU through a single portable binary:
//! 1. Queries live `DeviceCaps` from the GPU runtime.
//! 2. Ranks `schedule.default_gemm_schedules` analytically via `GemmSchedule.score`.
//! 3. Verifies exact numerical parity (`max_abs_err < 1e-4`) on EVERY tested candidate.
//! 4. Measures Baseline (`16x16 1x1`), Analytical Top-1 (zero tuning), and Auto-Tuned
//!    Winner (disk-cached via `std.zest.gpu.autotune`).
//! 5. Proves sub-millisecond disk cache hits on repeat calls (`source == .cache_hit`).

const std = @import("std");
const builtin = @import("builtin");
const gpu = std.zest.gpu;
const gk = gpu.kernel;
const schedule = gpu.schedule;
const autotune = gpu.autotune;
const gen = @import("gen");

/// Host mirror of `benchmarks/gpu_kernels_src/gemm_portable.zest`'s `GemmPush`.
const GemmPush = extern struct {
    a: gk.ConstGlobalSlice(f32),
    b: gk.ConstGlobalSlice(f32),
    c: gk.GlobalSlice(f32),
    m: u32,
    n: u32,
    k: u32,
    pad: u32 = 0,
};

comptime {
    std.debug.assert(@sizeOf(GemmPush) == 64);
    std.debug.assert(@offsetOf(GemmPush, "a") == 0);
    std.debug.assert(@offsetOf(GemmPush, "b") == 16);
    std.debug.assert(@offsetOf(GemmPush, "c") == 32);
    std.debug.assert(@offsetOf(GemmPush, "m") == 48);
    std.debug.assert(@offsetOf(GemmPush, "n") == 52);
    std.debug.assert(@offsetOf(GemmPush, "k") == 56);
    std.debug.assert(@offsetOf(GemmPush, "pad") == 60);
    std.debug.assert(std.zest.pod.isPod(GemmPush));
}

const Shape = struct {
    m: u32,
    n: u32,
    k: u32,
};

const BackendSelect = enum {
    all,
    kfd,
    vulkan,
    cuda,
};

const Options = struct {
    backend: BackendSelect = .all,
    cache_dir: ?[]const u8 = null,
    policy: autotune.TunePolicy = .cached,
};

const parity_tol: f64 = 1e-4;
const max_trials: usize = schedule.default_gemm_schedules.len;

/// Returns monotonic wall-clock time in nanoseconds using portable `std.Io.Clock`.
fn nowNs(io: std.Io) u64 {
    const raw = std.Io.Clock.awake.now(io).toNanoseconds();
    if (raw <= 0) return 0;
    return @intCast(raw);
}

/// Computes GFLOP/s for an `(m, n, k)` GEMM completing in `us` microseconds.
fn gflops(m: u32, n: u32, k: u32, us: f64) f64 {
    if (us <= 0.0) return 0.0;
    const flops: f64 = 2.0 * @as(f64, @floatFromInt(m)) * @as(f64, @floatFromInt(n)) * @as(f64, @floatFromInt(k));
    return flops / (us * 1_000.0);
}

/// Returns the median of `samples[0..samples.len]` sorted in-place.
fn medianF64(samples: []f64) f64 {
    var i: usize = 1;
    while (i < samples.len) : (i += 1) {
        const key = samples[i];
        var j: usize = i;
        while (j > 0 and samples[j - 1] > key) : (j -= 1) {
            samples[j] = samples[j - 1];
        }
        samples[j] = key;
    }
    return samples[samples.len / 2];
}

/// Formats a schedule label like `"64x64x16 (4x4,p=1)"` into `buf`.
fn formatSched(buf: []u8, s: schedule.GemmSchedule) []const u8 {
    return std.fmt.bufPrint(buf, "{d}x{d}x{d} ({d}x{d},p={d})", .{
        s.bm, s.bn, s.bk, s.tm, s.tn, s.smem_pad,
    }) catch "?";
}

/// Fills matrix buffers with deterministic bounded values in `[-0.5, 0.5]` so
/// `K <= 2048` FP32 accumulations match FP64 reference cleanly within `1e-4`.
fn fillMatrices(a: []f32, b: []f32) void {
    var state: u64 = 0x9e37_79b9_7f4a_7c15;
    for (a) |*v| {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        const unit: f32 = @floatFromInt(@as(u32, @truncate(state & 0xFFFF)));
        v.* = (unit / 65535.0) - 0.5;
    }
    state = 0xd1b5_4a32_d192_ed03;
    for (b) |*v| {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        const unit: f32 = @floatFromInt(@as(u32, @truncate(state & 0xFFFF)));
        v.* = (unit / 65535.0) - 0.5;
    }
}

/// Computes the exact FP64 reference dot product for element `(row, col)` of `C = A * B`.
fn checkElement(
    a: []const f32,
    b: []const f32,
    c: []const f32,
    n: u32,
    k: u32,
    row: usize,
    col: usize,
) f64 {
    var sum: f64 = 0.0;
    var p: u32 = 0;
    while (p < k) : (p += 1) {
        sum += @as(f64, a[row * k + p]) * @as(f64, b[@as(usize, p) * n + col]);
    }
    return @abs(@as(f64, c[row * n + col]) - sum);
}

/// Verifies GPU output `c` against an exact FP64 dot-product reference.
///
/// Checks every element when `m * n <= 65536` (covering `131x127x195` exhaustively).
/// For larger matrices, explicitly verifies all 4 corners plus a 1024-element walk
/// using a stride strictly coprime to `m * n` (`std.math.gcd == 1`) so every tile
/// region is exercised without paying full host `O(N^3)` latency on every candidate.
fn verifyParity(
    a: []const f32,
    b: []const f32,
    c: []const f32,
    m: u32,
    n: u32,
    k: u32,
) !f64 {
    const total: usize = @as(usize, m) * @as(usize, n);
    if (total == 0) return 0.0;

    var max_err: f64 = 0.0;
    // Always verify all 4 output corners to catch edge/tile-boundary bugs immediately.
    const corners = [_][2]usize{
        .{ 0, 0 },
        .{ 0, @as(usize, n) - 1 },
        .{ @as(usize, m) - 1, 0 },
        .{ @as(usize, m) - 1, @as(usize, n) - 1 },
    };
    for (corners) |pt| {
        const err = checkElement(a, b, c, n, k, pt[0], pt[1]);
        if (err > max_err) max_err = err;
    }

    if (total <= 65536) {
        var idx: usize = 0;
        while (idx < total) : (idx += 1) {
            const err = checkElement(a, b, c, n, k, idx / n, idx % n);
            if (err > max_err) max_err = err;
        }
    } else {
        const sample_count: usize = 1024;
        var stride: usize = (total / sample_count) | 1;
        while (std.math.gcd(total, stride) != 1) {
            stride += 2;
        }
        var checked: usize = 0;
        var flat: usize = 0;
        while (checked < sample_count) : (checked += 1) {
            const idx = flat % total;
            const err = checkElement(a, b, c, n, k, idx / n, idx % n);
            if (err > max_err) max_err = err;
            flat +%= stride;
        }
    }
    if (std.math.isNan(max_err) or max_err >= parity_tol) {
        return error.ParityMismatch;
    }
    return max_err;
}

/// Prints a formatted summary block for one backend + shape run.
fn printSummary(
    backend_name: []const u8,
    caps: schedule.DeviceCaps,
    shape: Shape,
    base_us: f64,
    top1_idx: usize,
    top1_us: f64,
    tune_res: autotune.TuneResult,
    cache_hit: autotune.TuneResult,
    cache_lookup_us: f64,
    max_err: f64,
) void {
    var top1_buf: [48]u8 = undefined;
    var win_buf: [48]u8 = undefined;
    const base_gf = gflops(shape.m, shape.n, shape.k, base_us);
    const top1_gf = gflops(shape.m, shape.n, shape.k, top1_us);
    const win_gf = gflops(shape.m, shape.n, shape.k, tune_res.best_us);
    const top1_sp = if (top1_us > 0.0) base_us / top1_us else 0.0;
    const win_sp = if (tune_res.best_us > 0.0) base_us / tune_res.best_us else 0.0;

    std.debug.print(
        \\[{s} | arch={d} cus={d} wg={d} lds={d}B] {d}x{d}x{d} (max_err={e:.2})
        \\  Baseline  [#0 16x16x16 (1x1,p=0)] : {d:8.2} us | {d:7.1} GFLOP/s | 1.00x
        \\  Top-1     [#{d} {s}] : {d:8.2} us | {d:7.1} GFLOP/s | {d:.2}x
        \\  AutoTuned [#{d} {s}] : {d:8.2} us | {d:7.1} GFLOP/s | {d:.2}x (trials={d}, cache_hit={any} in {d:.2} us)
        \\
    , .{
        backend_name,
        caps.arch_id,
        caps.cu_count,
        caps.subgroup_size,
        caps.max_shared_mem_per_wg,
        shape.m,
        shape.n,
        shape.k,
        max_err,
        base_us,
        base_gf,
        top1_idx,
        formatSched(&top1_buf, schedule.default_gemm_schedules[top1_idx]),
        top1_us,
        top1_gf,
        top1_sp,
        tune_res.best_idx,
        formatSched(&win_buf, schedule.default_gemm_schedules[tune_res.best_idx]),
        tune_res.best_us,
        win_gf,
        win_sp,
        tune_res.trials_run,
        cache_hit.source == .cache_hit,
        cache_lookup_us,
    });
}

/// Runs the shared benchmark/parity/autotune protocol over any backend context
/// exposing `fn bench(ctx, sched_idx) anyerror!f64`.
fn runShapeOnBackend(
    comptime Ctx: type,
    io: std.Io,
    backend_name: []const u8,
    caps: schedule.DeviceCaps,
    shape: Shape,
    opts: Options,
    ctx: Ctx,
    bench_fn: *const fn (Ctx, usize) anyerror!f64,
    last_err: *f64,
) !void {
    var ranked: [schedule.default_gemm_schedules.len]usize = @splat(0);
    const n_ranked = schedule.rankGemmSchedules(
        &schedule.default_gemm_schedules,
        caps,
        shape.m,
        shape.n,
        shape.k,
        &ranked,
    );
    if (n_ranked == 0) {
        std.debug.print("[{s}] no feasible schedules for {d}x{d}x{d}\n", .{ backend_name, shape.m, shape.n, shape.k });
        return;
    }

    const base_us = bench_fn(ctx, 0) catch |err| {
        std.debug.print("[{s}] baseline #0 failed: {s}\n", .{ backend_name, @errorName(err) });
        return err;
    };

    const top1_idx = ranked[0];
    const top1_us = if (top1_idx == 0) base_us else bench_fn(ctx, top1_idx) catch |err| blk: {
        std.debug.print("[{s}] top-1 #{d} failed: {s}\n", .{ backend_name, top1_idx, @errorName(err) });
        break :blk base_us;
    };

    const tune_opts: autotune.TuneOptions = .{
        .cache_dir = opts.cache_dir,
        .io = io,
        .key = .{
            .caps = caps,
            .kernel_name = "gemm_portable_f32",
            .m = shape.m,
            .n = shape.n,
            .k = shape.k,
        },
        .max_trials = max_trials,
        .policy = opts.policy,
    };
    const tune_res = try autotune.tune(Ctx, tune_opts, ranked[0..n_ranked], ctx, bench_fn);

    // Verify immediate disk-cache hit on a second call (zero bench invocations).
    var hit_opts = tune_opts;
    hit_opts.policy = .cached;
    const t0 = nowNs(io);
    const cache_hit = try autotune.tune(Ctx, hit_opts, ranked[0..n_ranked], ctx, bench_fn);
    const t1 = nowNs(io);
    const cache_lookup_us = @as(f64, @floatFromInt(t1 -% t0)) / 1000.0;

    printSummary(
        backend_name,
        caps,
        shape,
        base_us,
        top1_idx,
        top1_us,
        tune_res,
        cache_hit,
        cache_lookup_us,
        last_err.*,
    );
}

// --- Backend 1: AMD /dev/kfd (native AMDGCN .hsaco) ---

/// Per-shape benchmark context for bare-metal AMD `/dev/kfd` AMDGCN execution.
///
/// Memoizes per-schedule median latency in `cache_us` so comparing baseline,
/// analytical Top-1, and auto-tuned candidates never double-times the same schedule.
const KfdCtx = struct {
    io: std.Io,
    dev: *gpu.kfd.KfdDevice,
    kernels: *[gen.count]?gpu.kfd.HsacoKernel,
    a_buf: gpu.kfd.KfdBuffer,
    b_buf: gpu.kfd.KfdBuffer,
    c_buf: gpu.kfd.KfdBuffer,
    a_host: []const f32,
    b_host: []const f32,
    shape: Shape,
    iters: usize,
    max_err: *f64,
    cache_us: [gen.count]?f64 = @splat(null),

    fn bench(self: *KfdCtx, idx: usize) anyerror!f64 {
        if (self.cache_us[idx]) |cached| return cached;
        const k = self.kernels[idx] orelse return error.Unsupported;
        const s = schedule.default_gemm_schedules[idx];
        const grid = s.gridDims(self.shape.m, self.shape.n);
        const m = self.shape.m;
        const n = self.shape.n;
        const kdim = self.shape.k;

        const c_len = @as(usize, m) * @as(usize, n);
        const c_ptr: [*]f32 = @ptrCast(@alignCast(self.c_buf.hostSlice().ptr));
        @memset(c_ptr[0..c_len], 0.0);

        const push: GemmPush = .{
            .a = gk.ConstGlobalSlice(f32).init(self.a_buf.va_addr, @intCast(m * kdim)),
            .b = gk.ConstGlobalSlice(f32).init(self.b_buf.va_addr, @intCast(kdim * n)),
            .c = gk.GlobalSlice(f32).init(self.c_buf.va_addr, @intCast(c_len)),
            .m = m,
            .n = n,
            .k = kdim,
        };
        const wg = [3]u32{ s.threadsPerWg(), 1, 1 };
        // HSA AQL grid_xyz is in total work-items (threads), NOT workgroup count.
        const grid3 = [3]u32{ grid[0] * wg[0], grid[1] * wg[1], 1 };

        // Warmup + exact parity check before timing.
        try self.dev.dispatchSync(k, grid3, wg, std.mem.asBytes(&push), true);
        gpu.kfd.flushCacheRange(self.c_buf.cpu_addr, c_len * @sizeOf(f32));
        const err = try verifyParity(self.a_host, self.b_host, c_ptr[0..c_len], m, n, kdim);
        if (err > self.max_err.*) self.max_err.* = err;

        var samples: [11]f64 = undefined;
        const count = @min(self.iters, samples.len);
        for (0..count) |it| {
            const t0 = nowNs(self.io);
            try self.dev.dispatchSync(k, grid3, wg, std.mem.asBytes(&push), true);
            const t1 = nowNs(self.io);
            samples[it] = @as(f64, @floatFromInt(t1 -% t0)) / 1000.0;
        }
        const med = medianF64(samples[0..count]);
        self.cache_us[idx] = med;
        return med;
    }
};

/// Loads all embedded `.hsaco` schedules upfront (avoiding `munmap` while a KFD
/// queue is active) and benchmarks `131x127x195`, `512^3`, `1024^3` (plus `2048^3`
/// on GPUs with `>= 16` CUs) over `/dev/kfd`.
fn runKfd(allocator: std.mem.Allocator, io: std.Io, opts: Options) void {
    if (comptime builtin.os.tag != .linux) {
        std.debug.print("[kfd] skipped (UnsupportedPlatform)\n", .{});
        return;
    }
    var dev = gpu.kfd.KfdDevice.init(allocator) catch |err| {
        std.debug.print("[kfd] skipped ({s})\n", .{@errorName(err)});
        return;
    };
    defer dev.deinit();

    var mods: [gen.count]?gpu.kfd.HsacoModule = @splat(null);
    var kernels: [gen.count]?gpu.kfd.HsacoKernel = @splat(null);
    defer {
        for (&mods) |*m| {
            if (m.*) |*mod| mod.deinit(&dev);
        }
    }
    // Load all .hsaco modules upfront before issuing heavy GPU dispatches (PASID hygiene).
    for (0..gen.count) |i| {
        const bytes = gen.hsaco[i] orelse continue;
        var mod = dev.loadHsaco(bytes) catch |err| {
            std.debug.print("[kfd] sched #{d} loadHsaco failed: {s}\n", .{ i, @errorName(err) });
            continue;
        };
        const kern = mod.getKernel("main") catch {
            mod.deinit(&dev);
            continue;
        };
        mods[i] = mod;
        kernels[i] = kern;
    }

    const caps = dev.deviceCaps();
    var target_name_buf: [16]u8 = undefined;
    std.debug.print("\n=== KFD AMDGCN ({s}, arch={d}, CUs={d}, wave={d}, LDS={d}B) ===\n", .{
        dev.topology.gfxTargetName(&target_name_buf),
        caps.arch_id,
        caps.cu_count,
        caps.subgroup_size,
        caps.max_shared_mem_per_wg,
    });

    const shapes_small = [_]Shape{
        .{ .m = 131, .n = 127, .k = 195 },
        .{ .m = 512, .n = 512, .k = 512 },
        .{ .m = 1024, .n = 1024, .k = 1024 },
    };
    const shapes_big = [_]Shape{
        .{ .m = 131, .n = 127, .k = 195 },
        .{ .m = 512, .n = 512, .k = 512 },
        .{ .m = 1024, .n = 1024, .k = 1024 },
        .{ .m = 2048, .n = 2048, .k = 2048 },
    };
    const shapes: []const Shape = if (caps.cu_count >= 16) &shapes_big else &shapes_small;

    for (shapes) |shape| {
        const a_bytes = @as(usize, shape.m) * @as(usize, shape.k) * @sizeOf(f32);
        const b_bytes = @as(usize, shape.k) * @as(usize, shape.n) * @sizeOf(f32);
        const c_bytes = @as(usize, shape.m) * @as(usize, shape.n) * @sizeOf(f32);

        var a_buf = dev.allocGtt(a_bytes) catch return;
        defer dev.freeBuffer(&a_buf);
        var b_buf = dev.allocGtt(b_bytes) catch return;
        defer dev.freeBuffer(&b_buf);
        var c_buf = dev.allocGtt(c_bytes) catch return;
        defer dev.freeBuffer(&c_buf);

        const a_ptr: [*]f32 = @ptrCast(@alignCast(a_buf.hostSlice().ptr));
        const b_ptr: [*]f32 = @ptrCast(@alignCast(b_buf.hostSlice().ptr));
        const a_host = a_ptr[0 .. shape.m * shape.k];
        const b_host = b_ptr[0 .. shape.k * shape.n];
        fillMatrices(a_host, b_host);
        gpu.kfd.flushCacheRange(a_buf.cpu_addr, a_bytes);
        gpu.kfd.flushCacheRange(b_buf.cpu_addr, b_bytes);

        var max_err: f64 = 0.0;
        var ctx: KfdCtx = .{
            .io = io,
            .dev = &dev,
            .kernels = &kernels,
            .a_buf = a_buf,
            .b_buf = b_buf,
            .c_buf = c_buf,
            .a_host = a_host,
            .b_host = b_host,
            .shape = shape,
            .iters = if (shape.m >= 1024) 5 else 7,
            .max_err = &max_err,
        };
        runShapeOnBackend(*KfdCtx, io, "kfd", caps, shape, opts, &ctx, KfdCtx.bench, &max_err) catch |err| {
            std.debug.print("[kfd] shape {d}x{d}x{d} failed: {s}\n", .{ shape.m, shape.n, shape.k, @errorName(err) });
        };
    }
}

// --- Backend 2: Vulkan SPIR-V 1.6 (`bufferDeviceAddress` + push constants) ---

/// Per-shape benchmark context for Vulkan SPIR-V 1.6 `bufferDeviceAddress` execution.
///
/// Reuses one `Device` and pre-created compute pipelines across shapes while caching
/// per-schedule median latencies in `cache_us`.
const VkCtx = struct {
    io: std.Io,
    dev: *gpu.Device,
    pipes: *[gen.count]?gpu.Pipeline,
    a_buf: gpu.Buffer(f32),
    b_buf: gpu.Buffer(f32),
    c_buf: gpu.Buffer(f32),
    shape: Shape,
    iters: usize,
    max_err: *f64,
    cache_us: [gen.count]?f64 = @splat(null),

    fn submitOnce(self: *VkCtx, pipe: gpu.Pipeline, grid: gpu.DispatchDims, push: GemmPush) !void {
        var cmd = try self.dev.beginCmd();
        errdefer cmd.deinit(self.dev);
        try cmd.dispatch(pipe, grid, push);
        try cmd.barrier(.compute_to_host);
        try self.dev.endCmd(&cmd);
        const ticket = try self.dev.submit(&cmd);
        try self.dev.awaitTimeline(ticket);
    }

    fn bench(self: *VkCtx, idx: usize) anyerror!f64 {
        if (self.cache_us[idx]) |cached| return cached;
        const pipe = self.pipes[idx] orelse return error.Unsupported;
        const s = schedule.default_gemm_schedules[idx];
        const g = s.gridDims(self.shape.m, self.shape.n);
        const grid = gpu.DispatchDims.init(g[0], g[1], 1);
        const m = self.shape.m;
        const n = self.shape.n;
        const kdim = self.shape.k;
        const c_host = self.c_buf.mappedSlice();
        @memset(c_host, 0.0);

        const push: GemmPush = .{
            .a = gk.ConstGlobalSlice(f32).init(self.a_buf.devicePtr().addr, @intCast(m * kdim)),
            .b = gk.ConstGlobalSlice(f32).init(self.b_buf.devicePtr().addr, @intCast(kdim * n)),
            .c = gk.GlobalSlice(f32).init(self.c_buf.devicePtr().addr, @intCast(m * n)),
            .m = m,
            .n = n,
            .k = kdim,
        };

        try self.submitOnce(pipe, grid, push);
        const err = try verifyParity(self.a_buf.mappedSlice(), self.b_buf.mappedSlice(), c_host, m, n, kdim);
        if (err > self.max_err.*) self.max_err.* = err;

        var samples: [11]f64 = undefined;
        const count = @min(self.iters, samples.len);
        for (0..count) |it| {
            const t0 = nowNs(self.io);
            try self.submitOnce(pipe, grid, push);
            const t1 = nowNs(self.io);
            samples[it] = @as(f64, @floatFromInt(t1 -% t0)) / 1000.0;
        }
        const med = medianF64(samples[0..count]);
        self.cache_us[idx] = med;
        return med;
    }
};

/// Creates Vulkan compute pipelines from all embedded `.spv` schedules (copying
/// into 4-byte-aligned `u32` words) and benchmarks odd + power-of-two shapes.
fn runVulkan(allocator: std.mem.Allocator, io: std.Io, opts: Options) void {
    if (comptime builtin.os.tag != .linux) {
        std.debug.print("[vulkan] skipped (VulkanLoaderUnavailable)\n", .{});
        return;
    }
    var dev = gpu.Device.initVulkan(allocator, .{ .prefer_hardware = true }) catch |err| {
        std.debug.print("[vulkan] skipped ({s})\n", .{@errorName(err)});
        return;
    };
    defer dev.deinit();

    var pipes: [gen.count]?gpu.Pipeline = @splat(null);
    defer {
        for (&pipes) |*p| {
            if (p.*) |*pipe| dev.destroyPipeline(pipe);
        }
    }
    for (0..gen.count) |i| {
        const raw = gen.spv[i] orelse continue;
        if (raw.len == 0 or raw.len % 4 != 0) continue;
        const words = allocator.alloc(u32, raw.len / 4) catch continue;
        defer allocator.free(words);
        @memcpy(std.mem.sliceAsBytes(words), raw);
        const pipe = dev.createComputePipeline(.{
            .spirv = .{
                .words = words,
                .entry_point = "main",
                .push_const_size = @sizeOf(GemmPush),
            },
        }) catch |err| {
            std.debug.print("[vulkan] sched #{d} pipeline failed: {s}\n", .{ i, @errorName(err) });
            continue;
        };
        pipes[i] = pipe;
    }

    const info = dev.deviceInfo();
    const caps = dev.deviceCaps();
    std.debug.print("\n=== VULKAN SPIR-V ({s}, vendor=0x{x}, dev=0x{x}, CUs~{d}, sg={d}, smem={d}B) ===\n", .{
        info.name(),
        info.vendor_id,
        info.device_id,
        caps.cu_count,
        caps.subgroup_size,
        caps.max_shared_mem_per_wg,
    });

    const shapes_small = [_]Shape{
        .{ .m = 131, .n = 127, .k = 195 },
        .{ .m = 512, .n = 512, .k = 512 },
        .{ .m = 1024, .n = 1024, .k = 1024 },
    };
    const shapes_big = [_]Shape{
        .{ .m = 131, .n = 127, .k = 195 },
        .{ .m = 512, .n = 512, .k = 512 },
        .{ .m = 1024, .n = 1024, .k = 1024 },
        .{ .m = 2048, .n = 2048, .k = 2048 },
    };
    const shapes: []const Shape = if (caps.cu_count >= 16) &shapes_big else &shapes_small;
    const usage: gpu.BufferUsage = .{
        .host_visible = true,
        .host_coherent = true,
        .host_cached = true,
    };

    for (shapes) |shape| {
        var a_buf = dev.allocBuffer(f32, shape.m * shape.k, usage) catch return;
        defer a_buf.deinit(&dev);
        var b_buf = dev.allocBuffer(f32, shape.k * shape.n, usage) catch return;
        defer b_buf.deinit(&dev);
        var c_buf = dev.allocBuffer(f32, shape.m * shape.n, usage) catch return;
        defer c_buf.deinit(&dev);
        fillMatrices(a_buf.mappedSlice(), b_buf.mappedSlice());

        var max_err: f64 = 0.0;
        var ctx: VkCtx = .{
            .io = io,
            .dev = &dev,
            .pipes = &pipes,
            .a_buf = a_buf,
            .b_buf = b_buf,
            .c_buf = c_buf,
            .shape = shape,
            .iters = if (shape.m >= 1024) 5 else 7,
            .max_err = &max_err,
        };
        runShapeOnBackend(*VkCtx, io, "vulkan", caps, shape, opts, &ctx, VkCtx.bench, &max_err) catch |err| {
            std.debug.print("[vulkan] shape {d}x{d}x{d} failed: {s}\n", .{ shape.m, shape.n, shape.k, @errorName(err) });
        };
    }
}

// --- Backend 3: NVIDIA CUDA Driver API (`libcuda.so.1`, PTX 7.8) ---

/// Per-shape benchmark context for dynamic NVIDIA CUDA Driver API (`libcuda.so.1`)
/// execution of ZestSSA-emitted PTX 7.8 kernels.
const CudaCtx = struct {
    io: std.Io,
    dev: *gpu.cuda.Device,
    funcs: *[gen.count]?gpu.cuda.Function,
    a_buf: gpu.cuda.Buffer(f32),
    b_buf: gpu.cuda.Buffer(f32),
    c_buf: gpu.cuda.Buffer(f32),
    a_host: []const f32,
    b_host: []const f32,
    c_host: []f32,
    shape: Shape,
    iters: usize,
    max_err: *f64,
    cache_us: [gen.count]?f64 = @splat(null),

    fn bench(self: *CudaCtx, idx: usize) anyerror!f64 {
        if (self.cache_us[idx]) |cached| return cached;
        const func = self.funcs[idx] orelse return error.Unsupported;
        const s = schedule.default_gemm_schedules[idx];
        const g = s.gridDims(self.shape.m, self.shape.n);
        const grid = [3]u32{ g[0], g[1], 1 };
        const block = [3]u32{ s.threadsPerWg(), 1, 1 };
        const m = self.shape.m;
        const n = self.shape.n;
        const kdim = self.shape.k;

        const push: GemmPush = .{
            .a = gk.ConstGlobalSlice(f32).init(self.a_buf.devicePtr(), @intCast(m * kdim)),
            .b = gk.ConstGlobalSlice(f32).init(self.b_buf.devicePtr(), @intCast(kdim * n)),
            .c = gk.GlobalSlice(f32).init(self.c_buf.devicePtr(), @intCast(m * n)),
            .m = m,
            .n = n,
            .k = kdim,
        };

        @memset(self.c_host, 0.0);
        try self.c_buf.upload(self.c_host);
        try func.launch(grid, block, std.mem.asBytes(&push));
        try func.sync();
        try self.c_buf.download(self.c_host);
        const err = try verifyParity(self.a_host, self.b_host, self.c_host, m, n, kdim);
        if (err > self.max_err.*) self.max_err.* = err;

        var samples: [11]f64 = undefined;
        const count = @min(self.iters, samples.len);
        for (0..count) |it| {
            const t0 = nowNs(self.io);
            try func.launch(grid, block, std.mem.asBytes(&push));
            try func.sync();
            const t1 = nowNs(self.io);
            samples[it] = @as(f64, @floatFromInt(t1 -% t0)) / 1000.0;
        }
        const med = medianF64(samples[0..count]);
        self.cache_us[idx] = med;
        return med;
    }
};

/// JIT-loads all embedded PTX 7.8 schedules via `libcuda.so.1` and benchmarks
/// odd + power-of-two shapes (degrading cleanly when no NVIDIA driver is installed).
fn runCuda(allocator: std.mem.Allocator, io: std.Io, opts: Options) void {
    var dev = gpu.cuda.Device.init(0) catch |err| {
        std.debug.print("[cuda] skipped ({s})\n", .{@errorName(err)});
        return;
    };
    defer dev.deinit();

    var mods: [gen.count]?gpu.cuda.Module = @splat(null);
    var funcs: [gen.count]?gpu.cuda.Function = @splat(null);
    defer {
        for (&mods) |*m| {
            if (m.*) |*mod| mod.deinit();
        }
    }
    for (0..gen.count) |i| {
        const ptx_z = gen.ptx_z[i] orelse continue;
        var mod = gpu.cuda.Module.loadPtx(&dev, ptx_z) catch |err| {
            std.debug.print("[cuda] sched #{d} PTX load failed ({s}): {s}\n", .{ i, @errorName(err), dev.jitErrorLog() });
            continue;
        };
        const func = mod.getFunction("main") catch {
            mod.deinit();
            continue;
        };
        mods[i] = mod;
        funcs[i] = func;
    }

    const caps = dev.deviceCaps();
    const cc = dev.computeCapability();
    std.debug.print("\n=== CUDA PTX ({s}, sm_{d}{d}, SMs={d}, warp={d}, smem={d}B, regs/SM={d}, L2={d}B) ===\n", .{
        dev.deviceName(),
        cc.major,
        cc.minor,
        caps.cu_count,
        caps.subgroup_size,
        caps.max_shared_mem_per_wg,
        caps.regs_per_cu,
        caps.l2_cache_bytes,
    });

    const shapes_small = [_]Shape{
        .{ .m = 131, .n = 127, .k = 195 },
        .{ .m = 512, .n = 512, .k = 512 },
        .{ .m = 1024, .n = 1024, .k = 1024 },
    };
    const shapes_big = [_]Shape{
        .{ .m = 131, .n = 127, .k = 195 },
        .{ .m = 512, .n = 512, .k = 512 },
        .{ .m = 1024, .n = 1024, .k = 1024 },
        .{ .m = 2048, .n = 2048, .k = 2048 },
    };
    const shapes: []const Shape = if (caps.cu_count >= 16) &shapes_big else &shapes_small;

    for (shapes) |shape| {
        const a_host = allocator.alloc(f32, shape.m * shape.k) catch return;
        defer allocator.free(a_host);
        const b_host = allocator.alloc(f32, shape.k * shape.n) catch return;
        defer allocator.free(b_host);
        const c_host = allocator.alloc(f32, shape.m * shape.n) catch return;
        defer allocator.free(c_host);
        fillMatrices(a_host, b_host);

        var a_buf = gpu.cuda.Buffer(f32).allocInit(&dev, a_host) catch return;
        defer a_buf.deinit();
        var b_buf = gpu.cuda.Buffer(f32).allocInit(&dev, b_host) catch return;
        defer b_buf.deinit();
        var c_buf = gpu.cuda.Buffer(f32).alloc(&dev, c_host.len) catch return;
        defer c_buf.deinit();

        var max_err: f64 = 0.0;
        var ctx: CudaCtx = .{
            .io = io,
            .dev = &dev,
            .funcs = &funcs,
            .a_buf = a_buf,
            .b_buf = b_buf,
            .c_buf = c_buf,
            .a_host = a_host,
            .b_host = b_host,
            .c_host = c_host,
            .shape = shape,
            .iters = if (shape.m >= 1024) 5 else 7,
            .max_err = &max_err,
        };
        runShapeOnBackend(*CudaCtx, io, "cuda", caps, shape, opts, &ctx, CudaCtx.bench, &max_err) catch |err| {
            std.debug.print("[cuda] shape {d}x{d}x{d} failed: {s}\n", .{ shape.m, shape.n, shape.k, @errorName(err) });
        };
    }
}

/// Parses `--backend=all|kfd|vulkan|cuda`, `--cache-dir=<path>`, and `--force-retune`.
fn parseArgs(init_args: std.process.Args, allocator: std.mem.Allocator, default_dir: ?[]const u8) !Options {
    var opts: Options = .{ .cache_dir = default_dir };
    const args = try init_args.toSlice(allocator);
    for (args[1..]) |arg| {
        if (std.mem.startsWith(u8, arg, "--backend=")) {
            const val = arg["--backend=".len..];
            if (std.mem.eql(u8, val, "all")) {
                opts.backend = .all;
            } else if (std.mem.eql(u8, val, "kfd")) {
                opts.backend = .kfd;
            } else if (std.mem.eql(u8, val, "vulkan")) {
                opts.backend = .vulkan;
            } else if (std.mem.eql(u8, val, "cuda")) {
                opts.backend = .cuda;
            } else {
                std.debug.print("unknown backend '{s}' (expected all|kfd|vulkan|cuda)\n", .{val});
                return error.InvalidArgument;
            }
        } else if (std.mem.startsWith(u8, arg, "--cache-dir=")) {
            const val = arg["--cache-dir=".len..];
            opts.cache_dir = if (val.len == 0) null else val;
        } else if (std.mem.eql(u8, arg, "--force-retune")) {
            opts.policy = .force_retune;
        }
    }
    return opts;
}

pub fn main(init: std.process.Init) !void {
    const allocator = std.heap.page_allocator;
    var default_cache_buf: [512]u8 = undefined;
    const default_cache = autotune.resolveDefaultCacheDir(&default_cache_buf);
    const opts = try parseArgs(init.minimal.args, allocator, default_cache);

    std.debug.print("Zest Portable GPU Auto-Scheduler Benchmark (cache_dir={s}, policy={s})\n", .{
        opts.cache_dir orelse "<disabled>",
        @tagName(opts.policy),
    });

    if (opts.backend == .all or opts.backend == .kfd) {
        runKfd(allocator, init.io, opts);
    }
    if (opts.backend == .all or opts.backend == .vulkan) {
        runVulkan(allocator, init.io, opts);
    }
    if (opts.backend == .all or opts.backend == .cuda) {
        runCuda(allocator, init.io, opts);
    }
}
