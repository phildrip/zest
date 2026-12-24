//! Standalone zero-LLVM benchmark, tracer, & parity verifier for Zest's portable Core `.zest`
//! Tensor Core `mma.sync.aligned.m16n8k16` FP16->FP32 GEMM (`gemm_mma_f16.zest`).
//!
//! Queries `cuda.Device.deviceCaps()`, confirms `matrix_unit == .nvidia_mma_m16n8k16_f16`,
//! configures opt-in dynamic shared memory (`> 48 KiB` up to `99 KiB`) via
//! `Function.setMaxDynamicSharedBytes`, ranks and auto-tunes all 32 entries in
//! `std.zest.gpu.schedule.default_mma_gemm_schedules` via hardware CUDA Events (~0.5 us
//! resolution), prints a full sorted per-schedule breakdown for `1024^3`, `2048^3`, and `4096^3`,
//! verifies `NaN`-poisoned exact FP64 parity on every winner and every `.cp_async_ldmatrix`
//! schedule (including odd `131x127x195`), and optionally exports a Perfetto trace via
//! `--trace <path.perfetto.json>` using `std.zest.gpu.trace`.
//!
//! Exits `0` gracefully on hosts without an NVIDIA driver (`CudaDriverUnavailable`).

const std = @import("std");
const gpu = std.zest.gpu;
const cuda = gpu.cuda;
const gk = gpu.kernel;
const schedule = gpu.schedule;
const autotune = gpu.autotune;
const trace = gpu.trace;
const manifest = @import("mma_manifest");

/// RTX 4090 (`sm_89`, 128 SMs) theoretical FP16->FP32 Tensor Core peak throughput in TFLOP/s.
const rtx4090_peak_tflops: f64 = 165.2;

/// Push-constant layout matching `benchmarks/gpu_kernels_src/gemm_mma_f16.zest`.
const GemmMmaPush = extern struct {
    a: gk.ConstGlobalSlice(u16),
    b: gk.ConstGlobalSlice(u16),
    c: gk.GlobalSlice(f32),
    m: u32,
    n: u32,
    k: u32,
    pad: u32 = 0,
};

/// Push-constant layout matching `benchmarks/gpu_kernels_src/splitk_reduce.zest` (40 B).
const SplitKReducePush = extern struct {
    workspace: gk.ConstGlobalSlice(f32),
    out: gk.GlobalSlice(f32),
    mn: u32,
    split_k: u32,
};

const reduce_wg_x: u32 = 256;

/// Parity verification strategy avoiding boolean flags across shape descriptors.
///
/// `.exhaustive` checks every output element (used for odd boundary-stress and small
/// shapes). `.coprime_sample` checks all four corners plus 256 samples stepped by a
/// stride strictly coprime to `m * n`, hitting arbitrary `(r % 16, c % 8)` fragment lanes.
const ParityMode = enum(u8) {
    exhaustive,
    coprime_sample,
};

/// Benchmark matrix geometry `(M, N, K)` paired with its parity verification mode.
const Shape = struct {
    m: u32,
    n: u32,
    k: u32,
    parity: ParityMode,
};

const shapes = [_]Shape{
    .{ .m = 131, .n = 127, .k = 195, .parity = .exhaustive },
    .{ .m = 512, .n = 512, .k = 512, .parity = .exhaustive },
    .{ .m = 1024, .n = 1024, .k = 1024, .parity = .coprime_sample },
    .{ .m = 2048, .n = 2048, .k = 2048, .parity = .coprime_sample },
    .{ .m = 4096, .n = 4096, .k = 4096, .parity = .coprime_sample },
};

/// Live CUDA module, entry function handle, dynamic shared-memory requirement, and schedule.
const LoadedKernel = struct {
    mod: cuda.Module,
    func: cuda.Function,
    dyn_smem_bytes: u32,
    sched: schedule.MmaGemmSchedule,
};

/// Recorded timing sample for one candidate schedule during a shape benchmark.
const ScheduleSample = struct {
    idx: usize,
    mean_us: f64,
};

/// Parsed CLI options for `gpu_mma_bench`.
const CliOpts = struct {
    trace_path: ?[]const u8 = null,
};

/// Parses `--trace <path>` / `--trace=<path>` CLI options from process arguments.
fn parseArgs(args: std.process.Args) !CliOpts {
    var opts: CliOpts = .{};
    var it = args.iterate();
    _ = it.next(); // program name
    while (it.next()) |arg| {
        if (std.mem.eql(u8, arg, "--trace")) {
            opts.trace_path = it.next() orelse return error.InvalidArgument;
        } else if (std.mem.startsWith(u8, arg, "--trace=")) {
            const p = arg["--trace=".len..];
            if (p.len == 0) return error.InvalidArgument;
            opts.trace_path = p;
        }
    }
    return opts;
}

/// Returns monotonic wall clock nanoseconds using the provided `std.Io`.
fn nowNs(io: std.Io) u64 {
    const ns = std.Io.Clock.awake.now(io).nanoseconds;
    return if (ns > 0) @intCast(ns) else 0;
}

/// Launches one candidate schedule (including Split-K reduction when `lk.sched.split_k > 1`).
fn launchCandidate(
    lk: LoadedKernel,
    reduce_fn: cuda.Function,
    push_direct: *const GemmMmaPush,
    ws_d: ?*const cuda.Buffer(f32),
    m: u32,
    n: u32,
) !void {
    const grid = lk.sched.gridDims(m, n);
    const block_x = lk.sched.threadsPerWg();
    if (lk.sched.split_k == 1) {
        try lk.func.launchWithShared(grid, .{ block_x, 1, 1 }, lk.dyn_smem_bytes, std.mem.asBytes(push_direct));
        return;
    }
    const ws = ws_d orelse return error.Unsupported;
    const mn: u32 = m *% n;
    var push_sk = push_direct.*;
    push_sk.c = gk.GlobalSlice(f32).init(ws.devicePtr(), ws.len());
    try lk.func.launchWithShared(grid, .{ block_x, 1, 1 }, lk.dyn_smem_bytes, std.mem.asBytes(&push_sk));
    const red_push: SplitKReducePush = .{
        .workspace = gk.ConstGlobalSlice(f32).init(ws.devicePtr(), ws.len()),
        .out = push_direct.c,
        .mn = mn,
        .split_k = lk.sched.split_k,
    };
    const red_grid_x: u32 = (mn +% (reduce_wg_x - 1)) / reduce_wg_x;
    try reduce_fn.launch(.{ red_grid_x, 1, 1 }, .{ reduce_wg_x, 1, 1 }, std.mem.asBytes(&red_push));
}

/// Context passed into `std.zest.gpu.autotune.tune` to benchmark each candidate kernel
/// using hardware CUDA Events and record per-schedule telemetry + Perfetto trace bars.
/// For Split-K schedules (`split_k > 1`), BOTH the Split-K GEMM and `splitk_reduce` run
/// inside the exact same CUDA Event window for apples-to-apples end-to-end latency.
const BenchCtx = struct {
    dev: *cuda.Device,
    io: std.Io,
    ev_start: *cuda.Event,
    ev_stop: *cuda.Event,
    kernels: []const ?LoadedKernel,
    reduce_fn: cuda.Function,
    push: *const GemmMmaPush,
    ws_d: ?*const cuda.Buffer(f32),
    m: u32,
    n: u32,
    k: u32,
    warmup: usize,
    iters: usize,
    samples: *[manifest.count]?f64,
    tracer: ?*trace.TraceSession,

    /// Executes `warmup` un-timed launches followed by `iters` CUDA-Event-timed launches,
    /// returning pure GPU mean end-to-end latency in microseconds.
    fn run(self: *BenchCtx, idx: usize) anyerror!f64 {
        const lk = self.kernels[idx] orelse return error.Unsupported;
        const grid = lk.sched.gridDims(self.m, self.n);
        const block_x = lk.sched.threadsPerWg();

        for (0..self.warmup) |_| {
            try launchCandidate(lk, self.reduce_fn, self.push, self.ws_d, self.m, self.n);
        }
        try self.dev.sync();

        const host_t0 = nowNs(self.io);
        try self.ev_start.record();
        for (0..self.iters) |_| {
            try launchCandidate(lk, self.reduce_fn, self.push, self.ws_d, self.m, self.n);
        }
        try self.ev_stop.record();
        try self.ev_stop.sync();

        const total_gpu_us = try cuda.Event.elapsedUs(self.ev_start, self.ev_stop);
        const mean_us = @max(total_gpu_us / @as(f64, @floatFromInt(self.iters)), 0.001);
        self.samples[idx] = mean_us;

        if (self.tracer) |tr| {
            var name_buf: [112]u8 = undefined;
            const label = std.fmt.bufPrint(
                &name_buf,
                "S{d} {d}x{d}x{d} st={d} sk={d} {s} ({d}x{d}x{d})",
                .{
                    idx,
                    lk.sched.bm,
                    lk.sched.bn,
                    lk.sched.bk,
                    lk.sched.stages,
                    lk.sched.split_k,
                    @tagName(lk.sched.pipeline),
                    self.m,
                    self.n,
                    self.k,
                },
            ) catch "mma_trial";
            const name_id = try tr.internName(label);
            const dur_ns: u64 = @max(@as(u64, @intFromFloat(mean_us * 1000.0)), 1);
            const bytes_moved: u64 = (@as(u64, self.m) * self.k * 2) +
                (@as(u64, self.k) * self.n * 2) +
                (@as(u64, self.m) * self.n * 4);
            _ = try tr.recordDispatch(.{
                .name_id = name_id,
                .grid_x = grid[0],
                .grid_y = @intCast(@min(grid[1], std.math.maxInt(u16))),
                .wg_size_x = block_x,
                .base_slot = 0,
                .wave_count = grid[0] * grid[1] * grid[2] * lk.sched.warpCount(),
                .bytes_moved = bytes_moved,
                .t_enqueue_ns = host_t0,
                .t_submit_ns = host_t0 +| dur_ns,
            });
        }
        return mean_us;
    }
};

/// Populates `buf` with deterministic pseudo-random IEEE-754 binary16 values in `[-1, 1]`
/// using a fixed LCG seed so CPU and GPU reference runs are reproducible across hosts.
fn fillDeterministicF16(buf: []u16, seed: u64) void {
    var s = seed;
    for (buf) |*dst| {
        s = s *% 6364136223846793005 +% 1442695040888963407;
        const r_u: u32 = @truncate(s >> 40);
        const f: f32 = (@as(f32, @floatFromInt(r_u)) / @as(f32, 1 << 24) - 0.5) * 2.0;
        const h: f16 = @floatCast(f);
        dst.* = @bitCast(h);
    }
}

/// Checks one output element `(r, c)` against exact FP64 dot-product accumulation,
/// explicitly rejecting non-finite values so `NaN`/`Inf` can never bypass `diff > max_abs`.
fn checkElemParity(
    a_h: []const u16,
    b_h: []const u16,
    c_got: []const f32,
    shape: Shape,
    r: usize,
    c: usize,
    tol: f64,
    max_abs: *f64,
) !void {
    const got_f32 = c_got[r * shape.n + c];
    if (!std.math.isFinite(got_f32)) return error.ParityFailed;
    var ref: f64 = 0.0;
    for (0..shape.k) |kk| {
        const av: f16 = @bitCast(a_h[r * shape.k + kk]);
        const bv: f16 = @bitCast(b_h[kk * shape.n + c]);
        ref += @as(f64, @floatCast(av)) * @as(f64, @floatCast(bv));
    }
    const diff = @abs(@as(f64, @floatCast(got_f32)) - ref);
    if (diff > max_abs.*) max_abs.* = diff;
    if (diff > tol) return error.ParityFailed;
}

/// Verifies `c_got` against FP64 reference under `shape.parity`, returning max absolute error.
///
/// Tight tolerance `1e-3 + 2e-5 * K` catches real fragment/index bugs immediately while
/// comfortably accommodating expected FP32 Tensor Core accumulation rounding.
fn verifyParity(
    a_h: []const u16,
    b_h: []const u16,
    c_got: []const f32,
    shape: Shape,
) !f64 {
    const tol: f64 = 1e-3 + 2e-5 * @as(f64, @floatFromInt(shape.k));
    var max_abs: f64 = 0.0;

    switch (shape.parity) {
        .exhaustive => {
            for (0..shape.m) |r| {
                for (0..shape.n) |c| {
                    try checkElemParity(a_h, b_h, c_got, shape, r, c, tol, &max_abs);
                }
            }
        },
        .coprime_sample => {
            const total: usize = @as(usize, shape.m) * shape.n;
            const corners = [_][2]usize{
                .{ 0, 0 },
                .{ 0, shape.n - 1 },
                .{ shape.m - 1, 0 },
                .{ shape.m - 1, shape.n - 1 },
            };
            for (corners) |rc| {
                try checkElemParity(a_h, b_h, c_got, shape, rc[0], rc[1], tol, &max_abs);
            }
            var stride: usize = @max(@as(usize, 1), total / 257);
            while (std.math.gcd(total, stride) != 1) stride += 1;
            const n_samples = @min(total, 256);
            for (0..n_samples) |s| {
                const idx = (s * stride) % total;
                try checkElemParity(a_h, b_h, c_got, shape, idx / shape.n, idx % shape.n, tol, &max_abs);
            }
        },
    }
    return max_abs;
}

/// Runs `NaN`-poisoned launch (poisoning both `c_d` and active Split-K workspace slices)
/// + exact FP64 parity check for one `LoadedKernel` on `shape`.
fn verifyKernelParity(
    dev: *cuda.Device,
    lk: LoadedKernel,
    reduce_fn: cuda.Function,
    push: *const GemmMmaPush,
    ws_d: ?*cuda.Buffer(f32),
    a_h: []const u16,
    b_h: []const u16,
    c_h: []f32,
    c_d: *cuda.Buffer(f32),
    sh: Shape,
) !f64 {
    @memset(c_h, std.math.nan(f32));
    try c_d.upload(c_h);
    if (lk.sched.split_k > 1) {
        const ws = ws_d orelse return error.Unsupported;
        const mn: usize = @as(usize, sh.m) * sh.n;
        for (0..lk.sched.split_k) |s| {
            try ws.uploadAt(s * mn, c_h);
        }
    }
    try launchCandidate(lk, reduce_fn, push, ws_d, sh.m, sh.n);
    try dev.sync();
    try c_d.download(c_h);
    return verifyParity(a_h, b_h, c_h, sh);
}

/// Prints a sorted per-schedule throughput breakdown table (`us`, `TFLOP/s`, `% peak` on RTX 4090, `sk`, `smem`).
fn printScheduleBreakdown(
    sh: Shape,
    caps: schedule.DeviceCaps,
    samples: *const [manifest.count]?f64,
    kernels: []const ?LoadedKernel,
) void {
    var list: [manifest.count]ScheduleSample = undefined;
    var count: usize = 0;
    for (samples, 0..) |opt_us, i| {
        if (opt_us) |us| {
            list[count] = .{ .idx = i, .mean_us = us };
            count += 1;
        }
    }
    std.mem.sort(ScheduleSample, list[0..count], {}, struct {
        fn lt(_: void, a: ScheduleSample, b: ScheduleSample) bool {
            return a.mean_us < b.mean_us;
        }
    }.lt);

    const is_rtx4090 = caps.arch_id == 89 and caps.cu_count == 128;
    const flops: f64 = 2.0 * @as(f64, @floatFromInt(sh.m)) * @as(f64, @floatFromInt(sh.n)) * @as(f64, @floatFromInt(sh.k));
    std.debug.print("  --- Per-schedule breakdown ({d}x{d}x{d}, sorted fastest-first, CUDA Events) ---\n", .{ sh.m, sh.n, sh.k });
    for (list[0..count], 0..) |item, rank| {
        const lk = kernels[item.idx].?;
        const s = lk.sched;
        const smem_b = s.sharedBytesChecked() orelse 0;
        const tflops = (flops / (item.mean_us * 1e-6)) / 1e12;
        if (is_rtx4090) {
            const pct_peak = (tflops / rtx4090_peak_tflops) * 100.0;
            std.debug.print(
                "    #{d:2}: S{d:<2} | {d:3}x{d:3}x{d:2} w={d}x{d} st={d} sk={d} | {s:<20} | smem={d:5}B(dyn={d:5}B) | {d:8.2} us | {d:6.2} TFLOP/s ({d:5.1}% peak)\n",
                .{
                    rank + 1,
                    item.idx,
                    s.bm,
                    s.bn,
                    s.bk,
                    s.warps_m,
                    s.warps_n,
                    s.stages,
                    s.split_k,
                    @tagName(s.pipeline),
                    smem_b,
                    lk.dyn_smem_bytes,
                    item.mean_us,
                    tflops,
                    pct_peak,
                },
            );
        } else {
            std.debug.print(
                "    #{d:2}: S{d:<2} | {d:3}x{d:3}x{d:2} w={d}x{d} st={d} sk={d} | {s:<20} | smem={d:5}B(dyn={d:5}B) | {d:8.2} us | {d:6.2} TFLOP/s\n",
                .{
                    rank + 1,
                    item.idx,
                    s.bm,
                    s.bn,
                    s.bk,
                    s.warps_m,
                    s.warps_n,
                    s.stages,
                    s.split_k,
                    @tagName(s.pipeline),
                    smem_b,
                    lk.dyn_smem_bytes,
                    item.mean_us,
                    tflops,
                },
            );
        }
    }
}

pub fn main(init: std.process.Init) !void {
    const gpa = std.heap.page_allocator;
    const io = init.io;
    const cli = try parseArgs(init.minimal.args);

    var dev = cuda.Device.init(0) catch |err| switch (err) {
        error.CudaDriverUnavailable, error.CudaInvalidDevice => {
            std.debug.print("gpu_mma_bench: NVIDIA driver unavailable ({s}), exiting cleanly.\n", .{@errorName(err)});
            return;
        },
        else => return err,
    };
    defer dev.deinit();

    const caps = dev.deviceCaps();
    std.debug.print(
        "gpu_mma_bench: device='{s}' sm_{d}{d} sms={d} max_smem={d}B matrix_unit={s} topology={s} domain={d}\n",
        .{
            dev.deviceName(),
            dev.cc.major,
            dev.cc.minor,
            caps.cu_count,
            caps.max_shared_mem_per_wg,
            @tagName(caps.matrix_unit),
            @tagName(caps.memory_topology),
            caps.memory_domain_id,
        },
    );
    if (caps.matrix_unit != .nvidia_mma_m16n8k16_f16) {
        std.debug.print("gpu_mma_bench: device lacks sm_80+ m16n8k16 Tensor Cores, exiting cleanly.\n", .{});
        return;
    }

    var ev_start = try cuda.Event.init(&dev);
    defer ev_start.deinit();
    var ev_stop = try cuda.Event.init(&dev);
    defer ev_stop.deinit();

    var reduce_mod = try cuda.Module.loadPtx(&dev, manifest.splitk_reduce_ptx_z);
    defer reduce_mod.deinit();
    const reduce_fn = try reduce_mod.getFunction("main");

    var loaded: [manifest.count]?LoadedKernel = @splat(null);
    defer {
        for (&loaded) |*opt| {
            if (opt.*) |*lk| lk.mod.deinit();
        }
    }

    for (0..manifest.count) |i| {
        const ptx_z = manifest.ptx_z[i] orelse continue;
        const dyn_smem = manifest.dynamic_shared_bytes[i];
        // Skip schedules whose opt-in dynamic shared memory exceeds this GPU's hardware limit
        // so `cuFuncSetAttribute(MAX_DYNAMIC_SHARED_SIZE_BYTES)` never fails on <96 KiB GPUs.
        if (dyn_smem > caps.max_shared_mem_per_wg) continue;
        var mod = try cuda.Module.loadPtx(&dev, ptx_z);
        errdefer mod.deinit();
        const func = try mod.getFunction("main");
        if (dyn_smem > 0) {
            try func.setMaxDynamicSharedBytes(dyn_smem);
        }
        loaded[i] = .{
            .mod = mod,
            .func = func,
            .dyn_smem_bytes = dyn_smem,
            .sched = schedule.default_mma_gemm_schedules[i],
        };
    }

    var trace_session = trace.TraceSession.initWithOptions(gpa, .{}, .{ .dispatch_only = true });
    defer trace_session.deinit();
    const tracer_ptr: ?*trace.TraceSession = if (cli.trace_path != null) &trace_session else null;

    var cache_dir_buf: [512]u8 = undefined;
    const cache_dir = autotune.resolveDefaultCacheDir(&cache_dir_buf);

    for (shapes) |sh| {
        const shape_t0 = nowNs(io);
        const mn: usize = @as(usize, sh.m) * sh.n;
        const mk: usize = @as(usize, sh.m) * sh.k;
        const kn: usize = @as(usize, sh.k) * sh.n;

        const a_h = try gpa.alloc(u16, mk);
        defer gpa.free(a_h);
        const b_h = try gpa.alloc(u16, kn);
        defer gpa.free(b_h);
        const c_h = try gpa.alloc(f32, mn);
        defer gpa.free(c_h);

        fillDeterministicF16(a_h, @as(u64, 0x1234_5678_9abc_def0) +% sh.m);
        fillDeterministicF16(b_h, @as(u64, 0xfedc_ba98_7654_3210) +% sh.k);

        var a_d = try cuda.Buffer(u16).alloc(&dev, mk);
        defer a_d.deinit();
        var b_d = try cuda.Buffer(u16).alloc(&dev, kn);
        defer b_d.deinit();
        var c_d = try cuda.Buffer(f32).alloc(&dev, mn);
        defer c_d.deinit();

        try a_d.upload(a_h);
        try b_d.upload(b_h);

        const push: GemmMmaPush = .{
            .a = gk.ConstGlobalSlice(u16).init(a_d.devicePtr(), @intCast(mk)),
            .b = gk.ConstGlobalSlice(u16).init(b_d.devicePtr(), @intCast(kn)),
            .c = gk.GlobalSlice(f32).init(c_d.devicePtr(), @intCast(mn)),
            .m = sh.m,
            .n = sh.n,
            .k = sh.k,
        };

        var ranked: [schedule.default_mma_gemm_schedules.len]usize = @splat(0);
        const n_ranked = schedule.rankMmaGemmSchedules(&schedule.default_mma_gemm_schedules, caps, sh.m, sh.n, sh.k, &ranked);
        if (n_ranked == 0) return error.NoViableCandidate;

        // Allocate reusable Split-K workspace sized to the maximum feasible `split_k` for this shape.
        var max_split_k: u32 = 1;
        for (ranked[0..n_ranked]) |idx| {
            const sk = schedule.default_mma_gemm_schedules[idx].split_k;
            if (sk > max_split_k) max_split_k = sk;
        }
        if (sh.parity == .exhaustive) {
            for (loaded) |opt_lk| {
                if (opt_lk) |lk| {
                    if (lk.sched.split_k > max_split_k) max_split_k = lk.sched.split_k;
                }
            }
        }
        var ws_d_opt: ?cuda.Buffer(f32) = if (max_split_k > 1)
            try cuda.Buffer(f32).alloc(&dev, mn * @as(usize, max_split_k))
        else
            null;
        defer if (ws_d_opt) |*wb| wb.deinit();
        const ws_mut_ptr: ?*cuda.Buffer(f32) = if (ws_d_opt) |*wb| wb else null;
        const ws_ptr: ?*const cuda.Buffer(f32) = ws_mut_ptr;

        var samples: [manifest.count]?f64 = @splat(null);
        const iters: usize = if (sh.m >= 4096) 12 else if (sh.m >= 2048) 16 else 25;
        var ctx: BenchCtx = .{
            .dev = &dev,
            .io = io,
            .ev_start = &ev_start,
            .ev_stop = &ev_stop,
            .kernels = &loaded,
            .reduce_fn = reduce_fn,
            .push = &push,
            .ws_d = ws_ptr,
            .m = sh.m,
            .n = sh.n,
            .k = sh.k,
            .warmup = 4,
            .iters = iters,
            .samples = &samples,
            .tracer = tracer_ptr,
        };
        const tune_opts: autotune.TuneOptions = .{
            .cache_dir = cache_dir,
            .key = .{
                .caps = caps,
                .kernel_name = "gemm_mma_f16",
                .m = sh.m,
                .n = sh.n,
                .k = sh.k,
            },
            .max_trials = n_ranked,
            .policy = .force_retune,
        };
        const res = try autotune.tune(*BenchCtx, tune_opts, ranked[0..n_ranked], &ctx, BenchCtx.run);

        // Verify NaN-poisoned FP64 parity on the winning schedule.
        const win = loaded[res.best_idx].?;
        const max_abs = try verifyKernelParity(&dev, win, reduce_fn, &push, ws_mut_ptr, a_h, b_h, c_h, &c_d, sh);

        // On exhaustive shapes (`131x127x195` fallback and `512^3` fast_aligned), also verify
        // EVERY `.cp_async_ldmatrix` schedule (including all Split-K schedules!) individually.
        var cp_verified: usize = 0;
        if (sh.parity == .exhaustive) {
            for (loaded) |opt_lk| {
                const lk = opt_lk orelse continue;
                if (lk.sched.pipeline != .cp_async_ldmatrix) continue;
                _ = try verifyKernelParity(&dev, lk, reduce_fn, &push, ws_mut_ptr, a_h, b_h, c_h, &c_d, sh);
                cp_verified += 1;
            }
        }

        const flops: f64 = 2.0 * @as(f64, @floatFromInt(sh.m)) * @as(f64, @floatFromInt(sh.n)) * @as(f64, @floatFromInt(sh.k));
        const tflops: f64 = (flops / (res.best_us * 1e-6)) / 1e12;
        const is_rtx4090 = caps.arch_id == 89 and caps.cu_count == 128;

        // Verify warm disk-cache hit when a cache dir is available.
        var warm_hit = false;
        var warm_trials: usize = 99;
        if (cache_dir != null) {
            var warm_opts = tune_opts;
            warm_opts.policy = .cached;
            const wr = try autotune.tune(*BenchCtx, warm_opts, ranked[0..n_ranked], &ctx, BenchCtx.run);
            warm_hit = wr.source == .cache_hit;
            warm_trials = wr.trials_run;
        }

        const shape_t1 = nowNs(io);
        if (tracer_ptr) |tr| {
            var sbuf: [48]u8 = undefined;
            const sname = std.fmt.bufPrint(&sbuf, "shape_{d}x{d}x{d}", .{ sh.m, sh.n, sh.k }) catch "shape";
            const nid = try tr.internName(sname);
            try tr.recordHostSpan(.{
                .name_id = nid,
                .lane_id = 0,
                .t_start_ns = shape_t0,
                .t_end_ns = shape_t1,
            });
        }

        if (is_rtx4090) {
            const pct_peak: f64 = (tflops / rtx4090_peak_tflops) * 100.0;
            std.debug.print(
                "  {d:4}x{d:4}x{d:4} | win=S{d:<2} ({d}x{d}x{d} w={d}x{d} st={d} sk={d} {s}) | {d:8.2} us | {d:6.2} TFLOP/s ({d:5.1}% peak) | max_abs={e:.2} | mode={s} | cp_verified={d} | warm_hit={} trials={d}\n",
                .{
                    sh.m,
                    sh.n,
                    sh.k,
                    res.best_idx,
                    win.sched.bm,
                    win.sched.bn,
                    win.sched.bk,
                    win.sched.warps_m,
                    win.sched.warps_n,
                    win.sched.stages,
                    win.sched.split_k,
                    @tagName(win.sched.pipeline),
                    res.best_us,
                    tflops,
                    pct_peak,
                    max_abs,
                    @tagName(sh.parity),
                    cp_verified,
                    warm_hit,
                    warm_trials,
                },
            );
        } else {
            std.debug.print(
                "  {d:4}x{d:4}x{d:4} | win=S{d:<2} ({d}x{d}x{d} w={d}x{d} st={d} sk={d} {s}) | {d:8.2} us | {d:6.2} TFLOP/s (peak=n/a) | max_abs={e:.2} | mode={s} | cp_verified={d} | warm_hit={} trials={d}\n",
                .{
                    sh.m,
                    sh.n,
                    sh.k,
                    res.best_idx,
                    win.sched.bm,
                    win.sched.bn,
                    win.sched.bk,
                    win.sched.warps_m,
                    win.sched.warps_n,
                    win.sched.stages,
                    win.sched.split_k,
                    @tagName(win.sched.pipeline),
                    res.best_us,
                    tflops,
                    max_abs,
                    @tagName(sh.parity),
                    cp_verified,
                    warm_hit,
                    warm_trials,
                },
            );
        }

        if (sh.m >= 1024) {
            printScheduleBreakdown(sh, caps, &samples, &loaded);
        }
    }

    if (cli.trace_path) |trace_path| {
        var json_out: std.Io.Writer.Allocating = .init(gpa);
        defer json_out.deinit();
        try trace_session.writePerfettoJson(gpa, &json_out.writer, .{
            .emit_waves = false,
            .emit_counters = false,
            .emit_flows = false,
        });
        try std.Io.Dir.cwd().writeFile(io, .{
            .sub_path = trace_path,
            .data = json_out.written(),
        });
        std.debug.print("gpu_mma_bench: wrote Perfetto trace ({d} bytes) to '{s}'\n", .{ json_out.written().len, trace_path });
    }
}
