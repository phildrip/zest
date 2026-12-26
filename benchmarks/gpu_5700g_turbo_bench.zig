//! Unified Live Ryzen 7 5700G Turbo Benchmark:
//! - Spike 1: Coherent UMA `global_atomic_add` CPU+GPU Work-Stealing FP32 GEMM (`cpu_exec.gemmF32Tile`)
//! - Spike 3A: Vega 8 `gfx90c` `8 x 8` Register-Tiled FP32 GEMM (`64x64x16` & `128x128x16`)
//! - Spike 3B-Turbo: Vega 8 `gfx90c` Packed 2xFP16 `v_pk_fma_f16` tile shoot-out (`64x64`, `64x128`, `128x128`)
//! - Spike 4: 1 TFLOP/s APU Chase — Coherent UMA `v_pk_fma_f16` + Zen 3 AVX2 Work-Stealing
//!
//! Strictly follows AMD `/dev/kfd` PASID hygiene:
//! - Pre-loads all `.hsaco` modules, allocates page-aligned host slabs (up to `4096^3`),
//!   and warms the persistent CPU worker pool strictly BEFORE `KfdDevice.init()`.
//! - Registers both the 64B atomic work-queue page AND the shared CPU+GPU output slab
//!   `c_buf` with COHERENT `registerUserPtr` (preventing delayed dirty CPU eviction or
//!   spatial prefetcher corruption of GPU-written tiles), while keeping read-only input
//!   matrix slabs (`a_buf`, `b_buf`) in fast `registerUserPtrNonCoherent`.
//! - Tears down `KfdDevice` strictly BEFORE shutting down the worker pool or unmapping slabs.
//!
//! Usage:
//!   gpu_5700g_turbo_bench --kernel-dir <dir containing .hsaco kernels>

const std = @import("std");
const linux = std.os.linux;
const gpu = std.zest.gpu;
const gk = gpu.kernel;
const kfd = gpu.kfd;
const cpu_exec = gpu.cpu_exec;
const sched = gpu.schedule;

/// Push-constant root matching `gemm_portable.zest` (64 B).
const GemmF32Push = extern struct {
    a: gk.ConstGlobalSlice(f32),
    b: gk.ConstGlobalSlice(f32),
    c: gk.GlobalSlice(f32),
    m: u32,
    n: u32,
    k: u32,
    pad: u32 = 0,
};

/// Push-constant root matching `hetero_worksteal_gemm.zest` (96 B).
const WorkstealGemmPush = extern struct {
    a: gk.ConstGlobalSlice(f32),
    b: gk.ConstGlobalSlice(f32),
    c: gk.GlobalSlice(f32),
    queue: gk.GlobalSlice(u32),
    m: u32,
    n: u32,
    k: u32,
    total_tiles: u32,
    tiles_n: u32,
    _pad0: u32 = 0,
    _pad1: u32 = 0,
    _pad2: u32 = 0,
};

/// Push-constant root matching `hetero_gemm_pkf16*.zest` (64 B).
const PkF16GemmPush = extern struct {
    a_f16: gk.ConstGlobalSlice(u16),
    b_pk: gk.ConstGlobalSlice(u32),
    c: gk.GlobalSlice(f32),
    m: u32,
    n: u32,
    k: u32,
    pad: u32 = 0,
};

/// Push-constant root matching `hetero_worksteal_pkf16*.zest` (96 B).
const WorkstealPkF16Push = extern struct {
    a_f16: gk.ConstGlobalSlice(u16),
    b_pk: gk.ConstGlobalSlice(u32),
    c: gk.GlobalSlice(f32),
    queue: gk.GlobalSlice(u32),
    m: u32,
    n: u32,
    k: u32,
    total_tiles: u32,
    tiles_n: u32,
    _pad0: u32 = 0,
    _pad1: u32 = 0,
    _pad2: u32 = 0,
};

comptime {
    std.debug.assert(@sizeOf(GemmF32Push) == 64);
    std.debug.assert(@sizeOf(WorkstealGemmPush) == 96);
    std.debug.assert(@sizeOf(PkF16GemmPush) == 64);
    std.debug.assert(@sizeOf(WorkstealPkF16Push) == 96);
}

const Shape = struct {
    label: []const u8,
    m: u32,
    n: u32,
    k: u32,
    iters: usize,
};

const spike1_shapes = [_]Shape{
    .{ .label = "1024^3", .m = 1024, .n = 1024, .k = 1024, .iters = 7 },
    .{ .label = "2048^3", .m = 2048, .n = 2048, .k = 2048, .iters = 5 },
    .{ .label = "1536x2048x1024", .m = 1536, .n = 2048, .k = 1024, .iters = 5 },
    .{ .label = "1024x3072x512", .m = 1024, .n = 3072, .k = 512, .iters = 7 },
    .{ .label = "2048x1024x2048", .m = 2048, .n = 1024, .k = 2048, .iters = 5 },
};

const spike3a_shapes = [_]Shape{
    .{ .label = "1024^3", .m = 1024, .n = 1024, .k = 1024, .iters = 7 },
    .{ .label = "2048^3", .m = 2048, .n = 2048, .k = 2048, .iters = 5 },
};

const spike3b_shapes = [_]Shape{
    .{ .label = "1024^3", .m = 1024, .n = 1024, .k = 1024, .iters = 7 },
    .{ .label = "2048^3", .m = 2048, .n = 2048, .k = 2048, .iters = 5 },
    .{ .label = "4096^3", .m = 4096, .n = 4096, .k = 4096, .iters = 3 },
    .{ .label = "1536x2048x1024", .m = 1536, .n = 2048, .k = 1024, .iters = 5 },
};

const spike4_shapes = [_]Shape{
    .{ .label = "1024^3", .m = 1024, .n = 1024, .k = 1024, .iters = 7 },
    .{ .label = "2048^3", .m = 2048, .n = 2048, .k = 2048, .iters = 5 },
    .{ .label = "4096^3", .m = 4096, .n = 4096, .k = 4096, .iters = 3 },
    .{ .label = "1536x2048x1024", .m = 1536, .n = 2048, .k = 1024, .iters = 5 },
    .{ .label = "1024x3072x512", .m = 1024, .n = 3072, .k = 512, .iters = 7 },
};

fn nowNs(io: std.Io) u64 {
    const raw = std.Io.Clock.awake.now(io).nanoseconds;
    return if (raw > 0) @intCast(raw) else 0;
}

fn mmapHostPages(byte_len: usize) ![]align(4096) u8 {
    const aligned = try kfd.alignUp4096(@max(byte_len, 4096));
    const rc = linux.mmap(
        null,
        aligned,
        .{ .READ = true, .WRITE = true },
        .{ .TYPE = .PRIVATE, .ANONYMOUS = true },
        -1,
        0,
    );
    if (linux.errno(rc) != .SUCCESS or rc == 0) return error.OutOfMemory;
    const ptr: [*]align(4096) u8 = @ptrFromInt(rc);
    return ptr[0..aligned];
}

fn munmapHostPages(slice: []align(4096) u8) void {
    _ = linux.munmap(slice.ptr, slice.len);
}

fn readFileAlloc(io: std.Io, allocator: std.mem.Allocator, path: []const u8) ![]u8 {
    var file = try std.Io.Dir.cwd().openFile(io, path, .{});
    defer file.close(io);
    const stat = try file.stat(io);
    const len: usize = @intCast(stat.size);
    const buf = try allocator.alloc(u8, len);
    errdefer allocator.free(buf);
    const got = try file.readPositionalAll(io, buf, 0);
    if (got != len) return error.UnexpectedEof;
    return buf;
}

fn gemmGflops(m: u32, n: u32, k: u32, us: f64) f64 {
    if (us <= 0.0) return 0.0;
    const flops: f64 = 2.0 * @as(f64, @floatFromInt(m)) * @as(f64, @floatFromInt(n)) * @as(f64, @floatFromInt(k));
    return flops / (us * 1_000.0);
}

/// Converts a measured floating-point GFLOP/s rate into a safe non-zero `u32` for `planWorkstealLaunch`.
fn gflopsToU32(gf: f64) u32 {
    if (!std.math.isFinite(gf) or gf <= 1.0) return 1;
    const rounded = @round(gf);
    const max_f: f64 = @floatFromInt(std.math.maxInt(u32));
    if (rounded >= max_f) return std.math.maxInt(u32);
    return @intFromFloat(rounded);
}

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

fn fillDeterministicF32(buf: []f32, seed: u64) void {
    var s: u64 = seed;
    for (buf) |*v| {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        const u: f32 = @floatFromInt(@as(u32, @truncate(s & 0xFFFF)));
        v.* = (u / 65535.0) - 0.5;
    }
}

fn fillDeterministicF16Small(buf: []u16, seed: u64) void {
    var s: u64 = seed;
    for (buf) |*v| {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        const u: f32 = @floatFromInt(@as(u32, @truncate(s & 0xFFFF)));
        // Bounded values keep long K=4096 FP16 accumulation finite and tightly accurate.
        const f: f16 = @floatCast(((u / 65535.0) - 0.5) * 0.0625);
        v.* = @bitCast(f);
    }
}

/// CPU worker pool context for Spike 1 FP32 work-stealing using cache-blocked `cpu_exec.gemmF32Tile`.
/// Delegates tail-cutoff gating to pure Core Zest `schedule.decideCpuTileClaim`.
const CpuWorkStealF32Ctx = struct {
    a: []const f32,
    b: []const f32,
    c: []f32,
    queue: [*]u32,
    m: u32,
    n: u32,
    k: u32,
    total_tiles: u32,
    tiles_n: u32,
    plan: sched.WorkstealLaunchPlan,
    /// Isolated on its own 64-byte cache line to avoid false sharing with read-only context fields.
    cpu_tiles_claimed: u32 align(64) = 0,

    fn run(self: *CpuWorkStealF32Ctx, _: u32, _: u32) void {
        while (true) {
            const cur = @atomicLoad(u32, &self.queue[0], .monotonic);
            const cpu_claimed = @atomicLoad(u32, &self.cpu_tiles_claimed, .monotonic);
            if (sched.decideCpuTileClaim(cur, self.total_tiles, cpu_claimed, self.plan) != .claim_tile) break;
            const tile_id = @atomicRmw(u32, &self.queue[0], .Add, 1, .acq_rel);
            if (tile_id >= self.total_tiles) break;
            _ = @atomicRmw(u32, &self.cpu_tiles_claimed, .Add, 1, .monotonic);
            const tile_y = tile_id / self.tiles_n;
            const tile_x = tile_id % self.tiles_n;
            cpu_exec.gemmF32Tile(self.a, self.b, self.c, self.m, self.n, self.k, tile_y * 64, tile_x * 64, 64, 64);
        }
    }
};

/// CPU worker pool context for Spike 4 packed-2xFP16 work-stealing using `cpu_exec.gemmF16PkTile`.
/// Records CPU-claimed tile IDs into a non-atomic host `tile_owner` byte slice (safe because
/// every `tile_id` is uniquely claimed by at most one GPU workgroup or CPU thread) and delegates
/// tail-cutoff gating to pure Core Zest `schedule.decideCpuTileClaim`.
const CpuWorkStealPkF16Ctx = struct {
    a_f16: []const u16,
    b_pk: []const u32,
    c: []f32,
    queue: [*]u32,
    tile_owner: ?[]u8,
    m: u32,
    n: u32,
    k: u32,
    tile_m: u32,
    tile_n: u32,
    total_tiles: u32,
    tiles_n: u32,
    /// Hardware-agnostic launch and dynamic tail-guard plan from `schedule.planWorkstealLaunch`.
    plan: sched.WorkstealLaunchPlan,
    /// Isolated on its own 64-byte cache line to avoid false sharing with read-only context fields.
    cpu_tiles_claimed: u32 align(64) = 0,

    fn run(self: *CpuWorkStealPkF16Ctx, _: u32, _: u32) void {
        while (true) {
            const cur = @atomicLoad(u32, &self.queue[0], .monotonic);
            const cpu_claimed = @atomicLoad(u32, &self.cpu_tiles_claimed, .monotonic);
            if (sched.decideCpuTileClaim(cur, self.total_tiles, cpu_claimed, self.plan) != .claim_tile) break;
            const tile_id = @atomicRmw(u32, &self.queue[0], .Add, 1, .acq_rel);
            if (tile_id >= self.total_tiles) break;
            _ = @atomicRmw(u32, &self.cpu_tiles_claimed, .Add, 1, .monotonic);
            if (self.tile_owner) |own| own[tile_id] = 1;
            const tile_y = tile_id / self.tiles_n;
            const tile_x = tile_id % self.tiles_n;
            cpu_exec.gemmF16PkTile(
                self.a_f16,
                self.b_pk,
                self.c,
                self.m,
                self.n,
                self.k,
                tile_y * self.tile_m,
                tile_x * self.tile_n,
                self.tile_m,
                self.tile_n,
            );
        }
    }
};

fn verifySampledF32(
    a: []const f32,
    b: []const f32,
    c: []const f32,
    m: u32,
    n: u32,
    k: u32,
    tol: f32,
) !f32 {
    var max_err: f32 = 0.0;
    const rows = [_]u32{ 0, m / 4, m / 2, (3 * m) / 4, m - 1 };
    const cols = [_]u32{ 0, 1, n / 3, n / 2, (2 * n) / 3, n - 1 };
    for (rows) |r| {
        for (cols) |col| {
            var ref: f32 = 0.0;
            for (0..k) |kk| {
                ref = @mulAdd(f32, a[@as(usize, r) * k + kk], b[kk * n + col], ref);
            }
            const got = c[@as(usize, r) * n + col];
            if (!std.math.isFinite(got)) return error.NonFiniteOutput;
            const err = @abs(got - ref);
            if (err > max_err) max_err = err;
        }
    }
    if (max_err > tol) return error.ParityMismatch;
    return max_err;
}

fn verifyOnePkF16Cell(
    a_f16: []const u16,
    b_pk: []const u32,
    c: []const f32,
    n: u32,
    k: u32,
    r: u32,
    col: u32,
) !struct { err_f16: f32, err_f64: f32 } {
    const n_pairs = n >> 1;
    const pair_col = col >> 1;
    const hi = (col & 1) != 0;
    var acc_f16: f16 = 0.0;
    var acc_f64: f64 = 0.0;
    for (0..k) |kk| {
        const av: f16 = @bitCast(a_f16[@as(usize, r) * k + kk]);
        const bp = b_pk[kk * n_pairs + pair_col];
        const bv_bits: u16 = @truncate(if (hi) bp >> 16 else bp);
        const bv: f16 = @bitCast(bv_bits);
        const af: f32 = @floatCast(av);
        const bf: f32 = @floatCast(bv);
        acc_f16 = @floatCast(@mulAdd(f32, af, bf, @floatCast(acc_f16)));
        acc_f64 += @as(f64, af) * @as(f64, bf);
    }
    const got = c[@as(usize, r) * n + col];
    if (!std.math.isFinite(got)) return error.NonFiniteOutput;
    return .{
        .err_f16 = @abs(got - @as(f32, @floatCast(acc_f16))),
        .err_f64 = @abs(got - @as(f32, @floatCast(acc_f64))),
    };
}

fn verifySampledPkF16(
    a_f16: []const u16,
    b_pk: []const u32,
    c: []const f32,
    m: u32,
    n: u32,
    k: u32,
    tol_f16: f32,
) !struct { max_f16: f32, max_f64: f32 } {
    var max_f16: f32 = 0.0;
    var max_f64: f32 = 0.0;
    const rows = [_]u32{ 0, m / 4, m / 2, (3 * m) / 4, m - 1 };
    const cols = [_]u32{ 0, 1, n / 3, n / 2, (2 * n) / 3, n - 1 };
    for (rows) |r| {
        for (cols) |col| {
            const e = try verifyOnePkF16Cell(a_f16, b_pk, c, n, k, r, col);
            if (e.err_f16 > max_f16) max_f16 = e.err_f16;
            if (e.err_f64 > max_f64) max_f64 = e.err_f64;
        }
    }
    if (max_f16 > tol_f16) return error.ParityMismatch;
    return .{ .max_f16 = max_f16, .max_f64 = max_f64 };
}

/// Expected tile-owner participation derived from a `WorkstealLaunchPlan`.
///
/// Using an explicit enum lets `verifyWorkstealPkF16Ownership` enforce exact parity and
/// non-zero tile checks across dual CPU+GPU, GPU-only (e.g. discrete PCIe), and CPU-only
/// (`.active_full_drain`) plans without false `MissingCpuTiles`/`MissingGpuTiles` errors.
const OwnerExpectation = enum(u8) {
    none,
    gpu_only,
    cpu_only,
    both,
};

fn expectedOwnersFromPlan(plan: sched.WorkstealLaunchPlan) OwnerExpectation {
    const has_gpu = plan.gpu_workgroups > 0;
    const has_cpu = plan.cpu_threads > 0 and plan.cpu_policy != .disabled;
    if (has_gpu and has_cpu) return .both;
    if (has_gpu) return .gpu_only;
    if (has_cpu) return .cpu_only;
    return .none;
}

/// Explicitly verifies GPU-owned tiles (`tile_owner[id] == 0` against exact `f16`
/// accumulation ref `tol_gpu_f16` and reports `f64` diff) and CPU-owned tiles
/// (`tile_owner[id] == 1` against exact `f64` ref `tol_cpu_f64`), cross-checking that
/// `tile_owner` marks match `expected_cpu_tiles` and that every executor active under
/// `owner_expect` claimed at least one tile.
fn verifyWorkstealPkF16Ownership(
    a_f16: []const u16,
    b_pk: []const u32,
    c: []const f32,
    tile_owner: []const u8,
    m: u32,
    n: u32,
    k: u32,
    tile_m: u32,
    tile_n: u32,
    total_tiles: u32,
    tiles_n: u32,
    expected_gpu_tiles: u32,
    expected_cpu_tiles: u32,
    owner_expect: OwnerExpectation,
    tol_gpu_f16: f32,
    tol_cpu_f64: f32,
) !struct { gpu_checked: u32, cpu_checked: u32, max_gpu_f16: f32, max_gpu_f64: f32, max_cpu_f64: f32 } {
    if (owner_expect == .none) return error.NoActiveExecutors;
    if (tile_owner.len < total_tiles) return error.TileOwnerBufferTooSmall;
    var gpu_checked: u32 = 0;
    var cpu_checked: u32 = 0;
    var owner_cpu_count: u32 = 0;
    var max_gpu_f16: f32 = 0.0;
    var max_gpu_f64: f32 = 0.0;
    var max_cpu_f64: f32 = 0.0;

    var tid: u32 = 0;
    while (tid < total_tiles) : (tid += 1) {
        const is_cpu = tile_owner[tid] != 0;
        if (is_cpu) owner_cpu_count += 1;
        if (is_cpu and cpu_checked >= 4) continue;
        if (!is_cpu and gpu_checked >= 4) continue;

        const ty = tid / tiles_n;
        const tx = tid % tiles_n;
        const r0 = ty * tile_m;
        const c0 = tx * tile_n;
        const r_end = @min(r0 + tile_m, m);
        const c_end = @min(c0 + tile_n, n);
        const rs = [_]u32{ r0, (r0 + r_end - 1) / 2, r_end - 1 };
        const cs = [_]u32{ c0, @min(c0 + 1, c_end - 1), c_end - 1 };
        for (rs) |r| {
            for (cs) |col| {
                const e = try verifyOnePkF16Cell(a_f16, b_pk, c, n, k, r, col);
                if (is_cpu) {
                    if (e.err_f64 > max_cpu_f64) max_cpu_f64 = e.err_f64;
                } else {
                    if (e.err_f16 > max_gpu_f16) max_gpu_f16 = e.err_f16;
                    if (e.err_f64 > max_gpu_f64) max_gpu_f64 = e.err_f64;
                }
            }
        }
        if (is_cpu) cpu_checked += 1 else gpu_checked += 1;
    }

    if (owner_cpu_count != expected_cpu_tiles) {
        std.debug.print("ERROR: tile_owner count mismatch owner_cpu={d} expected_cpu={d}\n", .{ owner_cpu_count, expected_cpu_tiles });
        return error.TileOwnerCountMismatch;
    }
    if (owner_cpu_count + expected_gpu_tiles != total_tiles) {
        return error.TileAccountingMismatch;
    }
    if ((owner_expect == .both or owner_expect == .gpu_only) and gpu_checked == 0) {
        std.debug.print("ERROR: ownership verification saw 0 GPU tiles (expected {d})\n", .{expected_gpu_tiles});
        return error.MissingGpuTiles;
    }
    if ((owner_expect == .both or owner_expect == .cpu_only) and cpu_checked == 0) {
        std.debug.print("ERROR: ownership verification saw 0 CPU tiles (expected {d})\n", .{expected_cpu_tiles});
        return error.MissingCpuTiles;
    }
    if (max_gpu_f16 > tol_gpu_f16) {
        std.debug.print("ERROR: GPU tile parity mismatch max_gpu_f16={e:.3} > {e:.3}\n", .{ max_gpu_f16, tol_gpu_f16 });
        return error.GpuParityMismatch;
    }
    if (max_cpu_f64 > tol_cpu_f64) {
        std.debug.print("ERROR: CPU tile parity mismatch max_cpu_f64={e:.3} > {e:.3}\n", .{ max_cpu_f64, tol_cpu_f64 });
        return error.CpuParityMismatch;
    }
    return .{
        .gpu_checked = gpu_checked,
        .cpu_checked = cpu_checked,
        .max_gpu_f16 = max_gpu_f16,
        .max_gpu_f64 = max_gpu_f64,
        .max_cpu_f64 = max_cpu_f64,
    };
}

fn dispatchGemmF32(
    dev: *kfd.KfdDevice,
    kern: kfd.HsacoKernel,
    bm: u32,
    bn: u32,
    wg_threads: u32,
    a_va: u64,
    b_va: u64,
    c_va: u64,
    a_len: u32,
    b_len: u32,
    c_len: u32,
    m: u32,
    n: u32,
    k: u32,
) !void {
    const push: GemmF32Push = .{
        .a = .{ .addr = a_va, .elem_count = a_len },
        .b = .{ .addr = b_va, .elem_count = b_len },
        .c = .{ .addr = c_va, .elem_count = c_len },
        .m = m,
        .n = n,
        .k = k,
    };
    const gx = (n + bn - 1) / bn;
    const gy = (m + bm - 1) / bm;
    const sig = try dev.allocSignal();
    defer dev.releaseSignal(sig);
    try dev.enqueueScoped(
        kern,
        .{ gx * wg_threads, gy, 1 },
        .{ wg_threads, 1, 1 },
        std.mem.asBytes(&push),
        true,
        .system,
        .system,
        sig,
    );
    try dev.submitAndWaitTimeout(sig, 30_000_000_000);
}

fn dispatchWorkstealF32(
    io: std.Io,
    dev: *kfd.KfdDevice,
    kern: kfd.HsacoKernel,
    plan: sched.WorkstealLaunchPlan,
    a_va: u64,
    b_va: u64,
    c_va: u64,
    q_va: u64,
    a_slice: []const f32,
    b_slice: []const f32,
    c_slice: []f32,
    queue_slice: []u32,
    m: u32,
    n: u32,
    k: u32,
) !struct { us: f64, gpu_tiles: u32, cpu_tiles: u32, total_tiles: u32 } {
    const tiles_m = (m + 63) / 64;
    const tiles_n = (n + 63) / 64;
    const total_tiles = tiles_m * tiles_n;
    const push: WorkstealGemmPush = .{
        .a = .{ .addr = a_va, .elem_count = @intCast(a_slice.len) },
        .b = .{ .addr = b_va, .elem_count = @intCast(b_slice.len) },
        .c = .{ .addr = c_va, .elem_count = @intCast(c_slice.len) },
        .queue = .{ .addr = q_va, .elem_count = @intCast(queue_slice.len) },
        .m = m,
        .n = n,
        .k = k,
        .total_tiles = total_tiles,
        .tiles_n = tiles_n,
    };

    @atomicStore(u32, &queue_slice[0], 0, .seq_cst);
    @atomicStore(u32, &queue_slice[16], 0, .seq_cst);
    var ws_ctx: CpuWorkStealF32Ctx = .{
        .a = a_slice,
        .b = b_slice,
        .c = c_slice,
        .queue = queue_slice.ptr,
        .m = m,
        .n = n,
        .k = k,
        .total_tiles = total_tiles,
        .tiles_n = tiles_n,
        .plan = plan,
    };

    const sig = if (plan.gpu_workgroups > 0) try dev.allocSignal() else null;
    defer if (sig) |s| dev.releaseSignal(s);

    const t0 = nowNs(io);
    if (sig) |s| {
        try dev.enqueueScoped(
            kern,
            .{ plan.gpu_workgroups * 256, 1, 1 },
            .{ 256, 1, 1 },
            std.mem.asBytes(&push),
            true,
            .system,
            .system,
            s,
        );
        dev.ringDoorbell();
    }
    if (plan.cpu_threads > 0 and plan.cpu_policy != .disabled) {
        cpu_exec.parallelForRows(0, plan.cpu_threads, plan.cpu_threads, &ws_ctx, CpuWorkStealF32Ctx.run);
    }
    if (sig) |s| {
        try dev.submitAndWaitTimeout(s, 30_000_000_000);
    }
    const t1 = nowNs(io);

    const gpu_tiles = @atomicLoad(u32, &queue_slice[16], .acquire);
    const cpu_tiles = ws_ctx.cpu_tiles_claimed;
    if (gpu_tiles + cpu_tiles != total_tiles) {
        std.debug.print("ERROR: F32 tile accounting mismatch gpu={d} cpu={d} total={d}\n", .{ gpu_tiles, cpu_tiles, total_tiles });
        return error.TileAccountingMismatch;
    }
    return .{
        .us = @as(f64, @floatFromInt(t1 - t0)) / 1_000.0,
        .gpu_tiles = gpu_tiles,
        .cpu_tiles = cpu_tiles,
        .total_tiles = total_tiles,
    };
}

fn dispatchPkF16(
    dev: *kfd.KfdDevice,
    kern: kfd.HsacoKernel,
    bm: u32,
    bn: u32,
    a_va: u64,
    b_va: u64,
    c_va: u64,
    a_len: u32,
    b_len: u32,
    c_len: u32,
    m: u32,
    n: u32,
    k: u32,
) !void {
    const push: PkF16GemmPush = .{
        .a_f16 = .{ .addr = a_va, .elem_count = a_len },
        .b_pk = .{ .addr = b_va, .elem_count = b_len },
        .c = .{ .addr = c_va, .elem_count = c_len },
        .m = m,
        .n = n,
        .k = k,
    };
    const gx = (n + bn - 1) / bn;
    const gy = (m + bm - 1) / bm;
    const sig = try dev.allocSignal();
    defer dev.releaseSignal(sig);
    try dev.enqueueScoped(
        kern,
        .{ gx * 256, gy, 1 },
        .{ 256, 1, 1 },
        std.mem.asBytes(&push),
        true,
        .system,
        .system,
        sig,
    );
    try dev.submitAndWaitTimeout(sig, 30_000_000_000);
}

fn dispatchWorkstealPkF16(
    io: std.Io,
    dev: *kfd.KfdDevice,
    kern: kfd.HsacoKernel,
    bm: u32,
    bn: u32,
    plan: sched.WorkstealLaunchPlan,
    a_va: u64,
    b_va: u64,
    c_va: u64,
    q_va: u64,
    a_slice: []const u16,
    b_slice: []const u32,
    c_slice: []f32,
    queue_slice: []u32,
    tile_owner: ?[]u8,
    m: u32,
    n: u32,
    k: u32,
) !struct { us: f64, gpu_tiles: u32, cpu_tiles: u32, total_tiles: u32, tiles_n: u32 } {
    const tiles_m = (m + bm - 1) / bm;
    const tiles_n = (n + bn - 1) / bn;
    const total_tiles = tiles_m * tiles_n;
    const push: WorkstealPkF16Push = .{
        .a_f16 = .{ .addr = a_va, .elem_count = @intCast(a_slice.len) },
        .b_pk = .{ .addr = b_va, .elem_count = @intCast(b_slice.len) },
        .c = .{ .addr = c_va, .elem_count = @intCast(c_slice.len) },
        .queue = .{ .addr = q_va, .elem_count = @intCast(queue_slice.len) },
        .m = m,
        .n = n,
        .k = k,
        .total_tiles = total_tiles,
        .tiles_n = tiles_n,
    };

    if (tile_owner) |own| {
        if (own.len < total_tiles) return error.TileOwnerBufferTooSmall;
        @memset(own[0..total_tiles], 0);
    }
    @atomicStore(u32, &queue_slice[0], 0, .seq_cst);
    @atomicStore(u32, &queue_slice[16], 0, .seq_cst);
    var ws_ctx: CpuWorkStealPkF16Ctx = .{
        .a_f16 = a_slice,
        .b_pk = b_slice,
        .c = c_slice,
        .queue = queue_slice.ptr,
        .tile_owner = tile_owner,
        .m = m,
        .n = n,
        .k = k,
        .tile_m = bm,
        .tile_n = bn,
        .total_tiles = total_tiles,
        .tiles_n = tiles_n,
        .plan = plan,
    };

    const sig = if (plan.gpu_workgroups > 0) try dev.allocSignal() else null;
    defer if (sig) |s| dev.releaseSignal(s);

    const t0 = nowNs(io);
    if (sig) |s| {
        try dev.enqueueScoped(
            kern,
            .{ plan.gpu_workgroups * 256, 1, 1 },
            .{ 256, 1, 1 },
            std.mem.asBytes(&push),
            true,
            .system,
            .system,
            s,
        );
        dev.ringDoorbell();
    }
    if (plan.cpu_threads > 0 and plan.cpu_policy != .disabled) {
        cpu_exec.parallelForRows(0, plan.cpu_threads, plan.cpu_threads, &ws_ctx, CpuWorkStealPkF16Ctx.run);
    }
    if (sig) |s| {
        try dev.submitAndWaitTimeout(s, 30_000_000_000);
    }
    const t1 = nowNs(io);

    const gpu_tiles = @atomicLoad(u32, &queue_slice[16], .acquire);
    const cpu_tiles = ws_ctx.cpu_tiles_claimed;
    if (gpu_tiles + cpu_tiles != total_tiles) {
        std.debug.print("ERROR: PkF16 tile accounting mismatch gpu={d} cpu={d} total={d}\n", .{ gpu_tiles, cpu_tiles, total_tiles });
        return error.TileAccountingMismatch;
    }
    return .{
        .us = @as(f64, @floatFromInt(t1 - t0)) / 1_000.0,
        .gpu_tiles = gpu_tiles,
        .cpu_tiles = cpu_tiles,
        .total_tiles = total_tiles,
        .tiles_n = tiles_n,
    };
}

fn parseKernelDir(args: std.process.Args) ![]const u8 {
    var it = args.iterate();
    _ = it.next();
    while (it.next()) |arg| {
        if (std.mem.eql(u8, arg, "--kernel-dir")) {
            return it.next() orelse return error.MissingArg;
        }
    }
    return error.MissingRequiredArg;
}

pub fn main(init: std.process.Init) !void {
    const gpa = std.heap.page_allocator;
    const io = init.io;
    const kdir = parseKernelDir(init.minimal.args) catch {
        std.debug.print("usage: gpu_5700g_turbo_bench --kernel-dir <dir>\n", .{});
        return error.MissingRequiredArg;
    };

    // Pre-load all .hsaco files BEFORE KfdDevice.init() (strict KFD PASID hygiene).
    var pbuf: [512]u8 = undefined;
    const base_elf = try readFileAlloc(io, gpa, try std.fmt.bufPrint(&pbuf, "{s}/gemm_base_64x64_4x4.hsaco", .{kdir}));
    defer gpa.free(base_elf);
    const ws_elf = try readFileAlloc(io, gpa, try std.fmt.bufPrint(&pbuf, "{s}/hetero_worksteal_gemm.hsaco", .{kdir}));
    defer gpa.free(ws_elf);
    const t64_8x8_elf = try readFileAlloc(io, gpa, try std.fmt.bufPrint(&pbuf, "{s}/gemm_fp32_64x64_8x8.hsaco", .{kdir}));
    defer gpa.free(t64_8x8_elf);
    const t128_8x8_elf = try readFileAlloc(io, gpa, try std.fmt.bufPrint(&pbuf, "{s}/gemm_fp32_128x128_8x8.hsaco", .{kdir}));
    defer gpa.free(t128_8x8_elf);
    const pk64_elf = try readFileAlloc(io, gpa, try std.fmt.bufPrint(&pbuf, "{s}/hetero_gemm_pkf16.hsaco", .{kdir}));
    defer gpa.free(pk64_elf);
    const pk64x128_elf = try readFileAlloc(io, gpa, try std.fmt.bufPrint(&pbuf, "{s}/hetero_gemm_pkf16_64x128.hsaco", .{kdir}));
    defer gpa.free(pk64x128_elf);
    const pk128_elf = try readFileAlloc(io, gpa, try std.fmt.bufPrint(&pbuf, "{s}/hetero_gemm_pkf16_128x128.hsaco", .{kdir}));
    defer gpa.free(pk128_elf);
    const ws_pk64x128_elf = try readFileAlloc(io, gpa, try std.fmt.bufPrint(&pbuf, "{s}/hetero_worksteal_pkf16_64x128.hsaco", .{kdir}));
    defer gpa.free(ws_pk64x128_elf);
    const ws_pk128_elf = try readFileAlloc(io, gpa, try std.fmt.bufPrint(&pbuf, "{s}/hetero_worksteal_pkf16_128x128.hsaco", .{kdir}));
    defer gpa.free(ws_pk128_elf);

    // Pre-allocate page-aligned slabs BEFORE KfdDevice.init():
    // A_f16 <= 4096^2 * 2 = 32 MiB, B_pk <= 4096 * 2048 * 4 = 32 MiB, C_f32 <= 4096^2 * 4 = 64 MiB.
    const a_bytes: usize = 4096 * 4096 * 2;
    const b_bytes: usize = 4096 * 4096 * 2;
    const c_bytes: usize = 4096 * 4096 * 4;
    const a_pages = try mmapHostPages(a_bytes);
    defer munmapHostPages(a_pages);
    const b_pages = try mmapHostPages(b_bytes);
    defer munmapHostPages(b_pages);
    const c_pages = try mmapHostPages(c_bytes);
    defer munmapHostPages(c_pages);
    const queue_pages = try mmapHostPages(4096);
    defer munmapHostPages(queue_pages);
    const tile_owner = try gpa.alloc(u8, 4096);
    defer gpa.free(tile_owner);

    const a_f32: []f32 = @alignCast(std.mem.bytesAsSlice(f32, a_pages));
    const b_f32: []f32 = @alignCast(std.mem.bytesAsSlice(f32, b_pages));
    const c_f32: []f32 = @alignCast(std.mem.bytesAsSlice(f32, c_pages));
    const a_f16: []u16 = @alignCast(std.mem.bytesAsSlice(u16, a_pages));
    const b_pk: []u32 = @alignCast(std.mem.bytesAsSlice(u32, b_pages));
    const queue_u32: []u32 = @alignCast(std.mem.bytesAsSlice(u32, queue_pages));

    // Pre-warm persistent CPU worker pool BEFORE KfdDevice.init().
    const host_cpu_caps = cpu_exec.detectHostCpuCaps();
    const host_cpu_threads: u32 = host_cpu_caps.logical_threads;
    const host_phys_cores: u32 = host_cpu_caps.physical_cores;
    cpu_exec.warmThreadPool(host_cpu_threads);
    defer cpu_exec.shutdownThreadPool();

    std.debug.print("=== Ryzen 7 5700G Turbo Benchmark (Spike 1 + 3A + 3B-Turbo + Spike 4 1TF Chase) ===\n", .{});

    {
        var kfd_arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
        defer kfd_arena.deinit();
        var dev = try kfd.KfdDevice.init(kfd_arena.allocator());
        defer dev.deinit();
        const dev_caps = dev.deviceCaps();
        std.debug.print(
            "  Device caps: cu_count={d} subgroup={d} topology={s} host_threads={d} (phys={d})\n",
            .{ dev_caps.cu_count, dev_caps.subgroup_size, @tagName(dev_caps.memory_topology), host_cpu_threads, host_phys_cores },
        );

        var a_buf = try dev.registerUserPtrNonCoherent(a_pages);
        defer dev.freeBuffer(&a_buf);
        var b_buf = try dev.registerUserPtrNonCoherent(b_pages);
        defer dev.freeBuffer(&b_buf);
        // Coherent UMA output slab & atomic queue page so concurrent CPU+GPU tile writes
        // and cross-iteration reuse stay hardware cache-coherent on Zen 3 + Vega 8.
        var c_buf = try dev.registerUserPtr(c_pages);
        defer dev.freeBuffer(&c_buf);
        // Coherent UMA page for CPU lock xadd <-> GPU global_atomic_add glc slc.
        var q_buf = try dev.registerUserPtr(queue_pages);
        defer dev.freeBuffer(&q_buf);

        var base_mod = try dev.loadHsaco(base_elf);
        defer base_mod.deinit(&dev);
        const base_kern = try base_mod.getKernel("main");

        var ws_mod = try dev.loadHsaco(ws_elf);
        defer ws_mod.deinit(&dev);
        const ws_kern = try ws_mod.getKernel("main");

        var t64_mod = try dev.loadHsaco(t64_8x8_elf);
        defer t64_mod.deinit(&dev);
        const t64_kern = try t64_mod.getKernel("main");

        var t128_mod = try dev.loadHsaco(t128_8x8_elf);
        defer t128_mod.deinit(&dev);
        const t128_kern = try t128_mod.getKernel("main");

        var pk64_mod = try dev.loadHsaco(pk64_elf);
        defer pk64_mod.deinit(&dev);
        const pk64_kern = try pk64_mod.getKernel("main");

        var pk64x128_mod = try dev.loadHsaco(pk64x128_elf);
        defer pk64x128_mod.deinit(&dev);
        const pk64x128_kern = try pk64x128_mod.getKernel("main");

        var pk128_mod = try dev.loadHsaco(pk128_elf);
        defer pk128_mod.deinit(&dev);
        const pk128_kern = try pk128_mod.getKernel("main");

        var ws_pk64x128_mod = try dev.loadHsaco(ws_pk64x128_elf);
        defer ws_pk64x128_mod.deinit(&dev);
        const ws_pk64x128_kern = try ws_pk64x128_mod.getKernel("main");

        var ws_pk128_mod = try dev.loadHsaco(ws_pk128_elf);
        defer ws_pk128_mod.deinit(&dev);
        const ws_pk128_kern = try ws_pk128_mod.getKernel("main");

        // --- Spike 1: Coherent UMA Atomic Work-Stealing FP32 GEMM (with cpu_exec.gemmF32Tile) ---
        std.debug.print("\n--- Spike 1: Coherent UMA Atomic Work-Stealing FP32 GEMM (cpu_exec.gemmF32Tile) ---\n", .{});
        fillDeterministicF32(a_f32[0 .. 2048 * 3072], 0x9e37_79b9_7f4a_7c15);
        fillDeterministicF32(b_f32[0 .. 2048 * 3072], 0xd1b5_4a32_d192_ed03);
        kfd.flushCacheRange(@intFromPtr(a_pages.ptr), 2048 * 3072 * 4);
        kfd.flushCacheRange(@intFromPtr(b_pages.ptr), 2048 * 3072 * 4);

        for (spike1_shapes) |sh| {
            var samples: [16]f64 = undefined;
            const c_len: u32 = sh.m * sh.n;
            const a_len: u32 = sh.m * sh.k;
            const b_len: u32 = sh.k * sh.n;

            for (0..2) |_| {
                try dispatchGemmF32(&dev, base_kern, 64, 64, 256, a_buf.va_addr, b_buf.va_addr, c_buf.va_addr, a_len, b_len, c_len, sh.m, sh.n, sh.k);
            }
            for (0..sh.iters) |it| {
                const t0 = nowNs(io);
                try dispatchGemmF32(&dev, base_kern, 64, 64, 256, a_buf.va_addr, b_buf.va_addr, c_buf.va_addr, a_len, b_len, c_len, sh.m, sh.n, sh.k);
                const t1 = nowNs(io);
                samples[it] = @as(f64, @floatFromInt(t1 - t0)) / 1_000.0;
            }
            const gpu_gf = gemmGflops(sh.m, sh.n, sh.k, medianF64(samples[0..sh.iters]));

            const gpu_rows = ((sh.m * 60) / 100) & ~@as(u32, 63);
            const cpu_rows = sh.m - gpu_rows;
            for (0..sh.iters) |it| {
                const t0 = nowNs(io);
                const sig = try dev.allocSignal();
                defer dev.releaseSignal(sig);
                const push: GemmF32Push = .{
                    .a = .{ .addr = a_buf.va_addr, .elem_count = a_len },
                    .b = .{ .addr = b_buf.va_addr, .elem_count = b_len },
                    .c = .{ .addr = c_buf.va_addr, .elem_count = c_len },
                    .m = gpu_rows,
                    .n = sh.n,
                    .k = sh.k,
                };
                try dev.enqueueScoped(base_kern, .{ ((sh.n + 63) / 64) * 256, (gpu_rows + 63) / 64, 1 }, .{ 256, 1, 1 }, std.mem.asBytes(&push), true, .system, .system, sig);
                dev.ringDoorbell();
                cpu_exec.gemmF32Rows(a_f32[0..a_len], b_f32[0..b_len], c_f32[0..c_len], gpu_rows, cpu_rows, sh.n, sh.k, host_cpu_threads);
                try dev.submitAndWaitTimeout(sig, 30_000_000_000);
                const t1 = nowNs(io);
                samples[it] = @as(f64, @floatFromInt(t1 - t0)) / 1_000.0;
            }
            const static_gf = gemmGflops(sh.m, sh.n, sh.k, medianF64(samples[0..sh.iters]));

            const tiles_m_f32 = (sh.m + 63) / 64;
            const tiles_n_f32 = (sh.n + 63) / 64;
            const total_tiles_f32 = tiles_m_f32 * tiles_n_f32;
            const cpu_f32_gf_u32 = gflopsToU32(host_cpu_caps.effectivePeakGflopsF32());
            const gpu_f32_gf_u32 = gflopsToU32(gpu_gf);

            inline for ([_]u32{ 2, 4 }) |wgs_per_cu| {
                const plan = sched.planWorkstealLaunch(dev_caps, host_phys_cores, cpu_f32_gf_u32, gpu_f32_gf_u32, total_tiles_f32, wgs_per_cu);
                var last_gpu_t: u32 = 0;
                var last_cpu_t: u32 = 0;
                var total_t: u32 = 0;
                _ = try dispatchWorkstealF32(io, &dev, ws_kern, plan, a_buf.va_addr, b_buf.va_addr, c_buf.va_addr, q_buf.va_addr, a_f32[0..a_len], b_f32[0..b_len], c_f32[0..c_len], queue_u32, sh.m, sh.n, sh.k);
                for (0..sh.iters) |it| {
                    const r = try dispatchWorkstealF32(io, &dev, ws_kern, plan, a_buf.va_addr, b_buf.va_addr, c_buf.va_addr, q_buf.va_addr, a_f32[0..a_len], b_f32[0..b_len], c_f32[0..c_len], queue_u32, sh.m, sh.n, sh.k);
                    samples[it] = r.us;
                    last_gpu_t = r.gpu_tiles;
                    last_cpu_t = r.cpu_tiles;
                    total_t = r.total_tiles;
                }
                const ws_gf = gemmGflops(sh.m, sh.n, sh.k, medianF64(samples[0..sh.iters]));

                @memset(c_f32[0..c_len], std.math.nan(f32));
                kfd.flushCacheRange(@intFromPtr(c_pages.ptr), @as(usize, c_len) * 4);
                _ = try dispatchWorkstealF32(io, &dev, ws_kern, plan, a_buf.va_addr, b_buf.va_addr, c_buf.va_addr, q_buf.va_addr, a_f32[0..a_len], b_f32[0..b_len], c_f32[0..c_len], queue_u32, sh.m, sh.n, sh.k);
                const max_err = try verifySampledF32(a_f32[0..a_len], b_f32[0..b_len], c_f32[0..c_len], sh.m, sh.n, sh.k, 5e-3);
                std.debug.print(
                    "  {s:<14} W={d:>2} c={d:>2} tg={d:>2} | GPU={d:>7.1} | Stat60={d:>7.1} | WS={d:>7.1} GF/s ({d:.2}x GPU, {d:.2}x Stat) | tiles g={d:>4} c={d:>4}/{d:<4} | err={e:.2}\n",
                    .{ sh.label, plan.gpu_workgroups, plan.cpu_threads, plan.initial_tail_guard, gpu_gf, static_gf, ws_gf, ws_gf / gpu_gf, ws_gf / static_gf, last_gpu_t, last_cpu_t, total_t, max_err },
                );
            }
        }

        // --- Spike 3A: Vega 8 8x8 Register-Tiled FP32 GEMM ---
        std.debug.print("\n--- Spike 3A: Vega 8 8x8 Register-Tiled FP32 GEMM ---\n", .{});
        for (spike3a_shapes) |sh| {
            var samples: [16]f64 = undefined;
            const c_len: u32 = sh.m * sh.n;
            const a_len: u32 = sh.m * sh.k;
            const b_len: u32 = sh.k * sh.n;
            const variants = [_]struct { name: []const u8, kern: kfd.HsacoKernel, bm: u32, bn: u32, thr: u32 }{
                .{ .name = "64x64_4x4", .kern = base_kern, .bm = 64, .bn = 64, .thr = 256 },
                .{ .name = "64x64_8x8", .kern = t64_kern, .bm = 64, .bn = 64, .thr = 64 },
                .{ .name = "128x128_8x8", .kern = t128_kern, .bm = 128, .bn = 128, .thr = 256 },
            };
            var base_gf: f64 = 1.0;
            for (variants, 0..) |v, vi| {
                @memset(c_f32[0..c_len], std.math.nan(f32));
                kfd.flushCacheRange(@intFromPtr(c_pages.ptr), @as(usize, c_len) * 4);
                try dispatchGemmF32(&dev, v.kern, v.bm, v.bn, v.thr, a_buf.va_addr, b_buf.va_addr, c_buf.va_addr, a_len, b_len, c_len, sh.m, sh.n, sh.k);
                const max_err = try verifySampledF32(a_f32[0..a_len], b_f32[0..b_len], c_f32[0..c_len], sh.m, sh.n, sh.k, 5e-3);
                for (0..sh.iters) |it| {
                    const t0 = nowNs(io);
                    try dispatchGemmF32(&dev, v.kern, v.bm, v.bn, v.thr, a_buf.va_addr, b_buf.va_addr, c_buf.va_addr, a_len, b_len, c_len, sh.m, sh.n, sh.k);
                    const t1 = nowNs(io);
                    samples[it] = @as(f64, @floatFromInt(t1 - t0)) / 1_000.0;
                }
                const gf = gemmGflops(sh.m, sh.n, sh.k, medianF64(samples[0..sh.iters]));
                if (vi == 0) base_gf = gf;
                std.debug.print("  {s:<14} {s:<12} | {d:>7.1} GF/s ({d:.2}x base) | err={e:.2}\n", .{ sh.label, v.name, gf, gf / base_gf, max_err });
            }
        }

        // --- Prepare FP16 slabs for Spike 3B-Turbo and Spike 4 ---
        fillDeterministicF16Small(a_f16, 0x243f_6a88_85a3_08d3);
        fillDeterministicF16Small(@alignCast(std.mem.bytesAsSlice(u16, b_pages)), 0x1319_8a2e_0370_7344);
        kfd.flushCacheRange(@intFromPtr(a_pages.ptr), a_pages.len);
        kfd.flushCacheRange(@intFromPtr(b_pages.ptr), b_pages.len);

        // --- Spike 3B-Turbo: v_pk_fma_f16 Tile Shoot-Out ---
        std.debug.print("\n--- Spike 3B-Turbo: Vega 8 v_pk_fma_f16 Tile Shoot-Out (Batched LDS) ---\n", .{});
        const PkVariant = struct {
            name: []const u8,
            kern: kfd.HsacoKernel,
            ws_kern: ?kfd.HsacoKernel,
            bm: u32,
            bn: u32,
        };
        const pk_variants = [_]PkVariant{
            .{ .name = "64x64_8acc", .kern = pk64_kern, .ws_kern = null, .bm = 64, .bn = 64 },
            .{ .name = "64x128_16acc", .kern = pk64x128_kern, .ws_kern = ws_pk64x128_kern, .bm = 64, .bn = 128 },
            .{ .name = "128x128_32acc", .kern = pk128_kern, .ws_kern = ws_pk128_kern, .bm = 128, .bn = 128 },
        };
        var best_idx: usize = 1;
        var best_4k_gf: f64 = 0.0;

        for (spike3b_shapes) |sh| {
            var samples: [16]f64 = undefined;
            const a_len: u32 = sh.m * sh.k;
            const b_pk_len: u32 = sh.k * (sh.n >> 1);
            const c_len: u32 = sh.m * sh.n;

            for (pk_variants, 0..) |v, vi| {
                @memset(c_f32[0..c_len], std.math.nan(f32));
                kfd.flushCacheRange(@intFromPtr(c_pages.ptr), @as(usize, c_len) * 4);
                try dispatchPkF16(&dev, v.kern, v.bm, v.bn, a_buf.va_addr, b_buf.va_addr, c_buf.va_addr, a_len, b_pk_len, c_len, sh.m, sh.n, sh.k);
                const err = try verifySampledPkF16(a_f16[0..a_len], b_pk[0..b_pk_len], c_f32[0..c_len], sh.m, sh.n, sh.k, 1e-2);

                for (0..sh.iters) |it| {
                    const t0 = nowNs(io);
                    try dispatchPkF16(&dev, v.kern, v.bm, v.bn, a_buf.va_addr, b_buf.va_addr, c_buf.va_addr, a_len, b_pk_len, c_len, sh.m, sh.n, sh.k);
                    const t1 = nowNs(io);
                    samples[it] = @as(f64, @floatFromInt(t1 - t0)) / 1_000.0;
                }
                const gf = gemmGflops(sh.m, sh.n, sh.k, medianF64(samples[0..sh.iters]));
                if (sh.m == 4096 and v.ws_kern != null and gf > best_4k_gf) {
                    best_4k_gf = gf;
                    best_idx = vi;
                }
                std.debug.print(
                    "  {s:<14} {s:<14} | {d:>7.1} GF/s | f16_err={e:.2} f64_err={e:.2}\n",
                    .{ sh.label, v.name, gf, err.max_f16, err.max_f64 },
                );
            }
        }

        // --- Spike 4: 1 TFLOP/s APU Chase — Coherent UMA v_pk_fma_f16 + AVX2 Work-Stealing ---
        std.debug.print("\n--- Spike 4: 1 TFLOP/s APU Chase (GPU winner={s}) ---\n", .{pk_variants[best_idx].name});
        const win = pk_variants[best_idx];

        for (spike4_shapes) |sh| {
            var samples: [16]f64 = undefined;
            const a_len: u32 = sh.m * sh.k;
            const b_pk_len: u32 = sh.k * (sh.n >> 1);
            const c_len: u32 = sh.m * sh.n;

            // 1. GPU Solo (winning v_pk_fma_f16 tile)
            try dispatchPkF16(&dev, win.kern, win.bm, win.bn, a_buf.va_addr, b_buf.va_addr, c_buf.va_addr, a_len, b_pk_len, c_len, sh.m, sh.n, sh.k);
            for (0..sh.iters) |it| {
                const t0 = nowNs(io);
                try dispatchPkF16(&dev, win.kern, win.bm, win.bn, a_buf.va_addr, b_buf.va_addr, c_buf.va_addr, a_len, b_pk_len, c_len, sh.m, sh.n, sh.k);
                const t1 = nowNs(io);
                samples[it] = @as(f64, @floatFromInt(t1 - t0)) / 1_000.0;
            }
            const gpu_solo_gf = gemmGflops(sh.m, sh.n, sh.k, medianF64(samples[0..sh.iters]));

            // 2. CPU Solo (physical cores & logical SMT threads, packed-FP16 AVX2)
            const cpu_iters: usize = if (sh.m == 4096) 1 else 3;
            cpu_exec.gemmF16PkRows(a_f16[0..a_len], b_pk[0..b_pk_len], c_f32[0..c_len], 0, sh.m, sh.n, sh.k, host_phys_cores);
            for (0..cpu_iters) |it| {
                const t0 = nowNs(io);
                cpu_exec.gemmF16PkRows(a_f16[0..a_len], b_pk[0..b_pk_len], c_f32[0..c_len], 0, sh.m, sh.n, sh.k, host_phys_cores);
                const t1 = nowNs(io);
                samples[it] = @as(f64, @floatFromInt(t1 - t0)) / 1_000.0;
            }
            const cpu_phys_gf = gemmGflops(sh.m, sh.n, sh.k, medianF64(samples[0..cpu_iters]));
            cpu_exec.gemmF16PkRows(a_f16[0..a_len], b_pk[0..b_pk_len], c_f32[0..c_len], 0, sh.m, sh.n, sh.k, host_cpu_threads);
            for (0..cpu_iters) |it| {
                const t0 = nowNs(io);
                cpu_exec.gemmF16PkRows(a_f16[0..a_len], b_pk[0..b_pk_len], c_f32[0..c_len], 0, sh.m, sh.n, sh.k, host_cpu_threads);
                const t1 = nowNs(io);
                samples[it] = @as(f64, @floatFromInt(t1 - t0)) / 1_000.0;
            }
            const cpu_log_gf = gemmGflops(sh.m, sh.n, sh.k, medianF64(samples[0..cpu_iters]));
            const cpu_solo_gf = @max(cpu_phys_gf, cpu_log_gf);
            const cpu_best_t: u32 = if (cpu_phys_gf >= cpu_log_gf) host_phys_cores else host_cpu_threads;

            // 3. Static 75/25 Split (GPU top rows aligned to win.bm, CPU bottom rows)
            const gpu_rows_raw = ((sh.m * 75) / 100) & ~(win.bm - 1);
            const gpu_rows = if (gpu_rows_raw == 0) win.bm else gpu_rows_raw;
            const cpu_rows = sh.m - gpu_rows;
            for (0..sh.iters) |it| {
                const t0 = nowNs(io);
                const sig = try dev.allocSignal();
                defer dev.releaseSignal(sig);
                const push: PkF16GemmPush = .{
                    .a_f16 = .{ .addr = a_buf.va_addr, .elem_count = a_len },
                    .b_pk = .{ .addr = b_buf.va_addr, .elem_count = b_pk_len },
                    .c = .{ .addr = c_buf.va_addr, .elem_count = c_len },
                    .m = gpu_rows,
                    .n = sh.n,
                    .k = sh.k,
                };
                try dev.enqueueScoped(win.kern, .{ ((sh.n + win.bn - 1) / win.bn) * 256, (gpu_rows + win.bm - 1) / win.bm, 1 }, .{ 256, 1, 1 }, std.mem.asBytes(&push), true, .system, .system, sig);
                dev.ringDoorbell();
                if (cpu_rows > 0) {
                    cpu_exec.gemmF16PkRows(a_f16[0..a_len], b_pk[0..b_pk_len], c_f32[0..c_len], gpu_rows, cpu_rows, sh.n, sh.k, cpu_best_t);
                }
                try dev.submitAndWaitTimeout(sig, 30_000_000_000);
                const t1 = nowNs(io);
                samples[it] = @as(f64, @floatFromInt(t1 - t0)) / 1_000.0;
            }
            const static_gf = gemmGflops(sh.m, sh.n, sh.k, medianF64(samples[0..sh.iters]));

            std.debug.print(
                "  {s:<14} | GPU={d:>7.1} | CPU{d}={d:>6.1} | Stat75={d:>7.1} GF/s (add={d:.1})\n",
                .{ sh.label, gpu_solo_gf, cpu_best_t, cpu_solo_gf, static_gf, gpu_solo_gf + cpu_solo_gf },
            );

            // 4. Coherent UMA Work-Stealing planned via Core Zest `schedule.planWorkstealLaunch`.
            const WsVariant = struct { name: []const u8, kern: kfd.HsacoKernel, bm: u32, bn: u32 };
            const ws_variants = [_]WsVariant{
                .{ .name = "ws64x128", .kern = ws_pk64x128_kern, .bm = 64, .bn = 128 },
                .{ .name = "ws128x128", .kern = ws_pk128_kern, .bm = 128, .bn = 128 },
            };
            var best_ws_gf: f64 = -1.0;
            var best_ws_desc: struct { name: []const u8, w: u32, ct: u32, tg: u32, gt: u32, ctt: u32, tot: u32 } = .{
                .name = "none",
                .w = 0,
                .ct = 0,
                .tg = 0,
                .gt = 0,
                .ctt = 0,
                .tot = 0,
            };
            const cpu_gf_u32 = gflopsToU32(cpu_solo_gf);
            const gpu_gf_u32 = gflopsToU32(gpu_solo_gf);
            for (ws_variants) |wv| {
                const tiles_m = (sh.m + wv.bm - 1) / wv.bm;
                const tiles_n = (sh.n + wv.bn - 1) / wv.bn;
                const total_tiles = tiles_m * tiles_n;
                inline for ([_]u32{ 2, 3, 4 }) |wgs_per_cu| {
                    // Use physical cores (not SMT logical threads) so AVX2 workers avoid hyperthread contention
                    // and leave PPT thermal/power headroom for the co-running Vega 8 iGPU.
                    const plan = sched.planWorkstealLaunch(
                        dev_caps,
                        host_phys_cores,
                        cpu_gf_u32,
                        gpu_gf_u32,
                        total_tiles,
                        wgs_per_cu,
                    );
                    _ = try dispatchWorkstealPkF16(io, &dev, wv.kern, wv.bm, wv.bn, plan, a_buf.va_addr, b_buf.va_addr, c_buf.va_addr, q_buf.va_addr, a_f16[0..a_len], b_pk[0..b_pk_len], c_f32[0..c_len], queue_u32, null, sh.m, sh.n, sh.k);
                    var last_gt: u32 = 0;
                    var last_ct: u32 = 0;
                    var last_tot: u32 = 0;
                    for (0..sh.iters) |it| {
                        const r = try dispatchWorkstealPkF16(io, &dev, wv.kern, wv.bm, wv.bn, plan, a_buf.va_addr, b_buf.va_addr, c_buf.va_addr, q_buf.va_addr, a_f16[0..a_len], b_pk[0..b_pk_len], c_f32[0..c_len], queue_u32, null, sh.m, sh.n, sh.k);
                        samples[it] = r.us;
                        last_gt = r.gpu_tiles;
                        last_ct = r.cpu_tiles;
                        last_tot = r.total_tiles;
                    }
                    const gf = gemmGflops(sh.m, sh.n, sh.k, medianF64(samples[0..sh.iters]));
                    if (gf > best_ws_gf) {
                        best_ws_gf = gf;
                        best_ws_desc = .{
                            .name = wv.name,
                            .w = plan.gpu_workgroups,
                            .ct = plan.cpu_threads,
                            .tg = plan.initial_tail_guard,
                            .gt = last_gt,
                            .ctt = last_ct,
                            .tot = last_tot,
                        };
                    }
                    // Strict parity verification on representative planned configs (NaN-poisoned).
                    if (wgs_per_cu == 3) {
                        @memset(c_f32[0..c_len], std.math.nan(f32));
                        kfd.flushCacheRange(@intFromPtr(c_pages.ptr), @as(usize, c_len) * 4);
                        const vr = try dispatchWorkstealPkF16(io, &dev, wv.kern, wv.bm, wv.bn, plan, a_buf.va_addr, b_buf.va_addr, c_buf.va_addr, q_buf.va_addr, a_f16[0..a_len], b_pk[0..b_pk_len], c_f32[0..c_len], queue_u32, tile_owner, sh.m, sh.n, sh.k);
                        const v = try verifyWorkstealPkF16Ownership(a_f16[0..a_len], b_pk[0..b_pk_len], c_f32[0..c_len], tile_owner, sh.m, sh.n, sh.k, wv.bm, wv.bn, vr.total_tiles, vr.tiles_n, vr.gpu_tiles, vr.cpu_tiles, expectedOwnersFromPlan(plan), 5e-4, 1e-4);
                        std.debug.print(
                            "    {s:<10} W={d:>2} c={d:>2} tg={d:>2} | WS={d:>7.1} GF/s | g={d:>4} c={d:>4}/{d:<4} | vfy g({d}):{e:.2}/{e:.2} c({d}):{e:.2}\n",
                            .{ wv.name, plan.gpu_workgroups, plan.cpu_threads, plan.initial_tail_guard, gf, vr.gpu_tiles, vr.cpu_tiles, vr.total_tiles, v.gpu_checked, v.max_gpu_f16, v.max_gpu_f64, v.cpu_checked, v.max_cpu_f64 },
                        );
                    } else {
                        std.debug.print(
                            "    {s:<10} W={d:>2} c={d:>2} tg={d:>2} | WS={d:>7.1} GF/s | g={d:>4} c={d:>4}/{d:<4}\n",
                            .{ wv.name, plan.gpu_workgroups, plan.cpu_threads, plan.initial_tail_guard, gf, last_gt, last_ct, last_tot },
                        );
                    }
                }
            }
            std.debug.print(
                "    BEST: {s} W={d} c={d} tg={d} | {d:>7.1} GF/s ({d:.2}x GPU, {d:.2}x Stat75) | g={d} c={d}/{d}\n",
                .{ best_ws_desc.name, best_ws_desc.w, best_ws_desc.ct, best_ws_desc.tg, best_ws_gf, best_ws_gf / gpu_solo_gf, best_ws_gf / static_gf, best_ws_desc.gt, best_ws_desc.ctt, best_ws_desc.tot },
            );
        }
    }
}
