//! Unified Live Ryzen 7 5700G Turbo Benchmark:
//! - Spike 1: Coherent UMA `global_atomic_add` CPU+GPU Work-Stealing FP32 GEMM
//! - Spike 3A: Vega 8 `gfx90c` `8 x 8` Register-Tiled FP32 GEMM (`64x64x16` & `128x128x16`)
//! - Spike 3B: Vega 8 `gfx90c` Packed 2xFP16 `v_pk_fma_f16` GEMM (`C_f32 = A_f16 * B_f16_pk`)
//!
//! Strictly follows AMD `/dev/kfd` PASID hygiene:
//! - Pre-loads all `.hsaco` modules, allocates page-aligned host slabs, and warms the
//!   persistent CPU worker pool strictly BEFORE `KfdDevice.init()`.
//! - Registers the 64B atomic work-queue page with COHERENT `registerUserPtr` while keeping
//!   bulk matrix slabs (`A`, `B`, `C`, `A_f16`, `B_pk`) in fast `registerUserPtrNonCoherent`.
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

/// Push-constant root matching `hetero_gemm_pkf16.zest` (64 B).
const PkF16GemmPush = extern struct {
    a_f16: gk.ConstGlobalSlice(u16),
    b_pk: gk.ConstGlobalSlice(u32),
    c: gk.GlobalSlice(f32),
    m: u32,
    n: u32,
    k: u32,
    pad: u32 = 0,
};

comptime {
    std.debug.assert(@sizeOf(GemmF32Push) == 64);
    std.debug.assert(@sizeOf(WorkstealGemmPush) == 96);
    std.debug.assert(@sizeOf(PkF16GemmPush) == 64);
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
    .{ .label = "1536x2048x1024", .m = 1536, .n = 2048, .k = 1024, .iters = 5 },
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
        // Keep values small so long K-dimension FP16 accumulation stays well inside finite f16 range.
        const f: f16 = @floatCast(((u / 65535.0) - 0.5) * 0.125);
        v.* = @bitCast(f);
    }
}

/// Computes one `64 x 64` FP32 output tile on CPU using 8-wide `@Vector(8, f32)` FMA
/// with 4-row register blocking and zero heap allocations.
fn computeTileCpuAvx2(
    a: [*]const f32,
    b: [*]const f32,
    c: [*]f32,
    m: u32,
    n: u32,
    k: u32,
    tile_row: u32,
    tile_col: u32,
) void {
    const Vec = @Vector(8, f32);
    const r_end = @min(tile_row + 64, m);
    const c_end = @min(tile_col + 64, n);
    const nu: usize = n;
    const ku: usize = k;

    var r: usize = tile_row;
    while (r + 4 <= r_end) : (r += 4) {
        var col: usize = tile_col;
        while (col + 8 <= c_end) : (col += 8) {
            var acc0: Vec = @splat(0.0);
            var acc1: Vec = @splat(0.0);
            var acc2: Vec = @splat(0.0);
            var acc3: Vec = @splat(0.0);

            var kk: usize = 0;
            while (kk < ku) : (kk += 1) {
                const bv: Vec = b[kk * nu + col ..][0..8].*;
                acc0 = @mulAdd(Vec, @splat(a[(r + 0) * ku + kk]), bv, acc0);
                acc1 = @mulAdd(Vec, @splat(a[(r + 1) * ku + kk]), bv, acc1);
                acc2 = @mulAdd(Vec, @splat(a[(r + 2) * ku + kk]), bv, acc2);
                acc3 = @mulAdd(Vec, @splat(a[(r + 3) * ku + kk]), bv, acc3);
            }
            c[(r + 0) * nu + col ..][0..8].* = acc0;
            c[(r + 1) * nu + col ..][0..8].* = acc1;
            c[(r + 2) * nu + col ..][0..8].* = acc2;
            c[(r + 3) * nu + col ..][0..8].* = acc3;
        }
        while (col < c_end) : (col += 1) {
            var s0: f32 = 0.0;
            var s1: f32 = 0.0;
            var s2: f32 = 0.0;
            var s3: f32 = 0.0;
            var kk: usize = 0;
            while (kk < ku) : (kk += 1) {
                const bv = b[kk * nu + col];
                s0 = @mulAdd(f32, a[(r + 0) * ku + kk], bv, s0);
                s1 = @mulAdd(f32, a[(r + 1) * ku + kk], bv, s1);
                s2 = @mulAdd(f32, a[(r + 2) * ku + kk], bv, s2);
                s3 = @mulAdd(f32, a[(r + 3) * ku + kk], bv, s3);
            }
            c[(r + 0) * nu + col] = s0;
            c[(r + 1) * nu + col] = s1;
            c[(r + 2) * nu + col] = s2;
            c[(r + 3) * nu + col] = s3;
        }
    }
    while (r < r_end) : (r += 1) {
        var col: usize = tile_col;
        while (col < c_end) : (col += 1) {
            var s: f32 = 0.0;
            var kk: usize = 0;
            while (kk < ku) : (kk += 1) {
                s = @mulAdd(f32, a[r * ku + kk], b[kk * nu + col], s);
            }
            c[r * nu + col] = s;
        }
    }
}

const CpuWorkStealCtx = struct {
    a: [*]const f32,
    b: [*]const f32,
    c: [*]f32,
    queue: [*]u32,
    m: u32,
    n: u32,
    k: u32,
    total_tiles: u32,
    tiles_n: u32,
    cpu_tiles_claimed: u32 = 0,

    fn run(self: *CpuWorkStealCtx, _: u32, _: u32) void {
        var claimed: u32 = 0;
        while (true) {
            const tile_id = @atomicRmw(u32, &self.queue[0], .Add, 1, .acq_rel);
            if (tile_id >= self.total_tiles) break;
            claimed += 1;
            const tile_y = tile_id / self.tiles_n;
            const tile_x = tile_id % self.tiles_n;
            computeTileCpuAvx2(self.a, self.b, self.c, self.m, self.n, self.k, tile_y * 64, tile_x * 64);
        }
        if (claimed != 0) {
            _ = @atomicRmw(u32, &self.cpu_tiles_claimed, .Add, claimed, .monotonic);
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

fn verifySampledPkF16(
    a_f16: []const u16,
    b_pk: []const u32,
    c: []const f32,
    m: u32,
    n: u32,
    k: u32,
    tol: f32,
) !f32 {
    var max_err: f32 = 0.0;
    const n_pairs = n >> 1;
    const rows = [_]u32{ 0, m / 4, m / 2, (3 * m) / 4, m - 1 };
    const cols = [_]u32{ 0, 1, n / 3, n / 2, (2 * n) / 3, n - 1 };
    for (rows) |r| {
        for (cols) |col| {
            const pair_col = col >> 1;
            const hi = (col & 1) != 0;
            var acc_f16: f16 = 0.0;
            for (0..k) |kk| {
                const av: f16 = @bitCast(a_f16[@as(usize, r) * k + kk]);
                const bp = b_pk[kk * n_pairs + pair_col];
                const bv_bits: u16 = @truncate(if (hi) bp >> 16 else bp);
                const bv: f16 = @bitCast(bv_bits);
                acc_f16 = @floatCast(@mulAdd(f32, @floatCast(av), @floatCast(bv), @floatCast(acc_f16)));
            }
            const ref: f32 = @floatCast(acc_f16);
            const got = c[@as(usize, r) * n + col];
            if (!std.math.isFinite(got)) return error.NonFiniteOutput;
            const err = @abs(got - ref);
            if (err > max_err) max_err = err;
        }
    }
    if (max_err > tol) return error.ParityMismatch;
    return max_err;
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

fn dispatchWorksteal(
    io: std.Io,
    dev: *kfd.KfdDevice,
    kern: kfd.HsacoKernel,
    w_gpu: u32,
    cpu_threads: u32,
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
    var ws_ctx: CpuWorkStealCtx = .{
        .a = a_slice.ptr,
        .b = b_slice.ptr,
        .c = c_slice.ptr,
        .queue = queue_slice.ptr,
        .m = m,
        .n = n,
        .k = k,
        .total_tiles = total_tiles,
        .tiles_n = tiles_n,
    };

    const sig = try dev.allocSignal();
    defer dev.releaseSignal(sig);

    const t0 = nowNs(io);
    try dev.enqueueScoped(
        kern,
        .{ w_gpu * 256, 1, 1 },
        .{ 256, 1, 1 },
        std.mem.asBytes(&push),
        true,
        .system,
        .system,
        sig,
    );
    dev.ringDoorbell();
    if (cpu_threads > 0) {
        cpu_exec.parallelForRows(0, cpu_threads, cpu_threads, &ws_ctx, CpuWorkStealCtx.run);
    }
    try dev.submitAndWaitTimeout(sig, 30_000_000_000);
    const t1 = nowNs(io);

    const gpu_tiles = @atomicLoad(u32, &queue_slice[16], .acquire);
    const cpu_tiles = ws_ctx.cpu_tiles_claimed;
    if (gpu_tiles + cpu_tiles != total_tiles) {
        std.debug.print("ERROR: tile accounting mismatch gpu={d} cpu={d} total={d}\n", .{ gpu_tiles, cpu_tiles, total_tiles });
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
    const gx = (n + 63) / 64;
    const gy = (m + 63) / 64;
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
    const pkf16_elf = try readFileAlloc(io, gpa, try std.fmt.bufPrint(&pbuf, "{s}/hetero_gemm_pkf16.hsaco", .{kdir}));
    defer gpa.free(pkf16_elf);

    // Pre-allocate page-aligned slabs BEFORE KfdDevice.init() (covers up to 2048x2048 / 1024x3072).
    const max_elems: usize = 2048 * 3072;
    const a_pages = try mmapHostPages(max_elems * 4);
    defer munmapHostPages(a_pages);
    const b_pages = try mmapHostPages(max_elems * 4);
    defer munmapHostPages(b_pages);
    const c_pages = try mmapHostPages(max_elems * 4);
    defer munmapHostPages(c_pages);
    const queue_pages = try mmapHostPages(4096);
    defer munmapHostPages(queue_pages);

    const a_f32: []f32 = @alignCast(std.mem.bytesAsSlice(f32, a_pages));
    const b_f32: []f32 = @alignCast(std.mem.bytesAsSlice(f32, b_pages));
    const c_f32: []f32 = @alignCast(std.mem.bytesAsSlice(f32, c_pages));
    const a_f16: []u16 = @alignCast(std.mem.bytesAsSlice(u16, a_pages));
    const b_pk: []u32 = @alignCast(std.mem.bytesAsSlice(u32, b_pages));
    const queue_u32: []u32 = @alignCast(std.mem.bytesAsSlice(u32, queue_pages));

    // Pre-warm persistent CPU worker pool BEFORE KfdDevice.init().
    cpu_exec.warmThreadPool(16);
    defer cpu_exec.shutdownThreadPool();

    std.debug.print("=== Ryzen 7 5700G Turbo Benchmark (Spike 1 + Spike 3A + Spike 3B) ===\n", .{});

    {
        var kfd_arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
        defer kfd_arena.deinit();
        var dev = try kfd.KfdDevice.init(kfd_arena.allocator());
        defer dev.deinit();

        var a_buf = try dev.registerUserPtrNonCoherent(a_pages);
        defer dev.freeBuffer(&a_buf);
        var b_buf = try dev.registerUserPtrNonCoherent(b_pages);
        defer dev.freeBuffer(&b_buf);
        var c_buf = try dev.registerUserPtrNonCoherent(c_pages);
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

        var pk_mod = try dev.loadHsaco(pkf16_elf);
        defer pk_mod.deinit(&dev);
        const pk_kern = try pk_mod.getKernel("main");

        // --- Spike 1: Coherent UMA Atomic Work-Stealing GEMM ---
        std.debug.print("\n--- Spike 1: Coherent UMA Atomic Work-Stealing FP32 GEMM ---\n", .{});
        fillDeterministicF32(a_f32, 0x9e37_79b9_7f4a_7c15);
        fillDeterministicF32(b_f32, 0xd1b5_4a32_d192_ed03);
        kfd.flushCacheRange(@intFromPtr(a_pages.ptr), a_pages.len);
        kfd.flushCacheRange(@intFromPtr(b_pages.ptr), b_pages.len);

        for (spike1_shapes) |sh| {
            var samples: [16]f64 = undefined;
            const c_len: u32 = sh.m * sh.n;
            const a_len: u32 = sh.m * sh.k;
            const b_len: u32 = sh.k * sh.n;

            // GPU-only baseline.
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

            // Static 60% GPU / 40% CPU split (row-aligned to 64).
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
                cpu_exec.gemmF32Rows(a_f32, b_f32, c_f32, gpu_rows, cpu_rows, sh.n, sh.k, 8);
                try dev.submitAndWaitTimeout(sig, 30_000_000_000);
                const t1 = nowNs(io);
                samples[it] = @as(f64, @floatFromInt(t1 - t0)) / 1_000.0;
            }
            const static_gf = gemmGflops(sh.m, sh.n, sh.k, medianF64(samples[0..sh.iters]));

            // Dynamic Work-Stealing with W_gpu = 16 and W_gpu = 32 persistent workgroups + 8t CPU.
            inline for ([_]u32{ 16, 32 }) |w_gpu| {
                var last_gpu_t: u32 = 0;
                var last_cpu_t: u32 = 0;
                var total_t: u32 = 0;
                _ = try dispatchWorksteal(io, &dev, ws_kern, w_gpu, 8, a_buf.va_addr, b_buf.va_addr, c_buf.va_addr, q_buf.va_addr, a_f32[0..a_len], b_f32[0..b_len], c_f32[0..c_len], queue_u32, sh.m, sh.n, sh.k);
                for (0..sh.iters) |it| {
                    const r = try dispatchWorksteal(io, &dev, ws_kern, w_gpu, 8, a_buf.va_addr, b_buf.va_addr, c_buf.va_addr, q_buf.va_addr, a_f32[0..a_len], b_f32[0..b_len], c_f32[0..c_len], queue_u32, sh.m, sh.n, sh.k);
                    samples[it] = r.us;
                    last_gpu_t = r.gpu_tiles;
                    last_cpu_t = r.cpu_tiles;
                    total_t = r.total_tiles;
                }
                const ws_gf = gemmGflops(sh.m, sh.n, sh.k, medianF64(samples[0..sh.iters]));

                // NaN-poisoned parity check.
                @memset(c_f32[0..c_len], std.math.nan(f32));
                kfd.flushCacheRange(@intFromPtr(c_pages.ptr), @as(usize, c_len) * 4);
                _ = try dispatchWorksteal(io, &dev, ws_kern, w_gpu, 8, a_buf.va_addr, b_buf.va_addr, c_buf.va_addr, q_buf.va_addr, a_f32[0..a_len], b_f32[0..b_len], c_f32[0..c_len], queue_u32, sh.m, sh.n, sh.k);
                const max_err = try verifySampledF32(a_f32[0..a_len], b_f32[0..b_len], c_f32[0..c_len], sh.m, sh.n, sh.k, 5e-3);
                std.debug.print(
                    "  {s:<14} W={d:>2} | GPU={d:>7.1} | Stat60={d:>7.1} | WS={d:>7.1} GFLOP/s ({d:.2}x GPU, {d:.2}x Stat) | tiles gpu={d:>4} cpu={d:>4}/{d:<4} | max_err={e:.2}\n",
                    .{ sh.label, w_gpu, gpu_gf, static_gf, ws_gf, ws_gf / gpu_gf, ws_gf / static_gf, last_gpu_t, last_cpu_t, total_t, max_err },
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
                std.debug.print("  {s:<14} {s:<12} | {d:>7.1} GFLOP/s ({d:.2}x base) | max_err={e:.2}\n", .{ sh.label, v.name, gf, gf / base_gf, max_err });
            }
        }

        // --- Spike 3B: Vega 8 Packed 2xFP16 v_pk_fma_f16 GEMM ---
        std.debug.print("\n--- Spike 3B: Vega 8 Packed 2xFP16 v_pk_fma_f16 GEMM ---\n", .{});
        fillDeterministicF16Small(a_f16, 0x243f_6a88_85a3_08d3);
        fillDeterministicF16Small(@alignCast(std.mem.bytesAsSlice(u16, b_pages)), 0x1319_8a2e_0370_7344);
        kfd.flushCacheRange(@intFromPtr(a_pages.ptr), a_pages.len);
        kfd.flushCacheRange(@intFromPtr(b_pages.ptr), b_pages.len);

        for (spike3b_shapes) |sh| {
            var samples: [16]f64 = undefined;
            const a_len: u32 = sh.m * sh.k;
            const b_pk_len: u32 = sh.k * (sh.n >> 1);
            const c_len: u32 = sh.m * sh.n;

            @memset(c_f32[0..c_len], std.math.nan(f32));
            kfd.flushCacheRange(@intFromPtr(c_pages.ptr), @as(usize, c_len) * 4);
            try dispatchPkF16(&dev, pk_kern, a_buf.va_addr, b_buf.va_addr, c_buf.va_addr, a_len, b_pk_len, c_len, sh.m, sh.n, sh.k);
            const max_err = try verifySampledPkF16(a_f16[0..a_len], b_pk[0..b_pk_len], c_f32[0..c_len], sh.m, sh.n, sh.k, 1e-2);

            for (0..sh.iters) |it| {
                const t0 = nowNs(io);
                try dispatchPkF16(&dev, pk_kern, a_buf.va_addr, b_buf.va_addr, c_buf.va_addr, a_len, b_pk_len, c_len, sh.m, sh.n, sh.k);
                const t1 = nowNs(io);
                samples[it] = @as(f64, @floatFromInt(t1 - t0)) / 1_000.0;
            }
            const pk_gf = gemmGflops(sh.m, sh.n, sh.k, medianF64(samples[0..sh.iters]));
            std.debug.print("  {s:<14} v_pk_fma_f16 | {d:>7.1} GFLOP/s | max_err={e:.2}\n", .{ sh.label, pk_gf, max_err });
        }
    }
}
