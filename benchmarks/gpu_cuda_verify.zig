//! Standalone pure-Zest live NVIDIA GPU verifier & stress suite for ZestSSA PTX 7.8 kernels.
//!
//! Why: Proves end-to-end zero-LLVM, zero-CUDA-SDK, zero-`nvcc`, zero-Python execution of
//! Core Zest (`.zest` / `-fzest`) compute kernels on real NVIDIA hardware via dynamic
//! `dlopen("libcuda.so.1")` (`std.zest.gpu.cuda`).
//!
//! Suites executed:
//! - Base Parity (9 kernels): `saxpy`, `swiglu`, `rmsnorm` across `ReleaseFast`,
//!   `ReleaseSafe`, and `Debug`, including bounds-guard no-op and zero-row `eps=0.0` checks.
//! - Stress 1 (VRAM Bandwidth Soak): `saxpy` and `swiglu` at `n = 16_777_216` (64 MiB/buf,
//!   262,144 workgroups), element-wise parity across all 16M elements + 50-launch GB/s timing.
//! - Stress 2 (RMSNorm Large-Batch & Adversarial): `rows=1024, n=4096` (4.19M floats, GB/s)
//!   plus partial-warp / single-lane shapes (`n = 1, 31, 32, 33, 63, 65`) across all 3 opt
//!   modes, zero-row `eps=0.0`, and tiny-value (`1e-18`) stability checks.
//! - Stress 3 (2D Shared-Memory Tiled GEMM): `gemm_tiled` (`16x16` block, 2048 B shared
//!   memory, two `SharedBuf`s, two loop barriers) at odd edge-masked `131x127x195` across
//!   all 3 opt modes and `512x512x512` (268M FLOPs, GFLOP/s).
//! - Stress 4 (Contention Atomics & Integer/Bitwise ISA): `stress_int_atomic` (65,536
//!   threads contending on global `atomicAdd`/`atomicMax`/`atomicMin`/16-bin histogram plus
//!   signed/unsigned div/rem, dynamic shifts, `clz`/`ctz`/`popCount` 32/64-bit, `u64`/`i64`
//!   arithmetic, `select`, and `f32 <-> u32` `@bitCast`) verified bit-for-bit across all 3
//!   opt modes.
//!
//! Build (zero LLVM, zero `libcuda`/`libcudart` link dependency):
//!   zest build-exe -OReleaseFast -fno-llvm -lc --zig-lib-dir lib \
//!       -femit-bin=/home/phil/scratch/zest-work/gpu_cuda_verify benchmarks/gpu_cuda_verify.zig

const std = @import("std");
const linux = std.os.linux;
const cuda = std.zest.gpu.cuda;
const gk = std.zest.gpu.kernel;

const modes = [_][]const u8{ "ReleaseFast", "ReleaseSafe", "Debug" };

const SaxpyPush = extern struct {
    x: gk.ConstGlobalSlice(f32),
    y: gk.GlobalSlice(f32),
    a: f32,
    n: u32,
};

const SwiGluPush = extern struct {
    gate: gk.ConstGlobalSlice(f32),
    up: gk.ConstGlobalSlice(f32),
    out: gk.GlobalSlice(f32),
    n: u32,
    pad: u32 = 0,
};

const RmsNormPush = extern struct {
    x: gk.ConstGlobalSlice(f32),
    w: gk.ConstGlobalSlice(f32),
    out: gk.GlobalSlice(f32),
    n: u32,
    eps: f32,
};

const GemmPush = extern struct {
    a: gk.ConstGlobalSlice(f32),
    b: gk.ConstGlobalSlice(f32),
    c: gk.GlobalSlice(f32),
    m: u32,
    n: u32,
    k: u32,
    pad: u32 = 0,
};

const StressPush = extern struct {
    atomics: gk.GlobalSlice(u32),
    inputs: gk.ConstGlobalSlice(u32),
    out_bits: gk.GlobalSlice(u32),
    n: u32,
    pad: u32 = 0,
};

const embedded_ptx = struct {
    const saxpy = [3][:0]const u8{
        @embedFile("gpu_ptx/saxpy_ReleaseFast.ptx"),
        @embedFile("gpu_ptx/saxpy_ReleaseSafe.ptx"),
        @embedFile("gpu_ptx/saxpy_Debug.ptx"),
    };
    const swiglu = [3][:0]const u8{
        @embedFile("gpu_ptx/swiglu_ReleaseFast.ptx"),
        @embedFile("gpu_ptx/swiglu_ReleaseSafe.ptx"),
        @embedFile("gpu_ptx/swiglu_Debug.ptx"),
    };
    const rmsnorm = [3][:0]const u8{
        @embedFile("gpu_ptx/rmsnorm_ReleaseFast.ptx"),
        @embedFile("gpu_ptx/rmsnorm_ReleaseSafe.ptx"),
        @embedFile("gpu_ptx/rmsnorm_Debug.ptx"),
    };
    const gemm_tiled = [3][:0]const u8{
        @embedFile("gpu_ptx/gemm_tiled_ReleaseFast.ptx"),
        @embedFile("gpu_ptx/gemm_tiled_ReleaseSafe.ptx"),
        @embedFile("gpu_ptx/gemm_tiled_Debug.ptx"),
    };
    const stress_int_atomic = [3][:0]const u8{
        @embedFile("gpu_ptx/stress_int_atomic_ReleaseFast.ptx"),
        @embedFile("gpu_ptx/stress_int_atomic_ReleaseSafe.ptx"),
        @embedFile("gpu_ptx/stress_int_atomic_Debug.ptx"),
    };
};

const KernelKind = enum { saxpy, swiglu, rmsnorm, gemm_tiled, stress_int_atomic };

/// Deterministic SplitMix64 PRNG so CPU references and GPU inputs are reproducible.
const Rng = struct {
    state: u64,

    fn nextU64(self: *Rng) u64 {
        self.state +%= 0x9E37_79B9_7F4A_7C15;
        var z = self.state;
        z = (z ^ (z >> 30)) *% 0xBF58_476D_1CE4_E5B9;
        z = (z ^ (z >> 27)) *% 0x94D0_49BB_1331_11EB;
        return z ^ (z >> 31);
    }

    fn nextU32(self: *Rng) u32 {
        return @truncate(self.nextU64() >> 32);
    }

    fn nextF32Range(self: *Rng, lo: f32, hi: f32) f32 {
        const u: f32 = @floatFromInt(self.nextU32() >> 8);
        const unit = u / @as(f32, 16_777_216.0);
        return lo + (hi - lo) * unit;
    }
};

/// Returns monotonic wall-clock time in nanoseconds via Linux `clock_gettime`.
fn nowNs() u64 {
    var ts: linux.timespec = undefined;
    const rc = linux.clock_gettime(.MONOTONIC, &ts);
    if (linux.errno(rc) != .SUCCESS) return 0;
    const sec: u64 = @intCast(@max(ts.sec, 0));
    const nsec: u64 = @intCast(@max(ts.nsec, 0));
    return sec * 1_000_000_000 + nsec;
}

/// Computes `ceil(a / b)` without overflow for positive `b`.
fn divCeil(a: u32, b: u32) u32 {
    return (a - 1) / b + 1;
}

/// Reads a NUL-terminated PTX file from disk using raw Linux syscalls.
fn readPtxFileZ(allocator: std.mem.Allocator, path: [:0]const u8) ![:0]u8 {
    const fd_rc = linux.open(path.ptr, .{ .ACCMODE = .RDONLY, .CLOEXEC = true }, 0);
    if (linux.errno(fd_rc) != .SUCCESS) return error.FileNotFound;
    const fd: linux.fd_t = @intCast(fd_rc);
    defer _ = linux.close(fd);

    var buf: std.ArrayList(u8) = .empty;
    errdefer buf.deinit(allocator);
    var chunk: [16 * 1024]u8 = undefined;
    while (true) {
        const n_rc = linux.read(fd, &chunk, chunk.len);
        const err = linux.errno(n_rc);
        if (err == .INTR) continue;
        if (err != .SUCCESS) return error.ReadFailed;
        if (n_rc == 0) break;
        if (buf.items.len + n_rc > 16 * 1024 * 1024) return error.FileTooBig;
        try buf.appendSlice(allocator, chunk[0..n_rc]);
    }
    return buf.toOwnedSliceSentinel(allocator, 0);
}

/// Resolves PTX source from `--ptx-dir` override if set, or from embedded `@embedFile` bytes.
fn loadKernelPtx(
    allocator: std.mem.Allocator,
    ptx_dir: ?[]const u8,
    kind: KernelKind,
    mode_idx: usize,
) !struct { ptx: [:0]const u8, owned: ?[:0]u8 } {
    if (ptx_dir) |dir| {
        const kname = @tagName(kind);
        const path = try std.fmt.allocPrintSentinel(allocator, "{s}/{s}_{s}.ptx", .{ dir, kname, modes[mode_idx] }, 0);
        defer allocator.free(path);
        const owned = try readPtxFileZ(allocator, path);
        return .{ .ptx = owned, .owned = owned };
    }
    const ptx = switch (kind) {
        .saxpy => embedded_ptx.saxpy[mode_idx],
        .swiglu => embedded_ptx.swiglu[mode_idx],
        .rmsnorm => embedded_ptx.rmsnorm[mode_idx],
        .gemm_tiled => embedded_ptx.gemm_tiled[mode_idx],
        .stress_int_atomic => embedded_ptx.stress_int_atomic[mode_idx],
    };
    return .{ .ptx = ptx, .owned = null };
}

/// Loads a PTX module and resolves its `main` entry point, printing driver JIT log on failure.
fn loadModuleMain(
    allocator: std.mem.Allocator,
    dev: *cuda.CudaDevice,
    ptx_dir: ?[]const u8,
    kind: KernelKind,
    mode_idx: usize,
) !struct { mod: cuda.Module, func: cuda.Function } {
    const src = try loadKernelPtx(allocator, ptx_dir, kind, mode_idx);
    defer if (src.owned) |o| allocator.free(o);

    var mod = cuda.Module.loadPtx(dev, src.ptx) catch |err| {
        std.debug.print("FAIL loadPtx {s}_{s}: {s}\nJIT log:\n{s}\n", .{
            @tagName(kind),
            modes[mode_idx],
            @errorName(err),
            dev.jitErrorLog(),
        });
        return err;
    };
    errdefer mod.deinit();

    const func = try mod.getFunction("main");
    return .{ .mod = mod, .func = func };
}

/// Checks `|got - expected| <= atol + rtol * |expected|` matching `np.allclose` semantics.
fn approxEqual(got: f32, expected: f32, rtol: f64, atol: f64) bool {
    if (!std.math.isFinite(got)) return false;
    const diff = @abs(@as(f64, got) - @as(f64, expected));
    return diff <= atol + rtol * @abs(@as(f64, expected));
}

/// Reports a pass/fail line and updates aggregate counters.
fn recordCheck(passed: *u32, failed: *u32, ok: bool, comptime fmt: []const u8, args: anytype) void {
    if (ok) {
        passed.* += 1;
        std.debug.print("PASS  " ++ fmt ++ "\n", args);
    } else {
        failed.* += 1;
        std.debug.print("FAIL  " ++ fmt ++ "\n", args);
    }
}

/// Runs base parity checks for `saxpy`, `swiglu`, and `rmsnorm` across all 3 opt modes.
fn runBaseParitySuite(
    allocator: std.mem.Allocator,
    dev: *cuda.CudaDevice,
    ptx_dir: ?[]const u8,
    passed: *u32,
    failed: *u32,
) !void {
    std.debug.print("\n=== Base Parity Suite (9 zero-LLVM PTX kernels) ===\n", .{});
    var rng: Rng = .{ .state = 20261224 };

    // 1. SAXPY (n=4099 + bounds guard no-op)
    for (0..modes.len) |m| {
        var loaded = try loadModuleMain(allocator, dev, ptx_dir, .saxpy, m);
        defer loaded.mod.deinit();

        const n: u32 = 4099;
        const a: f32 = 2.75;
        const x = try allocator.alloc(f32, n);
        defer allocator.free(x);
        const y0 = try allocator.alloc(f32, n);
        defer allocator.free(y0);
        const got = try allocator.alloc(f32, n);
        defer allocator.free(got);
        for (0..n) |i| {
            x[i] = rng.nextF32Range(-2.0, 2.0);
            y0[i] = rng.nextF32Range(-2.0, 2.0);
        }

        var dx = try cuda.Buffer(f32).allocInit(dev, x);
        defer dx.deinit();
        var dy = try cuda.Buffer(f32).allocInit(dev, y0);
        defer dy.deinit();

        const pc = SaxpyPush{
            .x = gk.ConstGlobalSlice(f32).init(dx.devicePtr(), dx.len()),
            .y = gk.GlobalSlice(f32).init(dy.devicePtr(), dy.len()),
            .a = a,
            .n = n,
        };
        try loaded.func.launch(.{ divCeil(n, 64), 1, 1 }, .{ 64, 1, 1 }, std.mem.asBytes(&pc));
        try loaded.func.sync();
        try dy.download(got);

        var max_err: f64 = 0.0;
        var ok = true;
        for (0..n) |i| {
            const exp: f32 = a * x[i] + y0[i];
            const err = @abs(@as(f64, got[i]) - @as(f64, exp));
            if (err > max_err) max_err = err;
            if (!approxEqual(got[i], exp, 1e-6, 1e-6)) ok = false;
        }
        recordCheck(passed, failed, ok, "saxpy_{s:<11}  n={d:<6}  max_abs_err={e:.3}", .{ modes[m], n, max_err });

        // Bounds-guard test: y.len = n - 1 must leave y bit-for-bit untouched.
        var dy2 = try cuda.Buffer(f32).allocInit(dev, y0);
        defer dy2.deinit();
        const pc_bad = SaxpyPush{
            .x = gk.ConstGlobalSlice(f32).init(dx.devicePtr(), dx.len()),
            .y = gk.GlobalSlice(f32).init(dy2.devicePtr(), n - 1),
            .a = a,
            .n = n,
        };
        try loaded.func.launch(.{ divCeil(n, 64), 1, 1 }, .{ 64, 1, 1 }, std.mem.asBytes(&pc_bad));
        try loaded.func.sync();
        try dy2.download(got);
        const guard_ok = std.mem.eql(u8, std.mem.sliceAsBytes(got), std.mem.sliceAsBytes(y0));
        recordCheck(passed, failed, guard_ok, "saxpy_{s:<11}  bounds-guard no-op", .{modes[m]});
    }

    // 2. SwiGLU (n=4099)
    for (0..modes.len) |m| {
        var loaded = try loadModuleMain(allocator, dev, ptx_dir, .swiglu, m);
        defer loaded.mod.deinit();

        const n: u32 = 4099;
        const gate = try allocator.alloc(f32, n);
        defer allocator.free(gate);
        const up = try allocator.alloc(f32, n);
        defer allocator.free(up);
        const out0 = try allocator.alloc(f32, n);
        defer allocator.free(out0);
        const got = try allocator.alloc(f32, n);
        defer allocator.free(got);
        for (0..n) |i| {
            gate[i] = rng.nextF32Range(-6.0, 6.0);
            up[i] = rng.nextF32Range(-2.0, 2.0);
            out0[i] = -999.0;
        }

        var dg = try cuda.Buffer(f32).allocInit(dev, gate);
        defer dg.deinit();
        var du = try cuda.Buffer(f32).allocInit(dev, up);
        defer du.deinit();
        var dout = try cuda.Buffer(f32).allocInit(dev, out0);
        defer dout.deinit();

        const pc = SwiGluPush{
            .gate = gk.ConstGlobalSlice(f32).init(dg.devicePtr(), dg.len()),
            .up = gk.ConstGlobalSlice(f32).init(du.devicePtr(), du.len()),
            .out = gk.GlobalSlice(f32).init(dout.devicePtr(), dout.len()),
            .n = n,
        };
        try loaded.func.launch(.{ divCeil(n, 64), 1, 1 }, .{ 64, 1, 1 }, std.mem.asBytes(&pc));
        try loaded.func.sync();
        try dout.download(got);

        var max_err: f64 = 0.0;
        var ok = true;
        for (0..n) |i| {
            const g64: f64 = gate[i];
            const exp: f32 = @floatCast((g64 / (1.0 + @exp(-g64))) * @as(f64, up[i]));
            const err = @abs(@as(f64, got[i]) - @as(f64, exp));
            if (err > max_err) max_err = err;
            if (!approxEqual(got[i], exp, 1e-5, 1e-5)) ok = false;
        }
        recordCheck(passed, failed, ok, "swiglu_{s:<10}  n={d:<6}  max_abs_err={e:.3}", .{ modes[m], n, max_err });
    }

    // 3. RMSNorm (rows=17, n=1027 + row 5 zero + zero-row eps=0.0)
    for (0..modes.len) |m| {
        var loaded = try loadModuleMain(allocator, dev, ptx_dir, .rmsnorm, m);
        defer loaded.mod.deinit();

        const rows: u32 = 17;
        const n: u32 = 1027;
        const total = @as(usize, rows) * @as(usize, n);
        const eps: f32 = 1e-5;
        const x = try allocator.alloc(f32, total);
        defer allocator.free(x);
        const w = try allocator.alloc(f32, n);
        defer allocator.free(w);
        const out0 = try allocator.alloc(f32, total);
        defer allocator.free(out0);
        const got = try allocator.alloc(f32, total);
        defer allocator.free(got);
        for (0..total) |i| {
            x[i] = rng.nextF32Range(-2.0, 2.0);
            out0[i] = -999.0;
        }
        @memset(x[5 * n .. 6 * n], 0.0);
        for (0..n) |i| w[i] = rng.nextF32Range(0.5, 1.5);

        var dx = try cuda.Buffer(f32).allocInit(dev, x);
        defer dx.deinit();
        var dw = try cuda.Buffer(f32).allocInit(dev, w);
        defer dw.deinit();
        var dout = try cuda.Buffer(f32).allocInit(dev, out0);
        defer dout.deinit();

        const pc = RmsNormPush{
            .x = gk.ConstGlobalSlice(f32).init(dx.devicePtr(), dx.len()),
            .w = gk.ConstGlobalSlice(f32).init(dw.devicePtr(), dw.len()),
            .out = gk.GlobalSlice(f32).init(dout.devicePtr(), dout.len()),
            .n = n,
            .eps = eps,
        };
        try loaded.func.launch(.{ rows, 1, 1 }, .{ 64, 1, 1 }, std.mem.asBytes(&pc));
        try loaded.func.sync();
        try dout.download(got);

        var max_err: f64 = 0.0;
        var ok = true;
        for (0..rows) |r| {
            var ss: f64 = 0.0;
            for (0..n) |c| {
                const v: f64 = x[r * n + c];
                ss += v * v;
            }
            const inv_rms = 1.0 / @sqrt(ss / @as(f64, n) + @as(f64, eps));
            for (0..n) |c| {
                const idx = r * n + c;
                const exp: f32 = @floatCast(@as(f64, x[idx]) * inv_rms * @as(f64, w[c]));
                const err = @abs(@as(f64, got[idx]) - @as(f64, exp));
                if (err > max_err) max_err = err;
                if (!approxEqual(got[idx], exp, 1e-5, 1e-5)) ok = false;
            }
        }
        recordCheck(passed, failed, ok, "rmsnorm_{s:<9}  {d}x{d:<4}  max_abs_err={e:.3}", .{ modes[m], rows, n, max_err });

        // Edge case: all-zero row with eps=0.0 must emit exact 0.0 (no NaN).
        const nz: u32 = 131;
        var xz: [nz]f32 = @splat(0.0);
        var wz: [nz]f32 = @splat(1.0);
        var oz: [nz]f32 = @splat(-999.0);
        var dxz = try cuda.Buffer(f32).allocInit(dev, &xz);
        defer dxz.deinit();
        var dwz = try cuda.Buffer(f32).allocInit(dev, &wz);
        defer dwz.deinit();
        var doz = try cuda.Buffer(f32).allocInit(dev, &oz);
        defer doz.deinit();
        const pc_z = RmsNormPush{
            .x = gk.ConstGlobalSlice(f32).init(dxz.devicePtr(), dxz.len()),
            .w = gk.ConstGlobalSlice(f32).init(dwz.devicePtr(), dwz.len()),
            .out = gk.GlobalSlice(f32).init(doz.devicePtr(), doz.len()),
            .n = nz,
            .eps = 0.0,
        };
        try loaded.func.launch(.{ 1, 1, 1 }, .{ 64, 1, 1 }, std.mem.asBytes(&pc_z));
        try loaded.func.sync();
        try doz.download(&oz);
        var zero_ok = true;
        for (oz) |val| {
            if (val != 0.0 or std.math.isNan(val)) zero_ok = false;
        }
        recordCheck(passed, failed, zero_ok, "rmsnorm_{s:<9}  zero-row eps=0.0 -> exact 0.0", .{modes[m]});
    }
}

/// Stress 1: Large-grid VRAM bandwidth soak (`saxpy` & `swiglu` at 16M f32 = 64 MiB/buf).
fn runBandwidthSoakSuite(
    allocator: std.mem.Allocator,
    dev: *cuda.CudaDevice,
    ptx_dir: ?[]const u8,
    passed: *u32,
    failed: *u32,
) !void {
    std.debug.print("\n=== Stress 1: Large-Grid VRAM Bandwidth Soak (16M f32 = 64 MiB/buf) ===\n", .{});
    const n: u32 = 16_777_216;
    const grid_x = divCeil(n, 64); // 262,144 workgroups
    const iters: usize = 50;
    const warmup: usize = 5;
    const bytes_per_launch: f64 = @as(f64, n) * 4.0 * 3.0; // 201,326,592 B (read+read+write)

    const a_buf = try allocator.alloc(f32, n);
    defer allocator.free(a_buf);
    const b_buf = try allocator.alloc(f32, n);
    defer allocator.free(b_buf);
    const out_buf = try allocator.alloc(f32, n);
    defer allocator.free(out_buf);

    var rng: Rng = .{ .state = 0x5A17_C0DE_1600_0001 };
    for (0..n) |i| {
        a_buf[i] = rng.nextF32Range(-4.0, 4.0);
        b_buf[i] = rng.nextF32Range(-2.0, 2.0);
    }

    var d_a = try cuda.Buffer(f32).allocInit(dev, a_buf);
    defer d_a.deinit();
    var d_b = try cuda.Buffer(f32).allocInit(dev, b_buf);
    defer d_b.deinit();

    // SAXPY 16M parity + 50-launch GB/s soak
    {
        var loaded = try loadModuleMain(allocator, dev, ptx_dir, .saxpy, 0);
        defer loaded.mod.deinit();
        const alpha: f32 = 1.25;
        const pc = SaxpyPush{
            .x = gk.ConstGlobalSlice(f32).init(d_a.devicePtr(), d_a.len()),
            .y = gk.GlobalSlice(f32).init(d_b.devicePtr(), d_b.len()),
            .a = alpha,
            .n = n,
        };
        try loaded.func.launch(.{ grid_x, 1, 1 }, .{ 64, 1, 1 }, std.mem.asBytes(&pc));
        try loaded.func.sync();
        try d_b.download(out_buf);

        var max_err: f64 = 0.0;
        var ok = true;
        for (0..n) |i| {
            const exp: f32 = alpha * a_buf[i] + b_buf[i];
            const err = @abs(@as(f64, out_buf[i]) - @as(f64, exp));
            if (err > max_err) max_err = err;
            if (!approxEqual(out_buf[i], exp, 1e-6, 1e-6)) ok = false;
        }
        recordCheck(passed, failed, ok, "saxpy_16M_parity   n={d} wg={d} max_abs_err={e:.3}", .{ n, grid_x, max_err });

        for (0..warmup) |_| {
            try loaded.func.launch(.{ grid_x, 1, 1 }, .{ 64, 1, 1 }, std.mem.asBytes(&pc));
        }
        try loaded.func.sync();
        const t0 = nowNs();
        for (0..iters) |_| {
            try loaded.func.launch(.{ grid_x, 1, 1 }, .{ 64, 1, 1 }, std.mem.asBytes(&pc));
        }
        try loaded.func.sync();
        const elapsed_s = @as(f64, @floatFromInt(nowNs() - t0)) / 1e9;
        const gbps = (bytes_per_launch * @as(f64, iters)) / elapsed_s / 1e9;
        std.debug.print("PERF  saxpy_16M_soak     {d} launches in {d:.3} ms  ({d:.1} GB/s effective)\n", .{ iters, elapsed_s * 1e3, gbps });
    }

    // SwiGLU 16M parity + 50-launch GB/s soak
    {
        var loaded = try loadModuleMain(allocator, dev, ptx_dir, .swiglu, 0);
        defer loaded.mod.deinit();
        // Restore d_b after saxpy_16M_soak mutated it in place 56x, and poison d_out.
        try d_b.upload(b_buf);
        @memset(out_buf, -999.0);
        var d_out = try cuda.Buffer(f32).allocInit(dev, out_buf);
        defer d_out.deinit();
        const pc = SwiGluPush{
            .gate = gk.ConstGlobalSlice(f32).init(d_a.devicePtr(), d_a.len()),
            .up = gk.ConstGlobalSlice(f32).init(d_b.devicePtr(), d_b.len()),
            .out = gk.GlobalSlice(f32).init(d_out.devicePtr(), d_out.len()),
            .n = n,
        };
        try loaded.func.launch(.{ grid_x, 1, 1 }, .{ 64, 1, 1 }, std.mem.asBytes(&pc));
        try loaded.func.sync();
        try d_out.download(out_buf);

        var max_err: f64 = 0.0;
        var ok = true;
        for (0..n) |i| {
            const g64: f64 = a_buf[i];
            const exp: f32 = @floatCast((g64 / (1.0 + @exp(-g64))) * @as(f64, b_buf[i]));
            const err = @abs(@as(f64, out_buf[i]) - @as(f64, exp));
            if (err > max_err) max_err = err;
            if (!approxEqual(out_buf[i], exp, 1e-5, 1e-5)) ok = false;
        }
        recordCheck(passed, failed, ok, "swiglu_16M_parity  n={d} wg={d} max_abs_err={e:.3}", .{ n, grid_x, max_err });

        for (0..warmup) |_| {
            try loaded.func.launch(.{ grid_x, 1, 1 }, .{ 64, 1, 1 }, std.mem.asBytes(&pc));
        }
        try loaded.func.sync();
        const t0 = nowNs();
        for (0..iters) |_| {
            try loaded.func.launch(.{ grid_x, 1, 1 }, .{ 64, 1, 1 }, std.mem.asBytes(&pc));
        }
        try loaded.func.sync();
        const elapsed_s = @as(f64, @floatFromInt(nowNs() - t0)) / 1e9;
        const gbps = (bytes_per_launch * @as(f64, iters)) / elapsed_s / 1e9;
        std.debug.print("PERF  swiglu_16M_soak    {d} launches in {d:.3} ms  ({d:.1} GB/s effective)\n", .{ iters, elapsed_s * 1e3, gbps });
    }
}

/// Stress 2: Large-batch `rmsnorm` (1024x4096) + adversarial partial-warp shapes & tiny values.
fn runRmsNormStressSuite(
    allocator: std.mem.Allocator,
    dev: *cuda.CudaDevice,
    ptx_dir: ?[]const u8,
    passed: *u32,
    failed: *u32,
) !void {
    std.debug.print("\n=== Stress 2: RMSNorm Large-Batch & Adversarial Partial-Warp Shapes ===\n", .{});
    var rng: Rng = .{ .state = 0xB00B_1E55_4096_1024 };

    // 2a. Large batch rows=1024, n=4096 (ReleaseFast) + throughput
    {
        var loaded = try loadModuleMain(allocator, dev, ptx_dir, .rmsnorm, 0);
        defer loaded.mod.deinit();

        const rows: u32 = 1024;
        const n: u32 = 4096;
        const total = @as(usize, rows) * @as(usize, n);
        const eps: f32 = 1e-5;
        const x = try allocator.alloc(f32, total);
        defer allocator.free(x);
        const w = try allocator.alloc(f32, n);
        defer allocator.free(w);
        const got = try allocator.alloc(f32, total);
        defer allocator.free(got);

        for (0..total) |i| x[i] = rng.nextF32Range(-3.0, 3.0);
        for (0..n) |i| w[i] = rng.nextF32Range(0.5, 1.5);

        var dx = try cuda.Buffer(f32).allocInit(dev, x);
        defer dx.deinit();
        var dw = try cuda.Buffer(f32).allocInit(dev, w);
        defer dw.deinit();
        var dout = try cuda.Buffer(f32).alloc(dev, total);
        defer dout.deinit();

        const pc = RmsNormPush{
            .x = gk.ConstGlobalSlice(f32).init(dx.devicePtr(), dx.len()),
            .w = gk.ConstGlobalSlice(f32).init(dw.devicePtr(), dw.len()),
            .out = gk.GlobalSlice(f32).init(dout.devicePtr(), dout.len()),
            .n = n,
            .eps = eps,
        };
        try loaded.func.launch(.{ rows, 1, 1 }, .{ 64, 1, 1 }, std.mem.asBytes(&pc));
        try loaded.func.sync();
        try dout.download(got);

        var max_err: f64 = 0.0;
        var ok = true;
        for (0..rows) |r| {
            var ss: f64 = 0.0;
            for (0..n) |c| {
                const v: f64 = x[r * n + c];
                ss += v * v;
            }
            const inv_rms = 1.0 / @sqrt(ss / @as(f64, n) + @as(f64, eps));
            for (0..n) |c| {
                const idx = r * n + c;
                const exp: f32 = @floatCast(@as(f64, x[idx]) * inv_rms * @as(f64, w[c]));
                const err = @abs(@as(f64, got[idx]) - @as(f64, exp));
                if (err > max_err) max_err = err;
                if (!approxEqual(got[idx], exp, 1e-5, 1e-5)) ok = false;
            }
        }
        recordCheck(passed, failed, ok, "rmsnorm_1024x4096  max_abs_err={e:.3}", .{max_err});

        const warmup: usize = 5;
        const iters: usize = 50;
        for (0..warmup) |_| {
            try loaded.func.launch(.{ rows, 1, 1 }, .{ 64, 1, 1 }, std.mem.asBytes(&pc));
        }
        try loaded.func.sync();
        const t0 = nowNs();
        for (0..iters) |_| {
            try loaded.func.launch(.{ rows, 1, 1 }, .{ 64, 1, 1 }, std.mem.asBytes(&pc));
        }
        try loaded.func.sync();
        const elapsed_s = @as(f64, @floatFromInt(nowNs() - t0)) / 1e9;
        // Standard DRAM footprint: read x + write out (plus tiny broadcast w).
        const bytes_per_launch = @as(f64, total) * 4.0 * 2.0 + @as(f64, n) * 4.0;
        const gbps = (bytes_per_launch * @as(f64, iters)) / elapsed_s / 1e9;
        std.debug.print("PERF  rmsnorm_1024x4096  {d} launches in {d:.3} ms  ({d:.1} GB/s effective)\n", .{ iters, elapsed_s * 1e3, gbps });
    }

    // 2b. Adversarial partial-warp / single-lane shapes + zero row + tiny 1e-18 values
    const shapes = [_]u32{ 1, 31, 32, 33, 63, 65 };
    for (0..modes.len) |m| {
        var loaded = try loadModuleMain(allocator, dev, ptx_dir, .rmsnorm, m);
        defer loaded.mod.deinit();

        var all_ok = true;
        var worst_err: f64 = 0.0;
        for (shapes) |n| {
            const rows: u32 = 3; // row 0: normal, row 1: all-zero, row 2: tiny 1e-18
            const total = @as(usize, rows) * @as(usize, n);
            var x_buf: [3 * 65]f32 = undefined;
            var w_buf: [65]f32 = undefined;
            var o_buf: [3 * 65]f32 = undefined;
            for (0..n) |c| {
                x_buf[c] = rng.nextF32Range(-3.0, 3.0);
                x_buf[n + c] = 0.0;
                x_buf[2 * n + c] = 1e-18 * rng.nextF32Range(0.5, 2.0);
                w_buf[c] = rng.nextF32Range(0.5, 1.5);
            }
            @memset(o_buf[0..total], -777.0);

            var dx = try cuda.Buffer(f32).allocInit(dev, x_buf[0..total]);
            defer dx.deinit();
            var dw = try cuda.Buffer(f32).allocInit(dev, w_buf[0..n]);
            defer dw.deinit();
            var dout = try cuda.Buffer(f32).allocInit(dev, o_buf[0..total]);
            defer dout.deinit();

            const pc = RmsNormPush{
                .x = gk.ConstGlobalSlice(f32).init(dx.devicePtr(), dx.len()),
                .w = gk.ConstGlobalSlice(f32).init(dw.devicePtr(), dw.len()),
                .out = gk.GlobalSlice(f32).init(dout.devicePtr(), dout.len()),
                .n = n,
                .eps = 0.0,
            };
            try loaded.func.launch(.{ rows, 1, 1 }, .{ 64, 1, 1 }, std.mem.asBytes(&pc));
            try loaded.func.sync();
            try dout.download(o_buf[0..total]);

            for (0..rows) |r| {
                // Row 2 has v^2 ~ 1e-36, near f32 denormal/underflow; check no NaN/Inf and exact zero on row 1.
                if (r == 1) {
                    for (0..n) |c| {
                        if (o_buf[r * n + c] != 0.0 or std.math.isNan(o_buf[r * n + c])) all_ok = false;
                    }
                } else if (r == 2) {
                    for (0..n) |c| {
                        const v = o_buf[r * n + c];
                        if (!std.math.isFinite(v)) all_ok = false;
                    }
                } else {
                    var ss: f64 = 0.0;
                    for (0..n) |c| {
                        const v: f64 = x_buf[r * n + c];
                        ss += v * v;
                    }
                    const inv_rms = if (ss > 0.0) 1.0 / @sqrt(ss / @as(f64, n)) else 0.0;
                    for (0..n) |c| {
                        const idx = r * n + c;
                        const exp: f32 = @floatCast(@as(f64, x_buf[idx]) * inv_rms * @as(f64, w_buf[c]));
                        const err = @abs(@as(f64, o_buf[idx]) - @as(f64, exp));
                        if (err > worst_err) worst_err = err;
                        if (!approxEqual(o_buf[idx], exp, 1e-5, 1e-5)) all_ok = false;
                    }
                }
            }
        }
        recordCheck(passed, failed, all_ok, "rmsnorm_adv_{s:<11} n in {{1,31,32,33,63,65}}+zero+1e-18 worst_err={e:.3}", .{ modes[m], worst_err });
    }
}

/// CPU `f64`-accumulated GEMM reference `C[m,n] = A[m,k] * B[k,n]`.
fn gemmRefCheck(
    a: []const f32,
    b: []const f32,
    got: []const f32,
    m: u32,
    n: u32,
    k: u32,
    tol: f64,
) struct { ok: bool, max_err: f64 } {
    var max_err: f64 = 0.0;
    var ok = true;
    for (0..m) |r| {
        for (0..n) |c| {
            var acc: f64 = 0.0;
            for (0..k) |p| {
                acc += @as(f64, a[r * k + p]) * @as(f64, b[p * n + c]);
            }
            const g = got[r * n + c];
            const err = @abs(@as(f64, g) - acc);
            if (err > max_err) max_err = err;
            if (!std.math.isFinite(g) or err > tol + 1e-4 * @abs(acc)) ok = false;
        }
    }
    return .{ .ok = ok, .max_err = max_err };
}

/// Stress 3: 2D-workgroup tiled shared-memory FP32 GEMM (`16x16` tiles, 2048 B smem).
fn runGemmTiledSuite(
    allocator: std.mem.Allocator,
    dev: *cuda.CudaDevice,
    ptx_dir: ?[]const u8,
    passed: *u32,
    failed: *u32,
) !void {
    std.debug.print("\n=== Stress 3: 2D Shared-Memory Tiled GEMM (16x16, 2048 B smem) ===\n", .{});
    var rng: Rng = .{ .state = 0x6E33_711E_1616_0001 };

    // 3a. Odd edge-masked size across all 3 opt modes
    const om: u32 = 131;
    const on: u32 = 127;
    const ok_dim: u32 = 195;
    const oa = try allocator.alloc(f32, @as(usize, om) * ok_dim);
    defer allocator.free(oa);
    const ob = try allocator.alloc(f32, @as(usize, ok_dim) * on);
    defer allocator.free(ob);
    const oc = try allocator.alloc(f32, @as(usize, om) * on);
    defer allocator.free(oc);
    for (oa) |*v| v.* = rng.nextF32Range(-1.0, 1.0);
    for (ob) |*v| v.* = rng.nextF32Range(-1.0, 1.0);

    var da = try cuda.Buffer(f32).allocInit(dev, oa);
    defer da.deinit();
    var db = try cuda.Buffer(f32).allocInit(dev, ob);
    defer db.deinit();
    var dc = try cuda.Buffer(f32).alloc(dev, @as(usize, om) * on);
    defer dc.deinit();

    for (0..modes.len) |m| {
        var loaded = try loadModuleMain(allocator, dev, ptx_dir, .gemm_tiled, m);
        defer loaded.mod.deinit();
        // Poison output buffer before every mode so stale results cannot mask silent failures.
        @memset(oc, -999.0);
        try dc.upload(oc);
        const pc = GemmPush{
            .a = gk.ConstGlobalSlice(f32).init(da.devicePtr(), da.len()),
            .b = gk.ConstGlobalSlice(f32).init(db.devicePtr(), db.len()),
            .c = gk.GlobalSlice(f32).init(dc.devicePtr(), dc.len()),
            .m = om,
            .n = on,
            .k = ok_dim,
        };
        try loaded.func.launch(.{ divCeil(on, 16), divCeil(om, 16), 1 }, .{ 16, 16, 1 }, std.mem.asBytes(&pc));
        try loaded.func.sync();
        try dc.download(oc);

        const res = gemmRefCheck(oa, ob, oc, om, on, ok_dim, 1e-4);
        recordCheck(passed, failed, res.ok, "gemm_tiled_{s:<11}  {d}x{d}x{d}  max_abs_err={e:.3}", .{ modes[m], om, on, ok_dim, res.max_err });
    }

    // 3b. 512x512x512 throughput & parity (ReleaseFast)
    {
        var loaded = try loadModuleMain(allocator, dev, ptx_dir, .gemm_tiled, 0);
        defer loaded.mod.deinit();

        const dim: u32 = 512;
        const elems = @as(usize, dim) * dim;
        const a = try allocator.alloc(f32, elems);
        defer allocator.free(a);
        const b = try allocator.alloc(f32, elems);
        defer allocator.free(b);
        const c = try allocator.alloc(f32, elems);
        defer allocator.free(c);
        for (a) |*v| v.* = rng.nextF32Range(-1.0, 1.0);
        for (b) |*v| v.* = rng.nextF32Range(-1.0, 1.0);

        var d_a = try cuda.Buffer(f32).allocInit(dev, a);
        defer d_a.deinit();
        var d_b = try cuda.Buffer(f32).allocInit(dev, b);
        defer d_b.deinit();
        @memset(c, -999.0);
        var d_c = try cuda.Buffer(f32).allocInit(dev, c);
        defer d_c.deinit();

        const pc = GemmPush{
            .a = gk.ConstGlobalSlice(f32).init(d_a.devicePtr(), d_a.len()),
            .b = gk.ConstGlobalSlice(f32).init(d_b.devicePtr(), d_b.len()),
            .c = gk.GlobalSlice(f32).init(d_c.devicePtr(), d_c.len()),
            .m = dim,
            .n = dim,
            .k = dim,
        };
        const grid = [3]u32{ divCeil(dim, 16), divCeil(dim, 16), 1 };
        try loaded.func.launch(grid, .{ 16, 16, 1 }, std.mem.asBytes(&pc));
        try loaded.func.sync();
        try d_c.download(c);

        const res = gemmRefCheck(a, b, c, dim, dim, dim, 5e-4);
        recordCheck(passed, failed, res.ok, "gemm_tiled_512x512x512  max_abs_err={e:.3}", .{res.max_err});

        const warmup: usize = 3;
        const iters: usize = 20;
        for (0..warmup) |_| {
            try loaded.func.launch(grid, .{ 16, 16, 1 }, std.mem.asBytes(&pc));
        }
        try loaded.func.sync();
        const t0 = nowNs();
        for (0..iters) |_| {
            try loaded.func.launch(grid, .{ 16, 16, 1 }, std.mem.asBytes(&pc));
        }
        try loaded.func.sync();
        const elapsed_s = @as(f64, @floatFromInt(nowNs() - t0)) / 1e9;
        const flops = 2.0 * @as(f64, dim) * @as(f64, dim) * @as(f64, dim);
        const gflops = (flops * @as(f64, iters)) / elapsed_s / 1e9;
        std.debug.print("PERF  gemm_tiled_512     {d} launches in {d:.3} ms  ({d:.1} GFLOP/s)\n", .{ iters, elapsed_s * 1e3, gflops });
    }
}

/// Stress 4: 65,536-thread heavy-contention global atomics + integer/bitwise/cast ISA stress.
fn runAtomicIntStressSuite(
    allocator: std.mem.Allocator,
    dev: *cuda.CudaDevice,
    ptx_dir: ?[]const u8,
    passed: *u32,
    failed: *u32,
) !void {
    std.debug.print("\n=== Stress 4: Heavy-Contention Atomics & Integer/Bitwise ISA (65,536 threads) ===\n", .{});
    const n: u32 = 65_536;
    const out_words: usize = @as(usize, n) * 8;

    const inputs = try allocator.alloc(u32, n);
    defer allocator.free(inputs);
    const got_bits = try allocator.alloc(u32, out_words);
    defer allocator.free(got_bits);

    // Seed adversarial edge-case inputs first, then deterministic PRNG coverage.
    const edges = [_]u32{ 0, 1, 0xFFFF_FFFF, 0x8000_0000, 0x7FFF_FFFF, 0x5555_5555, 0xAAAA_AAAA, 0x0001_0000 };
    var rng: Rng = .{ .state = 0xA703_1C57_4E55_0001 };
    for (0..n) |i| {
        inputs[i] = if (i < edges.len) edges[i] else rng.nextU32();
    }

    var exp_sum: u32 = 0;
    var exp_max: u32 = 0;
    var exp_min: u32 = std.math.maxInt(u32);
    var exp_hist: [16]u32 = @splat(0);
    for (inputs) |v| {
        exp_sum +%= (v & 0xFF) +% 1;
        if (v > exp_max) exp_max = v;
        if (v < exp_min) exp_min = v;
        const bin: u32 = (v ^ (v >> 4) ^ (v >> 11)) & 15;
        exp_hist[bin] +%= 1;
    }

    var d_in = try cuda.Buffer(u32).allocInit(dev, inputs);
    defer d_in.deinit();
    var d_out = try cuda.Buffer(u32).alloc(dev, out_words);
    defer d_out.deinit();

    for (0..modes.len) |m| {
        var loaded = try loadModuleMain(allocator, dev, ptx_dir, .stress_int_atomic, m);
        defer loaded.mod.deinit();

        var init_atomics: [19]u32 = @splat(0);
        init_atomics[2] = std.math.maxInt(u32);
        var d_atom = try cuda.Buffer(u32).allocInit(dev, &init_atomics);
        defer d_atom.deinit();
        // Poison output words before every mode so stale results cannot mask silent failures.
        @memset(got_bits, 0xDEAD_BEEF);
        try d_out.upload(got_bits);

        const pc = StressPush{
            .atomics = gk.GlobalSlice(u32).init(d_atom.devicePtr(), d_atom.len()),
            .inputs = gk.ConstGlobalSlice(u32).init(d_in.devicePtr(), d_in.len()),
            .out_bits = gk.GlobalSlice(u32).init(d_out.devicePtr(), d_out.len()),
            .n = n,
        };
        try loaded.func.launch(.{ divCeil(n, 64), 1, 1 }, .{ 64, 1, 1 }, std.mem.asBytes(&pc));
        try loaded.func.sync();

        var got_atomics: [19]u32 = undefined;
        try d_atom.download(&got_atomics);
        try d_out.download(got_bits);

        var atom_ok = got_atomics[0] == exp_sum and got_atomics[1] == exp_max and got_atomics[2] == exp_min;
        var hist_total: u32 = 0;
        for (0..16) |b| {
            hist_total +%= got_atomics[3 + b];
            if (got_atomics[3 + b] != exp_hist[b]) atom_ok = false;
        }
        if (hist_total != n) atom_ok = false;
        recordCheck(
            passed,
            failed,
            atom_ok,
            "atomics_{s:<11}  sum={d} max=0x{x:0>8} min=0x{x:0>8} hist_tot={d}",
            .{ modes[m], got_atomics[0], got_atomics[1], got_atomics[2], hist_total },
        );

        var isa_ok = true;
        var first_bad: usize = 0;
        var first_word: usize = 0;
        var first_got: u32 = 0;
        var first_exp: u32 = 0;

        for (0..n) |i_usize| {
            const idx: u32 = @intCast(i_usize);
            const v = inputs[i_usize];

            const sa: i32 = @bitCast(v);
            const mag: i32 = @intCast((idx & 31) +% 2);
            const sb: i32 = if ((idx & 32) != 0) -mag else mag;
            const e0: u32 = @bitCast(@divTrunc(sa, sb));
            const e1: u32 = @bitCast(@rem(sa, sb));

            const ub: u32 = (idx & 63) +% 3;
            const e2: u32 = (v / ub) ^ ((v % ub) << 16);

            const sh: u5 = @intCast(idx & 31);
            const sh2: u5 = @intCast((idx ^ 7) & 31);
            const sh3: u5 = @intCast((idx +% 3) & 31);
            const ashr_u: u32 = @bitCast(sa >> sh);
            const e3: u32 = ashr_u ^ (v >> sh2) ^ (v << sh3);

            const e4: u32 = @as(u32, @intCast(@clz(v))) |
                (@as(u32, @intCast(@ctz(v))) << 8) |
                (@as(u32, @intCast(@popCount(v))) << 16);

            const x64: u64 = (@as(u64, v) << 32) | @as(u64, v ^ 0xA5A5_5A5A);
            const sh64: u6 = @intCast(idx & 63);
            const inv_sh64: u6 = @intCast(63 - (idx & 63));
            const s64: i64 = @bitCast(x64);
            const ashr64: u64 = @bitCast(s64 >> sh64);
            const y64: u64 = (x64 *% 0x9E37_79B9_7F4A_7C15) ^ (x64 >> sh64) ^ (x64 << inv_sh64) ^ ashr64;
            const e5: u32 = @truncate(y64 ^ (y64 >> 32));

            const e6: u32 = @as(u32, @intCast(@clz(x64))) |
                (@as(u32, @intCast(@ctz(x64))) << 8) |
                (@as(u32, @intCast(@popCount(x64))) << 16);

            const norm_bits: u32 = 0x3F80_0000 | (v & 0x007F_FFFF);
            const f: f32 = @bitCast(norm_bits);
            const pick: f32 = if ((idx & 1) != 0) f + 1.5 else f - 0.5;
            const e7: u32 = @bitCast(pick);

            const exp_arr = [8]u32{ e0, e1, e2, e3, e4, e5, e6, e7 };
            const base = i_usize * 8;
            for (0..8) |w_idx| {
                if (got_bits[base + w_idx] != exp_arr[w_idx]) {
                    if (isa_ok) {
                        first_bad = i_usize;
                        first_word = w_idx;
                        first_got = got_bits[base + w_idx];
                        first_exp = exp_arr[w_idx];
                    }
                    isa_ok = false;
                }
            }
        }
        if (isa_ok) {
            recordCheck(passed, failed, true, "int_isa_{s:<11}  524,288/524,288 words exact bit-for-bit", .{modes[m]});
        } else {
            recordCheck(
                passed,
                failed,
                false,
                "int_isa_{s:<11}  mismatch at idx={d} word={d}: got=0x{x:0>8} exp=0x{x:0>8}",
                .{ modes[m], first_bad, first_word, first_got, first_exp },
            );
        }
    }
}

pub fn main(init: std.process.Init) !u8 {
    const allocator = std.heap.page_allocator;
    var ptx_dir: ?[]const u8 = null;

    var arg_it = init.minimal.args.iterate();
    _ = arg_it.next();
    while (arg_it.next()) |arg| {
        if (std.mem.eql(u8, arg, "--ptx-dir")) {
            ptx_dir = arg_it.next() orelse {
                std.debug.print("Missing value for --ptx-dir\n", .{});
                return 2;
            };
        } else if (std.mem.eql(u8, arg, "--help") or std.mem.eql(u8, arg, "-h")) {
            std.debug.print("Usage: gpu_cuda_verify [--ptx-dir <dir>]\n", .{});
            return 0;
        } else {
            std.debug.print("Unknown argument: {s}\n", .{arg});
            return 2;
        }
    }

    var dev = cuda.CudaDevice.init(0) catch |err| switch (err) {
        error.CudaDriverUnavailable => {
            std.debug.print("CudaDriverUnavailable: libcuda.so.1 not installed on this host (clean exit).\n", .{});
            return 0;
        },
        else => {
            std.debug.print("CudaDevice.init failed: {s}\n", .{@errorName(err)});
            return 1;
        },
    };
    defer dev.deinit();

    const cc = dev.computeCapability();
    std.debug.print("Zest zero-LLVM PTX 7.8 GPU Verifier\n", .{});
    std.debug.print("Device: {s} (sm_{d}{d})\n", .{ dev.deviceName(), cc.major, cc.minor });
    if (ptx_dir) |d| {
        std.debug.print("PTX source: {s}\n", .{d});
    } else {
        std.debug.print("PTX source: embedded (15 kernels)\n", .{});
    }

    var passed: u32 = 0;
    var failed: u32 = 0;

    try runBaseParitySuite(allocator, &dev, ptx_dir, &passed, &failed);
    try runBandwidthSoakSuite(allocator, &dev, ptx_dir, &passed, &failed);
    try runRmsNormStressSuite(allocator, &dev, ptx_dir, &passed, &failed);
    try runGemmTiledSuite(allocator, &dev, ptx_dir, &passed, &failed);
    try runAtomicIntStressSuite(allocator, &dev, ptx_dir, &passed, &failed);

    std.debug.print("\nSUMMARY: {d} passed, {d} failed\n", .{ passed, failed });
    return if (failed == 0) 0 else 1;
}
