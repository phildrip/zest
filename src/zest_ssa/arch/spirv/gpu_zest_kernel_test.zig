//! End-to-end Core `.zest` (`-fzest`-verified) GPU kernel test suite:
//!   `.zest` source -> `-fzest` -> AIR -> ZestSSA -> `gpu_uniformity` -> SPIR-V 1.6
//!   -> live execution on AMD Radeon Graphics (RADV RENOIR, Vulkan 1.4).
//!
//! Verifies:
//! 1. `std.zest.gpu.kernel` slice layout/POD invariants for push-constant dispatch.
//! 2. `saxpy.zest`, `swiglu.zest`, and `rmsnorm.zest` contain zero raw unsafe syntax or
//!    direct slice-field access, compile cleanly through ZestSSA under `-fzest` +
//!    `ZEST_SSA_SPIRV=1` (zero LLVM) across `-OReleaseFast`, `-OReleaseSafe`, and `-ODebug`,
//!    pass SPIR-V 1.6 capability checks (including `GroupNonUniformArithmetic`), and match
//!    CPU parity live (including `rmsnorm`/`saxpy`/`swiglu` edge cases).
//! 3. Negative safety tests: `-fzest` rejects `@ptrFromInt`, `GlobalSlice.init`, literal
//!    construction (runtime & comptime), direct `.addr`/`.len` access/mutation, `@bitCast`,
//!    and `std.mem.bytesToValue` (including nested aggregates); `PushRoot.ptr()` is absent
//!    and padded/sub-word `PushRoot` structs fail at comptime; `lower_air` rejects
//!    `SharedBuf` name collisions; `gpu_uniformity` rejects divergent `barrierWorkgroup()`.

const std = @import("std");
const builtin = @import("builtin");
const testing = std.testing;

const gpu = std.zest.gpu;
const gk = gpu.kernel;
const Device = gpu.Device;
const DispatchDims = gpu.DispatchDims;
const GpuArena = gpu.GpuArena;

const out_dir = "/home/phil/scratch/zest-work/gpu_core_zest";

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

comptime {
    std.debug.assert(@sizeOf(gk.GlobalSlice(f32)) == 16);
    std.debug.assert(@alignOf(gk.GlobalSlice(f32)) == 8);
    std.debug.assert(@sizeOf(gk.ConstGlobalSlice(f32)) == 16);
    std.debug.assert(@alignOf(gk.ConstGlobalSlice(f32)) == 8);
    std.debug.assert(std.zest.pod.isPod(gk.GlobalSlice(f32)));
    std.debug.assert(std.zest.pod.isPod(gk.ConstGlobalSlice(f32)));
    std.debug.assert(@sizeOf(SaxpyPush) == 40);
    std.debug.assert(@sizeOf(SwiGluPush) == 56);
    std.debug.assert(@sizeOf(RmsNormPush) == 56);
    std.debug.assert(std.zest.pod.isPod(SaxpyPush));
    std.debug.assert(std.zest.pod.isPod(SwiGluPush));
    std.debug.assert(std.zest.pod.isPod(RmsNormPush));
    std.debug.assert(!@hasDecl(gk.PushRoot(SaxpyPush, "pc"), "ptr"));
}

fn nowNs() u64 {
    var ts: std.os.linux.timespec = undefined;
    _ = std.os.linux.clock_gettime(.MONOTONIC, &ts);
    return @as(u64, @intCast(ts.sec)) * 1_000_000_000 + @as(u64, @intCast(ts.nsec));
}

const CompileResult = struct {
    words: []u32,
    compile_ms: f64,
    stderr: []u8,

    fn deinit(self: *CompileResult, gpa: std.mem.Allocator) void {
        gpa.free(self.words);
        gpa.free(self.stderr);
        self.* = undefined;
    }
};

/// Compiles a Core `.zest` kernel with `-fzest`, `opt_flag` (e.g. `"-OReleaseFast"`),
/// and `ZEST_SSA_SPIRV=1` (zero LLVM).
fn compileZestKernelSpvMode(
    gpa: std.mem.Allocator,
    io: std.Io,
    src_path: []const u8,
    spv_path: []const u8,
    opt_flag: []const u8,
) !CompileResult {
    try std.Io.Dir.cwd().createDirPath(io, out_dir);

    var env_map: std.process.Environ.Map = .init(gpa);
    defer env_map.deinit();
    try env_map.put("ZEST_SSA_SPIRV", "1");
    try env_map.put("ZEST_SSA_STATS", "1");

    const emit_arg = try std.fmt.allocPrint(gpa, "-femit-bin={s}", .{spv_path});
    defer gpa.free(emit_arg);
    const cache_dir = out_dir ++ "/zig-cache";

    const t0 = nowNs();
    const res = try std.process.run(gpa, io, .{
        .argv = &.{
            "./zest-out/bin/zest",
            "build-obj",
            "-target",
            "spirv64-vulkan-none",
            opt_flag,
            "-fzest",
            "--zig-lib-dir",
            "lib",
            "--cache-dir",
            cache_dir,
            "--global-cache-dir",
            cache_dir,
            emit_arg,
            src_path,
        },
        .environ_map = &env_map,
    });
    const compile_ms = @as(f64, @floatFromInt(nowNs() - t0)) / 1_000_000.0;
    defer gpa.free(res.stdout);
    errdefer gpa.free(res.stderr);

    const ok = switch (res.term) {
        .exited => |code| code == 0,
        else => false,
    };
    if (!ok) {
        std.debug.print("compile failed for {s} ({s}):\n{s}\n", .{ src_path, opt_flag, res.stderr });
        return error.CompileFailed;
    }

    const raw_bytes = try std.Io.Dir.cwd().readFileAlloc(io, spv_path, gpa, .limited(4 * 1024 * 1024));
    defer gpa.free(raw_bytes);
    if (raw_bytes.len < 20 or (raw_bytes.len % 4) != 0) return error.InvalidSpirvSize;

    const words = try gpa.alloc(u32, raw_bytes.len / 4);
    errdefer gpa.free(words);
    for (words, 0..) |*w, i| {
        w.* = std.mem.readInt(u32, raw_bytes[i * 4 ..][0..4], .little);
    }

    return .{
        .words = words,
        .compile_ms = compile_ms,
        .stderr = res.stderr,
    };
}

/// Invokes the compiler expecting either failure or fallback stats, returning stderr.
fn runZestCompileStderr(
    gpa: std.mem.Allocator,
    io: std.Io,
    src_path: []const u8,
    spv_path: []const u8,
    expect_fail: bool,
) ![]u8 {
    return runZestCompileStderrTarget(gpa, io, src_path, spv_path, "spirv64-vulkan-none", expect_fail);
}

/// Target-parameterized variant allowing host-side `-fzest` tests where SPIR-V lacks slices.
fn runZestCompileStderrTarget(
    gpa: std.mem.Allocator,
    io: std.Io,
    src_path: []const u8,
    out_path: []const u8,
    target: []const u8,
    expect_fail: bool,
) ![]u8 {
    try std.Io.Dir.cwd().createDirPath(io, out_dir);

    var env_map: std.process.Environ.Map = .init(gpa);
    defer env_map.deinit();
    try env_map.put("ZEST_SSA_SPIRV", "1");
    try env_map.put("ZEST_SSA_STATS", "1");

    const emit_arg = try std.fmt.allocPrint(gpa, "-femit-bin={s}", .{out_path});
    defer gpa.free(emit_arg);
    const cache_dir = out_dir ++ "/zig-cache";

    const res = try std.process.run(gpa, io, .{
        .argv = &.{
            "./zest-out/bin/zest",
            "build-obj",
            "-target",
            target,
            "-OReleaseFast",
            "-fzest",
            "--zig-lib-dir",
            "lib",
            "--cache-dir",
            cache_dir,
            "--global-cache-dir",
            cache_dir,
            emit_arg,
            src_path,
        },
        .environ_map = &env_map,
    });
    defer gpa.free(res.stdout);
    errdefer gpa.free(res.stderr);

    if (expect_fail) {
        const exited_ok = switch (res.term) {
            .exited => |code| code == 0,
            else => false,
        };
        if (exited_ok) {
            std.debug.print("unexpected compile success for {s}:\n{s}\n", .{ src_path, res.stderr });
            return error.UnexpectedCompileSuccess;
        }
    }
    return res.stderr;
}

/// Rejects direct unsafe builtins, raw pointers, `asm`, `.init(`, `.addr`, `.elem_count`, `.len`
/// (but allows `.len()` / `.length()`), and `.ptr(` in non-comment lines of Core `.zest` GPU kernels.
fn assertCleanZestKernelSource(gpa: std.mem.Allocator, io: std.Io, src_path: []const u8) !void {
    const src = try std.Io.Dir.cwd().readFileAlloc(io, src_path, gpa, .limited(256 * 1024));
    defer gpa.free(src);

    const banned = [_][]const u8{
        "@ptrFromInt",
        "[*]",
        "[*c]",
        "@extern",
        "addrspace(",
        "@addrSpaceCast",
        "@ptrCast",
        "@alignCast",
        "@constCast",
        "@volatileCast",
        "@fieldParentPtr",
        "@setRuntimeSafety(false)",
        "asm ",
        "asm(",
        ".init(",
        ".addr",
        ".elem_count",
        "._pad",
        ".ptr(",
    };

    var it = std.mem.splitScalar(u8, src, '\n');
    while (it.next()) |line| {
        const trimmed = std.mem.trimStart(u8, line, " \t");
        if (std.mem.startsWith(u8, trimmed, "//")) continue;
        for (banned) |tok| {
            try testing.expect(std.mem.indexOf(u8, line, tok) == null);
        }
        // Reject raw `.len` field access while permitting `.len()` and `.length()`.
        var pos: usize = 0;
        while (std.mem.indexOfPos(u8, line, pos, ".len")) |idx| {
            const after = line[idx + 4 ..];
            try testing.expect(std.mem.startsWith(u8, after, "()") or std.mem.startsWith(u8, after, "gth("));
            pos = idx + 4;
        }
    }
}

fn spirvHasCapability(words: []const u32, want_cap: u32) bool {
    var i: usize = 5;
    while (i < words.len) {
        const header = words[i];
        const wc: usize = header >> 16;
        const op: u16 = @truncate(header);
        if (wc == 0 or i + wc > words.len) break;
        if (op == 17 and wc == 2 and words[i + 1] == want_cap) return true;
        i += wc;
    }
    return false;
}

fn spirvLocalSize(words: []const u32) ?[3]u32 {
    var i: usize = 5;
    while (i < words.len) {
        const header = words[i];
        const wc: usize = header >> 16;
        const op: u16 = @truncate(header);
        if (wc == 0 or i + wc > words.len) break;
        if (op == 16 and wc == 6 and words[i + 2] == 17) {
            return .{ words[i + 3], words[i + 4], words[i + 5] };
        }
        i += wc;
    }
    return null;
}

fn spirvCountWorkgroupVars(words: []const u32) usize {
    var count: usize = 0;
    var i: usize = 5;
    while (i < words.len) {
        const header = words[i];
        const wc: usize = header >> 16;
        const op: u16 = @truncate(header);
        if (wc == 0 or i + wc > words.len) break;
        if (op == 59 and wc >= 4 and words[i + 3] == 4) count += 1;
        i += wc;
    }
    return count;
}

fn assertSpvHeaderAndCaps(res: CompileResult, want_gnu: bool, want_wg: usize) !void {
    const w = res.words;
    try testing.expect(std.mem.indexOf(u8, res.stderr, "ZEST_SSA compiled (spirv)") != null);
    try testing.expectEqual(@as(u32, 0x07230203), w[0]);
    try testing.expectEqual(@as(u32, 0x00010600), w[1]);
    try testing.expectEqual(@as(?[3]u32, .{ 64, 1, 1 }), spirvLocalSize(w));
    try testing.expect(spirvHasCapability(w, 1)); // Shader
    try testing.expect(spirvHasCapability(w, 11)); // Int64
    try testing.expect(spirvHasCapability(w, 5347)); // PhysicalStorageBufferAddresses
    try testing.expect(!spirvHasCapability(w, 10)); // Float64
    try testing.expect(!spirvHasCapability(w, 39)); // Int8
    try testing.expect(!spirvHasCapability(w, 22)); // Int16
    try testing.expectEqual(want_gnu, spirvHasCapability(w, 61)); // GroupNonUniform
    try testing.expectEqual(want_gnu, spirvHasCapability(w, 63)); // GroupNonUniformArithmetic
    try testing.expectEqual(want_wg, spirvCountWorkgroupVars(w));
}

fn benchDispatch(
    dev: *Device,
    pipe: gpu.Pipeline,
    dims: DispatchDims,
    push: anytype,
    warmup: usize,
    iters: usize,
) !f64 {
    for (0..warmup) |_| {
        var cmd = try dev.beginCmd();
        try cmd.dispatch(pipe, dims, push);
        try dev.endCmd(&cmd);
        const ticket = try dev.submit(&cmd);
        try dev.awaitTimeline(ticket);
    }
    const t0 = nowNs();
    for (0..iters) |_| {
        var cmd = try dev.beginCmd();
        try cmd.dispatch(pipe, dims, push);
        try dev.endCmd(&cmd);
        const ticket = try dev.submit(&cmd);
        try dev.awaitTimeline(ticket);
    }
    return @as(f64, @floatFromInt(nowNs() - t0)) / @as(f64, @floatFromInt(iters));
}

test "gpu-zest: saxpy.zest, swiglu.zest, rmsnorm.zest -> -fzest -> ZestSSA -> SPIR-V 1.6 -> live AMD RADV" {
    if (builtin.os.tag != .linux) return error.SkipZigTest;
    const gpa = testing.allocator;
    const io = testing.io;

    const saxpy_src = "benchmarks/gpu_kernels_src/saxpy.zest";
    const swiglu_src = "benchmarks/gpu_kernels_src/swiglu.zest";
    const rmsnorm_src = "benchmarks/gpu_kernels_src/rmsnorm.zest";

    try assertCleanZestKernelSource(gpa, io, saxpy_src);
    try assertCleanZestKernelSource(gpa, io, swiglu_src);
    try assertCleanZestKernelSource(gpa, io, rmsnorm_src);

    var saxpy_spv = try compileZestKernelSpvMode(gpa, io, saxpy_src, out_dir ++ "/saxpy.spv", "-OReleaseFast");
    defer saxpy_spv.deinit(gpa);
    var swiglu_spv = try compileZestKernelSpvMode(gpa, io, swiglu_src, out_dir ++ "/swiglu.spv", "-OReleaseFast");
    defer swiglu_spv.deinit(gpa);
    var rmsnorm_spv = try compileZestKernelSpvMode(gpa, io, rmsnorm_src, out_dir ++ "/rmsnorm.spv", "-OReleaseFast");
    defer rmsnorm_spv.deinit(gpa);

    try assertSpvHeaderAndCaps(saxpy_spv, false, 0);
    try assertSpvHeaderAndCaps(swiglu_spv, false, 0);
    try assertSpvHeaderAndCaps(rmsnorm_spv, true, 1);

    var dev = try Device.initVulkan(gpa, .{});
    defer dev.deinit();
    const info = dev.deviceInfo();
    try testing.expect(std.mem.indexOf(u8, info.name(), "llvmpipe") == null);

    std.debug.print("\n[GPU CORE ZEST] Live on {s}:\n", .{info.name()});

    // 1. SAXPY N=1_048_576 (bit-exact) + slice-len mismatch guard.
    {
        const n: u32 = 1_048_576;
        const a_scalar: f32 = 2.375;
        var arena = try GpuArena.initAlloc(&dev, 2 * @as(usize, n) * @sizeOf(f32), 16, .{});
        defer arena.deinit(&dev);
        const x_sl = try arena.alloc(f32, n);
        const y_sl = try arena.alloc(f32, n);

        for (0..n) |i| {
            x_sl.host[i] = @as(f32, @floatFromInt(@as(i32, @intCast(i % 2048)) - 1024)) * 0.125 + 0.5;
            y_sl.host[i] = @as(f32, @floatFromInt(i % 997)) * 0.25 - 10.0;
        }

        var pipe = try dev.createComputePipeline(.{
            .spirv = .{ .words = saxpy_spv.words, .entry_point = "main", .push_const_size = @sizeOf(SaxpyPush) },
        });
        defer dev.destroyPipeline(&pipe);

        // Mismatched `x.len < n` must leave `y` untouched.
        const saved_y0 = y_sl.host[0];
        var bad_cmd = try dev.beginCmd();
        try bad_cmd.dispatch(pipe, DispatchDims.linear(1), SaxpyPush{
            .x = gk.ConstGlobalSlice(f32).init(x_sl.ptr.addr, 16),
            .y = gk.GlobalSlice(f32).init(y_sl.ptr.addr, n),
            .a = a_scalar,
            .n = 64,
        });
        try dev.endCmd(&bad_cmd);
        try dev.awaitTimeline(try dev.submit(&bad_cmd));
        try testing.expectEqual(@as(u32, @bitCast(saved_y0)), @as(u32, @bitCast(y_sl.host[0])));

        const push: SaxpyPush = .{
            .x = gk.ConstGlobalSlice(f32).init(x_sl.ptr.addr, n),
            .y = gk.GlobalSlice(f32).init(y_sl.ptr.addr, n),
            .a = a_scalar,
            .n = n,
        };

        var cmd = try dev.beginCmd();
        try cmd.dispatch(pipe, DispatchDims.linear(@divCeil(n, 64)), push);
        try dev.endCmd(&cmd);
        try dev.awaitTimeline(try dev.submit(&cmd));

        for (0..n) |i| {
            const y0: f32 = @as(f32, @floatFromInt(i % 997)) * 0.25 - 10.0;
            const expected: f32 = a_scalar * x_sl.host[i] + y0;
            try testing.expectEqual(@as(u32, @bitCast(expected)), @as(u32, @bitCast(y_sl.host[i])));
        }

        const avg_ns = try benchDispatch(&dev, pipe, DispatchDims.linear(@divCeil(n, 64)), push, 5, 30);
        const gbps = @as(f64, @floatFromInt(3 * @as(usize, n) * @sizeOf(f32))) / avg_ns;
        std.debug.print(
            "  saxpy.zest   N={d:<7} words={d:<4} compile={d:.1} ms  avg={d:.1} us  eff_bw={d:.2} GB/s  bit-exact\n",
            .{ n, saxpy_spv.words.len, saxpy_spv.compile_ms, avg_ns / 1000.0, gbps },
        );
    }

    // 2. SwiGLU N=360_448 (< 2e-6) + slice-len mismatch guard.
    {
        const n: u32 = 5632 * 64;
        var arena = try GpuArena.initAlloc(&dev, 3 * @as(usize, n) * @sizeOf(f32) + 64, 16, .{});
        defer arena.deinit(&dev);
        const gate_sl = try arena.alloc(f32, n);
        const up_sl = try arena.alloc(f32, n);
        const out_sl = try arena.alloc(f32, n);

        var rng = std.Random.DefaultPrng.init(0x571610);
        const rand = rng.random();
        for (0..n) |i| {
            gate_sl.host[i] = @as(f32, @floatFromInt(rand.intRangeAtMost(i32, -800, 800))) * 0.01;
            up_sl.host[i] = @as(f32, @floatFromInt(rand.intRangeAtMost(i32, -200, 200))) * 0.01;
        }
        @memset(out_sl.host, -999.0);

        var pipe = try dev.createComputePipeline(.{
            .spirv = .{ .words = swiglu_spv.words, .entry_point = "main", .push_const_size = @sizeOf(SwiGluPush) },
        });
        defer dev.destroyPipeline(&pipe);

        // Mismatched `gate.len < n` must leave `out` untouched.
        var bad_cmd = try dev.beginCmd();
        try bad_cmd.dispatch(pipe, DispatchDims.linear(1), SwiGluPush{
            .gate = gk.ConstGlobalSlice(f32).init(gate_sl.ptr.addr, 16),
            .up = gk.ConstGlobalSlice(f32).init(up_sl.ptr.addr, n),
            .out = gk.GlobalSlice(f32).init(out_sl.ptr.addr, n),
            .n = 64,
        });
        try dev.endCmd(&bad_cmd);
        try dev.awaitTimeline(try dev.submit(&bad_cmd));
        try testing.expectEqual(@as(f32, -999.0), out_sl.host[0]);

        const push: SwiGluPush = .{
            .gate = gk.ConstGlobalSlice(f32).init(gate_sl.ptr.addr, n),
            .up = gk.ConstGlobalSlice(f32).init(up_sl.ptr.addr, n),
            .out = gk.GlobalSlice(f32).init(out_sl.ptr.addr, n),
            .n = n,
        };

        const avg_ns = try benchDispatch(&dev, pipe, DispatchDims.linear(@divCeil(n, 64)), push, 5, 30);
        const gbps = @as(f64, @floatFromInt(3 * @as(usize, n) * @sizeOf(f32))) / avg_ns;

        var max_err: f32 = 0.0;
        for (0..n) |i| {
            const g: f32 = gate_sl.host[i];
            const expected: f32 = (g / (1.0 + @exp(-g))) * up_sl.host[i];
            const err = @abs(out_sl.host[i] - expected);
            if (err > max_err) max_err = err;
            try testing.expect(err < 2e-6);
        }
        std.debug.print(
            "  swiglu.zest  N={d:<7} words={d:<4} compile={d:.1} ms  avg={d:.1} us  eff_bw={d:.2} GB/s  max_err={e:.2}\n",
            .{ n, swiglu_spv.words.len, swiglu_spv.compile_ms, avg_ns / 1000.0, gbps, max_err },
        );
    }

    // 3. RMSNorm rows=256, n=2048 (< 1e-5) + edge cases.
    {
        const rows: u32 = 256;
        const n: u32 = 2048;
        const eps: f32 = 1e-5;
        const total_elems: usize = @as(usize, rows) * n;
        var arena = try GpuArena.initAlloc(&dev, (2 * total_elems + n) * @sizeOf(f32) + 64, 16, .{});
        defer arena.deinit(&dev);
        const x_sl = try arena.alloc(f32, total_elems);
        const w_sl = try arena.alloc(f32, n);
        const out_sl = try arena.alloc(f32, total_elems);

        var rng = std.Random.DefaultPrng.init(0x70517000);
        const rand = rng.random();
        for (x_sl.host) |*v| v.* = @as(f32, @floatFromInt(rand.intRangeAtMost(i32, -400, 400))) * 0.01;
        for (w_sl.host) |*v| v.* = 0.75 + @as(f32, @floatFromInt(rand.intRangeAtMost(i32, -50, 50))) * 0.01;
        @memset(out_sl.host, -999.0);

        var pipe = try dev.createComputePipeline(.{
            .spirv = .{ .words = rmsnorm_spv.words, .entry_point = "main", .push_const_size = @sizeOf(RmsNormPush) },
        });
        defer dev.destroyPipeline(&pipe);

        const push: RmsNormPush = .{
            .x = gk.ConstGlobalSlice(f32).init(x_sl.ptr.addr, @intCast(total_elems)),
            .w = gk.ConstGlobalSlice(f32).init(w_sl.ptr.addr, n),
            .out = gk.GlobalSlice(f32).init(out_sl.ptr.addr, @intCast(total_elems)),
            .n = n,
            .eps = eps,
        };

        const avg_ns = try benchDispatch(&dev, pipe, DispatchDims.linear(rows), push, 5, 30);
        const bytes_touched: f64 = @floatFromInt((2 * total_elems + n) * @sizeOf(f32));
        const gbps = bytes_touched / avg_ns;

        var max_err: f32 = 0.0;
        for (0..rows) |r| {
            const base = r * n;
            var ss: f32 = 0.0;
            for (0..n) |i| {
                const v = x_sl.host[base + i];
                ss += v * v;
            }
            const inv_rms = 1.0 / @sqrt(ss / @as(f32, @floatFromInt(n)) + eps);
            for (0..n) |i| {
                const expected = x_sl.host[base + i] * inv_rms * w_sl.host[i];
                const err = @abs(out_sl.host[base + i] - expected);
                if (err > max_err) max_err = err;
                try testing.expect(err < 1e-5);
            }
        }
        std.debug.print(
            "  rmsnorm.zest {d}x{d:<4} words={d:<4} compile={d:.1} ms  avg={d:.1} us  eff_bw={d:.2} GB/s  max_err={e:.2}\n",
            .{ rows, n, rmsnorm_spv.words.len, rmsnorm_spv.compile_ms, avg_ns / 1000.0, gbps, max_err },
        );

        // Edge cases: n=0, n=1, n=100 (non-multiple of 64), zero row + eps=0, negative eps, slice-len mismatch.
        const sentinel: f32 = -777.0;
        const bad_cases = [_]RmsNormPush{
            .{ .x = push.x, .w = push.w, .out = push.out, .n = 0, .eps = eps }, // n == 0
            .{ .x = push.x, .w = push.w, .out = push.out, .n = 16, .eps = -1e-5 }, // negative eps
            .{ .x = push.x, .w = gk.ConstGlobalSlice(f32).init(w_sl.ptr.addr, 8), .out = push.out, .n = 16, .eps = eps }, // w.len < n
            .{ .x = gk.ConstGlobalSlice(f32).init(x_sl.ptr.addr, 15), .w = push.w, .out = push.out, .n = 16, .eps = eps }, // x.len < n
            .{ .x = push.x, .w = push.w, .out = gk.GlobalSlice(f32).init(out_sl.ptr.addr, 15), .n = 16, .eps = eps }, // out.len < n
        };
        for (bad_cases) |bc| {
            out_sl.host[0] = sentinel;
            var cmd = try dev.beginCmd();
            try cmd.dispatch(pipe, DispatchDims.linear(1), bc);
            try dev.endCmd(&cmd);
            try dev.awaitTimeline(try dev.submit(&cmd));
            try testing.expectEqual(sentinel, out_sl.host[0]);
        }

        // Non-multiple-of-64 `n = 100` across 3 rows + row=3 out-of-range check.
        const n_tail: u32 = 100;
        const tail_rows: u32 = 3;
        @memset(out_sl.host[0 .. (tail_rows + 1) * n_tail], sentinel);
        {
            var cmd = try dev.beginCmd();
            try cmd.dispatch(pipe, DispatchDims.linear(tail_rows + 1), RmsNormPush{
                .x = gk.ConstGlobalSlice(f32).init(x_sl.ptr.addr, tail_rows * n_tail),
                .w = gk.ConstGlobalSlice(f32).init(w_sl.ptr.addr, n_tail),
                .out = gk.GlobalSlice(f32).init(out_sl.ptr.addr, (tail_rows + 1) * n_tail),
                .n = n_tail,
                .eps = eps,
            });
            try dev.endCmd(&cmd);
            try dev.awaitTimeline(try dev.submit(&cmd));
            for (0..tail_rows) |r| {
                const base = r * n_tail;
                var ss: f32 = 0.0;
                for (0..n_tail) |i| {
                    const v = x_sl.host[base + i];
                    ss += v * v;
                }
                const inv_rms = 1.0 / @sqrt(ss / @as(f32, @floatFromInt(n_tail)) + eps);
                for (0..n_tail) |i| {
                    try testing.expect(@abs(out_sl.host[base + i] - x_sl.host[base + i] * inv_rms * w_sl.host[i]) < 1e-5);
                }
            }
            // Extra row beyond x.len / n_tail must stay untouched.
            try testing.expectEqual(sentinel, out_sl.host[tail_rows * n_tail]);
        }

        // `n = 1` + all-zero row with `eps = 0.0` (must emit 0.0, not NaN).
        x_sl.host[0] = 3.5;
        x_sl.host[1] = 0.0;
        w_sl.host[0] = 2.0;
        out_sl.host[0] = sentinel;
        out_sl.host[1] = sentinel;
        {
            var cmd = try dev.beginCmd();
            try cmd.dispatch(pipe, DispatchDims.linear(2), RmsNormPush{
                .x = gk.ConstGlobalSlice(f32).init(x_sl.ptr.addr, 2),
                .w = gk.ConstGlobalSlice(f32).init(w_sl.ptr.addr, 1),
                .out = gk.GlobalSlice(f32).init(out_sl.ptr.addr, 2),
                .n = 1,
                .eps = 0.0,
            });
            try dev.endCmd(&cmd);
            try dev.awaitTimeline(try dev.submit(&cmd));
            try testing.expect(@abs(out_sl.host[0] - 2.0) < 1e-5);
            try testing.expectEqual(@as(u32, 0), @as(u32, @bitCast(out_sl.host[1])));
        }
    }
}

test "gpu-zest: -OReleaseSafe and -ODebug compile via ZestSSA (zero fallback) and execute live" {
    if (builtin.os.tag != .linux) return error.SkipZigTest;
    const gpa = testing.allocator;
    const io = testing.io;

    var dev = try Device.initVulkan(gpa, .{});
    defer dev.deinit();
    const info = dev.deviceInfo();
    try testing.expect(std.mem.indexOf(u8, info.name(), "llvmpipe") == null);

    const modes = [_][]const u8{ "-OReleaseSafe", "-ODebug" };
    for (modes) |mode| {
        const tag = if (std.mem.eql(u8, mode, "-OReleaseSafe")) "safe" else "dbg";
        const saxpy_path = try std.fmt.allocPrint(gpa, "{s}/saxpy_{s}.spv", .{ out_dir, tag });
        defer gpa.free(saxpy_path);
        const swiglu_path = try std.fmt.allocPrint(gpa, "{s}/swiglu_{s}.spv", .{ out_dir, tag });
        defer gpa.free(swiglu_path);
        const rms_path = try std.fmt.allocPrint(gpa, "{s}/rmsnorm_{s}.spv", .{ out_dir, tag });
        defer gpa.free(rms_path);

        var saxpy_spv = try compileZestKernelSpvMode(gpa, io, "benchmarks/gpu_kernels_src/saxpy.zest", saxpy_path, mode);
        defer saxpy_spv.deinit(gpa);
        var swiglu_spv = try compileZestKernelSpvMode(gpa, io, "benchmarks/gpu_kernels_src/swiglu.zest", swiglu_path, mode);
        defer swiglu_spv.deinit(gpa);
        var rms_spv = try compileZestKernelSpvMode(gpa, io, "benchmarks/gpu_kernels_src/rmsnorm.zest", rms_path, mode);
        defer rms_spv.deinit(gpa);

        try assertSpvHeaderAndCaps(saxpy_spv, false, 0);
        try assertSpvHeaderAndCaps(swiglu_spv, false, 0);
        try assertSpvHeaderAndCaps(rms_spv, true, 1);

        // Live execution smoke across all 3 checked-mode kernels.
        const n: u32 = 128;
        var arena = try GpuArena.initAlloc(&dev, 4 * @as(usize, n) * @sizeOf(f32) + 64, 16, .{});
        defer arena.deinit(&dev);
        const a_sl = try arena.alloc(f32, n);
        const b_sl = try arena.alloc(f32, n);
        const w_sl = try arena.alloc(f32, n);
        const out_sl = try arena.alloc(f32, n);
        for (0..n) |i| {
            a_sl.host[i] = @as(f32, @floatFromInt(i % 17)) * 0.25 - 2.0;
            b_sl.host[i] = @as(f32, @floatFromInt(i % 13)) * 0.5 - 3.0;
            w_sl.host[i] = 1.0;
            out_sl.host[i] = -1.0;
        }

        var p_saxpy = try dev.createComputePipeline(.{ .spirv = .{ .words = saxpy_spv.words, .entry_point = "main", .push_const_size = @sizeOf(SaxpyPush) } });
        defer dev.destroyPipeline(&p_saxpy);
        var p_swiglu = try dev.createComputePipeline(.{ .spirv = .{ .words = swiglu_spv.words, .entry_point = "main", .push_const_size = @sizeOf(SwiGluPush) } });
        defer dev.destroyPipeline(&p_swiglu);
        var p_rms = try dev.createComputePipeline(.{ .spirv = .{ .words = rms_spv.words, .entry_point = "main", .push_const_size = @sizeOf(RmsNormPush) } });
        defer dev.destroyPipeline(&p_rms);

        var cmd = try dev.beginCmd();
        try cmd.dispatch(p_saxpy, DispatchDims.linear(2), SaxpyPush{
            .x = gk.ConstGlobalSlice(f32).init(a_sl.ptr.addr, n),
            .y = gk.GlobalSlice(f32).init(b_sl.ptr.addr, n),
            .a = 2.0,
            .n = n,
        });
        try cmd.barrier(.compute_to_compute);
        try cmd.dispatch(p_swiglu, DispatchDims.linear(2), SwiGluPush{
            .gate = gk.ConstGlobalSlice(f32).init(a_sl.ptr.addr, n),
            .up = gk.ConstGlobalSlice(f32).init(b_sl.ptr.addr, n),
            .out = gk.GlobalSlice(f32).init(out_sl.ptr.addr, n),
            .n = n,
        });
        try cmd.barrier(.compute_to_compute);
        try cmd.dispatch(p_rms, DispatchDims.linear(1), RmsNormPush{
            .x = gk.ConstGlobalSlice(f32).init(out_sl.ptr.addr, n),
            .w = gk.ConstGlobalSlice(f32).init(w_sl.ptr.addr, n),
            .out = gk.GlobalSlice(f32).init(out_sl.ptr.addr, n),
            .n = n,
            .eps = 1e-5,
        });
        try dev.endCmd(&cmd);
        try dev.awaitTimeline(try dev.submit(&cmd));

        var ss: f32 = 0.0;
        var cpu_mid: [128]f32 = undefined;
        for (0..n) |i| {
            const y_exp = 2.0 * a_sl.host[i] + (@as(f32, @floatFromInt(i % 13)) * 0.5 - 3.0);
            const g = a_sl.host[i];
            const sw = (g / (1.0 + @exp(-g))) * y_exp;
            cpu_mid[i] = sw;
            ss += sw * sw;
        }
        const inv_rms = 1.0 / @sqrt(ss / @as(f32, @floatFromInt(n)) + 1e-5);
        for (0..n) |i| {
            try testing.expect(@abs(out_sl.host[i] - cpu_mid[i] * inv_rms) < 1e-5);
        }
    }
}

test "gpu-zest: negative safety tests (-fzest slice forgery/tampering, SharedBuf collision, PushRoot validation, uniformity)" {
    if (builtin.os.tag != .linux) return error.SkipZigTest;
    const gpa = testing.allocator;
    const io = testing.io;
    try std.Io.Dir.cwd().createDirPath(io, out_dir);

    const neg_cases = [_]struct {
        name: []const u8,
        src: []const u8,
        expect_substr: []const u8,
    }{
        .{
            .name = "bad_ptr_from_int.zest",
            .src =
            \\const gk = @import("std").zest.gpu.kernel;
            \\const BadPush = extern struct { addr: u64, n: u32, pad: u32 = 0 };
            \\const pc = gk.PushRoot(BadPush, "pc");
            \\export fn main() callconv(.{ .spirv_kernel = .{ .x = 64, .y = 1, .z = 1 } }) void {
            \\    const p: *f32 = @ptrFromInt(pc.field("addr"));
            \\    p.* = 1.0;
            \\}
            ,
            .expect_substr = "zest.raw.ptr_from_int",
        },
        .{
            .name = "bad_slice_init.zest",
            .src =
            \\const gk = @import("std").zest.gpu.kernel;
            \\const P = extern struct { n: u32, pad: u32 = 0 };
            \\const pc = gk.PushRoot(P, "pc");
            \\export fn main() callconv(.{ .spirv_kernel = .{ .x = 64, .y = 1, .z = 1 } }) void {
            \\    const forged = gk.GlobalSlice(f32).init(0xdead_beef_0000, pc.field("n"));
            \\    forged.store(0, 1.0);
            \\}
            ,
            .expect_substr = "zest.core.untrusted_call",
        },
        .{
            .name = "bad_const_strip_addr.zest",
            .src =
            \\const gk = @import("std").zest.gpu.kernel;
            \\const P = extern struct { x: gk.ConstGlobalSlice(f32) };
            \\const pc = gk.PushRoot(P, "pc");
            \\export fn main() callconv(.{ .spirv_kernel = .{ .x = 64, .y = 1, .z = 1 } }) void {
            \\    const x = pc.field("x");
            \\    const raw = x.addr;
            \\    _ = raw;
            \\}
            ,
            .expect_substr = "zest.core.type_wall",
        },
        .{
            .name = "bad_mutate_len.zest",
            .src =
            \\const gk = @import("std").zest.gpu.kernel;
            \\const P = extern struct { y: gk.GlobalSlice(f32) };
            \\const pc = gk.PushRoot(P, "pc");
            \\export fn main() callconv(.{ .spirv_kernel = .{ .x = 64, .y = 1, .z = 1 } }) void {
            \\    var y = pc.field("y");
            \\    y.elem_count = 9999;
            \\    y.store(0, 1.0);
            \\}
            ,
            .expect_substr = "zest.core.type_wall",
        },
        .{
            .name = "bad_slice_rt_literal.zest",
            .src =
            \\const gk = @import("std").zest.gpu.kernel;
            \\const P = extern struct { a: u64, n: u32, pad: u32 = 0 };
            \\const pc = gk.PushRoot(P, "pc");
            \\export fn main() callconv(.{ .spirv_kernel = .{ .x = 64, .y = 1, .z = 1 } }) void {
            \\    const forged: gk.GlobalSlice(f32) = .{ .addr = pc.field("a"), .elem_count = pc.field("n") };
            \\    forged.store(0, 1.0);
            \\}
            ,
            .expect_substr = "zest.core.type_wall",
        },
        .{
            .name = "bad_slice_ct_literal.zest",
            .src =
            \\const gk = @import("std").zest.gpu.kernel;
            \\export fn main() callconv(.{ .spirv_kernel = .{ .x = 64, .y = 1, .z = 1 } }) void {
            \\    const forged: gk.GlobalSlice(f32) = .{ .addr = 0x1000, .elem_count = 4 };
            \\    forged.store(0, 1.0);
            \\}
            ,
            .expect_substr = "zest.core.type_wall",
        },
        // Zig Sema rejects `@bitCast` to `extern struct` directly (before `zest_core.zig`'s
        // defense-in-depth `unsafe_cast` check is reached).
        .{
            .name = "bad_slice_bitcast.zest",
            .src =
            \\const gk = @import("std").zest.gpu.kernel;
            \\const P = extern struct { a: u64, b: u64 };
            \\const pc = gk.PushRoot(P, "pc");
            \\export fn main() callconv(.{ .spirv_kernel = .{ .x = 64, .y = 1, .z = 1 } }) void {
            \\    const raw: [2]u64 = .{ pc.field("a"), pc.field("b") };
            \\    const forged: gk.GlobalSlice(f32) = @bitCast(raw);
            \\    forged.store(0, 1.0);
            \\}
            ,
            .expect_substr = "cannot @bitCast",
        },
        .{
            .name = "bad_slice_deep_nested_ct.zest",
            .src =
            \\const gk = @import("std").zest.gpu.kernel;
            \\const S1 = struct { g: gk.GlobalSlice(f32) };
            \\const S2 = struct { x: S1 };
            \\const S3 = struct { x: S2 };
            \\const S4 = struct { x: S3 };
            \\const S5 = struct { x: S4 };
            \\const S6 = struct { x: S5 };
            \\const S7 = struct { x: S6 };
            \\const S8 = struct { x: S7 };
            \\const S9 = struct { x: S8 };
            \\export fn main() callconv(.{ .spirv_kernel = .{ .x = 64, .y = 1, .z = 1 } }) void {
            \\    const forged: S9 = .{ .x = .{ .x = .{ .x = .{ .x = .{ .x = .{ .x = .{ .x = .{ .x = .{ .g = .{ .addr = 0x1000, .elem_count = 4 } } } } } } } } } };
            \\    var s: S9 = forged;
            \\    s.x.x.x.x.x.x.x.x.g.store(0, 1.0);
            \\}
            ,
            .expect_substr = "zest.core.type_wall",
        },
        .{
            .name = "bad_slice_bytes_to_val.zest",
            .src =
            \\const std = @import("std");
            \\const gk = std.zest.gpu.kernel;
            \\const Wrap = extern struct { s: gk.GlobalSlice(f32) };
            \\export fn main() callconv(.{ .spirv_kernel = .{ .x = 64, .y = 1, .z = 1 } }) void {
            \\    const raw: [16]u8 = @splat(1);
            \\    const w = std.mem.bytesToValue(Wrap, &raw);
            \\    w.s.store(0, 1.0);
            \\}
            ,
            .expect_substr = "zest.raw.ptr_cast",
        },
        .{
            .name = "bad_pushroot_ptr.zest",
            .src =
            \\const gk = @import("std").zest.gpu.kernel;
            \\const P = extern struct { n: u32, pad: u32 = 0 };
            \\const pc = gk.PushRoot(P, "pc");
            \\export fn main() callconv(.{ .spirv_kernel = .{ .x = 64, .y = 1, .z = 1 } }) void {
            \\    const p = pc.ptr();
            \\    _ = p;
            \\}
            ,
            .expect_substr = "no member named 'ptr'",
        },
        .{
            .name = "bad_pushroot_padded.zest",
            .src =
            \\const gk = @import("std").zest.gpu.kernel;
            \\const P = extern struct { x: u64, n: u32 };
            \\const pc = gk.PushRoot(P, "pc");
            \\export fn main() callconv(.{ .spirv_kernel = .{ .x = 64, .y = 1, .z = 1 } }) void {
            \\    _ = pc.field("n");
            \\}
            ,
            .expect_substr = "no implicit trailing padding",
        },
        .{
            .name = "bad_pushroot_bool.zest",
            .src =
            \\const gk = @import("std").zest.gpu.kernel;
            \\const P = extern struct { f: bool, p0: u8 = 0, p1: u16 = 0 };
            \\const pc = gk.PushRoot(P, "pc");
            \\export fn main() callconv(.{ .spirv_kernel = .{ .x = 64, .y = 1, .z = 1 } }) void {
            \\    _ = pc.field("f");
            \\}
            ,
            .expect_substr = "POD 32/64-bit scalar",
        },
    };

    for (neg_cases) |tc| {
        const src_path = try std.fmt.allocPrint(gpa, "{s}/{s}", .{ out_dir, tc.name });
        defer gpa.free(src_path);
        const spv_path = try std.fmt.allocPrint(gpa, "{s}/{s}.spv", .{ out_dir, tc.name });
        defer gpa.free(spv_path);
        try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = src_path, .data = tc.src });
        const stderr = try runZestCompileStderr(gpa, io, src_path, spv_path, true);
        defer gpa.free(stderr);
        if (std.mem.indexOf(u8, stderr, tc.expect_substr) == null) {
            std.debug.print("case {s}: expected '{s}', got:\n{s}\n", .{ tc.name, tc.expect_substr, stderr });
            return error.MissingExpectedDiagnostic;
        }
    }

    // `std.zest.pod.readStruct`/`writeStruct` bypass checks run on `native` so slice
    // construction succeeds and `-fzest`'s `zest.core.untrusted_call` guard is exercised directly.
    const host_neg_cases = [_]struct {
        name: []const u8,
        src: []const u8,
        expect_substr: []const u8,
    }{
        .{
            .name = "bad_pod_read_struct.zest",
            .src =
            \\const std = @import("std");
            \\const gk = std.zest.gpu.kernel;
            \\const Wrap = extern struct { s: gk.GlobalSlice(f32) };
            \\fn bad(raw: []const u8) u32 {
            \\    const forged = std.zest.pod.readStruct(Wrap, raw, 0) catch return 0;
            \\    return forged.s.length();
            \\}
            \\export fn entry() u32 {
            \\    const raw: [16]u8 = @splat(0);
            \\    return bad(&raw);
            \\}
            ,
            .expect_substr = "zest.core.untrusted_call",
        },
        .{
            .name = "bad_pod_write_struct.zest",
            .src =
            \\const std = @import("std");
            \\const gk = std.zest.gpu.kernel;
            \\const P = extern struct { x: gk.ConstGlobalSlice(f32) };
            \\fn bad(cslice: gk.ConstGlobalSlice(f32), raw: []u8) void {
            \\    std.zest.pod.writeStruct(gk.ConstGlobalSlice(f32), raw, 0, cslice) catch return;
            \\}
            \\export fn entry(p: *const P) void {
            \\    var raw: [16]u8 = @splat(0);
            \\    bad(p.x, &raw);
            \\}
            ,
            .expect_substr = "zest.core.untrusted_call",
        },
    };
    for (host_neg_cases) |tc| {
        const src_path = try std.fmt.allocPrint(gpa, "{s}/{s}", .{ out_dir, tc.name });
        defer gpa.free(src_path);
        const obj_path = try std.fmt.allocPrint(gpa, "{s}/{s}.o", .{ out_dir, tc.name });
        defer gpa.free(obj_path);
        try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = src_path, .data = tc.src });
        const stderr = try runZestCompileStderrTarget(gpa, io, src_path, obj_path, "native", true);
        defer gpa.free(stderr);
        if (std.mem.indexOf(u8, stderr, tc.expect_substr) == null) {
            std.debug.print("case {s}: expected '{s}', got:\n{s}\n", .{ tc.name, tc.expect_substr, stderr });
            return error.MissingExpectedDiagnostic;
        }
    }

    // SharedBuf same-name collision with distinct element types must be rejected by lower_air.
    const dup_smem_src = out_dir ++ "/bad_shared_collision.zest";
    try std.Io.Dir.cwd().writeFile(io, .{
        .sub_path = dup_smem_src,
        .data =
        \\const gk = @import("std").zest.gpu.kernel;
        \\const s1 = gk.SharedBuf(f32, 16, "dup");
        \\const s2 = gk.SharedBuf(u32, 16, "dup");
        \\export fn main() callconv(.{ .spirv_kernel = .{ .x = 64, .y = 1, .z = 1 } }) void {
        \\    s1.store(0, 1.0);
        \\    s2.store(1, 2);
        \\}
        ,
    });
    const dup_stderr = try runZestCompileStderr(gpa, io, dup_smem_src, out_dir ++ "/bad_shared_collision.spv", false);
    defer gpa.free(dup_stderr);
    try testing.expect(std.mem.indexOf(u8, dup_stderr, "ZEST_SSA compiled (spirv)") == null);
    try testing.expect(std.mem.indexOf(u8, dup_stderr, "shared_name_collision") != null);

    // Divergent Dispatch.barrierWorkgroup() is rejected by ZestSSA `gpu_uniformity`
    // (`ZEST_SSA compiled (spirv)` absent, `DivergentWorkgroupBarrier` fallback logged;
    // `build-obj` exits 0 emitting an unlinked extern symbol on `stage2_spirv` fallback).
    const div_src = out_dir ++ "/bad_divergent_barrier.zest";
    try std.Io.Dir.cwd().writeFile(io, .{
        .sub_path = div_src,
        .data =
        \\const gk = @import("std").zest.gpu.kernel;
        \\export fn main() callconv(.{ .spirv_kernel = .{ .x = 64, .y = 1, .z = 1 } }) void {
        \\    if (gk.Dispatch.localIdX() < 32) {
        \\        gk.Dispatch.barrierWorkgroup();
        \\    }
        \\}
        ,
    });
    const div_stderr = try runZestCompileStderr(gpa, io, div_src, out_dir ++ "/bad_divergent_barrier.spv", false);
    defer gpa.free(div_stderr);
    try testing.expect(std.mem.indexOf(u8, div_stderr, "ZEST_SSA compiled (spirv)") == null);
    try testing.expect(std.mem.indexOf(u8, div_stderr, "DivergentWorkgroupBarrier") != null);
}
