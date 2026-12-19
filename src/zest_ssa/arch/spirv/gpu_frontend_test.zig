//! End-to-end Zig source -> ZIR -> AIR -> ZestSSA -> SPIR-V 1.6 -> live AMD RADV test suite.
//!
//! Compiles real plain-Zig compute kernels with `./zest-out/bin/zest build-obj
//! -target spirv64-vulkan-none -O ReleaseFast` (zero LLVM) under `ZEST_SSA_SPIRV=1`,
//! verifies SPIR-V 1.6 headers/capabilities/execution modes, and executes the
//! emitted `.spv` binaries live through `std.zest.gpu.Device`.

const std = @import("std");
const builtin = @import("builtin");
const testing = std.testing;

const gpu = std.zest.gpu;
const Device = gpu.Device;
const DevicePtr = gpu.DevicePtr;
const DispatchDims = gpu.DispatchDims;
const GpuArena = gpu.GpuArena;

const out_dir = "/home/phil/scratch/zest-work/gpu_frontend";

const SaxpyPush = extern struct {
    x_ptr: DevicePtr(f32),
    y_ptr: DevicePtr(f32),
    a: f32,
    n: u32,
};

const SwiGluPush = extern struct {
    gate_ptr: DevicePtr(f32),
    up_ptr: DevicePtr(f32),
    out_ptr: DevicePtr(f32),
    n: u32,
    pad: u32 = 0,
};

const LoopPush = extern struct {
    in_ptr: DevicePtr(f32),
    out_ptr: DevicePtr(f32),
    n: u32,
    iters: u32,
};

comptime {
    std.debug.assert(@sizeOf(SaxpyPush) == 24);
    std.debug.assert(@sizeOf(SwiGluPush) == 32);
    std.debug.assert(@sizeOf(LoopPush) == 24);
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

/// Invokes `./zest-out/bin/zest build-obj -target spirv64-vulkan-none -O ReleaseFast`
/// on `src_path`, returning aligned little-endian SPIR-V words and elapsed compile time.
fn compileKernelSpv(
    gpa: std.mem.Allocator,
    io: std.Io,
    src_path: []const u8,
    spv_path: []const u8,
    env_flag: []const u8,
) !CompileResult {
    try std.Io.Dir.cwd().createDirPath(io, out_dir);

    var env_map: std.process.Environ.Map = .init(gpa);
    defer env_map.deinit();
    try env_map.put("ZEST_SSA_SPIRV", env_flag);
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
            "-O",
            "ReleaseFast",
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
        std.debug.print("compile failed for {s} (ZEST_SSA_SPIRV={s}):\n{s}\n", .{ src_path, env_flag, res.stderr });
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

/// Attempts compilation expecting a non-zero exit code; returns stderr slice owned by caller.
fn compileKernelExpectFail(
    gpa: std.mem.Allocator,
    io: std.Io,
    src_path: []const u8,
    spv_path: []const u8,
    env_flag: []const u8,
) ![]u8 {
    try std.Io.Dir.cwd().createDirPath(io, out_dir);

    var env_map: std.process.Environ.Map = .init(gpa);
    defer env_map.deinit();
    try env_map.put("ZEST_SSA_SPIRV", env_flag);

    const emit_arg = try std.fmt.allocPrint(gpa, "-femit-bin={s}", .{spv_path});
    defer gpa.free(emit_arg);
    const cache_dir = out_dir ++ "/zig-cache";

    const res = try std.process.run(gpa, io, .{
        .argv = &.{
            "./zest-out/bin/zest",
            "build-obj",
            "-target",
            "spirv64-vulkan-none",
            "-O",
            "ReleaseFast",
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

    const exited_ok = switch (res.term) {
        .exited => |code| code == 0,
        else => false,
    };
    if (exited_ok) return error.UnexpectedCompileSuccess;
    return res.stderr;
}

/// Runs `./zest-out/bin/zest build-obj -target spirv64-vulkan-none -O ReleaseFast` with stats enabled
/// and returns stderr regardless of exit code so fallback reasons can be asserted directly.
fn runCompileStats(
    gpa: std.mem.Allocator,
    io: std.Io,
    src_path: []const u8,
    spv_path: []const u8,
    env_flag: []const u8,
) ![]u8 {
    try std.Io.Dir.cwd().createDirPath(io, out_dir);

    var env_map: std.process.Environ.Map = .init(gpa);
    defer env_map.deinit();
    try env_map.put("ZEST_SSA_SPIRV", env_flag);
    try env_map.put("ZEST_SSA_STATS", "1");

    const emit_arg = try std.fmt.allocPrint(gpa, "-femit-bin={s}", .{spv_path});
    defer gpa.free(emit_arg);
    const cache_dir = out_dir ++ "/zig-cache";

    const res = try std.process.run(gpa, io, .{
        .argv = &.{
            "./zest-out/bin/zest",
            "build-obj",
            "-target",
            "spirv64-vulkan-none",
            "-O",
            "ReleaseFast",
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
    return res.stderr;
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
        // OpExecutionMode (16) LocalSize (17): [hdr, fn_id, 17, x, y, z]
        if (op == 16 and wc == 6 and words[i + 2] == 17) {
            return .{ words[i + 3], words[i + 4], words[i + 5] };
        }
        i += wc;
    }
    return null;
}

fn benchDispatch(
    dev: *Device,
    pipe: anytype,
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

test "gpu-frontend: saxpy.zig -> ZestSSA -> SPIR-V 1.6 -> live AMD RADV N=1048576 bit-exact" {
    if (builtin.os.tag != .linux) return error.SkipZigTest;
    const gpa = testing.allocator;
    const io = testing.io;

    var compiled = try compileKernelSpv(
        gpa,
        io,
        "benchmarks/gpu_kernels_src/saxpy.zig",
        out_dir ++ "/saxpy.spv",
        "1",
    );
    defer compiled.deinit(gpa);
    const spv = compiled.words;

    try testing.expect(std.mem.indexOf(u8, compiled.stderr, "ZEST_SSA compiled (spirv)") != null);
    try testing.expectEqual(@as(u32, 0x07230203), spv[0]);
    try testing.expectEqual(@as(u32, 0x00010600), spv[1]);
    try testing.expectEqual(@as(?[3]u32, .{ 64, 1, 1 }), spirvLocalSize(spv));
    try testing.expect(spirvHasCapability(spv, 1)); // Shader
    try testing.expect(spirvHasCapability(spv, 11)); // Int64
    try testing.expect(spirvHasCapability(spv, 5347)); // PhysicalStorageBufferAddresses
    try testing.expect(!spirvHasCapability(spv, 10)); // Float64
    try testing.expect(!spirvHasCapability(spv, 39)); // Int8
    try testing.expect(!spirvHasCapability(spv, 22)); // Int16
    try testing.expect(!spirvHasCapability(spv, 61)); // GroupNonUniform

    var dev = try Device.initVulkan(gpa, .{});
    defer dev.deinit();
    const info = dev.deviceInfo();
    try testing.expect(std.mem.indexOf(u8, info.name(), "llvmpipe") == null);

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
        .spirv = .{ .words = spv, .entry_point = "main", .push_const_size = @sizeOf(SaxpyPush) },
    });
    defer dev.destroyPipeline(&pipe);

    const push: SaxpyPush = .{
        .x_ptr = x_sl.ptr,
        .y_ptr = y_sl.ptr,
        .a = a_scalar,
        .n = n,
    };

    // Correctness pass on untouched initial inputs.
    var cmd = try dev.beginCmd();
    try cmd.dispatch(pipe, DispatchDims.linear(@divCeil(n, 64)), push);
    try dev.endCmd(&cmd);
    const ticket = try dev.submit(&cmd);
    try dev.awaitTimeline(ticket);

    for (0..n) |i| {
        const y0: f32 = @as(f32, @floatFromInt(i % 997)) * 0.25 - 10.0;
        const expected: f32 = a_scalar * x_sl.host[i] + y0;
        try testing.expectEqual(@as(u32, @bitCast(expected)), @as(u32, @bitCast(y_sl.host[i])));
    }

    const avg_ns = try benchDispatch(&dev, pipe, DispatchDims.linear(@divCeil(n, 64)), push, 5, 30);
    // SAXPY reads x, reads y, writes y => 3 * N * 4 bytes.
    const bytes_touched: f64 = @floatFromInt(3 * @as(usize, n) * @sizeOf(f32));
    const eff_gbps = bytes_touched / avg_ns;
    std.debug.print(
        "\n[GPU FRONTEND] {s}: saxpy.zig N={d} ({d} words, compile={d:.1} ms, avg_us={d:.1}, eff_bw={d:.2} GB/s) 100% bit-exact!\n",
        .{ info.name(), n, spv.len, compiled.compile_ms, avg_ns / 1000.0, eff_gbps },
    );
}

test "gpu-frontend: swiglu.zig -> ZestSSA -> SPIR-V 1.6 -> live AMD RADV N=360448" {
    if (builtin.os.tag != .linux) return error.SkipZigTest;
    const gpa = testing.allocator;
    const io = testing.io;

    var compiled = try compileKernelSpv(
        gpa,
        io,
        "benchmarks/gpu_kernels_src/swiglu.zig",
        out_dir ++ "/swiglu.spv",
        "1",
    );
    defer compiled.deinit(gpa);
    const spv = compiled.words;

    try testing.expect(std.mem.indexOf(u8, compiled.stderr, "ZEST_SSA compiled (spirv)") != null);
    try testing.expectEqual(@as(u32, 0x07230203), spv[0]);
    try testing.expectEqual(@as(u32, 0x00010600), spv[1]);
    try testing.expectEqual(@as(?[3]u32, .{ 64, 1, 1 }), spirvLocalSize(spv));
    try testing.expect(!spirvHasCapability(spv, 10)); // Float64
    try testing.expect(!spirvHasCapability(spv, 61)); // GroupNonUniform

    var dev = try Device.initVulkan(gpa, .{});
    defer dev.deinit();
    const info = dev.deviceInfo();
    try testing.expect(std.mem.indexOf(u8, info.name(), "llvmpipe") == null);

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
        .spirv = .{ .words = spv, .entry_point = "main", .push_const_size = @sizeOf(SwiGluPush) },
    });
    defer dev.destroyPipeline(&pipe);

    const push: SwiGluPush = .{
        .gate_ptr = gate_sl.ptr,
        .up_ptr = up_sl.ptr,
        .out_ptr = out_sl.ptr,
        .n = n,
    };

    const avg_ns = try benchDispatch(&dev, pipe, DispatchDims.linear(@divCeil(n, 64)), push, 5, 30);
    const bytes_touched: f64 = @floatFromInt(3 * @as(usize, n) * @sizeOf(f32));
    const eff_gbps = bytes_touched / avg_ns;

    var max_err: f32 = 0.0;
    for (0..n) |i| {
        const g: f32 = gate_sl.host[i];
        const expected: f32 = (g / (1.0 + @exp(-g))) * up_sl.host[i];
        const err = @abs(out_sl.host[i] - expected);
        if (err > max_err) max_err = err;
        try testing.expect(err < 2e-6);
    }
    std.debug.print(
        "[GPU FRONTEND] {s}: swiglu.zig N={d} ({d} words, compile={d:.1} ms, avg_us={d:.1}, eff_bw={d:.2} GB/s, max_err={e:.2})\n",
        .{ info.name(), n, spv.len, compiled.compile_ms, avg_ns / 1000.0, eff_gbps, max_err },
    );
}

test "gpu-frontend: custom workgroup size, named entry, @sqrt loop, and multi-export guard" {
    if (builtin.os.tag != .linux) return error.SkipZigTest;
    const gpa = testing.allocator;
    const io = testing.io;
    try std.Io.Dir.cwd().createDirPath(io, out_dir);

    // 1. Named entry point with LocalSize 128x1x1 + loop + @sqrt.
    const loop_src = out_dir ++ "/sqrt_loop.zig";
    try std.Io.Dir.cwd().writeFile(io, .{
        .sub_path = loop_src,
        .data =
        \\const LoopPush = extern struct {
        \\    in_ptr: [*]addrspace(.physical_storage_buffer) const f32,
        \\    out_ptr: [*]addrspace(.physical_storage_buffer) f32,
        \\    n: u32,
        \\    iters: u32,
        \\};
        \\const pc = @extern(*addrspace(.push_constant) const LoopPush, .{ .name = "pc" });
        \\export fn sqrt_loop() callconv(.{ .spirv_kernel = .{ .x = 128, .y = 1, .z = 1 } }) void {
        \\    const idx = @workGroupId(0) * @workGroupSize(0) + @workItemId(0);
        \\    if (idx >= pc.n) return;
        \\    var v = pc.in_ptr[idx];
        \\    var k: u32 = 0;
        \\    while (k < pc.iters) : (k += 1) {
        \\        v = @sqrt(v + 1.0);
        \\    }
        \\    pc.out_ptr[idx] = v;
        \\}
        ,
    });

    var compiled = try compileKernelSpv(gpa, io, loop_src, out_dir ++ "/sqrt_loop.spv", "1");
    defer compiled.deinit(gpa);
    const spv = compiled.words;
    try testing.expect(std.mem.indexOf(u8, compiled.stderr, "ZEST_SSA compiled (spirv)") != null);
    try testing.expectEqual(@as(?[3]u32, .{ 128, 1, 1 }), spirvLocalSize(spv));

    var dev = try Device.initVulkan(gpa, .{});
    defer dev.deinit();
    const n: u32 = 4096;
    const iters: u32 = 8;
    var arena = try GpuArena.initAlloc(&dev, 2 * @as(usize, n) * @sizeOf(f32), 16, .{});
    defer arena.deinit(&dev);
    const in_sl = try arena.alloc(f32, n);
    const out_sl = try arena.alloc(f32, n);
    for (0..n) |i| in_sl.host[i] = @as(f32, @floatFromInt(i)) * 0.25 + 1.0;

    var pipe = try dev.createComputePipeline(.{
        .spirv = .{ .words = spv, .entry_point = "sqrt_loop", .push_const_size = @sizeOf(LoopPush) },
    });
    defer dev.destroyPipeline(&pipe);

    var cmd = try dev.beginCmd();
    try cmd.dispatch(pipe, DispatchDims.linear(@divCeil(n, 128)), LoopPush{
        .in_ptr = in_sl.ptr,
        .out_ptr = out_sl.ptr,
        .n = n,
        .iters = iters,
    });
    try dev.endCmd(&cmd);
    const ticket = try dev.submit(&cmd);
    try dev.awaitTimeline(ticket);

    for (0..n) |i| {
        var expected = in_sl.host[i];
        for (0..iters) |_| expected = @sqrt(expected + 1.0);
        try testing.expect(@abs(out_sl.host[i] - expected) < 1e-5);
    }

    // 2. Multi-export module under ZEST_SSA_SPIRV=1 must fail loudly rather than emit a corrupt binary.
    const multi_src = out_dir ++ "/multi_kernel.zig";
    try std.Io.Dir.cwd().writeFile(io, .{
        .sub_path = multi_src,
        .data =
        \\export fn k1() callconv(.{ .spirv_kernel = .{ .x = 64, .y = 1, .z = 1 } }) void {}
        \\export fn k2() callconv(.{ .spirv_kernel = .{ .x = 64, .y = 1, .z = 1 } }) void {}
        ,
    });
    const stderr_multi = try compileKernelExpectFail(gpa, io, multi_src, out_dir ++ "/multi_kernel.spv", "1");
    defer gpa.free(stderr_multi);
    try testing.expect(std.mem.indexOf(u8, stderr_multi, "ZEST_SSA_SPIRV=1") != null);

    // 3. With ZEST_SSA_SPIRV=0, stage2_spirv compiles multi-export cleanly.
    var fallback = try compileKernelSpv(gpa, io, multi_src, out_dir ++ "/multi_kernel_fb.spv", "0");
    defer fallback.deinit(gpa);
    try testing.expectEqual(@as(u32, 0x07230203), fallback.words[0]);

    // 4. Dual push_constant externs must fall back cleanly instead of aliasing both to offset 0.
    const dual_pc_src = out_dir ++ "/dual_pc.zig";
    try std.Io.Dir.cwd().writeFile(io, .{
        .sub_path = dual_pc_src,
        .data =
        \\const PcA = extern struct { out_ptr: [*]addrspace(.physical_storage_buffer) u32, a: u32, pad: u32 = 0 };
        \\const PcB = extern struct { b: u32, pad: u32 = 0 };
        \\const pc_a = @extern(*addrspace(.push_constant) const PcA, .{ .name = "pc_a" });
        \\const pc_b = @extern(*addrspace(.push_constant) const PcB, .{ .name = "pc_b" });
        \\export fn main() callconv(.{ .spirv_kernel = .{ .x = 64, .y = 1, .z = 1 } }) void {
        \\    pc_a.out_ptr[0] = pc_a.a + pc_b.b;
        \\}
        ,
    });
    const dual_stderr = try runCompileStats(gpa, io, dual_pc_src, out_dir ++ "/dual_pc.spv", "1");
    defer gpa.free(dual_stderr);
    try testing.expect(std.mem.indexOf(u8, dual_stderr, "ZEST_SSA compiled (spirv)") == null);
    try testing.expect(std.mem.indexOf(u8, dual_stderr, "multiple_push_const_navs") != null);

    // 5. Sub-word `bool` push-constant field must fall back cleanly (rejects unmasked `.i1` load).
    const bool_pc_src = out_dir ++ "/bool_pc.zig";
    try std.Io.Dir.cwd().writeFile(io, .{
        .sub_path = bool_pc_src,
        .data =
        \\const BoolPc = extern struct { out_ptr: [*]addrspace(.physical_storage_buffer) u32, flag: bool };
        \\const pc = @extern(*addrspace(.push_constant) const BoolPc, .{ .name = "pc" });
        \\export fn main() callconv(.{ .spirv_kernel = .{ .x = 64, .y = 1, .z = 1 } }) void {
        \\    pc.out_ptr[0] = @intFromBool(pc.flag);
        \\}
        ,
    });
    const bool_stderr = try runCompileStats(gpa, io, bool_pc_src, out_dir ++ "/bool_pc.spv", "1");
    defer gpa.free(bool_stderr);
    try testing.expect(std.mem.indexOf(u8, bool_stderr, "ZEST_SSA compiled (spirv)") == null);
    try testing.expect(std.mem.indexOf(u8, bool_stderr, "push_const_load_ty") != null);
}
