//! Live AMD RADV test suite for `gpu_graph.zig`: flat DoD `ComputeGraph` (`UOp` arena +
//! hash-consing CSE), `rangeify` zero-copy views, `redomap` single-pass reductions, and
//! `BEAM`-lite live autotuning with BLAKE3 schedule caching.
//!
//! Why: Verifies end-to-end lowering from high-level lazy tensor DAGs directly through
//! `ZestSSA -> verify -> gvn -> licm -> gpu_uniformity -> emit_spv -> std.zest.gpu` on real
//! Vulkan 1.4 hardware with zero intermediate DRAM buffers and zero leaks under
//! `std.testing.allocator`.

const std = @import("std");
const builtin = @import("builtin");
const testing = std.testing;

const gpu = std.zest.gpu;
const Device = gpu.Device;
const DevicePtr = gpu.DevicePtr;
const GpuArena = gpu.GpuArena;

const gpu_graph = @import("../../gpu_graph.zig");
const ComputeGraph = gpu_graph.ComputeGraph;
const Shape = gpu_graph.Shape;
const Schedule = gpu_graph.Schedule;
const BeamCache = gpu_graph.BeamCache;

fn nowNs() u64 {
    var ts: std.os.linux.timespec = undefined;
    _ = std.os.linux.clock_gettime(.MONOTONIC, &ts);
    return @as(u64, @intCast(ts.sec)) * 1_000_000_000 + @as(u64, @intCast(ts.nsec));
}

fn benchDispatch(
    dev: *Device,
    pipe: gpu.Pipeline,
    grid: gpu.DispatchDims,
    push_bytes: []const u8,
    warmup: usize,
    iters: usize,
) !f64 {
    for (0..warmup) |_| {
        var cmd = try dev.beginCmd();
        try cmd.dispatchBytes(pipe, grid, push_bytes);
        try dev.endCmd(&cmd);
        try dev.awaitTimeline(try dev.submit(&cmd));
    }
    const t0 = nowNs();
    for (0..iters) |_| {
        var cmd = try dev.beginCmd();
        try cmd.dispatchBytes(pipe, grid, push_bytes);
        try dev.endCmd(&cmd);
        try dev.awaitTimeline(try dev.submit(&cmd));
    }
    return @as(f64, @floatFromInt(nowNs() - t0)) / @as(f64, @floatFromInt(iters));
}

test "gpu-graph: hash-consing CSE deduplication and shape/schedule validation guards" {
    const gpa = testing.allocator;
    var g = ComputeGraph.init();
    defer g.deinit(gpa);

    const a = try g.input(gpa, 0, Shape.d1(1024));
    const b = try g.input(gpa, 1, Shape.d1(1024));
    const a_dup = try g.input(gpa, 0, Shape.d1(1024));
    try testing.expectEqual(a, a_dup);

    const sum1 = try g.add(gpa, a, b);
    const sum2 = try g.add(gpa, a, b);
    try testing.expectEqual(sum1, sum2);

    // Non-commutative operand order must stay distinct.
    const sub1 = try g.sub(gpa, a, b);
    const sub2 = try g.sub(gpa, b, a);
    try testing.expect(sub1 != sub2);

    // Signed zeros have distinct IEEE-754 bit patterns and must not coalesce.
    const pzero = try g.constF32(gpa, 0.0);
    const nzero = try g.constF32(gpa, -0.0);
    try testing.expect(pzero != nzero);

    // Scalar broadcasts cleanly with 1D/2D tensors.
    const scaled = try g.mul(gpa, sum1, try g.constF32(gpa, 2.0));
    try testing.expectEqual(Shape.d1(1024), g.shapeOf(scaled));

    // Shape validation guards.
    const c_bad = try g.input(gpa, 2, Shape.d1(512));
    try testing.expectError(error.ShapeMismatch, g.add(gpa, a, c_bad));
    try testing.expectError(error.InvalidShape, g.input(gpa, 3, Shape.d1(0)));
    try testing.expectError(error.InvalidShape, g.input(gpa, 4, Shape.d2(65536, 65536)));
    try testing.expectError(error.InvalidShape, g.transpose2d(gpa, a));
    try testing.expectError(error.InvalidShape, g.reshape(gpa, a, Shape.d2(3, 5)));
    try testing.expectError(error.InvalidShape, g.broadcastRow(gpa, a, 0));
    try testing.expectError(error.InvalidShape, g.broadcastCol(gpa, a, 0));
    try testing.expectError(error.InvalidShape, g.reduceSumRow(gpa, a));
    try testing.expectError(error.InvalidShape, g.reduceMaxRow(gpa, a));

    const m = try g.input(gpa, 5, Shape.d2(8, 16));
    try testing.expectError(error.InvalidShape, g.broadcastRow(gpa, m, 4));
    try testing.expectError(error.InvalidShape, g.broadcastCol(gpa, m, 4));
    try testing.expectError(error.ShapeMismatch, g.add(gpa, a, m));

    // Valid transpose/broadcast/reshape/reduction shapes.
    const mt = try g.transpose2d(gpa, m);
    try testing.expectEqual(Shape.d2(16, 8), g.shapeOf(mt));
    const mr = try g.reshape(gpa, m, Shape.d1(128));
    try testing.expectEqual(Shape.d1(128), g.shapeOf(mr));
    const red = try g.reduceSumRow(gpa, m);
    try testing.expectEqual(Shape.d1(8), g.shapeOf(red));

    // Multi-stage fusion (consuming a reduction inside an elementwise/reduction op) is rejected.
    const bad_fuse = try g.mul(gpa, red, try g.constF32(gpa, 2.0));
    try testing.expectError(error.UnsupportedFusion, gpu_graph.compileToSpirv(gpa, &g, bad_fuse, .{}));

    // Invalid schedule guards.
    try testing.expectError(error.InvalidSchedule, gpu_graph.compileToSpirv(gpa, &g, sum1, .{ .workgroup_size = 32, .unroll_x = 1 }));
    try testing.expectError(error.InvalidSchedule, gpu_graph.compileToSpirv(gpa, &g, sum1, .{ .workgroup_size = 64, .unroll_x = 3 }));

    // BLAKE3 key determinism & sensitivity to topology and device IDs.
    const k1 = try gpu_graph.computeCacheKey(gpa, &g, sum1, 0x1002, 0x1638);
    const k2 = try gpu_graph.computeCacheKey(gpa, &g, sum1, 0x1002, 0x1638);
    const k_dev = try gpu_graph.computeCacheKey(gpa, &g, sum1, 0x1002, 0x164C);
    const k_op = try gpu_graph.computeCacheKey(gpa, &g, sub1, 0x1002, 0x1638);
    try testing.expectEqualSlices(u8, &k1, &k2);
    try testing.expect(!std.mem.eql(u8, &k1, &k_dev));
    try testing.expect(!std.mem.eql(u8, &k1, &k_op));

    // Finding 3: duplicate buf_idx with differing shapes must fail on compileToSpirv.
    var g_alias = ComputeGraph.init();
    defer g_alias.deinit(gpa);
    const v16 = try g_alias.input(gpa, 0, Shape.d1(16));
    const m64x16 = try g_alias.input(gpa, 0, Shape.d2(64, 16));
    const alias_sink = try g_alias.add(gpa, m64x16, try g_alias.broadcastRow(gpa, v16, 64));
    try testing.expectError(error.ShapeMismatch, gpu_graph.compileToSpirv(gpa, &g_alias, alias_sink, .{}));

    // Finding 2: huge row width near maxInt(u32) must use i64 loop induction (no u32 wraparound).
    var g_huge = ComputeGraph.init();
    defer g_huge.deinit(gpa);
    const huge_in = try g_huge.input(gpa, 0, Shape.d2(1, std.math.maxInt(u32)));
    const huge_sink = try g_huge.reduceSumRow(gpa, huge_in);
    var huge_ir = try gpu_graph.lowerToIr(gpa, &g_huge, huge_sink, .{ .workgroup_size = 256 });
    defer huge_ir.deinit(gpa);
    var saw_i64_ult = false;
    for (huge_ir.insts.items) |inst| {
        if (inst.op == .icmp and inst.data.icmp.cond == .ult and huge_ir.instConst(inst.data.icmp.a).ty == .i64) {
            saw_i64_ult = true;
            break;
        }
    }
    try testing.expect(saw_i64_ult);

    // Finding 7: CSE hit at 75% load factor (12 nodes in 16 slots) must not trigger rehash.
    var g_load = ComputeGraph.init();
    defer g_load.deinit(gpa);
    const base_in = try g_load.input(gpa, 0, Shape.d1(8));
    for (1..12) |idx| {
        _ = try g_load.input(gpa, @intCast(idx), Shape.d1(8));
    }
    try testing.expectEqual(@as(usize, 12), g_load.nodes.items.len);
    const cap_before = g_load.table.len;
    const dup_hit = try g_load.input(gpa, 0, Shape.d1(8));
    try testing.expectEqual(base_in, dup_hit);
    try testing.expectEqual(cap_before, g_load.table.len);
}

test "gpu-graph: live AMD RADV fused SwiGLU + residual + scale N=524288" {
    if (builtin.os.tag != .linux) return error.SkipZigTest;
    const gpa = testing.allocator;

    const n: u32 = 524_288;
    var g = ComputeGraph.init();
    defer g.deinit(gpa);

    const gate = try g.input(gpa, 0, Shape.d1(n));
    const up = try g.input(gpa, 1, Shape.d1(n));
    const residual = try g.input(gpa, 2, Shape.d1(n));
    const scale = try g.input(gpa, 3, Shape.d1(n));
    const sg = try g.silu(gpa, gate);
    const prod = try g.mul(gpa, sg, up);
    const added = try g.add(gpa, prod, residual);
    const sink = try g.mul(gpa, added, scale);

    var kernel = try gpu_graph.compileToSpirv(gpa, &g, sink, .{ .workgroup_size = 64, .unroll_x = 2 });
    defer kernel.deinit(gpa);

    var dev = try Device.initVulkan(gpa, .{});
    defer dev.deinit();

    const slab_bytes: usize = 5 * @as(usize, n) * @sizeOf(f32) + 64;
    var arena = try GpuArena.initAlloc(&dev, slab_bytes, 16, .{});
    defer arena.deinit(&dev);

    const gate_sl = try arena.alloc(f32, n);
    const up_sl = try arena.alloc(f32, n);
    const res_sl = try arena.alloc(f32, n);
    const scale_sl = try arena.alloc(f32, n);
    const out_sl = try arena.alloc(f32, n);

    var rng = std.Random.DefaultPrng.init(0x571610_42);
    const rand = rng.random();
    for (0..n) |i| {
        gate_sl.host[i] = @as(f32, @floatFromInt(rand.intRangeAtMost(i32, -400, 400))) * 0.01;
        up_sl.host[i] = @as(f32, @floatFromInt(rand.intRangeAtMost(i32, -100, 100))) * 0.01;
        res_sl.host[i] = @as(f32, @floatFromInt(rand.intRangeAtMost(i32, -100, 100))) * 0.01;
        scale_sl.host[i] = @as(f32, @floatFromInt(rand.intRangeAtMost(i32, 10, 100))) * 0.01;
    }
    @memset(out_sl.host, -999.0);

    var pipe = try dev.createComputePipeline(.{
        .spirv = .{ .words = kernel.words, .entry_point = "main", .push_const_size = kernel.meta.push_const_size },
    });
    defer dev.destroyPipeline(&pipe);

    var pc_buf: [gpu_graph.max_push_const_bytes]u8 = undefined;
    const in_ptrs = [_]DevicePtr(f32){ gate_sl.ptr, up_sl.ptr, res_sl.ptr, scale_sl.ptr };
    const pc_bytes = try kernel.meta.writePushConstants(&pc_buf, &in_ptrs, out_sl.ptr);
    const avg_ns = try benchDispatch(&dev, pipe, kernel.meta.dispatchGrid(), pc_bytes, 5, 25);
    const bytes_touched: f64 = @floatFromInt(5 * @as(usize, n) * @sizeOf(f32));
    const eff_gbps = bytes_touched / avg_ns;

    var max_err: f32 = 0.0;
    for (0..n) |i| {
        const gv = gate_sl.host[i];
        const silu_ref = gv / (1.0 + @exp(-gv));
        const ref = (silu_ref * up_sl.host[i] + res_sl.host[i]) * scale_sl.host[i];
        const err = @abs(out_sl.host[i] - ref);
        if (err > max_err) max_err = err;
        try testing.expect(err < 2e-6);
    }

    std.debug.print(
        "\n[GPU GRAPH] fused_swiglu_res_scale N={d} ({d} words): compile_us={d:.1}, kernel_us={d:.1}, bw={d:.2} GB/s, max_err={e:.2}\n",
        .{ n, kernel.words.len, kernel.meta.compile_us, avg_ns / 1000.0, eff_gbps, max_err },
    );
}

test "gpu-graph: live AMD RADV zero-copy transpose2d + broadcast_row bias add 256x512" {
    if (builtin.os.tag != .linux) return error.SkipZigTest;
    const gpa = testing.allocator;

    const rows: u32 = 256;
    const cols: u32 = 512;
    const total: usize = @as(usize, rows) * cols;

    var g = ComputeGraph.init();
    defer g.deinit(gpa);

    const a = try g.input(gpa, 0, Shape.d2(cols, rows));
    const bias = try g.input(gpa, 1, Shape.d1(cols));
    const at = try g.transpose2d(gpa, a);
    const b_row = try g.broadcastRow(gpa, bias, rows);
    const sink = try g.add(gpa, at, b_row);

    var kernel = try gpu_graph.compileToSpirv(gpa, &g, sink, .{ .workgroup_size = 64, .unroll_x = 1 });
    defer kernel.deinit(gpa);

    var dev = try Device.initVulkan(gpa, .{});
    defer dev.deinit();

    const slab_bytes: usize = (2 * total + cols) * @sizeOf(f32) + 64;
    var arena = try GpuArena.initAlloc(&dev, slab_bytes, 16, .{});
    defer arena.deinit(&dev);

    const a_sl = try arena.alloc(f32, total);
    const bias_sl = try arena.alloc(f32, cols);
    const out_sl = try arena.alloc(f32, total);

    var rng = std.Random.DefaultPrng.init(0x72A115_00);
    const rand = rng.random();
    for (0..total) |i| {
        a_sl.host[i] = @as(f32, @floatFromInt(rand.intRangeAtMost(i32, -512, 512))) * 0.03125;
    }
    for (0..cols) |c| {
        bias_sl.host[c] = @as(f32, @floatFromInt(rand.intRangeAtMost(i32, -128, 128))) * 0.0625;
    }
    @memset(out_sl.host, -999.0);

    var pipe = try dev.createComputePipeline(.{
        .spirv = .{ .words = kernel.words, .entry_point = "main", .push_const_size = kernel.meta.push_const_size },
    });
    defer dev.destroyPipeline(&pipe);

    var pc_buf: [gpu_graph.max_push_const_bytes]u8 = undefined;
    const in_ptrs = [_]DevicePtr(f32){ a_sl.ptr, bias_sl.ptr };
    const pc_bytes = try kernel.meta.writePushConstants(&pc_buf, &in_ptrs, out_sl.ptr);
    const avg_ns = try benchDispatch(&dev, pipe, kernel.meta.dispatchGrid(), pc_bytes, 3, 15);
    const bytes_touched: f64 = @floatFromInt((2 * total + cols) * @sizeOf(f32));

    for (0..rows) |r| {
        for (0..cols) |c| {
            const ref: f32 = a_sl.host[c * rows + r] + bias_sl.host[c];
            try testing.expectEqual(@as(u32, @bitCast(ref)), @as(u32, @bitCast(out_sl.host[r * cols + c])));
        }
    }

    std.debug.print(
        "[GPU GRAPH] transpose2d+bias {d}x{d} ({d} words): compile_us={d:.1}, kernel_us={d:.1}, bw={d:.2} GB/s (bit-exact)\n",
        .{ rows, cols, kernel.words.len, kernel.meta.compile_us, avg_ns / 1000.0, bytes_touched / avg_ns },
    );
}

test "gpu-graph: live AMD RADV fused redomap sum(x*x) and max(x-bias) rows=64 cols=2048" {
    if (builtin.os.tag != .linux) return error.SkipZigTest;
    const gpa = testing.allocator;

    const rows: u32 = 64;
    const cols: u32 = 2048;
    const total: usize = @as(usize, rows) * cols;

    var g = ComputeGraph.init();
    defer g.deinit(gpa);

    const x = try g.input(gpa, 0, Shape.d2(rows, cols));
    const bias = try g.input(gpa, 1, Shape.d1(cols));
    const x_sq = try g.mul(gpa, x, x);
    const sum_sink = try g.reduceSumRow(gpa, x_sq);
    const diff = try g.sub(gpa, x, try g.broadcastRow(gpa, bias, rows));
    const max_sink = try g.reduceMaxRow(gpa, diff);

    var sum_kernel = try gpu_graph.compileToSpirv(gpa, &g, sum_sink, .{ .workgroup_size = 256 });
    defer sum_kernel.deinit(gpa);
    var max_kernel = try gpu_graph.compileToSpirv(gpa, &g, max_sink, .{ .workgroup_size = 128 });
    defer max_kernel.deinit(gpa);

    var dev = try Device.initVulkan(gpa, .{});
    defer dev.deinit();

    const slab_bytes: usize = (total + cols + 2 * rows) * @sizeOf(f32) + 64;
    var arena = try GpuArena.initAlloc(&dev, slab_bytes, 16, .{});
    defer arena.deinit(&dev);

    const x_sl = try arena.alloc(f32, total);
    const bias_sl = try arena.alloc(f32, cols);
    const sum_out = try arena.alloc(f32, rows);
    const max_out = try arena.alloc(f32, rows);

    var rng = std.Random.DefaultPrng.init(0x9ED0_34F1);
    const rand = rng.random();
    for (0..total) |i| {
        x_sl.host[i] = @as(f32, @floatFromInt(rand.intRangeAtMost(i32, -50, 50))) * 0.01;
    }
    for (0..cols) |c| {
        bias_sl.host[c] = @as(f32, @floatFromInt(rand.intRangeAtMost(i32, -100, 100))) * 0.01;
    }
    @memset(sum_out.host, -999.0);
    @memset(max_out.host, -999.0);

    var sum_pipe = try dev.createComputePipeline(.{
        .spirv = .{ .words = sum_kernel.words, .entry_point = "main", .push_const_size = sum_kernel.meta.push_const_size },
    });
    defer dev.destroyPipeline(&sum_pipe);

    var max_pipe = try dev.createComputePipeline(.{
        .spirv = .{ .words = max_kernel.words, .entry_point = "main", .push_const_size = max_kernel.meta.push_const_size },
    });
    defer dev.destroyPipeline(&max_pipe);

    var pc_buf: [gpu_graph.max_push_const_bytes]u8 = undefined;
    const in_ptrs = [_]DevicePtr(f32){ x_sl.ptr, bias_sl.ptr };

    const sum_pc = try sum_kernel.meta.writePushConstants(&pc_buf, &in_ptrs, sum_out.ptr);
    const sum_ns = try benchDispatch(&dev, sum_pipe, sum_kernel.meta.dispatchGrid(), sum_pc, 5, 25);

    const max_pc = try max_kernel.meta.writePushConstants(&pc_buf, &in_ptrs, max_out.ptr);
    const max_ns = try benchDispatch(&dev, max_pipe, max_kernel.meta.dispatchGrid(), max_pc, 5, 25);

    var sum_max_err: f32 = 0.0;
    var max_max_err: f32 = 0.0;
    for (0..rows) |r| {
        var ref_sum: f64 = 0.0;
        var ref_max: f32 = -std.math.inf(f32);
        const base = r * cols;
        for (0..cols) |c| {
            const xv = x_sl.host[base + c];
            ref_sum += @as(f64, xv) * @as(f64, xv);
            const d = xv - bias_sl.host[c];
            if (d > ref_max) ref_max = d;
        }
        const s_err = @abs(sum_out.host[r] - @as(f32, @floatCast(ref_sum)));
        const m_err = @abs(max_out.host[r] - ref_max);
        if (s_err > sum_max_err) sum_max_err = s_err;
        if (m_err > max_max_err) max_max_err = m_err;
        if (s_err >= 1e-4 or m_err >= 1e-4) {
            std.debug.print(
                "\n[REDOMAP MISMATCH] row={d} sum_gpu={d:.6} sum_cpu={d:.6} s_err={e:.2} max_gpu={d:.6} max_cpu={d:.6} m_err={e:.2}\n",
                .{ r, sum_out.host[r], ref_sum, s_err, max_out.host[r], ref_max, m_err },
            );
        }
        try testing.expect(s_err < 1e-4);
        try testing.expect(m_err < 1e-4);
    }

    const sum_bytes: f64 = @floatFromInt((total + rows) * @sizeOf(f32));
    const max_bytes: f64 = @floatFromInt((total + cols + rows) * @sizeOf(f32));
    std.debug.print(
        "[GPU GRAPH] redomap sum(x*x) {d}x{d} wg=256: compile_us={d:.1}, kernel_us={d:.1}, bw={d:.2} GB/s, max_err={e:.2}\n",
        .{ rows, cols, sum_kernel.meta.compile_us, sum_ns / 1000.0, sum_bytes / sum_ns, sum_max_err },
    );
    std.debug.print(
        "[GPU GRAPH] redomap max(x-bias) {d}x{d} wg=128: compile_us={d:.1}, kernel_us={d:.1}, bw={d:.2} GB/s, max_err={e:.2}\n",
        .{ rows, cols, max_kernel.meta.compile_us, max_ns / 1000.0, max_bytes / max_ns, max_max_err },
    );
}

test "gpu-graph: live AMD RADV BEAM-lite autotuner + BLAKE3 cache hit on 1M fused graph" {
    if (builtin.os.tag != .linux) return error.SkipZigTest;
    const gpa = testing.allocator;

    const n: u32 = 1_048_576;
    var g = ComputeGraph.init();
    defer g.deinit(gpa);

    const a = try g.input(gpa, 0, Shape.d1(n));
    const b = try g.input(gpa, 1, Shape.d1(n));
    const c = try g.input(gpa, 2, Shape.d1(n));
    const d = try g.input(gpa, 3, Shape.d1(n));
    const ab = try g.mul(gpa, a, b);
    const abc = try g.add(gpa, ab, c);
    const sink = try g.sub(gpa, abc, d);

    var dev = try Device.initVulkan(gpa, .{});
    defer dev.deinit();

    const slab_bytes: usize = 5 * @as(usize, n) * @sizeOf(f32) + 64;
    var arena = try GpuArena.initAlloc(&dev, slab_bytes, 16, .{});
    defer arena.deinit(&dev);

    const a_sl = try arena.alloc(f32, n);
    const b_sl = try arena.alloc(f32, n);
    const c_sl = try arena.alloc(f32, n);
    const d_sl = try arena.alloc(f32, n);
    const out_sl = try arena.alloc(f32, n);

    var rng = std.Random.DefaultPrng.init(0xBE43_1337);
    const rand = rng.random();
    for (0..n) |i| {
        a_sl.host[i] = @as(f32, @floatFromInt(rand.intRangeAtMost(i32, -256, 256))) * 0.03125;
        b_sl.host[i] = @as(f32, @floatFromInt(rand.intRangeAtMost(i32, -256, 256))) * 0.03125;
        c_sl.host[i] = @as(f32, @floatFromInt(rand.intRangeAtMost(i32, -256, 256))) * 0.03125;
        d_sl.host[i] = @as(f32, @floatFromInt(rand.intRangeAtMost(i32, -256, 256))) * 0.03125;
    }
    @memset(out_sl.host, -999.0);

    const candidates = [_]Schedule{
        .{ .workgroup_size = 64, .unroll_x = 1 },
        .{ .workgroup_size = 64, .unroll_x = 2 },
        .{ .workgroup_size = 64, .unroll_x = 4 },
        .{ .workgroup_size = 128, .unroll_x = 2 },
        .{ .workgroup_size = 256, .unroll_x = 4 },
    };
    const in_ptrs = [_]DevicePtr(f32){ a_sl.ptr, b_sl.ptr, c_sl.ptr, d_sl.ptr };

    var cache = BeamCache.init();
    defer cache.deinit(gpa);

    var res1 = try gpu_graph.beamTune(gpa, &dev, &cache, &g, sink, &in_ptrs, out_sl.ptr, &candidates);
    defer res1.deinit(gpa);
    try testing.expect(!res1.cache_hit);
    try testing.expectEqual(candidates.len, res1.timings_us.len);

    // Verify bit-exact parity against CPU.
    for (0..n) |i| {
        const ref: f32 = (a_sl.host[i] * b_sl.host[i] + c_sl.host[i]) - d_sl.host[i];
        try testing.expectEqual(@as(u32, @bitCast(ref)), @as(u32, @bitCast(out_sl.host[i])));
    }

    const bytes_touched: f64 = @floatFromInt(5 * @as(usize, n) * @sizeOf(f32));
    std.debug.print("[BEAM-LITE] N={d} fused (a*b+c-d) candidates:\n", .{n});
    for (candidates, res1.timings_us) |cand, us| {
        std.debug.print(
            "  wg={d:3} unroll_x={d}: {d:.1} us ({d:.2} GB/s)\n",
            .{ cand.workgroup_size, cand.unroll_x, us, bytes_touched / (us * 1000.0) },
        );
    }
    std.debug.print(
        "  WINNER: wg={d} unroll_x={d} (key[0..4]={x:0>2}{x:0>2}{x:0>2}{x:0>2})\n",
        .{ res1.winner.workgroup_size, res1.winner.unroll_x, res1.key[0], res1.key[1], res1.key[2], res1.key[3] },
    );

    // Second call must hit BeamCache in nanoseconds without re-benchmarking.
    const t0 = nowNs();
    var res2 = try gpu_graph.beamTune(gpa, &dev, &cache, &g, sink, &in_ptrs, out_sl.ptr, &candidates);
    defer res2.deinit(gpa);
    const hit_ns = nowNs() - t0;
    try testing.expect(res2.cache_hit);
    try testing.expectEqual(res1.winner, res2.winner);
    try testing.expectEqualSlices(u8, &res1.key, &res2.key);
    std.debug.print("  CACHE HIT: {d} ns\n", .{hit_ns});
}

test "gpu-graph: adversarial regressions (tails, views, ops, redomap edges, beamTune guards)" {
    if (builtin.os.tag != .linux) return error.SkipZigTest;
    const gpa = testing.allocator;

    var dev = try Device.initVulkan(gpa, .{});
    defer dev.deinit();

    // Finding 1: non-multiple unroll_x tail paths (N=1, 5, 1023 with unroll_x=2, 4).
    inline for (.{ 1, 5, 1023 }) |n| {
        inline for (.{ 2, 4 }) |ux| {
            var g = ComputeGraph.init();
            defer g.deinit(gpa);
            const x = try g.input(gpa, 0, Shape.d1(n));
            const sink = try g.add(gpa, x, try g.constF32(gpa, 3.0));
            var kernel = try gpu_graph.compileToSpirv(gpa, &g, sink, .{ .workgroup_size = 64, .unroll_x = ux });
            defer kernel.deinit(gpa);

            var arena = try GpuArena.initAlloc(&dev, (2 * n) * @sizeOf(f32) + 64, 16, .{});
            defer arena.deinit(&dev);
            const x_sl = try arena.alloc(f32, n);
            const o_sl = try arena.alloc(f32, n);
            for (0..n) |i| x_sl.host[i] = @floatFromInt(i);
            @memset(o_sl.host, -777.0);

            var pipe = try dev.createComputePipeline(.{
                .spirv = .{ .words = kernel.words, .entry_point = "main", .push_const_size = kernel.meta.push_const_size },
            });
            defer dev.destroyPipeline(&pipe);

            var pc_buf: [gpu_graph.max_push_const_bytes]u8 = undefined;
            const in_ptrs = [_]DevicePtr(f32){x_sl.ptr};
            const pc = try kernel.meta.writePushConstants(&pc_buf, &in_ptrs, o_sl.ptr);
            var cmd = try dev.beginCmd();
            try cmd.dispatchBytes(pipe, kernel.meta.dispatchGrid(), pc);
            try dev.endCmd(&cmd);
            try dev.awaitTimeline(try dev.submit(&cmd));

            for (0..n) |i| {
                const ref: f32 = x_sl.host[i] + 3.0;
                try testing.expectEqual(@as(u32, @bitCast(ref)), @as(u32, @bitCast(o_sl.host[i])));
            }
        }
    }

    // All remaining ops + diamond DAG CSE + buf_idx gap ({0, 2}) + scalar sink.
    {
        const n: u32 = 257;
        var g = ComputeGraph.init();
        defer g.deinit(gpa);
        const a = try g.input(gpa, 0, Shape.d1(n));
        // Deliberate gap: buf_idx = 1 unused, buf_idx = 2 used.
        const b = try g.input(gpa, 2, Shape.d1(n));
        const shared = try g.add(gpa, try g.abs(gpa, a), try g.constF32(gpa, 1.0));
        const s = try g.sqrt(gpa, shared);
        const r = try g.recip(gpa, shared);
        const q = try g.div(gpa, try g.neg(gpa, s), try g.add(gpa, try g.exp(gpa, try g.min(gpa, b, try g.constF32(gpa, 1.0))), r));
        const sink = try g.max(gpa, q, try g.constF32(gpa, -0.5));
        var kernel = try gpu_graph.compileToSpirv(gpa, &g, sink, .{ .workgroup_size = 64, .unroll_x = 4 });
        defer kernel.deinit(gpa);
        try testing.expectEqual(@as(u32, 2), kernel.meta.num_inputs);

        var arena = try GpuArena.initAlloc(&dev, 4 * n * @sizeOf(f32) + 64, 16, .{});
        defer arena.deinit(&dev);
        const a_sl = try arena.alloc(f32, n);
        const unused_sl = try arena.alloc(f32, n);
        const b_sl = try arena.alloc(f32, n);
        const out_sl = try arena.alloc(f32, n);
        for (0..n) |i| {
            a_sl.host[i] = @as(f32, @floatFromInt(@as(i32, @intCast(i)) - 128)) * 0.05;
            b_sl.host[i] = @as(f32, @floatFromInt(@as(i32, @intCast(i % 20)) - 10)) * 0.1;
            unused_sl.host[i] = 999.0;
        }
        var pipe = try dev.createComputePipeline(.{
            .spirv = .{ .words = kernel.words, .entry_point = "main", .push_const_size = kernel.meta.push_const_size },
        });
        defer dev.destroyPipeline(&pipe);
        var pc_buf: [gpu_graph.max_push_const_bytes]u8 = undefined;
        const in_ptrs = [_]DevicePtr(f32){ a_sl.ptr, unused_sl.ptr, b_sl.ptr };
        const pc = try kernel.meta.writePushConstants(&pc_buf, &in_ptrs, out_sl.ptr);
        var cmd = try dev.beginCmd();
        try cmd.dispatchBytes(pipe, kernel.meta.dispatchGrid(), pc);
        try dev.endCmd(&cmd);
        try dev.awaitTimeline(try dev.submit(&cmd));
        for (0..n) |i| {
            const sh = @abs(a_sl.host[i]) + 1.0;
            const ref = @max(-@sqrt(sh) / (@exp(@min(b_sl.host[i], 1.0)) + 1.0 / sh), -0.5);
            try testing.expect(@abs(out_sl.host[i] - ref) < 1e-5);
        }

        // Scalar sink.
        const sc_sink = try g.constF32(gpa, 42.5);
        var sc_k = try gpu_graph.compileToSpirv(gpa, &g, sc_sink, .{});
        defer sc_k.deinit(gpa);
        var sc_pipe = try dev.createComputePipeline(.{
            .spirv = .{ .words = sc_k.words, .entry_point = "main", .push_const_size = sc_k.meta.push_const_size },
        });
        defer dev.destroyPipeline(&sc_pipe);
        const sc_pc = try sc_k.meta.writePushConstants(&pc_buf, &.{}, out_sl.ptr);
        var sc_cmd = try dev.beginCmd();
        try sc_cmd.dispatchBytes(sc_pipe, sc_k.meta.dispatchGrid(), sc_pc);
        try dev.endCmd(&sc_cmd);
        try dev.awaitTimeline(try dev.submit(&sc_cmd));
        try testing.expectEqual(@as(u32, @bitCast(@as(f32, 42.5))), @as(u32, @bitCast(out_sl.host[0])));
    }

    // Reshape (identity + non-PoT 1D->2D->2D) + broadcastCol.
    {
        const rows: u32 = 5;
        const cols: u32 = 7;
        const total: usize = rows * cols;
        var g = ComputeGraph.init();
        defer g.deinit(gpa);
        const flat = try g.input(gpa, 0, Shape.d1(total));
        const row_scale = try g.input(gpa, 1, Shape.d1(rows));
        const m0 = try g.reshape(gpa, flat, Shape.d2(cols, rows));
        const m0_id = try g.reshape(gpa, m0, Shape.d2(cols, rows));
        const m1 = try g.transpose2d(gpa, m0_id);
        const sink = try g.mul(gpa, m1, try g.broadcastCol(gpa, row_scale, cols));
        var kernel = try gpu_graph.compileToSpirv(gpa, &g, sink, .{ .workgroup_size = 64, .unroll_x = 1 });
        defer kernel.deinit(gpa);

        var arena = try GpuArena.initAlloc(&dev, (2 * total + rows) * @sizeOf(f32) + 64, 16, .{});
        defer arena.deinit(&dev);
        const flat_sl = try arena.alloc(f32, total);
        const rs_sl = try arena.alloc(f32, rows);
        const out_sl = try arena.alloc(f32, total);
        for (0..total) |i| flat_sl.host[i] = @floatFromInt(i + 1);
        for (0..rows) |r| rs_sl.host[r] = @floatFromInt(r + 2);

        var pipe = try dev.createComputePipeline(.{
            .spirv = .{ .words = kernel.words, .entry_point = "main", .push_const_size = kernel.meta.push_const_size },
        });
        defer dev.destroyPipeline(&pipe);
        var pc_buf: [gpu_graph.max_push_const_bytes]u8 = undefined;
        const in_ptrs = [_]DevicePtr(f32){ flat_sl.ptr, rs_sl.ptr };
        const pc = try kernel.meta.writePushConstants(&pc_buf, &in_ptrs, out_sl.ptr);
        var cmd = try dev.beginCmd();
        try cmd.dispatchBytes(pipe, kernel.meta.dispatchGrid(), pc);
        try dev.endCmd(&cmd);
        try dev.awaitTimeline(try dev.submit(&cmd));
        for (0..rows) |r| {
            for (0..cols) |c| {
                const ref: f32 = flat_sl.host[c * rows + r] * rs_sl.host[r];
                try testing.expectEqual(@as(u32, @bitCast(ref)), @as(u32, @bitCast(out_sl.host[r * cols + c])));
            }
        }
    }

    // Finding 4: redomap edge shapes (cols=1, cols=37 < wg=128, all -inf reduceMaxRow) using built-in subgroup_id/num_subgroups.
    {
        inline for (.{ .{ 3, 1, 64 }, .{ 5, 37, 128 }, .{ 4, 19, 256 } }) |cfg_case| {
            const rows: u32 = cfg_case[0];
            const cols: u32 = cfg_case[1];
            const wg: u32 = cfg_case[2];
            const total: usize = @as(usize, rows) * cols;

            var g = ComputeGraph.init();
            defer g.deinit(gpa);
            const x = try g.input(gpa, 0, Shape.d2(rows, cols));
            const sum_sink = try g.reduceSumRow(gpa, x);
            const max_sink = try g.reduceMaxRow(gpa, x);
            var sum_k = try gpu_graph.compileToSpirv(gpa, &g, sum_sink, .{ .workgroup_size = wg });
            defer sum_k.deinit(gpa);
            var max_k = try gpu_graph.compileToSpirv(gpa, &g, max_sink, .{ .workgroup_size = wg });
            defer max_k.deinit(gpa);

            var arena = try GpuArena.initAlloc(&dev, (total + 2 * rows) * @sizeOf(f32) + 64, 16, .{});
            defer arena.deinit(&dev);
            const x_sl = try arena.alloc(f32, total);
            const s_out = try arena.alloc(f32, rows);
            const m_out = try arena.alloc(f32, rows);
            for (0..rows) |r| {
                for (0..cols) |c| {
                    x_sl.host[r * cols + c] = if (r == 0) -std.math.inf(f32) else @as(f32, @floatFromInt(r * cols + c)) * 0.25 - 2.0;
                }
            }
            // Overwrite row 0 for sum test only with finite values after running max test.
            var max_pipe = try dev.createComputePipeline(.{
                .spirv = .{ .words = max_k.words, .entry_point = "main", .push_const_size = max_k.meta.push_const_size },
            });
            defer dev.destroyPipeline(&max_pipe);
            var sum_pipe = try dev.createComputePipeline(.{
                .spirv = .{ .words = sum_k.words, .entry_point = "main", .push_const_size = sum_k.meta.push_const_size },
            });
            defer dev.destroyPipeline(&sum_pipe);

            var pc_buf: [gpu_graph.max_push_const_bytes]u8 = undefined;
            const in_ptrs = [_]DevicePtr(f32){x_sl.ptr};
            const m_pc = try max_k.meta.writePushConstants(&pc_buf, &in_ptrs, m_out.ptr);
            var m_cmd = try dev.beginCmd();
            try m_cmd.dispatchBytes(max_pipe, max_k.meta.dispatchGrid(), m_pc);
            try dev.endCmd(&m_cmd);
            try dev.awaitTimeline(try dev.submit(&m_cmd));
            try testing.expect(m_out.host[0] == -std.math.inf(f32));
            for (1..rows) |r| {
                var ref_max: f32 = -std.math.inf(f32);
                for (0..cols) |c| ref_max = @max(ref_max, x_sl.host[r * cols + c]);
                try testing.expectEqual(@as(u32, @bitCast(ref_max)), @as(u32, @bitCast(m_out.host[r])));
            }

            for (0..cols) |c| x_sl.host[c] = @as(f32, @floatFromInt(c + 1)) * 0.5;
            const s_pc = try sum_k.meta.writePushConstants(&pc_buf, &in_ptrs, s_out.ptr);
            var s_cmd = try dev.beginCmd();
            try s_cmd.dispatchBytes(sum_pipe, sum_k.meta.dispatchGrid(), s_pc);
            try dev.endCmd(&s_cmd);
            try dev.awaitTimeline(try dev.submit(&s_cmd));
            for (0..rows) |r| {
                var ref_sum: f64 = 0.0;
                for (0..cols) |c| ref_sum += x_sl.host[r * cols + c];
                try testing.expect(@abs(s_out.host[r] - @as(f32, @floatCast(ref_sum))) < 1e-4);
            }
        }
    }

    // Finding 5: beamTune validates all candidates and rejects aliasing BEFORE executing GPU work.
    {
        const n: u32 = 64;
        var g = ComputeGraph.init();
        defer g.deinit(gpa);
        const x = try g.input(gpa, 0, Shape.d1(n));
        const sink = try g.add(gpa, x, try g.constF32(gpa, 1.0));

        var arena = try GpuArena.initAlloc(&dev, 3 * n * @sizeOf(f32) + 64, 16, .{});
        defer arena.deinit(&dev);
        const x_sl = try arena.alloc(f32, n);
        const out_sl = try arena.alloc(f32, n);
        @memset(x_sl.host, 5.0);
        @memset(out_sl.host, -123.0);

        var cache = BeamCache.init();
        defer cache.deinit(gpa);
        const in_ptrs = [_]DevicePtr(f32){x_sl.ptr};

        const bad_cands = [_]Schedule{
            .{ .workgroup_size = 64, .unroll_x = 1 },
            .{ .workgroup_size = 32, .unroll_x = 1 },
        };
        try testing.expectError(error.InvalidSchedule, gpu_graph.beamTune(gpa, &dev, &cache, &g, sink, &in_ptrs, out_sl.ptr, &bad_cands));
        try testing.expectEqual(@as(f32, -123.0), out_sl.host[0]);
        try testing.expectEqual(@as(usize, 0), cache.count());

        const ok_cands = [_]Schedule{.{ .workgroup_size = 64, .unroll_x = 1 }};
        try testing.expectError(error.AliasedBuffer, gpu_graph.beamTune(gpa, &dev, &cache, &g, sink, &in_ptrs, x_sl.ptr, &ok_cands));
        try testing.expectEqual(@as(f32, 5.0), x_sl.host[0]);
        try testing.expectError(error.AliasedBuffer, gpu_graph.beamTune(gpa, &dev, &cache, &g, sink, &in_ptrs, x_sl.ptr.offset(4), &ok_cands));
    }
}
