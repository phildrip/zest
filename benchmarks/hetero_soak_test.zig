//! Fast unit & contract tests for the Real-World Hetero CPU+GPU Soak Suite.
//!
//! Why: Validates all pure Core Zest (`hetero_soak_core.zest`) CPU kernels, split-row
//! seam parity, 64-byte cache-line canary integrity, `fastLog1p` accuracy, `rankHeteroPlans`
//! routing, `/proc` leak/idle-CPU parsers, thermal safety guard state transitions, and
//! `cpu_exec.parallelForRows` + multi-thread `runHeteroSplit` contention in milliseconds
//! without requiring live GPU hardware.

const std = @import("std");
const testing = std.testing;
const gpu = std.zest.gpu;
const gk = gpu.kernel;
const cpu_exec = gpu.cpu_exec;
const schedule = gpu.schedule;
const core = @import("hetero_soak_core.zest");

fn poisonNan(buf: []f32) void {
    @memset(buf, std.math.nan(f32));
}

fn refAcesToneMap(v_in: f64) f64 {
    const x = @max(v_in, 0.0);
    const num = x * (2.51 * x + 0.03);
    const den = x * (2.43 * x + 0.59) + 0.14;
    return @min(@max(num / den, 0.0), 1.0);
}

fn refImgFilter(
    src: []const f32,
    dst: []f32,
    width: u32,
    height: u32,
    edge_gain: f32,
    exposure: f32,
) void {
    const w: usize = width;
    const h: usize = height;
    const eg: f64 = edge_gain;
    const exp: f64 = exposure;
    for (0..h) |y| {
        const y0 = if (y > 0) y - 1 else 0;
        const y2 = if (y + 1 < h) y + 1 else h - 1;
        for (0..w) |x| {
            const x0 = if (x > 0) x - 1 else 0;
            const x2 = if (x + 1 < w) x + 1 else w - 1;

            const idx_tl = (y0 * w + x0) * 4;
            const idx_tc = (y0 * w + x) * 4;
            const idx_tr = (y0 * w + x2) * 4;
            const idx_ml = (y * w + x0) * 4;
            const idx_mc = (y * w + x) * 4;
            const idx_mr = (y * w + x2) * 4;
            const idx_bl = (y2 * w + x0) * 4;
            const idx_bc = (y2 * w + x) * 4;
            const idx_br = (y2 * w + x2) * 4;

            for (0..3) |c| {
                const tl: f64 = src[idx_tl + c];
                const tc: f64 = src[idx_tc + c];
                const tr: f64 = src[idx_tr + c];
                const ml: f64 = src[idx_ml + c];
                const mc: f64 = src[idx_mc + c];
                const mr: f64 = src[idx_mr + c];
                const bl: f64 = src[idx_bl + c];
                const bc: f64 = src[idx_bc + c];
                const br: f64 = src[idx_br + c];

                const blur = (tl + 2.0 * tc + tr + 2.0 * ml + 4.0 * mc + 2.0 * mr + bl + 2.0 * bc + br) * (1.0 / 16.0);
                const gx = (-tl + tr) + (-2.0 * ml + 2.0 * mr) + (-bl + br);
                const gy = (-tl - 2.0 * tc - tr) + (bl + 2.0 * bc + br);
                const edge = @sqrt(gx * gx + gy * gy);
                const blended = (blur + eg * edge) * exp;
                dst[idx_mc + c] = @floatCast(refAcesToneMap(blended));
            }
            dst[idx_mc + 3] = src[idx_mc + 3];
        }
    }
}

test "ABI push-constant structs are POD and exact byte sizes" {
    try testing.expectEqual(@as(usize, 64), @sizeOf(core.ImgFilterPush));
    try testing.expectEqual(@as(usize, 80), @sizeOf(core.CosineSimPush));
    try testing.expectEqual(@as(usize, 64), @sizeOf(core.Stencil2dPush));
    try testing.expectEqual(@as(usize, 104), @sizeOf(core.MelProjPush));
    try testing.expect(std.zest.pod.isPod(core.ImgFilterPush));
    try testing.expect(std.zest.pod.isPod(core.CosineSimPush));
    try testing.expect(std.zest.pod.isPod(core.Stencil2dPush));
    try testing.expect(std.zest.pod.isPod(core.MelProjPush));
}

test "cpu_exec.parallelForRows covers odd prime ranges, non-zero offsets, and re-entrancy" {
    cpu_exec.warmThreadPool(8);
    defer cpu_exec.shutdownThreadPool();

    var out: [256]u32 = @splat(0);
    const Ctx = struct {
        buf: []u32,
        fn body(self: @This(), start: u32, count: u32) void {
            for (start..start + count) |i| {
                self.buf[i] += @as(u32, @intCast(i)) * 3 + 1;
            }
        }
    };

    const thread_counts = [_]u32{ 1, 3, 4, 8, 16 };
    for (thread_counts) |thr| {
        @memset(&out, 0);
        cpu_exec.parallelForRows(17, 131, thr, Ctx{ .buf = &out }, Ctx.body);
        for (0..out.len) |i| {
            const expected: u32 = if (i >= 17 and i < 17 + 131) @as(u32, @intCast(i)) * 3 + 1 else 0;
            try testing.expectEqual(expected, out[i]);
        }
    }

    // Re-entrant nested parallelForRows must execute deterministically without deadlock.
    @memset(&out, 0);
    const OuterCtx = struct {
        buf: []u32,
        fn body(self: @This(), start: u32, count: u32) void {
            cpu_exec.parallelForRows(start, count, 4, Ctx{ .buf = self.buf }, Ctx.body);
        }
    };
    cpu_exec.parallelForRows(5, 97, 4, OuterCtx{ .buf = &out }, OuterCtx.body);
    for (0..out.len) |i| {
        const expected: u32 = if (i >= 5 and i < 5 + 97) @as(u32, @intCast(i)) * 3 + 1 else 0;
        try testing.expectEqual(expected, out[i]);
    }
}

test "Pillar 1 image filter CPU rows match f64 reference across odd dims and split seam" {
    const gpa = testing.allocator;
    const width: u32 = 67;
    const height: u32 = 41;
    const elems: usize = @as(usize, width) * height * 4;

    const src = try gpa.alloc(f32, elems);
    defer gpa.free(src);
    const dst = try gpa.alloc(f32, elems);
    defer gpa.free(dst);
    const ref = try gpa.alloc(f32, elems);
    defer gpa.free(ref);

    core.fillPositiveF32(src, 0x1122_3344_5566_7788, 2.0);
    poisonNan(dst);
    refImgFilter(src, ref, width, height, 0.35, 1.15);

    const split_row: u32 = 27;
    core.imgFilterCpuRows(src, dst, width, height, 0, split_row, 0.35, 1.15);
    core.imgFilterCpuRows(src, dst, width, height, split_row, height - split_row, 0.35, 1.15);

    const max_err = try core.checkMaxAbsErr(dst, ref, 1e-5);
    try testing.expect(max_err < 1e-5);
}

test "Pillar 1 SIMD image filter matches f64 reference <= 1e-6 across even, odd, degenerate dims and edge cases" {
    const gpa = testing.allocator;
    const Case = struct { w: u32, h: u32, split: u32 };
    const cases = [_]Case{
        .{ .w = 64, .h = 32, .split = 16 },
        .{ .w = 37, .h = 19, .split = 11 },
        .{ .w = 1, .h = 1, .split = 0 },
        .{ .w = 3, .h = 5, .split = 2 },
        .{ .w = 1, .h = 5, .split = 3 },
        .{ .w = 5, .h = 1, .split = 0 },
        .{ .w = 2, .h = 2, .split = 1 },
        .{ .w = 7, .h = 9, .split = 4 },
    };

    for (cases, 0..) |tc, ci| {
        const elems: usize = @as(usize, tc.w) * @as(usize, tc.h) * 4;
        const src = try gpa.alloc(f32, elems);
        defer gpa.free(src);
        const dst = try gpa.alloc(f32, elems);
        defer gpa.free(dst);
        const ref = try gpa.alloc(f32, elems);
        defer gpa.free(ref);

        core.fillPositiveF32(src, 0x2000_0001 +% @as(u64, ci) *% 0x9e37_79b9, 2.5);
        // Exercise ACES low clamp (<= 0), high clamp (> 1), and arbitrary finite alpha passthrough.
        var p: usize = 0;
        while (p < @as(usize, tc.w) * @as(usize, tc.h)) : (p += 1) {
            if ((p % 7) == 0) {
                src[p * 4 + 0] = -0.5;
                src[p * 4 + 1] = 0.0;
                src[p * 4 + 2] = 12.0;
            }
            src[p * 4 + 3] = if ((p & 1) == 0) -3.5 else 99.25;
        }
        poisonNan(dst);
        refImgFilter(src, ref, tc.w, tc.h, 0.35, 1.15);

        if (tc.split > 0) {
            core.imgFilterCpuRows(src, dst, tc.w, tc.h, 0, tc.split, 0.35, 1.15);
        }
        if (tc.split < tc.h) {
            core.imgFilterCpuRows(src, dst, tc.w, tc.h, tc.split, tc.h - tc.split, 0.35, 1.15);
        }

        const max_err = try core.checkMaxAbsErr(dst, ref, 1e-6);
        try testing.expect(max_err <= 1e-6);
    }

    // Zero-dimension / out-of-range guards must leave sentinel output untouched.
    var sentinel: [16]f32 = @splat(-7.0);
    const dummy_src: [16]f32 = @splat(1.0);
    core.imgFilterCpuRows(&dummy_src, &sentinel, 0, 2, 0, 2, 0.35, 1.15);
    core.imgFilterCpuRows(&dummy_src, &sentinel, 2, 0, 0, 2, 0.35, 1.15);
    core.imgFilterCpuRows(&dummy_src, &sentinel, 2, 2, 0, 0, 0.35, 1.15);
    core.imgFilterCpuRows(&dummy_src, &sentinel, 2, 2, 2, 1, 0.35, 1.15);
    for (sentinel) |v| try testing.expectEqual(@as(f32, -7.0), v);

    // 16x16 LDS halo-tiled GPU dispatch grid helper (total work-items for 256x1x1 WG).
    try testing.expectEqual([3]u32{ 240 * 256, 135, 1 }, try core.imgFilterGridDims(3840, 2160));
    try testing.expectEqual([3]u32{ 241 * 256, 137, 1 }, try core.imgFilterGridDims(3853, 2177));
    try testing.expectEqual([3]u32{ 256, 1, 1 }, try core.imgFilterGridDims(1, 1));
    try testing.expectEqual([3]u32{ 256, 2, 1 }, try core.imgFilterGridDims(16, 17));
    try testing.expectEqual([3]u32{ 0, 0, 1 }, try core.imgFilterGridDims(0, 16));
    try testing.expectEqual([3]u32{ 0, 0, 1 }, try core.imgFilterGridDims(16, 0));

    // Exact u32 overflow boundary for grid_x = ceil(width / 16) * 256.
    try testing.expectEqual([3]u32{ 0xFFFF_FF00, 1, 1 }, try core.imgFilterGridDims(268_435_440, 1));
    try testing.expectError(error.GridOverflow, core.imgFilterGridDims(268_435_441, 1));
    try testing.expectError(error.GridOverflow, core.imgFilterGridDims(268_435_456, 1));
    try testing.expectError(error.GridOverflow, core.imgFilterGridDims(std.math.maxInt(u32), 1));
}

test "Pillar 2 cosine similarity CPU rows match f64 reference, Top-1 ID, and zero-norm safety" {
    const gpa = testing.allocator;
    const nq: u32 = 19;
    const nd: u32 = 37;
    const dim: u32 = 29;

    const q = try gpa.alloc(f32, nq * dim);
    defer gpa.free(q);
    const d = try gpa.alloc(f32, nd * dim);
    defer gpa.free(d);
    const scores = try gpa.alloc(f32, nq * nd);
    defer gpa.free(scores);
    const ref = try gpa.alloc(f32, nq * nd);
    defer gpa.free(ref);

    core.fillSignedF32(q, 0xaaaa_bbbb_cccc_dddd);
    core.fillSignedF32(d, 0x1234_5678_9abc_def0);
    // Zero out query 0 and doc 5 to verify zero-norm stability (no NaN/Inf).
    @memset(q[0..dim], 0.0);
    @memset(d[5 * dim .. 6 * dim], 0.0);
    poisonNan(scores);

    const eps: f32 = 1e-12;
    core.cosineSimCpuRows(q, d, scores, nq, nd, dim, 0, 11, eps);
    core.cosineSimCpuRows(q, d, scores, nq, nd, dim, 11, nq - 11, eps);

    for (0..nq) |qi| {
        for (0..nd) |di| {
            var dot: f64 = 0.0;
            var sq: f64 = 0.0;
            var sd: f64 = 0.0;
            for (0..dim) |k| {
                const qv: f64 = q[qi * dim + k];
                const dv: f64 = d[di * dim + k];
                dot += qv * dv;
                sq += qv * qv;
                sd += dv * dv;
            }
            ref[qi * nd + di] = @floatCast(dot / (@sqrt(@max(sq, @as(f64, eps))) * @sqrt(@max(sd, @as(f64, eps)))));
        }
    }

    const max_err = try core.checkMaxAbsErr(scores, ref, 1e-5);
    try testing.expect(max_err < 1e-5);
    try core.verifyTop1Matches(scores, ref, nq, nd);

    // Verify rankHeteroPlans routes tiny single-query rerank to cpu_only and batch GEMM to hetero_split.
    const cpu_caps: schedule.CpuDeviceCaps = .{
        .physical_cores = 8,
        .logical_threads = 16,
        .simd_width_bits = 256,
        .l2_cache_bytes = 512 * 1024,
        .l3_cache_bytes = 16 * 1024 * 1024,
        .memory_topology = .unified_shared_bus,
        .memory_domain_id = 0,
    };
    const gpu_caps: schedule.DeviceCaps = .{
        .backend = .kfd,
        .arch_id = 0x090c,
        .cu_count = 8,
        .subgroup_size = 64,
        .max_shared_mem_per_wg = 65536,
        .max_threads_per_wg = 1024,
        .regs_per_cu = 65536,
        .l2_cache_bytes = 2 * 1024 * 1024,
        .memory_topology = .unified_shared_bus,
        .memory_domain_id = 0,
    };
    var plans: [8]schedule.HeteroPlan = undefined;
    const n_tiny = schedule.rankHeteroPlans(cpu_caps, gpu_caps, .gemm_f32, 1, 64, 64, .auto, &plans);
    try testing.expect(n_tiny >= 1);
    try testing.expectEqual(schedule.ExecTarget.cpu_only, plans[0].target);

    const n_batch = schedule.rankHeteroPlans(cpu_caps, gpu_caps, .gemm_f16, 256, 1024, 768, .auto, &plans);
    try testing.expect(n_batch >= 1);
    try testing.expectEqual(schedule.ExecTarget.hetero_split, plans[0].target);
}

test "Pillar 3 2D Jacobi stencil, irregular CSR SpMV, and 64B cache-line seam canary" {
    const gpa = testing.allocator;
    const width: u32 = 35;
    const height: u32 = 23;
    const elems: usize = @as(usize, width) * height;

    const src = try gpa.alloc(f32, elems);
    defer gpa.free(src);
    const dst = try gpa.alloc(f32, elems);
    defer gpa.free(dst);
    const ref = try gpa.alloc(f32, elems);
    defer gpa.free(ref);

    core.fillSignedF32(src, 0x55aa_1234_9988_7766);
    poisonNan(dst);

    const c0: f32 = 0.5;
    const c1: f32 = 0.125;
    core.stencil2dCpuRows(src, dst, width, height, 0, 14, c0, c1);
    core.stencil2dCpuRows(src, dst, width, height, 14, height - 14, c0, c1);

    for (0..height) |y| {
        const yu = if (y > 0) y - 1 else 0;
        const yd = if (y + 1 < height) y + 1 else height - 1;
        for (0..width) |x| {
            const xl = if (x > 0) x - 1 else 0;
            const xr = if (x + 1 < width) x + 1 else width - 1;
            const v: f64 = @as(f64, c0) * @as(f64, src[y * width + x]) +
                @as(f64, c1) * (@as(f64, src[yu * width + x]) +
                    @as(f64, src[yd * width + x]) +
                    @as(f64, src[y * width + xl]) +
                    @as(f64, src[y * width + xr]));
            ref[y * width + x] = @floatCast(v);
        }
    }
    try testing.expect((try core.checkMaxAbsErr(dst, ref, 1e-6)) < 1e-6);

    // Test deterministic irregular CSR SpMV.
    const n_rows: u32 = 32;
    const n_cols: u32 = 48;
    const nnz_per_row: u32 = 7;
    const row_ptr = try gpa.alloc(u32, n_rows + 1);
    defer gpa.free(row_ptr);
    const col_idx = try gpa.alloc(u32, n_rows * nnz_per_row);
    defer gpa.free(col_idx);
    const vals = try gpa.alloc(f32, n_rows * nnz_per_row);
    defer gpa.free(vals);
    const x_vec = try gpa.alloc(f32, n_cols);
    defer gpa.free(x_vec);
    const y_out = try gpa.alloc(f32, n_rows);
    defer gpa.free(y_out);

    core.buildDeterministicCsr(row_ptr, col_idx, vals, n_rows, n_cols, nnz_per_row, 0xfeed_face);
    core.fillSignedF32(x_vec, 0xcafe_babe);
    poisonNan(y_out);
    core.csrSpmvCpuRows(row_ptr, col_idx, vals, x_vec, y_out, 0, n_rows);

    for (0..n_rows) |r| {
        var acc: f64 = 0.0;
        for (row_ptr[r]..row_ptr[r + 1]) |p| {
            acc += @as(f64, vals[p]) * @as(f64, x_vec[col_idx[p]]);
        }
        try testing.expect(@abs(@as(f64, y_out[r]) - acc) < 1e-5);
    }

    // 64B cache-line seam canary integrity + corruption detection.
    var seam_slab: [64]u32 align(64) = @splat(0);
    const canary_slice = seam_slab[16..32]; // 64 bytes exact (16 u32s)
    core.writeSeamCanary(canary_slice, 0xdead_beef);
    try core.verifySeamCanary(canary_slice, 0xdead_beef);
    canary_slice[7] ^= 1;
    try testing.expectError(error.SeamCorruption, core.verifySeamCanary(canary_slice, 0xdead_beef));
}

test "Pillar 4 fastLog1p accuracy and Whisper log-mel + affine projection parity" {
    const probes = [_]f32{ 0.0, 1e-6, 1e-4, 0.01, 0.25, 0.5, 0.70710678, 1.0, 1.41421356, 2.0, 10.0, 123.456, 10000.0, 1e6 };
    for (probes) |x| {
        const got = core.fastLog1p(x);
        const want = @log(1.0 + @as(f64, x));
        const err = @abs(@as(f64, got) - want);
        try testing.expect(err < 2e-6);
    }

    const gpa = testing.allocator;
    const n_frames: u32 = 23;
    const n_freqs: u32 = 31;
    const n_mels: u32 = 17;

    const power = try gpa.alloc(f32, n_frames * n_freqs);
    defer gpa.free(power);
    const mel_w = try gpa.alloc(f32, n_mels * n_freqs);
    defer gpa.free(mel_w);
    const scale = try gpa.alloc(f32, n_mels);
    defer gpa.free(scale);
    const bias = try gpa.alloc(f32, n_mels);
    defer gpa.free(bias);
    const out = try gpa.alloc(f32, n_frames * n_mels);
    defer gpa.free(out);
    const ref = try gpa.alloc(f32, n_frames * n_mels);
    defer gpa.free(ref);

    core.fillPositiveF32(power, 0x1010_2020, 4.0);
    core.fillPositiveF32(mel_w, 0x3030_4040, 0.25);
    core.fillSignedF32(scale, 0x5050_6060);
    core.fillSignedF32(bias, 0x7070_8080);
    poisonNan(out);

    core.melProjCpuRows(power, mel_w, scale, bias, out, n_frames, n_freqs, n_mels, 0, 13);
    core.melProjCpuRows(power, mel_w, scale, bias, out, n_frames, n_freqs, n_mels, 13, n_frames - 13);

    for (0..n_frames) |t| {
        for (0..n_mels) |m| {
            var sum: f64 = 0.0;
            for (0..n_freqs) |k| {
                sum += @as(f64, power[t * n_freqs + k]) * @as(f64, mel_w[m * n_freqs + k]);
            }
            const lm = @log(1.0 + @max(0.0, sum));
            ref[t * n_mels + m] = @floatCast(lm * @as(f64, scale[m]) + @as(f64, bias[m]));
        }
    }
    try testing.expect((try core.checkMaxAbsErr(out, ref, 1e-5)) < 1e-5);
}

test "Pillar 5 /proc parsers, thermal safety guard, leak monitor, and JSONL/Markdown formatting" {
    const sample_status =
        "Name:\thetero_soak_run\n" ++
        "State:\tR (running)\n" ++
        "Threads:\t17\n" ++
        "VmPeak:\t1234567 kB\n" ++
        "VmRSS:\t 987654 kB\n";
    const st = core.parseProcStatus(sample_status);
    try testing.expectEqual(@as(u32, 17), st.threads);
    try testing.expectEqual(@as(u64, 987654), st.vm_rss_kb);

    const sample_stat = "12345 (hetero soak) R 1 2 3 4 5 6 7 8 9 10 420 55 0 0 20 0 17 0 999";
    const ticks = core.parseProcStatCpuTicks(sample_stat);
    try testing.expectEqual(@as(?u64, 475), ticks);

    // Thermal guard transitions with hysteresis (limit - 5C) and max-consecutive overheat abort.
    var guard = core.ThermalGuard.init(90.0);
    try testing.expectEqual(core.ThermalAction.proceed, guard.evaluate(null, null));
    try testing.expectEqual(core.ThermalAction.proceed, guard.evaluate(72.5, 84.0));
    try testing.expectEqual(core.ThermalAction.cooldown, guard.evaluate(90.0, 80.0));
    try testing.expectEqual(@as(u32, 1), guard.cooldown_events);
    // Hysteresis: while cooling is active, 87.0C (> 85.0C) keeps cooling instead of resuming immediately.
    try testing.expectEqual(core.ThermalAction.cooldown, guard.evaluate(87.0, 75.0));
    try testing.expectEqual(@as(u32, 2), guard.cooldown_events);
    // Once below limit - 5C (84.9C), exits cooldown cleanly and resets consecutive counter.
    try testing.expectEqual(core.ThermalAction.proceed, guard.evaluate(84.5, 84.0));
    try testing.expectEqual(@as(u32, 0), guard.consecutive_cooldowns);
    // Sustained overheating hits max consecutive cooldowns and requests abort_overheat.
    var over_guard = core.ThermalGuard.init(90.0);
    for (0..core.ThermalGuard.max_consecutive_cooldowns - 1) |_| {
        try testing.expectEqual(core.ThermalAction.cooldown, over_guard.evaluate(92.0, 88.0));
    }
    try testing.expectEqual(core.ThermalAction.abort_overheat, over_guard.evaluate(92.0, 88.0));

    // pp_dpm_sclk parser handles valid active entries and malformed reversed colons safely.
    try testing.expectEqual(@as(?f64, 2000.0), core.parseDpmSclkMhz("0: 400Mhz\n1: 1200Mhz\n2: 2000Mhz *\n"));
    try testing.expectEqual(@as(?f64, null), core.parseDpmSclkMhz("Mhz: 2000 *\n"));
    try testing.expectEqual(@as(?f64, null), core.parseDpmSclkMhz("0: 400Mhz\n1: 1200Mhz\n"));

    // Leak monitor checks: reject invalid zero baselines, enforce threads/maps/fd stability.
    var bad_t = core.LeakMonitor.init(.{ .threads = 0, .vm_rss_kb = 1000, .fd_count = 8, .maps_count = 40 });
    try testing.expectError(error.InvalidBaseline, bad_t.checkActiveKfd(.{ .threads = 1, .vm_rss_kb = 1000, .fd_count = 8, .maps_count = 40 }));
    var bad_m = core.LeakMonitor.init(.{ .threads = 8, .vm_rss_kb = 1000, .fd_count = 8, .maps_count = 0 });
    try testing.expectError(error.InvalidBaseline, bad_m.checkActiveKfd(.{ .threads = 8, .vm_rss_kb = 1000, .fd_count = 8, .maps_count = 40 }));
    var bad_f = core.LeakMonitor.init(.{ .threads = 8, .vm_rss_kb = 1000, .fd_count = 0, .maps_count = 40 });
    try testing.expectError(error.InvalidBaseline, bad_f.checkActiveKfd(.{ .threads = 8, .vm_rss_kb = 1000, .fd_count = 8, .maps_count = 40 }));

    const base: core.ProcHealth = .{ .threads = 17, .vm_rss_kb = 100_000, .fd_count = 12, .maps_count = 44 };
    var mon = core.LeakMonitor.init(base);
    try mon.checkActiveKfd(base);
    try testing.expectError(error.ThreadCountDrift, mon.checkActiveKfd(.{ .threads = 18, .vm_rss_kb = 100_000, .fd_count = 12, .maps_count = 44 }));
    try testing.expectError(error.MapsCountDrift, mon.checkActiveKfd(.{ .threads = 17, .vm_rss_kb = 100_000, .fd_count = 12, .maps_count = 45 }));
    try testing.expectError(error.FdCountDrift, mon.checkActiveKfd(.{ .threads = 17, .vm_rss_kb = 100_000, .fd_count = 13, .maps_count = 44 }));
    try testing.expectError(error.FdCountDrift, mon.checkActiveKfd(.{ .threads = 17, .vm_rss_kb = 100_000, .fd_count = 11, .maps_count = 44 }));

    // JSONL formatting produces valid single-line JSON with zero allocations.
    var jbuf: [1024]u8 = undefined;
    const jline = try core.formatWaveJsonl(&jbuf, .{
        .wave_idx = 3,
        .elapsed_s = 12.5,
        .pillar = .image,
        .status = .pass,
        .gpu_ms = 10.0,
        .cpu_ms = 14.0,
        .hetero_ms = 6.25,
        .speedup_vs_gpu = 1.6,
        .max_err = 1.2e-6,
        .ppt_w = 54.2,
        .sclk_mhz = 2000.0,
        .gpu_temp_c = 61.0,
        .cpu_temp_c = 68.5,
        .health = base,
        .cooldown_events = 0,
    });
    try testing.expect(std.mem.startsWith(u8, jline, "{\"wave\":3,"));
    try testing.expect(std.mem.indexOf(u8, jline, "\"pillar\":\"image\"") != null);
    try testing.expect(std.mem.endsWith(u8, jline, "}\n"));
}

test "Pillar 5 multi-thread runHeteroSplit contention, nested call, and error propagation" {
    cpu_exec.warmThreadPool(8);
    defer cpu_exec.shutdownThreadPool();

    const plan: schedule.HeteroPlan = .{
        .target = .hetero_split,
        .gpu_share_pct = 50,
        .domain_relation = .same_memory_domain,
        .workload_class = .compute_bound,
        .cpu_threads = 4,
    };

    const WorkerCtx = struct {
        out: []u32,
        fail_gpu: bool,
        fail_cpu: bool,
        nested: bool,
        plan: schedule.HeteroPlan,

        fn gpuFn(self: *@This(), start: u32, count: u32) anyerror!void {
            if (self.fail_gpu) return error.InjectedGpuFailure;
            for (start..start + count) |i| self.out[i] = @as(u32, @intCast(i)) + 1000;
            if (self.nested) {
                var inner: [16]u32 = @splat(0);
                var ictx: @This() = .{
                    .out = &inner,
                    .fail_gpu = false,
                    .fail_cpu = false,
                    .nested = false,
                    .plan = self.plan,
                };
                try cpu_exec.runHeteroSplit(*@This(), self.plan, 16, 1, &ictx, gpuFn, &ictx, cpuFn);
                for (inner, 0..) |v, idx| {
                    const expected: u32 = if (idx < 8) @as(u32, @intCast(idx)) + 1000 else @as(u32, @intCast(idx)) + 2000;
                    if (v != expected) return error.NestedMismatch;
                }
            }
        }

        fn cpuFn(self: *@This(), start: u32, count: u32) anyerror!void {
            if (self.fail_cpu) return error.InjectedCpuFailure;
            for (start..start + count) |i| self.out[i] = @as(u32, @intCast(i)) + 2000;
        }
    };

    // 1. Nested runHeteroSplit + error propagation checks.
    var buf0: [64]u32 = @splat(0);
    var ctx0: WorkerCtx = .{ .out = &buf0, .fail_gpu = false, .fail_cpu = false, .nested = true, .plan = plan };
    try cpu_exec.runHeteroSplit(*WorkerCtx, plan, 64, 1, &ctx0, WorkerCtx.gpuFn, &ctx0, WorkerCtx.cpuFn);
    for (buf0, 0..) |v, i| {
        try testing.expectEqual(if (i < 32) @as(u32, @intCast(i)) + 1000 else @as(u32, @intCast(i)) + 2000, v);
    }

    var ctx_gfail: WorkerCtx = .{ .out = &buf0, .fail_gpu = true, .fail_cpu = false, .nested = false, .plan = plan };
    try testing.expectError(error.InjectedGpuFailure, cpu_exec.runHeteroSplit(*WorkerCtx, plan, 64, 1, &ctx_gfail, WorkerCtx.gpuFn, &ctx_gfail, WorkerCtx.cpuFn));

    var ctx_cfail: WorkerCtx = .{ .out = &buf0, .fail_gpu = false, .fail_cpu = true, .nested = false, .plan = plan };
    try testing.expectError(error.InjectedCpuFailure, cpu_exec.runHeteroSplit(*WorkerCtx, plan, 64, 1, &ctx_cfail, WorkerCtx.gpuFn, &ctx_cfail, WorkerCtx.cpuFn));

    // 2. Concurrent 2-host-thread contention stress.
    const ThreadRunner = struct {
        fn run(p: schedule.HeteroPlan, ok_flag: *std.atomic.Value(u32)) void {
            var local: [128]u32 = @splat(0);
            var ok: u32 = 1;
            for (0..64) |_| {
                @memset(&local, 0);
                var c: WorkerCtx = .{ .out = &local, .fail_gpu = false, .fail_cpu = false, .nested = false, .plan = p };
                cpu_exec.runHeteroSplit(*WorkerCtx, p, 128, 1, &c, WorkerCtx.gpuFn, &c, WorkerCtx.cpuFn) catch {
                    ok = 0;
                    break;
                };
                for (local, 0..) |v, idx| {
                    const exp: u32 = if (idx < 64) @as(u32, @intCast(idx)) + 1000 else @as(u32, @intCast(idx)) + 2000;
                    if (v != exp) {
                        ok = 0;
                        break;
                    }
                }
                if (ok == 0) break;
            }
            ok_flag.store(ok, .release);
        }
    };

    var ok1: std.atomic.Value(u32) = .init(0);
    var ok2: std.atomic.Value(u32) = .init(0);
    const t1 = try std.Thread.spawn(.{}, ThreadRunner.run, .{ plan, &ok1 });
    errdefer t1.join();
    const t2 = try std.Thread.spawn(.{}, ThreadRunner.run, .{ plan, &ok2 });
    t1.join();
    t2.join();
    try testing.expectEqual(@as(u32, 1), ok1.load(.acquire));
    try testing.expectEqual(@as(u32, 1), ok2.load(.acquire));
}

test "Pillar 2 precomputed inv-norm cosine similarity and roofline-balanced split helper" {
    const gpa = testing.allocator;
    const nq: u32 = 19;
    const nd: u32 = 37;
    const dim: u32 = 29;
    const eps: f32 = 1e-12;

    const q = try gpa.alloc(f32, nq * dim);
    defer gpa.free(q);
    const d = try gpa.alloc(f32, nd * dim);
    defer gpa.free(d);
    const inv_d = try gpa.alloc(f32, nd);
    defer gpa.free(inv_d);
    const scores = try gpa.alloc(f32, nq * nd);
    defer gpa.free(scores);
    const ref = try gpa.alloc(f32, nq * nd);
    defer gpa.free(ref);

    core.fillSignedF32(q, 0xaaaa_bbbb_cccc_dddd);
    core.fillSignedF32(d, 0x1234_5678_9abc_def0);
    @memset(q[0..dim], 0.0);
    @memset(d[5 * dim .. 6 * dim], 0.0);
    poisonNan(scores);

    core.computeInvNorms(d, inv_d, nd, dim, eps);
    core.cosineSimCpuRowsWithNorms(q, d, inv_d, scores, nq, nd, dim, 0, 11, eps);
    core.cosineSimCpuRowsWithNorms(q, d, inv_d, scores, nq, nd, dim, 11, nq - 11, eps);

    for (0..nq) |qi| {
        for (0..nd) |di| {
            var dot: f64 = 0.0;
            var sq: f64 = 0.0;
            var sd: f64 = 0.0;
            for (0..dim) |k| {
                const qv: f64 = q[qi * dim + k];
                const dv: f64 = d[di * dim + k];
                dot += qv * dv;
                sq += qv * qv;
                sd += dv * dv;
            }
            ref[qi * nd + di] = @floatCast(dot / (@sqrt(@max(sq, @as(f64, eps))) * @sqrt(@max(sd, @as(f64, eps)))));
        }
    }
    try testing.expect((try core.checkMaxAbsErr(scores, ref, 1e-5)) < 1e-5);
    try core.verifyTop1Matches(scores, ref, nq, nd);

    // Roofline-balanced GPU share helper: 100 * cpu_ms / (gpu_ms + cpu_ms) clamped to [50, 90].
    try testing.expectEqual(@as(u8, 78), core.computeRooflineGpuSharePct(16.9, 59.6));
    try testing.expectEqual(@as(u8, 75), core.computeRooflineGpuSharePct(12.0, 36.0));
    try testing.expectEqual(@as(u8, 50), core.computeRooflineGpuSharePct(20.0, 10.0));
    try testing.expectEqual(@as(u8, 90), core.computeRooflineGpuSharePct(1.0, 50.0));
    try testing.expectEqual(@as(u8, 65), core.computeRooflineGpuSharePct(0.0, 0.0));

    // Cache-line seam alignment helper catches misaligned odd-width seams and validates 4-row-aligned odd RGBA seams.
    try testing.expect(core.isCacheLineAligned(4 * 3853 * 16));
    try testing.expect(!core.isCacheLineAligned(1 * 3853 * 16));

    // Split seam validation: GPU-only (100%) and CPU-only (0%) on odd 3853x2177 have NO GPU/CPU seam
    // and must succeed; interior splits with align_rows=4 are strictly 64B-aligned; unaligned interior
    // splits (e.g. 1 row of odd width 3853) must return error.MisalignedSeam.
    const odd_row_bytes: usize = 3853 * 16;
    const shares_to_check = [_]u8{ 0, 1, 50, 65, 99, 100 };
    for (shares_to_check) |sh| {
        const tgt: schedule.ExecTarget = if (sh == 0) .cpu_only else if (sh == 100) .gpu_only else .hetero_split;
        const plan: schedule.HeteroPlan = .{
            .target = tgt,
            .gpu_share_pct = sh,
            .domain_relation = .same_memory_domain,
            .workload_class = .compute_bound,
            .cpu_threads = if (sh == 100) 0 else 12,
        };
        const sp = plan.splitRows(2177, 4);
        try core.validateSplitSeamAlignment(sp, odd_row_bytes);
        if (sh == 100) {
            try testing.expectEqual(@as(u32, 0), sp.cpu_rows);
            try testing.expectEqual(@as(u32, 2177), sp.gpu_rows);
        } else if (sp.gpu_rows > 0 and sp.cpu_rows > 0) {
            try testing.expect(core.isCacheLineAligned(@as(usize, sp.gpu_rows) * odd_row_bytes));
        }
    }
    try testing.expectError(
        error.MisalignedSeam,
        core.validateSplitSeamAlignment(.{ .gpu_rows = 1, .cpu_rows = 2176 }, odd_row_bytes),
    );
}

test "Pillar 2 verifyTop1Matches accepts exact and <= 1e-5 FP32 near-ties while rejecting real Top-1 errors" {
    // 1. Exact Top-1 match passes.
    const exact_got = [_]f32{ 0.10, 0.85, 0.42, 0.70 };
    const exact_ref = [_]f32{ 0.10, 0.85, 0.42, 0.70 };
    try core.verifyTop1Matches(&exact_got, &exact_ref, 1, 4);

    // 2. Genuine FP32 ULP near-tie (gap ~ 2e-7 <= 1e-5 on BOTH got and ref) passes cleanly.
    const tie_got = [_]f32{ 0.10, 0.8500002, 0.8500000, 0.70 };
    const tie_ref = [_]f32{ 0.10, 0.8500000, 0.8500002, 0.70 };
    try core.verifyTop1Matches(&tie_got, &tie_ref, 1, 4);

    // 3. Real Top-1 mismatch (gap > 1e-5) fails with error.Top1Mismatch.
    const bad_got = [_]f32{ 0.10, 0.85010, 0.85000, 0.70 };
    const bad_ref = [_]f32{ 0.10, 0.85000, 0.85010, 0.70 };
    try testing.expectError(error.Top1Mismatch, core.verifyTop1Matches(&bad_got, &bad_ref, 1, 4));

    // 4. Asymmetric gap (one side <= 1e-5, other side > 1e-5) still fails with error.Top1Mismatch.
    const asym_got = [_]f32{ 0.10, 0.8500002, 0.8500000, 0.70 };
    const asym_ref = [_]f32{ 0.10, 0.8490000, 0.8500000, 0.70 };
    try testing.expectError(error.Top1Mismatch, core.verifyTop1Matches(&asym_got, &asym_ref, 1, 4));
}

test "Pillar 3 hybrid independent-domain dispatch executes CPU CSR concurrently even at gpu_share_pct == 100" {
    cpu_exec.warmThreadPool(4);
    defer cpu_exec.shutdownThreadPool();

    // Unified slab layout: [stencil (1024B)] | [64B canary_a] | [csr_y (128B)] | [64B canary_b]
    var slab: [320]u32 align(64) = @splat(0);
    const stencil_u32 = slab[0..256];
    const canary_a = slab[256..272];
    const csr_u32 = slab[272..304];
    const canary_b = slab[304..320];

    const stencil_f32: []f32 = std.mem.bytesAsSlice(f32, std.mem.sliceAsBytes(stencil_u32));
    const csr_f32: []f32 = std.mem.bytesAsSlice(f32, std.mem.sliceAsBytes(csr_u32));
    poisonNan(stencil_f32);
    poisonNan(csr_f32);
    core.writeSeamCanary(canary_a, 0xabcd_1234);
    core.writeSeamCanary(canary_b, 0x5678_ef01);

    // Hybrid domain split plan always runs GPU dense domain (slot 0) and CPU sparse domain (slot 1)
    // concurrently regardless of user --gpu-share-pct (including 100%).
    const hybrid_plan = core.makeHybridDomainPlan(4);
    const DomainCtx = struct {
        st: []f32,
        cy: []f32,
        fn gpuDense(self: *@This(), _: u32, count: u32) anyerror!void {
            if (count == 0) return error.ExpectedGpuWork;
            for (self.st, 0..) |*v, i| v.* = @floatFromInt(i);
        }
        fn cpuSparse(self: *@This(), _: u32, count: u32) void {
            if (count == 0) return;
            for (self.cy, 0..) |*v, i| v.* = @floatFromInt(i + 100);
        }
    };
    var dctx: DomainCtx = .{ .st = stencil_f32, .cy = csr_f32 };
    try cpu_exec.runHeteroSplit(*DomainCtx, hybrid_plan, 2, 1, &dctx, DomainCtx.gpuDense, &dctx, DomainCtx.cpuSparse);

    try core.assertAllFinite(stencil_f32);
    try core.assertAllFinite(csr_f32);
    try core.verifySeamCanary(canary_a, 0xabcd_1234);
    try core.verifySeamCanary(canary_b, 0x5678_ef01);
}

test "SplitPolicy.auto_roofline routes all 6 soak pillars cleanly across 5700G, High-BW UMA, and Discrete PCIe" {
    const ryzen = schedule.CpuDeviceCaps.ryzen5700g();
    const vega = schedule.DeviceCaps.amdGfx90c();

    var hbw_cpu = ryzen;
    hbw_cpu.memory_topology = .unified_high_bw;
    hbw_cpu.est_mem_bw_gbps = 150;
    var hbw_gpu = vega;
    hbw_gpu.memory_topology = .unified_high_bw;

    const host = schedule.CpuDeviceCaps.hostDiscrete(8, 256);
    const nv = schedule.DeviceCaps.nvidiaSm89(58);

    // 1. forced_soak preserves legacy split share unconditionally.
    const forced_img = core.resolvePillarPlan(.forced_soak, .image, ryzen, vega, 78, 12, 3840, 2160, 0);
    try testing.expectEqual(schedule.ExecTarget.hetero_split, forced_img.target);
    try testing.expectEqual(@as(u8, 78), forced_img.gpu_share_pct);

    // 2. auto_roofline on Ryzen 7 5700G (unified_shared_bus, 44 GB/s, ridge ~8.73 FLOPs/B):
    //    - Image 4K (~4.4 FLOPs/B) -> bandwidth_bound -> gpu_only (100%G)
    const auto_img = core.resolvePillarPlan(.auto_roofline, .image, ryzen, vega, 78, 12, 3840, 2160, 0);
    try testing.expectEqual(schedule.WorkloadClass.bandwidth_bound, auto_img.workload_class);
    try testing.expectEqual(schedule.ExecTarget.gpu_only, auto_img.target);
    try testing.expectEqual(@as(u8, 100), auto_img.gpu_share_pct);

    //    - RAG Phase B cosine (streaming) -> bandwidth_bound -> gpu_only (100%G)
    const auto_rag = core.resolvePillarPlan(.auto_roofline, .rag, ryzen, vega, 75, 12, 256, 4096, 768);
    try testing.expectEqual(schedule.WorkloadClass.bandwidth_bound, auto_rag.workload_class);
    try testing.expectEqual(schedule.ExecTarget.gpu_only, auto_rag.target);
    try testing.expectEqual(@as(u8, 100), auto_rag.gpu_share_pct);

    //    - Physics (2D stencil + irregular CSR) -> irregular_hybrid -> compute_bound -> hetero_split
    const auto_phys = core.resolvePillarPlan(.auto_roofline, .physics, ryzen, vega, 50, 12, 2048, 2048, 65536);
    try testing.expectEqual(schedule.WorkloadClass.compute_bound, auto_phys.workload_class);
    try testing.expectEqual(schedule.ExecTarget.hetero_split, auto_phys.target);

    //    - Audio 30s burst (1500x201->80, AI ~4.05 FLOPs/B) -> bandwidth_bound -> gpu_only on 5700G
    const auto_aud_30s = core.resolvePillarPlan(.auto_roofline, .audio, ryzen, vega, 73, 12, 1500, 201, 80);
    try testing.expectEqual(schedule.WorkloadClass.bandwidth_bound, auto_aud_30s.workload_class);
    try testing.expectEqual(schedule.ExecTarget.gpu_only, auto_aud_30s.target);

    //    - Audio short micro-burst (100x201->80) -> launch_bound -> cpu_only
    const auto_aud_micro = core.resolvePillarPlan(.auto_roofline, .audio, ryzen, vega, 73, 12, 100, 201, 80);
    try testing.expectEqual(schedule.WorkloadClass.launch_bound, auto_aud_micro.workload_class);
    try testing.expectEqual(schedule.ExecTarget.cpu_only, auto_aud_micro.target);

    //    - Chaos GEMM 2048^3 FP32 -> compute_bound -> hetero_split (preserving measured share)
    const auto_chaos = core.resolvePillarPlan(.auto_roofline, .chaos, ryzen, vega, 60, 12, 2048, 2048, 2048);
    try testing.expectEqual(schedule.WorkloadClass.compute_bound, auto_chaos.workload_class);
    try testing.expectEqual(schedule.ExecTarget.hetero_split, auto_chaos.target);
    try testing.expectEqual(@as(u8, 60), auto_chaos.gpu_share_pct);

    //    - Qwen3-0.6B Prefill (T=256, N=3072, K=1024, F16) -> compute_bound -> hetero_split
    const auto_llm = core.resolvePillarPlan(.auto_roofline, .llm, ryzen, vega, 60, 12, 256, 3072, 1024);
    try testing.expectEqual(schedule.WorkloadClass.compute_bound, auto_llm.workload_class);
    try testing.expectEqual(schedule.ExecTarget.hetero_split, auto_llm.target);

    // 3. High-BW UMA (150 GB/s, ridge ~2.56): 4K Image crosses into compute_bound -> hetero_split!
    const hbw_img = core.resolvePillarPlan(.auto_roofline, .image, hbw_cpu, hbw_gpu, 78, 12, 3840, 2160, 0);
    try testing.expectEqual(schedule.WorkloadClass.compute_bound, hbw_img.workload_class);
    try testing.expectEqual(schedule.ExecTarget.hetero_split, hbw_img.target);

    // 4. Discrete PCIe GPU + Host CPU: even streaming RAG cosine splits across additive VRAM + DRAM!
    const pcie_rag = core.resolvePillarPlan(.auto_roofline, .rag, host, nv, 0, 8, 256, 4096, 768);
    try testing.expectEqual(schedule.WorkloadClass.bandwidth_bound, pcie_rag.workload_class);
    try testing.expectEqual(schedule.ExecTarget.hetero_split, pcie_rag.target);
    try testing.expectEqual(schedule.DomainRelation.independent_memory_domains, pcie_rag.domain_relation);

    // 5. Zero-dimension guards: any zero dim in .rag/.chaos/.llm returns zero WorkCost -> .launch_bound.
    const zero_pillars = [_]core.PillarId{ .rag, .chaos, .llm };
    const zero_triples = [_][3]u32{
        .{ 0, 1024, 768 },
        .{ 256, 0, 768 },
        .{ 256, 1024, 0 },
    };
    for (zero_pillars) |p| {
        for (zero_triples) |d| {
            const wc = core.pillarWorkCost(p, d[0], d[1], d[2]);
            try testing.expectEqual(@as(u64, 0), wc.flops);
            try testing.expectEqual(@as(u64, 0), wc.global_bytes);
            try testing.expectEqual(schedule.WorkloadClass.launch_bound, schedule.classifyWorkCost(ryzen, vega, wc));
        }
    }
}
