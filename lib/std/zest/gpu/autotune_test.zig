//! Unit tests for `std.zest.gpu.autotune` (disk-cached portable kernel auto-tuner).
//!
//! Exercises cache miss -> tune -> cache hit round-tripping, deterministic cache keys,
//! graceful skipping of unsupported/failing candidates, corrupted/truncated cache
//! recovery, `force_retune`, and `max_trials` limiting using isolated `testing.tmpDir`.

const std = @import("std");
const testing = std.testing;
const gpu = std.zest.gpu;
const schedule = gpu.schedule;
const autotune = gpu.autotune;

const MockCtx = struct {
    latencies: []const f64,
    fail_idx: ?usize = null,
    calls: usize = 0,

    fn bench(self: *MockCtx, idx: usize) anyerror!f64 {
        self.calls += 1;
        if (self.fail_idx) |f| {
            if (idx == f) return error.Unsupported;
        }
        return self.latencies[idx];
    }
};

test "cacheKeyBuf formats deterministic keys sensitive to caps, kernel, and shape" {
    const caps_a = schedule.DeviceCaps.amdGfx90c();
    const caps_b = schedule.DeviceCaps.nvidiaSm89(58);
    var buf1: [128]u8 = undefined;
    var buf2: [128]u8 = undefined;
    var buf3: [128]u8 = undefined;

    const k1 = try autotune.formatCacheKey(&buf1, .{
        .caps = caps_a,
        .kernel_name = "gemm_f32",
        .m = 512,
        .n = 512,
        .k = 512,
    });
    const k1_dup = try autotune.formatCacheKey(&buf2, .{
        .caps = caps_a,
        .kernel_name = "gemm_f32",
        .m = 512,
        .n = 512,
        .k = 512,
    });
    try testing.expectEqualStrings(k1, k1_dup);

    const k2 = try autotune.formatCacheKey(&buf3, .{
        .caps = caps_b,
        .kernel_name = "gemm_f32",
        .m = 512,
        .n = 512,
        .k = 512,
    });
    try testing.expect(!std.mem.eql(u8, k1, k2));

    const k3 = try autotune.formatCacheKey(&buf3, .{
        .caps = caps_a,
        .kernel_name = "gemm_f32",
        .m = 1024,
        .n = 512,
        .k = 512,
    });
    try testing.expect(!std.mem.eql(u8, k1, k3));
}

test "tune misses, selects lowest latency, persists atomically, and hits cache on retry" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();

    var dir_buf: [512]u8 = undefined;
    const cache_dir = try std.fmt.bufPrint(&dir_buf, "{s}/{s}", .{
        testing.TmpDir.parent_dir_path,
        tmp.sub_path,
    });

    const latencies = [_]f64{ 900.0, 420.0, 180.5, 250.0 };
    const candidates = [_]usize{ 0, 1, 2, 3 };
    var ctx: MockCtx = .{ .latencies = &latencies };

    const opts: autotune.TuneOptions = .{
        .cache_dir = cache_dir,
        .key = .{
            .caps = schedule.DeviceCaps.amdGfx90c(),
            .kernel_name = "gemm_f32",
            .m = 512,
            .n = 512,
            .k = 512,
        },
        .max_trials = 4,
        .policy = .cached,
    };

    const r1 = try autotune.tune(*MockCtx, opts, &candidates, &ctx, MockCtx.bench);
    try testing.expectEqual(autotune.TuneSource.tuned, r1.source);
    try testing.expectEqual(@as(usize, 2), r1.best_idx);
    try testing.expectApproxEqAbs(@as(f64, 180.5), r1.best_us, 1e-6);
    try testing.expectEqual(@as(usize, 4), r1.trials_run);
    try testing.expectEqual(@as(usize, 4), ctx.calls);

    // Second call must hit cache without calling bench_fn.
    ctx.calls = 0;
    const r2 = try autotune.tune(*MockCtx, opts, &candidates, &ctx, MockCtx.bench);
    try testing.expectEqual(autotune.TuneSource.cache_hit, r2.source);
    try testing.expectEqual(@as(usize, 2), r2.best_idx);
    try testing.expectApproxEqAbs(@as(f64, 180.5), r2.best_us, 1e-6);
    try testing.expectEqual(@as(usize, 0), r2.trials_run);
    try testing.expectEqual(@as(usize, 0), ctx.calls);

    // policy = .force_retune ignores cache and re-measures.
    var forced_opts = opts;
    forced_opts.policy = .force_retune;
    ctx.calls = 0;
    const r3 = try autotune.tune(*MockCtx, forced_opts, &candidates, &ctx, MockCtx.bench);
    try testing.expectEqual(autotune.TuneSource.tuned, r3.source);
    try testing.expectEqual(@as(usize, 2), r3.best_idx);
    try testing.expectEqual(@as(usize, 4), ctx.calls);
}

test "tune skips failing candidates and honors max_trials" {
    const latencies = [_]f64{ 500.0, 10.0, 120.0, 80.0 };
    const candidates = [_]usize{ 0, 1, 2, 3 };
    var ctx: MockCtx = .{ .latencies = &latencies, .fail_idx = 1 };

    const opts: autotune.TuneOptions = .{
        .cache_dir = null,
        .key = .{
            .caps = schedule.DeviceCaps.nvidiaSm89(58),
            .kernel_name = "gemm_f32",
            .m = 256,
            .n = 256,
            .k = 256,
        },
        .max_trials = 3,
    };

    const res = try autotune.tune(*MockCtx, opts, &candidates, &ctx, MockCtx.bench);
    try testing.expectEqual(autotune.TuneSource.tuned, res.source);
    // Candidates tried: 0 (500us), 1 (skipped error.Unsupported), 2 (120us). Stops before 3.
    try testing.expectEqual(@as(usize, 2), res.best_idx);
    try testing.expectApproxEqAbs(@as(f64, 120.0), res.best_us, 1e-6);
    try testing.expectEqual(@as(usize, 2), res.trials_run);
    try testing.expectEqual(@as(usize, 3), ctx.calls);
}

test "tune recovers cleanly from corrupted or truncated cache files" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();

    var dir_buf: [512]u8 = undefined;
    const cache_dir = try std.fmt.bufPrint(&dir_buf, "{s}/{s}", .{
        testing.TmpDir.parent_dir_path,
        tmp.sub_path,
    });

    const key = autotune.CacheKey{
        .caps = schedule.DeviceCaps.amdGfx90c(),
        .kernel_name = "gemm_corrupt",
        .m = 128,
        .n = 128,
        .k = 128,
    };
    const cache_path = try autotune.cacheFilePath(testing.allocator, cache_dir, key);
    defer testing.allocator.free(cache_path);
    const basename = std.fs.path.basename(cache_path);

    // Write garbage bytes matching the exact cache file path.
    var f = try tmp.dir.createFile(testing.io, basename, .{});
    try f.writeStreamingAll(testing.io, "not_a_valid_cache_entry\x00\xff");
    f.close(testing.io);

    const latencies = [_]f64{ 300.0, 99.25 };
    const candidates = [_]usize{ 0, 1 };
    var ctx: MockCtx = .{ .latencies = &latencies };

    const opts: autotune.TuneOptions = .{
        .cache_dir = cache_dir,
        .key = key,
        .max_trials = 2,
    };
    const r1 = try autotune.tune(*MockCtx, opts, &candidates, &ctx, MockCtx.bench);
    try testing.expectEqual(autotune.TuneSource.tuned, r1.source);
    try testing.expectEqual(@as(usize, 1), r1.best_idx);
    try testing.expectApproxEqAbs(@as(f64, 99.25), r1.best_us, 1e-6);

    // Rewritten cache must now be valid and hit.
    ctx.calls = 0;
    const r2 = try autotune.tune(*MockCtx, opts, &candidates, &ctx, MockCtx.bench);
    try testing.expectEqual(autotune.TuneSource.cache_hit, r2.source);
    try testing.expectEqual(@as(usize, 1), r2.best_idx);
    try testing.expectEqual(@as(usize, 0), ctx.calls);
}

test "tune returns error.NoViableCandidate when all candidates fail" {
    const latencies = [_]f64{100.0};
    const candidates = [_]usize{0};
    var ctx: MockCtx = .{ .latencies = &latencies, .fail_idx = 0 };
    const opts: autotune.TuneOptions = .{
        .cache_dir = null,
        .key = .{
            .caps = schedule.DeviceCaps.simDefault(),
            .kernel_name = "gemm_none",
            .m = 64,
            .n = 64,
            .k = 64,
        },
        .max_trials = 1,
    };
    try testing.expectError(error.NoViableCandidate, autotune.tune(*MockCtx, opts, &candidates, &ctx, MockCtx.bench));
}

test "tune rejects NaN, Inf, zero, and negative latencies from bench_fn" {
    const latencies = [_]f64{
        std.math.nan(f64),
        std.math.inf(f64),
        -std.math.inf(f64),
        0.0,
        -5.0,
        42.5,
    };
    const candidates = [_]usize{ 0, 1, 2, 3, 4, 5 };
    var ctx: MockCtx = .{ .latencies = &latencies };
    const opts: autotune.TuneOptions = .{
        .cache_dir = null,
        .io = testing.io,
        .key = .{
            .caps = schedule.DeviceCaps.simDefault(),
            .kernel_name = "gemm_bad_lat",
            .m = 64,
            .n = 64,
            .k = 64,
        },
        .max_trials = 6,
    };
    const res = try autotune.tune(*MockCtx, opts, &candidates, &ctx, MockCtx.bench);
    try testing.expectEqual(@as(usize, 5), res.best_idx);
    try testing.expectApproxEqAbs(@as(f64, 42.5), res.best_us, 1e-9);
    try testing.expectEqual(@as(usize, 1), res.trials_run);
}

test "tune preserves sub-microsecond latency (1e-8 us) through disk cache round-trip" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();

    var dir_buf: [512]u8 = undefined;
    const cache_dir = try std.fmt.bufPrint(&dir_buf, "{s}/{s}", .{
        testing.TmpDir.parent_dir_path,
        tmp.sub_path,
    });

    const latencies = [_]f64{ 1.0e-8, 2.0e-6 };
    const candidates = [_]usize{ 0, 1 };
    var ctx: MockCtx = .{ .latencies = &latencies };
    const opts: autotune.TuneOptions = .{
        .cache_dir = cache_dir,
        .io = testing.io,
        .key = .{
            .caps = schedule.DeviceCaps.nvidiaSm89(58),
            .kernel_name = "gemm_tiny_lat",
            .m = 64,
            .n = 64,
            .k = 64,
        },
        .max_trials = 2,
    };
    const r1 = try autotune.tune(*MockCtx, opts, &candidates, &ctx, MockCtx.bench);
    try testing.expectEqual(autotune.TuneSource.tuned, r1.source);
    try testing.expectApproxEqRel(@as(f64, 1.0e-8), r1.best_us, 1e-6);

    ctx.calls = 0;
    const r2 = try autotune.tune(*MockCtx, opts, &candidates, &ctx, MockCtx.bench);
    try testing.expectEqual(autotune.TuneSource.cache_hit, r2.source);
    try testing.expectEqual(@as(usize, 0), r2.best_idx);
    try testing.expectApproxEqRel(@as(f64, 1.0e-8), r2.best_us, 1e-6);
    try testing.expectEqual(@as(usize, 0), ctx.calls);
}

test "tune falls back to re-tuning when cached schedule_idx is no longer in candidates" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();

    var dir_buf: [512]u8 = undefined;
    const cache_dir = try std.fmt.bufPrint(&dir_buf, "{s}/{s}", .{
        testing.TmpDir.parent_dir_path,
        tmp.sub_path,
    });

    const key: autotune.CacheKey = .{
        .caps = schedule.DeviceCaps.amdGfx90c(),
        .kernel_name = "gemm_stale_idx",
        .m = 128,
        .n = 128,
        .k = 128,
    };
    const latencies = [_]f64{ 100.0, 50.0, 25.0 };
    var ctx: MockCtx = .{ .latencies = &latencies };

    // Populate cache with index 2.
    const r1 = try autotune.tune(*MockCtx, .{
        .cache_dir = cache_dir,
        .io = testing.io,
        .key = key,
        .max_trials = 3,
    }, &.{ 0, 1, 2 }, &ctx, MockCtx.bench);
    try testing.expectEqual(@as(usize, 2), r1.best_idx);

    // Retry with candidate set excluding 2 -> must miss and re-tune to 1.
    ctx.calls = 0;
    const r2 = try autotune.tune(*MockCtx, .{
        .cache_dir = cache_dir,
        .io = testing.io,
        .key = key,
        .max_trials = 2,
    }, &.{ 0, 1 }, &ctx, MockCtx.bench);
    try testing.expectEqual(autotune.TuneSource.tuned, r2.source);
    try testing.expectEqual(@as(usize, 1), r2.best_idx);
    try testing.expectEqual(@as(usize, 2), ctx.calls);
}

test "tune rejects empty or NUL-containing cache_dir safely without touching root" {
    const latencies = [_]f64{ 50.0, 20.0 };
    const candidates = [_]usize{ 0, 1 };
    var ctx: MockCtx = .{ .latencies = &latencies };

    try testing.expectError(error.InvalidCacheDir, autotune.tune(*MockCtx, .{
        .cache_dir = "",
        .io = testing.io,
        .key = .{ .caps = schedule.DeviceCaps.simDefault(), .kernel_name = "k", .m = 16, .n = 16, .k = 16 },
    }, &candidates, &ctx, MockCtx.bench));

    try testing.expectError(error.InvalidCacheDir, autotune.tune(*MockCtx, .{
        .cache_dir = "///",
        .io = testing.io,
        .key = .{ .caps = schedule.DeviceCaps.simDefault(), .kernel_name = "k", .m = 16, .n = 16, .k = 16 },
    }, &candidates, &ctx, MockCtx.bench));

    try testing.expectError(error.InvalidCacheDir, autotune.tune(*MockCtx, .{
        .cache_dir = "/tmp/bad\x00dir",
        .io = testing.io,
        .key = .{ .caps = schedule.DeviceCaps.simDefault(), .kernel_name = "k", .m = 16, .n = 16, .k = 16 },
    }, &candidates, &ctx, MockCtx.bench));

    try testing.expectEqual(@as(usize, 0), ctx.calls);
}

test "tune sanitizes path-traversal kernel_name inside cache_dir" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();

    var dir_buf: [512]u8 = undefined;
    const cache_dir = try std.fmt.bufPrint(&dir_buf, "{s}/{s}", .{
        testing.TmpDir.parent_dir_path,
        tmp.sub_path,
    });

    const key: autotune.CacheKey = .{
        .caps = schedule.DeviceCaps.simDefault(),
        .kernel_name = "../../evil",
        .m = 64,
        .n = 64,
        .k = 64,
    };
    const path = try autotune.cacheFilePath(testing.allocator, cache_dir, key);
    defer testing.allocator.free(path);
    try testing.expect(std.mem.indexOf(u8, std.fs.path.basename(path), "/") == null);
    try testing.expect(std.mem.indexOf(u8, std.fs.path.basename(path), "\\") == null);
    try testing.expect(std.mem.indexOf(u8, std.fs.path.basename(path), "..") == null);

    const latencies = [_]f64{ 10.0, 5.0 };
    var ctx: MockCtx = .{ .latencies = &latencies };
    const r1 = try autotune.tune(*MockCtx, .{
        .cache_dir = cache_dir,
        .io = testing.io,
        .key = key,
        .max_trials = 2,
    }, &.{ 0, 1 }, &ctx, MockCtx.bench);
    try testing.expectEqual(autotune.TuneSource.tuned, r1.source);
    try testing.expectEqual(@as(usize, 1), r1.best_idx);

    ctx.calls = 0;
    const r2 = try autotune.tune(*MockCtx, .{
        .cache_dir = cache_dir,
        .io = testing.io,
        .key = key,
        .max_trials = 2,
    }, &.{ 0, 1 }, &ctx, MockCtx.bench);
    try testing.expectEqual(autotune.TuneSource.cache_hit, r2.source);
    try testing.expectEqual(@as(usize, 1), r2.best_idx);
}

test "tune rejects oversized cache files exceeding max record length" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();

    var dir_buf: [512]u8 = undefined;
    const cache_dir = try std.fmt.bufPrint(&dir_buf, "{s}/{s}", .{
        testing.TmpDir.parent_dir_path,
        tmp.sub_path,
    });

    const key: autotune.CacheKey = .{
        .caps = schedule.DeviceCaps.amdGfx90c(),
        .kernel_name = "gemm_oversized",
        .m = 128,
        .n = 128,
        .k = 128,
    };
    const path = try autotune.cacheFilePath(testing.allocator, cache_dir, key);
    defer testing.allocator.free(path);
    const basename = std.fs.path.basename(path);

    var oversized: [200]u8 = @splat(' ');
    const prefix = "ZSTSCHED1 0 12.5";
    @memcpy(oversized[0..prefix.len], prefix);
    var f = try tmp.dir.createFile(testing.io, basename, .{});
    try f.writeStreamingAll(testing.io, &oversized);
    f.close(testing.io);

    const latencies = [_]f64{ 99.0, 11.0 };
    var ctx: MockCtx = .{ .latencies = &latencies };
    const r1 = try autotune.tune(*MockCtx, .{
        .cache_dir = cache_dir,
        .io = testing.io,
        .key = key,
        .max_trials = 2,
    }, &.{ 0, 1 }, &ctx, MockCtx.bench);
    try testing.expectEqual(autotune.TuneSource.tuned, r1.source);
    try testing.expectEqual(@as(usize, 1), r1.best_idx);
}

test "cache file paths distinguish subgroup_size, shared mem, threads, and regs_per_cu" {
    const base_caps = schedule.DeviceCaps.nvidiaSm89(58);
    var diff_sg = base_caps;
    diff_sg.subgroup_size = 64;
    var diff_smem = base_caps;
    diff_smem.max_shared_mem_per_wg = 32 * 1024;
    var diff_thr = base_caps;
    diff_thr.max_threads_per_wg = 512;
    var diff_regs = base_caps;
    diff_regs.regs_per_cu = 32768;

    const p0 = try autotune.cacheFilePath(testing.allocator, "/cache", .{ .caps = base_caps, .kernel_name = "g", .m = 512, .n = 512, .k = 512 });
    defer testing.allocator.free(p0);
    const p1 = try autotune.cacheFilePath(testing.allocator, "/cache", .{ .caps = diff_sg, .kernel_name = "g", .m = 512, .n = 512, .k = 512 });
    defer testing.allocator.free(p1);
    const p2 = try autotune.cacheFilePath(testing.allocator, "/cache", .{ .caps = diff_smem, .kernel_name = "g", .m = 512, .n = 512, .k = 512 });
    defer testing.allocator.free(p2);
    const p3 = try autotune.cacheFilePath(testing.allocator, "/cache", .{ .caps = diff_thr, .kernel_name = "g", .m = 512, .n = 512, .k = 512 });
    defer testing.allocator.free(p3);
    const p4 = try autotune.cacheFilePath(testing.allocator, "/cache", .{ .caps = diff_regs, .kernel_name = "g", .m = 512, .n = 512, .k = 512 });
    defer testing.allocator.free(p4);

    try testing.expect(!std.mem.eql(u8, p0, p1));
    try testing.expect(!std.mem.eql(u8, p0, p2));
    try testing.expect(!std.mem.eql(u8, p0, p3));
    try testing.expect(!std.mem.eql(u8, p0, p4));

    var diff_mma = base_caps;
    diff_mma.matrix_unit = .none;
    var diff_topo = base_caps;
    diff_topo.memory_topology = .unified_shared_bus;
    var diff_dom = base_caps;
    diff_dom.memory_domain_id = 0;

    const p5 = try autotune.cacheFilePath(testing.allocator, "/cache", .{ .caps = diff_mma, .kernel_name = "g", .m = 512, .n = 512, .k = 512 });
    defer testing.allocator.free(p5);
    const p6 = try autotune.cacheFilePath(testing.allocator, "/cache", .{ .caps = diff_topo, .kernel_name = "g", .m = 512, .n = 512, .k = 512 });
    defer testing.allocator.free(p6);
    const p7 = try autotune.cacheFilePath(testing.allocator, "/cache", .{ .caps = diff_dom, .kernel_name = "g", .m = 512, .n = 512, .k = 512 });
    defer testing.allocator.free(p7);

    try testing.expect(!std.mem.eql(u8, p0, p5));
    try testing.expect(!std.mem.eql(u8, p0, p6));
    try testing.expect(!std.mem.eql(u8, p0, p7));
}

test "tune handles max_trials == 0 cleanly with error.NoViableCandidate" {
    const latencies = [_]f64{10.0};
    var ctx: MockCtx = .{ .latencies = &latencies };
    try testing.expectError(error.NoViableCandidate, autotune.tune(*MockCtx, .{
        .cache_dir = null,
        .io = testing.io,
        .key = .{ .caps = schedule.DeviceCaps.simDefault(), .kernel_name = "zero_trials", .m = 64, .n = 64, .k = 64 },
        .max_trials = 0,
    }, &.{0}, &ctx, MockCtx.bench));
    try testing.expectEqual(@as(usize, 0), ctx.calls);
}

test "autotune cache keys support Backend.cpu and hetero split tuning round-trip" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();

    var dir_buf: [512]u8 = undefined;
    const cache_dir = try std.fmt.bufPrint(&dir_buf, "{s}/{s}", .{
        testing.TmpDir.parent_dir_path,
        tmp.sub_path,
    });

    var cpu_caps = schedule.DeviceCaps.amdGfx90c();
    cpu_caps.backend = .cpu;
    const gpu_caps = schedule.DeviceCaps.amdGfx90c();

    var key_buf: [128]u8 = undefined;
    const cpu_key_str = try autotune.formatCacheKey(&key_buf, .{
        .caps = cpu_caps,
        .kernel_name = "hetero_gemm_f32",
        .m = 1024,
        .n = 1024,
        .k = 1024,
    });
    try testing.expect(std.mem.startsWith(u8, cpu_key_str, "cpu_"));

    const p_cpu = try autotune.cacheFilePath(testing.allocator, cache_dir, .{
        .caps = cpu_caps,
        .kernel_name = "hetero_gemm_f32",
        .m = 1024,
        .n = 1024,
        .k = 1024,
    });
    defer testing.allocator.free(p_cpu);
    const p_gpu = try autotune.cacheFilePath(testing.allocator, cache_dir, .{
        .caps = gpu_caps,
        .kernel_name = "hetero_gemm_f32",
        .m = 1024,
        .n = 1024,
        .k = 1024,
    });
    defer testing.allocator.free(p_gpu);
    try testing.expect(!std.mem.eql(u8, p_cpu, p_gpu));

    // Disk-cached hetero plan selection across default_hetero_gpu_shares indices.
    const latencies = [_]f64{ 7200.0, 5100.0, 3950.0, 3820.0, 4200.0, 4900.0, 6450.0 };
    const candidates = [_]usize{ 2, 3, 4, 1, 5, 6, 0 };
    var ctx: MockCtx = .{ .latencies = &latencies };
    const opts: autotune.TuneOptions = .{
        .cache_dir = cache_dir,
        .io = testing.io,
        .key = .{
            .caps = gpu_caps,
            .kernel_name = "hetero_gemm_f32",
            .m = 1024,
            .n = 1024,
            .k = 1024,
        },
        .max_trials = 7,
    };

    const r1 = try autotune.tune(*MockCtx, opts, &candidates, &ctx, MockCtx.bench);
    try testing.expectEqual(autotune.TuneSource.tuned, r1.source);
    try testing.expectEqual(@as(usize, 3), r1.best_idx); // 65% GPU share wins

    ctx.calls = 0;
    const r2 = try autotune.tune(*MockCtx, opts, &candidates, &ctx, MockCtx.bench);
    try testing.expectEqual(autotune.TuneSource.cache_hit, r2.source);
    try testing.expectEqual(@as(usize, 3), r2.best_idx);
    try testing.expectEqual(@as(usize, 0), ctx.calls);
}
