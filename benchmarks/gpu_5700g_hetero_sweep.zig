//! Live Ryzen 7 5700G APU Power-Budget (PPT), Thread-Count, & Shape Sweep Benchmark.
//!
//! Why: Quantifies the real hardware trade-off on a power-limited unified-memory APU
//! (Ryzen 7 5700G: 8c/16t Zen 3 AVX2 + Vega 8 `/dev/kfd` sharing a 65W/88W PPT envelope
//! and DDR4 memory bus):
//! - Does capping CPU workers to `8` physical cores (no SMT) leave more PPT headroom for
//!   Vega 8 `sclk` and deliver higher sustained combined CPU+GPU GFLOP/s than `16` SMT threads?
//! - Across square FP32 GEMMs (`512^3` through sustained `4096^3`) and rectangular LLM
//!   FP16-weight prefill shapes (`Qwen3-0.6B` `[64..512 x 3072 x 1024]` and `Qwen3-4B`
//!   `[128..256 x 9728 x 2560]`), what `(gpu_share_pct, cpu_threads)` pair maximizes
//!   combined throughput with verified NaN-poisoned FP32 parity?
//!
//! How:
//! - Strictly follows AMD `/dev/kfd` PASID hygiene: all large page-aligned host slabs
//!   (`3 x 64 MiB` reused across all shapes), `.hsaco` binaries, and the KFD host
//!   `ArenaAllocator` are declared strictly BEFORE `KfdDevice.init()` and released strictly
//!   AFTER `KfdDevice.deinit()`.
//! - Registers read-only inputs (`A`, `B`/`W_f16`) via `registerUserPtrNonCoherent` (full
//!   GPU L1/L2 + CPU L1/L2/L3 caching) and output `C` via coherent `registerUserPtr` so
//!   concurrent GPU `[0..gpu_rows)` and CPU `[gpu_rows..M)` writes coalesce zero-copy.
//! - Samples live sysfs APU PPT power (`/sys/class/hwmon/hwmon*/power1_input` or
//!   `power1_average`) and Vega 8 `sclk` (`/sys/class/hwmon/hwmon*/freq1_input` /
//!   `pp_dpm_sclk`) mid-run during sustained loops.

const std = @import("std");
const linux = std.os.linux;
const gpu = std.zest.gpu;
const gk = gpu.kernel;
const kfd = gpu.kfd;
const schedule = gpu.schedule;
const cpu_exec = gpu.cpu_exec;

/// Push-constant root matching `benchmarks/gpu_kernels_src/gemm_portable.zest` (64 B).
const GemmF32Push = extern struct {
    a: gk.ConstGlobalSlice(f32),
    b: gk.ConstGlobalSlice(f32),
    c: gk.GlobalSlice(f32),
    m: u32,
    n: u32,
    k: u32,
    pad: u32 = 0,
};

/// Push-constant root matching `benchmarks/gpu_kernels_src/qwen3/qwen3_f16_gemm_nt_portable.zest` (64 B).
const GemmF16NtPush = extern struct {
    a: gk.ConstGlobalSlice(f32),
    w: gk.ConstGlobalSlice(u16),
    c: gk.GlobalSlice(f32),
    m: u32,
    n: u32,
    k: u32,
    pad: u32 = 0,
};

comptime {
    std.debug.assert(@sizeOf(GemmF32Push) == 64);
    std.debug.assert(@sizeOf(GemmF16NtPush) == 64);
}

const SweepOptions = struct {
    gemm_dir: ?[]const u8 = null,
    qwen3_gemm_hsaco: ?[]const u8 = null,
};

/// Live APU power/clock snapshot read directly from Linux sysfs hwmon/DRM.
/// Optional fields distinguish absent sensors (`null`) from real readings so missing
/// sysfs nodes never silently skew averages toward `0.0`.
const ApuTelemetry = struct {
    ppt_watts: ?f64 = null,
    sclk_mhz: ?f64 = null,
};

fn fmtPathZ(buf: []u8, comptime fmt: []const u8, args: anytype) ?[:0]const u8 {
    if (buf.len == 0) return null;
    const s = std.fmt.bufPrint(buf[0 .. buf.len - 1], fmt, args) catch return null;
    buf[s.len] = 0;
    return buf[0..s.len :0];
}

/// Resolved sysfs sensor file paths discovered once before KFD init.
const SensorPaths = struct {
    ppt_path: [128]u8 = @splat(0),
    ppt_len: usize = 0,
    sclk_freq_path: [128]u8 = @splat(0),
    sclk_freq_len: usize = 0,
    dpm_sclk_path: [128]u8 = @splat(0),
    dpm_sclk_len: usize = 0,

    fn discover() SensorPaths {
        var sp: SensorPaths = .{};
        // Probe hwmon0..hwmon15 for `amdgpu`
        for (0..16) |idx| {
            var name_path_buf: [128]u8 = undefined;
            const name_path = fmtPathZ(&name_path_buf, "/sys/class/hwmon/hwmon{d}/name", .{idx}) orelse continue;
            var name_buf: [64]u8 = undefined;
            const name = readSysfsSmall(name_path.ptr, &name_buf) orelse continue;
            if (!std.mem.eql(u8, name, "amdgpu")) continue;

            // Try power1_input then power1_average
            var pbuf: [128]u8 = undefined;
            if (fmtPathZ(&pbuf, "/sys/class/hwmon/hwmon{d}/power1_input", .{idx})) |p1| {
                if (canReadSysfs(p1.ptr)) {
                    @memcpy(sp.ppt_path[0..p1.len], p1);
                    sp.ppt_len = p1.len;
                }
            }
            if (sp.ppt_len == 0) {
                if (fmtPathZ(&pbuf, "/sys/class/hwmon/hwmon{d}/power1_average", .{idx})) |p2| {
                    if (canReadSysfs(p2.ptr)) {
                        @memcpy(sp.ppt_path[0..p2.len], p2);
                        sp.ppt_len = p2.len;
                    }
                }
            }

            if (fmtPathZ(&pbuf, "/sys/class/hwmon/hwmon{d}/freq1_input", .{idx})) |f1| {
                if (canReadSysfs(f1.ptr)) {
                    @memcpy(sp.sclk_freq_path[0..f1.len], f1);
                    sp.sclk_freq_len = f1.len;
                }
            }
            break;
        }
        // Probe DRM card0..card3 for pp_dpm_sclk
        for (0..4) |c| {
            var dbuf: [128]u8 = undefined;
            const dp = fmtPathZ(&dbuf, "/sys/class/drm/card{d}/device/pp_dpm_sclk", .{c}) orelse continue;
            if (canReadSysfs(dp.ptr)) {
                @memcpy(sp.dpm_sclk_path[0..dp.len], dp);
                sp.dpm_sclk_len = dp.len;
                break;
            }
        }
        return sp;
    }

    fn sample(self: *const SensorPaths) ApuTelemetry {
        var out: ApuTelemetry = .{};
        var buf: [256]u8 = undefined;
        if (self.ppt_len > 0) {
            if (readSysfsSmall(@ptrCast(self.ppt_path[0..self.ppt_len :0]), &buf)) |txt| {
                if (std.fmt.parseInt(u64, txt, 10)) |uw| {
                    out.ppt_watts = @as(f64, @floatFromInt(uw)) / 1_000_000.0;
                } else |_| {}
            }
        }
        if (self.sclk_freq_len > 0) {
            if (readSysfsSmall(@ptrCast(self.sclk_freq_path[0..self.sclk_freq_len :0]), &buf)) |txt| {
                if (std.fmt.parseInt(u64, txt, 10)) |hz| {
                    out.sclk_mhz = @as(f64, @floatFromInt(hz)) / 1_000_000.0;
                } else |_| {}
            }
        }
        if (out.sclk_mhz == null and self.dpm_sclk_len > 0) {
            if (readSysfsSmall(@ptrCast(self.dpm_sclk_path[0..self.dpm_sclk_len :0]), &buf)) |txt| {
                var lines = std.mem.splitScalar(u8, txt, '\n');
                while (lines.next()) |line| {
                    if (std.mem.indexOfScalar(u8, line, '*') != null) {
                        if (std.mem.indexOf(u8, line, "Mhz")) |end_i| {
                            if (std.mem.indexOfScalar(u8, line, ':')) |colon| {
                                const num_str = std.mem.trim(u8, line[colon + 1 .. end_i], " \t");
                                if (std.fmt.parseInt(u64, num_str, 10)) |mhz| {
                                    out.sclk_mhz = @floatFromInt(mhz);
                                } else |_| {}
                            }
                        }
                    }
                }
            }
        }
        return out;
    }
};

fn canReadSysfs(path_z: [*:0]const u8) bool {
    var buf: [64]u8 = undefined;
    return readSysfsSmall(path_z, &buf) != null;
}

fn readSysfsSmall(path_z: [*:0]const u8, buf: []u8) ?[]const u8 {
    const fd_rc = linux.open(path_z, .{ .ACCMODE = .RDONLY, .CLOEXEC = true }, 0);
    if (linux.errno(fd_rc) != .SUCCESS) return null;
    const fd: linux.fd_t = @intCast(fd_rc);
    defer _ = linux.close(fd);
    const n_rc = linux.read(fd, buf.ptr, buf.len);
    if (linux.errno(n_rc) != .SUCCESS or n_rc == 0) return null;
    return std.mem.trim(u8, buf[0..n_rc], " \t\r\n");
}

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

fn fillDeterministicF16(buf: []u16, seed: u64) void {
    var s: u64 = seed;
    for (buf) |*v| {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        const u: f32 = @floatFromInt(@as(u32, @truncate(s & 0xFFFF)));
        const f: f32 = ((u / 65535.0) - 0.5) * 0.5;
        v.* = @bitCast(@as(f16, @floatCast(f)));
    }
}

fn f16BitsToF32(h: u16) f32 {
    return @floatCast(@as(f16, @bitCast(h)));
}

fn verifyGemmF32Parity(
    a: []const f32,
    b: []const f32,
    c: []const f32,
    m: u32,
    n: u32,
    k: u32,
    seam_row: u32,
    tol: f64,
) !f64 {
    const total: usize = @as(usize, m) * @as(usize, n);
    var max_err: f64 = 0.0;

    const checkPt = struct {
        fn err(am: []const f32, bm: []const f32, cm: []const f32, nu: usize, ku: usize, r: usize, col: usize) f64 {
            const val = cm[r * nu + col];
            if (!std.math.isFinite(val)) return std.math.inf(f64);
            var acc: f64 = 0.0;
            for (0..ku) |kk| acc += @as(f64, am[r * ku + kk]) * @as(f64, bm[kk * nu + col]);
            return @abs(@as(f64, val) - acc);
        }
    }.err;

    const probe_rows = [_]usize{
        0,
        if (seam_row > 0 and seam_row < m) @as(usize, seam_row) - 1 else 0,
        if (seam_row < m) @as(usize, seam_row) else @as(usize, m) - 1,
        @as(usize, m) - 1,
    };
    const probe_cols = [_]usize{ 0, @as(usize, n) / 2, @as(usize, n) - 1 };
    for (probe_rows) |pr| {
        for (probe_cols) |pc| {
            max_err = @max(max_err, checkPt(a, b, c, n, k, pr, pc));
        }
    }
    const samples: usize = 512;
    var stride: usize = (total / samples) | 1;
    while (std.math.gcd(total, stride) != 1) stride += 2;
    var flat: usize = 0;
    for (0..samples) |_| {
        const idx = flat % total;
        max_err = @max(max_err, checkPt(a, b, c, n, k, idx / n, idx % n));
        flat +%= stride;
    }
    if (!std.math.isFinite(max_err) or max_err > tol) return error.ParityMismatch;
    return max_err;
}

fn verifyGemmF16NtParity(
    a: []const f32,
    w_f16: []const u16,
    c: []const f32,
    m: u32,
    n: u32,
    k: u32,
    seam_row: u32,
    tol: f64,
) !f64 {
    const total: usize = @as(usize, m) * @as(usize, n);
    var max_err: f64 = 0.0;

    const checkPt = struct {
        fn err(am: []const f32, wm: []const u16, cm: []const f32, nu: usize, ku: usize, r: usize, col: usize) f64 {
            const val = cm[r * nu + col];
            if (!std.math.isFinite(val)) return std.math.inf(f64);
            var acc: f64 = 0.0;
            for (0..ku) |kk| acc += @as(f64, am[r * ku + kk]) * @as(f64, f16BitsToF32(wm[col * ku + kk]));
            return @abs(@as(f64, val) - acc);
        }
    }.err;

    const probe_rows = [_]usize{
        0,
        if (seam_row > 0 and seam_row < m) @as(usize, seam_row) - 1 else 0,
        if (seam_row < m) @as(usize, seam_row) else @as(usize, m) - 1,
        @as(usize, m) - 1,
    };
    const probe_cols = [_]usize{ 0, @as(usize, n) / 2, @as(usize, n) - 1 };
    for (probe_rows) |pr| {
        for (probe_cols) |pc| {
            max_err = @max(max_err, checkPt(a, w_f16, c, n, k, pr, pc));
        }
    }
    const samples: usize = 512;
    var stride: usize = (total / samples) | 1;
    while (std.math.gcd(total, stride) != 1) stride += 2;
    var flat: usize = 0;
    for (0..samples) |_| {
        const idx = flat % total;
        max_err = @max(max_err, checkPt(a, w_f16, c, n, k, idx / n, idx % n));
        flat +%= stride;
    }
    if (!std.math.isFinite(max_err) or max_err > tol) return error.ParityMismatch;
    return max_err;
}

const GpuF32Ctx = struct {
    dev: *kfd.KfdDevice,
    kern: kfd.HsacoKernel,
    sched: schedule.GemmSchedule,
    a_va: u64,
    b_va: u64,
    c_va: u64,
    n: u32,
    k: u32,

    fn run(self: *GpuF32Ctx, row_start: u32, row_count: u32) anyerror!void {
        if (row_count == 0) return;
        const a_off: u64 = @as(u64, row_start) * @as(u64, self.k) * 4;
        const c_off: u64 = @as(u64, row_start) * @as(u64, self.n) * 4;
        const push: GemmF32Push = .{
            .a = gk.ConstGlobalSlice(f32).init(self.a_va + a_off, row_count * self.k),
            .b = gk.ConstGlobalSlice(f32).init(self.b_va, self.k * self.n),
            .c = gk.GlobalSlice(f32).init(self.c_va + c_off, row_count * self.n),
            .m = row_count,
            .n = self.n,
            .k = self.k,
        };
        const grid = self.sched.gridDims(row_count, self.n);
        const wg = [3]u32{ self.sched.threadsPerWg(), 1, 1 };
        const grid3 = [3]u32{ grid[0] * wg[0], grid[1] * wg[1], 1 };
        const sig = try self.dev.allocSignal();
        errdefer self.dev.releaseSignal(sig);
        try self.dev.enqueueScoped(
            self.kern,
            grid3,
            wg,
            std.mem.asBytes(&push),
            true,
            .system,
            .system,
            sig,
        );
        try self.dev.submitAndWaitTimeout(sig, 30_000_000_000);
    }
};

const CpuF32Ctx = struct {
    a: []const f32,
    b: []const f32,
    c: []f32,
    n: u32,
    k: u32,
    threads: u32,

    fn run(self: *CpuF32Ctx, row_start: u32, row_count: u32) void {
        cpu_exec.gemmF32Rows(self.a, self.b, self.c, row_start, row_count, self.n, self.k, self.threads);
    }
};

const GpuF16NtCtx = struct {
    dev: *kfd.KfdDevice,
    kern: kfd.HsacoKernel,
    a_va: u64,
    w_va: u64,
    c_va: u64,
    n: u32,
    k: u32,

    fn run(self: *GpuF16NtCtx, row_start: u32, row_count: u32) anyerror!void {
        if (row_count == 0) return;
        const a_off: u64 = @as(u64, row_start) * @as(u64, self.k) * 4;
        const c_off: u64 = @as(u64, row_start) * @as(u64, self.n) * 4;
        const push: GemmF16NtPush = .{
            .a = gk.ConstGlobalSlice(f32).init(self.a_va + a_off, row_count * self.k),
            .w = gk.ConstGlobalSlice(u16).init(self.w_va, self.n * self.k),
            .c = gk.GlobalSlice(f32).init(self.c_va + c_off, row_count * self.n),
            .m = row_count,
            .n = self.n,
            .k = self.k,
        };
        const gx: u32 = (self.n + 63) / 64;
        const gy: u32 = (row_count + 63) / 64;
        const sig = try self.dev.allocSignal();
        errdefer self.dev.releaseSignal(sig);
        try self.dev.enqueueScoped(
            self.kern,
            .{ gx * 256, gy, 1 },
            .{ 256, 1, 1 },
            std.mem.asBytes(&push),
            true,
            .system,
            .system,
            sig,
        );
        try self.dev.submitAndWaitTimeout(sig, 30_000_000_000);
    }
};

const CpuF16NtCtx = struct {
    a: []const f32,
    w: []const u16,
    c: []f32,
    n: u32,
    k: u32,
    threads: u32,

    fn run(self: *CpuF16NtCtx, row_start: u32, row_count: u32) void {
        cpu_exec.gemmF16WeightNtRows(self.a, self.w, self.c, row_start, row_count, self.n, self.k, self.threads, .overwrite);
    }
};

fn parseArgs(args: std.process.Args) !SweepOptions {
    var opts: SweepOptions = .{};
    var it = args.iterate();
    _ = it.next();
    while (it.next()) |arg| {
        if (std.mem.eql(u8, arg, "--gemm-dir")) {
            opts.gemm_dir = it.next() orelse return error.MissingArg;
        } else if (std.mem.eql(u8, arg, "--qwen3-gemm-hsaco")) {
            opts.qwen3_gemm_hsaco = it.next() orelse return error.MissingArg;
        } else {
            std.debug.print("unknown flag: {s}\n", .{arg});
            return error.InvalidArgument;
        }
    }
    return opts;
}

const EvalResult = struct {
    gflops: f64,
    med_ms: f64,
    ppt_w: ?f64,
    sclk_mhz: ?f64,
};

fn fmtOptF64(buf: []u8, val: ?f64, comptime fmt: []const u8) []const u8 {
    if (val) |v| {
        return std.fmt.bufPrint(buf, fmt, .{v}) catch "ERR";
    }
    return "N/A";
}

pub fn main(init: std.process.Init) !void {
    const gpa = std.heap.page_allocator;
    const io = init.io;
    const opts = try parseArgs(init.minimal.args);
    const gemm_dir = opts.gemm_dir orelse {
        std.debug.print("usage: gpu_5700g_hetero_sweep --gemm-dir <autosched_gen_dir> --qwen3-gemm-hsaco <qwen3_f16_gemm_nt_portable_overwrite.hsaco>\n", .{});
        return error.MissingRequiredArg;
    };
    const qwen3_gemm_hsaco = opts.qwen3_gemm_hsaco orelse {
        std.debug.print("usage: gpu_5700g_hetero_sweep --gemm-dir <autosched_gen_dir> --qwen3-gemm-hsaco <qwen3_f16_gemm_nt_portable_overwrite.hsaco>\n", .{});
        return error.MissingRequiredArg;
    };
    const sensors = SensorPaths.discover();

    const cpu_caps = cpu_exec.detectHostCpuCaps();
    const idle_tel = sensors.sample();
    var p_buf: [24]u8 = undefined;
    var s_buf: [24]u8 = undefined;
    std.debug.print(
        "=== Ryzen 7 5700G APU Power-Budget & Hetero Shape Sweep ===\n" ++
            "CPU: {d}c/{d}t SIMD={d}b | Idle PPT={s}W | Idle SCLK={s} MHz\n",
        .{
            cpu_caps.physical_cores,
            cpu_caps.logical_threads,
            cpu_caps.simd_width_bits,
            fmtOptF64(&p_buf, idle_tel.ppt_watts, "{d:.1}"),
            fmtOptF64(&s_buf, idle_tel.sclk_mhz, "{d:.0}"),
        },
    );

    // Pre-load all .hsaco files BEFORE KfdDevice.init() (strict KFD PASID hygiene).
    const gemm_sched_indices = [_]usize{ 3, 4, 5, 6, 7 };
    var gemm_elfs: [gemm_sched_indices.len][]u8 = undefined;
    var loaded_elfs: usize = 0;
    defer {
        for (gemm_elfs[0..loaded_elfs]) |e| gpa.free(e);
    }
    for (gemm_sched_indices, 0..) |s_idx, i| {
        var path_buf: [256]u8 = undefined;
        const path = try std.fmt.bufPrint(&path_buf, "{s}/k_{d}.hsaco", .{ gemm_dir, s_idx });
        gemm_elfs[i] = try readFileAlloc(io, gpa, path);
        loaded_elfs += 1;
    }
    const qwen3_nt_elf = try readFileAlloc(io, gpa, qwen3_gemm_hsaco);
    defer gpa.free(qwen3_nt_elf);

    // Allocate 3 x 64 MiB page-aligned host slabs BEFORE KfdDevice.init() (covers up to 4096^3
    // FP32 and [256 x 9728 x 2560] FP16 weights with zero reallocations or munmaps).
    const slab_bytes: usize = 4096 * 4096 * 4;
    const a_pages = try mmapHostPages(slab_bytes);
    defer munmapHostPages(a_pages);
    const b_pages = try mmapHostPages(slab_bytes);
    defer munmapHostPages(b_pages);
    const c_pages = try mmapHostPages(slab_bytes);
    defer munmapHostPages(c_pages);

    const a_f32: []f32 = @alignCast(std.mem.bytesAsSlice(f32, a_pages));
    const b_f32: []f32 = @alignCast(std.mem.bytesAsSlice(f32, b_pages));
    const c_f32: []f32 = @alignCast(std.mem.bytesAsSlice(f32, c_pages));
    const w_f16: []u16 = @alignCast(std.mem.bytesAsSlice(u16, b_pages));

    fillDeterministicF32(a_f32, 0x9e37_79b9_7f4a_7c15);
    fillDeterministicF32(b_f32, 0xd1b5_4a32_d192_ed03);
    @memset(c_f32, 0.0);
    kfd.flushCacheRange(@intFromPtr(a_pages.ptr), a_pages.len);
    kfd.flushCacheRange(@intFromPtr(b_pages.ptr), b_pages.len);

    // Pre-warm persistent CPU worker pool BEFORE KfdDevice.init() so ZERO clone/mmap/munmap
    // syscalls occur while /dev/kfd PASID is live, and tear down strictly AFTER KfdDevice.deinit().
    cpu_exec.warmThreadPool(16);
    defer cpu_exec.shutdownThreadPool();

    // KFD PASID scope: ArenaAllocator declared strictly BEFORE KfdDevice.
    {
        var kfd_arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
        defer kfd_arena.deinit();

        var dev = try kfd.KfdDevice.init(kfd_arena.allocator());
        defer dev.deinit();

        var a_buf = try dev.registerUserPtrNonCoherent(a_pages);
        defer dev.freeBuffer(&a_buf);
        var b_buf = try dev.registerUserPtrNonCoherent(b_pages);
        defer dev.freeBuffer(&b_buf);
        var c_buf = try dev.registerUserPtr(c_pages);
        defer dev.freeBuffer(&c_buf);

        var gemm_mods: [gemm_sched_indices.len]kfd.HsacoModule = undefined;
        var gemm_kerns: [gemm_sched_indices.len]kfd.HsacoKernel = undefined;
        var mods_loaded: usize = 0;
        defer {
            for (0..mods_loaded) |i| gemm_mods[i].deinit(&dev);
        }
        for (gemm_elfs, 0..) |elf, i| {
            gemm_mods[i] = try dev.loadHsaco(elf);
            gemm_kerns[i] = try gemm_mods[i].getKernel("main");
            mods_loaded += 1;
        }
        var qwen3_mod = try dev.loadHsaco(qwen3_nt_elf);
        defer qwen3_mod.deinit(&dev);
        const qwen3_kern = try qwen3_mod.getKernel("main");

        // Probe fastest AMDGCN FP32 GEMM kernel among k_3..k_7 on 1024^3.
        var best_k_slot: usize = 0;
        var best_k_us: f64 = std.math.inf(f64);
        for (gemm_sched_indices, 0..) |_, i| {
            var gctx: GpuF32Ctx = .{
                .dev = &dev,
                .kern = gemm_kerns[i],
                .sched = schedule.default_gemm_schedules[gemm_sched_indices[i]],
                .a_va = a_buf.va_addr,
                .b_va = b_buf.va_addr,
                .c_va = c_buf.va_addr,
                .n = 1024,
                .k = 1024,
            };
            try gctx.run(0, 1024);
            var times: [3]f64 = undefined;
            for (&times) |*t| {
                const t0 = nowNs(io);
                try gctx.run(0, 1024);
                t.* = @as(f64, @floatFromInt(nowNs(io) - t0)) / 1_000.0;
            }
            const med = medianF64(&times);
            if (med < best_k_us) {
                best_k_us = med;
                best_k_slot = i;
            }
        }
        const best_sched = schedule.default_gemm_schedules[gemm_sched_indices[best_k_slot]];
        const best_kern = gemm_kerns[best_k_slot];
        std.debug.print(
            "Selected FP32 GPU kernel: k_{d} ({d}x{d}x{d}, {d}x{d} tile) = {d:.1} GFLOP/s @ 1024^3\n\n",
            .{
                gemm_sched_indices[best_k_slot],
                best_sched.bm,
                best_sched.bn,
                best_sched.bk,
                best_sched.tm,
                best_sched.tn,
                gemmGflops(1024, 1024, 1024, best_k_us),
            },
        );

        const thread_counts = [_]u32{ 4, 8, 12, 16 };
        const shares = [_]u8{ 0, 50, 60, 65, 70, 75, 100 };

        // =========================================================================
        // SWEEP A: FP32 Square GEMM (512^3, 1024^3, 2048^3, sustained 4096^3)
        // =========================================================================
        std.debug.print("=== SWEEP A: FP32 Square GEMM (512^3 -> 4096^3 sustained) ===\n", .{});
        const sq_shapes = [_]struct { dim: u32, iters: usize, warmups: usize }{
            .{ .dim = 512, .iters = 7, .warmups = 2 },
            .{ .dim = 1024, .iters = 5, .warmups = 2 },
            .{ .dim = 2048, .iters = 5, .warmups = 1 },
            .{ .dim = 4096, .iters = 3, .warmups = 1 },
        };

        for (sq_shapes) |sq| {
            const dim = sq.dim;
            const align_rows: u32 = best_sched.bm;
            const a_slice = a_f32[0 .. @as(usize, dim) * dim];
            const b_slice = b_f32[0 .. @as(usize, dim) * dim];
            const c_slice = c_f32[0 .. @as(usize, dim) * dim];

            const evalSquare = struct {
                fn run(
                    io_in: std.Io,
                    sp: *const SensorPaths,
                    dev_p: *kfd.KfdDevice,
                    kern_p: kfd.HsacoKernel,
                    sched_p: schedule.GemmSchedule,
                    a_va: u64,
                    b_va: u64,
                    c_va: u64,
                    am: []const f32,
                    bm: []const f32,
                    cm: []f32,
                    m_dim: u32,
                    align_r: u32,
                    share: u8,
                    thr: u32,
                    warmups: usize,
                    iters: usize,
                ) !EvalResult {
                    const target: schedule.ExecTarget = if (share == 0)
                        .cpu_only
                    else if (share == 100)
                        .gpu_only
                    else
                        .hetero_split;
                    const plan: schedule.HeteroPlan = .{
                        .target = target,
                        .gpu_share_pct = share,
                        .domain_relation = .same_memory_domain,
                        .workload_class = .compute_bound,
                        .cpu_threads = if (share == 100) 0 else @intCast(thr),
                    };
                    var gctx: GpuF32Ctx = .{
                        .dev = dev_p,
                        .kern = kern_p,
                        .sched = sched_p,
                        .a_va = a_va,
                        .b_va = b_va,
                        .c_va = c_va,
                        .n = m_dim,
                        .k = m_dim,
                    };
                    var cctx: CpuF32Ctx = .{
                        .a = am,
                        .b = bm,
                        .c = cm,
                        .n = m_dim,
                        .k = m_dim,
                        .threads = thr,
                    };
                    for (0..warmups) |_| {
                        try cpu_exec.runHeteroSplit(*GpuF32Ctx, plan, m_dim, align_r, &gctx, GpuF32Ctx.run, &cctx, CpuF32Ctx.run);
                    }
                    var samples_us: [7]f64 = undefined;
                    var ppt_sum: f64 = 0.0;
                    var ppt_n: usize = 0;
                    var sclk_sum: f64 = 0.0;
                    var sclk_n: usize = 0;
                    for (0..iters) |it| {
                        const t0 = nowNs(io_in);
                        try cpu_exec.runHeteroSplit(*GpuF32Ctx, plan, m_dim, align_r, &gctx, GpuF32Ctx.run, &cctx, CpuF32Ctx.run);
                        const t1 = nowNs(io_in);
                        samples_us[it] = @as(f64, @floatFromInt(t1 - t0)) / 1_000.0;
                        const tel = sp.sample();
                        if (tel.ppt_watts) |pw| {
                            ppt_sum += pw;
                            ppt_n += 1;
                        }
                        if (tel.sclk_mhz) |sm| {
                            sclk_sum += sm;
                            sclk_n += 1;
                        }
                    }
                    const med_us = medianF64(samples_us[0..iters]);
                    return .{
                        .gflops = gemmGflops(m_dim, m_dim, m_dim, med_us),
                        .med_ms = med_us / 1_000.0,
                        .ppt_w = if (ppt_n > 0) ppt_sum / @as(f64, @floatFromInt(ppt_n)) else null,
                        .sclk_mhz = if (sclk_n > 0) sclk_sum / @as(f64, @floatFromInt(sclk_n)) else null,
                    };
                }
            }.run;

            const gpu_res = try evalSquare(io, &sensors, &dev, best_kern, best_sched, a_buf.va_addr, b_buf.va_addr, c_buf.va_addr, a_slice, b_slice, c_slice, dim, align_rows, 100, 0, sq.warmups, sq.iters);

            var best_gf: f64 = gpu_res.gflops;
            var best_share: u8 = 100;
            var best_thr: u32 = 0;
            var best_ppt: ?f64 = gpu_res.ppt_w;
            var best_sclk: ?f64 = gpu_res.sclk_mhz;

            std.debug.print(
                "\n--- FP32 {d}^3 (GPU-only: {d:.1} GFLOP/s, {d:.2} ms, PPT={s}W, SCLK={s} MHz) ---\n",
                .{
                    dim,
                    gpu_res.gflops,
                    gpu_res.med_ms,
                    fmtOptF64(&p_buf, gpu_res.ppt_w, "{d:.1}"),
                    fmtOptF64(&s_buf, gpu_res.sclk_mhz, "{d:.0}"),
                },
            );
            std.debug.print("  thr |  0%(CPU) |   50%    |   60%    |   65%    |   70%    |   75%    | Best(share)      | PPT(W) | SCLK(MHz)\n", .{});

            for (thread_counts) |thr| {
                var row_best_gf: f64 = 0.0;
                var row_best_share: u8 = 0;
                var row_best_ppt: ?f64 = null;
                var row_best_sclk: ?f64 = null;
                var vals: [6]f64 = undefined;

                for (shares[0..6], 0..) |sh, si| {
                    const r = try evalSquare(io, &sensors, &dev, best_kern, best_sched, a_buf.va_addr, b_buf.va_addr, c_buf.va_addr, a_slice, b_slice, c_slice, dim, align_rows, sh, thr, sq.warmups, sq.iters);
                    vals[si] = r.gflops;
                    if (r.gflops > row_best_gf) {
                        row_best_gf = r.gflops;
                        row_best_share = sh;
                        row_best_ppt = r.ppt_w;
                        row_best_sclk = r.sclk_mhz;
                    }
                    if (r.gflops > best_gf) {
                        best_gf = r.gflops;
                        best_share = sh;
                        best_thr = thr;
                        best_ppt = r.ppt_w;
                        best_sclk = r.sclk_mhz;
                    }
                }
                std.debug.print(
                    "  {d:>2}t | {d:>8.1} | {d:>8.1} | {d:>8.1} | {d:>8.1} | {d:>8.1} | {d:>8.1} | {d:>6.1} ({d:>2}% GPU) | {s:>6} | {s:>7}\n",
                    .{
                        thr,
                        vals[0],
                        vals[1],
                        vals[2],
                        vals[3],
                        vals[4],
                        vals[5],
                        row_best_gf,
                        row_best_share,
                        fmtOptF64(&p_buf, row_best_ppt, "{d:.1}"),
                        fmtOptF64(&s_buf, row_best_sclk, "{d:.0}"),
                    },
                );
            }

            // NaN-poisoned parity verification on winning split!
            @memset(c_slice, std.math.nan(f32));
            const win_plan: schedule.HeteroPlan = .{
                .target = if (best_share == 0) .cpu_only else if (best_share == 100) .gpu_only else .hetero_split,
                .gpu_share_pct = best_share,
                .domain_relation = .same_memory_domain,
                .workload_class = .compute_bound,
                .cpu_threads = @intCast(best_thr),
            };
            const split = win_plan.splitRows(dim, align_rows);
            var gctx_v: GpuF32Ctx = .{
                .dev = &dev,
                .kern = best_kern,
                .sched = best_sched,
                .a_va = a_buf.va_addr,
                .b_va = b_buf.va_addr,
                .c_va = c_buf.va_addr,
                .n = dim,
                .k = dim,
            };
            var cctx_v: CpuF32Ctx = .{
                .a = a_slice,
                .b = b_slice,
                .c = c_slice,
                .n = dim,
                .k = dim,
                .threads = if (best_thr == 0) 8 else best_thr,
            };
            try cpu_exec.runHeteroSplit(*GpuF32Ctx, win_plan, dim, align_rows, &gctx_v, GpuF32Ctx.run, &cctx_v, CpuF32Ctx.run);
            const max_err = try verifyGemmF32Parity(a_slice, b_slice, c_slice, dim, dim, dim, split.gpu_rows, 5e-3);
            std.debug.print(
                "  >> WINNER {d}^3: {d:.1} GFLOP/s ({d:.2}x vs GPU-only) @ {d}% GPU + {d}t CPU (rows {d}/{d}) | PPT={s}W SCLK={s}MHz | NaN-parity max_err={e:.2} PASS\n",
                .{
                    dim,
                    best_gf,
                    best_gf / gpu_res.gflops,
                    best_share,
                    best_thr,
                    split.gpu_rows,
                    split.cpu_rows,
                    fmtOptF64(&p_buf, best_ppt, "{d:.1}"),
                    fmtOptF64(&s_buf, best_sclk, "{d:.0}"),
                    max_err,
                },
            );
        }

        // =========================================================================
        // SWEEP B: Rectangular LLM FP16-Weight Prefill (Qwen3-0.6B & Qwen3-4B FFN)
        // =========================================================================
        std.debug.print("\n=== SWEEP B: Rectangular LLM FP16-Weight Prefill (gemmF16WeightNtRows + qwen3_f16_gemm_nt_portable) ===\n", .{});
        fillDeterministicF16(w_f16, 0xfeed_face_cafe_beef);
        kfd.flushCacheRange(@intFromPtr(b_pages.ptr), b_pages.len);

        const llm_shapes = [_]struct { label: []const u8, m: u32, n: u32, k: u32, align_r: u32, iters: usize }{
            .{ .label = "Qwen3-0.6B FFN T=64 ", .m = 64, .n = 3072, .k = 1024, .align_r = 16, .iters = 7 },
            .{ .label = "Qwen3-0.6B FFN T=128", .m = 128, .n = 3072, .k = 1024, .align_r = 32, .iters = 7 },
            .{ .label = "Qwen3-0.6B FFN T=256", .m = 256, .n = 3072, .k = 1024, .align_r = 64, .iters = 5 },
            .{ .label = "Qwen3-0.6B FFN T=512", .m = 512, .n = 3072, .k = 1024, .align_r = 64, .iters = 5 },
            .{ .label = "Qwen3-4B   FFN T=128", .m = 128, .n = 9728, .k = 2560, .align_r = 32, .iters = 5 },
            .{ .label = "Qwen3-4B   FFN T=256", .m = 256, .n = 9728, .k = 2560, .align_r = 64, .iters = 5 },
        };

        for (llm_shapes) |sh| {
            const a_slice = a_f32[0 .. @as(usize, sh.m) * sh.k];
            const w_slice = w_f16[0 .. @as(usize, sh.n) * sh.k];
            const c_slice = c_f32[0 .. @as(usize, sh.m) * sh.n];

            const evalLlm = struct {
                fn run(
                    io_in: std.Io,
                    sp: *const SensorPaths,
                    dev_p: *kfd.KfdDevice,
                    kern_p: kfd.HsacoKernel,
                    a_va: u64,
                    w_va: u64,
                    c_va: u64,
                    am: []const f32,
                    wm: []const u16,
                    cm: []f32,
                    m: u32,
                    n: u32,
                    k: u32,
                    align_r: u32,
                    share: u8,
                    thr: u32,
                    iters: usize,
                ) !EvalResult {
                    const target: schedule.ExecTarget = if (share == 0)
                        .cpu_only
                    else if (share == 100)
                        .gpu_only
                    else
                        .hetero_split;
                    const plan: schedule.HeteroPlan = .{
                        .target = target,
                        .gpu_share_pct = share,
                        .domain_relation = .same_memory_domain,
                        .workload_class = .compute_bound,
                        .cpu_threads = if (share == 100) 0 else @intCast(thr),
                    };
                    var gctx: GpuF16NtCtx = .{
                        .dev = dev_p,
                        .kern = kern_p,
                        .a_va = a_va,
                        .w_va = w_va,
                        .c_va = c_va,
                        .n = n,
                        .k = k,
                    };
                    var cctx: CpuF16NtCtx = .{
                        .a = am,
                        .w = wm,
                        .c = cm,
                        .n = n,
                        .k = k,
                        .threads = thr,
                    };
                    for (0..2) |_| {
                        try cpu_exec.runHeteroSplit(*GpuF16NtCtx, plan, m, align_r, &gctx, GpuF16NtCtx.run, &cctx, CpuF16NtCtx.run);
                    }
                    var samples_us: [7]f64 = undefined;
                    var ppt_sum: f64 = 0.0;
                    var ppt_n: usize = 0;
                    var sclk_sum: f64 = 0.0;
                    var sclk_n: usize = 0;
                    for (0..iters) |it| {
                        const t0 = nowNs(io_in);
                        try cpu_exec.runHeteroSplit(*GpuF16NtCtx, plan, m, align_r, &gctx, GpuF16NtCtx.run, &cctx, CpuF16NtCtx.run);
                        const t1 = nowNs(io_in);
                        samples_us[it] = @as(f64, @floatFromInt(t1 - t0)) / 1_000.0;
                        const tel = sp.sample();
                        if (tel.ppt_watts) |pw| {
                            ppt_sum += pw;
                            ppt_n += 1;
                        }
                        if (tel.sclk_mhz) |sm| {
                            sclk_sum += sm;
                            sclk_n += 1;
                        }
                    }
                    const med_us = medianF64(samples_us[0..iters]);
                    return .{
                        .gflops = gemmGflops(m, n, k, med_us),
                        .med_ms = med_us / 1_000.0,
                        .ppt_w = if (ppt_n > 0) ppt_sum / @as(f64, @floatFromInt(ppt_n)) else null,
                        .sclk_mhz = if (sclk_n > 0) sclk_sum / @as(f64, @floatFromInt(sclk_n)) else null,
                    };
                }
            }.run;

            const gpu_res = try evalLlm(io, &sensors, &dev, qwen3_kern, a_buf.va_addr, b_buf.va_addr, c_buf.va_addr, a_slice, w_slice, c_slice, sh.m, sh.n, sh.k, sh.align_r, 100, 0, sh.iters);

            var best_gf: f64 = gpu_res.gflops;
            var best_share: u8 = 100;
            var best_thr: u32 = 0;
            var best_ppt: ?f64 = gpu_res.ppt_w;
            var best_sclk: ?f64 = gpu_res.sclk_mhz;

            std.debug.print(
                "\n--- {s} [{d}x{d}x{d}] (GPU-only: {d:.1} GFLOP/s, {d:.2} ms, PPT={s}W, SCLK={s} MHz) ---\n",
                .{
                    sh.label,
                    sh.m,
                    sh.n,
                    sh.k,
                    gpu_res.gflops,
                    gpu_res.med_ms,
                    fmtOptF64(&p_buf, gpu_res.ppt_w, "{d:.1}"),
                    fmtOptF64(&s_buf, gpu_res.sclk_mhz, "{d:.0}"),
                },
            );
            std.debug.print("  thr |  0%(CPU) |   50%    |   60%    |   65%    |   70%    |   75%    | Best(share)      | PPT(W) | SCLK(MHz)\n", .{});

            for (thread_counts) |thr| {
                var row_best_gf: f64 = 0.0;
                var row_best_share: u8 = 0;
                var row_best_ppt: ?f64 = null;
                var row_best_sclk: ?f64 = null;
                var vals: [6]f64 = undefined;

                for (shares[0..6], 0..) |s_pct, si| {
                    const r = try evalLlm(io, &sensors, &dev, qwen3_kern, a_buf.va_addr, b_buf.va_addr, c_buf.va_addr, a_slice, w_slice, c_slice, sh.m, sh.n, sh.k, sh.align_r, s_pct, thr, sh.iters);
                    vals[si] = r.gflops;
                    if (r.gflops > row_best_gf) {
                        row_best_gf = r.gflops;
                        row_best_share = s_pct;
                        row_best_ppt = r.ppt_w;
                        row_best_sclk = r.sclk_mhz;
                    }
                    if (r.gflops > best_gf) {
                        best_gf = r.gflops;
                        best_share = s_pct;
                        best_thr = thr;
                        best_ppt = r.ppt_w;
                        best_sclk = r.sclk_mhz;
                    }
                }
                std.debug.print(
                    "  {d:>2}t | {d:>8.1} | {d:>8.1} | {d:>8.1} | {d:>8.1} | {d:>8.1} | {d:>8.1} | {d:>6.1} ({d:>2}% GPU) | {s:>6} | {s:>7}\n",
                    .{
                        thr,
                        vals[0],
                        vals[1],
                        vals[2],
                        vals[3],
                        vals[4],
                        vals[5],
                        row_best_gf,
                        row_best_share,
                        fmtOptF64(&p_buf, row_best_ppt, "{d:.1}"),
                        fmtOptF64(&s_buf, row_best_sclk, "{d:.0}"),
                    },
                );
            }

            // NaN-poisoned parity verification on winning split!
            @memset(c_slice, std.math.nan(f32));
            const win_plan: schedule.HeteroPlan = .{
                .target = if (best_share == 0) .cpu_only else if (best_share == 100) .gpu_only else .hetero_split,
                .gpu_share_pct = best_share,
                .domain_relation = .same_memory_domain,
                .workload_class = .compute_bound,
                .cpu_threads = @intCast(best_thr),
            };
            const split = win_plan.splitRows(sh.m, sh.align_r);
            var gctx_v: GpuF16NtCtx = .{
                .dev = &dev,
                .kern = qwen3_kern,
                .a_va = a_buf.va_addr,
                .w_va = b_buf.va_addr,
                .c_va = c_buf.va_addr,
                .n = sh.n,
                .k = sh.k,
            };
            var cctx_v: CpuF16NtCtx = .{
                .a = a_slice,
                .w = w_slice,
                .c = c_slice,
                .n = sh.n,
                .k = sh.k,
                .threads = if (best_thr == 0) 8 else best_thr,
            };
            try cpu_exec.runHeteroSplit(*GpuF16NtCtx, win_plan, sh.m, sh.align_r, &gctx_v, GpuF16NtCtx.run, &cctx_v, CpuF16NtCtx.run);
            const max_err = try verifyGemmF16NtParity(a_slice, w_slice, c_slice, sh.m, sh.n, sh.k, split.gpu_rows, 5e-3);
            std.debug.print(
                "  >> WINNER [{d}x{d}x{d}]: {d:.1} GFLOP/s ({d:.2}x vs GPU-only) @ {d}% GPU + {d}t CPU (rows {d}/{d}) | PPT={s}W SCLK={s}MHz | NaN-parity max_err={e:.2} PASS\n",
                .{
                    sh.m,
                    sh.n,
                    sh.k,
                    best_gf,
                    best_gf / gpu_res.gflops,
                    best_share,
                    best_thr,
                    split.gpu_rows,
                    split.cpu_rows,
                    fmtOptF64(&p_buf, best_ppt, "{d:.1}"),
                    fmtOptF64(&s_buf, best_sclk, "{d:.0}"),
                    max_err,
                },
            );
        }
    }
}
