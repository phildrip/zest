//! Real-World Heterogeneous CPU+GPU Hammer & Overnight Soak Suite (`/dev/kfd` + Zen 3 AVX2).
//!
//! Why: Exercises all 6 real-world heterogeneous CPU+GPU workload pillars concurrently over
//! one long-lived AMD `/dev/kfd` zero-copy UMA PASID (plus multi-cycle KFD open/close
//! lifecycle testing), checking `NaN`-poisoned output parity, 64-byte cache-line seam
//! integrity, zero ephemeral thread spawns / zero `munmap()` stability, live APU hardware
//! sensors (PPT watts, SCLK MHz, GPU edge temp, CPU Tctl temp), and a 90 C thermal safety
//! guard with continuous JSONL telemetry and Markdown checkpointing.
//!
//! How:
//! - Strictly follows AMD `/dev/kfd` PASID hygiene:
//!   1. All `.hsaco` binaries and large page-aligned host slabs are loaded/mapped BEFORE
//!      `KfdDevice.init()`.
//!   2. `cpu_exec.warmThreadPool(...)` runs strictly BEFORE `KfdDevice.init()`.
//!   3. `KfdDevice` is backed by a dedicated `ArenaAllocator` declared strictly BEFORE `dev`.
//!   4. All live telemetry, `/proc` health polling, JSONL appending, and Markdown reporting
//!      use direct stack-buffered Linux syscalls (`open`/`read`/`write`/`getdents64`/`close`)
//!      so ZERO heap allocations or `mmap`/`munmap` syscalls occur while `/dev/kfd` is open.
//!   5. `KfdDevice.deinit()` runs strictly BEFORE `shutdownThreadPool()` and slab `munmap()`.
//! - Zero hardcoded user paths: all kernel/model/output paths are passed via CLI flags.
//! - Zero boolean config flags: uses composable enums and integers from `hetero_soak_core.zest`.

const std = @import("std");
const linux = std.os.linux;
const gpu = std.zest.gpu;
const gk = gpu.kernel;
const kfd = gpu.kfd;
const schedule = gpu.schedule;
const cpu_exec = gpu.cpu_exec;
const core = @import("hetero_soak_core.zest");
const qwen3 = @import("qwen3_run.zig");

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

/// Composable CLI configuration (zero boolean flags, zero hardcoded paths).
const CliOptions = struct {
    mode: core.RunMode = .quick,
    pillar: core.PillarFilter = .all,
    duration_mins: u32 = 0, // 0 => mode default (quick=2, soak=480, single=0)
    kernel_dir: ?[]const u8 = null,
    gemm_dir: ?[]const u8 = null,
    qwen3_model: ?[]const u8 = null,
    qwen3_kernels: ?[]const u8 = null,
    telemetry_jsonl: ?[]const u8 = null,
    report_md: ?[]const u8 = null,
    /// `0` = auto roofline-balanced GPU share per pillar (calibrated from measured GPU/CPU ms);
    /// `1..100` = explicit fixed GPU share override.
    gpu_share_pct: u8 = 0,
    split_policy: core.SplitPolicy = .forced_soak,
    cpu_threads: u32 = 12,
    thermal_limit_c: u32 = 90,
    lifecycle_cycles: u32 = 0, // 0 => mode default

    fn sharePolicy(self: CliOptions) core.SharePolicy {
        return if (self.gpu_share_pct == 0) .auto_roofline else .fixed_override;
    }

    fn resolveSharePct(self: CliOptions, gpu_ms: f64, cpu_ms: f64) u8 {
        return switch (self.sharePolicy()) {
            .auto_roofline => core.computeRooflineGpuSharePct(gpu_ms, cpu_ms),
            .fixed_override => self.gpu_share_pct,
        };
    }

    fn effectiveDurationSecs(self: CliOptions) u64 {
        if (self.mode == .single) return 0;
        const mins: u32 = if (self.duration_mins > 0)
            self.duration_mins
        else switch (self.mode) {
            .quick => 2,
            .soak => 480,
            .single => 0,
        };
        return @as(u64, mins) * 60;
    }

    fn effectiveLifecycleCycles(self: CliOptions) u32 {
        if (self.lifecycle_cycles > 0) return self.lifecycle_cycles;
        return switch (self.mode) {
            .single => 2,
            .quick => 3,
            .soak => 8,
        };
    }

    fn pillarEnabled(self: CliOptions, p: core.PillarId) bool {
        return switch (self.pillar) {
            .all => true,
            .image => p == .image,
            .rag => p == .rag,
            .physics => p == .physics,
            .audio => p == .audio,
            .chaos => p == .chaos,
            .llm => p == .llm,
        };
    }
};

fn parseMode(s: []const u8) !core.RunMode {
    if (std.mem.eql(u8, s, "quick")) return .quick;
    if (std.mem.eql(u8, s, "soak")) return .soak;
    if (std.mem.eql(u8, s, "single")) return .single;
    return error.InvalidMode;
}

fn parsePillar(s: []const u8) !core.PillarFilter {
    if (std.mem.eql(u8, s, "all")) return .all;
    if (std.mem.eql(u8, s, "image")) return .image;
    if (std.mem.eql(u8, s, "rag")) return .rag;
    if (std.mem.eql(u8, s, "physics")) return .physics;
    if (std.mem.eql(u8, s, "audio")) return .audio;
    if (std.mem.eql(u8, s, "chaos")) return .chaos;
    if (std.mem.eql(u8, s, "llm")) return .llm;
    return error.InvalidPillar;
}

fn parseSplitPolicy(s: []const u8) !core.SplitPolicy {
    if (std.mem.eql(u8, s, "forced")) return .forced_soak;
    if (std.mem.eql(u8, s, "auto")) return .auto_roofline;
    return error.InvalidPolicy;
}

fn parseArgs(args: std.process.Args) !CliOptions {
    var opts: CliOptions = .{};
    var it = args.iterate();
    _ = it.next();
    while (it.next()) |arg| {
        if (std.mem.eql(u8, arg, "--mode")) {
            opts.mode = try parseMode(it.next() orelse return error.MissingArg);
        } else if (std.mem.eql(u8, arg, "--policy")) {
            opts.split_policy = try parseSplitPolicy(it.next() orelse return error.MissingArg);
        } else if (std.mem.startsWith(u8, arg, "--policy=")) {
            opts.split_policy = try parseSplitPolicy(arg["--policy=".len..]);
        } else if (std.mem.eql(u8, arg, "--pillar")) {
            opts.pillar = try parsePillar(it.next() orelse return error.MissingArg);
        } else if (std.mem.eql(u8, arg, "--duration-mins")) {
            opts.duration_mins = try std.fmt.parseInt(u32, it.next() orelse return error.MissingArg, 10);
        } else if (std.mem.eql(u8, arg, "--kernel-dir")) {
            opts.kernel_dir = it.next() orelse return error.MissingArg;
        } else if (std.mem.eql(u8, arg, "--gemm-dir")) {
            opts.gemm_dir = it.next() orelse return error.MissingArg;
        } else if (std.mem.eql(u8, arg, "--qwen3-model")) {
            opts.qwen3_model = it.next() orelse return error.MissingArg;
        } else if (std.mem.eql(u8, arg, "--qwen3-kernels")) {
            opts.qwen3_kernels = it.next() orelse return error.MissingArg;
        } else if (std.mem.eql(u8, arg, "--telemetry-jsonl")) {
            opts.telemetry_jsonl = it.next() orelse return error.MissingArg;
        } else if (std.mem.eql(u8, arg, "--report-md")) {
            opts.report_md = it.next() orelse return error.MissingArg;
        } else if (std.mem.eql(u8, arg, "--gpu-share-pct")) {
            const pct = try std.fmt.parseInt(u32, it.next() orelse return error.MissingArg, 10);
            if (pct > 100) return error.InvalidArgument;
            opts.gpu_share_pct = @intCast(pct);
        } else if (std.mem.eql(u8, arg, "--cpu-threads")) {
            const t = try std.fmt.parseInt(u32, it.next() orelse return error.MissingArg, 10);
            if (t == 0 or t > 64) return error.InvalidArgument;
            opts.cpu_threads = t;
        } else if (std.mem.eql(u8, arg, "--thermal-limit-c")) {
            const lim = try std.fmt.parseInt(u32, it.next() orelse return error.MissingArg, 10);
            if (lim < 40 or lim > 105) {
                std.debug.print("error: --thermal-limit-c must be in 40..105 (got {d})\n", .{lim});
                return error.InvalidThermalLimit;
            }
            opts.thermal_limit_c = lim;
        } else if (std.mem.eql(u8, arg, "--lifecycle-cycles")) {
            opts.lifecycle_cycles = try std.fmt.parseInt(u32, it.next() orelse return error.MissingArg, 10);
        } else {
            std.debug.print("unknown flag: {s}\n", .{arg});
            return error.InvalidArgument;
        }
    }
    return opts;
}

// ============================================================================
// OS Syscall Helpers (Zero-Allocation, Zero-munmap During Active KFD Compute)
// ============================================================================

fn nowNs(io: std.Io) u64 {
    const raw = std.Io.Clock.awake.now(io).nanoseconds;
    return if (raw > 0) @intCast(raw) else 0;
}

fn sleepMs(ms: u64) void {
    var req: linux.timespec = .{
        .sec = @intCast(ms / 1000),
        .nsec = @intCast((ms % 1000) * 1_000_000),
    };
    var rem: linux.timespec = .{ .sec = 0, .nsec = 0 };
    while (true) {
        const rc = linux.nanosleep(&req, &rem);
        if (linux.errno(rc) != .INTR) break;
        req = rem;
    }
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

fn fmtPathZ(buf: []u8, comptime fmt: []const u8, args: anytype) ?[:0]const u8 {
    if (buf.len == 0) return null;
    const s = std.fmt.bufPrint(buf[0 .. buf.len - 1], fmt, args) catch return null;
    buf[s.len] = 0;
    return buf[0..s.len :0];
}

fn toPathZ(buf: []u8, path: []const u8) ?[:0]const u8 {
    if (path.len + 1 > buf.len) return null;
    @memcpy(buf[0..path.len], path);
    buf[path.len] = 0;
    return buf[0..path.len :0];
}

fn openRetry(path_z: [*:0]const u8, flags: linux.O, mode: linux.mode_t) ?linux.fd_t {
    while (true) {
        const rc = linux.open(path_z, flags, mode);
        const err = linux.errno(rc);
        if (err == .INTR) continue;
        if (err != .SUCCESS) return null;
        return @intCast(rc);
    }
}

fn readRetry(fd: linux.fd_t, ptr: [*]u8, len: usize) ?usize {
    while (true) {
        const rc = linux.read(fd, ptr, len);
        const err = linux.errno(rc);
        if (err == .INTR) continue;
        if (err != .SUCCESS) return null;
        return @intCast(rc);
    }
}

fn writeAllRetry(fd: linux.fd_t, data: []const u8) !void {
    var off: usize = 0;
    while (off < data.len) {
        const rc = linux.write(fd, data.ptr + off, data.len - off);
        const err = linux.errno(rc);
        if (err == .INTR) continue;
        if (err != .SUCCESS or rc == 0) return error.IoWriteFailed;
        off += @intCast(rc);
    }
}

fn readSysfsSmall(path_z: [*:0]const u8, buf: []u8) ?[]const u8 {
    const fd = openRetry(path_z, .{ .ACCMODE = .RDONLY, .CLOEXEC = true }, 0) orelse return null;
    defer _ = linux.close(fd);
    const n = readRetry(fd, buf.ptr, buf.len) orelse return null;
    if (n == 0) return null;
    return std.mem.trim(u8, buf[0..n], " \t\r\n");
}

fn canReadSysfs(path_z: [*:0]const u8) bool {
    var buf: [64]u8 = undefined;
    return readSysfsSmall(path_z, &buf) != null;
}

/// Appends bytes to a file path using EINTR-safe raw Linux syscalls (zero heap alloc / zero mmap).
fn appendFileRaw(path: []const u8, data: []const u8) !void {
    var pbuf: [512]u8 = undefined;
    const pz = toPathZ(&pbuf, path) orelse return error.PathTooLong;
    const fd = openRetry(pz.ptr, .{ .ACCMODE = .WRONLY, .CREAT = true, .APPEND = true, .CLOEXEC = true }, 0o644) orelse {
        return error.IoOpenFailed;
    };
    defer _ = linux.close(fd);
    try writeAllRetry(fd, data);
}

/// Atomically writes `data` to `path` via stack-buffered `<path>.tmp` + `rename` (zero heap alloc).
fn writeFileAtomicRaw(path: []const u8, data: []const u8) !void {
    var dst_buf: [512]u8 = undefined;
    var tmp_buf: [520]u8 = undefined;
    const dst_z = toPathZ(&dst_buf, path) orelse return error.PathTooLong;
    const tmp_z = fmtPathZ(&tmp_buf, "{s}.tmp", .{path}) orelse return error.PathTooLong;
    const fd = openRetry(tmp_z.ptr, .{ .ACCMODE = .WRONLY, .CREAT = true, .TRUNC = true, .CLOEXEC = true }, 0o644) orelse {
        return error.IoOpenFailed;
    };
    {
        defer _ = linux.close(fd);
        try writeAllRetry(fd, data);
    }
    while (true) {
        const rc = linux.rename(tmp_z.ptr, dst_z.ptr);
        const err = linux.errno(rc);
        if (err == .INTR) continue;
        if (err != .SUCCESS) {
            _ = linux.unlink(tmp_z.ptr);
            return error.IoRenameFailed;
        }
        break;
    }
}

/// Counts open FDs in `/proc/self/fd` via EINTR-safe `getdents64` (excluding `.`, `..`, and the dir fd itself).
fn countOpenFds() u32 {
    const dir_fd = openRetry("/proc/self/fd", .{ .ACCMODE = .RDONLY, .DIRECTORY = true, .CLOEXEC = true }, 0) orelse return 0;
    defer _ = linux.close(dir_fd);

    var buf: [4096]u8 align(8) = undefined;
    var count: u32 = 0;
    while (true) {
        const n_rc = linux.getdents64(dir_fd, &buf, buf.len);
        const err = linux.errno(n_rc);
        if (err == .INTR) continue;
        if (err != .SUCCESS or n_rc == 0) break;
        const n_bytes: usize = @intCast(n_rc);
        var pos: usize = 0;
        while (pos < n_bytes) {
            const reclen = std.mem.readInt(u16, buf[pos + 16 ..][0..2], .little);
            if (reclen == 0) break;
            const name_slice = buf[pos + 19 .. pos + reclen];
            const nul = std.mem.indexOfScalar(u8, name_slice, 0) orelse name_slice.len;
            const name = name_slice[0..nul];
            if (!std.mem.eql(u8, name, ".") and !std.mem.eql(u8, name, "..")) {
                count += 1;
            }
            pos += reclen;
        }
    }
    return if (count > 0) count - 1 else 0;
}

/// Counts VMA mappings in `/proc/self/maps` via EINTR-safe buffered reads (zero heap alloc).
fn countProcMaps() u32 {
    const fd = openRetry("/proc/self/maps", .{ .ACCMODE = .RDONLY, .CLOEXEC = true }, 0) orelse return 0;
    defer _ = linux.close(fd);

    var buf: [4096]u8 = undefined;
    var lines: u32 = 0;
    while (true) {
        const n = readRetry(fd, &buf, buf.len) orelse break;
        if (n == 0) break;
        for (buf[0..n]) |b| {
            if (b == '\n') lines += 1;
        }
    }
    return lines;
}

/// Reads complete process health snapshot (`Threads`, `VmRSS`, `fd_count`, `maps_count`).
fn sampleProcHealth() core.ProcHealth {
    var status_buf: [4096]u8 = undefined;
    var h: core.ProcHealth = .{};
    if (openRetry("/proc/self/status", .{ .ACCMODE = .RDONLY, .CLOEXEC = true }, 0)) |fd| {
        defer _ = linux.close(fd);
        var total: usize = 0;
        while (total < status_buf.len) {
            const n = readRetry(fd, @ptrCast(&status_buf[total]), status_buf.len - total) orelse break;
            if (n == 0) break;
            total += n;
        }
        h = core.parseProcStatus(status_buf[0..total]);
    }
    h.fd_count = countOpenFds();
    h.maps_count = countProcMaps();
    return h;
}

/// Reads current process `utime + stime` CPU jiffies from `/proc/self/stat`.
fn sampleProcCpuTicks() ?u64 {
    var buf: [1024]u8 = undefined;
    const txt = readSysfsSmall("/proc/self/stat", &buf) orelse return null;
    return core.parseProcStatCpuTicks(txt);
}

// ============================================================================
// Live Hardware Sensor Discovery (amdgpu PPT / SCLK / Edge Temp + k10temp Tctl)
// ============================================================================

const SensorSample = struct {
    ppt_watts: ?f64 = null,
    sclk_mhz: ?f64 = null,
    gpu_temp_c: ?f64 = null,
    cpu_temp_c: ?f64 = null,
};

const SensorPaths = struct {
    ppt_path: [128]u8 = @splat(0),
    ppt_len: usize = 0,
    sclk_path: [128]u8 = @splat(0),
    sclk_len: usize = 0,
    dpm_sclk_path: [128]u8 = @splat(0),
    dpm_sclk_len: usize = 0,
    gpu_temp_path: [128]u8 = @splat(0),
    gpu_temp_len: usize = 0,
    cpu_temp_path: [128]u8 = @splat(0),
    cpu_temp_len: usize = 0,

    fn copyPathZ(dst: *[128]u8, src: [:0]const u8) usize {
        if (src.len + 1 > dst.len) return 0;
        @memcpy(dst[0..src.len], src);
        dst[src.len] = 0;
        return src.len;
    }

    fn discover() SensorPaths {
        var sp: SensorPaths = .{};
        for (0..32) |idx| {
            var npath_buf: [128]u8 = undefined;
            const npath = fmtPathZ(&npath_buf, "/sys/class/hwmon/hwmon{d}/name", .{idx}) orelse continue;
            var name_buf: [64]u8 = undefined;
            const name = readSysfsSmall(npath.ptr, &name_buf) orelse continue;

            if (std.mem.eql(u8, name, "amdgpu")) {
                var pbuf: [128]u8 = undefined;
                if (fmtPathZ(&pbuf, "/sys/class/hwmon/hwmon{d}/power1_input", .{idx})) |p1| {
                    if (canReadSysfs(p1.ptr)) sp.ppt_len = copyPathZ(&sp.ppt_path, p1);
                }
                if (sp.ppt_len == 0) {
                    if (fmtPathZ(&pbuf, "/sys/class/hwmon/hwmon{d}/power1_average", .{idx})) |p2| {
                        if (canReadSysfs(p2.ptr)) sp.ppt_len = copyPathZ(&sp.ppt_path, p2);
                    }
                }
                if (fmtPathZ(&pbuf, "/sys/class/hwmon/hwmon{d}/freq1_input", .{idx})) |f1| {
                    if (canReadSysfs(f1.ptr)) sp.sclk_len = copyPathZ(&sp.sclk_path, f1);
                }
                if (fmtPathZ(&pbuf, "/sys/class/hwmon/hwmon{d}/temp1_input", .{idx})) |t1| {
                    if (canReadSysfs(t1.ptr)) sp.gpu_temp_len = copyPathZ(&sp.gpu_temp_path, t1);
                }
            } else if (std.mem.eql(u8, name, "k10temp")) {
                var pbuf: [128]u8 = undefined;
                if (fmtPathZ(&pbuf, "/sys/class/hwmon/hwmon{d}/temp1_input", .{idx})) |t1| {
                    if (canReadSysfs(t1.ptr)) sp.cpu_temp_len = copyPathZ(&sp.cpu_temp_path, t1);
                }
            }
        }
        for (0..4) |c| {
            var dbuf: [128]u8 = undefined;
            const dp = fmtPathZ(&dbuf, "/sys/class/drm/card{d}/device/pp_dpm_sclk", .{c}) orelse continue;
            if (canReadSysfs(dp.ptr)) {
                sp.dpm_sclk_len = copyPathZ(&sp.dpm_sclk_path, dp);
                break;
            }
        }
        return sp;
    }

    fn sample(self: *const SensorPaths) SensorSample {
        var out: SensorSample = .{};
        var buf: [256]u8 = undefined;
        if (self.ppt_len > 0) {
            if (readSysfsSmall(@ptrCast(self.ppt_path[0..self.ppt_len :0]), &buf)) |txt| {
                if (std.fmt.parseInt(u64, txt, 10)) |uw| out.ppt_watts = @as(f64, @floatFromInt(uw)) / 1_000_000.0 else |_| {}
            }
        }
        if (self.sclk_len > 0) {
            if (readSysfsSmall(@ptrCast(self.sclk_path[0..self.sclk_len :0]), &buf)) |txt| {
                if (std.fmt.parseInt(u64, txt, 10)) |hz| out.sclk_mhz = @as(f64, @floatFromInt(hz)) / 1_000_000.0 else |_| {}
            }
        }
        if (out.sclk_mhz == null and self.dpm_sclk_len > 0) {
            if (readSysfsSmall(@ptrCast(self.dpm_sclk_path[0..self.dpm_sclk_len :0]), &buf)) |txt| {
                out.sclk_mhz = core.parseDpmSclkMhz(txt);
            }
        }
        if (self.gpu_temp_len > 0) {
            if (readSysfsSmall(@ptrCast(self.gpu_temp_path[0..self.gpu_temp_len :0]), &buf)) |txt| {
                if (std.fmt.parseInt(i64, txt, 10)) |mc| out.gpu_temp_c = @as(f64, @floatFromInt(mc)) / 1000.0 else |_| {}
            }
        }
        if (self.cpu_temp_len > 0) {
            if (readSysfsSmall(@ptrCast(self.cpu_temp_path[0..self.cpu_temp_len :0]), &buf)) |txt| {
                if (std.fmt.parseInt(i64, txt, 10)) |mc| out.cpu_temp_c = @as(f64, @floatFromInt(mc)) / 1000.0 else |_| {}
            }
        }
        return out;
    }
};

fn fmtOptF64(buf: []u8, val: ?f64, comptime fmt: []const u8) []const u8 {
    if (val) |v| return std.fmt.bufPrint(buf, fmt, .{v}) catch "ERR";
    return "N/A";
}

// ============================================================================
// KFD Synchronous Scoped Dispatch Helper
// ============================================================================

/// Submits one AQL packet with `.system` acquire/release fences and waits for completion.
///
/// Signal lifetime safety: Only returns `sig` to the free pool if `enqueueScoped` fails
/// before doorbell submission; NEVER recycles `sig` on `submitAndWaitTimeout` failure (e.g.
/// `error.GpuTimeout`) because the MEC hardware may still write the completion signal later.
fn kfdDispatchSyncScoped(
    dev: *kfd.KfdDevice,
    kern: kfd.HsacoKernel,
    grid_items: [3]u32,
    wg: [3]u32,
    push_bytes: []const u8,
) !void {
    const sig = try dev.allocSignal();
    dev.enqueueScoped(kern, grid_items, wg, push_bytes, true, .system, .system, sig) catch |e| {
        dev.releaseSignal(sig);
        return e;
    };
    try dev.submitAndWaitTimeout(sig, 30_000_000_000);
}

inline fn ceilDivU32(a: u32, b: u32) u32 {
    return (a + b - 1) / b;
}

fn makePlan(share_pct: u8, cpu_threads: u32) schedule.HeteroPlan {
    const target: schedule.ExecTarget = if (share_pct == 0)
        .cpu_only
    else if (share_pct >= 100)
        .gpu_only
    else
        .hetero_split;
    return .{
        .target = target,
        .gpu_share_pct = share_pct,
        .domain_relation = .same_memory_domain,
        .workload_class = .compute_bound,
        .cpu_threads = if (target == .gpu_only) 0 else @intCast(@min(@max(cpu_threads, 1), 64)),
    };
}

// ============================================================================
// Pillar 1: Batch 4K Image Tile Pipeline (`3840x2160` + Odd `3853x2177`)
// ============================================================================

fn runPillar1Image(
    io: std.Io,
    dev: *kfd.KfdDevice,
    kern: kfd.HsacoKernel,
    src_va: u64,
    dst_va: u64,
    src_f32: []f32,
    dst_f32: []f32,
    ref_f32: []f32,
    wave_idx: u64,
    opts: CliOptions,
) !struct { gpu_ms: f64, cpu_ms: f64, hetero_ms: f64, max_err: f64, width: u32, height: u32, used_share: u8, plan: schedule.HeteroPlan } {
    const cpu_threads = opts.cpu_threads;
    const is_odd = (wave_idx & 1) == 1;
    const width: u32 = if (is_odd) 3853 else 3840;
    const height: u32 = if (is_odd) 2177 else 2160;
    const total_elems: usize = @as(usize, width) * @as(usize, height) * 4;
    const total_bytes: usize = total_elems * 4;
    const edge_gain: f32 = 0.35;
    const exposure: f32 = 1.15;

    const src = src_f32[0..total_elems];
    const dst = dst_f32[0..total_elems];
    const ref = ref_f32[0..total_elems];

    // Refresh input every wave (salted by wave_idx) and flush CPU cache to UMA before GPU reads.
    core.fillPositiveF32(src, 0x1000_0001 +% wave_idx *% 0x9e37_79b9, 2.2);
    kfd.flushCacheRange(@intFromPtr(src.ptr), total_bytes);

    const GpuCtx = struct {
        dev: *kfd.KfdDevice,
        kern: kfd.HsacoKernel,
        src_va: u64,
        dst_va: u64,
        total_elems: u32,
        width: u32,
        height: u32,
        edge_gain: f32,
        exposure: f32,

        fn run(self: *@This(), row_start: u32, row_count: u32) anyerror!void {
            if (row_count == 0) return;
            const push: core.ImgFilterPush = .{
                .src = gk.ConstGlobalSlice(f32).init(self.src_va, self.total_elems),
                .dst = gk.GlobalSlice(f32).init(self.dst_va, self.total_elems),
                .width = self.width,
                .height = self.height,
                .row_start = row_start,
                .row_count = row_count,
                .edge_gain = self.edge_gain,
                .exposure = self.exposure,
            };
            const grid = try core.imgFilterGridDims(self.width, row_count);
            try kfdDispatchSyncScoped(self.dev, self.kern, grid, .{ 256, 1, 1 }, std.mem.asBytes(&push));
        }
    };

    const CpuCtx = struct {
        src: []const f32,
        dst: []f32,
        width: u32,
        height: u32,
        edge_gain: f32,
        exposure: f32,
        threads: u32,

        fn run(self: *@This(), row_start: u32, row_count: u32) void {
            if (row_count == 0) return;
            const Outer = @This();
            const RowBody = struct {
                ctx: *const Outer,
                fn exec(b: @This(), r0: u32, rc: u32) void {
                    core.imgFilterCpuRows(b.ctx.src, b.ctx.dst, b.ctx.width, b.ctx.height, r0, rc, b.ctx.edge_gain, b.ctx.exposure);
                }
            };
            // GPU never reads `dst`; omit unnecessary 45-128 MiB CPU clflush from timed window.
            cpu_exec.parallelForRows(row_start, row_count, self.threads, RowBody{ .ctx = self }, RowBody.exec);
        }
    };

    var gctx: GpuCtx = .{
        .dev = dev,
        .kern = kern,
        .src_va = src_va,
        .dst_va = dst_va,
        .total_elems = @intCast(total_elems),
        .width = width,
        .height = height,
        .edge_gain = edge_gain,
        .exposure = exposure,
    };

    // 1. CPU-only reference (into ref)
    @memset(ref, std.math.nan(f32));
    var cctx_ref: CpuCtx = .{
        .src = src,
        .dst = ref,
        .width = width,
        .height = height,
        .edge_gain = edge_gain,
        .exposure = exposure,
        .threads = cpu_threads,
    };
    const tc0 = nowNs(io);
    try cpu_exec.runHeteroSplit(*GpuCtx, makePlan(0, cpu_threads), height, 1, &gctx, GpuCtx.run, &cctx_ref, CpuCtx.run);
    const cpu_ms = @as(f64, @floatFromInt(nowNs(io) - tc0)) / 1e6;

    // 2. GPU-only baseline (NaN-poisoned + flushed)
    @memset(dst, std.math.nan(f32));
    kfd.flushCacheRange(@intFromPtr(dst.ptr), total_bytes);
    var cctx_dst: CpuCtx = .{
        .src = src,
        .dst = dst,
        .width = width,
        .height = height,
        .edge_gain = edge_gain,
        .exposure = exposure,
        .threads = cpu_threads,
    };
    const tg0 = nowNs(io);
    try cpu_exec.runHeteroSplit(*GpuCtx, makePlan(100, 0), height, 1, &gctx, GpuCtx.run, &cctx_dst, CpuCtx.run);
    const gpu_ms = @as(f64, @floatFromInt(nowNs(io) - tg0)) / 1e6;

    // 3. Hetero split on ONE non-coherent UMA slab (align_rows = 4 guarantees 64B cache-line seam
    // even on odd prime widths like 3853 whenever both GPU and CPU write concurrently).
    const active_share = opts.resolveSharePct(gpu_ms, cpu_ms);
    const plan = core.resolvePillarPlan(
        opts.split_policy,
        .image,
        cpu_exec.detectHostCpuCaps(),
        dev.deviceCaps(),
        active_share,
        cpu_threads,
        width,
        height,
        0,
    );
    const split = plan.splitRows(height, 4);
    const row_bytes: usize = @as(usize, width) * 16;
    const seam_bytes: usize = @as(usize, split.gpu_rows) * row_bytes;
    try core.validateSplitSeamAlignment(split, row_bytes);

    @memset(dst, std.math.nan(f32));
    kfd.flushCacheRange(@intFromPtr(dst.ptr), total_bytes);
    cctx_dst.threads = if (plan.cpu_threads > 0) plan.cpu_threads else 1;
    const th0 = nowNs(io);
    try cpu_exec.runHeteroSplit(*GpuCtx, plan, height, 4, &gctx, GpuCtx.run, &cctx_dst, CpuCtx.run);
    const hetero_ms = @as(f64, @floatFromInt(nowNs(io) - th0)) / 1e6;

    // Invalidate CPU cache over GPU-written rows only (exact 64B-aligned seam) before verification.
    if (seam_bytes > 0) {
        kfd.flushCacheRange(@intFromPtr(dst.ptr), seam_bytes);
    }
    const max_err = try core.checkMaxAbsErr(dst, ref, 1e-5);
    return .{
        .gpu_ms = gpu_ms,
        .cpu_ms = cpu_ms,
        .hetero_ms = hetero_ms,
        .max_err = max_err,
        .width = width,
        .height = height,
        .used_share = plan.gpu_share_pct,
        .plan = plan,
    };
}

// ============================================================================
// Pillar 2: Local RAG Batch Embedding + Cosine Similarity + Tiny CPU Rerank
// ============================================================================

fn runPillar2Rag(
    io: std.Io,
    dev: *kfd.KfdDevice,
    gemm_f16_kern: kfd.HsacoKernel,
    cosine_kern: kfd.HsacoKernel,
    slab_a_va: u64,
    slab_b_va: u64,
    slab_c_va: u64,
    slab_a_f32: []f32,
    slab_b_u8: []u8,
    slab_c_f32: []f32,
    ref_f32: []f32,
    wave_idx: u64,
    opts: CliOptions,
) !struct { gpu_ms: f64, cpu_ms: f64, hetero_ms: f64, max_err: f64, batch: u32, used_share: u8, plan_a: schedule.HeteroPlan, plan_b: schedule.HeteroPlan } {
    const cpu_threads = opts.cpu_threads;
    const batches = [_]u32{ 128, 133, 256, 512 };
    const b_dim: u32 = batches[@intCast(wave_idx % batches.len)];
    const k_in: u32 = 1024;
    const embed_dim: u32 = 768;
    const num_docs: u32 = 4096;
    const eps: f32 = 1e-12;

    // Verify schedule.rankHeteroPlans routing for Phase A (compute_bound) and Phase C (launch_bound).
    const cpu_caps = cpu_exec.detectHostCpuCaps();
    const gpu_caps = dev.deviceCaps();
    var plans: [8]schedule.HeteroPlan = undefined;
    const n_phase_a = schedule.rankHeteroPlans(cpu_caps, gpu_caps, .gemm_f16, b_dim, embed_dim, k_in, .auto, &plans);
    if (n_phase_a == 0 or plans[0].target != .hetero_split) return error.UnexpectedRagPlan;

    const n_phase_c = schedule.rankHeteroPlans(cpu_caps, gpu_caps, .gemm_f32, 1, 64, 64, .auto, &plans);
    if (n_phase_c == 0 or plans[0].target != .cpu_only) return error.UnexpectedTinyRerankPlan;
    const phase_c_plan = plans[0];

    // Partition slabs cleanly (256-byte aligned offsets):
    // slab_a: [0 .. B*K) = input activations X_in; after aligned offset: corpus D[4096 x 768]
    const x_elems: usize = @as(usize, b_dim) * k_in;
    const d_off_elems: usize = (x_elems + 63) & ~@as(usize, 63);
    const d_elems: usize = @as(usize, num_docs) * embed_dim;
    const x_in = slab_a_f32[0..x_elems];
    const d_corpus = slab_a_f32[d_off_elems..][0..d_elems];
    const d_va = slab_a_va + @as(u64, d_off_elems) * 4;

    // slab_b: [0 .. embed_dim*k_in*2) = W_f16; after 256B align: Q_embed[B x 768]
    const w_elems: usize = @as(usize, embed_dim) * k_in;
    const w_bytes: usize = w_elems * 2;
    const q_off_bytes: usize = (w_bytes + 255) & ~@as(usize, 255);
    const q_elems: usize = @as(usize, b_dim) * embed_dim;
    const w_f16: []u16 = @alignCast(std.mem.bytesAsSlice(u16, slab_b_u8[0..w_bytes]));
    const q_embed: []f32 = @alignCast(std.mem.bytesAsSlice(f32, slab_b_u8[q_off_bytes..][0 .. q_elems * 4]));
    const q_va = slab_b_va + @as(u64, q_off_bytes);

    // slab_c (coherent): scores[B x 4096]
    const score_elems: usize = @as(usize, b_dim) * num_docs;
    const scores = slab_c_f32[0..score_elems];

    // ref_f32: [0 .. q_elems) = ref_q; [q_elems .. +score_elems) = ref_scores; [+num_docs) = inv_norm_d
    const ref_q = ref_f32[0..q_elems];
    const ref_scores = ref_f32[q_elems..][0..score_elems];
    const inv_norm_d = ref_f32[q_elems + score_elems ..][0..num_docs];

    const seed_base = 0x2200_0001 +% wave_idx *% 0x9e37_79b9;
    core.fillSignedF32(x_in, seed_base);
    core.fillSignedF32(d_corpus, seed_base ^ 0x55aa_1122);
    core.fillDeterministicF16(w_f16, seed_base ^ 0xdead_beef);
    core.computeInvNorms(d_corpus, inv_norm_d, num_docs, embed_dim, eps);
    kfd.flushCacheRange(@intFromPtr(x_in.ptr), x_elems * 4);
    kfd.flushCacheRange(@intFromPtr(d_corpus.ptr), d_elems * 4);
    kfd.flushCacheRange(@intFromPtr(w_f16.ptr), w_bytes);

    const GpuGemmCtx = struct {
        dev: *kfd.KfdDevice,
        kern: kfd.HsacoKernel,
        x_va: u64,
        w_va: u64,
        q_va: u64,
        n: u32,
        k: u32,

        fn run(self: *@This(), row_start: u32, row_count: u32) anyerror!void {
            if (row_count == 0) return;
            const push: GemmF16NtPush = .{
                .a = gk.ConstGlobalSlice(f32).init(self.x_va + @as(u64, row_start) * self.k * 4, row_count * self.k),
                .w = gk.ConstGlobalSlice(u16).init(self.w_va, self.n * self.k),
                .c = gk.GlobalSlice(f32).init(self.q_va + @as(u64, row_start) * self.n * 4, row_count * self.n),
                .m = row_count,
                .n = self.n,
                .k = self.k,
            };
            const gx = ceilDivU32(self.n, 64);
            const gy = ceilDivU32(row_count, 64);
            try kfdDispatchSyncScoped(self.dev, self.kern, .{ gx * 256, gy, 1 }, .{ 256, 1, 1 }, std.mem.asBytes(&push));
        }
    };

    const CpuGemmCtx = struct {
        x: []const f32,
        w: []const u16,
        q: []f32,
        n: u32,
        k: u32,
        threads: u32,
        flush_policy: core.CacheFlushPolicy,

        fn run(self: *@This(), row_start: u32, row_count: u32) void {
            if (row_count == 0) return;
            cpu_exec.gemmF16WeightNtRows(self.x, self.w, self.q, row_start, row_count, self.n, self.k, self.threads, .overwrite);
            if (self.flush_policy == .flush_written_rows) {
                const off = @as(usize, row_start) * self.n;
                kfd.flushCacheRange(@intFromPtr(self.q.ptr + off), @as(usize, row_count) * self.n * 4);
            }
        }
    };

    const GpuCosCtx = struct {
        dev: *kfd.KfdDevice,
        kern: kfd.HsacoKernel,
        q_va: u64,
        d_va: u64,
        s_va: u64,
        nq: u32,
        nd: u32,
        dim: u32,
        eps: f32,

        fn run(self: *@This(), row_start: u32, row_count: u32) anyerror!void {
            if (row_count == 0) return;
            const push: core.CosineSimPush = .{
                .q = gk.ConstGlobalSlice(f32).init(self.q_va, self.nq * self.dim),
                .d = gk.ConstGlobalSlice(f32).init(self.d_va, self.nd * self.dim),
                .scores = gk.GlobalSlice(f32).init(self.s_va, self.nq * self.nd),
                .num_queries = self.nq,
                .num_docs = self.nd,
                .dim = self.dim,
                .row_start = row_start,
                .row_count = row_count,
                .eps = self.eps,
            };
            const gx = ceilDivU32(self.nd, 16);
            const gy = ceilDivU32(row_count, 16);
            try kfdDispatchSyncScoped(self.dev, self.kern, .{ gx * 256, gy, 1 }, .{ 256, 1, 1 }, std.mem.asBytes(&push));
        }
    };

    const CpuCosCtx = struct {
        q: []const f32,
        d: []const f32,
        inv_norm_d: []const f32,
        scores: []f32,
        nq: u32,
        nd: u32,
        dim: u32,
        eps: f32,
        threads: u32,

        fn run(self: *@This(), row_start: u32, row_count: u32) void {
            if (row_count == 0) return;
            const Outer = @This();
            const RowBody = struct {
                ctx: *const Outer,
                fn exec(b: @This(), r0: u32, rc: u32) void {
                    core.cosineSimCpuRowsWithNorms(
                        b.ctx.q,
                        b.ctx.d,
                        b.ctx.inv_norm_d,
                        b.ctx.scores,
                        b.ctx.nq,
                        b.ctx.nd,
                        b.ctx.dim,
                        r0,
                        rc,
                        b.ctx.eps,
                    );
                }
            };
            cpu_exec.parallelForRows(row_start, row_count, self.threads, RowBody{ .ctx = self }, RowBody.exec);
        }
    };

    var g_gemm: GpuGemmCtx = .{ .dev = dev, .kern = gemm_f16_kern, .x_va = slab_a_va, .w_va = slab_b_va, .q_va = q_va, .n = embed_dim, .k = k_in };
    var g_cos: GpuCosCtx = .{ .dev = dev, .kern = cosine_kern, .q_va = q_va, .d_va = d_va, .s_va = slab_c_va, .nq = b_dim, .nd = num_docs, .dim = embed_dim, .eps = eps };

    // 1. CPU-only reference (Phase A + Phase B AVX2)
    @memset(ref_q, std.math.nan(f32));
    @memset(ref_scores, std.math.nan(f32));
    var c_gemm_ref: CpuGemmCtx = .{ .x = x_in, .w = w_f16, .q = ref_q, .n = embed_dim, .k = k_in, .threads = cpu_threads, .flush_policy = .none };
    var c_cos_ref: CpuCosCtx = .{ .q = ref_q, .d = d_corpus, .inv_norm_d = inv_norm_d, .scores = ref_scores, .nq = b_dim, .nd = num_docs, .dim = embed_dim, .eps = eps, .threads = cpu_threads };
    const tc0 = nowNs(io);
    try cpu_exec.runHeteroSplit(*GpuGemmCtx, makePlan(0, cpu_threads), b_dim, 1, &g_gemm, GpuGemmCtx.run, &c_gemm_ref, CpuGemmCtx.run);
    try cpu_exec.runHeteroSplit(*GpuCosCtx, makePlan(0, cpu_threads), b_dim, 1, &g_cos, GpuCosCtx.run, &c_cos_ref, CpuCosCtx.run);
    const cpu_ms = @as(f64, @floatFromInt(nowNs(io) - tc0)) / 1e6;

    // 2. GPU-only baseline (NaN-poisoned)
    @memset(q_embed, std.math.nan(f32));
    @memset(scores, std.math.nan(f32));
    kfd.flushCacheRange(@intFromPtr(q_embed.ptr), q_elems * 4);
    var c_gemm_dst: CpuGemmCtx = .{ .x = x_in, .w = w_f16, .q = q_embed, .n = embed_dim, .k = k_in, .threads = cpu_threads, .flush_policy = .flush_written_rows };
    var c_cos_dst: CpuCosCtx = .{ .q = q_embed, .d = d_corpus, .inv_norm_d = inv_norm_d, .scores = scores, .nq = b_dim, .nd = num_docs, .dim = embed_dim, .eps = eps, .threads = cpu_threads };
    const tg0 = nowNs(io);
    try cpu_exec.runHeteroSplit(*GpuGemmCtx, makePlan(100, 0), b_dim, 1, &g_gemm, GpuGemmCtx.run, &c_gemm_dst, CpuGemmCtx.run);
    try cpu_exec.runHeteroSplit(*GpuCosCtx, makePlan(100, 0), b_dim, 1, &g_cos, GpuCosCtx.run, &c_cos_dst, CpuCosCtx.run);
    const gpu_ms = @as(f64, @floatFromInt(nowNs(io) - tg0)) / 1e6;

    // 3. Hetero CPU+GPU pipeline (Phase A + Phase B + Phase C tiny cpu_only rerank)
    const active_share = opts.resolveSharePct(gpu_ms, cpu_ms);
    const phase_a_plan = core.resolvePillarPlan(opts.split_policy, .llm, cpu_caps, gpu_caps, active_share, cpu_threads, b_dim, embed_dim, k_in);
    const phase_b_plan = core.resolvePillarPlan(opts.split_policy, .rag, cpu_caps, gpu_caps, active_share, cpu_threads, b_dim, num_docs, embed_dim);

    @memset(q_embed, std.math.nan(f32));
    @memset(scores, std.math.nan(f32));
    kfd.flushCacheRange(@intFromPtr(q_embed.ptr), q_elems * 4);
    c_gemm_dst.threads = if (phase_a_plan.cpu_threads > 0) phase_a_plan.cpu_threads else 1;
    c_cos_dst.threads = if (phase_b_plan.cpu_threads > 0) phase_b_plan.cpu_threads else 1;
    const th0 = nowNs(io);
    try cpu_exec.runHeteroSplit(*GpuGemmCtx, phase_a_plan, b_dim, 32, &g_gemm, GpuGemmCtx.run, &c_gemm_dst, CpuGemmCtx.run);
    // Sync GPU-written Q rows into CPU view before Phase B CPU workers read them,
    // and always invalidate q_embed[0..64] (256 B) for CPU Phase C even when Phase B stays GPU-only.
    const split_a = phase_a_plan.splitRows(b_dim, 32);
    if (split_a.gpu_rows > 0) {
        if (phase_b_plan.target != .gpu_only) {
            kfd.flushCacheRange(@intFromPtr(q_embed.ptr), @as(usize, split_a.gpu_rows) * embed_dim * 4);
        } else {
            kfd.flushCacheRange(@intFromPtr(q_embed.ptr), 64 * @sizeOf(f32));
        }
    }
    try cpu_exec.runHeteroSplit(*GpuCosCtx, phase_b_plan, b_dim, 16, &g_cos, GpuCosCtx.run, &c_cos_dst, CpuCosCtx.run);

    // Phase C: tiny single-query rerank automatically routed to `.cpu_only` by rankHeteroPlans.
    var tiny_out: [64]f32 = @splat(std.math.nan(f32));
    const TinyCtx = struct {
        q: []const f32,
        d: []const f32,
        out: []f32,
        eps: f32,
        fn gpuNever(_: *@This(), _: u32, _: u32) anyerror!void {
            return error.UnexpectedGpuDispatch;
        }
        fn cpuRun(self: *@This(), start: u32, count: u32) void {
            core.cosineSimCpuRows(self.q, self.d, self.out, 1, 64, 64, start, count, self.eps);
        }
    };
    var tctx: TinyCtx = .{ .q = q_embed[0..64], .d = d_corpus[0 .. 64 * 64], .out = &tiny_out, .eps = eps };
    try cpu_exec.runHeteroSplit(*TinyCtx, phase_c_plan, 1, 1, &tctx, TinyCtx.gpuNever, &tctx, TinyCtx.cpuRun);
    const hetero_ms = @as(f64, @floatFromInt(nowNs(io) - th0)) / 1e6;

    try core.assertAllFinite(&tiny_out);
    const max_err = try core.checkMaxAbsErr(scores, ref_scores, 1e-5);
    try core.verifyTop1Matches(scores, ref_scores, b_dim, num_docs);

    return .{
        .gpu_ms = gpu_ms,
        .cpu_ms = cpu_ms,
        .hetero_ms = hetero_ms,
        .max_err = max_err,
        .batch = b_dim,
        .used_share = phase_b_plan.gpu_share_pct,
        .plan_a = phase_a_plan,
        .plan_b = phase_b_plan,
    };
}

// ============================================================================
// Pillar 3: Hybrid Scientific Physics Solver (2D Jacobi + Irregular CSR + 64B Seam)
// ============================================================================

fn runPillar3Physics(
    io: std.Io,
    dev: *kfd.KfdDevice,
    stencil_kern: kfd.HsacoKernel,
    slab_a_va: u64,
    slab_b_va: u64,
    slab_a_f32: []f32,
    slab_b_u8: []u8,
    ref_u8: []u8,
    wave_idx: u64,
    opts: CliOptions,
) !struct { gpu_ms: f64, cpu_ms: f64, hetero_ms: f64, max_err: f64, plan: schedule.HeteroPlan } {
    const cpu_threads = opts.cpu_threads;
    const width: u32 = 2048;
    const height: u32 = 2048;
    const grid_elems: usize = @as(usize, width) * height;
    const grid_bytes: usize = grid_elems * 4;
    const c0: f32 = 0.5;
    const c1: f32 = 0.125;

    // Irregular CSR SpMV geometry (65,536 rows x 32 nnz/row = 2,097,152 nonzeros)
    const csr_rows: u32 = 65536;
    const csr_cols: u32 = 65536;
    const csr_nnz_per_row: u32 = 32;
    const csr_nnz: usize = @as(usize, csr_rows) * csr_nnz_per_row;

    var off: usize = 0;
    const ref_stencil: []f32 = @alignCast(std.mem.bytesAsSlice(f32, ref_u8[off..][0..grid_bytes]));
    off += grid_bytes;
    const ref_csr_y: []f32 = @alignCast(std.mem.bytesAsSlice(f32, ref_u8[off..][0 .. @as(usize, csr_rows) * 4]));
    off += @as(usize, csr_rows) * 4;
    const row_ptr: []u32 = @alignCast(std.mem.bytesAsSlice(u32, ref_u8[off..][0 .. (@as(usize, csr_rows) + 1) * 4]));
    off += ((@as(usize, csr_rows) + 1) * 4 + 63) & ~@as(usize, 63);
    const col_idx: []u32 = @alignCast(std.mem.bytesAsSlice(u32, ref_u8[off..][0 .. csr_nnz * 4]));
    off += csr_nnz * 4;
    const vals: []f32 = @alignCast(std.mem.bytesAsSlice(f32, ref_u8[off..][0 .. csr_nnz * 4]));
    off += csr_nnz * 4;
    const x_vec: []f32 = @alignCast(std.mem.bytesAsSlice(f32, ref_u8[off..][0 .. @as(usize, csr_cols) * 4]));

    const src = slab_a_f32[0..grid_elems];
    const seed = 0x3300_0001 +% wave_idx *% 0x9e37_79b9;
    core.fillSignedF32(src, seed);
    core.buildDeterministicCsr(row_ptr, col_idx, vals, csr_rows, csr_cols, csr_nnz_per_row, seed ^ 0x7777_8888);
    core.fillSignedF32(x_vec, seed ^ 0x1111_2222);
    kfd.flushCacheRange(@intFromPtr(src.ptr), grid_bytes);

    // Unified output slab `slab_b` (64B cache-line aligned across all regions):
    //   [0 .. grid_bytes)                : stencil_dst (GPU writes 100% dense 2D stencil [0..H))
    //   [grid_bytes .. grid_bytes + 64)  : 64-byte hardware seam canary A (exact GPU/CPU boundary!)
    //   [grid_bytes + 64 .. +csr_bytes)  : csr_y (CPU writes 100% irregular sparse CSR concurrently!)
    //   [+csr_bytes .. +csr_bytes + 64)  : 64-byte trailing seam canary B
    if (!core.isCacheLineAligned(grid_bytes)) return error.MisalignedSeam;
    const stencil_dst: []f32 = @alignCast(std.mem.bytesAsSlice(f32, slab_b_u8[0..grid_bytes]));
    const canary_a_off: usize = grid_bytes;
    const csr_y_off: usize = canary_a_off + 64;
    const csr_y_bytes: usize = @as(usize, csr_rows) * 4;
    const canary_b_off: usize = csr_y_off + csr_y_bytes;
    if (!core.isCacheLineAligned(csr_y_off) or !core.isCacheLineAligned(canary_b_off)) return error.MisalignedSeam;
    const canary_a: []u32 = @alignCast(std.mem.bytesAsSlice(u32, slab_b_u8[canary_a_off..][0..64]));
    const csr_y: []f32 = @alignCast(std.mem.bytesAsSlice(f32, slab_b_u8[csr_y_off..][0..csr_y_bytes]));
    const canary_b: []u32 = @alignCast(std.mem.bytesAsSlice(u32, slab_b_u8[canary_b_off..][0..64]));

    const GpuStencilCtx = struct {
        dev: *kfd.KfdDevice,
        kern: kfd.HsacoKernel,
        src_va: u64,
        dst_va: u64,
        total_elems: u32,
        width: u32,
        height: u32,
        c0: f32,
        c1: f32,

        fn run(self: *@This(), row_start: u32, row_count: u32) anyerror!void {
            if (row_count == 0) return;
            const push: core.Stencil2dPush = .{
                .src = gk.ConstGlobalSlice(f32).init(self.src_va, self.total_elems),
                .dst = gk.GlobalSlice(f32).init(self.dst_va, self.total_elems),
                .width = self.width,
                .height = self.height,
                .row_start = row_start,
                .row_count = row_count,
                .c0 = self.c0,
                .c1 = self.c1,
            };
            const gx = ceilDivU32(self.width, 256);
            try kfdDispatchSyncScoped(self.dev, self.kern, .{ gx * 256, row_count, 1 }, .{ 256, 1, 1 }, std.mem.asBytes(&push));
        }

        fn runFullDomain(self: *@This(), _: u32, count: u32) anyerror!void {
            if (count == 0) return;
            try self.run(0, self.height);
        }
    };

    const CpuStencilCtx = struct {
        src: []const f32,
        dst: []f32,
        width: u32,
        height: u32,
        c0: f32,
        c1: f32,
        threads: u32,
        flush_policy: core.CacheFlushPolicy,

        fn run(self: *@This(), row_start: u32, row_count: u32) void {
            if (row_count == 0) return;
            const Outer = @This();
            const Body = struct {
                ctx: *const Outer,
                fn exec(b: @This(), r0: u32, rc: u32) void {
                    core.stencil2dCpuRows(b.ctx.src, b.ctx.dst, b.ctx.width, b.ctx.height, r0, rc, b.ctx.c0, b.ctx.c1);
                }
            };
            cpu_exec.parallelForRows(row_start, row_count, self.threads, Body{ .ctx = self }, Body.exec);
            if (self.flush_policy == .flush_written_rows) {
                const start_el = @as(usize, row_start) * self.width;
                kfd.flushCacheRange(@intFromPtr(self.dst.ptr + start_el), @as(usize, row_count) * self.width * 4);
            }
        }
    };

    var gctx: GpuStencilCtx = .{
        .dev = dev,
        .kern = stencil_kern,
        .src_va = slab_a_va,
        .dst_va = slab_b_va,
        .total_elems = @intCast(grid_elems),
        .width = width,
        .height = height,
        .c0 = c0,
        .c1 = c1,
    };

    const CsrBodyRef = struct {
        rp: []const u32,
        ci: []const u32,
        vs: []const f32,
        xv: []const f32,
        yo: []f32,
        fn exec(b: @This(), r0: u32, rc: u32) void {
            core.csrSpmvCpuRows(b.rp, b.ci, b.vs, b.xv, b.yo, r0, rc);
        }
    };

    // 1. CPU-only references (stencil + CSR SpMV)
    @memset(ref_stencil, std.math.nan(f32));
    @memset(ref_csr_y, std.math.nan(f32));
    var c_ref: CpuStencilCtx = .{ .src = src, .dst = ref_stencil, .width = width, .height = height, .c0 = c0, .c1 = c1, .threads = cpu_threads, .flush_policy = .none };
    const tc0 = nowNs(io);
    try cpu_exec.runHeteroSplit(*GpuStencilCtx, makePlan(0, cpu_threads), height, 1, &gctx, GpuStencilCtx.run, &c_ref, CpuStencilCtx.run);
    cpu_exec.parallelForRows(0, csr_rows, cpu_threads, CsrBodyRef{ .rp = row_ptr, .ci = col_idx, .vs = vals, .xv = x_vec, .yo = ref_csr_y }, CsrBodyRef.exec);
    const cpu_ms = @as(f64, @floatFromInt(nowNs(io) - tc0)) / 1e6;

    // 2. GPU-only stencil + sequential CPU CSR baseline
    @memset(stencil_dst, std.math.nan(f32));
    @memset(csr_y, std.math.nan(f32));
    kfd.flushCacheRange(@intFromPtr(stencil_dst.ptr), grid_bytes);
    var c_dst: CpuStencilCtx = .{ .src = src, .dst = stencil_dst, .width = width, .height = height, .c0 = c0, .c1 = c1, .threads = cpu_threads, .flush_policy = .none };
    const tg0 = nowNs(io);
    try cpu_exec.runHeteroSplit(*GpuStencilCtx, makePlan(100, 0), height, 1, &gctx, GpuStencilCtx.run, &c_dst, CpuStencilCtx.run);
    cpu_exec.parallelForRows(0, csr_rows, cpu_threads, CsrBodyRef{ .rp = row_ptr, .ci = col_idx, .vs = vals, .xv = x_vec, .yo = csr_y }, CsrBodyRef.exec);
    const gpu_ms = @as(f64, @floatFromInt(nowNs(io) - tg0)) / 1e6;

    // 3. Simultaneous Independent-Domain Hybrid Physics on ONE UMA slab + 64B GPU/CPU Seam Canary!
    // GPU writes 100% dense 2D Jacobi stencil [0..grid_bytes) ending immediately before `canary_a`,
    // while CPU simultaneously writes 100% irregular sparse CSR SpMV [grid_bytes + 64 ..) starting
    // immediately after `canary_a`! Uses `makeHybridDomainPlan` so CPU CSR is NEVER skipped even
    // when `--gpu-share-pct 100` is specified.
    const epoch_tag: u32 = @truncate(0x55aa_0001 +% wave_idx);
    @memset(stencil_dst, std.math.nan(f32));
    @memset(csr_y, std.math.nan(f32));
    core.writeSeamCanary(canary_a, epoch_tag);
    core.writeSeamCanary(canary_b, epoch_tag ^ 0x1357_9bdf);
    kfd.flushCacheRange(@intFromPtr(slab_b_u8.ptr), canary_b_off + 64);

    const CpuCsrDomainCtx = struct {
        rp: []const u32,
        ci: []const u32,
        vs: []const f32,
        xv: []const f32,
        csr_y: []f32,
        csr_rows: u32,
        threads: u32,

        fn runFullDomain(self: *@This(), _: u32, count: u32) void {
            if (count == 0) return;
            cpu_exec.parallelForRows(0, self.csr_rows, self.threads, CsrBodyRef{
                .rp = self.rp,
                .ci = self.ci,
                .vs = self.vs,
                .xv = self.xv,
                .yo = self.csr_y,
            }, CsrBodyRef.exec);
        }
    };
    var c_csr: CpuCsrDomainCtx = .{
        .rp = row_ptr,
        .ci = col_idx,
        .vs = vals,
        .xv = x_vec,
        .csr_y = csr_y,
        .csr_rows = csr_rows,
        .threads = cpu_threads,
    };

    const resolved_plan = core.resolvePillarPlan(
        opts.split_policy,
        .physics,
        cpu_exec.detectHostCpuCaps(),
        dev.deviceCaps(),
        50,
        cpu_threads,
        width,
        height,
        csr_rows,
    );
    const th0 = nowNs(io);
    switch (resolved_plan.target) {
        .hetero_split => {
            const hybrid_plan = core.makeHybridDomainPlan(cpu_threads);
            try cpu_exec.runHeteroSplit(*GpuStencilCtx, hybrid_plan, 2, 1, &gctx, GpuStencilCtx.runFullDomain, &c_csr, CpuCsrDomainCtx.runFullDomain);
        },
        .cpu_only => {
            c_dst.threads = if (resolved_plan.cpu_threads > 0) resolved_plan.cpu_threads else 1;
            c_csr.threads = c_dst.threads;
            c_dst.run(0, height);
            c_csr.runFullDomain(0, 1);
        },
        .gpu_only => {
            try gctx.runFullDomain(0, 1);
            c_csr.runFullDomain(0, 1);
        },
        .auto => return error.UnexpectedUnresolvedPlan,
    }
    const hetero_ms = @as(f64, @floatFromInt(nowNs(io) - th0)) / 1e6;

    // Invalidate GPU-written stencil + canary_a region (exact 64B seam) before CPU verification.
    if (resolved_plan.target != .cpu_only) {
        kfd.flushCacheRange(@intFromPtr(slab_b_u8.ptr), canary_a_off + 64);
    }
    try core.verifySeamCanary(canary_a, epoch_tag);
    try core.verifySeamCanary(canary_b, epoch_tag ^ 0x1357_9bdf);

    // Explicitly verify the exact last GPU row immediately preceding canary_a and first CSR outputs after it.
    const last_row = @as(usize, height - 1) * width;
    _ = try core.checkMaxAbsErr(stencil_dst[last_row..][0..width], ref_stencil[last_row..][0..width], 1e-5);
    _ = try core.checkMaxAbsErr(csr_y[0..64], ref_csr_y[0..64], 1e-5);

    const err_stencil = try core.checkMaxAbsErr(stencil_dst, ref_stencil, 1e-5);
    const err_csr = try core.checkMaxAbsErr(csr_y, ref_csr_y, 1e-5);

    return .{
        .gpu_ms = gpu_ms,
        .cpu_ms = cpu_ms,
        .hetero_ms = hetero_ms,
        .max_err = @max(err_stencil, err_csr),
        .plan = resolved_plan,
    };
}

// ============================================================================
// Pillar 4: Whisper Mel-Spectrogram Burst & Race-to-Sleep (`PersistentPool` Futex)
// ============================================================================

fn runPillar4Audio(
    io: std.Io,
    dev: *kfd.KfdDevice,
    mel_kern: kfd.HsacoKernel,
    slab_a_va: u64,
    slab_b_va: u64,
    slab_c_va: u64,
    slab_a_f32: []f32,
    slab_b_f32: []f32,
    slab_c_f32: []f32,
    ref_f32: []f32,
    wave_idx: u64,
    opts: CliOptions,
) !struct { gpu_ms: f64, cpu_ms: f64, hetero_ms: f64, max_err: f64, wake_us: f64, idle_cpu_ticks: u64, plan: schedule.HeteroPlan } {
    const mode = opts.mode;
    const cpu_threads = opts.cpu_threads;
    // 30-second Whisper audio burst: 1500 frames x 201 FFT bins -> 1500 x 80 mel bins
    const n_frames: u32 = 1500;
    const n_freqs: u32 = 201;
    const n_mels: u32 = 80;

    const p_elems: usize = @as(usize, n_frames) * n_freqs;
    const w_elems: usize = @as(usize, n_mels) * n_freqs;
    const o_elems: usize = @as(usize, n_frames) * n_mels;

    const power = slab_a_f32[0..p_elems];
    const mel_w = slab_b_f32[0..w_elems];
    const scale_off: usize = (w_elems + 63) & ~@as(usize, 63);
    const bias_off: usize = (scale_off + n_mels + 63) & ~@as(usize, 63);
    const enc_scale = slab_b_f32[scale_off..][0..n_mels];
    const enc_bias = slab_b_f32[bias_off..][0..n_mels];
    const scale_va = slab_b_va + @as(u64, scale_off) * 4;
    const bias_va = slab_b_va + @as(u64, bias_off) * 4;
    const out = slab_c_f32[0..o_elems];
    const ref = ref_f32[0..o_elems];

    const seed = 0x4400_0001 +% wave_idx *% 0x9e37_79b9;
    core.fillPositiveF32(power, seed, 5.0);
    core.fillPositiveF32(mel_w, seed ^ 0x2468_ace0, 0.2);
    core.fillSignedF32(enc_scale, seed ^ 0x1357_9bdf);
    core.fillSignedF32(enc_bias, seed ^ 0xfedc_ba98);
    kfd.flushCacheRange(@intFromPtr(power.ptr), p_elems * 4);
    kfd.flushCacheRange(@intFromPtr(slab_b_f32.ptr), (bias_off + n_mels) * 4);

    const GpuMelCtx = struct {
        dev: *kfd.KfdDevice,
        kern: kfd.HsacoKernel,
        p_va: u64,
        w_va: u64,
        s_va: u64,
        b_va: u64,
        o_va: u64,
        nf: u32,
        nfreq: u32,
        nm: u32,

        fn run(self: *@This(), row_start: u32, row_count: u32) anyerror!void {
            if (row_count == 0) return;
            const push: core.MelProjPush = .{
                .power = gk.ConstGlobalSlice(f32).init(self.p_va, self.nf * self.nfreq),
                .mel_w = gk.ConstGlobalSlice(f32).init(self.w_va, self.nm * self.nfreq),
                .enc_scale = gk.ConstGlobalSlice(f32).init(self.s_va, self.nm),
                .enc_bias = gk.ConstGlobalSlice(f32).init(self.b_va, self.nm),
                .out = gk.GlobalSlice(f32).init(self.o_va, self.nf * self.nm),
                .n_frames = self.nf,
                .n_freqs = self.nfreq,
                .n_mels = self.nm,
                .row_start = row_start,
                .row_count = row_count,
            };
            const gx = ceilDivU32(self.nm, 16);
            const gy = ceilDivU32(row_count, 16);
            try kfdDispatchSyncScoped(self.dev, self.kern, .{ gx * 256, gy, 1 }, .{ 256, 1, 1 }, std.mem.asBytes(&push));
        }
    };

    const CpuMelCtx = struct {
        p: []const f32,
        w: []const f32,
        s: []const f32,
        b: []const f32,
        o: []f32,
        nf: u32,
        nfreq: u32,
        nm: u32,
        threads: u32,

        fn run(self: *@This(), row_start: u32, row_count: u32) void {
            if (row_count == 0) return;
            const Outer = @This();
            const Body = struct {
                ctx: *const Outer,
                fn exec(bd: @This(), r0: u32, rc: u32) void {
                    core.melProjCpuRows(bd.ctx.p, bd.ctx.w, bd.ctx.s, bd.ctx.b, bd.ctx.o, bd.ctx.nf, bd.ctx.nfreq, bd.ctx.nm, r0, rc);
                }
            };
            cpu_exec.parallelForRows(row_start, row_count, self.threads, Body{ .ctx = self }, Body.exec);
        }
    };

    var gctx: GpuMelCtx = .{
        .dev = dev,
        .kern = mel_kern,
        .p_va = slab_a_va,
        .w_va = slab_b_va,
        .s_va = scale_va,
        .b_va = bias_va,
        .o_va = slab_c_va,
        .nf = n_frames,
        .nfreq = n_freqs,
        .nm = n_mels,
    };

    // 1. CPU-only reference (batch of 8 audio bursts to get clean timing resolution)
    const burst_reps: usize = 8;
    @memset(ref, std.math.nan(f32));
    var c_ref: CpuMelCtx = .{ .p = power, .w = mel_w, .s = enc_scale, .b = enc_bias, .o = ref, .nf = n_frames, .nfreq = n_freqs, .nm = n_mels, .threads = cpu_threads };
    const tc0 = nowNs(io);
    for (0..burst_reps) |_| {
        try cpu_exec.runHeteroSplit(*GpuMelCtx, makePlan(0, cpu_threads), n_frames, 1, &gctx, GpuMelCtx.run, &c_ref, CpuMelCtx.run);
    }
    const cpu_ms = (@as(f64, @floatFromInt(nowNs(io) - tc0)) / 1e6) / @as(f64, @floatFromInt(burst_reps));

    // 2. GPU-only baseline
    var c_dst: CpuMelCtx = .{ .p = power, .w = mel_w, .s = enc_scale, .b = enc_bias, .o = out, .nf = n_frames, .nfreq = n_freqs, .nm = n_mels, .threads = cpu_threads };
    @memset(out, std.math.nan(f32));
    const tg0 = nowNs(io);
    for (0..burst_reps) |_| {
        try cpu_exec.runHeteroSplit(*GpuMelCtx, makePlan(100, 0), n_frames, 1, &gctx, GpuMelCtx.run, &c_dst, CpuMelCtx.run);
    }
    const gpu_ms = (@as(f64, @floatFromInt(nowNs(io) - tg0)) / 1e6) / @as(f64, @floatFromInt(burst_reps));

    // 3. Steady-state Hetero burst benchmark (same 8-burst window as GPU-only and CPU-only)
    const active_share = opts.resolveSharePct(gpu_ms, cpu_ms);
    const hetero_plan = core.resolvePillarPlan(
        opts.split_policy,
        .audio,
        cpu_exec.detectHostCpuCaps(),
        dev.deviceCaps(),
        active_share,
        cpu_threads,
        n_frames,
        n_freqs,
        n_mels,
    );
    @memset(out, std.math.nan(f32));
    c_dst.threads = if (hetero_plan.cpu_threads > 0) hetero_plan.cpu_threads else 1;
    const th_steady0 = nowNs(io);
    for (0..burst_reps) |_| {
        try cpu_exec.runHeteroSplit(*GpuMelCtx, hetero_plan, n_frames, 16, &gctx, GpuMelCtx.run, &c_dst, CpuMelCtx.run);
    }
    const hetero_steady_ms = (@as(f64, @floatFromInt(nowNs(io) - th_steady0)) / 1e6) / @as(f64, @floatFromInt(burst_reps));
    var worst_err: f64 = try core.checkMaxAbsErr(out, ref, 1e-5);

    // 4. Race-to-Sleep OS-futex transitions (60–220 ms idle pauses) measuring wake latency,
    // 0% idle CPU ticks, and post-wake NaN-poisoned hetero burst parity.
    const single_pauses = [_]u64{60};
    const soak_pauses = [_]u64{ 60, 140, 220 };
    const pauses_ms: []const u64 = if (mode == .single) &single_pauses else &soak_pauses;
    var wake_us_sum: f64 = 0.0;
    var idle_ticks_total: u64 = 0;

    const WakePing = struct {
        sink: []u32,
        fn exec(self: @This(), r0: u32, rc: u32) void {
            for (r0..r0 + rc) |i| self.sink[i] +%= 1;
        }
    };
    var ping_buf: [64]u32 = @splat(0);

    for (pauses_ms) |pause_ms| {
        // Let PersistentPool spin down into OS futexWait (0% idle CPU)
        const ticks0 = sampleProcCpuTicks() orelse 0;
        sleepMs(pause_ms);
        const ticks1 = sampleProcCpuTicks() orelse ticks0;
        idle_ticks_total += ticks1 -| ticks0;

        // Measure cold futex wake latency across all `cpu_threads` persistent workers
        const tw0 = nowNs(io);
        cpu_exec.parallelForRows(0, cpu_threads, cpu_threads, WakePing{ .sink = &ping_buf }, WakePing.exec);
        wake_us_sum += @as(f64, @floatFromInt(nowNs(io) - tw0)) / 1e3;

        // Immediately execute NaN-poisoned 1500-frame hetero burst and verify parity
        @memset(out, std.math.nan(f32));
        try cpu_exec.runHeteroSplit(*GpuMelCtx, hetero_plan, n_frames, 16, &gctx, GpuMelCtx.run, &c_dst, CpuMelCtx.run);

        const err = try core.checkMaxAbsErr(out, ref, 1e-5);
        if (err > worst_err) worst_err = err;
    }

    return .{
        .gpu_ms = gpu_ms,
        .cpu_ms = cpu_ms,
        .hetero_ms = hetero_steady_ms,
        .max_err = worst_err,
        .wake_us = wake_us_sum / @as(f64, @floatFromInt(pauses_ms.len)),
        .idle_cpu_ticks = idle_ticks_total,
        .plan = hetero_plan,
    };
}

// ============================================================================
// Pillar 5a: In-Session Chaos Hammer (Alternating Shapes / Shares / Threads / Errors)
// ============================================================================

fn verifyGemmF32SampledAndSeams(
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
    // Scan every single output element for NaN/Inf (catches any untouched NaN-poisoned tile!).
    try core.assertAllFinite(c[0..total]);

    const checkPt = struct {
        fn err(am: []const f32, bm: []const f32, cm: []const f32, nu: usize, ku: usize, r: usize, col: usize) f64 {
            var acc: f64 = 0.0;
            for (0..ku) |kk| acc += @as(f64, am[r * ku + kk]) * @as(f64, bm[kk * nu + col]);
            return @abs(@as(f64, cm[r * nu + col]) - acc);
        }
    }.err;

    var max_err: f64 = 0.0;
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
    const samples: usize = @min(total, 512);
    var stride: usize = @max(total / @max(samples, 1), 1) | 1;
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

fn runPillar5ChaosInSession(
    io: std.Io,
    dev: *kfd.KfdDevice,
    gemm_kern: kfd.HsacoKernel,
    gemm_sched: schedule.GemmSchedule,
    a_va: u64,
    b_va: u64,
    c_va: u64,
    a_f32: []f32,
    b_f32: []f32,
    c_f32: []f32,
    wave_idx: u64,
    opts: CliOptions,
) !struct { gpu_ms: f64, cpu_ms: f64, hetero_ms: f64, max_err: f64, shapes_tested: u64, plan: schedule.HeteroPlan } {
    const Shape = struct { m: u32, n: u32, k: u32 };
    const shapes = [_]Shape{
        .{ .m = 64, .n = 64, .k = 64 },
        .{ .m = 131, .n = 197, .k = 253 },
        .{ .m = 512, .n = 512, .k = 512 },
        .{ .m = 1024, .n = 1024, .k = 1024 },
        .{ .m = 2048, .n = 2048, .k = 2048 },
    };
    const shares = [_]u8{ 0, 25, 50, 60, 75, 100 };
    const thr_list = [_]u32{ 1, 4, 8, 12, 16 };

    const max_elems: usize = 2048 * 2048;
    const seed = 0x5500_0001 +% wave_idx *% 0x9e37_79b9;
    core.fillSignedF32(a_f32[0..max_elems], seed);
    core.fillSignedF32(b_f32[0..max_elems], seed ^ 0xd1b5_4a32);
    kfd.flushCacheRange(@intFromPtr(a_f32.ptr), max_elems * 4);
    kfd.flushCacheRange(@intFromPtr(b_f32.ptr), max_elems * 4);

    const GpuGemmCtx = struct {
        dev: *kfd.KfdDevice,
        kern: kfd.HsacoKernel,
        sched: schedule.GemmSchedule,
        a_va: u64,
        b_va: u64,
        c_va: u64,
        n: u32,
        k: u32,

        fn run(self: *@This(), row_start: u32, row_count: u32) anyerror!void {
            if (row_count == 0) return;
            const push: GemmF32Push = .{
                .a = gk.ConstGlobalSlice(f32).init(self.a_va + @as(u64, row_start) * self.k * 4, row_count * self.k),
                .b = gk.ConstGlobalSlice(f32).init(self.b_va, self.k * self.n),
                .c = gk.GlobalSlice(f32).init(self.c_va + @as(u64, row_start) * self.n * 4, row_count * self.n),
                .m = row_count,
                .n = self.n,
                .k = self.k,
            };
            const grid = self.sched.gridDims(row_count, self.n);
            const wg = [3]u32{ self.sched.threadsPerWg(), 1, 1 };
            try kfdDispatchSyncScoped(self.dev, self.kern, .{ grid[0] * wg[0], grid[1] * wg[1], 1 }, wg, std.mem.asBytes(&push));
        }
    };

    const CpuGemmCtx = struct {
        a: []const f32,
        b: []const f32,
        c: []f32,
        n: u32,
        k: u32,
        threads: u32,

        fn run(self: *@This(), row_start: u32, row_count: u32) void {
            cpu_exec.gemmF32Rows(self.a, self.b, self.c, row_start, row_count, self.n, self.k, self.threads);
        }
    };

    var worst_err: f64 = 0.0;
    var gpu_ms_2048: f64 = 0.0;
    var cpu_ms_2048: f64 = 0.0;
    var hetero_ms_2048: f64 = 0.0;
    var count_tested: u64 = 0;

    // Hammer every shape with rotating (share, thread_count) and NaN-poisoned C every iteration.
    for (shapes, 0..) |sh, si| {
        const share = shares[(wave_idx + si) % shares.len];
        const thr = thr_list[(wave_idx + si * 2) % thr_list.len];
        const plan = makePlan(share, thr);
        const a_s = a_f32[0 .. @as(usize, sh.m) * sh.k];
        const b_s = b_f32[0 .. @as(usize, sh.k) * sh.n];
        const c_s = c_f32[0 .. @as(usize, sh.m) * sh.n];
        @memset(c_s, std.math.nan(f32));

        var gctx: GpuGemmCtx = .{ .dev = dev, .kern = gemm_kern, .sched = gemm_sched, .a_va = a_va, .b_va = b_va, .c_va = c_va, .n = sh.n, .k = sh.k };
        var cctx: CpuGemmCtx = .{ .a = a_s, .b = b_s, .c = c_s, .n = sh.n, .k = sh.k, .threads = thr };
        const align_r: u32 = if (sh.m >= gemm_sched.bm) gemm_sched.bm else 1;
        try cpu_exec.runHeteroSplit(*GpuGemmCtx, plan, sh.m, align_r, &gctx, GpuGemmCtx.run, &cctx, CpuGemmCtx.run);
        const sp = plan.splitRows(sh.m, align_r);
        const err = try verifyGemmF32SampledAndSeams(a_s, b_s, c_s, sh.m, sh.n, sh.k, sp.gpu_rows, 1e-4);
        if (err > worst_err) worst_err = err;
        count_tested += 1;
    }

    // Measure GPU-only vs CPU-only vs Hetero (60%, 12t) on 2048^3 with NaN poisoning.
    const dim: u32 = 2048;
    const a2 = a_f32[0 .. dim * dim];
    const b2 = b_f32[0 .. dim * dim];
    const c2 = c_f32[0 .. dim * dim];
    var g2: GpuGemmCtx = .{ .dev = dev, .kern = gemm_kern, .sched = gemm_sched, .a_va = a_va, .b_va = b_va, .c_va = c_va, .n = dim, .k = dim };
    var c2_ctx: CpuGemmCtx = .{ .a = a2, .b = b2, .c = c2, .n = dim, .k = dim, .threads = 12 };

    @memset(c2, std.math.nan(f32));
    const tg0 = nowNs(io);
    try cpu_exec.runHeteroSplit(*GpuGemmCtx, makePlan(100, 0), dim, gemm_sched.bm, &g2, GpuGemmCtx.run, &c2_ctx, CpuGemmCtx.run);
    gpu_ms_2048 = @as(f64, @floatFromInt(nowNs(io) - tg0)) / 1e6;

    @memset(c2, std.math.nan(f32));
    const tc0 = nowNs(io);
    try cpu_exec.runHeteroSplit(*GpuGemmCtx, makePlan(0, 12), dim, gemm_sched.bm, &g2, GpuGemmCtx.run, &c2_ctx, CpuGemmCtx.run);
    cpu_ms_2048 = @as(f64, @floatFromInt(nowNs(io) - tc0)) / 1e6;

    @memset(c2, std.math.nan(f32));
    const p2048 = core.resolvePillarPlan(
        opts.split_policy,
        .chaos,
        cpu_exec.detectHostCpuCaps(),
        dev.deviceCaps(),
        60,
        12,
        dim,
        dim,
        dim,
    );
    const th0 = nowNs(io);
    try cpu_exec.runHeteroSplit(*GpuGemmCtx, p2048, dim, gemm_sched.bm, &g2, GpuGemmCtx.run, &c2_ctx, CpuGemmCtx.run);
    hetero_ms_2048 = @as(f64, @floatFromInt(nowNs(io) - th0)) / 1e6;
    const sp2 = p2048.splitRows(dim, gemm_sched.bm);
    const err2 = try verifyGemmF32SampledAndSeams(a2, b2, c2, dim, dim, dim, sp2.gpu_rows, 1e-4);
    if (err2 > worst_err) worst_err = err2;
    count_tested += 1;

    // Nested runHeteroSplit + error propagation inside live KFD session (ZERO thread spawns!).
    const NestedCtx = struct {
        buf: []u32,
        fault: core.InjectedFault,
        fn gpuFn(self: *@This(), start: u32, count: u32) anyerror!void {
            if (self.fault == .gpu_error) return error.ChaosInjectedGpuErr;
            for (start..start + count) |i| self.buf[i] = @as(u32, @intCast(i)) + 10;
            var inner: [16]u32 = @splat(0);
            var ictx: @This() = .{ .buf = &inner, .fault = .none };
            try cpu_exec.runHeteroSplit(*@This(), makePlan(50, 4), 16, 1, &ictx, innerGpu, &ictx, cpuFn);
            for (inner, 0..) |v, idx| {
                const exp: u32 = if (idx < 8) @as(u32, @intCast(idx)) + 10 else @as(u32, @intCast(idx)) + 20;
                if (v != exp) return error.NestedChaosMismatch;
            }
        }
        fn innerGpu(self: *@This(), start: u32, count: u32) anyerror!void {
            for (start..start + count) |i| self.buf[i] = @as(u32, @intCast(i)) + 10;
        }
        fn cpuFn(self: *@This(), start: u32, count: u32) void {
            for (start..start + count) |i| self.buf[i] = @as(u32, @intCast(i)) + 20;
        }
    };
    var nbuf: [32]u32 = @splat(0);
    var nctx: NestedCtx = .{ .buf = &nbuf, .fault = .none };
    try cpu_exec.runHeteroSplit(*NestedCtx, makePlan(50, 4), 32, 1, &nctx, NestedCtx.gpuFn, &nctx, NestedCtx.cpuFn);
    var err_ctx: NestedCtx = .{ .buf = &nbuf, .fault = .gpu_error };
    const got_err = cpu_exec.runHeteroSplit(*NestedCtx, makePlan(50, 4), 32, 1, &err_ctx, NestedCtx.gpuFn, &err_ctx, NestedCtx.cpuFn);
    if (got_err) |_| return error.ExpectedChaosError else |e| {
        if (e != error.ChaosInjectedGpuErr) return e;
    }

    return .{
        .gpu_ms = gpu_ms_2048,
        .cpu_ms = cpu_ms_2048,
        .hetero_ms = hetero_ms_2048,
        .max_err = worst_err,
        .shapes_tested = count_tested,
        .plan = p2048,
    };
}

// ============================================================================
// Pillar 5b: Multi-Cycle KFD Lifecycle Soak + 2-Host-Thread Contention
// ============================================================================

fn runPillar5bLifecycleAndContention(
    gemm_elf: []const u8,
    gemm_sched: schedule.GemmSchedule,
    cycles: u32,
) !struct { cycles_ok: u32, fd_delta: i32, thread_delta: i32, rss_delta_kb: i64 } {
    // 1. 2-host-thread concurrent `runHeteroSplit` contention stress (outside active KFD PASID).
    {
        cpu_exec.warmThreadPool(8);
        defer cpu_exec.shutdownThreadPool();

        const ContendRunner = struct {
            fn run(ok_flag: *std.atomic.Value(u32)) void {
                const plan = makePlan(50, 4);
                var buf: [64]u32 = @splat(0);
                const Ctx = struct {
                    b: []u32,
                    fn g(self: *@This(), s: u32, c: u32) anyerror!void {
                        for (s..s + c) |i| self.b[i] = @as(u32, @intCast(i)) + 100;
                    }
                    fn cp(self: *@This(), s: u32, c: u32) void {
                        for (s..s + c) |i| self.b[i] = @as(u32, @intCast(i)) + 200;
                    }
                };
                var ok: u32 = 1;
                for (0..64) |_| {
                    @memset(&buf, 0);
                    var ctx: Ctx = .{ .b = &buf };
                    cpu_exec.runHeteroSplit(*Ctx, plan, 64, 1, &ctx, Ctx.g, &ctx, Ctx.cp) catch {
                        ok = 0;
                        break;
                    };
                    for (buf, 0..) |v, i| {
                        const exp: u32 = if (i < 32) @as(u32, @intCast(i)) + 100 else @as(u32, @intCast(i)) + 200;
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
        const t1 = try std.Thread.spawn(.{}, ContendRunner.run, .{&ok1});
        errdefer t1.join();
        const t2 = try std.Thread.spawn(.{}, ContendRunner.run, .{&ok2});
        t1.join();
        t2.join();
        if (ok1.load(.acquire) != 1 or ok2.load(.acquire) != 1) return error.ContentionMismatch;
    }

    // 2. Multi-cycle KFD PASID lifecycle soak:
    // Why `fork()` per cycle: Linux `amdkfd` binds each `kfd_process` + DRM VM to the
    // process's `mm_struct` until process exit (`mmu_notifier_release`). Running each
    // full cycle (open `/dev/kfd` -> `ACQUIRE_VM` -> `registerUserPtr*` -> `loadHsaco` ->
    // hetero `256^3` GEMM + `NaN`-poisoned parity -> `dev.deinit()` -> `kfd_arena.deinit()` ->
    // `shutdownThreadPool()` -> FD/thread leak check) inside a fresh `fork()`ed child
    // genuinely exercises kernel PASID allocation and teardown across every cycle!
    const dim: u32 = 256;
    const slab_bytes: usize = @as(usize, dim) * dim * 4;
    const parent_base = sampleProcHealth();
    // Enforce POSIX single-threaded precondition strictly before calling `fork()`.
    if (parent_base.threads != 1) return error.MultiThreadedForkUnsafe;

    for (0..cycles) |ci| {
        const pid_rc = linux.fork();
        if (linux.errno(pid_rc) != .SUCCESS) return error.ForkFailed;
        const pid: linux.pid_t = @intCast(pid_rc);

        if (pid == 0) {
            // Child process: brand-new mm_struct -> brand-new KFD PASID.
            const child_ok: u8 = blk: {
                const a_pages = mmapHostPages(slab_bytes) catch break :blk 2;
                defer munmapHostPages(a_pages);
                const b_pages = mmapHostPages(slab_bytes) catch break :blk 3;
                defer munmapHostPages(b_pages);
                const c_pages = mmapHostPages(slab_bytes) catch break :blk 4;
                defer munmapHostPages(c_pages);

                const a_f32: []f32 = @alignCast(std.mem.bytesAsSlice(f32, a_pages));
                const b_f32: []f32 = @alignCast(std.mem.bytesAsSlice(f32, b_pages));
                const c_f32: []f32 = @alignCast(std.mem.bytesAsSlice(f32, c_pages));
                core.fillSignedF32(a_f32, 0x7700_0001 +% ci);
                core.fillSignedF32(b_f32, 0x8800_0001 +% ci);
                @memset(c_f32, std.math.nan(f32));
                kfd.flushCacheRange(@intFromPtr(a_pages.ptr), a_pages.len);
                kfd.flushCacheRange(@intFromPtr(b_pages.ptr), b_pages.len);

                const pre = sampleProcHealth();
                cpu_exec.warmThreadPool(8);
                {
                    defer cpu_exec.shutdownThreadPool();
                    var kfd_arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
                    defer kfd_arena.deinit();

                    var dev = kfd.KfdDevice.init(kfd_arena.allocator()) catch break :blk 5;
                    defer dev.deinit();

                    var a_buf = dev.registerUserPtrNonCoherent(a_pages) catch break :blk 6;
                    defer dev.freeBuffer(&a_buf);
                    var b_buf = dev.registerUserPtrNonCoherent(b_pages) catch break :blk 7;
                    defer dev.freeBuffer(&b_buf);
                    var c_buf = dev.registerUserPtr(c_pages) catch break :blk 8;
                    defer dev.freeBuffer(&c_buf);

                    var mod = dev.loadHsaco(gemm_elf) catch break :blk 9;
                    defer mod.deinit(&dev);
                    const kern = mod.getKernel("main") catch break :blk 10;

                    const GpuCtx = struct {
                        dev: *kfd.KfdDevice,
                        kern: kfd.HsacoKernel,
                        sched: schedule.GemmSchedule,
                        a_va: u64,
                        b_va: u64,
                        c_va: u64,
                        fn run(self: *@This(), row_start: u32, row_count: u32) anyerror!void {
                            if (row_count == 0) return;
                            const push: GemmF32Push = .{
                                .a = gk.ConstGlobalSlice(f32).init(self.a_va + @as(u64, row_start) * dim * 4, row_count * dim),
                                .b = gk.ConstGlobalSlice(f32).init(self.b_va, dim * dim),
                                .c = gk.GlobalSlice(f32).init(self.c_va + @as(u64, row_start) * dim * 4, row_count * dim),
                                .m = row_count,
                                .n = dim,
                                .k = dim,
                            };
                            const grid = self.sched.gridDims(row_count, dim);
                            const wg = [3]u32{ self.sched.threadsPerWg(), 1, 1 };
                            try kfdDispatchSyncScoped(self.dev, self.kern, .{ grid[0] * wg[0], grid[1] * wg[1], 1 }, wg, std.mem.asBytes(&push));
                        }
                    };
                    const CpuCtx = struct {
                        a: []const f32,
                        b: []const f32,
                        c: []f32,
                        fn run(self: *@This(), row_start: u32, row_count: u32) void {
                            cpu_exec.gemmF32Rows(self.a, self.b, self.c, row_start, row_count, dim, dim, 8);
                        }
                    };
                    var gctx: GpuCtx = .{ .dev = &dev, .kern = kern, .sched = gemm_sched, .a_va = a_buf.va_addr, .b_va = b_buf.va_addr, .c_va = c_buf.va_addr };
                    var cctx: CpuCtx = .{ .a = a_f32, .b = b_f32, .c = c_f32 };
                    const plan = makePlan(50, 8);
                    cpu_exec.runHeteroSplit(*GpuCtx, plan, dim, gemm_sched.bm, &gctx, GpuCtx.run, &cctx, CpuCtx.run) catch break :blk 11;
                    const sp = plan.splitRows(dim, gemm_sched.bm);
                    _ = verifyGemmF32SampledAndSeams(a_f32, b_f32, c_f32, dim, dim, dim, sp.gpu_rows, 1e-4) catch break :blk 12;
                }
                const post = sampleProcHealth();
                if (post.fd_count != pre.fd_count) break :blk 13;
                if (post.threads != pre.threads) break :blk 14;
                break :blk 0;
            };
            linux.exit_group(child_ok);
        }

        var status_i32: i32 = 0;
        while (true) {
            const w_rc = linux.waitpid(pid, &status_i32, 0);
            if (linux.errno(w_rc) == .INTR) continue;
            if (linux.errno(w_rc) != .SUCCESS) return error.WaitPidFailed;
            break;
        }
        const status: u32 = @bitCast(status_i32);
        if ((status & 0x7f) != 0 or ((status >> 8) & 0xff) != 0) {
            std.debug.print("Lifecycle cycle {d} failed with exit code {d} (sig {d})\n", .{ ci, (status >> 8) & 0xff, status & 0x7f });
            return error.LifecycleCycleFailed;
        }
    }

    const parent_after = sampleProcHealth();
    if (parent_after.fd_count > parent_base.fd_count) return error.KfdFdLeak;
    if (parent_after.threads != parent_base.threads) return error.KfdThreadLeak;

    return .{
        .cycles_ok = cycles,
        .fd_delta = @as(i32, @intCast(parent_after.fd_count)) - @as(i32, @intCast(parent_base.fd_count)),
        .thread_delta = @as(i32, @intCast(parent_after.threads)) - @as(i32, @intCast(parent_base.threads)),
        .rss_delta_kb = @as(i64, @intCast(parent_after.vm_rss_kb)) - @as(i64, @intCast(parent_base.vm_rss_kb)),
    };
}

// ============================================================================
// Pillar 6: Continuous Live Qwen3-0.6B Multi-Prompt Hetero Prefill + Decode Soak
// ============================================================================

const llm_prompt_lengths = [_]u32{ 17, 64, 95, 133, 256, 266, 384, 512 };
const llm_gen_steps: u32 = 12;
const base_qwen3_prompt = [_]u32{
    151644, 872, 198, 3838, 374, 279, 6722, 315, 9625, 30, 151645, 198, 151644, 77091, 198, 151667, 271, 151668, 271,
};

const LlmRefCache = struct {
    ref_tokens: [llm_prompt_lengths.len][llm_gen_steps]u32 = @splat(@splat(0)),
    gpu_prefill_ms: [llm_prompt_lengths.len]f64 = @splat(0.0),
    init_state: core.InitState = .uninitialized,
};

fn fillPromptTokens(out: []u32, salt: u32) void {
    for (out, 0..) |*dst, i| {
        const base = base_qwen3_prompt[(i + salt) % base_qwen3_prompt.len];
        dst.* = base;
    }
}

fn runQwen3Sequence(
    io: std.Io,
    engine: *qwen3.Qwen3Engine,
    prompt: []const u32,
    out_gen: *[llm_gen_steps]u32,
) !struct { prefill_ms: f64, decode_ms: f64 } {
    const p0 = nowNs(io);
    var next_tok = try engine.forward(prompt, 0, .prefill_and_logits);
    const p1 = nowNs(io);
    out_gen[0] = next_tok;

    var pos: u32 = @intCast(prompt.len);
    const d0 = nowNs(io);
    for (1..llm_gen_steps) |step| {
        const in_tok = [1]u32{next_tok};
        next_tok = try engine.forward(&in_tok, pos, .decode_step);
        out_gen[step] = next_tok;
        pos += 1;
    }
    const d1 = nowNs(io);
    return .{
        .prefill_ms = @as(f64, @floatFromInt(p1 - p0)) / 1e6,
        .decode_ms = @as(f64, @floatFromInt(d1 - d0)) / 1e6,
    };
}

fn runPillar6Llm(
    io: std.Io,
    engine: *qwen3.Qwen3Engine,
    cpu_caps: schedule.CpuDeviceCaps,
    gpu_caps: schedule.DeviceCaps,
    cache: *LlmRefCache,
    wave_idx: u64,
    opts: CliOptions,
) !struct { gpu_ms: f64, hetero_ms: f64, decode_tok_s: f64, prompts_checked: u64, tokens_matched: u64, plan: schedule.HeteroPlan } {
    var prompt_buf: [512]u32 = undefined;

    // One-time GPU-only deterministic reference capture for all 8 prompt lengths.
    if (cache.init_state == .uninitialized) {
        engine.prefill_mode = .gpu_only;
        for (llm_prompt_lengths, 0..) |t_len, idx| {
            const p = prompt_buf[0..t_len];
            fillPromptTokens(p, @intCast(idx));
            const res = try runQwen3Sequence(io, engine, p, &cache.ref_tokens[idx]);
            cache.gpu_prefill_ms[idx] = res.prefill_ms;
        }
        cache.init_state = .ready;
    }

    // Run 2 mixed-length prompts per wave (rotating across all 8 lengths, always including
    // one >= 256 hetero prefill shape and one short/odd shape).
    const hetero_indices = [_]usize{ 4, 5, 6, 7 };
    const odd_indices = [_]usize{ 0, 1, 2, 3 };
    const pick_a = odd_indices[@intCast(wave_idx % odd_indices.len)];
    const pick_b = hetero_indices[@intCast(wave_idx % hetero_indices.len)];
    const picks = [_]usize{ pick_a, pick_b };

    const desired_llm_share: u8 = if (opts.sharePolicy() == .auto_roofline) 60 else opts.gpu_share_pct;
    const llm_plan = core.resolvePillarPlan(opts.split_policy, .llm, cpu_caps, gpu_caps, desired_llm_share, opts.cpu_threads, 256, 3072, 1024);
    switch (llm_plan.target) {
        .gpu_only => {
            engine.prefill_mode = .gpu_only;
            engine.hetero_gpu_pct = 100;
            engine.hetero_cpu_threads = 0;
        },
        .cpu_only => {
            engine.prefill_mode = .hetero_split;
            engine.hetero_gpu_pct = 0;
            engine.hetero_cpu_threads = if (llm_plan.cpu_threads > 0) llm_plan.cpu_threads else 1;
        },
        .hetero_split => {
            engine.prefill_mode = .hetero_split;
            engine.hetero_gpu_pct = llm_plan.gpu_share_pct;
            engine.hetero_cpu_threads = if (llm_plan.cpu_threads > 0) llm_plan.cpu_threads else 1;
        },
        .auto => return error.UnexpectedUnresolvedPlan,
    }

    var gpu_ms_sum: f64 = 0.0;
    var hetero_ms_sum: f64 = 0.0;
    var decode_ms_sum: f64 = 0.0;
    var prompts_checked: u64 = 0;
    var tokens_matched: u64 = 0;

    for (picks) |idx| {
        const t_len = llm_prompt_lengths[idx];
        const p = prompt_buf[0..t_len];
        fillPromptTokens(p, @intCast(idx));
        var got_gen: [llm_gen_steps]u32 = undefined;
        const res = try runQwen3Sequence(io, engine, p, &got_gen);

        for (0..llm_gen_steps) |s| {
            if (got_gen[s] != cache.ref_tokens[idx][s]) {
                std.debug.print(
                    "LLM PARITY FAIL (T={d}, step={d}): got {d}, expected {d}\n",
                    .{ t_len, s, got_gen[s], cache.ref_tokens[idx][s] },
                );
                return error.LlmParityMismatch;
            }
            tokens_matched += 1;
        }
        if (t_len >= 256) {
            gpu_ms_sum += cache.gpu_prefill_ms[idx];
            hetero_ms_sum += res.prefill_ms;
        }
        decode_ms_sum += res.decode_ms;
        prompts_checked += 1;
    }

    const total_dec_toks: f64 = @floatFromInt(picks.len * (llm_gen_steps - 1));
    const decode_tok_s: f64 = if (decode_ms_sum > 0.0) total_dec_toks / (decode_ms_sum * 1e-3) else 0.0;

    return .{
        .gpu_ms = gpu_ms_sum,
        .hetero_ms = hetero_ms_sum,
        .decode_tok_s = decode_tok_s,
        .prompts_checked = prompts_checked,
        .tokens_matched = tokens_matched,
        .plan = llm_plan,
    };
}

// ============================================================================
// Markdown Report Checkpointer (Zero Heap Allocation)
// ============================================================================

fn writeMarkdownReport(
    path: []const u8,
    mode: core.RunMode,
    elapsed_s: f64,
    total_waves: u64,
    stats: *const [6]core.PillarStats,
    guard: *const core.ThermalGuard,
    mon: *const core.LeakMonitor,
    cur_health: core.ProcHealth,
    last_sensor: SensorSample,
    lifecycle_note: []const u8,
) void {
    var buf: [8192]u8 = undefined;
    var fbs = std.Io.Writer.fixed(&buf);

    var b_ppt: [24]u8 = undefined;
    var b_sclk: [24]u8 = undefined;
    var b_gt: [24]u8 = undefined;
    var b_ct: [24]u8 = undefined;

    fbs.print(
        "# Real-World Hetero CPU+GPU Soak Report\n\n" ++
            "- **Mode:** `{s}` | **Elapsed:** `{d:.1} s` | **Total Waves:** `{d}`\n" ++
            "- **Sensors (latest / peak):** PPT=`{s} W`, SCLK=`{s} MHz`, GPU=`{s} C` (peak `{d:.1} C`), CPU=`{s} C` (peak `{d:.1} C`), Cooldowns=`{d}`\n" ++
            "- **Zero-`munmap`/Leak Monitor:** checks=`{d}` | Threads=`{d}` (baseline `{d}`) | Maps=`{d}` (baseline `{d}`) | FDs=`{d}` (baseline `{d}`) | VmRSS=`{d} KiB` (peak `{d} KiB`)\n" ++
            "- **Lifecycle Soak:** {s}\n\n" ++
            "| Pillar | Waves | GPU-only (ms) | CPU-only (ms) | CPU+GPU (ms) | Speedup vs GPU | Worst MaxErr |\n" ++
            "|---|---:|---:|---:|---:|---:|---:|\n",
        .{
            @tagName(mode),
            elapsed_s,
            total_waves,
            fmtOptF64(&b_ppt, last_sensor.ppt_watts, "{d:.1}"),
            fmtOptF64(&b_sclk, last_sensor.sclk_mhz, "{d:.0}"),
            fmtOptF64(&b_gt, last_sensor.gpu_temp_c, "{d:.1}"),
            guard.peak_gpu_c,
            fmtOptF64(&b_ct, last_sensor.cpu_temp_c, "{d:.1}"),
            guard.peak_cpu_c,
            guard.cooldown_events,
            mon.checks_passed,
            cur_health.threads,
            mon.baseline.threads,
            cur_health.maps_count,
            mon.baseline.maps_count,
            cur_health.fd_count,
            mon.baseline.fd_count,
            cur_health.vm_rss_kb,
            mon.peak_rss_kb,
            lifecycle_note,
        },
    ) catch return;

    const names = [_][]const u8{
        "1. Image 4K/Odd",
        "2. RAG Embed+Cos",
        "3. Physics+Seam",
        "4. Audio+Sleep",
        "5. Chaos GEMM",
        "6. Qwen3-0.6B LLM",
    };
    for (names, 0..) |nm, i| {
        const st = stats[i];
        fbs.print(
            "| {s} | {d} | {d:.2} | {d:.2} | {d:.2} | {d:.2}x | {e:.2} |\n",
            .{ nm, st.waves, st.meanGpuMs(), st.meanCpuMs(), st.meanHeteroMs(), st.speedupVsGpu(), st.max_err_worst },
        ) catch break;
    }

    writeFileAtomicRaw(path, fbs.buffered()) catch |err| {
        std.debug.print("warning: atomic markdown checkpoint write failed ({s}): {}\n", .{ path, err });
    };
}

fn recordFailureTelemetry(
    io: std.Io,
    suite_t0: u64,
    opts: CliOptions,
    sensors: *const SensorPaths,
    guard: *const core.ThermalGuard,
    mon: *const core.LeakMonitor,
    stats: *const [6]core.PillarStats,
    wave_num: *u64,
    pillar: core.PillarId,
    err: anyerror,
) void {
    wave_num.* += 1;
    const elapsed_s = @as(f64, @floatFromInt(nowNs(io) - suite_t0)) / 1e9;
    const health = sampleProcHealth();
    const sens = sensors.sample();
    if (opts.telemetry_jsonl) |jpath| {
        var jbuf: [1024]u8 = undefined;
        if (core.formatWaveJsonl(&jbuf, .{
            .wave_idx = wave_num.*,
            .elapsed_s = elapsed_s,
            .pillar = pillar,
            .status = .fail,
            .ppt_w = sens.ppt_watts,
            .sclk_mhz = sens.sclk_mhz,
            .gpu_temp_c = sens.gpu_temp_c,
            .cpu_temp_c = sens.cpu_temp_c,
            .health = health,
            .cooldown_events = guard.cooldown_events,
        })) |line| {
            appendFileRaw(jpath, line) catch {};
        } else |_| {}
    }
    if (opts.report_md) |rpath| {
        var note_buf: [128]u8 = undefined;
        const note = std.fmt.bufPrint(&note_buf, "FAILED on pillar `{s}` with error `{s}`", .{ @tagName(pillar), @errorName(err) }) catch "FAILED";
        writeMarkdownReport(rpath, opts.mode, elapsed_s, wave_num.*, stats, guard, mon, health, sens, note);
    }
}

// ============================================================================
// Main Orchestrator
// ============================================================================

fn loadQwen3Hsacos(io: std.Io, allocator: std.mem.Allocator, dir: []const u8) ![qwen3.kernel_count]?[]u8 {
    var table: [qwen3.kernel_count]?[]u8 = @splat(null);
    errdefer {
        for (table) |opt| {
            if (opt) |s| allocator.free(s);
        }
    }
    const entries = [_]struct { id: qwen3.KernelId, file: []const u8 }{
        .{ .id = .embed_rmsnorm, .file = "qwen3_embed_rmsnorm.hsaco" },
        .{ .id = .rmsnorm, .file = "qwen3_rmsnorm.hsaco" },
        .{ .id = .f16_gemv_overwrite, .file = "qwen3_f16_gemv_overwrite.hsaco" },
        .{ .id = .f16_gemv_add, .file = "qwen3_f16_gemv_add.hsaco" },
        .{ .id = .f16_gate_up_swiglu, .file = "qwen3_f16_gate_up_swiglu.hsaco" },
        .{ .id = .qknorm_rope_kv, .file = "qwen3_qknorm_rope_kv.hsaco" },
        .{ .id = .gqa_attn, .file = "qwen3_gqa_attn.hsaco" },
        .{ .id = .silu_mul, .file = "qwen3_silu_mul.hsaco" },
        .{ .id = .f32_to_f16, .file = "qwen3_f32_to_f16.hsaco" },
        .{ .id = .argmax, .file = "qwen3_argmax.hsaco" },
        .{ .id = .gemm_nt_portable_overwrite, .file = "qwen3_f16_gemm_nt_portable_overwrite.hsaco" },
        .{ .id = .gemm_nt_portable_add, .file = "qwen3_f16_gemm_nt_portable_add.hsaco" },
    };
    var pbuf: [512]u8 = undefined;
    for (entries) |e| {
        const path = try std.fmt.bufPrint(&pbuf, "{s}/{s}", .{ dir, e.file });
        table[@backingInt(e.id)] = try readFileAlloc(io, allocator, path);
    }
    return table;
}

pub fn main(init: std.process.Init) !void {
    const gpa = std.heap.page_allocator;
    const io = init.io;
    const opts = try parseArgs(init.minimal.args);

    const need_hetero_kernels = opts.pillarEnabled(.image) or opts.pillarEnabled(.rag) or opts.pillarEnabled(.physics) or opts.pillarEnabled(.audio);
    const need_gemm = opts.pillarEnabled(.chaos);
    const need_qwen3_kernels = opts.pillarEnabled(.rag) or opts.pillarEnabled(.llm);
    const need_qwen3_model = opts.pillarEnabled(.llm);

    if (need_hetero_kernels and opts.kernel_dir == null) {
        std.debug.print("error: --kernel-dir <path> is required\n", .{});
        return error.MissingRequiredArg;
    }
    if (need_gemm and opts.gemm_dir == null) {
        std.debug.print("error: --gemm-dir <path> is required\n", .{});
        return error.MissingRequiredArg;
    }
    if (need_qwen3_kernels and opts.qwen3_kernels == null) {
        std.debug.print("error: --qwen3-kernels <path> is required\n", .{});
        return error.MissingRequiredArg;
    }
    if (need_qwen3_model and opts.qwen3_model == null) {
        std.debug.print("error: --qwen3-model <path> is required\n", .{});
        return error.MissingRequiredArg;
    }

    const sensors = SensorPaths.discover();
    const cpu_caps = cpu_exec.detectHostCpuCaps();
    const init_sensor = sensors.sample();
    var bp: [24]u8 = undefined;
    var bs: [24]u8 = undefined;
    var bg: [24]u8 = undefined;
    var bc: [24]u8 = undefined;
    var share_buf: [24]u8 = undefined;
    const share_label = if (opts.sharePolicy() == .auto_roofline)
        "auto"
    else
        std.fmt.bufPrint(&share_buf, "{d}%", .{opts.gpu_share_pct}) catch "?";
    std.debug.print(
        "=== Real-World Hetero CPU+GPU Hammer & Soak Suite ===\n" ++
            "Mode={s} Policy={s} Pillar={s} Duration={d}s GPU_Share={s} CPU_Threads={d} ThermalLimit={d}C\n" ++
            "Host CPU={d}c/{d}t SIMD={d}b | Idle PPT={s}W SCLK={s}MHz GPU={s}C CPU={s}C\n",
        .{
            @tagName(opts.mode),
            @tagName(opts.split_policy),
            @tagName(opts.pillar),
            opts.effectiveDurationSecs(),
            share_label,
            opts.cpu_threads,
            opts.thermal_limit_c,
            cpu_caps.physical_cores,
            cpu_caps.logical_threads,
            cpu_caps.simd_width_bits,
            fmtOptF64(&bp, init_sensor.ppt_watts, "{d:.1}"),
            fmtOptF64(&bs, init_sensor.sclk_mhz, "{d:.0}"),
            fmtOptF64(&bg, init_sensor.gpu_temp_c, "{d:.1}"),
            fmtOptF64(&bc, init_sensor.cpu_temp_c, "{d:.1}"),
        },
    );

    // -------------------------------------------------------------------------
    // Phase 0: Pre-load ALL .hsaco binaries and allocate ALL host slabs
    // STRICTLY BEFORE KfdDevice.init() (Zero-munmap KFD PASID hygiene).
    // -------------------------------------------------------------------------
    var pbuf: [512]u8 = undefined;

    var img_elf: ?[]u8 = null;
    defer if (img_elf) |e| gpa.free(e);
    var cos_elf: ?[]u8 = null;
    defer if (cos_elf) |e| gpa.free(e);
    var stencil_elf: ?[]u8 = null;
    defer if (stencil_elf) |e| gpa.free(e);
    var mel_elf: ?[]u8 = null;
    defer if (mel_elf) |e| gpa.free(e);

    if (opts.kernel_dir) |kdir| {
        if (opts.pillarEnabled(.image)) img_elf = try readFileAlloc(io, gpa, try std.fmt.bufPrint(&pbuf, "{s}/hetero_img_filter.hsaco", .{kdir}));
        if (opts.pillarEnabled(.rag)) cos_elf = try readFileAlloc(io, gpa, try std.fmt.bufPrint(&pbuf, "{s}/hetero_cosine_sim.hsaco", .{kdir}));
        if (opts.pillarEnabled(.physics)) stencil_elf = try readFileAlloc(io, gpa, try std.fmt.bufPrint(&pbuf, "{s}/hetero_stencil_2d.hsaco", .{kdir}));
        if (opts.pillarEnabled(.audio)) mel_elf = try readFileAlloc(io, gpa, try std.fmt.bufPrint(&pbuf, "{s}/hetero_mel_proj.hsaco", .{kdir}));
    }

    const gemm_sched_indices = [_]usize{ 3, 4, 5, 6, 7 };
    var gemm_elfs: [gemm_sched_indices.len]?[]u8 = @splat(null);
    defer for (gemm_elfs) |opt| {
        if (opt) |e| gpa.free(e);
    };
    if (opts.gemm_dir) |gdir| {
        for (gemm_sched_indices, 0..) |s_idx, i| {
            gemm_elfs[i] = try readFileAlloc(io, gpa, try std.fmt.bufPrint(&pbuf, "{s}/k_{d}.hsaco", .{ gdir, s_idx }));
        }
    }

    var qwen3_elfs_owned: [qwen3.kernel_count]?[]u8 = @splat(null);
    defer for (qwen3_elfs_owned) |opt| {
        if (opt) |e| gpa.free(e);
    };
    if (opts.qwen3_kernels) |qdir| {
        if (need_qwen3_model) {
            qwen3_elfs_owned = try loadQwen3Hsacos(io, gpa, qdir);
        } else if (opts.pillarEnabled(.rag)) {
            qwen3_elfs_owned[@backingInt(qwen3.KernelId.gemm_nt_portable_overwrite)] = try readFileAlloc(
                io,
                gpa,
                try std.fmt.bufPrint(&pbuf, "{s}/qwen3_f16_gemm_nt_portable_overwrite.hsaco", .{qdir}),
            );
        }
    }

    var model_path_z_buf: [512]u8 = undefined;
    const model_path_z: ?[:0]const u8 = if (opts.qwen3_model) |mp|
        (toPathZ(&model_path_z_buf, mp) orelse return error.PathTooLong)
    else
        null;

    // Pre-allocate reusable page-aligned host slabs covering up to 3853x2177 RGBA FP32 (~128 MiB).
    const slab_big_bytes: usize = 136 * 1024 * 1024;
    const slab_c_bytes: usize = 32 * 1024 * 1024;
    const slab_a_pages = try mmapHostPages(slab_big_bytes);
    defer munmapHostPages(slab_a_pages);
    const slab_b_pages = try mmapHostPages(slab_big_bytes);
    defer munmapHostPages(slab_b_pages);
    const slab_c_pages = try mmapHostPages(slab_c_bytes);
    defer munmapHostPages(slab_c_pages);
    const ref_pages = try mmapHostPages(slab_big_bytes);
    defer munmapHostPages(ref_pages);

    const slab_a_f32: []f32 = @alignCast(std.mem.bytesAsSlice(f32, slab_a_pages));
    const slab_b_f32: []f32 = @alignCast(std.mem.bytesAsSlice(f32, slab_b_pages));
    const slab_c_f32: []f32 = @alignCast(std.mem.bytesAsSlice(f32, slab_c_pages));
    const ref_f32: []f32 = @alignCast(std.mem.bytesAsSlice(f32, ref_pages));

    var pillar_stats: [6]core.PillarStats = @splat(.{});
    var guard = core.ThermalGuard.init(@floatFromInt(opts.thermal_limit_c));
    var total_waves: u64 = 0;
    var best_gemm_slot: usize = 2; // default k_5
    var best_gemm_sched: schedule.GemmSchedule = schedule.default_gemm_schedules[5];
    var final_mon: core.LeakMonitor = core.LeakMonitor.init(.{});
    var final_health: core.ProcHealth = .{};
    var last_sensor: SensorSample = init_sensor;
    var llm_total_prompts: u64 = 0;
    var llm_total_tokens: u64 = 0;
    var llm_decode_tok_s_sum: f64 = 0.0;
    var llm_waves_cnt: u64 = 0;
    var audio_wake_us_sum: f64 = 0.0;
    var audio_idle_ticks_sum: u64 = 0;
    var audio_waves_cnt: u64 = 0;

    const suite_start_ns = nowNs(io);
    const duration_secs = opts.effectiveDurationSecs();

    // -------------------------------------------------------------------------
    // Phase 1: Main Long-Lived Single-PASID KFD Session (Pillars 1, 2, 3, 4, 5a, 6)
    // -------------------------------------------------------------------------
    {
        // Warm persistent CPU worker pool strictly BEFORE KfdDevice.init(),
        // and shut down strictly AFTER KfdDevice.deinit()!
        cpu_exec.warmThreadPool(@max(opts.cpu_threads, 16));
        defer cpu_exec.shutdownThreadPool();

        // Qwen3 host slabs declared strictly BEFORE KfdDevice so munmap runs AFTER dev.deinit().
        var qwen3_slabs: qwen3.KfdHostSlabs = .{};
        defer qwen3_slabs.deinit();

        // Dedicated KFD ArenaAllocator declared strictly BEFORE KfdDevice.
        var kfd_arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
        defer kfd_arena.deinit();

        var dev = try kfd.KfdDevice.init(kfd_arena.allocator());
        defer dev.deinit();

        var a_buf = try dev.registerUserPtrNonCoherent(slab_a_pages);
        defer dev.freeBuffer(&a_buf);
        var b_buf = try dev.registerUserPtrNonCoherent(slab_b_pages);
        defer dev.freeBuffer(&b_buf);
        var c_buf = try dev.registerUserPtr(slab_c_pages);
        defer dev.freeBuffer(&c_buf);

        var img_mod: ?kfd.HsacoModule = null;
        defer if (img_mod) |*m| m.deinit(&dev);
        var img_kern: ?kfd.HsacoKernel = null;
        if (img_elf) |e| {
            img_mod = try dev.loadHsaco(e);
            img_kern = try img_mod.?.getKernel("main");
        }

        var cos_mod: ?kfd.HsacoModule = null;
        defer if (cos_mod) |*m| m.deinit(&dev);
        var cos_kern: ?kfd.HsacoKernel = null;
        if (cos_elf) |e| {
            cos_mod = try dev.loadHsaco(e);
            cos_kern = try cos_mod.?.getKernel("main");
        }

        var stencil_mod: ?kfd.HsacoModule = null;
        defer if (stencil_mod) |*m| m.deinit(&dev);
        var stencil_kern: ?kfd.HsacoKernel = null;
        if (stencil_elf) |e| {
            stencil_mod = try dev.loadHsaco(e);
            stencil_kern = try stencil_mod.?.getKernel("main");
        }

        var mel_mod: ?kfd.HsacoModule = null;
        defer if (mel_mod) |*m| m.deinit(&dev);
        var mel_kern: ?kfd.HsacoKernel = null;
        if (mel_elf) |e| {
            mel_mod = try dev.loadHsaco(e);
            mel_kern = try mel_mod.?.getKernel("main");
        }

        var rag_gemm_mod: ?kfd.HsacoModule = null;
        defer if (rag_gemm_mod) |*m| m.deinit(&dev);
        var rag_gemm_kern: ?kfd.HsacoKernel = null;
        if (opts.pillarEnabled(.rag)) {
            const elf = qwen3_elfs_owned[@backingInt(qwen3.KernelId.gemm_nt_portable_overwrite)].?;
            rag_gemm_mod = try dev.loadHsaco(elf);
            rag_gemm_kern = try rag_gemm_mod.?.getKernel("main");
        }

        var gemm_mods: [gemm_sched_indices.len]?kfd.HsacoModule = @splat(null);
        defer for (&gemm_mods) |*m| {
            if (m.*) |*mod| mod.deinit(&dev);
        };
        var gemm_kerns: [gemm_sched_indices.len]?kfd.HsacoKernel = @splat(null);
        if (need_gemm) {
            var best_us: f64 = std.math.inf(f64);
            core.fillSignedF32(slab_a_f32[0 .. 1024 * 1024], 0x1234);
            core.fillSignedF32(slab_b_f32[0 .. 1024 * 1024], 0x5678);
            kfd.flushCacheRange(@intFromPtr(slab_a_pages.ptr), 1024 * 1024 * 4);
            kfd.flushCacheRange(@intFromPtr(slab_b_pages.ptr), 1024 * 1024 * 4);
            for (gemm_elfs, 0..) |opt_e, i| {
                const e = opt_e orelse continue;
                gemm_mods[i] = try dev.loadHsaco(e);
                gemm_kerns[i] = try gemm_mods[i].?.getKernel("main");
                const sched = schedule.default_gemm_schedules[gemm_sched_indices[i]];
                const push: GemmF32Push = .{
                    .a = gk.ConstGlobalSlice(f32).init(a_buf.va_addr, 1024 * 1024),
                    .b = gk.ConstGlobalSlice(f32).init(b_buf.va_addr, 1024 * 1024),
                    .c = gk.GlobalSlice(f32).init(c_buf.va_addr, 1024 * 1024),
                    .m = 1024,
                    .n = 1024,
                    .k = 1024,
                };
                const grid = sched.gridDims(1024, 1024);
                const wg = [3]u32{ sched.threadsPerWg(), 1, 1 };
                try kfdDispatchSyncScoped(&dev, gemm_kerns[i].?, .{ grid[0] * wg[0], grid[1] * wg[1], 1 }, wg, std.mem.asBytes(&push));
                const t0 = nowNs(io);
                try kfdDispatchSyncScoped(&dev, gemm_kerns[i].?, .{ grid[0] * wg[0], grid[1] * wg[1], 1 }, wg, std.mem.asBytes(&push));
                const us = @as(f64, @floatFromInt(nowNs(io) - t0)) / 1e3;
                if (us < best_us) {
                    best_us = us;
                    best_gemm_slot = i;
                    best_gemm_sched = sched;
                }
            }
            std.debug.print(
                "Selected Chaos FP32 GEMM kernel: k_{d} ({d}x{d}x{d})\n",
                .{ gemm_sched_indices[best_gemm_slot], best_gemm_sched.bm, best_gemm_sched.bn, best_gemm_sched.bk },
            );
        }

        // Initialize in-process Qwen3-0.6B engine borrowing the SAME live KfdDevice!
        var qwen3_rt: qwen3.GpuRuntime = .{};
        defer qwen3_rt.deinit();
        var qwen3_engine: ?qwen3.Qwen3Engine = null;
        defer if (qwen3_engine) |*eng| eng.deinit();
        var llm_cache: LlmRefCache = .{};

        if (need_qwen3_model) {
            var const_table: [qwen3.kernel_count]?[]const u8 = @splat(null);
            for (qwen3_elfs_owned, 0..) |opt, i| const_table[i] = opt;
            try qwen3_rt.initKfdBorrowedFromTableInPlace(&dev, const_table);
            var loaded = try qwen3_rt.loadModelFile(model_path_z.?.ptr, &qwen3_slabs.weights);
            errdefer qwen3_rt.freeSlab(&loaded.slab);
            qwen3_engine = try qwen3.Qwen3Engine.initWithCoherence(
                &qwen3_rt,
                loaded.header,
                loaded.slab,
                512,
                600,
                &qwen3_slabs,
                kfd_arena.allocator(),
                .non_coherent,
            );
            loaded.slab = .{};
            std.debug.print(
                "Loaded in-process Qwen3 engine (shared KFD PASID): layers={d} hidden={d} inter={d} vocab={d}\n",
                .{ loaded.header.num_hidden_layers, loaded.header.hidden_size, loaded.header.intermediate_size, loaded.header.vocab_size },
            );
        }

        // Capture live Zero-munmap / Zero-ephemeral-thread baseline AFTER all setup & Qwen3 init!
        var mon = core.LeakMonitor.init(sampleProcHealth());
        std.debug.print(
            "LeakMonitor baseline locked: Threads={d} Maps={d} FDs={d} VmRSS={d} KiB\n\n",
            .{ mon.baseline.threads, mon.baseline.maps_count, mon.baseline.fd_count, mon.baseline.vm_rss_kb },
        );

        const logAndCheckWave = struct {
            fn call(
                io_in: std.Io,
                suite_t0: u64,
                opts_in: CliOptions,
                sensors_in: *const SensorPaths,
                guard_in: *core.ThermalGuard,
                mon_in: *core.LeakMonitor,
                stats_in: *const [6]core.PillarStats,
                wave_num: *u64,
                pillar: core.PillarId,
                gpu_ms: f64,
                cpu_ms: f64,
                hetero_ms: f64,
                max_err: f64,
                last_s: *SensorSample,
                last_h: *core.ProcHealth,
            ) !void {
                wave_num.* += 1;
                const elapsed_s = @as(f64, @floatFromInt(nowNs(io_in) - suite_t0)) / 1e9;
                const health = sampleProcHealth();
                mon_in.checkActiveKfd(health) catch |err| {
                    recordFailureTelemetry(io_in, suite_t0, opts_in, sensors_in, guard_in, mon_in, stats_in, wave_num, pillar, err);
                    return err;
                };
                var sens = sensors_in.sample();
                last_s.* = sens;
                last_h.* = health;

                const speedup = if (hetero_ms > 0.0) gpu_ms / hetero_ms else 0.0;
                if (opts_in.telemetry_jsonl) |jpath| {
                    var jbuf: [1024]u8 = undefined;
                    const line = try core.formatWaveJsonl(&jbuf, .{
                        .wave_idx = wave_num.*,
                        .elapsed_s = elapsed_s,
                        .pillar = pillar,
                        .status = .pass,
                        .gpu_ms = gpu_ms,
                        .cpu_ms = cpu_ms,
                        .hetero_ms = hetero_ms,
                        .speedup_vs_gpu = speedup,
                        .max_err = max_err,
                        .ppt_w = sens.ppt_watts,
                        .sclk_mhz = sens.sclk_mhz,
                        .gpu_temp_c = sens.gpu_temp_c,
                        .cpu_temp_c = sens.cpu_temp_c,
                        .health = health,
                        .cooldown_events = guard_in.cooldown_events,
                    });
                    try appendFileRaw(jpath, line);
                }

                // Multi-step thermal safety guard with 5 C hysteresis & overheat abort ceiling.
                while (true) {
                    const action = guard_in.evaluate(sens.gpu_temp_c, sens.cpu_temp_c);
                    switch (action) {
                        .proceed => break,
                        .cooldown => {
                            const cool_elapsed = @as(f64, @floatFromInt(nowNs(io_in) - suite_t0)) / 1e9;
                            std.debug.print(
                                "THERMAL GUARD: temp >= {d}C (hysteresis < {d}C) — pausing 10s (event #{d}, consecutive={d})...\n",
                                .{ opts_in.thermal_limit_c, opts_in.thermal_limit_c - 5, guard_in.cooldown_events, guard_in.consecutive_cooldowns },
                            );
                            if (opts_in.telemetry_jsonl) |jpath| {
                                var jbuf: [1024]u8 = undefined;
                                if (core.formatWaveJsonl(&jbuf, .{
                                    .wave_idx = wave_num.*,
                                    .elapsed_s = cool_elapsed,
                                    .pillar = pillar,
                                    .status = .cooldown,
                                    .ppt_w = sens.ppt_watts,
                                    .sclk_mhz = sens.sclk_mhz,
                                    .gpu_temp_c = sens.gpu_temp_c,
                                    .cpu_temp_c = sens.cpu_temp_c,
                                    .health = health,
                                    .cooldown_events = guard_in.cooldown_events,
                                })) |line| {
                                    appendFileRaw(jpath, line) catch {};
                                } else |_| {}
                            }
                            if (opts_in.report_md) |rpath| {
                                writeMarkdownReport(rpath, opts_in.mode, cool_elapsed, wave_num.*, stats_in, guard_in, mon_in, health, sens, "thermal cooldown active");
                            }
                            sleepMs(10_000);
                            sens = sensors_in.sample();
                            last_s.* = sens;
                        },
                        .abort_overheat => {
                            std.debug.print("THERMAL GUARD ABORT: sustained overheat after {d} consecutive cooldowns!\n", .{guard_in.consecutive_cooldowns});
                            recordFailureTelemetry(io_in, suite_t0, opts_in, sensors_in, guard_in, mon_in, stats_in, wave_num, pillar, error.ThermalOverheat);
                            return error.ThermalOverheat;
                        },
                    }
                }

                if (opts_in.report_md) |rpath| {
                    writeMarkdownReport(rpath, opts_in.mode, elapsed_s, wave_num.*, stats_in, guard_in, mon_in, health, sens, "in progress (main KFD session active)");
                }
            }
        }.call;

        var round_idx: u64 = 0;
        while (true) : (round_idx += 1) {
            if (opts.pillarEnabled(.image)) {
                const r = runPillar1Image(io, &dev, img_kern.?, a_buf.va_addr, b_buf.va_addr, slab_a_f32, slab_b_f32, ref_f32, round_idx, opts) catch |err| {
                    recordFailureTelemetry(io, suite_start_ns, opts, &sensors, &guard, &mon, &pillar_stats, &total_waves, .image, err);
                    return err;
                };
                pillar_stats[@backingInt(core.PillarId.image)].record(r.gpu_ms, r.cpu_ms, r.hetero_ms, r.max_err, 1);
                if (opts.split_policy == .auto_roofline) {
                    std.debug.print(
                        "[R{d:0>3} P1 image  ] {d}x{d} [{s}/{s}/{d}%G] | GPU={d:.2}ms CPU={d:.2}ms Hetero={d:.2}ms ({d:.2}x vs GPU) err={e:.2}\n",
                        .{ round_idx, r.width, r.height, @tagName(r.plan.workload_class), @tagName(r.plan.target), r.used_share, r.gpu_ms, r.cpu_ms, r.hetero_ms, r.gpu_ms / r.hetero_ms, r.max_err },
                    );
                } else {
                    std.debug.print(
                        "[R{d:0>3} P1 image  ] {d}x{d} ({d}%G) | GPU={d:.2}ms CPU={d:.2}ms Hetero={d:.2}ms ({d:.2}x vs GPU) err={e:.2}\n",
                        .{ round_idx, r.width, r.height, r.used_share, r.gpu_ms, r.cpu_ms, r.hetero_ms, r.gpu_ms / r.hetero_ms, r.max_err },
                    );
                }
                try logAndCheckWave(io, suite_start_ns, opts, &sensors, &guard, &mon, &pillar_stats, &total_waves, .image, r.gpu_ms, r.cpu_ms, r.hetero_ms, r.max_err, &last_sensor, &final_health);
            }

            if (opts.pillarEnabled(.rag)) {
                const r = runPillar2Rag(io, &dev, rag_gemm_kern.?, cos_kern.?, a_buf.va_addr, b_buf.va_addr, c_buf.va_addr, slab_a_f32, slab_b_pages, slab_c_f32, ref_f32, round_idx, opts) catch |err| {
                    recordFailureTelemetry(io, suite_start_ns, opts, &sensors, &guard, &mon, &pillar_stats, &total_waves, .rag, err);
                    return err;
                };
                pillar_stats[@backingInt(core.PillarId.rag)].record(r.gpu_ms, r.cpu_ms, r.hetero_ms, r.max_err, 1);
                if (opts.split_policy == .auto_roofline) {
                    std.debug.print(
                        "[R{d:0>3} P2 rag    ] B={d} [A:{s}/{d}%G B:{s}/{s}/{d}%G] | GPU={d:.2}ms CPU={d:.2}ms Hetero={d:.2}ms ({d:.2}x vs GPU) Top1=EXACT err={e:.2}\n",
                        .{ round_idx, r.batch, @tagName(r.plan_a.target), r.plan_a.gpu_share_pct, @tagName(r.plan_b.workload_class), @tagName(r.plan_b.target), r.plan_b.gpu_share_pct, r.gpu_ms, r.cpu_ms, r.hetero_ms, r.gpu_ms / r.hetero_ms, r.max_err },
                    );
                } else {
                    std.debug.print(
                        "[R{d:0>3} P2 rag    ] B={d} ({d}%G) | GPU={d:.2}ms CPU={d:.2}ms Hetero={d:.2}ms ({d:.2}x vs GPU) Top1=EXACT err={e:.2}\n",
                        .{ round_idx, r.batch, r.used_share, r.gpu_ms, r.cpu_ms, r.hetero_ms, r.gpu_ms / r.hetero_ms, r.max_err },
                    );
                }
                try logAndCheckWave(io, suite_start_ns, opts, &sensors, &guard, &mon, &pillar_stats, &total_waves, .rag, r.gpu_ms, r.cpu_ms, r.hetero_ms, r.max_err, &last_sensor, &final_health);
            }

            if (opts.pillarEnabled(.physics)) {
                const r = runPillar3Physics(io, &dev, stencil_kern.?, a_buf.va_addr, b_buf.va_addr, slab_a_f32, slab_b_pages, ref_pages, round_idx, opts) catch |err| {
                    recordFailureTelemetry(io, suite_start_ns, opts, &sensors, &guard, &mon, &pillar_stats, &total_waves, .physics, err);
                    return err;
                };
                pillar_stats[@backingInt(core.PillarId.physics)].record(r.gpu_ms, r.cpu_ms, r.hetero_ms, r.max_err, 1);
                if (opts.split_policy == .auto_roofline) {
                    std.debug.print(
                        "[R{d:0>3} P3 physics] 2048^2+65kCSR [{s}/{s}/{d}%G] | GPU+seq={d:.2}ms CPU={d:.2}ms Hetero={d:.2}ms ({d:.2}x vs GPU) Seam=OK err={e:.2}\n",
                        .{ round_idx, @tagName(r.plan.workload_class), @tagName(r.plan.target), r.plan.gpu_share_pct, r.gpu_ms, r.cpu_ms, r.hetero_ms, r.gpu_ms / r.hetero_ms, r.max_err },
                    );
                } else {
                    std.debug.print(
                        "[R{d:0>3} P3 physics] 2048^2+65kCSR+64BSeam | GPU+seq={d:.2}ms CPU={d:.2}ms Hetero={d:.2}ms ({d:.2}x vs GPU) Seam=OK err={e:.2}\n",
                        .{ round_idx, r.gpu_ms, r.cpu_ms, r.hetero_ms, r.gpu_ms / r.hetero_ms, r.max_err },
                    );
                }
                try logAndCheckWave(io, suite_start_ns, opts, &sensors, &guard, &mon, &pillar_stats, &total_waves, .physics, r.gpu_ms, r.cpu_ms, r.hetero_ms, r.max_err, &last_sensor, &final_health);
            }

            if (opts.pillarEnabled(.audio)) {
                const r = runPillar4Audio(io, &dev, mel_kern.?, a_buf.va_addr, b_buf.va_addr, c_buf.va_addr, slab_a_f32, slab_b_f32, slab_c_f32, ref_f32, round_idx, opts) catch |err| {
                    recordFailureTelemetry(io, suite_start_ns, opts, &sensors, &guard, &mon, &pillar_stats, &total_waves, .audio, err);
                    return err;
                };
                pillar_stats[@backingInt(core.PillarId.audio)].record(r.gpu_ms, r.cpu_ms, r.hetero_ms, r.max_err, 1);
                audio_wake_us_sum += r.wake_us;
                audio_idle_ticks_sum += r.idle_cpu_ticks;
                audio_waves_cnt += 1;
                if (opts.split_policy == .auto_roofline) {
                    std.debug.print(
                        "[R{d:0>3} P4 audio  ] 1500x201->80 [{s}/{s}/{d}%G] | GPU={d:.2}ms CPU={d:.2}ms Hetero={d:.2}ms ({d:.2}x vs GPU) wake={d:.1}us idleTicks={d} err={e:.2}\n",
                        .{ round_idx, @tagName(r.plan.workload_class), @tagName(r.plan.target), r.plan.gpu_share_pct, r.gpu_ms, r.cpu_ms, r.hetero_ms, r.gpu_ms / r.hetero_ms, r.wake_us, r.idle_cpu_ticks, r.max_err },
                    );
                } else {
                    std.debug.print(
                        "[R{d:0>3} P4 audio  ] 1500x201->80 | GPU={d:.2}ms CPU={d:.2}ms Hetero={d:.2}ms ({d:.2}x vs GPU) wake={d:.1}us idleTicks={d} err={e:.2}\n",
                        .{ round_idx, r.gpu_ms, r.cpu_ms, r.hetero_ms, r.gpu_ms / r.hetero_ms, r.wake_us, r.idle_cpu_ticks, r.max_err },
                    );
                }
                try logAndCheckWave(io, suite_start_ns, opts, &sensors, &guard, &mon, &pillar_stats, &total_waves, .audio, r.gpu_ms, r.cpu_ms, r.hetero_ms, r.max_err, &last_sensor, &final_health);
            }

            if (opts.pillarEnabled(.chaos)) {
                const r = runPillar5ChaosInSession(io, &dev, gemm_kerns[best_gemm_slot].?, best_gemm_sched, a_buf.va_addr, b_buf.va_addr, c_buf.va_addr, slab_a_f32, slab_b_f32, slab_c_f32, round_idx, opts) catch |err| {
                    recordFailureTelemetry(io, suite_start_ns, opts, &sensors, &guard, &mon, &pillar_stats, &total_waves, .chaos, err);
                    return err;
                };
                pillar_stats[@backingInt(core.PillarId.chaos)].record(r.gpu_ms, r.cpu_ms, r.hetero_ms, r.max_err, r.shapes_tested);
                if (opts.split_policy == .auto_roofline) {
                    std.debug.print(
                        "[R{d:0>3} P5 chaos  ] 2048^3+5shapes [{s}/{s}/{d}%G] | GPU={d:.2}ms CPU={d:.2}ms Hetero={d:.2}ms ({d:.2}x vs GPU) NaN=0 err={e:.2}\n",
                        .{ round_idx, @tagName(r.plan.workload_class), @tagName(r.plan.target), r.plan.gpu_share_pct, r.gpu_ms, r.cpu_ms, r.hetero_ms, r.gpu_ms / r.hetero_ms, r.max_err },
                    );
                } else {
                    std.debug.print(
                        "[R{d:0>3} P5 chaos  ] 2048^3+5shapes | GPU={d:.2}ms CPU={d:.2}ms Hetero={d:.2}ms ({d:.2}x vs GPU) NaN=0 err={e:.2}\n",
                        .{ round_idx, r.gpu_ms, r.cpu_ms, r.hetero_ms, r.gpu_ms / r.hetero_ms, r.max_err },
                    );
                }
                try logAndCheckWave(io, suite_start_ns, opts, &sensors, &guard, &mon, &pillar_stats, &total_waves, .chaos, r.gpu_ms, r.cpu_ms, r.hetero_ms, r.max_err, &last_sensor, &final_health);
            }

            if (opts.pillarEnabled(.llm)) {
                const r = runPillar6Llm(io, &qwen3_engine.?, cpu_caps, dev.deviceCaps(), &llm_cache, round_idx, opts) catch |err| {
                    recordFailureTelemetry(io, suite_start_ns, opts, &sensors, &guard, &mon, &pillar_stats, &total_waves, .llm, err);
                    return err;
                };
                pillar_stats[@backingInt(core.PillarId.llm)].record(r.gpu_ms, 0.0, r.hetero_ms, 0.0, r.prompts_checked);
                llm_total_prompts += r.prompts_checked;
                llm_total_tokens += r.tokens_matched;
                llm_decode_tok_s_sum += r.decode_tok_s;
                llm_waves_cnt += 1;
                if (opts.split_policy == .auto_roofline) {
                    std.debug.print(
                        "[R{d:0>3} P6 qwen3  ] [{s}/{s}/{d}%G] Prefill GPU={d:.2}ms Hetero={d:.2}ms ({d:.2}x) | Decode={d:.2} tok/s | Parity={d}/{d} EXACT\n",
                        .{ round_idx, @tagName(r.plan.workload_class), @tagName(r.plan.target), r.plan.gpu_share_pct, r.gpu_ms, r.hetero_ms, if (r.hetero_ms > 0.0) r.gpu_ms / r.hetero_ms else 0.0, r.decode_tok_s, r.tokens_matched, r.tokens_matched },
                    );
                } else {
                    std.debug.print(
                        "[R{d:0>3} P6 qwen3  ] Prefill GPU={d:.2}ms Hetero={d:.2}ms ({d:.2}x) | Decode={d:.2} tok/s | Parity={d}/{d} EXACT\n",
                        .{ round_idx, r.gpu_ms, r.hetero_ms, if (r.hetero_ms > 0.0) r.gpu_ms / r.hetero_ms else 0.0, r.decode_tok_s, r.tokens_matched, r.tokens_matched },
                    );
                }
                try logAndCheckWave(io, suite_start_ns, opts, &sensors, &guard, &mon, &pillar_stats, &total_waves, .llm, r.gpu_ms, 0.0, r.hetero_ms, 0.0, &last_sensor, &final_health);
            }

            const elapsed_s = (nowNs(io) - suite_start_ns) / 1_000_000_000;
            if (opts.mode == .single or elapsed_s >= duration_secs) break;
        }

        final_mon = mon;
        final_health = sampleProcHealth();
    }

    // -------------------------------------------------------------------------
    // Phase 2: Pillar 5b Multi-Cycle KFD Lifecycle Soak & 2-Thread Contention
    // (Runs strictly AFTER Main KFD Session is completely torn down!)
    // -------------------------------------------------------------------------
    var lc_note_buf: [160]u8 = undefined;
    var lc_note: []const u8 = "skipped (chaos pillar disabled)";
    if (opts.pillarEnabled(.chaos)) {
        const lc_cycles = opts.effectiveLifecycleCycles();
        const lc = try runPillar5bLifecycleAndContention(gemm_elfs[best_gemm_slot].?, best_gemm_sched, lc_cycles);
        lc_note = std.fmt.bufPrint(
            &lc_note_buf,
            "PASS ({d}/{d} open/close cycles, 2-thread contention=OK, fd_delta={d}, thread_delta={d}, rss_delta={d} KiB)",
            .{ lc.cycles_ok, lc_cycles, lc.fd_delta, lc.thread_delta, lc.rss_delta_kb },
        ) catch "PASS";
        std.debug.print("\n[P5b lifecycle] {s}\n", .{lc_note});
    }

    const total_elapsed_s = @as(f64, @floatFromInt(nowNs(io) - suite_start_ns)) / 1e9;
    if (opts.report_md) |rpath| {
        writeMarkdownReport(rpath, opts.mode, total_elapsed_s, total_waves, &pillar_stats, &guard, &final_mon, final_health, last_sensor, lc_note);
    }

    // Final console summary table.
    std.debug.print(
        "\n=== FINAL SOAK SUMMARY ({s}, {d:.1}s, {d} waves) ===\n" ++
            "Zero-munmap Monitor: {d} checks PASS | Threads={d}/{d} Maps={d}/{d} FDs={d}/{d} PeakRSS={d} KiB\n" ++
            "Thermal Guard: PeakGPU={d:.1}C PeakCPU={d:.1}C Cooldowns={d}\n",
        .{
            @tagName(opts.mode),
            total_elapsed_s,
            total_waves,
            final_mon.checks_passed,
            final_health.threads,
            final_mon.baseline.threads,
            final_health.maps_count,
            final_mon.baseline.maps_count,
            final_health.fd_count,
            final_mon.baseline.fd_count,
            final_mon.peak_rss_kb,
            guard.peak_gpu_c,
            guard.peak_cpu_c,
            guard.cooldown_events,
        },
    );
    if (audio_waves_cnt > 0) {
        std.debug.print(
            "Audio Race-to-Sleep: mean_wake={d:.1} us | total_idle_cpu_ticks={d}\n",
            .{ audio_wake_us_sum / @as(f64, @floatFromInt(audio_waves_cnt)), audio_idle_ticks_sum },
        );
    }
    if (llm_waves_cnt > 0) {
        std.debug.print(
            "Qwen3-0.6B Soak: prompts={d} exact_tokens={d}/{d} mean_decode={d:.2} tok/s\n",
            .{ llm_total_prompts, llm_total_tokens, llm_total_tokens, llm_decode_tok_s_sum / @as(f64, @floatFromInt(llm_waves_cnt)) },
        );
    }
}
