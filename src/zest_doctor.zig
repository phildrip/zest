//! `zest doctor` — Toolchain, Native Async I/O, Cache, Workspace, and GPU Health Check.
//!
//! Architecture:
//! - Zero external dependencies; uses Zig 0.17 `std.Io`, `std.process`, `std.zig.Tokenizer`,
//!   and `std.json.Stringify`.
//! - Pure, injectable helpers (`parseKernelVersion`, `isIoUringRecommended`,
//!   `detectBuildZigZest`, `parseArgs`, `renderTextReport`, `renderJsonReport`) are
//!   decoupled from live OS probes so unit tests run deterministically in milliseconds.
//! - Bounded directory scans (`max_entries = 2000`, `max_depth = 3`, `follow_symlinks = false`)
//!   guarantee `zest doctor` completes in < 50 ms even on huge global caches.

const std = @import("std");
const builtin = @import("builtin");
const Io = std.Io;
const mem = std.mem;
const process = std.process;
const Allocator = mem.Allocator;

const usage_doctor =
    \\Usage: zest doctor [options]
    \\
    \\  Run health checks on the Zest toolchain, native async I/O backend,
    \\  global cache, current workspace, and GPU compute availability.
    \\
    \\Options:
    \\  --json           Emit machine-readable JSON report to stdout
    \\  -h, --help       Print this help and exit
    \\
;

/// Default traversal limits so `zest doctor` stays fast on large caches.
pub const default_scan_limits: ScanLimits = .{
    .max_entries = 2000,
    .max_depth = 3,
};

/// Bounds for directory traversal (`scanDirBounded`) to prevent pathological
/// caches or deep trees from slowing down `zest doctor`.
pub const ScanLimits = struct {
    max_entries: usize = 2000,
    max_depth: u8 = 3,
};

/// Parsed CLI options for `zest doctor`.
pub const CliAction = union(enum) {
    help,
    run: Options,
    invalid_flag: []const u8,
};

/// Output mode flags parsed from `zest doctor` command-line arguments.
pub const Options = struct {
    json: bool = false,
};

/// Parses `zest doctor` CLI arguments without side effects.
pub fn parseArgs(args: []const []const u8) CliAction {
    var opts: Options = .{};
    for (args) |arg| {
        if (mem.eql(u8, arg, "-h") or mem.eql(u8, arg, "--help")) {
            return .help;
        } else if (mem.eql(u8, arg, "--json")) {
            opts.json = true;
        } else {
            return .{ .invalid_flag = arg };
        }
    }
    return .{ .run = opts };
}

/// Severity/status marker for each health check section.
pub const Status = enum {
    ok,
    warn,
    info,
    fail,

    pub fn tag(self: Status) []const u8 {
        return switch (self) {
            .ok => "[ok]",
            .warn => "[warn]",
            .info => "[info]",
            .fail => "[fail]",
        };
    }

    pub fn jsonName(self: Status) []const u8 {
        return switch (self) {
            .ok => "ok",
            .warn => "warn",
            .info => "info",
            .fail => "fail",
        };
    }
};

/// Parsed Linux kernel semantic version `(major, minor, patch)`.
pub const KernelVer = struct {
    major: u32,
    minor: u32,
    patch: u32,
};

/// Parses a kernel release string such as `"7.0.0-48-generic"`, `"5.19.0"`, or `"6.1"`.
/// Rejects empty strings, non-numeric prefixes, and integer overflow.
pub fn parseKernelVersion(raw: []const u8) ?KernelVer {
    const trimmed = mem.trim(u8, raw, " \t\r\n");
    if (trimmed.len == 0) return null;

    var parts: [3]u32 = .{ 0, 0, 0 };
    var count: usize = 0;
    var i: usize = 0;

    while (count < 3 and i < trimmed.len) {
        const start = i;
        while (i < trimmed.len and trimmed[i] >= '0' and trimmed[i] <= '9') : (i += 1) {}
        if (i == start) return null;

        parts[count] = std.fmt.parseInt(u32, trimmed[start..i], 10) catch return null;
        count += 1;

        if (i < trimmed.len and trimmed[i] == '.') {
            i += 1;
            // Trailing dot with no digits (e.g. "5.") is invalid.
            if (i >= trimmed.len or trimmed[i] < '0' or trimmed[i] > '9') return null;
        } else {
            break;
        }
    }

    if (count < 2) return null;
    return .{
        .major = parts[0],
        .minor = parts[1],
        .patch = parts[2],
    };
}

/// Returns `true` when the Linux kernel version is 5.19 or newer, which provides
/// mature `io_uring` support for Zest's native async I/O backend.
pub fn isIoUringRecommended(ver: KernelVer) bool {
    return ver.major > 5 or (ver.major == 5 and ver.minor >= 19);
}

/// Scans a NUL-terminated `build.zig` source buffer using `std.zig.Tokenizer`
/// to detect `.zest = true`.
/// Why: using the Zig tokenizer ignores comments and string literals while
/// handling arbitrary whitespace or newlines around `=`.
pub fn detectBuildZigZest(src_z: [:0]const u8) bool {
    var tok = std.zig.Tokenizer.init(src_z);
    var stage: u8 = 0; // 0: start, 1: '.', 2: 'zest', 3: '='
    while (true) {
        const t = tok.next();
        if (t.tag == .eof) break;
        switch (stage) {
            0 => if (t.tag == .period) {
                stage = 1;
            },
            1 => {
                if (t.tag == .identifier and mem.eql(u8, src_z[t.loc.start..t.loc.end], "zest")) {
                    stage = 2;
                } else if (t.tag != .period) {
                    stage = 0;
                }
            },
            2 => {
                if (t.tag == .equal) {
                    stage = 3;
                } else if (t.tag == .period) {
                    stage = 1;
                } else {
                    stage = 0;
                }
            },
            3 => {
                if (t.tag == .identifier and mem.eql(u8, src_z[t.loc.start..t.loc.end], "true")) {
                    return true;
                } else if (t.tag == .period) {
                    stage = 1;
                } else {
                    stage = 0;
                }
            },
            else => stage = 0,
        }
    }
    return false;
}

/// Bounded directory scan result.
pub const DirScanStats = struct {
    exists: bool = false,
    entries: usize = 0,
    total_bytes: u64 = 0,
    zest_files: usize = 0,
    zig_files: usize = 0,
    truncated: bool = false,
};

/// Scans `dir` up to `limits.max_entries` and `limits.max_depth` without following symlinks.
/// `dir` must have been opened with `.{ .iterate = true }`.
pub fn scanDirBounded(io: Io, dir: Io.Dir, limits: ScanLimits) DirScanStats {
    var stats: DirScanStats = .{ .exists = true };
    scanDirRecursive(io, dir, 0, limits, &stats);
    return stats;
}

/// Recursively walks `dir` up to `limits.max_entries` and `limits.max_depth` without
/// following symlinks. Handles `DT_UNKNOWN` (`.unknown`) entries via `statFile` so
/// filesystems without `d_type` support still classify files and directories accurately.
fn scanDirRecursive(io: Io, dir: Io.Dir, depth: u8, limits: ScanLimits, stats: *DirScanStats) void {
    var it = dir.iterate();
    while (it.next(io) catch null) |entry| {
        if (stats.entries >= limits.max_entries) {
            stats.truncated = true;
            return;
        }
        stats.entries += 1;

        var kind = entry.kind;
        var known_size: ?u64 = null;
        if (kind == .unknown) {
            if (dir.statFile(io, entry.name, .{ .follow_symlinks = false })) |st| {
                kind = st.kind;
                if (st.kind == .file) known_size = st.size;
            } else |_| continue;
        }

        switch (kind) {
            .file => {
                if (mem.endsWith(u8, entry.name, ".zest")) {
                    stats.zest_files += 1;
                } else if (mem.endsWith(u8, entry.name, ".zig")) {
                    stats.zig_files += 1;
                }
                if (known_size) |sz| {
                    stats.total_bytes +|= sz;
                } else if (dir.statFile(io, entry.name, .{ .follow_symlinks = false })) |st| {
                    stats.total_bytes +|= st.size;
                } else |_| {}
            },
            .directory => {
                if (depth + 1 >= limits.max_depth) {
                    stats.truncated = true;
                    continue;
                }
                var sub = dir.openDir(io, entry.name, .{
                    .iterate = true,
                    .follow_symlinks = false,
                }) catch continue;
                defer sub.close(io);
                scanDirRecursive(io, sub, depth + 1, limits, stats);
                if (stats.truncated and stats.entries >= limits.max_entries) return;
            },
            else => {},
        }
    }
}

/// Complete structured report produced by `collectReport` and rendered to text or JSON.
pub const DoctorReport = struct {
    toolchain: ToolchainInfo,
    async_io: AsyncIoInfo,
    cache: CacheInfo,
    workspace: WorkspaceInfo,
    gpu: GpuInfo,

    pub const ToolchainInfo = struct {
        status: Status,
        zest_version: []const u8,
        zig_version: []const u8,
        target: []const u8,
        exe_path: ?[]const u8,
        std_zest_path: ?[]const u8,
        std_zest_ok: bool,
    };

    pub const AsyncIoInfo = struct {
        status: Status,
        backend: []const u8,
        kernel_release: ?[]const u8,
        kernel_version: ?KernelVer,
        io_uring_recommended: ?bool,
    };

    pub const CacheInfo = struct {
        status: Status,
        path: ?[]const u8,
        stats: DirScanStats,
    };

    pub const WorkspaceInfo = struct {
        status: Status,
        cwd: ?[]const u8,
        has_build_zig: bool,
        zest_enabled: bool,
        has_src_dir: bool,
        src_stats: DirScanStats,
    };

    pub const GpuInfo = struct {
        status: Status,
        summary: []const u8,
        kfd_present: bool,
        drm_render_present: bool,
    };

    /// Returns `true` when all critical checks pass (`std.zest` present).
    pub fn isHealthy(self: DoctorReport) bool {
        return self.toolchain.std_zest_ok;
    }
};

/// Resolves the global Zig/Zest cache directory for the host OS.
pub fn resolveGlobalCacheDir(allocator: Allocator, environ_map: *const process.Environ.Map) ?[]u8 {
    return resolveGlobalCacheDirForOs(allocator, environ_map, builtin.os.tag);
}

/// Resolves the global Zig/Zest cache directory for `os_tag`:
/// - All platforms: `ZIG_GLOBAL_CACHE_DIR` first.
/// - Windows: `LOCALAPPDATA\zig` only (ignores `XDG_CACHE_HOME`/`HOME`).
/// - POSIX: `XDG_CACHE_HOME/zig`, then `HOME/.cache/zig`.
pub fn resolveGlobalCacheDirForOs(
    allocator: Allocator,
    environ_map: *const process.Environ.Map,
    os_tag: std.Target.Os.Tag,
) ?[]u8 {
    if (environ_map.get("ZIG_GLOBAL_CACHE_DIR")) |p| {
        if (p.len > 0) return allocator.dupe(u8, p) catch null;
    }
    if (os_tag == .windows) {
        if (environ_map.get("LOCALAPPDATA")) |local_app_data| {
            if (local_app_data.len > 0) return Io.Dir.path.join(allocator, &.{ local_app_data, "zig" }) catch null;
        }
        return null;
    }
    if (environ_map.get("XDG_CACHE_HOME")) |xdg| {
        if (xdg.len > 0) return Io.Dir.path.join(allocator, &.{ xdg, "zig" }) catch null;
    }
    if (environ_map.get("HOME")) |home| {
        if (home.len > 0) return Io.Dir.path.join(allocator, &.{ home, ".cache", "zig" }) catch null;
    }
    return null;
}

/// Probes for `std/zest.zig` via `ZIG_LIB_DIR`, ancestor directories of `exe_path`
/// (checking both `lib/zig/std/zest.zig` for installed releases and `lib/std/zest.zig`
/// for source checkouts), and finally `base_dir`-relative fallbacks.
pub fn findStdZestPath(
    arena: Allocator,
    io: Io,
    base_dir: Io.Dir,
    environ_map: *const process.Environ.Map,
    exe_path: ?[]const u8,
) ?[]const u8 {
    if (environ_map.get("ZIG_LIB_DIR")) |lib_dir| {
        if (lib_dir.len > 0) {
            const candidate = Io.Dir.path.join(arena, &.{ lib_dir, "std", "zest.zig" }) catch null;
            if (candidate) |p| {
                if (fileExistsInDir(io, base_dir, p)) return p;
            }
        }
    }

    if (exe_path) |exe| {
        var cur_opt: ?[]const u8 = Io.Dir.path.dirname(exe);
        var up: usize = 0;
        while (cur_opt) |cur| : (up += 1) {
            if (up > 4) break;
            if (Io.Dir.path.join(arena, &.{ cur, "lib", "zig", "std", "zest.zig" }) catch null) |p| {
                if (fileExistsInDir(io, base_dir, p)) return p;
            }
            if (Io.Dir.path.join(arena, &.{ cur, "lib", "std", "zest.zig" }) catch null) |p| {
                if (fileExistsInDir(io, base_dir, p)) return p;
            }
            cur_opt = Io.Dir.path.dirname(cur);
        }
    }

    if (fileExistsInDir(io, base_dir, "lib/zig/std/zest.zig")) return "lib/zig/std/zest.zig";
    if (fileExistsInDir(io, base_dir, "lib/std/zest.zig")) return "lib/std/zest.zig";
    return null;
}

/// Checks whether `path` is stat-able relative to `dir` (or absolute) without opening it.
fn fileExistsInDir(io: Io, dir: Io.Dir, path: []const u8) bool {
    _ = dir.statFile(io, path, .{}) catch return false;
    return true;
}

/// Checks whether `path` is stat-able relative to `cwd` (or absolute) without opening it.
fn fileExists(io: Io, path: []const u8) bool {
    return fileExistsInDir(io, Io.Dir.cwd(), path);
}

/// Reads the Linux kernel release string via `uname(2)` rather than
/// `/proc/sys/kernel/osrelease` because procfs reports `st_size == 0`, causing
/// size-guided reads like `readFileAlloc` to return an empty slice.
pub fn readLinuxKernelRelease(arena: Allocator) ?[]const u8 {
    if (builtin.os.tag != .linux) return null;
    const uts = std.posix.uname();
    const trimmed = mem.trim(u8, mem.sliceTo(&uts.release, 0), " \t\r\n");
    if (trimmed.len == 0) return null;
    return arena.dupe(u8, trimmed) catch null;
}

/// Returns the native async I/O backend name expected for the compile-time target OS.
fn platformAsyncIoBackend() []const u8 {
    return switch (builtin.os.tag) {
        .linux => "io_uring",
        .macos, .ios, .tvos, .watchos, .visionos, .freebsd, .netbsd, .openbsd, .dragonfly => "kqueue",
        .windows => "IOCP",
        else => "posix",
    };
}

/// Result of inspecting `build.zig` in a workspace directory.
pub const BuildZigInfo = struct {
    has_build_zig: bool,
    zest_enabled: bool,
};

/// Default 1 MiB cap for reading `build.zig` in `inspectBuildZig`.
pub const default_build_zig_max_bytes: usize = 1024 * 1024;

/// Inspects `build.zig` inside `dir` up to `max_bytes`.
/// Why/how: if `build.zig` exceeds `max_bytes` (`error.StreamTooLong`), it still
/// reports `has_build_zig = true` (with `zest_enabled = false`) instead of falsely
/// claiming `build.zig` is missing.
pub fn inspectBuildZig(arena: Allocator, io: Io, dir: Io.Dir, max_bytes: usize) BuildZigInfo {
    const src_z = dir.readFileAllocOptions(io, "build.zig", arena, .limited(max_bytes), .of(u8), 0) catch |err| {
        return switch (err) {
            error.StreamTooLong => .{ .has_build_zig = true, .zest_enabled = false },
            else => .{ .has_build_zig = false, .zest_enabled = false },
        };
    };
    return .{
        .has_build_zig = true,
        .zest_enabled = detectBuildZigZest(src_z),
    };
}

/// Collects live environment health information into a `DoctorReport` using `arena`
/// for all owned strings.
pub fn collectReport(
    arena: Allocator,
    io: Io,
    environ_map: *const process.Environ.Map,
    zest_version: []const u8,
) DoctorReport {
    const exe_path = process.executablePathAlloc(io, arena) catch null;
    const std_zest_path = findStdZestPath(arena, io, Io.Dir.cwd(), environ_map, exe_path);
    const std_zest_ok = std_zest_path != null;
    const target = std.fmt.allocPrint(arena, "{s}-{s}", .{
        @tagName(builtin.cpu.arch),
        @tagName(builtin.os.tag),
    }) catch "unknown";

    // Native Async I/O
    const backend = platformAsyncIoBackend();
    var kernel_release: ?[]const u8 = null;
    var kernel_ver: ?KernelVer = null;
    var io_uring_rec: ?bool = null;
    var async_status: Status = .ok;

    if (builtin.os.tag == .linux) {
        if (readLinuxKernelRelease(arena)) |rel| {
            kernel_release = rel;
            kernel_ver = parseKernelVersion(rel);
            if (kernel_ver) |kv| {
                const rec = isIoUringRecommended(kv);
                io_uring_rec = rec;
                async_status = if (rec) .ok else .warn;
            } else {
                async_status = .warn;
            }
        } else {
            async_status = .warn;
        }
    }

    // Global Cache
    const cache_path = resolveGlobalCacheDir(arena, environ_map);
    var cache_stats: DirScanStats = .{};
    if (cache_path) |cp| {
        if (Io.Dir.cwd().openDir(io, cp, .{ .iterate = true })) |dir_val| {
            var dir = dir_val;
            defer dir.close(io);
            cache_stats = scanDirBounded(io, dir, default_scan_limits);
        } else |_| {}
    }
    const cache_status: Status = if (cache_stats.exists) .ok else .info;

    // Workspace (cwd)
    const cwd_path = Io.Dir.cwd().realPathFileAlloc(io, ".", arena) catch null;
    const build_zig_info = inspectBuildZig(arena, io, Io.Dir.cwd(), default_build_zig_max_bytes);
    const has_build_zig = build_zig_info.has_build_zig;
    const zest_enabled = build_zig_info.zest_enabled;

    var has_src_dir = false;
    var src_stats: DirScanStats = .{};
    if (Io.Dir.cwd().openDir(io, "src", .{ .iterate = true })) |src_dir_val| {
        var src_dir = src_dir_val;
        defer src_dir.close(io);
        has_src_dir = true;
        src_stats = scanDirBounded(io, src_dir, default_scan_limits);
    } else |_| {}

    const ws_status: Status = if (has_build_zig) .ok else .info;

    // GPU Compute (informational)
    var kfd_present = false;
    var drm_present = false;
    var gpu_summary: []const u8 = "SimGpu (CPU)";
    if (builtin.os.tag == .linux) {
        kfd_present = fileExists(io, "/dev/kfd");
        drm_present = fileExists(io, "/dev/dri/renderD128");
        if (kfd_present and drm_present) {
            gpu_summary = "AMD KFD (/dev/kfd) + DRM/Vulkan (/dev/dri/renderD128)";
        } else if (kfd_present) {
            gpu_summary = "AMD KFD (/dev/kfd)";
        } else if (drm_present) {
            gpu_summary = "DRM/Vulkan (/dev/dri/renderD128)";
        }
    }

    return .{
        .toolchain = .{
            .status = if (std_zest_ok) .ok else .fail,
            .zest_version = zest_version,
            .zig_version = builtin.zig_version_string,
            .target = target,
            .exe_path = exe_path,
            .std_zest_path = std_zest_path,
            .std_zest_ok = std_zest_ok,
        },
        .async_io = .{
            .status = async_status,
            .backend = backend,
            .kernel_release = kernel_release,
            .kernel_version = kernel_ver,
            .io_uring_recommended = io_uring_rec,
        },
        .cache = .{
            .status = cache_status,
            .path = cache_path,
            .stats = cache_stats,
        },
        .workspace = .{
            .status = ws_status,
            .cwd = cwd_path,
            .has_build_zig = has_build_zig,
            .zest_enabled = zest_enabled,
            .has_src_dir = has_src_dir,
            .src_stats = src_stats,
        },
        .gpu = .{
            .status = .info,
            .summary = gpu_summary,
            .kfd_present = kfd_present,
            .drm_render_present = drm_present,
        },
    };
}

/// Renders a concise, human-readable terminal health report.
pub fn renderTextReport(report: DoctorReport, writer: *Io.Writer) !void {
    try writer.print("zest doctor ({s})\n\n", .{report.toolchain.zest_version});

    // 1. Toolchain
    try writer.print("{s:<6} Toolchain: zest {s} (zig {s}, {s})\n", .{
        report.toolchain.status.tag(),
        report.toolchain.zest_version,
        report.toolchain.zig_version,
        report.toolchain.target,
    });
    if (report.toolchain.exe_path) |exe| {
        try writer.print("       executable: {s}\n", .{exe});
    }
    if (report.toolchain.std_zest_path) |p| {
        try writer.print("       std.zest:   {s}\n", .{p});
    } else {
        try writer.writeAll("       std.zest:   MISSING (set ZIG_LIB_DIR or run alongside lib/std/zest.zig)\n");
    }

    // 2. Native Async I/O
    if (report.async_io.kernel_release) |rel| {
        const display_rel = if (rel.len > 0) rel else "unknown";
        const note = if (rel.len > 0 and report.async_io.io_uring_recommended == true)
            "5.19+ recommended"
        else
            "Linux 5.19+ recommended for io_uring";
        try writer.print("{s:<6} Native Async I/O: {s} (kernel {s}; {s})\n", .{
            report.async_io.status.tag(),
            report.async_io.backend,
            display_rel,
            note,
        });
    } else {
        try writer.print("{s:<6} Native Async I/O: {s}\n", .{
            report.async_io.status.tag(),
            report.async_io.backend,
        });
    }

    // 3. Global Cache
    if (report.cache.path) |cp| {
        if (report.cache.stats.exists) {
            const trunc_suffix = if (report.cache.stats.truncated) " (truncated)" else "";
            try writer.print("{s:<6} Global Cache: {s} ({d} entries, {d} bytes{s})\n", .{
                report.cache.status.tag(),
                cp,
                report.cache.stats.entries,
                report.cache.stats.total_bytes,
                trunc_suffix,
            });
        } else {
            try writer.print("{s:<6} Global Cache: {s} (not created yet)\n", .{
                report.cache.status.tag(),
                cp,
            });
        }
    } else {
        try writer.print("{s:<6} Global Cache: unresolved\n", .{report.cache.status.tag()});
    }

    // 4. Workspace
    if (report.workspace.has_build_zig) {
        const zest_flag = if (report.workspace.zest_enabled) ".zest = true" else ".zest not enabled";
        if (report.workspace.has_src_dir) {
            const trunc_suffix = if (report.workspace.src_stats.truncated) " (truncated)" else "";
            try writer.print("{s:<6} Workspace: build.zig ({s}), src/: {d} .zest, {d} .zig{s}\n", .{
                report.workspace.status.tag(),
                zest_flag,
                report.workspace.src_stats.zest_files,
                report.workspace.src_stats.zig_files,
                trunc_suffix,
            });
        } else {
            try writer.print("{s:<6} Workspace: build.zig ({s})\n", .{
                report.workspace.status.tag(),
                zest_flag,
            });
        }
    } else {
        try writer.print("{s:<6} Workspace: no build.zig in current directory\n", .{
            report.workspace.status.tag(),
        });
    }

    // 5. GPU Compute
    try writer.print("{s:<6} GPU Compute: {s}\n", .{
        report.gpu.status.tag(),
        report.gpu.summary,
    });
}

/// Renders a machine-readable JSON health report using `std.json.Stringify`.
pub fn renderJsonReport(report: DoctorReport, writer: *Io.Writer) !void {
    var jw: std.json.Stringify = .{ .writer = writer, .options = .{ .whitespace = .indent_2 } };

    try jw.beginObject();
    try jw.objectField("healthy");
    try jw.write(report.isHealthy());

    try jw.objectField("toolchain");
    try jw.beginObject();
    try jw.objectField("status");
    try jw.write(report.toolchain.status.jsonName());
    try jw.objectField("zest_version");
    try jw.write(report.toolchain.zest_version);
    try jw.objectField("zig_version");
    try jw.write(report.toolchain.zig_version);
    try jw.objectField("target");
    try jw.write(report.toolchain.target);
    try jw.objectField("exe_path");
    try jw.write(report.toolchain.exe_path);
    try jw.objectField("std_zest_path");
    try jw.write(report.toolchain.std_zest_path);
    try jw.objectField("std_zest_ok");
    try jw.write(report.toolchain.std_zest_ok);
    try jw.endObject();

    try jw.objectField("async_io");
    try jw.beginObject();
    try jw.objectField("status");
    try jw.write(report.async_io.status.jsonName());
    try jw.objectField("backend");
    try jw.write(report.async_io.backend);
    try jw.objectField("kernel_release");
    try jw.write(report.async_io.kernel_release);
    try jw.objectField("io_uring_recommended");
    try jw.write(report.async_io.io_uring_recommended);
    try jw.endObject();

    try jw.objectField("cache");
    try jw.beginObject();
    try jw.objectField("status");
    try jw.write(report.cache.status.jsonName());
    try jw.objectField("path");
    try jw.write(report.cache.path);
    try jw.objectField("exists");
    try jw.write(report.cache.stats.exists);
    try jw.objectField("entries");
    try jw.write(report.cache.stats.entries);
    try jw.objectField("total_bytes");
    try jw.write(report.cache.stats.total_bytes);
    try jw.objectField("truncated");
    try jw.write(report.cache.stats.truncated);
    try jw.endObject();

    try jw.objectField("workspace");
    try jw.beginObject();
    try jw.objectField("status");
    try jw.write(report.workspace.status.jsonName());
    try jw.objectField("cwd");
    try jw.write(report.workspace.cwd);
    try jw.objectField("has_build_zig");
    try jw.write(report.workspace.has_build_zig);
    try jw.objectField("zest_enabled");
    try jw.write(report.workspace.zest_enabled);
    try jw.objectField("has_src_dir");
    try jw.write(report.workspace.has_src_dir);
    try jw.objectField("zest_files");
    try jw.write(report.workspace.src_stats.zest_files);
    try jw.objectField("zig_files");
    try jw.write(report.workspace.src_stats.zig_files);
    try jw.objectField("truncated");
    try jw.write(report.workspace.src_stats.truncated);
    try jw.endObject();

    try jw.objectField("gpu");
    try jw.beginObject();
    try jw.objectField("status");
    try jw.write(report.gpu.status.jsonName());
    try jw.objectField("summary");
    try jw.write(report.gpu.summary);
    try jw.objectField("kfd_present");
    try jw.write(report.gpu.kfd_present);
    try jw.objectField("drm_render_present");
    try jw.write(report.gpu.drm_render_present);
    try jw.endObject();

    try jw.endObject();
    try writer.writeByte('\n');
}

/// CLI entry point for `zest doctor`.
pub fn run(
    gpa: Allocator,
    arena: Allocator,
    io: Io,
    args: []const []const u8,
    environ_map: *const process.Environ.Map,
    zest_version: []const u8,
) !void {
    _ = gpa;
    const opts: Options = switch (parseArgs(args)) {
        .help => {
            try Io.File.stdout().writeStreamingAll(io, usage_doctor);
            return process.cleanExit(io);
        },
        .invalid_flag => |bad| {
            var err_buf: [256]u8 = undefined;
            const msg = std.fmt.bufPrint(&err_buf, "error: unrecognized parameter for 'zest doctor': '{s}'\n", .{bad}) catch "error: unrecognized parameter for 'zest doctor'\n";
            try Io.File.stderr().writeStreamingAll(io, msg);
            process.exit(1);
        },
        .run => |o| o,
    };

    const report = collectReport(arena, io, environ_map, zest_version);

    var out_buf: [4096]u8 = undefined;
    var stdout_writer = Io.File.stdout().writer(io, &out_buf);
    if (opts.json) {
        try renderJsonReport(report, &stdout_writer.interface);
    } else {
        try renderTextReport(report, &stdout_writer.interface);
    }
    try stdout_writer.interface.flush();

    if (!report.isHealthy()) {
        process.exit(1);
    }
    return process.cleanExit(io);
}

// ============================================================================
// Unit Tests
// ============================================================================

test "parseKernelVersion and isIoUringRecommended" {
    const testing = std.testing;

    const k1 = parseKernelVersion("7.0.0-48-generic\n").?;
    try testing.expectEqual(@as(u32, 7), k1.major);
    try testing.expectEqual(@as(u32, 0), k1.minor);
    try testing.expectEqual(@as(u32, 0), k1.patch);
    try testing.expect(isIoUringRecommended(k1));

    const k2 = parseKernelVersion("5.19.0").?;
    try testing.expectEqual(@as(u32, 5), k2.major);
    try testing.expectEqual(@as(u32, 19), k2.minor);
    try testing.expectEqual(@as(u32, 0), k2.patch);
    try testing.expect(isIoUringRecommended(k2));

    const k3 = parseKernelVersion("5.15.100").?;
    try testing.expect(!isIoUringRecommended(k3));

    const k4 = parseKernelVersion("6.1").?;
    try testing.expectEqual(@as(u32, 6), k4.major);
    try testing.expectEqual(@as(u32, 1), k4.minor);
    try testing.expectEqual(@as(u32, 0), k4.patch);
    try testing.expect(isIoUringRecommended(k4));

    try testing.expect(parseKernelVersion("") == null);
    try testing.expect(parseKernelVersion("   ") == null);
    try testing.expect(parseKernelVersion("abc") == null);
    try testing.expect(parseKernelVersion("6.") == null);
    try testing.expect(parseKernelVersion("6") == null);
    try testing.expect(parseKernelVersion("99999999999999999999.1.0") == null);
}

test "detectBuildZigZest ignores comments and strings and handles whitespace" {
    const testing = std.testing;

    try testing.expect(detectBuildZigZest("const exe = b.addExecutable(.{ .zest = true });"));
    try testing.expect(detectBuildZigZest("const exe = b.addExecutable(.{\n    .zest\n    =\n    true,\n});"));
    try testing.expect(!detectBuildZigZest("// .zest = true\nconst exe = b.addExecutable(.{});"));
    try testing.expect(!detectBuildZigZest("const s = \".zest = true\";"));
    try testing.expect(!detectBuildZigZest("const exe = b.addExecutable(.{ .zest = false });"));
}

test "parseArgs handles flags and unknown arguments" {
    const testing = std.testing;

    switch (parseArgs(&.{})) {
        .run => |o| try testing.expect(!o.json),
        else => return error.UnexpectedResult,
    }
    switch (parseArgs(&.{"--json"})) {
        .run => |o| try testing.expect(o.json),
        else => return error.UnexpectedResult,
    }
    switch (parseArgs(&.{"-h"})) {
        .help => {},
        else => return error.UnexpectedResult,
    }
    switch (parseArgs(&.{"--help"})) {
        .help => {},
        else => return error.UnexpectedResult,
    }
    switch (parseArgs(&.{"--bogus"})) {
        .invalid_flag => |bad| try testing.expectEqualStrings("--bogus", bad),
        else => return error.UnexpectedResult,
    }
}

test "renderTextReport and renderJsonReport escape special characters and produce valid JSON" {
    const testing = std.testing;
    const gpa = testing.allocator;

    const sample: DoctorReport = .{
        .toolchain = .{
            .status = .ok,
            .zest_version = "0.2.0-dev",
            .zig_version = "0.17.0",
            .target = "x86_64-linux",
            .exe_path = "C:\\Program Files\\\"Zest\"\\zest.exe\tbin",
            .std_zest_path = "/opt/zest/lib/std/zest.zig",
            .std_zest_ok = true,
        },
        .async_io = .{
            .status = .ok,
            .backend = "io_uring",
            .kernel_release = "6.8.0-generic",
            .kernel_version = .{ .major = 6, .minor = 8, .patch = 0 },
            .io_uring_recommended = true,
        },
        .cache = .{
            .status = .ok,
            .path = "/home/user/.cache/zig",
            .stats = .{
                .exists = true,
                .entries = 42,
                .total_bytes = 123456,
                .truncated = false,
            },
        },
        .workspace = .{
            .status = .ok,
            .cwd = "/home/user/proj\"quote\"",
            .has_build_zig = true,
            .zest_enabled = true,
            .has_src_dir = true,
            .src_stats = .{
                .exists = true,
                .entries = 5,
                .total_bytes = 1024,
                .zest_files = 3,
                .zig_files = 2,
                .truncated = false,
            },
        },
        .gpu = .{
            .status = .info,
            .summary = "SimGpu (CPU)",
            .kfd_present = false,
            .drm_render_present = false,
        },
    };

    var text_buf: Io.Writer.Allocating = .init(gpa);
    defer text_buf.deinit();
    try renderTextReport(sample, &text_buf.writer);
    const text = text_buf.written();
    try testing.expect(mem.indexOf(u8, text, "[ok]") != null);
    try testing.expect(mem.indexOf(u8, text, "[info]") != null);
    try testing.expect(mem.indexOf(u8, text, "io_uring") != null);
    try testing.expect(mem.indexOf(u8, text, "SimGpu (CPU)") != null);

    var json_buf: Io.Writer.Allocating = .init(gpa);
    defer json_buf.deinit();
    try renderJsonReport(sample, &json_buf.writer);
    const json_str = json_buf.written();

    var parsed = try std.json.parseFromSlice(std.json.Value, gpa, json_str, .{});
    defer parsed.deinit();
    const root = parsed.value.object;
    try testing.expect(root.get("healthy").?.bool);
    const tc = root.get("toolchain").?.object;
    try testing.expectEqualStrings("C:\\Program Files\\\"Zest\"\\zest.exe\tbin", tc.get("exe_path").?.string);
    const ws = root.get("workspace").?.object;
    try testing.expectEqual(@as(i64, 3), ws.get("zest_files").?.integer);
    try testing.expectEqual(@as(i64, 2), ws.get("zig_files").?.integer);
}

test "scanDirBounded counts files and respects max_entries cap" {
    const testing = std.testing;
    const io = testing.io;

    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();

    try tmp.dir.writeFile(io, .{ .sub_path = "a.zest", .data = "const x = 1;" });
    try tmp.dir.writeFile(io, .{ .sub_path = "b.zig", .data = "const y = 2;" });
    var sub = try tmp.dir.createDirPathOpen(io, "nested", .{ .open_options = .{ .iterate = true } });
    defer sub.close(io);
    try sub.writeFile(io, .{ .sub_path = "c.zest", .data = "const z = 3;" });

    const full = scanDirBounded(io, tmp.dir, .{ .max_entries = 100, .max_depth = 3 });
    try testing.expect(full.exists);
    try testing.expect(!full.truncated);
    try testing.expectEqual(@as(usize, 2), full.zest_files);
    try testing.expectEqual(@as(usize, 1), full.zig_files);
    try testing.expectEqual(@as(u64, 36), full.total_bytes);

    const capped = scanDirBounded(io, tmp.dir, .{ .max_entries = 2, .max_depth = 3 });
    try testing.expect(capped.truncated);
    try testing.expectEqual(@as(usize, 2), capped.entries);
}

test "inspectBuildZig handles >64 KiB and over-limit build.zig without false missing" {
    const testing = std.testing;
    const io = testing.io;
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();

    // 70 KiB build.zig with .zest = true at the end (exceeds old 64 KiB cap)
    var big: std.ArrayList(u8) = .empty;
    defer big.deinit(testing.allocator);
    try big.appendSlice(testing.allocator, "const std = @import(\"std\");\n");
    while (big.items.len < 70 * 1024) {
        try big.appendSlice(testing.allocator, "// padding comment line for large build.zig\n");
    }
    try big.appendSlice(testing.allocator, "pub fn build(b: *std.Build) void { _ = b.addExecutable(.{ .zest = true }); }\n");
    try tmp.dir.writeFile(io, .{ .sub_path = "build.zig", .data = big.items });

    const ok_res = inspectBuildZig(arena, io, tmp.dir, default_build_zig_max_bytes);
    try testing.expect(ok_res.has_build_zig);
    try testing.expect(ok_res.zest_enabled);

    // Over-limit: file exists even when StreamTooLong triggers
    const over_res = inspectBuildZig(arena, io, tmp.dir, 64);
    try testing.expect(over_res.has_build_zig);
    try testing.expect(!over_res.zest_enabled);
}

test "findStdZestPath probes both lib/zig/std/zest.zig and lib/std/zest.zig" {
    const testing = std.testing;
    const io = testing.io;
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    var empty_env: process.Environ.Map = .init(testing.allocator);
    defer empty_env.deinit();

    // Layout 1: installed release <prefix>/lib/zig/std/zest.zig (via exe_path ancestor walk)
    {
        var tmp = testing.tmpDir(.{ .iterate = true });
        defer tmp.cleanup();
        var zig_std = try tmp.dir.createDirPathOpen(io, "lib/zig/std", .{});
        defer zig_std.close(io);
        try zig_std.writeFile(io, .{ .sub_path = "zest.zig", .data = "// std.zest\n" });

        const tmp_root = try tmp.dir.realPathFileAlloc(io, ".", arena);
        const fake_exe = try Io.Dir.path.join(arena, &.{ tmp_root, "bin", "zest" });
        const found = findStdZestPath(arena, io, tmp.dir, &empty_env, fake_exe);
        try testing.expect(found != null);
        try testing.expect(mem.endsWith(u8, found.?, "lib" ++ Io.Dir.path.sep_str ++ "zig" ++ Io.Dir.path.sep_str ++ "std" ++ Io.Dir.path.sep_str ++ "zest.zig"));
    }

    // Layout 2: source checkout <prefix>/lib/std/zest.zig (via exe_path ancestor walk)
    {
        var tmp = testing.tmpDir(.{ .iterate = true });
        defer tmp.cleanup();
        var std_dir = try tmp.dir.createDirPathOpen(io, "lib/std", .{});
        defer std_dir.close(io);
        try std_dir.writeFile(io, .{ .sub_path = "zest.zig", .data = "// std.zest\n" });

        const tmp_root = try tmp.dir.realPathFileAlloc(io, ".", arena);
        const fake_exe = try Io.Dir.path.join(arena, &.{ tmp_root, "bin", "zest" });
        const found = findStdZestPath(arena, io, tmp.dir, &empty_env, fake_exe);
        try testing.expect(found != null);
        try testing.expect(mem.endsWith(u8, found.?, "lib" ++ Io.Dir.path.sep_str ++ "std" ++ Io.Dir.path.sep_str ++ "zest.zig"));
        try testing.expect(mem.indexOf(u8, found.?, "lib" ++ Io.Dir.path.sep_str ++ "zig") == null);
    }
}

test "resolveGlobalCacheDirForOs enforces Windows and POSIX precedence" {
    const testing = std.testing;
    const gpa = testing.allocator;

    var env: process.Environ.Map = .init(gpa);
    defer env.deinit();
    try env.put("XDG_CACHE_HOME", "/xdg");
    try env.put("HOME", "/home/user");
    try env.put("LOCALAPPDATA", "C:\\Users\\Phil\\AppData\\Local");

    // Windows ignores XDG_CACHE_HOME/HOME and uses LOCALAPPDATA\zig
    const win_local = resolveGlobalCacheDirForOs(gpa, &env, .windows).?;
    defer gpa.free(win_local);
    try testing.expect(mem.endsWith(u8, win_local, "zig"));
    try testing.expect(mem.indexOf(u8, win_local, "AppData") != null);
    try testing.expect(mem.indexOf(u8, win_local, "xdg") == null);

    // Linux uses XDG_CACHE_HOME/zig before HOME/.cache/zig
    const lin_xdg = resolveGlobalCacheDirForOs(gpa, &env, .linux).?;
    defer gpa.free(lin_xdg);
    try testing.expectEqualStrings("/xdg" ++ Io.Dir.path.sep_str ++ "zig", lin_xdg);

    // ZIG_GLOBAL_CACHE_DIR overrides both
    try env.put("ZIG_GLOBAL_CACHE_DIR", "/custom/cache");
    const win_override = resolveGlobalCacheDirForOs(gpa, &env, .windows).?;
    defer gpa.free(win_override);
    try testing.expectEqualStrings("/custom/cache", win_override);
}

test "renderJsonReport and renderTextReport handle null optionals and unhealthy state" {
    const testing = std.testing;
    const gpa = testing.allocator;

    const unhealthy: DoctorReport = .{
        .toolchain = .{
            .status = .fail,
            .zest_version = "0.2.0-dev",
            .zig_version = "0.17.0",
            .target = "x86_64-linux",
            .exe_path = null,
            .std_zest_path = null,
            .std_zest_ok = false,
        },
        .async_io = .{
            .status = .ok,
            .backend = "kqueue",
            .kernel_release = null,
            .kernel_version = null,
            .io_uring_recommended = null,
        },
        .cache = .{
            .status = .info,
            .path = null,
            .stats = .{},
        },
        .workspace = .{
            .status = .info,
            .cwd = null,
            .has_build_zig = false,
            .zest_enabled = false,
            .has_src_dir = false,
            .src_stats = .{},
        },
        .gpu = .{
            .status = .info,
            .summary = "SimGpu (CPU)",
            .kfd_present = false,
            .drm_render_present = false,
        },
    };

    try testing.expect(!unhealthy.isHealthy());

    var text_buf: Io.Writer.Allocating = .init(gpa);
    defer text_buf.deinit();
    try renderTextReport(unhealthy, &text_buf.writer);
    try testing.expect(mem.indexOf(u8, text_buf.written(), "[fail]") != null);
    try testing.expect(mem.indexOf(u8, text_buf.written(), "MISSING") != null);

    var json_buf: Io.Writer.Allocating = .init(gpa);
    defer json_buf.deinit();
    try renderJsonReport(unhealthy, &json_buf.writer);

    var parsed = try std.json.parseFromSlice(std.json.Value, gpa, json_buf.written(), .{});
    defer parsed.deinit();
    const root = parsed.value.object;
    try testing.expect(!root.get("healthy").?.bool);
    try testing.expect(root.get("toolchain").?.object.get("exe_path").? == .null);
    try testing.expect(root.get("toolchain").?.object.get("std_zest_path").? == .null);
    try testing.expect(root.get("async_io").?.object.get("kernel_release").? == .null);
    try testing.expect(root.get("cache").?.object.get("path").? == .null);
    try testing.expect(root.get("workspace").?.object.get("cwd").? == .null);
}

test "collectReport retrieves valid non-empty Linux kernel release" {
    if (builtin.os.tag != .linux) return error.SkipZigTest;
    const testing = std.testing;
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    var env: process.Environ.Map = .init(testing.allocator);
    defer env.deinit();

    const report = collectReport(arena, testing.io, &env, "0.3.0-dev");
    try testing.expect(report.async_io.kernel_release != null);
    try testing.expect(report.async_io.kernel_release.?.len > 0);
    try testing.expect(report.async_io.kernel_version != null);
}

test "renderTextReport never prints empty kernel release string" {
    const testing = std.testing;
    const gpa = testing.allocator;

    const empty_rel: DoctorReport = .{
        .toolchain = .{
            .status = .ok,
            .zest_version = "0.3.0-dev",
            .zig_version = "0.17.1",
            .target = "x86_64-linux",
            .exe_path = null,
            .std_zest_path = "/opt/zest/lib/std/zest.zig",
            .std_zest_ok = true,
        },
        .async_io = .{
            .status = .warn,
            .backend = "io_uring",
            .kernel_release = "",
            .kernel_version = null,
            .io_uring_recommended = null,
        },
        .cache = .{ .status = .info, .path = null, .stats = .{} },
        .workspace = .{
            .status = .info,
            .cwd = null,
            .has_build_zig = false,
            .zest_enabled = false,
            .has_src_dir = false,
            .src_stats = .{},
        },
        .gpu = .{
            .status = .info,
            .summary = "SimGpu (CPU)",
            .kfd_present = false,
            .drm_render_present = false,
        },
    };

    var text_buf: Io.Writer.Allocating = .init(gpa);
    defer text_buf.deinit();
    try renderTextReport(empty_rel, &text_buf.writer);
    try testing.expect(mem.indexOf(u8, text_buf.written(), "kernel ;") == null);
    try testing.expect(mem.indexOf(u8, text_buf.written(), "kernel unknown") != null);
}
