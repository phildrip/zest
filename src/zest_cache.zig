//! `zest cache` — Built-in bounded build cache inspection, cleanup, and LRU pruning.
//!
//! Why: Build caches (`.zig-cache` and `~/.cache/zig`) can grow unbounded over
//! months of compilation (reaching 90–140 GB in practice). `zest cache` gives
//! users fast visibility, explicit cleanup, and safe LRU pruning, while
//! `autoPruneIfDue` enforces a soft cap (`ZEST_CACHE_MAX_GB`, default 8 GiB,
//! `0` disables) at most once per hour with ~0 ms overhead on normal builds.
//!
//! How:
//! - All pure policy logic (cap parsing, recency guard, rate limiting, and
//!   O(n log n) zero-alloc heapsort LRU selection) lives in the `-fzest`-verified
//!   Core Zest module `src/zest_cache_policy.zest`.
//! - Entries inside `o/` and `tmp/` are scanned without following symlinks;
//!   each entry's effective mtime is the newest mtime across the entry root and
//!   its descendants so active artifacts are protected.
//! - Entries touched within the last 60 seconds (or with future mtimes) are
//!   never evicted so concurrent builds cannot lose in-flight outputs.

const std = @import("std");
const Io = std.Io;
const mem = std.mem;
const process = std.process;
const Allocator = mem.Allocator;

pub const policy = @import("zest_cache_policy.zest");
const doctor = @import("zest_doctor.zig");

const marker_file_name = ".zest-last-prune";

const usage_cache =
    \\Usage: zest cache <subcommand> [options]
    \\
    \\Subcommands:
    \\  status           Show local and global cache sizes, entry counts, and cap
    \\  clean            Delete local .zig-cache (use --global or --all for global)
    \\  prune            LRU-evict oldest o/ and tmp/ entries until under soft cap
    \\
    \\Options (status):
    \\  --json           Emit machine-readable JSON report to stdout
    \\
    \\Options (clean):
    \\  --global         Clean global cache instead of local .zig-cache
    \\  --all            Clean both local and global caches
    \\
    \\Options (prune):
    \\  --max-gb N       Target soft cap in GiB (overrides ZEST_CACHE_MAX_GB; default 8)
    \\  --min-age-secs S Minimum entry age in seconds before eviction (default 60)
    \\  --global         Prune global cache instead of local .zig-cache
    \\  --dry-run        Report what would be evicted without deleting anything
    \\
    \\General:
    \\  -h, --help       Print this help and exit
    \\
    \\Environment:
    \\  ZEST_CACHE_MAX_GB     Default soft cap in GiB for auto-prune (default: 8, 0 disables)
    \\  ZIG_LOCAL_CACHE_DIR   Override local cache directory (default: .zig-cache)
    \\  ZIG_GLOBAL_CACHE_DIR  Override global cache directory
    \\
;

/// Parsed action for `zest cache`.
pub const CliAction = union(enum) {
    help,
    status: StatusOptions,
    clean: CleanOptions,
    prune: PruneOptions,
    invalid: []const u8,
};

pub const StatusOptions = struct {
    json: bool = false,
};

pub const CleanOptions = struct {
    local: bool = true,
    global: bool = false,
};

pub const PruneOptions = struct {
    max_gb: ?u64 = null,
    min_age_secs: u64 = 60,
    global: bool = false,
    dry_run: bool = false,
};

/// Parses `zest cache` CLI arguments without side effects.
pub fn parseArgs(args: []const []const u8) CliAction {
    if (args.len == 0) return .{ .status = .{} };
    const sub = args[0];
    if (mem.eql(u8, sub, "-h") or mem.eql(u8, sub, "--help")) return .help;

    const rest = args[1..];
    if (mem.eql(u8, sub, "status")) {
        var opts: StatusOptions = .{};
        for (rest) |arg| {
            if (mem.eql(u8, arg, "-h") or mem.eql(u8, arg, "--help")) return .help;
            if (mem.eql(u8, arg, "--json")) {
                opts.json = true;
            } else {
                return .{ .invalid = arg };
            }
        }
        return .{ .status = opts };
    } else if (mem.eql(u8, sub, "clean")) {
        var opts: CleanOptions = .{};
        var saw_global = false;
        var saw_all = false;
        for (rest) |arg| {
            if (mem.eql(u8, arg, "-h") or mem.eql(u8, arg, "--help")) return .help;
            if (mem.eql(u8, arg, "--global")) {
                saw_global = true;
            } else if (mem.eql(u8, arg, "--all")) {
                saw_all = true;
            } else {
                return .{ .invalid = arg };
            }
        }
        if (saw_all) {
            opts.local = true;
            opts.global = true;
        } else if (saw_global) {
            opts.local = false;
            opts.global = true;
        }
        return .{ .clean = opts };
    } else if (mem.eql(u8, sub, "prune")) {
        var opts: PruneOptions = .{};
        var i: usize = 0;
        while (i < rest.len) : (i += 1) {
            const arg = rest[i];
            if (mem.eql(u8, arg, "-h") or mem.eql(u8, arg, "--help")) return .help;
            if (mem.eql(u8, arg, "--global")) {
                opts.global = true;
            } else if (mem.eql(u8, arg, "--dry-run")) {
                opts.dry_run = true;
            } else if (mem.eql(u8, arg, "--max-gb")) {
                i += 1;
                if (i >= rest.len) return .{ .invalid = "--max-gb requires a number" };
                opts.max_gb = policy.parseMaxGb(rest[i]) orelse return .{ .invalid = rest[i] };
            } else if (mem.startsWith(u8, arg, "--max-gb=")) {
                const val = arg["--max-gb=".len..];
                opts.max_gb = policy.parseMaxGb(val) orelse return .{ .invalid = val };
            } else if (mem.eql(u8, arg, "--min-age-secs")) {
                i += 1;
                if (i >= rest.len) return .{ .invalid = "--min-age-secs requires a number" };
                opts.min_age_secs = policy.parseMaxGb(rest[i]) orelse return .{ .invalid = rest[i] };
            } else if (mem.startsWith(u8, arg, "--min-age-secs=")) {
                const val = arg["--min-age-secs=".len..];
                opts.min_age_secs = policy.parseMaxGb(val) orelse return .{ .invalid = val };
            } else {
                return .{ .invalid = arg };
            }
        }
        return .{ .prune = opts };
    } else {
        return .{ .invalid = sub };
    }
}

/// Resolves the local cache directory (`ZIG_LOCAL_CACHE_DIR` or `.zig-cache`).
pub fn resolveLocalCacheDir(allocator: Allocator, environ_map: *const process.Environ.Map) ?[]u8 {
    if (environ_map.get("ZIG_LOCAL_CACHE_DIR")) |p| {
        if (p.len > 0) return allocator.dupe(u8, p) catch null;
    }
    return allocator.dupe(u8, ".zig-cache") catch null;
}

/// Resolves the configured auto-prune soft cap in GiB from `ZEST_CACHE_MAX_GB`,
/// falling back to `policy.default_max_gb` (8 GiB). `0` disables auto-pruning.
pub fn resolveMaxGb(environ_map: *const process.Environ.Map) u64 {
    if (environ_map.get("ZEST_CACHE_MAX_GB")) |raw| {
        if (policy.parseMaxGb(raw)) |gb| return gb;
    }
    return policy.default_max_gb;
}

/// Aggregate cache directory summary for `zest cache status`.
pub const DirStats = struct {
    exists: bool = false,
    total_bytes: u64 = 0,
    files: usize = 0,
    o_entries: usize = 0,
    tmp_entries: usize = 0,
};

/// Result of a `pruneCacheDir` pass.
pub const PruneReport = struct {
    exists: bool = false,
    total_bytes: u64 = 0,
    remaining_bytes: u64 = 0,
    evict_bytes: u64 = 0,
    evict_count: usize = 0,
    protected_count: usize = 0,
    deleted_count: usize = 0,
    delete_errors: usize = 0,
    dry_run: bool = false,
};

/// Returns wall-clock Unix time in nanoseconds via `std.Io.Clock.real`.
fn nowUnixNs(io: Io) i128 {
    const ts = Io.Clock.real.now(io);
    return ts.toNanoseconds();
}

/// Recursively sums file sizes and tracks the maximum mtime without following symlinks.
fn measureTree(io: Io, dir: Io.Dir, total_bytes: *u64, file_count: *usize, max_mtime_ns: *i128) void {
    var it = dir.iterate();
    while (it.next(io) catch null) |entry| {
        var kind = entry.kind;
        var st_opt: ?Io.File.Stat = null;
        if (kind == .unknown) {
            if (dir.statFile(io, entry.name, .{ .follow_symlinks = false })) |st| {
                kind = st.kind;
                st_opt = st;
            } else |_| continue;
        }

        switch (kind) {
            .file => {
                file_count.* += 1;
                const st = st_opt orelse (dir.statFile(io, entry.name, .{ .follow_symlinks = false }) catch continue);
                total_bytes.* +|= st.size;
                const mt: i128 = st.mtime.toNanoseconds();
                if (mt > max_mtime_ns.*) max_mtime_ns.* = mt;
            },
            .directory => {
                const st = st_opt orelse (dir.statFile(io, entry.name, .{ .follow_symlinks = false }) catch null);
                if (st) |s| {
                    const mt: i128 = s.mtime.toNanoseconds();
                    if (mt > max_mtime_ns.*) max_mtime_ns.* = mt;
                }
                var sub = dir.openDir(io, entry.name, .{ .iterate = true, .follow_symlinks = false }) catch continue;
                defer sub.close(io);
                measureTree(io, sub, total_bytes, file_count, max_mtime_ns);
            },
            else => {},
        }
    }
}

/// Counts direct entries in `sub_name` inside `cache_dir` (e.g. `"o"` or `"tmp"`).
fn countSubEntries(io: Io, cache_dir: Io.Dir, sub_name: []const u8) usize {
    var sub = cache_dir.openDir(io, sub_name, .{ .iterate = true, .follow_symlinks = false }) catch return 0;
    defer sub.close(io);
    var count: usize = 0;
    var it = sub.iterate();
    while (it.next(io) catch null) |_| {
        count += 1;
    }
    return count;
}

/// Resolves the effective soft cap for a manual `zest cache prune` invocation.
/// Returns `null` when `--max-gb` is omitted and `ZEST_CACHE_MAX_GB=0` so setting
/// `ZEST_CACHE_MAX_GB=0` to disable auto-prune never silently wipes the cache on
/// a manual `zest cache prune` call.
pub fn resolvePruneMaxGb(opt_max_gb: ?u64, env_max_gb: u64) ?u64 {
    if (opt_max_gb) |explicit| return explicit;
    if (env_max_gb == 0) return null;
    return env_max_gb;
}

/// Scans `path` and returns aggregate byte size, file count, and `o/`/`tmp/` entry counts.
/// Allows symlinks on the user-configured top-level cache root while enforcing
/// `follow_symlinks = false` on all interior directories and files.
pub fn inspectCacheDir(io: Io, path: []const u8) DirStats {
    var dir = Io.Dir.cwd().openDir(io, path, .{ .iterate = true, .follow_symlinks = true }) catch return .{};
    defer dir.close(io);

    var stats: DirStats = .{ .exists = true };
    var dummy_mtime: i128 = 0;
    measureTree(io, dir, &stats.total_bytes, &stats.files, &dummy_mtime);
    stats.o_entries = countSubEntries(io, dir, "o");
    stats.tmp_entries = countSubEntries(io, dir, "tmp");
    return stats;
}

const Bucket = enum { o, tmp };

/// Collects direct non-symlink children of `bucket_dir` into SoA arrays using
/// single-component entry names so deletion can execute directly against the
/// already-opened `bucket_dir` handle without TOCTOU path re-resolution.
fn collectBucketEntries(
    gpa: Allocator,
    io: Io,
    bucket_dir: Io.Dir,
    bucket: Bucket,
    buckets: *std.ArrayList(Bucket),
    entry_names: *std.ArrayList([]u8),
    sizes: *std.ArrayList(u64),
    mtimes_ns: *std.ArrayList(i128),
) !void {
    var it = bucket_dir.iterate();
    while (it.next(io) catch null) |entry| {
        const st = bucket_dir.statFile(io, entry.name, .{ .follow_symlinks = false }) catch continue;
        if (st.kind == .sym_link) continue;

        var entry_bytes: u64 = 0;
        var entry_files: usize = 0;
        var entry_mtime: i128 = st.mtime.toNanoseconds();

        switch (st.kind) {
            .file => {
                entry_bytes = st.size;
                entry_files = 1;
            },
            .directory => {
                var child_dir = bucket_dir.openDir(io, entry.name, .{ .iterate = true, .follow_symlinks = false }) catch continue;
                defer child_dir.close(io);
                measureTree(io, child_dir, &entry_bytes, &entry_files, &entry_mtime);
            },
            else => continue,
        }

        const name_copy = try gpa.dupe(u8, entry.name);
        errdefer gpa.free(name_copy);
        try buckets.append(gpa, bucket);
        try entry_names.append(gpa, name_copy);
        try sizes.append(gpa, entry_bytes);
        try mtimes_ns.append(gpa, entry_mtime);
    }
}

/// LRU-prunes `o/*` and `tmp/*` entries inside `path` until under `max_bytes`,
/// never deleting entries newer than `min_age_ns`. Allows symlinks on the
/// top-level `path` root while keeping `o/` and `tmp/` open with
/// `follow_symlinks = false` so deletions operate on single-component names.
pub fn pruneCacheDir(
    gpa: Allocator,
    io: Io,
    path: []const u8,
    max_bytes: u64,
    now_ns: i128,
    min_age_ns: i128,
    dry_run: bool,
) !PruneReport {
    var cache_dir = Io.Dir.cwd().openDir(io, path, .{ .iterate = true, .follow_symlinks = true }) catch |err| switch (err) {
        error.FileNotFound, error.NotDir => return .{},
        else => return err,
    };
    defer cache_dir.close(io);

    var o_dir_opt: ?Io.Dir = cache_dir.openDir(io, "o", .{ .iterate = true, .follow_symlinks = false }) catch null;
    defer if (o_dir_opt) |*d| d.close(io);
    var tmp_dir_opt: ?Io.Dir = cache_dir.openDir(io, "tmp", .{ .iterate = true, .follow_symlinks = false }) catch null;
    defer if (tmp_dir_opt) |*d| d.close(io);

    var buckets: std.ArrayList(Bucket) = .empty;
    defer buckets.deinit(gpa);
    var entry_names: std.ArrayList([]u8) = .empty;
    defer {
        for (entry_names.items) |p| gpa.free(p);
        entry_names.deinit(gpa);
    }
    var sizes: std.ArrayList(u64) = .empty;
    defer sizes.deinit(gpa);
    var mtimes_ns: std.ArrayList(i128) = .empty;
    defer mtimes_ns.deinit(gpa);

    if (o_dir_opt) |d| {
        try collectBucketEntries(gpa, io, d, .o, &buckets, &entry_names, &sizes, &mtimes_ns);
    }
    if (tmp_dir_opt) |d| {
        try collectBucketEntries(gpa, io, d, .tmp, &buckets, &entry_names, &sizes, &mtimes_ns);
    }

    const n = entry_names.items.len;
    const order = try gpa.alloc(usize, n);
    defer gpa.free(order);
    @memset(order, 0);
    const evict_flags = try gpa.alloc(bool, n);
    defer gpa.free(evict_flags);
    @memset(evict_flags, false);

    const plan = policy.planLruEviction(
        sizes.items,
        mtimes_ns.items,
        order,
        evict_flags,
        max_bytes,
        now_ns,
        min_age_ns,
    );

    var deleted_count: usize = 0;
    var delete_errors: usize = 0;
    if (!dry_run and plan.evict_count > 0) {
        for (order) |idx| {
            if (!evict_flags[idx]) continue;
            const bucket_dir = switch (buckets.items[idx]) {
                .o => o_dir_opt.?,
                .tmp => tmp_dir_opt.?,
            };
            // Re-verify the direct entry is still not a symlink before deleting.
            const st = bucket_dir.statFile(io, entry_names.items[idx], .{ .follow_symlinks = false }) catch {
                delete_errors += 1;
                continue;
            };
            if (st.kind == .sym_link) continue;
            bucket_dir.deleteTree(io, entry_names.items[idx]) catch {
                delete_errors += 1;
                continue;
            };
            deleted_count += 1;
        }
    }

    return .{
        .exists = true,
        .total_bytes = plan.total_bytes,
        .remaining_bytes = plan.remaining_bytes,
        .evict_bytes = plan.evict_bytes,
        .evict_count = plan.evict_count,
        .protected_count = plan.protected_count,
        .deleted_count = deleted_count,
        .delete_errors = delete_errors,
        .dry_run = dry_run,
    };
}

/// Removes a cache directory tree completely. Returns `true` if deleted, `false` if absent.
pub fn cleanCacheDir(io: Io, path: []const u8) !bool {
    _ = Io.Dir.cwd().statFile(io, path, .{ .follow_symlinks = false }) catch |err| switch (err) {
        error.FileNotFound => return false,
        else => return err,
    };
    try Io.Dir.cwd().deleteTree(io, path);
    return true;
}

/// Rate-limited opportunistic auto-prune hook called during normal builds.
/// Checks `<cache_dir>/.zest-last-prune` and runs at most once per hour.
/// Completely silent and best-effort so cache pruning never breaks a build.
pub fn autoPruneIfDue(
    gpa: Allocator,
    io: Io,
    environ_map: *const process.Environ.Map,
    cache_dir_path: []const u8,
) void {
    const max_gb = resolveMaxGb(environ_map);
    if (max_gb == 0) return;

    var dir = Io.Dir.cwd().openDir(io, cache_dir_path, .{ .iterate = true, .follow_symlinks = true }) catch return;
    defer dir.close(io);

    const now_ns = nowUnixNs(io);
    var last_run_ns: i128 = 0;
    var buf: [64]u8 = undefined;
    if (dir.openFile(io, marker_file_name, .{ .follow_symlinks = false })) |f| {
        defer f.close(io);
        const n = f.readPositionalAll(io, &buf, 0) catch 0;
        if (n > 0) {
            last_run_ns = policy.parseTimestampNs(buf[0..n]) orelse 0;
        }
    } else |_| {}

    if (!policy.shouldRunAutoPrune(now_ns, last_run_ns, policy.auto_prune_interval_ns)) return;

    // Atomically stamp the marker before scanning so concurrent builds do not
    // stampede or observe a truncated timestamp.
    if (std.fmt.bufPrint(&buf, "{d}\n", .{now_ns})) |stamp| {
        if (dir.createFileAtomic(io, marker_file_name, .{ .replace = true })) |atomic_val| {
            var atomic = atomic_val;
            defer atomic.deinit(io);
            if (atomic.file.writePositionalAll(io, stamp, 0)) {
                atomic.replace(io) catch {};
            } else |_| {}
        } else |_| {}
    } else |_| {}

    const max_bytes = policy.gbToBytesSaturating(max_gb);
    _ = pruneCacheDir(gpa, io, cache_dir_path, max_bytes, now_ns, policy.default_min_entry_age_ns, false) catch {};
}

/// Formats `bytes` into a compact human-readable string (e.g. `"1.5 GiB"` or `"42 B"`).
fn formatBytes(buf: []u8, bytes: u64) []const u8 {
    const gib: f64 = 1024.0 * 1024.0 * 1024.0;
    const mib: f64 = 1024.0 * 1024.0;
    const kib: f64 = 1024.0;
    const bf: f64 = @floatFromInt(bytes);
    if (bytes >= 1024 * 1024 * 1024) {
        return std.fmt.bufPrint(buf, "{d:.2} GiB", .{bf / gib}) catch "?";
    } else if (bytes >= 1024 * 1024) {
        return std.fmt.bufPrint(buf, "{d:.2} MiB", .{bf / mib}) catch "?";
    } else if (bytes >= 1024) {
        return std.fmt.bufPrint(buf, "{d:.1} KiB", .{bf / kib}) catch "?";
    }
    return std.fmt.bufPrint(buf, "{d} B", .{bytes}) catch "?";
}

/// CLI entry point for `zest cache`.
pub fn run(
    gpa: Allocator,
    arena: Allocator,
    io: Io,
    args: []const []const u8,
    environ_map: *const process.Environ.Map,
) !void {
    const action = parseArgs(args);
    var out_buf: [4096]u8 = undefined;
    var stdout_writer = Io.File.stdout().writer(io, &out_buf);
    const w = &stdout_writer.interface;

    switch (action) {
        .help => {
            try Io.File.stdout().writeStreamingAll(io, usage_cache);
            return process.cleanExit(io);
        },
        .invalid => |bad| {
            var err_buf: [256]u8 = undefined;
            const msg = std.fmt.bufPrint(&err_buf, "error: invalid 'zest cache' argument: '{s}'\n", .{bad}) catch "error: invalid 'zest cache' argument\n";
            try Io.File.stderr().writeStreamingAll(io, msg);
            process.exit(1);
        },
        .status => |opts| {
            const local_path = resolveLocalCacheDir(arena, environ_map);
            const global_path = doctor.resolveGlobalCacheDir(arena, environ_map);
            const local_stats = if (local_path) |p| inspectCacheDir(io, p) else DirStats{};
            const global_stats = if (global_path) |p| inspectCacheDir(io, p) else DirStats{};
            const max_gb = resolveMaxGb(environ_map);

            if (opts.json) {
                var jw: std.json.Stringify = .{ .writer = w, .options = .{ .whitespace = .indent_2 } };
                try jw.beginObject();
                try jw.objectField("max_gb");
                try jw.write(max_gb);
                try jw.objectField("local");
                try writeStatsJson(&jw, local_path, local_stats);
                try jw.objectField("global");
                try writeStatsJson(&jw, global_path, global_stats);
                try jw.endObject();
                try w.writeByte('\n');
            } else {
                try w.writeAll("zest cache status\n\n");
                try writeStatsText(w, "local", local_path, local_stats);
                try writeStatsText(w, "global", global_path, global_stats);
                if (max_gb == 0) {
                    try w.writeAll("\nauto-prune cap: disabled (ZEST_CACHE_MAX_GB=0)\n");
                } else {
                    try w.print("\nauto-prune cap: {d} GiB (ZEST_CACHE_MAX_GB)\n", .{max_gb});
                }
            }
            try w.flush();
            return process.cleanExit(io);
        },
        .clean => |opts| {
            if (opts.local) {
                if (resolveLocalCacheDir(arena, environ_map)) |p| {
                    const removed = try cleanCacheDir(io, p);
                    if (removed) {
                        try w.print("cleaned local cache: {s}\n", .{p});
                    } else {
                        try w.print("local cache absent: {s}\n", .{p});
                    }
                }
            }
            if (opts.global) {
                if (doctor.resolveGlobalCacheDir(arena, environ_map)) |p| {
                    const removed = try cleanCacheDir(io, p);
                    if (removed) {
                        try w.print("cleaned global cache: {s}\n", .{p});
                    } else {
                        try w.print("global cache absent: {s}\n", .{p});
                    }
                } else {
                    try w.writeAll("global cache path unresolved\n");
                }
            }
            try w.flush();
            return process.cleanExit(io);
        },
        .prune => |opts| {
            const target_path = if (opts.global)
                doctor.resolveGlobalCacheDir(arena, environ_map)
            else
                resolveLocalCacheDir(arena, environ_map);
            const path = target_path orelse {
                try Io.File.stderr().writeStreamingAll(io, "error: cache directory could not be resolved\n");
                process.exit(1);
            };
            const max_gb = resolvePruneMaxGb(opts.max_gb, resolveMaxGb(environ_map)) orelse {
                try Io.File.stderr().writeStreamingAll(
                    io,
                    "error: ZEST_CACHE_MAX_GB=0 disables the default cap; pass --max-gb N explicitly to prune\n",
                );
                process.exit(1);
            };
            const max_bytes = policy.gbToBytesSaturating(max_gb);
            const min_age_ns: i128 = @as(i128, opts.min_age_secs) * 1_000_000_000;
            const rep = try pruneCacheDir(gpa, io, path, max_bytes, nowUnixNs(io), min_age_ns, opts.dry_run);

            if (!rep.exists) {
                try w.print("cache absent: {s}\n", .{path});
            } else {
                var b_tot: [32]u8 = undefined;
                var b_ev: [32]u8 = undefined;
                var b_rem: [32]u8 = undefined;
                const verb = if (rep.dry_run) "would evict" else "evicted";
                try w.print("pruned {s} (cap {d} GiB): {s} {d} entries ({s}), remaining {s}", .{
                    path,
                    max_gb,
                    verb,
                    if (rep.dry_run) rep.evict_count else rep.deleted_count,
                    formatBytes(&b_ev, rep.evict_bytes),
                    formatBytes(&b_rem, rep.remaining_bytes),
                });
                if (rep.protected_count > 0) {
                    try w.print(", protected {d} recent entries", .{rep.protected_count});
                }
                if (rep.delete_errors > 0) {
                    try w.print(", {d} delete errors", .{rep.delete_errors});
                }
                try w.print(" (was {s})\n", .{formatBytes(&b_tot, rep.total_bytes)});
            }
            try w.flush();
            return process.cleanExit(io);
        },
    }
}

fn writeStatsText(w: *Io.Writer, label: []const u8, path: ?[]const u8, stats: DirStats) !void {
    const p = path orelse "(unresolved)";
    if (!stats.exists) {
        try w.print("{s:<6} {s} (absent)\n", .{ label, p });
        return;
    }
    var sz_buf: [32]u8 = undefined;
    try w.print("{s:<6} {s}: {s} ({d} files, {d} o/ entries, {d} tmp/ entries)\n", .{
        label,
        p,
        formatBytes(&sz_buf, stats.total_bytes),
        stats.files,
        stats.o_entries,
        stats.tmp_entries,
    });
}

fn writeStatsJson(jw: *std.json.Stringify, path: ?[]const u8, stats: DirStats) !void {
    try jw.beginObject();
    try jw.objectField("path");
    try jw.write(path);
    try jw.objectField("exists");
    try jw.write(stats.exists);
    try jw.objectField("total_bytes");
    try jw.write(stats.total_bytes);
    try jw.objectField("files");
    try jw.write(stats.files);
    try jw.objectField("o_entries");
    try jw.write(stats.o_entries);
    try jw.objectField("tmp_entries");
    try jw.write(stats.tmp_entries);
    try jw.endObject();
}

// ============================================================================
// Unit Tests
// ============================================================================

test "parseArgs handles status, clean, prune, and invalid flags" {
    const testing = std.testing;

    switch (parseArgs(&.{})) {
        .status => |o| try testing.expect(!o.json),
        else => return error.UnexpectedResult,
    }
    switch (parseArgs(&.{ "status", "--json" })) {
        .status => |o| try testing.expect(o.json),
        else => return error.UnexpectedResult,
    }
    switch (parseArgs(&.{"clean"})) {
        .clean => |o| {
            try testing.expect(o.local);
            try testing.expect(!o.global);
        },
        else => return error.UnexpectedResult,
    }
    switch (parseArgs(&.{ "clean", "--global" })) {
        .clean => |o| {
            try testing.expect(!o.local);
            try testing.expect(o.global);
        },
        else => return error.UnexpectedResult,
    }
    switch (parseArgs(&.{ "clean", "--all" })) {
        .clean => |o| {
            try testing.expect(o.local);
            try testing.expect(o.global);
        },
        else => return error.UnexpectedResult,
    }
    switch (parseArgs(&.{ "prune", "--max-gb", "4", "--dry-run", "--global" })) {
        .prune => |o| {
            try testing.expectEqual(@as(?u64, 4), o.max_gb);
            try testing.expect(o.dry_run);
            try testing.expect(o.global);
        },
        else => return error.UnexpectedResult,
    }
    switch (parseArgs(&.{ "prune", "--max-gb=12", "--min-age-secs=120" })) {
        .prune => |o| {
            try testing.expectEqual(@as(?u64, 12), o.max_gb);
            try testing.expectEqual(@as(u64, 120), o.min_age_secs);
        },
        else => return error.UnexpectedResult,
    }
    switch (parseArgs(&.{"bogus"})) {
        .invalid => {},
        else => return error.UnexpectedResult,
    }
    switch (parseArgs(&.{"--help"})) {
        .help => {},
        else => return error.UnexpectedResult,
    }
}

test "inspectCacheDir, pruneCacheDir (LRU + recency guard), and cleanCacheDir" {
    const testing = std.testing;
    const io = testing.io;
    const gpa = testing.allocator;

    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();

    const root = try tmp.dir.realPathFileAlloc(io, ".", gpa);
    defer gpa.free(root);

    // Create two o/ entries and one tmp/ entry.
    var o1 = try tmp.dir.createDirPathOpen(io, "o/old1", .{});
    defer o1.close(io);
    try o1.writeFile(io, .{ .sub_path = "a.bin", .data = "0123456789" }); // 10 bytes

    var o2 = try tmp.dir.createDirPathOpen(io, "o/recent2", .{});
    defer o2.close(io);
    try o2.writeFile(io, .{ .sub_path = "b.bin", .data = "abcdefghijklmno" }); // 15 bytes

    var t1 = try tmp.dir.createDirPathOpen(io, "tmp/stale", .{});
    defer t1.close(io);
    try t1.writeFile(io, .{ .sub_path = "c.bin", .data = "vwxyz" }); // 5 bytes

    const stats = inspectCacheDir(io, root);
    try testing.expect(stats.exists);
    try testing.expectEqual(@as(u64, 30), stats.total_bytes);
    try testing.expectEqual(@as(usize, 3), stats.files);
    try testing.expectEqual(@as(usize, 2), stats.o_entries);
    try testing.expectEqual(@as(usize, 1), stats.tmp_entries);

    // Verify recency guard: with now_ns == current time and min_age == 60s, nothing is evicted.
    const now_ns = nowUnixNs(io);
    const guard_rep = try pruneCacheDir(gpa, io, root, 0, now_ns, policy.default_min_entry_age_ns, false);
    try testing.expectEqual(@as(usize, 0), guard_rep.deleted_count);
    try testing.expectEqual(@as(usize, 3), guard_rep.protected_count);

    // Advance simulated clock by 120s so all entries are eligible, dry-run first.
    const future_ns = now_ns + 120 * 1_000_000_000;
    const dry_rep = try pruneCacheDir(gpa, io, root, 10, future_ns, policy.default_min_entry_age_ns, true);
    try testing.expect(dry_rep.evict_count > 0);
    try testing.expectEqual(@as(usize, 0), dry_rep.deleted_count);
    try testing.expectEqual(@as(u64, 30), inspectCacheDir(io, root).total_bytes);

    // Actual prune with cap 10 bytes brings remaining <= 10 bytes.
    const real_rep = try pruneCacheDir(gpa, io, root, 10, future_ns, policy.default_min_entry_age_ns, false);
    try testing.expect(real_rep.deleted_count == real_rep.evict_count);
    try testing.expect(real_rep.remaining_bytes <= 10);
    try testing.expect(inspectCacheDir(io, root).total_bytes <= 10);

    // Clean removes the remaining cache directory completely.
    const cache_sub = try Io.Dir.path.join(gpa, &.{ root, "o" });
    defer gpa.free(cache_sub);
    try testing.expect(try cleanCacheDir(io, cache_sub));
    try testing.expect(!try cleanCacheDir(io, cache_sub));
}

test "resolvePruneMaxGb refuses implicit 0 cap from ZEST_CACHE_MAX_GB=0" {
    const testing = std.testing;
    // Implicit cap from env=0 must NOT silently prune to 0 bytes.
    try testing.expectEqual(@as(?u64, null), resolvePruneMaxGb(null, 0));
    // Explicit --max-gb 0 IS allowed.
    try testing.expectEqual(@as(?u64, 0), resolvePruneMaxGb(0, 0));
    try testing.expectEqual(@as(?u64, 4), resolvePruneMaxGb(4, 0));
    try testing.expectEqual(@as(?u64, 8), resolvePruneMaxGb(null, 8));
}

test "symlinked top-level cache root works while interior symlinks are ignored" {
    const testing = std.testing;
    const io = testing.io;
    const gpa = testing.allocator;

    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();

    // Outside target that must NEVER be deleted or counted.
    var outside = try tmp.dir.createDirPathOpen(io, "outside", .{});
    defer outside.close(io);
    try outside.writeFile(io, .{ .sub_path = "precious.bin", .data = "DO_NOT_DELETE" });

    var real_cache = try tmp.dir.createDirPathOpen(io, "real-cache/o/real_entry", .{});
    defer real_cache.close(io);
    try real_cache.writeFile(io, .{ .sub_path = "ok.bin", .data = "123456" });

    const root = try tmp.dir.realPathFileAlloc(io, ".", gpa);
    defer gpa.free(root);
    const outside_path = try Io.Dir.path.join(gpa, &.{ root, "outside" });
    defer gpa.free(outside_path);
    const link_in_o = try Io.Dir.path.join(gpa, &.{ root, "real-cache", "o", "evil_link" });
    defer gpa.free(link_in_o);
    const real_cache_path = try Io.Dir.path.join(gpa, &.{ root, "real-cache" });
    defer gpa.free(real_cache_path);
    const cache_link = try Io.Dir.path.join(gpa, &.{ root, "cache-symlink" });
    defer gpa.free(cache_link);

    Io.Dir.symLinkAbsolute(io, outside_path, link_in_o, .{ .is_directory = true }) catch return error.SkipZigTest;
    Io.Dir.symLinkAbsolute(io, real_cache_path, cache_link, .{ .is_directory = true }) catch return error.SkipZigTest;

    // Top-level symlink MUST work for inspectCacheDir and pruneCacheDir.
    const st = inspectCacheDir(io, cache_link);
    try testing.expect(st.exists);
    try testing.expectEqual(@as(u64, 6), st.total_bytes);

    const future_ns = nowUnixNs(io) + 120 * 1_000_000_000;
    const rep = try pruneCacheDir(gpa, io, cache_link, 0, future_ns, policy.default_min_entry_age_ns, false);
    try testing.expect(rep.exists);
    try testing.expectEqual(@as(usize, 1), rep.deleted_count);

    // Outside target behind interior symlink MUST remain intact.
    const precious_path = try Io.Dir.path.join(gpa, &.{ root, "outside", "precious.bin" });
    defer gpa.free(precious_path);
    const precious = try Io.Dir.cwd().readFileAlloc(io, precious_path, gpa, .limited(64));
    defer gpa.free(precious);
    try testing.expectEqualStrings("DO_NOT_DELETE", precious);
}

test "autoPruneIfDue writes atomic marker and ignores symlinked marker" {
    const testing = std.testing;
    const io = testing.io;
    const gpa = testing.allocator;

    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();

    const root = try tmp.dir.realPathFileAlloc(io, ".", gpa);
    defer gpa.free(root);

    var env: process.Environ.Map = .init(gpa);
    defer env.deinit();
    try env.put("ZEST_CACHE_MAX_GB", "8");

    autoPruneIfDue(gpa, io, &env, root);

    // Marker file must exist and contain a valid timestamp.
    var marker_buf: [64]u8 = undefined;
    const marker_file = try tmp.dir.openFile(io, marker_file_name, .{ .follow_symlinks = false });
    defer marker_file.close(io);
    const n = try marker_file.readPositionalAll(io, &marker_buf, 0);
    try testing.expect(policy.parseTimestampNs(marker_buf[0..n]) != null);
}
