//! Disk-cached portable GPU kernel auto-tuner for Zest Layer 0.
//!
//! Why: Analytical roofline ranking (`std.zest.gpu.schedule`) picks strong defaults
//! immediately with zero warm-up, while empirical timing catches microarchitectural
//! quirks (cache bank hashing, wave scheduling, driver codegen) across GPUs. Persisting
//! the winning schedule index per full capability tuple + kernel + shape turns repeat
//! runs into an O(1) sub-millisecond cache lookup.
//!
//! How:
//! - Uses Zig 0.17's portable `std.Io.Dir`, `std.Io.File`, and `std.Io.Clock` APIs
//!   (via optional `TuneOptions.io`, defaulting to `std.Io.Threaded.global_single_threaded.io()`),
//!   working uniformly on Linux (libc & zero-libc), macOS, and Windows with no fixed
//!   512-byte path limit.
//! - Rejects empty (post-trim) or NUL-containing `cache_dir` values with
//!   `error.InvalidCacheDir` so callers can never accidentally write into `/`.
//! - Hashes the full `DeviceCaps` tuple (`backend`, `arch_id`, `cu_count`, `subgroup_size`,
//!   `max_shared_mem_per_wg`, `max_threads_per_wg`, `regs_per_cu`) plus `kernel_name` and
//!   `(m, n, k)` into the filename suffix so distinct capability profiles never collide.
//! - Formats `measured_us` in scientific notation (`{e}`) so sub-microsecond timings like
//!   `1e-8` round-trip accurately without rounding to zero.
//! - Rejects any cache file exceeding `max_record_bytes` (128 B) instead of truncating.
//! - Writes cache entries atomically using an atomic monotonic nonce + clock/random suffix,
//!   `.exclusive = true` (`O_EXCL`) temp file creation with retry, and `rename`.

const std = @import("std");
const builtin = @import("builtin");
const schedule = @import("schedule.zest");

/// Errors returned directly by `autotune` helpers.
pub const Error = error{
    NoViableCandidate,
    InvalidCacheDir,
    PathTooLong,
    BufferTooSmall,
    OutOfMemory,
};

/// Cache lookup policy controlling whether `tune` reuses or bypasses persisted disk entries.
pub const TunePolicy = enum(u8) {
    cached,
    force_retune,
};

/// Provenance of the schedule returned by `tune` (composable enum replacing `bool`).
pub const TuneSource = enum(u8) {
    tuned,
    cache_hit,
};

/// Identifying tuple forming a deterministic disk-cache key for one kernel shape.
pub const CacheKey = struct {
    caps: schedule.DeviceCaps,
    kernel_name: []const u8,
    m: u32,
    n: u32,
    k: u32,
};

/// Configuration controlling cache lookup, trial budget, and forced re-tuning.
pub const TuneOptions = struct {
    /// Directory containing flat schedule cache files (`null` disables disk cache).
    cache_dir: ?[]const u8 = null,
    /// Optional `std.Io` backend; defaults to `std.Io.Threaded.global_single_threaded.io()`.
    io: ?std.Io = null,
    key: CacheKey,
    /// Maximum number of ranked candidates to invoke `bench_fn` on during a miss.
    max_trials: usize = 8,
    /// `.cached` reuses valid disk entries; `.force_retune` ignores disk cache and re-measures.
    policy: TunePolicy = .cached,
};

/// Winning schedule summary returned by `tune`.
pub const TuneResult = struct {
    /// Winning candidate index (value taken verbatim from `candidates`).
    best_idx: usize,
    /// Measured (or cached) median/best kernel latency in microseconds.
    best_us: f64,
    /// Whether this result came from a disk cache hit (`.cache_hit`) or live benchmarking (`.tuned`).
    source: TuneSource,
    /// Number of candidates that completed `bench_fn` cleanly during this call.
    trials_run: usize,
};

/// Parsed record persisted in a single `.sched` cache file.
const CachedEntry = struct {
    /// Winning schedule index inside the caller's candidate bank.
    schedule_idx: usize,
    /// Measured execution latency in microseconds (strictly finite and `> 0`).
    measured_us: f64,
};

/// Cache file payload version tag to reject incompatible layouts on upgrades.
const cache_magic: []const u8 = "ZSTSCHED1";

/// Maximum accepted byte length of a serialized `.sched` record.
const max_record_bytes: usize = 128;

/// Process-local monotonic counter ensuring unique temp filenames even under tight loops.
var tmp_nonce: std.atomic.Value(u64) = .init(0);

/// Returns the caller-supplied `std.Io` handle or the global single-threaded default.
inline fn resolveIo(opt_io: ?std.Io) std.Io {
    return opt_io orelse std.Io.Threaded.global_single_threaded.io();
}

/// Feeds raw bytes into an ongoing 64-bit FNV-1a hash state.
fn fnv1aUpdate(h: *u64, bytes: []const u8) void {
    for (bytes) |b| {
        h.* ^= b;
        h.* *%= 0x0000_0100_0000_01b3;
    }
}

/// Feeds a `u32` in fixed little-endian byte order into an FNV-1a hash state.
fn fnv1aUpdateU32(h: *u64, v: u32) void {
    var buf: [4]u8 = undefined;
    std.mem.writeInt(u32, &buf, v, .little);
    fnv1aUpdate(h, &buf);
}

/// Feeds a `u16` in fixed little-endian byte order into an FNV-1a hash state.
fn fnv1aUpdateU16(h: *u64, v: u16) void {
    var buf: [2]u8 = undefined;
    std.mem.writeInt(u16, &buf, v, .little);
    fnv1aUpdate(h, &buf);
}

/// Computes a deterministic 64-bit FNV-1a hash covering the full `CacheKey`,
/// including every scheduling-relevant `DeviceCaps` field (backend, matrix unit,
/// memory topology/domain, limits) and exact kernel name.
fn hashCacheKey(key: CacheKey) u64 {
    var h: u64 = 0xcbf2_9ce4_8422_2325;
    fnv1aUpdate(&h, &.{@backingInt(key.caps.backend)});
    fnv1aUpdate(&h, &.{@backingInt(key.caps.matrix_unit)});
    fnv1aUpdate(&h, &.{@backingInt(key.caps.memory_topology)});
    fnv1aUpdateU16(&h, key.caps.memory_domain_id);
    fnv1aUpdateU32(&h, key.caps.arch_id);
    fnv1aUpdateU32(&h, key.caps.subgroup_size);
    fnv1aUpdateU32(&h, key.caps.cu_count);
    fnv1aUpdateU32(&h, key.caps.max_shared_mem_per_wg);
    fnv1aUpdateU32(&h, key.caps.max_threads_per_wg);
    fnv1aUpdateU32(&h, key.caps.regs_per_cu);
    fnv1aUpdateU32(&h, key.m);
    fnv1aUpdateU32(&h, key.n);
    fnv1aUpdateU32(&h, key.k);
    fnv1aUpdate(&h, &.{0xff});
    fnv1aUpdate(&h, key.kernel_name);
    return h;
}

/// Trims trailing path separators and rejects empty or NUL-containing `cache_dir` values.
fn validateCacheDir(cache_dir: []const u8) Error![]const u8 {
    if (std.mem.indexOfScalar(u8, cache_dir, 0) != null) return error.InvalidCacheDir;
    const trimmed_ws = std.mem.trim(u8, cache_dir, " \t\r\n");
    const trimmed = std.mem.trimEnd(u8, trimmed_ws, "/\\");
    if (trimmed.len == 0) return error.InvalidCacheDir;
    return trimmed;
}

/// Formats a canonical human-readable cache key string into `out`.
///
/// Format: `<backend>_<arch_id>_<cu_count>_<sanitized_kernel>_<m>x<n>x<k>`.
/// All non-alphanumeric characters (other than `_`/`-`) are replaced with `_` so
/// path traversal tokens like `../../` can never escape `cache_dir`.
pub fn formatCacheKey(out: []u8, key: CacheKey) Error![]const u8 {
    var name_buf: [64]u8 = undefined;
    const raw_len = @min(key.kernel_name.len, name_buf.len);
    for (0..raw_len) |i| {
        const c = key.kernel_name[i];
        name_buf[i] = if (std.ascii.isAlphanumeric(c) or c == '_' or c == '-') c else '_';
    }
    return std.fmt.bufPrint(out, "{s}_{d}_{d}_{s}_{d}x{d}x{d}", .{
        @tagName(key.caps.backend),
        key.caps.arch_id,
        key.caps.cu_count,
        name_buf[0..raw_len],
        key.m,
        key.n,
        key.k,
    }) catch error.BufferTooSmall;
}

/// Formats just the sanitized `.sched` basename (`<key>_<hash16>.sched`) into `out`.
fn formatCacheFileName(out: []u8, key: CacheKey) Error![]const u8 {
    var key_buf: [192]u8 = undefined;
    const key_str = try formatCacheKey(&key_buf, key);
    const hash = hashCacheKey(key);
    return std.fmt.bufPrint(out, "{s}_{x:0>16}.sched", .{ key_str, hash }) catch
        error.BufferTooSmall;
}

/// Builds the full cache file path inside `cache_dir` using a readable key prefix
/// and a full-`DeviceCaps` 64-bit FNV-1a hash suffix so distinct GPUs never collide.
pub fn cacheFilePath(
    allocator: std.mem.Allocator,
    cache_dir: []const u8,
    key: CacheKey,
) Error![]u8 {
    const trimmed_dir = try validateCacheDir(cache_dir);
    var name_buf: [256]u8 = undefined;
    const file_name = try formatCacheFileName(&name_buf, key);
    return std.fmt.allocPrint(allocator, "{s}/{s}", .{ trimmed_dir, file_name }) catch
        error.OutOfMemory;
}

/// Resolves the default GPU schedule cache directory into `out`:
/// 1. `$ZEST_GPU_CACHE_DIR`
/// 2. Platform standard cache path (`$XDG_CACHE_HOME/zest/gpu-schedules` on Linux,
///    `$LOCALAPPDATA\zest\gpu-schedules` on Windows, `$HOME/Library/Caches/zest/gpu-schedules`
///    on macOS)
/// 3. `$HOME/.cache/zest/gpu-schedules` fallback on Unix.
///
/// Uses `std.c.getenv` when linked with libc and returns `null` when unavailable,
/// letting callers safely opt out of disk caching.
pub fn resolveDefaultCacheDir(out: []u8) ?[]const u8 {
    if (comptime !builtin.link_libc or builtin.os.tag == .windows) return null;

    if (std.c.getenv("ZEST_GPU_CACHE_DIR")) |p| {
        const s = std.mem.span(p);
        if (s.len > 0) return std.fmt.bufPrint(out, "{s}", .{s}) catch null;
    }
    if (builtin.os.tag == .macos) {
        if (std.c.getenv("HOME")) |p| {
            const s = std.mem.span(p);
            if (s.len > 0) return std.fmt.bufPrint(out, "{s}/Library/Caches/zest/gpu-schedules", .{s}) catch null;
        }
        return null;
    }
    if (std.c.getenv("XDG_CACHE_HOME")) |p| {
        const s = std.mem.span(p);
        if (s.len > 0) return std.fmt.bufPrint(out, "{s}/zest/gpu-schedules", .{s}) catch null;
    }
    if (std.c.getenv("HOME")) |p| {
        const s = std.mem.span(p);
        if (s.len > 0) return std.fmt.bufPrint(out, "{s}/.cache/zest/gpu-schedules", .{s}) catch null;
    }
    return null;
}

/// Parses a single serialized cache record (`ZSTSCHED1 <idx> <us>\n`).
/// Rejects malformed, truncated, negative, NaN, or Inf entries cleanly with `null`.
fn parseCacheRecord(bytes: []const u8) ?CachedEntry {
    const trimmed = std.mem.trim(u8, bytes, " \t\r\n");
    if (trimmed.len == 0) return null;
    var it = std.mem.tokenizeAny(u8, trimmed, " \t");
    const magic = it.next() orelse return null;
    if (!std.mem.eql(u8, magic, cache_magic)) return null;
    const idx_str = it.next() orelse return null;
    const us_str = it.next() orelse return null;
    if (it.next() != null) return null;

    const idx = std.fmt.parseInt(usize, idx_str, 10) catch return null;
    const us = std.fmt.parseFloat(f64, us_str) catch return null;
    if (!std.math.isFinite(us) or us <= 0.0) return null;
    return .{ .schedule_idx = idx, .measured_us = us };
}

/// Reads and validates a cached record from `cache_dir` using portable `std.Io.Dir`.
/// Rejects records exceeding `max_record_bytes` instead of truncating silently.
fn loadCached(io: std.Io, cache_dir: []const u8, key: CacheKey, candidates: []const usize) ?CachedEntry {
    var name_buf: [256]u8 = undefined;
    const file_name = formatCacheFileName(&name_buf, key) catch return null;

    var dir = std.Io.Dir.cwd().openDir(io, cache_dir, .{}) catch return null;
    defer dir.close(io);

    var file = dir.openFile(io, file_name, .{}) catch return null;
    defer file.close(io);

    // Read 1 byte past max_record_bytes to detect oversized/corrupted files cleanly.
    var raw: [max_record_bytes + 1]u8 = undefined;
    const n = file.readPositionalAll(io, &raw, 0) catch return null;
    if (n > max_record_bytes) return null;

    const entry = parseCacheRecord(raw[0..n]) orelse return null;

    // Only accept a cached index if it is still present in the caller's candidate list.
    for (candidates) |c| {
        if (c == entry.schedule_idx) return entry;
    }
    return null;
}

/// Atomically persists `(best_idx, best_us)` via an exclusively created temp file
/// (`O_EXCL`) + `rename`. Failures are swallowed so read-only filesystems or quota
/// limits never abort benchmarking.
fn storeCached(io: std.Io, cache_dir: []const u8, key: CacheKey, best_idx: usize, best_us: f64) void {
    if (!std.math.isFinite(best_us) or best_us <= 0.0) return;

    var final_name_buf: [256]u8 = undefined;
    const final_name = formatCacheFileName(&final_name_buf, key) catch return;

    var payload_buf: [max_record_bytes]u8 = undefined;
    // Scientific notation preserves sub-microsecond timings (e.g. 1e-8 us) without rounding to 0.
    const payload = std.fmt.bufPrint(
        &payload_buf,
        "{s} {d} {e}\n",
        .{ cache_magic, best_idx, best_us },
    ) catch return;

    var dir = std.Io.Dir.cwd().createDirPathOpen(io, cache_dir, .{}) catch return;
    defer dir.close(io);

    const max_attempts: usize = 16;
    var attempt: usize = 0;
    while (attempt < max_attempts) : (attempt += 1) {
        const nonce = tmp_nonce.fetchAdd(1, .monotonic);
        const now_ns: u64 = @truncate(@as(u96, @bitCast(std.Io.Clock.awake.now(io).toNanoseconds())));
        var tmp_name_buf: [320]u8 = undefined;
        const tmp_name = std.fmt.bufPrint(
            &tmp_name_buf,
            "{s}.tmp.{x}.{x}",
            .{ final_name, now_ns, nonce },
        ) catch return;

        var file = dir.createFile(io, tmp_name, .{ .exclusive = true, .truncate = true }) catch |err| switch (err) {
            error.PathAlreadyExists => continue,
            else => return,
        };

        var write_ok = true;
        file.writeStreamingAll(io, payload) catch {
            write_ok = false;
        };
        file.close(io);

        if (!write_ok) {
            dir.deleteFile(io, tmp_name) catch {};
            return;
        }
        dir.rename(tmp_name, dir, final_name, io) catch {
            dir.deleteFile(io, tmp_name) catch {};
        };
        return;
    }
}

/// Runs disk-cached auto-tuning over `candidates` using `bench_fn(ctx, candidate_idx)`.
///
/// On a cache hit (when `cache_dir != null` and `opts.policy == .cached`), returns immediately
/// without invoking `bench_fn`. On a miss, benchmarks up to `opts.max_trials` candidates,
/// skipping any candidate whose `bench_fn` returns an error or non-finite/non-positive
/// latency, atomically caches the fastest winner, and returns `TuneResult`.
pub fn tune(
    comptime Ctx: type,
    opts: TuneOptions,
    candidates: []const usize,
    ctx: Ctx,
    bench_fn: *const fn (Ctx, usize) anyerror!f64,
) Error!TuneResult {
    if (candidates.len == 0) return error.NoViableCandidate;

    const valid_cache_dir: ?[]const u8 = if (opts.cache_dir) |raw_dir|
        try validateCacheDir(raw_dir)
    else
        null;
    const io = resolveIo(opts.io);

    if (opts.policy == .cached) {
        if (valid_cache_dir) |dir| {
            if (loadCached(io, dir, opts.key, candidates)) |hit| {
                return .{
                    .best_idx = hit.schedule_idx,
                    .best_us = hit.measured_us,
                    .source = .cache_hit,
                    .trials_run = 0,
                };
            }
        }
    }

    const limit = @min(candidates.len, opts.max_trials);
    var have_best = false;
    var best_idx: usize = 0;
    var best_us: f64 = std.math.inf(f64);
    var trials_run: usize = 0;

    for (candidates[0..limit]) |cand_idx| {
        const measured = bench_fn(ctx, cand_idx) catch continue;
        if (!std.math.isFinite(measured) or measured <= 0.0) continue;
        trials_run += 1;
        if (!have_best or measured < best_us) {
            have_best = true;
            best_idx = cand_idx;
            best_us = measured;
        }
    }

    if (!have_best) return error.NoViableCandidate;

    if (valid_cache_dir) |dir| {
        storeCached(io, dir, opts.key, best_idx, best_us);
    }

    return .{
        .best_idx = best_idx,
        .best_us = best_us,
        .source = .tuned,
        .trials_run = trials_run,
    };
}
