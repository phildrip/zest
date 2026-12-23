//! `zest update` — Self-updater for the Zest toolchain.
//!
//! Architecture:
//! - Matches the exact GitHub Releases layout used by `website/install.sh`,
//!   `website/install.ps1`, and `.github/workflows/ci-*.yml`:
//!   `zest-<ver>-<target>.{tar.xz,zip}` and `SHA256SUMS-<target>.txt` under
//!   `https://github.com/phildrip/zest/releases/download/zest-<ver>/`.
//! - Pure, deterministic helpers (`parseSemVer`, `resolveAsset`, `parseLatestReleaseTag`,
//!   `parseSha256Sums`, `verifyFileSha256`, `validateReleaseBaseUrl`, `validateInstallDirWithHome`,
//!   `resolveCanonicalInstallDir`, `parseArgs`, `renderCheckJson`, `renderDryRunJson`)
//!   are decoupled from network/subprocess I/O so unit tests run offline in milliseconds.
//! - Zero shell interpolation: all external downloads/extractions use `std.process.run`
//!   with explicit `argv` (`--proto =https --proto-redir =https --tlsv1.2 -- <url>`), and
//!   SHA-256 verification runs in-process via `std.crypto.hash.sha2.Sha256` and constant-time
//!   comparison.
//! - Staging and backup directories live alongside `install_dir` (never `/tmp`) so the
//!   final directory swap is an atomic same-filesystem `Io.Dir.rename` with automatic rollback.

const std = @import("std");
const builtin = @import("builtin");
const Io = std.Io;
const mem = std.mem;
const process = std.process;
const Allocator = mem.Allocator;

pub const default_release_base_url = "https://github.com/phildrip/zest/releases/download";
pub const default_latest_api_url = "https://api.github.com/repos/phildrip/zest/releases/latest";

const usage_update =
    \\Usage: zest update [options]
    \\
    \\  Check for and install a Zest toolchain release from GitHub Releases,
    \\  verifying its SHA-256 checksum in-process before swapping atomically.
    \\
    \\Options:
    \\  --check                Check latest version without modifying disk
    \\  --version <X.Y.Z>      Install a specific version (with or without 'v'/'zest-')
    \\  --dry-run              Resolve target, URLs, and install dir without downloading
    \\  --install-dir <path>   Override target installation directory
    \\  --force                Reinstall even if current version >= target version
    \\  --json                 Emit machine-readable JSON for --check and --dry-run
    \\  -h, --help             Print this help and exit
    \\
;

/// Parsed Semantic Version (`MAJOR.MINOR.PATCH` with optional pre-release and build metadata).
pub const SemVer = struct {
    major: u32,
    minor: u32,
    patch: u32,
    pre: []const u8 = "",
    build: []const u8 = "",

    /// Compares two semantic versions according to SemVer 2.0.0 precedence.
    /// Build metadata is ignored; a normal release is greater than a pre-release
    /// with the same `MAJOR.MINOR.PATCH`.
    pub fn order(a: SemVer, b: SemVer) std.math.Order {
        if (a.major != b.major) return std.math.order(a.major, b.major);
        if (a.minor != b.minor) return std.math.order(a.minor, b.minor);
        if (a.patch != b.patch) return std.math.order(a.patch, b.patch);

        if (a.pre.len == 0 and b.pre.len == 0) return .eq;
        if (a.pre.len == 0) return .gt;
        if (b.pre.len == 0) return .lt;
        return comparePreRelease(a.pre, b.pre);
    }

    /// Formats canonical `MAJOR.MINOR.PATCH[-pre]` into `buf`.
    pub fn formatCanon(self: SemVer, buf: []u8) ![]const u8 {
        if (self.pre.len > 0) {
            return std.fmt.bufPrint(buf, "{d}.{d}.{d}-{s}", .{ self.major, self.minor, self.patch, self.pre });
        }
        return std.fmt.bufPrint(buf, "{d}.{d}.{d}", .{ self.major, self.minor, self.patch });
    }
};

fn isAllDigits(s: []const u8) bool {
    if (s.len == 0) return false;
    for (s) |c| {
        if (c < '0' or c > '9') return false;
    }
    return true;
}

/// Compares pre-release dot-separated identifiers per SemVer 2.0.0.
/// All-digit identifiers are compared by length then lexicographically, avoiding
/// integer overflow on identifiers with >20 digits.
fn comparePreRelease(a: []const u8, b: []const u8) std.math.Order {
    var it_a = mem.splitScalar(u8, a, '.');
    var it_b = mem.splitScalar(u8, b, '.');
    while (true) {
        const part_a = it_a.next();
        const part_b = it_b.next();
        if (part_a == null and part_b == null) return .eq;
        if (part_a == null) return .lt;
        if (part_b == null) return .gt;

        const sa = part_a.?;
        const sb = part_b.?;
        const dig_a = isAllDigits(sa);
        const dig_b = isAllDigits(sb);
        if (dig_a and dig_b) {
            const len_ord = std.math.order(sa.len, sb.len);
            if (len_ord != .eq) return len_ord;
            const lex_ord = mem.order(u8, sa, sb);
            if (lex_ord != .eq) return lex_ord;
        } else if (dig_a) {
            return .lt; // Numeric identifiers have lower precedence than non-numeric.
        } else if (dig_b) {
            return .gt;
        } else {
            const ord = mem.order(u8, sa, sb);
            if (ord != .eq) return ord;
        }
    }
}

fn isSafeSemVerChar(c: u8) bool {
    return (c >= '0' and c <= '9') or
        (c >= 'A' and c <= 'Z') or
        (c >= 'a' and c <= 'z') or
        c == '.' or c == '_' or c == '+' or c == '-';
}

fn parseStrictU32Component(s: []const u8) !u32 {
    if (s.len == 0) return error.InvalidSemVer;
    if (s.len > 1 and s[0] == '0') return error.InvalidSemVer;
    if (!isAllDigits(s)) return error.InvalidSemVer;
    return std.fmt.parseInt(u32, s, 10) catch return error.InvalidSemVer;
}

fn validateDotSegments(s: []const u8, is_pre: bool) !void {
    if (s.len == 0) return error.InvalidSemVer;
    var it = mem.splitScalar(u8, s, '.');
    while (it.next()) |seg| {
        if (seg.len == 0) return error.InvalidSemVer;
        if (is_pre and isAllDigits(seg) and seg.len > 1 and seg[0] == '0') {
            return error.InvalidSemVer;
        }
    }
}

/// Parses a strict SemVer string, optionally prefixed with `v` or `zest-`.
/// Rejects inputs >255 bytes (`error.InvalidVersion`), path traversal (`..`, `/`, `\`),
/// shell metacharacters, leading zeros on numeric core/pre-release identifiers,
/// empty dot segments, and `u32` overflow.
pub fn parseSemVer(raw: []const u8) !SemVer {
    const trimmed = mem.trim(u8, raw, " \t\r\n");
    if (trimmed.len > 255) return error.InvalidVersion;

    var s = trimmed;
    if (mem.startsWith(u8, s, "zest-")) {
        s = s["zest-".len..];
    } else if (mem.startsWith(u8, s, "v")) {
        s = s[1..];
    }
    if (s.len == 0) return error.InvalidSemVer;

    for (s) |c| {
        if (!isSafeSemVerChar(c)) return error.InvalidSemVer;
    }
    if (mem.indexOf(u8, s, "..") != null) return error.InvalidSemVer;

    var main_and_pre = s;
    var build: []const u8 = "";
    if (mem.indexOfScalar(u8, s, '+')) |plus_idx| {
        build = s[plus_idx + 1 ..];
        if (mem.indexOfScalar(u8, build, '+') != null) return error.InvalidSemVer;
        try validateDotSegments(build, false);
        main_and_pre = s[0..plus_idx];
    }

    var core = main_and_pre;
    var pre: []const u8 = "";
    if (mem.indexOfScalar(u8, main_and_pre, '-')) |dash_idx| {
        pre = main_and_pre[dash_idx + 1 ..];
        try validateDotSegments(pre, true);
        core = main_and_pre[0..dash_idx];
    }

    var it = mem.splitScalar(u8, core, '.');
    const maj_s = it.next() orelse return error.InvalidSemVer;
    const min_s = it.next() orelse return error.InvalidSemVer;
    const pat_s = it.next() orelse return error.InvalidSemVer;
    if (it.next() != null) return error.InvalidSemVer;

    return .{
        .major = try parseStrictU32Component(maj_s),
        .minor = try parseStrictU32Component(min_s),
        .patch = try parseStrictU32Component(pat_s),
        .pre = pre,
        .build = build,
    };
}

/// Archive compression/container format for a release asset.
pub const ArchiveFormat = enum {
    tar_xz,
    zip,
};

/// Platform-specific release asset metadata matching `website/install.sh` and `install.ps1`.
pub const AssetSpec = struct {
    target: []const u8,
    archive_ext: []const u8,
    format: ArchiveFormat,
    sums_name: []const u8,
};

/// Maps `(os_tag, arch)` to the exact GitHub Release target triple, archive extension,
/// and `SHA256SUMS-<target>.txt` filename.
pub fn resolveAsset(os_tag: std.Target.Os.Tag, arch: std.Target.Cpu.Arch) !AssetSpec {
    if (os_tag == .linux and arch == .x86_64) {
        return .{
            .target = "x86_64-linux",
            .archive_ext = "tar.xz",
            .format = .tar_xz,
            .sums_name = "SHA256SUMS-x86_64-linux.txt",
        };
    }
    if (os_tag == .macos and arch == .aarch64) {
        return .{
            .target = "aarch64-macos",
            .archive_ext = "tar.xz",
            .format = .tar_xz,
            .sums_name = "SHA256SUMS-aarch64-macos.txt",
        };
    }
    if (os_tag == .windows and arch == .x86_64) {
        return .{
            .target = "x86_64-windows",
            .archive_ext = "zip",
            .format = .zip,
            .sums_name = "SHA256SUMS-x86_64-windows.txt",
        };
    }
    return error.UnsupportedPlatform;
}

/// Extracts and validates the top-level `"tag_name"` field from a GitHub Releases
/// `/releases/latest` JSON payload using `std.json.Scanner`.
/// Dupes `pre` and `build` slices into `arena` so the caller may immediately free `json_bytes`.
pub fn parseLatestReleaseTag(arena: Allocator, json_bytes: []const u8) !SemVer {
    var scanner = std.json.Scanner.initCompleteInput(arena, json_bytes);
    defer scanner.deinit();

    const first = scanner.next() catch return error.InvalidReleaseJson;
    if (first != .object_begin) return error.InvalidReleaseJson;

    while (true) {
        const key_tok = scanner.nextAlloc(arena, .alloc_if_needed) catch return error.InvalidReleaseJson;
        const key = switch (key_tok) {
            .object_end => return error.InvalidReleaseJson,
            .string, .allocated_string => |s| s,
            else => return error.InvalidReleaseJson,
        };

        if (mem.eql(u8, key, "tag_name")) {
            const val_tok = scanner.nextAlloc(arena, .alloc_if_needed) catch return error.InvalidReleaseJson;
            const val = switch (val_tok) {
                .string, .allocated_string => |s| s,
                else => return error.InvalidReleaseJson,
            };
            var ver = try parseSemVer(val);
            if (ver.pre.len > 0) ver.pre = try arena.dupe(u8, ver.pre);
            if (ver.build.len > 0) ver.build = try arena.dupe(u8, ver.build);
            return ver;
        }

        scanner.skipValue() catch return error.InvalidReleaseJson;
    }
}

fn isCleanBasename(name: []const u8) bool {
    if (name.len == 0) return false;
    if (mem.indexOf(u8, name, "..") != null) return false;
    if (mem.indexOfScalar(u8, name, '/') != null) return false;
    if (mem.indexOfScalar(u8, name, '\\') != null) return false;
    return true;
}

/// Parses a `SHA256SUMS` file and returns the normalized 64-char lowercase hex digest
/// for `expected_filename`. Scans the entire file and returns `error.AmbiguousChecksum`
/// if `expected_filename` appears more than once.
pub fn parseSha256Sums(content: []const u8, expected_filename: []const u8) ![64]u8 {
    if (!isCleanBasename(expected_filename)) return error.ChecksumNotFound;

    var found: ?[64]u8 = null;
    var lines = mem.splitScalar(u8, content, '\n');
    while (lines.next()) |raw_line| {
        const line = mem.trim(u8, raw_line, " \t\r");
        if (line.len == 0) continue;

        const ws_idx = mem.indexOfAny(u8, line, " \t") orelse return error.InvalidChecksumFormat;
        const hex_part = line[0..ws_idx];
        var rest = mem.trimStart(u8, line[ws_idx..], " \t");
        if (rest.len == 0) return error.InvalidChecksumFormat;

        if (rest[0] == '*') rest = rest[1..];
        if (mem.startsWith(u8, rest, "./")) rest = rest[2..];

        if (!isCleanBasename(rest)) continue;
        if (!mem.eql(u8, rest, expected_filename)) continue;

        if (hex_part.len != 64) return error.InvalidChecksumFormat;
        var parsed: [64]u8 = undefined;
        for (hex_part, 0..) |c, i| {
            parsed[i] = switch (c) {
                '0'...'9', 'a'...'f' => c,
                'A'...'F' => c + ('a' - 'A'),
                else => return error.InvalidChecksumFormat,
            };
        }

        if (found != null) return error.AmbiguousChecksum;
        found = parsed;
    }

    return found orelse error.ChecksumNotFound;
}

/// Computes the SHA-256 digest of `dir/sub_path` in-process and verifies it against
/// `expected_hex` using constant-time byte comparison.
pub fn verifyFileSha256(io: Io, dir: Io.Dir, sub_path: []const u8, expected_hex: [64]u8) !void {
    var expected_digest: [32]u8 = undefined;
    _ = std.fmt.hexToBytes(&expected_digest, &expected_hex) catch return error.InvalidChecksumFormat;

    const file = try dir.openFile(io, sub_path, .{});
    defer file.close(io);

    var hasher = std.crypto.hash.sha2.Sha256.init(.{});
    var buf: [8192]u8 = undefined;
    var r = file.reader(io, &buf);
    while (true) {
        const chunk = r.interface.take(buf.len) catch |err| switch (err) {
            error.EndOfStream => {
                const rem = r.interface.buffered();
                if (rem.len > 0) hasher.update(rem);
                break;
            },
            else => return err,
        };
        hasher.update(chunk);
    }

    var actual_digest: [32]u8 = undefined;
    hasher.final(&actual_digest);

    if (!std.crypto.timing_safe.eql([32]u8, actual_digest, expected_digest)) {
        return error.ChecksumMismatch;
    }
}

/// Validates `ZEST_RELEASE_BASE_URL` (or default) to enforce `https://`, a non-empty host,
/// no leading `-` (argument injection), and no whitespace/control characters.
pub fn validateReleaseBaseUrl(raw: []const u8) ![]const u8 {
    const trimmed = mem.trimEnd(u8, raw, "/");
    if (trimmed.len == 0 or trimmed[0] == '-') return error.InvalidReleaseUrl;
    for (trimmed) |c| {
        if (c <= 0x20 or c == 0x7f) return error.InvalidReleaseUrl;
    }
    if (!mem.startsWith(u8, trimmed, "https://")) return error.InvalidReleaseUrl;
    const after_scheme = trimmed["https://".len..];
    if (after_scheme.len == 0 or after_scheme[0] == '/') return error.InvalidReleaseUrl;
    return trimmed;
}

/// Parsed CLI options for `zest update`.
pub const Options = struct {
    check: bool = false,
    version: ?[]const u8 = null,
    dry_run: bool = false,
    install_dir: ?[]const u8 = null,
    force: bool = false,
    json: bool = false,
};

/// Result of parsing `zest update` CLI arguments.
pub const CliAction = union(enum) {
    help,
    run: Options,
    invalid_flag: []const u8,
    missing_value: []const u8,
};

/// Parses `zest update` CLI flags without side effects.
pub fn parseArgs(args: []const []const u8) CliAction {
    var opts: Options = .{};
    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const arg = args[i];
        if (mem.eql(u8, arg, "-h") or mem.eql(u8, arg, "--help")) {
            return .help;
        } else if (mem.eql(u8, arg, "--check")) {
            opts.check = true;
        } else if (mem.eql(u8, arg, "--dry-run")) {
            opts.dry_run = true;
        } else if (mem.eql(u8, arg, "--force")) {
            opts.force = true;
        } else if (mem.eql(u8, arg, "--json")) {
            opts.json = true;
        } else if (mem.eql(u8, arg, "--version")) {
            if (i + 1 >= args.len) return .{ .missing_value = "--version" };
            i += 1;
            opts.version = args[i];
        } else if (mem.startsWith(u8, arg, "--version=")) {
            const val = arg["--version=".len..];
            if (val.len == 0) return .{ .missing_value = "--version" };
            opts.version = val;
        } else if (mem.eql(u8, arg, "--install-dir")) {
            if (i + 1 >= args.len) return .{ .missing_value = "--install-dir" };
            i += 1;
            opts.install_dir = args[i];
        } else if (mem.startsWith(u8, arg, "--install-dir=")) {
            const val = arg["--install-dir=".len..];
            if (val.len == 0) return .{ .missing_value = "--install-dir" };
            opts.install_dir = val;
        } else {
            return .{ .invalid_flag = arg };
        }
    }
    return .{ .run = opts };
}

/// Resolved update execution plan (used for both `--dry-run` and live update).
pub const Plan = struct {
    current_version: []const u8,
    target_version: []const u8,
    update_available: bool,
    target: []const u8,
    asset_name: []const u8,
    asset_url: []const u8,
    sha256_url: []const u8,
    install_dir: []const u8,
};

/// Formats a `--dry-run` update plan as machine-readable JSON.
pub fn renderDryRunJson(plan: Plan, writer: *Io.Writer) !void {
    var jw: std.json.Stringify = .{ .writer = writer };
    try jw.beginObject();
    try jw.objectField("current_version");
    try jw.write(plan.current_version);
    try jw.objectField("target_version");
    try jw.write(plan.target_version);
    try jw.objectField("update_available");
    try jw.write(plan.update_available);
    try jw.objectField("target");
    try jw.write(plan.target);
    try jw.objectField("asset_name");
    try jw.write(plan.asset_name);
    try jw.objectField("asset_url");
    try jw.write(plan.asset_url);
    try jw.objectField("sha256_url");
    try jw.write(plan.sha256_url);
    try jw.objectField("install_dir");
    try jw.write(plan.install_dir);
    try jw.endObject();
    try writer.writeByte('\n');
}

/// Formats a `--check` status report as machine-readable JSON.
pub fn renderCheckJson(current_version: []const u8, latest_version: []const u8, update_available: bool, writer: *Io.Writer) !void {
    var jw: std.json.Stringify = .{ .writer = writer };
    try jw.beginObject();
    try jw.objectField("current_version");
    try jw.write(current_version);
    try jw.objectField("latest_version");
    try jw.write(latest_version);
    try jw.objectField("update_available");
    try jw.write(update_available);
    try jw.endObject();
    try writer.writeByte('\n');
}

fn stripTrailingSlashes(s: []const u8) []const u8 {
    var out = s;
    while (out.len > 1 and (out[out.len - 1] == '/' or out[out.len - 1] == '\\')) {
        out = out[0 .. out.len - 1];
    }
    return out;
}

fn isWindowsDriveRoot(s: []const u8) bool {
    return s.len == 2 and ((s[0] >= 'A' and s[0] <= 'Z') or (s[0] >= 'a' and s[0] <= 'z')) and s[1] == ':';
}

fn pathEql(a: []const u8, b: []const u8) bool {
    if (builtin.os.tag == .windows) return std.ascii.eqlIgnoreCase(a, b);
    return mem.eql(u8, a, b);
}

/// Validates an install directory path against destructive targets: filesystem/drive roots,
/// empty/`.`/`..` basenames, shared system prefixes (`/usr`, `/usr/local`, `/opt`, `/opt/homebrew`),
/// and `$HOME` / `$HOME/.local` / `%USERPROFILE%`.
pub fn validateInstallDirWithHome(raw: []const u8, home: ?[]const u8, user_profile: ?[]const u8) ![]const u8 {
    const trimmed = mem.trim(u8, raw, " \t");
    if (trimmed.len == 0) return error.InvalidInstallDir;
    if (mem.indexOfAny(u8, trimmed, "\r\n\x00") != null) return error.InvalidInstallDir;

    const stripped = stripTrailingSlashes(trimmed);
    if (stripped.len == 0 or
        mem.eql(u8, stripped, "/") or
        mem.eql(u8, stripped, "\\") or
        isWindowsDriveRoot(stripped))
    {
        return error.InvalidInstallDir;
    }

    const base = std.fs.path.basename(stripped);
    if (base.len == 0 or mem.eql(u8, base, ".") or mem.eql(u8, base, "..")) {
        return error.InvalidInstallDir;
    }

    const protected_system = [_][]const u8{
        "/usr",
        "/usr/local",
        "/opt",
        "/opt/homebrew",
        "/bin",
        "/sbin",
        "/etc",
        "/var",
    };
    for (protected_system) |p| {
        if (pathEql(stripped, p)) return error.InvalidInstallDir;
    }

    inline for (.{ home, user_profile }) |maybe_home| {
        if (maybe_home) |h_raw| {
            const h = stripTrailingSlashes(mem.trim(u8, h_raw, " \t"));
            if (h.len > 0) {
                if (pathEql(stripped, h)) return error.InvalidInstallDir;
                if (stripped.len == h.len + "/.local".len and
                    pathEql(stripped[0..h.len], h) and
                    (mem.eql(u8, stripped[h.len..], "/.local") or mem.eql(u8, stripped[h.len..], "\\.local")))
                {
                    return error.InvalidInstallDir;
                }
            }
        }
    }

    return stripped;
}

/// Checks whether `prefix` looks like a dedicated Zest install prefix (not a build tree
/// such as `zig-out`, `zest-out`, or `.zig-cache`, and passes `validateInstallDirWithHome`).
pub fn isDedicatedPrefixPath(prefix: []const u8, home: ?[]const u8, user_profile: ?[]const u8) bool {
    if (mem.endsWith(u8, prefix, "zig-out") or
        mem.endsWith(u8, prefix, "zest-out") or
        mem.endsWith(u8, prefix, ".zig-cache"))
    {
        return false;
    }
    _ = validateInstallDirWithHome(prefix, home, user_profile) catch return false;
    return true;
}

/// Resolves a relative or non-canonical `install_dir` to a canonical absolute path.
/// When `create_parent` is `true`, creates missing parent directories before calling `realPath`.
/// When `create_parent` is `false` (e.g. `--dry-run`), opens existing parents without creating
/// anything on disk, falling back to pure lexical resolution if the parent does not yet exist.
pub fn resolveCanonicalInstallDir(
    arena: Allocator,
    io: Io,
    raw: []const u8,
    home: ?[]const u8,
    user_profile: ?[]const u8,
    create_parent: bool,
) ![]const u8 {
    const validated = try validateInstallDirWithHome(raw, home, user_profile);
    const base = std.fs.path.basename(validated);
    if (base.len == 0 or mem.eql(u8, base, ".") or mem.eql(u8, base, "..")) {
        return error.InvalidInstallDir;
    }
    const parent_raw = std.fs.path.dirname(validated) orelse ".";

    if (create_parent) {
        var parent_handle = try Io.Dir.cwd().createDirPathOpen(io, parent_raw, .{});
        defer parent_handle.close(io);

        var real_buf: [std.fs.max_path_bytes]u8 = undefined;
        const real_len = try parent_handle.realPath(io, &real_buf);
        const canonical = try std.fs.path.join(arena, &.{ real_buf[0..real_len], base });
        return try validateInstallDirWithHome(canonical, home, user_profile);
    }

    if (Io.Dir.cwd().openDir(io, parent_raw, .{})) |opened| {
        var parent_handle = opened;
        defer parent_handle.close(io);

        var real_buf: [std.fs.max_path_bytes]u8 = undefined;
        const real_len = try parent_handle.realPath(io, &real_buf);
        const canonical = try std.fs.path.join(arena, &.{ real_buf[0..real_len], base });
        return try validateInstallDirWithHome(canonical, home, user_profile);
    } else |err| switch (err) {
        error.FileNotFound, error.AccessDenied => {
            var cwd_buf: [std.fs.max_path_bytes]u8 = undefined;
            const cwd_len = try Io.Dir.cwd().realPath(io, &cwd_buf);
            const resolved = try std.fs.path.resolve(arena, &.{ cwd_buf[0..cwd_len], validated });
            return try validateInstallDirWithHome(resolved, home, user_profile);
        },
        else => return err,
    }
}

fn resolveDefaultInstallDir(arena: Allocator, io: Io, environ_map: *const process.Environ.Map, create_parent: bool) ![]const u8 {
    const home = environ_map.get("HOME");
    const user_profile = environ_map.get("USERPROFILE");

    if (environ_map.get("ZEST_INSTALL_DIR")) |env_dir| {
        if (env_dir.len > 0) return try resolveCanonicalInstallDir(arena, io, env_dir, home, user_profile, create_parent);
    }

    // Prefer the prefix of the running `<prefix>/bin/zest` only if it is a dedicated
    // Zest installation containing `lib/zig`.
    var exe_buf: [std.fs.max_path_bytes]u8 = undefined;
    if (process.executablePath(io, &exe_buf)) |n| {
        const exe_path = exe_buf[0..n];
        if (std.fs.path.dirname(exe_path)) |bin_dir| {
            if (mem.eql(u8, std.fs.path.basename(bin_dir), "bin")) {
                if (std.fs.path.dirname(bin_dir)) |prefix| {
                    if (isDedicatedPrefixPath(prefix, home, user_profile)) {
                        const lib_zig = try std.fs.path.join(arena, &.{ prefix, "lib", "zig" });
                        if (Io.Dir.cwd().access(io, lib_zig, .{})) |_| {
                            return try resolveCanonicalInstallDir(arena, io, prefix, home, user_profile, create_parent);
                        } else |_| {}
                    }
                }
            }
        }
    } else |_| {}

    if (builtin.os.tag == .windows) {
        if (environ_map.get("LOCALAPPDATA")) |local_app_data| {
            if (local_app_data.len > 0) {
                const raw = try std.fs.path.join(arena, &.{ local_app_data, "Zest" });
                return try resolveCanonicalInstallDir(arena, io, raw, home, user_profile, create_parent);
            }
        }
        if (user_profile) |profile| {
            if (profile.len > 0) {
                const raw = try std.fs.path.join(arena, &.{ profile, ".zest" });
                return try resolveCanonicalInstallDir(arena, io, raw, home, user_profile, create_parent);
            }
        }
        return error.CannotResolveInstallDir;
    }

    const h = home orelse return error.CannotResolveInstallDir;
    const raw = try std.fs.path.join(arena, &.{ h, ".zest" });
    return try resolveCanonicalInstallDir(arena, io, raw, home, user_profile, create_parent);
}

fn curlExe() []const u8 {
    return if (builtin.os.tag == .windows) "curl.exe" else "curl";
}

fn runArgvChecked(gpa: Allocator, io: Io, argv: []const []const u8) ![]u8 {
    const res = try process.run(gpa, io, .{
        .argv = argv,
        .stdout_limit = .limited(4 * 1024 * 1024),
        .stderr_limit = .limited(1024 * 1024),
    });
    defer gpa.free(res.stderr);
    switch (res.term) {
        .exited => |code| if (code == 0) return res.stdout,
        else => {},
    }
    gpa.free(res.stdout);
    return error.SubprocessFailed;
}

fn fetchLatestVersion(gpa: Allocator, arena: Allocator, io: Io) !SemVer {
    const body = try runArgvChecked(gpa, io, &.{
        curlExe(),
        "-fsSL",
        "--proto",
        "=https",
        "--proto-redir",
        "=https",
        "--tlsv1.2",
        "-H",
        "Accept: application/vnd.github+json",
        "-H",
        "User-Agent: zest-update",
        "--",
        default_latest_api_url,
    });
    defer gpa.free(body);
    return try parseLatestReleaseTag(arena, body);
}

fn downloadToFile(gpa: Allocator, io: Io, url: []const u8, dest_path: []const u8) !void {
    const out = try runArgvChecked(gpa, io, &.{
        curlExe(),
        "-fsSL",
        "--proto",
        "=https",
        "--proto-redir",
        "=https",
        "--tlsv1.2",
        "--retry",
        "3",
        "--retry-delay",
        "2",
        "-o",
        dest_path,
        "--",
        url,
    });
    gpa.free(out);
}

fn extractArchive(gpa: Allocator, io: Io, format: ArchiveFormat, archive_path: []const u8, stage_dir: []const u8) !void {
    switch (format) {
        .tar_xz => {
            const out = try runArgvChecked(gpa, io, &.{
                "tar",
                "-xJf",
                archive_path,
                "-C",
                stage_dir,
                "--strip-components=1",
            });
            gpa.free(out);
        },
        .zip => {
            const out = try runArgvChecked(gpa, io, &.{
                "tar",
                "-xf",
                archive_path,
                "-C",
                stage_dir,
            });
            gpa.free(out);
        },
    }
}

fn sweepStaleWindowsRunningExes(io: Io, parent_handle: Io.Dir) void {
    var it = parent_handle.iterate();
    while (it.next(io) catch null) |entry| {
        if (entry.kind == .file and
            mem.startsWith(u8, entry.name, ".zest-update-running-") and
            mem.endsWith(u8, entry.name, ".exe"))
        {
            parent_handle.deleteFile(io, entry.name) catch {};
        }
    }
}

/// CLI entry point for `zest update`.
pub fn run(
    gpa: Allocator,
    arena: Allocator,
    io: Io,
    args: []const []const u8,
    environ_map: *const process.Environ.Map,
    zest_version: []const u8,
) !void {
    const opts: Options = switch (parseArgs(args)) {
        .help => {
            try Io.File.stdout().writeStreamingAll(io, usage_update);
            return process.cleanExit(io);
        },
        .invalid_flag => |bad| {
            var err_buf: [256]u8 = undefined;
            const msg = std.fmt.bufPrint(&err_buf, "error: unrecognized parameter for 'zest update': '{s}'\n", .{bad}) catch "error: unrecognized parameter for 'zest update'\n";
            try Io.File.stderr().writeStreamingAll(io, msg);
            process.exit(1);
        },
        .missing_value => |flag| {
            var err_buf: [256]u8 = undefined;
            const msg = std.fmt.bufPrint(&err_buf, "error: '{s}' requires a value\n", .{flag}) catch "error: missing flag value\n";
            try Io.File.stderr().writeStreamingAll(io, msg);
            process.exit(1);
        },
        .run => |o| o,
    };

    const current_ver = try parseSemVer(zest_version);
    var cur_buf: [256]u8 = undefined;
    const current_str = try current_ver.formatCanon(&cur_buf);

    const target_ver = if (opts.version) |v|
        parseSemVer(v) catch {
            try Io.File.stderr().writeStreamingAll(io, "error: invalid --version value; expected SemVer MAJOR.MINOR.PATCH\n");
            process.exit(1);
        }
    else
        try fetchLatestVersion(gpa, arena, io);

    var tgt_buf: [256]u8 = undefined;
    const target_str = try target_ver.formatCanon(&tgt_buf);
    const update_available = target_ver.order(current_ver) == .gt;

    var out_buf: [4096]u8 = undefined;
    var stdout_writer = Io.File.stdout().writer(io, &out_buf);

    if (opts.check) {
        if (opts.json) {
            try renderCheckJson(current_str, target_str, update_available, &stdout_writer.interface);
        } else if (update_available) {
            try stdout_writer.interface.print("Update available: {s} -> {s}\n", .{ current_str, target_str });
        } else {
            try stdout_writer.interface.print("Zest {s} is up to date (latest: {s}).\n", .{ current_str, target_str });
        }
        try stdout_writer.interface.flush();
        return process.cleanExit(io);
    }

    const asset = try resolveAsset(builtin.os.tag, builtin.cpu.arch);
    const base_url_raw = environ_map.get("ZEST_RELEASE_BASE_URL") orelse default_release_base_url;
    const base_url = validateReleaseBaseUrl(base_url_raw) catch {
        try Io.File.stderr().writeStreamingAll(io, "error: invalid ZEST_RELEASE_BASE_URL (must be https:// with a valid host)\n");
        process.exit(1);
    };

    const asset_name = try std.fmt.allocPrint(arena, "zest-{s}-{s}.{s}", .{ target_str, asset.target, asset.archive_ext });
    const asset_url = try std.fmt.allocPrint(arena, "{s}/zest-{s}/{s}", .{ base_url, target_str, asset_name });
    const sha256_url = try std.fmt.allocPrint(arena, "{s}/zest-{s}/{s}", .{ base_url, target_str, asset.sums_name });

    const home = environ_map.get("HOME");
    const user_profile = environ_map.get("USERPROFILE");
    const create_parent = !opts.dry_run;
    const install_dir = if (opts.install_dir) |d|
        resolveCanonicalInstallDir(arena, io, d, home, user_profile, create_parent) catch {
            try Io.File.stderr().writeStreamingAll(io, "error: invalid --install-dir path\n");
            process.exit(1);
        }
    else
        try resolveDefaultInstallDir(arena, io, environ_map, create_parent);

    const plan: Plan = .{
        .current_version = current_str,
        .target_version = target_str,
        .update_available = update_available,
        .target = asset.target,
        .asset_name = asset_name,
        .asset_url = asset_url,
        .sha256_url = sha256_url,
        .install_dir = install_dir,
    };

    if (opts.dry_run) {
        if (opts.json) {
            try renderDryRunJson(plan, &stdout_writer.interface);
        } else {
            try stdout_writer.interface.print(
                "Current:     {s}\nTarget:      {s} (update_available={})\nPlatform:    {s}\nAsset URL:   {s}\nSHA256 URL:  {s}\nInstall dir: {s}\n",
                .{ plan.current_version, plan.target_version, plan.update_available, plan.target, plan.asset_url, plan.sha256_url, plan.install_dir },
            );
        }
        try stdout_writer.interface.flush();
        return process.cleanExit(io);
    }

    if (!update_available and !opts.force) {
        try stdout_writer.interface.print("Zest {s} is already up to date (pass --force to reinstall).\n", .{current_str});
        try stdout_writer.interface.flush();
        return process.cleanExit(io);
    }

    const parent_dir = std.fs.path.dirname(install_dir) orelse return error.InvalidInstallDir;
    const install_basename = std.fs.path.basename(install_dir);

    var parent_handle = try Io.Dir.cwd().createDirPathOpen(io, parent_dir, .{
        .open_options = .{ .iterate = builtin.os.tag == .windows },
    });
    var parent_closed = false;
    defer if (!parent_closed) parent_handle.close(io);

    if (builtin.os.tag == .windows) {
        sweepStaleWindowsRunningExes(io, parent_handle);
    }

    var rand_bytes: [8]u8 = undefined;
    io.random(&rand_bytes);
    const rand_hex = std.fmt.bytesToHex(rand_bytes, .lower);
    const stage_name = try std.fmt.allocPrint(arena, ".zest-update-stage-{s}", .{&rand_hex});
    const stage_dir = try std.fs.path.join(arena, &.{ parent_dir, stage_name });

    var stage_handle = try parent_handle.createDirPathOpen(io, stage_name, .{});
    var stage_cleaned = false;
    defer if (!stage_cleaned) {
        stage_handle.close(io);
        parent_handle.deleteTree(io, stage_name) catch {};
    };

    const archive_path = try std.fs.path.join(arena, &.{ stage_dir, asset_name });
    const sums_path = try std.fs.path.join(arena, &.{ stage_dir, asset.sums_name });

    try stdout_writer.interface.print("Downloading Zest {s} ({s})...\n", .{ target_str, asset.target });
    try stdout_writer.interface.flush();

    try downloadToFile(gpa, io, asset_url, archive_path);
    try downloadToFile(gpa, io, sha256_url, sums_path);

    const sums_bytes = try stage_handle.readFileAlloc(io, asset.sums_name, arena, .limited(256 * 1024));
    const expected_hex = try parseSha256Sums(sums_bytes, asset_name);

    try stdout_writer.interface.print("Verifying SHA-256 checksum...\n", .{});
    try stdout_writer.interface.flush();
    try verifyFileSha256(io, stage_handle, asset_name, expected_hex);

    const unpack_sub = "unpack";
    var unpack_handle = try stage_handle.createDirPathOpen(io, unpack_sub, .{});
    unpack_handle.close(io);
    const unpack_dir = try std.fs.path.join(arena, &.{ stage_dir, unpack_sub });

    try extractArchive(gpa, io, asset.format, archive_path, unpack_dir);

    const bin_rel = if (builtin.os.tag == .windows) "bin\\zest.exe" else "bin/zest";
    const lib_rel = if (builtin.os.tag == .windows) "lib\\zig" else "lib/zig";
    const nested_name = try std.fmt.allocPrint(arena, "zest-{s}-{s}", .{ target_str, asset.target });

    // Resolve relative path inside `stage_handle` (`unpack` or `unpack/zest-<ver>-<target>`).
    const source_rel_in_stage = blk: {
        const nested_rel = try std.fs.path.join(arena, &.{ unpack_sub, nested_name });
        const nested_bin = try std.fs.path.join(arena, &.{ nested_rel, bin_rel });
        if (stage_handle.access(io, nested_bin, .{})) |_| {
            break :blk nested_rel;
        } else |_| {}

        const flat_bin = try std.fs.path.join(arena, &.{ unpack_sub, bin_rel });
        stage_handle.access(io, flat_bin, .{}) catch return error.MissingExtractedBinary;
        break :blk unpack_sub;
    };

    const source_lib_rel = try std.fs.path.join(arena, &.{ source_rel_in_stage, lib_rel });
    stage_handle.access(io, source_lib_rel, .{}) catch return error.MissingExtractedStdlib;

    const source_rel_in_parent = try std.fs.path.join(arena, &.{ stage_name, source_rel_in_stage });

    // Probe existing install_dir with follow_symlinks = false so broken symlinks and
    // permission errors are handled accurately.
    const has_existing = blk: {
        _ = parent_handle.statFile(io, install_basename, .{ .follow_symlinks = false }) catch |err| switch (err) {
            error.FileNotFound => break :blk false,
            else => return err,
        };
        break :blk true;
    };

    const backup_name = try std.fs.path.join(arena, &.{try std.fmt.allocPrint(arena, ".zest-update-backup-{s}", .{&rand_hex})});
    const running_exe_name = try std.fmt.allocPrint(arena, ".zest-update-running-{s}.exe", .{&rand_hex});
    var moved_running_exe = false;

    if (has_existing) {
        if (builtin.os.tag == .windows) {
            const live_exe_rel = try std.fs.path.join(arena, &.{ install_basename, "bin", "zest.exe" });
            if (Io.Dir.rename(parent_handle, live_exe_rel, parent_handle, running_exe_name, io)) |_| {
                moved_running_exe = true;
            } else |_| {}
        }
        Io.Dir.rename(parent_handle, install_basename, parent_handle, backup_name, io) catch |err| {
            if (moved_running_exe) {
                const live_exe_rel = try std.fs.path.join(arena, &.{ install_basename, "bin", "zest.exe" });
                Io.Dir.rename(parent_handle, running_exe_name, parent_handle, live_exe_rel, io) catch {};
            }
            return err;
        };
    }

    Io.Dir.rename(parent_handle, source_rel_in_parent, parent_handle, install_basename, io) catch |err| {
        if (has_existing) {
            Io.Dir.rename(parent_handle, backup_name, parent_handle, install_basename, io) catch {};
            if (moved_running_exe) {
                const live_exe_rel = try std.fs.path.join(arena, &.{ install_basename, "bin", "zest.exe" });
                Io.Dir.rename(parent_handle, running_exe_name, parent_handle, live_exe_rel, io) catch {};
            }
        }
        return err;
    };

    if (has_existing) {
        parent_handle.deleteTree(io, backup_name) catch {};
    }
    if (moved_running_exe) {
        parent_handle.deleteFile(io, running_exe_name) catch {};
    }

    // Explicitly clean up staging and handles before `process.cleanExit(io)` (which
    // may exit without unwinding `defer`s in ReleaseFast).
    stage_handle.close(io);
    parent_handle.deleteTree(io, stage_name) catch {};
    stage_cleaned = true;
    parent_handle.close(io);
    parent_closed = true;

    try stdout_writer.interface.print("Updated Zest to {s} in {s}\n", .{ target_str, install_dir });
    try stdout_writer.interface.flush();
    return process.cleanExit(io);
}

// ============================================================================
// Unit Tests
// ============================================================================

test "parseSemVer parses valid versions and rejects malformed/injection strings" {
    const testing = std.testing;

    const v1 = try parseSemVer("0.1.2+zig.0.17.1");
    try testing.expectEqual(@as(u32, 0), v1.major);
    try testing.expectEqual(@as(u32, 1), v1.minor);
    try testing.expectEqual(@as(u32, 2), v1.patch);
    try testing.expectEqualStrings("zig.0.17.1", v1.build);

    const v2 = try parseSemVer("zest-0.2.0");
    try testing.expectEqual(@as(u32, 0), v2.major);
    try testing.expectEqual(@as(u32, 2), v2.minor);
    try testing.expectEqual(@as(u32, 0), v2.patch);

    const v3 = try parseSemVer("v1.10.3-rc.1");
    try testing.expectEqual(@as(u32, 1), v3.major);
    try testing.expectEqual(@as(u32, 10), v3.minor);
    try testing.expectEqual(@as(u32, 3), v3.patch);
    try testing.expectEqualStrings("rc.1", v3.pre);

    try testing.expectEqual(std.math.Order.lt, v1.order(v2));
    try testing.expectEqual(std.math.Order.gt, v2.order(v1));
    try testing.expectEqual(std.math.Order.lt, v3.order(try parseSemVer("1.10.3")));
    try testing.expectEqual(std.math.Order.lt, (try parseSemVer("1.0.0-alpha.2")).order(try parseSemVer("1.0.0-alpha.10")));

    const bad = [_][]const u8{
        "",
        "1.2",
        "1.2.3.4",
        "01.2.3",
        "1.2.3;rm -rf /",
        "1.2.3/../etc",
        "1.2.3-",
        "1.2.3+",
        "1.2.3-.rc1",
        "1.2.3-rc1.",
        "1.2.3+a.",
        "1.2.3+a+b",
        "1.2.3-01",
        "9999999999999999999999.0.0",
        "v",
        "zest-",
    };
    for (bad) |s| {
        try testing.expectError(error.InvalidSemVer, parseSemVer(s));
    }

    var long_ver_buf: [262]u8 = undefined;
    @memcpy(long_ver_buf[0..6], "1.2.3+");
    @memset(long_ver_buf[6..], 'a');
    try testing.expectError(error.InvalidVersion, parseSemVer(&long_ver_buf));

    const big_a = try parseSemVer("1.0.0-123456789012345678901");
    const big_b = try parseSemVer("1.0.0-123456789012345678902");
    const big_c = try parseSemVer("1.0.0-99999999999999999999");
    try testing.expectEqual(std.math.Order.lt, big_a.order(big_b));
    try testing.expectEqual(std.math.Order.gt, big_a.order(big_c));
}

test "resolveAsset maps supported targets and rejects unsupported ones" {
    const testing = std.testing;

    const lin = try resolveAsset(.linux, .x86_64);
    try testing.expectEqualStrings("x86_64-linux", lin.target);
    try testing.expectEqualStrings("tar.xz", lin.archive_ext);
    try testing.expectEqual(ArchiveFormat.tar_xz, lin.format);
    try testing.expectEqualStrings("SHA256SUMS-x86_64-linux.txt", lin.sums_name);

    const mac = try resolveAsset(.macos, .aarch64);
    try testing.expectEqualStrings("aarch64-macos", mac.target);
    try testing.expectEqualStrings("tar.xz", mac.archive_ext);
    try testing.expectEqual(ArchiveFormat.tar_xz, mac.format);

    const win = try resolveAsset(.windows, .x86_64);
    try testing.expectEqualStrings("x86_64-windows", win.target);
    try testing.expectEqualStrings("zip", win.archive_ext);
    try testing.expectEqual(ArchiveFormat.zip, win.format);

    try testing.expectError(error.UnsupportedPlatform, resolveAsset(.linux, .aarch64));
    try testing.expectError(error.UnsupportedPlatform, resolveAsset(.freebsd, .x86_64));
}

test "parseLatestReleaseTag extracts tag_name with std.json.Scanner and dupes into arena" {
    const testing = std.testing;

    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    const valid_json =
        \\{"url":"https://api.github.com/repos/phildrip/zest/releases/1","tag_name":"zest-0.2.0","name":"Zest 0.2.0"}
    ;
    const ver = try parseLatestReleaseTag(arena, valid_json);
    try testing.expectEqual(@as(u32, 0), ver.major);
    try testing.expectEqual(@as(u32, 2), ver.minor);
    try testing.expectEqual(@as(u32, 0), ver.patch);

    const nested_decoy =
        \\{"author":{"tag_name":"zest-9.9.9"},"tag_name":"v0.3.1"}
    ;
    const ver2 = try parseLatestReleaseTag(arena, nested_decoy);
    try testing.expectEqual(@as(u32, 0), ver2.major);
    try testing.expectEqual(@as(u32, 3), ver2.minor);
    try testing.expectEqual(@as(u32, 1), ver2.patch);

    // UAF check: zero/free input buffer immediately after parsing.
    const raw_json = try testing.allocator.dupe(u8, "{\"tag_name\":\"zest-0.2.0-rc.1+zig.0.17.1\"}");
    const parsed = try parseLatestReleaseTag(arena, raw_json);
    @memset(raw_json, 0);
    testing.allocator.free(raw_json);
    try testing.expectEqualStrings("rc.1", parsed.pre);
    try testing.expectEqualStrings("zig.0.17.1", parsed.build);

    // String value containing "tag_name" must not confuse key matching.
    const decoy_val = "{\"body\":\"tag_name\",\"tag_name\":\"zest-0.2.0\"}";
    const v_decoy = try parseLatestReleaseTag(arena, decoy_val);
    try testing.expectEqual(@as(u32, 0), v_decoy.major);
    try testing.expectEqual(@as(u32, 2), v_decoy.minor);

    // Escaped string in tag_name.
    const escaped = "{\"tag_name\":\"zest-\\u0030.2.0\"}";
    const v_esc = try parseLatestReleaseTag(arena, escaped);
    try testing.expectEqual(@as(u32, 0), v_esc.major);
    try testing.expectEqual(@as(u32, 2), v_esc.minor);

    try testing.expectError(error.InvalidReleaseJson, parseLatestReleaseTag(arena, "{}"));
    try testing.expectError(error.InvalidReleaseJson, parseLatestReleaseTag(arena, "[\"tag_name\",\"v1.0.0\"]"));
    try testing.expectError(error.InvalidSemVer, parseLatestReleaseTag(arena, "{\"tag_name\":\"nightly\"}"));
}

test "parseSha256Sums handles formats and rejects malformed, missing, or duplicate entries" {
    const testing = std.testing;

    const hex_upper = "0123456789ABCDEF0123456789ABCDEF0123456789ABCDEF0123456789ABCDEF";
    const hex_lower = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
    const hex_other = "fedcba9876543210fedcba9876543210fedcba9876543210fedcba9876543210";

    const sums1 = hex_upper ++ "  zest-0.2.0-x86_64-linux.tar.xz\n";
    try testing.expectEqualStrings(hex_lower, &(try parseSha256Sums(sums1, "zest-0.2.0-x86_64-linux.tar.xz")));

    const sums2 = hex_lower ++ " *./zest-0.2.0-x86_64-windows.zip\r\n";
    try testing.expectEqualStrings(hex_lower, &(try parseSha256Sums(sums2, "zest-0.2.0-x86_64-windows.zip")));

    try testing.expectError(error.ChecksumNotFound, parseSha256Sums(sums1, "other.tar.xz"));
    const traversal = hex_lower ++ "  ../evil.tar.xz\n";
    try testing.expectError(error.ChecksumNotFound, parseSha256Sums(traversal, "../evil.tar.xz"));
    try testing.expectError(error.InvalidChecksumFormat, parseSha256Sums("deadbeef  zest-0.2.0-x86_64-linux.tar.xz\n", "zest-0.2.0-x86_64-linux.tar.xz"));

    const dup_same = hex_lower ++ "  zest-0.2.0-x86_64-linux.tar.xz\n" ++ hex_lower ++ "  zest-0.2.0-x86_64-linux.tar.xz\n";
    try testing.expectError(error.AmbiguousChecksum, parseSha256Sums(dup_same, "zest-0.2.0-x86_64-linux.tar.xz"));

    const dup_conflict = hex_lower ++ "  zest-0.2.0-x86_64-linux.tar.xz\n" ++ hex_other ++ "  zest-0.2.0-x86_64-linux.tar.xz\n";
    try testing.expectError(error.AmbiguousChecksum, parseSha256Sums(dup_conflict, "zest-0.2.0-x86_64-linux.tar.xz"));
}

test "verifyFileSha256 verifies matching and rejects mismatched file digests" {
    const testing = std.testing;

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();

    const payload = "zest-update-sha256-payload";
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "artifact.bin", .data = payload });

    var digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(payload, &digest, .{});
    const expected_hex = std.fmt.bytesToHex(digest, .lower);

    try verifyFileSha256(testing.io, tmp.dir, "artifact.bin", expected_hex);

    var bad_hex = expected_hex;
    bad_hex[0] = if (bad_hex[0] == '0') '1' else '0';
    try testing.expectError(error.ChecksumMismatch, verifyFileSha256(testing.io, tmp.dir, "artifact.bin", bad_hex));
}

test "validateReleaseBaseUrl enforces https and rejects unsafe URLs" {
    const testing = std.testing;
    try testing.expectEqualStrings("https://github.com/phildrip/zest/releases/download", try validateReleaseBaseUrl("https://github.com/phildrip/zest/releases/download/"));
    try testing.expectError(error.InvalidReleaseUrl, validateReleaseBaseUrl("http://example.com/releases"));
    try testing.expectError(error.InvalidReleaseUrl, validateReleaseBaseUrl("file:///etc/passwd"));
    try testing.expectError(error.InvalidReleaseUrl, validateReleaseBaseUrl("-o/evil"));
    try testing.expectError(error.InvalidReleaseUrl, validateReleaseBaseUrl("https://example.com/bad path"));
    try testing.expectError(error.InvalidReleaseUrl, validateReleaseBaseUrl("https://example.com/\n"));
}

test "validateInstallDirWithHome and resolveCanonicalInstallDir reject dangerous paths and resolve relatives" {
    const testing = std.testing;

    const bad_dirs = [_][]const u8{
        "/",
        "\\",
        "C:",
        "C:\\",
        "/usr",
        "/usr/local",
        "/opt",
        "/opt/homebrew",
        "/home/alice",
        "/home/alice/.local",
        "/opt/zest/..",
        ".",
        "..",
    };
    for (bad_dirs) |d| {
        try testing.expectError(error.InvalidInstallDir, validateInstallDirWithHome(d, "/home/alice", null));
    }

    try testing.expect(!isDedicatedPrefixPath("/home/alice/zest/zest-out", "/home/alice", null));
    try testing.expect(!isDedicatedPrefixPath("/usr/local", "/home/alice", null));

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var real_buf: [std.fs.max_path_bytes]u8 = undefined;
    const tmp_real_len = try tmp.dir.realPath(testing.io, &real_buf);
    const tmp_real = real_buf[0..tmp_real_len];

    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    const rel_input = try std.fs.path.join(arena, &.{ tmp_real, "sub", "..", "my-zest" });
    const resolved = try resolveCanonicalInstallDir(arena, testing.io, rel_input, "/home/alice", null, true);
    try testing.expect(std.fs.path.isAbsolute(resolved));
    try testing.expectEqualStrings("my-zest", std.fs.path.basename(resolved));

    // Dry-run mode (create_parent = false) must NOT create nonexistent parent dirs on disk.
    const dry_input = try std.fs.path.join(arena, &.{ tmp_real, "nonexistent-parent", "my-zest" });
    const dry_resolved = try resolveCanonicalInstallDir(arena, testing.io, dry_input, "/home/alice", null, false);
    try testing.expect(std.fs.path.isAbsolute(dry_resolved));
    try testing.expectEqualStrings("my-zest", std.fs.path.basename(dry_resolved));
    try testing.expectError(error.FileNotFound, tmp.dir.access(testing.io, "nonexistent-parent", .{}));
}

test "parseArgs and renderDryRunJson" {
    const testing = std.testing;

    const act = parseArgs(&.{ "--dry-run", "--json", "--version", "0.2.0", "--install-dir", "/opt/zest", "--force" });
    switch (act) {
        .run => |opts| {
            try testing.expect(opts.dry_run);
            try testing.expect(opts.json);
            try testing.expect(opts.force);
            try testing.expectEqualStrings("0.2.0", opts.version.?);
            try testing.expectEqualStrings("/opt/zest", opts.install_dir.?);
        },
        else => return error.TestUnexpectedResult,
    }

    try testing.expectEqual(CliAction.help, parseArgs(&.{"-h"}));
    try testing.expectEqual(CliAction{ .missing_value = "--version" }, parseArgs(&.{"--version"}));
    try testing.expectEqual(CliAction{ .invalid_flag = "--bogus" }, parseArgs(&.{"--bogus"}));

    var aw: Io.Writer.Allocating = .init(testing.allocator);
    defer aw.deinit();
    try renderDryRunJson(.{
        .current_version = "0.1.2",
        .target_version = "0.2.0",
        .update_available = true,
        .target = "x86_64-linux",
        .asset_name = "zest-0.2.0-x86_64-linux.tar.xz",
        .asset_url = "https://github.com/phildrip/zest/releases/download/zest-0.2.0/zest-0.2.0-x86_64-linux.tar.xz",
        .sha256_url = "https://github.com/phildrip/zest/releases/download/zest-0.2.0/SHA256SUMS-x86_64-linux.txt",
        .install_dir = "/opt/zest",
    }, &aw.writer);
    try testing.expect(mem.indexOf(u8, aw.written(), "\"update_available\":true") != null);
    try testing.expect(mem.indexOf(u8, aw.written(), "\"target_version\":\"0.2.0\"") != null);
}
