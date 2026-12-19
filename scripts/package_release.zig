//! Pure-Zig/Zest release packager for Zest v0.1.0+ release archives
//! (`x86_64-linux`, `aarch64-macos` `.tar.xz`, and `x86_64-windows` `.zip`).
//!
//! Stages a self-contained `zest-<version>-<target>/` tree containing:
//!   - POSIX: `bin/zest` (mode `0o755`) + relative symlink `bin/zig -> zest`
//!   - Windows: `bin/zest.exe` + `bin/zig.exe` (drop-in Zig CLI compatibility without symlinks)
//!   - `lib/zig/` (standard library, compiler JIT tools, and `init` / `init-zest` templates,
//!                 mirroring `build.zig`'s cache/testdata exclusions)
//!   - `docs/`    (Diataxis user & reference documentation)
//!   - `LICENSE` and `README.md`
//!
//! Compresses the staged directory into `zest-<version>-<target>.tar.xz` (POSIX) or
//! `zest-<version>-<target>.zip` (Windows) and computes `SHA256SUMS.txt` in pure Zig via
//! streaming `std.crypto.hash.sha2.Sha256` (zero whole-file allocation).

const std = @import("std");
const builtin = @import("builtin");
const Allocator = std.mem.Allocator;
const Io = std.Io;
const Dir = Io.Dir;
const Sha256 = std.crypto.hash.sha2.Sha256;

/// Directory names skipped during recursive staging of `lib/` and `docs/`.
const excluded_dir_names = [_][]const u8{
    ".zig-cache",
    "zest-out",
    "zig-out",
    ".git",
};

/// File extensions excluded from `lib/zig/` (mirrors `build.zig:165-184`).
const excluded_lib_extensions = [_][]const u8{
    ".expect",
    ".input",
    ".lzma",
    ".xz",
    ".tzif",
    ".tar",
    ".zip",
    ".idx",
    ".pack",
};

/// Exact file basenames excluded from `lib/zig/` (mirrors `build.zig:182-184`).
const excluded_lib_basenames = [_][]const u8{
    "README.md",
};

/// File suffixes under `lib/zig/` written as 0-byte blank files (mirrors `build.zig:185-187`).
///
/// Zig's stdlib and `compiler_rt` contain `@import(".../test.zig")` references that ZIR/AstGen
/// resolves during clean-room builds; omitting them causes `FileNotFound`, while writing 0-byte
/// stubs avoids shipping megabytes of stdlib test sources.
const blank_lib_extensions = [_][]const u8{
    "test.zig",
};

/// Parsed command-line configuration for `package_release`.
pub const Config = struct {
    /// Explicit release version string (e.g. `"0.1.0"`). Must not contain `/`, `\`, `..`,
    /// whitespace, or `+` (GitHub Releases rewrites `+` to `.`, breaking `SHA256SUMS.txt`).
    /// When `null`, queried live from `<compiler> version` with `+...` build metadata stripped.
    version: ?[]const u8 = null,
    /// Target platform triple embedded in the archive name (default `"x86_64-linux"`).
    target: []const u8 = "x86_64-linux",
    /// Path to the compiled Zest compiler binary to package as `bin/zest`.
    compiler: []const u8 = "zest-out/bin/zest",
    /// Path to the repository root containing `lib/`, `docs/`, `LICENSE`, and `README.md`.
    repo_root: []const u8 = ".",
    /// Output directory where the tarball and `SHA256SUMS.txt` are written.
    out_dir: []const u8 = "zest-out/release",
    /// Compression level passed to `xz` (`0..9`, default `6`).
    xz_level: u4 = 6,
    /// Maximum worker threads passed to `xz -T<N>` (default `6`, matching the 6-core cap).
    xz_threads: u8 = 6,
    /// Keep the uncompressed staging directory alongside the tarball when `true`.
    keep_staging: bool = false,
    /// Print CLI help and exit cleanly when `true`.
    help: bool = false,
};

/// Errors returned while parsing and validating CLI arguments.
pub const ParseError = error{
    MissingValue,
    EmptyValue,
    InvalidIdentifier,
    InvalidNumber,
    UnknownOption,
};

/// Release archive container format selected from the target triple.
pub const ArchiveFormat = enum {
    tar_xz,
    zip,

    /// File extension including leading dot (`".tar.xz"` or `".zip"`).
    pub fn extension(self: ArchiveFormat) []const u8 {
        return switch (self) {
            .tar_xz => ".tar.xz",
            .zip => ".zip",
        };
    }
};

/// Returns `true` iff `target` targets Windows (e.g. `"x86_64-windows"` or `"x86_64-windows-gnu"`).
pub fn isWindowsTarget(target: []const u8) bool {
    return std.mem.indexOf(u8, target, "windows") != null;
}

/// Returns the canonical release archive format for `target` (`.zip` for Windows, `.tar_xz` for Linux/macOS).
pub fn archiveFormatForTarget(target: []const u8) ArchiveFormat {
    return if (isWindowsTarget(target)) .zip else .tar_xz;
}

/// Validates a path-segment identifier (`--version` or `--target`) used in archive names.
///
/// Rejects empty strings, path traversal (`..`, `/`, `\`), whitespace, and `+` because
/// GitHub Releases rewrites `+` to `.` in uploaded asset filenames, which would break
/// `sha256sum -c SHA256SUMS.txt`.
pub fn isValidReleaseComponent(s: []const u8) bool {
    if (s.len == 0) return false;
    if (std.mem.indexOf(u8, s, "..") != null) return false;
    for (s) |c| {
        switch (c) {
            '/', '\\', '+', ' ', '\t', '\r', '\n' => return false,
            else => if (c < 0x20 or c == 0x7f) return false,
        }
    }
    return true;
}

/// Strips SemVer `+build` metadata (e.g. `0.1.0+zig.0.17.1` -> `0.1.0`) so default
/// auto-queried version strings never introduce `+` into release asset filenames.
pub fn stripBuildMetadata(ver: []const u8) []const u8 {
    if (std.mem.indexOfScalar(u8, ver, '+')) |idx| {
        return ver[0..idx];
    }
    return ver;
}

/// Returns `true` iff `c` is a POSIX or Windows path separator (`'/'` or `'\\'`).
fn isAnyPathSep(c: u8) bool {
    return c == '/' or c == '\\';
}

/// Returns `true` if normalized path `child` equals `parent` or resides strictly inside `parent`,
/// treating both `'/'` and `'\\'` as path separators. When `case_insensitive` is `true`
/// (Windows hosts), compares ASCII letters case-insensitively.
pub fn isPathInsideEx(child: []const u8, parent: []const u8, case_insensitive: bool) bool {
    const norm_child = std.mem.trimEnd(u8, child, "/\\");
    const norm_parent = std.mem.trimEnd(u8, parent, "/\\");
    if (norm_parent.len == 0) return true;
    if (norm_child.len < norm_parent.len) return false;

    for (norm_parent, 0..) |pc, i| {
        const cc = norm_child[i];
        if (isAnyPathSep(pc) and isAnyPathSep(cc)) continue;
        if (case_insensitive) {
            if (std.ascii.toLower(pc) != std.ascii.toLower(cc)) return false;
        } else {
            if (pc != cc) return false;
        }
    }
    if (norm_child.len == norm_parent.len) return true;
    return isAnyPathSep(norm_child[norm_parent.len]);
}

/// Returns `true` if normalized path `child` equals `parent` or resides strictly inside `parent`.
///
/// Used to reject `--out-dir` pointing inside `<repo-root>/lib` or `<repo-root>/docs`,
/// which would otherwise cause self-recursive directory staging on both POSIX and Windows.
pub fn isPathInside(child: []const u8, parent: []const u8) bool {
    return isPathInsideEx(child, parent, builtin.os.tag == .windows);
}

/// Parses and validates `argv[1..]` into a `Config`.
///
/// Pure function with zero allocations so unit tests can exercise all flag and validation
/// paths directly.
pub fn parseArgs(args: []const []const u8) ParseError!Config {
    var cfg: Config = .{};
    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const arg = args[i];
        if (std.mem.eql(u8, arg, "-h") or std.mem.eql(u8, arg, "--help")) {
            cfg.help = true;
        } else if (std.mem.eql(u8, arg, "--keep-staging")) {
            cfg.keep_staging = true;
        } else if (std.mem.eql(u8, arg, "--version")) {
            i += 1;
            if (i >= args.len) return error.MissingValue;
            if (args[i].len == 0) return error.EmptyValue;
            if (!isValidReleaseComponent(args[i])) return error.InvalidIdentifier;
            cfg.version = args[i];
        } else if (std.mem.eql(u8, arg, "--target")) {
            i += 1;
            if (i >= args.len) return error.MissingValue;
            if (args[i].len == 0) return error.EmptyValue;
            if (!isValidReleaseComponent(args[i])) return error.InvalidIdentifier;
            cfg.target = args[i];
        } else if (std.mem.eql(u8, arg, "--compiler") or std.mem.eql(u8, arg, "--zest-bin")) {
            i += 1;
            if (i >= args.len) return error.MissingValue;
            if (args[i].len == 0) return error.EmptyValue;
            cfg.compiler = args[i];
        } else if (std.mem.eql(u8, arg, "--repo-root")) {
            i += 1;
            if (i >= args.len) return error.MissingValue;
            if (args[i].len == 0) return error.EmptyValue;
            cfg.repo_root = args[i];
        } else if (std.mem.eql(u8, arg, "--out-dir")) {
            i += 1;
            if (i >= args.len) return error.MissingValue;
            if (args[i].len == 0) return error.EmptyValue;
            cfg.out_dir = args[i];
        } else if (std.mem.eql(u8, arg, "--xz-level")) {
            i += 1;
            if (i >= args.len) return error.MissingValue;
            const parsed = std.fmt.parseInt(u4, args[i], 10) catch return error.InvalidNumber;
            if (parsed > 9) return error.InvalidNumber;
            cfg.xz_level = parsed;
        } else if (std.mem.eql(u8, arg, "--xz-threads")) {
            i += 1;
            if (i >= args.len) return error.MissingValue;
            const parsed = std.fmt.parseInt(u8, args[i], 10) catch return error.InvalidNumber;
            if (parsed == 0) return error.InvalidNumber;
            cfg.xz_threads = parsed;
        } else {
            return error.UnknownOption;
        }
    }
    return cfg;
}

/// Returns `true` if a directory entry under `lib/` (when `apply_lib_ext_filter == true`)
/// or `docs/` should be excluded from the release tarball.
pub fn shouldExcludeEntry(name: []const u8, kind: Io.File.Kind, apply_lib_ext_filter: bool) bool {
    if (kind == .directory) {
        for (excluded_dir_names) |excluded| {
            if (std.mem.eql(u8, name, excluded)) return true;
        }
        return false;
    }
    if (apply_lib_ext_filter) {
        for (excluded_lib_basenames) |base| {
            if (std.mem.eql(u8, name, base)) return true;
        }
        for (excluded_lib_extensions) |ext| {
            if (std.mem.endsWith(u8, name, ext)) return true;
        }
    }
    return false;
}

/// Returns `true` if a file under `lib/` should be staged as an empty 0-byte stub
/// rather than copied in full (mirrors `build.zig`'s `.blank_extensions = &.{ "test.zig" }`).
pub fn shouldBlankEntry(name: []const u8, kind: Io.File.Kind, apply_lib_ext_filter: bool) bool {
    if (!apply_lib_ext_filter or kind != .file) return false;
    for (blank_lib_extensions) |ext| {
        if (std.mem.endsWith(u8, name, ext)) return true;
    }
    return false;
}

/// Formats a standard GNU `sha256sum`-compatible line (`<64-lowercase-hex>  <filename>\n`).
///
/// The two spaces between the digest and filename are required by `sha256sum -c`.
pub fn formatSha256SumsLine(
    allocator: Allocator,
    digest: [Sha256.digest_length]u8,
    filename: []const u8,
) Allocator.Error![]u8 {
    const hex = std.fmt.bytesToHex(digest, .lower);
    return std.fmt.allocPrint(allocator, "{s}  {s}\n", .{ hex, filename });
}

/// Computes the SHA-256 digest of `file` by streaming 64 KiB chunks into `Sha256`.
///
/// Streaming keeps memory usage constant (`O(1)`) even on multi-hundred-megabyte tarballs.
pub fn hashFileSha256(io: Io, dir: Dir, sub_path: []const u8) !struct {
    digest: [Sha256.digest_length]u8,
    size_bytes: u64,
} {
    var file = try dir.openFile(io, sub_path, .{});
    defer file.close(io);

    var hasher = Sha256.init(.{});
    var buf: [64 * 1024]u8 = undefined;
    var total_bytes: u64 = 0;

    while (true) {
        const n = file.readStreaming(io, &.{&buf}) catch |err| switch (err) {
            error.EndOfStream => break,
            else => return err,
        };
        if (n == 0) break;
        hasher.update(buf[0..n]);
        total_bytes += n;
    }

    var digest: [Sha256.digest_length]u8 = undefined;
    hasher.final(&digest);
    return .{ .digest = digest, .size_bytes = total_bytes };
}

/// Recursively copies `src_dir` into `dst_dir`, pruning excluded directories before descending.
///
/// Preserves regular files and symlinks while skipping build caches and test fixtures.
fn copyTreeFiltered(
    io: Io,
    src_dir: Dir,
    dst_dir: Dir,
    apply_lib_ext_filter: bool,
) !usize {
    var copied_files: usize = 0;
    var iter = src_dir.iterate();
    while (try iter.next(io)) |entry| {
        if (shouldExcludeEntry(entry.name, entry.kind, apply_lib_ext_filter)) continue;

        switch (entry.kind) {
            .directory => {
                var child_src = try src_dir.openDir(io, entry.name, .{ .iterate = true });
                defer child_src.close(io);
                var child_dst = try dst_dir.createDirPathOpen(io, entry.name, .{});
                defer child_dst.close(io);
                copied_files += try copyTreeFiltered(io, child_src, child_dst, apply_lib_ext_filter);
            },
            .file => {
                if (shouldBlankEntry(entry.name, entry.kind, apply_lib_ext_filter)) {
                    try dst_dir.writeFile(io, .{ .sub_path = entry.name, .data = "" });
                } else {
                    try src_dir.copyFile(entry.name, dst_dir, entry.name, io, .{});
                }
                copied_files += 1;
            },
            .sym_link => {
                var link_buf: [Dir.max_path_bytes]u8 = undefined;
                const link_len = try src_dir.readLink(io, entry.name, &link_buf);
                try dst_dir.symLink(io, link_buf[0..link_len], entry.name, .{});
                copied_files += 1;
            },
            else => {},
        }
    }
    return copied_files;
}

/// Summary statistics returned by `stageReleaseDir`.
pub const StageStats = struct {
    lib_files: usize,
    docs_files: usize,
};

/// Stages the complete `zest-<version>-<target>/` layout inside `stage_dir`.
///
/// For POSIX targets (`is_windows == false`), writes `bin/zest` (explicitly mode `0o755`
/// on POSIX hosts) and a relative symlink `bin/zig -> zest`. For Windows targets
/// (`is_windows == true`), writes `bin/zest.exe` and `bin/zig.exe` so ZIP extraction
/// works without requiring Windows developer-mode symlink privileges. Separated from
/// archive creation so unit tests can verify exact layout, permissions, and exclusions.
pub fn stageReleaseDir(
    io: Io,
    repo_dir: Dir,
    compiler_dir: Dir,
    compiler_sub_path: []const u8,
    stage_dir: Dir,
    is_windows: bool,
) !StageStats {
    // 1. bin/zest(+zig) or bin/zest.exe(+zig.exe)
    var bin_dir = try stage_dir.createDirPathOpen(io, "bin", .{});
    defer bin_dir.close(io);

    if (is_windows) {
        try compiler_dir.copyFile(compiler_sub_path, bin_dir, "zest.exe", io, .{});
        try compiler_dir.copyFile(compiler_sub_path, bin_dir, "zig.exe", io, .{});
    } else {
        try compiler_dir.copyFile(compiler_sub_path, bin_dir, "zest", io, .{});
        if (builtin.os.tag != .windows) {
            var zest_file = try bin_dir.openFile(io, "zest", .{});
            defer zest_file.close(io);
            try zest_file.setPermissions(io, Io.File.Permissions.fromMode(0o755));
        }
        try bin_dir.symLink(io, "zest", "zig", .{});
    }

    // 2. lib/zig/ (excluding build caches, testdata fixtures, and lib-internal README.md/test.zig)
    var src_lib = try repo_dir.openDir(io, "lib", .{ .iterate = true });
    defer src_lib.close(io);
    var dst_lib = try stage_dir.createDirPathOpen(io, "lib/zig", .{});
    defer dst_lib.close(io);
    const lib_files = try copyTreeFiltered(io, src_lib, dst_lib, true);

    // 3. docs/
    var src_docs = try repo_dir.openDir(io, "docs", .{ .iterate = true });
    defer src_docs.close(io);
    var dst_docs = try stage_dir.createDirPathOpen(io, "docs", .{});
    defer dst_docs.close(io);
    const docs_files = try copyTreeFiltered(io, src_docs, dst_docs, false);

    // 4. Top-level LICENSE and README.md
    try repo_dir.copyFile("LICENSE", stage_dir, "LICENSE", io, .{});
    try repo_dir.copyFile("README.md", stage_dir, "README.md", io, .{});

    return .{
        .lib_files = lib_files,
        .docs_files = docs_files,
    };
}

/// Queries `<compiler> version` and returns the trimmed version string with `+...`
/// build metadata stripped so archive filenames remain GitHub-Releases safe.
fn queryCompilerVersion(gpa: Allocator, io: Io, compiler_path: []const u8) ![]u8 {
    const res = try std.process.run(gpa, io, .{
        .argv = &.{ compiler_path, "version" },
        .stdout_limit = .limited(4096),
        .stderr_limit = .limited(4096),
    });
    defer gpa.free(res.stdout);
    defer gpa.free(res.stderr);

    switch (res.term) {
        .exited => |code| if (code != 0) {
            std.debug.print("error: `{s} version` failed (exit {d}): {s}\n", .{ compiler_path, code, res.stderr });
            return error.CompilerVersionFailed;
        },
        else => return error.CompilerVersionFailed,
    }

    const trimmed = std.mem.trim(u8, res.stdout, " \t\r\n");
    const clean = stripBuildMetadata(trimmed);
    if (!isValidReleaseComponent(clean)) return error.CompilerVersionFailed;
    return gpa.dupe(u8, clean);
}

const usage =
    \\Usage: zest run scripts/package_release.zig -- [options]
    \\
    \\Stages and packages a self-contained Zest release tarball (.tar.xz) and
    \\pure-Zig SHA256SUMS.txt.
    \\
    \\Options:
    \\  --version <ver>      Release version string without '+' (default: `<compiler> version` stripped)
    \\  --target <triple>    Target triple (default: x86_64-linux)
    \\  --compiler <path>    Path to Zest binary (alias: --zest-bin; default: zest-out/bin/zest)
    \\  --repo-root <path>   Repository root (default: .)
    \\  --out-dir <path>     Output directory (default: zest-out/release)
    \\  --xz-level <0..9>    xz compression level (default: 6)
    \\  --xz-threads <N>     xz thread cap (default: 6)
    \\  --keep-staging       Keep uncompressed staging directory after archiving
    \\  -h, --help           Show this help and exit
    \\
;

/// CLI entry point for building a Zest release tarball and `SHA256SUMS.txt`.
pub fn main(init: std.process.Init) !u8 {
    const arena = init.arena.allocator();
    const gpa = init.gpa;
    const io = init.io;

    const raw_args = try init.minimal.args.toSlice(arena);
    const args = if (raw_args.len > 1) raw_args[1..] else &.{};

    const cfg = parseArgs(args) catch |err| {
        std.debug.print("error: invalid arguments ({t})\n\n{s}", .{ err, usage });
        return 2;
    };
    if (cfg.help) {
        std.debug.print("{s}", .{usage});
        return 0;
    }

    const version = if (cfg.version) |v|
        try arena.dupe(u8, v)
    else
        try queryCompilerVersion(arena, io, cfg.compiler);

    const is_windows = isWindowsTarget(cfg.target);
    const fmt = archiveFormatForTarget(cfg.target);
    const release_name = try std.fmt.allocPrint(arena, "zest-{s}-{s}", .{ version, cfg.target });
    const archive_name = try std.fmt.allocPrint(arena, "{s}{s}", .{ release_name, fmt.extension() });

    var repo_dir = try Dir.cwd().openDir(io, cfg.repo_root, .{});
    defer repo_dir.close(io);

    // Guard against self-recursive staging BEFORE creating `--out-dir` so a rejected path
    // never leaves an empty directory inside `repo_root/lib` or `repo_root/docs`.
    const cwd_abs = try Dir.cwd().realPathFileAlloc(io, ".", arena);
    const out_abs = try std.fs.path.resolve(arena, &.{ cwd_abs, cfg.out_dir });
    const lib_abs = try repo_dir.realPathFileAlloc(io, "lib", arena);
    const docs_abs = try repo_dir.realPathFileAlloc(io, "docs", arena);
    if (isPathInside(out_abs, lib_abs) or isPathInside(out_abs, docs_abs)) {
        std.debug.print("error: --out-dir ({s}) must not reside inside repo lib/ or docs/\n", .{out_abs});
        return 2;
    }

    var out_dir = try Dir.cwd().createDirPathOpen(io, cfg.out_dir, .{});
    defer out_dir.close(io);

    // Clean any stale staging directory from a previous run so symlinks and files are fresh.
    out_dir.deleteTree(io, release_name) catch {};

    // Scope `stage_dir` so its file descriptor is closed before archiving and `deleteTree` run.
    const stats = blk: {
        var stage_dir = try out_dir.createDirPathOpen(io, release_name, .{});
        defer stage_dir.close(io);

        std.debug.print("Staging {s} into {s}/{s}...\n", .{ release_name, cfg.out_dir, release_name });
        break :blk try stageReleaseDir(io, repo_dir, Dir.cwd(), cfg.compiler, stage_dir, is_windows);
    };
    if (is_windows) {
        std.debug.print(
            "Staged bin/zest.exe + bin/zig.exe, {d} lib/zig files, {d} docs files, LICENSE, README.md.\n",
            .{ stats.lib_files, stats.docs_files },
        );
    } else {
        std.debug.print(
            "Staged bin/zest (0o755) + bin/zig -> zest, {d} lib/zig files, {d} docs files, LICENSE, README.md.\n",
            .{ stats.lib_files, stats.docs_files },
        );
    }

    const archive_path = try std.fmt.allocPrint(arena, "{s}/{s}", .{ cfg.out_dir, archive_name });
    switch (fmt) {
        .tar_xz => {
            const tar_name = try std.fmt.allocPrint(arena, "{s}.tar", .{release_name});
            const tar_path = try std.fmt.allocPrint(arena, "{s}/{s}", .{ cfg.out_dir, tar_name });
            // Remove any stale `.tar` or `.tar.xz` before archiving; two-step `tar` + `xz`
            // is portable across both GNU tar (Linux) and Apple bsdtar (macOS), whereas
            // `tar -I "xz -T..."` fails on Apple bsdtar.
            out_dir.deleteFile(io, tar_name) catch {};
            out_dir.deleteFile(io, archive_name) catch {};
            errdefer out_dir.deleteFile(io, tar_name) catch {};

            const xz_threads_flag = try std.fmt.allocPrint(arena, "-T{d}", .{cfg.xz_threads});
            const xz_level_flag = try std.fmt.allocPrint(arena, "-{d}", .{cfg.xz_level});
            std.debug.print("Archiving {s} (tar + xz {s} {s})...\n", .{ archive_path, xz_threads_flag, xz_level_flag });

            const tar_res = try std.process.run(gpa, io, .{
                .argv = &.{ "tar", "-cf", tar_path, "-C", cfg.out_dir, release_name },
                .stdout_limit = .limited(64 * 1024),
                .stderr_limit = .limited(64 * 1024),
            });
            defer gpa.free(tar_res.stdout);
            defer gpa.free(tar_res.stderr);
            switch (tar_res.term) {
                .exited => |code| if (code != 0) {
                    out_dir.deleteFile(io, tar_name) catch {};
                    std.debug.print("error: tar failed (exit {d}): {s}\n", .{ code, tar_res.stderr });
                    return 1;
                },
                else => {
                    out_dir.deleteFile(io, tar_name) catch {};
                    std.debug.print("error: tar terminated abnormally\n", .{});
                    return 1;
                },
            }

            const xz_res = try std.process.run(gpa, io, .{
                .argv = &.{ "xz", xz_threads_flag, xz_level_flag, "-f", tar_path },
                .stdout_limit = .limited(64 * 1024),
                .stderr_limit = .limited(64 * 1024),
            });
            defer gpa.free(xz_res.stdout);
            defer gpa.free(xz_res.stderr);
            switch (xz_res.term) {
                .exited => |code| if (code != 0) {
                    out_dir.deleteFile(io, tar_name) catch {};
                    std.debug.print("error: xz failed (exit {d}): {s}\n", .{ code, xz_res.stderr });
                    return 1;
                },
                else => {
                    out_dir.deleteFile(io, tar_name) catch {};
                    std.debug.print("error: xz terminated abnormally\n", .{});
                    return 1;
                },
            }
        },
        .zip => {
            // Remove any stale zip so `zip` / `bsdtar` never appends into an old archive.
            out_dir.deleteFile(io, archive_name) catch {};
            std.debug.print("Archiving {s} (zip)...\n", .{archive_path});
            const zip_res = if (builtin.os.tag == .windows)
                // Windows 10/11 & GitHub Actions `windows-latest` ship `bsdtar` supporting `-a` (.zip).
                try std.process.run(gpa, io, .{
                    .argv = &.{ "tar", "-a", "-cf", archive_path, "-C", cfg.out_dir, release_name },
                    .stdout_limit = .limited(64 * 1024),
                    .stderr_limit = .limited(64 * 1024),
                })
            else
                try std.process.run(gpa, io, .{
                    .argv = &.{ "zip", "-rq", archive_name, release_name },
                    .cwd = .{ .path = cfg.out_dir },
                    .stdout_limit = .limited(64 * 1024),
                    .stderr_limit = .limited(64 * 1024),
                });
            defer gpa.free(zip_res.stdout);
            defer gpa.free(zip_res.stderr);
            switch (zip_res.term) {
                .exited => |code| if (code != 0) {
                    std.debug.print("error: zip archive failed (exit {d}): {s}\n", .{ code, zip_res.stderr });
                    return 1;
                },
                else => {
                    std.debug.print("error: zip archive terminated abnormally\n", .{});
                    return 1;
                },
            }
        },
    }

    // Stream-hash the resulting archive in pure Zig and write SHA256SUMS.txt.
    const hash_info = try hashFileSha256(io, out_dir, archive_name);
    const sums_line = try formatSha256SumsLine(arena, hash_info.digest, archive_name);
    try out_dir.writeFile(io, .{
        .sub_path = "SHA256SUMS.txt",
        .data = sums_line,
    });

    if (!cfg.keep_staging) {
        try out_dir.deleteTree(io, release_name);
    }

    const size_mib = @as(f64, @floatFromInt(hash_info.size_bytes)) / (1024.0 * 1024.0);
    std.debug.print("Created {s} ({d} bytes, {d:.2} MiB)\n", .{ archive_path, hash_info.size_bytes, size_mib });
    std.debug.print("SHA256SUMS.txt: {s}", .{sums_line});
    return 0;
}

// ============================================================================
// Unit Tests
// ============================================================================

test "parseArgs defaults, overrides, and invalid input rejection" {
    const def = try parseArgs(&.{});
    try std.testing.expectEqual(@as(?[]const u8, null), def.version);
    try std.testing.expectEqualStrings("x86_64-linux", def.target);
    try std.testing.expectEqualStrings("zest-out/bin/zest", def.compiler);
    try std.testing.expectEqualStrings("zest-out/release", def.out_dir);
    try std.testing.expectEqual(@as(u4, 6), def.xz_level);
    try std.testing.expectEqual(@as(u8, 6), def.xz_threads);
    try std.testing.expect(!def.keep_staging);

    const custom = try parseArgs(&.{
        "--version",      "0.1.0",
        "--target",       "x86_64-linux",
        "--zest-bin",     "/opt/zest/bin/zig",
        "--repo-root",    "/src/zest",
        "--out-dir",      "/out/release",
        "--xz-level",     "3",
        "--xz-threads",   "4",
        "--keep-staging",
    });
    try std.testing.expectEqualStrings("0.1.0", custom.version.?);
    try std.testing.expectEqualStrings("/opt/zest/bin/zig", custom.compiler);
    try std.testing.expectEqualStrings("/src/zest", custom.repo_root);
    try std.testing.expectEqualStrings("/out/release", custom.out_dir);
    try std.testing.expectEqual(@as(u4, 3), custom.xz_level);
    try std.testing.expectEqual(@as(u8, 4), custom.xz_threads);
    try std.testing.expect(custom.keep_staging);

    // Missing values & empty strings
    try std.testing.expectError(error.MissingValue, parseArgs(&.{"--version"}));
    try std.testing.expectError(error.EmptyValue, parseArgs(&.{ "--version", "" }));
    try std.testing.expectError(error.EmptyValue, parseArgs(&.{ "--target", "" }));
    try std.testing.expectError(error.EmptyValue, parseArgs(&.{ "--out-dir", "" }));
    try std.testing.expectError(error.EmptyValue, parseArgs(&.{ "--repo-root", "" }));
    try std.testing.expectError(error.EmptyValue, parseArgs(&.{ "--compiler", "" }));
    try std.testing.expectError(error.EmptyValue, parseArgs(&.{ "--zest-bin", "" }));

    // Path traversal, whitespace, and '+' rejection on version/target
    try std.testing.expectError(error.InvalidIdentifier, parseArgs(&.{ "--version", "0.1.0+zig.0.17.1" }));
    try std.testing.expectError(error.InvalidIdentifier, parseArgs(&.{ "--version", "../evil" }));
    try std.testing.expectError(error.InvalidIdentifier, parseArgs(&.{ "--version", "a/b" }));
    try std.testing.expectError(error.InvalidIdentifier, parseArgs(&.{ "--version", "a\\b" }));
    try std.testing.expectError(error.InvalidIdentifier, parseArgs(&.{ "--version", "0.1.0 alpha" }));
    try std.testing.expectError(error.InvalidIdentifier, parseArgs(&.{ "--target", "x86_64/linux" }));
    try std.testing.expectError(error.InvalidIdentifier, parseArgs(&.{ "--target", "x86_64+linux" }));
    try std.testing.expectError(error.InvalidIdentifier, parseArgs(&.{ "--target", ".." }));

    // Numeric & unknown flag validation
    try std.testing.expectError(error.InvalidNumber, parseArgs(&.{ "--xz-level", "10" }));
    try std.testing.expectError(error.InvalidNumber, parseArgs(&.{ "--xz-threads", "0" }));
    try std.testing.expectError(error.UnknownOption, parseArgs(&.{"--bogus"}));
}

test "stripBuildMetadata and isPathInside helpers" {
    try std.testing.expectEqualStrings("0.1.0", stripBuildMetadata("0.1.0+zig.0.17.1"));
    try std.testing.expectEqualStrings("0.1.0-dev.185", stripBuildMetadata("0.1.0-dev.185+zig.0.17.1.00fa46f8c"));
    try std.testing.expectEqualStrings("0.1.0", stripBuildMetadata("0.1.0"));

    try std.testing.expect(isPathInside("/repo/lib", "/repo/lib"));
    try std.testing.expect(isPathInside("/repo/lib/sub/out", "/repo/lib"));
    try std.testing.expect(isPathInside("/repo/docs/out", "/repo/docs/"));
    try std.testing.expect(!isPathInside("/repo/library", "/repo/lib"));
    try std.testing.expect(!isPathInside("/repo/out", "/repo/lib"));

    // Windows backslash paths & case-insensitive matching
    try std.testing.expect(isPathInsideEx("C:\\repo\\lib\\out", "C:\\repo\\lib", true));
    try std.testing.expect(isPathInsideEx("c:\\Repo\\Lib\\sub", "C:\\repo\\lib\\", true));
    try std.testing.expect(isPathInsideEx("C:\\repo\\lib", "C:\\repo\\lib", true));
    try std.testing.expect(!isPathInsideEx("C:\\repo\\lib2", "C:\\repo\\lib", true));
    try std.testing.expect(!isPathInsideEx("C:\\repo\\out", "C:\\repo\\lib", true));
}

test "shouldExcludeEntry mirrors build.zig exclusions" {
    try std.testing.expect(shouldExcludeEntry(".zig-cache", .directory, true));
    try std.testing.expect(shouldExcludeEntry("zest-out", .directory, true));
    try std.testing.expect(shouldExcludeEntry("zig-out", .directory, true));
    try std.testing.expect(shouldExcludeEntry(".git", .directory, false));
    try std.testing.expect(!shouldExcludeEntry("std", .directory, true));
    try std.testing.expect(!shouldExcludeEntry("init-zest", .directory, true));

    // All build.zig excluded extensions & basenames inside lib/
    try std.testing.expect(shouldExcludeEntry("sample.expect", .file, true));
    try std.testing.expect(shouldExcludeEntry("sample.input", .file, true));
    try std.testing.expect(shouldExcludeEntry("fixture.lzma", .file, true));
    try std.testing.expect(shouldExcludeEntry("fixture.xz", .file, true));
    try std.testing.expect(shouldExcludeEntry("UTC.tzif", .file, true));
    try std.testing.expect(shouldExcludeEntry("archive.tar", .file, true));
    try std.testing.expect(shouldExcludeEntry("archive.zip", .file, true));
    try std.testing.expect(shouldExcludeEntry("objects.idx", .file, true));
    try std.testing.expect(shouldExcludeEntry("objects.pack", .file, true));
    try std.testing.expect(shouldExcludeEntry("README.md", .file, true));
    // `test.zig` / `*_test.zig` must NOT be excluded (causes clean-room FileNotFound in std/compiler_rt);
    // instead they are blanked to 0-byte stubs, mirroring `build.zig`'s `.blank_extensions`.
    try std.testing.expect(!shouldExcludeEntry("test.zig", .file, true));
    try std.testing.expect(shouldBlankEntry("test.zig", .file, true));
    try std.testing.expect(shouldBlankEntry("udivmodti4_test.zig", .file, true));
    try std.testing.expect(!shouldBlankEntry("test.zig", .file, false));
    try std.testing.expect(!shouldBlankEntry("zest.zig", .file, true));

    // Not excluded in docs/ (apply_lib_ext_filter == false) or normal lib sources
    try std.testing.expect(!shouldExcludeEntry("README.md", .file, false));
    try std.testing.expect(!shouldExcludeEntry("sample.expect", .file, false));
    try std.testing.expect(!shouldExcludeEntry("zest.zig", .file, true));
    try std.testing.expect(!shouldExcludeEntry("slot_map.zest", .file, true));
}

test "formatSha256SumsLine matches standard sha256sum vectors" {
    var empty_digest: [Sha256.digest_length]u8 = undefined;
    Sha256.hash("", &empty_digest, .{});
    const empty_line = try formatSha256SumsLine(std.testing.allocator, empty_digest, "empty.tar.xz");
    defer std.testing.allocator.free(empty_line);
    try std.testing.expectEqualStrings(
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855  empty.tar.xz\n",
        empty_line,
    );

    var abc_digest: [Sha256.digest_length]u8 = undefined;
    Sha256.hash("abc", &abc_digest, .{});
    const abc_line = try formatSha256SumsLine(std.testing.allocator, abc_digest, "zest-0.1.0-x86_64-linux.tar.xz");
    defer std.testing.allocator.free(abc_line);
    try std.testing.expectEqualStrings(
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad  zest-0.1.0-x86_64-linux.tar.xz\n",
        abc_line,
    );
}

test "hashFileSha256 and stageReleaseDir end-to-end with 0o755 check" {
    // Unprivileged Windows hosts disallow creating POSIX symlinks; Windows staging is
    // covered unconditionally by `target archive format selection and Windows x86_64 staging layout`.
    if (builtin.os.tag == .windows) return;

    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    // Create a miniature repository tree inside tmpDir.
    var repo = try tmp.dir.createDirPathOpen(io, "repo", .{});
    defer repo.close(io);
    try repo.writeFile(io, .{ .sub_path = "LICENSE", .data = "MIT" });
    try repo.writeFile(io, .{ .sub_path = "README.md", .data = "# Zest" });
    try repo.writeFile(io, .{ .sub_path = "fake-zig", .data = "#!/bin/sh\necho 0.1.0\n" });

    var lib_dir = try repo.createDirPathOpen(io, "lib/std", .{});
    defer lib_dir.close(io);
    try lib_dir.writeFile(io, .{ .sub_path = "zest.zig", .data = "pub const ok = true;\n" });
    try lib_dir.writeFile(io, .{ .sub_path = "ignored.expect", .data = "fixture" });
    try lib_dir.writeFile(io, .{ .sub_path = "ignored.tar", .data = "fixture" });
    try lib_dir.writeFile(io, .{ .sub_path = "README.md", .data = "lib readme" });
    try lib_dir.writeFile(io, .{ .sub_path = "test.zig", .data = "lib test" });

    var cache_dir = try repo.createDirPathOpen(io, "lib/.zig-cache", .{});
    defer cache_dir.close(io);
    try cache_dir.writeFile(io, .{ .sub_path = "junk.o", .data = "cache" });

    var docs_dir = try repo.createDirPathOpen(io, "docs/start", .{});
    defer docs_dir.close(io);
    try docs_dir.writeFile(io, .{ .sub_path = "install.md", .data = "# Install" });

    var stage = try tmp.dir.createDirPathOpen(io, "stage", .{});
    defer stage.close(io);

    const stats = try stageReleaseDir(io, repo, repo, "fake-zig", stage, false);
    try std.testing.expectEqual(@as(usize, 2), stats.lib_files);
    try std.testing.expectEqual(@as(usize, 1), stats.docs_files);

    // Verify bin/zest has exact POSIX mode 0o755 (not world-writable 0o777).
    if (builtin.os.tag != .windows) {
        const zest_stat = try stage.statFile(io, "bin/zest", .{});
        try std.testing.expectEqual(@as(std.posix.mode_t, 0o755), zest_stat.permissions.toMode() & 0o777);
    }

    // Verify bin/zig -> zest relative symlink.
    var link_buf: [64]u8 = undefined;
    const link_len = try stage.readLink(io, "bin/zig", &link_buf);
    try std.testing.expectEqualStrings("zest", link_buf[0..link_len]);

    // Verify included files and excluded cache/testdata/basenames.
    try stage.access(io, "bin/zest", .{});
    try stage.access(io, "lib/zig/std/zest.zig", .{});
    try stage.access(io, "docs/start/install.md", .{});
    try stage.access(io, "LICENSE", .{});
    try stage.access(io, "README.md", .{});
    try std.testing.expectError(error.FileNotFound, stage.access(io, "lib/zig/std/ignored.expect", .{}));
    try std.testing.expectError(error.FileNotFound, stage.access(io, "lib/zig/std/ignored.tar", .{}));
    try std.testing.expectError(error.FileNotFound, stage.access(io, "lib/zig/std/README.md", .{}));
    // test.zig must exist as a 0-byte blank stub so clean-room compiler_rt/std builds succeed.
    const blank_stat = try stage.statFile(io, "lib/zig/std/test.zig", .{});
    try std.testing.expectEqual(@as(u64, 0), blank_stat.size);
    try std.testing.expectError(error.FileNotFound, stage.access(io, "lib/zig/.zig-cache", .{}));

    // Verify streaming SHA-256 against "MIT" (LICENSE).
    const h = try hashFileSha256(io, stage, "LICENSE");
    try std.testing.expectEqual(@as(u64, 3), h.size_bytes);
    var expected: [Sha256.digest_length]u8 = undefined;
    Sha256.hash("MIT", &expected, .{});
    try std.testing.expectEqualSlices(u8, &expected, &h.digest);
}

test "target archive format selection and Windows x86_64 staging layout" {
    try std.testing.expect(isWindowsTarget("x86_64-windows"));
    try std.testing.expect(isWindowsTarget("x86_64-windows-gnu"));
    try std.testing.expect(!isWindowsTarget("x86_64-linux"));
    try std.testing.expect(!isWindowsTarget("aarch64-macos"));

    try std.testing.expectEqual(ArchiveFormat.zip, archiveFormatForTarget("x86_64-windows"));
    try std.testing.expectEqualStrings(".zip", archiveFormatForTarget("x86_64-windows").extension());
    try std.testing.expectEqual(ArchiveFormat.tar_xz, archiveFormatForTarget("x86_64-linux"));
    try std.testing.expectEqual(ArchiveFormat.tar_xz, archiveFormatForTarget("aarch64-macos"));
    try std.testing.expectEqualStrings(".tar.xz", archiveFormatForTarget("aarch64-macos").extension());

    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    var repo = try tmp.dir.createDirPathOpen(io, "repo", .{});
    defer repo.close(io);
    try repo.writeFile(io, .{ .sub_path = "LICENSE", .data = "MIT" });
    try repo.writeFile(io, .{ .sub_path = "README.md", .data = "# Zest" });
    try repo.writeFile(io, .{ .sub_path = "zig.exe", .data = "MZ-fake-pe" });

    var lib_dir = try repo.createDirPathOpen(io, "lib/std/zest", .{});
    defer lib_dir.close(io);
    try lib_dir.writeFile(io, .{ .sub_path = "iocp.zig", .data = "pub const ok = true;\n" });
    try lib_dir.writeFile(io, .{ .sub_path = "test.zig", .data = "excluded" });

    var docs_dir = try repo.createDirPathOpen(io, "docs", .{});
    defer docs_dir.close(io);
    try docs_dir.writeFile(io, .{ .sub_path = "index.md", .data = "# Docs" });

    var stage = try tmp.dir.createDirPathOpen(io, "win_stage", .{});
    defer stage.close(io);

    const stats = try stageReleaseDir(io, repo, repo, "zig.exe", stage, true);
    try std.testing.expectEqual(@as(usize, 2), stats.lib_files);
    try std.testing.expectEqual(@as(usize, 1), stats.docs_files);

    try stage.access(io, "bin/zest.exe", .{});
    try stage.access(io, "bin/zig.exe", .{});
    try stage.access(io, "lib/zig/std/zest/iocp.zig", .{});
    try stage.access(io, "docs/index.md", .{});
    try stage.access(io, "LICENSE", .{});
    try stage.access(io, "README.md", .{});
    const win_blank_stat = try stage.statFile(io, "lib/zig/std/zest/test.zig", .{});
    try std.testing.expectEqual(@as(u64, 0), win_blank_stat.size);
}

test "aarch64-macos .tar.xz target naming and POSIX staging layout" {
    const cfg = try parseArgs(&.{ "--version", "0.1.0", "--target", "aarch64-macos" });
    try std.testing.expectEqualStrings("0.1.0", cfg.version.?);
    try std.testing.expectEqualStrings("aarch64-macos", cfg.target);
    try std.testing.expect(!isWindowsTarget(cfg.target));

    const fmt = archiveFormatForTarget(cfg.target);
    try std.testing.expectEqual(ArchiveFormat.tar_xz, fmt);
    const archive_name = try std.fmt.allocPrint(
        std.testing.allocator,
        "zest-{s}-{s}{s}",
        .{ cfg.version.?, cfg.target, fmt.extension() },
    );
    defer std.testing.allocator.free(archive_name);
    try std.testing.expectEqualStrings("zest-0.1.0-aarch64-macos.tar.xz", archive_name);

    var digest: [Sha256.digest_length]u8 = undefined;
    Sha256.hash("zest-macos", &digest, .{});
    const sums_line = try formatSha256SumsLine(std.testing.allocator, digest, archive_name);
    defer std.testing.allocator.free(sums_line);
    try std.testing.expect(std.mem.endsWith(u8, sums_line, "  zest-0.1.0-aarch64-macos.tar.xz\n"));

    if (builtin.os.tag == .windows) return;

    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    var repo = try tmp.dir.createDirPathOpen(io, "repo", .{});
    defer repo.close(io);
    try repo.writeFile(io, .{ .sub_path = "LICENSE", .data = "MIT" });
    try repo.writeFile(io, .{ .sub_path = "README.md", .data = "# Zest" });
    try repo.writeFile(io, .{ .sub_path = "fake-macho-zig", .data = "\xcf\xfa\xed\xfe" });

    var lib_dir = try repo.createDirPathOpen(io, "lib/std/zest", .{});
    defer lib_dir.close(io);
    try lib_dir.writeFile(io, .{ .sub_path = "kqueue.zig", .data = "pub const ok = true;\n" });
    try lib_dir.writeFile(io, .{ .sub_path = "test.zig", .data = "excluded" });

    var docs_dir = try repo.createDirPathOpen(io, "docs", .{});
    defer docs_dir.close(io);
    try docs_dir.writeFile(io, .{ .sub_path = "index.md", .data = "# Docs" });

    var stage = try tmp.dir.createDirPathOpen(io, "macos_stage", .{});
    defer stage.close(io);

    const stats = try stageReleaseDir(io, repo, repo, "fake-macho-zig", stage, false);
    try std.testing.expectEqual(@as(usize, 2), stats.lib_files);
    try std.testing.expectEqual(@as(usize, 1), stats.docs_files);

    const zest_stat = try stage.statFile(io, "bin/zest", .{});
    try std.testing.expectEqual(@as(std.posix.mode_t, 0o755), zest_stat.permissions.toMode() & 0o777);

    var link_buf: [64]u8 = undefined;
    const link_len = try stage.readLink(io, "bin/zig", &link_buf);
    try std.testing.expectEqualStrings("zest", link_buf[0..link_len]);

    try stage.access(io, "bin/zest", .{});
    try stage.access(io, "lib/zig/std/zest/kqueue.zig", .{});
    try stage.access(io, "docs/index.md", .{});
    try stage.access(io, "LICENSE", .{});
    try stage.access(io, "README.md", .{});
    const mac_blank_stat = try stage.statFile(io, "lib/zig/std/zest/test.zig", .{});
    try std.testing.expectEqual(@as(u64, 0), mac_blank_stat.size);
}
