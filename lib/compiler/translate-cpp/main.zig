//! CLI driver for the first-class `zig translate-cpp` subcommand.
//!
//! Usage:
//!   zig translate-cpp <input.cpp> [-I <dir> ...] [-o <out.zig>] [--json <ast.json>] [--std=c++20]
//!
//! Also runnable directly during development via:
//!   zig run lib/compiler/translate-cpp/main.zig -- <input.cpp> [options]
//!
//! Spawns `zig c++ -x c++ -std=c++20 -Xclang -ast-dump=json -fsyntax-only` and
//! streams its stdout pipe incrementally through `ClangAst.streamClangAstDecls`
//! (or reads a pre-dumped Clang AST JSON file via `--json`), discarding
//! implicit builtins and system headers on the fly without materializing
//! 100–500 MB AST dumps in RAM, and emits formatted idiomatic Zig.

const std = @import("std");
const Io = std.Io;
const ClangAst = @import("ClangAst.zig");
const CppTranslator = @import("CppTranslator.zig");

pub const usage_text =
    \\Usage: zest translate-cpp <input.cpp> [<input2.cpp> ...] [options]
    \\
    \\Options:
    \\  -o <file.zig>           Write translated Zig output to file (default: stdout)
    \\  --out-dir <dir>         Mirror translated .zig outputs under <dir> (supports multiple inputs)
    \\  --project-root <dir>    Project root directory for relative auto-import paths
    \\  --auto-imports          Auto-emit @import("<rel>.zig") for symbols in skipped local headers
    \\  --follow-headers        With --out-dir, transitively translate referenced local headers
    \\  --json <file>           Translate a pre-dumped Clang AST JSON file
    \\  --std=<ver>             C++ standard passed to zig c++ (default: c++20)
    \\  --all-local-headers     Emit all non-system local headers (default: paired header only)
    \\  --main-only             Emit only declarations from the main .cpp file
    \\  --follow-included-sources Also emit included local .c/.cc/.cpp/.cxx files (amalgamated TUs)
    \\  --emit-header <path>    Also emit declarations from a specific header (repeatable)
    \\  --gtest-shim            Inject lightweight GTest/GMock shims & lift TEST/TEST_F/TEST_P/EXPECT_THAT
    \\  --import <Sym>=<file>   Emit `const Sym = @import("file").Sym;` at top of output
    \\  --zig-exe <path>        Path to LLVM-enabled `zig` binary used for `zig c++` AST dumping
    \\  --clang-zig <path>      Alias for --zig-exe (also configurable via ZEST_CLANG_ZIG env var)
    \\  -I <dir>                Add include search directory
    \\  -D <macro>              Define preprocessor macro
    \\  -h, --help              Show this help message
    \\
;

/// Parsed CLI configuration for `zig translate-cpp`.
pub const CliConfig = struct {
    show_help: bool = false,
    input_paths: []const []const u8 = &.{},
    json_path: ?[]const u8 = null,
    output_path: ?[]const u8 = null,
    out_dir: ?[]const u8 = null,
    project_root: ?[]const u8 = null,
    std_version: []const u8 = "c++20",
    header_scope: ClangAst.HeaderScope = .paired_header,
    gtest_shim: bool = false,
    auto_imports: bool = false,
    follow_headers: bool = false,
    /// When true (`--follow-included-sources`), emit non-system included C/C++
    /// source files (`.c`/`.cc`/`.cpp`/`.cxx`) for amalgamated TUs.
    follow_included_sources: bool = false,
    zig_exe: []const u8 = "zig",
    /// True when the user explicitly selected `zig_exe` via `--zig-exe`,
    /// `--clang-zig`, or a non-empty `ZEST_CLANG_ZIG` environment variable.
    zig_exe_explicit: bool = false,
    extra_args: []const []const u8 = &.{},
    include_dirs: []const []const u8 = &.{},
    extra_headers: []const []const u8 = &.{},
    extra_imports: []const CppTranslator.ExtraImport = &.{},
};

/// Returns true when a `-Dno-llvm` failure from `zig_exe` should fall back to
/// `"zig"` on `PATH`. Only implicit non-`"zig"` paths (inherited from `jitCmd`'s
/// `--zig=<self_exe_path>`) fall back automatically; explicit user overrides via
/// `--zig-exe`, `--clang-zig`, or `ZEST_CLANG_ZIG` are always respected.
pub fn shouldFallbackToPathZig(zig_exe: []const u8, zig_exe_explicit: bool) bool {
    return !zig_exe_explicit and !std.mem.eql(u8, zig_exe, "zig");
}

/// Returns true for Clang preprocessor, include-search, language, and depfile
/// flags that take a separate following argument (`<flag> <value>`).
///
/// Why this exists:
/// Build databases (`compile_commands.json`) routinely emit `-isystem <dir>`,
/// `-iquote <dir>`, `-include <hdr>`, `-MT <target>`, etc. Without explicitly
/// consuming the paired value token, `parseCliArgs` would misclassify `<dir>`
/// as a positional C++ input file and fail Clang invocation on a directory.
fn isClangTwoArgFlag(arg: []const u8) bool {
    const flags = [_][]const u8{
        "-isystem",
        "-iquote",
        "-idirafter",
        "-include",
        "-imacros",
        "-iframework",
        "-x",
        "-MT",
        "-MQ",
        "-MF",
        "-U",
        "-F",
        "-isysroot",
        "--sysroot",
    };
    for (flags) |f| {
        if (std.mem.eql(u8, arg, f)) return true;
    }
    return false;
}

fn failArg(
    arena: std.mem.Allocator,
    err_msg: ?*[]const u8,
    comptime fmt: []const u8,
    fmt_args: anytype,
) error{ InvalidArgument, OutOfMemory } {
    if (err_msg) |out| {
        out.* = try std.fmt.allocPrint(arena, fmt, fmt_args);
    }
    return error.InvalidArgument;
}

/// Parses `zig translate-cpp` command-line arguments.
///
/// Supports both `jitCmd` invocation (where Zig prepends `--zig=<self_exe_path>`
/// as `args[1]`) and direct `zig run lib/compiler/translate-cpp/main.zig -- ...`
/// invocation. Precedence for the `zig c++` executable:
///   1. Explicit `--zig-exe` / `--clang-zig` flag (`zig_exe_explicit = true`)
///   2. Non-empty `ZEST_CLANG_ZIG` env var (`zig_exe_explicit = true`)
///   3. `jitCmd`'s `--zig=<self_exe_path>` (`zig_exe_explicit = false`)
///   4. `"zig"` (resolved via `PATH`)
pub fn parseCliArgs(
    arena: std.mem.Allocator,
    args: []const []const u8,
    env_clang_zig: ?[]const u8,
    err_msg: ?*[]const u8,
) !CliConfig {
    var cfg: CliConfig = .{};
    var input_paths: std.ArrayList([]const u8) = .empty;
    var extra_args: std.ArrayList([]const u8) = .empty;
    var include_dirs: std.ArrayList([]const u8) = .empty;
    var extra_headers: std.ArrayList([]const u8) = .empty;
    var extra_imports: std.ArrayList(CppTranslator.ExtraImport) = .empty;

    var jit_zig_exe: ?[]const u8 = null;
    var explicit_zig_exe: ?[]const u8 = null;

    var i: usize = 1;
    // Consume `jitCmd`'s prepended `--zig=<self_exe_path>` if present at args[1].
    if (i < args.len) {
        if (std.mem.cutPrefix(u8, args[i], "--zig=")) |path| {
            if (path.len > 0) jit_zig_exe = path;
            i += 1;
        }
    }

    while (i < args.len) : (i += 1) {
        const arg = args[i];
        if (std.mem.eql(u8, arg, "--help") or std.mem.eql(u8, arg, "-h")) {
            cfg.show_help = true;
            break;
        } else if (std.mem.eql(u8, arg, "-o")) {
            if (i + 1 >= args.len or args[i + 1].len == 0) {
                return failArg(arena, err_msg, "-o requires a non-empty output file path", .{});
            }
            i += 1;
            cfg.output_path = args[i];
        } else if (std.mem.eql(u8, arg, "--out-dir")) {
            if (i + 1 >= args.len or args[i + 1].len == 0) {
                return failArg(arena, err_msg, "--out-dir requires a non-empty directory path", .{});
            }
            i += 1;
            cfg.out_dir = args[i];
        } else if (std.mem.eql(u8, arg, "--project-root")) {
            if (i + 1 >= args.len or args[i + 1].len == 0) {
                return failArg(arena, err_msg, "--project-root requires a non-empty directory path", .{});
            }
            i += 1;
            cfg.project_root = args[i];
        } else if (std.mem.eql(u8, arg, "--json")) {
            if (i + 1 >= args.len or args[i + 1].len == 0) {
                return failArg(arena, err_msg, "--json requires a non-empty JSON file path", .{});
            }
            i += 1;
            cfg.json_path = args[i];
        } else if (std.mem.eql(u8, arg, "--zig-exe") or std.mem.eql(u8, arg, "--clang-zig")) {
            if (i + 1 >= args.len or args[i + 1].len == 0) {
                return failArg(arena, err_msg, "{s} requires a non-empty path to a zig executable", .{arg});
            }
            i += 1;
            explicit_zig_exe = args[i];
        } else if (std.mem.cutPrefix(u8, arg, "--zig-exe=")) |path| {
            if (path.len == 0) {
                return failArg(arena, err_msg, "--zig-exe= requires a non-empty path", .{});
            }
            explicit_zig_exe = path;
        } else if (std.mem.cutPrefix(u8, arg, "--clang-zig=")) |path| {
            if (path.len == 0) {
                return failArg(arena, err_msg, "--clang-zig= requires a non-empty path", .{});
            }
            explicit_zig_exe = path;
        } else if (std.mem.eql(u8, arg, "--all-local-headers")) {
            cfg.header_scope = .all_local;
        } else if (std.mem.eql(u8, arg, "--main-only")) {
            cfg.header_scope = .main_only;
        } else if (std.mem.eql(u8, arg, "--follow-included-sources")) {
            cfg.follow_included_sources = true;
        } else if (std.mem.eql(u8, arg, "--emit-header")) {
            if (i + 1 >= args.len or args[i + 1].len == 0) {
                return failArg(arena, err_msg, "--emit-header requires a non-empty header path", .{});
            }
            i += 1;
            try extra_headers.append(arena, args[i]);
        } else if (std.mem.eql(u8, arg, "--gtest-shim")) {
            cfg.gtest_shim = true;
        } else if (std.mem.eql(u8, arg, "--auto-imports")) {
            cfg.auto_imports = true;
        } else if (std.mem.eql(u8, arg, "--follow-headers")) {
            cfg.follow_headers = true;
            cfg.auto_imports = true;
        } else if (std.mem.eql(u8, arg, "--import")) {
            if (i + 1 >= args.len) {
                return failArg(arena, err_msg, "--import requires an argument of the form <Symbol>=<file.zig>", .{});
            }
            i += 1;
            const spec = args[i];
            const eq_idx = std.mem.findScalar(u8, spec, '=') orelse {
                return failArg(arena, err_msg, "invalid --import '{s}': expected <Symbol>=<file.zig>", .{spec});
            };
            const sym = spec[0..eq_idx];
            const mod_path = spec[eq_idx + 1 ..];
            if (sym.len == 0 or mod_path.len == 0) {
                return failArg(arena, err_msg, "invalid --import '{s}': both symbol and module path must be non-empty", .{spec});
            }
            try extra_imports.append(arena, .{
                .symbol = sym,
                .module_path = mod_path,
            });
        } else if (std.mem.cutPrefix(u8, arg, "--std=")) |ver| {
            if (ver.len == 0) {
                return failArg(arena, err_msg, "--std= requires a non-empty C++ standard version (e.g. --std=c++20)", .{});
            }
            cfg.std_version = ver;
        } else if (std.mem.eql(u8, arg, "-I")) {
            if (i + 1 >= args.len or args[i + 1].len == 0) {
                return failArg(arena, err_msg, "-I requires a non-empty include directory", .{});
            }
            i += 1;
            try extra_args.append(arena, "-I");
            try extra_args.append(arena, args[i]);
            try include_dirs.append(arena, args[i]);
        } else if (std.mem.startsWith(u8, arg, "-I")) {
            try extra_args.append(arena, arg);
            try include_dirs.append(arena, arg[2..]);
        } else if (std.mem.eql(u8, arg, "-D")) {
            if (i + 1 >= args.len or args[i + 1].len == 0) {
                return failArg(arena, err_msg, "-D requires a non-empty macro definition", .{});
            }
            i += 1;
            try extra_args.append(arena, "-D");
            try extra_args.append(arena, args[i]);
        } else if (std.mem.startsWith(u8, arg, "-D")) {
            try extra_args.append(arena, arg);
        } else if (isClangTwoArgFlag(arg)) {
            if (i + 1 >= args.len or args[i + 1].len == 0) {
                return failArg(arena, err_msg, "{s} requires a non-empty argument", .{arg});
            }
            i += 1;
            try extra_args.append(arena, arg);
            try extra_args.append(arena, args[i]);
        } else if (!std.mem.startsWith(u8, arg, "-")) {
            try input_paths.append(arena, arg);
        } else {
            try extra_args.append(arena, arg);
        }
    }

    if (explicit_zig_exe) |exe| {
        cfg.zig_exe = exe;
        cfg.zig_exe_explicit = true;
    } else if (env_clang_zig) |env_exe| {
        if (env_exe.len > 0) {
            cfg.zig_exe = env_exe;
            cfg.zig_exe_explicit = true;
        } else if (jit_zig_exe) |j_exe| {
            cfg.zig_exe = j_exe;
        }
    } else if (jit_zig_exe) |j_exe| {
        cfg.zig_exe = j_exe;
    }

    cfg.input_paths = try input_paths.toOwnedSlice(arena);
    cfg.extra_args = try extra_args.toOwnedSlice(arena);
    cfg.include_dirs = try include_dirs.toOwnedSlice(arena);
    cfg.extra_headers = try extra_headers.toOwnedSlice(arena);
    cfg.extra_imports = try extra_imports.toOwnedSlice(arena);
    return cfg;
}

pub fn main(init: std.process.Init) !void {
    runMain(init) catch |err| switch (err) {
        error.CliReportedFailure => std.process.exit(1),
        else => |e| return e,
    };
}

/// Core CLI execution body separated from `main` so returning
/// `error.CliReportedFailure` cleanly unwinds all `defer` blocks (e.g. removing
/// temporary `--gtest-shim` directories) before exiting with status 1.
fn runMain(init: std.process.Init) !void {
    const gpa = init.gpa;
    const arena = init.arena.allocator();
    const io = init.io;
    const raw_args = try init.minimal.args.toSlice(arena);
    const args = try arena.alloc([]const u8, raw_args.len);
    for (raw_args, args) |r, *d| d.* = r;

    const env_clang_zig = init.environ_map.get("ZEST_CLANG_ZIG");
    var parse_err_msg: []const u8 = "";
    const cfg = parseCliArgs(arena, args, env_clang_zig, &parse_err_msg) catch |err| switch (err) {
        error.InvalidArgument => {
            if (parse_err_msg.len > 0) std.log.err("{s}", .{parse_err_msg});
            return error.CliReportedFailure;
        },
        else => |e| return e,
    };

    if (cfg.show_help) {
        try printUsage(io, Io.File.stdout());
        return;
    }

    if (cfg.input_paths.len == 0 and cfg.json_path == null) {
        try printUsage(io, Io.File.stderr());
        return error.CliReportedFailure;
    }

    // Track the active `zig` binary used for `zig c++` AST dumping; if a
    // `-Dno-llvm` Zest binary triggers fallback to `"zig"` on PATH, we persist
    // that switch across subsequent `--out-dir` batch files.
    var active_zig_exe: []const u8 = cfg.zig_exe;

    // When `--gtest-shim` is active, materialize lightweight mock gtest.h &
    // gmock.h headers and prepend `-I <shim_dir>` ahead of project include paths
    // so they win over bundled GoogleTest/GoogleMock with zero template bloat.
    var shim_dir_owned: ?[]u8 = null;
    defer if (shim_dir_owned) |sd| {
        Io.Dir.cwd().deleteTree(io, sd) catch {};
        gpa.free(sd);
    };
    var clang_args: std.ArrayList([]const u8) = .empty;
    if (cfg.gtest_shim and cfg.json_path == null) {
        var rand_buf: [8]u8 = undefined;
        io.random(&rand_buf);
        const rand_hex = std.fmt.bytesToHex(rand_buf, .lower);
        const tmp_root_raw = init.environ_map.get("TMPDIR") orelse "/tmp";
        const tmp_root = std.mem.trimEnd(u8, tmp_root_raw, "/");
        const tmp_base = if (tmp_root.len > 0) tmp_root else "/tmp";
        const sd = try std.fmt.allocPrint(gpa, "{s}/zest-gtest-shim-{s}", .{ tmp_base, rand_hex });
        shim_dir_owned = sd;
        try ClangAst.writeGtestShimHeaders(io, sd);
        try clang_args.appendSlice(arena, &.{ "-I", sd });
    }
    try clang_args.appendSlice(arena, cfg.extra_args);

    // Multi-file / directory-mirroring mode (`--out-dir <dir>`):
    // Translates each input path into `<out_dir>/<rel_stem>.zig` (and when
    // `--follow-headers` is set, transitively translates referenced local project
    // headers up to bounded depth 4). All paths are normalized before keying
    // `visited` or mirroring under `out_dir` to prevent `..` path traversal.
    if (cfg.out_dir) |od| {
        if (cfg.json_path) |jp| {
            // Explicit `--json <file> --out-dir <dir>` support: translate JSON
            // directly into `<out_dir>/<json_stem>.zig` rather than exiting empty.
            const json_bytes = try Io.Dir.cwd().readFileAlloc(io, jp, gpa, .unlimited);
            defer gpa.free(json_bytes);
            const src_for_target = if (cfg.input_paths.len > 0) cfg.input_paths[0] else jp;
            const out_file = try computeOutDirTarget(arena, src_for_target, cfg.project_root, od);
            const translated = try CppTranslator.translateJson(
                gpa,
                json_bytes,
                .{
                    .source_file = if (cfg.input_paths.len > 0) cfg.input_paths[0] else null,
                    .header_scope = cfg.header_scope,
                    .include_dirs = cfg.include_dirs,
                    .project_root = cfg.project_root,
                    .extra_headers = cfg.extra_headers,
                    .follow_included_sources = cfg.follow_included_sources,
                },
                .{
                    .io = io,
                    .preserve_comments = true,
                    .extra_imports = cfg.extra_imports,
                    .auto_imports = cfg.auto_imports,
                    .output_file = out_file,
                    .project_root = cfg.project_root,
                    .out_dir = od,
                },
            );
            defer translated.deinit(gpa);
            if (translated.parse_error_count > 0) {
                std.log.warn("{s}: emitted Zig has {d} parse error(s); output left unformatted", .{ out_file, translated.parse_error_count });
            }
            if (std.fs.path.dirname(out_file)) |dir| {
                try Io.Dir.cwd().createDirPath(io, dir);
            }
            try Io.Dir.cwd().writeFile(io, .{
                .sub_path = out_file,
                .data = translated.zig_source,
            });
            return;
        }

        const WorkItem = struct { path: []const u8, depth: usize };
        var queue: std.ArrayList(WorkItem) = .empty;
        var visited: std.StringHashMapUnmanaged(void) = .empty;

        for (cfg.input_paths) |inp| {
            const norm_inp = try CppTranslator.normalizePosixPath(arena, inp);
            if (!visited.contains(norm_inp)) {
                try visited.put(arena, norm_inp, {});
                try queue.append(arena, .{ .path = norm_inp, .depth = 0 });
            }
        }

        var q_idx: usize = 0;
        while (q_idx < queue.items.len) : (q_idx += 1) {
            const item = queue.items[q_idx];
            const out_file = try computeOutDirTarget(arena, item.path, cfg.project_root, od);
            const filter: ClangAst.FilterOptions = .{
                .source_file = item.path,
                .header_scope = cfg.header_scope,
                .include_dirs = cfg.include_dirs,
                .project_root = cfg.project_root,
                .extra_headers = cfg.extra_headers,
                .follow_included_sources = cfg.follow_included_sources,
            };
            var parsed = try streamDeclsWithLlvmFallback(
                gpa,
                io,
                &active_zig_exe,
                cfg.zig_exe_explicit,
                item.path,
                cfg.std_version,
                clang_args.items,
                filter,
                true,
            );
            defer parsed.deinit();

            const translated = try CppTranslator.translateParsed(
                gpa,
                &parsed,
                item.path,
                .{
                    .io = io,
                    .preserve_comments = true,
                    .extra_imports = cfg.extra_imports,
                    .auto_imports = cfg.auto_imports,
                    .output_file = out_file,
                    .project_root = cfg.project_root,
                    .out_dir = od,
                },
            );
            defer translated.deinit(gpa);

            if (translated.parse_error_count > 0) {
                std.log.warn("{s}: emitted Zig has {d} parse error(s); output left unformatted", .{ out_file, translated.parse_error_count });
            }

            if (std.fs.path.dirname(out_file)) |dir| {
                try Io.Dir.cwd().createDirPath(io, dir);
            }
            try Io.Dir.cwd().writeFile(io, .{
                .sub_path = out_file,
                .data = translated.zig_source,
            });

            if (cfg.follow_headers and item.depth < 4) {
                for (translated.referenced_headers) |hdr| {
                    // Prefer a sibling `.cpp` if one exists so out-of-line method
                    // definitions are translated alongside the header; otherwise
                    // translate the header-only `.h` file directly.
                    const raw_cand = try resolveSiblingCppOrHeader(arena, io, hdr);
                    const candidate = try CppTranslator.normalizePosixPath(arena, raw_cand);
                    if (!visited.contains(candidate)) {
                        try visited.put(arena, candidate, {});
                        try queue.append(arena, .{ .path = candidate, .depth = item.depth + 1 });
                    }
                }
            }
        }
        return;
    }

    // Single-file mode (`-o <out.zig>` or stdout).
    const input_path: ?[]const u8 = if (cfg.input_paths.len > 0) cfg.input_paths[0] else null;
    const filter: ClangAst.FilterOptions = .{
        .source_file = input_path,
        .header_scope = cfg.header_scope,
        .include_dirs = cfg.include_dirs,
        .project_root = cfg.project_root,
        .extra_headers = cfg.extra_headers,
        .follow_included_sources = cfg.follow_included_sources,
    };
    const tr_opts: CppTranslator.TranslateOptions = .{
        .io = io,
        .preserve_comments = true,
        .extra_imports = cfg.extra_imports,
        .auto_imports = cfg.auto_imports,
        .output_file = cfg.output_path,
        .project_root = cfg.project_root,
        .out_dir = cfg.out_dir,
    };

    const translated = if (cfg.json_path) |jp| blk: {
        const json_bytes = try Io.Dir.cwd().readFileAlloc(io, jp, gpa, .unlimited);
        defer gpa.free(json_bytes);
        break :blk try CppTranslator.translateJson(gpa, json_bytes, filter, tr_opts);
    } else blk: {
        var parsed = try streamDeclsWithLlvmFallback(
            gpa,
            io,
            &active_zig_exe,
            cfg.zig_exe_explicit,
            input_path.?,
            cfg.std_version,
            clang_args.items,
            filter,
            true,
        );
        defer parsed.deinit();
        break :blk try CppTranslator.translateParsed(gpa, &parsed, input_path, tr_opts);
    };
    defer translated.deinit(gpa);

    if (translated.parse_error_count > 0) {
        std.log.warn("emitted Zig has {d} parse error(s); output left unformatted", .{translated.parse_error_count});
    }

    if (cfg.output_path) |out_p| {
        if (std.fs.path.dirname(out_p)) |dir| {
            try Io.Dir.cwd().createDirPath(io, dir);
        }
        try Io.Dir.cwd().writeFile(io, .{
            .sub_path = out_p,
            .data = translated.zig_source,
        });
    } else {
        try Io.File.stdout().writeStreamingAll(io, translated.zig_source);
    }
}

/// Streams Clang AST declarations using `*active_zig_exe`, transparently falling
/// back to `"zig"` on `PATH` ONLY when `zig_exe_explicit == false` (i.e.
/// inherited implicitly from `jitCmd`'s `--zig=<self_exe_path>`). Returns
/// `error.CliReportedFailure` instead of calling `std.process.exit` directly so
/// callers' `defer` cleanup blocks unwind cleanly.
pub fn streamDeclsWithLlvmFallback(
    gpa: std.mem.Allocator,
    io: Io,
    active_zig_exe: *[]const u8,
    zig_exe_explicit: bool,
    source_path: []const u8,
    std_version: []const u8,
    clang_args: []const []const u8,
    filter: ClangAst.FilterOptions,
    log_errors: bool,
) !ClangAst.ParsedDecls {
    return ClangAst.streamClangAstDecls(gpa, io, .{
        .source_path = source_path,
        .std_version = std_version,
        .extra_args = clang_args,
        .zig_exe = active_zig_exe.*,
        .log_errors = log_errors,
    }, filter) catch |err| switch (err) {
        error.ZigBuiltWithoutLlvm => {
            const tried = active_zig_exe.*;
            if (shouldFallbackToPathZig(tried, zig_exe_explicit)) {
                if (ClangAst.streamClangAstDecls(gpa, io, .{
                    .source_path = source_path,
                    .std_version = std_version,
                    .extra_args = clang_args,
                    .zig_exe = "zig",
                    .log_errors = log_errors,
                }, filter)) |parsed| {
                    active_zig_exe.* = "zig";
                    return parsed;
                } else |fb_err| switch (fb_err) {
                    error.ZigBuiltWithoutLlvm, error.FileNotFound => {
                        if (log_errors) {
                            std.log.err(
                                "`zig c++` is unavailable because '{s}' was built without LLVM/Clang extensions, and fallback `zig` on PATH failed ({t}).\n" ++
                                    "hint: pass `--zig-exe /path/to/llvm-zig` (or `--clang-zig`), or set `ZEST_CLANG_ZIG`.",
                                .{ tried, fb_err },
                            );
                        }
                        return error.CliReportedFailure;
                    },
                    else => |e| return e,
                }
            }
            if (log_errors) {
                std.log.err(
                    "`zig c++` is unavailable because '{s}' was built without LLVM/Clang extensions.\n" ++
                        "hint: pass `--zig-exe /path/to/llvm-zig` (or `--clang-zig`), or set `ZEST_CLANG_ZIG`.",
                    .{tried},
                );
            }
            return error.CliReportedFailure;
        },
        else => |e| return e,
    };
}

/// Computes `<out_dir>/<rel_stem>.zig` for `input_path`, normalizing all paths
/// first so `..` segments can never escape `out_dir`. Paths outside
/// `project_root` (or when `project_root` is null) flatten safely to
/// `<out_dir>/<basename>.zig`.
fn computeOutDirTarget(
    arena: std.mem.Allocator,
    input_path: []const u8,
    project_root: ?[]const u8,
    out_dir: []const u8,
) ![]const u8 {
    const norm_od = try CppTranslator.normalizePosixPath(arena, out_dir);
    const norm_in = try CppTranslator.normalizePosixPath(arena, input_path);
    const ext = std.fs.path.extension(norm_in);
    const stem_path = norm_in[0 .. norm_in.len - ext.len];
    if (project_root) |pr| {
        const norm_root = try CppTranslator.normalizePosixPath(arena, pr);
        const under_root = std.mem.startsWith(u8, stem_path, norm_root) and
            ((norm_root.len == 1 and norm_root[0] == '/') or
                (stem_path.len > norm_root.len and stem_path[norm_root.len] == '/'));
        if (under_root) {
            const rel_stem = if (norm_root.len == 1 and norm_root[0] == '/')
                stem_path[1..]
            else
                stem_path[norm_root.len + 1 ..];
            // Paranoia guard: verify `rel_stem` contains no `..` traversal segments.
            var safe = rel_stem.len > 0;
            var it = std.mem.splitScalar(u8, rel_stem, '/');
            while (it.next()) |seg| {
                if (std.mem.eql(u8, seg, "..")) {
                    safe = false;
                    break;
                }
            }
            if (safe) {
                return try std.fmt.allocPrint(arena, "{s}/{s}.zig", .{ norm_od, rel_stem });
            }
        }
    }
    const base = std.fs.path.basename(stem_path);
    return try std.fmt.allocPrint(arena, "{s}/{s}.zig", .{ norm_od, base });
}

/// If a sibling `.cpp` exists beside `header_path` (e.g. `foo.h` -> `foo.cpp`),
/// returns the `.cpp` path so paired-header translation emits both header types
/// and out-of-line implementations; otherwise returns a duped copy of `header_path`.
fn resolveSiblingCppOrHeader(arena: std.mem.Allocator, io: Io, header_path: []const u8) ![]const u8 {
    const ext = std.fs.path.extension(header_path);
    const stem = header_path[0 .. header_path.len - ext.len];
    for ([_][]const u8{ ".cpp", ".cc", ".cxx" }) |src_ext| {
        const cand = try std.fmt.allocPrint(arena, "{s}{s}", .{ stem, src_ext });
        if (Io.Dir.cwd().access(io, cand, .{})) |_| {
            return cand;
        } else |_| {}
    }
    return try arena.dupe(u8, header_path);
}

fn printUsage(io: Io, file: Io.File) !void {
    try file.writeStreamingAll(io, usage_text);
}
