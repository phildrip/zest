const std = @import("std");
const Io = std.Io;
const Dir = Io.Dir;
const mem = std.mem;

const ExpectedLineError = struct {
    line: usize,
    code: ?[]const u8,
};

const TestCase = struct {
    rel_path: []const u8,
    abs_path: []const u8,
    expect_error: ?[]const u8,
    expect_core_error: ?[]const u8,
    expect_multi: bool = false,
    expected_errors: []const ExpectedLineError = &.{},
    check_count: usize = 1,
    core_skip: ?[]const u8,
    core_only: bool,
    pass_num: u32,
};

const TestResult = struct {
    case: TestCase,
    passed: bool,
    skipped: bool = false,
    error_code: []const u8 = "",
    detail: []const u8 = "",
};

const JsonDiagNote = struct {
    message: []const u8,
    file: ?[]const u8 = null,
    line: ?u32 = null,
    column: ?u32 = null,
};

const JsonDiag = struct {
    severity: []const u8,
    message: []const u8,
    file: ?[]const u8 = null,
    line: ?u32 = null,
    column: ?u32 = null,
    notes: []const JsonDiagNote = &.{},
};

const JsonReport = struct {
    diagnostics: []const JsonDiag,
    compile_log: ?[]const u8 = null,
};

/// Result of attempting to parse `-j<N>`, `-j <N>`, `--jobs=<N>`, or `--jobs <N>`.
const JobsArgParseResult = union(enum) {
    not_jobs,
    parsed: struct {
        jobs: usize,
        consumed_next: bool,
    },
    missing_value,
    invalid_value: []const u8,
};

/// Parses worker concurrency flags (`-j4`, `-j 4`, `--jobs 4`, `--jobs=4`).
/// Rejects zero and non-numeric values so callers always receive a positive worker count.
fn parseJobsArg(arg: []const u8, next_arg: ?[]const u8) JobsArgParseResult {
    if (mem.eql(u8, arg, "-j") or mem.eql(u8, arg, "--jobs")) {
        const val_str = next_arg orelse return .missing_value;
        const n = std.fmt.parseInt(usize, val_str, 10) catch return .{ .invalid_value = val_str };
        if (n == 0) return .{ .invalid_value = val_str };
        return .{ .parsed = .{ .jobs = n, .consumed_next = true } };
    }
    if (mem.startsWith(u8, arg, "--jobs=")) {
        const val_str = arg["--jobs=".len..];
        if (val_str.len == 0) return .missing_value;
        const n = std.fmt.parseInt(usize, val_str, 10) catch return .{ .invalid_value = val_str };
        if (n == 0) return .{ .invalid_value = val_str };
        return .{ .parsed = .{ .jobs = n, .consumed_next = false } };
    }
    if (mem.startsWith(u8, arg, "-j") and arg.len > 2) {
        const val_str = arg["-j".len..];
        const n = std.fmt.parseInt(usize, val_str, 10) catch return .{ .invalid_value = val_str };
        if (n == 0) return .{ .invalid_value = val_str };
        return .{ .parsed = .{ .jobs = n, .consumed_next = false } };
    }
    return .not_jobs;
}

/// Result of attempting to parse `--global-cache-dir <path>` or `--global-cache-dir=<path>`.
const GlobalCacheArgParseResult = union(enum) {
    not_global_cache,
    parsed: struct {
        path: []const u8,
        consumed_next: bool,
    },
    missing_value,
};

/// Parses `--global-cache-dir <path>` and `--global-cache-dir=<path>` CLI flags.
/// Rejects missing or empty paths so callers always receive a non-empty directory override.
fn parseGlobalCacheDirArg(arg: []const u8, next_arg: ?[]const u8) GlobalCacheArgParseResult {
    if (mem.eql(u8, arg, "--global-cache-dir")) {
        const val_str = next_arg orelse return .missing_value;
        if (val_str.len == 0) return .missing_value;
        return .{ .parsed = .{ .path = val_str, .consumed_next = true } };
    }
    if (mem.startsWith(u8, arg, "--global-cache-dir=")) {
        const val_str = arg["--global-cache-dir=".len..];
        if (val_str.len == 0) return .missing_value;
        return .{ .parsed = .{ .path = val_str, .consumed_next = false } };
    }
    return .not_global_cache;
}

/// Resolves the global Zig/Zest cache directory shared across compiler invocations so CI
/// and local runs reuse compiled std/compiler-rt artifacts instead of rebuilding per suite.
///
/// Priority:
/// 1. Explicit `--global-cache-dir` CLI flag (`cli_arg`, when non-null and non-empty).
/// 2. `ZIG_GLOBAL_CACHE_DIR` environment variable (`env_val`, when non-null and non-empty).
/// 3. Default `<cwd_path>/.zig-cache/zest-tests-global`.
///
/// Relative overrides are anchored against `cwd_path` because worker subprocesses run with
/// per-test working directories (`work_dir`) rather than the repository root. Always returns
/// an owned slice allocated with `allocator`.
fn resolveGlobalCacheDir(
    allocator: mem.Allocator,
    cwd_path: []const u8,
    cli_arg: ?[]const u8,
    env_val: ?[]const u8,
) ![]u8 {
    const chosen: ?[]const u8 = blk: {
        if (cli_arg) |p| {
            if (p.len > 0) break :blk p;
        }
        if (env_val) |p| {
            if (p.len > 0) break :blk p;
        }
        break :blk null;
    };

    if (chosen) |p| {
        if (Dir.path.isAbsolute(p)) {
            return allocator.dupe(u8, p);
        }
        return Dir.path.join(allocator, &.{ cwd_path, p });
    }
    return Dir.path.join(allocator, &.{ cwd_path, ".zig-cache", "zest-tests-global" });
}

/// Computes the default worker count, bounded to `[1, 6]` so 4-core CI runners default to 4
/// and larger dev boxes avoid oversubscribing memory with too many concurrent compilers.
fn defaultJobs() usize {
    return @min(@max(std.Thread.getCpuCount() catch 4, 1), 6);
}

/// Executes `worker_fn(ctx, idx)` exactly once for every `idx` in `0..total_tasks` using at
/// most `min(max(jobs, 1), total_tasks)` concurrent workers via `Io.Group`.
///
/// Uses a single atomic work cursor (`fetchAdd(1, .monotonic)`) for lock-free dynamic load
/// balancing across tasks of uneven duration; falls back to direct inline execution when
/// `num_workers == 1` for zero scheduling overhead and deterministic ordering.
fn runBoundedPool(
    io: Io,
    jobs: usize,
    total_tasks: usize,
    ctx: anytype,
    comptime worker_fn: fn (@TypeOf(ctx), usize) void,
) !void {
    if (total_tasks == 0) return;
    const num_workers = @min(@max(jobs, 1), total_tasks);
    if (num_workers == 1) {
        for (0..total_tasks) |idx| {
            worker_fn(ctx, idx);
        }
        return;
    }

    var next_idx: std.atomic.Value(usize) = .init(0);
    const WorkerLoop = struct {
        fn run(next: *std.atomic.Value(usize), total: usize, c: @TypeOf(ctx)) void {
            while (true) {
                const idx = next.fetchAdd(1, .monotonic);
                if (idx >= total) break;
                worker_fn(c, idx);
            }
        }
    };

    var group: Io.Group = .init;
    for (0..num_workers) |_| {
        group.async(io, WorkerLoop.run, .{ &next_idx, total_tasks, ctx });
    }
    try group.await(io);
}

pub fn main(init: std.process.Init) !void {
    const gpa = init.gpa;
    const arena = init.arena.allocator();
    const io = init.io;
    const args = try init.minimal.args.toSlice(arena);

    var compiler_arg: ?[]const u8 = null;
    var global_cache_arg: ?[]const u8 = null;
    var verify_baseline = false;
    var core_mode = false;
    var run_infra = false;
    var filter_substr: ?[]const u8 = null;
    var pass_filter: ?u32 = null;
    var verbose = false;
    var jobs: usize = defaultJobs();

    var i: usize = 1;
    while (i < args.len) : (i += 1) {
        const arg = args[i];
        const next_arg: ?[]const u8 = if (i + 1 < args.len) args[i + 1] else null;
        switch (parseJobsArg(arg, next_arg)) {
            .parsed => |p| {
                jobs = p.jobs;
                if (p.consumed_next) i += 1;
                continue;
            },
            .missing_value => fatal("missing value after {s}", .{arg}),
            .invalid_value => |v| fatal("invalid --jobs value: {s} (must be integer >= 1)", .{v}),
            .not_jobs => {},
        }
        switch (parseGlobalCacheDirArg(arg, next_arg)) {
            .parsed => |p| {
                global_cache_arg = p.path;
                if (p.consumed_next) i += 1;
                continue;
            },
            .missing_value => fatal("missing value after {s}", .{arg}),
            .not_global_cache => {},
        }
        if (mem.eql(u8, arg, "--verify-baseline")) {
            verify_baseline = true;
        } else if (mem.eql(u8, arg, "--core")) {
            // Harmless alias: Core Zest is now the default Zest mode.
            core_mode = true;
        } else if (mem.eql(u8, arg, "--infra")) {
            run_infra = true;
        } else if (mem.eql(u8, arg, "-v") or mem.eql(u8, arg, "--verbose")) {
            verbose = true;
        } else if (mem.eql(u8, arg, "--compiler")) {
            i += 1;
            if (i >= args.len) fatal("missing value after --compiler", .{});
            compiler_arg = args[i];
        } else if (mem.eql(u8, arg, "--filter")) {
            i += 1;
            if (i >= args.len) fatal("missing value after --filter", .{});
            filter_substr = args[i];
        } else if (mem.eql(u8, arg, "--pass")) {
            i += 1;
            if (i >= args.len) fatal("missing value after --pass", .{});
            pass_filter = std.fmt.parseInt(u32, args[i], 10) catch fatal("invalid --pass value: {s}", .{args[i]});
        } else if (mem.eql(u8, arg, "-h") or mem.eql(u8, arg, "--help")) {
            std.debug.print(
                \\Usage: zest run zest-tests/runner.zig -- [options]
                \\  --compiler <path>          Path to compiler binary (default: ./zest-out/bin/zest)
                \\  --global-cache-dir <path>  Shared global cache directory (env: ZIG_GLOBAL_CACHE_DIR)
                \\  --core                     (Alias; Core Zest is now the default mode)
                \\  --infra                    Run CLI/infra tests (check, .zest imports, JSON diagnostics)
                \\  --verify-baseline          Verify all .zest cases compile cleanly as plain Zig 0.17.1
                \\  --pass <N>                 Run only tests for PASS N (0 = positive safe cases)
                \\  --filter <substr>          Run only tests whose path contains <substr>
                \\  -j, --jobs <N>             Max concurrent worker tasks (default: min(cpu_count, 6))
                \\  -v, --verbose              Print passing tests as well
                \\
            , .{});
            return;
        } else {
            fatal("unknown argument: {s}", .{arg});
        }
    }

    if (core_mode and verify_baseline) {
        fatal("--core cannot be combined with --verify-baseline", .{});
    }

    const cwd_path = try Dir.cwd().realPathFileAlloc(io, ".", arena);
    const lib_dir = try Dir.path.join(arena, &.{ cwd_path, "lib" });
    const env_global_cache = init.environ_map.get("ZIG_GLOBAL_CACHE_DIR");
    const global_cache = try resolveGlobalCacheDir(arena, cwd_path, global_cache_arg, env_global_cache);
    try Dir.cwd().createDirPath(io, global_cache);

    const compiler = blk: {
        if (compiler_arg) |c| {
            if (Dir.path.isAbsolute(c)) break :blk c;
            if (mem.indexOfScalar(u8, c, '/') != null) {
                break :blk try Dir.path.join(arena, &.{ cwd_path, c });
            }
            break :blk c; // PATH lookup e.g. "zig"
        }
        const default_bin = try Dir.path.join(arena, &.{ cwd_path, "zest-out", "bin", "zest" });
        if (Dir.cwd().access(io, default_bin, .{})) |_| {
            break :blk default_bin;
        } else |_| {
            break :blk "zest";
        }
    };

    if (run_infra) {
        const ok = try runInfraSuite(gpa, arena, io, compiler, lib_dir, global_cache, cwd_path, filter_substr, jobs);
        if (!ok) std.process.exit(1);
        return;
    }

    const cases_dir_path = try Dir.path.join(arena, &.{ cwd_path, "zest-tests", "cases" });
    const cases = try discoverCases(arena, io, cases_dir_path, filter_substr, pass_filter);
    if (cases.len == 0) {
        fatal("no test cases matched", .{});
    }

    var total_checks_all: usize = 0;
    for (cases) |tc| total_checks_all += tc.check_count;

    const mode_label = if (verify_baseline) "BASELINE (Zig 0.17.1)" else "ZEST";
    const effective_jobs = @min(@max(jobs, 1), cases.len);
    std.debug.print("Running {d} test files ({d} checks) in {s} mode ({d} workers) using {s}...\n", .{ cases.len, total_checks_all, mode_label, effective_jobs, compiler });

    const work_root = try Dir.path.join(arena, &.{ cwd_path, ".zig-cache", "zest-test-work" });
    try Dir.cwd().deleteTree(io, work_root);
    try Dir.cwd().createDirPath(io, work_root);
    defer Dir.cwd().deleteTree(io, work_root) catch {};

    const results = try arena.alloc(TestResult, cases.len);

    const case_ctx: CaseWorkerCtx = .{
        .gpa = gpa,
        .io = io,
        .cases = cases,
        .compiler = compiler,
        .lib_dir = lib_dir,
        .global_cache = global_cache,
        .work_root = work_root,
        .verify_baseline = verify_baseline,
        .core_mode = core_mode,
        .results = results,
    };
    try runBoundedPool(io, jobs, cases.len, &case_ctx, runCaseWorker);

    var passed: usize = 0;
    var failed: usize = 0;
    var skipped: usize = 0;
    var passed_checks: usize = 0;
    var total_checks: usize = 0;
    for (results) |r| {
        total_checks += r.case.check_count;
        if (r.skipped) {
            skipped += 1;
            if (verbose) {
                std.debug.print("[SKIP] {s} ({s})\n", .{ r.case.rel_path, r.detail });
            }
        } else if (r.passed) {
            passed += 1;
            passed_checks += r.case.check_count;
            if (verbose) {
                std.debug.print("[PASS] {s} ({d} checks)\n", .{ r.case.rel_path, r.case.check_count });
            }
        } else {
            failed += 1;
            std.debug.print("[FAIL] {s}\n", .{r.case.rel_path});
            if (r.detail.len > 0) {
                var lines = mem.splitScalar(u8, r.detail, '\n');
                var count: usize = 0;
                while (lines.next()) |line| : (count += 1) {
                    if (count >= 20) break;
                    std.debug.print("       {s}\n", .{line});
                }
            }
        }
    }

    if (!verify_baseline) {
        try printBreakdown(arena, results);
    }
    std.debug.print("\nSummary ({s}): {d}/{d} files passed ({d}/{d} checks), {d} failed, {d} skipped\n", .{ mode_label, passed, results.len, passed_checks, total_checks, failed, skipped });
    if (failed > 0) std.process.exit(1);
}

fn printBreakdown(arena: mem.Allocator, results: []const TestResult) !void {
    const CatStat = struct {
        name: []const u8,
        total: usize = 0,
        passed: usize = 0,
        failed: usize = 0,
        skipped: usize = 0,
        checks: usize = 0,
    };
    var cats: std.ArrayList(CatStat) = .empty;

    const ErrGroup = struct {
        code: []const u8,
        count: usize = 0,
        examples: [2][]const u8 = .{ "", "" },
        example_count: usize = 0,
    };
    var pos_err_groups: std.ArrayList(ErrGroup) = .empty;

    for (results) |r| {
        const slash = mem.indexOfScalar(u8, r.case.rel_path, '/');
        const cat_name = if (slash) |idx| r.case.rel_path[0..idx] else "(root)";
        var cat_idx: ?usize = null;
        for (cats.items, 0..) |c, idx| {
            if (mem.eql(u8, c.name, cat_name)) {
                cat_idx = idx;
                break;
            }
        }
        if (cat_idx == null) {
            try cats.append(arena, .{ .name = cat_name });
            cat_idx = cats.items.len - 1;
        }
        const cs = &cats.items[cat_idx.?];
        cs.total += 1;
        cs.checks += r.case.check_count;
        if (r.skipped) {
            cs.skipped += 1;
        } else if (r.passed) {
            cs.passed += 1;
        } else {
            cs.failed += 1;
            if (mem.eql(u8, cat_name, "06_safe_positive")) {
                const code = if (r.error_code.len > 0) r.error_code else "<unknown>";
                var g_idx: ?usize = null;
                for (pos_err_groups.items, 0..) |g, idx| {
                    if (mem.eql(u8, g.code, code)) {
                        g_idx = idx;
                        break;
                    }
                }
                if (g_idx == null) {
                    try pos_err_groups.append(arena, .{ .code = code });
                    g_idx = pos_err_groups.items.len - 1;
                }
                const g = &pos_err_groups.items[g_idx.?];
                g.count += 1;
                if (g.example_count < 2) {
                    g.examples[g.example_count] = r.case.rel_path;
                    g.example_count += 1;
                }
            }
        }
    }

    std.debug.print("\nPer-category breakdown (ZEST):\n", .{});
    for (cats.items) |c| {
        std.debug.print("  {s}: files={d} (passed={d}, failed={d}, skipped={d}), checks={d}\n", .{
            c.name, c.total, c.passed, c.failed, c.skipped, c.checks,
        });
    }

    if (pos_err_groups.items.len > 0) {
        mem.sort(ErrGroup, pos_err_groups.items, {}, struct {
            fn lessThan(_: void, a: ErrGroup, b: ErrGroup) bool {
                if (a.count != b.count) return a.count > b.count;
                return mem.order(u8, a.code, b.code) == .lt;
            }
        }.lessThan);
        std.debug.print("\n06_safe_positive failures grouped by error code:\n", .{});
        for (pos_err_groups.items) |g| {
            if (g.example_count >= 2) {
                std.debug.print("  {d}x {s} (e.g. {s}, {s})\n", .{ g.count, g.code, g.examples[0], g.examples[1] });
            } else if (g.example_count == 1) {
                std.debug.print("  {d}x {s} (e.g. {s})\n", .{ g.count, g.code, g.examples[0] });
            } else {
                std.debug.print("  {d}x {s}\n", .{ g.count, g.code });
            }
        }
    }
}

/// Immutable shared context for corpus test workers. Each worker writes only to
/// `results[idx]` and uses its own local `ArenaAllocator` inside `runOneCase`.
const CaseWorkerCtx = struct {
    gpa: mem.Allocator,
    io: Io,
    cases: []const TestCase,
    compiler: []const u8,
    lib_dir: []const u8,
    global_cache: []const u8,
    work_root: []const u8,
    verify_baseline: bool,
    core_mode: bool,
    results: []TestResult,
};

fn runCaseWorker(ctx: *const CaseWorkerCtx, idx: usize) void {
    const tc = ctx.cases[idx];
    ctx.results[idx] = runOneCase(
        ctx.gpa,
        ctx.io,
        tc,
        ctx.compiler,
        ctx.lib_dir,
        ctx.global_cache,
        ctx.work_root,
        ctx.verify_baseline,
        ctx.core_mode,
    ) catch |err| .{
        .case = tc,
        .passed = false,
        .error_code = @errorName(err),
        .detail = @errorName(err),
    };
}

fn runOneCase(
    gpa: mem.Allocator,
    io: Io,
    tc: TestCase,
    compiler: []const u8,
    lib_dir: []const u8,
    global_cache: []const u8,
    work_root: []const u8,
    verify_baseline: bool,
    core_mode: bool,
) !TestResult {
    _ = core_mode;
    if (verify_baseline and tc.core_only) {
        return .{
            .case = tc,
            .passed = false,
            .skipped = true,
            .detail = "CORE-ONLY",
        };
    }
    if (!verify_baseline) {
        if (tc.core_skip) |reason| {
            return .{
                .case = tc,
                .passed = false,
                .skipped = true,
                .detail = try gpa.dupe(u8, reason),
            };
        }
    }

    var local_arena = std.heap.ArenaAllocator.init(gpa);
    defer local_arena.deinit();
    const a = local_arena.allocator();

    const safe_name = try a.dupe(u8, tc.rel_path);
    for (safe_name) |*ch| {
        if (ch.* == '/' or ch.* == '\\' or ch.* == '.') ch.* = '_';
    }
    const work_dir = try Dir.path.join(a, &.{ work_root, safe_name });
    try Dir.cwd().createDirPath(io, work_dir);
    const local_cache = try Dir.path.join(a, &.{ work_dir, "cache" });

    const src_path = if (verify_baseline) blk: {
        const zig_copy = try Dir.path.join(a, &.{ work_dir, try std.fmt.allocPrint(a, "{s}.zig", .{safe_name}) });
        const contents = try Dir.cwd().readFileAlloc(io, tc.abs_path, a, .unlimited);
        try Dir.cwd().writeFile(io, .{ .sub_path = zig_copy, .data = contents });
        break :blk zig_copy;
    } else tc.abs_path;

    const argv: []const []const u8 = if (verify_baseline)
        &.{ compiler, "build-exe", "-fno-emit-bin", "--zig-lib-dir", lib_dir, "--cache-dir", local_cache, "--global-cache-dir", global_cache, src_path }
    else
        &.{ compiler, "check", "--zig-lib-dir", lib_dir, "--cache-dir", local_cache, "--global-cache-dir", global_cache, src_path };

    const res = try std.process.run(a, io, .{
        .argv = argv,
        .cwd = .{ .path = work_dir },
    });

    const exited_ok = switch (res.term) {
        .exited => |code| code == 0,
        else => false,
    };
    const combined = try std.fmt.allocPrint(a, "{s}\n{s}", .{ res.stdout, res.stderr });
    const trimmed = mem.trim(u8, combined, " \t\r\n");

    if (verify_baseline) {
        if (exited_ok) return .{ .case = tc, .passed = true };
        return .{
            .case = tc,
            .passed = false,
            .detail = try gpa.dupe(u8, trimmed),
        };
    }

    const is_signal_or_crash = switch (res.term) {
        .exited => |code| code >= 128,
        else => true,
    };
    const has_panic = mem.indexOf(u8, combined, "panic:") != null;

    if (tc.expect_multi) {
        if (exited_ok) {
            return .{
                .case = tc,
                .passed = false,
                .error_code = "EXIT=0",
                .detail = try std.fmt.allocPrint(gpa, "EXIT=0: expected {d} errors, but compiled cleanly!", .{tc.expected_errors.len}),
            };
        }
        if (is_signal_or_crash or has_panic) {
            return .{
                .case = tc,
                .passed = false,
                .error_code = "PANIC/CRASH",
                .detail = try std.fmt.allocPrint(gpa, "compiler panicked/crashed ({f}):\n{s}", .{ res.term, trimmed }),
            };
        }
        const basename = Dir.path.basename(tc.rel_path);
        var missed_buf: std.ArrayList(u8) = .empty;
        var missed_count: usize = 0;
        for (tc.expected_errors) |exp| {
            const matched = try stderrHasLineError(a, res.stderr, basename, exp.line, exp.code);
            if (!matched) {
                missed_count += 1;
                if (exp.code) |code| {
                    try missed_buf.appendSlice(a, try std.fmt.allocPrint(a, "  missed line {d}: expected '{s}'\n", .{ exp.line, code }));
                } else {
                    try missed_buf.appendSlice(a, try std.fmt.allocPrint(a, "  missed line {d}: expected any zest error\n", .{exp.line}));
                }
            }
        }
        if (missed_count == 0) {
            return .{ .case = tc, .passed = true };
        }
        return .{
            .case = tc,
            .passed = false,
            .error_code = "MISSED-LINE",
            .detail = try std.fmt.allocPrint(gpa, "{d}/{d} expected error line(s) missing:\n{s}--- stderr ---\n{s}", .{
                missed_count, tc.expected_errors.len, missed_buf.items, trimmed,
            }),
        };
    } else if (tc.expect_error != null) {
        if (exited_ok) {
            return .{
                .case = tc,
                .passed = false,
                .error_code = "EXIT=0",
                .detail = try std.fmt.allocPrint(gpa, "EXIT=0: expected zest error, but compiled cleanly!", .{}),
            };
        }
        if (is_signal_or_crash or has_panic) {
            return .{
                .case = tc,
                .passed = false,
                .error_code = "PANIC/CRASH",
                .detail = try std.fmt.allocPrint(gpa, "compiler panicked/crashed ({f}):\n{s}", .{ res.term, trimmed }),
            };
        }
        if (tc.expect_core_error) |expected_core| {
            if (mem.indexOf(u8, res.stderr, expected_core) != null) {
                return .{ .case = tc, .passed = true };
            }
            const err_code = extractErrorCode(res.stderr);
            return .{
                .case = tc,
                .passed = false,
                .error_code = try gpa.dupe(u8, err_code),
                .detail = try std.fmt.allocPrint(gpa, "failed ({s}), but stderr missing EXPECT-CORE-ERROR '{s}':\n{s}", .{ err_code, expected_core, trimmed }),
            };
        }
        if (isValidZestError(res.stderr)) {
            return .{ .case = tc, .passed = true };
        }
        const err_code = extractErrorCode(res.stderr);
        return .{
            .case = tc,
            .passed = false,
            .error_code = try gpa.dupe(u8, err_code),
            .detail = try std.fmt.allocPrint(gpa, "failed with non-zest error ({s}):\n{s}", .{ err_code, trimmed }),
        };
    } else {
        if (exited_ok) return .{ .case = tc, .passed = true };
        const err_code = if (is_signal_or_crash or has_panic)
            "PANIC/CRASH"
        else
            extractErrorCode(res.stderr);
        return .{
            .case = tc,
            .passed = false,
            .error_code = try gpa.dupe(u8, err_code),
            .detail = try std.fmt.allocPrint(gpa, "expected OK, but failed ({s}, {f}):\n{s}", .{ err_code, res.term, trimmed }),
        };
    }
}

fn isValidZestError(text: []const u8) bool {
    return mem.indexOf(u8, text, "zest.core.") != null or
        mem.indexOf(u8, text, "zest.raw.") != null or
        mem.indexOf(u8, text, "zest.uninit.") != null or
        mem.indexOf(u8, text, "returning address of expired local variable") != null;
}

fn stderrHasLineError(a: mem.Allocator, stderr: []const u8, basename: []const u8, line_num: usize, expected_code: ?[]const u8) !bool {
    const needle = try std.fmt.allocPrint(a, "{s}:{d}:", .{ basename, line_num });
    var lines = mem.splitScalar(u8, stderr, '\n');
    while (lines.next()) |line| {
        const idx = mem.indexOf(u8, line, needle) orelse continue;
        const after_line = line[idx + needle.len ..];
        const err_idx = mem.indexOf(u8, after_line, "error:") orelse continue;
        const after_err = after_line[err_idx + "error:".len ..];
        if (expected_code) |code| {
            if (mem.indexOf(u8, after_err, code) != null) return true;
        } else {
            if (isValidZestError(after_err)) return true;
        }
    }
    return false;
}

fn extractErrorCode(stderr: []const u8) []const u8 {
    if (mem.indexOf(u8, stderr, "error: ")) |idx| {
        const after = stderr[idx + "error: ".len ..];
        const line_end = mem.indexOfAny(u8, after, "\r\n") orelse after.len;
        const line = mem.trim(u8, after[0..line_end], " \t");
        if (mem.startsWith(u8, line, "zest.")) {
            if (mem.indexOfScalar(u8, line, ':')) |colon| {
                return line[0..colon];
            }
            if (mem.indexOfAny(u8, line, " \t")) |sp| {
                return line[0..sp];
            }
            return line;
        }
        return if (line.len > 80) line[0..80] else line;
    }
    const trimmed = mem.trim(u8, stderr, " \t\r\n");
    if (trimmed.len == 0) return "<empty stderr>";
    const line_end = mem.indexOfAny(u8, trimmed, "\r\n") orelse trimmed.len;
    const line = trimmed[0..line_end];
    return if (line.len > 80) line[0..80] else line;
}

fn discoverCases(
    arena: mem.Allocator,
    io: Io,
    cases_dir_path: []const u8,
    filter_substr: ?[]const u8,
    pass_filter: ?u32,
) ![]TestCase {
    var list: std.ArrayList(TestCase) = .empty;
    var dir = try Dir.cwd().openDir(io, cases_dir_path, .{ .iterate = true });
    defer dir.close(io);

    var walker = try dir.walk(arena);
    defer walker.deinit();

    while (try walker.next(io)) |entry| {
        if (entry.kind != .file) continue;
        if (!mem.endsWith(u8, entry.basename, ".zest")) continue;

        const rel = try arena.dupe(u8, entry.path);
        const abs = try Dir.path.join(arena, &.{ cases_dir_path, rel });
        const tc = try parseCase(arena, io, rel, abs);

        if (filter_substr) |sub| {
            if (mem.indexOf(u8, tc.rel_path, sub) == null) continue;
        }
        if (pass_filter) |p| {
            if (tc.pass_num != p) continue;
        }
        try list.append(arena, tc);
    }

    mem.sort(TestCase, list.items, {}, struct {
        fn lessThan(_: void, a: TestCase, b: TestCase) bool {
            return mem.order(u8, a.rel_path, b.rel_path) == .lt;
        }
    }.lessThan);

    return list.items;
}

fn parseCase(arena: mem.Allocator, io: Io, rel: []const u8, abs: []const u8) !TestCase {
    const content = try Dir.cwd().readFileAlloc(io, abs, arena, .unlimited);
    var expect_error: ?[]const u8 = null;
    var expect_core_error: ?[]const u8 = null;
    var expect_multi = false;
    var checks_header: ?usize = null;
    var core_skip: ?[]const u8 = null;
    var core_only = false;
    var expect_ok = false;
    var pass_num: u32 = 0;

    var lines = mem.splitScalar(u8, content, '\n');
    var line_idx: usize = 0;
    while (lines.next()) |raw| : (line_idx += 1) {
        if (line_idx >= 15) break;
        const line = mem.trim(u8, raw, " \t\r");
        if (mem.startsWith(u8, line, "// EXPECT-ERROR:")) {
            const rest = mem.trim(u8, line["// EXPECT-ERROR:".len..], " \t");
            expect_error = rest;
        } else if (mem.startsWith(u8, line, "// EXPECT-CORE-ERROR:")) {
            const rest = mem.trim(u8, line["// EXPECT-CORE-ERROR:".len..], " \t");
            expect_core_error = rest;
        } else if (mem.startsWith(u8, line, "// EXPECT-MULTI")) {
            expect_multi = true;
        } else if (mem.startsWith(u8, line, "// CHECKS:")) {
            const rest = mem.trim(u8, line["// CHECKS:".len..], " \t");
            checks_header = try std.fmt.parseInt(usize, rest, 10);
        } else if (mem.startsWith(u8, line, "// CORE-SKIP:")) {
            const rest = mem.trim(u8, line["// CORE-SKIP:".len..], " \t");
            core_skip = rest;
        } else if (mem.startsWith(u8, line, "// CORE-ONLY")) {
            core_only = true;
        } else if (mem.startsWith(u8, line, "// EXPECT-OK")) {
            expect_ok = true;
        } else if (mem.startsWith(u8, line, "// PASS:")) {
            const rest = mem.trim(u8, line["// PASS:".len..], " \t");
            pass_num = try std.fmt.parseInt(u32, rest, 10);
        }
    }

    var expected_errors: std.ArrayList(ExpectedLineError) = .empty;
    if (expect_multi) {
        var all_lines = mem.splitScalar(u8, content, '\n');
        var line_num: usize = 1;
        while (all_lines.next()) |raw| : (line_num += 1) {
            var target_line: usize = 0;
            var after_marker: ?[]const u8 = null;
            if (mem.indexOf(u8, raw, "//~^ ERROR")) |pos| {
                if (line_num <= 1) fatal("{s}:1: '//~^ ERROR' cannot appear on line 1", .{rel});
                target_line = line_num - 1;
                after_marker = raw[pos + "//~^ ERROR".len ..];
            } else if (mem.indexOf(u8, raw, "//~ ERROR")) |pos| {
                target_line = line_num;
                after_marker = raw[pos + "//~ ERROR".len ..];
            }
            if (after_marker) |am| {
                const trimmed_am = mem.trim(u8, am, " \t\r");
                const code: ?[]const u8 = if (trimmed_am.len > 0 and trimmed_am[0] == ':') blk: {
                    const c = mem.trim(u8, trimmed_am[1..], " \t\r");
                    break :blk if (c.len > 0) c else null;
                } else null;
                try expected_errors.append(arena, .{
                    .line = target_line,
                    .code = code,
                });
            }
        }
        if (expected_errors.items.len == 0) {
            fatal("{s}: '// EXPECT-MULTI' has no '//~ ERROR' markers", .{rel});
        }
    } else if (expect_error == null and !expect_ok) {
        fatal("{s}: missing '// EXPECT-ERROR:', '// EXPECT-MULTI', or '// EXPECT-OK'", .{rel});
    }

    const check_count = if (expect_multi) expected_errors.items.len else (checks_header orelse 1);
    return .{
        .rel_path = rel,
        .abs_path = abs,
        .expect_error = expect_error,
        .expect_core_error = expect_core_error,
        .expect_multi = expect_multi,
        .expected_errors = expected_errors.items,
        .check_count = check_count,
        .core_skip = core_skip,
        .core_only = core_only,
        .pass_num = pass_num,
    };
}

const InfraTest = struct {
    name: []const u8,
    func: *const fn (mem.Allocator, mem.Allocator, Io, []const u8, []const u8, []const u8, []const u8) anyerror!void,
};

/// Outcome of a single infra test recorded into a pre-allocated slot by its worker.
/// `err_name` is a static comptime string from `@errorName(err)` so it safely outlives the
/// worker's task-local arena.
const InfraResult = struct {
    name: []const u8,
    err_name: ?[]const u8 = null,
    elapsed_ms: i64 = 0,
};

/// Immutable shared context for parallel infra test workers. Each worker allocates from its
/// own task-local `ArenaAllocator`, creates its own isolated subdirectory under `work_root`,
/// and writes exclusively to `results[idx]`.
const InfraWorkerCtx = struct {
    gpa: mem.Allocator,
    io: Io,
    compiler: []const u8,
    lib_dir: []const u8,
    global_cache: []const u8,
    work_root: []const u8,
    tests: []const InfraTest,
    results: []InfraResult,
};

fn runOneInfraTest(ctx: *const InfraWorkerCtx, t: InfraTest, task_arena: mem.Allocator) !void {
    const sub = try Dir.path.join(task_arena, &.{ ctx.work_root, t.name });
    try Dir.cwd().createDirPath(ctx.io, sub);
    try t.func(ctx.gpa, task_arena, ctx.io, ctx.compiler, ctx.lib_dir, ctx.global_cache, sub);
}

fn runInfraWorker(ctx: *const InfraWorkerCtx, idx: usize) void {
    const t = ctx.tests[idx];
    var task_arena = std.heap.ArenaAllocator.init(ctx.gpa);
    defer task_arena.deinit();

    const start_ts = Io.Clock.awake.now(ctx.io);
    const err_name: ?[]const u8 = if (runOneInfraTest(ctx, t, task_arena.allocator())) |_|
        null
    else |err|
        @errorName(err);
    const elapsed_ms = start_ts.durationTo(Io.Clock.awake.now(ctx.io)).toMilliseconds();

    ctx.results[idx] = .{
        .name = t.name,
        .err_name = err_name,
        .elapsed_ms = elapsed_ms,
    };
    if (err_name) |e| {
        std.debug.print("[FAIL] {s}: {s} ({d}ms)\n", .{ t.name, e, elapsed_ms });
    } else {
        std.debug.print("[PASS] {s} ({d}ms)\n", .{ t.name, elapsed_ms });
    }
}

/// Ordered registry of `--infra` tests executed by `runInfraSuite`.
///
/// Uses Longest-Processing-Time-first (LPT) scheduling: the 3 slowest tests
/// (`zest_build_windows_coff_no_pdb_crash` ~267s, `zest_build_default_prefix_zest_out` ~260s,
/// `zest_ssa_coff_zst_const_ptrs` ~54s) are placed first so that under `-j N` parallel
/// execution, workers 0..2 launch these long poles at `t=0` while the remaining worker(s)
/// overlap all fast `check` tests against them instead of sitting idle at the tail.
const infra_tests = [_]InfraTest{
    // Long-pole tests first (LPT order):
    .{ .name = "zest_build_windows_coff_no_pdb_crash", .func = infraBuildWindowsCoffNoPdbCrash },
    .{ .name = "zest_build_default_prefix_zest_out", .func = infraBuildDefaultPrefixZestOut },
    .{ .name = "zest_ssa_coff_zst_const_ptrs", .func = infraZestSsaCoffZstConstPtrs },
    // Fast check/fmt/fzest tests:
    .{ .name = "check_subcommand_on_zest_file", .func = infraCheckZest },
    .{ .name = "zest_imports_zest_and_zig", .func = infraZestImports },
    .{ .name = "error_format_json_on_compile_error", .func = infraJsonError },
    .{ .name = "error_format_invalid_rejected", .func = infraInvalidErrorFormat },
    .{ .name = "check_plain_zig_compat", .func = infraPlainZigCompat },
    .{ .name = "check_rejects_femit_bin", .func = infraCheckRejectsEmitBin },
    .{ .name = "fmt_dir_formats_zest_files", .func = infraFmtDirZest },
    .{ .name = "json_includes_compile_log", .func = infraJsonCompileLog },
    .{ .name = "fzest_checks_plain_zig_file", .func = infraFzestChecksPlainZig },
    .{ .name = "fzest_safe_zig_with_std_passes", .func = infraFzestSafeZigWithStd },
    .{ .name = "no_fzest_plain_zig_allows_unsafe", .func = infraNoFzestAllowsUnsafe },
    .{ .name = "zest_file_ignores_fno_zest", .func = infraZestFileIgnoresFnoZest },
    .{ .name = "fzest_multi_module_isolation", .func = infraFzestMultiModuleIsolation },
    .{ .name = "fzest_cyclic_doubly_linked_list_no_hang", .func = infraFzestCyclicDoublyLinkedListNoHang },
    .{ .name = "fzest_cyclic_doubly_linked_list_detects_uninit", .func = infraFzestCyclicDoublyLinkedListDetectsUninit },
    .{ .name = "fzest_cyclic_mutually_recursive_types_no_hang", .func = infraFzestCyclicMutuallyRecursiveTypesNoHang },
    .{ .name = "fzest_cyclic_mutually_recursive_types_detects_allowzero", .func = infraFzestCyclicMutuallyRecursiveTypesDetectsAllowZero },
    .{ .name = "fzest_cyclic_bounded_array_no_hang", .func = infraFzestCyclicBoundedArrayNoHang },
    .{ .name = "fzest_deep_wrapper_does_not_poison_untrusted_memo", .func = infraFzestDeepWrapperNoMemoPoison },
    .{ .name = "fzest_std_testing_allocator_allowed", .func = infraFzestStdTestingAllocatorAllowed },
    .{ .name = "fzest_user_safe_allocator_global_rejected", .func = infraFzestUserSafeAllocatorGlobalRejected },
    .{ .name = "fzest_memmove_overlap_allowed_memcpy_rejected", .func = infraFzestMemmoveOverlapAllowedMemcpyRejected },
    .{ .name = "fzest_io_writer_fixed_and_reader_out_bufs", .func = infraFzestIoWriterFixedAndReaderOutBufs },
    .{ .name = "fzest_std_io_type_wall_and_soundness", .func = infraFzestStdIoTypeWallAndSoundness },
    .{ .name = "fzest_neon_r1_testing_alloc_field_ptr_bypass", .func = infraFzestNeonR1TestingAllocFieldPtrBypass },
    .{ .name = "fzest_neon_r1_short_read_wildcard_and_elem_size", .func = infraFzestNeonR1ShortReadWildcardAndElemSize },
    .{ .name = "fzest_neon_r1_stale_ok_out_buf_resurrects_undef", .func = infraFzestNeonR1StaleOkOutBufResurrectsUndef },
    .{ .name = "fzest_neon_r1_writer_allocating_uninit_and_escape_methods", .func = infraFzestNeonR1WriterAllocatingUninitAndEscapeMethods },
    .{ .name = "fzest_neon_r1_reader_rodata_segfault_and_struct_ptr", .func = infraFzestNeonR1ReaderRodataSegfaultAndStructPtr },
    .{ .name = "fzest_neon_r1_allocating_internal_field_access", .func = infraFzestNeonR1AllocatingInternalFieldAccess },
    .{ .name = "fzest_neon_r1_reader_buffer_uninit_taint", .func = infraFzestNeonR1ReaderBufferUninitTaint },
    .{ .name = "fzest_diag_ux_type_wall_hints", .func = infraFzestDiagUxTypeWallHints },
    .{ .name = "fzest_diag_ux_reassigned_ref_and_return_borrow", .func = infraFzestDiagUxReassignedRefAndReturnBorrow },
    .{ .name = "fzest_diag_ux_alias_conflict_three_spans", .func = infraFzestDiagUxAliasConflictThreeSpans },
    .{ .name = "fzest_diag_ux_double_free_and_leak_hints", .func = infraFzestDiagUxDoubleFreeAndLeakHints },
    .{ .name = "fzest_diag_ux_uninit_call_arg_hint", .func = infraFzestDiagUxUninitCallArgHint },
    .{ .name = "fzest_diag_ux_fzest_context_and_no_air_jargon", .func = infraFzestDiagUxFzestContextAndNoAirJargon },
    .{ .name = "fzest_array_to_vector_simd", .func = infraFzestArrayToVectorSimd },
    .{ .name = "fzest_reader_fixed_shared_borrow_soundness", .func = infraFzestReaderFixedSharedBorrowSoundness },
    .{ .name = "fzest_neon_r1_diag_ux_and_reader_fixes", .func = infraFzestNeonR1DiagUxAndReaderFixes },
    .{ .name = "fzest_structured_async_safety", .func = infraFzestStructuredAsyncSafety },
    .{ .name = "fzest_sim_io_end_to_end", .func = infraFzestSimIoEndToEnd },
    .{ .name = "fzest_stack_budget_and_dst_chaos", .func = infraFzestStackBudgetAndDstChaos },
    .{ .name = "fzest_neon_r1_static_ptr_base_forged", .func = infraFzestNeonR1StaticPtrBaseForged },
    .{ .name = "macho_aarch64_zig_text_thunks", .func = infraMachoAarch64ZigTextThunks },
    .{ .name = "macho_aarch64_global_abi_alignment", .func = infraMachoAarch64GlobalAbiAlignment },
    .{ .name = "coff_x86_64_uav_alignment_upgrade", .func = infraCoffX8664UavAlignmentUpgrade },
    .{ .name = "coff_x86_64_stack_size", .func = infraCoffX8664StackSize },
    .{ .name = "x86_64_sse2_unaligned_m128", .func = infraX8664Sse2UnalignedM128 },
};

fn runInfraSuite(
    gpa: mem.Allocator,
    arena: mem.Allocator,
    io: Io,
    compiler: []const u8,
    lib_dir: []const u8,
    global_cache: []const u8,
    cwd_path: []const u8,
    filter_substr: ?[]const u8,
    jobs: usize,
) !bool {
    const work_root = try Dir.path.join(arena, &.{ cwd_path, ".zig-cache", "zest-infra-work" });
    try Dir.cwd().deleteTree(io, work_root);
    try Dir.cwd().createDirPath(io, work_root);
    defer Dir.cwd().deleteTree(io, work_root) catch {};

    var matched_tests: std.ArrayList(InfraTest) = .empty;
    for (infra_tests) |t| {
        if (filter_substr) |f| {
            if (mem.indexOf(u8, t.name, f) == null) continue;
        }
        try matched_tests.append(arena, t);
    }

    if (matched_tests.items.len == 0) {
        std.debug.print("\nInfra tests: 0/0 passed, 0 failed\n", .{});
        return false;
    }

    const effective_jobs = @min(@max(jobs, 1), matched_tests.items.len);
    std.debug.print("Running {d} infra tests ({d} workers) using {s}...\n", .{
        matched_tests.items.len, effective_jobs, compiler,
    });

    const results = try arena.alloc(InfraResult, matched_tests.items.len);
    const worker_ctx: InfraWorkerCtx = .{
        .gpa = gpa,
        .io = io,
        .compiler = compiler,
        .lib_dir = lib_dir,
        .global_cache = global_cache,
        .work_root = work_root,
        .tests = matched_tests.items,
        .results = results,
    };
    try runBoundedPool(io, jobs, matched_tests.items.len, &worker_ctx, runInfraWorker);

    var passed: usize = 0;
    var failed: usize = 0;
    for (results) |r| {
        if (r.err_name != null) {
            failed += 1;
        } else {
            passed += 1;
        }
    }
    if (failed > 0) {
        std.debug.print("\nFailed infra tests:\n", .{});
        for (results) |r| {
            if (r.err_name) |err_name| {
                std.debug.print("  [FAIL] {s}: {s} ({d}ms)\n", .{ r.name, err_name, r.elapsed_ms });
            }
        }
    }
    std.debug.print("\nInfra tests: {d}/{d} passed, {d} failed\n", .{ passed, results.len, failed });
    return failed == 0 and results.len > 0;
}

fn infraCheckZest(_: mem.Allocator, arena: mem.Allocator, io: Io, compiler: []const u8, lib_dir: []const u8, global_cache: []const u8, dir: []const u8) !void {
    const src = try Dir.path.join(arena, &.{ dir, "ok.zest" });
    try Dir.cwd().writeFile(io, .{
        .sub_path = src,
        .data =
        \\const std = @import("std");
        \\pub fn main() void {
        \\    var x: u32 = 1;
        \\    x += 2;
        \\    std.mem.doNotOptimizeAway(x);
        \\}
        \\
        ,
    });
    const res = try std.process.run(arena, io, .{
        .argv = &.{ compiler, "check", "--zig-lib-dir", lib_dir, "--global-cache-dir", global_cache, src },
        .cwd = .{ .path = dir },
    });
    if (res.term != .exited or res.term.exited != 0) {
        std.debug.print("stderr:\n{s}\n", .{res.stderr});
        return error.CheckFailed;
    }
    const bin_path = try Dir.path.join(arena, &.{ dir, "ok" });
    if (Dir.cwd().access(io, bin_path, .{})) |_| {
        return error.UnexpectedBinaryEmitted;
    } else |_| {}
}

fn infraZestImports(_: mem.Allocator, arena: mem.Allocator, io: Io, compiler: []const u8, lib_dir: []const u8, global_cache: []const u8, dir: []const u8) !void {
    try Dir.cwd().writeFile(io, .{
        .sub_path = try Dir.path.join(arena, &.{ dir, "sub.zest" }),
        .data = "pub fn add(a: u32, b: u32) u32 { return a + b; }\n",
    });
    try Dir.cwd().writeFile(io, .{
        .sub_path = try Dir.path.join(arena, &.{ dir, "helper.zest" }),
        .data =
        \\const sub = @import("sub.zest");
        \\pub fn doubleAdd(a: u32, b: u32) u32 { return sub.add(a, b) * 2; }
        \\
        ,
    });
    const main_src = try Dir.path.join(arena, &.{ dir, "main.zig" });
    try Dir.cwd().writeFile(io, .{
        .sub_path = main_src,
        .data =
        \\const helper = @import("helper.zest");
        \\pub fn main() void {
        \\    const r = helper.doubleAdd(2, 3);
        \\    if (r != 10) @panic("wrong");
        \\}
        \\
        ,
    });
    const bin_path = try Dir.path.join(arena, &.{ dir, "app" });
    const emit_arg = try std.fmt.allocPrint(arena, "-femit-bin={s}", .{bin_path});
    const build_res = try std.process.run(arena, io, .{
        .argv = &.{ compiler, "build-exe", "--zig-lib-dir", lib_dir, "--global-cache-dir", global_cache, emit_arg, main_src },
        .cwd = .{ .path = dir },
    });
    if (build_res.term != .exited or build_res.term.exited != 0) {
        std.debug.print("build stderr:\n{s}\n", .{build_res.stderr});
        return error.BuildFailed;
    }
    const run_res = try std.process.run(arena, io, .{
        .argv = &.{bin_path},
        .cwd = .{ .path = dir },
    });
    if (run_res.term != .exited or run_res.term.exited != 0) {
        return error.RunFailed;
    }
}

fn infraJsonError(_: mem.Allocator, arena: mem.Allocator, io: Io, compiler: []const u8, lib_dir: []const u8, global_cache: []const u8, dir: []const u8) !void {
    const src = try Dir.path.join(arena, &.{ dir, "err.zest" });
    try Dir.cwd().writeFile(io, .{
        .sub_path = src,
        .data =
        \\pub fn main() void {
        \\    const x: u32 = "not a number";
        \\    _ = x;
        \\}
        \\
        ,
    });
    const res = try std.process.run(arena, io, .{
        .argv = &.{ compiler, "check", "--error-format=json", "--zig-lib-dir", lib_dir, "--global-cache-dir", global_cache, src },
        .cwd = .{ .path = dir },
    });
    if (res.term == .exited and res.term.exited == 0) {
        return error.ExpectedCompileError;
    }
    const parsed = std.json.parseFromSlice(JsonReport, arena, res.stderr, .{ .ignore_unknown_fields = true }) catch |err| {
        std.debug.print("invalid JSON ({s}):\n{s}\n", .{ @errorName(err), res.stderr });
        return error.InvalidJson;
    };
    const diags = parsed.value.diagnostics;
    if (diags.len == 0) return error.NoDiagnostics;
    const d0 = diags[0];
    if (!mem.eql(u8, d0.severity, "error")) return error.WrongSeverity;
    if (d0.message.len == 0) return error.EmptyMessage;
    const file = d0.file orelse return error.MissingFile;
    if (!mem.endsWith(u8, file, "err.zest")) return error.WrongFile;
    if (d0.line != 2) return error.WrongLine;
    if ((d0.column orelse 0) < 1) return error.WrongColumn;
}

fn infraInvalidErrorFormat(_: mem.Allocator, arena: mem.Allocator, io: Io, compiler: []const u8, lib_dir: []const u8, global_cache: []const u8, dir: []const u8) !void {
    const src = try Dir.path.join(arena, &.{ dir, "ok.zest" });
    try Dir.cwd().writeFile(io, .{ .sub_path = src, .data = "pub fn main() void {}\n" });
    const res = try std.process.run(arena, io, .{
        .argv = &.{ compiler, "check", "--error-format=xml", "--zig-lib-dir", lib_dir, "--global-cache-dir", global_cache, src },
        .cwd = .{ .path = dir },
    });
    if (res.term == .exited and res.term.exited == 0) {
        return error.ExpectedFailure;
    }
}

fn infraPlainZigCompat(_: mem.Allocator, arena: mem.Allocator, io: Io, compiler: []const u8, lib_dir: []const u8, global_cache: []const u8, dir: []const u8) !void {
    const src = try Dir.path.join(arena, &.{ dir, "plain.zig" });
    try Dir.cwd().writeFile(io, .{
        .sub_path = src,
        .data =
        \\fn helper(x: u32) u32 { return x + 1; }
        \\pub fn main() void { _ = helper(41); }
        \\
        ,
    });
    const res = try std.process.run(arena, io, .{
        .argv = &.{ compiler, "check", "--zig-lib-dir", lib_dir, "--global-cache-dir", global_cache, src },
        .cwd = .{ .path = dir },
    });
    if (res.term != .exited or res.term.exited != 0) {
        std.debug.print("stderr:\n{s}\n", .{res.stderr});
        return error.PlainZigFailed;
    }
}

fn infraCheckRejectsEmitBin(_: mem.Allocator, arena: mem.Allocator, io: Io, compiler: []const u8, lib_dir: []const u8, global_cache: []const u8, dir: []const u8) !void {
    const src = try Dir.path.join(arena, &.{ dir, "ok.zest" });
    try Dir.cwd().writeFile(io, .{ .sub_path = src, .data = "pub fn main() void {}\n" });
    const bin_path = try Dir.path.join(arena, &.{ dir, "should_not_exist" });
    const emit_arg = try std.fmt.allocPrint(arena, "-femit-bin={s}", .{bin_path});
    const res = try std.process.run(arena, io, .{
        .argv = &.{ compiler, "check", emit_arg, "--zig-lib-dir", lib_dir, "--global-cache-dir", global_cache, src },
        .cwd = .{ .path = dir },
    });
    if (res.term == .exited and res.term.exited == 0) {
        return error.ExpectedEmitBinRejected;
    }
    if (Dir.cwd().access(io, bin_path, .{})) |_| {
        return error.UnexpectedBinaryEmitted;
    } else |_| {}
}

fn infraFmtDirZest(_: mem.Allocator, arena: mem.Allocator, io: Io, compiler: []const u8, _: []const u8, _: []const u8, dir: []const u8) !void {
    const src = try Dir.path.join(arena, &.{ dir, "messy.zest" });
    try Dir.cwd().writeFile(io, .{ .sub_path = src, .data = "pub fn main()void{var x:u32=1;x+=1;_=&x;}\n" });
    const res = try std.process.run(arena, io, .{
        .argv = &.{ compiler, "fmt", "--check", dir },
        .cwd = .{ .path = dir },
    });
    // `zig fmt --check <dir>` must detect unformatted messy.zest and exit non-zero
    if (res.term == .exited and res.term.exited == 0) {
        return error.FmtDirSkippedZestFile;
    }
}

fn infraJsonCompileLog(_: mem.Allocator, arena: mem.Allocator, io: Io, compiler: []const u8, lib_dir: []const u8, global_cache: []const u8, dir: []const u8) !void {
    const src = try Dir.path.join(arena, &.{ dir, "clog.zest" });
    try Dir.cwd().writeFile(io, .{
        .sub_path = src,
        .data =
        \\pub fn main() void {
        \\    @compileLog("zest_sentinel");
        \\}
        \\
        ,
    });
    const res = try std.process.run(arena, io, .{
        .argv = &.{ compiler, "check", "--error-format=json", "--zig-lib-dir", lib_dir, "--global-cache-dir", global_cache, src },
        .cwd = .{ .path = dir },
    });
    if (res.term == .exited and res.term.exited == 0) {
        return error.ExpectedCompileLogError;
    }
    const parsed = std.json.parseFromSlice(JsonReport, arena, res.stderr, .{ .ignore_unknown_fields = true }) catch |err| {
        std.debug.print("invalid JSON ({s}):\n{s}\n", .{ @errorName(err), res.stderr });
        return error.InvalidJson;
    };
    const clog = parsed.value.compile_log orelse return error.MissingCompileLogField;
    if (mem.indexOf(u8, clog, "zest_sentinel") == null) return error.MissingCompileLogText;
}

fn infraFzestChecksPlainZig(_: mem.Allocator, arena: mem.Allocator, io: Io, compiler: []const u8, lib_dir: []const u8, global_cache: []const u8, dir: []const u8) !void {
    const src = try Dir.path.join(arena, &.{ dir, "bad.zig" });
    try Dir.cwd().writeFile(io, .{
        .sub_path = src,
        .data =
        \\const std = @import("std");
        \\fn bad(p: *u32) f32 {
        \\    const fp: *f32 = @ptrCast(p);
        \\    return fp.*;
        \\}
        \\pub fn main() void {
        \\    var x: u32 = 0x3f800000;
        \\    std.mem.doNotOptimizeAway(bad(&x));
        \\}
        \\
        ,
    });
    const res = try std.process.run(arena, io, .{
        .argv = &.{ compiler, "check", "-fzest", "--zig-lib-dir", lib_dir, "--global-cache-dir", global_cache, src },
        .cwd = .{ .path = dir },
    });
    if (res.term == .exited and res.term.exited == 0) {
        return error.ExpectedFzestError;
    }
    if (mem.indexOf(u8, res.stderr, "zest.raw.ptr_cast") == null) {
        std.debug.print("stderr:\n{s}\n", .{res.stderr});
        return error.MissingExpectedZestErrorCode;
    }
}

fn infraFzestSafeZigWithStd(_: mem.Allocator, arena: mem.Allocator, io: Io, compiler: []const u8, lib_dir: []const u8, global_cache: []const u8, dir: []const u8) !void {
    const src = try Dir.path.join(arena, &.{ dir, "safe.zig" });
    try Dir.cwd().writeFile(io, .{
        .sub_path = src,
        .data =
        \\const std = @import("std");
        \\fn compute() !u32 {
        \\    const alloc = std.heap.page_allocator;
        \\    var list: std.ArrayList(u32) = .empty;
        \\    defer list.deinit(alloc);
        \\    try list.append(alloc, 42);
        \\    return list.items[0];
        \\}
        \\pub fn main() void {
        \\    const v = compute() catch return;
        \\    std.mem.doNotOptimizeAway(v);
        \\}
        \\
        ,
    });
    const res = try std.process.run(arena, io, .{
        .argv = &.{ compiler, "check", "-fzest", "--zig-lib-dir", lib_dir, "--global-cache-dir", global_cache, src },
        .cwd = .{ .path = dir },
    });
    if (res.term != .exited or res.term.exited != 0) {
        std.debug.print("stderr:\n{s}\n", .{res.stderr});
        return error.FzestSafeZigFailed;
    }
}

fn infraNoFzestAllowsUnsafe(_: mem.Allocator, arena: mem.Allocator, io: Io, compiler: []const u8, lib_dir: []const u8, global_cache: []const u8, dir: []const u8) !void {
    const src = try Dir.path.join(arena, &.{ dir, "bad.zig" });
    try Dir.cwd().writeFile(io, .{
        .sub_path = src,
        .data =
        \\const std = @import("std");
        \\fn bad(p: *u32) f32 {
        \\    const fp: *f32 = @ptrCast(p);
        \\    return fp.*;
        \\}
        \\pub fn main() void {
        \\    var x: u32 = 0x3f800000;
        \\    std.mem.doNotOptimizeAway(bad(&x));
        \\}
        \\
        ,
    });
    const res = try std.process.run(arena, io, .{
        .argv = &.{ compiler, "check", "--zig-lib-dir", lib_dir, "--global-cache-dir", global_cache, src },
        .cwd = .{ .path = dir },
    });
    if (res.term != .exited or res.term.exited != 0) {
        std.debug.print("stderr:\n{s}\n", .{res.stderr});
        return error.PlainZigCompatBroken;
    }
}

fn infraZestFileIgnoresFnoZest(_: mem.Allocator, arena: mem.Allocator, io: Io, compiler: []const u8, lib_dir: []const u8, global_cache: []const u8, dir: []const u8) !void {
    const src = try Dir.path.join(arena, &.{ dir, "bad.zest" });
    try Dir.cwd().writeFile(io, .{
        .sub_path = src,
        .data =
        \\const std = @import("std");
        \\fn bad(p: *u32) f32 {
        \\    const fp: *f32 = @ptrCast(p);
        \\    return fp.*;
        \\}
        \\pub fn main() void {
        \\    var x: u32 = 0x3f800000;
        \\    std.mem.doNotOptimizeAway(bad(&x));
        \\}
        \\
        ,
    });
    const res = try std.process.run(arena, io, .{
        .argv = &.{ compiler, "check", "-fno-zest", "--zig-lib-dir", lib_dir, "--global-cache-dir", global_cache, src },
        .cwd = .{ .path = dir },
    });
    if (res.term == .exited and res.term.exited == 0) {
        return error.ExpectedZestFileError;
    }
    if (mem.indexOf(u8, res.stderr, "zest.raw.ptr_cast") == null) {
        std.debug.print("stderr:\n{s}\n", .{res.stderr});
        return error.MissingExpectedZestErrorCode;
    }
}

fn infraFzestMultiModuleIsolation(_: mem.Allocator, arena: mem.Allocator, io: Io, compiler: []const u8, lib_dir: []const u8, global_cache: []const u8, dir: []const u8) !void {
    const dep_src = try Dir.path.join(arena, &.{ dir, "dep.zig" });
    try Dir.cwd().writeFile(io, .{
        .sub_path = dep_src,
        .data =
        \\pub fn bits(x: u32) f32 {
        \\    const fp: *const f32 = @ptrCast(&x);
        \\    return fp.*;
        \\}
        \\
        ,
    });
    const core_src = try Dir.path.join(arena, &.{ dir, "core.zig" });
    try Dir.cwd().writeFile(io, .{
        .sub_path = core_src,
        .data =
        \\pub fn add(a: u32, b: u32) u32 {
        \\    return a + b;
        \\}
        \\
        ,
    });
    const root_src = try Dir.path.join(arena, &.{ dir, "root.zig" });
    try Dir.cwd().writeFile(io, .{
        .sub_path = root_src,
        .data =
        \\const std = @import("std");
        \\const dep = @import("dep");
        \\const core = @import("core");
        \\pub fn main() void {
        \\    std.mem.doNotOptimizeAway(dep.bits(core.add(0x3f800000, 0)));
        \\}
        \\
        ,
    });
    const res = try std.process.run(arena, io, .{
        .argv = &.{
            compiler,
            "check",
            "--zig-lib-dir",
            lib_dir,
            "--global-cache-dir",
            global_cache,
            "--dep",
            "dep",
            "--dep",
            "core",
            try std.fmt.allocPrint(arena, "-Mroot={s}", .{root_src}),
            try std.fmt.allocPrint(arena, "-Mdep={s}", .{dep_src}),
            "-fzest",
            try std.fmt.allocPrint(arena, "-Mcore={s}", .{core_src}),
        },
        .cwd = .{ .path = dir },
    });
    if (res.term != .exited or res.term.exited != 0) {
        std.debug.print("stderr:\n{s}\n", .{res.stderr});
        return error.FzestLeakedToDepModule;
    }
}

fn assertZestTypeWallClean(arena: mem.Allocator, res: std.process.RunResult, forbid_substring: []const u8) !void {
    if (res.term != .exited or res.term.exited >= 128 or mem.indexOf(u8, res.stderr, "panic:") != null) {
        std.debug.print("stderr:\n{s}\n", .{res.stderr});
        return error.CompilerCrashed;
    }
    const parsed = std.json.parseFromSlice(JsonReport, arena, res.stderr, .{ .ignore_unknown_fields = true }) catch |err| {
        std.debug.print("invalid JSON ({s}):\n{s}\n", .{ @errorName(err), res.stderr });
        return error.InvalidJson;
    };
    const diags = parsed.value.diagnostics;
    if (diags.len == 0) {
        std.debug.print("expected zest.core.type_wall diagnostics, got none\n", .{});
        return error.MissingExpectedTypeWall;
    }
    var saw_type_wall = false;
    for (diags) |d| {
        if (!mem.startsWith(u8, d.message, "zest.")) {
            std.debug.print("unexpected non-zest diagnostic: {s}\n", .{d.message});
            return error.UnexpectedNonZestError;
        }
        if (mem.indexOf(u8, d.message, forbid_substring) != null) {
            std.debug.print("unexpected forbidden diagnostic ({s}): {s}\n", .{ forbid_substring, d.message });
            return error.UnexpectedForbiddenDiagnostic;
        }
        if (mem.startsWith(u8, d.message, "zest.core.type_wall")) {
            saw_type_wall = true;
        }
    }
    if (!saw_type_wall) {
        std.debug.print("stderr:\n{s}\n", .{res.stderr});
        return error.MissingExpectedTypeWall;
    }
}

fn infraFzestCyclicDoublyLinkedListNoHang(_: mem.Allocator, arena: mem.Allocator, io: Io, compiler: []const u8, lib_dir: []const u8, global_cache: []const u8, dir: []const u8) !void {
    const src = try Dir.path.join(arena, &.{ dir, "cyclic_dll_ok.zig" });
    try Dir.cwd().writeFile(io, .{
        .sub_path = src,
        .data =
        \\const std = @import("std");
        \\const Node = struct {
        \\    prev: ?*Node = null,
        \\    next: ?*Node = null,
        \\    data: u32 = 0,
        \\};
        \\const List = struct {
        \\    first: ?*Node = null,
        \\    last: ?*Node = null,
        \\    inline fn insertAfter(list: *List, node: *Node, new_node: *Node) void {
        \\        new_node.prev = node;
        \\        if (node.next) |next_node| {
        \\            new_node.next = next_node;
        \\            next_node.prev = new_node;
        \\        } else {
        \\            new_node.next = null;
        \\            list.last = new_node;
        \\        }
        \\        node.next = new_node;
        \\    }
        \\    inline fn insertBefore(list: *List, node: *Node, new_node: *Node) void {
        \\        new_node.next = node;
        \\        if (node.prev) |prev_node| {
        \\            new_node.prev = prev_node;
        \\            prev_node.next = new_node;
        \\        } else {
        \\            new_node.prev = null;
        \\            list.first = new_node;
        \\        }
        \\        node.prev = new_node;
        \\    }
        \\    inline fn append(list: *List, new_node: *Node) void {
        \\        if (list.last) |last| {
        \\            list.insertAfter(last, new_node);
        \\        } else {
        \\            list.prepend(new_node);
        \\        }
        \\    }
        \\    inline fn prepend(list: *List, new_node: *Node) void {
        \\        if (list.first) |first| {
        \\            list.insertBefore(first, new_node);
        \\        } else {
        \\            list.first = new_node;
        \\            list.last = new_node;
        \\            new_node.prev = null;
        \\            new_node.next = null;
        \\        }
        \\    }
        \\    inline fn remove(list: *List, node: *Node) void {
        \\        if (node.prev) |prev_node| {
        \\            prev_node.next = node.next;
        \\        } else {
        \\            list.first = node.next;
        \\        }
        \\        if (node.next) |next_node| {
        \\            next_node.prev = node.prev;
        \\        } else {
        \\            list.last = node.prev;
        \\        }
        \\    }
        \\};
        \\fn sink(n: ?*Node) u32 {
        \\    if (n) |p| return p.data;
        \\    return 0;
        \\}
        \\fn buildList() ?*Node {
        \\    var list: List = .{};
        \\    var n1: Node = .{ .data = 1 };
        \\    var n2: Node = .{ .data = 2 };
        \\    var n3: Node = .{ .data = 3 };
        \\    var n4: Node = .{ .data = 4 };
        \\    list.append(&n1);
        \\    list.append(&n2);
        \\    list.prepend(&n3);
        \\    list.insertAfter(&n1, &n4);
        \\    list.remove(&n2);
        \\    list.append(&n2);
        \\    list.remove(&n3);
        \\    list.prepend(&n3);
        \\    std.mem.doNotOptimizeAway(sink(list.first));
        \\    return list.first;
        \\}
        \\pub fn main() void {
        \\    std.mem.doNotOptimizeAway(buildList());
        \\}
        \\
        ,
    });
    const res = try std.process.run(arena, io, .{
        .argv = &.{ compiler, "check", "-fzest", "--error-format=json", "--zig-lib-dir", lib_dir, "--global-cache-dir", global_cache, src },
        .cwd = .{ .path = dir },
    });
    try assertZestTypeWallClean(arena, res, "zest.uninit.");
}

fn infraFzestCyclicDoublyLinkedListDetectsUninit(_: mem.Allocator, arena: mem.Allocator, io: Io, compiler: []const u8, lib_dir: []const u8, global_cache: []const u8, dir: []const u8) !void {
    // Also exercises partial-path precision: `pair.a` (field 0) is initialized and visited
    // before `pair.b` (field 1, uninitialized) on the same stack slot, ensuring the visited
    // key distinguishes distinct field paths on the same `alloc_idx`.
    const src = try Dir.path.join(arena, &.{ dir, "cyclic_dll_uninit.zig" });
    try Dir.cwd().writeFile(io, .{
        .sub_path = src,
        .data =
        \\const std = @import("std");
        \\const Pair = struct {
        \\    a: u32,
        \\    b: u32,
        \\};
        \\const Node = struct {
        \\    prev: ?*Node = null,
        \\    next: ?*Node = null,
        \\    ok_ptr: ?*u32 = null,
        \\    bad_ptr: ?*u32 = null,
        \\};
        \\fn sink(n: *Node) u32 {
        \\    if (n.next) |nx| {
        \\        if (nx.bad_ptr) |p| return p.*;
        \\    }
        \\    return 0;
        \\}
        \\fn buildCyclicWithUninit(out: *?*Node) void {
        \\    var pair: Pair = .{ .a = 7, .b = undefined };
        \\    var n1: Node = .{ .ok_ptr = &pair.a };
        \\    var n2: Node = .{ .bad_ptr = &pair.b };
        \\    n1.next = &n2;
        \\    n2.prev = &n1;
        \\    n2.next = &n1;
        \\    n1.prev = &n2;
        \\    std.mem.doNotOptimizeAway(sink(&n1));
        \\    out.* = &n1;
        \\}
        \\pub fn main() void {
        \\    var slot: ?*Node = null;
        \\    buildCyclicWithUninit(&slot);
        \\    std.mem.doNotOptimizeAway(slot);
        \\}
        \\
        ,
    });
    const res = try std.process.run(arena, io, .{
        .argv = &.{ compiler, "check", "-fzest", "--zig-lib-dir", lib_dir, "--global-cache-dir", global_cache, src },
        .cwd = .{ .path = dir },
    });
    if (res.term != .exited or res.term.exited == 0) {
        std.debug.print("stderr:\n{s}\n", .{res.stderr});
        return error.ExpectedUninitError;
    }
    if (mem.indexOf(u8, res.stderr, "zest.uninit.read") == null) {
        std.debug.print("stderr:\n{s}\n", .{res.stderr});
        return error.MissingExpectedUninitReadError;
    }
}

fn infraFzestCyclicMutuallyRecursiveTypesNoHang(_: mem.Allocator, arena: mem.Allocator, io: Io, compiler: []const u8, lib_dir: []const u8, global_cache: []const u8, dir: []const u8) !void {
    const src = try Dir.path.join(arena, &.{ dir, "cyclic_graph_ok.zig" });
    try Dir.cwd().writeFile(io, .{
        .sub_path = src,
        .data =
        \\const std = @import("std");
        \\const A = struct {
        \\    b0: ?*B = null, b1: ?*B = null, b2: ?*B = null, b3: ?*B = null, b4: ?*B = null,
        \\    c0: ?*C = null, c1: ?*C = null, c2: ?*C = null, c3: ?*C = null, c4: ?*C = null,
        \\    ca: ?*const ConstA = null,
        \\};
        \\const B = struct {
        \\    a0: ?*A = null, a1: ?*A = null, a2: ?*A = null, a3: ?*A = null, a4: ?*A = null,
        \\    c0: ?*C = null, c1: ?*C = null, c2: ?*C = null, c3: ?*C = null, c4: ?*C = null,
        \\};
        \\const C = struct {
        \\    a0: ?*A = null, a1: ?*A = null, a2: ?*A = null, a3: ?*A = null, a4: ?*A = null,
        \\    b0: ?*B = null, b1: ?*B = null, b2: ?*B = null, b3: ?*B = null, b4: ?*B = null,
        \\    tag: u32 = 0,
        \\};
        \\const ConstA = struct {
        \\    b0: ?*const ConstB = null, b1: ?*const ConstB = null, b2: ?*const ConstB = null,
        \\    b3: ?*const ConstB = null, b4: ?*const ConstB = null, b5: ?*const ConstB = null,
        \\};
        \\const ConstB = struct {
        \\    a0: ?*const ConstA = null, a1: ?*const ConstA = null, a2: ?*const ConstA = null,
        \\    a3: ?*const ConstA = null, a4: ?*const ConstA = null, a5: ?*const ConstA = null,
        \\    val: u32 = 0,
        \\};
        \\comptime {
        \\    _ = @sizeOf(B);
        \\    _ = @sizeOf(C);
        \\    _ = @sizeOf(ConstB);
        \\}
        \\fn touch(a: *A, ca: *const ConstA) u32 {
        \\    var acc: u32 = 0;
        \\    if (a.c0) |c| acc += c.tag;
        \\    if (ca.b0) |cb| acc += cb.val;
        \\    return acc;
        \\}
        \\pub fn main() void {
        \\    var a: A = .{};
        \\    const ca: ConstA = .{};
        \\    std.mem.doNotOptimizeAway(touch(&a, &ca));
        \\}
        \\
        ,
    });
    const res = try std.process.run(arena, io, .{
        .argv = &.{ compiler, "check", "-fzest", "--error-format=json", "--zig-lib-dir", lib_dir, "--global-cache-dir", global_cache, src },
        .cwd = .{ .path = dir },
    });
    try assertZestTypeWallClean(arena, res, "allowzero pointers are forbidden");
}

fn infraFzestCyclicMutuallyRecursiveTypesDetectsAllowZero(_: mem.Allocator, arena: mem.Allocator, io: Io, compiler: []const u8, lib_dir: []const u8, global_cache: []const u8, dir: []const u8) !void {
    const src = try Dir.path.join(arena, &.{ dir, "cyclic_graph_allowzero.zig" });
    try Dir.cwd().writeFile(io, .{
        .sub_path = src,
        .data =
        \\const std = @import("std");
        \\const A = struct {
        \\    b0: ?*B = null, b1: ?*B = null, b2: ?*B = null, b3: ?*B = null, b4: ?*B = null,
        \\    b5: ?*B = null, b6: ?*B = null, b7: ?*B = null, b8: ?*B = null, b9: ?*B = null,
        \\};
        \\const B = struct {
        \\    a0: ?*A = null, a1: ?*A = null, a2: ?*A = null, a3: ?*A = null, a4: ?*A = null,
        \\    c0: ?*C = null, c1: ?*C = null, c2: ?*C = null, c3: ?*C = null, c4: ?*C = null,
        \\};
        \\const C = struct {
        \\    a0: ?*A = null, a1: ?*A = null, a2: ?*A = null, a3: ?*A = null, a4: ?*A = null,
        \\    b0: ?*B = null, b1: ?*B = null, b2: ?*B = null, b3: ?*B = null, b4: ?*B = null,
        \\    bad_ptr: ?*allowzero u8 = null,
        \\};
        \\comptime {
        \\    // Force layout resolution for B and C so typeContainsAllowZeroPtr must walk
        \\    // the cyclic A <-> B <-> C pointer graph to reach C.bad_ptr.
        \\    _ = @sizeOf(B);
        \\    _ = @sizeOf(C);
        \\}
        \\fn touch(a: *A) u32 {
        \\    if (a.b0 != null) return 1;
        \\    return 0;
        \\}
        \\pub fn main() void {
        \\    var a: A = .{};
        \\    std.mem.doNotOptimizeAway(touch(&a));
        \\}
        \\
        ,
    });
    const res = try std.process.run(arena, io, .{
        .argv = &.{ compiler, "check", "-fzest", "--zig-lib-dir", lib_dir, "--global-cache-dir", global_cache, src },
        .cwd = .{ .path = dir },
    });
    if (res.term != .exited or res.term.exited == 0) {
        std.debug.print("stderr:\n{s}\n", .{res.stderr});
        return error.ExpectedAllowZeroError;
    }
    if (mem.indexOf(u8, res.stderr, "zest.raw.ptr_cast: allowzero pointers are forbidden") == null) {
        std.debug.print("stderr:\n{s}\n", .{res.stderr});
        return error.MissingAllowZeroError;
    }
}

fn infraFzestCyclicBoundedArrayNoHang(_: mem.Allocator, arena: mem.Allocator, io: Io, compiler: []const u8, lib_dir: []const u8, global_cache: []const u8, dir: []const u8) !void {
    // 16 self-pointer fields + repeated calls inside a loop stress both
    // `UninitChecker.untrusted_ptr_memo` and `joinVal`/`valEql` DAG identity short-circuiting.
    const src = try Dir.path.join(arena, &.{ dir, "cyclic_ba.zig" });
    try Dir.cwd().writeFile(io, .{
        .sub_path = src,
        .data =
        \\const std = @import("std");
        \\const CyclicNode = struct {
        \\    p0: ?*CyclicNode = null,
        \\    p1: ?*CyclicNode = null,
        \\    p2: ?*CyclicNode = null,
        \\    p3: ?*CyclicNode = null,
        \\    p4: ?*CyclicNode = null,
        \\    p5: ?*CyclicNode = null,
        \\    p6: ?*CyclicNode = null,
        \\    p7: ?*CyclicNode = null,
        \\    p8: ?*CyclicNode = null,
        \\    p9: ?*CyclicNode = null,
        \\    p10: ?*CyclicNode = null,
        \\    p11: ?*CyclicNode = null,
        \\    p12: ?*CyclicNode = null,
        \\    p13: ?*CyclicNode = null,
        \\    p14: ?*CyclicNode = null,
        \\    p15: ?*CyclicNode = null,
        \\    buf: std.zest.BoundedArray(u32, 4) = .{},
        \\};
        \\fn touch(n: *CyclicNode) usize {
        \\    return n.buf.len;
        \\}
        \\fn touch2(n: *CyclicNode) usize {
        \\    return n.buf.len + 1;
        \\}
        \\pub fn main() void {
        \\    var n: CyclicNode = .{};
        \\    var i: usize = 0;
        \\    while (i < 4) : (i += 1) {
        \\        std.mem.doNotOptimizeAway(touch(&n));
        \\        std.mem.doNotOptimizeAway(touch2(&n));
        \\    }
        \\}
        \\
        ,
    });
    const res = try std.process.run(arena, io, .{
        .argv = &.{ compiler, "check", "-fzest", "--error-format=json", "--zig-lib-dir", lib_dir, "--global-cache-dir", global_cache, src },
        .cwd = .{ .path = dir },
    });
    try assertZestTypeWallClean(arena, res, "zest.uninit.");
}

fn infraFzestDeepWrapperNoMemoPoison(_: mem.Allocator, arena: mem.Allocator, io: Io, compiler: []const u8, lib_dir: []const u8, global_cache: []const u8, dir: []const u8) !void {
    // Regression test for depth-truncated cache poisoning in `buildUntrustedTypeValMemo`:
    // `Outer.deep` reaches `*DeepTarget` at depth 30, where traversing `DeepTarget`'s 36
    // wrapper layers hits `depth >= 64` before reaching `OutSlice`. That truncated result
    // must NOT poison `untrusted_ptr_memo` for the shallower sibling `Outer.shallow`
    // (which reaches `OutSlice` at depth ~39), so reading `o.shallow...buf[0]` via an
    // inlined projection must still catch `zest.uninit.read` with zero non-zest errors.
    const src = try Dir.path.join(arena, &.{ dir, "deep_memo_poison.zig" });
    try Dir.cwd().writeFile(io, .{
        .sub_path = src,
        .data =
        \\const std = @import("std");
        \\fn Wrap(comptime n: usize, comptime Inner: type) type {
        \\    if (n == 0) return struct { v: Inner };
        \\    return struct { next: Wrap(n - 1, Inner) };
        \\}
        \\inline fn initWrap(comptime n: usize, comptime Inner: type, val: Inner) Wrap(n, Inner) {
        \\    if (n == 0) return .{ .v = val };
        \\    return .{ .next = initWrap(n - 1, Inner, val) };
        \\}
        \\inline fn unwrapVal(comptime n: usize, comptime Inner: type, w: *const Wrap(n, Inner)) *const Inner {
        \\    if (n == 0) return &w.v;
        \\    return unwrapVal(n - 1, Inner, &w.next);
        \\}
        \\const DeepTarget = struct {
        \\    inner: Wrap(36, std.zest.OutSlice(u8)),
        \\};
        \\const Outer = struct {
        \\    deep: Wrap(28, *DeepTarget),
        \\    shallow: *DeepTarget,
        \\};
        \\var g_buf: [4]u8 = .{ 1, 2, 3, 4 };
        \\var g_target: DeepTarget = .{ .inner = initWrap(36, std.zest.OutSlice(u8), .{ .buf = &g_buf, .pos = 4 }) };
        \\fn makeOuter() Outer {
        \\    return .{
        \\        .deep = initWrap(28, *DeepTarget, &g_target),
        \\        .shallow = &g_target,
        \\    };
        \\}
        \\fn readShallow() u8 {
        \\    const o = makeOuter();
        \\    const os = unwrapVal(36, std.zest.OutSlice(u8), &o.shallow.inner);
        \\    return os.buf[0];
        \\}
        \\pub fn main() void {
        \\    std.mem.doNotOptimizeAway(readShallow());
        \\}
        \\
        ,
    });
    const res = try std.process.run(arena, io, .{
        .argv = &.{ compiler, "check", "-fzest", "--error-format=json", "--zig-lib-dir", lib_dir, "--global-cache-dir", global_cache, src },
        .cwd = .{ .path = dir },
    });
    if (res.term != .exited or res.term.exited == 0) {
        std.debug.print("stderr:\n{s}\n", .{res.stderr});
        return error.ExpectedUninitReadError;
    }
    const parsed = std.json.parseFromSlice(JsonReport, arena, res.stderr, .{ .ignore_unknown_fields = true }) catch |err| {
        std.debug.print("invalid JSON ({s}):\n{s}\n", .{ @errorName(err), res.stderr });
        return error.InvalidJson;
    };
    var saw_uninit = false;
    for (parsed.value.diagnostics) |d| {
        if (!mem.startsWith(u8, d.message, "zest.")) {
            std.debug.print("unexpected non-zest diagnostic: {s}\n", .{d.message});
            return error.UnexpectedNonZestError;
        }
        if (mem.startsWith(u8, d.message, "zest.uninit.read")) {
            saw_uninit = true;
        }
    }
    if (!saw_uninit) {
        std.debug.print("stderr:\n{s}\n", .{res.stderr});
        return error.MissingExpectedUninitReadError;
    }
}

fn assertFzestExpectCode(
    arena: mem.Allocator,
    io: Io,
    compiler: []const u8,
    lib_dir: []const u8,
    global_cache: []const u8,
    dir: []const u8,
    filename: []const u8,
    source: []const u8,
    use_test_cmd: bool,
    expected_code: ?[]const u8,
) !void {
    const src = try Dir.path.join(arena, &.{ dir, filename });
    try Dir.cwd().writeFile(io, .{ .sub_path = src, .data = source });
    const argv_check = [_][]const u8{ compiler, "check", "-fzest", "--error-format=json", "--zig-lib-dir", lib_dir, "--global-cache-dir", global_cache, src };
    const argv_test = [_][]const u8{ compiler, "test", "-fzest", "--test-no-exec", "--error-format=json", "--zig-lib-dir", lib_dir, "--global-cache-dir", global_cache, src };
    const res = try std.process.run(arena, io, .{
        .argv = if (use_test_cmd) &argv_test else &argv_check,
        .cwd = .{ .path = dir },
    });
    if (expected_code) |code| {
        if (res.term != .exited or res.term.exited == 0) {
            std.debug.print("[{s}] expected error '{s}', got exit 0\nstderr:\n{s}\n", .{ filename, code, res.stderr });
            return error.ExpectedError;
        }
        const parsed = std.json.parseFromSlice(JsonReport, arena, res.stderr, .{ .ignore_unknown_fields = true }) catch |err| {
            std.debug.print("[{s}] invalid JSON ({s}):\n{s}\n", .{ filename, @errorName(err), res.stderr });
            return error.InvalidJson;
        };
        var saw_expected = false;
        for (parsed.value.diagnostics) |d| {
            if (!mem.startsWith(u8, d.message, "zest.")) {
                std.debug.print("[{s}] unexpected non-zest error: {s}\n", .{ filename, d.message });
                return error.UnexpectedNonZestError;
            }
            if (mem.startsWith(u8, d.message, code)) {
                saw_expected = true;
            }
        }
        if (!saw_expected) {
            std.debug.print("[{s}] expected '{s}', stderr:\n{s}\n", .{ filename, code, res.stderr });
            return error.MissingExpectedErrorCode;
        }
    } else {
        if (res.term != .exited or res.term.exited != 0) {
            std.debug.print("[{s}] expected pass, stderr:\n{s}\n", .{ filename, res.stderr });
            return error.UnexpectedFailure;
        }
    }
}

fn infraFzestStdTestingAllocatorAllowed(_: mem.Allocator, arena: mem.Allocator, io: Io, compiler: []const u8, lib_dir: []const u8, global_cache: []const u8, dir: []const u8) !void {
    try assertFzestExpectCode(arena, io, compiler, lib_dir, global_cache, dir, "testing_alloc_ok.zig",
        \\const std = @import("std");
        \\test "std.testing.allocator allowed" {
        \\    const alloc = std.testing.allocator;
        \\    var list: std.ArrayList(u32) = .empty;
        \\    defer list.deinit(alloc);
        \\    try list.append(alloc, 42);
        \\    try std.testing.expectEqual(@as(u32, 42), list.items[0]);
        \\}
        \\
    , true, null);
}

fn infraFzestUserSafeAllocatorGlobalRejected(_: mem.Allocator, arena: mem.Allocator, io: Io, compiler: []const u8, lib_dir: []const u8, global_cache: []const u8, dir: []const u8) !void {
    // Arbitrary user mutable SafeAllocator global (even wrapped in comptime Allocator like
    // std.testing.allocator) MUST still be rejected with zest.core.global_mut.
    try assertFzestExpectCode(arena, io, compiler, lib_dir, global_cache, dir, "user_safe_alloc_global.zig",
        \\const std = @import("std");
        \\var user_safe_alloc: std.heap.SafeAllocator = .init(std.heap.page_allocator, .{});
        \\const user_alloc = user_safe_alloc.allocator();
        \\test "user mutable SafeAllocator global rejected" {
        \\    var list: std.ArrayList(u32) = .empty;
        \\    defer list.deinit(user_alloc);
        \\    try list.append(user_alloc, 1);
        \\}
        \\
    , true, "zest.core.global_mut");

    // Direct mutation of std.testing.allocator_instance MUST still be rejected.
    try assertFzestExpectCode(arena, io, compiler, lib_dir, global_cache, dir, "direct_mut_testing_alloc.zig",
        \\const std = @import("std");
        \\test "direct store to testing.allocator_instance rejected" {
        \\    std.testing.allocator_instance.canary = 0;
        \\}
        \\
    , true, "zest.core.global_mut");
}

fn infraFzestMemmoveOverlapAllowedMemcpyRejected(_: mem.Allocator, arena: mem.Allocator, io: Io, compiler: []const u8, lib_dir: []const u8, global_cache: []const u8, dir: []const u8) !void {
    // Positive: overlapping @memmove (direct, via inline helper, and via named slices).
    try assertFzestExpectCode(arena, io, compiler, lib_dir, global_cache, dir, "memmove_ok.zig",
        \\const std = @import("std");
        \\inline fn moveSlice(comptime T: type, dst: []T, src: []const T) void {
        \\    @memmove(dst, src);
        \\}
        \\fn rotateLeft(items: []u8) void {
        \\    if (items.len < 2) return;
        \\    const tmp = items[0];
        \\    moveSlice(u8, items[0 .. items.len - 1], items[1..items.len]);
        \\    items[items.len - 1] = tmp;
        \\}
        \\fn rotateNamed(items: []u8) void {
        \\    if (items.len < 2) return;
        \\    const dst = items[0 .. items.len - 1];
        \\    const src: []const u8 = items[1..items.len];
        \\    @memmove(dst, src);
        \\}
        \\pub fn main() void {
        \\    var buf = [_]u8{ 1, 2, 3, 4 };
        \\    rotateLeft(&buf);
        \\    rotateNamed(&buf);
        \\    std.mem.doNotOptimizeAway(buf[0]);
        \\}
        \\
    , false, null);

    // Negative 1: overlapping @memcpy MUST still be rejected.
    try assertFzestExpectCode(arena, io, compiler, lib_dir, global_cache, dir, "memcpy_overlap_bad.zig",
        \\const std = @import("std");
        \\fn badCopy(items: []u8) void {
        \\    @memcpy(items[0 .. items.len - 1], items[1..items.len]);
        \\}
        \\pub fn main() void {
        \\    var buf = [_]u8{ 1, 2, 3, 4 };
        \\    badCopy(&buf);
        \\    std.mem.doNotOptimizeAway(buf[0]);
        \\}
        \\
    , false, "zest.core.alias_conflict");

    // Negative 2: @memmove while an UNRELATED third borrow is still live MUST still be rejected.
    try assertFzestExpectCode(arena, io, compiler, lib_dir, global_cache, dir, "memmove_third_borrow_bad.zig",
        \\const std = @import("std");
        \\fn badThirdBorrow(items: []u8) u8 {
        \\    const p = &items[2];
        \\    @memmove(items[0..3], items[1..4]);
        \\    return p.*;
        \\}
        \\pub fn main() void {
        \\    var buf = [_]u8{ 1, 2, 3, 4 };
        \\    std.mem.doNotOptimizeAway(badThirdBorrow(&buf));
        \\}
        \\
    , false, "zest.core.alias_conflict");
}

fn infraFzestIoWriterFixedAndReaderOutBufs(_: mem.Allocator, arena: mem.Allocator, io: Io, compiler: []const u8, lib_dir: []const u8, global_cache: []const u8, dir: []const u8) !void {
    // Positive: Writer.fixed(&undef_buf), Reader.readSliceAll, readSliceEndian, readSliceShort prefix.
    try assertFzestExpectCode(arena, io, compiler, lib_dir, global_cache, dir, "io_uninit_ok.zig",
        \\const std = @import("std");
        \\fn writeGreeting(w: *std.Io.Writer) !void {
        \\    try w.writeAll("hello ");
        \\    try w.print("{d}", .{42});
        \\}
        \\fn roundtrip() !u8 {
        \\    var buf: [64]u8 = undefined;
        \\    var w: std.Io.Writer = .fixed(&buf);
        \\    try writeGreeting(&w);
        \\    const written = w.buffered();
        \\
        \\    var r: std.Io.Reader = .fixed(written);
        \\    var head: [4]u8 = undefined;
        \\    try r.readSliceAll(&head);
        \\
        \\    var ints: [1]u16 = undefined;
        \\    try r.readSliceEndian(u16, &ints, .little);
        \\    var ints_be: [1]u16 = undefined;
        \\    try r.readSliceEndian(u16, &ints_be, .big);
        \\
        \\    var tail: [16]u8 = undefined;
        \\    const n = try r.readSliceShort(&tail);
        \\    const tail_slice = tail[0..n];
        \\    const tail_b: u8 = if (tail_slice.len > 0) tail_slice[0] else 0;
        \\
        \\    var r2: std.Io.Reader = .fixed(written);
        \\    var chunk: [4]u8 = undefined;
        \\    var acc: u8 = 0;
        \\    while (r2.readSliceShort(&chunk)) |sz| {
        \\        if (sz == 0) break;
        \\        acc +%= chunk[0..sz][0];
        \\        if (sz < chunk.len) break;
        \\    } else |err| return err;
        \\
        \\    return head[0] +% @as(u8, @truncate(ints[0] +% ints_be[0])) +% tail_b +% acc;
        \\}
        \\pub fn main() void {
        \\    std.mem.doNotOptimizeAway(roundtrip() catch 0);
        \\}
        \\
    , false, null);

    // Negative 1: reading buf[0] directly after Writer.fixed(&buf) MUST still fail.
    try assertFzestExpectCode(arena, io, compiler, lib_dir, global_cache, dir, "io_writer_fixed_raw_buf_read.zig",
        \\const std = @import("std");
        \\fn bad() u8 {
        \\    var buf: [32]u8 = undefined;
        \\    var w: std.Io.Writer = .fixed(&buf);
        \\    _ = &w;
        \\    return buf[0];
        \\}
        \\pub fn main() void {
        \\    std.mem.doNotOptimizeAway(bad());
        \\}
        \\
    , false, "zest.uninit.read");

    // Negative 2: reading w.buffer[0] directly after Writer.fixed(&buf) MUST still fail.
    try assertFzestExpectCode(arena, io, compiler, lib_dir, global_cache, dir, "io_writer_fixed_field_buf_read.zig",
        \\const std = @import("std");
        \\fn bad() u8 {
        \\    var buf: [32]u8 = undefined;
        \\    const w: std.Io.Writer = .fixed(&buf);
        \\    return w.buffer[0];
        \\}
        \\pub fn main() void {
        \\    std.mem.doNotOptimizeAway(bad());
        \\}
        \\
    , false, "zest.uninit.read");

    // Negative 3: mutating w.end directly MUST fail (breaks initialized-prefix invariant).
    try assertFzestExpectCode(arena, io, compiler, lib_dir, global_cache, dir, "io_writer_mut_end_bad.zig",
        \\const std = @import("std");
        \\fn bad() u8 {
        \\    var buf: [32]u8 = undefined;
        \\    var w: std.Io.Writer = .fixed(&buf);
        \\    w.end = 4;
        \\    return w.buffered()[0];
        \\}
        \\pub fn main() void {
        \\    std.mem.doNotOptimizeAway(bad());
        \\}
        \\
    , false, "zest.uninit.read");

    // Negative 4: reading out-buffer on error path of readSliceAll MUST fail.
    try assertFzestExpectCode(arena, io, compiler, lib_dir, global_cache, dir, "io_reader_err_path_bad.zig",
        \\const std = @import("std");
        \\fn bad() u8 {
        \\    var r: std.Io.Reader = .fixed("ab");
        \\    var out: [8]u8 = undefined;
        \\    r.readSliceAll(&out) catch {
        \\        return out[0];
        \\    };
        \\    return out[0];
        \\}
        \\pub fn main() void {
        \\    std.mem.doNotOptimizeAway(bad());
        \\}
        \\
    , false, "zest.uninit.read");

    // Negative 5: reading past short-read prefix (buf[0] unchecked) MUST fail.
    try assertFzestExpectCode(arena, io, compiler, lib_dir, global_cache, dir, "io_reader_short_raw_read_bad.zig",
        \\const std = @import("std");
        \\fn bad() !u8 {
        \\    var r: std.Io.Reader = .fixed("ab");
        \\    var out: [8]u8 = undefined;
        \\    _ = try r.readSliceShort(&out);
        \\    return out[7];
        \\}
        \\pub fn main() void {
        \\    std.mem.doNotOptimizeAway(bad() catch 0);
        \\}
        \\
    , false, "zest.uninit.read");
}

fn infraFzestStdIoTypeWallAndSoundness(_: mem.Allocator, arena: mem.Allocator, io: Io, compiler: []const u8, lib_dir: []const u8, global_cache: []const u8, dir: []const u8) !void {
    // Positive: std.Io, *std.Io.Writer, *std.Io.Reader, std.Io.Writer.Allocating with proper deinit.
    try assertFzestExpectCode(arena, io, compiler, lib_dir, global_cache, dir, "std_io_ok.zig",
        \\const std = @import("std");
        \\const Ctx = struct {
        \\    alloc: std.mem.Allocator,
        \\    io: std.Io,
        \\};
        \\fn formatTo(w: *std.Io.Writer) !void {
        \\    try w.writeAll("zest");
        \\}
        \\fn readOne(r: *std.Io.Reader) !u8 {
        \\    var b: [1]u8 = undefined;
        \\    try r.readSliceAll(&b);
        \\    return b[0];
        \\}
        \\fn useCtx(ctx: Ctx) !u8 {
        \\    var out: std.Io.Writer.Allocating = .init(ctx.alloc);
        \\    defer out.deinit();
        \\    try formatTo(&out.writer);
        \\    var r: std.Io.Reader = .fixed(out.written());
        \\    return try readOne(&r);
        \\}
        \\fn getNullCtx() ?Ctx {
        \\    return null;
        \\}
        \\pub fn main() void {
        \\    if (getNullCtx()) |c| {
        \\        std.mem.doNotOptimizeAway(useCtx(c) catch 0);
        \\    }
        \\    var out: std.Io.Writer.Allocating = .init(std.heap.page_allocator);
        \\    defer out.deinit();
        \\    formatTo(&out.writer) catch return;
        \\    var r: std.Io.Reader = .fixed(out.written());
        \\    std.mem.doNotOptimizeAway(readOne(&r) catch 0);
        \\}
        \\
    , false, null);

    // Negative 1: user struct containing *anyopaque MUST still be rejected.
    try assertFzestExpectCode(arena, io, compiler, lib_dir, global_cache, dir, "user_anyopaque_bad.zig",
        \\const std = @import("std");
        \\const FakeIo = struct { userdata: ?*anyopaque };
        \\fn take(x: FakeIo) void {
        \\    std.mem.doNotOptimizeAway(x);
        \\}
        \\pub fn main() void {
        \\    take(.{ .userdata = null });
        \\}
        \\
    , false, "zest.core.type_wall");

    // Negative 2: direct access to writer.vtable MUST be rejected.
    try assertFzestExpectCode(arena, io, compiler, lib_dir, global_cache, dir, "io_writer_vtable_bad.zig",
        \\const std = @import("std");
        \\fn bad(w: *std.Io.Writer) void {
        \\    std.mem.doNotOptimizeAway(w.vtable);
        \\}
        \\pub fn main() void {
        \\    var buf: [4]u8 = .{ 0, 0, 0, 0 };
        \\    var w: std.Io.Writer = .fixed(&buf);
        \\    bad(&w);
        \\}
        \\
    , false, "zest.core.type_wall");

    // Negative 3: direct access to io.userdata MUST be rejected.
    try assertFzestExpectCode(arena, io, compiler, lib_dir, global_cache, dir, "io_userdata_bad.zig",
        \\const std = @import("std");
        \\fn bad(io_handle: std.Io) void {
        \\    std.mem.doNotOptimizeAway(io_handle.userdata);
        \\}
        \\fn getNullIo() ?std.Io {
        \\    return null;
        \\}
        \\pub fn main() void {
        \\    if (getNullIo()) |h| {
        \\        bad(h);
        \\    }
        \\}
        \\
    , false, "zest.core.type_wall");

    // Negative 4: leaking std.Io.Writer.Allocating MUST be rejected.
    try assertFzestExpectCode(arena, io, compiler, lib_dir, global_cache, dir, "io_allocating_leak_bad.zig",
        \\const std = @import("std");
        \\fn leak() !usize {
        \\    var out: std.Io.Writer.Allocating = .init(std.heap.page_allocator);
        \\    try out.writer.writeAll("leaked");
        \\    return out.written().len;
        \\}
        \\pub fn main() void {
        \\    std.mem.doNotOptimizeAway(leak() catch 0);
        \\}
        \\
    , false, "zest.core.leak");

    // Negative 5: double-free on std.Io.Writer.Allocating MUST be rejected.
    try assertFzestExpectCode(arena, io, compiler, lib_dir, global_cache, dir, "io_allocating_double_free_bad.zig",
        \\const std = @import("std");
        \\fn dbl() void {
        \\    var out: std.Io.Writer.Allocating = .init(std.heap.page_allocator);
        \\    out.deinit();
        \\    out.deinit();
        \\}
        \\pub fn main() void {
        \\    dbl();
        \\}
        \\
    , false, "zest.core.double_free");

    // Negative 6: overwriting out.writer with stack Writer MUST be rejected.
    try assertFzestExpectCode(arena, io, compiler, lib_dir, global_cache, dir, "io_allocating_overwrite_writer_bad.zig",
        \\const std = @import("std");
        \\fn bad() void {
        \\    var out: std.Io.Writer.Allocating = .init(std.heap.page_allocator);
        \\    defer out.deinit();
        \\    var buf = [_]u8{ 1, 2, 3, 4 };
        \\    out.writer = std.Io.Writer.fixed(&buf);
        \\}
        \\pub fn main() void {
        \\    bad();
        \\}
        \\
    , false, "zest.core.stored_ref");

    // Negative 7: returning Writer.fixed(&local_buf) MUST be rejected as dangling_return
    // (even when the function has a borrow-source parameter).
    try assertFzestExpectCode(arena, io, compiler, lib_dir, global_cache, dir, "io_writer_dangling_ret_bad.zig",
        \\const std = @import("std");
        \\fn bad(_: []const u8) std.Io.Writer {
        \\    var buf = [_]u8{ 1, 2, 3, 4 };
        \\    return std.Io.Writer.fixed(&buf);
        \\}
        \\pub fn main() void {
        \\    _ = bad("x");
        \\}
        \\
    , false, "zest.core.dangling_return");

    // Negative 8: Allocating.toOwnedSlice MUST be rejected as raw_alloc.
    try assertFzestExpectCode(arena, io, compiler, lib_dir, global_cache, dir, "io_allocating_raw_owned_bad.zig",
        \\const std = @import("std");
        \\fn bad() !usize {
        \\    var out: std.Io.Writer.Allocating = .init(std.heap.page_allocator);
        \\    defer out.deinit();
        \\    const s = try out.toOwnedSlice();
        \\    return s.len;
        \\}
        \\pub fn main() void {
        \\    std.mem.doNotOptimizeAway(bad() catch 0);
        \\}
        \\
    , false, "zest.core.raw_alloc");
}

fn infraFzestNeonR1TestingAllocFieldPtrBypass(_: mem.Allocator, arena: mem.Allocator, io: Io, compiler: []const u8, lib_dir: []const u8, global_cache: []const u8, dir: []const u8) !void {
    // Passing a field pointer of `std.testing.allocator_instance` to a helper MUST be rejected
    // with `zest.core.global_mut` (only `std.testing.allocator` via `std.mem.Allocator` is allowed).
    try assertFzestExpectCode(arena, io, compiler, lib_dir, global_cache, dir, "testing_alloc_field_ptr_bypass.zig",
        \\const std = @import("std");
        \\fn corrupt(p: *u32) void {
        \\    p.* = 0;
        \\}
        \\test "field ptr into testing.allocator_instance rejected" {
        \\    corrupt(&std.testing.allocator_instance.canary);
        \\}
        \\
    , true, "zest.core.global_mut");
}

fn infraFzestNeonR1ShortReadWildcardAndElemSize(_: mem.Allocator, arena: mem.Allocator, io: Io, compiler: []const u8, lib_dir: []const u8, global_cache: []const u8, dir: []const u8) !void {
    // Exploit 2a: dynamic array index (`&bufs[i]` -> wildcard path) MUST NOT let `bufs[j][0..n]` pass.
    try assertFzestExpectCode(arena, io, compiler, lib_dir, global_cache, dir, "short_read_wildcard_bypass.zig",
        \\const std = @import("std");
        \\fn bad(i: usize, j: usize) !u8 {
        \\    var r: std.Io.Reader = .fixed("hello");
        \\    var bufs: [2][16]u8 = undefined;
        \\    const n = try r.readSliceShort(&bufs[i]);
        \\    const s = bufs[j][0..n];
        \\    return if (s.len > 0) s[0] else 0;
        \\}
        \\pub fn main() void {
        \\    std.mem.doNotOptimizeAway(bad(0, 1) catch 0);
        \\}
        \\
    , false, "zest.uninit.read");

    // Exploit 2b: byte count `n` from `readSliceShort` MUST NOT validate a wider-element slice (`[]u32`).
    try assertFzestExpectCode(arena, io, compiler, lib_dir, global_cache, dir, "short_read_elem_size_bypass.zig",
        \\const std = @import("std");
        \\fn bad() !u32 {
        \\    var r: std.Io.Reader = .fixed("12345678");
        \\    var words: [8]u32 = undefined;
        \\    const n = try r.readSliceShort(std.mem.sliceAsBytes(&words));
        \\    const s = words[0..n];
        \\    return if (s.len > 0) s[0] else 0;
        \\}
        \\pub fn main() void {
        \\    std.mem.doNotOptimizeAway(bad() catch 0);
        \\}
        \\
    , false, "zest.uninit.read");
}

fn infraFzestNeonR1StaleOkOutBufResurrectsUndef(_: mem.Allocator, arena: mem.Allocator, io: Io, compiler: []const u8, lib_dir: []const u8, global_cache: []const u8, dir: []const u8) !void {
    // Exploit 3a: `readSliceAll` + `buf = undefined` before `try res` MUST still reject reading `buf[0]`.
    try assertFzestExpectCode(arena, io, compiler, lib_dir, global_cache, dir, "stale_ok_out_try.zig",
        \\const std = @import("std");
        \\fn bad() !u8 {
        \\    var r: std.Io.Reader = .fixed("abcd");
        \\    var buf: [4]u8 = undefined;
        \\    const res = r.readSliceAll(&buf);
        \\    buf = undefined;
        \\    try res;
        \\    return buf[0];
        \\}
        \\pub fn main() void {
        \\    std.mem.doNotOptimizeAway(bad() catch 0);
        \\}
        \\
    , false, "zest.uninit.read");

    // Exploit 3b: `readSliceAll` + `buf = undefined` before `if (res)` MUST still reject reading `buf[0]`.
    try assertFzestExpectCode(arena, io, compiler, lib_dir, global_cache, dir, "stale_ok_out_if.zig",
        \\const std = @import("std");
        \\fn bad() u8 {
        \\    var r: std.Io.Reader = .fixed("abcd");
        \\    var buf: [4]u8 = undefined;
        \\    const res = r.readSliceAll(&buf);
        \\    buf = undefined;
        \\    if (res) |_| {
        \\        return buf[0];
        \\    } else |_| return 0;
        \\}
        \\pub fn main() void {
        \\    std.mem.doNotOptimizeAway(bad());
        \\}
        \\
    , false, "zest.uninit.read");

    // Exploit 3c: `readSliceEndian` + `ints = undefined` before `try res` MUST still reject reading `ints[0]`.
    try assertFzestExpectCode(arena, io, compiler, lib_dir, global_cache, dir, "stale_ok_out_endian.zig",
        \\const std = @import("std");
        \\fn bad() !u16 {
        \\    var r: std.Io.Reader = .fixed("abcd");
        \\    var ints: [2]u16 = undefined;
        \\    const res = r.readSliceEndian(u16, &ints, .little);
        \\    ints = undefined;
        \\    try res;
        \\    return ints[0];
        \\}
        \\pub fn main() void {
        \\    std.mem.doNotOptimizeAway(bad() catch 0);
        \\}
        \\
    , false, "zest.uninit.read");
}

fn infraFzestNeonR1WriterAllocatingUninitAndEscapeMethods(_: mem.Allocator, arena: mem.Allocator, io: Io, compiler: []const u8, lib_dir: []const u8, global_cache: []const u8, dir: []const u8) !void {
    // Exploit 4a: `Writer.advance` exposes uninitialized bytes via `buffered()`.
    try assertFzestExpectCode(arena, io, compiler, lib_dir, global_cache, dir, "writer_advance_bad.zig",
        \\const std = @import("std");
        \\fn bad() u8 {
        \\    var buf: [32]u8 = undefined;
        \\    var w: std.Io.Writer = .fixed(&buf);
        \\    w.advance(8);
        \\    return w.buffered()[0];
        \\}
        \\pub fn main() void {
        \\    std.mem.doNotOptimizeAway(bad());
        \\}
        \\
    , false, "zest.core.unsupported_op");

    // Exploit 4b: `Writer.unusedCapacitySlice` exposes uninitialized tail bytes.
    try assertFzestExpectCode(arena, io, compiler, lib_dir, global_cache, dir, "writer_unused_cap_bad.zig",
        \\const std = @import("std");
        \\fn bad() u8 {
        \\    var buf: [32]u8 = undefined;
        \\    var w: std.Io.Writer = .fixed(&buf);
        \\    return w.unusedCapacitySlice()[0];
        \\}
        \\pub fn main() void {
        \\    std.mem.doNotOptimizeAway(bad());
        \\}
        \\
    , false, "zest.core.unsupported_op");

    // Exploit 4c: `Writer.writableSlice` exposes uninitialized writable memory and advances `end`.
    try assertFzestExpectCode(arena, io, compiler, lib_dir, global_cache, dir, "writer_writable_slice_bad.zig",
        \\const std = @import("std");
        \\fn bad() !u8 {
        \\    var buf: [32]u8 = undefined;
        \\    var w: std.Io.Writer = .fixed(&buf);
        \\    const s = try w.writableSlice(4);
        \\    return s[0];
        \\}
        \\pub fn main() void {
        \\    std.mem.doNotOptimizeAway(bad() catch 0);
        \\}
        \\
    , false, "zest.core.unsupported_op");

    // Exploit 4d: `Allocating.shrinkRetainingCapacity(64)` sets `end = 64` unchecked, exposing uninit/OOB.
    try assertFzestExpectCode(arena, io, compiler, lib_dir, global_cache, dir, "allocating_shrink_bad.zig",
        \\const std = @import("std");
        \\fn bad() !u8 {
        \\    var out: std.Io.Writer.Allocating = .init(std.heap.page_allocator);
        \\    defer out.deinit();
        \\    try out.ensureTotalCapacity(64);
        \\    out.shrinkRetainingCapacity(64);
        \\    return out.written()[0];
        \\}
        \\pub fn main() void {
        \\    std.mem.doNotOptimizeAway(bad() catch 0);
        \\}
        \\
    , false, "zest.core.unsupported_op");

    // Exploit 4e: `Allocating.toArrayList` ownership escape.
    try assertFzestExpectCode(arena, io, compiler, lib_dir, global_cache, dir, "allocating_to_arraylist_bad.zig",
        \\const std = @import("std");
        \\fn bad() void {
        \\    const alloc = std.heap.page_allocator;
        \\    var out: std.Io.Writer.Allocating = .init(alloc);
        \\    defer out.deinit();
        \\    var list = out.toArrayList();
        \\    list.deinit(alloc);
        \\}
        \\pub fn main() void {
        \\    bad();
        \\}
        \\
    , false, "zest.core.unsupported_op");

    // Exploit 4f: `Allocating.fromArrayList` ownership conversion.
    try assertFzestExpectCode(arena, io, compiler, lib_dir, global_cache, dir, "allocating_from_arraylist_bad.zig",
        \\const std = @import("std");
        \\fn bad() void {
        \\    const alloc = std.heap.page_allocator;
        \\    var list: std.ArrayList(u8) = .empty;
        \\    defer list.deinit(alloc);
        \\    var out: std.Io.Writer.Allocating = .fromArrayList(alloc, &list);
        \\    out.deinit();
        \\}
        \\pub fn main() void {
        \\    bad();
        \\}
        \\
    , false, "zest.core.unsupported_op");
}

fn infraFzestNeonR1ReaderRodataSegfaultAndStructPtr(_: mem.Allocator, arena: mem.Allocator, io: Io, compiler: []const u8, lib_dir: []const u8, global_cache: []const u8, dir: []const u8) !void {
    // Exploit 5a: `Reader.fixed("hello")` -> `r.buffered()[0] = 'X'` (.rodata SEGFAULT!).
    try assertFzestExpectCode(arena, io, compiler, lib_dir, global_cache, dir, "reader_fixed_lit_mut_bad.zig",
        \\const std = @import("std");
        \\fn bad() void {
        \\    var r: std.Io.Reader = .fixed("hello");
        \\    r.buffered()[0] = 'X';
        \\}
        \\pub fn main() void {
        \\    bad();
        \\}
        \\
    , false, "zest.core.const_interior_mut");

    // Exploit 5b: `Reader.fixed(const_slice)` -> `r.buffered()[0] = 'X'` (const mutation!).
    try assertFzestExpectCode(arena, io, compiler, lib_dir, global_cache, dir, "reader_fixed_param_mut_bad.zig",
        \\const std = @import("std");
        \\fn bad(s: []const u8) void {
        \\    var r: std.Io.Reader = .fixed(s);
        \\    r.buffered()[0] = 'X';
        \\}
        \\pub fn main() void {
        \\    bad("hello");
        \\}
        \\
    , false, "zest.core.const_interior_mut");

    // Exploit 5c: interprocedural `r: *std.Io.Reader` -> `r.take(2)[0] = 'X'` (const/.rodata mutation!).
    try assertFzestExpectCode(arena, io, compiler, lib_dir, global_cache, dir, "reader_take_mut_bad.zig",
        \\const std = @import("std");
        \\fn bad(r: *std.Io.Reader) !void {
        \\    const s = try r.take(2);
        \\    s[0] = 'X';
        \\}
        \\pub fn main() void {
        \\    var r: std.Io.Reader = .fixed("hello");
        \\    bad(&r) catch {};
        \\}
        \\
    , false, "zest.core.const_interior_mut");

    // Exploit 5d: `std.Io.Reader.ending.tossBuffered()` (.rodata SEGFAULT via @constCast global!).
    try assertFzestExpectCode(arena, io, compiler, lib_dir, global_cache, dir, "reader_ending_rodata_bad.zig",
        \\const std = @import("std");
        \\fn bad() void {
        \\    std.Io.Reader.ending.tossBuffered();
        \\}
        \\pub fn main() void {
        \\    bad();
        \\}
        \\
    , false, "zest.core.global_mut");

    // Exploit 5e: `Reader.takeStructPointer` (unaligned/aliasable struct reinterpret cast).
    try assertFzestExpectCode(arena, io, compiler, lib_dir, global_cache, dir, "reader_take_struct_ptr_bad.zig",
        \\const std = @import("std");
        \\const S = extern struct { a: u32, b: u32 };
        \\fn bad() !u32 {
        \\    var r: std.Io.Reader = .fixed("12345678");
        \\    const p = try r.takeStructPointer(S);
        \\    return p.a;
        \\}
        \\pub fn main() void {
        \\    std.mem.doNotOptimizeAway(bad() catch 0);
        \\}
        \\
    , false, "zest.core.unsupported_op");

    // Exploit 5f: `Reader.peekStructPointer`.
    try assertFzestExpectCode(arena, io, compiler, lib_dir, global_cache, dir, "reader_peek_struct_ptr_bad.zig",
        \\const std = @import("std");
        \\const S = extern struct { a: u32, b: u32 };
        \\fn bad() !u32 {
        \\    var r: std.Io.Reader = .fixed("12345678");
        \\    const p = try r.peekStructPointer(S);
        \\    return p.a;
        \\}
        \\pub fn main() void {
        \\    std.mem.doNotOptimizeAway(bad() catch 0);
        \\}
        \\
    , false, "zest.core.unsupported_op");

    // Exploit 5g (Neon R2): by-value `const r: std.Io.Reader = .fixed("hello"); r.buffer[0] = 'X';`
    // lowers to `.agg_field_val` and MUST be blocked (prevents `.rodata` SEGFAULT).
    try assertFzestExpectCode(arena, io, compiler, lib_dir, global_cache, dir, "reader_byval_lit_buffer_mut_bad.zig",
        \\const std = @import("std");
        \\fn bad() void {
        \\    const r: std.Io.Reader = .fixed("hello");
        \\    r.buffer[0] = 'X';
        \\}
        \\pub fn main() void {
        \\    bad();
        \\}
        \\
    , false, "zest.core.type_wall");

    // Exploit 5h (Neon R2): by-value `const r: std.Io.Reader = .fixed(s); r.buffer[0] = 'X';`
    // and direct rvalue `std.Io.Reader.fixed(...).buffer[0] = 'X';` (`.agg_field_val`) MUST be blocked.
    try assertFzestExpectCode(arena, io, compiler, lib_dir, global_cache, dir, "reader_byval_param_buffer_mut_bad.zig",
        \\const std = @import("std");
        \\fn mutateConst(s: []const u8) void {
        \\    const r: std.Io.Reader = .fixed(s);
        \\    r.buffer[0] = 'X';
        \\}
        \\pub fn main() void {
        \\    mutateConst("hello");
        \\}
        \\
    , false, "zest.core.type_wall");

    try assertFzestExpectCode(arena, io, compiler, lib_dir, global_cache, dir, "reader_rval_lit_buffer_mut_bad.zig",
        \\const std = @import("std");
        \\fn bad() void {
        \\    std.Io.Reader.fixed("hello").buffer[0] = 'X';
        \\}
        \\pub fn main() void {
        \\    bad();
        \\}
        \\
    , false, "zest.core.type_wall");

    try assertFzestExpectCode(arena, io, compiler, lib_dir, global_cache, dir, "reader_rval_param_buffer_mut_bad.zig",
        \\const std = @import("std");
        \\fn mutateConst(s: []const u8) void {
        \\    std.Io.Reader.fixed(s).buffer[0] = 'X';
        \\}
        \\pub fn main() void {
        \\    mutateConst("hello");
        \\}
        \\
    , false, "zest.core.type_wall");
}

fn infraFzestNeonR1AllocatingInternalFieldAccess(_: mem.Allocator, arena: mem.Allocator, io: Io, compiler: []const u8, lib_dir: []const u8, global_cache: []const u8, dir: []const u8) !void {
    // Exploit 6a: passing `&out.allocator` to helper to swap backing allocator before `deinit()`.
    try assertFzestExpectCode(arena, io, compiler, lib_dir, global_cache, dir, "allocating_field_ptr_alloc_bad.zig",
        \\const std = @import("std");
        \\fn swapAlloc(dst: *std.mem.Allocator, src: std.mem.Allocator) void {
        \\    dst.* = src;
        \\}
        \\fn bad() !void {
        \\    var out: std.Io.Writer.Allocating = .init(std.heap.page_allocator);
        \\    defer out.deinit();
        \\    try out.writer.writeAll("hi");
        \\    var buf: [64]u8 = @splat(0);
        \\    var fba = std.heap.FixedBufferAllocator.init(&buf);
        \\    swapAlloc(&out.allocator, fba.allocator());
        \\}
        \\pub fn main() void {
        \\    bad() catch {};
        \\}
        \\
    , false, "zest.core.type_wall");

    // Exploit 6b: mutating `wrap.out.alignment` on nested `Allocating` field.
    try assertFzestExpectCode(arena, io, compiler, lib_dir, global_cache, dir, "allocating_nested_align_bad.zig",
        \\const std = @import("std");
        \\const Wrap = struct { out: std.Io.Writer.Allocating };
        \\fn bad() !void {
        \\    var wrap: Wrap = .{ .out = .init(std.heap.page_allocator) };
        \\    defer wrap.out.deinit();
        \\    try wrap.out.writer.writeAll("hi");
        \\    wrap.out.alignment = .@"16";
        \\}
        \\pub fn main() void {
        \\    bad() catch {};
        \\}
        \\
    , false, "zest.core.type_wall");
}

fn infraFzestNeonR1ReaderBufferUninitTaint(_: mem.Allocator, arena: mem.Allocator, io: Io, compiler: []const u8, lib_dir: []const u8, global_cache: []const u8, dir: []const u8) !void {
    // Exploit 7: direct read of `r.buffer[...]` on an untrusted `*std.Io.Reader` MUST fail with `zest.uninit.read`.
    try assertFzestExpectCode(arena, io, compiler, lib_dir, global_cache, dir, "reader_buffer_tail_uninit_bad.zig",
        \\const std = @import("std");
        \\fn readUninitTail(r: *std.Io.Reader) u8 {
        \\    return r.buffer[r.buffer.len - 1];
        \\}
        \\pub fn main() void {
        \\    var r: std.Io.Reader = .fixed("hello");
        \\    std.mem.doNotOptimizeAway(readUninitTail(&r));
        \\}
        \\
    , false, "zest.uninit.read");
}

fn runZestJsonDiag(
    arena: mem.Allocator,
    io: Io,
    compiler: []const u8,
    lib_dir: []const u8,
    global_cache: []const u8,
    dir: []const u8,
    filename: []const u8,
    source: []const u8,
    pass_fzest: bool,
) !JsonReport {
    const src = try Dir.path.join(arena, &.{ dir, filename });
    try Dir.cwd().writeFile(io, .{ .sub_path = src, .data = source });
    const argv_fzest = [_][]const u8{ compiler, "check", "-fzest", "--error-format=json", "--zig-lib-dir", lib_dir, "--global-cache-dir", global_cache, src };
    const argv_plain = [_][]const u8{ compiler, "check", "--error-format=json", "--zig-lib-dir", lib_dir, "--global-cache-dir", global_cache, src };
    const res = try std.process.run(arena, io, .{
        .argv = if (pass_fzest) &argv_fzest else &argv_plain,
        .cwd = .{ .path = dir },
    });
    if (res.term != .exited or res.term.exited == 0) {
        std.debug.print("[{s}] expected compile error, got exit 0\nstderr:\n{s}\n", .{ filename, res.stderr });
        return error.ExpectedError;
    }
    const parsed = std.json.parseFromSlice(JsonReport, arena, res.stderr, .{ .ignore_unknown_fields = true }) catch |err| {
        std.debug.print("[{s}] invalid JSON ({s}):\n{s}\n", .{ filename, @errorName(err), res.stderr });
        return error.InvalidJson;
    };
    if (parsed.value.diagnostics.len == 0) {
        std.debug.print("[{s}] empty diagnostics\nstderr:\n{s}\n", .{ filename, res.stderr });
        return error.EmptyDiagnostics;
    }
    return parsed.value;
}

fn findDiagWithPrefix(report: JsonReport, prefix: []const u8) !JsonDiag {
    for (report.diagnostics) |d| {
        if (mem.startsWith(u8, d.message, prefix)) return d;
    }
    std.debug.print("missing diagnostic with prefix '{s}'; got:\n", .{prefix});
    for (report.diagnostics) |d| {
        std.debug.print("  - {s}\n", .{d.message});
    }
    return error.MissingExpectedDiagnostic;
}

fn assertContains(haystack: []const u8, needle: []const u8, label: []const u8) !void {
    if (mem.indexOf(u8, haystack, needle) == null) {
        std.debug.print("[{s}] expected substring '{s}' in:\n  {s}\n", .{ label, needle, haystack });
        return error.MissingExpectedSubstring;
    }
}

fn assertNotContains(haystack: []const u8, needle: []const u8, label: []const u8) !void {
    if (mem.indexOf(u8, haystack, needle) != null) {
        std.debug.print("[{s}] unexpected forbidden substring '{s}' in:\n  {s}\n", .{ label, needle, haystack });
        return error.UnexpectedSubstring;
    }
}

fn infraFzestDiagUxTypeWallHints(_: mem.Allocator, arena: mem.Allocator, io: Io, compiler: []const u8, lib_dir: []const u8, global_cache: []const u8, dir: []const u8) !void {
    // 1. Recursive type cycle -> std.zest.Pool / integer index handles hint.
    {
        const rep = try runZestJsonDiag(arena, io, compiler, lib_dir, global_cache, dir, "tw_cycle.zig",
            \\const Node = struct { val: u32, next: ?*Node };
            \\fn touch(n: *Node) u32 { return n.val; }
            \\pub fn main() void {
            \\    var n: Node = .{ .val = 1, .next = null };
            \\    _ = touch(&n);
            \\}
            \\
        , true);
        const d = try findDiagWithPrefix(rep, "zest.core.type_wall:");
        try assertContains(d.message, "recursive type cycle", "tw_cycle");
        try assertContains(d.message, "std.zest.Pool", "tw_cycle");
        try assertContains(d.message, "integer index handles", "tw_cycle");
    }

    // 2. Mutable pointer to mutable-interior View struct -> names offending View/Ref field & suggests '*const View'.
    {
        const rep = try runZestJsonDiag(arena, io, compiler, lib_dir, global_cache, dir, "tw_mut_view.zig",
            \\const Cursor = struct {
            \\    pos: usize,
            \\    buf: []u8,
            \\};
            \\fn advance(c: *Cursor) usize { return c.pos; }
            \\pub fn main() void {
            \\    var data = [_]u8{ 'a', 'b', 'c' };
            \\    var c: Cursor = .{ .pos = 0, .buf = &data };
            \\    _ = advance(&c);
            \\}
            \\
        , true);
        const d = try findDiagWithPrefix(rep, "zest.core.type_wall:");
        try assertContains(d.message, "mutable pointer to View struct", "tw_mut_view");
        try assertContains(d.message, "field 'buf'", "tw_mut_view");
        try assertContains(d.message, "[]u8", "tw_mut_view");
        try assertContains(d.message, "'*const View'", "tw_mut_view");
    }

    // 3. Container with View elements -> suggests index ranges or std.zest.OwnedSlice.
    {
        const rep = try runZestJsonDiag(arena, io, compiler, lib_dir, global_cache, dir, "tw_container_view.zig",
            \\const std = @import("std");
            \\const SliceView = struct { data: []const u8 };
            \\pub fn main() void {
            \\    var list: std.ArrayList(SliceView) = .empty;
            \\    _ = &list;
            \\}
            \\
        , true);
        const d = try findDiagWithPrefix(rep, "zest.core.type_wall:");
        try assertContains(d.message, "requires Value or movable Owner elements (got View)", "tw_container_view");
        try assertContains(d.message, "std.zest.OwnedSlice", "tw_container_view");
        try assertContains(d.message, "index ranges", "tw_container_view");
    }
}

fn infraFzestDiagUxReassignedRefAndReturnBorrow(_: mem.Allocator, arena: mem.Allocator, io: Io, compiler: []const u8, lib_dir: []const u8, global_cache: []const u8, dir: []const u8) !void {
    // 1. Reassigned ref/view -> concrete index hint, no "second-class" jargon.
    {
        const rep = try runZestJsonDiag(arena, io, compiler, lib_dir, global_cache, dir, "reassigned_ref.zig",
            \\const std = @import("std");
            \\fn scan(a: []const u8, b: []const u8) u8 {
            \\    var s: []const u8 = a;
            \\    s = b;
            \\    return s[0];
            \\}
            \\pub fn main() void {
            \\    std.mem.doNotOptimizeAway(scan("aa", "bb"));
            \\}
            \\
        , true);
        const d = try findDiagWithPrefix(rep, "zest.core.reassigned_ref:");
        try assertContains(d.message, "var pos: usize = 0", "reassigned_ref");
        try assertContains(d.message, "buf[pos..]", "reassigned_ref");
        try assertNotContains(d.message, "second-class", "reassigned_ref");
    }

    // 2. Return borrow from non-param-0 -> parameter 0 / index/range hint.
    {
        const rep = try runZestJsonDiag(arena, io, compiler, lib_dir, global_cache, dir, "return_borrow.zig",
            \\const std = @import("std");
            \\fn pick(a: []const u8, b: []const u8) []const u8 {
            \\    _ = a;
            \\    return b;
            \\}
            \\pub fn main() void {
            \\    std.mem.doNotOptimizeAway(pick("aa", "bb"));
            \\}
            \\
        , true);
        const d = try findDiagWithPrefix(rep, "zest.core.return_borrow:");
        try assertContains(d.message, "parameter 0", "return_borrow");
        try assertContains(d.message, "index/range", "return_borrow");
    }
}

fn infraFzestDiagUxAliasConflictThreeSpans(_: mem.Allocator, arena: mem.Allocator, io: Io, compiler: []const u8, lib_dir: []const u8, global_cache: []const u8, dir: []const u8) !void {
    // 1. Shared borrow created on line 4, conflicting write on line 5, later used on line 6.
    {
        const rep = try runZestJsonDiag(arena, io, compiler, lib_dir, global_cache, dir, "alias_3span_shared.zig",
            \\const std = @import("std");
            \\fn bad() u32 {
            \\    var x: u32 = 1;
            \\    const r: *const u32 = &x;
            \\    x = 2;
            \\    return r.*;
            \\}
            \\pub fn main() void {
            \\    std.mem.doNotOptimizeAway(bad());
            \\}
            \\
        , true);
        const d = try findDiagWithPrefix(rep, "zest.core.alias_conflict:");
        try assertContains(d.message, "finish using the borrow before mutating", "alias_3span_shared");
        var saw_created = false;
        var saw_later_used = false;
        for (d.notes) |n| {
            if (mem.indexOf(u8, n.message, "active shared borrow created here") != null and n.line == 4) {
                saw_created = true;
            }
            if (mem.indexOf(u8, n.message, "active borrow later used here") != null and n.line == 6) {
                saw_later_used = true;
            }
        }
        if (!saw_created or !saw_later_used) {
            std.debug.print("[alias_3span_shared] expected created@4 and later_used@6; notes:\n", .{});
            for (d.notes) |n| std.debug.print("  line={?d} msg={s}\n", .{ n.line, n.message });
            return error.MissingAliasNoteSpan;
        }
    }

    // 2. Mutable borrow created on line 4, conflicting read on line 7, later used on line 8.
    {
        const rep = try runZestJsonDiag(arena, io, compiler, lib_dir, global_cache, dir, "alias_3span_mut.zig",
            \\const std = @import("std");
            \\fn bad() u32 {
            \\    var arr = [_]u32{ 1, 2, 3, 4 };
            \\    const r: *u32 = &arr[0];
            \\    var i: usize = 0;
            \\    _ = &i;
            \\    const v = arr[i];
            \\    r.* = v + 1;
            \\    return arr[0];
            \\}
            \\pub fn main() void {
            \\    std.mem.doNotOptimizeAway(bad());
            \\}
            \\
        , true);
        const d = try findDiagWithPrefix(rep, "zest.core.alias_conflict:");
        var saw_created = false;
        var saw_later_used = false;
        for (d.notes) |n| {
            if (mem.indexOf(u8, n.message, "active mutable borrow created here") != null and n.line == 4) {
                saw_created = true;
            }
            if (mem.indexOf(u8, n.message, "active borrow later used here") != null and n.line == 8) {
                saw_later_used = true;
            }
        }
        if (!saw_created or !saw_later_used) {
            std.debug.print("[alias_3span_mut] expected created@4 and later_used@8; notes:\n", .{});
            for (d.notes) |n| std.debug.print("  line={?d} msg={s}\n", .{ n.line, n.message });
            return error.MissingAliasNoteSpan;
        }
    }

    // 2b. Named mutable borrow (`const p1: *u32 = &x`): created@4, conflict@5, later used@6.
    {
        const rep = try runZestJsonDiag(arena, io, compiler, lib_dir, global_cache, dir, "alias_3span_named_mut.zig",
            \\const std = @import("std");
            \\fn bad() u32 {
            \\    var x: u32 = 10;
            \\    const p1: *u32 = &x;
            \\    const p2: *u32 = &x;
            \\    p1.* += 1;
            \\    p2.* += 2;
            \\    return p1.* + p2.*;
            \\}
            \\pub fn main() void {
            \\    std.mem.doNotOptimizeAway(bad());
            \\}
            \\
        , true);
        const d = try findDiagWithPrefix(rep, "zest.core.alias_conflict:");
        var saw_created = false;
        var saw_later_used = false;
        for (d.notes) |n| {
            if (mem.indexOf(u8, n.message, "active mutable borrow created here") != null and n.line == 4) {
                saw_created = true;
            }
            if (mem.indexOf(u8, n.message, "active borrow later used here") != null and n.line == 8) {
                saw_later_used = true;
            }
        }
        if (!saw_created or !saw_later_used) {
            std.debug.print("[alias_3span_named_mut] expected created@4 and later_used@8; notes:\n", .{});
            for (d.notes) |n| std.debug.print("  line={?d} msg={s}\n", .{ n.line, n.message });
            return error.MissingAliasNoteSpan;
        }
    }

    // 3. Loop backedge borrow conflict: created on line 4, used on line 8, mutated on line 9.
    {
        const rep = try runZestJsonDiag(arena, io, compiler, lib_dir, global_cache, dir, "alias_3span_loop.zig",
            \\const std = @import("std");
            \\fn bad() u32 {
            \\    var x: u32 = 1;
            \\    const r: *const u32 = &x;
            \\    var acc: u32 = 0;
            \\    var i: usize = 0;
            \\    while (i < 2) : (i += 1) {
            \\        acc += r.*;
            \\        x += 1;
            \\    }
            \\    return acc;
            \\}
            \\pub fn main() void {
            \\    std.mem.doNotOptimizeAway(bad());
            \\}
            \\
        , true);
        const d = try findDiagWithPrefix(rep, "zest.core.alias_conflict:");
        var saw_created = false;
        var saw_later_used = false;
        for (d.notes) |n| {
            if (mem.indexOf(u8, n.message, "active shared borrow created here") != null and n.line == 4) {
                saw_created = true;
            }
            if (mem.indexOf(u8, n.message, "active borrow later used here") != null and n.line == 8) {
                saw_later_used = true;
            }
        }
        if (!saw_created or !saw_later_used) {
            std.debug.print("[alias_3span_loop] expected created@4 and later_used@8; notes:\n", .{});
            for (d.notes) |n| std.debug.print("  line={?d} msg={s}\n", .{ n.line, n.message });
            return error.MissingAliasNoteSpan;
        }
    }
}

fn infraFzestDiagUxDoubleFreeAndLeakHints(_: mem.Allocator, arena: mem.Allocator, io: Io, compiler: []const u8, lib_dir: []const u8, global_cache: []const u8, dir: []const u8) !void {
    // 1. Double free after by-value owner call -> '*const T' borrow hint.
    {
        const rep = try runZestJsonDiag(arena, io, compiler, lib_dir, global_cache, dir, "double_free_hint.zig",
            \\const std = @import("std");
            \\fn inspect(list: std.ArrayList(u32), alloc: std.mem.Allocator) usize {
            \\    var owned = list;
            \\    defer owned.deinit(alloc);
            \\    return owned.items.len;
            \\}
            \\fn bad(alloc: std.mem.Allocator) !usize {
            \\    var list: std.ArrayList(u32) = .empty;
            \\    defer list.deinit(alloc);
            \\    try list.append(alloc, 1);
            \\    return inspect(list, alloc);
            \\}
            \\pub fn main() void {
            \\    std.mem.doNotOptimizeAway(bad(std.heap.page_allocator) catch 0);
            \\}
            \\
        , true);
        const d = try findDiagWithPrefix(rep, "zest.core.double_free:");
        try assertContains(d.message, "'*const T'", "double_free_hint");
    }

    // 2. Leak on function return -> defer / '*const T' hint.
    {
        const rep = try runZestJsonDiag(arena, io, compiler, lib_dir, global_cache, dir, "leak_hint.zig",
            \\const std = @import("std");
            \\fn bad(alloc: std.mem.Allocator) !usize {
            \\    var list: std.ArrayList(u32) = .empty;
            \\    try list.append(alloc, 1);
            \\    return list.items.len;
            \\}
            \\pub fn main() void {
            \\    std.mem.doNotOptimizeAway(bad(std.heap.page_allocator) catch 0);
            \\}
            \\
        , true);
        const d = try findDiagWithPrefix(rep, "zest.core.leak:");
        try assertContains(d.message, "defer x.deinit", "leak_hint");
        try assertContains(d.message, "'*const T'", "leak_hint");
    }
}

fn infraFzestDiagUxUninitCallArgHint(_: mem.Allocator, arena: mem.Allocator, io: Io, compiler: []const u8, lib_dir: []const u8, global_cache: []const u8, dir: []const u8) !void {
    const rep = try runZestJsonDiag(arena, io, compiler, lib_dir, global_cache, dir, "uninit_call_arg.zig",
        \\const std = @import("std");
        \\fn fillBuf(dst: []u8) void {
        \\    for (dst) |*b| b.* = 7;
        \\}
        \\fn bad() u8 {
        \\    var bytes: [16]u8 = undefined;
        \\    fillBuf(&bytes);
        \\    return bytes[0];
        \\}
        \\pub fn main() void {
        \\    std.mem.doNotOptimizeAway(bad());
        \\}
        \\
    , true);
    const d = try findDiagWithPrefix(rep, "zest.uninit.read:");
    var saw_hint = false;
    for (d.notes) |n| {
        if (mem.indexOf(u8, n.message, "uninitialized buffer passed to call that is not proven write-only") != null and
            mem.indexOf(u8, n.message, "@splat(0)") != null and
            mem.indexOf(u8, n.message, "**") == null and
            mem.indexOf(u8, n.message, "std.zest.OutSlice") != null and
            mem.indexOf(u8, n.message, "std.Io.Writer.fixed") != null)
        {
            saw_hint = true;
        }
    }
    if (!saw_hint) {
        std.debug.print("[uninit_call_arg] missing call-arg uninit hint note; notes:\n", .{});
        for (d.notes) |n| std.debug.print("  - {s}\n", .{n.message});
        return error.MissingUninitCallHint;
    }
}

fn infraFzestDiagUxFzestContextAndNoAirJargon(_: mem.Allocator, arena: mem.Allocator, io: Io, compiler: []const u8, lib_dir: []const u8, global_cache: []const u8, dir: []const u8) !void {
    // 1. -fzest on a .zig file must say "in Core Zest", NOT "in .zest files".
    {
        const rep = try runZestJsonDiag(arena, io, compiler, lib_dir, global_cache, dir, "fzest_ctx.zig",
            \\fn bad(p: *const u32) *const u8 {
            \\    return @ptrCast(p);
            \\}
            \\pub fn main() void {
            \\    var x: u32 = 1;
            \\    _ = bad(&x);
            \\}
            \\
        , true);
        const d = try findDiagWithPrefix(rep, "zest.raw.ptr_cast:");
        try assertNotContains(d.message, "in .zest files", "fzest_ctx_zig");
        try assertContains(d.message, "in Core Zest", "fzest_ctx_zig");
    }

    // 2. .zest file preserves "in .zest files".
    {
        const rep = try runZestJsonDiag(arena, io, compiler, lib_dir, global_cache, dir, "zest_ctx.zest",
            \\fn bad(p: *const u32) *const u8 {
            \\    return @ptrCast(p);
            \\}
            \\pub fn main() void {
            \\    var x: u32 = 1;
            \\    _ = bad(&x);
            \\}
            \\
        , false);
        const d = try findDiagWithPrefix(rep, "zest.raw.ptr_cast:");
        try assertContains(d.message, "in .zest files", "zest_ctx_zest");
    }

    // 3. unsupported_op must NOT say "AIR op"; says "operation '...' is outside the Core Zest safe subset".
    {
        const rep = try runZestJsonDiag(arena, io, compiler, lib_dir, global_cache, dir, "unsupported_op_wording.zig",
            \\const std = @import("std");
            \\fn bad(x: *const u32) void {
            \\    @prefetch(x, .{ .rw = .read, .locality = 3, .cache = .data });
            \\}
            \\pub fn main() void {
            \\    const x: u32 = 1;
            \\    bad(&x);
            \\}
            \\
        , true);
        const d = try findDiagWithPrefix(rep, "zest.core.unsupported_op:");
        try assertNotContains(d.message, "AIR op", "unsupported_op_wording");
        try assertContains(d.message, "operation '", "unsupported_op_wording");
        try assertContains(d.message, "substrate module", "unsupported_op_wording");
    }
}

fn infraFzestArrayToVectorSimd(_: mem.Allocator, arena: mem.Allocator, io: Io, compiler: []const u8, lib_dir: []const u8, global_cache: []const u8, dir: []const u8) !void {
    try assertFzestExpectCode(arena, io, compiler, lib_dir, global_cache, dir, "array_to_vector_ok.zig",
        \\const std = @import("std");
        \\fn widenAscii(input: []const u8, output: []u32) usize {
        \\    var i: usize = 0;
        \\    const V = @Vector(16, u8);
        \\    while (i + 16 <= input.len and i + 16 <= output.len) : (i += 16) {
        \\        const v: V = input[i..][0..16].*;
        \\        if (@reduce(.Or, v >= @as(V, @splat(0x80)))) break;
        \\        const w: @Vector(16, u32) = @intCast(v);
        \\        output[i..][0..16].* = w;
        \\    }
        \\    return i;
        \\}
        \\fn smallVec(arr: [4]u8) u8 {
        \\    const v: @Vector(4, u8) = arr;
        \\    return @reduce(.Add, v);
        \\}
        \\pub fn main() void {
        \\    var out: [32]u32 = @splat(0);
        \\    const n = widenAscii("0123456789abcdef0123456789abcdef", &out);
        \\    const s = smallVec(.{ 1, 2, 3, 4 });
        \\    std.mem.doNotOptimizeAway(n + s + out[0]);
        \\}
        \\
    , false, null);
}

fn infraFzestReaderFixedSharedBorrowSoundness(_: mem.Allocator, arena: mem.Allocator, io: Io, compiler: []const u8, lib_dir: []const u8, global_cache: []const u8, dir: []const u8) !void {
    // Positive 1: Ghostty glyf.zig pattern — Reader.fixed(self.data) + shared read self.entryType() + reader.takeByte().
    try assertFzestExpectCode(arena, io, compiler, lib_dir, global_cache, dir, "reader_fixed_shared_ok.zig",
        \\const std = @import("std");
        \\const Entry = struct {
        \\    contours: i16,
        \\    data: []const u8,
        \\    fn entryType(self: Entry) bool {
        \\        return self.contours >= 0 and self.data.len > 0;
        \\    }
        \\    fn parse(self: Entry) !u8 {
        \\        var reader: std.Io.Reader = .fixed(self.data);
        \\        if (!self.entryType()) return 0;
        \\        if (self.data.len < 2) return 0;
        \\        const a = try reader.takeByte();
        \\        const b = try reader.takeByte();
        \\        return a +% b;
        \\    }
        \\};
        \\fn readAlongWithLocalBuf() !u8 {
        \\    var buf = [_]u8{ 10, 20, 30, 40 };
        \\    var reader: std.Io.Reader = .fixed(&buf);
        \\    const b0 = buf[0];
        \\    const b1 = try reader.takeByte();
        \\    return b0 +% b1;
        \\}
        \\pub fn main() void {
        \\    const e: Entry = .{ .contours = 1, .data = "ABCD" };
        \\    std.mem.doNotOptimizeAway(e.parse() catch 0);
        \\    std.mem.doNotOptimizeAway(readAlongWithLocalBuf() catch 0);
        \\}
        \\
    , false, null);

    // Negative 1 (Soundness!): mutating buf while Reader.fixed(&buf) is still live MUST fail with alias_conflict + 3 spans.
    {
        const rep = try runZestJsonDiag(arena, io, compiler, lib_dir, global_cache, dir, "reader_fixed_mut_conflict.zig",
            \\const std = @import("std");
            \\fn bad() !u8 {
            \\    var buf = [_]u8{ 1, 2, 3, 4 };
            \\    var reader: std.Io.Reader = .fixed(&buf);
            \\    buf[0] = 'X';
            \\    return try reader.takeByte();
            \\}
            \\pub fn main() void {
            \\    std.mem.doNotOptimizeAway(bad() catch 0);
            \\}
            \\
        , true);
        const d = try findDiagWithPrefix(rep, "zest.core.alias_conflict:");
        var saw_created = false;
        var saw_later_used = false;
        for (d.notes) |n| {
            if (mem.indexOf(u8, n.message, "active shared borrow created here") != null) saw_created = true;
            if (mem.indexOf(u8, n.message, "active borrow later used here") != null and n.line == 6) saw_later_used = true;
        }
        if (!saw_created or !saw_later_used) {
            std.debug.print("[reader_fixed_mut_conflict] expected shared borrow created + later used@6; notes:\n", .{});
            for (d.notes) |n| std.debug.print("  line={?d} msg={s}\n", .{ n.line, n.message });
            return error.MissingAliasNoteSpan;
        }
    }

    // Negative 2 (Soundness!): passing (&reader, &buf) to mutating helper MUST fail with alias_conflict.
    try assertFzestExpectCode(arena, io, compiler, lib_dir, global_cache, dir, "reader_fixed_call_mut_conflict.zig",
        \\const std = @import("std");
        \\fn mutateWhileReading(r: *std.Io.Reader, dst: []u8) !u8 {
        \\    dst[0] = 'Z';
        \\    return try r.takeByte();
        \\}
        \\fn bad() !u8 {
        \\    var buf = [_]u8{ 1, 2, 3, 4 };
        \\    var reader: std.Io.Reader = .fixed(&buf);
        \\    return try mutateWhileReading(&reader, &buf);
        \\}
        \\pub fn main() void {
        \\    std.mem.doNotOptimizeAway(bad() catch 0);
        \\}
        \\
    , false, "zest.core.alias_conflict");
}

fn infraFzestNeonR1DiagUxAndReaderFixes(_: mem.Allocator, arena: mem.Allocator, io: Io, compiler: []const u8, lib_dir: []const u8, global_cache: []const u8, dir: []const u8) !void {
    // Finding 2: std.Io.Reader.defaultRebase bypasses vtable.rebase and mutates r.buffer directly -> MUST fail!
    try assertFzestExpectCode(arena, io, compiler, lib_dir, global_cache, dir, "reader_default_rebase_bad.zig",
        \\const std = @import("std");
        \\fn bad() !void {
        \\    var r: std.Io.Reader = .fixed("hello");
        \\    try r.defaultRebase(4);
        \\}
        \\pub fn main() void {
        \\    bad() catch {};
        \\}
        \\
    , false, "zest.core.unsupported_op");

    // Finding 3a: RLS branch merge of non-fixed Reader (mutable borrow) + Reader.fixed (shared borrow)
    // on the same buffer MUST keep the backing borrow mutable and reject concurrent shared reads!
    try assertFzestExpectCode(arena, io, compiler, lib_dir, global_cache, dir, "reader_branch_merge_same_buf_bad.zig",
        \\const std = @import("std");
        \\fn makeNonFixed(buf: []u8) std.Io.Reader {
        \\    return .fixed(buf);
        \\}
        \\fn bad(cond: bool) !u8 {
        \\    var buf = [_]u8{ 1, 2, 3, 4 };
        \\    var r: std.Io.Reader = undefined;
        \\    if (cond) {
        \\        r = makeNonFixed(&buf);
        \\    } else {
        \\        r = .fixed(&buf);
        \\    }
        \\    const c = buf[0];
        \\    const b = try r.takeByte();
        \\    return c +% b;
        \\}
        \\pub fn main() void {
        \\    std.mem.doNotOptimizeAway(bad(true) catch 0);
        \\}
        \\
    , false, "zest.core.alias_conflict");

    // Finding 3b: RLS branch merge on TWO different buffers (non-fixed on buf1, fixed on buf2)
    // MUST still reject a concurrent shared read on buf1 while calling r.takeByte()!
    try assertFzestExpectCode(arena, io, compiler, lib_dir, global_cache, dir, "reader_branch_merge_two_bufs_bad.zig",
        \\const std = @import("std");
        \\fn makeNonFixed(buf: []u8) std.Io.Reader {
        \\    return .fixed(buf);
        \\}
        \\fn bad(cond: bool) !u8 {
        \\    var buf1 = [_]u8{ 1, 2, 3, 4 };
        \\    var buf2 = [_]u8{ 5, 6, 7, 8 };
        \\    var r: std.Io.Reader = undefined;
        \\    if (cond) {
        \\        r = makeNonFixed(&buf1);
        \\    } else {
        \\        r = .fixed(&buf2);
        \\    }
        \\    const s = &buf1[0];
        \\    const b = try r.takeByte();
        \\    return s.* +% b;
        \\}
        \\pub fn main() void {
        \\    std.mem.doNotOptimizeAway(bad(true) catch 0);
        \\}
        \\
    , false, "zest.core.alias_conflict");

    // Finding 4: When borrow's last use is the exact same source location as the conflicting call,
    // do NOT emit a duplicate same-span "active borrow later used here" note.
    {
        const rep = try runZestJsonDiag(arena, io, compiler, lib_dir, global_cache, dir, "alias_same_span_no_dup_note.zig",
            \\const std = @import("std");
            \\fn mutateAndRead(x: *u32, r: *const u32) u32 {
            \\    x.* += 1;
            \\    return r.*;
            \\}
            \\fn bad() u32 {
            \\    var x: u32 = 1;
            \\    const r: *const u32 = &x;
            \\    return mutateAndRead(&x, r);
            \\}
            \\pub fn main() void {
            \\    std.mem.doNotOptimizeAway(bad());
            \\}
            \\
        , true);
        const d = try findDiagWithPrefix(rep, "zest.core.alias_conflict:");
        var saw_created = false;
        for (d.notes) |n| {
            if (mem.indexOf(u8, n.message, "active shared borrow created here") != null) saw_created = true;
            if (mem.indexOf(u8, n.message, "active borrow later used here") != null and
                n.line == d.line and n.column == d.column)
            {
                std.debug.print("[alias_same_span_no_dup_note] unexpected duplicate same-span later-used note at {?d}:{?d}\n", .{ n.line, n.column });
                return error.DuplicateSameSpanNote;
            }
        }
        if (!saw_created) {
            std.debug.print("[alias_same_span_no_dup_note] missing created note\n", .{});
            return error.MissingAliasNoteSpan;
        }
    }

    // Bonus 5a: array_to_vector with pointer elements MUST be rejected by Type Wall.
    try assertFzestExpectCode(arena, io, compiler, lib_dir, global_cache, dir, "array_to_vector_ptr_bad.zig",
        \\const std = @import("std");
        \\fn bad() *u8 {
        \\    var x: u8 = 1;
        \\    var y: u8 = 2;
        \\    const arr: [2]*u8 = .{ &x, &y };
        \\    const v: @Vector(2, *u8) = arr;
        \\    return v[0];
        \\}
        \\pub fn main() void {
        \\    std.mem.doNotOptimizeAway(bad());
        \\}
        \\
    , false, "zest.core.type_wall");

    // Bonus 5b: array_to_vector on an uninitialized/partially-uninitialized array MUST be rejected with zest.uninit.read.
    try assertFzestExpectCode(arena, io, compiler, lib_dir, global_cache, dir, "array_to_vector_uninit_bad.zig",
        \\const std = @import("std");
        \\fn bad() u8 {
        \\    var arr: [4]u8 = undefined;
        \\    arr[0] = 1;
        \\    const v: @Vector(4, u8) = arr;
        \\    return @reduce(.Add, v);
        \\}
        \\pub fn main() void {
        \\    std.mem.doNotOptimizeAway(bad());
        \\}
        \\
    , false, "zest.uninit.read");
}

fn infraFzestStructuredAsyncSafety(_: mem.Allocator, arena: mem.Allocator, io: Io, compiler: []const u8, lib_dir: []const u8, global_cache: []const u8, dir: []const u8) !void {
    // Positive: canonical Zig 0.17 structured async on plain .zig under -fzest
    // (Future, TaskGroup, Io.Future, Io.Group, Channel, AsyncMutex, selectFirst, borrow + mutate after await).
    try assertFzestExpectCode(arena, io, compiler, lib_dir, global_cache, dir, "async_safe_ok.zig",
        \\const std = @import("std");
        \\fn readCfg(cfg: *const u32) u32 {
        \\    return cfg.* + 1;
        \\}
        \\fn addLocked(v: *u32, d: u32) u32 {
        \\    v.* += d;
        \\    return v.*;
        \\}
        \\fn producer(io: std.Io, ch: *std.zest.Channel(u32), cfg: *const u32) std.Io.Cancelable!void {
        \\    defer ch.close(io);
        \\    ch.putOne(io, cfg.*) catch |err| switch (err) {
        \\        error.Closed => return,
        \\        error.Canceled => return error.Canceled,
        \\    };
        \\}
        \\fn consumer(io: std.Io, ch: *std.zest.Channel(u32), mu: *std.zest.AsyncMutex(u32)) std.Io.Cancelable!void {
        \\    while (true) {
        \\        const item = ch.getOne(io) catch |err| switch (err) {
        \\            error.Closed => return,
        \\            error.Canceled => return error.Canceled,
        \\        };
        \\        _ = try mu.withLock(io, addLocked, item);
        \\    }
        \\}
        \\fn run(io: std.Io) !u32 {
        \\    var cfg: u32 = 20;
        \\    var fut = std.zest.async(io, readCfg, .{&cfg});
        \\    defer _ = fut.cancel(io);
        \\    const f_res = fut.await(io);
        \\    cfg = 22;
        \\
        \\    var buf: [4]u32 = undefined;
        \\    var ch = std.zest.Channel(u32).init(&buf);
        \\    var mu = std.zest.AsyncMutex(u32).init(0);
        \\    var group = std.zest.TaskGroup.init();
        \\    defer group.cancel(io);
        \\    try group.concurrent(io, producer, .{ io, &ch, &cfg });
        \\    try group.concurrent(io, consumer, .{ io, &ch, &mu });
        \\    try group.await(io);
        \\    const total = try mu.withLock(io, addLocked, f_res);
        \\    return total;
        \\}
        \\pub fn main() void {
        \\    std.mem.doNotOptimizeAway(run(std.Io.failing) catch 0);
        \\}
        \\
    , false, null);

    // Negative 1: leaked Future on try early-return path -> zest.core.leak.
    try assertFzestExpectCode(arena, io, compiler, lib_dir, global_cache, dir, "async_leak_try_bad.zig",
        \\const std = @import("std");
        \\fn work(x: u32) u32 {
        \\    return x + 1;
        \\}
        \\fn mayFail(flag: bool) error{Boom}!void {
        \\    if (flag) return error.Boom;
        \\}
        \\fn bad(io: std.Io, flag: bool) !u32 {
        \\    var fut = std.zest.async(io, work, .{1});
        \\    try mayFail(flag);
        \\    return fut.await(io);
        \\}
        \\pub fn main() void {
        \\    std.mem.doNotOptimizeAway(bad(std.Io.failing, false) catch 0);
        \\}
        \\
    , false, "zest.core.leak");

    // Negative 2: mutating stack local borrowed by active Future -> zest.core.alias_conflict.
    try assertFzestExpectCode(arena, io, compiler, lib_dir, global_cache, dir, "async_mutate_borrowed_bad.zig",
        \\const std = @import("std");
        \\fn readCfg(cfg: *const u32) u32 {
        \\    return cfg.*;
        \\}
        \\fn bad(io: std.Io) u32 {
        \\    var cfg: u32 = 10;
        \\    var fut = std.zest.async(io, readCfg, .{&cfg});
        \\    cfg = 99;
        \\    return fut.await(io);
        \\}
        \\pub fn main() void {
        \\    std.mem.doNotOptimizeAway(bad(std.Io.failing));
        \\}
        \\
    , false, "zest.core.alias_conflict");

    // Negative 3: passing raw mutable *u32 into io.async -> zest.core.spawn_unsync.
    try assertFzestExpectCode(arena, io, compiler, lib_dir, global_cache, dir, "async_raw_mut_spawn_bad.zig",
        \\const std = @import("std");
        \\fn race(p: *u32) void {
        \\    p.* += 1;
        \\}
        \\fn bad(io: std.Io) void {
        \\    var x: u32 = 0;
        \\    var fut = io.async(race, .{&x});
        \\    fut.await(io);
        \\}
        \\pub fn main() void {
        \\    bad(std.Io.failing);
        \\}
        \\
    , false, "zest.core.spawn_unsync");

    // Negative 4: returning Future borrowing local stack var -> zest.core.dangling_return.
    try assertFzestExpectCode(arena, io, compiler, lib_dir, global_cache, dir, "async_return_dangling_future_bad.zig",
        \\const std = @import("std");
        \\fn readCfg(cfg: *const u32) u32 {
        \\    return cfg.*;
        \\}
        \\fn bad(io: std.Io, x: u32) std.zest.Future(u32) {
        \\    const cfg: u32 = x + 1;
        \\    return std.zest.async(io, readCfg, .{&cfg});
        \\}
        \\pub fn main() void {
        \\    var x: u32 = 7;
        \\    std.mem.doNotOptimizeAway(&x);
        \\    var f = bad(std.Io.failing, x);
        \\    std.mem.doNotOptimizeAway(f.await(std.Io.failing));
        \\}
        \\
    , false, "zest.core.dangling_return");
}

fn infraFzestSimIoEndToEnd(_: mem.Allocator, arena: mem.Allocator, io: Io, compiler: []const u8, lib_dir: []const u8, global_cache: []const u8, dir: []const u8) !void {
    // 1. Positive E2E: compile AND execute a `-fzest` program running SimIo + TaskGroup +
    // Channel + AsyncMutex + selectFirst with deterministic virtual time.
    const e2e_src = try Dir.path.join(arena, &.{ dir, "sim_io_e2e.zig" });
    try Dir.cwd().writeFile(io, .{
        .sub_path = e2e_src,
        .data =
        \\const std = @import("std");
        \\
        \\fn addLocked(v: *u64, delta: u64) u64 {
        \\    v.* += delta;
        \\    return v.*;
        \\}
        \\
        \\fn producer(io: std.Io, ch: *std.zest.Channel(u32)) std.Io.Cancelable!void {
        \\    defer ch.close(io);
        \\    var i: u32 = 1;
        \\    while (i <= 10) : (i += 1) {
        \\        try io.sleep(.fromMilliseconds(1), .awake);
        \\        ch.putOne(io, i) catch |err| switch (err) {
        \\            error.Closed => return,
        \\            error.Canceled => return error.Canceled,
        \\        };
        \\    }
        \\}
        \\
        \\fn consumer(io: std.Io, ch: *std.zest.Channel(u32), mu: *std.zest.AsyncMutex(u64)) std.Io.Cancelable!void {
        \\    while (true) {
        \\        const item = ch.getOne(io) catch |err| switch (err) {
        \\            error.Closed => return,
        \\            error.Canceled => return error.Canceled,
        \\        };
        \\        _ = try mu.withLock(io, addLocked, @as(u64, item));
        \\    }
        \\}
        \\
        \\fn fastArm(io: std.Io) std.Io.Cancelable!u32 {
        \\    try io.sleep(.fromMilliseconds(5), .awake);
        \\    return 42;
        \\}
        \\
        \\fn slowArm(io: std.Io) std.Io.Cancelable!u32 {
        \\    try io.sleep(.fromSeconds(3600), .awake);
        \\    return 999;
        \\}
        \\
        \\fn runSim(gpa: std.mem.Allocator) !void {
        \\    var sim = std.zest.SimIo.init(gpa, .{ .seed = 0xCAFE_BABE });
        \\    defer sim.deinit();
        \\    const io = sim.io();
        \\
        \\    var ch_buf: [4]u32 = undefined;
        \\    var ch = std.zest.Channel(u32).init(&ch_buf);
        \\    var mu = std.zest.AsyncMutex(u64).init(0);
        \\
        \\    var group = std.zest.TaskGroup.init();
        \\    defer group.cancel(io);
        \\    try group.concurrent(io, producer, .{ io, &ch });
        \\    try group.concurrent(io, consumer, .{ io, &ch, &mu });
        \\    try group.await(io);
        \\
        \\    const sum = try mu.withLock(io, addLocked, @as(u64, 0));
        \\    if (sum != 55) @panic("wrong channel/mutex sum");
        \\    if (sim.nowNs() != 10 * std.time.ns_per_ms) @panic("wrong virtual time after group");
        \\
        \\    const race = try std.zest.selectFirst(io, .{
        \\        .fast = .{ fastArm, .{io} },
        \\        .slow = .{ slowArm, .{io} },
        \\    });
        \\    const winner_val: u32 = switch (race) {
        \\        .fast => |r| try r,
        \\        .slow => @panic("slow arm should have been canceled"),
        \\    };
        \\    if (winner_val != 42) @panic("wrong winner value");
        \\    if (sim.nowNs() != 15 * std.time.ns_per_ms) @panic("wrong virtual time after selectFirst");
        \\    if (sim.stats().tasks_canceled < 1) @panic("expected canceled loser task");
        \\}
        \\
        \\pub fn main() !void {
        \\    var mem_buf: [512 * 1024]u8 = @splat(0);
        \\    var fba = std.heap.FixedBufferAllocator.init(&mem_buf);
        \\    try runSim(fba.allocator());
        \\}
        \\
        ,
    });
    const bin_path = try Dir.path.join(arena, &.{ dir, "sim_io_e2e_bin" });
    const emit_arg = try std.fmt.allocPrint(arena, "-femit-bin={s}", .{bin_path});
    const build_res = try std.process.run(arena, io, .{
        .argv = &.{ compiler, "build-exe", "-fzest", "--zig-lib-dir", lib_dir, "--global-cache-dir", global_cache, emit_arg, e2e_src },
        .cwd = .{ .path = dir },
    });
    if (build_res.term != .exited or build_res.term.exited != 0) {
        std.debug.print("sim_io_e2e build stderr:\n{s}\n", .{build_res.stderr});
        return error.BuildFailed;
    }
    const run_res = try std.process.run(arena, io, .{
        .argv = &.{bin_path},
        .cwd = .{ .path = dir },
    });
    if (run_res.term != .exited or run_res.term.exited != 0) {
        std.debug.print("sim_io_e2e run stderr:\n{s}\n", .{run_res.stderr});
        return error.RunFailed;
    }

    // 2. Negative `-fzest` checks for SimIo on plain `.zig`.
    try assertFzestExpectCode(arena, io, compiler, lib_dir, global_cache, dir, "sim_io_leak_bad.zig",
        \\const std = @import("std");
        \\fn bad(gpa: std.mem.Allocator) void {
        \\    var sim = std.zest.SimIo.init(gpa, .{ .seed = 1 });
        \\    _ = &sim;
        \\}
        \\pub fn main() void {
        \\    var buf: [64]u8 = @splat(0);
        \\    var fba = std.heap.FixedBufferAllocator.init(&buf);
        \\    bad(fba.allocator());
        \\}
        \\
    , false, "zest.core.leak");

    try assertFzestExpectCode(arena, io, compiler, lib_dir, global_cache, dir, "sim_io_uaf_io_bad.zig",
        \\const std = @import("std");
        \\fn bad(gpa: std.mem.Allocator) i96 {
        \\    var sim = std.zest.SimIo.init(gpa, .{ .seed = 1 });
        \\    const io = sim.io();
        \\    sim.deinit();
        \\    return std.Io.Clock.awake.now(io).toNanoseconds();
        \\}
        \\pub fn main() void {
        \\    var buf: [64]u8 = @splat(0);
        \\    var fba = std.heap.FixedBufferAllocator.init(&buf);
        \\    std.mem.doNotOptimizeAway(bad(fba.allocator()));
        \\}
        \\
    , false, "zest.core.alias_conflict");

    try assertFzestExpectCode(arena, io, compiler, lib_dir, global_cache, dir, "sim_io_field_bypass_bad.zig",
        \\const std = @import("std");
        \\fn bad(gpa: std.mem.Allocator) i96 {
        \\    var sim = std.zest.SimIo.init(gpa, .{ .seed = 1 });
        \\    defer sim.deinit();
        \\    return sim.current_time_ns;
        \\}
        \\pub fn main() void {
        \\    var buf: [64]u8 = @splat(0);
        \\    var fba = std.heap.FixedBufferAllocator.init(&buf);
        \\    std.mem.doNotOptimizeAway(bad(fba.allocator()));
        \\}
        \\
    , false, "zest.core.type_wall");
}

fn parseStackBudgetField(line: []const u8, prefix: []const u8) ?[]const u8 {
    const start = mem.indexOf(u8, line, prefix) orelse return null;
    const rest = line[start + prefix.len ..];
    const end = mem.indexOfScalar(u8, rest, ' ') orelse rest.len;
    return rest[0..end];
}

fn parseByteValue(tok: []const u8) !u64 {
    if (!mem.endsWith(u8, tok, "B")) return error.InvalidBudgetFormat;
    return std.fmt.parseInt(u64, tok[0 .. tok.len - 1], 10);
}

fn infraFzestStackBudgetAndDstChaos(_: mem.Allocator, arena: mem.Allocator, io: Io, compiler: []const u8, lib_dir: []const u8, global_cache: []const u8, dir: []const u8) !void {
    // 1. End-to-end transitive call-graph stack budgets (`ZEST_STACK_BUDGET=1` and `=summary`)
    //    on a real multi-function program containing a leaf, a diamond call DAG, direct recursion,
    //    and an indirect call.
    const sb_src = try Dir.path.join(arena, &.{ dir, "stack_budget_dag.zig" });
    try Dir.cwd().writeFile(io, .{
        .sub_path = sb_src,
        .data =
        \\noinline fn leafFn(a: i64, b: i64) i64 {
        \\    return a +% b;
        \\}
        \\
        \\noinline fn leftBranch(a: i64, b: i64) i64 {
        \\    var buf: [16]i64 = .{
        \\        a,      b,      a ^ b,  a +% b,
        \\        a -% b, a *% b, b +% 1, a +% 2,
        \\        a +% 3, b +% 4, a ^ 5,  b ^ 6,
        \\        a +% 7, b +% 8, a -% 9, b +% 10,
        \\    };
        \\    const idx: usize = @intCast(@as(u64, @bitCast(a)) & 15);
        \\    const idx2: usize = @intCast(@as(u64, @bitCast(b)) & 15);
        \\    buf[idx] = leafFn(buf[idx], buf[idx2]);
        \\    return buf[idx] +% buf[idx2];
        \\}
        \\
        \\noinline fn rightBranch(a: i64, b: i64) i64 {
        \\    return leafFn(a, b) +% 1;
        \\}
        \\
        \\noinline fn diamondRoot(a: i64, b: i64) i64 {
        \\    return leftBranch(a, b) +% rightBranch(b, a);
        \\}
        \\
        \\noinline fn directRecurse(n: i64) i64 {
        \\    if (n <= 0) return 1;
        \\    return n +% directRecurse(n - 1);
        \\}
        \\
        \\noinline fn indirectCaller(f: *const fn (i64, i64) i64, x: i64, y: i64) i64 {
        \\    return f(x, y);
        \\}
        \\
        \\pub fn main() void {
        \\    const r = diamondRoot(10, 20) +% directRecurse(5) +% indirectCaller(&leafFn, 3, 4);
        \\    if (r == 0) unreachable;
        \\}
        \\
        ,
    });

    const sb_cache = try Dir.path.join(arena, &.{ dir, "sb_cache" });
    const sb_obj = try Dir.path.join(arena, &.{ dir, "stack_budget_dag.o" });
    const emit_obj = try std.fmt.allocPrint(arena, "-femit-bin={s}", .{sb_obj});

    var env_verbose = std.process.Environ.Map.init(arena);
    try env_verbose.put("ZEST_STACK_BUDGET", "1");

    const sb_res = try std.process.run(arena, io, .{
        .argv = &.{
            compiler, "build-obj", "-OReleaseFast", "-fno-llvm",
            "--zig-lib-dir", lib_dir,
            "--cache-dir", sb_cache,
            "--global-cache-dir", global_cache,
            emit_obj, sb_src,
        },
        .cwd = .{ .path = dir },
        .environ_map = &env_verbose,
    });
    if (sb_res.term != .exited or sb_res.term.exited != 0) {
        std.debug.print("stack_budget_dag build stderr:\n{s}\n", .{sb_res.stderr});
        return error.BuildFailed;
    }

    var leaf_local: ?u64 = null;
    var leaf_total: ?u64 = null;
    var left_local: ?u64 = null;
    var left_total: ?u64 = null;
    var right_local: ?u64 = null;
    var right_total: ?u64 = null;
    var root_local: ?u64 = null;
    var root_total: ?u64 = null;
    var saw_recurse = false;
    var saw_indirect = false;

    var lines = mem.splitScalar(u8, sb_res.stderr, '\n');
    while (lines.next()) |line| {
        if (!mem.startsWith(u8, line, "ZEST_STACK_BUDGET_GRAPH: ")) continue;
        if (mem.indexOf(u8, line, ".leafFn ") != null) {
            leaf_local = try parseByteValue(parseStackBudgetField(line, "local=") orelse return error.MissingBudgetField);
            leaf_total = try parseByteValue(parseStackBudgetField(line, "total=") orelse return error.MissingBudgetField);
            const depth = parseStackBudgetField(line, "depth=") orelse return error.MissingBudgetField;
            if (!mem.eql(u8, depth, "1")) return error.WrongLeafDepth;
            if (parseStackBudgetField(line, "rec_stack=") == null) return error.MissingRecStack;
        } else if (mem.indexOf(u8, line, ".leftBranch ") != null) {
            left_local = try parseByteValue(parseStackBudgetField(line, "local=") orelse return error.MissingBudgetField);
            left_total = try parseByteValue(parseStackBudgetField(line, "total=") orelse return error.MissingBudgetField);
            const depth = parseStackBudgetField(line, "depth=") orelse return error.MissingBudgetField;
            if (!mem.eql(u8, depth, "2")) return error.WrongLeftDepth;
        } else if (mem.indexOf(u8, line, ".rightBranch ") != null) {
            right_local = try parseByteValue(parseStackBudgetField(line, "local=") orelse return error.MissingBudgetField);
            right_total = try parseByteValue(parseStackBudgetField(line, "total=") orelse return error.MissingBudgetField);
            const depth = parseStackBudgetField(line, "depth=") orelse return error.MissingBudgetField;
            if (!mem.eql(u8, depth, "2")) return error.WrongRightDepth;
        } else if (mem.indexOf(u8, line, ".diamondRoot ") != null) {
            root_local = try parseByteValue(parseStackBudgetField(line, "local=") orelse return error.MissingBudgetField);
            root_total = try parseByteValue(parseStackBudgetField(line, "total=") orelse return error.MissingBudgetField);
            const depth = parseStackBudgetField(line, "depth=") orelse return error.MissingBudgetField;
            if (!mem.eql(u8, depth, "3")) return error.WrongRootDepth;
        } else if (mem.indexOf(u8, line, ".directRecurse ") != null) {
            const total = parseStackBudgetField(line, "total=") orelse return error.MissingBudgetField;
            if (!mem.eql(u8, total, "unbounded_recursion")) return error.WrongRecurseTotal;
            saw_recurse = true;
        } else if (mem.indexOf(u8, line, ".indirectCaller ") != null) {
            const total = parseStackBudgetField(line, "total=") orelse return error.MissingBudgetField;
            if (!mem.eql(u8, total, "unbounded_indirect")) return error.WrongIndirectTotal;
            saw_indirect = true;
        }
    }

    if (leaf_local == null or left_local == null or right_local == null or root_local == null or !saw_recurse or !saw_indirect) {
        std.debug.print("stack_budget_dag missing expected graph lines; stderr:\n{s}\n", .{sb_res.stderr});
        return error.MissingStackBudgetGraphLines;
    }
    if (leaf_total.? != leaf_local.?) return error.WrongLeafTotal;
    if (left_total.? != left_local.? + leaf_total.?) return error.WrongLeftTotal;
    if (right_total.? != right_local.? + leaf_total.?) return error.WrongRightTotal;
    const expected_root_total = root_local.? + @max(left_total.?, right_total.?);
    if (root_total.? != expected_root_total) {
        std.debug.print("diamondRoot total={d} expected={d} (root_local={d}, left_total={d}, right_total={d})\n", .{
            root_total.?, expected_root_total, root_local.?, left_total.?, right_total.?,
        });
        return error.WrongDiamondRootTotal;
    }

    // 1b. Also verify `ZEST_STACK_BUDGET=summary` emits ONLY `ZEST_STACK_BUDGET_GRAPH:` lines
    //     (no noisy per-function `ZEST_STACK_BUDGET:` lines).
    const sb_cache_sum = try Dir.path.join(arena, &.{ dir, "sb_cache_sum" });
    const sb_obj_sum = try Dir.path.join(arena, &.{ dir, "stack_budget_dag_sum.o" });
    const emit_obj_sum = try std.fmt.allocPrint(arena, "-femit-bin={s}", .{sb_obj_sum});
    var env_summary = std.process.Environ.Map.init(arena);
    try env_summary.put("ZEST_STACK_BUDGET", "summary");
    const sb_sum_res = try std.process.run(arena, io, .{
        .argv = &.{
            compiler, "build-obj", "-OReleaseFast", "-fno-llvm",
            "--zig-lib-dir", lib_dir,
            "--cache-dir", sb_cache_sum,
            "--global-cache-dir", global_cache,
            emit_obj_sum, sb_src,
        },
        .cwd = .{ .path = dir },
        .environ_map = &env_summary,
    });
    if (sb_sum_res.term != .exited or sb_sum_res.term.exited != 0) {
        std.debug.print("stack_budget_dag summary stderr:\n{s}\n", .{sb_sum_res.stderr});
        return error.BuildFailed;
    }
    if (mem.indexOf(u8, sb_sum_res.stderr, "ZEST_STACK_BUDGET: ") != null) {
        std.debug.print("ZEST_STACK_BUDGET=summary unexpectedly emitted per-fn line:\n{s}\n", .{sb_sum_res.stderr});
        return error.UnexpectedVerboseBudgetLine;
    }
    if (mem.indexOf(u8, sb_sum_res.stderr, "ZEST_STACK_BUDGET_GRAPH: ") == null) {
        std.debug.print("ZEST_STACK_BUDGET=summary missing graph output:\n{s}\n", .{sb_sum_res.stderr});
        return error.MissingStackBudgetGraphLines;
    }

    // 2. Compile & run a `-fzest` program exercising `SimIo` with `timer_jitter_ns`,
    //    `guard_pages`, `measure_stack_watermark`, and deterministic `traceHash()` replay!
    const dst_src = try Dir.path.join(arena, &.{ dir, "dst_chaos_fzest.zig" });
    try Dir.cwd().writeFile(io, .{
        .sub_path = dst_src,
        .data =
        \\const std = @import("std");
        \\
        \\fn addLocked(v: *u64, d: u64) void {
        \\    v.* += d;
        \\}
        \\
        \\fn readLocked(v: *u64) u64 {
        \\    return v.*;
        \\}
        \\
        \\fn worker(io: std.Io, ch: *std.zest.Channel(u32), mu: *std.zest.AsyncMutex(u64)) std.Io.Cancelable!void {
        \\    while (true) {
        \\        const item = ch.getOne(io) catch |err| switch (err) {
        \\            error.Closed => return,
        \\            error.Canceled => return error.Canceled,
        \\        };
        \\        try io.sleep(.fromMicroseconds(100), .awake);
        \\        try mu.withLock(io, addLocked, @as(u64, item));
        \\    }
        \\}
        \\
        \\fn sender(io: std.Io, ch: *std.zest.Channel(u32)) std.Io.Cancelable!void {
        \\    defer ch.close(io);
        \\    var i: u32 = 1;
        \\    while (i <= 8) : (i += 1) {
        \\        ch.putOne(io, i) catch |err| switch (err) {
        \\            error.Closed => return,
        \\            error.Canceled => return error.Canceled,
        \\        };
        \\    }
        \\}
        \\
        \\fn fastArm(io: std.Io) std.Io.Cancelable!u32 {
        \\    try io.sleep(.fromMilliseconds(3), .awake);
        \\    return 11;
        \\}
        \\
        \\fn slowArm(io: std.Io) std.Io.Cancelable!u32 {
        \\    try io.sleep(.fromSeconds(60), .awake);
        \\    return 99;
        \\}
        \\
        \\const RunDigest = struct {
        \\    trace_hash: u64,
        \\    now_ns: i96,
        \\    peak_stack: usize,
        \\};
        \\
        \\fn runSeed(gpa: std.mem.Allocator, seed: u64) !RunDigest {
        \\    var sim = std.zest.SimIo.init(gpa, .{
        \\        .seed = seed,
        \\        .schedule_strategy = .random,
        \\        .guard_pages = true,
        \\        .measure_stack_watermark = true,
        \\        .timer_jitter_ns = 2_000_000,
        \\    });
        \\    defer sim.deinit();
        \\    const io = sim.io();
        \\
        \\    var buf: [3]u32 = undefined;
        \\    var ch = std.zest.Channel(u32).init(&buf);
        \\    var mu = std.zest.AsyncMutex(u64).init(0);
        \\    var group = std.zest.TaskGroup.init();
        \\    defer group.cancel(io);
        \\    try group.concurrent(io, sender, .{ io, &ch });
        \\    try group.concurrent(io, worker, .{ io, &ch, &mu });
        \\    try group.concurrent(io, worker, .{ io, &ch, &mu });
        \\    try group.await(io);
        \\
        \\    const total = try mu.withLock(io, readLocked, {});
        \\    if (total != 36) @panic("wrong sum");
        \\
        \\    const race = try std.zest.selectFirst(io, .{
        \\        .fast = .{ fastArm, .{io} },
        \\        .slow = .{ slowArm, .{io} },
        \\    });
        \\    const winner: u32 = switch (race) {
        \\        .fast => |r| try r,
        \\        .slow => @panic("slow arm should be canceled"),
        \\    };
        \\    if (winner != 11) @panic("wrong winner");
        \\
        \\    const st = sim.stats();
        \\    if (sim.traceHash() != st.trace_hash) @panic("traceHash mismatch with stats");
        \\    if (st.peak_fiber_stack_bytes == 0) @panic("expected non-zero peak stack");
        \\    return .{
        \\        .trace_hash = sim.traceHash(),
        \\        .now_ns = sim.nowNs(),
        \\        .peak_stack = st.peak_fiber_stack_bytes,
        \\    };
        \\}
        \\
        \\pub fn main() !void {
        \\    var mem_buf: [256 * 1024]u8 = @splat(0);
        \\    var fba = std.heap.FixedBufferAllocator.init(&mem_buf);
        \\    const a = try runSeed(fba.allocator(), 42);
        \\    fba.reset();
        \\    const b = try runSeed(fba.allocator(), 42);
        \\    if (a.trace_hash != b.trace_hash) @panic("traceHash replay mismatch");
        \\    if (a.now_ns != b.now_ns) @panic("nowNs replay mismatch");
        \\
        \\    var distinct: usize = 0;
        \\    var hashes: [10]u64 = @splat(0);
        \\    var s: u64 = 1;
        \\    while (s <= 10) : (s += 1) {
        \\        fba.reset();
        \\        const d = try runSeed(fba.allocator(), s);
        \\        var seen = false;
        \\        for (hashes[0..distinct]) |prev| {
        \\            if (prev == d.trace_hash) {
        \\                seen = true;
        \\                break;
        \\            }
        \\        }
        \\        if (!seen) {
        \\            hashes[distinct] = d.trace_hash;
        \\            distinct += 1;
        \\        }
        \\    }
        \\    if (distinct < 8) @panic("expected distinct traceHashes across seeds");
        \\}
        \\
        ,
    });
    const dst_bin = try Dir.path.join(arena, &.{ dir, "dst_chaos_fzest_bin" });
    const emit_dst = try std.fmt.allocPrint(arena, "-femit-bin={s}", .{dst_bin});
    const dst_build = try std.process.run(arena, io, .{
        .argv = &.{
            compiler, "build-exe", "-fzest",
            "--zig-lib-dir", lib_dir,
            "--global-cache-dir", global_cache,
            emit_dst, dst_src,
        },
        .cwd = .{ .path = dir },
    });
    if (dst_build.term != .exited or dst_build.term.exited != 0) {
        std.debug.print("dst_chaos_fzest build stderr:\n{s}\n", .{dst_build.stderr});
        return error.BuildFailed;
    }
    const dst_run = try std.process.run(arena, io, .{
        .argv = &.{dst_bin},
        .cwd = .{ .path = dir },
    });
    if (dst_run.term != .exited or dst_run.term.exited != 0) {
        std.debug.print("dst_chaos_fzest run stderr:\n{s}\n", .{dst_run.stderr});
        return error.RunFailed;
    }
}

fn infraFzestNeonR1StaticPtrBaseForged(_: mem.Allocator, arena: mem.Allocator, io: Io, compiler: []const u8, lib_dir: []const u8, global_cache: []const u8, dir: []const u8) !void {
    const helper_path = try Dir.path.join(arena, &.{ dir, "forged_const_helper.zig" });
    try Dir.cwd().writeFile(io, .{
        .sub_path = helper_path,
        .data =
        \\pub const Packet = struct {
        \\    payload: []const u8,
        \\};
        \\pub const FORGED_SLICE: []const u8 = @as([*]const u8, @ptrFromInt(0x1000))[0..4];
        \\pub const FORGED_SENTINEL_SLICE: [:0]const u8 = @as([*:0]const u8, @ptrFromInt(0x1000))[0..0 :0];
        \\pub const BAD_NAV: Packet = .{ .payload = FORGED_SLICE };
        \\pub const GOOD_NAV: Packet = .{ .payload = "ok" };
        \\pub const GOOD_EMPTY_SENTINEL: [:0]const u8 = "";
        \\pub extern const EXT_PKT: Packet;
        \\
        ,
    });

    // 1. UAV containing a forged @ptrFromInt slice must be rejected with zest.core.return_borrow.
    {
        const src = try Dir.path.join(arena, &.{ dir, "bad_uav_forged.zest" });
        try Dir.cwd().writeFile(io, .{
            .sub_path = src,
            .data =
            \\const std = @import("std");
            \\const h = @import("forged_const_helper.zig");
            \\fn bad() *const h.Packet {
            \\    return &.{ .payload = h.FORGED_SLICE };
            \\}
            \\pub fn main() void {
            \\    std.mem.doNotOptimizeAway(bad());
            \\}
            \\
            ,
        });
        const res = try std.process.run(arena, io, .{
            .argv = &.{ compiler, "check", "--zig-lib-dir", lib_dir, "--global-cache-dir", global_cache, src },
            .cwd = .{ .path = dir },
        });
        if (res.term == .exited and res.term.exited == 0) return error.ExpectedFailure;
        if (mem.indexOf(u8, res.stderr, "zest.core.return_borrow") == null) {
            std.debug.print("[bad_uav_forged] expected zest.core.return_borrow, got:\n{s}\n", .{res.stderr});
            return error.UnexpectedError;
        }
    }

    // 2. Const NAV containing a forged @ptrFromInt slice must be rejected with zest.core.return_borrow.
    {
        const src = try Dir.path.join(arena, &.{ dir, "bad_nav_forged.zest" });
        try Dir.cwd().writeFile(io, .{
            .sub_path = src,
            .data =
            \\const std = @import("std");
            \\const h = @import("forged_const_helper.zig");
            \\fn bad() *const h.Packet {
            \\    return &h.BAD_NAV;
            \\}
            \\pub fn main() void {
            \\    std.mem.doNotOptimizeAway(bad());
            \\}
            \\
            ,
        });
        const res = try std.process.run(arena, io, .{
            .argv = &.{ compiler, "check", "--zig-lib-dir", lib_dir, "--global-cache-dir", global_cache, src },
            .cwd = .{ .path = dir },
        });
        if (res.term == .exited and res.term.exited == 0) return error.ExpectedFailure;
        if (mem.indexOf(u8, res.stderr, "zest.core.return_borrow") == null) {
            std.debug.print("[bad_nav_forged] expected zest.core.return_borrow, got:\n{s}\n", .{res.stderr});
            return error.UnexpectedError;
        }
    }

    // 3. Extern const NAV must be rejected with zest.core.return_borrow.
    {
        const src = try Dir.path.join(arena, &.{ dir, "bad_extern_nav.zest" });
        try Dir.cwd().writeFile(io, .{
            .sub_path = src,
            .data =
            \\const std = @import("std");
            \\const h = @import("forged_const_helper.zig");
            \\fn bad() *const h.Packet {
            \\    return &h.EXT_PKT;
            \\}
            \\pub fn main() void {
            \\    std.mem.doNotOptimizeAway(bad());
            \\}
            \\
            ,
        });
        const res = try std.process.run(arena, io, .{
            .argv = &.{ compiler, "check", "--zig-lib-dir", lib_dir, "--global-cache-dir", global_cache, src },
            .cwd = .{ .path = dir },
        });
        if (res.term == .exited and res.term.exited == 0) return error.ExpectedFailure;
        if (mem.indexOf(u8, res.stderr, "zest.core.return_borrow") == null) {
            std.debug.print("[bad_extern_nav] expected zest.core.return_borrow, got:\n{s}\n", .{res.stderr});
            return error.UnexpectedError;
        }
    }

    // 4. Forged zero-length sentinel-terminated slice ([:0]const u8) still has a
    // dereferenceable sentinel byte at slice[0] and must be rejected with zest.core.return_borrow.
    {
        const src = try Dir.path.join(arena, &.{ dir, "bad_forged_sentinel_slice.zest" });
        try Dir.cwd().writeFile(io, .{
            .sub_path = src,
            .data =
            \\const std = @import("std");
            \\const h = @import("forged_const_helper.zig");
            \\fn bad() [:0]const u8 {
            \\    return h.FORGED_SENTINEL_SLICE;
            \\}
            \\pub fn main() void {
            \\    std.mem.doNotOptimizeAway(bad().len);
            \\}
            \\
            ,
        });
        const res = try std.process.run(arena, io, .{
            .argv = &.{ compiler, "check", "--zig-lib-dir", lib_dir, "--global-cache-dir", global_cache, src },
            .cwd = .{ .path = dir },
        });
        if (res.term == .exited and res.term.exited == 0) return error.ExpectedFailure;
        if (mem.indexOf(u8, res.stderr, "zest.core.return_borrow") == null) {
            std.debug.print("[bad_forged_sentinel_slice] expected zest.core.return_borrow, got:\n{s}\n", .{res.stderr});
            return error.UnexpectedError;
        }
    }

    // 5. Positive control: const NAV with valid static string slice and empty sentinel literal compile cleanly.
    {
        const src = try Dir.path.join(arena, &.{ dir, "good_nav_static.zest" });
        try Dir.cwd().writeFile(io, .{
            .sub_path = src,
            .data =
            \\const std = @import("std");
            \\const h = @import("forged_const_helper.zig");
            \\fn good() *const h.Packet {
            \\    return &h.GOOD_NAV;
            \\}
            \\fn goodEmptySentinel() [:0]const u8 {
            \\    return "";
            \\}
            \\fn goodEmptySentinelNav() [:0]const u8 {
            \\    return h.GOOD_EMPTY_SENTINEL;
            \\}
            \\pub fn main() void {
            \\    std.mem.doNotOptimizeAway(good());
            \\    std.mem.doNotOptimizeAway(goodEmptySentinel().len);
            \\    std.mem.doNotOptimizeAway(goodEmptySentinelNav().len);
            \\}
            \\
            ,
        });
        const res = try std.process.run(arena, io, .{
            .argv = &.{ compiler, "check", "--zig-lib-dir", lib_dir, "--global-cache-dir", global_cache, src },
            .cwd = .{ .path = dir },
        });
        if (res.term != .exited or res.term.exited != 0) {
            std.debug.print("[good_nav_static] expected pass, got:\n{s}\n", .{res.stderr});
            return error.BuildFailed;
        }
    }
}

/// Verifies that `zest build` defaults its install prefix to `zest-out/` (never creating
/// `zig-out/`), reports `default: zest-out` in `zest build --help`, and honors `-p <path>`.
fn infraBuildDefaultPrefixZestOut(_: mem.Allocator, arena: mem.Allocator, io: Io, compiler: []const u8, lib_dir: []const u8, global_cache: []const u8, dir: []const u8) !void {
    const proj_dir = try Dir.path.join(arena, &.{ dir, "proj" });
    try Dir.cwd().createDirPath(io, proj_dir);

    var env_map = std.process.Environ.Map.init(arena);
    try env_map.put("ZIG_LIB_DIR", lib_dir);
    try env_map.put("ZIG_GLOBAL_CACHE_DIR", global_cache);

    // 1. Scaffold a Core .zest starter project via `zest init --zest`.
    const init_res = try std.process.run(arena, io, .{
        .argv = &.{ compiler, "init", "--zest" },
        .cwd = .{ .path = proj_dir },
        .environ_map = &env_map,
    });
    if (init_res.term != .exited or init_res.term.exited != 0) {
        std.debug.print("[init --zest] failed:\n{s}\n", .{init_res.stderr});
        return error.InitFailed;
    }

    // 2. `zest build --help` must advertise `default: zest-out` (not `default: zig-out`).
    const help_res = try std.process.run(arena, io, .{
        .argv = &.{ compiler, "build", "--help" },
        .cwd = .{ .path = proj_dir },
        .environ_map = &env_map,
    });
    if (help_res.term != .exited or help_res.term.exited != 0) {
        std.debug.print("[build --help] failed:\n{s}\n", .{help_res.stderr});
        return error.BuildHelpFailed;
    }
    if (mem.indexOf(u8, help_res.stdout, "default: zest-out") == null) {
        std.debug.print("[build --help] missing 'default: zest-out', got:\n{s}\n", .{help_res.stdout});
        return error.MissingZestOutDefault;
    }
    if (mem.indexOf(u8, help_res.stdout, "default: zig-out") != null) {
        std.debug.print("[build --help] unexpected 'default: zig-out' in:\n{s}\n", .{help_res.stdout});
        return error.LegacyZigOutDefault;
    }

    // 3. `zest build` without `-p` must install into `zest-out/bin/` and NOT create `zig-out/`.
    const build_res = try std.process.run(arena, io, .{
        .argv = &.{ compiler, "build", "-j2" },
        .cwd = .{ .path = proj_dir },
        .environ_map = &env_map,
    });
    if (build_res.term != .exited or build_res.term.exited != 0) {
        std.debug.print("[build] failed:\n{s}\n", .{build_res.stderr});
        return error.BuildFailed;
    }

    const exe_name = if (@import("builtin").os.tag == .windows) "proj.exe" else "proj";
    const expected_bin = try Dir.path.join(arena, &.{ proj_dir, "zest-out", "bin", exe_name });
    Dir.cwd().access(io, expected_bin, .{}) catch {
        std.debug.print("[build] expected installed binary at {s}\n", .{expected_bin});
        return error.MissingZestOutArtifact;
    };

    const legacy_out = try Dir.path.join(arena, &.{ proj_dir, "zig-out" });
    if (Dir.cwd().access(io, legacy_out, .{})) |_| {
        std.debug.print("[build] unexpected legacy directory created at {s}\n", .{legacy_out});
        return error.UnexpectedZigOutDir;
    } else |_| {}

    // 4. Explicit `-p custom-out` must still override the install prefix.
    const custom_res = try std.process.run(arena, io, .{
        .argv = &.{ compiler, "build", "-j2", "-p", "custom-out" },
        .cwd = .{ .path = proj_dir },
        .environ_map = &env_map,
    });
    if (custom_res.term != .exited or custom_res.term.exited != 0) {
        std.debug.print("[build -p custom-out] failed:\n{s}\n", .{custom_res.stderr});
        return error.CustomPrefixBuildFailed;
    }
    const custom_bin = try Dir.path.join(arena, &.{ proj_dir, "custom-out", "bin", exe_name });
    Dir.cwd().access(io, custom_bin, .{}) catch {
        std.debug.print("[build -p custom-out] expected binary at {s}\n", .{custom_bin});
        return error.MissingCustomPrefixArtifact;
    };
}

/// Regression test for Windows non-LLVM COFF builds (`-Dtarget=x86_64-windows`) where
/// `std.Build.Step.Compile.producesPdbFile()` returns `true` for default `use_llvm = null`,
/// while `src/Compilation/Config.zig` resolves `use_llvm = false` and `src/link/Coff.zig`
/// emits no `.pdb`. `InstallArtifact` must skip the absent `.pdb` instead of failing with
/// `FileNotFound`, install `zest-out/bin/<name>.exe`, never create `zig-out/`, and keep
/// incremental rebuilds succeeding cleanly.
fn infraBuildWindowsCoffNoPdbCrash(_: mem.Allocator, arena: mem.Allocator, io: Io, compiler: []const u8, lib_dir: []const u8, global_cache: []const u8, dir: []const u8) !void {
    const proj_dir = try Dir.path.join(arena, &.{ dir, "win_proj" });
    try Dir.cwd().createDirPath(io, proj_dir);

    var env_map = std.process.Environ.Map.init(arena);
    try env_map.put("ZIG_LIB_DIR", lib_dir);
    try env_map.put("ZIG_GLOBAL_CACHE_DIR", global_cache);

    // 1. Scaffold a Core .zest starter project (its build.zig leaves `use_llvm == null`).
    const init_res = try std.process.run(arena, io, .{
        .argv = &.{ compiler, "init", "--zest" },
        .cwd = .{ .path = proj_dir },
        .environ_map = &env_map,
    });
    if (init_res.term != .exited or init_res.term.exited != 0) {
        std.debug.print("[win coff init --zest] failed:\n{s}\n", .{init_res.stderr});
        return error.InitFailed;
    }

    // 2. First cross-build for x86_64-windows must not crash trying to install a non-existent `.pdb`.
    const build1_res = try std.process.run(arena, io, .{
        .argv = &.{ compiler, "build", "-j4", "-Dtarget=x86_64-windows" },
        .cwd = .{ .path = proj_dir },
        .environ_map = &env_map,
    });
    if (build1_res.term != .exited or build1_res.term.exited != 0) {
        std.debug.print("[win coff build #1] failed:\n{s}\n", .{build1_res.stderr});
        return error.WindowsBuildFailed;
    }

    const expected_exe = try Dir.path.join(arena, &.{ proj_dir, "zest-out", "bin", "win_proj.exe" });
    Dir.cwd().access(io, expected_exe, .{}) catch {
        std.debug.print("[win coff build #1] expected installed exe at {s}\n", .{expected_exe});
        return error.MissingWindowsExe;
    };

    const legacy_out = try Dir.path.join(arena, &.{ proj_dir, "zig-out" });
    if (Dir.cwd().access(io, legacy_out, .{})) |_| {
        std.debug.print("[win coff build #1] unexpected legacy directory created at {s}\n", .{legacy_out});
        return error.UnexpectedZigOutDir;
    } else |_| {}

    // 3. Second (incremental/cached) build must also succeed cleanly.
    const build2_res = try std.process.run(arena, io, .{
        .argv = &.{ compiler, "build", "-j4", "-Dtarget=x86_64-windows" },
        .cwd = .{ .path = proj_dir },
        .environ_map = &env_map,
    });
    if (build2_res.term != .exited or build2_res.term.exited != 0) {
        std.debug.print("[win coff build #2] failed:\n{s}\n", .{build2_res.stderr});
        return error.WindowsIncrementalBuildFailed;
    }
    Dir.cwd().access(io, expected_exe, .{}) catch {
        std.debug.print("[win coff build #2] expected installed exe at {s}\n", .{expected_exe});
        return error.MissingWindowsExeAfterRebuild;
    };
}

/// Regression test for zero-sized `.nav` and `.uav` constant pointers in `ZestSSA`:
/// 1. Cross-compiles to `x86_64-windows` COFF (`-OReleaseSafe -fno-llvm` with `ZEST_SSA=1`),
///    where emitting `.sym_addr` relocations for zero-bit symbols crashes COFF or fails with
///    undefined symbol errors (matching the `zest init --zest` / `allFeaturesList` failure).
/// 2. Compiles and runs natively to verify aligned non-null `0xaa...` dangling pointers,
///    derived pointer offsets, optional non-null checks, and `Arch.allFeaturesList`.
fn infraZestSsaCoffZstConstPtrs(_: mem.Allocator, arena: mem.Allocator, io: Io, compiler: []const u8, lib_dir: []const u8, global_cache: []const u8, dir: []const u8) !void {
    const src = try Dir.path.join(arena, &.{ dir, "zst_ptrs.zig" });
    try Dir.cwd().writeFile(io, .{
        .sub_path = src,
        .data =
        \\const std = @import("std");
        \\
        \\const EmptyStruct = struct {};
        \\const empty_arr: [0]u64 = .{};
        \\const aligned_empty: [0]u8 align(64) = .{};
        \\const void_nav: void = {};
        \\const empty_struct: EmptyStruct = .{};
        \\const empty_z: [0:0]u8 = .{};
        \\
        \\noinline fn getEmptyArrNav() *const [0]u64 {
        \\    return &empty_arr;
        \\}
        \\
        \\noinline fn getAlignedEmptyNav() *align(64) const [0]u8 {
        \\    return &aligned_empty;
        \\}
        \\
        \\noinline fn getVoidNav() *const void {
        \\    return &void_nav;
        \\}
        \\
        \\noinline fn getEmptyStructNav() *const EmptyStruct {
        \\    return &empty_struct;
        \\}
        \\
        \\noinline fn getEmptyUavPtr() *const [0]u64 {
        \\    return &[0]u64{};
        \\}
        \\
        \\noinline fn getEmptyUavSlice() []const u64 {
        \\    return &.{};
        \\}
        \\
        \\noinline fn getOffsetZstPtr() [*]const u64 {
        \\    const base: [*]const u64 = &empty_arr;
        \\    return base + 3;
        \\}
        \\
        \\noinline fn getOptZstNav() ?*const [0]u64 {
        \\    return &empty_arr;
        \\}
        \\
        \\noinline fn getEmptySentinelNav() *const [0:0]u8 {
        \\    return &empty_z;
        \\}
        \\
        \\noinline fn getArchFeatures(arch: std.Target.Cpu.Arch) []const std.Target.Cpu.Feature {
        \\    return arch.allFeaturesList();
        \\}
        \\
        \\pub fn main() void {
        \\    const p_nav = getEmptyArrNav();
        \\    if (@intFromPtr(p_nav) == 0 or (@intFromPtr(p_nav) % 8) != 0) @panic("bad empty_arr nav ptr");
        \\
        \\    const p_aligned = getAlignedEmptyNav();
        \\    if (@intFromPtr(p_aligned) == 0 or (@intFromPtr(p_aligned) % 64) != 0) @panic("bad aligned_empty nav ptr");
        \\
        \\    const p_void = getVoidNav();
        \\    if (@intFromPtr(p_void) == 0) @panic("bad void nav ptr");
        \\
        \\    const p_struct = getEmptyStructNav();
        \\    if (@intFromPtr(p_struct) == 0) @panic("bad empty_struct nav ptr");
        \\
        \\    const p_uav = getEmptyUavPtr();
        \\    if (@intFromPtr(p_uav) == 0 or (@intFromPtr(p_uav) % 8) != 0) @panic("bad empty uav ptr");
        \\
        \\    const s_uav = getEmptyUavSlice();
        \\    if (s_uav.len != 0 or @intFromPtr(s_uav.ptr) == 0 or (@intFromPtr(s_uav.ptr) % 8) != 0) @panic("bad empty uav slice");
        \\
        \\    const p_off = getOffsetZstPtr();
        \\    if (@intFromPtr(p_off) -% @intFromPtr(p_nav) != 24) @panic("bad offset zst ptr");
        \\
        \\    if (getOptZstNav() == null) @panic("opt zst nav must be non-null");
        \\
        \\    // Sentinel-only `[0:0]u8` occupies 1 runtime byte and must still emit a real `.sym_addr`.
        \\    if (getEmptySentinelNav()[0] != 0) @panic("bad sentinel-only nav");
        \\
        \\    // Exercise all architectures (including zero-feature arches like `lanai`, `xcore`, and `generic`-family).
        \\    var total: usize = 0;
        \\    for (std.meta.tags(std.Target.Cpu.Arch)) |a| {
        \\        const feats = getArchFeatures(a);
        \\        if (@intFromPtr(feats.ptr) == 0) @panic("null features ptr");
        \\        total += feats.len;
        \\    }
        \\    if (total == 0) @panic("expected features");
        \\}
        \\
        ,
    });

    var env_map = std.process.Environ.Map.init(arena);
    try env_map.put("ZIG_LIB_DIR", lib_dir);
    try env_map.put("ZIG_GLOBAL_CACHE_DIR", global_cache);
    try env_map.put("ZEST_SSA", "1");
    try env_map.put("ZEST_SSA_NO_CACHE", "1");
    try env_map.put("ZEST_SSA_STATS", "1");

    const expected_compiled_fqns = [_][]const u8{
        "zst_ptrs.getEmptyArrNav",
        "zst_ptrs.getAlignedEmptyNav",
        "zst_ptrs.getVoidNav",
        "zst_ptrs.getEmptyStructNav",
        "zst_ptrs.getEmptyUavPtr",
        "zst_ptrs.getEmptyUavSlice",
        "zst_ptrs.getOffsetZstPtr",
        "zst_ptrs.getOptZstNav",
        "zst_ptrs.getEmptySentinelNav",
        "Target.Cpu.Arch.allFeaturesList",
    };

    // 1. Cross-compile for x86_64-windows COFF in ReleaseSafe with ZestSSA.
    const win_res = try std.process.run(arena, io, .{
        .argv = &.{
            compiler,      "build-exe",
            "-target",     "x86_64-windows",
            "-OReleaseSafe",
            "-fno-llvm",
            "-fno-emit-implib",
            "--zig-lib-dir", lib_dir,
            "--global-cache-dir", global_cache,
            "-femit-bin=zst_ptrs_win.exe",
            "zst_ptrs.zig",
        },
        .cwd = .{ .path = dir },
        .environ_map = &env_map,
    });
    if (win_res.term != .exited or win_res.term.exited != 0) {
        std.debug.print("[zst_ptrs x86_64-windows] build failed (term={any}):\n{s}\n", .{ win_res.term, win_res.stderr });
        return error.CoffCrossBuildFailed;
    }
    for (expected_compiled_fqns) |fqn| {
        const needle = try std.fmt.allocPrint(arena, "ZEST_SSA compiled: {s} ", .{fqn});
        if (mem.indexOf(u8, win_res.stderr, needle) == null) {
            std.debug.print("[zst_ptrs x86_64-windows] ZestSSA fell back or skipped '{s}'; stderr:\n{s}\n", .{ fqn, win_res.stderr });
            return error.ZestSsaUnexpectedFallback;
        }
    }

    // 2. Compile and run natively in ReleaseSafe with ZestSSA to validate runtime invariants.
    const builtin = @import("builtin");
    const native_exe = if (builtin.os.tag == .windows) "zst_ptrs_native.exe" else "zst_ptrs_native";
    const native_bin = try Dir.path.join(arena, &.{ dir, native_exe });
    const emit_native = try std.fmt.allocPrint(arena, "-femit-bin={s}", .{native_exe});
    var native_argv: std.ArrayList([]const u8) = .empty;
    try native_argv.appendSlice(arena, &.{
        compiler,        "build-exe",
        "-OReleaseSafe", "-fno-llvm",
    });
    if (builtin.os.tag == .windows) {
        try native_argv.append(arena, "-fno-emit-implib");
    }
    try native_argv.appendSlice(arena, &.{
        "--zig-lib-dir",      lib_dir,
        "--global-cache-dir", global_cache,
        emit_native,          "zst_ptrs.zig",
    });
    const native_res = try std.process.run(arena, io, .{
        .argv = native_argv.items,
        .cwd = .{ .path = dir },
        .environ_map = &env_map,
    });
    if (native_res.term != .exited or native_res.term.exited != 0) {
        std.debug.print("[zst_ptrs native] build failed (term={any}):\n{s}\n", .{ native_res.term, native_res.stderr });
        return error.NativeBuildFailed;
    }
    const native_prefix: ?[]const u8 = switch (builtin.cpu.arch) {
        .x86_64 => "ZEST_SSA compiled: ",
        .aarch64 => "ZEST_SSA compiled (aarch64): ",
        else => null,
    };
    if (native_prefix) |prefix| {
        for (expected_compiled_fqns) |fqn| {
            const needle = try std.fmt.allocPrint(arena, "{s}{s} ", .{ prefix, fqn });
            if (mem.indexOf(u8, native_res.stderr, needle) == null) {
                std.debug.print("[zst_ptrs native] ZestSSA fell back or skipped '{s}'; stderr:\n{s}\n", .{ fqn, native_res.stderr });
                return error.ZestSsaUnexpectedFallback;
            }
        }
    }
    const run_res = try std.process.run(arena, io, .{
        .argv = &.{native_bin},
        .cwd = .{ .path = dir },
        .environ_map = &env_map,
    });
    if (run_res.term != .exited or run_res.term.exited != 0) {
        std.debug.print("[zst_ptrs native] run failed (term={any}):\n{s}\n", .{ run_res.term, run_res.stderr });
        return error.NativeRunFailed;
    }
}

/// Regression test for `zest-lv3`: Mach-O aarch64 range-extension thunks for
/// `__TEXT_ZIG,__text_zig`.
///
/// Three 32 MiB-aligned functions push at least one caller past `0x108000000`,
/// overflowing ARM64's signed `i28` (+/-128 MiB) branch displacement when calling
/// `_exit` in `__TEXT,__stubs` (~`0x100001748`). Before the fix, `createThunks`
/// skipped `__TEXT_ZIG` completely, causing `getThunk` / `Thunk.getTargetAddress`
/// to panic during `ZigObject.resolveRelocs`.
fn infraMachoAarch64ZigTextThunks(_: mem.Allocator, arena: mem.Allocator, io: Io, compiler: []const u8, lib_dir: []const u8, global_cache: []const u8, dir: []const u8) !void {
    const far_src = try Dir.path.join(arena, &.{ dir, "far_branch.zig" });
    try Dir.cwd().writeFile(io, .{
        .sub_path = far_src,
        .data =
        \\extern "c" fn _exit(status: c_int) noreturn;
        \\
        \\export fn pad1() align(32 * 1024 * 1024) void {
        \\    _exit(1);
        \\}
        \\export fn pad2() align(32 * 1024 * 1024) void {
        \\    _exit(2);
        \\}
        \\export fn pad3() align(32 * 1024 * 1024) void {
        \\    _exit(3);
        \\}
        \\
        \\pub fn main() void {
        \\    pad1();
        \\    pad2();
        \\    pad3();
        \\}
        \\
        ,
    });

    const far_bin = try Dir.path.join(arena, &.{ dir, "far_branch_macos" });
    const far_res = try std.process.run(arena, io, .{
        .argv = &.{
            compiler,             "build-exe",
            "-target",            "aarch64-macos",
            "-OReleaseSafe",      "-fno-llvm",
            "-lc",                "--zig-lib-dir",
            lib_dir,              "--global-cache-dir",
            global_cache,         "-femit-bin=far_branch_macos",
            "far_branch.zig",
        },
        .cwd = .{ .path = dir },
    });
    if (far_res.term != .exited or far_res.term.exited != 0) {
        std.debug.print("[macho_aarch64_zig_text_thunks far] build failed (term={any}):\n{s}\n", .{ far_res.term, far_res.stderr });
        return error.MachoFarBranchBuildFailed;
    }

    // Verify valid 64-bit Mach-O header magic (MH_MAGIC_64 = 0xfeedfacf LE).
    {
        const f = try Dir.cwd().openFile(io, far_bin, .{});
        defer f.close(io);
        var hdr: [4]u8 = undefined;
        const n = try f.readPositionalAll(io, &hdr, 0);
        if (n < 4 or !mem.eql(u8, &hdr, &.{ 0xcf, 0xfa, 0xed, 0xfe })) {
            return error.InvalidMachoHeader;
        }
    }
    // Remove the ~100 MiB sparse binary immediately to keep temp disk usage tiny.
    Dir.cwd().deleteFile(io, far_bin) catch {};

    // Also verify a normal small aarch64-macos binary still links cleanly.
    const small_src = try Dir.path.join(arena, &.{ dir, "small_macos.zig" });
    try Dir.cwd().writeFile(io, .{
        .sub_path = small_src,
        .data =
        \\extern "c" fn _exit(status: c_int) noreturn;
        \\pub fn main() void {
        \\    _exit(0);
        \\}
        \\
        ,
    });
    const small_res = try std.process.run(arena, io, .{
        .argv = &.{
            compiler,             "build-exe",
            "-target",            "aarch64-macos",
            "-OReleaseSafe",      "-fno-llvm",
            "-lc",                "--zig-lib-dir",
            lib_dir,              "--global-cache-dir",
            global_cache,         "-femit-bin=small_macos",
            "small_macos.zig",
        },
        .cwd = .{ .path = dir },
    });
    if (small_res.term != .exited or small_res.term.exited != 0) {
        std.debug.print("[macho_aarch64_zig_text_thunks small] build failed (term={any}):\n{s}\n", .{ small_res.term, small_res.stderr });
        return error.MachoSmallBuildFailed;
    }
}

/// Regression test for `zest-f5p`: Mach-O `ZigObject.updateNavCode` must honor
/// `nav_ty.abiAlignment(zcu)` for data globals without an explicit `align(...)`
/// on the `var` declaration (e.g. `std.heap.SafeAllocator` has `align(128)` on
/// AArch64). Before the fix, `updateNavCode` applied `defaultFunctionAlignment`
/// (4 bytes on AArch64), placing over-aligned globals at unaligned addresses in
/// `__DATA_ZIG` and triggering runtime `incorrectAlignment` panics.
fn infraMachoAarch64GlobalAbiAlignment(_: mem.Allocator, arena: mem.Allocator, io: Io, compiler: []const u8, lib_dir: []const u8, global_cache: []const u8, dir: []const u8) !void {
    const src_path = try Dir.path.join(arena, &.{ dir, "global_align.zig" });
    try Dir.cwd().writeFile(io, .{
        .sub_path = src_path,
        .data =
        \\extern "c" fn _exit(status: c_int) noreturn;
        \\
        \\const OverAligned = struct {
        \\    x: u64 align(128) = 1,
        \\};
        \\
        \\var pad: u32 = 0x12345678;
        \\var over: OverAligned = .{};
        \\var over2: OverAligned = .{};
        \\
        \\pub fn main() void {
        \\    const sum = @as(u64, pad) +% over.x +% over2.x;
        \\    _exit(@intCast(sum & 0x7f));
        \\}
        \\
        ,
    });

    const bin_path = try Dir.path.join(arena, &.{ dir, "global_align_macos" });
    const res = try std.process.run(arena, io, .{
        .argv = &.{
            compiler,             "build-exe",
            "-target",            "aarch64-macos",
            "-OReleaseSafe",      "-fno-llvm",
            "-lc",                "--zig-lib-dir",
            lib_dir,              "--global-cache-dir",
            global_cache,         "-femit-bin=global_align_macos",
            "global_align.zig",
        },
        .cwd = .{ .path = dir },
    });
    if (res.term != .exited or res.term.exited != 0) {
        std.debug.print("[macho_aarch64_global_abi_alignment] build failed (term={any}):\n{s}\n", .{ res.term, res.stderr });
        return error.MachoGlobalAlignBuildFailed;
    }

    // Parse Mach-O 64-bit header and LC_SYMTAB directly to verify symbol vaddrs.
    const macho = std.macho;
    const bytes = try Dir.cwd().readFileAlloc(io, bin_path, arena, .unlimited);
    if (bytes.len < @sizeOf(macho.mach_header_64)) return error.InvalidMachoHeader;
    const hdr = mem.bytesToValue(macho.mach_header_64, bytes[0..@sizeOf(macho.mach_header_64)]);
    if (hdr.magic != macho.MH_MAGIC_64) return error.InvalidMachoHeader;

    var symtab_cmd: ?macho.symtab_command = null;
    var cmd_off: usize = @sizeOf(macho.mach_header_64);
    for (0..hdr.ncmds) |_| {
        if (cmd_off + @sizeOf(macho.load_command) > bytes.len) return error.InvalidMachoLoadCommands;
        const lc = mem.bytesToValue(macho.load_command, bytes[cmd_off..][0..@sizeOf(macho.load_command)]);
        if (lc.cmdsize < @sizeOf(macho.load_command) or cmd_off + lc.cmdsize > bytes.len) {
            return error.InvalidMachoLoadCommands;
        }
        if (lc.cmd == .SYMTAB) {
            if (lc.cmdsize < @sizeOf(macho.symtab_command)) return error.InvalidMachoLoadCommands;
            symtab_cmd = mem.bytesToValue(macho.symtab_command, bytes[cmd_off..][0..@sizeOf(macho.symtab_command)]);
            break;
        }
        cmd_off += lc.cmdsize;
    }

    const symtab = symtab_cmd orelse return error.MissingMachoSymtab;
    const sym_end = @as(usize, symtab.symoff) + @as(usize, symtab.nsyms) * @sizeOf(macho.nlist_64);
    const str_end = @as(usize, symtab.stroff) + @as(usize, symtab.strsize);
    if (sym_end > bytes.len or str_end > bytes.len) return error.InvalidMachoSymtab;
    const strtab = bytes[symtab.stroff..str_end];

    var over_addr: ?u64 = null;
    var over2_addr: ?u64 = null;
    var sym_idx: usize = 0;
    while (sym_idx < symtab.nsyms) : (sym_idx += 1) {
        const off = @as(usize, symtab.symoff) + sym_idx * @sizeOf(macho.nlist_64);
        const nlist = mem.bytesToValue(macho.nlist_64, bytes[off..][0..@sizeOf(macho.nlist_64)]);
        if (nlist.n_type.bits.is_stab != 0 or nlist.n_type.bits.type != .sect) continue;
        if (nlist.n_strx >= strtab.len) continue;
        const name = mem.sliceTo(strtab[nlist.n_strx..], 0);
        if (mem.eql(u8, name, "_global_align.over")) {
            over_addr = nlist.n_value;
        } else if (mem.eql(u8, name, "_global_align.over2")) {
            over2_addr = nlist.n_value;
        }
    }

    const addr1 = over_addr orelse {
        std.debug.print("[macho_aarch64_global_abi_alignment] missing symbol _global_align.over\n", .{});
        return error.MissingOverSymbol;
    };
    const addr2 = over2_addr orelse {
        std.debug.print("[macho_aarch64_global_abi_alignment] missing symbol _global_align.over2\n", .{});
        return error.MissingOver2Symbol;
    };
    if (addr1 % 128 != 0 or addr2 % 128 != 0) {
        std.debug.print(
            "[macho_aarch64_global_abi_alignment] unaligned global(s): over=0x{x} (mod 128 = {d}), over2=0x{x} (mod 128 = {d})\n",
            .{ addr1, addr1 % 128, addr2, addr2 % 128 },
        );
        return error.GlobalNotAbiAligned;
    }
}

/// Regression test for `Coff.genUav` alignment upgrades on `x86_64-windows` (`-fno-llvm`).
///
/// When a comptime UAV is first lowered with a smaller alignment (e.g. `align(1)` or `align(8)`)
/// and a subsequent function references the same interned UAV with a stricter alignment
/// (`align(16)` or `align(64)`), `Coff.genUav` must realign the existing `.rdata` node and
/// `Coff.flushMoved` must patch all existing target relocations (including previously compiled
/// functions) to the new aligned RVA.
fn infraCoffX8664UavAlignmentUpgrade(
    gpa: mem.Allocator,
    arena: mem.Allocator,
    io: Io,
    compiler: []const u8,
    lib_dir: []const u8,
    global_cache: []const u8,
    work_root: []const u8,
) !void {
    _ = gpa;
    const dir = try Dir.path.join(arena, &.{ work_root, "coff_x86_64_uav_alignment_upgrade" });
    try Dir.cwd().createDirPath(io, dir);

    const src_path = try Dir.path.join(arena, &.{ dir, "uav_align.zig" });
    try Dir.cwd().writeFile(io, .{
        .sub_path = src_path,
        .data =
        \\// Export both low->high and high->low declaration orders so that regardless of
        \\// analysis order, at least one set of UAVs is first lowered with low alignment
        \\// and then upgraded to align(16) / align(64).
        \\export fn a_high_c1() *align(16) const [16]u8 {
        \\    const c1: [16]u8 align(16) = .{
        \\        0x88, 0x77, 0x66, 0x55, 0x44, 0x33, 0x22, 0x11,
        \\        0x01, 0xff, 0xee, 0xdd, 0xcc, 0xbb, 0xaa, 0x99,
        \\    };
        \\    return &c1;
        \\}
        \\export fn a_high_c2() *align(16) const [16]u8 {
        \\    const c2: [16]u8 align(16) = .{
        \\        0x88, 0x77, 0x66, 0x55, 0x44, 0x33, 0x22, 0x11,
        \\        0x02, 0xff, 0xee, 0xdd, 0xcc, 0xbb, 0xaa, 0x99,
        \\    };
        \\    return &c2;
        \\}
        \\export fn a_high_c3() *align(64) const [2]u64 {
        \\    const c3: [2]u64 align(64) = .{ 0x1122334455667788, 0x99aabbccddeeff03 };
        \\    return &c3;
        \\}
        \\export fn a_high_c4() *align(64) const [2]u64 {
        \\    const c4: [2]u64 align(64) = .{ 0x1122334455667788, 0x99aabbccddeeff04 };
        \\    return &c4;
        \\}
        \\export fn a_high_c5() *align(1024) const [2]u64 {
        \\    const c5: [2]u64 align(1024) = .{ 0x1122334455667788, 0x99aabbccddeeff05 };
        \\    return &c5;
        \\}
        \\
        \\export fn z_low_pad() usize {
        \\    const p1: u8 align(1) = 0x41;
        \\    const c1: [16]u8 align(1) = .{
        \\        0x88, 0x77, 0x66, 0x55, 0x44, 0x33, 0x22, 0x11,
        \\        0x01, 0xff, 0xee, 0xdd, 0xcc, 0xbb, 0xaa, 0x99,
        \\    };
        \\    const p2: u8 align(1) = 0x42;
        \\    const c2: [16]u8 align(1) = .{
        \\        0x88, 0x77, 0x66, 0x55, 0x44, 0x33, 0x22, 0x11,
        \\        0x02, 0xff, 0xee, 0xdd, 0xcc, 0xbb, 0xaa, 0x99,
        \\    };
        \\    const p3: u64 align(8) = 0x3333333333333333;
        \\    const c3: [2]u64 align(8) = .{ 0x1122334455667788, 0x99aabbccddeeff03 };
        \\    const p4: u64 align(8) = 0x4444444444444444;
        \\    const c4: [2]u64 align(8) = .{ 0x1122334455667788, 0x99aabbccddeeff04 };
        \\    const p5: u64 align(8) = 0x5555555555555555;
        \\    const c5: [2]u64 align(8) = .{ 0x1122334455667788, 0x99aabbccddeeff05 };
        \\    return @intFromPtr(&p1) ^ @intFromPtr(&c1) ^ @intFromPtr(&p2) ^ @intFromPtr(&c2) ^
        \\        @intFromPtr(&p3) ^ @intFromPtr(&c3) ^ @intFromPtr(&p4) ^ @intFromPtr(&c4) ^
        \\        @intFromPtr(&p5) ^ @intFromPtr(&c5);
        \\}
        \\export fn z_low_c1() *align(1) const [16]u8 {
        \\    const c1: [16]u8 align(1) = .{
        \\        0x88, 0x77, 0x66, 0x55, 0x44, 0x33, 0x22, 0x11,
        \\        0x01, 0xff, 0xee, 0xdd, 0xcc, 0xbb, 0xaa, 0x99,
        \\    };
        \\    return &c1;
        \\}
        \\export fn z_low_c4() *align(8) const [2]u64 {
        \\    const c4: [2]u64 align(8) = .{ 0x1122334455667788, 0x99aabbccddeeff04 };
        \\    return &c4;
        \\}
        \\export fn z_low_c5() *align(8) const [2]u64 {
        \\    const c5: [2]u64 align(8) = .{ 0x1122334455667788, 0x99aabbccddeeff05 };
        \\    return &c5;
        \\}
        \\
        \\pub fn main() void {}
        \\
        ,
    });

    const bin_path = try Dir.path.join(arena, &.{ dir, "uav_align.exe" });
    const res = try std.process.run(arena, io, .{
        .argv = &.{
            compiler,             "build-exe",
            "-target",            "x86_64-windows",
            "-OReleaseSafe",      "-fno-llvm",
            "-fno-emit-implib",   "--zig-lib-dir",
            lib_dir,              "--global-cache-dir",
            global_cache,         "-femit-bin=uav_align.exe",
            "uav_align.zig",
        },
        .cwd = .{ .path = dir },
    });
    if (res.term != .exited or res.term.exited != 0) {
        std.debug.print("[coff_x86_64_uav_alignment_upgrade] build failed (term={any}):\n{s}\n", .{ res.term, res.stderr });
        return error.CoffUavAlignBuildFailed;
    }

    const bytes = try Dir.cwd().readFileAlloc(io, bin_path, arena, .unlimited);
    if (bytes.len < 0x40) return error.InvalidPeHeader;
    if (!mem.eql(u8, bytes[0..2], "MZ")) return error.InvalidPeHeader;
    const pe_off: usize = mem.readInt(u32, bytes[0x3c..0x40], .little);
    if (pe_off + 4 + @sizeOf(std.coff.Header) > bytes.len) return error.InvalidPeHeader;
    if (!mem.eql(u8, bytes[pe_off..][0..4], "PE\x00\x00")) return error.InvalidPeHeader;

    const coff_hdr = mem.bytesToValue(std.coff.Header, bytes[pe_off + 4 ..][0..@sizeOf(std.coff.Header)]);
    const opt_off = pe_off + 4 + @sizeOf(std.coff.Header);
    if (coff_hdr.size_of_optional_header < 116) return error.InvalidPeOptionalHeader;
    if (opt_off + coff_hdr.size_of_optional_header > bytes.len) return error.InvalidPeHeader;
    const magic = mem.readInt(u16, bytes[opt_off..][0..2], .little);
    if (magic != 0x20b) return error.InvalidPeOptionalHeader; // PE32+

    // Export directory RVA is data directory 0 at opt_off + 112 in PE32+.
    const export_dir_rva = mem.readInt(u32, bytes[opt_off + 112 ..][0..4], .little);

    const sec_table_off = opt_off + coff_hdr.size_of_optional_header;
    const sec_size = @sizeOf(std.coff.SectionHeader);
    if (sec_table_off + @as(usize, coff_hdr.number_of_sections) * sec_size > bytes.len) {
        return error.InvalidPeSectionTable;
    }

    const SectionSlice = struct {
        vaddr: u32,
        vsize: u32,
        data: []const u8,
    };
    const sections = try arena.alloc(SectionSlice, coff_hdr.number_of_sections);
    var rdata_sec: ?SectionSlice = null;
    for (0..coff_hdr.number_of_sections) |i| {
        const sh = mem.bytesToValue(std.coff.SectionHeader, bytes[sec_table_off + i * sec_size ..][0..sec_size]);
        const raw_end = @as(usize, sh.pointer_to_raw_data) + @as(usize, sh.size_of_raw_data);
        if (raw_end > bytes.len) return error.InvalidPeSectionBounds;
        sections[i] = .{
            .vaddr = sh.virtual_address,
            .vsize = sh.virtual_size,
            .data = bytes[sh.pointer_to_raw_data..raw_end],
        };
        const sec_name = mem.sliceTo(&sh.name, 0);
        if (mem.eql(u8, sec_name, ".rdata")) {
            rdata_sec = sections[i];
        }
    }

    const rdata = rdata_sec orelse return error.MissingRdataSection;

    const rvaToSlice = struct {
        fn call(secs: []const SectionSlice, rva: u32) ?[]const u8 {
            for (secs) |s| {
                if (rva >= s.vaddr and rva < s.vaddr + s.data.len) {
                    return s.data[rva - s.vaddr ..];
                }
            }
            return null;
        }
    }.call;

    const ExpectedUav = struct {
        name: []const u8,
        pattern: [16]u8,
        req_align: u32,
    };
    const expected_uavs = [_]ExpectedUav{
        .{
            .name = "c1",
            .pattern = .{ 0x88, 0x77, 0x66, 0x55, 0x44, 0x33, 0x22, 0x11, 0x01, 0xff, 0xee, 0xdd, 0xcc, 0xbb, 0xaa, 0x99 },
            .req_align = 16,
        },
        .{
            .name = "c2",
            .pattern = .{ 0x88, 0x77, 0x66, 0x55, 0x44, 0x33, 0x22, 0x11, 0x02, 0xff, 0xee, 0xdd, 0xcc, 0xbb, 0xaa, 0x99 },
            .req_align = 16,
        },
        .{
            .name = "c3",
            .pattern = .{ 0x88, 0x77, 0x66, 0x55, 0x44, 0x33, 0x22, 0x11, 0x03, 0xff, 0xee, 0xdd, 0xcc, 0xbb, 0xaa, 0x99 },
            .req_align = 64,
        },
        .{
            .name = "c4",
            .pattern = .{ 0x88, 0x77, 0x66, 0x55, 0x44, 0x33, 0x22, 0x11, 0x04, 0xff, 0xee, 0xdd, 0xcc, 0xbb, 0xaa, 0x99 },
            .req_align = 64,
        },
        .{
            .name = "c5",
            .pattern = .{ 0x88, 0x77, 0x66, 0x55, 0x44, 0x33, 0x22, 0x11, 0x05, 0xff, 0xee, 0xdd, 0xcc, 0xbb, 0xaa, 0x99 },
            .req_align = 1024,
        },
    };

    var uav_rvas: [expected_uavs.len]u32 = undefined;
    for (expected_uavs, 0..) |uav, idx| {
        const first = mem.indexOf(u8, rdata.data, &uav.pattern) orelse {
            std.debug.print("[coff_x86_64_uav_alignment_upgrade] missing UAV {s} in .rdata\n", .{uav.name});
            return error.MissingUavInRdata;
        };
        if (mem.indexOfPos(u8, rdata.data, first + 1, &uav.pattern) != null) {
            std.debug.print("[coff_x86_64_uav_alignment_upgrade] duplicate UAV {s} in .rdata\n", .{uav.name});
            return error.DuplicateUavInRdata;
        }
        const rva = rdata.vaddr + @as(u32, @intCast(first));
        if (rva % uav.req_align != 0) {
            std.debug.print(
                "[coff_x86_64_uav_alignment_upgrade] UAV {s} misaligned: rva=0x{x} (mod {d} = {d})\n",
                .{ uav.name, rva, uav.req_align, rva % uav.req_align },
            );
            return error.UavNotRealigned;
        }
        uav_rvas[idx] = rva;
    }

    // Parse PE export table to verify that both previously-compiled low-alignment functions
    // and high-alignment functions were patched by `flushMoved` to point to the same aligned RVA.
    const exp_slice = rvaToSlice(sections, export_dir_rva) orelse return error.MissingPeExportDir;
    if (exp_slice.len < @sizeOf(std.coff.ExportDirectoryTable)) return error.InvalidPeExportDir;
    const exp_dir = mem.bytesToValue(std.coff.ExportDirectoryTable, exp_slice[0..@sizeOf(std.coff.ExportDirectoryTable)]);
    const eat_slice = rvaToSlice(sections, exp_dir.export_address_table_rva) orelse return error.InvalidPeExportDir;
    const npt_slice = rvaToSlice(sections, exp_dir.name_pointer_table_rva) orelse return error.InvalidPeExportDir;
    const ord_slice = rvaToSlice(sections, exp_dir.ordinal_table_rva) orelse return error.InvalidPeExportDir;

    const findExportRva = struct {
        fn call(
            secs: []const SectionSlice,
            num_names: u32,
            eat: []const u8,
            npt: []const u8,
            ord: []const u8,
            target_name: []const u8,
        ) ?u32 {
            for (0..num_names) |i| {
                if (i * 4 + 4 > npt.len or i * 2 + 2 > ord.len) return null;
                const name_rva = mem.readInt(u32, npt[i * 4 ..][0..4], .little);
                const name_bytes = rvaToSlice(secs, name_rva) orelse continue;
                const name = mem.sliceTo(name_bytes, 0);
                if (mem.eql(u8, name, target_name)) {
                    const ordinal = mem.readInt(u16, ord[i * 2 ..][0..2], .little);
                    const eat_off = @as(usize, ordinal) * 4;
                    if (eat_off + 4 > eat.len) return null;
                    return mem.readInt(u32, eat[eat_off..][0..4], .little);
                }
            }
            return null;
        }
    }.call;

    // Each getter emits `48 8d 05 <disp32>` (`lea disp32(%rip), %rax`) followed by `c3` (`ret`).
    const decodeLeaRaxTarget = struct {
        fn call(secs: []const SectionSlice, fn_rva: u32) !u32 {
            const code = rvaToSlice(secs, fn_rva) orelse return error.InvalidExportFunctionRva;
            if (code.len < 7 or code[0] != 0x48 or code[1] != 0x8d or code[2] != 0x05) {
                return error.UnexpectedGetterPrologue;
            }
            const disp = mem.readInt(i32, code[3..7], .little);
            const target: i64 = @as(i64, fn_rva) + 7 + @as(i64, disp);
            if (target < 0 or target > std.math.maxInt(u32)) return error.InvalidLeaTarget;
            return @intCast(target);
        }
    }.call;

    const pairs = [_]struct { low: []const u8, high: []const u8, uav_idx: usize }{
        .{ .low = "z_low_c1", .high = "a_high_c1", .uav_idx = 0 },
        .{ .low = "z_low_c4", .high = "a_high_c4", .uav_idx = 3 },
        .{ .low = "z_low_c5", .high = "a_high_c5", .uav_idx = 4 },
    };
    for (pairs) |pair| {
        const low_fn_rva = findExportRva(sections, exp_dir.number_of_names, eat_slice, npt_slice, ord_slice, pair.low) orelse return error.MissingExportSymbol;
        const high_fn_rva = findExportRva(sections, exp_dir.number_of_names, eat_slice, npt_slice, ord_slice, pair.high) orelse return error.MissingExportSymbol;
        const low_target = try decodeLeaRaxTarget(sections, low_fn_rva);
        const high_target = try decodeLeaRaxTarget(sections, high_fn_rva);
        const expected_rva = uav_rvas[pair.uav_idx];
        if (low_target != expected_rva or high_target != expected_rva) {
            std.debug.print(
                "[coff_x86_64_uav_alignment_upgrade] relocation mismatch for {s}/{s}: low=0x{x}, high=0x{x}, expected=0x{x}\n",
                .{ pair.low, pair.high, low_target, high_target, expected_rva },
            );
            return error.StaleUavTargetRelocation;
        }
    }
}

/// Regression test for upstream COFF linker bug where PE32/PE32+ optional headers
/// hardcoded `size_of_stack_reserve = default_size_of_stack_reserve` (16 MiB) and
/// ignored `--stack` (`options.stack_size`), causing `STATUS_STACK_OVERFLOW` on
/// Windows when running binaries requiring larger stacks (e.g. self-hosted `zest.exe`).
fn infraCoffX8664StackSize(
    gpa: mem.Allocator,
    arena: mem.Allocator,
    io: Io,
    compiler: []const u8,
    lib_dir: []const u8,
    global_cache: []const u8,
    work_root: []const u8,
) !void {
    _ = gpa;
    const dir = try Dir.path.join(arena, &.{ work_root, "coff_x86_64_stack_size" });
    try Dir.cwd().createDirPath(io, dir);

    const src_path = try Dir.path.join(arena, &.{ dir, "stack_size.zig" });
    try Dir.cwd().writeFile(io, .{
        .sub_path = src_path,
        .data = "pub fn main() void {}\n",
    });

    const Case = struct {
        out_name: []const u8,
        stack_arg: ?[]const u8,
        expected_reserve: u64,
        expected_commit: u64,
    };
    const cases = [_]Case{
        .{
            .out_name = "stack_46m.exe",
            .stack_arg = "48234496",
            .expected_reserve = 48234496,
            .expected_commit = 0x1000,
        },
        .{
            .out_name = "stack_default.exe",
            .stack_arg = null,
            .expected_reserve = 0x1000000,
            .expected_commit = 0x1000,
        },
        .{
            .out_name = "stack_small.exe",
            .stack_arg = "2048",
            .expected_reserve = 2048,
            .expected_commit = 2048,
        },
    };

    const opt_hdr_size = @sizeOf(std.coff.OptionalHeader.@"PE32+");
    const reserve_off = @offsetOf(std.coff.OptionalHeader.@"PE32+", "size_of_stack_reserve");
    const commit_off = @offsetOf(std.coff.OptionalHeader.@"PE32+", "size_of_stack_commit");
    comptime {
        std.debug.assert(reserve_off == 72);
        std.debug.assert(commit_off == 80);
    }

    for (cases) |c| {
        const emit_flag = try std.fmt.allocPrint(arena, "-femit-bin={s}", .{c.out_name});
        var argv: std.ArrayList([]const u8) = .empty;
        try argv.appendSlice(arena, &.{
            compiler,             "build-exe",
            "-target",            "x86_64-windows",
            "-fno-llvm",          "--zig-lib-dir",
            lib_dir,              "--global-cache-dir",
            global_cache,         emit_flag,
        });
        if (c.stack_arg) |arg| {
            try argv.appendSlice(arena, &.{ "--stack", arg });
        }
        try argv.append(arena, "stack_size.zig");

        const res = try std.process.run(arena, io, .{
            .argv = argv.items,
            .cwd = .{ .path = dir },
        });
        if (res.term != .exited or res.term.exited != 0) {
            std.debug.print("[coff_x86_64_stack_size] build {s} failed (term={any}):\n{s}\n", .{ c.out_name, res.term, res.stderr });
            return error.CoffStackSizeBuildFailed;
        }

        const bin_path = try Dir.path.join(arena, &.{ dir, c.out_name });
        const bytes = try Dir.cwd().readFileAlloc(io, bin_path, arena, .unlimited);
        if (bytes.len < 0x40 or !mem.eql(u8, bytes[0..2], "MZ")) return error.InvalidPeHeader;
        const pe_off: usize = mem.readInt(u32, bytes[0x3c..0x40], .little);
        if (pe_off > bytes.len or bytes.len - pe_off < 4 + @sizeOf(std.coff.Header)) return error.InvalidPeHeader;
        if (!mem.eql(u8, bytes[pe_off..][0..4], "PE\x00\x00")) return error.InvalidPeHeader;

        const coff_hdr = mem.bytesToValue(std.coff.Header, bytes[pe_off + 4 ..][0..@sizeOf(std.coff.Header)]);
        const opt_off = pe_off + 4 + @sizeOf(std.coff.Header);
        if (coff_hdr.size_of_optional_header < opt_hdr_size) return error.InvalidPeOptionalHeader;
        if (opt_off > bytes.len or bytes.len - opt_off < opt_hdr_size) return error.InvalidPeHeader;

        const magic = mem.readInt(u16, bytes[opt_off..][0..2], .little);
        if (magic != 0x20b) return error.InvalidPeOptionalHeader;

        const actual_reserve = mem.readInt(u64, bytes[opt_off + reserve_off ..][0..8], .little);
        const actual_commit = mem.readInt(u64, bytes[opt_off + commit_off ..][0..8], .little);
        if (actual_reserve != c.expected_reserve or actual_commit != c.expected_commit) {
            std.debug.print(
                "[coff_x86_64_stack_size] {s}: reserve=0x{x} (expected 0x{x}), commit=0x{x} (expected 0x{x})\n",
                .{ c.out_name, actual_reserve, c.expected_reserve, actual_commit, c.expected_commit },
            );
            return error.CoffStackSizeMismatch;
        }
    }

    // PE32 (32-bit x86-windows) rejects `--stack` > maxInt(u32) cleanly before creating
    // the output file (without hitting `initHeaders`'s `defer assert` panic).
    {
        const overflow_name = "stack_pe32_overflow.exe";
        const overflow_path = try Dir.path.join(arena, &.{ dir, overflow_name });
        Dir.cwd().deleteFile(io, overflow_path) catch {};

        const res = try std.process.run(arena, io, .{
            .argv = &.{
                compiler,                                "build-exe",
                "-target",                               "x86-windows",
                "-fno-llvm",                             "--zig-lib-dir",
                lib_dir,                                 "--global-cache-dir",
                global_cache,                            "-femit-bin=" ++ overflow_name,
                "--stack",                               "4294967296",
                "stack_size.zig",
            },
            .cwd = .{ .path = dir },
        });
        if (res.term != .exited or res.term.exited == 0) {
            std.debug.print(
                "[coff_x86_64_stack_size] PE32 overflow expected clean non-zero exit, got term={any}:\n{s}\n",
                .{ res.term, res.stderr },
            );
            return error.CoffPe32OverflowBadExit;
        }
        if (mem.indexOf(u8, res.stderr, "reached unreachable code") != null or
            mem.indexOf(u8, res.stderr, "panic:") != null)
        {
            std.debug.print(
                "[coff_x86_64_stack_size] PE32 overflow panicked:\n{s}\n",
                .{res.stderr},
            );
            return error.CoffPe32OverflowPanicked;
        }
        if (mem.indexOf(u8, res.stderr, "StackSizeTooLarge") == null) {
            std.debug.print(
                "[coff_x86_64_stack_size] PE32 overflow missing StackSizeTooLarge diagnostic:\n{s}\n",
                .{res.stderr},
            );
            return error.CoffPe32OverflowMissingDiag;
        }
        if (Dir.cwd().statFile(io, overflow_path, .{})) |_| {
            std.debug.print("[coff_x86_64_stack_size] PE32 overflow left output file on disk\n", .{});
            return error.CoffPe32OverflowLeftFile;
        } else |_| {}
    }
}

/// Regression test for upstream x86_64 `CodeGen.zig` bug where legacy non-VEX
/// SSE/SSE2 128-bit instructions (e.g. `pxor (%rax), %xmm0`, `por 0x10(%rsp), %xmm0`,
/// `pand`, `paddb`) folded unaligned `.mem` operands without 16-byte alignment
/// guarantees, causing `#GP(0)` / `0xC0000005` on baseline `x86_64` CPUs without AVX.
fn infraX8664Sse2UnalignedM128(
    _: mem.Allocator,
    arena: mem.Allocator,
    io: Io,
    compiler: []const u8,
    lib_dir: []const u8,
    global_cache: []const u8,
    dir: []const u8,
) !void {
    const obj_src = try Dir.path.join(arena, &.{ dir, "sse2_obj.zig" });
    try Dir.cwd().writeFile(io, .{
        .sub_path = obj_src,
        .data =
        \\pub export fn testU128XorConst(a: u128) u128 {
        \\    return a ^ 0x0123456789abcdef_fedcba9876543210;
        \\}
        \\pub export fn testU128Or(p: u64, a: u128, b: u128) u128 {
        \\    _ = p;
        \\    return a | b;
        \\}
        \\pub export fn testU128And(p: u64, a: u128, b: u128) u128 {
        \\    _ = p;
        \\    return a & b;
        \\}
        \\pub export fn testU128Not(a: u128) u128 {
        \\    return ~a;
        \\}
        \\pub export fn testU128EqConst(a: u128) bool {
        \\    return a == 0x0123456789abcdef_fedcba9876543210;
        \\}
        \\pub export fn testVec16Add(a: @Vector(16, u8), b: @Vector(16, u8)) @Vector(16, u8) {
        \\    return a +% b;
        \\}
        \\
        ,
    });

    const run_src = try Dir.path.join(arena, &.{ dir, "sse2_run.zig" });
    try Dir.cwd().writeFile(io, .{
        .sub_path = run_src,
        .data =
        \\const std = @import("std");
        \\noinline fn xorConst(a: u128) u128 {
        \\    return a ^ 0x0123456789abcdef_fedcba9876543210;
        \\}
        \\noinline fn bitOr(a: u128, b: u128) u128 {
        \\    return a | b;
        \\}
        \\noinline fn bitAnd(a: u128, b: u128) u128 {
        \\    return a & b;
        \\}
        \\noinline fn bitNot(a: u128) u128 {
        \\    return ~a;
        \\}
        \\noinline fn eqConst(a: u128) bool {
        \\    return a == 0x0123456789abcdef_fedcba9876543210;
        \\}
        \\noinline fn vecAdd(a: @Vector(16, u8), b: @Vector(16, u8)) @Vector(16, u8) {
        \\    return a +% b;
        \\}
        \\noinline fn xorAlign1(a: u128, ptr: *align(1) const u128) u128 {
        \\    return a ^ ptr.*;
        \\}
        \\noinline fn orAlign8(a: u128, ptr: *align(8) const u128) u128 {
        \\    return a | ptr.*;
        \\}
        \\noinline fn andAlign1(a: u128, ptr: *align(1) const u128) u128 {
        \\    return a & ptr.*;
        \\}
        \\noinline fn notAlign1(ptr: *align(1) const u128) u128 {
        \\    return ~ptr.*;
        \\}
        \\noinline fn eqAlign8(ptr: *align(8) const u128, expected: u128) bool {
        \\    return ptr.* == expected;
        \\}
        \\noinline fn vecAddAlign1(a: @Vector(16, u8), vptr: *align(1) const @Vector(16, u8)) @Vector(16, u8) {
        \\    return a +% vptr.*;
        \\}
        \\pub fn main() void {
        \\    const c: u128 = 0x0123456789abcdef_fedcba9876543210;
        \\    if (xorConst(c) != 0) @panic("xorConst");
        \\    if (bitOr(0x0f0f0f0f0f0f0f0f_0000000000000000, 0x0000000000000000_f0f0f0f0f0f0f0f0) != 0x0f0f0f0f0f0f0f0f_f0f0f0f0f0f0f0f0) @panic("bitOr");
        \\    if (bitAnd(c, 0xffffffff00000000_00000000ffffffff) != 0x0123456700000000_0000000076543210) @panic("bitAnd");
        \\    if (bitNot(c) != ~c) @panic("bitNot");
        \\    if (!eqConst(c) or eqConst(c ^ 1)) @panic("eqConst");
        \\    const v1: @Vector(16, u8) = @splat(10);
        \\    const v2: @Vector(16, u8) = @splat(32);
        \\    const v3 = vecAdd(v1, v2);
        \\    if (v3[0] != 42 or v3[15] != 42) @panic("vecAdd");
        \\
        \\    // Guaranteed-misaligned pointers (`+1` and `+8` inside an align(16) buffer)
        \\    // so any folded legacy SSE2 `m128` operand deterministically raises `#GP(0)` / SIGSEGV.
        \\    var buf: [32]u8 align(16) = undefined;
        \\    const c_bytes: [16]u8 = @bitCast(c);
        \\    @memcpy(buf[1..17], &c_bytes);
        \\    std.mem.doNotOptimizeAway(&buf);
        \\    const p1: *align(1) const u128 = @ptrCast(&buf[1]);
        \\    if (xorAlign1(c, p1) != 0) @panic("xorAlign1");
        \\    if (andAlign1(0xffffffff00000000_00000000ffffffff, p1) != 0x0123456700000000_0000000076543210) @panic("andAlign1");
        \\    if (notAlign1(p1) != ~c) @panic("notAlign1");
        \\
        \\    @memcpy(buf[8..24], &c_bytes);
        \\    std.mem.doNotOptimizeAway(&buf);
        \\    const p8: *align(8) const u128 = @ptrCast(@alignCast(&buf[8]));
        \\    if (orAlign8(0, p8) != c) @panic("orAlign8");
        \\    if (!eqAlign8(p8, c) or eqAlign8(p8, c ^ 1)) @panic("eqAlign8");
        \\
        \\    const v2_bytes: [16]u8 = @bitCast(v2);
        \\    @memcpy(buf[1..17], &v2_bytes);
        \\    std.mem.doNotOptimizeAway(&buf);
        \\    const vp1: *align(1) const @Vector(16, u8) = @ptrCast(&buf[1]);
        \\    const v4 = vecAddAlign1(v1, vp1);
        \\    if (v4[0] != 42 or v4[15] != 42) @panic("vecAddAlign1");
        \\}
        \\
        ,
    });

    var env_map = std.process.Environ.Map.init(arena);
    try env_map.put("ZIG_LIB_DIR", lib_dir);
    try env_map.put("ZIG_GLOBAL_CACHE_DIR", global_cache);
    // Force Zig's x86_64 CodeGen.zig backend (not ZestSSA) on baseline SSE2-only x86_64.
    try env_map.put("ZEST_SSA", "0");

    // 1. Build COFF object for baseline x86_64-windows-gnu (SSE2, no AVX).
    const win_obj = try Dir.path.join(arena, &.{ dir, "sse2_obj_win.obj" });
    const obj_res = try std.process.run(arena, io, .{
        .argv = &.{
            compiler,
            "build-obj",
            "-target",
            "x86_64-windows-gnu",
            "-mcpu=x86_64",
            "-fno-llvm",
            "--zig-lib-dir",
            lib_dir,
            "--global-cache-dir",
            global_cache,
            "-femit-bin=sse2_obj_win.obj",
            "sse2_obj.zig",
        },
        .cwd = .{ .path = dir },
        .environ_map = &env_map,
    });
    if (obj_res.term != .exited or obj_res.term.exited != 0) {
        std.debug.print("[x86_64_sse2_unaligned_m128] build-obj failed (term={any}):\n{s}\n", .{ obj_res.term, obj_res.stderr });
        return error.Sse2ObjBuildFailed;
    }

    // Disassemble and verify no legacy SSE2 128-bit memory-operand instructions
    // (pxor/por/pand/paddb with a memory operand `(...)` or `[...]`) were emitted.
    // Fall back from `objdump` to `llvm-objdump` on spawn failure OR non-zero exit,
    // and fail explicitly if neither succeeds or if expected symbols are missing.
    const dis = dis: {
        if (std.process.run(arena, io, .{
            .argv = &.{ "objdump", "-d", win_obj },
            .cwd = .{ .path = dir },
        })) |r| {
            if (r.term == .exited and r.term.exited == 0) break :dis r;
        } else |_| {}
        if (std.process.run(arena, io, .{
            .argv = &.{ "llvm-objdump", "-d", win_obj },
            .cwd = .{ .path = dir },
        })) |r| {
            if (r.term == .exited and r.term.exited == 0) break :dis r;
        } else |_| {}
        std.debug.print("[x86_64_sse2_unaligned_m128] neither objdump nor llvm-objdump succeeded on {s}\n", .{win_obj});
        return error.DisassemblerFailed;
    };

    if (mem.indexOf(u8, dis.stdout, "testU128XorConst") == null) {
        std.debug.print("[x86_64_sse2_unaligned_m128] disassembly missing expected symbol testU128XorConst\n", .{});
        return error.MissingDisassemblySymbol;
    }

    const forbidden = [_][]const u8{ "pxor", "por", "pand", "paddb" };
    var line_it = mem.splitScalar(u8, dis.stdout, '\n');
    while (line_it.next()) |line| {
        for (forbidden) |mnem| {
            var search_start: usize = 0;
            while (mem.indexOfPos(u8, line, search_start, mnem)) |pos| {
                search_start = pos + mnem.len;
                const leading_ok = pos == 0 or line[pos - 1] == ' ' or line[pos - 1] == '\t';
                const rest_raw = line[pos + mnem.len ..];
                const trailing_ok = rest_raw.len > 0 and (rest_raw[0] == ' ' or rest_raw[0] == '\t');
                if (!leading_ok or !trailing_ok) continue;
                const operands = if (mem.indexOfScalar(u8, rest_raw, '#')) |hash| rest_raw[0..hash] else rest_raw;
                if (mem.indexOfScalar(u8, operands, '(') != null or mem.indexOfScalar(u8, operands, '[') != null) {
                    std.debug.print("[x86_64_sse2_unaligned_m128] forbidden unaligned legacy SSE2 mem op:\n  {s}\n", .{line});
                    return error.UnalignedSse2MemoryOperand;
                }
            }
        }
    }

    // 2. Compile and run on native x86_64-linux with baseline -mcpu=x86_64 -fno-llvm.
    const builtin = @import("builtin");
    if (builtin.os.tag == .linux and builtin.cpu.arch == .x86_64) {
        const exe_res = try std.process.run(arena, io, .{
            .argv = &.{
                compiler,
                "build-exe",
                "-target",
                "x86_64-linux-none",
                "-mcpu=x86_64",
                "-fno-llvm",
                "--zig-lib-dir",
                lib_dir,
                "--global-cache-dir",
                global_cache,
                "-femit-bin=sse2_run",
                "sse2_run.zig",
            },
            .cwd = .{ .path = dir },
            .environ_map = &env_map,
        });
        if (exe_res.term != .exited or exe_res.term.exited != 0) {
            std.debug.print("[x86_64_sse2_unaligned_m128] build-exe failed (term={any}):\n{s}\n", .{ exe_res.term, exe_res.stderr });
            return error.Sse2ExeBuildFailed;
        }
        const run_exe = try Dir.path.join(arena, &.{ dir, "sse2_run" });
        const run_res = try std.process.run(arena, io, .{
            .argv = &.{run_exe},
            .cwd = .{ .path = dir },
        });
        if (run_res.term != .exited or run_res.term.exited != 0) {
            std.debug.print("[x86_64_sse2_unaligned_m128] sse2_run failed (term={any}):\n{s}\n", .{ run_res.term, run_res.stderr });
            return error.Sse2ExeRunFailed;
        }
    }
}

fn fatal(comptime fmt: []const u8, args: anytype) noreturn {
    std.debug.print("error: " ++ fmt ++ "\n", args);
    std.process.exit(1);
}

test "parseJobsArg" {
    const testing = std.testing;

    try testing.expectEqual(JobsArgParseResult{ .parsed = .{ .jobs = 4, .consumed_next = false } }, parseJobsArg("-j4", null));
    try testing.expectEqual(JobsArgParseResult{ .parsed = .{ .jobs = 12, .consumed_next = false } }, parseJobsArg("-j12", "ignored"));
    try testing.expectEqual(JobsArgParseResult{ .parsed = .{ .jobs = 4, .consumed_next = true } }, parseJobsArg("-j", "4"));
    try testing.expectEqual(JobsArgParseResult{ .parsed = .{ .jobs = 6, .consumed_next = true } }, parseJobsArg("--jobs", "6"));
    try testing.expectEqual(JobsArgParseResult{ .parsed = .{ .jobs = 4, .consumed_next = false } }, parseJobsArg("--jobs=4", null));
    try testing.expectEqual(JobsArgParseResult{ .parsed = .{ .jobs = 1, .consumed_next = false } }, parseJobsArg("--jobs=1", null));

    try testing.expectEqual(JobsArgParseResult.missing_value, parseJobsArg("-j", null));
    try testing.expectEqual(JobsArgParseResult.missing_value, parseJobsArg("--jobs", null));
    try testing.expectEqual(JobsArgParseResult.missing_value, parseJobsArg("--jobs=", null));

    switch (parseJobsArg("-j0", null)) {
        .invalid_value => |v| try testing.expectEqualStrings("0", v),
        else => return error.TestUnexpectedResult,
    }
    switch (parseJobsArg("--jobs=0", null)) {
        .invalid_value => |v| try testing.expectEqualStrings("0", v),
        else => return error.TestUnexpectedResult,
    }
    switch (parseJobsArg("-j", "0")) {
        .invalid_value => |v| try testing.expectEqualStrings("0", v),
        else => return error.TestUnexpectedResult,
    }
    switch (parseJobsArg("--jobs", "abc")) {
        .invalid_value => |v| try testing.expectEqualStrings("abc", v),
        else => return error.TestUnexpectedResult,
    }
    switch (parseJobsArg("-jabc", null)) {
        .invalid_value => |v| try testing.expectEqualStrings("abc", v),
        else => return error.TestUnexpectedResult,
    }

    try testing.expectEqual(JobsArgParseResult.not_jobs, parseJobsArg("--infra", null));
    try testing.expectEqual(JobsArgParseResult.not_jobs, parseJobsArg("-v", null));
    try testing.expectEqual(JobsArgParseResult.not_jobs, parseJobsArg("--compiler", "./zest"));
}

test "bounded worker pool executes all items once" {
    const testing = std.testing;
    const io = testing.io;

    const PoolTestCtx = struct {
        counts: []std.atomic.Value(u32),
        active: std.atomic.Value(usize),
        max_active: std.atomic.Value(usize),
    };
    const worker = struct {
        fn run(ctx: *PoolTestCtx, idx: usize) void {
            const cur = ctx.active.fetchAdd(1, .acq_rel) + 1;
            var prev_max = ctx.max_active.load(.monotonic);
            while (cur > prev_max) {
                if (ctx.max_active.cmpxchgWeak(prev_max, cur, .acq_rel, .monotonic)) |actual| {
                    prev_max = actual;
                } else break;
            }
            _ = ctx.counts[idx].fetchAdd(1, .monotonic);
            _ = ctx.active.fetchSub(1, .acq_rel);
        }
    }.run;

    // 1. Empty task list (no-op).
    {
        var empty_counts = [_]std.atomic.Value(u32){};
        var ctx: PoolTestCtx = .{
            .counts = &empty_counts,
            .active = .init(0),
            .max_active = .init(0),
        };
        try runBoundedPool(io, 4, 0, &ctx, worker);
        try testing.expectEqual(@as(usize, 0), ctx.max_active.load(.monotonic));
    }

    // 2. Single worker (deterministic sequential path).
    {
        var counts: [16]std.atomic.Value(u32) = undefined;
        for (&counts) |*c| c.* = .init(0);
        var ctx: PoolTestCtx = .{
            .counts = &counts,
            .active = .init(0),
            .max_active = .init(0),
        };
        try runBoundedPool(io, 1, counts.len, &ctx, worker);
        for (&counts) |*c| try testing.expectEqual(@as(u32, 1), c.load(.monotonic));
        try testing.expectEqual(@as(usize, 1), ctx.max_active.load(.monotonic));
    }

    // 3. Multi-worker bounded concurrency (jobs = 4, total = 64).
    {
        var counts: [64]std.atomic.Value(u32) = undefined;
        for (&counts) |*c| c.* = .init(0);
        var ctx: PoolTestCtx = .{
            .counts = &counts,
            .active = .init(0),
            .max_active = .init(0),
        };
        try runBoundedPool(io, 4, counts.len, &ctx, worker);
        for (&counts) |*c| try testing.expectEqual(@as(u32, 1), c.load(.monotonic));
        try testing.expect(ctx.max_active.load(.monotonic) <= 4);
    }

    // 4. More jobs than tasks (jobs = 8, total = 3).
    {
        var counts: [3]std.atomic.Value(u32) = undefined;
        for (&counts) |*c| c.* = .init(0);
        var ctx: PoolTestCtx = .{
            .counts = &counts,
            .active = .init(0),
            .max_active = .init(0),
        };
        try runBoundedPool(io, 8, counts.len, &ctx, worker);
        for (&counts) |*c| try testing.expectEqual(@as(u32, 1), c.load(.monotonic));
        try testing.expect(ctx.max_active.load(.monotonic) <= 3);
    }
}

test "parseGlobalCacheDirArg handles separate, equals, missing, and empty values" {
    const testing = std.testing;

    switch (parseGlobalCacheDirArg("--global-cache-dir", "/tmp/zig-global")) {
        .parsed => |p| {
            try testing.expectEqualStrings("/tmp/zig-global", p.path);
            try testing.expect(p.consumed_next);
        },
        else => return error.TestUnexpectedResult,
    }
    switch (parseGlobalCacheDirArg("--global-cache-dir=/tmp/zig-global", null)) {
        .parsed => |p| {
            try testing.expectEqualStrings("/tmp/zig-global", p.path);
            try testing.expect(!p.consumed_next);
        },
        else => return error.TestUnexpectedResult,
    }
    switch (parseGlobalCacheDirArg("--global-cache-dir=rel/cache", "ignored")) {
        .parsed => |p| {
            try testing.expectEqualStrings("rel/cache", p.path);
            try testing.expect(!p.consumed_next);
        },
        else => return error.TestUnexpectedResult,
    }

    try testing.expectEqual(GlobalCacheArgParseResult.missing_value, parseGlobalCacheDirArg("--global-cache-dir", null));
    try testing.expectEqual(GlobalCacheArgParseResult.missing_value, parseGlobalCacheDirArg("--global-cache-dir", ""));
    try testing.expectEqual(GlobalCacheArgParseResult.missing_value, parseGlobalCacheDirArg("--global-cache-dir=", null));
    try testing.expectEqual(GlobalCacheArgParseResult.missing_value, parseGlobalCacheDirArg("--global-cache-dir=", "/ignored"));

    try testing.expectEqual(GlobalCacheArgParseResult.not_global_cache, parseGlobalCacheDirArg("--compiler", "./zest"));
    try testing.expectEqual(GlobalCacheArgParseResult.not_global_cache, parseGlobalCacheDirArg("--global-cache-dir-other", "/tmp/x"));
}

test "resolveGlobalCacheDir respects CLI > env > default priority and anchors relative paths" {
    const testing = std.testing;
    const alloc = testing.allocator;
    const cwd = "/work/repo";

    // CLI absolute overrides env.
    {
        const resolved = try resolveGlobalCacheDir(alloc, cwd, "/ci/global-cache", "/env/cache");
        defer alloc.free(resolved);
        try testing.expectEqualStrings("/ci/global-cache", resolved);
    }

    // CLI relative is anchored against cwd and overrides env.
    {
        const resolved = try resolveGlobalCacheDir(alloc, cwd, "custom/cache", "/env/cache");
        defer alloc.free(resolved);
        const expected = try Dir.path.join(alloc, &.{ cwd, "custom/cache" });
        defer alloc.free(expected);
        try testing.expectEqualStrings(expected, resolved);
    }

    // Env absolute is used when CLI is unset.
    {
        const resolved = try resolveGlobalCacheDir(alloc, cwd, null, "/runner/tmp/zig-global-cache");
        defer alloc.free(resolved);
        try testing.expectEqualStrings("/runner/tmp/zig-global-cache", resolved);
    }

    // Env relative is anchored against cwd when CLI is unset.
    {
        const resolved = try resolveGlobalCacheDir(alloc, cwd, null, "env-cache/zig");
        defer alloc.free(resolved);
        const expected = try Dir.path.join(alloc, &.{ cwd, "env-cache/zig" });
        defer alloc.free(expected);
        try testing.expectEqualStrings(expected, resolved);
    }

    // Empty env string is ignored and falls back to default.
    {
        const resolved = try resolveGlobalCacheDir(alloc, cwd, null, "");
        defer alloc.free(resolved);
        const expected = try Dir.path.join(alloc, &.{ cwd, ".zig-cache", "zest-tests-global" });
        defer alloc.free(expected);
        try testing.expectEqualStrings(expected, resolved);
    }

    // Both unset falls back to <cwd>/.zig-cache/zest-tests-global.
    {
        const resolved = try resolveGlobalCacheDir(alloc, cwd, null, null);
        defer alloc.free(resolved);
        const expected = try Dir.path.join(alloc, &.{ cwd, ".zig-cache", "zest-tests-global" });
        defer alloc.free(expected);
        try testing.expectEqualStrings(expected, resolved);
    }
}

test "infra_tests uses LPT ordering with long-pole tests first and unique entries" {
    const testing = std.testing;

    try testing.expect(infra_tests.len >= 3);
    try testing.expectEqualStrings("zest_build_windows_coff_no_pdb_crash", infra_tests[0].name);
    try testing.expectEqualStrings("zest_build_default_prefix_zest_out", infra_tests[1].name);
    try testing.expectEqualStrings("zest_ssa_coff_zst_const_ptrs", infra_tests[2].name);

    for (infra_tests, 0..) |a, i| {
        try testing.expect(a.name.len > 0);
        for (infra_tests[i + 1 ..]) |b| {
            try testing.expect(!mem.eql(u8, a.name, b.name));
            try testing.expect(a.func != b.func);
        }
    }
}
