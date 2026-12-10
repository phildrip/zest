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

pub fn main(init: std.process.Init) !void {
    const gpa = init.gpa;
    const arena = init.arena.allocator();
    const io = init.io;
    const args = try init.minimal.args.toSlice(arena);

    var compiler_arg: ?[]const u8 = null;
    var verify_baseline = false;
    var core_mode = false;
    var run_infra = false;
    var filter_substr: ?[]const u8 = null;
    var pass_filter: ?u32 = null;
    var verbose = false;

    var i: usize = 1;
    while (i < args.len) : (i += 1) {
        const arg = args[i];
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
                \\Usage: zig run zest-tests/runner.zig -- [options]
                \\  --compiler <path>    Path to compiler binary (default: ./zig-out/bin/zig)
                \\  --core               (Alias; Core Zest is now the default mode)
                \\  --infra              Run CLI/infra tests (check, .zest imports, JSON diagnostics)
                \\  --verify-baseline    Verify all .zest cases compile cleanly as plain Zig 0.17.1
                \\  --pass <N>           Run only tests for PASS N (0 = positive safe cases)
                \\  --filter <substr>    Run only tests whose path contains <substr>
                \\  -v, --verbose        Print passing tests as well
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
    const global_cache = try Dir.path.join(arena, &.{ cwd_path, ".zig-cache", "zest-tests-global" });
    try Dir.cwd().createDirPath(io, global_cache);

    const compiler = blk: {
        if (compiler_arg) |c| {
            if (Dir.path.isAbsolute(c)) break :blk c;
            if (mem.indexOfScalar(u8, c, '/') != null) {
                break :blk try Dir.path.join(arena, &.{ cwd_path, c });
            }
            break :blk c; // PATH lookup e.g. "zig"
        }
        const default_bin = try Dir.path.join(arena, &.{ cwd_path, "zig-out", "bin", "zig" });
        if (Dir.cwd().access(io, default_bin, .{})) |_| {
            break :blk default_bin;
        } else |_| {
            break :blk "zig";
        }
    };

    if (run_infra) {
        const ok = try runInfraSuite(gpa, arena, io, compiler, lib_dir, global_cache, cwd_path, filter_substr);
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
    std.debug.print("Running {d} test files ({d} checks) in {s} mode using {s}...\n", .{ cases.len, total_checks_all, mode_label, compiler });

    const work_root = try Dir.path.join(arena, &.{ cwd_path, ".zig-cache", "zest-test-work" });
    try Dir.cwd().deleteTree(io, work_root);
    try Dir.cwd().createDirPath(io, work_root);
    defer Dir.cwd().deleteTree(io, work_root) catch {};

    const results = try arena.alloc(TestResult, cases.len);

    var group: Io.Group = .init;
    for (cases, 0..) |tc, idx| {
        group.async(io, runCaseTask, .{
            gpa,
            io,
            tc,
            compiler,
            lib_dir,
            global_cache,
            work_root,
            verify_baseline,
            core_mode,
            &results[idx],
        });
    }
    try group.await(io);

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

fn runCaseTask(
    gpa: mem.Allocator,
    io: Io,
    tc: TestCase,
    compiler: []const u8,
    lib_dir: []const u8,
    global_cache: []const u8,
    work_root: []const u8,
    verify_baseline: bool,
    core_mode: bool,
    out: *TestResult,
) void {
    out.* = runOneCase(gpa, io, tc, compiler, lib_dir, global_cache, work_root, verify_baseline, core_mode) catch |err| .{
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

fn runInfraSuite(
    gpa: mem.Allocator,
    arena: mem.Allocator,
    io: Io,
    compiler: []const u8,
    lib_dir: []const u8,
    global_cache: []const u8,
    cwd_path: []const u8,
    filter_substr: ?[]const u8,
) !bool {
    const work_root = try Dir.path.join(arena, &.{ cwd_path, ".zig-cache", "zest-infra-work" });
    try Dir.cwd().deleteTree(io, work_root);
    try Dir.cwd().createDirPath(io, work_root);
    defer Dir.cwd().deleteTree(io, work_root) catch {};

    const InfraTest = struct {
        name: []const u8,
        func: *const fn (mem.Allocator, mem.Allocator, Io, []const u8, []const u8, []const u8, []const u8) anyerror!void,
    };
    const tests = [_]InfraTest{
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
    };

    var passed: usize = 0;
    var failed: usize = 0;
    var matched: usize = 0;
    for (tests) |t| {
        if (filter_substr) |f| {
            if (mem.indexOf(u8, t.name, f) == null) continue;
        }
        matched += 1;
        const sub = try Dir.path.join(arena, &.{ work_root, t.name });
        try Dir.cwd().createDirPath(io, sub);
        if (t.func(gpa, arena, io, compiler, lib_dir, global_cache, sub)) |_| {
            passed += 1;
            std.debug.print("[PASS] {s}\n", .{t.name});
        } else |err| {
            failed += 1;
            std.debug.print("[FAIL] {s}: {s}\n", .{ t.name, @errorName(err) });
        }
    }
    std.debug.print("\nInfra tests: {d}/{d} passed, {d} failed\n", .{ passed, matched, failed });
    return failed == 0 and matched > 0;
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

fn fatal(comptime fmt: []const u8, args: anytype) noreturn {
    std.debug.print("error: " ++ fmt ++ "\n", args);
    std.process.exit(1);
}
