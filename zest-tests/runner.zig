const std = @import("std");
const Io = std.Io;
const Dir = Io.Dir;
const mem = std.mem;

const TestCase = struct {
    rel_path: []const u8,
    abs_path: []const u8,
    expect_error: ?[]const u8,
    pass_num: u32,
};

const TestResult = struct {
    case: TestCase,
    passed: bool,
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
    var run_infra = false;
    var filter_substr: ?[]const u8 = null;
    var pass_filter: ?u32 = null;
    var verbose = false;

    var i: usize = 1;
    while (i < args.len) : (i += 1) {
        const arg = args[i];
        if (mem.eql(u8, arg, "--verify-baseline")) {
            verify_baseline = true;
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
        const ok = try runInfraSuite(gpa, arena, io, compiler, lib_dir, global_cache, cwd_path);
        if (!ok) std.process.exit(1);
        return;
    }

    const cases_dir_path = try Dir.path.join(arena, &.{ cwd_path, "zest-tests", "cases" });
    const cases = try discoverCases(arena, io, cases_dir_path, filter_substr, pass_filter);
    if (cases.len == 0) {
        fatal("no test cases matched", .{});
    }

    const mode_label = if (verify_baseline) "BASELINE (Zig 0.17.1)" else "ZEST";
    std.debug.print("Running {d} tests in {s} mode using {s}...\n", .{ cases.len, mode_label, compiler });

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
            &results[idx],
        });
    }
    try group.await(io);

    var passed: usize = 0;
    var failed: usize = 0;
    for (results) |r| {
        if (r.passed) {
            passed += 1;
            if (verbose) {
                std.debug.print("[PASS] {s}\n", .{r.case.rel_path});
            }
        } else {
            failed += 1;
            std.debug.print("[FAIL] {s}\n", .{r.case.rel_path});
            if (r.detail.len > 0) {
                var lines = mem.splitScalar(u8, r.detail, '\n');
                var count: usize = 0;
                while (lines.next()) |line| : (count += 1) {
                    if (count >= 12) break;
                    std.debug.print("       {s}\n", .{line});
                }
            }
        }
    }

    std.debug.print("\nSummary ({s}): {d}/{d} passed, {d} failed\n", .{ mode_label, passed, results.len, failed });
    if (failed > 0) std.process.exit(1);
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
    out: *TestResult,
) void {
    out.* = runOneCase(gpa, io, tc, compiler, lib_dir, global_cache, work_root, verify_baseline) catch |err| .{
        .case = tc,
        .passed = false,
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
) !TestResult {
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

    if (tc.expect_error) |expected| {
        if (exited_ok) {
            return .{
                .case = tc,
                .passed = false,
                .detail = try std.fmt.allocPrint(gpa, "expected error '{s}', but compiled cleanly!", .{expected}),
            };
        }
        if (mem.indexOf(u8, trimmed, expected) != null) {
            return .{ .case = tc, .passed = true };
        }
        return .{
            .case = tc,
            .passed = false,
            .detail = try std.fmt.allocPrint(gpa, "failed, but output missing '{s}':\n{s}", .{ expected, trimmed }),
        };
    } else {
        if (exited_ok) return .{ .case = tc, .passed = true };
        return .{
            .case = tc,
            .passed = false,
            .detail = try std.fmt.allocPrint(gpa, "expected OK, but failed:\n{s}", .{trimmed}),
        };
    }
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
        } else if (mem.startsWith(u8, line, "// EXPECT-OK")) {
            expect_ok = true;
        } else if (mem.startsWith(u8, line, "// PASS:")) {
            const rest = mem.trim(u8, line["// PASS:".len..], " \t");
            pass_num = try std.fmt.parseInt(u32, rest, 10);
        }
    }

    if (expect_error == null and !expect_ok) {
        fatal("{s}: missing '// EXPECT-ERROR:' or '// EXPECT-OK'", .{rel});
    }
    return .{
        .rel_path = rel,
        .abs_path = abs,
        .expect_error = expect_error,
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
    };

    var passed: usize = 0;
    var failed: usize = 0;
    for (tests) |t| {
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
    std.debug.print("\nInfra tests: {d}/{d} passed, {d} failed\n", .{ passed, tests.len, failed });
    return failed == 0;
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
        .sub_path = try Dir.path.join(arena, &.{ dir, "sub.zig" }),
        .data = "pub fn add(a: u32, b: u32) u32 { return a + b; }\n",
    });
    try Dir.cwd().writeFile(io, .{
        .sub_path = try Dir.path.join(arena, &.{ dir, "helper.zest" }),
        .data =
        \\const sub = @import("sub.zig");
        \\pub fn doubleAdd(a: u32, b: u32) u32 { return sub.add(a, b) * 2; }
        \\
        ,
    });
    const main_src = try Dir.path.join(arena, &.{ dir, "main.zest" });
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
    const root_src = try Dir.path.join(arena, &.{ dir, "root.zig" });
    try Dir.cwd().writeFile(io, .{
        .sub_path = root_src,
        .data =
        \\const std = @import("std");
        \\const dep = @import("dep");
        \\pub fn main() void {
        \\    std.mem.doNotOptimizeAway(dep.bits(0x3f800000));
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
            "-fzest",
            try std.fmt.allocPrint(arena, "-Mroot={s}", .{root_src}),
            try std.fmt.allocPrint(arena, "-Mdep={s}", .{dep_src}),
        },
        .cwd = .{ .path = dir },
    });
    if (res.term != .exited or res.term.exited != 0) {
        std.debug.print("stderr:\n{s}\n", .{res.stderr});
        return error.FzestLeakedToDepModule;
    }
}

fn fatal(comptime fmt: []const u8, args: anytype) noreturn {
    std.debug.print("error: " ++ fmt ++ "\n", args);
    std.process.exit(1);
}
