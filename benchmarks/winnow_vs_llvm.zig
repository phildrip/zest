//! Reproducible real-world ZestSSA vs Zig+LLVM (-Ofast) benchmark on Winnow.
//!
//! Compiles the 50k-LOC Winnow C++->Zest compiler in ReleaseFast using both:
//!   1. Zest (pure ZestSSA, zero LLVM)
//!   2. Upstream Zig + LLVM (-Ofast)
//!
//! Measures and records:
//!   - Build time (warm or cold), total binary bytes, `.text` section bytes
//!     (tracking real code size separately from incremental-linker padding), and
//!     defined `.dynsym` count (catching compiler_rt ELF visibility regressions).
//!   - Single-threaded (-j 1, median of N runs) translation time on harfbuzz TUs.
//!   - Multi-core (-j N) full-library translation across real C++ libraries.
//!   - Appends a JSONL record to `benchmarks/winnow_vs_llvm_history.jsonl` and
//!     prints the delta against the previous recorded commit.

const std = @import("std");
const elf = std.elf;

const zest_root = "/home/phil/git/zest";
const winnow_root = "/home/phil/git/winnow";
const native_root = "/home/phil/git/fp/platform/native";
const default_zest_bin = zest_root ++ "/zest-out/bin/zest";
const default_zig_bin = "zig";
const default_work_dir = "/home/phil/scratch/zest-work/winnow-bench";
const default_history_path = zest_root ++ "/benchmarks/winnow_vs_llvm_history.jsonl";
const default_single_csv = "hb-static.cc,hb-subset.cc";
const default_libs_csv = "harfbuzz,libtesseract";

// Keep ELF section/string reads bounded so malformed binaries fail fast rather
// than exhausting memory.
const elf_section_bytes_max: usize = 64 * 1024 * 1024;
const compile_commands_bytes_max: usize = 64 * 1024 * 1024;
const history_bytes_max: usize = 32 * 1024 * 1024;

// compiler_rt primitives must stay hidden inside static binaries; if they
// leak into .dynsym they can be interposed by libc or break symbol hygiene.
const forbidden_crt_syms = [_][]const u8{
    "bcmp",
    "memcpy",
    "memmove",
    "memset",
    "memcmp",
    "strlen",
};

const Config = struct {
    zest_bin: []const u8 = default_zest_bin,
    zig_bin: []const u8 = default_zig_bin,
    jobs: u32 = 6,
    runs: u32 = 3,
    single_csv: []const u8 = default_single_csv,
    libs_csv: []const u8 = default_libs_csv,
    cold_build: bool = false,
    work_dir: []const u8 = default_work_dir,
    history_path: []const u8 = default_history_path,
    no_save: bool = false,
    help: bool = false,
};

const ElfMetrics = struct {
    file_bytes: u64,
    text_bytes: u64,
    dynsym_defined: u32,
    leaked_crt: std.ArrayList([]const u8),

    fn deinit(self: *ElfMetrics, gpa: std.mem.Allocator) void {
        for (self.leaked_crt.items) |sym| gpa.free(sym);
        self.leaked_crt.deinit(gpa);
    }
};

const SingleTuStats = struct {
    median_s: f64,
    min_s: f64,
    runs_s: []f64,

    fn deinit(self: *SingleTuStats, gpa: std.mem.Allocator) void {
        gpa.free(self.runs_s);
    }
};

const SingleTuComparison = struct {
    tu: []const u8,
    zestssa: SingleTuStats,
    llvm: SingleTuStats,
    delta_pct: f64,

    fn deinit(self: *SingleTuComparison, gpa: std.mem.Allocator) void {
        self.zestssa.deinit(gpa);
        self.llvm.deinit(gpa);
    }
};

const LibTiming = struct {
    lib: []const u8,
    seconds: f64,
};

const MultiLibRun = struct {
    total_s: f64,
    per_lib: []LibTiming,

    fn deinit(self: *MultiLibRun, gpa: std.mem.Allocator) void {
        gpa.free(self.per_lib);
    }
};

const MultiLibComparison = struct {
    libs: []const []const u8,
    zestssa: MultiLibRun,
    llvm: MultiLibRun,
    delta_pct: f64,

    fn deinit(self: *MultiLibComparison, gpa: std.mem.Allocator) void {
        self.zestssa.deinit(gpa);
        self.llvm.deinit(gpa);
    }
};

const PrevHistory = struct {
    single_deltas: std.StringHashMapUnmanaged(f64) = .empty,
    multi_lib_delta: ?f64 = null,

    fn deinit(self: *PrevHistory, gpa: std.mem.Allocator) void {
        var it = self.single_deltas.keyIterator();
        while (it.next()) |key_ptr| gpa.free(key_ptr.*);
        self.single_deltas.deinit(gpa);
    }
};

const ElfSource = union(enum) {
    file: struct {
        file: std.Io.File,
        io: std.Io,
        length_bytes: u64,
    },
    bytes: []const u8,

    fn totalLength(self: ElfSource) u64 {
        return switch (self) {
            .file => |f| f.length_bytes,
            .bytes => |b| b.len,
        };
    }

    fn readAtAlloc(
        self: ElfSource,
        gpa: std.mem.Allocator,
        offset: u64,
        size: usize,
        comptime alignment: std.mem.Alignment,
    ) ![]align(alignment.toByteUnits()) u8 {
        if (size > elf_section_bytes_max) return error.ElfSectionTooLarge;
        const end = std.math.add(u64, offset, size) catch return error.InvalidElf;
        if (end > self.totalLength()) return error.InvalidElf;

        const buf = try gpa.alignedAlloc(u8, alignment, size);
        errdefer gpa.free(buf);
        switch (self) {
            .file => |f| {
                const n = try f.file.readPositionalAll(f.io, buf, offset);
                if (n != size) return error.UnexpectedEof;
            },
            .bytes => |b| {
                const start: usize = @intCast(offset);
                @memcpy(buf, b[start..][0..size]);
            },
        }
        return buf;
    }

    fn readExactInto(self: ElfSource, offset: u64, dst: []u8) !void {
        const end = std.math.add(u64, offset, dst.len) catch return error.InvalidElf;
        if (end > self.totalLength()) return error.InvalidElf;
        switch (self) {
            .file => |f| {
                const n = try f.file.readPositionalAll(f.io, dst, offset);
                if (n != dst.len) return error.UnexpectedEof;
            },
            .bytes => |b| {
                const start: usize = @intCast(offset);
                @memcpy(dst, b[start..][0..dst.len]);
            },
        }
    }
};

pub fn main(init: std.process.Init) !u8 {
    const gpa = init.gpa;
    const io = init.io;

    const raw_args = try init.minimal.args.toSlice(gpa);
    defer gpa.free(raw_args);

    var stderr_buf: [4096]u8 = undefined;
    var stderr_w = std.Io.File.stderr().writer(io, &stderr_buf);

    const cfg = parseArgs(raw_args) catch |err| {
        try stderr_w.interface.print("error: {s}\n", .{@errorName(err)});
        try printUsage(&stderr_w.interface);
        try stderr_w.interface.flush();
        return 2;
    };

    var stdout_buf: [4096]u8 = undefined;
    var stdout_w = std.Io.File.stdout().writer(io, &stdout_buf);

    if (cfg.help) {
        try printUsage(&stdout_w.interface);
        try stdout_w.interface.flush();
        return 0;
    }

    const code = runBenchmark(gpa, io, cfg, &stdout_w.interface, &stderr_w.interface) catch |err| {
        try stdout_w.interface.flush();
        try stderr_w.interface.print("error: {s}\n", .{@errorName(err)});
        try stderr_w.interface.flush();
        return 1;
    };

    try stdout_w.interface.flush();
    try stderr_w.interface.flush();
    return code;
}

fn runBenchmark(
    gpa: std.mem.Allocator,
    io: std.Io,
    cfg: Config,
    out: *std.Io.Writer,
    err_out: *std.Io.Writer,
) !u8 {
    const initial_cwd = try std.process.currentPathAlloc(io, gpa);
    defer gpa.free(initial_cwd);

    // Resolve paths up-front so child invocations running with cwd=winnow_root
    // or another directory still refer to the exact caller-intended locations.
    const work_dir = try resolvePath(gpa, initial_cwd, cfg.work_dir);
    defer gpa.free(work_dir);
    const history_path = try resolvePath(gpa, initial_cwd, cfg.history_path);
    defer gpa.free(history_path);
    const zest_bin = try resolveExecutable(gpa, initial_cwd, cfg.zest_bin);
    defer gpa.free(zest_bin);
    const zig_bin = try resolveExecutable(gpa, initial_cwd, cfg.zig_bin);
    defer gpa.free(zig_bin);

    try std.Io.Dir.cwd().createDirPath(io, work_dir);

    var prev = try loadLastHistory(gpa, io, history_path);
    defer prev.deinit(gpa);

    const zest_bin_out = try std.fs.path.join(gpa, &.{ work_dir, "winnow-zestssa" });
    defer gpa.free(zest_bin_out);
    const llvm_bin_out = try std.fs.path.join(gpa, &.{ work_dir, "winnow-llvm" });
    defer gpa.free(llvm_bin_out);

    const cold_cache_zest = if (cfg.cold_build)
        try std.fs.path.join(gpa, &.{ work_dir, "cache-zest" })
    else
        null;
    defer if (cold_cache_zest) |p| gpa.free(p);

    const cold_cache_llvm = if (cfg.cold_build)
        try std.fs.path.join(gpa, &.{ work_dir, "cache-llvm" })
    else
        null;
    defer if (cold_cache_llvm) |p| gpa.free(p);

    try out.print(
        "Building winnow (ReleaseFast, -j{d}, cold={})...\n",
        .{ cfg.jobs, cfg.cold_build },
    );
    try out.flush();

    const zest_build_s = try buildWinnow(
        gpa,
        io,
        zest_bin,
        cfg.jobs,
        zest_bin_out,
        cold_cache_zest,
    );
    const llvm_build_s = try buildWinnow(
        gpa,
        io,
        zig_bin,
        cfg.jobs,
        llvm_bin_out,
        cold_cache_llvm,
    );

    // Restore the ZestSSA binary as the default winnow/zig-out/bin/winnow.
    const default_winnow_bin = winnow_root ++ "/zig-out/bin/winnow";
    try std.Io.Dir.cwd().copyFile(
        zest_bin_out,
        .cwd(),
        default_winnow_bin,
        io,
        .{ .replace = true, .make_path = false },
    );

    var zest_elf = try inspectElfFile(gpa, io, zest_bin_out);
    defer zest_elf.deinit(gpa);
    var llvm_elf = try inspectElfFile(gpa, io, llvm_bin_out);
    defer llvm_elf.deinit(gpa);

    var single_targets = try splitCsv(gpa, cfg.single_csv);
    defer single_targets.deinit(gpa);

    var single_results: std.ArrayList(SingleTuComparison) = .empty;
    defer {
        for (single_results.items) |*item| item.deinit(gpa);
        single_results.deinit(gpa);
    }

    if (single_targets.items.len > 0) {
        const hb_cc_path = native_root ++
            "/harfbuzz/build-relwithdebinfo-x86_64-linux-gnu/compile_commands.json";
        const hb_cc_bytes = try std.Io.Dir.cwd().readFileAlloc(
            io,
            hb_cc_path,
            gpa,
            .limited(compile_commands_bytes_max),
        );
        defer gpa.free(hb_cc_bytes);

        var parsed_cc = try std.json.parseFromSlice(std.json.Value, gpa, hb_cc_bytes, .{});
        defer parsed_cc.deinit();
        if (parsed_cc.value != .array) return error.InvalidCompileCommands;

        for (single_targets.items) |tu| {
            const entry = findCompileCommandEntry(parsed_cc.value.array.items, tu) orelse {
                try err_out.print(
                    "TU not found in harfbuzz compile_commands.json: {s}\n",
                    .{tu},
                );
                return error.TranslationUnitNotFound;
            };

            const cc_name = try gpa.print("cc_{s}.json", .{tu});
            defer gpa.free(cc_name);
            const cc_one_path = try std.fs.path.join(gpa, &.{ work_dir, cc_name });
            defer gpa.free(cc_one_path);

            try writeSingleEntryCompileCommands(gpa, io, cc_one_path, entry);

            const out_z_name = try gpa.print("out-z-{s}", .{tu});
            defer gpa.free(out_z_name);
            const out_z_dir = try std.fs.path.join(gpa, &.{ work_dir, out_z_name });
            defer gpa.free(out_z_dir);

            const out_l_name = try gpa.print("out-l-{s}", .{tu});
            defer gpa.free(out_l_name);
            const out_l_dir = try std.fs.path.join(gpa, &.{ work_dir, out_l_name });
            defer gpa.free(out_l_dir);

            try out.print(
                "Benchmarking single TU {s} ({d} runs, -j 1)...\n",
                .{ tu, cfg.runs },
            );
            try out.flush();

            var z_stats = try benchSingleTu(
                gpa,
                io,
                zest_bin_out,
                cc_one_path,
                out_z_dir,
                cfg.runs,
            );
            errdefer z_stats.deinit(gpa);
            var l_stats = try benchSingleTu(
                gpa,
                io,
                llvm_bin_out,
                cc_one_path,
                out_l_dir,
                cfg.runs,
            );
            errdefer l_stats.deinit(gpa);

            try single_results.append(gpa, .{
                .tu = tu,
                .zestssa = z_stats,
                .llvm = l_stats,
                .delta_pct = pctDelta(z_stats.median_s, l_stats.median_s),
            });
        }
    }

    var libs = try splitCsv(gpa, cfg.libs_csv);
    defer libs.deinit(gpa);

    var multi_lib_result: ?MultiLibComparison = null;
    defer if (multi_lib_result) |*m| m.deinit(gpa);

    if (libs.items.len > 0) {
        try out.print("Benchmarking libs {s} (-j {d})...\n", .{ cfg.libs_csv, cfg.jobs });
        try out.flush();

        const out_z_libs = try std.fs.path.join(gpa, &.{ work_dir, "out-z-libs" });
        defer gpa.free(out_z_libs);
        const out_l_libs = try std.fs.path.join(gpa, &.{ work_dir, "out-l-libs" });
        defer gpa.free(out_l_libs);

        var z_libs = try benchLibs(gpa, io, zest_bin_out, libs.items, out_z_libs, cfg.jobs);
        errdefer z_libs.deinit(gpa);
        var l_libs = try benchLibs(gpa, io, llvm_bin_out, libs.items, out_l_libs, cfg.jobs);
        errdefer l_libs.deinit(gpa);

        multi_lib_result = .{
            .libs = libs.items,
            .zestssa = z_libs,
            .llvm = l_libs,
            .delta_pct = pctDelta(z_libs.total_s, l_libs.total_s),
        };
    }

    const zest_rev = try gitRev(gpa, io, zest_root);
    defer gpa.free(zest_rev);
    const winnow_rev = try gitRev(gpa, io, winnow_root);
    defer gpa.free(winnow_rev);

    var ts_buf: [20]u8 = undefined;
    const timestamp = formatUtcIso8601Now(io, &ts_buf);

    try printSummaryReport(
        out,
        cfg,
        zest_rev,
        winnow_rev,
        zest_build_s,
        llvm_build_s,
        &zest_elf,
        &llvm_elf,
        single_results.items,
        if (multi_lib_result) |*m| m else null,
        &prev,
    );

    if (!cfg.no_save) {
        const line = try serializeHistoryRecord(
            gpa,
            timestamp,
            zest_rev,
            winnow_rev,
            cfg.jobs,
            cfg.cold_build,
            zest_build_s,
            llvm_build_s,
            &zest_elf,
            &llvm_elf,
            single_results.items,
            if (multi_lib_result) |*m| m else null,
        );
        defer gpa.free(line);

        try appendJsonlLine(io, history_path, line);
        try out.print("\nAppended benchmark record to {s}\n", .{history_path});
    }

    if (zest_elf.leaked_crt.items.len > 0) {
        try err_out.print(
            "WARNING: compiler_rt symbols leaked into .dynsym: ",
            .{},
        );
        try writeStringList(err_out, zest_elf.leaked_crt.items);
        try err_out.writeAll("\n");
        return 1;
    }

    return 0;
}

fn parseArgs(raw_args: []const [:0]const u8) !Config {
    var cfg: Config = .{};
    var i: usize = 1;
    while (i < raw_args.len) : (i += 1) {
        const arg: []const u8 = raw_args[i];
        if (std.mem.eql(u8, arg, "--help") or std.mem.eql(u8, arg, "-h")) {
            cfg.help = true;
            return cfg;
        } else if (std.mem.eql(u8, arg, "--zest-bin")) {
            i += 1;
            if (i >= raw_args.len) return error.MissingFlagValue;
            cfg.zest_bin = raw_args[i];
        } else if (std.mem.eql(u8, arg, "--zig-bin")) {
            i += 1;
            if (i >= raw_args.len) return error.MissingFlagValue;
            cfg.zig_bin = raw_args[i];
        } else if (std.mem.eql(u8, arg, "--jobs") or std.mem.eql(u8, arg, "-j")) {
            i += 1;
            if (i >= raw_args.len) return error.MissingFlagValue;
            cfg.jobs = try parsePositiveU32(raw_args[i]);
        } else if (std.mem.startsWith(u8, arg, "-j") and arg.len > 2) {
            cfg.jobs = try parsePositiveU32(arg[2..]);
        } else if (std.mem.startsWith(u8, arg, "--jobs=")) {
            cfg.jobs = try parsePositiveU32(arg["--jobs=".len..]);
        } else if (std.mem.eql(u8, arg, "--runs")) {
            i += 1;
            if (i >= raw_args.len) return error.MissingFlagValue;
            cfg.runs = try parsePositiveU32(raw_args[i]);
        } else if (std.mem.startsWith(u8, arg, "--runs=")) {
            cfg.runs = try parsePositiveU32(arg["--runs=".len..]);
        } else if (std.mem.eql(u8, arg, "--single")) {
            i += 1;
            if (i >= raw_args.len) return error.MissingFlagValue;
            cfg.single_csv = raw_args[i];
        } else if (std.mem.eql(u8, arg, "--libs")) {
            i += 1;
            if (i >= raw_args.len) return error.MissingFlagValue;
            cfg.libs_csv = raw_args[i];
        } else if (std.mem.eql(u8, arg, "--cold-build")) {
            cfg.cold_build = true;
        } else if (std.mem.eql(u8, arg, "--work-dir")) {
            i += 1;
            if (i >= raw_args.len) return error.MissingFlagValue;
            cfg.work_dir = raw_args[i];
        } else if (std.mem.eql(u8, arg, "--history")) {
            i += 1;
            if (i >= raw_args.len) return error.MissingFlagValue;
            cfg.history_path = raw_args[i];
        } else if (std.mem.eql(u8, arg, "--no-save")) {
            cfg.no_save = true;
        } else {
            return error.UnknownArgument;
        }
    }
    return cfg;
}

fn parsePositiveU32(text: []const u8) !u32 {
    const val = std.fmt.parseInt(u32, text, 10) catch return error.InvalidInteger;
    if (val == 0) return error.ZeroNotAllowed;
    return val;
}

fn printUsage(w: *std.Io.Writer) !void {
    try w.writeAll(
        \\Usage: winnow_vs_llvm [options]
        \\  --zest-bin <path>   Zest compiler binary (default: /home/phil/git/zest/zest-out/bin/zest)
        \\  --zig-bin <path>    Upstream Zig compiler binary (default: zig)
        \\  -j, --jobs <n>      Parallel jobs for build and multi-lib benchmark (default: 6)
        \\  --runs <n>          Runs per single-TU benchmark; median reported (default: 3)
        \\  --single <csv>      Harfbuzz single TUs (default: hb-static.cc,hb-subset.cc)
        \\  --libs <csv>        Platform/native libs (default: harfbuzz,libtesseract)
        \\  --cold-build        Use fresh local cache dirs to time cold builds
        \\  --work-dir <path>   Work dir (default: /home/phil/scratch/zest-work/winnow-bench)
        \\  --history <path>    History JSONL (default: benchmarks/winnow_vs_llvm_history.jsonl)
        \\  --no-save           Do not append result to history JSONL
        \\  -h, --help          Show this help text
        \\
    );
}

fn resolvePath(gpa: std.mem.Allocator, base_dir: []const u8, path: []const u8) ![]u8 {
    if (std.fs.path.isAbsolute(path)) {
        return std.fs.path.resolveAlloc(gpa, &.{path});
    }
    return std.fs.path.resolveAlloc(gpa, &.{ base_dir, path });
}

fn resolveExecutable(gpa: std.mem.Allocator, base_dir: []const u8, exe: []const u8) ![]u8 {
    if (std.mem.indexOfScalar(u8, exe, '/') != null) {
        return resolvePath(gpa, base_dir, exe);
    }
    return gpa.dupe(u8, exe);
}

fn splitCsv(gpa: std.mem.Allocator, csv: []const u8) !std.ArrayList([]const u8) {
    var list: std.ArrayList([]const u8) = .empty;
    errdefer list.deinit(gpa);
    var it = std.mem.splitScalar(u8, csv, ',');
    while (it.next()) |part| {
        const trimmed = std.mem.trim(u8, part, " \t\r\n");
        if (trimmed.len > 0) {
            try list.append(gpa, trimmed);
        }
    }
    return list;
}

fn elapsedSeconds(io: std.Io, start: std.Io.Timestamp) f64 {
    const end = std.Io.Clock.awake.now(io);
    const ns = start.durationTo(end).nanoseconds;
    if (ns <= 0) return 0.0;
    return @as(f64, @floatFromInt(ns)) / 1_000_000_000.0;
}

fn roundTo(val: f64, comptime decimals: u8) f64 {
    const scale = comptime std.math.pow(f64, 10.0, @as(f64, decimals));
    const rounded = @round(val * scale) / scale;
    return if (rounded == 0.0) 0.0 else rounded;
}

fn pctDelta(zest_val: f64, llvm_val: f64) f64 {
    if (llvm_val <= 0.0) return 0.0;
    return roundTo(((zest_val - llvm_val) / llvm_val) * 100.0, 2);
}

fn formatUtcIso8601Now(io: std.Io, buf: *[20]u8) []const u8 {
    const now = std.Io.Clock.real.now(io);
    const secs_i = now.toSeconds();
    const secs: u64 = if (secs_i >= 0) @intCast(secs_i) else 0;
    return formatUtcIso8601FromSecs(secs, buf);
}

fn formatUtcIso8601FromSecs(secs: u64, buf: *[20]u8) []const u8 {
    const epoch_secs: std.time.epoch.EpochSeconds = .{ .secs = secs };
    const epoch_day = epoch_secs.getEpochDay();
    const year_day = epoch_day.calculateYearDay();
    const month_day = year_day.calculateMonthDay();
    const day_secs = epoch_secs.getDaySeconds();

    const written = std.fmt.bufPrint(
        buf,
        "{d:0>4}-{d:0>2}-{d:0>2}T{d:0>2}:{d:0>2}:{d:0>2}Z",
        .{
            year_day.year,
            month_day.month.numeric(),
            @as(u8, month_day.day_index) + 1,
            day_secs.getHoursIntoDay(),
            day_secs.getMinutesIntoHour(),
            day_secs.getSecondsIntoMinute(),
        },
    ) catch unreachable;
    return written;
}

fn gitRev(gpa: std.mem.Allocator, io: std.Io, repo: []const u8) ![]u8 {
    const rev_res = std.process.run(gpa, io, .{
        .argv = &.{ "git", "-C", repo, "rev-parse", "--short", "HEAD" },
    }) catch {
        return gpa.dupe(u8, "unknown");
    };
    defer gpa.free(rev_res.stdout);
    defer gpa.free(rev_res.stderr);

    const rev_ok = switch (rev_res.term) {
        .exited => |code| code == 0,
        else => false,
    };
    if (!rev_ok) return gpa.dupe(u8, "unknown");

    const rev = std.mem.trim(u8, rev_res.stdout, " \t\r\n");
    if (rev.len == 0) return gpa.dupe(u8, "unknown");

    const status_res = std.process.run(gpa, io, .{
        .argv = &.{ "git", "-C", repo, "status", "--porcelain" },
    }) catch {
        return gpa.dupe(u8, rev);
    };
    defer gpa.free(status_res.stdout);
    defer gpa.free(status_res.stderr);

    const status_ok = switch (status_res.term) {
        .exited => |code| code == 0,
        else => false,
    };
    if (!status_ok) return gpa.dupe(u8, rev);

    const dirty = std.mem.trim(u8, status_res.stdout, " \t\r\n");
    if (dirty.len > 0) {
        return gpa.print("{s}-dirty", .{rev});
    }
    return gpa.dupe(u8, rev);
}

fn buildWinnow(
    gpa: std.mem.Allocator,
    io: std.Io,
    compiler: []const u8,
    jobs: u32,
    dest_bin: []const u8,
    cold_cache_dir: ?[]const u8,
) !f64 {
    const jobs_flag = try gpa.print("-j{d}", .{jobs});
    defer gpa.free(jobs_flag);

    var argv: std.ArrayList([]const u8) = .empty;
    defer argv.deinit(gpa);
    try argv.appendSlice(gpa, &.{ compiler, "build", jobs_flag, "-p", "zig-out", "-Doptimize=ReleaseFast" });

    if (cold_cache_dir) |cache_dir| {
        try std.Io.Dir.cwd().deleteTree(io, cache_dir);
        try argv.appendSlice(gpa, &.{ "--cache-dir", cache_dir });
    }

    const t0 = std.Io.Clock.awake.now(io);
    const res = try std.process.run(gpa, io, .{
        .argv = argv.items,
        .cwd = .{ .path = winnow_root },
    });
    const dt = elapsedSeconds(io, t0);
    defer gpa.free(res.stdout);
    defer gpa.free(res.stderr);

    const ok = switch (res.term) {
        .exited => |code| code == 0,
        else => false,
    };
    if (!ok) {
        const snippet_len = @min(res.stderr.len, 1000);
        std.log.err("Build failed ({s}):\n{s}", .{ compiler, res.stderr[0..snippet_len] });
        return error.BuildFailed;
    }

    const built_bin = winnow_root ++ "/zig-out/bin/winnow";
    try std.Io.Dir.cwd().copyFile(
        built_bin,
        .cwd(),
        dest_bin,
        io,
        .{ .replace = true, .make_path = false },
    );
    return dt;
}

/// Inspects an ELF64 binary directly on disk by reading only the ELF header,
/// section header table, `.shstrtab`, `.dynsym`, and its linked `.dynstr`.
/// Avoids loading multi-megabyte debug/code sections into memory.
fn inspectElfFile(gpa: std.mem.Allocator, io: std.Io, bin_path: []const u8) !ElfMetrics {
    var file = try std.Io.Dir.cwd().openFile(io, bin_path, .{});
    defer file.close(io);

    const file_bytes = try file.length(io);
    return inspectElfSource(gpa, .{
        .file = .{
            .file = file,
            .io = io,
            .length_bytes = file_bytes,
        },
    });
}

fn inspectElfSource(gpa: std.mem.Allocator, src: ElfSource) !ElfMetrics {
    if (src.totalLength() < @sizeOf(elf.Elf64.Ehdr)) return error.InvalidElf;

    var ehdr: elf.Elf64.Ehdr = undefined;
    try src.readExactInto(0, std.mem.asBytes(&ehdr));

    if (!std.mem.eql(u8, &ehdr.ident.magic, elf.MAGIC)) return error.InvalidElf;
    if (ehdr.ident.class != .@"64") return error.UnsupportedElfClass;
    if (ehdr.ident.data != .@"2LSB") return error.UnsupportedElfEndian;
    if (ehdr.shnum == 0 or ehdr.shoff == 0) return error.InvalidElf;
    if (ehdr.shentsize != @sizeOf(elf.Elf64.Shdr)) return error.InvalidElf;
    if (ehdr.shstrndx >= ehdr.shnum) return error.InvalidElf;

    const shdrs_byte_len = std.math.mul(usize, ehdr.shnum, @sizeOf(elf.Elf64.Shdr)) catch {
        return error.InvalidElf;
    };
    const shdrs_buf = try src.readAtAlloc(
        gpa,
        ehdr.shoff,
        shdrs_byte_len,
        .of(elf.Elf64.Shdr),
    );
    defer gpa.free(shdrs_buf);
    const shdrs = std.mem.bytesAsSlice(elf.Elf64.Shdr, shdrs_buf);

    const shstrtab_shdr = shdrs[ehdr.shstrndx];
    const shstrtab_size: usize = std.math.cast(usize, shstrtab_shdr.size) orelse {
        return error.InvalidElf;
    };
    const shstrtab = try src.readAtAlloc(gpa, shstrtab_shdr.offset, shstrtab_size, .of(u8));
    defer gpa.free(shstrtab);

    var metrics: ElfMetrics = .{
        .file_bytes = src.totalLength(),
        .text_bytes = 0,
        .dynsym_defined = 0,
        .leaked_crt = .empty,
    };
    errdefer metrics.deinit(gpa);

    for (shdrs) |shdr| {
        if (shdr.name < shstrtab.len) {
            const sec_name = std.mem.sliceTo(shstrtab[shdr.name..], 0);
            if (std.mem.eql(u8, sec_name, ".text")) {
                metrics.text_bytes = shdr.size;
            }
        }

        if (shdr.type == .DYNSYM) {
            if (shdr.link >= shdrs.len) return error.InvalidElf;
            if (shdr.size % @sizeOf(elf.Elf64.Sym) != 0) return error.InvalidElf;

            const dynstr_shdr = shdrs[shdr.link];
            const dynstr_size: usize = std.math.cast(usize, dynstr_shdr.size) orelse {
                return error.InvalidElf;
            };
            const dynstr = try src.readAtAlloc(gpa, dynstr_shdr.offset, dynstr_size, .of(u8));
            defer gpa.free(dynstr);

            const dynsym_size: usize = std.math.cast(usize, shdr.size) orelse {
                return error.InvalidElf;
            };
            const dynsym_buf = try src.readAtAlloc(
                gpa,
                shdr.offset,
                dynsym_size,
                .of(elf.Elf64.Sym),
            );
            defer gpa.free(dynsym_buf);
            const syms = std.mem.bytesAsSlice(elf.Elf64.Sym, dynsym_buf);

            for (syms) |sym| {
                if (sym.shndx == elf.SHN_UNDEF) continue;
                metrics.dynsym_defined += 1;

                if (sym.name >= dynstr.len) return error.InvalidElf;
                const raw_name = std.mem.sliceTo(dynstr[sym.name..], 0);
                const sym_name = if (std.mem.indexOfScalar(u8, raw_name, '@')) |at|
                    raw_name[0..at]
                else
                    raw_name;

                if (isForbiddenCrtSym(sym_name)) {
                    const duped = try gpa.dupe(u8, sym_name);
                    errdefer gpa.free(duped);
                    try metrics.leaked_crt.append(gpa, duped);
                }
            }
        }
    }

    std.mem.sort([]const u8, metrics.leaked_crt.items, {}, struct {
        fn lessThan(_: void, a: []const u8, b: []const u8) bool {
            return std.mem.order(u8, a, b) == .lt;
        }
    }.lessThan);

    return metrics;
}

fn isForbiddenCrtSym(name: []const u8) bool {
    for (forbidden_crt_syms) |forbidden| {
        if (std.mem.eql(u8, name, forbidden)) return true;
    }
    return false;
}

fn findCompileCommandEntry(entries: []const std.json.Value, tu: []const u8) ?std.json.Value {
    for (entries) |entry| {
        if (entry != .object) continue;
        const file_val = entry.object.get("file") orelse continue;
        if (file_val != .string) continue;
        if (std.mem.endsWith(u8, file_val.string, tu)) {
            return entry;
        }
    }
    return null;
}

fn writeSingleEntryCompileCommands(
    gpa: std.mem.Allocator,
    io: std.Io,
    path: []const u8,
    entry: std.json.Value,
) !void {
    var out_buf: std.Io.Writer.Allocating = .init(gpa);
    defer out_buf.deinit();

    var jw: std.json.Stringify = .{ .writer = &out_buf.writer };
    try jw.write(&[_]std.json.Value{entry});

    try std.Io.Dir.cwd().writeFile(io, .{
        .sub_path = path,
        .data = out_buf.written(),
    });
}

fn benchSingleTu(
    gpa: std.mem.Allocator,
    io: std.Io,
    bin_path: []const u8,
    cc_path: []const u8,
    out_dir: []const u8,
    runs: u32,
) !SingleTuStats {
    var raw_times = try gpa.alloc(f64, runs);
    errdefer gpa.free(raw_times);

    for (0..runs) |idx| {
        try std.Io.Dir.cwd().deleteTree(io, out_dir);
        try std.Io.Dir.cwd().createDirPath(io, out_dir);

        const t0 = std.Io.Clock.awake.now(io);
        const res = try std.process.run(gpa, io, .{
            .argv = &.{
                bin_path,
                "--compile-commands",
                cc_path,
                "--out-dir",
                out_dir,
                "-j",
                "1",
            },
        });
        const dt = elapsedSeconds(io, t0);
        defer gpa.free(res.stdout);
        defer gpa.free(res.stderr);

        const ok = switch (res.term) {
            .exited => |code| code == 0,
            else => false,
        };
        if (!ok) {
            const snippet_len = @min(res.stderr.len, 400);
            std.log.err("winnow failed on {s}: {s}", .{ cc_path, res.stderr[0..snippet_len] });
            return error.WinnowFailed;
        }
        raw_times[idx] = roundTo(dt, 4);
    }

    const stats = try computeRunStats(gpa, raw_times);
    return .{
        .median_s = stats.median_s,
        .min_s = stats.min_s,
        .runs_s = raw_times,
    };
}

const RunStatsSummary = struct {
    median_s: f64,
    min_s: f64,
};

fn computeRunStats(gpa: std.mem.Allocator, runs: []const f64) !RunStatsSummary {
    std.debug.assert(runs.len > 0);
    const sorted = try gpa.dupe(f64, runs);
    defer gpa.free(sorted);
    std.sort.pdq(f64, sorted, {}, std.sort.asc(f64));

    const mid = sorted.len / 2;
    const median = if (sorted.len % 2 == 1)
        sorted[mid]
    else
        (sorted[mid - 1] + sorted[mid]) / 2.0;

    return .{
        .median_s = roundTo(median, 4),
        .min_s = roundTo(sorted[0], 4),
    };
}

fn benchLibs(
    gpa: std.mem.Allocator,
    io: std.Io,
    bin_path: []const u8,
    libs: []const []const u8,
    out_dir: []const u8,
    jobs: u32,
) !MultiLibRun {
    try std.Io.Dir.cwd().deleteTree(io, out_dir);
    try std.Io.Dir.cwd().createDirPath(io, out_dir);

    const jobs_str = try gpa.print("{d}", .{jobs});
    defer gpa.free(jobs_str);

    const per_lib = try gpa.alloc(LibTiming, libs.len);
    errdefer gpa.free(per_lib);

    var total: f64 = 0.0;
    for (libs, 0..) |lib, idx| {
        const cc_path = try std.fs.path.join(gpa, &.{
            native_root,
            lib,
            "build-relwithdebinfo-x86_64-linux-gnu",
            "compile_commands.json",
        });
        defer gpa.free(cc_path);

        // Fail clearly if compile_commands.json does not exist.
        std.Io.Dir.cwd().access(io, cc_path, .{}) catch {
            std.log.err("Missing compile_commands.json for {s}: {s}", .{ lib, cc_path });
            return error.MissingCompileCommands;
        };

        const lib_out = try std.fs.path.join(gpa, &.{ out_dir, lib });
        defer gpa.free(lib_out);
        try std.Io.Dir.cwd().createDirPath(io, lib_out);

        const t0 = std.Io.Clock.awake.now(io);
        const res = try std.process.run(gpa, io, .{
            .argv = &.{
                bin_path,
                "--compile-commands",
                cc_path,
                "--out-dir",
                lib_out,
                "-j",
                jobs_str,
                "--keep-going",
            },
        });
        const dt = elapsedSeconds(io, t0);
        defer gpa.free(res.stdout);
        defer gpa.free(res.stderr);

        const ok = switch (res.term) {
            .exited => |code| code == 0,
            else => false,
        };
        if (!ok) {
            const snippet_len = @min(res.stderr.len, 400);
            std.log.err("winnow failed on {s}: {s}", .{ lib, res.stderr[0..snippet_len] });
            return error.WinnowFailed;
        }

        per_lib[idx] = .{
            .lib = lib,
            .seconds = roundTo(dt, 4),
        };
        total += dt;
    }

    return .{
        .total_s = roundTo(total, 4),
        .per_lib = per_lib,
    };
}

fn loadLastHistory(
    gpa: std.mem.Allocator,
    io: std.Io,
    history_path: []const u8,
) !PrevHistory {
    const content = std.Io.Dir.cwd().readFileAlloc(
        io,
        history_path,
        gpa,
        .limited(history_bytes_max),
    ) catch |err| switch (err) {
        error.FileNotFound => return .{},
        else => return err,
    };
    defer gpa.free(content);

    return parseLastHistorySlice(gpa, content);
}

fn parseLastHistorySlice(gpa: std.mem.Allocator, content: []const u8) !PrevHistory {
    var last_line: ?[]const u8 = null;
    var it = std.mem.splitScalar(u8, content, '\n');
    while (it.next()) |raw_line| {
        const trimmed = std.mem.trim(u8, raw_line, " \t\r");
        if (trimmed.len > 0) last_line = trimmed;
    }

    const line = last_line orelse return .{};

    var parsed = try std.json.parseFromSlice(std.json.Value, gpa, line, .{});
    defer parsed.deinit();
    if (parsed.value != .object) return .{};

    var prev: PrevHistory = .{};
    errdefer prev.deinit(gpa);

    if (parsed.value.object.get("single_tu")) |single_val| {
        if (single_val == .object) {
            var tu_it = single_val.object.iterator();
            while (tu_it.next()) |entry| {
                if (entry.value_ptr.* != .object) continue;
                const delta_val = entry.value_ptr.object.get("delta_pct") orelse continue;
                if (jsonNumberAsF64(delta_val)) |pct| {
                    const key_copy = try gpa.dupe(u8, entry.key_ptr.*);
                    errdefer gpa.free(key_copy);
                    try prev.single_deltas.put(gpa, key_copy, pct);
                }
            }
        }
    }

    if (parsed.value.object.get("multi_lib")) |multi_val| {
        if (multi_val == .object) {
            if (multi_val.object.get("delta_pct")) |delta_val| {
                prev.multi_lib_delta = jsonNumberAsF64(delta_val);
            }
        }
    }

    return prev;
}

fn jsonNumberAsF64(val: std.json.Value) ?f64 {
    return switch (val) {
        .float => |f| f,
        .integer => |n| @floatFromInt(n),
        else => null,
    };
}

fn printSummaryReport(
    out: *std.Io.Writer,
    cfg: Config,
    zest_rev: []const u8,
    winnow_rev: []const u8,
    zest_build_s: f64,
    llvm_build_s: f64,
    zest_elf: *const ElfMetrics,
    llvm_elf: *const ElfMetrics,
    single_results: []const SingleTuComparison,
    multi_lib: ?*const MultiLibComparison,
    prev: *const PrevHistory,
) !void {
    try out.writeAll("\n=== ZestSSA vs Zig+LLVM (-Ofast) on Winnow ===\n");
    try out.print(
        "Zest rev: {s} | Winnow rev: {s} | Jobs: {d}\n",
        .{ zest_rev, winnow_rev, cfg.jobs },
    );
    try out.print(
        "Build time: ZestSSA {d:.3}s vs LLVM {d:.3}s\n",
        .{ zest_build_s, llvm_build_s },
    );
    try out.print(
        "Binary size: ZestSSA {d:.1} MB ({d} B) vs LLVM {d:.1} MB ({d} B)\n",
        .{
            @as(f64, @floatFromInt(zest_elf.file_bytes)) / 1_000_000.0,
            zest_elf.file_bytes,
            @as(f64, @floatFromInt(llvm_elf.file_bytes)) / 1_000_000.0,
            llvm_elf.file_bytes,
        },
    );
    try out.print(
        ".text size: ZestSSA {d:.2} MB ({d} B) vs LLVM {d:.2} MB ({d} B)\n",
        .{
            @as(f64, @floatFromInt(zest_elf.text_bytes)) / 1_000_000.0,
            zest_elf.text_bytes,
            @as(f64, @floatFromInt(llvm_elf.text_bytes)) / 1_000_000.0,
            llvm_elf.text_bytes,
        },
    );
    try out.print("Defined .dynsym: ZestSSA {d} (leaked crt: {d} ", .{
        zest_elf.dynsym_defined,
        zest_elf.leaked_crt.items.len,
    });
    try writeStringList(out, zest_elf.leaked_crt.items);
    try out.print(") vs LLVM {d} (leaked crt: {d} ", .{
        llvm_elf.dynsym_defined,
        llvm_elf.leaked_crt.items.len,
    });
    try writeStringList(out, llvm_elf.leaked_crt.items);
    try out.writeAll(")\n");

    try out.writeAll("\n| Workload | ZestSSA | Zig+LLVM | Delta vs LLVM | vs Prev |\n");
    try out.writeAll("|---|---:|---:|---:|---:|\n");

    for (single_results) |r| {
        const delta = normalizeZero(r.delta_pct);
        try out.print(
            "| `{s}` (1 core, med/{d}) | {d:.3}s | {d:.3}s | **{s}{d:.2}%** | ",
            .{
                r.tu,
                cfg.runs,
                r.zestssa.median_s,
                r.llvm.median_s,
                signPrefix(delta),
                delta,
            },
        );
        if (prev.single_deltas.get(r.tu)) |prev_pct| {
            const diff = normalizeZero(roundTo(r.delta_pct - prev_pct, 2));
            try out.print("{s}{d:.2} pp |\n", .{ signPrefix(diff), diff });
        } else {
            try out.writeAll("- |\n");
        }
    }

    if (multi_lib) |m| {
        const delta = normalizeZero(m.delta_pct);
        try out.writeAll("| `");
        for (m.libs, 0..) |lib, idx| {
            if (idx > 0) try out.writeByte('+');
            try out.writeAll(lib);
        }
        try out.print(
            "` ({d} cores) | {d:.2}s | {d:.2}s | **{s}{d:.2}%** | ",
            .{
                cfg.jobs,
                m.zestssa.total_s,
                m.llvm.total_s,
                signPrefix(delta),
                delta,
            },
        );
        if (prev.multi_lib_delta) |prev_pct| {
            const diff = normalizeZero(roundTo(m.delta_pct - prev_pct, 2));
            try out.print("{s}{d:.2} pp |\n", .{ signPrefix(diff), diff });
        } else {
            try out.writeAll("- |\n");
        }
    }
}

fn signPrefix(val: f64) []const u8 {
    return if (val >= 0.0) "+" else "";
}

fn normalizeZero(val: f64) f64 {
    return if (val == 0.0) 0.0 else val;
}

fn writeStringList(w: *std.Io.Writer, items: []const []const u8) !void {
    try w.writeByte('[');
    for (items, 0..) |item, idx| {
        if (idx > 0) try w.writeAll(", ");
        try w.writeAll(item);
    }
    try w.writeByte(']');
}

fn writeJsonFixedFloat(jw: *std.json.Stringify, val: f64, comptime decimals: u8) !void {
    const safe = if (std.math.isFinite(val)) roundTo(val, decimals) else 0.0;
    switch (decimals) {
        2 => try jw.print("{d:.2}", .{safe}),
        3 => try jw.print("{d:.3}", .{safe}),
        4 => try jw.print("{d:.4}", .{safe}),
        else => @compileError("unsupported decimal precision"),
    }
}

fn serializeHistoryRecord(
    gpa: std.mem.Allocator,
    timestamp: []const u8,
    zest_rev: []const u8,
    winnow_rev: []const u8,
    jobs: u32,
    cold_build: bool,
    zest_build_s: f64,
    llvm_build_s: f64,
    zest_elf: *const ElfMetrics,
    llvm_elf: *const ElfMetrics,
    single_results: []const SingleTuComparison,
    multi_lib: ?*const MultiLibComparison,
) ![]u8 {
    var out_buf: std.Io.Writer.Allocating = .init(gpa);
    errdefer out_buf.deinit();

    var jw: std.json.Stringify = .{ .writer = &out_buf.writer };
    try jw.beginObject();

    try jw.objectField("timestamp");
    try jw.write(timestamp);

    try jw.objectField("zest_rev");
    try jw.write(zest_rev);

    try jw.objectField("winnow_rev");
    try jw.write(winnow_rev);

    try jw.objectField("jobs");
    try jw.write(jobs);

    try jw.objectField("cold_build");
    try jw.write(cold_build);

    try jw.objectField("build_s");
    try jw.beginObject();
    try jw.objectField("zestssa");
    try writeJsonFixedFloat(&jw, zest_build_s, 3);
    try jw.objectField("llvm");
    try writeJsonFixedFloat(&jw, llvm_build_s, 3);
    try jw.endObject();

    try jw.objectField("binary_bytes");
    try jw.beginObject();
    try jw.objectField("zestssa");
    try jw.write(zest_elf.file_bytes);
    try jw.objectField("llvm");
    try jw.write(llvm_elf.file_bytes);
    try jw.endObject();

    try jw.objectField("text_bytes");
    try jw.beginObject();
    try jw.objectField("zestssa");
    try jw.write(zest_elf.text_bytes);
    try jw.objectField("llvm");
    try jw.write(llvm_elf.text_bytes);
    try jw.endObject();

    try jw.objectField("dynsym_defined");
    try jw.beginObject();
    try jw.objectField("zestssa");
    try jw.write(zest_elf.dynsym_defined);
    try jw.objectField("llvm");
    try jw.write(llvm_elf.dynsym_defined);
    try jw.objectField("zestssa_leaked_crt");
    try jw.write(zest_elf.leaked_crt.items);
    try jw.objectField("llvm_leaked_crt");
    try jw.write(llvm_elf.leaked_crt.items);
    try jw.endObject();

    try jw.objectField("single_tu");
    try jw.beginObject();
    for (single_results) |r| {
        try jw.objectField(r.tu);
        try jw.beginObject();

        try jw.objectField("zestssa");
        try writeSingleTuStatsJson(&jw, r.zestssa);

        try jw.objectField("llvm");
        try writeSingleTuStatsJson(&jw, r.llvm);

        try jw.objectField("delta_pct");
        try writeJsonFixedFloat(&jw, r.delta_pct, 2);

        try jw.endObject();
    }
    try jw.endObject();

    try jw.objectField("multi_lib");
    try jw.beginObject();
    if (multi_lib) |m| {
        try jw.objectField("libs");
        try jw.write(m.libs);

        try jw.objectField("zestssa");
        try writeMultiLibRunJson(&jw, m.zestssa);

        try jw.objectField("llvm");
        try writeMultiLibRunJson(&jw, m.llvm);

        try jw.objectField("delta_pct");
        try writeJsonFixedFloat(&jw, m.delta_pct, 2);
    }
    try jw.endObject();

    try jw.endObject();
    try out_buf.writer.writeByte('\n');

    return out_buf.toOwnedSlice();
}

fn writeSingleTuStatsJson(jw: *std.json.Stringify, stats: SingleTuStats) !void {
    try jw.beginObject();
    try jw.objectField("median_s");
    try writeJsonFixedFloat(jw, stats.median_s, 4);
    try jw.objectField("min_s");
    try writeJsonFixedFloat(jw, stats.min_s, 4);
    try jw.objectField("runs_s");
    try jw.beginArray();
    for (stats.runs_s) |t| try writeJsonFixedFloat(jw, t, 4);
    try jw.endArray();
    try jw.endObject();
}

fn writeMultiLibRunJson(jw: *std.json.Stringify, run: MultiLibRun) !void {
    try jw.beginObject();
    try jw.objectField("total_s");
    try writeJsonFixedFloat(jw, run.total_s, 4);
    try jw.objectField("per_lib_s");
    try jw.beginObject();
    for (run.per_lib) |entry| {
        try jw.objectField(entry.lib);
        try writeJsonFixedFloat(jw, entry.seconds, 4);
    }
    try jw.endObject();
    try jw.endObject();
}

fn appendJsonlLine(io: std.Io, history_path: []const u8, line_with_nl: []const u8) !void {
    if (std.fs.path.dirname(history_path)) |parent_dir| {
        try std.Io.Dir.cwd().createDirPath(io, parent_dir);
    }

    var file = try std.Io.Dir.cwd().createFile(io, history_path, .{
        .read = true,
        .truncate = false,
    });
    defer file.close(io);

    const end_pos = try file.length(io);
    var write_offset = end_pos;
    if (end_pos > 0) {
        var last_byte: [1]u8 = undefined;
        const read_n = try file.readPositionalAll(io, &last_byte, end_pos - 1);
        if (read_n == 1 and last_byte[0] != '\n') {
            try file.writePositionalAll(io, "\n", write_offset);
            write_offset += 1;
        }
    }

    try file.writePositionalAll(io, line_with_nl, write_offset);
}

// ============================================================================
// Unit Tests
// ============================================================================

test "parseArgs defaults and flags" {
    const argv_defaults = [_][:0]const u8{"winnow_vs_llvm"};
    const cfg_default = try parseArgs(&argv_defaults);
    try std.testing.expectEqual(@as(u32, 6), cfg_default.jobs);
    try std.testing.expectEqual(@as(u32, 3), cfg_default.runs);
    try std.testing.expectEqualStrings("hb-static.cc,hb-subset.cc", cfg_default.single_csv);
    try std.testing.expectEqualStrings("harfbuzz,libtesseract", cfg_default.libs_csv);
    try std.testing.expect(!cfg_default.cold_build);
    try std.testing.expect(!cfg_default.no_save);

    const argv_custom = [_][:0]const u8{
        "winnow_vs_llvm",
        "-j4",
        "--runs",
        "1",
        "--single",
        "hb-static.cc",
        "--libs",
        "harfbuzz",
        "--cold-build",
        "--no-save",
        "--zest-bin",
        "/home/phil/scratch/zest",
    };
    const cfg_custom = try parseArgs(&argv_custom);
    try std.testing.expectEqual(@as(u32, 4), cfg_custom.jobs);
    try std.testing.expectEqual(@as(u32, 1), cfg_custom.runs);
    try std.testing.expectEqualStrings("hb-static.cc", cfg_custom.single_csv);
    try std.testing.expectEqualStrings("harfbuzz", cfg_custom.libs_csv);
    try std.testing.expect(cfg_custom.cold_build);
    try std.testing.expect(cfg_custom.no_save);
    try std.testing.expectEqualStrings("/home/phil/scratch/zest", cfg_custom.zest_bin);

    const argv_bad = [_][:0]const u8{ "winnow_vs_llvm", "--jobs", "0" };
    try std.testing.expectError(error.ZeroNotAllowed, parseArgs(&argv_bad));
}

test "computeRunStats and pctDelta" {
    const gpa = std.testing.allocator;
    const odd = [_]f64{ 4.7682, 4.6171, 4.6802 };
    const odd_stats = try computeRunStats(gpa, &odd);
    try std.testing.expectEqual(@as(f64, 4.6802), odd_stats.median_s);
    try std.testing.expectEqual(@as(f64, 4.6171), odd_stats.min_s);

    const even = [_]f64{ 2.0, 1.0, 4.0, 3.0 };
    const even_stats = try computeRunStats(gpa, &even);
    try std.testing.expectEqual(@as(f64, 2.5), even_stats.median_s);
    try std.testing.expectEqual(@as(f64, 1.0), even_stats.min_s);

    try std.testing.expectEqual(@as(f64, 0.56), pctDelta(1.8087, 1.7987));
    try std.testing.expectEqual(@as(f64, 0.0), pctDelta(1.0, 0.0));
}

test "formatUtcIso8601FromSecs" {
    var buf: [20]u8 = undefined;
    try std.testing.expectEqualStrings("1970-01-01T00:00:00Z", formatUtcIso8601FromSecs(0, &buf));
    try std.testing.expectEqualStrings(
        "2021-06-05T20:28:26Z",
        formatUtcIso8601FromSecs(1622924906, &buf),
    );
}

test "parseLastHistorySlice reads last non-empty JSONL record" {
    const gpa = std.testing.allocator;
    const sample =
        "{\"single_tu\":{\"hb-static.cc\":{\"delta_pct\":9.99}}," ++
        "\"multi_lib\":{\"delta_pct\":8.88}}\n\n" ++
        "{\"single_tu\":{\"hb-static.cc\":{\"delta_pct\":0.56}," ++
        "\"hb-subset.cc\":{\"delta_pct\":6.75}}," ++
        "\"multi_lib\":{\"delta_pct\":3.46}}\n";
    var prev = try parseLastHistorySlice(gpa, sample);
    defer prev.deinit(gpa);

    try std.testing.expectEqual(@as(?f64, 0.56), prev.single_deltas.get("hb-static.cc"));
    try std.testing.expectEqual(@as(?f64, 6.75), prev.single_deltas.get("hb-subset.cc"));
    try std.testing.expectEqual(@as(?f64, 3.46), prev.multi_lib_delta);
}

test "inspectElfSource extracts .text size, defined .dynsym count, and leaked crt symbols" {
    const gpa = std.testing.allocator;

    const shstrtab = "\x00.shstrtab\x00.text\x00.dynsym\x00.dynstr\x00";
    const dynstr = "\x00malloc\x00exported_fn\x00memcpy@GLIBC_2.2.5\x00bcmp\x00";

    const name_shstrtab: u32 = 1;
    const name_text: u32 = 11;
    const name_dynsym: u32 = 17;
    const name_dynstr: u32 = 25;

    const dynsym_entries = [_]elf.Elf64.Sym{
        // 0: null sym (UNDEF)
        .{
            .name = 0,
            .info = .{ .type = .NOTYPE, .bind = .LOCAL },
            .other = .{ .visibility = .DEFAULT },
            .shndx = elf.SHN_UNDEF,
            .value = 0,
            .size = 0,
        },
        // 1: undefined external sym (must NOT count as defined)
        .{
            .name = 1, // "malloc"
            .info = .{ .type = .FUNC, .bind = .GLOBAL },
            .other = .{ .visibility = .DEFAULT },
            .shndx = elf.SHN_UNDEF,
            .value = 0,
            .size = 0,
        },
        // 2: defined normal sym
        .{
            .name = 8, // "exported_fn"
            .info = .{ .type = .FUNC, .bind = .GLOBAL },
            .other = .{ .visibility = .DEFAULT },
            .shndx = 2,
            .value = 0x1000,
            .size = 16,
        },
        // 3: leaked compiler_rt with @version suffix
        .{
            .name = 20, // "memcpy@GLIBC_2.2.5"
            .info = .{ .type = .FUNC, .bind = .GLOBAL },
            .other = .{ .visibility = .DEFAULT },
            .shndx = 2,
            .value = 0x1020,
            .size = 32,
        },
        // 4: leaked compiler_rt without @version suffix
        .{
            .name = 39, // "bcmp"
            .info = .{ .type = .FUNC, .bind = .GLOBAL },
            .other = .{ .visibility = .DEFAULT },
            .shndx = 2,
            .value = 0x1040,
            .size = 16,
        },
    };

    var image: std.ArrayList(u8) = .empty;
    defer image.deinit(gpa);

    const ehdr_offset: u64 = 0;
    try image.resize(gpa, @sizeOf(elf.Elf64.Ehdr));

    const shstrtab_offset: u64 = image.items.len;
    try image.appendSlice(gpa, shstrtab);

    const dynstr_offset: u64 = image.items.len;
    try image.appendSlice(gpa, dynstr);

    while (image.items.len % 8 != 0) try image.append(gpa, 0);
    const dynsym_offset: u64 = image.items.len;
    try image.appendSlice(gpa, std.mem.sliceAsBytes(&dynsym_entries));

    while (image.items.len % 8 != 0) try image.append(gpa, 0);
    const shoff: u64 = image.items.len;

    const shdrs = [_]elf.Elf64.Shdr{
        // 0: NULL
        .{
            .name = 0,
            .type = .NULL,
            .flags = .{ .shf = .{} },
            .addr = 0,
            .offset = 0,
            .size = 0,
            .link = 0,
            .info = 0,
            .addralign = 0,
            .entsize = 0,
        },
        // 1: .shstrtab
        .{
            .name = name_shstrtab,
            .type = .STRTAB,
            .flags = .{ .shf = .{} },
            .addr = 0,
            .offset = shstrtab_offset,
            .size = shstrtab.len,
            .link = 0,
            .info = 0,
            .addralign = 1,
            .entsize = 0,
        },
        // 2: .text (size=12345; offset doesn't need real data since we only read shdr.size)
        .{
            .name = name_text,
            .type = .PROGBITS,
            .flags = .{ .shf = .{ .ALLOC = true, .EXECINSTR = true } },
            .addr = 0x1000,
            .offset = 0,
            .size = 12345,
            .link = 0,
            .info = 0,
            .addralign = 16,
            .entsize = 0,
        },
        // 3: .dynstr
        .{
            .name = name_dynstr,
            .type = .STRTAB,
            .flags = .{ .shf = .{ .ALLOC = true } },
            .addr = 0,
            .offset = dynstr_offset,
            .size = dynstr.len,
            .link = 0,
            .info = 0,
            .addralign = 1,
            .entsize = 0,
        },
        // 4: .dynsym (linked to .dynstr at index 3)
        .{
            .name = name_dynsym,
            .type = .DYNSYM,
            .flags = .{ .shf = .{ .ALLOC = true } },
            .addr = 0,
            .offset = dynsym_offset,
            .size = @sizeOf(@TypeOf(dynsym_entries)),
            .link = 3,
            .info = 1,
            .addralign = 8,
            .entsize = @sizeOf(elf.Elf64.Sym),
        },
    };

    try image.appendSlice(gpa, std.mem.sliceAsBytes(&shdrs));

    const ehdr: elf.Elf64.Ehdr = .{
        .ident = .{
            .class = .@"64",
            .data = .@"2LSB",
            .version = 1,
            .osabi = .NONE,
            .abiversion = 0,
        },
        .type = .DYN,
        .machine = .X86_64,
        .version = 1,
        .entry = 0,
        .phoff = 0,
        .shoff = shoff,
        .flags = @bitCast(@as(u32, 0)),
        .ehsize = @sizeOf(elf.Elf64.Ehdr),
        .phentsize = 0,
        .phnum = 0,
        .shentsize = @sizeOf(elf.Elf64.Shdr),
        .shnum = shdrs.len,
        .shstrndx = 1,
    };
    @memcpy(image.items[ehdr_offset..@sizeOf(elf.Elf64.Ehdr)], std.mem.asBytes(&ehdr));

    var metrics = try inspectElfSource(gpa, .{ .bytes = image.items });
    defer metrics.deinit(gpa);

    try std.testing.expectEqual(@as(u64, image.items.len), metrics.file_bytes);
    try std.testing.expectEqual(@as(u64, 12345), metrics.text_bytes);
    try std.testing.expectEqual(@as(u32, 3), metrics.dynsym_defined);
    try std.testing.expectEqual(@as(usize, 2), metrics.leaked_crt.items.len);
    try std.testing.expectEqualStrings("bcmp", metrics.leaked_crt.items[0]);
    try std.testing.expectEqualStrings("memcpy", metrics.leaked_crt.items[1]);
}

test "serializeHistoryRecord roundtrips through parseLastHistorySlice" {
    const gpa = std.testing.allocator;

    var zest_elf: ElfMetrics = .{
        .file_bytes = 58_000_000,
        .text_bytes = 15_000_000,
        .dynsym_defined = 25,
        .leaked_crt = .empty,
    };
    defer zest_elf.deinit(gpa);

    var llvm_elf: ElfMetrics = .{
        .file_bytes = 33_000_000,
        .text_bytes = 14_000_000,
        .dynsym_defined = 28,
        .leaked_crt = .empty,
    };
    defer llvm_elf.deinit(gpa);

    var z_runs = [_]f64{1.80};
    var l_runs = [_]f64{1.75};
    const single_items = [_]SingleTuComparison{
        .{
            .tu = "hb-static.cc",
            .zestssa = .{ .median_s = 1.80, .min_s = 1.80, .runs_s = &z_runs },
            .llvm = .{ .median_s = 1.75, .min_s = 1.75, .runs_s = &l_runs },
            .delta_pct = 2.86,
        },
    };
    const lib_names = [_][]const u8{"harfbuzz"};
    var z_lib_timings = [_]LibTiming{.{ .lib = "harfbuzz", .seconds = 6.50 }};
    var l_lib_timings = [_]LibTiming{.{ .lib = "harfbuzz", .seconds = 6.40 }};
    const multi: MultiLibComparison = .{
        .libs = &lib_names,
        .zestssa = .{ .total_s = 6.50, .per_lib = &z_lib_timings },
        .llvm = .{ .total_s = 6.40, .per_lib = &l_lib_timings },
        .delta_pct = 1.56,
    };

    const jsonl_line = try serializeHistoryRecord(
        gpa,
        "2026-12-16T17:30:00Z",
        "abc123",
        "def456",
        6,
        false,
        0.07,
        0.06,
        &zest_elf,
        &llvm_elf,
        &single_items,
        &multi,
    );
    defer gpa.free(jsonl_line);

    var parsed_prev = try parseLastHistorySlice(gpa, jsonl_line);
    defer parsed_prev.deinit(gpa);

    try std.testing.expectEqual(@as(?f64, 2.86), parsed_prev.single_deltas.get("hb-static.cc"));
    try std.testing.expectEqual(@as(?f64, 1.56), parsed_prev.multi_lib_delta);
}
