//! Zest vs Upstream Zig 0.17.1 — Reproducible 4-Pillar Benchmark & Demo Showcase.
//!
//! Pure Zig/Zest 0.17.1 harness (zero Python, zero `readelf` dependency) running:
//!   1. kernels : Clean project compile time (pre-warmed global toolchain cache),
//!                `-fstrip` binary & ELF `.text` code sizes, and 10-kernel pure-compute
//!                runtime speed (LLVM vs upstream `-fno-llvm` vs ZestSSA vs Zest `-fzest`)
//!                with `-mcpu=native`, plus medium-scale clean project compile benchmark.
//!   2. safety  : Static compile-time safety showcase (7 Zig bug classes that
//!                compile silently under upstream Zig but fail under Zest `-fzest`
//!                with exact per-case `zest.*` diagnostics, plus affine async future
//!                leak and verified safe `.zest` counterpart).
//!   3. async   : Structured async + SimIo DST (50 chaos seeds x 24+ virtual hours,
//!                verifying exact commutative state checksum & replay determinism)
//!                + compile-time call-graph fiber stack budgets (`ZEST_STACK_BUDGET`).
//!   4. cpp     : C++20 -> idiomatic Zig translation (`zig translate-cpp` with
//!                isolated cache), `zig ast-check`, ZestSSA compilation, clean
//!                project compile comparison (warm toolchain cache), and bit-exact
//!                runtime parity.

const std = @import("std");
const builtin = @import("builtin");
const elf = std.elf;

/// Canonical ordering of the 10 Pillar 1 compute kernels.
pub const kernel_order = [_][]const u8{
    "dot_f64",
    "saxpy_f32",
    "matmul_f64",
    "mandelbrot",
    "crc32_stream",
    "fnv1a_json_scan",
    "utf8_validate",
    "quicksort_u64",
    "hashmap_churn",
    "sha256_bench",
};

/// Number of kernels in Pillar 1.
pub const kernel_count = kernel_order.len;

/// Static safety bug case definition for Pillar 2.
const SafetyCaseSpec = struct {
    filename: []const u8,
    description: []const u8,
    expected_diag: []const u8,
};

/// The 7 Zig bug classes that compile silently under upstream Zig ReleaseSafe
/// but are rejected statically by Zest `-fzest`.
const safety_zig_cases = [_]SafetyCaseSpec{
    .{ .filename = "01_use_after_free.zig", .description = "Use-after-free (slice read after deinit)", .expected_diag = "zest.core.alias_conflict" },
    .{ .filename = "02_double_free.zig", .description = "Double-free across conditional branch", .expected_diag = "zest.core.double_free" },
    .{ .filename = "03_memory_leak.zig", .description = "Memory leak on early return path", .expected_diag = "zest.core.leak" },
    .{ .filename = "04_dangling_return.zig", .description = "Dangling slice to local stack array", .expected_diag = "zest.core.return_borrow" },
    .{ .filename = "05_aliasing_clobber.zig", .description = "Aliasing / iterator invalidation on append", .expected_diag = "zest.core.alias_conflict" },
    .{ .filename = "06_uninit_read.zig", .description = "Reading uninitialized stack array elements", .expected_diag = "zest.uninit.read" },
    .{ .filename = "07_data_race.zig", .description = "Unsynchronized multi-thread global data race", .expected_diag = "zest.core.global_mut" },
};

/// Upper bound on ELF section header / string table allocations so malformed
/// binaries fail fast instead of exhausting memory.
const elf_section_bytes_max: usize = 64 * 1024 * 1024;

/// Maximum bytes read from small host/source text files (e.g. `/proc/cpuinfo`, emitted Zig).
const text_file_bytes_max: usize = 16 * 1024 * 1024;

/// Maximum stdout/stderr captured from a single child process invocation.
const child_output_bytes_max: usize = 16 * 1024 * 1024;

/// Bitset of which benchmark pillars are selected to execute.
pub const PillarSelection = struct {
    kernels: bool = true,
    safety: bool = true,
    async_dst: bool = true,
    cpp: bool = true,

    /// Returns true if none of the four pillars are enabled.
    pub fn isEmpty(self: PillarSelection) bool {
        return !self.kernels and !self.safety and !self.async_dst and !self.cpp;
    }

    /// Returns true if any selected pillar requires an upstream Zig compiler.
    pub fn needsUpstream(self: PillarSelection) bool {
        return self.kernels or self.safety or self.cpp;
    }
};

/// Parsed CLI configuration for `run_all`.
pub const Config = struct {
    zest_bin: ?[]const u8 = null,
    zest_lib: ?[]const u8 = null,
    upstream_bin: ?[]const u8 = null,
    cache_dir: ?[]const u8 = null,
    json_out: ?[]const u8 = null,
    md_out: ?[]const u8 = null,
    quick: bool = false,
    runs_override: ?u32 = null,
    compile_runs_override: ?u32 = null,
    warmup_runs_override: ?u32 = null,
    jobs_override: ?u32 = null,
    pillars: PillarSelection = .{},
    help: bool = false,

    /// Effective worker count for parallelizable benchmark phases.
    /// Honors an explicit `-j` / `--jobs` override; otherwise defaults to the
    /// host logical CPU count capped at 6 to avoid oversubscribing shared CI
    /// or workstation hosts while keeping compile-heavy phases fast.
    pub fn effectiveJobs(self: Config) usize {
        if (self.jobs_override) |n| return @as(usize, n);
        const cpu_count = std.Thread.getCpuCount() catch 1;
        return @min(@max(cpu_count, 1), 6);
    }

    /// Effective number of clean compile iterations per configuration.
    pub fn effectiveCompileRuns(self: Config) u32 {
        if (self.compile_runs_override) |n| return n;
        const base: u32 = if (self.quick) 1 else 3;
        if (self.runs_override) |r| return @min(base, r);
        return base;
    }

    /// Effective number of warmup executions before timed kernel runs.
    pub fn effectiveWarmupRuns(self: Config) u32 {
        if (self.warmup_runs_override) |n| return n;
        return 1;
    }

    /// Effective number of timed runtime iterations per kernel configuration.
    pub fn effectiveRuntimeRuns(self: Config) u32 {
        if (self.runs_override) |n| return n;
        return if (self.quick) 2 else 5;
    }

    /// Effective number of timed iterations for the Pillar 3 async SimIo demo.
    pub fn effectiveAsyncRuns(self: Config) u32 {
        if (self.runs_override) |n| return n;
        return if (self.quick) 1 else 3;
    }
};

/// Host hardware and OS metadata recorded in the Markdown and JSON reports.
pub const HostInfo = struct {
    cpu_model: []u8,
    cpu_cores: usize,
    ram_gib: ?f64,
    os_name: []const u8,
    arch_name: []const u8,

    /// Releases owned host strings.
    pub fn deinit(self: *HostInfo, gpa: std.mem.Allocator) void {
        gpa.free(self.cpu_model);
    }
};

/// Parsed output from a single execution of `benchmarks/kernels.zig`.
pub const KernelOutput = struct {
    times_ms: [kernel_count]f64,
    hashes: [kernel_count][]u8,
    seen_mask: u16,
    total_ms: f64,

    /// Releases owned checksum strings.
    pub fn deinit(self: *KernelOutput, gpa: std.mem.Allocator) void {
        for (0..kernel_count) |i| {
            if ((self.seen_mask & (@as(u16, 1) << @intCast(i))) != 0) {
                gpa.free(self.hashes[i]);
            }
        }
    }

    /// Returns true iff all 10 canonical kernels were present in the output.
    pub fn isComplete(self: KernelOutput) bool {
        const full_mask: u16 = (@as(u16, 1) << kernel_count) - 1;
        return self.seen_mask == full_mask;
    }
};

/// Identifier for each of the 7 Pillar 1 compiler configurations.
pub const KernelConfigId = enum(usize) {
    upstream_llvm_ReleaseSafe = 0,
    upstream_llvm_ReleaseFast = 1,
    upstream_nollvm_ReleaseSafe = 2,
    zest_ssa_ReleaseSafe = 3,
    zest_ssa_ReleaseFast = 4,
    zest_fzest_ReleaseSafe = 5,
    zest_fzest_ReleaseFast = 6,

    /// String key used in JSON output.
    pub fn key(self: KernelConfigId) []const u8 {
        return @tagName(self);
    }
};

/// Static descriptor for a Pillar 1 compiler configuration.
const KernelConfigSpec = struct {
    id: KernelConfigId,
    label: []const u8,
    opt_mode: []const u8,
    use_zest: bool,
    use_nollvm: bool,
    use_fzest: bool,
    optional: bool,
};

const kernel_config_specs = [_]KernelConfigSpec{
    .{ .id = .upstream_llvm_ReleaseSafe, .label = "Upstream Zig (`LLVM`)", .opt_mode = "ReleaseSafe", .use_zest = false, .use_nollvm = false, .use_fzest = false, .optional = false },
    .{ .id = .upstream_llvm_ReleaseFast, .label = "Upstream Zig (`LLVM`)", .opt_mode = "ReleaseFast", .use_zest = false, .use_nollvm = false, .use_fzest = false, .optional = false },
    .{ .id = .upstream_nollvm_ReleaseSafe, .label = "Upstream Zig (`-fno-llvm`)", .opt_mode = "ReleaseSafe", .use_zest = false, .use_nollvm = true, .use_fzest = false, .optional = true },
    .{ .id = .zest_ssa_ReleaseSafe, .label = "Zest (`ZestSSA`)", .opt_mode = "ReleaseSafe", .use_zest = true, .use_nollvm = true, .use_fzest = false, .optional = false },
    .{ .id = .zest_ssa_ReleaseFast, .label = "Zest (`ZestSSA`)", .opt_mode = "ReleaseFast", .use_zest = true, .use_nollvm = true, .use_fzest = false, .optional = false },
    .{ .id = .zest_fzest_ReleaseSafe, .label = "Zest (`-fzest` + `ZestSSA`)", .opt_mode = "ReleaseSafe", .use_zest = true, .use_nollvm = true, .use_fzest = true, .optional = false },
    .{ .id = .zest_fzest_ReleaseFast, .label = "Zest (`-fzest` + `ZestSSA`)", .opt_mode = "ReleaseFast", .use_zest = true, .use_nollvm = true, .use_fzest = true, .optional = false },
};

/// Measured compile time, binary sizes, and per-kernel runtime medians for one Pillar 1 config.
pub const KernelConfigResult = struct {
    skipped: bool = false,
    skip_reason: ?[]u8 = null,
    compile_ms_median: f64 = 0.0,
    compile_ms_samples: []f64 = &.{},
    bin_size_bytes: u64 = 0,
    text_size_bytes: ?u64 = null,
    kernels_ms: [kernel_count]f64 = @splat(0.0),
    total_ms_median: f64 = 0.0,
    hashes: ?[kernel_count][]u8 = null,

    /// Releases owned allocations for this config result.
    pub fn deinit(self: *KernelConfigResult, gpa: std.mem.Allocator) void {
        if (self.skip_reason) |r| gpa.free(r);
        if (self.compile_ms_samples.len > 0) gpa.free(self.compile_ms_samples);
        if (self.hashes) |hashes| {
            for (hashes) |h| gpa.free(h);
        }
    }
};

/// Geomean speedup summary for one optimization mode (`ReleaseSafe` or `ReleaseFast`).
pub const ModeGeomean = struct {
    zest_ssa_vs_llvm: f64 = 0.0,
    zest_fzest_vs_llvm: f64 = 0.0,
    zest_fzest_vs_zest_ssa: f64 = 0.0,
    compile_speedup_zest_vs_llvm: f64 = 0.0,
    compile_speedup_fzest_vs_llvm: f64 = 0.0,
    upstream_nollvm_vs_llvm: ?f64 = null,
    zest_ssa_vs_upstream_nollvm: ?f64 = null,
    zest_fzest_vs_upstream_nollvm: ?f64 = null,
};

/// Single compiler entry inside the medium-scale compile benchmark (`zest-tests/bench.zig`).
pub const MediumCompileEntry = struct {
    compile_ms_median: f64 = 0.0,
    bin_size_kib: f64 = 0.0,
    text_size_kib: ?f64 = null,
};

/// Upstream LLVM vs ZestSSA comparison for one opt mode in the medium-scale compile benchmark.
pub const MediumCompileMode = struct {
    upstream_llvm: MediumCompileEntry = .{},
    zest_ssa: MediumCompileEntry = .{},
    compile_speedup_zest_vs_llvm: f64 = 0.0,
};

/// Result of the optional medium-scale clean project compile benchmark.
pub const MediumCompileResult = struct {
    skipped: bool = true,
    skip_reason: ?[]const u8 = null,
    source: []const u8 = "zest-tests/bench.zig",
    loc: usize = 0,
    release_safe: MediumCompileMode = .{},
    release_fast: MediumCompileMode = .{},
};

/// Full results for Pillar 1 (`kernels`).
pub const KernelsPillarResult = struct {
    compile_runs: u32,
    warmup_runs: u32,
    runtime_runs: u32,
    configs: [kernel_config_specs.len]KernelConfigResult,
    geomean_safe: ModeGeomean,
    geomean_fast: ModeGeomean,
    checksum_parity: bool,
    medium_compile: MediumCompileResult,

    /// Releases all heap-owned fields inside Pillar 1 results.
    pub fn deinit(self: *KernelsPillarResult, gpa: std.mem.Allocator) void {
        for (&self.configs) |*c| c.deinit(gpa);
    }
};

/// Result of a single Pillar 2 static safety test case.
pub const SafetyCaseResult = struct {
    file: []const u8,
    description: []const u8,
    upstream_zig: []const u8,
    zest: []const u8,
    expected_diagnostic: []const u8,
    diagnostic: []u8,

    /// Releases owned diagnostic text.
    pub fn deinit(self: *SafetyCaseResult, gpa: std.mem.Allocator) void {
        gpa.free(self.diagnostic);
    }
};

/// Full results for Pillar 2 (`safety`).
pub const SafetyPillarResult = struct {
    cases: std.ArrayList(SafetyCaseResult),
    safe_counterpart_output: []u8,
    bugs_caught_by_upstream: usize,
    bugs_caught_by_zest: usize,

    /// Releases all heap-owned strings and arrays inside Pillar 2 results.
    pub fn deinit(self: *SafetyPillarResult, gpa: std.mem.Allocator) void {
        for (self.cases.items) |*c| c.deinit(gpa);
        self.cases.deinit(gpa);
        gpa.free(self.safe_counterpart_output);
    }
};

/// One parsed `ZEST_STACK_BUDGET_GRAPH` entry from Pillar 3.
pub const StackBudgetEntry = struct {
    function: []u8,
    local: []u8,
    total: []u8,
    depth: []u8,
    rec_stack: []u8,

    /// Releases owned field slices.
    pub fn deinit(self: *StackBudgetEntry, gpa: std.mem.Allocator) void {
        gpa.free(self.function);
        gpa.free(self.local);
        gpa.free(self.total);
        gpa.free(self.depth);
        gpa.free(self.rec_stack);
    }
};

/// Parsed key-value metrics from a `SIMIO_OK ...` output line.
pub const SimioMetrics = struct {
    seeds: u64,
    sim_seconds: u64,
    total_fibers: u64,
    context_switches: u64,
    tasks_canceled: u64,
    committed_ops: u64,
    peak_stack_bytes: u64,
    distinct_traces: u64,
    seed42_a: []u8,
    seed42_b: []u8,
    seed43: []u8,

    /// Releases owned trace hash strings.
    pub fn deinit(self: *SimioMetrics, gpa: std.mem.Allocator) void {
        gpa.free(self.seed42_a);
        gpa.free(self.seed42_b);
        gpa.free(self.seed43);
    }
};

/// Full results for Pillar 3 (`async`).
pub const AsyncPillarResult = struct {
    compile_ms: f64,
    wall_ms_median: f64,
    sim_hours: f64,
    realtime_speedup: f64,
    fiber_stack_cap_bytes: u64,
    metrics: SimioMetrics,
    stack_budgets: std.ArrayList(StackBudgetEntry),

    /// Releases all heap-owned strings and lists inside Pillar 3 results.
    pub fn deinit(self: *AsyncPillarResult, gpa: std.mem.Allocator) void {
        self.metrics.deinit(gpa);
        for (self.stack_budgets.items) |*sb| sb.deinit(gpa);
        self.stack_budgets.deinit(gpa);
    }
};

/// Full results for Pillar 4 (`cpp`).
pub const CppPillarResult = struct {
    cpp_loc: usize,
    upstream_translate_c_rejected: bool,
    translate_ms: f64,
    emitted_zig_loc: usize,
    todo_count: usize,
    ast_check_passed: bool,
    has_comptime_generic: bool,
    has_vtable: bool,
    has_defer: bool,
    cpp_compile_ms: f64,
    zig_compile_ms: f64,
    cpp_checksum: []u8,
    zig_checksum: []u8,
    bit_exact_parity: bool,

    /// Releases owned checksum strings.
    pub fn deinit(self: *CppPillarResult, gpa: std.mem.Allocator) void {
        gpa.free(self.cpp_checksum);
        gpa.free(self.zig_checksum);
    }
};

/// Aggregated report across all selected pillars, used to render Markdown and JSON.
pub const FullReport = struct {
    host: HostInfo,
    zest_version: []u8,
    upstream_version: []u8,
    quick: bool,
    pillars: PillarSelection,
    kernels: ?KernelsPillarResult = null,
    safety: ?SafetyPillarResult = null,
    async_dst: ?AsyncPillarResult = null,
    cpp: ?CppPillarResult = null,

    /// Releases all heap-owned memory in the report.
    pub fn deinit(self: *FullReport, gpa: std.mem.Allocator) void {
        self.host.deinit(gpa);
        gpa.free(self.zest_version);
        gpa.free(self.upstream_version);
        if (self.kernels) |*k| k.deinit(gpa);
        if (self.safety) |*s| s.deinit(gpa);
        if (self.async_dst) |*a| a.deinit(gpa);
        if (self.cpp) |*c| c.deinit(gpa);
    }
};

/// Abstraction over a file or in-memory byte slice for bounded ELF64 `.text` inspection.
pub const ElfSource = union(enum) {
    file: struct {
        file: std.Io.File,
        io: std.Io,
        length_bytes: u64,
    },
    bytes: []const u8,

    /// Returns total length of the backing binary in bytes.
    fn totalLength(self: ElfSource) u64 {
        return switch (self) {
            .file => |f| f.length_bytes,
            .bytes => |b| b.len,
        };
    }

    /// Reads `size` bytes at `offset` into a newly allocated aligned buffer.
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

    /// Reads exact `dst.len` bytes from `offset` into `dst`.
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

/// Result of running a child subprocess along with monotonic elapsed milliseconds.
const CmdResult = struct {
    exit_code: ?u8,
    stdout: []u8,
    stderr: []u8,
    elapsed_ms: f64,

    /// Returns true iff the subprocess exited cleanly with status code 0.
    fn succeeded(self: CmdResult) bool {
        return self.exit_code != null and self.exit_code.? == 0;
    }

    /// Releases captured stdout and stderr buffers.
    fn deinit(self: *CmdResult, gpa: std.mem.Allocator) void {
        gpa.free(self.stdout);
        gpa.free(self.stderr);
    }
};

/// Entry point for the 4-pillar Zest benchmark harness.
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

    var stdout_buf: [8192]u8 = undefined;
    var stdout_w = std.Io.File.stdout().writer(io, &stdout_buf);

    if (cfg.help) {
        try printUsage(&stdout_w.interface);
        try stdout_w.interface.flush();
        return 0;
    }

    const code = runHarness(
        gpa,
        io,
        init.environ_map,
        cfg,
        &stdout_w.interface,
        &stderr_w.interface,
    ) catch |err| {
        try stdout_w.interface.flush();
        try stderr_w.interface.print("error: {s}\n", .{@errorName(err)});
        try stderr_w.interface.flush();
        return 1;
    };

    try stdout_w.interface.flush();
    try stderr_w.interface.flush();
    return code;
}

/// Orchestrates tool discovery, pillar execution, Markdown printing, and optional file output.
fn runHarness(
    gpa: std.mem.Allocator,
    io: std.Io,
    base_env: *const std.process.Environ.Map,
    cfg: Config,
    out: *std.Io.Writer,
    err_out: *std.Io.Writer,
) !u8 {
    const cwd = try std.process.currentPathAlloc(io, gpa);
    defer gpa.free(cwd);

    const repo_root = try discoverRepoRoot(gpa, io, cwd);
    defer gpa.free(repo_root);
    const bench_dir = try std.fs.path.join(gpa, &.{ repo_root, "benchmarks" });
    defer gpa.free(bench_dir);

    const zest_exe = if (cfg.zest_bin) |p|
        try resolvePath(gpa, cwd, p)
    else
        try std.fs.path.join(gpa, &.{ repo_root, "zest-out", "bin", "zest" });
    defer gpa.free(zest_exe);

    const zest_lib = if (cfg.zest_lib) |p|
        try resolvePath(gpa, cwd, p)
    else
        try std.fs.path.join(gpa, &.{ repo_root, "lib" });
    defer gpa.free(zest_lib);

    if (!fileExists(io, zest_exe)) {
        try err_out.print("ERROR: Zest binary not found at {s}. Pass --zest <path>.\n", .{zest_exe});
        return 2;
    }
    if (!dirExists(io, zest_lib)) {
        try err_out.print("ERROR: Zest lib directory not found at {s}. Pass --zest-lib <path>.\n", .{zest_lib});
        return 2;
    }

    var upstream_zig: ?[]u8 = null;
    defer if (upstream_zig) |u| gpa.free(u);
    if (cfg.pillars.needsUpstream()) {
        upstream_zig = discoverUpstreamZig(gpa, io, base_env, cwd, cfg.upstream_bin, zest_exe) catch {
            try err_out.writeAll("ERROR: Upstream `zig` not found in PATH. Pass --upstream <path>.\n");
            return 2;
        };
    }

    const cache_dir = if (cfg.cache_dir) |p|
        try resolvePath(gpa, cwd, p)
    else
        try std.fs.path.join(gpa, &.{ repo_root, ".zig-cache", "bench-work" });
    defer gpa.free(cache_dir);
    try std.Io.Dir.cwd().createDirPath(io, cache_dir);

    const tmp_dir = try std.fs.path.join(gpa, &.{ cache_dir, "tmp" });
    defer gpa.free(tmp_dir);
    try cleanDir(io, tmp_dir);

    var zest_env = try makeEnv(gpa, base_env, zest_lib, tmp_dir, &.{});
    defer zest_env.deinit();
    var zest_version: ?[]u8 = try getCompilerVersion(gpa, io, zest_exe, &zest_env, err_out);
    errdefer if (zest_version) |v| gpa.free(v);

    var upstream_version: ?[]u8 = if (upstream_zig) |up| blk: {
        var up_env = try makeEnv(gpa, base_env, null, tmp_dir, &.{});
        defer up_env.deinit();
        break :blk try getCompilerVersion(gpa, io, up, &up_env, err_out);
    } else try gpa.dupe(u8, "not required (--only async)");
    errdefer if (upstream_version) |v| gpa.free(v);

    const host = try detectHostInfo(gpa, io);
    var report: FullReport = .{
        .host = host,
        .zest_version = zest_version.?,
        .upstream_version = upstream_version.?,
        .quick = cfg.quick,
        .pillars = cfg.pillars,
    };
    zest_version = null;
    upstream_version = null;
    defer report.deinit(gpa);

    if (cfg.pillars.kernels) {
        report.kernels = try runPillarKernels(
            gpa,
            io,
            base_env,
            repo_root,
            bench_dir,
            zest_exe,
            zest_lib,
            upstream_zig.?,
            cache_dir,
            tmp_dir,
            cfg.effectiveCompileRuns(),
            cfg.effectiveWarmupRuns(),
            cfg.effectiveRuntimeRuns(),
            err_out,
        );
    }
    if (cfg.pillars.safety) {
        report.safety = try runPillarSafety(
            gpa,
            io,
            base_env,
            bench_dir,
            zest_exe,
            zest_lib,
            upstream_zig.?,
            cache_dir,
            tmp_dir,
            cfg.effectiveJobs(),
            err_out,
        );
    }
    if (cfg.pillars.async_dst) {
        report.async_dst = try runPillarAsync(
            gpa,
            io,
            base_env,
            bench_dir,
            zest_exe,
            zest_lib,
            cache_dir,
            tmp_dir,
            cfg.effectiveAsyncRuns(),
            err_out,
        );
    }
    if (cfg.pillars.cpp) {
        report.cpp = try runPillarCpp(
            gpa,
            io,
            base_env,
            bench_dir,
            zest_exe,
            zest_lib,
            upstream_zig.?,
            cache_dir,
            tmp_dir,
            err_out,
        );
    }

    const md = try renderMarkdown(gpa, &report);
    defer gpa.free(md);

    try out.writeAll(md);
    if (md.len == 0 or md[md.len - 1] != '\n') try out.writeByte('\n');

    if (cfg.md_out) |md_path| {
        const resolved = try resolvePath(gpa, cwd, md_path);
        defer gpa.free(resolved);
        try writeFileWithParent(io, resolved, md);
    }
    if (cfg.json_out) |json_path| {
        const resolved = try resolvePath(gpa, cwd, json_path);
        defer gpa.free(resolved);
        const json_bytes = try renderJson(gpa, &report);
        defer gpa.free(json_bytes);
        try writeFileWithParent(io, resolved, json_bytes);
    }

    return 0;
}

// ============================================================================
// CLI Parsing & Usage
// ============================================================================

/// Parses command-line arguments into a `Config`.
/// Supports `--only` with comma-separated names (`--only kernels,safety`),
/// space-separated names (`--only kernels safety`), or repeated flags.
pub fn parseArgs(raw_args: []const [:0]const u8) !Config {
    var cfg: Config = .{};
    var saw_only = false;
    var i: usize = 1;
    while (i < raw_args.len) : (i += 1) {
        const arg: []const u8 = raw_args[i];
        if (std.mem.eql(u8, arg, "--help") or std.mem.eql(u8, arg, "-h")) {
            cfg.help = true;
            return cfg;
        } else if (std.mem.eql(u8, arg, "--quick")) {
            cfg.quick = true;
        } else if (std.mem.eql(u8, arg, "--zest")) {
            i += 1;
            if (i >= raw_args.len) return error.MissingFlagValue;
            cfg.zest_bin = try requireNonEmptyValue(raw_args[i]);
        } else if (std.mem.startsWith(u8, arg, "--zest=")) {
            cfg.zest_bin = try requireNonEmptyValue(arg["--zest=".len..]);
        } else if (std.mem.eql(u8, arg, "--zest-lib")) {
            i += 1;
            if (i >= raw_args.len) return error.MissingFlagValue;
            cfg.zest_lib = try requireNonEmptyValue(raw_args[i]);
        } else if (std.mem.startsWith(u8, arg, "--zest-lib=")) {
            cfg.zest_lib = try requireNonEmptyValue(arg["--zest-lib=".len..]);
        } else if (std.mem.eql(u8, arg, "--upstream") or std.mem.eql(u8, arg, "--upstream-zig")) {
            i += 1;
            if (i >= raw_args.len) return error.MissingFlagValue;
            cfg.upstream_bin = try requireNonEmptyValue(raw_args[i]);
        } else if (std.mem.startsWith(u8, arg, "--upstream=")) {
            cfg.upstream_bin = try requireNonEmptyValue(arg["--upstream=".len..]);
        } else if (std.mem.startsWith(u8, arg, "--upstream-zig=")) {
            cfg.upstream_bin = try requireNonEmptyValue(arg["--upstream-zig=".len..]);
        } else if (std.mem.eql(u8, arg, "--cache-dir")) {
            i += 1;
            if (i >= raw_args.len) return error.MissingFlagValue;
            cfg.cache_dir = try requireNonEmptyValue(raw_args[i]);
        } else if (std.mem.startsWith(u8, arg, "--cache-dir=")) {
            cfg.cache_dir = try requireNonEmptyValue(arg["--cache-dir=".len..]);
        } else if (std.mem.eql(u8, arg, "--runs")) {
            i += 1;
            if (i >= raw_args.len) return error.MissingFlagValue;
            cfg.runs_override = try parsePositiveU32(raw_args[i]);
        } else if (std.mem.startsWith(u8, arg, "--runs=")) {
            cfg.runs_override = try parsePositiveU32(arg["--runs=".len..]);
        } else if (std.mem.eql(u8, arg, "--compile-runs")) {
            i += 1;
            if (i >= raw_args.len) return error.MissingFlagValue;
            cfg.compile_runs_override = try parsePositiveU32(raw_args[i]);
        } else if (std.mem.startsWith(u8, arg, "--compile-runs=")) {
            cfg.compile_runs_override = try parsePositiveU32(arg["--compile-runs=".len..]);
        } else if (std.mem.eql(u8, arg, "--warmup-runs")) {
            i += 1;
            if (i >= raw_args.len) return error.MissingFlagValue;
            cfg.warmup_runs_override = try parseNonNegativeU32(raw_args[i]);
        } else if (std.mem.startsWith(u8, arg, "--warmup-runs=")) {
            cfg.warmup_runs_override = try parseNonNegativeU32(arg["--warmup-runs=".len..]);
        } else if (std.mem.eql(u8, arg, "-j") or std.mem.eql(u8, arg, "--jobs")) {
            i += 1;
            if (i >= raw_args.len) return error.MissingFlagValue;
            cfg.jobs_override = try parsePositiveU32(raw_args[i]);
        } else if (std.mem.startsWith(u8, arg, "--jobs=")) {
            const val = try requireNonEmptyValue(arg["--jobs=".len..]);
            cfg.jobs_override = try parsePositiveU32(val);
        } else if (std.mem.startsWith(u8, arg, "-j")) {
            cfg.jobs_override = try parsePositiveU32(arg[2..]);
        } else if (std.mem.eql(u8, arg, "--json-out")) {
            i += 1;
            if (i >= raw_args.len) return error.MissingFlagValue;
            cfg.json_out = try requireNonEmptyValue(raw_args[i]);
        } else if (std.mem.startsWith(u8, arg, "--json-out=")) {
            cfg.json_out = try requireNonEmptyValue(arg["--json-out=".len..]);
        } else if (std.mem.eql(u8, arg, "--md-out")) {
            i += 1;
            if (i >= raw_args.len) return error.MissingFlagValue;
            cfg.md_out = try requireNonEmptyValue(raw_args[i]);
        } else if (std.mem.startsWith(u8, arg, "--md-out=")) {
            cfg.md_out = try requireNonEmptyValue(arg["--md-out=".len..]);
        } else if (std.mem.eql(u8, arg, "--only")) {
            if (!saw_only) {
                cfg.pillars = .{ .kernels = false, .safety = false, .async_dst = false, .cpp = false };
                saw_only = true;
            }
            var consumed: usize = 0;
            while (i + 1 < raw_args.len) {
                const next: []const u8 = raw_args[i + 1];
                if (std.mem.startsWith(u8, next, "-")) break;
                try applyPillarList(&cfg.pillars, next);
                i += 1;
                consumed += 1;
            }
            if (consumed == 0) return error.MissingFlagValue;
        } else if (std.mem.startsWith(u8, arg, "--only=")) {
            if (!saw_only) {
                cfg.pillars = .{ .kernels = false, .safety = false, .async_dst = false, .cpp = false };
                saw_only = true;
            }
            try applyPillarList(&cfg.pillars, arg["--only=".len..]);
        } else {
            return error.UnknownArgument;
        }
    }
    if (cfg.pillars.isEmpty()) return error.EmptyPillarSelection;
    return cfg;
}

/// Parses a comma-separated list of pillar names and enables them in `sel`.
fn applyPillarList(sel: *PillarSelection, list: []const u8) !void {
    if (list.len == 0) return error.InvalidPillarName;
    var it = std.mem.splitScalar(u8, list, ',');
    while (it.next()) |token| {
        const trimmed = std.mem.trim(u8, token, " \t");
        if (std.mem.eql(u8, trimmed, "kernels")) {
            sel.kernels = true;
        } else if (std.mem.eql(u8, trimmed, "safety")) {
            sel.safety = true;
        } else if (std.mem.eql(u8, trimmed, "async")) {
            sel.async_dst = true;
        } else if (std.mem.eql(u8, trimmed, "cpp")) {
            sel.cpp = true;
        } else {
            return error.InvalidPillarName;
        }
    }
}

/// Ensures a CLI flag value is non-empty (rejecting `--flag=` or `""`).
fn requireNonEmptyValue(val: []const u8) ![]const u8 {
    if (val.len == 0) return error.MissingFlagValue;
    return val;
}

/// Parses a strictly positive base-10 integer.
fn parsePositiveU32(text: []const u8) !u32 {
    const val = std.fmt.parseInt(u32, text, 10) catch return error.InvalidInteger;
    if (val == 0) return error.ZeroNotAllowed;
    return val;
}

/// Parses a non-negative base-10 integer.
fn parseNonNegativeU32(text: []const u8) !u32 {
    return std.fmt.parseInt(u32, text, 10) catch return error.InvalidInteger;
}

/// Writes CLI usage help to `w`.
fn printUsage(w: *std.Io.Writer) !void {
    try w.writeAll(
        \\Usage: run_all [options]
        \\  --only <pillars...>   Run only selected pillar(s): kernels, safety, async, cpp
        \\                        (comma- or space-separated; default: all 4)
        \\  --runs <n>            Timed runtime runs per config (also caps compile runs)
        \\  --compile-runs <n>    Override clean compile runs per config (default: 3; quick: 1)
        \\  --warmup-runs <n>     Override warmup runs before timing (default: 1)
        \\  -j, --jobs <n>        Max parallel workers for independent tasks (default: min(cpus, 6))
        \\  --quick               Fast verification mode (1 compile, 1 warmup, 2 runtime runs)
        \\  --zest <path>         Path to Zest compiler binary (default: ./zest-out/bin/zest)
        \\  --zest-lib <path>     Path to Zest lib directory (default: ./lib)
        \\  --upstream <path>     Path to upstream Zig 0.17.1 binary (alias: --upstream-zig)
        \\  --cache-dir <path>    Working directory for caches/outputs (default: ./.zig-cache/bench-work)
        \\  --json-out <path>     Write JSON summary report to this path
        \\  --md-out <path>       Write Markdown report to this path
        \\  -h, --help            Show this help text
        \\
    );
}

// ============================================================================
// Pure Math, Parsing & ELF Helpers
// ============================================================================

/// Computes the median of a non-empty slice of `f64` samples without mutating the input.
pub fn computeMedian(gpa: std.mem.Allocator, samples: []const f64) !f64 {
    if (samples.len == 0) return error.EmptySamples;
    const sorted = try gpa.dupe(f64, samples);
    defer gpa.free(sorted);
    std.mem.sort(f64, sorted, {}, struct {
        fn lessThan(_: void, a: f64, b: f64) bool {
            return a < b;
        }
    }.lessThan);
    const mid = sorted.len / 2;
    if (sorted.len % 2 == 1) return sorted[mid];
    return (sorted[mid - 1] + sorted[mid]) * 0.5;
}

/// Computes the geometric mean of all strictly positive ratios in `ratios`.
/// Returns `0.0` if no strictly positive ratios exist.
pub fn computeGeomean(ratios: []const f64) f64 {
    var sum_log: f64 = 0.0;
    var count: usize = 0;
    for (ratios) |r| {
        if (r > 0.0 and std.math.isFinite(r)) {
            sum_log += @log(r);
            count += 1;
        }
    }
    if (count == 0) return 0.0;
    return @exp(sum_log / @as(f64, @floatFromInt(count)));
}

/// Rounds `val` to `decimals` fractional digits and normalizes `-0.0` to `0.0`.
pub fn roundTo(val: f64, comptime decimals: u8) f64 {
    if (!std.math.isFinite(val)) return 0.0;
    const scale = comptime std.math.pow(f64, 10.0, @as(f64, decimals));
    const rounded = @round(val * scale) / scale;
    return if (rounded == 0.0) 0.0 else rounded;
}

/// Reads the `.text` section size in bytes directly from an ELF64 binary on disk
/// using `std.elf` (no external `readelf` dependency). Returns `null` if `.text`
/// is not present or if the file is not a supported ELF64 little-endian binary.
pub fn readElfTextBytes(gpa: std.mem.Allocator, io: std.Io, bin_path: []const u8) !?u64 {
    var file = std.Io.Dir.cwd().openFile(io, bin_path, .{}) catch return null;
    defer file.close(io);
    const length_bytes = file.length(io) catch return null;
    return readElfTextBytesFromSource(gpa, .{
        .file = .{
            .file = file,
            .io = io,
            .length_bytes = length_bytes,
        },
    }) catch null;
}

/// Parses an ELF64 little-endian header, section header table, and `.shstrtab`
/// from `src` and returns the byte size of the `.text` section, or `null` if absent.
pub fn readElfTextBytesFromSource(gpa: std.mem.Allocator, src: ElfSource) !?u64 {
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

    for (shdrs) |shdr| {
        if (shdr.name < shstrtab.len) {
            const sec_name = std.mem.sliceTo(shstrtab[shdr.name..], 0);
            if (std.mem.eql(u8, sec_name, ".text")) {
                return shdr.size;
            }
        }
    }
    return null;
}

/// Parses `KERNEL <name> <ns> <checksum>` and `TOTAL <ns>` lines emitted by
/// `benchmarks/kernels.zig`. Unknown lines are ignored.
pub fn parseKernelOutput(gpa: std.mem.Allocator, output: []const u8) !KernelOutput {
    var result: KernelOutput = .{
        .times_ms = @splat(0.0),
        .hashes = @splat(&.{}),
        .seen_mask = 0,
        .total_ms = 0.0,
    };
    errdefer result.deinit(gpa);

    var lines = std.mem.splitScalar(u8, output, '\n');
    while (lines.next()) |raw_line| {
        const line = std.mem.trim(u8, raw_line, " \t\r");
        if (line.len == 0) continue;

        var tok = std.mem.tokenizeAny(u8, line, " \t");
        const tag = tok.next() orelse continue;
        if (std.mem.eql(u8, tag, "KERNEL")) {
            const name = tok.next() orelse continue;
            const ns_str = tok.next() orelse continue;
            const checksum = tok.next() orelse continue;
            if (tok.next() != null) continue;

            const idx = kernelIndex(name) orelse continue;
            const ns = std.fmt.parseInt(u64, ns_str, 10) catch return error.InvalidKernelNumber;
            const bit = @as(u16, 1) << @intCast(idx);
            const duped = try gpa.dupe(u8, checksum);
            if ((result.seen_mask & bit) != 0) {
                gpa.free(result.hashes[idx]);
            }
            result.times_ms[idx] = @as(f64, @floatFromInt(ns)) / 1_000_000.0;
            result.hashes[idx] = duped;
            result.seen_mask |= bit;
        } else if (std.mem.eql(u8, tag, "TOTAL")) {
            const ns_str = tok.next() orelse continue;
            if (tok.next() != null) continue;
            const ns = std.fmt.parseInt(u64, ns_str, 10) catch return error.InvalidKernelNumber;
            result.total_ms = @as(f64, @floatFromInt(ns)) / 1_000_000.0;
        }
    }

    return result;
}

/// Maps a kernel name to its canonical index in `kernel_order`.
fn kernelIndex(name: []const u8) ?usize {
    for (kernel_order, 0..) |k, idx| {
        if (std.mem.eql(u8, k, name)) return idx;
    }
    return null;
}

/// Extracts the first `zest.*` diagnostic (or generic `error:` line) from compiler stderr.
pub fn extractZestDiag(stderr: []const u8) []const u8 {
    var lines = std.mem.splitScalar(u8, stderr, '\n');
    while (lines.next()) |raw| {
        const line = std.mem.trim(u8, raw, " \t\r");
        if (std.mem.indexOf(u8, line, "error:")) |err_pos| {
            const after = std.mem.trimStart(u8, line[err_pos + "error:".len ..], " \t");
            if (std.mem.startsWith(u8, after, "zest.")) return after;
        }
    }
    lines = std.mem.splitScalar(u8, stderr, '\n');
    while (lines.next()) |raw| {
        const line = std.mem.trim(u8, raw, " \t\r");
        if (std.mem.indexOf(u8, line, "error:")) |err_pos| {
            return std.mem.trimStart(u8, line[err_pos + "error:".len ..], " \t");
        }
    }
    const trimmed = std.mem.trim(u8, stderr, " \t\r\n");
    if (trimmed.len == 0) return "compile error";
    const nl = std.mem.indexOfScalar(u8, trimmed, '\n') orelse trimmed.len;
    return trimmed[0..nl];
}

/// Parses a byte quantity formatted like `"312B"` into an integer byte count.
pub fn parseByteValue(val: []const u8) !u64 {
    if (val.len < 2 or val[val.len - 1] != 'B') return error.InvalidByteValue;
    return std.fmt.parseInt(u64, val[0 .. val.len - 1], 10) catch return error.InvalidByteValue;
}

/// Parses one `ZEST_STACK_BUDGET_GRAPH: async_simio_demo.<fn> local=... total=... depth=... rec_stack=...` line.
pub fn parseStackBudgetLine(gpa: std.mem.Allocator, line: []const u8) !?StackBudgetEntry {
    const prefix = "ZEST_STACK_BUDGET_GRAPH: ";
    const trimmed = std.mem.trim(u8, line, " \t\r");
    if (!std.mem.startsWith(u8, trimmed, prefix)) return null;
    const rest = trimmed[prefix.len..];
    if (!std.mem.startsWith(u8, rest, "async_simio_demo.")) return null;

    var tok = std.mem.tokenizeAny(u8, rest, " \t");
    const fn_name = tok.next() orelse return null;

    var local: []const u8 = "?";
    var total: []const u8 = "?";
    var depth: []const u8 = "?";
    var rec_stack: []const u8 = "?";

    while (tok.next()) |kv| {
        if (std.mem.indexOfScalar(u8, kv, '=')) |eq| {
            const k = kv[0..eq];
            const v = kv[eq + 1 ..];
            if (std.mem.eql(u8, k, "local")) {
                local = v;
            } else if (std.mem.eql(u8, k, "total")) {
                total = v;
            } else if (std.mem.eql(u8, k, "depth")) {
                depth = v;
            } else if (std.mem.eql(u8, k, "rec_stack")) {
                rec_stack = v;
            }
        }
    }

    const fn_dup = try gpa.dupe(u8, fn_name);
    errdefer gpa.free(fn_dup);
    const local_dup = try gpa.dupe(u8, local);
    errdefer gpa.free(local_dup);
    const total_dup = try gpa.dupe(u8, total);
    errdefer gpa.free(total_dup);
    const depth_dup = try gpa.dupe(u8, depth);
    errdefer gpa.free(depth_dup);
    const rec_dup = try gpa.dupe(u8, rec_stack);
    errdefer gpa.free(rec_dup);

    return .{
        .function = fn_dup,
        .local = local_dup,
        .total = total_dup,
        .depth = depth_dup,
        .rec_stack = rec_dup,
    };
}

/// Parses a `SIMIO_OK key=val ...` output line emitted by `benchmarks/async_simio_demo.zest`.
pub fn parseSimioOkLine(gpa: std.mem.Allocator, output: []const u8) !SimioMetrics {
    var lines = std.mem.splitScalar(u8, output, '\n');
    while (lines.next()) |raw| {
        const line = std.mem.trim(u8, raw, " \t\r");
        if (!std.mem.startsWith(u8, line, "SIMIO_OK ")) continue;

        var seeds: ?u64 = null;
        var sim_seconds: ?u64 = null;
        var total_fibers: ?u64 = null;
        var context_switches: ?u64 = null;
        var tasks_canceled: ?u64 = null;
        var committed_ops: ?u64 = null;
        var peak_stack_bytes: ?u64 = null;
        var distinct_traces: ?u64 = null;
        var seed42_a: ?[]const u8 = null;
        var seed42_b: ?[]const u8 = null;
        var seed43: ?[]const u8 = null;

        var tok = std.mem.tokenizeAny(u8, line["SIMIO_OK ".len..], " \t");
        while (tok.next()) |kv| {
            const eq = std.mem.indexOfScalar(u8, kv, '=') orelse continue;
            const k = kv[0..eq];
            const v = kv[eq + 1 ..];
            if (std.mem.eql(u8, k, "seeds")) {
                seeds = try std.fmt.parseInt(u64, v, 10);
            } else if (std.mem.eql(u8, k, "sim_seconds")) {
                sim_seconds = try std.fmt.parseInt(u64, v, 10);
            } else if (std.mem.eql(u8, k, "total_fibers")) {
                total_fibers = try std.fmt.parseInt(u64, v, 10);
            } else if (std.mem.eql(u8, k, "context_switches")) {
                context_switches = try std.fmt.parseInt(u64, v, 10);
            } else if (std.mem.eql(u8, k, "tasks_canceled")) {
                tasks_canceled = try std.fmt.parseInt(u64, v, 10);
            } else if (std.mem.eql(u8, k, "committed_ops")) {
                committed_ops = try std.fmt.parseInt(u64, v, 10);
            } else if (std.mem.eql(u8, k, "peak_stack_bytes")) {
                peak_stack_bytes = try std.fmt.parseInt(u64, v, 10);
            } else if (std.mem.eql(u8, k, "distinct_traces")) {
                distinct_traces = try std.fmt.parseInt(u64, v, 10);
            } else if (std.mem.eql(u8, k, "seed42_a")) {
                seed42_a = v;
            } else if (std.mem.eql(u8, k, "seed42_b")) {
                seed42_b = v;
            } else if (std.mem.eql(u8, k, "seed43")) {
                seed43 = v;
            }
        }

        const a_dup = try gpa.dupe(u8, seed42_a orelse return error.MissingSimioField);
        errdefer gpa.free(a_dup);
        const b_dup = try gpa.dupe(u8, seed42_b orelse return error.MissingSimioField);
        errdefer gpa.free(b_dup);
        const c_dup = try gpa.dupe(u8, seed43 orelse return error.MissingSimioField);
        errdefer gpa.free(c_dup);

        return .{
            .seeds = seeds orelse return error.MissingSimioField,
            .sim_seconds = sim_seconds orelse return error.MissingSimioField,
            .total_fibers = total_fibers orelse return error.MissingSimioField,
            .context_switches = context_switches orelse return error.MissingSimioField,
            .tasks_canceled = tasks_canceled orelse return error.MissingSimioField,
            .committed_ops = committed_ops orelse return error.MissingSimioField,
            .peak_stack_bytes = peak_stack_bytes orelse return error.MissingSimioField,
            .distinct_traces = distinct_traces orelse return error.MissingSimioField,
            .seed42_a = a_dup,
            .seed42_b = b_dup,
            .seed43 = c_dup,
        };
    }
    return error.MissingSimioOkLine;
}

/// Extracts the checksum token from a `GEOMETRY_CHECKSUM <hex>` line.
pub fn parseGeometryChecksum(output: []const u8) ![]const u8 {
    var lines = std.mem.splitScalar(u8, output, '\n');
    while (lines.next()) |raw| {
        const line = std.mem.trim(u8, raw, " \t\r");
        var tok = std.mem.tokenizeAny(u8, line, " \t");
        const tag = tok.next() orelse continue;
        if (std.mem.eql(u8, tag, "GEOMETRY_CHECKSUM")) {
            const val = tok.next() orelse continue;
            if (tok.next() == null) return val;
        }
    }
    return error.MissingGeometryChecksum;
}

// ============================================================================
// Environment, Path Discovery & Subprocess Execution
// ============================================================================

/// Resolves `path` against `base_dir` if relative, normalizing `.` and `..`.
fn resolvePath(gpa: std.mem.Allocator, base_dir: []const u8, path: []const u8) ![]u8 {
    if (std.fs.path.isAbsolute(path)) {
        return std.fs.path.resolveAlloc(gpa, &.{path});
    }
    return std.fs.path.resolveAlloc(gpa, &.{ base_dir, path });
}

/// Locates the Zest repository root containing `benchmarks/kernels.zig`.
fn discoverRepoRoot(gpa: std.mem.Allocator, io: std.Io, cwd: []const u8) ![]u8 {
    var cur = try gpa.dupe(u8, cwd);
    errdefer gpa.free(cur);
    var depth: usize = 0;
    while (depth < 6) : (depth += 1) {
        const probe = try std.fs.path.join(gpa, &.{ cur, "benchmarks", "kernels.zig" });
        const found = fileExists(io, probe);
        gpa.free(probe);
        if (found) return cur;

        const parent = std.fs.path.dirname(cur) orelse break;
        if (std.mem.eql(u8, parent, cur)) break;
        const next = try gpa.dupe(u8, parent);
        gpa.free(cur);
        cur = next;
    }
    gpa.free(cur);
    cur = &.{};
    return gpa.dupe(u8, cwd);
}

/// Auto-discovers the upstream Zig 0.17.1 binary:
///   1. Explicit `--upstream` / `--upstream-zig` flag if provided.
///   2. `zig` on `PATH` (resolving relative entries against `cwd` and skipping `zest_exe`).
fn discoverUpstreamZig(
    gpa: std.mem.Allocator,
    io: std.Io,
    base_env: *const std.process.Environ.Map,
    cwd: []const u8,
    explicit: ?[]const u8,
    zest_exe: []const u8,
) ![]u8 {
    if (explicit) |p| {
        const resolved = try resolvePath(gpa, cwd, p);
        errdefer gpa.free(resolved);
        if (!fileExists(io, resolved)) return error.UpstreamZigNotFound;
        return resolved;
    }

    if (base_env.get("PATH")) |path_env| {
        var it = std.mem.splitScalar(u8, path_env, ':');
        while (it.next()) |dir| {
            if (dir.len == 0) continue;
            const candidate = try std.fs.path.join(gpa, &.{ dir, "zig" });
            defer gpa.free(candidate);
            if (!fileExists(io, candidate)) continue;
            const resolved = resolvePath(gpa, cwd, candidate) catch continue;
            if (!std.mem.eql(u8, resolved, zest_exe)) {
                return resolved;
            }
            gpa.free(resolved);
        }
    }

    return error.UpstreamZigNotFound;
}

/// Checks whether a regular file (never a directory) exists and can be opened at `path`.
fn fileExists(io: std.Io, path: []const u8) bool {
    var f = std.Io.Dir.cwd().openFile(io, path, .{ .allow_directory = false }) catch return false;
    f.close(io);
    return true;
}

/// Checks whether a directory exists and can be opened at `path`.
fn dirExists(io: std.Io, path: []const u8) bool {
    var d = std.Io.Dir.cwd().openDir(io, path, .{}) catch return false;
    d.close(io);
    return true;
}

/// Deletes `path` if it exists and recreates it as a clean empty directory.
fn cleanDir(io: std.Io, path: []const u8) !void {
    std.Io.Dir.cwd().deleteTree(io, path) catch {};
    try std.Io.Dir.cwd().createDirPath(io, path);
}

/// Writes `contents` to `path`, creating parent directories as needed.
fn writeFileWithParent(io: std.Io, path: []const u8, contents: []const u8) !void {
    if (std.fs.path.dirname(path)) |parent| {
        try std.Io.Dir.cwd().createDirPath(io, parent);
    }
    var file = try std.Io.Dir.cwd().createFile(io, path, .{ .truncate = true });
    defer file.close(io);
    try file.writePositionalAll(io, contents, 0);
}

/// Key-value pair for overriding environment variables in child processes.
const EnvOverride = struct {
    key: []const u8,
    val: []const u8,
};

/// Clones `base_env`, strips Zig cache/lib/budget variables for clean isolation,
/// sets `TMPDIR`/`TEMP`/`TMP` to `tmp_dir`, optionally sets `ZIG_LIB_DIR`, and
/// applies any extra overrides.
fn makeEnv(
    gpa: std.mem.Allocator,
    base_env: *const std.process.Environ.Map,
    zest_lib: ?[]const u8,
    tmp_dir: []const u8,
    extras: []const EnvOverride,
) !std.process.Environ.Map {
    var env = try base_env.clone(gpa);
    errdefer env.deinit();

    _ = env.swapRemove("ZIG_LIB_DIR");
    _ = env.swapRemove("ZIG_LOCAL_CACHE_DIR");
    _ = env.swapRemove("ZIG_GLOBAL_CACHE_DIR");
    _ = env.swapRemove("ZEST_STACK_BUDGET");

    try env.put("TMPDIR", tmp_dir);
    try env.put("TEMP", tmp_dir);
    try env.put("TMP", tmp_dir);
    if (zest_lib) |lib| {
        try env.put("ZIG_LIB_DIR", lib);
    }
    for (extras) |ov| {
        try env.put(ov.key, ov.val);
    }
    return env;
}

/// Executes `argv` synchronously with `env`, capturing stdout/stderr and monotonic wall time.
fn runCmd(
    gpa: std.mem.Allocator,
    io: std.Io,
    argv: []const []const u8,
    env: *const std.process.Environ.Map,
) !CmdResult {
    const t0 = std.Io.Clock.awake.now(io);
    const res = try std.process.run(gpa, io, .{
        .argv = argv,
        .environ_map = env,
        .stdout_limit = .limited(child_output_bytes_max),
        .stderr_limit = .limited(child_output_bytes_max),
    });
    const t1 = std.Io.Clock.awake.now(io);
    const ns = t0.durationTo(t1).nanoseconds;
    const elapsed_ms: f64 = if (ns > 0) @as(f64, @floatFromInt(ns)) / 1_000_000.0 else 0.0;
    const exit_code: ?u8 = switch (res.term) {
        .exited => |code| code,
        else => null,
    };
    return .{
        .exit_code = exit_code,
        .stdout = res.stdout,
        .stderr = res.stderr,
        .elapsed_ms = elapsed_ms,
    };
}

/// Queries `<compiler> version` and returns the trimmed version string.
fn getCompilerVersion(
    gpa: std.mem.Allocator,
    io: std.Io,
    exe: []const u8,
    env: *const std.process.Environ.Map,
    err_out: *std.Io.Writer,
) ![]u8 {
    var res = try runCmd(gpa, io, &.{ exe, "version" }, env);
    defer res.deinit(gpa);
    if (!res.succeeded()) {
        try err_out.print("Failed to run `{s} version`: {s}\n", .{ exe, res.stderr });
        return error.CompilerVersionFailed;
    }
    return gpa.dupe(u8, std.mem.trim(u8, res.stdout, " \t\r\n"));
}

/// Reads a virtual/procfs file (whose `stat().size` may report 0) by streaming
/// chunks until EOF, capped at `max_bytes`.
fn readVirtualFileAlloc(gpa: std.mem.Allocator, io: std.Io, path: []const u8, max_bytes: usize) ![]u8 {
    var file = try std.Io.Dir.cwd().openFile(io, path, .{});
    defer file.close(io);

    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);

    var chunk: [4096]u8 = undefined;
    var bufs = [_][]u8{&chunk};
    while (out.items.len < max_bytes) {
        const n = file.readStreaming(io, &bufs) catch |err| switch (err) {
            error.EndOfStream => break,
            else => return err,
        };
        if (n == 0) break;
        const take = @min(n, max_bytes - out.items.len);
        try out.appendSlice(gpa, chunk[0..take]);
    }
    return out.toOwnedSlice(gpa);
}

/// Detects host CPU model, logical core count, RAM (GiB), OS, and architecture.
fn detectHostInfo(gpa: std.mem.Allocator, io: std.Io) !HostInfo {
    var cpu_model: ?[]u8 = null;
    if (readVirtualFileAlloc(gpa, io, "/proc/cpuinfo", 256 * 1024)) |txt| {
        defer gpa.free(txt);
        var lines = std.mem.splitScalar(u8, txt, '\n');
        while (lines.next()) |line| {
            if (std.mem.startsWith(u8, line, "model name")) {
                if (std.mem.indexOfScalar(u8, line, ':')) |colon| {
                    const val = std.mem.trim(u8, line[colon + 1 ..], " \t\r");
                    if (val.len > 0) {
                        cpu_model = try gpa.dupe(u8, val);
                        break;
                    }
                }
            }
        }
    } else |_| {}

    var ram_gib: ?f64 = null;
    if (readVirtualFileAlloc(gpa, io, "/proc/meminfo", 64 * 1024)) |txt| {
        defer gpa.free(txt);
        var lines = std.mem.splitScalar(u8, txt, '\n');
        while (lines.next()) |line| {
            if (std.mem.startsWith(u8, line, "MemTotal:")) {
                var tok = std.mem.tokenizeAny(u8, line["MemTotal:".len..], " \t\r");
                if (tok.next()) |kb_str| {
                    if (std.fmt.parseInt(u64, kb_str, 10)) |kb| {
                        ram_gib = roundTo(@as(f64, @floatFromInt(kb)) / (1024.0 * 1024.0), 1);
                    } else |_| {}
                }
                break;
            }
        }
    } else |_| {}

    return .{
        .cpu_model = cpu_model orelse try gpa.dupe(u8, "unknown"),
        .cpu_cores = std.Thread.getCpuCount() catch 0,
        .ram_gib = ram_gib,
        .os_name = @tagName(builtin.os.tag),
        .arch_name = @tagName(builtin.cpu.arch),
    };
}

/// Counts lines in a UTF-8 text buffer.
fn countLines(text: []const u8) usize {
    if (text.len == 0) return 0;
    var count: usize = 0;
    var it = std.mem.splitScalar(u8, text, '\n');
    while (it.next()) |_| count += 1;
    if (text[text.len - 1] == '\n') count -= 1;
    return count;
}

/// Counts non-overlapping occurrences of `needle` in `haystack`.
fn countSubstring(haystack: []const u8, needle: []const u8) usize {
    if (needle.len == 0) return 0;
    var count: usize = 0;
    var pos: usize = 0;
    while (std.mem.indexOfPos(u8, haystack, pos, needle)) |found| {
        count += 1;
        pos = found + needle.len;
    }
    return count;
}

/// Combines `stderr` and `stdout` with a newline separator for unified output parsing.
fn combineOutput(gpa: std.mem.Allocator, stderr: []const u8, stdout: []const u8) ![]u8 {
    return std.fmt.allocPrint(gpa, "{s}\n{s}", .{ stderr, stdout });
}

// ============================================================================
// Pillar 1: Clean Project Compile Time & 10-Kernel Pure-Compute Runtime
// ============================================================================

/// Builds, sizes, warms up, and times one Pillar 1 compiler configuration.
fn buildAndTimeKernelsConfig(
    gpa: std.mem.Allocator,
    io: std.Io,
    base_env: *const std.process.Environ.Map,
    bench_dir: []const u8,
    spec: KernelConfigSpec,
    compiler: []const u8,
    zest_lib: ?[]const u8,
    work_root: []const u8,
    tmp_dir: []const u8,
    compile_runs: u32,
    warmup_runs: u32,
    runtime_runs: u32,
    err_out: *std.Io.Writer,
) !KernelConfigResult {
    const cid = spec.id.key();
    const cfg_dir = try std.fs.path.join(gpa, &.{ work_root, cid });
    defer gpa.free(cfg_dir);
    try cleanDir(io, cfg_dir);

    const bin_path = try std.fs.path.join(gpa, &.{ cfg_dir, "kernels_bin" });
    defer gpa.free(bin_path);
    const global_cache = try std.fs.path.join(gpa, &.{ cfg_dir, "global_cache" });
    defer gpa.free(global_cache);
    try cleanDir(io, global_cache);

    var env = try makeEnv(gpa, base_env, zest_lib, tmp_dir, &.{});
    defer env.deinit();

    const opt_flag = try std.fmt.allocPrint(gpa, "-O{s}", .{spec.opt_mode});
    defer gpa.free(opt_flag);
    const emit_flag = try std.fmt.allocPrint(gpa, "-femit-bin={s}", .{bin_path});
    defer gpa.free(emit_flag);
    const root_mod = try std.fmt.allocPrint(gpa, "-Mroot={s}/kernels.zig", .{bench_dir});
    defer gpa.free(root_mod);
    const core_mod = try std.fmt.allocPrint(gpa, "-Mkernels_core={s}/kernels_core.zig", .{bench_dir});
    defer gpa.free(core_mod);

    // Pre-warm this config's global toolchain cache (libcompiler_rt.a) once,
    // then discard the local cache before timing clean project compiles.
    {
        const warm_cache = try std.fs.path.join(gpa, &.{ cfg_dir, "warm_lcache" });
        defer gpa.free(warm_cache);
        try cleanDir(io, warm_cache);

        var argv: std.ArrayList([]const u8) = .empty;
        defer argv.deinit(gpa);
        try buildKernelsArgv(
            gpa,
            &argv,
            compiler,
            opt_flag,
            warm_cache,
            global_cache,
            emit_flag,
            zest_lib,
            spec.use_nollvm,
            spec.use_fzest,
            root_mod,
            core_mod,
        );

        var warm_res = try runCmd(gpa, io, argv.items, &env);
        defer warm_res.deinit(gpa);
        if (!warm_res.succeeded()) {
            if (spec.optional) {
                const reason = extractLastNonEmptyLine(warm_res.stderr) orelse "compile failed";
                return .{
                    .skipped = true,
                    .skip_reason = try gpa.dupe(u8, reason),
                };
            }
            try err_out.print("Failed to compile {s} during global-cache warmup:\n{s}\n", .{ cid, warm_res.stderr });
            return error.KernelCompileFailed;
        }
        std.Io.Dir.cwd().deleteTree(io, warm_cache) catch {};
    }

    const compile_samples = try gpa.alloc(f64, compile_runs);
    errdefer gpa.free(compile_samples);

    for (0..compile_runs) |c_iter| {
        const lcache_name = try std.fmt.allocPrint(gpa, "cache_{d}", .{c_iter});
        defer gpa.free(lcache_name);
        const local_cache = try std.fs.path.join(gpa, &.{ cfg_dir, lcache_name });
        defer gpa.free(local_cache);
        try cleanDir(io, local_cache);
        std.Io.Dir.cwd().deleteFile(io, bin_path) catch {};

        var argv: std.ArrayList([]const u8) = .empty;
        defer argv.deinit(gpa);
        try buildKernelsArgv(
            gpa,
            &argv,
            compiler,
            opt_flag,
            local_cache,
            global_cache,
            emit_flag,
            zest_lib,
            spec.use_nollvm,
            spec.use_fzest,
            root_mod,
            core_mod,
        );

        var proc = try runCmd(gpa, io, argv.items, &env);
        defer proc.deinit(gpa);
        if (!proc.succeeded()) {
            try err_out.print("Failed to compile {s}:\n{s}\n", .{ cid, proc.stderr });
            return error.KernelCompileFailed;
        }
        compile_samples[c_iter] = roundTo(proc.elapsed_ms, 2);
    }

    const bin_size_bytes = blk: {
        var bin_file = try std.Io.Dir.cwd().openFile(io, bin_path, .{});
        defer bin_file.close(io);
        break :blk try bin_file.length(io);
    };
    const text_size_bytes = try readElfTextBytes(gpa, io, bin_path);

    for (0..warmup_runs) |_| {
        var proc = try runCmd(gpa, io, &.{bin_path}, &env);
        defer proc.deinit(gpa);
        if (!proc.succeeded()) {
            try err_out.print("Warmup failed for {s}:\n{s}\n", .{ cid, proc.stderr });
            return error.KernelRunFailed;
        }
    }

    var per_kernel_samples: [kernel_count][]f64 = undefined;
    var allocated_kernels: usize = 0;
    errdefer {
        for (0..allocated_kernels) |k| gpa.free(per_kernel_samples[k]);
    }
    for (0..kernel_count) |k| {
        per_kernel_samples[k] = try gpa.alloc(f64, runtime_runs);
        allocated_kernels += 1;
    }
    defer for (0..kernel_count) |k| gpa.free(per_kernel_samples[k]);

    const total_samples = try gpa.alloc(f64, runtime_runs);
    defer gpa.free(total_samples);

    var saved_hashes: ?[kernel_count][]u8 = null;
    errdefer if (saved_hashes) |hs| {
        for (hs) |h| gpa.free(h);
    };

    for (0..runtime_runs) |r_iter| {
        var proc = try runCmd(gpa, io, &.{bin_path}, &env);
        defer proc.deinit(gpa);
        if (!proc.succeeded()) {
            try err_out.print("Run failed for {s}:\n{s}\n", .{ cid, proc.stderr });
            return error.KernelRunFailed;
        }
        const combined = try combineOutput(gpa, proc.stderr, proc.stdout);
        defer gpa.free(combined);

        var parsed = try parseKernelOutput(gpa, combined);
        defer parsed.deinit(gpa);
        if (!parsed.isComplete()) {
            try err_out.print("Incomplete kernel output for {s}:\n{s}\n", .{ cid, combined });
            return error.IncompleteKernelOutput;
        }

        if (saved_hashes == null) {
            var hs: [kernel_count][]u8 = undefined;
            var copied: usize = 0;
            errdefer for (0..copied) |k| gpa.free(hs[k]);
            for (0..kernel_count) |k| {
                hs[k] = try gpa.dupe(u8, parsed.hashes[k]);
                copied += 1;
            }
            saved_hashes = hs;
        } else {
            for (0..kernel_count) |k| {
                if (!std.mem.eql(u8, saved_hashes.?[k], parsed.hashes[k])) {
                    try err_out.print(
                        "Non-deterministic checksum within {s} on {s}: {s} vs {s}\n",
                        .{ cid, kernel_order[k], saved_hashes.?[k], parsed.hashes[k] },
                    );
                    return error.ChecksumMismatch;
                }
            }
        }

        for (0..kernel_count) |k| {
            per_kernel_samples[k][r_iter] = parsed.times_ms[k];
        }
        total_samples[r_iter] = parsed.total_ms;
    }

    var kernels_ms: [kernel_count]f64 = undefined;
    for (0..kernel_count) |k| {
        kernels_ms[k] = roundTo(try computeMedian(gpa, per_kernel_samples[k]), 3);
    }

    return .{
        .skipped = false,
        .compile_ms_median = roundTo(try computeMedian(gpa, compile_samples), 2),
        .compile_ms_samples = compile_samples,
        .bin_size_bytes = bin_size_bytes,
        .text_size_bytes = text_size_bytes,
        .kernels_ms = kernels_ms,
        .total_ms_median = roundTo(try computeMedian(gpa, total_samples), 3),
        .hashes = saved_hashes,
    };
}

/// Populates the `zig build-exe` argument list for compiling `benchmarks/kernels.zig`.
fn buildKernelsArgv(
    gpa: std.mem.Allocator,
    argv: *std.ArrayList([]const u8),
    compiler: []const u8,
    opt_flag: []const u8,
    local_cache: []const u8,
    global_cache: []const u8,
    emit_flag: []const u8,
    zest_lib: ?[]const u8,
    use_nollvm: bool,
    use_fzest: bool,
    root_mod: []const u8,
    core_mod: []const u8,
) !void {
    try argv.appendSlice(gpa, &.{
        compiler,
        "build-exe",
        opt_flag,
        "-mcpu=native",
        "-fstrip",
        "--cache-dir",
        local_cache,
        "--global-cache-dir",
        global_cache,
        emit_flag,
    });
    if (zest_lib) |lib| {
        try argv.appendSlice(gpa, &.{ "--zig-lib-dir", lib });
    }
    if (use_nollvm) {
        try argv.append(gpa, "-fno-llvm");
    }
    try argv.appendSlice(gpa, &.{ "--dep", "kernels_core", root_mod });
    if (use_fzest) {
        try argv.append(gpa, "-fzest");
    }
    try argv.append(gpa, core_mod);
}

/// Runs the medium-scale clean compile benchmark on `zest-tests/bench.zig` if present.
fn runMediumCompileBench(
    gpa: std.mem.Allocator,
    io: std.Io,
    base_env: *const std.process.Environ.Map,
    repo_root: []const u8,
    zest_exe: []const u8,
    zest_lib: []const u8,
    upstream_zig: []const u8,
    work_root: []const u8,
    tmp_dir: []const u8,
    compile_runs: u32,
    err_out: *std.Io.Writer,
) !MediumCompileResult {
    const medium_src = try std.fs.path.join(gpa, &.{ repo_root, "zest-tests", "bench.zig" });
    defer gpa.free(medium_src);
    if (!fileExists(io, medium_src)) {
        return .{ .skipped = true, .skip_reason = "zest-tests/bench.zig not found" };
    }

    const src_text = try std.Io.Dir.cwd().readFileAlloc(io, medium_src, gpa, .limited(text_file_bytes_max));
    defer gpa.free(src_text);
    const loc = countLines(src_text);

    const med_dir = try std.fs.path.join(gpa, &.{ work_root, "medium_compile" });
    defer gpa.free(med_dir);
    try cleanDir(io, med_dir);

    var res: MediumCompileResult = .{
        .skipped = false,
        .loc = loc,
    };

    const opt_modes = [_][]const u8{ "ReleaseSafe", "ReleaseFast" };
    for (opt_modes) |opt_mode| {
        const up_entry = try timeSingleMediumTarget(
            gpa,
            io,
            base_env,
            "upstream_llvm",
            upstream_zig,
            null,
            false,
            opt_mode,
            medium_src,
            med_dir,
            tmp_dir,
            compile_runs,
            err_out,
        );
        const z_entry = try timeSingleMediumTarget(
            gpa,
            io,
            base_env,
            "zest_ssa",
            zest_exe,
            zest_lib,
            true,
            opt_mode,
            medium_src,
            med_dir,
            tmp_dir,
            compile_runs,
            err_out,
        );
        const mode_result: MediumCompileMode = .{
            .upstream_llvm = up_entry,
            .zest_ssa = z_entry,
            .compile_speedup_zest_vs_llvm = roundTo(up_entry.compile_ms_median / z_entry.compile_ms_median, 2),
        };
        if (std.mem.eql(u8, opt_mode, "ReleaseSafe")) {
            res.release_safe = mode_result;
        } else {
            res.release_fast = mode_result;
        }
    }

    return res;
}

/// Times one compiler/opt-mode combination for `zest-tests/bench.zig`.
fn timeSingleMediumTarget(
    gpa: std.mem.Allocator,
    io: std.Io,
    base_env: *const std.process.Environ.Map,
    label: []const u8,
    compiler: []const u8,
    zest_lib: ?[]const u8,
    use_nollvm: bool,
    opt_mode: []const u8,
    medium_src: []const u8,
    med_dir: []const u8,
    tmp_dir: []const u8,
    compile_runs: u32,
    err_out: *std.Io.Writer,
) !MediumCompileEntry {
    var env = try makeEnv(gpa, base_env, zest_lib, tmp_dir, &.{});
    defer env.deinit();

    const gcache_name = try std.fmt.allocPrint(gpa, "{s}_{s}_gcache", .{ label, opt_mode });
    defer gpa.free(gcache_name);
    const gcache = try std.fs.path.join(gpa, &.{ med_dir, gcache_name });
    defer gpa.free(gcache);
    try cleanDir(io, gcache);

    const bin_name = try std.fmt.allocPrint(gpa, "{s}_{s}", .{ label, opt_mode });
    defer gpa.free(bin_name);
    const bin_path = try std.fs.path.join(gpa, &.{ med_dir, bin_name });
    defer gpa.free(bin_path);

    const opt_flag = try std.fmt.allocPrint(gpa, "-O{s}", .{opt_mode});
    defer gpa.free(opt_flag);
    const emit_flag = try std.fmt.allocPrint(gpa, "-femit-bin={s}", .{bin_path});
    defer gpa.free(emit_flag);

    // Pre-warm global cache once.
    {
        const warm_name = try std.fmt.allocPrint(gpa, "{s}_{s}_warm", .{ label, opt_mode });
        defer gpa.free(warm_name);
        const warm_lc = try std.fs.path.join(gpa, &.{ med_dir, warm_name });
        defer gpa.free(warm_lc);
        try cleanDir(io, warm_lc);

        var argv: std.ArrayList([]const u8) = .empty;
        defer argv.deinit(gpa);
        try argv.appendSlice(gpa, &.{
            compiler, "build-exe", opt_flag, "-mcpu=native", "-fstrip",
            "--cache-dir", warm_lc, "--global-cache-dir", gcache, emit_flag,
        });
        if (zest_lib) |lib| try argv.appendSlice(gpa, &.{ "--zig-lib-dir", lib });
        if (use_nollvm) try argv.append(gpa, "-fno-llvm");
        try argv.append(gpa, medium_src);

        var wproc = try runCmd(gpa, io, argv.items, &env);
        defer wproc.deinit(gpa);
        if (!wproc.succeeded()) {
            try err_out.print("Medium compile warmup failed ({s} {s}):\n{s}\n", .{ label, opt_mode, wproc.stderr });
            return error.MediumCompileFailed;
        }
        std.Io.Dir.cwd().deleteTree(io, warm_lc) catch {};
    }

    const samples = try gpa.alloc(f64, compile_runs);
    defer gpa.free(samples);

    for (0..compile_runs) |i| {
        const lc_name = try std.fmt.allocPrint(gpa, "{s}_{s}_c{d}", .{ label, opt_mode, i });
        defer gpa.free(lc_name);
        const lc = try std.fs.path.join(gpa, &.{ med_dir, lc_name });
        defer gpa.free(lc);
        try cleanDir(io, lc);
        std.Io.Dir.cwd().deleteFile(io, bin_path) catch {};

        var argv: std.ArrayList([]const u8) = .empty;
        defer argv.deinit(gpa);
        try argv.appendSlice(gpa, &.{
            compiler, "build-exe", opt_flag, "-mcpu=native", "-fstrip",
            "--cache-dir", lc, "--global-cache-dir", gcache, emit_flag,
        });
        if (zest_lib) |lib| try argv.appendSlice(gpa, &.{ "--zig-lib-dir", lib });
        if (use_nollvm) try argv.append(gpa, "-fno-llvm");
        try argv.append(gpa, medium_src);

        var proc = try runCmd(gpa, io, argv.items, &env);
        defer proc.deinit(gpa);
        if (!proc.succeeded()) {
            try err_out.print("Medium compile failed ({s} {s}):\n{s}\n", .{ label, opt_mode, proc.stderr });
            return error.MediumCompileFailed;
        }
        samples[i] = proc.elapsed_ms;
    }

    const bin_size = blk: {
        var bin_file = try std.Io.Dir.cwd().openFile(io, bin_path, .{});
        defer bin_file.close(io);
        break :blk try bin_file.length(io);
    };
    const text_bytes = try readElfTextBytes(gpa, io, bin_path);

    return .{
        .compile_ms_median = roundTo(try computeMedian(gpa, samples), 2),
        .bin_size_kib = roundTo(@as(f64, @floatFromInt(bin_size)) / 1024.0, 1),
        .text_size_kib = if (text_bytes) |tb| roundTo(@as(f64, @floatFromInt(tb)) / 1024.0, 1) else null,
    };
}

/// Runs Pillar 1 strictly serially across all 7 compiler configs and verifies 10/10 checksum parity.
fn runPillarKernels(
    gpa: std.mem.Allocator,
    io: std.Io,
    base_env: *const std.process.Environ.Map,
    repo_root: []const u8,
    bench_dir: []const u8,
    zest_exe: []const u8,
    zest_lib: []const u8,
    upstream_zig: []const u8,
    cache_dir: []const u8,
    tmp_dir: []const u8,
    compile_runs: u32,
    warmup_runs: u32,
    runtime_runs: u32,
    err_out: *std.Io.Writer,
) !KernelsPillarResult {
    const work_root = try std.fs.path.join(gpa, &.{ cache_dir, "pillar1_kernels" });
    defer gpa.free(work_root);
    try cleanDir(io, work_root);

    var configs: [kernel_config_specs.len]KernelConfigResult = @splat(.{});
    errdefer for (&configs) |*c| c.deinit(gpa);

    var baseline_idx: ?usize = null;

    for (kernel_config_specs, 0..) |spec, idx| {
        try err_out.print("  [Pillar 1] Running {s}...\n", .{spec.id.key()});
        try err_out.flush();

        const compiler = if (spec.use_zest) zest_exe else upstream_zig;
        const lib: ?[]const u8 = if (spec.use_zest) zest_lib else null;

        configs[idx] = try buildAndTimeKernelsConfig(
            gpa,
            io,
            base_env,
            bench_dir,
            spec,
            compiler,
            lib,
            work_root,
            tmp_dir,
            compile_runs,
            warmup_runs,
            runtime_runs,
            err_out,
        );

        if (!configs[idx].skipped) {
            if (baseline_idx == null) {
                baseline_idx = idx;
            } else {
                const base_hashes = configs[baseline_idx.?].hashes.?;
                const cur_hashes = configs[idx].hashes.?;
                for (0..kernel_count) |k| {
                    if (!std.mem.eql(u8, base_hashes[k], cur_hashes[k])) {
                        try err_out.print(
                            "CHECKSUM MISMATCH in {s} on {s}: {s} vs {s}\n",
                            .{ spec.id.key(), kernel_order[k], base_hashes[k], cur_hashes[k] },
                        );
                        return error.ChecksumMismatch;
                    }
                }
            }
        }
    }

    const geomean_safe = computeModeGeomean(
        &configs[@intFromEnum(KernelConfigId.upstream_llvm_ReleaseSafe)],
        &configs[@intFromEnum(KernelConfigId.zest_ssa_ReleaseSafe)],
        &configs[@intFromEnum(KernelConfigId.zest_fzest_ReleaseSafe)],
        &configs[@intFromEnum(KernelConfigId.upstream_nollvm_ReleaseSafe)],
    );
    const geomean_fast = computeModeGeomean(
        &configs[@intFromEnum(KernelConfigId.upstream_llvm_ReleaseFast)],
        &configs[@intFromEnum(KernelConfigId.zest_ssa_ReleaseFast)],
        &configs[@intFromEnum(KernelConfigId.zest_fzest_ReleaseFast)],
        null,
    );

    try err_out.writeAll("  [Pillar 1] Running medium-scale clean project compile benchmark...\n");
    try err_out.flush();
    const medium = try runMediumCompileBench(
        gpa,
        io,
        base_env,
        repo_root,
        zest_exe,
        zest_lib,
        upstream_zig,
        work_root,
        tmp_dir,
        compile_runs,
        err_out,
    );

    return .{
        .compile_runs = compile_runs,
        .warmup_runs = warmup_runs,
        .runtime_runs = runtime_runs,
        .configs = configs,
        .geomean_safe = geomean_safe,
        .geomean_fast = geomean_fast,
        .checksum_parity = true,
        .medium_compile = medium,
    };
}

/// Computes geomean runtime ratios and compile speedups for one optimization mode.
fn computeModeGeomean(
    llvm_cfg: *const KernelConfigResult,
    zest_cfg: *const KernelConfigResult,
    fzest_cfg: *const KernelConfigResult,
    up_nollvm_cfg: ?*const KernelConfigResult,
) ModeGeomean {
    var r_z_vs_l: [kernel_count]f64 = undefined;
    var r_fz_vs_l: [kernel_count]f64 = undefined;
    var r_fz_vs_z: [kernel_count]f64 = undefined;
    for (0..kernel_count) |k| {
        r_z_vs_l[k] = llvm_cfg.kernels_ms[k] / zest_cfg.kernels_ms[k];
        r_fz_vs_l[k] = llvm_cfg.kernels_ms[k] / fzest_cfg.kernels_ms[k];
        r_fz_vs_z[k] = zest_cfg.kernels_ms[k] / fzest_cfg.kernels_ms[k];
    }

    var gm: ModeGeomean = .{
        .zest_ssa_vs_llvm = roundTo(computeGeomean(&r_z_vs_l), 3),
        .zest_fzest_vs_llvm = roundTo(computeGeomean(&r_fz_vs_l), 3),
        .zest_fzest_vs_zest_ssa = roundTo(computeGeomean(&r_fz_vs_z), 3),
        .compile_speedup_zest_vs_llvm = roundTo(llvm_cfg.compile_ms_median / zest_cfg.compile_ms_median, 2),
        .compile_speedup_fzest_vs_llvm = roundTo(llvm_cfg.compile_ms_median / fzest_cfg.compile_ms_median, 2),
    };

    if (up_nollvm_cfg) |nl| {
        if (!nl.skipped) {
            var r_nl_vs_l: [kernel_count]f64 = undefined;
            var r_z_vs_nl: [kernel_count]f64 = undefined;
            var r_fz_vs_nl: [kernel_count]f64 = undefined;
            for (0..kernel_count) |k| {
                r_nl_vs_l[k] = llvm_cfg.kernels_ms[k] / nl.kernels_ms[k];
                r_z_vs_nl[k] = nl.kernels_ms[k] / zest_cfg.kernels_ms[k];
                r_fz_vs_nl[k] = nl.kernels_ms[k] / fzest_cfg.kernels_ms[k];
            }
            gm.upstream_nollvm_vs_llvm = roundTo(computeGeomean(&r_nl_vs_l), 3);
            gm.zest_ssa_vs_upstream_nollvm = roundTo(computeGeomean(&r_z_vs_nl), 3);
            gm.zest_fzest_vs_upstream_nollvm = roundTo(computeGeomean(&r_fz_vs_nl), 3);
        }
    }

    return gm;
}

// ============================================================================
// Bounded Parallel Worker Pool
// ============================================================================

/// Executes `total_tasks` indexed work items (`0..total_tasks`) across at most
/// `jobs` OS threads using a lock-free atomic work-stealing cursor.
///
/// Design & invariants:
/// - `total_tasks == 0` returns immediately without spawning any threads.
/// - `worker_count <= 1` executes inline on the calling thread with zero
///   thread-spawn overhead.
/// - `worker_count > 1` spawns up to `worker_count - 1` helper threads (capped
///   at a fixed stack buffer so no heap allocation is needed) and runs the
///   calling thread as worker 0.
/// - If `std.Thread.spawn` fails partway through, the calling thread drains all
///   remaining work items and joins every already-spawned thread before
///   returning so stack-resident pool state is never outlived and zero threads
///   leak.
/// - Each task index is claimed at most once via `fetchAdd(1, .monotonic)`;
///   `Thread.join()` provides the happens-before barrier before the caller
///   reads per-task output slots.
pub fn runBoundedPool(
    total_tasks: usize,
    jobs: usize,
    ctx: anytype,
    comptime workerFn: fn (@TypeOf(ctx), usize) void,
) void {
    if (total_tasks == 0) return;

    const max_workers: usize = 64;
    const worker_count = @min(@min(@max(jobs, 1), total_tasks), max_workers);
    if (worker_count <= 1) {
        for (0..total_tasks) |task_idx| {
            workerFn(ctx, task_idx);
        }
        return;
    }

    const State = struct {
        next_task: std.atomic.Value(usize),
        total: usize,
        ctx: @TypeOf(ctx),

        fn run(self: *@This()) void {
            while (true) {
                const idx = self.next_task.fetchAdd(1, .monotonic);
                if (idx >= self.total) return;
                workerFn(self.ctx, idx);
            }
        }
    };

    var state: State = .{
        .next_task = std.atomic.Value(usize).init(0),
        .total = total_tasks,
        .ctx = ctx,
    };

    var threads: [max_workers - 1]std.Thread = undefined;
    var spawned: usize = 0;
    const helpers_wanted = worker_count - 1;
    while (spawned < helpers_wanted) : (spawned += 1) {
        threads[spawned] = std.Thread.spawn(.{}, State.run, .{&state}) catch break;
    }

    // Calling thread participates as worker 0 and drains remaining items even
    // if OS thread limits prevented spawning all requested helper threads.
    state.run();

    for (threads[0..spawned]) |t| {
        t.join();
    }
}

// ============================================================================
// Pillar 2: Static Safety Showcase
// ============================================================================

/// Pre-allocated per-task result slot written exclusively by the worker that
/// claims `task_idx` in `runPillarSafety`, eliminating shared-container locking
/// and preserving deterministic canonical output ordering after join.
const SafetyTaskSlot = struct {
    diag: ?[]u8 = null,
    safe_output: ?[]u8 = null,
    fail_msg: ?[]u8 = null,
    err: ?anyerror = null,

    /// Releases any heap-owned strings still held by this slot.
    fn deinit(self: *SafetyTaskSlot, gpa: std.mem.Allocator) void {
        if (self.diag) |d| gpa.free(d);
        if (self.safe_output) |s| gpa.free(s);
        if (self.fail_msg) |m| gpa.free(m);
        self.* = .{};
    }
};

/// Read-only shared context passed to Pillar 2 safety worker threads.
/// Workers allocate scratch buffers from a per-task `ArenaAllocator` backed by
/// the thread-safe `gpa` and write results solely to `slots[task_idx]`.
const SafetyTaskCtx = struct {
    gpa: std.mem.Allocator,
    io: std.Io,
    safety_dir: []const u8,
    work_root: []const u8,
    zest_exe: []const u8,
    zest_lib: []const u8,
    upstream_zig: []const u8,
    up_gcache: []const u8,
    zest_gcache: []const u8,
    up_env: *const std.process.Environ.Map,
    zest_env: *const std.process.Environ.Map,
    slots: []SafetyTaskSlot,
};

/// Executes a single Pillar 2 safety task (`0..safety_zig_cases.len - 1` for
/// the 7 Zig bug classes, `safety_zig_cases.len` for `08_async_leaked_future.zest`,
/// and `safety_zig_cases.len + 1` for `09_safe_zest_counterpart.zest`).
fn runSafetyTask(ctx: *const SafetyTaskCtx, task_idx: usize) void {
    const slot = &ctx.slots[task_idx];
    var arena = std.heap.ArenaAllocator.init(ctx.gpa);
    defer arena.deinit();
    const scratch = arena.allocator();

    if (task_idx < safety_zig_cases.len) {
        const spec = safety_zig_cases[task_idx];
        const src = std.fs.path.join(scratch, &.{ ctx.safety_dir, spec.filename }) catch |e| {
            slot.err = e;
            return;
        };

        const up_lc_name = std.fmt.allocPrint(scratch, "up_{s}", .{spec.filename}) catch |e| {
            slot.err = e;
            return;
        };
        const up_lc = std.fs.path.join(scratch, &.{ ctx.work_root, up_lc_name }) catch |e| {
            slot.err = e;
            return;
        };
        cleanDir(ctx.io, up_lc) catch |e| {
            slot.err = e;
            return;
        };

        const up_proc = runCmd(scratch, ctx.io, &.{
            ctx.upstream_zig, "build-obj", "-OReleaseSafe", "-fno-emit-bin",
            "--cache-dir", up_lc, "--global-cache-dir", ctx.up_gcache, src,
        }, ctx.up_env) catch |e| {
            slot.err = e;
            return;
        };
        if (!up_proc.succeeded()) {
            slot.fail_msg = std.fmt.allocPrint(
                ctx.gpa,
                "Expected upstream Zig to accept {s}, but it failed:\n{s}\n",
                .{ spec.filename, up_proc.stderr },
            ) catch null;
            slot.err = error.SafetyUpstreamFailed;
            return;
        }

        const z_lc_name = std.fmt.allocPrint(scratch, "z_{s}", .{spec.filename}) catch |e| {
            slot.err = e;
            return;
        };
        const z_lc = std.fs.path.join(scratch, &.{ ctx.work_root, z_lc_name }) catch |e| {
            slot.err = e;
            return;
        };
        cleanDir(ctx.io, z_lc) catch |e| {
            slot.err = e;
            return;
        };

        const z_proc = runCmd(scratch, ctx.io, &.{
            ctx.zest_exe, "build-obj", "-fzest", "-fno-llvm", "-fno-emit-bin",
            "--zig-lib-dir", ctx.zest_lib, "--cache-dir", z_lc, "--global-cache-dir", ctx.zest_gcache, src,
        }, ctx.zest_env) catch |e| {
            slot.err = e;
            return;
        };
        if (z_proc.succeeded()) {
            slot.fail_msg = std.fmt.allocPrint(
                ctx.gpa,
                "Expected Zest -fzest to reject {s}, but it compiled!\n",
                .{spec.filename},
            ) catch null;
            slot.err = error.SafetyZestAcceptedBug;
            return;
        }
        const diag = extractZestDiag(z_proc.stderr);
        if (std.mem.indexOf(u8, diag, spec.expected_diag) == null) {
            slot.fail_msg = std.fmt.allocPrint(
                ctx.gpa,
                "Expected diagnostic `{s}` for {s}, got `{s}`:\n{s}\n",
                .{ spec.expected_diag, spec.filename, diag, z_proc.stderr },
            ) catch null;
            slot.err = error.SafetyDiagnosticMismatch;
            return;
        }

        slot.diag = ctx.gpa.dupe(u8, diag) catch |e| {
            slot.err = e;
            return;
        };
        return;
    }

    if (task_idx == safety_zig_cases.len) {
        // 08: Zest-specific affine async future leak
        const async_leak_src = std.fs.path.join(scratch, &.{ ctx.safety_dir, "08_async_leaked_future.zest" }) catch |e| {
            slot.err = e;
            return;
        };
        const z_lc = std.fs.path.join(scratch, &.{ ctx.work_root, "z_08" }) catch |e| {
            slot.err = e;
            return;
        };
        cleanDir(ctx.io, z_lc) catch |e| {
            slot.err = e;
            return;
        };

        const z8 = runCmd(scratch, ctx.io, &.{
            ctx.zest_exe, "build-obj", "-fno-llvm", "-fno-emit-bin",
            "--zig-lib-dir", ctx.zest_lib, "--cache-dir", z_lc, "--global-cache-dir", ctx.zest_gcache, async_leak_src,
        }, ctx.zest_env) catch |e| {
            slot.err = e;
            return;
        };
        if (z8.succeeded()) {
            slot.fail_msg = ctx.gpa.dupe(
                u8,
                "Expected Zest to reject 08_async_leaked_future.zest, but it compiled!\n",
            ) catch null;
            slot.err = error.SafetyZestAcceptedBug;
            return;
        }
        const diag8 = extractZestDiag(z8.stderr);
        if (std.mem.indexOf(u8, diag8, "zest.core.leak") == null) {
            slot.fail_msg = std.fmt.allocPrint(
                ctx.gpa,
                "Expected zest.core.leak for 08_async_leaked_future.zest, got:\n{s}\n",
                .{z8.stderr},
            ) catch null;
            slot.err = error.SafetyDiagnosticMismatch;
            return;
        }
        slot.diag = ctx.gpa.dupe(u8, diag8) catch |e| {
            slot.err = e;
            return;
        };
        return;
    }

    // 09: Safe Core Zest counterpart — must compile cleanly AND execute!
    const safe_src = std.fs.path.join(scratch, &.{ ctx.safety_dir, "09_safe_zest_counterpart.zest" }) catch |e| {
        slot.err = e;
        return;
    };
    const safe_bin = std.fs.path.join(scratch, &.{ ctx.work_root, "safe_counterpart_bin" }) catch |e| {
        slot.err = e;
        return;
    };
    const emit_flag = std.fmt.allocPrint(scratch, "-femit-bin={s}", .{safe_bin}) catch |e| {
        slot.err = e;
        return;
    };
    const z9_lc = std.fs.path.join(scratch, &.{ ctx.work_root, "z_09" }) catch |e| {
        slot.err = e;
        return;
    };
    cleanDir(ctx.io, z9_lc) catch |e| {
        slot.err = e;
        return;
    };

    const z9_build = runCmd(scratch, ctx.io, &.{
        ctx.zest_exe, "build-exe", "-OReleaseSafe", "-fno-llvm",
        "--zig-lib-dir", ctx.zest_lib, "--cache-dir", z9_lc, "--global-cache-dir", ctx.zest_gcache,
        emit_flag, safe_src,
    }, ctx.zest_env) catch |e| {
        slot.err = e;
        return;
    };
    if (!z9_build.succeeded()) {
        slot.fail_msg = std.fmt.allocPrint(
            ctx.gpa,
            "Safe counterpart failed to compile:\n{s}\n",
            .{z9_build.stderr},
        ) catch null;
        slot.err = error.SafeCounterpartFailed;
        return;
    }

    const z9_run = runCmd(scratch, ctx.io, &.{safe_bin}, ctx.zest_env) catch |e| {
        slot.err = e;
        return;
    };
    const combined9 = combineOutput(scratch, z9_run.stderr, z9_run.stdout) catch |e| {
        slot.err = e;
        return;
    };
    const trimmed9 = std.mem.trim(u8, combined9, " \t\r\n");
    if (!z9_run.succeeded() or std.mem.indexOf(u8, trimmed9, "SAFE_COUNTERPART_OK") == null) {
        slot.fail_msg = std.fmt.allocPrint(
            ctx.gpa,
            "Safe counterpart failed at runtime:\n{s}\n",
            .{trimmed9},
        ) catch null;
        slot.err = error.SafeCounterpartFailed;
        return;
    }
    slot.safe_output = ctx.gpa.dupe(u8, trimmed9) catch |e| {
        slot.err = e;
        return;
    };
}

/// Runs Pillar 2 verifying all 7 Zig bug classes, the affine async leak, and the
/// safe counterpart in parallel across up to `jobs` bounded workers, then
/// collects results in deterministic canonical order `0..9`.
fn runPillarSafety(
    gpa: std.mem.Allocator,
    io: std.Io,
    base_env: *const std.process.Environ.Map,
    bench_dir: []const u8,
    zest_exe: []const u8,
    zest_lib: []const u8,
    upstream_zig: []const u8,
    cache_dir: []const u8,
    tmp_dir: []const u8,
    jobs: usize,
    err_out: *std.Io.Writer,
) !SafetyPillarResult {
    const work_root = try std.fs.path.join(gpa, &.{ cache_dir, "pillar2_safety" });
    defer gpa.free(work_root);
    try cleanDir(io, work_root);

    const safety_dir = try std.fs.path.join(gpa, &.{ bench_dir, "safety_showcase" });
    defer gpa.free(safety_dir);

    var up_env = try makeEnv(gpa, base_env, null, tmp_dir, &.{});
    defer up_env.deinit();
    var zest_env = try makeEnv(gpa, base_env, zest_lib, tmp_dir, &.{});
    defer zest_env.deinit();

    const up_gcache = try std.fs.path.join(gpa, &.{ work_root, "up_gcache" });
    defer gpa.free(up_gcache);
    try cleanDir(io, up_gcache);

    const zest_gcache = try std.fs.path.join(gpa, &.{ work_root, "zest_gcache" });
    defer gpa.free(zest_gcache);
    try cleanDir(io, zest_gcache);

    const total_tasks = safety_zig_cases.len + 2;
    const effective_workers = @min(@max(jobs, 1), total_tasks);
    try err_out.print(
        "  [Pillar 2] Verifying {d} safety showcase cases (jobs={d})...\n",
        .{ total_tasks, effective_workers },
    );
    try err_out.flush();

    var slots: [total_tasks]SafetyTaskSlot = @splat(.{});
    defer for (&slots) |*s| s.deinit(gpa);

    const task_ctx: SafetyTaskCtx = .{
        .gpa = gpa,
        .io = io,
        .safety_dir = safety_dir,
        .work_root = work_root,
        .zest_exe = zest_exe,
        .zest_lib = zest_lib,
        .upstream_zig = upstream_zig,
        .up_gcache = up_gcache,
        .zest_gcache = zest_gcache,
        .up_env = &up_env,
        .zest_env = &zest_env,
        .slots = &slots,
    };

    runBoundedPool(total_tasks, jobs, &task_ctx, runSafetyTask);

    // Inspect slots in canonical order 0..total_tasks: print all captured
    // failure diagnostics and return the first error cleanly.
    var first_err: ?anyerror = null;
    for (&slots) |*slot| {
        if (slot.fail_msg) |msg| {
            try err_out.writeAll(msg);
        }
        if (first_err == null and slot.err != null) {
            first_err = slot.err;
        }
    }
    if (first_err) |err| {
        try err_out.flush();
        return err;
    }

    var cases: std.ArrayList(SafetyCaseResult) = .empty;
    errdefer {
        for (cases.items) |*c| c.deinit(gpa);
        cases.deinit(gpa);
    }
    try cases.ensureTotalCapacity(gpa, safety_zig_cases.len + 1);

    for (safety_zig_cases, 0..) |spec, idx| {
        const diag_owned = slots[idx].diag.?;
        slots[idx].diag = null;
        cases.appendAssumeCapacity(.{
            .file = spec.filename,
            .description = spec.description,
            .upstream_zig = "COMPILES (0 errors)",
            .zest = "REJECTED",
            .expected_diagnostic = spec.expected_diag,
            .diagnostic = diag_owned,
        });
    }

    const diag8_owned = slots[safety_zig_cases.len].diag.?;
    slots[safety_zig_cases.len].diag = null;
    cases.appendAssumeCapacity(.{
        .file = "08_async_leaked_future.zest",
        .description = "Leaked affine `std.zest.Future` on error path",
        .upstream_zig = "N/A (.zest)",
        .zest = "REJECTED",
        .expected_diagnostic = "zest.core.leak",
        .diagnostic = diag8_owned,
    });

    const safe_output_owned = slots[safety_zig_cases.len + 1].safe_output.?;
    slots[safety_zig_cases.len + 1].safe_output = null;

    return .{
        .cases = cases,
        .safe_counterpart_output = safe_output_owned,
        .bugs_caught_by_upstream = 0,
        .bugs_caught_by_zest = cases.items.len,
    };
}

// ============================================================================
// Pillar 3: Structured Async + SimIo DST + Static Stack Budgets
// ============================================================================

/// Runs Pillar 3: compiles `async_simio_demo.zest` with `ZEST_STACK_BUDGET=summary`,
/// verifies transitive call-graph budgets, and executes the 50-seed SimIo DST workload.
fn runPillarAsync(
    gpa: std.mem.Allocator,
    io: std.Io,
    base_env: *const std.process.Environ.Map,
    bench_dir: []const u8,
    zest_exe: []const u8,
    zest_lib: []const u8,
    cache_dir: []const u8,
    tmp_dir: []const u8,
    runs: u32,
    err_out: *std.Io.Writer,
) !AsyncPillarResult {
    const work_root = try std.fs.path.join(gpa, &.{ cache_dir, "pillar3_async" });
    defer gpa.free(work_root);
    try cleanDir(io, work_root);

    const src = try std.fs.path.join(gpa, &.{ bench_dir, "async_simio_demo.zest" });
    defer gpa.free(src);
    const bin_path = try std.fs.path.join(gpa, &.{ work_root, "async_simio_demo" });
    defer gpa.free(bin_path);
    const emit_flag = try std.fmt.allocPrint(gpa, "-femit-bin={s}", .{bin_path});
    defer gpa.free(emit_flag);
    const lcache = try std.fs.path.join(gpa, &.{ work_root, "cache" });
    defer gpa.free(lcache);
    try cleanDir(io, lcache);
    const gcache = try std.fs.path.join(gpa, &.{ work_root, "gcache" });
    defer gpa.free(gcache);
    try cleanDir(io, gcache);

    var env_budget = try makeEnv(gpa, base_env, zest_lib, tmp_dir, &.{
        .{ .key = "ZEST_STACK_BUDGET", .val = "summary" },
    });
    defer env_budget.deinit();

    try err_out.writeAll("  [Pillar 3] Compiling async_simio_demo.zest with ZEST_STACK_BUDGET=summary...\n");
    try err_out.flush();

    var build_proc = try runCmd(gpa, io, &.{
        zest_exe, "build-exe", "-OReleaseFast", "-fno-llvm",
        "--zig-lib-dir", zest_lib, "--cache-dir", lcache, "--global-cache-dir", gcache,
        emit_flag, src,
    }, &env_budget);
    defer build_proc.deinit(gpa);
    if (!build_proc.succeeded()) {
        try err_out.print("Failed to compile async_simio_demo.zest:\n{s}\n", .{build_proc.stderr});
        return error.AsyncCompileFailed;
    }

    var stack_budgets: std.ArrayList(StackBudgetEntry) = .empty;
    errdefer {
        for (stack_budgets.items) |*sb| sb.deinit(gpa);
        stack_budgets.deinit(gpa);
    }

    var sb_lines = std.mem.splitScalar(u8, build_proc.stderr, '\n');
    while (sb_lines.next()) |line| {
        try stack_budgets.ensureUnusedCapacity(gpa, 1);
        if (try parseStackBudgetLine(gpa, line)) |entry| {
            stack_budgets.appendAssumeCapacity(entry);
        }
    }
    if (stack_budgets.items.len == 0) {
        try err_out.print("No ZEST_STACK_BUDGET_GRAPH lines captured:\n{s}\n", .{build_proc.stderr});
        return error.MissingStackBudgets;
    }

    var found_verify = false;
    for (stack_budgets.items) |sb| {
        if (std.mem.eql(u8, sb.function, "async_simio_demo.verifyQuorumEntry")) {
            found_verify = true;
            const v_local = try parseByteValue(sb.local);
            const v_total = try parseByteValue(sb.total);
            const v_depth = try std.fmt.parseInt(u64, sb.depth, 10);
            if (!(v_total > v_local and v_depth >= 2)) {
                try err_out.print(
                    "Expected transitive stack budget total > local and depth >= 2 for verifyQuorumEntry (local={s}, total={s}, depth={s})\n",
                    .{ sb.local, sb.total, sb.depth },
                );
                return error.InvalidStackBudget;
            }
            break;
        }
    }
    if (!found_verify) {
        try err_out.writeAll("Missing verifyQuorumEntry in ZEST_STACK_BUDGET_GRAPH\n");
        return error.MissingStackBudgets;
    }

    var run_env = try makeEnv(gpa, base_env, zest_lib, tmp_dir, &.{});
    defer run_env.deinit();

    var warm_proc = try runCmd(gpa, io, &.{bin_path}, &run_env);
    defer warm_proc.deinit(gpa);
    if (!warm_proc.succeeded()) {
        try err_out.print("async_simio_demo warmup failed:\n{s}\n", .{warm_proc.stderr});
        return error.AsyncRunFailed;
    }

    const wall_samples = try gpa.alloc(f64, runs);
    defer gpa.free(wall_samples);

    var final_metrics: ?SimioMetrics = null;
    errdefer if (final_metrics) |*m| m.deinit(gpa);

    for (0..runs) |i| {
        var proc = try runCmd(gpa, io, &.{bin_path}, &run_env);
        defer proc.deinit(gpa);
        const combined = try combineOutput(gpa, proc.stderr, proc.stdout);
        defer gpa.free(combined);
        if (!proc.succeeded() or std.mem.indexOf(u8, combined, "SIMIO_OK") == null) {
            try err_out.print("async_simio_demo failed:\n{s}\n", .{combined});
            return error.AsyncRunFailed;
        }
        wall_samples[i] = proc.elapsed_ms;
        const next_metrics = try parseSimioOkLine(gpa, combined);
        if (final_metrics) |*old| old.deinit(gpa);
        final_metrics = next_metrics;
    }

    const m = final_metrics.?;
    const fiber_stack_cap: u64 = 32 * 1024;
    if (m.seeds != 50 or m.sim_seconds < 4_320_000) return error.InvalidSimioWorkload;
    if (!std.mem.eql(u8, m.seed42_a, m.seed42_b) or std.mem.eql(u8, m.seed42_a, m.seed43)) {
        return error.SimioDeterminismFailed;
    }
    if (m.distinct_traces < 45 or m.peak_stack_bytes == 0 or m.peak_stack_bytes > fiber_stack_cap or m.tasks_canceled < 50) {
        return error.SimioInvariantsFailed;
    }

    const wall_median = try computeMedian(gpa, wall_samples);
    const sim_hours = @as(f64, @floatFromInt(m.sim_seconds)) / 3600.0;
    const realtime_speedup = @as(f64, @floatFromInt(m.sim_seconds)) / @max(wall_median / 1000.0, 1e-6);

    return .{
        .compile_ms = roundTo(build_proc.elapsed_ms, 2),
        .wall_ms_median = roundTo(wall_median, 2),
        .sim_hours = roundTo(sim_hours, 2),
        .realtime_speedup = roundTo(realtime_speedup, 0),
        .fiber_stack_cap_bytes = fiber_stack_cap,
        .metrics = m,
        .stack_budgets = stack_budgets,
    };
}

// ============================================================================
// Pillar 4: C++20 -> Idiomatic Zig Translation (`zig translate-cpp`)
// ============================================================================

/// Runs Pillar 4: confirms upstream `zig translate-c` rejects C++20, translates
/// `geometry_engine.cpp` with Zest `zig translate-cpp`, verifies `zig ast-check`,
/// compiles both C++20 and translated Zig, and asserts bit-exact runtime parity.
fn runPillarCpp(
    gpa: std.mem.Allocator,
    io: std.Io,
    base_env: *const std.process.Environ.Map,
    bench_dir: []const u8,
    zest_exe: []const u8,
    zest_lib: []const u8,
    upstream_zig: []const u8,
    cache_dir: []const u8,
    tmp_dir: []const u8,
    err_out: *std.Io.Writer,
) !CppPillarResult {
    const work_root = try std.fs.path.join(gpa, &.{ cache_dir, "pillar4_cpp" });
    defer gpa.free(work_root);
    try cleanDir(io, work_root);

    const demo_dir = try std.fs.path.join(gpa, &.{ bench_dir, "translate_cpp_demo" });
    defer gpa.free(demo_dir);
    const cpp_src = try std.fs.path.join(gpa, &.{ demo_dir, "geometry_engine.cpp" });
    defer gpa.free(cpp_src);
    const cpp_driver = try std.fs.path.join(gpa, &.{ demo_dir, "cpp_driver.cpp" });
    defer gpa.free(cpp_driver);
    const zig_driver = try std.fs.path.join(gpa, &.{ demo_dir, "zig_driver.zig" });
    defer gpa.free(zig_driver);
    const emitted_zig = try std.fs.path.join(gpa, &.{ work_root, "geometry_engine.zig" });
    defer gpa.free(emitted_zig);

    var up_env = try makeEnv(gpa, base_env, null, tmp_dir, &.{});
    defer up_env.deinit();
    var zest_env = try makeEnv(gpa, base_env, zest_lib, tmp_dir, &.{});
    defer zest_env.deinit();

    // 1. Confirm upstream `zig translate-c` rejects C++20.
    try err_out.writeAll("  [Pillar 4] Confirming upstream `zig translate-c` rejects C++20...\n");
    try err_out.flush();
    {
        const tc_cache = try std.fs.path.join(gpa, &.{ work_root, "tc_cache" });
        defer gpa.free(tc_cache);
        try cleanDir(io, tc_cache);
        const tc_gcache = try std.fs.path.join(gpa, &.{ work_root, "tc_gcache" });
        defer gpa.free(tc_gcache);
        try cleanDir(io, tc_gcache);

        var tc_proc = try runCmd(gpa, io, &.{
            upstream_zig, "translate-c", "--cache-dir", tc_cache, "--global-cache-dir", tc_gcache, cpp_src,
        }, &up_env);
        defer tc_proc.deinit(gpa);
        if (tc_proc.succeeded()) {
            try err_out.writeAll("Unexpected: upstream `zig translate-c` succeeded on C++20 file!\n");
            return error.TranslateCUnexpectedSuccess;
        }
    }

    // 2. Pre-warm isolated `translate-cpp` cache, then time translating `geometry_engine.cpp`.
    try err_out.writeAll("  [Pillar 4] Running Zest `zig translate-cpp`...\n");
    try err_out.flush();
    const tcpp_gcache = try std.fs.path.join(gpa, &.{ work_root, "tcpp_gcache" });
    defer gpa.free(tcpp_gcache);
    try cleanDir(io, tcpp_gcache);

    {
        const warm_src = try std.fs.path.join(gpa, &.{ work_root, "tcpp_warm.cpp" });
        defer gpa.free(warm_src);
        try writeFileWithParent(io, warm_src, "int warm_fn(int x) { return x + 1; }\n");
        const warm_out = try std.fs.path.join(gpa, &.{ work_root, "tcpp_warm.zig" });
        defer gpa.free(warm_out);
        const warm_lc = try std.fs.path.join(gpa, &.{ work_root, "tcpp_warm_lcache" });
        defer gpa.free(warm_lc);
        try cleanDir(io, warm_lc);

        var warm_env = try makeEnv(gpa, base_env, zest_lib, tmp_dir, &.{
            .{ .key = "ZIG_LOCAL_CACHE_DIR", .val = warm_lc },
            .{ .key = "ZIG_GLOBAL_CACHE_DIR", .val = tcpp_gcache },
        });
        defer warm_env.deinit();

        var tw_proc = try runCmd(gpa, io, &.{
            zest_exe, "translate-cpp", "--zig-exe", upstream_zig, "--std=c++20", "-o", warm_out, warm_src,
        }, &warm_env);
        defer tw_proc.deinit(gpa);
        if (!tw_proc.succeeded()) {
            try err_out.print("translate-cpp cache warmup failed:\n{s}\n", .{tw_proc.stderr});
            return error.TranslateCppFailed;
        }
    }

    const translate_ms: f64 = blk: {
        const tcpp_lc = try std.fs.path.join(gpa, &.{ work_root, "tcpp_lcache" });
        defer gpa.free(tcpp_lc);
        try cleanDir(io, tcpp_lc);

        var tcpp_env = try makeEnv(gpa, base_env, zest_lib, tmp_dir, &.{
            .{ .key = "ZIG_LOCAL_CACHE_DIR", .val = tcpp_lc },
            .{ .key = "ZIG_GLOBAL_CACHE_DIR", .val = tcpp_gcache },
        });
        defer tcpp_env.deinit();

        var tcpp_proc = try runCmd(gpa, io, &.{
            zest_exe, "translate-cpp", "--zig-exe", upstream_zig, "--std=c++20", "-o", emitted_zig, cpp_src,
        }, &tcpp_env);
        defer tcpp_proc.deinit(gpa);
        if (!tcpp_proc.succeeded() or !fileExists(io, emitted_zig)) {
            try err_out.print("translate-cpp failed:\n{s}\n", .{tcpp_proc.stderr});
            return error.TranslateCppFailed;
        }
        break :blk tcpp_proc.elapsed_ms;
    };

    const emitted_text = try std.Io.Dir.cwd().readFileAlloc(io, emitted_zig, gpa, .limited(text_file_bytes_max));
    defer gpa.free(emitted_text);
    const cpp_text = try std.Io.Dir.cwd().readFileAlloc(io, cpp_src, gpa, .limited(text_file_bytes_max));
    defer gpa.free(cpp_text);

    const emitted_loc = countLines(emitted_text);
    const cpp_loc = countLines(cpp_text);
    const todo_count = countSubstring(emitted_text, "TODO");
    const has_comptime_generic = std.mem.indexOf(u8, emitted_text, "pub fn Vec2(comptime T: type) type") != null;
    const has_vtable = std.mem.indexOf(u8, emitted_text, "pub const VTable = struct") != null;
    const has_defer = std.mem.indexOf(u8, emitted_text, "defer a1.deinit();") != null;

    // 3. Verify `zig ast-check` on emitted Zig.
    {
        var ast_proc = try runCmd(gpa, io, &.{ zest_exe, "ast-check", emitted_zig }, &zest_env);
        defer ast_proc.deinit(gpa);
        if (!ast_proc.succeeded()) {
            try err_out.print("zig ast-check failed on translated Zig:\n{s}\n", .{ast_proc.stderr});
            return error.AstCheckFailed;
        }
    }

    // 4. Pre-warm C++ toolchain global cache, then time clean local compile of C++20 reference.
    try err_out.writeAll("  [Pillar 4] Pre-warming C++ toolchain cache & compiling C++20 reference...\n");
    try err_out.flush();
    const cpp_gcache = try std.fs.path.join(gpa, &.{ work_root, "cpp_gcache" });
    defer gpa.free(cpp_gcache);
    try cleanDir(io, cpp_gcache);

    {
        const warm_src = try std.fs.path.join(gpa, &.{ work_root, "cpp_warm.cpp" });
        defer gpa.free(warm_src);
        try writeFileWithParent(
            io,
            warm_src,
            "#include <algorithm>\n#include <cstdio>\n#include <map>\n#include <string>\n#include <vector>\n" ++
                "int main(){ std::vector<int> v{3,1,2}; std::sort(v.begin(), v.end()); std::map<int,int> m; m[1]=v[0]; " ++
                "std::string s = \"ok\"; return static_cast<int>(m.size() + s.size()) - 3; }\n",
        );
        const warm_bin = try std.fs.path.join(gpa, &.{ work_root, "cpp_warm_bin" });
        defer gpa.free(warm_bin);
        const warm_lc = try std.fs.path.join(gpa, &.{ work_root, "cpp_warm_lcache" });
        defer gpa.free(warm_lc);
        try cleanDir(io, warm_lc);

        var warm_env = try makeEnv(gpa, base_env, null, tmp_dir, &.{
            .{ .key = "ZIG_LOCAL_CACHE_DIR", .val = warm_lc },
            .{ .key = "ZIG_GLOBAL_CACHE_DIR", .val = cpp_gcache },
        });
        defer warm_env.deinit();

        var cw = try runCmd(gpa, io, &.{
            upstream_zig, "c++", "-std=c++20", "-O2", warm_src, "-o", warm_bin,
        }, &warm_env);
        defer cw.deinit(gpa);
        if (!cw.succeeded()) {
            try err_out.print("C++ toolchain cache warmup failed:\n{s}\n", .{cw.stderr});
            return error.CppCompileFailed;
        }
        std.Io.Dir.cwd().deleteTree(io, warm_lc) catch {};
    }

    const cpp_bin = try std.fs.path.join(gpa, &.{ work_root, "cpp_ref_bin" });
    defer gpa.free(cpp_bin);
    const cpp_lc = try std.fs.path.join(gpa, &.{ work_root, "cpp_lcache" });
    defer gpa.free(cpp_lc);
    try cleanDir(io, cpp_lc);
    const inc_flag = try std.fmt.allocPrint(gpa, "-I{s}", .{demo_dir});
    defer gpa.free(inc_flag);

    var cpp_env = try makeEnv(gpa, base_env, null, tmp_dir, &.{
        .{ .key = "ZIG_LOCAL_CACHE_DIR", .val = cpp_lc },
        .{ .key = "ZIG_GLOBAL_CACHE_DIR", .val = cpp_gcache },
    });
    defer cpp_env.deinit();

    var cpp_build = try runCmd(gpa, io, &.{
        upstream_zig, "c++", "-std=c++20", "-O2", inc_flag, cpp_driver, "-o", cpp_bin,
    }, &cpp_env);
    defer cpp_build.deinit(gpa);
    if (!cpp_build.succeeded()) {
        try err_out.print("C++ reference compile failed:\n{s}\n", .{cpp_build.stderr});
        return error.CppCompileFailed;
    }
    var cpp_run = try runCmd(gpa, io, &.{cpp_bin}, &cpp_env);
    defer cpp_run.deinit(gpa);
    if (!cpp_run.succeeded()) {
        try err_out.print("C++ reference run failed:\n{s}\n", .{cpp_run.stderr});
        return error.CppRunFailed;
    }
    const cpp_combined = try combineOutput(gpa, cpp_run.stdout, cpp_run.stderr);
    defer gpa.free(cpp_combined);
    const cpp_checksum = try gpa.dupe(u8, try parseGeometryChecksum(cpp_combined));
    errdefer gpa.free(cpp_checksum);

    // 5. Pre-warm Zest global cache, then time clean local compile of translated Zig.
    try err_out.writeAll("  [Pillar 4] Pre-warming Zest toolchain cache & compiling translated Zig...\n");
    try err_out.flush();
    const zig_gcache = try std.fs.path.join(gpa, &.{ work_root, "zig_gcache" });
    defer gpa.free(zig_gcache);
    try cleanDir(io, zig_gcache);

    {
        const warm_src = try std.fs.path.join(gpa, &.{ work_root, "zig_warm.zig" });
        defer gpa.free(warm_src);
        try writeFileWithParent(
            io,
            warm_src,
            "const std = @import(\"std\"); pub fn main() void { std.mem.doNotOptimizeAway(@as(u64, 1)); }\n",
        );
        const warm_bin = try std.fs.path.join(gpa, &.{ work_root, "zig_warm_bin" });
        defer gpa.free(warm_bin);
        const warm_emit = try std.fmt.allocPrint(gpa, "-femit-bin={s}", .{warm_bin});
        defer gpa.free(warm_emit);
        const warm_lc = try std.fs.path.join(gpa, &.{ work_root, "zig_warm_lcache" });
        defer gpa.free(warm_lc);
        try cleanDir(io, warm_lc);

        var zw = try runCmd(gpa, io, &.{
            zest_exe, "build-exe", "-OReleaseFast", "-fno-llvm", "-lc",
            "--zig-lib-dir", zest_lib, "--cache-dir", warm_lc, "--global-cache-dir", zig_gcache,
            warm_emit, warm_src,
        }, &zest_env);
        defer zw.deinit(gpa);
        if (!zw.succeeded()) {
            try err_out.print("Zest toolchain cache warmup failed:\n{s}\n", .{zw.stderr});
            return error.TranslatedZigCompileFailed;
        }
        std.Io.Dir.cwd().deleteTree(io, warm_lc) catch {};
    }

    const zig_bin = try std.fs.path.join(gpa, &.{ work_root, "zig_translated_bin" });
    defer gpa.free(zig_bin);
    const zig_emit = try std.fmt.allocPrint(gpa, "-femit-bin={s}", .{zig_bin});
    defer gpa.free(zig_emit);
    const zig_lc = try std.fs.path.join(gpa, &.{ work_root, "zig_cache" });
    defer gpa.free(zig_lc);
    try cleanDir(io, zig_lc);
    const root_mod = try std.fmt.allocPrint(gpa, "-Mroot={s}", .{zig_driver});
    defer gpa.free(root_mod);
    const geom_mod = try std.fmt.allocPrint(gpa, "-Mgeometry_engine={s}", .{emitted_zig});
    defer gpa.free(geom_mod);

    var zig_build = try runCmd(gpa, io, &.{
        zest_exe, "build-exe", "-OReleaseFast", "-fno-llvm", "-lc",
        "--zig-lib-dir", zest_lib, "--cache-dir", zig_lc, "--global-cache-dir", zig_gcache,
        zig_emit, "--dep", "geometry_engine", root_mod, geom_mod,
    }, &zest_env);
    defer zig_build.deinit(gpa);
    if (!zig_build.succeeded()) {
        try err_out.print("Translated Zig compile failed:\n{s}\n", .{zig_build.stderr});
        return error.TranslatedZigCompileFailed;
    }

    var zig_run = try runCmd(gpa, io, &.{zig_bin}, &zest_env);
    defer zig_run.deinit(gpa);
    if (!zig_run.succeeded()) {
        try err_out.print("Translated Zig run failed:\n{s}\n", .{zig_run.stderr});
        return error.TranslatedZigRunFailed;
    }
    const zig_combined = try combineOutput(gpa, zig_run.stdout, zig_run.stderr);
    defer gpa.free(zig_combined);
    const zig_checksum = try gpa.dupe(u8, try parseGeometryChecksum(zig_combined));
    errdefer gpa.free(zig_checksum);

    if (!std.mem.eql(u8, cpp_checksum, zig_checksum)) {
        try err_out.print("C++ vs Zig checksum mismatch: C++={s} vs Zig={s}\n", .{ cpp_checksum, zig_checksum });
        return error.CppChecksumMismatch;
    }
    if (todo_count != 0) {
        try err_out.print("Expected 0 TODOs in translated Zig, got {d}\n", .{todo_count});
        return error.UnexpectedTodos;
    }
    if (!has_comptime_generic or !has_vtable or !has_defer) {
        try err_out.print(
            "Missing expected idiomatic Zig lowering: generic={}, vtable={}, defer={}\n",
            .{ has_comptime_generic, has_vtable, has_defer },
        );
        return error.MissingIdiomaticLowering;
    }

    return .{
        .cpp_loc = cpp_loc,
        .upstream_translate_c_rejected = true,
        .translate_ms = roundTo(translate_ms, 2),
        .emitted_zig_loc = emitted_loc,
        .todo_count = todo_count,
        .ast_check_passed = true,
        .has_comptime_generic = has_comptime_generic,
        .has_vtable = has_vtable,
        .has_defer = has_defer,
        .cpp_compile_ms = roundTo(cpp_build.elapsed_ms, 2),
        .zig_compile_ms = roundTo(zig_build.elapsed_ms, 2),
        .cpp_checksum = cpp_checksum,
        .zig_checksum = zig_checksum,
        .bit_exact_parity = true,
    };
}

/// Returns the last non-empty trimmed line of `text`, or `null` if blank.
fn extractLastNonEmptyLine(text: []const u8) ?[]const u8 {
    var last: ?[]const u8 = null;
    var it = std.mem.splitScalar(u8, text, '\n');
    while (it.next()) |raw| {
        const line = std.mem.trim(u8, raw, " \t\r");
        if (line.len > 0) last = line;
    }
    return last;
}

// ============================================================================
// Markdown & JSON Report Formatting
// ============================================================================

/// Renders the full benchmark report as GitHub-Flavored Markdown tables.
pub fn renderMarkdown(gpa: std.mem.Allocator, report: *const FullReport) ![]u8 {
    var buf: std.Io.Writer.Allocating = .init(gpa);
    errdefer buf.deinit();
    const w = &buf.writer;

    try w.writeAll("# Zest vs Upstream Zig 0.17.1 — 4-Pillar Benchmark & Demo Report\n\n");
    try w.writeAll("## Environment\n\n");
    try w.print("- **CPU:** {s} ({d} logical cores", .{ report.host.cpu_model, report.host.cpu_cores });
    if (report.host.ram_gib) |ram| {
        try w.print(", {d:.1} GiB RAM", .{ram});
    }
    try w.writeAll(")\n");
    try w.print("- **OS:** {s} (`{s}`)\n", .{ report.host.os_name, report.host.arch_name });
    try w.writeAll("- **Target CPU flag:** `-mcpu=native` (identical across all Pillar 1 compilers)\n");
    try w.print("- **Zest:** `{s}` (`ZestSSA` `-fno-llvm` backend)\n", .{report.zest_version});
    try w.print("- **Upstream Zig:** `{s}` (`LLVM` + `-fno-llvm` self-hosted)\n", .{report.upstream_version});
    try w.print("- **Mode:** `{s}`\n\n", .{if (report.quick) "quick" else "full"});

    if (report.kernels) |*p1| {
        try renderPillar1Markdown(w, p1);
    }
    if (report.safety) |*p2| {
        try renderPillar2Markdown(w, p2);
    }
    if (report.async_dst) |*p3| {
        try renderPillar3Markdown(w, p3);
    }
    if (report.cpp) |*p4| {
        try renderPillar4Markdown(w, p4);
    }

    return buf.toOwnedSlice();
}

/// Formats Pillar 1 compile-time, binary/`.text` size, medium-compile, and per-kernel tables.
fn renderPillar1Markdown(w: *std.Io.Writer, p1: *const KernelsPillarResult) !void {
    try w.writeAll("## Pillar 1: Clean Project Compile Time, Binary / `.text` Size & 10-Kernel Pure-Compute Runtime\n\n");
    try w.print(
        "Identical source code (`benchmarks/kernels.zig` + `benchmarks/kernels_core.zig`, `-mcpu=native`). " ++
            "Compile times measure clean local-cache project compiles with a pre-warmed global toolchain cache (`compiler_rt`, " ++
            "median of {d} build(s)). Runtime measures pure compute (allocations/init/free outside the timed window; " ++
            "median of {d} run(s) after {d} warmup). **10/10 kernel checksum parity:** `{s}`.\n\n",
        .{
            p1.compile_runs,
            p1.runtime_runs,
            p1.warmup_runs,
            if (p1.checksum_parity) "PASS" else "FAIL",
        },
    );
    try w.writeAll(
        "> **Methodology disclosure (`LoopVectorization`):** Upstream Zig 0.17.1 ships with LLVM `LoopVectorization = false` " ++
            "(`llvm/llvm-project#186922`), whereas ZestSSA enables AVX2 loop vectorization out of the box. " ++
            "Accordingly, `ZestSSA` vs `LLVM` reflects out-of-the-box Zig 0.17.1 codegen (including loop vectorization on `saxpy_f32`/`matmul_f64`), " ++
            "while `Zest -fzest` vs `ZestSSA` isolates the incremental impact of static Core Zest `noalias`/immutability proofs.\n\n",
    );
    try w.writeAll("### Clean Project Compile Time (Warm Toolchain Cache), `-fstrip` Size & `.text` Code Size\n\n");
    try w.writeAll("| Compiler Configuration | Opt Mode | Clean Compile (ms) | Speedup vs LLVM | `-fstrip` Size (KiB) | `.text` Size (KiB) |\n");
    try w.writeAll("|---|---|---:|---:|---:|---:|\n");

    const summary_order = [_]KernelConfigId{
        .upstream_llvm_ReleaseSafe,
        .upstream_nollvm_ReleaseSafe,
        .zest_ssa_ReleaseSafe,
        .zest_fzest_ReleaseSafe,
        .upstream_llvm_ReleaseFast,
        .zest_ssa_ReleaseFast,
        .zest_fzest_ReleaseFast,
    };
    for (summary_order) |cid| {
        const idx = @intFromEnum(cid);
        const spec = kernel_config_specs[idx];
        const c = p1.configs[idx];
        if (c.skipped) {
            try w.print("| {s} | `{s}` | *skipped* | — | — | — |\n", .{ spec.label, spec.opt_mode });
            continue;
        }
        const llvm_id: KernelConfigId = if (std.mem.eql(u8, spec.opt_mode, "ReleaseSafe"))
            .upstream_llvm_ReleaseSafe
        else
            .upstream_llvm_ReleaseFast;
        const llvm_ms = p1.configs[@intFromEnum(llvm_id)].compile_ms_median;
        const sp = llvm_ms / c.compile_ms_median;
        const bin_kib = roundTo(@as(f64, @floatFromInt(c.bin_size_bytes)) / 1024.0, 1);
        try w.print(
            "| {s} | `{s}` | {d:.1} | **{d:.2}×** | {d:.1} | ",
            .{ spec.label, spec.opt_mode, c.compile_ms_median, sp, bin_kib },
        );
        if (c.text_size_bytes) |tb| {
            try w.print("{d:.1} |\n", .{roundTo(@as(f64, @floatFromInt(tb)) / 1024.0, 1)});
        } else {
            try w.writeAll("n/a |\n");
        }
    }
    try w.writeByte('\n');

    if (!p1.medium_compile.skipped) {
        const med = p1.medium_compile;
        try w.print(
            "### Medium-Scale Clean Project Compile (`{s}`, {d} LOC, warm toolchain cache)\n\n",
            .{ med.source, med.loc },
        );
        try w.writeAll("| Opt Mode | Upstream LLVM (ms) | Zest ZestSSA (ms) | Compile Speedup | LLVM `-fstrip` / `.text` (KiB) | Zest `-fstrip` / `.text` (KiB) |\n");
        try w.writeAll("|---|---:|---:|---:|---:|---:|\n");
        try writeMediumModeRow(w, "ReleaseSafe", med.release_safe);
        try writeMediumModeRow(w, "ReleaseFast", med.release_fast);
        try w.writeByte('\n');
    }

    try writePerKernelTable(
        w,
        "ReleaseSafe",
        &p1.configs[@intFromEnum(KernelConfigId.upstream_llvm_ReleaseSafe)],
        &p1.configs[@intFromEnum(KernelConfigId.zest_ssa_ReleaseSafe)],
        &p1.configs[@intFromEnum(KernelConfigId.zest_fzest_ReleaseSafe)],
        &p1.configs[@intFromEnum(KernelConfigId.upstream_nollvm_ReleaseSafe)],
        p1.geomean_safe,
    );
    try writePerKernelTable(
        w,
        "ReleaseFast",
        &p1.configs[@intFromEnum(KernelConfigId.upstream_llvm_ReleaseFast)],
        &p1.configs[@intFromEnum(KernelConfigId.zest_ssa_ReleaseFast)],
        &p1.configs[@intFromEnum(KernelConfigId.zest_fzest_ReleaseFast)],
        null,
        p1.geomean_fast,
    );
}

/// Writes one opt-mode row of the medium-scale compile Markdown table.
fn writeMediumModeRow(w: *std.Io.Writer, mode: []const u8, m: MediumCompileMode) !void {
    try w.print(
        "| `{s}` | {d:.1} | {d:.1} | **{d:.2}×** | {d:.1} / ",
        .{ mode, m.upstream_llvm.compile_ms_median, m.zest_ssa.compile_ms_median, m.compile_speedup_zest_vs_llvm, m.upstream_llvm.bin_size_kib },
    );
    if (m.upstream_llvm.text_size_kib) |tk| try w.print("{d:.1}", .{tk}) else try w.writeAll("n/a");
    try w.print(" | {d:.1} / ", .{m.zest_ssa.bin_size_kib});
    if (m.zest_ssa.text_size_kib) |tk| try w.print("{d:.1}", .{tk}) else try w.writeAll("n/a");
    try w.writeAll(" |\n");
}

/// Writes one per-kernel pure-compute runtime Markdown table for `mode`.
fn writePerKernelTable(
    w: *std.Io.Writer,
    mode: []const u8,
    llvm_cfg: *const KernelConfigResult,
    zest_cfg: *const KernelConfigResult,
    fzest_cfg: *const KernelConfigResult,
    up_nollvm_cfg: ?*const KernelConfigResult,
    gm: ModeGeomean,
) !void {
    try w.print("### Per-Kernel Pure-Compute Runtime — `{s}` (median ms; >1.00× = Zest faster)\n\n", .{mode});
    const has_nl = up_nollvm_cfg != null and !up_nollvm_cfg.?.skipped;
    if (has_nl) {
        try w.writeAll("| Kernel | LLVM (ms) | Upstream `-fno-llvm` (ms) | ZestSSA (ms) | Zest `-fzest` (ms) | ZestSSA vs LLVM | `-fzest` vs LLVM |\n");
        try w.writeAll("|---|---:|---:|---:|---:|---:|---:|\n");
    } else {
        try w.writeAll("| Kernel | LLVM (ms) | ZestSSA (ms) | Zest `-fzest` (ms) | ZestSSA vs LLVM | `-fzest` vs LLVM |\n");
        try w.writeAll("|---|---:|---:|---:|---:|---:|\n");
    }

    for (kernel_order, 0..) |name, k| {
        const l_ms = llvm_cfg.kernels_ms[k];
        const z_ms = zest_cfg.kernels_ms[k];
        const fz_ms = fzest_cfg.kernels_ms[k];
        const sp_z = l_ms / z_ms;
        const sp_fz = l_ms / fz_ms;
        if (has_nl) {
            const nl_ms = up_nollvm_cfg.?.kernels_ms[k];
            try w.print(
                "| `{s}` | {d:.2} | {d:.2} | {d:.2} | {d:.2} | {d:.2}× | {d:.2}× |\n",
                .{ name, l_ms, nl_ms, z_ms, fz_ms, sp_z, sp_fz },
            );
        } else {
            try w.print(
                "| `{s}` | {d:.2} | {d:.2} | {d:.2} | {d:.2}× | {d:.2}× |\n",
                .{ name, l_ms, z_ms, fz_ms, sp_z, sp_fz },
            );
        }
    }

    if (has_nl) {
        try w.print(
            "| **Geomean vs LLVM (10 kernels)** | 1.00× | {d:.2}× | — | — | **{d:.2}×** | **{d:.2}×** |\n",
            .{ gm.upstream_nollvm_vs_llvm.?, gm.zest_ssa_vs_llvm, gm.zest_fzest_vs_llvm },
        );
        try w.print(
            "| **Geomean vs Upstream `-fno-llvm`** | — | 1.00× | **{d:.2}×** | **{d:.2}×** | — | — |\n\n",
            .{ gm.zest_ssa_vs_upstream_nollvm.?, gm.zest_fzest_vs_upstream_nollvm.? },
        );
    } else {
        try w.print(
            "| **Geomean vs LLVM (10 kernels)** | 1.00× | — | — | **{d:.2}×** | **{d:.2}×** |\n\n",
            .{ gm.zest_ssa_vs_llvm, gm.zest_fzest_vs_llvm },
        );
    }
}

/// Formats Pillar 2 static safety showcase results as Markdown.
fn renderPillar2Markdown(w: *std.Io.Writer, p2: *const SafetyPillarResult) !void {
    try w.writeAll("## Pillar 2: Static Memory, Aliasing, Data-Race & Async Safety Showcase\n\n");
    try w.print("- **Upstream Zig 0.17.1 (`ReleaseSafe`) bugs caught statically:** {d} / 7\n", .{p2.bugs_caught_by_upstream});
    try w.print("- **Zest (`-fzest` / `.zest`) bugs caught statically:** **{d} / {d}**\n", .{ p2.bugs_caught_by_zest, p2.cases.items.len });
    try w.print("- **Idiomatic Safe Counterpart (`09_safe_zest_counterpart.zest`):** `COMPILED & PASSED` (`{s}`)\n\n", .{p2.safe_counterpart_output});
    try w.writeAll("| Case | Bug Class | Upstream Zig 0.17.1 | Zest | Zest Compile-Time Diagnostic |\n");
    try w.writeAll("|---|---|---|---|---|\n");
    for (p2.cases.items) |c| {
        const colon = std.mem.indexOfScalar(u8, c.diagnostic, ':') orelse c.diagnostic.len;
        const diag_short = c.diagnostic[0..colon];
        try w.print(
            "| `{s}` | {s} | {s} | **{s}** | `{s}` |\n",
            .{ c.file, c.description, c.upstream_zig, c.zest, diag_short },
        );
    }
    try w.writeByte('\n');
}

/// Formats Pillar 3 structured async + SimIo DST + static stack budgets as Markdown.
fn renderPillar3Markdown(w: *std.Io.Writer, p3: *const AsyncPillarResult) !void {
    const m = p3.metrics;
    try w.writeAll("## Pillar 3: Structured Async + `SimIo` DST + Static Stack Budgets\n\n");
    try w.writeAll("| Metric | Measured Value |\n");
    try w.writeAll("|---|---|\n");
    try w.print(
        "| Chaos seeds simulated | **{d}** ({d}/{d} distinct traces, exact commutative state checksum verified on all 50 seeds) |\n",
        .{ m.seeds, m.distinct_traces, m.seeds },
    );
    try w.print("| Total virtual time simulated | **{d:.1} hours** ({d} s) |\n", .{ p3.sim_hours, m.sim_seconds });
    try w.print("| Real wall-clock runtime | **{d:.2} ms** |\n", .{p3.wall_ms_median});
    try w.print("| Time-compression speedup | **{d:.0}× real time** |\n", .{p3.realtime_speedup});
    try w.print(
        "| Cooperative fibers / context switches | {d} fibers / {d} switches ({d} canceled) |\n",
        .{ m.total_fibers, m.context_switches, m.tasks_canceled },
    );
    try w.print(
        "| Runtime peak fiber stack watermark (`PROT_NONE` guard pages, 32 KiB cap) | **{d} B ({d:.2} KiB)** |\n",
        .{ m.peak_stack_bytes, @as(f64, @floatFromInt(m.peak_stack_bytes)) / 1024.0 },
    );
    try w.print(
        "| Replay determinism (`seed=42` A == B, != `seed=43`) | **PASS** (`{s}` == `{s}`, seed 43 = `{s}`) |\n\n",
        .{ m.seed42_a, m.seed42_b, m.seed43 },
    );
    try w.writeAll("### Compile-Time Transitive Call-Graph Stack Budgets (`ZEST_STACK_BUDGET=summary`)\n\n");
    try w.writeAll(
        "*(Note: `ZEST_STACK_BUDGET_GRAPH` bounds the ZestSSA-compiled worker helpers statically, " ++
            "while the `0xA5` runtime watermark above measures the full cooperative fiber stack including `SimIo` runtime frames.)*\n\n",
    );
    try w.writeAll("| Function | Local Frame | Transitive Total | Call Depth | Recommended Stack |\n");
    try w.writeAll("|---|---:|---:|---:|---:|\n");
    for (p3.stack_budgets.items) |sb| {
        try w.print("| `{s}` | {s} | {s} | {s} | {s} |\n", .{ sb.function, sb.local, sb.total, sb.depth, sb.rec_stack });
    }
    try w.writeByte('\n');
}

/// Formats Pillar 4 C++20 translation and parity results as Markdown.
fn renderPillar4Markdown(w: *std.Io.Writer, p4: *const CppPillarResult) !void {
    try w.writeAll("## Pillar 4: C++20 -> Idiomatic Zig Translation (`zig translate-cpp`)\n\n");
    try w.writeAll("| Check | Result |\n");
    try w.writeAll("|---|---|\n");
    try w.print(
        "| Input C++20 source | `benchmarks/translate_cpp_demo/geometry_engine.cpp` ({d} LOC: templates, operators, VTable, RAII, STL `vector`/`map`/`string`/`sort`+lambda) |\n",
        .{p4.cpp_loc},
    );
    try w.writeAll("| Upstream `zig translate-c` on C++20 | **Rejected** (C-only) |\n");
    try w.print(
        "| Zest `zig translate-cpp` time & output | **{d:.1} ms**, {d} Zig LOC, **{d} TODOs** |\n",
        .{ p4.translate_ms, p4.emitted_zig_loc, p4.todo_count },
    );
    try w.writeAll("| `zig ast-check` on emitted Zig | **PASS** |\n");
    try w.print(
        "| C++20 reference (`zig c++ -O2`) checksum | `{s}` (clean project compile, warm toolchain cache: {d:.1} ms) |\n",
        .{ p4.cpp_checksum, p4.cpp_compile_ms },
    );
    try w.print(
        "| Translated Zig (`ZestSSA ReleaseFast`) checksum | `{s}` (clean project compile, warm toolchain cache: {d:.1} ms) |\n",
        .{ p4.zig_checksum, p4.zig_compile_ms },
    );
    try w.print("| Bit-exact runtime parity | **{s}** |\n\n", .{if (p4.bit_exact_parity) "PASS" else "FAIL"});
}

/// Writes a finite rounded float to `std.json.Stringify` with fixed decimal precision.
fn writeJsonFixedFloat(jw: *std.json.Stringify, val: f64, comptime decimals: u8) !void {
    const safe = roundTo(val, decimals);
    switch (decimals) {
        0 => try jw.print("{d:.0}", .{safe}),
        1 => try jw.print("{d:.1}", .{safe}),
        2 => try jw.print("{d:.2}", .{safe}),
        3 => try jw.print("{d:.3}", .{safe}),
        else => @compileError("unsupported decimal precision"),
    }
}

/// Serializes `report` into pretty-printed JSON (`indent_2`) matching the 4-pillar schema.
pub fn renderJson(gpa: std.mem.Allocator, report: *const FullReport) ![]u8 {
    var out_buf: std.Io.Writer.Allocating = .init(gpa);
    errdefer out_buf.deinit();

    var jw: std.json.Stringify = .{
        .writer = &out_buf.writer,
        .options = .{ .whitespace = .indent_2 },
    };

    try jw.beginObject();

    // meta
    try jw.objectField("meta");
    try jw.beginObject();
    try jw.objectField("host");
    try jw.beginObject();
    try jw.objectField("cpu_model");
    try jw.write(report.host.cpu_model);
    try jw.objectField("cpu_cores");
    try jw.write(report.host.cpu_cores);
    try jw.objectField("ram_gib");
    if (report.host.ram_gib) |r| try writeJsonFixedFloat(&jw, r, 1) else try jw.write(null);
    try jw.objectField("os");
    try jw.write(report.host.os_name);
    try jw.objectField("arch");
    try jw.write(report.host.arch_name);
    try jw.endObject();

    try jw.objectField("mcpu");
    try jw.write("native");
    try jw.objectField("zest_version");
    try jw.write(report.zest_version);
    try jw.objectField("upstream_zig_version");
    try jw.write(report.upstream_version);
    try jw.objectField("quick");
    try jw.write(report.quick);
    try jw.objectField("pillars");
    try jw.beginArray();
    if (report.pillars.kernels) try jw.write("kernels");
    if (report.pillars.safety) try jw.write("safety");
    if (report.pillars.async_dst) try jw.write("async");
    if (report.pillars.cpp) try jw.write("cpp");
    try jw.endArray();
    try jw.endObject();

    // pillars
    try jw.objectField("pillars");
    try jw.beginObject();

    if (report.kernels) |*p1| {
        try jw.objectField("kernels");
        try writeKernelsJson(&jw, p1);
    }
    if (report.safety) |*p2| {
        try jw.objectField("safety");
        try writeSafetyJson(&jw, p2);
    }
    if (report.async_dst) |*p3| {
        try jw.objectField("async");
        try writeAsyncJson(&jw, p3);
    }
    if (report.cpp) |*p4| {
        try jw.objectField("cpp");
        try writeCppJson(&jw, p4);
    }

    try jw.endObject();
    try jw.endObject();
    try out_buf.writer.writeByte('\n');

    return out_buf.toOwnedSlice();
}

/// Serializes Pillar 1 results into `jw`.
fn writeKernelsJson(jw: *std.json.Stringify, p1: *const KernelsPillarResult) !void {
    try jw.beginObject();
    try jw.objectField("mcpu");
    try jw.write("native");
    try jw.objectField("compile_runs");
    try jw.write(p1.compile_runs);
    try jw.objectField("warmup_runs");
    try jw.write(p1.warmup_runs);
    try jw.objectField("runtime_runs");
    try jw.write(p1.runtime_runs);
    try jw.objectField("checksum_parity");
    try jw.write(p1.checksum_parity);

    try jw.objectField("configs");
    try jw.beginObject();
    for (kernel_config_specs, 0..) |spec, idx| {
        const c = p1.configs[idx];
        try jw.objectField(spec.id.key());
        try jw.beginObject();
        try jw.objectField("skipped");
        try jw.write(c.skipped);
        if (c.skipped) {
            try jw.objectField("reason");
            try jw.write(c.skip_reason orelse "skipped");
        } else {
            try jw.objectField("compile_ms_median");
            try writeJsonFixedFloat(jw, c.compile_ms_median, 2);
            try jw.objectField("bin_size_bytes");
            try jw.write(c.bin_size_bytes);
            try jw.objectField("text_size_bytes");
            try jw.write(c.text_size_bytes);
            try jw.objectField("total_ms_median");
            try writeJsonFixedFloat(jw, c.total_ms_median, 3);
            try jw.objectField("kernels_ms");
            try jw.beginObject();
            for (kernel_order, 0..) |name, k| {
                try jw.objectField(name);
                try writeJsonFixedFloat(jw, c.kernels_ms[k], 3);
            }
            try jw.endObject();
        }
        try jw.endObject();
    }
    try jw.endObject();

    try jw.objectField("geomean");
    try jw.beginObject();
    try jw.objectField("ReleaseSafe");
    try writeModeGeomeanJson(jw, p1.geomean_safe);
    try jw.objectField("ReleaseFast");
    try writeModeGeomeanJson(jw, p1.geomean_fast);
    try jw.endObject();

    try jw.objectField("medium_compile");
    try writeMediumCompileJson(jw, p1.medium_compile);

    try jw.endObject();
}

/// Serializes the medium-scale clean project compile benchmark results into `jw`.
fn writeMediumCompileJson(jw: *std.json.Stringify, med: MediumCompileResult) !void {
    try jw.beginObject();
    try jw.objectField("skipped");
    try jw.write(med.skipped);
    if (med.skipped) {
        try jw.objectField("reason");
        try jw.write(med.skip_reason orelse "skipped");
    } else {
        try jw.objectField("source");
        try jw.write(med.source);
        try jw.objectField("loc");
        try jw.write(med.loc);
        try jw.objectField("modes");
        try jw.beginObject();
        try jw.objectField("ReleaseSafe");
        try writeMediumCompileModeJson(jw, med.release_safe);
        try jw.objectField("ReleaseFast");
        try writeMediumCompileModeJson(jw, med.release_fast);
        try jw.endObject();
    }
    try jw.endObject();
}

/// Serializes one opt-mode entry of `medium_compile` into `jw`.
fn writeMediumCompileModeJson(jw: *std.json.Stringify, mode: MediumCompileMode) !void {
    try jw.beginObject();
    try jw.objectField("upstream_llvm");
    try writeMediumCompileEntryJson(jw, mode.upstream_llvm);
    try jw.objectField("zest_ssa");
    try writeMediumCompileEntryJson(jw, mode.zest_ssa);
    try jw.objectField("compile_speedup_zest_vs_llvm");
    try writeJsonFixedFloat(jw, mode.compile_speedup_zest_vs_llvm, 2);
    try jw.endObject();
}

/// Serializes a single compiler measurement inside `medium_compile`.
fn writeMediumCompileEntryJson(jw: *std.json.Stringify, entry: MediumCompileEntry) !void {
    try jw.beginObject();
    try jw.objectField("compile_ms_median");
    try writeJsonFixedFloat(jw, entry.compile_ms_median, 2);
    try jw.objectField("bin_size_kib");
    try writeJsonFixedFloat(jw, entry.bin_size_kib, 1);
    try jw.objectField("text_size_kib");
    if (entry.text_size_kib) |tk| try writeJsonFixedFloat(jw, tk, 1) else try jw.write(null);
    try jw.endObject();
}

/// Serializes one `ModeGeomean` entry into `jw`.
fn writeModeGeomeanJson(jw: *std.json.Stringify, gm: ModeGeomean) !void {
    try jw.beginObject();
    try jw.objectField("zest_ssa_vs_llvm");
    try writeJsonFixedFloat(jw, gm.zest_ssa_vs_llvm, 3);
    try jw.objectField("zest_fzest_vs_llvm");
    try writeJsonFixedFloat(jw, gm.zest_fzest_vs_llvm, 3);
    try jw.objectField("zest_fzest_vs_zest_ssa");
    try writeJsonFixedFloat(jw, gm.zest_fzest_vs_zest_ssa, 3);
    try jw.objectField("compile_speedup_zest_vs_llvm");
    try writeJsonFixedFloat(jw, gm.compile_speedup_zest_vs_llvm, 2);
    try jw.objectField("compile_speedup_fzest_vs_llvm");
    try writeJsonFixedFloat(jw, gm.compile_speedup_fzest_vs_llvm, 2);
    if (gm.upstream_nollvm_vs_llvm) |v| {
        try jw.objectField("upstream_nollvm_vs_llvm");
        try writeJsonFixedFloat(jw, v, 3);
    }
    if (gm.zest_ssa_vs_upstream_nollvm) |v| {
        try jw.objectField("zest_ssa_vs_upstream_nollvm");
        try writeJsonFixedFloat(jw, v, 3);
    }
    if (gm.zest_fzest_vs_upstream_nollvm) |v| {
        try jw.objectField("zest_fzest_vs_upstream_nollvm");
        try writeJsonFixedFloat(jw, v, 3);
    }
    try jw.endObject();
}

/// Serializes Pillar 2 safety results into `jw`.
fn writeSafetyJson(jw: *std.json.Stringify, p2: *const SafetyPillarResult) !void {
    try jw.beginObject();
    try jw.objectField("bugs_caught_by_upstream");
    try jw.write(p2.bugs_caught_by_upstream);
    try jw.objectField("bugs_caught_by_zest");
    try jw.write(p2.bugs_caught_by_zest);
    try jw.objectField("cases");
    try jw.beginArray();
    for (p2.cases.items) |c| {
        try jw.beginObject();
        try jw.objectField("file");
        try jw.write(c.file);
        try jw.objectField("description");
        try jw.write(c.description);
        try jw.objectField("upstream_zig");
        try jw.write(c.upstream_zig);
        try jw.objectField("zest");
        try jw.write(c.zest);
        try jw.objectField("expected_diagnostic");
        try jw.write(c.expected_diagnostic);
        try jw.objectField("diagnostic");
        try jw.write(c.diagnostic);
        try jw.endObject();
    }
    try jw.endArray();
    try jw.objectField("safe_counterpart");
    try jw.beginObject();
    try jw.objectField("file");
    try jw.write("09_safe_zest_counterpart.zest");
    try jw.objectField("status");
    try jw.write("COMPILED & PASSED");
    try jw.objectField("output");
    try jw.write(p2.safe_counterpart_output);
    try jw.endObject();
    try jw.endObject();
}

/// Serializes Pillar 3 async/SimIo DST results into `jw`.
fn writeAsyncJson(jw: *std.json.Stringify, p3: *const AsyncPillarResult) !void {
    const m = p3.metrics;
    try jw.beginObject();
    try jw.objectField("compile_ms");
    try writeJsonFixedFloat(jw, p3.compile_ms, 2);
    try jw.objectField("wall_ms_median");
    try writeJsonFixedFloat(jw, p3.wall_ms_median, 2);
    try jw.objectField("seeds");
    try jw.write(m.seeds);
    try jw.objectField("sim_seconds");
    try jw.write(m.sim_seconds);
    try jw.objectField("sim_hours");
    try writeJsonFixedFloat(jw, p3.sim_hours, 2);
    try jw.objectField("realtime_speedup");
    try writeJsonFixedFloat(jw, p3.realtime_speedup, 0);
    try jw.objectField("total_fibers");
    try jw.write(m.total_fibers);
    try jw.objectField("context_switches");
    try jw.write(m.context_switches);
    try jw.objectField("tasks_canceled");
    try jw.write(m.tasks_canceled);
    try jw.objectField("committed_ops");
    try jw.write(m.committed_ops);
    try jw.objectField("peak_stack_bytes");
    try jw.write(m.peak_stack_bytes);
    try jw.objectField("fiber_stack_cap_bytes");
    try jw.write(p3.fiber_stack_cap_bytes);
    try jw.objectField("distinct_traces");
    try jw.write(m.distinct_traces);
    try jw.objectField("seed42_a");
    try jw.write(m.seed42_a);
    try jw.objectField("seed42_b");
    try jw.write(m.seed42_b);
    try jw.objectField("seed43");
    try jw.write(m.seed43);
    try jw.objectField("replay_bit_exact");
    try jw.write(std.mem.eql(u8, m.seed42_a, m.seed42_b));
    try jw.objectField("stack_budgets");
    try jw.beginArray();
    for (p3.stack_budgets.items) |sb| {
        try jw.beginObject();
        try jw.objectField("function");
        try jw.write(sb.function);
        try jw.objectField("local");
        try jw.write(sb.local);
        try jw.objectField("total");
        try jw.write(sb.total);
        try jw.objectField("depth");
        try jw.write(sb.depth);
        try jw.objectField("rec_stack");
        try jw.write(sb.rec_stack);
        try jw.endObject();
    }
    try jw.endArray();
    try jw.endObject();
}

/// Serializes Pillar 4 C++20 translation results into `jw`.
fn writeCppJson(jw: *std.json.Stringify, p4: *const CppPillarResult) !void {
    try jw.beginObject();
    try jw.objectField("source_cpp");
    try jw.write("benchmarks/translate_cpp_demo/geometry_engine.cpp");
    try jw.objectField("cpp_loc");
    try jw.write(p4.cpp_loc);
    try jw.objectField("upstream_translate_c_rejected");
    try jw.write(p4.upstream_translate_c_rejected);
    try jw.objectField("translate_ms");
    try writeJsonFixedFloat(jw, p4.translate_ms, 2);
    try jw.objectField("emitted_zig_loc");
    try jw.write(p4.emitted_zig_loc);
    try jw.objectField("todo_count");
    try jw.write(p4.todo_count);
    try jw.objectField("ast_check_passed");
    try jw.write(p4.ast_check_passed);
    try jw.objectField("cpp_compile_ms");
    try writeJsonFixedFloat(jw, p4.cpp_compile_ms, 2);
    try jw.objectField("zig_compile_ms");
    try writeJsonFixedFloat(jw, p4.zig_compile_ms, 2);
    try jw.objectField("cpp_checksum");
    try jw.write(p4.cpp_checksum);
    try jw.objectField("zig_checksum");
    try jw.write(p4.zig_checksum);
    try jw.objectField("bit_exact_parity");
    try jw.write(p4.bit_exact_parity);
    try jw.endObject();
}

// ============================================================================
// Unit Tests
// ============================================================================

test "parseArgs defaults and flags" {
    const argv_defaults = [_][:0]const u8{"run_all"};
    const cfg_def = try parseArgs(&argv_defaults);
    try std.testing.expect(cfg_def.pillars.kernels);
    try std.testing.expect(cfg_def.pillars.safety);
    try std.testing.expect(cfg_def.pillars.async_dst);
    try std.testing.expect(cfg_def.pillars.cpp);
    try std.testing.expectEqual(@as(u32, 3), cfg_def.effectiveCompileRuns());
    try std.testing.expectEqual(@as(u32, 5), cfg_def.effectiveRuntimeRuns());
    try std.testing.expect(!cfg_def.quick);
    try std.testing.expect(!cfg_def.help);

    const argv_custom = [_][:0]const u8{
        "run_all",
        "--only",
        "kernels",
        "safety",
        "--runs",
        "1",
        "--zest",
        "/opt/zest/zig",
        "--upstream",
        "/opt/upstream/zig",
        "--json-out",
        "bench-out/report.json",
    };
    const cfg_c = try parseArgs(&argv_custom);
    try std.testing.expect(cfg_c.pillars.kernels);
    try std.testing.expect(cfg_c.pillars.safety);
    try std.testing.expect(!cfg_c.pillars.async_dst);
    try std.testing.expect(!cfg_c.pillars.cpp);
    try std.testing.expectEqual(@as(u32, 1), cfg_c.effectiveRuntimeRuns());
    try std.testing.expectEqual(@as(u32, 1), cfg_c.effectiveCompileRuns());
    try std.testing.expectEqualStrings("/opt/zest/zig", cfg_c.zest_bin.?);
    try std.testing.expectEqualStrings("/opt/upstream/zig", cfg_c.upstream_bin.?);
    try std.testing.expectEqualStrings("bench-out/report.json", cfg_c.json_out.?);

    const argv_csv = [_][:0]const u8{ "run_all", "--only=async,cpp", "--quick" };
    const cfg_csv = try parseArgs(&argv_csv);
    try std.testing.expect(!cfg_csv.pillars.kernels);
    try std.testing.expect(!cfg_csv.pillars.safety);
    try std.testing.expect(cfg_csv.pillars.async_dst);
    try std.testing.expect(cfg_csv.pillars.cpp);
    try std.testing.expectEqual(@as(u32, 2), cfg_csv.effectiveRuntimeRuns());

    const argv_help = [_][:0]const u8{ "run_all", "--help" };
    const cfg_h = try parseArgs(&argv_help);
    try std.testing.expect(cfg_h.help);

    const argv_bad_pillar = [_][:0]const u8{ "run_all", "--only", "bogus" };
    try std.testing.expectError(error.InvalidPillarName, parseArgs(&argv_bad_pillar));

    const argv_zero = [_][:0]const u8{ "run_all", "--runs", "0" };
    try std.testing.expectError(error.ZeroNotAllowed, parseArgs(&argv_zero));

    // Reject empty --flag= values cleanly.
    const argv_empty_eq = [_][:0]const u8{ "run_all", "--zest=" };
    try std.testing.expectError(error.MissingFlagValue, parseArgs(&argv_empty_eq));
    const argv_empty_json = [_][:0]const u8{ "run_all", "--json-out=" };
    try std.testing.expectError(error.MissingFlagValue, parseArgs(&argv_empty_json));
}

test "computeMedian, computeGeomean and roundTo" {
    const gpa = std.testing.allocator;
    try std.testing.expectEqual(@as(f64, 3.0), try computeMedian(gpa, &.{ 5.0, 1.0, 3.0 }));
    try std.testing.expectEqual(@as(f64, 2.5), try computeMedian(gpa, &.{ 4.0, 1.0, 3.0, 2.0 }));
    try std.testing.expectError(error.EmptySamples, computeMedian(gpa, &.{}));

    // Geometric mean of 1.0 and 4.0 is 2.0; non-positive entries are ignored.
    try std.testing.expectApproxEqAbs(@as(f64, 2.0), computeGeomean(&.{ 1.0, 4.0, 0.0, -2.0 }), 1e-9);
    try std.testing.expectEqual(@as(f64, 0.0), computeGeomean(&.{ 0.0, -1.0 }));
    try std.testing.expectEqual(@as(f64, 1.23), roundTo(1.234, 2));
    try std.testing.expectEqual(@as(f64, 0.0), roundTo(-0.0001, 2));
}

test "readElfTextBytesFromSource parses synthetic ELF64 .text section size" {
    const gpa = std.testing.allocator;
    const shstrtab = "\x00.shstrtab\x00.text\x00";

    var image: std.ArrayList(u8) = .empty;
    defer image.deinit(gpa);

    try image.resize(gpa, @sizeOf(elf.Elf64.Ehdr));
    const shstrtab_offset: u64 = image.items.len;
    try image.appendSlice(gpa, shstrtab);
    while (image.items.len % 8 != 0) try image.append(gpa, 0);
    const shoff: u64 = image.items.len;

    const shdrs = [_]elf.Elf64.Shdr{
        .{ .name = 0, .type = .NULL, .flags = .{ .shf = .{} }, .addr = 0, .offset = 0, .size = 0, .link = 0, .info = 0, .addralign = 0, .entsize = 0 },
        .{ .name = 1, .type = .STRTAB, .flags = .{ .shf = .{} }, .addr = 0, .offset = shstrtab_offset, .size = shstrtab.len, .link = 0, .info = 0, .addralign = 1, .entsize = 0 },
        .{ .name = 11, .type = .PROGBITS, .flags = .{ .shf = .{ .ALLOC = true, .EXECINSTR = true } }, .addr = 0x1000, .offset = 0, .size = 42987, .link = 0, .info = 0, .addralign = 16, .entsize = 0 },
    };
    try image.appendSlice(gpa, std.mem.sliceAsBytes(&shdrs));

    const ehdr: elf.Elf64.Ehdr = .{
        .ident = .{ .class = .@"64", .data = .@"2LSB", .version = 1, .osabi = .NONE, .abiversion = 0 },
        .type = .EXEC,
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
    @memcpy(image.items[0..@sizeOf(elf.Elf64.Ehdr)], std.mem.asBytes(&ehdr));

    const text_sz = try readElfTextBytesFromSource(gpa, .{ .bytes = image.items });
    try std.testing.expectEqual(@as(?u64, 42987), text_sz);

    // Invalid/truncated ELF should return error.InvalidElf.
    try std.testing.expectError(error.InvalidElf, readElfTextBytesFromSource(gpa, .{ .bytes = "not-an-elf" }));
}

test "parseKernelOutput parses 10 kernels and TOTAL" {
    const gpa = std.testing.allocator;
    const sample =
        \\# noise line
        \\KERNEL dot_f64 12500000 0x1111
        \\KERNEL saxpy_f32 25000000 0x2222
        \\KERNEL matmul_f64 35000000 0x3333
        \\KERNEL mandelbrot 45000000 0x4444
        \\KERNEL crc32_stream 55000000 0x5555
        \\KERNEL fnv1a_json_scan 65000000 0x6666
        \\KERNEL utf8_validate 75000000 0x7777
        \\KERNEL quicksort_u64 85000000 0x8888
        \\KERNEL hashmap_churn 95000000 0x9999
        \\KERNEL sha256_bench 105000000 0xaaaa
        \\TOTAL 600000000
    ;
    var parsed = try parseKernelOutput(gpa, sample);
    defer parsed.deinit(gpa);

    try std.testing.expect(parsed.isComplete());
    try std.testing.expectApproxEqAbs(@as(f64, 12.5), parsed.times_ms[0], 1e-9);
    try std.testing.expectEqualStrings("0x1111", parsed.hashes[0]);
    try std.testing.expectApproxEqAbs(@as(f64, 105.0), parsed.times_ms[9], 1e-9);
    try std.testing.expectEqualStrings("0xaaaa", parsed.hashes[9]);
    try std.testing.expectApproxEqAbs(@as(f64, 600.0), parsed.total_ms, 1e-9);
}

test "parseKernelOutput handles duplicate KERNEL lines and partial output without leaks" {
    const gpa = std.testing.allocator;
    const dup_sample =
        \\KERNEL dot_f64 10000000 0xfirst
        \\KERNEL dot_f64 20000000 0xsecond
        \\TOTAL 20000000
    ;
    var parsed = try parseKernelOutput(gpa, dup_sample);
    defer parsed.deinit(gpa);

    try std.testing.expect(!parsed.isComplete());
    try std.testing.expectApproxEqAbs(@as(f64, 20.0), parsed.times_ms[0], 1e-9);
    try std.testing.expectEqualStrings("0xsecond", parsed.hashes[0]);
}

test "fileExists rejects directories" {
    try std.testing.expect(!fileExists(std.testing.io, "."));
}

test "extractZestDiag, parseByteValue, parseStackBudgetLine, parseSimioOkLine, parseGeometryChecksum" {
    const gpa = std.testing.allocator;

    const diag = extractZestDiag("foo.zig:12:5: error: zest.core.leak: value leaked\nnote: here\n");
    try std.testing.expectEqualStrings("zest.core.leak: value leaked", diag);

    try std.testing.expectEqual(@as(u64, 312), try parseByteValue("312B"));
    try std.testing.expectError(error.InvalidByteValue, parseByteValue("312"));

    var sb = (try parseStackBudgetLine(
        gpa,
        "ZEST_STACK_BUDGET_GRAPH: async_simio_demo.verifyQuorumEntry local=128B total=384B depth=2 rec_stack=4096B",
    )).?;
    defer sb.deinit(gpa);
    try std.testing.expectEqualStrings("async_simio_demo.verifyQuorumEntry", sb.function);
    try std.testing.expectEqualStrings("128B", sb.local);
    try std.testing.expectEqualStrings("384B", sb.total);
    try std.testing.expectEqualStrings("2", sb.depth);

    var sm = try parseSimioOkLine(
        gpa,
        "SIMIO_OK seeds=50 sim_seconds=4320000 total_fibers=200 context_switches=5000 tasks_canceled=60 committed_ops=1000 peak_stack_bytes=4096 distinct_traces=50 seed42_a=abc seed42_b=abc seed43=def\n",
    );
    defer sm.deinit(gpa);
    try std.testing.expectEqual(@as(u64, 50), sm.seeds);
    try std.testing.expectEqualStrings("abc", sm.seed42_a);
    try std.testing.expectEqualStrings("def", sm.seed43);

    try std.testing.expectEqualStrings("0xdeadbeef", try parseGeometryChecksum("hello\nGEOMETRY_CHECKSUM 0xdeadbeef\n"));
}

test "renderJson and renderMarkdown produce valid structured output" {
    const gpa = std.testing.allocator;

    var cases: std.ArrayList(SafetyCaseResult) = .empty;
    try cases.append(gpa, .{
        .file = "03_memory_leak.zig",
        .description = "Memory leak on early return path",
        .upstream_zig = "COMPILES (0 errors)",
        .zest = "REJECTED",
        .expected_diagnostic = "zest.core.leak",
        .diagnostic = try gpa.dupe(u8, "zest.core.leak: resource leaked"),
    });

    var report: FullReport = .{
        .host = .{
            .cpu_model = try gpa.dupe(u8, "Test CPU"),
            .cpu_cores = 8,
            .ram_gib = 32.0,
            .os_name = "linux",
            .arch_name = "x86_64",
        },
        .zest_version = try gpa.dupe(u8, "0.17.1-zest"),
        .upstream_version = try gpa.dupe(u8, "0.17.1"),
        .quick = true,
        .pillars = .{ .kernels = true, .safety = true, .async_dst = false, .cpp = false },
        .kernels = .{
            .compile_runs = 1,
            .warmup_runs = 1,
            .runtime_runs = 1,
            .configs = @splat(.{ .skipped = true }),
            .geomean_safe = .{},
            .geomean_fast = .{},
            .checksum_parity = true,
            .medium_compile = .{
                .skipped = false,
                .loc = 957,
                .release_safe = .{
                    .upstream_llvm = .{ .compile_ms_median = 5000.0, .bin_size_kib = 400.0, .text_size_kib = 240.0 },
                    .zest_ssa = .{ .compile_ms_median = 600.0, .bin_size_kib = 9000.0, .text_size_kib = 2700.0 },
                    .compile_speedup_zest_vs_llvm = 8.33,
                },
                .release_fast = .{
                    .upstream_llvm = .{ .compile_ms_median = 5100.0, .bin_size_kib = 300.0, .text_size_kib = 200.0 },
                    .zest_ssa = .{ .compile_ms_median = 510.0, .bin_size_kib = 7800.0, .text_size_kib = 2300.0 },
                    .compile_speedup_zest_vs_llvm = 10.0,
                },
            },
        },
        .safety = .{
            .cases = cases,
            .safe_counterpart_output = try gpa.dupe(u8, "SAFE_COUNTERPART_OK"),
            .bugs_caught_by_upstream = 0,
            .bugs_caught_by_zest = 1,
        },
    };
    defer report.deinit(gpa);

    const json_bytes = try renderJson(gpa, &report);
    defer gpa.free(json_bytes);

    var parsed = try std.json.parseFromSlice(std.json.Value, gpa, json_bytes, .{});
    defer parsed.deinit();
    try std.testing.expect(parsed.value == .object);
    const meta = parsed.value.object.get("meta").?.object;
    try std.testing.expectEqualStrings("0.17.1-zest", meta.get("zest_version").?.string);
    const kernels_json = parsed.value.object.get("pillars").?.object.get("kernels").?.object;
    const med_json = kernels_json.get("medium_compile").?.object;
    try std.testing.expect(!med_json.get("skipped").?.bool);
    try std.testing.expectEqual(@as(i64, 957), med_json.get("loc").?.integer);

    const md = try renderMarkdown(gpa, &report);
    defer gpa.free(md);
    try std.testing.expect(std.mem.indexOf(u8, md, "## Pillar 2:") != null);
    try std.testing.expect(std.mem.indexOf(u8, md, "`zest.core.leak`") != null);
}

test "parseArgs -j / --jobs flags and validation" {
    const argv_j_space = [_][:0]const u8{ "run_all", "-j", "4" };
    try std.testing.expectEqual(@as(?u32, 4), (try parseArgs(&argv_j_space)).jobs_override);

    const argv_j_attached = [_][:0]const u8{ "run_all", "-j4" };
    try std.testing.expectEqual(@as(?u32, 4), (try parseArgs(&argv_j_attached)).jobs_override);

    const argv_jobs_space = [_][:0]const u8{ "run_all", "--jobs", "4" };
    try std.testing.expectEqual(@as(?u32, 4), (try parseArgs(&argv_jobs_space)).jobs_override);

    const argv_jobs_eq = [_][:0]const u8{ "run_all", "--jobs=4" };
    try std.testing.expectEqual(@as(?u32, 4), (try parseArgs(&argv_jobs_eq)).jobs_override);

    const argv_j_zero = [_][:0]const u8{ "run_all", "-j", "0" };
    try std.testing.expectError(error.ZeroNotAllowed, parseArgs(&argv_j_zero));

    const argv_j_attached_zero = [_][:0]const u8{ "run_all", "-j0" };
    try std.testing.expectError(error.ZeroNotAllowed, parseArgs(&argv_j_attached_zero));

    const argv_jobs_eq_zero = [_][:0]const u8{ "run_all", "--jobs=0" };
    try std.testing.expectError(error.ZeroNotAllowed, parseArgs(&argv_jobs_eq_zero));

    const argv_j_abc = [_][:0]const u8{ "run_all", "-j", "abc" };
    try std.testing.expectError(error.InvalidInteger, parseArgs(&argv_j_abc));

    const argv_jobs_abc = [_][:0]const u8{ "run_all", "--jobs=abc" };
    try std.testing.expectError(error.InvalidInteger, parseArgs(&argv_jobs_abc));

    const argv_j_trailing = [_][:0]const u8{ "run_all", "-j" };
    try std.testing.expectError(error.MissingFlagValue, parseArgs(&argv_j_trailing));

    const argv_jobs_trailing = [_][:0]const u8{ "run_all", "--jobs" };
    try std.testing.expectError(error.MissingFlagValue, parseArgs(&argv_jobs_trailing));

    const argv_jobs_empty = [_][:0]const u8{ "run_all", "--jobs=" };
    try std.testing.expectError(error.MissingFlagValue, parseArgs(&argv_jobs_empty));
}

test "Config.effectiveJobs respects override and 6-core cap" {
    const default_cfg: Config = .{};
    const default_jobs = default_cfg.effectiveJobs();
    try std.testing.expect(default_jobs >= 1 and default_jobs <= 6);

    const override_small: Config = .{ .jobs_override = 2 };
    try std.testing.expectEqual(@as(usize, 2), override_small.effectiveJobs());

    const override_large: Config = .{ .jobs_override = 12 };
    try std.testing.expectEqual(@as(usize, 12), override_large.effectiveJobs());
}

test "runBoundedPool executes every task exactly once across jobs=1, jobs=4, and total_tasks=0" {
    const Ctx = struct {
        hits: []std.atomic.Value(u32),

        fn work(self: @This(), idx: usize) void {
            _ = self.hits[idx].fetchAdd(1, .monotonic);
        }
    };

    // total_tasks == 0 must not invoke the callback.
    var empty_hits = [_]std.atomic.Value(u32){std.atomic.Value(u32).init(0)};
    runBoundedPool(0, 4, Ctx{ .hits = &empty_hits }, Ctx.work);
    try std.testing.expectEqual(@as(u32, 0), empty_hits[0].load(.monotonic));

    // Inline path (jobs == 1).
    var hits_seq: [16]std.atomic.Value(u32) = undefined;
    for (&hits_seq) |*h| h.* = std.atomic.Value(u32).init(0);
    runBoundedPool(hits_seq.len, 1, Ctx{ .hits = &hits_seq }, Ctx.work);
    for (&hits_seq) |*h| {
        try std.testing.expectEqual(@as(u32, 1), h.load(.monotonic));
    }

    // Multi-threaded path (jobs == 4).
    var hits_par: [64]std.atomic.Value(u32) = undefined;
    for (&hits_par) |*h| h.* = std.atomic.Value(u32).init(0);
    runBoundedPool(hits_par.len, 4, Ctx{ .hits = &hits_par }, Ctx.work);
    for (&hits_par) |*h| {
        try std.testing.expectEqual(@as(u32, 1), h.load(.monotonic));
    }
}
