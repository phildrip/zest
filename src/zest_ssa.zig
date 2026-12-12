//! ZestSSA: Cross-platform SSA-CFG middle-end and register-allocating backend.
//!
//! Enabled by default for Release modes (`ReleaseFast`/`ReleaseSafe`/`ReleaseSmall`)
//! on x86_64 (disable via `ZEST_SSA=0`), with clean per-function fallback to the
//! existing backend so Debug builds and Stage3 self-host stay 100% green.

const std = @import("std");
const Allocator = std.mem.Allocator;

const Air = @import("Air.zig");
const Compilation = @import("Compilation.zig");
const InternPool = @import("InternPool.zig");
const Zcu = @import("Zcu.zig");
const link = @import("link.zig");

pub const ir = @import("zest_ssa/ir.zig");
pub const cfg = @import("zest_ssa/cfg.zig");
pub const verify = @import("zest_ssa/verify.zig");
pub const print = @import("zest_ssa/print.zig");
pub const lower_air = @import("zest_ssa/lower_air.zig");
pub const mem2reg = @import("zest_ssa/mem2reg.zig");
pub const simplify_cfg = @import("zest_ssa/simplify_cfg.zig");
pub const gvn = @import("zest_ssa/gvn.zig");
pub const range = @import("zest_ssa/range.zig");
pub const licm = @import("zest_ssa/licm.zig");
pub const vec_loop = @import("zest_ssa/vec_loop.zig");
pub const schedule = @import("zest_ssa/schedule.zig");
pub const mach = @import("zest_ssa/mach.zig");
pub const mach_licm = @import("zest_ssa/mach_licm.zig");
pub const regalloc = @import("zest_ssa/regalloc.zig");
pub const stack_budget = @import("zest_ssa/stack_budget.zig");
pub const x86_64 = struct {
    pub const target = @import("zest_ssa/arch/x86_64/target.zig");
    pub const isel = @import("zest_ssa/arch/x86_64/isel.zig");
    pub const frame_layout = @import("zest_ssa/arch/x86_64/frame_layout.zig");
    pub const emit_mir = @import("zest_ssa/arch/x86_64/emit_mir.zig");
};

const X86Mir = @import("codegen/x86_64/Mir.zig");

pub fn tryGenerateX86_64(
    lf: *link.File,
    pt: Zcu.PerThread,
    func_index: InternPool.Index,
    air: *const Air,
) Allocator.Error!?X86Mir {
    _ = lf;
    const zcu = pt.zcu;
    const comp = zcu.comp;
    const enabled = if (comp.environ_map.get("ZEST_SSA")) |v|
        !std.mem.eql(u8, v, "0")
    else
        true;
    if (!enabled) return null;

    const func_info = zcu.funcInfo(func_index);
    const mod = zcu.navFileScope(func_info.owner_nav).mod orelse return null;
    if (mod.optimize_mode == .debug) return null;

    const target_res = &mod.resolved_target.result;
    if (target_res.cpu.arch != .x86_64) return null;
    if (target_res.cpu.has(.x86, .soft_float) or
        !target_res.cpu.has(.x86, .sse2) or
        !target_res.cpu.has(.x86, .cmov))
    {
        return null;
    }
    const ssa_target: ir.TargetConfig = .{
        .ptr_bits = @intCast(target_res.ptrBitWidth()),
        .endian = target_res.cpu.arch.endian(),
    };

    const gpa = zcu.gpa;
    const ip = &zcu.intern_pool;
    const fqn = ip.getNav(func_info.owner_nav).fqn.toSlice(ip);

    if (comp.environ_map.get("ZEST_SSA_ONLY_FN")) |only_pat| {
        if (only_pat.len > 0 and std.mem.indexOf(u8, fqn, only_pat) == null) return null;
    }

    const trace_matched = if (comp.environ_map.get("ZEST_SSA_TRACE_FN")) |pat|
        pat.len > 0 and std.mem.indexOf(u8, fqn, pat) != null
    else
        false;
    const print_stats = if (comp.environ_map.get("ZEST_SSA_STATS")) |v|
        std.mem.eql(u8, v, "1")
    else
        false;
    const budget_mode = stackBudgetMode(comp.environ_map);

    var lower_why: ?[]const u8 = null;
    var ssa_func = lower_air.lowerAirToSsa(gpa, pt, func_index, air, ssa_target, .{
        .any_error_tracing = comp.config.any_error_tracing,
        .why_out = if (trace_matched or print_stats) &lower_why else null,
    }) catch |err| switch (err) {
        error.Unsupported => {
            if (trace_matched or print_stats) {
                logLine(zcu, "ZEST_SSA fallback (lower_air: {s}): {s}\n", .{ lower_why orelse "unknown", fqn });
            }
            return null;
        },
        error.OutOfMemory => return error.OutOfMemory,
    };
    defer ssa_func.deinit(gpa);

    const run_verify = std.debug.runtime_safety or (if (comp.environ_map.get("ZEST_SSA_VERIFY")) |v|
        std.mem.eql(u8, v, "1")
    else
        false);

    if (run_verify) {
        verify.verify(gpa, &ssa_func) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => {
                logVerifyFailure(zcu, fqn, &ssa_func, err);
                @panic("ZestSSA verify failed on lowered AIR");
            },
        };
    }

    var ssa_cfg = try cfg.Cfg.compute(gpa, &ssa_func);
    defer ssa_cfg.deinit(gpa);

    const m2r_stats = try mem2reg.run(gpa, &ssa_func, &ssa_cfg);
    const scfg1 = try simplify_cfg.run(gpa, &ssa_func);
    if (scfg1.changedAny()) {
        ssa_cfg.deinit(gpa);
        ssa_cfg = try cfg.Cfg.compute(gpa, &ssa_func);
    }
    const gvn_stats = try gvn.run(gpa, &ssa_func, &ssa_cfg);
    const scfg2 = try simplify_cfg.run(gpa, &ssa_func);
    if (scfg2.changedAny()) {
        ssa_cfg.deinit(gpa);
        ssa_cfg = try cfg.Cfg.compute(gpa, &ssa_func);
    }
    const range1 = try range.run(gpa, &ssa_func, &ssa_cfg);
    if (range1.changedAny()) {
        const scfg_r1 = try simplify_cfg.run(gpa, &ssa_func);
        if (scfg_r1.changedAny()) {
            ssa_cfg.deinit(gpa);
            ssa_cfg = try cfg.Cfg.compute(gpa, &ssa_func);
        }
        if (scfg_r1.blocks_removed > 0) {
            const m2r_post = try mem2reg.run(gpa, &ssa_func, &ssa_cfg);
            if (m2r_post.slots_promoted > 0) {
                const scfg_m = try simplify_cfg.run(gpa, &ssa_func);
                if (scfg_m.changedAny()) {
                    ssa_cfg.deinit(gpa);
                    ssa_cfg = try cfg.Cfg.compute(gpa, &ssa_func);
                }
            }
        }
        const gvn_r1 = try gvn.run(gpa, &ssa_func, &ssa_cfg);
        if (gvn_r1.changedAny()) {
            const scfg_g1 = try simplify_cfg.run(gpa, &ssa_func);
            if (scfg_g1.changedAny()) {
                ssa_cfg.deinit(gpa);
                ssa_cfg = try cfg.Cfg.compute(gpa, &ssa_func);
            }
        }
    }
    var licm_changed_any = false;
    var post_licm_changed = range1.changedAny();
    var licm_round: usize = 0;
    while (licm_round < 3) : (licm_round += 1) {
        const licm_stats = try licm.run(gpa, &ssa_func, &ssa_cfg);
        if (!licm_stats.changedAny()) break;
        licm_changed_any = true;
        const scfg3 = try simplify_cfg.run(gpa, &ssa_func);
        if (scfg3.changedAny()) {
            ssa_cfg.deinit(gpa);
            ssa_cfg = try cfg.Cfg.compute(gpa, &ssa_func);
            post_licm_changed = true;
        }
        const gvn2 = try gvn.run(gpa, &ssa_func, &ssa_cfg);
        if (gvn2.changedAny()) {
            post_licm_changed = true;
            const scfg4 = try simplify_cfg.run(gpa, &ssa_func);
            if (scfg4.changedAny()) {
                ssa_cfg.deinit(gpa);
                ssa_cfg = try cfg.Cfg.compute(gpa, &ssa_func);
            }
        }
        const range2 = try range.run(gpa, &ssa_func, &ssa_cfg);
        if (range2.changedAny()) {
            post_licm_changed = true;
            const scfg_r2 = try simplify_cfg.run(gpa, &ssa_func);
            if (scfg_r2.changedAny()) {
                ssa_cfg.deinit(gpa);
                ssa_cfg = try cfg.Cfg.compute(gpa, &ssa_func);
            }
            if (scfg_r2.blocks_removed > 0) {
                const m2r_post2 = try mem2reg.run(gpa, &ssa_func, &ssa_cfg);
                if (m2r_post2.slots_promoted > 0) {
                    const scfg_m2 = try simplify_cfg.run(gpa, &ssa_func);
                    if (scfg_m2.changedAny()) {
                        ssa_cfg.deinit(gpa);
                        ssa_cfg = try cfg.Cfg.compute(gpa, &ssa_func);
                    }
                }
            }
            const gvn_r2 = try gvn.run(gpa, &ssa_func, &ssa_cfg);
            if (gvn_r2.changedAny()) {
                const scfg_g2 = try simplify_cfg.run(gpa, &ssa_func);
                if (scfg_g2.changedAny()) {
                    ssa_cfg.deinit(gpa);
                    ssa_cfg = try cfg.Cfg.compute(gpa, &ssa_func);
                }
            }
        }
        if (licm_stats.loops_unswitched == 0 and licm_stats.diamonds_hoisted == 0 and !range2.changedAny()) break;
    }
    const has_avx2 = target_res.cpu.has(.x86, .avx2);
    const has_sse4_1 = target_res.cpu.has(.x86, .sse4_1);
    const vec_cfg: vec_loop.VecConfig = .{
        .vec_bytes = if (has_avx2) 32 else 16,
        .unroll_factor = if (has_avx2) 4 else 2,
        .has_int_mul_i16 = true,
        .has_int_mul_i32 = has_avx2 or has_sse4_1,
        .has_float_vec = true,
    };
    const vec_stats = try vec_loop.run(gpa, &ssa_func, &ssa_cfg, vec_cfg);
    if (vec_stats.changedAny()) {
        post_licm_changed = true;
        const scfg_v = try simplify_cfg.run(gpa, &ssa_func);
        _ = scfg_v;
        ssa_cfg.deinit(gpa);
        ssa_cfg = try cfg.Cfg.compute(gpa, &ssa_func);
    }

    const sunk_insts = try licm.sinkPureInsts(gpa, &ssa_func, &ssa_cfg);
    if (sunk_insts > 0) post_licm_changed = true;
    const sched_stats = try schedule.run(gpa, &ssa_func);
    if (sched_stats.blocks_scheduled > 0) post_licm_changed = true;
    if (run_verify and (m2r_stats.slots_promoted > 0 or scfg1.changedAny() or gvn_stats.changedAny() or scfg2.changedAny() or licm_changed_any or post_licm_changed)) {
        verify.verify(gpa, &ssa_func) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => {
                logVerifyFailure(zcu, fqn, &ssa_func, err);
                @panic("ZestSSA verify failed after middle-end passes");
            },
        };
    }

    if (trace_matched) {
        dumpTraceSsa(zcu, fqn, &ssa_func, &ssa_cfg);
    }

    const isel_opts: x86_64.isel.IselOptions = .{
        .any_error_tracing = comp.config.any_error_tracing,
        .has_lzcnt = target_res.cpu.has(.x86, .lzcnt),
        .has_bmi = target_res.cpu.has(.x86, .bmi),
        .has_bmi2 = target_res.cpu.has(.x86, .bmi2),
        .has_popcnt = target_res.cpu.has(.x86, .popcnt),
        .has_sse4_1 = has_sse4_1,
        .has_avx = target_res.cpu.has(.x86, .avx),
        .has_avx2 = has_avx2,
        .has_fma = target_res.cpu.has(.x86, .fma),
        .needs_stack_probe = target_res.os.tag == .windows,
    };

    var isel_res = x86_64.isel.select(gpa, &ssa_func, &ssa_cfg, isel_opts) catch |err| switch (err) {
        error.Unsupported => {
            if (trace_matched or print_stats) {
                logLine(zcu, "ZEST_SSA fallback (isel): {s}\n", .{fqn});
            }
            return null;
        },
        error.OutOfMemory => return error.OutOfMemory,
    };
    defer isel_res.deinit(gpa);

    _ = try mach.splitCriticalEdges(gpa, &isel_res.vfunc);
    _ = try mach_licm.run(gpa, &isel_res.vfunc);

    var alloc = regalloc.allocate(gpa, &isel_res.vfunc) catch |err| switch (err) {
        error.InsufficientRegisters => {
            if (trace_matched or print_stats) {
                logLine(zcu, "ZEST_SSA fallback (regalloc): {s}\n", .{fqn});
            }
            return null;
        },
        error.OutOfMemory => return error.OutOfMemory,
        else => {
            logLine(zcu, "!!! ZEST_SSA REGALLOC FAILED ({s}) on {s} !!!\n", .{ @errorName(err), fqn });
            @panic("ZestSSA regalloc failed on selected x86_64 VFunc");
        },
    };
    defer alloc.deinit(gpa);

    const allow_jump_table = !mod.pic and target_res.ofmt == .elf;
    var emit_res = x86_64.emit_mir.emitMir(gpa, &ssa_func, &isel_res, &alloc, isel_opts.has_avx, mod.strip, isel_opts.needs_stack_probe, allow_jump_table) catch |err| switch (err) {
        error.Unsupported => {
            if (trace_matched or print_stats) {
                logLine(zcu, "ZEST_SSA fallback (emit_mir): {s}\n", .{fqn});
            }
            return null;
        },
        error.OutOfMemory => return error.OutOfMemory,
    };
    errdefer emit_res.mir.deinit(gpa);

    if (budget_mode != .off) {
        var summary = try stack_budget.summarizeFunc(gpa, &ssa_func, emit_res.total_stack_bytes);
        defer summary.deinit(gpa);
        if (budget_mode == .verbose) {
            logLine(zcu, "ZEST_STACK_BUDGET: {s} local_frame={d}B callees={d} indirect={}\n", .{
                fqn,
                summary.local_frame_bytes,
                summary.direct_callees.len,
                summary.has_indirect_call,
            });
        }
        const fn_id = stack_budget.FnId.fromIndex(@backingInt(func_info.owner_nav));
        try budget_registry.record(comp, fn_id, fqn, summary.asSummary());
    }

    if (print_stats or trace_matched) {
        logLine(zcu, "ZEST_SSA compiled: {s} (blocks={d}, insts={d}, loops={d}, mir={d}, spills={d})\n", .{
            fqn,
            ssa_func.blocks.items.len,
            ssa_func.insts.items.len,
            ssa_cfg.loops.len,
            emit_res.mir.instructions.len,
            alloc.spill_slots.len,
        });
    }

    return emit_res.mir;
}

const StackBudgetMode = enum {
    off,
    /// `ZEST_STACK_BUDGET=1`: emit per-function lines AND end-of-compilation transitive graph report.
    verbose,
    /// `ZEST_STACK_BUDGET=summary`: emit only the sorted end-of-compilation transitive graph report.
    summary,
};

/// Parses `ZEST_STACK_BUDGET` from `environ_map` (`"1"` -> `.verbose`, `"summary"` -> `.summary`).
/// Returns `.off` for any other value or when unset, keeping default builds zero-overhead.
inline fn stackBudgetMode(environ_map: *const std.process.Environ.Map) StackBudgetMode {
    const v = environ_map.get("ZEST_STACK_BUDGET") orelse return .off;
    if (std.mem.eql(u8, v, "1")) return .verbose;
    if (std.mem.eql(u8, v, "summary")) return .summary;
    return .off;
}

/// Process-wide thread-safe registry mapping active `Compilation` pointers to lazily-allocated
/// `StackBudgetCollector` instances when `ZEST_STACK_BUDGET` is enabled.
///
/// Why: A single compiler process can run concurrent sub-compilations (`compiler_rt`, `zigc`,
/// `ubsan_rt`) with separate `InternPool.Nav.Index` namespaces. Keying entries by
/// `@intFromPtr(comp)` prevents cross-compilation `FnId` collisions and ensures flushing a
/// sub-compilation never wipes the parent's graph. Allocating each `Entry` from its own
/// `comp.gpa` and freeing it on flush/discard guarantees zero allocator leaks.
const BudgetRegistry = struct {
    const Entry = struct {
        comp_key: usize,
        gpa: Allocator,
        collector: stack_budget.StackBudgetCollector = .empty,
        next: ?*Entry = null,
    };

    mutex: std.Io.Mutex = .init,
    head: ?*Entry = null,

    fn record(
        self: *BudgetRegistry,
        comp: *const Compilation,
        fn_id: stack_budget.FnId,
        name: []const u8,
        summary: stack_budget.FnStackSummary,
    ) Allocator.Error!void {
        const key = @intFromPtr(comp);
        const gpa = comp.gpa;
        const io = comp.io;

        self.mutex.lockUncancelable(io);
        defer self.mutex.unlock(io);

        var cur = self.head;
        while (cur) |e| : (cur = e.next) {
            if (e.comp_key == key) {
                try e.collector.recordSummary(io, e.gpa, fn_id, name, summary);
                return;
            }
        }

        const created = try gpa.create(Entry);
        created.* = .{
            .comp_key = key,
            .gpa = gpa,
            .collector = .empty,
            .next = self.head,
        };
        self.head = created;
        try created.collector.recordSummary(io, gpa, fn_id, name, summary);
    }

    fn take(self: *BudgetRegistry, comp: *const Compilation) ?*Entry {
        const key = @intFromPtr(comp);
        const io = comp.io;

        self.mutex.lockUncancelable(io);
        defer self.mutex.unlock(io);

        var prev: ?*Entry = null;
        var cur = self.head;
        while (cur) |e| : (cur = e.next) {
            if (e.comp_key == key) {
                if (prev) |p| {
                    p.next = e.next;
                } else {
                    self.head = e.next;
                }
                e.next = null;
                return e;
            }
            prev = e;
        }
        return null;
    }
};

var budget_registry: BudgetRegistry = .{};

/// Resolves transitive call-graph stack budgets for all ZestSSA-compiled functions in `comp`,
/// emits sorted `ZEST_STACK_BUDGET_GRAPH:` summary lines to stderr, and frees the collector.
///
/// No-op with zero locking or allocation when `ZEST_STACK_BUDGET` is unset.
pub fn flushStackBudgetReport(comp: *const Compilation) void {
    if (stackBudgetMode(comp.environ_map) == .off) return;
    const entry = budget_registry.take(comp) orelse return;
    defer {
        entry.collector.deinit(entry.gpa);
        entry.gpa.destroy(entry);
    }
    if (entry.collector.count() == 0) return;

    var buf = std.Io.Writer.Allocating.init(entry.gpa);
    defer buf.deinit();
    entry.collector.writeReport(entry.gpa, &buf.writer, 4096, 4096) catch return;

    const io = comp.io;
    const stderr = io.lockStderr(&.{}, null) catch |err| switch (err) {
        error.Canceled => {
            io.recancel();
            return;
        },
    };
    defer io.unlockStderr();
    const w = &stderr.file_writer.interface;
    w.writeAll(buf.written()) catch return;
    w.flush() catch {};
}

/// Discards and frees any unflushed stack-budget entries recorded for `comp` (e.g. when
/// `Compilation.update` returns early due to errors or cache hit).
///
/// No-op with zero locking or allocation when `ZEST_STACK_BUDGET` is unset.
pub fn discardStackBudget(comp: *const Compilation) void {
    if (stackBudgetMode(comp.environ_map) == .off) return;
    const entry = budget_registry.take(comp) orelse return;
    entry.collector.deinit(entry.gpa);
    entry.gpa.destroy(entry);
}

fn logLine(zcu: *Zcu, comptime fmt: []const u8, args: anytype) void {
    const io = zcu.comp.io;
    const stderr = io.lockStderr(&.{}, null) catch |err| switch (err) {
        error.Canceled => {
            io.recancel();
            return;
        },
    };
    defer io.unlockStderr();
    const w = &stderr.file_writer.interface;
    w.print(fmt, args) catch return;
    w.flush() catch {};
}

fn dumpTraceSsa(zcu: *Zcu, fqn: []const u8, ssa_func: *const ir.Func, ssa_cfg: *const cfg.Cfg) void {
    const io = zcu.comp.io;
    const stderr = io.lockStderr(&.{}, null) catch |err| switch (err) {
        error.Canceled => {
            io.recancel();
            return;
        },
    };
    defer io.unlockStderr();
    const w = &stderr.file_writer.interface;
    w.print("=== ZEST_SSA {s} ===\n", .{fqn}) catch return;
    print.writeFunc(w, ssa_func, ssa_cfg) catch return;
    w.print("=== ZEST_SSA_END {s} ===\n", .{fqn}) catch return;
    w.flush() catch {};
}

fn logVerifyFailure(zcu: *Zcu, fqn: []const u8, ssa_func: *const ir.Func, err: anyerror) void {
    const io = zcu.comp.io;
    const stderr = io.lockStderr(&.{}, null) catch |err_lock| switch (err_lock) {
        error.Canceled => {
            io.recancel();
            return;
        },
    };
    defer io.unlockStderr();
    const w = &stderr.file_writer.interface;
    w.print("!!! ZEST_SSA VERIFY FAILED ({s}) on {s} !!!\n", .{ @errorName(err), fqn }) catch return;
    print.writeFunc(w, ssa_func, null) catch return;
    w.flush() catch {};
}

test {
    _ = stack_budget;
    _ = x86_64.isel;
    _ = x86_64.emit_mir;
    _ = @import("codegen/x86_64/encoder.zig");
}
