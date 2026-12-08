//! ZestSSA: Cross-platform SSA-CFG middle-end and register-allocating backend.
//!
//! Gated behind `ZEST_SSA=1` during bring-up with clean per-function fallback
//! to the existing backend so Debug builds and Stage3 self-host stay 100% green.

const std = @import("std");
const Allocator = std.mem.Allocator;

const Air = @import("Air.zig");
const InternPool = @import("InternPool.zig");
const Zcu = @import("Zcu.zig");
const link = @import("link.zig");

pub const ir = @import("ZestSsa/ir.zig");
pub const cfg = @import("ZestSsa/cfg.zig");
pub const verify = @import("ZestSsa/verify.zig");
pub const print = @import("ZestSsa/print.zig");
pub const lower_air = @import("ZestSsa/lower_air.zig");
pub const mach = @import("ZestSsa/mach.zig");
pub const regalloc = @import("ZestSsa/regalloc.zig");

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
        std.mem.eql(u8, v, "1")
    else
        false;
    if (!enabled) return null;

    const func_info = zcu.funcInfo(func_index);
    const mod = zcu.navFileScope(func_info.owner_nav).mod orelse return null;
    if (mod.optimize_mode == .debug) return null;

    const target_res = &mod.resolved_target.result;
    const ssa_target: ir.TargetConfig = .{
        .ptr_bits = @intCast(target_res.ptrBitWidth()),
        .endian = target_res.cpu.arch.endian(),
    };

    const gpa = zcu.gpa;
    const ip = &zcu.intern_pool;
    const fqn = ip.getNav(func_info.owner_nav).fqn.toSlice(ip);

    const trace_matched = if (comp.environ_map.get("ZEST_SSA_TRACE_FN")) |pat|
        pat.len > 0 and std.mem.indexOf(u8, fqn, pat) != null
    else
        false;
    const print_stats = if (comp.environ_map.get("ZEST_SSA_STATS")) |v|
        std.mem.eql(u8, v, "1")
    else
        false;

    var ssa_func = lower_air.lowerAirToSsa(gpa, zcu, func_index, air, ssa_target) catch |err| switch (err) {
        error.Unsupported => {
            if (trace_matched or print_stats) {
                logLine(zcu, "ZEST_SSA fallback (unsupported): {s}\n", .{fqn});
            }
            return null;
        },
        error.OutOfMemory => return error.OutOfMemory,
    };
    defer ssa_func.deinit(gpa);

    verify.verify(gpa, &ssa_func) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => {
            logVerifyFailure(zcu, fqn, &ssa_func, err);
            @panic("ZestSSA verify failed on lowered AIR");
        },
    };

    var ssa_cfg = try cfg.Cfg.compute(gpa, &ssa_func);
    defer ssa_cfg.deinit(gpa);

    if (trace_matched) {
        dumpTraceSsa(zcu, fqn, &ssa_func, &ssa_cfg);
    } else if (print_stats) {
        logLine(zcu, "ZEST_SSA lowered+verified: {s} (blocks={d}, insts={d}, loops={d})\n", .{
            fqn,
            ssa_func.blocks.items.len,
            ssa_func.insts.items.len,
            ssa_cfg.loops.len,
        });
    }

    // M2 lowers & verifies IR only; M4 wires arch/x86_64 ISel + RA + Mir emission.
    return null;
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
