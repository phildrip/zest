//! ZestOpt: Isolated AIR-level optimization pass for self-hosted backends.
//!
//! Runs after `Air.legalize` and before `Air.Liveness.analyze` when targeting
//! a non-LLVM backend with `optimize_mode != .debug`.
//!
//! Passes:
//! 1. Non-escaped `.alloc` store-to-load forwarding, load-to-load CSE,
//!    intra-block dead-store elimination, and write-only `.alloc` elimination.
//! 2. Algebraic identities, unsigned range tracking, and dead-branch folding.
//! 3. Debug-info spill stripping (`dbg_var_val`, `dbg_var_ptr`, `dbg_arg_inline`,
//!    `dbg_empty_stmt`) in `.fast`/`.small` modes (prevents x86_64 from spilling
//!    every `const` local to the stack for DWARF).
//! (Loop-Invariant Code Motion runs in the target-independent `zest_ssa/licm.zig` pass.)

const std = @import("std");
const Allocator = std.mem.Allocator;

const Air = @import("Air.zig");
const InternPool = @import("InternPool.zig");
const Zcu = @import("Zcu.zig");

const dataflow = @import("zest_opt/dataflow.zig");
const inline_pass = @import("zest_opt/inline.zig");
const short_circuit = @import("zest_opt/short_circuit.zig");
const sroa = @import("zest_opt/sroa.zig");
const swap_widen = @import("zest_opt/swap_widen.zig");
const unroll = @import("zest_opt/unroll.zig");
const unwrap_block = @import("zest_opt/unwrap_block.zig");

pub const CachedAir = inline_pass.CachedAir;
pub const DeferredCodegen = inline_pass.DeferredCodegen;
pub const InlineCache = inline_pass.InlineCache;
pub const cacheFuncAir = inline_pass.cacheFuncAir;
pub const prepareInlineCache = inline_pass.prepareInlineCache;
pub const inlineSmallCalls = inline_pass.inlineSmallCalls;

const AirPrint = @import("Air/print.zig");

fn dumpTraceAir(zcu: *Zcu, fqn: []const u8, stage: []const u8, air: Air) void {
    const io = zcu.comp.io;
    const stderr = io.lockStderr(&.{}, null) catch return;
    defer io.unlockStderr();
    const w = &stderr.file_writer.interface;
    w.print("=== ZEST_TRACE {s} {s} ===\n", .{ stage, fqn }) catch return;
    AirPrint.write(air, w, zcu, null) catch return;
    w.print("=== ZEST_TRACE_END {s} {s} ===\n", .{ stage, fqn }) catch return;
    w.flush() catch {};
}

pub fn optimize(pt: Zcu.PerThread, func_index: InternPool.Index, air: *Air) Allocator.Error!void {
    const zcu = pt.zcu;
    const nav = zcu.funcInfo(func_index).owner_nav;
    const owner_file = zcu.fileByIndex(zcu.navFileScopeIndex(nav));
    const mod = owner_file.mod orelse return;
    const opt_mode = mod.optimize_mode;
    if (opt_mode == .debug) return;
    const is_zest = owner_file.isZest();

    const fqn = zcu.intern_pool.getNav(nav).fqn.toSlice(&zcu.intern_pool);
    const trace_matched = if (zcu.comp.environ_map.get("ZEST_TRACE_FN")) |pat|
        pat.len > 0 and std.mem.indexOf(u8, fqn, pat) != null
    else
        false;
    if (trace_matched and zcu.comp.environ_map.get("ZEST_TRACE_PRE") != null) {
        dumpTraceAir(zcu, fqn, "AIR_PRE", air.*);
    }

    // Pass 0 (before dataflow/forwarding/DSE/LICM): counted-loop unrolling.
    // In `.fast` mode: full unroll for small constant trips (1..8) + 4x dynamic unroll.
    // In `.safe` mode: strictly small constant-trip full unrolling (1..8) preserving all safety checks.
    if ((opt_mode == .fast or opt_mode == .safe) and air.instructions.len > 0) {
        try unroll.unrollCountedLoops(pt, air, opt_mode == .safe);
    }

    // Run dataflow + SROA passes:
    // Pass 0 dataflow first forwards/eliminates inlined `self: *T` pointer allocs and dead
    // struct temporaries; then SROA splits newly non-escaped local struct `.alloc`s into
    // independent per-field `.alloc`s, always followed by a dataflow pass to forward/CSE/DSE
    // each field so x86_64 Tier 2 can pin hot scalar fields in callee-saved registers.
    var keep_going = try dataflow.runDataflowPass(pt, air, opt_mode, is_zest);
    var pass: u32 = 1;
    while (pass < 8) : (pass += 1) {
        const unwrap_changed = try unwrap_block.unwrapBlocks(pt, air);
        const sroa_changed = try sroa.runSroaPass(pt, air, opt_mode);
        if (!keep_going and !unwrap_changed and !sroa_changed) break;
        keep_going = try dataflow.runDataflowPass(pt, air, opt_mode, is_zest);
    }

    // Widen small constant-trip-count byte-by-byte swap loops (e.g. `std.mem.swap`)
    // into straight-line aligned word swaps (`u64`/`u32`/`u16`/`u8`).
    // Sound in `.safe` mode too: uses proven `min(align(a), align(b))` and preserves
    // exact byte-for-byte semantics even for equal or aligned-overlapping pointers.
    if (opt_mode == .fast or opt_mode == .safe) {
        try swap_widen.widenByteSwapLoops(pt, air);
    }

    // Rewrite single-use short-circuit `cond_br(block(bool))` chains into direct
    // `block(void)` jump targets (eliminating `setcc`/`xor`/`test` materialization).
    try short_circuit.lowerShortCircuitBranches(pt, air);

    if (trace_matched) {
        dumpTraceAir(zcu, fqn, "AIR_POST", air.*);
    }
}
