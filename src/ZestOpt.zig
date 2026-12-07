//! ZestOpt: Isolated AIR-level optimization pass for self-hosted backends.
//!
//! Runs after `Air.legalize` and before `Air.Liveness.analyze` when targeting
//! a non-LLVM backend with `optimize_mode != .debug`.
//!
//! Passes:
//! 1. Non-escaped `.alloc` store-to-load forwarding, load-to-load CSE,
//!    intra-block dead-store elimination, and write-only `.alloc` elimination.
//! 2. Algebraic identities & trivial constant folding.
//! 3. Pure, non-trapping Loop-Invariant Code Motion (LICM) across `.loop`.
//! 4. Debug-info spill stripping (`dbg_var_val`, `dbg_var_ptr`, `dbg_arg_inline`,
//!    `dbg_empty_stmt`) in `.fast`/`.small` modes (prevents x86_64 from spilling
//!    every `const` local to the stack for DWARF).

const std = @import("std");
const Allocator = std.mem.Allocator;

const Air = @import("Air.zig");
const InternPool = @import("InternPool.zig");
const Zcu = @import("Zcu.zig");

const dataflow = @import("ZestOpt/dataflow.zig");
const inline_pass = @import("ZestOpt/inline.zig");
const short_circuit = @import("ZestOpt/short_circuit.zig");
const swap_widen = @import("ZestOpt/swap_widen.zig");
const unroll = @import("ZestOpt/unroll.zig");

pub const CachedAir = inline_pass.CachedAir;
pub const DeferredCodegen = inline_pass.DeferredCodegen;
pub const InlineCache = inline_pass.InlineCache;
pub const cacheFuncAir = inline_pass.cacheFuncAir;
pub const prepareInlineCache = inline_pass.prepareInlineCache;
pub const inlineSmallCalls = inline_pass.inlineSmallCalls;

pub fn optimize(pt: Zcu.PerThread, func_index: InternPool.Index, air: *Air) Allocator.Error!void {
    const zcu = pt.zcu;
    const nav = zcu.funcInfo(func_index).owner_nav;
    const owner_file = zcu.fileByIndex(zcu.navFileScopeIndex(nav));
    const mod = owner_file.mod orelse return;
    const opt_mode = mod.optimize_mode;
    if (opt_mode == .debug) return;
    const is_zest = owner_file.isZest();

    // Pass 0 (before dataflow/forwarding/DSE/LICM): 4x counted-loop unrolling in `.fast` mode.
    if (opt_mode == .fast and air.instructions.len > 0) {
        try unroll.unrollCountedLoops(pt, air);
    }

    // Run up to 4 dataflow passes: if pass 1 eliminates a promotable pointer `.alloc`
    // or folds constant branches/array indices, subsequent passes can promote
    // newly non-escaped local struct `.alloc` fields and eliminate write-only allocs!
    var pass: u32 = 0;
    while (pass < 4) : (pass += 1) {
        const eliminated_alloc = try dataflow.runDataflowPass(pt, air, opt_mode, is_zest, pass > 0);
        if (!eliminated_alloc) break;
    }

    // Widen small constant-trip-count byte-by-byte swap loops (e.g. `std.mem.swap`)
    // into straight-line aligned word swaps (`u64`/`u32`/`u16`/`u8`).
    if (opt_mode == .fast) {
        try swap_widen.widenByteSwapLoops(pt, air);
    }

    // Rewrite single-use short-circuit `cond_br(block(bool))` chains into direct
    // `block(void)` jump targets (eliminating `setcc`/`xor`/`test` materialization).
    try short_circuit.lowerShortCircuitBranches(pt, air);
}
