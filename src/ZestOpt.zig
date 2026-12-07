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
const assert = std.debug.assert;
const Allocator = std.mem.Allocator;

const Air = @import("Air.zig");
const InternPool = @import("InternPool.zig");
const Type = @import("Type.zig");
const Value = @import("Value.zig");
const Zcu = @import("Zcu.zig");

const ZestOpt = @This();

pt: Zcu.PerThread,
gpa: Allocator,
air: *Air,
air_instructions: std.MultiArrayList(Air.Inst),
strip_dbg_locals: bool,

/// For each `Air.Inst.Index`, if not `.none`, all uses of this instruction
/// are rewritten to this replacement `Air.Inst.Ref`.
repl: []Air.Inst.Ref,
/// Instructions marked dead will be removed from all bodies during compaction.
dead: std.DynamicBitSetUnmanaged,
/// `.alloc` instructions that are eligible for mem2reg/forwarding/DSE (never escape).
promotable: std.DynamicBitSetUnmanaged,
/// Maps a read-only `ptr_cast(*const T, alloc)` instruction to its underlying `.alloc`.
const_alias_of: std.AutoHashMapUnmanaged(Air.Inst.Index, Air.Inst.Index),
/// Maps a read-only `ptr_slice_len_ptr(alias_or_alloc)` instruction to its underlying `.alloc`.
slice_len_ptr_of: std.AutoHashMapUnmanaged(Air.Inst.Index, Air.Inst.Index),
/// Number of remaining live `.load`s per `.alloc` after forwarding.
remaining_loads: []u32,
/// For each `.loop`, `.block`, `.dbg_inline_block`, `.loop_switch_br`,
/// the list of promotable `.alloc`s modified inside it.
modified_in_scope: std.AutoHashMapUnmanaged(Air.Inst.Index, std.ArrayListUnmanaged(Air.Inst.Index)),
/// For each `.loop`, instructions hoisted out of it to be placed immediately before `.loop`.
hoisted_for_loop: std.AutoHashMapUnmanaged(Air.Inst.Index, std.ArrayListUnmanaged(Air.Inst.Index)),
/// Instructions that have been hoisted out of a loop (skipped at their original site).
hoisted_set: std.DynamicBitSetUnmanaged,
/// Single-exit `.block` instructions flattened inline into their parent body.
flattened_blocks: std.DynamicBitSetUnmanaged,
/// Tracks whether any instruction was marked dead or hoisted (to skip compaction if nothing changed).
any_structural_change: bool,

pub fn optimize(pt: Zcu.PerThread, func_index: InternPool.Index, air: *Air) Allocator.Error!void {
    const zcu = pt.zcu;
    const gpa = zcu.gpa;
    const nav = zcu.funcInfo(func_index).owner_nav;
    const mod = zcu.fileByIndex(zcu.navFileScopeIndex(nav)).mod orelse return;
    const opt_mode = mod.optimize_mode;
    if (opt_mode == .debug) return;

    const inst_count = air.instructions.len;
    if (inst_count == 0) return;

    const repl = try gpa.alloc(Air.Inst.Ref, inst_count);
    defer gpa.free(repl);
    @memset(repl, .none);

    var dead = try std.DynamicBitSetUnmanaged.initEmpty(gpa, inst_count);
    defer dead.deinit(gpa);

    var promotable = try std.DynamicBitSetUnmanaged.initEmpty(gpa, inst_count);
    defer promotable.deinit(gpa);

    const remaining_loads = try gpa.alloc(u32, inst_count);
    defer gpa.free(remaining_loads);
    @memset(remaining_loads, 0);

    var hoisted_set = try std.DynamicBitSetUnmanaged.initEmpty(gpa, inst_count);
    defer hoisted_set.deinit(gpa);

    var flattened_blocks = try std.DynamicBitSetUnmanaged.initEmpty(gpa, inst_count);
    defer flattened_blocks.deinit(gpa);

    var opt: ZestOpt = .{
        .pt = pt,
        .gpa = gpa,
        .air = air,
        .air_instructions = air.instructions.toMultiArrayList(),
        .strip_dbg_locals = (opt_mode == .fast or opt_mode == .small),
        .repl = repl,
        .dead = dead,
        .promotable = promotable,
        .const_alias_of = .empty,
        .slice_len_ptr_of = .empty,
        .remaining_loads = remaining_loads,
        .modified_in_scope = .empty,
        .hoisted_for_loop = .empty,
        .hoisted_set = hoisted_set,
        .flattened_blocks = flattened_blocks,
        .any_structural_change = false,
    };
    defer {
        air.instructions = opt.air_instructions.slice();
        var it1 = opt.modified_in_scope.valueIterator();
        while (it1.next()) |list| list.deinit(gpa);
        opt.modified_in_scope.deinit(gpa);

        var it2 = opt.hoisted_for_loop.valueIterator();
        while (it2.next()) |list| list.deinit(gpa);
        opt.hoisted_for_loop.deinit(gpa);

        opt.const_alias_of.deinit(gpa);
        opt.slice_len_ptr_of.deinit(gpa);
    }

    // Step 1: Identify candidate non-escaped `.alloc`s.
    try opt.findPromotableAllocs();

    // Step 2: Compute which promotable `.alloc`s are stored to inside each
    // structured scope (`.block`, `.dbg_inline_block`, `.loop`, `.loop_switch_br`).
    {
        var root_mods: std.ArrayListUnmanaged(Air.Inst.Index) = .empty;
        defer root_mods.deinit(gpa);
        try opt.collectScopeMods(air.getMainBody(), &root_mods);
    }

    // Step 3: Forward dataflow pass:
    //   - rewrite operands via `repl`
    //   - store-to-load forwarding & load-to-load CSE for promotable `.alloc`s
    //   - intra-block dead-store elimination for promotable `.alloc`s
    //   - algebraic identities & trivial constant folding
    //   - strip `dbg_empty_stmt` / `dbg_var_*` in `.fast`/`.small`
    {
        var known: KnownMap = .empty;
        defer known.deinit(gpa);
        var last_store: LastStoreMap = .empty;
        defer last_store.deinit(gpa);
        try opt.forwardBody(air.getMainBody(), &known, &last_store);
    }

    // Step 4: Write-only `.alloc` elimination:
    // Any promotable `.alloc` with 0 remaining live loads has all its stores
    // (and `dbg_var_ptr`s and the `.alloc` itself) eliminated!
    opt.eliminateWriteOnlyAllocs(air.getMainBody());

    // Step 5: Top-down Loop-Invariant Code Motion (LICM) for pure, always-safe ops.
    try opt.licmBody(air.getMainBody());

    // Step 6: Compact all bodies in `air.extra` (removing dead & hoisted instructions,
    // and inserting hoisted instructions right before their `.loop`).
    if (opt.any_structural_change) {
        try opt.compactMainBody();
    }
}

const KnownMap = std.AutoHashMapUnmanaged(Air.Inst.Index, Air.Inst.Ref);
const LastStoreMap = std.AutoHashMapUnmanaged(Air.Inst.Index, Air.Inst.Index);

fn resolve(opt: *const ZestOpt, ref: Air.Inst.Ref) Air.Inst.Ref {
    var cur = ref;
    var depth: u32 = 0;
    while (depth < 64) : (depth += 1) {
        const idx = cur.toIndexAllowNone() orelse return cur;
        const next = opt.repl[@backingInt(idx)];
        if (next == .none) return cur;
        cur = next;
    }
    return cur;
}

// ============================================================================
// Step 1: Escape Analysis for `.alloc`
// ============================================================================

fn findPromotableAllocs(opt: *ZestOpt) Allocator.Error!void {
    const zcu = opt.pt.zcu;
    const ip = &zcu.intern_pool;
    const tags = opt.air.instructions.items(.tag);
    const datas = opt.air.instructions.items(.data);

    // Initially mark every non-volatile `.alloc` with non-zero-bit child as promotable.
    for (tags, 0..) |tag, i| {
        if (tag == .alloc) {
            const ptr_ty = datas[i].ty;
            if (ptr_ty.zigTypeTag(zcu) == .pointer and
                ptr_ty.ptrSize(zcu) == .one and
                !ptr_ty.isVolatilePtr(zcu) and
                ptr_ty.childType(zcu).hasRuntimeBits(zcu))
            {
                _ = ip;
                opt.promotable.set(i);
            }
        }
    }

    // Walk all reachable instructions and clear `promotable` on any `.alloc`
    // used in any way other than `store.lhs`, `store_safe.lhs`, `load.operand`,
    // read-only `ptr_cast(*const T, alloc)`, read-only `ptr_slice_len_ptr`,
    // or `dbg_var_ptr.operand` (when stripping dbg locals).
    try opt.scanEscapesBody(opt.air.getMainBody());
}

fn markEscaped(opt: *ZestOpt, ref: Air.Inst.Ref) void {
    const idx = ref.toIndexAllowNone() orelse return;
    opt.promotable.unset(@backingInt(idx));
    if (opt.const_alias_of.get(idx)) |alloc_idx| {
        opt.promotable.unset(@backingInt(alloc_idx));
    }
    if (opt.slice_len_ptr_of.get(idx)) |alloc_idx| {
        opt.promotable.unset(@backingInt(alloc_idx));
    }
}

fn scanEscapesBody(opt: *ZestOpt, body: []const Air.Inst.Index) Allocator.Error!void {
    const zcu = opt.pt.zcu;
    const tags = opt.air.instructions.items(.tag);
    const datas = opt.air.instructions.items(.data);

    for (body) |inst| {
        const tag = tags[@backingInt(inst)];
        switch (tag) {
            .store, .store_safe => {
                // `lhs` is the pointer target (non-escaping only for direct `.alloc`, NOT const aliases);
                // `rhs` is the value stored (escapes!).
                const bin = datas[@backingInt(inst)].bin_op;
                opt.markEscaped(bin.rhs);
                if (bin.lhs.toIndexAllowNone()) |lhs_idx| {
                    if (opt.const_alias_of.get(lhs_idx)) |alloc_idx| {
                        opt.promotable.unset(@backingInt(alloc_idx));
                    }
                    if (opt.slice_len_ptr_of.get(lhs_idx)) |alloc_idx| {
                        opt.promotable.unset(@backingInt(alloc_idx));
                    }
                }
                // Note: in `.safe` mode, don't promote allocs touched by `store_safe`
                // so safety undefined-byte writes are preserved.
                if (tag == .store_safe and !opt.strip_dbg_locals) {
                    opt.markEscaped(bin.lhs);
                }
            },
            .load => {
                // `operand` is the pointer being loaded (non-escaping).
            },
            .ptr_cast => {
                const ty_op = datas[@backingInt(inst)].ty_op;
                if (ty_op.operand.toIndexAllowNone()) |op_idx| {
                    const base_alloc: ?Air.Inst.Index = if (opt.promotable.isSet(@backingInt(op_idx)))
                        op_idx
                    else
                        opt.const_alias_of.get(op_idx);
                    if (base_alloc) |alloc_idx| {
                        const alloc_ptr_ty = datas[@backingInt(alloc_idx)].ty;
                        if (ty_op.ty.zigTypeTag(zcu) == .pointer and
                            ty_op.ty.ptrSize(zcu) == .one and
                            ty_op.ty.isConstPtr(zcu) and
                            !ty_op.ty.isVolatilePtr(zcu) and
                            ty_op.ty.childType(zcu).toIntern() == alloc_ptr_ty.childType(zcu).toIntern())
                        {
                            try opt.const_alias_of.put(opt.gpa, inst, alloc_idx);
                            continue;
                        }
                    }
                }
                opt.markEscaped(ty_op.operand);
            },
            .ptr_slice_len_ptr => {
                const ty_op = datas[@backingInt(inst)].ty_op;
                if (ty_op.operand.toIndexAllowNone()) |op_idx| {
                    const base_alloc: ?Air.Inst.Index = if (opt.promotable.isSet(@backingInt(op_idx)))
                        op_idx
                    else
                        opt.const_alias_of.get(op_idx);
                    if (base_alloc) |alloc_idx| {
                        if (ty_op.ty.zigTypeTag(zcu) == .pointer and
                            ty_op.ty.ptrSize(zcu) == .one and
                            ty_op.ty.isConstPtr(zcu) and
                            !ty_op.ty.isVolatilePtr(zcu))
                        {
                            try opt.slice_len_ptr_of.put(opt.gpa, inst, alloc_idx);
                            continue;
                        }
                    }
                }
                opt.markEscaped(ty_op.operand);
            },
            .dbg_var_ptr => {
                if (!opt.strip_dbg_locals) {
                    opt.markEscaped(datas[@backingInt(inst)].pl_op.operand);
                }
            },
            .block => try opt.scanEscapesBody(opt.air.unwrapBlock(inst).body),
            .dbg_inline_block => try opt.scanEscapesBody(opt.air.unwrapDbgBlock(inst).body),
            .loop => try opt.scanEscapesBody(opt.air.unwrapBlock(inst).body),
            .cond_br => {
                const cb = opt.air.unwrapCondBr(inst);
                opt.markEscaped(cb.condition);
                try opt.scanEscapesBody(cb.then_body);
                try opt.scanEscapesBody(cb.else_body);
            },
            .switch_br, .loop_switch_br => {
                const sw = opt.air.unwrapSwitch(inst);
                opt.markEscaped(sw.operand);
                var it = sw.iterateCases();
                while (it.next()) |case| {
                    try opt.scanEscapesBody(case.body);
                }
                const eb = it.elseBody();
                if (eb.len > 0) try opt.scanEscapesBody(eb);
            },
            .@"try", .try_cold => {
                const tr = opt.air.unwrapTry(inst);
                opt.markEscaped(tr.error_union);
                try opt.scanEscapesBody(tr.else_body);
            },
            .try_ptr, .try_ptr_cold => {
                const tr = opt.air.unwrapTryPtr(inst);
                opt.markEscaped(tr.error_union_ptr);
                try opt.scanEscapesBody(tr.else_body);
            },
            else => {
                // Any other instruction referencing an `.alloc` (or alias) escapes it.
                opt.forEachOperand(inst, markEscapedCallback);
            },
        }
    }
}

fn markEscapedCallback(opt: *ZestOpt, ref_ptr: *Air.Inst.Ref) void {
    opt.markEscaped(ref_ptr.*);
}

// ============================================================================
// Step 2: Collect `.alloc`s modified inside each structured scope
// ============================================================================

fn addUnique(gpa: Allocator, list: *std.ArrayListUnmanaged(Air.Inst.Index), item: Air.Inst.Index) Allocator.Error!void {
    for (list.items) |existing| {
        if (existing == item) return;
    }
    try list.append(gpa, item);
}

fn collectScopeMods(
    opt: *ZestOpt,
    body: []const Air.Inst.Index,
    out_mods: *std.ArrayListUnmanaged(Air.Inst.Index),
) Allocator.Error!void {
    const tags = opt.air.instructions.items(.tag);
    const datas = opt.air.instructions.items(.data);

    for (body) |inst| {
        switch (tags[@backingInt(inst)]) {
            .store, .store_safe => {
                const lhs = datas[@backingInt(inst)].bin_op.lhs;
                if (lhs.toIndexAllowNone()) |alloc_idx| {
                    if (opt.promotable.isSet(@backingInt(alloc_idx))) {
                        try addUnique(opt.gpa, out_mods, alloc_idx);
                    }
                }
            },
            .block, .loop => {
                var child_mods: std.ArrayListUnmanaged(Air.Inst.Index) = .empty;
                errdefer child_mods.deinit(opt.gpa);
                try opt.collectScopeMods(opt.air.unwrapBlock(inst).body, &child_mods);
                for (child_mods.items) |m| try addUnique(opt.gpa, out_mods, m);
                try opt.modified_in_scope.put(opt.gpa, inst, child_mods);
            },
            .dbg_inline_block => {
                var child_mods: std.ArrayListUnmanaged(Air.Inst.Index) = .empty;
                errdefer child_mods.deinit(opt.gpa);
                try opt.collectScopeMods(opt.air.unwrapDbgBlock(inst).body, &child_mods);
                for (child_mods.items) |m| try addUnique(opt.gpa, out_mods, m);
                try opt.modified_in_scope.put(opt.gpa, inst, child_mods);
            },
            .cond_br => {
                const cb = opt.air.unwrapCondBr(inst);
                try opt.collectScopeMods(cb.then_body, out_mods);
                try opt.collectScopeMods(cb.else_body, out_mods);
            },
            .switch_br => {
                const sw = opt.air.unwrapSwitch(inst);
                var it = sw.iterateCases();
                while (it.next()) |case| {
                    try opt.collectScopeMods(case.body, out_mods);
                }
                const eb = it.elseBody();
                if (eb.len > 0) try opt.collectScopeMods(eb, out_mods);
            },
            .loop_switch_br => {
                var child_mods: std.ArrayListUnmanaged(Air.Inst.Index) = .empty;
                errdefer child_mods.deinit(opt.gpa);
                const sw = opt.air.unwrapSwitch(inst);
                var it = sw.iterateCases();
                while (it.next()) |case| {
                    try opt.collectScopeMods(case.body, &child_mods);
                }
                const eb = it.elseBody();
                if (eb.len > 0) try opt.collectScopeMods(eb, &child_mods);
                for (child_mods.items) |m| try addUnique(opt.gpa, out_mods, m);
                try opt.modified_in_scope.put(opt.gpa, inst, child_mods);
            },
            .@"try", .try_cold => {
                try opt.collectScopeMods(opt.air.unwrapTry(inst).else_body, out_mods);
            },
            .try_ptr, .try_ptr_cold => {
                try opt.collectScopeMods(opt.air.unwrapTryPtr(inst).else_body, out_mods);
            },
            else => {},
        }
    }
}

// ============================================================================
// Step 3: Forward Dataflow Pass (mem2reg / forwarding / CSE / DSE / algebra)
// ============================================================================

fn rewriteOperandCallback(opt: *ZestOpt, ref_ptr: *Air.Inst.Ref) void {
    const resolved = opt.resolve(ref_ptr.*);
    if (resolved != ref_ptr.*) {
        ref_ptr.* = resolved;
    }
}

fn markDead(opt: *ZestOpt, inst: Air.Inst.Index) void {
    if (!opt.dead.isSet(@backingInt(inst))) {
        opt.dead.set(@backingInt(inst));
        opt.any_structural_change = true;
    }
}

fn forwardBody(
    opt: *ZestOpt,
    body: []const Air.Inst.Index,
    known: *KnownMap,
    last_store: *LastStoreMap,
) Allocator.Error!void {
    const zcu = opt.pt.zcu;
    const ip = &zcu.intern_pool;
    const tags = opt.air.instructions.items(.tag);
    const datas = opt.air.instructions.items(.data);

    for (body) |inst| {
        const tag = tags[@backingInt(inst)];

        // First, rewrite all operands of `inst` through `repl`.
        opt.forEachOperand(inst, rewriteOperandCallback);

        switch (tag) {
            .dbg_empty_stmt => {
                if (opt.strip_dbg_locals) {
                    opt.markDead(inst);
                }
            },
            .dbg_var_val, .dbg_var_ptr, .dbg_arg_inline => {
                if (opt.strip_dbg_locals) {
                    opt.markDead(inst);
                }
            },
            .store, .store_safe => {
                const bin = datas[@backingInt(inst)].bin_op;
                if (bin.lhs.toIndexAllowNone()) |alloc_idx| {
                    if (opt.promotable.isSet(@backingInt(alloc_idx))) {
                        // Intra-block Dead-Store Elimination: if we previously stored
                        // to this same non-escaped alloc in this straight-line segment
                        // with no intervening control flow, the previous store is dead!
                        if (last_store.get(alloc_idx)) |prev_store| {
                            opt.markDead(prev_store);
                        }
                        try known.put(opt.gpa, alloc_idx, bin.rhs);
                        try last_store.put(opt.gpa, alloc_idx, inst);
                    }
                }
            },
            .load => {
                const ty_op = datas[@backingInt(inst)].ty_op;
                if (ty_op.operand.toIndexAllowNone()) |op_idx| {
                    // Case A: direct load from promotable `.alloc` or its read-only `ptr_cast(*const T, alloc)`.
                    const direct_alloc: ?Air.Inst.Index = if (opt.promotable.isSet(@backingInt(op_idx)))
                        op_idx
                    else if (opt.const_alias_of.get(op_idx)) |a|
                        (if (opt.promotable.isSet(@backingInt(a))) a else null)
                    else
                        null;

                    if (direct_alloc) |alloc_idx| {
                        if (known.get(alloc_idx)) |val| {
                            // Verify exact type match before forwarding.
                            if (opt.air.typeOf(val, ip).toIntern() == ty_op.ty.toIntern()) {
                                opt.repl[@backingInt(inst)] = val;
                                opt.markDead(inst);
                                continue;
                            }
                        }
                        // Load-to-load CSE: remember this loaded value for subsequent loads
                        // in the same block!
                        try known.put(opt.gpa, alloc_idx, inst.toRef());
                        opt.remaining_loads[@backingInt(alloc_idx)] += 1;
                        // This load reads from `alloc_idx`, so the preceding store is live
                        // and must NOT be dead-store eliminated by a later store or `ret`.
                        _ = last_store.remove(alloc_idx);
                        continue;
                    }

                    // Case B: load from `ptr_slice_len_ptr` of a promotable slice `.alloc`!
                    if (opt.slice_len_ptr_of.get(op_idx)) |alloc_idx| {
                        if (opt.promotable.isSet(@backingInt(alloc_idx))) {
                            if (known.get(alloc_idx)) |val| {
                                if (val.toIndexAllowNone()) |val_idx| {
                                    if (tags[@backingInt(val_idx)] == .slice) {
                                        const extra = opt.air.extraData(Air.Bin, datas[@backingInt(val_idx)].ty_pl.payload).data;
                                        if (opt.air.typeOf(extra.rhs, ip).toIntern() == ty_op.ty.toIntern()) {
                                            opt.repl[@backingInt(inst)] = extra.rhs;
                                            opt.markDead(inst);
                                            continue;
                                        }
                                    }
                                }
                            }
                            opt.remaining_loads[@backingInt(alloc_idx)] += 1;
                            // This load reads the slice length from `alloc_idx`, so the preceding
                            // store is live and must NOT be dead-store eliminated by a later store or `ret`.
                            _ = last_store.remove(alloc_idx);
                        }
                    }
                }
            },
            .block => {
                const blk_body = opt.air.unwrapBlock(inst).body;
                if (opt.canFlattenSingleExitBlock(inst, blk_body)) {
                    const last = blk_body[blk_body.len - 1];
                    opt.flattened_blocks.set(@backingInt(inst));
                    opt.markDead(last);
                    try opt.forwardBody(blk_body[0 .. blk_body.len - 1], known, last_store);
                    // Rewrite the trailing `.br` operand through `repl` and bind `inst -> br_val`.
                    const br_val = opt.resolve(datas[@backingInt(last)].br.operand);
                    opt.repl[@backingInt(inst)] = br_val;
                    continue;
                }
                last_store.clearRetainingCapacity();
                var child_known = try known.clone(opt.gpa);
                defer child_known.deinit(opt.gpa);
                var child_last: LastStoreMap = .empty;
                defer child_last.deinit(opt.gpa);
                try opt.forwardBody(blk_body, &child_known, &child_last);
                if (opt.modified_in_scope.get(inst)) |mods| {
                    for (mods.items) |m| _ = known.remove(m);
                }
            },
            .dbg_inline_block => {
                last_store.clearRetainingCapacity();
                var child_known = try known.clone(opt.gpa);
                defer child_known.deinit(opt.gpa);
                var child_last: LastStoreMap = .empty;
                defer child_last.deinit(opt.gpa);
                try opt.forwardBody(opt.air.unwrapDbgBlock(inst).body, &child_known, &child_last);
                if (opt.modified_in_scope.get(inst)) |mods| {
                    for (mods.items) |m| _ = known.remove(m);
                }
            },
            .loop => {
                last_store.clearRetainingCapacity();
                // Invalidate any alloc modified inside the loop before entering!
                // Loop-invariant allocs (not modified in the loop) KEEP their known values!
                if (opt.modified_in_scope.get(inst)) |mods| {
                    for (mods.items) |m| _ = known.remove(m);
                }
                var child_known = try known.clone(opt.gpa);
                defer child_known.deinit(opt.gpa);
                var child_last: LastStoreMap = .empty;
                defer child_last.deinit(opt.gpa);
                try opt.forwardBody(opt.air.unwrapBlock(inst).body, &child_known, &child_last);
            },
            .cond_br => {
                last_store.clearRetainingCapacity();
                const cb = opt.air.unwrapCondBr(inst);
                {
                    var then_known = try known.clone(opt.gpa);
                    defer then_known.deinit(opt.gpa);
                    var then_last: LastStoreMap = .empty;
                    defer then_last.deinit(opt.gpa);
                    try opt.forwardBody(cb.then_body, &then_known, &then_last);
                }
                {
                    var else_known = try known.clone(opt.gpa);
                    defer else_known.deinit(opt.gpa);
                    var else_last: LastStoreMap = .empty;
                    defer else_last.deinit(opt.gpa);
                    try opt.forwardBody(cb.else_body, &else_known, &else_last);
                }
            },
            .switch_br => {
                last_store.clearRetainingCapacity();
                const sw = opt.air.unwrapSwitch(inst);
                var it = sw.iterateCases();
                while (it.next()) |case| {
                    var case_known = try known.clone(opt.gpa);
                    defer case_known.deinit(opt.gpa);
                    var case_last: LastStoreMap = .empty;
                    defer case_last.deinit(opt.gpa);
                    try opt.forwardBody(case.body, &case_known, &case_last);
                }
                const eb = it.elseBody();
                if (eb.len > 0) {
                    var else_known = try known.clone(opt.gpa);
                    defer else_known.deinit(opt.gpa);
                    var else_last: LastStoreMap = .empty;
                    defer else_last.deinit(opt.gpa);
                    try opt.forwardBody(eb, &else_known, &else_last);
                }
            },
            .loop_switch_br => {
                last_store.clearRetainingCapacity();
                if (opt.modified_in_scope.get(inst)) |mods| {
                    for (mods.items) |m| _ = known.remove(m);
                }
                const sw = opt.air.unwrapSwitch(inst);
                var it = sw.iterateCases();
                while (it.next()) |case| {
                    var case_known = try known.clone(opt.gpa);
                    defer case_known.deinit(opt.gpa);
                    var case_last: LastStoreMap = .empty;
                    defer case_last.deinit(opt.gpa);
                    try opt.forwardBody(case.body, &case_known, &case_last);
                }
                const eb = it.elseBody();
                if (eb.len > 0) {
                    var else_known = try known.clone(opt.gpa);
                    defer else_known.deinit(opt.gpa);
                    var else_last: LastStoreMap = .empty;
                    defer else_last.deinit(opt.gpa);
                    try opt.forwardBody(eb, &else_known, &else_last);
                }
            },
            .@"try", .try_cold => {
                last_store.clearRetainingCapacity();
                var else_known = try known.clone(opt.gpa);
                defer else_known.deinit(opt.gpa);
                var else_last: LastStoreMap = .empty;
                defer else_last.deinit(opt.gpa);
                try opt.forwardBody(opt.air.unwrapTry(inst).else_body, &else_known, &else_last);
                // Fallthrough after `try` keeps `known` intact (else_body never breaks out).
            },
            .try_ptr, .try_ptr_cold => {
                last_store.clearRetainingCapacity();
                var else_known = try known.clone(opt.gpa);
                defer else_known.deinit(opt.gpa);
                var else_last: LastStoreMap = .empty;
                defer else_last.deinit(opt.gpa);
                try opt.forwardBody(opt.air.unwrapTryPtr(inst).else_body, &else_known, &else_last);
            },
            .ret, .ret_safe, .ret_load, .trap, .unreach => {
                // Any store to a non-escaped local `.alloc` in this block right before
                // function exit is dead! (Note: `ret_load`'s operand was already marked escaped.)
                var it = last_store.valueIterator();
                while (it.next()) |store_inst| {
                    opt.markDead(store_inst.*);
                }
                last_store.clearRetainingCapacity();
            },
            else => {
                // Algebraic identities on pure instructions.
                if (try opt.tryFoldAlgebraic(inst)) |folded| {
                    opt.repl[@backingInt(inst)] = folded;
                    opt.markDead(inst);
                }
            },
        }
    }
}

fn isConstInt(opt: *const ZestOpt, ref: Air.Inst.Ref, expected: u64) bool {
    const zcu = opt.pt.zcu;
    const ip = &zcu.intern_pool;
    const ip_idx = ref.toInterned() orelse return false;
    return switch (ip.indexToKey(ip_idx)) {
        .int => |int| switch (int.storage) {
            .u64 => |v| v == expected,
            .i64 => |v| v >= 0 and @as(u64, @intCast(v)) == expected,
            else => false,
        },
        else => false,
    };
}

fn isZeroInt(opt: *const ZestOpt, ref: Air.Inst.Ref) bool {
    return opt.isConstInt(ref, 0);
}

fn isOneInt(opt: *const ZestOpt, ref: Air.Inst.Ref) bool {
    return opt.isConstInt(ref, 1);
}

fn tryFoldAlgebraic(opt: *const ZestOpt, inst: Air.Inst.Index) Allocator.Error!?Air.Inst.Ref {
    const zcu = opt.pt.zcu;
    const ip = &zcu.intern_pool;
    const tag = opt.air.instructions.items(.tag)[@backingInt(inst)];
    const data = opt.air.instructions.items(.data)[@backingInt(inst)];

    switch (tag) {
        .splat => {
            // Sema always folds `@splat` of a comptime-known scalar into a constant aggregate,
            // so x86_64 codegen does not expect a constant immediate operand on `.splat`.
            // When inlining + block flattening exposes a constant operand, fold `.splat` to
            // a constant aggregate as well.
            const ty_op = data.ty_op;
            if (ty_op.operand.toInterned()) |scalar_ip| {
                const dest_ty = ty_op.ty;
                const scalar_val = Value.fromInterned(scalar_ip);
                switch (dest_ty.zigTypeTag(zcu)) {
                    .vector => {
                        return Air.Inst.Ref.fromValue(try opt.pt.aggregateSplatValue(dest_ty, scalar_val));
                    },
                    .array => {
                        const len = dest_ty.arrayLen(zcu);
                        if (len == 0) {
                            return Air.Inst.Ref.fromValue(try opt.pt.aggregateValue(dest_ty, &.{}));
                        }
                        if (dest_ty.sentinel(zcu)) |sentinel| {
                            if (sentinel.toIntern() != scalar_ip) {
                                const elems = try opt.gpa.alloc(InternPool.Index, @intCast(len + 1));
                                defer opt.gpa.free(elems);
                                @memset(elems[0..@intCast(len)], scalar_ip);
                                elems[@intCast(len)] = sentinel.toIntern();
                                return Air.Inst.Ref.fromValue(try opt.pt.aggregateValue(dest_ty, elems));
                            }
                        }
                        return Air.Inst.Ref.fromValue(try opt.pt.aggregateSplatValue(dest_ty, scalar_val));
                    },
                    else => {},
                }
            }
        },
        .add, .add_wrap, .add_sat, .bit_or, .xor => {
            const bin = data.bin_op;
            if (opt.air.typeOf(bin.lhs, ip).zigTypeTag(zcu) == .int) {
                if (opt.isZeroInt(bin.rhs)) return bin.lhs;
                if (opt.isZeroInt(bin.lhs)) return bin.rhs;
                if (bin.lhs == bin.rhs) {
                    if (tag == .bit_or) return bin.lhs;
                }
            }
        },
        .sub, .sub_wrap, .sub_sat => {
            const bin = data.bin_op;
            if (opt.air.typeOf(bin.lhs, ip).zigTypeTag(zcu) == .int) {
                if (opt.isZeroInt(bin.rhs)) return bin.lhs;
            }
        },
        .mul, .mul_wrap, .mul_sat => {
            const bin = data.bin_op;
            if (opt.air.typeOf(bin.lhs, ip).zigTypeTag(zcu) == .int) {
                if (opt.isOneInt(bin.rhs)) return bin.lhs;
                if (opt.isOneInt(bin.lhs)) return bin.rhs;
                if (opt.isZeroInt(bin.rhs)) return bin.rhs;
                if (opt.isZeroInt(bin.lhs)) return bin.lhs;
            }
        },
        .bit_and => {
            const bin = data.bin_op;
            if (opt.air.typeOf(bin.lhs, ip).zigTypeTag(zcu) == .int) {
                if (opt.isZeroInt(bin.rhs)) return bin.rhs;
                if (opt.isZeroInt(bin.lhs)) return bin.lhs;
                if (bin.lhs == bin.rhs) return bin.lhs;
            }
        },
        .shl, .shl_exact, .shl_sat, .shr, .shr_exact => {
            const bin = data.bin_op;
            if (opt.air.typeOf(bin.lhs, ip).zigTypeTag(zcu) == .int) {
                if (opt.isZeroInt(bin.rhs)) return bin.lhs;
            }
        },
        .bit_cast => {
            const ty_op = data.ty_op;
            if (opt.air.typeOf(ty_op.operand, ip).toIntern() == ty_op.ty.toIntern()) {
                return ty_op.operand;
            }
        },
        .slice_ptr => {
            const ty_op = data.ty_op;
            if (ty_op.operand.toIndexAllowNone()) |op_idx| {
                if (opt.air.instructions.items(.tag)[@backingInt(op_idx)] == .slice) {
                    const extra = opt.air.extraData(Air.Bin, opt.air.instructions.items(.data)[@backingInt(op_idx)].ty_pl.payload).data;
                    if (opt.air.typeOf(extra.lhs, ip).toIntern() == ty_op.ty.toIntern()) {
                        return extra.lhs;
                    }
                }
            }
        },
        .slice_len => {
            const ty_op = data.ty_op;
            if (ty_op.operand.toIndexAllowNone()) |op_idx| {
                if (opt.air.instructions.items(.tag)[@backingInt(op_idx)] == .slice) {
                    const extra = opt.air.extraData(Air.Bin, opt.air.instructions.items(.data)[@backingInt(op_idx)].ty_pl.payload).data;
                    if (opt.air.typeOf(extra.rhs, ip).toIntern() == .usize_type) {
                        return extra.rhs;
                    }
                }
            }
        },
        .ptr_add, .ptr_sub => {
            const ty_pl = data.ty_pl;
            const extra = opt.air.extraData(Air.Bin, ty_pl.payload).data;
            if (opt.isZeroInt(extra.rhs) and
                opt.air.typeOf(extra.lhs, ip).toIntern() == ty_pl.ty.toIntern())
            {
                return extra.lhs;
            }
        },
        else => {},
    }
    return null;
}

// ============================================================================
// Step 4: Write-only `.alloc` elimination
// ============================================================================

fn eliminateWriteOnlyAllocs(opt: *ZestOpt, body: []const Air.Inst.Index) void {
    const tags = opt.air.instructions.items(.tag);
    const datas = opt.air.instructions.items(.data);

    for (body) |inst| {
        if (opt.dead.isSet(@backingInt(inst))) continue;
        switch (tags[@backingInt(inst)]) {
            .alloc => {
                if (opt.promotable.isSet(@backingInt(inst)) and
                    opt.remaining_loads[@backingInt(inst)] == 0)
                {
                    opt.markDead(inst);
                }
            },
            .store, .store_safe => {
                const lhs = datas[@backingInt(inst)].bin_op.lhs;
                if (lhs.toIndexAllowNone()) |alloc_idx| {
                    if (opt.promotable.isSet(@backingInt(alloc_idx)) and
                        opt.remaining_loads[@backingInt(alloc_idx)] == 0)
                    {
                        opt.markDead(inst);
                    }
                }
            },
            .ptr_cast => {
                if (opt.const_alias_of.get(inst)) |alloc_idx| {
                    if (opt.promotable.isSet(@backingInt(alloc_idx)) and
                        opt.remaining_loads[@backingInt(alloc_idx)] == 0)
                    {
                        opt.markDead(inst);
                    }
                }
            },
            .ptr_slice_len_ptr => {
                if (opt.slice_len_ptr_of.get(inst)) |alloc_idx| {
                    if (opt.promotable.isSet(@backingInt(alloc_idx)) and
                        opt.remaining_loads[@backingInt(alloc_idx)] == 0)
                    {
                        opt.markDead(inst);
                    }
                }
            },
            .block, .loop => opt.eliminateWriteOnlyAllocs(opt.air.unwrapBlock(inst).body),
            .dbg_inline_block => opt.eliminateWriteOnlyAllocs(opt.air.unwrapDbgBlock(inst).body),
            .cond_br => {
                const cb = opt.air.unwrapCondBr(inst);
                opt.eliminateWriteOnlyAllocs(cb.then_body);
                opt.eliminateWriteOnlyAllocs(cb.else_body);
            },
            .switch_br, .loop_switch_br => {
                const sw = opt.air.unwrapSwitch(inst);
                var it = sw.iterateCases();
                while (it.next()) |case| opt.eliminateWriteOnlyAllocs(case.body);
                const eb = it.elseBody();
                if (eb.len > 0) opt.eliminateWriteOnlyAllocs(eb);
            },
            .@"try", .try_cold => opt.eliminateWriteOnlyAllocs(opt.air.unwrapTry(inst).else_body),
            .try_ptr, .try_ptr_cold => opt.eliminateWriteOnlyAllocs(opt.air.unwrapTryPtr(inst).else_body),
            else => {},
        }
    }
}

// ============================================================================
// Step 5: Top-down Loop-Invariant Code Motion (LICM) for pure, always-safe ops
// ============================================================================

fn isLicmSafePure(tag: Air.Inst.Tag) bool {
    // Note: intentionally exclude `struct_field_ptr*`, `ptr_slice_ptr_ptr`, and
    // `ptr_slice_len_ptr` from LICM. On x86_64 these fold into `[reg + disp]`
    // addressing modes (zero extra instructions) and hoisting many of them out of
    // a loop bloats register pressure / stack spills and triggers an upstream
    // x86_64 `register_offset` spill bug when the base pointer register is evicted.
    return switch (tag) {
        .slice_ptr,
        .slice_len,
        .agg_field_val,
        .array_to_slice,
        .bit_cast,
        .ptr_cast,
        .trunc,
        .not,
        .add_wrap,
        .sub_wrap,
        .mul_wrap,
        .bit_and,
        .bit_or,
        .xor,
        .slice,
        => true,
        else => false,
    };
}

fn markDefinedInLoop(opt: *const ZestOpt, body: []const Air.Inst.Index, defined: *std.DynamicBitSetUnmanaged) void {
    const tags = opt.air.instructions.items(.tag);
    for (body) |inst| {
        if (@backingInt(inst) < opt.dead.bit_length and
            (opt.dead.isSet(@backingInt(inst)) or opt.hoisted_set.isSet(@backingInt(inst)))) continue;
        defined.set(@backingInt(inst));
        switch (tags[@backingInt(inst)]) {
            .block, .loop => opt.markDefinedInLoop(opt.air.unwrapBlock(inst).body, defined),
            .dbg_inline_block => opt.markDefinedInLoop(opt.air.unwrapDbgBlock(inst).body, defined),
            .cond_br => {
                const cb = opt.air.unwrapCondBr(inst);
                opt.markDefinedInLoop(cb.then_body, defined);
                opt.markDefinedInLoop(cb.else_body, defined);
            },
            .switch_br, .loop_switch_br => {
                const sw = opt.air.unwrapSwitch(inst);
                var it = sw.iterateCases();
                while (it.next()) |case| opt.markDefinedInLoop(case.body, defined);
                const eb = it.elseBody();
                if (eb.len > 0) opt.markDefinedInLoop(eb, defined);
            },
            .@"try", .try_cold => opt.markDefinedInLoop(opt.air.unwrapTry(inst).else_body, defined),
            .try_ptr, .try_ptr_cold => opt.markDefinedInLoop(opt.air.unwrapTryPtr(inst).else_body, defined),
            else => {},
        }
    }
}

const InvariantCheckCtx = struct {
    defined: *const std.DynamicBitSetUnmanaged,
    all_outside: bool,
};

fn licmBody(opt: *ZestOpt, body: []const Air.Inst.Index) Allocator.Error!void {
    for (body) |inst| {
        if (@backingInt(inst) < opt.dead.bit_length and
            (opt.dead.isSet(@backingInt(inst)) or opt.hoisted_set.isSet(@backingInt(inst)))) continue;
        switch (opt.air.instructions.items(.tag)[@backingInt(inst)]) {
            .loop => {
                const loop_body = opt.air.unwrapBlock(inst).body;
                // Compute all instructions defined inside this loop.
                var defined = try std.DynamicBitSetUnmanaged.initEmpty(opt.gpa, opt.air.instructions.len);
                defer defined.deinit(opt.gpa);
                opt.markDefinedInLoop(loop_body, &defined);

                var hoisted_list: std.ArrayListUnmanaged(Air.Inst.Index) = .empty;
                errdefer hoisted_list.deinit(opt.gpa);

                var hoisted_slice_ptrs: std.AutoHashMapUnmanaged(Air.Inst.Ref, Air.Inst.Ref) = .empty;
                defer hoisted_slice_ptrs.deinit(opt.gpa);

                try opt.hoistFromLoopBody(loop_body, &defined, &hoisted_list, &hoisted_slice_ptrs);
                if (hoisted_list.items.len > 0) {
                    try opt.hoisted_for_loop.put(opt.gpa, inst, hoisted_list);
                    opt.any_structural_change = true;
                } else {
                    hoisted_list.deinit(opt.gpa);
                }

                // Recurse into nested loops inside this loop.
                try opt.licmBody(loop_body);
            },
            .block => try opt.licmBody(opt.air.unwrapBlock(inst).body),
            .dbg_inline_block => try opt.licmBody(opt.air.unwrapDbgBlock(inst).body),
            .cond_br => {
                const cb = opt.air.unwrapCondBr(inst);
                try opt.licmBody(cb.then_body);
                try opt.licmBody(cb.else_body);
            },
            .switch_br, .loop_switch_br => {
                const sw = opt.air.unwrapSwitch(inst);
                var it = sw.iterateCases();
                while (it.next()) |case| try opt.licmBody(case.body);
                const eb = it.elseBody();
                if (eb.len > 0) try opt.licmBody(eb);
            },
            .@"try", .try_cold => try opt.licmBody(opt.air.unwrapTry(inst).else_body),
            .try_ptr, .try_ptr_cold => try opt.licmBody(opt.air.unwrapTryPtr(inst).else_body),
            else => {},
        }
    }
}

fn isRefOutsideLoop(ref: Air.Inst.Ref, defined: *const std.DynamicBitSetUnmanaged) bool {
    const idx = ref.toIndexAllowNone() orelse return true;
    if (@backingInt(idx) >= defined.bit_length) return true;
    return !defined.isSet(@backingInt(idx));
}

fn getOrHoistSlicePtr(
    opt: *ZestOpt,
    slice_ref: Air.Inst.Ref,
    defined: *const std.DynamicBitSetUnmanaged,
    hoisted_list: *std.ArrayListUnmanaged(Air.Inst.Index),
    hoisted_slice_ptrs: *std.AutoHashMapUnmanaged(Air.Inst.Ref, Air.Inst.Ref),
) Allocator.Error!Air.Inst.Ref {
    if (hoisted_slice_ptrs.get(slice_ref)) |existing| return existing;
    const zcu = opt.pt.zcu;
    const ip = &zcu.intern_pool;
    opt.air.instructions = opt.air_instructions.slice();
    const slice_ty = opt.air.typeOf(slice_ref, ip);
    const ptr_ty = slice_ty.slicePtrFieldType(zcu);

    // If `slice_ref` is directly `.slice(ptr, len)` with `ptr` outside the loop
    // and matching `ptr_ty`, use `ptr` directly without emitting `.slice_ptr`!
    if (slice_ref.toIndexAllowNone()) |slice_idx| {
        if (opt.air.instructions.items(.tag)[@backingInt(slice_idx)] == .slice) {
            const extra = opt.air.extraData(Air.Bin, opt.air.instructions.items(.data)[@backingInt(slice_idx)].ty_pl.payload).data;
            if (isRefOutsideLoop(extra.lhs, defined) and
                opt.air.typeOf(extra.lhs, ip).toIntern() == ptr_ty.toIntern())
            {
                try hoisted_slice_ptrs.put(opt.gpa, slice_ref, extra.lhs);
                return extra.lhs;
            }
        }
    }

    const new_idx: Air.Inst.Index = @fromBackingInt(@as(u32, @intCast(opt.air_instructions.len)));
    try opt.air_instructions.append(opt.gpa, .{
        .tag = .slice_ptr,
        .data = .{ .ty_op = .{ .ty = ptr_ty, .operand = slice_ref } },
    });
    opt.air.instructions = opt.air_instructions.slice();
    try hoisted_list.append(opt.gpa, new_idx);
    const ref = new_idx.toRef();
    try hoisted_slice_ptrs.put(opt.gpa, slice_ref, ref);
    return ref;
}

fn hoistFromLoopBody(
    opt: *ZestOpt,
    body: []const Air.Inst.Index,
    defined: *std.DynamicBitSetUnmanaged,
    hoisted_list: *std.ArrayListUnmanaged(Air.Inst.Index),
    hoisted_slice_ptrs: *std.AutoHashMapUnmanaged(Air.Inst.Ref, Air.Inst.Ref),
) Allocator.Error!void {
    for (body) |inst| {
        if (@backingInt(inst) < opt.dead.bit_length and
            (opt.dead.isSet(@backingInt(inst)) or opt.hoisted_set.isSet(@backingInt(inst)))) continue;
        const tag = opt.air.instructions.items(.tag)[@backingInt(inst)];

        // Lower slice indexing ops (`slice_elem_val`, `slice_elem_ptr`, `ptr_elem_val`,
        // `ptr_elem_ptr`, `ptr_add`, `ptr_sub`) on a loop-invariant slice to use a hoisted
        // `slice_ptr(s)` (or the underlying pointer of `.slice(p, l)`), eliminating 16-byte
        // `vmovdqu` slice copies on every iteration!
        if (tag == .slice_elem_val or tag == .ptr_elem_val) {
            const bin = opt.air.instructions.items(.data)[@backingInt(inst)].bin_op;
            if (isRefOutsideLoop(bin.lhs, defined)) {
                const zcu = opt.pt.zcu;
                const ip = &zcu.intern_pool;
                opt.air.instructions = opt.air_instructions.slice();
                const lhs_ty = opt.air.typeOf(bin.lhs, ip);
                if (lhs_ty.zigTypeTag(zcu) == .pointer and lhs_ty.ptrSize(zcu) == .slice) {
                    const ptr_ref = try opt.getOrHoistSlicePtr(bin.lhs, defined, hoisted_list, hoisted_slice_ptrs);
                    opt.air.instructions.items(.tag)[@backingInt(inst)] = .ptr_elem_val;
                    opt.air.instructions.items(.data)[@backingInt(inst)].bin_op.lhs = ptr_ref;
                    continue;
                }
            }
        } else if (tag == .slice_elem_ptr or tag == .ptr_elem_ptr or tag == .ptr_add or tag == .ptr_sub) {
            const payload = opt.air.instructions.items(.data)[@backingInt(inst)].ty_pl.payload;
            const lhs: Air.Inst.Ref = @fromBackingInt(@intCast(opt.air.extra.items[payload]));
            if (isRefOutsideLoop(lhs, defined)) {
                const zcu = opt.pt.zcu;
                const ip = &zcu.intern_pool;
                opt.air.instructions = opt.air_instructions.slice();
                const lhs_ty = opt.air.typeOf(lhs, ip);
                if (lhs_ty.zigTypeTag(zcu) == .pointer and lhs_ty.ptrSize(zcu) == .slice) {
                    const ptr_ref = try opt.getOrHoistSlicePtr(lhs, defined, hoisted_list, hoisted_slice_ptrs);
                    if (tag == .slice_elem_ptr) {
                        opt.air.instructions.items(.tag)[@backingInt(inst)] = .ptr_elem_ptr;
                    }
                    opt.air.extra.items[payload] = @backingInt(ptr_ref);
                    continue;
                }
            }
        }

        if (isLicmSafePure(tag)) {
            if (opt.allOperandsOutsideLoop(inst, defined)) {
                opt.hoisted_set.set(@backingInt(inst));
                defined.unset(@backingInt(inst));
                try hoisted_list.append(opt.gpa, inst);
                continue;
            }
        }
        switch (tag) {
            .block, .loop => try opt.hoistFromLoopBody(opt.air.unwrapBlock(inst).body, defined, hoisted_list, hoisted_slice_ptrs),
            .dbg_inline_block => try opt.hoistFromLoopBody(opt.air.unwrapDbgBlock(inst).body, defined, hoisted_list, hoisted_slice_ptrs),
            .cond_br => {
                const cb = opt.air.unwrapCondBr(inst);
                try opt.hoistFromLoopBody(cb.then_body, defined, hoisted_list, hoisted_slice_ptrs);
                try opt.hoistFromLoopBody(cb.else_body, defined, hoisted_list, hoisted_slice_ptrs);
            },
            .switch_br, .loop_switch_br => {
                const sw = opt.air.unwrapSwitch(inst);
                var it = sw.iterateCases();
                while (it.next()) |case| try opt.hoistFromLoopBody(case.body, defined, hoisted_list, hoisted_slice_ptrs);
                const eb = it.elseBody();
                if (eb.len > 0) try opt.hoistFromLoopBody(eb, defined, hoisted_list, hoisted_slice_ptrs);
            },
            // Intentionally do NOT hoist out of cold error paths (`try` / `try_ptr` else_body):
            // hoisting cold-path computations into a hot loop preheader adds dead work and
            // register pressure on the common non-error path.
            .@"try", .try_cold, .try_ptr, .try_ptr_cold => {},
            else => {},
        }
    }
}

fn allOperandsOutsideLoop(
    opt: *ZestOpt,
    inst: Air.Inst.Index,
    defined: *const std.DynamicBitSetUnmanaged,
) bool {
    const tags = opt.air.instructions.items(.tag);
    const datas = opt.air.instructions.items(.data);
    switch (tags[@backingInt(inst)]) {
        .slice_ptr,
        .slice_len,
        .ptr_slice_ptr_ptr,
        .ptr_slice_len_ptr,
        .struct_field_ptr_index_0,
        .struct_field_ptr_index_1,
        .struct_field_ptr_index_2,
        .struct_field_ptr_index_3,
        .array_to_slice,
        .bit_cast,
        .ptr_cast,
        .trunc,
        .not,
        => {
            const ref = datas[@backingInt(inst)].ty_op.operand;
            return isRefOutsideLoop(ref, defined);
        },
        .struct_field_ptr, .agg_field_val => {
            const extra = opt.air.extraData(Air.StructField, datas[@backingInt(inst)].ty_pl.payload).data;
            return isRefOutsideLoop(extra.struct_operand, defined);
        },
        .add_wrap, .sub_wrap, .mul_wrap, .bit_and, .bit_or, .xor => {
            const bin = datas[@backingInt(inst)].bin_op;
            return isRefOutsideLoop(bin.lhs, defined) and isRefOutsideLoop(bin.rhs, defined);
        },
        .slice => {
            const extra = opt.air.extraData(Air.Bin, datas[@backingInt(inst)].ty_pl.payload).data;
            return isRefOutsideLoop(extra.lhs, defined) and isRefOutsideLoop(extra.rhs, defined);
        },
        else => return false,
    }
}

// ============================================================================
// Step 6: Compact Bodies in `air.extra`
// ============================================================================

fn buildCompactedBody(
    opt: *ZestOpt,
    orig_body: []const Air.Inst.Index,
    out: *std.ArrayListUnmanaged(Air.Inst.Index),
) Allocator.Error!void {
    // Copy original slice indices because recursing into child control-flow
    // instructions may append to `air.extra` and reallocate `air.extra.items`!
    const tmp = try opt.gpa.dupe(Air.Inst.Index, orig_body);
    defer opt.gpa.free(tmp);

    for (tmp) |inst| {
        if (@backingInt(inst) < opt.dead.bit_length and
            (opt.dead.isSet(@backingInt(inst)) or opt.hoisted_set.isSet(@backingInt(inst)))) continue;

        // If this is a flattened single-exit `.block`, splice its compacted body directly inline!
        if (@backingInt(inst) < opt.flattened_blocks.bit_length and
            opt.flattened_blocks.isSet(@backingInt(inst)))
        {
            try opt.buildCompactedBody(opt.air.unwrapBlock(inst).body, out);
            continue;
        }

        // If this is a `.loop` with hoisted instructions, emit them right before `.loop`!
        if (opt.hoisted_for_loop.get(inst)) |hoisted| {
            try out.appendSlice(opt.gpa, hoisted.items);
        }

        // Recursively compact child bodies of control-flow instructions.
        try opt.compactChildBodies(inst);

        try out.append(opt.gpa, inst);
    }
}

fn compactMainBody(opt: *ZestOpt) Allocator.Error!void {
    const main_idx = opt.air.extra.items[@backingInt(Air.ExtraIndex.main_block)];
    const main_extra = opt.air.extraData(Air.Block, main_idx);
    const orig_body: []const Air.Inst.Index = @ptrCast(opt.air.extra.items[main_extra.end..][0..main_extra.data.body_len]);

    var new_body: std.ArrayListUnmanaged(Air.Inst.Index) = .empty;
    defer new_body.deinit(opt.gpa);
    try opt.buildCompactedBody(orig_body, &new_body);

    const new_payload = try opt.appendBlockExtra(new_body.items);
    opt.air.extra.items[@backingInt(Air.ExtraIndex.main_block)] = new_payload;
}

fn appendBlockExtra(opt: *ZestOpt, body: []const Air.Inst.Index) Allocator.Error!u32 {
    const start: u32 = @intCast(opt.air.extra.items.len);
    try opt.air.extra.ensureUnusedCapacity(opt.gpa, 1 + body.len);
    opt.air.extra.appendAssumeCapacity(@intCast(body.len));
    opt.air.extra.appendSliceAssumeCapacity(@ptrCast(body));
    return start;
}

fn compactChildBodies(opt: *ZestOpt, inst: Air.Inst.Index) Allocator.Error!void {
    const tag = opt.air.instructions.items(.tag)[@backingInt(inst)];
    switch (tag) {
        .block, .loop => {
            const orig_body = opt.air.unwrapBlock(inst).body;
            var new_body: std.ArrayListUnmanaged(Air.Inst.Index) = .empty;
            defer new_body.deinit(opt.gpa);
            try opt.buildCompactedBody(orig_body, &new_body);
            const new_payload = try opt.appendBlockExtra(new_body.items);
            opt.air.instructions.items(.data)[@backingInt(inst)].ty_pl.payload = new_payload;
        },
        .dbg_inline_block => {
            const unwrapped = opt.air.unwrapDbgBlock(inst);
            const func = unwrapped.func;
            var new_body: std.ArrayListUnmanaged(Air.Inst.Index) = .empty;
            defer new_body.deinit(opt.gpa);
            try opt.buildCompactedBody(unwrapped.body, &new_body);
            const start: u32 = @intCast(opt.air.extra.items.len);
            try opt.air.extra.ensureUnusedCapacity(opt.gpa, 2 + new_body.items.len);
            opt.air.extra.appendAssumeCapacity(@backingInt(func));
            opt.air.extra.appendAssumeCapacity(@intCast(new_body.items.len));
            opt.air.extra.appendSliceAssumeCapacity(@ptrCast(new_body.items));
            opt.air.instructions.items(.data)[@backingInt(inst)].ty_pl.payload = start;
        },
        .@"try", .try_cold => {
            const orig_body = opt.air.unwrapTry(inst).else_body;
            var new_body: std.ArrayListUnmanaged(Air.Inst.Index) = .empty;
            defer new_body.deinit(opt.gpa);
            try opt.buildCompactedBody(orig_body, &new_body);
            const new_payload = try opt.appendBlockExtra(new_body.items);
            opt.air.instructions.items(.data)[@backingInt(inst)].pl_op.payload = new_payload;
        },
        .try_ptr, .try_ptr_cold => {
            const unwrapped = opt.air.unwrapTryPtr(inst);
            const ptr = unwrapped.error_union_ptr;
            var new_body: std.ArrayListUnmanaged(Air.Inst.Index) = .empty;
            defer new_body.deinit(opt.gpa);
            try opt.buildCompactedBody(unwrapped.else_body, &new_body);
            const start: u32 = @intCast(opt.air.extra.items.len);
            try opt.air.extra.ensureUnusedCapacity(opt.gpa, 2 + new_body.items.len);
            opt.air.extra.appendAssumeCapacity(@backingInt(ptr));
            opt.air.extra.appendAssumeCapacity(@intCast(new_body.items.len));
            opt.air.extra.appendSliceAssumeCapacity(@ptrCast(new_body.items));
            opt.air.instructions.items(.data)[@backingInt(inst)].ty_pl.payload = start;
        },
        .cond_br => {
            const old_payload = opt.air.instructions.items(.data)[@backingInt(inst)].pl_op.payload;
            const header = opt.air.extraData(Air.CondBr, old_payload);
            const hints = header.data.branch_hints;
            const orig_then: []const Air.Inst.Index = @ptrCast(opt.air.extra.items[header.end..][0..header.data.then_body_len]);
            const orig_else: []const Air.Inst.Index = @ptrCast(opt.air.extra.items[header.end + header.data.then_body_len ..][0..header.data.else_body_len]);

            // Copy `orig_else` before compacting `orig_then` (which may reallocate `air.extra`).
            const else_copy = try opt.gpa.dupe(Air.Inst.Index, orig_else);
            defer opt.gpa.free(else_copy);

            var new_then: std.ArrayListUnmanaged(Air.Inst.Index) = .empty;
            defer new_then.deinit(opt.gpa);
            try opt.buildCompactedBody(orig_then, &new_then);

            var new_else: std.ArrayListUnmanaged(Air.Inst.Index) = .empty;
            defer new_else.deinit(opt.gpa);
            try opt.buildCompactedBody(else_copy, &new_else);

            const start: u32 = @intCast(opt.air.extra.items.len);
            try opt.air.extra.ensureUnusedCapacity(opt.gpa, 3 + new_then.items.len + new_else.items.len);
            opt.air.extra.appendAssumeCapacity(@intCast(new_then.items.len));
            opt.air.extra.appendAssumeCapacity(@intCast(new_else.items.len));
            opt.air.extra.appendAssumeCapacity(@bitCast(hints));
            opt.air.extra.appendSliceAssumeCapacity(@ptrCast(new_then.items));
            opt.air.extra.appendSliceAssumeCapacity(@ptrCast(new_else.items));
            opt.air.instructions.items(.data)[@backingInt(inst)].pl_op.payload = start;
        },
        .switch_br, .loop_switch_br => {
            const sw = opt.air.unwrapSwitch(inst);
            const cases_len = sw.cases_len;
            const hint_bag_count = @divCeil(cases_len + 1, 10);

            // Snapshot branch hints, case headers/items/ranges/bodies, and else body
            // before recursing (which may reallocate `air.extra`).
            const hints_copy = try opt.gpa.dupe(u32, opt.air.extra.items[sw.branch_hints_start..][0..hint_bag_count]);
            defer opt.gpa.free(hints_copy);

            const SavedCase = struct {
                items: []Air.Inst.Ref,
                ranges: [][2]Air.Inst.Ref,
                body: []Air.Inst.Index,
            };
            const saved_cases = try opt.gpa.alloc(SavedCase, cases_len);
            var saved_count: usize = 0;
            defer {
                for (saved_cases[0..saved_count]) |sc| {
                    opt.gpa.free(sc.items);
                    opt.gpa.free(sc.ranges);
                    opt.gpa.free(sc.body);
                }
                opt.gpa.free(saved_cases);
            }

            var it = sw.iterateCases();
            while (it.next()) |case| {
                const items_copy = try opt.gpa.dupe(Air.Inst.Ref, case.items);
                errdefer opt.gpa.free(items_copy);
                const ranges_copy = try opt.gpa.dupe([2]Air.Inst.Ref, case.ranges);
                errdefer opt.gpa.free(ranges_copy);
                const body_copy = try opt.gpa.dupe(Air.Inst.Index, case.body);
                saved_cases[saved_count] = .{
                    .items = items_copy,
                    .ranges = ranges_copy,
                    .body = body_copy,
                };
                saved_count += 1;
            }
            const else_copy = try opt.gpa.dupe(Air.Inst.Index, it.elseBody());
            defer opt.gpa.free(else_copy);

            // Compact each case body and else body.
            const new_case_bodies = try opt.gpa.alloc(std.ArrayListUnmanaged(Air.Inst.Index), cases_len);
            var built_count: usize = 0;
            defer {
                for (new_case_bodies[0..built_count]) |*b| b.deinit(opt.gpa);
                opt.gpa.free(new_case_bodies);
            }
            for (saved_cases) |sc| {
                var nb: std.ArrayListUnmanaged(Air.Inst.Index) = .empty;
                errdefer nb.deinit(opt.gpa);
                try opt.buildCompactedBody(sc.body, &nb);
                new_case_bodies[built_count] = nb;
                built_count += 1;
            }

            var new_else: std.ArrayListUnmanaged(Air.Inst.Index) = .empty;
            defer new_else.deinit(opt.gpa);
            if (else_copy.len > 0) {
                try opt.buildCompactedBody(else_copy, &new_else);
            }

            // Append new SwitchBr payload to `air.extra`.
            const start: u32 = @intCast(opt.air.extra.items.len);
            try opt.air.extra.append(opt.gpa, cases_len);
            try opt.air.extra.append(opt.gpa, @intCast(new_else.items.len));
            try opt.air.extra.appendSlice(opt.gpa, hints_copy);
            for (saved_cases, new_case_bodies) |sc, nb| {
                try opt.air.extra.append(opt.gpa, @intCast(sc.items.len));
                try opt.air.extra.append(opt.gpa, @intCast(sc.ranges.len));
                try opt.air.extra.append(opt.gpa, @intCast(nb.items.len));
                try opt.air.extra.appendSlice(opt.gpa, @ptrCast(sc.items));
                for (sc.ranges) |r| {
                    try opt.air.extra.append(opt.gpa, @backingInt(r[0]));
                    try opt.air.extra.append(opt.gpa, @backingInt(r[1]));
                }
                try opt.air.extra.appendSlice(opt.gpa, @ptrCast(nb.items));
            }
            try opt.air.extra.appendSlice(opt.gpa, @ptrCast(new_else.items));
            opt.air.instructions.items(.data)[@backingInt(inst)].pl_op.payload = start;
        },
        else => {},
    }
}

// ============================================================================
// Exhaustive Operand Visitor (matches `Air.Liveness.analyzeInst` 1-to-1)
// ============================================================================

fn forEachOperand(
    opt: *ZestOpt,
    inst: Air.Inst.Index,
    comptime cb: fn (*ZestOpt, *Air.Inst.Ref) void,
) void {
    const ip = &opt.pt.zcu.intern_pool;
    const tag = opt.air.instructions.items(.tag)[@backingInt(inst)];
    const data_ptr = &opt.air.instructions.items(.data)[@backingInt(inst)];

    switch (tag) {
        .add,
        .add_safe,
        .add_optimized,
        .add_wrap,
        .add_sat,
        .sub,
        .sub_safe,
        .sub_optimized,
        .sub_wrap,
        .sub_sat,
        .mul,
        .mul_safe,
        .mul_optimized,
        .mul_wrap,
        .mul_sat,
        .div_float,
        .div_float_optimized,
        .div_trunc,
        .div_trunc_optimized,
        .div_floor,
        .div_floor_optimized,
        .div_exact,
        .div_exact_optimized,
        .div_ceil,
        .div_ceil_optimized,
        .rem,
        .rem_optimized,
        .mod,
        .mod_optimized,
        .bit_and,
        .bit_or,
        .xor,
        .cmp_lt,
        .cmp_lt_optimized,
        .cmp_lte,
        .cmp_lte_optimized,
        .cmp_eq,
        .cmp_eq_optimized,
        .cmp_gte,
        .cmp_gte_optimized,
        .cmp_gt,
        .cmp_gt_optimized,
        .cmp_neq,
        .cmp_neq_optimized,
        .store,
        .store_safe,
        .array_elem_val,
        .slice_elem_val,
        .ptr_elem_val,
        .shl,
        .shl_exact,
        .shl_sat,
        .shr,
        .shr_exact,
        .atomic_store_unordered,
        .atomic_store_monotonic,
        .atomic_store_release,
        .atomic_store_seq_cst,
        .set_union_tag,
        .min,
        .max,
        .memset,
        .memset_safe,
        .memcpy,
        .memmove,
        .legalize_vec_elem_val,
        => {
            cb(opt, &data_ptr.bin_op.lhs);
            cb(opt, &data_ptr.bin_op.rhs);
        },

        .arg,
        .alloc,
        .ret_ptr,
        .breakpoint,
        .dbg_stmt,
        .dbg_empty_stmt,
        .ret_addr,
        .frame_addr,
        .wasm_memory_size,
        .err_return_trace,
        .save_err_return_trace_index,
        .runtime_nav_ptr,
        .c_va_start,
        .work_item_id,
        .work_group_size,
        .work_group_id,
        .trap,
        .unreach,
        .block,
        .dbg_inline_block,
        .loop,
        .repeat,
        => {},

        .inferred_alloc, .inferred_alloc_comptime => unreachable,

        .not,
        .bit_cast,
        .bit_cast_safe,
        .ptr_cast,
        .ptr_from_int,
        .int_from_ptr,
        .error_cast,
        .error_from_int,
        .int_from_error,
        .union_from_enum,
        .load,
        .fpext,
        .fptrunc,
        .int_cast,
        .int_cast_safe,
        .trunc,
        .optional_payload,
        .optional_payload_ptr,
        .optional_payload_ptr_set,
        .errunion_payload_ptr_set,
        .wrap_optional,
        .unwrap_errunion_payload,
        .unwrap_errunion_err,
        .unwrap_errunion_payload_ptr,
        .unwrap_errunion_err_ptr,
        .wrap_errunion_payload,
        .wrap_errunion_err,
        .slice_ptr,
        .slice_len,
        .ptr_slice_len_ptr,
        .ptr_slice_ptr_ptr,
        .struct_field_ptr_index_0,
        .struct_field_ptr_index_1,
        .struct_field_ptr_index_2,
        .struct_field_ptr_index_3,
        .array_to_slice,
        .array_to_vector,
        .int_from_float,
        .int_from_float_optimized,
        .int_from_float_safe,
        .int_from_float_optimized_safe,
        .float_from_int,
        .get_union_tag,
        .clz,
        .ctz,
        .popcount,
        .byte_swap,
        .bit_reverse,
        .splat,
        .error_set_has_value,
        .addrspace_cast,
        .c_va_arg,
        .c_va_copy,
        .abs,
        => {
            cb(opt, &data_ptr.ty_op.operand);
        },

        .is_null,
        .is_non_null,
        .is_null_ptr,
        .is_non_null_ptr,
        .is_err,
        .is_non_err,
        .is_err_ptr,
        .is_non_err_ptr,
        .is_named_enum_value,
        .tag_name,
        .error_name,
        .sqrt,
        .sin,
        .cos,
        .tan,
        .exp,
        .exp2,
        .log,
        .log2,
        .log10,
        .floor,
        .ceil,
        .round,
        .trunc_float,
        .neg,
        .neg_optimized,
        .cmp_lte_errors_len,
        .set_err_return_trace,
        .c_va_end,
        .ret,
        .ret_safe,
        .ret_load,
        => {
            cb(opt, &data_ptr.un_op);
        },

        .add_with_overflow,
        .sub_with_overflow,
        .mul_with_overflow,
        .shl_with_overflow,
        .ptr_add,
        .ptr_sub,
        .ptr_elem_ptr,
        .slice_elem_ptr,
        .slice,
        => {
            const payload = data_ptr.ty_pl.payload;
            const refs: *[2]Air.Inst.Ref = @ptrCast(opt.air.extra.items[payload..][0..2]);
            cb(opt, &refs[0]);
            cb(opt, &refs[1]);
        },

        .dbg_var_ptr,
        .dbg_var_val,
        .dbg_arg_inline,
        .cond_br,
        .switch_br,
        .loop_switch_br,
        .@"try",
        .try_cold,
        .wasm_memory_grow,
        => {
            cb(opt, &data_ptr.pl_op.operand);
        },

        .try_ptr, .try_ptr_cold => {
            const payload = data_ptr.ty_pl.payload;
            const ref_ptr: *Air.Inst.Ref = @ptrCast(&opt.air.extra.items[payload]);
            cb(opt, ref_ptr);
        },

        .prefetch => {
            cb(opt, &data_ptr.prefetch.ptr);
        },

        .call, .call_always_tail, .call_never_tail, .call_never_inline => {
            cb(opt, &data_ptr.pl_op.operand);
            const payload = data_ptr.pl_op.payload;
            const args_len = opt.air.extra.items[payload];
            const args: []Air.Inst.Ref = @ptrCast(opt.air.extra.items[payload + 1 ..][0..args_len]);
            for (args) |*arg| cb(opt, arg);
        },

        .select, .mul_add, .legalize_vec_store_elem => {
            cb(opt, &data_ptr.pl_op.operand);
            const payload = data_ptr.pl_op.payload;
            const refs: *[2]Air.Inst.Ref = @ptrCast(opt.air.extra.items[payload..][0..2]);
            cb(opt, &refs[0]);
            cb(opt, &refs[1]);
        },

        .shuffle_one => {
            const mask_len: u32 = data_ptr.ty_pl.ty.vectorLen(opt.pt.zcu);
            const payload = data_ptr.ty_pl.payload;
            const ref_ptr: *Air.Inst.Ref = @ptrCast(&opt.air.extra.items[payload + mask_len]);
            cb(opt, ref_ptr);
        },

        .shuffle_two => {
            const mask_len: u32 = data_ptr.ty_pl.ty.vectorLen(opt.pt.zcu);
            const payload = data_ptr.ty_pl.payload;
            const refs: *[2]Air.Inst.Ref = @ptrCast(opt.air.extra.items[payload + mask_len ..][0..2]);
            cb(opt, &refs[0]);
            cb(opt, &refs[1]);
        },

        .reduce, .reduce_optimized => {
            cb(opt, &data_ptr.reduce.operand);
        },

        .cmp_vector, .cmp_vector_optimized => {
            // Air.VectorCmp = { lhs: Inst.Ref, rhs: Inst.Ref, op: CompareOperator }
            const payload = data_ptr.ty_pl.payload;
            const refs: *[2]Air.Inst.Ref = @ptrCast(opt.air.extra.items[payload..][0..2]);
            cb(opt, &refs[0]);
            cb(opt, &refs[1]);
        },

        .aggregate_init => {
            const ty_pl = data_ptr.ty_pl;
            const len = @as(usize, @intCast(ty_pl.ty.arrayLenIp(ip)));
            const elems: []Air.Inst.Ref = @ptrCast(opt.air.extra.items[ty_pl.payload..][0..len]);
            for (elems) |*e| cb(opt, e);
        },

        .union_init => {
            // Air.UnionInit = { field_index: u32, init: Inst.Ref }
            const payload = data_ptr.ty_pl.payload;
            const ref_ptr: *Air.Inst.Ref = @ptrCast(&opt.air.extra.items[payload + 1]);
            cb(opt, ref_ptr);
        },

        .struct_field_ptr, .agg_field_val, .spirv_runtime_array_len => {
            // Air.StructField = { struct_operand: Inst.Ref, field_index: u32 }
            const payload = data_ptr.ty_pl.payload;
            const ref_ptr: *Air.Inst.Ref = @ptrCast(&opt.air.extra.items[payload]);
            cb(opt, ref_ptr);
        },

        .field_parent_ptr => {
            // Air.FieldParentPtr = { field_ptr: Inst.Ref, field_index: u32 }
            const payload = data_ptr.ty_pl.payload;
            const ref_ptr: *Air.Inst.Ref = @ptrCast(&opt.air.extra.items[payload]);
            cb(opt, ref_ptr);
        },

        .cmpxchg_strong, .cmpxchg_weak => {
            // Air.Cmpxchg = { ptr: Inst.Ref, expected_value: Inst.Ref, new_value: Inst.Ref, ... }
            const payload = data_ptr.ty_pl.payload;
            const refs: *[3]Air.Inst.Ref = @ptrCast(opt.air.extra.items[payload..][0..3]);
            cb(opt, &refs[0]);
            cb(opt, &refs[1]);
            cb(opt, &refs[2]);
        },

        .atomic_load => {
            cb(opt, &data_ptr.atomic_load.ptr);
        },

        .atomic_rmw => {
            // pl_op.operand = ptr; extra Air.AtomicRmw = { operand: Inst.Ref, ... }
            cb(opt, &data_ptr.pl_op.operand);
            const payload = data_ptr.pl_op.payload;
            const ref_ptr: *Air.Inst.Ref = @ptrCast(&opt.air.extra.items[payload]);
            cb(opt, ref_ptr);
        },

        .br, .switch_dispatch => {
            cb(opt, &data_ptr.br.operand);
        },

        .assembly => {
            const unwrapped = opt.air.unwrapAsm(inst);
            // Outputs and inputs are stored in `air.extra.items` right after `Air.Asm` header.
            const payload = data_ptr.ty_pl.payload;
            const extra_hdr = opt.air.extraData(Air.Asm, payload);
            var extra_i = extra_hdr.end;
            for (0..unwrapped.outputs.len) |_| {
                const ref_ptr: *Air.Inst.Ref = @ptrCast(&opt.air.extra.items[extra_i]);
                if (ref_ptr.* != .none) cb(opt, ref_ptr);
                extra_i += 1;
            }
            for (0..unwrapped.inputs.len) |_| {
                const ref_ptr: *Air.Inst.Ref = @ptrCast(&opt.air.extra.items[extra_i]);
                cb(opt, ref_ptr);
                extra_i += 1;
            }
        },

        .legalize_compiler_rt_call => {
            const payload = data_ptr.legalize_compiler_rt_call.payload;
            const args_len = opt.air.extra.items[payload];
            const args: []Air.Inst.Ref = @ptrCast(opt.air.extra.items[payload + 1 ..][0..args_len]);
            for (args) |*arg| cb(opt, arg);
        },
    }
}


// ============================================================================
// Single-Exit `.block` Flattening Helpers
// ============================================================================

fn canFlattenSingleExitBlock(
    opt: *const ZestOpt,
    blk_inst: Air.Inst.Index,
    blk_body: []const Air.Inst.Index,
) bool {
    if (blk_body.len == 0) return false;
    const tags = opt.air.instructions.items(.tag);
    const datas = opt.air.instructions.items(.data);
    const last = blk_body[blk_body.len - 1];
    if (tags[@backingInt(last)] != .br) return false;
    if (datas[@backingInt(last)].br.block_inst != blk_inst) return false;
    return !opt.hasBrTargeting(blk_body[0 .. blk_body.len - 1], blk_inst);
}

fn hasBrTargeting(
    opt: *const ZestOpt,
    body: []const Air.Inst.Index,
    target_blk: Air.Inst.Index,
) bool {
    const tags = opt.air.instructions.items(.tag);
    const datas = opt.air.instructions.items(.data);
    for (body) |inst| {
        switch (tags[@backingInt(inst)]) {
            .br => {
                if (datas[@backingInt(inst)].br.block_inst == target_blk) return true;
            },
            .block, .loop => {
                if (opt.hasBrTargeting(opt.air.unwrapBlock(inst).body, target_blk)) return true;
            },
            .dbg_inline_block => {
                if (opt.hasBrTargeting(opt.air.unwrapDbgBlock(inst).body, target_blk)) return true;
            },
            .cond_br => {
                const cb = opt.air.unwrapCondBr(inst);
                if (opt.hasBrTargeting(cb.then_body, target_blk)) return true;
                if (opt.hasBrTargeting(cb.else_body, target_blk)) return true;
            },
            .switch_br, .loop_switch_br => {
                const sw = opt.air.unwrapSwitch(inst);
                var it = sw.iterateCases();
                while (it.next()) |case| {
                    if (opt.hasBrTargeting(case.body, target_blk)) return true;
                }
                const eb = it.elseBody();
                if (eb.len > 0 and opt.hasBrTargeting(eb, target_blk)) return true;
            },
            .@"try", .try_cold => {
                if (opt.hasBrTargeting(opt.air.unwrapTry(inst).else_body, target_blk)) return true;
            },
            .try_ptr, .try_ptr_cold => {
                if (opt.hasBrTargeting(opt.air.unwrapTryPtr(inst).else_body, target_blk)) return true;
            },
            else => {},
        }
    }
    return false;
}

// ============================================================================
// AIR-Level Small Function Inlining
// ============================================================================

const MAX_INLINE_INSTS: usize = 64;
const MAX_INLINE_DEPTH: usize = 3;
const MAX_INLINE_GROWTH: usize = 256;
const MAX_PREPARE_DEPTH: u32 = 4;

threadlocal var prepare_depth: u32 = 0;

pub const CachedAir = struct {
    air: Air,
    arg_types: []InternPool.Index,
    ret_ty: InternPool.Index,

    fn deinit(self: *CachedAir, gpa: Allocator) void {
        self.air.deinit(gpa);
        gpa.free(self.arg_types);
        gpa.destroy(self);
    }
};

pub const InlineCache = struct {
    mutex: std.Io.Mutex,
    entries: std.AutoHashMapUnmanaged(InternPool.Index, ?*const CachedAir),
    all_allocs: std.ArrayListUnmanaged(*CachedAir),

    pub const empty: InlineCache = .{
        .mutex = .init,
        .entries = .empty,
        .all_allocs = .empty,
    };

    pub fn deinit(self: *InlineCache, gpa: Allocator) void {
        for (self.all_allocs.items) |entry| {
            entry.deinit(gpa);
        }
        self.all_allocs.deinit(gpa);
        self.entries.deinit(gpa);
    }

    pub fn contains(self: *InlineCache, io: std.Io, func_index: InternPool.Index) bool {
        self.mutex.lockUncancelable(io);
        defer self.mutex.unlock(io);
        return self.entries.contains(func_index);
    }

    pub fn get(self: *InlineCache, io: std.Io, func_index: InternPool.Index) ?*const CachedAir {
        self.mutex.lockUncancelable(io);
        defer self.mutex.unlock(io);
        return self.entries.get(func_index) orelse null;
    }

    pub fn put(self: *InlineCache, io: std.Io, gpa: Allocator, func_index: InternPool.Index, cached: ?*CachedAir) Allocator.Error!void {
        self.mutex.lockUncancelable(io);
        defer self.mutex.unlock(io);
        if (cached) |c| {
            try self.all_allocs.append(gpa, c);
        }
        try self.entries.put(gpa, func_index, cached);
    }
};

/// Called on the Sema thread in `Zcu.PerThread.analyzeFuncBody` before dispatching codegen.
/// 1. Caches `func_index`'s AIR if it is a small inlineable candidate.
/// 2. Eagerly ensures direct small candidate callees are analyzed so their AIR is in the cache
///    before this caller's codegen worker runs.
pub fn prepareInlineCache(pt: Zcu.PerThread, func_index: InternPool.Index, air: *const Air) Zcu.SemaError!void {
    const zcu = pt.zcu;
    const gpa = zcu.gpa;
    const io = zcu.comp.io;

    const func = zcu.funcInfo(func_index);
    const mod = zcu.fileByIndex(zcu.navFileScopeIndex(func.owner_nav)).mod orelse return;
    if (mod.optimize_mode == .debug) return;

    // Step 1: Cache `func_index` itself if eligible (or record `null` sentinel so we don't re-check).
    if (!zcu.zest_inline_cache.contains(io, func_index)) {
        const cached = try maybeCloneCalleeAir(zcu, func_index, air);
        try zcu.zest_inline_cache.put(io, gpa, func_index, cached);
    }

    // Step 2: Eagerly analyze direct callees if we are not nested inside an in-progress Sema
    // dependency chain and within the recursion cap.
    if (zcu.analysis_in_progress.count() != 0) return;
    if (prepare_depth >= MAX_PREPARE_DEPTH) return;

    prepare_depth += 1;
    defer prepare_depth -= 1;

    var callees: std.ArrayListUnmanaged(InternPool.Index) = .empty;
    defer callees.deinit(gpa);
    try collectDirectCallTargets(zcu, func_index, air, air.getMainBody(), &callees);

    for (callees.items) |callee_func_index| {
        if (zcu.zest_inline_cache.contains(io, callee_func_index)) continue;
        if (zcu.analysis_in_progress.contains(.wrap(.{ .func = callee_func_index }))) continue;

        pt.ensureFuncBodyUpToDate(callee_func_index, null) catch |err| switch (err) {
            error.AnalysisFail => continue,
            error.OutOfMemory => return error.OutOfMemory,
            error.Canceled => return error.Canceled,
        };
    }
}

fn isCandidateCalleeFunc(zcu: *Zcu, callee_func_index: InternPool.Index) bool {
    const ip = &zcu.intern_pool;
    const key = ip.indexToKey(callee_func_index);
    if (key != .func) return false;
    const f = key.func;
    if (f.ty != f.uncoerced_ty) return false;
    const ty_key = ip.indexToKey(f.ty);
    if (ty_key != .func_type) return false;
    const fn_info = ty_key.func_type;
    if (fn_info.cc != .auto) return false;
    if (fn_info.is_var_args) return false;
    if (fn_info.is_noinline) return false;
    if (fn_info.return_type == .noreturn_type) return false;
    const callee_mod = zcu.fileByIndex(zcu.navFileScopeIndex(f.owner_nav)).mod orelse return false;
    if (callee_mod.optimize_mode == .debug) return false;
    return true;
}

fn collectDirectCallTargets(
    zcu: *Zcu,
    self_func: InternPool.Index,
    air: *const Air,
    body: []const Air.Inst.Index,
    out: *std.ArrayListUnmanaged(InternPool.Index),
) Allocator.Error!void {
    const ip = &zcu.intern_pool;
    const tags = air.instructions.items(.tag);
    for (body) |inst| {
        switch (tags[@backingInt(inst)]) {
            .call => {
                const call = air.unwrapCall(inst);
                if (call.callee.toInterned()) |ip_idx| {
                    if (ip_idx != self_func and isCandidateCalleeFunc(zcu, ip_idx)) {
                        var dup = false;
                        for (out.items) |existing| {
                            if (existing == ip_idx) {
                                dup = true;
                                break;
                            }
                        }
                        if (!dup) try out.append(zcu.gpa, ip_idx);
                    }
                }
            },
            .block, .loop => try collectDirectCallTargets(zcu, self_func, air, air.unwrapBlock(inst).body, out),
            .dbg_inline_block => try collectDirectCallTargets(zcu, self_func, air, air.unwrapDbgBlock(inst).body, out),
            .cond_br => {
                const cb = air.unwrapCondBr(inst);
                try collectDirectCallTargets(zcu, self_func, air, cb.then_body, out);
                try collectDirectCallTargets(zcu, self_func, air, cb.else_body, out);
            },
            .switch_br, .loop_switch_br => {
                const sw = air.unwrapSwitch(inst);
                var it = sw.iterateCases();
                while (it.next()) |case| try collectDirectCallTargets(zcu, self_func, air, case.body, out);
                const eb = it.elseBody();
                if (eb.len > 0) try collectDirectCallTargets(zcu, self_func, air, eb, out);
            },
            .@"try", .try_cold => try collectDirectCallTargets(zcu, self_func, air, air.unwrapTry(inst).else_body, out),
            .try_ptr, .try_ptr_cold => try collectDirectCallTargets(zcu, self_func, air, air.unwrapTryPtr(inst).else_body, out),
            else => {},
        }
    }
    _ = ip;
}

fn isTagCloneableForInline(tag: Air.Inst.Tag) bool {
    return switch (tag) {
        // Forbidden / frame-dependent / exotic payloads we skip inlining:
        .ret_ptr,
        .ret_load,
        .err_return_trace,
        .save_err_return_trace_index,
        .set_err_return_trace,
        .ret_addr,
        .frame_addr,
        .c_va_start,
        .c_va_arg,
        .c_va_copy,
        .c_va_end,
        .call_always_tail,
        .assembly,
        .cmpxchg_strong,
        .cmpxchg_weak,
        .atomic_rmw,
        .shuffle_one,
        .shuffle_two,
        .cmp_vector,
        .cmp_vector_optimized,
        .reduce,
        .reduce_optimized,
        .splat,
        .array_to_vector,
        .bit_reverse,
        .byte_swap,
        .popcount,
        .clz,
        .ctz,
        .legalize_compiler_rt_call,
        .inferred_alloc,
        .inferred_alloc_comptime,
        => false,
        else => true,
    };
}

fn checkBodyInlineable(
    air: *const Air,
    body: []const Air.Inst.Index,
    self_func: InternPool.Index,
    arg_count: *usize,
    ret_count: *usize,
) bool {
    const tags = air.instructions.items(.tag);
    for (body) |inst| {
        const tag = tags[@backingInt(inst)];
        if (!isTagCloneableForInline(tag)) return false;
        switch (tag) {
            .arg => arg_count.* += 1,
            .ret, .ret_safe => ret_count.* += 1,
            .call, .call_never_tail, .call_never_inline => {
                const call = air.unwrapCall(inst);
                if (call.callee.toInterned()) |ip_idx| {
                    if (ip_idx == self_func) return false; // direct recursion
                }
            },
            .block, .loop => {
                if (!checkBodyInlineable(air, air.unwrapBlock(inst).body, self_func, arg_count, ret_count)) return false;
            },
            .dbg_inline_block => {
                if (!checkBodyInlineable(air, air.unwrapDbgBlock(inst).body, self_func, arg_count, ret_count)) return false;
            },
            .cond_br => {
                const cb = air.unwrapCondBr(inst);
                if (!checkBodyInlineable(air, cb.then_body, self_func, arg_count, ret_count)) return false;
                if (!checkBodyInlineable(air, cb.else_body, self_func, arg_count, ret_count)) return false;
            },
            .switch_br, .loop_switch_br => {
                const sw = air.unwrapSwitch(inst);
                var it = sw.iterateCases();
                while (it.next()) |case| {
                    if (!checkBodyInlineable(air, case.body, self_func, arg_count, ret_count)) return false;
                }
                const eb = it.elseBody();
                if (eb.len > 0 and !checkBodyInlineable(air, eb, self_func, arg_count, ret_count)) return false;
            },
            .@"try", .try_cold => {
                if (!checkBodyInlineable(air, air.unwrapTry(inst).else_body, self_func, arg_count, ret_count)) return false;
            },
            .try_ptr, .try_ptr_cold => {
                if (!checkBodyInlineable(air, air.unwrapTryPtr(inst).else_body, self_func, arg_count, ret_count)) return false;
            },
            else => {},
        }
    }
    return true;
}

fn maybeCloneCalleeAir(zcu: *Zcu, func_index: InternPool.Index, air: *const Air) Allocator.Error!?*CachedAir {
    if (!isCandidateCalleeFunc(zcu, func_index)) return null;
    if (air.instructions.len == 0 or air.instructions.len > MAX_INLINE_INSTS) return null;

    var arg_count: usize = 0;
    var ret_count: usize = 0;
    if (!checkBodyInlineable(air, air.getMainBody(), func_index, &arg_count, &ret_count)) return null;
    // A non-noreturn `.block` MUST be targeted by at least one `.br` (from a callee `.ret`/`.ret_safe`),
    // otherwise `Air.Liveness` rejects it as an unterminated block. Skip callees whose body never returns
    // (e.g. `std.process.cleanExit` in Release mode, which has return type `void` but ends in `exit(0)`).
    if (ret_count == 0) return null;

    const ip = &zcu.intern_pool;
    const fn_info = ip.indexToKey(ip.indexToKey(func_index).func.ty).func_type;
    // Require 1-to-1 correspondence between runtime params and `.arg` instructions (skips OPV params).
    if (arg_count != fn_info.param_types.len) return null;

    const gpa = zcu.gpa;
    const arg_types = try gpa.alloc(InternPool.Index, arg_count);
    errdefer gpa.free(arg_types);

    // Record exact `.arg` types in body order.
    var next_arg: usize = 0;
    const tags = air.instructions.items(.tag);
    const datas = air.instructions.items(.data);
    for (air.getMainBody()) |inst| {
        if (tags[@backingInt(inst)] == .arg) {
            if (next_arg >= arg_count) return null;
            arg_types[next_arg] = datas[@backingInt(inst)].arg.ty.toIntern();
            next_arg += 1;
        }
    }
    if (next_arg != arg_count) {
        gpa.free(arg_types);
        return null;
    }

    // Clone `air.instructions` and `air.extra`.
    var cloned_insts: std.MultiArrayList(Air.Inst) = .empty;
    errdefer cloned_insts.deinit(gpa);
    try cloned_insts.ensureTotalCapacity(gpa, air.instructions.len);
    for (0..air.instructions.len) |i| {
        cloned_insts.appendAssumeCapacity(.{
            .tag = tags[i],
            .data = datas[i],
        });
    }

    var cloned_extra: std.ArrayList(u32) = .empty;
    errdefer cloned_extra.deinit(gpa);
    try cloned_extra.appendSlice(gpa, air.extra.items);

    const entry = try gpa.create(CachedAir);
    entry.* = .{
        .air = .{
            .instructions = cloned_insts.slice(),
            .extra = cloned_extra,
        },
        .arg_types = arg_types,
        .ret_ty = fn_info.return_type,
    };
    return entry;
}

/// Runs on the codegen thread before `air.legalize` and `ZestOpt.optimize`.
/// Replaces direct `.call`s to small cached callees with inlined `.block`s.
pub fn inlineSmallCalls(pt: Zcu.PerThread, func_index: InternPool.Index, air: *Air) Allocator.Error!void {
    const zcu = pt.zcu;
    const gpa = zcu.gpa;

    var ctx: InlineCtx = .{
        .zcu = zcu,
        .gpa = gpa,
        .air = air,
        .air_instructions = air.instructions.toMultiArrayList(),
        .remaining_budget = MAX_INLINE_GROWTH,
        .stack = undefined,
    };
    ctx.stack[0] = func_index;
    defer {
        air.instructions = ctx.air_instructions.slice();
    }

    try ctx.inlineBody(air.getMainBody(), 0);
}

const InlineCtx = struct {
    zcu: *Zcu,
    gpa: Allocator,
    air: *Air,
    air_instructions: std.MultiArrayList(Air.Inst),
    remaining_budget: usize,
    stack: [MAX_INLINE_DEPTH + 1]InternPool.Index,

    fn inStack(ctx: *const InlineCtx, depth: usize, func_index: InternPool.Index) bool {
        for (ctx.stack[0 .. depth + 1]) |f| {
            if (f == func_index) return true;
        }
        return false;
    }

    fn inlineBody(ctx: *InlineCtx, body: []const Air.Inst.Index, depth: usize) Allocator.Error!void {
        // Copy body indices because inlining appends to `air.extra` and may reallocate it.
        const body_copy = try ctx.gpa.dupe(Air.Inst.Index, body);
        defer ctx.gpa.free(body_copy);

        const io = ctx.zcu.comp.io;
        const ip = &ctx.zcu.intern_pool;

        for (body_copy) |inst| {
            ctx.air.instructions = ctx.air_instructions.slice();
            const tag = ctx.air.instructions.items(.tag)[@backingInt(inst)];
            switch (tag) {
                .call => {
                    if (depth >= MAX_INLINE_DEPTH) continue;
                    const call = ctx.air.unwrapCall(inst);
                    const callee_func_index = call.callee.toInterned() orelse continue;
                    if (ctx.inStack(depth, callee_func_index)) continue;

                    const cached = ctx.zcu.zest_inline_cache.get(io, callee_func_index) orelse continue;
                    if (cached.air.instructions.len > ctx.remaining_budget) continue;
                    if (call.args.len != cached.arg_types.len) continue;
                    if (ctx.air.typeOfIndex(inst, ip).toIntern() != cached.ret_ty) continue;

                    var types_ok = true;
                    for (call.args, cached.arg_types) |arg_ref, expected_ty| {
                        if (ctx.air.typeOf(arg_ref, ip).toIntern() != expected_ty) {
                            types_ok = false;
                            break;
                        }
                    }
                    if (!types_ok) continue;

                    const args_copy = try ctx.gpa.dupe(Air.Inst.Ref, call.args);
                    defer ctx.gpa.free(args_copy);

                    try ctx.spliceCallee(inst, args_copy, cached);
                    ctx.remaining_budget -= cached.air.instructions.len;

                    // Recurse into the newly inlined `.block` body for nested inlining (A -> B -> C).
                    ctx.air.instructions = ctx.air_instructions.slice();
                    ctx.stack[depth + 1] = callee_func_index;
                    try ctx.inlineBody(ctx.air.unwrapBlock(inst).body, depth + 1);
                },
                .block, .loop => try ctx.inlineBody(ctx.air.unwrapBlock(inst).body, depth),
                .dbg_inline_block => try ctx.inlineBody(ctx.air.unwrapDbgBlock(inst).body, depth),
                .cond_br => {
                    const cb = ctx.air.unwrapCondBr(inst);
                    const else_copy = try ctx.gpa.dupe(Air.Inst.Index, cb.else_body);
                    defer ctx.gpa.free(else_copy);
                    try ctx.inlineBody(cb.then_body, depth);
                    try ctx.inlineBody(else_copy, depth);
                },
                .switch_br, .loop_switch_br => {
                    const sw = ctx.air.unwrapSwitch(inst);
                    var bodies: std.ArrayListUnmanaged([]Air.Inst.Index) = .empty;
                    defer {
                        for (bodies.items) |b| ctx.gpa.free(b);
                        bodies.deinit(ctx.gpa);
                    }
                    var it = sw.iterateCases();
                    while (it.next()) |case| {
                        try bodies.append(ctx.gpa, try ctx.gpa.dupe(Air.Inst.Index, case.body));
                    }
                    const eb = it.elseBody();
                    if (eb.len > 0) {
                        try bodies.append(ctx.gpa, try ctx.gpa.dupe(Air.Inst.Index, eb));
                    }
                    for (bodies.items) |b| {
                        try ctx.inlineBody(b, depth);
                    }
                },
                .@"try", .try_cold => try ctx.inlineBody(ctx.air.unwrapTry(inst).else_body, depth),
                .try_ptr, .try_ptr_cold => try ctx.inlineBody(ctx.air.unwrapTryPtr(inst).else_body, depth),
                else => {},
            }
        }
    }

    fn spliceCallee(
        ctx: *InlineCtx,
        call_inst: Air.Inst.Index,
        call_args: []const Air.Inst.Ref,
        cached: *const CachedAir,
    ) Allocator.Error!void {
        const inst_map = try ctx.gpa.alloc(Air.Inst.Ref, cached.air.instructions.len);
        defer ctx.gpa.free(inst_map);
        @memset(inst_map, .none);

        // Pass 1: Pre-allocate fresh caller instruction indices for every reachable callee inst.
        var next_arg: usize = 0;
        try ctx.allocForCalleeBody(&cached.air, cached.air.getMainBody(), call_args, &next_arg, inst_map);

        // Pass 2: Clone and remap all instructions and control-flow bodies.
        const new_block_payload = try ctx.cloneBodyAsBlock(&cached.air, cached.air.getMainBody(), call_inst, inst_map);

        // Overwrite `call_inst` in-place with `.block`.
        ctx.air_instructions.items(.tag)[@backingInt(call_inst)] = .block;
        ctx.air_instructions.items(.data)[@backingInt(call_inst)] = .{
            .ty_pl = .{
                .ty = Type.fromInterned(cached.ret_ty),
                .payload = new_block_payload,
            },
        };
        ctx.air.instructions = ctx.air_instructions.slice();
    }

    fn allocForCalleeBody(
        ctx: *InlineCtx,
        callee_air: *const Air,
        body: []const Air.Inst.Index,
        call_args: []const Air.Inst.Ref,
        next_arg: *usize,
        inst_map: []Air.Inst.Ref,
    ) Allocator.Error!void {
        const ctags = callee_air.instructions.items(.tag);
        for (body) |cinst| {
            const ci = @backingInt(cinst);
            const ctag = ctags[ci];
            switch (ctag) {
                .arg => {
                    inst_map[ci] = call_args[next_arg.*];
                    next_arg.* += 1;
                },
                .dbg_stmt, .dbg_empty_stmt, .dbg_var_val, .dbg_var_ptr, .dbg_arg_inline => {
                    inst_map[ci] = .none;
                },
                else => {
                    const new_idx: Air.Inst.Index = @fromBackingInt(@as(u32, @intCast(ctx.air_instructions.len)));
                    try ctx.air_instructions.append(ctx.gpa, .{
                        .tag = switch (ctag) {
                            .ret, .ret_safe => .br,
                            .dbg_inline_block => .block,
                            else => ctag,
                        },
                        .data = undefined,
                    });
                    inst_map[ci] = new_idx.toRef();

                    switch (ctag) {
                        .block, .loop => try ctx.allocForCalleeBody(callee_air, callee_air.unwrapBlock(cinst).body, call_args, next_arg, inst_map),
                        .dbg_inline_block => try ctx.allocForCalleeBody(callee_air, callee_air.unwrapDbgBlock(cinst).body, call_args, next_arg, inst_map),
                        .cond_br => {
                            const cb = callee_air.unwrapCondBr(cinst);
                            try ctx.allocForCalleeBody(callee_air, cb.then_body, call_args, next_arg, inst_map);
                            try ctx.allocForCalleeBody(callee_air, cb.else_body, call_args, next_arg, inst_map);
                        },
                        .switch_br, .loop_switch_br => {
                            const sw = callee_air.unwrapSwitch(cinst);
                            var it = sw.iterateCases();
                            while (it.next()) |case| {
                                try ctx.allocForCalleeBody(callee_air, case.body, call_args, next_arg, inst_map);
                            }
                            const eb = it.elseBody();
                            if (eb.len > 0) try ctx.allocForCalleeBody(callee_air, eb, call_args, next_arg, inst_map);
                        },
                        .@"try", .try_cold => try ctx.allocForCalleeBody(callee_air, callee_air.unwrapTry(cinst).else_body, call_args, next_arg, inst_map),
                        .try_ptr, .try_ptr_cold => try ctx.allocForCalleeBody(callee_air, callee_air.unwrapTryPtr(cinst).else_body, call_args, next_arg, inst_map),
                        else => {},
                    }
                },
            }
        }
    }

    fn remapRef(inst_map: []const Air.Inst.Ref, ref: Air.Inst.Ref) Air.Inst.Ref {
        const idx = ref.toIndexAllowNone() orelse return ref;
        const mapped = inst_map[@backingInt(idx)];
        assert(mapped != .none);
        return mapped;
    }

    fn remapIdx(inst_map: []const Air.Inst.Ref, idx: Air.Inst.Index) Air.Inst.Index {
        const mapped = inst_map[@backingInt(idx)];
        return mapped.toIndex().?;
    }

    fn appendBlockExtra(ctx: *InlineCtx, body: []const Air.Inst.Index) Allocator.Error!u32 {
        const start: u32 = @intCast(ctx.air.extra.items.len);
        try ctx.air.extra.ensureUnusedCapacity(ctx.gpa, 1 + body.len);
        ctx.air.extra.appendAssumeCapacity(@intCast(body.len));
        ctx.air.extra.appendSliceAssumeCapacity(@ptrCast(body));
        return start;
    }

    fn cloneBody(
        ctx: *InlineCtx,
        callee_air: *const Air,
        body: []const Air.Inst.Index,
        call_inst: Air.Inst.Index,
        inst_map: []const Air.Inst.Ref,
        out: *std.ArrayListUnmanaged(Air.Inst.Index),
    ) Allocator.Error!void {
        const ctags = callee_air.instructions.items(.tag);
        for (body) |cinst| {
            const ci = @backingInt(cinst);
            const ctag = ctags[ci];
            switch (ctag) {
                .arg, .dbg_stmt, .dbg_empty_stmt, .dbg_var_val, .dbg_var_ptr, .dbg_arg_inline => continue,
                else => {},
            }
            const new_idx = inst_map[ci].toIndex().?;
            const new_data = try ctx.cloneInstData(callee_air, cinst, call_inst, inst_map);
            ctx.air_instructions.items(.data)[@backingInt(new_idx)] = new_data;
            try out.append(ctx.gpa, new_idx);
        }
    }

    fn cloneBodyAsBlock(
        ctx: *InlineCtx,
        callee_air: *const Air,
        body: []const Air.Inst.Index,
        call_inst: Air.Inst.Index,
        inst_map: []const Air.Inst.Ref,
    ) Allocator.Error!u32 {
        var new_body: std.ArrayListUnmanaged(Air.Inst.Index) = .empty;
        defer new_body.deinit(ctx.gpa);
        try ctx.cloneBody(callee_air, body, call_inst, inst_map, &new_body);
        return try ctx.appendBlockExtra(new_body.items);
    }

    fn cloneInstData(
        ctx: *InlineCtx,
        callee_air: *const Air,
        cinst: Air.Inst.Index,
        call_inst: Air.Inst.Index,
        inst_map: []const Air.Inst.Ref,
    ) Allocator.Error!Air.Inst.Data {
        const ip = &ctx.zcu.intern_pool;
        const ctag = callee_air.instructions.items(.tag)[@backingInt(cinst)];
        const cdata = callee_air.instructions.items(.data)[@backingInt(cinst)];

        switch (ctag) {
            .ret, .ret_safe => {
                return .{ .br = .{
                    .block_inst = call_inst,
                    .operand = remapRef(inst_map, cdata.un_op),
                } };
            },

            .br, .switch_dispatch => {
                return .{ .br = .{
                    .block_inst = remapIdx(inst_map, cdata.br.block_inst),
                    .operand = remapRef(inst_map, cdata.br.operand),
                } };
            },

            .repeat => {
                return .{ .repeat = .{
                    .loop_inst = remapIdx(inst_map, cdata.repeat.loop_inst),
                } };
            },

            .block, .loop => {
                const payload = try ctx.cloneBodyAsBlock(callee_air, callee_air.unwrapBlock(cinst).body, call_inst, inst_map);
                return .{ .ty_pl = .{ .ty = cdata.ty_pl.ty, .payload = payload } };
            },

            .dbg_inline_block => {
                const payload = try ctx.cloneBodyAsBlock(callee_air, callee_air.unwrapDbgBlock(cinst).body, call_inst, inst_map);
                return .{ .ty_pl = .{ .ty = cdata.ty_pl.ty, .payload = payload } };
            },

            .@"try", .try_cold => {
                const payload = try ctx.cloneBodyAsBlock(callee_air, callee_air.unwrapTry(cinst).else_body, call_inst, inst_map);
                return .{ .pl_op = .{
                    .operand = remapRef(inst_map, cdata.pl_op.operand),
                    .payload = payload,
                } };
            },

            .try_ptr, .try_ptr_cold => {
                const tr = callee_air.unwrapTryPtr(cinst);
                var new_else: std.ArrayListUnmanaged(Air.Inst.Index) = .empty;
                defer new_else.deinit(ctx.gpa);
                try ctx.cloneBody(callee_air, tr.else_body, call_inst, inst_map, &new_else);

                const start: u32 = @intCast(ctx.air.extra.items.len);
                try ctx.air.extra.ensureUnusedCapacity(ctx.gpa, 2 + new_else.items.len);
                ctx.air.extra.appendAssumeCapacity(@backingInt(remapRef(inst_map, tr.error_union_ptr)));
                ctx.air.extra.appendAssumeCapacity(@intCast(new_else.items.len));
                ctx.air.extra.appendSliceAssumeCapacity(@ptrCast(new_else.items));
                return .{ .ty_pl = .{ .ty = cdata.ty_pl.ty, .payload = start } };
            },

            .cond_br => {
                const header = callee_air.extraData(Air.CondBr, cdata.pl_op.payload);
                const cb = callee_air.unwrapCondBr(cinst);
                var new_then: std.ArrayListUnmanaged(Air.Inst.Index) = .empty;
                defer new_then.deinit(ctx.gpa);
                try ctx.cloneBody(callee_air, cb.then_body, call_inst, inst_map, &new_then);

                var new_else: std.ArrayListUnmanaged(Air.Inst.Index) = .empty;
                defer new_else.deinit(ctx.gpa);
                try ctx.cloneBody(callee_air, cb.else_body, call_inst, inst_map, &new_else);

                const start: u32 = @intCast(ctx.air.extra.items.len);
                try ctx.air.extra.ensureUnusedCapacity(ctx.gpa, 3 + new_then.items.len + new_else.items.len);
                ctx.air.extra.appendAssumeCapacity(@intCast(new_then.items.len));
                ctx.air.extra.appendAssumeCapacity(@intCast(new_else.items.len));
                ctx.air.extra.appendAssumeCapacity(@bitCast(header.data.branch_hints));
                ctx.air.extra.appendSliceAssumeCapacity(@ptrCast(new_then.items));
                ctx.air.extra.appendSliceAssumeCapacity(@ptrCast(new_else.items));
                return .{ .pl_op = .{
                    .operand = remapRef(inst_map, cdata.pl_op.operand),
                    .payload = start,
                } };
            },

            .switch_br, .loop_switch_br => {
                const sw = callee_air.unwrapSwitch(cinst);
                const cases_len = sw.cases_len;
                const hint_bag_count = @divCeil(cases_len + 1, 10);
                const hints = callee_air.extra.items[sw.branch_hints_start..][0..hint_bag_count];

                const BuiltCase = struct {
                    items: []const Air.Inst.Ref,
                    ranges: []const [2]Air.Inst.Ref,
                    body: std.ArrayListUnmanaged(Air.Inst.Index),
                };
                const built_cases = try ctx.gpa.alloc(BuiltCase, cases_len);
                var built_count: usize = 0;
                defer {
                    for (built_cases[0..built_count]) |*bc| bc.body.deinit(ctx.gpa);
                    ctx.gpa.free(built_cases);
                }

                var it = sw.iterateCases();
                while (it.next()) |case| {
                    var nb: std.ArrayListUnmanaged(Air.Inst.Index) = .empty;
                    errdefer nb.deinit(ctx.gpa);
                    try ctx.cloneBody(callee_air, case.body, call_inst, inst_map, &nb);
                    built_cases[built_count] = .{
                        .items = case.items,
                        .ranges = case.ranges,
                        .body = nb,
                    };
                    built_count += 1;
                }

                var new_else: std.ArrayListUnmanaged(Air.Inst.Index) = .empty;
                defer new_else.deinit(ctx.gpa);
                const eb = it.elseBody();
                if (eb.len > 0) {
                    try ctx.cloneBody(callee_air, eb, call_inst, inst_map, &new_else);
                }

                const start: u32 = @intCast(ctx.air.extra.items.len);
                try ctx.air.extra.append(ctx.gpa, cases_len);
                try ctx.air.extra.append(ctx.gpa, @intCast(new_else.items.len));
                try ctx.air.extra.appendSlice(ctx.gpa, hints);
                for (built_cases) |bc| {
                    try ctx.air.extra.append(ctx.gpa, @intCast(bc.items.len));
                    try ctx.air.extra.append(ctx.gpa, @intCast(bc.ranges.len));
                    try ctx.air.extra.append(ctx.gpa, @intCast(bc.body.items.len));
                    for (bc.items) |item| {
                        try ctx.air.extra.append(ctx.gpa, @backingInt(remapRef(inst_map, item)));
                    }
                    for (bc.ranges) |r| {
                        try ctx.air.extra.append(ctx.gpa, @backingInt(remapRef(inst_map, r[0])));
                        try ctx.air.extra.append(ctx.gpa, @backingInt(remapRef(inst_map, r[1])));
                    }
                    try ctx.air.extra.appendSlice(ctx.gpa, @ptrCast(bc.body.items));
                }
                try ctx.air.extra.appendSlice(ctx.gpa, @ptrCast(new_else.items));
                return .{ .pl_op = .{
                    .operand = remapRef(inst_map, cdata.pl_op.operand),
                    .payload = start,
                } };
            },

            .add,
            .add_safe,
            .add_optimized,
            .add_wrap,
            .add_sat,
            .sub,
            .sub_safe,
            .sub_optimized,
            .sub_wrap,
            .sub_sat,
            .mul,
            .mul_safe,
            .mul_optimized,
            .mul_wrap,
            .mul_sat,
            .div_float,
            .div_float_optimized,
            .div_trunc,
            .div_trunc_optimized,
            .div_floor,
            .div_floor_optimized,
            .div_exact,
            .div_exact_optimized,
            .div_ceil,
            .div_ceil_optimized,
            .rem,
            .rem_optimized,
            .mod,
            .mod_optimized,
            .bit_and,
            .bit_or,
            .xor,
            .cmp_lt,
            .cmp_lt_optimized,
            .cmp_lte,
            .cmp_lte_optimized,
            .cmp_eq,
            .cmp_eq_optimized,
            .cmp_gte,
            .cmp_gte_optimized,
            .cmp_gt,
            .cmp_gt_optimized,
            .cmp_neq,
            .cmp_neq_optimized,
            .store,
            .store_safe,
            .array_elem_val,
            .slice_elem_val,
            .ptr_elem_val,
            .shl,
            .shl_exact,
            .shl_sat,
            .shr,
            .shr_exact,
            .atomic_store_unordered,
            .atomic_store_monotonic,
            .atomic_store_release,
            .atomic_store_seq_cst,
            .set_union_tag,
            .min,
            .max,
            .memset,
            .memset_safe,
            .memcpy,
            .memmove,
            .legalize_vec_elem_val,
            => {
                return .{ .bin_op = .{
                    .lhs = remapRef(inst_map, cdata.bin_op.lhs),
                    .rhs = remapRef(inst_map, cdata.bin_op.rhs),
                } };
            },

            .not,
            .bit_cast,
            .bit_cast_safe,
            .ptr_cast,
            .ptr_from_int,
            .int_from_ptr,
            .error_cast,
            .error_from_int,
            .int_from_error,
            .union_from_enum,
            .load,
            .fpext,
            .fptrunc,
            .int_cast,
            .int_cast_safe,
            .trunc,
            .optional_payload,
            .optional_payload_ptr,
            .optional_payload_ptr_set,
            .errunion_payload_ptr_set,
            .wrap_optional,
            .unwrap_errunion_payload,
            .unwrap_errunion_err,
            .unwrap_errunion_payload_ptr,
            .unwrap_errunion_err_ptr,
            .wrap_errunion_payload,
            .wrap_errunion_err,
            .slice_ptr,
            .slice_len,
            .ptr_slice_len_ptr,
            .ptr_slice_ptr_ptr,
            .struct_field_ptr_index_0,
            .struct_field_ptr_index_1,
            .struct_field_ptr_index_2,
            .struct_field_ptr_index_3,
            .array_to_slice,
            .array_to_vector,
            .int_from_float,
            .int_from_float_optimized,
            .int_from_float_safe,
            .int_from_float_optimized_safe,
            .float_from_int,
            .get_union_tag,
            .clz,
            .ctz,
            .popcount,
            .byte_swap,
            .bit_reverse,
            .splat,
            .error_set_has_value,
            .addrspace_cast,
            .abs,
            => {
                return .{ .ty_op = .{
                    .ty = cdata.ty_op.ty,
                    .operand = remapRef(inst_map, cdata.ty_op.operand),
                } };
            },

            .is_null,
            .is_non_null,
            .is_null_ptr,
            .is_non_null_ptr,
            .is_err,
            .is_non_err,
            .is_err_ptr,
            .is_non_err_ptr,
            .is_named_enum_value,
            .tag_name,
            .error_name,
            .sqrt,
            .sin,
            .cos,
            .tan,
            .exp,
            .exp2,
            .log,
            .log2,
            .log10,
            .floor,
            .ceil,
            .round,
            .trunc_float,
            .neg,
            .neg_optimized,
            .cmp_lte_errors_len,
            => {
                return .{ .un_op = remapRef(inst_map, cdata.un_op) };
            },

            .alloc,
            .breakpoint,
            .wasm_memory_size,
            .runtime_nav_ptr,
            .work_item_id,
            .work_group_size,
            .work_group_id,
            .trap,
            .unreach,
            => return cdata,

            .add_with_overflow,
            .sub_with_overflow,
            .mul_with_overflow,
            .shl_with_overflow,
            .ptr_add,
            .ptr_sub,
            .ptr_elem_ptr,
            .slice_elem_ptr,
            .slice,
            => {
                const bin = callee_air.extraData(Air.Bin, cdata.ty_pl.payload).data;
                const start: u32 = @intCast(ctx.air.extra.items.len);
                try ctx.air.extra.ensureUnusedCapacity(ctx.gpa, 2);
                ctx.air.extra.appendAssumeCapacity(@backingInt(remapRef(inst_map, bin.lhs)));
                ctx.air.extra.appendAssumeCapacity(@backingInt(remapRef(inst_map, bin.rhs)));
                return .{ .ty_pl = .{ .ty = cdata.ty_pl.ty, .payload = start } };
            },

            .select, .mul_add, .legalize_vec_store_elem => {
                const bin = callee_air.extraData(Air.Bin, cdata.pl_op.payload).data;
                const start: u32 = @intCast(ctx.air.extra.items.len);
                try ctx.air.extra.ensureUnusedCapacity(ctx.gpa, 2);
                ctx.air.extra.appendAssumeCapacity(@backingInt(remapRef(inst_map, bin.lhs)));
                ctx.air.extra.appendAssumeCapacity(@backingInt(remapRef(inst_map, bin.rhs)));
                return .{ .pl_op = .{
                    .operand = remapRef(inst_map, cdata.pl_op.operand),
                    .payload = start,
                } };
            },

            .call, .call_never_tail, .call_never_inline => {
                const call = callee_air.unwrapCall(cinst);
                const start: u32 = @intCast(ctx.air.extra.items.len);
                try ctx.air.extra.ensureUnusedCapacity(ctx.gpa, 1 + call.args.len);
                ctx.air.extra.appendAssumeCapacity(@intCast(call.args.len));
                for (call.args) |arg_ref| {
                    ctx.air.extra.appendAssumeCapacity(@backingInt(remapRef(inst_map, arg_ref)));
                }
                return .{ .pl_op = .{
                    .operand = remapRef(inst_map, cdata.pl_op.operand),
                    .payload = start,
                } };
            },

            .cmp_vector, .cmp_vector_optimized => {
                const old_p = cdata.ty_pl.payload;
                const lhs: Air.Inst.Ref = @fromBackingInt(callee_air.extra.items[old_p]);
                const rhs: Air.Inst.Ref = @fromBackingInt(callee_air.extra.items[old_p + 1]);
                const op_raw: u32 = callee_air.extra.items[old_p + 2];
                const start: u32 = @intCast(ctx.air.extra.items.len);
                try ctx.air.extra.ensureUnusedCapacity(ctx.gpa, 3);
                ctx.air.extra.appendAssumeCapacity(@backingInt(remapRef(inst_map, lhs)));
                ctx.air.extra.appendAssumeCapacity(@backingInt(remapRef(inst_map, rhs)));
                ctx.air.extra.appendAssumeCapacity(op_raw);
                return .{ .ty_pl = .{ .ty = cdata.ty_pl.ty, .payload = start } };
            },

            .aggregate_init => {
                const len = @as(usize, @intCast(cdata.ty_pl.ty.arrayLenIp(ip)));
                const elems: []const Air.Inst.Ref = @ptrCast(callee_air.extra.items[cdata.ty_pl.payload..][0..len]);
                const start: u32 = @intCast(ctx.air.extra.items.len);
                try ctx.air.extra.ensureUnusedCapacity(ctx.gpa, len);
                for (elems) |e| {
                    ctx.air.extra.appendAssumeCapacity(@backingInt(remapRef(inst_map, e)));
                }
                return .{ .ty_pl = .{ .ty = cdata.ty_pl.ty, .payload = start } };
            },

            .union_init => {
                const old_p = cdata.ty_pl.payload;
                const field_index = callee_air.extra.items[old_p];
                const init_ref: Air.Inst.Ref = @fromBackingInt(callee_air.extra.items[old_p + 1]);
                const start: u32 = @intCast(ctx.air.extra.items.len);
                try ctx.air.extra.ensureUnusedCapacity(ctx.gpa, 2);
                ctx.air.extra.appendAssumeCapacity(field_index);
                ctx.air.extra.appendAssumeCapacity(@backingInt(remapRef(inst_map, init_ref)));
                return .{ .ty_pl = .{ .ty = cdata.ty_pl.ty, .payload = start } };
            },

            .struct_field_ptr, .agg_field_val, .spirv_runtime_array_len, .field_parent_ptr => {
                const old_p = cdata.ty_pl.payload;
                const op_ref: Air.Inst.Ref = @fromBackingInt(callee_air.extra.items[old_p]);
                const field_index = callee_air.extra.items[old_p + 1];
                const start: u32 = @intCast(ctx.air.extra.items.len);
                try ctx.air.extra.ensureUnusedCapacity(ctx.gpa, 2);
                ctx.air.extra.appendAssumeCapacity(@backingInt(remapRef(inst_map, op_ref)));
                ctx.air.extra.appendAssumeCapacity(field_index);
                return .{ .ty_pl = .{ .ty = cdata.ty_pl.ty, .payload = start } };
            },

            .reduce, .reduce_optimized => {
                return .{ .reduce = .{
                    .operand = remapRef(inst_map, cdata.reduce.operand),
                    .operation = cdata.reduce.operation,
                } };
            },

            .prefetch => {
                var pf = cdata.prefetch;
                pf.ptr = remapRef(inst_map, pf.ptr);
                return .{ .prefetch = pf };
            },

            .atomic_load => {
                var al = cdata.atomic_load;
                al.ptr = remapRef(inst_map, al.ptr);
                return .{ .atomic_load = al };
            },

            .wasm_memory_grow => {
                return .{ .pl_op = .{
                    .operand = remapRef(inst_map, cdata.pl_op.operand),
                    .payload = cdata.pl_op.payload,
                } };
            },

            else => unreachable, // Excluded by `isTagCloneableForInline` or skipped above.
        }
    }
};
