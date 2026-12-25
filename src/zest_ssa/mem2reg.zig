//! Target-independent byte-slice SROA + Braun et al. SSA construction (`mem2reg`).
//!
//! Promotes non-escaped `StackSlot`s (both scalar locals and multi-field
//! struct/slice/small-array slots accessed at constant non-overlapping byte
//! offsets with consistent scalar types) into pure SSA values and block
//! parameters, completely eliminating local stack traffic.
//!
//! Zero target-arch coupling: operates purely on `ir.Func` and `cfg.Cfg`.

const std = @import("std");
const assert = std.debug.assert;
const Allocator = std.mem.Allocator;

const ir = @import("ir.zig");
const cfg_mod = @import("cfg.zig");

const Func = ir.Func;
const Inst = ir.Inst;
const InstId = ir.InstId;
const BlockId = ir.BlockId;
const SlotId = ir.SlotId;
const ScalarType = ir.ScalarType;
const ExtraRange = ir.ExtraRange;
const Cfg = cfg_mod.Cfg;

pub const Stats = struct {
    slots_promoted: u32 = 0,
    vars_created: u32 = 0,
    loads_eliminated: u32 = 0,
    stores_eliminated: u32 = 0,
    block_params_added: u32 = 0,
};

const PtrOrigin = struct {
    slot: SlotId = .none,
    off: u64 = 0,
};

const AccessRec = struct {
    slot: SlotId,
    off: u32,
    size: u32,
    ty: ScalarType,
    inst: InstId,
    is_store: bool,
};

const VarId = enum(u32) {
    none = std.math.maxInt(u32),
    _,

    inline fn fromIndex(i: u32) VarId {
        assert(i != std.math.maxInt(u32));
        return @fromBackingInt(@intCast(i));
    }

    inline fn index(self: VarId) u32 {
        assert(self != .none);
        return @backingInt(self);
    }
};

const VarInfo = struct {
    slot: SlotId,
    off: u32,
    size: u32,
    ty: ScalarType,
};

const PhiId = enum(u32) {
    none = std.math.maxInt(u32),
    _,

    inline fn fromIndex(i: u32) PhiId {
        assert(i != std.math.maxInt(u32));
        return @fromBackingInt(@intCast(i));
    }

    inline fn index(self: PhiId) u32 {
        assert(self != .none);
        return @backingInt(self);
    }
};

const SsaVal = union(enum) {
    none,
    inst: InstId,
    phi: PhiId,
    undef_var: VarId,

    fn eql(a: SsaVal, b: SsaVal) bool {
        return switch (a) {
            .none => b == .none,
            .inst => |ia| b == .inst and b.inst == ia,
            .phi => |pa| b == .phi and b.phi == pa,
            .undef_var => |va| b == .undef_var and b.undef_var == va,
        };
    }
};

const PhiNode = struct {
    var_id: VarId,
    bb: BlockId,
    ty: ScalarType,
    /// Arguments corresponding 1:1 with `cfg.preds(bb)`.
    args_start: u32,
    args_len: u32,
    /// Forwarded replacement if eliminated as trivial; `.none` if kept.
    fwd: SsaVal = .none,
    /// Materialized `BlockParam` `InstId` (set for kept phis in Phase C).
    param_inst: InstId = .none,
};

const UpwardLoad = struct {
    inst: InstId,
    var_id: VarId,
    bb: BlockId,
};

/// Runs byte-slice SROA + Braun SSA construction on `func` to a bounded fixpoint.
/// Iterating handles nested pointer-to-slot locals (e.g. inlined `self: *T` args)
/// whose promotion exposes previously-escaped pointee slots for promotion.
/// Preserves CFG block IDs and leaves `func` verifier-clean.
pub fn run(gpa: Allocator, func: *Func, cfg: *const Cfg) Allocator.Error!Stats {
    var total: Stats = .{};
    var round: usize = 0;
    while (round < 4) : (round += 1) {
        const s = try runOnce(gpa, func, cfg);
        total.slots_promoted += s.slots_promoted;
        total.vars_created += s.vars_created;
        total.loads_eliminated += s.loads_eliminated;
        total.stores_eliminated += s.stores_eliminated;
        total.block_params_added += s.block_params_added;
        // Only promoting a slot with actual loads/stores (`vars_created > 0`) can
        // un-escape a pointee slot for a subsequent fixpoint round.
        if (s.vars_created == 0) break;
    }
    return total;
}

fn runOnce(gpa: Allocator, func: *Func, cfg: *const Cfg) Allocator.Error!Stats {
    var stats: Stats = .{};
    const num_slots = func.slots.items.len;
    const num_blocks = func.blocks.items.len;
    const orig_num_insts = func.insts.items.len;
    if (num_slots == 0 or num_blocks == 0 or orig_num_insts == 0) return stats;

    // ------------------------------------------------------------------------
    // Phase A: Pointer-origin tracking, escape analysis & byte-slice SROA
    // ------------------------------------------------------------------------
    const origins = try gpa.alloc(PtrOrigin, orig_num_insts);
    defer gpa.free(origins);
    @memset(origins, .{});

    const escaped = try gpa.alloc(bool, num_slots);
    defer gpa.free(escaped);
    for (func.slots.items, 0..) |slot, si| {
        escaped[si] = slot.escaped or slot.is_arg_area or slot.size == 0;
    }

    // Track exact `(slot, byte_offset)` for `stack_addr` and const-offset `ptr_add` in RPO.
    for (cfg.rpo) |bid| {
        const blk = func.blockConst(bid);
        for (blk.insts.items) |iid| {
            const inst = func.instConst(iid);
            switch (inst.op) {
                .stack_addr => {
                    const s = inst.data.slot_off.slot;
                    origins[iid.index()] = .{ .slot = s, .off = inst.data.slot_off.off };
                },
                .ptr_add => {
                    const base_orig = origins[inst.data.bin.a.index()];
                    if (base_orig.slot == .none) continue;
                    const idx_inst = func.instConst(inst.data.bin.b);
                    if (idx_inst.op != .iconst) {
                        escaped[base_orig.slot.index()] = true;
                        continue;
                    }
                    const signed_off: i64 = if (func.target.ptr_bits == 32)
                        @as(i32, @bitCast(@as(u32, @truncate(idx_inst.data.imm64))))
                    else
                        @bitCast(idx_inst.data.imm64);
                    const new_off: i128 = @as(i128, base_orig.off) + @as(i128, signed_off);
                    if (new_off < 0 or new_off > std.math.maxInt(u32)) {
                        escaped[base_orig.slot.index()] = true;
                    } else {
                        origins[iid.index()] = .{ .slot = base_orig.slot, .off = @intCast(new_off) };
                    }
                },
                else => {},
            }
        }
    }

    // Inspect EVERY operand of EVERY reachable instruction for escapes and collect
    // candidate loads/stores.
    var accesses: std.ArrayListUnmanaged(AccessRec) = .empty;
    defer accesses.deinit(gpa);

    for (cfg.rpo) |bid| {
        const blk = func.blockConst(bid);
        for (blk.insts.items) |iid| {
            const inst = func.instConst(iid);
            switch (inst.op) {
                .ptr_add => {
                    // Safe only when `a` was already tracked into `origins[iid]` and `b` is not a slot ptr.
                    const a_orig = origins[inst.data.bin.a.index()];
                    if (a_orig.slot != .none and origins[iid.index()].slot == .none) {
                        escaped[a_orig.slot.index()] = true;
                    }
                    const b_orig = origins[inst.data.bin.b.index()];
                    if (b_orig.slot != .none) escaped[b_orig.slot.index()] = true;
                },
                .load => {
                    const p_orig = origins[inst.data.load.ptr.index()];
                    if (p_orig.slot == .none) continue;
                    const si = p_orig.slot.index();
                    if (escaped[si]) continue;
                    if (inst.data.load.flags.is_volatile or inst.data.load.flags.is_atomic) {
                        escaped[si] = true;
                        continue;
                    }
                    const slot_sz = func.slots.items[si].size;
                    const acc_off: i128 = @as(i128, p_orig.off) + @as(i128, inst.data.load.off);
                    const acc_sz = inst.ty.byteSize(func.target);
                    if (acc_sz == 0 or acc_off < 0 or acc_off + acc_sz > slot_sz) {
                        escaped[si] = true;
                        continue;
                    }
                    try accesses.append(gpa, .{
                        .slot = p_orig.slot,
                        .off = @intCast(acc_off),
                        .size = acc_sz,
                        .ty = inst.ty,
                        .inst = iid,
                        .is_store = false,
                    });
                },
                .store => {
                    // Storing the address of a slot as the VALUE escapes that slot!
                    const v_orig = origins[inst.data.store.val.index()];
                    if (v_orig.slot != .none) {
                        escaped[v_orig.slot.index()] = true;
                    }
                    const p_orig = origins[inst.data.store.ptr.index()];
                    if (p_orig.slot == .none) continue;
                    const si = p_orig.slot.index();
                    if (escaped[si]) continue;
                    if (inst.data.store.flags.is_volatile or inst.data.store.flags.is_atomic) {
                        escaped[si] = true;
                        continue;
                    }
                    const val_ty = func.instConst(inst.data.store.val).ty;
                    const slot_sz = func.slots.items[si].size;
                    const acc_off: i128 = @as(i128, p_orig.off) + @as(i128, inst.data.store.off);
                    const acc_sz = val_ty.byteSize(func.target);
                    if (acc_sz == 0 or acc_off < 0 or acc_off + acc_sz > slot_sz) {
                        escaped[si] = true;
                        continue;
                    }
                    try accesses.append(gpa, .{
                        .slot = p_orig.slot,
                        .off = @intCast(acc_off),
                        .size = acc_sz,
                        .ty = val_ty,
                        .inst = iid,
                        .is_store = true,
                    });
                },
                else => {
                    // Any other instruction reading a stack-slot pointer escapes that slot.
                    const Escaper = struct {
                        orig: []const PtrOrigin,
                        esc: []bool,
                        fn visit(c: *@This(), ref: InstId) error{}!void {
                            const o = c.orig[ref.index()];
                            if (o.slot != .none) c.esc[o.slot.index()] = true;
                        }
                    };
                    var esc_ctx: Escaper = .{ .orig = origins, .esc = escaped };
                    func.forEachOperand(inst, &esc_ctx, error{}, Escaper.visit) catch unreachable;
                },
            }
        }
    }

    // Sort candidate accesses by `(slot, off, size)` to partition each non-escaped slot
    // into disjoint, uniformly-typed scalar SSA variables (`VarId`).
    std.mem.sort(AccessRec, accesses.items, {}, struct {
        fn lessThan(_: void, a: AccessRec, b: AccessRec) bool {
            if (a.slot != b.slot) return a.slot.index() < b.slot.index();
            if (a.off != b.off) return a.off < b.off;
            if (a.size != b.size) return a.size < b.size;
            return a.inst.index() < b.inst.index();
        }
    }.lessThan);

    var vars: std.ArrayListUnmanaged(VarInfo) = .empty;
    defer vars.deinit(gpa);

    // Map each promoted load/store InstId -> VarId.
    const inst_var = try gpa.alloc(VarId, orig_num_insts);
    defer gpa.free(inst_var);
    @memset(inst_var, .none);

    const slot_promoted = try gpa.alloc(bool, num_slots);
    defer gpa.free(slot_promoted);
    @memset(slot_promoted, false);

    {
        var i: usize = 0;
        while (i < accesses.items.len) {
            const slot = accesses.items[i].slot;
            const si = slot.index();
            var j = i;
            while (j < accesses.items.len and accesses.items[j].slot == slot) : (j += 1) {}
            const group = accesses.items[i..j];
            i = j;

            if (escaped[si]) continue;

            // Validate disjointness and uniform ScalarType per `(off, size)` slice.
            var ok = true;
            var prev_end: u32 = 0;
            var k: usize = 0;
            while (k < group.len) {
                const off = group[k].off;
                const sz = group[k].size;
                const ty = group[k].ty;
                if (off < prev_end) {
                    ok = false;
                    break;
                }
                var m = k + 1;
                while (m < group.len and group[m].off == off) : (m += 1) {
                    if (group[m].size != sz or group[m].ty != ty) {
                        ok = false;
                        break;
                    }
                }
                if (!ok) break;
                prev_end = off + sz;
                k = m;
            }
            if (!ok) {
                escaped[si] = true;
                continue;
            }

            // Assign a VarId to every disjoint byte slice of this slot.
            slot_promoted[si] = true;
            stats.slots_promoted += 1;
            k = 0;
            while (k < group.len) {
                const off = group[k].off;
                const sz = group[k].size;
                const ty = group[k].ty;
                const vid = VarId.fromIndex(@intCast(vars.items.len));
                try vars.append(gpa, .{ .slot = slot, .off = off, .size = sz, .ty = ty });
                while (k < group.len and group[k].off == off) : (k += 1) {
                    inst_var[group[k].inst.index()] = vid;
                }
            }
        }
    }

    // Track completely unused non-escaped slots separately so we only count them in
    // `stats.slots_promoted` if `cleanupDeadSlotAddrs` actually reclaims their frame bytes
    // (avoids inflating stats when a dead unreachable block still holds a `stack_addr`).
    const unused_candidate = try gpa.alloc(bool, num_slots);
    defer gpa.free(unused_candidate);
    @memset(unused_candidate, false);
    for (0..num_slots) |si| {
        if (!escaped[si] and !slot_promoted[si]) {
            slot_promoted[si] = true;
            unused_candidate[si] = true;
        }
    }

    const num_vars = vars.items.len;
    stats.vars_created = @intCast(num_vars);

    // Guard dense `num_vars * num_blocks` table against overflow or pathological memory blowup.
    const max_dense_cells: usize = 4 * 1024 * 1024;
    const dense_cells = std.math.mul(usize, num_vars, num_blocks) catch return .{};
    if (dense_cells > max_dense_cells) return .{};

    // ------------------------------------------------------------------------
    // Phase B: Two-pass Braun SSA Construction
    // ------------------------------------------------------------------------
    // Track eliminated loads/stores and the SSA value replacing each promoted load.
    const removed_inst = try gpa.alloc(bool, orig_num_insts);
    defer gpa.free(removed_inst);
    @memset(removed_inst, false);

    // For every promoted load, its resolved `SsaVal` (local forward or upward-exposed).
    const load_val = try gpa.alloc(SsaVal, orig_num_insts);
    defer gpa.free(load_val);
    @memset(load_val, .none);

    // Mark which promoted loads are upward-exposed (so lazy resolution in Pass 2 can chase them).
    const upward_load_var = try gpa.alloc(VarId, orig_num_insts);
    defer gpa.free(upward_load_var);
    @memset(upward_load_var, .none);

    var upward_loads: std.ArrayListUnmanaged(UpwardLoad) = .empty;
    defer upward_loads.deinit(gpa);

    // `exit_def[var * num_blocks + bb]`: last value stored to `var` in `bb` (`.none` if no store).
    const exit_def = try gpa.alloc(SsaVal, dense_cells);
    defer gpa.free(exit_def);
    @memset(exit_def, .none);

    // `entry_def[var * num_blocks + bb]`: cached SSA value of `var` at entry of `bb`.
    const entry_def = try gpa.alloc(SsaVal, dense_cells);
    defer gpa.free(entry_def);
    @memset(entry_def, .none);

    const local_cur = try gpa.alloc(SsaVal, num_vars);
    defer gpa.free(local_cur);

    // Pass B1: Per-block local store-to-load forwarding & `exit_def` recording.
    for (cfg.rpo) |bid| {
        const bi = bid.index();
        const blk = func.blockConst(bid);
        @memset(local_cur, .none);

        for (blk.insts.items) |iid| {
            const vid = inst_var[iid.index()];
            if (vid == .none) continue;
            const inst = func.instConst(iid);
            if (inst.op == .store) {
                const raw_val = inst.data.store.val;
                // If storing a value that was locally forwarded, capture the forwarded value.
                const stored: SsaVal = if (load_val[raw_val.index()] != .none)
                    load_val[raw_val.index()]
                else
                    .{ .inst = raw_val };
                local_cur[vid.index()] = stored;
                removed_inst[iid.index()] = true;
                stats.stores_eliminated += 1;
            } else {
                assert(inst.op == .load);
                if (local_cur[vid.index()] != .none) {
                    load_val[iid.index()] = local_cur[vid.index()];
                } else {
                    upward_load_var[iid.index()] = vid;
                    try upward_loads.append(gpa, .{ .inst = iid, .var_id = vid, .bb = bid });
                }
                removed_inst[iid.index()] = true;
                stats.loads_eliminated += 1;
            }
        }

        for (0..num_vars) |vi| {
            exit_def[vi * num_blocks + bi] = local_cur[vi];
        }
    }

    // Pass B2: Braun recursive phi construction (all `exit_def`s are now populated!).
    var phis: std.ArrayListUnmanaged(PhiNode) = .empty;
    defer phis.deinit(gpa);
    var phi_args: std.ArrayListUnmanaged(SsaVal) = .empty;
    defer phi_args.deinit(gpa);

    var braun: BraunCtx = .{
        .gpa = gpa,
        .func = func,
        .cfg = cfg,
        .vars = vars.items,
        .num_blocks = num_blocks,
        .exit_def = exit_def,
        .entry_def = entry_def,
        .load_val = load_val,
        .upward_load_var = upward_load_var,
        .phis = &phis,
        .phi_args = &phi_args,
    };

    for (upward_loads.items) |ul| {
        const resolved = try braun.readAtBlockEntry(ul.var_id, ul.bb);
        load_val[ul.inst.index()] = resolved;
    }

    // Pass B3: Fixpoint trivial-phi elimination (Braun Algorithm 4).
    if (phis.items.len > 0) {
        var changed = true;
        while (changed) {
            changed = false;
            for (phis.items, 0..) |*phi, pi| {
                if (phi.fwd != .none) continue;
                const self_val: SsaVal = .{ .phi = PhiId.fromIndex(@intCast(pi)) };
                var unique: SsaVal = .none;
                var trivial = true;
                const args = phi_args.items[phi.args_start .. phi.args_start + phi.args_len];
                for (args) |raw_arg| {
                    const arg = canonicalSsaVal(phis.items, load_val, raw_arg);
                    if (arg.eql(self_val)) continue;
                    if (unique == .none) {
                        unique = arg;
                    } else if (!unique.eql(arg)) {
                        trivial = false;
                        break;
                    }
                }
                if (trivial) {
                    phi.fwd = if (unique != .none) unique else .{ .undef_var = phi.var_id };
                    changed = true;
                }
            }
        }
    }

    // ------------------------------------------------------------------------
    // Phase C: Materialize kept phis, rewrite operands, and remove dead insts
    // ------------------------------------------------------------------------
    // Track which blocks gained new block params (and which kept PhiIds belong to each block).
    const block_new_phi_counts = try gpa.alloc(u32, num_blocks);
    defer gpa.free(block_new_phi_counts);
    @memset(block_new_phi_counts, 0);

    for (phis.items) |*phi| {
        if (phi.fwd != .none) continue;
        phi.param_inst = try func.addBlockParam(gpa, phi.bb, phi.ty);
        block_new_phi_counts[phi.bb.index()] += 1;
        stats.block_params_added += 1;
    }

    // Group kept PhiIds per block in the exact order their BlockParams were appended!
    const block_phi_offsets = try gpa.alloc(u32, num_blocks + 1);
    defer gpa.free(block_phi_offsets);
    var total_kept_phis: u32 = 0;
    for (0..num_blocks) |bi| {
        block_phi_offsets[bi] = total_kept_phis;
        total_kept_phis += block_new_phi_counts[bi];
    }
    block_phi_offsets[num_blocks] = total_kept_phis;

    const block_kept_phis = try gpa.alloc(PhiId, total_kept_phis);
    defer gpa.free(block_kept_phis);
    {
        const fill = try gpa.alloc(u32, num_blocks);
        defer gpa.free(fill);
        @memcpy(fill, block_phi_offsets[0..num_blocks]);
        for (phis.items, 0..) |phi, pi| {
            if (phi.fwd != .none) continue;
            const bi = phi.bb.index();
            block_kept_phis[fill[bi]] = PhiId.fromIndex(@intCast(pi));
            fill[bi] += 1;
        }
    }

    // Lazily materialize entry `undef` instructions at the start of `bb0` only for vars that need one.
    const var_undef_inst = try gpa.alloc(InstId, num_vars);
    defer gpa.free(var_undef_inst);
    @memset(var_undef_inst, .none);

    var entry_undefs: std.ArrayListUnmanaged(InstId) = .empty;
    defer entry_undefs.deinit(gpa);

    // Resolve every promoted load `InstId` -> final concrete `InstId`.
    const inst_replace = try gpa.alloc(InstId, orig_num_insts);
    defer gpa.free(inst_replace);
    @memset(inst_replace, .none);

    for (0..orig_num_insts) |ii| {
        if (load_val[ii] != .none) {
            const final_val = canonicalSsaVal(phis.items, load_val, load_val[ii]);
            inst_replace[ii] = try materializeSsaVal(gpa, func, vars.items, phis.items, var_undef_inst, &entry_undefs, final_val);
        }
    }

    // Append new edge arguments to EVERY block's terminator (including unreachable blocks so
    // `verify.verify` never sees a BlockArgCountMismatch on an unreachable edge!).
    if (total_kept_phis > 0) {
        var extra_args: std.ArrayListUnmanaged(InstId) = .empty;
        defer extra_args.deinit(gpa);

        for (0..num_blocks) |bi| {
            const blk = func.blockConst(BlockId.fromIndex(@intCast(bi)));
            if (blk.insts.items.len == 0) continue;
            const term_id = blk.insts.items[blk.insts.items.len - 1];
            const term = func.instConst(term_id);
            const pred_reachable = cfg.isReachable(BlockId.fromIndex(@intCast(bi)));

            switch (term.op) {
                .jmp => {
                    const target = term.data.jmp.target;
                    const kept = block_kept_phis[block_phi_offsets[target.index()]..block_phi_offsets[target.index() + 1]];
                    if (kept.len == 0) continue;
                    try buildNewEdgeArgs(
                        gpa,
                        func,
                        cfg,
                        vars.items,
                        phis.items,
                        phi_args.items,
                        load_val,
                        var_undef_inst,
                        &entry_undefs,
                        BlockId.fromIndex(@intCast(bi)),
                        pred_reachable,
                        target,
                        term.data.jmp.args,
                        kept,
                        &extra_args,
                    );
                    const new_range = try func.addInstList(gpa, extra_args.items);
                    func.instPtr(term_id).data.jmp.args = new_range;
                },
                .br_if => {
                    const payload = term.data.br_if.payload;
                    const br = func.getBrIf(payload);
                    const kept_t = block_kept_phis[block_phi_offsets[br.then_bb.index()]..block_phi_offsets[br.then_bb.index() + 1]];
                    if (kept_t.len > 0) {
                        try buildNewEdgeArgs(
                            gpa,
                            func,
                            cfg,
                            vars.items,
                            phis.items,
                            phi_args.items,
                            load_val,
                            var_undef_inst,
                            &entry_undefs,
                            BlockId.fromIndex(@intCast(bi)),
                            pred_reachable,
                            br.then_bb,
                            br.then_args,
                            kept_t,
                            &extra_args,
                        );
                        const new_range = try func.addInstList(gpa, extra_args.items);
                        func.extra.items[payload + 1] = new_range.start;
                        func.extra.items[payload + 2] = new_range.len;
                    }
                    const kept_e = block_kept_phis[block_phi_offsets[br.else_bb.index()]..block_phi_offsets[br.else_bb.index() + 1]];
                    if (kept_e.len > 0) {
                        try buildNewEdgeArgs(
                            gpa,
                            func,
                            cfg,
                            vars.items,
                            phis.items,
                            phi_args.items,
                            load_val,
                            var_undef_inst,
                            &entry_undefs,
                            BlockId.fromIndex(@intCast(bi)),
                            pred_reachable,
                            br.else_bb,
                            br.else_args,
                            kept_e,
                            &extra_args,
                        );
                        const new_range = try func.addInstList(gpa, extra_args.items);
                        func.extra.items[payload + 4] = new_range.start;
                        func.extra.items[payload + 5] = new_range.len;
                    }
                },
                .br_table => {
                    const payload = term.data.br_table.payload;
                    const view = func.getBrTable(payload);
                    const kept_d = block_kept_phis[block_phi_offsets[view.default_bb.index()]..block_phi_offsets[view.default_bb.index() + 1]];
                    if (kept_d.len > 0) {
                        try buildNewEdgeArgs(
                            gpa,
                            func,
                            cfg,
                            vars.items,
                            phis.items,
                            phi_args.items,
                            load_val,
                            var_undef_inst,
                            &entry_undefs,
                            BlockId.fromIndex(@intCast(bi)),
                            pred_reachable,
                            view.default_bb,
                            view.default_args,
                            kept_d,
                            &extra_args,
                        );
                        const new_range = try func.addInstList(gpa, extra_args.items);
                        func.extra.items[payload + 1] = new_range.start;
                        func.extra.items[payload + 2] = new_range.len;
                    }
                    for (0..view.case_count) |ci| {
                        const c = view.caseAt(func, @intCast(ci));
                        const kept_c = block_kept_phis[block_phi_offsets[c.target.index()]..block_phi_offsets[c.target.index() + 1]];
                        if (kept_c.len == 0) continue;
                        try buildNewEdgeArgs(
                            gpa,
                            func,
                            cfg,
                            vars.items,
                            phis.items,
                            phi_args.items,
                            load_val,
                            var_undef_inst,
                            &entry_undefs,
                            BlockId.fromIndex(@intCast(bi)),
                            pred_reachable,
                            c.target,
                            c.args,
                            kept_c,
                            &extra_args,
                        );
                        const new_range = try func.addInstList(gpa, extra_args.items);
                        const off = view.cases_base + @as(u32, @intCast(ci)) * 7;
                        func.extra.items[off + 5] = new_range.start;
                        func.extra.items[off + 6] = new_range.len;
                    }
                },
                else => {},
            }
        }
    }

    // Prepend any materialized entry `undef` instructions at the start of `bb0.insts`.
    if (entry_undefs.items.len > 0) {
        const bb0 = func.blockPtr(BlockId.fromIndex(0));
        try bb0.insts.insertSlice(gpa, 0, entry_undefs.items);
    }

    // Rewrite ALL operands across ALL blocks (reachable + unreachable) so no instruction
    // references an eliminated `load`.
    for (func.blocks.items) |*blk| {
        for (blk.insts.items) |iid| {
            if (iid.index() < orig_num_insts and removed_inst[iid.index()]) continue;
            rewriteInstOperands(func, iid, inst_replace);
        }
    }

    // Remove promoted loads and stores from reachable blocks.
    for (cfg.rpo) |bid| {
        const blk = func.blockPtr(bid);
        var write_i: usize = 0;
        for (blk.insts.items) |iid| {
            if (iid.index() < orig_num_insts and removed_inst[iid.index()]) {
                func.instPtr(iid).block = .none;
            } else {
                blk.insts.items[write_i] = iid;
                write_i += 1;
            }
        }
        blk.insts.items.len = write_i;
    }

    // Dead-code-eliminate now-unused `ptr_add` and `stack_addr` instructions belonging
    // to promoted slots (and reclaim slot size = 0 if zero `stack_addr`s remain).
    const reclaimed_unused = try cleanupDeadSlotAddrs(gpa, func, orig_num_insts, origins, slot_promoted, unused_candidate);
    stats.slots_promoted += reclaimed_unused;

    return stats;
}

const BraunCtx = struct {
    gpa: Allocator,
    func: *const Func,
    cfg: *const Cfg,
    vars: []const VarInfo,
    num_blocks: usize,
    exit_def: []const SsaVal,
    entry_def: []SsaVal,
    load_val: []SsaVal,
    upward_load_var: []const VarId,
    phis: *std.ArrayListUnmanaged(PhiNode),
    phi_args: *std.ArrayListUnmanaged(SsaVal),

    const Frame = union(enum) {
        single_pred: struct { slot_idx: usize },
        load_writeback: struct { inst_idx: usize },
        phi_fill: struct {
            var_id: VarId,
            bb: BlockId,
            phi_id: PhiId,
            args_start: u32,
            next_pred: usize,
        },
    };

    /// Iterative (heap-stack) Braun entry-value resolver; immune to stack overflow
    /// on arbitrarily deep single-predecessor chains or nested loops.
    fn readAtBlockEntry(self: *BraunCtx, init_var: VarId, init_bb: BlockId) Allocator.Error!SsaVal {
        var stack: std.ArrayListUnmanaged(Frame) = .empty;
        defer stack.deinit(self.gpa);

        var want_entry = true;
        var cur_var = init_var;
        var cur_bb = init_bb;
        var ret_val: SsaVal = .none;

        while (true) {
            if (want_entry) {
                const slot_idx = cur_var.index() * self.num_blocks + cur_bb.index();
                if (self.entry_def[slot_idx] != .none) {
                    ret_val = self.entry_def[slot_idx];
                    want_entry = false;
                } else {
                    const preds = self.cfg.preds(cur_bb);
                    if (preds.len == 0) {
                        ret_val = .{ .undef_var = cur_var };
                        self.entry_def[slot_idx] = ret_val;
                        want_entry = false;
                    } else if (preds.len == 1) {
                        try stack.append(self.gpa, .{ .single_pred = .{ .slot_idx = slot_idx } });
                        // Evaluate `readAtBlockExit(cur_var, preds[0])`.
                        try self.beginReadAtBlockExit(cur_var, preds[0], &stack, &want_entry, &cur_var, &cur_bb, &ret_val);
                    } else {
                        const phi_id = PhiId.fromIndex(@intCast(self.phis.items.len));
                        const args_start: u32 = @intCast(self.phi_args.items.len);
                        try self.phi_args.appendNTimes(self.gpa, .none, preds.len);
                        try self.phis.append(self.gpa, .{
                            .var_id = cur_var,
                            .bb = cur_bb,
                            .ty = self.vars[cur_var.index()].ty,
                            .args_start = args_start,
                            .args_len = @intCast(preds.len),
                        });
                        self.entry_def[slot_idx] = .{ .phi = phi_id };
                        try stack.append(self.gpa, .{ .phi_fill = .{
                            .var_id = cur_var,
                            .bb = cur_bb,
                            .phi_id = phi_id,
                            .args_start = args_start,
                            .next_pred = 0,
                        } });
                        const first_pred = preds[0];
                        try self.beginReadAtBlockExit(cur_var, first_pred, &stack, &want_entry, &cur_var, &cur_bb, &ret_val);
                    }
                }
                continue;
            }

            // Deliver `ret_val` to the top waiting frame.
            if (stack.items.len == 0) return ret_val;
            const top = &stack.items[stack.items.len - 1];
            switch (top.*) {
                .single_pred => |sp| {
                    self.entry_def[sp.slot_idx] = ret_val;
                    _ = stack.pop();
                },
                .load_writeback => |lw| {
                    self.load_val[lw.inst_idx] = ret_val;
                    _ = stack.pop();
                },
                .phi_fill => |*pf| {
                    self.phi_args.items[pf.args_start + pf.next_pred] = ret_val;
                    pf.next_pred += 1;
                    const preds = self.cfg.preds(pf.bb);
                    if (pf.next_pred < preds.len) {
                        const next_v = pf.var_id;
                        const next_p = preds[pf.next_pred];
                        try self.beginReadAtBlockExit(next_v, next_p, &stack, &want_entry, &cur_var, &cur_bb, &ret_val);
                    } else {
                        ret_val = .{ .phi = pf.phi_id };
                        _ = stack.pop();
                    }
                },
            }
        }
    }

    fn beginReadAtBlockExit(
        self: *BraunCtx,
        var_id: VarId,
        bb: BlockId,
        stack: *std.ArrayListUnmanaged(Frame),
        want_entry: *bool,
        cur_var: *VarId,
        cur_bb: *BlockId,
        ret_val: *SsaVal,
    ) Allocator.Error!void {
        const raw = self.exit_def[var_id.index() * self.num_blocks + bb.index()];
        if (raw == .none) {
            cur_var.* = var_id;
            cur_bb.* = bb;
            want_entry.* = true;
            return;
        }
        // Chase locally-forwarded `load_val` chains until either concrete value or unresolved upward load.
        var val = raw;
        while (val == .inst) {
            const idx = val.inst.index();
            if (idx >= self.load_val.len) break;
            if (self.load_val[idx] != .none) {
                val = self.load_val[idx];
                continue;
            }
            const ul_var = self.upward_load_var[idx];
            if (ul_var != .none) {
                const ul_bb = self.func.instConst(val.inst).block;
                try stack.append(self.gpa, .{ .load_writeback = .{ .inst_idx = idx } });
                cur_var.* = ul_var;
                cur_bb.* = ul_bb;
                want_entry.* = true;
                return;
            }
            break;
        }
        ret_val.* = val;
        want_entry.* = false;
    }
};

fn canonicalSsaVal(phis: []const PhiNode, load_val: []const SsaVal, start: SsaVal) SsaVal {
    var cur = start;
    var guard: usize = 0;
    while (guard < phis.len + load_val.len + 4) : (guard += 1) {
        switch (cur) {
            .phi => |pid| {
                const fwd = phis[pid.index()].fwd;
                if (fwd == .none) return cur;
                cur = fwd;
            },
            .inst => |iid| {
                if (iid.index() < load_val.len and load_val[iid.index()] != .none) {
                    cur = load_val[iid.index()];
                    continue;
                }
                return cur;
            },
            .undef_var, .none => return cur,
        }
    }
    return cur;
}

fn materializeSsaVal(
    gpa: Allocator,
    func: *Func,
    vars: []const VarInfo,
    phis: []const PhiNode,
    var_undef_inst: []InstId,
    entry_undefs: *std.ArrayListUnmanaged(InstId),
    val: SsaVal,
) Allocator.Error!InstId {
    return switch (val) {
        .inst => |iid| iid,
        .phi => |pid| blk: {
            const p = phis[pid.index()];
            assert(p.fwd == .none and p.param_inst != .none);
            break :blk p.param_inst;
        },
        .undef_var => |vid| try getOrCreateVarUndef(gpa, func, vars, var_undef_inst, entry_undefs, vid),
        .none => unreachable,
    };
}

fn getOrCreateVarUndef(
    gpa: Allocator,
    func: *Func,
    vars: []const VarInfo,
    var_undef_inst: []InstId,
    entry_undefs: *std.ArrayListUnmanaged(InstId),
    vid: VarId,
) Allocator.Error!InstId {
    if (var_undef_inst[vid.index()] != .none) {
        return var_undef_inst[vid.index()];
    }
    const id = InstId.fromIndex(@intCast(func.insts.items.len));
    try func.insts.append(gpa, .{
        .op = .undef,
        .ty = vars[vid.index()].ty,
        .block = BlockId.fromIndex(0),
        .data = .{ .none = {} },
    });
    var_undef_inst[vid.index()] = id;
    try entry_undefs.append(gpa, id);
    return id;
}

fn buildNewEdgeArgs(
    gpa: Allocator,
    func: *Func,
    cfg: *const Cfg,
    vars: []const VarInfo,
    phis: []const PhiNode,
    phi_args: []const SsaVal,
    load_val: []const SsaVal,
    var_undef_inst: []InstId,
    entry_undefs: *std.ArrayListUnmanaged(InstId),
    pred_bb: BlockId,
    pred_reachable: bool,
    target_bb: BlockId,
    old_range: ExtraRange,
    kept_phis: []const PhiId,
    out_args: *std.ArrayListUnmanaged(InstId),
) Allocator.Error!void {
    out_args.clearRetainingCapacity();
    const old_args = func.extraInsts(old_range);
    try out_args.ensureTotalCapacity(gpa, old_args.len + kept_phis.len);
    out_args.appendSliceAssumeCapacity(old_args);

    if (!pred_reachable) {
        for (kept_phis) |pid| {
            const u = try getOrCreateVarUndef(gpa, func, vars, var_undef_inst, entry_undefs, phis[pid.index()].var_id);
            out_args.appendAssumeCapacity(u);
        }
        return;
    }

    const target_preds = cfg.preds(target_bb);
    var pred_pos: ?usize = null;
    for (target_preds, 0..) |p, pi| {
        if (p == pred_bb) {
            pred_pos = pi;
            break;
        }
    }
    const p_idx = pred_pos.?;

    for (kept_phis) |pid| {
        const phi = phis[pid.index()];
        const raw_arg = phi_args[phi.args_start + p_idx];
        const canon = canonicalSsaVal(phis, load_val, raw_arg);
        const concrete = try materializeSsaVal(gpa, func, vars, phis, var_undef_inst, entry_undefs, canon);
        out_args.appendAssumeCapacity(concrete);
    }
}

fn replaceId(map: []const InstId, id: InstId) InstId {
    if (id == .none or id.index() >= map.len) return id;
    const rep = map[id.index()];
    return if (rep != .none) rep else id;
}

fn rewriteInstOperands(func: *Func, iid: InstId, map: []const InstId) void {
    const inst = func.instPtr(iid);
    switch (inst.op) {
        .block_param, .iconst, .fconst, .vzero, .undef, .stack_addr, .sym_addr, .tls_addr, .arg_addr, .call_arg_addr, .ret_addr, .a64_isb, .gpu_builtin, .gpu_push_const, .gpu_shared_ptr, .gpu_barrier, .trap, .unreach => {},
        .neg,
        .bit_not,
        .asm_barrier,
        .a64_xpaclri,
        .a64_capture_context,
        .clz,
        .ctz,
        .popcnt,
        .bswap,
        .bit_reverse,
        .fneg,
        .fabs,
        .fsqrt,
        .ffloor,
        .fceil,
        .ftrunc,
        .fround,
        .fround_even,
        .fexp,
        .zext,
        .sext,
        .trunc,
        .bitcast,
        .int_to_float_s,
        .int_to_float_u,
        .float_to_int_s,
        .float_to_int_u,
        .float_cast,
        .f16_to_f32,
        .ptr_to_int,
        .int_to_ptr,
        .call_ret2,
        .a64_aesmc,
        .a64_aesimc,
        => {
            inst.data.un.a = replaceId(map, inst.data.un.a);
        },
        .a64_sha256su0,
        .a64_aese,
        .a64_aesd,
        .a64_pmull,
        .a64_pmull2,
        .a64_tbl,
        .a64_ext12,
        .add,
        .sub,
        .mul,
        .mul_hi_u,
        .mul_hi_s,
        .div_u,
        .div_s,
        .rem_u,
        .rem_s,
        .bit_and,
        .bit_or,
        .bit_xor,
        .shl,
        .shr_u,
        .shr_s,
        .rotl,
        .rotr,
        .fadd,
        .fsub,
        .fmul,
        .fdiv,
        .fmin,
        .fmax,
        .gpu_pack_f16x2,
        .ptr_add,
        => {
            inst.data.bin.a = replaceId(map, inst.data.bin.a);
            inst.data.bin.b = replaceId(map, inst.data.bin.b);
        },
        .icmp => {
            inst.data.icmp.a = replaceId(map, inst.data.icmp.a);
            inst.data.icmp.b = replaceId(map, inst.data.icmp.b);
        },
        .fcmp => {
            inst.data.fcmp.a = replaceId(map, inst.data.fcmp.a);
            inst.data.fcmp.b = replaceId(map, inst.data.fcmp.b);
        },
        .vsplat => {
            inst.data.vsplat.a = replaceId(map, inst.data.vsplat.a);
        },
        .vbin => {
            inst.data.vbin.a = replaceId(map, inst.data.vbin.a);
            inst.data.vbin.b = replaceId(map, inst.data.vbin.b);
        },
        .vreduce => {
            inst.data.vred.a = replaceId(map, inst.data.vred.a);
        },
        .vextract => {
            inst.data.vextract.a = replaceId(map, inst.data.vextract.a);
        },
        .vinsert => {
            inst.data.vinsert.vec = replaceId(map, inst.data.vinsert.vec);
            inst.data.vinsert.val = replaceId(map, inst.data.vinsert.val);
        },
        .vload_ext => {
            inst.data.vload_ext.ptr = replaceId(map, inst.data.vload_ext.ptr);
        },
        .vfma => {
            inst.data.vfma.a = replaceId(map, inst.data.vfma.a);
            inst.data.vfma.b = replaceId(map, inst.data.vfma.b);
            inst.data.vfma.c = replaceId(map, inst.data.vfma.c);
        },
        .vcmp => {
            inst.data.vcmp.a = replaceId(map, inst.data.vcmp.a);
            inst.data.vcmp.b = replaceId(map, inst.data.vcmp.b);
        },
        .vselect => {
            inst.data.vselect.mask = replaceId(map, inst.data.vselect.mask);
            inst.data.vselect.t = replaceId(map, inst.data.vselect.t);
            inst.data.vselect.f = replaceId(map, inst.data.vselect.f);
        },
        .vmovemask => {
            inst.data.un.a = replaceId(map, inst.data.un.a);
        },
        .vshufb => {
            inst.data.bin.a = replaceId(map, inst.data.bin.a);
            inst.data.bin.b = replaceId(map, inst.data.bin.b);
        },
        .vshift_imm => {
            inst.data.vshift_imm.a = replaceId(map, inst.data.vshift_imm.a);
        },
        .gpu_subgroup => {
            inst.data.gpu_subgroup.a = replaceId(map, inst.data.gpu_subgroup.a);
        },
        .gpu_mma => {
            for (func.extraInstsMut(inst.data.gpu_mma.args)) |*arg| {
                arg.* = replaceId(map, arg.*);
            }
        },
        .gpu_mma_extract => {
            inst.data.gpu_mma_extract.mma = replaceId(map, inst.data.gpu_mma_extract.mma);
        },
        .gpu_cp_async => {
            inst.data.gpu_cp_async.dst_shared = replaceId(map, inst.data.gpu_cp_async.dst_shared);
            inst.data.gpu_cp_async.src_global = replaceId(map, inst.data.gpu_cp_async.src_global);
        },
        .gpu_cp_async_ctl => {},
        .gpu_ldmatrix => {
            inst.data.gpu_ldmatrix.ptr = replaceId(map, inst.data.gpu_ldmatrix.ptr);
        },
        .gpu_ldmatrix_extract => {
            inst.data.gpu_ldmatrix_extract.tok = replaceId(map, inst.data.gpu_ldmatrix_extract.tok);
        },
        .gpu_atomic => {
            inst.data.gpu_atomic.ptr = replaceId(map, inst.data.gpu_atomic.ptr);
            inst.data.gpu_atomic.val = replaceId(map, inst.data.gpu_atomic.val);
        },
        .atomic_rmw => {
            inst.data.atomic_rmw.ptr = replaceId(map, inst.data.atomic_rmw.ptr);
            inst.data.atomic_rmw.val = replaceId(map, inst.data.atomic_rmw.val);
        },
        .atomic_cmpxchg => {
            inst.data.atomic_cmpxchg.ptr = replaceId(map, inst.data.atomic_cmpxchg.ptr);
            inst.data.atomic_cmpxchg.expected = replaceId(map, inst.data.atomic_cmpxchg.expected);
            inst.data.atomic_cmpxchg.new_val = replaceId(map, inst.data.atomic_cmpxchg.new_val);
        },
        .select => {
            inst.data.select.cond = replaceId(map, inst.data.select.cond);
            inst.data.select.t = replaceId(map, inst.data.select.t);
            inst.data.select.f = replaceId(map, inst.data.select.f);
        },
        .fma, .gpu_pk_fma_f16, .a64_sha256su1, .a64_sha256h, .a64_sha256h2 => {
            inst.data.fma.a = replaceId(map, inst.data.fma.a);
            inst.data.fma.b = replaceId(map, inst.data.fma.b);
            inst.data.fma.c = replaceId(map, inst.data.fma.c);
        },
        .load => {
            inst.data.load.ptr = replaceId(map, inst.data.load.ptr);
        },
        .store => {
            inst.data.store.ptr = replaceId(map, inst.data.store.ptr);
            inst.data.store.val = replaceId(map, inst.data.store.val);
        },
        .memcpy, .memmove, .memset => {
            inst.data.mem_op.dst = replaceId(map, inst.data.mem_op.dst);
            inst.data.mem_op.src_or_byte = replaceId(map, inst.data.mem_op.src_or_byte);
            inst.data.mem_op.len = replaceId(map, inst.data.mem_op.len);
        },
        .call, .call_indirect => {
            for (func.extraInstsMut(inst.data.call.args)) |*arg| {
                arg.* = replaceId(map, arg.*);
            }
        },
        .jmp => {
            for (func.extraInstsMut(inst.data.jmp.args)) |*arg| {
                arg.* = replaceId(map, arg.*);
            }
        },
        .br_if => {
            inst.data.br_if.cond = replaceId(map, inst.data.br_if.cond);
            const br = func.getBrIf(inst.data.br_if.payload);
            for (func.extraInstsMut(br.then_args)) |*arg| arg.* = replaceId(map, arg.*);
            for (func.extraInstsMut(br.else_args)) |*arg| arg.* = replaceId(map, arg.*);
        },
        .br_table => {
            inst.data.br_table.val = replaceId(map, inst.data.br_table.val);
            const view = func.getBrTable(inst.data.br_table.payload);
            for (func.extraInstsMut(view.default_args)) |*arg| arg.* = replaceId(map, arg.*);
            for (0..view.case_count) |ci| {
                const c = view.caseAt(func, @intCast(ci));
                for (func.extraInstsMut(c.args)) |*arg| arg.* = replaceId(map, arg.*);
            }
        },
        .ret => {
            for (func.extraInstsMut(inst.data.ret.vals)) |*v| {
                v.* = replaceId(map, v.*);
            }
        },
    }
}

fn cleanupDeadSlotAddrs(
    gpa: Allocator,
    func: *Func,
    orig_num_insts: usize,
    origins: []const PtrOrigin,
    slot_promoted: []const bool,
    unused_candidate: []const bool,
) Allocator.Error!u32 {
    const total_insts = func.insts.items.len;
    const use_counts = try gpa.alloc(u32, total_insts);
    defer gpa.free(use_counts);

    // Iteratively delete dead `ptr_add` and `stack_addr` instructions belonging to promoted slots
    // (bounded by chain depth, typically 1-2 iterations).
    var removed_any = true;
    while (removed_any) {
        removed_any = false;
        @memset(use_counts, 0);

        for (func.blocks.items) |*blk| {
            for (blk.insts.items) |iid| {
                const inst = func.instConst(iid);
                const Counter = struct {
                    counts: []u32,
                    fn visit(c: *@This(), ref: InstId) error{}!void {
                        c.counts[ref.index()] +|= 1;
                    }
                };
                var c: Counter = .{ .counts = use_counts };
                func.forEachOperand(inst, &c, error{}, Counter.visit) catch unreachable;
            }
        }

        for (func.blocks.items) |*blk| {
            var write_i: usize = 0;
            for (blk.insts.items) |iid| {
                const inst = func.instConst(iid);
                const is_dead_slot_addr = iid.index() < orig_num_insts and
                    use_counts[iid.index()] == 0 and
                    (inst.op == .stack_addr or inst.op == .ptr_add) and
                    origins[iid.index()].slot != .none and
                    slot_promoted[origins[iid.index()].slot.index()];
                if (is_dead_slot_addr) {
                    func.instPtr(iid).block = .none;
                    removed_any = true;
                } else {
                    blk.insts.items[write_i] = iid;
                    write_i += 1;
                }
            }
            blk.insts.items.len = write_i;
        }
    }

    // Reclaim stack frame bytes (`size = 0, alignment = 1`) for any promoted slot that has
    // zero remaining `stack_addr` references across the entire function.
    const slot_still_used = try gpa.alloc(bool, func.slots.items.len);
    defer gpa.free(slot_still_used);
    @memset(slot_still_used, false);
    for (func.blocks.items) |*blk| {
        for (blk.insts.items) |iid| {
            const inst = func.instConst(iid);
            if (inst.op == .stack_addr) {
                slot_still_used[inst.data.slot_off.slot.index()] = true;
            }
        }
    }
    var reclaimed_unused: u32 = 0;
    for (func.slots.items, 0..) |*slot, si| {
        if (slot_promoted[si] and !slot_still_used[si]) {
            slot.size = 0;
            slot.alignment = 1;
            if (unused_candidate[si]) reclaimed_unused += 1;
        }
    }
    return reclaimed_unused;
}
