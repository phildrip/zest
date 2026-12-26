//! Target-independent linear-scan register allocator (Wimmer-Franz style) with
//! fixed/tied/early-def constraints, per-instruction legalization, and
//! cycle-breaking parallel-copy resolution.
//!
//! Zero x86_64 / AArch64 / RISC-V assumptions: parameterized solely by
//! `mach.TargetDesc`.

const std = @import("std");
const assert = std.debug.assert;
const Allocator = std.mem.Allocator;

const mach = @import("mach.zig");
const RegClass = mach.RegClass;
const PhysReg = mach.PhysReg;
const VReg = mach.VReg;
const MBlockId = mach.MBlockId;
const VInstId = mach.VInstId;
const SpillSlot = mach.SpillSlot;
const ExtraRange = mach.ExtraRange;
const TargetDesc = mach.TargetDesc;
const Operand = mach.Operand;
const VFunc = mach.VFunc;

pub const AllocError = error{
    EmptyFunction,
    InvalidOperand,
    InvalidEdge,
    InsufficientRegisters,
} || mach.TargetError || Allocator.Error;

pub const Location = union(enum) {
    none,
    reg: PhysReg,
    spill: SpillSlot,
    remat: VInstId,

    pub fn eql(a: Location, b: Location) bool {
        return switch (a) {
            .none => b == .none,
            .reg => |ra| b == .reg and b.reg == ra,
            .spill => |sa| b == .spill and b.spill == sa,
            .remat => |ia| b == .remat and b.remat == ia,
        };
    }
};

pub const SpillSlotInfo = struct {
    size: u16,
    alignment: u16,
};

pub const Edit = union(enum) {
    move_reg: struct { class: RegClass, dst: PhysReg, src: PhysReg, byte_size: u8 },
    /// Reloads a spilled value from `slot` into `dst`.
    /// `foldable` is `true` ONLY when `regalloc` proves this reload is a single-instruction
    /// `.use` legalization load in `before_inst` that is NOT reused by `optimizeBlockSpillReloads`
    /// and NOT a split-boundary, call-boundary, or live-through home restore. Target emitters
    /// (e.g. x86_64) may fold a `foldable` load directly into a memory operand of the next VInst.
    load_spill: struct { class: RegClass, dst: PhysReg, slot: SpillSlot, byte_size: u8, foldable: bool = false },
    store_spill: struct { class: RegClass, slot: SpillSlot, src: PhysReg, byte_size: u8 },
    remat: struct { class: RegClass, dst: PhysReg, inst: VInstId, byte_size: u8 },
};

pub const EdgePlacement = enum {
    /// Emit at the end of `from_block` immediately before its unconditional terminator.
    before_terminator,
    /// Emit at the very start of `target_block` (which has exactly 1 incoming edge).
    at_target_entry,
};

pub const AllocResult = struct {
    /// Reachable blocks in RPO layout order (hot paths before cold blocks).
    rpo_blocks: []MBlockId,
    /// Allocated `PhysReg` for every `Operand` in `VFunc.operands` (1:1 indexed).
    operand_regs: []PhysReg,
    /// Home location assigned to every `VReg` (for debugging / introspection).
    vreg_homes: []Location,
    /// Allocated spill slots (stack frame spill area).
    spill_slots: []SpillSlotInfo,
    /// Number of vreg home spill slots (`0..num_home_slots`). Slots at index
    /// `>= num_home_slots` are intra-instruction emergency save slots or parallel-copy
    /// cycle temp slots that are never live across basic-block boundaries.
    num_home_slots: u32,
    /// Flat arena of inserted move / spill / reload edits.
    edits: []Edit,
    /// Edits to emit immediately before each `VInst` (indexed by `VInstId`).
    before_inst: []ExtraRange,
    /// Edits to emit immediately after each `VInst` (indexed by `VInstId`).
    after_inst: []ExtraRange,
    /// Edits to emit on each CFG edge `(b, succ_idx)`, indexed by `block_edge_base[b] + succ_idx`.
    edge_edits: []ExtraRange,
    /// Base offset into `edge_edits` for each `MBlockId`.
    block_edge_base: []u32,
    /// Callee-saved GP registers modified anywhere in the function.
    used_callee_saved_gp: u64,
    /// Callee-saved FP registers modified anywhere in the function.
    used_callee_saved_fp: u64,

    pub fn deinit(self: *AllocResult, gpa: Allocator) void {
        gpa.free(self.rpo_blocks);
        gpa.free(self.operand_regs);
        gpa.free(self.vreg_homes);
        gpa.free(self.spill_slots);
        gpa.free(self.edits);
        gpa.free(self.before_inst);
        gpa.free(self.after_inst);
        gpa.free(self.edge_edits);
        gpa.free(self.block_edge_base);
        self.* = undefined;
    }

    pub fn beforeInstEdits(self: *const AllocResult, inst: VInstId) []const Edit {
        const r = self.before_inst[inst.index()];
        if (r.len == 0) return &.{};
        return self.edits[r.start .. r.start + r.len];
    }

    pub fn afterInstEdits(self: *const AllocResult, inst: VInstId) []const Edit {
        const r = self.after_inst[inst.index()];
        if (r.len == 0) return &.{};
        return self.edits[r.start .. r.start + r.len];
    }

    pub fn edgeEdits(self: *const AllocResult, from: MBlockId, succ_idx: usize) []const Edit {
        const idx = self.block_edge_base[from.index()] + succ_idx;
        const r = self.edge_edits[idx];
        if (r.len == 0) return &.{};
        return self.edits[r.start .. r.start + r.len];
    }

    pub fn edgePlacement(vfunc: *const VFunc, from: MBlockId) EdgePlacement {
        const blk = vfunc.blockConst(from);
        if (blk.succs.items.len > 1) return .at_target_entry;
        // 1-successor blocks ending in a terminator with `.use` operands are split by
        // `mach.splitCriticalEdges` into `from -> tramp -> target`, so place edits on
        // `from -> tramp` at `tramp`'s entry AFTER the terminator executes!
        if (blk.succs.items.len == 1 and blk.insts.items.len > 0) {
            const last_iid = blk.insts.items[blk.insts.items.len - 1];
            const last_inst = vfunc.insts.items[last_iid.index()];
            if (last_inst.flags.is_terminator) {
                for (vfunc.instOperands(last_iid)) |op| {
                    if (op.kind == .use) return .at_target_entry;
                }
            }
        }
        return .before_terminator;
    }

    /// Returns `true` if `iid` is a rematerializable single-def instruction whose
    /// output vreg was assigned `.remat(iid)`, so the original def site should be skipped.
    pub fn isInstRematSkipped(self: *const AllocResult, vfunc: *const VFunc, iid: VInstId) bool {
        const inst = vfunc.insts.items[iid.index()];
        if (!inst.flags.is_remat) return false;
        const ops = vfunc.instOperands(iid);
        if (ops.len != 1 or ops[0].kind != .def) return false;
        const home = self.vreg_homes[ops[0].vreg.index()];
        return home == .remat and home.remat == iid;
    }
};

pub const ParallelCopy = struct {
    class: RegClass,
    dst: Location,
    src: Location,
    byte_size: u8,
    /// True only for single-instruction `.use` spill reloads in `legalizeInst`'s `pre_copies`.
    foldable: bool = false,
};

const ClobberPoint = struct {
    pos: u32,
    mask_gp: u64,
    mask_fp: u64,
    /// Call-only clobbers affecting wide FP vregs (`byte_size > 8`, e.g. AAPCS64 `v8..v15`).
    mask_fp_wide: u64 = 0,
    avoid_gp: u64 = 0,
    avoid_fp: u64 = 0,
};

/// Returns the clobber mask applicable to a vreg of class `rc` and width `byte_size`.
inline fn clobberMaskFor(rc: RegClass, byte_size: u8, mask_gp: u64, mask_fp: u64, mask_fp_wide: u64) u64 {
    return if (rc == .gp) mask_gp else (mask_fp | (if (byte_size > 8) mask_fp_wide else 0));
}

const LiveSeg = struct {
    start: u32,
    end: u32,
};

/// Contiguous sub-range of a VReg's lifetime within a single basic block.
/// Call-free blocks have at most 1 `BlockSpan` per VReg (`is_block_first == is_block_last == true`).
/// Blocks with call split points partition a call-crossing VReg into alternating call-free
/// intervals and 1-point call-bridge spans (`is_call_bridge == true`, `start == end == call_pos + 1`)
/// so pre-call and post-call regions can independently receive caller-saved registers.
const BlockSpan = struct {
    rpo_idx: u32,
    bid: MBlockId,
    start: u32,
    end: u32,
    use_weight: u64,
    forb: u64,
    avoid: u64,
    is_def_block: bool,
    is_block_first: bool = true,
    is_block_last: bool = true,
    is_call_bridge: bool = false,
    loc: Location,
};

const SplitState = struct {
    vreg_homes: []Location,
    is_split: []bool,
    vreg_span_ranges: []ExtraRange,
    all_spans: []BlockSpan,
    block_rpo_idx: []u32,
    /// Indexed by `VInstId`; `true` iff this call instruction was used as an intra-block
    /// split boundary when building `all_spans`.
    is_split_call_inst: []bool,
    any_split: bool = false,

    /// Returns the assigned `Location` of `v` at exact linear program point `pos`.
    /// Because each VReg's `all_spans` slice is strictly sorted and pairwise disjoint by
    /// `[start, end]`, binary search finds the exact sub-span covering `pos` in O(log k).
    inline fn homeAtPos(self: *const SplitState, v: VReg, pos: u32) Location {
        const vi = v.index();
        if (!self.is_split[vi]) return self.vreg_homes[vi];
        const r = self.vreg_span_ranges[vi];
        const spans = self.all_spans[r.start .. r.start + r.len];
        var lo: usize = 0;
        var hi: usize = spans.len;
        while (lo < hi) {
            const mid = lo + (hi - lo) / 2;
            const sp = spans[mid];
            if (sp.end < pos) {
                lo = mid + 1;
            } else if (sp.start > pos) {
                hi = mid;
            } else {
                return sp.loc;
            }
        }
        return self.vreg_homes[vi];
    }

    /// Returns the `Location` of `v` at entry to `bid` (the first sub-span of `v` in `bid`).
    inline fn homeAtBlockStart(self: *const SplitState, v: VReg, bid: MBlockId) Location {
        const vi = v.index();
        if (!self.is_split[vi]) return self.vreg_homes[vi];
        const r = self.vreg_span_ranges[vi];
        const spans = self.all_spans[r.start .. r.start + r.len];
        const target_rpo = self.block_rpo_idx[bid.index()];
        // Lower bound on `rpo_idx`: finds the FIRST sub-span in `bid`.
        var lo: usize = 0;
        var hi: usize = spans.len;
        while (lo < hi) {
            const mid = lo + (hi - lo) / 2;
            if (spans[mid].rpo_idx < target_rpo) {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        if (lo < spans.len and spans[lo].rpo_idx == target_rpo) {
            return spans[lo].loc;
        }
        return self.vreg_homes[vi];
    }

    /// Returns the `Location` of `v` at exit from `bid` (the last sub-span of `v` in `bid`).
    inline fn homeAtBlockEnd(self: *const SplitState, v: VReg, bid: MBlockId) Location {
        const vi = v.index();
        if (!self.is_split[vi]) return self.vreg_homes[vi];
        const r = self.vreg_span_ranges[vi];
        const spans = self.all_spans[r.start .. r.start + r.len];
        const target_rpo = self.block_rpo_idx[bid.index()];
        // Upper bound on `rpo_idx`: `lo - 1` is the LAST sub-span in `bid`.
        var lo: usize = 0;
        var hi: usize = spans.len;
        while (lo < hi) {
            const mid = lo + (hi - lo) / 2;
            if (spans[mid].rpo_idx <= target_rpo) {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        if (lo > 0 and spans[lo - 1].rpo_idx == target_rpo) {
            return spans[lo - 1].loc;
        }
        return self.vreg_homes[vi];
    }
};

const Bundle = struct {
    vreg: VReg,
    span_indices: []u32,
    segs: []LiveSeg,
    weight: u64,
    prio_weight: u64,
    /// Heap ordering priority (equals `group_max_prio[root]` for loop-backedge affinity
    /// groups so every member of a loop-carried chain allocates consecutively with consistent
    /// priority, avoiding split-brain register/spill mismatches across the backedge).
    heap_prio: u64 = 0,
    /// Heap tie-break length (equals `group_total_len[root]` for backedge affinity groups).
    heap_len: u32 = 0,
    /// Heap tie-break cluster key (`root` for backedge groups, `maxInt(u32)` otherwise).
    group_key: u32 = std.math.maxInt(u32),
    /// Spill weight density (`(prio_weight * 64) / max(total_len, 1)`), used by bounded
    /// eviction to let short hot loop ranges evict long low-density outer live-throughs
    /// without ping-pong cycles.
    density: u64,
    total_len: u32,
    forb: u64,
    avoid: u64,
    splits_done: u8,
    evictions: u8,
};

/// Allocates physical registers and spill slots for `vfunc`.
/// May split critical edges in `vfunc` by appending trampoline blocks.
pub fn allocate(gpa: Allocator, vfunc: *VFunc) AllocError!AllocResult {
    try vfunc.target.validate();
    if (vfunc.blocks.items.len == 0) return error.EmptyFunction;
    try validateVFunc(vfunc);

    // 1. Split critical edges so every edge with block-param args has a unique
    //    collision-free edit placement (either end of pred or entry of succ).
    _ = try mach.splitCriticalEdges(gpa, vfunc);

    const num_blocks = vfunc.blocks.items.len;
    const num_vregs = vfunc.vregs.items.len;
    const num_insts = vfunc.insts.items.len;

    // 2. Compute RPO layout (placing cold blocks later).
    var rpo_list: std.ArrayListUnmanaged(MBlockId) = .empty;
    errdefer rpo_list.deinit(gpa);
    const reachable = try gpa.alloc(bool, num_blocks);
    defer gpa.free(reachable);
    @memset(reachable, false);

    try computeRpo(gpa, vfunc, &rpo_list, reachable);
    const rpo_blocks = try rpo_list.toOwnedSlice(gpa);
    errdefer gpa.free(rpo_blocks);

    // Assign linear program points to every reachable block & instruction.
    const block_start = try gpa.alloc(u32, num_blocks);
    defer gpa.free(block_start);
    const block_end = try gpa.alloc(u32, num_blocks);
    defer gpa.free(block_end);
    @memset(block_start, 0);
    @memset(block_end, 0);

    const inst_pos = try gpa.alloc(u32, num_insts);
    defer gpa.free(inst_pos);
    @memset(inst_pos, 0);

    var clobbers: std.ArrayListUnmanaged(ClobberPoint) = .empty;
    defer clobbers.deinit(gpa);

    var cursor: u32 = 0;
    for (rpo_blocks) |bid| {
        const bi = bid.index();
        block_start[bi] = cursor;
        cursor += 2; // block-param def slot at block_start[bi]
        const blk = vfunc.blockConst(bid);
        const is_noreturn_blk = blk.succs.items.len == 0;
        for (blk.insts.items, 0..) |iid, inst_i| {
            inst_pos[iid.index()] = cursor;
            const inst = vfunc.insts.items[iid.index()];
            var avoid_gp: u64 = 0;
            var avoid_fp: u64 = 0;
            for (vfunc.instOperands(iid)) |op| {
                if (op.constraint == .fixed) {
                    const m = op.constraint.fixed.mask();
                    switch (vfunc.vregInfo(op.vreg).class) {
                        .gp => avoid_gp |= m,
                        .fp => avoid_fp |= m,
                    }
                }
            }
            // A call in a 0-successor block with no subsequent uses in that block
            // (e.g. `call std.debug.panic*(...); unreach;`) never returns and has
            // zero live-out vregs, so it cannot clobber any live-through register!
            var skip_call_clobber = false;
            if (is_noreturn_blk and inst.flags.is_call) {
                var has_later_use = false;
                for (blk.insts.items[inst_i + 1 ..]) |later_iid| {
                    for (vfunc.instOperands(later_iid)) |lop| {
                        if (lop.kind == .use) {
                            has_later_use = true;
                            break;
                        }
                    }
                    if (has_later_use) break;
                }
                skip_call_clobber = !has_later_use;
            }
            const eff_clobbers_gp = (if (skip_call_clobber) 0 else inst.clobbers_gp) | (if (inst.flags.is_terminator) avoid_gp else 0);
            const eff_clobbers_fp = (if (skip_call_clobber) 0 else inst.clobbers_fp) | (if (inst.flags.is_terminator) avoid_fp else 0);
            const eff_clobbers_fp_wide = if (skip_call_clobber or !inst.flags.is_call) 0 else vfunc.target.fp_call_clobbers_wide;
            if (eff_clobbers_gp != 0 or eff_clobbers_fp != 0 or eff_clobbers_fp_wide != 0 or avoid_gp != 0 or avoid_fp != 0) {
                // 3-point layout: pos = use/early_def start, pos + 1 = clobber, pos + 2 = def.
                try clobbers.append(gpa, .{
                    .pos = cursor + 1,
                    .mask_gp = eff_clobbers_gp,
                    .mask_fp = eff_clobbers_fp,
                    .mask_fp_wide = eff_clobbers_fp_wide,
                    .avoid_gp = avoid_gp,
                    .avoid_fp = avoid_fp,
                });
            }
            cursor += 3;
        }
        cursor += 2; // edge-arg use slot at block_end[bi] - 2
        block_end[bi] = cursor;
    }

    // 3. Exact backward dataflow liveness over reachable blocks.
    const words = (num_vregs + 63) / 64;
    const live_in = try gpa.alloc(u64, num_blocks * words);
    defer gpa.free(live_in);
    @memset(live_in, 0);
    const live_out = try gpa.alloc(u64, num_blocks * words);
    defer gpa.free(live_out);
    @memset(live_out, 0);

    if (words > 0) {
        try computeLiveness(gpa, vfunc, rpo_blocks, words, live_in, live_out);
    }

    // 4. Build exact segmented live ranges & run priority-ordered greedy allocation
    //    with lazy block-boundary live-range splitting and spill-slot reuse.
    const vreg_homes = try gpa.alloc(Location, num_vregs);
    errdefer gpa.free(vreg_homes);
    @memset(vreg_homes, .none);

    var spill_slots: std.ArrayListUnmanaged(SpillSlotInfo) = .empty;
    errdefer spill_slots.deinit(gpa);

    const is_split = try gpa.alloc(bool, num_vregs);
    defer gpa.free(is_split);
    @memset(is_split, false);
    const vreg_span_ranges = try gpa.alloc(ExtraRange, num_vregs);
    defer gpa.free(vreg_span_ranges);
    @memset(vreg_span_ranges, .{});
    const block_rpo_idx = try gpa.alloc(u32, num_blocks);
    defer gpa.free(block_rpo_idx);
    @memset(block_rpo_idx, std.math.maxInt(u32));
    for (rpo_blocks, 0..) |bid, ri| {
        block_rpo_idx[bid.index()] = @intCast(ri);
    }

    const is_split_call_inst = try gpa.alloc(bool, num_insts);
    defer gpa.free(is_split_call_inst);
    @memset(is_split_call_inst, false);

    var split_state: SplitState = .{
        .vreg_homes = vreg_homes,
        .is_split = is_split,
        .vreg_span_ranges = vreg_span_ranges,
        .all_spans = &.{},
        .block_rpo_idx = block_rpo_idx,
        .is_split_call_inst = is_split_call_inst,
        .any_split = false,
    };
    defer gpa.free(split_state.all_spans);

    if (num_vregs > 0) {
        try runSegmentedGreedyAlloc(
            gpa,
            vfunc,
            rpo_blocks,
            block_start,
            block_end,
            inst_pos,
            clobbers.items,
            words,
            live_in,
            live_out,
            &split_state,
            &spill_slots,
        );
    }

    // Record the boundary between vreg home spill slots (which may be live across blocks)
    // and Phase 2 emergency save / cycle-temp slots (strictly intra-instruction / intra-edge).
    const num_home_slots: u32 = @intCast(spill_slots.items.len);

    // 5. Phase 2: Per-instruction legalization & edge parallel-copy resolution.
    const operand_regs = try gpa.alloc(PhysReg, vfunc.operands.items.len);
    errdefer gpa.free(operand_regs);
    @memset(operand_regs, .none);

    const before_inst = try gpa.alloc(ExtraRange, num_insts);
    errdefer gpa.free(before_inst);
    @memset(before_inst, .{});

    const after_inst = try gpa.alloc(ExtraRange, num_insts);
    errdefer gpa.free(after_inst);
    @memset(after_inst, .{});

    const block_edge_base = try gpa.alloc(u32, num_blocks);
    errdefer gpa.free(block_edge_base);
    var total_edges: u32 = 0;
    for (vfunc.blocks.items, 0..) |*blk, bi| {
        block_edge_base[bi] = total_edges;
        total_edges += @intCast(blk.succs.items.len);
    }
    const edge_edits = try gpa.alloc(ExtraRange, total_edges);
    errdefer gpa.free(edge_edits);
    @memset(edge_edits, .{});

    var edits: std.ArrayListUnmanaged(Edit) = .empty;
    errdefer edits.deinit(gpa);

    // Reusable temp spill slot for pure spill-to-spill parallel-copy cycles.
    var cycle_tmp_slot: SpillSlot = .none;

    // Reusable per-instruction live-through save slots (stored in before_inst,
    // immediately restored in after_inst of the same instruction).
    var save_slot_pool: [4]std.ArrayListUnmanaged(SpillSlot) = .{ .empty, .empty, .empty, .empty };
    defer for (&save_slot_pool) |*p| p.deinit(gpa);

    // Reusable per-block live bitset and per-operand live-after flags so `legalizeInst`
    // can walk each block in FORWARD execution order with exact `live_after` bitsets.
    const cur_live = try gpa.alloc(u64, words);
    defer gpa.free(cur_live);
    const op_live_after = try gpa.alloc(bool, vfunc.operands.items.len);
    defer gpa.free(op_live_after);

    // Precompute registers already touched by linear scan / fixed operands / clobbers
    // (plus caller-saved regs) so `legalizeInst`'s spill-temp selection can prefer high-index
    // already-used regs without forcing extra callee-saved prologue/epilogue saves.
    var func_used_regs: [2]u64 = .{ vfunc.target.gp_caller_saved, vfunc.target.fp_caller_saved };
    for (vfunc.vregs.items, split_state.vreg_homes) |info, h| {
        if (h == .reg) func_used_regs[@backingInt(info.class)] |= h.reg.mask();
    }
    for (vfunc.insts.items) |inst| {
        func_used_regs[@backingInt(RegClass.gp)] |= inst.clobbers_gp;
        func_used_regs[@backingInt(RegClass.fp)] |= inst.clobbers_fp;
    }
    for (vfunc.operands.items) |op| {
        if (op.constraint == .fixed) {
            func_used_regs[@backingInt(vfunc.vregInfo(op.vreg).class)] |= op.constraint.fixed.mask();
        }
    }

    var legalize_ctx: LegalizeCtx = .{
        .gpa = gpa,
        .vfunc = vfunc,
        .split_state = &split_state,
        .inst_pos = inst_pos,
        .operand_regs = operand_regs,
        .spill_slots = &spill_slots,
        .edits = &edits,
        .cycle_tmp_slot = &cycle_tmp_slot,
        .save_slot_pool = &save_slot_pool,
        .func_used_regs = func_used_regs,
    };

    for (rpo_blocks) |bid| {
        const bi = bid.index();
        const blk = vfunc.blockConst(bid);

        // Pass A (backward): compute exact `live_after` at every instruction and snapshot
        // `op_live_after[oi]` for each operand. At the end of this scan, `cur_live` equals
        // exact `live_before[0]`.
        if (words > 0) {
            @memcpy(cur_live, live_out[bi * words .. (bi + 1) * words]);
        }
        var bk: usize = blk.insts.items.len;
        while (bk > 0) {
            bk -= 1;
            const iid = blk.insts.items[bk];
            const op_range = vfunc.insts.items[iid.index()].operands;
            const ops = vfunc.operands.items[op_range.start .. op_range.start + op_range.len];
            for (ops, 0..) |op, oi| {
                op_live_after[op_range.start + oi] = testBit(cur_live, op.vreg.index());
            }
            for (ops) |op| {
                if (op.kind != .use) clearBit(cur_live, op.vreg.index());
            }
            for (ops) |op| {
                if (op.kind == .use) setBit(cur_live, op.vreg.index());
            }
        }

        // Pass B (forward): replay exact `live_after[k]` forward from `live_before[0]` so
        // `legalizeInst`'s reload-cache hint tracks the exact forward register-cache state
        // that `runForwardSpillCachePass` will see!
        legalize_ctx.cache_hint.clear();
        for (blk.insts.items) |iid| {
            const op_range = vfunc.insts.items[iid.index()].operands;
            const ops = vfunc.operands.items[op_range.start .. op_range.start + op_range.len];
            for (ops, 0..) |op, oi| {
                if (op.kind == .use and !op_live_after[op_range.start + oi]) {
                    clearBit(cur_live, op.vreg.index());
                }
            }
            for (ops, 0..) |op, oi| {
                if (op.kind != .use) {
                    if (op_live_after[op_range.start + oi]) {
                        setBit(cur_live, op.vreg.index());
                    } else {
                        clearBit(cur_live, op.vreg.index());
                    }
                }
            }
            try legalize_ctx.legalizeInst(bid, iid, cur_live, &before_inst[iid.index()], &after_inst[iid.index()]);
        }
        if (words > 0) {
            assert(std.mem.eql(u64, cur_live, live_out[bi * words .. (bi + 1) * words]));
        }

        // Resolve parallel copies on every outgoing edge (block-param args + split live-throughs).
        for (blk.succs.items, 0..) |edge, si| {
            const target_blk = vfunc.blockConst(edge.target);
            const args = vfunc.edgeArgs(edge);
            if (args.len == 0 and !split_state.any_split) continue;

            var copies: std.ArrayListUnmanaged(ParallelCopy) = .empty;
            defer copies.deinit(gpa);

            for (args, target_blk.params.items) |arg_v, param_v| {
                const dst_loc = split_state.homeAtBlockStart(param_v, edge.target);
                const src_loc = split_state.homeAtBlockEnd(arg_v, bid);
                if (dst_loc == .none or dst_loc == .remat) continue; // dead or remat block parameter
                if (src_loc == .none) return error.InvalidEdge;
                if (dst_loc.eql(src_loc)) continue;
                const info = vfunc.vregInfo(param_v);
                try copies.append(gpa, .{
                    .class = info.class,
                    .dst = dst_loc,
                    .src = src_loc,
                    .byte_size = info.byte_size,
                });
            }

            if (split_state.any_split and words > 0) {
                const ti = edge.target.index();
                const succ_in = live_in[ti * words .. (ti + 1) * words];
                for (0..words) |wi| {
                    var bits = succ_in[wi];
                    while (bits != 0) {
                        const tz: usize = @ctz(bits);
                        bits &= bits - 1;
                        const vi = wi * 64 + tz;
                        if (vi >= num_vregs or !split_state.is_split[vi]) continue;
                        const v = VReg.fromIndex(@intCast(vi));
                        if (isBlockParam(target_blk, v)) continue;
                        const src_loc = split_state.homeAtBlockEnd(v, bid);
                        const dst_loc = split_state.homeAtBlockStart(v, edge.target);
                        if (dst_loc == .none or dst_loc == .remat) continue;
                        if (src_loc == .none) return error.InvalidEdge;
                        if (dst_loc.eql(src_loc)) continue;
                        const info = vfunc.vregInfo(v);
                        try copies.append(gpa, .{
                            .class = info.class,
                            .dst = dst_loc,
                            .src = src_loc,
                            .byte_size = info.byte_size,
                        });
                    }
                }
            }

            if (copies.items.len > 0) {
                const start_edit: u32 = @intCast(edits.items.len);
                try resolveParallelCopies(gpa, vfunc.target, copies.items, &spill_slots, &cycle_tmp_slot, &edits);
                edge_edits[block_edge_base[bi] + si] = .{
                    .start = start_edit,
                    .len = @intCast(edits.items.len - start_edit),
                };
            }
        }
    }

    // 5b. Intra-block redundant spill-reload, dead-load, and dead-store elimination.
    try optimizeBlockSpillReloads(
        gpa,
        vfunc,
        rpo_blocks,
        &split_state,
        operand_regs,
        live_out,
        words,
        num_home_slots,
        spill_slots.items.len,
        before_inst,
        after_inst,
        edge_edits,
        block_edge_base,
        &edits,
    );

    // 6. Compute exact touched callee-saved register masks (operands, edits, AND inst clobbers).
    var used_gp: u64 = 0;
    var used_fp: u64 = 0;
    for (rpo_blocks) |bid| {
        const blk = vfunc.blockConst(bid);
        for (blk.insts.items) |iid| {
            const inst = vfunc.insts.items[iid.index()];
            used_gp |= inst.clobbers_gp;
            used_fp |= inst.clobbers_fp;
        }
    }
    for (vfunc.operands.items, operand_regs) |op, pr| {
        if (pr == .none) continue;
        switch (vfunc.vregInfo(op.vreg).class) {
            .gp => used_gp |= pr.mask(),
            .fp => used_fp |= pr.mask(),
        }
    }
    for (edits.items) |ed| {
        switch (ed) {
            .move_reg => |m| switch (m.class) {
                .gp => used_gp |= m.dst.mask() | m.src.mask(),
                .fp => used_fp |= m.dst.mask() | m.src.mask(),
            },
            .load_spill => |l| switch (l.class) {
                .gp => used_gp |= l.dst.mask(),
                .fp => used_fp |= l.dst.mask(),
            },
            .store_spill => |s| switch (s.class) {
                .gp => used_gp |= s.src.mask(),
                .fp => used_fp |= s.src.mask(),
            },
            .remat => |r| switch (r.class) {
                .gp => used_gp |= r.dst.mask(),
                .fp => used_fp |= r.dst.mask(),
            },
        }
    }

    const final_slots = try spill_slots.toOwnedSlice(gpa);
    errdefer gpa.free(final_slots);
    const final_edits = try edits.toOwnedSlice(gpa);

    return .{
        .rpo_blocks = rpo_blocks,
        .operand_regs = operand_regs,
        .vreg_homes = vreg_homes,
        .spill_slots = final_slots,
        .num_home_slots = num_home_slots,
        .edits = final_edits,
        .before_inst = before_inst,
        .after_inst = after_inst,
        .edge_edits = edge_edits,
        .block_edge_base = block_edge_base,
        .used_callee_saved_gp = used_gp & vfunc.target.gp_callee_saved,
        .used_callee_saved_fp = used_fp & vfunc.target.fp_callee_saved,
    };
}

fn validateVFunc(vfunc: *const VFunc) AllocError!void {
    const num_vregs = vfunc.vregs.items.len;
    const num_blocks = vfunc.blocks.items.len;
    const num_insts = vfunc.insts.items.len;
    const num_ops = vfunc.operands.items.len;

    for (vfunc.blocks.items) |*blk| {
        for (blk.params.items) |v| {
            if (v == .none or v.index() >= num_vregs) return error.InvalidOperand;
        }
        for (blk.insts.items) |iid| {
            if (iid == .none or iid.index() >= num_insts) return error.InvalidOperand;
        }
        for (blk.succs.items) |edge| {
            if (edge.target == .none or edge.target.index() >= num_blocks) return error.InvalidEdge;
            const target_blk = vfunc.blockConst(edge.target);
            if (@as(u64, edge.args.start) + edge.args.len > vfunc.edge_args.items.len) return error.InvalidEdge;
            if (edge.args.len != target_blk.params.items.len) return error.InvalidEdge;
            const args = vfunc.edgeArgs(edge);
            for (args, target_blk.params.items) |a, p| {
                if (a == .none or a.index() >= num_vregs) return error.InvalidEdge;
                if (vfunc.vregInfo(a).class != vfunc.vregInfo(p).class) return error.InvalidEdge;
            }
        }
    }

    for (vfunc.insts.items) |inst| {
        if (@as(u64, inst.operands.start) + inst.operands.len > num_ops) return error.InvalidOperand;
        const ops = vfunc.operands.items[inst.operands.start .. inst.operands.start + inst.operands.len];
        var fixed_use_gp: u64 = 0;
        var fixed_use_fp: u64 = 0;
        var fixed_def_gp: u64 = 0;
        var fixed_def_fp: u64 = 0;
        var tied_uses_seen: u64 = 0;
        for (ops, 0..) |op, oi| {
            if (op.vreg == .none or op.vreg.index() >= num_vregs) return error.InvalidOperand;
            const rc = vfunc.vregInfo(op.vreg).class;
            if (inst.flags.is_terminator and op.kind != .use) return error.InvalidOperand;
            // Disallow duplicate def/early_def of the same VReg on one instruction.
            if (op.kind != .use) {
                for (ops[0..oi]) |prev| {
                    if (prev.kind != .use and prev.vreg == op.vreg) return error.InvalidOperand;
                }
            }
            switch (op.constraint) {
                .any => {},
                .fixed => |r| {
                    if (!r.isValid()) return error.InvalidOperand;
                    if ((vfunc.target.allocatableMask(rc) & r.mask()) == 0) return error.InvalidOperand;
                    if (op.kind == .use) {
                        const m = if (rc == .gp) &fixed_use_gp else &fixed_use_fp;
                        // Duplicate fixed reg is only valid if referring to the exact same VReg.
                        if ((m.* & r.mask()) != 0) {
                            var same = false;
                            for (ops) |other| {
                                if (other.kind == .use and other.constraint == .fixed and other.constraint.fixed == r and other.vreg == op.vreg) {
                                    same = true;
                                } else if (other.kind == .use and other.constraint == .fixed and other.constraint.fixed == r and other.vreg != op.vreg) {
                                    return error.InvalidOperand;
                                }
                            }
                            if (!same) return error.InvalidOperand;
                        }
                        m.* |= r.mask();
                    } else {
                        const m = if (rc == .gp) &fixed_def_gp else &fixed_def_fp;
                        if ((m.* & r.mask()) != 0) return error.InvalidOperand;
                        m.* |= r.mask();
                    }
                },
                .tied => |use_idx| {
                    if (op.kind != .def) return error.InvalidOperand;
                    if (use_idx >= ops.len or use_idx >= 64) return error.InvalidOperand;
                    const u_op = ops[use_idx];
                    if (u_op.kind != .use) return error.InvalidOperand;
                    if (vfunc.vregInfo(u_op.vreg).class != rc) return error.InvalidOperand;
                    const bit = @as(u64, 1) << @intCast(use_idx);
                    if ((tied_uses_seen & bit) != 0) return error.InvalidOperand;
                    tied_uses_seen |= bit;
                },
            }
        }
        // Check cross-operand collisions after collecting all fixed masks:
        // 1) early_def fixed reg vs fixed use reg
        // 2) tied def pointing to a fixed use whose reg collides with a fixed def
        for (ops) |op| {
            if (op.kind == .early_def and op.constraint == .fixed) {
                const r = op.constraint.fixed;
                const um = if (vfunc.vregInfo(op.vreg).class == .gp) fixed_use_gp else fixed_use_fp;
                if ((um & r.mask()) != 0) return error.InvalidOperand;
            } else if (op.kind == .def and op.constraint == .tied) {
                const u_op = ops[op.constraint.tied];
                if (u_op.constraint == .fixed) {
                    const r = u_op.constraint.fixed;
                    const dm = if (vfunc.vregInfo(op.vreg).class == .gp) fixed_def_gp else fixed_def_fp;
                    if ((dm & r.mask()) != 0) return error.InvalidOperand;
                }
            }
        }
    }
}

fn isColdNoReturnBlock(vfunc: *const VFunc, bid: MBlockId) bool {
    if (bid.index() == 0) return false;
    const mb = vfunc.blockConst(bid);
    if (mb.succs.items.len != 0) return false;
    if (mb.is_cold) return true;
    // Any 0-successor non-entry block that does not end in a normal `ret` (e.g.
    // panic call + trap/unreach) is a cold noreturn tail block on every target.
    if (mb.insts.items.len == 0) return false;
    const last = &vfunc.insts.items[mb.insts.items[mb.insts.items.len - 1].index()];
    return !last.flags.is_ret;
}

fn computeRpo(
    gpa: Allocator,
    vfunc: *const VFunc,
    rpo_out: *std.ArrayListUnmanaged(MBlockId),
    reachable: []bool,
) Allocator.Error!void {
    // Hot-loop-aware RPO: in DFS postorder, children pushed FIRST finish EARLIER and
    // land LATER after reversing into RPO. So push cold / trampoline / lower-loop-depth /
    // else-arm successors FIRST, and push hot inner-loop bodies LAST so they land
    // immediately after their loop header (fall-through hot path!).
    const Frame = struct {
        bid: MBlockId,
        ordered_start: u32,
        ordered_len: u32,
        next_idx: u32,
    };

    var postorder: std.ArrayListUnmanaged(MBlockId) = .empty;
    defer postorder.deinit(gpa);

    var ordered_succs: std.ArrayListUnmanaged(MBlockId) = .empty;
    defer ordered_succs.deinit(gpa);

    var stack: std.ArrayListUnmanaged(Frame) = .empty;
    defer stack.deinit(gpa);

    const pushOrderedSuccs = struct {
        fn push(
            alloc: Allocator,
            vf: *const VFunc,
            bid: MBlockId,
            buf: *std.ArrayListUnmanaged(MBlockId),
        ) Allocator.Error!struct { start: u32, len: u32 } {
            const succs = vf.blockConst(bid).succs.items;
            const start: u32 = @intCast(buf.items.len);
            if (succs.len == 0) return .{ .start = start, .len = 0 };

            const Ranked = struct {
                target: MBlockId,
                priority: u32,
                orig_idx: u32,
            };
            var ranked: std.ArrayListUnmanaged(Ranked) = .empty;
            defer ranked.deinit(alloc);
            try ranked.ensureTotalCapacity(alloc, succs.len);

            for (succs, 0..) |edge, si| {
                const tb = vf.blockConst(edge.target);
                // Higher priority => pushed LATER => lands EARLIER in RPO (hotter fall-through)!
                var prio: u32 = 0;
                if (!tb.is_cold and !isColdNoReturnBlock(vf, edge.target)) prio += 100_000;
                if (!tb.is_trampoline) prio += 10_000;
                prio += @as(u32, @min(tb.loop_depth, 255)) * 64;
                if (si == 0) prio += 1; // prefer `then` arm when tied
                ranked.appendAssumeCapacity(.{
                    .target = edge.target,
                    .priority = prio,
                    .orig_idx = @intCast(si),
                });
            }

            // Sort ascending by priority: lowest priority pushed first, highest pushed last!
            std.mem.sort(Ranked, ranked.items, {}, struct {
                fn lessThan(_: void, a: Ranked, b: Ranked) bool {
                    if (a.priority != b.priority) return a.priority < b.priority;
                    return a.orig_idx > b.orig_idx;
                }
            }.lessThan);

            try buf.ensureUnusedCapacity(alloc, ranked.items.len);
            for (ranked.items) |r| buf.appendAssumeCapacity(r.target);
            return .{ .start = start, .len = @intCast(ranked.items.len) };
        }
    }.push;

    reachable[0] = true;
    const root_span = try pushOrderedSuccs(gpa, vfunc, MBlockId.fromIndex(0), &ordered_succs);
    try stack.append(gpa, .{
        .bid = MBlockId.fromIndex(0),
        .ordered_start = root_span.start,
        .ordered_len = root_span.len,
        .next_idx = 0,
    });

    while (stack.items.len > 0) {
        const top = &stack.items[stack.items.len - 1];
        if (top.next_idx < top.ordered_len) {
            const target = ordered_succs.items[top.ordered_start + top.next_idx];
            top.next_idx += 1;
            if (!reachable[target.index()]) {
                reachable[target.index()] = true;
                const span = try pushOrderedSuccs(gpa, vfunc, target, &ordered_succs);
                try stack.append(gpa, .{
                    .bid = target,
                    .ordered_start = span.start,
                    .ordered_len = span.len,
                    .next_idx = 0,
                });
            }
        } else {
            const finished = stack.pop().?;
            ordered_succs.shrinkRetainingCapacity(finished.ordered_start);
            try postorder.append(gpa, finished.bid);
        }
    }

    // Emit RPO (reverse postorder). Note: we deliberately do NOT sink cold 0-succ
    // blocks to the very end of RPO before linear-scan RA, because panic blocks use
    // values from earlier loops and tail-sinking stretches their live intervals across
    // unrelated loops, increasing register pressure. DFS priority (`!isColdNoReturnBlock`)
    // already keeps hot continuations before cold panic arms locally!
    try rpo_out.ensureTotalCapacity(gpa, postorder.items.len);
    var i: usize = postorder.items.len;
    while (i > 0) {
        i -= 1;
        rpo_out.appendAssumeCapacity(postorder.items[i]);
    }
}

fn computeLiveness(
    gpa: Allocator,
    vfunc: *const VFunc,
    rpo_blocks: []const MBlockId,
    words: usize,
    live_in: []u64,
    live_out: []u64,
) Allocator.Error!void {
    const num_blocks = vfunc.blocks.items.len;
    const block_use = try gpa.alloc(u64, num_blocks * words);
    defer gpa.free(block_use);
    @memset(block_use, 0);
    const block_def = try gpa.alloc(u64, num_blocks * words);
    defer gpa.free(block_def);
    @memset(block_def, 0);

    // Compute per-block upward-exposed uses and defs (excluding block params from block_def
    // because block params are cleared specifically on incoming edges).
    for (rpo_blocks) |bid| {
        const bi = bid.index();
        const blk = vfunc.blockConst(bid);
        const u_set = block_use[bi * words .. (bi + 1) * words];
        const d_set = block_def[bi * words .. (bi + 1) * words];

        for (blk.insts.items) |iid| {
            const ops = vfunc.instOperands(iid);
            for (ops) |op| {
                if (op.kind == .use) {
                    const vi = op.vreg.index();
                    if (!testBit(d_set, vi)) setBit(u_set, vi);
                }
            }
            for (ops) |op| {
                if (op.kind != .use) {
                    setBit(d_set, op.vreg.index());
                }
            }
        }
    }

    const tmp_edge = try gpa.alloc(u64, words);
    defer gpa.free(tmp_edge);
    const new_out = try gpa.alloc(u64, words);
    defer gpa.free(new_out);

    var changed = true;
    while (changed) {
        changed = false;
        var ri: usize = rpo_blocks.len;
        while (ri > 0) {
            ri -= 1;
            const bid = rpo_blocks[ri];
            const bi = bid.index();
            const blk = vfunc.blockConst(bid);

            @memset(new_out, 0);
            for (blk.succs.items) |edge| {
                const ti = edge.target.index();
                const target_blk = vfunc.blockConst(edge.target);
                @memcpy(tmp_edge, live_in[ti * words .. (ti + 1) * words]);
                for (target_blk.params.items) |p| clearBit(tmp_edge, p.index());
                for (vfunc.edgeArgs(edge)) |a| setBit(tmp_edge, a.index());
                for (0..words) |w| new_out[w] |= tmp_edge[w];
            }

            const out_slice = live_out[bi * words .. (bi + 1) * words];
            const in_slice = live_in[bi * words .. (bi + 1) * words];
            const u_set = block_use[bi * words .. (bi + 1) * words];
            const d_set = block_def[bi * words .. (bi + 1) * words];

            for (0..words) |w| {
                const next_out = new_out[w];
                const next_in = u_set[w] | (next_out & ~d_set[w]);
                if (next_out != out_slice[w] or next_in != in_slice[w]) {
                    out_slice[w] = next_out;
                    in_slice[w] = next_in;
                    changed = true;
                }
            }
        }
    }
}

fn runSegmentedGreedyAlloc(
    gpa: Allocator,
    vfunc: *const VFunc,
    rpo_blocks: []const MBlockId,
    block_start: []const u32,
    block_end: []const u32,
    inst_pos: []const u32,
    clobbers: []const ClobberPoint,
    words: usize,
    live_in: []const u64,
    live_out: []const u64,
    split_state: *SplitState,
    spill_slots: *std.ArrayListUnmanaged(SpillSlotInfo),
) Allocator.Error!void {
    const num_vregs = vfunc.vregs.items.len;
    const num_blocks = vfunc.blocks.items.len;

    const hints = try gpa.alloc(PhysReg, num_vregs);
    defer gpa.free(hints);
    @memset(hints, .none);

    // Secondary fixed-register hint capturing the hottest `.use` fixed constraint on each
    // VReg (e.g. a parameter defined in `%rdi` and forwarded to a call/tail-call arg in `%rsi`).
    const use_hints = try gpa.alloc(PhysReg, num_vregs);
    defer gpa.free(use_hints);
    @memset(use_hints, .none);

    const use_hint_weights = try gpa.alloc(u64, num_vregs);
    defer gpa.free(use_hint_weights);
    @memset(use_hint_weights, 0);

    const extra_avoid = try gpa.alloc(u64, num_vregs);
    defer gpa.free(extra_avoid);
    @memset(extra_avoid, 0);

    const tied_uses = try gpa.alloc(VReg, num_vregs);
    defer gpa.free(tied_uses);
    @memset(tied_uses, .none);

    const coalesce_partners = try gpa.alloc(VReg, num_vregs);
    defer gpa.free(coalesce_partners);
    @memset(coalesce_partners, .none);

    const coalesce_prios = try gpa.alloc(u64, num_vregs);
    defer gpa.free(coalesce_prios);
    @memset(coalesce_prios, 0);

    const def_counts = try gpa.alloc(u32, num_vregs);
    defer gpa.free(def_counts);
    @memset(def_counts, 0);

    const remat_insts = try gpa.alloc(VInstId, num_vregs);
    defer gpa.free(remat_insts);
    @memset(remat_insts, .none);

    // Precompute incoming predecessors for every reachable block (used by split edge-cost
    // and spill-slot boundary occupancy).
    const pred_counts = try gpa.alloc(u32, num_blocks);
    defer gpa.free(pred_counts);
    @memset(pred_counts, 0);
    for (rpo_blocks) |bid| {
        for (vfunc.blockConst(bid).succs.items) |edge| {
            pred_counts[edge.target.index()] += 1;
        }
    }
    const pred_ranges = try gpa.alloc(ExtraRange, num_blocks);
    defer gpa.free(pred_ranges);
    var total_preds: u32 = 0;
    for (0..num_blocks) |bi| {
        pred_ranges[bi] = .{ .start = total_preds, .len = pred_counts[bi] };
        total_preds += pred_counts[bi];
    }
    const all_preds = try gpa.alloc(MBlockId, total_preds);
    defer gpa.free(all_preds);
    @memset(pred_counts, 0);
    for (rpo_blocks) |bid| {
        for (vfunc.blockConst(bid).succs.items) |edge| {
            const ti = edge.target.index();
            all_preds[pred_ranges[ti].start + pred_counts[ti]] = bid;
            pred_counts[ti] += 1;
        }
    }

    // Maximum intra-block call split points per basic block (caps worst-case span count
    // in huge straight-line blocks with hundreds of calls, guaranteeing linear compile time).
    const max_call_splits_per_block: usize = 16;

    // Affinity edges collected during the single RPO scan for pre-allocation phi/copy/tied
    // bundle coalescing (union-find over non-overlapping VRegs).
    var affinity_edges: std.ArrayListUnmanaged(AffinityEdge) = .empty;
    defer affinity_edges.deinit(gpa);

    // Build exact per-block (and intra-block call-partitioned) live spans for every VReg
    // in a single sparse pass over RPO blocks.
    const RawSpan = struct {
        vi: u32,
        span: BlockSpan,
    };
    var raw_spans: std.ArrayListUnmanaged(RawSpan) = .empty;
    defer raw_spans.deinit(gpa);

    const span_counts = try gpa.alloc(u32, num_vregs);
    defer gpa.free(span_counts);
    @memset(span_counts, 0);

    // Sparse per-block scratch arrays indexed by `vi`.
    const seen_stamp = try gpa.alloc(u32, num_vregs);
    defer gpa.free(seen_stamp);
    @memset(seen_stamp, 0);
    const blk_smin = try gpa.alloc(u32, num_vregs);
    defer gpa.free(blk_smin);
    const blk_smax = try gpa.alloc(u32, num_vregs);
    defer gpa.free(blk_smax);
    const blk_wsum = try gpa.alloc(u64, num_vregs);
    defer gpa.free(blk_wsum);
    const blk_is_def = try gpa.alloc(bool, num_vregs);
    defer gpa.free(blk_is_def);
    const touched_slot = try gpa.alloc(u32, num_vregs);
    defer gpa.free(touched_slot);

    var touched_vregs: std.ArrayListUnmanaged(u32) = .empty;
    defer touched_vregs.deinit(gpa);

    // Per-sub-segment weights & def flags for call-bearing blocks (only populated when a
    // block actually has >= 1 intra-block call split point!).
    var seg_weights: std.ArrayListUnmanaged([max_call_splits_per_block + 1]u64) = .empty;
    defer seg_weights.deinit(gpa);
    var seg_def_idx: std.ArrayListUnmanaged(u8) = .empty;
    defer seg_def_idx.deinit(gpa);

    const touchPos = struct {
        fn touch(
            alloc: Allocator,
            vi: u32,
            pos: u32,
            w_add: u64,
            is_def: bool,
            seg_i: usize,
            track_segs: bool,
            stamp: u32,
            stamps: []u32,
            smin: []u32,
            smax: []u32,
            wsum: []u64,
            is_defs: []bool,
            t_slot: []u32,
            touched: *std.ArrayListUnmanaged(u32),
            s_weights: *std.ArrayListUnmanaged([max_call_splits_per_block + 1]u64),
            s_def_idx: *std.ArrayListUnmanaged(u8),
        ) Allocator.Error!void {
            if (stamps[vi] != stamp) {
                stamps[vi] = stamp;
                smin[vi] = pos;
                smax[vi] = pos;
                wsum[vi] = w_add;
                is_defs[vi] = is_def;
                const slot: u32 = @intCast(touched.items.len);
                t_slot[vi] = slot;
                try touched.append(alloc, vi);
                if (track_segs) {
                    var sw: [max_call_splits_per_block + 1]u64 = @splat(0);
                    sw[seg_i] = w_add;
                    try s_weights.append(alloc, sw);
                    try s_def_idx.append(alloc, if (is_def) @intCast(seg_i) else 255);
                }
            } else {
                if (pos < smin[vi]) smin[vi] = pos;
                if (pos > smax[vi]) smax[vi] = pos;
                wsum[vi] +|= w_add;
                if (is_def) is_defs[vi] = true;
                if (track_segs) {
                    const slot = t_slot[vi];
                    s_weights.items[slot][seg_i] +|= w_add;
                    if (is_def) s_def_idx.items[slot] = @intCast(seg_i);
                }
            }
        }
    }.touch;

    const CallSplit = struct {
        pos: u32,
        mask_gp: u64,
        mask_fp: u64,
        mask_fp_wide: u64,
        avoid_gp: u64,
        avoid_fp: u64,
    };

    var clobber_cursor: usize = 0;

    for (rpo_blocks, 0..) |bid, rpo_idx| {
        const bi = bid.index();
        const blk = vfunc.blockConst(bid);
        const b_start = block_start[bi];
        const b_end = block_end[bi];
        const stamp: u32 = @intCast(rpo_idx + 1);
        const blk_w = blockWeight(vfunc, bid);
        touched_vregs.clearRetainingCapacity();
        seg_weights.clearRetainingCapacity();
        seg_def_idx.clearRetainingCapacity();

        // Advance `clobber_cursor` to the slice of `clobbers` inside `[b_start, b_end)`.
        while (clobber_cursor < clobbers.len and clobbers[clobber_cursor].pos < b_start) : (clobber_cursor += 1) {}
        var clobber_end = clobber_cursor;
        while (clobber_end < clobbers.len and clobbers[clobber_end].pos < b_end) : (clobber_end += 1) {}
        const blk_clobbers = clobbers[clobber_cursor..clobber_end];
        clobber_cursor = clobber_end;

        // Identify up to `max_call_splits_per_block` intra-block call split points in `bid`.
        // Only split on non-terminator calls with non-zero clobbers and no early_def / use+def
        // aliasing of the same VReg so fixed call-arg and return constraints stay intact.
        var call_splits: [max_call_splits_per_block]CallSplit = undefined;
        var num_call_splits: usize = 0;
        if (blk_clobbers.len > 0) {
            var ci: usize = 0;
            for (blk.insts.items) |iid| {
                if (num_call_splits >= max_call_splits_per_block) break;
                const inst = vfunc.insts.items[iid.index()];
                if (!inst.flags.is_call or inst.flags.is_terminator) continue;
                const pos = inst_pos[iid.index()];
                const clob_pos = pos + 1;
                while (ci < blk_clobbers.len and blk_clobbers[ci].pos < clob_pos) : (ci += 1) {}
                if (ci >= blk_clobbers.len or blk_clobbers[ci].pos != clob_pos) continue;
                const cp = blk_clobbers[ci];
                if ((cp.mask_gp | cp.mask_fp | cp.mask_fp_wide) == 0) continue;

                // Ensure no early_def and no VReg is both used and defined at this call.
                const ops = vfunc.instOperands(iid);
                var safe_split = true;
                for (ops) |op| {
                    if (op.kind == .early_def) {
                        safe_split = false;
                        break;
                    }
                    if (op.kind == .def) {
                        for (ops) |uop| {
                            if (uop.kind == .use and uop.vreg == op.vreg) {
                                safe_split = false;
                                break;
                            }
                        }
                        if (!safe_split) break;
                    }
                }
                if (!safe_split) continue;

                split_state.is_split_call_inst[iid.index()] = true;
                call_splits[num_call_splits] = .{
                    .pos = pos,
                    .mask_gp = cp.mask_gp,
                    .mask_fp = cp.mask_fp,
                    .mask_fp_wide = cp.mask_fp_wide,
                    .avoid_gp = cp.avoid_gp,
                    .avoid_fp = cp.avoid_fp,
                };
                num_call_splits += 1;
            }
        }
        const track_segs = num_call_splits > 0;

        if (words > 0) {
            const in_slice = live_in[bi * words .. (bi + 1) * words];
            const out_slice = live_out[bi * words .. (bi + 1) * words];
            for (0..words) |wi| {
                var bits = in_slice[wi];
                while (bits != 0) {
                    const tz: usize = @ctz(bits);
                    bits &= bits - 1;
                    const vi = wi * 64 + tz;
                    if (vi < num_vregs) {
                        try touchPos(gpa, @intCast(vi), b_start, 0, false, 0, track_segs, stamp, seen_stamp, blk_smin, blk_smax, blk_wsum, blk_is_def, touched_slot, &touched_vregs, &seg_weights, &seg_def_idx);
                    }
                }
                bits = out_slice[wi];
                while (bits != 0) {
                    const tz: usize = @ctz(bits);
                    bits &= bits - 1;
                    const vi = wi * 64 + tz;
                    if (vi < num_vregs) {
                        try touchPos(gpa, @intCast(vi), b_end - 1, 0, false, num_call_splits, track_segs, stamp, seen_stamp, blk_smin, blk_smax, blk_wsum, blk_is_def, touched_slot, &touched_vregs, &seg_weights, &seg_def_idx);
                    }
                }
            }
        }

        for (blk.params.items) |p| {
            const vi = p.index();
            def_counts[vi] +|= 1;
            try touchPos(gpa, vi, b_start, blk_w, true, 0, track_segs, stamp, seen_stamp, blk_smin, blk_smax, blk_wsum, blk_is_def, touched_slot, &touched_vregs, &seg_weights, &seg_def_idx);
        }

        var cur_seg: usize = 0;
        for (blk.insts.items) |iid| {
            const pos = inst_pos[iid.index()];
            const inst = vfunc.insts.items[iid.index()];
            const ops = vfunc.instOperands(iid);
            const is_split_call = split_state.is_split_call_inst[iid.index()];

            if (inst.flags.is_remat and
                !inst.flags.is_call and
                !inst.flags.is_terminator and
                !inst.flags.is_ret and
                inst.clobbers_gp == 0 and
                inst.clobbers_fp == 0 and
                ops.len == 1 and
                ops[0].kind == .def and
                ops[0].constraint == .any)
            {
                remat_insts[ops[0].vreg.index()] = iid;
            }
            if (inst.flags.is_move and ops.len == 2 and ops[0].kind == .def and ops[1].kind == .use) {
                const dv = ops[0].vreg;
                const sv = ops[1].vreg;
                if (dv != sv and vfunc.vregInfo(dv).class == vfunc.vregInfo(sv).class) {
                    try affinity_edges.append(gpa, .{ .u = dv.index(), .v = sv.index(), .weight = blk_w });
                    if (blk_w >= coalesce_prios[dv.index()]) {
                        coalesce_partners[dv.index()] = sv;
                        coalesce_prios[dv.index()] = blk_w;
                    }
                    if (blk_w >= coalesce_prios[sv.index()]) {
                        coalesce_partners[sv.index()] = dv;
                        coalesce_prios[sv.index()] = blk_w;
                    }
                }
            }
            var inst_fixed_use_gp: u64 = 0;
            var inst_fixed_use_fp: u64 = 0;
            const def_seg: usize = if (is_split_call) cur_seg + 1 else cur_seg;
            for (ops) |op| {
                const vi = op.vreg.index();
                switch (op.kind) {
                    .use => try touchPos(gpa, vi, pos, blk_w, false, cur_seg, track_segs, stamp, seen_stamp, blk_smin, blk_smax, blk_wsum, blk_is_def, touched_slot, &touched_vregs, &seg_weights, &seg_def_idx),
                    .early_def => {
                        def_counts[vi] +|= 1;
                        try touchPos(gpa, vi, pos, blk_w, true, cur_seg, track_segs, stamp, seen_stamp, blk_smin, blk_smax, blk_wsum, blk_is_def, touched_slot, &touched_vregs, &seg_weights, &seg_def_idx);
                        try touchPos(gpa, vi, pos + 2, 0, true, def_seg, track_segs, stamp, seen_stamp, blk_smin, blk_smax, blk_wsum, blk_is_def, touched_slot, &touched_vregs, &seg_weights, &seg_def_idx);
                    },
                    .def => {
                        def_counts[vi] +|= 1;
                        try touchPos(gpa, vi, pos + 2, blk_w, true, def_seg, track_segs, stamp, seen_stamp, blk_smin, blk_smax, blk_wsum, blk_is_def, touched_slot, &touched_vregs, &seg_weights, &seg_def_idx);
                    },
                }
                switch (op.constraint) {
                    .fixed => |r| {
                        if (op.kind == .use) {
                            if (use_hints[vi] == .none or blk_w > use_hint_weights[vi]) {
                                use_hints[vi] = r;
                                use_hint_weights[vi] = blk_w;
                            }
                            if (hints[vi] == .none) hints[vi] = r;
                            switch (vfunc.vregInfo(op.vreg).class) {
                                .gp => inst_fixed_use_gp |= r.mask(),
                                .fp => inst_fixed_use_fp |= r.mask(),
                            }
                        } else if (hints[vi] == .none) {
                            hints[vi] = r;
                        }
                    },
                    .tied => |use_idx| {
                        const u_vreg = ops[use_idx].vreg;
                        if (tied_uses[vi] == .none) tied_uses[vi] = u_vreg;
                        // Record bidirectional coalescing preference so whichever of {def, use}
                        // allocates first under priority ordering, the other coalesces with it!
                        if (u_vreg != op.vreg and vfunc.vregInfo(u_vreg).class == vfunc.vregInfo(op.vreg).class) {
                            try affinity_edges.append(gpa, .{ .u = vi, .v = u_vreg.index(), .weight = blk_w });
                            if (blk_w >= coalesce_prios[u_vreg.index()]) {
                                coalesce_partners[u_vreg.index()] = op.vreg;
                                coalesce_prios[u_vreg.index()] = blk_w;
                            }
                            if (blk_w >= coalesce_prios[vi]) {
                                coalesce_partners[vi] = u_vreg;
                                coalesce_prios[vi] = blk_w;
                            }
                        }
                    },
                    .any => {},
                }
            }
            if (is_split_call) cur_seg += 1;
            if (inst_fixed_use_gp != 0 or inst_fixed_use_fp != 0) {
                for (ops) |op| {
                    if (op.kind == .use and op.constraint != .fixed) {
                        const fm = switch (vfunc.vregInfo(op.vreg).class) {
                            .gp => inst_fixed_use_gp,
                            .fp => inst_fixed_use_fp,
                        };
                        extra_avoid[op.vreg.index()] |= fm;
                    }
                }
            }
        }

        for (blk.succs.items) |edge| {
            const target_blk = vfunc.blockConst(edge.target);
            const edge_w = loopWeight(@max(blk.loop_depth, target_blk.loop_depth));
            const is_backedge = split_state.block_rpo_idx[edge.target.index()] <= rpo_idx;
            const aff_w: u64 = if (is_backedge) edge_w *| 2 else edge_w;
            const args = vfunc.edgeArgs(edge);
            for (args, target_blk.params.items) |a, p| {
                const vi = a.index();
                try touchPos(gpa, vi, b_end - 2, blk_w, false, num_call_splits, track_segs, stamp, seen_stamp, blk_smin, blk_smax, blk_wsum, blk_is_def, touched_slot, &touched_vregs, &seg_weights, &seg_def_idx);
                if (a != p and vfunc.vregInfo(a).class == vfunc.vregInfo(p).class) {
                    try affinity_edges.append(gpa, .{
                        .u = p.index(),
                        .v = a.index(),
                        .weight = aff_w,
                        .is_backedge = is_backedge,
                    });
                    if (edge_w >= coalesce_prios[p.index()]) {
                        coalesce_partners[p.index()] = a;
                        coalesce_prios[p.index()] = edge_w;
                    }
                    if (edge_w >= coalesce_prios[a.index()]) {
                        coalesce_partners[a.index()] = p;
                        coalesce_prios[a.index()] = edge_w;
                    }
                }
            }
        }

        for (touched_vregs.items) |vi| {
            const s = blk_smin[vi];
            const e = blk_smax[vi];
            const rc = vfunc.vregs.items[vi].class;

            // Fast path: no intra-block call split points in `bid`, or VReg doesn't cross any
            // split call that clobbers its RegClass.
            var did_sub_split = false;
            if (track_segs and s < e) {
                var j_first: usize = 0;
                while (j_first < num_call_splits and s > call_splits[j_first].pos) : (j_first += 1) {}
                var j_last: usize = num_call_splits;
                while (j_last > 0 and e < call_splits[j_last - 1].pos + 2) : (j_last -= 1) {}

                if (j_first < j_last) {
                    const v_bs = vfunc.vregs.items[vi].byte_size;
                    var any_rc_clobber = false;
                    for (j_first..j_last) |cj| {
                        const cm = clobberMaskFor(rc, v_bs, call_splits[cj].mask_gp, call_splits[cj].mask_fp, call_splits[cj].mask_fp_wide);
                        if (cm != 0) {
                            any_rc_clobber = true;
                            break;
                        }
                    }
                    if (any_rc_clobber) {
                        did_sub_split = true;
                        const slot = touched_slot[vi];
                        const sw = seg_weights.items[slot];
                        const d_idx = seg_def_idx.items[slot];

                        for (j_first..j_last + 1) |j| {
                            const seg_s: u32 = if (j == j_first) s else call_splits[j - 1].pos + 2;
                            const seg_e: u32 = if (j == j_last) e else call_splits[j].pos;
                            assert(seg_s <= seg_e);
                            var seg_forb: u64 = 0;
                            var seg_avoid: u64 = 0;
                            for (blk_clobbers) |cp| {
                                if (cp.pos > seg_s and cp.pos < seg_e) {
                                    seg_forb |= clobberMaskFor(rc, v_bs, cp.mask_gp, cp.mask_fp, cp.mask_fp_wide);
                                    seg_avoid |= if (rc == .gp) cp.avoid_gp else cp.avoid_fp;
                                }
                            }
                            try raw_spans.append(gpa, .{
                                .vi = vi,
                                .span = .{
                                    .rpo_idx = @intCast(rpo_idx),
                                    .bid = bid,
                                    .start = seg_s,
                                    .end = seg_e,
                                    .use_weight = sw[j],
                                    .forb = seg_forb,
                                    .avoid = seg_avoid,
                                    .is_def_block = (d_idx == j),
                                    .is_block_first = (j == j_first),
                                    .is_block_last = (j == j_last),
                                    .is_call_bridge = false,
                                    .loc = .none,
                                },
                            });
                            span_counts[vi] += 1;

                            if (j < j_last) {
                                const cs = call_splits[j];
                                try raw_spans.append(gpa, .{
                                    .vi = vi,
                                    .span = .{
                                        .rpo_idx = @intCast(rpo_idx),
                                        .bid = bid,
                                        .start = cs.pos + 1,
                                        .end = cs.pos + 1,
                                        .use_weight = 0,
                                        .forb = clobberMaskFor(rc, v_bs, cs.mask_gp, cs.mask_fp, cs.mask_fp_wide),
                                        .avoid = if (rc == .gp) cs.avoid_gp else cs.avoid_fp,
                                        .is_def_block = false,
                                        .is_block_first = false,
                                        .is_block_last = false,
                                        .is_call_bridge = true,
                                        .loc = .none,
                                    },
                                });
                                span_counts[vi] += 1;
                            }
                        }
                    }
                }
            }

            if (!did_sub_split) {
                const v_bs = vfunc.vregs.items[vi].byte_size;
                var forb: u64 = 0;
                var avoid: u64 = 0;
                for (blk_clobbers) |cp| {
                    if (cp.pos > s and cp.pos < e) {
                        forb |= clobberMaskFor(rc, v_bs, cp.mask_gp, cp.mask_fp, cp.mask_fp_wide);
                        avoid |= if (rc == .gp) cp.avoid_gp else cp.avoid_fp;
                    }
                }
                try raw_spans.append(gpa, .{
                    .vi = vi,
                    .span = .{
                        .rpo_idx = @intCast(rpo_idx),
                        .bid = bid,
                        .start = s,
                        .end = e,
                        .use_weight = blk_wsum[vi],
                        .forb = forb,
                        .avoid = avoid,
                        .is_def_block = blk_is_def[vi],
                        .is_block_first = true,
                        .is_block_last = true,
                        .is_call_bridge = false,
                        .loc = .none,
                    },
                });
                span_counts[vi] += 1;
            }
        }
    }

    // Propagate fixed-register hints & avoid masks backward through 2-address tied uses.
    for (0..2) |_| {
        for (0..num_vregs) |vi| {
            const tu = tied_uses[vi];
            if (tu == .none) continue;
            if (hints[vi] != .none and hints[tu.index()] == .none) {
                hints[tu.index()] = hints[vi];
            }
            if (use_hints[vi] != .none and use_hints[tu.index()] == .none) {
                use_hints[tu.index()] = use_hints[vi];
            }
            extra_avoid[tu.index()] |= extra_avoid[vi];
        }
    }

    // Only allow rematerialization for true single-def vregs.
    for (0..num_vregs) |vi| {
        if (remat_insts[vi] != .none and def_counts[vi] != 1) {
            remat_insts[vi] = .none;
        }
    }

    // Bucket-sort `raw_spans` into `split_state.all_spans` grouped by VReg.
    // Because `raw_spans` was collected in increasing `(rpo_idx, start)` order, each VReg's
    // slice is automatically sorted and pairwise disjoint by `[start, end]`!
    const all_spans = try gpa.alloc(BlockSpan, raw_spans.items.len);
    split_state.all_spans = all_spans;
    var span_off: u32 = 0;
    for (0..num_vregs) |vi| {
        split_state.vreg_span_ranges[vi] = .{ .start = span_off, .len = span_counts[vi] };
        span_off += span_counts[vi];
    }
    @memset(span_counts, 0);
    for (raw_spans.items) |rs| {
        const dst_idx = split_state.vreg_span_ranges[rs.vi].start + span_counts[rs.vi];
        all_spans[dst_idx] = rs.span;
        span_counts[rs.vi] += 1;
    }

    // Build pre-allocation phi/copy/tied affinity bundles via union-find over non-overlapping
    // VRegs, so multi-step loop backedge + tied chains share strong register preferences.
    const aff_root = try gpa.alloc(u32, num_vregs);
    defer gpa.free(aff_root);
    const aff_hint = try gpa.alloc(PhysReg, num_vregs);
    defer gpa.free(aff_hint);
    const group_has_backedge = try gpa.alloc(bool, num_vregs);
    defer gpa.free(group_has_backedge);
    try buildAffinityGroups(
        gpa,
        vfunc,
        split_state,
        hints,
        affinity_edges.items,
        aff_root,
        aff_hint,
        group_has_backedge,
    );

    // Allocate independently per register class.
    inline for (.{ RegClass.gp, RegClass.fp }) |rc| {
        try allocateClass(
            gpa,
            vfunc,
            rc,
            rpo_blocks,
            inst_pos,
            words,
            live_in,
            pred_ranges,
            all_preds,
            hints,
            use_hints,
            extra_avoid,
            tied_uses,
            coalesce_partners,
            aff_root,
            aff_hint,
            group_has_backedge,
            remat_insts,
            split_state,
        );
    }

    // Phase 1.5: Assign reusable spill slots to all spilled spans (identical slot for
    // every spilled span of the same VReg, coalescing disjoint members of the same
    // affinity group onto a shared slot so loop-backedge copies become 0-inst no-ops!).
    try assignSpillSlots(
        gpa,
        vfunc,
        block_start,
        block_end,
        pred_ranges,
        all_preds,
        aff_root,
        split_state,
        spill_slots,
    );

    // Finalize `vreg_homes`, `is_split`, and `any_split`.
    var any_split = false;
    for (0..num_vregs) |vi| {
        const r = split_state.vreg_span_ranges[vi];
        if (r.len == 0) {
            split_state.vreg_homes[vi] = .none;
            split_state.is_split[vi] = false;
            continue;
        }
        const spans = all_spans[r.start .. r.start + r.len];
        const first_loc = spans[0].loc;
        var def_loc = first_loc;
        var mixed = false;
        for (spans) |sp| {
            if (sp.is_def_block) def_loc = sp.loc;
            if (!sp.loc.eql(first_loc)) mixed = true;
        }
        split_state.vreg_homes[vi] = def_loc;
        split_state.is_split[vi] = mixed;
        if (mixed) any_split = true;
    }
    split_state.any_split = any_split;
}

const AffinityEdge = struct {
    u: u32,
    v: u32,
    weight: u64,
    is_backedge: bool = false,
};

/// Groups non-interfering VRegs connected by hot block-param backedges, tied 2-address
/// operands, and explicit moves into union-find affinity bundles (capped at 32 members).
/// Every member shares `aff_hint[root]` (fixed ABI preference), `group_has_backedge[root]`
/// (whether any affinity edge in the group is a loop backedge), and dynamically shares the
/// first physical register assigned to any member of the bundle during `allocateClass`.
fn buildAffinityGroups(
    gpa: Allocator,
    vfunc: *const VFunc,
    split_state: *const SplitState,
    hints: []const PhysReg,
    edges_in: []AffinityEdge,
    aff_root_out: []u32,
    aff_hint_out: []PhysReg,
    group_has_backedge_out: []bool,
) Allocator.Error!void {
    const num_vregs = vfunc.vregs.items.len;
    for (0..num_vregs) |vi| {
        aff_root_out[vi] = @intCast(vi);
        aff_hint_out[vi] = hints[vi];
        group_has_backedge_out[vi] = false;
    }
    if (edges_in.len == 0) return;

    const uf_size = try gpa.alloc(u16, num_vregs);
    defer gpa.free(uf_size);
    @memset(uf_size, 1);

    const uf_forb = try gpa.alloc(u64, num_vregs);
    defer gpa.free(uf_forb);
    for (0..num_vregs) |vi| {
        const r = split_state.vreg_span_ranges[vi];
        var f: u64 = 0;
        for (split_state.all_spans[r.start .. r.start + r.len]) |sp| f |= sp.forb;
        uf_forb[vi] = f;
    }

    // Process hottest affinity edges first (loop backedges -> inner-loop tied chains -> outer copies).
    std.mem.sort(AffinityEdge, edges_in, {}, struct {
        fn lessThan(_: void, a: AffinityEdge, b: AffinityEdge) bool {
            if (a.weight != b.weight) return a.weight > b.weight;
            if (a.u != b.u) return a.u < b.u;
            return a.v < b.v;
        }
    }.lessThan);

    const max_group_size: u16 = 32;
    for (edges_in) |e| {
        if (e.u == e.v) continue;
        const ru = ufFind(aff_root_out, e.u);
        const rv = ufFind(aff_root_out, e.v);
        if (ru == rv) {
            if (e.is_backedge) group_has_backedge_out[ru] = true;
            continue;
        }
        if (uf_size[ru] + uf_size[rv] > max_group_size) continue;
        const r_u = split_state.vreg_span_ranges[e.u];
        const r_v = split_state.vreg_span_ranges[e.v];
        if (r_u.len == 0 or r_v.len == 0) continue;

        const rc = vfunc.vregs.items[e.u].class;
        const comb_forb = uf_forb[ru] | uf_forb[rv];
        if ((vfunc.target.allocatableMask(rc) & ~comb_forb) == 0) continue;

        // Do not merge VRegs whose live ranges directly overlap (they can never share a register).
        if (blockSpansOverlap(
            split_state.all_spans[r_u.start .. r_u.start + r_u.len],
            split_state.all_spans[r_v.start .. r_v.start + r_v.len],
        )) continue;

        // Union by size so `ufFind` stays flat.
        const keep = if (uf_size[ru] >= uf_size[rv]) ru else rv;
        const drop = if (keep == ru) rv else ru;
        aff_root_out[drop] = keep;
        uf_size[keep] += uf_size[drop];
        uf_forb[keep] = comb_forb;
        group_has_backedge_out[keep] = group_has_backedge_out[keep] or group_has_backedge_out[drop] or e.is_backedge;
        if (aff_hint_out[keep] == .none and aff_hint_out[drop] != .none) {
            aff_hint_out[keep] = aff_hint_out[drop];
        }
    }

    // Flatten every entry directly to its canonical root for O(1) lookup in `allocateClass`.
    for (0..num_vregs) |vi| {
        aff_root_out[vi] = ufFind(aff_root_out, @intCast(vi));
    }
}

fn ufFind(parent: []u32, x0: u32) u32 {
    var x = x0;
    while (parent[x] != x) {
        parent[x] = parent[parent[x]];
        x = parent[x];
    }
    return x;
}

fn blockSpansOverlap(a: []const BlockSpan, b: []const BlockSpan) bool {
    if (a.len == 0 or b.len == 0) return false;
    if (a[a.len - 1].end < b[0].start or b[b.len - 1].end < a[0].start) return false;
    var i: usize = 0;
    var j: usize = 0;
    while (i < a.len and j < b.len) {
        if (a[i].end < b[j].start) {
            i += 1;
        } else if (b[j].end < a[i].start) {
            j += 1;
        } else {
            return true;
        }
    }
    return false;
}

const MaxBundleHeap = struct {
    items: std.ArrayListUnmanaged(Bundle) = .empty,

    fn deinit(self: *MaxBundleHeap, gpa: Allocator) void {
        for (self.items.items) |b| {
            gpa.free(b.span_indices);
            gpa.free(b.segs);
        }
        self.items.deinit(gpa);
    }

    fn pushAssumeCapacity(self: *MaxBundleHeap, b: Bundle) void {
        self.items.appendAssumeCapacity(b);
        var idx = self.items.items.len - 1;
        while (idx > 0) {
            const parent = (idx - 1) / 2;
            if (bundleHigherPrio(self.items.items[idx], self.items.items[parent])) {
                const tmp = self.items.items[parent];
                self.items.items[parent] = self.items.items[idx];
                self.items.items[idx] = tmp;
                idx = parent;
            } else break;
        }
    }

    fn pop(self: *MaxBundleHeap) ?Bundle {
        if (self.items.items.len == 0) return null;
        const top = self.items.items[0];
        const last = self.items.pop().?;
        if (self.items.items.len > 0) {
            self.items.items[0] = last;
            var idx: usize = 0;
            const n = self.items.items.len;
            while (true) {
                const left = idx * 2 + 1;
                const right = left + 1;
                var best = idx;
                if (left < n and bundleHigherPrio(self.items.items[left], self.items.items[best])) best = left;
                if (right < n and bundleHigherPrio(self.items.items[right], self.items.items[best])) best = right;
                if (best == idx) break;
                const tmp = self.items.items[best];
                self.items.items[best] = self.items.items[idx];
                self.items.items[idx] = tmp;
                idx = best;
            }
        }
        return top;
    }
};

fn bundleHigherPrio(a: Bundle, b: Bundle) bool {
    if (a.heap_prio != b.heap_prio) return a.heap_prio > b.heap_prio;
    if (a.heap_len != b.heap_len) return a.heap_len > b.heap_len;
    if (a.group_key != b.group_key) return a.group_key < b.group_key;
    if (a.total_len != b.total_len) return a.total_len > b.total_len;
    const as = if (a.segs.len > 0) a.segs[0].start else 0;
    const bs = if (b.segs.len > 0) b.segs[0].start else 0;
    if (as != bs) return as < bs;
    return a.vreg.index() < b.vreg.index();
}

inline fn bundleDensity(prio_weight: u64, total_len: u32) u64 {
    if (prio_weight == 0) return 0;
    const len: u64 = @max(@as(u64, total_len), 1);
    return (prio_weight *| 64) / len;
}

fn makeBundle(
    gpa: Allocator,
    vreg: VReg,
    span_indices: []u32,
    all_spans: []const BlockSpan,
    extra_avoid: u64,
    is_remat: bool,
    splits_done: u8,
    evictions: u8,
) Allocator.Error!Bundle {
    var segs_list: std.ArrayListUnmanaged(LiveSeg) = .empty;
    errdefer segs_list.deinit(gpa);
    try segs_list.ensureTotalCapacity(gpa, span_indices.len);

    var weight: u64 = 0;
    var forb: u64 = 0;
    var avoid: u64 = extra_avoid;
    for (span_indices) |si| {
        const sp = all_spans[si];
        weight +|= sp.use_weight;
        forb |= sp.forb;
        avoid |= sp.avoid;
        appendCoalescedSegAssumeCapacity(&segs_list, sp.start, sp.end);
    }

    var total_len: u32 = 0;
    for (segs_list.items) |sg| {
        total_len +|= sg.end - sg.start + 1;
    }

    const prio_weight: u64 = if (is_remat and weight > 0) @max(1, weight / 8) else weight;
    const segs = try segs_list.toOwnedSlice(gpa);

    return .{
        .vreg = vreg,
        .span_indices = span_indices,
        .segs = segs,
        .weight = weight,
        .prio_weight = prio_weight,
        .heap_prio = prio_weight,
        .heap_len = total_len,
        .group_key = std.math.maxInt(u32),
        .density = bundleDensity(prio_weight, total_len),
        .total_len = total_len,
        .forb = forb,
        .avoid = avoid,
        .splits_done = splits_done,
        .evictions = evictions,
    };
}

fn appendCoalescedSegAssumeCapacity(list: *std.ArrayListUnmanaged(LiveSeg), start: u32, end: u32) void {
    if (list.items.len > 0) {
        const last = &list.items[list.items.len - 1];
        if (start <= last.end +| 1) {
            if (end > last.end) last.end = end;
            return;
        }
    }
    list.appendAssumeCapacity(.{ .start = start, .end = end });
}

fn segmentsOverlap(a: []const LiveSeg, b: []const LiveSeg) bool {
    if (a.len == 0 or b.len == 0) return false;
    if (a[a.len - 1].end < b[0].start or b[b.len - 1].end < a[0].start) return false;

    // Binary search `a` for the first segment with `end >= b[0].start`.
    var i: usize = 0;
    var hi: usize = a.len;
    while (i < hi) {
        const mid = i + (hi - i) / 2;
        if (a[mid].end < b[0].start) {
            i = mid + 1;
        } else {
            hi = mid;
        }
    }

    var j: usize = 0;
    while (i < a.len and j < b.len) {
        if (a[i].end < b[j].start) {
            i += 1;
        } else if (b[j].end < a[i].start) {
            j += 1;
        } else {
            return true;
        }
    }
    return false;
}

fn regOverlapsRange(occ: []const LiveSeg, start: u32, end: u32) bool {
    if (occ.len == 0) return false;
    if (occ[occ.len - 1].end < start or end < occ[0].start) return false;
    var lo: usize = 0;
    var hi: usize = occ.len;
    while (lo < hi) {
        const mid = lo + (hi - lo) / 2;
        if (occ[mid].end < start) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    return lo < occ.len and occ[lo].start <= end;
}

fn insertSegsSorted(
    gpa: Allocator,
    occ: *std.ArrayListUnmanaged(LiveSeg),
    add: []const LiveSeg,
    scratch: *std.ArrayListUnmanaged(LiveSeg),
) Allocator.Error!void {
    if (add.len == 0) return;
    // Fast path: all added segments lie strictly after existing segments.
    if (occ.items.len == 0 or add[0].start > occ.items[occ.items.len - 1].end +| 1) {
        try occ.appendSlice(gpa, add);
        return;
    }

    scratch.clearRetainingCapacity();
    try scratch.ensureTotalCapacity(gpa, occ.items.len + add.len);
    var i: usize = 0;
    var j: usize = 0;
    while (i < occ.items.len and j < add.len) {
        if (occ.items[i].start <= add[j].start) {
            appendCoalescedSegAssumeCapacity(scratch, occ.items[i].start, occ.items[i].end);
            i += 1;
        } else {
            appendCoalescedSegAssumeCapacity(scratch, add[j].start, add[j].end);
            j += 1;
        }
    }
    while (i < occ.items.len) : (i += 1) {
        appendCoalescedSegAssumeCapacity(scratch, occ.items[i].start, occ.items[i].end);
    }
    while (j < add.len) : (j += 1) {
        appendCoalescedSegAssumeCapacity(scratch, add[j].start, add[j].end);
    }
    occ.clearRetainingCapacity();
    try occ.appendSlice(gpa, scratch.items);
}

fn splitEdgeWeight(
    vfunc: *const VFunc,
    u: MBlockId,
    v: MBlockId,
    pred_ranges: []const ExtraRange,
    block_rpo_idx: []const u32,
) u64 {
    const ub = vfunc.blockConst(u);
    const vb = vfunc.blockConst(v);
    if (ub.is_cold or vb.is_cold or isColdNoReturnBlock(vfunc, u) or isColdNoReturnBlock(vfunc, v)) {
        return 1;
    }
    const base = loopWeight(@min(ub.loop_depth, vb.loop_depth));
    // Loop backedges execute every iteration — keep full weight (never split across backedges cheaply!).
    if (block_rpo_idx[v.index()] <= block_rpo_idx[u.index()]) {
        return base;
    }
    if (ub.succs.items.len > 1 or pred_ranges[v.index()].len > 1) {
        return @max(1, base / 2);
    }
    return base;
}

/// Reusable O(1)-reset stamp tables for `computeSplitEdgeCost` (handles both intra-block
/// sub-span transitions and inter-block CFG edges accurately).
const SplitCostScratch = struct {
    in_cur_span: []u32,
    in_a_span: []u32,
    blk_first_stamp: []u32,
    blk_first_span: []u32,
    blk_last_stamp: []u32,
    blk_last_span: []u32,
    cur_gen: u32 = 0,
    a_gen: u32 = 0,

    fn init(gpa: Allocator, num_spans: usize, num_blocks: usize) Allocator.Error!SplitCostScratch {
        const in_cur_span = try gpa.alloc(u32, num_spans);
        errdefer gpa.free(in_cur_span);
        @memset(in_cur_span, 0);
        const in_a_span = try gpa.alloc(u32, num_spans);
        errdefer gpa.free(in_a_span);
        @memset(in_a_span, 0);
        const blk_first_stamp = try gpa.alloc(u32, num_blocks);
        errdefer gpa.free(blk_first_stamp);
        @memset(blk_first_stamp, 0);
        const blk_first_span = try gpa.alloc(u32, num_blocks);
        errdefer gpa.free(blk_first_span);
        const blk_last_stamp = try gpa.alloc(u32, num_blocks);
        errdefer gpa.free(blk_last_stamp);
        @memset(blk_last_stamp, 0);
        const blk_last_span = try gpa.alloc(u32, num_blocks);
        errdefer gpa.free(blk_last_span);
        return .{
            .in_cur_span = in_cur_span,
            .in_a_span = in_a_span,
            .blk_first_stamp = blk_first_stamp,
            .blk_first_span = blk_first_span,
            .blk_last_stamp = blk_last_stamp,
            .blk_last_span = blk_last_span,
        };
    }

    fn deinit(self: *SplitCostScratch, gpa: Allocator) void {
        gpa.free(self.in_cur_span);
        gpa.free(self.in_a_span);
        gpa.free(self.blk_first_stamp);
        gpa.free(self.blk_first_span);
        gpa.free(self.blk_last_stamp);
        gpa.free(self.blk_last_span);
    }

    fn beginBundle(self: *SplitCostScratch, span_indices: []const u32, all_spans: []const BlockSpan) void {
        self.cur_gen +%= 1;
        if (self.cur_gen == 0) {
            @memset(self.in_cur_span, 0);
            @memset(self.blk_first_stamp, 0);
            @memset(self.blk_last_stamp, 0);
            self.cur_gen = 1;
        }
        const g = self.cur_gen;
        for (span_indices) |si| {
            self.in_cur_span[si] = g;
            const sp = all_spans[si];
            const bi = sp.bid.index();
            if (sp.is_block_first) {
                self.blk_first_stamp[bi] = g;
                self.blk_first_span[bi] = si;
            }
            if (sp.is_block_last) {
                self.blk_last_stamp[bi] = g;
                self.blk_last_span[bi] = si;
            }
        }
    }

    fn nextSetA(self: *SplitCostScratch) u32 {
        self.a_gen +%= 1;
        if (self.a_gen == 0) {
            @memset(self.in_a_span, 0);
            self.a_gen = 1;
        }
        return self.a_gen;
    }
};

/// Computes the weighted transition cost of separating `set_a` from `cur \ set_a`,
/// summing BOTH intra-block adjacent sub-span cuts (e.g. pre-call <-> call-bridge <-> post-call)
/// and inter-block CFG live-through edge cuts.
fn computeSplitEdgeCost(
    vfunc: *const VFunc,
    vreg: VReg,
    set_a: []const u32,
    all_spans: []const BlockSpan,
    words: usize,
    live_in: []const u64,
    pred_ranges: []const ExtraRange,
    all_preds: []const MBlockId,
    block_rpo_idx: []const u32,
    sc: *SplitCostScratch,
) u64 {
    const vi = vreg.index();
    const cur_stamp = sc.cur_gen;
    const a_stamp = sc.nextSetA();
    for (set_a) |si| {
        sc.in_a_span[si] = a_stamp;
    }

    var cost: u64 = 0;
    for (set_a) |si| {
        const sp = all_spans[si];
        const u = sp.bid;
        const ui = u.index();

        // 1. Intra-block adjacent sub-spans `(si -> si + 1)` and `(si - 1 -> si)`.
        if (!sp.is_block_last) {
            const next_si = si + 1;
            if (sc.in_cur_span[next_si] == cur_stamp and sc.in_a_span[next_si] != a_stamp) {
                cost +|= blockWeight(vfunc, u);
            }
        }
        if (!sp.is_block_first) {
            const prev_si = si - 1;
            if (sc.in_cur_span[prev_si] == cur_stamp and sc.in_a_span[prev_si] != a_stamp) {
                cost +|= blockWeight(vfunc, u);
            }
        }

        if (words == 0) continue;

        // 2. Inter-block outgoing edges `u -> v` (only from the LAST sub-span of `u` to the FIRST of `v`).
        if (sp.is_block_last) {
            for (vfunc.blockConst(u).succs.items) |edge| {
                const v = edge.target;
                const tv = v.index();
                if (sc.blk_first_stamp[tv] == cur_stamp) {
                    const t_si = sc.blk_first_span[tv];
                    if (sc.in_a_span[t_si] != a_stamp) {
                        const succ_in = live_in[tv * words .. (tv + 1) * words];
                        if (testBit(succ_in, vi) and !isBlockParam(vfunc.blockConst(v), vreg)) {
                            cost +|= splitEdgeWeight(vfunc, u, v, pred_ranges, block_rpo_idx);
                        }
                    }
                }
            }
        }

        // 3. Inter-block incoming edges `p -> u` (only into the FIRST sub-span of `u` from the LAST of `p`).
        if (sp.is_block_first) {
            const u_in = live_in[ui * words .. (ui + 1) * words];
            if (testBit(u_in, vi) and !isBlockParam(vfunc.blockConst(u), vreg)) {
                const pr = pred_ranges[ui];
                for (all_preds[pr.start .. pr.start + pr.len]) |p| {
                    const pi = p.index();
                    if (sc.blk_last_stamp[pi] == cur_stamp) {
                        const p_si = sc.blk_last_span[pi];
                        if (sc.in_a_span[p_si] != a_stamp) {
                            cost +|= splitEdgeWeight(vfunc, p, u, pred_ranges, block_rpo_idx);
                        }
                    }
                }
            }
        }
    }
    return cost;
}

fn findPreferredRegForVReg(
    v: VReg,
    split_state: *const SplitState,
    first_rpo: u32,
) PhysReg {
    if (v == .none) return .none;
    const r = split_state.vreg_span_ranges[v.index()];
    if (r.len == 0) return .none;
    const spans = split_state.all_spans[r.start .. r.start + r.len];
    // Prefer the partner's location at the closest block to `first_rpo`, or any assigned reg.
    var fallback: PhysReg = .none;
    for (spans) |sp| {
        if (sp.loc == .reg) {
            if (sp.rpo_idx >= first_rpo) return sp.loc.reg;
            fallback = sp.loc.reg;
        }
    }
    return fallback;
}

const TermCap = struct {
    iid: VInstId = .none,
    pos: u32 = 0,
    max_lt: u8 = 255,
    lt_count: u8 = 0,
};

fn isUseOfInst(vfunc: *const VFunc, iid: VInstId, v: VReg) bool {
    for (vfunc.instOperands(iid)) |op| {
        if (op.kind == .use and op.vreg == v) return true;
    }
    return false;
}

fn spanBlockedByTermCap(
    vfunc: *const VFunc,
    term_caps: []const TermCap,
    sp: BlockSpan,
    v: VReg,
) bool {
    const tc = term_caps[sp.bid.index()];
    if (tc.iid == .none) return false;
    if (sp.end <= tc.pos) return false;
    if (isUseOfInst(vfunc, tc.iid, v)) return false;
    return tc.lt_count >= tc.max_lt;
}

fn recordSpansOnTermCaps(
    vfunc: *const VFunc,
    term_caps: []TermCap,
    all_spans: []const BlockSpan,
    span_indices: []const u32,
    v: VReg,
) void {
    for (span_indices) |si| {
        const sp = all_spans[si];
        const tc = &term_caps[sp.bid.index()];
        if (tc.iid == .none) continue;
        if (sp.end <= tc.pos) continue;
        if (isUseOfInst(vfunc, tc.iid, v)) continue;
        tc.lt_count +|= 1;
    }
}

fn unrecordSpansOnTermCaps(
    vfunc: *const VFunc,
    term_caps: []TermCap,
    all_spans: []const BlockSpan,
    span_indices: []const u32,
    v: VReg,
) void {
    for (span_indices) |si| {
        const sp = all_spans[si];
        const tc = &term_caps[sp.bid.index()];
        if (tc.iid == .none) continue;
        if (sp.end <= tc.pos) continue;
        if (isUseOfInst(vfunc, tc.iid, v)) continue;
        assert(tc.lt_count > 0);
        tc.lt_count -= 1;
    }
}

/// Tracks a single live register assignment for bounded eviction/recoloring.
/// Ownership invariant: while `alive == true`, `span_indices` and `segs` are owned by this
/// record and `reg_occ[reg]` contains the exact union of all alive records in `reg_recs[reg]`.
/// Upon eviction, `alive` becomes `false` and ownership transfers back to a re-enqueued `Bundle`.
const AssignedRecord = struct {
    vreg: VReg,
    reg: PhysReg,
    weight: u64,
    prio_weight: u64,
    density: u64,
    total_len: u32,
    forb: u64,
    avoid: u64,
    span_indices: []u32,
    segs: []LiveSeg,
    splits_done: u8,
    evictions: u8,
    alive: bool,
};

fn allocateClass(
    gpa: Allocator,
    vfunc: *const VFunc,
    rc: RegClass,
    rpo_blocks: []const MBlockId,
    inst_pos: []const u32,
    words: usize,
    live_in: []const u64,
    pred_ranges: []const ExtraRange,
    all_preds: []const MBlockId,
    hints: []const PhysReg,
    use_hints: []const PhysReg,
    extra_avoid: []const u64,
    tied_uses: []const VReg,
    coalesce_partners: []const VReg,
    aff_root: []const u32,
    aff_hint: []const PhysReg,
    group_has_backedge: []const bool,
    remat_insts: []const VInstId,
    split_state: *SplitState,
) Allocator.Error!void {
    const num_blocks = vfunc.blocks.items.len;
    const num_vregs = vfunc.vregs.items.len;
    const all_spans = split_state.all_spans;

    const allocatable = vfunc.target.allocatableMask(rc);
    const allocatable_count: u8 = @intCast(@popCount(allocatable));

    // Identify caller-saved GP registers that carry incoming entry arguments whose live
    // ranges actually cross a call/clobber point. Preferring other caller-saved GP regs for
    // non-loop temporaries avoids clobbering those entry-arg regs on the fast path — unlocking
    // push-free/copy-free cold-call and cold-rejoining shrink-wrapping (e.g. PG
    // `ResourceOwnerRemember`, `AllocSetFree`) without adding REX prefixes in call-free or
    // non-crossing functions.
    var entry_arg_gp_mask: u64 = 0;
    if (rc == .gp and rpo_blocks.len >= 2) {
        const eblk = vfunc.blockConst(rpo_blocks[0]);
        if (eblk.insts.items.len > 0) {
            const first_iid = eblk.insts.items[0];
            const first_inst = vfunc.insts.items[first_iid.index()];
            if (!first_inst.flags.is_call and !first_inst.flags.is_terminator and first_inst.clobbers_gp == 0) {
                const ops = vfunc.instOperands(first_iid);
                var all_fixed_defs = ops.len > 0;
                var mask: u64 = 0;
                for (ops) |op| {
                    if (op.kind != .def or op.constraint != .fixed) {
                        all_fixed_defs = false;
                        break;
                    }
                    if (vfunc.vregInfo(op.vreg).class != .gp) continue;
                    const pm = op.constraint.fixed.mask();
                    if ((pm & vfunc.target.gp_caller_saved) == 0) continue;
                    // Filter to entry-arg VRegs that actually cross a call/clobber point.
                    const vr = split_state.vreg_span_ranges[op.vreg.index()];
                    var crosses_clobber = false;
                    for (all_spans[vr.start .. vr.start + vr.len]) |sp| {
                        if (sp.is_call_bridge or (sp.forb & pm) != 0) {
                            crosses_clobber = true;
                            break;
                        }
                    }
                    if (crosses_clobber) mask |= pm;
                }
                if (all_fixed_defs) entry_arg_gp_mask = mask;
            }
        }
    }

    // Precompute live-through register caps for multi-use terminators (`k >= 2` distinct
    // uses in class `rc`). Since terminators cannot emit after_inst restores, at most
    // `allocatable_count - (k - 1)` non-use live-through VRegs may hold registers across
    // the terminator so legalization always has >= `k - 1` free regs + 1 scratch reg.
    const term_caps = try gpa.alloc(TermCap, num_blocks);
    defer gpa.free(term_caps);
    @memset(term_caps, .{});
    for (rpo_blocks) |bid| {
        const blk = vfunc.blockConst(bid);
        if (blk.insts.items.len == 0) continue;
        const last_iid = blk.insts.items[blk.insts.items.len - 1];
        const last_inst = vfunc.insts.items[last_iid.index()];
        if (!last_inst.flags.is_terminator) continue;
        const ops = vfunc.instOperands(last_iid);
        var distinct_uses: u8 = 0;
        for (ops, 0..) |op, oi| {
            if (op.kind != .use or vfunc.vregInfo(op.vreg).class != rc) continue;
            var dup = false;
            for (ops[0..oi]) |prev| {
                if (prev.kind == .use and prev.vreg == op.vreg) {
                    dup = true;
                    break;
                }
            }
            if (!dup) distinct_uses +|= 1;
        }
        if (distinct_uses >= 2) {
            const need: u8 = distinct_uses - 1;
            term_caps[bid.index()] = .{
                .iid = last_iid,
                .pos = inst_pos[last_iid.index()],
                .max_lt = if (allocatable_count > need) allocatable_count - need else 0,
                .lt_count = 0,
            };
        }
    }

    var heap: MaxBundleHeap = .{};
    defer heap.deinit(gpa);

    // Per-affinity-group remaining heap bundle count and bounding live interval
    // `[group_min_pos, group_max_pos]`. Used in Step 1b so an unrelated inner-loop
    // bundle (e.g. a sibling loop accumulator) avoids stealing a register already
    // claimed by an overlapping affinity group that still has unallocated members
    // (e.g. an outer-loop accumulator shared with another inner loop).
    const group_remaining = try gpa.alloc(u32, num_vregs);
    defer gpa.free(group_remaining);
    @memset(group_remaining, 0);
    const group_min_pos = try gpa.alloc(u32, num_vregs);
    defer gpa.free(group_min_pos);
    @memset(group_min_pos, std.math.maxInt(u32));
    const group_max_pos = try gpa.alloc(u32, num_vregs);
    defer gpa.free(group_max_pos);
    @memset(group_max_pos, 0);
    const group_first_bid = try gpa.alloc(MBlockId, num_vregs);
    defer gpa.free(group_first_bid);
    @memset(group_first_bid, .none);
    const group_multi_block = try gpa.alloc(bool, num_vregs);
    defer gpa.free(group_multi_block);
    @memset(group_multi_block, false);
    const group_max_prio = try gpa.alloc(u64, num_vregs);
    defer gpa.free(group_max_prio);
    @memset(group_max_prio, 0);
    const group_total_len = try gpa.alloc(u32, num_vregs);
    defer gpa.free(group_total_len);
    @memset(group_total_len, 0);

    // Stage initial bundles first so backedge affinity groups can compute their unified
    // `(group_max_prio, group_total_len)` heap ordering before pushing into `heap`.
    // Why: In high-pressure loops (e.g. ChaCha20/BLAKE3 16-word state), individual `s_in`
    // and `s_out` segments have skewed lengths and exit-use weights; unifying heap priority
    // and clustering by `group_key = root` pops every member of a loop-carried chain
    // consecutively so the whole chain either claims ONE register or spills cleanly together.
    var init_bundles: std.ArrayListUnmanaged(Bundle) = .empty;
    defer {
        for (init_bundles.items) |b| {
            gpa.free(b.span_indices);
            gpa.free(b.segs);
        }
        init_bundles.deinit(gpa);
    }

    var num_vregs_in_class: u32 = 0;
    for (vfunc.vregs.items, 0..) |info, vi| {
        if (info.class != rc) continue;
        const r = split_state.vreg_span_ranges[vi];
        if (r.len == 0) continue;
        num_vregs_in_class += 1;

        try init_bundles.ensureUnusedCapacity(gpa, 1);
        const span_indices = try gpa.alloc(u32, r.len);
        errdefer gpa.free(span_indices);
        for (0..r.len) |k| span_indices[k] = r.start + @as(u32, @intCast(k));

        const b = try makeBundle(
            gpa,
            VReg.fromIndex(@intCast(vi)),
            span_indices,
            all_spans,
            extra_avoid[vi],
            remat_insts[vi] != .none,
            0,
            0,
        );
        const g_root = aff_root[vi];
        group_remaining[g_root] += 1;
        if (b.segs.len > 0) {
            group_min_pos[g_root] = @min(group_min_pos[g_root], b.segs[0].start);
            group_max_pos[g_root] = @max(group_max_pos[g_root], b.segs[b.segs.len - 1].end);
        }
        if (b.prio_weight > group_max_prio[g_root]) group_max_prio[g_root] = b.prio_weight;
        group_total_len[g_root] +|= b.total_len;
        if (!group_multi_block[g_root]) {
            for (span_indices) |si| {
                const sbid = all_spans[si].bid;
                if (group_first_bid[g_root] == .none) {
                    group_first_bid[g_root] = sbid;
                } else if (group_first_bid[g_root] != sbid) {
                    group_multi_block[g_root] = true;
                    break;
                }
            }
        }
        init_bundles.appendAssumeCapacity(b);
    }

    try heap.items.ensureUnusedCapacity(gpa, init_bundles.items.len);
    for (init_bundles.items) |*b| {
        const g_root = aff_root[b.vreg.index()];
        if (group_has_backedge[g_root] and remat_insts[b.vreg.index()] == .none) {
            b.heap_prio = group_max_prio[g_root];
            b.heap_len = group_total_len[g_root];
            b.group_key = g_root;
        }
        heap.pushAssumeCapacity(b.*);
    }
    // Ownership of all staged bundles transferred into `heap`.
    init_bundles.clearRetainingCapacity();

    // Dynamic preferred register per affinity group (updated as members are allocated),
    // plus the most recent affinity group root owning each physical register.
    const group_reg = try gpa.alloc(PhysReg, num_vregs);
    defer gpa.free(group_reg);
    @memset(group_reg, .none);
    const NONE_GROUP: u32 = std.math.maxInt(u32);
    var reg_group_owner: [64]u32 = @splat(NONE_GROUP);

    const caller_saved = vfunc.target.callerSavedMask(rc);
    const callee_saved = vfunc.target.calleeSavedMask(rc);

    var reg_occ: [64]std.ArrayListUnmanaged(LiveSeg) = @splat(.empty);
    defer for (&reg_occ) |*l| l.deinit(gpa);

    // Per-register sorted live segments of VRegs that have a direct `.use` fixed constraint
    // on that register. Used during allocation to avoid stealing an overlapping call/tail-call
    // operand's target register (preventing domino shuffles like `rdi -> rax -> rsi`).
    // Tracks `prefix_max_end` for O(log N) overlap pruning and `span_idx` to skip spans
    // that have already been assigned or spilled.
    const HintSeg = struct {
        start: u32,
        end: u32,
        prefix_max_end: u32 = 0,
        vreg: u32,
        span_idx: u32,
    };
    var use_hint_occ: [64]std.ArrayListUnmanaged(HintSeg) = @splat(.empty);
    defer for (&use_hint_occ) |*l| l.deinit(gpa);
    for (0..num_vregs) |vi| {
        if (vfunc.vregs.items[vi].class != rc) continue;
        const ur = use_hints[vi];
        if (ur == .none or (allocatable & ur.mask()) == 0) continue;
        const sp_range = split_state.vreg_span_ranges[vi];
        if (sp_range.len == 0) continue;
        const list = &use_hint_occ[ur.index()];
        for (all_spans[sp_range.start .. sp_range.start + sp_range.len], 0..) |sp, offset| {
            // Skip spans whose `forb` already forbids `ur` so unallocatable hints never
            // steer unrelated neighbors away from a usable register.
            if ((sp.forb & ur.mask()) != 0) continue;
            try list.append(gpa, .{
                .start = sp.start,
                .end = sp.end,
                .vreg = @intCast(vi),
                .span_idx = sp_range.start + @as(u32, @intCast(offset)),
            });
        }
    }
    for (&use_hint_occ) |*list| {
        if (list.items.len == 0) continue;
        if (list.items.len > 1) {
            std.mem.sort(HintSeg, list.items, {}, struct {
                fn lessThan(_: void, a: HintSeg, b: HintSeg) bool {
                    return a.start < b.start;
                }
            }.lessThan);
        }
        var run_max: u32 = 0;
        for (list.items) |*hs| {
            if (hs.end > run_max) run_max = hs.end;
            hs.prefix_max_end = run_max;
        }
    }

    var assigned: std.ArrayListUnmanaged(AssignedRecord) = .empty;
    defer {
        for (assigned.items) |rec| {
            if (rec.span_indices.len > 0) gpa.free(rec.span_indices);
            if (rec.segs.len > 0) gpa.free(rec.segs);
        }
        assigned.deinit(gpa);
    }

    var reg_recs: [64]std.ArrayListUnmanaged(u32) = @splat(.empty);
    defer for (&reg_recs) |*l| l.deinit(gpa);

    var seg_scratch: std.ArrayListUnmanaged(LiveSeg) = .empty;
    defer seg_scratch.deinit(gpa);

    var fit_buf: std.ArrayListUnmanaged(u32) = .empty;
    defer fit_buf.deinit(gpa);
    var rest_buf: std.ArrayListUnmanaged(u32) = .empty;
    defer rest_buf.deinit(gpa);
    var best_fit_buf: std.ArrayListUnmanaged(u32) = .empty;
    defer best_fit_buf.deinit(gpa);
    var best_rest_buf: std.ArrayListUnmanaged(u32) = .empty;
    defer best_rest_buf.deinit(gpa);
    var evict_cands: std.ArrayListUnmanaged(u32) = .empty;
    defer evict_cands.deinit(gpa);
    var best_evict_cands: std.ArrayListUnmanaged(u32) = .empty;
    defer best_evict_cands.deinit(gpa);
    var overlap_spans: std.ArrayListUnmanaged(u32) = .empty;
    defer overlap_spans.deinit(gpa);

    var split_scratch = try SplitCostScratch.init(gpa, all_spans.len, num_blocks);
    defer split_scratch.deinit(gpa);

    const max_splits_per_vreg: u8 = 4;
    const max_per_vreg_evictions: u8 = 2;
    const max_evictions: u32 = @max(64, num_vregs_in_class *| 2);
    var total_evictions: u32 = 0;

    // Unified helper so Step 1, Bounded Eviction, and Strategy 2 all maintain the exact
    // invariant: `reg_occ[r]` == union of `assigned[id].segs` for alive `id` in `reg_recs[r]`.
    const assignToReg = struct {
        fn commit(
            alloc: Allocator,
            vf: *const VFunc,
            reg: PhysReg,
            vreg: VReg,
            span_indices: []u32,
            segs: []LiveSeg,
            weight: u64,
            prio_weight: u64,
            density: u64,
            total_len: u32,
            forb: u64,
            avoid: u64,
            splits_done: u8,
            evictions: u8,
            spans: []BlockSpan,
            t_caps: []TermCap,
            r_occ: *[64]std.ArrayListUnmanaged(LiveSeg),
            r_recs: *[64]std.ArrayListUnmanaged(u32),
            recs: *std.ArrayListUnmanaged(AssignedRecord),
            scratch: *std.ArrayListUnmanaged(LiveSeg),
            a_root: []const u32,
            g_reg: []PhysReg,
            r_owner: *[64]u32,
        ) Allocator.Error!void {
            const ri = reg.index();
            const rec_id: u32 = @intCast(recs.items.len);
            try recs.ensureUnusedCapacity(alloc, 1);
            try r_recs[ri].ensureUnusedCapacity(alloc, 1);
            try insertSegsSorted(alloc, &r_occ[ri], segs, scratch);
            for (span_indices) |si| {
                spans[si].loc = .{ .reg = reg };
            }
            recordSpansOnTermCaps(vf, t_caps, spans, span_indices, vreg);
            recs.appendAssumeCapacity(.{
                .vreg = vreg,
                .reg = reg,
                .weight = weight,
                .prio_weight = prio_weight,
                .density = density,
                .total_len = total_len,
                .forb = forb,
                .avoid = avoid,
                .span_indices = span_indices,
                .segs = segs,
                .splits_done = splits_done,
                .evictions = evictions,
                .alive = true,
            });
            r_recs[ri].appendAssumeCapacity(rec_id);
            const gr = a_root[vreg.index()];
            g_reg[gr] = reg;
            r_owner[ri] = gr;
        }
    }.commit;

    while (heap.pop()) |cur| {
        var owns_cur = true;
        defer if (owns_cur) {
            gpa.free(cur.span_indices);
            gpa.free(cur.segs);
        };

        const vi = cur.vreg.index();
        const root = aff_root[vi];
        assert(group_remaining[root] > 0);
        group_remaining[root] -= 1;
        const allowed = allocatable & ~cur.forb;
        const first_rpo = all_spans[cur.span_indices[0]].rpo_idx;

        // 1. Try assigning a single physical register for the entire bundle (if no span
        //    would exceed a multi-use terminator's live-through register cap).
        var blocked_by_term = false;
        for (cur.span_indices) |si| {
            if (spanBlockedByTermCap(vfunc, term_caps, all_spans[si], cur.vreg)) {
                blocked_by_term = true;
                break;
            }
        }

        // Build bitmask of registers claimed as `.use` fixed hints by any OTHER unassigned
        // overlapping live range (e.g. a forwarded parameter avoids `%rdi` when a sibling value
        // must be passed in `%rdi` at the overlapping call/tail-call).
        var avoid_neighbor_use_hints: u64 = 0;
        if (allowed != 0 and cur.segs.len > 0) {
            const cur_first_start = cur.segs[0].start;
            const cur_last_end = cur.segs[cur.segs.len - 1].end;
            var am = allowed;
            while (am != 0) {
                const r_idx: u6 = @intCast(@ctz(am));
                am &= am - 1;
                const hlist = use_hint_occ[r_idx].items;
                if (hlist.len == 0) continue;
                if (hlist[hlist.len - 1].prefix_max_end < cur_first_start or cur_last_end < hlist[0].start) continue;
                var lo: usize = 0;
                var hi: usize = hlist.len;
                while (lo < hi) {
                    const mid = lo + (hi - lo) / 2;
                    if (hlist[mid].prefix_max_end < cur_first_start) {
                        lo = mid + 1;
                    } else {
                        hi = mid;
                    }
                }
                var si: usize = 0;
                var hi_idx: usize = lo;
                while (si < cur.segs.len and hi_idx < hlist.len) {
                    const cs = cur.segs[si];
                    const hs = hlist[hi_idx];
                    if (hs.start > cur_last_end) break;
                    if (hs.vreg == vi or all_spans[hs.span_idx].loc != .none or hs.end < cs.start) {
                        hi_idx += 1;
                    } else if (cs.end < hs.start) {
                        si += 1;
                    } else {
                        avoid_neighbor_use_hints |= (@as(u64, 1) << r_idx);
                        break;
                    }
                }
            }
        }

        const def_h = hints[vi];
        const use_h = use_hints[vi];
        // Prefer secondary `use_h` ahead of `def_h` when `def_h` is contended by an overlapping
        // neighbor's fixed `.use` constraint (e.g. `palloc(size)`: `size` has def `%rdi`, use
        // `%rsi`, while `ctx` overlaps and needs `%rdi` -> pick `%rsi` directly!).
        const swap_def_use = use_h != .none and def_h != .none and use_h != def_h and
            (avoid_neighbor_use_hints & def_h.mask()) != 0 and
            (avoid_neighbor_use_hints & use_h.mask()) == 0;
        const primary_fixed_h = if (swap_def_use) use_h else def_h;
        const secondary_fixed_h = if (swap_def_use) def_h else (if (use_h != def_h) use_h else .none);

        const hint_regs = [_]PhysReg{
            findPreferredRegForVReg(tied_uses[vi], split_state, first_rpo),
            findPreferredRegForVReg(coalesce_partners[vi], split_state, first_rpo),
            group_reg[root],
            findPreferredRegForVReg(cur.vreg, split_state, first_rpo),
            primary_fixed_h,
            secondary_fixed_h,
            aff_hint[root],
        };

        var chosen: PhysReg = .none;
        if (allowed != 0 and !blocked_by_term) {
            const pref_mask = if ((allowed & ~cur.avoid) != 0) allowed & ~cur.avoid else allowed;
            // For low-weight rematerializable values (e.g. constants `0, 1, 5` with <= 2 uses
            // outside loops live across a call: `1 def + <=2 uses` at depth 0 => weight <= 12),
            // prefer `.remat` over dirtying a brand-new, previously unused callee-saved register
            // (avoiding prologue push/pop on every call). Already-used callee-saved registers
            // (`reg_occ.len > 0`) and loop-hot constants (depth >= 1 adds `loopWeight(1) = 128`
            // per use) remain eligible as usual.
            const avoid_fresh_callee_saved = remat_insts[vi] != .none and cur.weight <= loopWeight(0) * 3;

            // 1a. Try coalescing & affinity hints. Only the direct def hint (`hints[vi]`, at index 4
            //     when unswapped or index 5 when `swap_def_use` promotes `use_hints[vi]` ahead of it)
            //     may bypass `cur.avoid`; `use_hints[vi]` and transitive `aff_hint[root]` must respect
            //     `pref_mask`!
            for (hint_regs, 0..) |hr, hi| {
                if (hr == .none) continue;
                const is_direct_def = (hi == 4 and !swap_def_use) or (hi == 5 and swap_def_use);
                const check_mask = if (is_direct_def) allowed else pref_mask;
                if ((check_mask & hr.mask()) == 0) continue;
                if (avoid_fresh_callee_saved and (callee_saved & hr.mask()) != 0 and reg_occ[hr.index()].items.len == 0) {
                    continue;
                }
                if (!segmentsOverlap(reg_occ[hr.index()].items, cur.segs)) {
                    chosen = hr;
                    break;
                }
            }

            // 1b. Scan preferred registers (avoiding registers claimed by an overlapping
            //     pending affinity group so sibling inner loops don't steal an outer-loop
            //     accumulator's coalesced register), then fallback `allowed`.
            if (chosen == .none) {
                var pending_conflict: u64 = 0;
                if (cur.segs.len > 0) {
                    const cur_start = cur.segs[0].start;
                    const cur_end = cur.segs[cur.segs.len - 1].end;
                    // Only apply cross-group conflict avoidance for multi-block or loop-backedge
                    // affinity groups (e.g. outer-loop accumulators and loop-carried state chains).
                    // Single-block non-backedge tied chains stay in caller-saved regs so callee-saved
                    // regs remain intact for long-lived loop-invariant pointers.
                    const has_protected_peers = group_remaining[root] > 0 and (group_multi_block[root] or group_has_backedge[root]);
                    var pm = pref_mask;
                    while (pm != 0) {
                        const r_idx: u6 = @intCast(@ctz(pm));
                        pm &= pm - 1;
                        const g = reg_group_owner[r_idx];
                        const other_group_claims = g != NONE_GROUP and g != root and
                            (group_multi_block[g] or group_has_backedge[g]) and group_remaining[g] > 0 and
                            group_reg[g].isValid() and group_reg[g].index() == r_idx and
                            group_min_pos[g] <= cur_end and cur_start <= group_max_pos[g];
                        const blocks_own_group = has_protected_peers and
                            group_min_pos[root] <= group_max_pos[root] and
                            regOverlapsRange(reg_occ[r_idx].items, group_min_pos[root], group_max_pos[root]);
                        if (other_group_claims or blocks_own_group) {
                            pending_conflict |= (@as(u64, 1) << r_idx);
                        }
                    }
                }
                const free_pref = pref_mask & ~pending_conflict;
                const conf_pref = pref_mask & pending_conflict;
                // Inside loops (`cur.weight > 1`), prefer a non-conflicting callee-saved
                // register over stealing a pending affinity group's caller-saved register
                // (avoids per-iteration copies without increasing total register pressure).
                // Outside loops, keep caller-saved strictly first so leaf functions never
                // pay an extra prologue push/pop.
                const non_entry_cs = caller_saved & ~entry_arg_gp_mask;
                const entry_cs = caller_saved & entry_arg_gp_mask;
                const clean_non_entry_cs = free_pref & non_entry_cs & ~avoid_neighbor_use_hints;
                const hinted_non_entry_cs = free_pref & non_entry_cs & avoid_neighbor_use_hints;
                const clean_entry_cs = free_pref & entry_cs & ~avoid_neighbor_use_hints;
                const hinted_entry_cs = free_pref & entry_cs & avoid_neighbor_use_hints;
                const search_order = if (cur.weight > 1) [_]u64{
                    clean_non_entry_cs,
                    hinted_non_entry_cs,
                    clean_entry_cs,
                    hinted_entry_cs,
                    free_pref & callee_saved,
                    free_pref & ~(caller_saved | callee_saved),
                    conf_pref & non_entry_cs,
                    conf_pref & entry_cs,
                    conf_pref & callee_saved,
                    conf_pref & ~(caller_saved | callee_saved),
                    (allowed & ~pref_mask) & caller_saved,
                    (allowed & ~pref_mask) & callee_saved,
                    (allowed & ~pref_mask) & ~(caller_saved | callee_saved),
                } else [_]u64{
                    clean_non_entry_cs,
                    hinted_non_entry_cs,
                    clean_entry_cs,
                    hinted_entry_cs,
                    conf_pref & non_entry_cs,
                    conf_pref & entry_cs,
                    free_pref & callee_saved,
                    conf_pref & callee_saved,
                    pref_mask & ~(caller_saved | callee_saved),
                    (allowed & ~pref_mask) & caller_saved,
                    (allowed & ~pref_mask) & callee_saved,
                    (allowed & ~pref_mask) & ~(caller_saved | callee_saved),
                    0,
                };
                for (search_order) |mask| {
                    var m = mask;
                    while (m != 0) {
                        const r_idx: u6 = @intCast(@ctz(m));
                        m &= m - 1;
                        if (avoid_fresh_callee_saved and (callee_saved & (@as(u64, 1) << r_idx)) != 0 and reg_occ[r_idx].items.len == 0) {
                            continue;
                        }
                        if (!segmentsOverlap(reg_occ[r_idx].items, cur.segs)) {
                            chosen = PhysReg.fromIndex(r_idx);
                            break;
                        }
                    }
                    if (chosen != .none) break;
                }
            }
        }

        if (chosen != .none) {
            try assignToReg(
                gpa,
                vfunc,
                chosen,
                cur.vreg,
                cur.span_indices,
                cur.segs,
                cur.weight,
                cur.prio_weight,
                cur.density,
                cur.total_len,
                cur.forb,
                cur.avoid,
                cur.splits_done,
                cur.evictions,
                all_spans,
                term_caps,
                &reg_occ,
                &reg_recs,
                &assigned,
                &seg_scratch,
                aff_root,
                group_reg,
                &reg_group_owner,
            );
            owns_cur = false;
            continue;
        }

        // 1.5. Bounded eviction / recoloring:
        // If `cur` is a hot (non-remat) bundle blocked by lower-weight or lower-density
        // splittable ranges occupying a register `r`, evict those conflicting ranges so they
        // can recolor or split around `cur`, and grant `r` to `cur`.
        // Termination is strictly guaranteed by `total_evictions < max_evictions`, per-victim
        // `evictions < max_per_vreg_evictions`, and strict cost/density monotonicity.
        if (total_evictions < max_evictions and
            allowed != 0 and
            !blocked_by_term and
            cur.prio_weight > 0 and
            remat_insts[vi] == .none)
        {
            var best_evict_r: PhysReg = .none;
            var best_evict_score: i128 = 0;
            best_evict_cands.clearRetainingCapacity();

            var rm = allowed;
            while (rm != 0) {
                const r_idx: u6 = @intCast(@ctz(rm));
                rm &= rm - 1;
                const r = PhysReg.fromIndex(r_idx);

                evict_cands.clearRetainingCapacity();
                var total_cost: u64 = 0;
                var eligible = true;

                for (reg_recs[r_idx].items) |rec_id| {
                    const rec = &assigned.items[rec_id];
                    if (!rec.alive) continue;
                    if (!segmentsOverlap(rec.segs, cur.segs)) continue;

                    if (rec.evictions >= max_per_vreg_evictions) {
                        eligible = false;
                        break;
                    }

                    // Protect already-coalesced loop-backedge chains from split-brain eviction
                    // by same-loop peers: require `cur.prio_weight` to strictly exceed the
                    // victim's backedge group weight (nested inner loops with 10x weight still win!).
                    const rec_root = aff_root[rec.vreg.index()];
                    const rec_eff_prio: u64 = if (group_has_backedge[rec_root])
                        @max(rec.prio_weight, group_max_prio[rec_root])
                    else
                        rec.prio_weight;

                    // Step 2 never splits rematerializable VRegs, so only treat non-remat multi-span
                    // victims as splittable here; otherwise evicting a remat VReg with `prio_weight >= cur`
                    // under a partial-split cost assumption degrades it to full `.remat` everywhere!
                    const rec_can_split = rec.span_indices.len >= 2 and
                        rec.splits_done < max_splits_per_vreg and
                        remat_insts[rec.vreg.index()] == .none;
                    var rec_cost: u64 = undefined;
                    if (rec_eff_prio < cur.prio_weight and rec.density <= cur.density) {
                        rec_cost = rec_eff_prio;
                    } else if (rec_can_split and rec.density < cur.density and
                        (!group_has_backedge[rec_root] or cur.prio_weight > group_max_prio[rec_root]))
                    {
                        // Compute the exact cost of splitting `rec` off the spans overlapping `cur`.
                        overlap_spans.clearRetainingCapacity();
                        var overlap_w: u64 = 0;
                        for (rec.span_indices) |rsi| {
                            const rsp = all_spans[rsi];
                            if (regOverlapsRange(cur.segs, rsp.start, rsp.end)) {
                                try overlap_spans.append(gpa, rsi);
                                overlap_w +|= rsp.use_weight;
                            }
                        }
                        if (overlap_spans.items.len == 0 or overlap_spans.items.len == rec.span_indices.len) {
                            // `cur` overlaps ALL of `rec`, so `rec` cannot split around `cur`!
                            eligible = false;
                            break;
                        }
                        split_scratch.beginBundle(rec.span_indices, all_spans);
                        const edge_c = computeSplitEdgeCost(
                            vfunc,
                            rec.vreg,
                            overlap_spans.items,
                            all_spans,
                            words,
                            live_in,
                            pred_ranges,
                            all_preds,
                            split_state.block_rpo_idx,
                            &split_scratch,
                        );
                        rec_cost = overlap_w +| edge_c;
                        if (rec_cost >= cur.prio_weight) {
                            eligible = false;
                            break;
                        }
                    } else {
                        eligible = false;
                        break;
                    }

                    total_cost +|= rec_cost;
                    if (total_cost >= cur.prio_weight) {
                        eligible = false;
                        break;
                    }
                    try evict_cands.append(gpa, rec_id);
                }

                if (!eligible or evict_cands.items.len == 0) continue;

                const r_bit = r.mask();
                var score: i128 = @as(i128, @intCast(cur.prio_weight - total_cost)) * 16;
                if ((cur.avoid & r_bit) == 0) score += 4;
                for (hint_regs) |hr| {
                    if (hr == r) {
                        score += 2;
                        break;
                    }
                }
                if ((caller_saved & r_bit) != 0) score += 1;

                if (score > best_evict_score) {
                    best_evict_score = score;
                    best_evict_r = r;
                    best_evict_cands.clearRetainingCapacity();
                    try best_evict_cands.appendSlice(gpa, evict_cands.items);
                }
            }

            if (best_evict_r != .none) {
                const ri = best_evict_r.index();
                try heap.items.ensureUnusedCapacity(gpa, best_evict_cands.items.len);

                // Evict all conflicting victims on `best_evict_r` and re-enqueue them onto `heap`.
                for (best_evict_cands.items) |rec_id| {
                    const rec = &assigned.items[rec_id];
                    assert(rec.alive and rec.reg == best_evict_r);
                    rec.alive = false;
                    unrecordSpansOnTermCaps(vfunc, term_caps, all_spans, rec.span_indices, rec.vreg);
                    for (rec.span_indices) |rsi| {
                        all_spans[rsi].loc = .none;
                    }
                    const rec_root = aff_root[rec.vreg.index()];
                    const is_be_evict = group_has_backedge[rec_root] and remat_insts[rec.vreg.index()] == .none;
                    const evicted_bundle: Bundle = .{
                        .vreg = rec.vreg,
                        .span_indices = rec.span_indices,
                        .segs = rec.segs,
                        .weight = rec.weight,
                        .prio_weight = rec.prio_weight,
                        .heap_prio = if (is_be_evict) group_max_prio[rec_root] else rec.prio_weight,
                        .heap_len = if (is_be_evict) group_total_len[rec_root] else rec.total_len,
                        .group_key = if (is_be_evict) rec_root else std.math.maxInt(u32),
                        .density = rec.density,
                        .total_len = rec.total_len,
                        .forb = rec.forb,
                        .avoid = rec.avoid,
                        .splits_done = rec.splits_done,
                        .evictions = rec.evictions + 1,
                    };
                    // Transfer slice ownership cleanly back to `heap` so `assigned` won't double-free.
                    rec.span_indices = &.{};
                    rec.segs = &.{};
                    group_remaining[aff_root[evicted_bundle.vreg.index()]] += 1;
                    heap.pushAssumeCapacity(evicted_bundle);
                }

                // Compact dead records out of `reg_recs[ri]` and rebuild `reg_occ[ri]` from remaining alive records.
                var write_i: usize = 0;
                reg_occ[ri].clearRetainingCapacity();
                for (reg_recs[ri].items) |rec_id| {
                    const rec = &assigned.items[rec_id];
                    if (!rec.alive) continue;
                    reg_recs[ri].items[write_i] = rec_id;
                    write_i += 1;
                    try insertSegsSorted(gpa, &reg_occ[ri], rec.segs, &seg_scratch);
                }
                reg_recs[ri].shrinkRetainingCapacity(write_i);

                // Commit `cur` to `best_evict_r`.
                try assignToReg(
                    gpa,
                    vfunc,
                    best_evict_r,
                    cur.vreg,
                    cur.span_indices,
                    cur.segs,
                    cur.weight,
                    cur.prio_weight,
                    cur.density,
                    cur.total_len,
                    cur.forb,
                    cur.avoid,
                    cur.splits_done,
                    cur.evictions,
                    all_spans,
                    term_caps,
                    &reg_occ,
                    &reg_recs,
                    &assigned,
                    &seg_scratch,
                    aff_root,
                    group_reg,
                    &reg_group_owner,
                );
                owns_cur = false;
                total_evictions += 1;
                continue;
            }
        }

        // 2. No single register fits or can be evicted for all of `cur` -> Lazy on-demand splitting
        //    (covers both inter-block CFG splits and intra-block call-boundary splits!).
        if (cur.span_indices.len >= 2 and cur.splits_done < max_splits_per_vreg and
            cur.weight > 0 and remat_insts[vi] == .none)
        {
            split_scratch.beginBundle(cur.span_indices, all_spans);

            // Strategy 1: Call-boundary split (separate call-free hot blocks / sub-block intervals
            // from call-crossing blocks / call-bridge points).
            if (cur.forb != 0) {
                fit_buf.clearRetainingCapacity();
                rest_buf.clearRetainingCapacity();
                var free_w: u64 = 0;
                for (cur.span_indices) |si| {
                    const sp = all_spans[si];
                    // For intra-block call-split sub-spans, only split a segment into a register
                    // when its local `use_weight` strictly exceeds `blockWeight` (i.e. >= 2 local
                    // accesses), so a single-def or 0-use pre-call segment stays spilled alongside
                    // the call bridge instead of paying a redundant register + store_spill!
                    const is_intra_sub = !(sp.is_block_first and sp.is_block_last);
                    const intra_ok = !is_intra_sub or sp.use_weight > blockWeight(vfunc, sp.bid);
                    if (sp.forb == 0 and intra_ok) {
                        try fit_buf.append(gpa, si);
                        free_w +|= sp.use_weight;
                    } else {
                        try rest_buf.append(gpa, si);
                    }
                }
                if (fit_buf.items.len > 0 and rest_buf.items.len > 0 and free_w > 0) {
                    const edge_cost = computeSplitEdgeCost(
                        vfunc,
                        cur.vreg,
                        fit_buf.items,
                        all_spans,
                        words,
                        live_in,
                        pred_ranges,
                        all_preds,
                        split_state.block_rpo_idx,
                        &split_scratch,
                    );
                    if (free_w > edge_cost) {
                        // Verify enough weight in `fit_buf` can actually fit in at least one
                        // allocatable register (handles both same-reg and different-reg pre/post splits!).
                        var coverable_w: u64 = 0;
                        for (fit_buf.items) |si| {
                            const sp = all_spans[si];
                            if (spanBlockedByTermCap(vfunc, term_caps, sp, cur.vreg)) continue;
                            var rm = allocatable;
                            while (rm != 0) {
                                const r_idx: u6 = @intCast(@ctz(rm));
                                rm &= rm - 1;
                                if (!regOverlapsRange(reg_occ[r_idx].items, sp.start, sp.end)) {
                                    coverable_w +|= sp.use_weight;
                                    break;
                                }
                            }
                        }
                        if (coverable_w > edge_cost) {
                            try heap.items.ensureUnusedCapacity(gpa, 2);
                            const a_spans = try gpa.dupe(u32, fit_buf.items);
                            const ba = makeBundle(gpa, cur.vreg, a_spans, all_spans, extra_avoid[vi], false, cur.splits_done + 1, cur.evictions) catch |err| {
                                gpa.free(a_spans);
                                return err;
                            };
                            errdefer {
                                gpa.free(ba.span_indices);
                                gpa.free(ba.segs);
                            }
                            const b_spans = try gpa.dupe(u32, rest_buf.items);
                            const bb = makeBundle(gpa, cur.vreg, b_spans, all_spans, extra_avoid[vi], false, cur.splits_done + 1, cur.evictions) catch |err| {
                                gpa.free(b_spans);
                                return err;
                            };
                            group_remaining[root] += 2;
                            heap.pushAssumeCapacity(ba);
                            heap.pushAssumeCapacity(bb);
                            continue;
                        }
                    }
                }
            }

            // Strategy 2: Best-register conflict split (keeps `cur` in a register across non-conflicting
            // loops/regions/sub-block segments and splits off conflicting/live-through regions).
            var best_r: PhysReg = .none;
            var best_score: i128 = 0;
            best_fit_buf.clearRetainingCapacity();
            best_rest_buf.clearRetainingCapacity();

            const sibling_reg = findPreferredRegForVReg(cur.vreg, split_state, first_rpo);
            const partner_reg = findPreferredRegForVReg(coalesce_partners[vi], split_state, first_rpo);
            const grp_reg = group_reg[root];

            var rm = allocatable;
            while (rm != 0) {
                const r_idx: u6 = @intCast(@ctz(rm));
                rm &= rm - 1;
                const r = PhysReg.fromIndex(r_idx);
                const r_bit = r.mask();

                fit_buf.clearRetainingCapacity();
                rest_buf.clearRetainingCapacity();
                var fit_w: u64 = 0;
                var fit_avoid: u64 = extra_avoid[vi];
                for (cur.span_indices) |si| {
                    const sp = all_spans[si];
                    if ((sp.forb & r_bit) == 0 and
                        !spanBlockedByTermCap(vfunc, term_caps, sp, cur.vreg) and
                        !regOverlapsRange(reg_occ[r_idx].items, sp.start, sp.end))
                    {
                        try fit_buf.append(gpa, si);
                        fit_w +|= sp.use_weight;
                        fit_avoid |= sp.avoid;
                    } else {
                        try rest_buf.append(gpa, si);
                    }
                }
                if (fit_buf.items.len == 0 or rest_buf.items.len == 0 or fit_w == 0) continue;

                const edge_cost = computeSplitEdgeCost(
                    vfunc,
                    cur.vreg,
                    fit_buf.items,
                    all_spans,
                    words,
                    live_in,
                    pred_ranges,
                    all_preds,
                    split_state.block_rpo_idx,
                    &split_scratch,
                );
                if (fit_w <= edge_cost) continue;

                var score: i128 = @as(i128, @intCast(fit_w - edge_cost)) * 16;
                if ((fit_avoid & r_bit) == 0) score += 4;
                if (r == sibling_reg or r == partner_reg or r == grp_reg) score += 2;
                if ((caller_saved & r_bit) != 0) score += 1;

                if (score > best_score) {
                    best_score = score;
                    best_r = r;
                    best_fit_buf.clearRetainingCapacity();
                    try best_fit_buf.appendSlice(gpa, fit_buf.items);
                    best_rest_buf.clearRetainingCapacity();
                    try best_rest_buf.appendSlice(gpa, rest_buf.items);
                }
            }

            if (best_r != .none) {
                const fit_spans = try gpa.dupe(u32, best_fit_buf.items);
                const fit_b = makeBundle(gpa, cur.vreg, fit_spans, all_spans, extra_avoid[vi], false, cur.splits_done + 1, cur.evictions) catch |err| {
                    gpa.free(fit_spans);
                    return err;
                };
                errdefer {
                    gpa.free(fit_b.span_indices);
                    gpa.free(fit_b.segs);
                }

                // Allocate `rest_bundle` BEFORE committing `fit_b` so OOM leaves allocator state clean.
                try heap.items.ensureUnusedCapacity(gpa, 1);
                const rest_spans = try gpa.dupe(u32, best_rest_buf.items);
                const rest_bundle = makeBundle(gpa, cur.vreg, rest_spans, all_spans, extra_avoid[vi], false, cur.splits_done + 1, cur.evictions) catch |err| {
                    gpa.free(rest_spans);
                    return err;
                };
                errdefer {
                    gpa.free(rest_bundle.span_indices);
                    gpa.free(rest_bundle.segs);
                }

                try assignToReg(
                    gpa,
                    vfunc,
                    best_r,
                    fit_b.vreg,
                    fit_b.span_indices,
                    fit_b.segs,
                    fit_b.weight,
                    fit_b.prio_weight,
                    fit_b.density,
                    fit_b.total_len,
                    fit_b.forb,
                    fit_b.avoid,
                    fit_b.splits_done,
                    fit_b.evictions,
                    all_spans,
                    term_caps,
                    &reg_occ,
                    &reg_recs,
                    &assigned,
                    &seg_scratch,
                    aff_root,
                    group_reg,
                    &reg_group_owner,
                );
                group_remaining[root] += 1;
                heap.pushAssumeCapacity(rest_bundle);
                continue;
            }
        }

        // 3. Fallback: rematerialize or mark for Phase 1.5 spill-slot coloring.
        if (remat_insts[vi] != .none) {
            for (cur.span_indices) |si| {
                all_spans[si].loc = .{ .remat = remat_insts[vi] };
            }
        } else {
            for (cur.span_indices) |si| {
                all_spans[si].loc = .{ .spill = .none };
            }
        }
    }
}

/// Assigns reusable stack spill slots to all spilled VReg spans using affinity-guided
/// spill-slot coalescing.
///
/// Why: When a loop-carried chain (`s_in` -> ... -> `s_out`) spills under high register
/// pressure (e.g. ChaCha20/BLAKE3), assigning every non-overlapping member of the same
/// affinity group to the EXACT SAME home spill slot turns the backedge parallel copy
/// `slot(s_out) -> slot(s_in)` into a 0-instruction no-op and unlocks intra-loop RMW
/// folding and dead-store elimination.
///
/// How: Processes spilled VRegs grouped contiguously by `aff_root` (multi-member groups
/// first). Within a single affinity group `root`, `active_core_occ` tracks the inclusive
/// `[start, end]` union of core `BlockSpan`s (including ±1 call-bridge extensions) while
/// `slot_occ[si]` holds the full edge-extended segments of all OTHER groups. Two members
/// of the same affinity group coalesce into `active_slot` iff BOTH:
/// 1. `v_core_segs` is 100% disjoint from `active_core_occ` (never coalesces simultaneously
///    live intervals, while allowing handoff at parallel-copy edge points), AND
/// 2. `v_full_segs` is 100% disjoint from `slot_occ[active_slot]` (preserving full
///    edge-point separation against every unrelated VReg from other groups).
fn assignSpillSlots(
    gpa: Allocator,
    vfunc: *const VFunc,
    block_start: []const u32,
    block_end: []const u32,
    pred_ranges: []const ExtraRange,
    all_preds: []const MBlockId,
    aff_root: []const u32,
    split_state: *SplitState,
    spill_slots: *std.ArrayListUnmanaged(SpillSlotInfo),
) Allocator.Error!void {
    const num_vregs = vfunc.vregs.items.len;
    const all_spans = split_state.all_spans;

    // Collect spilled VRegs and count spilled members per affinity group so multi-member
    // affinity groups are processed contiguously before singletons.
    const group_spilled_count = try gpa.alloc(u32, num_vregs);
    defer gpa.free(group_spilled_count);
    @memset(group_spilled_count, 0);

    var spilled_vregs: std.ArrayListUnmanaged(u32) = .empty;
    defer spilled_vregs.deinit(gpa);
    for (0..num_vregs) |vi| {
        const r = split_state.vreg_span_ranges[vi];
        if (r.len == 0) continue;
        for (all_spans[r.start .. r.start + r.len]) |sp| {
            if (sp.loc == .spill) {
                try spilled_vregs.append(gpa, @intCast(vi));
                group_spilled_count[aff_root[vi]] += 1;
                break;
            }
        }
    }
    if (spilled_vregs.items.len == 0) return;

    const SortCtx = struct {
        aff_root: []const u32,
        group_cnt: []const u32,
        fn lessThan(ctx: @This(), a: u32, b: u32) bool {
            const ra = ctx.aff_root[a];
            const rb = ctx.aff_root[b];
            const ma = ctx.group_cnt[ra] >= 2;
            const mb = ctx.group_cnt[rb] >= 2;
            if (ma != mb) return ma;
            if (ra != rb) return ra < rb;
            return a < b;
        }
    };
    std.mem.sort(u32, spilled_vregs.items, SortCtx{
        .aff_root = aff_root,
        .group_cnt = group_spilled_count,
    }, SortCtx.lessThan);

    var slot_occ: std.ArrayListUnmanaged(std.ArrayListUnmanaged(LiveSeg)) = .empty;
    defer {
        for (slot_occ.items) |*l| l.deinit(gpa);
        slot_occ.deinit(gpa);
    }

    var v_core_segs: std.ArrayListUnmanaged(LiveSeg) = .empty;
    defer v_core_segs.deinit(gpa);
    var v_full_segs: std.ArrayListUnmanaged(LiveSeg) = .empty;
    defer v_full_segs.deinit(gpa);
    var seg_scratch: std.ArrayListUnmanaged(LiveSeg) = .empty;
    defer seg_scratch.deinit(gpa);

    var active_core_occ: std.ArrayListUnmanaged(LiveSeg) = .empty;
    defer active_core_occ.deinit(gpa);
    var active_full_occ: std.ArrayListUnmanaged(LiveSeg) = .empty;
    defer active_full_occ.deinit(gpa);

    const sortAndCoalesce = struct {
        fn run(
            alloc: Allocator,
            segs: *std.ArrayListUnmanaged(LiveSeg),
            scratch: *std.ArrayListUnmanaged(LiveSeg),
        ) Allocator.Error!void {
            std.mem.sort(LiveSeg, segs.items, {}, struct {
                fn lessThan(_: void, a: LiveSeg, b: LiveSeg) bool {
                    if (a.start != b.start) return a.start < b.start;
                    return a.end < b.end;
                }
            }.lessThan);
            scratch.clearRetainingCapacity();
            try scratch.ensureTotalCapacity(alloc, segs.items.len);
            for (segs.items) |sg| {
                appendCoalescedSegAssumeCapacity(scratch, sg.start, sg.end);
            }
            segs.clearRetainingCapacity();
            try segs.appendSlice(alloc, scratch.items);
        }
    }.run;

    const NONE_GROUP: u32 = std.math.maxInt(u32);
    var cur_group: u32 = NONE_GROUP;
    var active_slot: SpillSlot = .none;

    for (spilled_vregs.items) |vi_u32| {
        const vi: usize = vi_u32;
        const root = aff_root[vi];
        if (root != cur_group) {
            if (active_slot != .none) {
                try insertSegsSorted(gpa, &slot_occ.items[active_slot.index()], active_full_occ.items, &seg_scratch);
            }
            cur_group = root;
            active_slot = .none;
            active_core_occ.clearRetainingCapacity();
            active_full_occ.clearRetainingCapacity();
        }

        const r = split_state.vreg_span_ranges[vi];
        const spans = all_spans[r.start .. r.start + r.len];

        // 1. Collect core block-span segments (including ±1 intra-block call-bridge extensions).
        v_core_segs.clearRetainingCapacity();
        v_full_segs.clearRetainingCapacity();
        for (spans) |sp| {
            if (sp.loc != .spill) continue;
            // Extend by 1 point across intra-block split boundaries so `before_inst` store_spill
            // (`call_pos`) and `after_inst` load_spill (`call_pos + 2`) never alias another VReg's slot.
            const seg_s: u32 = if (!sp.is_block_first) sp.start -| 1 else sp.start;
            const seg_e: u32 = if (!sp.is_block_last) sp.end +| 1 else sp.end;
            try v_core_segs.append(gpa, .{ .start = seg_s, .end = seg_e });
            try v_full_segs.append(gpa, .{ .start = seg_s, .end = seg_e });

            const bi = sp.bid.index();
            // Only reserve incoming/outgoing edge-copy points when this VReg actually crosses
            // the block boundary (`sp.start == block_start[bi]` for `live_in`/block-params, and
            // `sp.end >= block_end[bi] - 2` for `live_out`/outgoing edge args).
            if (sp.is_block_first and sp.start == block_start[bi]) {
                const pr = pred_ranges[bi];
                for (all_preds[pr.start .. pr.start + pr.len]) |pred_bid| {
                    const pt: u32 = if (AllocResult.edgePlacement(vfunc, pred_bid) == .before_terminator)
                        block_end[pred_bid.index()] - 2
                    else
                        block_start[bi];
                    try v_full_segs.append(gpa, .{ .start = pt, .end = pt });
                }
            }
            if (sp.is_block_last and sp.end >= block_end[bi] - 2) {
                const blk = vfunc.blockConst(sp.bid);
                const sp_placement = AllocResult.edgePlacement(vfunc, sp.bid);
                for (blk.succs.items) |edge| {
                    const pt: u32 = if (sp_placement == .before_terminator)
                        block_end[bi] - 2
                    else
                        block_start[edge.target.index()];
                    try v_full_segs.append(gpa, .{ .start = pt, .end = pt });
                }
            }
        }

        try sortAndCoalesce(gpa, &v_core_segs, &seg_scratch);
        try sortAndCoalesce(gpa, &v_full_segs, &seg_scratch);

        const byte_size = vfunc.vregs.items[vi].byte_size;
        const need_sz: u16 = @max(@as(u16, byte_size), 1);
        const need_align = spillAlign(byte_size);

        var chosen_slot: SpillSlot = .none;
        // 2a. First try coalescing into this affinity group's active spill slot!
        if (active_slot != .none) {
            const asi = active_slot.index();
            const sinfo = spill_slots.items[asi];
            if (sinfo.size == need_sz and sinfo.alignment == need_align and
                !segmentsOverlap(active_core_occ.items, v_core_segs.items) and
                !segmentsOverlap(slot_occ.items[asi].items, v_full_segs.items))
            {
                chosen_slot = active_slot;
            }
        }
        // 2b. Otherwise scan existing slots for a disjoint fit against all completed groups
        //     (and against `active_core_occ` if `si == active_slot`).
        if (chosen_slot == .none) {
            for (spill_slots.items, 0..) |sinfo, si| {
                if (sinfo.size != need_sz or sinfo.alignment != need_align) continue;
                if (active_slot != .none and si == active_slot.index()) continue;
                if (!segmentsOverlap(slot_occ.items[si].items, v_full_segs.items)) {
                    chosen_slot = SpillSlot.fromIndex(@intCast(si));
                    break;
                }
            }
        }
        if (chosen_slot == .none) {
            chosen_slot = try allocSpillSlot(gpa, spill_slots, byte_size);
            try slot_occ.append(gpa, .empty);
        }

        if (active_slot == .none) {
            active_slot = chosen_slot;
        }
        if (chosen_slot == active_slot) {
            try insertSegsSorted(gpa, &active_core_occ, v_core_segs.items, &seg_scratch);
            try insertSegsSorted(gpa, &active_full_occ, v_full_segs.items, &seg_scratch);
        } else {
            try insertSegsSorted(gpa, &slot_occ.items[chosen_slot.index()], v_full_segs.items, &seg_scratch);
        }

        for (spans) |*sp| {
            if (sp.loc == .spill) sp.loc = .{ .spill = chosen_slot };
        }
    }

    if (active_slot != .none) {
        try insertSegsSorted(gpa, &slot_occ.items[active_slot.index()], active_full_occ.items, &seg_scratch);
    }
}

fn isBlockParam(blk: *const mach.MBlock, v: VReg) bool {
    for (blk.params.items) |p| {
        if (p == v) return true;
    }
    return false;
}

fn blockWeight(vfunc: *const VFunc, bid: MBlockId) u64 {
    const blk = vfunc.blockConst(bid);
    if (blk.is_cold or isColdNoReturnBlock(vfunc, bid)) return 1;
    return loopWeight(blk.loop_depth);
}

/// Intra-block spill-edit cleanup combining:
/// 1. Forward spill-slot value cache (`runForwardSpillCachePass`): eliminates redundant
///    `load_spill`s, converts cross-register reloads to `move_reg`, and deletes redundant
///    `store_spill(r, s)` when `r` already holds the exact unmodified value of slot `s`
///    (eliminating `after_inst: load_spill(r, save)` -> `before_inst: store_spill(r, save)`).
/// 2. Backward dead spill-load elimination (`eliminateDeadBlockSpillLoads`): deletes any
///    `load_spill` / `move_reg` / `remat` whose destination register is unconditionally
///    overwritten at full width before any possible read, call, terminator, or block exit.
/// 3. If pass 2 deleted any dead edits, a second forward pass collapses newly adjacent
///    `store_spill(r, s)` -> `load_spill(r, s)` pairs exposed by removing the dead restore.
fn optimizeBlockSpillReloads(
    gpa: Allocator,
    vfunc: *const VFunc,
    rpo_blocks: []const MBlockId,
    split_state: *const SplitState,
    operand_regs: []const PhysReg,
    live_out: []const u64,
    words: usize,
    num_home_slots: u32,
    num_spill_slots: usize,
    before_inst: []ExtraRange,
    after_inst: []ExtraRange,
    edge_edits: []ExtraRange,
    block_edge_base: []const u32,
    edits: *std.ArrayListUnmanaged(Edit),
) Allocator.Error!void {
    if (edits.items.len == 0) return;

    var round: usize = 0;
    while (round < 2) : (round += 1) {
        try runForwardSpillCachePass(
            gpa,
            vfunc,
            rpo_blocks,
            split_state,
            operand_regs,
            before_inst,
            after_inst,
            edge_edits,
            block_edge_base,
            edits,
        );
        const dead_loads = try eliminateDeadBlockSpillLoads(
            gpa,
            vfunc,
            rpo_blocks,
            split_state,
            operand_regs,
            before_inst,
            after_inst,
            edge_edits,
            block_edge_base,
            edits,
        );
        const dead_stores = try eliminateDeadBlockSpillStores(
            gpa,
            vfunc,
            rpo_blocks,
            split_state,
            live_out,
            words,
            num_home_slots,
            num_spill_slots,
            before_inst,
            after_inst,
            edge_edits,
            block_edge_base,
            edits,
        );
        if (dead_loads == 0 and dead_stores == 0) break;
    }
}

/// Backward intra-block pass that deletes dead `store_spill(r, slot, w)` edits whose
/// spill slot is never read before being overwritten at `>= w` bytes or reaching block
/// exit without being live-out.
///
/// Why: Once `runForwardSpillCachePass` eliminates a reload between two back-to-back
/// updates (or between a single-block spilled temporary's def and its immediate sole use,
/// e.g. BLAKE3's `movzbl` index spill), the `store_spill` becomes completely dead. Using
/// exact `live_out` + outgoing edge homes/edits lets us eliminate dead home spill stores
/// in addition to overwritten stores and emergency save slots.
///
/// How: For each block `bid`, initializes `slot_dead_w` to `255` (dead) and marks live
/// (`0`) every spill slot holding a `live_out[bi]` vreg, an outgoing `edgeArgs` value, a
/// successor `block_param` (covering coalesced spill-to-spill edges with 0 edge edits), or
/// a `.load_spill` in `.on_edge` outgoing edits. Walks backward through `after_inst` and
/// `before_inst` (and scans `.before_terminator` edge edits in reverse without deleting
/// them to model their exact reads/overwrites).
fn eliminateDeadBlockSpillStores(
    gpa: Allocator,
    vfunc: *const VFunc,
    rpo_blocks: []const MBlockId,
    split_state: *const SplitState,
    live_out: []const u64,
    words: usize,
    num_home_slots: u32,
    num_spill_slots: usize,
    before_inst: []ExtraRange,
    after_inst: []ExtraRange,
    edge_edits: []ExtraRange,
    block_edge_base: []const u32,
    edits: *std.ArrayListUnmanaged(Edit),
) Allocator.Error!u32 {
    _ = num_home_slots;
    const old_edits = edits.items;
    if (old_edits.len == 0 or num_spill_slots == 0) return 0;

    const keep = try gpa.alloc(bool, old_edits.len);
    defer gpa.free(keep);
    @memset(keep, true);

    const slot_dead_w = try gpa.alloc(u8, num_spill_slots);
    defer gpa.free(slot_dead_w);

    var deleted: u32 = 0;

    const scanReverse = struct {
        fn run(
            all_edits: []const Edit,
            range: ExtraRange,
            keep_mask: ?[]bool,
            dead_w: []u8,
            del_count: *u32,
        ) void {
            if (range.len == 0) return;
            var ei: usize = range.len;
            while (ei > 0) {
                ei -= 1;
                const abs_idx = range.start + ei;
                switch (all_edits[abs_idx]) {
                    .load_spill => |l| {
                        dead_w[l.slot.index()] = 0;
                    },
                    .store_spill => |s| {
                        const si = s.slot.index();
                        if (keep_mask != null and dead_w[si] >= s.byte_size) {
                            keep_mask.?[abs_idx] = false;
                            del_count.* += 1;
                        } else {
                            dead_w[si] = @max(dead_w[si], s.byte_size);
                        }
                    },
                    .move_reg, .remat => {},
                }
            }
        }
    }.run;

    for (rpo_blocks) |bid| {
        const bi = bid.index();
        const blk = vfunc.blockConst(bid);
        @memset(slot_dead_w, 255);

        // 1. Mark spill slots live for all vregs live-out of `bid`.
        if (words > 0) {
            const out_bits = live_out[bi * words .. (bi + 1) * words];
            for (out_bits, 0..) |word_val, wi| {
                var bits = word_val;
                while (bits != 0) {
                    const tz: usize = @ctz(bits);
                    bits &= bits - 1;
                    const vi = wi * 64 + tz;
                    if (vi >= vfunc.vregs.items.len) continue;
                    const v = VReg.fromIndex(@intCast(vi));
                    if (split_state.homeAtBlockEnd(v, bid) == .spill) {
                        slot_dead_w[split_state.homeAtBlockEnd(v, bid).spill.index()] = 0;
                    }
                    if (split_state.vreg_homes[vi] == .spill) {
                        slot_dead_w[split_state.vreg_homes[vi].spill.index()] = 0;
                    }
                }
            }
        }

        // 2. Mark spill slots live for outgoing edge arguments, successor block params
        //    (covering coalesced spill-to-spill edges), and `.on_edge` edge-edit reads.
        const is_before_term_edge = blk.succs.items.len == 1 and
            AllocResult.edgePlacement(vfunc, bid) == .before_terminator;
        for (blk.succs.items, 0..) |edge, si| {
            const target_blk = vfunc.blockConst(edge.target);
            for (vfunc.edgeArgs(edge)) |arg_v| {
                const h_end = split_state.homeAtBlockEnd(arg_v, bid);
                if (h_end == .spill) slot_dead_w[h_end.spill.index()] = 0;
            }
            for (target_blk.params.items) |param_v| {
                const h_start = split_state.homeAtBlockStart(param_v, edge.target);
                if (h_start == .spill) slot_dead_w[h_start.spill.index()] = 0;
            }
            if (!is_before_term_edge) {
                const er = edge_edits[block_edge_base[bi] + si];
                for (old_edits[er.start .. er.start + er.len]) |ed| {
                    if (ed == .load_spill) slot_dead_w[ed.load_spill.slot.index()] = 0;
                }
            }
        }

        var k: usize = blk.insts.items.len;
        while (k > 0) {
            k -= 1;
            const iid = blk.insts.items[k];
            const inst = vfunc.insts.items[iid.index()];
            const ops = vfunc.instOperands(iid);
            if (inst.flags.is_remat and ops.len == 1 and ops[0].kind == .def) {
                const h = split_state.vreg_homes[ops[0].vreg.index()];
                if (h == .remat and h.remat == iid) continue;
            }

            scanReverse(old_edits, after_inst[iid.index()], keep, slot_dead_w, &deleted);
            scanReverse(old_edits, before_inst[iid.index()], keep, slot_dead_w, &deleted);

            // Edge edits for `.before_terminator` blocks execute immediately before the
            // terminator's `before_inst`; scan them in reverse to model their exact reads
            // and overwrites without deleting edge edits.
            if (inst.flags.is_terminator and is_before_term_edge) {
                scanReverse(old_edits, edge_edits[block_edge_base[bi]], null, slot_dead_w, &deleted);
            }
        }
    }

    if (deleted == 0) return 0;

    var new_edits: std.ArrayListUnmanaged(Edit) = .empty;
    errdefer new_edits.deinit(gpa);
    try new_edits.ensureTotalCapacity(gpa, old_edits.len - deleted);

    const compactRange = struct {
        fn run(src: []const Edit, keep_mask: []const bool, range: *ExtraRange, out: *std.ArrayListUnmanaged(Edit)) void {
            if (range.len == 0) {
                range.* = .{};
                return;
            }
            const out_start: u32 = @intCast(out.items.len);
            for (range.start..range.start + range.len) |abs_idx| {
                if (keep_mask[abs_idx]) {
                    out.appendAssumeCapacity(src[abs_idx]);
                }
            }
            const new_len: u32 = @intCast(out.items.len - out_start);
            range.* = if (new_len == 0) .{} else .{ .start = out_start, .len = new_len };
        }
    }.run;

    for (rpo_blocks) |bid| {
        const bi = bid.index();
        const blk = vfunc.blockConst(bid);
        for (blk.insts.items) |iid| {
            compactRange(old_edits, keep, &before_inst[iid.index()], &new_edits);
            compactRange(old_edits, keep, &after_inst[iid.index()], &new_edits);
        }
        for (0..blk.succs.items.len) |si| {
            const er = &edge_edits[block_edge_base[bi] + si];
            if (er.len == 0) {
                er.* = .{};
                continue;
            }
            const out_start: u32 = @intCast(new_edits.items.len);
            new_edits.appendSliceAssumeCapacity(old_edits[er.start .. er.start + er.len]);
            er.start = out_start;
        }
    }

    edits.deinit(gpa);
    edits.* = new_edits;
    return deleted;
}

/// Forward intra-block pass over `before_inst` / `after_inst` edits that tracks which
/// physical registers currently hold an exact clean copy of a `SpillSlot` (same class
/// and exact `byte_size`). Eliminates redundant `load_spill`s and redundant `store_spill`s
/// into/from the same register+slot, and replaces `load_spill`s with a 0-latency `move_reg`
/// when another register already holds the exact spill slot value.
fn runForwardSpillCachePass(
    gpa: Allocator,
    vfunc: *const VFunc,
    rpo_blocks: []const MBlockId,
    split_state: *const SplitState,
    operand_regs: []const PhysReg,
    before_inst: []ExtraRange,
    after_inst: []ExtraRange,
    edge_edits: []ExtraRange,
    block_edge_base: []const u32,
    edits: *std.ArrayListUnmanaged(Edit),
) Allocator.Error!void {
    if (edits.items.len == 0) return;

    var new_edits: std.ArrayListUnmanaged(Edit) = .empty;
    errdefer new_edits.deinit(gpa);
    try new_edits.ensureTotalCapacity(gpa, edits.items.len);

    const old_edits = edits.items;

    const Cache = struct {
        const NO_ORIGIN: u32 = std.math.maxInt(u32);

        slot: [2][64]SpillSlot = .{ @splat(.none), @splat(.none) },
        size: [2][64]u8 = .{ @splat(0), @splat(0) },
        /// Index in `out` of the `Edit.load_spill` that populated each cached register
        /// (`NO_ORIGIN` if populated by `store_spill` or uncached). Whenever a later edit
        /// hits this cache entry, we clear `out[origin].load_spill.foldable = false` so
        /// target memory-operand folding never elides a load that a later instruction reuses!
        origin_edit: [2][64]u32 = .{ @splat(NO_ORIGIN), @splat(NO_ORIGIN) },

        fn clear(self: *@This()) void {
            self.slot = .{ @splat(.none), @splat(.none) };
            self.size = .{ @splat(0), @splat(0) };
            self.origin_edit = .{ @splat(NO_ORIGIN), @splat(NO_ORIGIN) };
        }

        fn invalidateReg(self: *@This(), rc: RegClass, r: PhysReg) void {
            const ci = @backingInt(rc);
            self.slot[ci][r.index()] = .none;
            self.origin_edit[ci][r.index()] = NO_ORIGIN;
        }

        fn invalidateMask(self: *@This(), rc: RegClass, mask: u64) void {
            var m = mask;
            const ci = @backingInt(rc);
            while (m != 0) {
                const idx: usize = @ctz(m);
                m &= m - 1;
                self.slot[ci][idx] = .none;
                self.origin_edit[ci][idx] = NO_ORIGIN;
            }
        }

        /// Invalidates cached FP spill reloads wider than 8 bytes (e.g. AAPCS64
        /// `v8..v15` across calls) without evicting preserved 64-bit `d8..d15` values.
        fn invalidateWideFpMask(self: *@This(), mask: u64) void {
            var m = mask;
            const ci = @backingInt(RegClass.fp);
            while (m != 0) {
                const idx: usize = @ctz(m);
                m &= m - 1;
                if (self.size[ci][idx] > 8) {
                    self.slot[ci][idx] = .none;
                    self.origin_edit[ci][idx] = NO_ORIGIN;
                }
            }
        }

        fn invalidateSlot(self: *@This(), s: SpillSlot) void {
            for (0..2) |ci| {
                for (0..64) |ri| {
                    if (self.slot[ci][ri] == s) {
                        self.slot[ci][ri] = .none;
                        self.origin_edit[ci][ri] = NO_ORIGIN;
                    }
                }
            }
        }

        fn findSlotReg(self: *const @This(), rc: RegClass, s: SpillSlot, byte_size: u8) ?PhysReg {
            const ci = @backingInt(rc);
            for (0..64) |ri| {
                if (self.slot[ci][ri] == s and self.size[ci][ri] == byte_size) {
                    return PhysReg.fromIndex(@intCast(ri));
                }
            }
            return null;
        }

        fn markOriginUnfoldable(self: *const @This(), ci: usize, r: PhysReg, out: *std.ArrayListUnmanaged(Edit)) void {
            const orig = self.origin_edit[ci][r.index()];
            if (orig != NO_ORIGIN) {
                assert(out.items[orig] == .load_spill);
                out.items[orig].load_spill.foldable = false;
            }
        }

        fn canCache(target: TargetDesc, rc: RegClass, r: PhysReg, byte_size: u8, allow_scratch_gp: bool) bool {
            // Only cache `target.scratch_gp` when the surrounding instruction explicitly
            // guarantees `allow_scratch_gp_temp` (never clobbers scratch internally).
            // Never cache `target.scratch_fp` (FP scratch is not audited scratch-free).
            if (r == target.scratchReg(rc)) {
                if (rc != .gp or !allow_scratch_gp) return false;
            }
            // Require `byte_size >= 4` for GP so sub-32-bit `load_spill` (`movzx`) zero-extension
            // semantics are never bypassed by a 64-bit `move_reg` or stale upper bits from `store_spill`.
            if (rc == .gp and byte_size < 4) return false;
            return true;
        }

        fn processRange(
            self: *@This(),
            alloc: Allocator,
            target: TargetDesc,
            allow_scratch_gp: bool,
            src_edits: []const Edit,
            range: *ExtraRange,
            out: *std.ArrayListUnmanaged(Edit),
        ) Allocator.Error!void {
            if (range.len == 0) {
                range.* = .{};
                return;
            }
            const slice = src_edits[range.start .. range.start + range.len];
            const out_start: u32 = @intCast(out.items.len);

            for (slice) |ed| {
                switch (ed) {
                    .load_spill => |l| {
                        const ci = @backingInt(l.class);
                        const cacheable = canCache(target, l.class, l.dst, l.byte_size, allow_scratch_gp);
                        const allow_hit = cacheable or (l.class == .gp and l.dst == target.scratch_gp and l.byte_size >= 4);
                        if (allow_hit and self.slot[ci][l.dst.index()] == l.slot and self.size[ci][l.dst.index()] == l.byte_size) {
                            // Exact value is ALREADY in `l.dst` — drop redundant reload, and pin
                            // the originating `load_spill` non-foldable so `l.dst` stays materialized!
                            self.markOriginUnfoldable(ci, l.dst, out);
                            continue;
                        }
                        var new_origin: u32 = NO_ORIGIN;
                        if ((l.class == .fp or l.byte_size >= 4) and self.findSlotReg(l.class, l.slot, l.byte_size) != null) {
                            const cached_r = self.findSlotReg(l.class, l.slot, l.byte_size).?;
                            // Another register holds the exact spill value — pin its originating
                            // load non-foldable and emit a reg-reg move instead of a memory load!
                            self.markOriginUnfoldable(ci, cached_r, out);
                            new_origin = self.origin_edit[ci][cached_r.index()];
                            try out.append(alloc, .{ .move_reg = .{
                                .class = l.class,
                                .dst = l.dst,
                                .src = cached_r,
                                .byte_size = l.byte_size,
                            } });
                        } else {
                            new_origin = @intCast(out.items.len);
                            try out.append(alloc, ed);
                        }
                        if (cacheable) {
                            self.slot[ci][l.dst.index()] = l.slot;
                            self.size[ci][l.dst.index()] = l.byte_size;
                            self.origin_edit[ci][l.dst.index()] = new_origin;
                        } else {
                            self.slot[ci][l.dst.index()] = .none;
                            self.origin_edit[ci][l.dst.index()] = NO_ORIGIN;
                        }
                    },
                    .store_spill => |s| {
                        const ci = @backingInt(s.class);
                        const cacheable = canCache(target, s.class, s.src, s.byte_size, allow_scratch_gp);
                        if (cacheable and
                            self.slot[ci][s.src.index()] == s.slot and
                            self.size[ci][s.src.index()] == s.byte_size)
                        {
                            // Slot `s.slot` ALREADY holds the exact value in `s.src` (e.g.
                            // `after_inst: load_spill(r, save)` -> `before_inst: store_spill(r, save)`):
                            // drop the redundant store without altering the cache!
                            self.markOriginUnfoldable(ci, s.src, out);
                            continue;
                        }
                        // Also drop immediate `load_spill(r, s, w) -> store_spill(s, r, w)` pairs
                        // within the same edit range even when `r == scratch` or `w < 4` (e.g.
                        // narrow `u8`/`bool` spilled loop phis in `parseHeaders`).
                        if (out.items.len > out_start) {
                            const prev_idx = out.items.len - 1;
                            if (out.items[prev_idx] == .load_spill) {
                                const pl = out.items[prev_idx].load_spill;
                                if (pl.class == s.class and pl.dst == s.src and pl.slot == s.slot and pl.byte_size == s.byte_size) {
                                    out.items[prev_idx].load_spill.foldable = false;
                                    continue;
                                }
                            }
                        }
                        try out.append(alloc, ed);
                        self.invalidateSlot(s.slot);
                        // Do NOT cache `scratch_gp` after `remat(scratch_gp) + store_spill(s, scratch_gp)`:
                        // x86_64 `emitEditsSkipping` may fuse that pair into `mov $imm32, [disp]` without
                        // materializing `scratch_gp`, so a later `load_spill` rewritten to `move_reg(dst, r10)`
                        // would read stale garbage.
                        const prev_was_scratch_remat = s.class == .gp and s.src == target.scratch_gp and
                            out.items.len >= 2 + out_start and
                            out.items[out.items.len - 2] == .remat and
                            out.items[out.items.len - 2].remat.class == .gp and
                            out.items[out.items.len - 2].remat.dst == target.scratch_gp;
                        if (cacheable and !prev_was_scratch_remat) {
                            self.slot[ci][s.src.index()] = s.slot;
                            self.size[ci][s.src.index()] = s.byte_size;
                            self.origin_edit[ci][s.src.index()] = NO_ORIGIN;
                        }
                    },
                    .move_reg => |m| {
                        try out.append(alloc, ed);
                        const ci = @backingInt(m.class);
                        const src_slot = self.slot[ci][m.src.index()];
                        const src_sz = self.size[ci][m.src.index()];
                        const src_orig = self.origin_edit[ci][m.src.index()];
                        if (src_slot != .none and src_sz == m.byte_size and canCache(target, m.class, m.dst, m.byte_size, allow_scratch_gp)) {
                            self.slot[ci][m.dst.index()] = src_slot;
                            self.size[ci][m.dst.index()] = src_sz;
                            self.origin_edit[ci][m.dst.index()] = src_orig;
                        } else {
                            self.slot[ci][m.dst.index()] = .none;
                            self.origin_edit[ci][m.dst.index()] = NO_ORIGIN;
                        }
                    },
                    .remat => |r| {
                        try out.append(alloc, ed);
                        self.invalidateReg(r.class, r.dst);
                        // FP constant rematerialization (e.g. x86_64 `fconst_bits`) may clobber `scratch_gp`.
                        if (r.class == .fp) self.invalidateReg(.gp, target.scratch_gp);
                    },
                }
            }

            const new_len: u32 = @intCast(out.items.len - out_start);
            range.* = if (new_len == 0) .{} else .{
                .start = out_start,
                .len = new_len,
            };
        }
    };

    var cache: Cache = .{};
    for (rpo_blocks) |bid| {
        const bi = bid.index();
        const blk = vfunc.blockConst(bid);
        cache.clear();

        for (blk.insts.items) |iid| {
            const inst = vfunc.insts.items[iid.index()];
            const ops = vfunc.instOperands(iid);
            // Skip rematerialized single-def instructions (matches `isInstRematSkipped`).
            if (inst.flags.is_remat and ops.len == 1 and ops[0].kind == .def) {
                const h = split_state.vreg_homes[ops[0].vreg.index()];
                if (h == .remat and h.remat == iid) {
                    before_inst[iid.index()] = .{};
                    after_inst[iid.index()] = .{};
                    continue;
                }
            }
            // For `.before_terminator` blocks, edge edits run right before `beforeInstEdits(iid)`,
            // so clear cache conservatively before the terminator.
            if (inst.flags.is_terminator and blk.succs.items.len == 1 and
                AllocResult.edgePlacement(vfunc, bid) == .before_terminator)
            {
                cache.clear();
            }

            const inst_preserves_scratch_gp = inst.flags.allow_scratch_gp_temp and
                !inst.flags.is_call and
                !inst.flags.is_terminator and
                (inst.clobbers_gp & vfunc.target.scratch_gp.mask()) == 0;

            try cache.processRange(gpa, vfunc.target, inst_preserves_scratch_gp, old_edits, &before_inst[iid.index()], &new_edits);

            // Invalidate every register modified or clobbered by `iid` (and `scratch_gp`
            // unless `iid` is explicitly proven scratch-free via `allow_scratch_gp_temp`).
            const op_regs = operand_regs[inst.operands.start .. inst.operands.start + inst.operands.len];
            for (ops, op_regs) |op, pr| {
                if (op.kind != .use and pr != .none) {
                    cache.invalidateReg(vfunc.vregInfo(op.vreg).class, pr);
                }
            }
            cache.invalidateMask(.gp, inst.clobbers_gp);
            cache.invalidateMask(.fp, inst.clobbers_fp);
            if (inst.flags.is_call and vfunc.target.fp_call_clobbers_wide != 0) {
                cache.invalidateWideFpMask(vfunc.target.fp_call_clobbers_wide);
            }
            if (!inst_preserves_scratch_gp) {
                cache.invalidateReg(.gp, vfunc.target.scratch_gp);
            }
            cache.invalidateReg(.fp, vfunc.target.scratch_fp);

            try cache.processRange(gpa, vfunc.target, inst_preserves_scratch_gp, old_edits, &after_inst[iid.index()], &new_edits);
        }

        // Eliminate redundant `store_spill` / `load_spill` pairs on outgoing edge edits
        // (e.g. spilled loop-carried phis copying `slot X -> reg -> slot X` on backedges).
        // Snapshot `cache` per sibling edge so mutations on edge 0 never leak into edge 1!
        // For `.before_terminator` single-successor blocks, edge edits execute BEFORE the
        // terminator's `before_inst` edits, so start from a clean cache conservatively.
        const edge_base_cache: Cache = if (blk.succs.items.len == 1 and AllocResult.edgePlacement(vfunc, bid) == .before_terminator)
            .{}
        else
            cache;
        for (0..blk.succs.items.len) |si| {
            const er = &edge_edits[block_edge_base[bi] + si];
            if (er.len == 0) {
                er.* = .{};
                continue;
            }
            var edge_cache = edge_base_cache;
            try edge_cache.processRange(gpa, vfunc.target, false, old_edits, er, &new_edits);
        }
    }

    edits.deinit(gpa);
    edits.* = new_edits;
}

/// Test entrypoint exposing `runForwardSpillCachePass` without requiring a full `SplitState`.
pub fn runForwardSpillCachePassForTest(
    gpa: Allocator,
    vfunc: *const VFunc,
    rpo_blocks: []const MBlockId,
    operand_regs: []const PhysReg,
    before_inst: []ExtraRange,
    after_inst: []ExtraRange,
    edge_edits: []ExtraRange,
    block_edge_base: []const u32,
    edits: *std.ArrayListUnmanaged(Edit),
) Allocator.Error!void {
    const empty_homes = try gpa.alloc(Location, vfunc.vregs.items.len);
    defer gpa.free(empty_homes);
    @memset(empty_homes, .none);
    const dummy: SplitState = .{
        .vreg_homes = empty_homes,
        .is_split = &.{},
        .vreg_span_ranges = &.{},
        .all_spans = &.{},
        .block_rpo_idx = &.{},
        .is_split_call_inst = &.{},
        .any_split = false,
    };
    try runForwardSpillCachePass(
        gpa,
        vfunc,
        rpo_blocks,
        &dummy,
        operand_regs,
        before_inst,
        after_inst,
        edge_edits,
        block_edge_base,
        edits,
    );
}

/// Backward intra-block pass that deletes dead `load_spill`, `move_reg`, and `remat` edits
/// whose destination register is guaranteed to be overwritten at full width before any read,
/// call, terminator, or block exit.
///
/// Why: Under high register pressure (e.g. ChaCha20), `legalizeInst` emits `after_inst[i]:
/// load_spill(r, save)` followed by `before_inst[i+1]: store_spill(r, save)` (removed by the
/// forward cache pass) and immediately overwrites `r` with another reload or def. Deleting the
/// dead restore removes both the redundant memory load and unlocks follow-up reload coalescing.
///
/// How: Tracks `dead_width[rc][reg]` backwards per block (`0` = potentially live).
/// - All registers start live (`0`) at block exit and before calls/returns/terminators/edge-edits.
/// - GP `load_spill` / `move_reg` / `remat` and `>= 4`-byte GP `VInst` defs unconditionally
///   overwrite all 64 bits (zero-extending on x86_64 and AArch64), so `kill_width = 8`; 1B/2B
///   GP `VInst` defs are partial-reg writes (`kill_width = 0`, never kill an earlier load).
/// - FP writes only kill widths `<= byte_size` so a 16B XMM load never kills a 32B YMM load.
/// - A `foldable` `before_inst` `load_spill` may be elided by target memory-operand folding,
///   so it only marks `dst` dead if `dst` is ALSO guaranteed overwritten by or after the
///   following `VInst` (`dead_after_inst[ci][dst] >= kill_width`).
fn eliminateDeadBlockSpillLoads(
    gpa: Allocator,
    vfunc: *const VFunc,
    rpo_blocks: []const MBlockId,
    split_state: *const SplitState,
    operand_regs: []const PhysReg,
    before_inst: []ExtraRange,
    after_inst: []ExtraRange,
    edge_edits: []ExtraRange,
    block_edge_base: []const u32,
    edits: *std.ArrayListUnmanaged(Edit),
) Allocator.Error!u32 {
    const old_edits = edits.items;
    if (old_edits.len == 0) return 0;

    const keep = try gpa.alloc(bool, old_edits.len);
    defer gpa.free(keep);
    @memset(keep, true);

    const target = vfunc.target;
    var deleted: u32 = 0;

    const processReverse = struct {
        fn run(
            tgt: TargetDesc,
            all_edits: []const Edit,
            range: ExtraRange,
            keep_mask: []bool,
            dead_w: *[2][64]u8,
            dead_after: *const [2][64]u8,
            del_count: *u32,
        ) void {
            if (range.len == 0) return;
            var ei: usize = range.len;
            while (ei > 0) {
                ei -= 1;
                const abs_idx = range.start + ei;
                const ed = all_edits[abs_idx];
                switch (ed) {
                    .load_spill => |l| {
                        const ci = @backingInt(l.class);
                        const di = l.dst.index();
                        const req_w: u8 = if (l.class == .gp) 8 else l.byte_size;
                        const kill_w: u8 = if (l.class == .gp) 8 else l.byte_size;
                        if (l.dst != tgt.scratchReg(l.class) and dead_w[ci][di] >= req_w) {
                            keep_mask[abs_idx] = false;
                            del_count.* += 1;
                        } else if (!l.foldable or dead_after[ci][di] >= kill_w) {
                            dead_w[ci][di] = @max(dead_w[ci][di], kill_w);
                        }
                    },
                    .store_spill => |s| {
                        dead_w[@backingInt(s.class)][s.src.index()] = 0;
                    },
                    .move_reg => |m| {
                        const ci = @backingInt(m.class);
                        const di = m.dst.index();
                        const si = m.src.index();
                        const req_w: u8 = if (m.class == .gp) 8 else m.byte_size;
                        const kill_w: u8 = if (m.class == .gp) 8 else m.byte_size;
                        if (m.dst != tgt.scratchReg(m.class) and dead_w[ci][di] >= req_w) {
                            keep_mask[abs_idx] = false;
                            del_count.* += 1;
                        } else {
                            dead_w[ci][di] = @max(dead_w[ci][di], kill_w);
                            dead_w[ci][si] = 0;
                        }
                    },
                    .remat => |r| {
                        const ci = @backingInt(r.class);
                        const di = r.dst.index();
                        const req_w: u8 = if (r.class == .gp) 8 else r.byte_size;
                        const kill_w: u8 = if (r.class == .gp) 8 else r.byte_size;
                        if (r.dst != tgt.scratchReg(r.class) and dead_w[ci][di] >= req_w) {
                            keep_mask[abs_idx] = false;
                            del_count.* += 1;
                        } else {
                            dead_w[ci][di] = @max(dead_w[ci][di], kill_w);
                        }
                    },
                }
            }
        }
    }.run;

    const zero_dead: [2][64]u8 = .{ @splat(0), @splat(0) };

    for (rpo_blocks) |bid| {
        const blk = vfunc.blockConst(bid);
        var dead_w: [2][64]u8 = zero_dead;

        var k: usize = blk.insts.items.len;
        while (k > 0) {
            k -= 1;
            const iid = blk.insts.items[k];
            const inst = vfunc.insts.items[iid.index()];
            const ops = vfunc.instOperands(iid);
            if (inst.flags.is_remat and ops.len == 1 and ops[0].kind == .def) {
                const h = split_state.vreg_homes[ops[0].vreg.index()];
                if (h == .remat and h.remat == iid) continue;
            }

            // 1. Walk `after_inst` edits in reverse (`after_inst` loads are never foldable).
            processReverse(target, old_edits, after_inst[iid.index()], keep, &dead_w, &zero_dead, &deleted);

            // 2. Step backward across `VInst` `iid`, recording `dead_after` for foldable
            //    `before_inst` reload verification.
            var dead_after: [2][64]u8 = zero_dead;
            if (inst.flags.is_call or inst.flags.is_ret or inst.flags.is_terminator) {
                dead_w = zero_dead;
            } else {
                dead_after = dead_w;
                const op_regs = operand_regs[inst.operands.start .. inst.operands.start + inst.operands.len];
                for (ops, op_regs) |op, pr| {
                    if (op.kind == .def and pr != .none) {
                        const info = vfunc.vregInfo(op.vreg);
                        const ci = @backingInt(info.class);
                        const kill_w: u8 = if (info.class == .gp)
                            (if (info.byte_size >= 4) 8 else 0)
                        else
                            info.byte_size;
                        if (kill_w > 0) {
                            dead_after[ci][pr.index()] = @max(dead_after[ci][pr.index()], kill_w);
                            dead_w[ci][pr.index()] = @max(dead_w[ci][pr.index()], kill_w);
                        }
                    }
                }
                // Any operand read by `iid` (including `.early_def` / tied `.use`) is LIVE before `iid`.
                for (ops, op_regs) |op, pr| {
                    if (op.kind != .def and pr != .none) {
                        const ci = @backingInt(vfunc.vregInfo(op.vreg).class);
                        dead_w[ci][pr.index()] = 0;
                    }
                }
                // Conservatively treat clobbered and scratch registers as potentially read/live.
                var cm_gp = inst.clobbers_gp | target.scratch_gp.mask();
                while (cm_gp != 0) {
                    const idx: usize = @ctz(cm_gp);
                    cm_gp &= cm_gp - 1;
                    dead_w[@backingInt(RegClass.gp)][idx] = 0;
                }
                var cm_fp = inst.clobbers_fp | target.scratch_fp.mask();
                while (cm_fp != 0) {
                    const idx: usize = @ctz(cm_fp);
                    cm_fp &= cm_fp - 1;
                    dead_w[@backingInt(RegClass.fp)][idx] = 0;
                }
            }

            // 3. Walk `before_inst` edits in reverse.
            processReverse(target, old_edits, before_inst[iid.index()], keep, &dead_w, &dead_after, &deleted);

            // Edge edits for `.before_terminator` blocks execute immediately before the
            // terminator's `before_inst`, so conservatively mark all regs live above them.
            if (inst.flags.is_terminator and blk.succs.items.len == 1 and
                AllocResult.edgePlacement(vfunc, bid) == .before_terminator)
            {
                dead_w = zero_dead;
            }
        }
    }

    if (deleted == 0) return 0;

    // Compact surviving edits in-place into a fresh flat buffer and update all ranges.
    var new_edits: std.ArrayListUnmanaged(Edit) = .empty;
    errdefer new_edits.deinit(gpa);
    try new_edits.ensureTotalCapacity(gpa, old_edits.len - deleted);

    const compactRange = struct {
        fn run(src: []const Edit, keep_mask: []const bool, range: *ExtraRange, out: *std.ArrayListUnmanaged(Edit)) void {
            if (range.len == 0) {
                range.* = .{};
                return;
            }
            const out_start: u32 = @intCast(out.items.len);
            for (range.start..range.start + range.len) |abs_idx| {
                if (keep_mask[abs_idx]) {
                    out.appendAssumeCapacity(src[abs_idx]);
                }
            }
            const new_len: u32 = @intCast(out.items.len - out_start);
            range.* = if (new_len == 0) .{} else .{ .start = out_start, .len = new_len };
        }
    }.run;

    for (rpo_blocks) |bid| {
        const bi = bid.index();
        const blk = vfunc.blockConst(bid);
        for (blk.insts.items) |iid| {
            compactRange(old_edits, keep, &before_inst[iid.index()], &new_edits);
            compactRange(old_edits, keep, &after_inst[iid.index()], &new_edits);
        }
        for (0..blk.succs.items.len) |si| {
            const er = &edge_edits[block_edge_base[bi] + si];
            if (er.len == 0) {
                er.* = .{};
                continue;
            }
            const out_start: u32 = @intCast(new_edits.items.len);
            new_edits.appendSliceAssumeCapacity(old_edits[er.start .. er.start + er.len]);
            er.start = out_start;
        }
    }

    edits.deinit(gpa);
    edits.* = new_edits;
    return deleted;
}

/// Lightweight per-block forward spill-cache hint used by `LegalizeCtx` during
/// forward-order `legalizeInst` traversal.
///
/// Why: Always selecting `@ctz(avail & ~lt_mask)` causes consecutive spilled-pointer
/// stores interleaved with spilled-value ALU ops (e.g. ChaCha20/BLAKE3 epilogues) to
/// repeatedly clobber the cached `out`/`cv` pointer register, defeating
/// `runForwardSpillCachePass` 14–16 times in a row.
///
/// How: Tracks which `(slot, byte_size)` is currently sitting unmodified in each free
/// register in forward execution order (mirroring `runForwardSpillCachePass`):
/// 1. When a spilled `.use` needs a free reg and its `(slot, byte_size)` is already in a
///    free reg `r`, pick `r` so `runForwardSpillCachePass` deletes the `load_spill`!
/// 2. Otherwise prefer a free reg NOT currently holding another cached slot (`free_mask & ~cached_mask`)
///    so unrelated temps/defs avoid evicting cached pointers like `out`/`cv`.
/// Purely a preference hint among already-free regs — `runForwardSpillCachePass` remains
/// the sole authoritative proof of load elimination.
const BlockCacheHint = struct {
    cached_slot: [2][64]SpillSlot = .{ @splat(.none), @splat(.none) },
    cached_size: [2][64]u8 = .{ @splat(0), @splat(0) },
    /// Monotonic access stamp per `(class, reg)` for LRU eviction when every register
    /// in `free_mask` already holds a cached spill slot (keeps hot pointers like `out`/`cv`
    /// pinned while evicting stale single-use word reloads!).
    last_tick: [2][64]u32 = .{ @splat(0), @splat(0) },
    cached_mask: [2]u64 = .{ 0, 0 },
    tick: u32 = 1,

    fn clear(self: *BlockCacheHint) void {
        self.cached_slot = .{ @splat(.none), @splat(.none) };
        self.cached_size = .{ @splat(0), @splat(0) };
        self.last_tick = .{ @splat(0), @splat(0) };
        self.cached_mask = .{ 0, 0 };
        self.tick = 1;
    }

    fn set(self: *BlockCacheHint, rc: RegClass, r: PhysReg, slot: SpillSlot, byte_size: u8) void {
        const ci = @backingInt(rc);
        const ri = r.index();
        self.cached_slot[ci][ri] = slot;
        self.cached_size[ci][ri] = byte_size;
        self.last_tick[ci][ri] = self.tick;
        self.tick +|= 1;
        self.cached_mask[ci] |= r.mask();
    }

    fn invalidateReg(self: *BlockCacheHint, rc: RegClass, r: PhysReg) void {
        const ci = @backingInt(rc);
        const ri = r.index();
        self.cached_slot[ci][ri] = .none;
        self.cached_size[ci][ri] = 0;
        self.last_tick[ci][ri] = 0;
        self.cached_mask[ci] &= ~r.mask();
    }

    fn invalidateMask(self: *BlockCacheHint, rc: RegClass, mask: u64) void {
        const ci = @backingInt(rc);
        var m = mask & self.cached_mask[ci];
        while (m != 0) {
            const ri: usize = @ctz(m);
            m &= m - 1;
            self.cached_slot[ci][ri] = .none;
            self.cached_size[ci][ri] = 0;
            self.last_tick[ci][ri] = 0;
        }
        self.cached_mask[ci] &= ~mask;
    }

    fn invalidateSlot(self: *BlockCacheHint, slot: SpillSlot) void {
        for (0..2) |ci| {
            var m = self.cached_mask[ci];
            while (m != 0) {
                const ri: u6 = @intCast(@ctz(m));
                m &= m - 1;
                if (self.cached_slot[ci][ri] == slot) {
                    self.cached_slot[ci][ri] = .none;
                    self.cached_size[ci][ri] = 0;
                    self.last_tick[ci][ri] = 0;
                    self.cached_mask[ci] &= ~(@as(u64, 1) << ri);
                }
            }
        }
    }

    fn findCachedReg(self: *const BlockCacheHint, rc: RegClass, free_mask: u64, slot_opt: ?SpillSlot, byte_size: u8) ?PhysReg {
        const ci = @backingInt(rc);
        if (slot_opt) |s| {
            if (rc == .fp or byte_size >= 4) {
                var m = free_mask & self.cached_mask[ci];
                while (m != 0) {
                    const ri: u6 = @intCast(@ctz(m));
                    m &= m - 1;
                    if (self.cached_slot[ci][ri] == s and self.cached_size[ci][ri] == byte_size) {
                        return PhysReg.fromIndex(ri);
                    }
                }
            }
        }
        return null;
    }

    /// Selects a free register from `free_mask` (`!= 0`), preferring:
    /// 1. An exact `(slot, byte_size)` match already cached in `free_mask` (100% cache hit!),
    /// 2. A free register NOT holding another cached slot (`free_mask & ~cached_mask`),
    /// 3. The least-recently-used (minimum `last_tick`) cached register in `free_mask` so
    ///    repeatedly accessed spilled pointers (`out`, `cv`) survive across single-use reloads!
    fn pickFreeReg(self: *const BlockCacheHint, rc: RegClass, free_mask: u64, slot_opt: ?SpillSlot, byte_size: u8) PhysReg {
        assert(free_mask != 0);
        if (self.findCachedReg(rc, free_mask, slot_opt, byte_size)) |hit| return hit;
        const ci = @backingInt(rc);
        const uncached = free_mask & ~self.cached_mask[ci];
        if (uncached != 0) return PhysReg.fromIndex(@intCast(@ctz(uncached)));

        var best_ri: u6 = @intCast(@ctz(free_mask));
        var best_tick: u32 = self.last_tick[ci][best_ri];
        var m = free_mask & (free_mask - 1);
        while (m != 0) {
            const ri: u6 = @intCast(@ctz(m));
            m &= m - 1;
            const t = self.last_tick[ci][ri];
            if (t < best_tick) {
                best_tick = t;
                best_ri = ri;
            }
        }
        return PhysReg.fromIndex(best_ri);
    }

    /// Def-aware free-register selector for spilled non-tied `.use` operands (e.g. a load's
    /// spilled base pointer):
    /// 1. Exact cache hit outside `avoid_mask` (0 reloads AND survives this instruction's def!).
    /// 2. Exact cache hit inside `free_mask` (0 reloads right now!).
    /// 3. Otherwise (must reload), avoid `avoid_mask` when non-empty and pick from the HIGH
    ///    end (`63 - @clz`) of already-used/caller-saved uncached free registers so the newly
    ///    reloaded pointer sits opposite linear scan's low-bit `@ctz` def assignments (killing
    ///    cascading self-clobber reloads like BLAKE3's 8x `cv` prologue loads!).
    fn pickFreeRegUse(
        self: *const BlockCacheHint,
        rc: RegClass,
        free_mask: u64,
        avoid_mask: u64,
        prefer_mask: u64,
        slot_opt: ?SpillSlot,
        byte_size: u8,
    ) PhysReg {
        assert(free_mask != 0);
        const non_def = free_mask & ~avoid_mask;
        if (non_def != 0) {
            if (self.findCachedReg(rc, non_def, slot_opt, byte_size)) |hit| return hit;
        }
        if (self.findCachedReg(rc, free_mask, slot_opt, byte_size)) |hit| return hit;

        const cand = if (non_def != 0) non_def else free_mask;
        const ci = @backingInt(rc);
        const uncached = cand & ~self.cached_mask[ci];
        if (uncached != 0) {
            const pool = if ((uncached & prefer_mask) != 0) (uncached & prefer_mask) else uncached;
            return PhysReg.fromIndex(@intCast(63 - @clz(pool)));
        }

        var best_ri: u6 = @intCast(@ctz(cand));
        var best_tick: u32 = self.last_tick[ci][best_ri];
        var m = cand & (cand - 1);
        while (m != 0) {
            const ri: u6 = @intCast(@ctz(m));
            m &= m - 1;
            const t = self.last_tick[ci][ri];
            if (t < best_tick) {
                best_tick = t;
                best_ri = ri;
            }
        }
        return PhysReg.fromIndex(best_ri);
    }

    fn applyEdits(self: *BlockCacheHint, target: TargetDesc, edits_slice: []const Edit) void {
        for (edits_slice) |ed| {
            switch (ed) {
                .load_spill => |l| {
                    if (l.dst != target.scratchReg(l.class) and (l.class == .fp or l.byte_size >= 4)) {
                        self.set(l.class, l.dst, l.slot, l.byte_size);
                    } else {
                        self.invalidateReg(l.class, l.dst);
                    }
                },
                .store_spill => |s| {
                    self.invalidateSlot(s.slot);
                    if (s.src != target.scratchReg(s.class) and (s.class == .fp or s.byte_size >= 4)) {
                        self.set(s.class, s.src, s.slot, s.byte_size);
                    }
                },
                .move_reg => |m| {
                    const ci = @backingInt(m.class);
                    const si = m.src.index();
                    const s_slot = self.cached_slot[ci][si];
                    const s_sz = self.cached_size[ci][si];
                    if (s_slot != .none and s_sz == m.byte_size and m.dst != target.scratchReg(m.class) and
                        (m.class == .fp or m.byte_size >= 4))
                    {
                        self.set(m.class, m.dst, s_slot, s_sz);
                    } else {
                        self.invalidateReg(m.class, m.dst);
                    }
                },
                .remat => |rm| self.invalidateReg(rm.class, rm.dst),
            }
        }
    }
};

const LegalizeCtx = struct {
    gpa: Allocator,
    vfunc: *const VFunc,
    split_state: *const SplitState,
    inst_pos: []const u32,
    operand_regs: []PhysReg,
    spill_slots: *std.ArrayListUnmanaged(SpillSlotInfo),
    edits: *std.ArrayListUnmanaged(Edit),
    cycle_tmp_slot: *SpillSlot,
    save_slot_pool: *[4]std.ArrayListUnmanaged(SpillSlot),
    func_used_regs: [2]u64 = .{ 0, 0 },
    cache_hint: BlockCacheHint = .{},

    fn acquireSaveSlot(self: *LegalizeCtx, used_counts: *[4]usize, byte_size: u8) Allocator.Error!SpillSlot {
        const cls: usize = if (byte_size <= 8) 0 else if (byte_size <= 16) 1 else if (byte_size <= 32) 2 else 3;
        const pool = &self.save_slot_pool[cls];
        const idx = used_counts[cls];
        used_counts[cls] = idx + 1;
        if (idx < pool.items.len) {
            const slot = pool.items[idx];
            if (cls == 3) {
                const slot_info = &self.spill_slots.items[slot.index()];
                if (byte_size > slot_info.size) {
                    slot_info.size = byte_size;
                    slot_info.alignment = spillAlign(byte_size);
                }
            }
            return slot;
        }
        const slot_sz: u8 = switch (cls) {
            0 => 8,
            1 => 16,
            2 => 32,
            else => byte_size,
        };
        const slot = try allocSpillSlot(self.gpa, self.spill_slots, slot_sz);
        try pool.append(self.gpa, slot);
        return slot;
    }

    fn legalizeInst(
        self: *LegalizeCtx,
        bid: MBlockId,
        iid: VInstId,
        live_after: []const u64,
        before_range: *ExtraRange,
        after_range: *ExtraRange,
    ) AllocError!void {
        _ = bid;
        const inst = self.vfunc.insts.items[iid.index()];
        const pos = self.inst_pos[iid.index()];
        const def_pos = pos + 2;
        const is_split_call = self.split_state.is_split_call_inst[iid.index()];
        const op_range = inst.operands;
        const ops = self.vfunc.operands.items[op_range.start .. op_range.start + op_range.len];
        const op_regs = self.operand_regs[op_range.start .. op_range.start + op_range.len];
        const target = self.vfunc.target;

        // If this instruction is rematerialized at its uses, skip its original definition completely.
        if (inst.flags.is_remat and ops.len == 1 and ops[0].kind == .def) {
            const h = self.split_state.homeAtPos(ops[0].vreg, def_pos);
            if (h == .remat and h.remat == iid) {
                before_range.* = .{};
                after_range.* = .{};
                return;
            }
        }

        // Compute live-through register bitmasks (vregs live after inst EXCEPT defs of inst).
        // For intra-block split calls (`is_split_call == true`), a live-through VReg may have
        // distinct pre-call (`pos`), call-bridge (`pos + 1`), and post-call (`pos + 2`) homes:
        // we track split transitions explicitly in `split_lts` and keep `non_split_lt_*` for
        // steady-state live-through registers handled by the fast save/restore path.
        const SplitLiveThrough = struct {
            vreg: VReg,
            loc_in: Location,
            loc_mid: Location,
            loc_out: Location,
        };
        var split_lts: std.ArrayListUnmanaged(SplitLiveThrough) = .empty;
        defer split_lts.deinit(self.gpa);

        var live_through_gp: u64 = 0;
        var live_through_fp: u64 = 0;
        var non_split_lt_gp: u64 = 0;
        var non_split_lt_fp: u64 = 0;
        var non_split_lt_fp_wide: u64 = 0;
        // Also track max byte size of any live-through vreg per phys reg (for exact save/restore width).
        var lt_size_gp: [64]u8 = @splat(8);
        var lt_size_fp: [64]u8 = @splat(8);

        for (live_after, 0..) |word_val, wi| {
            var bits = word_val;
            while (bits != 0) {
                const tz: usize = @ctz(bits);
                bits &= bits - 1;
                const vi = wi * 64 + tz;
                if (vi >= self.vfunc.vregs.items.len) continue;
                const v = VReg.fromIndex(@intCast(vi));
                if (isDefOfInst(ops, v)) continue;
                const loc_in = self.split_state.homeAtPos(v, pos);
                if (is_split_call and self.split_state.is_split[vi]) {
                    const loc_mid = self.split_state.homeAtPos(v, pos + 1);
                    const loc_out = self.split_state.homeAtPos(v, def_pos);
                    if (!loc_in.eql(loc_mid) or !loc_mid.eql(loc_out)) {
                        try split_lts.append(self.gpa, .{
                            .vreg = v,
                            .loc_in = loc_in,
                            .loc_mid = loc_mid,
                            .loc_out = loc_out,
                        });
                        if (loc_mid == .reg) {
                            const info = self.vfunc.vregInfo(v);
                            const r = loc_mid.reg;
                            if (info.class == .gp) {
                                live_through_gp |= r.mask();
                            } else {
                                live_through_fp |= r.mask();
                            }
                        }
                        continue;
                    }
                }
                if (loc_in == .reg) {
                    const info = self.vfunc.vregInfo(v);
                    const r = loc_in.reg;
                    if (info.class == .gp) {
                        live_through_gp |= r.mask();
                        non_split_lt_gp |= r.mask();
                        lt_size_gp[r.index()] = @max(lt_size_gp[r.index()], info.byte_size);
                    } else {
                        live_through_fp |= r.mask();
                        non_split_lt_fp |= r.mask();
                        if (info.byte_size > 8) non_split_lt_fp_wide |= r.mask();
                        lt_size_fp[r.index()] = @max(lt_size_fp[r.index()], info.byte_size);
                    }
                }
            }
        }

        // Per-class masks of registers already assigned to uses / defs of this instruction.
        var used_use_gp: u64 = 0;
        var used_use_fp: u64 = 0;
        var used_def_gp: u64 = 0;
        var used_def_fp: u64 = 0;

        // Safe non-scratch-clobbering GP instructions explicitly marked `allow_scratch_gp_temp`
        // may borrow `target.scratch_gp` for AT MOST ONE temporary GP operand when all
        // allocatable GP registers are live-through, avoiding emergency save/restore traffic!
        const can_use_scratch_gp = inst.flags.allow_scratch_gp_temp and
            !inst.flags.is_call and
            !inst.flags.is_terminator and
            (inst.clobbers_gp & target.scratch_gp.mask()) == 0;

        // 2a. Assign fixed uses first.
        for (ops, 0..) |op, oi| {
            if (op.kind != .use or op.constraint != .fixed) continue;
            const r = op.constraint.fixed;
            op_regs[oi] = r;
            if (self.vfunc.vregInfo(op.vreg).class == .gp) {
                used_use_gp |= r.mask();
            } else {
                used_use_fp |= r.mask();
            }
        }

        // Reserve fixed defs & fixed early_defs in `used_def_*` so tied/any defs don't collide.
        for (ops, 0..) |op, oi| {
            if (op.kind == .use or op.constraint != .fixed) continue;
            const r = op.constraint.fixed;
            op_regs[oi] = r;
            if (self.vfunc.vregInfo(op.vreg).class == .gp) {
                used_def_gp |= r.mask();
                if (op.kind == .early_def) used_use_gp |= r.mask();
            } else {
                used_def_fp |= r.mask();
                if (op.kind == .early_def) used_use_fp |= r.mask();
            }
        }

        // 2b. Assign tied defs and their partner uses.
        for (ops, 0..) |op, oi| {
            if (op.kind != .def or op.constraint != .tied) continue;
            const use_idx = op.constraint.tied;
            const u_op = ops[use_idx];
            const rc = self.vfunc.vregInfo(op.vreg).class;
            const allocatable = target.allocatableMask(rc);
            const lt_mask = if (rc == .gp) live_through_gp else live_through_fp;
            const u_mask = if (rc == .gp) &used_use_gp else &used_use_fp;
            const d_mask = if (rc == .gp) &used_def_gp else &used_def_fp;

            var chosen: PhysReg = .none;
            if (op_regs[use_idx] != .none) {
                // Partner use already had a fixed reg: tied def MUST use it.
                chosen = op_regs[use_idx];
                if ((d_mask.* & chosen.mask()) != 0) return error.InvalidOperand;
            } else {
                const blocked = u_mask.* | d_mask.*;
                const avail = allocatable & ~blocked;
                if (avail == 0) return error.InsufficientRegisters;

                const u_home = self.split_state.homeAtPos(u_op.vreg, pos);
                const d_home = self.split_state.homeAtPos(op.vreg, def_pos);
                const u_live_through = testBit(live_after, u_op.vreg.index()) and !isDefOfInst(ops, u_op.vreg);

                // Check if picking `d_home` would collide with another `.use` operand's home
                // (which forces a 3-move swap cycle before the instruction!).
                var d_home_used_by_other = false;
                if (d_home == .reg) {
                    for (ops, 0..) |other_op, oj| {
                        if (oj == use_idx or other_op.kind != .use) continue;
                        if (self.split_state.homeAtPos(other_op.vreg, pos).eql(d_home)) {
                            d_home_used_by_other = true;
                            break;
                        }
                    }
                }

                // Prefer u_home if u dies here and u_home is available (0 pre-copy, and avoids
                // 3-move swap cycles when d_home holds another use of this instruction!).
                if (u_home == .reg and !u_live_through and (avail & u_home.reg.mask()) != 0 and
                    (d_home == .spill or d_home.eql(u_home) or d_home_used_by_other))
                {
                    chosen = u_home.reg;
                } else if (d_home == .reg and (avail & d_home.reg.mask()) != 0 and (lt_mask & d_home.reg.mask()) == 0) {
                    // Prefer d_home if it doesn't clobber a live-through reg (0 post-copy).
                    chosen = d_home.reg;
                } else if ((avail & ~lt_mask) != 0) {
                    const pref_slot: ?SpillSlot = if (u_home == .spill) u_home.spill else null;
                    chosen = self.cache_hint.pickFreeReg(rc, avail & ~lt_mask, pref_slot, self.vfunc.vregInfo(u_op.vreg).byte_size);
                } else if (rc == .gp and can_use_scratch_gp and ((used_use_gp | used_def_gp) & target.scratch_gp.mask()) == 0) {
                    chosen = target.scratch_gp;
                } else {
                    chosen = PhysReg.fromIndex(@intCast(@ctz(avail)));
                }
            }

            op_regs[use_idx] = chosen;
            op_regs[oi] = chosen;
            u_mask.* |= chosen.mask();
            d_mask.* |= chosen.mask();
        }

        // Precompute physical registers that this instruction's defs/clobbers will overwrite
        // (including `.any` defs whose linear-scan home is `.reg`) so Step 2c avoids loading
        // a spilled use operand into a register that this very instruction immediately clobbers.
        var inst_def_gp: u64 = used_def_gp | inst.clobbers_gp;
        var inst_def_fp: u64 = used_def_fp | inst.clobbers_fp;
        for (ops, 0..) |op, oi| {
            if (op.kind == .use or op_regs[oi] != .none) continue;
            const d_home = self.split_state.homeAtPos(op.vreg, def_pos);
            if (d_home == .reg) {
                if (self.vfunc.vregInfo(op.vreg).class == .gp) {
                    inst_def_gp |= d_home.reg.mask();
                } else {
                    inst_def_fp |= d_home.reg.mask();
                }
            }
        }

        // 2c. Assign remaining `.any` uses.
        for (ops, 0..) |op, oi| {
            if (op.kind != .use or op_regs[oi] != .none) continue;
            const rc = self.vfunc.vregInfo(op.vreg).class;
            const allocatable = target.allocatableMask(rc);
            const lt_mask = if (rc == .gp) live_through_gp else live_through_fp;
            const u_mask = if (rc == .gp) &used_use_gp else &used_use_fp;

            // If another already-assigned use holds the EXACT same VReg, safely reuse its PhysReg!
            var reuse_reg: PhysReg = .none;
            for (ops, 0..) |other, oj| {
                if (other.kind == .use and other.vreg == op.vreg and op_regs[oj] != .none) {
                    reuse_reg = op_regs[oj];
                    break;
                }
            }
            if (reuse_reg != .none) {
                op_regs[oi] = reuse_reg;
                continue;
            }

            const avail = allocatable & ~u_mask.*;
            const home = self.split_state.homeAtPos(op.vreg, pos);
            var chosen: PhysReg = .none;
            if (home == .reg and (avail & home.reg.mask()) != 0) {
                chosen = home.reg;
            } else if ((avail & ~lt_mask) != 0) {
                const pref_slot: ?SpillSlot = if (home == .spill) home.spill else null;
                const avoid_mask = if (rc == .gp) inst_def_gp else inst_def_fp;
                const pref_regs = self.func_used_regs[@backingInt(rc)];
                chosen = self.cache_hint.pickFreeRegUse(rc, avail & ~lt_mask, avoid_mask, pref_regs, pref_slot, self.vfunc.vregInfo(op.vreg).byte_size);
            } else if (inst.flags.is_terminator) {
                // Terminators cannot emit after_inst restores; use reserved scratch if all
                // allocatable regs hold live-through values.
                const scr = target.scratchReg(rc);
                if ((u_mask.* & scr.mask()) != 0) return error.InsufficientRegisters;
                chosen = scr;
            } else if (rc == .gp and can_use_scratch_gp and ((used_use_gp | used_def_gp) & target.scratch_gp.mask()) == 0) {
                chosen = target.scratch_gp;
            } else if (avail != 0) {
                chosen = PhysReg.fromIndex(@intCast(@ctz(avail)));
            } else {
                return error.InsufficientRegisters;
            }

            op_regs[oi] = chosen;
            u_mask.* |= chosen.mask();
        }

        // 2d. Assign remaining `.any` early_defs (must not overlap uses OR defs).
        for (ops, 0..) |op, oi| {
            if (op.kind != .early_def or op_regs[oi] != .none) continue;
            const rc = self.vfunc.vregInfo(op.vreg).class;
            const allocatable = target.allocatableMask(rc);
            const lt_mask = if (rc == .gp) live_through_gp else live_through_fp;
            const u_mask = if (rc == .gp) &used_use_gp else &used_use_fp;
            const d_mask = if (rc == .gp) &used_def_gp else &used_def_fp;

            const avail = allocatable & ~(u_mask.* | d_mask.* | inst.clobbersMask(rc));
            if (avail == 0) return error.InsufficientRegisters;
            const home = self.split_state.homeAtPos(op.vreg, def_pos);
            const chosen: PhysReg = if (home == .reg and (avail & home.reg.mask()) != 0 and (lt_mask & home.reg.mask()) == 0)
                home.reg
            else if ((avail & ~lt_mask) != 0)
                self.cache_hint.pickFreeReg(rc, avail & ~lt_mask, null, 0)
            else if (rc == .gp and can_use_scratch_gp and ((used_use_gp | used_def_gp) & target.scratch_gp.mask()) == 0)
                target.scratch_gp
            else
                PhysReg.fromIndex(@intCast(@ctz(avail)));

            op_regs[oi] = chosen;
            u_mask.* |= chosen.mask();
            d_mask.* |= chosen.mask();
        }

        // 2e. Assign remaining `.any` normal defs (may overlap dying uses, not other defs).
        for (ops, 0..) |op, oi| {
            if (op.kind != .def or op_regs[oi] != .none) continue;
            const rc = self.vfunc.vregInfo(op.vreg).class;
            const allocatable = target.allocatableMask(rc);
            const lt_mask = if (rc == .gp) live_through_gp else live_through_fp;
            const d_mask = if (rc == .gp) &used_def_gp else &used_def_fp;

            const avail = allocatable & ~d_mask.*;
            if (avail == 0) return error.InsufficientRegisters;
            const home = self.split_state.homeAtPos(op.vreg, def_pos);
            const chosen: PhysReg = if (home == .reg and (avail & home.reg.mask()) != 0 and (lt_mask & home.reg.mask()) == 0)
                home.reg
            else if ((avail & ~lt_mask) != 0)
                self.cache_hint.pickFreeReg(rc, avail & ~lt_mask, null, 0)
            else if (rc == .gp and can_use_scratch_gp and (used_def_gp & target.scratch_gp.mask()) == 0)
                target.scratch_gp
            else
                PhysReg.fromIndex(@intCast(@ctz(avail)));

            op_regs[oi] = chosen;
            d_mask.* |= chosen.mask();
        }

        // 3. Build pre-inst parallel copies and compute modified/clobbered masks.
        var pre_copies: std.ArrayListUnmanaged(ParallelCopy) = .empty;
        defer pre_copies.deinit(self.gpa);

        var pre_dst_gp: u64 = 0;
        var pre_dst_fp: u64 = 0;

        for (ops, 0..) |op, oi| {
            if (op.kind != .use) continue;
            const dst_reg = op_regs[oi];
            const src_loc = self.split_state.homeAtPos(op.vreg, pos);
            if (src_loc == .none) return error.InvalidOperand;
            const info = self.vfunc.vregInfo(op.vreg);
            const dst_loc: Location = .{ .reg = dst_reg };
            if (dst_loc.eql(src_loc)) continue;

            // Deduplicate if two uses of the same VReg share the same dst_reg.
            var dup = false;
            for (pre_copies.items) |pc| {
                if (pc.class == info.class and pc.dst.eql(dst_loc)) {
                    assert(pc.src.eql(src_loc));
                    dup = true;
                    break;
                }
            }
            if (dup) continue;

            try pre_copies.append(self.gpa, .{
                .class = info.class,
                .dst = dst_loc,
                .src = src_loc,
                .byte_size = info.byte_size,
                // Single-instruction `.use` reload from a spill slot is foldable unless a
                // subsequent cache hit in `optimizeBlockSpillReloads` pins it non-foldable!
                .foldable = (src_loc == .spill),
            });
            if (info.class == .gp) {
                pre_dst_gp |= dst_reg.mask();
            } else {
                pre_dst_fp |= dst_reg.mask();
            }
        }

        // Any steady-state live-through register written by pre_copies, defs, or inst clobbers
        // must be saved before pre_copies and restored in after_inst.
        const save_gp = non_split_lt_gp & (pre_dst_gp | used_def_gp | inst.clobbers_gp);
        const wide_call_clob_fp = if (inst.flags.is_call) target.fp_call_clobbers_wide else 0;
        const save_fp = (non_split_lt_fp & (pre_dst_fp | used_def_fp | inst.clobbers_fp)) |
            (non_split_lt_fp_wide & wide_call_clob_fp);

        if (inst.flags.is_terminator and (save_gp != 0 or save_fp != 0)) {
            return error.InsufficientRegisters;
        }

        var post_copies: std.ArrayListUnmanaged(ParallelCopy) = .empty;
        defer post_copies.deinit(self.gpa);

        var save_used_counts: [4]usize = @splat(0);

        // Emit intra-block call-boundary live-through transitions (`loc_in -> loc_mid` in
        // `pre_copies` and `loc_mid -> loc_out` in `post_copies`, both strictly non-foldable!).
        for (split_lts.items) |slt| {
            const info = self.vfunc.vregInfo(slt.vreg);
            switch (slt.loc_mid) {
                .reg => |r| {
                    const rb = r.mask();
                    const conflict_mask = if (info.class == .gp)
                        (pre_dst_gp | used_def_gp | inst.clobbers_gp | (if (!slt.loc_in.eql(slt.loc_mid)) used_use_gp else 0))
                    else
                        (pre_dst_fp | used_def_fp | inst.clobbers_fp | (if (info.byte_size > 8) wide_call_clob_fp else 0) | (if (!slt.loc_in.eql(slt.loc_mid)) used_use_fp else 0));
                    if ((rb & conflict_mask) != 0) {
                        // `r` cannot hold `vreg` across this call (collides with call operand/clobber);
                        // route `loc_in -> save_slot` before the call and `save_slot -> loc_out` after!
                        const slot = try self.acquireSaveSlot(&save_used_counts, info.byte_size);
                        try pre_copies.append(self.gpa, .{
                            .class = info.class,
                            .dst = .{ .spill = slot },
                            .src = slt.loc_in,
                            .byte_size = info.byte_size,
                            .foldable = false,
                        });
                        if (slt.loc_out != .none and slt.loc_out != .remat) {
                            try post_copies.append(self.gpa, .{
                                .class = info.class,
                                .dst = slt.loc_out,
                                .src = .{ .spill = slot },
                                .byte_size = info.byte_size,
                                .foldable = false,
                            });
                        }
                    } else {
                        if (!slt.loc_in.eql(slt.loc_mid)) {
                            try pre_copies.append(self.gpa, .{
                                .class = info.class,
                                .dst = slt.loc_mid,
                                .src = slt.loc_in,
                                .byte_size = info.byte_size,
                                .foldable = false,
                            });
                        }
                        if (!slt.loc_mid.eql(slt.loc_out) and slt.loc_out != .none and slt.loc_out != .remat) {
                            try post_copies.append(self.gpa, .{
                                .class = info.class,
                                .dst = slt.loc_out,
                                .src = slt.loc_mid,
                                .byte_size = info.byte_size,
                                .foldable = false,
                            });
                        }
                    }
                },
                .spill => {
                    if (!slt.loc_in.eql(slt.loc_mid)) {
                        try pre_copies.append(self.gpa, .{
                            .class = info.class,
                            .dst = slt.loc_mid,
                            .src = slt.loc_in,
                            .byte_size = info.byte_size,
                            .foldable = false,
                        });
                    }
                    if (!slt.loc_mid.eql(slt.loc_out) and slt.loc_out != .none and slt.loc_out != .remat) {
                        try post_copies.append(self.gpa, .{
                            .class = info.class,
                            .dst = slt.loc_out,
                            .src = slt.loc_mid,
                            .byte_size = info.byte_size,
                            .foldable = false,
                        });
                    }
                },
                .remat => {
                    if (!slt.loc_mid.eql(slt.loc_out) and slt.loc_out != .none and slt.loc_out != .remat) {
                        try post_copies.append(self.gpa, .{
                            .class = info.class,
                            .dst = slt.loc_out,
                            .src = slt.loc_mid,
                            .byte_size = info.byte_size,
                            .foldable = false,
                        });
                    }
                },
                .none => return error.InvalidOperand,
            }
        }

        // Emit before_inst edits: (1) save evicted live-through regs, (2) pre_copies.
        const before_start: u32 = @intCast(self.edits.items.len);

        var saved_slots_gp: [64]SpillSlot = @splat(.none);
        var saved_slots_fp: [64]SpillSlot = @splat(.none);
        {
            var m = save_gp;
            while (m != 0) {
                const idx: u6 = @intCast(@ctz(m));
                m &= m - 1;
                const slot = try self.acquireSaveSlot(&save_used_counts, lt_size_gp[idx]);
                saved_slots_gp[idx] = slot;
                try self.edits.append(self.gpa, .{ .store_spill = .{
                    .class = .gp,
                    .slot = slot,
                    .src = PhysReg.fromIndex(idx),
                    .byte_size = lt_size_gp[idx],
                } });
            }
        }
        {
            var m = save_fp;
            while (m != 0) {
                const idx: u6 = @intCast(@ctz(m));
                m &= m - 1;
                const slot = try self.acquireSaveSlot(&save_used_counts, lt_size_fp[idx]);
                saved_slots_fp[idx] = slot;
                try self.edits.append(self.gpa, .{ .store_spill = .{
                    .class = .fp,
                    .slot = slot,
                    .src = PhysReg.fromIndex(idx),
                    .byte_size = lt_size_fp[idx],
                } });
            }
        }

        if (pre_copies.items.len > 0) {
            try resolveParallelCopies(
                self.gpa,
                target,
                pre_copies.items,
                self.spill_slots,
                self.cycle_tmp_slot,
                self.edits,
            );
        }
        before_range.* = .{
            .start = before_start,
            .len = @intCast(self.edits.items.len - before_start),
        };

        // 4. Emit after_inst parallel copy: def writebacks + live-through restores + split restores!
        for (ops, 0..) |op, oi| {
            if (op.kind == .use) continue;
            const src_reg = op_regs[oi];
            const dst_loc = self.split_state.homeAtPos(op.vreg, def_pos);
            if (dst_loc == .none) continue;
            const src_loc: Location = .{ .reg = src_reg };
            if (dst_loc.eql(src_loc)) continue;
            const info = self.vfunc.vregInfo(op.vreg);
            try post_copies.append(self.gpa, .{
                .class = info.class,
                .dst = dst_loc,
                .src = src_loc,
                .byte_size = info.byte_size,
            });
        }

        {
            var m = save_gp;
            while (m != 0) {
                const idx: u6 = @intCast(@ctz(m));
                m &= m - 1;
                try post_copies.append(self.gpa, .{
                    .class = .gp,
                    .dst = .{ .reg = PhysReg.fromIndex(idx) },
                    .src = .{ .spill = saved_slots_gp[idx] },
                    .byte_size = lt_size_gp[idx],
                });
            }
        }
        {
            var m = save_fp;
            while (m != 0) {
                const idx: u6 = @intCast(@ctz(m));
                m &= m - 1;
                try post_copies.append(self.gpa, .{
                    .class = .fp,
                    .dst = .{ .reg = PhysReg.fromIndex(idx) },
                    .src = .{ .spill = saved_slots_fp[idx] },
                    .byte_size = lt_size_fp[idx],
                });
            }
        }

        const after_start: u32 = @intCast(self.edits.items.len);
        if (post_copies.items.len > 0) {
            assert(!inst.flags.is_terminator);
            try resolveParallelCopies(
                self.gpa,
                target,
                post_copies.items,
                self.spill_slots,
                self.cycle_tmp_slot,
                self.edits,
            );
        }
        after_range.* = .{
            .start = after_start,
            .len = @intCast(self.edits.items.len - after_start),
        };

        // 5. Advance forward spill-cache hint across `before_inst` -> `iid` -> `after_inst`
        //    (mirroring `runForwardSpillCachePass` in exact forward execution order!).
        if (inst.flags.is_call or inst.flags.is_terminator) {
            self.cache_hint.clear();
        } else {
            self.cache_hint.applyEdits(target, self.edits.items[before_range.start .. before_range.start + before_range.len]);
            self.cache_hint.invalidateMask(.gp, used_def_gp | inst.clobbers_gp);
            self.cache_hint.invalidateMask(.fp, used_def_fp | inst.clobbers_fp);
            self.cache_hint.applyEdits(target, self.edits.items[after_range.start .. after_range.start + after_range.len]);
        }
    }
};

/// Resolves simultaneous parallel copies into sequential `Edit`s using at most
/// one reserved scratch register per class (plus a reusable temp spill slot
/// only if a pure spill-to-spill cycle exists).
pub fn resolveParallelCopies(
    gpa: Allocator,
    target: TargetDesc,
    input: []const ParallelCopy,
    spill_slots: *std.ArrayListUnmanaged(SpillSlotInfo),
    cycle_tmp_slot: *SpillSlot,
    out_edits: *std.ArrayListUnmanaged(Edit),
) Allocator.Error!void {
    if (input.len == 0) return;

    // Work on a mutable copy with no-ops filtered out.
    var work: std.ArrayListUnmanaged(ParallelCopy) = .empty;
    defer work.deinit(gpa);
    try work.ensureTotalCapacity(gpa, input.len);
    for (input) |pc| {
        if (!pc.dst.eql(pc.src)) {
            work.appendAssumeCapacity(pc);
        }
    }

    // Keep all copies (including dst == scratch) in `work` so source-dependency
    // ordering never overwrites a register before a scratch-destined copy reads it.
    var scratch_occupied: [2]bool = .{ false, false };
    var scratch_size: [2]u8 = .{ 8, 8 };
    // Dedicated slot for temporarily preserving a live `scratch` register around a
    // `spill <- spill` / `spill <- remat` move. Kept strictly distinct from `cycle_tmp_slot`
    // so saving `scratch` can NEVER overwrite a value staged in `cycle_tmp_slot`!
    var scratch_save_slot: SpillSlot = .none;

    const ensureSlot = struct {
        fn get(
            alloc: Allocator,
            slots: *std.ArrayListUnmanaged(SpillSlotInfo),
            slot_ptr: *SpillSlot,
            min_sz: u8,
        ) Allocator.Error!SpillSlot {
            if (slot_ptr.* == .none) {
                slot_ptr.* = try allocSpillSlot(alloc, slots, min_sz);
            } else {
                const slot_info = &slots.items[slot_ptr.*.index()];
                if (min_sz > slot_info.size) {
                    slot_info.size = min_sz;
                    slot_info.alignment = spillAlign(min_sz);
                }
            }
            return slot_ptr.*;
        }
    }.get;

    while (work.items.len > 0) {
        // Track whether any remaining copy in `work` reads a reserved scratch register
        // (e.g. `post_copies` storing a `legalizeInst` `%r10` temp def back to its spill slot)
        // and accumulate the widest read size across all such copies so saving/restoring
        // `scratch` never truncates an 8-byte live value to 4 bytes.
        var scratch_read_in_work: [2]bool = .{ false, false };
        var read_scratch_size: [2]u8 = .{ 0, 0 };
        for (work.items) |item| {
            if (item.src == .reg and item.src.reg == target.scratchReg(item.class)) {
                const ci = @backingInt(item.class);
                scratch_read_in_work[ci] = true;
                read_scratch_size[ci] = @max(read_scratch_size[ci], item.byte_size);
            }
        }

        // 1. Look for a ready copy whose `dst` is NOT read as `src` by any remaining copy.
        //    Prefer non-scratch destinations first so `scratch` stays free for cycles/spill-moves.
        var ready_non_scratch: ?usize = null;
        var ready_spill_with_occ_scratch: ?usize = null;
        var ready_scratch_needs_read: ?usize = null;
        var ready_scratch_any: ?usize = null;

        for (work.items, 0..) |cand, ci| {
            var dst_is_read = false;
            for (work.items) |other| {
                if (locationsOverlap(cand.class, cand.dst, other.class, other.src)) {
                    dst_is_read = true;
                    break;
                }
            }
            if (dst_is_read) continue;

            const is_scratch_dst = cand.dst == .reg and cand.dst.reg == target.scratchReg(cand.class);
            const scratch_busy = scratch_occupied[@backingInt(cand.class)] or scratch_read_in_work[@backingInt(cand.class)];
            if (!is_scratch_dst) {
                // Defer `spill <- spill` or `spill <- remat` if its class's scratch reg is busy.
                if (cand.dst == .spill and (cand.src == .spill or cand.src == .remat) and scratch_busy) {
                    ready_spill_with_occ_scratch = ci;
                    continue;
                }
                ready_non_scratch = ci;
                break;
            } else {
                ready_scratch_any = ci;
                // Check if `cand.src` is overwritten by some other remaining copy!
                for (work.items) |other| {
                    if (locationsOverlap(other.class, other.dst, cand.class, cand.src)) {
                        ready_scratch_needs_read = ci;
                        break;
                    }
                }
            }
        }

        if (ready_non_scratch) |ri| {
            const pc = work.swapRemove(ri);
            try emitSingleMove(gpa, target, pc, out_edits);
            continue;
        }

        // If a scratch-destined copy reads a `src` that is about to be clobbered by a cycle,
        // emit it BEFORE breaking the cycle (and mark its class's scratch occupied).
        if (ready_scratch_needs_read) |ri| {
            const pc = work.swapRemove(ri);
            try emitSingleMove(gpa, target, pc, out_edits);
            scratch_occupied[@backingInt(pc.class)] = true;
            scratch_size[@backingInt(pc.class)] = pc.byte_size;
            continue;
        }

        // If a ready `spill <- spill` or `spill <- remat` copy is deferred solely because
        // `scratch` is occupied/read, preserve `scratch` in dedicated `scratch_save_slot`
        // (distinct from `cycle_tmp_slot`!), emit the copy, and restore `scratch`.
        if (ready_spill_with_occ_scratch) |ri| {
            const pc = work.swapRemove(ri);
            const pci = @backingInt(pc.class);
            const save_sz: u8 = @max(if (scratch_occupied[pci]) scratch_size[pci] else 0, read_scratch_size[pci]);
            const save_slot = try ensureSlot(gpa, spill_slots, &scratch_save_slot, save_sz);
            const scratch = target.scratchReg(pc.class);
            try out_edits.append(gpa, .{ .store_spill = .{
                .class = pc.class,
                .slot = save_slot,
                .src = scratch,
                .byte_size = save_sz,
            } });
            try emitSingleMove(gpa, target, pc, out_edits);
            try out_edits.append(gpa, .{ .load_spill = .{
                .class = pc.class,
                .dst = scratch,
                .slot = save_slot,
                .byte_size = save_sz,
            } });
            continue;
        }

        // Find a non-scratch copy in `work` to break its cycle while scratch is still free
        // (or using `cycle_tmp_slot` if scratch is occupied/read or the cycle has `spill <- spill`).
        var cycle_seed_idx: ?usize = null;
        for (work.items, 0..) |cand, ci| {
            const is_scratch_dst = cand.dst == .reg and cand.dst.reg == target.scratchReg(cand.class);
            if (!is_scratch_dst) {
                cycle_seed_idx = ci;
                break;
            }
        }

        if (cycle_seed_idx == null) {
            // Only scratch-destined copies remain!
            const pc = work.swapRemove(ready_scratch_any.?);
            try emitSingleMove(gpa, target, pc, out_edits);
            scratch_occupied[@backingInt(pc.class)] = true;
            scratch_size[@backingInt(pc.class)] = pc.byte_size;
            continue;
        }

        const c0 = work.items[cycle_seed_idx.?];
        const c0_ci = @backingInt(c0.class);
        const scratch_busy = scratch_occupied[c0_ci] or scratch_read_in_work[c0_ci];
        const has_spill_to_spill = cycleHasSpillToSpill(work.items, c0);
        const can_use_scratch = !has_spill_to_spill and !scratch_busy;

        if (can_use_scratch) {
            // Fast path: break cycle in reserved scratch register (0 stack traffic!).
            const break_copy = findRegDstInCycle(work.items, c0) orelse c0;
            const scratch = target.scratchReg(break_copy.class);
            const tmp_loc: Location = .{ .reg = scratch };
            var save_sz: u8 = break_copy.byte_size;
            for (work.items) |item| {
                if (locationsOverlap(break_copy.class, break_copy.dst, item.class, item.src)) {
                    save_sz = @max(save_sz, item.byte_size);
                }
            }
            try emitSingleMove(gpa, target, .{
                .class = break_copy.class,
                .dst = tmp_loc,
                .src = break_copy.dst,
                .byte_size = save_sz,
            }, out_edits);
            for (work.items) |*item| {
                if (locationsOverlap(break_copy.class, break_copy.dst, item.class, item.src)) {
                    item.src = tmp_loc;
                    item.foldable = false;
                }
            }
        } else {
            // Spill-to-spill cycle or scratch busy: break via reusable `cycle_tmp_slot`.
            // Prefer breaking at a `.reg` dst when scratch is busy so `store_spill` doesn't need scratch.
            const break_copy = if (scratch_busy)
                (findRegDstInCycle(work.items, c0) orelse c0)
            else
                c0;
            var save_sz: u8 = break_copy.byte_size;
            for (work.items) |item| {
                if (locationsOverlap(break_copy.class, break_copy.dst, item.class, item.src)) {
                    save_sz = @max(save_sz, item.byte_size);
                }
            }
            var max_sz: u8 = save_sz;
            for (work.items) |item| max_sz = @max(max_sz, item.byte_size);
            const tmp_slot = try ensureSlot(gpa, spill_slots, cycle_tmp_slot, max_sz);
            const tmp_loc: Location = .{ .spill = tmp_slot };
            const bci = @backingInt(break_copy.class);
            const need_save_scratch = break_copy.dst == .spill and (scratch_occupied[bci] or scratch_read_in_work[bci]);
            if (need_save_scratch) {
                const scr_sz: u8 = @max(if (scratch_occupied[bci]) scratch_size[bci] else 0, read_scratch_size[bci]);
                const save_slot = try ensureSlot(gpa, spill_slots, &scratch_save_slot, scr_sz);
                const scratch = target.scratchReg(break_copy.class);
                try out_edits.append(gpa, .{ .store_spill = .{
                    .class = break_copy.class,
                    .slot = save_slot,
                    .src = scratch,
                    .byte_size = scr_sz,
                } });
                try emitSingleMove(gpa, target, .{
                    .class = break_copy.class,
                    .dst = tmp_loc,
                    .src = break_copy.dst,
                    .byte_size = save_sz,
                }, out_edits);
                try out_edits.append(gpa, .{ .load_spill = .{
                    .class = break_copy.class,
                    .dst = scratch,
                    .slot = save_slot,
                    .byte_size = scr_sz,
                } });
            } else {
                try emitSingleMove(gpa, target, .{
                    .class = break_copy.class,
                    .dst = tmp_loc,
                    .src = break_copy.dst,
                    .byte_size = save_sz,
                }, out_edits);
            }
            for (work.items) |*item| {
                if (locationsOverlap(break_copy.class, break_copy.dst, item.class, item.src)) {
                    item.src = tmp_loc;
                    item.foldable = false;
                }
            }
        }
    }
}

fn locationsOverlap(c_a: RegClass, a: Location, c_b: RegClass, b: Location) bool {
    return switch (a) {
        .none, .remat => false,
        .reg => |ra| b == .reg and c_a == c_b and b.reg == ra,
        .spill => |sa| b == .spill and b.spill == sa,
    };
}

fn cycleHasSpillToSpill(work: []const ParallelCopy, start: ParallelCopy) bool {
    var cur = start;
    for (0..work.len) |_| {
        if (cur.dst == .spill and cur.src == .spill) return true;
        var next: ?ParallelCopy = null;
        for (work) |item| {
            if (locationsOverlap(cur.class, cur.src, item.class, item.dst)) {
                next = item;
                break;
            }
        }
        cur = next orelse return false;
        if (locationsOverlap(cur.class, cur.dst, start.class, start.dst)) return false;
    }
    return false;
}

fn findRegDstInCycle(work: []const ParallelCopy, start: ParallelCopy) ?ParallelCopy {
    var cur = start;
    for (0..work.len) |_| {
        if (cur.dst == .reg) return cur;
        var next: ?ParallelCopy = null;
        for (work) |item| {
            if (locationsOverlap(cur.class, cur.src, item.class, item.dst)) {
                next = item;
                break;
            }
        }
        cur = next orelse return null;
        if (locationsOverlap(cur.class, cur.dst, start.class, start.dst)) return null;
    }
    return null;
}

fn emitSingleMove(
    gpa: Allocator,
    target: TargetDesc,
    pc: ParallelCopy,
    out_edits: *std.ArrayListUnmanaged(Edit),
) Allocator.Error!void {
    switch (pc.dst) {
        .reg => |dst_r| switch (pc.src) {
            .reg => |src_r| {
                if (dst_r != src_r) {
                    try out_edits.append(gpa, .{ .move_reg = .{
                        .class = pc.class,
                        .dst = dst_r,
                        .src = src_r,
                        .byte_size = pc.byte_size,
                    } });
                }
            },
            .spill => |src_s| {
                try out_edits.append(gpa, .{ .load_spill = .{
                    .class = pc.class,
                    .dst = dst_r,
                    .slot = src_s,
                    .byte_size = pc.byte_size,
                    .foldable = pc.foldable,
                } });
            },
            .remat => |inst_id| {
                try out_edits.append(gpa, .{ .remat = .{
                    .class = pc.class,
                    .dst = dst_r,
                    .inst = inst_id,
                    .byte_size = pc.byte_size,
                } });
            },
            .none => unreachable,
        },
        .spill => |dst_s| switch (pc.src) {
            .reg => |src_r| {
                try out_edits.append(gpa, .{ .store_spill = .{
                    .class = pc.class,
                    .slot = dst_s,
                    .src = src_r,
                    .byte_size = pc.byte_size,
                } });
            },
            .spill => |src_s| {
                if (dst_s != src_s) {
                    const scratch = target.scratchReg(pc.class);
                    try out_edits.append(gpa, .{ .load_spill = .{
                        .class = pc.class,
                        .dst = scratch,
                        .slot = src_s,
                        .byte_size = pc.byte_size,
                    } });
                    try out_edits.append(gpa, .{ .store_spill = .{
                        .class = pc.class,
                        .slot = dst_s,
                        .src = scratch,
                        .byte_size = pc.byte_size,
                    } });
                }
            },
            .remat => |inst_id| {
                const scratch = target.scratchReg(pc.class);
                try out_edits.append(gpa, .{ .remat = .{
                    .class = pc.class,
                    .dst = scratch,
                    .inst = inst_id,
                    .byte_size = pc.byte_size,
                } });
                try out_edits.append(gpa, .{ .store_spill = .{
                    .class = pc.class,
                    .slot = dst_s,
                    .src = scratch,
                    .byte_size = pc.byte_size,
                } });
            },
            .none => unreachable,
        },
        .none, .remat => unreachable,
    }
}

fn isDefOfInst(ops: []const Operand, v: VReg) bool {
    for (ops) |op| {
        if (op.kind != .use and op.vreg == v) return true;
    }
    return false;
}

fn allocSpillSlot(
    gpa: Allocator,
    spill_slots: *std.ArrayListUnmanaged(SpillSlotInfo),
    byte_size: u8,
) Allocator.Error!SpillSlot {
    const id = SpillSlot.fromIndex(@intCast(spill_slots.items.len));
    const sz: u16 = @max(@as(u16, byte_size), 1);
    try spill_slots.append(gpa, .{
        .size = sz,
        .alignment = spillAlign(byte_size),
    });
    return id;
}

fn spillAlign(byte_size: u8) u16 {
    if (byte_size <= 1) return 1;
    if (byte_size <= 2) return 2;
    if (byte_size <= 4) return 4;
    if (byte_size <= 8) return 8;
    if (byte_size <= 16) return 16;
    return 32;
}

fn loopWeight(depth: u16) u64 {
    return switch (@min(depth, 4)) {
        0 => 4,
        1 => 128,
        2 => 4096,
        3 => 131072,
        else => 4194304,
    };
}

inline fn setBit(words: []u64, idx: u32) void {
    words[idx >> 6] |= @as(u64, 1) << @intCast(idx & 63);
}

inline fn clearBit(words: []u64, idx: u32) void {
    words[idx >> 6] &= ~(@as(u64, 1) << @intCast(idx & 63));
}

inline fn testBit(words: []const u64, idx: u32) bool {
    return (words[idx >> 6] & (@as(u64, 1) << @intCast(idx & 63))) != 0;
}
