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
    load_spill: struct { class: RegClass, dst: PhysReg, slot: SpillSlot, byte_size: u8 },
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
};

const ClobberPoint = struct {
    pos: u32,
    mask_gp: u64,
    mask_fp: u64,
    avoid_gp: u64 = 0,
    avoid_fp: u64 = 0,
};

const LiveSeg = struct {
    start: u32,
    end: u32,
};

const BlockSpan = struct {
    rpo_idx: u32,
    bid: MBlockId,
    start: u32,
    end: u32,
    use_weight: u64,
    forb: u64,
    avoid: u64,
    is_def_block: bool,
    loc: Location,
};

const SplitState = struct {
    vreg_homes: []Location,
    is_split: []bool,
    vreg_span_ranges: []ExtraRange,
    all_spans: []BlockSpan,
    block_rpo_idx: []u32,
    any_split: bool = false,

    fn deinit(self: *SplitState, gpa: Allocator) void {
        gpa.free(self.is_split);
        gpa.free(self.vreg_span_ranges);
        gpa.free(self.all_spans);
        gpa.free(self.block_rpo_idx);
    }

    inline fn homeOf(self: *const SplitState, v: VReg, bid: MBlockId) Location {
        const vi = v.index();
        if (!self.is_split[vi]) return self.vreg_homes[vi];
        const r = self.vreg_span_ranges[vi];
        const spans = self.all_spans[r.start .. r.start + r.len];
        const target_rpo = self.block_rpo_idx[bid.index()];
        var lo: usize = 0;
        var hi: usize = spans.len;
        while (lo < hi) {
            const mid = lo + (hi - lo) / 2;
            const mr = spans[mid].rpo_idx;
            if (mr < target_rpo) {
                lo = mid + 1;
            } else if (mr > target_rpo) {
                hi = mid;
            } else {
                return spans[mid].loc;
            }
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
    total_len: u32,
    forb: u64,
    avoid: u64,
    splits_done: u8,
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
            if (eff_clobbers_gp != 0 or eff_clobbers_fp != 0 or avoid_gp != 0 or avoid_fp != 0) {
                // 3-point layout: pos = use/early_def start, pos + 1 = clobber, pos + 2 = def.
                try clobbers.append(gpa, .{
                    .pos = cursor + 1,
                    .mask_gp = eff_clobbers_gp,
                    .mask_fp = eff_clobbers_fp,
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

    var split_state: SplitState = .{
        .vreg_homes = vreg_homes,
        .is_split = is_split,
        .vreg_span_ranges = vreg_span_ranges,
        .all_spans = &.{},
        .block_rpo_idx = block_rpo_idx,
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

    // Reusable per-block live bitset for exact backward legalization walk.
    const cur_live = try gpa.alloc(u64, words);
    defer gpa.free(cur_live);

    var legalize_ctx: LegalizeCtx = .{
        .gpa = gpa,
        .vfunc = vfunc,
        .split_state = &split_state,
        .operand_regs = operand_regs,
        .spill_slots = &spill_slots,
        .edits = &edits,
        .cycle_tmp_slot = &cycle_tmp_slot,
        .save_slot_pool = &save_slot_pool,
    };

    for (rpo_blocks) |bid| {
        const bi = bid.index();
        const blk = vfunc.blockConst(bid);

        // Initialize cur_live = live_out[bi].
        if (words > 0) {
            @memcpy(cur_live, live_out[bi * words .. (bi + 1) * words]);
        }

        // Walk instructions in reverse to know exact `live_through` at each instruction.
        var k: usize = blk.insts.items.len;
        while (k > 0) {
            k -= 1;
            const iid = blk.insts.items[k];
            try legalize_ctx.legalizeInst(bid, iid, cur_live, &before_inst[iid.index()], &after_inst[iid.index()]);

            // Update `cur_live` for preceding instruction:
            // live_before = (live_after \ defs) ∪ uses.
            const ops = vfunc.instOperands(iid);
            for (ops) |op| {
                if (op.kind != .use) clearBit(cur_live, op.vreg.index());
            }
            for (ops) |op| {
                if (op.kind == .use) setBit(cur_live, op.vreg.index());
            }
        }

        // Resolve parallel copies on every outgoing edge (block-param args + split live-throughs).
        for (blk.succs.items, 0..) |edge, si| {
            const target_blk = vfunc.blockConst(edge.target);
            const args = vfunc.edgeArgs(edge);
            if (args.len == 0 and !split_state.any_split) continue;

            var copies: std.ArrayListUnmanaged(ParallelCopy) = .empty;
            defer copies.deinit(gpa);

            for (args, target_blk.params.items) |arg_v, param_v| {
                const dst_loc = split_state.homeOf(param_v, edge.target);
                const src_loc = split_state.homeOf(arg_v, bid);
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
                        const src_loc = split_state.homeOf(v, bid);
                        const dst_loc = split_state.homeOf(v, edge.target);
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

    // 5b. Intra-block redundant spill-reload elimination (kills back-to-back reloads
    //     of the exact same spill slot + size, or converts reloads to reg-reg moves).
    try optimizeBlockSpillReloads(
        gpa,
        vfunc,
        rpo_blocks,
        &split_state,
        operand_regs,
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

    // Build exact per-block live spans for every VReg in a single sparse pass over RPO blocks.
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

    var touched_vregs: std.ArrayListUnmanaged(u32) = .empty;
    defer touched_vregs.deinit(gpa);

    const touchPos = struct {
        fn touch(
            alloc: Allocator,
            vi: u32,
            pos: u32,
            w_add: u64,
            is_def: bool,
            stamp: u32,
            stamps: []u32,
            smin: []u32,
            smax: []u32,
            wsum: []u64,
            is_defs: []bool,
            touched: *std.ArrayListUnmanaged(u32),
        ) Allocator.Error!void {
            if (stamps[vi] != stamp) {
                stamps[vi] = stamp;
                smin[vi] = pos;
                smax[vi] = pos;
                wsum[vi] = w_add;
                is_defs[vi] = is_def;
                try touched.append(alloc, vi);
            } else {
                if (pos < smin[vi]) smin[vi] = pos;
                if (pos > smax[vi]) smax[vi] = pos;
                wsum[vi] +|= w_add;
                if (is_def) is_defs[vi] = true;
            }
        }
    }.touch;

    var clobber_cursor: usize = 0;

    for (rpo_blocks, 0..) |bid, rpo_idx| {
        const bi = bid.index();
        const blk = vfunc.blockConst(bid);
        const b_start = block_start[bi];
        const b_end = block_end[bi];
        const stamp: u32 = @intCast(rpo_idx + 1);
        const blk_w = blockWeight(vfunc, bid);
        touched_vregs.clearRetainingCapacity();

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
                        try touchPos(gpa, @intCast(vi), b_start, 0, false, stamp, seen_stamp, blk_smin, blk_smax, blk_wsum, blk_is_def, &touched_vregs);
                    }
                }
                bits = out_slice[wi];
                while (bits != 0) {
                    const tz: usize = @ctz(bits);
                    bits &= bits - 1;
                    const vi = wi * 64 + tz;
                    if (vi < num_vregs) {
                        try touchPos(gpa, @intCast(vi), b_end - 1, 0, false, stamp, seen_stamp, blk_smin, blk_smax, blk_wsum, blk_is_def, &touched_vregs);
                    }
                }
            }
        }

        for (blk.params.items) |p| {
            const vi = p.index();
            def_counts[vi] +|= 1;
            try touchPos(gpa, vi, b_start, blk_w, true, stamp, seen_stamp, blk_smin, blk_smax, blk_wsum, blk_is_def, &touched_vregs);
        }

        for (blk.insts.items) |iid| {
            const pos = inst_pos[iid.index()];
            const inst = vfunc.insts.items[iid.index()];
            const ops = vfunc.instOperands(iid);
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
            for (ops) |op| {
                const vi = op.vreg.index();
                switch (op.kind) {
                    .use => try touchPos(gpa, vi, pos, blk_w, false, stamp, seen_stamp, blk_smin, blk_smax, blk_wsum, blk_is_def, &touched_vregs),
                    .early_def => {
                        def_counts[vi] +|= 1;
                        try touchPos(gpa, vi, pos, blk_w, true, stamp, seen_stamp, blk_smin, blk_smax, blk_wsum, blk_is_def, &touched_vregs);
                        try touchPos(gpa, vi, pos + 2, 0, true, stamp, seen_stamp, blk_smin, blk_smax, blk_wsum, blk_is_def, &touched_vregs);
                    },
                    .def => {
                        def_counts[vi] +|= 1;
                        try touchPos(gpa, vi, pos + 2, blk_w, true, stamp, seen_stamp, blk_smin, blk_smax, blk_wsum, blk_is_def, &touched_vregs);
                    },
                }
                switch (op.constraint) {
                    .fixed => |r| {
                        if (hints[vi] == .none) hints[vi] = r;
                        if (op.kind == .use) {
                            switch (vfunc.vregInfo(op.vreg).class) {
                                .gp => inst_fixed_use_gp |= r.mask(),
                                .fp => inst_fixed_use_fp |= r.mask(),
                            }
                        }
                    },
                    .tied => |use_idx| {
                        const u_vreg = ops[use_idx].vreg;
                        if (tied_uses[vi] == .none) tied_uses[vi] = u_vreg;
                        // Record bidirectional coalescing preference so whichever of {def, use}
                        // allocates first under priority ordering, the other coalesces with it!
                        if (u_vreg != op.vreg and vfunc.vregInfo(u_vreg).class == vfunc.vregInfo(op.vreg).class) {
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
            const args = vfunc.edgeArgs(edge);
            for (args, target_blk.params.items) |a, p| {
                const vi = a.index();
                try touchPos(gpa, vi, b_end - 2, blk_w, false, stamp, seen_stamp, blk_smin, blk_smax, blk_wsum, blk_is_def, &touched_vregs);
                if (a != p and vfunc.vregInfo(a).class == vfunc.vregInfo(p).class) {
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

        // Advance `clobber_cursor` to the slice of `clobbers` inside `[b_start, b_end)`.
        while (clobber_cursor < clobbers.len and clobbers[clobber_cursor].pos < b_start) : (clobber_cursor += 1) {}
        var clobber_end = clobber_cursor;
        while (clobber_end < clobbers.len and clobbers[clobber_end].pos < b_end) : (clobber_end += 1) {}
        const blk_clobbers = clobbers[clobber_cursor..clobber_end];
        clobber_cursor = clobber_end;

        for (touched_vregs.items) |vi| {
            const s = blk_smin[vi];
            const e = blk_smax[vi];
            const rc = vfunc.vregs.items[vi].class;
            var forb: u64 = 0;
            var avoid: u64 = 0;
            for (blk_clobbers) |cp| {
                if (cp.pos > s and cp.pos < e) {
                    forb |= if (rc == .gp) cp.mask_gp else cp.mask_fp;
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
                    .loc = .none,
                },
            });
            span_counts[vi] += 1;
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
    // Because `raw_spans` was collected in increasing `rpo_idx` order, each VReg's
    // slice is automatically sorted by `rpo_idx`!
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
            extra_avoid,
            tied_uses,
            coalesce_partners,
            remat_insts,
            split_state,
        );
    }

    // Phase 1.5: Assign reusable spill slots to all spilled spans (identical slot for
    // every spilled span of the same VReg, reusing slots across disjoint VRegs!).
    try assignSpillSlots(
        gpa,
        vfunc,
        block_start,
        block_end,
        pred_ranges,
        all_preds,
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
    if (a.prio_weight != b.prio_weight) return a.prio_weight > b.prio_weight;
    if (a.total_len != b.total_len) return a.total_len > b.total_len;
    const as = if (a.segs.len > 0) a.segs[0].start else 0;
    const bs = if (b.segs.len > 0) b.segs[0].start else 0;
    if (as != bs) return as < bs;
    return a.vreg.index() < b.vreg.index();
}

fn makeBundle(
    gpa: Allocator,
    vreg: VReg,
    span_indices: []u32,
    all_spans: []const BlockSpan,
    extra_avoid: u64,
    is_remat: bool,
    splits_done: u8,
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
        .total_len = total_len,
        .forb = forb,
        .avoid = avoid,
        .splits_done = splits_done,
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
    in_cur_stamp: []u32,
    cur_stamp: u32,
    in_a_stamp: []u32,
    a_stamp: u32,
) u64 {
    if (words == 0) return 0;
    const vi = vreg.index();
    for (set_a) |si| {
        in_a_stamp[all_spans[si].bid.index()] = a_stamp;
    }

    var cost: u64 = 0;
    for (set_a) |si| {
        const u = all_spans[si].bid;
        const ui = u.index();
        // Outgoing edges `u -> v` where `v` is in `cur \ set_a` and `vreg` is live-through into `v`.
        for (vfunc.blockConst(u).succs.items) |edge| {
            const v = edge.target;
            const tv = v.index();
            if (in_cur_stamp[tv] == cur_stamp and in_a_stamp[tv] != a_stamp) {
                const succ_in = live_in[tv * words .. (tv + 1) * words];
                if (testBit(succ_in, vi) and !isBlockParam(vfunc.blockConst(v), vreg)) {
                    cost +|= splitEdgeWeight(vfunc, u, v, pred_ranges, block_rpo_idx);
                }
            }
        }
        // Incoming edges `p -> u` where `p` is in `cur \ set_a` and `vreg` is live-through into `u`.
        const u_in = live_in[ui * words .. (ui + 1) * words];
        if (testBit(u_in, vi) and !isBlockParam(vfunc.blockConst(u), vreg)) {
            const pr = pred_ranges[ui];
            for (all_preds[pr.start .. pr.start + pr.len]) |p| {
                const pi = p.index();
                if (in_cur_stamp[pi] == cur_stamp and in_a_stamp[pi] != a_stamp) {
                    cost +|= splitEdgeWeight(vfunc, p, u, pred_ranges, block_rpo_idx);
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
    extra_avoid: []const u64,
    tied_uses: []const VReg,
    coalesce_partners: []const VReg,
    remat_insts: []const VInstId,
    split_state: *SplitState,
) Allocator.Error!void {
    const num_blocks = vfunc.blocks.items.len;
    const all_spans = split_state.all_spans;

    const allocatable = vfunc.target.allocatableMask(rc);
    const allocatable_count: u8 = @intCast(@popCount(allocatable));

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

    for (vfunc.vregs.items, 0..) |info, vi| {
        if (info.class != rc) continue;
        const r = split_state.vreg_span_ranges[vi];
        if (r.len == 0) continue;

        try heap.items.ensureUnusedCapacity(gpa, 1);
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
        );
        heap.pushAssumeCapacity(b);
    }

    const caller_saved = vfunc.target.callerSavedMask(rc);
    const callee_saved = vfunc.target.calleeSavedMask(rc);

    var reg_occ: [64]std.ArrayListUnmanaged(LiveSeg) = @splat(.empty);
    defer for (&reg_occ) |*l| l.deinit(gpa);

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

    const in_cur_stamp = try gpa.alloc(u32, num_blocks);
    defer gpa.free(in_cur_stamp);
    @memset(in_cur_stamp, 0);
    const in_a_stamp = try gpa.alloc(u32, num_blocks);
    defer gpa.free(in_a_stamp);
    @memset(in_a_stamp, 0);
    var cur_stamp_gen: u32 = 0;
    var a_stamp_gen: u32 = 0;

    const max_splits_per_vreg: u8 = 4;

    while (heap.pop()) |cur| {
        defer {
            gpa.free(cur.span_indices);
            gpa.free(cur.segs);
        }

        const vi = cur.vreg.index();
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
        var chosen: PhysReg = .none;
        if (allowed != 0 and !blocked_by_term) {
            const pref_mask = if ((allowed & ~cur.avoid) != 0) allowed & ~cur.avoid else allowed;

            // 1a. Try coalescing hints (tied use, block-param/copy partner, already-assigned sibling split, fixed hint).
            const hint_regs = [_]PhysReg{
                findPreferredRegForVReg(tied_uses[vi], split_state, first_rpo),
                findPreferredRegForVReg(coalesce_partners[vi], split_state, first_rpo),
                findPreferredRegForVReg(cur.vreg, split_state, first_rpo),
                hints[vi],
            };
            for (hint_regs, 0..) |hr, hi| {
                if (hr == .none) continue;
                const check_mask = if (hi == 3) allowed else pref_mask;
                if ((check_mask & hr.mask()) == 0) continue;
                if (!segmentsOverlap(reg_occ[hr.index()].items, cur.segs)) {
                    chosen = hr;
                    break;
                }
            }

            // 1b. Scan preferred registers (caller-saved first, then callee-saved), then fallback `allowed`.
            if (chosen == .none) {
                const search_order = [_]u64{
                    pref_mask & caller_saved,
                    pref_mask & callee_saved,
                    pref_mask & ~(caller_saved | callee_saved),
                    (allowed & ~pref_mask) & caller_saved,
                    (allowed & ~pref_mask) & callee_saved,
                    (allowed & ~pref_mask) & ~(caller_saved | callee_saved),
                };
                for (search_order) |mask| {
                    var m = mask;
                    while (m != 0) {
                        const r_idx: u6 = @intCast(@ctz(m));
                        m &= m - 1;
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
            try insertSegsSorted(gpa, &reg_occ[chosen.index()], cur.segs, &seg_scratch);
            for (cur.span_indices) |si| {
                all_spans[si].loc = .{ .reg = chosen };
            }
            recordSpansOnTermCaps(vfunc, term_caps, all_spans, cur.span_indices, cur.vreg);
            continue;
        }

        // 2. No single register fits all of `cur` -> Lazy on-demand block-boundary splitting!
        if (cur.span_indices.len >= 2 and cur.splits_done < max_splits_per_vreg and
            cur.weight > 0 and remat_insts[vi] == .none)
        {
            cur_stamp_gen +%= 1;
            if (cur_stamp_gen == 0) {
                @memset(in_cur_stamp, 0);
                cur_stamp_gen = 1;
            }
            for (cur.span_indices) |si| {
                in_cur_stamp[all_spans[si].bid.index()] = cur_stamp_gen;
            }

            // Strategy 1: Call-boundary split (separate call-free hot blocks from call-crossing blocks).
            if (cur.forb != 0) {
                fit_buf.clearRetainingCapacity();
                rest_buf.clearRetainingCapacity();
                var free_w: u64 = 0;
                for (cur.span_indices) |si| {
                    if (all_spans[si].forb == 0) {
                        try fit_buf.append(gpa, si);
                        free_w +|= all_spans[si].use_weight;
                    } else {
                        try rest_buf.append(gpa, si);
                    }
                }
                if (fit_buf.items.len > 0 and rest_buf.items.len > 0 and free_w > 0) {
                    a_stamp_gen +%= 1;
                    if (a_stamp_gen == 0) {
                        @memset(in_a_stamp, 0);
                        a_stamp_gen = 1;
                    }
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
                        in_cur_stamp,
                        cur_stamp_gen,
                        in_a_stamp,
                        a_stamp_gen,
                    );
                    if (free_w > edge_cost) {
                        // Verify at least one register can actually hold a profitable part of `fit_buf`.
                        var any_reg_fits = false;
                        var rm = allocatable;
                        while (rm != 0) {
                            const r_idx: u6 = @intCast(@ctz(rm));
                            rm &= rm - 1;
                            var avail_w: u64 = 0;
                            for (fit_buf.items) |si| {
                                const sp = all_spans[si];
                                if (!regOverlapsRange(reg_occ[r_idx].items, sp.start, sp.end)) {
                                    avail_w +|= sp.use_weight;
                                }
                            }
                            if (avail_w > edge_cost) {
                                any_reg_fits = true;
                                break;
                            }
                        }
                        if (any_reg_fits) {
                            try heap.items.ensureUnusedCapacity(gpa, 2);
                            const a_spans = try gpa.dupe(u32, fit_buf.items);
                            const ba = makeBundle(gpa, cur.vreg, a_spans, all_spans, extra_avoid[vi], false, cur.splits_done + 1) catch |err| {
                                gpa.free(a_spans);
                                return err;
                            };
                            errdefer {
                                gpa.free(ba.span_indices);
                                gpa.free(ba.segs);
                            }
                            const b_spans = try gpa.dupe(u32, rest_buf.items);
                            const bb = makeBundle(gpa, cur.vreg, b_spans, all_spans, extra_avoid[vi], false, cur.splits_done + 1) catch |err| {
                                gpa.free(b_spans);
                                return err;
                            };
                            heap.pushAssumeCapacity(ba);
                            heap.pushAssumeCapacity(bb);
                            continue;
                        }
                    }
                }
            }

            // Strategy 2: Best-register conflict split (keeps `cur` in a register across non-conflicting
            // loops/regions and splits off conflicting/live-through regions).
            var best_r: PhysReg = .none;
            var best_score: i128 = 0;
            best_fit_buf.clearRetainingCapacity();
            best_rest_buf.clearRetainingCapacity();

            const sibling_reg = findPreferredRegForVReg(cur.vreg, split_state, first_rpo);
            const partner_reg = findPreferredRegForVReg(coalesce_partners[vi], split_state, first_rpo);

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

                a_stamp_gen +%= 1;
                if (a_stamp_gen == 0) {
                    @memset(in_a_stamp, 0);
                    a_stamp_gen = 1;
                }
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
                    in_cur_stamp,
                    cur_stamp_gen,
                    in_a_stamp,
                    a_stamp_gen,
                );
                if (fit_w <= edge_cost) continue;

                var score: i128 = @as(i128, @intCast(fit_w - edge_cost)) * 16;
                if ((fit_avoid & r_bit) == 0) score += 4;
                if (r == sibling_reg or r == partner_reg) score += 2;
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
                var fit_segs: std.ArrayListUnmanaged(LiveSeg) = .empty;
                defer fit_segs.deinit(gpa);
                try fit_segs.ensureTotalCapacity(gpa, best_fit_buf.items.len);
                for (best_fit_buf.items) |si| {
                    const sp = all_spans[si];
                    appendCoalescedSegAssumeCapacity(&fit_segs, sp.start, sp.end);
                    all_spans[si].loc = .{ .reg = best_r };
                }
                try insertSegsSorted(gpa, &reg_occ[best_r.index()], fit_segs.items, &seg_scratch);
                recordSpansOnTermCaps(vfunc, term_caps, all_spans, best_fit_buf.items, cur.vreg);

                try heap.items.ensureUnusedCapacity(gpa, 1);
                const rest_spans = try gpa.dupe(u32, best_rest_buf.items);
                const rest_bundle = makeBundle(gpa, cur.vreg, rest_spans, all_spans, extra_avoid[vi], false, cur.splits_done + 1) catch |err| {
                    gpa.free(rest_spans);
                    return err;
                };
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

fn assignSpillSlots(
    gpa: Allocator,
    vfunc: *const VFunc,
    block_start: []const u32,
    block_end: []const u32,
    pred_ranges: []const ExtraRange,
    all_preds: []const MBlockId,
    split_state: *SplitState,
    spill_slots: *std.ArrayListUnmanaged(SpillSlotInfo),
) Allocator.Error!void {
    const num_vregs = vfunc.vregs.items.len;
    const all_spans = split_state.all_spans;

    var slot_occ: std.ArrayListUnmanaged(std.ArrayListUnmanaged(LiveSeg)) = .empty;
    defer {
        for (slot_occ.items) |*l| l.deinit(gpa);
        slot_occ.deinit(gpa);
    }

    var v_segs: std.ArrayListUnmanaged(LiveSeg) = .empty;
    defer v_segs.deinit(gpa);
    var seg_scratch: std.ArrayListUnmanaged(LiveSeg) = .empty;
    defer seg_scratch.deinit(gpa);

    for (0..num_vregs) |vi| {
        const r = split_state.vreg_span_ranges[vi];
        if (r.len == 0) continue;
        const spans = all_spans[r.start .. r.start + r.len];

        var has_spill = false;
        for (spans) |sp| {
            if (sp.loc == .spill) {
                has_spill = true;
                break;
            }
        }
        if (!has_spill) continue;

        // Collect all program points where this VReg's spill slot may be live or accessed
        // (including boundary edge-copy points into/out of spilled blocks).
        v_segs.clearRetainingCapacity();
        for (spans) |sp| {
            if (sp.loc != .spill) continue;
            try v_segs.append(gpa, .{ .start = sp.start, .end = sp.end });

            const bi = sp.bid.index();
            const pr = pred_ranges[bi];
            for (all_preds[pr.start .. pr.start + pr.len]) |pred_bid| {
                const pt: u32 = if (AllocResult.edgePlacement(vfunc, pred_bid) == .before_terminator)
                    block_end[pred_bid.index()] - 2
                else
                    block_start[bi];
                try v_segs.append(gpa, .{ .start = pt, .end = pt });
            }
            const blk = vfunc.blockConst(sp.bid);
            const sp_placement = AllocResult.edgePlacement(vfunc, sp.bid);
            for (blk.succs.items) |edge| {
                const pt: u32 = if (sp_placement == .before_terminator)
                    block_end[bi] - 2
                else
                    block_start[edge.target.index()];
                try v_segs.append(gpa, .{ .start = pt, .end = pt });
            }
        }

        // Sort and coalesce `v_segs`.
        std.mem.sort(LiveSeg, v_segs.items, {}, struct {
            fn lessThan(_: void, a: LiveSeg, b: LiveSeg) bool {
                if (a.start != b.start) return a.start < b.start;
                return a.end < b.end;
            }
        }.lessThan);
        seg_scratch.clearRetainingCapacity();
        try seg_scratch.ensureTotalCapacity(gpa, v_segs.items.len);
        for (v_segs.items) |sg| {
            appendCoalescedSegAssumeCapacity(&seg_scratch, sg.start, sg.end);
        }
        v_segs.clearRetainingCapacity();
        try v_segs.appendSlice(gpa, seg_scratch.items);

        const byte_size = vfunc.vregs.items[vi].byte_size;
        const need_sz: u16 = @max(@as(u16, byte_size), 1);
        const need_align = spillAlign(byte_size);

        var chosen_slot: SpillSlot = .none;
        for (spill_slots.items, 0..) |sinfo, si| {
            if (sinfo.size != need_sz or sinfo.alignment != need_align) continue;
            if (!segmentsOverlap(slot_occ.items[si].items, v_segs.items)) {
                chosen_slot = SpillSlot.fromIndex(@intCast(si));
                break;
            }
        }
        if (chosen_slot == .none) {
            chosen_slot = try allocSpillSlot(gpa, spill_slots, byte_size);
            try slot_occ.append(gpa, .empty);
        }
        try insertSegsSorted(gpa, &slot_occ.items[chosen_slot.index()], v_segs.items, &seg_scratch);

        for (spans) |*sp| {
            if (sp.loc == .spill) sp.loc = .{ .spill = chosen_slot };
        }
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

/// Forward intra-block pass over `before_inst` / `after_inst` edits that tracks which
/// physical registers currently hold an exact clean copy of a `SpillSlot` (same class
/// and exact `byte_size`). Eliminates redundant `load_spill`s into the same register,
/// and replaces `load_spill`s with a 0-latency `move_reg` when another register already
/// holds the exact spill slot value.
fn optimizeBlockSpillReloads(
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
        slot: [2][64]SpillSlot = .{ @splat(.none), @splat(.none) },
        size: [2][64]u8 = .{ @splat(0), @splat(0) },

        fn clear(self: *@This()) void {
            self.slot = .{ @splat(.none), @splat(.none) };
            self.size = .{ @splat(0), @splat(0) };
        }

        fn invalidateReg(self: *@This(), rc: RegClass, r: PhysReg) void {
            self.slot[@backingInt(rc)][r.index()] = .none;
        }

        fn invalidateMask(self: *@This(), rc: RegClass, mask: u64) void {
            var m = mask;
            const ci = @backingInt(rc);
            while (m != 0) {
                const idx: usize = @ctz(m);
                m &= m - 1;
                self.slot[ci][idx] = .none;
            }
        }

        fn invalidateSlot(self: *@This(), s: SpillSlot) void {
            for (0..2) |ci| {
                for (0..64) |ri| {
                    if (self.slot[ci][ri] == s) self.slot[ci][ri] = .none;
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

        fn canCache(target: TargetDesc, rc: RegClass, r: PhysReg, byte_size: u8) bool {
            // Never cache reserved scratch regs (some target ops implicitly clobber scratch).
            if (r == target.scratchReg(rc)) return false;
            // Require `byte_size >= 4` for GP so sub-32-bit `load_spill` (`movzx`) zero-extension
            // semantics are never bypassed by a 64-bit `move_reg` or stale upper bits from `store_spill`.
            if (rc == .gp and byte_size < 4) return false;
            return true;
        }

        fn processRange(
            self: *@This(),
            alloc: Allocator,
            target: TargetDesc,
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
                        const cacheable = canCache(target, l.class, l.dst, l.byte_size);
                        if (cacheable and self.slot[ci][l.dst.index()] == l.slot and self.size[ci][l.dst.index()] == l.byte_size) {
                            // Exact value is ALREADY in `l.dst` — drop redundant reload!
                            continue;
                        }
                        if ((l.class == .fp or l.byte_size >= 4) and self.findSlotReg(l.class, l.slot, l.byte_size) != null) {
                            const cached_r = self.findSlotReg(l.class, l.slot, l.byte_size).?;
                            // Another register holds the exact spill value — reg-reg move instead of memory load!
                            try out.append(alloc, .{ .move_reg = .{
                                .class = l.class,
                                .dst = l.dst,
                                .src = cached_r,
                                .byte_size = l.byte_size,
                            } });
                        } else {
                            try out.append(alloc, ed);
                        }
                        if (cacheable) {
                            self.slot[ci][l.dst.index()] = l.slot;
                            self.size[ci][l.dst.index()] = l.byte_size;
                        } else {
                            self.slot[ci][l.dst.index()] = .none;
                        }
                    },
                    .store_spill => |s| {
                        try out.append(alloc, ed);
                        self.invalidateSlot(s.slot);
                        const ci = @backingInt(s.class);
                        if (canCache(target, s.class, s.src, s.byte_size)) {
                            self.slot[ci][s.src.index()] = s.slot;
                            self.size[ci][s.src.index()] = s.byte_size;
                        }
                    },
                    .move_reg => |m| {
                        try out.append(alloc, ed);
                        const ci = @backingInt(m.class);
                        const src_slot = self.slot[ci][m.src.index()];
                        const src_sz = self.size[ci][m.src.index()];
                        if (src_slot != .none and src_sz == m.byte_size and canCache(target, m.class, m.dst, m.byte_size)) {
                            self.slot[ci][m.dst.index()] = src_slot;
                            self.size[ci][m.dst.index()] = src_sz;
                        } else {
                            self.slot[ci][m.dst.index()] = .none;
                        }
                    },
                    .remat => |r| {
                        try out.append(alloc, ed);
                        self.invalidateReg(r.class, r.dst);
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

            try cache.processRange(gpa, vfunc.target, old_edits, &before_inst[iid.index()], &new_edits);

            // Invalidate every register modified or clobbered by `iid` (plus reserved scratch regs).
            const op_regs = operand_regs[inst.operands.start .. inst.operands.start + inst.operands.len];
            for (ops, op_regs) |op, pr| {
                if (op.kind != .use and pr != .none) {
                    cache.invalidateReg(vfunc.vregInfo(op.vreg).class, pr);
                }
            }
            cache.invalidateMask(.gp, inst.clobbers_gp);
            cache.invalidateMask(.fp, inst.clobbers_fp);
            cache.invalidateReg(.gp, vfunc.target.scratch_gp);
            cache.invalidateReg(.fp, vfunc.target.scratch_fp);

            try cache.processRange(gpa, vfunc.target, old_edits, &after_inst[iid.index()], &new_edits);
        }

        // Copy edge edits verbatim into `new_edits` and update their ranges.
        for (0..blk.succs.items.len) |si| {
            const er = &edge_edits[block_edge_base[bi] + si];
            if (er.len == 0) {
                er.* = .{};
                continue;
            }
            const out_start: u32 = @intCast(new_edits.items.len);
            try new_edits.appendSlice(gpa, old_edits[er.start .. er.start + er.len]);
            er.start = out_start;
        }
    }

    edits.deinit(gpa);
    edits.* = new_edits;
}

const LegalizeCtx = struct {
    gpa: Allocator,
    vfunc: *const VFunc,
    split_state: *const SplitState,
    operand_regs: []PhysReg,
    spill_slots: *std.ArrayListUnmanaged(SpillSlotInfo),
    edits: *std.ArrayListUnmanaged(Edit),
    cycle_tmp_slot: *SpillSlot,
    save_slot_pool: *[4]std.ArrayListUnmanaged(SpillSlot),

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
        const inst = self.vfunc.insts.items[iid.index()];
        const op_range = inst.operands;
        const ops = self.vfunc.operands.items[op_range.start .. op_range.start + op_range.len];
        const op_regs = self.operand_regs[op_range.start .. op_range.start + op_range.len];
        const target = self.vfunc.target;

        // If this instruction is rematerialized at its uses, skip its original definition completely.
        if (inst.flags.is_remat and ops.len == 1 and ops[0].kind == .def) {
            const h = self.split_state.homeOf(ops[0].vreg, bid);
            if (h == .remat and h.remat == iid) {
                before_range.* = .{};
                after_range.* = .{};
                return;
            }
        }

        // Compute live-through register bitmasks (vregs live after inst EXCEPT defs of inst).
        var live_through_gp: u64 = 0;
        var live_through_fp: u64 = 0;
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
                const home = self.split_state.homeOf(v, bid);
                if (home == .reg) {
                    const info = self.vfunc.vregInfo(v);
                    const r = home.reg;
                    if (info.class == .gp) {
                        live_through_gp |= r.mask();
                        lt_size_gp[r.index()] = @max(lt_size_gp[r.index()], info.byte_size);
                    } else {
                        live_through_fp |= r.mask();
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

                const u_home = self.split_state.homeOf(u_op.vreg, bid);
                const d_home = self.split_state.homeOf(op.vreg, bid);
                const u_live_through = testBit(live_after, u_op.vreg.index()) and !isDefOfInst(ops, u_op.vreg);

                // Check if picking `d_home` would collide with another `.use` operand's home
                // (which forces a 3-move swap cycle before the instruction!).
                var d_home_used_by_other = false;
                if (d_home == .reg) {
                    for (ops, 0..) |other_op, oj| {
                        if (oj == use_idx or other_op.kind != .use) continue;
                        if (self.split_state.homeOf(other_op.vreg, bid).eql(d_home)) {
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
                    chosen = PhysReg.fromIndex(@intCast(@ctz(avail & ~lt_mask)));
                } else {
                    chosen = PhysReg.fromIndex(@intCast(@ctz(avail)));
                }
            }

            op_regs[use_idx] = chosen;
            op_regs[oi] = chosen;
            u_mask.* |= chosen.mask();
            d_mask.* |= chosen.mask();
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
            const home = self.split_state.homeOf(op.vreg, bid);
            var chosen: PhysReg = .none;
            if (home == .reg and (avail & home.reg.mask()) != 0) {
                chosen = home.reg;
            } else if ((avail & ~lt_mask) != 0) {
                chosen = PhysReg.fromIndex(@intCast(@ctz(avail & ~lt_mask)));
            } else if (inst.flags.is_terminator) {
                // Terminators cannot emit after_inst restores; use reserved scratch if all
                // allocatable regs hold live-through values.
                const scr = target.scratchReg(rc);
                if ((u_mask.* & scr.mask()) != 0) return error.InsufficientRegisters;
                chosen = scr;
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
            const home = self.split_state.homeOf(op.vreg, bid);
            const chosen: PhysReg = if (home == .reg and (avail & home.reg.mask()) != 0 and (lt_mask & home.reg.mask()) == 0)
                home.reg
            else if ((avail & ~lt_mask) != 0)
                PhysReg.fromIndex(@intCast(@ctz(avail & ~lt_mask)))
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
            const home = self.split_state.homeOf(op.vreg, bid);
            const chosen: PhysReg = if (home == .reg and (avail & home.reg.mask()) != 0 and (lt_mask & home.reg.mask()) == 0)
                home.reg
            else if ((avail & ~lt_mask) != 0)
                PhysReg.fromIndex(@intCast(@ctz(avail & ~lt_mask)))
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
            const src_loc = self.split_state.homeOf(op.vreg, bid);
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
            });
            if (info.class == .gp) {
                pre_dst_gp |= dst_reg.mask();
            } else {
                pre_dst_fp |= dst_reg.mask();
            }
        }

        // Any live-through register written by pre_copies, defs, or inst clobbers
        // must be saved before pre_copies and restored in after_inst.
        const save_gp = live_through_gp & (pre_dst_gp | used_def_gp | inst.clobbers_gp);
        const save_fp = live_through_fp & (pre_dst_fp | used_def_fp | inst.clobbers_fp);

        if (inst.flags.is_terminator and (save_gp != 0 or save_fp != 0)) {
            return error.InsufficientRegisters;
        }

        // Emit before_inst edits: (1) save evicted live-through regs, (2) pre_copies.
        const before_start: u32 = @intCast(self.edits.items.len);

        var saved_slots_gp: [64]SpillSlot = @splat(.none);
        var saved_slots_fp: [64]SpillSlot = @splat(.none);
        var save_used_counts: [4]usize = @splat(0);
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

        // 4. Emit after_inst parallel copy: def writebacks + live-through restores together!
        var post_copies: std.ArrayListUnmanaged(ParallelCopy) = .empty;
        defer post_copies.deinit(self.gpa);

        for (ops, 0..) |op, oi| {
            if (op.kind == .use) continue;
            const src_reg = op_regs[oi];
            const dst_loc = self.split_state.homeOf(op.vreg, bid);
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

    while (work.items.len > 0) {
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
            if (!is_scratch_dst) {
                // Defer `spill <- spill` or `spill <- remat` if its class's scratch reg is already occupied.
                if (cand.dst == .spill and (cand.src == .spill or cand.src == .remat) and scratch_occupied[@backingInt(cand.class)]) {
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
        // `scratch` is occupied, preserve `scratch` in `cycle_tmp_slot`, emit the copy, and restore `scratch`.
        if (ready_spill_with_occ_scratch) |ri| {
            const pc = work.swapRemove(ri);
            const save_sz = scratch_size[@backingInt(pc.class)];
            if (cycle_tmp_slot.* == .none) {
                cycle_tmp_slot.* = try allocSpillSlot(gpa, spill_slots, save_sz);
            } else {
                const slot_info = &spill_slots.items[cycle_tmp_slot.*.index()];
                if (save_sz > slot_info.size) {
                    slot_info.size = save_sz;
                    slot_info.alignment = spillAlign(save_sz);
                }
            }
            const scratch = target.scratchReg(pc.class);
            try out_edits.append(gpa, .{ .store_spill = .{
                .class = pc.class,
                .slot = cycle_tmp_slot.*,
                .src = scratch,
                .byte_size = save_sz,
            } });
            try emitSingleMove(gpa, target, pc, out_edits);
            try out_edits.append(gpa, .{ .load_spill = .{
                .class = pc.class,
                .dst = scratch,
                .slot = cycle_tmp_slot.*,
                .byte_size = save_sz,
            } });
            continue;
        }

        // Find a non-scratch copy in `work` to break its cycle while scratch is still free
        // (or using `cycle_tmp_slot` if scratch is occupied or the cycle has `spill <- spill`).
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
        const has_spill_to_spill = cycleHasSpillToSpill(work.items, c0);
        const can_use_scratch = !has_spill_to_spill and !scratch_occupied[@backingInt(c0.class)];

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
                }
            }
        } else {
            // Spill-to-spill cycle or scratch occupied: break via reusable temp spill slot.
            // Prefer breaking at a `.reg` dst when scratch is occupied so `store_spill` doesn't need scratch.
            const break_copy = if (scratch_occupied[@backingInt(c0.class)])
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
            if (cycle_tmp_slot.* == .none) {
                cycle_tmp_slot.* = try allocSpillSlot(gpa, spill_slots, max_sz);
            } else {
                const slot_info = &spill_slots.items[cycle_tmp_slot.*.index()];
                if (max_sz > slot_info.size) {
                    slot_info.size = max_sz;
                    slot_info.alignment = spillAlign(max_sz);
                }
            }
            const tmp_loc: Location = .{ .spill = cycle_tmp_slot.* };
            try emitSingleMove(gpa, target, .{
                .class = break_copy.class,
                .dst = tmp_loc,
                .src = break_copy.dst,
                .byte_size = save_sz,
            }, out_edits);
            for (work.items) |*item| {
                if (locationsOverlap(break_copy.class, break_copy.dst, item.class, item.src)) {
                    item.src = tmp_loc;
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
