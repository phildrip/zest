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
        return self.edits[r.start .. r.start + r.len];
    }

    pub fn afterInstEdits(self: *const AllocResult, inst: VInstId) []const Edit {
        const r = self.after_inst[inst.index()];
        return self.edits[r.start .. r.start + r.len];
    }

    pub fn edgeEdits(self: *const AllocResult, from: MBlockId, succ_idx: usize) []const Edit {
        const idx = self.block_edge_base[from.index()] + succ_idx;
        const r = self.edge_edits[idx];
        return self.edits[r.start .. r.start + r.len];
    }

    pub fn edgePlacement(vfunc: *const VFunc, from: MBlockId) EdgePlacement {
        return if (vfunc.blockConst(from).succs.items.len <= 1)
            .before_terminator
        else
            .at_target_entry;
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

const Interval = struct {
    vreg: VReg,
    start: u32,
    end: u32,
    weight: u64,
    hint: PhysReg,
    tied_use: VReg,
    coalesce_partner: VReg,
    remat_inst: VInstId,
    forbidden: u64,
    avoid: u64,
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
            const eff_clobbers_gp = if (skip_call_clobber) 0 else inst.clobbers_gp;
            const eff_clobbers_fp = if (skip_call_clobber) 0 else inst.clobbers_fp;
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

    // 4. Build live intervals & run linear scan per RegClass.
    const vreg_homes = try gpa.alloc(Location, num_vregs);
    errdefer gpa.free(vreg_homes);
    @memset(vreg_homes, .none);

    var spill_slots: std.ArrayListUnmanaged(SpillSlotInfo) = .empty;
    errdefer spill_slots.deinit(gpa);

    if (num_vregs > 0) {
        try runLinearScan(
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
            vreg_homes,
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

    // Reusable per-block live bitset for exact backward legalization walk.
    const cur_live = try gpa.alloc(u64, words);
    defer gpa.free(cur_live);

    var legalize_ctx: LegalizeCtx = .{
        .gpa = gpa,
        .vfunc = vfunc,
        .vreg_homes = vreg_homes,
        .operand_regs = operand_regs,
        .spill_slots = &spill_slots,
        .edits = &edits,
        .cycle_tmp_slot = &cycle_tmp_slot,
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
            try legalize_ctx.legalizeInst(iid, cur_live, &before_inst[iid.index()], &after_inst[iid.index()]);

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

        // Resolve parallel copies on every outgoing edge.
        for (blk.succs.items, 0..) |edge, si| {
            const target_blk = vfunc.blockConst(edge.target);
            const args = vfunc.edgeArgs(edge);
            if (args.len == 0) continue;

            var copies: std.ArrayListUnmanaged(ParallelCopy) = .empty;
            defer copies.deinit(gpa);

            for (args, target_blk.params.items) |arg_v, param_v| {
                const dst_loc = vreg_homes[param_v.index()];
                const src_loc = vreg_homes[arg_v.index()];
                if (dst_loc == .none) continue; // dead block parameter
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

fn runLinearScan(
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
    vreg_homes: []Location,
    spill_slots: *std.ArrayListUnmanaged(SpillSlotInfo),
) Allocator.Error!void {
    const num_vregs = vfunc.vregs.items.len;
    const starts = try gpa.alloc(u32, num_vregs);
    defer gpa.free(starts);
    @memset(starts, std.math.maxInt(u32));

    const ends = try gpa.alloc(u32, num_vregs);
    defer gpa.free(ends);
    @memset(ends, 0);

    const weights = try gpa.alloc(u64, num_vregs);
    defer gpa.free(weights);
    @memset(weights, 0);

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

    // Build intervals across RPO blocks.
    for (rpo_blocks) |bid| {
        const bi = bid.index();
        const blk = vfunc.blockConst(bid);
        const b_start = block_start[bi];
        const b_end = block_end[bi];
        const w = loopWeight(blk.loop_depth);

        // Extend live-in vregs across block entry, and live-out vregs to block end.
        if (words > 0) {
            const in_slice = live_in[bi * words .. (bi + 1) * words];
            const out_slice = live_out[bi * words .. (bi + 1) * words];
            for (0..words) |wi| {
                var bits = in_slice[wi];
                while (bits != 0) {
                    const tz: usize = @ctz(bits);
                    bits &= bits - 1;
                    const vi = wi * 64 + tz;
                    if (vi < num_vregs) extendInterval(starts, ends, vi, b_start);
                }
                bits = out_slice[wi];
                while (bits != 0) {
                    const tz: usize = @ctz(bits);
                    bits &= bits - 1;
                    const vi = wi * 64 + tz;
                    if (vi < num_vregs) extendInterval(starts, ends, vi, b_end - 1);
                }
            }
        }

        for (blk.params.items) |p| {
            const vi = p.index();
            def_counts[vi] +|= 1;
            extendInterval(starts, ends, vi, b_start);
            weights[vi] +|= w;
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
                    if (w >= coalesce_prios[dv.index()]) {
                        coalesce_partners[dv.index()] = sv;
                        coalesce_prios[dv.index()] = w;
                    }
                    if (w >= coalesce_prios[sv.index()]) {
                        coalesce_partners[sv.index()] = dv;
                        coalesce_prios[sv.index()] = w;
                    }
                }
            }
            var inst_fixed_use_gp: u64 = 0;
            var inst_fixed_use_fp: u64 = 0;
            for (ops) |op| {
                const vi = op.vreg.index();
                weights[vi] +|= w;
                switch (op.kind) {
                    .use => extendInterval(starts, ends, vi, pos),
                    .early_def => {
                        def_counts[vi] +|= 1;
                        extendInterval(starts, ends, vi, pos);
                        extendInterval(starts, ends, vi, pos + 2);
                    },
                    .def => {
                        def_counts[vi] +|= 1;
                        extendInterval(starts, ends, vi, pos + 2);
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
                        if (tied_uses[vi] == .none) tied_uses[vi] = ops[use_idx].vreg;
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
                extendInterval(starts, ends, vi, b_end - 2);
                weights[vi] +|= w;
                // Record block-param coalescing preference (higher loop depth edges win!).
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
    }

    // Propagate fixed-register hints & avoid masks backward through 2-address tied uses
    // (e.g. `rorx -> xor -> mulx(rdx)` or `shl_cl(rcx)`) so operand producers land directly
    // in the fixed register and sibling operands stay out of it!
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

    // Only allow rematerialization for true single-def vregs; lower their spill weight
    // so linear scan evicts cheap remat ops before spilling real values.
    for (0..num_vregs) |vi| {
        if (remat_insts[vi] != .none) {
            if (def_counts[vi] != 1) {
                remat_insts[vi] = .none;
            } else {
                weights[vi] = @max(1, weights[vi] / 8);
            }
        }
    }

    // Allocate independently per register class.
    inline for (.{ RegClass.gp, RegClass.fp }) |rc| {
        try linearScanClass(
            gpa,
            vfunc,
            rc,
            rpo_blocks,
            block_start,
            block_end,
            inst_pos,
            words,
            live_in,
            live_out,
            starts,
            ends,
            weights,
            hints,
            extra_avoid,
            tied_uses,
            coalesce_partners,
            remat_insts,
            clobbers,
            vreg_homes,
            spill_slots,
        );
    }
}

fn linearScanClass(
    gpa: Allocator,
    vfunc: *const VFunc,
    rc: RegClass,
    rpo_blocks: []const MBlockId,
    block_start: []const u32,
    block_end: []const u32,
    inst_pos: []const u32,
    words: usize,
    live_in: []const u64,
    live_out: []const u64,
    starts: []const u32,
    ends: []const u32,
    weights: []const u64,
    hints: []const PhysReg,
    extra_avoid: []const u64,
    tied_uses: []const VReg,
    coalesce_partners: []const VReg,
    remat_insts: []const VInstId,
    clobbers: []const ClobberPoint,
    vreg_homes: []Location,
    spill_slots: *std.ArrayListUnmanaged(SpillSlotInfo),
) Allocator.Error!void {
    var intervals: std.ArrayListUnmanaged(Interval) = .empty;
    defer intervals.deinit(gpa);

    for (vfunc.vregs.items, 0..) |info, vi| {
        if (info.class != rc) continue;
        if (starts[vi] > ends[vi]) continue; // never referenced in reachable blocks

        const s = starts[vi];
        const e = ends[vi];
        var forb: u64 = 0;
        var avoid: u64 = extra_avoid[vi];

        // Binary search first ClobberPoint with pos > s.
        var lo: usize = 0;
        var hi: usize = clobbers.len;
        while (lo < hi) {
            const mid = lo + (hi - lo) / 2;
            if (clobbers[mid].pos <= s) {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        var ci = lo;
        while (ci < clobbers.len and clobbers[ci].pos < e) : (ci += 1) {
            forb |= if (rc == .gp) clobbers[ci].mask_gp else clobbers[ci].mask_fp;
            avoid |= if (rc == .gp) clobbers[ci].avoid_gp else clobbers[ci].avoid_fp;
        }

        try intervals.append(gpa, .{
            .vreg = VReg.fromIndex(@intCast(vi)),
            .start = s,
            .end = e,
            .weight = weights[vi],
            .hint = hints[vi],
            .tied_use = tied_uses[vi],
            .coalesce_partner = coalesce_partners[vi],
            .remat_inst = remat_insts[vi],
            .forbidden = forb,
            .avoid = avoid,
        });
    }

    std.mem.sort(Interval, intervals.items, {}, struct {
        fn lessThan(_: void, a: Interval, b: Interval) bool {
            if (a.start != b.start) return a.start < b.start;
            if (a.end != b.end) return a.end < b.end;
            return a.vreg.index() < b.vreg.index();
        }
    }.lessThan);

    var active: std.ArrayListUnmanaged(Interval) = .empty;
    defer active.deinit(gpa);

    const allocatable = vfunc.target.allocatableMask(rc);
    const caller_saved = vfunc.target.callerSavedMask(rc);
    const callee_saved = vfunc.target.calleeSavedMask(rc);
    var free_mask: u64 = allocatable;
    var reg_refcount: [64]u16 = @splat(0);

    for (intervals.items) |cur| {
        // Expire active intervals strictly before `cur.start`.
        var ai: usize = 0;
        while (ai < active.items.len) {
            const act = active.items[ai];
            if (act.end < cur.start) {
                const reg = vreg_homes[act.vreg.index()].reg;
                assert(reg_refcount[reg.index()] > 0);
                reg_refcount[reg.index()] -= 1;
                if (reg_refcount[reg.index()] == 0) {
                    free_mask |= reg.mask();
                }
                _ = active.swapRemove(ai);
            } else {
                ai += 1;
            }
        }

        // Lifetime-hole coalescing: if `cur` is strictly local to one block and its
        // tied-use or block-param/copy partner holds a register `R` that is dead for
        // the remainder of that block (only kept active by a later exit block in RPO),
        // safely coalesce `cur` into `R` with zero copies!
        if (tryCoalesceInHole(
            vfunc,
            cur,
            active.items,
            rpo_blocks,
            block_start,
            block_end,
            inst_pos,
            words,
            live_in,
            live_out,
            allocatable & ~cur.forbidden,
            free_mask,
            vreg_homes,
        )) |hole_reg| {
            vreg_homes[cur.vreg.index()] = .{ .reg = hole_reg };
            reg_refcount[hole_reg.index()] += 1;
            free_mask &= ~hole_reg.mask();
            try active.append(gpa, cur);
            continue;
        }

        const avail = free_mask & ~cur.forbidden;
        if (avail != 0) {
            const chosen = chooseFreeReg(cur, avail, caller_saved, callee_saved, vreg_homes);
            vreg_homes[cur.vreg.index()] = .{ .reg = chosen };
            reg_refcount[chosen.index()] += 1;
            free_mask &= ~chosen.mask();
            try active.append(gpa, cur);
            continue;
        }

        // No free non-forbidden register: check if evicting a lower-priority active
        // interval beats spilling/rematerializing `cur`.
        var best_idx: ?usize = null;
        for (active.items, 0..) |act, idx| {
            // Never evict an interval defined at the exact same program point,
            // nor any register currently shared across a lifetime hole.
            if (act.start == cur.start) continue;
            const act_reg = vreg_homes[act.vreg.index()].reg;
            if (reg_refcount[act_reg.index()] != 1) continue;
            if ((cur.forbidden & act_reg.mask()) != 0) continue;
            if (best_idx) |bi| {
                const best = active.items[bi];
                if (act.weight < best.weight or (act.weight == best.weight and act.end > best.end)) {
                    best_idx = idx;
                }
            } else {
                best_idx = idx;
            }
        }

        if (best_idx) |bi| {
            const victim = active.items[bi];
            const should_evict = victim.weight < cur.weight or
                (victim.weight == cur.weight and victim.end > cur.end);
            if (should_evict) {
                const stolen_reg = vreg_homes[victim.vreg.index()].reg;
                if (victim.remat_inst != .none) {
                    vreg_homes[victim.vreg.index()] = .{ .remat = victim.remat_inst };
                } else {
                    const victim_slot = try allocSpillSlot(gpa, spill_slots, vfunc.vregInfo(victim.vreg).byte_size);
                    vreg_homes[victim.vreg.index()] = .{ .spill = victim_slot };
                }
                vreg_homes[cur.vreg.index()] = .{ .reg = stolen_reg };
                active.items[bi] = cur;
                continue;
            }
        }

        if (cur.remat_inst != .none) {
            vreg_homes[cur.vreg.index()] = .{ .remat = cur.remat_inst };
        } else {
            const cur_slot = try allocSpillSlot(gpa, spill_slots, vfunc.vregInfo(cur.vreg).byte_size);
            vreg_homes[cur.vreg.index()] = .{ .spill = cur_slot };
        }
    }
}

fn findBlockContainingPos(
    rpo_blocks: []const MBlockId,
    block_start: []const u32,
    block_end: []const u32,
    pos: u32,
) ?MBlockId {
    var lo: usize = 0;
    var hi: usize = rpo_blocks.len;
    while (lo < hi) {
        const mid = lo + (hi - lo) / 2;
        const bid = rpo_blocks[mid];
        const bi = bid.index();
        if (pos < block_start[bi]) {
            hi = mid;
        } else if (pos >= block_end[bi]) {
            lo = mid + 1;
        } else {
            return bid;
        }
    }
    return null;
}

fn vregUsedAtOrAfterInBlock(
    vfunc: *const VFunc,
    bid: MBlockId,
    block_start: []const u32,
    block_end: []const u32,
    inst_pos: []const u32,
    v: VReg,
    pos_limit: u32,
) bool {
    const bi = bid.index();
    const blk = vfunc.blockConst(bid);
    if (block_start[bi] >= pos_limit) {
        for (blk.params.items) |p| {
            if (p == v) return true;
        }
    }
    for (blk.insts.items) |iid| {
        const ip = inst_pos[iid.index()];
        if (ip + 2 < pos_limit) continue;
        for (vfunc.instOperands(iid)) |op| {
            if (op.vreg != v) continue;
            switch (op.kind) {
                .use => if (ip >= pos_limit) return true,
                .early_def, .def => if (ip + 2 >= pos_limit) return true,
            }
        }
    }
    if (block_end[bi] >= 2 and block_end[bi] - 2 >= pos_limit) {
        for (blk.succs.items) |edge| {
            for (vfunc.edgeArgs(edge)) |a| {
                if (a == v) return true;
            }
        }
    }
    return false;
}

fn tryCoalesceInHole(
    vfunc: *const VFunc,
    cur: Interval,
    active: []const Interval,
    rpo_blocks: []const MBlockId,
    block_start: []const u32,
    block_end: []const u32,
    inst_pos: []const u32,
    words: usize,
    live_in: []const u64,
    live_out: []const u64,
    allowed_mask: u64,
    free_mask: u64,
    vreg_homes: []const Location,
) ?PhysReg {
    if (cur.tied_use == .none and cur.coalesce_partner == .none) return null;
    if (words == 0) return null;

    const cur_bb = findBlockContainingPos(rpo_blocks, block_start, block_end, cur.start) orelse return null;
    const cbi = cur_bb.index();
    // Require `cur` to be strictly confined to `cur_bb` (may be passed as an edge arg on
    // `cur_bb`'s outgoing edges, but never live-through into any successor block).
    if (cur.end >= block_end[cbi]) return null;
    for (vfunc.blockConst(cur_bb).succs.items) |edge| {
        const ti = edge.target.index();
        const succ_in = live_in[ti * words .. (ti + 1) * words];
        if (testBit(succ_in, cur.vreg.index())) {
            var is_param = false;
            for (vfunc.blockConst(edge.target).params.items) |p| {
                if (p == cur.vreg) {
                    is_param = true;
                    break;
                }
            }
            if (!is_param) return null;
        }
    }
    const out_slice = live_out[cbi * words .. (cbi + 1) * words];

    const candidates = [_]VReg{ cur.tied_use, cur.coalesce_partner };
    for (candidates) |partner| {
        if (partner == .none) continue;
        const ph = vreg_homes[partner.index()];
        if (ph != .reg) continue;
        const r = ph.reg;
        if ((allowed_mask & r.mask()) == 0) continue;
        // If `r` is already free, let `chooseFreeReg` pick it normally (no hole sharing needed).
        if ((free_mask & r.mask()) != 0) continue;

        // Verify EVERY active interval currently occupying `r` is completely dead
        // at and after `cur.start` within `cur_bb` AND not live-out of `cur_bb`.
        var safe = true;
        for (active) |act| {
            if (vreg_homes[act.vreg.index()] != .reg or vreg_homes[act.vreg.index()].reg != r) continue;
            if (testBit(out_slice, act.vreg.index()) or
                vregUsedAtOrAfterInBlock(vfunc, cur_bb, block_start, block_end, inst_pos, act.vreg, cur.start))
            {
                safe = false;
                break;
            }
        }
        if (safe) return r;
    }
    return null;
}

fn chooseFreeReg(
    cur: Interval,
    avail: u64,
    caller_saved: u64,
    callee_saved: u64,
    vreg_homes: []const Location,
) PhysReg {
    // Prefer registers not needed as fixed operands by live-through instructions
    // (e.g. `rdx` for BMI2 `mulx`, `rcx` for variable shifts) so we never force
    // a hot-loop save/reload just to save a single reg-reg move!
    const pref = if ((avail & ~cur.avoid) != 0) avail & ~cur.avoid else avail;
    // 1. Coalesce with tied use if its register was just freed and avoids fixed conflicts!
    if (cur.tied_use != .none) {
        if (vreg_homes[cur.tied_use.index()] == .reg) {
            const r = vreg_homes[cur.tied_use.index()].reg;
            if ((pref & r.mask()) != 0) return r;
        }
    }
    // 2. Coalesce with block-param / copy partner if its register is available and avoids fixed conflicts!
    if (cur.coalesce_partner != .none) {
        if (vreg_homes[cur.coalesce_partner.index()] == .reg) {
            const r = vreg_homes[cur.coalesce_partner.index()].reg;
            if ((pref & r.mask()) != 0) return r;
        }
    }
    // 3. Respect fixed-reg hint if available.
    if (cur.hint != .none and (avail & cur.hint.mask()) != 0) {
        return cur.hint;
    }
    // 4. Prefer caller-saved regs to minimize prologue/epilogue saves.
    const cs = pref & caller_saved;
    if (cs != 0) return PhysReg.fromIndex(@intCast(@ctz(cs)));
    const sv = pref & callee_saved;
    if (sv != 0) return PhysReg.fromIndex(@intCast(@ctz(sv)));
    return PhysReg.fromIndex(@intCast(@ctz(pref)));
}

const LegalizeCtx = struct {
    gpa: Allocator,
    vfunc: *const VFunc,
    vreg_homes: []const Location,
    operand_regs: []PhysReg,
    spill_slots: *std.ArrayListUnmanaged(SpillSlotInfo),
    edits: *std.ArrayListUnmanaged(Edit),
    cycle_tmp_slot: *SpillSlot,

    fn legalizeInst(
        self: *LegalizeCtx,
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
            const h = self.vreg_homes[ops[0].vreg.index()];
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
                const home = self.vreg_homes[vi];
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

                const u_home = self.vreg_homes[u_op.vreg.index()];
                const d_home = self.vreg_homes[op.vreg.index()];
                const u_live_through = testBit(live_after, u_op.vreg.index()) and !isDefOfInst(ops, u_op.vreg);

                // Prefer u_home if u dies here and u_home is available (0 pre-copy).
                if (u_home == .reg and !u_live_through and (avail & u_home.reg.mask()) != 0 and
                    (d_home == .spill or d_home.eql(u_home)))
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
            const home = self.vreg_homes[op.vreg.index()];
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
            const home = self.vreg_homes[op.vreg.index()];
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
            const home = self.vreg_homes[op.vreg.index()];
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
            const src_loc = self.vreg_homes[op.vreg.index()];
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
        {
            var m = save_gp;
            while (m != 0) {
                const idx: u6 = @intCast(@ctz(m));
                m &= m - 1;
                const slot = try allocSpillSlot(self.gpa, self.spill_slots, lt_size_gp[idx]);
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
                const slot = try allocSpillSlot(self.gpa, self.spill_slots, lt_size_fp[idx]);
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
            const dst_loc = self.vreg_homes[op.vreg.index()];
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

fn extendInterval(starts: []u32, ends: []u32, vi: usize, pos: u32) void {
    if (pos < starts[vi]) starts[vi] = pos;
    if (pos > ends[vi]) ends[vi] = pos;
}

fn loopWeight(depth: u16) u64 {
    return switch (@min(depth, 4)) {
        0 => 1,
        1 => 10,
        2 => 100,
        3 => 1000,
        else => 10000,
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
