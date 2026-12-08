//! Target-independent Virtual-Register MachineLICM for ZestSSA (M8).
//!
//! Operates purely on `mach.VFunc` (before `regalloc.allocate`) and hoists
//! target-marked `is_hoistable` pure machine instructions (e.g. non-zero float
//! constants, 64-bit immediates, symbol/stack address materializations) out of
//! call-free natural loops into dedicated single-entry preheaders under a
//! register-pressure cap so hoisting never introduces spills.

const std = @import("std");
const assert = std.debug.assert;
const Allocator = std.mem.Allocator;

const mach = @import("mach.zig");

const VFunc = mach.VFunc;
const VReg = mach.VReg;
const VInstId = mach.VInstId;
const MBlockId = mach.MBlockId;
const RegClass = mach.RegClass;

pub const Stats = struct {
    insts_hoisted: u32 = 0,
};

const invalid_rpo: u32 = std.math.maxInt(u32);

pub fn run(gpa: Allocator, vfunc: *VFunc) Allocator.Error!Stats {
    var stats: Stats = .{};
    const num_blocks = vfunc.blocks.items.len;
    const num_vregs = vfunc.vregs.items.len;
    if (num_blocks < 2 or num_vregs == 0) return stats;

    // 1. Compute RPO of reachable MBlocks from bb0 (iterative DFS).
    var rpo_list: std.ArrayListUnmanaged(MBlockId) = .empty;
    defer rpo_list.deinit(gpa);

    const rpo_idx = try gpa.alloc(u32, num_blocks);
    defer gpa.free(rpo_idx);
    @memset(rpo_idx, invalid_rpo);

    {
        const visited = try gpa.alloc(bool, num_blocks);
        defer gpa.free(visited);
        @memset(visited, false);

        const Frame = struct { b: u32, next_succ: u32 };
        var stack: std.ArrayListUnmanaged(Frame) = .empty;
        defer stack.deinit(gpa);

        visited[0] = true;
        try stack.append(gpa, .{ .b = 0, .next_succ = 0 });

        var postorder: std.ArrayListUnmanaged(MBlockId) = .empty;
        defer postorder.deinit(gpa);

        while (stack.items.len > 0) {
            const top = &stack.items[stack.items.len - 1];
            const succs = vfunc.blocks.items[top.b].succs.items;
            if (top.next_succ < succs.len) {
                const sb = succs[top.next_succ].target.index();
                top.next_succ += 1;
                if (!visited[sb]) {
                    visited[sb] = true;
                    try stack.append(gpa, .{ .b = sb, .next_succ = 0 });
                }
            } else {
                const done_b = top.b;
                _ = stack.pop();
                try postorder.append(gpa, MBlockId.fromIndex(done_b));
            }
        }

        try rpo_list.ensureTotalCapacity(gpa, postorder.items.len);
        var pi: usize = postorder.items.len;
        while (pi > 0) {
            pi -= 1;
            const b = postorder.items[pi];
            rpo_idx[b.index()] = @intCast(rpo_list.items.len);
            rpo_list.appendAssumeCapacity(b);
        }
    }

    const rpo = rpo_list.items;
    if (rpo.len < 2) return stats;

    // 2. Build CSR predecessor lists over reachable blocks.
    const pred_counts = try gpa.alloc(u32, num_blocks);
    defer gpa.free(pred_counts);
    @memset(pred_counts, 0);

    var total_edges: usize = 0;
    for (rpo) |b| {
        for (vfunc.blocks.items[b.index()].succs.items) |edge| {
            const t = edge.target.index();
            pred_counts[t] += 1;
            total_edges += 1;
        }
    }

    const pred_starts = try gpa.alloc(u32, num_blocks + 1);
    defer gpa.free(pred_starts);
    {
        var acc: u32 = 0;
        for (0..num_blocks) |bi| {
            pred_starts[bi] = acc;
            acc += pred_counts[bi];
        }
        pred_starts[num_blocks] = acc;
    }

    const pred_data = try gpa.alloc(MBlockId, total_edges);
    defer gpa.free(pred_data);
    {
        const cursors = try gpa.dupe(u32, pred_starts[0..num_blocks]);
        defer gpa.free(cursors);
        for (rpo) |b| {
            for (vfunc.blocks.items[b.index()].succs.items) |edge| {
                const t = edge.target.index();
                pred_data[cursors[t]] = b;
                cursors[t] += 1;
            }
        }
    }

    // 3. Cooper-Harvey-Kennedy iterative dominators (indexed by RPO position).
    const doms = try gpa.alloc(u32, rpo.len);
    defer gpa.free(doms);
    @memset(doms, invalid_rpo);
    doms[0] = 0;

    var dom_changed = true;
    while (dom_changed) {
        dom_changed = false;
        for (1..rpo.len) |ri| {
            const b = rpo[ri];
            const ps = pred_data[pred_starts[b.index()]..pred_starts[b.index() + 1]];
            var new_idom: u32 = invalid_rpo;
            for (ps) |p| {
                const pr = rpo_idx[p.index()];
                if (pr == invalid_rpo or doms[pr] == invalid_rpo) continue;
                if (new_idom == invalid_rpo) {
                    new_idom = pr;
                } else {
                    new_idom = intersectDom(doms, pr, new_idom);
                }
            }
            if (new_idom != invalid_rpo and doms[ri] != new_idom) {
                doms[ri] = new_idom;
                dom_changed = true;
            }
        }
    }

    // 4. Discover natural loops by header (merged across backedges to the same header).
    const LoopEntry = struct {
        header: MBlockId,
        blocks: std.ArrayListUnmanaged(MBlockId) = .empty,
    };
    var loops: std.ArrayListUnmanaged(LoopEntry) = .empty;
    defer {
        for (loops.items) |*l| l.blocks.deinit(gpa);
        loops.deinit(gpa);
    }

    const header_to_loop = try gpa.alloc(u32, num_blocks);
    defer gpa.free(header_to_loop);
    @memset(header_to_loop, invalid_rpo);

    const seen_mark = try gpa.alloc(u32, num_blocks);
    defer gpa.free(seen_mark);
    @memset(seen_mark, 0);
    var mark_epoch: u32 = 0;

    var work: std.ArrayListUnmanaged(MBlockId) = .empty;
    defer work.deinit(gpa);

    for (rpo) |u| {
        const u_rpo = rpo_idx[u.index()];
        for (vfunc.blocks.items[u.index()].succs.items) |edge| {
            const h = edge.target;
            const h_rpo = rpo_idx[h.index()];
            if (h_rpo == invalid_rpo) continue;
            if (!dominatesRpo(doms, h_rpo, u_rpo)) continue;

            // Backedge `u -> h`!
            var li = header_to_loop[h.index()];
            if (li == invalid_rpo) {
                li = @intCast(loops.items.len);
                header_to_loop[h.index()] = li;
                try loops.append(gpa, .{ .header = h });
                try loops.items[li].blocks.append(gpa, h);
            }

            mark_epoch += 1;
            for (loops.items[li].blocks.items) |existing| {
                seen_mark[existing.index()] = mark_epoch;
            }

            work.clearRetainingCapacity();
            if (seen_mark[u.index()] != mark_epoch) {
                seen_mark[u.index()] = mark_epoch;
                try loops.items[li].blocks.append(gpa, u);
                try work.append(gpa, u);
            }
            while (work.items.len > 0) {
                const cur = work.pop().?;
                const ps = pred_data[pred_starts[cur.index()]..pred_starts[cur.index() + 1]];
                for (ps) |p| {
                    if (seen_mark[p.index()] != mark_epoch) {
                        seen_mark[p.index()] = mark_epoch;
                        try loops.items[li].blocks.append(gpa, p);
                        try work.append(gpa, p);
                    }
                }
            }
        }
    }

    if (loops.items.len == 0) return stats;

    // Sort loops innermost-first (smallest block count first).
    std.mem.sort(LoopEntry, loops.items, {}, struct {
        fn lessThan(_: void, a: LoopEntry, b: LoopEntry) bool {
            return a.blocks.items.len < b.blocks.items.len;
        }
    }.lessThan);

    // 5. Count global definitions per VReg (must be == 1 to hoist safely).
    const vreg_def_count = try gpa.alloc(u32, num_vregs);
    defer gpa.free(vreg_def_count);
    @memset(vreg_def_count, 0);

    for (rpo) |b| {
        const mb = &vfunc.blocks.items[b.index()];
        for (mb.params.items) |vr| {
            vreg_def_count[vr.index()] +|= 1;
        }
        for (mb.insts.items) |iid| {
            for (vfunc.instOperands(iid)) |op| {
                if (op.kind == .def or op.kind == .early_def) {
                    vreg_def_count[op.vreg.index()] +|= 1;
                }
            }
        }
    }

    // Register-pressure caps per call-free loop.
    const alloc_gp: u32 = @popCount(vfunc.target.allocatableMask(.gp));
    const alloc_fp: u32 = @popCount(vfunc.target.allocatableMask(.fp));
    const max_gp_hoist: u32 = @min(4, alloc_gp / 3);
    const max_fp_hoist: u32 = @min(5, alloc_fp / 3);

    const in_loop_blk = try gpa.alloc(bool, num_blocks);
    defer gpa.free(in_loop_blk);
    const in_loop_vreg = try gpa.alloc(bool, num_vregs);
    defer gpa.free(in_loop_vreg);

    var rpo_lblocks: std.ArrayListUnmanaged(MBlockId) = .empty;
    defer rpo_lblocks.deinit(gpa);

    for (loops.items) |*loop| {
        const hdr = loop.header;
        if (hdr.index() == 0) continue;

        @memset(in_loop_blk, false);
        @memset(in_loop_vreg, false);
        for (loop.blocks.items) |bid| in_loop_blk[bid.index()] = true;

        // Require single-entry dedicated preheader (`pre_bb` has sole succ `hdr`).
        var pre_bb: MBlockId = .none;
        var ext_preds: usize = 0;
        const hdr_preds = pred_data[pred_starts[hdr.index()]..pred_starts[hdr.index() + 1]];
        for (hdr_preds) |p| {
            if (!in_loop_blk[p.index()]) {
                pre_bb = p;
                ext_preds += 1;
            }
        }
        if (ext_preds != 1 or pre_bb == .none) continue;

        const pre_succs = vfunc.blocks.items[pre_bb.index()].succs.items;
        if (pre_succs.len != 1 or pre_succs[0].target != hdr) continue;

        // Verify no non-header loop block has an external predecessor.
        var single_entry = true;
        var has_call = false;
        for (loop.blocks.items) |bid| {
            if (bid != hdr) {
                const ps = pred_data[pred_starts[bid.index()]..pred_starts[bid.index() + 1]];
                for (ps) |p| {
                    if (!in_loop_blk[p.index()]) {
                        single_entry = false;
                        break;
                    }
                }
                if (!single_entry) break;
            }
            const mb = &vfunc.blocks.items[bid.index()];
            for (mb.params.items) |vr| in_loop_vreg[vr.index()] = true;
            for (mb.insts.items) |iid| {
                const inst = &vfunc.insts.items[iid.index()];
                if (inst.flags.is_call) has_call = true;
                for (vfunc.instOperands(iid)) |op| {
                    if (op.kind == .def or op.kind == .early_def) {
                        in_loop_vreg[op.vreg.index()] = true;
                    }
                }
            }
        }
        if (!single_entry or has_call) continue;

        rpo_lblocks.clearRetainingCapacity();
        for (rpo) |bid| {
            if (in_loop_blk[bid.index()]) try rpo_lblocks.append(gpa, bid);
        }

        var hoisted_gp: u32 = 0;
        var hoisted_fp: u32 = 0;

        var round: usize = 0;
        while (round < 4) : (round += 1) {
            var changed_round = false;

            for (rpo_lblocks.items) |bid| {
                var idx: usize = 0;
                while (idx < vfunc.blocks.items[bid.index()].insts.items.len) {
                    const iid = vfunc.blocks.items[bid.index()].insts.items[idx];
                    const inst = &vfunc.insts.items[iid.index()];

                    if (!inst.flags.is_hoistable or
                        inst.flags.is_call or
                        inst.flags.is_terminator or
                        inst.flags.is_ret or
                        inst.clobbers_gp != 0 or
                        inst.clobbers_fp != 0)
                    {
                        idx += 1;
                        continue;
                    }

                    var def_gp: u32 = 0;
                    var def_fp: u32 = 0;
                    var ok = true;
                    for (vfunc.instOperands(iid)) |op| {
                        if (op.constraint != .any) {
                            ok = false;
                            break;
                        }
                        switch (op.kind) {
                            .use => {
                                if (in_loop_vreg[op.vreg.index()]) {
                                    ok = false;
                                    break;
                                }
                            },
                            .def, .early_def => {
                                if (vreg_def_count[op.vreg.index()] != 1) {
                                    ok = false;
                                    break;
                                }
                                switch (vfunc.vregInfo(op.vreg).class) {
                                    .gp => def_gp += 1,
                                    .fp => def_fp += 1,
                                }
                            },
                        }
                    }

                    if (!ok or (def_gp == 0 and def_fp == 0)) {
                        idx += 1;
                        continue;
                    }
                    if (hoisted_gp + def_gp > max_gp_hoist or hoisted_fp + def_fp > max_fp_hoist) {
                        idx += 1;
                        continue;
                    }

                    // Hoist `iid` out of `bid` into `pre_bb` right before `pre_bb`'s trailing terminator(s).
                    _ = vfunc.blocks.items[bid.index()].insts.orderedRemove(idx);
                    try insertBeforeTerminators(gpa, vfunc, pre_bb, iid);
                    for (vfunc.instOperands(iid)) |op| {
                        if (op.kind == .def or op.kind == .early_def) {
                            in_loop_vreg[op.vreg.index()] = false;
                        }
                    }
                    hoisted_gp += def_gp;
                    hoisted_fp += def_fp;
                    stats.insts_hoisted += 1;
                    changed_round = true;
                }
            }
            if (!changed_round) break;
        }
    }

    return stats;
}

fn insertBeforeTerminators(gpa: Allocator, vfunc: *VFunc, pre_bb: MBlockId, iid: VInstId) Allocator.Error!void {
    const insts = &vfunc.blocks.items[pre_bb.index()].insts;
    var insert_pos: usize = insts.items.len;
    while (insert_pos > 0) {
        const prev = &vfunc.insts.items[insts.items[insert_pos - 1].index()];
        if (!prev.flags.is_terminator) break;
        insert_pos -= 1;
    }
    try insts.insert(gpa, insert_pos, iid);
}

fn intersectDom(doms: []const u32, b1_in: u32, b2_in: u32) u32 {
    var f1 = b1_in;
    var f2 = b2_in;
    while (f1 != f2) {
        while (f1 > f2) f1 = doms[f1];
        while (f2 > f1) f2 = doms[f2];
    }
    return f1;
}

fn dominatesRpo(doms: []const u32, a: u32, b_in: u32) bool {
    var cur = b_in;
    while (cur > a) {
        const next = doms[cur];
        if (next == invalid_rpo or next == cur) return false;
        cur = next;
    }
    return cur == a;
}
