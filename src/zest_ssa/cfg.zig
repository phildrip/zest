//! Control-Flow Graph analysis for ZestSSA:
//! - Iterative Reverse Post-Order (RPO) over reachable blocks
//! - CSR predecessor lists (over reachable blocks)
//! - Cooper-Harvey-Kennedy iterative dominator tree + O(1) Euler-tour dominance
//! - Natural loop discovery (`LoopInfo`) + irreducibility detection

const std = @import("std");
const assert = std.debug.assert;
const Allocator = std.mem.Allocator;

const ir = @import("ir.zig");
const Func = ir.Func;
const BlockId = ir.BlockId;
const ExtraRange = ir.ExtraRange;

pub const invalid_rpo: u32 = std.math.maxInt(u32);

pub const LoopId = enum(u32) {
    none = std.math.maxInt(u32),
    _,

    pub inline fn index(self: LoopId) u32 {
        assert(self != .none);
        return @backingInt(self);
    }

    pub inline fn fromIndex(i: u32) LoopId {
        assert(i != std.math.maxInt(u32));
        return @fromBackingInt(i);
    }
};

pub const NaturalLoop = struct {
    header: BlockId,
    parent: LoopId,
    depth: u32,
    /// Slice into `Cfg.loop_blocks_buf` containing all blocks belonging to this loop (including header).
    blocks_start: u32,
    blocks_len: u32,
    /// Slice into `Cfg.loop_latches_buf` containing all backedge sources `u` with `u -> header`.
    latches_start: u32,
    latches_len: u32,
};

pub const Cfg = struct {
    block_count: u32,

    /// Reachable blocks in Reverse Post-Order (`rpo[0] == bb0`).
    rpo: []BlockId,
    /// Maps `bb.index() -> position in rpo` (`invalid_rpo` if unreachable).
    rpo_index: []u32,

    /// CSR predecessor table for reachable predecessors.
    pred_offsets: []u32,
    pred_buf: []BlockId,

    /// Immediate dominator per block (`bb0` has `.none`, unreachable blocks have `.none`).
    idom: []BlockId,
    /// CSR dominator-tree children per block (ordered by RPO).
    dom_child_offsets: []u32,
    dom_child_buf: []BlockId,
    /// Euler-tour timestamps for O(1) `dominates(a, b)`.
    dom_in: []u32,
    dom_out: []u32,

    /// Natural loops sorted outer-to-inner (by header RPO).
    loops: []NaturalLoop,
    loop_blocks_buf: []BlockId,
    loop_latches_buf: []BlockId,
    /// Innermost enclosing `LoopId` per block (`.none` if not in a natural loop).
    block_loop: []LoopId,
    /// Nesting depth per block (`0` outside loops, `1` in outer loop, etc.).
    loop_depth: []u32,
    /// True if any reachable DFS backedge targets a non-dominator (irreducible CFG).
    is_irreducible: bool,

    pub fn compute(gpa: Allocator, func: *const Func) Allocator.Error!Cfg {
        const n: u32 = @intCast(func.blocks.items.len);
        if (n == 0) {
            return .{
                .block_count = 0,
                .rpo = &.{},
                .rpo_index = &.{},
                .pred_offsets = &.{},
                .pred_buf = &.{},
                .idom = &.{},
                .dom_child_offsets = &.{},
                .dom_child_buf = &.{},
                .dom_in = &.{},
                .dom_out = &.{},
                .loops = &.{},
                .loop_blocks_buf = &.{},
                .loop_latches_buf = &.{},
                .block_loop = &.{},
                .loop_depth = &.{},
                .is_irreducible = false,
            };
        }

        // 1. Iterative DFS from bb0 to compute RPO + detect all DFS backedges (for irreducibility).
        const rpo_index = try gpa.alloc(u32, n);
        errdefer gpa.free(rpo_index);
        @memset(rpo_index, invalid_rpo);

        var postorder: std.ArrayListUnmanaged(BlockId) = .empty;
        defer postorder.deinit(gpa);
        try postorder.ensureTotalCapacity(gpa, n);

        const VisitState = enum(u8) { unvisited, active, done };
        const state = try gpa.alloc(VisitState, n);
        defer gpa.free(state);
        @memset(state, .unvisited);

        // Pre-collect per-block successor lists once so iterative DFS is simple and bounded.
        const n_plus_one: usize = @as(usize, n) + 1;
        const succ_offsets = try gpa.alloc(u32, n_plus_one);
        defer gpa.free(succ_offsets);
        var succ_buf: std.ArrayListUnmanaged(BlockId) = .empty;
        defer succ_buf.deinit(gpa);

        for (func.blocks.items, 0..) |*blk, bi| {
            succ_offsets[bi] = @intCast(succ_buf.items.len);
            if (blk.terminator()) |term_id| {
                if (term_id != .none and term_id.index() < func.insts.items.len) {
                    const term = func.instConst(term_id);
                    if (term.op.isTerminator()) {
                        const CollectCtx = struct {
                            gpa: Allocator,
                            buf: *std.ArrayListUnmanaged(BlockId),
                            n_blocks: u32,
                        };
                        var cctx: CollectCtx = .{ .gpa = gpa, .buf = &succ_buf, .n_blocks = n };
                        try func.forEachSuccEdge(term, &cctx, Allocator.Error, struct {
                            fn cb(c: *CollectCtx, target: BlockId, _: ExtraRange) Allocator.Error!void {
                                if (target != .none and target.index() < c.n_blocks) {
                                    try c.buf.append(c.gpa, target);
                                }
                            }
                        }.cb);
                    }
                }
            }
        }
        succ_offsets[n] = @intCast(succ_buf.items.len);

        const Frame = struct { bb: BlockId, next_edge: u32 };
        var stack: std.ArrayListUnmanaged(Frame) = .empty;
        defer stack.deinit(gpa);

        const Edge = struct { from: BlockId, to: BlockId };
        var dfs_backedges: std.ArrayListUnmanaged(Edge) = .empty;
        defer dfs_backedges.deinit(gpa);

        state[0] = .active;
        try stack.append(gpa, .{ .bb = BlockId.fromIndex(0), .next_edge = succ_offsets[0] });

        while (stack.items.len > 0) {
            const top = &stack.items[stack.items.len - 1];
            const u = top.bb.index();
            const end_edge = succ_offsets[u + 1];
            if (top.next_edge < end_edge) {
                const v_bb = succ_buf.items[top.next_edge];
                top.next_edge += 1;
                const v = v_bb.index();
                switch (state[v]) {
                    .unvisited => {
                        state[v] = .active;
                        try stack.append(gpa, .{ .bb = v_bb, .next_edge = succ_offsets[v] });
                    },
                    .active => {
                        try dfs_backedges.append(gpa, .{ .from = top.bb, .to = v_bb });
                    },
                    .done => {},
                }
            } else {
                state[u] = .done;
                postorder.appendAssumeCapacity(top.bb);
                _ = stack.pop();
            }
        }

        const reach_count = postorder.items.len;
        const rpo = try gpa.alloc(BlockId, reach_count);
        errdefer gpa.free(rpo);
        for (0..reach_count) |i| {
            const bb = postorder.items[reach_count - 1 - i];
            rpo[i] = bb;
            rpo_index[bb.index()] = @intCast(i);
        }
        assert(rpo[0].index() == 0);

        // 2. Build CSR predecessor table over reachable blocks (deduplicated per (pred, succ)).
        const pred_counts = try gpa.alloc(u32, n);
        defer gpa.free(pred_counts);
        @memset(pred_counts, 0);

        // Mark duplicate outgoing edges from the same source block using a generation stamp.
        const edge_seen = try gpa.alloc(u32, n);
        defer gpa.free(edge_seen);
        @memset(edge_seen, 0);
        var gen: u32 = 1;

        for (rpo) |u_bb| {
            const u = u_bb.index();
            for (succ_buf.items[succ_offsets[u]..succ_offsets[u + 1]]) |v_bb| {
                const v = v_bb.index();
                if (edge_seen[v] == gen) continue;
                edge_seen[v] = gen;
                pred_counts[v] += 1;
            }
            gen += 1;
        }

        const pred_offsets = try gpa.alloc(u32, n_plus_one);
        errdefer gpa.free(pred_offsets);
        var total_preds: u32 = 0;
        for (0..n) |i| {
            pred_offsets[i] = total_preds;
            total_preds += pred_counts[i];
        }
        pred_offsets[n] = total_preds;

        const pred_buf = try gpa.alloc(BlockId, total_preds);
        errdefer gpa.free(pred_buf);
        const pred_cursor = try gpa.alloc(u32, n);
        defer gpa.free(pred_cursor);
        @memcpy(pred_cursor, pred_offsets[0..n]);

        @memset(edge_seen, 0);
        gen = 1;
        for (rpo) |u_bb| {
            const u = u_bb.index();
            for (succ_buf.items[succ_offsets[u]..succ_offsets[u + 1]]) |v_bb| {
                const v = v_bb.index();
                if (edge_seen[v] == gen) continue;
                edge_seen[v] = gen;
                pred_buf[pred_cursor[v]] = u_bb;
                pred_cursor[v] += 1;
            }
            gen += 1;
        }

        // 3. Cooper-Harvey-Kennedy iterative dominator tree.
        const idom = try gpa.alloc(BlockId, n);
        errdefer gpa.free(idom);
        @memset(idom, .none);
        idom[0] = BlockId.fromIndex(0); // Sentinel during algorithm; reset to .none afterward.

        const max_dom_iters: u64 = @max(@as(u64, reach_count) * 4 + 8, 16);
        var dom_iter: u64 = 0;
        var changed = true;
        while (changed) : (dom_iter += 1) {
            assert(dom_iter < max_dom_iters);
            changed = false;
            for (rpo[1..]) |b_bb| {
                const b = b_bb.index();
                const ps = pred_buf[pred_offsets[b]..pred_offsets[b + 1]];
                var new_idom: BlockId = .none;
                for (ps) |p_bb| {
                    if (idom[p_bb.index()] == .none) continue;
                    if (new_idom == .none) {
                        new_idom = p_bb;
                    } else {
                        new_idom = intersectDom(idom, rpo_index, p_bb, new_idom);
                    }
                }
                assert(new_idom != .none);
                if (idom[b] != new_idom) {
                    idom[b] = new_idom;
                    changed = true;
                }
            }
        }
        idom[0] = .none;

        // 4. Build CSR domtree children and compute Euler-tour (dom_in, dom_out) iteratively.
        const child_counts = try gpa.alloc(u32, n);
        defer gpa.free(child_counts);
        @memset(child_counts, 0);
        for (rpo[1..]) |b_bb| {
            const parent = idom[b_bb.index()];
            assert(parent != .none);
            child_counts[parent.index()] += 1;
        }

        const dom_child_offsets = try gpa.alloc(u32, n_plus_one);
        errdefer gpa.free(dom_child_offsets);
        var total_children: u32 = 0;
        for (0..n) |i| {
            dom_child_offsets[i] = total_children;
            total_children += child_counts[i];
        }
        dom_child_offsets[n] = total_children;

        const dom_child_buf = try gpa.alloc(BlockId, total_children);
        errdefer gpa.free(dom_child_buf);
        const child_cursor = try gpa.alloc(u32, n);
        defer gpa.free(child_cursor);
        @memcpy(child_cursor, dom_child_offsets[0..n]);
        for (rpo[1..]) |b_bb| {
            const p = idom[b_bb.index()].index();
            dom_child_buf[child_cursor[p]] = b_bb;
            child_cursor[p] += 1;
        }

        const dom_in = try gpa.alloc(u32, n);
        errdefer gpa.free(dom_in);
        const dom_out = try gpa.alloc(u32, n);
        errdefer gpa.free(dom_out);
        @memset(dom_in, 0);
        @memset(dom_out, 0);

        stack.clearRetainingCapacity();
        var timer: u32 = 1;
        dom_in[0] = timer;
        timer += 1;
        try stack.append(gpa, .{ .bb = BlockId.fromIndex(0), .next_edge = dom_child_offsets[0] });
        while (stack.items.len > 0) {
            const top = &stack.items[stack.items.len - 1];
            const u = top.bb.index();
            const end_c = dom_child_offsets[u + 1];
            if (top.next_edge < end_c) {
                const c_bb = dom_child_buf[top.next_edge];
                top.next_edge += 1;
                dom_in[c_bb.index()] = timer;
                timer += 1;
                try stack.append(gpa, .{ .bb = c_bb, .next_edge = dom_child_offsets[c_bb.index()] });
            } else {
                dom_out[u] = timer;
                timer += 1;
                _ = stack.pop();
            }
        }

        // 5. Natural loop discovery + irreducibility check.
        var is_irreducible = false;
        for (dfs_backedges.items) |e| {
            const h = e.to.index();
            const u = e.from.index();
            if (!(dom_in[h] <= dom_in[u] and dom_out[u] <= dom_out[h])) {
                is_irreducible = true;
                break;
            }
        }

        // Group natural backedges (u -> h where h dominates u) by header block `h`.
        const header_to_loop = try gpa.alloc(LoopId, n);
        defer gpa.free(header_to_loop);
        @memset(header_to_loop, .none);

        var loop_headers: std.ArrayListUnmanaged(BlockId) = .empty;
        defer loop_headers.deinit(gpa);
        var latches_per_loop: std.ArrayListUnmanaged(std.ArrayListUnmanaged(BlockId)) = .empty;
        defer {
            for (latches_per_loop.items) |*l| l.deinit(gpa);
            latches_per_loop.deinit(gpa);
        }

        // Walk headers in RPO order so outer loops appear before inner loops.
        for (rpo) |h_bb| {
            const h = h_bb.index();
            for (pred_buf[pred_offsets[h]..pred_offsets[h + 1]]) |u_bb| {
                const u = u_bb.index();
                if (dom_in[h] <= dom_in[u] and dom_out[u] <= dom_out[h]) {
                    if (header_to_loop[h] == .none) {
                        const lid = LoopId.fromIndex(@intCast(loop_headers.items.len));
                        header_to_loop[h] = lid;
                        try loop_headers.append(gpa, h_bb);
                        try latches_per_loop.append(gpa, .empty);
                    }
                    try latches_per_loop.items[header_to_loop[h].index()].append(gpa, u_bb);
                }
            }
        }

        const num_loops = loop_headers.items.len;
        const loops = try gpa.alloc(NaturalLoop, num_loops);
        errdefer gpa.free(loops);
        const block_loop = try gpa.alloc(LoopId, n);
        errdefer gpa.free(block_loop);
        @memset(block_loop, .none);
        const loop_depth = try gpa.alloc(u32, n);
        errdefer gpa.free(loop_depth);
        @memset(loop_depth, 0);

        var loop_blocks_list: std.ArrayListUnmanaged(BlockId) = .empty;
        errdefer loop_blocks_list.deinit(gpa);
        var loop_latches_list: std.ArrayListUnmanaged(BlockId) = .empty;
        errdefer loop_latches_list.deinit(gpa);

        const in_loop = try gpa.alloc(u32, n);
        defer gpa.free(in_loop);
        @memset(in_loop, 0);
        var worklist: std.ArrayListUnmanaged(BlockId) = .empty;
        defer worklist.deinit(gpa);

        // Process loops in reverse header RPO (innermost first) so parent nesting is exact,
        // or forward RPO (outermost first) so each inner loop overwrites `block_loop` cleanly!
        // Forward RPO works because if loop A encloses loop B (A's header dominates B's header),
        // rpo_index(A.header) < rpo_index(B.header)!
        for (0..num_loops) |li| {
            const lid = LoopId.fromIndex(@intCast(li));
            const h_bb = loop_headers.items[li];
            const h = h_bb.index();
            const stamp: u32 = @intCast(li + 1);

            const parent_loop = block_loop[h];
            const depth: u32 = if (parent_loop == .none) 1 else loops[parent_loop.index()].depth + 1;

            const latches_start: u32 = @intCast(loop_latches_list.items.len);
            try loop_latches_list.appendSlice(gpa, latches_per_loop.items[li].items);
            const latches_len: u32 = @intCast(latches_per_loop.items[li].items.len);

            const blocks_start: u32 = @intCast(loop_blocks_list.items.len);
            in_loop[h] = stamp;
            try loop_blocks_list.append(gpa, h_bb);
            worklist.clearRetainingCapacity();

            for (latches_per_loop.items[li].items) |latch_bb| {
                const l_idx = latch_bb.index();
                if (in_loop[l_idx] != stamp) {
                    in_loop[l_idx] = stamp;
                    try loop_blocks_list.append(gpa, latch_bb);
                    try worklist.append(gpa, latch_bb);
                }
            }

            while (worklist.items.len > 0) {
                const cur_bb = worklist.pop().?;
                const cur = cur_bb.index();
                for (pred_buf[pred_offsets[cur]..pred_offsets[cur + 1]]) |p_bb| {
                    const p = p_bb.index();
                    if (in_loop[p] != stamp) {
                        in_loop[p] = stamp;
                        try loop_blocks_list.append(gpa, p_bb);
                        try worklist.append(gpa, p_bb);
                    }
                }
            }

            const blocks_len: u32 = @intCast(loop_blocks_list.items.len - blocks_start);
            loops[li] = .{
                .header = h_bb,
                .parent = parent_loop,
                .depth = depth,
                .blocks_start = blocks_start,
                .blocks_len = blocks_len,
                .latches_start = latches_start,
                .latches_len = latches_len,
            };

            for (loop_blocks_list.items[blocks_start .. blocks_start + blocks_len]) |b_bb| {
                const b = b_bb.index();
                // Since loops are sorted by header RPO, outer loops run before inner loops.
                if (block_loop[b] == .none or depth > loop_depth[b]) {
                    block_loop[b] = lid;
                    loop_depth[b] = depth;
                }
            }
        }

        const loop_blocks_buf = try loop_blocks_list.toOwnedSlice(gpa);
        errdefer gpa.free(loop_blocks_buf);
        const loop_latches_buf = try loop_latches_list.toOwnedSlice(gpa);
        errdefer gpa.free(loop_latches_buf);

        return .{
            .block_count = n,
            .rpo = rpo,
            .rpo_index = rpo_index,
            .pred_offsets = pred_offsets,
            .pred_buf = pred_buf,
            .idom = idom,
            .dom_child_offsets = dom_child_offsets,
            .dom_child_buf = dom_child_buf,
            .dom_in = dom_in,
            .dom_out = dom_out,
            .loops = loops,
            .loop_blocks_buf = loop_blocks_buf,
            .loop_latches_buf = loop_latches_buf,
            .block_loop = block_loop,
            .loop_depth = loop_depth,
            .is_irreducible = is_irreducible,
        };
    }

    pub fn deinit(self: *Cfg, gpa: Allocator) void {
        gpa.free(self.rpo);
        gpa.free(self.rpo_index);
        gpa.free(self.pred_offsets);
        gpa.free(self.pred_buf);
        gpa.free(self.idom);
        gpa.free(self.dom_child_offsets);
        gpa.free(self.dom_child_buf);
        gpa.free(self.dom_in);
        gpa.free(self.dom_out);
        gpa.free(self.loops);
        gpa.free(self.loop_blocks_buf);
        gpa.free(self.loop_latches_buf);
        gpa.free(self.block_loop);
        gpa.free(self.loop_depth);
        self.* = undefined;
    }

    pub fn isReachable(self: *const Cfg, bb: BlockId) bool {
        if (bb == .none or bb.index() >= self.block_count) return false;
        return self.rpo_index[bb.index()] != invalid_rpo;
    }

    pub fn preds(self: *const Cfg, bb: BlockId) []const BlockId {
        const i = bb.index();
        return self.pred_buf[self.pred_offsets[i]..self.pred_offsets[i + 1]];
    }

    pub fn domChildren(self: *const Cfg, bb: BlockId) []const BlockId {
        const i = bb.index();
        return self.dom_child_buf[self.dom_child_offsets[i]..self.dom_child_offsets[i + 1]];
    }

    /// Returns true iff `a` dominates `b` (including `a == b`), for reachable blocks.
    pub fn dominates(self: *const Cfg, a: BlockId, b: BlockId) bool {
        if (!self.isReachable(a) or !self.isReachable(b)) return false;
        const ai = a.index();
        const bi = b.index();
        return self.dom_in[ai] <= self.dom_in[bi] and self.dom_out[bi] <= self.dom_out[ai];
    }

    pub fn strictlyDominates(self: *const Cfg, a: BlockId, b: BlockId) bool {
        if (a == b) return false;
        return self.dominates(a, b);
    }

    pub fn loopBlocks(self: *const Cfg, lid: LoopId) []const BlockId {
        const l = self.loops[lid.index()];
        return self.loop_blocks_buf[l.blocks_start..][0..l.blocks_len];
    }

    pub fn loopLatches(self: *const Cfg, lid: LoopId) []const BlockId {
        const l = self.loops[lid.index()];
        return self.loop_latches_buf[l.latches_start..][0..l.latches_len];
    }
};

fn intersectDom(idom: []const BlockId, rpo_index: []const u32, b1_in: BlockId, b2_in: BlockId) BlockId {
    var f1 = b1_in;
    var f2 = b2_in;
    var steps: u64 = 0;
    const max_steps: u64 = @as(u64, idom.len) * 2 + 4;
    while (f1 != f2) : (steps += 1) {
        assert(steps < max_steps);
        while (rpo_index[f1.index()] > rpo_index[f2.index()]) {
            f1 = idom[f1.index()];
            assert(f1 != .none);
        }
        while (rpo_index[f2.index()] > rpo_index[f1.index()]) {
            f2 = idom[f2.index()];
            assert(f2 != .none);
        }
    }
    return f1;
}

/// Computes immediate post-dominators over reachable blocks plus virtual exit `v_exit = n`.
///
/// Why: Shared between `gpu_uniformity` (control-dependence divergence propagation) and
/// `arch/spirv/emit_spv` (structured `OpSelectionMerge` placement) so reverse-CFG post-dominance
/// logic lives in a single authoritative place.
///
/// How: Builds a CSR reverse-CFG adjacency table rooted at `v_exit` (`n`), runs iterative
/// DFS to compute reverse-CFG RPO over blocks that can reach an exit (`ret`/`trap`/`unreach`),
/// and runs Cooper-Harvey-Kennedy intersection. Blocks that only reach infinite loops retain
/// `std.math.maxInt(u32)`. Caller owns the returned slice of length `n + 1`.
pub fn computePostDom(gpa: Allocator, func: *const Func, cfg: *const Cfg) Allocator.Error![]u32 {
    const n: u32 = @intCast(func.blocks.items.len);
    const v_exit: u32 = n;
    const total: usize = @as(usize, n) + 1;

    var rev_counts = try gpa.alloc(u32, total);
    defer gpa.free(rev_counts);
    @memset(rev_counts, 0);

    for (cfg.rpo) |bb| {
        const bi = bb.index();
        const term = func.instConst(func.blockConst(bb).terminator().?);
        switch (term.op) {
            .ret, .trap, .unreach => rev_counts[bi] += 1,
            else => {
                var cnt: u32 = 0;
                const Ctx = struct { cnt: *u32 };
                var c: Ctx = .{ .cnt = &cnt };
                try func.forEachSuccEdge(term, &c, error{}, struct {
                    fn cb(ctx: *Ctx, _: BlockId, _: ExtraRange) error{}!void {
                        ctx.cnt.* += 1;
                    }
                }.cb);
                rev_counts[bi] = cnt;
            },
        }
    }

    const rev_off = try gpa.alloc(u32, total + 1);
    defer gpa.free(rev_off);
    var sum: u32 = 0;
    for (0..total) |i| {
        rev_off[i] = sum;
        sum += rev_counts[i];
    }
    rev_off[total] = sum;

    const rev_buf = try gpa.alloc(u32, sum);
    defer gpa.free(rev_buf);
    const cursor = try gpa.alloc(u32, total);
    defer gpa.free(cursor);
    @memcpy(cursor, rev_off[0..total]);

    for (cfg.rpo) |bb| {
        const bi = bb.index();
        const term = func.instConst(func.blockConst(bb).terminator().?);
        switch (term.op) {
            .ret, .trap, .unreach => {
                rev_buf[cursor[bi]] = v_exit;
                cursor[bi] += 1;
            },
            else => {
                const FillCtx = struct { buf: []u32, cur: *u32 };
                var fc: FillCtx = .{ .buf = rev_buf, .cur = &cursor[bi] };
                try func.forEachSuccEdge(term, &fc, error{}, struct {
                    fn cb(ctx: *FillCtx, target: BlockId, _: ExtraRange) error{}!void {
                        ctx.buf[ctx.cur.*] = target.index();
                        ctx.cur.* += 1;
                    }
                }.cb);
            },
        }
    }

    const rpo_rev_idx = try gpa.alloc(u32, total);
    defer gpa.free(rpo_rev_idx);
    @memset(rpo_rev_idx, std.math.maxInt(u32));

    var post_rev: std.ArrayListUnmanaged(u32) = .empty;
    defer post_rev.deinit(gpa);
    const state = try gpa.alloc(u8, total);
    defer gpa.free(state);
    @memset(state, 0);

    var exit_blocks: std.ArrayListUnmanaged(u32) = .empty;
    defer exit_blocks.deinit(gpa);
    for (cfg.rpo) |bb| {
        const term = func.instConst(func.blockConst(bb).terminator().?);
        switch (term.op) {
            .ret, .trap, .unreach => try exit_blocks.append(gpa, bb.index()),
            else => {},
        }
    }

    const Frame = struct { node: u32, next_i: usize };
    var stack: std.ArrayListUnmanaged(Frame) = .empty;
    defer stack.deinit(gpa);
    state[v_exit] = 1;
    try stack.append(gpa, .{ .node = v_exit, .next_i = 0 });
    while (stack.items.len > 0) {
        const top = &stack.items[stack.items.len - 1];
        const succs_len: usize = if (top.node == v_exit) exit_blocks.items.len else cfg.preds(BlockId.fromIndex(top.node)).len;
        if (top.next_i < succs_len) {
            const nxt = if (top.node == v_exit)
                exit_blocks.items[top.next_i]
            else
                cfg.preds(BlockId.fromIndex(top.node))[top.next_i].index();
            top.next_i += 1;
            if (state[nxt] == 0) {
                state[nxt] = 1;
                try stack.append(gpa, .{ .node = nxt, .next_i = 0 });
            }
        } else {
            state[top.node] = 2;
            try post_rev.append(gpa, top.node);
            _ = stack.pop();
        }
    }

    const rpo_rev = try gpa.alloc(u32, post_rev.items.len);
    defer gpa.free(rpo_rev);
    for (0..post_rev.items.len) |i| {
        const node = post_rev.items[post_rev.items.len - 1 - i];
        rpo_rev[i] = node;
        rpo_rev_idx[node] = @intCast(i);
    }

    const ipdom = try gpa.alloc(u32, total);
    errdefer gpa.free(ipdom);
    @memset(ipdom, std.math.maxInt(u32));
    ipdom[v_exit] = v_exit;

    var changed = true;
    var iter: u64 = 0;
    const max_iters: u64 = @max(@as(u64, total) * 4 + 8, 16);
    while (changed) : (iter += 1) {
        assert(iter < max_iters);
        changed = false;
        for (rpo_rev[1..]) |node| {
            var new_d: u32 = std.math.maxInt(u32);
            for (rev_buf[rev_off[node]..rev_off[node + 1]]) |succ_in_fwd| {
                if (ipdom[succ_in_fwd] == std.math.maxInt(u32)) continue;
                if (new_d == std.math.maxInt(u32)) {
                    new_d = succ_in_fwd;
                } else {
                    var f1 = succ_in_fwd;
                    var f2 = new_d;
                    while (f1 != f2) {
                        while (rpo_rev_idx[f1] > rpo_rev_idx[f2]) f1 = ipdom[f1];
                        while (rpo_rev_idx[f2] > rpo_rev_idx[f1]) f2 = ipdom[f2];
                    }
                    new_d = f1;
                }
            }
            if (new_d != std.math.maxInt(u32) and ipdom[node] != new_d) {
                ipdom[node] = new_d;
                changed = true;
            }
        }
    }
    return ipdom;
}
