//! Static 4-point uniformity lattice analysis for ZestSSA GPU compute kernels.
//!
//! Why: Rejects workgroup barriers in non-group-uniform control flow and subgroup barriers /
//! collectives in lane-divergent control flow at compile time before emitting SPIR-V or AMDGCN,
//! while permitting subgroup collectives inside subgroup-uniform control flow (e.g. checked-mode
//! guards on `subgroupMax`/`subgroupAdd` results) and barriers at post-dominator merge points.
//!
//! How:
//! - Maintains flat arrays `val_uni` (per `InstId`) and `ctrl_uni` (per `BlockId`) over the
//!   4-point lattice `grid_uniform (0) < group_uniform (1) < subgroup_uniform (2) < divergent (3)`.
//! - Precomputes `reaches_inf` via reverse reachability from blocks with no post-dominator
//!   (`ipdom == maxInt(u32)`): any conditional branch that can enter a non-exiting cycle
//!   lacks a finite convergence guarantee, so control dependence propagates through `v_exit`.
//! - Iterates to a least fixed point across `cfg.rpo`, tracking `last_branch_uni[bi]` so
//!   each branch's control-dependence traversal only re-runs when its uniformity increases.

const std = @import("std");
const assert = std.debug.assert;
const Allocator = std.mem.Allocator;

const ir = @import("ir.zig");
const cfg_mod = @import("cfg.zig");

const Func = ir.Func;
const Inst = ir.Inst;
const InstId = ir.InstId;
const BlockId = ir.BlockId;
const ExtraRange = ir.ExtraRange;
const Cfg = cfg_mod.Cfg;

/// 4-point control/value uniformity lattice ordered from most uniform to divergent.
pub const Uniformity = enum(u2) {
    /// Identical across every invocation in the entire dispatch grid.
    grid_uniform = 0,
    /// Identical within each workgroup, may vary across workgroups.
    group_uniform = 1,
    /// Identical across all active lanes within each subgroup, may vary across subgroups.
    subgroup_uniform = 2,
    /// May vary between lanes within the same subgroup.
    divergent = 3,

    /// Least upper bound (join) on the uniformity lattice.
    pub inline fn join(a: Uniformity, b: Uniformity) Uniformity {
        return @fromBackingInt(@max(@backingInt(a), @backingInt(b)));
    }
};

/// Errors reported by static uniformity verification.
pub const UniformityError = error{
    DivergentWorkgroupBarrier,
    DivergentSubgroupOp,
} || Allocator.Error;

/// Dense analysis results indexed by `InstId` and `BlockId`.
pub const UniformityResult = struct {
    /// Value uniformity for every SSA value in `func.insts`.
    val_uni: []Uniformity,
    /// Control-dependence uniformity for every block in `func.blocks`.
    ctrl_uni: []Uniformity,

    /// Releases heap buffers owned by this analysis result.
    pub fn deinit(self: *UniformityResult, gpa: Allocator) void {
        gpa.free(self.val_uni);
        gpa.free(self.ctrl_uni);
        self.* = undefined;
    }

    /// Rejects workgroup barriers outside group-uniform control flow and subgroup barriers /
    /// collectives inside lane-divergent control flow.
    pub fn check(self: *const UniformityResult, func: *const Func, cfg: *const Cfg) UniformityError!void {
        for (cfg.rpo) |bb| {
            const cu = self.ctrl_uni[bb.index()];
            if (@backingInt(cu) <= @backingInt(Uniformity.group_uniform)) continue;
            for (func.blockConst(bb).insts.items) |iid| {
                const inst = func.instConst(iid);
                switch (inst.op) {
                    .gpu_barrier => switch (inst.data.gpu_barrier) {
                        .workgroup => return error.DivergentWorkgroupBarrier,
                        .subgroup => if (cu == .divergent) return error.DivergentSubgroupOp,
                    },
                    .gpu_subgroup => if (cu == .divergent) return error.DivergentSubgroupOp,
                    .gpu_mma => if (cu == .divergent) return error.DivergentSubgroupOp,
                    .gpu_ldmatrix => if (cu == .divergent) return error.DivergentSubgroupOp,
                    .gpu_cp_async_ctl => if (cu == .divergent) return error.DivergentSubgroupOp,
                    .gpu_atomic => if (inst.data.gpu_atomic.flags.is_wg_uniform) return error.DivergentWorkgroupBarrier,
                    else => {},
                }
            }
        }
    }
};

/// Returns the intrinsic lattice floor for an instruction ignoring its operands.
///
/// `.gpu_subgroup` reductions and `broadcast_first` produce an identical value for every
/// active lane within a subgroup (`.subgroup_uniform`), while still varying across subgroups
/// within a workgroup (so branching on them cannot guard a workgroup barrier).
fn intrinsicUniformity(inst: *const Inst) Uniformity {
    return switch (inst.op) {
        .iconst,
        .fconst,
        .undef,
        .gpu_push_const,
        .gpu_shared_ptr,
        .stack_addr,
        .sym_addr,
        .arg_addr,
        .call_arg_addr,
        => .grid_uniform,
        .gpu_builtin => switch (inst.data.gpu_builtin) {
            .workgroup_size_x,
            .workgroup_size_y,
            .workgroup_size_z,
            .num_workgroups_x,
            .num_workgroups_y,
            .num_workgroups_z,
            .subgroup_size,
            .num_subgroups,
            => .grid_uniform,
            .group_id_x,
            .group_id_y,
            .group_id_z,
            => .group_uniform,
            .subgroup_id => .subgroup_uniform,
            .global_id_x,
            .global_id_y,
            .global_id_z,
            .local_id_x,
            .local_id_y,
            .local_id_z,
            .subgroup_lane_id,
            => .divergent,
        },
        .gpu_subgroup => switch (inst.data.gpu_subgroup.op) {
            .quad_add, .quad_max => .divergent,
            else => .subgroup_uniform,
        },
        // Warp MMA/ldmatrix outputs are per-lane matrix fragments, so tokens and extracted lanes are divergent.
        .gpu_atomic => if (inst.data.gpu_atomic.flags.is_wg_uniform) .group_uniform else .divergent,
        .gpu_mma, .gpu_mma_extract, .gpu_cp_async, .gpu_cp_async_ctl, .gpu_ldmatrix, .gpu_ldmatrix_extract, .atomic_rmw, .atomic_cmpxchg, .vload_ext, .call, .call_indirect, .call_ret2 => .divergent,
        .load => switch (inst.data.load.flags.addr_space) {
            .push_constant => .grid_uniform,
            .global, .shared, .generic, .private => .divergent,
        },
        else => .grid_uniform,
    };
}

/// Propagates `branch_uni` to every block control-dependent on `succ` before `stop`.
///
/// Uses the O(depth) `ipdom` tree walk when `stop` is a guaranteed finite post-dominator;
/// falls back to a bounded forward traversal through `v_exit` when the branch or successor
/// can reach a non-exiting cycle (`reaches_inf`).
fn propagateControlDep(
    gpa: Allocator,
    func: *const Func,
    ipdom: []const u32,
    reaches_inf: []const bool,
    v_exit: u32,
    stop: u32,
    succ: BlockId,
    branch_uni: Uniformity,
    ctrl_uni: []Uniformity,
    visit_gen: []u32,
    cur_gen: *u32,
    worklist: *std.ArrayListUnmanaged(BlockId),
) Allocator.Error!bool {
    const num_blocks: u32 = @intCast(func.blocks.items.len);
    const succ_idx = succ.index();
    var changed = false;

    if (stop != std.math.maxInt(u32) and !reaches_inf[succ_idx] and ipdom[succ_idx] != std.math.maxInt(u32)) {
        var cur: u32 = succ_idx;
        var steps: u32 = 0;
        while (cur != stop and cur != v_exit and cur != std.math.maxInt(u32) and steps < num_blocks) : (steps += 1) {
            const next_u = ctrl_uni[cur].join(branch_uni);
            if (next_u != ctrl_uni[cur]) {
                ctrl_uni[cur] = next_u;
                changed = true;
            }
            cur = ipdom[cur];
        }
        return changed;
    }

    cur_gen.* +%= 1;
    if (cur_gen.* == 0) {
        @memset(visit_gen, 0);
        cur_gen.* = 1;
    }
    const gen = cur_gen.*;
    worklist.clearRetainingCapacity();
    if (succ_idx == stop or succ_idx == v_exit) return false;
    visit_gen[succ_idx] = gen;
    try worklist.append(gpa, succ);

    while (worklist.items.len > 0) {
        const w_bb = worklist.pop().?;
        const wi = w_bb.index();
        const next_u = ctrl_uni[wi].join(branch_uni);
        if (next_u != ctrl_uni[wi]) {
            ctrl_uni[wi] = next_u;
            changed = true;
        }
        const term_id = func.blockConst(w_bb).terminator() orelse continue;
        const term = func.instConst(term_id);
        const PushCtx = struct {
            gpa: Allocator,
            stop: u32,
            v_exit: u32,
            gen: u32,
            visit_gen: []u32,
            worklist: *std.ArrayListUnmanaged(BlockId),
        };
        var pctx: PushCtx = .{
            .gpa = gpa,
            .stop = stop,
            .v_exit = v_exit,
            .gen = gen,
            .visit_gen = visit_gen,
            .worklist = worklist,
        };
        try func.forEachSuccEdge(term, &pctx, Allocator.Error, struct {
            fn cb(c: *PushCtx, tgt: BlockId, _: ExtraRange) Allocator.Error!void {
                const ti = tgt.index();
                if (ti == c.stop or ti == c.v_exit) return;
                if (c.visit_gen[ti] == c.gen) return;
                c.visit_gen[ti] = c.gen;
                try c.worklist.append(c.gpa, tgt);
            }
        }.cb);
    }
    return changed;
}

/// Returns `true` when `br_if` targets the same block on both arms with differing phi args.
fn sameTargetArgsDiffer(func: *const Func, br: ir.BrIfPayload) bool {
    const ta = func.extraInsts(br.then_args);
    const ea = func.extraInsts(br.else_args);
    if (ta.len != ea.len) return true;
    for (ta, ea) |a, b| {
        if (a != b) return true;
    }
    return false;
}

/// Computes reverse reachability from blocks that cannot reach any function exit (`ipdom == maxInt`).
fn computeReachesInf(
    gpa: Allocator,
    cfg: *const Cfg,
    ipdom: []const u32,
    num_blocks: usize,
) Allocator.Error![]bool {
    const reaches_inf = try gpa.alloc(bool, num_blocks);
    errdefer gpa.free(reaches_inf);
    @memset(reaches_inf, false);

    var wl: std.ArrayListUnmanaged(BlockId) = .empty;
    defer wl.deinit(gpa);
    for (cfg.rpo) |bb| {
        const bi = bb.index();
        if (ipdom[bi] == std.math.maxInt(u32)) {
            reaches_inf[bi] = true;
            try wl.append(gpa, bb);
        }
    }
    while (wl.items.len > 0) {
        const cur = wl.pop().?;
        for (cfg.preds(cur)) |pred| {
            const pi = pred.index();
            if (!reaches_inf[pi]) {
                reaches_inf[pi] = true;
                try wl.append(gpa, pred);
            }
        }
    }
    return reaches_inf;
}

/// Computes fixed-point value and control-dependence uniformity reusing caller-provided `ipdom`.
pub fn analyzeWithPostDom(
    gpa: Allocator,
    func: *const Func,
    cfg: *const Cfg,
    ipdom: []const u32,
) Allocator.Error!UniformityResult {
    const num_insts = func.insts.items.len;
    const num_blocks = func.blocks.items.len;
    assert(ipdom.len == num_blocks + 1);

    const val_uni = try gpa.alloc(Uniformity, num_insts);
    errdefer gpa.free(val_uni);
    @memset(val_uni, .grid_uniform);

    const ctrl_uni = try gpa.alloc(Uniformity, num_blocks);
    errdefer gpa.free(ctrl_uni);
    @memset(ctrl_uni, .grid_uniform);

    if (num_blocks == 0 or cfg.rpo.len == 0) {
        return .{ .val_uni = val_uni, .ctrl_uni = ctrl_uni };
    }

    for (cfg.rpo) |bb| {
        for (func.blockConst(bb).insts.items) |iid| {
            val_uni[iid.index()] = intrinsicUniformity(func.instConst(iid));
        }
    }

    const reaches_inf = try computeReachesInf(gpa, cfg, ipdom, num_blocks);
    defer gpa.free(reaches_inf);
    const v_exit: u32 = @intCast(num_blocks);

    // Tracks the highest branch uniformity already propagated from each block to avoid redundant walks.
    const last_branch_uni = try gpa.alloc(Uniformity, num_blocks);
    defer gpa.free(last_branch_uni);
    @memset(last_branch_uni, .grid_uniform);

    const visit_gen = try gpa.alloc(u32, num_blocks);
    defer gpa.free(visit_gen);
    @memset(visit_gen, 0);
    var cur_gen: u32 = 0;

    var worklist: std.ArrayListUnmanaged(BlockId) = .empty;
    defer worklist.deinit(gpa);

    // Each value and block can ascend at most 3 steps on the 4-point lattice (0 -> 1 -> 2 -> 3).
    const max_iters: u64 = @max((@as(u64, num_insts) + @as(u64, num_blocks)) * 3 + 8, 16);
    var iter: u64 = 0;
    var changed = true;
    while (changed) : (iter += 1) {
        assert(iter < max_iters);
        changed = false;

        for (cfg.rpo) |bb| {
            const bi = bb.index();
            const blk = func.blockConst(bb);

            for (blk.insts.items) |iid| {
                const inst = func.instConst(iid);
                if (inst.op.isTerminator()) continue;
                var next_u = val_uni[iid.index()];
                if (inst.op == .gpu_subgroup) {
                    // Subgroup collectives reconverge per-lane operands into one subgroup-uniform
                    // result across all active lanes, inheriting only enclosing control divergence.
                    next_u = next_u.join(ctrl_uni[bi]);
                } else {
                    const OpCtx = struct { val_uni: []const Uniformity, acc: *Uniformity };
                    var octx: OpCtx = .{ .val_uni = val_uni, .acc = &next_u };
                    try func.forEachOperand(inst, &octx, error{}, struct {
                        fn cb(c: *OpCtx, op_id: InstId) error{}!void {
                            if (op_id == .none) return;
                            c.acc.* = c.acc.*.join(c.val_uni[op_id.index()]);
                        }
                    }.cb);
                }
                if (next_u != val_uni[iid.index()]) {
                    val_uni[iid.index()] = next_u;
                    changed = true;
                }
            }

            const term_id = blk.terminator() orelse continue;
            const term = func.instConst(term_id);
            const block_u = ctrl_uni[bi];

            var is_real_branch = false;
            var phi_needs_cond = false;
            var term_cond_u: Uniformity = .grid_uniform;
            switch (term.op) {
                .br_if => {
                    const br = func.getBrIf(term.data.br_if.payload);
                    term_cond_u = val_uni[term.data.br_if.cond.index()];
                    if (br.then_bb != br.else_bb) {
                        is_real_branch = true;
                        phi_needs_cond = true;
                    } else if (sameTargetArgsDiffer(func, br)) {
                        phi_needs_cond = true;
                    }
                },
                .br_table => {
                    is_real_branch = true;
                    phi_needs_cond = true;
                    term_cond_u = val_uni[term.data.br_table.val.index()];
                },
                else => {},
            }
            const branch_u: Uniformity = if (is_real_branch) block_u.join(term_cond_u) else block_u;
            const phi_edge_u: Uniformity = if (phi_needs_cond) block_u.join(term_cond_u) else block_u;

            if (is_real_branch and @backingInt(branch_u) > @backingInt(last_branch_uni[bi])) {
                last_branch_uni[bi] = branch_u;
                // If any path from `bb` can enter an infinite loop, `ipdom[bi]` cannot guarantee
                // all invocations reconverge there; propagate through `v_exit` across all arms.
                const stop: u32 = if (reaches_inf[bi]) v_exit else ipdom[bi];
                const CtrlCtx = struct {
                    gpa: Allocator,
                    func: *const Func,
                    ipdom: []const u32,
                    reaches_inf: []const bool,
                    v_exit: u32,
                    stop: u32,
                    branch_uni: Uniformity,
                    ctrl_uni: []Uniformity,
                    visit_gen: []u32,
                    cur_gen: *u32,
                    worklist: *std.ArrayListUnmanaged(BlockId),
                    changed: *bool,
                };
                var cctx: CtrlCtx = .{
                    .gpa = gpa,
                    .func = func,
                    .ipdom = ipdom,
                    .reaches_inf = reaches_inf,
                    .v_exit = v_exit,
                    .stop = stop,
                    .branch_uni = branch_u,
                    .ctrl_uni = ctrl_uni,
                    .visit_gen = visit_gen,
                    .cur_gen = &cur_gen,
                    .worklist = &worklist,
                    .changed = &changed,
                };
                try func.forEachSuccEdge(term, &cctx, Allocator.Error, struct {
                    fn cb(c: *CtrlCtx, tgt: BlockId, _: ExtraRange) Allocator.Error!void {
                        if (try propagateControlDep(
                            c.gpa,
                            c.func,
                            c.ipdom,
                            c.reaches_inf,
                            c.v_exit,
                            c.stop,
                            tgt,
                            c.branch_uni,
                            c.ctrl_uni,
                            c.visit_gen,
                            c.cur_gen,
                            c.worklist,
                        )) {
                            c.changed.* = true;
                        }
                    }
                }.cb);
            }

            const PhiCtx = struct {
                func: *const Func,
                val_uni: []Uniformity,
                edge_u: Uniformity,
                changed: *bool,
            };
            var pctx: PhiCtx = .{
                .func = func,
                .val_uni = val_uni,
                .edge_u = phi_edge_u,
                .changed = &changed,
            };
            try func.forEachSuccEdge(term, &pctx, error{}, struct {
                fn cb(c: *PhiCtx, tgt: BlockId, args_range: ExtraRange) error{}!void {
                    const args = c.func.extraInsts(args_range);
                    const params = c.func.blockConst(tgt).params.items;
                    for (params, args) |pid, aid| {
                        const next_u = c.val_uni[pid.index()].join(c.val_uni[aid.index()]).join(c.edge_u);
                        if (next_u != c.val_uni[pid.index()]) {
                            c.val_uni[pid.index()] = next_u;
                            c.changed.* = true;
                        }
                    }
                }
            }.cb);
        }
    }

    return .{ .val_uni = val_uni, .ctrl_uni = ctrl_uni };
}

/// Computes fixed-point value and control-dependence uniformity for `func`.
pub fn analyze(gpa: Allocator, func: *const Func, cfg: *const Cfg) Allocator.Error!UniformityResult {
    const ipdom = try cfg_mod.computePostDom(gpa, func, cfg);
    defer gpa.free(ipdom);
    return analyzeWithPostDom(gpa, func, cfg, ipdom);
}

/// Verifies barrier/subgroup uniformity reusing caller-provided `ipdom`.
pub fn verifyWithPostDom(
    gpa: Allocator,
    func: *const Func,
    cfg: *const Cfg,
    ipdom: []const u32,
) UniformityError!void {
    var res = try analyzeWithPostDom(gpa, func, cfg, ipdom);
    defer res.deinit(gpa);
    try res.check(func, cfg);
}

/// Convenience pass that runs `analyze` and enforces all barrier/subgroup uniformity rules.
pub fn verify(gpa: Allocator, func: *const Func, cfg: *const Cfg) UniformityError!void {
    var res = try analyze(gpa, func, cfg);
    defer res.deinit(gpa);
    try res.check(func, cfg);
}
