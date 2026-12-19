//! Shared structured GPU CFG legalization passes for ZestSSA (`emit_amdgcn` and `emit_spv`).
//!
//! Why: Checked-mode (`ReleaseSafe` / `Debug`) Zig kernels emit safety-check `trap` exits,
//! multi-exit loops (normal exit + safety-check exit or multi-`break` loops), and nested
//! conditional merges carrying block parameters. Both SPIR-V 1.6 (`OpSelectionMerge` /
//! `OpLoopMerge`) and native AMDGCN structured `EXEC`-mask emission require single-exit
//! functions, single-exit natural loops, non-colliding loop exits, and strictly-dominated
//! selection merges. Centralizing these CFG rewrites here keeps both GPU backends in lockstep
//! without mutating the caller's `ir.Func` and leaves already-structured `ReleaseFast` CFGs
//! completely untouched (zero clones, zero extra blocks).
//!
//! How: Runs a bounded legalization pipeline that lazily clones `func_in` only when a rewrite
//! actually applies:
//! 1. `cloneWithSingleExit`: unifies multiple `.ret`/`.trap`/`.unreach` terminators into one
//!    synthetic `exit_bb` ending in `.ret`, bypassing empty exit-only blocks directly to
//!    `exit_bb` so degenerate multi-exit-to-exit loops collapse automatically.
//! 2. `lowerSameTargetBrIf`: rewrites `br_if c, T(a...), T(b...)` into per-argument `select`
//!    (when arms differ) + unconditional `jmp T(...)`.
//! 3. `canonicalizeMultiExitLoops`: iteratively canonicalizes natural loops with `>= 2`
//!    distinct exit targets (innermost-first) by routing all loop exit edges into one fresh
//!    `loop_exit(tag, exit_payloads..., escaped_ssa...)` block that dispatches outside the
//!    loop, strictly preserving SSA dominance for values defined inside the loop.
//! 4. `splitSharedLoopExits`: inserts a forwarding trampoline whenever a loop's exit target
//!    also has reachable predecessors outside the loop.
//! 5. `splitSharedMerges`: nests shared or non-strictly-dominated selection merge blocks
//!    (both zero-parameter and parameterized) behind dedicated forwarding trampolines.

const std = @import("std");
const assert = std.debug.assert;
const Allocator = std.mem.Allocator;

const ir = @import("ir.zig");
const cfg_mod = @import("cfg.zig");
const simplify_cfg = @import("simplify_cfg.zig");

const Func = ir.Func;
const InstId = ir.InstId;
const BlockId = ir.BlockId;
const ScalarType = ir.ScalarType;
const ExtraRange = ir.ExtraRange;
const Cfg = cfg_mod.Cfg;
const LoopId = cfg_mod.LoopId;

pub const NormError = error{
    Unsupported,
} || Allocator.Error;

pub const NormOptions = struct {
    /// Allow lowering same-target `br_if` carrying `.ptr` args when `gpu_shared_slots` is non-empty.
    /// SPIR-V rejects `.ptr` selects when workgroup-shared pointers may exist; AMDGCN allows them.
    allow_shared_ptr_select: bool = true,
    /// Allow splitting shared/non-dominated selection merge blocks that carry block parameters.
    /// Required by SPIR-V (`OpSelectionMerge` strict dominance); safe for AMDGCN too.
    split_param_merges: bool = true,
    /// Allow `.ptr` `undef` dummy arguments when canonicalizing multi-exit loops with `.ptr`
    /// exit/escaped parameters. Disabled for SPIR-V when workgroup-shared slots are present.
    allow_ptr_undef: bool = true,
};

/// Result of structured GPU CFG normalization. Caller must call `deinit(gpa)`.
pub const NormalizedCfg = struct {
    /// Lazily cloned and legalized IR, or `null` when `func_in` already satisfied all invariants.
    cloned_opt: ?Func,
    /// Up-to-date dominator/loop CFG computed over `activeFunc(func_in)`.
    cfg: Cfg,
    /// Immediate post-dominator table (`len == activeFunc(func_in).blocks.items.len + 1`).
    ipdom: []u32,

    /// Returns a pointer to the normalized IR (`&cloned_opt.?` if cloned, else `func_in`).
    /// Computed on demand so moving `NormalizedCfg` by value never creates a dangling pointer.
    pub inline fn activeFunc(self: *const NormalizedCfg, func_in: *const Func) *const Func {
        return if (self.cloned_opt) |*nf| nf else func_in;
    }

    /// Releases any cloned IR, CFG buffers, and post-dominator table.
    pub fn deinit(self: *NormalizedCfg, gpa: Allocator) void {
        gpa.free(self.ipdom);
        self.cfg.deinit(gpa);
        if (self.cloned_opt) |*nf| nf.deinit(gpa);
        self.* = undefined;
    }
};

/// Runs the full structured GPU CFG legalization pipeline on `func_in`.
///
/// Returns `error.Unsupported` if the CFG is irreducible or a required multi-exit loop
/// rewrite encounters an unrepresentable dummy type (e.g. `.ptr` when `allow_ptr_undef` is false).
pub fn normalize(gpa: Allocator, func_in: *const Func, opts: NormOptions) NormError!NormalizedCfg {
    if (func_in.ret_types.items.len != 0 or func_in.blocks.items.len == 0) return error.Unsupported;

    var normalized_opt = try cloneWithSingleExit(gpa, func_in);
    errdefer if (normalized_opt) |*nf| nf.deinit(gpa);

    if (hasSameTargetBrIf(if (normalized_opt) |*nf| nf else func_in)) {
        if (normalized_opt == null) {
            normalized_opt = try cloneFunc(gpa, func_in);
        }
        try lowerSameTargetBrIf(gpa, &normalized_opt.?, opts.allow_shared_ptr_select);
    }

    var func: *const Func = if (normalized_opt) |*nf| nf else func_in;
    var cfg = try Cfg.compute(gpa, func);
    var cfg_live = true;
    errdefer if (cfg_live) cfg.deinit(gpa);
    if (cfg.is_irreducible) return error.Unsupported;

    // Canonicalize multi-exit natural loops (innermost first), recomputing `cfg` after each
    // rewrite so outer loops see the newly inserted single-exit dispatch block.
    const max_multi_exit_rounds: usize = cfg.loops.len * 2 + 4;
    var multi_exit_rounds: usize = 0;
    while (multi_exit_rounds < max_multi_exit_rounds) : (multi_exit_rounds += 1) {
        if (!try canonicalizeOneMultiExitLoop(gpa, func_in, &normalized_opt, &cfg, opts)) break;
        if (hasSameTargetBrIf(&normalized_opt.?)) {
            try lowerSameTargetBrIf(gpa, &normalized_opt.?, opts.allow_shared_ptr_select);
        }
        func = &normalized_opt.?;
        cfg.deinit(gpa);
        cfg_live = false;
        cfg = try Cfg.compute(gpa, func);
        cfg_live = true;
        if (cfg.is_irreducible) return error.Unsupported;
    }

    // Split one shared loop exit per round and recompute `cfg` immediately so nested loops
    // never index stale `cfg.block_loop` entries for newly appended trampoline blocks.
    const max_loop_splits: usize = cfg.loops.len + 2;
    var loop_split_rounds: usize = 0;
    while (loop_split_rounds < max_loop_splits) : (loop_split_rounds += 1) {
        if (!try splitSharedLoopExits(gpa, func_in, &normalized_opt, &cfg)) break;
        func = &normalized_opt.?;
        cfg.deinit(gpa);
        cfg_live = false;
        cfg = try Cfg.compute(gpa, func);
        cfg_live = true;
        if (cfg.is_irreducible) return error.Unsupported;
    }

    var ipdom: ?[]u32 = try cfg_mod.computePostDom(gpa, func, &cfg);
    errdefer if (ipdom) |sl| gpa.free(sl);

    // Bound selection-merge splitting proportionally to original block count so checked-mode
    // kernels with many sequential early exits and nested parameterized merges normalize cleanly.
    const max_merge_splits: usize = func_in.blocks.items.len * 2 + 32;
    var split_rounds: usize = 0;
    while (split_rounds < max_merge_splits) : (split_rounds += 1) {
        if (!try splitSharedMerges(gpa, func_in, &normalized_opt, &cfg, ipdom.?, opts.split_param_merges)) break;
        gpa.free(ipdom.?);
        ipdom = null;
        func = &normalized_opt.?;
        cfg.deinit(gpa);
        cfg_live = false;
        cfg = try Cfg.compute(gpa, func);
        cfg_live = true;
        if (cfg.is_irreducible) return error.Unsupported;
        ipdom = try cfg_mod.computePostDom(gpa, func, &cfg);
    }

    const final_ipdom = ipdom.?;
    ipdom = null;
    cfg_live = false;
    const final_cloned = normalized_opt;
    normalized_opt = null;
    return .{
        .cloned_opt = final_cloned,
        .cfg = cfg,
        .ipdom = final_ipdom,
    };
}

/// Returns a deep copy of `func` so GPU CFG legalization can rewrite terminators or insert
/// synthetic exit/trampoline/dispatch blocks without mutating the caller's IR.
pub fn cloneFunc(gpa: Allocator, func: *const Func) Allocator.Error!Func {
    var cloned = Func.init(func.name, func.target);
    errdefer cloned.deinit(gpa);
    cloned.abi_cc = func.abi_cc;
    cloned.zest_verified = func.zest_verified;
    cloned.param_const_ro_mask = func.param_const_ro_mask;
    cloned.param_mut_noalias_mask = func.param_mut_noalias_mask;
    cloned.param_deref = func.param_deref;
    cloned.param_slice_len = func.param_slice_len;
    cloned.call_stack_bytes = func.call_stack_bytes;
    cloned.call_stack_align = func.call_stack_align;

    try cloned.ret_types.appendSlice(gpa, func.ret_types.items);
    try cloned.slots.appendSlice(gpa, func.slots.items);
    try cloned.gpu_shared_slots.appendSlice(gpa, func.gpu_shared_slots.items);
    try cloned.uavs.appendSlice(gpa, func.uavs.items);
    try cloned.insts.appendSlice(gpa, func.insts.items);
    try cloned.extra.appendSlice(gpa, func.extra.items);

    try cloned.blocks.ensureTotalCapacity(gpa, func.blocks.items.len + 2);
    for (func.blocks.items) |*blk| {
        var b: ir.Block = .{};
        errdefer b.deinit(gpa);
        try b.params.appendSlice(gpa, blk.params.items);
        try b.insts.appendSlice(gpa, blk.insts.items);
        cloned.blocks.appendAssumeCapacity(b);
    }
    return cloned;
}

/// Returns true iff `op` terminates kernel execution (`.ret`, `.trap`, or `.unreach`).
inline fn isKernelExitOp(op: ir.Opcode) bool {
    return op == .ret or op == .trap or op == .unreach;
}

/// Clones `func` when it has multiple kernel-exit blocks (`.ret`, `.trap`, or `.unreach`),
/// redirecting every exit to a single synthetic `exit_bb` ending in `.ret`.
///
/// Why: Checked-mode (`ReleaseSafe` / `Debug`) kernels contain safety-check `.trap` blocks
/// alongside normal `.ret` blocks. Leaving `.trap` blocks separate causes enclosing branches
/// to post-dominate at virtual `v_exit` (triggering SPIR-V `sel_ipdom_exit` and AMDGCN
/// non-hammock shared-block failures). Furthermore, bypassing empty zero-parameter exit-only
/// blocks directly to `exit_bb` automatically merges identical exit targets (such as a loop
/// whose normal exit is empty `ret` and whose checked-mode exit is empty `trap`).
/// Returns `null` when `func` already has `<= 1` exit blocks (zero allocation).
fn cloneWithSingleExit(gpa: Allocator, func: *const Func) Allocator.Error!?Func {
    var exit_count: usize = 0;
    for (func.blocks.items) |*blk| {
        const tid = blk.terminator() orelse continue;
        if (isKernelExitOp(func.instConst(tid).op)) exit_count += 1;
    }
    if (exit_count <= 1) return null;

    var cloned = try cloneFunc(gpa, func);
    errdefer cloned.deinit(gpa);

    const orig_n = func.blocks.items.len;
    const is_empty_exit = try gpa.alloc(bool, orig_n);
    defer gpa.free(is_empty_exit);
    @memset(is_empty_exit, false);

    const exit_bb = try cloned.addBlock(gpa);
    _ = try cloned.addRet(gpa, exit_bb, &.{});
    for (cloned.blocks.items[0..orig_n], 0..) |*blk, bi| {
        const tid = blk.terminator() orelse continue;
        const inst = cloned.instPtr(tid);
        if (isKernelExitOp(inst.op)) {
            if (bi != 0 and blk.params.items.len == 0 and blk.insts.items.len == 1) {
                is_empty_exit[bi] = true;
            }
            inst.op = .jmp;
            inst.data = .{ .jmp = .{ .target = exit_bb, .args = .empty } };
        }
    }

    // Bypass empty zero-parameter exit blocks directly to `exit_bb` so edges targeting
    // distinct empty `ret`/`trap` blocks share the single canonical `exit_bb` target.
    for (cloned.blocks.items[0..orig_n]) |*blk| {
        const tid = blk.terminator() orelse continue;
        const term = cloned.instPtr(tid);
        switch (term.op) {
            .jmp => {
                const t = term.data.jmp.target.index();
                if (t < orig_n and is_empty_exit[t]) {
                    term.data.jmp.target = exit_bb;
                }
            },
            .br_if => {
                const p = term.data.br_if.payload;
                const t_idx = cloned.extra.items[p];
                if (t_idx < orig_n and is_empty_exit[t_idx]) {
                    cloned.extra.items[p] = @backingInt(exit_bb);
                }
                const e_idx = cloned.extra.items[p + 3];
                if (e_idx < orig_n and is_empty_exit[e_idx]) {
                    cloned.extra.items[p + 3] = @backingInt(exit_bb);
                }
            },
            else => {},
        }
    }

    return cloned;
}

/// Returns true iff `func` contains any `br_if` whose two arms target the exact same block.
fn hasSameTargetBrIf(func: *const Func) bool {
    for (func.blocks.items) |*blk| {
        const tid = blk.terminator() orelse continue;
        const term = func.instConst(tid);
        if (term.op != .br_if) continue;
        const br = func.getBrIf(term.data.br_if.payload);
        if (br.then_bb == br.else_bb) return true;
    }
    return false;
}

/// Rewrites `br_if cond, T(a...), T(b...)` into per-argument `select` (when arms differ)
/// plus unconditional `jmp T(r...)` so neither backend sees colliding identical branch labels.
fn lowerSameTargetBrIf(gpa: Allocator, func: *Func, allow_shared_ptr_select: bool) NormError!void {
    var ta_copy: std.ArrayListUnmanaged(InstId) = .empty;
    defer ta_copy.deinit(gpa);
    var ea_copy: std.ArrayListUnmanaged(InstId) = .empty;
    defer ea_copy.deinit(gpa);
    var merged: std.ArrayListUnmanaged(InstId) = .empty;
    defer merged.deinit(gpa);

    for (0..func.blocks.items.len) |bi| {
        const tid = func.blocks.items[bi].terminator() orelse continue;
        const term = func.instConst(tid);
        if (term.op != .br_if) continue;
        const br = func.getBrIf(term.data.br_if.payload);
        if (br.then_bb != br.else_bb) continue;
        const cond = term.data.br_if.cond;
        const target = br.then_bb;

        ta_copy.clearRetainingCapacity();
        ea_copy.clearRetainingCapacity();
        merged.clearRetainingCapacity();
        try ta_copy.appendSlice(gpa, func.extraInsts(br.then_args));
        try ea_copy.appendSlice(gpa, func.extraInsts(br.else_args));
        if (ta_copy.items.len != ea_copy.items.len) return error.Unsupported;

        for (ta_copy.items, ea_copy.items) |a, b| {
            if (a != b) {
                if (!allow_shared_ptr_select and
                    func.instConst(a).ty == .ptr and
                    func.gpu_shared_slots.items.len > 0)
                {
                    return error.Unsupported;
                }
                if (func.instConst(a).ty != func.instConst(b).ty) return error.Unsupported;
            }
        }

        const bb = BlockId.fromIndex(@intCast(bi));
        _ = func.blocks.items[bi].insts.pop();
        for (ta_copy.items, ea_copy.items) |a, b| {
            if (a == b) {
                try merged.append(gpa, a);
            } else {
                const ty = func.instConst(a).ty;
                const sel = try func.appendInst(gpa, bb, .select, ty, .{
                    .select = .{ .cond = cond, .t = a, .f = b },
                });
                try merged.append(gpa, sel);
            }
        }
        _ = try func.addJmp(gpa, bb, target, merged.items);
    }
}

/// Returns true iff `target` belongs to `loop_id` or one of its nested child loops.
pub fn blockInLoop(cfg: *const Cfg, target: BlockId, loop_id: LoopId) bool {
    var cur = cfg.block_loop[target.index()];
    while (cur != .none) {
        if (cur == loop_id) return true;
        cur = cfg.loops[cur.index()].parent;
    }
    return false;
}

/// Appends an instruction directly before `bb`'s terminator (used to materialize loop-exit
/// tag and dummy constants in `bb0` so they dominate the entire function).
fn appendBeforeTerminator(
    gpa: Allocator,
    func: *Func,
    bb: BlockId,
    op: ir.Opcode,
    ty: ScalarType,
    data: ir.InstData,
) Allocator.Error!InstId {
    try func.blockPtr(bb).insts.ensureUnusedCapacity(gpa, 1);
    const term_id = func.blockPtr(bb).insts.pop().?;
    errdefer func.blockPtr(bb).insts.appendAssumeCapacity(term_id);
    const id = try func.appendInst(gpa, bb, op, ty, data);
    func.blockPtr(bb).insts.appendAssumeCapacity(term_id);
    return id;
}

/// Returns a dominating zero/undef dummy constant in `bb0` for `ty`, reusing cached entries.
fn getOrCreateDummy(
    gpa: Allocator,
    func: *Func,
    cache: *[16]InstId,
    ty: ScalarType,
    allow_ptr_undef: bool,
) NormError!InstId {
    const slot: usize = @intFromEnum(ty);
    if (slot >= cache.len) return error.Unsupported;
    if (cache[slot] != .none) return cache[slot];
    const bb0 = BlockId.fromIndex(0);
    const id: InstId = switch (ty) {
        .i1, .i8, .i16, .i32, .i64 => try appendBeforeTerminator(gpa, func, bb0, .iconst, ty, .{ .imm64 = 0 }),
        .f32, .f64 => try appendBeforeTerminator(gpa, func, bb0, .fconst, ty, .{ .imm64 = 0 }),
        .ptr => if (allow_ptr_undef)
            try appendBeforeTerminator(gpa, func, bb0, .undef, .ptr, .{ .none = {} })
        else
            return error.Unsupported,
        else => return error.Unsupported,
    };
    cache[slot] = id;
    return id;
}

/// Canonicalizes the deepest natural loop in `cfg` that has `>= 2` distinct exit targets.
///
/// How: Redirects every loop-exiting edge `lb -> E_i(args...)` to a single new `loop_exit`
/// block carrying `(exit_tag, E_0_args..., ..., E_{K-1}_args..., escaped_ssa...)`, replaces
/// outside uses of loop-defined values that no longer dominate all exit paths with the
/// corresponding `loop_exit` block parameter, and dispatches outside the loop via `br_if`
/// back to the original targets `E_0..E_{K-1}`.
fn canonicalizeOneMultiExitLoop(
    gpa: Allocator,
    func_in: *const Func,
    cloned_opt: *?Func,
    cfg: *const Cfg,
    opts: NormOptions,
) NormError!bool {
    const cur_func: *const Func = if (cloned_opt.*) |*nf| nf else func_in;

    // Pick the deepest natural loop with >= 2 distinct exit targets (innermost-first).
    var chosen_lid: ?LoopId = null;
    var chosen_depth: u32 = 0;
    var exits: std.ArrayListUnmanaged(BlockId) = .empty;
    defer exits.deinit(gpa);
    var cand_exits: std.ArrayListUnmanaged(BlockId) = .empty;
    defer cand_exits.deinit(gpa);

    for (cfg.loops, 0..) |lp, li| {
        const lid = LoopId.fromIndex(@intCast(li));
        cand_exits.clearRetainingCapacity();
        for (cfg.loopBlocks(lid)) |lb| {
            const term = cur_func.instConst(cur_func.blockConst(lb).terminator().?);
            if (term.op == .br_table) return error.Unsupported;
            const Ctx = struct {
                gpa: Allocator,
                cfg: *const Cfg,
                lid: LoopId,
                list: *std.ArrayListUnmanaged(BlockId),
            };
            var ctx: Ctx = .{ .gpa = gpa, .cfg = cfg, .lid = lid, .list = &cand_exits };
            try cur_func.forEachSuccEdge(term, &ctx, Allocator.Error, struct {
                fn cb(c: *Ctx, tgt: BlockId, _: ExtraRange) Allocator.Error!void {
                    if (blockInLoop(c.cfg, tgt, c.lid)) return;
                    for (c.list.items) |existing| {
                        if (existing == tgt) return;
                    }
                    try c.list.append(c.gpa, tgt);
                }
            }.cb);
        }
        if (cand_exits.items.len >= 2) {
            if (chosen_lid == null or lp.depth > chosen_depth) {
                chosen_lid = lid;
                chosen_depth = lp.depth;
                exits.clearRetainingCapacity();
                try exits.appendSlice(gpa, cand_exits.items);
            }
        }
    }

    const lid = chosen_lid orelse return false;
    const k = exits.items.len;
    assert(k >= 2);
    const lblocks = cfg.loopBlocks(lid);

    // Collect all blocks inside `lid` that actually exit `lid`.
    var exiting_blocks: std.ArrayListUnmanaged(BlockId) = .empty;
    defer exiting_blocks.deinit(gpa);
    for (lblocks) |lb| {
        const term = cur_func.instConst(cur_func.blockConst(lb).terminator().?);
        var is_exiting = false;
        const ECtx = struct { cfg: *const Cfg, lid: LoopId, hit: *bool };
        var ecx: ECtx = .{ .cfg = cfg, .lid = lid, .hit = &is_exiting };
        try cur_func.forEachSuccEdge(term, &ecx, error{}, struct {
            fn cb(c: *ECtx, tgt: BlockId, _: ExtraRange) error{}!void {
                if (!blockInLoop(c.cfg, tgt, c.lid)) c.hit.* = true;
            }
        }.cb);
        if (is_exiting) try exiting_blocks.append(gpa, lb);
    }

    // Build `def_block` for every SSA value in reachable blocks to detect values defined
    // inside `lid` that escape to blocks outside `lid` without dominating all exit edges.
    const num_insts = cur_func.insts.items.len;
    const def_block = try gpa.alloc(BlockId, num_insts);
    defer gpa.free(def_block);
    @memset(def_block, .none);
    for (cfg.rpo) |bb| {
        const blk = cur_func.blockConst(bb);
        for (blk.params.items) |pid| def_block[pid.index()] = bb;
        for (blk.insts.items) |iid| def_block[iid.index()] = bb;
    }

    const seen_escaped = try gpa.alloc(bool, num_insts);
    defer gpa.free(seen_escaped);
    @memset(seen_escaped, false);
    var escaped_vals: std.ArrayListUnmanaged(InstId) = .empty;
    defer escaped_vals.deinit(gpa);

    for (cfg.rpo) |bb| {
        if (blockInLoop(cfg, bb, lid)) continue;
        for (cur_func.blockConst(bb).insts.items) |iid| {
            const inst = cur_func.instConst(iid);
            const UCtx = struct {
                gpa: Allocator,
                cfg: *const Cfg,
                lid: LoopId,
                def_block: []const BlockId,
                exiting: []const BlockId,
                seen: []bool,
                out: *std.ArrayListUnmanaged(InstId),
            };
            var uctx: UCtx = .{
                .gpa = gpa,
                .cfg = cfg,
                .lid = lid,
                .def_block = def_block,
                .exiting = exiting_blocks.items,
                .seen = seen_escaped,
                .out = &escaped_vals,
            };
            try cur_func.forEachOperand(inst, &uctx, Allocator.Error, struct {
                fn cb(c: *UCtx, op_id: InstId) Allocator.Error!void {
                    if (op_id == .none) return;
                    const idx = op_id.index();
                    if (idx >= c.def_block.len or c.seen[idx]) return;
                    const db = c.def_block[idx];
                    if (db == .none or !blockInLoop(c.cfg, db, c.lid)) return;
                    var doms_all = true;
                    for (c.exiting) |eb| {
                        if (!c.cfg.dominates(db, eb)) {
                            doms_all = false;
                            break;
                        }
                    }
                    if (!doms_all) {
                        c.seen[idx] = true;
                        try c.out.append(c.gpa, op_id);
                    }
                }
            }.cb);
        }
    }

    if (cloned_opt.* == null) {
        cloned_opt.* = try cloneFunc(gpa, func_in);
    }
    const nf = &cloned_opt.*.?;
    const bb0 = BlockId.fromIndex(0);

    // Materialize exit-tag constants and dummy zero/undef values in `bb0`.
    const tag_ty: ScalarType = if (k == 2) .i1 else .i32;
    const tag_consts = try gpa.alloc(InstId, k);
    defer gpa.free(tag_consts);
    for (0..k) |ei| {
        tag_consts[ei] = try appendBeforeTerminator(gpa, nf, bb0, .iconst, tag_ty, .{ .imm64 = @intCast(ei) });
    }

    var dummy_cache: [16]InstId = @splat(.none);
    const allow_ptr_undef = opts.allow_ptr_undef and (opts.allow_shared_ptr_select or nf.gpu_shared_slots.items.len == 0);

    const exit_param_starts = try gpa.alloc(usize, k);
    defer gpa.free(exit_param_starts);
    const exit_param_lens = try gpa.alloc(usize, k);
    defer gpa.free(exit_param_lens);

    const loop_exit = try nf.addBlock(gpa);
    const tag_param = try nf.addBlockParam(gpa, loop_exit, tag_ty);

    var exit_param_copies: std.ArrayListUnmanaged(InstId) = .empty;
    defer exit_param_copies.deinit(gpa);
    var exit_param_dummies: std.ArrayListUnmanaged(InstId) = .empty;
    defer exit_param_dummies.deinit(gpa);

    for (exits.items, 0..) |e_bb, ei| {
        exit_param_starts[ei] = exit_param_copies.items.len;
        const e_params = nf.blockConst(e_bb).params.items;
        exit_param_lens[ei] = e_params.len;
        // Copy param types first because `addBlockParam` appends to `nf.insts`.
        var tys: std.ArrayListUnmanaged(ScalarType) = .empty;
        defer tys.deinit(gpa);
        for (e_params) |pid| try tys.append(gpa, nf.instConst(pid).ty);
        for (tys.items) |pty| {
            const pcopy = try nf.addBlockParam(gpa, loop_exit, pty);
            const dummy = try getOrCreateDummy(gpa, nf, &dummy_cache, pty, allow_ptr_undef);
            try exit_param_copies.append(gpa, pcopy);
            try exit_param_dummies.append(gpa, dummy);
        }
    }

    const esc_params = try gpa.alloc(InstId, escaped_vals.items.len);
    defer gpa.free(esc_params);
    const esc_dummies = try gpa.alloc(InstId, escaped_vals.items.len);
    defer gpa.free(esc_dummies);
    for (escaped_vals.items, 0..) |ev, i| {
        const ety = nf.instConst(ev).ty;
        esc_params[i] = try nf.addBlockParam(gpa, loop_exit, ety);
        esc_dummies[i] = try getOrCreateDummy(gpa, nf, &dummy_cache, ety, allow_ptr_undef);
    }

    // Rewrite outside uses of escaped SSA values to read `loop_exit`'s parameters.
    if (escaped_vals.items.len > 0) {
        const replace_map = try gpa.alloc(InstId, nf.insts.items.len);
        defer gpa.free(replace_map);
        @memset(replace_map, .none);
        for (escaped_vals.items, 0..) |ev, i| {
            replace_map[ev.index()] = esc_params[i];
        }
        for (cfg.rpo) |bb| {
            if (blockInLoop(cfg, bb, lid)) continue;
            for (nf.blockConst(bb).insts.items) |iid| {
                simplify_cfg.rewriteOperands(nf, iid, replace_map);
            }
        }
    }

    // Redirect every loop-exiting edge in `lblocks` to `loop_exit`.
    var orig_args: std.ArrayListUnmanaged(InstId) = .empty;
    defer orig_args.deinit(gpa);
    var new_args: std.ArrayListUnmanaged(InstId) = .empty;
    defer new_args.deinit(gpa);

    const buildExitArgs = struct {
        fn run(
            g: Allocator,
            c: *const Cfg,
            lb: BlockId,
            ei: usize,
            tag_c: InstId,
            orig: []const InstId,
            starts: []const usize,
            lens: []const usize,
            dummies: []const InstId,
            esc_v: []const InstId,
            esc_d: []const InstId,
            def_b: []const BlockId,
            out: *std.ArrayListUnmanaged(InstId),
        ) Allocator.Error!void {
            out.clearRetainingCapacity();
            try out.append(g, tag_c);
            for (0..starts.len) |j| {
                const st = starts[j];
                const ln = lens[j];
                if (j == ei) {
                    assert(orig.len == ln);
                    try out.appendSlice(g, orig);
                } else {
                    try out.appendSlice(g, dummies[st .. st + ln]);
                }
            }
            for (esc_v, 0..) |ev, e_idx| {
                if (c.dominates(def_b[ev.index()], lb)) {
                    try out.append(g, ev);
                } else {
                    try out.append(g, esc_d[e_idx]);
                }
            }
        }
    }.run;

    for (lblocks) |lb| {
        const tid = nf.blocks.items[lb.index()].terminator().?;
        const op = nf.instConst(tid).op;
        switch (op) {
            .jmp => {
                const tgt = nf.instConst(tid).data.jmp.target;
                const ei = findBlockIndex(exits.items, tgt) orelse continue;
                orig_args.clearRetainingCapacity();
                try orig_args.appendSlice(gpa, nf.extraInsts(nf.instConst(tid).data.jmp.args));
                try buildExitArgs(
                    gpa,
                    cfg,
                    lb,
                    ei,
                    tag_consts[ei],
                    orig_args.items,
                    exit_param_starts,
                    exit_param_lens,
                    exit_param_dummies.items,
                    escaped_vals.items,
                    esc_dummies,
                    def_block,
                    &new_args,
                );
                const range = try nf.addInstList(gpa, new_args.items);
                nf.instPtr(tid).data.jmp = .{ .target = loop_exit, .args = range };
            },
            .br_if => {
                const payload = nf.instConst(tid).data.br_if.payload;
                const br = nf.getBrIf(payload);
                if (findBlockIndex(exits.items, br.then_bb)) |ei| {
                    orig_args.clearRetainingCapacity();
                    try orig_args.appendSlice(gpa, nf.extraInsts(br.then_args));
                    try buildExitArgs(
                        gpa,
                        cfg,
                        lb,
                        ei,
                        tag_consts[ei],
                        orig_args.items,
                        exit_param_starts,
                        exit_param_lens,
                        exit_param_dummies.items,
                        escaped_vals.items,
                        esc_dummies,
                        def_block,
                        &new_args,
                    );
                    const range = try nf.addInstList(gpa, new_args.items);
                    nf.extra.items[payload] = @backingInt(loop_exit);
                    nf.extra.items[payload + 1] = range.start;
                    nf.extra.items[payload + 2] = range.len;
                }
                const br2 = nf.getBrIf(payload);
                if (findBlockIndex(exits.items, br2.else_bb)) |ei| {
                    orig_args.clearRetainingCapacity();
                    try orig_args.appendSlice(gpa, nf.extraInsts(br2.else_args));
                    try buildExitArgs(
                        gpa,
                        cfg,
                        lb,
                        ei,
                        tag_consts[ei],
                        orig_args.items,
                        exit_param_starts,
                        exit_param_lens,
                        exit_param_dummies.items,
                        escaped_vals.items,
                        esc_dummies,
                        def_block,
                        &new_args,
                    );
                    const range = try nf.addInstList(gpa, new_args.items);
                    nf.extra.items[payload + 3] = @backingInt(loop_exit);
                    nf.extra.items[payload + 4] = range.start;
                    nf.extra.items[payload + 5] = range.len;
                }
            },
            else => {},
        }
    }

    // Emit the outside-of-loop dispatch tree from `loop_exit` back to `E_0..E_{K-1}`.
    if (k == 2) {
        const a0 = exit_param_copies.items[exit_param_starts[0] .. exit_param_starts[0] + exit_param_lens[0]];
        const a1 = exit_param_copies.items[exit_param_starts[1] .. exit_param_starts[1] + exit_param_lens[1]];
        _ = try nf.addBrIf(gpa, loop_exit, tag_param, exits.items[1], a1, exits.items[0], a0);
    } else {
        var cur_bb = loop_exit;
        for (0..k - 1) |ei| {
            const cmp = try nf.appendInst(gpa, cur_bb, .icmp, .i1, .{
                .icmp = .{ .cond = .eq, .a = tag_param, .b = tag_consts[ei] },
            });
            const ai = exit_param_copies.items[exit_param_starts[ei] .. exit_param_starts[ei] + exit_param_lens[ei]];
            if (ei == k - 2) {
                const alast = exit_param_copies.items[exit_param_starts[k - 1] .. exit_param_starts[k - 1] + exit_param_lens[k - 1]];
                _ = try nf.addBrIf(gpa, cur_bb, cmp, exits.items[ei], ai, exits.items[k - 1], alast);
            } else {
                const next_bb = try nf.addBlock(gpa);
                _ = try nf.addBrIf(gpa, cur_bb, cmp, exits.items[ei], ai, next_bb, &.{});
                cur_bb = next_bb;
            }
        }
    }

    return true;
}

fn findBlockIndex(haystack: []const BlockId, needle: BlockId) ?usize {
    for (haystack, 0..) |b, i| {
        if (b == needle) return i;
    }
    return null;
}

/// Inserts a dedicated forwarding exit trampoline whenever a single-exit natural loop exits
/// into a block that also has reachable predecessors outside the loop.
///
/// Splits one loop per invocation so the caller immediately recomputes `cfg` before
/// inspecting outer loops.
fn splitSharedLoopExits(
    gpa: Allocator,
    func_in: *const Func,
    cloned_opt: *?Func,
    cfg: *const Cfg,
) NormError!bool {
    var param_tys: std.ArrayListUnmanaged(ScalarType) = .empty;
    defer param_tys.deinit(gpa);
    var tramp_params: std.ArrayListUnmanaged(InstId) = .empty;
    defer tramp_params.deinit(gpa);

    for (cfg.loops, 0..) |loop, li| {
        const lid = LoopId.fromIndex(@intCast(li));
        const lblocks = cfg.loopBlocks(lid);
        var merge_bb: ?BlockId = null;
        var bad_exit = false;
        const cur_func: *const Func = if (cloned_opt.*) |*nf| nf else func_in;
        for (lblocks) |lb| {
            const term = cur_func.instConst(cur_func.blockConst(lb).terminator().?);
            if (term.op == .br_table) return error.Unsupported;
            const Ctx = struct { cfg: *const Cfg, lid: LoopId, merge: *?BlockId, bad: *bool };
            var ctx: Ctx = .{ .cfg = cfg, .lid = lid, .merge = &merge_bb, .bad = &bad_exit };
            try cur_func.forEachSuccEdge(term, &ctx, error{}, struct {
                fn cb(c: *Ctx, target: BlockId, _: ExtraRange) error{}!void {
                    if (blockInLoop(c.cfg, target, c.lid)) return;
                    if (c.merge.*) |existing| {
                        if (existing != target) c.bad.* = true;
                    } else {
                        c.merge.* = target;
                    }
                }
            }.cb);
            if (bad_exit) break;
        }
        if (bad_exit) continue;
        const m_bb = merge_bb orelse continue;
        // A loop exiting into a sibling tail-loop header sees `block_loop[m_bb] == sibling_lid`,
        // so compare against the sibling loop's parent rather than `block_loop[m_bb]` directly.
        const m_lid = cfg.block_loop[m_bb.index()];
        const m_parent = if (m_lid != .none and cfg.loops[m_lid.index()].header == m_bb)
            cfg.loops[m_lid.index()].parent
        else
            m_lid;
        if (m_parent != loop.parent) continue;

        var has_ext_pred = false;
        for (cfg.preds(m_bb)) |p| {
            if (cfg.isReachable(p) and !blockInLoop(cfg, p, lid)) {
                has_ext_pred = true;
                break;
            }
        }
        if (!has_ext_pred) continue;

        if (cloned_opt.* == null) {
            cloned_opt.* = try cloneFunc(gpa, func_in);
        }
        const nf = &cloned_opt.*.?;

        param_tys.clearRetainingCapacity();
        tramp_params.clearRetainingCapacity();
        for (nf.blockConst(m_bb).params.items) |pid| {
            try param_tys.append(gpa, nf.instConst(pid).ty);
        }
        const tramp = try nf.addBlock(gpa);
        for (param_tys.items) |pty| {
            try tramp_params.append(gpa, try nf.addBlockParam(gpa, tramp, pty));
        }
        _ = try nf.addJmp(gpa, tramp, m_bb, tramp_params.items);

        for (lblocks) |lb| {
            const tid = nf.blocks.items[lb.index()].terminator().?;
            const term = nf.instPtr(tid);
            switch (term.op) {
                .jmp => {
                    if (term.data.jmp.target == m_bb) term.data.jmp.target = tramp;
                },
                .br_if => {
                    const p = term.data.br_if.payload;
                    if (nf.extra.items[p] == @backingInt(m_bb)) nf.extra.items[p] = @backingInt(tramp);
                    if (nf.extra.items[p + 3] == @backingInt(m_bb)) nf.extra.items[p + 3] = @backingInt(tramp);
                },
                else => {},
            }
        }
        return true;
    }
    return false;
}

/// Nests shared or non-strictly-dominated selection merges behind a dedicated forwarding
/// trampoline block (`tramp(p...) -> jmp m_bb(p...)`).
///
/// Why: Both sequential early returns (`if (c1) return; if (c2) return;`) and chained
/// `if / else if` expressions carrying SSA values (`bb_a -> bb_b -> bb_merge(x)`) share a
/// single immediate post-dominator `m_bb` that is not strictly dominated by the inner branch.
/// Redirecting edges originating within `dom(bb)` through a fresh trampoline gives the inner
/// branch a unique, strictly dominated merge block while preserving all block parameters.
fn splitSharedMerges(
    gpa: Allocator,
    func_in: *const Func,
    cloned_opt: *?Func,
    cfg: *const Cfg,
    ipdom: []const u32,
    split_param_merges: bool,
) NormError!bool {
    const cur_func: *const Func = if (cloned_opt.*) |*nf| nf else func_in;
    const n = cur_func.blocks.items.len;
    const owner = try gpa.alloc(u32, n);
    defer gpa.free(owner);
    @memset(owner, std.math.maxInt(u32));

    var param_tys: std.ArrayListUnmanaged(ScalarType) = .empty;
    defer param_tys.deinit(gpa);
    var tramp_params: std.ArrayListUnmanaged(InstId) = .empty;
    defer tramp_params.deinit(gpa);

    for (cfg.rpo) |bb| {
        const bi = bb.index();
        const lid = cfg.block_loop[bi];
        if (lid != .none and cfg.loops[lid.index()].header == bb) continue;
        const term = cur_func.instConst(cur_func.blockConst(bb).terminator().?);
        if (term.op != .br_if) continue;
        const br = cur_func.getBrIf(term.data.br_if.payload);
        if (br.then_bb == br.else_bb) continue;
        if (lid != .none) {
            const header = cfg.loops[lid.index()].header;
            var exit_bb: ?BlockId = null;
            for (cfg.loopBlocks(lid)) |lb| {
                const lt = cur_func.instConst(cur_func.blockConst(lb).terminator().?);
                if (lt.op == .jmp and !blockInLoop(cfg, lt.data.jmp.target, lid)) {
                    exit_bb = lt.data.jmp.target;
                } else if (lt.op == .br_if) {
                    const lbr = cur_func.getBrIf(lt.data.br_if.payload);
                    if (!blockInLoop(cfg, lbr.then_bb, lid)) exit_bb = lbr.then_bb;
                    if (!blockInLoop(cfg, lbr.else_bb, lid)) exit_bb = lbr.else_bb;
                }
            }
            if (exit_bb) |m| {
                if (br.then_bb == m or br.else_bb == m or br.then_bb == header or br.else_bb == header) continue;
            }
        }
        const ip = ipdom[bi];
        if (ip >= n) continue;
        const m_bb = BlockId.fromIndex(ip);
        const strictly_dom = cfg.strictlyDominates(bb, m_bb);
        if (strictly_dom and owner[ip] == std.math.maxInt(u32)) {
            owner[ip] = bi;
            continue;
        }
        if (!split_param_merges and cur_func.blockConst(m_bb).params.items.len != 0) continue;

        const m_lid = cfg.block_loop[m_bb.index()];
        const m_parent = if (m_lid != .none and cfg.loops[m_lid.index()].header == m_bb)
            cfg.loops[m_lid.index()].parent
        else
            m_lid;
        if (m_parent != lid) continue;

        // Only split when every path leaving `dom(bb)` converges at `m_bb` and at least
        // one edge inside `dom(bb)` targets `m_bb`, guaranteeing `tramp` becomes `bb`'s
        // unique strictly-dominated post-dominator with zero orphan blocks.
        const in_dom = try gpa.alloc(bool, n);
        defer gpa.free(in_dom);
        @memset(in_dom, false);
        for (cfg.rpo) |cand| {
            if (cand == bb or cfg.strictlyDominates(bb, cand)) {
                in_dom[cand.index()] = true;
            }
        }
        var has_edge_to_merge = false;
        var escapes_dom = false;
        for (cfg.rpo) |cand| {
            if (!in_dom[cand.index()]) continue;
            const ctid = cur_func.blockConst(cand).terminator().?;
            const cterm = cur_func.instConst(ctid);
            switch (cterm.op) {
                .jmp => {
                    const tgt = cterm.data.jmp.target;
                    if (tgt == m_bb) {
                        has_edge_to_merge = true;
                    } else if (!in_dom[tgt.index()]) {
                        escapes_dom = true;
                        break;
                    }
                },
                .br_if => {
                    const cbr = cur_func.getBrIf(cterm.data.br_if.payload);
                    if (cbr.then_bb == m_bb) {
                        has_edge_to_merge = true;
                    } else if (!in_dom[cbr.then_bb.index()]) {
                        escapes_dom = true;
                        break;
                    }
                    if (cbr.else_bb == m_bb) {
                        has_edge_to_merge = true;
                    } else if (!in_dom[cbr.else_bb.index()]) {
                        escapes_dom = true;
                        break;
                    }
                },
                else => {
                    escapes_dom = true;
                    break;
                },
            }
        }
        if (!has_edge_to_merge or escapes_dom) continue;

        if (cloned_opt.* == null) {
            cloned_opt.* = try cloneFunc(gpa, func_in);
        }
        const nf = &cloned_opt.*.?;

        param_tys.clearRetainingCapacity();
        tramp_params.clearRetainingCapacity();
        for (nf.blockConst(m_bb).params.items) |pid| {
            try param_tys.append(gpa, nf.instConst(pid).ty);
        }
        const tramp = try nf.addBlock(gpa);
        for (param_tys.items) |pty| {
            try tramp_params.append(gpa, try nf.addBlockParam(gpa, tramp, pty));
        }
        _ = try nf.addJmp(gpa, tramp, m_bb, tramp_params.items);

        for (cfg.rpo) |cand| {
            if (!in_dom[cand.index()]) continue;
            const ctid = nf.blocks.items[cand.index()].terminator().?;
            const cterm = nf.instPtr(ctid);
            switch (cterm.op) {
                .jmp => {
                    if (cterm.data.jmp.target == m_bb) cterm.data.jmp.target = tramp;
                },
                .br_if => {
                    const p = cterm.data.br_if.payload;
                    if (nf.extra.items[p] == @backingInt(m_bb)) nf.extra.items[p] = @backingInt(tramp);
                    if (nf.extra.items[p + 3] == @backingInt(m_bb)) nf.extra.items[p + 3] = @backingInt(tramp);
                },
                else => {},
            }
        }
        return true;
    }
    return false;
}
