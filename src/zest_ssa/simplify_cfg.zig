//! Target-independent CFG simplification and block-parameter jump threading.
//!
//! Transformations (iterated to a bounded fixpoint):
//! 1. Constant-branch folding (`br_if(iconst)`, identical-target `br_if`, `br_table(iconst)`)
//! 2. Pure `.unreach` arm folding (NEVER folds `.trap` safety checks!)
//! 3. Jump threading: specializes `br_if(param)`, `br_if(icmp(param, const))`, and
//!    `br_table(param)` along incoming edges that pass a constant `iconst`
//! 4. Empty jump-block forwarding (eliminates trampoline/bounce blocks)
//! 5. Single-predecessor linear block merging (`A -> B` where `B` has 1 incoming edge)
//! 6. Dead unreachable-block compaction (dense `BlockId` renumbering)
//!
//! Zero target-arch coupling: operates purely on `ir.Func` and `cfg.Cfg`.

const std = @import("std");
const assert = std.debug.assert;
const Allocator = std.mem.Allocator;

const ir = @import("ir.zig");
const cfg_mod = @import("cfg.zig");
const gvn = @import("gvn.zig");

const Func = ir.Func;
const Inst = ir.Inst;
const InstId = ir.InstId;
const BlockId = ir.BlockId;
const ScalarType = ir.ScalarType;
const ICmpCond = ir.ICmpCond;
const ExtraRange = ir.ExtraRange;
const Cfg = cfg_mod.Cfg;

pub const Stats = struct {
    branches_folded: u32 = 0,
    unreach_folded: u32 = 0,
    jumps_threaded: u32 = 0,
    empty_forwarded: u32 = 0,
    blocks_merged: u32 = 0,
    blocks_removed: u32 = 0,
    params_removed: u32 = 0,
    if_converted: u32 = 0,
    returns_merged: u32 = 0,

    pub fn changedAny(self: Stats) bool {
        return self.branches_folded > 0 or
            self.unreach_folded > 0 or
            self.jumps_threaded > 0 or
            self.empty_forwarded > 0 or
            self.blocks_merged > 0 or
            self.blocks_removed > 0 or
            self.params_removed > 0 or
            self.if_converted > 0 or
            self.returns_merged > 0;
    }
};

/// Evaluates an integer comparison on masked `u64` constant operands.
pub fn evalICmpConst(cond: ICmpCond, a_raw: u64, b_raw: u64, ty: ScalarType, target: ir.TargetConfig) ?bool {
    const bits = ty.bitSize(target);
    if (bits == 0 or bits > 64) return null;
    const mask: u64 = if (bits == 64) std.math.maxInt(u64) else (@as(u64, 1) << @intCast(bits)) - 1;
    const ua = a_raw & mask;
    const ub = b_raw & mask;
    const sa = signExtendToI64(ua, bits);
    const sb = signExtendToI64(ub, bits);
    return switch (cond) {
        .eq => ua == ub,
        .ne => ua != ub,
        .ult => ua < ub,
        .ule => ua <= ub,
        .ugt => ua > ub,
        .uge => ua >= ub,
        .slt => sa < sb,
        .sle => sa <= sb,
        .sgt => sa > sb,
        .sge => sa >= sb,
    };
}

fn signExtendToI64(u: u64, bits: u16) i64 {
    if (bits >= 64) return @bitCast(u);
    const shift: u6 = @intCast(64 - bits);
    const signed: i64 = @bitCast(u << shift);
    return signed >> shift;
}

/// Runs CFG simplification to a bounded fixpoint (max 8 rounds), compacting
/// dead unreachable blocks if any became unreachable.
pub fn run(gpa: Allocator, func: *Func) Allocator.Error!Stats {
    var stats: Stats = .{};
    if (func.blocks.items.len == 0) return stats;

    var round: usize = 0;
    while (round < 8) : (round += 1) {
        var round_changed = false;

        if (try foldConstantAndUnreachBranches(gpa, func, &stats)) round_changed = true;
        if (try foldIdentityCondReturns(gpa, func, &stats)) round_changed = true;
        if (try propagateDominatedEqualities(gpa, func, &stats)) round_changed = true;
        if (try removeUnusedBlockParams(gpa, func, &stats)) round_changed = true;
        if (try localizeBrTableEscapingParams(gpa, func)) round_changed = true;
        if (try threadConstantBlockParams(gpa, func, &stats)) round_changed = true;
        if (try threadDiamondConstantParamBlocks(gpa, func, &stats)) round_changed = true;
        if (try forwardEmptyJumpBlocks(gpa, func, &stats)) round_changed = true;
        if (try ifConvertPureBranches(gpa, func, &stats)) round_changed = true;
        if (try fuseDisjointBitfieldBranches(gpa, func, &stats)) round_changed = true;
        if (try foldRangeCheckBranches(gpa, func, &stats)) round_changed = true;
        if (try foldOrChainToBitmaskBranches(gpa, func, &stats)) round_changed = true;
        if (try foldTwoTargetBrTableToBitmask(gpa, func, &stats)) round_changed = true;
        if (try foldValueRangeAndBitmask(gpa, func, &stats)) round_changed = true;
        if (try subsumeDisjointGuards(gpa, func, &stats)) round_changed = true;
        if (try tailMergeIdenticalReturnBlocks(gpa, func, &stats)) round_changed = true;
        if (try compactUnreachableBlocks(gpa, func, &stats)) round_changed = true;
        if (try eliminateSinglePredBlockParams(gpa, func, &stats)) round_changed = true;
        if (try eliminateUniformBlockParams(gpa, func, &stats)) round_changed = true;
        if (try mergeLinearBlocks(gpa, func, &stats)) round_changed = true;

        if (!round_changed) break;
    }

    _ = try compactUnreachableBlocks(gpa, func, &stats);
    return stats;
}

fn isPureUnreachBlock(func: *const Func, bb: BlockId) bool {
    const blk = func.blockConst(bb);
    if (blk.insts.items.len != 1) return false;
    return func.instConst(blk.insts.items[0]).op == .unreach;
}

/// Extracts the returned SSA value from a bare single-`.ret` block (0 or 1 block param),
/// substituting `edge_args[0]` when the block returns its own parameter.
fn extractPureRetVal(func: *const Func, bb: BlockId, edge_args: ExtraRange) ?InstId {
    const blk = func.blockConst(bb);
    if (blk.insts.items.len != 1) return null;
    const term = func.instConst(blk.insts.items[0]);
    if (term.op != .ret) return null;
    const rvals = func.extraInsts(term.data.ret.vals);
    if (rvals.len != 1) return null;
    const rv = rvals[0];
    if (blk.params.items.len == 0) {
        return rv;
    }
    if (blk.params.items.len == 1 and edge_args.len == 1) {
        if (rv == blk.params.items[0]) {
            return func.extraInsts(edge_args)[0];
        }
        if (func.instConst(rv).block != bb) return rv;
    }
    return null;
}

/// Folds identity conditional return diamonds directly into `ret x`:
///   `br_if(icmp_eq(x, c), bb_ret_c, bb_ret_x)` -> `ret x`
///   `br_if(icmp_ne(x, c), bb_ret_x, bb_ret_c)` -> `ret x`
/// (symmetric in `(x, c)`). Unblocks sibling tail calls in wrappers such as
/// `if (res == null) return null; return res;` (`repalloc_extended`).
fn foldIdentityCondReturns(gpa: Allocator, func: *Func, stats: *Stats) Allocator.Error!bool {
    if (func.ret_types.items.len != 1) return false;
    const ret_ty = func.ret_types.items[0];
    var changed = false;
    for (func.blocks.items) |*blk| {
        if (blk.insts.items.len == 0) continue;
        const term_id = blk.insts.items[blk.insts.items.len - 1];
        const term = func.instConst(term_id);
        if (term.op != .br_if) continue;
        const cond_i = func.instConst(term.data.br_if.cond);
        if (cond_i.op != .icmp) continue;
        const ic = cond_i.data.icmp;
        if (ic.cond != .eq and ic.cond != .ne) continue;
        const br = func.getBrIf(term.data.br_if.payload);
        const t_val = extractPureRetVal(func, br.then_bb, br.then_args) orelse continue;
        const e_val = extractPureRetVal(func, br.else_bb, br.else_args) orelse continue;
        const a = ic.a;
        const b = ic.b;
        const x_val: ?InstId = if (ic.cond == .eq) blk_eq: {
            if (t_val == b and e_val == a) break :blk_eq a;
            if (t_val == a and e_val == b) break :blk_eq b;
            break :blk_eq null;
        } else blk_ne: {
            if (t_val == a and e_val == b) break :blk_ne a;
            if (t_val == b and e_val == a) break :blk_ne b;
            break :blk_ne null;
        };
        if (x_val) |rv| {
            if (func.instConst(rv).ty != ret_ty) continue;
            const one = [1]InstId{rv};
            const r = try func.addInstList(gpa, &one);
            const term_p = func.instPtr(term_id);
            term_p.op = .ret;
            term_p.ty = .void;
            term_p.data = .{ .ret = .{ .vals = r } };
            stats.branches_folded += 1;
            changed = true;
        }
    }
    return changed;
}

fn extraArgsEqual(func: *const Func, a: ExtraRange, b: ExtraRange) bool {
    if (a.len != b.len) return false;
    const sa = func.extraInsts(a);
    const sb = func.extraInsts(b);
    return std.mem.eql(InstId, sa, sb);
}

fn foldConstantAndUnreachBranches(gpa: Allocator, func: *Func, stats: *Stats) Allocator.Error!bool {
    _ = gpa;
    var changed = false;

    for (func.blocks.items, 0..) |*blk, bi| {
        _ = bi;
        if (blk.insts.items.len == 0) continue;
        const term_id = blk.insts.items[blk.insts.items.len - 1];
        const term = func.instConst(term_id);

        switch (term.op) {
            .br_if => {
                const payload = term.data.br_if.payload;
                const br = func.getBrIf(payload);
                const cond_id = term.data.br_if.cond;
                const cond_inst = func.instConst(cond_id);

                // 1. Constant condition `br_if(iconst)`
                if (cond_inst.op == .iconst) {
                    const take_then = cond_inst.data.imm64 != 0;
                    const dst_bb = if (take_then) br.then_bb else br.else_bb;
                    const dst_args = if (take_then) br.then_args else br.else_args;
                    const mut_t = func.instPtr(term_id);
                    mut_t.op = .jmp;
                    mut_t.data = .{ .jmp = .{ .target = dst_bb, .args = dst_args } };
                    stats.branches_folded += 1;
                    changed = true;
                    continue;
                }

                // 1b. Strip `trunc(zext*(x: i1))` wrapper on `br_if` condition.
                if (cond_inst.op == .trunc) {
                    var src_id = cond_inst.data.un.a;
                    var steps: usize = 0;
                    while (steps < 8) : (steps += 1) {
                        const si = func.instConst(src_id);
                        if (si.op != .zext) break;
                        src_id = si.data.un.a;
                    }
                    if (func.instConst(src_id).ty == .i1) {
                        func.instPtr(term_id).data.br_if.cond = src_id;
                        changed = true;
                        continue;
                    }
                }

                // 1c. Constant `br_if(icmp(iconst, iconst))`, self-compare `icmp(x, x)`,
                //     and `br_if(icmp(cond, zext*(x: i1), iconst))` (e.g. exposed after CFG
                //     block-param substitution when GVN has already run).
                if (cond_inst.op == .icmp) {
                    const cmp = cond_inst.data.icmp;
                    const a_i = func.instConst(cmp.a);
                    const b_i = func.instConst(cmp.b);
                    const maybe_const: ?bool = if (cmp.a == cmp.b)
                        switch (cmp.cond) {
                            .eq, .sle, .sge, .ule, .uge => true,
                            .ne, .slt, .sgt, .ult, .ugt => false,
                        }
                    else if (a_i.op == .iconst and b_i.op == .iconst)
                        evalICmpConst(cmp.cond, a_i.data.imm64, b_i.data.imm64, a_i.ty, func.target)
                    else
                        null;

                    if (maybe_const) |take_then| {
                        const dst_bb = if (take_then) br.then_bb else br.else_bb;
                        const dst_args = if (take_then) br.then_args else br.else_args;
                        const mut_t = func.instPtr(term_id);
                        mut_t.op = .jmp;
                        mut_t.data = .{ .jmp = .{ .target = dst_bb, .args = dst_args } };
                        stats.branches_folded += 1;
                        changed = true;
                        continue;
                    }

                    // Strip `icmp(cond, zext*(x: i1), iconst)` (or constant on LHS) directly on `br_if`.
                    const norm: ?struct { cond: ICmpCond, lhs: InstId, rhs_k: u64, cmp_ty: ScalarType } =
                        if (b_i.op == .iconst)
                            .{ .cond = cmp.cond, .lhs = cmp.a, .rhs_k = b_i.data.imm64, .cmp_ty = a_i.ty }
                        else if (a_i.op == .iconst)
                            .{ .cond = cmp.cond.swap(), .lhs = cmp.b, .rhs_k = a_i.data.imm64, .cmp_ty = b_i.ty }
                        else
                            null;
                    if (norm) |n| {
                        var base_id = n.lhs;
                        var steps: usize = 0;
                        while (steps < 8) : (steps += 1) {
                            const bi_inst = func.instConst(base_id);
                            if (bi_inst.op != .zext) break;
                            base_id = bi_inst.data.un.a;
                        }
                        if (func.instConst(base_id).ty == .i1) {
                            const wf = evalICmpConst(n.cond, 0, n.rhs_k, n.cmp_ty, func.target);
                            const wt = evalICmpConst(n.cond, 1, n.rhs_k, n.cmp_ty, func.target);
                            if (wf != null and wt != null) {
                                if (wt.? == wf.?) {
                                    const dst_bb = if (wt.?) br.then_bb else br.else_bb;
                                    const dst_args = if (wt.?) br.then_args else br.else_args;
                                    const mut_t = func.instPtr(term_id);
                                    mut_t.op = .jmp;
                                    mut_t.data = .{ .jmp = .{ .target = dst_bb, .args = dst_args } };
                                    stats.branches_folded += 1;
                                    changed = true;
                                    continue;
                                }
                                func.instPtr(term_id).data.br_if.cond = base_id;
                                if (!wt.?) {
                                    // Negated sense: swap `(then_bb, then_args) <-> (else_bb, else_args)`.
                                    const s = func.extra.items[payload..][0..6];
                                    std.mem.swap(u32, &s[0], &s[3]);
                                    std.mem.swap(u32, &s[1], &s[4]);
                                    std.mem.swap(u32, &s[2], &s[5]);
                                }
                                changed = true;
                                continue;
                            }
                        }
                    }
                }

                // 2. Identical target & identical args
                if (br.then_bb == br.else_bb and extraArgsEqual(func, br.then_args, br.else_args)) {
                    const mut_t = func.instPtr(term_id);
                    mut_t.op = .jmp;
                    mut_t.data = .{ .jmp = .{ .target = br.then_bb, .args = br.then_args } };
                    stats.branches_folded += 1;
                    changed = true;
                    continue;
                }

                // 3. Pure `.unreach` arm fold (never folds `.trap`!)
                const then_unreach = isPureUnreachBlock(func, br.then_bb);
                const else_unreach = isPureUnreachBlock(func, br.else_bb);
                if (then_unreach and else_unreach) {
                    const mut_t = func.instPtr(term_id);
                    mut_t.op = .unreach;
                    mut_t.data = .{ .none = {} };
                    stats.unreach_folded += 1;
                    changed = true;
                } else if (then_unreach) {
                    const mut_t = func.instPtr(term_id);
                    mut_t.op = .jmp;
                    mut_t.data = .{ .jmp = .{ .target = br.else_bb, .args = br.else_args } };
                    stats.unreach_folded += 1;
                    changed = true;
                } else if (else_unreach) {
                    const mut_t = func.instPtr(term_id);
                    mut_t.op = .jmp;
                    mut_t.data = .{ .jmp = .{ .target = br.then_bb, .args = br.then_args } };
                    stats.unreach_folded += 1;
                    changed = true;
                }
            },
            .br_table => {
                const view = func.getBrTable(term.data.br_table.payload);
                const val_inst = func.instConst(term.data.br_table.val);
                if (val_inst.op == .iconst) {
                    const v = val_inst.data.imm64;
                    var dst_bb = view.default_bb;
                    var dst_args = view.default_args;
                    for (0..view.case_count) |ci| {
                        const c = view.caseAt(func, @intCast(ci));
                        if (v >= c.lo and v <= c.hi) {
                            dst_bb = c.target;
                            dst_args = c.args;
                            break;
                        }
                    }
                    const mut_t = func.instPtr(term_id);
                    mut_t.op = .jmp;
                    mut_t.data = .{ .jmp = .{ .target = dst_bb, .args = dst_args } };
                    stats.branches_folded += 1;
                    changed = true;
                } else if (view.case_count == 0) {
                    const mut_t = func.instPtr(term_id);
                    mut_t.op = .jmp;
                    mut_t.data = .{ .jmp = .{ .target = view.default_bb, .args = view.default_args } };
                    stats.branches_folded += 1;
                    changed = true;
                } else {
                    // Collapse `br_table` when every case targets the exact same `(target, args)`
                    // as `default_bb` (e.g. exposed after threading/merging identical arms).
                    var all_same = true;
                    for (0..view.case_count) |ci| {
                        const c = view.caseAt(func, @intCast(ci));
                        if (c.target != view.default_bb or !extraArgsEqual(func, c.args, view.default_args)) {
                            all_same = false;
                            break;
                        }
                    }
                    if (all_same) {
                        const mut_t = func.instPtr(term_id);
                        mut_t.op = .jmp;
                        mut_t.data = .{ .jmp = .{ .target = view.default_bb, .args = view.default_args } };
                        stats.branches_folded += 1;
                        changed = true;
                    }
                }
            },
            else => {},
        }
    }

    return changed;
}

const ThreadSpec = union(enum) {
    none,
    br_if_param: struct { param_idx: u32 },
    br_if_icmp_param: struct { param_idx: u32, cond: ICmpCond, rhs_const: u64, cmp_ty: ScalarType },
    br_table_param: struct { param_idx: u32, val_mask: u64 },
};

const BrTableParamMatch = struct {
    param_idx: u32,
    /// Bitmask applied to an incoming constant argument to reproduce the exact value
    /// dispatched by `br_table` (handles direct `br_table(param)` as well as Zig's
    /// odd-width enum canonicalization `bit_and(param, mask)` and `zext`/`trunc(param)`).
    val_mask: u64,
};

/// Matches a pure `br_table` dispatch block `bb` whose only live side effect is branching
/// on one of its own block parameters `p`, optionally through a single single-use pure
/// masking/width-conversion instruction (`bit_and(p, iconst)`, `zext(p)`, or `trunc(p)`).
///
/// Why: Zig labeled-switch state machines with odd-width enums (e.g. `Tokenizer.State`
/// backed by `u6` -> `and $0x3f`) emit `[iconst(0x3f)?, bit_and(state, 0x3f), br_table]`
/// in the dispatch header. Allowing that exact single-use mask lets `localizeBrTableEscapingParams`
/// and `threadConstantBlockParams` eliminate 100% of indirect dispatch jumps on constant
/// state transitions (`continue :state .identifier` -> tight direct inner loop).
fn matchBrTableParam(func: *const Func, bb: BlockId, total_uses: []const u32) ?BrTableParamMatch {
    const blk = func.blockConst(bb);
    const n = blk.insts.items.len;
    if (blk.params.items.len == 0 or n == 0 or n > 3) return null;
    const term_id = blk.insts.items[n - 1];
    const term = func.instConst(term_id);
    if (term.op != .br_table) return null;

    const val_id = term.data.br_table.val;
    const val_inst = func.instConst(val_id);

    if (n == 1) {
        if (val_inst.op != .block_param or val_inst.block != bb) return null;
        const info = scalarIntMask(val_inst.ty) orelse return null;
        return .{ .param_idx = val_inst.data.param_index, .val_mask = info.mask };
    }

    // `n == 2` or `n == 3`: `val_id` must be a single-use pure transform in `bb`
    // (`bit_and(param, iconst)`, `zext(param)`, or `trunc(param)`), and any third
    // instruction in `bb` may only be the single-use `iconst` feeding `bit_and`.
    if (val_inst.block != bb or total_uses[val_id.index()] != 1) return null;
    var param_id: InstId = .none;
    var const_id: InstId = .none;
    var mask: u64 = 0;

    switch (val_inst.op) {
        .bit_and => {
            const a_id = val_inst.data.bin.a;
            const b_id = val_inst.data.bin.b;
            const a_i = func.instConst(a_id);
            const b_i = func.instConst(b_id);
            const out_info = scalarIntMask(val_inst.ty) orelse return null;
            if (a_i.op == .block_param and a_i.block == bb and b_i.op == .iconst) {
                param_id = a_id;
                const_id = b_id;
                mask = b_i.data.imm64 & out_info.mask;
            } else if (b_i.op == .block_param and b_i.block == bb and a_i.op == .iconst) {
                param_id = b_id;
                const_id = a_id;
                mask = a_i.data.imm64 & out_info.mask;
            } else {
                return null;
            }
        },
        .zext => {
            const a_id = val_inst.data.un.a;
            const a_i = func.instConst(a_id);
            if (a_i.op != .block_param or a_i.block != bb) return null;
            const in_info = scalarIntMask(a_i.ty) orelse return null;
            param_id = a_id;
            mask = in_info.mask;
        },
        .trunc => {
            const a_id = val_inst.data.un.a;
            const a_i = func.instConst(a_id);
            if (a_i.op != .block_param or a_i.block != bb) return null;
            const out_info = scalarIntMask(val_inst.ty) orelse return null;
            param_id = a_id;
            mask = out_info.mask;
        },
        else => return null,
    }

    // Ensure every non-terminator instruction in `bb` is strictly `val_id` or `const_id`
    // (with `total_uses == 1`) so bypassing `bb` drops zero side effects or escaping defs.
    for (blk.insts.items[0 .. n - 1]) |iid| {
        if (iid == val_id) continue;
        if (const_id != .none and iid == const_id and total_uses[iid.index()] == 1) continue;
        return null;
    }

    return .{
        .param_idx = func.instConst(param_id).data.param_index,
        .val_mask = mask,
    };
}

fn computeUseCounts(gpa: Allocator, func: *const Func) Allocator.Error![]u32 {
    const counts = try gpa.alloc(u32, func.insts.items.len);
    @memset(counts, 0);
    for (func.blocks.items) |*blk| {
        for (blk.insts.items) |iid| {
            const inst = func.instConst(iid);
            const Counter = struct {
                c: []u32,
                fn visit(s: *@This(), ref: InstId) error{}!void {
                    s.c[ref.index()] +|= 1;
                }
            };
            var ctx: Counter = .{ .c = counts };
            func.forEachOperand(inst, &ctx, error{}, Counter.visit) catch unreachable;
        }
    }
    return counts;
}

/// Returns true iff NO block param of `bb` is used outside `bb`'s own instructions.
fn blockParamsStayLocal(func: *const Func, bb: BlockId, total_uses: []const u32) bool {
    const blk = func.blockConst(bb);
    if (blk.params.items.len == 0) return true;

    for (blk.params.items) |pid| {
        var local_uses: u32 = 0;
        for (blk.insts.items) |iid| {
            const inst = func.instConst(iid);
            const LocalCounter = struct {
                target: InstId,
                n: u32 = 0,
                fn visit(s: *@This(), ref: InstId) error{}!void {
                    if (ref == s.target) s.n += 1;
                }
            };
            var lc: LocalCounter = .{ .target = pid };
            func.forEachOperand(inst, &lc, error{}, LocalCounter.visit) catch unreachable;
            local_uses += lc.n;
        }
        if (local_uses != total_uses[pid.index()]) return false;
    }
    return true;
}

fn substituteEdgeArgs(
    gpa: Allocator,
    func: *const Func,
    src_blk: BlockId,
    incoming_args: ExtraRange,
    target_args: ExtraRange,
    out: *std.ArrayListUnmanaged(InstId),
) Allocator.Error!void {
    out.clearRetainingCapacity();
    const in_slice = func.extraInsts(incoming_args);
    const tgt_slice = func.extraInsts(target_args);
    const src_params = func.blockConst(src_blk).params.items;
    try out.ensureTotalCapacity(gpa, tgt_slice.len);

    for (tgt_slice) |arg| {
        const a_inst = func.instConst(arg);
        if (a_inst.op == .block_param and a_inst.block == src_blk) {
            const pidx = a_inst.data.param_index;
            assert(pidx < src_params.len and pidx < in_slice.len);
            out.appendAssumeCapacity(in_slice[pidx]);
        } else {
            out.appendAssumeCapacity(arg);
        }
    }
}

/// Threads incoming edges carrying a constant block argument straight through
/// pure dispatch blocks (`br_if(param)`, `br_if(icmp(param, const))`, `br_table(param)`).
fn threadConstantBlockParams(gpa: Allocator, func: *Func, stats: *Stats) Allocator.Error!bool {
    const num_blocks = func.blocks.items.len;
    const total_uses = try computeUseCounts(gpa, func);
    defer gpa.free(total_uses);

    const specs = try gpa.alloc(ThreadSpec, num_blocks);
    defer gpa.free(specs);
    @memset(specs, .none);

    const params_local = try gpa.alloc(bool, num_blocks);
    defer gpa.free(params_local);
    @memset(params_local, false);

    var any_spec = false;
    for (1..num_blocks) |bi| {
        const bb = BlockId.fromIndex(@intCast(bi));
        const blk = func.blockConst(bb);
        if (blk.params.items.len == 0 or blk.insts.items.len == 0) continue;
        const term_id = blk.insts.items[blk.insts.items.len - 1];
        const term = func.instConst(term_id);

        if (matchBrTableParam(func, bb, total_uses)) |m| {
            params_local[bi] = blockParamsStayLocal(func, bb, total_uses);
            specs[bi] = .{ .br_table_param = .{ .param_idx = m.param_idx, .val_mask = m.val_mask } };
            any_spec = true;
        } else if (blk.insts.items.len == 1) {
            params_local[bi] = blockParamsStayLocal(func, bb, total_uses);
            if (term.op == .br_if) {
                const ci = func.instConst(term.data.br_if.cond);
                if (ci.op == .block_param and ci.block == bb) {
                    specs[bi] = .{ .br_if_param = .{ .param_idx = ci.data.param_index } };
                    any_spec = true;
                }
            }
        } else if (term.op == .br_if) {
            var all_pure = true;
            for (blk.insts.items[0 .. blk.insts.items.len - 1]) |iid| {
                if (!func.instConst(iid).op.isPure()) {
                    all_pure = false;
                    break;
                }
            }
            if (!all_pure) continue;
            const cond_id = term.data.br_if.cond;
            const cond_inst = func.instConst(cond_id);
            if (cond_inst.op == .block_param and cond_inst.block == bb) {
                // Extra pure insts in `bb` -> only safe to thread to 0-succ sinks (`params_local = false`).
                params_local[bi] = false;
                specs[bi] = .{ .br_if_param = .{ .param_idx = cond_inst.data.param_index } };
                any_spec = true;
            } else if (cond_inst.op == .icmp and cond_inst.block == bb) {
                const is_strict_two = (blk.insts.items.len == 2 and total_uses[cond_id.index()] == 1);
                params_local[bi] = is_strict_two and blockParamsStayLocal(func, bb, total_uses);
                const lhs = func.instConst(cond_inst.data.icmp.a);
                const rhs = func.instConst(cond_inst.data.icmp.b);
                if (lhs.op == .block_param and lhs.block == bb and rhs.op == .iconst) {
                    specs[bi] = .{ .br_if_icmp_param = .{
                        .param_idx = lhs.data.param_index,
                        .cond = cond_inst.data.icmp.cond,
                        .rhs_const = rhs.data.imm64,
                        .cmp_ty = lhs.ty,
                    } };
                    any_spec = true;
                } else if (rhs.op == .block_param and rhs.block == bb and lhs.op == .iconst) {
                    specs[bi] = .{ .br_if_icmp_param = .{
                        .param_idx = rhs.data.param_index,
                        .cond = cond_inst.data.icmp.cond.swap(),
                        .rhs_const = lhs.data.imm64,
                        .cmp_ty = rhs.ty,
                    } };
                    any_spec = true;
                }
            }
        }
    }

    if (!any_spec) return false;

    var changed = false;
    var sub_args: std.ArrayListUnmanaged(InstId) = .empty;
    defer sub_args.deinit(gpa);

    for (0..num_blocks) |bi| {
        const blk = func.blockConst(BlockId.fromIndex(@intCast(bi)));
        if (blk.insts.items.len == 0) continue;
        const term_id = blk.insts.items[blk.insts.items.len - 1];
        const term = func.instConst(term_id);

        switch (term.op) {
            .jmp => {
                if (try tryThreadEdge(gpa, func, specs, params_local, term.data.jmp.target, term.data.jmp.args, &sub_args)) |res| {
                    const new_range = try func.addInstList(gpa, sub_args.items);
                    func.instPtr(term_id).data.jmp = .{ .target = res, .args = new_range };
                    stats.jumps_threaded += 1;
                    changed = true;
                }
            },
            .br_if => {
                const payload = term.data.br_if.payload;
                const br = func.getBrIf(payload);
                if (try tryThreadEdge(gpa, func, specs, params_local, br.then_bb, br.then_args, &sub_args)) |res| {
                    const new_range = try func.addInstList(gpa, sub_args.items);
                    func.extra.items[payload + 0] = @backingInt(res);
                    func.extra.items[payload + 1] = new_range.start;
                    func.extra.items[payload + 2] = new_range.len;
                    stats.jumps_threaded += 1;
                    changed = true;
                }
                if (try tryThreadEdge(gpa, func, specs, params_local, br.else_bb, br.else_args, &sub_args)) |res| {
                    const new_range = try func.addInstList(gpa, sub_args.items);
                    func.extra.items[payload + 3] = @backingInt(res);
                    func.extra.items[payload + 4] = new_range.start;
                    func.extra.items[payload + 5] = new_range.len;
                    stats.jumps_threaded += 1;
                    changed = true;
                }
            },
            .br_table => {
                const payload = term.data.br_table.payload;
                const view = func.getBrTable(payload);
                if (try tryThreadEdge(gpa, func, specs, params_local, view.default_bb, view.default_args, &sub_args)) |res| {
                    const new_range = try func.addInstList(gpa, sub_args.items);
                    func.extra.items[payload + 0] = @backingInt(res);
                    func.extra.items[payload + 1] = new_range.start;
                    func.extra.items[payload + 2] = new_range.len;
                    stats.jumps_threaded += 1;
                    changed = true;
                }
                for (0..view.case_count) |ci| {
                    const c = view.caseAt(func, @intCast(ci));
                    if (try tryThreadEdge(gpa, func, specs, params_local, c.target, c.args, &sub_args)) |res| {
                        const new_range = try func.addInstList(gpa, sub_args.items);
                        const off = view.cases_base + @as(u32, @intCast(ci)) * 7;
                        func.extra.items[off + 4] = @backingInt(res);
                        func.extra.items[off + 5] = new_range.start;
                        func.extra.items[off + 6] = new_range.len;
                        stats.jumps_threaded += 1;
                        changed = true;
                    }
                }
            },
            else => {},
        }
    }

    return changed;
}

/// Pushes escaping loop-carried block parameters of a pure `br_table(param)` dispatch
/// block `bb` down into the needed dominator-tree children of `bb` so that all params
/// of `bb` become strictly local to `bb`.
///
/// Why: Zig labeled-switch state machines (`state: switch (State.start)` in
/// `std.zig.Tokenizer.next`) carry loop state (`result.tag`, `result.loc.start`) as
/// block params on the dispatch block `bb` and reference them directly in arms and the
/// post-switch exit block. That made `blockParamsStayLocal(bb)` false and blocked
/// `threadConstantBlockParams` from threading `continue :state .next` directly to the
/// target arm.
///
/// How: By the dominator-tree theorem, every reachable predecessor `p` of a child `C`
/// (`idom(C) == bb`) is either `bb` itself or inside `DomSubtree(C')` for a unique
/// child `C'` of `bb`. Propagating `needs[C]` backward across predecessors, adding the
/// needed block params to each `C`, rewriting uses in `DomSubtree(C)` to `C`'s new
/// params, and forwarding args on every edge `p -> C` preserves 100% valid SSA and
/// makes every param of `bb` local so `threadConstantBlockParams` threads all constant
/// state edges immediately afterward.
fn localizeBrTableEscapingParams(gpa: Allocator, func: *Func) Allocator.Error!bool {
    const num_blocks = func.blocks.items.len;
    if (num_blocks < 3) return false;

    const total_uses = try computeUseCounts(gpa, func);
    defer gpa.free(total_uses);

    // Quick pre-scan: find candidate pure `br_table(param)` dispatch blocks whose
    // discriminant param is local (`uses == 1`) while other params escape.
    var cand_bb: BlockId = .none;
    var cand_state_idx: usize = 0;

    for (1..num_blocks) |bi| {
        const bb = BlockId.fromIndex(@intCast(bi));
        const blk = func.blockConst(bb);
        if (blk.params.items.len < 2 or blk.params.items.len > 17) continue;
        const m = matchBrTableParam(func, bb, total_uses) orelse continue;
        const sidx = m.param_idx;
        if (total_uses[blk.params.items[sidx].index()] != 1) continue;
        if (blockParamsStayLocal(func, bb, total_uses)) continue;

        const term = func.instConst(blk.terminator().?);
        // Only localize if at least one incoming edge passes an `.iconst` for `sidx`
        // that resolves to a non-self target block.
        const view = func.getBrTable(term.data.br_table.payload);
        var has_const_edge = false;
        for (0..num_blocks) |pbi| {
            const pblk = func.blockConst(BlockId.fromIndex(@intCast(pbi)));
            const ptid = pblk.terminator() orelse continue;
            const pt = func.instConst(ptid);
            const checkArgs = struct {
                fn f(fn_ptr: *const Func, er: ExtraRange, idx: usize, vmask: u64, v: ir.Func.BrTableView, self_bb: BlockId) bool {
                    const args = fn_ptr.extraInsts(er);
                    if (idx >= args.len) return false;
                    const ai = fn_ptr.instConst(args[idx]);
                    if (ai.op != .iconst) return false;
                    const cval = ai.data.imm64 & vmask;
                    var tgt = v.default_bb;
                    for (0..v.case_count) |ci| {
                        const c = v.caseAt(fn_ptr, @intCast(ci));
                        if (cval >= c.lo and cval <= c.hi) {
                            tgt = c.target;
                            break;
                        }
                    }
                    return tgt != self_bb;
                }
            }.f;
            switch (pt.op) {
                .jmp => if (pt.data.jmp.target == bb and checkArgs(func, pt.data.jmp.args, sidx, m.val_mask, view, bb)) {
                    has_const_edge = true;
                    break;
                },
                .br_if => {
                    const pbr = func.getBrIf(pt.data.br_if.payload);
                    if ((pbr.then_bb == bb and checkArgs(func, pbr.then_args, sidx, m.val_mask, view, bb)) or
                        (pbr.else_bb == bb and checkArgs(func, pbr.else_args, sidx, m.val_mask, view, bb)))
                    {
                        has_const_edge = true;
                        break;
                    }
                },
                .br_table => {
                    const pv = func.getBrTable(pt.data.br_table.payload);
                    if (pv.default_bb == bb and checkArgs(func, pv.default_args, sidx, m.val_mask, view, bb)) {
                        has_const_edge = true;
                        break;
                    }
                    for (0..pv.case_count) |ci| {
                        const c = pv.caseAt(func, @intCast(ci));
                        if (c.target == bb and checkArgs(func, c.args, sidx, m.val_mask, view, bb)) {
                            has_const_edge = true;
                            break;
                        }
                    }
                    if (has_const_edge) break;
                },
                else => {},
            }
        }
        if (has_const_edge) {
            cand_bb = bb;
            cand_state_idx = sidx;
            break;
        }
    }

    if (cand_bb == .none) return false;

    var cfg = try cfg_mod.Cfg.compute(gpa, func);
    defer cfg.deinit(gpa);
    if (cfg.rpo_index[cand_bb.index()] == cfg_mod.invalid_rpo) return false;

    const bb = cand_bb;
    const pcount = func.blockConst(bb).params.items.len;
    var orig_params: [17]InstId = @splat(.none);
    for (0..pcount) |pi| orig_params[pi] = func.blockConst(bb).params.items[pi];

    // Map each escaping param to a compact bit index 0..esc_count-1 (<= 16).
    var esc_param_idx: [16]usize = undefined;
    var esc_count: usize = 0;
    for (0..pcount) |pi| {
        if (pi == cand_state_idx) continue;
        if (total_uses[orig_params[pi].index()] == 0) continue;
        if (esc_count >= 16) return false;
        esc_param_idx[esc_count] = pi;
        esc_count += 1;
    }
    if (esc_count == 0) return false;

    const topDomChild = struct {
        fn f(c: *const Cfg, b: BlockId, root: BlockId) BlockId {
            var cur = b;
            while (cur != .none and cur != root) {
                const parent = c.idom[cur.index()];
                if (parent == root) return cur;
                cur = parent;
            }
            return .none;
        }
    }.f;

    // 1. Collect direct uses of escaping params in all blocks; bail if any unreachable block uses them.
    const needs = try gpa.alloc(u16, num_blocks);
    defer gpa.free(needs);
    @memset(needs, 0);

    var work: std.ArrayListUnmanaged(BlockId) = .empty;
    defer work.deinit(gpa);

    const UseScanner = struct {
        orig: *const [17]InstId,
        esc_idx: *const [16]usize,
        esc_n: usize,
        mask: u16 = 0,
        fn visit(self: *@This(), ref: InstId) error{}!void {
            for (0..self.esc_n) |ei| {
                if (ref == self.orig[self.esc_idx[ei]]) {
                    self.mask |= @as(u16, 1) << @intCast(ei);
                }
            }
        }
    };

    for (0..num_blocks) |ubi| {
        const ubb = BlockId.fromIndex(@intCast(ubi));
        if (ubb == bb) continue;
        const ublk = func.blockConst(ubb);
        if (ublk.insts.items.len == 0) continue;
        var sc: UseScanner = .{ .orig = &orig_params, .esc_idx = &esc_param_idx, .esc_n = esc_count };
        for (ublk.insts.items) |iid| {
            func.forEachOperand(func.instConst(iid), &sc, error{}, UseScanner.visit) catch unreachable;
        }
        if (sc.mask == 0) continue;
        if (cfg.rpo_index[ubi] == cfg_mod.invalid_rpo) return false; // Unreachable block references escaping param.
        const child = topDomChild(&cfg, ubb, bb);
        if (child == .none) return false;
        const prev = needs[child.index()];
        if ((prev | sc.mask) != prev) {
            needs[child.index()] = prev | sc.mask;
            try work.append(gpa, child);
        }
    }

    // 2. Propagate `needs` backward across predecessors of each dominator-tree child `C`.
    while (work.pop()) |child| {
        const cmask = needs[child.index()];
        for (cfg.preds(child)) |p| {
            if (p == bb) continue;
            const pchild = topDomChild(&cfg, p, bb);
            if (pchild == .none) return false;
            const prev = needs[pchild.index()];
            if ((prev | cmask) != prev) {
                needs[pchild.index()] = prev | cmask;
                try work.append(gpa, pchild);
            }
        }
    }

    // 3. Guard: no needed child `C` may have an unreachable predecessor (keeps `verify` valid),
    //    and cap total added block params to avoid blowup on pathological generated switches.
    var total_added: usize = 0;
    for (0..num_blocks) |ci| {
        if (needs[ci] != 0) total_added += @popCount(needs[ci]);
    }
    if (total_added == 0 or total_added > 512) return false;

    for (0..num_blocks) |pbi| {
        if (cfg.rpo_index[pbi] != cfg_mod.invalid_rpo) continue;
        const pblk = func.blockConst(BlockId.fromIndex(@intCast(pbi)));
        const ptid = pblk.terminator() orelse continue;
        const pt = func.instConst(ptid);
        switch (pt.op) {
            .jmp => if (needs[pt.data.jmp.target.index()] != 0) return false,
            .br_if => {
                const pbr = func.getBrIf(pt.data.br_if.payload);
                if (needs[pbr.then_bb.index()] != 0 or needs[pbr.else_bb.index()] != 0) return false;
            },
            .br_table => {
                const pv = func.getBrTable(pt.data.br_table.payload);
                if (needs[pv.default_bb.index()] != 0) return false;
                for (0..pv.case_count) |ci| {
                    if (needs[pv.caseAt(func, @intCast(ci)).target.index()] != 0) return false;
                }
            },
            else => {},
        }
    }

    // 4. Add new block params to each needed child `C` in ascending escaping-param order.
    const child_params = try gpa.alloc([16]InstId, num_blocks);
    defer gpa.free(child_params);
    for (child_params) |*cp| cp.* = @splat(.none);

    for (0..num_blocks) |ci| {
        const mask = needs[ci];
        if (mask == 0) continue;
        const cbb = BlockId.fromIndex(@intCast(ci));
        for (0..esc_count) |ei| {
            if ((mask & (@as(u16, 1) << @intCast(ei))) != 0) {
                const pty = func.instConst(orig_params[esc_param_idx[ei]]).ty;
                child_params[ci][ei] = try func.addBlockParam(gpa, cbb, pty);
            }
        }
    }

    // 5. Rewrite all uses of `orig_params` inside each `DomSubtree(C)` to `child_params[C]`.
    const rep = try gpa.alloc(InstId, func.insts.items.len);
    defer gpa.free(rep);
    @memset(rep, .none);

    for (cfg.rpo) |ubb| {
        if (ubb == bb) continue;
        const child = topDomChild(&cfg, ubb, bb);
        if (child == .none) continue;
        const mask = needs[child.index()];
        if (mask == 0) continue;
        for (0..esc_count) |ei| {
            if ((mask & (@as(u16, 1) << @intCast(ei))) != 0) {
                rep[orig_params[esc_param_idx[ei]].index()] = child_params[child.index()][ei];
            }
        }
        for (func.blockConst(ubb).insts.items) |iid| {
            rewriteOperands(func, iid, rep);
        }
        for (0..esc_count) |ei| {
            if ((mask & (@as(u16, 1) << @intCast(ei))) != 0) {
                rep[orig_params[esc_param_idx[ei]].index()] = .none;
            }
        }
    }

    // 6. Append forwarded arguments to every reachable edge `p -> C` where `needs[C] != 0`.
    var tmp_args: std.ArrayListUnmanaged(InstId) = .empty;
    defer tmp_args.deinit(gpa);

    const buildForwarded = struct {
        fn f(
            g: Allocator,
            fn_ptr: *Func,
            p: BlockId,
            dst: BlockId,
            existing: ExtraRange,
            root: BlockId,
            c: *const Cfg,
            needs_arr: []const u16,
            cp_arr: []const [16]InstId,
            orig: *const [17]InstId,
            esc_idx: *const [16]usize,
            esc_n: usize,
            buf: *std.ArrayListUnmanaged(InstId),
        ) Allocator.Error!?ExtraRange {
            const dmask = needs_arr[dst.index()];
            if (dmask == 0) return null;
            buf.clearRetainingCapacity();
            try buf.appendSlice(g, fn_ptr.extraInsts(existing));
            const pchild = if (p == root) BlockId.none else topDomChild(c, p, root);
            for (0..esc_n) |ei| {
                if ((dmask & (@as(u16, 1) << @intCast(ei))) != 0) {
                    const arg = if (p == root) orig[esc_idx[ei]] else cp_arr[pchild.index()][ei];
                    assert(arg != .none);
                    try buf.append(g, arg);
                }
            }
            return try fn_ptr.addInstList(g, buf.items);
        }
    }.f;

    for (cfg.rpo) |p| {
        const pblk = func.blockConst(p);
        const ptid = pblk.terminator() orelse continue;
        const pt = func.instConst(ptid);
        switch (pt.op) {
            .jmp => {
                if (try buildForwarded(gpa, func, p, pt.data.jmp.target, pt.data.jmp.args, bb, &cfg, needs, child_params, &orig_params, &esc_param_idx, esc_count, &tmp_args)) |nr| {
                    func.instPtr(ptid).data.jmp.args = nr;
                }
            },
            .br_if => {
                const pl = pt.data.br_if.payload;
                const pbr0 = func.getBrIf(pl);
                if (try buildForwarded(gpa, func, p, pbr0.then_bb, pbr0.then_args, bb, &cfg, needs, child_params, &orig_params, &esc_param_idx, esc_count, &tmp_args)) |nr| {
                    func.extra.items[pl + 1] = nr.start;
                    func.extra.items[pl + 2] = nr.len;
                }
                const pbr1 = func.getBrIf(pl);
                if (try buildForwarded(gpa, func, p, pbr1.else_bb, pbr1.else_args, bb, &cfg, needs, child_params, &orig_params, &esc_param_idx, esc_count, &tmp_args)) |nr| {
                    func.extra.items[pl + 4] = nr.start;
                    func.extra.items[pl + 5] = nr.len;
                }
            },
            .br_table => {
                const pl = pt.data.br_table.payload;
                const pv0 = func.getBrTable(pl);
                if (try buildForwarded(gpa, func, p, pv0.default_bb, pv0.default_args, bb, &cfg, needs, child_params, &orig_params, &esc_param_idx, esc_count, &tmp_args)) |nr| {
                    func.extra.items[pl + 1] = nr.start;
                    func.extra.items[pl + 2] = nr.len;
                }
                for (0..pv0.case_count) |ci| {
                    const pv = func.getBrTable(pl);
                    const c = pv.caseAt(func, @intCast(ci));
                    if (try buildForwarded(gpa, func, p, c.target, c.args, bb, &cfg, needs, child_params, &orig_params, &esc_param_idx, esc_count, &tmp_args)) |nr| {
                        const off = pv.cases_base + @as(u32, @intCast(ci)) * 7;
                        func.extra.items[off + 5] = nr.start;
                        func.extra.items[off + 6] = nr.len;
                    }
                }
            },
            else => {},
        }
    }

    return true;
}

/// Fuses short-circuiting disjoint bitfield branch pairs (`if (c1 and c2) T else F`)
/// where `c1` and `c2` test disjoint bitfields of the same integer `x` (such as
/// `std.hash_map.Metadata.isUsed() and metadata.fingerprint == fp`):
///   `bb1: br_if c1, bb2(), F(args_f)`
///   `bb2: (<= 3 pure insts); br_if c2, T(args_t), F(args_f)`
/// into a single branch `bb1: (bb2 pure insts); bit_and(c1, c2); br_if, T(args_t), F(args_f)`.
/// `gvn` immediately folds `bit_and(c1, c2)` into a single compare `x == (fp | 0x80)` and
/// `licm` hoists `fp | 0x80` out of the hash-table probe loop!
fn fuseDisjointBitfieldBranches(gpa: Allocator, func: *Func, stats: *Stats) Allocator.Error!bool {
    const num_blocks = func.blocks.items.len;
    if (num_blocks < 3) return false;

    const pred_count = try gpa.alloc(u32, num_blocks);
    defer gpa.free(pred_count);
    @memset(pred_count, 0);

    for (0..num_blocks) |bi| {
        const blk = func.blockConst(BlockId.fromIndex(@intCast(bi)));
        const tid = blk.terminator() orelse continue;
        const term = func.instConst(tid);
        switch (term.op) {
            .jmp => pred_count[term.data.jmp.target.index()] +|= 1,
            .br_if => {
                const br = func.getBrIf(term.data.br_if.payload);
                pred_count[br.then_bb.index()] +|= 1;
                pred_count[br.else_bb.index()] +|= 1;
            },
            .br_table => {
                const view = func.getBrTable(term.data.br_table.payload);
                pred_count[view.default_bb.index()] +|= 1;
                for (0..view.case_count) |ci| {
                    pred_count[view.caseAt(func, @intCast(ci)).target.index()] +|= 1;
                }
            },
            else => {},
        }
    }

    var changed = false;
    for (0..num_blocks) |bi| {
        const bb1 = BlockId.fromIndex(@intCast(bi));
        const blk1 = func.blockConst(bb1);
        const tid1 = blk1.terminator() orelse continue;
        const term1 = func.instConst(tid1);
        if (term1.op != .br_if) continue;

        const pl1 = term1.data.br_if.payload;
        const br1 = func.getBrIf(pl1);
        const c1 = term1.data.br_if.cond;
        const bf1_raw = gvn.matchBitfieldEq(func, c1, func.target) orelse continue;

        const sides = [2]struct { bb2: BlockId, bb2_args: ExtraRange, fail_bb: BlockId, fail_args: ExtraRange, neg1: bool }{
            .{ .bb2 = br1.then_bb, .bb2_args = br1.then_args, .fail_bb = br1.else_bb, .fail_args = br1.else_args, .neg1 = false },
            .{ .bb2 = br1.else_bb, .bb2_args = br1.else_args, .fail_bb = br1.then_bb, .fail_args = br1.then_args, .neg1 = true },
        };

        for (sides) |side| {
            if (side.bb2 == bb1 or side.bb2 == side.fail_bb or side.bb2.index() == 0) continue;
            if (side.bb2_args.len != 0) continue;
            if (pred_count[side.bb2.index()] != 1) continue;
            // For negated c1, only invert single-bit constant tests so the conjunction remains a BitfieldEq.
            if (side.neg1 and (bf1_raw.val != .none or !std.math.isPowerOfTwo(bf1_raw.mask))) continue;

            const blk2 = func.blockConst(side.bb2);
            if (blk2.params.items.len != 0) continue;
            if (blk2.insts.items.len == 0 or blk2.insts.items.len > 4) continue;
            const tid2 = blk2.insts.items[blk2.insts.items.len - 1];
            const term2 = func.instConst(tid2);
            if (term2.op != .br_if) continue;

            var all_pure = true;
            for (blk2.insts.items[0 .. blk2.insts.items.len - 1]) |iid| {
                if (!func.instConst(iid).op.isPure()) {
                    all_pure = false;
                    break;
                }
            }
            if (!all_pure) continue;

            const br2 = func.getBrIf(term2.data.br_if.payload);
            const c2 = term2.data.br_if.cond;
            const bf2_raw = gvn.matchBitfieldEq(func, c2, func.target) orelse continue;
            if (bf1_raw.base != bf2_raw.base or bf1_raw.ty != bf2_raw.ty) continue;
            if ((bf1_raw.mask & bf2_raw.mask) != 0) continue;

            const fail_args_slice = func.extraInsts(side.fail_args);
            const match_else = br2.else_bb == side.fail_bb and std.mem.eql(InstId, func.extraInsts(br2.else_args), fail_args_slice);
            const match_then = br2.then_bb == side.fail_bb and std.mem.eql(InstId, func.extraInsts(br2.then_args), fail_args_slice);
            if (!match_else and !match_then) continue;

            const neg2 = !match_else;
            if (neg2 and (bf2_raw.val != .none or !std.math.isPowerOfTwo(bf2_raw.mask))) continue;

            const succ_bb = if (neg2) br2.else_bb else br2.then_bb;
            const succ_args = if (neg2) br2.else_args else br2.then_args;
            const fail_bb = side.fail_bb;
            const fail_args = side.fail_args;

            // Hoist `bb2`'s pure instructions into `bb1` before `term1`, combine `c1 & c2`,
            // and rewrite `term1` to branch directly to `succ_bb` / `fail_bb`.
            _ = func.blockPtr(bb1).insts.pop(); // remove `tid1` temporarily
            const n_hoist = func.blockConst(side.bb2).insts.items.len - 1;
            for (0..n_hoist) |hi| {
                const hi_id = func.blockConst(side.bb2).insts.items[hi];
                func.instPtr(hi_id).block = bb1;
                try func.blockPtr(bb1).insts.append(gpa, hi_id);
            }
            const c1_eff = if (side.neg1)
                try func.appendInst(gpa, bb1, .bit_not, .i1, .{ .un = .{ .a = c1 } })
            else
                c1;
            const c2_eff = if (neg2)
                try func.appendInst(gpa, bb1, .bit_not, .i1, .{ .un = .{ .a = c2 } })
            else
                c2;
            const fused_cond = try func.appendInst(gpa, bb1, .bit_and, .i1, .{ .bin = .{ .a = c1_eff, .b = c2_eff } });

            func.instPtr(tid1).data.br_if.cond = fused_cond;
            func.extra.items[pl1 + 0] = @backingInt(succ_bb);
            func.extra.items[pl1 + 1] = succ_args.start;
            func.extra.items[pl1 + 2] = succ_args.len;
            func.extra.items[pl1 + 3] = @backingInt(fail_bb);
            func.extra.items[pl1 + 4] = fail_args.start;
            func.extra.items[pl1 + 5] = fail_args.len;
            try func.blockPtr(bb1).insts.append(gpa, tid1);

            func.instPtr(tid2).block = .none;
            func.blockPtr(side.bb2).insts.clearRetainingCapacity();
            pred_count[side.bb2.index()] = 0;

            stats.branches_folded += 1;
            changed = true;
            break;
        }
    }
    return changed;
}

fn invertICmpCond(cond: ICmpCond) ICmpCond {
    return switch (cond) {
        .eq => .ne,
        .ne => .eq,
        .ult => .uge,
        .uge => .ult,
        .ule => .ugt,
        .ugt => .ule,
        .slt => .sge,
        .sge => .slt,
        .sle => .sgt,
        .sgt => .sle,
    };
}

fn swapICmpCond(cond: ICmpCond) ICmpCond {
    return switch (cond) {
        .eq => .eq,
        .ne => .ne,
        .ult => .ugt,
        .ugt => .ult,
        .ule => .uge,
        .uge => .ule,
        .slt => .sgt,
        .sgt => .slt,
        .sle => .sge,
        .sge => .sle,
    };
}

fn scalarIntMask(ty: ScalarType) ?struct { bits: u16, mask: u64 } {
    const bits: u16 = switch (ty) {
        .i8 => 8,
        .i16 => 16,
        .i32 => 32,
        .i64 => 64,
        else => return null,
    };
    const mask: u64 = if (bits == 64) std.math.maxInt(u64) else (@as(u64, 1) << @intCast(bits)) - 1;
    return .{ .bits = bits, .mask = mask };
}

const BoundCheck = struct {
    base: InstId,
    ty: ScalarType,
    is_signed: bool,
    is_lower: bool,
    bound_u: u64,
    bound_s: i64,
};

/// Matches a one-sided integer comparison against a constant (`x >= k`, `x <= k`,
/// `x > k`, `x < k`, signed or unsigned, either operand order, optionally negated)
/// and normalizes strict inequalities to inclusive bounds.
fn matchBoundCheck(func: *const Func, cond_id_in: InstId, negated_in: bool) ?BoundCheck {
    var cond_id = cond_id_in;
    var negated = negated_in;
    while (func.instConst(cond_id).op == .bit_not and func.instConst(cond_id).ty == .i1) {
        cond_id = func.instConst(cond_id).data.un.a;
        negated = !negated;
    }
    const inst = func.instConst(cond_id);
    if (inst.op != .icmp) return null;
    const a_inst = func.instConst(inst.data.icmp.a);
    const b_inst = func.instConst(inst.data.icmp.b);
    var base: InstId = undefined;
    var raw_k: u64 = undefined;
    var cond = inst.data.icmp.cond;
    if (b_inst.op == .iconst and a_inst.op != .iconst) {
        base = inst.data.icmp.a;
        raw_k = b_inst.data.imm64;
    } else if (a_inst.op == .iconst and b_inst.op != .iconst) {
        base = inst.data.icmp.b;
        raw_k = a_inst.data.imm64;
        cond = swapICmpCond(cond);
    } else {
        return null;
    }
    const ty = func.instConst(base).ty;
    const info = scalarIntMask(ty) orelse return null;
    const k_u = raw_k & info.mask;
    if (negated) cond = invertICmpCond(cond);

    const s_min: i64 = if (info.bits == 64) std.math.minInt(i64) else -(@as(i64, 1) << @intCast(info.bits - 1));
    const s_max: i64 = @intCast((@as(u64, 1) << @intCast(info.bits - 1)) - 1);
    const k_s = signExtendToI64(k_u, info.bits);

    return switch (cond) {
        .uge => .{ .base = base, .ty = ty, .is_signed = false, .is_lower = true, .bound_u = k_u, .bound_s = 0 },
        .ugt => if (k_u < info.mask)
            .{ .base = base, .ty = ty, .is_signed = false, .is_lower = true, .bound_u = k_u + 1, .bound_s = 0 }
        else
            null,
        .ule => .{ .base = base, .ty = ty, .is_signed = false, .is_lower = false, .bound_u = k_u, .bound_s = 0 },
        .ult => if (k_u > 0)
            .{ .base = base, .ty = ty, .is_signed = false, .is_lower = false, .bound_u = k_u - 1, .bound_s = 0 }
        else
            null,
        .sge => .{ .base = base, .ty = ty, .is_signed = true, .is_lower = true, .bound_u = 0, .bound_s = k_s },
        .sgt => if (k_s < s_max)
            .{ .base = base, .ty = ty, .is_signed = true, .is_lower = true, .bound_u = 0, .bound_s = k_s + 1 }
        else
            null,
        .sle => .{ .base = base, .ty = ty, .is_signed = true, .is_lower = false, .bound_u = 0, .bound_s = k_s },
        .slt => if (k_s > s_min)
            .{ .base = base, .ty = ty, .is_signed = true, .is_lower = false, .bound_u = 0, .bound_s = k_s - 1 }
        else
            null,
        .eq, .ne => null,
    };
}

/// Combines a lower bound and an upper bound on the same integer into a single unsigned
/// wrapped range check `(x - lo_u) <=u span_u`. Returns `null` if the bounds are incompatible,
/// degenerate (`lo > hi`), or cover the entire domain (`span_u == full_mask`).
fn combineRangeBounds(b1: BoundCheck, b2: BoundCheck) ?struct { lo_u: u64, span_u: u64 } {
    if (b1.base != b2.base or b1.ty != b2.ty or b1.is_signed != b2.is_signed) return null;
    if (b1.is_lower == b2.is_lower) return null;
    const info = scalarIntMask(b1.ty) orelse return null;
    const lo = if (b1.is_lower) b1 else b2;
    const hi = if (b1.is_lower) b2 else b1;

    if (!b1.is_signed) {
        if (lo.bound_u > hi.bound_u) return null;
        const span_u = hi.bound_u - lo.bound_u;
        if (span_u == info.mask) return null;
        return .{ .lo_u = lo.bound_u, .span_u = span_u };
    } else {
        if (lo.bound_s > hi.bound_s) return null;
        const lo_u = @as(u64, @bitCast(lo.bound_s)) & info.mask;
        const hi_u = @as(u64, @bitCast(hi.bound_s)) & info.mask;
        const span_u = (hi_u -% lo_u) & info.mask;
        if (span_u == info.mask) return null;
        return .{ .lo_u = lo_u, .span_u = span_u };
    }
}

/// Appends `(base - lo_u) <=u span_u` (or `base <=u span_u` when `lo_u == 0`, or `>u` when
/// `inverted`) to the end of `bb` and returns the `.i1` result.
fn appendRangeCheck(
    gpa: Allocator,
    func: *Func,
    bb: BlockId,
    base: InstId,
    ty: ScalarType,
    lo_u: u64,
    span_u: u64,
    inverted: bool,
) Allocator.Error!InstId {
    const lhs = if (lo_u == 0) base else blk: {
        const c_lo = try func.addIconst(gpa, bb, ty, lo_u);
        break :blk try func.appendInst(gpa, bb, .sub, ty, .{ .bin = .{ .a = base, .b = c_lo } });
    };
    const c_span = try func.addIconst(gpa, bb, ty, span_u);
    const cond: ICmpCond = if (inverted) .ugt else .ule;
    return try func.appendInst(gpa, bb, .icmp, .i1, .{ .icmp = .{ .cond = cond, .a = lhs, .b = c_span } });
}

const ConstRange = struct {
    base: InstId,
    ty: ScalarType,
    lo: u64,
    hi: u64,
};

/// Matches a constant equality or non-wrapping unsigned range test on an integer `x`:
/// `x == k`, `x <=u hi`, `x <u hi`, `x >=u lo` / `x >u lo` (when upper span `< 128`),
/// `(x - lo) <=u span`, or `(x - lo) <u span`. Also peels a single lossless widening
/// `zext(x)` when `[lo, hi]` fits inside `x`'s unsigned domain so mixed `u8`/`zext(u8)`
/// checks share the same base value. Rejects wrap-around ranges (`lo + span > full_mask`)
/// so the matched interval `[lo, hi]` is exact after zero-extending `x` to `.i64`.
fn matchConstRange(func: *const Func, cond_id_in: InstId, negated_in: bool) ?ConstRange {
    var cond_id = cond_id_in;
    var negated = negated_in;
    while (func.instConst(cond_id).op == .bit_not and func.instConst(cond_id).ty == .i1) {
        cond_id = func.instConst(cond_id).data.un.a;
        negated = !negated;
    }
    const inst = func.instConst(cond_id);
    if (inst.op != .icmp) return null;
    const a_inst = func.instConst(inst.data.icmp.a);
    const b_inst = func.instConst(inst.data.icmp.b);
    var lhs: InstId = undefined;
    var raw_k: u64 = undefined;
    var cond = inst.data.icmp.cond;
    if (b_inst.op == .iconst and a_inst.op != .iconst) {
        lhs = inst.data.icmp.a;
        raw_k = b_inst.data.imm64;
    } else if (a_inst.op == .iconst and b_inst.op != .iconst) {
        lhs = inst.data.icmp.b;
        raw_k = a_inst.data.imm64;
        cond = swapICmpCond(cond);
    } else {
        return null;
    }
    const ty = func.instConst(lhs).ty;
    const info = scalarIntMask(ty) orelse return null;
    const k = raw_k & info.mask;
    if (negated) cond = invertICmpCond(cond);

    const raw_range: ConstRange = switch (cond) {
        .eq => .{ .base = lhs, .ty = ty, .lo = k, .hi = k },
        .ule, .ult => blk_u: {
            const span: u64 = if (cond == .ule) k else if (k > 0) k - 1 else return null;
            const lhs_inst = func.instConst(lhs);
            if (lhs_inst.op == .sub and lhs_inst.ty == ty) {
                const sub_rhs = func.instConst(lhs_inst.data.bin.b);
                if (sub_rhs.op == .iconst) {
                    const lo = sub_rhs.data.imm64 & info.mask;
                    const hi = std.math.add(u64, lo, span) catch return null;
                    if (hi <= info.mask) {
                        break :blk_u .{ .base = lhs_inst.data.bin.a, .ty = ty, .lo = lo, .hi = hi };
                    }
                    return null;
                }
            }
            if (span <= info.mask) {
                break :blk_u .{ .base = lhs, .ty = ty, .lo = 0, .hi = span };
            }
            return null;
        },
        .uge, .ugt => blk_g: {
            const lo: u64 = if (cond == .uge) k else if (k < info.mask) k + 1 else return null;
            // Only match narrow upper-domain intervals (`[lo, info.mask]` with span < 128,
            // e.g. `c >= 0x7f` on `u8`) to avoid synthesizing huge non-bitmaskable spans.
            if (info.mask - lo < 128) {
                break :blk_g .{ .base = lhs, .ty = ty, .lo = lo, .hi = info.mask };
            }
            return null;
        },
        else => return null,
    };

    // Peel lossless widening `zext(narrow)` when `[lo, hi]` lies wholly inside `narrow`'s range.
    const base_inst = func.instConst(raw_range.base);
    if (base_inst.op == .zext) {
        const inner_id = base_inst.data.un.a;
        const inner_ty = func.instConst(inner_id).ty;
        if (scalarIntMask(inner_ty)) |inner_info| {
            if (raw_range.hi <= inner_info.mask) {
                return .{ .base = inner_id, .ty = inner_ty, .lo = raw_range.lo, .hi = raw_range.hi };
            }
        }
    }
    return raw_range;
}

/// Strategy for lowering a set of constant integer intervals `[lo, hi]` on the same SSA value
/// into a branchless membership predicate without `.rodata` tables or memory loads.
const BitmaskPlan = union(enum) {
    /// All values in `[min_c, max_c]` are contiguous 1s: lowers to `(x - min_c) <=u (max_c - min_c)`.
    contiguous: struct { min_c: u64, max_c: u64 },
    /// Span `max_c - min_c < 64`: lowers to a single 64-bit bitmask test.
    single64: struct { min_c: u64, max_c: u64, mask: u64 },
    /// All values `< 128` spanning both `[0..63]` and `[64..127]` (ASCII char classes such as
    /// HTTP/1.1 `isTchar` `0x21..0x7e` and control-char sets `1..9, 0xb..0xc, 0xe..0x1f, 0x7f`):
    /// lowers to two register-held 64-bit masks selected via `select(x < 64, lo_mask, hi_mask)`.
    split128: struct { max_c: u64, lo_mask: u64, hi_mask: u64 },
};

/// Pure classifier inspecting `ranges` without mutating the IR.
/// Returns `null` if the set has too few ranges for its span or exceeds both the 64-bit
/// sliding-window bound (`max_c - min_c < 64`) and the 128-bit ASCII bound (`max_c < 128`).
fn planRangesBitmask(ranges: []const ConstRange, min_for_64: usize, min_for_128: usize) ?BitmaskPlan {
    if (ranges.len == 0) return null;
    var min_c: u64 = std.math.maxInt(u64);
    var max_c: u64 = 0;
    for (ranges) |rg| {
        if (rg.lo > rg.hi) return null;
        if (rg.lo < min_c) min_c = rg.lo;
        if (rg.hi > max_c) max_c = rg.hi;
    }
    if (max_c < min_c) return null;

    const span = max_c - min_c;
    if (span < 64) {
        if (ranges.len < min_for_64) return null;
        var mask: u64 = 0;
        for (ranges) |rg| {
            const lo_bit: u6 = @intCast(rg.lo - min_c);
            const width: u7 = @intCast(rg.hi - rg.lo + 1);
            const seg_mask: u64 = if (width == 64)
                std.math.maxInt(u64)
            else
                ((@as(u64, 1) << @intCast(width)) - 1) << lo_bit;
            mask |= seg_mask;
        }
        if (mask == 0) return null;
        const all_ones: u64 = if (span == 63) std.math.maxInt(u64) else (@as(u64, 1) << @intCast(span + 1)) - 1;
        if ((mask & all_ones) == all_ones) {
            return .{ .contiguous = .{ .min_c = min_c, .max_c = max_c } };
        }
        return .{ .single64 = .{ .min_c = min_c, .max_c = max_c, .mask = mask } };
    }

    if (max_c < 128 and ranges.len >= min_for_128) {
        var lo_mask: u64 = 0;
        var hi_mask: u64 = 0;
        for (ranges) |rg| {
            if (rg.lo < 64) {
                const seg_hi = @min(rg.hi, 63);
                const lo_bit: u6 = @intCast(rg.lo);
                const width: u7 = @intCast(seg_hi - rg.lo + 1);
                const seg_mask: u64 = if (width == 64)
                    std.math.maxInt(u64)
                else
                    ((@as(u64, 1) << @intCast(width)) - 1) << lo_bit;
                lo_mask |= seg_mask;
            }
            if (rg.hi >= 64) {
                const seg_lo = @max(rg.lo, 64);
                const lo_bit: u6 = @intCast(seg_lo - 64);
                const width: u7 = @intCast(rg.hi - seg_lo + 1);
                const seg_mask: u64 = if (width == 64)
                    std.math.maxInt(u64)
                else
                    ((@as(u64, 1) << @intCast(width)) - 1) << lo_bit;
                hi_mask |= seg_mask;
            }
        }
        if (lo_mask == 0 and hi_mask == 0) return null;
        // Check if the merged union covers `[min_c, max_c]` contiguously (single range check!).
        const total_pop: u64 = @as(u64, @popCount(lo_mask)) + @as(u64, @popCount(hi_mask));
        if (total_pop == span + 1) {
            return .{ .contiguous = .{ .min_c = min_c, .max_c = max_c } };
        }
        return .{ .split128 = .{ .max_c = max_c, .lo_mask = lo_mask, .hi_mask = hi_mask } };
    }

    return null;
}

/// Emits IR for a validated `BitmaskPlan` appended to the end of `bb`, returning the `.i1` predicate.
fn emitBitmaskPlan(
    gpa: Allocator,
    func: *Func,
    bb: BlockId,
    base: InstId,
    ty: ScalarType,
    plan: BitmaskPlan,
) Allocator.Error!InstId {
    return switch (plan) {
        .contiguous => |c| try appendRangeCheck(gpa, func, bb, base, ty, c.min_c, c.max_c - c.min_c, false),
        .single64 => |s| try appendBitmaskTest(gpa, func, bb, base, ty, s.min_c, s.max_c, s.mask),
        .split128 => |s| try appendSplit128BitmaskTest(gpa, func, bb, base, ty, s.max_c, s.lo_mask, s.hi_mask),
    };
}

/// Appends a branchless 128-bit split-bitmask membership test for `base` over `[0, max_c]`
/// (`max_c < 128`, spanning both `0..63` and `64..127` — e.g., ASCII character classes like
/// HTTP/1.1 `isTchar` `0x21..0x7e` and control-char classes `1..9, 0xb..0xc, 0xe..0x1f, 0x7f`):
///   `x64      = zext64(base)`
///   `in_range = x64 <=u max_c`
///   `is_lo    = x64 <u 64`
///   `sel_mask = select(is_lo, lo_mask, hi_mask)`
///   `bit_set  = ((sel_mask >> (x64 & 63)) & 1) != 0`
///   `res      = in_range & bit_set`
/// Zero `.rodata` tables and zero memory loads; on x86_64 `isel` fuses `br_if(res)` into
/// `cmp $64; cmovb; cmp $max_c; ja miss; bt sel_mask, x64; jc hit` (and strips `& 63` on `shrx`).
fn appendSplit128BitmaskTest(
    gpa: Allocator,
    func: *Func,
    bb: BlockId,
    base: InstId,
    ty: ScalarType,
    max_c: u64,
    lo_mask: u64,
    hi_mask: u64,
) Allocator.Error!InstId {
    const x64 = if (ty == .i64)
        base
    else
        try func.appendInst(gpa, bb, .zext, .i64, .{ .un = .{ .a = base } });
    const c_max = try func.addIconst(gpa, bb, .i64, max_c);
    const in_range = try func.appendInst(gpa, bb, .icmp, .i1, .{ .icmp = .{ .cond = .ule, .a = x64, .b = c_max } });
    const c_64 = try func.addIconst(gpa, bb, .i64, 64);
    const is_lo = try func.appendInst(gpa, bb, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = x64, .b = c_64 } });
    const c_lo = try func.addIconst(gpa, bb, .i64, lo_mask);
    const c_hi = try func.addIconst(gpa, bb, .i64, hi_mask);
    const sel_mask = try func.appendInst(gpa, bb, .select, .i64, .{ .select = .{ .cond = is_lo, .t = c_lo, .f = c_hi } });
    const c_63 = try func.addIconst(gpa, bb, .i64, 63);
    const bit_idx = try func.appendInst(gpa, bb, .bit_and, .i64, .{ .bin = .{ .a = x64, .b = c_63 } });
    const shifted = try func.appendInst(gpa, bb, .shr_u, .i64, .{ .bin = .{ .a = sel_mask, .b = bit_idx } });
    const c_one = try func.addIconst(gpa, bb, .i64, 1);
    const bit_val = try func.appendInst(gpa, bb, .bit_and, .i64, .{ .bin = .{ .a = shifted, .b = c_one } });
    const c_zero = try func.addIconst(gpa, bb, .i64, 0);
    const bit_set = try func.appendInst(gpa, bb, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = bit_val, .b = c_zero } });
    return try func.appendInst(gpa, bb, .bit_and, .i1, .{ .bin = .{ .a = in_range, .b = bit_set } });
}

/// Appends a branchless 64-bit bitmask membership test for `base` in `mask` over `[min_c, max_c]`
/// (`max_c - min_c < 64`):
///   `d = zext64(base) - min_c`
///   `in_range = d <=u (max_c - min_c)`
///   `bit = ((mask >> (d & 63)) & 1) != 0`
///   `res = in_range & bit`
/// Masking the shift count with `63` keeps `shr_u` strictly in-bounds even when `d >= 64`.
fn appendBitmaskTest(
    gpa: Allocator,
    func: *Func,
    bb: BlockId,
    base: InstId,
    ty: ScalarType,
    min_c: u64,
    max_c: u64,
    mask: u64,
) Allocator.Error!InstId {
    const span = max_c - min_c;
    const x64 = if (ty == .i64)
        base
    else
        try func.appendInst(gpa, bb, .zext, .i64, .{ .un = .{ .a = base } });
    const d = if (min_c == 0) x64 else blk: {
        const c_min = try func.addIconst(gpa, bb, .i64, min_c);
        break :blk try func.appendInst(gpa, bb, .sub, .i64, .{ .bin = .{ .a = x64, .b = c_min } });
    };
    const c_span = try func.addIconst(gpa, bb, .i64, span);
    const in_range = try func.appendInst(gpa, bb, .icmp, .i1, .{ .icmp = .{ .cond = .ule, .a = d, .b = c_span } });
    const all_ones: u64 = if (span == 63) std.math.maxInt(u64) else (@as(u64, 1) << @intCast(span + 1)) - 1;
    if ((mask & all_ones) == all_ones) return in_range;

    const c_63 = try func.addIconst(gpa, bb, .i64, 63);
    const d_safe = try func.appendInst(gpa, bb, .bit_and, .i64, .{ .bin = .{ .a = d, .b = c_63 } });
    const c_mask = try func.addIconst(gpa, bb, .i64, mask);
    const shifted = try func.appendInst(gpa, bb, .shr_u, .i64, .{ .bin = .{ .a = c_mask, .b = d_safe } });
    const c_one = try func.addIconst(gpa, bb, .i64, 1);
    const bit_val = try func.appendInst(gpa, bb, .bit_and, .i64, .{ .bin = .{ .a = shifted, .b = c_one } });
    const c_zero = try func.addIconst(gpa, bb, .i64, 0);
    const bit_set = try func.appendInst(gpa, bb, .icmp, .i1, .{ .icmp = .{ .cond = .ne, .a = bit_val, .b = c_zero } });
    return try func.appendInst(gpa, bb, .bit_and, .i1, .{ .bin = .{ .a = in_range, .b = bit_set } });
}

/// Returns true iff every non-terminator instruction in `bb` is pure and is used ONLY
/// by non-terminator instructions in `bb` or by `bb`'s terminating `br_if.cond`
/// (excluding terminator edge arguments `then_args`/`else_args`, which survive when
/// `bb` is detached and folded into its predecessor).
fn blockInstsArePureAndLocal(func: *const Func, bb: BlockId, total_uses: []const u32) bool {
    const blk = func.blockConst(bb);
    if (blk.insts.items.len == 0) return false;
    const n_non_term = blk.insts.items.len - 1;
    const term = func.instConst(blk.insts.items[n_non_term]);
    const LocalCounter = struct {
        target: InstId,
        count: u32 = 0,
        fn visit(s: *@This(), ref: InstId) error{}!void {
            if (ref == s.target) s.count +|= 1;
        }
    };
    for (blk.insts.items[0..n_non_term]) |iid| {
        if (!func.instConst(iid).op.isPure()) return false;
        var ctx: LocalCounter = .{ .target = iid };
        for (blk.insts.items[0..n_non_term]) |other_id| {
            func.forEachOperand(func.instConst(other_id), &ctx, error{}, LocalCounter.visit) catch unreachable;
        }
        if (term.op == .br_if and term.data.br_if.cond == iid) {
            ctx.count +|= 1;
        }
        if (total_uses[iid.index()] != ctx.count) return false;
    }
    return true;
}

/// Folds short-circuiting range-check branch pairs:
///   `bb1: br_if (x >= lo), bb2, F(args_f)`
///   `bb2: br_if (x <= hi), T(args_t), F(args_f)`
/// (in any branch polarity, signed or unsigned) into a single branch:
///   `bb1: br_if ((x - lo) <=u (hi - lo)), T(args_t), F(args_f)`.
/// Eliminates the second compare+branch on character-class checks like `'a' <= c && c <= 'z'`.
fn foldRangeCheckBranches(gpa: Allocator, func: *Func, stats: *Stats) Allocator.Error!bool {
    const num_blocks = func.blocks.items.len;
    if (num_blocks < 3) return false;

    const pred_count = try gpa.alloc(u32, num_blocks);
    defer gpa.free(pred_count);
    @memset(pred_count, 0);
    for (0..num_blocks) |bi| {
        const blk = func.blockConst(BlockId.fromIndex(@intCast(bi)));
        const tid = blk.terminator() orelse continue;
        const term = func.instConst(tid);
        switch (term.op) {
            .jmp => pred_count[term.data.jmp.target.index()] +|= 1,
            .br_if => {
                const br = func.getBrIf(term.data.br_if.payload);
                pred_count[br.then_bb.index()] +|= 1;
                pred_count[br.else_bb.index()] +|= 1;
            },
            .br_table => {
                const view = func.getBrTable(term.data.br_table.payload);
                pred_count[view.default_bb.index()] +|= 1;
                for (0..view.case_count) |ci| {
                    pred_count[view.caseAt(func, @intCast(ci)).target.index()] +|= 1;
                }
            },
            else => {},
        }
    }

    const total_uses = try computeUseCounts(gpa, func);
    defer gpa.free(total_uses);

    var changed = false;
    for (0..num_blocks) |bi| {
        const bb1 = BlockId.fromIndex(@intCast(bi));
        const blk1 = func.blockConst(bb1);
        const tid1 = blk1.terminator() orelse continue;
        const term1 = func.instConst(tid1);
        if (term1.op != .br_if) continue;

        const pl1 = term1.data.br_if.payload;
        const br1 = func.getBrIf(pl1);
        const c1 = term1.data.br_if.cond;

        const sides = [2]struct { bb2: BlockId, bb2_args: ExtraRange, fail_bb: BlockId, fail_args: ExtraRange, neg1: bool }{
            .{ .bb2 = br1.then_bb, .bb2_args = br1.then_args, .fail_bb = br1.else_bb, .fail_args = br1.else_args, .neg1 = false },
            .{ .bb2 = br1.else_bb, .bb2_args = br1.else_args, .fail_bb = br1.then_bb, .fail_args = br1.then_args, .neg1 = true },
        };

        for (sides) |side| {
            if (side.bb2 == bb1 or side.bb2 == side.fail_bb or side.bb2.index() == 0) continue;
            if (side.bb2_args.len != 0) continue;
            if (pred_count[side.bb2.index()] != 1) continue;

            const b1 = matchBoundCheck(func, c1, side.neg1) orelse continue;
            const blk2 = func.blockConst(side.bb2);
            if (blk2.params.items.len != 0) continue;
            if (blk2.insts.items.len == 0 or blk2.insts.items.len > 4) continue;
            const tid2 = blk2.insts.items[blk2.insts.items.len - 1];
            const term2 = func.instConst(tid2);
            if (term2.op != .br_if) continue;
            if (!blockInstsArePureAndLocal(func, side.bb2, total_uses)) continue;

            const br2 = func.getBrIf(term2.data.br_if.payload);
            const fail_args_slice = func.extraInsts(side.fail_args);
            const match_else = br2.else_bb == side.fail_bb and std.mem.eql(InstId, func.extraInsts(br2.else_args), fail_args_slice);
            const match_then = br2.then_bb == side.fail_bb and std.mem.eql(InstId, func.extraInsts(br2.then_args), fail_args_slice);
            if (!match_else and !match_then) continue;

            const neg2 = !match_else;
            const b2 = matchBoundCheck(func, term2.data.br_if.cond, neg2) orelse continue;
            const range = combineRangeBounds(b1, b2) orelse continue;

            const succ_bb = if (neg2) br2.else_bb else br2.then_bb;
            const succ_args = if (neg2) br2.else_args else br2.then_args;

            _ = func.blockPtr(bb1).insts.pop(); // remove `tid1` temporarily
            const range_cond = try appendRangeCheck(gpa, func, bb1, b1.base, b1.ty, range.lo_u, range.span_u, false);
            func.instPtr(tid1).data.br_if.cond = range_cond;
            func.extra.items[pl1 + 0] = @backingInt(succ_bb);
            func.extra.items[pl1 + 1] = succ_args.start;
            func.extra.items[pl1 + 2] = succ_args.len;
            func.extra.items[pl1 + 3] = @backingInt(side.fail_bb);
            func.extra.items[pl1 + 4] = side.fail_args.start;
            func.extra.items[pl1 + 5] = side.fail_args.len;
            try func.blockPtr(bb1).insts.append(gpa, tid1);

            for (func.blockConst(side.bb2).insts.items) |old_id| {
                func.instPtr(old_id).block = .none;
            }
            func.blockPtr(side.bb2).insts.clearRetainingCapacity();
            pred_count[side.bb2.index()] = 0;

            stats.branches_folded += 1;
            changed = true;
            break;
        }
    }
    return changed;
}

/// Propagates constant equality facts `x == K` along single-predecessor `br_if` edges into
/// `eq_bb` and every block strictly dominated by `eq_bb` (e.g. `consumeCrlf` switching on `x`
/// right after proving `x == K`).
///
/// Soundness:
/// - Tracks exact incoming edge count (NOT deduplicated predecessor count) and requires
///   `edge_count[eq_bb] == 1` and `eq_bb != bb`, ensuring `eq_bb` is reachable ONLY via the
///   edge where `x == K` holds (never from `else_bb` or a loop backedge).
/// - Substitutes strictly while recursing into `eq_bb`'s dominator-tree subtree, popping on
///   exit so siblings (e.g. `else_bb` or merge blocks whose `idom` is `bb`) are never touched.
/// - Reuses the existing dominating `iconst` `K_id` (zero new instructions allocated).
fn propagateDominatedEqualities(gpa: Allocator, func: *Func, stats: *Stats) Allocator.Error!bool {
    const num_blocks = func.blocks.items.len;
    if (num_blocks < 2 or func.insts.items.len == 0) return false;

    var cfg = try Cfg.compute(gpa, func);
    defer cfg.deinit(gpa);

    const edge_count = try gpa.alloc(u32, num_blocks);
    defer gpa.free(edge_count);
    @memset(edge_count, 0);
    for (0..num_blocks) |bi| {
        const blk = func.blockConst(BlockId.fromIndex(@intCast(bi)));
        const tid = blk.terminator() orelse continue;
        const term = func.instConst(tid);
        switch (term.op) {
            .jmp => edge_count[term.data.jmp.target.index()] +|= 1,
            .br_if => {
                const br = func.getBrIf(term.data.br_if.payload);
                edge_count[br.then_bb.index()] +|= 1;
                edge_count[br.else_bb.index()] +|= 1;
            },
            .br_table => {
                const view = func.getBrTable(term.data.br_table.payload);
                edge_count[view.default_bb.index()] +|= 1;
                for (0..view.case_count) |ci| {
                    edge_count[view.caseAt(func, @intCast(ci)).target.index()] +|= 1;
                }
            },
            else => {},
        }
    }

    const subst = try gpa.alloc(InstId, func.insts.items.len);
    defer gpa.free(subst);
    @memset(subst, .none);

    var changed = false;
    var active_count: u32 = 0;

    const Dfs = struct {
        func: *Func,
        cfg: *const Cfg,
        edge_count: []const u32,
        subst: []InstId,
        active_count: *u32,
        changed: *bool,
        stats: *Stats,

        fn visit(self: *@This(), bb: BlockId) void {
            if (self.active_count.* > 0) {
                for (self.func.blockConst(bb).insts.items) |iid| {
                    // Check whether any operand of `iid` actually hits `subst` before mutating.
                    const Checker = struct {
                        map: []const InstId,
                        hit: bool = false,
                        fn cb(s: *@This(), ref: InstId) error{}!void {
                            if (ref != .none and ref.index() < s.map.len and s.map[ref.index()] != .none) {
                                s.hit = true;
                            }
                        }
                    };
                    var chk: Checker = .{ .map = self.subst };
                    self.func.forEachOperand(self.func.instConst(iid), &chk, error{}, Checker.cb) catch unreachable;
                    if (chk.hit) {
                        rewriteOperands(self.func, iid, self.subst);
                        self.changed.* = true;
                        self.stats.branches_folded += 1;
                    }
                }
            }

            // Detect equality fact `x == K_id` emitted by `bb`'s terminating `br_if`.
            var eq_bb: BlockId = .none;
            var eq_var: InstId = .none;
            var eq_const: InstId = .none;
            if (self.func.blockConst(bb).terminator()) |tid| {
                const term = self.func.instConst(tid);
                if (term.op == .br_if) {
                    const ci = self.func.instConst(term.data.br_if.cond);
                    if (ci.op == .icmp and (ci.data.icmp.cond == .eq or ci.data.icmp.cond == .ne)) {
                        const a = ci.data.icmp.a;
                        const b = ci.data.icmp.b;
                        const ai = self.func.instConst(a);
                        const bi_inst = self.func.instConst(b);
                        const pair: ?struct { v: InstId, k: InstId } =
                            if (bi_inst.op == .iconst and ai.op != .iconst and ai.ty.isInt() and ai.ty == bi_inst.ty)
                                .{ .v = a, .k = b }
                            else if (ai.op == .iconst and bi_inst.op != .iconst and bi_inst.ty.isInt() and ai.ty == bi_inst.ty)
                                .{ .v = b, .k = a }
                            else
                                null;
                        if (pair) |pk| {
                            const br = self.func.getBrIf(term.data.br_if.payload);
                            const cand_bb = if (ci.data.icmp.cond == .eq) br.then_bb else br.else_bb;
                            if (cand_bb != bb and
                                cand_bb.index() != 0 and
                                self.edge_count[cand_bb.index()] == 1 and
                                self.subst[pk.v.index()] == .none)
                            {
                                eq_bb = cand_bb;
                                eq_var = pk.v;
                                eq_const = pk.k;
                            }
                        }
                    }
                }
            }

            // Recurse into dominator-tree children, pushing `eq_var -> eq_const` strictly
            // for `eq_bb`'s subtree so siblings (`else_bb`, merge blocks) stay untouched.
            for (self.cfg.domChildren(bb)) |child| {
                if (child == eq_bb) {
                    self.subst[eq_var.index()] = eq_const;
                    self.active_count.* += 1;
                    self.visit(child);
                    self.active_count.* -= 1;
                    self.subst[eq_var.index()] = .none;
                } else {
                    self.visit(child);
                }
            }
        }
    };

    var dfs: Dfs = .{
        .func = func,
        .cfg = &cfg,
        .edge_count = edge_count,
        .subst = subst,
        .active_count = &active_count,
        .changed = &changed,
        .stats = stats,
    };
    dfs.visit(BlockId.fromIndex(0));
    return changed;
}

/// Evaluates a pure, non-trapping integer/boolean SSA DAG rooted at `id` under the single
/// assumption that `bound_var == bound_val`. Returns `null` if evaluation encounters any
/// unknown variable, side-effecting op, division/remainder, exceeds `depth >= 16`, or
/// exhausts the bounded `steps_left` node budget (preventing exponential diamond-DAG walks).
fn evalPureDagWithBinding(func: *const Func, id: InstId, bound_var: InstId, bound_val: u64, depth: u32, steps_left: *u32) ?u64 {
    if (depth >= 16 or steps_left.* == 0) return null;
    steps_left.* -= 1;
    const inst = func.instConst(id);
    const info_bits: u16, const info_mask: u64 = if (inst.ty == .i1)
        .{ 1, 1 }
    else if (scalarIntMask(inst.ty)) |m|
        .{ m.bits, m.mask }
    else
        return null;
    const info = .{ .bits = info_bits, .mask = info_mask };
    if (id == bound_var) return bound_val & info.mask;
    return switch (inst.op) {
        .iconst => inst.data.imm64 & info.mask,
        .zext => blk: {
            const v = evalPureDagWithBinding(func, inst.data.un.a, bound_var, bound_val, depth + 1, steps_left) orelse return null;
            break :blk v & info.mask;
        },
        .sext => blk: {
            const src_info = scalarIntMask(func.instConst(inst.data.un.a).ty) orelse return null;
            const v = evalPureDagWithBinding(func, inst.data.un.a, bound_var, bound_val, depth + 1, steps_left) orelse return null;
            break :blk @as(u64, @bitCast(signExtendToI64(v & src_info.mask, src_info.bits))) & info.mask;
        },
        .trunc => blk: {
            const v = evalPureDagWithBinding(func, inst.data.un.a, bound_var, bound_val, depth + 1, steps_left) orelse return null;
            break :blk v & info.mask;
        },
        .add => blk: {
            const a = evalPureDagWithBinding(func, inst.data.bin.a, bound_var, bound_val, depth + 1, steps_left) orelse return null;
            const b = evalPureDagWithBinding(func, inst.data.bin.b, bound_var, bound_val, depth + 1, steps_left) orelse return null;
            break :blk (a +% b) & info.mask;
        },
        .sub => blk: {
            const a = evalPureDagWithBinding(func, inst.data.bin.a, bound_var, bound_val, depth + 1, steps_left) orelse return null;
            const b = evalPureDagWithBinding(func, inst.data.bin.b, bound_var, bound_val, depth + 1, steps_left) orelse return null;
            break :blk (a -% b) & info.mask;
        },
        .mul => blk: {
            const a = evalPureDagWithBinding(func, inst.data.bin.a, bound_var, bound_val, depth + 1, steps_left) orelse return null;
            const b = evalPureDagWithBinding(func, inst.data.bin.b, bound_var, bound_val, depth + 1, steps_left) orelse return null;
            break :blk (a *% b) & info.mask;
        },
        .bit_and => blk: {
            const a = evalPureDagWithBinding(func, inst.data.bin.a, bound_var, bound_val, depth + 1, steps_left) orelse return null;
            const b = evalPureDagWithBinding(func, inst.data.bin.b, bound_var, bound_val, depth + 1, steps_left) orelse return null;
            break :blk (a & b) & info.mask;
        },
        .bit_or => blk: {
            const a = evalPureDagWithBinding(func, inst.data.bin.a, bound_var, bound_val, depth + 1, steps_left) orelse return null;
            const b = evalPureDagWithBinding(func, inst.data.bin.b, bound_var, bound_val, depth + 1, steps_left) orelse return null;
            break :blk (a | b) & info.mask;
        },
        .bit_xor => blk: {
            const a = evalPureDagWithBinding(func, inst.data.bin.a, bound_var, bound_val, depth + 1, steps_left) orelse return null;
            const b = evalPureDagWithBinding(func, inst.data.bin.b, bound_var, bound_val, depth + 1, steps_left) orelse return null;
            break :blk (a ^ b) & info.mask;
        },
        .shl => blk: {
            const a = evalPureDagWithBinding(func, inst.data.bin.a, bound_var, bound_val, depth + 1, steps_left) orelse return null;
            const b = evalPureDagWithBinding(func, inst.data.bin.b, bound_var, bound_val, depth + 1, steps_left) orelse return null;
            if (b >= info.bits) return null;
            break :blk (a << @intCast(b)) & info.mask;
        },
        .shr_u => blk: {
            const a = evalPureDagWithBinding(func, inst.data.bin.a, bound_var, bound_val, depth + 1, steps_left) orelse return null;
            const b = evalPureDagWithBinding(func, inst.data.bin.b, bound_var, bound_val, depth + 1, steps_left) orelse return null;
            if (b >= info.bits) return null;
            break :blk ((a & info.mask) >> @intCast(b)) & info.mask;
        },
        .shr_s => blk: {
            const a = evalPureDagWithBinding(func, inst.data.bin.a, bound_var, bound_val, depth + 1, steps_left) orelse return null;
            const b = evalPureDagWithBinding(func, inst.data.bin.b, bound_var, bound_val, depth + 1, steps_left) orelse return null;
            if (b >= info.bits) return null;
            const sa = signExtendToI64(a & info.mask, info.bits);
            break :blk @as(u64, @bitCast(sa >> @intCast(b))) & info.mask;
        },
        .icmp => blk: {
            const cmp_ty = func.instConst(inst.data.icmp.a).ty;
            const a = evalPureDagWithBinding(func, inst.data.icmp.a, bound_var, bound_val, depth + 1, steps_left) orelse return null;
            const b = evalPureDagWithBinding(func, inst.data.icmp.b, bound_var, bound_val, depth + 1, steps_left) orelse return null;
            const res = evalICmpConst(inst.data.icmp.cond, a, b, cmp_ty, func.target) orelse return null;
            break :blk @intFromBool(res);
        },
        .select => blk: {
            const c = evalPureDagWithBinding(func, inst.data.select.cond, bound_var, bound_val, depth + 1, steps_left) orelse return null;
            const arm = if (c != 0) inst.data.select.t else inst.data.select.f;
            break :blk evalPureDagWithBinding(func, arm, bound_var, bound_val, depth + 1, steps_left);
        },
        else => null,
    };
}

/// Subsumes redundant/disjoint guards feeding the exact same error block as a subsequent
/// equality check:
///   `B1: br_if(cond1(x), ERR(err_args), B2)`
///   `B2: [pure local insts]; br_if(x != C, ERR(err_args), ok_bb)`
/// (or dual polarity `B1: br_if(cond1(x), B2, ERR)` / `B2: br_if(x == C, ok_bb, ERR)`).
///
/// Proof:
/// - If `x == C` and `cond1(C) == false` (resp. `true` on dual polarity), `B1` always goes
///   to `B2`, which takes `ok_bb`.
/// - If `x != C`, `B1` goes either to `ERR(err_args)` directly or to `B2`, which goes to
///   `ERR(err_args)`. Bypassing `B1` straight to `B2` preserves observable behavior for ALL `x`.
/// Collapses multi-branch character-class checks before a final `x == ':'` check (e.g.
/// `http1.zest:stepHeaderNameByte`) down to a single compare + branch.
fn subsumeDisjointGuards(gpa: Allocator, func: *Func, stats: *Stats) Allocator.Error!bool {
    const num_blocks = func.blocks.items.len;
    if (num_blocks < 3) return false;

    const total_uses = try computeUseCounts(gpa, func);
    defer gpa.free(total_uses);

    var changed = false;
    for (0..num_blocks) |bi| {
        const bb1 = BlockId.fromIndex(@intCast(bi));
        const blk1 = func.blockConst(bb1);
        const tid1 = blk1.terminator() orelse continue;
        const term1 = func.instConst(tid1);
        if (term1.op != .br_if) continue;

        const br1 = func.getBrIf(term1.data.br_if.payload);
        const sides = [2]struct {
            bb2: BlockId,
            bb2_args: ExtraRange,
            err_bb: BlockId,
            err_args: ExtraRange,
            want_cond1_at_c: bool,
        }{
            .{ .bb2 = br1.else_bb, .bb2_args = br1.else_args, .err_bb = br1.then_bb, .err_args = br1.then_args, .want_cond1_at_c = false },
            .{ .bb2 = br1.then_bb, .bb2_args = br1.then_args, .err_bb = br1.else_bb, .err_args = br1.else_args, .want_cond1_at_c = true },
        };

        for (sides) |side| {
            if (side.bb2 == bb1 or side.bb2 == side.err_bb or side.bb2.index() == 0) continue;
            if (side.bb2_args.len != 0) continue;
            const blk2 = func.blockConst(side.bb2);
            if (blk2.params.items.len != 0) continue;
            if (blk2.insts.items.len == 0 or blk2.insts.items.len > 8) continue;
            const tid2 = blk2.insts.items[blk2.insts.items.len - 1];
            const term2 = func.instConst(tid2);
            if (term2.op != .br_if) continue;
            if (!blockInstsArePureAndLocal(func, side.bb2, total_uses)) continue;

            const br2 = func.getBrIf(term2.data.br_if.payload);
            const c2 = func.instConst(term2.data.br_if.cond);
            if (c2.op != .icmp) continue;

            const matches_ne_err = c2.data.icmp.cond == .ne and
                br2.then_bb == side.err_bb and
                extraArgsEqual(func, br2.then_args, side.err_args);
            const matches_eq_err = c2.data.icmp.cond == .eq and
                br2.else_bb == side.err_bb and
                extraArgsEqual(func, br2.else_args, side.err_args);
            if (!matches_ne_err and !matches_eq_err) continue;

            const a = c2.data.icmp.a;
            const b = c2.data.icmp.b;
            const ai = func.instConst(a);
            const bi_inst = func.instConst(b);
            const bound_x: InstId, const bound_c: u64 =
                if (bi_inst.op == .iconst and ai.op != .iconst and scalarIntMask(ai.ty) != null)
                    .{ a, bi_inst.data.imm64 }
                else if (ai.op == .iconst and bi_inst.op != .iconst and scalarIntMask(bi_inst.ty) != null)
                    .{ b, ai.data.imm64 }
                else
                    continue;

            var steps_left: u32 = 64;
            const eval_res = evalPureDagWithBinding(func, term1.data.br_if.cond, bound_x, bound_c, 0, &steps_left) orelse continue;
            if ((eval_res != 0) != side.want_cond1_at_c) continue;

            const mut_t1 = func.instPtr(tid1);
            mut_t1.op = .jmp;
            mut_t1.data = .{ .jmp = .{ .target = side.bb2, .args = .{} } };
            stats.branches_folded += 1;
            changed = true;
            break;
        }
    }
    return changed;
}

/// Folds short-circuiting multi-constant `or`-chains (or dual `and` of `!=` chains) of `>= 3`
/// equality/range tests on the same integer `x` whose `[min_c, max_c]` span is `< 64` into a
/// single branch testing a 64-bit bitmask (`(x - min_c) <=u span && ((mask >> ((x - min_c) & 63)) & 1) != 0`).
/// Replaces 6-branch character-class checks (e.g. JSON number chars `+-0..9.eE`) with 1 branch.
fn foldOrChainToBitmaskBranches(gpa: Allocator, func: *Func, stats: *Stats) Allocator.Error!bool {
    const num_blocks = func.blocks.items.len;
    if (num_blocks < 4) return false;

    const pred_count = try gpa.alloc(u32, num_blocks);
    defer gpa.free(pred_count);
    @memset(pred_count, 0);
    for (0..num_blocks) |bi| {
        const blk = func.blockConst(BlockId.fromIndex(@intCast(bi)));
        const tid = blk.terminator() orelse continue;
        const term = func.instConst(tid);
        switch (term.op) {
            .jmp => pred_count[term.data.jmp.target.index()] +|= 1,
            .br_if => {
                const br = func.getBrIf(term.data.br_if.payload);
                pred_count[br.then_bb.index()] +|= 1;
                pred_count[br.else_bb.index()] +|= 1;
            },
            .br_table => {
                const view = func.getBrTable(term.data.br_table.payload);
                pred_count[view.default_bb.index()] +|= 1;
                for (0..view.case_count) |ci| {
                    pred_count[view.caseAt(func, @intCast(ci)).target.index()] +|= 1;
                }
            },
            else => {},
        }
    }

    const total_uses = try computeUseCounts(gpa, func);
    defer gpa.free(total_uses);

    var changed = false;
    for (0..num_blocks) |bi| {
        const bb0 = BlockId.fromIndex(@intCast(bi));
        const blk0 = func.blockConst(bb0);
        const tid0 = blk0.terminator() orelse continue;
        const term0 = func.instConst(tid0);
        if (term0.op != .br_if) continue;

        const pl0 = term0.data.br_if.payload;
        const br0 = func.getBrIf(pl0);
        const c0 = term0.data.br_if.cond;

        const starts = [2]struct { true_bb: BlockId, true_args: ExtraRange, next_bb: BlockId, next_args: ExtraRange, neg0: bool }{
            .{ .true_bb = br0.then_bb, .true_args = br0.then_args, .next_bb = br0.else_bb, .next_args = br0.else_args, .neg0 = false },
            .{ .true_bb = br0.else_bb, .true_args = br0.else_args, .next_bb = br0.then_bb, .next_args = br0.then_args, .neg0 = true },
        };

        for (starts) |st| {
            const r0 = matchConstRange(func, c0, st.neg0) orelse continue;
            if (st.next_args.len != 0) continue;

            var ranges: [64]ConstRange = undefined;
            var chain_bbs: [64]BlockId = undefined;
            ranges[0] = r0;
            var n_ranges: usize = 1;
            var n_chain: usize = 0;

            var cur = st.next_bb;
            var cur_args_empty = true;
            var false_bb: BlockId = st.next_bb;
            var false_args: ExtraRange = st.next_args;
            const true_args_slice = func.extraInsts(st.true_args);

            while (n_ranges < ranges.len and cur_args_empty) {
                if (cur == bb0 or cur == st.true_bb or cur.index() == 0) break;
                if (pred_count[cur.index()] != 1) break;
                var seen = false;
                for (chain_bbs[0..n_chain]) |prev_bb| {
                    if (prev_bb == cur) {
                        seen = true;
                        break;
                    }
                }
                if (seen) break;

                const cblk = func.blockConst(cur);
                if (cblk.params.items.len != 0) break;
                if (cblk.insts.items.len == 0 or cblk.insts.items.len > 8) break;
                const ctid = cblk.insts.items[cblk.insts.items.len - 1];
                const cterm = func.instConst(ctid);
                if (cterm.op != .br_if) break;
                if (!blockInstsArePureAndLocal(func, cur, total_uses)) break;

                const cbr = func.getBrIf(cterm.data.br_if.payload);
                const match_then = cbr.then_bb == st.true_bb and std.mem.eql(InstId, func.extraInsts(cbr.then_args), true_args_slice);
                const match_else = cbr.else_bb == st.true_bb and std.mem.eql(InstId, func.extraInsts(cbr.else_args), true_args_slice);
                if (!match_then and !match_else) break;

                const neg_c = !match_then;
                const rc = matchConstRange(func, cterm.data.br_if.cond, neg_c) orelse break;
                if (rc.base != r0.base or rc.ty != r0.ty) break;

                ranges[n_ranges] = rc;
                n_ranges += 1;
                chain_bbs[n_chain] = cur;
                n_chain += 1;

                false_bb = if (neg_c) cbr.then_bb else cbr.else_bb;
                false_args = if (neg_c) cbr.then_args else cbr.else_args;
                cur = false_bb;
                cur_args_empty = (false_args.len == 0);
            }

            const plan = planRangesBitmask(ranges[0..n_ranges], 3, 6) orelse continue;

            _ = func.blockPtr(bb0).insts.pop(); // remove `tid0` temporarily
            const bm_cond = try emitBitmaskPlan(gpa, func, bb0, r0.base, r0.ty, plan);
            func.instPtr(tid0).data.br_if.cond = bm_cond;
            func.extra.items[pl0 + 0] = @backingInt(st.true_bb);
            func.extra.items[pl0 + 1] = st.true_args.start;
            func.extra.items[pl0 + 2] = st.true_args.len;
            func.extra.items[pl0 + 3] = @backingInt(false_bb);
            func.extra.items[pl0 + 4] = false_args.start;
            func.extra.items[pl0 + 5] = false_args.len;
            try func.blockPtr(bb0).insts.append(gpa, tid0);

            for (chain_bbs[0..n_chain]) |cbb| {
                for (func.blockConst(cbb).insts.items) |old_id| {
                    func.instPtr(old_id).block = .none;
                }
                func.blockPtr(cbb).insts.clearRetainingCapacity();
                pred_count[cbb.index()] = 0;
            }

            stats.branches_folded += @intCast(n_chain);
            changed = true;
            break;
        }
    }
    return changed;
}

/// Lowers 2-outcome `br_table` terminators (e.g. Zig `switch (c) { '0'...'9', 'A'...'Z', ... => hit, else => miss }`)
/// where every case targets the exact same `(hit_bb, hit_args)` into a target-independent
/// 64-bit or 128-bit split bitmask `br_if`. Avoids 18-branch sequential fallback chains on
/// ASCII character classifiers (`isTchar`, control-char tables) across both x86_64 and AArch64.
fn foldTwoTargetBrTableToBitmask(gpa: Allocator, func: *Func, stats: *Stats) Allocator.Error!bool {
    var changed = false;
    for (0..func.blocks.items.len) |bi| {
        const bb = BlockId.fromIndex(@intCast(bi));
        const blk = func.blockConst(bb);
        const tid = blk.terminator() orelse continue;
        const term = func.instConst(tid);
        if (term.op != .br_table) continue;

        const view = func.getBrTable(term.data.br_table.payload);
        if (view.case_count < 3 or view.case_count > 64) continue;
        const val_id = term.data.br_table.val;
        const val_ty = func.instConst(val_id).ty;
        const info = scalarIntMask(val_ty) orelse continue;

        const first_case = view.caseAt(func, 0);
        const hit_bb = first_case.target;
        const hit_args = first_case.args;
        const hit_args_slice = func.extraInsts(hit_args);

        var ranges: [64]ConstRange = undefined;
        var all_same_hit = true;
        for (0..view.case_count) |ci| {
            const c = view.caseAt(func, @intCast(ci));
            if (c.target != hit_bb or !std.mem.eql(InstId, func.extraInsts(c.args), hit_args_slice)) {
                all_same_hit = false;
                break;
            }
            if (c.lo > c.hi or c.hi > info.mask) {
                all_same_hit = false;
                break;
            }
            ranges[ci] = .{ .base = val_id, .ty = val_ty, .lo = c.lo, .hi = c.hi };
        }
        if (!all_same_hit) continue;

        const plan = planRangesBitmask(ranges[0..view.case_count], 3, 6) orelse continue;
        const def_bb = view.default_bb;
        const def_args = view.default_args;

        // Pop old `br_table`, emit bitmask predicate, and append replacement `br_if`.
        _ = func.blockPtr(bb).insts.pop();
        func.instPtr(tid).block = .none;
        const bm_cond = try emitBitmaskPlan(gpa, func, bb, val_id, val_ty, plan);
        const new_pl: u32 = @intCast(func.extra.items.len);
        try func.extra.appendSlice(gpa, &.{
            @backingInt(hit_bb),
            hit_args.start,
            hit_args.len,
            @backingInt(def_bb),
            def_args.start,
            def_args.len,
        });
        _ = try func.appendInst(gpa, bb, .br_if, .void, .{ .br_if = .{ .cond = bm_cond, .payload = new_pl } });
        stats.branches_folded += 1;
        changed = true;
    }
    return changed;
}

/// Collects constant equality/range leaves of a `.i1` `bit_or` tree on the same `(base, ty)`.
fn collectBitOrConstRanges(
    func: *const Func,
    id: InstId,
    out: *[64]ConstRange,
    count: *usize,
    depth: u8,
) bool {
    if (depth > 64 or count.* >= out.len) return false;
    const inst = func.instConst(id);
    if (inst.op == .bit_or and inst.ty == .i1) {
        return collectBitOrConstRanges(func, inst.data.bin.a, out, count, depth + 1) and
            collectBitOrConstRanges(func, inst.data.bin.b, out, count, depth + 1);
    }
    const r = matchConstRange(func, id, false) orelse return false;
    if (count.* > 0 and (r.base != out[0].base or r.ty != out[0].ty)) return false;
    out[count.*] = r;
    count.* += 1;
    return true;
}

/// Folds value-level `.i1` range checks (`(x >= lo) & (x <= hi)` -> `(x - lo) <=u (hi - lo)`,
/// `(x < lo) | (x > hi)` -> `(x - lo) >u (hi - lo)`) and `>= 3`-leaf `.i1` `bit_or` chains
/// on the same integer with `< 64` span into a 64-bit bitmask test.
fn foldValueRangeAndBitmask(gpa: Allocator, func: *Func, stats: *Stats) Allocator.Error!bool {
    const total_uses = try computeUseCounts(gpa, func);
    defer gpa.free(total_uses);

    var replace: std.ArrayListUnmanaged(InstId) = .empty;
    defer replace.deinit(gpa);
    try replace.resize(gpa, func.insts.items.len);
    @memset(replace.items, .none);

    var any_replaced = false;
    const num_blocks = func.blocks.items.len;
    for (0..num_blocks) |bi| {
        const bb = BlockId.fromIndex(@intCast(bi));
        const orig_len = func.blockConst(bb).insts.items.len;
        if (orig_len == 0) continue;

        // Track `.i1` `bit_or` nodes consumed by a parent `.i1` `bit_or` in the same block
        // so multi-leaf `bit_or` chains are folded once at their root.
        var idx: usize = 0;
        while (idx < func.blockConst(bb).insts.items.len) : (idx += 1) {
            const iid = func.blockConst(bb).insts.items[idx];
            if (iid.index() >= total_uses.len or total_uses[iid.index()] == 0) continue;
            const inst = func.instConst(iid);
            if (inst.ty != .i1) continue;
            if (inst.op != .bit_and and inst.op != .bit_or) continue;

            var replacement: InstId = .none;
            const before_tail_len = func.blockConst(bb).insts.items.len;

            if (inst.op == .bit_and) {
                if (matchBoundCheck(func, inst.data.bin.a, false)) |b1| {
                    if (matchBoundCheck(func, inst.data.bin.b, false)) |b2| {
                        if (combineRangeBounds(b1, b2)) |rg| {
                            replacement = try appendRangeCheck(gpa, func, bb, b1.base, b1.ty, rg.lo_u, rg.span_u, false);
                        }
                    }
                }
            } else {
                // First try De Morgan negated range: `(x < lo) | (x > hi)` -> `(x - lo) >u (hi - lo)`.
                if (matchBoundCheck(func, inst.data.bin.a, true)) |b1| {
                    if (matchBoundCheck(func, inst.data.bin.b, true)) |b2| {
                        if (combineRangeBounds(b1, b2)) |rg| {
                            replacement = try appendRangeCheck(gpa, func, bb, b1.base, b1.ty, rg.lo_u, rg.span_u, true);
                        }
                    }
                }
                // Otherwise try `>= 3`-leaf constant `bit_or` chain -> 64-bit bitmask.
                if (replacement == .none) {
                    var has_parent_or = false;
                    for (func.blockConst(bb).insts.items[idx + 1 ..]) |later_id| {
                        const later = func.instConst(later_id);
                        if (later.op == .bit_or and later.ty == .i1 and (later.data.bin.a == iid or later.data.bin.b == iid)) {
                            has_parent_or = true;
                            break;
                        }
                    }
                    if (!has_parent_or) {
                        var ranges: [64]ConstRange = undefined;
                        var n_ranges: usize = 0;
                        if (collectBitOrConstRanges(func, iid, &ranges, &n_ranges, 0)) {
                            if (planRangesBitmask(ranges[0..n_ranges], 3, 6)) |plan| {
                                replacement = try emitBitmaskPlan(gpa, func, bb, ranges[0].base, ranges[0].ty, plan);
                            }
                        }
                    }
                }
            }

            if (replacement != .none) {
                // Move the newly appended instructions (from `before_tail_len..new_len`)
                // right before `idx` so dominance is preserved for all uses of `iid`.
                const blk_insts = &func.blockPtr(bb).insts;
                const new_count = blk_insts.items.len - before_tail_len;
                std.mem.rotate(InstId, blk_insts.items[idx..], blk_insts.items.len - idx - new_count);
                idx += new_count; // `iid` is now at `idx`; loop will advance past it.

                if (replace.items.len < func.insts.items.len) {
                    const old_rlen = replace.items.len;
                    try replace.resize(gpa, func.insts.items.len);
                    @memset(replace.items[old_rlen..], .none);
                }
                replace.items[iid.index()] = replacement;
                any_replaced = true;
                stats.branches_folded += 1;
            }
        }
    }

    if (any_replaced) {
        for (func.blocks.items) |*blk| {
            for (blk.insts.items) |iid| {
                rewriteOperands(func, iid, replace.items);
            }
        }
    }
    return any_replaced;
}

/// Removes completely unused block parameters (`total_uses == 0`) from non-entry
/// blocks and strips their corresponding arguments from every incoming edge in O(B + E).
fn removeUnusedBlockParams(gpa: Allocator, func: *Func, stats: *Stats) Allocator.Error!bool {
    const num_blocks = func.blocks.items.len;
    if (num_blocks <= 1) return false;

    const total_uses = try computeUseCounts(gpa, func);
    defer gpa.free(total_uses);

    const KeepSpan = struct { start: u32 = 0, len: u32 = 0 };
    const keep_spans = try gpa.alloc(KeepSpan, num_blocks);
    defer gpa.free(keep_spans);
    @memset(keep_spans, .{});

    var keep_buf: std.ArrayListUnmanaged(bool) = .empty;
    defer keep_buf.deinit(gpa);

    var any_removed = false;
    for (1..num_blocks) |bi| {
        const bb = BlockId.fromIndex(@intCast(bi));
        const blk = func.blockConst(bb);
        if (blk.insts.items.len == 0 or blk.params.items.len == 0) continue;

        var has_unused = false;
        for (blk.params.items) |pid| {
            if (total_uses[pid.index()] == 0) {
                has_unused = true;
                break;
            }
        }
        if (!has_unused) continue;

        const old_len = blk.params.items.len;
        const start: u32 = @intCast(keep_buf.items.len);
        try keep_buf.ensureUnusedCapacity(gpa, old_len);

        var new_idx: u32 = 0;
        for (blk.params.items) |pid| {
            if (total_uses[pid.index()] == 0) {
                keep_buf.appendAssumeCapacity(false);
                func.instPtr(pid).block = .none;
                stats.params_removed += 1;
            } else {
                keep_buf.appendAssumeCapacity(true);
                func.blockPtr(bb).params.items[new_idx] = pid;
                func.instPtr(pid).data.param_index = new_idx;
                new_idx += 1;
            }
        }
        func.blockPtr(bb).params.items.len = new_idx;
        keep_spans[bi] = .{ .start = start, .len = @intCast(old_len) };
        any_removed = true;
    }

    if (!any_removed) return false;

    const filterArgs = struct {
        fn f(g: Allocator, fn_ptr: *Func, range: ExtraRange, k_mask: []const bool, buf: *std.ArrayListUnmanaged(InstId)) Allocator.Error!ExtraRange {
            buf.clearRetainingCapacity();
            const args = fn_ptr.extraInsts(range);
            assert(args.len == k_mask.len);
            for (args, 0..) |a, ai| {
                if (k_mask[ai]) try buf.append(g, a);
            }
            return fn_ptr.addInstList(g, buf.items);
        }
    }.f;

    var tmp_args: std.ArrayListUnmanaged(InstId) = .empty;
    defer tmp_args.deinit(gpa);

    for (0..num_blocks) |pbi| {
        const pblk = func.blockConst(BlockId.fromIndex(@intCast(pbi)));
        if (pblk.insts.items.len == 0) continue;
        const tid = pblk.insts.items[pblk.insts.items.len - 1];
        const term = func.instConst(tid);
        switch (term.op) {
            .jmp => {
                const sp = keep_spans[term.data.jmp.target.index()];
                if (sp.len > 0) {
                    const nr = try filterArgs(gpa, func, term.data.jmp.args, keep_buf.items[sp.start .. sp.start + sp.len], &tmp_args);
                    func.instPtr(tid).data.jmp.args = nr;
                }
            },
            .br_if => {
                const payload = term.data.br_if.payload;
                const br = func.getBrIf(payload);
                const sp_t = keep_spans[br.then_bb.index()];
                if (sp_t.len > 0) {
                    const nr = try filterArgs(gpa, func, br.then_args, keep_buf.items[sp_t.start .. sp_t.start + sp_t.len], &tmp_args);
                    func.extra.items[payload + 1] = nr.start;
                    func.extra.items[payload + 2] = nr.len;
                }
                const br2 = func.getBrIf(payload);
                const sp_e = keep_spans[br2.else_bb.index()];
                if (sp_e.len > 0) {
                    const nr = try filterArgs(gpa, func, br2.else_args, keep_buf.items[sp_e.start .. sp_e.start + sp_e.len], &tmp_args);
                    func.extra.items[payload + 4] = nr.start;
                    func.extra.items[payload + 5] = nr.len;
                }
            },
            .br_table => {
                const payload = term.data.br_table.payload;
                const view0 = func.getBrTable(payload);
                const sp_d = keep_spans[view0.default_bb.index()];
                if (sp_d.len > 0) {
                    const nr = try filterArgs(gpa, func, view0.default_args, keep_buf.items[sp_d.start .. sp_d.start + sp_d.len], &tmp_args);
                    func.extra.items[payload + 1] = nr.start;
                    func.extra.items[payload + 2] = nr.len;
                }
                const case_count = view0.case_count;
                const cases_base = view0.cases_base;
                for (0..case_count) |ci| {
                    const c = func.getBrTable(payload).caseAt(func, @intCast(ci));
                    const sp_c = keep_spans[c.target.index()];
                    if (sp_c.len > 0) {
                        const nr = try filterArgs(gpa, func, c.args, keep_buf.items[sp_c.start .. sp_c.start + sp_c.len], &tmp_args);
                        const off = cases_base + @as(u32, @intCast(ci)) * 7;
                        func.extra.items[off + 5] = nr.start;
                        func.extra.items[off + 6] = nr.len;
                    }
                }
            },
            else => {},
        }
    }

    return true;
}

/// Threads pure 1-instruction `br_if(param, then_bb(), else_bb())` dispatch blocks
/// that ALSO carry payload block parameters used only in `then_bb` / `else_bb`
/// when EVERY incoming edge passes a compile-time constant for `param`.
/// Runs in O(B + N) via CSR predecessor lists and O(1) per-inst use-block summaries.
fn threadDiamondConstantParamBlocks(gpa: Allocator, func: *Func, stats: *Stats) Allocator.Error!bool {
    const num_blocks = func.blocks.items.len;
    if (num_blocks <= 2) return false;

    // 0. Quick O(B) pre-scan for structural candidates so functions without diamond
    //    dispatch blocks allocate nothing.
    var candidates: std.ArrayListUnmanaged(BlockId) = .empty;
    defer candidates.deinit(gpa);
    for (1..num_blocks) |bi| {
        const bb = BlockId.fromIndex(@intCast(bi));
        const blk = func.blockConst(bb);
        if (blk.insts.items.len != 1 or blk.params.items.len < 2 or blk.params.items.len > 16) continue;
        const term = func.instConst(blk.insts.items[0]);
        if (term.op != .br_if) continue;
        const cond_inst = func.instConst(term.data.br_if.cond);
        if (cond_inst.op != .block_param or cond_inst.block != bb) continue;
        const br = func.getBrIf(term.data.br_if.payload);
        if (br.then_bb == br.else_bb or br.then_bb == bb or br.else_bb == bb) continue;
        if (br.then_bb.index() == 0 or br.else_bb.index() == 0) continue;
        if (br.then_args.len != 0 or br.else_args.len != 0) continue;
        if (func.blockConst(br.then_bb).params.items.len != 0 or func.blockConst(br.else_bb).params.items.len != 0) continue;
        try candidates.append(gpa, bb);
    }
    if (candidates.items.len == 0) return false;

    // 1. Build O(B + E) CSR predecessor table & br_table target mask.
    const pred_counts = try gpa.alloc(u32, num_blocks);
    defer gpa.free(pred_counts);
    @memset(pred_counts, 0);
    const has_br_table_pred = try gpa.alloc(bool, num_blocks);
    defer gpa.free(has_br_table_pred);
    @memset(has_br_table_pred, false);

    var total_edges: usize = 0;
    for (0..num_blocks) |pbi| {
        const pblk = func.blockConst(BlockId.fromIndex(@intCast(pbi)));
        if (pblk.insts.items.len == 0) continue;
        const pt = func.instConst(pblk.insts.items[pblk.insts.items.len - 1]);
        switch (pt.op) {
            .jmp => {
                pred_counts[pt.data.jmp.target.index()] += 1;
                total_edges += 1;
            },
            .br_if => {
                const pbr = func.getBrIf(pt.data.br_if.payload);
                pred_counts[pbr.then_bb.index()] += 1;
                pred_counts[pbr.else_bb.index()] += 1;
                total_edges += 2;
            },
            .br_table => {
                const view = func.getBrTable(pt.data.br_table.payload);
                has_br_table_pred[view.default_bb.index()] = true;
                for (0..view.case_count) |ci| {
                    const c = view.caseAt(func, @intCast(ci));
                    has_br_table_pred[c.target.index()] = true;
                }
            },
            else => {},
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
    const pred_data = try gpa.alloc(BlockId, total_edges);
    defer gpa.free(pred_data);
    {
        const cursors = try gpa.dupe(u32, pred_starts[0..num_blocks]);
        defer gpa.free(cursors);
        for (0..num_blocks) |pbi| {
            const pbb = BlockId.fromIndex(@intCast(pbi));
            const pblk = func.blockConst(pbb);
            if (pblk.insts.items.len == 0) continue;
            const pt = func.instConst(pblk.insts.items[pblk.insts.items.len - 1]);
            switch (pt.op) {
                .jmp => {
                    const ti = pt.data.jmp.target.index();
                    pred_data[cursors[ti]] = pbb;
                    cursors[ti] += 1;
                },
                .br_if => {
                    const pbr = func.getBrIf(pt.data.br_if.payload);
                    const ti = pbr.then_bb.index();
                    pred_data[cursors[ti]] = pbb;
                    cursors[ti] += 1;
                    const ei = pbr.else_bb.index();
                    pred_data[cursors[ei]] = pbb;
                    cursors[ei] += 1;
                },
                else => {},
            }
        }
    }

    // 2. Build O(N) per-inst use count + up to 2 distinct use blocks summary.
    const UseSummary = struct {
        count: u32 = 0,
        bb1: BlockId = .none,
        bb2: BlockId = .none,
        too_many: bool = false,
    };
    const uses = try gpa.alloc(UseSummary, func.insts.items.len);
    defer gpa.free(uses);
    @memset(uses, .{});
    {
        const Rec = struct {
            u: []UseSummary,
            cur_bb: BlockId = .none,
            fn visit(r: *@This(), ref: InstId) error{}!void {
                const s = &r.u[ref.index()];
                s.count +|= 1;
                if (s.bb1 == .none or s.bb1 == r.cur_bb) {
                    s.bb1 = r.cur_bb;
                } else if (s.bb2 == .none or s.bb2 == r.cur_bb) {
                    s.bb2 = r.cur_bb;
                } else {
                    s.too_many = true;
                }
            }
        };
        var rec: Rec = .{ .u = uses };
        for (0..num_blocks) |ubi| {
            const ubb = BlockId.fromIndex(@intCast(ubi));
            rec.cur_bb = ubb;
            for (func.blockConst(ubb).insts.items) |iid| {
                func.forEachOperand(func.instConst(iid), &rec, error{}, Rec.visit) catch unreachable;
            }
        }
    }

    var changed = false;
    var tmp_args: std.ArrayListUnmanaged(InstId) = .empty;
    defer tmp_args.deinit(gpa);

    for (candidates.items) |bb| {
        const blk = func.blockConst(bb);
        const term = func.instConst(blk.insts.items[0]);
        const cond_inst = func.instConst(term.data.br_if.cond);
        const cond_idx: usize = cond_inst.data.param_index;
        if (uses[blk.params.items[cond_idx].index()].count != 1) continue;

        const br = func.getBrIf(term.data.br_if.payload);
        const then_bb = br.then_bb;
        const else_bb = br.else_bb;
        if (has_br_table_pred[bb.index()] or has_br_table_pred[then_bb.index()] or has_br_table_pred[else_bb.index()]) continue;

        const bb_preds = pred_data[pred_starts[bb.index()]..pred_starts[bb.index() + 1]];
        if (bb_preds.len == 0) continue;

        // Check every incoming edge to `bb` passes an `.iconst` for `cond_idx` and isn't from `then_bb`/`else_bb`.
        var ok = true;
        for (bb_preds, 0..) |pbb, idx| {
            if (pbb == then_bb or pbb == else_bb) {
                ok = false;
                break;
            }
            var dup = false;
            for (bb_preds[0..idx]) |prev| {
                if (prev == pbb) {
                    dup = true;
                    break;
                }
            }
            if (dup) continue;
            const pblk = func.blockConst(pbb);
            const pt = func.instConst(pblk.insts.items[pblk.insts.items.len - 1]);
            switch (pt.op) {
                .jmp => {
                    const args = func.extraInsts(pt.data.jmp.args);
                    if (args.len != blk.params.items.len or func.instConst(args[cond_idx]).op != .iconst) {
                        ok = false;
                        break;
                    }
                },
                .br_if => {
                    const pbr = func.getBrIf(pt.data.br_if.payload);
                    if (pbr.then_bb == bb) {
                        const args = func.extraInsts(pbr.then_args);
                        if (args.len != blk.params.items.len or func.instConst(args[cond_idx]).op != .iconst) {
                            ok = false;
                            break;
                        }
                    }
                    if (pbr.else_bb == bb) {
                        const args = func.extraInsts(pbr.else_args);
                        if (args.len != blk.params.items.len or func.instConst(args[cond_idx]).op != .iconst) {
                            ok = false;
                            break;
                        }
                    }
                },
                else => unreachable,
            }
        }
        if (!ok) continue;

        // Check predecessor topology of `then_bb` and `else_bb` in O(deg)!
        var then_only_bb = true;
        var then_only_bb_or_else = true;
        var else_jumps_to_then = false;
        for (pred_data[pred_starts[then_bb.index()]..pred_starts[then_bb.index() + 1]]) |pbb| {
            if (pbb != bb) then_only_bb = false;
            if (pbb != bb and pbb != else_bb) then_only_bb_or_else = false;
            if (pbb == else_bb) else_jumps_to_then = true;
        }
        var else_only_bb = true;
        var else_only_bb_or_then = true;
        var then_jumps_to_else = false;
        for (pred_data[pred_starts[else_bb.index()]..pred_starts[else_bb.index() + 1]]) |pbb| {
            if (pbb != bb) else_only_bb = false;
            if (pbb != bb and pbb != then_bb) else_only_bb_or_then = false;
            if (pbb == then_bb) then_jumps_to_else = true;
        }
        if (else_jumps_to_then and then_jumps_to_else) continue;

        // Check every non-cond param of `bb` is ONLY used in `{then_bb, else_bb}` in O(1) per param!
        const pcount = blk.params.items.len;
        var used_in_then: [16]bool = @splat(false);
        var used_in_else: [16]bool = @splat(false);
        for (0..pcount) |pi| {
            if (pi == cond_idx) continue;
            const us = uses[blk.params.items[pi].index()];
            if (us.too_many) {
                ok = false;
                break;
            }
            const ubs = [2]BlockId{ us.bb1, us.bb2 };
            for (ubs) |ubb| {
                if (ubb == .none) continue;
                if (ubb == then_bb) {
                    used_in_then[pi] = true;
                } else if (ubb == else_bb) {
                    used_in_else[pi] = true;
                } else {
                    ok = false;
                    break;
                }
            }
            if (!ok) break;
        }
        if (!ok) continue;

        const then_diamond = then_only_bb_or_else and else_only_bb;
        const else_diamond = else_only_bb_or_then and then_only_bb;
        var any_then_need = false;
        var any_else_need = false;
        for (0..pcount) |pi| {
            if (pi == cond_idx) continue;
            if (used_in_then[pi]) {
                if (!(then_only_bb or then_diamond)) {
                    ok = false;
                    break;
                }
                any_then_need = true;
            }
            if (used_in_else[pi]) {
                if (!(else_only_bb or else_diamond)) {
                    ok = false;
                    break;
                }
                any_else_need = true;
            }
        }
        if (!ok) continue;

        var need_then: [16]bool = @splat(false);
        var need_else: [16]bool = @splat(false);
        for (0..pcount) |pi| {
            if (pi == cond_idx) continue;
            need_then[pi] = used_in_then[pi] or (used_in_else[pi] and then_jumps_to_else);
            need_else[pi] = used_in_else[pi] or (used_in_then[pi] and else_jumps_to_then);
        }

        var orig_params: [16]InstId = @splat(.none);
        for (0..pcount) |pi| orig_params[pi] = func.blockConst(bb).params.items[pi];

        var p_then: [16]InstId = @splat(.none);
        var p_else: [16]InstId = @splat(.none);
        for (0..pcount) |pi| {
            const pty = func.instConst(orig_params[pi]).ty;
            if (need_then[pi]) p_then[pi] = try func.addBlockParam(gpa, then_bb, pty);
            if (need_else[pi]) p_else[pi] = try func.addBlockParam(gpa, else_bb, pty);
        }

        const rep_len = func.insts.items.len;
        const rep = try gpa.alloc(InstId, rep_len);
        defer gpa.free(rep);

        if (any_then_need) {
            @memset(rep, .none);
            for (0..pcount) |pi| {
                if (need_then[pi]) rep[orig_params[pi].index()] = p_then[pi];
            }
            for (func.blockConst(then_bb).insts.items) |iid| rewriteOperands(func, iid, rep);
        }
        if (any_else_need) {
            @memset(rep, .none);
            for (0..pcount) |pi| {
                if (need_else[pi]) rep[orig_params[pi].index()] = p_else[pi];
            }
            for (func.blockConst(else_bb).insts.items) |iid| rewriteOperands(func, iid, rep);
        }

        const appendBridgeArgs = struct {
            fn f(
                g: Allocator,
                fn_ptr: *Func,
                src_bb: BlockId,
                dst_bb: BlockId,
                need_dst: *const [16]bool,
                src_params: *const [16]InstId,
                pc: usize,
                buf: *std.ArrayListUnmanaged(InstId),
            ) Allocator.Error!void {
                buf.clearRetainingCapacity();
                for (0..pc) |pi| {
                    if (need_dst[pi]) try buf.append(g, src_params[pi]);
                }
                if (buf.items.len == 0) return;
                const tid = fn_ptr.blockConst(src_bb).terminator().?;
                const t = fn_ptr.instConst(tid);
                switch (t.op) {
                    .jmp => {
                        if (t.data.jmp.target == dst_bb) {
                            const nr = try fn_ptr.addInstList(g, buf.items);
                            fn_ptr.instPtr(tid).data.jmp.args = nr;
                        }
                    },
                    .br_if => {
                        const pl = t.data.br_if.payload;
                        const sbr = fn_ptr.getBrIf(pl);
                        if (sbr.then_bb == dst_bb) {
                            const nr = try fn_ptr.addInstList(g, buf.items);
                            fn_ptr.extra.items[pl + 1] = nr.start;
                            fn_ptr.extra.items[pl + 2] = nr.len;
                        }
                        if (sbr.else_bb == dst_bb) {
                            const nr = try fn_ptr.addInstList(g, buf.items);
                            fn_ptr.extra.items[pl + 4] = nr.start;
                            fn_ptr.extra.items[pl + 5] = nr.len;
                        }
                    },
                    else => unreachable,
                }
            }
        }.f;

        if (else_jumps_to_then) {
            try appendBridgeArgs(gpa, func, else_bb, then_bb, &need_then, &p_else, pcount, &tmp_args);
        }
        if (then_jumps_to_else) {
            try appendBridgeArgs(gpa, func, then_bb, else_bb, &need_else, &p_then, pcount, &tmp_args);
        }

        // Redirect every incoming edge to `bb` directly to `then_bb` or `else_bb`.
        for (bb_preds, 0..) |pbb, idx| {
            var dup = false;
            for (bb_preds[0..idx]) |prev| {
                if (prev == pbb) {
                    dup = true;
                    break;
                }
            }
            if (dup) continue;
            const pblk = func.blockConst(pbb);
            const tid = pblk.insts.items[pblk.insts.items.len - 1];
            const pt = func.instConst(tid);
            switch (pt.op) {
                .jmp => {
                    if (pt.data.jmp.target == bb) {
                        const args = func.extraInsts(pt.data.jmp.args);
                        const is_true = func.instConst(args[cond_idx]).data.imm64 != 0;
                        const dst = if (is_true) then_bb else else_bb;
                        const need = if (is_true) &need_then else &need_else;
                        tmp_args.clearRetainingCapacity();
                        for (0..pcount) |pi| {
                            if (need[pi]) try tmp_args.append(gpa, args[pi]);
                        }
                        const nr = try func.addInstList(gpa, tmp_args.items);
                        func.instPtr(tid).data.jmp = .{ .target = dst, .args = nr };
                        stats.jumps_threaded += 1;
                        changed = true;
                    }
                },
                .br_if => {
                    const pl = pt.data.br_if.payload;
                    const pbr0 = func.getBrIf(pl);
                    if (pbr0.then_bb == bb) {
                        const args = func.extraInsts(pbr0.then_args);
                        const is_true = func.instConst(args[cond_idx]).data.imm64 != 0;
                        const dst = if (is_true) then_bb else else_bb;
                        const need = if (is_true) &need_then else &need_else;
                        tmp_args.clearRetainingCapacity();
                        for (0..pcount) |pi| {
                            if (need[pi]) try tmp_args.append(gpa, args[pi]);
                        }
                        const nr = try func.addInstList(gpa, tmp_args.items);
                        func.extra.items[pl + 0] = @backingInt(dst);
                        func.extra.items[pl + 1] = nr.start;
                        func.extra.items[pl + 2] = nr.len;
                        stats.jumps_threaded += 1;
                        changed = true;
                    }
                    const pbr1 = func.getBrIf(pl);
                    if (pbr1.else_bb == bb) {
                        const args = func.extraInsts(pbr1.else_args);
                        const is_true = func.instConst(args[cond_idx]).data.imm64 != 0;
                        const dst = if (is_true) then_bb else else_bb;
                        const need = if (is_true) &need_then else &need_else;
                        tmp_args.clearRetainingCapacity();
                        for (0..pcount) |pi| {
                            if (need[pi]) try tmp_args.append(gpa, args[pi]);
                        }
                        const nr = try func.addInstList(gpa, tmp_args.items);
                        func.extra.items[pl + 3] = @backingInt(dst);
                        func.extra.items[pl + 4] = nr.start;
                        func.extra.items[pl + 5] = nr.len;
                        stats.jumps_threaded += 1;
                        changed = true;
                    }
                },
                else => {},
            }
        }

        // Immediately clear now-unreachable `bb` so downstream passes (e.g. `forwardEmptyJumpBlocks`)
        // never see `bb`'s stale 0-arg `br_if` targeting `then_bb`/`else_bb` after we added params!
        for (func.blockConst(bb).params.items) |pid| func.instPtr(pid).block = .none;
        for (func.blockConst(bb).insts.items) |iid| func.instPtr(iid).block = .none;
        func.blockPtr(bb).params.clearRetainingCapacity();
        func.blockPtr(bb).insts.clearRetainingCapacity();
        break;
    }

    return changed;
}

fn isSafeZeroSuccSinkForTarget(func: *const Func, target: BlockId, sink: BlockId) bool {
    if (sink == target) return false;
    const sblk = func.blockConst(sink);
    const tid = sblk.terminator() orelse return false;
    switch (func.instConst(tid).op) {
        .trap, .unreach, .ret => {},
        else => return false,
    }
    const SinkCheck = struct {
        func: *const Func,
        target: BlockId,
        uses_target_def: bool = false,
        fn visit(self: *@This(), used: InstId) error{}!void {
            if (used != .none and self.func.instConst(used).block == self.target) {
                self.uses_target_def = true;
            }
        }
    };
    var chk: SinkCheck = .{ .func = func, .target = target };
    for (sblk.insts.items) |iid| {
        func.forEachOperand(func.instConst(iid), &chk, error{}, SinkCheck.visit) catch unreachable;
        if (chk.uses_target_def) return false;
    }
    return true;
}

fn tryThreadEdge(
    gpa: Allocator,
    func: *const Func,
    specs: []const ThreadSpec,
    params_local: []const bool,
    target: BlockId,
    in_args: ExtraRange,
    out_args: *std.ArrayListUnmanaged(InstId),
) Allocator.Error!?BlockId {
    const spec = specs[target.index()];
    if (spec == .none) return null;
    const args = func.extraInsts(in_args);
    const tblk = func.blockConst(target);
    const local_ok = params_local[target.index()];

    const term_id = tblk.terminator() orelse return null;
    const term_inst = func.instConst(term_id);
    var next_bb: BlockId = .none;
    var next_args: ExtraRange = .empty;
    switch (spec) {
        .none => return null,
        .br_if_param => |s| {
            const arg_inst = func.instConst(args[s.param_idx]);
            if (arg_inst.op != .iconst) return null;
            const br = func.getBrIf(term_inst.data.br_if.payload);
            next_bb = if (arg_inst.data.imm64 != 0) br.then_bb else br.else_bb;
            next_args = if (arg_inst.data.imm64 != 0) br.then_args else br.else_args;
        },
        .br_if_icmp_param => |s| {
            const arg_inst = func.instConst(args[s.param_idx]);
            if (arg_inst.op != .iconst) return null;
            const taken = evalICmpConst(s.cond, arg_inst.data.imm64, s.rhs_const, s.cmp_ty, func.target) orelse return null;
            const br = func.getBrIf(term_inst.data.br_if.payload);
            next_bb = if (taken) br.then_bb else br.else_bb;
            next_args = if (taken) br.then_args else br.else_args;
        },
        .br_table_param => |s| {
            const arg_inst = func.instConst(args[s.param_idx]);
            if (arg_inst.op != .iconst) return null;
            const v = arg_inst.data.imm64 & s.val_mask;
            const view = func.getBrTable(term_inst.data.br_table.payload);
            next_bb = view.default_bb;
            next_args = view.default_args;
            for (0..view.case_count) |ci| {
                const c = view.caseAt(func, @intCast(ci));
                if (v >= c.lo and v <= c.hi) {
                    next_bb = c.target;
                    next_args = c.args;
                    break;
                }
            }
        },
    }
    if (next_bb == target) return null;
    if (!local_ok) {
        if (next_args.len != 0 or !isSafeZeroSuccSinkForTarget(func, target, next_bb)) return null;
    }
    try substituteEdgeArgs(gpa, func, target, in_args, next_args, out_args);
    return next_bb;
}

/// Forwards edges targeting trivial empty jump blocks (`B: [dead pure insts]; jmp T(args)`)
/// straight to `T`, substituting any `B.params` safely (only when `B.params` never escape `B`).
///
/// Allowing dead pure non-terminator instructions lets chains like `StartTransactionCommand`
/// (`cmp $k, x; je T` collapsing to `icmp; jmp T` before DCE runs) forward and collapse in a
/// single `simplify_cfg` fixpoint instead of stalling on stale `icmp`/`iconst` instructions.
fn forwardEmptyJumpBlocks(gpa: Allocator, func: *Func, stats: *Stats) Allocator.Error!bool {
    const num_blocks = func.blocks.items.len;
    const total_uses = try computeUseCounts(gpa, func);
    defer gpa.free(total_uses);

    const is_empty_jmp = try gpa.alloc(bool, num_blocks);
    defer gpa.free(is_empty_jmp);
    @memset(is_empty_jmp, false);

    var any_empty = false;
    for (1..num_blocks) |bi| {
        const bb = BlockId.fromIndex(@intCast(bi));
        const blk = func.blockConst(bb);
        if (blk.insts.items.len == 0) continue;
        const term = func.instConst(blk.insts.items[blk.insts.items.len - 1]);
        if (term.op != .jmp) continue;
        if (term.data.jmp.target == bb) continue; // self-loop!
        var only_dead_pure = true;
        const n_non_term = blk.insts.items.len - 1;
        // Walk backwards so dead local chains (e.g. `k = iconst; eq = icmp(x, k); jmp T`
        // left behind after collapsing `br_if`) are recognized as wholly dead even before
        // DCE runs. Any instruction used by `jmp.args` or outside `bb` stops forwarding.
        if (n_non_term > 0) {
            const jmp_args = func.extraInsts(term.data.jmp.args);
            for (blk.insts.items[0..n_non_term]) |iid| {
                if (!func.instConst(iid).op.isPure()) {
                    only_dead_pure = false;
                    break;
                }
                for (jmp_args) |arg| {
                    if (arg == iid) {
                        only_dead_pure = false;
                        break;
                    }
                }
                if (!only_dead_pure) break;
            }
            if (only_dead_pure) {
                var dead_set = try gpa.alloc(bool, n_non_term);
                defer gpa.free(dead_set);
                @memset(dead_set, false);
                var ri = n_non_term;
                while (ri > 0) {
                    ri -= 1;
                    const iid = blk.insts.items[ri];
                    const DeadUseCounter = struct {
                        target: InstId,
                        count: u32 = 0,
                        fn visit(s: *@This(), ref: InstId) error{}!void {
                            if (ref == s.target) s.count +|= 1;
                        }
                    };
                    var cnt: DeadUseCounter = .{ .target = iid };
                    for (ri + 1..n_non_term) |later| {
                        if (!dead_set[later]) continue;
                        func.forEachOperand(func.instConst(blk.insts.items[later]), &cnt, error{}, DeadUseCounter.visit) catch unreachable;
                    }
                    if (total_uses[iid.index()] != cnt.count) {
                        only_dead_pure = false;
                        break;
                    }
                    dead_set[ri] = true;
                }
            }
        }
        if (!only_dead_pure) continue;
        if (!blockParamsStayLocal(func, bb, total_uses)) continue;
        is_empty_jmp[bi] = true;
        any_empty = true;
    }

    if (!any_empty) return false;

    var changed = false;
    var sub_args: std.ArrayListUnmanaged(InstId) = .empty;
    defer sub_args.deinit(gpa);

    for (0..num_blocks) |bi| {
        const cur_bb = BlockId.fromIndex(@intCast(bi));
        const blk = func.blockConst(cur_bb);
        if (blk.insts.items.len == 0) continue;
        const term_id = blk.insts.items[blk.insts.items.len - 1];
        const term = func.instConst(term_id);

        switch (term.op) {
            .jmp => {
                const tgt = term.data.jmp.target;
                if (tgt != cur_bb and is_empty_jmp[tgt.index()]) {
                    const t_blk = func.blockConst(tgt);
                    const t_jmp = func.instConst(t_blk.insts.items[t_blk.insts.items.len - 1]).data.jmp;
                    try substituteEdgeArgs(gpa, func, tgt, term.data.jmp.args, t_jmp.args, &sub_args);
                    const new_range = try func.addInstList(gpa, sub_args.items);
                    func.instPtr(term_id).data.jmp = .{ .target = t_jmp.target, .args = new_range };
                    stats.empty_forwarded += 1;
                    changed = true;
                }
            },
            .br_if => {
                const payload = term.data.br_if.payload;
                const br = func.getBrIf(payload);
                if (br.then_bb != cur_bb and is_empty_jmp[br.then_bb.index()]) {
                    const t_blk = func.blockConst(br.then_bb);
                    const t_jmp = func.instConst(t_blk.insts.items[t_blk.insts.items.len - 1]).data.jmp;
                    try substituteEdgeArgs(gpa, func, br.then_bb, br.then_args, t_jmp.args, &sub_args);
                    const new_range = try func.addInstList(gpa, sub_args.items);
                    func.extra.items[payload + 0] = @backingInt(t_jmp.target);
                    func.extra.items[payload + 1] = new_range.start;
                    func.extra.items[payload + 2] = new_range.len;
                    stats.empty_forwarded += 1;
                    changed = true;
                }
                if (br.else_bb != cur_bb and is_empty_jmp[br.else_bb.index()]) {
                    const t_blk = func.blockConst(br.else_bb);
                    const t_jmp = func.instConst(t_blk.insts.items[t_blk.insts.items.len - 1]).data.jmp;
                    try substituteEdgeArgs(gpa, func, br.else_bb, br.else_args, t_jmp.args, &sub_args);
                    const new_range = try func.addInstList(gpa, sub_args.items);
                    func.extra.items[payload + 3] = @backingInt(t_jmp.target);
                    func.extra.items[payload + 4] = new_range.start;
                    func.extra.items[payload + 5] = new_range.len;
                    stats.empty_forwarded += 1;
                    changed = true;
                }
            },
            .br_table => {
                const payload = term.data.br_table.payload;
                const view = func.getBrTable(payload);
                if (view.default_bb != cur_bb and is_empty_jmp[view.default_bb.index()]) {
                    const t_blk = func.blockConst(view.default_bb);
                    const t_jmp = func.instConst(t_blk.insts.items[t_blk.insts.items.len - 1]).data.jmp;
                    try substituteEdgeArgs(gpa, func, view.default_bb, view.default_args, t_jmp.args, &sub_args);
                    const new_range = try func.addInstList(gpa, sub_args.items);
                    func.extra.items[payload + 0] = @backingInt(t_jmp.target);
                    func.extra.items[payload + 1] = new_range.start;
                    func.extra.items[payload + 2] = new_range.len;
                    stats.empty_forwarded += 1;
                    changed = true;
                }
                for (0..view.case_count) |ci| {
                    const c = view.caseAt(func, @intCast(ci));
                    if (c.target != cur_bb and is_empty_jmp[c.target.index()]) {
                        const t_blk = func.blockConst(c.target);
                        const t_jmp = func.instConst(t_blk.insts.items[t_blk.insts.items.len - 1]).data.jmp;
                        try substituteEdgeArgs(gpa, func, c.target, c.args, t_jmp.args, &sub_args);
                        const new_range = try func.addInstList(gpa, sub_args.items);
                        const off = view.cases_base + @as(u32, @intCast(ci)) * 7;
                        func.extra.items[off + 4] = @backingInt(t_jmp.target);
                        func.extra.items[off + 5] = new_range.start;
                        func.extra.items[off + 6] = new_range.len;
                        stats.empty_forwarded += 1;
                        changed = true;
                    }
                }
            },
            else => {},
        }
    }

    return changed;
}

/// Eliminates block parameters on any reachable non-entry block `B` that has
/// strictly ONE incoming CFG edge across the entire function (e.g. `br_if`
/// checked-arithmetic `ok(res)` target, or a single `br_table` arm).
/// Must run after `compactUnreachableBlocks` so every block is reachable from `bb0`,
/// guaranteeing that the sole predecessor `P != B` strictly dominates `B`.
fn eliminateSinglePredBlockParams(gpa: Allocator, func: *Func, stats: *Stats) Allocator.Error!bool {
    const num_blocks = func.blocks.items.len;
    if (num_blocks <= 1) return false;

    const in_edges = try gpa.alloc(u32, num_blocks);
    defer gpa.free(in_edges);
    @memset(in_edges, 0);
    in_edges[0] = 1; // implicit entry edge

    const sole_pred = try gpa.alloc(BlockId, num_blocks);
    defer gpa.free(sole_pred);
    @memset(sole_pred, .none);

    const sole_args = try gpa.alloc(ExtraRange, num_blocks);
    defer gpa.free(sole_args);
    @memset(sole_args, ExtraRange.empty);

    for (func.blocks.items, 0..) |*blk, bi| {
        if (blk.insts.items.len == 0) continue;
        const src_bb = BlockId.fromIndex(@intCast(bi));
        const term = func.instConst(blk.insts.items[blk.insts.items.len - 1]);
        const EdgeRec = struct {
            src: BlockId,
            counts: []u32,
            preds: []BlockId,
            args: []ExtraRange,
            fn visit(c: *@This(), target: BlockId, edge_args: ExtraRange) error{}!void {
                const ti = target.index();
                c.counts[ti] +|= 1;
                if (c.counts[ti] == 1) {
                    c.preds[ti] = c.src;
                    c.args[ti] = edge_args;
                }
            }
        };
        var er: EdgeRec = .{ .src = src_bb, .counts = in_edges, .preds = sole_pred, .args = sole_args };
        func.forEachSuccEdge(term, &er, error{}, EdgeRec.visit) catch unreachable;
    }

    var any_candidate = false;
    for (1..num_blocks) |bi| {
        const bb = BlockId.fromIndex(@intCast(bi));
        if (in_edges[bi] == 1 and sole_pred[bi] != .none and sole_pred[bi] != bb and func.blockConst(bb).params.items.len > 0) {
            any_candidate = true;
            break;
        }
    }
    if (!any_candidate) return false;

    const replace = try gpa.alloc(InstId, func.insts.items.len);
    defer gpa.free(replace);
    @memset(replace, .none);

    const cleared = try gpa.alloc(bool, num_blocks);
    defer gpa.free(cleared);
    @memset(cleared, false);

    for (1..num_blocks) |bi| {
        const bb = BlockId.fromIndex(@intCast(bi));
        const blk = func.blockPtr(bb);
        if (in_edges[bi] != 1 or sole_pred[bi] == .none or sole_pred[bi] == bb) continue;
        if (blk.params.items.len == 0) continue;

        const args = func.extraInsts(sole_args[bi]);
        assert(args.len == blk.params.items.len);
        for (blk.params.items, args) |pid, arg_id| {
            if (arg_id != pid) {
                replace[pid.index()] = arg_id;
            }
            func.instPtr(pid).block = .none;
            stats.params_removed += 1;
        }
        blk.params.clearRetainingCapacity();
        cleared[bi] = true;
    }

    // Clear outgoing edge argument ranges for every cleared target block.
    for (func.blocks.items) |*blk| {
        if (blk.insts.items.len == 0) continue;
        const term_id = blk.insts.items[blk.insts.items.len - 1];
        const term = func.instPtr(term_id);
        switch (term.op) {
            .jmp => {
                if (cleared[term.data.jmp.target.index()]) {
                    term.data.jmp.args = ExtraRange.empty;
                }
            },
            .br_if => {
                const payload = term.data.br_if.payload;
                const br = func.getBrIf(payload);
                if (cleared[br.then_bb.index()]) {
                    func.extra.items[payload + 1] = 0;
                    func.extra.items[payload + 2] = 0;
                }
                if (cleared[br.else_bb.index()]) {
                    func.extra.items[payload + 4] = 0;
                    func.extra.items[payload + 5] = 0;
                }
            },
            .br_table => {
                const payload = term.data.br_table.payload;
                const view = func.getBrTable(payload);
                if (cleared[view.default_bb.index()]) {
                    func.extra.items[payload + 1] = 0;
                    func.extra.items[payload + 2] = 0;
                }
                for (0..view.case_count) |ci| {
                    const c = view.caseAt(func, @intCast(ci));
                    if (cleared[c.target.index()]) {
                        const off = view.cases_base + @as(u32, @intCast(ci)) * 7;
                        func.extra.items[off + 5] = 0;
                        func.extra.items[off + 6] = 0;
                    }
                }
            },
            else => {},
        }
    }

    // Path-compress replacement chains (e.g. single-pred chain B1 -> B2) and rewrite all operands.
    for (replace, 0..) |r, idx| {
        if (r == .none) continue;
        var cur = r;
        var steps: usize = 0;
        while (cur.index() < replace.len and replace[cur.index()] != .none and steps < replace.len) : (steps += 1) {
            const next = replace[cur.index()];
            if (next == cur) break;
            cur = next;
        }
        replace[idx] = cur;
    }
    for (func.blocks.items) |*blk| {
        for (blk.insts.items) |iid| {
            rewriteOperands(func, iid, replace);
        }
    }

    return true;
}

/// Replaces any block parameter `p = B.params[i]` (on a multi-predecessor block `B != bb0`)
/// where every incoming edge passes either `p` itself or the exact same dominating value `v`
/// (with at least one non-self edge).
///
/// Why: Loop rotation (`licm.rotateLoops`) and CFG transformations often leave invariant
/// constants (e.g. `iconst 3` in `base64Encode`) threaded as a loop-header block parameter.
/// Replacing `p` with `v` removes the redundant parameter and restores immediate/displacement
/// folding (`add(di, 3)` -> `0x3(%base,%idx)`).
///
/// How: Runs after `compactUnreachableBlocks` so every block is reachable. Tracks per-param
/// uniform incoming value in one pass over all CFG edges, lazily computes `Cfg` only when a
/// candidate exists to verify `cfg.strictlyDominates(v.block, B)`, and rewrites all uses so
/// `removeUnusedBlockParams` deletes the parameter cleanly.
fn eliminateUniformBlockParams(gpa: Allocator, func: *Func, stats: *Stats) Allocator.Error!bool {
    const num_blocks = func.blocks.items.len;
    if (num_blocks <= 1) return false;

    const block_param_base = try gpa.alloc(u32, num_blocks);
    defer gpa.free(block_param_base);
    var total_params: u32 = 0;
    for (func.blocks.items, 0..) |*blk, bi| {
        block_param_base[bi] = total_params;
        if (bi > 0) total_params += @intCast(blk.params.items.len);
    }
    if (total_params == 0) return false;

    const NONE_VAL: InstId = .none;
    const param_val = try gpa.alloc(InstId, total_params);
    defer gpa.free(param_val);
    @memset(param_val, NONE_VAL);

    const param_mixed = try gpa.alloc(bool, total_params);
    defer gpa.free(param_mixed);
    @memset(param_mixed, false);

    for (func.blocks.items) |*blk| {
        if (blk.insts.items.len == 0) continue;
        const term = func.instConst(blk.insts.items[blk.insts.items.len - 1]);
        const EdgeScan = struct {
            f: *const Func,
            base: []const u32,
            vals: []InstId,
            mixed: []bool,

            fn visit(c: *@This(), target: BlockId, edge_args: ExtraRange) error{}!void {
                const ti = target.index();
                if (ti == 0) return;
                const tgt_params = c.f.blockConst(target).params.items;
                if (tgt_params.len == 0) return;
                const args = c.f.extraInsts(edge_args);
                assert(args.len == tgt_params.len);
                const off = c.base[ti];
                for (tgt_params, args, 0..) |pid, arg_id, pi| {
                    if (arg_id == pid) continue; // ignore self-loop edges
                    const slot = off + pi;
                    if (c.mixed[slot]) continue;
                    if (c.vals[slot] == .none) {
                        c.vals[slot] = arg_id;
                    } else if (c.vals[slot] != arg_id) {
                        c.mixed[slot] = true;
                    }
                }
            }
        };
        var es: EdgeScan = .{
            .f = func,
            .base = block_param_base,
            .vals = param_val,
            .mixed = param_mixed,
        };
        func.forEachSuccEdge(term, &es, error{}, EdgeScan.visit) catch unreachable;
    }

    var any_cand = false;
    for (0..total_params) |si| {
        if (!param_mixed[si] and param_val[si] != .none) {
            any_cand = true;
            break;
        }
    }
    if (!any_cand) return false;

    var cfg = try Cfg.compute(gpa, func);
    defer cfg.deinit(gpa);

    const replace = try gpa.alloc(InstId, func.insts.items.len);
    defer gpa.free(replace);
    @memset(replace, .none);

    var any_replaced = false;
    for (1..num_blocks) |bi| {
        const bb = BlockId.fromIndex(@intCast(bi));
        const params = func.blockConst(bb).params.items;
        if (params.len == 0) continue;
        const off = block_param_base[bi];
        for (params, 0..) |pid, pi| {
            const slot = off + pi;
            if (param_mixed[slot] or param_val[slot] == .none) continue;
            const v = param_val[slot];
            const v_blk = func.instConst(v).block;
            if (v_blk == .none or !cfg.strictlyDominates(v_blk, bb)) continue;
            replace[pid.index()] = v;
            any_replaced = true;
        }
    }
    if (!any_replaced) return false;

    // Path-compress replacement chains (e.g. nested uniform params) before rewriting.
    for (replace, 0..) |r, idx| {
        if (r == .none) continue;
        var cur = r;
        var steps: usize = 0;
        while (cur.index() < replace.len and replace[cur.index()] != .none and steps < replace.len) : (steps += 1) {
            const next = replace[cur.index()];
            if (next == cur) break;
            cur = next;
        }
        replace[idx] = cur;
    }
    for (func.blocks.items) |*blk| {
        for (blk.insts.items) |iid| {
            rewriteOperands(func, iid, replace);
        }
    }

    // Immediately prune the now-unused parameters so follow-up passes see clean block signatures.
    _ = try removeUnusedBlockParams(gpa, func, stats);
    return true;
}

/// Merges `A -> B` whenever `A` ends in unconditional `jmp B(args)` (`B != A`, `B != bb0`)
/// and `B` has exactly ONE incoming CFG edge across the entire function.
fn mergeLinearBlocks(gpa: Allocator, func: *Func, stats: *Stats) Allocator.Error!bool {
    const num_blocks = func.blocks.items.len;
    const in_edges = try gpa.alloc(u32, num_blocks);
    defer gpa.free(in_edges);
    @memset(in_edges, 0);
    in_edges[0] = 1; // implicit entry edge

    for (func.blocks.items) |*blk| {
        if (blk.insts.items.len == 0) continue;
        const term = func.instConst(blk.insts.items[blk.insts.items.len - 1]);
        const EdgeCounter = struct {
            counts: []u32,
            fn visit(c: *@This(), target: BlockId, _: ExtraRange) error{}!void {
                c.counts[target.index()] +|= 1;
            }
        };
        var ec: EdgeCounter = .{ .counts = in_edges };
        func.forEachSuccEdge(term, &ec, error{}, EdgeCounter.visit) catch unreachable;
    }

    const replace = try gpa.alloc(InstId, func.insts.items.len);
    defer gpa.free(replace);
    @memset(replace, .none);

    var changed = false;
    var any_param_replaced = false;

    for (0..num_blocks) |ai| {
        const a_bb = BlockId.fromIndex(@intCast(ai));
        while (true) {
            const a_blk = func.blockConst(a_bb);
            if (a_blk.insts.items.len == 0) break;
            const term_id = a_blk.insts.items[a_blk.insts.items.len - 1];
            const term = func.instConst(term_id);
            if (term.op != .jmp) break;
            const b_bb = term.data.jmp.target;
            if (b_bb == a_bb or b_bb.index() == 0) break;
            if (in_edges[b_bb.index()] != 1) break;
            const b_blk = func.blockConst(b_bb);
            if (b_blk.insts.items.len == 0) break;

            // Map B's params to A's jump arguments.
            const j_args = func.extraInsts(term.data.jmp.args);
            for (b_blk.params.items, j_args) |pid, arg_id| {
                // Chase `replace` in case `arg_id` was itself a merged param!
                var resolved = arg_id;
                var steps: usize = 0;
                while (resolved.index() < replace.len and replace[resolved.index()] != .none and steps < replace.len) : (steps += 1) {
                    const next = replace[resolved.index()];
                    if (next == resolved) break;
                    resolved = next;
                }
                if (resolved != pid) {
                    replace[pid.index()] = resolved;
                    any_param_replaced = true;
                }
                func.instPtr(pid).block = .none;
            }

            // Detach A's jmp terminator and splice B's instructions onto A.
            _ = func.blockPtr(a_bb).insts.pop();
            func.instPtr(term_id).block = .none;
            const b_insts = func.blockPtr(b_bb).insts.items;
            try func.blockPtr(a_bb).insts.appendSlice(gpa, b_insts);
            for (b_insts) |iid| {
                func.instPtr(iid).block = a_bb;
            }

            func.blockPtr(b_bb).params.clearRetainingCapacity();
            func.blockPtr(b_bb).insts.clearRetainingCapacity();
            // Leave a dummy `.unreach` in now-dead B so B remains structurally valid until compaction.
            _ = try func.appendInst(gpa, b_bb, .unreach, .void, .{ .none = {} });
            in_edges[b_bb.index()] = 0;

            stats.blocks_merged += 1;
            changed = true;
        }
    }

    if (any_param_replaced) {
        // Compress chains in `replace` and rewrite all operands.
        for (replace, 0..) |r, idx| {
            if (r == .none) continue;
            var cur = r;
            var steps: usize = 0;
            while (cur.index() < replace.len and replace[cur.index()] != .none and steps < replace.len) : (steps += 1) {
                const next = replace[cur.index()];
                if (next == cur) break;
                cur = next;
            }
            replace[idx] = cur;
        }
        for (func.blocks.items) |*blk| {
            for (blk.insts.items) |iid| {
                rewriteOperands(func, iid, replace);
            }
        }
    }

    return changed;
}

/// Removes all blocks unreachable from `bb0` and densely renumbers surviving `BlockId`s.
pub fn compactUnreachableBlocks(gpa: Allocator, func: *Func, stats: *Stats) Allocator.Error!bool {
    const num_blocks = func.blocks.items.len;
    if (num_blocks <= 1) return false;

    const reachable = try gpa.alloc(bool, num_blocks);
    defer gpa.free(reachable);
    @memset(reachable, false);

    var stack: std.ArrayListUnmanaged(BlockId) = .empty;
    defer stack.deinit(gpa);
    reachable[0] = true;
    try stack.append(gpa, BlockId.fromIndex(0));

    while (stack.items.len > 0) {
        const bb = stack.pop().?;
        const blk = func.blockConst(bb);
        if (blk.insts.items.len == 0) continue;
        const term = func.instConst(blk.insts.items[blk.insts.items.len - 1]);
        const Pusher = struct {
            gpa: Allocator,
            reach: []bool,
            stk: *std.ArrayListUnmanaged(BlockId),
            fn visit(p: *@This(), target: BlockId, _: ExtraRange) Allocator.Error!void {
                if (!p.reach[target.index()]) {
                    p.reach[target.index()] = true;
                    try p.stk.append(p.gpa, target);
                }
            }
        };
        var p: Pusher = .{ .gpa = gpa, .reach = reachable, .stk = &stack };
        try func.forEachSuccEdge(term, &p, Allocator.Error, Pusher.visit);
    }

    const remap = try gpa.alloc(BlockId, num_blocks);
    defer gpa.free(remap);
    @memset(remap, .none);

    var new_count: u32 = 0;
    for (0..num_blocks) |bi| {
        if (reachable[bi]) {
            remap[bi] = BlockId.fromIndex(new_count);
            new_count += 1;
        }
    }
    if (new_count == num_blocks) return false;

    stats.blocks_removed += @intCast(num_blocks - new_count);

    // Compact blocks array in-place, freeing dead blocks' lists and detaching their insts.
    for (0..num_blocks) |bi| {
        if (!reachable[bi]) {
            const dead = &func.blocks.items[bi];
            for (dead.params.items) |pid| func.instPtr(pid).block = .none;
            for (dead.insts.items) |iid| func.instPtr(iid).block = .none;
            dead.deinit(gpa);
        } else {
            const dst_i = remap[bi].index();
            if (dst_i != bi) {
                func.blocks.items[dst_i] = func.blocks.items[bi];
            }
        }
    }
    func.blocks.items.len = new_count;

    // Update `inst.block` and terminator block targets for all surviving blocks.
    for (func.blocks.items, 0..) |*blk, bi| {
        const new_bb = BlockId.fromIndex(@intCast(bi));
        for (blk.params.items) |pid| func.instPtr(pid).block = new_bb;
        for (blk.insts.items) |iid| func.instPtr(iid).block = new_bb;
        if (blk.insts.items.len == 0) continue;
        const term_id = blk.insts.items[blk.insts.items.len - 1];
        const term = func.instPtr(term_id);
        switch (term.op) {
            .jmp => {
                term.data.jmp.target = remap[term.data.jmp.target.index()];
            },
            .br_if => {
                const payload = term.data.br_if.payload;
                const old_t: BlockId = @fromBackingInt(func.extra.items[payload + 0]);
                const old_e: BlockId = @fromBackingInt(func.extra.items[payload + 3]);
                func.extra.items[payload + 0] = @backingInt(remap[old_t.index()]);
                func.extra.items[payload + 3] = @backingInt(remap[old_e.index()]);
            },
            .br_table => {
                const payload = term.data.br_table.payload;
                const view = func.getBrTable(payload);
                func.extra.items[payload + 0] = @backingInt(remap[view.default_bb.index()]);
                for (0..view.case_count) |ci| {
                    const off = view.cases_base + @as(u32, @intCast(ci)) * 7;
                    const old_c: BlockId = @fromBackingInt(func.extra.items[off + 4]);
                    func.extra.items[off + 4] = @backingInt(remap[old_c.index()]);
                }
            },
            else => {},
        }
    }

    return true;
}

fn replaceId(map: []const InstId, id: InstId) InstId {
    if (id == .none or id.index() >= map.len) return id;
    const rep = map[id.index()];
    return if (rep != .none) rep else id;
}

pub fn rewriteOperands(func: *Func, iid: InstId, map: []const InstId) void {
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
        .fma, .a64_sha256su1, .a64_sha256h, .a64_sha256h2 => {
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
            for (func.extraInstsMut(inst.data.call.args)) |*arg| arg.* = replaceId(map, arg.*);
        },
        .jmp => {
            for (func.extraInstsMut(inst.data.jmp.args)) |*arg| arg.* = replaceId(map, arg.*);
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
            for (func.extraInstsMut(inst.data.ret.vals)) |*v| v.* = replaceId(map, v.*);
        },
    }
}

fn isCheapSpeculatableOp(op: ir.Opcode) bool {
    return switch (op) {
        .iconst,
        .a64_sha256su0,
        .a64_aese,
        .a64_aesd,
        .a64_aesmc,
        .a64_aesimc,
        .a64_pmull,
        .a64_pmull2,
        .a64_tbl,
        .a64_ext12,
        .add,
        .sub,
        .bit_and,
        .bit_or,
        .bit_xor,
        .shl,
        .shr_u,
        .shr_s,
        .ptr_add,
        .zext,
        .sext,
        .trunc,
        => true,
        else => false,
    };
}

fn isCmovSelectableType(ty: ScalarType) bool {
    return switch (ty) {
        .i1, .i8, .i16, .i32, .i64, .ptr => true,
        else => false,
    };
}

/// Returns true iff `.select` of `ty` is natively legal on BOTH x86_64 (`select_gp`/`select_fp`)
/// and AArch64 (`csel`/`fcsel`). Excludes `.i128`, `.v128`, `.v256`, and `.void`.
fn isSameTargetSelectType(ty: ScalarType) bool {
    return switch (ty) {
        .i1, .i8, .i16, .i32, .i64, .ptr, .f32, .f64 => true,
        else => false,
    };
}

/// Checks whether `arm_bb` is a small pure straight-line block (`0..3` cheap
/// side-effect-free ops) with 0 block params ending in `jmp join_bb(...)`,
/// where every non-local operand of `arm_bb`'s instructions and `jmp` args is
/// defined in a block present in `dom_chain` (guaranteed to dominate `pred_bb`).
fn isPureIfConvArm(
    func: *const Func,
    arm_bb: BlockId,
    inst_block: []const BlockId,
    dom_chain: []const BlockId,
) ?struct { target: BlockId, args: ExtraRange, body_len: usize } {
    const blk = func.blockConst(arm_bb);
    if (blk.params.items.len != 0) return null;
    if (blk.insts.items.len == 0 or blk.insts.items.len > 4) return null;
    const term_id = blk.insts.items[blk.insts.items.len - 1];
    const term = func.instConst(term_id);
    if (term.op != .jmp) return null;
    const body = blk.insts.items[0 .. blk.insts.items.len - 1];

    const inDomOrArm = struct {
        fn ok(id: InstId, arm: BlockId, ib: []const BlockId, chain: []const BlockId) bool {
            if (id == .none or id.index() >= ib.len) return false;
            const b = ib[id.index()];
            if (b == arm) return true;
            for (chain) |d| {
                if (b == d) return true;
            }
            return false;
        }
    }.ok;

    for (body) |iid| {
        const inst = func.instConst(iid);
        if (!isCheapSpeculatableOp(inst.op)) return null;
        if (!isCmovSelectableType(inst.ty)) return null;
        const CheckCb = struct {
            arm: BlockId,
            ib: []const BlockId,
            chain: []const BlockId,
            valid: bool = true,
            fn visit(self: *@This(), used: InstId) error{}!void {
                if (!inDomOrArm(used, self.arm, self.ib, self.chain)) self.valid = false;
            }
        };
        var cb: CheckCb = .{ .arm = arm_bb, .ib = inst_block, .chain = dom_chain };
        func.forEachOperand(inst, &cb, error{}, CheckCb.visit) catch unreachable;
        if (!cb.valid) return null;
    }

    for (func.extraInsts(term.data.jmp.args)) |arg_id| {
        if (!inDomOrArm(arg_id, arm_bb, inst_block, dom_chain)) return null;
    }

    return .{
        .target = term.data.jmp.target,
        .args = term.data.jmp.args,
        .body_len = body.len,
    };
}

/// Clones `arm_bb`'s `0..3` pure body instructions into `pred_bb` immediately before
/// `pred_bb`'s terminator and returns the remapped `jmp` args in `out_args`.
fn clonePureArmBeforeTerm(
    gpa: Allocator,
    func: *Func,
    pred_bb: BlockId,
    arm_bb: BlockId,
    arm_args: ExtraRange,
    out_args: *std.ArrayListUnmanaged(InstId),
) Allocator.Error!void {
    const body_len = func.blockConst(arm_bb).insts.items.len - 1;
    var orig_ids: [3]InstId = undefined;
    var cloned_ids: [3]InstId = undefined;

    for (0..body_len) |i| {
        const old_id = func.blockConst(arm_bb).insts.items[i];
        orig_ids[i] = old_id;
        const old_inst = func.instConst(old_id).*;
        const new_id = InstId.fromIndex(@intCast(func.insts.items.len));
        var new_inst = old_inst;
        new_inst.block = pred_bb;

        const mapLocal = struct {
            fn f(id: InstId, o: []const InstId, c: []const InstId) InstId {
                for (o, c) |oi, ci| {
                    if (id == oi) return ci;
                }
                return id;
            }
        }.f;

        switch (new_inst.op) {
            .iconst => {},
            .zext, .sext, .trunc => {
                new_inst.data.un.a = mapLocal(new_inst.data.un.a, orig_ids[0..i], cloned_ids[0..i]);
            },
            .add, .sub, .bit_and, .bit_or, .bit_xor, .shl, .shr_u, .shr_s, .ptr_add => {
                new_inst.data.bin.a = mapLocal(new_inst.data.bin.a, orig_ids[0..i], cloned_ids[0..i]);
                new_inst.data.bin.b = mapLocal(new_inst.data.bin.b, orig_ids[0..i], cloned_ids[0..i]);
            },
            else => unreachable,
        }

        try func.insts.append(gpa, new_inst);
        cloned_ids[i] = new_id;
        // Insert before `pred_bb`'s terminator.
        const p_insts = &func.blockPtr(pred_bb).insts;
        try p_insts.insert(gpa, p_insts.items.len - 1, new_id);
    }

    out_args.clearRetainingCapacity();
    const raw_args = func.extraInsts(arm_args);
    try out_args.ensureTotalCapacity(gpa, raw_args.len);
    for (raw_args) |arg_id| {
        var mapped = arg_id;
        for (orig_ids[0..body_len], cloned_ids[0..body_len]) |oi, ci| {
            if (arg_id == oi) {
                mapped = ci;
                break;
            }
        }
        out_args.appendAssumeCapacity(mapped);
    }
}

/// If-converts same-target branches (`br_if c, T(a), T(b)`), small pure diamonds
/// (`br_if c, T, F -> join`), and pure triangles (`br_if c, A, join` / `br_if c, join, A`)
/// with 1..2 differing selectable args into straight-line `select` instructions (which lower
/// to branchless `cmovCC` on x86_64 and `csel`/`fcsel` on AArch64).
fn ifConvertPureBranches(gpa: Allocator, func: *Func, stats: *Stats) Allocator.Error!bool {
    const num_blocks = func.blocks.items.len;
    if (num_blocks == 0) return false;

    // Build predecessor count + unique predecessor per block (for dominance chain).
    const pred_count = try gpa.alloc(u32, num_blocks);
    defer gpa.free(pred_count);
    @memset(pred_count, 0);
    const unique_pred = try gpa.alloc(BlockId, num_blocks);
    defer gpa.free(unique_pred);
    @memset(unique_pred, .none);
    // Implicit function-entry predecessor into bb0.
    pred_count[0] = 1;

    for (func.blocks.items, 0..) |*blk, bi| {
        if (blk.insts.items.len == 0) continue;
        const bid = BlockId.fromIndex(@intCast(bi));
        const term = func.instConst(blk.insts.items[blk.insts.items.len - 1]);
        switch (term.op) {
            .jmp => {
                const ti = term.data.jmp.target.index();
                pred_count[ti] += 1;
                unique_pred[ti] = bid;
            },
            .br_if => {
                const br = func.getBrIf(term.data.br_if.payload);
                pred_count[br.then_bb.index()] += 1;
                unique_pred[br.then_bb.index()] = bid;
                pred_count[br.else_bb.index()] += 1;
                unique_pred[br.else_bb.index()] = bid;
            },
            .br_table => {
                const view = func.getBrTable(term.data.br_table.payload);
                pred_count[view.default_bb.index()] += 1;
                unique_pred[view.default_bb.index()] = bid;
                for (0..view.case_count) |ci| {
                    const c = view.caseAt(func, @intCast(ci));
                    pred_count[c.target.index()] += 1;
                    unique_pred[c.target.index()] = bid;
                }
            },
            else => {},
        }
    }

    // Build `inst -> defining block` table for dominance verification.
    const inst_block = try gpa.alloc(BlockId, func.insts.items.len);
    defer gpa.free(inst_block);
    @memset(inst_block, .none);
    for (func.blocks.items, 0..) |*blk, bi| {
        const bid = BlockId.fromIndex(@intCast(bi));
        for (blk.params.items) |pid| inst_block[pid.index()] = bid;
        for (blk.insts.items) |iid| inst_block[iid.index()] = bid;
    }

    var t_args_buf: std.ArrayListUnmanaged(InstId) = .empty;
    defer t_args_buf.deinit(gpa);
    var f_args_buf: std.ArrayListUnmanaged(InstId) = .empty;
    defer f_args_buf.deinit(gpa);
    var merged_args: std.ArrayListUnmanaged(InstId) = .empty;
    defer merged_args.deinit(gpa);

    var changed = false;

    for (0..num_blocks) |bi| {
        const bid = BlockId.fromIndex(@intCast(bi));
        const blk_insts = func.blockConst(bid).insts.items;
        if (blk_insts.len == 0) continue;
        const term_id = blk_insts[blk_insts.len - 1];
        const term = func.instConst(term_id);
        if (term.op != .br_if) continue;

        const cond_id = term.data.br_if.cond;
        const br = func.getBrIf(term.data.br_if.payload);
        const then_bb = br.then_bb;
        const else_bb = br.else_bb;

        // Case 0: Same-target `br_if cond, target(then_args), target(else_args)` (e.g.
        // `lo = if (table[mid] < key) mid else lo;` in branchless binary search).
        //
        // Why: Both arms already target the same join block with zero side effects; keeping
        // a conditional branch forces unpredictable 50/50 branch mispredicts AND prevents
        // `mergeLinearBlocks` from fusing the join block into the loop body.
        // How: When 0 args differ, collapse straight to `jmp target(then_args)`. When 1..2
        // args differ and every differing param type is legal for `.select` on both x86_64
        // and AArch64, emit `.select` before the terminator and rewrite to `jmp target(...)`.
        if (then_bb == else_bb) {
            const target_params = func.blockConst(then_bb).params.items;
            const t_raw = func.extraInsts(br.then_args);
            const f_raw = func.extraInsts(br.else_args);
            if (t_raw.len == f_raw.len and t_raw.len == target_params.len) {
                var diff_count: usize = 0;
                var ok_types = true;
                for (t_raw, f_raw, target_params) |tv, fv, jp| {
                    if (tv != fv) {
                        diff_count += 1;
                        if (!isSameTargetSelectType(func.instConst(jp).ty)) {
                            ok_types = false;
                            break;
                        }
                    }
                }
                if (diff_count == 0) {
                    const mut_t = func.instPtr(term_id);
                    mut_t.op = .jmp;
                    mut_t.data = .{ .jmp = .{ .target = then_bb, .args = br.then_args } };
                    if (pred_count[then_bb.index()] > 1) pred_count[then_bb.index()] -= 1;
                    stats.if_converted += 1;
                    changed = true;
                    continue;
                }
                if (ok_types and diff_count <= 2) {
                    // Snapshot `t_raw` / `f_raw` before mutating `func.insts`/`func.extra`.
                    t_args_buf.clearRetainingCapacity();
                    try t_args_buf.appendSlice(gpa, t_raw);
                    f_args_buf.clearRetainingCapacity();
                    try f_args_buf.appendSlice(gpa, f_raw);
                    merged_args.clearRetainingCapacity();
                    for (t_args_buf.items, f_args_buf.items, target_params) |tv, fv, jp| {
                        if (tv == fv) {
                            try merged_args.append(gpa, tv);
                        } else {
                            const sel_ty = func.instConst(jp).ty;
                            const sel_id = InstId.fromIndex(@intCast(func.insts.items.len));
                            try func.insts.append(gpa, .{
                                .op = .select,
                                .ty = sel_ty,
                                .block = bid,
                                .data = .{ .select = .{ .cond = cond_id, .t = tv, .f = fv } },
                            });
                            const p_insts = &func.blockPtr(bid).insts;
                            try p_insts.insert(gpa, p_insts.items.len - 1, sel_id);
                            try merged_args.append(gpa, sel_id);
                        }
                    }
                    const new_args = try func.addInstList(gpa, merged_args.items);
                    const mut_t = func.instPtr(term_id);
                    mut_t.op = .jmp;
                    mut_t.data = .{ .jmp = .{ .target = then_bb, .args = new_args } };
                    if (pred_count[then_bb.index()] > 1) pred_count[then_bb.index()] -= 1;
                    stats.if_converted += 1;
                    changed = true;
                    continue;
                }
            }
            continue;
        }
        if (num_blocks < 3 or then_bb == bid or else_bb == bid) continue;

        // Collect guaranteed-dominating block chain for `bid`:
        // `{bid, single-pred ancestors..., bb0}`.
        var dom_chain: [8]BlockId = undefined;
        var dom_len: usize = 0;
        var cur = bid;
        while (dom_len < 7) {
            dom_chain[dom_len] = cur;
            dom_len += 1;
            if (cur.index() == 0) break;
            if (pred_count[cur.index()] != 1) break;
            const p = unique_pred[cur.index()];
            if (p == .none) break;
            var seen = false;
            for (dom_chain[0..dom_len]) |d| {
                if (d == p) {
                    seen = true;
                    break;
                }
            }
            if (seen) break;
            cur = p;
        }
        // Entry block bb0 dominates every reachable block.
        var has_bb0 = false;
        for (dom_chain[0..dom_len]) |d| {
            if (d.index() == 0) has_bb0 = true;
        }
        if (!has_bb0 and dom_len < 8) {
            dom_chain[dom_len] = BlockId.fromIndex(0);
            dom_len += 1;
        }
        const dom_slice = dom_chain[0..dom_len];

        // Case 1: Pure Diamond (`then_bb` and `else_bb` both pure 0..3 insts -> same `join_bb`).
        if (br.then_args.len == 0 and br.else_args.len == 0 and
            pred_count[then_bb.index()] == 1 and pred_count[else_bb.index()] == 1)
        {
            if (isPureIfConvArm(func, then_bb, inst_block, dom_slice)) |ta| {
                if (isPureIfConvArm(func, else_bb, inst_block, dom_slice)) |fa| {
                    if (ta.target == fa.target and ta.target != then_bb and ta.target != else_bb and
                        ta.args.len == fa.args.len and ta.args.len > 0 and ta.body_len + fa.body_len <= 4)
                    {
                        const join_params = func.blockConst(ta.target).params.items;
                        var diff_count: usize = 0;
                        var ok_types = true;
                        const t_raw = func.extraInsts(ta.args);
                        const f_raw = func.extraInsts(fa.args);
                        for (t_raw, f_raw, join_params) |tv, fv, jp| {
                            if (tv != fv) {
                                diff_count += 1;
                                if (!isCmovSelectableType(func.instConst(jp).ty)) {
                                    ok_types = false;
                                    break;
                                }
                            }
                        }
                        if (ok_types and diff_count >= 1 and diff_count <= 2) {
                            try clonePureArmBeforeTerm(gpa, func, bid, then_bb, ta.args, &t_args_buf);
                            try clonePureArmBeforeTerm(gpa, func, bid, else_bb, fa.args, &f_args_buf);
                            merged_args.clearRetainingCapacity();
                            for (t_args_buf.items, f_args_buf.items, join_params) |tv, fv, jp| {
                                if (tv == fv) {
                                    try merged_args.append(gpa, tv);
                                } else {
                                    const sel_ty = func.instConst(jp).ty;
                                    const sel_id = InstId.fromIndex(@intCast(func.insts.items.len));
                                    try func.insts.append(gpa, .{
                                        .op = .select,
                                        .ty = sel_ty,
                                        .block = bid,
                                        .data = .{ .select = .{ .cond = cond_id, .t = tv, .f = fv } },
                                    });
                                    const p_insts = &func.blockPtr(bid).insts;
                                    try p_insts.insert(gpa, p_insts.items.len - 1, sel_id);
                                    try merged_args.append(gpa, sel_id);
                                }
                            }
                            const new_args = try func.addInstList(gpa, merged_args.items);
                            const mut_t = func.instPtr(term_id);
                            mut_t.op = .jmp;
                            mut_t.data = .{ .jmp = .{ .target = ta.target, .args = new_args } };
                            stats.if_converted += 1;
                            changed = true;
                            continue;
                        }
                    }
                }
            }
        }

        // Case 2: Pure Triangle (`br_if c, arm_bb(), join_bb(other_args)` or swapped).
        inline for (.{ true, false }) |arm_is_then| {
            const arm_bb = if (arm_is_then) then_bb else else_bb;
            const join_bb = if (arm_is_then) else_bb else then_bb;
            const arm_edge_args = if (arm_is_then) br.then_args else br.else_args;
            const join_edge_args = if (arm_is_then) br.else_args else br.then_args;
            if (arm_edge_args.len == 0 and join_edge_args.len > 0) {
                if (isPureIfConvArm(func, arm_bb, inst_block, dom_slice)) |arm_info| {
                    if (arm_info.target == join_bb and arm_info.args.len == join_edge_args.len) {
                        const join_params = func.blockConst(join_bb).params.items;
                        const a_raw = func.extraInsts(arm_info.args);
                        const j_raw = func.extraInsts(join_edge_args);
                        var diff_count: usize = 0;
                        var ok_types = true;
                        for (a_raw, j_raw, join_params) |av, jv, jp| {
                            if (av != jv) {
                                diff_count += 1;
                                if (!isCmovSelectableType(func.instConst(jp).ty)) {
                                    ok_types = false;
                                    break;
                                }
                            }
                        }
                        if (ok_types and diff_count >= 1 and diff_count <= 2) {
                            // Copy `j_raw` before `func.insts`/`func.extra` mutates.
                            f_args_buf.clearRetainingCapacity();
                            try f_args_buf.appendSlice(gpa, j_raw);
                            try clonePureArmBeforeTerm(gpa, func, bid, arm_bb, arm_info.args, &t_args_buf);
                            merged_args.clearRetainingCapacity();
                            for (t_args_buf.items, f_args_buf.items, join_params) |av, jv, jp| {
                                if (av == jv) {
                                    try merged_args.append(gpa, av);
                                } else {
                                    const sel_ty = func.instConst(jp).ty;
                                    const sel_id = InstId.fromIndex(@intCast(func.insts.items.len));
                                    try func.insts.append(gpa, .{
                                        .op = .select,
                                        .ty = sel_ty,
                                        .block = bid,
                                        .data = .{ .select = .{
                                            .cond = cond_id,
                                            .t = if (arm_is_then) av else jv,
                                            .f = if (arm_is_then) jv else av,
                                        } },
                                    });
                                    const p_insts = &func.blockPtr(bid).insts;
                                    try p_insts.insert(gpa, p_insts.items.len - 1, sel_id);
                                    try merged_args.append(gpa, sel_id);
                                }
                            }
                            const new_args = try func.addInstList(gpa, merged_args.items);
                            const mut_t = func.instPtr(term_id);
                            mut_t.op = .jmp;
                            mut_t.data = .{ .jmp = .{ .target = join_bb, .args = new_args } };
                            stats.if_converted += 1;
                            changed = true;
                            break;
                        }
                    }
                }
            }
        }
    }

    return changed;
}

/// Lowers `std.mem.eqlBytes(p1, len1, p2, len2)` calls (tagged with `is_std_eql_bytes = true`
/// during AIR lowering) whose slice lengths have folded to constants after `mem2reg` +
/// `simplify_cfg` + `gvn`.
///
/// Why: `std.mem.sliceAsBytes` inserts a runtime `if (slice.len == 0)` diamond before calling
/// `mem.eqlBytes`, so `len1`/`len2` often start as `block_param`s during AIR lowering and only
/// become `iconst(N)` after the first `simplify_cfg` + `gvn` pass. Lowering `0 <= N <= 16`
/// (and mismatched constant lengths) here eliminates the out-of-line call, preserves UAV
/// relocations for `func_cache` soundness (no UAV bytes are read after `func_cache.computeKey`),
/// and unlocks leaf-frame elision and LICM in callers.
pub fn lowerConstEqlBytesCalls(gpa: Allocator, func: *Func) Allocator.Error!usize {
    var lowered: usize = 0;
    var replace: std.ArrayListUnmanaged(InstId) = .empty;
    defer replace.deinit(gpa);

    for (func.blocks.items, 0..) |*blk, bi| {
        if (blk.insts.items.len == 0) continue;
        const bid = BlockId.fromIndex(@intCast(bi));
        var pos: usize = 0;
        while (pos < blk.insts.items.len) {
            const cid = blk.insts.items[pos];
            const cinst = func.instConst(cid);
            if (cinst.op != .call or !cinst.data.call.flags.is_std_eql_bytes or cinst.ty != .i1) {
                pos += 1;
                continue;
            }
            const args = func.extraInsts(cinst.data.call.args);
            if (args.len != 4) {
                pos += 1;
                continue;
            }
            const len1_inst = func.instConst(args[1]);
            const len2_inst = func.instConst(args[3]);
            if (len1_inst.op != .iconst or len2_inst.op != .iconst) {
                pos += 1;
                continue;
            }
            const len1 = len1_inst.data.imm64;
            const len2 = len2_inst.data.imm64;
            if (len1 == len2 and len1 > 16) {
                pos += 1;
                continue;
            }

            const p1 = args[0];
            const p2 = args[2];
            const old_len = blk.insts.items.len;
            const eq_id: InstId = if (len1 != len2)
                try func.addIconst(gpa, bid, .i1, 0)
            else
                try ir.emitConstEqlBytes(func, gpa, bid, p1, p2, len1, null, null);

            // Re-fetch block pointer after `func` mutations and splice the newly appended
            // instructions directly into `pos` in place of the removed call.
            const mut_blk = func.blockPtr(bid);
            const new_count = mut_blk.insts.items.len - old_len;
            var tmp_buf: [16]InstId = undefined;
            std.debug.assert(new_count <= tmp_buf.len);
            @memcpy(tmp_buf[0..new_count], mut_blk.insts.items[old_len..]);
            mut_blk.insts.items.len = old_len;
            try mut_blk.insts.replaceRange(gpa, pos, 1, tmp_buf[0..new_count]);

            func.instPtr(cid).block = .none;
            if (replace.items.len < func.insts.items.len) {
                const start = replace.items.len;
                try replace.resize(gpa, func.insts.items.len);
                for (start..replace.items.len) |i| {
                    replace.items[i] = InstId.fromIndex(@intCast(i));
                }
            }
            replace.items[cid.index()] = eq_id;
            lowered += 1;
            pos += new_count;
        }
    }

    if (lowered > 0) {
        if (replace.items.len < func.insts.items.len) {
            const start = replace.items.len;
            try replace.resize(gpa, func.insts.items.len);
            for (start..replace.items.len) |i| {
                replace.items[i] = InstId.fromIndex(@intCast(i));
            }
        }
        for (func.blocks.items) |blk| {
            if (blk.insts.items.len == 0) continue;
            for (blk.insts.items) |iid| {
                rewriteOperands(func, iid, replace.items);
            }
        }
    }
    return lowered;
}

const TailRetKey = struct {
    kind: enum(u8) { void_ret, iconst, fconst, vzero },
    ty: ScalarType = .void,
    imm64: u64 = 0,
};

const TailRetInfo = struct {
    key: TailRetKey,
    /// True when the block's return value requires no external non-`bb0` definition
    /// (i.e. `ret void`, `ret` of a `bb0`-defined constant, or local `[const; ret const]`),
    /// so ANY predecessor in the function can safely jump to this block without violating SSA.
    self_contained: bool,
};

fn classifyTrivialRetBlock(func: *const Func, bb: BlockId) ?TailRetInfo {
    const blk = func.blockConst(bb);
    if (blk.params.items.len != 0) return null;
    if (blk.insts.items.len == 1) {
        const term = func.instConst(blk.insts.items[0]);
        if (term.op != .ret) return null;
        const vals = func.extraInsts(term.data.ret.vals);
        if (vals.len == 0) {
            return .{ .key = .{ .kind = .void_ret }, .self_contained = true };
        }
        if (vals.len == 1) {
            const vi = func.instConst(vals[0]);
            const sc = vi.block == BlockId.fromIndex(0);
            return switch (vi.op) {
                .iconst => .{ .key = .{ .kind = .iconst, .ty = vi.ty, .imm64 = vi.data.imm64 }, .self_contained = sc },
                .fconst => .{ .key = .{ .kind = .fconst, .ty = vi.ty, .imm64 = vi.data.imm64 }, .self_contained = sc },
                .vzero => .{ .key = .{ .kind = .vzero, .ty = vi.ty }, .self_contained = sc },
                else => null,
            };
        }
        return null;
    }
    if (blk.insts.items.len == 2) {
        const cid = blk.insts.items[0];
        const term = func.instConst(blk.insts.items[1]);
        if (term.op != .ret) return null;
        const vals = func.extraInsts(term.data.ret.vals);
        if (vals.len != 1 or vals[0] != cid) return null;
        const ci = func.instConst(cid);
        return switch (ci.op) {
            .iconst => .{ .key = .{ .kind = .iconst, .ty = ci.ty, .imm64 = ci.data.imm64 }, .self_contained = true },
            .fconst => .{ .key = .{ .kind = .fconst, .ty = ci.ty, .imm64 = ci.data.imm64 }, .self_contained = true },
            .vzero => .{ .key = .{ .kind = .vzero, .ty = ci.ty }, .self_contained = true },
            else => null,
        };
    }
    return null;
}

/// Tail-merges identical parameterless `ret void` or `ret <const>` blocks (e.g.
/// early-error `return 0` blocks in parsers/validators like `validateUtf8Count`)
/// into a single self-contained canonical return block, shrinking code size and
/// improving I-cache density.
///
/// Soundness: if the chosen canonical block referenced a constant defined in a
/// non-entry block (not `bb0`), a local clone of that constant is materialized
/// inside the canonical block before redirecting any predecessors, guaranteeing
/// strict SSA dominance regardless of which predecessors now branch to it.
fn tailMergeIdenticalReturnBlocks(gpa: Allocator, func: *Func, stats: *Stats) Allocator.Error!bool {
    const num_blocks = func.blocks.items.len;
    if (num_blocks <= 2) return false;

    const Group = struct {
        canon_bb: BlockId,
        self_contained: bool,
        count: u32,
    };

    var groups: std.AutoHashMapUnmanaged(TailRetKey, Group) = .empty;
    defer groups.deinit(gpa);

    const blk_keys = try gpa.alloc(?TailRetKey, num_blocks);
    defer gpa.free(blk_keys);
    @memset(blk_keys, null);

    var any_mergeable = false;
    for (1..num_blocks) |bi| {
        const bb = BlockId.fromIndex(@intCast(bi));
        const info = classifyTrivialRetBlock(func, bb) orelse continue;
        blk_keys[bi] = info.key;
        const gop = try groups.getOrPut(gpa, info.key);
        if (!gop.found_existing) {
            gop.value_ptr.* = .{
                .canon_bb = bb,
                .self_contained = info.self_contained,
                .count = 1,
            };
        } else {
            gop.value_ptr.count += 1;
            if (!gop.value_ptr.self_contained and info.self_contained) {
                gop.value_ptr.canon_bb = bb;
                gop.value_ptr.self_contained = true;
            }
            any_mergeable = true;
        }
    }
    if (!any_mergeable) return false;

    // Ensure every multi-block canonical target is self-contained before redirecting edges.
    var it = groups.iterator();
    while (it.next()) |entry| {
        if (entry.value_ptr.count < 2 or entry.value_ptr.self_contained) continue;
        const canon_bb = entry.value_ptr.canon_bb;
        const key = entry.key_ptr.*;
        const local_c: InstId = switch (key.kind) {
            .iconst => try func.addIconst(gpa, canon_bb, key.ty, key.imm64),
            .fconst => try func.appendInst(gpa, canon_bb, .fconst, key.ty, .{ .imm64 = key.imm64 }),
            .vzero => try func.appendInst(gpa, canon_bb, .vzero, key.ty, .{ .none = {} }),
            .void_ret => unreachable,
        };
        // Move `local_c` before the terminating `ret` and update `ret`'s operand to `local_c`.
        const cblk = func.blockPtr(canon_bb);
        const ret_id = cblk.insts.items[0];
        cblk.insts.items[0] = local_c;
        cblk.insts.items[1] = ret_id;
        const new_vals = try func.addInstList(gpa, &.{local_c});
        func.instPtr(ret_id).data.ret.vals = new_vals;
        entry.value_ptr.self_contained = true;
    }

    const redirect = try gpa.alloc(BlockId, num_blocks);
    defer gpa.free(redirect);
    @memset(redirect, .none);
    for (1..num_blocks) |bi| {
        const key = blk_keys[bi] orelse continue;
        const g = groups.get(key).?;
        if (g.count >= 2 and g.canon_bb.index() != bi) {
            redirect[bi] = g.canon_bb;
        }
    }

    var changed = false;
    for (0..num_blocks) |bi| {
        const blk = func.blockConst(BlockId.fromIndex(@intCast(bi)));
        if (blk.insts.items.len == 0) continue;
        const term_id = blk.insts.items[blk.insts.items.len - 1];
        const term = func.instConst(term_id);
        switch (term.op) {
            .jmp => {
                const dst = redirect[term.data.jmp.target.index()];
                if (dst != .none) {
                    func.instPtr(term_id).data.jmp.target = dst;
                    stats.returns_merged += 1;
                    changed = true;
                }
            },
            .br_if => {
                const payload = term.data.br_if.payload;
                const br = func.getBrIf(payload);
                const then_dst = redirect[br.then_bb.index()];
                if (then_dst != .none) {
                    func.extra.items[payload + 0] = @backingInt(then_dst);
                    stats.returns_merged += 1;
                    changed = true;
                }
                const else_dst = redirect[br.else_bb.index()];
                if (else_dst != .none) {
                    func.extra.items[payload + 3] = @backingInt(else_dst);
                    stats.returns_merged += 1;
                    changed = true;
                }
            },
            .br_table => {
                const payload = term.data.br_table.payload;
                const view = func.getBrTable(payload);
                const def_dst = redirect[view.default_bb.index()];
                if (def_dst != .none) {
                    func.extra.items[payload + 0] = @backingInt(def_dst);
                    stats.returns_merged += 1;
                    changed = true;
                }
                for (0..view.case_count) |ci| {
                    const base = payload + 4 + ci * 7;
                    const c_bb: BlockId = @fromBackingInt(func.extra.items[base + 4]);
                    const c_dst = redirect[c_bb.index()];
                    if (c_dst != .none) {
                        func.extra.items[base + 4] = @backingInt(c_dst);
                        stats.returns_merged += 1;
                        changed = true;
                    }
                }
            },
            else => {},
        }
    }
    return changed;
}
