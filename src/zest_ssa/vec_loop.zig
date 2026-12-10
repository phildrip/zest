//! Target-independent post-range SSA loop auto-vectorizer.
//!
//! Vectorizes canonical innermost counted loops (after `mem2reg` + `simplify_cfg`
//! + `gvn` + `range` + `licm` have eliminated redundant safety checks and hoisted
//! loop invariants) into target-independent `v128`/`v256` vector loops with a
//! clean scalar tail (reusing the original loop) and wrap-free runtime alias
//! guards for store loops.
//!
//! Supported patterns:
//!   1. Integer reductions (`add`, `bit_and`, `bit_or`, `bit_xor`) over `i8`..`i64`
//!      (1..4 reductions per loop, with up to 4x accumulator unrolling + 1x vector
//!      cleanup + original scalar tail). Float reductions are intentionally NOT
//!      vectorized to preserve strict IEEE-754 non-associativity.
//!   2. Contiguous elementwise map/store loops (`dst[i] = expr(a[i], b[i], k)`)
//!      over `i8`..`i64`, `f32`, `f64`, with an O(1) wrap-free runtime no-overlap
//!      guard for every distinct source pointer.

const std = @import("std");
const assert = std.debug.assert;
const Allocator = std.mem.Allocator;

const ir = @import("ir.zig");
const cfg_mod = @import("cfg.zig");
const licm = @import("licm.zig");

const Func = ir.Func;
const InstId = ir.InstId;
const BlockId = ir.BlockId;
const ScalarType = ir.ScalarType;
const Opcode = ir.Opcode;
const MemFlags = ir.MemFlags;
const VecElem = ir.VecElem;
const VecBinOp = ir.VecBinOp;
const VecRedOp = ir.VecRedOp;
const Cfg = cfg_mod.Cfg;
const LoopId = cfg_mod.LoopId;

pub const VecConfig = struct {
    /// Preferred vector register width in bytes: 0 = disabled, 16 = v128, 32 = v256.
    vec_bytes: u8 = 0,
    /// Unroll factor for single-reduction loops (1, 2, or 4).
    unroll_factor: u8 = 1,
    /// Target supports integer lane multiply for i16 (`pmullw`/`vpmullw`).
    has_int_mul_i16: bool = false,
    /// Target supports integer lane multiply for i32 (`pmulld`/`vpmulld`).
    has_int_mul_i32: bool = false,
    /// Target supports packed f32/f64 add/sub/mul.
    has_float_vec: bool = false,
};

pub const Stats = struct {
    loops_vectorized: u32 = 0,
    reductions_vectorized: u32 = 0,
    maps_vectorized: u32 = 0,
    alias_checks_elided: u32 = 0,

    pub fn changedAny(self: Stats) bool {
        return self.loops_vectorized > 0;
    }
};

const MAX_REDUCTIONS = 4;
const MAX_LOAD_BASES = 8;
const MAX_VISITED_LOADS = 16;
const MAX_EXPR_DEPTH = 16;

const UnitStrideAddr = struct {
    base: InstId,
    const_off: i32,
};

const ReductionInfo = struct {
    param_idx: u32,
    param_id: InstId,
    update_id: InstId,
    rhs_expr: InstId,
    op: Opcode,
    vec_bin_op: VecBinOp,
    vec_red_op: VecRedOp,
};

const LoopKind = enum {
    reduction,
    store_map,
};

const MatchedLoop = struct {
    header: BlockId,
    body: BlockId,
    iv_param_idx: u32,
    iv_id: InstId,
    limit_id: InstId,
    limit_in_header_const: ?u64,
    elem_ty: ScalarType,
    vec_elem: VecElem,
    elem_bytes: u32,
    elem_shift: u3,
    kind: LoopKind,
    reductions: [MAX_REDUCTIONS]ReductionInfo = undefined,
    num_reductions: u8 = 0,
    store_id: InstId = .none,
    store_val: InstId = .none,
    store_addr: UnitStrideAddr = .{ .base = .none, .const_off = 0 },
    load_bases: [MAX_LOAD_BASES]UnitStrideAddr = undefined,
    num_load_bases: u8 = 0,
    visited_loads: [MAX_VISITED_LOADS]InstId = undefined,
    num_visited_loads: u8 = 0,
};

pub fn run(gpa: Allocator, func: *Func, cfg: *const Cfg, vec_cfg: VecConfig) Allocator.Error!Stats {
    var stats: Stats = .{};
    if (vec_cfg.vec_bytes != 16 and vec_cfg.vec_bytes != 32) return stats;
    if (cfg.loops.len == 0) return stats;

    // Identify innermost loops (no other loop has this loop as parent).
    const is_innermost = try gpa.alloc(bool, cfg.loops.len);
    defer gpa.free(is_innermost);
    @memset(is_innermost, true);
    for (cfg.loops) |lp| {
        if (lp.parent != .none) {
            is_innermost[lp.parent.index()] = false;
        }
    }

    // Match candidates against the immutable original CFG first (innermost loops are
    // vertex-disjoint, so matching up front avoids stale CFG queries).
    var candidates: std.ArrayListUnmanaged(MatchedLoop) = .empty;
    defer candidates.deinit(gpa);

    var has_store_map = false;
    for (cfg.loops, 0..) |_, li| {
        if (!is_innermost[li]) continue;
        const lid = LoopId.fromIndex(@intCast(li));
        if (try matchInnerLoop(func, cfg, lid, vec_cfg)) |m| {
            if (m.kind == .store_map) has_store_map = true;
            try candidates.append(gpa, m);
        }
    }

    // Compute Core Zest alias analysis once on the pre-mutation CFG/IR when `func.zest_verified`
    // has store-map loops, allowing runtime overlap guards to be elided for statically disjoint
    // base objects (zero overhead and zero behavior change for plain Zig functions).
    var aa_opt: ?licm.AliasCtx = if (func.zest_verified and has_store_map)
        try licm.AliasCtx.compute(gpa, func, cfg)
    else
        null;
    defer if (aa_opt) |*aa| aa.deinit(gpa);
    const aa_ptr: ?*const licm.AliasCtx = if (aa_opt) |*aa| aa else null;

    for (candidates.items) |*cand| {
        try vectorizeLoop(gpa, func, cand, vec_cfg, aa_ptr, &stats);
        stats.loops_vectorized += 1;
        switch (cand.kind) {
            .reduction => stats.reductions_vectorized += 1,
            .store_map => stats.maps_vectorized += 1,
        }
    }

    return stats;
}

fn scalarToVecElem(ty: ScalarType) ?VecElem {
    return switch (ty) {
        .i8 => .i8,
        .i16 => .i16,
        .i32 => .i32,
        .i64 => .i64,
        .f32 => .f32,
        .f64 => .f64,
        else => null,
    };
}

fn elemShift(elem_bytes: u32) u3 {
    return switch (elem_bytes) {
        1 => 0,
        2 => 1,
        4 => 2,
        8 => 3,
        else => unreachable,
    };
}

fn reductionOps(op: Opcode) ?struct { bin: VecBinOp, red: VecRedOp } {
    return switch (op) {
        .add => .{ .bin = .add, .red = .add },
        .bit_and => .{ .bin = .bit_and, .red = .bit_and },
        .bit_or => .{ .bin = .bit_or, .red = .bit_or },
        .bit_xor => .{ .bin = .bit_xor, .red = .bit_xor },
        else => null,
    };
}

fn scalarBinToVecBin(op: Opcode, elem_ty: ScalarType, vec_cfg: VecConfig) ?VecBinOp {
    if (elem_ty.isFloat()) {
        if (!vec_cfg.has_float_vec) return null;
        return switch (op) {
            .fadd => .add,
            .fsub => .sub,
            .fmul => .mul,
            else => null,
        };
    }
    if (elem_ty.isInt() and elem_ty != .i1 and elem_ty != .i128) {
        return switch (op) {
            .add => .add,
            .sub => .sub,
            .mul => switch (elem_ty) {
                .i16 => if (vec_cfg.has_int_mul_i16) .mul else null,
                .i32 => if (vec_cfg.has_int_mul_i32) .mul else null,
                else => null,
            },
            .bit_and => .bit_and,
            .bit_or => .bit_or,
            .bit_xor => .bit_xor,
            else => null,
        };
    }
    return null;
}

fn isConstVal(func: *const Func, id: InstId, val: u64) bool {
    const inst = func.instConst(id);
    return inst.op == .iconst and inst.data.imm64 == val;
}

fn isOutsideLoop(func: *const Func, id: InstId, header: BlockId, body: BlockId) bool {
    const blk = func.instConst(id).block;
    return blk != header and blk != body;
}

fn matchUnitStrideAddr(
    func: *const Func,
    cfg: *const Cfg,
    header: BlockId,
    body: BlockId,
    iv: InstId,
    elem_bytes: u32,
    ptr_id: InstId,
    load_or_store_off: i32,
) ?UnitStrideAddr {
    const ptr_inst = func.instConst(ptr_id);
    if (ptr_inst.op != .ptr_add) return null;
    if (ptr_inst.block != body) return null;

    const base = ptr_inst.data.bin.a;
    const off_id = ptr_inst.data.bin.b;
    if (!isOutsideLoop(func, base, header, body)) return null;
    if (!cfg.dominates(func.instConst(base).block, header)) return null;

    const ok_stride: bool = blk: {
        if (elem_bytes == 1) {
            if (off_id == iv) break :blk true;
            const oi = func.instConst(off_id);
            if (oi.op == .shl and oi.data.bin.a == iv and isConstVal(func, oi.data.bin.b, 0)) break :blk true;
            if (oi.op == .mul and ((oi.data.bin.a == iv and isConstVal(func, oi.data.bin.b, 1)) or
                (oi.data.bin.b == iv and isConstVal(func, oi.data.bin.a, 1)))) break :blk true;
            break :blk false;
        }
        const oi = func.instConst(off_id);
        if (oi.block != body) break :blk false;
        const sh = elemShift(elem_bytes);
        if (oi.op == .shl and oi.data.bin.a == iv and isConstVal(func, oi.data.bin.b, sh)) break :blk true;
        if (oi.op == .mul and ((oi.data.bin.a == iv and isConstVal(func, oi.data.bin.b, elem_bytes)) or
            (oi.data.bin.b == iv and isConstVal(func, oi.data.bin.a, elem_bytes)))) break :blk true;
        break :blk false;
    };
    if (!ok_stride) return null;

    // Ensure adding max unroll offset (e.g. +128 bytes) cannot overflow i32.
    if (load_or_store_off > std.math.maxInt(i32) - 512 or load_or_store_off < std.math.minInt(i32) + 512) {
        return null;
    }

    return .{ .base = base, .const_off = load_or_store_off };
}

fn matchInnerLoop(
    func: *const Func,
    cfg: *const Cfg,
    lid: LoopId,
    vec_cfg: VecConfig,
) Allocator.Error!?MatchedLoop {
    const lp = cfg.loops[lid.index()];
    const lblocks = cfg.loopBlocks(lid);
    if (lblocks.len != 2) return null;

    const header = lp.header;
    if (header.index() == 0) return null;
    const body = if (lblocks[0] == header) lblocks[1] else lblocks[0];

    // Header must have >= 1 outside predecessor; body must have ONLY header as pred.
    const hdr_preds = cfg.preds(header);
    var outside_pred_count: usize = 0;
    var saw_backedge = false;
    for (hdr_preds) |p| {
        if (p == body) {
            saw_backedge = true;
        } else {
            outside_pred_count += 1;
        }
    }
    if (!saw_backedge or outside_pred_count == 0) return null;

    const body_preds = cfg.preds(body);
    if (body_preds.len != 1 or body_preds[0] != header) return null;

    const hdr_blk = func.blockConst(header);
    const body_blk = func.blockConst(body);
    if (body_blk.params.items.len != 0) return null;
    if (hdr_blk.params.items.len == 0 or hdr_blk.params.items.len > 1 + MAX_REDUCTIONS) return null;

    // Body terminator must be `jmp header(back_args...)`.
    const body_term_id = body_blk.terminator() orelse return null;
    const body_term = func.instConst(body_term_id);
    if (body_term.op != .jmp or body_term.data.jmp.target != header) return null;
    const back_args = func.extraInsts(body_term.data.jmp.args);
    if (back_args.len != hdr_blk.params.items.len) return null;

    // Header terminator must be `br_if cond, body()/exit(...)`.
    const hdr_term_id = hdr_blk.terminator() orelse return null;
    const hdr_term = func.instConst(hdr_term_id);
    if (hdr_term.op != .br_if) return null;
    const br = func.getBrIf(hdr_term.data.br_if.payload);
    const body_on_then: bool = if (br.then_bb == body and br.then_args.len == 0 and br.else_bb != body and br.else_bb != header)
        true
    else if (br.else_bb == body and br.else_args.len == 0 and br.then_bb != body and br.then_bb != header)
        false
    else
        return null;

    const cond_id = hdr_term.data.br_if.cond;
    const cond_inst = func.instConst(cond_id);
    if (cond_inst.op != .icmp or cond_inst.block != header) return null;

    // Identify `(iv, limit)` from unsigned loop bound compare.
    var iv_id: InstId = .none;
    var limit_id: InstId = .none;
    if (body_on_then) {
        switch (cond_inst.data.icmp.cond) {
            .ult => {
                iv_id = cond_inst.data.icmp.a;
                limit_id = cond_inst.data.icmp.b;
            },
            .ugt => {
                iv_id = cond_inst.data.icmp.b;
                limit_id = cond_inst.data.icmp.a;
            },
            else => return null,
        }
    } else {
        switch (cond_inst.data.icmp.cond) {
            .uge => {
                iv_id = cond_inst.data.icmp.a;
                limit_id = cond_inst.data.icmp.b;
            },
            .ule => {
                iv_id = cond_inst.data.icmp.b;
                limit_id = cond_inst.data.icmp.a;
            },
            else => return null,
        }
    }

    const ptr_int_ty = func.target.ptrIntType();
    if (func.instConst(iv_id).ty != ptr_int_ty) return null;

    var iv_param_idx: ?u32 = null;
    for (hdr_blk.params.items, 0..) |pid, pi| {
        if (pid == iv_id) {
            iv_param_idx = @intCast(pi);
            break;
        }
    }
    const iv_pidx = iv_param_idx orelse return null;

    // `limit` must either be defined outside `L` (dominating `header`) or be an `iconst` in `header`.
    var limit_in_header_const: ?u64 = null;
    const limit_inst = func.instConst(limit_id);
    if (limit_inst.block == body) return null;
    if (limit_inst.block == header) {
        if (limit_inst.op != .iconst) return null;
        limit_in_header_const = limit_inst.data.imm64;
    } else {
        if (!cfg.dominates(limit_inst.block, header)) return null;
    }

    // Header must contain ONLY `cond`, optional `limit` iconst, and `hdr_term`.
    for (hdr_blk.insts.items) |hi| {
        if (hi == hdr_term_id or hi == cond_id) continue;
        if (limit_in_header_const != null and hi == limit_id) continue;
        return null;
    }

    // Verify `iv_next = add iv, 1` in `body`.
    const iv_next_id = back_args[iv_pidx];
    const iv_next_inst = func.instConst(iv_next_id);
    if (iv_next_inst.block != body or iv_next_inst.op != .add or iv_next_inst.ty != ptr_int_ty) return null;
    const is_inc1 = (iv_next_inst.data.bin.a == iv_id and isConstVal(func, iv_next_inst.data.bin.b, 1)) or
        (iv_next_inst.data.bin.b == iv_id and isConstVal(func, iv_next_inst.data.bin.a, 1));
    if (!is_inc1) return null;

    // Verify NO instruction in `body` (or non-param instruction in `header`) is used outside `body`/`header`!
    {
        const ExtUseChecker = struct {
            func: *const Func,
            header: BlockId,
            body: BlockId,
            cur_blk: BlockId = .none,
            bad: bool = false,

            fn check(self: *@This(), used: InstId) error{}!void {
                if (self.bad or used == .none) return;
                const uinst = self.func.instConst(used);
                if (uinst.block == self.body and self.cur_blk != self.body) {
                    self.bad = true;
                }
                if (uinst.block == self.header and uinst.op != .block_param and self.cur_blk != self.header) {
                    self.bad = true;
                }
            }
        };
        var chk: ExtUseChecker = .{ .func = func, .header = header, .body = body };
        for (func.blocks.items, 0..) |*blk, bi| {
            chk.cur_blk = BlockId.fromIndex(@intCast(bi));
            for (blk.insts.items) |iid| {
                func.forEachOperand(func.instConst(iid), &chk, error{}, ExtUseChecker.check) catch unreachable;
                if (chk.bad) return null;
            }
        }
    }

    // Scan `body` for disallowed side-effects, loads, stores.
    var store_id: InstId = .none;
    var store_pos: ?usize = null;
    var last_load_pos: ?usize = null;
    var body_load_count: usize = 0;
    for (body_blk.insts.items, 0..) |iid, pos| {
        const inst = func.instConst(iid);
        switch (inst.op) {
            .jmp => {},
            .load => {
                if (inst.data.load.flags.is_volatile or inst.data.load.flags.is_atomic) return null;
                last_load_pos = pos;
                body_load_count += 1;
            },
            .store => {
                if (inst.data.store.flags.is_volatile or inst.data.store.flags.is_atomic) return null;
                if (store_id != .none) return null; // at most 1 store
                store_id = iid;
                store_pos = pos;
            },
            .call, .call_indirect, .call_ret2, .memcpy, .memmove, .memset, .div_u, .div_s, .rem_u, .rem_s, .trap, .unreach, .br_if, .br_table, .ret => return null,
            else => {
                if (inst.op.hasSideEffects()) return null;
            },
        }
    }

    // If there's a store, every load must precede it (no post-store loads).
    if (store_pos) |sp| {
        if (last_load_pos) |lp_pos| {
            if (lp_pos > sp) return null;
        }
    }

    var matched: MatchedLoop = .{
        .header = header,
        .body = body,
        .iv_param_idx = iv_pidx,
        .iv_id = iv_id,
        .limit_id = limit_id,
        .limit_in_header_const = limit_in_header_const,
        .elem_ty = .void,
        .vec_elem = .i64,
        .elem_bytes = 0,
        .elem_shift = 0,
        .kind = if (store_id != .none) .store_map else .reduction,
    };

    if (store_id != .none) {
        // Pure elementwise map/store loop: must have NO extra header params besides `iv`.
        if (hdr_blk.params.items.len != 1) return null;
        const st_inst = func.instConst(store_id);
        const val_id = st_inst.data.store.val;
        const elem_ty = func.instConst(val_id).ty;
        const vec_elem = scalarToVecElem(elem_ty) orelse return null;
        const eb = vec_elem.byteSize();
        if (vec_cfg.vec_bytes / eb < 2) return null;

        const dst_addr = matchUnitStrideAddr(func, cfg, header, body, iv_id, eb, st_inst.data.store.ptr, st_inst.data.store.off) orelse return null;
        matched.elem_ty = elem_ty;
        matched.vec_elem = vec_elem;
        matched.elem_bytes = eb;
        matched.elem_shift = elemShift(eb);
        matched.store_id = store_id;
        matched.store_val = val_id;
        matched.store_addr = dst_addr;

        if (!validateVecExpr(func, cfg, &matched, val_id, vec_cfg, 0)) return null;
        // Every `.load` in `body` must be consumed by `store_val` (never drop a dead faulting load).
        if (matched.num_visited_loads != body_load_count) return null;
        return matched;
    }

    // Pure reduction loop: must have 1..MAX_REDUCTIONS accumulators (and all other header params).
    const num_reds = hdr_blk.params.items.len - 1;
    if (num_reds == 0 or num_reds > MAX_REDUCTIONS) return null;

    var elem_ty: ScalarType = .void;
    for (hdr_blk.params.items, 0..) |pid, pi| {
        if (pi == iv_pidx) continue;
        const p_ty = func.instConst(pid).ty;
        // STRICT IEEE-754 SAFETY: never auto-vectorize float reductions!
        if (!p_ty.isInt() or p_ty == .i1 or p_ty == .i128) return null;
        if (elem_ty == .void) {
            elem_ty = p_ty;
        } else if (elem_ty != p_ty) {
            return null;
        }

        const upd_id = back_args[pi];
        const upd = func.instConst(upd_id);
        if (upd.block != body or upd.ty != p_ty) return null;
        const rops = reductionOps(upd.op) orelse return null;

        const rhs_expr: InstId = if (upd.data.bin.a == pid and upd.data.bin.b != pid)
            upd.data.bin.b
        else if (upd.data.bin.b == pid and upd.data.bin.a != pid)
            upd.data.bin.a
        else
            return null;

        // `pid` must ONLY be used inside `body` by `upd_id`!
        const ParamUseCheck = struct {
            target: InstId,
            allowed_inst: InstId,
            cur_inst: InstId = .none,
            bad: bool = false,

            fn check(self: *@This(), used: InstId) error{}!void {
                if (used == self.target and self.cur_inst != self.allowed_inst) {
                    self.bad = true;
                }
            }
        };
        var puc: ParamUseCheck = .{ .target = pid, .allowed_inst = upd_id };
        for (body_blk.insts.items) |bi| {
            puc.cur_inst = bi;
            func.forEachOperand(func.instConst(bi), &puc, error{}, ParamUseCheck.check) catch unreachable;
            if (puc.bad) return null;
        }

        matched.reductions[matched.num_reductions] = .{
            .param_idx = @intCast(pi),
            .param_id = pid,
            .update_id = upd_id,
            .rhs_expr = rhs_expr,
            .op = upd.op,
            .vec_bin_op = rops.bin,
            .vec_red_op = rops.red,
        };
        matched.num_reductions += 1;
    }

    const vec_elem = scalarToVecElem(elem_ty) orelse return null;
    const eb = vec_elem.byteSize();
    if (vec_cfg.vec_bytes / eb < 2) return null;
    matched.elem_ty = elem_ty;
    matched.vec_elem = vec_elem;
    matched.elem_bytes = eb;
    matched.elem_shift = elemShift(eb);

    for (matched.reductions[0..matched.num_reductions]) |r| {
        if (!validateVecExpr(func, cfg, &matched, r.rhs_expr, vec_cfg, 0)) return null;
    }
    // Require at least one contiguous vector load in a reduction, and every `.load` in
    // `body` must be consumed by a reduction RHS (never drop a dead faulting load).
    if (matched.num_load_bases == 0) return null;
    if (matched.num_visited_loads != body_load_count) return null;

    return matched;
}

fn validateVecExpr(
    func: *const Func,
    cfg: *const Cfg,
    m: *MatchedLoop,
    expr_id: InstId,
    vec_cfg: VecConfig,
    depth: u32,
) bool {
    if (depth >= MAX_EXPR_DEPTH) return false;
    const inst = func.instConst(expr_id).*;
    if (inst.ty != m.elem_ty) return false;

    // Loop-invariant scalar defined outside loop -> splat!
    if (isOutsideLoop(func, expr_id, m.header, m.body)) {
        return cfg.dominates(inst.block, m.header);
    }

    // Never allow header params (IV or reduction accumulators) inside the RHS expression.
    if (inst.block == m.header) return false;

    switch (inst.op) {
        .iconst, .fconst => return true,
        .load => {
            if (inst.data.load.flags.is_volatile or inst.data.load.flags.is_atomic) return false;
            const addr = matchUnitStrideAddr(
                func,
                cfg,
                m.header,
                m.body,
                m.iv_id,
                m.elem_bytes,
                inst.data.load.ptr,
                inst.data.load.off,
            ) orelse return false;
            // Record unique visited load `InstId` so we verify zero dead loads exist in `body`.
            var load_seen = false;
            for (m.visited_loads[0..m.num_visited_loads]) |vid| {
                if (vid == expr_id) {
                    load_seen = true;
                    break;
                }
            }
            if (!load_seen) {
                if (m.num_visited_loads >= MAX_VISITED_LOADS) return false;
                m.visited_loads[m.num_visited_loads] = expr_id;
                m.num_visited_loads += 1;
            }
            // Record unique `(base, const_off)` for alias checking.
            var found = false;
            for (m.load_bases[0..m.num_load_bases]) |lb| {
                if (lb.base == addr.base and lb.const_off == addr.const_off) {
                    found = true;
                    break;
                }
            }
            if (!found) {
                if (m.num_load_bases >= MAX_LOAD_BASES) return false;
                m.load_bases[m.num_load_bases] = addr;
                m.num_load_bases += 1;
            }
            return true;
        },
        .add, .sub, .mul, .bit_and, .bit_or, .bit_xor, .fadd, .fsub, .fmul => {
            if (scalarBinToVecBin(inst.op, m.elem_ty, vec_cfg) == null) return false;
            return validateVecExpr(func, cfg, m, inst.data.bin.a, vec_cfg, depth + 1) and
                validateVecExpr(func, cfg, m, inst.data.bin.b, vec_cfg, depth + 1);
        },
        else => return false,
    }
}

fn redirectOutsidePreds(
    func: *Func,
    header: BlockId,
    body: BlockId,
    new_target: BlockId,
) void {
    for (func.blocks.items, 0..) |*blk, bi| {
        const bid = BlockId.fromIndex(@intCast(bi));
        if (bid == body or bid == new_target) continue;
        const tid = blk.terminator() orelse continue;
        const term = func.instPtr(tid);
        switch (term.op) {
            .jmp => {
                if (term.data.jmp.target == header) {
                    term.data.jmp.target = new_target;
                }
            },
            .br_if => {
                const payload = term.data.br_if.payload;
                var br = func.getBrIf(payload);
                var changed = false;
                if (br.then_bb == header) {
                    br.then_bb = new_target;
                    changed = true;
                }
                if (br.else_bb == header) {
                    br.else_bb = new_target;
                    changed = true;
                }
                if (changed) {
                    func.extra.items[payload + 0] = @backingInt(br.then_bb);
                    func.extra.items[payload + 3] = @backingInt(br.else_bb);
                }
            },
            .br_table => {
                const payload = term.data.br_table.payload;
                const num_cases = func.extra.items[payload + 3];
                if (@as(BlockId, @fromBackingInt(func.extra.items[payload + 0])) == header) {
                    func.extra.items[payload + 0] = @backingInt(new_target);
                }
                var ci: u32 = 0;
                while (ci < num_cases) : (ci += 1) {
                    const base = payload + 4 + ci * 7;
                    if (@as(BlockId, @fromBackingInt(func.extra.items[base + 4])) == header) {
                        func.extra.items[base + 4] = @backingInt(new_target);
                    }
                }
            },
            else => {},
        }
    }
}

const SplatCache = std.AutoHashMapUnmanaged(InstId, InstId);

fn emitSplatInPre(
    gpa: Allocator,
    func: *Func,
    pre_bb: BlockId,
    cache: *SplatCache,
    scalar_id: InstId,
    vec_ty: ScalarType,
    vec_elem: VecElem,
    header: BlockId,
    body: BlockId,
) Allocator.Error!InstId {
    if (cache.get(scalar_id)) |existing| return existing;
    const sinst = func.instConst(scalar_id).*;
    const src_scalar: InstId = if (isOutsideLoop(func, scalar_id, header, body))
        scalar_id
    else switch (sinst.op) {
        .iconst => try func.addIconst(gpa, pre_bb, sinst.ty, sinst.data.imm64),
        .fconst => try func.appendInst(gpa, pre_bb, .fconst, sinst.ty, .{ .imm64 = sinst.data.imm64 }),
        else => unreachable,
    };
    const sp = try func.appendInst(gpa, pre_bb, .vsplat, vec_ty, .{
        .vsplat = .{ .elem = vec_elem, .a = src_scalar },
    });
    try cache.put(gpa, scalar_id, sp);
    return sp;
}

fn collectSplats(
    gpa: Allocator,
    func: *Func,
    pre_bb: BlockId,
    cache: *SplatCache,
    m: *const MatchedLoop,
    expr_id: InstId,
    vec_ty: ScalarType,
    vec_cfg: VecConfig,
) Allocator.Error!void {
    const inst = func.instConst(expr_id).*;
    if (isOutsideLoop(func, expr_id, m.header, m.body) or inst.op == .iconst or inst.op == .fconst) {
        _ = try emitSplatInPre(gpa, func, pre_bb, cache, expr_id, vec_ty, m.vec_elem, m.header, m.body);
        return;
    }
    switch (inst.op) {
        .load => {},
        .add, .sub, .mul, .bit_and, .bit_or, .bit_xor, .fadd, .fsub, .fmul => {
            assert(scalarBinToVecBin(inst.op, m.elem_ty, vec_cfg) != null);
            try collectSplats(gpa, func, pre_bb, cache, m, inst.data.bin.a, vec_ty, vec_cfg);
            try collectSplats(gpa, func, pre_bb, cache, m, inst.data.bin.b, vec_ty, vec_cfg);
        },
        else => unreachable,
    }
}

const BasePtrCache = std.AutoHashMapUnmanaged(InstId, InstId);

fn getLoopBasePtr(
    gpa: Allocator,
    func: *Func,
    loop_bb: BlockId,
    cache: *BasePtrCache,
    base_ptr: InstId,
    iv_byte_off: InstId,
) Allocator.Error!InstId {
    if (cache.get(base_ptr)) |p| return p;
    const p = try func.appendInst(gpa, loop_bb, .ptr_add, .ptr, .{
        .bin = .{ .a = base_ptr, .b = iv_byte_off },
    });
    try cache.put(gpa, base_ptr, p);
    return p;
}

fn emitVecExpr(
    gpa: Allocator,
    func: *Func,
    loop_bb: BlockId,
    m: *const MatchedLoop,
    expr_id: InstId,
    vec_ty: ScalarType,
    vec_cfg: VecConfig,
    splat_cache: *const SplatCache,
    base_cache: *BasePtrCache,
    iv_byte_off: InstId,
    lane_byte_disp: i32,
) Allocator.Error!InstId {
    const inst = func.instConst(expr_id).*;
    if (isOutsideLoop(func, expr_id, m.header, m.body) or inst.op == .iconst or inst.op == .fconst) {
        return splat_cache.get(expr_id).?;
    }
    switch (inst.op) {
        .load => {
            // `inst.data.load.ptr` is `ptr_add(base, off_inst)`.
            const ptr_inst = func.instConst(inst.data.load.ptr);
            const base = ptr_inst.data.bin.a;
            const elem_ptr = try getLoopBasePtr(gpa, func, loop_bb, base_cache, base, iv_byte_off);
            const total_off: i32 = inst.data.load.off + lane_byte_disp;
            return try func.appendInst(gpa, loop_bb, .load, vec_ty, .{
                .load = .{ .ptr = elem_ptr, .off = total_off, .flags = MemFlags.fromAlign(1) },
            });
        },
        .add, .sub, .mul, .bit_and, .bit_or, .bit_xor, .fadd, .fsub, .fmul => {
            const vop = scalarBinToVecBin(inst.op, m.elem_ty, vec_cfg).?;
            const va = try emitVecExpr(gpa, func, loop_bb, m, inst.data.bin.a, vec_ty, vec_cfg, splat_cache, base_cache, iv_byte_off, lane_byte_disp);
            const vb = try emitVecExpr(gpa, func, loop_bb, m, inst.data.bin.b, vec_ty, vec_cfg, splat_cache, base_cache, iv_byte_off, lane_byte_disp);
            return try func.appendInst(gpa, loop_bb, .vbin, vec_ty, .{
                .vbin = .{ .op = vop, .elem = m.vec_elem, .a = va, .b = vb },
            });
        },
        else => unreachable,
    }
}

fn emitInitVecAcc(
    gpa: Allocator,
    func: *Func,
    bb: BlockId,
    vec_ty: ScalarType,
    m: *const MatchedLoop,
    red: ReductionInfo,
) Allocator.Error!InstId {
    if (red.vec_red_op == .bit_and) {
        const all_ones: u64 = switch (m.elem_ty) {
            .i8 => 0xff,
            .i16 => 0xffff,
            .i32 => 0xffff_ffff,
            .i64 => 0xffff_ffff_ffff_ffff,
            else => unreachable,
        };
        const c_ones = try func.addIconst(gpa, bb, m.elem_ty, all_ones);
        return try func.appendInst(gpa, bb, .vsplat, vec_ty, .{
            .vsplat = .{ .elem = m.vec_elem, .a = c_ones },
        });
    }
    return try func.appendInst(gpa, bb, .vzero, vec_ty, .{ .none = {} });
}

fn emitVecLoopStage(
    gpa: Allocator,
    func: *Func,
    m: *const MatchedLoop,
    vec_ty: ScalarType,
    vec_bytes: u32,
    lanes: u32,
    uf: u32,
    vec_cfg: VecConfig,
    splat_cache: *const SplatCache,
    init_bb: BlockId,
    next_target: BlockId,
    iv_in: InstId,
    limit_val: InstId,
    rem_in: InstId,
    in_hdr_args: []const InstId,
) Allocator.Error!void {
    const ptr_int_ty = func.target.ptrIntType();
    const step: u64 = @as(u64, lanes) * @as(u64, uf);
    assert(std.math.isPowerOfTwo(step));
    const ptr_mask: u64 = if (ptr_int_ty == .i64) std.math.maxInt(u64) else std.math.maxInt(u32);
    const mask_imm: u64 = (~(step - 1)) & ptr_mask;

    const c_mask = try func.addIconst(gpa, init_bb, ptr_int_ty, mask_imm);
    const vec_trips = try func.appendInst(gpa, init_bb, .bit_and, ptr_int_ty, .{ .bin = .{ .a = rem_in, .b = c_mask } });
    const vec_end = try func.appendInst(gpa, init_bb, .add, ptr_int_ty, .{ .bin = .{ .a = iv_in, .b = vec_trips } });
    const c_step = try func.addIconst(gpa, init_bb, ptr_int_ty, step);
    const c_shift: InstId = if (m.elem_shift > 0)
        try func.addIconst(gpa, init_bb, ptr_int_ty, m.elem_shift)
    else
        .none;

    const loop_bb = try func.addBlock(gpa);
    const exit_bb = try func.addBlock(gpa);

    // Block params of `loop_bb`: `[v_iv, v_acc(r=0,u=0), ..., v_acc(r=R-1,u=uf-1)]`.
    var init_args: std.ArrayListUnmanaged(InstId) = .empty;
    defer init_args.deinit(gpa);
    try init_args.append(gpa, iv_in);

    const v_iv = try func.addBlockParam(gpa, loop_bb, ptr_int_ty);
    var v_acc_params: [MAX_REDUCTIONS * 4]InstId = undefined;
    const total_vaccs: usize = @as(usize, m.num_reductions) * @as(usize, uf);
    if (m.kind == .reduction) {
        var idx: usize = 0;
        for (m.reductions[0..m.num_reductions]) |red| {
            const init_vec = try emitInitVecAcc(gpa, func, init_bb, vec_ty, m, red);
            var u: u32 = 0;
            while (u < uf) : (u += 1) {
                try init_args.append(gpa, init_vec);
                v_acc_params[idx] = try func.addBlockParam(gpa, loop_bb, vec_ty);
                idx += 1;
            }
        }
    }
    _ = try func.addJmp(gpa, init_bb, loop_bb, init_args.items);

    // Inside `loop_bb`:
    const iv_byte_off: InstId = if (m.elem_shift > 0)
        try func.appendInst(gpa, loop_bb, .shl, ptr_int_ty, .{ .bin = .{ .a = v_iv, .b = c_shift } })
    else
        v_iv;

    var base_cache: BasePtrCache = .empty;
    defer base_cache.deinit(gpa);

    var v_acc_nexts: [MAX_REDUCTIONS * 4]InstId = undefined;
    var u: u32 = 0;
    while (u < uf) : (u += 1) {
        const lane_disp: i32 = @intCast(u * vec_bytes);
        switch (m.kind) {
            .reduction => {
                for (m.reductions[0..m.num_reductions], 0..) |red, ri| {
                    const slot = ri * @as(usize, uf) + u;
                    const vrhs = try emitVecExpr(gpa, func, loop_bb, m, red.rhs_expr, vec_ty, vec_cfg, splat_cache, &base_cache, iv_byte_off, lane_disp);
                    v_acc_nexts[slot] = try func.appendInst(gpa, loop_bb, .vbin, vec_ty, .{
                        .vbin = .{ .op = red.vec_bin_op, .elem = m.vec_elem, .a = v_acc_params[slot], .b = vrhs },
                    });
                }
            },
            .store_map => {
                const vval = try emitVecExpr(gpa, func, loop_bb, m, m.store_val, vec_ty, vec_cfg, splat_cache, &base_cache, iv_byte_off, lane_disp);
                const dst_ptr = try getLoopBasePtr(gpa, func, loop_bb, &base_cache, m.store_addr.base, iv_byte_off);
                const total_off: i32 = m.store_addr.const_off + lane_disp;
                _ = try func.appendInst(gpa, loop_bb, .store, .void, .{
                    .store = .{ .ptr = dst_ptr, .val = vval, .off = total_off, .flags = MemFlags.fromAlign(1) },
                });
            },
        }
    }

    const v_iv_next = try func.appendInst(gpa, loop_bb, .add, ptr_int_ty, .{ .bin = .{ .a = v_iv, .b = c_step } });
    const v_cont = try func.appendInst(gpa, loop_bb, .icmp, .i1, .{ .icmp = .{ .cond = .ult, .a = v_iv_next, .b = vec_end } });

    var back_args: std.ArrayListUnmanaged(InstId) = .empty;
    defer back_args.deinit(gpa);
    try back_args.append(gpa, v_iv_next);
    for (v_acc_nexts[0..total_vaccs]) |va| {
        try back_args.append(gpa, va);
    }
    _ = try func.addBrIf(gpa, loop_bb, v_cont, loop_bb, back_args.items, exit_bb, &.{});

    // Inside `exit_bb`: combine unrolled vector accumulators, horizontally reduce, combine with `in_hdr_args`, jump to `next_target`.
    var exit_hdr_args: [1 + MAX_REDUCTIONS]InstId = undefined;
    const num_hdr_params = in_hdr_args.len;
    @memcpy(exit_hdr_args[0..num_hdr_params], in_hdr_args);
    exit_hdr_args[m.iv_param_idx] = v_iv_next;

    if (m.kind == .reduction) {
        for (m.reductions[0..m.num_reductions], 0..) |red, ri| {
            const base_slot = ri * @as(usize, uf);
            var combined = v_acc_nexts[base_slot];
            if (uf == 4) {
                const v01 = try func.appendInst(gpa, exit_bb, .vbin, vec_ty, .{
                    .vbin = .{ .op = red.vec_bin_op, .elem = m.vec_elem, .a = v_acc_nexts[base_slot + 0], .b = v_acc_nexts[base_slot + 1] },
                });
                const v23 = try func.appendInst(gpa, exit_bb, .vbin, vec_ty, .{
                    .vbin = .{ .op = red.vec_bin_op, .elem = m.vec_elem, .a = v_acc_nexts[base_slot + 2], .b = v_acc_nexts[base_slot + 3] },
                });
                combined = try func.appendInst(gpa, exit_bb, .vbin, vec_ty, .{
                    .vbin = .{ .op = red.vec_bin_op, .elem = m.vec_elem, .a = v01, .b = v23 },
                });
            } else {
                var k: u32 = 1;
                while (k < uf) : (k += 1) {
                    combined = try func.appendInst(gpa, exit_bb, .vbin, vec_ty, .{
                        .vbin = .{ .op = red.vec_bin_op, .elem = m.vec_elem, .a = combined, .b = v_acc_nexts[base_slot + k] },
                    });
                }
            }
            const hred = try func.appendInst(gpa, exit_bb, .vreduce, m.elem_ty, .{
                .vred = .{ .op = red.vec_red_op, .elem = m.vec_elem, .a = combined },
            });
            const acc_merged = try func.appendInst(gpa, exit_bb, red.op, m.elem_ty, .{
                .bin = .{ .a = in_hdr_args[red.param_idx], .b = hred },
            });
            exit_hdr_args[red.param_idx] = acc_merged;
        }
    }

    _ = limit_val;
    _ = try func.addJmp(gpa, exit_bb, next_target, exit_hdr_args[0..num_hdr_params]);
}

/// Returns true iff `store_base` and `load_base` derive from statically disjoint underlying
/// memory objects across ALL loop offsets and trip counts (so no runtime overlap guard is needed).
///
/// Why the explicit `!oa.base.eql(ob.base)` check is mandatory: two accesses sharing the same
/// base object at different constant offsets (e.g. `dst[i] = dst[i + 1] + 1`) are disjoint for a
/// single element but overlap across iterations and MUST keep the runtime overlap guard.
fn isStoreLoadPairDisjoint(aa: *const licm.AliasCtx, store_base: InstId, load_base: InstId) bool {
    if (store_base.index() >= aa.origins.len or load_base.index() >= aa.origins.len) return false;
    const oa = aa.origins[store_base.index()];
    const ob = aa.origins[load_base.index()];
    if (oa.base.eql(ob.base)) return false;
    if (aa.isConstRoPtr(load_base)) return true;
    return !aa.mayAlias(store_base, 0, 1, load_base, 0, 1);
}

fn vectorizeLoop(
    gpa: Allocator,
    func: *Func,
    m: *const MatchedLoop,
    vec_cfg: VecConfig,
    aa_opt: ?*const licm.AliasCtx,
    stats: *Stats,
) Allocator.Error!void {
    const ptr_int_ty = func.target.ptrIntType();
    const vec_bytes: u32 = vec_cfg.vec_bytes;
    const vec_ty: ScalarType = if (vec_bytes == 32) .v256 else .v128;
    const lanes: u32 = vec_bytes / m.elem_bytes;
    assert(lanes >= 2 and std.math.isPowerOfTwo(lanes));

    // Choose unroll factor carefully to avoid FP register spills.
    const cfg_uf: u32 = switch (vec_cfg.unroll_factor) {
        4 => 4,
        2 => 2,
        else => 1,
    };
    const uf: u32 = switch (m.kind) {
        .reduction => if (m.num_reductions == 1)
            cfg_uf
        else if (m.num_reductions == 2)
            @min(cfg_uf, 2)
        else
            1,
        .store_map => if (m.num_load_bases <= 2) @min(cfg_uf, 2) else 1,
    };

    // Snapshot original header param types before adding blocks (realloc-safe!).
    var hdr_param_tys: [1 + MAX_REDUCTIONS]ScalarType = undefined;
    const num_hdr_params = func.blockConst(m.header).params.items.len;
    for (func.blockConst(m.header).params.items, 0..) |pid, pi| {
        hdr_param_tys[pi] = func.instConst(pid).ty;
    }

    // 1. Create `vec_entry` with the exact same params as `header` and redirect outside preds.
    const vec_entry = try func.addBlock(gpa);
    var entry_params: [1 + MAX_REDUCTIONS]InstId = undefined;
    for (0..num_hdr_params) |pi| {
        entry_params[pi] = try func.addBlockParam(gpa, vec_entry, hdr_param_tys[pi]);
    }
    redirectOutsidePreds(func, m.header, m.body, vec_entry);

    const iv_in = entry_params[m.iv_param_idx];
    const limit_val: InstId = if (m.limit_in_header_const) |imm|
        try func.addIconst(gpa, vec_entry, ptr_int_ty, imm)
    else
        m.limit_id;

    // 2. `vec_entry`: guard `iv_in < limit_val` so `rem = limit_val - iv_in` never underflows.
    const vec_check = try func.addBlock(gpa);
    const has_trips = try func.appendInst(gpa, vec_entry, .icmp, .i1, .{
        .icmp = .{ .cond = .ult, .a = iv_in, .b = limit_val },
    });
    _ = try func.addBrIf(gpa, vec_entry, has_trips, vec_check, &.{}, m.header, entry_params[0..num_hdr_params]);

    // 3. `vec_check`: check `rem >= lanes` (plus wrap-free alias check for store loops).
    const vec_pre = try func.addBlock(gpa);
    const rem = try func.appendInst(gpa, vec_check, .sub, ptr_int_ty, .{ .bin = .{ .a = limit_val, .b = iv_in } });
    const c_lanes = try func.addIconst(gpa, vec_check, ptr_int_ty, lanes);
    var go_vec = try func.appendInst(gpa, vec_check, .icmp, .i1, .{ .icmp = .{ .cond = .uge, .a = rem, .b = c_lanes } });

    if (m.kind == .store_map and m.num_load_bases > 0) {
        // Check if any source differs statically from `(dst_base, dst_const_off)` and is NOT
        // statically proven base-disjoint by Core Zest alias metadata.
        var need_alias_check = false;
        for (m.load_bases[0..m.num_load_bases]) |lb| {
            if (lb.base == m.store_addr.base and lb.const_off == m.store_addr.const_off) continue;
            if (aa_opt) |aa| {
                if (isStoreLoadPairDisjoint(aa, m.store_addr.base, lb.base)) {
                    stats.alias_checks_elided += 1;
                    continue;
                }
            }
            need_alias_check = true;
        }
        if (need_alias_check) {
            // Bound `rem <= max_safe_trips` so `byte_len = rem * elem_bytes` cannot overflow or exceed 2^60.
            const max_trips: u64 = if (ptr_int_ty == .i64) (@as(u64, 1) << 56) else (@as(u64, 1) << 28);
            const c_max = try func.addIconst(gpa, vec_check, ptr_int_ty, max_trips);
            const safe_len = try func.appendInst(gpa, vec_check, .icmp, .i1, .{ .icmp = .{ .cond = .ule, .a = rem, .b = c_max } });
            go_vec = try func.appendInst(gpa, vec_check, .bit_and, .i1, .{ .bin = .{ .a = go_vec, .b = safe_len } });

            const c_sh: InstId = if (m.elem_shift > 0)
                try func.addIconst(gpa, vec_check, ptr_int_ty, m.elem_shift)
            else
                .none;
            const byte_len: InstId = if (m.elem_shift > 0)
                try func.appendInst(gpa, vec_check, .shl, ptr_int_ty, .{ .bin = .{ .a = rem, .b = c_sh } })
            else
                rem;
            const iv_bytes: InstId = if (m.elem_shift > 0)
                try func.appendInst(gpa, vec_check, .shl, ptr_int_ty, .{ .bin = .{ .a = iv_in, .b = c_sh } })
            else
                iv_in;

            const dst_ptr_start = try func.appendInst(gpa, vec_check, .ptr_add, .ptr, .{ .bin = .{ .a = m.store_addr.base, .b = iv_bytes } });
            var dst_start = try func.appendInst(gpa, vec_check, .ptr_to_int, ptr_int_ty, .{ .un = .{ .a = dst_ptr_start } });
            if (m.store_addr.const_off != 0) {
                const off_u: u64 = @bitCast(@as(i64, m.store_addr.const_off));
                const mask: u64 = if (ptr_int_ty == .i64) std.math.maxInt(u64) else std.math.maxInt(u32);
                const c_off = try func.addIconst(gpa, vec_check, ptr_int_ty, off_u & mask);
                dst_start = try func.appendInst(gpa, vec_check, .add, ptr_int_ty, .{ .bin = .{ .a = dst_start, .b = c_off } });
            }

            for (m.load_bases[0..m.num_load_bases]) |lb| {
                if (lb.base == m.store_addr.base and lb.const_off == m.store_addr.const_off) continue;
                if (aa_opt) |aa| {
                    if (isStoreLoadPairDisjoint(aa, m.store_addr.base, lb.base)) continue;
                }
                const src_ptr_start = try func.appendInst(gpa, vec_check, .ptr_add, .ptr, .{ .bin = .{ .a = lb.base, .b = iv_bytes } });
                var src_start = try func.appendInst(gpa, vec_check, .ptr_to_int, ptr_int_ty, .{ .un = .{ .a = src_ptr_start } });
                if (lb.const_off != 0) {
                    const off_u: u64 = @bitCast(@as(i64, lb.const_off));
                    const mask: u64 = if (ptr_int_ty == .i64) std.math.maxInt(u64) else std.math.maxInt(u32);
                    const c_off = try func.addIconst(gpa, vec_check, ptr_int_ty, off_u & mask);
                    src_start = try func.appendInst(gpa, vec_check, .add, ptr_int_ty, .{ .bin = .{ .a = src_start, .b = c_off } });
                }
                // Wrap-free exact disjointness or identical lane-to-lane address:
                // `(dst_start == src_start) || ((src_start -% dst_start >= byte_len) && (dst_start -% src_start >= byte_len))`
                const same = try func.appendInst(gpa, vec_check, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = dst_start, .b = src_start } });
                const d1 = try func.appendInst(gpa, vec_check, .sub, ptr_int_ty, .{ .bin = .{ .a = src_start, .b = dst_start } });
                const d2 = try func.appendInst(gpa, vec_check, .sub, ptr_int_ty, .{ .bin = .{ .a = dst_start, .b = src_start } });
                const ok1 = try func.appendInst(gpa, vec_check, .icmp, .i1, .{ .icmp = .{ .cond = .uge, .a = d1, .b = byte_len } });
                const ok2 = try func.appendInst(gpa, vec_check, .icmp, .i1, .{ .icmp = .{ .cond = .uge, .a = d2, .b = byte_len } });
                const disj = try func.appendInst(gpa, vec_check, .bit_and, .i1, .{ .bin = .{ .a = ok1, .b = ok2 } });
                const pair_ok = try func.appendInst(gpa, vec_check, .bit_or, .i1, .{ .bin = .{ .a = same, .b = disj } });
                go_vec = try func.appendInst(gpa, vec_check, .bit_and, .i1, .{ .bin = .{ .a = go_vec, .b = pair_ok } });
            }
        }
    }
    _ = try func.addBrIf(gpa, vec_check, go_vec, vec_pre, &.{}, m.header, entry_params[0..num_hdr_params]);

    // 4. `vec_pre`: hoist all scalar broadcasts (`vsplat`) once for both unrolled & cleanup vector loops.
    var splat_cache: SplatCache = .empty;
    defer splat_cache.deinit(gpa);
    switch (m.kind) {
        .reduction => {
            for (m.reductions[0..m.num_reductions]) |red| {
                try collectSplats(gpa, func, vec_pre, &splat_cache, m, red.rhs_expr, vec_ty, vec_cfg);
            }
        },
        .store_map => {
            try collectSplats(gpa, func, vec_pre, &splat_cache, m, m.store_val, vec_ty, vec_cfg);
        },
    }

    if (uf > 1) {
        const vec_u_init = try func.addBlock(gpa);
        const vec1_disp = try func.addBlock(gpa);
        var disp_params: [1 + MAX_REDUCTIONS]InstId = undefined;
        for (0..num_hdr_params) |pi| {
            disp_params[pi] = try func.addBlockParam(gpa, vec1_disp, hdr_param_tys[pi]);
        }

        const c_step_u = try func.addIconst(gpa, vec_pre, ptr_int_ty, @as(u64, lanes) * @as(u64, uf));
        const enough_u = try func.appendInst(gpa, vec_pre, .icmp, .i1, .{ .icmp = .{ .cond = .uge, .a = rem, .b = c_step_u } });
        _ = try func.addBrIf(gpa, vec_pre, enough_u, vec_u_init, &.{}, vec1_disp, entry_params[0..num_hdr_params]);

        try emitVecLoopStage(
            gpa,
            func,
            m,
            vec_ty,
            vec_bytes,
            lanes,
            uf,
            vec_cfg,
            &splat_cache,
            vec_u_init,
            vec1_disp,
            iv_in,
            limit_val,
            rem,
            entry_params[0..num_hdr_params],
        );

        // 1x vector cleanup dispatch -> 1x vector loop -> original scalar `header`!
        const vec1_init = try func.addBlock(gpa);
        const iv_mid = disp_params[m.iv_param_idx];
        const rem1 = try func.appendInst(gpa, vec1_disp, .sub, ptr_int_ty, .{ .bin = .{ .a = limit_val, .b = iv_mid } });
        const c_lanes1 = try func.addIconst(gpa, vec1_disp, ptr_int_ty, lanes);
        const enough_1 = try func.appendInst(gpa, vec1_disp, .icmp, .i1, .{ .icmp = .{ .cond = .uge, .a = rem1, .b = c_lanes1 } });
        _ = try func.addBrIf(gpa, vec1_disp, enough_1, vec1_init, &.{}, m.header, disp_params[0..num_hdr_params]);

        try emitVecLoopStage(
            gpa,
            func,
            m,
            vec_ty,
            vec_bytes,
            lanes,
            1,
            vec_cfg,
            &splat_cache,
            vec1_init,
            m.header,
            iv_mid,
            limit_val,
            rem1,
            disp_params[0..num_hdr_params],
        );
    } else {
        try emitVecLoopStage(
            gpa,
            func,
            m,
            vec_ty,
            vec_bytes,
            lanes,
            1,
            vec_cfg,
            &splat_cache,
            vec_pre,
            m.header,
            iv_in,
            limit_val,
            rem,
            entry_params[0..num_hdr_params],
        );
    }
}
