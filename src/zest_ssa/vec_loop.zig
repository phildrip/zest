//! Target-independent post-range SSA loop auto-vectorizer.
//!
//! Vectorizes canonical innermost counted loops (after `mem2reg` + `simplify_cfg`
//! + `gvn` + `range` + `licm` have eliminated redundant safety checks and hoisted
//! loop invariants) into target-independent `v128`/`v256` vector loops with clean
//! scalar tails (reusing the original loop) and wrap-free runtime alias guards for
//! store loops.
//!
//! Supported general patterns:
//!   1. Contiguous integer reductions (`add`, `bit_and`, `bit_or`, `bit_xor`, and
//!      `smin`/`smax`/`umin`/`umax` via `select(icmp, ...)`) over `i8`..`i64`
//!      (1..4 reductions per loop, register-pressure-aware up to 4x accumulator
//!      unrolling + 1x vector cleanup + original scalar tail). Single-accumulator
//!      float reductions are intentionally NOT reassociated to preserve strict
//!      IEEE-754 bit-exact semantics.
//!   2. Contiguous elementwise map/store loops (`dst[i] = expr(a[i], b[i], k)`)
//!      over `i8`..`i64`, `f32`, `f64`, supporting arithmetic/bitwise ops,
//!      widened integer loads (`zext`/`sext` of `i8`/`i16` -> `i32`/`i64`),
//!      integer `smin`/`smax`/`umin`/`umax`, packed FMA (`@mulAdd`), branchless
//!      `select` predication (`vcmp` + `vselect`), invariant scalar broadcasts,
//!      and wrap-free runtime no-overlap guards (elided when provably disjoint).
//!   3. SLP lane-parallel multi-accumulator loops (`while (i + K <= n) : (i += K)`
//!      or `while (i < limit) : (i += K)` with `K` independent isomorphic scalar
//!      accumulators `s_0..s_{K-1}` accessing `base[i + 0..K-1]`). Packs the `K`
//!      independent accumulators directly into `K / lanes` vector registers with
//!      the exact same trip count and ZERO reassociation, making it 100% strict
//!      IEEE-754 bit-exact for both `f32`/`f64` AND integer loops!
//!   4. Speculative stride-1 fast-arm loops (e.g. UTF-8 ASCII fast-paths and
//!      delimiter scanners) in both bottom-tested and top-tested forms. Enters
//!      a `W`-byte (`16`/`32`) SIMD check loop only from the pure single-block
//!      fast arm after one matching byte, leaving multi-byte slow paths with
//!      zero SIMD overhead and falling back to the original scalar loop on
//!      mismatch or tail.

const std = @import("std");
const assert = std.debug.assert;
const Allocator = std.mem.Allocator;

const ir = @import("ir.zig");
const cfg_mod = @import("cfg.zig");
const licm = @import("licm.zig");
const simplify_cfg = @import("simplify_cfg.zig");

const Func = ir.Func;
const InstId = ir.InstId;
const BlockId = ir.BlockId;
const ScalarType = ir.ScalarType;
const Opcode = ir.Opcode;
const ICmpCond = ir.ICmpCond;
const FCmpCond = ir.FCmpCond;
const MemFlags = ir.MemFlags;
const VecElem = ir.VecElem;
const VecBinOp = ir.VecBinOp;
const VecRedOp = ir.VecRedOp;
const Cfg = cfg_mod.Cfg;
const LoopId = cfg_mod.LoopId;

pub const VecConfig = struct {
    /// Preferred vector register width in bytes: 0 = disabled, 16 = v128, 32 = v256.
    vec_bytes: u8 = 0,
    /// Maximum unroll factor for single-reduction loops (1, 2, or 4).
    unroll_factor: u8 = 1,
    /// Target supports integer lane multiply for i16 (`pmullw`/`vpmullw`).
    has_int_mul_i16: bool = false,
    /// Target supports integer lane multiply for i32 (`pmulld`/`vpmulld`).
    has_int_mul_i32: bool = false,
    /// Target supports packed f32/f64 add/sub/mul.
    has_float_vec: bool = false,
    /// Target supports integer lane `smin`/`smax`/`umin`/`umax` (`i8`/`i16`/`i32`).
    has_int_minmax: bool = false,
    /// Target supports widening contiguous integer loads (`vpmovzx*`/`vpmovsx*`).
    has_load_ext: bool = false,
    /// Target supports packed floating-point FMA (`vfmadd132ps/pd`).
    has_fma: bool = false,
    /// Target supports lane-wise vector compare + blend (`vcmp` + `vselect`).
    has_vselect: bool = false,
};

pub const Stats = struct {
    loops_vectorized: u32 = 0,
    reductions_vectorized: u32 = 0,
    maps_vectorized: u32 = 0,
    slp_vectorized: u32 = 0,
    fast_arms_vectorized: u32 = 0,
    alias_checks_elided: u32 = 0,

    pub fn changedAny(self: Stats) bool {
        return self.loops_vectorized > 0;
    }
};

const MAX_REDUCTIONS = 4;
const MAX_SLP_LANES = 8;
const MAX_LOAD_BASES = 8;
const MAX_VISITED_LOADS = 32;
const MAX_EXPR_DEPTH = 16;

const UnitStrideAddr = struct {
    base: InstId,
    const_off: i32,
    /// Stride / element byte size in memory (may be narrower than loop `elem_bytes` for `vload_ext`).
    elem_bytes: u32 = 0,
};

const ReductionInfo = struct {
    param_idx: u32,
    param_id: InstId,
    update_id: InstId,
    /// Optional `icmp` helper instruction belonging to a `select(icmp, ...)` min/max reduction.
    cond_id: InstId = .none,
    rhs_expr: InstId,
    op: Opcode,
    vec_bin_op: VecBinOp,
    vec_red_op: VecRedOp,
};

const SlpLaneInfo = struct {
    param_idx: u32,
    param_id: InstId,
    update_id: InstId,
    rhs_expr: InstId,
};

const LoopKind = enum {
    reduction,
    store_map,
    slp_accum,
};

const SlpBoundMode = enum {
    /// `iv < limit` with `iv_next = iv + K`.
    iv_ult_limit,
    /// `iv + K <= limit` with `iv_next = iv + K`.
    iv_plus_k_ule_limit,
};

const MatchedLoop = struct {
    header: BlockId,
    body: BlockId,
    exit_bb: BlockId = .none,
    exit_unique_pred: bool = false,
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
    store_addr: UnitStrideAddr = .{ .base = .none, .const_off = 0, .elem_bytes = 0 },
    load_bases: [MAX_LOAD_BASES]UnitStrideAddr = undefined,
    num_load_bases: u8 = 0,
    visited_loads: [MAX_VISITED_LOADS]InstId = undefined,
    num_visited_loads: u8 = 0,
    // SLP lane-parallel multi-accumulator fields (`kind == .slp_accum`).
    slp_lanes: [MAX_SLP_LANES]SlpLaneInfo = undefined,
    slp_count: u8 = 0,
    slp_op: Opcode = .add,
    slp_vec_bin_op: VecBinOp = .add,
    slp_bound_mode: SlpBoundMode = .iv_ult_limit,
    slp_body_on_then: bool = true,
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
    var fast_candidates: std.ArrayListUnmanaged(FastArmLoop) = .empty;
    defer fast_candidates.deinit(gpa);

    var has_store_map = false;
    for (cfg.loops, 0..) |_, li| {
        if (!is_innermost[li]) continue;
        const lid = LoopId.fromIndex(@intCast(li));
        if (try matchInnerLoop(func, cfg, lid, vec_cfg)) |m| {
            if (m.kind == .store_map) has_store_map = true;
            try candidates.append(gpa, m);
        } else if (try matchFastArmLoop(gpa, func, cfg, lid, vec_cfg)) |fm| {
            try fast_candidates.append(gpa, fm);
        }
    }

    // Compute alias analysis once on the pre-mutation CFG/IR when store-map loops exist.
    // Even for plain Zig functions, `.uav` read-only constant tables are provably disjoint
    // from mutable destinations, and for `func.zest_verified` functions borrow bitmasks
    // elide runtime overlap guards across disjoint pointer parameters as well.
    var aa_opt: ?licm.AliasCtx = if (has_store_map)
        try licm.AliasCtx.compute(gpa, func, cfg)
    else
        null;
    defer if (aa_opt) |*aa| aa.deinit(gpa);
    const aa_ptr: ?*const licm.AliasCtx = if (aa_opt) |*aa| aa else null;

    for (candidates.items, 0..) |*cand, ci| {
        switch (cand.kind) {
            .slp_accum => {
                try vectorizeSlpLoop(gpa, func, cand, vec_cfg, candidates.items[ci + 1 ..], fast_candidates.items);
                stats.loops_vectorized += 1;
                stats.slp_vectorized += 1;
            },
            .reduction => {
                try vectorizeLoop(gpa, func, cand, vec_cfg, aa_ptr, &stats);
                stats.loops_vectorized += 1;
                stats.reductions_vectorized += 1;
            },
            .store_map => {
                try vectorizeLoop(gpa, func, cand, vec_cfg, aa_ptr, &stats);
                stats.loops_vectorized += 1;
                stats.maps_vectorized += 1;
            },
        }
    }

    for (fast_candidates.items) |*fm| {
        try vectorizeFastArmLoop(gpa, func, fm, vec_cfg);
        stats.loops_vectorized += 1;
        stats.fast_arms_vectorized += 1;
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

fn isMinMaxSupported(vop: VecBinOp, elem_ty: ScalarType, vec_cfg: VecConfig) bool {
    if (!vec_cfg.has_int_minmax) {
        // Baseline SSE2 supports only `pminub`/`pmaxub` (`i8` unsigned) and `pminsw`/`pmaxsw` (`i16` signed).
        if (vec_cfg.vec_bytes == 16) {
            if (elem_ty == .i8 and (vop == .umin or vop == .umax)) return true;
            if (elem_ty == .i16 and (vop == .smin or vop == .smax)) return true;
        }
        return false;
    }
    return elem_ty == .i8 or elem_ty == .i16 or elem_ty == .i32;
}

const MinMaxMatch = struct {
    bin_op: VecBinOp,
    red_op: VecRedOp,
    cond_id: InstId,
    a: InstId,
    b: InstId,
};

/// Recognizes integer min/max expressed as `select(icmp(cond, a, b), a/b, b/a)`.
fn matchIntMinMax(func: *const Func, sel_id: InstId, vec_cfg: VecConfig) ?MinMaxMatch {
    const sel = func.instConst(sel_id);
    if (sel.op != .select) return null;
    if (sel.ty != .i8 and sel.ty != .i16 and sel.ty != .i32) return null;
    const cond_id = sel.data.select.cond;
    const ci = func.instConst(cond_id);
    if (ci.op != .icmp or ci.block != sel.block) return null;
    const ca = ci.data.icmp.a;
    const cb = ci.data.icmp.b;
    if (func.instConst(ca).ty != sel.ty or func.instConst(cb).ty != sel.ty) return null;

    const t = sel.data.select.t;
    const f = sel.data.select.f;
    const same_order = (t == ca and f == cb);
    const swap_order = (t == cb and f == ca);
    if (!same_order and !swap_order) return null;

    const pair: struct { bin: VecBinOp, red: VecRedOp } = switch (ci.data.icmp.cond) {
        .slt, .sle => if (same_order) .{ .bin = .smin, .red = .smin } else .{ .bin = .smax, .red = .smax },
        .sgt, .sge => if (same_order) .{ .bin = .smax, .red = .smax } else .{ .bin = .smin, .red = .smin },
        .ult, .ule => if (same_order) .{ .bin = .umin, .red = .umin } else .{ .bin = .umax, .red = .umax },
        .ugt, .uge => if (same_order) .{ .bin = .umax, .red = .umax } else .{ .bin = .umin, .red = .umin },
        else => return null,
    };
    if (!isMinMaxSupported(pair.bin, sel.ty, vec_cfg)) return null;
    return .{ .bin_op = pair.bin, .red_op = pair.red, .cond_id = cond_id, .a = ca, .b = cb };
}

const VecSelectMatch = struct {
    is_float: bool,
    cond_u8: u8,
    ca: InstId,
    cb: InstId,
    t: InstId,
    f: InstId,
};

/// Matches branchless `select(icmp/fcmp(ca, cb), t, f)` lowerable to target-independent `vcmp` + `vselect`.
/// Normalizes integer `ne`/`sle`/`sge` by inverting the condition and swapping `(t, f)`.
fn matchVecSelect(func: *const Func, sel_id: InstId, elem_ty: ScalarType, vec_cfg: VecConfig) ?VecSelectMatch {
    if (!vec_cfg.has_vselect) return null;
    const sel = func.instConst(sel_id);
    if (sel.op != .select or sel.ty != elem_ty) return null;
    const ci = func.instConst(sel.data.select.cond);
    if (ci.block != sel.block) return null;
    if (ci.op == .icmp) {
        if (!elem_ty.isInt() or elem_ty == .i1 or elem_ty == .i128) return null;
        if (elem_ty == .i64 and vec_cfg.vec_bytes != 32) return null;
        const ca = ci.data.icmp.a;
        const cb = ci.data.icmp.b;
        if (func.instConst(ca).ty != elem_ty or func.instConst(cb).ty != elem_ty) return null;
        const t = sel.data.select.t;
        const f = sel.data.select.f;
        return switch (ci.data.icmp.cond) {
            .eq, .sgt, .slt => .{ .is_float = false, .cond_u8 = @backingInt(ci.data.icmp.cond), .ca = ca, .cb = cb, .t = t, .f = f },
            .ne => .{ .is_float = false, .cond_u8 = @backingInt(ICmpCond.eq), .ca = ca, .cb = cb, .t = f, .f = t },
            .sle => .{ .is_float = false, .cond_u8 = @backingInt(ICmpCond.sgt), .ca = ca, .cb = cb, .t = f, .f = t },
            .sge => .{ .is_float = false, .cond_u8 = @backingInt(ICmpCond.slt), .ca = ca, .cb = cb, .t = f, .f = t },
            else => null,
        };
    }
    if (ci.op == .fcmp) {
        if (!elem_ty.isFloat() or !vec_cfg.has_float_vec) return null;
        const ca = ci.data.fcmp.a;
        const cb = ci.data.fcmp.b;
        if (func.instConst(ca).ty != elem_ty or func.instConst(cb).ty != elem_ty) return null;
        if (vec_cfg.vec_bytes == 16) {
            switch (ci.data.fcmp.cond) {
                .oeq, .olt, .ole, .ogt, .oge, .uno, .une, .uge, .ugt, .ord => {},
                else => return null,
            }
        }
        return .{
            .is_float = true,
            .cond_u8 = @backingInt(ci.data.fcmp.cond),
            .ca = ca,
            .cb = cb,
            .t = sel.data.select.t,
            .f = sel.data.select.f,
        };
    }
    return null;
}

const WidenedLoadMatch = struct {
    load_id: InstId,
    src_elem: VecElem,
    signed: bool,
    addr: UnitStrideAddr,
};

fn isConstVal(func: *const Func, id: InstId, val: u64) bool {
    const inst = func.instConst(id);
    return inst.op == .iconst and inst.data.imm64 == val;
}

fn getConstInt(func: *const Func, id: InstId) ?u64 {
    const inst = func.instConst(id);
    return if (inst.op == .iconst) inst.data.imm64 else null;
}

fn isOutsideLoop(func: *const Func, id: InstId, header: BlockId, body: BlockId) bool {
    const blk = func.instConst(id).block;
    return blk != header and blk != body;
}

/// Extracts `(iv, const_elem_delta)` from `iv`, `add(iv, k)`, or `add(k, iv)` where `0 <= k <= 64`.
fn matchIvPlusConst(func: *const Func, body: BlockId, iv: InstId, id: InstId) ?i64 {
    if (id == iv) return 0;
    const inst = func.instConst(id);
    if (inst.block != body or inst.op != .add) return null;
    if (inst.data.bin.a == iv) {
        if (getConstInt(func, inst.data.bin.b)) |c| {
            if (c <= 64) return @intCast(c);
        }
    } else if (inst.data.bin.b == iv) {
        if (getConstInt(func, inst.data.bin.a)) |c| {
            if (c <= 64) return @intCast(c);
        }
    }
    return null;
}

/// Matches a unit-stride memory address `base + (iv + k) * elem_bytes + const_off`.
/// When `allow_const_iv_shift` is false, requires `k == 0` (classic step-1 vector loops);
/// when true, accepts small element offsets `k in 0..64` (used by SLP lane matching).
fn matchStridedAddr(
    func: *const Func,
    cfg: *const Cfg,
    header: BlockId,
    body: BlockId,
    iv: InstId,
    elem_bytes: u32,
    ptr_id: InstId,
    load_or_store_off: i32,
    allow_const_iv_shift: bool,
) ?UnitStrideAddr {
    const ptr_inst = func.instConst(ptr_id);
    if (ptr_inst.op != .ptr_add) return null;
    if (ptr_inst.block != body) return null;

    var base = ptr_inst.data.bin.a;
    var off_id = ptr_inst.data.bin.b;
    var extra_byte_off: i64 = load_or_store_off;

    // Unwrap `ptr_add(ptr_add(base, scaled), const_bytes)` if present.
    if (allow_const_iv_shift) {
        if (getConstInt(func, off_id)) |c_bytes| {
            const c_signed: i64 = @bitCast(c_bytes);
            if (c_signed < -4096 or c_signed > 4096) return null;
            const inner = func.instConst(base);
            if (inner.op != .ptr_add or inner.block != body) return null;
            extra_byte_off += c_signed;
            base = inner.data.bin.a;
            off_id = inner.data.bin.b;
        }
    }

    if (!isOutsideLoop(func, base, header, body)) return null;
    if (!cfg.dominates(func.instConst(base).block, header)) return null;

    // Unwrap `add(scaled_off, const_bytes)` when `allow_const_iv_shift` is enabled.
    if (allow_const_iv_shift) {
        const oi0 = func.instConst(off_id);
        if (oi0.op == .add and oi0.block == body) {
            if (getConstInt(func, oi0.data.bin.b)) |c| {
                const cs: i64 = @bitCast(c);
                if (cs >= -4096 and cs <= 4096 and matchIvPlusConst(func, body, iv, off_id) == null) {
                    extra_byte_off += cs;
                    off_id = oi0.data.bin.a;
                }
            }
        }
    }

    const elem_delta_opt: ?i64 = blk: {
        if (elem_bytes == 1) {
            if (off_id == iv) break :blk 0;
            if (allow_const_iv_shift) {
                if (matchIvPlusConst(func, body, iv, off_id)) |d| break :blk d;
            }
            const oi = func.instConst(off_id);
            if (oi.op == .shl and isConstVal(func, oi.data.bin.b, 0)) {
                if (oi.data.bin.a == iv) break :blk 0;
                if (allow_const_iv_shift) break :blk matchIvPlusConst(func, body, iv, oi.data.bin.a);
            }
            if (oi.op == .mul and isConstVal(func, oi.data.bin.b, 1)) {
                if (oi.data.bin.a == iv) break :blk 0;
                if (allow_const_iv_shift) break :blk matchIvPlusConst(func, body, iv, oi.data.bin.a);
            }
            break :blk null;
        }
        const oi = func.instConst(off_id);
        if (oi.block != body) break :blk null;
        const sh = elemShift(elem_bytes);
        if (oi.op == .shl and isConstVal(func, oi.data.bin.b, sh)) {
            if (oi.data.bin.a == iv) break :blk 0;
            if (allow_const_iv_shift) break :blk matchIvPlusConst(func, body, iv, oi.data.bin.a);
        }
        if (oi.op == .mul) {
            if (isConstVal(func, oi.data.bin.b, elem_bytes)) {
                if (oi.data.bin.a == iv) break :blk 0;
                if (allow_const_iv_shift) break :blk matchIvPlusConst(func, body, iv, oi.data.bin.a);
            }
            if (isConstVal(func, oi.data.bin.a, elem_bytes)) {
                if (oi.data.bin.b == iv) break :blk 0;
                if (allow_const_iv_shift) break :blk matchIvPlusConst(func, body, iv, oi.data.bin.b);
            }
        }
        break :blk null;
    };
    const elem_delta = elem_delta_opt orelse return null;
    const total_off: i64 = extra_byte_off + elem_delta * @as(i64, elem_bytes);

    // Ensure adding max unroll offset (e.g. +256 bytes) cannot overflow i32.
    if (total_off > std.math.maxInt(i32) - 512 or total_off < std.math.minInt(i32) + 512) {
        return null;
    }

    return .{ .base = base, .const_off = @intCast(total_off), .elem_bytes = elem_bytes };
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
    return matchStridedAddr(func, cfg, header, body, iv, elem_bytes, ptr_id, load_or_store_off, false);
}

fn matchWidenedLoad(
    func: *const Func,
    cfg: *const Cfg,
    header: BlockId,
    body: BlockId,
    iv: InstId,
    dst_elem_ty: ScalarType,
    expr_id: InstId,
    vec_cfg: VecConfig,
    allow_const_iv_shift: bool,
) ?WidenedLoadMatch {
    if (!vec_cfg.has_load_ext) return null;
    const inst = func.instConst(expr_id);
    if ((inst.op != .zext and inst.op != .sext) or inst.ty != dst_elem_ty or inst.block != body) return null;
    if (!dst_elem_ty.isInt() or dst_elem_ty == .i1 or dst_elem_ty == .i128) return null;
    const dst_ve = scalarToVecElem(dst_elem_ty) orelse return null;

    const ld_id = inst.data.un.a;
    const ld = func.instConst(ld_id);
    if (ld.op != .load or ld.block != body) return null;
    if (ld.data.load.flags.is_volatile or ld.data.load.flags.is_atomic) return null;
    if (!ld.ty.isInt() or ld.ty == .i1 or ld.ty == .i128) return null;
    const src_ve = scalarToVecElem(ld.ty) orelse return null;
    if (src_ve.byteSize() >= dst_ve.byteSize()) return null;

    const addr = matchStridedAddr(
        func,
        cfg,
        header,
        body,
        iv,
        src_ve.byteSize(),
        ld.data.load.ptr,
        ld.data.load.off,
        allow_const_iv_shift,
    ) orelse return null;

    return .{
        .load_id = ld_id,
        .src_elem = src_ve,
        .signed = inst.op == .sext,
        .addr = addr,
    };
}

fn recordLoad(m: *MatchedLoop, load_id: InstId, addr: UnitStrideAddr) bool {
    var load_seen = false;
    for (m.visited_loads[0..m.num_visited_loads]) |vid| {
        if (vid == load_id) {
            load_seen = true;
            break;
        }
    }
    if (!load_seen) {
        if (m.num_visited_loads >= MAX_VISITED_LOADS) return false;
        m.visited_loads[m.num_visited_loads] = load_id;
        m.num_visited_loads += 1;
    }
    var found = false;
    for (m.load_bases[0..m.num_load_bases]) |lb| {
        if (lb.base == addr.base and lb.const_off == addr.const_off and lb.elem_bytes == addr.elem_bytes) {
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
}

/// Finds the first contiguous strided load inside `expr_id` (used to anchor SLP lane ordering).
fn findFirstLoadAddr(
    func: *const Func,
    cfg: *const Cfg,
    header: BlockId,
    body: BlockId,
    iv: InstId,
    elem_ty: ScalarType,
    expr_id: InstId,
    vec_cfg: VecConfig,
    depth: u32,
) ?UnitStrideAddr {
    if (depth >= MAX_EXPR_DEPTH) return null;
    const inst = func.instConst(expr_id);
    if (isOutsideLoop(func, expr_id, header, body) or inst.block == header) return null;
    switch (inst.op) {
        .load => {
            if (inst.ty != elem_ty) return null;
            const ve = scalarToVecElem(elem_ty) orelse return null;
            return matchStridedAddr(func, cfg, header, body, iv, ve.byteSize(), inst.data.load.ptr, inst.data.load.off, true);
        },
        .zext, .sext => {
            if (matchWidenedLoad(func, cfg, header, body, iv, elem_ty, expr_id, vec_cfg, true)) |wl| {
                return wl.addr;
            }
            return null;
        },
        .add, .sub, .mul, .bit_and, .bit_or, .bit_xor, .fadd, .fsub, .fmul => {
            return findFirstLoadAddr(func, cfg, header, body, iv, elem_ty, inst.data.bin.a, vec_cfg, depth + 1) orelse
                findFirstLoadAddr(func, cfg, header, body, iv, elem_ty, inst.data.bin.b, vec_cfg, depth + 1);
        },
        .fma => {
            return findFirstLoadAddr(func, cfg, header, body, iv, elem_ty, inst.data.fma.a, vec_cfg, depth + 1) orelse
                findFirstLoadAddr(func, cfg, header, body, iv, elem_ty, inst.data.fma.b, vec_cfg, depth + 1) orelse
                findFirstLoadAddr(func, cfg, header, body, iv, elem_ty, inst.data.fma.c, vec_cfg, depth + 1);
        },
        else => return null,
    }
}

/// Checks that `expr_k` is structurally isomorphic to `expr_0` shifted by exactly `+lane_k` elements
/// on every memory load, with identical loop-invariant scalars/constants on every leaf.
fn matchIsomorphicSlpExpr(
    func: *const Func,
    cfg: *const Cfg,
    m: *MatchedLoop,
    expr_0: InstId,
    expr_k: InstId,
    lane_k: u32,
    vec_cfg: VecConfig,
    depth: u32,
) bool {
    if (depth >= MAX_EXPR_DEPTH) return false;
    const inst0 = func.instConst(expr_0);
    const instk = func.instConst(expr_k);
    if (inst0.ty != m.elem_ty or instk.ty != m.elem_ty) return false;

    if (isOutsideLoop(func, expr_0, m.header, m.body)) {
        return expr_0 == expr_k;
    }
    if (inst0.block == m.header or instk.block == m.header) return false;

    if (inst0.op == .iconst or inst0.op == .fconst) {
        return instk.op == inst0.op and instk.data.imm64 == inst0.data.imm64;
    }
    if (inst0.op != instk.op) return false;

    switch (inst0.op) {
        .load => {
            if (instk.data.load.flags.is_volatile or instk.data.load.flags.is_atomic) return false;
            const a0 = matchStridedAddr(func, cfg, m.header, m.body, m.iv_id, m.elem_bytes, inst0.data.load.ptr, inst0.data.load.off, true) orelse return false;
            const ak = matchStridedAddr(func, cfg, m.header, m.body, m.iv_id, m.elem_bytes, instk.data.load.ptr, instk.data.load.off, true) orelse return false;
            if (a0.base != ak.base) return false;
            const want_off: i64 = @as(i64, a0.const_off) + @as(i64, lane_k) * @as(i64, m.elem_bytes);
            if (@as(i64, ak.const_off) != want_off) return false;
            return recordLoad(m, expr_k, a0);
        },
        .zext, .sext => {
            const w0 = matchWidenedLoad(func, cfg, m.header, m.body, m.iv_id, m.elem_ty, expr_0, vec_cfg, true) orelse return false;
            const wk = matchWidenedLoad(func, cfg, m.header, m.body, m.iv_id, m.elem_ty, expr_k, vec_cfg, true) orelse return false;
            if (w0.src_elem != wk.src_elem or w0.signed != wk.signed) return false;
            if (w0.addr.base != wk.addr.base) return false;
            const want_off: i64 = @as(i64, w0.addr.const_off) + @as(i64, lane_k) * @as(i64, w0.src_elem.byteSize());
            if (@as(i64, wk.addr.const_off) != want_off) return false;
            return recordLoad(m, wk.load_id, w0.addr);
        },
        .add, .sub, .mul, .bit_and, .bit_or, .bit_xor, .fadd, .fsub, .fmul => {
            if (scalarBinToVecBin(inst0.op, m.elem_ty, vec_cfg) == null) return false;
            if (matchIsomorphicSlpExpr(func, cfg, m, inst0.data.bin.a, instk.data.bin.a, lane_k, vec_cfg, depth + 1) and
                matchIsomorphicSlpExpr(func, cfg, m, inst0.data.bin.b, instk.data.bin.b, lane_k, vec_cfg, depth + 1))
            {
                return true;
            }
            const is_comm = inst0.op != .sub and inst0.op != .fsub;
            if (is_comm) {
                return matchIsomorphicSlpExpr(func, cfg, m, inst0.data.bin.a, instk.data.bin.b, lane_k, vec_cfg, depth + 1) and
                    matchIsomorphicSlpExpr(func, cfg, m, inst0.data.bin.b, instk.data.bin.a, lane_k, vec_cfg, depth + 1);
            }
            return false;
        },
        .fma => {
            if (!vec_cfg.has_fma) return false;
            return matchIsomorphicSlpExpr(func, cfg, m, inst0.data.fma.a, instk.data.fma.a, lane_k, vec_cfg, depth + 1) and
                matchIsomorphicSlpExpr(func, cfg, m, inst0.data.fma.b, instk.data.fma.b, lane_k, vec_cfg, depth + 1) and
                matchIsomorphicSlpExpr(func, cfg, m, inst0.data.fma.c, instk.data.fma.c, lane_k, vec_cfg, depth + 1);
        },
        else => return false,
    }
}

/// Attempts to match a K-way unrolled SLP lane-parallel multi-accumulator loop
/// (`while (i + K <= n) : (i += K)` or `while (i < limit) : (i += K)`).
fn matchSlpLoop(
    func: *const Func,
    cfg: *const Cfg,
    header: BlockId,
    body: BlockId,
    exit_bb: BlockId,
    body_on_then: bool,
    hdr_term_id: InstId,
    cond_id: InstId,
    body_load_count: usize,
    vec_cfg: VecConfig,
) ?MatchedLoop {
    const hdr_blk = func.blockConst(header);
    const body_blk = func.blockConst(body);
    const num_params = hdr_blk.params.items.len;
    if (num_params < 3 or num_params > 1 + MAX_SLP_LANES) return null;
    const k_count: u32 = @intCast(num_params - 1);
    if (!std.math.isPowerOfTwo(k_count)) return null;

    const body_term = func.instConst(body_blk.terminator().?);
    const back_args = func.extraInsts(body_term.data.jmp.args);
    const cond_inst = func.instConst(cond_id);
    const ptr_int_ty = func.target.ptrIntType();

    // Parse header bound: either `iv < limit` OR `add(iv, K) <= limit` (in any orientation).
    var bound_lhs: InstId = .none;
    var limit_id: InstId = .none;
    var bound_mode: SlpBoundMode = .iv_ult_limit;
    if (body_on_then) {
        switch (cond_inst.data.icmp.cond) {
            .ult => {
                bound_lhs = cond_inst.data.icmp.a;
                limit_id = cond_inst.data.icmp.b;
                bound_mode = .iv_ult_limit;
            },
            .ugt => {
                bound_lhs = cond_inst.data.icmp.b;
                limit_id = cond_inst.data.icmp.a;
                bound_mode = .iv_ult_limit;
            },
            .ule => {
                bound_lhs = cond_inst.data.icmp.a;
                limit_id = cond_inst.data.icmp.b;
                bound_mode = .iv_plus_k_ule_limit;
            },
            .uge => {
                bound_lhs = cond_inst.data.icmp.b;
                limit_id = cond_inst.data.icmp.a;
                bound_mode = .iv_plus_k_ule_limit;
            },
            else => return null,
        }
    } else {
        switch (cond_inst.data.icmp.cond) {
            .uge => {
                bound_lhs = cond_inst.data.icmp.a;
                limit_id = cond_inst.data.icmp.b;
                bound_mode = .iv_ult_limit;
            },
            .ule => {
                bound_lhs = cond_inst.data.icmp.b;
                limit_id = cond_inst.data.icmp.a;
                bound_mode = .iv_ult_limit;
            },
            .ugt => {
                bound_lhs = cond_inst.data.icmp.a;
                limit_id = cond_inst.data.icmp.b;
                bound_mode = .iv_plus_k_ule_limit;
            },
            .ult => {
                bound_lhs = cond_inst.data.icmp.b;
                limit_id = cond_inst.data.icmp.a;
                bound_mode = .iv_plus_k_ule_limit;
            },
            else => return null,
        }
    }

    var iv_id: InstId = .none;
    var hdr_add_id: InstId = .none;
    var hdr_step_const_id: InstId = .none;
    if (bound_mode == .iv_ult_limit) {
        iv_id = bound_lhs;
    } else {
        const bl = func.instConst(bound_lhs);
        if (bl.block != header or bl.op != .add or bl.ty != ptr_int_ty) return null;
        hdr_add_id = bound_lhs;
        if (isConstVal(func, bl.data.bin.b, k_count)) {
            iv_id = bl.data.bin.a;
            if (func.instConst(bl.data.bin.b).block == header) hdr_step_const_id = bl.data.bin.b;
        } else if (isConstVal(func, bl.data.bin.a, k_count)) {
            iv_id = bl.data.bin.b;
            if (func.instConst(bl.data.bin.a).block == header) hdr_step_const_id = bl.data.bin.a;
        } else {
            return null;
        }
    }
    if (func.instConst(iv_id).ty != ptr_int_ty) return null;

    var iv_param_idx: ?u32 = null;
    for (hdr_blk.params.items, 0..) |pid, pi| {
        if (pid == iv_id) {
            iv_param_idx = @intCast(pi);
            break;
        }
    }
    const iv_pidx = iv_param_idx orelse return null;

    var limit_in_header_const: ?u64 = null;
    const limit_inst = func.instConst(limit_id);
    if (limit_inst.block == body) return null;
    if (limit_inst.block == header) {
        if (limit_inst.op != .iconst) return null;
        limit_in_header_const = limit_inst.data.imm64;
    } else {
        if (!cfg.dominates(limit_inst.block, header)) return null;
    }

    // Header must contain ONLY `cond`, optional `hdr_add_id`, optional header constants, and `hdr_term`.
    for (hdr_blk.insts.items) |hi| {
        if (hi == hdr_term_id or hi == cond_id) continue;
        if (hdr_add_id != .none and hi == hdr_add_id) continue;
        if (hdr_step_const_id != .none and hi == hdr_step_const_id) continue;
        if (limit_in_header_const != null and hi == limit_id) continue;
        return null;
    }

    // Verify `iv_next == iv + K` (either `hdr_add_id` from header or `add(iv, K)` in body).
    const iv_next_id = back_args[iv_pidx];
    if (iv_next_id != hdr_add_id) {
        const iv_next = func.instConst(iv_next_id);
        if (iv_next.block != body or iv_next.op != .add or iv_next.ty != ptr_int_ty) return null;
        const is_inc_k = (iv_next.data.bin.a == iv_id and isConstVal(func, iv_next.data.bin.b, k_count)) or
            (iv_next.data.bin.b == iv_id and isConstVal(func, iv_next.data.bin.a, k_count));
        if (!is_inc_k) return null;
    }

    // `SlpExtChecker` skips operands inside `header` itself, so explicitly verify the exit
    // edge arguments of `br_if`: `vectorizeSlpLoop` remaps header `.block_param`s to `unpacked`,
    // whereas any non-param instruction defined in `header` (or `body`) would reference a dead
    // block once emitted into `unpack_bb`.
    const hdr_br = func.getBrIf(func.instConst(hdr_term_id).data.br_if.payload);
    const hdr_exit_args = func.extraInsts(if (body_on_then) hdr_br.else_args else hdr_br.then_args);
    for (hdr_exit_args) |ea| {
        if (ea == .none) continue;
        const e_inst = func.instConst(ea);
        if (e_inst.block == body or (e_inst.block == header and e_inst.op != .block_param)) {
            return null;
        }
    }

    // Check external uses: no body inst or non-param header inst may be used outside the loop;
    // header params may be used outside the loop ONLY if `exit_bb` has `header` as its sole pred.
    const exit_unique_pred = cfg.preds(exit_bb).len == 1 and cfg.preds(exit_bb)[0] == header;
    {
        const SlpExtChecker = struct {
            func: *const Func,
            header: BlockId,
            body: BlockId,
            allow_hdr_param_ext: bool,
            cur_blk: BlockId = .none,
            bad: bool = false,

            fn check(self: *@This(), used: InstId) error{}!void {
                if (self.bad or used == .none) return;
                const uinst = self.func.instConst(used);
                if (uinst.block == self.body and self.cur_blk != self.body) {
                    self.bad = true;
                }
                if (uinst.block == self.header and self.cur_blk != self.header and self.cur_blk != self.body) {
                    if (uinst.op != .block_param or !self.allow_hdr_param_ext) {
                        self.bad = true;
                    }
                }
            }
        };
        var chk: SlpExtChecker = .{
            .func = func,
            .header = header,
            .body = body,
            .allow_hdr_param_ext = exit_unique_pred,
        };
        for (func.blocks.items, 0..) |*blk, bi| {
            chk.cur_blk = BlockId.fromIndex(@intCast(bi));
            for (blk.insts.items) |iid| {
                func.forEachOperand(func.instConst(iid), &chk, error{}, SlpExtChecker.check) catch unreachable;
                if (chk.bad) return null;
            }
        }
    }

    // Collect the K accumulators and verify they share one vectorizable element type & update op.
    var raw_lanes: [MAX_SLP_LANES]SlpLaneInfo = undefined;
    var raw_anchor_offs: [MAX_SLP_LANES]i32 = undefined;
    var raw_anchor_base: InstId = .none;
    var raw_anchor_eb: u32 = 0;
    var elem_ty: ScalarType = .void;
    var acc_op: Opcode = .undef;
    var raw_count: usize = 0;

    for (hdr_blk.params.items, 0..) |pid, pi| {
        if (pi == iv_pidx) continue;
        const p_ty = func.instConst(pid).ty;
        const ve = scalarToVecElem(p_ty) orelse return null;
        if (elem_ty == .void) {
            elem_ty = p_ty;
        } else if (elem_ty != p_ty) {
            return null;
        }

        const upd_id = back_args[pi];
        const upd = func.instConst(upd_id);
        if (upd.block != body or upd.ty != p_ty) return null;
        if (scalarBinToVecBin(upd.op, p_ty, vec_cfg) == null) return null;
        if (acc_op == .undef) {
            acc_op = upd.op;
        } else if (acc_op != upd.op) {
            return null;
        }

        const is_comm = upd.op != .sub and upd.op != .fsub;
        const rhs_expr: InstId = if (upd.data.bin.a == pid and upd.data.bin.b != pid)
            upd.data.bin.b
        else if (is_comm and upd.data.bin.b == pid and upd.data.bin.a != pid)
            upd.data.bin.a
        else
            return null;

        // `pid` must ONLY be used inside `body` by `upd_id`.
        const PCheck = struct {
            target: InstId,
            allowed: InstId,
            cur: InstId = .none,
            bad: bool = false,
            fn check(self: *@This(), used: InstId) error{}!void {
                if (used == self.target and self.cur != self.allowed) self.bad = true;
            }
        };
        var pc: PCheck = .{ .target = pid, .allowed = upd_id };
        for (body_blk.insts.items) |bi| {
            pc.cur = bi;
            func.forEachOperand(func.instConst(bi), &pc, error{}, PCheck.check) catch unreachable;
            if (pc.bad) return null;
        }

        const anchor = findFirstLoadAddr(func, cfg, header, body, iv_id, p_ty, rhs_expr, vec_cfg, 0) orelse return null;
        if (raw_anchor_base == .none) {
            raw_anchor_base = anchor.base;
            raw_anchor_eb = anchor.elem_bytes;
        } else if (anchor.base != raw_anchor_base or anchor.elem_bytes != raw_anchor_eb) {
            return null;
        }
        _ = ve;
        raw_lanes[raw_count] = .{ .param_idx = @intCast(pi), .param_id = pid, .update_id = upd_id, .rhs_expr = rhs_expr };
        raw_anchor_offs[raw_count] = anchor.const_off;
        raw_count += 1;
    }

    if (raw_count != k_count) return null;
    const vec_elem = scalarToVecElem(elem_ty) orelse return null;
    const eb = vec_elem.byteSize();
    const lanes: u32 = vec_cfg.vec_bytes / eb;
    if (lanes < 2 or k_count < lanes or (k_count % lanes) != 0) return null;
    if (k_count / lanes > 4) return null;
    // On targets without SSE4.1/AVX, `vinsert` is only available for `f64`.
    if (vec_elem != .f64 and vec_cfg.vec_bytes == 16 and !vec_cfg.has_load_ext) return null;

    // Sort the K accumulators into contiguous lane order `0..K-1` based on their anchor offsets.
    var min_off: i32 = raw_anchor_offs[0];
    for (raw_anchor_offs[1..raw_count]) |o| {
        if (o < min_off) min_off = o;
    }
    var matched: MatchedLoop = .{
        .header = header,
        .body = body,
        .exit_bb = exit_bb,
        .exit_unique_pred = exit_unique_pred,
        .iv_param_idx = iv_pidx,
        .iv_id = iv_id,
        .limit_id = limit_id,
        .limit_in_header_const = limit_in_header_const,
        .elem_ty = elem_ty,
        .vec_elem = vec_elem,
        .elem_bytes = eb,
        .elem_shift = elemShift(eb),
        .kind = .slp_accum,
        .slp_count = @intCast(k_count),
        .slp_op = acc_op,
        .slp_vec_bin_op = scalarBinToVecBin(acc_op, elem_ty, vec_cfg).?,
        .slp_bound_mode = bound_mode,
        .slp_body_on_then = body_on_then,
    };

    var filled: [MAX_SLP_LANES]bool = @splat(false);
    for (0..raw_count) |ri| {
        const delta: i64 = @as(i64, raw_anchor_offs[ri]) - @as(i64, min_off);
        if (delta < 0 or @mod(delta, @as(i64, raw_anchor_eb)) != 0) return null;
        const lane_u64: u64 = @intCast(@divExact(delta, @as(i64, raw_anchor_eb)));
        if (lane_u64 >= k_count) return null;
        const lane_idx: usize = @intCast(lane_u64);
        if (filled[lane_idx]) return null;
        filled[lane_idx] = true;
        matched.slp_lanes[lane_idx] = raw_lanes[ri];
    }

    // Validate lane 0 expression (allowing shifted constant offsets) and verify lanes `1..K-1`
    // are exact contiguous isomorphic copies of lane 0!
    if (!validateVecExpr(func, cfg, &matched, matched.slp_lanes[0].rhs_expr, vec_cfg, 0, true)) return null;
    for (1..k_count) |lk| {
        if (!matchIsomorphicSlpExpr(func, cfg, &matched, matched.slp_lanes[0].rhs_expr, matched.slp_lanes[lk].rhs_expr, @intCast(lk), vec_cfg, 0)) {
            return null;
        }
    }
    if (matched.num_load_bases == 0) return null;
    if (matched.num_visited_loads != body_load_count) return null;

    return matched;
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
    if (hdr_blk.params.items.len == 0 or hdr_blk.params.items.len > 1 + MAX_SLP_LANES) return null;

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
    const exit_bb = if (body_on_then) br.else_bb else br.then_bb;

    const cond_id = hdr_term.data.br_if.cond;
    const cond_inst = func.instConst(cond_id);
    if (cond_inst.op != .icmp or cond_inst.block != header) return null;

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

    // Try SLP lane-parallel multi-accumulator matching first when there is no store
    // and >= 2 accumulators (handles K-way unrolled FP & integer dot/sum loops).
    if (store_id == .none and hdr_blk.params.items.len >= 3) {
        if (matchSlpLoop(func, cfg, header, body, exit_bb, body_on_then, hdr_term_id, cond_id, body_load_count, vec_cfg)) |slp_m| {
            return slp_m;
        }
    }

    if (hdr_blk.params.items.len > 1 + MAX_REDUCTIONS) return null;

    // Identify `(iv, limit)` from unsigned loop bound compare (`iv < limit`).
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

    // If there's a store, every load must precede it (no post-store loads).
    if (store_pos) |sp| {
        if (last_load_pos) |lp_pos| {
            if (lp_pos > sp) return null;
        }
    }

    var matched: MatchedLoop = .{
        .header = header,
        .body = body,
        .exit_bb = exit_bb,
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

        if (!validateVecExpr(func, cfg, &matched, val_id, vec_cfg, 0, false)) return null;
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
        // STRICT IEEE-754 SAFETY: never reassociate single-accumulator float reductions!
        if (!p_ty.isInt() or p_ty == .i1 or p_ty == .i128) return null;
        if (elem_ty == .void) {
            elem_ty = p_ty;
        } else if (elem_ty != p_ty) {
            return null;
        }

        const upd_id = back_args[pi];
        const upd = func.instConst(upd_id);
        if (upd.block != body or upd.ty != p_ty) return null;

        var red_bin_op: VecBinOp = undefined;
        var red_red_op: VecRedOp = undefined;
        var red_cond_id: InstId = .none;
        var rhs_expr: InstId = .none;

        if (reductionOps(upd.op)) |rops| {
            red_bin_op = rops.bin;
            red_red_op = rops.red;
            rhs_expr = if (upd.data.bin.a == pid and upd.data.bin.b != pid)
                upd.data.bin.b
            else if (upd.data.bin.b == pid and upd.data.bin.a != pid)
                upd.data.bin.a
            else
                return null;
        } else if (matchIntMinMax(func, upd_id, vec_cfg)) |mm| {
            red_bin_op = mm.bin_op;
            red_red_op = mm.red_op;
            red_cond_id = mm.cond_id;
            rhs_expr = if (mm.a == pid and mm.b != pid)
                mm.b
            else if (mm.b == pid and mm.a != pid)
                mm.a
            else
                return null;
        } else {
            return null;
        }

        // `pid` must ONLY be used inside `body` by `upd_id` (and `red_cond_id` for min/max)!
        const ParamUseCheck = struct {
            target: InstId,
            allowed_inst: InstId,
            allowed_cond: InstId,
            cur_inst: InstId = .none,
            bad: bool = false,

            fn check(self: *@This(), used: InstId) error{}!void {
                if (used == self.target and self.cur_inst != self.allowed_inst and self.cur_inst != self.allowed_cond) {
                    self.bad = true;
                }
            }
        };
        var puc: ParamUseCheck = .{ .target = pid, .allowed_inst = upd_id, .allowed_cond = red_cond_id };
        for (body_blk.insts.items) |bi| {
            puc.cur_inst = bi;
            func.forEachOperand(func.instConst(bi), &puc, error{}, ParamUseCheck.check) catch unreachable;
            if (puc.bad) return null;
        }

        matched.reductions[matched.num_reductions] = .{
            .param_idx = @intCast(pi),
            .param_id = pid,
            .update_id = upd_id,
            .cond_id = red_cond_id,
            .rhs_expr = rhs_expr,
            .op = upd.op,
            .vec_bin_op = red_bin_op,
            .vec_red_op = red_red_op,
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
        if (!validateVecExpr(func, cfg, &matched, r.rhs_expr, vec_cfg, 0, false)) return null;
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
    allow_const_iv_shift: bool,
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
            const addr = matchStridedAddr(
                func,
                cfg,
                m.header,
                m.body,
                m.iv_id,
                m.elem_bytes,
                inst.data.load.ptr,
                inst.data.load.off,
                allow_const_iv_shift,
            ) orelse return false;
            return recordLoad(m, expr_id, addr);
        },
        .zext, .sext => {
            const wl = matchWidenedLoad(func, cfg, m.header, m.body, m.iv_id, m.elem_ty, expr_id, vec_cfg, allow_const_iv_shift) orelse return false;
            return recordLoad(m, wl.load_id, wl.addr);
        },
        .add, .sub, .mul, .bit_and, .bit_or, .bit_xor, .fadd, .fsub, .fmul => {
            if (scalarBinToVecBin(inst.op, m.elem_ty, vec_cfg) == null) return false;
            return validateVecExpr(func, cfg, m, inst.data.bin.a, vec_cfg, depth + 1, allow_const_iv_shift) and
                validateVecExpr(func, cfg, m, inst.data.bin.b, vec_cfg, depth + 1, allow_const_iv_shift);
        },
        .fma => {
            if (!vec_cfg.has_fma or !m.elem_ty.isFloat()) return false;
            return validateVecExpr(func, cfg, m, inst.data.fma.a, vec_cfg, depth + 1, allow_const_iv_shift) and
                validateVecExpr(func, cfg, m, inst.data.fma.b, vec_cfg, depth + 1, allow_const_iv_shift) and
                validateVecExpr(func, cfg, m, inst.data.fma.c, vec_cfg, depth + 1, allow_const_iv_shift);
        },
        .select => {
            if (matchIntMinMax(func, expr_id, vec_cfg)) |mm| {
                return validateVecExpr(func, cfg, m, mm.a, vec_cfg, depth + 1, allow_const_iv_shift) and
                    validateVecExpr(func, cfg, m, mm.b, vec_cfg, depth + 1, allow_const_iv_shift);
            }
            if (matchVecSelect(func, expr_id, m.elem_ty, vec_cfg)) |vs| {
                return validateVecExpr(func, cfg, m, vs.ca, vec_cfg, depth + 1, allow_const_iv_shift) and
                    validateVecExpr(func, cfg, m, vs.cb, vec_cfg, depth + 1, allow_const_iv_shift) and
                    validateVecExpr(func, cfg, m, vs.t, vec_cfg, depth + 1, allow_const_iv_shift) and
                    validateVecExpr(func, cfg, m, vs.f, vec_cfg, depth + 1, allow_const_iv_shift);
            }
            return false;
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
        .load, .zext, .sext => {},
        .add, .sub, .mul, .bit_and, .bit_or, .bit_xor, .fadd, .fsub, .fmul => {
            assert(scalarBinToVecBin(inst.op, m.elem_ty, vec_cfg) != null);
            try collectSplats(gpa, func, pre_bb, cache, m, inst.data.bin.a, vec_ty, vec_cfg);
            try collectSplats(gpa, func, pre_bb, cache, m, inst.data.bin.b, vec_ty, vec_cfg);
        },
        .fma => {
            try collectSplats(gpa, func, pre_bb, cache, m, inst.data.fma.a, vec_ty, vec_cfg);
            try collectSplats(gpa, func, pre_bb, cache, m, inst.data.fma.b, vec_ty, vec_cfg);
            try collectSplats(gpa, func, pre_bb, cache, m, inst.data.fma.c, vec_ty, vec_cfg);
        },
        .select => {
            if (matchIntMinMax(func, expr_id, vec_cfg)) |mm| {
                try collectSplats(gpa, func, pre_bb, cache, m, mm.a, vec_ty, vec_cfg);
                try collectSplats(gpa, func, pre_bb, cache, m, mm.b, vec_ty, vec_cfg);
            } else {
                const vs = matchVecSelect(func, expr_id, m.elem_ty, vec_cfg).?;
                try collectSplats(gpa, func, pre_bb, cache, m, vs.ca, vec_ty, vec_cfg);
                try collectSplats(gpa, func, pre_bb, cache, m, vs.cb, vec_ty, vec_cfg);
                try collectSplats(gpa, func, pre_bb, cache, m, vs.t, vec_ty, vec_cfg);
                try collectSplats(gpa, func, pre_bb, cache, m, vs.f, vec_ty, vec_cfg);
            }
        },
        else => unreachable,
    }
}

const BasePtrKey = struct {
    base: InstId,
    shift: u3,
};
const BasePtrCache = std.AutoHashMapUnmanaged(BasePtrKey, InstId);

/// Caches `v_iv << shift` per shift amount (`0..3`) and `ptr_add(base, iv_byte_off)` per `(base, shift)`
/// inside a single vectorized loop body so mixed-width loads (`vload_ext` + normal `load`/`store`)
/// share address calculations cleanly.
const LoopAddrCache = struct {
    v_iv: InstId,
    ptr_int_ty: ScalarType,
    shift_consts: [4]InstId = .{ .none, .none, .none, .none },
    iv_offs: [4]InstId = .{ .none, .none, .none, .none },
    base_ptrs: BasePtrCache = .empty,

    fn deinit(self: *LoopAddrCache, gpa: Allocator) void {
        self.base_ptrs.deinit(gpa);
    }

    fn getIvOff(self: *LoopAddrCache, gpa: Allocator, func: *Func, pre_bb: BlockId, loop_bb: BlockId, shift: u3) Allocator.Error!InstId {
        if (shift == 0) return self.v_iv;
        if (self.iv_offs[shift] != .none) return self.iv_offs[shift];
        if (self.shift_consts[shift] == .none) {
            self.shift_consts[shift] = try func.addIconst(gpa, pre_bb, self.ptr_int_ty, shift);
        }
        const off = try func.appendInst(gpa, loop_bb, .shl, self.ptr_int_ty, .{
            .bin = .{ .a = self.v_iv, .b = self.shift_consts[shift] },
        });
        self.iv_offs[shift] = off;
        return off;
    }

    fn getBasePtr(self: *LoopAddrCache, gpa: Allocator, func: *Func, pre_bb: BlockId, loop_bb: BlockId, base: InstId, shift: u3) Allocator.Error!InstId {
        const key: BasePtrKey = .{ .base = base, .shift = shift };
        if (self.base_ptrs.get(key)) |p| return p;
        const iv_off = try self.getIvOff(gpa, func, pre_bb, loop_bb, shift);
        const p = try func.appendInst(gpa, loop_bb, .ptr_add, .ptr, .{
            .bin = .{ .a = base, .b = iv_off },
        });
        try self.base_ptrs.put(gpa, key, p);
        return p;
    }
};

fn emitVecExpr(
    gpa: Allocator,
    func: *Func,
    pre_bb: BlockId,
    loop_bb: BlockId,
    m: *const MatchedLoop,
    expr_id: InstId,
    vec_ty: ScalarType,
    lanes: u32,
    vec_cfg: VecConfig,
    splat_cache: *const SplatCache,
    addr_cache: *LoopAddrCache,
    unroll_idx: u32,
) Allocator.Error!InstId {
    const inst = func.instConst(expr_id).*;
    if (isOutsideLoop(func, expr_id, m.header, m.body) or inst.op == .iconst or inst.op == .fconst) {
        return splat_cache.get(expr_id).?;
    }
    switch (inst.op) {
        .load => {
            const allow_shift = m.kind == .slp_accum;
            // Re-extract `(base, const_off)` for this load.
            const ptr_inst = func.instConst(inst.data.load.ptr);
            const addr_info: struct { base: InstId, off: i32 } = if (!allow_shift)
                .{ .base = ptr_inst.data.bin.a, .off = inst.data.load.off }
            else blk: {
                const a = matchStridedAddrExactBaseOff(func, m.header, m.body, m.iv_id, m.elem_bytes, inst.data.load.ptr, inst.data.load.off);
                break :blk .{ .base = a.base, .off = a.const_off };
            };
            const elem_ptr = try addr_cache.getBasePtr(gpa, func, pre_bb, loop_bb, addr_info.base, m.elem_shift);
            const lane_byte_disp: i32 = @intCast(unroll_idx * lanes * m.elem_bytes);
            const total_off: i32 = addr_info.off + lane_byte_disp;
            return try func.appendInst(gpa, loop_bb, .load, vec_ty, .{
                .load = .{ .ptr = elem_ptr, .off = total_off, .flags = MemFlags.fromAlign(1) },
            });
        },
        .zext, .sext => {
            const ld = func.instConst(inst.data.un.a);
            const src_elem = scalarToVecElem(ld.ty).?;
            const src_eb = src_elem.byteSize();
            const allow_shift = m.kind == .slp_accum;
            const addr_info: struct { base: InstId, off: i32 } = if (!allow_shift)
                .{ .base = func.instConst(ld.data.load.ptr).data.bin.a, .off = ld.data.load.off }
            else blk: {
                const a = matchStridedAddrExactBaseOff(func, m.header, m.body, m.iv_id, src_eb, ld.data.load.ptr, ld.data.load.off);
                break :blk .{ .base = a.base, .off = a.const_off };
            };
            const elem_ptr = try addr_cache.getBasePtr(gpa, func, pre_bb, loop_bb, addr_info.base, elemShift(src_eb));
            const lane_byte_disp: i32 = @intCast(unroll_idx * lanes * src_eb);
            const total_off: i32 = addr_info.off + lane_byte_disp;
            return try func.appendInst(gpa, loop_bb, .vload_ext, vec_ty, .{
                .vload_ext = .{
                    .src_elem = src_elem,
                    .dst_elem = m.vec_elem,
                    .signed = inst.op == .sext,
                    .flags = MemFlags.fromAlign(1),
                    .ptr = elem_ptr,
                    .off = total_off,
                },
            });
        },
        .add, .sub, .mul, .bit_and, .bit_or, .bit_xor, .fadd, .fsub, .fmul => {
            const vop = scalarBinToVecBin(inst.op, m.elem_ty, vec_cfg).?;
            const va = try emitVecExpr(gpa, func, pre_bb, loop_bb, m, inst.data.bin.a, vec_ty, lanes, vec_cfg, splat_cache, addr_cache, unroll_idx);
            const vb = try emitVecExpr(gpa, func, pre_bb, loop_bb, m, inst.data.bin.b, vec_ty, lanes, vec_cfg, splat_cache, addr_cache, unroll_idx);
            return try func.appendInst(gpa, loop_bb, .vbin, vec_ty, .{
                .vbin = .{ .op = vop, .elem = m.vec_elem, .a = va, .b = vb },
            });
        },
        .fma => {
            const va = try emitVecExpr(gpa, func, pre_bb, loop_bb, m, inst.data.fma.a, vec_ty, lanes, vec_cfg, splat_cache, addr_cache, unroll_idx);
            const vb = try emitVecExpr(gpa, func, pre_bb, loop_bb, m, inst.data.fma.b, vec_ty, lanes, vec_cfg, splat_cache, addr_cache, unroll_idx);
            const vc = try emitVecExpr(gpa, func, pre_bb, loop_bb, m, inst.data.fma.c, vec_ty, lanes, vec_cfg, splat_cache, addr_cache, unroll_idx);
            return try func.appendInst(gpa, loop_bb, .vfma, vec_ty, .{
                .vfma = .{ .elem = m.vec_elem, .a = va, .b = vb, .c = vc },
            });
        },
        .select => {
            if (matchIntMinMax(func, expr_id, vec_cfg)) |mm| {
                const va = try emitVecExpr(gpa, func, pre_bb, loop_bb, m, mm.a, vec_ty, lanes, vec_cfg, splat_cache, addr_cache, unroll_idx);
                const vb = try emitVecExpr(gpa, func, pre_bb, loop_bb, m, mm.b, vec_ty, lanes, vec_cfg, splat_cache, addr_cache, unroll_idx);
                return try func.appendInst(gpa, loop_bb, .vbin, vec_ty, .{
                    .vbin = .{ .op = mm.bin_op, .elem = m.vec_elem, .a = va, .b = vb },
                });
            }
            const vs = matchVecSelect(func, expr_id, m.elem_ty, vec_cfg).?;
            const vca = try emitVecExpr(gpa, func, pre_bb, loop_bb, m, vs.ca, vec_ty, lanes, vec_cfg, splat_cache, addr_cache, unroll_idx);
            const vcb = try emitVecExpr(gpa, func, pre_bb, loop_bb, m, vs.cb, vec_ty, lanes, vec_cfg, splat_cache, addr_cache, unroll_idx);
            const vt = try emitVecExpr(gpa, func, pre_bb, loop_bb, m, vs.t, vec_ty, lanes, vec_cfg, splat_cache, addr_cache, unroll_idx);
            const vf = try emitVecExpr(gpa, func, pre_bb, loop_bb, m, vs.f, vec_ty, lanes, vec_cfg, splat_cache, addr_cache, unroll_idx);
            const mask = try func.appendInst(gpa, loop_bb, .vcmp, vec_ty, .{
                .vcmp = .{ .elem = m.vec_elem, .is_float = vs.is_float, .cond = vs.cond_u8, .a = vca, .b = vcb },
            });
            return try func.appendInst(gpa, loop_bb, .vselect, vec_ty, .{
                .vselect = .{ .elem = m.vec_elem, .mask = mask, .t = vt, .f = vf },
            });
        },
        else => unreachable,
    }
}

/// Re-extracts `(base, const_off)` for a previously validated SLP load (without needing CFG).
fn matchStridedAddrExactBaseOff(
    func: *const Func,
    header: BlockId,
    body: BlockId,
    iv: InstId,
    elem_bytes: u32,
    ptr_id: InstId,
    load_off: i32,
) UnitStrideAddr {
    const ptr_inst = func.instConst(ptr_id);
    var base = ptr_inst.data.bin.a;
    var off_id = ptr_inst.data.bin.b;
    var extra_byte_off: i64 = load_off;
    if (getConstInt(func, off_id)) |c_bytes| {
        const inner = func.instConst(base);
        extra_byte_off += @as(i64, @bitCast(c_bytes));
        base = inner.data.bin.a;
        off_id = inner.data.bin.b;
    }
    const oi0 = func.instConst(off_id);
    if (oi0.op == .add and oi0.block == body) {
        if (getConstInt(func, oi0.data.bin.b)) |c| {
            if (matchIvPlusConst(func, body, iv, off_id) == null) {
                extra_byte_off += @as(i64, @bitCast(c));
                off_id = oi0.data.bin.a;
            }
        }
    }
    _ = header;
    const elem_delta: i64 = blk: {
        if (elem_bytes == 1) {
            if (off_id == iv) break :blk 0;
            if (matchIvPlusConst(func, body, iv, off_id)) |d| break :blk d;
            const oi = func.instConst(off_id);
            break :blk matchIvPlusConst(func, body, iv, oi.data.bin.a).?;
        }
        const oi = func.instConst(off_id);
        if (oi.op == .shl) break :blk matchIvPlusConst(func, body, iv, oi.data.bin.a).?;
        if (isConstVal(func, oi.data.bin.b, elem_bytes)) {
            break :blk matchIvPlusConst(func, body, iv, oi.data.bin.a).?;
        }
        break :blk matchIvPlusConst(func, body, iv, oi.data.bin.b).?;
    };
    return .{
        .base = base,
        .const_off = @intCast(extra_byte_off + elem_delta * @as(i64, elem_bytes)),
        .elem_bytes = elem_bytes,
    };
}

fn emitInitVecAcc(
    gpa: Allocator,
    func: *Func,
    bb: BlockId,
    vec_ty: ScalarType,
    m: *const MatchedLoop,
    red: ReductionInfo,
    in_scalar_acc: InstId,
) Allocator.Error!InstId {
    switch (red.vec_red_op) {
        .smin, .smax, .umin, .umax => {
            // Min/max is idempotent: seeding every lane with the incoming scalar accumulator
            // preserves exact semantics without materializing signed/unsigned sentinel constants.
            return try func.appendInst(gpa, bb, .vsplat, vec_ty, .{
                .vsplat = .{ .elem = m.vec_elem, .a = in_scalar_acc },
            });
        },
        .bit_and => {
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
        },
        else => return try func.appendInst(gpa, bb, .vzero, vec_ty, .{ .none = {} }),
    }
}

fn emitCombineScalarRed(
    gpa: Allocator,
    func: *Func,
    exit_bb: BlockId,
    elem_ty: ScalarType,
    red: ReductionInfo,
    a: InstId,
    b: InstId,
) Allocator.Error!InstId {
    switch (red.vec_red_op) {
        .smin, .smax, .umin, .umax => {
            const cond_op: ICmpCond = switch (red.vec_red_op) {
                .smin => .slt,
                .smax => .sgt,
                .umin => .ult,
                .umax => .ugt,
                else => unreachable,
            };
            const cmp = try func.appendInst(gpa, exit_bb, .icmp, .i1, .{
                .icmp = .{ .cond = cond_op, .a = a, .b = b },
            });
            return try func.appendInst(gpa, exit_bb, .select, elem_ty, .{
                .select = .{ .cond = cmp, .t = a, .f = b },
            });
        },
        else => return try func.appendInst(gpa, exit_bb, red.op, elem_ty, .{
            .bin = .{ .a = a, .b = b },
        }),
    }
}

fn emitVecLoopStage(
    gpa: Allocator,
    func: *Func,
    m: *const MatchedLoop,
    vec_ty: ScalarType,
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
            const init_vec = try emitInitVecAcc(gpa, func, init_bb, vec_ty, m, red, in_hdr_args[red.param_idx]);
            var u: u32 = 0;
            while (u < uf) : (u += 1) {
                try init_args.append(gpa, init_vec);
                v_acc_params[idx] = try func.addBlockParam(gpa, loop_bb, vec_ty);
                idx += 1;
            }
        }
    }

    // Reserve shift constants in `init_bb` BEFORE appending `init_bb`'s terminator!
    // Pre-populate shifts lazily via `LoopAddrCache` by appending loop body first, then `init_bb`'s jmp.
    var addr_cache: LoopAddrCache = .{ .v_iv = v_iv, .ptr_int_ty = ptr_int_ty };
    defer addr_cache.deinit(gpa);

    var v_acc_nexts: [MAX_REDUCTIONS * 4]InstId = undefined;
    var u: u32 = 0;
    while (u < uf) : (u += 1) {
        switch (m.kind) {
            .reduction => {
                for (m.reductions[0..m.num_reductions], 0..) |red, ri| {
                    const slot = ri * @as(usize, uf) + u;
                    const vrhs = try emitVecExpr(gpa, func, init_bb, loop_bb, m, red.rhs_expr, vec_ty, lanes, vec_cfg, splat_cache, &addr_cache, u);
                    v_acc_nexts[slot] = try func.appendInst(gpa, loop_bb, .vbin, vec_ty, .{
                        .vbin = .{ .op = red.vec_bin_op, .elem = m.vec_elem, .a = v_acc_params[slot], .b = vrhs },
                    });
                }
            },
            .store_map => {
                const vval = try emitVecExpr(gpa, func, init_bb, loop_bb, m, m.store_val, vec_ty, lanes, vec_cfg, splat_cache, &addr_cache, u);
                const dst_ptr = try addr_cache.getBasePtr(gpa, func, init_bb, loop_bb, m.store_addr.base, m.elem_shift);
                const total_off: i32 = m.store_addr.const_off + @as(i32, @intCast(u * lanes * m.elem_bytes));
                _ = try func.appendInst(gpa, loop_bb, .store, .void, .{
                    .store = .{ .ptr = dst_ptr, .val = vval, .off = total_off, .flags = MemFlags.fromAlign(1) },
                });
            },
            .slp_accum => unreachable,
        }
    }

    // Now that all shift constants have been appended to `init_bb`, emit `init_bb`'s terminator!
    _ = try func.addJmp(gpa, init_bb, loop_bb, init_args.items);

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
            exit_hdr_args[red.param_idx] = try emitCombineScalarRed(gpa, func, exit_bb, m.elem_ty, red, in_hdr_args[red.param_idx], hred);
        }
    }

    _ = limit_val;
    _ = try func.addJmp(gpa, exit_bb, next_target, exit_hdr_args[0..num_hdr_params]);
}

/// Remaps a cached `InstId` through `replace_map` if present in bounds.
fn remapInstId(replace_map: []const InstId, id: InstId) InstId {
    if (id == .none or id.index() >= replace_map.len) return id;
    return replace_map[id.index()];
}

/// Vectorizes a matched SLP lane-parallel multi-accumulator loop (`kind == .slp_accum`)
/// while preserving the EXACT original trip count and per-lane operation order (100% strict
/// IEEE-754 bit-exact for floating-point accumulators, zero scalar tail required).
fn vectorizeSlpLoop(
    gpa: Allocator,
    func: *Func,
    m: *const MatchedLoop,
    vec_cfg: VecConfig,
    remaining_cands: []MatchedLoop,
    remaining_fast_cands: []FastArmLoop,
) Allocator.Error!void {
    const ptr_int_ty = func.target.ptrIntType();
    const vec_bytes: u32 = vec_cfg.vec_bytes;
    const vec_ty: ScalarType = if (vec_bytes == 32) .v256 else .v128;
    const lanes: u32 = vec_bytes / m.elem_bytes;
    const num_vecs: u32 = @as(u32, m.slp_count) / lanes;
    assert(num_vecs >= 1 and num_vecs <= 4);

    // Snapshot original header params & live exit target/args before creating new blocks.
    // Why we read `live_exit_bb` from `orig_br` instead of `m.exit_bb`: if an earlier loop
    // candidate (`L2`) was processed before this loop (`L1`) and `L1` exited directly into
    // `L2.header`, `L2`'s `redirectOutsidePreds` already retargeted `orig_br` to `L2`'s new
    // entry block (`pack_bb`/`entry_bb`), making cached `m.exit_bb` stale.
    var orig_hdr_params: [1 + MAX_SLP_LANES]InstId = undefined;
    var hdr_param_tys: [1 + MAX_SLP_LANES]ScalarType = undefined;
    const num_hdr_params = func.blockConst(m.header).params.items.len;
    for (func.blockConst(m.header).params.items, 0..) |pid, pi| {
        orig_hdr_params[pi] = pid;
        hdr_param_tys[pi] = func.instConst(pid).ty;
    }

    const orig_term = func.instConst(func.blockConst(m.header).terminator().?);
    const orig_br = func.getBrIf(orig_term.data.br_if.payload);
    const live_exit_bb = if (m.slp_body_on_then) orig_br.else_bb else orig_br.then_bb;
    const orig_exit_range = if (m.slp_body_on_then) orig_br.else_args else orig_br.then_args;
    const orig_exit_args = try gpa.dupe(InstId, func.extraInsts(orig_exit_range));
    defer gpa.free(orig_exit_args);

    // Fast single-IV path for `.iv_plus_k_ule_limit` (`while (i + K <= limit)`):
    // Guard `K <= limit <= M - K` (single unsigned check `(limit -% K) <= M - 2*K`) AND
    // `init_iv <= limit - K` once in `entry_bb`, then run a single-IV bottom-tested
    // `vec_body` comparing `v_iv_next <= limit_adj`!
    //
    // Why this is both faster and 100% wraparound-sound:
    // - Eliminates the 2nd live induction variable `i + K`, the 3-move swap cycle on the
    //   backedge, and the extra unconditional `jmp` (e.g. `dot_f64` shrinks to 6 insns/iter!).
    // - Whenever `limit < K`, `init_iv > limit - K`, or `limit > M - K` (wrapping edge case),
    //   `entry_bb` jumps directly to `m.header` (preserving exact original semantics for all
    //   2^W inputs and avoiding `vzero`/`vzeroupper` when `limit < K`).
    // - On exit from `vec_body`, `v_iv_next` satisfies `limit - K < v_iv_next <= limit <= M - K`,
    //   so `unpack_bb -> m.header(unpacked)` exits `m.header` on the very first check and keeps
    //   `m.header` dominating `live_exit_bb` (zero rewriting of `orig_hdr_params` needed).
    if (m.slp_bound_mode == .iv_plus_k_ule_limit) {
        const entry_bb = try func.addBlock(gpa);
        var entry_params: [1 + MAX_SLP_LANES]InstId = undefined;
        for (0..num_hdr_params) |pi| {
            entry_params[pi] = try func.addBlockParam(gpa, entry_bb, hdr_param_tys[pi]);
        }
        redirectOutsidePreds(func, m.header, m.body, entry_bb);

        const c_step = try func.addIconst(gpa, entry_bb, ptr_int_ty, m.slp_count);
        const limit_val: InstId = if (m.limit_in_header_const) |imm|
            try func.addIconst(gpa, entry_bb, ptr_int_ty, imm)
        else
            m.limit_id;
        const limit_adj = try func.appendInst(gpa, entry_bb, .sub, ptr_int_ty, .{
            .bin = .{ .a = limit_val, .b = c_step },
        });
        const max_u: u64 = if (ptr_int_ty == .i64) std.math.maxInt(u64) else std.math.maxInt(u32);
        const c_max_adj = try func.addIconst(gpa, entry_bb, ptr_int_ty, max_u - 2 * @as(u64, m.slp_count));
        const in_range = try func.appendInst(gpa, entry_bb, .icmp, .i1, .{
            .icmp = .{ .cond = .ule, .a = limit_adj, .b = c_max_adj },
        });
        const init_iv = entry_params[m.iv_param_idx];
        const has_trip = try func.appendInst(gpa, entry_bb, .icmp, .i1, .{
            .icmp = .{ .cond = .ule, .a = init_iv, .b = limit_adj },
        });
        const can_vec = try func.appendInst(gpa, entry_bb, .bit_and, .i1, .{
            .bin = .{ .a = in_range, .b = has_trip },
        });

        const pack_bb = try func.addBlock(gpa);
        const vec_body = try func.addBlock(gpa);
        const unpack_bb = try func.addBlock(gpa);
        _ = try func.addBrIf(gpa, entry_bb, can_vec, pack_bb, &.{}, m.header, entry_params[0..num_hdr_params]);

        var splat_cache: SplatCache = .empty;
        defer splat_cache.deinit(gpa);
        try collectSplats(gpa, func, pack_bb, &splat_cache, m, m.slp_lanes[0].rhs_expr, vec_ty, vec_cfg);

        var v_inits: [4]InstId = undefined;
        for (0..num_vecs) |g| {
            var acc_v = try func.appendInst(gpa, pack_bb, .vzero, vec_ty, .{ .none = {} });
            for (0..lanes) |l| {
                const lane_info = m.slp_lanes[g * lanes + l];
                const init_scalar = entry_params[lane_info.param_idx];
                acc_v = try func.appendInst(gpa, pack_bb, .vinsert, vec_ty, .{
                    .vinsert = .{ .elem = m.vec_elem, .lane = @intCast(l), .vec = acc_v, .val = init_scalar },
                });
            }
            v_inits[g] = acc_v;
        }

        const v_iv = try func.addBlockParam(gpa, vec_body, ptr_int_ty);
        var v_acc_params: [4]InstId = undefined;
        for (0..num_vecs) |g| {
            v_acc_params[g] = try func.addBlockParam(gpa, vec_body, vec_ty);
        }

        var addr_cache: LoopAddrCache = .{ .v_iv = v_iv, .ptr_int_ty = ptr_int_ty };
        defer addr_cache.deinit(gpa);

        var v_acc_nexts: [4]InstId = undefined;
        for (0..num_vecs) |g| {
            const vrhs = try emitVecExpr(gpa, func, pack_bb, vec_body, m, m.slp_lanes[0].rhs_expr, vec_ty, lanes, vec_cfg, &splat_cache, &addr_cache, @intCast(g));
            v_acc_nexts[g] = try func.appendInst(gpa, vec_body, .vbin, vec_ty, .{
                .vbin = .{ .op = m.slp_vec_bin_op, .elem = m.vec_elem, .a = v_acc_params[g], .b = vrhs },
            });
        }
        const v_iv_next = try func.appendInst(gpa, vec_body, .add, ptr_int_ty, .{
            .bin = .{ .a = v_iv, .b = c_step },
        });
        const more = try func.appendInst(gpa, vec_body, .icmp, .i1, .{
            .icmp = .{ .cond = .ule, .a = v_iv_next, .b = limit_adj },
        });

        var next_args: [5]InstId = undefined;
        next_args[0] = v_iv_next;
        for (0..num_vecs) |g| next_args[1 + g] = v_acc_nexts[g];
        _ = try func.addBrIf(gpa, vec_body, more, vec_body, next_args[0 .. 1 + num_vecs], unpack_bb, next_args[0 .. 1 + num_vecs]);

        var pack_args: [5]InstId = undefined;
        pack_args[0] = init_iv;
        for (0..num_vecs) |g| pack_args[1 + g] = v_inits[g];
        _ = try func.addJmp(gpa, pack_bb, vec_body, pack_args[0 .. 1 + num_vecs]);

        const out_iv = try func.addBlockParam(gpa, unpack_bb, ptr_int_ty);
        var out_accs: [4]InstId = undefined;
        for (0..num_vecs) |g| {
            out_accs[g] = try func.addBlockParam(gpa, unpack_bb, vec_ty);
        }
        var unpacked: [1 + MAX_SLP_LANES]InstId = undefined;
        unpacked[m.iv_param_idx] = out_iv;
        for (0..num_vecs) |g| {
            for (0..lanes) |l| {
                const lane_info = m.slp_lanes[g * lanes + l];
                unpacked[lane_info.param_idx] = try func.appendInst(gpa, unpack_bb, .vextract, m.elem_ty, .{
                    .vextract = .{ .elem = m.vec_elem, .lane = @intCast(l), .a = out_accs[g] },
                });
            }
        }
        _ = try func.addJmp(gpa, unpack_bb, m.header, unpacked[0..num_hdr_params]);
        return;
    }

    // 1. `pack_bb`: receive original header params, pack K scalars into `num_vecs` vector accumulators,
    //    and hoist all loop-invariant scalar broadcasts.
    const pack_bb = try func.addBlock(gpa);
    var pack_params: [1 + MAX_SLP_LANES]InstId = undefined;
    for (0..num_hdr_params) |pi| {
        pack_params[pi] = try func.addBlockParam(gpa, pack_bb, hdr_param_tys[pi]);
    }
    redirectOutsidePreds(func, m.header, m.body, pack_bb);

    var splat_cache: SplatCache = .empty;
    defer splat_cache.deinit(gpa);
    try collectSplats(gpa, func, pack_bb, &splat_cache, m, m.slp_lanes[0].rhs_expr, vec_ty, vec_cfg);

    var v_inits: [4]InstId = undefined;
    for (0..num_vecs) |g| {
        var acc_v = try func.appendInst(gpa, pack_bb, .vzero, vec_ty, .{ .none = {} });
        for (0..lanes) |l| {
            const lane_info = m.slp_lanes[g * lanes + l];
            const init_scalar = pack_params[lane_info.param_idx];
            acc_v = try func.appendInst(gpa, pack_bb, .vinsert, vec_ty, .{
                .vinsert = .{ .elem = m.vec_elem, .lane = @intCast(l), .vec = acc_v, .val = init_scalar },
            });
        }
        v_inits[g] = acc_v;
    }
    const c_step = try func.addIconst(gpa, pack_bb, ptr_int_ty, m.slp_count);
    const limit_val: InstId = if (m.limit_in_header_const) |imm|
        try func.addIconst(gpa, pack_bb, ptr_int_ty, imm)
    else
        m.limit_id;

    // 2. `vec_hdr`, `vec_body`, `unpack_bb`.
    const vec_hdr = try func.addBlock(gpa);
    const vec_body = try func.addBlock(gpa);
    const unpack_bb = try func.addBlock(gpa);

    const v_iv = try func.addBlockParam(gpa, vec_hdr, ptr_int_ty);
    var v_acc_params: [4]InstId = undefined;
    for (0..num_vecs) |g| {
        v_acc_params[g] = try func.addBlockParam(gpa, vec_hdr, vec_ty);
    }

    // Build `vec_hdr` condition for `.iv_ult_limit` (`.iv_plus_k_ule_limit` returned above).
    assert(m.slp_bound_mode == .iv_ult_limit);
    const hdr_cond = try func.appendInst(gpa, vec_hdr, .icmp, .i1, .{
        .icmp = .{ .cond = .ult, .a = v_iv, .b = limit_val },
    });
    _ = try func.addBrIf(gpa, vec_hdr, hdr_cond, vec_body, &.{}, unpack_bb, &.{});

    // 3. `vec_body`: execute lane-parallel vector updates for each vector group `0..num_vecs-1`.
    var addr_cache: LoopAddrCache = .{ .v_iv = v_iv, .ptr_int_ty = ptr_int_ty };
    defer addr_cache.deinit(gpa);

    var v_acc_nexts: [4]InstId = undefined;
    for (0..num_vecs) |g| {
        const vrhs = try emitVecExpr(gpa, func, pack_bb, vec_body, m, m.slp_lanes[0].rhs_expr, vec_ty, lanes, vec_cfg, &splat_cache, &addr_cache, @intCast(g));
        v_acc_nexts[g] = try func.appendInst(gpa, vec_body, .vbin, vec_ty, .{
            .vbin = .{ .op = m.slp_vec_bin_op, .elem = m.vec_elem, .a = v_acc_params[g], .b = vrhs },
        });
    }
    const v_iv_next = try func.appendInst(gpa, vec_body, .add, ptr_int_ty, .{ .bin = .{ .a = v_iv, .b = c_step } });

    var back_args: [5]InstId = undefined;
    back_args[0] = v_iv_next;
    for (0..num_vecs) |g| back_args[1 + g] = v_acc_nexts[g];
    _ = try func.addJmp(gpa, vec_body, vec_hdr, back_args[0 .. 1 + num_vecs]);

    // Finish `pack_bb` terminator now that all shift constants are appended to `pack_bb`.
    var pack_args: [5]InstId = undefined;
    pack_args[0] = pack_params[m.iv_param_idx];
    for (0..num_vecs) |g| pack_args[1 + g] = v_inits[g];
    _ = try func.addJmp(gpa, pack_bb, vec_hdr, pack_args[0 .. 1 + num_vecs]);

    // 4. `unpack_bb`: extract every scalar accumulator lane back out and forward to `m.exit_bb`.
    var unpacked: [1 + MAX_SLP_LANES]InstId = undefined;
    unpacked[m.iv_param_idx] = v_iv;
    for (0..num_vecs) |g| {
        for (0..lanes) |l| {
            const lane_info = m.slp_lanes[g * lanes + l];
            unpacked[lane_info.param_idx] = try func.appendInst(gpa, unpack_bb, .vextract, m.elem_ty, .{
                .vextract = .{ .elem = m.vec_elem, .lane = @intCast(l), .a = v_acc_params[g] },
            });
        }
    }

    // Map original `exit_args` (replacing any references to `orig_hdr_params` with `unpacked`).
    const mapped_exit_args = try gpa.alloc(InstId, orig_exit_args.len);
    defer gpa.free(mapped_exit_args);
    for (orig_exit_args, 0..) |ea, idx| {
        var repl = ea;
        for (0..num_hdr_params) |pi| {
            if (ea == orig_hdr_params[pi]) {
                repl = unpacked[pi];
                break;
            }
        }
        mapped_exit_args[idx] = repl;
    }
    _ = try func.addJmp(gpa, unpack_bb, live_exit_bb, mapped_exit_args);

    // If `m.exit_bb` had `m.header` as its sole predecessor, rewrite any direct outside-loop
    // references to `orig_hdr_params` across the function to use `unpacked` instead, and update
    // cached external-value `InstId`s on remaining pre-matched candidates so subsequent loops
    // don't emit references to the now-dead original header block params.
    if (m.exit_unique_pred) {
        const replace_map = try gpa.alloc(InstId, func.insts.items.len);
        defer gpa.free(replace_map);
        for (replace_map, 0..) |*slot, i| slot.* = InstId.fromIndex(@intCast(i));
        for (0..num_hdr_params) |pi| {
            replace_map[orig_hdr_params[pi].index()] = unpacked[pi];
        }
        for (func.blocks.items, 0..) |*blk, bi| {
            const bid = BlockId.fromIndex(@intCast(bi));
            if (bid == m.header or bid == m.body or bid == pack_bb or bid == vec_hdr or bid == vec_body or bid == unpack_bb) {
                continue;
            }
            for (blk.insts.items) |iid| {
                simplify_cfg.rewriteOperands(func, iid, replace_map);
            }
        }
        for (remaining_cands) |*rc| {
            rc.limit_id = remapInstId(replace_map, rc.limit_id);
            rc.store_val = remapInstId(replace_map, rc.store_val);
            rc.store_addr.base = remapInstId(replace_map, rc.store_addr.base);
            for (rc.load_bases[0..rc.num_load_bases]) |*lb| {
                lb.base = remapInstId(replace_map, lb.base);
            }
            for (rc.reductions[0..rc.num_reductions]) |*red| {
                red.rhs_expr = remapInstId(replace_map, red.rhs_expr);
            }
            for (rc.slp_lanes[0..rc.slp_count]) |*sl| {
                sl.rhs_expr = remapInstId(replace_map, sl.rhs_expr);
            }
        }
        for (remaining_fast_cands) |*fm| {
            fm.base_ptr = remapInstId(replace_map, fm.base_ptr);
            fm.limit_id = remapInstId(replace_map, fm.limit_id);
            for (fm.exit_args[0..fm.num_exit_args]) |*ea| {
                switch (ea.*) {
                    .invariant => |inv| ea.* = .{ .invariant = remapInstId(replace_map, inv) },
                    else => {},
                }
            }
        }
    }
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
        // Check if any source differs statically from `(dst_base, dst_const_off, dst_elem_bytes)`
        // and is NOT statically proven base-disjoint by alias analysis.
        var need_alias_check = false;
        for (m.load_bases[0..m.num_load_bases]) |lb| {
            if (lb.base == m.store_addr.base and lb.const_off == m.store_addr.const_off and lb.elem_bytes == m.elem_bytes) continue;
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
            const dst_byte_len: InstId = if (m.elem_shift > 0)
                try func.appendInst(gpa, vec_check, .shl, ptr_int_ty, .{ .bin = .{ .a = rem, .b = c_sh } })
            else
                rem;
            const dst_iv_bytes: InstId = if (m.elem_shift > 0)
                try func.appendInst(gpa, vec_check, .shl, ptr_int_ty, .{ .bin = .{ .a = iv_in, .b = c_sh } })
            else
                iv_in;

            const dst_ptr_start = try func.appendInst(gpa, vec_check, .ptr_add, .ptr, .{ .bin = .{ .a = m.store_addr.base, .b = dst_iv_bytes } });
            var dst_start = try func.appendInst(gpa, vec_check, .ptr_to_int, ptr_int_ty, .{ .un = .{ .a = dst_ptr_start } });
            if (m.store_addr.const_off != 0) {
                const off_u: u64 = @bitCast(@as(i64, m.store_addr.const_off));
                const mask: u64 = if (ptr_int_ty == .i64) std.math.maxInt(u64) else std.math.maxInt(u32);
                const c_off = try func.addIconst(gpa, vec_check, ptr_int_ty, off_u & mask);
                dst_start = try func.appendInst(gpa, vec_check, .add, ptr_int_ty, .{ .bin = .{ .a = dst_start, .b = c_off } });
            }

            for (m.load_bases[0..m.num_load_bases]) |lb| {
                const same_width = lb.elem_bytes == m.elem_bytes;
                if (same_width and lb.base == m.store_addr.base and lb.const_off == m.store_addr.const_off) continue;
                if (aa_opt) |aa| {
                    if (isStoreLoadPairDisjoint(aa, m.store_addr.base, lb.base)) continue;
                }
                const lb_shift = elemShift(lb.elem_bytes);
                const src_iv_bytes: InstId = if (same_width)
                    dst_iv_bytes
                else if (lb_shift > 0) blk: {
                    const c_lsh = try func.addIconst(gpa, vec_check, ptr_int_ty, lb_shift);
                    break :blk try func.appendInst(gpa, vec_check, .shl, ptr_int_ty, .{ .bin = .{ .a = iv_in, .b = c_lsh } });
                } else iv_in;
                const src_byte_len: InstId = if (same_width)
                    dst_byte_len
                else if (lb_shift > 0) blk: {
                    const c_lsh = try func.addIconst(gpa, vec_check, ptr_int_ty, lb_shift);
                    break :blk try func.appendInst(gpa, vec_check, .shl, ptr_int_ty, .{ .bin = .{ .a = rem, .b = c_lsh } });
                } else rem;

                const src_ptr_start = try func.appendInst(gpa, vec_check, .ptr_add, .ptr, .{ .bin = .{ .a = lb.base, .b = src_iv_bytes } });
                var src_start = try func.appendInst(gpa, vec_check, .ptr_to_int, ptr_int_ty, .{ .un = .{ .a = src_ptr_start } });
                if (lb.const_off != 0) {
                    const off_u: u64 = @bitCast(@as(i64, lb.const_off));
                    const mask: u64 = if (ptr_int_ty == .i64) std.math.maxInt(u64) else std.math.maxInt(u32);
                    const c_off = try func.addIconst(gpa, vec_check, ptr_int_ty, off_u & mask);
                    src_start = try func.appendInst(gpa, vec_check, .add, ptr_int_ty, .{ .bin = .{ .a = src_start, .b = c_off } });
                }
                // Wrap-free disjointness between `[dst_start, dst_start + dst_byte_len)` and
                // `[src_start, src_start + src_byte_len)`:
                //   `(src_start -% dst_start >= dst_byte_len) && (dst_start -% src_start >= src_byte_len)`.
                // In-place `dst_start == src_start` is also safe ONLY when `lb.elem_bytes == m.elem_bytes`.
                const d1 = try func.appendInst(gpa, vec_check, .sub, ptr_int_ty, .{ .bin = .{ .a = src_start, .b = dst_start } });
                const d2 = try func.appendInst(gpa, vec_check, .sub, ptr_int_ty, .{ .bin = .{ .a = dst_start, .b = src_start } });
                const ok1 = try func.appendInst(gpa, vec_check, .icmp, .i1, .{ .icmp = .{ .cond = .uge, .a = d1, .b = dst_byte_len } });
                const ok2 = try func.appendInst(gpa, vec_check, .icmp, .i1, .{ .icmp = .{ .cond = .uge, .a = d2, .b = src_byte_len } });
                const disj = try func.appendInst(gpa, vec_check, .bit_and, .i1, .{ .bin = .{ .a = ok1, .b = ok2 } });
                const pair_ok: InstId = if (same_width) blk: {
                    const same = try func.appendInst(gpa, vec_check, .icmp, .i1, .{ .icmp = .{ .cond = .eq, .a = dst_start, .b = src_start } });
                    break :blk try func.appendInst(gpa, vec_check, .bit_or, .i1, .{ .bin = .{ .a = same, .b = disj } });
                } else disj;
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
        .slp_accum => unreachable,
    }

    // 5. Register-pressure-aware unroll factor selection: reserve 3 vector scratch temps
    //    out of the 15 allocatable SIMD registers (`xmm0..xmm14`) so hoisting splats and
    //    unrolling accumulators never causes vector spills inside the hot loop.
    const cfg_uf: u32 = switch (vec_cfg.unroll_factor) {
        4 => 4,
        2 => 2,
        else => 1,
    };
    const splat_count: u32 = @intCast(splat_cache.count());
    const avail_vec_regs: u32 = if (splat_count < 12) 12 - splat_count else 1;
    const uf: u32 = switch (m.kind) {
        .reduction => blk: {
            const base_uf: u32 = if (m.num_reductions == 1)
                cfg_uf
            else if (m.num_reductions == 2)
                @min(cfg_uf, 2)
            else
                1;
            const max_by_regs: u32 = avail_vec_regs / @as(u32, m.num_reductions);
            if (base_uf >= 4 and max_by_regs >= 4) break :blk 4;
            if (base_uf >= 2 and max_by_regs >= 2) break :blk 2;
            break :blk 1;
        },
        .store_map => if (m.num_load_bases <= 2 and splat_count <= 4) @min(cfg_uf, 2) else 1,
        .slp_accum => unreachable,
    };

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

// ---------------------------------------------------------------------------
// Speculative Stride-1 Fast-Arm Vectorization
// ---------------------------------------------------------------------------

const MAX_FAST_ARM_PARAMS = 8;
const MAX_FAST_ARM_EXIT_ARGS = 8;
const MAX_FAST_ARM_PREDS = 3;

/// Normalized unsigned byte predicate driving a stride-1 fast-arm branch.
/// Each variant maps to a branchless horizontal reduction or `vmovemask` check over `v128`/`v256`.
const FastBytePred = enum(u8) {
    /// All bytes satisfy `b < C`.
    ult,
    /// All bytes satisfy `b <= C`.
    ule,
    /// All bytes satisfy `b > C`.
    ugt,
    /// All bytes satisfy `b >= C`.
    uge,
    /// All bytes satisfy `b != T` (constant or loop-invariant `i8`).
    ne,
};

/// One normalized unsigned byte predicate on the loaded byte `b` in a fast-arm guard chain.
const FastBytePredTerm = struct {
    pred: FastBytePred,
    /// Constant `u8` threshold when known at compile time; `null` for a loop-invariant `.i8`
    /// register (supported for `pred == .ne`, e.g. general `memchr(slice, needle)`).
    thresh_const: ?u8,
    /// SSA value of the threshold (constant `iconst` or dominating loop-invariant `.i8`).
    thresh_val: InstId,
};

/// Describes how one `header` block parameter evolves across a single fast-arm iteration.
const FastParamUpdate = struct {
    param_id: InstId = .none,
    back_arg: InstId = .none,
    /// Wrapping increment masked to the parameter's integer width (0 when unchanged).
    step: u64 = 0,
    /// True iff `step != 0`; unchanged parameters stay live from `header` without a `vec_body` phi.
    is_updated: bool = false,
};

/// Recipe for materializing a loop-exit edge argument at `vec_tail_check -> exit_bb`
/// (and at `fast_arm -> exit_bb` for top-tested loops).
const ExitArgKind = union(enum) {
    invariant: InstId,
    const_int: struct { ty: ScalarType, val: u64 },
    /// Value after the last completed fast iteration (`vacc_next[idx]` or `old_back_args[idx]`).
    param_after: u32,
    /// Value before the last completed fast iteration (`vacc_next[idx] -% step`), used only
    /// by bottom-tested exits that pass a header parameter directly instead of its incremented copy.
    param_before: u32,
};

/// Flat descriptor for a matched speculative stride-1 fast-arm byte-scanning loop.
///
/// Supports three fast-arm CFG shapes:
///   - Dedicated 1-pred 0-param `fast_arm` block (`!needs_edge_split`), rewritten in place.
///   - Shared merge `latch` block or direct backedge to `header` (`needs_edge_split`), where
///     only `tail_branch_bb`'s fast edge is split into a fresh `fast_arm_split` block so slow
///     paths remain untouched.
///   - Multi-predicate guard chains (`1..MAX_FAST_ARM_PREDS` predicates on the same loaded
///     byte `b`), including trailing `select`-folded `jmp latch(select(...))` blocks.
const FastArmLoop = struct {
    header: BlockId,
    /// First block in the guard chain containing `b = load i8 [ptr_add(base, iv)]`
    /// (`header` for bottom-tested loops, `body` for top-tested loops).
    branch_bb: BlockId,
    /// Final block of the guard chain whose terminator transitions to `fast_arm`.
    tail_branch_bb: BlockId,
    /// Dedicated fast-arm block (`!needs_edge_split`), or the shared merge latch / `header`
    /// targeted by `tail_branch_bb`'s fast edge (`needs_edge_split`).
    fast_arm: BlockId,
    needs_edge_split: bool,
    tail_is_select_jmp: bool,
    tail_fast_on_then: bool,
    tail_select_cond: InstId = .none,
    is_top_tested: bool,
    /// True when `vec_tail_check` may branch directly to `exit_bb` with remapped args.
    /// Always true for bottom-tested loops; false for top-tested loops that have external
    /// uses of loop-defined values reachable from `exit_bb` (they exit via `vec_step -> header`).
    can_exit_directly: bool,
    fast_back_on_then: bool,
    base_ptr: InstId,
    limit_id: InstId,
    limit_const: ?u64,
    iv_param_idx: u32,
    num_preds: u8,
    preds: [MAX_FAST_ARM_PREDS]FastBytePredTerm = undefined,
    num_params: u8,
    params: [MAX_FAST_ARM_PARAMS]FastParamUpdate = undefined,
    num_exit_args: u8 = 0,
    exit_args: [MAX_FAST_ARM_EXIT_ARGS]ExitArgKind = undefined,
};

/// Masks `val` to the low bit width of integer type `ty` so emitted `iconst` values
/// always satisfy `verify.zig`'s immediate range invariant.
fn maskIntToType(val: u64, ty: ScalarType, target: ir.TargetConfig) u64 {
    const bits = ty.bitSize(target);
    if (bits >= 64) return val;
    return val & ((@as(u64, 1) << @intCast(bits)) - 1);
}

/// Extracts a normalized unsigned predicate term testing `byte_val` against an `i8` constant
/// (any unsigned ordering or `ne`) or a dominating loop-invariant `i8` register (`ne` only),
/// inverting the condition when `fast_on_then` is false.
fn normalizeFastBytePred(
    func: *const Func,
    cfg: *const Cfg,
    lid: LoopId,
    header: BlockId,
    cond_inst: *const ir.Inst,
    byte_val: InstId,
    fast_on_then: bool,
) ?FastBytePredTerm {
    if (cond_inst.op != .icmp) return null;
    const a = cond_inst.data.icmp.a;
    const b = cond_inst.data.icmp.b;
    var eff_cond: ICmpCond = cond_inst.data.icmp.cond;
    const thresh_id: InstId = if (a == byte_val)
        b
    else if (b == byte_val) blk: {
        eff_cond = eff_cond.swap();
        break :blk a;
    } else return null;

    const thresh_inst = func.instConst(thresh_id);
    if (thresh_inst.ty != .i8) return null;

    if (!fast_on_then) {
        eff_cond = eff_cond.invert();
    }
    const pred: FastBytePred = switch (eff_cond) {
        .ult => .ult,
        .ule => .ule,
        .ugt => .ugt,
        .uge => .uge,
        .ne => .ne,
        else => return null,
    };

    if (getConstInt(func, thresh_id)) |thresh_u64| {
        if (thresh_u64 > 0xff) return null;
        return .{ .pred = pred, .thresh_const = @intCast(thresh_u64), .thresh_val = thresh_id };
    }
    if (pred == .ne) {
        const tblk = thresh_inst.block;
        if (cfg.block_loop[tblk.index()] != lid and cfg.dominates(tblk, header)) {
            return .{ .pred = .ne, .thresh_const = null, .thresh_val = thresh_id };
        }
    }
    return null;
}

/// Returns true iff `term` can be lowered to a non-degenerate `vmovemask` mismatch vector
/// without `u8` underflow/overflow on `thresh +/- 1`.
fn isValidMultiPredTerm(term: FastBytePredTerm) bool {
    return switch (term.pred) {
        .ne => true,
        .ult, .uge => (term.thresh_const orelse return false) >= 1,
        .ule, .ugt => (term.thresh_const orelse return false) <= 254,
    };
}

/// Substitutes a shared merge latch's block parameter with the value passed along the fast edge.
fn substLatchArg(val_id: InstId, latch_params: []const InstId, fast_edge_args: []const InstId) InstId {
    if (latch_params.len == 0) return val_id;
    assert(latch_params.len == fast_edge_args.len);
    for (latch_params, fast_edge_args) |lp, fa| {
        if (val_id == lp) return fa;
    }
    return val_id;
}

fn isInChain(blk: BlockId, chain_blocks: []const BlockId) bool {
    for (chain_blocks) |cb| {
        if (cb == blk) return true;
    }
    return false;
}

/// Parses an unsigned `lhs < rhs` loop-continuation compare in either operand order or polarity.
fn matchUnsignedLtCond(cond_inst: *const ir.Inst, continue_on_then: bool) ?struct { lhs: InstId, rhs: InstId } {
    if (cond_inst.op != .icmp) return null;
    const a = cond_inst.data.icmp.a;
    const b = cond_inst.data.icmp.b;
    if (continue_on_then) {
        return switch (cond_inst.data.icmp.cond) {
            .ult => .{ .lhs = a, .rhs = b },
            .ugt => .{ .lhs = b, .rhs = a },
            else => null,
        };
    }
    return switch (cond_inst.data.icmp.cond) {
        .uge => .{ .lhs = a, .rhs = b },
        .ule => .{ .lhs = b, .rhs = a },
        else => null,
    };
}

/// Checks whether every instruction in `blk` (aside from its final terminator and an optional
/// single `allowed_load`) is pure (`isPure`), preventing speculative SIMD execution from
/// skipping observable side effects, extra potentially faulting loads, or traps.
fn blockHasOnlyPureInsts(func: *const Func, blk: *const ir.Block, term_id: InstId, allowed_load: InstId) bool {
    for (blk.insts.items) |iid| {
        if (iid == term_id or iid == allowed_load) continue;
        if (!func.instConst(iid).op.isPure()) return false;
    }
    return true;
}

/// Validates that `base + iv` is a non-volatile, non-atomic, zero-offset `i8` load in `branch_bb`
/// whose base pointer dominates `header` from outside loop `lid`.
fn matchFastByteLoad(
    func: *const Func,
    cfg: *const Cfg,
    lid: LoopId,
    header: BlockId,
    branch_bb: BlockId,
    iv_id: InstId,
    load_id: InstId,
) ?InstId {
    const ld = func.instConst(load_id);
    if (ld.op != .load or ld.ty != .i8 or ld.block != branch_bb) return null;
    if (ld.data.load.off != 0) return null;
    if (ld.data.load.flags.is_volatile or ld.data.load.flags.is_atomic) return null;

    const ptr_inst = func.instConst(ld.data.load.ptr);
    if (ptr_inst.op != .ptr_add) return null;
    if (ptr_inst.block != branch_bb and ptr_inst.block != header) return null;
    if (ptr_inst.data.bin.b != iv_id) return null;

    const base = ptr_inst.data.bin.a;
    const base_blk = func.instConst(base).block;
    if (cfg.block_loop[base_blk.index()] == lid) return null;
    if (!cfg.dominates(base_blk, header)) return null;
    return base;
}

/// Checks whether `raw_back_arg` (after substituting any shared-latch block parameter along
/// the fast edge) is a valid constant-increment update `p_id +% step` (or unchanged `p_id`).
fn matchFastParamStep(
    func: *const Func,
    p_id: InstId,
    raw_back_arg: InstId,
    header: BlockId,
    chain_blocks: []const BlockId,
    fast_arm: BlockId,
    latch_params: []const InstId,
    fast_edge_args: []const InstId,
) ?u64 {
    const eff_arg = substLatchArg(raw_back_arg, latch_params, fast_edge_args);
    if (eff_arg == p_id) return 0;
    const upd = func.instConst(eff_arg);
    const p_ty = func.instConst(p_id).ty;
    if (upd.op != .add or upd.ty != p_ty) return null;
    if (!p_ty.isInt() or p_ty == .i1 or p_ty == .i128) return null;
    if (upd.block != fast_arm and upd.block != header and !isInChain(upd.block, chain_blocks)) return null;

    const lhs = substLatchArg(upd.data.bin.a, latch_params, fast_edge_args);
    const rhs = substLatchArg(upd.data.bin.b, latch_params, fast_edge_args);
    const c_id: InstId = if (lhs == p_id)
        rhs
    else if (rhs == p_id)
        lhs
    else
        return null;
    const step_raw = getConstInt(func, c_id) orelse return null;
    return maskIntToType(step_raw, p_ty, func.target);
}

/// Returns true iff `[base_ptr, base_ptr + limit_id)` is proven dereferenceable from a
/// non-optional 1-byte slice entry parameter (`Func.param_slice_len`).
/// Accepts either exact equality `limit_id == slice_len` or an unsigned `@min(slice_len, bound)`
/// `select(icmp, ...)` clamp, preventing speculative `W`-byte reads past a raw pointer's end.
fn isProvenWithinSliceLen(func: *const Func, base_ptr: InstId, limit_id: InstId) bool {
    const base_inst = func.instConst(base_ptr);
    if (base_inst.op != .block_param or base_inst.ty != .ptr or base_inst.block.index() != 0) return false;
    const pidx = base_inst.data.param_index;
    if (pidx >= func.param_slice_len.len) return false;
    const len_pidx = func.param_slice_len[pidx];
    if (len_pidx == 0xff) return false;
    const entry_params = func.blockConst(BlockId.fromIndex(0)).params.items;
    if (len_pidx >= entry_params.len) return false;
    const slice_len_id = entry_params[len_pidx];
    const ptr_int_ty = func.target.ptrIntType();
    if (func.instConst(slice_len_id).ty != ptr_int_ty) return false;
    if (limit_id == slice_len_id) return true;

    const sel = func.instConst(limit_id);
    if (sel.op != .select or sel.ty != ptr_int_ty) return false;
    const ci = func.instConst(sel.data.select.cond);
    if (ci.op != .icmp) return false;
    const ca = ci.data.icmp.a;
    const cb = ci.data.icmp.b;
    if (func.instConst(ca).ty != ptr_int_ty or func.instConst(cb).ty != ptr_int_ty) return false;
    if (ca != slice_len_id and cb != slice_len_id) return false;
    const t = sel.data.select.t;
    const f = sel.data.select.f;
    return switch (ci.data.icmp.cond) {
        .ult, .ule => t == ca and f == cb,
        .ugt, .uge => t == cb and f == ca,
        else => false,
    };
}

/// Classifies one exit edge argument into an `ExitArgKind` so `vec_tail_check` (and top-tested
/// `fast_arm`) can reconstruct exact post-SIMD exit values without touching stale loop state.
fn classifyExitArg(
    func: *const Func,
    cfg: *const Cfg,
    lid: LoopId,
    header: BlockId,
    is_top_tested: bool,
    params: []const FastParamUpdate,
    latch_params: []const InstId,
    fast_edge_args: []const InstId,
    raw_ea: InstId,
) ?ExitArgKind {
    if (raw_ea == .none) return null;
    const ea = substLatchArg(raw_ea, latch_params, fast_edge_args);
    // In a top-tested loop, `header` computes a hoisted `p.back_arg` BEFORE checking `iv < limit`,
    // so an updated param's `back_arg` equals `p_after +% step` rather than `p_after`.
    // Reject it here so the caller falls back to `vec_step -> header`.
    for (params, 0..) |p, pi| {
        if ((raw_ea == p.back_arg or ea == p.back_arg) and (!is_top_tested or !p.is_updated)) {
            return .{ .param_after = @intCast(pi) };
        }
    }
    for (params, 0..) |p, pi| {
        if (ea == p.param_id) {
            return if (is_top_tested)
                .{ .param_after = @intCast(pi) }
            else
                .{ .param_before = @intCast(pi) };
        }
    }
    const inst = func.instConst(ea);
    const blk = inst.block;
    if (cfg.block_loop[blk.index()] != lid and cfg.dominates(blk, header)) {
        return .{ .invariant = ea };
    }
    if (inst.op == .iconst) {
        return .{ .const_int = .{ .ty = inst.ty, .val = inst.data.imm64 } };
    }
    return null;
}

/// Verifies external-use safety for rewriting `fast_arm` (or splitting `tail_branch_bb`)
/// and adding a `vec_tail_check -> exit_bb` edge:
///   - `checked_blk_leaked`: when `checked_blk != .none`, true if any instruction in
///     `checked_blk` is referenced outside `checked_blk`.
///   - `exit_path_leaked`: true if any value defined inside loop `lid` is directly referenced
///     outside `lid` in a block reachable from `exit_bb` without re-entering `header`.
fn checkFastArmUses(
    gpa: Allocator,
    func: *const Func,
    cfg: *const Cfg,
    lid: LoopId,
    header: BlockId,
    checked_blk: BlockId,
    exit_bb: BlockId,
) Allocator.Error!struct { fast_arm_leaked: bool, exit_path_leaked: bool } {
    const n_blocks = func.blocks.items.len;
    const reach_exit = try gpa.alloc(bool, n_blocks);
    defer gpa.free(reach_exit);
    @memset(reach_exit, false);

    // DFS from `exit_bb` stopping at `header` so only blocks that can be entered via the new
    // `vec_tail_check -> exit_bb` edge (without starting a fresh loop iteration) are flagged.
    var stack: std.ArrayListUnmanaged(BlockId) = .empty;
    defer stack.deinit(gpa);
    if (exit_bb != header and cfg.block_loop[exit_bb.index()] != lid) {
        reach_exit[exit_bb.index()] = true;
        try stack.append(gpa, exit_bb);
    }
    const PushCtx = struct {
        gpa: Allocator,
        cfg: *const Cfg,
        lid: LoopId,
        header: BlockId,
        reach_exit: []bool,
        stack: *std.ArrayListUnmanaged(BlockId),

        fn push(self: *@This(), target: BlockId, _: ir.ExtraRange) Allocator.Error!void {
            if (target != self.header and self.cfg.block_loop[target.index()] != self.lid and !self.reach_exit[target.index()]) {
                self.reach_exit[target.index()] = true;
                try self.stack.append(self.gpa, target);
            }
        }
    };
    var push_ctx: PushCtx = .{
        .gpa = gpa,
        .cfg = cfg,
        .lid = lid,
        .header = header,
        .reach_exit = reach_exit,
        .stack = &stack,
    };
    while (stack.items.len > 0) {
        const cur = stack.pop().?;
        const tid = func.blockConst(cur).terminator() orelse continue;
        try func.forEachSuccEdge(func.instConst(tid), &push_ctx, Allocator.Error, PushCtx.push);
    }

    const Checker = struct {
        func: *const Func,
        cfg: *const Cfg,
        lid: LoopId,
        checked_blk: BlockId,
        reach_exit: []const bool,
        cur_blk: BlockId = .none,
        fast_arm_leaked: bool = false,
        exit_path_leaked: bool = false,

        fn check(self: *@This(), used: InstId) error{}!void {
            if (used == .none) return;
            const ublk = self.func.instConst(used).block;
            if (self.checked_blk != .none and ublk == self.checked_blk and self.cur_blk != self.checked_blk) {
                self.fast_arm_leaked = true;
            }
            if (self.reach_exit[self.cur_blk.index()] and self.cfg.block_loop[ublk.index()] == self.lid) {
                self.exit_path_leaked = true;
            }
        }
    };
    var chk: Checker = .{
        .func = func,
        .cfg = cfg,
        .lid = lid,
        .checked_blk = checked_blk,
        .reach_exit = reach_exit,
    };
    for (func.blocks.items, 0..) |*blk, bi| {
        chk.cur_blk = BlockId.fromIndex(@intCast(bi));
        for (blk.insts.items) |iid| {
            func.forEachOperand(func.instConst(iid), &chk, error{}, Checker.check) catch unreachable;
            if (chk.fast_arm_leaked) {
                return .{ .fast_arm_leaked = true, .exit_path_leaked = chk.exit_path_leaked };
            }
        }
    }
    return .{ .fast_arm_leaked = chk.fast_arm_leaked, .exit_path_leaked = chk.exit_path_leaked };
}

/// Validates and records the fast-arm branch candidate starting from `(branch_bb, fast_on_then)`.
/// Supports single-predicate dedicated fast arms, shared merge latches, direct backedges to
/// `header`, loop-invariant `.ne` needles, and multi-predicate guard chains (`<= 3` predicates
/// on the same loaded byte, including trailing `select`-folded `jmp latch(...)` blocks).
fn tryMatchFastArmCandidate(
    gpa: Allocator,
    func: *const Func,
    cfg: *const Cfg,
    lid: LoopId,
    header: BlockId,
    branch_bb: BlockId,
    fast_on_then: bool,
    is_top_tested: bool,
    top_iv_id: InstId,
    top_limit_id: InstId,
    top_exit_bb: BlockId,
    top_exit_args: []const InstId,
    vec_cfg: VecConfig,
) Allocator.Error!?FastArmLoop {
    const hdr_blk = func.blockConst(header);
    const num_params = hdr_blk.params.items.len;
    if (num_params == 0 or num_params > MAX_FAST_ARM_PARAMS) return null;

    const branch_blk = func.blockConst(branch_bb);
    const branch_term_id = branch_blk.terminator() orelse return null;
    const branch_term = func.instConst(branch_term_id);
    if (branch_term.op != .br_if) return null;
    const cond_inst = func.instConst(branch_term.data.br_if.cond);
    if (cond_inst.op != .icmp or cond_inst.block != branch_bb) return null;

    // Identify the candidate byte load from the first fast-arm compare operands.
    const a_inst = func.instConst(cond_inst.data.icmp.a);
    const b_inst = func.instConst(cond_inst.data.icmp.b);
    const byte_load_id: InstId = if (a_inst.op == .load and a_inst.ty == .i8 and a_inst.block == branch_bb)
        cond_inst.data.icmp.a
    else if (b_inst.op == .load and b_inst.ty == .i8 and b_inst.block == branch_bb)
        cond_inst.data.icmp.b
    else
        return null;

    // Branch block must be pure aside from the single byte load and its final `br_if`.
    if (!blockHasOnlyPureInsts(func, branch_blk, branch_term_id, byte_load_id)) return null;

    var preds: [MAX_FAST_ARM_PREDS]FastBytePredTerm = undefined;
    var num_preds: u8 = 0;
    preds[0] = normalizeFastBytePred(func, cfg, lid, header, cond_inst, byte_load_id, fast_on_then) orelse return null;
    num_preds = 1;

    const bbr = func.getBrIf(branch_term.data.br_if.payload);
    var chain_blocks: [MAX_FAST_ARM_PREDS]BlockId = undefined;
    chain_blocks[0] = branch_bb;
    var num_chain_blocks: u8 = 1;

    var cur_bb: BlockId = branch_bb;
    var cur_fast_on_then: bool = fast_on_then;
    var cur_target: BlockId = if (fast_on_then) bbr.then_bb else bbr.else_bb;
    const slow_target: BlockId = if (fast_on_then) bbr.else_bb else bbr.then_bb;
    var cur_edge_args_buf: [MAX_FAST_ARM_PARAMS]InstId = undefined;
    const init_edge_args = func.extraInsts(if (fast_on_then) bbr.then_args else bbr.else_args);
    if (init_edge_args.len > MAX_FAST_ARM_PARAMS) return null;
    @memcpy(cur_edge_args_buf[0..init_edge_args.len], init_edge_args);
    var cur_edge_args_len: usize = init_edge_args.len;

    var tail_is_select_jmp = false;
    var tail_select_cond: InstId = .none;

    // Follow pure single-predecessor guard-chain blocks testing the SAME loaded byte `b`
    // (e.g. `b < 0x20 or b == '"' or b == '\\'`, including trailing `select`-folded `jmp`).
    while (num_preds < MAX_FAST_ARM_PREDS) {
        if (cur_target == header or cur_target == branch_bb or isInChain(cur_target, chain_blocks[0..num_chain_blocks])) break;
        if (cfg.block_loop[cur_target.index()] != lid) break;
        if (cur_edge_args_len != 0) break;
        const next_blk = func.blockConst(cur_target);
        if (next_blk.params.items.len != 0) break;
        const next_preds = cfg.preds(cur_target);
        if (next_preds.len != 1 or next_preds[0] != cur_bb) break;
        const next_tid = next_blk.terminator() orelse break;
        if (!blockHasOnlyPureInsts(func, next_blk, next_tid, .none)) break;

        const next_term = func.instConst(next_tid);
        if (next_term.op == .br_if) {
            const ncond = func.instConst(next_term.data.br_if.cond);
            if (ncond.op != .icmp or ncond.block != cur_target) break;
            if (ncond.data.icmp.a != byte_load_id and ncond.data.icmp.b != byte_load_id) break;
            const nbr = func.getBrIf(next_term.data.br_if.payload);
            if (nbr.then_bb == nbr.else_bb) break;
            const next_fast_on_then: bool = if (nbr.then_bb == slow_target)
                false
            else if (nbr.else_bb == slow_target)
                true
            else
                break;
            const norm_k = normalizeFastBytePred(func, cfg, lid, header, ncond, byte_load_id, next_fast_on_then) orelse break;
            const next_edge_args = func.extraInsts(if (next_fast_on_then) nbr.then_args else nbr.else_args);
            if (next_edge_args.len > MAX_FAST_ARM_PARAMS) break;
            preds[num_preds] = norm_k;
            num_preds += 1;
            chain_blocks[num_chain_blocks] = cur_target;
            num_chain_blocks += 1;
            cur_bb = cur_target;
            cur_fast_on_then = next_fast_on_then;
            cur_target = if (next_fast_on_then) nbr.then_bb else nbr.else_bb;
            @memcpy(cur_edge_args_buf[0..next_edge_args.len], next_edge_args);
            cur_edge_args_len = next_edge_args.len;
        } else if (next_term.op == .jmp) {
            // Match a trailing `select`-folded predicate: `jmp latch(args)` where one or more
            // args are `select(icmp(byte_load_id, ...), slow_val, fast_val)` in `cur_target`.
            const jmp_args = func.extraInsts(next_term.data.jmp.args);
            if (jmp_args.len == 0 or jmp_args.len > MAX_FAST_ARM_PARAMS) break;
            var found_cond: InstId = .none;
            var valid_selects = true;
            for (jmp_args) |ja| {
                const ji = func.instConst(ja);
                if (ji.op == .select and ji.block == cur_target) {
                    const sc = ji.data.select.cond;
                    const sci = func.instConst(sc);
                    if (sci.op != .icmp or sci.block != cur_target or
                        (sci.data.icmp.a != byte_load_id and sci.data.icmp.b != byte_load_id))
                    {
                        valid_selects = false;
                        break;
                    }
                    if (found_cond == .none) {
                        found_cond = sc;
                    } else if (found_cond != sc) {
                        valid_selects = false;
                        break;
                    }
                }
            }
            if (!valid_selects or found_cond == .none) break;

            // Pick the polarity whose fast args match unchanged header params (e.g. `select(b == '\\', cnt+1, cnt)` -> fast is `f = cnt`).
            const sci = func.instConst(found_cond);
            var picked_pol: ?bool = null;
            var picked_norm: FastBytePredTerm = undefined;
            for ([_]bool{ false, true }) |pol| {
                const cand_norm = normalizeFastBytePred(func, cfg, lid, header, sci, byte_load_id, pol) orelse continue;
                var all_fast_clean = true;
                for (jmp_args) |ja| {
                    const ji = func.instConst(ja);
                    if (ji.op == .select and ji.block == cur_target) {
                        const fv = if (pol) ji.data.select.t else ji.data.select.f;
                        // Fast arm should not depend on a non-header local value computed only in `cur_target`.
                        if (func.instConst(fv).block == cur_target) {
                            all_fast_clean = false;
                            break;
                        }
                    }
                }
                if (all_fast_clean) {
                    picked_pol = pol;
                    picked_norm = cand_norm;
                    break;
                }
            }
            const sel_fast_on_then = picked_pol orelse break;
            for (jmp_args, 0..) |ja, ai| {
                const ji = func.instConst(ja);
                if (ji.op == .select and ji.block == cur_target) {
                    cur_edge_args_buf[ai] = if (sel_fast_on_then) ji.data.select.t else ji.data.select.f;
                } else {
                    cur_edge_args_buf[ai] = ja;
                }
            }
            cur_edge_args_len = jmp_args.len;
            preds[num_preds] = picked_norm;
            num_preds += 1;
            chain_blocks[num_chain_blocks] = cur_target;
            num_chain_blocks += 1;
            cur_bb = cur_target;
            cur_fast_on_then = sel_fast_on_then;
            cur_target = next_term.data.jmp.target;
            tail_is_select_jmp = true;
            tail_select_cond = found_cond;
            break;
        } else {
            break;
        }
    }

    if (num_preds == 1) {
        if (preds[0].pred == .ne and !vec_cfg.has_vselect) return null;
    } else {
        if (!vec_cfg.has_vselect) return null;
        for (preds[0..num_preds]) |pt| {
            if (!isValidMultiPredTerm(pt)) return null;
        }
    }

    const fast_arm = cur_target;
    const fast_edge_args = cur_edge_args_buf[0..cur_edge_args_len];
    if (isInChain(fast_arm, chain_blocks[0..num_chain_blocks])) return null;
    if (cfg.block_loop[fast_arm.index()] != lid) return null;

    var needs_edge_split = false;
    var latch_params: []const InstId = &.{};
    var raw_back_args: []const InstId = &.{};
    var exit_bb: BlockId = .none;
    var exit_args: []const InstId = &.{};
    var fast_back_on_then = true;
    var iv_id: InstId = top_iv_id;
    var limit_id: InstId = top_limit_id;

    if (fast_arm == header) {
        // Direct backedge `tail_branch_bb -> header(fast_edge_args)`: valid for top-tested loops.
        if (!is_top_tested) return null;
        if (fast_edge_args.len != num_params) return null;
        needs_edge_split = true;
        raw_back_args = fast_edge_args;
        exit_bb = top_exit_bb;
        exit_args = top_exit_args;
    } else {
        const fast_blk = func.blockConst(fast_arm);
        const fast_preds = cfg.preds(fast_arm);
        const is_dedicated = !tail_is_select_jmp and fast_blk.params.items.len == 0 and
            fast_preds.len == 1 and fast_preds[0] == cur_bb;
        if (!is_dedicated) {
            if (fast_blk.params.items.len != fast_edge_args.len) return null;
            needs_edge_split = true;
            latch_params = fast_blk.params.items;
        }

        // Fast arm / shared merge latch must be pure (no memory ops, calls, div/rem, or traps).
        const fast_term_id = fast_blk.terminator() orelse return null;
        if (!blockHasOnlyPureInsts(func, fast_blk, fast_term_id, .none)) return null;

        const fast_term = func.instConst(fast_term_id);
        if (!is_top_tested) {
            if (fast_term.op != .br_if) return null;
            const fbr = func.getBrIf(fast_term.data.br_if.payload);
            if (fbr.then_bb == header and cfg.block_loop[fbr.else_bb.index()] != lid) {
                fast_back_on_then = true;
                raw_back_args = func.extraInsts(fbr.then_args);
                exit_bb = fbr.else_bb;
                exit_args = func.extraInsts(fbr.else_args);
            } else if (fbr.else_bb == header and cfg.block_loop[fbr.then_bb.index()] != lid) {
                fast_back_on_then = false;
                raw_back_args = func.extraInsts(fbr.else_args);
                exit_bb = fbr.then_bb;
                exit_args = func.extraInsts(fbr.then_args);
            } else {
                return null;
            }
            const fcond_inst = func.instConst(fast_term.data.br_if.cond);
            if (fcond_inst.block != fast_arm and fcond_inst.block != header) return null;
            const lt = matchUnsignedLtCond(fcond_inst, fast_back_on_then) orelse return null;
            if (raw_back_args.len != num_params) return null;

            const eff_lhs = substLatchArg(lt.lhs, latch_params, fast_edge_args);
            var found_iv: InstId = .none;
            for (hdr_blk.params.items, 0..) |pid, pi| {
                const eff_ba = substLatchArg(raw_back_args[pi], latch_params, fast_edge_args);
                if ((raw_back_args[pi] == lt.lhs or eff_ba == eff_lhs) and func.instConst(pid).ty == func.target.ptrIntType()) {
                    found_iv = pid;
                    break;
                }
            }
            if (found_iv == .none) return null;
            iv_id = found_iv;
            limit_id = substLatchArg(lt.rhs, latch_params, fast_edge_args);
        } else {
            if (fast_term.op != .jmp or fast_term.data.jmp.target != header) return null;
            raw_back_args = func.extraInsts(fast_term.data.jmp.args);
            if (raw_back_args.len != num_params) return null;
            exit_bb = top_exit_bb;
            exit_args = top_exit_args;
        }
    }

    const ptr_int_ty = func.target.ptrIntType();
    if (func.instConst(iv_id).ty != ptr_int_ty or func.instConst(limit_id).ty != ptr_int_ty) return null;

    var iv_param_idx: ?u32 = null;
    for (hdr_blk.params.items, 0..) |pid, pi| {
        if (pid == iv_id) {
            iv_param_idx = @intCast(pi);
            break;
        }
    }
    const iv_pidx = iv_param_idx orelse return null;

    // Validate `limit` is loop-invariant (outside `lid` dominating `header`, or a local `iconst`).
    var limit_const: ?u64 = null;
    const limit_inst = func.instConst(limit_id);
    if (cfg.block_loop[limit_inst.block.index()] == lid) {
        if (limit_inst.op != .iconst) return null;
        limit_const = limit_inst.data.imm64;
    } else if (!cfg.dominates(limit_inst.block, header)) {
        return null;
    }

    const base_ptr = matchFastByteLoad(func, cfg, lid, header, branch_bb, iv_id, byte_load_id) orelse return null;
    if (!isProvenWithinSliceLen(func, base_ptr, limit_id)) return null;

    // Validate every header param update along the fast edge (cursor must advance by exactly +1).
    var params: [MAX_FAST_ARM_PARAMS]FastParamUpdate = undefined;
    for (hdr_blk.params.items, 0..) |pid, pi| {
        const step = matchFastParamStep(
            func,
            pid,
            raw_back_args[pi],
            header,
            chain_blocks[0..num_chain_blocks],
            fast_arm,
            latch_params,
            fast_edge_args,
        ) orelse return null;
        params[pi] = .{
            .param_id = pid,
            .back_arg = substLatchArg(raw_back_args[pi], latch_params, fast_edge_args),
            .step = step,
            .is_updated = step != 0,
        };
    }
    if (!params[iv_pidx].is_updated or params[iv_pidx].step != 1) return null;

    // Verify no modified block leaks SSA definitions to external blocks, and check whether
    // `vec_tail_check` can exit directly to `exit_bb`.
    const checked_blk: BlockId = if (!needs_edge_split)
        fast_arm
    else if (tail_is_select_jmp)
        cur_bb
    else
        .none;
    const uses = try checkFastArmUses(gpa, func, cfg, lid, header, checked_blk, exit_bb);
    if (uses.fast_arm_leaked) return null;

    // For bottom-tested loops `vec_tail_check -> exit_bb` is mandatory (cannot enter `header`
    // at `vi_next == limit`), so exit uses must be completely clean and remappable.
    // For top-tested loops, if exit uses leak or args cannot be remapped, fall back to
    // jumping `vec_step -> header`, which preserves `header` as the sole exit dominator.
    var can_exit_directly = !uses.exit_path_leaked and exit_args.len <= MAX_FAST_ARM_EXIT_ARGS;
    var classified_exit: [MAX_FAST_ARM_EXIT_ARGS]ExitArgKind = undefined;
    if (can_exit_directly) {
        for (exit_args, 0..) |ea, ei| {
            if (classifyExitArg(func, cfg, lid, header, is_top_tested, params[0..num_params], latch_params, fast_edge_args, ea)) |ek| {
                classified_exit[ei] = ek;
            } else {
                can_exit_directly = false;
                break;
            }
        }
    }
    if (!is_top_tested and !can_exit_directly) return null;

    return .{
        .header = header,
        .branch_bb = branch_bb,
        .tail_branch_bb = cur_bb,
        .fast_arm = fast_arm,
        .needs_edge_split = needs_edge_split,
        .tail_is_select_jmp = tail_is_select_jmp,
        .tail_fast_on_then = cur_fast_on_then,
        .tail_select_cond = tail_select_cond,
        .is_top_tested = is_top_tested,
        .can_exit_directly = can_exit_directly,
        .fast_back_on_then = fast_back_on_then,
        .base_ptr = base_ptr,
        .limit_id = limit_id,
        .limit_const = limit_const,
        .iv_param_idx = iv_pidx,
        .num_preds = num_preds,
        .preds = preds,
        .num_params = @intCast(num_params),
        .params = params,
        .num_exit_args = if (can_exit_directly) @intCast(exit_args.len) else 0,
        .exit_args = classified_exit,
    };
}

/// Attempts to match an innermost loop as a speculative stride-1 fast-arm byte scanner
/// in either bottom-tested form (`header` loads `b` and branches to `fast_arm`) or
/// top-tested form (`header` checks `iv < limit` -> `body`, `body` loads `b` -> `fast_arm`).
fn matchFastArmLoop(
    gpa: Allocator,
    func: *const Func,
    cfg: *const Cfg,
    lid: LoopId,
    vec_cfg: VecConfig,
) Allocator.Error!?FastArmLoop {
    if (cfg.is_irreducible) return null;
    if (!vec_cfg.has_int_minmax) return null;

    const lp = cfg.loops[lid.index()];
    const header = lp.header;
    if (header.index() == 0) return null;

    // Require at least one outside entry edge into `header`.
    var has_outside_pred = false;
    for (cfg.preds(header)) |p| {
        if (cfg.block_loop[p.index()] != lid) {
            has_outside_pred = true;
            break;
        }
    }
    if (!has_outside_pred) return null;

    const hdr_blk = func.blockConst(header);
    const hdr_term_id = hdr_blk.terminator() orelse return null;
    const hdr_term = func.instConst(hdr_term_id);
    if (hdr_term.op != .br_if) return null;
    const hbr = func.getBrIf(hdr_term.data.br_if.payload);
    if (hbr.then_bb == hbr.else_bb) return null;

    // Form A: Bottom-tested (`header` loads `b` and branches directly toward `fast_arm`).
    inline for (.{ true, false }) |on_then| {
        if (try tryMatchFastArmCandidate(
            gpa,
            func,
            cfg,
            lid,
            header,
            header,
            on_then,
            false,
            .none,
            .none,
            .none,
            &.{},
            vec_cfg,
        )) |fm| {
            return fm;
        }
    }

    // Form B: Top-tested (`header` checks `iv < limit` -> `body`, `exit_bb`; `body` loads `b` -> `fast_arm`).
    const hcond_inst = func.instConst(hdr_term.data.br_if.cond);
    if (hcond_inst.op != .icmp or hcond_inst.block != header) return null;
    if (!blockHasOnlyPureInsts(func, hdr_blk, hdr_term_id, .none)) return null;

    inline for (.{ true, false }) |body_on_then| {
        const body = if (body_on_then) hbr.then_bb else hbr.else_bb;
        const exit_bb = if (body_on_then) hbr.else_bb else hbr.then_bb;
        const body_args_len = if (body_on_then) hbr.then_args.len else hbr.else_args.len;
        if (body != header and
            body_args_len == 0 and
            cfg.block_loop[body.index()] == lid and
            cfg.block_loop[exit_bb.index()] != lid and
            func.blockConst(body).params.items.len == 0)
        {
            const bpreds = cfg.preds(body);
            if (bpreds.len == 1 and bpreds[0] == header) {
                if (matchUnsignedLtCond(hcond_inst, body_on_then)) |lt| {
                    const body_blk = func.blockConst(body);
                    if (body_blk.terminator()) |btid| {
                        const bterm = func.instConst(btid);
                        if (bterm.op == .br_if) {
                            const bbr = func.getBrIf(bterm.data.br_if.payload);
                            if (bbr.then_bb != bbr.else_bb) {
                                const exit_args = func.extraInsts(if (body_on_then) hbr.else_args else hbr.then_args);
                                inline for (.{ true, false }) |fast_on_then| {
                                    if (try tryMatchFastArmCandidate(
                                        gpa,
                                        func,
                                        cfg,
                                        lid,
                                        header,
                                        body,
                                        fast_on_then,
                                        true,
                                        lt.lhs,
                                        lt.rhs,
                                        exit_bb,
                                        exit_args,
                                        vec_cfg,
                                    )) |fm| {
                                        return fm;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    return null;
}

/// Materializes exit-edge arguments into `out_args` using the pre-classified `ExitArgKind` table.
fn materializeExitArgs(
    gpa: Allocator,
    func: *Func,
    bb: BlockId,
    exit_args: []const ExitArgKind,
    params: []const FastParamUpdate,
    hdr_params: []const InstId,
    after_vals: []const InstId,
    out_args: []InstId,
    sub_for_before: bool,
) Allocator.Error!void {
    for (exit_args, 0..) |ek, ei| {
        out_args[ei] = switch (ek) {
            .invariant => |inv| inv,
            .const_int => |ci| try func.addIconst(gpa, bb, ci.ty, ci.val),
            .param_after => |pidx| after_vals[pidx],
            .param_before => |pidx| blk: {
                const after = after_vals[pidx];
                const step = params[pidx].step;
                if (!sub_for_before or step == 0) break :blk after;
                const ty = func.instConst(hdr_params[pidx]).ty;
                const c_step = try func.addIconst(gpa, bb, ty, step);
                break :blk try func.appendInst(gpa, bb, .sub, ty, .{ .bin = .{ .a = after, .b = c_step } });
            },
        };
    }
}

/// Rewrites `m.fast_arm` (or splits `m.tail_branch_bb`'s fast edge into a fresh block) to
/// launch a speculative `W`-byte (`16`/`32`) SIMD check loop after one matching scalar byte,
/// leaving all slow-path backedges completely free of SIMD overhead.
fn vectorizeFastArmLoop(
    gpa: Allocator,
    func: *Func,
    m: *const FastArmLoop,
    vec_cfg: VecConfig,
) Allocator.Error!void {
    const ptr_int_ty = func.target.ptrIntType();
    const vec_bytes: u32 = vec_cfg.vec_bytes;
    const vec_ty: ScalarType = if (vec_bytes == 32) .v256 else .v128;
    const num_params: usize = m.num_params;

    // Snapshot live header params, param types, and terminator data before any
    // allocations can invalidate slices into `func.blocks`/`func.insts`/`func.extra`.
    var hdr_params: [MAX_FAST_ARM_PARAMS]InstId = undefined;
    var hdr_param_tys: [MAX_FAST_ARM_PARAMS]ScalarType = undefined;
    var old_back_args: [MAX_FAST_ARM_PARAMS]InstId = undefined;
    var old_exit_args: [MAX_FAST_ARM_EXIT_ARGS]InstId = undefined;
    var old_exit_args_len: usize = 0;
    var live_exit_bb: BlockId = .none;
    var old_loop_cond: InstId = .none;

    for (func.blockConst(m.header).params.items, 0..) |pid, pi| {
        hdr_params[pi] = pid;
        hdr_param_tys[pi] = func.instConst(pid).ty;
    }

    if (!m.needs_edge_split) {
        const fast_term_id = func.blockConst(m.fast_arm).terminator().?;
        assert(func.blockConst(m.fast_arm).insts.items[func.blockConst(m.fast_arm).insts.items.len - 1] == fast_term_id);
        const old_fast_term = func.instConst(fast_term_id).*;
        if (!m.is_top_tested) {
            const fbr = func.getBrIf(old_fast_term.data.br_if.payload);
            old_loop_cond = old_fast_term.data.br_if.cond;
            const back_slice = func.extraInsts(if (m.fast_back_on_then) fbr.then_args else fbr.else_args);
            const exit_slice = func.extraInsts(if (m.fast_back_on_then) fbr.else_args else fbr.then_args);
            live_exit_bb = if (m.fast_back_on_then) fbr.else_bb else fbr.then_bb;
            @memcpy(old_back_args[0..num_params], back_slice);
            old_exit_args_len = exit_slice.len;
            @memcpy(old_exit_args[0..exit_slice.len], exit_slice);
        } else {
            const back_slice = func.extraInsts(old_fast_term.data.jmp.args);
            @memcpy(old_back_args[0..num_params], back_slice);
            const hdr_term = func.instConst(func.blockConst(m.header).terminator().?);
            const hbr = func.getBrIf(hdr_term.data.br_if.payload);
            live_exit_bb = if (hbr.then_bb == m.branch_bb) hbr.else_bb else hbr.then_bb;
        }
    } else if (m.is_top_tested) {
        // Re-read the header's exit target in case an earlier vectorized loop redirected it.
        const hdr_term = func.instConst(func.blockConst(m.header).terminator().?);
        const hbr = func.getBrIf(hdr_term.data.br_if.payload);
        live_exit_bb = if (hbr.then_bb == m.branch_bb) hbr.else_bb else hbr.then_bb;
    } else {
        const fast_term = func.instConst(func.blockConst(m.fast_arm).terminator().?);
        const fbr = func.getBrIf(fast_term.data.br_if.payload);
        live_exit_bb = if (m.fast_back_on_then) fbr.else_bb else fbr.then_bb;
    }

    // Collect only updated header params as `vec_body` block params; unchanged params stay live
    // from `m.header` (which strictly dominates all emitted blocks).
    var upd_param_idx: [MAX_FAST_ARM_PARAMS]u32 = undefined;
    var param_to_upd: [MAX_FAST_ARM_PARAMS]u8 = @splat(0xff);
    var num_updated: usize = 0;
    for (0..num_params) |pi| {
        if (m.params[pi].is_updated) {
            param_to_upd[pi] = @intCast(num_updated);
            upd_param_idx[num_updated] = @intCast(pi);
            num_updated += 1;
        }
    }
    const iv_upd_slot = param_to_upd[m.iv_param_idx];
    assert(iv_upd_slot != 0xff);

    const is_single_ascii_movemask = m.num_preds == 1 and
        ((m.preds[0].pred == .ult and m.preds[0].thresh_const == 128) or
            (m.preds[0].pred == .ule and m.preds[0].thresh_const == 127));
    const is_single_ne_movemask = m.num_preds == 1 and m.preds[0].pred == .ne;
    const is_multi_pred = m.num_preds > 1;
    // When the byte predicate(s) map 1:1 to a `vmovemask` bitmask (`bit k == 1` iff lane `k`
    // mismatches), a SIMD mismatch can advance `vi` and all fast-arm accumulators by
    // `skip = ctz(mask)` in `[0, W-1]` before returning to the scalar loop — landing directly
    // on the mismatching byte instead of discarding `mask` and re-scanning `skip` matching bytes!
    const use_movemask_skip = is_single_ascii_movemask or is_single_ne_movemask or is_multi_pred;

    const launch_bb: BlockId = if (m.needs_edge_split) try func.addBlock(gpa) else m.fast_arm;
    const vec_guard = try func.addBlock(gpa);
    const vec_body = try func.addBlock(gpa);
    const vec_mismatch: BlockId = if (use_movemask_skip) try func.addBlock(gpa) else .none;
    const vec_step = try func.addBlock(gpa);
    const vec_tail_check: BlockId = if (m.can_exit_directly) try func.addBlock(gpa) else .none;

    var vec_params: [MAX_FAST_ARM_PARAMS]InstId = undefined;
    for (0..num_updated) |ui| {
        vec_params[ui] = try func.addBlockParam(gpa, vec_body, hdr_param_tys[upd_param_idx[ui]]);
    }

    // 1. Wire `launch_bb` (either rewriting dedicated `m.fast_arm` in place, or splitting
    //    `m.tail_branch_bb`'s fast edge into `launch_bb` so slow paths stay untouched).
    if (m.needs_edge_split) {
        if (!m.tail_is_select_jmp) {
            const tail_tid = func.blockConst(m.tail_branch_bb).terminator().?;
            const old_tbr = func.getBrIf(func.instConst(tail_tid).data.br_if.payload);
            const t_cond = func.instConst(tail_tid).data.br_if.cond;
            const slow_bb = if (m.tail_fast_on_then) old_tbr.else_bb else old_tbr.then_bb;
            const slow_slice = func.extraInsts(if (m.tail_fast_on_then) old_tbr.else_args else old_tbr.then_args);
            const slow_copy = try gpa.dupe(InstId, slow_slice);
            defer gpa.free(slow_copy);
            _ = func.blockPtr(m.tail_branch_bb).insts.pop();
            if (m.tail_fast_on_then) {
                _ = try func.addBrIf(gpa, m.tail_branch_bb, t_cond, launch_bb, &.{}, slow_bb, slow_copy);
            } else {
                _ = try func.addBrIf(gpa, m.tail_branch_bb, t_cond, slow_bb, slow_copy, launch_bb, &.{});
            }
        } else {
            // Split `jmp latch(args)` containing `select(tail_select_cond, ...)` into
            // `br_if tail_select_cond -> launch_bb, slow_select_bb`, where `slow_select_bb`
            // forwards the slow arm of every `select` into `m.fast_arm`.
            const tail_tid = func.blockConst(m.tail_branch_bb).terminator().?;
            const old_jmp = func.instConst(tail_tid).data.jmp;
            const latch_bb = old_jmp.target;
            var slow_latch_args: [MAX_FAST_ARM_PARAMS]InstId = undefined;
            const old_jmp_args = func.extraInsts(old_jmp.args);
            assert(old_jmp_args.len <= MAX_FAST_ARM_PARAMS);
            for (old_jmp_args, 0..) |ja, ai| {
                const ji = func.instConst(ja);
                if (ji.op == .select and ji.block == m.tail_branch_bb and ji.data.select.cond == m.tail_select_cond) {
                    slow_latch_args[ai] = if (m.tail_fast_on_then) ji.data.select.f else ji.data.select.t;
                } else {
                    slow_latch_args[ai] = ja;
                }
            }
            const slow_select_bb = try func.addBlock(gpa);
            _ = try func.addJmp(gpa, slow_select_bb, latch_bb, slow_latch_args[0..old_jmp_args.len]);
            _ = func.blockPtr(m.tail_branch_bb).insts.pop();
            if (m.tail_fast_on_then) {
                _ = try func.addBrIf(gpa, m.tail_branch_bb, m.tail_select_cond, launch_bb, &.{}, slow_select_bb, &.{});
            } else {
                _ = try func.addBrIf(gpa, m.tail_branch_bb, m.tail_select_cond, slow_select_bb, &.{}, launch_bb, &.{});
            }
        }

        // Materialize one scalar fast-arm step in `launch_bb` directly from `hdr_params`.
        for (0..num_params) |pi| {
            if (!m.params[pi].is_updated) {
                old_back_args[pi] = hdr_params[pi];
            } else {
                const ty = hdr_param_tys[pi];
                const c_step = try func.addIconst(gpa, launch_bb, ty, m.params[pi].step);
                old_back_args[pi] = try func.appendInst(gpa, launch_bb, .add, ty, .{
                    .bin = .{ .a = hdr_params[pi], .b = c_step },
                });
            }
        }
    } else {
        // Pop the old terminator BEFORE emitting `limit_val` or `has_more` so the new
        // terminator stays last in `launch_bb.insts`.
        _ = func.blockPtr(launch_bb).insts.pop();
    }

    const limit_val: InstId = if (m.limit_const) |imm|
        try func.addIconst(gpa, launch_bb, ptr_int_ty, imm)
    else
        m.limit_id;
    const iv1 = old_back_args[m.iv_param_idx];

    if (!m.is_top_tested and !m.needs_edge_split) {
        if (m.fast_back_on_then) {
            _ = try func.addBrIf(gpa, launch_bb, old_loop_cond, vec_guard, &.{}, live_exit_bb, old_exit_args[0..old_exit_args_len]);
        } else {
            _ = try func.addBrIf(gpa, launch_bb, old_loop_cond, live_exit_bb, old_exit_args[0..old_exit_args_len], vec_guard, &.{});
        }
    } else if (m.can_exit_directly) {
        const has_more = try func.appendInst(gpa, launch_bb, .icmp, .i1, .{
            .icmp = .{ .cond = .ult, .a = iv1, .b = limit_val },
        });
        var fast_exit_args: [MAX_FAST_ARM_EXIT_ARGS]InstId = undefined;
        try materializeExitArgs(
            gpa,
            func,
            launch_bb,
            m.exit_args[0..m.num_exit_args],
            m.params[0..num_params],
            hdr_params[0..num_params],
            old_back_args[0..num_params],
            fast_exit_args[0..m.num_exit_args],
            !m.is_top_tested,
        );
        _ = try func.addBrIf(gpa, launch_bb, has_more, vec_guard, &.{}, live_exit_bb, fast_exit_args[0..m.num_exit_args]);
    } else {
        // Top-tested loop with indirect exit via `m.header`: we already proved `iv < limit_val`
        // (unsigned) upon entering `branch_bb` and `iv1 = iv + 1`, so `iv1 <= limit_val` with
        // zero overflow and `rem = limit_val - iv1` never underflows (`rem == 0 < W` when
        // `iv1 == limit_val`). Jumping directly to `vec_guard` eliminates a redundant
        // `iv1 < limit_val` branch before `vec_guard` and lets `simplify_cfg` merge the blocks!
        _ = try func.addJmp(gpa, launch_bb, vec_guard, &.{});
    }

    // 2. `vec_guard`: verify `limit_val - iv1 >= W` and hoist predicate constants/splats.
    //    Also compute `vec_limit = limit_val - W` (hoistable out of `m.header` by post-vec
    //    LICM): inside `vec_step` we are guaranteed `limit_val >= W` and `vi_next <= limit_val`,
    //    so `vi_next <= vec_limit` is 100% equivalent to `limit_val - vi_next >= W` with 1 cmp!
    const rem = try func.appendInst(gpa, vec_guard, .sub, ptr_int_ty, .{
        .bin = .{ .a = limit_val, .b = iv1 },
    });
    const c_w = try func.addIconst(gpa, vec_guard, ptr_int_ty, vec_bytes);
    const vec_limit = try func.appendInst(gpa, vec_guard, .sub, ptr_int_ty, .{
        .bin = .{ .a = limit_val, .b = c_w },
    });
    const enough = try func.appendInst(gpa, vec_guard, .icmp, .i1, .{
        .icmp = .{ .cond = .uge, .a = rem, .b = c_w },
    });
    const c0_i32: InstId = if (use_movemask_skip)
        try func.addIconst(gpa, vec_guard, .i32, 0)
    else
        .none;

    // Hoist per-predicate splats (for `vmovemask` paths) or scalar threshold (for `vreduce`).
    var c_single_thresh: InstId = .none;
    var pred_splats: [MAX_FAST_ARM_PREDS]InstId = @splat(.none);
    if (!use_movemask_skip) {
        c_single_thresh = try func.addIconst(gpa, vec_guard, .i8, m.preds[0].thresh_const.?);
    } else {
        for (0..m.num_preds) |pi| {
            const pt = m.preds[pi];
            if ((pt.pred == .ult and pt.thresh_const == 128) or (pt.pred == .ule and pt.thresh_const == 127)) {
                continue;
            }
            const splat_scalar: InstId = switch (pt.pred) {
                .ne => if (pt.thresh_const) |c|
                    try func.addIconst(gpa, vec_guard, .i8, c)
                else
                    pt.thresh_val,
                .uge => try func.addIconst(gpa, vec_guard, .i8, pt.thresh_const.? - 1),
                .ugt => try func.addIconst(gpa, vec_guard, .i8, pt.thresh_const.?),
                .ult => try func.addIconst(gpa, vec_guard, .i8, pt.thresh_const.?),
                .ule => try func.addIconst(gpa, vec_guard, .i8, pt.thresh_const.? + 1),
            };
            pred_splats[pi] = try func.appendInst(gpa, vec_guard, .vsplat, vec_ty, .{
                .vsplat = .{ .elem = .i8, .a = splat_scalar },
            });
        }
    }

    var step_deltas: [MAX_FAST_ARM_PARAMS]InstId = undefined;
    for (0..num_updated) |ui| {
        const pidx = upd_param_idx[ui];
        const ty = hdr_param_tys[pidx];
        const delta = maskIntToType(vec_bytes *% m.params[pidx].step, ty, func.target);
        step_deltas[ui] = if (ty == ptr_int_ty and delta == vec_bytes)
            c_w
        else
            try func.addIconst(gpa, vec_guard, ty, delta);
    }

    var init_vec_args: [MAX_FAST_ARM_PARAMS]InstId = undefined;
    for (0..num_updated) |ui| {
        init_vec_args[ui] = old_back_args[upd_param_idx[ui]];
    }
    _ = try func.addBrIf(gpa, vec_guard, enough, vec_body, init_vec_args[0..num_updated], m.header, old_back_args[0..num_params]);

    // 3. `vec_body`: unaligned `W`-byte load (proven in-bounds by `vi + W <= limit_val`) and
    //    horizontal byte-predicate check.
    const vi = vec_params[iv_upd_slot];
    const vptr = try func.appendInst(gpa, vec_body, .ptr_add, .ptr, .{
        .bin = .{ .a = m.base_ptr, .b = vi },
    });
    const v = try func.appendInst(gpa, vec_body, .load, vec_ty, .{
        .load = .{ .ptr = vptr, .off = 0, .flags = MemFlags.fromAlign(1) },
    });
    if (use_movemask_skip) {
        var mask_vec: InstId = .none;
        for (0..m.num_preds) |pi| {
            const pt = m.preds[pi];
            const pm: InstId = if ((pt.pred == .ult and pt.thresh_const == 128) or
                (pt.pred == .ule and pt.thresh_const == 127))
                v
            else switch (pt.pred) {
                .ne => try func.appendInst(gpa, vec_body, .vcmp, vec_ty, .{
                    .vcmp = .{ .elem = .i8, .is_float = false, .cond = @backingInt(ICmpCond.eq), .a = v, .b = pred_splats[pi] },
                }),
                .uge, .ugt => blk_p: {
                    const clamped = try func.appendInst(gpa, vec_body, .vbin, vec_ty, .{
                        .vbin = .{ .op = .umin, .elem = .i8, .a = v, .b = pred_splats[pi] },
                    });
                    break :blk_p try func.appendInst(gpa, vec_body, .vcmp, vec_ty, .{
                        .vcmp = .{ .elem = .i8, .is_float = false, .cond = @backingInt(ICmpCond.eq), .a = v, .b = clamped },
                    });
                },
                .ult, .ule => blk_p: {
                    const clamped = try func.appendInst(gpa, vec_body, .vbin, vec_ty, .{
                        .vbin = .{ .op = .umax, .elem = .i8, .a = v, .b = pred_splats[pi] },
                    });
                    break :blk_p try func.appendInst(gpa, vec_body, .vcmp, vec_ty, .{
                        .vcmp = .{ .elem = .i8, .is_float = false, .cond = @backingInt(ICmpCond.eq), .a = v, .b = clamped },
                    });
                },
            };
            mask_vec = if (mask_vec == .none)
                pm
            else
                try func.appendInst(gpa, vec_body, .vbin, vec_ty, .{
                    .vbin = .{ .op = .bit_or, .elem = .i8, .a = mask_vec, .b = pm },
                });
        }
        const mask = try func.appendInst(gpa, vec_body, .vmovemask, .i32, .{
            .un = .{ .a = mask_vec },
        });
        const all_ok = try func.appendInst(gpa, vec_body, .icmp, .i1, .{
            .icmp = .{ .cond = .eq, .a = mask, .b = c0_i32 },
        });
        _ = try func.addBrIf(gpa, vec_body, all_ok, vec_step, &.{}, vec_mismatch, &.{});

        // 3b. `vec_mismatch`: `mask != 0` is guaranteed here, so `skip = ctz(mask)` is in
        //     `[0, W-1]` and bytes `0..skip-1` all matched the fast-arm predicate(s). Advance
        //     `vi` by `skip` and every updated accumulator by `skip *% step` in its exact width,
        //     landing directly on the mismatching byte `vi + skip < limit_val`!
        const skip32 = try func.appendInst(gpa, vec_mismatch, .ctz, .i32, .{
            .un = .{ .a = mask },
        });
        var skip_i8: InstId = .none;
        var skip_i16: InstId = .none;
        var skip_i64: InstId = .none;
        var partial_resume_args: [MAX_FAST_ARM_PARAMS]InstId = undefined;
        for (0..num_params) |pi| {
            const ui = param_to_upd[pi];
            if (ui == 0xff) {
                partial_resume_args[pi] = hdr_params[pi];
                continue;
            }
            const ty = hdr_param_tys[pi];
            const skip_ty: InstId = switch (ty) {
                .i32 => skip32,
                .i64 => blk: {
                    if (skip_i64 == .none) {
                        skip_i64 = try func.appendInst(gpa, vec_mismatch, .zext, .i64, .{ .un = .{ .a = skip32 } });
                    }
                    break :blk skip_i64;
                },
                .i16 => blk: {
                    if (skip_i16 == .none) {
                        skip_i16 = try func.appendInst(gpa, vec_mismatch, .trunc, .i16, .{ .un = .{ .a = skip32 } });
                    }
                    break :blk skip_i16;
                },
                .i8 => blk: {
                    if (skip_i8 == .none) {
                        skip_i8 = try func.appendInst(gpa, vec_mismatch, .trunc, .i8, .{ .un = .{ .a = skip32 } });
                    }
                    break :blk skip_i8;
                },
                else => unreachable,
            };
            const step = m.params[pi].step;
            const neg1 = maskIntToType(@bitCast(@as(i64, -1)), ty, func.target);
            partial_resume_args[pi] = if (step == 1)
                try func.appendInst(gpa, vec_mismatch, .add, ty, .{ .bin = .{ .a = vec_params[ui], .b = skip_ty } })
            else if (step == neg1)
                try func.appendInst(gpa, vec_mismatch, .sub, ty, .{ .bin = .{ .a = vec_params[ui], .b = skip_ty } })
            else if (step > 1 and (step & (step - 1)) == 0) blk: {
                const c_sh = try func.addIconst(gpa, vec_mismatch, ty, @ctz(step));
                const delta = try func.appendInst(gpa, vec_mismatch, .shl, ty, .{ .bin = .{ .a = skip_ty, .b = c_sh } });
                break :blk try func.appendInst(gpa, vec_mismatch, .add, ty, .{ .bin = .{ .a = vec_params[ui], .b = delta } });
            } else blk: {
                const c_step = try func.addIconst(gpa, vec_mismatch, ty, step);
                const delta = try func.appendInst(gpa, vec_mismatch, .mul, ty, .{ .bin = .{ .a = skip_ty, .b = c_step } });
                break :blk try func.appendInst(gpa, vec_mismatch, .add, ty, .{ .bin = .{ .a = vec_params[ui], .b = delta } });
            };
        }
        _ = try func.addJmp(gpa, vec_mismatch, m.header, partial_resume_args[0..num_params]);
    } else {
        const all_ok: InstId = switch (m.preds[0].pred) {
            .ult, .ule => blk: {
                const max_b = try func.appendInst(gpa, vec_body, .vreduce, .i8, .{
                    .vred = .{ .op = .umax, .elem = .i8, .a = v },
                });
                const cmp_cond: ICmpCond = if (m.preds[0].pred == .ult) .ult else .ule;
                break :blk try func.appendInst(gpa, vec_body, .icmp, .i1, .{
                    .icmp = .{ .cond = cmp_cond, .a = max_b, .b = c_single_thresh },
                });
            },
            .ugt, .uge => blk: {
                const min_b = try func.appendInst(gpa, vec_body, .vreduce, .i8, .{
                    .vred = .{ .op = .umin, .elem = .i8, .a = v },
                });
                const cmp_cond: ICmpCond = if (m.preds[0].pred == .ugt) .ugt else .uge;
                break :blk try func.appendInst(gpa, vec_body, .icmp, .i1, .{
                    .icmp = .{ .cond = cmp_cond, .a = min_b, .b = c_single_thresh },
                });
            },
            .ne => unreachable,
        };
        var scalar_resume_args: [MAX_FAST_ARM_PARAMS]InstId = undefined;
        for (0..num_params) |pi| {
            const ui = param_to_upd[pi];
            scalar_resume_args[pi] = if (ui != 0xff) vec_params[ui] else hdr_params[pi];
        }
        _ = try func.addBrIf(gpa, vec_body, all_ok, vec_step, &.{}, m.header, scalar_resume_args[0..num_params]);
    }

    // 4. `vec_step`: advance cursor and updated accumulators by `W *% step` in their exact widths.
    var vacc_next: [MAX_FAST_ARM_PARAMS]InstId = undefined;
    var after_vals: [MAX_FAST_ARM_PARAMS]InstId = undefined;
    for (0..num_params) |pi| {
        const ui = param_to_upd[pi];
        if (ui != 0xff) {
            const next_val = try func.appendInst(gpa, vec_step, .add, hdr_param_tys[pi], .{
                .bin = .{ .a = vec_params[ui], .b = step_deltas[ui] },
            });
            vacc_next[ui] = next_val;
            after_vals[pi] = next_val;
        } else {
            after_vals[pi] = hdr_params[pi];
        }
    }
    const vi_next = vacc_next[iv_upd_slot];
    const more_vec = try func.appendInst(gpa, vec_step, .icmp, .i1, .{
        .icmp = .{ .cond = .ule, .a = vi_next, .b = vec_limit },
    });

    if (m.can_exit_directly) {
        _ = try func.addBrIf(gpa, vec_step, more_vec, vec_body, vacc_next[0..num_updated], vec_tail_check, &.{});

        // 5. `vec_tail_check`: resume scalar `header` if `vi_next < limit_val`, else exit directly.
        const more_scalar = try func.appendInst(gpa, vec_tail_check, .icmp, .i1, .{
            .icmp = .{ .cond = .ult, .a = vi_next, .b = limit_val },
        });
        var remapped_exit_args: [MAX_FAST_ARM_EXIT_ARGS]InstId = undefined;
        try materializeExitArgs(
            gpa,
            func,
            vec_tail_check,
            m.exit_args[0..m.num_exit_args],
            m.params[0..num_params],
            hdr_params[0..num_params],
            after_vals[0..num_params],
            remapped_exit_args[0..m.num_exit_args],
            !m.is_top_tested,
        );
        _ = try func.addBrIf(gpa, vec_tail_check, more_scalar, m.header, after_vals[0..num_params], live_exit_bb, remapped_exit_args[0..m.num_exit_args]);
    } else {
        _ = try func.addBrIf(gpa, vec_step, more_vec, vec_body, vacc_next[0..num_updated], m.header, after_vals[0..num_params]);
    }
}

// ---------------------------------------------------------------------------
// Provably Disjoint Contiguous Scalar Copy-Run Vectorization
// ---------------------------------------------------------------------------

const ConstPtrDecomp = struct {
    base: InstId,
    byte_off: i64,
};

fn decomposeConstPtr(func: *const Func, ptr_id: InstId, init_off: i32) ConstPtrDecomp {
    var cur = ptr_id;
    var off: i64 = init_off;
    var depth: u32 = 0;
    while (depth < 4) : (depth += 1) {
        const inst = func.instConst(cur);
        if (inst.op == .ptr_add) {
            if (getConstInt(func, inst.data.bin.b)) |c| {
                const cs: i64 = @bitCast(c);
                const sum = std.math.add(i64, off, cs) catch break;
                off = sum;
                cur = inst.data.bin.a;
                continue;
            }
        }
        break;
    }
    return .{ .base = cur, .byte_off = off };
}

/// Returns true iff `[dst_base + dst_off, +len)` and `[src_base + src_off, +len)` are
/// mathematically guaranteed not to overlap, making widening consecutive scalar loads+stores
/// into `v128`/`v256` copies 100% sound.
fn areCopyRunsProvablyDisjoint(
    func: *const Func,
    dst_base: InstId,
    src_base: InstId,
    dst_off: i64,
    src_off: i64,
    run_bytes: i64,
) bool {
    if (dst_base == src_base) {
        const diff = dst_off - src_off;
        const abs_diff: i64 = if (diff < 0) -diff else diff;
        return abs_diff >= run_bytes;
    }
    const d_inst = func.instConst(dst_base);
    const s_inst = func.instConst(src_base);
    const d_is_slot = d_inst.op == .stack_addr;
    const s_is_slot = s_inst.op == .stack_addr;
    if (d_is_slot and s_is_slot) {
        return d_inst.data.slot_off.slot != s_inst.data.slot_off.slot;
    }
    // A local stack slot of this activation can never alias an incoming entry pointer
    // parameter (allocated before this frame existed) or a read-only `.uav` symbol.
    const d_is_entry_param = d_inst.op == .block_param and d_inst.block.index() == 0;
    const s_is_entry_param = s_inst.op == .block_param and s_inst.block.index() == 0;
    const d_is_uav = d_inst.op == .sym_addr and d_inst.data.sym.kind == .uav;
    const s_is_uav = s_inst.op == .sym_addr and s_inst.data.sym.kind == .uav;
    if (d_is_slot and (s_is_entry_param or s_is_uav)) return true;
    if (s_is_slot and (d_is_entry_param or d_is_uav)) return true;
    return false;
}

/// Coalesces runs of consecutive provably-disjoint scalar `load` + `store` copy pairs
/// (such as `inline for (0..16) |i| m[i] = std.mem.readInt(u32, block[4*i..], .little)` in
/// BLAKE3/SHA/serialization prologues) into wide unaligned `v256`/`v128` `load` + `store`
/// pairs. Leaves any `< 16`-byte tail and any potentially aliasing run untouched.
pub fn coalesceContiguousCopies(gpa: Allocator, func: *Func, vec_bytes: u8) Allocator.Error!u32 {
    if (vec_bytes != 16 and vec_bytes != 32) return 0;
    const n_insts = func.insts.items.len;
    if (n_insts < 4) return 0;

    // Count total SSA uses across the function so we only fold single-use scalar loads.
    const use_counts = try gpa.alloc(u32, n_insts);
    defer gpa.free(use_counts);
    @memset(use_counts, 0);
    const CountCtx = struct {
        counts: []u32,
        fn visit(self: *@This(), id: InstId) error{}!void {
            if (id != .none and id.index() < self.counts.len) self.counts[id.index()] += 1;
        }
    };
    var cc: CountCtx = .{ .counts = use_counts };
    for (func.blocks.items) |*blk| {
        for (blk.insts.items) |iid| {
            func.forEachOperand(func.instConst(iid), &cc, error{}, CountCtx.visit) catch unreachable;
        }
    }

    const CopyPair = struct {
        ld_pos: usize,
        st_pos: usize,
        ld_id: InstId,
        st_id: InstId,
    };

    var total_coalesced: u32 = 0;
    var pairs: std.ArrayListUnmanaged(CopyPair) = .empty;
    defer pairs.deinit(gpa);
    var new_insts: std.ArrayListUnmanaged(InstId) = .empty;
    defer new_insts.deinit(gpa);
    var remove_pos: std.ArrayListUnmanaged(bool) = .empty;
    defer remove_pos.deinit(gpa);

    const Replacement = struct {
        insert_at: usize,
        src_base: InstId,
        dst_base: InstId,
        src_off0: i64,
        dst_off0: i64,
        aligned_bytes: u32,
    };
    var replacements: std.ArrayListUnmanaged(Replacement) = .empty;
    defer replacements.deinit(gpa);

    for (0..func.blocks.items.len) |bi| {
        const bid = BlockId.fromIndex(@intCast(bi));
        const insts = func.blockConst(bid).insts.items;
        if (insts.len < 4) continue;

        remove_pos.clearRetainingCapacity();
        try remove_pos.appendNTimes(gpa, false, insts.len);
        replacements.clearRetainingCapacity();

        var pos: usize = 0;
        while (pos < insts.len) {
            const first_id = insts[pos];
            const first = func.instConst(first_id);
            if (first.op != .load or first.data.load.flags.is_volatile or first.data.load.flags.is_atomic or
                first_id.index() >= use_counts.len or use_counts[first_id.index()] != 1)
            {
                pos += 1;
                continue;
            }
            const elem_bytes: u32 = switch (first.ty) {
                .i8 => 1,
                .i16 => 2,
                .i32, .f32 => 4,
                .i64, .f64 => 8,
                else => {
                    pos += 1;
                    continue;
                },
            };

            pairs.clearRetainingCapacity();
            var run_src_base: InstId = .none;
            var run_dst_base: InstId = .none;
            var run_src_off0: i64 = 0;
            var run_dst_off0: i64 = 0;
            var scan: usize = pos;

            while (scan < insts.len) {
                // Skip pure non-memory address arithmetic between pairs (`iconst`, `ptr_add`, ...).
                while (scan < insts.len) {
                    const si = func.instConst(insts[scan]);
                    if (si.op == .load) break;
                    if (!si.op.isPure() or si.op == .store or si.op == .vload_ext) break;
                    scan += 1;
                }
                if (scan >= insts.len) break;
                const ld_pos = scan;
                const ld_id = insts[ld_pos];
                const ld = func.instConst(ld_id);
                if (ld.op != .load or ld.ty != first.ty or ld.data.load.flags.is_volatile or ld.data.load.flags.is_atomic or
                    ld_id.index() >= use_counts.len or use_counts[ld_id.index()] != 1)
                {
                    break;
                }

                // Find the matching `store` after `ld_pos`, allowing only pure non-memory insts in between.
                var st_pos = ld_pos + 1;
                while (st_pos < insts.len) {
                    const si = func.instConst(insts[st_pos]);
                    if (si.op == .store) break;
                    if (!si.op.isPure() or si.op == .load or si.op == .vload_ext) break;
                    st_pos += 1;
                }
                if (st_pos >= insts.len) break;
                const st_id = insts[st_pos];
                const st = func.instConst(st_id);
                if (st.op != .store or st.data.store.val != ld_id or
                    st.data.store.flags.is_volatile or st.data.store.flags.is_atomic)
                {
                    break;
                }

                const src_d = decomposeConstPtr(func, ld.data.load.ptr, ld.data.load.off);
                const dst_d = decomposeConstPtr(func, st.data.store.ptr, st.data.store.off);

                if (pairs.items.len == 0) {
                    // Reject offsets outside `i32` immediately so subsequent `i64` offset
                    // additions can never overflow `i64`.
                    if (src_d.byte_off < std.math.minInt(i32) or src_d.byte_off > std.math.maxInt(i32) or
                        dst_d.byte_off < std.math.minInt(i32) or dst_d.byte_off > std.math.maxInt(i32))
                    {
                        break;
                    }
                    // Require both base pointers to be defined strictly BEFORE this run so the
                    // coalesced vector loads/stores can be placed at the start of the run.
                    if (func.instConst(src_d.base).block == bid) {
                        var defined_before = false;
                        for (insts[0..pos]) |pre_id| {
                            if (pre_id == src_d.base) {
                                defined_before = true;
                                break;
                            }
                        }
                        if (!defined_before and func.instConst(src_d.base).op != .block_param) break;
                    }
                    if (func.instConst(dst_d.base).block == bid) {
                        var defined_before = false;
                        for (insts[0..pos]) |pre_id| {
                            if (pre_id == dst_d.base) {
                                defined_before = true;
                                break;
                            }
                        }
                        if (!defined_before and func.instConst(dst_d.base).op != .block_param) break;
                    }
                    run_src_base = src_d.base;
                    run_dst_base = dst_d.base;
                    run_src_off0 = src_d.byte_off;
                    run_dst_off0 = dst_d.byte_off;
                } else {
                    const want_delta: i64 = @as(i64, @intCast(pairs.items.len)) * @as(i64, elem_bytes);
                    const want_src = std.math.add(i64, run_src_off0, want_delta) catch break;
                    const want_dst = std.math.add(i64, run_dst_off0, want_delta) catch break;
                    if (src_d.base != run_src_base or dst_d.base != run_dst_base or
                        src_d.byte_off != want_src or
                        dst_d.byte_off != want_dst)
                    {
                        break;
                    }
                }

                try pairs.append(gpa, .{ .ld_pos = ld_pos, .st_pos = st_pos, .ld_id = ld_id, .st_id = st_id });
                scan = st_pos + 1;
            }

            const run_bytes: usize = pairs.items.len * elem_bytes;
            const aligned_bytes: usize = run_bytes & ~@as(usize, 15);
            const fits_i32 = blk_fit: {
                if (run_src_off0 < std.math.minInt(i32) or run_dst_off0 < std.math.minInt(i32)) break :blk_fit false;
                const end_src = std.math.add(i64, run_src_off0, @as(i64, @intCast(aligned_bytes))) catch break :blk_fit false;
                const end_dst = std.math.add(i64, run_dst_off0, @as(i64, @intCast(aligned_bytes))) catch break :blk_fit false;
                break :blk_fit end_src <= std.math.maxInt(i32) and end_dst <= std.math.maxInt(i32);
            };

            if (aligned_bytes >= 16 and fits_i32 and
                areCopyRunsProvablyDisjoint(func, run_dst_base, run_src_base, run_dst_off0, run_src_off0, @intCast(aligned_bytes)))
            {
                const replace_pairs = aligned_bytes / elem_bytes;
                for (pairs.items[0..replace_pairs]) |pr| {
                    remove_pos.items[pr.ld_pos] = true;
                    remove_pos.items[pr.st_pos] = true;
                }
                try replacements.append(gpa, .{
                    .insert_at = pairs.items[0].st_pos,
                    .src_base = run_src_base,
                    .dst_base = run_dst_base,
                    .src_off0 = run_src_off0,
                    .dst_off0 = run_dst_off0,
                    .aligned_bytes = @intCast(aligned_bytes),
                });
                total_coalesced += 1;
                pos = pairs.items[replace_pairs - 1].st_pos + 1;
            } else {
                pos += 1;
            }
        }

        if (replacements.items.len == 0) continue;

        // Rebuild `blk.insts` inserting the wide `v256`/`v128` load+store pairs at each run's
        // first store site and omitting the replaced single-use scalar loads/stores.
        new_insts.clearRetainingCapacity();
        var rep_idx: usize = 0;
        const old_len = insts.len;
        // Snapshot old instruction IDs before `func.appendInst` appends new IDs into `blk.insts`.
        const old_snapshot = try gpa.dupe(InstId, insts);
        defer gpa.free(old_snapshot);

        // Append newly created vector instructions to `func.insts` (temporarily appended to `bid`,
        // then placed in exact order via `new_insts`).
        func.blockPtr(bid).insts.clearRetainingCapacity();
        for (0..old_len) |idx| {
            if (rep_idx < replacements.items.len and replacements.items[rep_idx].insert_at == idx) {
                const rep = replacements.items[rep_idx];
                rep_idx += 1;
                var off: u32 = 0;
                while (off < rep.aligned_bytes) {
                    const rem = rep.aligned_bytes - off;
                    const chunk: u32 = if (rem >= 32 and vec_bytes == 32) 32 else 16;
                    const vty: ScalarType = if (chunk == 32) .v256 else .v128;
                    const vld = try func.appendInst(gpa, bid, .load, vty, .{
                        .load = .{
                            .ptr = rep.src_base,
                            .off = @intCast(rep.src_off0 + @as(i64, off)),
                            .flags = MemFlags.fromAlign(1),
                        },
                    });
                    const vst = try func.appendInst(gpa, bid, .store, .void, .{
                        .store = .{
                            .ptr = rep.dst_base,
                            .val = vld,
                            .off = @intCast(rep.dst_off0 + @as(i64, off)),
                            .flags = MemFlags.fromAlign(1),
                        },
                    });
                    try new_insts.append(gpa, vld);
                    try new_insts.append(gpa, vst);
                    off += chunk;
                }
            }
            if (!remove_pos.items[idx]) {
                try new_insts.append(gpa, old_snapshot[idx]);
            }
        }
        func.blockPtr(bid).insts.clearRetainingCapacity();
        try func.blockPtr(bid).insts.appendSlice(gpa, new_insts.items);
    }

    return total_coalesced;
}
