//! Short-circuit boolean branch lowering for ZestOpt.
//!
//! Zig Sema lowers `if (a and b) { T } else { E }` and `if (a or b) { T } else { E }`
//! into a `block(bool)` that materializes a boolean value (`setcc` + `xor` + `test` + `je`)
//! followed by `cond_br(%blk, T, E)`.
//!
//! This pass rewrites single-use short-circuit `block(bool)` conditions directly into
//! structured `block(void)` jump targets (`then_blk` / `else_blk`) with zero code
//! duplication of `T` or `E`, collapsing chained `and`/`or` expressions into direct
//! conditional branches while preserving exact short-circuit evaluation order and
//! side-effect semantics.

const std = @import("std");
const Allocator = std.mem.Allocator;

const Air = @import("../Air.zig");
const Type = @import("../Type.zig");
const Zcu = @import("../Zcu.zig");

const air_walk = @import("air_walk.zig");

const ShortCircuitCtx = struct {
    pt: Zcu.PerThread,
    gpa: Allocator,
    air: *Air,
    air_instructions: std.MultiArrayList(Air.Inst),
    orig_inst_count: usize,
    use_counts: []u32,
    changed: bool,
};

const LogicKind = enum {
    logical_and,
    logical_or,
    /// General 2-way `cond_br(c) { ...then_prefix..., br(blk, then_val) } else { ...else_prefix..., br(blk, else_val) }`.
    branch_select,
};

const ShortCircuitMatch = struct {
    kind: LogicKind,
    prefix: []const Air.Inst.Index,
    /// Optional second prefix (instructions inside an unwrapped early-return `block(void)`
    /// before its `cond_br`).
    prefix2: []const Air.Inst.Index = &.{},
    lhs_cond: Air.Inst.Ref,
    rhs_prefix: []const Air.Inst.Index,
    rhs_val: Air.Inst.Ref,
    /// Only used when `kind == .branch_select`: the `then` branch prefix & value
    /// (`rhs_prefix` / `rhs_val` hold the `else` branch).
    then_prefix: []const Air.Inst.Index = &.{},
    then_val: Air.Inst.Ref = .none,
};

pub fn lowerShortCircuitBranches(pt: Zcu.PerThread, air: *Air) Allocator.Error!void {
    const zcu = pt.zcu;
    const ip = &zcu.intern_pool;
    const gpa = zcu.gpa;

    const orig_inst_count = air.instructions.len;
    if (orig_inst_count < 2) return;

    // Fast pre-check: only allocate and walk if there is at least one `cond_br`
    // whose condition is a `.block` of type `bool` (optionally wrapped in `.not`).
    const tags = air.instructions.items(.tag);
    const datas = air.instructions.items(.data);
    var has_candidate = false;
    for (tags, 0..) |tag, i| {
        if (tag == .cond_br) {
            var cond_ref = datas[i].pl_op.operand;
            if (cond_ref.toIndexAllowNone()) |ci| {
                if (tags[@backingInt(ci)] == .not) {
                    cond_ref = datas[@backingInt(ci)].ty_op.operand;
                }
            }
            if (cond_ref.toIndexAllowNone()) |cond_idx| {
                if (tags[@backingInt(cond_idx)] == .block and
                    air.typeOfIndex(cond_idx, ip).toIntern() == .bool_type)
                {
                    has_candidate = true;
                    break;
                }
            }
        }
    }
    if (!has_candidate) return;

    const use_counts = try gpa.alloc(u32, orig_inst_count);
    defer gpa.free(use_counts);
    @memset(use_counts, 0);

    countUsesBody(zcu, air, air.getMainBody(), use_counts);

    var ctx: ShortCircuitCtx = .{
        .pt = pt,
        .gpa = gpa,
        .air = air,
        .air_instructions = air.instructions.toMultiArrayList(),
        .orig_inst_count = orig_inst_count,
        .use_counts = use_counts,
        .changed = false,
    };
    defer {
        air.instructions = ctx.air_instructions.slice();
    }

    const main_body_copy = try gpa.dupe(Air.Inst.Index, air.getMainBody());
    defer gpa.free(main_body_copy);

    var new_main: std.ArrayListUnmanaged(Air.Inst.Index) = .empty;
    defer new_main.deinit(gpa);

    try rewriteBody(&ctx, main_body_copy, &new_main);

    if (ctx.changed) {
        const new_payload = try appendBlockExtra(&ctx, new_main.items);
        ctx.air.extra.items[@backingInt(Air.ExtraIndex.main_block)] = new_payload;
    }
}

const UseCountCtx = struct {
    use_counts: []u32,
};

fn countOperandUse(u: *UseCountCtx, ref: *Air.Inst.Ref) void {
    if (ref.toIndexAllowNone()) |idx| {
        const raw = @backingInt(idx);
        if (raw < u.use_counts.len) {
            u.use_counts[raw] += 1;
        }
    }
}

fn countUsesBody(zcu: *const Zcu, air: *Air, body: []const Air.Inst.Index, use_counts: []u32) void {
    var u: UseCountCtx = .{ .use_counts = use_counts };
    const tags = air.instructions.items(.tag);
    for (body) |inst| {
        air_walk.forEachOperandAir(zcu, air, inst, &u, countOperandUse);
        switch (tags[@backingInt(inst)]) {
            .block, .loop => countUsesBody(zcu, air, air.unwrapBlock(inst).body, use_counts),
            .dbg_inline_block => countUsesBody(zcu, air, air.unwrapDbgBlock(inst).body, use_counts),
            .@"try", .try_cold => countUsesBody(zcu, air, air.unwrapTry(inst).else_body, use_counts),
            .try_ptr, .try_ptr_cold => countUsesBody(zcu, air, air.unwrapTryPtr(inst).else_body, use_counts),
            .cond_br => {
                const cb = air.unwrapCondBr(inst);
                countUsesBody(zcu, air, cb.then_body, use_counts);
                countUsesBody(zcu, air, cb.else_body, use_counts);
            },
            .switch_br, .loop_switch_br => {
                const sw = air.unwrapSwitch(inst);
                var it = sw.iterateCases();
                while (it.next()) |case| {
                    countUsesBody(zcu, air, case.body, use_counts);
                }
                countUsesBody(zcu, air, it.elseBody(), use_counts);
            },
            else => {},
        }
    }
}

fn countBrsTargeting(air: *const Air, body: []const Air.Inst.Index, target: Air.Inst.Index) u32 {
    const tags = air.instructions.items(.tag);
    const datas = air.instructions.items(.data);
    var count: u32 = 0;
    for (body) |inst| {
        switch (tags[@backingInt(inst)]) {
            .br => {
                if (datas[@backingInt(inst)].br.block_inst == target) count += 1;
            },
            .block, .loop => count += countBrsTargeting(air, air.unwrapBlock(inst).body, target),
            .dbg_inline_block => count += countBrsTargeting(air, air.unwrapDbgBlock(inst).body, target),
            .@"try", .try_cold => count += countBrsTargeting(air, air.unwrapTry(inst).else_body, target),
            .try_ptr, .try_ptr_cold => count += countBrsTargeting(air, air.unwrapTryPtr(inst).else_body, target),
            .cond_br => {
                const cb = air.unwrapCondBr(inst);
                count += countBrsTargeting(air, cb.then_body, target);
                count += countBrsTargeting(air, cb.else_body, target);
            },
            .switch_br, .loop_switch_br => {
                const sw = air.unwrapSwitch(inst);
                var it = sw.iterateCases();
                while (it.next()) |case| {
                    count += countBrsTargeting(air, case.body, target);
                }
                count += countBrsTargeting(air, it.elseBody(), target);
            },
            else => {},
        }
    }
    return count;
}

fn isDbgOnly(tag: Air.Inst.Tag) bool {
    return tag == .dbg_stmt or tag == .dbg_empty_stmt;
}

/// Returns the index of the last non-debug instruction in `slice`, or `null` if none.
fn findLastNonDbg(tags: []const Air.Inst.Tag, slice: []const Air.Inst.Index) ?usize {
    var i = slice.len;
    while (i > 0) {
        i -= 1;
        if (!isDbgOnly(tags[@backingInt(slice[i])])) return i;
    }
    return null;
}

/// Returns true if all instructions in `slice[0..slice.len - 1]` are debug-only
/// and `slice[slice.len - 1]` is the only non-debug instruction.
fn onlyTrailingInst(tags: []const Air.Inst.Tag, slice: []const Air.Inst.Index) ?Air.Inst.Index {
    if (slice.len == 0) return null;
    const last = slice[slice.len - 1];
    for (slice[0 .. slice.len - 1]) |inst| {
        if (!isDbgOnly(tags[@backingInt(inst)])) return null;
    }
    return last;
}

fn matchShortCircuitBlock(ctx: *ShortCircuitCtx, blk_idx: Air.Inst.Index) ?ShortCircuitMatch {
    const raw = @backingInt(blk_idx);
    if (raw >= ctx.orig_inst_count) return null;
    if (ctx.use_counts[raw] != 1) return null;

    ctx.air.instructions = ctx.air_instructions.slice();
    const ip = &ctx.pt.zcu.intern_pool;
    const tags = ctx.air.instructions.items(.tag);
    const datas = ctx.air.instructions.items(.data);

    if (tags[raw] != .block) return null;
    if (ctx.air.typeOfIndex(blk_idx, ip).toIntern() != .bool_type) return null;

    const blk_body = ctx.air.unwrapBlock(blk_idx).body;
    if (blk_body.len == 0) return null;

    const term = blk_body[blk_body.len - 1];
    if (tags[@backingInt(term)] == .br) {
        // Early-return `block(void)` pattern (emitted by Sema/inliner for
        // `if (cond) return val1; return val2;`, e.g. multi-key sort comparators):
        //   %blk = block(bool) {
        //     ...prefix1...
        //     %inner = block(void) {
        //       ...prefix2...
        //       cond_br(%c) { ...early_prefix..., br(%blk, %v1) } else { [dbg...] br(%inner, void) }
        //     }
        //     ...fallthrough_prefix...
        //     br(%blk, %v2)
        //   }
        const final_br = datas[@backingInt(term)].br;
        if (final_br.block_inst != blk_idx) return null;
        if (final_br.operand.toIndexAllowNone() == null) return null;
        if (countBrsTargeting(ctx.air, blk_body, blk_idx) != 2) return null;

        // Scan backward in `blk_body[0 .. blk_body.len - 1]` for the single `block(void)`
        // that contains the early-return `br(blk_idx, ...)`.
        var inner_pos_opt: ?usize = null;
        var scan_i: usize = blk_body.len - 1;
        while (scan_i > 0) {
            scan_i -= 1;
            const cand = blk_body[scan_i];
            if (tags[@backingInt(cand)] == .block and
                ctx.air.typeOfIndex(cand, ip).toIntern() == .void_type)
            {
                if (countBrsTargeting(ctx.air, ctx.air.unwrapBlock(cand).body, blk_idx) == 1) {
                    inner_pos_opt = scan_i;
                    break;
                }
            }
        }
        const inner_pos = inner_pos_opt orelse return null;
        const inner_idx = blk_body[inner_pos];
        const inner_body = ctx.air.unwrapBlock(inner_idx).body;
        if (inner_body.len == 0) return null;
        const inner_term = inner_body[inner_body.len - 1];
        if (tags[@backingInt(inner_term)] != .cond_br) return null;
        if (countBrsTargeting(ctx.air, inner_body, inner_idx) != 1) return null;

        const icb = ctx.air.unwrapCondBr(inner_term);
        if (icb.condition.toIndexAllowNone() == null) return null;
        if (icb.then_body.len == 0 or icb.else_body.len == 0) return null;
        const fallthrough_prefix = blk_body[inner_pos + 1 .. blk_body.len - 1];

        // Case A: `then` early-returns `br(blk_idx, v1)`, `else` falls through `br(inner_idx, void)`.
        if (onlyTrailingInst(tags, icb.else_body)) |else_only| {
            if (tags[@backingInt(else_only)] == .br and
                datas[@backingInt(else_only)].br.block_inst == inner_idx)
            {
                const then_last = icb.then_body[icb.then_body.len - 1];
                if (tags[@backingInt(then_last)] == .br) {
                    const then_br = datas[@backingInt(then_last)].br;
                    if (then_br.block_inst == blk_idx and then_br.operand.toIndexAllowNone() != null) {
                        return .{
                            .kind = .branch_select,
                            .prefix = blk_body[0..inner_pos],
                            .prefix2 = inner_body[0 .. inner_body.len - 1],
                            .lhs_cond = icb.condition,
                            .then_prefix = icb.then_body[0 .. icb.then_body.len - 1],
                            .then_val = then_br.operand,
                            .rhs_prefix = fallthrough_prefix,
                            .rhs_val = final_br.operand,
                        };
                    }
                }
            }
        }

        // Case B: `then` falls through `br(inner_idx, void)`, `else` early-returns `br(blk_idx, v1)`.
        if (onlyTrailingInst(tags, icb.then_body)) |then_only| {
            if (tags[@backingInt(then_only)] == .br and
                datas[@backingInt(then_only)].br.block_inst == inner_idx)
            {
                const else_last = icb.else_body[icb.else_body.len - 1];
                if (tags[@backingInt(else_last)] == .br) {
                    const else_br = datas[@backingInt(else_last)].br;
                    if (else_br.block_inst == blk_idx and else_br.operand.toIndexAllowNone() != null) {
                        return .{
                            .kind = .branch_select,
                            .prefix = blk_body[0..inner_pos],
                            .prefix2 = inner_body[0 .. inner_body.len - 1],
                            .lhs_cond = icb.condition,
                            .then_prefix = fallthrough_prefix,
                            .then_val = final_br.operand,
                            .rhs_prefix = icb.else_body[0 .. icb.else_body.len - 1],
                            .rhs_val = else_br.operand,
                        };
                    }
                }
            }
        }
        return null;
    }

    if (tags[@backingInt(term)] != .cond_br) return null;

    const cb = ctx.air.unwrapCondBr(term);
    // Both LHS condition and RHS value must be runtime SSA values (not comptime
    // `bool_true`/`bool_false`/`undef`), otherwise a synthesized `block(void)` target
    // (`then_blk`, `else_blk`, or `next_blk`) would have 0 `br`s targeting it, violating
    // `Air.Liveness` (post-live-set must be a subset of pre-live-set for non-noreturn blocks).
    if (cb.condition.toIndexAllowNone() == null) return null;
    const then_body = cb.then_body;
    const else_body = cb.else_body;
    if (then_body.len == 0 or else_body.len == 0) return null;

    // Pattern AND:
    //   cond_br(lhs) { ...rhs_prefix..., br(blk, rhs_val) } else { [dbg...] br(blk, false) }
    if (onlyTrailingInst(tags, else_body)) |else_only| {
        if (tags[@backingInt(else_only)] == .br) {
            const else_br = datas[@backingInt(else_only)].br;
            const then_last = then_body[then_body.len - 1];
            if (else_br.block_inst == blk_idx and
                else_br.operand == .bool_false and
                tags[@backingInt(then_last)] == .br)
            {
                const then_br = datas[@backingInt(then_last)].br;
                if (then_br.block_inst == blk_idx and then_br.operand.toIndexAllowNone() != null) {
                    // Ensure no other `br` anywhere inside `blk_body` targets `blk_idx`.
                    if (countBrsTargeting(ctx.air, blk_body, blk_idx) != 2) return null;
                    return .{
                        .kind = .logical_and,
                        .prefix = blk_body[0 .. blk_body.len - 1],
                        .lhs_cond = cb.condition,
                        .rhs_prefix = then_body[0 .. then_body.len - 1],
                        .rhs_val = then_br.operand,
                    };
                }
            }
        }
    }

    // Pattern OR:
    //   cond_br(lhs) { [dbg...] br(blk, true) } else { ...rhs_prefix..., br(blk, rhs_val) }
    if (onlyTrailingInst(tags, then_body)) |then_only| {
        if (tags[@backingInt(then_only)] == .br) {
            const then_br = datas[@backingInt(then_only)].br;
            const else_last = else_body[else_body.len - 1];
            if (then_br.block_inst == blk_idx and
                then_br.operand == .bool_true and
                tags[@backingInt(else_last)] == .br)
            {
                const else_br = datas[@backingInt(else_last)].br;
                if (else_br.block_inst == blk_idx and else_br.operand.toIndexAllowNone() != null) {
                    if (countBrsTargeting(ctx.air, blk_body, blk_idx) != 2) return null;
                    return .{
                        .kind = .logical_or,
                        .prefix = blk_body[0 .. blk_body.len - 1],
                        .lhs_cond = cb.condition,
                        .rhs_prefix = else_body[0 .. else_body.len - 1],
                        .rhs_val = else_br.operand,
                    };
                }
            }
        }
    }

    // Pattern BRANCH_SELECT (e.g. inlined multi-return comparator `if (a.k != b.k) return a.k < b.k; return a.t < b.t;`):
    //   cond_br(c) { ...then_prefix..., br(blk, then_val) } else { ...else_prefix..., br(blk, else_val) }
    // where both `then_val` and `else_val` are runtime SSA bools.
    {
        const then_last = then_body[then_body.len - 1];
        const else_last = else_body[else_body.len - 1];
        if (tags[@backingInt(then_last)] == .br and tags[@backingInt(else_last)] == .br) {
            const then_br = datas[@backingInt(then_last)].br;
            const else_br = datas[@backingInt(else_last)].br;
            if (then_br.block_inst == blk_idx and else_br.block_inst == blk_idx and
                then_br.operand.toIndexAllowNone() != null and
                else_br.operand.toIndexAllowNone() != null and
                countBrsTargeting(ctx.air, blk_body, blk_idx) == 2)
            {
                return .{
                    .kind = .branch_select,
                    .prefix = blk_body[0 .. blk_body.len - 1],
                    .lhs_cond = cb.condition,
                    .then_prefix = then_body[0 .. then_body.len - 1],
                    .then_val = then_br.operand,
                    .rhs_prefix = else_body[0 .. else_body.len - 1],
                    .rhs_val = else_br.operand,
                };
            }
        }
    }

    return null;
}

fn appendInst(ctx: *ShortCircuitCtx, inst: Air.Inst) Allocator.Error!Air.Inst.Index {
    const idx: Air.Inst.Index = @fromBackingInt(@as(u32, @intCast(ctx.air_instructions.len)));
    try ctx.air_instructions.append(ctx.gpa, inst);
    ctx.air.instructions = ctx.air_instructions.slice();
    return idx;
}

fn appendBlockExtra(ctx: *ShortCircuitCtx, body: []const Air.Inst.Index) Allocator.Error!u32 {
    const start: u32 = @intCast(ctx.air.extra.items.len);
    try ctx.air.extra.ensureUnusedCapacity(ctx.gpa, 1 + body.len);
    ctx.air.extra.appendAssumeCapacity(@intCast(body.len));
    ctx.air.extra.appendSliceAssumeCapacity(@ptrCast(body));
    return start;
}

fn appendCondBrInst(
    ctx: *ShortCircuitCtx,
    cond_ref: Air.Inst.Ref,
    then_body: []const Air.Inst.Index,
    else_body: []const Air.Inst.Index,
) Allocator.Error!Air.Inst.Index {
    const start: u32 = @intCast(ctx.air.extra.items.len);
    try ctx.air.extra.ensureUnusedCapacity(ctx.gpa, 3 + then_body.len + else_body.len);
    ctx.air.extra.appendAssumeCapacity(@intCast(then_body.len));
    ctx.air.extra.appendAssumeCapacity(@intCast(else_body.len));
    ctx.air.extra.appendAssumeCapacity(@bitCast(Air.CondBr.BranchHints{}));
    ctx.air.extra.appendSliceAssumeCapacity(@ptrCast(then_body));
    ctx.air.extra.appendSliceAssumeCapacity(@ptrCast(else_body));
    return appendInst(ctx, .{
        .tag = .cond_br,
        .data = .{ .pl_op = .{ .operand = cond_ref, .payload = start } },
    });
}

fn appendBrVoidInst(ctx: *ShortCircuitCtx, target_blk: Air.Inst.Index) Allocator.Error!Air.Inst.Index {
    return appendInst(ctx, .{
        .tag = .br,
        .data = .{ .br = .{ .block_inst = target_blk, .operand = .void_value } },
    });
}

fn appendVoidBlockPlaceholder(ctx: *ShortCircuitCtx) Allocator.Error!Air.Inst.Index {
    return appendInst(ctx, .{
        .tag = .block,
        .data = .{ .ty_pl = .{ .ty = Type.void, .payload = 0 } },
    });
}

fn emitRhsBranch(
    ctx: *ShortCircuitCtx,
    rhs_prefix: []const Air.Inst.Index,
    rhs_val: Air.Inst.Ref,
    true_blk: Air.Inst.Index,
    false_blk: Air.Inst.Index,
    out_body: *std.ArrayListUnmanaged(Air.Inst.Index),
) Allocator.Error!void {
    // Check if `rhs_val` is itself a single-use short-circuit `block(bool)`
    // as the last non-debug instruction of `rhs_prefix`.
    ctx.air.instructions = ctx.air_instructions.slice();
    if (findLastNonDbg(ctx.air.instructions.items(.tag), rhs_prefix)) |rhs_pos| {
        if (rhs_val.toIndexAllowNone()) |rhs_idx| {
            if (rhs_prefix[rhs_pos] == rhs_idx) {
                if (matchShortCircuitBlock(ctx, rhs_idx) != null) {
                    // Inline `rhs_idx` directly, allowing it to consume any chained LHS blocks from `rhs_prefix[0..rhs_pos]`.
                    var rhs_outer: []const Air.Inst.Index = rhs_prefix[0..rhs_pos];
                    var inner_body: std.ArrayListUnmanaged(Air.Inst.Index) = .empty;
                    defer inner_body.deinit(ctx.gpa);
                    try buildShortCircuitBody(ctx, rhs_idx, true_blk, false_blk, &rhs_outer, &inner_body);
                    try rewritePrefixInsts(ctx, rhs_outer, out_body);
                    try out_body.appendSlice(ctx.gpa, inner_body.items);
                    return;
                }
            }
        }
    }

    try rewritePrefixInsts(ctx, rhs_prefix, out_body);

    const br_t = try appendBrVoidInst(ctx, true_blk);
    const br_f = try appendBrVoidInst(ctx, false_blk);
    const cb = try appendCondBrInst(ctx, rhs_val, &.{br_t}, &.{br_f});
    try out_body.append(ctx.gpa, cb);
}

const BoundKind = enum {
    lower,
    upper,
};

const IntBound = struct {
    x: Air.Inst.Ref,
    ty: Type,
    bits: u16,
    signed: bool,
    kind: BoundKind,
    /// Two's-complement bit pattern masked to `bits` (or raw unsigned value).
    u_val: u64,
    /// Signed value when `signed == true`.
    s_val: i64,
};

const RangeCheck = struct {
    x: Air.Inst.Ref,
    ty: Type,
    bits: u16,
    signed: bool,
    u_lo: u64,
    span: u64,
};

const ConstSetMatch = struct {
    x: Air.Inst.Ref,
    ty: Type,
    bits: u16,
    mask: u64,
    max_c: u64,
    new_outer_prefix: []const Air.Inst.Index,
};

fn bitMask(bits: u16) u64 {
    return if (bits == 64) std.math.maxInt(u64) else (@as(u64, 1) << @intCast(bits)) - 1;
}

fn getConstU64(zcu: *const Zcu, ref: Air.Inst.Ref) ?u64 {
    const ip = &zcu.intern_pool;
    const ip_idx = ref.toInterned() orelse return null;
    return switch (ip.indexToKey(ip_idx)) {
        .int => |int| switch (int.storage) {
            .u64 => |v| v,
            .i64 => |v| if (v >= 0) @as(u64, @intCast(v)) else null,
            else => null,
        },
        else => null,
    };
}

fn getConstI64(zcu: *const Zcu, ref: Air.Inst.Ref) ?i64 {
    const ip = &zcu.intern_pool;
    const ip_idx = ref.toInterned() orelse return null;
    return switch (ip.indexToKey(ip_idx)) {
        .int => |int| switch (int.storage) {
            .i64 => |v| v,
            .u64 => |v| if (v <= @as(u64, std.math.maxInt(i64))) @as(i64, @intCast(v)) else null,
            else => null,
        },
        else => null,
    };
}

fn matchIntBound(ctx: *ShortCircuitCtx, cmp_idx: Air.Inst.Index) ?IntBound {
    ctx.air.instructions = ctx.air_instructions.slice();
    const zcu = ctx.pt.zcu;
    const ip = &zcu.intern_pool;
    const raw = @backingInt(cmp_idx);
    const tag = ctx.air.instructions.items(.tag)[raw];
    const op: enum { lt, lte, gt, gte } = switch (tag) {
        .cmp_lt, .cmp_lt_optimized => .lt,
        .cmp_lte, .cmp_lte_optimized => .lte,
        .cmp_gt, .cmp_gt_optimized => .gt,
        .cmp_gte, .cmp_gte_optimized => .gte,
        else => return null,
    };
    const bin = ctx.air.instructions.items(.data)[raw].bin_op;
    const ty = ctx.air.typeOf(bin.lhs, ip);
    if (ty.zigTypeTag(zcu) != .int) return null;
    const info = ty.intInfo(zcu);
    const bits = info.bits;
    if (bits != 8 and bits != 16 and bits != 32 and bits != 64) return null;
    const signed = info.signedness == .signed;

    // Normalize so `x` is runtime SSA and `c_ref` is constant; flip `op` if constant is on LHS.
    var x: Air.Inst.Ref = undefined;
    var c_ref: Air.Inst.Ref = undefined;
    var norm_op = op;
    if (bin.lhs.toIndexAllowNone() != null and bin.rhs.toInterned() != null) {
        x = bin.lhs;
        c_ref = bin.rhs;
    } else if (bin.rhs.toIndexAllowNone() != null and bin.lhs.toInterned() != null) {
        x = bin.rhs;
        c_ref = bin.lhs;
        norm_op = switch (op) {
            .lt => .gt,
            .lte => .gte,
            .gt => .lt,
            .gte => .lte,
        };
    } else {
        return null;
    }

    const mask = bitMask(bits);
    if (!signed) {
        const c = getConstU64(zcu, c_ref) orelse return null;
        if (c > mask) return null;
        return switch (norm_op) {
            .gte => .{ .x = x, .ty = ty, .bits = bits, .signed = false, .kind = .lower, .u_val = c, .s_val = 0 },
            .lte => .{ .x = x, .ty = ty, .bits = bits, .signed = false, .kind = .upper, .u_val = c, .s_val = 0 },
            .gt => if (c < mask)
                .{ .x = x, .ty = ty, .bits = bits, .signed = false, .kind = .lower, .u_val = c + 1, .s_val = 0 }
            else
                null,
            .lt => if (c > 0)
                .{ .x = x, .ty = ty, .bits = bits, .signed = false, .kind = .upper, .u_val = c - 1, .s_val = 0 }
            else
                null,
        };
    } else {
        const c = getConstI64(zcu, c_ref) orelse return null;
        const min_s: i64 = if (bits == 64) std.math.minInt(i64) else -(@as(i64, 1) << @intCast(bits - 1));
        const max_s: i64 = if (bits == 64) std.math.maxInt(i64) else (@as(i64, 1) << @intCast(bits - 1)) - 1;
        if (c < min_s or c > max_s) return null;
        return switch (norm_op) {
            .gte => .{ .x = x, .ty = ty, .bits = bits, .signed = true, .kind = .lower, .u_val = @as(u64, @bitCast(c)) & mask, .s_val = c },
            .lte => .{ .x = x, .ty = ty, .bits = bits, .signed = true, .kind = .upper, .u_val = @as(u64, @bitCast(c)) & mask, .s_val = c },
            .gt => if (c < max_s)
                .{ .x = x, .ty = ty, .bits = bits, .signed = true, .kind = .lower, .u_val = @as(u64, @bitCast(c + 1)) & mask, .s_val = c + 1 }
            else
                null,
            .lt => if (c > min_s)
                .{ .x = x, .ty = ty, .bits = bits, .signed = true, .kind = .upper, .u_val = @as(u64, @bitCast(c - 1)) & mask, .s_val = c - 1 }
            else
                null,
        };
    }
}

fn tryMatchRangeFromMatch(ctx: *ShortCircuitCtx, m: ShortCircuitMatch) ?RangeCheck {
    if (m.kind != .logical_and) return null;
    ctx.air.instructions = ctx.air_instructions.slice();
    const tags = ctx.air.instructions.items(.tag);

    // `m.rhs_prefix` must contain ONLY the single comparison instruction `rhs_idx` (plus optional dbg).
    const rhs_only = onlyTrailingInst(tags, m.rhs_prefix) orelse return null;
    const rhs_idx = m.rhs_val.toIndexAllowNone() orelse return null;
    if (rhs_only != rhs_idx) return null;

    const lhs_idx = m.lhs_cond.toIndexAllowNone() orelse return null;
    const b1 = matchIntBound(ctx, lhs_idx) orelse return null;
    const b2 = matchIntBound(ctx, rhs_idx) orelse return null;
    if (b1.x != b2.x or b1.ty.toIntern() != b2.ty.toIntern()) return null;
    if (b1.kind == b2.kind) return null;

    const lo_b = if (b1.kind == .lower) b1 else b2;
    const hi_b = if (b1.kind == .upper) b1 else b2;
    if (lo_b.signed) {
        if (lo_b.s_val > hi_b.s_val) return null;
    } else {
        if (lo_b.u_val > hi_b.u_val) return null;
    }

    const mask = bitMask(lo_b.bits);
    const span = (hi_b.u_val -% lo_b.u_val) & mask;
    if (span >= mask) return null; // full type range (always true) — don't emit constant cond_br

    return .{
        .x = lo_b.x,
        .ty = lo_b.ty,
        .bits = lo_b.bits,
        .signed = lo_b.signed,
        .u_lo = lo_b.u_val,
        .span = span,
    };
}

/// Checks that `slice` contains only debug instructions, plus optionally `allowed_inst` once.
fn prefixOnlyDbgOrInst(tags: []const Air.Inst.Tag, slice: []const Air.Inst.Index, allowed_inst: ?Air.Inst.Index) bool {
    for (slice) |inst| {
        if (isDbgOnly(tags[@backingInt(inst)])) continue;
        if (allowed_inst) |a| {
            if (inst == a) continue;
        }
        return false;
    }
    return true;
}

fn emitRangeCheck(
    ctx: *ShortCircuitCtx,
    rc: RangeCheck,
    true_blk: Air.Inst.Index,
    false_blk: Air.Inst.Index,
    out_body: *std.ArrayListUnmanaged(Air.Inst.Index),
) Allocator.Error!void {
    const u_ty = if (rc.signed) try ctx.pt.intType(.unsigned, rc.bits) else rc.ty;
    var ux_ref = rc.x;
    if (rc.signed) {
        const bc = try appendInst(ctx, .{
            .tag = .bit_cast,
            .data = .{ .ty_op = .{ .ty = u_ty, .operand = rc.x } },
        });
        try out_body.append(ctx.gpa, bc);
        ux_ref = bc.toRef();
    }

    var val_ref = ux_ref;
    if (rc.u_lo != 0) {
        const lo_ref = try ctx.pt.intRef(u_ty, rc.u_lo);
        const sub = try appendInst(ctx, .{
            .tag = .sub_wrap,
            .data = .{ .bin_op = .{ .lhs = ux_ref, .rhs = lo_ref } },
        });
        try out_body.append(ctx.gpa, sub);
        val_ref = sub.toRef();
    }

    const span_ref = try ctx.pt.intRef(u_ty, rc.span);
    const cmp = try appendInst(ctx, .{
        .tag = .cmp_lte,
        .data = .{ .bin_op = .{ .lhs = val_ref, .rhs = span_ref } },
    });
    try out_body.append(ctx.gpa, cmp);

    const br_t = try appendBrVoidInst(ctx, true_blk);
    const br_f = try appendBrVoidInst(ctx, false_blk);
    const cb = try appendCondBrInst(ctx, cmp.toRef(), &.{br_t}, &.{br_f});
    try out_body.append(ctx.gpa, cb);
}

const EqConstUnsigned = struct {
    x: Air.Inst.Ref,
    ty: Type,
    bits: u16,
    c: u64,
};

fn matchEqConstUnsignedAny(ctx: *ShortCircuitCtx, cmp_idx: Air.Inst.Index) ?EqConstUnsigned {
    ctx.air.instructions = ctx.air_instructions.slice();
    const zcu = ctx.pt.zcu;
    const ip = &zcu.intern_pool;
    const raw = @backingInt(cmp_idx);
    const tag = ctx.air.instructions.items(.tag)[raw];
    if (tag != .cmp_eq and tag != .cmp_eq_optimized) return null;
    const bin = ctx.air.instructions.items(.data)[raw].bin_op;
    const ty = ctx.air.typeOf(bin.lhs, ip);
    if (ty.zigTypeTag(zcu) != .int) return null;
    const info = ty.intInfo(zcu);
    if (info.signedness != .unsigned) return null;
    if (info.bits != 8 and info.bits != 16 and info.bits != 32 and info.bits != 64) return null;
    const mask = bitMask(info.bits);

    if (bin.lhs.toIndexAllowNone() != null) {
        if (getConstU64(zcu, bin.rhs)) |c| {
            if (c <= mask) return .{ .x = bin.lhs, .ty = ty, .bits = info.bits, .c = c };
        }
    } else if (bin.rhs.toIndexAllowNone() != null) {
        if (getConstU64(zcu, bin.lhs)) |c| {
            if (c <= mask) return .{ .x = bin.rhs, .ty = ty, .bits = info.bits, .c = c };
        }
    }
    return null;
}

fn matchEqConstUnsigned(ctx: *ShortCircuitCtx, cmp_idx: Air.Inst.Index) ?EqConstUnsigned {
    const res = matchEqConstUnsignedAny(ctx, cmp_idx) orelse return null;
    if (res.c > 63) return null;
    return res;
}

fn isSingleUseOrig(ctx: *const ShortCircuitCtx, idx: Air.Inst.Index) bool {
    const raw = @backingInt(idx);
    return raw < ctx.orig_inst_count and ctx.use_counts[raw] == 1;
}

/// Matches a left-associated short-circuit `or` chain of 3..8 `x == c_i` comparisons
/// where all `c_i` are in `[0, 63]` on the same unsigned integer `x`.
fn tryMatchConstSetOr(
    ctx: *ShortCircuitCtx,
    blk_idx: Air.Inst.Index,
    outer_prefix: []const Air.Inst.Index,
) ?ConstSetMatch {
    ctx.air.instructions = ctx.air_instructions.slice();
    const tags = ctx.air.instructions.items(.tag);

    var cur_blk = blk_idx;
    var cur_outer = outer_prefix;
    var x_ref: ?Air.Inst.Ref = null;
    var x_ty: Type = undefined;
    var x_bits: u16 = 0;
    var mask: u64 = 0;
    var max_c: u64 = 0;
    var count: u32 = 0;

    while (count < 8) {
        const m = matchShortCircuitBlock(ctx, cur_blk) orelse return null;
        if (m.kind != .logical_or) return null;

        // RHS must be just `cmp_eq(x, c)` with `c <= 63`.
        const rhs_only = onlyTrailingInst(tags, m.rhs_prefix) orelse return null;
        const rhs_idx = m.rhs_val.toIndexAllowNone() orelse return null;
        if (rhs_only != rhs_idx) return null;
        const rhs_eq = matchEqConstUnsigned(ctx, rhs_idx) orelse return null;
        if (x_ref) |xr| {
            if (xr != rhs_eq.x or x_ty.toIntern() != rhs_eq.ty.toIntern()) return null;
        } else {
            x_ref = rhs_eq.x;
            x_ty = rhs_eq.ty;
            x_bits = rhs_eq.bits;
        }
        mask |= (@as(u64, 1) << @intCast(rhs_eq.c));
        if (rhs_eq.c > max_c) max_c = rhs_eq.c;
        count += 1;

        const lhs_idx = m.lhs_cond.toIndexAllowNone() orelse return null;

        // Check if LHS is another `logical_or` block in `m.prefix` or `cur_outer`.
        if (findLastNonDbg(tags, m.prefix)) |lhs_pos| {
            if (m.prefix[lhs_pos] == lhs_idx and matchShortCircuitBlock(ctx, lhs_idx) != null) {
                if (!prefixOnlyDbgOrInst(tags, m.prefix[0..lhs_pos], null)) return null;
                cur_blk = lhs_idx;
                continue;
            }
            // Otherwise, LHS must be the base `cmp_eq(x, c0)` as the only non-dbg inst in `m.prefix`.
            if (onlyTrailingInst(tags, m.prefix) != lhs_idx) return null;
            const lhs_eq = matchEqConstUnsigned(ctx, lhs_idx) orelse return null;
            if (lhs_eq.x != x_ref.? or lhs_eq.ty.toIntern() != x_ty.toIntern()) return null;
            mask |= (@as(u64, 1) << @intCast(lhs_eq.c));
            if (lhs_eq.c > max_c) max_c = lhs_eq.c;
            count += 1;
            break;
        } else {
            // `m.prefix` has no non-dbg insts; look in `cur_outer`.
            if (findLastNonDbg(tags, cur_outer)) |outer_pos| {
                if (cur_outer[outer_pos] == lhs_idx and matchShortCircuitBlock(ctx, lhs_idx) != null) {
                    cur_outer = cur_outer[0..outer_pos];
                    cur_blk = lhs_idx;
                    continue;
                }
            }
            // Otherwise, `lhs_idx` is the base `cmp_eq(x, c0)` (defined earlier in `cur_outer`).
            const lhs_eq = matchEqConstUnsigned(ctx, lhs_idx) orelse return null;
            if (lhs_eq.x != x_ref.? or lhs_eq.ty.toIntern() != x_ty.toIntern()) return null;
            mask |= (@as(u64, 1) << @intCast(lhs_eq.c));
            if (lhs_eq.c > max_c) max_c = lhs_eq.c;
            count += 1;
            break;
        }
    }

    if (count < 3 or count > 8) return null;
    if (max_c >= bitMask(x_bits)) return null;

    return .{
        .x = x_ref.?,
        .ty = x_ty,
        .bits = x_bits,
        .mask = mask,
        .max_c = max_c,
        .new_outer_prefix = cur_outer,
    };
}

fn emitConstSetCheck(
    ctx: *ShortCircuitCtx,
    cs: ConstSetMatch,
    true_blk: Air.Inst.Index,
    false_blk: Air.Inst.Index,
    out_body: *std.ArrayListUnmanaged(Air.Inst.Index),
) Allocator.Error!void {
    const max_ref = try ctx.pt.intRef(cs.ty, cs.max_c);
    const in_range = try appendInst(ctx, .{
        .tag = .cmp_lte,
        .data = .{ .bin_op = .{ .lhs = cs.x, .rhs = max_ref } },
    });
    try out_body.append(ctx.gpa, in_range);

    const u6_ty = try ctx.pt.intType(.unsigned, 6);
    const u64_ty = Type.u64;
    const sh = try appendInst(ctx, .{
        .tag = .trunc,
        .data = .{ .ty_op = .{ .ty = u6_ty, .operand = cs.x } },
    });
    const one_u64 = try ctx.pt.intRef(u64_ty, 1);
    const bit = try appendInst(ctx, .{
        .tag = .shl,
        .data = .{ .bin_op = .{ .lhs = one_u64, .rhs = sh.toRef() } },
    });
    const mask_u64 = try ctx.pt.intRef(u64_ty, cs.mask);
    const masked = try appendInst(ctx, .{
        .tag = .bit_and,
        .data = .{ .bin_op = .{ .lhs = bit.toRef(), .rhs = mask_u64 } },
    });
    const zero_u64 = try ctx.pt.intRef(u64_ty, 0);
    const nz = try appendInst(ctx, .{
        .tag = .cmp_neq,
        .data = .{ .bin_op = .{ .lhs = masked.toRef(), .rhs = zero_u64 } },
    });
    const br_t = try appendBrVoidInst(ctx, true_blk);
    const br_f1 = try appendBrVoidInst(ctx, false_blk);
    const inner_cb = try appendCondBrInst(ctx, nz.toRef(), &.{br_t}, &.{br_f1});

    const br_f2 = try appendBrVoidInst(ctx, false_blk);
    const outer_cb = try appendCondBrInst(
        ctx,
        in_range.toRef(),
        &.{ sh, bit, masked, nz, inner_cb },
        &.{br_f2},
    );
    try out_body.append(ctx.gpa, outer_cb);
}

fn buildShortCircuitBody(
    ctx: *ShortCircuitCtx,
    blk_idx: Air.Inst.Index,
    true_blk: Air.Inst.Index,
    false_blk: Air.Inst.Index,
    outer_prefix: *[]const Air.Inst.Index,
    out_body: *std.ArrayListUnmanaged(Air.Inst.Index),
) Allocator.Error!void {
    const m = matchShortCircuitBlock(ctx, blk_idx) orelse unreachable;

    // Copy slices out of `air.extra` before any appends reallocate `air.extra`.
    const prefix_copy = try ctx.gpa.dupe(Air.Inst.Index, m.prefix);
    defer ctx.gpa.free(prefix_copy);
    const rhs_prefix_copy = try ctx.gpa.dupe(Air.Inst.Index, m.rhs_prefix);
    defer ctx.gpa.free(rhs_prefix_copy);

    if (m.kind == .branch_select) {
        const prefix2_copy = try ctx.gpa.dupe(Air.Inst.Index, m.prefix2);
        defer ctx.gpa.free(prefix2_copy);
        const then_prefix_copy = try ctx.gpa.dupe(Air.Inst.Index, m.then_prefix);
        defer ctx.gpa.free(then_prefix_copy);

        try rewritePrefixInsts(ctx, prefix_copy, out_body);
        try rewritePrefixInsts(ctx, prefix2_copy, out_body);

        var then_branch: std.ArrayListUnmanaged(Air.Inst.Index) = .empty;
        defer then_branch.deinit(ctx.gpa);
        try emitRhsBranch(ctx, then_prefix_copy, m.then_val, true_blk, false_blk, &then_branch);

        var else_branch: std.ArrayListUnmanaged(Air.Inst.Index) = .empty;
        defer else_branch.deinit(ctx.gpa);
        try emitRhsBranch(ctx, rhs_prefix_copy, m.rhs_val, true_blk, false_blk, &else_branch);

        const cb = try appendCondBrInst(ctx, m.lhs_cond, then_branch.items, else_branch.items);
        try out_body.append(ctx.gpa, cb);
        return;
    }

    // Fold 1: Single range check `x >= lo and x <= hi` -> `(x -% lo) <= (hi - lo)`.
    if (tryMatchRangeFromMatch(ctx, m)) |rc| {
        try rewritePrefixInsts(ctx, prefix_copy, out_body);
        try emitRangeCheck(ctx, rc, true_blk, false_blk, out_body);
        return;
    }

    // Fold 3: Small constant-set `or` chain `x == c1 or x == c2 or x == c3 ...` (3..8 consts in 0..63)
    // -> `x <= max_c and ((@as(u64, 1) << @truncate(x)) & MASK) != 0`.
    if (m.kind == .logical_or) {
        if (tryMatchConstSetOr(ctx, blk_idx, outer_prefix.*)) |cs| {
            outer_prefix.* = cs.new_outer_prefix;
            try emitConstSetCheck(ctx, cs, true_blk, false_blk, out_body);
            return;
        }
    }

    // Check if `lhs_cond` is itself a single-use short-circuit `block(bool)`,
    // either as the last non-debug instruction of `prefix_copy`, OR (when `prefix_copy`
    // has no non-debug instructions) as the last non-debug instruction of `outer_prefix`!
    // Zig Sema lowers `(A or B) or C` by placing `%b2 = (A or B)` in the enclosing body
    // immediately before `%b3 = (%b2 or C)`, leaving `%b3`'s own prefix empty.
    ctx.air.instructions = ctx.air_instructions.slice();
    const tags = ctx.air.instructions.items(.tag);
    var nested_lhs_idx: ?Air.Inst.Index = null;
    var prefix_slice: []const Air.Inst.Index = prefix_copy;
    var lhs_from_outer = false;

    if (findLastNonDbg(tags, prefix_copy)) |lhs_pos| {
        if (m.lhs_cond.toIndexAllowNone()) |lhs_idx| {
            if (prefix_copy[lhs_pos] == lhs_idx and
                matchShortCircuitBlock(ctx, lhs_idx) != null)
            {
                nested_lhs_idx = lhs_idx;
                prefix_slice = prefix_copy[0..lhs_pos];
            }
        }
    } else if (findLastNonDbg(tags, outer_prefix.*)) |outer_pos| {
        if (m.lhs_cond.toIndexAllowNone()) |lhs_idx| {
            if (outer_prefix.*[outer_pos] == lhs_idx and
                matchShortCircuitBlock(ctx, lhs_idx) != null)
            {
                nested_lhs_idx = lhs_idx;
                outer_prefix.* = outer_prefix.*[0..outer_pos];
                lhs_from_outer = true;
            }
        }
    }

    if (nested_lhs_idx) |lhs_idx| {
        // Fold 2: Dual-range case-mask `(x >= 'a' and x <= 'z') or (x >= 'A' and x <= 'Z')`
        // -> `((x & ~diff) -% lo_base) <= span` when `diff = lo1 ^ lo2` is a single bit
        // disjoint from `[lo_base, lo_base + span]`.
        if (m.kind == .logical_or) {
            if (findLastNonDbg(tags, rhs_prefix_copy)) |rhs_pos| {
                if (m.rhs_val.toIndexAllowNone()) |rhs_idx| {
                    if (rhs_prefix_copy[rhs_pos] == rhs_idx) {
                        if (matchShortCircuitBlock(ctx, lhs_idx)) |lhs_m| {
                            if (matchShortCircuitBlock(ctx, rhs_idx)) |rhs_m| {
                                if (tryMatchRangeFromMatch(ctx, lhs_m)) |rc1| {
                                    if (tryMatchRangeFromMatch(ctx, rhs_m)) |rc2| {
                                        const lhs_ok = prefixOnlyDbgOrInst(tags, lhs_m.prefix, lhs_m.lhs_cond.toIndexAllowNone());
                                        const rhs_ok = prefixOnlyDbgOrInst(tags, rhs_m.prefix, rhs_m.lhs_cond.toIndexAllowNone()) and
                                            prefixOnlyDbgOrInst(tags, rhs_prefix_copy[0..rhs_pos], rhs_m.lhs_cond.toIndexAllowNone());
                                        if (lhs_ok and rhs_ok and
                                            !rc1.signed and !rc2.signed and
                                            rc1.x == rc2.x and rc1.ty.toIntern() == rc2.ty.toIntern() and
                                            rc1.span == rc2.span)
                                        {
                                            const diff = rc1.u_lo ^ rc2.u_lo;
                                            const mask = bitMask(rc1.bits);
                                            const lo_base = rc1.u_lo & ~diff;
                                            if (diff != 0 and (diff & (diff - 1)) == 0 and
                                                lo_base <= mask - rc1.span and
                                                ((lo_base + rc1.span) ^ lo_base) < diff)
                                            {
                                                if (!lhs_from_outer) {
                                                    try rewritePrefixInsts(ctx, prefix_slice, out_body);
                                                }
                                                const clear_mask = (~diff) & mask;
                                                const mask_ref = try ctx.pt.intRef(rc1.ty, clear_mask);
                                                const masked = try appendInst(ctx, .{
                                                    .tag = .bit_and,
                                                    .data = .{ .bin_op = .{ .lhs = rc1.x, .rhs = mask_ref } },
                                                });
                                                try out_body.append(ctx.gpa, masked);
                                                try emitRangeCheck(ctx, .{
                                                    .x = masked.toRef(),
                                                    .ty = rc1.ty,
                                                    .bits = rc1.bits,
                                                    .signed = false,
                                                    .u_lo = lo_base,
                                                    .span = rc1.span,
                                                }, true_blk, false_blk, out_body);
                                                return;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        // `next_blk` lands right before RHS evaluation:
        // - For `and`: LHS true -> `next_blk`, LHS false -> `false_blk` directly!
        // - For `or`:  LHS true -> `true_blk` directly, LHS false -> `next_blk`!
        const next_blk = try appendVoidBlockPlaceholder(ctx);
        var lhs_body: std.ArrayListUnmanaged(Air.Inst.Index) = .empty;
        defer lhs_body.deinit(ctx.gpa);
        var inner_outer: []const Air.Inst.Index = if (lhs_from_outer) outer_prefix.* else prefix_slice;
        switch (m.kind) {
            .logical_and => try buildShortCircuitBody(ctx, lhs_idx, next_blk, false_blk, &inner_outer, &lhs_body),
            .logical_or => try buildShortCircuitBody(ctx, lhs_idx, true_blk, next_blk, &inner_outer, &lhs_body),
            .branch_select => unreachable,
        }
        if (lhs_from_outer) {
            outer_prefix.* = inner_outer;
        } else {
            try rewritePrefixInsts(ctx, inner_outer, out_body);
        }
        const lhs_payload = try appendBlockExtra(ctx, lhs_body.items);
        ctx.air_instructions.items(.data)[@backingInt(next_blk)].ty_pl.payload = lhs_payload;
        ctx.air.instructions = ctx.air_instructions.slice();

        try out_body.append(ctx.gpa, next_blk);
        try emitRhsBranch(ctx, rhs_prefix_copy, m.rhs_val, true_blk, false_blk, out_body);
        return;
    }

    try rewritePrefixInsts(ctx, prefix_copy, out_body);

    var rhs_body: std.ArrayListUnmanaged(Air.Inst.Index) = .empty;
    defer rhs_body.deinit(ctx.gpa);
    try emitRhsBranch(ctx, rhs_prefix_copy, m.rhs_val, true_blk, false_blk, &rhs_body);

    switch (m.kind) {
        .logical_and => {
            const br_f = try appendBrVoidInst(ctx, false_blk);
            const cb = try appendCondBrInst(ctx, m.lhs_cond, rhs_body.items, &.{br_f});
            try out_body.append(ctx.gpa, cb);
        },
        .logical_or => {
            const br_t = try appendBrVoidInst(ctx, true_blk);
            const cb = try appendCondBrInst(ctx, m.lhs_cond, &.{br_t}, rhs_body.items);
            try out_body.append(ctx.gpa, cb);
        },
        .branch_select => unreachable,
    }
}

fn rewritePrefixInsts(
    ctx: *ShortCircuitCtx,
    insts: []const Air.Inst.Index,
    out_body: *std.ArrayListUnmanaged(Air.Inst.Index),
) Allocator.Error!void {
    for (insts) |inst| {
        try rewriteChildBodies(ctx, inst);
        try out_body.append(ctx.gpa, inst);
    }
}

fn rewriteBody(
    ctx: *ShortCircuitCtx,
    body_copy: []const Air.Inst.Index,
    out_body: *std.ArrayListUnmanaged(Air.Inst.Index),
) Allocator.Error!void {
    ctx.air.instructions = ctx.air_instructions.slice();
    const tags = ctx.air.instructions.items(.tag);

    if (body_copy.len >= 2) {
        const last = body_copy[body_copy.len - 1];
        if (tags[@backingInt(last)] == .cond_br) {
            const cb = ctx.air.unwrapCondBr(last);
            const datas = ctx.air.instructions.items(.data);
            var cond_idx_opt = cb.condition.toIndexAllowNone();
            var prefix_end = body_copy.len - 1;
            var negated = false;

            // Unwrap single-use `not(%blk)` feeding `cond_br` (e.g. `if (!lessThan(a, b))`).
            if (cond_idx_opt) |ci| {
                if (tags[@backingInt(ci)] == .not and isSingleUseOrig(ctx, ci)) {
                    if (findLastNonDbg(tags, body_copy[0..prefix_end])) |not_pos| {
                        if (body_copy[not_pos] == ci) {
                            cond_idx_opt = datas[@backingInt(ci)].ty_op.operand.toIndexAllowNone();
                            prefix_end = not_pos;
                            negated = true;
                        }
                    }
                }
            }

            if (cond_idx_opt) |blk_idx| {
                if (findLastNonDbg(tags, body_copy[0..prefix_end])) |blk_pos| {
                    if (body_copy[blk_pos] == blk_idx and
                        matchShortCircuitBlock(ctx, blk_idx) != null)
                    {
                        // Snapshot `then_body` and `else_body` before mutating `air.extra`.
                        const then_copy = try ctx.gpa.dupe(Air.Inst.Index, cb.then_body);
                        defer ctx.gpa.free(then_copy);
                        const else_copy = try ctx.gpa.dupe(Air.Inst.Index, cb.else_body);
                        defer ctx.gpa.free(else_copy);

                        // Build:
                        //   ...remaining outer_prefix...
                        //   %else_blk = block(void) {
                        //       %then_blk = block(void) { <short-circuit jumps to %then_blk / %else_blk> }
                        //       ...new_then...
                        //   }
                        //   ...new_else...
                        var outer_prefix: []const Air.Inst.Index = body_copy[0..blk_pos];
                        const else_blk = try appendVoidBlockPlaceholder(ctx);
                        const then_blk = try appendVoidBlockPlaceholder(ctx);

                        var cond_body: std.ArrayListUnmanaged(Air.Inst.Index) = .empty;
                        defer cond_body.deinit(ctx.gpa);
                        if (negated) {
                            try buildShortCircuitBody(ctx, blk_idx, else_blk, then_blk, &outer_prefix, &cond_body);
                        } else {
                            try buildShortCircuitBody(ctx, blk_idx, then_blk, else_blk, &outer_prefix, &cond_body);
                        }

                        // Emit all remaining instructions before the consumed short-circuit chain.
                        try rewritePrefixInsts(ctx, outer_prefix, out_body);

                        // Recursively rewrite `then_copy` and `else_copy`.
                        var new_then: std.ArrayListUnmanaged(Air.Inst.Index) = .empty;
                        defer new_then.deinit(ctx.gpa);
                        try rewriteBody(ctx, then_copy, &new_then);

                        var new_else: std.ArrayListUnmanaged(Air.Inst.Index) = .empty;
                        defer new_else.deinit(ctx.gpa);
                        try rewriteBody(ctx, else_copy, &new_else);

                        const then_payload = try appendBlockExtra(ctx, cond_body.items);
                        ctx.air_instructions.items(.data)[@backingInt(then_blk)].ty_pl.payload = then_payload;

                        var else_blk_body: std.ArrayListUnmanaged(Air.Inst.Index) = .empty;
                        defer else_blk_body.deinit(ctx.gpa);
                        try else_blk_body.ensureTotalCapacity(ctx.gpa, 1 + new_then.items.len);
                        else_blk_body.appendAssumeCapacity(then_blk);
                        else_blk_body.appendSliceAssumeCapacity(new_then.items);

                        const else_payload = try appendBlockExtra(ctx, else_blk_body.items);
                        ctx.air_instructions.items(.data)[@backingInt(else_blk)].ty_pl.payload = else_payload;
                        ctx.air.instructions = ctx.air_instructions.slice();

                        try out_body.ensureUnusedCapacity(ctx.gpa, 1 + new_else.items.len);
                        out_body.appendAssumeCapacity(else_blk);
                        out_body.appendSliceAssumeCapacity(new_else.items);
                        ctx.changed = true;
                        return;
                    }
                }
            }
        }
    }

    for (body_copy) |inst| {
        try rewriteChildBodies(ctx, inst);
        try out_body.append(ctx.gpa, inst);
    }
}

fn rewriteChildBodies(ctx: *ShortCircuitCtx, inst: Air.Inst.Index) Allocator.Error!void {
    ctx.air.instructions = ctx.air_instructions.slice();
    const tag = ctx.air.instructions.items(.tag)[@backingInt(inst)];
    switch (tag) {
        .block, .loop => {
            const orig_copy = try ctx.gpa.dupe(Air.Inst.Index, ctx.air.unwrapBlock(inst).body);
            defer ctx.gpa.free(orig_copy);
            const prev_changed = ctx.changed;
            ctx.changed = false;
            var new_body: std.ArrayListUnmanaged(Air.Inst.Index) = .empty;
            defer new_body.deinit(ctx.gpa);
            try rewriteBody(ctx, orig_copy, &new_body);
            if (ctx.changed) {
                const new_payload = try appendBlockExtra(ctx, new_body.items);
                ctx.air_instructions.items(.data)[@backingInt(inst)].ty_pl.payload = new_payload;
                ctx.air.instructions = ctx.air_instructions.slice();
            }
            ctx.changed = ctx.changed or prev_changed;
        },
        .dbg_inline_block => {
            const unwrapped = ctx.air.unwrapDbgBlock(inst);
            const func = unwrapped.func;
            const orig_copy = try ctx.gpa.dupe(Air.Inst.Index, unwrapped.body);
            defer ctx.gpa.free(orig_copy);
            const prev_changed = ctx.changed;
            ctx.changed = false;
            var new_body: std.ArrayListUnmanaged(Air.Inst.Index) = .empty;
            defer new_body.deinit(ctx.gpa);
            try rewriteBody(ctx, orig_copy, &new_body);
            if (ctx.changed) {
                const start: u32 = @intCast(ctx.air.extra.items.len);
                try ctx.air.extra.ensureUnusedCapacity(ctx.gpa, 2 + new_body.items.len);
                ctx.air.extra.appendAssumeCapacity(@backingInt(func));
                ctx.air.extra.appendAssumeCapacity(@intCast(new_body.items.len));
                ctx.air.extra.appendSliceAssumeCapacity(@ptrCast(new_body.items));
                ctx.air_instructions.items(.data)[@backingInt(inst)].ty_pl.payload = start;
                ctx.air.instructions = ctx.air_instructions.slice();
            }
            ctx.changed = ctx.changed or prev_changed;
        },
        .@"try", .try_cold => {
            const orig_copy = try ctx.gpa.dupe(Air.Inst.Index, ctx.air.unwrapTry(inst).else_body);
            defer ctx.gpa.free(orig_copy);
            const prev_changed = ctx.changed;
            ctx.changed = false;
            var new_body: std.ArrayListUnmanaged(Air.Inst.Index) = .empty;
            defer new_body.deinit(ctx.gpa);
            try rewriteBody(ctx, orig_copy, &new_body);
            if (ctx.changed) {
                const new_payload = try appendBlockExtra(ctx, new_body.items);
                ctx.air_instructions.items(.data)[@backingInt(inst)].pl_op.payload = new_payload;
                ctx.air.instructions = ctx.air_instructions.slice();
            }
            ctx.changed = ctx.changed or prev_changed;
        },
        .try_ptr, .try_ptr_cold => {
            const unwrapped = ctx.air.unwrapTryPtr(inst);
            const ptr = unwrapped.error_union_ptr;
            const orig_copy = try ctx.gpa.dupe(Air.Inst.Index, unwrapped.else_body);
            defer ctx.gpa.free(orig_copy);
            const prev_changed = ctx.changed;
            ctx.changed = false;
            var new_body: std.ArrayListUnmanaged(Air.Inst.Index) = .empty;
            defer new_body.deinit(ctx.gpa);
            try rewriteBody(ctx, orig_copy, &new_body);
            if (ctx.changed) {
                const start: u32 = @intCast(ctx.air.extra.items.len);
                try ctx.air.extra.ensureUnusedCapacity(ctx.gpa, 2 + new_body.items.len);
                ctx.air.extra.appendAssumeCapacity(@backingInt(ptr));
                ctx.air.extra.appendAssumeCapacity(@intCast(new_body.items.len));
                ctx.air.extra.appendSliceAssumeCapacity(@ptrCast(new_body.items));
                ctx.air_instructions.items(.data)[@backingInt(inst)].ty_pl.payload = start;
                ctx.air.instructions = ctx.air_instructions.slice();
            }
            ctx.changed = ctx.changed or prev_changed;
        },
        .cond_br => {
            const old_payload = ctx.air_instructions.items(.data)[@backingInt(inst)].pl_op.payload;
            const header = ctx.air.extraData(Air.CondBr, old_payload);
            const hints = header.data.branch_hints;
            const orig_then: []const Air.Inst.Index = @ptrCast(ctx.air.extra.items[header.end..][0..header.data.then_body_len]);
            const orig_else: []const Air.Inst.Index = @ptrCast(ctx.air.extra.items[header.end + header.data.then_body_len ..][0..header.data.else_body_len]);

            const then_copy = try ctx.gpa.dupe(Air.Inst.Index, orig_then);
            defer ctx.gpa.free(then_copy);
            const else_copy = try ctx.gpa.dupe(Air.Inst.Index, orig_else);
            defer ctx.gpa.free(else_copy);

            const prev_changed = ctx.changed;
            ctx.changed = false;

            var new_then: std.ArrayListUnmanaged(Air.Inst.Index) = .empty;
            defer new_then.deinit(ctx.gpa);
            try rewriteBody(ctx, then_copy, &new_then);

            var new_else: std.ArrayListUnmanaged(Air.Inst.Index) = .empty;
            defer new_else.deinit(ctx.gpa);
            try rewriteBody(ctx, else_copy, &new_else);

            if (ctx.changed) {
                const start: u32 = @intCast(ctx.air.extra.items.len);
                try ctx.air.extra.ensureUnusedCapacity(ctx.gpa, 3 + new_then.items.len + new_else.items.len);
                ctx.air.extra.appendAssumeCapacity(@intCast(new_then.items.len));
                ctx.air.extra.appendAssumeCapacity(@intCast(new_else.items.len));
                ctx.air.extra.appendAssumeCapacity(@bitCast(hints));
                ctx.air.extra.appendSliceAssumeCapacity(@ptrCast(new_then.items));
                ctx.air.extra.appendSliceAssumeCapacity(@ptrCast(new_else.items));
                ctx.air_instructions.items(.data)[@backingInt(inst)].pl_op.payload = start;
                ctx.air.instructions = ctx.air_instructions.slice();
            }
            ctx.changed = ctx.changed or prev_changed;
        },
        .switch_br, .loop_switch_br => {
            const sw = ctx.air.unwrapSwitch(inst);
            const cases_len = sw.cases_len;
            const hint_bag_count = @divCeil(cases_len + 1, 10);

            const hints_copy = try ctx.gpa.dupe(u32, ctx.air.extra.items[sw.branch_hints_start..][0..hint_bag_count]);
            defer ctx.gpa.free(hints_copy);

            const SavedCase = struct {
                items: []Air.Inst.Ref,
                ranges: [][2]Air.Inst.Ref,
                body: []Air.Inst.Index,
            };
            const saved_cases = try ctx.gpa.alloc(SavedCase, cases_len);
            var saved_count: usize = 0;
            defer {
                for (saved_cases[0..saved_count]) |sc| {
                    ctx.gpa.free(sc.items);
                    ctx.gpa.free(sc.ranges);
                    ctx.gpa.free(sc.body);
                }
                ctx.gpa.free(saved_cases);
            }

            var it = sw.iterateCases();
            while (it.next()) |case| {
                const items_copy = try ctx.gpa.dupe(Air.Inst.Ref, case.items);
                errdefer ctx.gpa.free(items_copy);
                const ranges_copy = try ctx.gpa.dupe([2]Air.Inst.Ref, case.ranges);
                errdefer ctx.gpa.free(ranges_copy);
                const body_copy = try ctx.gpa.dupe(Air.Inst.Index, case.body);
                saved_cases[saved_count] = .{
                    .items = items_copy,
                    .ranges = ranges_copy,
                    .body = body_copy,
                };
                saved_count += 1;
            }
            const else_copy = try ctx.gpa.dupe(Air.Inst.Index, it.elseBody());
            defer ctx.gpa.free(else_copy);

            const prev_changed = ctx.changed;
            ctx.changed = false;

            const new_case_bodies = try ctx.gpa.alloc(std.ArrayListUnmanaged(Air.Inst.Index), cases_len);
            var built_count: usize = 0;
            defer {
                for (new_case_bodies[0..built_count]) |*b| b.deinit(ctx.gpa);
                ctx.gpa.free(new_case_bodies);
            }
            for (saved_cases) |sc| {
                var nb: std.ArrayListUnmanaged(Air.Inst.Index) = .empty;
                errdefer nb.deinit(ctx.gpa);
                try rewriteBody(ctx, sc.body, &nb);
                new_case_bodies[built_count] = nb;
                built_count += 1;
            }

            var new_else: std.ArrayListUnmanaged(Air.Inst.Index) = .empty;
            defer new_else.deinit(ctx.gpa);
            if (else_copy.len > 0) {
                try rewriteBody(ctx, else_copy, &new_else);
            }

            if (ctx.changed) {
                const start: u32 = @intCast(ctx.air.extra.items.len);
                try ctx.air.extra.append(ctx.gpa, cases_len);
                try ctx.air.extra.append(ctx.gpa, @intCast(new_else.items.len));
                try ctx.air.extra.appendSlice(ctx.gpa, hints_copy);
                for (saved_cases, new_case_bodies) |sc, nb| {
                    try ctx.air.extra.append(ctx.gpa, @intCast(sc.items.len));
                    try ctx.air.extra.append(ctx.gpa, @intCast(sc.ranges.len));
                    try ctx.air.extra.append(ctx.gpa, @intCast(nb.items.len));
                    try ctx.air.extra.appendSlice(ctx.gpa, @ptrCast(sc.items));
                    for (sc.ranges) |r| {
                        try ctx.air.extra.append(ctx.gpa, @backingInt(r[0]));
                        try ctx.air.extra.append(ctx.gpa, @backingInt(r[1]));
                    }
                    try ctx.air.extra.appendSlice(ctx.gpa, @ptrCast(nb.items));
                }
                try ctx.air.extra.appendSlice(ctx.gpa, @ptrCast(new_else.items));
                ctx.air_instructions.items(.data)[@backingInt(inst)].pl_op.payload = start;
                ctx.air.instructions = ctx.air_instructions.slice();
            }
            ctx.changed = ctx.changed or prev_changed;
        },
        else => {},
    }
}
