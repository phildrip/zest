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
};

const ShortCircuitMatch = struct {
    kind: LogicKind,
    prefix: []const Air.Inst.Index,
    lhs_cond: Air.Inst.Ref,
    rhs_prefix: []const Air.Inst.Index,
    rhs_val: Air.Inst.Ref,
};

pub fn lowerShortCircuitBranches(pt: Zcu.PerThread, air: *Air) Allocator.Error!void {
    const zcu = pt.zcu;
    const ip = &zcu.intern_pool;
    const gpa = zcu.gpa;

    const orig_inst_count = air.instructions.len;
    if (orig_inst_count < 2) return;

    // Fast pre-check: only allocate and walk if there is at least one `cond_br`
    // whose condition is a `.block` of type `bool`.
    const tags = air.instructions.items(.tag);
    const datas = air.instructions.items(.data);
    var has_candidate = false;
    for (tags, 0..) |tag, i| {
        if (tag == .cond_br) {
            const cond_ref = datas[i].pl_op.operand;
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
            if (cb.condition.toIndexAllowNone()) |blk_idx| {
                if (findLastNonDbg(tags, body_copy[0 .. body_copy.len - 1])) |blk_pos| {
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
                        try buildShortCircuitBody(ctx, blk_idx, then_blk, else_blk, &outer_prefix, &cond_body);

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
