//! Error-union and optional block threading for ZestOpt.
//!
//! Zig Sema and inlining frequently produce materialized `block(!T)` and `block(?T)`
//! results that are immediately consumed by `try`/`try_cold`, `cond_br(is_non_err/is_err)`,
//! or `cond_br(is_non_null/is_null)`. For multi-word payloads (such as `HashMap.GetOrPutResult`
//! or `Iterator.Entry`), materializing `!T` or `?T` at each inlined block boundary causes
//! repeated `vmovdqu` stack copies and `cmpw $0` STLF stalls.
//!
//! This pass threads those blocks in-place with zero code duplication:
//!
//! 1. `block(!T)` + `try` / `try_cold`:
//!    - All-OK (0 ERR `br`s, guarded by `canSafelyDropDeadBranches`):
//!      Rewrites `block(!T)` -> `block(T)` and removes `try`.
//!    - Both OK and ERR `br`s (including runtime `!T` passthroughs):
//!      ```
//!      %ok_blk = block(T) {
//!          %err_blk = block(E) {
//!              // original %b body with OK -> br(%ok_blk, v), ERR -> br(%err_blk, e)
//!          }
//!          // original `else_body` with `unwrap_errunion_err(%b)` -> `%err_blk`
//!      }
//!      ```
//!
//! 2. `block(!T)` + `cond_br(is_non_err(%b) / is_err(%b))` and
//!    `block(?T)` + `cond_br(is_non_null(%b) / is_null(%b))`:
//!    - Both A (OK / NON-NULL) and B (ERR / NULL) `br`s:
//!      ```
//!      %blk_B = block(ty_B) {
//!          %blk_A = block(ty_A) {
//!              // original %b body with A -> br(%blk_A, v), B -> br(%blk_B, e_or_void)
//!          }
//!          // `body_A` with `unwrap_A(%b)` -> `%blk_A`
//!      }
//!      // `body_B` with `unwrap_B(%b)` -> `%blk_B`
//!      ```
//!    - Single-sided (only A or only B, guarded by `canSafelyDropDeadBranches`):
//!      Drops the unreachable arm and emits a single `block(ty_A)` or `block(ty_B)`.

const std = @import("std");
const Allocator = std.mem.Allocator;

const Air = @import("../Air.zig");
const InternPool = @import("../InternPool.zig");
const Type = @import("../Type.zig");
const Zcu = @import("../Zcu.zig");

const air_walk = @import("air_walk.zig");

const UnwrapRule = struct {
    blk: Air.Inst.Index,
    unwrap_tag: Air.Inst.Tag,
    expected_ty: InternPool.Index,
    replacement: Air.Inst.Ref,
};

const BrTargetMode = enum {
    error_union,
    optional,
};

const ActiveBrRewrite = struct {
    orig_blk: Air.Inst.Index,
    mode: BrTargetMode,
    ty_a: InternPool.Index,
    ty_b: InternPool.Index,
    blk_a: ?Air.Inst.Index,
    blk_b: ?Air.Inst.Index,
    try_is_cold: bool,
};

const BrClass = union(enum) {
    a: Air.Inst.Ref,
    a_from_payload_ptr: Air.Inst.Index,
    b: Air.Inst.Ref,
    passthrough: Air.Inst.Ref,
    unclassifiable,
};

const BrStats = struct {
    a_count: u32 = 0,
    b_count: u32 = 0,
    passthrough_count: u32 = 0,
    unclassifiable: bool = false,
};

const Ctx = struct {
    pt: Zcu.PerThread,
    gpa: Allocator,
    air: *Air,
    air_instructions: std.MultiArrayList(Air.Inst),
    orig_inst_count: usize,
    use_counts: []u32,
    subst: std.AutoHashMapUnmanaged(Air.Inst.Index, Air.Inst.Ref),
    unwrap_rules: std.ArrayListUnmanaged(UnwrapRule),
    br_rewrites: std.ArrayListUnmanaged(ActiveBrRewrite),
    changed: bool,
};

pub fn unwrapBlocks(pt: Zcu.PerThread, air: *Air) Allocator.Error!bool {
    var any_changed = false;
    var iter: u32 = 0;
    while (iter < 8) : (iter += 1) {
        const changed = try runOnce(pt, air);
        if (!changed) break;
        any_changed = true;
    }
    return any_changed;
}

fn runOnce(pt: Zcu.PerThread, air: *Air) Allocator.Error!bool {
    const zcu = pt.zcu;
    const gpa = zcu.gpa;

    const orig_inst_count = air.instructions.len;
    if (orig_inst_count < 2) return false;

    // Fast pre-check: walk reachable bodies from `main_block` (avoiding dead/uninitialized
    // instruction slots in `air.instructions`) to see if there is at least one `.block`
    // of error_union or optional type.
    if (!hasCandidateInBody(zcu, air, air.getMainBody())) return false;

    const use_counts = try gpa.alloc(u32, orig_inst_count);
    defer gpa.free(use_counts);
    @memset(use_counts, 0);

    countUsesBody(zcu, air, air.getMainBody(), use_counts);

    var ctx: Ctx = .{
        .pt = pt,
        .gpa = gpa,
        .air = air,
        .air_instructions = air.instructions.toMultiArrayList(),
        .orig_inst_count = orig_inst_count,
        .use_counts = use_counts,
        .subst = .empty,
        .unwrap_rules = .empty,
        .br_rewrites = .empty,
        .changed = false,
    };
    defer {
        ctx.subst.deinit(gpa);
        ctx.unwrap_rules.deinit(gpa);
        ctx.br_rewrites.deinit(gpa);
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
    return ctx.changed;
}

fn hasCandidateInBody(zcu: *const Zcu, air: *const Air, body: []const Air.Inst.Index) bool {
    const ip = &zcu.intern_pool;
    const tags = air.instructions.items(.tag);
    for (body) |inst| {
        switch (tags[@backingInt(inst)]) {
            .block => {
                const ty = air.typeOfIndex(inst, ip);
                const zt = ty.zigTypeTag(zcu);
                if (zt == .error_union or zt == .optional) return true;
                if (hasCandidateInBody(zcu, air, air.unwrapBlock(inst).body)) return true;
            },
            .loop => if (hasCandidateInBody(zcu, air, air.unwrapBlock(inst).body)) return true,
            .dbg_inline_block => if (hasCandidateInBody(zcu, air, air.unwrapDbgBlock(inst).body)) return true,
            .@"try", .try_cold => if (hasCandidateInBody(zcu, air, air.unwrapTry(inst).else_body)) return true,
            .try_ptr, .try_ptr_cold => if (hasCandidateInBody(zcu, air, air.unwrapTryPtr(inst).else_body)) return true,
            .cond_br => {
                const cb = air.unwrapCondBr(inst);
                if (hasCandidateInBody(zcu, air, cb.then_body)) return true;
                if (hasCandidateInBody(zcu, air, cb.else_body)) return true;
            },
            .switch_br, .loop_switch_br => {
                const sw = air.unwrapSwitch(inst);
                var it = sw.iterateCases();
                while (it.next()) |case| {
                    if (hasCandidateInBody(zcu, air, case.body)) return true;
                }
                const eb = it.elseBody();
                if (eb.len > 0 and hasCandidateInBody(zcu, air, eb)) return true;
            },
            else => {},
        }
    }
    return false;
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
                const eb = it.elseBody();
                if (eb.len > 0) countUsesBody(zcu, air, eb, use_counts);
            },
            else => {},
        }
    }
}

fn isDbgOnly(tag: Air.Inst.Tag) bool {
    return tag == .dbg_stmt or tag == .dbg_empty_stmt;
}

fn skipDbg(tags: []const Air.Inst.Tag, body: []const Air.Inst.Index, start: usize) ?usize {
    var i = start;
    while (i < body.len) : (i += 1) {
        if (!isDbgOnly(tags[@backingInt(body[i])])) return i;
    }
    return null;
}

fn resolveSubst(ctx: *const Ctx, ref: Air.Inst.Ref) Air.Inst.Ref {
    var cur = ref;
    var guard: u32 = 0;
    while (guard < 16) : (guard += 1) {
        const idx = cur.toIndexAllowNone() orelse return cur;
        const next = ctx.subst.get(idx) orelse return cur;
        cur = next;
    }
    return cur;
}

fn applySubstToInst(ctx: *Ctx, inst: Air.Inst.Index) void {
    if (ctx.subst.count() == 0) return;
    ctx.air.instructions = ctx.air_instructions.slice();
    air_walk.forEachOperandAir(ctx.pt.zcu, ctx.air, inst, ctx, struct {
        fn cb(c: *Ctx, ref_ptr: *Air.Inst.Ref) void {
            ref_ptr.* = resolveSubst(c, ref_ptr.*);
        }
    }.cb);
}

fn countMatchingUnwraps(
    ctx: *const Ctx,
    body: []const Air.Inst.Index,
    blk_idx: Air.Inst.Index,
    unwrap_tag: Air.Inst.Tag,
    expected_ty: InternPool.Index,
) u32 {
    const tags = ctx.air.instructions.items(.tag);
    const datas = ctx.air.instructions.items(.data);
    var count: u32 = 0;
    for (body) |inst| {
        const raw = @backingInt(inst);
        const tag = tags[raw];
        if (tag == unwrap_tag) {
            const ty_op = datas[raw].ty_op;
            if (ty_op.ty.toIntern() == expected_ty) {
                if (resolveSubst(ctx, ty_op.operand).toIndexAllowNone()) |op_idx| {
                    if (op_idx == blk_idx) count += 1;
                }
            }
        }
        switch (tag) {
            .block, .loop => count += countMatchingUnwraps(ctx, ctx.air.unwrapBlock(inst).body, blk_idx, unwrap_tag, expected_ty),
            .dbg_inline_block => count += countMatchingUnwraps(ctx, ctx.air.unwrapDbgBlock(inst).body, blk_idx, unwrap_tag, expected_ty),
            .@"try", .try_cold => count += countMatchingUnwraps(ctx, ctx.air.unwrapTry(inst).else_body, blk_idx, unwrap_tag, expected_ty),
            .try_ptr, .try_ptr_cold => count += countMatchingUnwraps(ctx, ctx.air.unwrapTryPtr(inst).else_body, blk_idx, unwrap_tag, expected_ty),
            .cond_br => {
                const cb = ctx.air.unwrapCondBr(inst);
                count += countMatchingUnwraps(ctx, cb.then_body, blk_idx, unwrap_tag, expected_ty);
                count += countMatchingUnwraps(ctx, cb.else_body, blk_idx, unwrap_tag, expected_ty);
            },
            .switch_br, .loop_switch_br => {
                const sw = ctx.air.unwrapSwitch(inst);
                var it = sw.iterateCases();
                while (it.next()) |case| {
                    count += countMatchingUnwraps(ctx, case.body, blk_idx, unwrap_tag, expected_ty);
                }
                const eb = it.elseBody();
                if (eb.len > 0) count += countMatchingUnwraps(ctx, eb, blk_idx, unwrap_tag, expected_ty);
            },
            else => {},
        }
    }
    return count;
}

fn isDerivedFromSetPtr(
    ctx: *const Ctx,
    ref_in: Air.Inst.Ref,
    set_tag: Air.Inst.Tag,
    alloc_ref: Air.Inst.Ref,
) bool {
    const tags = ctx.air.instructions.items(.tag);
    const datas = ctx.air.instructions.items(.data);
    var cur = resolveSubst(ctx, ref_in);
    var steps: u32 = 0;
    while (steps < 12) : (steps += 1) {
        const idx = cur.toIndexAllowNone() orelse return false;
        const bi = @backingInt(idx);
        const tag = tags[bi];
        if (tag == set_tag) {
            return resolveSubst(ctx, datas[bi].ty_op.operand) == alloc_ref;
        }
        switch (tag) {
            .struct_field_ptr_index_0,
            .struct_field_ptr_index_1,
            .struct_field_ptr_index_2,
            .struct_field_ptr_index_3,
            .ptr_slice_ptr_ptr,
            .ptr_slice_len_ptr,
            .optional_payload_ptr,
            .unwrap_errunion_payload_ptr,
            => cur = resolveSubst(ctx, datas[bi].ty_op.operand),
            .struct_field_ptr => {
                const sf = ctx.air.extraData(Air.StructField, datas[bi].ty_pl.payload).data;
                cur = resolveSubst(ctx, sf.struct_operand);
            },
            else => return false,
        }
    }
    return false;
}

fn findInitPayloadPtr(
    ctx: *const Ctx,
    prefix: []const Air.Inst.Index,
    load_idx: Air.Inst.Index,
    mode: BrTargetMode,
    ty_a: InternPool.Index,
) ?Air.Inst.Index {
    const zcu = ctx.pt.zcu;
    const ip = &zcu.intern_pool;
    const tags = ctx.air.instructions.items(.tag);
    const datas = ctx.air.instructions.items(.data);

    if (tags[@backingInt(load_idx)] != .load) return null;
    const alloc_ref = resolveSubst(ctx, datas[@backingInt(load_idx)].ty_op.operand);
    const alloc_idx = alloc_ref.toIndexAllowNone() orelse return null;
    if (tags[@backingInt(alloc_idx)] != .alloc) return null;

    const set_tag: Air.Inst.Tag = switch (mode) {
        .optional => .optional_payload_ptr_set,
        .error_union => .errunion_payload_ptr_set,
    };

    var seen_load = false;
    var j: usize = prefix.len;
    while (j > 0) {
        j -= 1;
        const cur = prefix[j];
        if (cur == load_idx) {
            seen_load = true;
            continue;
        }
        if (!seen_load) continue;
        const bi = @backingInt(cur);
        const tag = tags[bi];
        if (tag == set_tag) {
            if (resolveSubst(ctx, datas[bi].ty_op.operand) == alloc_ref) {
                const ptr_ty = ctx.air.typeOfIndex(cur, ip);
                if (ptr_ty.zigTypeTag(zcu) == .pointer and
                    ptr_ty.childType(zcu).toIntern() == ty_a)
                {
                    return cur;
                }
            }
            return null;
        }
        switch (tag) {
            .dbg_stmt,
            .dbg_empty_stmt,
            .dbg_var_val,
            .dbg_var_ptr,
            .dbg_arg_inline,
            .alloc,
            .load,
            .struct_field_ptr,
            .struct_field_ptr_index_0,
            .struct_field_ptr_index_1,
            .struct_field_ptr_index_2,
            .struct_field_ptr_index_3,
            .ptr_slice_ptr_ptr,
            .ptr_slice_len_ptr,
            .bit_cast,
            .bit_cast_safe,
            .int_cast,
            .int_cast_safe,
            .trunc,
            .add,
            .add_wrap,
            .sub,
            .sub_wrap,
            .mul,
            .mul_wrap,
            .xor,
            .bit_and,
            .bit_or,
            .shl,
            .shr,
            .aggregate_init,
            .union_init,
            .slice,
            .slice_ptr,
            .slice_len,
            => {},
            .set_union_tag => {
                if (!isDerivedFromSetPtr(ctx, datas[bi].bin_op.lhs, set_tag, alloc_ref)) return null;
            },
            .store, .store_safe => {
                if (!isDerivedFromSetPtr(ctx, datas[bi].bin_op.lhs, set_tag, alloc_ref)) return null;
            },
            else => return null,
        }
    }
    return null;
}

fn classifyBrOperand(
    ctx: *Ctx,
    val_in: Air.Inst.Ref,
    prefix: []const Air.Inst.Index,
    mode: BrTargetMode,
    ty_a: InternPool.Index,
    ty_b: InternPool.Index,
) Allocator.Error!BrClass {
    const zcu = ctx.pt.zcu;
    const ip = &zcu.intern_pool;
    const val = resolveSubst(ctx, val_in);

    if (val.toInterned()) |val_ip| {
        if (val_ip == .undef or val_ip == .unreachable_value or ip.isUndef(val_ip)) {
            return .unclassifiable;
        }
        switch (mode) {
            .error_union => {
                switch (ip.indexToKey(val_ip)) {
                    .error_union => |eu| switch (eu.val) {
                        .payload => |p_ip| {
                            const p_ref = Air.internedToRef(p_ip);
                            if (ctx.air.typeOf(p_ref, ip).toIntern() == ty_a) {
                                return .{ .a = if (ty_a == .void_type) .void_value else p_ref };
                            }
                            return .unclassifiable;
                        },
                        .err_name => |name| {
                            const err_ip = try ctx.pt.intern(.{ .err = .{ .ty = ty_b, .name = name } });
                            return .{ .b = Air.internedToRef(err_ip) };
                        },
                    },
                    else => return .unclassifiable,
                }
            },
            .optional => {
                if (val_ip == .null_value) {
                    return .{ .b = .void_value };
                }
                switch (ip.indexToKey(val_ip)) {
                    .opt => |o| {
                        if (o.val == .none) {
                            return .{ .b = .void_value };
                        }
                        const p_ref = Air.internedToRef(o.val);
                        if (ctx.air.typeOf(p_ref, ip).toIntern() == ty_a) {
                            return .{ .a = if (ty_a == .void_type) .void_value else p_ref };
                        }
                        return .unclassifiable;
                    },
                    else => return .unclassifiable,
                }
            },
        }
    }

    const val_idx = val.toIndexAllowNone() orelse return .unclassifiable;
    const tags = ctx.air.instructions.items(.tag);
    const datas = ctx.air.instructions.items(.data);
    const tag = tags[@backingInt(val_idx)];

    switch (mode) {
        .error_union => {
            if (tag == .wrap_errunion_payload) {
                const op = resolveSubst(ctx, datas[@backingInt(val_idx)].ty_op.operand);
                if (ctx.air.typeOf(op, ip).toIntern() == ty_a) {
                    return .{ .a = if (ty_a == .void_type) .void_value else op };
                }
            } else if (tag == .wrap_errunion_err) {
                const op = resolveSubst(ctx, datas[@backingInt(val_idx)].ty_op.operand);
                if (ctx.air.typeOf(op, ip).toIntern() == ty_b) {
                    return .{ .b = op };
                }
            } else if (tag == .load) {
                if (findInitPayloadPtr(ctx, prefix, val_idx, mode, ty_a)) |set_inst| {
                    return .{ .a_from_payload_ptr = set_inst };
                }
            }
            return .{ .passthrough = val };
        },
        .optional => {
            if (tag == .wrap_optional) {
                const op = resolveSubst(ctx, datas[@backingInt(val_idx)].ty_op.operand);
                if (ctx.air.typeOf(op, ip).toIntern() == ty_a) {
                    return .{ .a = if (ty_a == .void_type) .void_value else op };
                }
            } else if (tag == .ptr_cast) {
                const op = resolveSubst(ctx, datas[@backingInt(val_idx)].ty_op.operand);
                if (ctx.air.typeOf(op, ip).toIntern() == ty_a) {
                    const child_ty = Type.fromInterned(ty_a);
                    if (child_ty.zigTypeTag(zcu) == .pointer and !child_ty.isAllowzeroPtr(zcu)) {
                        return .{ .a = op };
                    }
                }
            } else if (tag == .load) {
                if (findInitPayloadPtr(ctx, prefix, val_idx, mode, ty_a)) |set_inst| {
                    return .{ .a_from_payload_ptr = set_inst };
                }
            }
            return .{ .passthrough = val };
        },
    }
}

fn analyzeBrsInBody(
    ctx: *Ctx,
    body: []const Air.Inst.Index,
    target_blk: Air.Inst.Index,
    mode: BrTargetMode,
    ty_a: InternPool.Index,
    ty_b: InternPool.Index,
    stats: *BrStats,
) Allocator.Error!void {
    const tags = ctx.air.instructions.items(.tag);
    const datas = ctx.air.instructions.items(.data);
    for (body, 0..) |inst, bi| {
        const raw = @backingInt(inst);
        switch (tags[raw]) {
            .br => {
                const br = datas[raw].br;
                if (br.block_inst == target_blk) {
                    switch (try classifyBrOperand(ctx, br.operand, body[0..bi], mode, ty_a, ty_b)) {
                        .a, .a_from_payload_ptr => stats.a_count += 1,
                        .b => stats.b_count += 1,
                        .passthrough => {
                            stats.passthrough_count += 1;
                            stats.a_count += 1;
                            stats.b_count += 1;
                        },
                        .unclassifiable => {
                            stats.unclassifiable = true;
                            return;
                        },
                    }
                }
            },
            .block, .loop => try analyzeBrsInBody(ctx, ctx.air.unwrapBlock(inst).body, target_blk, mode, ty_a, ty_b, stats),
            .dbg_inline_block => try analyzeBrsInBody(ctx, ctx.air.unwrapDbgBlock(inst).body, target_blk, mode, ty_a, ty_b, stats),
            .@"try", .try_cold => try analyzeBrsInBody(ctx, ctx.air.unwrapTry(inst).else_body, target_blk, mode, ty_a, ty_b, stats),
            .try_ptr, .try_ptr_cold => try analyzeBrsInBody(ctx, ctx.air.unwrapTryPtr(inst).else_body, target_blk, mode, ty_a, ty_b, stats),
            .cond_br => {
                const cb = ctx.air.unwrapCondBr(inst);
                try analyzeBrsInBody(ctx, cb.then_body, target_blk, mode, ty_a, ty_b, stats);
                if (stats.unclassifiable) return;
                try analyzeBrsInBody(ctx, cb.else_body, target_blk, mode, ty_a, ty_b, stats);
            },
            .switch_br, .loop_switch_br => {
                const sw = ctx.air.unwrapSwitch(inst);
                var it = sw.iterateCases();
                while (it.next()) |case| {
                    try analyzeBrsInBody(ctx, case.body, target_blk, mode, ty_a, ty_b, stats);
                    if (stats.unclassifiable) return;
                }
                const eb = it.elseBody();
                if (eb.len > 0) try analyzeBrsInBody(ctx, eb, target_blk, mode, ty_a, ty_b, stats);
            },
            else => {},
        }
        if (stats.unclassifiable) return;
    }
}

fn containsInst(slice: []const Air.Inst.Index, target: Air.Inst.Index) bool {
    for (slice) |item| {
        if (item == target) return true;
    }
    return false;
}

fn addUnique(gpa: Allocator, out: *std.ArrayListUnmanaged(Air.Inst.Index), item: Air.Inst.Index) Allocator.Error!void {
    if (!containsInst(out.items, item)) {
        try out.append(gpa, item);
    }
}

fn collectBranchTargets(
    air: *const Air,
    gpa: Allocator,
    body: []const Air.Inst.Index,
    out: *std.ArrayListUnmanaged(Air.Inst.Index),
) Allocator.Error!void {
    const tags = air.instructions.items(.tag);
    const datas = air.instructions.items(.data);
    for (body) |inst| {
        switch (tags[@backingInt(inst)]) {
            .br, .switch_dispatch => try addUnique(gpa, out, datas[@backingInt(inst)].br.block_inst),
            .repeat => try addUnique(gpa, out, datas[@backingInt(inst)].repeat.loop_inst),
            .block, .loop => try collectBranchTargets(air, gpa, air.unwrapBlock(inst).body, out),
            .dbg_inline_block => try collectBranchTargets(air, gpa, air.unwrapDbgBlock(inst).body, out),
            .cond_br => {
                const cb = air.unwrapCondBr(inst);
                try collectBranchTargets(air, gpa, cb.then_body, out);
                try collectBranchTargets(air, gpa, cb.else_body, out);
            },
            .switch_br, .loop_switch_br => {
                const sw = air.unwrapSwitch(inst);
                var it = sw.iterateCases();
                while (it.next()) |case| try collectBranchTargets(air, gpa, case.body, out);
                const eb = it.elseBody();
                if (eb.len > 0) try collectBranchTargets(air, gpa, eb, out);
            },
            .@"try", .try_cold => try collectBranchTargets(air, gpa, air.unwrapTry(inst).else_body, out),
            .try_ptr, .try_ptr_cold => try collectBranchTargets(air, gpa, air.unwrapTryPtr(inst).else_body, out),
            else => {},
        }
    }
}

fn deadBranchHasUncoveredOuterTarget(
    air: *const Air,
    gpa: Allocator,
    body: []const Air.Inst.Index,
    local_scopes: *std.ArrayListUnmanaged(Air.Inst.Index),
    taken_targets: []const Air.Inst.Index,
) Allocator.Error!bool {
    const tags = air.instructions.items(.tag);
    const datas = air.instructions.items(.data);
    for (body) |inst| {
        switch (tags[@backingInt(inst)]) {
            .br, .switch_dispatch => {
                const target = datas[@backingInt(inst)].br.block_inst;
                if (!containsInst(local_scopes.items, target) and !containsInst(taken_targets, target)) {
                    return true;
                }
            },
            .repeat => {
                const target = datas[@backingInt(inst)].repeat.loop_inst;
                if (!containsInst(local_scopes.items, target) and !containsInst(taken_targets, target)) {
                    return true;
                }
            },
            .block, .loop => {
                try local_scopes.append(gpa, inst);
                defer _ = local_scopes.pop();
                if (try deadBranchHasUncoveredOuterTarget(air, gpa, air.unwrapBlock(inst).body, local_scopes, taken_targets)) return true;
            },
            .dbg_inline_block => {
                try local_scopes.append(gpa, inst);
                defer _ = local_scopes.pop();
                if (try deadBranchHasUncoveredOuterTarget(air, gpa, air.unwrapDbgBlock(inst).body, local_scopes, taken_targets)) return true;
            },
            .cond_br => {
                const cb = air.unwrapCondBr(inst);
                if (try deadBranchHasUncoveredOuterTarget(air, gpa, cb.then_body, local_scopes, taken_targets)) return true;
                if (try deadBranchHasUncoveredOuterTarget(air, gpa, cb.else_body, local_scopes, taken_targets)) return true;
            },
            .switch_br => {
                const sw = air.unwrapSwitch(inst);
                var it = sw.iterateCases();
                while (it.next()) |case| {
                    if (try deadBranchHasUncoveredOuterTarget(air, gpa, case.body, local_scopes, taken_targets)) return true;
                }
                const eb = it.elseBody();
                if (eb.len > 0 and try deadBranchHasUncoveredOuterTarget(air, gpa, eb, local_scopes, taken_targets)) return true;
            },
            .loop_switch_br => {
                try local_scopes.append(gpa, inst);
                defer _ = local_scopes.pop();
                const sw = air.unwrapSwitch(inst);
                var it = sw.iterateCases();
                while (it.next()) |case| {
                    if (try deadBranchHasUncoveredOuterTarget(air, gpa, case.body, local_scopes, taken_targets)) return true;
                }
                const eb = it.elseBody();
                if (eb.len > 0 and try deadBranchHasUncoveredOuterTarget(air, gpa, eb, local_scopes, taken_targets)) return true;
            },
            .@"try", .try_cold => {
                if (try deadBranchHasUncoveredOuterTarget(air, gpa, air.unwrapTry(inst).else_body, local_scopes, taken_targets)) return true;
            },
            .try_ptr, .try_ptr_cold => {
                if (try deadBranchHasUncoveredOuterTarget(air, gpa, air.unwrapTryPtr(inst).else_body, local_scopes, taken_targets)) return true;
            },
            else => {},
        }
    }
    return false;
}

fn canSafelyDropDeadBranch(
    air: *const Air,
    gpa: Allocator,
    taken_body: []const Air.Inst.Index,
    dead_body: []const Air.Inst.Index,
) Allocator.Error!bool {
    var taken_targets: std.ArrayListUnmanaged(Air.Inst.Index) = .empty;
    defer taken_targets.deinit(gpa);
    try collectBranchTargets(air, gpa, taken_body, &taken_targets);

    var local_scopes: std.ArrayListUnmanaged(Air.Inst.Index) = .empty;
    defer local_scopes.deinit(gpa);

    return !(try deadBranchHasUncoveredOuterTarget(air, gpa, dead_body, &local_scopes, taken_targets.items));
}

fn appendBlockExtra(ctx: *Ctx, body: []const Air.Inst.Index) Allocator.Error!u32 {
    const start: u32 = @intCast(ctx.air.extra.items.len);
    try ctx.air.extra.ensureUnusedCapacity(ctx.gpa, 1 + body.len);
    ctx.air.extra.appendAssumeCapacity(@intCast(body.len));
    ctx.air.extra.appendSliceAssumeCapacity(@ptrCast(body));
    return start;
}

fn appendBlockPlaceholder(ctx: *Ctx, ty: Type) Allocator.Error!Air.Inst.Index {
    const idx: Air.Inst.Index = @fromBackingInt(@as(u32, @intCast(ctx.air_instructions.len)));
    try ctx.air_instructions.append(ctx.gpa, .{
        .tag = .block,
        .data = .{ .ty_pl = .{ .ty = ty, .payload = 0 } },
    });
    ctx.air.instructions = ctx.air_instructions.slice();
    return idx;
}

fn appendBrInst(ctx: *Ctx, target: Air.Inst.Index, operand: Air.Inst.Ref) Allocator.Error!Air.Inst.Index {
    const idx: Air.Inst.Index = @fromBackingInt(@as(u32, @intCast(ctx.air_instructions.len)));
    try ctx.air_instructions.append(ctx.gpa, .{
        .tag = .br,
        .data = .{ .br = .{ .block_inst = target, .operand = operand } },
    });
    ctx.air.instructions = ctx.air_instructions.slice();
    return idx;
}

fn appendTyOpInst(ctx: *Ctx, tag: Air.Inst.Tag, ty: InternPool.Index, operand: Air.Inst.Ref) Allocator.Error!Air.Inst.Index {
    const idx: Air.Inst.Index = @fromBackingInt(@as(u32, @intCast(ctx.air_instructions.len)));
    try ctx.air_instructions.append(ctx.gpa, .{
        .tag = tag,
        .data = .{ .ty_op = .{ .ty = Type.fromInterned(ty), .operand = operand } },
    });
    ctx.air.instructions = ctx.air_instructions.slice();
    return idx;
}

fn appendUnOpInst(ctx: *Ctx, tag: Air.Inst.Tag, operand: Air.Inst.Ref) Allocator.Error!Air.Inst.Index {
    const idx: Air.Inst.Index = @fromBackingInt(@as(u32, @intCast(ctx.air_instructions.len)));
    try ctx.air_instructions.append(ctx.gpa, .{
        .tag = tag,
        .data = .{ .un_op = operand },
    });
    ctx.air.instructions = ctx.air_instructions.slice();
    return idx;
}

fn appendTryInst(ctx: *Ctx, is_cold: bool, eu_ref: Air.Inst.Ref, else_body: []const Air.Inst.Index) Allocator.Error!Air.Inst.Index {
    const payload = try appendBlockExtra(ctx, else_body);
    const idx: Air.Inst.Index = @fromBackingInt(@as(u32, @intCast(ctx.air_instructions.len)));
    try ctx.air_instructions.append(ctx.gpa, .{
        .tag = if (is_cold) .try_cold else .@"try",
        .data = .{ .pl_op = .{ .operand = eu_ref, .payload = payload } },
    });
    ctx.air.instructions = ctx.air_instructions.slice();
    return idx;
}

fn appendCondBrInst(
    ctx: *Ctx,
    cond: Air.Inst.Ref,
    then_body: []const Air.Inst.Index,
    else_body: []const Air.Inst.Index,
) Allocator.Error!Air.Inst.Index {
    const start: u32 = @intCast(ctx.air.extra.items.len);
    const hints: Air.CondBr.BranchHints = .{};
    try ctx.air.extra.ensureUnusedCapacity(ctx.gpa, 3 + then_body.len + else_body.len);
    ctx.air.extra.appendAssumeCapacity(@intCast(then_body.len));
    ctx.air.extra.appendAssumeCapacity(@intCast(else_body.len));
    ctx.air.extra.appendAssumeCapacity(@bitCast(hints));
    ctx.air.extra.appendSliceAssumeCapacity(@ptrCast(then_body));
    ctx.air.extra.appendSliceAssumeCapacity(@ptrCast(else_body));

    const idx: Air.Inst.Index = @fromBackingInt(@as(u32, @intCast(ctx.air_instructions.len)));
    try ctx.air_instructions.append(ctx.gpa, .{
        .tag = .cond_br,
        .data = .{ .pl_op = .{ .operand = cond, .payload = start } },
    });
    ctx.air.instructions = ctx.air_instructions.slice();
    return idx;
}

fn findActiveBrRewrite(ctx: *const Ctx, target: Air.Inst.Index) ?ActiveBrRewrite {
    var i = ctx.br_rewrites.items.len;
    while (i > 0) {
        i -= 1;
        if (ctx.br_rewrites.items[i].orig_blk == target) return ctx.br_rewrites.items[i];
    }
    return null;
}

fn findMatchingUnwrapRule(ctx: *const Ctx, inst: Air.Inst.Index) ?Air.Inst.Ref {
    if (ctx.unwrap_rules.items.len == 0) return null;
    const raw = @backingInt(inst);
    const tag = ctx.air.instructions.items(.tag)[raw];
    if (tag != .unwrap_errunion_err and tag != .unwrap_errunion_payload and tag != .optional_payload) {
        return null;
    }
    const ty_op = ctx.air.instructions.items(.data)[raw].ty_op;
    const op_idx = resolveSubst(ctx, ty_op.operand).toIndexAllowNone() orelse return null;
    var i = ctx.unwrap_rules.items.len;
    while (i > 0) {
        i -= 1;
        const rule = ctx.unwrap_rules.items[i];
        if (rule.blk == op_idx and rule.unwrap_tag == tag and rule.expected_ty == ty_op.ty.toIntern()) {
            return rule.replacement;
        }
    }
    return null;
}

/// Attempts to match and rewrite Pattern 1A (`block(!T)` + `try`/`try_cold`),
/// Pattern 1B (`block(!T)` + `is_non_err/is_err` + `cond_br`), or
/// Pattern 2 (`block(?T)` + `is_non_null/is_null` + `cond_br`) starting at `body_copy[pos]`.
/// Returns the next index in `body_copy` to resume scanning, or `null` if no rewrite applied.
fn tryRewriteAt(
    ctx: *Ctx,
    body_copy: []const Air.Inst.Index,
    pos: usize,
    out_body: *std.ArrayListUnmanaged(Air.Inst.Index),
) Allocator.Error!?usize {
    ctx.air.instructions = ctx.air_instructions.slice();
    const zcu = ctx.pt.zcu;
    const ip = &zcu.intern_pool;

    const blk_idx = body_copy[pos];
    const blk_raw = @backingInt(blk_idx);
    if (blk_raw >= ctx.orig_inst_count) return null;
    const tags = ctx.air.instructions.items(.tag);
    if (tags[blk_raw] != .block) return null;

    const blk_ty = ctx.air.typeOfIndex(blk_idx, ip);
    const zt = blk_ty.zigTypeTag(zcu);
    if (zt != .error_union and zt != .optional) return null;

    const next_pos = skipDbg(tags, body_copy, pos + 1) orelse return null;
    const next_inst = body_copy[next_pos];
    const next_raw = @backingInt(next_inst);
    const next_tag = tags[next_raw];

    // ========================================================================
    // Pattern 1A: `block(!T)` + `try` / `try_cold`
    // ========================================================================
    if (zt == .error_union and (next_tag == .@"try" or next_tag == .try_cold)) {
        const tr = ctx.air.unwrapTry(next_inst);
        const tr_op = resolveSubst(ctx, tr.error_union).toIndexAllowNone() orelse return null;
        if (tr_op != blk_idx) return null;

        const payload_ty = blk_ty.errorUnionPayload(zcu).toIntern();
        const err_set_ty = blk_ty.errorUnionSet(zcu).toIntern();
        if (payload_ty == .noreturn_type) return null;
        if (switch (ip.indexToKey(err_set_ty)) {
            .error_set_type => |es| es.names.len == 0,
            else => false,
        }) return null;

        const err_unwraps = countMatchingUnwraps(ctx, tr.else_body, blk_idx, .unwrap_errunion_err, err_set_ty);
        if (ctx.use_counts[blk_raw] != 1 + err_unwraps) return null;

        const orig_blk_body = ctx.air.unwrapBlock(blk_idx).body;
        var stats: BrStats = .{};
        try analyzeBrsInBody(ctx, orig_blk_body, blk_idx, .error_union, payload_ty, err_set_ty, &stats);
        if (stats.unclassifiable or stats.a_count == 0) return null;

        // Snapshot slices before mutating `air.extra`.
        const blk_body_copy = try ctx.gpa.dupe(Air.Inst.Index, orig_blk_body);
        defer ctx.gpa.free(blk_body_copy);
        const else_copy = try ctx.gpa.dupe(Air.Inst.Index, tr.else_body);
        defer ctx.gpa.free(else_copy);

        // Case 1a: All OK (0 ERR brs).
        if (stats.b_count == 0) {
            if (ctx.br_rewrites.items.len > 0) return null;
            if (!(try canSafelyDropDeadBranch(ctx.air, ctx.gpa, body_copy[next_pos + 1 ..], else_copy))) {
                return null;
            }
            // Emit any dbg_stmts between blk and try.
            for (body_copy[pos + 1 .. next_pos]) |dbg_inst| {
                try out_body.append(ctx.gpa, dbg_inst);
            }

            const ok_blk = try appendBlockPlaceholder(ctx, Type.fromInterned(payload_ty));
            try ctx.br_rewrites.append(ctx.gpa, .{
                .orig_blk = blk_idx,
                .mode = .error_union,
                .ty_a = payload_ty,
                .ty_b = err_set_ty,
                .blk_a = ok_blk,
                .blk_b = null,
                .try_is_cold = (next_tag == .try_cold),
            });
            var new_ok_body: std.ArrayListUnmanaged(Air.Inst.Index) = .empty;
            defer new_ok_body.deinit(ctx.gpa);
            {
                defer _ = ctx.br_rewrites.pop();
                try rewriteBody(ctx, blk_body_copy, &new_ok_body);
            }
            const ok_payload = try appendBlockExtra(ctx, new_ok_body.items);
            ctx.air_instructions.items(.data)[@backingInt(ok_blk)].ty_pl.payload = ok_payload;
            ctx.air.instructions = ctx.air_instructions.slice();

            try out_body.append(ctx.gpa, ok_blk);
            const try_repl: Air.Inst.Ref = if (payload_ty == .void_type) .void_value else ok_blk.toRef();
            try ctx.subst.put(ctx.gpa, next_inst, try_repl);
            ctx.changed = true;
            return next_pos + 1;
        }

        // Case 1b: Both OK and ERR brs.
        for (body_copy[pos + 1 .. next_pos]) |dbg_inst| {
            try out_body.append(ctx.gpa, dbg_inst);
        }

        const ok_blk = try appendBlockPlaceholder(ctx, Type.fromInterned(payload_ty));
        const err_blk = try appendBlockPlaceholder(ctx, Type.fromInterned(err_set_ty));

        try ctx.br_rewrites.append(ctx.gpa, .{
            .orig_blk = blk_idx,
            .mode = .error_union,
            .ty_a = payload_ty,
            .ty_b = err_set_ty,
            .blk_a = ok_blk,
            .blk_b = err_blk,
            .try_is_cold = (next_tag == .try_cold),
        });
        var new_err_body: std.ArrayListUnmanaged(Air.Inst.Index) = .empty;
        defer new_err_body.deinit(ctx.gpa);
        {
            defer _ = ctx.br_rewrites.pop();
            try rewriteBody(ctx, blk_body_copy, &new_err_body);
        }
        const err_payload = try appendBlockExtra(ctx, new_err_body.items);
        ctx.air_instructions.items(.data)[@backingInt(err_blk)].ty_pl.payload = err_payload;
        ctx.air.instructions = ctx.air_instructions.slice();

        try ctx.unwrap_rules.append(ctx.gpa, .{
            .blk = blk_idx,
            .unwrap_tag = .unwrap_errunion_err,
            .expected_ty = err_set_ty,
            .replacement = err_blk.toRef(),
        });
        var new_else: std.ArrayListUnmanaged(Air.Inst.Index) = .empty;
        defer new_else.deinit(ctx.gpa);
        {
            defer _ = ctx.unwrap_rules.pop();
            try rewriteBody(ctx, else_copy, &new_else);
        }

        var ok_blk_body: std.ArrayListUnmanaged(Air.Inst.Index) = .empty;
        defer ok_blk_body.deinit(ctx.gpa);
        try ok_blk_body.ensureTotalCapacity(ctx.gpa, 1 + new_else.items.len);
        ok_blk_body.appendAssumeCapacity(err_blk);
        ok_blk_body.appendSliceAssumeCapacity(new_else.items);

        const ok_payload = try appendBlockExtra(ctx, ok_blk_body.items);
        ctx.air_instructions.items(.data)[@backingInt(ok_blk)].ty_pl.payload = ok_payload;
        ctx.air.instructions = ctx.air_instructions.slice();

        try out_body.append(ctx.gpa, ok_blk);
        const try_repl: Air.Inst.Ref = if (payload_ty == .void_type) .void_value else ok_blk.toRef();
        try ctx.subst.put(ctx.gpa, next_inst, try_repl);
        ctx.changed = true;
        return next_pos + 1;
    }

    // ========================================================================
    // Pattern 1B (`block(!T)` + `is_non_err/is_err` + `cond_br`) and
    // Pattern 2  (`block(?T)` + `is_non_null/is_null` + `cond_br`)
    // ========================================================================
    const is_eu_pred = (zt == .error_union and (next_tag == .is_non_err or next_tag == .is_err));
    const is_opt_pred = (zt == .optional and (next_tag == .is_non_null or next_tag == .is_null));
    if (!is_eu_pred and !is_opt_pred) return null;

    if (next_raw >= ctx.orig_inst_count or ctx.use_counts[next_raw] != 1) return null;
    const pred_op = resolveSubst(ctx, ctx.air.instructions.items(.data)[next_raw].un_op).toIndexAllowNone() orelse return null;
    if (pred_op != blk_idx) return null;

    const cb_pos = skipDbg(tags, body_copy, next_pos + 1) orelse return null;
    if (cb_pos != body_copy.len - 1) return null;
    const cb_inst = body_copy[cb_pos];
    if (tags[@backingInt(cb_inst)] != .cond_br) return null;

    const cb = ctx.air.unwrapCondBr(cb_inst);
    const cb_cond = resolveSubst(ctx, cb.condition).toIndexAllowNone() orelse return null;
    if (cb_cond != next_inst) return null;

    const mode: BrTargetMode = if (is_eu_pred) .error_union else .optional;
    const a_is_then = (next_tag == .is_non_err or next_tag == .is_non_null);
    const body_a_orig = if (a_is_then) cb.then_body else cb.else_body;
    const body_b_orig = if (a_is_then) cb.else_body else cb.then_body;

    const ty_a: InternPool.Index = if (mode == .error_union)
        blk_ty.errorUnionPayload(zcu).toIntern()
    else
        blk_ty.optionalChild(zcu).toIntern();
    const ty_b: InternPool.Index = if (mode == .error_union)
        blk_ty.errorUnionSet(zcu).toIntern()
    else
        .void_type;

    if (ty_a == .noreturn_type) return null;
    if (mode == .error_union and switch (ip.indexToKey(ty_b)) {
        .error_set_type => |es| es.names.len == 0,
        else => false,
    }) return null;

    const unwrap_a_tag: Air.Inst.Tag = if (mode == .error_union) .unwrap_errunion_payload else .optional_payload;
    const a_unwraps = countMatchingUnwraps(ctx, body_a_orig, blk_idx, unwrap_a_tag, ty_a);
    const b_unwraps: u32 = if (mode == .error_union)
        countMatchingUnwraps(ctx, body_b_orig, blk_idx, .unwrap_errunion_err, ty_b)
    else
        0;
    if (ctx.use_counts[blk_raw] != 1 + a_unwraps + b_unwraps) return null;

    const orig_blk_body = ctx.air.unwrapBlock(blk_idx).body;
    var stats: BrStats = .{};
    try analyzeBrsInBody(ctx, orig_blk_body, blk_idx, mode, ty_a, ty_b, &stats);
    if (stats.unclassifiable or (stats.a_count == 0 and stats.b_count == 0)) return null;

    // Snapshot slices before mutating `air.extra`.
    const blk_body_copy = try ctx.gpa.dupe(Air.Inst.Index, orig_blk_body);
    defer ctx.gpa.free(blk_body_copy);
    const body_a_copy = try ctx.gpa.dupe(Air.Inst.Index, body_a_orig);
    defer ctx.gpa.free(body_a_copy);
    const body_b_copy = try ctx.gpa.dupe(Air.Inst.Index, body_b_orig);
    defer ctx.gpa.free(body_b_copy);

    // Case ONLY A (0 B brs).
    if (stats.b_count == 0) {
        if (ctx.br_rewrites.items.len > 0) return null;
        if (!(try canSafelyDropDeadBranch(ctx.air, ctx.gpa, body_a_copy, body_b_copy))) {
            return null;
        }
        for (body_copy[pos + 1 .. next_pos]) |dbg_inst| try out_body.append(ctx.gpa, dbg_inst);
        for (body_copy[next_pos + 1 .. cb_pos]) |dbg_inst| try out_body.append(ctx.gpa, dbg_inst);

        const blk_a = try appendBlockPlaceholder(ctx, Type.fromInterned(ty_a));
        try ctx.br_rewrites.append(ctx.gpa, .{
            .orig_blk = blk_idx,
            .mode = mode,
            .ty_a = ty_a,
            .ty_b = ty_b,
            .blk_a = blk_a,
            .blk_b = null,
            .try_is_cold = false,
        });
        var new_inner: std.ArrayListUnmanaged(Air.Inst.Index) = .empty;
        defer new_inner.deinit(ctx.gpa);
        {
            defer _ = ctx.br_rewrites.pop();
            try rewriteBody(ctx, blk_body_copy, &new_inner);
        }
        const a_payload = try appendBlockExtra(ctx, new_inner.items);
        ctx.air_instructions.items(.data)[@backingInt(blk_a)].ty_pl.payload = a_payload;
        ctx.air.instructions = ctx.air_instructions.slice();

        try ctx.unwrap_rules.append(ctx.gpa, .{
            .blk = blk_idx,
            .unwrap_tag = unwrap_a_tag,
            .expected_ty = ty_a,
            .replacement = if (ty_a == .void_type) .void_value else blk_a.toRef(),
        });
        var new_a: std.ArrayListUnmanaged(Air.Inst.Index) = .empty;
        defer new_a.deinit(ctx.gpa);
        {
            defer _ = ctx.unwrap_rules.pop();
            try rewriteBody(ctx, body_a_copy, &new_a);
        }

        try out_body.ensureUnusedCapacity(ctx.gpa, 1 + new_a.items.len);
        out_body.appendAssumeCapacity(blk_a);
        out_body.appendSliceAssumeCapacity(new_a.items);
        ctx.changed = true;
        return body_copy.len;
    }

    // Case ONLY B (0 A brs).
    if (stats.a_count == 0) {
        if (ctx.br_rewrites.items.len > 0) return null;
        if (!(try canSafelyDropDeadBranch(ctx.air, ctx.gpa, body_b_copy, body_a_copy))) {
            return null;
        }
        for (body_copy[pos + 1 .. next_pos]) |dbg_inst| try out_body.append(ctx.gpa, dbg_inst);
        for (body_copy[next_pos + 1 .. cb_pos]) |dbg_inst| try out_body.append(ctx.gpa, dbg_inst);

        const blk_b = try appendBlockPlaceholder(ctx, Type.fromInterned(ty_b));
        try ctx.br_rewrites.append(ctx.gpa, .{
            .orig_blk = blk_idx,
            .mode = mode,
            .ty_a = ty_a,
            .ty_b = ty_b,
            .blk_a = null,
            .blk_b = blk_b,
            .try_is_cold = false,
        });
        var new_inner: std.ArrayListUnmanaged(Air.Inst.Index) = .empty;
        defer new_inner.deinit(ctx.gpa);
        {
            defer _ = ctx.br_rewrites.pop();
            try rewriteBody(ctx, blk_body_copy, &new_inner);
        }
        const b_payload = try appendBlockExtra(ctx, new_inner.items);
        ctx.air_instructions.items(.data)[@backingInt(blk_b)].ty_pl.payload = b_payload;
        ctx.air.instructions = ctx.air_instructions.slice();

        var new_b: std.ArrayListUnmanaged(Air.Inst.Index) = .empty;
        defer new_b.deinit(ctx.gpa);
        if (mode == .error_union) {
            try ctx.unwrap_rules.append(ctx.gpa, .{
                .blk = blk_idx,
                .unwrap_tag = .unwrap_errunion_err,
                .expected_ty = ty_b,
                .replacement = blk_b.toRef(),
            });
            defer _ = ctx.unwrap_rules.pop();
            try rewriteBody(ctx, body_b_copy, &new_b);
        } else {
            try rewriteBody(ctx, body_b_copy, &new_b);
        }

        try out_body.ensureUnusedCapacity(ctx.gpa, 1 + new_b.items.len);
        out_body.appendAssumeCapacity(blk_b);
        out_body.appendSliceAssumeCapacity(new_b.items);
        ctx.changed = true;
        return body_copy.len;
    }

    // Case BOTH A and B brs exist:
    //   %blk_b = block(ty_b) {
    //       %blk_a = block(ty_a) { <rewritten %b> }
    //       <rewritten body_a>
    //   }
    //   <rewritten body_b>
    for (body_copy[pos + 1 .. next_pos]) |dbg_inst| try out_body.append(ctx.gpa, dbg_inst);
    for (body_copy[next_pos + 1 .. cb_pos]) |dbg_inst| try out_body.append(ctx.gpa, dbg_inst);

    const blk_b = try appendBlockPlaceholder(ctx, Type.fromInterned(ty_b));
    const blk_a = try appendBlockPlaceholder(ctx, Type.fromInterned(ty_a));

    try ctx.br_rewrites.append(ctx.gpa, .{
        .orig_blk = blk_idx,
        .mode = mode,
        .ty_a = ty_a,
        .ty_b = ty_b,
        .blk_a = blk_a,
        .blk_b = blk_b,
        .try_is_cold = false,
    });
    var new_inner: std.ArrayListUnmanaged(Air.Inst.Index) = .empty;
    defer new_inner.deinit(ctx.gpa);
    {
        defer _ = ctx.br_rewrites.pop();
        try rewriteBody(ctx, blk_body_copy, &new_inner);
    }
    const a_payload = try appendBlockExtra(ctx, new_inner.items);
    ctx.air_instructions.items(.data)[@backingInt(blk_a)].ty_pl.payload = a_payload;
    ctx.air.instructions = ctx.air_instructions.slice();

    try ctx.unwrap_rules.append(ctx.gpa, .{
        .blk = blk_idx,
        .unwrap_tag = unwrap_a_tag,
        .expected_ty = ty_a,
        .replacement = if (ty_a == .void_type) .void_value else blk_a.toRef(),
    });
    var new_a: std.ArrayListUnmanaged(Air.Inst.Index) = .empty;
    defer new_a.deinit(ctx.gpa);
    {
        defer _ = ctx.unwrap_rules.pop();
        try rewriteBody(ctx, body_a_copy, &new_a);
    }

    var blk_b_body: std.ArrayListUnmanaged(Air.Inst.Index) = .empty;
    defer blk_b_body.deinit(ctx.gpa);
    try blk_b_body.ensureTotalCapacity(ctx.gpa, 1 + new_a.items.len);
    blk_b_body.appendAssumeCapacity(blk_a);
    blk_b_body.appendSliceAssumeCapacity(new_a.items);

    const b_payload = try appendBlockExtra(ctx, blk_b_body.items);
    ctx.air_instructions.items(.data)[@backingInt(blk_b)].ty_pl.payload = b_payload;
    ctx.air.instructions = ctx.air_instructions.slice();

    var new_b: std.ArrayListUnmanaged(Air.Inst.Index) = .empty;
    defer new_b.deinit(ctx.gpa);
    if (mode == .error_union) {
        try ctx.unwrap_rules.append(ctx.gpa, .{
            .blk = blk_idx,
            .unwrap_tag = .unwrap_errunion_err,
            .expected_ty = ty_b,
            .replacement = blk_b.toRef(),
        });
        defer _ = ctx.unwrap_rules.pop();
        try rewriteBody(ctx, body_b_copy, &new_b);
    } else {
        try rewriteBody(ctx, body_b_copy, &new_b);
    }

    try out_body.ensureUnusedCapacity(ctx.gpa, 1 + new_b.items.len);
    out_body.appendAssumeCapacity(blk_b);
    out_body.appendSliceAssumeCapacity(new_b.items);
    ctx.changed = true;
    return body_copy.len;
}

fn rewriteBody(
    ctx: *Ctx,
    body_copy: []const Air.Inst.Index,
    out_body: *std.ArrayListUnmanaged(Air.Inst.Index),
) Allocator.Error!void {
    var i: usize = 0;
    while (i < body_copy.len) {
        if (try tryRewriteAt(ctx, body_copy, i, out_body)) |next_i| {
            i = next_i;
            continue;
        }

        const inst = body_copy[i];
        i += 1;

        ctx.air.instructions = ctx.air_instructions.slice();
        applySubstToInst(ctx, inst);

        // Replace matching `unwrap_errunion_err` / `unwrap_errunion_payload` / `optional_payload`.
        if (findMatchingUnwrapRule(ctx, inst)) |repl| {
            try ctx.subst.put(ctx.gpa, inst, repl);
            ctx.changed = true;
            continue;
        }

        // Rewrite `br(orig_blk, val)` for active enclosing block rewrites.
        const tag = ctx.air.instructions.items(.tag)[@backingInt(inst)];
        if (tag == .br) {
            const br = ctx.air.instructions.items(.data)[@backingInt(inst)].br;
            if (findActiveBrRewrite(ctx, br.block_inst)) |rw| {
                const cls = try classifyBrOperand(ctx, br.operand, out_body.items, rw.mode, rw.ty_a, rw.ty_b);
                switch (cls) {
                    .a => |val_a| {
                        const new_br = try appendBrInst(ctx, rw.blk_a.?, val_a);
                        try out_body.append(ctx.gpa, new_br);
                        ctx.changed = true;
                        continue;
                    },
                    .a_from_payload_ptr => |set_inst| {
                        const val_a: Air.Inst.Ref = if (rw.ty_a == .void_type) .void_value else blk: {
                            const load_inst = try appendTyOpInst(ctx, .load, rw.ty_a, set_inst.toRef());
                            try out_body.append(ctx.gpa, load_inst);
                            break :blk load_inst.toRef();
                        };
                        const new_br = try appendBrInst(ctx, rw.blk_a.?, val_a);
                        try out_body.append(ctx.gpa, new_br);
                        ctx.changed = true;
                        continue;
                    },
                    .b => |val_b| {
                        const new_br = try appendBrInst(ctx, rw.blk_b.?, val_b);
                        try out_body.append(ctx.gpa, new_br);
                        ctx.changed = true;
                        continue;
                    },
                    .passthrough => |x_ref| {
                        switch (rw.mode) {
                            .error_union => {
                                const err_unwrap = try appendTyOpInst(ctx, .unwrap_errunion_err, rw.ty_b, x_ref);
                                const br_err = try appendBrInst(ctx, rw.blk_b.?, err_unwrap.toRef());
                                const try_inst = try appendTryInst(ctx, rw.try_is_cold, x_ref, &.{ err_unwrap, br_err });
                                const ok_val: Air.Inst.Ref = if (rw.ty_a == .void_type) .void_value else try_inst.toRef();
                                const br_ok = try appendBrInst(ctx, rw.blk_a.?, ok_val);
                                try out_body.append(ctx.gpa, try_inst);
                                try out_body.append(ctx.gpa, br_ok);
                                ctx.changed = true;
                                continue;
                            },
                            .optional => {
                                const is_nn = try appendUnOpInst(ctx, .is_non_null, x_ref);
                                const br_null = try appendBrInst(ctx, rw.blk_b.?, .void_value);
                                const cb = if (rw.ty_a == .void_type) blk: {
                                    const br_val = try appendBrInst(ctx, rw.blk_a.?, .void_value);
                                    break :blk try appendCondBrInst(ctx, is_nn.toRef(), &.{br_val}, &.{br_null});
                                } else blk: {
                                    const opt_payload = try appendTyOpInst(ctx, .optional_payload, rw.ty_a, x_ref);
                                    const br_val = try appendBrInst(ctx, rw.blk_a.?, opt_payload.toRef());
                                    break :blk try appendCondBrInst(ctx, is_nn.toRef(), &.{ opt_payload, br_val }, &.{br_null});
                                };
                                try out_body.append(ctx.gpa, is_nn);
                                try out_body.append(ctx.gpa, cb);
                                ctx.changed = true;
                                continue;
                            },
                        }
                    },
                    .unclassifiable => unreachable,
                }
            }
        }

        try rewriteChildBodies(ctx, inst);
        try out_body.append(ctx.gpa, inst);
    }
}

fn rewriteChildBodies(ctx: *Ctx, inst: Air.Inst.Index) Allocator.Error!void {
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
            const func_ip = unwrapped.func;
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
                ctx.air.extra.appendAssumeCapacity(@backingInt(func_ip));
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
