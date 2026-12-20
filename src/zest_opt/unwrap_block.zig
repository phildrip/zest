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
const Value = @import("../Value.zig");
const Zcu = @import("../Zcu.zig");

const air_walk = @import("air_walk.zig");
const fold = @import("fold.zig");

const max_union_cases: usize = 16;

/// Offset/length descriptor for a slice inside `air.extra.items`.
/// Because `air.extra` is append-only during `unwrapBlocks`, `(start, len)` pairs
/// remain valid across reallocations of `air.extra.items`, avoiding per-body and
/// per-switch-case `gpa.dupe` allocations.
const ExtraRange = struct {
    start: u32,
    len: u32,
};

const SwitchCaseRange = struct {
    items: ExtraRange,
    ranges: ExtraRange, // `len` is in `[2]Air.Inst.Ref` units (`2 * len` u32 words).
    body: ExtraRange,
    new_body: ExtraRange = .{ .start = 0, .len = 0 },
    body_changed: bool = false,
};

fn collectSwitchCaseRanges(
    air: *const Air,
    gpa: Allocator,
    sw: Air.UnwrappedSwitch,
    out: *std.ArrayListUnmanaged(SwitchCaseRange),
) Allocator.Error!ExtraRange {
    try out.ensureTotalCapacity(gpa, sw.cases_len);
    var cursor: u32 = sw.cases_start;
    var case_i: u32 = 0;
    while (case_i < sw.cases_len) : (case_i += 1) {
        const extra = air.extraData(Air.SwitchBr.Case, cursor);
        var idx: u32 = @intCast(extra.end);
        const items_start = idx;
        const items_len = extra.data.items_len;
        idx += items_len;
        const ranges_start = idx;
        const ranges_len = extra.data.ranges_len;
        idx += ranges_len * 2;
        const body_start = idx;
        const body_len = extra.data.body_len;
        idx += body_len;
        out.appendAssumeCapacity(.{
            .items = .{ .start = items_start, .len = items_len },
            .ranges = .{ .start = ranges_start, .len = ranges_len },
            .body = .{ .start = body_start, .len = body_len },
        });
        cursor = idx;
    }
    return .{ .start = cursor, .len = sw.else_body_len };
}

fn emitRewrittenSwitchExtra(
    air: *Air,
    gpa: Allocator,
    hints: ExtraRange,
    cases: []const SwitchCaseRange,
    case_insts_buf: []const Air.Inst.Index,
    else_orig: ExtraRange,
    else_new: []const Air.Inst.Index,
    else_changed: bool,
) Allocator.Error!u32 {
    const final_else_len: u32 = if (else_changed) @intCast(else_new.len) else else_orig.len;
    var total_words: usize = 2 + hints.len + final_else_len;
    for (cases) |c| {
        const blen: usize = if (c.body_changed) c.new_body.len else c.body.len;
        total_words += 3 + c.items.len + @as(usize, c.ranges.len) * 2 + blen;
    }
    // Pre-allocate once so reading existing slices from `air.extra.items` below cannot
    // be invalidated by reallocation; all source ranges lie strictly below `start`.
    try air.extra.ensureUnusedCapacity(gpa, total_words);
    const start: u32 = @intCast(air.extra.items.len);
    air.extra.appendAssumeCapacity(@intCast(cases.len));
    air.extra.appendAssumeCapacity(final_else_len);
    air.extra.appendSliceAssumeCapacity(air.extra.items[hints.start..][0..hints.len]);
    for (cases) |c| {
        const blen: u32 = if (c.body_changed) c.new_body.len else c.body.len;
        air.extra.appendAssumeCapacity(c.items.len);
        air.extra.appendAssumeCapacity(c.ranges.len);
        air.extra.appendAssumeCapacity(blen);
        air.extra.appendSliceAssumeCapacity(air.extra.items[c.items.start..][0..c.items.len]);
        air.extra.appendSliceAssumeCapacity(air.extra.items[c.ranges.start..][0 .. @as(usize, c.ranges.len) * 2]);
        if (c.body_changed) {
            air.extra.appendSliceAssumeCapacity(@ptrCast(case_insts_buf[c.new_body.start..][0..c.new_body.len]));
        } else {
            air.extra.appendSliceAssumeCapacity(air.extra.items[c.body.start..][0..c.body.len]);
        }
    }
    if (else_changed) {
        air.extra.appendSliceAssumeCapacity(@ptrCast(else_new));
    } else {
        air.extra.appendSliceAssumeCapacity(air.extra.items[else_orig.start..][0..else_orig.len]);
    }
    return start;
}

const UnwrapRule = struct {
    blk: Air.Inst.Index,
    unwrap_tag: Air.Inst.Tag,
    expected_ty: InternPool.Index,
    field_index: u32 = 0,
    replacement: Air.Inst.Ref,
};

const UnionCaseTarget = struct {
    case_idx: u32,
    target_blk: Air.Inst.Index,
    payload_ty: InternPool.Index,
    field_idx: ?u32,
};

const UnionTagTarget = struct {
    tag_ip: InternPool.Index,
    case_slot: u32,
};

const ActiveUnionBrRewrite = struct {
    orig_blk: Air.Inst.Index,
    union_ty: Type,
    tag_ty: Type,
    union_alloc: ?Air.Inst.Index,
    drop_union_alloc: bool,
    cases: []const UnionCaseTarget,
    tag_map: []const UnionTagTarget,
};

const BrTargetMode = enum {
    error_union,
    optional,
};

const ActiveRetBrRewrite = struct {
    orig_blk: Air.Inst.Index,
    ret_tag: Air.Inst.Tag,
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

/// Cached layout summary for a threadable tagged union type so `unwrapBlocks`
/// does not repeatedly call `Type.unionGetLayout` (which scans every union field).
const UnionTagMeta = struct {
    tag_ty: Type,
    payload_offset: u64,
};

const Ctx = struct {
    pt: Zcu.PerThread,
    gpa: Allocator,
    air: *Air,
    air_instructions: std.MultiArrayList(Air.Inst),
    orig_inst_count: usize,
    use_counts: []u32,
    union_cache: *std.AutoHashMapUnmanaged(InternPool.Index, ?UnionTagMeta),
    subst: std.AutoHashMapUnmanaged(Air.Inst.Index, Air.Inst.Ref),
    unwrap_rules: std.ArrayListUnmanaged(UnwrapRule),
    br_rewrites: std.ArrayListUnmanaged(ActiveBrRewrite),
    union_br_rewrites: std.ArrayListUnmanaged(ActiveUnionBrRewrite),
    ret_br_rewrites: std.ArrayListUnmanaged(ActiveRetBrRewrite),
    changed: bool,
};

pub fn unwrapBlocks(pt: Zcu.PerThread, air: *Air) Allocator.Error!bool {
    const gpa = pt.zcu.gpa;
    var union_cache: std.AutoHashMapUnmanaged(InternPool.Index, ?UnionTagMeta) = .empty;
    defer union_cache.deinit(gpa);
    var any_changed = false;
    var iter: u32 = 0;
    while (iter < 8) : (iter += 1) {
        const changed = try runOnce(pt, air, &union_cache);
        if (!changed) break;
        any_changed = true;
    }
    return any_changed;
}

fn runOnce(
    pt: Zcu.PerThread,
    air: *Air,
    union_cache: *std.AutoHashMapUnmanaged(InternPool.Index, ?UnionTagMeta),
) Allocator.Error!bool {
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
        .union_cache = union_cache,
        .subst = .empty,
        .unwrap_rules = .empty,
        .br_rewrites = .empty,
        .union_br_rewrites = .empty,
        .ret_br_rewrites = .empty,
        .changed = false,
    };
    defer {
        ctx.subst.deinit(gpa);
        ctx.unwrap_rules.deinit(gpa);
        ctx.br_rewrites.deinit(gpa);
        ctx.union_br_rewrites.deinit(gpa);
        ctx.ret_br_rewrites.deinit(gpa);
        air.instructions = ctx.air_instructions.slice();
    }

    const main_idx = ctx.air.extra.items[@backingInt(Air.ExtraIndex.main_block)];
    const main_extra = ctx.air.extraData(Air.Block, main_idx);
    if (main_extra.data.body_len == 0) return false;

    var new_main: std.ArrayListUnmanaged(Air.Inst.Index) = .empty;
    defer new_main.deinit(gpa);

    try rewriteBodyRange(&ctx, @intCast(main_extra.end), main_extra.data.body_len, &new_main);

    if (ctx.changed) {
        const new_payload = try appendBlockExtra(&ctx, new_main.items);
        ctx.air.extra.items[@backingInt(Air.ExtraIndex.main_block)] = new_payload;
    }
    return ctx.changed;
}

fn hasCandidateInBody(zcu: *const Zcu, air: *const Air, body: []const Air.Inst.Index) bool {
    const ip = &zcu.intern_pool;
    const tags = air.instructions.items(.tag);
    for (body, 0..) |inst, pos| {
        switch (tags[@backingInt(inst)]) {
            .block => {
                const ty = air.typeOfIndex(inst, ip);
                const zt = ty.zigTypeTag(zcu);
                if (zt == .error_union or zt == .optional or zt == .@"union") return true;
                if (skipDbg(tags, body, pos + 1)) |next_pos| {
                    const next_tag = tags[@backingInt(body[next_pos])];
                    if (next_tag == .ret or next_tag == .ret_safe) return true;
                }
                if (hasCandidateInBody(zcu, air, air.unwrapBlock(inst).body)) return true;
            },
            .alloc => {
                const ptr_ty = air.instructions.items(.data)[@backingInt(inst)].ty;
                if (ptr_ty.zigTypeTag(zcu) == .pointer and
                    ptr_ty.ptrSize(zcu) == .one and
                    !ptr_ty.isVolatilePtr(zcu) and
                    ptr_ty.ptrAddressSpace(zcu) == .generic)
                {
                    if (ptr_ty.childType(zcu).zigTypeTag(zcu) == .@"union") return true;
                }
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
                        if (fold.isWeakExternPtr(ip, o.val)) {
                            return .{ .passthrough = val };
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
                if (op.toInterned()) |op_ip| {
                    if (fold.isWeakExternPtr(ip, op_ip)) return .{ .passthrough = val };
                }
                if (ctx.air.typeOf(op, ip).toIntern() == ty_a) {
                    const child_ty = Type.fromInterned(ty_a);
                    if (fold.isPlainPtr(zcu, child_ty) and !child_ty.isAllowzeroPtr(zcu)) {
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

fn findActiveRetBrRewrite(ctx: *const Ctx, target: Air.Inst.Index) ?ActiveRetBrRewrite {
    var i = ctx.ret_br_rewrites.items.len;
    while (i > 0) {
        i -= 1;
        if (ctx.ret_br_rewrites.items[i].orig_blk == target) return ctx.ret_br_rewrites.items[i];
    }
    return null;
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
    switch (tag) {
        .unwrap_errunion_err, .unwrap_errunion_payload, .optional_payload, .bit_cast => {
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
        },
        .agg_field_val => {
            const ty_pl = ctx.air.instructions.items(.data)[raw].ty_pl;
            const extra = ctx.air.extraData(Air.StructField, ty_pl.payload).data;
            const op_idx = resolveSubst(ctx, extra.struct_operand).toIndexAllowNone() orelse return null;
            var i = ctx.unwrap_rules.items.len;
            while (i > 0) {
                i -= 1;
                const rule = ctx.unwrap_rules.items[i];
                if (rule.blk == op_idx and
                    rule.unwrap_tag == .agg_field_val and
                    rule.field_index == extra.field_index and
                    rule.expected_ty == ty_pl.ty.toIntern())
                {
                    return rule.replacement;
                }
            }
            return null;
        },
        else => return null,
    }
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

    // Pattern 3: Tagged-union `block(U)` or `alloc(*U)`+`block(void)`+`load(U)` + `switch_br(get_union_tag)`.
    if (try tryRewriteTaggedUnionAt(ctx, body_copy, pos, out_body)) |next_pos_u| {
        return next_pos_u;
    }

    if (tags[blk_raw] != .block) return null;

    const next_pos = skipDbg(tags, body_copy, pos + 1) orelse return null;
    const next_inst = body_copy[next_pos];
    const next_raw = @backingInt(next_inst);
    const next_tag = tags[next_raw];

    // ========================================================================
    // Pattern 4: Return-Block Tail Distribution
    //   `%b = block(T) { ... }; [dbg...]; ret(%b) / ret_safe(%b)`
    // Distributes `ret`/`ret_safe` into every `br(%b, val)` and splices `%b`'s body
    // directly into the enclosing body, eliminating the block's stack slot and copy.
    // ========================================================================
    if ((next_tag == .ret or next_tag == .ret_safe) and next_pos == body_copy.len - 1) {
        const ret_op = resolveSubst(ctx, ctx.air.instructions.items(.data)[next_raw].un_op).toIndexAllowNone();
        if (ret_op == blk_idx and ctx.use_counts[blk_raw] == 1) {
            const orig_blk_body = ctx.air.unwrapBlock(blk_idx).body;
            if (orig_blk_body.len > 0) {
                const blk_body_copy = try ctx.gpa.dupe(Air.Inst.Index, orig_blk_body);
                defer ctx.gpa.free(blk_body_copy);

                try ctx.ret_br_rewrites.append(ctx.gpa, .{
                    .orig_blk = blk_idx,
                    .ret_tag = next_tag,
                });
                {
                    defer _ = ctx.ret_br_rewrites.pop();
                    try rewriteBody(ctx, blk_body_copy, out_body);
                }
                ctx.changed = true;
                return body_copy.len;
            }
        }
    }

    const blk_ty = ctx.air.typeOfIndex(blk_idx, ip);
    const zt = blk_ty.zigTypeTag(zcu);
    if (zt != .error_union and zt != .optional) return null;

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

/// Rewrites `air.extra.items[body_start..][0..body_len]` into `out_body` without
/// eagerly duping unmodified bodies or switch case arrays.
fn rewriteBodyRange(
    ctx: *Ctx,
    body_start: u32,
    body_len: u32,
    out_body: *std.ArrayListUnmanaged(Air.Inst.Index),
) Allocator.Error!void {
    var i: usize = 0;
    while (i < body_len) {
        const inst: Air.Inst.Index = @fromBackingInt(ctx.air.extra.items[body_start + i]);
        ctx.air.instructions = ctx.air_instructions.slice();
        const tag = ctx.air.instructions.items(.tag)[@backingInt(inst)];

        if (tag == .block or tag == .alloc) {
            const body_slice: []const Air.Inst.Index = @ptrCast(ctx.air.extra.items[body_start..][0..body_len]);
            if (try tryRewriteAt(ctx, body_slice, i, out_body)) |next_i| {
                i = next_i;
                continue;
            }
        }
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
        if (tag == .br and (ctx.ret_br_rewrites.items.len != 0 or ctx.union_br_rewrites.items.len != 0 or ctx.br_rewrites.items.len != 0)) {
            const br = ctx.air.instructions.items(.data)[@backingInt(inst)].br;
            if (findActiveRetBrRewrite(ctx, br.block_inst)) |rrw| {
                const new_ret = try appendUnOpInst(ctx, rrw.ret_tag, br.operand);
                try out_body.append(ctx.gpa, new_ret);
                ctx.changed = true;
                continue;
            }
            if (findActiveUnionBrRewrite(ctx, br.block_inst)) |urw| {
                try rewriteUnionBrInst(ctx, br.operand, urw, out_body);
                ctx.changed = true;
                continue;
            }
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

fn rewriteBody(
    ctx: *Ctx,
    body_copy: []const Air.Inst.Index,
    out_body: *std.ArrayListUnmanaged(Air.Inst.Index),
) Allocator.Error!void {
    var i: usize = 0;
    while (i < body_copy.len) {
        ctx.air.instructions = ctx.air_instructions.slice();
        const inst = body_copy[i];
        const tag = ctx.air.instructions.items(.tag)[@backingInt(inst)];

        if (tag == .block or tag == .alloc) {
            if (try tryRewriteAt(ctx, body_copy, i, out_body)) |next_i| {
                i = next_i;
                continue;
            }
        }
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
        if (tag == .br and (ctx.ret_br_rewrites.items.len != 0 or ctx.union_br_rewrites.items.len != 0 or ctx.br_rewrites.items.len != 0)) {
            const br = ctx.air.instructions.items(.data)[@backingInt(inst)].br;
            if (findActiveRetBrRewrite(ctx, br.block_inst)) |rrw| {
                const new_ret = try appendUnOpInst(ctx, rrw.ret_tag, br.operand);
                try out_body.append(ctx.gpa, new_ret);
                ctx.changed = true;
                continue;
            }
            if (findActiveUnionBrRewrite(ctx, br.block_inst)) |urw| {
                try rewriteUnionBrInst(ctx, br.operand, urw, out_body);
                ctx.changed = true;
                continue;
            }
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
    const bi = @backingInt(inst);
    const tag = ctx.air.instructions.items(.tag)[bi];

    switch (tag) {
        .block, .loop => {
            const extra = ctx.air.extraData(Air.Block, ctx.air_instructions.items(.data)[bi].ty_pl.payload);
            if (extra.data.body_len == 0) return;
            const prev_changed = ctx.changed;
            ctx.changed = false;
            var new_body: std.ArrayListUnmanaged(Air.Inst.Index) = .empty;
            defer new_body.deinit(ctx.gpa);
            try rewriteBodyRange(ctx, @intCast(extra.end), extra.data.body_len, &new_body);
            if (ctx.changed) {
                const new_payload = try appendBlockExtra(ctx, new_body.items);
                ctx.air_instructions.items(.data)[bi].ty_pl.payload = new_payload;
                ctx.air.instructions = ctx.air_instructions.slice();
            }
            ctx.changed = ctx.changed or prev_changed;
        },
        .dbg_inline_block => {
            const extra = ctx.air.extraData(Air.DbgInlineBlock, ctx.air_instructions.items(.data)[bi].ty_pl.payload);
            if (extra.data.body_len == 0) return;
            const func_ip = extra.data.func;
            const prev_changed = ctx.changed;
            ctx.changed = false;
            var new_body: std.ArrayListUnmanaged(Air.Inst.Index) = .empty;
            defer new_body.deinit(ctx.gpa);
            try rewriteBodyRange(ctx, @intCast(extra.end), extra.data.body_len, &new_body);
            if (ctx.changed) {
                const start: u32 = @intCast(ctx.air.extra.items.len);
                try ctx.air.extra.ensureUnusedCapacity(ctx.gpa, 2 + new_body.items.len);
                ctx.air.extra.appendAssumeCapacity(@backingInt(func_ip));
                ctx.air.extra.appendAssumeCapacity(@intCast(new_body.items.len));
                ctx.air.extra.appendSliceAssumeCapacity(@ptrCast(new_body.items));
                ctx.air_instructions.items(.data)[bi].ty_pl.payload = start;
                ctx.air.instructions = ctx.air_instructions.slice();
            }
            ctx.changed = ctx.changed or prev_changed;
        },
        .@"try", .try_cold => {
            const extra = ctx.air.extraData(Air.Block, ctx.air_instructions.items(.data)[bi].pl_op.payload);
            if (extra.data.body_len == 0) return;
            const prev_changed = ctx.changed;
            ctx.changed = false;
            var new_body: std.ArrayListUnmanaged(Air.Inst.Index) = .empty;
            defer new_body.deinit(ctx.gpa);
            try rewriteBodyRange(ctx, @intCast(extra.end), extra.data.body_len, &new_body);
            if (ctx.changed) {
                const new_payload = try appendBlockExtra(ctx, new_body.items);
                ctx.air_instructions.items(.data)[bi].pl_op.payload = new_payload;
                ctx.air.instructions = ctx.air_instructions.slice();
            }
            ctx.changed = ctx.changed or prev_changed;
        },
        .try_ptr, .try_ptr_cold => {
            const extra = ctx.air.extraData(Air.TryPtr, ctx.air_instructions.items(.data)[bi].ty_pl.payload);
            if (extra.data.body_len == 0) return;
            const ptr = extra.data.ptr;
            const prev_changed = ctx.changed;
            ctx.changed = false;
            var new_body: std.ArrayListUnmanaged(Air.Inst.Index) = .empty;
            defer new_body.deinit(ctx.gpa);
            try rewriteBodyRange(ctx, @intCast(extra.end), extra.data.body_len, &new_body);
            if (ctx.changed) {
                const start: u32 = @intCast(ctx.air.extra.items.len);
                try ctx.air.extra.ensureUnusedCapacity(ctx.gpa, 2 + new_body.items.len);
                ctx.air.extra.appendAssumeCapacity(@backingInt(ptr));
                ctx.air.extra.appendAssumeCapacity(@intCast(new_body.items.len));
                ctx.air.extra.appendSliceAssumeCapacity(@ptrCast(new_body.items));
                ctx.air_instructions.items(.data)[bi].ty_pl.payload = start;
                ctx.air.instructions = ctx.air_instructions.slice();
            }
            ctx.changed = ctx.changed or prev_changed;
        },
        .cond_br => {
            const old_payload = ctx.air_instructions.items(.data)[bi].pl_op.payload;
            const header = ctx.air.extraData(Air.CondBr, old_payload);
            const hints = header.data.branch_hints;
            const then_start: u32 = @intCast(header.end);
            const then_len: u32 = header.data.then_body_len;
            const else_start: u32 = then_start + then_len;
            const else_len: u32 = header.data.else_body_len;

            const prev_changed = ctx.changed;
            ctx.changed = false;

            var new_then: std.ArrayListUnmanaged(Air.Inst.Index) = .empty;
            defer new_then.deinit(ctx.gpa);
            if (then_len > 0) try rewriteBodyRange(ctx, then_start, then_len, &new_then);
            const then_changed = ctx.changed;

            ctx.changed = false;
            var new_else: std.ArrayListUnmanaged(Air.Inst.Index) = .empty;
            defer new_else.deinit(ctx.gpa);
            if (else_len > 0) try rewriteBodyRange(ctx, else_start, else_len, &new_else);
            const else_changed = ctx.changed;

            if (then_changed or else_changed) {
                const new_then_len: u32 = if (then_changed) @intCast(new_then.items.len) else then_len;
                const new_else_len: u32 = if (else_changed) @intCast(new_else.items.len) else else_len;
                try ctx.air.extra.ensureUnusedCapacity(ctx.gpa, 3 + new_then_len + new_else_len);
                const start: u32 = @intCast(ctx.air.extra.items.len);
                ctx.air.extra.appendAssumeCapacity(new_then_len);
                ctx.air.extra.appendAssumeCapacity(new_else_len);
                ctx.air.extra.appendAssumeCapacity(@bitCast(hints));
                if (then_changed) {
                    ctx.air.extra.appendSliceAssumeCapacity(@ptrCast(new_then.items));
                } else {
                    ctx.air.extra.appendSliceAssumeCapacity(ctx.air.extra.items[then_start..][0..then_len]);
                }
                if (else_changed) {
                    ctx.air.extra.appendSliceAssumeCapacity(@ptrCast(new_else.items));
                } else {
                    ctx.air.extra.appendSliceAssumeCapacity(ctx.air.extra.items[else_start..][0..else_len]);
                }
                ctx.air_instructions.items(.data)[bi].pl_op.payload = start;
                ctx.air.instructions = ctx.air_instructions.slice();
            }
            ctx.changed = prev_changed or then_changed or else_changed;
        },
        .switch_br, .loop_switch_br => {
            const sw = ctx.air.unwrapSwitch(inst);
            const hints: ExtraRange = .{
                .start = @intCast(sw.branch_hints_start),
                .len = @intCast(@divCeil(sw.cases_len + 1, 10)),
            };
            var case_ranges: std.ArrayListUnmanaged(SwitchCaseRange) = .empty;
            defer case_ranges.deinit(ctx.gpa);
            const else_orig = try collectSwitchCaseRanges(ctx.air, ctx.gpa, sw, &case_ranges);

            var case_insts_buf: std.ArrayListUnmanaged(Air.Inst.Index) = .empty;
            defer case_insts_buf.deinit(ctx.gpa);

            const prev_changed = ctx.changed;
            var any_case_changed = false;
            var nb: std.ArrayListUnmanaged(Air.Inst.Index) = .empty;
            defer nb.deinit(ctx.gpa);
            for (case_ranges.items) |*cr| {
                if (cr.body.len == 0) continue;
                nb.clearRetainingCapacity();
                ctx.changed = false;
                try rewriteBodyRange(ctx, cr.body.start, cr.body.len, &nb);
                if (ctx.changed) {
                    cr.new_body = .{ .start = @intCast(case_insts_buf.items.len), .len = @intCast(nb.items.len) };
                    cr.body_changed = true;
                    try case_insts_buf.appendSlice(ctx.gpa, nb.items);
                    any_case_changed = true;
                }
            }

            ctx.changed = false;
            var new_else: std.ArrayListUnmanaged(Air.Inst.Index) = .empty;
            defer new_else.deinit(ctx.gpa);
            if (else_orig.len > 0) {
                try rewriteBodyRange(ctx, else_orig.start, else_orig.len, &new_else);
            }
            const else_changed = ctx.changed;

            if (any_case_changed or else_changed) {
                const start = try emitRewrittenSwitchExtra(
                    ctx.air,
                    ctx.gpa,
                    hints,
                    case_ranges.items,
                    case_insts_buf.items,
                    else_orig,
                    new_else.items,
                    else_changed,
                );
                ctx.air_instructions.items(.data)[bi].pl_op.payload = start;
                ctx.air.instructions = ctx.air_instructions.slice();
            }
            ctx.changed = prev_changed or any_case_changed or else_changed;
        },
        else => {},
    }
}

// ============================================================================
// Pattern 3: Tagged-Union `block(U)` (and `alloc(*U)`+`block(void)`+`load(U)`)
//            + `switch_br(get_union_tag)` Threading
// ============================================================================

const UnionPtrInitKind = enum {
    void_val,
    direct_val,
    struct_fields,
    load_field,
};

const UnionPtrInit = struct {
    tag_ip: InternPool.Index,
    field_idx: u32,
    ptr_ref: Air.Inst.Ref,
    kind: UnionPtrInitKind,
    direct_val: Air.Inst.Ref = .none,
    sub_vals: [4]Air.Inst.Ref = @splat(.none),
    field_ptr_inst: ?Air.Inst.Index = null,
    load_inst: ?Air.Inst.Index = null,
};

const UnionBrClass = union(enum) {
    direct: struct {
        tag_ip: InternPool.Index,
        field_idx: u32,
        payload: Air.Inst.Ref,
    },
    from_ptr: UnionPtrInit,
    unclassifiable,
};

fn getThreadableTaggedUnionMeta(ctx: *Ctx, ty: Type) Allocator.Error!?UnionTagMeta {
    const zcu = ctx.pt.zcu;
    if (ty.zigTypeTag(zcu) != .@"union") return null;
    if (ctx.union_cache.get(ty.toIntern())) |cached| return cached;
    var computed: ?UnionTagMeta = null;
    if (ty.hasRuntimeBits(zcu)) {
        if (zcu.typeToUnion(ty)) |union_obj| {
            if (union_obj.has_runtime_tag) {
                const tag_ty: Type = .fromInterned(union_obj.enum_tag_type);
                if (tag_ty.hasRuntimeBits(zcu)) {
                    const layout = ty.unionGetLayout(zcu);
                    if (layout.tag_size > 0) {
                        computed = .{
                            .tag_ty = tag_ty,
                            .payload_offset = layout.payloadOffset(),
                        };
                    }
                }
            }
        }
    }
    try ctx.union_cache.put(ctx.gpa, ty.toIntern(), computed);
    return computed;
}

fn findSwitchCaseForTag(zcu: *const Zcu, sw: Air.UnwrappedSwitch, tag_ip: InternPool.Index) ?u32 {
    const ip = &zcu.intern_pool;
    if (tag_ip == .undef or tag_ip == .unreachable_value or ip.isUndef(tag_ip)) return null;
    const tag_val = Value.fromInterned(tag_ip);

    var it = sw.iterateCases();
    while (it.next()) |case| {
        for (case.items) |item_ref| {
            const item_ip = item_ref.toInterned() orelse return null;
            if (item_ip == tag_ip) return case.idx;
            if (tag_val.order(Value.fromInterned(item_ip), zcu) == .eq) return case.idx;
        }
        for (case.ranges) |range| {
            const lo_ip = range[0].toInterned() orelse return null;
            const hi_ip = range[1].toInterned() orelse return null;
            const lo_val = Value.fromInterned(lo_ip);
            const hi_val = Value.fromInterned(hi_ip);
            if (tag_val.order(lo_val, zcu) != .lt and tag_val.order(hi_val, zcu) != .gt) {
                return case.idx;
            }
        }
    }
    if (it.elseBody().len > 0) return sw.cases_len;
    return null;
}

fn countUnionPayloadExtracts(
    ctx: *const Ctx,
    body: []const Air.Inst.Index,
    u_val: Air.Inst.Index,
    field_idx: u32,
    field_ty: InternPool.Index,
    allow_bit_cast: bool,
) u32 {
    const tags = ctx.air.instructions.items(.tag);
    const datas = ctx.air.instructions.items(.data);
    var count: u32 = 0;
    for (body) |inst| {
        const raw = @backingInt(inst);
        const tag = tags[raw];
        if (tag == .agg_field_val) {
            const ty_pl = datas[raw].ty_pl;
            const extra = ctx.air.extraData(Air.StructField, ty_pl.payload).data;
            if (extra.field_index == field_idx and ty_pl.ty.toIntern() == field_ty) {
                if (resolveSubst(ctx, extra.struct_operand).toIndexAllowNone()) |op_idx| {
                    if (op_idx == u_val) count += 1;
                }
            }
        } else if (allow_bit_cast and tag == .bit_cast) {
            const ty_op = datas[raw].ty_op;
            if (ty_op.ty.toIntern() == field_ty) {
                if (resolveSubst(ctx, ty_op.operand).toIndexAllowNone()) |op_idx| {
                    if (op_idx == u_val) count += 1;
                }
            }
        }
        switch (tag) {
            .block, .loop => count += countUnionPayloadExtracts(ctx, ctx.air.unwrapBlock(inst).body, u_val, field_idx, field_ty, allow_bit_cast),
            .dbg_inline_block => count += countUnionPayloadExtracts(ctx, ctx.air.unwrapDbgBlock(inst).body, u_val, field_idx, field_ty, allow_bit_cast),
            .@"try", .try_cold => count += countUnionPayloadExtracts(ctx, ctx.air.unwrapTry(inst).else_body, u_val, field_idx, field_ty, allow_bit_cast),
            .try_ptr, .try_ptr_cold => count += countUnionPayloadExtracts(ctx, ctx.air.unwrapTryPtr(inst).else_body, u_val, field_idx, field_ty, allow_bit_cast),
            .cond_br => {
                const cb = ctx.air.unwrapCondBr(inst);
                count += countUnionPayloadExtracts(ctx, cb.then_body, u_val, field_idx, field_ty, allow_bit_cast);
                count += countUnionPayloadExtracts(ctx, cb.else_body, u_val, field_idx, field_ty, allow_bit_cast);
            },
            .switch_br, .loop_switch_br => {
                const sw = ctx.air.unwrapSwitch(inst);
                var it = sw.iterateCases();
                while (it.next()) |case| {
                    count += countUnionPayloadExtracts(ctx, case.body, u_val, field_idx, field_ty, allow_bit_cast);
                }
                const eb = it.elseBody();
                if (eb.len > 0) count += countUnionPayloadExtracts(ctx, eb, u_val, field_idx, field_ty, allow_bit_cast);
            },
            else => {},
        }
    }
    return count;
}

fn isDerivedFromUnionPtr(ctx: *const Ctx, ref_in: Air.Inst.Ref, root_ref: Air.Inst.Ref) bool {
    const tags = ctx.air.instructions.items(.tag);
    const datas = ctx.air.instructions.items(.data);
    var cur = resolveSubst(ctx, ref_in);
    var steps: u32 = 0;
    while (steps < 12) : (steps += 1) {
        if (cur == root_ref) return true;
        const idx = cur.toIndexAllowNone() orelse return false;
        const bi = @backingInt(idx);
        switch (tags[bi]) {
            .struct_field_ptr_index_0,
            .struct_field_ptr_index_1,
            .struct_field_ptr_index_2,
            .struct_field_ptr_index_3,
            .ptr_slice_ptr_ptr,
            .ptr_slice_len_ptr,
            .optional_payload_ptr,
            .optional_payload_ptr_set,
            .unwrap_errunion_payload_ptr,
            .errunion_payload_ptr_set,
            .ptr_cast,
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

fn getStructFieldPtrInfo(ctx: *const Ctx, idx: Air.Inst.Index) ?struct { base: Air.Inst.Ref, field_idx: u32 } {
    const bi = @backingInt(idx);
    const tag = ctx.air.instructions.items(.tag)[bi];
    const data = ctx.air.instructions.items(.data)[bi];
    return switch (tag) {
        .struct_field_ptr_index_0 => .{ .base = resolveSubst(ctx, data.ty_op.operand), .field_idx = 0 },
        .struct_field_ptr_index_1 => .{ .base = resolveSubst(ctx, data.ty_op.operand), .field_idx = 1 },
        .struct_field_ptr_index_2 => .{ .base = resolveSubst(ctx, data.ty_op.operand), .field_idx = 2 },
        .struct_field_ptr_index_3 => .{ .base = resolveSubst(ctx, data.ty_op.operand), .field_idx = 3 },
        .struct_field_ptr => blk: {
            const sf = ctx.air.extraData(Air.StructField, data.ty_pl.payload).data;
            break :blk .{ .base = resolveSubst(ctx, sf.struct_operand), .field_idx = sf.field_index };
        },
        else => null,
    };
}

fn findUnionInitInPrefix(
    ctx: *const Ctx,
    prefix: []const Air.Inst.Index,
    stop_inst: ?Air.Inst.Index,
    union_ty: Type,
    tag_ty: Type,
    target_ptr_ref: Air.Inst.Ref,
) Allocator.Error!?UnionPtrInit {
    const zcu = ctx.pt.zcu;
    const ip = &zcu.intern_pool;
    const tags = ctx.air.instructions.items(.tag);
    const datas = ctx.air.instructions.items(.data);

    var seen_stop = (stop_inst == null);
    var whole_store_seen = false;
    var whole_store_fi: u32 = 0;
    var whole_store_val: Air.Inst.Ref = .none;
    var whole_store_fp: ?Air.Inst.Index = null;
    var sub_store_seen = false;
    var sub_parent_fi: u32 = 0;
    var sub_vals: [4]Air.Inst.Ref = @splat(.none);
    var sub_mask: u4 = 0;
    var sub_dirty = false;
    var any_other_ptr_store = false;

    var j: usize = prefix.len;
    while (j > 0) {
        j -= 1;
        const cur = prefix[j];
        if (!seen_stop) {
            if (cur == stop_inst.?) {
                seen_stop = true;
            }
            continue;
        }
        const bi = @backingInt(cur);
        const tag = tags[bi];
        if (tag == .set_union_tag) {
            const bin = datas[bi].bin_op;
            if (resolveSubst(ctx, bin.lhs) == target_ptr_ref) {
                const tag_ref = resolveSubst(ctx, bin.rhs);
                const tag_ip = tag_ref.toInterned() orelse return null;
                if (tag_ip == .undef or tag_ip == .unreachable_value or ip.isUndef(tag_ip)) return null;
                const field_idx = tag_ty.enumTagFieldIndex(Value.fromInterned(tag_ip), zcu) orelse return null;
                const field_ty = union_ty.fieldType(field_idx, zcu);

                if (!field_ty.hasRuntimeBits(zcu)) {
                    return .{
                        .tag_ip = tag_ip,
                        .field_idx = field_idx,
                        .ptr_ref = target_ptr_ref,
                        .kind = .void_val,
                        .load_inst = stop_inst,
                    };
                }

                // Case 1: Single whole-field store to `struct_field_ptr*(target_ptr_ref, field_idx)`.
                if (whole_store_seen and !sub_store_seen and !any_other_ptr_store and
                    whole_store_fi == field_idx and
                    ctx.air.typeOf(whole_store_val, ip).toIntern() == field_ty.toIntern())
                {
                    return .{
                        .tag_ip = tag_ip,
                        .field_idx = field_idx,
                        .ptr_ref = target_ptr_ref,
                        .kind = .direct_val,
                        .direct_val = whole_store_val,
                        .field_ptr_inst = whole_store_fp,
                        .load_inst = stop_inst,
                    };
                }

                // Case 2: Struct payload initialized field-by-field in the same basic block.
                if (sub_store_seen and !whole_store_seen and !sub_dirty and !any_other_ptr_store and
                    sub_parent_fi == field_idx and
                    field_ty.zigTypeTag(zcu) == .@"struct" and
                    field_ty.containerLayout(zcu) != .@"packed")
                {
                    const fc = field_ty.structFieldCount(zcu);
                    if (fc >= 1 and fc <= 4) {
                        var all_ok = true;
                        var final_vals: [4]Air.Inst.Ref = @splat(.none);
                        for (0..fc) |fi| {
                            const sfty = field_ty.fieldType(fi, zcu);
                            if (field_ty.structFieldIsComptime(fi, zcu) or !sfty.hasRuntimeBits(zcu)) {
                                if (try field_ty.structFieldValueComptime(ctx.pt, fi)) |opv| {
                                    final_vals[fi] = Air.internedToRef(opv.toIntern());
                                } else {
                                    all_ok = false;
                                    break;
                                }
                            } else {
                                if ((sub_mask & (@as(u4, 1) << @intCast(fi))) == 0) {
                                    all_ok = false;
                                    break;
                                }
                                if (ctx.air.typeOf(sub_vals[fi], ip).toIntern() != sfty.toIntern()) {
                                    all_ok = false;
                                    break;
                                }
                                final_vals[fi] = sub_vals[fi];
                            }
                        }
                        if (all_ok) {
                            return .{
                                .tag_ip = tag_ip,
                                .field_idx = field_idx,
                                .ptr_ref = target_ptr_ref,
                                .kind = .struct_fields,
                                .sub_vals = final_vals,
                                .load_inst = stop_inst,
                            };
                        }
                    }
                }

                // Case 3: General fallback — load the payload field from `target_ptr_ref`.
                return .{
                    .tag_ip = tag_ip,
                    .field_idx = field_idx,
                    .ptr_ref = target_ptr_ref,
                    .kind = .load_field,
                    .field_ptr_inst = if (whole_store_seen and whole_store_fi == field_idx) whole_store_fp else null,
                    .load_inst = stop_inst,
                };
            }
            if (!isDerivedFromUnionPtr(ctx, bin.lhs, target_ptr_ref)) return null;
            any_other_ptr_store = true;
            continue;
        }
        switch (tag) {
            .store, .store_safe => {
                const bin = datas[bi].bin_op;
                if (!isDerivedFromUnionPtr(ctx, bin.lhs, target_ptr_ref)) return null;
                const dst = resolveSubst(ctx, bin.lhs);
                const val = resolveSubst(ctx, bin.rhs);
                if (dst.toIndexAllowNone()) |dst_idx| {
                    if (getStructFieldPtrInfo(ctx, dst_idx)) |sf1| {
                        if (sf1.base == target_ptr_ref) {
                            if (!whole_store_seen and !sub_store_seen) {
                                whole_store_seen = true;
                                whole_store_fi = sf1.field_idx;
                                whole_store_val = val;
                                whole_store_fp = dst_idx;
                            } else {
                                any_other_ptr_store = true;
                            }
                            continue;
                        }
                        if (sf1.base.toIndexAllowNone()) |parent_idx| {
                            if (getStructFieldPtrInfo(ctx, parent_idx)) |sf0| {
                                if (sf0.base == target_ptr_ref and sf1.field_idx < 4) {
                                    if (!sub_store_seen) {
                                        sub_store_seen = true;
                                        sub_parent_fi = sf0.field_idx;
                                    } else if (sub_parent_fi != sf0.field_idx) {
                                        sub_dirty = true;
                                    }
                                    const bit = @as(u4, 1) << @intCast(sf1.field_idx);
                                    if ((sub_mask & bit) == 0) {
                                        sub_mask |= bit;
                                        sub_vals[sf1.field_idx] = val;
                                    }
                                    continue;
                                }
                            }
                        }
                    }
                }
                any_other_ptr_store = true;
            },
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
            .ptr_elem_ptr,
            .slice_elem_ptr,
            .ptr_add,
            .ptr_sub,
            .ptr_cast,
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
            .not,
            .cmp_eq,
            .cmp_neq,
            .cmp_lt,
            .cmp_lte,
            .cmp_gt,
            .cmp_gte,
            .aggregate_init,
            .agg_field_val,
            .union_init,
            .slice,
            .slice_ptr,
            .slice_len,
            => {},
            else => return null,
        }
    }
    return null;
}

fn classifyUnionBrOperand(
    ctx: *Ctx,
    val_in: Air.Inst.Ref,
    prefix: []const Air.Inst.Index,
    union_ty: Type,
    tag_ty: Type,
    union_alloc: ?Air.Inst.Index,
) Allocator.Error!UnionBrClass {
    const zcu = ctx.pt.zcu;
    const ip = &zcu.intern_pool;

    // Pattern 3B: `block(void)` initializing `union_alloc`.
    if (union_alloc) |ua| {
        if (try findUnionInitInPrefix(ctx, prefix, null, union_ty, tag_ty, ua.toRef())) |pinit| {
            return .{ .from_ptr = pinit };
        }
        return .unclassifiable;
    }

    // Pattern 3A: `block(U)` with `br(blk, val)`.
    const val = resolveSubst(ctx, val_in);

    // Form C: interned `.@"union"` constant.
    if (val.toInterned()) |val_ip| {
        if (val_ip == .undef or val_ip == .unreachable_value or ip.isUndef(val_ip)) {
            return .unclassifiable;
        }
        switch (ip.indexToKey(val_ip)) {
            .un => |u| {
                if (u.tag == .none) return .unclassifiable;
                const field_idx = tag_ty.enumTagFieldIndex(Value.fromInterned(u.tag), zcu) orelse return .unclassifiable;
                return .{ .direct = .{
                    .tag_ip = u.tag,
                    .field_idx = field_idx,
                    .payload = Air.internedToRef(u.val),
                } };
            },
            else => return .unclassifiable,
        }
    }

    const val_idx = val.toIndexAllowNone() orelse return .unclassifiable;
    const bi = @backingInt(val_idx);
    const tag = ctx.air.instructions.items(.tag)[bi];

    // Form A: `union_init(field_index, init)`.
    if (tag == .union_init) {
        const ty_pl = ctx.air.instructions.items(.data)[bi].ty_pl;
        const ui = ctx.air.extraData(Air.UnionInit, ty_pl.payload).data;
        const tag_val = try ctx.pt.enumValueFieldIndex(tag_ty, ui.field_index);
        return .{ .direct = .{
            .tag_ip = tag_val.toIntern(),
            .field_idx = ui.field_index,
            .payload = resolveSubst(ctx, ui.init),
        } };
    }

    // Form B: `load(U, ptr)` initialized in same basic block via `set_union_tag(ptr, tag)`.
    if (tag == .load) {
        const ptr_ref = resolveSubst(ctx, ctx.air.instructions.items(.data)[bi].ty_op.operand);
        if (ptr_ref.toIndexAllowNone() != null) {
            if (try findUnionInitInPrefix(ctx, prefix, val_idx, union_ty, tag_ty, ptr_ref)) |pinit| {
                return .{ .from_ptr = pinit };
            }
        }
    }

    return .unclassifiable;
}

const UnionBrAnalysis = struct {
    unclassifiable: bool = false,
    needs_alloc_load: bool = false,
    br_count: u32 = 0,
    /// Reachable switch case indices (deduplicated, order of discovery).
    reachable_cases: [max_union_cases]u32 = undefined,
    reachable_count: usize = 0,
    /// Mapping from static `tag_ip` -> index into `reachable_cases`.
    tag_map: [max_union_cases * 2]UnionTagTarget = undefined,
    tag_count: usize = 0,

    fn recordTag(self: *UnionBrAnalysis, tag_ip: InternPool.Index, case_idx: u32) bool {
        var case_slot: ?u32 = null;
        for (self.reachable_cases[0..self.reachable_count], 0..) |c, i| {
            if (c == case_idx) {
                case_slot = @intCast(i);
                break;
            }
        }
        if (case_slot == null) {
            if (self.reachable_count >= max_union_cases) return false;
            case_slot = @intCast(self.reachable_count);
            self.reachable_cases[self.reachable_count] = case_idx;
            self.reachable_count += 1;
        }
        for (self.tag_map[0..self.tag_count]) |tm| {
            if (tm.tag_ip == tag_ip) return true;
        }
        if (self.tag_count >= self.tag_map.len) return false;
        self.tag_map[self.tag_count] = .{ .tag_ip = tag_ip, .case_slot = case_slot.? };
        self.tag_count += 1;
        return true;
    }
};

fn analyzeUnionBrsInBody(
    ctx: *Ctx,
    body: []const Air.Inst.Index,
    target_blk: Air.Inst.Index,
    union_ty: Type,
    tag_ty: Type,
    union_alloc: ?Air.Inst.Index,
    sw: Air.UnwrappedSwitch,
    out: *UnionBrAnalysis,
) Allocator.Error!void {
    const zcu = ctx.pt.zcu;
    const tags = ctx.air.instructions.items(.tag);
    const datas = ctx.air.instructions.items(.data);
    for (body, 0..) |inst, bi| {
        const raw = @backingInt(inst);
        switch (tags[raw]) {
            .br => {
                const br = datas[raw].br;
                if (br.block_inst == target_blk) {
                    out.br_count += 1;
                    const cls = try classifyUnionBrOperand(ctx, br.operand, body[0..bi], union_ty, tag_ty, union_alloc);
                    switch (cls) {
                        .direct => |d| {
                            const cidx = findSwitchCaseForTag(zcu, sw, d.tag_ip) orelse {
                                out.unclassifiable = true;
                                return;
                            };
                            if (!out.recordTag(d.tag_ip, cidx)) {
                                out.unclassifiable = true;
                                return;
                            }
                        },
                        .from_ptr => |p| {
                            if (p.kind == .load_field) out.needs_alloc_load = true;
                            const cidx = findSwitchCaseForTag(zcu, sw, p.tag_ip) orelse {
                                out.unclassifiable = true;
                                return;
                            };
                            if (!out.recordTag(p.tag_ip, cidx)) {
                                out.unclassifiable = true;
                                return;
                            }
                        },
                        .unclassifiable => {
                            out.unclassifiable = true;
                            return;
                        },
                    }
                }
            },
            .block, .loop => try analyzeUnionBrsInBody(ctx, ctx.air.unwrapBlock(inst).body, target_blk, union_ty, tag_ty, union_alloc, sw, out),
            .dbg_inline_block => try analyzeUnionBrsInBody(ctx, ctx.air.unwrapDbgBlock(inst).body, target_blk, union_ty, tag_ty, union_alloc, sw, out),
            .@"try", .try_cold => try analyzeUnionBrsInBody(ctx, ctx.air.unwrapTry(inst).else_body, target_blk, union_ty, tag_ty, union_alloc, sw, out),
            .try_ptr, .try_ptr_cold => try analyzeUnionBrsInBody(ctx, ctx.air.unwrapTryPtr(inst).else_body, target_blk, union_ty, tag_ty, union_alloc, sw, out),
            .cond_br => {
                const cb = ctx.air.unwrapCondBr(inst);
                try analyzeUnionBrsInBody(ctx, cb.then_body, target_blk, union_ty, tag_ty, union_alloc, sw, out);
                if (out.unclassifiable) return;
                try analyzeUnionBrsInBody(ctx, cb.else_body, target_blk, union_ty, tag_ty, union_alloc, sw, out);
            },
            .switch_br, .loop_switch_br => {
                const inner_sw = ctx.air.unwrapSwitch(inst);
                var it = inner_sw.iterateCases();
                while (it.next()) |case| {
                    try analyzeUnionBrsInBody(ctx, case.body, target_blk, union_ty, tag_ty, union_alloc, sw, out);
                    if (out.unclassifiable) return;
                }
                const eb = it.elseBody();
                if (eb.len > 0) try analyzeUnionBrsInBody(ctx, eb, target_blk, union_ty, tag_ty, union_alloc, sw, out);
            },
            else => {},
        }
        if (out.unclassifiable) return;
    }
}

fn countInstRefsInBody(zcu: *const Zcu, air: *Air, body: []const Air.Inst.Index, target: Air.Inst.Index) u32 {
    const RC = struct { target: Air.Inst.Index, count: u32 = 0 };
    var rc: RC = .{ .target = target };
    const tags = air.instructions.items(.tag);
    for (body) |inst| {
        air_walk.forEachOperandAir(zcu, air, inst, &rc, struct {
            fn cb(c: *RC, ref_ptr: *Air.Inst.Ref) void {
                if (ref_ptr.toIndexAllowNone()) |idx| {
                    if (idx == c.target) c.count += 1;
                }
            }
        }.cb);
        switch (tags[@backingInt(inst)]) {
            .block, .loop => rc.count += countInstRefsInBody(zcu, air, air.unwrapBlock(inst).body, target),
            .dbg_inline_block => rc.count += countInstRefsInBody(zcu, air, air.unwrapDbgBlock(inst).body, target),
            .@"try", .try_cold => rc.count += countInstRefsInBody(zcu, air, air.unwrapTry(inst).else_body, target),
            .try_ptr, .try_ptr_cold => rc.count += countInstRefsInBody(zcu, air, air.unwrapTryPtr(inst).else_body, target),
            .cond_br => {
                const cb = air.unwrapCondBr(inst);
                rc.count += countInstRefsInBody(zcu, air, cb.then_body, target);
                rc.count += countInstRefsInBody(zcu, air, cb.else_body, target);
            },
            .switch_br, .loop_switch_br => {
                const sw = air.unwrapSwitch(inst);
                var it = sw.iterateCases();
                while (it.next()) |case| rc.count += countInstRefsInBody(zcu, air, case.body, target);
                const eb = it.elseBody();
                if (eb.len > 0) rc.count += countInstRefsInBody(zcu, air, eb, target);
            },
            else => {},
        }
    }
    return rc.count;
}

fn bodyDefinesInst(air: *const Air, body: []const Air.Inst.Index, target: Air.Inst.Index) bool {
    const tags = air.instructions.items(.tag);
    for (body) |inst| {
        if (inst == target) return true;
        switch (tags[@backingInt(inst)]) {
            .block, .loop => if (bodyDefinesInst(air, air.unwrapBlock(inst).body, target)) return true,
            .dbg_inline_block => if (bodyDefinesInst(air, air.unwrapDbgBlock(inst).body, target)) return true,
            .@"try", .try_cold => if (bodyDefinesInst(air, air.unwrapTry(inst).else_body, target)) return true,
            .try_ptr, .try_ptr_cold => if (bodyDefinesInst(air, air.unwrapTryPtr(inst).else_body, target)) return true,
            .cond_br => {
                const cb = air.unwrapCondBr(inst);
                if (bodyDefinesInst(air, cb.then_body, target) or bodyDefinesInst(air, cb.else_body, target)) return true;
            },
            .switch_br, .loop_switch_br => {
                const sw = air.unwrapSwitch(inst);
                var it = sw.iterateCases();
                while (it.next()) |case| if (bodyDefinesInst(air, case.body, target)) return true;
                const eb = it.elseBody();
                if (eb.len > 0 and bodyDefinesInst(air, eb, target)) return true;
            },
            else => {},
        }
    }
    return false;
}

fn isAllocNonEscapedInBody(zcu: *const Zcu, air: *Air, body: []const Air.Inst.Index, alloc_idx: Air.Inst.Index) bool {
    const tags = air.instructions.items(.tag);
    const datas = air.instructions.items(.data);
    for (body) |inst| {
        const bi = @backingInt(inst);
        const tag = tags[bi];
        switch (tag) {
            .load => {},
            .store, .store_safe => {
                if (datas[bi].bin_op.rhs.toIndexAllowNone() == alloc_idx) return false;
            },
            .dbg_var_ptr => {},
            .block, .loop => if (!isAllocNonEscapedInBody(zcu, air, air.unwrapBlock(inst).body, alloc_idx)) return false,
            .dbg_inline_block => if (!isAllocNonEscapedInBody(zcu, air, air.unwrapDbgBlock(inst).body, alloc_idx)) return false,
            .@"try", .try_cold => {
                const tr = air.unwrapTry(inst);
                if (tr.error_union.toIndexAllowNone() == alloc_idx) return false;
                if (!isAllocNonEscapedInBody(zcu, air, tr.else_body, alloc_idx)) return false;
            },
            .try_ptr, .try_ptr_cold => {
                const tr = air.unwrapTryPtr(inst);
                if (tr.error_union_ptr.toIndexAllowNone() == alloc_idx) return false;
                if (!isAllocNonEscapedInBody(zcu, air, tr.else_body, alloc_idx)) return false;
            },
            .cond_br => {
                const cb = air.unwrapCondBr(inst);
                if (cb.condition.toIndexAllowNone() == alloc_idx) return false;
                if (!isAllocNonEscapedInBody(zcu, air, cb.then_body, alloc_idx)) return false;
                if (!isAllocNonEscapedInBody(zcu, air, cb.else_body, alloc_idx)) return false;
            },
            .switch_br, .loop_switch_br => {
                const sw = air.unwrapSwitch(inst);
                if (sw.operand.toIndexAllowNone() == alloc_idx) return false;
                var it = sw.iterateCases();
                while (it.next()) |case| {
                    if (!isAllocNonEscapedInBody(zcu, air, case.body, alloc_idx)) return false;
                }
                const eb = it.elseBody();
                if (eb.len > 0 and !isAllocNonEscapedInBody(zcu, air, eb, alloc_idx)) return false;
            },
            else => {
                const FC = struct { target: Air.Inst.Index, found: bool = false };
                var fc: FC = .{ .target = alloc_idx };
                air_walk.forEachOperandAir(zcu, air, inst, &fc, struct {
                    fn cb(c: *FC, ref_ptr: *Air.Inst.Ref) void {
                        if (ref_ptr.toIndexAllowNone() == c.target) c.found = true;
                    }
                }.cb);
                if (fc.found) return false;
            },
        }
    }
    return true;
}

/// Returns true iff `body` (inside `u_blk`) has NO external control-flow exits
/// (no `.br` targeting an outer block, no `.repeat` targeting an outer loop, no
/// `.ret`/`.ret_safe`/`.ret_load`, no `.try*`, and no `.switch_dispatch` to an outer switch).
/// Required before speculatively hoisting a `.store`/`.store_safe` from after `u_blk` to before `u_blk`.
fn blockHasNoExternalExits(air: *const Air, u_blk: Air.Inst.Index, body: []const Air.Inst.Index) bool {
    const tags = air.instructions.items(.tag);
    const datas = air.instructions.items(.data);
    var internal_blocks: [32]Air.Inst.Index = undefined;
    var n_blocks: usize = 1;
    internal_blocks[0] = u_blk;
    var internal_loops: [16]Air.Inst.Index = undefined;
    var n_loops: usize = 0;

    const Checker = struct {
        air: *const Air,
        tags: []const Air.Inst.Tag,
        datas: []const Air.Inst.Data,
        blocks: *[32]Air.Inst.Index,
        n_blocks: *usize,
        loops: *[16]Air.Inst.Index,
        n_loops: *usize,

        fn hasBlock(self: *const @This(), target: Air.Inst.Index) bool {
            for (self.blocks[0..self.n_blocks.*]) |b| {
                if (b == target) return true;
            }
            return false;
        }
        fn hasLoop(self: *const @This(), target: Air.Inst.Index) bool {
            for (self.loops[0..self.n_loops.*]) |l| {
                if (l == target) return true;
            }
            return false;
        }

        fn check(self: *@This(), sub: []const Air.Inst.Index) bool {
            for (sub) |inst| {
                const bi = @backingInt(inst);
                switch (self.tags[bi]) {
                    .ret, .ret_safe, .ret_load, .@"try", .try_cold, .try_ptr, .try_ptr_cold => return false,
                    .br => {
                        if (!self.hasBlock(self.datas[bi].br.block_inst)) return false;
                    },
                    .repeat => {
                        if (!self.hasLoop(self.datas[bi].repeat.loop_inst)) return false;
                    },
                    .switch_dispatch => {
                        if (!self.hasLoop(self.datas[bi].br.block_inst)) return false;
                    },
                    .block => {
                        const saved = self.n_blocks.*;
                        if (saved >= self.blocks.len) return false;
                        self.blocks[saved] = inst;
                        self.n_blocks.* = saved + 1;
                        defer self.n_blocks.* = saved;
                        if (!self.check(self.air.unwrapBlock(inst).body)) return false;
                    },
                    .dbg_inline_block => {
                        const saved = self.n_blocks.*;
                        if (saved >= self.blocks.len) return false;
                        self.blocks[saved] = inst;
                        self.n_blocks.* = saved + 1;
                        defer self.n_blocks.* = saved;
                        if (!self.check(self.air.unwrapDbgBlock(inst).body)) return false;
                    },
                    .loop => {
                        const saved = self.n_loops.*;
                        if (saved >= self.loops.len) return false;
                        self.loops[saved] = inst;
                        self.n_loops.* = saved + 1;
                        defer self.n_loops.* = saved;
                        if (!self.check(self.air.unwrapBlock(inst).body)) return false;
                    },
                    .cond_br => {
                        const cb = self.air.unwrapCondBr(inst);
                        if (!self.check(cb.then_body)) return false;
                        if (!self.check(cb.else_body)) return false;
                    },
                    .switch_br, .loop_switch_br => {
                        const is_lsw = self.tags[bi] == .loop_switch_br;
                        const saved = self.n_loops.*;
                        if (is_lsw) {
                            if (saved >= self.loops.len) return false;
                            self.loops[saved] = inst;
                            self.n_loops.* = saved + 1;
                        }
                        defer if (is_lsw) {
                            self.n_loops.* = saved;
                        };
                        const sw = self.air.unwrapSwitch(inst);
                        var it = sw.iterateCases();
                        while (it.next()) |case| {
                            if (!self.check(case.body)) return false;
                        }
                        const eb = it.elseBody();
                        if (eb.len > 0 and !self.check(eb)) return false;
                    },
                    else => {},
                }
            }
            return true;
        }
    };

    var chk: Checker = .{
        .air = air,
        .tags = tags,
        .datas = datas,
        .blocks = &internal_blocks,
        .n_blocks = &n_blocks,
        .loops = &internal_loops,
        .n_loops = &n_loops,
    };
    return chk.check(body);
}

fn canHoistMidBeforeBlock(
    ctx: *Ctx,
    mid: []const Air.Inst.Index,
    u_blk: Air.Inst.Index,
    u_val: Air.Inst.Index,
    union_alloc: ?Air.Inst.Index,
) bool {
    const zcu = ctx.pt.zcu;
    const tags = ctx.air.instructions.items(.tag);
    const datas = ctx.air.instructions.items(.data);
    const u_blk_body = ctx.air.unwrapBlock(u_blk).body;

    var checked_no_external_exits = false;
    for (mid) |inst| {
        const bi = @backingInt(inst);
        const tag = tags[bi];
        switch (tag) {
            .dbg_stmt, .dbg_empty_stmt => continue,
            .bit_cast,
            .int_cast,
            .trunc,
            .add_wrap,
            .sub_wrap,
            .mul_wrap,
            .bit_and,
            .bit_or,
            .xor,
            .shl,
            .shr,
            .not,
            .cmp_eq,
            .cmp_neq,
            .cmp_lt,
            .cmp_lte,
            .cmp_gt,
            .cmp_gte,
            .agg_field_val,
            .slice_ptr,
            .slice_len,
            => {},
            .load => {
                const ptr_idx = resolveSubst(ctx, datas[bi].ty_op.operand).toIndexAllowNone() orelse return false;
                if (tags[@backingInt(ptr_idx)] != .alloc) return false;
                if (union_alloc != null and ptr_idx == union_alloc.?) return false;
                if (countInstRefsInBody(zcu, ctx.air, u_blk_body, ptr_idx) > 0) return false;
                if (!isAllocNonEscapedInBody(zcu, ctx.air, ctx.air.getMainBody(), ptr_idx)) return false;
            },
            .store, .store_safe => {
                // Speculatively hoisting a store before `u_blk` is only sound if `u_blk`
                // cannot exit early to an outer scope where the stored local is still live!
                if (!checked_no_external_exits) {
                    if (!blockHasNoExternalExits(ctx.air, u_blk, u_blk_body)) return false;
                    checked_no_external_exits = true;
                }
                const ptr_idx = resolveSubst(ctx, datas[bi].bin_op.lhs).toIndexAllowNone() orelse return false;
                if (tags[@backingInt(ptr_idx)] != .alloc) return false;
                if (union_alloc != null and ptr_idx == union_alloc.?) return false;
                if (countInstRefsInBody(zcu, ctx.air, u_blk_body, ptr_idx) > 0) return false;
                if (!isAllocNonEscapedInBody(zcu, ctx.air, ctx.air.getMainBody(), ptr_idx)) return false;
            },
            else => return false,
        }

        // Ensure no operand of `inst` depends on `u_val`, `union_alloc`, or anything defined inside `u_blk`.
        const DC = struct {
            ctx: *const Ctx,
            u_blk_body: []const Air.Inst.Index,
            u_val: Air.Inst.Index,
            union_alloc: ?Air.Inst.Index,
            bad: bool = false,
        };
        var dc: DC = .{
            .ctx = ctx,
            .u_blk_body = u_blk_body,
            .u_val = u_val,
            .union_alloc = union_alloc,
        };
        air_walk.forEachOperandAir(zcu, ctx.air, inst, &dc, struct {
            fn cb(c: *DC, ref_ptr: *Air.Inst.Ref) void {
                const idx = resolveSubst(c.ctx, ref_ptr.*).toIndexAllowNone() orelse return;
                if (idx == c.u_val or (c.union_alloc != null and idx == c.union_alloc.?)) {
                    c.bad = true;
                    return;
                }
                if (bodyDefinesInst(c.ctx.air, c.u_blk_body, idx)) {
                    c.bad = true;
                }
            }
        }.cb);
        if (dc.bad) return false;
    }
    return true;
}

fn canSafelyDropDeadBranchesMulti(
    air: *const Air,
    gpa: Allocator,
    taken_bodies: []const []const Air.Inst.Index,
    dead_bodies: []const []const Air.Inst.Index,
) Allocator.Error!bool {
    var taken_targets: std.ArrayListUnmanaged(Air.Inst.Index) = .empty;
    defer taken_targets.deinit(gpa);
    for (taken_bodies) |tb| {
        try collectBranchTargets(air, gpa, tb, &taken_targets);
    }
    var local_scopes: std.ArrayListUnmanaged(Air.Inst.Index) = .empty;
    defer local_scopes.deinit(gpa);
    for (dead_bodies) |db| {
        if (try deadBranchHasUncoveredOuterTarget(air, gpa, db, &local_scopes, taken_targets.items)) {
            return false;
        }
    }
    return true;
}

fn tryRewriteTaggedUnionAt(
    ctx: *Ctx,
    body_copy: []const Air.Inst.Index,
    pos: usize,
    out_body: *std.ArrayListUnmanaged(Air.Inst.Index),
) Allocator.Error!?usize {
    const zcu = ctx.pt.zcu;
    const ip = &zcu.intern_pool;
    const tags = ctx.air.instructions.items(.tag);
    const datas = ctx.air.instructions.items(.data);

    const first_inst = body_copy[pos];
    const first_raw = @backingInt(first_inst);
    if (first_raw >= ctx.orig_inst_count) return null;

    var u_blk: Air.Inst.Index = undefined;
    var u_val: Air.Inst.Index = undefined;
    var union_alloc: ?Air.Inst.Index = null;
    var union_ty: Type = undefined;
    var tag_ty: Type = undefined;
    var allow_bit_cast: bool = false;
    var after_u_pos: usize = undefined;

    if (tags[first_raw] == .block) {
        const blk_ty = ctx.air.typeOfIndex(first_inst, ip);
        const umeta = (try getThreadableTaggedUnionMeta(ctx, blk_ty)) orelse return null;
        tag_ty = umeta.tag_ty;
        allow_bit_cast = (umeta.payload_offset == 0);
        union_ty = blk_ty;
        u_blk = first_inst;
        u_val = first_inst;
        after_u_pos = pos + 1;
    } else if (tags[first_raw] == .alloc) {
        const ptr_ty = datas[first_raw].ty;
        if (ptr_ty.zigTypeTag(zcu) != .pointer or
            ptr_ty.ptrSize(zcu) != .one or
            ptr_ty.isVolatilePtr(zcu) or
            ptr_ty.ptrAddressSpace(zcu) != .generic) return null;
        const child_ty = ptr_ty.childType(zcu);
        const umeta = (try getThreadableTaggedUnionMeta(ctx, child_ty)) orelse return null;
        tag_ty = umeta.tag_ty;
        allow_bit_cast = (umeta.payload_offset == 0);
        union_ty = child_ty;
        union_alloc = first_inst;

        const blk_pos = skipDbg(tags, body_copy, pos + 1) orelse return null;
        const blk_i = body_copy[blk_pos];
        if (@backingInt(blk_i) >= ctx.orig_inst_count or tags[@backingInt(blk_i)] != .block) return null;
        if (ctx.air.typeOfIndex(blk_i, ip).toIntern() != .void_type) return null;
        u_blk = blk_i;

        // Skip dbg stmts and any dead `load(U, union_alloc)` right after `u_blk`.
        var scan_pos = blk_pos + 1;
        var dead_loads: u32 = 0;
        while (scan_pos < body_copy.len) : (scan_pos += 1) {
            const si = body_copy[scan_pos];
            const sraw = @backingInt(si);
            const stag = tags[sraw];
            if (isDbgOnly(stag)) continue;
            if (stag == .load and sraw < ctx.orig_inst_count and ctx.use_counts[sraw] == 0 and
                resolveSubst(ctx, datas[sraw].ty_op.operand).toIndexAllowNone() == first_inst)
            {
                dead_loads += 1;
                continue;
            }
            break;
        }
        if (scan_pos >= body_copy.len) return null;
        const load_i = body_copy[scan_pos];
        const lraw = @backingInt(load_i);
        if (lraw >= ctx.orig_inst_count or tags[lraw] != .load) return null;
        if (datas[lraw].ty_op.ty.toIntern() != union_ty.toIntern()) return null;
        if (resolveSubst(ctx, datas[lraw].ty_op.operand).toIndexAllowNone() != first_inst) return null;

        // Ensure `union_alloc` is ONLY used inside `u_blk`, the skipped dead loads, and `load_i`.
        const uses_in_blk = countInstRefsInBody(zcu, ctx.air, ctx.air.unwrapBlock(u_blk).body, first_inst);
        if (ctx.use_counts[first_raw] != uses_in_blk + dead_loads + 1) return null;

        u_val = load_i;
        after_u_pos = scan_pos + 1;
    } else {
        return null;
    }

    // Find `get_union_tag(tag_ty, u_val)` within a small window after `after_u_pos`.
    var tag_pos: ?usize = null;
    {
        const limit = @min(body_copy.len, after_u_pos + 16);
        var p = after_u_pos;
        while (p < limit) : (p += 1) {
            const ci = body_copy[p];
            const craw = @backingInt(ci);
            if (craw < ctx.orig_inst_count and tags[craw] == .get_union_tag and ctx.use_counts[craw] == 1) {
                if (resolveSubst(ctx, datas[craw].ty_op.operand).toIndexAllowNone() == u_val) {
                    tag_pos = p;
                    break;
                }
            }
        }
    }
    const tpos = tag_pos orelse return null;
    const tag_inst = body_copy[tpos];

    // Verify any intervening instructions between `after_u_pos` and `tpos` can be hoisted before `u_blk`.
    const mid = body_copy[after_u_pos..tpos];
    if (mid.len > 0 and !canHoistMidBeforeBlock(ctx, mid, u_blk, u_val, union_alloc)) {
        return null;
    }

    // Find `switch_br(tag_inst, ...)` either directly at tail of `body_copy` or wrapped in `block(ResTy, { switch_br })`.
    const sw_pos = skipDbg(tags, body_copy, tpos + 1) orelse return null;
    const sw_holder = body_copy[sw_pos];
    const sw_holder_raw = @backingInt(sw_holder);
    var sw_blk: ?Air.Inst.Index = null;
    var sw_inst: Air.Inst.Index = undefined;
    if (tags[sw_holder_raw] == .switch_br and sw_pos == body_copy.len - 1) {
        sw_inst = sw_holder;
    } else if (tags[sw_holder_raw] == .block) {
        const sb_body = ctx.air.unwrapBlock(sw_holder).body;
        const inner_sw_pos = skipDbg(tags, sb_body, 0) orelse return null;
        if (inner_sw_pos != sb_body.len - 1) return null;
        const candidate_sw = sb_body[inner_sw_pos];
        if (tags[@backingInt(candidate_sw)] != .switch_br) return null;
        sw_blk = sw_holder;
        sw_inst = candidate_sw;
    } else {
        return null;
    }

    const sw = ctx.air.unwrapSwitch(sw_inst);
    if (resolveSubst(ctx, sw.operand).toIndexAllowNone() != tag_inst) return null;

    // Inspect every switch case to identify single-tag cases and count payload extracts of `u_val`.
    const total_slots = sw.cases_len + 1; // +1 for else_body
    const CaseMeta = struct {
        body: []const Air.Inst.Index,
        field_idx: ?u32 = null,
        payload_ty: InternPool.Index = .void_type,
        extract_count: u32 = 0,
    };
    const case_metas = try ctx.gpa.alloc(CaseMeta, total_slots);
    defer ctx.gpa.free(case_metas);
    for (case_metas) |*cm| cm.* = .{ .body = &.{} };

    var total_extracts: u32 = 0;
    {
        var it = sw.iterateCases();
        while (it.next()) |case| {
            var cm: CaseMeta = .{ .body = case.body };
            if (case.items.len == 1 and case.ranges.len == 0) {
                if (case.items[0].toInterned()) |item_ip| {
                    if (tag_ty.enumTagFieldIndex(Value.fromInterned(item_ip), zcu)) |fi| {
                        const fty = union_ty.fieldType(fi, zcu);
                        const fty_ip = fty.toIntern();
                        const ex = countUnionPayloadExtracts(ctx, case.body, u_val, fi, fty_ip, allow_bit_cast);
                        cm.field_idx = fi;
                        cm.extract_count = ex;
                        if (ex > 0 and fty.hasRuntimeBits(zcu)) {
                            cm.payload_ty = fty_ip;
                        }
                        total_extracts += ex;
                    }
                }
            }
            case_metas[case.idx] = cm;
        }
        case_metas[sw.cases_len] = .{ .body = it.elseBody() };
    }

    // Verify `u_val` is ONLY used by `get_union_tag` + valid single-tag payload extracts.
    if (ctx.use_counts[@backingInt(u_val)] != 1 + total_extracts) return null;

    // Classify every `br(u_blk, ...)` inside `u_blk`.
    const orig_u_blk_body = ctx.air.unwrapBlock(u_blk).body;
    var analysis: UnionBrAnalysis = .{};
    try analyzeUnionBrsInBody(ctx, orig_u_blk_body, u_blk, union_ty, tag_ty, union_alloc, sw, &analysis);
    if (analysis.unclassifiable or analysis.br_count == 0 or analysis.reachable_count == 0) return null;

    // Check if any switch case is unreachable and verify `canSafelyDropDeadBranchesMulti`.
    var taken_bodies: std.ArrayListUnmanaged([]const Air.Inst.Index) = .empty;
    defer taken_bodies.deinit(ctx.gpa);
    var dead_bodies: std.ArrayListUnmanaged([]const Air.Inst.Index) = .empty;
    defer dead_bodies.deinit(ctx.gpa);

    for (0..total_slots) |slot| {
        if (case_metas[slot].body.len == 0) continue;
        var is_reachable = false;
        for (analysis.reachable_cases[0..analysis.reachable_count]) |rc| {
            if (rc == slot) {
                is_reachable = true;
                break;
            }
        }
        if (is_reachable) {
            try taken_bodies.append(ctx.gpa, case_metas[slot].body);
        } else {
            try dead_bodies.append(ctx.gpa, case_metas[slot].body);
        }
    }
    if (dead_bodies.items.len > 0) {
        if (ctx.br_rewrites.items.len > 0 or ctx.union_br_rewrites.items.len > 0) return null;
        if (!(try canSafelyDropDeadBranchesMulti(ctx.air, ctx.gpa, taken_bodies.items, dead_bodies.items))) {
            return null;
        }
    }

    // Snapshot all bodies before mutating `air.extra`.
    const u_blk_copy = try ctx.gpa.dupe(Air.Inst.Index, orig_u_blk_body);
    defer ctx.gpa.free(u_blk_copy);

    const k = analysis.reachable_count;
    const saved_case_bodies = try ctx.gpa.alloc([]Air.Inst.Index, k);
    var saved_k: usize = 0;
    defer {
        for (saved_case_bodies[0..saved_k]) |sb| ctx.gpa.free(sb);
        ctx.gpa.free(saved_case_bodies);
    }
    for (0..k) |r| {
        const cidx = analysis.reachable_cases[r];
        saved_case_bodies[r] = try ctx.gpa.dupe(Air.Inst.Index, case_metas[cidx].body);
        saved_k += 1;
    }

    // Emit hoisted `mid` instructions (with substitutions applied) BEFORE the rewritten union block.
    for (mid) |mi| {
        applySubstToInst(ctx, mi);
        try out_body.append(ctx.gpa, mi);
    }

    // For Pattern 3B, keep `union_alloc` only if at least one `br` needed a fallback `load`.
    const drop_union_alloc = (union_alloc != null and !analysis.needs_alloc_load);
    if (union_alloc) |ua| {
        if (!drop_union_alloc) {
            try out_body.append(ctx.gpa, ua);
        }
    }
    for (body_copy[tpos + 1 .. sw_pos]) |dbg_inst| {
        try out_body.append(ctx.gpa, dbg_inst);
    }

    // Create k block placeholders: blk_0 (innermost) .. blk_{k-1} (outermost).
    var targets: [max_union_cases]UnionCaseTarget = undefined;
    for (0..k) |r| {
        const cidx = analysis.reachable_cases[r];
        const pty = case_metas[cidx].payload_ty;
        const blk_r = try appendBlockPlaceholder(ctx, Type.fromInterned(pty));
        targets[r] = .{
            .case_idx = cidx,
            .target_blk = blk_r,
            .payload_ty = pty,
            .field_idx = case_metas[cidx].field_idx,
        };
    }

    // Rewrite `u_blk_copy` with active union br rewrite -> `blk_0`'s body.
    try ctx.union_br_rewrites.append(ctx.gpa, .{
        .orig_blk = u_blk,
        .union_ty = union_ty,
        .tag_ty = tag_ty,
        .union_alloc = union_alloc,
        .drop_union_alloc = drop_union_alloc,
        .cases = targets[0..k],
        .tag_map = analysis.tag_map[0..analysis.tag_count],
    });
    var new_inner: std.ArrayListUnmanaged(Air.Inst.Index) = .empty;
    defer new_inner.deinit(ctx.gpa);
    {
        defer _ = ctx.union_br_rewrites.pop();
        try rewriteBody(ctx, u_blk_copy, &new_inner);
    }
    const inner_payload = try appendBlockExtra(ctx, new_inner.items);
    ctx.air_instructions.items(.data)[@backingInt(targets[0].target_blk)].ty_pl.payload = inner_payload;
    ctx.air.instructions = ctx.air_instructions.slice();

    // Build nested blocks: blk_{r+1} = { blk_r, rewritten case r } for r = 0..k-2,
    // and final tail = { blk_{k-1}, rewritten case k-1 }.
    var tail_case_body: std.ArrayListUnmanaged(Air.Inst.Index) = .empty;
    defer tail_case_body.deinit(ctx.gpa);

    for (0..k) |r| {
        const t = targets[r];
        var pushed_rules: usize = 0;
        if (t.field_idx) |fi| {
            const fty_ip = union_ty.fieldType(fi, zcu).toIntern();
            const repl: Air.Inst.Ref = if (t.payload_ty == .void_type) .void_value else t.target_blk.toRef();
            try ctx.unwrap_rules.append(ctx.gpa, .{
                .blk = u_val,
                .unwrap_tag = .agg_field_val,
                .expected_ty = fty_ip,
                .field_index = fi,
                .replacement = repl,
            });
            pushed_rules += 1;
            if (allow_bit_cast) {
                try ctx.unwrap_rules.append(ctx.gpa, .{
                    .blk = u_val,
                    .unwrap_tag = .bit_cast,
                    .expected_ty = fty_ip,
                    .replacement = repl,
                });
                pushed_rules += 1;
            }
        }
        var new_case: std.ArrayListUnmanaged(Air.Inst.Index) = .empty;
        defer new_case.deinit(ctx.gpa);
        {
            defer {
                var p: usize = 0;
                while (p < pushed_rules) : (p += 1) _ = ctx.unwrap_rules.pop();
            }
            try rewriteBody(ctx, saved_case_bodies[r], &new_case);
        }

        if (r + 1 < k) {
            var next_blk_body: std.ArrayListUnmanaged(Air.Inst.Index) = .empty;
            defer next_blk_body.deinit(ctx.gpa);
            try next_blk_body.ensureTotalCapacity(ctx.gpa, 1 + new_case.items.len);
            next_blk_body.appendAssumeCapacity(t.target_blk);
            next_blk_body.appendSliceAssumeCapacity(new_case.items);
            const next_payload = try appendBlockExtra(ctx, next_blk_body.items);
            ctx.air_instructions.items(.data)[@backingInt(targets[r + 1].target_blk)].ty_pl.payload = next_payload;
            ctx.air.instructions = ctx.air_instructions.slice();
        } else {
            try tail_case_body.ensureTotalCapacity(ctx.gpa, 1 + new_case.items.len);
            tail_case_body.appendAssumeCapacity(t.target_blk);
            tail_case_body.appendSliceAssumeCapacity(new_case.items);
        }
    }

    ctx.changed = true;
    if (sw_blk) |sb| {
        const sb_payload = try appendBlockExtra(ctx, tail_case_body.items);
        ctx.air_instructions.items(.data)[@backingInt(sb)].ty_pl.payload = sb_payload;
        ctx.air.instructions = ctx.air_instructions.slice();
        try out_body.append(ctx.gpa, sb);
        return sw_pos + 1;
    } else {
        try out_body.appendSlice(ctx.gpa, tail_case_body.items);
        return body_copy.len;
    }
}

fn findActiveUnionBrRewrite(ctx: *const Ctx, target: Air.Inst.Index) ?ActiveUnionBrRewrite {
    var i = ctx.union_br_rewrites.items.len;
    while (i > 0) {
        i -= 1;
        if (ctx.union_br_rewrites.items[i].orig_blk == target) return ctx.union_br_rewrites.items[i];
    }
    return null;
}

fn findRootAlloc(ctx: *const Ctx, ref_in: Air.Inst.Ref) ?Air.Inst.Index {
    const tags = ctx.air.instructions.items(.tag);
    const datas = ctx.air.instructions.items(.data);
    var cur = resolveSubst(ctx, ref_in);
    var steps: u32 = 0;
    while (steps < 12) : (steps += 1) {
        const idx = cur.toIndexAllowNone() orelse return null;
        const bi = @backingInt(idx);
        switch (tags[bi]) {
            .alloc => return idx,
            .struct_field_ptr_index_0,
            .struct_field_ptr_index_1,
            .struct_field_ptr_index_2,
            .struct_field_ptr_index_3,
            .optional_payload_ptr,
            .optional_payload_ptr_set,
            .unwrap_errunion_payload_ptr,
            .errunion_payload_ptr_set,
            .ptr_cast,
            => cur = resolveSubst(ctx, datas[bi].ty_op.operand),
            .struct_field_ptr => {
                const sf = ctx.air.extraData(Air.StructField, datas[bi].ty_pl.payload).data;
                cur = resolveSubst(ctx, sf.struct_operand);
            },
            else => return null,
        }
    }
    return null;
}

fn stripDeadUnionInitFromOutBody(
    ctx: *const Ctx,
    out_body: *std.ArrayListUnmanaged(Air.Inst.Index),
    root_alloc: Air.Inst.Index,
    known_dead_externally: bool,
) void {
    const tags = ctx.air.instructions.items(.tag);
    const datas = ctx.air.instructions.items(.data);
    const root_ref = root_alloc.toRef();

    if (!known_dead_externally) {
        // Verify `root_alloc` is defined in `out_body` and all its uses in `ctx.use_counts`
        // are dead local union-init instructions inside `out_body`.
        const rbi = @backingInt(root_alloc);
        if (rbi >= ctx.orig_inst_count) return;
        var found_alloc = false;
        var local_root_uses: u32 = 0;
        for (out_body.items) |inst| {
            if (inst == root_alloc) {
                found_alloc = true;
                continue;
            }
            if (!found_alloc) continue;
            const bi = @backingInt(inst);
            const tag = tags[bi];
            switch (tag) {
                .optional_payload_ptr_set,
                .errunion_payload_ptr_set,
                .struct_field_ptr_index_0,
                .struct_field_ptr_index_1,
                .struct_field_ptr_index_2,
                .struct_field_ptr_index_3,
                .ptr_cast,
                => {
                    if (resolveSubst(ctx, datas[bi].ty_op.operand) == root_ref) local_root_uses += 1;
                },
                .struct_field_ptr => {
                    const sf = ctx.air.extraData(Air.StructField, datas[bi].ty_pl.payload).data;
                    if (resolveSubst(ctx, sf.struct_operand) == root_ref) local_root_uses += 1;
                },
                .set_union_tag, .store, .store_safe => {
                    if (resolveSubst(ctx, datas[bi].bin_op.lhs) == root_ref) local_root_uses += 1;
                },
                .load => {
                    if (resolveSubst(ctx, datas[bi].ty_op.operand) == root_ref) {
                        if (bi < ctx.orig_inst_count and ctx.use_counts[bi] <= 1) {
                            local_root_uses += 1;
                        } else return;
                    }
                },
                else => {},
            }
        }
        if (!found_alloc or local_root_uses != ctx.use_counts[rbi]) return;
    }

    var write_i: usize = 0;
    for (out_body.items) |inst| {
        const bi = @backingInt(inst);
        const tag = tags[bi];
        const is_dead = blk: {
            if (inst == root_alloc) break :blk true;
            switch (tag) {
                .optional_payload_ptr_set,
                .errunion_payload_ptr_set,
                .struct_field_ptr_index_0,
                .struct_field_ptr_index_1,
                .struct_field_ptr_index_2,
                .struct_field_ptr_index_3,
                .ptr_cast,
                => break :blk isDerivedFromUnionPtr(ctx, datas[bi].ty_op.operand, root_ref),
                .struct_field_ptr => {
                    const sf = ctx.air.extraData(Air.StructField, datas[bi].ty_pl.payload).data;
                    break :blk isDerivedFromUnionPtr(ctx, sf.struct_operand, root_ref);
                },
                .set_union_tag, .store, .store_safe => break :blk isDerivedFromUnionPtr(ctx, datas[bi].bin_op.lhs, root_ref),
                .load => break :blk isDerivedFromUnionPtr(ctx, datas[bi].ty_op.operand, root_ref),
                else => break :blk false,
            }
        };
        if (!is_dead) {
            out_body.items[write_i] = inst;
            write_i += 1;
        }
    }
    out_body.shrinkRetainingCapacity(write_i);
}

fn rewriteUnionBrInst(
    ctx: *Ctx,
    br_operand: Air.Inst.Ref,
    urw: ActiveUnionBrRewrite,
    out_body: *std.ArrayListUnmanaged(Air.Inst.Index),
) Allocator.Error!void {
    const zcu = ctx.pt.zcu;
    const cls = try classifyUnionBrOperand(ctx, br_operand, out_body.items, urw.union_ty, urw.tag_ty, urw.union_alloc);

    const tag_ip: InternPool.Index = switch (cls) {
        .direct => |d| d.tag_ip,
        .from_ptr => |p| p.tag_ip,
        .unclassifiable => unreachable,
    };

    var target_case: UnionCaseTarget = undefined;
    var found = false;
    for (urw.tag_map) |tm| {
        if (tm.tag_ip == tag_ip) {
            target_case = urw.cases[tm.case_slot];
            found = true;
            break;
        }
    }
    std.debug.assert(found);

    const payload_ref: Air.Inst.Ref = blk: {
        if (target_case.payload_ty == .void_type) {
            // Even when payload is void/unused, strip dead local union init if safe.
            if (cls == .from_ptr) {
                if (urw.drop_union_alloc) {
                    stripDeadUnionInitFromOutBody(ctx, out_body, urw.union_alloc.?, true);
                } else if (findRootAlloc(ctx, cls.from_ptr.ptr_ref)) |ra| {
                    stripDeadUnionInitFromOutBody(ctx, out_body, ra, false);
                }
            }
            break :blk .void_value;
        }
        switch (cls) {
            .direct => |d| break :blk d.payload,
            .from_ptr => |p| switch (p.kind) {
                .void_val => break :blk .void_value,
                .direct_val => {
                    if (urw.drop_union_alloc) {
                        stripDeadUnionInitFromOutBody(ctx, out_body, urw.union_alloc.?, true);
                    } else if (findRootAlloc(ctx, p.ptr_ref)) |ra| {
                        stripDeadUnionInitFromOutBody(ctx, out_body, ra, false);
                    }
                    break :blk p.direct_val;
                },
                .struct_fields => {
                    if (urw.drop_union_alloc) {
                        stripDeadUnionInitFromOutBody(ctx, out_body, urw.union_alloc.?, true);
                    } else if (findRootAlloc(ctx, p.ptr_ref)) |ra| {
                        stripDeadUnionInitFromOutBody(ctx, out_body, ra, false);
                    }
                    const field_ty = Type.fromInterned(target_case.payload_ty);
                    const fc = field_ty.structFieldCount(zcu);
                    const payload: u32 = @intCast(ctx.air.extra.items.len);
                    try ctx.air.extra.ensureUnusedCapacity(ctx.gpa, fc);
                    for (0..fc) |fi| {
                        ctx.air.extra.appendAssumeCapacity(@backingInt(p.sub_vals[fi]));
                    }
                    const agg: Air.Inst.Index = @fromBackingInt(@as(u32, @intCast(ctx.air_instructions.len)));
                    try ctx.air_instructions.append(ctx.gpa, .{
                        .tag = .aggregate_init,
                        .data = .{ .ty_pl = .{ .ty = field_ty, .payload = payload } },
                    });
                    ctx.air.instructions = ctx.air_instructions.slice();
                    try out_body.append(ctx.gpa, agg);
                    break :blk agg.toRef();
                },
                .load_field => {
                    const field_ty = Type.fromInterned(target_case.payload_ty);
                    const fp: Air.Inst.Index = if (p.field_ptr_inst) |existing_fp| existing_fp else fp_blk: {
                        const field_ptr_ty = try ctx.pt.ptrType(.{
                            .child = target_case.payload_ty,
                            .flags = .{ .size = .one },
                        });
                        const fp_inst: Air.Inst.Index = switch (p.field_idx) {
                            0 => try appendTyOpInst(ctx, .struct_field_ptr_index_0, field_ptr_ty.toIntern(), p.ptr_ref),
                            1 => try appendTyOpInst(ctx, .struct_field_ptr_index_1, field_ptr_ty.toIntern(), p.ptr_ref),
                            2 => try appendTyOpInst(ctx, .struct_field_ptr_index_2, field_ptr_ty.toIntern(), p.ptr_ref),
                            3 => try appendTyOpInst(ctx, .struct_field_ptr_index_3, field_ptr_ty.toIntern(), p.ptr_ref),
                            else => other_fp: {
                                const pl: u32 = @intCast(ctx.air.extra.items.len);
                                try ctx.air.extra.appendSlice(ctx.gpa, &.{ @backingInt(p.ptr_ref), p.field_idx });
                                const idx: Air.Inst.Index = @fromBackingInt(@as(u32, @intCast(ctx.air_instructions.len)));
                                try ctx.air_instructions.append(ctx.gpa, .{
                                    .tag = .struct_field_ptr,
                                    .data = .{ .ty_pl = .{ .ty = field_ptr_ty, .payload = pl } },
                                });
                                ctx.air.instructions = ctx.air_instructions.slice();
                                break :other_fp idx;
                            },
                        };
                        try out_body.append(ctx.gpa, fp_inst);
                        break :fp_blk fp_inst;
                    };
                    const load_inst = try appendTyOpInst(ctx, .load, field_ty.toIntern(), fp.toRef());
                    try out_body.append(ctx.gpa, load_inst);
                    break :blk load_inst.toRef();
                },
            },
            .unclassifiable => unreachable,
        }
    };

    const new_br = try appendBrInst(ctx, target_case.target_blk, payload_ref);
    try out_body.append(ctx.gpa, new_br);
}
