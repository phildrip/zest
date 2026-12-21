//! Scalar Replacement of Aggregates (SROA) for ZestOpt.
//!
//! Splits non-escaped local struct/tuple `.alloc(*S)` instructions into independent
//! per-field `.alloc(*FieldTy)` instructions. This enables:
//! 1. `dataflow.zig` to forward, CSE, and DSE each field independently.
//! 2. `x86_64` Tier 2 `analyzePinnedRegs` to pin hot scalar fields (e.g.
//!    `HashMapUnmanaged.metadata`, `HashMapUnmanaged.size`, `Iterator.index`,
//!    `Lexer.pos`) into callee-saved registers `r12..r15`.
//! 3. Elimination of 16-byte `vmovdqu` whole-struct stack copies.

const std = @import("std");
const assert = std.debug.assert;
const Allocator = std.mem.Allocator;

const Air = @import("../Air.zig");
const InternPool = @import("../InternPool.zig");
const Type = @import("../Type.zig");
const Zcu = @import("../Zcu.zig");

const air_walk = @import("air_walk.zig");
const fold = @import("fold.zig");

pub const max_sroa_fields: usize = 8;
const max_sroa_rounds: u32 = 4;

/// Offset/length descriptor for a slice inside `air.extra.items`.
/// Because `air.extra` is append-only during rewrite passes, `(start, len)` pairs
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
    /// Offset/length inside the caller's contiguous `case_insts_buf` when `body_changed` is true.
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

const FieldPtrInfo = struct {
    alloc: Air.Inst.Index,
    field_idx: u32,
    res_ty: Type,
};

const CandidateInfo = struct {
    struct_ty: Type,
    field_count: u32,
    is_array: bool = false,
    has_field_ptr_use: bool = false,
    has_large_field: bool = false,
    has_whole_load: bool = false,
    has_non_agg_whole_store: bool = false,
    field_tys: [max_sroa_fields]Type = undefined,
    field_has_bits: [max_sroa_fields]bool = @splat(false),
    field_needs_alloc: [max_sroa_fields]bool = @splat(false),
    field_max_align: [max_sroa_fields]InternPool.Alignment = @splat(.none),
    field_opv_ref: [max_sroa_fields]Air.Inst.Ref = @splat(.none),
    /// Populated once the candidate survives escape analysis:
    field_allocs: [max_sroa_fields]?Air.Inst.Index = @splat(null),
    field_ptr_tys: [max_sroa_fields]Type = undefined,
};

const SroaCtx = struct {
    pt: Zcu.PerThread,
    gpa: Allocator,
    air: *Air,
    air_instructions: std.MultiArrayList(Air.Inst),
    strip_dbg_locals: bool,
    orig_inst_count: usize,

    eligible: std.DynamicBitSetUnmanaged,
    candidates: std.AutoHashMapUnmanaged(Air.Inst.Index, CandidateInfo),
    /// Maps a `ptr_cast` alias of a candidate struct `.alloc` to its base `.alloc`.
    alias_of: std.AutoHashMapUnmanaged(Air.Inst.Index, Air.Inst.Index),
    /// Maps a direct `struct_field_ptr*` on a candidate struct `.alloc` (or alias) to its info.
    field_ptr_info: std.AutoHashMapUnmanaged(Air.Inst.Index, FieldPtrInfo),
    /// Maps any non-escaping derived pointer from a candidate `.alloc` (field ptrs, nested field
    /// ptrs, slice ptr/len ptrs, array elem ptrs, optional/errunion payload ptrs, const ptr_casts)
    /// to its root candidate `.alloc`.
    derived_of: std.AutoHashMapUnmanaged(Air.Inst.Index, Air.Inst.Index),
    /// Replacement map for rewritten instructions (direct `struct_field_ptr*` and whole-struct `.load`).
    repl: []Air.Inst.Ref,
    repl_count: u32 = 0,
    body_scratch: std.ArrayListUnmanaged(Air.Inst.Index) = .empty,

    fn markIneligible(ctx: *SroaCtx, ref: Air.Inst.Ref) void {
        const idx = ref.toIndexAllowNone() orelse return;
        const bi = @backingInt(idx);
        if (bi < ctx.orig_inst_count) {
            ctx.eligible.unset(bi);
        }
        if (ctx.alias_of.count() != 0) {
            if (ctx.alias_of.get(idx)) |alloc_idx| {
                ctx.eligible.unset(@backingInt(alloc_idx));
            }
        }
        if (ctx.derived_of.count() != 0) {
            if (ctx.derived_of.get(idx)) |alloc_idx| {
                ctx.eligible.unset(@backingInt(alloc_idx));
            }
        }
    }

    fn resolveCandidateBase(ctx: *const SroaCtx, ref: Air.Inst.Ref) ?Air.Inst.Index {
        const idx = ref.toIndexAllowNone() orelse return null;
        if (@backingInt(idx) < ctx.orig_inst_count and ctx.eligible.isSet(@backingInt(idx))) {
            return idx;
        }
        if (ctx.alias_of.count() != 0) {
            if (ctx.alias_of.get(idx)) |alloc_idx| {
                if (ctx.eligible.isSet(@backingInt(alloc_idx))) return alloc_idx;
            }
        }
        return null;
    }

    fn resolveDerivedBase(ctx: *const SroaCtx, ref: Air.Inst.Ref) ?Air.Inst.Index {
        if (ctx.derived_of.count() == 0) return null;
        const idx = ref.toIndexAllowNone() orelse return null;
        if (ctx.derived_of.get(idx)) |alloc_idx| {
            if (ctx.eligible.isSet(@backingInt(alloc_idx))) return alloc_idx;
        }
        return null;
    }

    fn resolveRepl(ctx: *const SroaCtx, ref: Air.Inst.Ref) Air.Inst.Ref {
        var cur = ref;
        var steps: u32 = 0;
        while (steps < 16) : (steps += 1) {
            const idx = cur.toIndexAllowNone() orelse return cur;
            const bi = @backingInt(idx);
            if (bi >= ctx.repl.len) return cur;
            const next = ctx.repl[bi];
            if (next == .none) return cur;
            cur = next;
        }
        return cur;
    }

    fn appendInst(ctx: *SroaCtx, tag: Air.Inst.Tag, data: Air.Inst.Data) Allocator.Error!Air.Inst.Index {
        const idx: Air.Inst.Index = @fromBackingInt(@as(u32, @intCast(ctx.air_instructions.len)));
        try ctx.air_instructions.append(ctx.gpa, .{ .tag = tag, .data = data });
        ctx.air.instructions = ctx.air_instructions.slice();
        return idx;
    }

    fn appendBlockExtra(ctx: *SroaCtx, body: []const Air.Inst.Index) Allocator.Error!u32 {
        const start: u32 = @intCast(ctx.air.extra.items.len);
        try ctx.air.extra.ensureUnusedCapacity(ctx.gpa, 1 + body.len);
        ctx.air.extra.appendAssumeCapacity(@intCast(body.len));
        ctx.air.extra.appendSliceAssumeCapacity(@ptrCast(body));
        return start;
    }
};

pub fn runSroaPass(
    pt: Zcu.PerThread,
    air: *Air,
    opt_mode: std.builtin.OptimizeMode,
) Allocator.Error!bool {
    const gpa = pt.zcu.gpa;
    var union_cache: std.AutoHashMapUnmanaged(InternPool.Index, ?UnionMeta) = .empty;
    defer union_cache.deinit(gpa);
    var any_changed = false;
    var round: u32 = 0;
    while (round < max_sroa_rounds) : (round += 1) {
        const sroa_changed = try runSroaRound(pt, air, opt_mode);
        const blk_changed = try scalarizeStructBlocks(pt, air, opt_mode);
        const union_load_changed = try lowerUnionFieldLoads(pt, air, opt_mode, &union_cache);
        const load_changed = try lowerStructFieldLoads(pt, air, opt_mode);
        if (!sroa_changed and !blk_changed and !union_load_changed and !load_changed) break;
        any_changed = true;
    }
    return any_changed;
}

fn runSroaRound(
    pt: Zcu.PerThread,
    air: *Air,
    opt_mode: std.builtin.OptimizeMode,
) Allocator.Error!bool {
    const zcu = pt.zcu;
    const gpa = zcu.gpa;
    const inst_count = air.instructions.len;
    if (inst_count == 0) return false;

    var eligible = try std.DynamicBitSetUnmanaged.initEmpty(gpa, inst_count);
    defer eligible.deinit(gpa);

    const repl = try gpa.alloc(Air.Inst.Ref, inst_count);
    defer gpa.free(repl);
    @memset(repl, .none);

    var ctx: SroaCtx = .{
        .pt = pt,
        .gpa = gpa,
        .air = air,
        .air_instructions = air.instructions.toMultiArrayList(),
        .strip_dbg_locals = (opt_mode != .debug),
        .orig_inst_count = inst_count,
        .eligible = eligible,
        .candidates = .empty,
        .alias_of = .empty,
        .field_ptr_info = .empty,
        .derived_of = .empty,
        .repl = repl,
    };
    defer {
        air.instructions = ctx.air_instructions.slice();
        ctx.candidates.deinit(gpa);
        ctx.alias_of.deinit(gpa);
        ctx.field_ptr_info.deinit(gpa);
        ctx.derived_of.deinit(gpa);
        ctx.body_scratch.deinit(gpa);
    }

    // Step 1 & 2: Walk all reachable bodies to collect candidate struct/tuple `.alloc(*S)`
    // instructions, verify non-escape of each candidate and its derived pointers, and
    // record field-pointer info and alignments.
    try scanBody(&ctx, air.getMainBody());

    // Step 3: Filter out candidates that have no `struct_field_ptr*` uses (whole-struct-only
    // allocs are already promoted cleanly by `dataflow.zig` without `aggregate_init` overhead)
    // and count surviving candidates.
    var surviving: usize = 0;
    {
        var it = ctx.candidates.iterator();
        while (it.next()) |entry| {
            const bi = @backingInt(entry.key_ptr.*);
            if (!ctx.eligible.isSet(bi)) continue;
            const info = entry.value_ptr;
            if (!info.has_field_ptr_use) {
                ctx.eligible.unset(bi);
                continue;
            }
            if (info.is_array or info.has_whole_load) {
                for (0..info.field_count) |fi| {
                    if (info.field_has_bits[fi]) info.field_needs_alloc[fi] = true;
                }
            }
            surviving += 1;
        }
    }
    if (surviving == 0) return false;

    // Step 4: Pre-create per-field `.alloc(*FieldTy)` instructions for each surviving candidate.
    {
        var it = ctx.candidates.iterator();
        while (it.next()) |entry| {
            const alloc_idx = entry.key_ptr.*;
            if (!ctx.eligible.isSet(@backingInt(alloc_idx))) continue;
            const info = entry.value_ptr;

            for (0..info.field_count) |fi| {
                if (!info.field_needs_alloc[fi]) continue;
                const field_ty = info.field_tys[fi];
                const nat_align = field_ty.abiAlignment(zcu);
                const req_align = nat_align.max(info.field_max_align[fi]);
                const ptr_align: InternPool.Alignment = if (req_align == nat_align) .none else req_align;
                const field_ptr_ty = try pt.ptrType(.{
                    .child = field_ty.toIntern(),
                    .flags = .{ .size = .one, .alignment = ptr_align },
                });
                const fa = try ctx.appendInst(.alloc, .{ .ty = field_ptr_ty });
                info.field_allocs[fi] = fa;
                info.field_ptr_tys[fi] = field_ptr_ty;
            }
        }
    }

    // Step 5: Rewrite all bodies top-down (splicing field allocs, rewriting struct_field_ptr*,
    // splitting whole-struct loads/stores, removing dead aliases/dbg_var_ptr, rewriting operands).
    try rewriteMainBody(&ctx);

    return true;
}

fn isSmallSroaArray(zcu: *const Zcu, ty: Type) bool {
    if (ty.zigTypeTag(zcu) != .array) return false;
    if (ty.sentinel(zcu) != null) return false;
    const len = ty.arrayLen(zcu);
    if (len < 1 or len > 4) return false;
    const elem_ty = ty.childType(zcu);
    if (!elem_ty.hasRuntimeBits(zcu)) return false;
    return elem_ty.abiSize(zcu) <= 8;
}

fn getConstArrayIndex(zcu: *const Zcu, ref: Air.Inst.Ref, len: u32) ?u32 {
    const ip = &zcu.intern_pool;
    const ip_idx = ref.toInterned() orelse return null;
    return switch (ip.indexToKey(ip_idx)) {
        .int => |int| switch (int.storage) {
            .u64 => |v| if (v < len) @intCast(v) else null,
            .i64 => |v| if (v >= 0 and v < len) @intCast(v) else null,
            else => null,
        },
        else => null,
    };
}

fn tryRegisterCandidate(ctx: *SroaCtx, alloc_idx: Air.Inst.Index) Allocator.Error!void {
    const pt = ctx.pt;
    const zcu = pt.zcu;
    const i = @backingInt(alloc_idx);
    const ptr_ty = ctx.air.instructions.items(.data)[i].ty;
    if (ptr_ty.zigTypeTag(zcu) != .pointer) return;
    if (ptr_ty.ptrSize(zcu) != .one) return;
    if (ptr_ty.isVolatilePtr(zcu)) return;
    if (ptr_ty.ptrAddressSpace(zcu) != .generic) return;

    const child_ty = ptr_ty.childType(zcu);

    // Small constant-indexed array SROA: `[N]ElemTy` with `1 <= N <= 4` and `ElemTy <= 8B`.
    if (isSmallSroaArray(zcu, child_ty)) {
        const len: u32 = @intCast(child_ty.arrayLen(zcu));
        const elem_ty = child_ty.childType(zcu);
        var info: CandidateInfo = .{
            .struct_ty = child_ty,
            .field_count = len,
            .is_array = true,
        };
        for (0..len) |fi| {
            info.field_tys[fi] = elem_ty;
            info.field_has_bits[fi] = true;
            info.field_needs_alloc[fi] = true;
            info.field_max_align[fi] = .none;
        }
        ctx.eligible.set(i);
        try ctx.candidates.put(ctx.gpa, alloc_idx, info);
        return;
    }

    const struct_ty = child_ty;
    if (struct_ty.zigTypeTag(zcu) != .@"struct") return;
    if (struct_ty.containerLayout(zcu) == .@"packed") return;
    if (!struct_ty.hasRuntimeBits(zcu)) return;

    const field_count = struct_ty.structFieldCount(zcu);
    if (field_count == 0 or field_count > max_sroa_fields) return;

    var info: CandidateInfo = .{
        .struct_ty = struct_ty,
        .field_count = field_count,
    };
    var has_runtime_field = false;
    for (0..field_count) |fi| {
        const field_ty = struct_ty.fieldType(fi, zcu);
        info.field_tys[fi] = field_ty;
        const is_comptime = struct_ty.structFieldIsComptime(fi, zcu);
        if (is_comptime or !field_ty.hasRuntimeBits(zcu)) {
            const opv = (try struct_ty.structFieldValueComptime(pt, fi)) orelse return;
            info.field_has_bits[fi] = false;
            info.field_needs_alloc[fi] = false;
            info.field_opv_ref[fi] = Air.internedToRef(opv.toIntern());
        } else {
            // Allow small scalar/pointer arrays (`1 <= N <= 4`, elem <= 8B, e.g. `MultiArrayList.Slice.ptrs`)
            // so the next SROA round splits them into independent scalar element allocs.
            // Allow larger aggregate/array fields (<= 64B, e.g. `Wyhash.buf: [48]u8`) only when the
            // struct is never whole-struct loaded and only whole-struct stored from aggregate_init/const
            // (so unused large fields like `buf = undefined` are eliminated completely!).
            if (!isSmallSroaArray(zcu, field_ty)) {
                const fsize = field_ty.abiSize(zcu);
                if (fsize > 64) return;
                if (fsize > 16 or (field_ty.zigTypeTag(zcu) == .array and fsize > 8)) {
                    info.has_large_field = true;
                }
            }
            has_runtime_field = true;
            info.field_has_bits[fi] = true;
            info.field_needs_alloc[fi] = false;
            info.field_max_align[fi] = struct_ty.explicitFieldAlignment(fi, zcu);
        }
    }
    if (!has_runtime_field) return;

    ctx.eligible.set(i);
    try ctx.candidates.put(ctx.gpa, alloc_idx, info);
}

/// Returns true if `ptr_cast(dst_ty, src_ref)` on a pointer derived from a single split
/// field/element of `info` is guaranteed to remain strictly within that standalone split
/// field/element `.alloc` (never widening into sibling fields/elements, never forging a
/// many/C pointer across a contiguous array or `extern` struct, and never assuming stricter
/// alignment than `src_ref` already carries).
fn isDerivedPtrCastSafe(
    zcu: *Zcu,
    air: *const Air,
    src_ref: Air.Inst.Ref,
    dst_ty: Type,
    info: CandidateInfo,
) bool {
    const ip = &zcu.intern_pool;
    const src_ty = air.typeOf(src_ref, ip);
    if (src_ty.zigTypeTag(zcu) != .pointer) return false;

    const src_info = src_ty.ptrInfo(zcu);
    const dst_info = dst_ty.ptrInfo(zcu);
    const src_child = src_ty.childType(zcu);
    const dst_child = dst_ty.childType(zcu);
    // Guard opaque, zero-sized, and SPIR-V pointees before calling `ptrAlignment`/`abiSize`:
    // `abiSize` hits `unreachable` on `.anyopaque`/`.opaque_type`/`.spirv_type`, and
    // size-erased pointees (like `*anyopaque` or `*void`) cannot bound downstream casts safely.
    if (src_info.packed_offset.host_size == 0) {
        if (!src_child.hasRuntimeBits(zcu) or ip.indexToKey(src_child.toIntern()) == .spirv_type) return false;
    }
    if (dst_info.packed_offset.host_size == 0) {
        if (!dst_child.hasRuntimeBits(zcu) or ip.indexToKey(dst_child.toIntern()) == .spirv_type) return false;
    }
    if (dst_ty.ptrAlignment(zcu).compare(.gt, src_ty.ptrAlignment(zcu))) return false;

    const is_auto_struct = !info.is_array and info.struct_ty.containerLayout(zcu) == .auto;
    const src_size = src_ty.ptrSize(zcu);
    const dst_size = dst_ty.ptrSize(zcu);
    const src_bytes: u64 = if (src_info.packed_offset.host_size != 0)
        src_info.packed_offset.host_size
    else
        src_child.abiSize(zcu);
    const dst_bytes: u64 = if (dst_info.packed_offset.host_size != 0)
        dst_info.packed_offset.host_size
    else
        dst_child.abiSize(zcu);

    return switch (dst_size) {
        .one => switch (src_size) {
            .one => dst_bytes <= src_bytes,
            .many, .c => is_auto_struct and dst_bytes <= src_bytes,
            .slice => false,
        },
        .many, .c => blk: {
            // Arrays and `extern` structs have guaranteed contiguous sibling layout, so
            // casting an element/field pointer to a many/C pointer allows legal pointer
            // arithmetic into sibling elements/fields (which SROA would break).
            if (!is_auto_struct) break :blk false;
            break :blk switch (src_size) {
                .one => src_ty.childType(zcu).zigTypeTag(zcu) == .array and dst_bytes <= src_bytes,
                .many, .c => dst_bytes <= src_bytes,
                .slice => false,
            };
        },
        .slice => false,
    };
}

fn scanBody(ctx: *SroaCtx, body: []const Air.Inst.Index) Allocator.Error!void {
    const zcu = ctx.pt.zcu;
    const ip = &zcu.intern_pool;
    const tags = ctx.air.instructions.items(.tag);
    const datas = ctx.air.instructions.items(.data);

    for (body) |inst| {
        const tag = tags[@backingInt(inst)];
        switch (tag) {
            .alloc => {
                try tryRegisterCandidate(ctx, inst);
            },
            .store, .store_safe => {
                const bin = datas[@backingInt(inst)].bin_op;
                // Stored value always escapes.
                ctx.markIneligible(bin.rhs);
                // Destination pointer is non-escaping if it is a candidate alloc, alias, or derived ptr.
                if (ctx.resolveCandidateBase(bin.lhs)) |alloc_idx| {
                    const info = ctx.candidates.getPtr(alloc_idx).?;
                    const is_agg_or_const = if (bin.rhs.toIndexAllowNone()) |rhs_idx|
                        tags[@backingInt(rhs_idx)] == .aggregate_init
                    else if (bin.rhs.toInterned()) |val_ip|
                        ip.isUndef(val_ip) or switch (ip.indexToKey(val_ip)) {
                            .aggregate => |agg| agg.storage != .bytes,
                            else => false,
                        }
                    else
                        false;
                    if (!is_agg_or_const) info.has_non_agg_whole_store = true;
                    continue;
                }
                if (ctx.resolveDerivedBase(bin.lhs) != null) {
                    continue;
                }
                ctx.markIneligible(bin.lhs);
            },
            .load => {
                const ty_op = datas[@backingInt(inst)].ty_op;
                if (ctx.resolveCandidateBase(ty_op.operand)) |alloc_idx| {
                    ctx.candidates.getPtr(alloc_idx).?.has_whole_load = true;
                    continue;
                }
                if (ctx.resolveDerivedBase(ty_op.operand) != null) {
                    continue;
                }
                ctx.markIneligible(ty_op.operand);
            },
            .struct_field_ptr_index_0,
            .struct_field_ptr_index_1,
            .struct_field_ptr_index_2,
            .struct_field_ptr_index_3,
            .struct_field_ptr,
            => {
                const base_ref: Air.Inst.Ref, const field_idx: u32, const res_ty: Type = switch (tag) {
                    .struct_field_ptr_index_0 => .{ datas[@backingInt(inst)].ty_op.operand, 0, datas[@backingInt(inst)].ty_op.ty },
                    .struct_field_ptr_index_1 => .{ datas[@backingInt(inst)].ty_op.operand, 1, datas[@backingInt(inst)].ty_op.ty },
                    .struct_field_ptr_index_2 => .{ datas[@backingInt(inst)].ty_op.operand, 2, datas[@backingInt(inst)].ty_op.ty },
                    .struct_field_ptr_index_3 => .{ datas[@backingInt(inst)].ty_op.operand, 3, datas[@backingInt(inst)].ty_op.ty },
                    .struct_field_ptr => blk: {
                        const ty_pl = datas[@backingInt(inst)].ty_pl;
                        const extra = ctx.air.extraData(Air.StructField, ty_pl.payload).data;
                        break :blk .{ extra.struct_operand, extra.field_index, ty_pl.ty };
                    },
                    else => unreachable,
                };

                if (res_ty.zigTypeTag(zcu) == .pointer and
                    res_ty.ptrSize(zcu) == .one and
                    !res_ty.isVolatilePtr(zcu) and
                    res_ty.ptrAddressSpace(zcu) == .generic)
                {
                    if (ctx.resolveCandidateBase(base_ref)) |alloc_idx| {
                        const info = ctx.candidates.getPtr(alloc_idx).?;
                        if (!info.is_array and field_idx < info.field_count and !info.struct_ty.structFieldIsComptime(field_idx, zcu)) {
                            info.has_field_ptr_use = true;
                            info.field_needs_alloc[field_idx] = true;
                            info.field_max_align[field_idx] = info.field_max_align[field_idx].max(res_ty.ptrAlignment(zcu));
                            try ctx.field_ptr_info.put(ctx.gpa, inst, .{
                                .alloc = alloc_idx,
                                .field_idx = field_idx,
                                .res_ty = res_ty,
                            });
                            try ctx.derived_of.put(ctx.gpa, inst, alloc_idx);
                            continue;
                        }
                    } else if (ctx.resolveDerivedBase(base_ref)) |alloc_idx| {
                        try ctx.derived_of.put(ctx.gpa, inst, alloc_idx);
                        continue;
                    }
                }
                ctx.markIneligible(base_ref);
            },
            .ptr_cast => {
                const ty_op = datas[@backingInt(inst)].ty_op;
                if (ty_op.ty.zigTypeTag(zcu) == .pointer and
                    !ty_op.ty.isVolatilePtr(zcu) and
                    ty_op.ty.ptrAddressSpace(zcu) == .generic)
                {
                    if (fold.isPlainPtr(zcu, ty_op.ty) and ty_op.ty.ptrSize(zcu) == .one) {
                        if (ctx.resolveCandidateBase(ty_op.operand)) |alloc_idx| {
                            const info = ctx.candidates.get(alloc_idx).?;
                            const src_ty = ctx.air.typeOf(ty_op.operand, ip);
                            if (ty_op.ty.childType(zcu).toIntern() == info.struct_ty.toIntern() and
                                !ty_op.ty.ptrAlignment(zcu).compare(.gt, src_ty.ptrAlignment(zcu)))
                            {
                                try ctx.alias_of.put(ctx.gpa, inst, alloc_idx);
                                continue;
                            }
                        }
                    }
                    if (ctx.resolveDerivedBase(ty_op.operand)) |alloc_idx| {
                        const info = ctx.candidates.get(alloc_idx).?;
                        if (isDerivedPtrCastSafe(zcu, ctx.air, ty_op.operand, ty_op.ty, info)) {
                            try ctx.derived_of.put(ctx.gpa, inst, alloc_idx);
                            continue;
                        }
                    }
                }
                ctx.markIneligible(ty_op.operand);
            },
            .ptr_slice_ptr_ptr,
            .ptr_slice_len_ptr,
            .optional_payload_ptr,
            .optional_payload_ptr_set,
            .unwrap_errunion_payload_ptr,
            .unwrap_errunion_err_ptr,
            .errunion_payload_ptr_set,
            => {
                const ty_op = datas[@backingInt(inst)].ty_op;
                if (ty_op.ty.zigTypeTag(zcu) == .pointer and
                    ty_op.ty.ptrSize(zcu) == .one and
                    !ty_op.ty.isVolatilePtr(zcu) and
                    ty_op.ty.ptrAddressSpace(zcu) == .generic)
                {
                    if (ctx.resolveDerivedBase(ty_op.operand)) |alloc_idx| {
                        try ctx.derived_of.put(ctx.gpa, inst, alloc_idx);
                        continue;
                    }
                }
                ctx.markIneligible(ty_op.operand);
            },
            .ptr_elem_ptr => {
                const ty_pl = datas[@backingInt(inst)].ty_pl;
                const extra = ctx.air.extraData(Air.Bin, ty_pl.payload).data;
                ctx.markIneligible(extra.rhs);
                if (ty_pl.ty.zigTypeTag(zcu) == .pointer and
                    !ty_pl.ty.isVolatilePtr(zcu) and
                    ty_pl.ty.ptrAddressSpace(zcu) == .generic)
                {
                    if (ty_pl.ty.ptrSize(zcu) == .one) {
                        if (ctx.resolveCandidateBase(extra.lhs)) |alloc_idx| {
                            const info = ctx.candidates.getPtr(alloc_idx).?;
                            if (info.is_array) {
                                if (getConstArrayIndex(zcu, extra.rhs, info.field_count)) |elem_idx| {
                                    info.has_field_ptr_use = true;
                                    info.field_needs_alloc[elem_idx] = true;
                                    info.field_max_align[elem_idx] = info.field_max_align[elem_idx].max(ty_pl.ty.ptrAlignment(zcu));
                                    try ctx.field_ptr_info.put(ctx.gpa, inst, .{
                                        .alloc = alloc_idx,
                                        .field_idx = elem_idx,
                                        .res_ty = ty_pl.ty,
                                    });
                                    try ctx.derived_of.put(ctx.gpa, inst, alloc_idx);
                                    continue;
                                }
                            }
                        }
                    }
                    if (ctx.resolveDerivedBase(extra.lhs)) |alloc_idx| {
                        try ctx.derived_of.put(ctx.gpa, inst, alloc_idx);
                        continue;
                    }
                }
                ctx.markIneligible(extra.lhs);
            },
            .ptr_elem_val, .slice_elem_val, .set_union_tag, .memset, .memset_safe => {
                const bin = datas[@backingInt(inst)].bin_op;
                ctx.markIneligible(bin.rhs);
                if (ctx.resolveDerivedBase(bin.lhs) != null) continue;
                ctx.markIneligible(bin.lhs);
            },
            .memcpy, .memmove => {
                const bin = datas[@backingInt(inst)].bin_op;
                if (ctx.resolveDerivedBase(bin.lhs) == null) ctx.markIneligible(bin.lhs);
                if (ctx.resolveDerivedBase(bin.rhs) == null) ctx.markIneligible(bin.rhs);
            },
            .array_to_slice, .slice_ptr => {
                const op = datas[@backingInt(inst)].ty_op.operand;
                if (ctx.resolveDerivedBase(op)) |alloc_idx| {
                    const info = ctx.candidates.get(alloc_idx).?;
                    if (!info.is_array and info.struct_ty.containerLayout(zcu) == .auto) {
                        // A slice derived from a field of a `.auto` struct can only access that
                        // field's own split `.alloc`; it cannot escape the parent struct.
                        continue;
                    }
                    // For arrays and `extern` structs, `slice_ptr` yields an unbounded `[*]T`
                    // that could legally step across contiguous siblings; only keep bounded
                    // `array_to_slice` inside `derived_of`.
                    if (tag == .array_to_slice) {
                        try ctx.derived_of.put(ctx.gpa, inst, alloc_idx);
                        continue;
                    }
                }
                ctx.markIneligible(op);
            },
            .slice_len => {
                const op = datas[@backingInt(inst)].ty_op.operand;
                if (ctx.resolveDerivedBase(op) != null) continue;
                ctx.markIneligible(op);
            },
            .slice, .ptr_add, .slice_elem_ptr => {
                const extra = ctx.air.extraData(Air.Bin, datas[@backingInt(inst)].ty_pl.payload).data;
                ctx.markIneligible(extra.rhs);
                if (ctx.resolveDerivedBase(extra.lhs)) |alloc_idx| {
                    const info = ctx.candidates.get(alloc_idx).?;
                    const is_auto_struct = !info.is_array and info.struct_ty.containerLayout(zcu) == .auto;
                    if (tag == .slice and is_auto_struct) {
                        continue;
                    }
                    // Unbounded `ptr_add` on a contiguous array/`extern` struct element could step
                    // into sibling elements/fields that SROA would separate.
                    if (tag != .ptr_add or is_auto_struct) {
                        try ctx.derived_of.put(ctx.gpa, inst, alloc_idx);
                        continue;
                    }
                }
                ctx.markIneligible(extra.lhs);
            },
            .is_null_ptr, .is_non_null_ptr, .is_err_ptr, .is_non_err_ptr => {
                const op = datas[@backingInt(inst)].un_op;
                if (ctx.resolveDerivedBase(op) != null) continue;
                ctx.markIneligible(op);
            },
            .dbg_var_ptr => {
                if (!ctx.strip_dbg_locals) {
                    ctx.markIneligible(datas[@backingInt(inst)].pl_op.operand);
                }
            },
            .block, .loop => try scanBody(ctx, ctx.air.unwrapBlock(inst).body),
            .dbg_inline_block => try scanBody(ctx, ctx.air.unwrapDbgBlock(inst).body),
            .cond_br => {
                const cb = ctx.air.unwrapCondBr(inst);
                ctx.markIneligible(cb.condition);
                try scanBody(ctx, cb.then_body);
                try scanBody(ctx, cb.else_body);
            },
            .switch_br, .loop_switch_br => {
                const sw = ctx.air.unwrapSwitch(inst);
                ctx.markIneligible(sw.operand);
                var it = sw.iterateCases();
                while (it.next()) |case| {
                    try scanBody(ctx, case.body);
                }
                const eb = it.elseBody();
                if (eb.len > 0) try scanBody(ctx, eb);
            },
            .@"try", .try_cold => {
                const tr = ctx.air.unwrapTry(inst);
                ctx.markIneligible(tr.error_union);
                try scanBody(ctx, tr.else_body);
            },
            .try_ptr, .try_ptr_cold => {
                const tr = ctx.air.unwrapTryPtr(inst);
                ctx.markIneligible(tr.error_union_ptr);
                try scanBody(ctx, tr.else_body);
            },
            else => {
                if (ctx.candidates.count() != 0) {
                    air_walk.forEachOperandAir(zcu, ctx.air, inst, ctx, markIneligibleCallback);
                }
            },
        }
    }
}

fn markIneligibleCallback(ctx: *SroaCtx, ref_ptr: *Air.Inst.Ref) void {
    ctx.markIneligible(ref_ptr.*);
}

fn rewriteOperandCallback(ctx: *SroaCtx, ref_ptr: *Air.Inst.Ref) void {
    ref_ptr.* = ctx.resolveRepl(ref_ptr.*);
}

fn rewriteMainBody(ctx: *SroaCtx) Allocator.Error!void {
    const main_idx = ctx.air.extra.items[@backingInt(Air.ExtraIndex.main_block)];
    const main_extra = ctx.air.extraData(Air.Block, main_idx);
    const body_start: u32 = @intCast(main_extra.end);
    const body_len: u32 = main_extra.data.body_len;
    if (body_len == 0) return;

    const saved = ctx.body_scratch.items.len;
    defer ctx.body_scratch.shrinkRetainingCapacity(saved);
    const list_changed = try rewriteBody(ctx, body_start, body_len);
    if (list_changed) {
        const new_payload = try ctx.appendBlockExtra(ctx.body_scratch.items[saved..]);
        ctx.air.extra.items[@backingInt(Air.ExtraIndex.main_block)] = new_payload;
    }
}

/// Rewrites `air.extra.items[body_start..][0..body_len]` into `ctx.body_scratch[saved..]`.
/// Returns `true` iff the sequence of instructions in this body changed (added/removed).
fn rewriteBody(
    ctx: *SroaCtx,
    body_start: u32,
    body_len: u32,
) Allocator.Error!bool {
    const pt = ctx.pt;
    const zcu = pt.zcu;
    var list_changed = false;

    for (0..body_len) |i| {
        const inst: Air.Inst.Index = @fromBackingInt(ctx.air.extra.items[body_start + i]);
        ctx.air.instructions = ctx.air_instructions.slice();
        const bi = @backingInt(inst);
        const tag = ctx.air.instructions.items(.tag)[bi];

        // 1. Split struct `.alloc(*S)` -> emit per-field `.alloc(*FieldTy)` instructions.
        if (tag == .alloc and bi < ctx.orig_inst_count and ctx.eligible.isSet(bi)) {
            const info = ctx.candidates.get(inst).?;
            for (0..info.field_count) |fi| {
                if (info.field_allocs[fi]) |fa| {
                    try ctx.body_scratch.append(ctx.gpa, fa);
                }
            }
            list_changed = true;
            continue;
        }

        // 2. Drop dead `ptr_cast` aliases of split allocs.
        if (tag == .ptr_cast and ctx.alias_of.count() != 0) {
            if (ctx.alias_of.get(inst)) |alloc_idx| {
                if (ctx.eligible.isSet(@backingInt(alloc_idx))) {
                    list_changed = true;
                    continue;
                }
            }
        }

        // 3. Drop `dbg_var_ptr` referencing a split alloc (only possible when strip_dbg_locals is true).
        if (tag == .dbg_var_ptr and ctx.strip_dbg_locals) {
            const op = ctx.air.instructions.items(.data)[bi].pl_op.operand;
            if (ctx.resolveCandidateBase(op) != null or ctx.resolveDerivedBase(op) != null) {
                list_changed = true;
                continue;
            }
        }

        // 4. Rewrite direct `struct_field_ptr*` on a split alloc (or alias) -> `field_alloc[fi]`
        //    (or in-place `ptr_cast(res_ty, field_alloc[fi])` if pointer types differ).
        if (ctx.field_ptr_info.count() != 0) {
            if (ctx.field_ptr_info.get(inst)) |fpi| {
                if (ctx.eligible.isSet(@backingInt(fpi.alloc))) {
                    const info = ctx.candidates.get(fpi.alloc).?;
                    const fa = info.field_allocs[fpi.field_idx].?;
                    const fa_ptr_ty = info.field_ptr_tys[fpi.field_idx];
                    if (fpi.res_ty.toIntern() == fa_ptr_ty.toIntern()) {
                        ctx.repl[bi] = fa.toRef();
                        ctx.repl_count += 1;
                        list_changed = true;
                    } else {
                        ctx.air_instructions.items(.tag)[bi] = .ptr_cast;
                        ctx.air_instructions.items(.data)[bi] = .{ .ty_op = .{
                            .ty = fpi.res_ty,
                            .operand = fa.toRef(),
                        } };
                        ctx.air.instructions = ctx.air_instructions.slice();
                        try ctx.body_scratch.append(ctx.gpa, inst);
                    }
                    continue;
                }
            }
        }

        // 5. Rewrite whole-struct `.load(alloc_or_alias)` -> per-field `.load`s + `.aggregate_init`.
        if (tag == .load) {
            const op = ctx.air.instructions.items(.data)[bi].ty_op.operand;
            if (ctx.resolveCandidateBase(op)) |alloc_idx| {
                const info = ctx.candidates.get(alloc_idx).?;
                var elem_refs: [max_sroa_fields]Air.Inst.Ref = undefined;
                for (0..info.field_count) |fi| {
                    if (info.field_has_bits[fi]) {
                        const fa = info.field_allocs[fi].?;
                        const lv = try ctx.appendInst(.load, .{ .ty_op = .{
                            .ty = info.field_tys[fi],
                            .operand = fa.toRef(),
                        } });
                        try ctx.body_scratch.append(ctx.gpa, lv);
                        elem_refs[fi] = lv.toRef();
                    } else {
                        elem_refs[fi] = info.field_opv_ref[fi];
                    }
                }
                const payload: u32 = @intCast(ctx.air.extra.items.len);
                try ctx.air.extra.ensureUnusedCapacity(ctx.gpa, info.field_count);
                for (0..info.field_count) |fi| {
                    ctx.air.extra.appendAssumeCapacity(@backingInt(elem_refs[fi]));
                }
                const agg = try ctx.appendInst(.aggregate_init, .{ .ty_pl = .{
                    .ty = info.struct_ty,
                    .payload = payload,
                } });
                try ctx.body_scratch.append(ctx.gpa, agg);
                ctx.repl[bi] = agg.toRef();
                ctx.repl_count += 1;
                list_changed = true;
                continue;
            }
        }

        // 6. Rewrite whole-struct `.store`/`.store_safe(alloc_or_alias, rhs)` -> per-field stores.
        if (tag == .store or tag == .store_safe) {
            const bin = ctx.air.instructions.items(.data)[bi].bin_op;
            if (ctx.resolveCandidateBase(bin.lhs)) |alloc_idx| {
                const info = ctx.candidates.get(alloc_idx).?;
                const rhs = ctx.resolveRepl(bin.rhs);
                try emitSplitStructStore(ctx, tag, info, rhs, &ctx.body_scratch);
                list_changed = true;
                continue;
            }
        }

        // 7. Keep instruction: rewrite its operands via `repl` and recurse into child bodies.
        if (ctx.repl_count != 0) {
            air_walk.forEachOperandAir(zcu, ctx.air, inst, ctx, rewriteOperandCallback);
        }
        try rewriteChildBodies(ctx, inst);
        try ctx.body_scratch.append(ctx.gpa, inst);
    }
    return list_changed;
}

fn emitSplitStructStore(
    ctx: *SroaCtx,
    store_tag: Air.Inst.Tag,
    info: CandidateInfo,
    rhs: Air.Inst.Ref,
    out: *std.ArrayListUnmanaged(Air.Inst.Index),
) Allocator.Error!void {
    const pt = ctx.pt;
    const zcu = pt.zcu;
    const ip = &zcu.intern_pool;

    // Case A: `rhs` is an `.aggregate_init` instruction — store each element directly!
    if (rhs.toIndexAllowNone()) |rhs_idx| {
        ctx.air.instructions = ctx.air_instructions.slice();
        if (ctx.air.instructions.items(.tag)[@backingInt(rhs_idx)] == .aggregate_init) {
            const ty_pl = ctx.air.instructions.items(.data)[@backingInt(rhs_idx)].ty_pl;
            var elems: [max_sroa_fields]Air.Inst.Ref = undefined;
            const src_elems: []const Air.Inst.Ref = @ptrCast(ctx.air.extra.items[ty_pl.payload..][0..info.field_count]);
            for (0..info.field_count) |fi| {
                elems[fi] = ctx.resolveRepl(src_elems[fi]);
            }
            for (0..info.field_count) |fi| {
                if (!info.field_has_bits[fi]) continue;
                const fa = info.field_allocs[fi] orelse continue;
                const st = try ctx.appendInst(store_tag, .{ .bin_op = .{
                    .lhs = fa.toRef(),
                    .rhs = elems[fi],
                } });
                try out.append(ctx.gpa, st);
            }
            return;
        }
    }

    // Case B: `rhs` is an interned constant (`.undef` or `.aggregate` with `.elems`/`.repeated_elem`).
    if (rhs.toInterned()) |val_ip| {
        if (ip.isUndef(val_ip)) {
            for (0..info.field_count) |fi| {
                if (!info.field_has_bits[fi]) continue;
                const fa = info.field_allocs[fi] orelse continue;
                const undef_ref = try pt.undefRef(info.field_tys[fi]);
                const st = try ctx.appendInst(store_tag, .{ .bin_op = .{
                    .lhs = fa.toRef(),
                    .rhs = undef_ref,
                } });
                try out.append(ctx.gpa, st);
            }
            return;
        }
        switch (ip.indexToKey(val_ip)) {
            .aggregate => |agg| switch (agg.storage) {
                .elems => |elems| {
                    for (0..info.field_count) |fi| {
                        if (!info.field_has_bits[fi]) continue;
                        const fa = info.field_allocs[fi] orelse continue;
                        const st = try ctx.appendInst(store_tag, .{ .bin_op = .{
                            .lhs = fa.toRef(),
                            .rhs = Air.internedToRef(elems[fi]),
                        } });
                        try out.append(ctx.gpa, st);
                    }
                    return;
                },
                .repeated_elem => |elem_ip| {
                    for (0..info.field_count) |fi| {
                        if (!info.field_has_bits[fi]) continue;
                        const fa = info.field_allocs[fi] orelse continue;
                        const st = try ctx.appendInst(store_tag, .{ .bin_op = .{
                            .lhs = fa.toRef(),
                            .rhs = Air.internedToRef(elem_ip),
                        } });
                        try out.append(ctx.gpa, st);
                    }
                    return;
                },
                .bytes => {},
            },
            else => {},
        }
    }

    // Case C: General SSA aggregate `rhs` — extract each runtime element/field and store.
    for (0..info.field_count) |fi| {
        if (!info.field_has_bits[fi]) continue;
        const fa = info.field_allocs[fi] orelse continue;
        const fv = if (info.is_array) blk: {
            const idx_val = try pt.intValue(.usize, fi);
            break :blk try ctx.appendInst(.array_elem_val, .{ .bin_op = .{
                .lhs = rhs,
                .rhs = Air.internedToRef(idx_val.toIntern()),
            } });
        } else blk: {
            const payload: u32 = @intCast(ctx.air.extra.items.len);
            try ctx.air.extra.appendSlice(ctx.gpa, &.{ @backingInt(rhs), @intCast(fi) });
            break :blk try ctx.appendInst(.agg_field_val, .{ .ty_pl = .{
                .ty = info.field_tys[fi],
                .payload = payload,
            } });
        };
        try out.append(ctx.gpa, fv);
        const st = try ctx.appendInst(store_tag, .{ .bin_op = .{
            .lhs = fa.toRef(),
            .rhs = fv.toRef(),
        } });
        try out.append(ctx.gpa, st);
    }
}

fn rewriteChildBodies(ctx: *SroaCtx, inst: Air.Inst.Index) Allocator.Error!void {
    ctx.air.instructions = ctx.air_instructions.slice();
    const bi = @backingInt(inst);
    const tag = ctx.air.instructions.items(.tag)[bi];
    switch (tag) {
        .block, .loop => {
            const extra = ctx.air.extraData(Air.Block, ctx.air_instructions.items(.data)[bi].ty_pl.payload);
            const body_len = extra.data.body_len;
            if (body_len == 0) return;
            const saved = ctx.body_scratch.items.len;
            defer ctx.body_scratch.shrinkRetainingCapacity(saved);
            if (try rewriteBody(ctx, @intCast(extra.end), body_len)) {
                const new_payload = try ctx.appendBlockExtra(ctx.body_scratch.items[saved..]);
                ctx.air_instructions.items(.data)[bi].ty_pl.payload = new_payload;
                ctx.air.instructions = ctx.air_instructions.slice();
            }
        },
        .dbg_inline_block => {
            const extra = ctx.air.extraData(Air.DbgInlineBlock, ctx.air_instructions.items(.data)[bi].ty_pl.payload);
            const func = extra.data.func;
            const body_len = extra.data.body_len;
            if (body_len == 0) return;
            const saved = ctx.body_scratch.items.len;
            defer ctx.body_scratch.shrinkRetainingCapacity(saved);
            if (try rewriteBody(ctx, @intCast(extra.end), body_len)) {
                const new_body = ctx.body_scratch.items[saved..];
                const start: u32 = @intCast(ctx.air.extra.items.len);
                try ctx.air.extra.ensureUnusedCapacity(ctx.gpa, 2 + new_body.len);
                ctx.air.extra.appendAssumeCapacity(@backingInt(func));
                ctx.air.extra.appendAssumeCapacity(@intCast(new_body.len));
                ctx.air.extra.appendSliceAssumeCapacity(@ptrCast(new_body));
                ctx.air_instructions.items(.data)[bi].ty_pl.payload = start;
                ctx.air.instructions = ctx.air_instructions.slice();
            }
        },
        .@"try", .try_cold => {
            const extra = ctx.air.extraData(Air.Block, ctx.air_instructions.items(.data)[bi].pl_op.payload);
            const body_len = extra.data.body_len;
            if (body_len == 0) return;
            const saved = ctx.body_scratch.items.len;
            defer ctx.body_scratch.shrinkRetainingCapacity(saved);
            if (try rewriteBody(ctx, @intCast(extra.end), body_len)) {
                const new_payload = try ctx.appendBlockExtra(ctx.body_scratch.items[saved..]);
                ctx.air_instructions.items(.data)[bi].pl_op.payload = new_payload;
                ctx.air.instructions = ctx.air_instructions.slice();
            }
        },
        .try_ptr, .try_ptr_cold => {
            const extra = ctx.air.extraData(Air.TryPtr, ctx.air_instructions.items(.data)[bi].ty_pl.payload);
            const ptr = extra.data.ptr;
            const body_len = extra.data.body_len;
            if (body_len == 0) return;
            const saved = ctx.body_scratch.items.len;
            defer ctx.body_scratch.shrinkRetainingCapacity(saved);
            if (try rewriteBody(ctx, @intCast(extra.end), body_len)) {
                const new_body = ctx.body_scratch.items[saved..];
                const start: u32 = @intCast(ctx.air.extra.items.len);
                try ctx.air.extra.ensureUnusedCapacity(ctx.gpa, 2 + new_body.len);
                ctx.air.extra.appendAssumeCapacity(@backingInt(ptr));
                ctx.air.extra.appendAssumeCapacity(@intCast(new_body.len));
                ctx.air.extra.appendSliceAssumeCapacity(@ptrCast(new_body));
                ctx.air_instructions.items(.data)[bi].ty_pl.payload = start;
                ctx.air.instructions = ctx.air_instructions.slice();
            }
        },
        .cond_br => {
            const old_payload = ctx.air_instructions.items(.data)[bi].pl_op.payload;
            const header = ctx.air.extraData(Air.CondBr, old_payload);
            const hints = header.data.branch_hints;
            const then_start: u32 = @intCast(header.end);
            const then_len: u32 = header.data.then_body_len;
            const else_start: u32 = then_start + then_len;
            const else_len: u32 = header.data.else_body_len;

            const saved = ctx.body_scratch.items.len;
            defer ctx.body_scratch.shrinkRetainingCapacity(saved);
            const then_changed = if (then_len > 0) try rewriteBody(ctx, then_start, then_len) else false;
            const else_pos = ctx.body_scratch.items.len;
            const else_changed = if (else_len > 0) try rewriteBody(ctx, else_start, else_len) else false;

            if (then_changed or else_changed) {
                const new_then_len: u32 = if (then_changed) @intCast(else_pos - saved) else then_len;
                const new_else_len: u32 = if (else_changed) @intCast(ctx.body_scratch.items.len - else_pos) else else_len;
                try ctx.air.extra.ensureUnusedCapacity(ctx.gpa, 3 + new_then_len + new_else_len);
                const start: u32 = @intCast(ctx.air.extra.items.len);
                ctx.air.extra.appendAssumeCapacity(new_then_len);
                ctx.air.extra.appendAssumeCapacity(new_else_len);
                ctx.air.extra.appendAssumeCapacity(@bitCast(hints));
                if (then_changed) {
                    ctx.air.extra.appendSliceAssumeCapacity(@ptrCast(ctx.body_scratch.items[saved..else_pos]));
                } else {
                    ctx.air.extra.appendSliceAssumeCapacity(ctx.air.extra.items[then_start..][0..then_len]);
                }
                if (else_changed) {
                    ctx.air.extra.appendSliceAssumeCapacity(@ptrCast(ctx.body_scratch.items[else_pos..]));
                } else {
                    ctx.air.extra.appendSliceAssumeCapacity(ctx.air.extra.items[else_start..][0..else_len]);
                }
                ctx.air_instructions.items(.data)[bi].pl_op.payload = start;
                ctx.air.instructions = ctx.air_instructions.slice();
            }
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

            const saved = ctx.body_scratch.items.len;
            defer ctx.body_scratch.shrinkRetainingCapacity(saved);

            var any_case_changed = false;
            for (case_ranges.items) |*cr| {
                if (cr.body.len == 0) continue;
                ctx.body_scratch.shrinkRetainingCapacity(saved);
                if (try rewriteBody(ctx, cr.body.start, cr.body.len)) {
                    const nb = ctx.body_scratch.items[saved..];
                    cr.new_body = .{ .start = @intCast(case_insts_buf.items.len), .len = @intCast(nb.len) };
                    cr.body_changed = true;
                    try case_insts_buf.appendSlice(ctx.gpa, nb);
                    any_case_changed = true;
                }
            }

            ctx.body_scratch.shrinkRetainingCapacity(saved);
            const else_changed = if (else_orig.len > 0) try rewriteBody(ctx, else_orig.start, else_orig.len) else false;
            if (any_case_changed or else_changed) {
                const start = try emitRewrittenSwitchExtra(
                    ctx.air,
                    ctx.gpa,
                    hints,
                    case_ranges.items,
                    case_insts_buf.items,
                    else_orig,
                    ctx.body_scratch.items[saved..],
                    else_changed,
                );
                ctx.air_instructions.items(.data)[bi].pl_op.payload = start;
                ctx.air.instructions = ctx.air_instructions.slice();
            }
        },
        else => {},
    }
}

// ============================================================================
// Whole-Struct Load Splitting: `agg_field_val(load(ptr), fi)` -> `load(struct_field_ptr(ptr, fi))`
// ============================================================================
//
// When a whole-struct `.load(ptr)` is ONLY ever consumed by `.agg_field_val` instructions
// (e.g. inlined by-value `self: Self` method calls on an escaped struct like `HashMapUnmanaged`),
// emitting `struct_field_ptr(ptr, fi)` + `load` right at the original `.load(ptr)` site:
// 1. Is 100% alias-safe (loads happen at the exact original program point).
// 2. Eliminates the 16-byte `vmovdqu` whole-struct copy to a stack temporary.
// 3. Exposes direct scalar field loads to `dataflow.zig` for CSE/forwarding/LICM.

const FieldLoadCand = struct {
    ptr_ref: Air.Inst.Ref,
    ptr_ty: Type,
    struct_ty: Type,
    used_mask: u32 = 0,
    has_runtime_extract: bool = false,
    load_epoch: u32 = 0,
    sink_safe: bool = true,
    sink_to_extract: bool = false,
    /// Populated when emitting replacement field loads at the `.load` site:
    field_vals: [32]Air.Inst.Ref = @splat(.none),
};

const AggExtractInfo = struct {
    load_inst: Air.Inst.Index,
    field_idx: u5,
};

const FieldLoadCtx = struct {
    pt: Zcu.PerThread,
    gpa: Allocator,
    air: *Air,
    air_instructions: std.MultiArrayList(Air.Inst),
    strip_dbg_locals: bool,
    orig_inst_count: usize,
    mem_epoch: u32 = 0,

    eligible: std.DynamicBitSetUnmanaged,
    cands: std.AutoHashMapUnmanaged(Air.Inst.Index, FieldLoadCand),
    extracts: std.AutoHashMapUnmanaged(Air.Inst.Index, AggExtractInfo),
    repl: []Air.Inst.Ref,
    repl_count: u32 = 0,
    body_scratch: std.ArrayListUnmanaged(Air.Inst.Index) = .empty,

    fn disqualify(ctx: *FieldLoadCtx, ref: Air.Inst.Ref) void {
        const idx = ref.toIndexAllowNone() orelse return;
        const bi = @backingInt(idx);
        if (bi < ctx.orig_inst_count) {
            ctx.eligible.unset(bi);
        }
    }

    fn resolveRepl(ctx: *const FieldLoadCtx, ref: Air.Inst.Ref) Air.Inst.Ref {
        var cur = ref;
        var steps: u32 = 0;
        while (steps < 16) : (steps += 1) {
            const idx = cur.toIndexAllowNone() orelse return cur;
            const bi = @backingInt(idx);
            if (bi >= ctx.repl.len) return cur;
            const next = ctx.repl[bi];
            if (next == .none) return cur;
            cur = next;
        }
        return cur;
    }

    fn appendInst(ctx: *FieldLoadCtx, tag: Air.Inst.Tag, data: Air.Inst.Data) Allocator.Error!Air.Inst.Index {
        const idx: Air.Inst.Index = @fromBackingInt(@as(u32, @intCast(ctx.air_instructions.len)));
        try ctx.air_instructions.append(ctx.gpa, .{ .tag = tag, .data = data });
        ctx.air.instructions = ctx.air_instructions.slice();
        return idx;
    }

    fn appendBlockExtra(ctx: *FieldLoadCtx, body: []const Air.Inst.Index) Allocator.Error!u32 {
        const start: u32 = @intCast(ctx.air.extra.items.len);
        try ctx.air.extra.ensureUnusedCapacity(ctx.gpa, 1 + body.len);
        ctx.air.extra.appendAssumeCapacity(@intCast(body.len));
        ctx.air.extra.appendSliceAssumeCapacity(@ptrCast(body));
        return start;
    }
};

fn lowerStructFieldLoads(
    pt: Zcu.PerThread,
    air: *Air,
    opt_mode: std.builtin.OptimizeMode,
) Allocator.Error!bool {
    const zcu = pt.zcu;
    const gpa = zcu.gpa;
    const inst_count = air.instructions.len;
    if (inst_count == 0) return false;

    var eligible = try std.DynamicBitSetUnmanaged.initEmpty(gpa, inst_count);
    defer eligible.deinit(gpa);

    const repl = try gpa.alloc(Air.Inst.Ref, inst_count);
    defer gpa.free(repl);
    @memset(repl, .none);

    var ctx: FieldLoadCtx = .{
        .pt = pt,
        .gpa = gpa,
        .air = air,
        .air_instructions = air.instructions.toMultiArrayList(),
        .strip_dbg_locals = (opt_mode != .debug),
        .orig_inst_count = inst_count,
        .eligible = eligible,
        .cands = .empty,
        .extracts = .empty,
        .repl = repl,
    };
    defer {
        air.instructions = ctx.air_instructions.slice();
        ctx.cands.deinit(gpa);
        ctx.extracts.deinit(gpa);
        ctx.body_scratch.deinit(gpa);
    }

    try scanFieldLoadsBody(&ctx, air.getMainBody());

    var surviving: usize = 0;
    {
        var it = ctx.cands.iterator();
        while (it.next()) |entry| {
            const bi = @backingInt(entry.key_ptr.*);
            if (!ctx.eligible.isSet(bi)) continue;
            // Split a whole-struct `.load(ptr)` when it extracts:
            //  1) 1 field (always strictly cheaper, emitted at `.load` site),
            //  2) 2 fields from a small (<=16B) struct (emitted at `.load` site), OR
            //  3) 2-3 scalar fields (<=8B each) from a larger (>16B) struct when no
            //     memory writes intervene between `.load` and its `.agg_field_val`s —
            //     sunk directly to each `.agg_field_val` site so cold fields (e.g.
            //     `Record.tag` in `if (a.key != b.key) ... else a.tag < b.tag`) are
            //     NEVER loaded on the hot path and zero 24B stack copies are emitted!
            const pc = @popCount(entry.value_ptr.used_mask);
            const eager_ok = pc == 1 or (pc == 2 and entry.value_ptr.struct_ty.abiSize(zcu) <= 16);
            const sink_ok = !eager_ok and pc >= 2 and pc <= 3 and entry.value_ptr.sink_safe and blk: {
                var mask = entry.value_ptr.used_mask;
                while (mask != 0) {
                    const fi: u5 = @intCast(@ctz(mask));
                    mask &= mask - 1;
                    const fty = entry.value_ptr.struct_ty.fieldType(fi, zcu);
                    if (fty.hasRuntimeBits(zcu) and fty.abiSize(zcu) > 8) break :blk false;
                }
                break :blk true;
            };
            if ((!eager_ok and !sink_ok) or !entry.value_ptr.has_runtime_extract) {
                ctx.eligible.unset(bi);
                continue;
            }
            entry.value_ptr.sink_to_extract = sink_ok;
            surviving += 1;
        }
    }
    if (surviving == 0) return false;

    const main_idx = ctx.air.extra.items[@backingInt(Air.ExtraIndex.main_block)];
    const main_extra = ctx.air.extraData(Air.Block, main_idx);
    if (main_extra.data.body_len == 0) return false;
    const saved = ctx.body_scratch.items.len;
    defer ctx.body_scratch.shrinkRetainingCapacity(saved);
    if (try rewriteFieldLoadsBody(&ctx, @intCast(main_extra.end), main_extra.data.body_len)) {
        const new_payload = try ctx.appendBlockExtra(ctx.body_scratch.items[saved..]);
        ctx.air.extra.items[@backingInt(Air.ExtraIndex.main_block)] = new_payload;
    }
    return true;
}

fn isReadOnlyForFieldSink(tag: Air.Inst.Tag) bool {
    return switch (tag) {
        .arg,
        .alloc,
        .load,
        .agg_field_val,
        .struct_field_ptr,
        .struct_field_ptr_index_0,
        .struct_field_ptr_index_1,
        .struct_field_ptr_index_2,
        .struct_field_ptr_index_3,
        .ptr_add,
        .ptr_sub,
        .ptr_elem_ptr,
        .ptr_elem_val,
        .ptr_cast,
        .ptr_from_int,
        .int_from_ptr,
        .slice,
        .slice_ptr,
        .slice_len,
        .slice_elem_ptr,
        .slice_elem_val,
        .ptr_slice_len_ptr,
        .ptr_slice_ptr_ptr,
        .array_elem_val,
        .array_to_slice,
        .aggregate_init,
        .union_init,
        .get_union_tag,
        .add,
        .add_safe,
        .add_optimized,
        .add_wrap,
        .add_sat,
        .add_with_overflow,
        .sub,
        .sub_safe,
        .sub_optimized,
        .sub_wrap,
        .sub_sat,
        .sub_with_overflow,
        .mul,
        .mul_safe,
        .mul_optimized,
        .mul_wrap,
        .mul_sat,
        .mul_with_overflow,
        .div_float,
        .div_float_optimized,
        .div_trunc,
        .div_trunc_optimized,
        .div_floor,
        .div_floor_optimized,
        .div_exact,
        .div_exact_optimized,
        .div_ceil,
        .div_ceil_optimized,
        .rem,
        .rem_optimized,
        .mod,
        .mod_optimized,
        .bit_and,
        .bit_or,
        .xor,
        .not,
        .neg,
        .neg_optimized,
        .shl,
        .shl_exact,
        .shl_sat,
        .shl_with_overflow,
        .shr,
        .shr_exact,
        .cmp_lt,
        .cmp_lt_optimized,
        .cmp_lte,
        .cmp_lte_optimized,
        .cmp_eq,
        .cmp_eq_optimized,
        .cmp_gte,
        .cmp_gte_optimized,
        .cmp_gt,
        .cmp_gt_optimized,
        .cmp_neq,
        .cmp_neq_optimized,
        .int_cast,
        .int_cast_safe,
        .bit_cast,
        .bit_cast_safe,
        .trunc,
        .fpext,
        .fptrunc,
        .float_from_int,
        .int_from_float,
        .int_from_float_optimized,
        .int_from_float_safe,
        .int_from_float_optimized_safe,
        .select,
        .min,
        .max,
        .clz,
        .ctz,
        .popcount,
        .byte_swap,
        .bit_reverse,
        .abs,
        .is_null,
        .is_non_null,
        .is_null_ptr,
        .is_non_null_ptr,
        .is_err,
        .is_non_err,
        .is_err_ptr,
        .is_non_err_ptr,
        .optional_payload,
        .optional_payload_ptr,
        .wrap_optional,
        .unwrap_errunion_payload,
        .unwrap_errunion_err,
        .unwrap_errunion_payload_ptr,
        .unwrap_errunion_err_ptr,
        .wrap_errunion_payload,
        .wrap_errunion_err,
        .block,
        .dbg_inline_block,
        .cond_br,
        .switch_br,
        .br,
        .switch_dispatch,
        .ret,
        .ret_safe,
        .ret_load,
        .trap,
        .unreach,
        .dbg_stmt,
        .dbg_empty_stmt,
        .dbg_var_val,
        .dbg_var_ptr,
        .dbg_arg_inline,
        => true,
        else => false,
    };
}

fn scanFieldLoadsBody(ctx: *FieldLoadCtx, body: []const Air.Inst.Index) Allocator.Error!void {
    const zcu = ctx.pt.zcu;
    const ip = &zcu.intern_pool;
    const tags = ctx.air.instructions.items(.tag);
    const datas = ctx.air.instructions.items(.data);

    for (body) |inst| {
        const bi = @backingInt(inst);
        const tag = tags[bi];
        if (!isReadOnlyForFieldSink(tag)) {
            ctx.mem_epoch +%= 1;
        }
        switch (tag) {
            .load => {
                const ty_op = datas[bi].ty_op;
                ctx.disqualify(ty_op.operand);
                const ptr_ty = ctx.air.typeOf(ty_op.operand, ip);
                if (ptr_ty.zigTypeTag(zcu) == .pointer and
                    ptr_ty.ptrSize(zcu) == .one and
                    !ptr_ty.isVolatilePtr(zcu) and
                    ptr_ty.ptrAddressSpace(zcu) == .generic)
                {
                    const struct_ty = ptr_ty.childType(zcu);
                    if (struct_ty.zigTypeTag(zcu) == .@"struct" and
                        struct_ty.containerLayout(zcu) != .@"packed" and
                        struct_ty.hasRuntimeBits(zcu))
                    {
                        const fc = struct_ty.structFieldCount(zcu);
                        if (fc >= 1 and fc <= 32) {
                            ctx.eligible.set(bi);
                            try ctx.cands.put(ctx.gpa, inst, .{
                                .ptr_ref = ty_op.operand,
                                .ptr_ty = ptr_ty,
                                .struct_ty = struct_ty,
                                .load_epoch = ctx.mem_epoch,
                            });
                        }
                    }
                }
            },
            .agg_field_val => {
                const ty_pl = datas[bi].ty_pl;
                const extra = ctx.air.extraData(Air.StructField, ty_pl.payload).data;
                if (extra.struct_operand.toIndexAllowNone()) |op_idx| {
                    const op_bi = @backingInt(op_idx);
                    if (op_bi < ctx.orig_inst_count and ctx.eligible.isSet(op_bi)) {
                        const cand = ctx.cands.getPtr(op_idx).?;
                        const fi = extra.field_index;
                        if (fi < 32 and !cand.struct_ty.structFieldIsComptime(fi, zcu)) {
                            const field_ty = cand.struct_ty.fieldType(fi, zcu);
                            cand.used_mask |= (@as(u32, 1) << @intCast(fi));
                            if (ctx.mem_epoch != cand.load_epoch) {
                                cand.sink_safe = false;
                            }
                            if (field_ty.hasRuntimeBits(zcu)) {
                                cand.has_runtime_extract = true;
                            }
                            try ctx.extracts.put(ctx.gpa, inst, .{
                                .load_inst = op_idx,
                                .field_idx = @intCast(fi),
                            });
                            continue;
                        }
                    }
                }
                ctx.disqualify(extra.struct_operand);
            },
            .dbg_var_val => {
                if (!ctx.strip_dbg_locals) {
                    ctx.disqualify(datas[bi].pl_op.operand);
                }
            },
            .block, .loop => try scanFieldLoadsBody(ctx, ctx.air.unwrapBlock(inst).body),
            .dbg_inline_block => try scanFieldLoadsBody(ctx, ctx.air.unwrapDbgBlock(inst).body),
            .cond_br => {
                const cb = ctx.air.unwrapCondBr(inst);
                ctx.disqualify(cb.condition);
                try scanFieldLoadsBody(ctx, cb.then_body);
                try scanFieldLoadsBody(ctx, cb.else_body);
            },
            .switch_br, .loop_switch_br => {
                const sw = ctx.air.unwrapSwitch(inst);
                ctx.disqualify(sw.operand);
                var it = sw.iterateCases();
                while (it.next()) |case| {
                    try scanFieldLoadsBody(ctx, case.body);
                }
                const eb = it.elseBody();
                if (eb.len > 0) try scanFieldLoadsBody(ctx, eb);
            },
            .@"try", .try_cold => {
                const tr = ctx.air.unwrapTry(inst);
                ctx.disqualify(tr.error_union);
                try scanFieldLoadsBody(ctx, tr.else_body);
            },
            .try_ptr, .try_ptr_cold => {
                const tr = ctx.air.unwrapTryPtr(inst);
                ctx.disqualify(tr.error_union_ptr);
                try scanFieldLoadsBody(ctx, tr.else_body);
            },
            else => {
                if (ctx.cands.count() != 0) {
                    air_walk.forEachOperandAir(zcu, ctx.air, inst, ctx, disqualifyFieldLoadCallback);
                }
            },
        }
    }
}

fn disqualifyFieldLoadCallback(ctx: *FieldLoadCtx, ref_ptr: *Air.Inst.Ref) void {
    ctx.disqualify(ref_ptr.*);
}

fn rewriteFieldLoadOperandCallback(ctx: *FieldLoadCtx, ref_ptr: *Air.Inst.Ref) void {
    ref_ptr.* = ctx.resolveRepl(ref_ptr.*);
}

fn emitFieldLoad(
    ctx: *FieldLoadCtx,
    cand: *const FieldLoadCand,
    fi: u5,
    out: *std.ArrayListUnmanaged(Air.Inst.Index),
) Allocator.Error!Air.Inst.Ref {
    const pt = ctx.pt;
    const zcu = pt.zcu;
    const field_ty = cand.struct_ty.fieldType(fi, zcu);
    // Comptime fields carry zero runtime storage and report `structFieldOffset == 0`
    // even when their field type has `hasRuntimeBits(zcu) == true`.
    if (cand.struct_ty.structFieldIsComptime(fi, zcu) or !field_ty.hasRuntimeBits(zcu)) {
        const opv = (try cand.struct_ty.structFieldValueComptime(pt, fi)).?;
        return Air.internedToRef(opv.toIntern());
    }
    const ptr_ref = ctx.resolveRepl(cand.ptr_ref);
    const ptr_align = cand.ptr_ty.ptrAlignment(zcu);
    const is_const = cand.ptr_ty.isConstPtr(zcu);
    const field_off = cand.struct_ty.structFieldOffset(fi, zcu);
    const field_align = ptr_align.offset(field_off);
    const nat_align = field_ty.abiAlignment(zcu);
    const align_flag: InternPool.Alignment = if (field_align == nat_align) .none else field_align;
    const field_ptr_ty = try pt.ptrType(.{
        .child = field_ty.toIntern(),
        .flags = .{ .size = .one, .is_const = is_const, .alignment = align_flag },
    });
    const fp = switch (fi) {
        0 => try ctx.appendInst(.struct_field_ptr_index_0, .{ .ty_op = .{ .ty = field_ptr_ty, .operand = ptr_ref } }),
        1 => try ctx.appendInst(.struct_field_ptr_index_1, .{ .ty_op = .{ .ty = field_ptr_ty, .operand = ptr_ref } }),
        2 => try ctx.appendInst(.struct_field_ptr_index_2, .{ .ty_op = .{ .ty = field_ptr_ty, .operand = ptr_ref } }),
        3 => try ctx.appendInst(.struct_field_ptr_index_3, .{ .ty_op = .{ .ty = field_ptr_ty, .operand = ptr_ref } }),
        else => blk: {
            const payload: u32 = @intCast(ctx.air.extra.items.len);
            try ctx.air.extra.appendSlice(ctx.gpa, &.{ @backingInt(ptr_ref), @as(u32, fi) });
            break :blk try ctx.appendInst(.struct_field_ptr, .{ .ty_pl = .{ .ty = field_ptr_ty, .payload = payload } });
        },
    };
    try out.append(ctx.gpa, fp);
    const fv = try ctx.appendInst(.load, .{ .ty_op = .{ .ty = field_ty, .operand = fp.toRef() } });
    try out.append(ctx.gpa, fv);
    return fv.toRef();
}

fn rewriteFieldLoadsBody(
    ctx: *FieldLoadCtx,
    body_start: u32,
    body_len: u32,
) Allocator.Error!bool {
    const pt = ctx.pt;
    const zcu = pt.zcu;
    var list_changed = false;

    for (0..body_len) |i| {
        const inst: Air.Inst.Index = @fromBackingInt(ctx.air.extra.items[body_start + i]);
        ctx.air.instructions = ctx.air_instructions.slice();
        const bi = @backingInt(inst);
        const tag = ctx.air.instructions.items(.tag)[bi];

        if (tag == .load and bi < ctx.orig_inst_count and ctx.eligible.isSet(bi)) {
            const cand = ctx.cands.getPtr(inst).?;
            if (cand.sink_to_extract) {
                list_changed = true;
                continue;
            }
            var mask = cand.used_mask;
            while (mask != 0) {
                const fi: u5 = @intCast(@ctz(mask));
                mask &= mask - 1;
                cand.field_vals[fi] = try emitFieldLoad(ctx, cand, fi, &ctx.body_scratch);
            }
            list_changed = true;
            continue;
        }

        if (tag == .agg_field_val and ctx.extracts.count() != 0) {
            if (ctx.extracts.get(inst)) |ex| {
                if (ctx.eligible.isSet(@backingInt(ex.load_inst))) {
                    const cand = ctx.cands.get(ex.load_inst).?;
                    ctx.repl[bi] = if (cand.sink_to_extract)
                        try emitFieldLoad(ctx, &cand, ex.field_idx, &ctx.body_scratch)
                    else
                        cand.field_vals[ex.field_idx];
                    ctx.repl_count += 1;
                    list_changed = true;
                    continue;
                }
            }
        }

        if (tag == .dbg_var_val and ctx.strip_dbg_locals) {
            const op = ctx.air.instructions.items(.data)[bi].pl_op.operand;
            if (op.toIndexAllowNone()) |op_idx| {
                if (@backingInt(op_idx) < ctx.orig_inst_count and ctx.eligible.isSet(@backingInt(op_idx))) {
                    list_changed = true;
                    continue;
                }
            }
        }

        if (ctx.repl_count != 0) {
            air_walk.forEachOperandAir(zcu, ctx.air, inst, ctx, rewriteFieldLoadOperandCallback);
        }
        try rewriteFieldLoadChildBodies(ctx, inst);
        try ctx.body_scratch.append(ctx.gpa, inst);
    }
    return list_changed;
}

fn rewriteFieldLoadChildBodies(ctx: *FieldLoadCtx, inst: Air.Inst.Index) Allocator.Error!void {
    ctx.air.instructions = ctx.air_instructions.slice();
    const bi = @backingInt(inst);
    const tag = ctx.air.instructions.items(.tag)[bi];
    switch (tag) {
        .block, .loop => {
            const extra = ctx.air.extraData(Air.Block, ctx.air_instructions.items(.data)[bi].ty_pl.payload);
            const body_len = extra.data.body_len;
            if (body_len == 0) return;
            const saved = ctx.body_scratch.items.len;
            defer ctx.body_scratch.shrinkRetainingCapacity(saved);
            if (try rewriteFieldLoadsBody(ctx, @intCast(extra.end), body_len)) {
                const new_payload = try ctx.appendBlockExtra(ctx.body_scratch.items[saved..]);
                ctx.air_instructions.items(.data)[bi].ty_pl.payload = new_payload;
                ctx.air.instructions = ctx.air_instructions.slice();
            }
        },
        .dbg_inline_block => {
            const extra = ctx.air.extraData(Air.DbgInlineBlock, ctx.air_instructions.items(.data)[bi].ty_pl.payload);
            const func = extra.data.func;
            const body_len = extra.data.body_len;
            if (body_len == 0) return;
            const saved = ctx.body_scratch.items.len;
            defer ctx.body_scratch.shrinkRetainingCapacity(saved);
            if (try rewriteFieldLoadsBody(ctx, @intCast(extra.end), body_len)) {
                const new_body = ctx.body_scratch.items[saved..];
                const start: u32 = @intCast(ctx.air.extra.items.len);
                try ctx.air.extra.ensureUnusedCapacity(ctx.gpa, 2 + new_body.len);
                ctx.air.extra.appendAssumeCapacity(@backingInt(func));
                ctx.air.extra.appendAssumeCapacity(@intCast(new_body.len));
                ctx.air.extra.appendSliceAssumeCapacity(@ptrCast(new_body));
                ctx.air_instructions.items(.data)[bi].ty_pl.payload = start;
                ctx.air.instructions = ctx.air_instructions.slice();
            }
        },
        .@"try", .try_cold => {
            const extra = ctx.air.extraData(Air.Block, ctx.air_instructions.items(.data)[bi].pl_op.payload);
            const body_len = extra.data.body_len;
            if (body_len == 0) return;
            const saved = ctx.body_scratch.items.len;
            defer ctx.body_scratch.shrinkRetainingCapacity(saved);
            if (try rewriteFieldLoadsBody(ctx, @intCast(extra.end), body_len)) {
                const new_payload = try ctx.appendBlockExtra(ctx.body_scratch.items[saved..]);
                ctx.air_instructions.items(.data)[bi].pl_op.payload = new_payload;
                ctx.air.instructions = ctx.air_instructions.slice();
            }
        },
        .try_ptr, .try_ptr_cold => {
            const extra = ctx.air.extraData(Air.TryPtr, ctx.air_instructions.items(.data)[bi].ty_pl.payload);
            const ptr = extra.data.ptr;
            const body_len = extra.data.body_len;
            if (body_len == 0) return;
            const saved = ctx.body_scratch.items.len;
            defer ctx.body_scratch.shrinkRetainingCapacity(saved);
            if (try rewriteFieldLoadsBody(ctx, @intCast(extra.end), body_len)) {
                const new_body = ctx.body_scratch.items[saved..];
                const start: u32 = @intCast(ctx.air.extra.items.len);
                try ctx.air.extra.ensureUnusedCapacity(ctx.gpa, 2 + new_body.len);
                ctx.air.extra.appendAssumeCapacity(@backingInt(ptr));
                ctx.air.extra.appendAssumeCapacity(@intCast(new_body.len));
                ctx.air.extra.appendSliceAssumeCapacity(@ptrCast(new_body));
                ctx.air_instructions.items(.data)[bi].ty_pl.payload = start;
                ctx.air.instructions = ctx.air_instructions.slice();
            }
        },
        .cond_br => {
            const old_payload = ctx.air_instructions.items(.data)[bi].pl_op.payload;
            const header = ctx.air.extraData(Air.CondBr, old_payload);
            const hints = header.data.branch_hints;
            const then_start: u32 = @intCast(header.end);
            const then_len: u32 = header.data.then_body_len;
            const else_start: u32 = then_start + then_len;
            const else_len: u32 = header.data.else_body_len;

            const saved = ctx.body_scratch.items.len;
            defer ctx.body_scratch.shrinkRetainingCapacity(saved);
            const then_changed = if (then_len > 0) try rewriteFieldLoadsBody(ctx, then_start, then_len) else false;
            const else_pos = ctx.body_scratch.items.len;
            const else_changed = if (else_len > 0) try rewriteFieldLoadsBody(ctx, else_start, else_len) else false;

            if (then_changed or else_changed) {
                const new_then_len: u32 = if (then_changed) @intCast(else_pos - saved) else then_len;
                const new_else_len: u32 = if (else_changed) @intCast(ctx.body_scratch.items.len - else_pos) else else_len;
                try ctx.air.extra.ensureUnusedCapacity(ctx.gpa, 3 + new_then_len + new_else_len);
                const start: u32 = @intCast(ctx.air.extra.items.len);
                ctx.air.extra.appendAssumeCapacity(new_then_len);
                ctx.air.extra.appendAssumeCapacity(new_else_len);
                ctx.air.extra.appendAssumeCapacity(@bitCast(hints));
                if (then_changed) {
                    ctx.air.extra.appendSliceAssumeCapacity(@ptrCast(ctx.body_scratch.items[saved..else_pos]));
                } else {
                    ctx.air.extra.appendSliceAssumeCapacity(ctx.air.extra.items[then_start..][0..then_len]);
                }
                if (else_changed) {
                    ctx.air.extra.appendSliceAssumeCapacity(@ptrCast(ctx.body_scratch.items[else_pos..]));
                } else {
                    ctx.air.extra.appendSliceAssumeCapacity(ctx.air.extra.items[else_start..][0..else_len]);
                }
                ctx.air_instructions.items(.data)[bi].pl_op.payload = start;
                ctx.air.instructions = ctx.air_instructions.slice();
            }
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

            const saved = ctx.body_scratch.items.len;
            defer ctx.body_scratch.shrinkRetainingCapacity(saved);

            var any_case_changed = false;
            for (case_ranges.items) |*cr| {
                if (cr.body.len == 0) continue;
                ctx.body_scratch.shrinkRetainingCapacity(saved);
                if (try rewriteFieldLoadsBody(ctx, cr.body.start, cr.body.len)) {
                    const nb = ctx.body_scratch.items[saved..];
                    cr.new_body = .{ .start = @intCast(case_insts_buf.items.len), .len = @intCast(nb.len) };
                    cr.body_changed = true;
                    try case_insts_buf.appendSlice(ctx.gpa, nb);
                    any_case_changed = true;
                }
            }

            ctx.body_scratch.shrinkRetainingCapacity(saved);
            const else_changed = if (else_orig.len > 0) try rewriteFieldLoadsBody(ctx, else_orig.start, else_orig.len) else false;
            if (any_case_changed or else_changed) {
                const start = try emitRewrittenSwitchExtra(
                    ctx.air,
                    ctx.gpa,
                    hints,
                    case_ranges.items,
                    case_insts_buf.items,
                    else_orig,
                    ctx.body_scratch.items[saved..],
                    else_changed,
                );
                ctx.air_instructions.items(.data)[bi].pl_op.payload = start;
                ctx.air.instructions = ctx.air_instructions.slice();
            }
        },
        else => {},
    }
}

// ============================================================================
// Tagged-Union Load Splitting (`lowerUnionFieldLoads`)
// ============================================================================
//
// Transforms whole-union `.load(ptr)` (>8B auto-layout tagged unions) whose only
// uses are `.get_union_tag` and `.agg_field_val` with NO intervening memory writes
// between the `.load` and each extract into direct tag/payload loads from `ptr`.
// This eliminates 16B `vmovdqu` copies to the stack and store-to-load forwarding
// stalls on `switch (nodes[idx])`, and lets `lowerStructFieldLoads` immediately
// split small struct payloads (like `struct { lhs: u32, rhs: u32 }`).

/// Cached layout summary for a tagged union type. Computing `Type.unionGetLayout`
/// iterates every union field and queries its size/alignment; for large compiler
/// unions (e.g. `Ast.Node.Data`, `Air.Inst.Data`), caching per `InternPool.Index`
/// avoids recomputing the same layout on every `.load` and `.get_union_tag`.
const UnionMeta = struct {
    tag_ty: Type,
    tag_off: u64,
};

const UnionLoadCand = struct {
    ptr_ref: Air.Inst.Ref,
    ptr_ty: Type,
    union_ty: Type,
    tag_ty: Type,
    tag_off: u64,
    load_write_epoch: u32,
    load_loop_depth: u32,
    has_use: bool = false,
};

const UnionPayloadExtract = struct {
    load_inst: Air.Inst.Index,
    field_idx: u32,
};

const UnionLoadCtx = struct {
    pt: Zcu.PerThread,
    gpa: Allocator,
    air: *Air,
    air_instructions: std.MultiArrayList(Air.Inst),
    strip_dbg_locals: bool,
    orig_inst_count: usize,

    eligible: std.DynamicBitSetUnmanaged,
    cands: std.AutoHashMapUnmanaged(Air.Inst.Index, UnionLoadCand),
    tag_extracts: std.AutoHashMapUnmanaged(Air.Inst.Index, Air.Inst.Index),
    payload_extracts: std.AutoHashMapUnmanaged(Air.Inst.Index, UnionPayloadExtract),
    repl: []Air.Inst.Ref,
    repl_count: u32 = 0,
    body_scratch: std.ArrayListUnmanaged(Air.Inst.Index) = .empty,
    union_cache: *std.AutoHashMapUnmanaged(InternPool.Index, ?UnionMeta),
    write_epoch: u32 = 0,
    loop_depth: u32 = 0,

    fn disqualify(ctx: *UnionLoadCtx, ref: Air.Inst.Ref) void {
        const idx = ref.toIndexAllowNone() orelse return;
        const bi = @backingInt(idx);
        if (bi < ctx.orig_inst_count) {
            ctx.eligible.unset(bi);
        }
    }

    fn resolveRepl(ctx: *const UnionLoadCtx, ref: Air.Inst.Ref) Air.Inst.Ref {
        var cur = ref;
        var steps: u32 = 0;
        while (steps < 16) : (steps += 1) {
            const idx = cur.toIndexAllowNone() orelse return cur;
            const bi = @backingInt(idx);
            if (bi >= ctx.repl.len) return cur;
            const next = ctx.repl[bi];
            if (next == .none) return cur;
            cur = next;
        }
        return cur;
    }

    fn appendInst(ctx: *UnionLoadCtx, tag: Air.Inst.Tag, data: Air.Inst.Data) Allocator.Error!Air.Inst.Index {
        const idx: Air.Inst.Index = @fromBackingInt(@as(u32, @intCast(ctx.air_instructions.len)));
        try ctx.air_instructions.append(ctx.gpa, .{ .tag = tag, .data = data });
        ctx.air.instructions = ctx.air_instructions.slice();
        return idx;
    }

    fn appendBlockExtra(ctx: *UnionLoadCtx, body: []const Air.Inst.Index) Allocator.Error!u32 {
        const start: u32 = @intCast(ctx.air.extra.items.len);
        try ctx.air.extra.ensureUnusedCapacity(ctx.gpa, 1 + body.len);
        ctx.air.extra.appendAssumeCapacity(@intCast(body.len));
        ctx.air.extra.appendSliceAssumeCapacity(@ptrCast(body));
        return start;
    }
};

fn isMemoryWriteTag(tag: Air.Inst.Tag) bool {
    return switch (tag) {
        .store,
        .store_safe,
        .call,
        .call_always_tail,
        .call_never_tail,
        .call_never_inline,
        .legalize_compiler_rt_call,
        .memcpy,
        .memset,
        .memset_safe,
        .memmove,
        .set_union_tag,
        .optional_payload_ptr_set,
        .errunion_payload_ptr_set,
        .atomic_store_unordered,
        .atomic_store_monotonic,
        .atomic_store_release,
        .atomic_store_seq_cst,
        .atomic_rmw,
        .cmpxchg_strong,
        .cmpxchg_weak,
        .assembly,
        .legalize_vec_store_elem,
        => true,
        else => false,
    };
}

fn lowerUnionFieldLoads(
    pt: Zcu.PerThread,
    air: *Air,
    opt_mode: std.builtin.OptimizeMode,
    union_cache: *std.AutoHashMapUnmanaged(InternPool.Index, ?UnionMeta),
) Allocator.Error!bool {
    const zcu = pt.zcu;
    const gpa = zcu.gpa;
    const inst_count = air.instructions.len;
    if (inst_count == 0) return false;

    var eligible = try std.DynamicBitSetUnmanaged.initEmpty(gpa, inst_count);
    defer eligible.deinit(gpa);

    const repl = try gpa.alloc(Air.Inst.Ref, inst_count);
    defer gpa.free(repl);
    @memset(repl, .none);

    var ctx: UnionLoadCtx = .{
        .pt = pt,
        .gpa = gpa,
        .air = air,
        .air_instructions = air.instructions.toMultiArrayList(),
        .strip_dbg_locals = (opt_mode != .debug),
        .orig_inst_count = inst_count,
        .eligible = eligible,
        .cands = .empty,
        .tag_extracts = .empty,
        .payload_extracts = .empty,
        .repl = repl,
        .union_cache = union_cache,
    };
    defer {
        air.instructions = ctx.air_instructions.slice();
        ctx.cands.deinit(gpa);
        ctx.tag_extracts.deinit(gpa);
        ctx.payload_extracts.deinit(gpa);
        ctx.body_scratch.deinit(gpa);
    }

    try scanUnionLoadsBody(&ctx, air.getMainBody());

    var surviving: usize = 0;
    {
        var it = ctx.cands.iterator();
        while (it.next()) |entry| {
            const bi = @backingInt(entry.key_ptr.*);
            if (!ctx.eligible.isSet(bi)) continue;
            if (!entry.value_ptr.has_use) {
                ctx.eligible.unset(bi);
                continue;
            }
            surviving += 1;
        }
    }
    if (surviving == 0) return false;

    const main_idx = ctx.air.extra.items[@backingInt(Air.ExtraIndex.main_block)];
    const main_extra = ctx.air.extraData(Air.Block, main_idx);
    if (main_extra.data.body_len == 0) return false;
    const saved = ctx.body_scratch.items.len;
    defer ctx.body_scratch.shrinkRetainingCapacity(saved);
    if (try rewriteUnionLoadsBody(&ctx, @intCast(main_extra.end), main_extra.data.body_len)) {
        const new_payload = try ctx.appendBlockExtra(ctx.body_scratch.items[saved..]);
        ctx.air.extra.items[@backingInt(Air.ExtraIndex.main_block)] = new_payload;
    }
    return true;
}

fn disqualifyUnionLoadCallback(ctx: *UnionLoadCtx, ref_ptr: *Air.Inst.Ref) void {
    ctx.disqualify(ref_ptr.*);
}

fn rewriteUnionLoadOperandCallback(ctx: *UnionLoadCtx, ref_ptr: *Air.Inst.Ref) void {
    ref_ptr.* = ctx.resolveRepl(ref_ptr.*);
}

fn scanUnionLoadsBody(ctx: *UnionLoadCtx, body: []const Air.Inst.Index) Allocator.Error!void {
    const zcu = ctx.pt.zcu;
    const ip = &zcu.intern_pool;
    const tags = ctx.air.instructions.items(.tag);
    const datas = ctx.air.instructions.items(.data);

    for (body) |inst| {
        const bi = @backingInt(inst);
        const tag = tags[bi];
        switch (tag) {
            .load => {
                const ty_op = datas[bi].ty_op;
                ctx.disqualify(ty_op.operand);
                const ptr_ty = ctx.air.typeOf(ty_op.operand, ip);
                if (ptr_ty.zigTypeTag(zcu) == .pointer and
                    ptr_ty.ptrSize(zcu) == .one and
                    !ptr_ty.isVolatilePtr(zcu) and
                    ptr_ty.ptrAddressSpace(zcu) == .generic)
                {
                    const union_ty = ptr_ty.childType(zcu);
                    if (union_ty.zigTypeTag(zcu) == .@"union") {
                        const meta_opt: ?UnionMeta = if (ctx.union_cache.get(union_ty.toIntern())) |cached|
                            cached
                        else cached_blk: {
                            var computed: ?UnionMeta = null;
                            if (union_ty.containerLayout(zcu) == .auto and union_ty.hasRuntimeBits(zcu)) {
                                if (zcu.typeToUnion(union_ty)) |union_obj| {
                                    if (union_obj.has_runtime_tag) {
                                        const tag_ty: Type = .fromInterned(union_obj.enum_tag_type);
                                        if (tag_ty.hasRuntimeBits(zcu)) {
                                            const layout = union_ty.unionGetLayout(zcu);
                                            if (layout.tag_size > 0 and
                                                layout.payload_size > 0 and
                                                layout.abi_size > 8)
                                            {
                                                computed = .{
                                                    .tag_ty = tag_ty,
                                                    .tag_off = layout.tagOffset(),
                                                };
                                            }
                                        }
                                    }
                                }
                            }
                            try ctx.union_cache.put(ctx.gpa, union_ty.toIntern(), computed);
                            break :cached_blk computed;
                        };
                        if (meta_opt) |meta| {
                            ctx.eligible.set(bi);
                            try ctx.cands.put(ctx.gpa, inst, .{
                                .ptr_ref = ty_op.operand,
                                .ptr_ty = ptr_ty,
                                .union_ty = union_ty,
                                .tag_ty = meta.tag_ty,
                                .tag_off = meta.tag_off,
                                .load_write_epoch = ctx.write_epoch,
                                .load_loop_depth = ctx.loop_depth,
                            });
                        }
                    }
                }
            },
            .get_union_tag => {
                const ty_op = datas[bi].ty_op;
                if (ty_op.operand.toIndexAllowNone()) |op_idx| {
                    const op_bi = @backingInt(op_idx);
                    if (op_bi < ctx.orig_inst_count and ctx.eligible.isSet(op_bi)) {
                        const cand = ctx.cands.getPtr(op_idx).?;
                        if (ctx.write_epoch == cand.load_write_epoch and
                            ctx.loop_depth == cand.load_loop_depth)
                        {
                            cand.has_use = true;
                            try ctx.tag_extracts.put(ctx.gpa, inst, op_idx);
                            continue;
                        }
                    }
                }
                ctx.disqualify(ty_op.operand);
            },
            .agg_field_val => {
                const ty_pl = datas[bi].ty_pl;
                const extra = ctx.air.extraData(Air.StructField, ty_pl.payload).data;
                if (extra.struct_operand.toIndexAllowNone()) |op_idx| {
                    const op_bi = @backingInt(op_idx);
                    if (op_bi < ctx.orig_inst_count and ctx.eligible.isSet(op_bi)) {
                        const cand = ctx.cands.getPtr(op_idx).?;
                        const field_ty = cand.union_ty.fieldType(extra.field_index, zcu);
                        if (ctx.write_epoch == cand.load_write_epoch and
                            ctx.loop_depth == cand.load_loop_depth and
                            field_ty.hasRuntimeBits(zcu))
                        {
                            cand.has_use = true;
                            try ctx.payload_extracts.put(ctx.gpa, inst, .{
                                .load_inst = op_idx,
                                .field_idx = extra.field_index,
                            });
                            continue;
                        }
                    }
                }
                ctx.disqualify(extra.struct_operand);
            },
            .dbg_var_val => {
                if (!ctx.strip_dbg_locals) {
                    ctx.disqualify(datas[bi].pl_op.operand);
                }
            },
            .block => try scanUnionLoadsBody(ctx, ctx.air.unwrapBlock(inst).body),
            .dbg_inline_block => try scanUnionLoadsBody(ctx, ctx.air.unwrapDbgBlock(inst).body),
            .loop => {
                ctx.loop_depth +|= 1;
                try scanUnionLoadsBody(ctx, ctx.air.unwrapBlock(inst).body);
                ctx.loop_depth -= 1;
                ctx.write_epoch +|= 1;
            },
            .cond_br => {
                const cb = ctx.air.unwrapCondBr(inst);
                ctx.disqualify(cb.condition);
                const saved = ctx.write_epoch;
                try scanUnionLoadsBody(ctx, cb.then_body);
                const then_epoch = ctx.write_epoch;
                ctx.write_epoch = saved;
                try scanUnionLoadsBody(ctx, cb.else_body);
                ctx.write_epoch = @max(then_epoch, ctx.write_epoch);
            },
            .switch_br, .loop_switch_br => {
                const sw = ctx.air.unwrapSwitch(inst);
                ctx.disqualify(sw.operand);
                const is_loop = (tag == .loop_switch_br);
                if (is_loop) ctx.loop_depth +|= 1;
                const saved = ctx.write_epoch;
                var max_epoch = saved;
                var it = sw.iterateCases();
                while (it.next()) |case| {
                    ctx.write_epoch = saved;
                    try scanUnionLoadsBody(ctx, case.body);
                    max_epoch = @max(max_epoch, ctx.write_epoch);
                }
                const eb = it.elseBody();
                if (eb.len > 0) {
                    ctx.write_epoch = saved;
                    try scanUnionLoadsBody(ctx, eb);
                    max_epoch = @max(max_epoch, ctx.write_epoch);
                }
                if (is_loop) {
                    ctx.loop_depth -= 1;
                    ctx.write_epoch = max_epoch +| 1;
                } else {
                    ctx.write_epoch = max_epoch;
                }
            },
            .@"try", .try_cold => {
                const tr = ctx.air.unwrapTry(inst);
                ctx.disqualify(tr.error_union);
                const saved = ctx.write_epoch;
                try scanUnionLoadsBody(ctx, tr.else_body);
                ctx.write_epoch = @max(saved, ctx.write_epoch);
            },
            .try_ptr, .try_ptr_cold => {
                const tr = ctx.air.unwrapTryPtr(inst);
                ctx.disqualify(tr.error_union_ptr);
                const saved = ctx.write_epoch;
                try scanUnionLoadsBody(ctx, tr.else_body);
                ctx.write_epoch = @max(saved, ctx.write_epoch);
            },
            else => {
                if (ctx.cands.count() != 0) {
                    air_walk.forEachOperandAir(zcu, ctx.air, inst, ctx, disqualifyUnionLoadCallback);
                }
                if (isMemoryWriteTag(tag)) {
                    ctx.write_epoch +|= 1;
                }
            },
        }
    }
}

fn rewriteUnionLoadsBody(
    ctx: *UnionLoadCtx,
    body_start: u32,
    body_len: u32,
) Allocator.Error!bool {
    const pt = ctx.pt;
    const zcu = pt.zcu;
    var list_changed = false;

    for (0..body_len) |i| {
        const inst: Air.Inst.Index = @fromBackingInt(ctx.air.extra.items[body_start + i]);
        ctx.air.instructions = ctx.air_instructions.slice();
        const bi = @backingInt(inst);
        const tag = ctx.air.instructions.items(.tag)[bi];

        if (tag == .load and bi < ctx.orig_inst_count and ctx.eligible.isSet(bi)) {
            list_changed = true;
            continue;
        }

        if (tag == .get_union_tag and ctx.tag_extracts.count() != 0) {
            if (ctx.tag_extracts.get(inst)) |load_inst| {
                if (ctx.eligible.isSet(@backingInt(load_inst))) {
                    const cand = ctx.cands.get(load_inst).?;
                    const ptr_ref = ctx.resolveRepl(cand.ptr_ref);
                    const tag_off = cand.tag_off;
                    const ptr_align = cand.ptr_ty.ptrAlignment(zcu);
                    const is_const = cand.ptr_ty.isConstPtr(zcu);
                    const tag_align = ptr_align.offset(tag_off);
                    const nat_align = cand.tag_ty.abiAlignment(zcu);
                    const align_flag: InternPool.Alignment = if (tag_align == nat_align) .none else tag_align;
                    const tag_ptr_ty = try pt.ptrType(.{
                        .child = cand.tag_ty.toIntern(),
                        .flags = .{ .size = .one, .is_const = is_const, .alignment = align_flag },
                    });
                    const tag_ptr = if (tag_off == 0)
                        try ctx.appendInst(.ptr_cast, .{ .ty_op = .{ .ty = tag_ptr_ty, .operand = ptr_ref } })
                    else blk: {
                        const byte_ptr_ty = try pt.ptrType(.{
                            .child = .u8_type,
                            .flags = .{ .size = .many, .is_const = is_const, .alignment = .none },
                        });
                        const bp = try ctx.appendInst(.ptr_cast, .{ .ty_op = .{ .ty = byte_ptr_ty, .operand = ptr_ref } });
                        try ctx.body_scratch.append(ctx.gpa, bp);
                        const off_val = try pt.intValue(.usize, tag_off);
                        const add_payload: u32 = @intCast(ctx.air.extra.items.len);
                        try ctx.air.extra.appendSlice(ctx.gpa, &.{
                            @backingInt(bp.toRef()),
                            @backingInt(Air.internedToRef(off_val.toIntern())),
                        });
                        const op = try ctx.appendInst(.ptr_add, .{ .ty_pl = .{ .ty = byte_ptr_ty, .payload = add_payload } });
                        try ctx.body_scratch.append(ctx.gpa, op);
                        break :blk try ctx.appendInst(.ptr_cast, .{ .ty_op = .{ .ty = tag_ptr_ty, .operand = op.toRef() } });
                    };
                    try ctx.body_scratch.append(ctx.gpa, tag_ptr);
                    const tag_load = try ctx.appendInst(.load, .{ .ty_op = .{ .ty = cand.tag_ty, .operand = tag_ptr.toRef() } });
                    try ctx.body_scratch.append(ctx.gpa, tag_load);
                    ctx.repl[bi] = tag_load.toRef();
                    ctx.repl_count += 1;
                    list_changed = true;
                    continue;
                }
            }
        }

        if (tag == .agg_field_val and ctx.payload_extracts.count() != 0) {
            if (ctx.payload_extracts.get(inst)) |ex| {
                if (ctx.eligible.isSet(@backingInt(ex.load_inst))) {
                    const cand = ctx.cands.get(ex.load_inst).?;
                    const ptr_ref = ctx.resolveRepl(cand.ptr_ref);
                    const ptr_align = cand.ptr_ty.ptrAlignment(zcu);
                    const is_const = cand.ptr_ty.isConstPtr(zcu);
                    const field_ty = cand.union_ty.fieldType(ex.field_idx, zcu);
                    const field_off = cand.union_ty.structFieldOffset(ex.field_idx, zcu);
                    const field_align = ptr_align.offset(field_off);
                    const nat_align = field_ty.abiAlignment(zcu);
                    const align_flag: InternPool.Alignment = if (field_align == nat_align) .none else field_align;
                    const field_ptr_ty = try pt.ptrType(.{
                        .child = field_ty.toIntern(),
                        .flags = .{ .size = .one, .is_const = is_const, .alignment = align_flag },
                    });
                    const fp = switch (ex.field_idx) {
                        0 => try ctx.appendInst(.struct_field_ptr_index_0, .{ .ty_op = .{ .ty = field_ptr_ty, .operand = ptr_ref } }),
                        1 => try ctx.appendInst(.struct_field_ptr_index_1, .{ .ty_op = .{ .ty = field_ptr_ty, .operand = ptr_ref } }),
                        2 => try ctx.appendInst(.struct_field_ptr_index_2, .{ .ty_op = .{ .ty = field_ptr_ty, .operand = ptr_ref } }),
                        3 => try ctx.appendInst(.struct_field_ptr_index_3, .{ .ty_op = .{ .ty = field_ptr_ty, .operand = ptr_ref } }),
                        else => blk: {
                            const payload: u32 = @intCast(ctx.air.extra.items.len);
                            try ctx.air.extra.appendSlice(ctx.gpa, &.{ @backingInt(ptr_ref), ex.field_idx });
                            break :blk try ctx.appendInst(.struct_field_ptr, .{ .ty_pl = .{ .ty = field_ptr_ty, .payload = payload } });
                        },
                    };
                    try ctx.body_scratch.append(ctx.gpa, fp);
                    const fv = try ctx.appendInst(.load, .{ .ty_op = .{ .ty = field_ty, .operand = fp.toRef() } });
                    try ctx.body_scratch.append(ctx.gpa, fv);
                    ctx.repl[bi] = fv.toRef();
                    ctx.repl_count += 1;
                    list_changed = true;
                    continue;
                }
            }
        }

        if (tag == .dbg_var_val and ctx.strip_dbg_locals) {
            const op = ctx.air.instructions.items(.data)[bi].pl_op.operand;
            if (op.toIndexAllowNone()) |op_idx| {
                if (@backingInt(op_idx) < ctx.orig_inst_count and ctx.eligible.isSet(@backingInt(op_idx))) {
                    list_changed = true;
                    continue;
                }
            }
        }

        if (ctx.repl_count != 0) {
            air_walk.forEachOperandAir(zcu, ctx.air, inst, ctx, rewriteUnionLoadOperandCallback);
        }
        try rewriteUnionLoadChildBodies(ctx, inst);
        try ctx.body_scratch.append(ctx.gpa, inst);
    }
    return list_changed;
}

fn rewriteUnionLoadChildBodies(ctx: *UnionLoadCtx, inst: Air.Inst.Index) Allocator.Error!void {
    ctx.air.instructions = ctx.air_instructions.slice();
    const bi = @backingInt(inst);
    const tag = ctx.air.instructions.items(.tag)[bi];
    switch (tag) {
        .block, .loop => {
            const extra = ctx.air.extraData(Air.Block, ctx.air_instructions.items(.data)[bi].ty_pl.payload);
            const body_len = extra.data.body_len;
            if (body_len == 0) return;
            const saved = ctx.body_scratch.items.len;
            defer ctx.body_scratch.shrinkRetainingCapacity(saved);
            if (try rewriteUnionLoadsBody(ctx, @intCast(extra.end), body_len)) {
                const new_payload = try ctx.appendBlockExtra(ctx.body_scratch.items[saved..]);
                ctx.air_instructions.items(.data)[bi].ty_pl.payload = new_payload;
                ctx.air.instructions = ctx.air_instructions.slice();
            }
        },
        .dbg_inline_block => {
            const extra = ctx.air.extraData(Air.DbgInlineBlock, ctx.air_instructions.items(.data)[bi].ty_pl.payload);
            const func = extra.data.func;
            const body_len = extra.data.body_len;
            if (body_len == 0) return;
            const saved = ctx.body_scratch.items.len;
            defer ctx.body_scratch.shrinkRetainingCapacity(saved);
            if (try rewriteUnionLoadsBody(ctx, @intCast(extra.end), body_len)) {
                const new_body = ctx.body_scratch.items[saved..];
                const start: u32 = @intCast(ctx.air.extra.items.len);
                try ctx.air.extra.ensureUnusedCapacity(ctx.gpa, 2 + new_body.len);
                ctx.air.extra.appendAssumeCapacity(@backingInt(func));
                ctx.air.extra.appendAssumeCapacity(@intCast(new_body.len));
                ctx.air.extra.appendSliceAssumeCapacity(@ptrCast(new_body));
                ctx.air_instructions.items(.data)[bi].ty_pl.payload = start;
                ctx.air.instructions = ctx.air_instructions.slice();
            }
        },
        .@"try", .try_cold => {
            const extra = ctx.air.extraData(Air.Block, ctx.air_instructions.items(.data)[bi].pl_op.payload);
            const body_len = extra.data.body_len;
            if (body_len == 0) return;
            const saved = ctx.body_scratch.items.len;
            defer ctx.body_scratch.shrinkRetainingCapacity(saved);
            if (try rewriteUnionLoadsBody(ctx, @intCast(extra.end), body_len)) {
                const new_payload = try ctx.appendBlockExtra(ctx.body_scratch.items[saved..]);
                ctx.air_instructions.items(.data)[bi].pl_op.payload = new_payload;
                ctx.air.instructions = ctx.air_instructions.slice();
            }
        },
        .try_ptr, .try_ptr_cold => {
            const extra = ctx.air.extraData(Air.TryPtr, ctx.air_instructions.items(.data)[bi].ty_pl.payload);
            const ptr = extra.data.ptr;
            const body_len = extra.data.body_len;
            if (body_len == 0) return;
            const saved = ctx.body_scratch.items.len;
            defer ctx.body_scratch.shrinkRetainingCapacity(saved);
            if (try rewriteUnionLoadsBody(ctx, @intCast(extra.end), body_len)) {
                const new_body = ctx.body_scratch.items[saved..];
                const start: u32 = @intCast(ctx.air.extra.items.len);
                try ctx.air.extra.ensureUnusedCapacity(ctx.gpa, 2 + new_body.len);
                ctx.air.extra.appendAssumeCapacity(@backingInt(ptr));
                ctx.air.extra.appendAssumeCapacity(@intCast(new_body.len));
                ctx.air.extra.appendSliceAssumeCapacity(@ptrCast(new_body));
                ctx.air_instructions.items(.data)[bi].ty_pl.payload = start;
                ctx.air.instructions = ctx.air_instructions.slice();
            }
        },
        .cond_br => {
            const old_payload = ctx.air_instructions.items(.data)[bi].pl_op.payload;
            const header = ctx.air.extraData(Air.CondBr, old_payload);
            const hints = header.data.branch_hints;
            const then_start: u32 = @intCast(header.end);
            const then_len: u32 = header.data.then_body_len;
            const else_start: u32 = then_start + then_len;
            const else_len: u32 = header.data.else_body_len;

            const saved = ctx.body_scratch.items.len;
            defer ctx.body_scratch.shrinkRetainingCapacity(saved);
            const then_changed = if (then_len > 0) try rewriteUnionLoadsBody(ctx, then_start, then_len) else false;
            const else_pos = ctx.body_scratch.items.len;
            const else_changed = if (else_len > 0) try rewriteUnionLoadsBody(ctx, else_start, else_len) else false;

            if (then_changed or else_changed) {
                const new_then_len: u32 = if (then_changed) @intCast(else_pos - saved) else then_len;
                const new_else_len: u32 = if (else_changed) @intCast(ctx.body_scratch.items.len - else_pos) else else_len;
                try ctx.air.extra.ensureUnusedCapacity(ctx.gpa, 3 + new_then_len + new_else_len);
                const start: u32 = @intCast(ctx.air.extra.items.len);
                ctx.air.extra.appendAssumeCapacity(new_then_len);
                ctx.air.extra.appendAssumeCapacity(new_else_len);
                ctx.air.extra.appendAssumeCapacity(@bitCast(hints));
                if (then_changed) {
                    ctx.air.extra.appendSliceAssumeCapacity(@ptrCast(ctx.body_scratch.items[saved..else_pos]));
                } else {
                    ctx.air.extra.appendSliceAssumeCapacity(ctx.air.extra.items[then_start..][0..then_len]);
                }
                if (else_changed) {
                    ctx.air.extra.appendSliceAssumeCapacity(@ptrCast(ctx.body_scratch.items[else_pos..]));
                } else {
                    ctx.air.extra.appendSliceAssumeCapacity(ctx.air.extra.items[else_start..][0..else_len]);
                }
                ctx.air_instructions.items(.data)[bi].pl_op.payload = start;
                ctx.air.instructions = ctx.air_instructions.slice();
            }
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

            const saved = ctx.body_scratch.items.len;
            defer ctx.body_scratch.shrinkRetainingCapacity(saved);

            var any_case_changed = false;
            for (case_ranges.items) |*cr| {
                if (cr.body.len == 0) continue;
                ctx.body_scratch.shrinkRetainingCapacity(saved);
                if (try rewriteUnionLoadsBody(ctx, cr.body.start, cr.body.len)) {
                    const nb = ctx.body_scratch.items[saved..];
                    cr.new_body = .{ .start = @intCast(case_insts_buf.items.len), .len = @intCast(nb.len) };
                    cr.body_changed = true;
                    try case_insts_buf.appendSlice(ctx.gpa, nb);
                    any_case_changed = true;
                }
            }

            ctx.body_scratch.shrinkRetainingCapacity(saved);
            const else_changed = if (else_orig.len > 0) try rewriteUnionLoadsBody(ctx, else_orig.start, else_orig.len) else false;
            if (any_case_changed or else_changed) {
                const start = try emitRewrittenSwitchExtra(
                    ctx.air,
                    ctx.gpa,
                    hints,
                    case_ranges.items,
                    case_insts_buf.items,
                    else_orig,
                    ctx.body_scratch.items[saved..],
                    else_changed,
                );
                ctx.air_instructions.items(.data)[bi].pl_op.payload = start;
                ctx.air.instructions = ctx.air_instructions.slice();
            }
        },
        else => {},
    }
}

// ============================================================================
// Small-Struct Block Scalarization (`scalarizeStructBlocks`)
// ============================================================================
//
// Transforms `%b = block(S)` where `S` is a non-packed struct (`abiSize > 8`,
// `1 <= field_count <= 4`, all runtime fields `<= 8B`) whose only live uses are
// `.agg_field_val(%b, fi)` into per-field scalar `.alloc(*FieldTy)`s + `block(void)`.
// Unused fields are not allocated or stored (dead-field elimination across block joins),
// and live fields become independent scalar `.alloc`s that `dataflow` + Tier 2 pin in GPRs.

const max_block_sroa_fields: usize = 4;

const StructBlockCand = struct {
    struct_ty: Type,
    field_count: u32,
    is_slice: bool = false,
    br_count: u32 = 0,
    used_mask: u4 = 0,
    field_tys: [max_block_sroa_fields]Type = undefined,
    field_has_bits: [max_block_sroa_fields]bool = @splat(false),
    field_opv_ref: [max_block_sroa_fields]Air.Inst.Ref = @splat(.none),
    field_allocs: [max_block_sroa_fields]?Air.Inst.Index = @splat(null),
};

const StructBlockExtract = struct {
    blk: Air.Inst.Index,
    field_idx: u2,
};

const StructBlockCtx = struct {
    pt: Zcu.PerThread,
    gpa: Allocator,
    air: *Air,
    air_instructions: std.MultiArrayList(Air.Inst),
    strip_dbg_locals: bool,
    orig_inst_count: usize,
    use_counts: []u32,

    eligible: std.DynamicBitSetUnmanaged,
    cands: std.AutoHashMapUnmanaged(Air.Inst.Index, StructBlockCand),
    extracts: std.AutoHashMapUnmanaged(Air.Inst.Index, StructBlockExtract),
    agg_stores: std.AutoHashMapUnmanaged(Air.Inst.Index, Air.Inst.Index),
    dead_aggs: std.DynamicBitSetUnmanaged,
    repl: []Air.Inst.Ref,
    repl_count: u32 = 0,
    body_scratch: std.ArrayListUnmanaged(Air.Inst.Index) = .empty,

    fn disqualify(ctx: *StructBlockCtx, ref: Air.Inst.Ref) void {
        const idx = ref.toIndexAllowNone() orelse return;
        const bi = @backingInt(idx);
        if (bi < ctx.orig_inst_count) {
            ctx.eligible.unset(bi);
        }
    }

    fn resolveRepl(ctx: *const StructBlockCtx, ref: Air.Inst.Ref) Air.Inst.Ref {
        var cur = ref;
        var steps: u32 = 0;
        while (steps < 16) : (steps += 1) {
            const idx = cur.toIndexAllowNone() orelse return cur;
            const bi = @backingInt(idx);
            if (bi >= ctx.repl.len) return cur;
            const next = ctx.repl[bi];
            if (next == .none) return cur;
            cur = next;
        }
        return cur;
    }

    fn appendInst(ctx: *StructBlockCtx, tag: Air.Inst.Tag, data: Air.Inst.Data) Allocator.Error!Air.Inst.Index {
        const idx: Air.Inst.Index = @fromBackingInt(@as(u32, @intCast(ctx.air_instructions.len)));
        try ctx.air_instructions.append(ctx.gpa, .{ .tag = tag, .data = data });
        ctx.air.instructions = ctx.air_instructions.slice();
        return idx;
    }

    fn appendBlockExtra(ctx: *StructBlockCtx, body: []const Air.Inst.Index) Allocator.Error!u32 {
        const start: u32 = @intCast(ctx.air.extra.items.len);
        try ctx.air.extra.ensureUnusedCapacity(ctx.gpa, 1 + body.len);
        ctx.air.extra.appendAssumeCapacity(@intCast(body.len));
        ctx.air.extra.appendSliceAssumeCapacity(@ptrCast(body));
        return start;
    }
};

fn countStructBlockUses(zcu: *const Zcu, air: *Air, body: []const Air.Inst.Index, use_counts: []u32) void {
    const UC = struct { counts: []u32 };
    var u: UC = .{ .counts = use_counts };
    const tags = air.instructions.items(.tag);
    for (body) |inst| {
        air_walk.forEachOperandAir(zcu, air, inst, &u, struct {
            fn cb(c: *UC, ref_ptr: *Air.Inst.Ref) void {
                if (ref_ptr.toIndexAllowNone()) |idx| {
                    const raw = @backingInt(idx);
                    if (raw < c.counts.len) c.counts[raw] += 1;
                }
            }
        }.cb);
        switch (tags[@backingInt(inst)]) {
            .block, .loop => countStructBlockUses(zcu, air, air.unwrapBlock(inst).body, use_counts),
            .dbg_inline_block => countStructBlockUses(zcu, air, air.unwrapDbgBlock(inst).body, use_counts),
            .@"try", .try_cold => countStructBlockUses(zcu, air, air.unwrapTry(inst).else_body, use_counts),
            .try_ptr, .try_ptr_cold => countStructBlockUses(zcu, air, air.unwrapTryPtr(inst).else_body, use_counts),
            .cond_br => {
                const cb = air.unwrapCondBr(inst);
                countStructBlockUses(zcu, air, cb.then_body, use_counts);
                countStructBlockUses(zcu, air, cb.else_body, use_counts);
            },
            .switch_br, .loop_switch_br => {
                const sw = air.unwrapSwitch(inst);
                var it = sw.iterateCases();
                while (it.next()) |case| countStructBlockUses(zcu, air, case.body, use_counts);
                const eb = it.elseBody();
                if (eb.len > 0) countStructBlockUses(zcu, air, eb, use_counts);
            },
            else => {},
        }
    }
}

fn hasStructBlockOrAggStoreCandidate(zcu: *const Zcu, air: *const Air, body: []const Air.Inst.Index) bool {
    const ip = &zcu.intern_pool;
    const tags = air.instructions.items(.tag);
    for (body) |inst| {
        const bi = @backingInt(inst);
        switch (tags[bi]) {
            .block => {
                const blk_ty = air.typeOfIndex(inst, ip);
                if (blk_ty.hasRuntimeBits(zcu) and blk_ty.abiSize(zcu) > 8) {
                    const zt = blk_ty.zigTypeTag(zcu);
                    if (zt == .@"struct" and blk_ty.containerLayout(zcu) != .@"packed") {
                        const fc = blk_ty.structFieldCount(zcu);
                        if (fc > 0 and fc <= max_block_sroa_fields) return true;
                    } else if (zt == .pointer and blk_ty.ptrSize(zcu) == .slice) {
                        return true;
                    }
                }
                if (hasStructBlockOrAggStoreCandidate(zcu, air, air.unwrapBlock(inst).body)) return true;
            },
            .store, .store_safe => {
                const rhs = air.instructions.items(.data)[bi].bin_op.rhs;
                if (rhs.toIndexAllowNone()) |rhs_idx| {
                    if (tags[@backingInt(rhs_idx)] == .aggregate_init) return true;
                }
            },
            .loop => if (hasStructBlockOrAggStoreCandidate(zcu, air, air.unwrapBlock(inst).body)) return true,
            .dbg_inline_block => if (hasStructBlockOrAggStoreCandidate(zcu, air, air.unwrapDbgBlock(inst).body)) return true,
            .@"try", .try_cold => if (hasStructBlockOrAggStoreCandidate(zcu, air, air.unwrapTry(inst).else_body)) return true,
            .try_ptr, .try_ptr_cold => if (hasStructBlockOrAggStoreCandidate(zcu, air, air.unwrapTryPtr(inst).else_body)) return true,
            .cond_br => {
                const cb = air.unwrapCondBr(inst);
                if (hasStructBlockOrAggStoreCandidate(zcu, air, cb.then_body)) return true;
                if (hasStructBlockOrAggStoreCandidate(zcu, air, cb.else_body)) return true;
            },
            .switch_br, .loop_switch_br => {
                const sw = air.unwrapSwitch(inst);
                var it = sw.iterateCases();
                while (it.next()) |case| {
                    if (hasStructBlockOrAggStoreCandidate(zcu, air, case.body)) return true;
                }
                const eb = it.elseBody();
                if (eb.len > 0 and hasStructBlockOrAggStoreCandidate(zcu, air, eb)) return true;
            },
            else => {},
        }
    }
    return false;
}

fn scalarizeStructBlocks(
    pt: Zcu.PerThread,
    air: *Air,
    opt_mode: std.builtin.OptimizeMode,
) Allocator.Error!bool {
    const zcu = pt.zcu;
    const gpa = zcu.gpa;
    const inst_count = air.instructions.len;
    if (inst_count < 2) return false;
    if (!hasStructBlockOrAggStoreCandidate(zcu, air, air.getMainBody())) return false;

    const use_counts = try gpa.alloc(u32, inst_count);
    defer gpa.free(use_counts);
    @memset(use_counts, 0);
    countStructBlockUses(zcu, air, air.getMainBody(), use_counts);

    var eligible = try std.DynamicBitSetUnmanaged.initEmpty(gpa, inst_count);
    defer eligible.deinit(gpa);

    var dead_aggs = try std.DynamicBitSetUnmanaged.initEmpty(gpa, inst_count);
    defer dead_aggs.deinit(gpa);

    const repl = try gpa.alloc(Air.Inst.Ref, inst_count);
    defer gpa.free(repl);
    @memset(repl, .none);

    var ctx: StructBlockCtx = .{
        .pt = pt,
        .gpa = gpa,
        .air = air,
        .air_instructions = air.instructions.toMultiArrayList(),
        .strip_dbg_locals = (opt_mode != .debug),
        .orig_inst_count = inst_count,
        .use_counts = use_counts,
        .eligible = eligible,
        .cands = .empty,
        .extracts = .empty,
        .agg_stores = .empty,
        .dead_aggs = dead_aggs,
        .repl = repl,
    };
    defer {
        air.instructions = ctx.air_instructions.slice();
        ctx.cands.deinit(gpa);
        ctx.extracts.deinit(gpa);
        ctx.agg_stores.deinit(gpa);
        ctx.body_scratch.deinit(gpa);
    }

    try scanStructBlocksBody(&ctx, air.getMainBody());

    var surviving: usize = 0;
    {
        var it = ctx.cands.iterator();
        while (it.next()) |entry| {
            const bi = @backingInt(entry.key_ptr.*);
            if (!ctx.eligible.isSet(bi)) continue;
            if (entry.value_ptr.br_count == 0) {
                ctx.eligible.unset(bi);
                continue;
            }
            surviving += 1;
        }
    }
    if (surviving == 0 and ctx.agg_stores.count() == 0) return false;

    // Pre-create per-field `.alloc(*FieldTy)` only for used runtime fields.
    {
        var it = ctx.cands.iterator();
        while (it.next()) |entry| {
            const blk_idx = entry.key_ptr.*;
            if (!ctx.eligible.isSet(@backingInt(blk_idx))) continue;
            const cand = entry.value_ptr;
            for (0..cand.field_count) |fi| {
                if ((cand.used_mask & (@as(u4, 1) << @intCast(fi))) == 0) continue;
                if (!cand.field_has_bits[fi]) continue;
                const field_ptr_ty = try pt.ptrType(.{
                    .child = cand.field_tys[fi].toIntern(),
                    .flags = .{ .size = .one },
                });
                cand.field_allocs[fi] = try ctx.appendInst(.alloc, .{ .ty = field_ptr_ty });
            }
        }
    }

    const main_idx = ctx.air.extra.items[@backingInt(Air.ExtraIndex.main_block)];
    const main_extra = ctx.air.extraData(Air.Block, main_idx);
    if (main_extra.data.body_len == 0) return false;
    const saved = ctx.body_scratch.items.len;
    defer ctx.body_scratch.shrinkRetainingCapacity(saved);
    if (try rewriteStructBlocksBody(&ctx, @intCast(main_extra.end), main_extra.data.body_len)) {
        const new_payload = try ctx.appendBlockExtra(ctx.body_scratch.items[saved..]);
        ctx.air.extra.items[@backingInt(Air.ExtraIndex.main_block)] = new_payload;
    }
    return true;
}

fn tryRegisterStructBlock(ctx: *StructBlockCtx, blk_idx: Air.Inst.Index) Allocator.Error!void {
    const pt = ctx.pt;
    const zcu = pt.zcu;
    const ip = &zcu.intern_pool;
    const blk_ty = ctx.air.typeOfIndex(blk_idx, ip);
    if (!blk_ty.hasRuntimeBits(zcu)) return;
    if (blk_ty.abiSize(zcu) <= 8) return;

    const zig_tag = blk_ty.zigTypeTag(zcu);
    if (zig_tag == .pointer and blk_ty.ptrSize(zcu) == .slice) {
        const ptr_ty = blk_ty.slicePtrFieldType(zcu);
        if (!ptr_ty.hasRuntimeBits(zcu) or ptr_ty.abiSize(zcu) > 8) return;
        if (Type.usize.abiSize(zcu) > 8) return;
        var cand: StructBlockCand = .{
            .struct_ty = blk_ty,
            .field_count = 2,
            .is_slice = true,
        };
        cand.field_tys[0] = ptr_ty;
        cand.field_has_bits[0] = true;
        cand.field_tys[1] = .usize;
        cand.field_has_bits[1] = true;
        ctx.eligible.set(@backingInt(blk_idx));
        try ctx.cands.put(ctx.gpa, blk_idx, cand);
        return;
    }

    if (zig_tag != .@"struct") return;
    if (blk_ty.containerLayout(zcu) == .@"packed") return;

    const fc = blk_ty.structFieldCount(zcu);
    if (fc == 0 or fc > max_block_sroa_fields) return;

    var cand: StructBlockCand = .{
        .struct_ty = blk_ty,
        .field_count = fc,
    };
    var has_runtime = false;
    for (0..fc) |fi| {
        const field_ty = blk_ty.fieldType(fi, zcu);
        cand.field_tys[fi] = field_ty;
        const is_comptime = blk_ty.structFieldIsComptime(fi, zcu);
        if (is_comptime or !field_ty.hasRuntimeBits(zcu)) {
            const opv = (try blk_ty.structFieldValueComptime(pt, fi)) orelse return;
            cand.field_has_bits[fi] = false;
            cand.field_opv_ref[fi] = Air.internedToRef(opv.toIntern());
        } else {
            if (field_ty.abiSize(zcu) > 8) return;
            cand.field_has_bits[fi] = true;
            has_runtime = true;
        }
    }
    if (!has_runtime) return;

    ctx.eligible.set(@backingInt(blk_idx));
    try ctx.cands.put(ctx.gpa, blk_idx, cand);
}

fn scanStructBlocksBody(ctx: *StructBlockCtx, body: []const Air.Inst.Index) Allocator.Error!void {
    const zcu = ctx.pt.zcu;
    const tags = ctx.air.instructions.items(.tag);
    const datas = ctx.air.instructions.items(.data);

    for (body) |inst| {
        const bi = @backingInt(inst);
        const tag = tags[bi];
        switch (tag) {
            .block => {
                try tryRegisterStructBlock(ctx, inst);
                try scanStructBlocksBody(ctx, ctx.air.unwrapBlock(inst).body);
            },
            .loop => try scanStructBlocksBody(ctx, ctx.air.unwrapBlock(inst).body),
            .dbg_inline_block => try scanStructBlocksBody(ctx, ctx.air.unwrapDbgBlock(inst).body),
            .br => {
                const br = datas[bi].br;
                ctx.disqualify(br.operand);
                const tbi = @backingInt(br.block_inst);
                if (tbi < ctx.orig_inst_count and ctx.eligible.isSet(tbi)) {
                    ctx.cands.getPtr(br.block_inst).?.br_count += 1;
                }
            },
            .agg_field_val => {
                const ty_pl = datas[bi].ty_pl;
                const extra = ctx.air.extraData(Air.StructField, ty_pl.payload).data;
                if (extra.struct_operand.toIndexAllowNone()) |op_idx| {
                    const op_bi = @backingInt(op_idx);
                    if (op_bi < ctx.orig_inst_count and ctx.eligible.isSet(op_bi)) {
                        const cand = ctx.cands.getPtr(op_idx).?;
                        const fi = extra.field_index;
                        if (!cand.is_slice and fi < cand.field_count and !cand.struct_ty.structFieldIsComptime(fi, zcu)) {
                            cand.used_mask |= (@as(u4, 1) << @intCast(fi));
                            try ctx.extracts.put(ctx.gpa, inst, .{
                                .blk = op_idx,
                                .field_idx = @intCast(fi),
                            });
                            continue;
                        }
                    }
                }
                ctx.disqualify(extra.struct_operand);
            },
            .slice_ptr, .slice_len => {
                const ty_op = datas[bi].ty_op;
                if (ty_op.operand.toIndexAllowNone()) |op_idx| {
                    const op_bi = @backingInt(op_idx);
                    if (op_bi < ctx.orig_inst_count and ctx.eligible.isSet(op_bi)) {
                        const cand = ctx.cands.getPtr(op_idx).?;
                        const fi: u2 = if (tag == .slice_ptr) 0 else 1;
                        if (cand.is_slice and
                            (tag == .slice_len or ty_op.ty.toIntern() == cand.field_tys[0].toIntern()))
                        {
                            cand.used_mask |= (@as(u4, 1) << fi);
                            try ctx.extracts.put(ctx.gpa, inst, .{
                                .blk = op_idx,
                                .field_idx = fi,
                            });
                            continue;
                        }
                    }
                }
                ctx.disqualify(ty_op.operand);
            },
            .slice_elem_ptr => {
                const extra = ctx.air.extraData(Air.Bin, datas[bi].ty_pl.payload).data;
                ctx.disqualify(extra.rhs);
                if (extra.lhs.toIndexAllowNone()) |op_idx| {
                    const op_bi = @backingInt(op_idx);
                    if (op_bi < ctx.orig_inst_count and ctx.eligible.isSet(op_bi)) {
                        const cand = ctx.cands.getPtr(op_idx).?;
                        if (cand.is_slice) {
                            cand.used_mask |= 1;
                            try ctx.extracts.put(ctx.gpa, inst, .{
                                .blk = op_idx,
                                .field_idx = 0,
                            });
                            continue;
                        }
                    }
                }
                ctx.disqualify(extra.lhs);
            },
            .slice_elem_val => {
                const bin = datas[bi].bin_op;
                ctx.disqualify(bin.rhs);
                if (bin.lhs.toIndexAllowNone()) |op_idx| {
                    const op_bi = @backingInt(op_idx);
                    if (op_bi < ctx.orig_inst_count and ctx.eligible.isSet(op_bi)) {
                        const cand = ctx.cands.getPtr(op_idx).?;
                        if (cand.is_slice) {
                            cand.used_mask |= 1;
                            try ctx.extracts.put(ctx.gpa, inst, .{
                                .blk = op_idx,
                                .field_idx = 0,
                            });
                            continue;
                        }
                    }
                }
                ctx.disqualify(bin.lhs);
            },
            .store, .store_safe => {
                const bin = datas[bi].bin_op;
                ctx.disqualify(bin.lhs);
                ctx.disqualify(bin.rhs);
                try tryRegisterAggInitStore(ctx, inst, bin.lhs, bin.rhs);
            },
            .wrap_errunion_payload, .wrap_optional => {
                if (bi < ctx.orig_inst_count and ctx.use_counts[bi] == 0) {
                    continue;
                }
                ctx.disqualify(datas[bi].ty_op.operand);
            },
            .dbg_var_val => {
                if (!ctx.strip_dbg_locals) {
                    ctx.disqualify(datas[bi].pl_op.operand);
                }
            },
            .cond_br => {
                const cb = ctx.air.unwrapCondBr(inst);
                ctx.disqualify(cb.condition);
                try scanStructBlocksBody(ctx, cb.then_body);
                try scanStructBlocksBody(ctx, cb.else_body);
            },
            .switch_br, .loop_switch_br => {
                const sw = ctx.air.unwrapSwitch(inst);
                ctx.disqualify(sw.operand);
                var it = sw.iterateCases();
                while (it.next()) |case| try scanStructBlocksBody(ctx, case.body);
                const eb = it.elseBody();
                if (eb.len > 0) try scanStructBlocksBody(ctx, eb);
            },
            .@"try", .try_cold => {
                const tr = ctx.air.unwrapTry(inst);
                ctx.disqualify(tr.error_union);
                try scanStructBlocksBody(ctx, tr.else_body);
            },
            .try_ptr, .try_ptr_cold => {
                const tr = ctx.air.unwrapTryPtr(inst);
                ctx.disqualify(tr.error_union_ptr);
                try scanStructBlocksBody(ctx, tr.else_body);
            },
            else => {
                if (ctx.cands.count() != 0) {
                    air_walk.forEachOperandAir(zcu, ctx.air, inst, ctx, disqualifyStructBlockCallback);
                }
            },
        }
    }
}

fn tryRegisterAggInitStore(ctx: *StructBlockCtx, store_inst: Air.Inst.Index, lhs: Air.Inst.Ref, rhs: Air.Inst.Ref) Allocator.Error!void {
    const zcu = ctx.pt.zcu;
    const ip = &zcu.intern_pool;
    const agg_idx = rhs.toIndexAllowNone() orelse return;
    const agg_bi = @backingInt(agg_idx);
    if (agg_bi >= ctx.orig_inst_count) return;
    if (ctx.air.instructions.items(.tag)[agg_bi] != .aggregate_init) return;
    if (ctx.use_counts[agg_bi] != 1) return;

    const dst_ptr_ty = ctx.air.typeOf(lhs, ip);
    if (dst_ptr_ty.zigTypeTag(zcu) != .pointer or dst_ptr_ty.ptrSize(zcu) != .one) return;
    if (dst_ptr_ty.isVolatilePtr(zcu) or dst_ptr_ty.isConstPtr(zcu)) return;
    if (!fold.isPlainPtr(zcu, dst_ptr_ty)) return;

    const struct_ty = dst_ptr_ty.childType(zcu);
    if (struct_ty.toIntern() != ctx.air.typeOfIndex(agg_idx, ip).toIntern()) return;
    if (struct_ty.zigTypeTag(zcu) != .@"struct") return;
    if (struct_ty.containerLayout(zcu) == .@"packed") return;
    if (!struct_ty.hasRuntimeBits(zcu) or struct_ty.abiSize(zcu) <= 8) return;

    const fc = struct_ty.structFieldCount(zcu);
    if (fc == 0 or fc > max_block_sroa_fields) return;
    var has_runtime = false;
    for (0..fc) |fi| {
        if (struct_ty.structFieldIsComptime(fi, zcu)) continue;
        const fty = struct_ty.fieldType(fi, zcu);
        if (!fty.hasRuntimeBits(zcu)) continue;
        if (fty.abiSize(zcu) > 8) return;
        has_runtime = true;
    }
    if (!has_runtime) return;

    try ctx.agg_stores.put(ctx.gpa, store_inst, agg_idx);
    ctx.dead_aggs.set(agg_bi);
}

fn disqualifyStructBlockCallback(ctx: *StructBlockCtx, ref_ptr: *Air.Inst.Ref) void {
    ctx.disqualify(ref_ptr.*);
}

fn rewriteStructBlockOperandCallback(ctx: *StructBlockCtx, ref_ptr: *Air.Inst.Ref) void {
    ref_ptr.* = ctx.resolveRepl(ref_ptr.*);
}

fn emitStructBlockBrStores(
    ctx: *StructBlockCtx,
    cand: StructBlockCand,
    rhs: Air.Inst.Ref,
    out: *std.ArrayListUnmanaged(Air.Inst.Index),
) Allocator.Error!void {
    const pt = ctx.pt;
    const zcu = pt.zcu;
    const ip = &zcu.intern_pool;

    if (cand.is_slice) {
        // Case A: `rhs` is a `.slice` or `.array_to_slice` instruction.
        if (rhs.toIndexAllowNone()) |rhs_idx| {
            ctx.air.instructions = ctx.air_instructions.slice();
            const rhs_bi = @backingInt(rhs_idx);
            const rhs_tag = ctx.air.instructions.items(.tag)[rhs_bi];
            if (rhs_tag == .slice) {
                const extra = ctx.air.extraData(Air.Bin, ctx.air.instructions.items(.data)[rhs_bi].ty_pl.payload).data;
                const ptr_ref = ctx.resolveRepl(extra.lhs);
                const len_ref = ctx.resolveRepl(extra.rhs);
                if (ctx.air.typeOf(ptr_ref, ip).toIntern() == cand.field_tys[0].toIntern() and
                    ctx.air.typeOf(len_ref, ip).toIntern() == .usize_type)
                {
                    if (cand.field_allocs[0]) |fa0| {
                        const st = try ctx.appendInst(.store, .{ .bin_op = .{ .lhs = fa0.toRef(), .rhs = ptr_ref } });
                        try out.append(ctx.gpa, st);
                    }
                    if (cand.field_allocs[1]) |fa1| {
                        const st = try ctx.appendInst(.store, .{ .bin_op = .{ .lhs = fa1.toRef(), .rhs = len_ref } });
                        try out.append(ctx.gpa, st);
                    }
                    return;
                }
            } else if (rhs_tag == .array_to_slice) {
                const arr_ptr_ref = ctx.resolveRepl(ctx.air.instructions.items(.data)[rhs_bi].ty_op.operand);
                const arr_ptr_ty = ctx.air.typeOf(arr_ptr_ref, ip);
                if (fold.isPlainPtr(zcu, arr_ptr_ty) and arr_ptr_ty.ptrSize(zcu) == .one and
                    !arr_ptr_ty.isVolatilePtr(zcu) and !cand.field_tys[0].isVolatilePtr(zcu))
                {
                    const arr_ty = arr_ptr_ty.childType(zcu);
                    if (arr_ty.zigTypeTag(zcu) == .array) {
                        if (cand.field_allocs[0]) |fa0| {
                            const pc = try ctx.appendInst(.ptr_cast, .{ .ty_op = .{
                                .ty = cand.field_tys[0],
                                .operand = arr_ptr_ref,
                            } });
                            try out.append(ctx.gpa, pc);
                            const st = try ctx.appendInst(.store, .{ .bin_op = .{ .lhs = fa0.toRef(), .rhs = pc.toRef() } });
                            try out.append(ctx.gpa, st);
                        }
                        if (cand.field_allocs[1]) |fa1| {
                            const len_ref = try pt.intRef(.usize, arr_ty.arrayLen(zcu));
                            const st = try ctx.appendInst(.store, .{ .bin_op = .{ .lhs = fa1.toRef(), .rhs = len_ref } });
                            try out.append(ctx.gpa, st);
                        }
                        return;
                    }
                }
            }
        }

        // Case B: `rhs` is an interned constant (`.undef` or `.slice`).
        if (rhs.toInterned()) |val_ip| {
            if (ip.isUndef(val_ip)) {
                for (0..2) |fi| {
                    const fa = cand.field_allocs[fi] orelse continue;
                    const undef_ref = try pt.undefRef(cand.field_tys[fi]);
                    const st = try ctx.appendInst(.store, .{ .bin_op = .{ .lhs = fa.toRef(), .rhs = undef_ref } });
                    try out.append(ctx.gpa, st);
                }
                return;
            }
            if (ip.indexToKey(val_ip) == .slice) {
                const s = ip.indexToKey(val_ip).slice;
                const ptr_ref = Air.internedToRef(s.ptr);
                const len_ref = Air.internedToRef(s.len);
                if (ctx.air.typeOf(ptr_ref, ip).toIntern() == cand.field_tys[0].toIntern() and
                    ctx.air.typeOf(len_ref, ip).toIntern() == .usize_type)
                {
                    if (cand.field_allocs[0]) |fa0| {
                        const st = try ctx.appendInst(.store, .{ .bin_op = .{ .lhs = fa0.toRef(), .rhs = ptr_ref } });
                        try out.append(ctx.gpa, st);
                    }
                    if (cand.field_allocs[1]) |fa1| {
                        const st = try ctx.appendInst(.store, .{ .bin_op = .{ .lhs = fa1.toRef(), .rhs = len_ref } });
                        try out.append(ctx.gpa, st);
                    }
                    return;
                }
            }
        }

        // Case C: General SSA slice `rhs` — extract used ptr/len and store.
        if (cand.field_allocs[0]) |fa0| {
            const pv = try ctx.appendInst(.slice_ptr, .{ .ty_op = .{ .ty = cand.field_tys[0], .operand = rhs } });
            try out.append(ctx.gpa, pv);
            const st = try ctx.appendInst(.store, .{ .bin_op = .{ .lhs = fa0.toRef(), .rhs = pv.toRef() } });
            try out.append(ctx.gpa, st);
        }
        if (cand.field_allocs[1]) |fa1| {
            const lv = try ctx.appendInst(.slice_len, .{ .ty_op = .{ .ty = .usize, .operand = rhs } });
            try out.append(ctx.gpa, lv);
            const st = try ctx.appendInst(.store, .{ .bin_op = .{ .lhs = fa1.toRef(), .rhs = lv.toRef() } });
            try out.append(ctx.gpa, st);
        }
        return;
    }

    // Case A: `rhs` is an `.aggregate_init` instruction.
    if (rhs.toIndexAllowNone()) |rhs_idx| {
        ctx.air.instructions = ctx.air_instructions.slice();
        if (ctx.air.instructions.items(.tag)[@backingInt(rhs_idx)] == .aggregate_init) {
            const ty_pl = ctx.air.instructions.items(.data)[@backingInt(rhs_idx)].ty_pl;
            var elems: [max_block_sroa_fields]Air.Inst.Ref = undefined;
            const src_elems: []const Air.Inst.Ref = @ptrCast(ctx.air.extra.items[ty_pl.payload..][0..cand.field_count]);
            for (0..cand.field_count) |fi| {
                elems[fi] = ctx.resolveRepl(src_elems[fi]);
            }
            for (0..cand.field_count) |fi| {
                const fa = cand.field_allocs[fi] orelse continue;
                const st = try ctx.appendInst(.store, .{ .bin_op = .{
                    .lhs = fa.toRef(),
                    .rhs = elems[fi],
                } });
                try out.append(ctx.gpa, st);
            }
            return;
        }
    }

    // Case B: `rhs` is an interned constant (`.undef` or `.aggregate`).
    if (rhs.toInterned()) |val_ip| {
        if (ip.isUndef(val_ip)) {
            for (0..cand.field_count) |fi| {
                const fa = cand.field_allocs[fi] orelse continue;
                const undef_ref = try pt.undefRef(cand.field_tys[fi]);
                const st = try ctx.appendInst(.store, .{ .bin_op = .{
                    .lhs = fa.toRef(),
                    .rhs = undef_ref,
                } });
                try out.append(ctx.gpa, st);
            }
            return;
        }
        switch (ip.indexToKey(val_ip)) {
            .aggregate => |agg| switch (agg.storage) {
                .elems => |elems| {
                    for (0..cand.field_count) |fi| {
                        const fa = cand.field_allocs[fi] orelse continue;
                        const st = try ctx.appendInst(.store, .{ .bin_op = .{
                            .lhs = fa.toRef(),
                            .rhs = Air.internedToRef(elems[fi]),
                        } });
                        try out.append(ctx.gpa, st);
                    }
                    return;
                },
                .repeated_elem => |elem_ip| {
                    for (0..cand.field_count) |fi| {
                        const fa = cand.field_allocs[fi] orelse continue;
                        const st = try ctx.appendInst(.store, .{ .bin_op = .{
                            .lhs = fa.toRef(),
                            .rhs = Air.internedToRef(elem_ip),
                        } });
                        try out.append(ctx.gpa, st);
                    }
                    return;
                },
                .bytes => {},
            },
            else => {},
        }
    }

    // Case C: General SSA struct `rhs` — extract each used field via `.agg_field_val` and store.
    for (0..cand.field_count) |fi| {
        const fa = cand.field_allocs[fi] orelse continue;
        const payload: u32 = @intCast(ctx.air.extra.items.len);
        try ctx.air.extra.appendSlice(ctx.gpa, &.{ @backingInt(rhs), @intCast(fi) });
        const fv = try ctx.appendInst(.agg_field_val, .{ .ty_pl = .{
            .ty = cand.field_tys[fi],
            .payload = payload,
        } });
        try out.append(ctx.gpa, fv);
        const st = try ctx.appendInst(.store, .{ .bin_op = .{
            .lhs = fa.toRef(),
            .rhs = fv.toRef(),
        } });
        try out.append(ctx.gpa, st);
    }
}

fn rewriteStructBlocksBody(
    ctx: *StructBlockCtx,
    body_start: u32,
    body_len: u32,
) Allocator.Error!bool {
    const zcu = ctx.pt.zcu;
    var list_changed = false;

    for (0..body_len) |i| {
        const inst: Air.Inst.Index = @fromBackingInt(ctx.air.extra.items[body_start + i]);
        ctx.air.instructions = ctx.air_instructions.slice();
        const bi = @backingInt(inst);
        const tag = ctx.air.instructions.items(.tag)[bi];

        if (bi < ctx.orig_inst_count and ctx.dead_aggs.isSet(bi)) {
            list_changed = true;
            continue;
        }

        if ((tag == .store or tag == .store_safe) and ctx.agg_stores.count() != 0) {
            if (ctx.agg_stores.get(inst)) |agg_idx| {
                const pt = ctx.pt;
                const ip = &zcu.intern_pool;
                const bin = ctx.air.instructions.items(.data)[bi].bin_op;
                const dst_ref = ctx.resolveRepl(bin.lhs);
                const dst_ptr_ty = ctx.air.typeOf(dst_ref, ip);
                const struct_ty = dst_ptr_ty.childType(zcu);
                const fc = struct_ty.structFieldCount(zcu);
                const agg_pl = ctx.air.instructions.items(.data)[@backingInt(agg_idx)].ty_pl.payload;
                var elems: [max_block_sroa_fields]Air.Inst.Ref = undefined;
                const src_elems: []const Air.Inst.Ref = @ptrCast(ctx.air.extra.items[agg_pl..][0..fc]);
                for (0..fc) |fi| {
                    elems[fi] = ctx.resolveRepl(src_elems[fi]);
                }
                for (0..fc) |fi| {
                    if (struct_ty.structFieldIsComptime(fi, zcu)) continue;
                    const fty = struct_ty.fieldType(fi, zcu);
                    if (!fty.hasRuntimeBits(zcu)) continue;
                    const fp_ty = try dst_ptr_ty.fieldPtrType(@intCast(fi), pt);
                    const fp_tag: Air.Inst.Tag = switch (fi) {
                        0 => .struct_field_ptr_index_0,
                        1 => .struct_field_ptr_index_1,
                        2 => .struct_field_ptr_index_2,
                        3 => .struct_field_ptr_index_3,
                        else => unreachable,
                    };
                    const fp = try ctx.appendInst(fp_tag, .{ .ty_op = .{
                        .ty = fp_ty,
                        .operand = dst_ref,
                    } });
                    try ctx.body_scratch.append(ctx.gpa, fp);
                    const st = try ctx.appendInst(tag, .{ .bin_op = .{
                        .lhs = fp.toRef(),
                        .rhs = elems[fi],
                    } });
                    try ctx.body_scratch.append(ctx.gpa, st);
                }
                list_changed = true;
                continue;
            }
        }

        if (tag == .block and bi < ctx.orig_inst_count and ctx.eligible.isSet(bi)) {
            const cand = ctx.cands.get(inst).?;
            for (0..cand.field_count) |fi| {
                if (cand.field_allocs[fi]) |fa| {
                    try ctx.body_scratch.append(ctx.gpa, fa);
                }
            }
            ctx.air_instructions.items(.data)[bi].ty_pl.ty = .void;
            ctx.air.instructions = ctx.air_instructions.slice();
            try rewriteStructBlockChildBodies(ctx, inst);
            try ctx.body_scratch.append(ctx.gpa, inst);
            list_changed = true;
            continue;
        }

        if (tag == .br) {
            const br = ctx.air.instructions.items(.data)[bi].br;
            const tbi = @backingInt(br.block_inst);
            if (tbi < ctx.orig_inst_count and ctx.eligible.isSet(tbi)) {
                const cand = ctx.cands.get(br.block_inst).?;
                const rhs = ctx.resolveRepl(br.operand);
                try emitStructBlockBrStores(ctx, cand, rhs, &ctx.body_scratch);
                ctx.air_instructions.items(.data)[bi].br.operand = .void_value;
                ctx.air.instructions = ctx.air_instructions.slice();
                try ctx.body_scratch.append(ctx.gpa, inst);
                list_changed = true;
                continue;
            }
        }

        if ((tag == .agg_field_val or tag == .slice_ptr or tag == .slice_len) and ctx.extracts.count() != 0) {
            if (ctx.extracts.get(inst)) |ex| {
                if (ctx.eligible.isSet(@backingInt(ex.blk))) {
                    const cand = ctx.cands.get(ex.blk).?;
                    if (!cand.field_has_bits[ex.field_idx]) {
                        ctx.repl[bi] = cand.field_opv_ref[ex.field_idx];
                    } else {
                        const fa = cand.field_allocs[ex.field_idx].?;
                        const lv = try ctx.appendInst(.load, .{ .ty_op = .{
                            .ty = cand.field_tys[ex.field_idx],
                            .operand = fa.toRef(),
                        } });
                        try ctx.body_scratch.append(ctx.gpa, lv);
                        ctx.repl[bi] = lv.toRef();
                    }
                    ctx.repl_count += 1;
                    list_changed = true;
                    continue;
                }
            }
        }

        if (tag == .slice_elem_ptr and ctx.extracts.count() != 0) {
            if (ctx.extracts.get(inst)) |ex| {
                if (ctx.eligible.isSet(@backingInt(ex.blk))) {
                    const cand = ctx.cands.get(ex.blk).?;
                    const fa = cand.field_allocs[0].?;
                    const lv = try ctx.appendInst(.load, .{ .ty_op = .{
                        .ty = cand.field_tys[0],
                        .operand = fa.toRef(),
                    } });
                    try ctx.body_scratch.append(ctx.gpa, lv);
                    const old_pl = ctx.air_instructions.items(.data)[bi].ty_pl.payload;
                    const old_bin = ctx.air.extraData(Air.Bin, old_pl).data;
                    const new_pl: u32 = @intCast(ctx.air.extra.items.len);
                    try ctx.air.extra.appendSlice(ctx.gpa, &.{
                        @backingInt(lv.toRef()),
                        @backingInt(ctx.resolveRepl(old_bin.rhs)),
                    });
                    ctx.air_instructions.items(.tag)[bi] = .ptr_elem_ptr;
                    ctx.air_instructions.items(.data)[bi].ty_pl.payload = new_pl;
                    ctx.air.instructions = ctx.air_instructions.slice();
                    try ctx.body_scratch.append(ctx.gpa, inst);
                    list_changed = true;
                    continue;
                }
            }
        }

        if (tag == .slice_elem_val and ctx.extracts.count() != 0) {
            if (ctx.extracts.get(inst)) |ex| {
                if (ctx.eligible.isSet(@backingInt(ex.blk))) {
                    const cand = ctx.cands.get(ex.blk).?;
                    const fa = cand.field_allocs[0].?;
                    const lv = try ctx.appendInst(.load, .{ .ty_op = .{
                        .ty = cand.field_tys[0],
                        .operand = fa.toRef(),
                    } });
                    try ctx.body_scratch.append(ctx.gpa, lv);
                    const old_rhs = ctx.air_instructions.items(.data)[bi].bin_op.rhs;
                    ctx.air_instructions.items(.tag)[bi] = .ptr_elem_val;
                    ctx.air_instructions.items(.data)[bi].bin_op = .{
                        .lhs = lv.toRef(),
                        .rhs = ctx.resolveRepl(old_rhs),
                    };
                    ctx.air.instructions = ctx.air_instructions.slice();
                    try ctx.body_scratch.append(ctx.gpa, inst);
                    list_changed = true;
                    continue;
                }
            }
        }

        if (tag == .wrap_errunion_payload or tag == .wrap_optional) {
            if (bi < ctx.orig_inst_count and ctx.use_counts[bi] == 0) {
                const op = ctx.air.instructions.items(.data)[bi].ty_op.operand;
                if (op.toIndexAllowNone()) |op_idx| {
                    if (@backingInt(op_idx) < ctx.orig_inst_count and ctx.eligible.isSet(@backingInt(op_idx))) {
                        list_changed = true;
                        continue;
                    }
                }
            }
        }

        if (tag == .dbg_var_val and ctx.strip_dbg_locals) {
            const op = ctx.air.instructions.items(.data)[bi].pl_op.operand;
            if (op.toIndexAllowNone()) |op_idx| {
                if (@backingInt(op_idx) < ctx.orig_inst_count and ctx.eligible.isSet(@backingInt(op_idx))) {
                    list_changed = true;
                    continue;
                }
            }
        }

        if (ctx.repl_count != 0) {
            air_walk.forEachOperandAir(zcu, ctx.air, inst, ctx, rewriteStructBlockOperandCallback);
        }
        try rewriteStructBlockChildBodies(ctx, inst);
        try ctx.body_scratch.append(ctx.gpa, inst);
    }
    return list_changed;
}

fn rewriteStructBlockChildBodies(ctx: *StructBlockCtx, inst: Air.Inst.Index) Allocator.Error!void {
    ctx.air.instructions = ctx.air_instructions.slice();
    const bi = @backingInt(inst);
    const tag = ctx.air.instructions.items(.tag)[bi];
    switch (tag) {
        .block, .loop => {
            const extra = ctx.air.extraData(Air.Block, ctx.air_instructions.items(.data)[bi].ty_pl.payload);
            const body_len = extra.data.body_len;
            if (body_len == 0) return;
            const saved = ctx.body_scratch.items.len;
            defer ctx.body_scratch.shrinkRetainingCapacity(saved);
            if (try rewriteStructBlocksBody(ctx, @intCast(extra.end), body_len)) {
                const new_payload = try ctx.appendBlockExtra(ctx.body_scratch.items[saved..]);
                ctx.air_instructions.items(.data)[bi].ty_pl.payload = new_payload;
                ctx.air.instructions = ctx.air_instructions.slice();
            }
        },
        .dbg_inline_block => {
            const extra = ctx.air.extraData(Air.DbgInlineBlock, ctx.air_instructions.items(.data)[bi].ty_pl.payload);
            const func = extra.data.func;
            const body_len = extra.data.body_len;
            if (body_len == 0) return;
            const saved = ctx.body_scratch.items.len;
            defer ctx.body_scratch.shrinkRetainingCapacity(saved);
            if (try rewriteStructBlocksBody(ctx, @intCast(extra.end), body_len)) {
                const new_body = ctx.body_scratch.items[saved..];
                const start: u32 = @intCast(ctx.air.extra.items.len);
                try ctx.air.extra.ensureUnusedCapacity(ctx.gpa, 2 + new_body.len);
                ctx.air.extra.appendAssumeCapacity(@backingInt(func));
                ctx.air.extra.appendAssumeCapacity(@intCast(new_body.len));
                ctx.air.extra.appendSliceAssumeCapacity(@ptrCast(new_body));
                ctx.air_instructions.items(.data)[bi].ty_pl.payload = start;
                ctx.air.instructions = ctx.air_instructions.slice();
            }
        },
        .@"try", .try_cold => {
            const extra = ctx.air.extraData(Air.Block, ctx.air_instructions.items(.data)[bi].pl_op.payload);
            const body_len = extra.data.body_len;
            if (body_len == 0) return;
            const saved = ctx.body_scratch.items.len;
            defer ctx.body_scratch.shrinkRetainingCapacity(saved);
            if (try rewriteStructBlocksBody(ctx, @intCast(extra.end), body_len)) {
                const new_payload = try ctx.appendBlockExtra(ctx.body_scratch.items[saved..]);
                ctx.air_instructions.items(.data)[bi].pl_op.payload = new_payload;
                ctx.air.instructions = ctx.air_instructions.slice();
            }
        },
        .try_ptr, .try_ptr_cold => {
            const extra = ctx.air.extraData(Air.TryPtr, ctx.air_instructions.items(.data)[bi].ty_pl.payload);
            const ptr = extra.data.ptr;
            const body_len = extra.data.body_len;
            if (body_len == 0) return;
            const saved = ctx.body_scratch.items.len;
            defer ctx.body_scratch.shrinkRetainingCapacity(saved);
            if (try rewriteStructBlocksBody(ctx, @intCast(extra.end), body_len)) {
                const new_body = ctx.body_scratch.items[saved..];
                const start: u32 = @intCast(ctx.air.extra.items.len);
                try ctx.air.extra.ensureUnusedCapacity(ctx.gpa, 2 + new_body.len);
                ctx.air.extra.appendAssumeCapacity(@backingInt(ptr));
                ctx.air.extra.appendAssumeCapacity(@intCast(new_body.len));
                ctx.air.extra.appendSliceAssumeCapacity(@ptrCast(new_body));
                ctx.air_instructions.items(.data)[bi].ty_pl.payload = start;
                ctx.air.instructions = ctx.air_instructions.slice();
            }
        },
        .cond_br => {
            const old_payload = ctx.air_instructions.items(.data)[bi].pl_op.payload;
            const header = ctx.air.extraData(Air.CondBr, old_payload);
            const hints = header.data.branch_hints;
            const then_start: u32 = @intCast(header.end);
            const then_len: u32 = header.data.then_body_len;
            const else_start: u32 = then_start + then_len;
            const else_len: u32 = header.data.else_body_len;

            const saved = ctx.body_scratch.items.len;
            defer ctx.body_scratch.shrinkRetainingCapacity(saved);
            const then_changed = if (then_len > 0) try rewriteStructBlocksBody(ctx, then_start, then_len) else false;
            const else_pos = ctx.body_scratch.items.len;
            const else_changed = if (else_len > 0) try rewriteStructBlocksBody(ctx, else_start, else_len) else false;

            if (then_changed or else_changed) {
                const new_then_len: u32 = if (then_changed) @intCast(else_pos - saved) else then_len;
                const new_else_len: u32 = if (else_changed) @intCast(ctx.body_scratch.items.len - else_pos) else else_len;
                try ctx.air.extra.ensureUnusedCapacity(ctx.gpa, 3 + new_then_len + new_else_len);
                const start: u32 = @intCast(ctx.air.extra.items.len);
                ctx.air.extra.appendAssumeCapacity(new_then_len);
                ctx.air.extra.appendAssumeCapacity(new_else_len);
                ctx.air.extra.appendAssumeCapacity(@bitCast(hints));
                if (then_changed) {
                    ctx.air.extra.appendSliceAssumeCapacity(@ptrCast(ctx.body_scratch.items[saved..else_pos]));
                } else {
                    ctx.air.extra.appendSliceAssumeCapacity(ctx.air.extra.items[then_start..][0..then_len]);
                }
                if (else_changed) {
                    ctx.air.extra.appendSliceAssumeCapacity(@ptrCast(ctx.body_scratch.items[else_pos..]));
                } else {
                    ctx.air.extra.appendSliceAssumeCapacity(ctx.air.extra.items[else_start..][0..else_len]);
                }
                ctx.air_instructions.items(.data)[bi].pl_op.payload = start;
                ctx.air.instructions = ctx.air_instructions.slice();
            }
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

            const saved = ctx.body_scratch.items.len;
            defer ctx.body_scratch.shrinkRetainingCapacity(saved);

            var any_case_changed = false;
            for (case_ranges.items) |*cr| {
                if (cr.body.len == 0) continue;
                ctx.body_scratch.shrinkRetainingCapacity(saved);
                if (try rewriteStructBlocksBody(ctx, cr.body.start, cr.body.len)) {
                    const nb = ctx.body_scratch.items[saved..];
                    cr.new_body = .{ .start = @intCast(case_insts_buf.items.len), .len = @intCast(nb.len) };
                    cr.body_changed = true;
                    try case_insts_buf.appendSlice(ctx.gpa, nb);
                    any_case_changed = true;
                }
            }

            ctx.body_scratch.shrinkRetainingCapacity(saved);
            const else_changed = if (else_orig.len > 0) try rewriteStructBlocksBody(ctx, else_orig.start, else_orig.len) else false;
            if (any_case_changed or else_changed) {
                const start = try emitRewrittenSwitchExtra(
                    ctx.air,
                    ctx.gpa,
                    hints,
                    case_ranges.items,
                    case_insts_buf.items,
                    else_orig,
                    ctx.body_scratch.items[saved..],
                    else_changed,
                );
                ctx.air_instructions.items(.data)[bi].pl_op.payload = start;
                ctx.air.instructions = ctx.air_instructions.slice();
            }
        },
        else => {},
    }
}
