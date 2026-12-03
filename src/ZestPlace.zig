//! Pure place, projection, split, opaque-place, borrow, and state-merge helpers
//! for Zest Pass 2 escape and alias analysis.

const std = @import("std");
const Allocator = std.mem.Allocator;
const Air = @import("Air.zig");
const InternPool = @import("InternPool.zig");
const Type = @import("Type.zig");
const Zcu = @import("Zcu.zig");
const ZestCommon = @import("ZestCommon.zig");
const DbgLoc = ZestCommon.DbgLoc;
const SliceRange = ZestCommon.SliceRange;
const rangesOverlap = ZestCommon.rangesOverlap;
const isPoisonOrNone = ZestCommon.isPoisonOrNone;
const unwrapOptAndErr = ZestCommon.unwrapOptAndErr;
const isTypedPtrOrSlice = ZestCommon.isTypedPtrOrSlice;
const isMutablePtrOrSlice = ZestCommon.isMutablePtrOrSlice;
const typeCanContainMutablePtrOrSlice = ZestCommon.typeCanContainMutablePtrOrSlice;
const getConstU64 = ZestCommon.getConstU64;

pub const EscapeKind = enum {
    local_ref,
    local_slice,
    temporary,
    arena_allocator,
    arena_alloc,
};

pub const EscapeSource = struct {
    alloc_idx: u32,
    kind: EscapeKind,
};

pub const PlaceRoot = union(enum) {
    local_alloc: u32,
    param: u32,
    call_buf: Air.Inst.Index,
    global_nav: InternPool.Nav.Index,
};

pub const SplitStep = struct {
    call_inst: Air.Inst.Index,
    side: u1,
    epoch: u64 = 0,
};

pub const SplitPair = struct {
    left: []const Place,
    right: []const Place,
    is_mut: bool,
};

pub const Projection = union(enum) {
    field: u32,
    soa_col: u32,
    subslice: SliceRange,
    elem_subarray: SliceRange,
};

pub const ProjPath = struct {
    projs: []const Projection = &.{},
};

pub const StoredPlace = struct {
    projs: []const Projection = &.{},
    place: Place,
};

pub const StoredSplitPair = struct {
    projs: []const Projection = &.{},
    pair: SplitPair,
};

pub const Place = struct {
    root: PlaceRoot,
    projs: []const Projection = &.{},
    splits: []const SplitStep = &.{},
    is_container_slice: bool = false,
    pending_elem_offset: ?u64 = null,
    has_pending_offset: bool = false,
};

pub const Borrow = struct {
    def_inst: ?Air.Inst.Index,
    parent_inst: ?Air.Inst.Index,
    place: Place,
    is_mut: bool,
    is_slice: bool,
    scope_inst: ?Air.Inst.Index,
    has_been_used: bool,
    loc: DbgLoc,
    stored_projs: []const Projection = &.{},
    is_opaque_composite: bool = false,
    is_two_phase: bool = false,
    is_mal_alias: bool = false,
    spill_origin_inst: ?Air.Inst.Index = null,
    named_borrow_name: ?[:0]const u8 = null,
    named_alloc_inst: ?Air.Inst.Index = null,
};

pub const OpaquePlace = struct {
    place: Place,
    is_mut: bool = true,
};

pub const AllocState = struct {
    escape_provs: []const EscapeSource = &.{},
    stored_places: []const Place = &.{},
    stored_field_places: []const StoredPlace = &.{},
    stored_opaque_field_places: []const OpaquePlace = &.{},
    stored_split_pairs: []const StoredSplitPair = &.{},
    stored_borrows: []const Borrow = &.{},
    out_slice_paths: []const ProjPath = &.{},
    arg_target: bool = false,
    global_target: ?InternPool.Nav.Index = null,
    spill_src_alloc: ?u32 = null,
    spill_parent_insts: []const Air.Inst.Index = &.{},
    is_out_slice: bool = false,
};

pub const AnalysisState = struct {
    allocs: []AllocState,
    borrows: std.ArrayList(Borrow),
};

pub const VisitedAlloc = struct {
    aidx: u32,
    filter_projs: []const Projection = &.{},
    outer_force_readonly: bool = false,
    preserve_inner_slice: bool = false,
};

pub const StoredPathMatch = struct {
    matched: bool,
    rem_projs: []const Projection = &.{},
};

pub fn appendProj(arena: Allocator, projs: []const Projection, p: Projection) Allocator.Error![]const Projection {
    const out = try arena.alloc(Projection, projs.len + 1);
    @memcpy(out[0..projs.len], projs);
    out[projs.len] = p;
    return out;
}

fn prependProj(arena: Allocator, p: Projection, projs: []const Projection) Allocator.Error![]const Projection {
    const out = try arena.alloc(Projection, projs.len + 1);
    out[0] = p;
    @memcpy(out[1..], projs);
    return out;
}

pub fn concatProjs(arena: Allocator, a: []const Projection, b: []const Projection) Allocator.Error![]const Projection {
    if (b.len == 0) return a;
    if (a.len == 0) return b;
    const out = try arena.alloc(Projection, a.len + b.len);
    @memcpy(out[0..a.len], a);
    @memcpy(out[a.len..], b);
    return out;
}

pub fn setTrailingSubslice(arena: Allocator, projs: []const Projection, p: Projection) Allocator.Error![]const Projection {
    if (projs.len > 0 and projs[projs.len - 1] == .subslice) {
        const out = try arena.alloc(Projection, projs.len);
        @memcpy(out, projs);
        out[out.len - 1] = p;
        return out;
    }
    return appendProj(arena, projs, p);
}

pub fn appendProjToPlace(arena: Allocator, raw_p: Place, proj: Projection) Allocator.Error!Place {
    var p = raw_p;
    p.projs = try appendProj(arena, raw_p.projs, proj);
    p.has_pending_offset = false;
    p.pending_elem_offset = null;
    return p;
}

pub fn pushSplit(arena: Allocator, base: Place, call_inst: Air.Inst.Index, side: u1, epoch: u64) Allocator.Error!Place {
    var next = base;
    const out = try arena.alloc(SplitStep, base.splits.len + 1);
    @memcpy(out[0..base.splits.len], base.splits);
    out[base.splits.len] = .{ .call_inst = call_inst, .side = side, .epoch = epoch };
    next.splits = out;
    return next;
}

pub fn trailingSubslice(p: Place) ?SliceRange {
    if (p.projs.len == 0) return null;
    return switch (p.projs[p.projs.len - 1]) {
        .subslice => |sr| sr,
        else => null,
    };
}

pub fn hasTrailingRange(p: Place) bool {
    if (p.projs.len == 0) return false;
    return switch (p.projs[p.projs.len - 1]) {
        .subslice, .elem_subarray => true,
        .field, .soa_col => false,
    };
}

pub fn hasFieldProj(projs: []const Projection) bool {
    for (projs) |p| {
        if (p == .field) return true;
    }
    return false;
}

pub fn hasAnyRangeProj(projs: []const Projection) bool {
    for (projs) |p| {
        if (p == .subslice or p == .elem_subarray) return true;
    }
    return false;
}

pub fn placeHasSoaColumn(p: Place) bool {
    for (p.projs) |proj| {
        if (proj == .soa_col) return true;
    }
    return false;
}

pub fn isZeroIndexProj(p: Projection) bool {
    return switch (p) {
        .field => |f| f == 0,
        .subslice, .elem_subarray => |sr| sr.start != null and sr.start.? == 0 and sr.end != null and sr.end.? == 1,
        .soa_col => false,
    };
}

pub fn projMatchesElemIndex(p: Projection, idx_opt: ?u64) bool {
    return switch (p) {
        .subslice, .elem_subarray => |sr| if (idx_opt) |iv|
            rangesOverlap(sr, .{ .start = iv, .end = iv +| 1 })
        else
            true,
        .field => |f| if (idx_opt) |iv| f == iv else true,
        .soa_col => false,
    };
}

pub fn isExactStoredProjs(projs: []const Projection) bool {
    for (projs) |p| {
        switch (p) {
            .field => {},
            .soa_col => return false,
            .subslice, .elem_subarray => |sr| {
                if (sr.start == null or sr.end == null or sr.start.? +| 1 != sr.end.?) return false;
            },
        }
    }
    return true;
}

pub fn isUnadornedOwnedCallBuf(p: Place) bool {
    return p.root == .call_buf and p.projs.len == 0 and p.splits.len == 0;
}

pub fn ipPtrToPlace(arena: Allocator, zcu: *const Zcu, ip_idx: InternPool.Index, depth: u8) ?Place {
    if (depth >= 64) return null;
    const ip = &zcu.intern_pool;
    switch (ip.indexToKey(ip_idx)) {
        .ptr => |ptr| switch (ptr.base_addr) {
            .nav => |nav| return .{ .root = .{ .global_nav = nav } },
            .field => |f| {
                var p = ipPtrToPlace(arena, zcu, f.base, depth + 1) orelse return null;
                p.projs = appendProj(arena, p.projs, .{ .field = @intCast(f.index) }) catch return null;
                return p;
            },
            .arr_elem => |e| {
                var p = ipPtrToPlace(arena, zcu, e.base, depth + 1) orelse return null;
                const elem_ty: Type = .fromInterned(ip.typeOf(ip_idx));
                const u_elem = unwrapOptAndErr(elem_ty, zcu);
                const is_subarray = isTypedPtrOrSlice(elem_ty, zcu) and
                    u_elem.ptrSize(zcu) == .one and
                    u_elem.childType(zcu).zigTypeTag(zcu) == .array;
                const sr: SliceRange = .{ .start = e.index, .end = e.index +| 1 };
                const proj: Projection = if (is_subarray) .{ .elem_subarray = sr } else .{ .subslice = sr };
                p.projs = setTrailingSubslice(arena, p.projs, proj) catch return null;
                return p;
            },
            .eu_payload => |base| return ipPtrToPlace(arena, zcu, base, depth + 1),
            .opt_payload => |base| return ipPtrToPlace(arena, zcu, base, depth + 1),
            else => return null,
        },
        .slice => |sl| {
            var p = ipPtrToPlace(arena, zcu, sl.ptr, depth + 1) orelse return null;
            const len_c = getConstU64(zcu, .fromIntern(sl.len));
            const s: u64 = if (trailingSubslice(p)) |sr| (sr.start orelse 0) else 0;
            const sr: SliceRange = .{
                .start = s,
                .end = if (len_c) |l| s +| l else null,
            };
            p.projs = setTrailingSubslice(arena, p.projs, .{ .subslice = sr }) catch return null;
            return p;
        },
        .opt => |opt| if (opt.val != .none) {
            return ipPtrToPlace(arena, zcu, opt.val, depth + 1);
        } else return null,
        .error_union => |eu| switch (eu.val) {
            .payload => |pl| return ipPtrToPlace(arena, zcu, pl, depth + 1),
            .err_name => return null,
        },
        else => return null,
    }
}

pub fn ipPtrRootNav(zcu: *const Zcu, ip_idx: InternPool.Index) ?InternPool.Nav.Index {
    var cur = ip_idx;
    var depth: u8 = 0;
    const ip = &zcu.intern_pool;
    while (depth < 64) : (depth += 1) {
        switch (ip.indexToKey(cur)) {
            .ptr => |ptr| switch (ptr.base_addr) {
                .nav => |nav| return nav,
                .field => |f| cur = f.base,
                .arr_elem => |e| cur = e.base,
                .eu_payload => |base| cur = base,
                .opt_payload => |base| cur = base,
                else => return null,
            },
            .slice => |sl| cur = sl.ptr,
            .opt => |opt| if (opt.val != .none) {
                cur = opt.val;
            } else return null,
            .error_union => |eu| switch (eu.val) {
                .payload => |pl| cur = pl,
                .err_name => return null,
            },
            else => return null,
        }
    }
    return null;
}

fn escapeListEql(a: []const EscapeSource, b: []const EscapeSource) bool {
    if (a.len != b.len) return false;
    for (a) |ea| {
        var found = false;
        for (b) |eb| {
            if (ea.alloc_idx == eb.alloc_idx and ea.kind == eb.kind) {
                found = true;
                break;
            }
        }
        if (!found) return false;
    }
    return true;
}

fn projsEql(a: []const Projection, b: []const Projection) bool {
    if (a.len != b.len) return false;
    for (a, b) |pa, pb| {
        if (!std.meta.eql(pa, pb)) return false;
    }
    return true;
}

fn storedProjEql(a: Projection, b: Projection) bool {
    return switch (a) {
        .field => |fa| switch (b) {
            .field => |fb| fa == fb,
            else => false,
        },
        .soa_col => |ca| switch (b) {
            .soa_col => |cb| ca == cb,
            else => false,
        },
        .subslice, .elem_subarray => |ra| switch (b) {
            .subslice, .elem_subarray => |rb| std.meta.eql(ra, rb),
            else => false,
        },
    };
}

pub fn storedProjsEql(a: []const Projection, b: []const Projection) bool {
    if (a.len != b.len) return false;
    for (a, b) |pa, pb| {
        if (!storedProjEql(pa, pb)) return false;
    }
    return true;
}

pub fn projsHasPrefix(prefix: []const Projection, full: []const Projection) bool {
    if (prefix.len > full.len) return false;
    for (prefix, full[0..prefix.len]) |pa, pb| {
        if (!storedProjEql(pa, pb)) return false;
    }
    return true;
}

fn projsOverlap(a: []const Projection, a_mut: bool, b: []const Projection, b_mut: bool) bool {
    const common = @min(a.len, b.len);
    for (a[0..common], b[0..common]) |pa, pb| {
        switch (pa) {
            .field => |fa| switch (pb) {
                .field => |fb| if (fa != fb) return false,
                .soa_col => if (!a_mut) return false,
                .subslice, .elem_subarray => {},
            },
            .soa_col => |ca| switch (pb) {
                .soa_col => |cb| if (ca != cb) return false,
                .field => if (!b_mut) return false,
                .subslice, .elem_subarray => {},
            },
            .subslice, .elem_subarray => |ra| switch (pb) {
                .subslice, .elem_subarray => |rb| if (!rangesOverlap(ra, rb)) return false,
                .field, .soa_col => {},
            },
        }
    }
    return true;
}

fn rootsEqual(a: PlaceRoot, b: PlaceRoot) bool {
    return switch (a) {
        .local_alloc => |ai| switch (b) {
            .local_alloc => |bi| ai == bi,
            else => false,
        },
        .param => |ai| switch (b) {
            .param => |bi| ai == bi,
            else => false,
        },
        .call_buf => |ai| switch (b) {
            .call_buf => |bi| ai == bi,
            else => false,
        },
        .global_nav => |ai| switch (b) {
            .global_nav => |bi| ai == bi,
            else => false,
        },
    };
}

pub fn placeEql(a: Place, b: Place) bool {
    if (!rootsEqual(a.root, b.root)) return false;
    if (!projsEql(a.projs, b.projs)) return false;
    if (a.splits.len != b.splits.len) return false;
    for (a.splits, b.splits) |sa, sb| {
        if (sa.call_inst != sb.call_inst or
            sa.epoch != sb.epoch or
            sa.side != sb.side) return false;
    }
    return true;
}

pub fn placesOverlap(a: Place, b: Place) bool {
    return placesOverlapEx(a, false, b, false);
}

pub fn placesOverlapEx(a: Place, a_mut: bool, b: Place, b_mut: bool) bool {
    if (!rootsEqual(a.root, b.root)) return false;

    const split_common = @min(a.splits.len, b.splits.len);
    for (0..split_common) |i| {
        if (a.splits[i].call_inst != b.splits[i].call_inst or
            a.splits[i].epoch != b.splits[i].epoch) break;
        if (a.splits[i].side != b.splits[i].side) return false;
    }

    return projsOverlap(a.projs, a_mut, b.projs, b_mut);
}

fn opaquePlaceListEql(a: []const OpaquePlace, b: []const OpaquePlace) bool {
    if (a.len != b.len) return false;
    for (a, b) |x, y| {
        if (x.is_mut != y.is_mut or !placeEql(x.place, y.place)) return false;
    }
    return true;
}

pub fn allOpaquePlacesReadOnly(ops: []const OpaquePlace) bool {
    for (ops) |op| {
        if (op.is_mut) return false;
    }
    return ops.len > 0;
}

pub fn clampOpaquePlacesForType(
    arena: Allocator,
    zcu: *const Zcu,
    ops: []const OpaquePlace,
    ty: Type,
) Allocator.Error![]const OpaquePlace {
    if (ops.len == 0 or typeCanContainMutablePtrOrSlice(ty, zcu)) return ops;
    const out = try arena.alloc(OpaquePlace, ops.len);
    for (ops, 0..) |op, i| {
        out[i] = .{ .place = op.place, .is_mut = false };
    }
    return out;
}

pub fn opaquePlacesCanMutField(
    zcu: *const Zcu,
    ops: []const OpaquePlace,
    field_ty: Type,
) bool {
    if (ptrTypeForcesReadonly(zcu, field_ty)) return false;
    if (isMutablePtrOrSlice(field_ty, zcu)) return true;
    for (ops) |op| {
        if (op.is_mut) return true;
    }
    return false;
}

fn borrowSameKey(a: Borrow, b: Borrow) bool {
    if (a.def_inst != b.def_inst or a.is_mut != b.is_mut or a.is_slice != b.is_slice or
        a.place.is_container_slice != b.place.is_container_slice or
        a.scope_inst != b.scope_inst or a.is_opaque_composite != b.is_opaque_composite or
        a.is_two_phase != b.is_two_phase or a.is_mal_alias != b.is_mal_alias or
        a.spill_origin_inst != b.spill_origin_inst or a.named_alloc_inst != b.named_alloc_inst) return false;
    if ((a.named_borrow_name == null) != (b.named_borrow_name == null)) return false;
    if (a.named_borrow_name) |an| {
        if (!std.mem.eql(u8, an, b.named_borrow_name.?)) return false;
    }
    if (!storedProjsEql(a.stored_projs, b.stored_projs)) return false;
    return placeEql(a.place, b.place);
}

pub fn ptrTypeForcesReadonly(zcu: *const Zcu, ty: Type) bool {
    const u = unwrapOptAndErr(ty, zcu);
    if (isPoisonOrNone(u)) return false;
    if (!isTypedPtrOrSlice(u, zcu)) {
        return !typeCanContainMutablePtrOrSlice(u, zcu);
    }
    if (isMutablePtrOrSlice(u, zcu)) return false;
    const child = unwrapOptAndErr(u.childType(zcu), zcu);
    return !typeCanContainMutablePtrOrSlice(child, zcu);
}

pub fn borrowForcesReadonly(air: *const Air, zcu: *const Zcu, b: Borrow) bool {
    if (b.is_mut) return false;
    const di = b.def_inst orelse return false;
    return ptrTypeForcesReadonly(zcu, air.typeOfIndex(di, &zcu.intern_pool));
}

pub fn storedBorrowForcesReadonly(air: *const Air, zcu: *const Zcu, sb: Borrow) bool {
    if (sb.is_mut) return false;
    const pi = sb.parent_inst orelse return false;
    return ptrTypeForcesReadonly(zcu, air.typeOf(pi.toRef(), &zcu.intern_pool));
}

pub fn hasMutOpaqueStoredBorrow(
    stored_borrows: []const Borrow,
    pp_opt: ?Place,
) bool {
    for (stored_borrows) |sb| {
        if (!sb.is_opaque_composite or sb.is_mal_alias) continue;
        if (pp_opt) |pp| {
            const m = matchStoredProjs(sb.stored_projs, pp.projs, true, false);
            if (!m.matched) continue;
        } else if (sb.stored_projs.len != 0) {
            continue;
        }
        if (sb.is_mut) return true;
    }
    return false;
}

pub fn matchStoredProjs(
    sb_projs: []const Projection,
    pp_projs: []const Projection,
    is_opaque: bool,
    match_whole_zero: bool,
) StoredPathMatch {
    const common = @min(sb_projs.len, pp_projs.len);
    for (sb_projs[0..common], pp_projs[0..common]) |sp, pp| {
        switch (sp) {
            .field => |sf| switch (pp) {
                .field => |pf| if (sf != pf) return .{ .matched = false },
                .soa_col => return .{ .matched = false },
                .subslice, .elem_subarray => if (is_opaque) return .{ .matched = true } else return .{ .matched = false },
            },
            .soa_col => |sc| switch (pp) {
                .soa_col => |pc| if (sc != pc) return .{ .matched = false },
                .field => return .{ .matched = false },
                .subslice, .elem_subarray => if (is_opaque) return .{ .matched = true } else return .{ .matched = false },
            },
            .subslice, .elem_subarray => |sr| switch (pp) {
                .subslice, .elem_subarray => |pr| if (!rangesOverlap(sr, pr)) return .{ .matched = false },
                .field, .soa_col => if (is_opaque) return .{ .matched = true } else return .{ .matched = false },
            },
        }
    }

    if (sb_projs.len >= pp_projs.len) {
        return .{ .matched = true, .rem_projs = sb_projs[pp_projs.len..] };
    }
    if (is_opaque) {
        return .{ .matched = true };
    }
    if (sb_projs.len == 0 and match_whole_zero) {
        return .{ .matched = true };
    }
    for (pp_projs[sb_projs.len..]) |pp| {
        switch (pp) {
            .subslice, .elem_subarray => {},
            .field, .soa_col => return .{ .matched = false },
        }
    }
    return .{ .matched = true };
}

pub fn adjustSubarraySliceLoadRemProjs(
    arena: Allocator,
    zcu: *const Zcu,
    pp: Place,
    res_ty: Type,
    sb_projs: []const Projection,
    rem_projs: []const Projection,
) Allocator.Error!struct { projs: []const Projection, became_opaque: bool } {
    const u_res_ty = unwrapOptAndErr(res_ty, zcu);
    if (isPoisonOrNone(u_res_ty) or u_res_ty.zigTypeTag(zcu) != .array) {
        return .{ .projs = rem_projs, .became_opaque = false };
    }
    const pr = trailingSubslice(pp) orelse return .{ .projs = rem_projs, .became_opaque = false };
    if (u_res_ty.arrayLen(zcu) == 1 and
        pr.start != null and pr.end != null and pr.start.? +| 1 == pr.end.?)
    {
        return .{
            .projs = try prependProj(arena, .{ .elem_subarray = .{ .start = 0, .end = 1 } }, rem_projs),
            .became_opaque = false,
        };
    }
    if (sb_projs.len >= pp.projs.len and pp.projs.len > 0) {
        const sr_opt: ?SliceRange = switch (sb_projs[pp.projs.len - 1]) {
            .subslice, .elem_subarray => |sr| sr,
            else => null,
        };
        if (sr_opt) |sr| {
            const shifted: SliceRange = if (pr.start != null and sr.start != null and sr.end != null and sr.start.? >= pr.start.?)
                .{ .start = sr.start.? - pr.start.?, .end = sr.end.? - pr.start.? }
            else
                .{ .start = null, .end = null };
            return .{
                .projs = try prependProj(arena, .{ .elem_subarray = shifted }, rem_projs),
                .became_opaque = shifted.start == null,
            };
        }
    }
    return .{ .projs = rem_projs, .became_opaque = false };
}

pub fn singlePlaceSlice(arena: Allocator, p: Place) Allocator.Error![]const Place {
    const single = try arena.alloc(Place, 1);
    single[0] = p;
    return single;
}

pub fn singleOpaquePlaceSlice(arena: Allocator, op: OpaquePlace) Allocator.Error![]const OpaquePlace {
    const single = try arena.alloc(OpaquePlace, 1);
    single[0] = op;
    return single;
}

pub fn toPlaces(arena: Allocator, ops: []const OpaquePlace) Allocator.Error![]const Place {
    if (ops.len == 0) return &.{};
    const out = try arena.alloc(Place, ops.len);
    for (ops, 0..) |op, i| out[i] = op.place;
    return out;
}

pub fn mergeOpaqueAsPlaces(
    arena: Allocator,
    dst: []const Place,
    ops: []const OpaquePlace,
) Allocator.Error![]const Place {
    if (ops.len == 0) return dst;
    return mergePlaceLists(arena, dst, try toPlaces(arena, ops));
}

pub fn placesToOpaque(
    arena: Allocator,
    ps: []const Place,
    is_mut: bool,
) Allocator.Error![]const OpaquePlace {
    if (ps.len == 0) return &.{};
    const out = try arena.alloc(OpaquePlace, ps.len);
    for (ps, 0..) |p, i| out[i] = .{ .place = p, .is_mut = is_mut };
    return out;
}

pub fn stripUnadornedCallBufsOpaque(arena: Allocator, ops: []const OpaquePlace) Allocator.Error![]const OpaquePlace {
    var has_call_buf = false;
    for (ops) |op| {
        if (isUnadornedOwnedCallBuf(op.place)) {
            has_call_buf = true;
            break;
        }
    }
    if (!has_call_buf) return ops;
    var out: std.ArrayList(OpaquePlace) = .empty;
    for (ops) |op| {
        if (!isUnadornedOwnedCallBuf(op.place)) {
            try out.append(arena, op);
        }
    }
    return out.items;
}

pub fn mergeEscapeLists(arena: Allocator, a: []const EscapeSource, b: []const EscapeSource) Allocator.Error![]const EscapeSource {
    if (a.len == 0) return b;
    if (b.len == 0) return a;
    var list: std.ArrayList(EscapeSource) = .empty;
    try list.appendSlice(arena, a);
    for (b) |item| {
        var found = false;
        for (list.items) |existing| {
            if (existing.alloc_idx == item.alloc_idx and existing.kind == item.kind) {
                found = true;
                break;
            }
        }
        if (!found) try list.append(arena, item);
    }
    return list.items;
}

pub fn mergePlaceLists(arena: Allocator, a: []const Place, b: []const Place) Allocator.Error![]const Place {
    if (b.len == 0) return a;
    if (a.len == 0) return try arena.dupe(Place, b);
    var out: std.ArrayList(Place) = .empty;
    try out.appendSlice(arena, a);
    for (b) |pb| {
        var found = false;
        for (out.items) |pa| {
            if (placeEql(pa, pb)) {
                found = true;
                break;
            }
        }
        if (!found) try out.append(arena, pb);
    }
    return out.items;
}

pub fn mergeOpaquePlaceLists(
    arena: Allocator,
    a: []const OpaquePlace,
    b: []const OpaquePlace,
) Allocator.Error![]const OpaquePlace {
    if (b.len == 0) return a;
    if (a.len == 0) return try arena.dupe(OpaquePlace, b);
    var out: std.ArrayList(OpaquePlace) = .empty;
    try out.appendSlice(arena, a);
    for (b) |item| {
        var found = false;
        for (out.items) |*existing| {
            if (placeEql(existing.place, item.place)) {
                existing.is_mut = existing.is_mut or item.is_mut;
                found = true;
                break;
            }
        }
        if (!found) try out.append(arena, item);
    }
    return out.items;
}

pub fn mergeSplitPairs(arena: Allocator, a: ?SplitPair, b: ?SplitPair) Allocator.Error!?SplitPair {
    const av = a orelse return b;
    const bv = b orelse return a;
    return .{
        .left = try mergePlaceLists(arena, av.left, bv.left),
        .right = try mergePlaceLists(arena, av.right, bv.right),
        .is_mut = av.is_mut or bv.is_mut,
    };
}

pub const MergedStoredSplitPairs = struct {
    items: []const StoredSplitPair,
    changed: bool,
};

pub fn mergeStoredSplitPairs(
    arena: Allocator,
    a: []const StoredSplitPair,
    b: []const StoredSplitPair,
) Allocator.Error!MergedStoredSplitPairs {
    if (b.len == 0) return .{ .items = a, .changed = false };
    if (a.len == 0) return .{ .items = try arena.dupe(StoredSplitPair, b), .changed = true };
    var changed = false;
    var out: std.ArrayList(StoredSplitPair) = .empty;
    try out.appendSlice(arena, a);
    for (b) |sb| {
        var matched: ?usize = null;
        for (out.items, 0..) |ex, idx| {
            if (storedProjsEql(ex.projs, sb.projs)) {
                matched = idx;
                break;
            }
        }
        if (matched) |idx| {
            const prev_l = out.items[idx].pair.left.len;
            const prev_r = out.items[idx].pair.right.len;
            const prev_mut = out.items[idx].pair.is_mut;
            const merged = (try mergeSplitPairs(arena, out.items[idx].pair, sb.pair)).?;
            out.items[idx].pair = merged;
            if (merged.left.len != prev_l or merged.right.len != prev_r or merged.is_mut != prev_mut) {
                changed = true;
            }
        } else {
            try out.append(arena, sb);
            changed = true;
        }
    }
    return .{ .items = out.items, .changed = changed };
}

pub fn mergeStoredFieldPlaces(
    arena: Allocator,
    a: []const StoredPlace,
    b: []const StoredPlace,
) Allocator.Error![]const StoredPlace {
    if (b.len == 0) return a;
    if (a.len == 0) return try arena.dupe(StoredPlace, b);
    var list: std.ArrayList(StoredPlace) = .empty;
    try list.appendSlice(arena, a);
    for (b) |item| {
        var found = false;
        for (list.items) |ex| {
            if (storedProjsEql(ex.projs, item.projs) and
                placeEql(ex.place, item.place))
            {
                found = true;
                break;
            }
        }
        if (!found) try list.append(arena, item);
    }
    return list.items;
}

pub fn mergeOutSlicePaths(
    arena: Allocator,
    a: []const ProjPath,
    b: []const ProjPath,
) Allocator.Error![]const ProjPath {
    if (b.len == 0) return a;
    if (a.len == 0) return try arena.dupe(ProjPath, b);
    var list: std.ArrayList(ProjPath) = .empty;
    try list.appendSlice(arena, a);
    for (b) |item| {
        var found = false;
        for (list.items) |ex| {
            if (storedProjsEql(ex.projs, item.projs)) {
                found = true;
                break;
            }
        }
        if (!found) try list.append(arena, item);
    }
    return list.items;
}

pub fn mergeBorrowLists(arena: Allocator, a: []const Borrow, b: []const Borrow) Allocator.Error![]const Borrow {
    if (b.len == 0) return a;
    if (a.len == 0) return try arena.dupe(Borrow, b);
    var list: std.ArrayList(Borrow) = .empty;
    try list.appendSlice(arena, a);
    for (b) |item| {
        var found = false;
        for (list.items) |existing| {
            if (borrowSameKey(existing, item)) {
                found = true;
                break;
            }
        }
        if (!found) try list.append(arena, item);
    }
    return list.items;
}

pub fn cloneState(arena: Allocator, src: *const AnalysisState) Allocator.Error!AnalysisState {
    const allocs_copy = try arena.alloc(AllocState, src.allocs.len);
    @memcpy(allocs_copy, src.allocs);
    var borrows_copy: std.ArrayList(Borrow) = .empty;
    try borrows_copy.appendSlice(arena, src.borrows.items);
    return .{
        .allocs = allocs_copy,
        .borrows = borrows_copy,
    };
}

pub fn joinStateInto(arena: Allocator, dst: *AnalysisState, src: *const AnalysisState) Allocator.Error!bool {
    var changed = false;
    const n = @min(dst.allocs.len, src.allocs.len);
    for (dst.allocs[0..n], src.allocs[0..n]) |*d, s| {
        const merged = try mergeEscapeLists(arena, d.escape_provs, s.escape_provs);
        if (!escapeListEql(d.escape_provs, merged)) {
            d.escape_provs = merged;
            changed = true;
        }
        if (s.arg_target and !d.arg_target) {
            d.arg_target = true;
            changed = true;
        }
        if (d.global_target == null and s.global_target != null) {
            d.global_target = s.global_target;
            changed = true;
        }
        const prev_plen = d.stored_places.len;
        d.stored_places = try mergePlaceLists(arena, d.stored_places, s.stored_places);
        if (d.stored_places.len != prev_plen) changed = true;

        const prev_fplen = d.stored_field_places.len;
        d.stored_field_places = try mergeStoredFieldPlaces(arena, d.stored_field_places, s.stored_field_places);
        if (d.stored_field_places.len != prev_fplen) changed = true;

        const prev_ofp = d.stored_opaque_field_places;
        const merged_ofp = try mergeOpaquePlaceLists(arena, prev_ofp, s.stored_opaque_field_places);
        if (!opaquePlaceListEql(prev_ofp, merged_ofp)) {
            d.stored_opaque_field_places = merged_ofp;
            changed = true;
        }

        const m_ssp = try mergeStoredSplitPairs(arena, d.stored_split_pairs, s.stored_split_pairs);
        if (m_ssp.changed) changed = true;
        d.stored_split_pairs = m_ssp.items;

        const prev_oslen = d.out_slice_paths.len;
        d.out_slice_paths = try mergeOutSlicePaths(arena, d.out_slice_paths, s.out_slice_paths);
        if (d.out_slice_paths.len != prev_oslen) changed = true;

        if (d.spill_src_alloc == null and s.spill_src_alloc != null) {
            d.spill_src_alloc = s.spill_src_alloc;
            changed = true;
        }
        if (s.spill_parent_insts.len > 0) {
            var merged_sp: std.ArrayList(Air.Inst.Index) = .empty;
            try merged_sp.appendSlice(arena, d.spill_parent_insts);
            var sp_added = false;
            for (s.spill_parent_insts) |sp| {
                var seen = false;
                for (merged_sp.items) |ex| {
                    if (ex == sp) {
                        seen = true;
                        break;
                    }
                }
                if (!seen and merged_sp.items.len < 8) {
                    try merged_sp.append(arena, sp);
                    sp_added = true;
                }
            }
            if (sp_added) {
                d.spill_parent_insts = merged_sp.items;
                changed = true;
            }
        }
        if (s.is_out_slice and !d.is_out_slice) {
            d.is_out_slice = true;
            changed = true;
        }
        const merged_sb = try mergeBorrowLists(arena, d.stored_borrows, s.stored_borrows);
        if (merged_sb.len != d.stored_borrows.len) {
            d.stored_borrows = merged_sb;
            changed = true;
        }
    }
    for (src.borrows.items) |sb| {
        var found = false;
        for (dst.borrows.items) |db| {
            if (borrowSameKey(db, sb)) {
                found = true;
                break;
            }
        }
        if (!found) {
            try dst.borrows.append(arena, sb);
            changed = true;
        }
    }
    return changed;
}

pub fn popScopeBorrows(state: *AnalysisState, scope_inst: Air.Inst.Index) void {
    var write_idx: usize = 0;
    for (state.borrows.items) |b| {
        if (b.scope_inst == scope_inst) continue;
        state.borrows.items[write_idx] = b;
        write_idx += 1;
    }
    state.borrows.items.len = write_idx;
}

pub fn clearBorrowsForRoot(arena: Allocator, state: *AnalysisState, target_root: PlaceRoot) Allocator.Error!void {
    var write_idx: usize = 0;
    for (state.borrows.items) |b| {
        if (rootsEqual(b.place.root, target_root)) continue;
        state.borrows.items[write_idx] = b;
        write_idx += 1;
    }
    state.borrows.items.len = write_idx;

    for (state.allocs) |*as| {
        if (as.stored_borrows.len == 0) continue;
        var has_target = false;
        for (as.stored_borrows) |sb| {
            if (rootsEqual(sb.place.root, target_root)) {
                has_target = true;
                break;
            }
        }
        if (!has_target) continue;
        var kept: std.ArrayList(Borrow) = .empty;
        for (as.stored_borrows) |sb| {
            if (rootsEqual(sb.place.root, target_root)) continue;
            try kept.append(arena, sb);
        }
        as.stored_borrows = kept.items;
    }
}

pub fn clearBorrowsTargetingAlloc(arena: Allocator, state: *AnalysisState, target_aidx: u32) Allocator.Error!void {
    return clearBorrowsForRoot(arena, state, .{ .local_alloc = target_aidx });
}

pub fn markVisitedAlloc(
    arena: Allocator,
    visited: *std.ArrayList(VisitedAlloc),
    aidx: u32,
    filter_place: ?Place,
    outer_force_readonly: bool,
    preserve_inner_slice: bool,
) Allocator.Error!bool {
    const fprojs: []const Projection = if (filter_place) |fp| fp.projs else &.{};

    for (visited.items) |v| {
        if (v.aidx == aidx and
            v.outer_force_readonly == outer_force_readonly and
            v.preserve_inner_slice == preserve_inner_slice and
            projsEql(v.filter_projs, fprojs))
        {
            return false;
        }
    }
    try visited.append(arena, .{
        .aidx = aidx,
        .filter_projs = fprojs,
        .outer_force_readonly = outer_force_readonly,
        .preserve_inner_slice = preserve_inner_slice,
    });
    return true;
}
