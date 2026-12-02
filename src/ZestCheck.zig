//! Zest safety analysis passes and diagnostic helpers.

const std = @import("std");
const Allocator = std.mem.Allocator;
const Io = std.Io;
const Air = @import("Air.zig");
const InternPool = @import("InternPool.zig");
const Sema = @import("Sema.zig");
const Type = @import("Type.zig");
const Value = @import("Value.zig");
const Zcu = @import("Zcu.zig");
const Zir = std.zig.Zir;

const log = std.log.scoped(.zest_check);
const ZestEscapeAlias = @import("ZestEscapeAlias.zig");
const ZestAffine = @import("ZestAffine.zig");
const ZestRace = @import("ZestRace.zig");

pub const Note = struct {
    src_loc: Zcu.LazySrcLoc,
    msg: []const u8,
};

fn createErrorMsg(
    zcu: *Zcu,
    src_loc: Zcu.LazySrcLoc,
    note: ?Note,
    comptime format: []const u8,
    args: anytype,
) Allocator.Error!*Zcu.ErrorMsg {
    const gpa = zcu.gpa;
    const err_msg = try Zcu.ErrorMsg.create(gpa, src_loc, format, args);
    errdefer err_msg.destroy(gpa);

    if (note) |n| {
        try zcu.errNote(n.src_loc, err_msg, "{s}", .{n.msg});
    }
    return err_msg;
}

/// Emits a primary diagnostic (and optional secondary note) for `anal_unit` into
/// `zcu.failed_analysis` and returns `error.AlreadyReported`.
pub fn reportError(
    zcu: *Zcu,
    anal_unit: InternPool.AnalUnit,
    src_loc: Zcu.LazySrcLoc,
    note: ?Note,
    comptime format: []const u8,
    args: anytype,
) Zcu.SemaError {
    std.debug.assert(!zcu.transitive_failed_analysis.contains(anal_unit));

    const gpa = zcu.gpa;
    if (zcu.failed_analysis.contains(anal_unit)) return error.AlreadyReported;

    const err_msg = try createErrorMsg(zcu, src_loc, note, format, args);
    err_msg.reference_trace_root = anal_unit.toOptional();

    zcu.failed_analysis.putNoClobber(gpa, anal_unit, err_msg) catch |err| {
        err_msg.destroy(gpa);
        return err;
    };
    return error.AlreadyReported;
}

// ---------------------------------------------------------------------------
// Pass 1: Sema-level raw unsafe checks (active only for `.zest` source files)
// ---------------------------------------------------------------------------

pub fn checkPtrCastFlags(
    sema: *Sema,
    block: *Sema.Block,
    src: Zcu.LazySrcLoc,
    flags: Zir.Inst.FullPtrCastFlags,
) Zcu.CompileError!void {
    if (!block.getFileScope(sema.pt.zcu).isZest()) return;
    if (flags.ptr_cast) {
        return sema.fail(block, src, "zest.raw.ptr_cast: @ptrCast is forbidden in .zest files", .{});
    }
    if (flags.align_cast) {
        return sema.fail(block, src, "zest.raw.align_cast: @alignCast is forbidden in .zest files", .{});
    }
    if (flags.const_cast) {
        return sema.fail(block, src, "zest.raw.const_cast: @constCast is forbidden in .zest files", .{});
    }
    if (flags.volatile_cast) {
        return sema.fail(block, src, "zest.raw.volatile_cast: @volatileCast is forbidden in .zest files", .{});
    }
    if (flags.addrspace_cast) {
        return sema.fail(block, src, "zest.raw.addrspace_cast: @addrSpaceCast is forbidden in .zest files", .{});
    }
}

pub fn checkSetRuntimeSafetyFalse(
    sema: *Sema,
    block: *Sema.Block,
    src: Zcu.LazySrcLoc,
) Zcu.CompileError!void {
    if (!block.getFileScope(sema.pt.zcu).isZest()) return;
    return sema.fail(
        block,
        src,
        "zest.raw.runtime_safety_off: @setRuntimeSafety(false) is forbidden in .zest files",
        .{},
    );
}

pub fn checkFieldParentPtr(
    sema: *Sema,
    block: *Sema.Block,
    src: Zcu.LazySrcLoc,
) Zcu.CompileError!void {
    if (!block.getFileScope(sema.pt.zcu).isZest()) return;
    return sema.fail(
        block,
        src,
        "zest.raw.field_parent_ptr: @fieldParentPtr is forbidden in .zest files",
        .{},
    );
}

pub fn checkPtrFromInt(
    sema: *Sema,
    block: *Sema.Block,
    src: Zcu.LazySrcLoc,
) Zcu.CompileError!void {
    if (!block.getFileScope(sema.pt.zcu).isZest()) return;
    return sema.fail(block, src, "zest.raw.ptr_from_int: @ptrFromInt is forbidden in .zest files", .{});
}

pub fn checkIntFromPtr(
    sema: *Sema,
    block: *Sema.Block,
    src: Zcu.LazySrcLoc,
) Zcu.CompileError!void {
    if (!block.getFileScope(sema.pt.zcu).isZest()) return;
    return sema.fail(block, src, "zest.raw.int_from_ptr: @intFromPtr is forbidden in .zest files", .{});
}

pub fn checkInlineAsm(
    sema: *Sema,
    block: *Sema.Block,
    src: Zcu.LazySrcLoc,
) Zcu.CompileError!void {
    if (!block.getFileScope(sema.pt.zcu).isZest()) return;
    return sema.fail(block, src, "zest.raw.inline_asm: inline assembly is forbidden in .zest files", .{});
}

pub fn checkPtrSize(
    sema: *Sema,
    block: *Sema.Block,
    src: Zcu.LazySrcLoc,
    size: std.lang.Type.Pointer.Size,
) Zcu.CompileError!void {
    if (!block.getFileScope(sema.pt.zcu).isZest()) return;
    switch (size) {
        .one, .slice => {},
        .many => return sema.fail(
            block,
            src,
            "zest.raw.many_ptr: unbounded many-item pointer '[*]T' is forbidden in .zest files; use a slice '[]T'",
            .{},
        ),
        .c => return sema.fail(
            block,
            src,
            "zest.raw.c_ptr: C pointer '[*c]T' is forbidden in .zest files",
            .{},
        ),
    }
}

pub fn checkExtern(
    sema: *Sema,
    block: *Sema.Block,
    src: Zcu.LazySrcLoc,
) Zcu.CompileError!void {
    if (!block.getFileScope(sema.pt.zcu).isZest()) return;
    return sema.fail(
        block,
        src,
        "zest.raw.extern_ffi: extern FFI declarations belong in .zig substrate modules, not .zest",
        .{},
    );
}

pub fn checkBareUnion(
    sema: *Sema,
    block: *Sema.Block,
    src: Zcu.LazySrcLoc,
) Zcu.CompileError!void {
    if (!block.getFileScope(sema.pt.zcu).isZest()) return;
    return sema.fail(
        block,
        src,
        "zest.raw.bare_union: untagged bare unions are forbidden in .zest files; use a tagged union 'union(enum)'",
        .{},
    );
}

// ---------------------------------------------------------------------------
// Pass 1: AIR-level uninitialized / conditional-init dataflow analysis
// ---------------------------------------------------------------------------

const InitState = enum {
    init,
    maybe_init,
    partial,
    uninit,
};

pub const DbgLoc = struct {
    nav: InternPool.Nav.Index,
    line: u32,
    column: u32,
    has_dbg: bool,
};

pub fn resolveLoc(zcu: *Zcu, loc: DbgLoc) Zcu.LazySrcLoc {
    if (!loc.has_dbg) return zcu.navSrcLoc(loc.nav);
    const ip = &zcu.intern_pool;
    const nav_obj = ip.getNav(loc.nav);
    const tracked = nav_obj.srcInst(ip);
    const resolved = tracked.resolveFull(ip) orelse return zcu.navSrcLoc(loc.nav);
    const file = zcu.fileByIndex(resolved.file);
    const source = file.getSource(zcu) catch return zcu.navSrcLoc(loc.nav);
    const target_line = zcu.navSrcLine(loc.nav) + loc.line;
    var byte_off: usize = 0;
    var line_num: u32 = 0;
    while (line_num < target_line and byte_off < source.len) : (byte_off += 1) {
        if (source[byte_off] == '\n') line_num += 1;
    }
    byte_off += loc.column;
    if (byte_off >= source.len) return zcu.navSrcLoc(loc.nav);
    return .{
        .baseline = .{ .inst = tracked, .node = .main },
        .offset = .{ .byte_abs = @intCast(byte_off) },
    };
}

fn pathEql(a: []const ?u32, b: []const ?u32) bool {
    if (a.len != b.len) return false;
    for (a, b) |ae, be| {
        if (ae != be) return false;
    }
    return true;
}

fn pathHasWildcard(path: []const ?u32) bool {
    for (path) |e| {
        if (e == null) return true;
    }
    return false;
}

fn appendPathElem(arena: Allocator, base: []const ?u32, elem: ?u32) Allocator.Error![]const ?u32 {
    const out = try arena.alloc(?u32, base.len + 1);
    @memcpy(out[0..base.len], base);
    out[base.len] = elem;
    return out;
}

fn replaceLastPathElem(arena: Allocator, base: []const ?u32, elem: ?u32) Allocator.Error![]const ?u32 {
    if (base.len == 0) return &.{};
    const out = try arena.dupe(?u32, base);
    out[out.len - 1] = elem;
    return out;
}

const MAX_ORIGINS = 16;

const OriginList = struct {
    first: ?PtrOrigin = null,
    rest: []const PtrOrigin = &.{},

    fn single(o: PtrOrigin) OriginList {
        return .{ .first = o };
    }

    fn isEmpty(self: OriginList) bool {
        return self.first == null;
    }

    fn count(self: OriginList) usize {
        return if (self.first == null) 0 else 1 + self.rest.len;
    }

    fn slice(self: OriginList, buf: *[MAX_ORIGINS]PtrOrigin) []const PtrOrigin {
        const f = self.first orelse return &.{};
        buf[0] = f;
        const n = @min(self.rest.len, MAX_ORIGINS - 1);
        @memcpy(buf[1 .. 1 + n], self.rest[0..n]);
        return buf[0 .. 1 + n];
    }

    fn contains(self: OriginList, o: PtrOrigin) bool {
        const f = self.first orelse return false;
        if (originEql(f, o)) return true;
        for (self.rest) |r| {
            if (originEql(r, o)) return true;
        }
        return false;
    }

    fn eql(a: OriginList, b: OriginList) bool {
        if (a.count() != b.count()) return false;
        const af = a.first orelse return true;
        if (!b.contains(af)) return false;
        for (a.rest) |ar| {
            if (!b.contains(ar)) return false;
        }
        return true;
    }

    fn fromSlice(arena: Allocator, items: []const PtrOrigin) Allocator.Error!OriginList {
        if (items.len == 0) return .{};
        var dedup: [MAX_ORIGINS]PtrOrigin = undefined;
        var len: usize = 0;
        for (items) |item| {
            var dup = false;
            for (dedup[0..len]) |ex| {
                if (originEql(ex, item)) {
                    dup = true;
                    break;
                }
            }
            if (!dup and len < MAX_ORIGINS) {
                dedup[len] = item;
                len += 1;
            }
        }
        if (len == 0) return .{};
        if (len == 1) return .{ .first = dedup[0] };
        return .{
            .first = dedup[0],
            .rest = try arena.dupe(PtrOrigin, dedup[1..len]),
        };
    }

    fn join(arena: Allocator, a: OriginList, b: OriginList) Allocator.Error!OriginList {
        if (a.isEmpty()) return b;
        if (b.isEmpty()) return a;
        if (a.eql(b)) return a;
        var buf: [MAX_ORIGINS]PtrOrigin = undefined;
        var len: usize = 0;
        var abuf: [MAX_ORIGINS]PtrOrigin = undefined;
        for (a.slice(&abuf)) |ao| {
            if (len < MAX_ORIGINS) {
                buf[len] = ao;
                len += 1;
            }
        }
        var bbuf: [MAX_ORIGINS]PtrOrigin = undefined;
        for (b.slice(&bbuf)) |bo| {
            var dup = false;
            for (buf[0..len]) |ex| {
                if (originEql(ex, bo)) {
                    dup = true;
                    break;
                }
            }
            if (!dup and len < MAX_ORIGINS) {
                buf[len] = bo;
                len += 1;
            }
        }
        if (len == 0) return .{};
        if (len == 1) return .{ .first = buf[0] };
        return .{
            .first = buf[0],
            .rest = try arena.dupe(PtrOrigin, buf[1..len]),
        };
    }
};

const ValKind = enum {
    defined,
    partial_undef,
    undef,
};

const PtrTaint = packed struct {
    mal_bytes: bool = false,
    always_uninit: bool = false,
    invariant_field: bool = false,
};

const FieldVal = struct {
    index: ?u32,
    val: AbsVal,
};

/// Unified recursive abstract value lattice for uninitialized memory, container
/// empty-buffer state, pointer origins, pointee views, and pointer taint across arbitrary depth.
const AbsVal = struct {
    kind: ValKind = .defined,
    mal_bytes_undef: bool = false,
    is_untrusted_container: bool = false,
    origins: OriginList = .{},
    ptr_taint: PtrTaint = .{},
    deref: ?*const AbsVal = null,
    /// Sorted by index: `null` (wildcard) first if present, then ascending `u32`.
    fields: []const FieldVal = &.{},
};

const RlsEntry = struct {
    path: []const ?u32 = &.{},
    finalized: bool = false,
    field_mask: u8 = 0,
    nonzero_len: bool = false,
    uninit_buf: bool = false,

    fn eql(a: RlsEntry, b: RlsEntry) bool {
        return a.finalized == b.finalized and
            a.field_mask == b.field_mask and
            a.nonzero_len == b.nonzero_len and
            a.uninit_buf == b.uninit_buf and
            pathEql(a.path, b.path);
    }
};

const AllocSlot = struct {
    state: InitState,
    is_zest: bool,
    var_name: ?[:0]const u8,
    undef_loc: ?DbgLoc,
    val: AbsVal = .{},
    rls_entries: []const RlsEntry = &.{},
};

const PtrOrigin = struct {
    alloc_idx: u32,
    is_partial: bool,
    path: []const ?u32 = &.{},
    has_untracked_offset: bool = false,
    is_elem_view: bool = false,
    mal_depths: []const u32 = &.{},

    fn effectivePath(self: PtrOrigin, arena: Allocator) Allocator.Error![]const ?u32 {
        if (!self.has_untracked_offset or self.is_elem_view) return self.path;
        return appendPathElem(arena, self.path, null);
    }
};

fn depthsEql(a: []const u32, b: []const u32) bool {
    return std.mem.eql(u32, a, b);
}

fn appendDepth(arena: Allocator, base: []const u32, d: u32) Allocator.Error![]const u32 {
    for (base) |existing| {
        if (existing == d) return base;
    }
    const out = try arena.alloc(u32, base.len + 1);
    @memcpy(out[0..base.len], base);
    out[base.len] = d;
    return out;
}

fn originEql(ao: PtrOrigin, bo: PtrOrigin) bool {
    return ao.alloc_idx == bo.alloc_idx and ao.is_partial == bo.is_partial and
        ao.has_untracked_offset == bo.has_untracked_offset and
        ao.is_elem_view == bo.is_elem_view and
        pathEql(ao.path, bo.path) and
        depthsEql(ao.mal_depths, bo.mal_depths);
}

const StateVec = std.ArrayList(AllocSlot);

const ExitKind = enum {
    terminated,
    fallthrough,
};

fn allocVal(arena: Allocator, v: AbsVal) Allocator.Error!*const AbsVal {
    const p = try arena.create(AbsVal);
    p.* = v;
    return p;
}

fn targetVal(v: AbsVal) AbsVal {
    return if (v.deref) |d| d.* else v;
}

fn isTrivialDefined(v: AbsVal) bool {
    return v.kind == .defined and
        !v.mal_bytes_undef and
        !v.is_untrusted_container and
        v.origins.isEmpty() and
        v.ptr_taint == PtrTaint{} and
        v.deref == null and
        v.fields.len == 0;
}

fn isTrivialUndef(v: AbsVal) bool {
    return v.kind == .undef and
        !v.mal_bytes_undef and
        !v.is_untrusted_container and
        v.origins.isEmpty() and
        v.ptr_taint == PtrTaint{} and
        v.deref == null and
        v.fields.len == 0;
}

fn fieldIndexLessThan(a: ?u32, b: ?u32) bool {
    if (a == null) return b != null;
    if (b == null) return false;
    return a.? < b.?;
}

fn findField(v: AbsVal, idx: ?u32) ?AbsVal {
    if (idx == null) {
        return if (v.fields.len > 0 and v.fields[0].index == null) v.fields[0].val else null;
    }
    const target = idx.?;
    var lo: usize = if (v.fields.len > 0 and v.fields[0].index == null) 1 else 0;
    var hi: usize = v.fields.len;
    while (lo < hi) {
        const mid = lo + (hi - lo) / 2;
        const mid_idx = v.fields[mid].index.?;
        if (mid_idx == target) return v.fields[mid].val;
        if (mid_idx < target) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    return null;
}

fn valEql(a: AbsVal, b: AbsVal) bool {
    if (a.kind != b.kind) return false;
    if (a.mal_bytes_undef != b.mal_bytes_undef) return false;
    if (a.is_untrusted_container != b.is_untrusted_container) return false;
    if (a.ptr_taint != b.ptr_taint) return false;
    if (!a.origins.eql(b.origins)) return false;
    if ((a.deref == null) != (b.deref == null)) return false;
    if (a.deref) |ad| {
        if (!valEql(ad.*, b.deref.?.*)) return false;
    }
    if (a.fields.len != b.fields.len) return false;
    for (a.fields, b.fields) |af, bf| {
        if (af.index != bf.index or !valEql(af.val, bf.val)) return false;
    }
    return true;
}

fn implicitDefault(v: AbsVal) AbsVal {
    if (findField(v, null)) |wv| {
        if (v.kind == .undef) {
            var out = wv;
            out.kind = .undef;
            return out;
        }
        return wv;
    }
    return .{ .kind = if (v.kind == .undef) .undef else .defined };
}

fn matchesImplicit(v: AbsVal, parent_kind: ValKind, wild_opt: ?AbsVal) bool {
    if (wild_opt) |w| return valEql(v, w);
    return if (parent_kind == .undef) isTrivialUndef(v) else isTrivialDefined(v);
}

fn joinVal(arena: Allocator, a: AbsVal, b: AbsVal) Allocator.Error!AbsVal {
    if (a.fields.len == 0 and b.fields.len == 0 and a.deref == null and b.deref == null and
        a.kind == b.kind and a.mal_bytes_undef == b.mal_bytes_undef and
        a.is_untrusted_container == b.is_untrusted_container and
        a.ptr_taint == b.ptr_taint and a.origins.eql(b.origins))
    {
        return a;
    }
    const joined_kind: ValKind = if (a.kind == .undef or b.kind == .undef)
        .undef
    else if (a.kind == .partial_undef or b.kind == .partial_undef)
        .partial_undef
    else
        .defined;

    const a_wild = findField(a, null);
    const b_wild = findField(b, null);
    const a_def = implicitDefault(a);
    const b_def = implicitDefault(b);

    var jw_opt: ?AbsVal = null;
    if (a_wild != null or b_wild != null) {
        const jw = try joinVal(arena, a_def, b_def);
        const drop_wild = if (joined_kind == .undef) isTrivialUndef(jw) else isTrivialDefined(jw);
        if (!drop_wild) jw_opt = jw;
    }

    var out_fields: std.ArrayList(FieldVal) = .empty;
    if (jw_opt) |jw| {
        try out_fields.append(arena, .{ .index = null, .val = jw });
    }
    var ia: usize = if (a_wild != null) 1 else 0;
    var ib: usize = if (b_wild != null) 1 else 0;
    while (ia < a.fields.len or ib < b.fields.len) {
        if (ia < a.fields.len and (ib >= b.fields.len or a.fields[ia].index.? < b.fields[ib].index.?)) {
            const af = a.fields[ia];
            ia += 1;
            const jv = try joinVal(arena, af.val, b_def);
            if (!matchesImplicit(jv, joined_kind, jw_opt)) {
                try out_fields.append(arena, .{ .index = af.index, .val = jv });
            }
        } else if (ib < b.fields.len and (ia >= a.fields.len or b.fields[ib].index.? < a.fields[ia].index.?)) {
            const bf = b.fields[ib];
            ib += 1;
            const jv = try joinVal(arena, a_def, bf.val);
            if (!matchesImplicit(jv, joined_kind, jw_opt)) {
                try out_fields.append(arena, .{ .index = bf.index, .val = jv });
            }
        } else {
            const af = a.fields[ia];
            const bf = b.fields[ib];
            ia += 1;
            ib += 1;
            const jv = try joinVal(arena, af.val, bf.val);
            if (!matchesImplicit(jv, joined_kind, jw_opt)) {
                try out_fields.append(arena, .{ .index = af.index, .val = jv });
            }
        }
    }

    const joined_deref: ?*const AbsVal = if (a.deref != null and b.deref != null)
        try allocVal(arena, try joinVal(arena, a.deref.?.*, b.deref.?.*))
    else if (a.deref) |ad|
        ad
    else
        b.deref;

    return .{
        .kind = joined_kind,
        .mal_bytes_undef = a.mal_bytes_undef or b.mal_bytes_undef,
        .is_untrusted_container = a.is_untrusted_container or b.is_untrusted_container,
        .origins = try OriginList.join(arena, a.origins, b.origins),
        .ptr_taint = .{
            .mal_bytes = a.ptr_taint.mal_bytes or b.ptr_taint.mal_bytes,
            .always_uninit = a.ptr_taint.always_uninit or b.ptr_taint.always_uninit,
            .invariant_field = a.ptr_taint.invariant_field or b.ptr_taint.invariant_field,
        },
        .deref = joined_deref,
        .fields = out_fields.items,
    };
}

fn projectVal(arena: Allocator, v: AbsVal, index_opt: ?u32) Allocator.Error!AbsVal {
    if (index_opt) |idx| {
        if (findField(v, idx)) |fv| return fv;
        if (findField(v, null)) |wv| {
            if (v.kind == .undef) {
                var out = wv;
                out.kind = .undef;
                return out;
            }
            return wv;
        }
        return .{ .kind = if (v.kind == .undef) .undef else .defined };
    }
    var acc: AbsVal = if (findField(v, null)) |wv|
        wv
    else
        .{ .kind = if (v.kind == .undef) .undef else .defined };
    if (v.kind == .undef) acc.kind = .undef;
    for (v.fields) |f| {
        if (f.index == null) continue;
        acc = try joinVal(arena, acc, f.val);
    }
    if (v.kind == .undef) acc.kind = .undef;
    return acc;
}

fn projectPath(arena: Allocator, v: AbsVal, path: []const ?u32) Allocator.Error!AbsVal {
    var cur = v;
    for (path) |step| {
        cur = try projectVal(arena, cur, step);
    }
    return cur;
}

fn recomputeKindFromFields(base_kind: ValKind, fields: []const FieldVal) ValKind {
    if (base_kind == .undef) return .undef;
    for (fields) |f| {
        if (f.val.kind != .defined) return .partial_undef;
    }
    return .defined;
}

fn putField(arena: Allocator, v: AbsVal, idx: ?u32, child: AbsVal) Allocator.Error!AbsVal {
    const wild_opt: ?AbsVal = if (idx == null)
        (if ((v.kind == .undef and isTrivialUndef(child)) or (v.kind != .undef and isTrivialDefined(child))) null else child)
    else
        findField(v, null);

    var out_fields: std.ArrayList(FieldVal) = .empty;
    var inserted = false;
    for (v.fields) |f| {
        if (!inserted and fieldIndexLessThan(idx, f.index)) {
            inserted = true;
            if (idx == null) {
                if (wild_opt) |w| try out_fields.append(arena, .{ .index = null, .val = w });
            } else if (!matchesImplicit(child, v.kind, wild_opt)) {
                try out_fields.append(arena, .{ .index = idx, .val = child });
            }
        }
        if (f.index == idx) {
            inserted = true;
            if (idx == null) {
                if (wild_opt) |w| try out_fields.append(arena, .{ .index = null, .val = w });
            } else if (!matchesImplicit(child, v.kind, wild_opt)) {
                try out_fields.append(arena, .{ .index = idx, .val = child });
            }
        } else {
            try out_fields.append(arena, f);
        }
    }
    if (!inserted) {
        if (idx == null) {
            if (wild_opt) |w| try out_fields.append(arena, .{ .index = null, .val = w });
        } else if (!matchesImplicit(child, v.kind, wild_opt)) {
            try out_fields.append(arena, .{ .index = idx, .val = child });
        }
    }

    var out = v;
    out.kind = recomputeKindFromFields(v.kind, out_fields.items);
    out.fields = out_fields.items;
    return out;
}

fn writeValAtPath(
    arena: Allocator,
    root: AbsVal,
    path: []const ?u32,
    new_val: AbsVal,
    exact: bool,
) Allocator.Error!AbsVal {
    if (path.len == 0) {
        if (exact) return new_val;
        return joinVal(arena, root, new_val);
    }
    const step = path[0];
    const rest = path[1..];
    if (step == null) {
        const wild_base = implicitDefault(root);
        const wild_u = try writeValAtPath(arena, wild_base, rest, new_val, false);
        const wild_drop = if (root.kind == .undef) isTrivialUndef(wild_u) else isTrivialDefined(wild_u);
        const wild_u_opt: ?AbsVal = if (wild_drop) null else wild_u;

        var raw_fields: std.ArrayList(FieldVal) = .empty;
        if (wild_u_opt) |w| try raw_fields.append(arena, .{ .index = null, .val = w });
        for (root.fields) |f| {
            if (f.index == null) continue;
            const u = try writeValAtPath(arena, f.val, rest, new_val, false);
            if (!matchesImplicit(u, root.kind, wild_u_opt)) {
                try raw_fields.append(arena, .{ .index = f.index, .val = u });
            }
        }
        var cur = root;
        cur.kind = recomputeKindFromFields(root.kind, raw_fields.items);
        cur.fields = raw_fields.items;
        return cur;
    }
    const idx = step.?;
    const existing = findField(root, idx) orelse implicitDefault(root);
    const updated = try writeValAtPath(arena, existing, rest, new_val, exact);
    return putField(arena, root, idx, updated);
}

fn clearMalInSubtree(arena: Allocator, v: AbsVal) Allocator.Error!AbsVal {
    var out = v;
    out.mal_bytes_undef = false;
    if (v.fields.len == 0) return out;

    const wild_opt: ?AbsVal = if (findField(v, null)) |wv| blk: {
        const cw = try clearMalInSubtree(arena, wv);
        break :blk if (matchesImplicit(cw, out.kind, null)) null else cw;
    } else null;

    var next_fields: std.ArrayList(FieldVal) = .empty;
    if (wild_opt) |w| {
        try next_fields.append(arena, .{ .index = null, .val = w });
    }
    for (v.fields) |f| {
        if (f.index == null) continue;
        const cf = try clearMalInSubtree(arena, f.val);
        if (!matchesImplicit(cf, out.kind, wild_opt)) {
            try next_fields.append(arena, .{ .index = f.index, .val = cf });
        }
    }
    out.fields = next_fields.items;
    return out;
}

fn clearMalUnderPath(arena: Allocator, root: AbsVal, path: []const ?u32) Allocator.Error!AbsVal {
    if (path.len == 0) return clearMalInSubtree(arena, root);
    const step = path[0] orelse return root;
    const existing = findField(root, step) orelse implicitDefault(root);
    const updated = try clearMalUnderPath(arena, existing, path[1..]);
    return putField(arena, root, step, updated);
}

fn setMalAtPath(arena: Allocator, root: AbsVal, path: []const ?u32, exact: bool) Allocator.Error!AbsVal {
    if (path.len == 0) {
        var out = root;
        out.mal_bytes_undef = true;
        return out;
    }
    const step = path[0];
    const rest = path[1..];
    if (step == null) {
        const wild_base = implicitDefault(root);
        const wild_u = try setMalAtPath(arena, wild_base, rest, false);
        var next_fields: std.ArrayList(FieldVal) = .empty;
        try next_fields.append(arena, .{ .index = null, .val = wild_u });
        for (root.fields) |f| {
            if (f.index == null) continue;
            const u = try setMalAtPath(arena, f.val, rest, false);
            if (!valEql(u, wild_u)) {
                try next_fields.append(arena, .{ .index = f.index, .val = u });
            }
        }
        var cur = root;
        cur.fields = next_fields.items;
        return cur;
    }
    const idx = step.?;
    const existing = findField(root, idx) orelse implicitDefault(root);
    const updated = try setMalAtPath(arena, existing, rest, exact);
    return putField(arena, root, idx, updated);
}

fn depthsContains(depths: []const u32, d: u32) bool {
    for (depths) |x| {
        if (x == d) return true;
    }
    return false;
}

fn hasMalBytesAtDepths(v: AbsVal, path: []const ?u32, depths: []const u32, cur_depth: u32) bool {
    if (v.mal_bytes_undef and depthsContains(depths, cur_depth)) return true;
    if (path.len == 0) return false;
    if (path[0]) |idx| {
        if (findField(v, idx)) |fv| return hasMalBytesAtDepths(fv, path[1..], depths, cur_depth + 1);
        if (findField(v, null)) |wv| return hasMalBytesAtDepths(wv, path[1..], depths, cur_depth + 1);
        return false;
    }
    for (v.fields) |f| {
        if (hasMalBytesAtDepths(f.val, path[1..], depths, cur_depth + 1)) return true;
    }
    return false;
}

fn hasAnyMalBytes(v: AbsVal) bool {
    if (v.mal_bytes_undef) return true;
    for (v.fields) |f| {
        if (hasAnyMalBytes(f.val)) return true;
    }
    return false;
}

fn hasUndefAtPath(v: AbsVal, path: []const ?u32) bool {
    if (v.kind == .undef and v.fields.len == 0) return true;
    if (path.len == 0) return v.kind != .defined;
    if (path[0]) |idx| {
        if (findField(v, idx)) |fv| return hasUndefAtPath(fv, path[1..]);
        if (findField(v, null)) |wv| {
            if (v.kind == .undef) return true;
            return hasUndefAtPath(wv, path[1..]);
        }
        return v.kind == .undef;
    }
    if (v.kind == .undef) return true;
    for (v.fields) |f| {
        if (hasUndefAtPath(f.val, path[1..])) return true;
    }
    return false;
}

const UninitChecker = struct {
    arena: Allocator,
    zcu: *Zcu,
    air: *const Air,
    anal_unit: InternPool.AnalUnit,
    cur_nav: InternPool.Nav.Index,
    cur_dbg: ?struct { line: u32, column: u32 } = null,
    cur_is_zest: bool,
    alloc_indices: std.AutoHashMapUnmanaged(Air.Inst.Index, u32) = .empty,
    inst_vals: std.AutoHashMapUnmanaged(Air.Inst.Index, AbsVal) = .empty,
    block_joins: std.AutoHashMapUnmanaged(Air.Inst.Index, ?StateVec) = .empty,
    block_result_vals: std.AutoHashMapUnmanaged(Air.Inst.Index, AbsVal) = .empty,
    loop_repeats: std.AutoHashMapUnmanaged(Air.Inst.Index, ?StateVec) = .empty,

    fn prePopulateAllocs(self: *UninitChecker) Allocator.Error!StateVec {
        const tags = self.air.instructions.items(.tag);
        const ip = &self.zcu.intern_pool;
        var state: StateVec = .empty;
        for (tags, 0..) |tag, raw_idx| {
            switch (tag) {
                .alloc, .ret_ptr => {
                    const inst: Air.Inst.Index = @enumFromInt(raw_idx);
                    const slot_idx: u32 = @intCast(state.items.len);
                    try self.alloc_indices.put(self.arena, inst, slot_idx);
                    try state.append(self.arena, .{
                        .state = .init,
                        .is_zest = (tag == .ret_ptr) and self.cur_is_zest,
                        .var_name = null,
                        .undef_loc = null,
                    });
                },
                .arg => if (self.cur_is_zest) {
                    const inst: Air.Inst.Index = @enumFromInt(raw_idx);
                    const arg_ty = self.air.typeOfIndex(inst, ip);
                    if (typeMayContainUntrustedZestContainer(self.zcu, arg_ty, 0)) {
                        try self.inst_vals.put(self.arena, inst, .{ .is_untrusted_container = true });
                    }
                },
                else => {},
            }
        }
        return state;
    }

    fn currentLoc(self: *const UninitChecker) DbgLoc {
        return if (self.cur_dbg) |d| .{
            .nav = self.cur_nav,
            .line = d.line,
            .column = d.column,
            .has_dbg = true,
        } else .{
            .nav = self.cur_nav,
            .line = 0,
            .column = 0,
            .has_dbg = false,
        };
    }

    fn resolveLoc(self: *const UninitChecker, loc: DbgLoc) Zcu.LazySrcLoc {
        return @import("ZestCheck.zig").resolveLoc(self.zcu, loc);
    }

    fn cloneState(self: *UninitChecker, src: *const StateVec) Allocator.Error!StateVec {
        var copy: StateVec = .empty;
        try copy.appendSlice(self.arena, src.items);
        return copy;
    }

    fn joinRlsEntries(arena: Allocator, a: []const RlsEntry, b: []const RlsEntry) Allocator.Error![]const RlsEntry {
        if (a.len == 0) return b;
        if (b.len == 0) return a;
        var out: std.ArrayList(RlsEntry) = .empty;
        for (a) |ae| {
            var merged = ae;
            for (b) |be| {
                if (pathEql(ae.path, be.path)) {
                    merged.finalized = ae.finalized or be.finalized;
                    merged.field_mask = ae.field_mask | be.field_mask;
                    merged.nonzero_len = ae.nonzero_len or be.nonzero_len;
                    merged.uninit_buf = ae.uninit_buf or be.uninit_buf;
                    break;
                }
            }
            try out.append(arena, merged);
        }
        for (b) |be| {
            var found = false;
            for (a) |ae| {
                if (pathEql(ae.path, be.path)) {
                    found = true;
                    break;
                }
            }
            if (!found) try out.append(arena, be);
        }
        return out.items;
    }

    fn rlsEntriesEql(a: []const RlsEntry, b: []const RlsEntry) bool {
        if (a.len != b.len) return false;
        for (a) |ae| {
            var found = false;
            for (b) |be| {
                if (ae.eql(be)) {
                    found = true;
                    break;
                }
            }
            if (!found) return false;
        }
        return true;
    }

    fn pathsOverlap(a: []const ?u32, b: []const ?u32) bool {
        const min_len = @min(a.len, b.len);
        for (0..min_len) |i| {
            if (a[i] != null and b[i] != null and a[i].? != b[i].?) return false;
        }
        return true;
    }

    fn pathIsPrefix(prefix: []const ?u32, full: []const ?u32) bool {
        if (prefix.len > full.len) return false;
        for (prefix, full[0..prefix.len]) |p, f| {
            if (p != null and (f == null or p.? != f.?)) return false;
        }
        return true;
    }

    fn finalizeRlsMatchingPath(arena: Allocator, slot: *AllocSlot, path: []const ?u32) Allocator.Error!void {
        for (slot.rls_entries) |e| {
            if (e.finalized and pathIsPrefix(e.path, path)) return;
        }
        if (path.len == 0) {
            const single = try arena.alloc(RlsEntry, 1);
            single[0] = .{ .path = &.{}, .finalized = true };
            slot.rls_entries = single;
            return;
        }
        var out: std.ArrayList(RlsEntry) = .empty;
        var exact_present = false;
        for (slot.rls_entries) |e| {
            if (pathIsPrefix(path, e.path) and !pathEql(path, e.path)) continue;
            var copy = e;
            if (pathsOverlap(e.path, path)) copy.finalized = true;
            if (pathEql(e.path, path)) exact_present = true;
            try out.append(arena, copy);
        }
        if (!exact_present) {
            try out.append(arena, .{
                .path = try arena.dupe(?u32, path),
                .finalized = true,
            });
        }
        slot.rls_entries = out.items;
    }

    fn joinSlot(arena: Allocator, a: AllocSlot, b: AllocSlot) Allocator.Error!AllocSlot {
        const state: InitState = if (a.state == b.state)
            a.state
        else if (a.state == .maybe_init or b.state == .maybe_init)
            .maybe_init
        else if (a.state == .init or b.state == .init)
            .maybe_init
        else
            .partial;
        return .{
            .state = state,
            .is_zest = a.is_zest or b.is_zest,
            .var_name = a.var_name orelse b.var_name,
            .undef_loc = a.undef_loc orelse b.undef_loc,
            .val = try joinVal(arena, a.val, b.val),
            .rls_entries = try joinRlsEntries(arena, a.rls_entries, b.rls_entries),
        };
    }

    fn joinInto(arena: Allocator, dst: *StateVec, src: *const StateVec) Allocator.Error!bool {
        var changed = false;
        const n = @min(dst.items.len, src.items.len);
        for (dst.items[0..n], src.items[0..n]) |*d, s| {
            const joined = try joinSlot(arena, d.*, s);
            if (joined.state != d.state or
                !rlsEntriesEql(joined.rls_entries, d.rls_entries) or
                !valEql(joined.val, d.val))
            {
                changed = true;
            }
            d.* = joined;
        }
        return changed;
    }

    fn mergeBlockJoin(self: *UninitChecker, block_inst: Air.Inst.Index, state: *const StateVec, result_ref: Air.Inst.Ref) Allocator.Error!void {
        const slot = self.block_joins.getPtr(block_inst) orelse return;
        const res_val = try self.getVal(result_ref);
        if (slot.*) |*existing| {
            if (self.block_result_vals.getPtr(block_inst)) |res_ptr| {
                res_ptr.* = try joinVal(self.arena, res_ptr.*, res_val);
            }
            _ = try joinInto(self.arena, existing, state);
        } else {
            slot.* = try self.cloneState(state);
            try self.block_result_vals.put(self.arena, block_inst, res_val);
        }
    }

    fn mergeLoopRepeat(self: *UninitChecker, loop_inst: Air.Inst.Index, state: *const StateVec) Allocator.Error!void {
        const slot = self.loop_repeats.getPtr(loop_inst) orelse return;
        if (slot.*) |*existing| {
            _ = try joinInto(self.arena, existing, state);
        } else {
            slot.* = try self.cloneState(state);
        }
    }

    fn isPoisonOrNone(ty: Type) bool {
        const raw = ty.toIntern();
        return raw == .none or raw == .generic_poison_type or raw == .undef;
    }

    fn fqnMatchesPrefix(fqn: []const u8, prefix: []const u8) bool {
        return std.mem.startsWith(u8, fqn, prefix) or
            (fqn.len > prefix.len and blk: {
                if (std.mem.indexOf(u8, fqn, prefix)) |idx| {
                    break :blk idx > 0 and fqn[idx - 1] == '.';
                }
                break :blk false;
            });
    }

    fn isNonZestOpaqueCtxField(zcu: *Zcu, agg_ty: Type, field_idx: usize) bool {
        if (isPoisonOrNone(agg_ty)) return false;
        if (agg_ty.zigTypeTag(zcu) != .@"struct" or agg_ty.isTuple(zcu)) return false;
        const ip = &zcu.intern_pool;
        if (ip.indexToKey(agg_ty.toIntern()) != .struct_type) return false;
        const st = ip.loadStructType(agg_ty.toIntern());
        if (!st.want_layout) return false;
        const ns = agg_ty.getNamespace(zcu).unwrap() orelse return false;
        if (zcu.namespacePtr(ns).fileScope(zcu).isZest()) return false;
        const fts = st.field_types.get(ip);
        if (field_idx >= fts.len or fts[field_idx] == .none) return false;
        const fty: Type = .fromInterned(fts[field_idx]);
        if (isPoisonOrNone(fty)) return false;
        return fty.zigTypeTag(zcu) == .pointer and fty.childType(zcu).toIntern() == .anyopaque_type;
    }

    fn resolveOrigCalleeNav(zcu: *const Zcu, callee: Air.Inst.Ref) ?InternPool.Nav.Index {
        const ip = &zcu.intern_pool;
        const ip_idx = callee.toInterned() orelse return null;
        const nav = Value.fromInterned(ip_idx).pointerNav(zcu) orelse return null;
        const nav_obj = ip.getNav(nav);
        if (nav_obj.resolved) |r| {
            if (r.value != .none and ip.indexToKey(r.value) == .func) {
                const f = ip.indexToKey(r.value).func;
                if (f.generic_owner != .none) return ip.funcDeclInfo(f.generic_owner).owner_nav;
            }
        }
        return nav;
    }

    fn isStdModNav(zcu: *Zcu, nav: InternPool.Nav.Index) bool {
        return zcu.fileByIndex(zcu.navFileScopeIndex(nav)).mod == zcu.std_mod;
    }

    fn isStdZestStructType(zcu: *Zcu, ty: Type, prefix: []const u8) bool {
        if (isPoisonOrNone(ty)) return false;
        const ip = &zcu.intern_pool;
        if (ip.indexToKey(ty.toIntern()) != .struct_type) return false;
        const st = ip.loadStructType(ty.toIntern());
        if (!st.want_layout) return false;
        const ns = ty.getNamespace(zcu).unwrap() orelse return false;
        if (zcu.namespacePtr(ns).fileScope(zcu).mod != zcu.std_mod) return false;
        return fqnMatchesPrefix(st.fqn.toSlice(ip), prefix);
    }

    fn isOutSliceStructType(zcu: *Zcu, ty: Type) bool {
        return isStdZestStructType(zcu, ty, "zest.OutSlice(");
    }

    fn isBoundedArrayStructType(zcu: *Zcu, ty: Type) bool {
        return isStdZestStructType(zcu, ty, "zest.BoundedArray(");
    }

    fn typeMayContainUntrustedZestContainer(zcu: *Zcu, ty: Type, depth: u32) bool {
        if (depth >= 32) return false;
        if (isPoisonOrNone(ty)) return false;
        const raw = ty.toIntern();
        return switch (ty.zigTypeTag(zcu)) {
            .pointer => typeMayContainUntrustedZestContainer(zcu, ty.childType(zcu), depth + 1),
            .optional => typeMayContainUntrustedZestContainer(zcu, ty.optionalChild(zcu), depth + 1),
            .error_union => typeMayContainUntrustedZestContainer(zcu, ty.errorUnionPayload(zcu), depth + 1),
            .array => typeMayContainUntrustedZestContainer(zcu, ty.childType(zcu), depth + 1),
            .@"struct" => blk: {
                if (isBoundedArrayStructType(zcu, ty) or isOutSliceStructType(zcu, ty)) break :blk true;
                const ip = &zcu.intern_pool;
                if (ty.isTuple(zcu)) {
                    const tuple = ip.indexToKey(raw).tuple_type;
                    for (tuple.types.get(ip)) |fty_ip| {
                        if (typeMayContainUntrustedZestContainer(zcu, .fromInterned(fty_ip), depth + 1)) break :blk true;
                    }
                    break :blk false;
                }
                if (ip.indexToKey(raw) != .struct_type) break :blk false;
                const st = ip.loadStructType(raw);
                if (!st.want_layout) break :blk false;
                for (st.field_types.get(ip)) |fty_ip| {
                    if (fty_ip == .none) continue;
                    if (typeMayContainUntrustedZestContainer(zcu, .fromInterned(fty_ip), depth + 1)) break :blk true;
                }
                break :blk false;
            },
            .@"union" => blk: {
                const ip = &zcu.intern_pool;
                if (ip.indexToKey(raw) != .union_type) break :blk false;
                const un = ip.loadUnionType(raw);
                if (!un.want_layout) break :blk false;
                for (un.field_types.get(ip)) |fty_ip| {
                    if (fty_ip == .none) continue;
                    if (typeMayContainUntrustedZestContainer(zcu, .fromInterned(fty_ip), depth + 1)) break :blk true;
                }
                break :blk false;
            },
            else => false,
        };
    }

    fn buildUntrustedTypeVal(
        self: *UninitChecker,
        ty: Type,
        include_out_slice_buf: bool,
        depth: u32,
        ptr_depth: u8,
    ) Allocator.Error!AbsVal {
        if (depth >= 64 or isPoisonOrNone(ty)) return .{};
        const raw = ty.toIntern();
        const ip = &self.zcu.intern_pool;
        return switch (ty.zigTypeTag(self.zcu)) {
            .pointer => blk: {
                if (ptr_depth >= 4) break :blk .{};
                const child_ty = ty.childType(self.zcu);
                if (!typeMayContainUntrustedZestContainer(self.zcu, child_ty, 0)) break :blk .{};
                const pv = try self.buildUntrustedTypeVal(child_ty, include_out_slice_buf, depth + 1, ptr_depth + 1);
                break :blk .{
                    .is_untrusted_container = true,
                    .deref = if (isTrivialDefined(pv)) null else try allocVal(self.arena, pv),
                };
            },
            .optional => self.buildUntrustedTypeVal(ty.optionalChild(self.zcu), include_out_slice_buf, depth + 1, ptr_depth),
            .error_union => self.buildUntrustedTypeVal(ty.errorUnionPayload(self.zcu), include_out_slice_buf, depth + 1, ptr_depth),
            .array => {
                const ev = try self.buildUntrustedTypeVal(ty.childType(self.zcu), include_out_slice_buf, depth + 1, ptr_depth);
                if (isTrivialDefined(ev)) return .{};
                return .{ .fields = try self.arena.dupe(FieldVal, &.{.{ .index = null, .val = ev }}) };
            },
            .@"struct" => {
                if (isBoundedArrayStructType(self.zcu, ty)) {
                    return .{ .mal_bytes_undef = true };
                }
                if (include_out_slice_buf and isOutSliceStructType(self.zcu, ty)) {
                    if (structFieldIndexByName(self.zcu, ty, "buf")) |buf_idx| {
                        return .{ .fields = try self.arena.dupe(FieldVal, &.{.{
                            .index = @intCast(buf_idx),
                            .val = .{ .ptr_taint = .{ .always_uninit = true } },
                        }}) };
                    }
                    return .{};
                }
                var out_fields: std.ArrayList(FieldVal) = .empty;
                if (ty.isTuple(self.zcu)) {
                    const tuple = ip.indexToKey(raw).tuple_type;
                    for (tuple.types.get(ip), 0..) |fty_ip, i| {
                        const fv = try self.buildUntrustedTypeVal(.fromInterned(fty_ip), include_out_slice_buf, depth + 1, ptr_depth);
                        if (!isTrivialDefined(fv)) try out_fields.append(self.arena, .{ .index = @intCast(i), .val = fv });
                    }
                } else if (ip.indexToKey(raw) == .struct_type) {
                    const st = ip.loadStructType(raw);
                    if (st.want_layout) {
                        for (st.field_types.get(ip), 0..) |fty_ip, i| {
                            if (fty_ip == .none) continue;
                            const fv = try self.buildUntrustedTypeVal(.fromInterned(fty_ip), include_out_slice_buf, depth + 1, ptr_depth);
                            if (!isTrivialDefined(fv)) try out_fields.append(self.arena, .{ .index = @intCast(i), .val = fv });
                        }
                    }
                }
                return .{ .fields = out_fields.items };
            },
            .@"union" => {
                if (ip.indexToKey(raw) != .union_type) return .{};
                const un = ip.loadUnionType(raw);
                if (!un.want_layout) return .{};
                var out_fields: std.ArrayList(FieldVal) = .empty;
                for (un.field_types.get(ip), 0..) |fty_ip, i| {
                    if (fty_ip == .none) continue;
                    const fv = try self.buildUntrustedTypeVal(.fromInterned(fty_ip), include_out_slice_buf, depth + 1, ptr_depth);
                    if (!isTrivialDefined(fv)) try out_fields.append(self.arena, .{ .index = @intCast(i), .val = fv });
                }
                return .{ .fields = out_fields.items };
            },
            else => .{},
        };
    }

    fn structFieldIndexByName(zcu: *Zcu, struct_ty: Type, target_name: []const u8) ?usize {
        if (struct_ty.zigTypeTag(zcu) != .@"struct" or struct_ty.isTuple(zcu)) return null;
        const ip = &zcu.intern_pool;
        const n = struct_ty.structFieldCount(zcu);
        for (0..n) |i| {
            const name_nts = struct_ty.structFieldName(i, zcu).unwrap() orelse continue;
            if (std.mem.eql(u8, name_nts.toSlice(ip), target_name)) return i;
        }
        return null;
    }

    fn isStdMemDoNotOptimizeAway(zcu: *Zcu, callee: Air.Inst.Ref) bool {
        const nav = resolveOrigCalleeNav(zcu, callee) orelse return false;
        if (!isStdModNav(zcu, nav)) return false;
        const ip = &zcu.intern_pool;
        return std.mem.eql(u8, ip.getNav(nav).name.toSlice(ip), "doNotOptimizeAway");
    }

    fn navFqnHasStructPrefixAndSuffix(zcu: *const Zcu, nav: InternPool.Nav.Index, prefix: []const u8, suffix: []const u8) bool {
        const ip = &zcu.intern_pool;
        const fqn = ip.getNav(nav).fqn.toSlice(ip);
        return fqnMatchesPrefix(fqn, prefix) and std.mem.endsWith(u8, fqn, suffix);
    }

    fn isOutSliceInitCall(zcu: *Zcu, callee: Air.Inst.Ref, args: []const Air.Inst.Ref, ret_ty: Type) bool {
        if (args.len < 1) return false;
        const nav = resolveOrigCalleeNav(zcu, callee) orelse return false;
        if (!isStdModNav(zcu, nav)) return false;
        return navFqnHasStructPrefixAndSuffix(zcu, nav, "zest.OutSlice(", ").init") and
            isOutSliceStructType(zcu, ret_ty);
    }

    fn isBoundedArrayShrinkCall(zcu: *Zcu, callee: Air.Inst.Ref) bool {
        const nav = resolveOrigCalleeNav(zcu, callee) orelse return false;
        if (!isStdModNav(zcu, nav)) return false;
        return navFqnHasStructPrefixAndSuffix(zcu, nav, "zest.BoundedArray(", ").pop") or
            navFqnHasStructPrefixAndSuffix(zcu, nav, "zest.BoundedArray(", ").orderedRemove") or
            navFqnHasStructPrefixAndSuffix(zcu, nav, "zest.BoundedArray(", ").swapRemove") or
            navFqnHasStructPrefixAndSuffix(zcu, nav, "zest.BoundedArray(", ").clear");
    }

    const MalCallKind = enum { other, alloc_init, deinit_empty };

    fn classifyMultiArrayListCall(zcu: *Zcu, callee: Air.Inst.Ref) MalCallKind {
        const nav = resolveOrigCalleeNav(zcu, callee) orelse return .other;
        if (!isStdModNav(zcu, nav)) return .other;
        const p = "multi_array_list.MultiArrayList(";
        if (navFqnHasStructPrefixAndSuffix(zcu, nav, p, ").deinit") or
            navFqnHasStructPrefixAndSuffix(zcu, nav, p, ").clearAndFree") or
            navFqnHasStructPrefixAndSuffix(zcu, nav, p, ").toOwnedSlice"))
        {
            return .deinit_empty;
        }
        if (navFqnHasStructPrefixAndSuffix(zcu, nav, p, ").append") or
            navFqnHasStructPrefixAndSuffix(zcu, nav, p, ").appendAssumeCapacity") or
            navFqnHasStructPrefixAndSuffix(zcu, nav, p, ").appendBounded") or
            navFqnHasStructPrefixAndSuffix(zcu, nav, p, ").addOne") or
            navFqnHasStructPrefixAndSuffix(zcu, nav, p, ").addOneAssumeCapacity") or
            navFqnHasStructPrefixAndSuffix(zcu, nav, p, ").addOneBounded") or
            navFqnHasStructPrefixAndSuffix(zcu, nav, p, ").insert") or
            navFqnHasStructPrefixAndSuffix(zcu, nav, p, ").insertAssumeCapacity") or
            navFqnHasStructPrefixAndSuffix(zcu, nav, p, ").insertBounded") or
            navFqnHasStructPrefixAndSuffix(zcu, nav, p, ").resize") or
            navFqnHasStructPrefixAndSuffix(zcu, nav, p, ").ensureTotalCapacity") or
            navFqnHasStructPrefixAndSuffix(zcu, nav, p, ").ensureUnusedCapacity") or
            navFqnHasStructPrefixAndSuffix(zcu, nav, p, ").setCapacity"))
        {
            return .alloc_init;
        }
        return .other;
    }

    fn isInvariantContainerField(zcu: *Zcu, agg_ty: Type, field_idx: usize) bool {
        if (agg_ty.zigTypeTag(zcu) != .@"struct" or agg_ty.isTuple(zcu)) return false;
        if (field_idx >= agg_ty.structFieldCount(zcu)) return false;
        const ip = &zcu.intern_pool;
        const fname = (agg_ty.structFieldName(field_idx, zcu).unwrap() orelse return false).toSlice(ip);
        if (isOutSliceStructType(zcu, agg_ty)) {
            return std.mem.eql(u8, fname, "buf") or std.mem.eql(u8, fname, "pos");
        }
        if (isBoundedArrayStructType(zcu, agg_ty)) {
            return std.mem.eql(u8, fname, "len");
        }
        return false;
    }

    fn isMultiArrayListStructType(zcu: *Zcu, ty: Type) bool {
        return isStdZestStructType(zcu, ty, "multi_array_list.MultiArrayList(");
    }

    fn isMultiArrayListEmptyFieldHeader(zcu: *Zcu, agg_ty: Type, field_idx: usize, elem_len: usize) bool {
        const is_mal = isMultiArrayListStructType(zcu, agg_ty);
        const is_ba = !is_mal and isBoundedArrayStructType(zcu, agg_ty);
        if (!is_mal and !is_ba) return false;
        const ip = &zcu.intern_pool;
        const n = agg_ty.structFieldCount(zcu);
        if (field_idx >= n or elem_len < n) return false;
        const fname = (agg_ty.structFieldName(field_idx, zcu).unwrap() orelse return false).toSlice(ip);
        if (is_ba) return std.mem.eql(u8, fname, "buffer");
        const fqn = ip.loadStructType(agg_ty.toIntern()).fqn.toSlice(ip);
        const expected = if (std.mem.endsWith(u8, fqn, ").Slice")) "ptrs" else "bytes";
        return std.mem.eql(u8, fname, expected);
    }

    fn isIpZeroInt(zcu: *const Zcu, idx: InternPool.Index) bool {
        const ip = &zcu.intern_pool;
        if (ip.isUndef(idx) or ip.indexToKey(idx) != .int) return false;
        return Value.fromInterned(idx).getUnsignedInt(zcu) == 0;
    }

    fn isMultiArrayListEmptyElem(zcu: *Zcu, agg_ty: Type, field_idx: usize, comptime ElemT: type, elems: []const ElemT) bool {
        if (!isMultiArrayListEmptyFieldHeader(zcu, agg_ty, field_idx, elems.len)) return false;
        const is_ba = isBoundedArrayStructType(zcu, agg_ty);
        const ip = &zcu.intern_pool;
        const n = agg_ty.structFieldCount(zcu);
        var len_zero = false;
        var cap_zero = false;
        for (0..n) |i| {
            const name_nts = agg_ty.structFieldName(i, zcu).unwrap() orelse continue;
            const name = name_nts.toSlice(ip);
            const ip_idx: InternPool.Index = if (ElemT == InternPool.Index)
                elems[i]
            else
                (elems[i].toInterned() orelse continue);
            if (std.mem.eql(u8, name, "len")) len_zero = isIpZeroInt(zcu, ip_idx);
            if (std.mem.eql(u8, name, "capacity")) cap_zero = isIpZeroInt(zcu, ip_idx);
        }
        return if (is_ba) len_zero else (len_zero and cap_zero);
    }

    fn isNonEmptyUninitBoundedArray(zcu: *Zcu, val_idx: InternPool.Index) bool {
        const ip = &zcu.intern_pool;
        if (ip.isUndef(val_idx)) return false;
        const agg = switch (ip.indexToKey(val_idx)) {
            .aggregate => |a| a,
            else => return false,
        };
        const elems = switch (agg.storage) {
            .elems => |e| e,
            else => return false,
        };
        const agg_ty: Type = .fromInterned(agg.ty);
        if (!isBoundedArrayStructType(zcu, agg_ty)) return false;
        const n = agg_ty.structFieldCount(zcu);
        if (elems.len < n) return false;
        var len_zero = false;
        var buf_undef = false;
        for (0..n) |i| {
            const name_nts = agg_ty.structFieldName(i, zcu).unwrap() orelse continue;
            const name = name_nts.toSlice(ip);
            if (std.mem.eql(u8, name, "len")) len_zero = isIpZeroInt(zcu, elems[i]);
            if (std.mem.eql(u8, name, "buffer")) {
                if (ip.isUndef(elems[i])) {
                    buf_undef = true;
                } else if (ip.indexToKey(elems[i]) == .aggregate) {
                    const buf_agg = ip.indexToKey(elems[i]).aggregate;
                    switch (buf_agg.storage) {
                        .bytes => {},
                        .repeated_elem => |re| buf_undef = ip.isUndef(re),
                        .elems => |bes| for (bes) |be| {
                            if (ip.isUndef(be)) {
                                buf_undef = true;
                                break;
                            }
                        },
                    }
                }
            }
        }
        return !len_zero and buf_undef;
    }

    fn makePtrToTarget(
        self: *UninitChecker,
        target: AbsVal,
        target_ty: ?Type,
        always_uninit_override: bool,
    ) Allocator.Error!AbsVal {
        const is_nonempty_ba = if (target_ty) |tty|
            (!isPoisonOrNone(tty) and isBoundedArrayStructType(self.zcu, tty) and
                target.kind != .defined and !target.mal_bytes_undef)
        else
            false;
        const always_uninit = always_uninit_override or target.kind == .undef or is_nonempty_ba;
        const deref_ptr: ?*const AbsVal = if (isTrivialDefined(target)) null else try allocVal(self.arena, target);
        return .{
            .kind = .defined,
            .ptr_taint = .{ .always_uninit = always_uninit },
            .deref = deref_ptr,
        };
    }

    fn fromIpVal(self: *UninitChecker, idx: InternPool.Index, depth: u32, ptr_depth: u8) Allocator.Error!AbsVal {
        if (depth >= 64) return .{};
        const ip = &self.zcu.intern_pool;
        if (ip.isUndef(idx)) return .{ .kind = .undef };
        return switch (ip.indexToKey(idx)) {
            .aggregate => |agg| switch (agg.storage) {
                .bytes => .{},
                .repeated_elem => |elem| blk: {
                    const ev = try self.fromIpVal(elem, depth + 1, ptr_depth);
                    if (isTrivialDefined(ev)) break :blk .{};
                    if (isTrivialUndef(ev)) break :blk .{ .kind = .undef };
                    const agg_ty: Type = .fromInterned(agg.ty);
                    if (agg_ty.arrayLen(self.zcu) == 0) break :blk .{};
                    break :blk .{
                        .kind = ev.kind,
                        .fields = try self.arena.dupe(FieldVal, &.{.{ .index = null, .val = ev }}),
                    };
                },
                .elems => |elems| blk: {
                    const agg_ty: Type = .fromInterned(agg.ty);
                    const is_ba = isBoundedArrayStructType(self.zcu, agg_ty);
                    var any_undef = false;
                    var all_full_undef = elems.len > 0;
                    var mal_bytes_undef = false;
                    var out_fields: std.ArrayList(FieldVal) = .empty;
                    for (elems, 0..) |elem, i| {
                        const ev = try self.fromIpVal(elem, depth + 1, ptr_depth);
                        if (ev.kind != .defined) {
                            if (ev.kind == .undef and isNonZestOpaqueCtxField(self.zcu, agg_ty, i)) {
                                all_full_undef = false;
                                continue;
                            }
                            if ((ev.kind == .undef or is_ba) and
                                isMultiArrayListEmptyElem(self.zcu, agg_ty, i, InternPool.Index, elems))
                            {
                                mal_bytes_undef = true;
                                all_full_undef = false;
                                continue;
                            }
                            any_undef = true;
                        }
                        if (ev.kind != .undef) all_full_undef = false;
                        if (!isTrivialDefined(ev)) {
                            try out_fields.append(self.arena, .{ .index = @intCast(i), .val = ev });
                        }
                    }
                    if (all_full_undef and !mal_bytes_undef) {
                        var has_meta = false;
                        for (out_fields.items) |f| {
                            if (!isTrivialUndef(f.val)) {
                                has_meta = true;
                                break;
                            }
                        }
                        if (!has_meta) break :blk .{ .kind = .undef };
                    }
                    break :blk .{
                        .kind = if (all_full_undef) .undef else if (any_undef) .partial_undef else .defined,
                        .mal_bytes_undef = mal_bytes_undef,
                        .fields = out_fields.items,
                    };
                },
            },
            .un => |un| blk: {
                if (un.tag == .none) break :blk .{};
                const uv = try self.fromIpVal(un.val, depth + 1, ptr_depth);
                if (isTrivialDefined(uv)) break :blk .{};
                const union_ty: Type = .fromInterned(un.ty);
                const fidx = union_ty.unionTagFieldIndex(.fromInterned(un.tag), self.zcu) orelse break :blk .{};
                break :blk .{
                    .kind = if (uv.kind != .defined) .partial_undef else .defined,
                    .fields = try self.arena.dupe(FieldVal, &.{.{ .index = @intCast(fidx), .val = uv }}),
                };
            },
            .opt => |opt| if (opt.val != .none) self.fromIpVal(opt.val, depth + 1, ptr_depth) else .{},
            .error_union => |eu| switch (eu.val) {
                .payload => |p| self.fromIpVal(p, depth + 1, ptr_depth),
                .err_name => .{},
            },
            .ptr, .slice => if (ptr_depth < 4) self.fromIpPtr(idx, null, depth + 1, ptr_depth + 1) else .{},
            else => .{},
        };
    }

    fn sliceValRange(self: *UninitChecker, arr_val: AbsVal, elem_ty_opt: ?Type, start_idx: u64, vlen: u64) Allocator.Error!AbsVal {
        if (vlen == 0) return .{};
        const elem_is_ba = if (elem_ty_opt) |et| (!isPoisonOrNone(et) and isBoundedArrayStructType(self.zcu, et)) else false;
        var always_uninit = arr_val.kind == .undef;
        var any_partial = false;
        var out_fields: std.ArrayList(FieldVal) = .empty;
        for (arr_val.fields) |f| {
            if (f.index == null) {
                if (f.val.kind == .undef or (elem_is_ba and f.val.kind != .defined and !f.val.mal_bytes_undef)) always_uninit = true;
                if (f.val.kind != .defined) any_partial = true;
                try out_fields.append(self.arena, f);
            } else if (f.index.? >= start_idx and f.index.? < start_idx +| vlen) {
                if (f.val.kind == .undef or (elem_is_ba and f.val.kind != .defined and !f.val.mal_bytes_undef)) always_uninit = true;
                if (f.val.kind != .defined) any_partial = true;
                try out_fields.append(self.arena, .{
                    .index = @intCast(f.index.? - start_idx),
                    .val = f.val,
                });
            }
        }
        const target: AbsVal = .{
            .kind = if (arr_val.kind == .undef) .undef else if (any_partial) .partial_undef else .defined,
            .fields = out_fields.items,
        };
        return .{
            .kind = .defined,
            .ptr_taint = .{ .always_uninit = always_uninit },
            .deref = if (isTrivialDefined(target)) null else try allocVal(self.arena, target),
        };
    }

    fn stepValAtByteOffset(
        self: *UninitChecker,
        base_val: AbsVal,
        start_ty: Type,
        ptr_ty: Type,
        byte_offset: u64,
        slice_len: ?u64,
        root_val_idx: ?InternPool.Index,
    ) Allocator.Error!AbsVal {
        const ip = &self.zcu.intern_pool;
        var cur_val = base_val;
        var cur_ty = start_ty;
        var rem_off = byte_offset;
        const is_slice_view = slice_len != null;
        const ptr_is_one = ptr_ty.zigTypeTag(self.zcu) == .pointer and ptr_ty.ptrSize(self.zcu) == .one;
        const target_elem_ty: ?Type = if (slice_len != null and ptr_ty.zigTypeTag(self.zcu) == .pointer)
            ptr_ty.childType(self.zcu)
        else if (ptr_is_one and ptr_ty.childType(self.zcu).zigTypeTag(self.zcu) == .array)
            ptr_ty.childType(self.zcu).childType(self.zcu)
        else
            null;

        var steps: usize = 0;
        while (steps < 64) : (steps += 1) {
            if (!is_slice_view and ptr_is_one and rem_off == 0 and
                cur_ty.toIntern() == ptr_ty.childType(self.zcu).toIntern())
            {
                const extra_ba = steps == 0 and root_val_idx != null and isNonEmptyUninitBoundedArray(self.zcu, root_val_idx.?);
                return self.makePtrToTarget(cur_val, cur_ty, extra_ba);
            }
            if (isPoisonOrNone(cur_ty)) break;
            switch (cur_ty.zigTypeTag(self.zcu)) {
                .array => {
                    const elem_ty = cur_ty.childType(self.zcu);
                    const arr_len = cur_ty.arrayLen(self.zcu);
                    const at_slice_dim = if (target_elem_ty) |te| blk: {
                        if (elem_ty.toIntern() != te.toIntern()) break :blk false;
                        if (!is_slice_view and ptr_is_one and cur_ty.toIntern() == ptr_ty.childType(self.zcu).toIntern()) {
                            break :blk false;
                        }
                        break :blk true;
                    } else false;

                    const stride: u64 = if (rem_off > 0 and !elem_ty.comptimeOnly(self.zcu) and elem_ty.hasRuntimeBits(self.zcu))
                        elem_ty.abiSize(self.zcu)
                    else
                        0;

                    if (at_slice_dim) {
                        if (rem_off > 0 and stride == 0) break;
                        const start_idx: u64 = if (rem_off > 0) rem_off / stride else 0;
                        const in_elem_off: u64 = if (rem_off > 0) rem_off % stride else 0;
                        if (in_elem_off != 0) break;
                        const vlen: u64 = slice_len orelse ptr_ty.childType(self.zcu).arrayLen(self.zcu);
                        return self.sliceValRange(cur_val, elem_ty, start_idx, vlen);
                    }

                    if (rem_off > 0 and stride == 0) break;
                    const idx: u64 = if (rem_off > 0) rem_off / stride else 0;
                    if (idx >= arr_len) break;
                    if (rem_off > 0) rem_off = rem_off % stride;
                    cur_val = try projectVal(self.arena, cur_val, std.math.cast(u32, idx));
                    cur_ty = elem_ty;
                },
                .@"struct" => {
                    if (rem_off == 0) {
                        if (is_slice_view or (ptr_is_one and ptr_ty.childType(self.zcu).zigTypeTag(self.zcu) == .array)) {
                            const vlen: u64 = slice_len orelse ptr_ty.childType(self.zcu).arrayLen(self.zcu);
                            if (vlen == 0) return .{};
                            const elem_idx: ?u32 = if (vlen == 1) 0 else null;
                            const always_uninit = cur_val.kind == .undef or
                                (isBoundedArrayStructType(self.zcu, cur_ty) and cur_val.kind != .defined and !cur_val.mal_bytes_undef);
                            if (isTrivialDefined(cur_val)) return .{};
                            const target: AbsVal = .{
                                .kind = if (cur_val.kind != .defined) .partial_undef else .defined,
                                .fields = try self.arena.dupe(FieldVal, &.{.{ .index = elem_idx, .val = cur_val }}),
                            };
                            return .{
                                .kind = .defined,
                                .ptr_taint = .{ .always_uninit = always_uninit },
                                .deref = try allocVal(self.arena, target),
                            };
                        }
                        break;
                    }
                    if (cur_ty.containerLayout(self.zcu) == .@"packed") break;
                    if (!cur_ty.isTuple(self.zcu)) {
                        if (ip.indexToKey(cur_ty.toIntern()) != .struct_type) break;
                        if (!ip.loadStructType(cur_ty.toIntern()).want_layout) break;
                    }
                    const n = cur_ty.structFieldCount(self.zcu);
                    var advanced = false;
                    for (0..n) |fi| {
                        const fty = cur_ty.fieldType(fi, self.zcu);
                        if (fty.comptimeOnly(self.zcu) or !fty.hasRuntimeBits(self.zcu)) continue;
                        const foff = cur_ty.structFieldOffset(fi, self.zcu);
                        const fsz = fty.abiSize(self.zcu);
                        if (fsz > 0 and rem_off >= foff and rem_off < foff + fsz) {
                            rem_off -= foff;
                            cur_val = try projectVal(self.arena, cur_val, @intCast(fi));
                            cur_ty = fty;
                            advanced = true;
                            break;
                        }
                    }
                    if (!advanced) break;
                },
                else => {
                    if (rem_off == 0 and (is_slice_view or (ptr_is_one and ptr_ty.childType(self.zcu).zigTypeTag(self.zcu) == .array))) {
                        const vlen: u64 = slice_len orelse ptr_ty.childType(self.zcu).arrayLen(self.zcu);
                        if (vlen == 0) return .{};
                        const elem_idx: ?u32 = if (vlen == 1) 0 else null;
                        const always_uninit = cur_val.kind == .undef;
                        if (isTrivialDefined(cur_val)) return .{};
                        const target: AbsVal = .{
                            .kind = if (cur_val.kind != .defined) .partial_undef else .defined,
                            .fields = try self.arena.dupe(FieldVal, &.{.{ .index = elem_idx, .val = cur_val }}),
                        };
                        return .{
                            .kind = .defined,
                            .ptr_taint = .{ .always_uninit = always_uninit },
                            .deref = try allocVal(self.arena, target),
                        };
                    }
                    break;
                },
            }
        }

        if (byte_offset == 0) {
            const extra_ba = root_val_idx != null and isNonEmptyUninitBoundedArray(self.zcu, root_val_idx.?);
            return self.makePtrToTarget(base_val, start_ty, extra_ba);
        }
        return .{};
    }

    fn fromIpPtr(
        self: *UninitChecker,
        ptr_idx: InternPool.Index,
        slice_len: ?u64,
        depth: u32,
        ptr_depth: u8,
    ) Allocator.Error!AbsVal {
        if (depth >= 64) return .{};
        const ip = &self.zcu.intern_pool;
        if (ip.isUndef(ptr_idx)) return .{ .ptr_taint = .{ .always_uninit = true } };
        return switch (ip.indexToKey(ptr_idx)) {
            .slice => |sl| {
                const len_opt: ?u64 = if (sl.len != .none and !ip.isUndef(sl.len) and ip.indexToKey(sl.len) == .int)
                    Value.fromInterned(sl.len).getUnsignedInt(self.zcu)
                else
                    null;
                if (len_opt) |l| {
                    if (l == 0) return .{};
                }
                return self.fromIpPtr(sl.ptr, len_opt, depth + 1, ptr_depth);
            },
            .ptr => |ptr| {
                const ptr_ty: Type = .fromInterned(ptr.ty);
                return switch (ptr.base_addr) {
                    .uav => |uav| blk: {
                        const base_val = try self.fromIpVal(uav.val, depth + 1, ptr_depth);
                        const start_ty = Value.fromInterned(uav.val).typeOf(self.zcu);
                        break :blk self.stepValAtByteOffset(base_val, start_ty, ptr_ty, ptr.byte_offset, slice_len, uav.val);
                    },
                    .nav => |nav| blk: {
                        const nav_obj = ip.getNav(nav);
                        if (nav_obj.resolved) |r| {
                            if (r.@"const" and r.value != .none) {
                                const base_val = try self.fromIpVal(r.value, depth + 1, ptr_depth);
                                const start_ty = Value.fromInterned(r.value).typeOf(self.zcu);
                                break :blk self.stepValAtByteOffset(base_val, start_ty, ptr_ty, ptr.byte_offset, slice_len, r.value);
                            }
                        }
                        break :blk .{};
                    },
                    .comptime_field => |val| blk: {
                        const base_val = try self.fromIpVal(val, depth + 1, ptr_depth);
                        const start_ty = Value.fromInterned(val).typeOf(self.zcu);
                        break :blk self.stepValAtByteOffset(base_val, start_ty, ptr_ty, ptr.byte_offset, slice_len, val);
                    },
                    .eu_payload, .opt_payload => |base| blk: {
                        const base_val = try self.fromIpPtr(base, null, depth + 1, ptr_depth);
                        if (ptr.byte_offset != 0 or slice_len != null) {
                            const base_ty = Value.fromInterned(base).typeOf(self.zcu);
                            if (!isPoisonOrNone(base_ty) and base_ty.zigTypeTag(self.zcu) == .pointer) {
                                const child_ty = base_ty.childType(self.zcu);
                                const payload_ty = if (child_ty.zigTypeTag(self.zcu) == .optional)
                                    child_ty.optionalChild(self.zcu)
                                else if (child_ty.zigTypeTag(self.zcu) == .error_union)
                                    child_ty.errorUnionPayload(self.zcu)
                                else
                                    child_ty;
                                var stepped = try self.stepValAtByteOffset(targetVal(base_val), payload_ty, ptr_ty, ptr.byte_offset, slice_len, null);
                                if (base_val.ptr_taint.always_uninit) stepped.ptr_taint.always_uninit = true;
                                break :blk stepped;
                            }
                        }
                        if (slice_len == 0) break :blk .{};
                        break :blk base_val;
                    },
                    .field => |f| blk: {
                        const base_val = try self.fromIpPtr(f.base, null, depth + 1, ptr_depth);
                        const base_target = targetVal(base_val);
                        const base_ty = Value.fromInterned(f.base).typeOf(self.zcu);
                        var field_ty_opt: ?Type = null;
                        var is_header_field = false;
                        if (!isPoisonOrNone(base_ty) and base_ty.zigTypeTag(self.zcu) == .pointer) {
                            const agg_ty = base_ty.childType(self.zcu);
                            if (!isPoisonOrNone(agg_ty) and (agg_ty.zigTypeTag(self.zcu) == .@"struct" or agg_ty.zigTypeTag(self.zcu) == .@"union")) {
                                const fc = if (agg_ty.zigTypeTag(self.zcu) == .@"struct")
                                    agg_ty.structFieldCount(self.zcu)
                                else if (self.zcu.typeToUnion(agg_ty)) |un_obj|
                                    un_obj.field_types.len
                                else
                                    0;
                                if (f.index < fc) field_ty_opt = agg_ty.fieldType(@intCast(f.index), self.zcu);
                                if (agg_ty.zigTypeTag(self.zcu) == .@"struct" and !agg_ty.isTuple(self.zcu)) {
                                    is_header_field = isMultiArrayListEmptyFieldHeader(self.zcu, agg_ty, @intCast(f.index), agg_ty.structFieldCount(self.zcu));
                                }
                            }
                        }
                        if (is_header_field and base_target.mal_bytes_undef and ptr.byte_offset == 0 and slice_len == null) {
                            break :blk .{ .ptr_taint = .{ .mal_bytes = true, .always_uninit = true } };
                        }
                        const proj = try projectVal(self.arena, base_target, @intCast(f.index));
                        if (field_ty_opt) |fty| {
                            if (ptr.byte_offset != 0 or slice_len != null or (ptr_ty.zigTypeTag(self.zcu) == .pointer and ptr_ty.ptrSize(self.zcu) == .one and ptr_ty.childType(self.zcu).toIntern() != fty.toIntern())) {
                                var stepped = try self.stepValAtByteOffset(proj, fty, ptr_ty, ptr.byte_offset, slice_len, null);
                                if (base_val.ptr_taint.always_uninit) stepped.ptr_taint.always_uninit = true;
                                break :blk stepped;
                            }
                        }
                        break :blk self.makePtrToTarget(proj, field_ty_opt, base_val.ptr_taint.always_uninit);
                    },
                    .arr_elem => |e| blk: {
                        const base_val = try self.fromIpPtr(e.base, null, depth + 1, ptr_depth);
                        const base_target = targetVal(base_val);
                        const base_ty = Value.fromInterned(e.base).typeOf(self.zcu);
                        if (self.isPtrToNonArray(base_ty)) {
                            const is_single = slice_len == 1 or (ptr_ty.zigTypeTag(self.zcu) == .pointer and
                                ptr_ty.ptrSize(self.zcu) == .one and
                                ptr_ty.childType(self.zcu).zigTypeTag(self.zcu) == .array and
                                ptr_ty.childType(self.zcu).arrayLen(self.zcu) == 1);
                            if (slice_len == 0) break :blk .{};
                            const elem_idx: ?u32 = if (is_single) 0 else null;
                            if (isTrivialDefined(base_target) and !base_val.ptr_taint.always_uninit) break :blk .{};
                            const target: AbsVal = .{
                                .kind = if (base_target.kind != .defined) .partial_undef else .defined,
                                .fields = try self.arena.dupe(FieldVal, &.{.{ .index = elem_idx, .val = base_target }}),
                            };
                            break :blk .{
                                .kind = .defined,
                                .ptr_taint = .{ .always_uninit = base_val.ptr_taint.always_uninit or base_target.kind == .undef },
                                .deref = try allocVal(self.arena, target),
                            };
                        }
                        const arr_elem_ty: ?Type = if (!isPoisonOrNone(base_ty) and base_ty.zigTypeTag(self.zcu) == .pointer) blk2: {
                            const bt_child = base_ty.childType(self.zcu);
                            break :blk2 if (bt_child.zigTypeTag(self.zcu) == .array) bt_child.childType(self.zcu) else bt_child;
                        } else null;
                        const view_len: ?u64 = blk2: {
                            if (slice_len) |sl| break :blk2 sl;
                            if (ptr_ty.zigTypeTag(self.zcu) == .pointer and ptr_ty.ptrSize(self.zcu) == .one) {
                                const ptr_child = ptr_ty.childType(self.zcu);
                                if (ptr_child.zigTypeTag(self.zcu) == .array and arr_elem_ty != null) {
                                    if (ptr_child.toIntern() != arr_elem_ty.?.toIntern() and
                                        ptr_child.childType(self.zcu).toIntern() == arr_elem_ty.?.toIntern())
                                    {
                                        break :blk2 ptr_child.arrayLen(self.zcu);
                                    }
                                }
                            }
                            break :blk2 null;
                        };
                        if (view_len) |vlen| {
                            var slv = try self.sliceValRange(base_target, arr_elem_ty, e.index, vlen);
                            if (base_val.ptr_taint.always_uninit) slv.ptr_taint.always_uninit = true;
                            break :blk slv;
                        }
                        const proj = try projectVal(self.arena, base_target, std.math.cast(u32, e.index));
                        if (ptr.byte_offset != 0 and arr_elem_ty != null) {
                            var stepped = try self.stepValAtByteOffset(proj, arr_elem_ty.?, ptr_ty, ptr.byte_offset, slice_len, null);
                            if (base_val.ptr_taint.always_uninit) stepped.ptr_taint.always_uninit = true;
                            break :blk stepped;
                        }
                        break :blk self.makePtrToTarget(proj, arr_elem_ty, base_val.ptr_taint.always_uninit);
                    },
                    else => .{},
                };
            },
            else => .{},
        };
    }

    fn getVal(self: *UninitChecker, ref: Air.Inst.Ref) Allocator.Error!AbsVal {
        if (ref.toInterned()) |ip_idx| {
            return self.fromIpVal(ip_idx, 0, 0);
        }
        if (ref.toIndex()) |inst| {
            return self.inst_vals.get(inst) orelse .{};
        }
        return .{};
    }

    fn setInstVal(self: *UninitChecker, inst: Air.Inst.Index, val: AbsVal) Allocator.Error!void {
        if (isTrivialDefined(val)) {
            _ = self.inst_vals.remove(inst);
        } else {
            try self.inst_vals.put(self.arena, inst, val);
        }
    }

    fn isPtrToNonArray(self: *const UninitChecker, ty: Type) bool {
        if (ty.zigTypeTag(self.zcu) != .pointer) return false;
        if (ty.ptrSize(self.zcu) != .one) return false;
        return ty.childType(self.zcu).zigTypeTag(self.zcu) != .array;
    }

    fn checkValueDefined(self: *UninitChecker, ref: Air.Inst.Ref, report_errors: bool) Zcu.SemaError!void {
        if (!report_errors or !self.cur_is_zest) return;
        const val = try self.getVal(ref);
        if (val.kind == .defined) return;
        const read_src = self.resolveLoc(self.currentLoc());
        if (val.ptr_taint.mal_bytes or val.ptr_taint.always_uninit) {
            return reportError(
                self.zcu,
                self.anal_unit,
                read_src,
                null,
                "zest.uninit.read: read of uninitialized buffer on empty container",
                .{},
            );
        }
        return reportError(
            self.zcu,
            self.anal_unit,
            read_src,
            null,
            "zest.uninit.read: read of undefined value",
            .{},
        );
    }

    fn checkRead(self: *UninitChecker, state: *const StateVec, ptr_ref: Air.Inst.Ref, report_errors: bool) Zcu.SemaError!void {
        if (!report_errors) return;
        const ptr_val = try self.getVal(ptr_ref);
        if (self.cur_is_zest and ptr_val.ptr_taint.always_uninit) {
            return reportError(
                self.zcu,
                self.anal_unit,
                self.resolveLoc(self.currentLoc()),
                null,
                "zest.uninit.read: read of uninitialized buffer",
                .{},
            );
        }
        if (ptr_val.origins.isEmpty()) return;
        var buf: [MAX_ORIGINS]PtrOrigin = undefined;
        for (ptr_val.origins.slice(&buf)) |origin| {
            if (origin.alloc_idx >= state.items.len) continue;
            const slot = state.items[origin.alloc_idx];
            if (!slot.is_zest) continue;

            const eff_path = try origin.effectivePath(self.arena);
            if (ptr_val.ptr_taint.mal_bytes and origin.mal_depths.len > 0 and
                hasMalBytesAtDepths(slot.val, eff_path, origin.mal_depths, 0))
            {
                const read_src = self.resolveLoc(self.currentLoc());
                const note: ?Note = if (slot.undef_loc) |ul| .{
                    .src_loc = self.resolveLoc(ul),
                    .msg = "initialized with undefined buffer here",
                } else null;
                if (slot.var_name) |name| {
                    return reportError(
                        self.zcu,
                        self.anal_unit,
                        read_src,
                        note,
                        "zest.uninit.read: read of uninitialized field on empty '{s}'",
                        .{name},
                    );
                }
                return reportError(
                    self.zcu,
                    self.anal_unit,
                    read_src,
                    note,
                    "zest.uninit.read: read of uninitialized buffer on empty container",
                    .{},
                );
            }

            switch (slot.state) {
                .init => {},
                .uninit, .partial => {
                    if (slot.state == .partial and origin.is_partial and !hasUndefAtPath(slot.val, eff_path)) {
                        continue;
                    }
                    const read_src = self.resolveLoc(self.currentLoc());
                    const note: ?Note = if (slot.undef_loc) |ul| .{
                        .src_loc = self.resolveLoc(ul),
                        .msg = "initialized to 'undefined' here",
                    } else null;
                    if (slot.var_name) |name| {
                        return reportError(
                            self.zcu,
                            self.anal_unit,
                            read_src,
                            note,
                            "zest.uninit.read: read of uninitialized variable '{s}'",
                            .{name},
                        );
                    }
                    return reportError(
                        self.zcu,
                        self.anal_unit,
                        read_src,
                        note,
                        "zest.uninit.read: read of uninitialized memory",
                        .{},
                    );
                },
                .maybe_init => {
                    if (origin.is_partial and !hasUndefAtPath(slot.val, eff_path)) {
                        continue;
                    }
                    const read_src = self.resolveLoc(self.currentLoc());
                    const note: ?Note = if (slot.undef_loc) |ul| .{
                        .src_loc = self.resolveLoc(ul),
                        .msg = "declared with 'undefined' here; not initialized on all paths",
                    } else null;
                    if (slot.var_name) |name| {
                        return reportError(
                            self.zcu,
                            self.anal_unit,
                            read_src,
                            note,
                            "zest.uninit.conditional: read of conditionally initialized variable '{s}'",
                            .{name},
                        );
                    }
                    return reportError(
                        self.zcu,
                        self.anal_unit,
                        read_src,
                        note,
                        "zest.uninit.conditional: read of conditionally initialized memory",
                        .{},
                    );
                },
            }
        }
    }

    const MemcpySrc = struct {
        array_val: AbsVal,
        elem_val: AbsVal,
    };

    fn resolveMemcpySrc(self: *UninitChecker, state: *const StateVec, ref: Air.Inst.Ref) Allocator.Error!MemcpySrc {
        const ref_val = try self.getVal(ref);
        var array_val: AbsVal = .{};
        var elem_val: AbsVal = .{};

        if (ref_val.origins.isEmpty()) {
            array_val = targetVal(ref_val);
            array_val.origins = .{};
            array_val.ptr_taint = .{};
            array_val.deref = null;
            elem_val = try projectVal(self.arena, array_val, null);
            return .{ .array_val = array_val, .elem_val = elem_val };
        }

        var obuf: [MAX_ORIGINS]PtrOrigin = undefined;
        for (ref_val.origins.slice(&obuf)) |so| {
            if (so.alloc_idx >= state.items.len) continue;
            const slot = state.items[so.alloc_idx];
            if (so.is_elem_view) {
                const ev = try projectPath(self.arena, slot.val, so.path);
                elem_val = try joinVal(self.arena, elem_val, ev);
                const av: AbsVal = if (isTrivialDefined(ev)) .{} else .{
                    .kind = ev.kind,
                    .fields = try self.arena.dupe(FieldVal, &.{.{ .index = null, .val = ev }}),
                };
                array_val = try joinVal(self.arena, array_val, av);
            } else {
                const base = try projectPath(self.arena, slot.val, so.path);
                const av = if (so.has_untracked_offset) blk: {
                    const ev = try projectVal(self.arena, base, null);
                    break :blk if (isTrivialDefined(ev)) AbsVal{} else AbsVal{
                        .kind = ev.kind,
                        .fields = try self.arena.dupe(FieldVal, &.{.{ .index = null, .val = ev }}),
                    };
                } else base;
                array_val = try joinVal(self.arena, array_val, av);
                elem_val = try joinVal(self.arena, elem_val, try projectVal(self.arena, av, null));
            }
        }
        return .{ .array_val = array_val, .elem_val = elem_val };
    }

    const SavedBlockJoin = struct {
        inst: Air.Inst.Index,
        state: ?StateVec,
        res_val: AbsVal,
    };

    fn saveBlockJoins(self: *UninitChecker) Allocator.Error![]SavedBlockJoin {
        var list: std.ArrayList(SavedBlockJoin) = .empty;
        var it = self.block_joins.iterator();
        while (it.next()) |entry| {
            const inst = entry.key_ptr.*;
            try list.append(self.arena, .{
                .inst = inst,
                .state = if (entry.value_ptr.*) |*sv| try self.cloneState(sv) else null,
                .res_val = self.block_result_vals.get(inst) orelse .{},
            });
        }
        return list.items;
    }

    fn restoreBlockJoins(self: *UninitChecker, saved: []const SavedBlockJoin, clone_values: bool) Allocator.Error!void {
        for (saved) |sj| {
            const val: ?StateVec = if (sj.state) |*sv|
                (if (clone_values) try self.cloneState(sv) else sv.*)
            else
                null;
            self.block_joins.putAssumeCapacity(sj.inst, val);
            try self.block_result_vals.put(self.arena, sj.inst, sj.res_val);
        }
    }

    fn widenChanged(arena: Allocator, header: *StateVec, repeat: *const StateVec) Allocator.Error!void {
        const n = @min(header.items.len, repeat.items.len);
        for (header.items[0..n], repeat.items[0..n]) |*h, r| {
            if (h.state != r.state or !valEql(h.val, r.val)) {
                if (h.state != r.state) {
                    h.state = .maybe_init;
                    h.val.kind = .undef;
                    h.val.fields = &.{};
                } else {
                    h.val = try joinVal(arena, h.val, r.val);
                    if (h.val.kind != .defined) {
                        h.val.kind = .undef;
                        h.val.fields = &.{};
                    }
                }
                if (h.undef_loc == null) h.undef_loc = r.undef_loc;
            }
        }
    }

    fn analyzeLoop(
        self: *UninitChecker,
        loop_inst: Air.Inst.Index,
        body: []const Air.Inst.Index,
        entry_state: *const StateVec,
        report_errors: bool,
    ) Zcu.SemaError!void {
        var header_state = try self.cloneState(entry_state);
        const saved_joins = try self.saveBlockJoins();
        const saved_dbg = self.cur_dbg;

        var iter: usize = 0;
        const max_iters: usize = 32;
        while (iter < max_iters) : (iter += 1) {
            try self.restoreBlockJoins(saved_joins, true);
            self.cur_dbg = saved_dbg;
            try self.loop_repeats.put(self.arena, loop_inst, null);

            var iter_state = try self.cloneState(&header_state);
            _ = try self.analyzeBody(body, &iter_state, false);

            const repeat_opt = self.loop_repeats.fetchRemove(loop_inst).?.value;
            if (repeat_opt) |repeat_state| {
                if (!try joinInto(self.arena, &header_state, &repeat_state)) break;
                if (iter + 1 == max_iters) {
                    try widenChanged(self.arena, &header_state, &repeat_state);
                }
            } else {
                break;
            }
        }

        try self.restoreBlockJoins(saved_joins, false);
        self.cur_dbg = saved_dbg;
        try self.loop_repeats.put(self.arena, loop_inst, null);
        var final_state = try self.cloneState(&header_state);
        _ = try self.analyzeBody(body, &final_state, report_errors);
        _ = self.loop_repeats.fetchRemove(loop_inst);
    }

    fn initBlockResult(self: *UninitChecker, inst: Air.Inst.Index) Allocator.Error!void {
        try self.block_joins.put(self.arena, inst, null);
        try self.block_result_vals.put(self.arena, inst, .{});
    }

    fn applyBlockResult(self: *UninitChecker, inst: Air.Inst.Index, state: *StateVec) Allocator.Error!bool {
        const res_val = self.block_result_vals.fetchRemove(inst).?.value;
        const join_opt = self.block_joins.fetchRemove(inst).?.value;
        if (join_opt) |join_state| {
            state.* = join_state;
            try self.setInstVal(inst, res_val);
            return true;
        }
        return false;
    }

    fn derivePtrVal(
        self: *UninitChecker,
        base_val: AbsVal,
        force_partial: bool,
        set_untracked_offset: bool,
        preserve_deref: bool,
    ) Allocator.Error!AbsVal {
        var res = base_val;
        res.kind = .defined;
        res.fields = &.{};
        res.mal_bytes_undef = false;
        if (!preserve_deref) res.deref = null;
        if (!base_val.origins.isEmpty()) {
            var buf: [MAX_ORIGINS]PtrOrigin = undefined;
            const bases = base_val.origins.slice(&buf);
            var out: [MAX_ORIGINS]PtrOrigin = undefined;
            for (bases, 0..) |bo, i| {
                out[i] = .{
                    .alloc_idx = bo.alloc_idx,
                    .is_partial = bo.is_partial or force_partial,
                    .path = bo.path,
                    .has_untracked_offset = bo.has_untracked_offset or set_untracked_offset,
                    .is_elem_view = bo.is_elem_view,
                    .mal_depths = bo.mal_depths,
                };
            }
            res.origins = try OriginList.fromSlice(self.arena, out[0..bases.len]);
        }
        return res;
    }

    fn handleStructFieldPtr(
        self: *UninitChecker,
        inst: Air.Inst.Index,
        base_ref: Air.Inst.Ref,
        field_idx: usize,
    ) Allocator.Error!void {
        const base_val = try self.getVal(base_ref);
        var res: AbsVal = .{
            .ptr_taint = base_val.ptr_taint,
            .is_untrusted_container = base_val.is_untrusted_container,
        };
        const ip = &self.zcu.intern_pool;
        const base_ty = self.air.typeOf(base_ref, ip);

        var agg_ty_opt: ?Type = null;
        var is_header_field = false;
        if (!isPoisonOrNone(base_ty) and base_ty.zigTypeTag(self.zcu) == .pointer) {
            const agg_ty = base_ty.childType(self.zcu);
            agg_ty_opt = agg_ty;
            if (!isPoisonOrNone(agg_ty) and agg_ty.zigTypeTag(self.zcu) == .@"struct" and !agg_ty.isTuple(self.zcu)) {
                if (isInvariantContainerField(self.zcu, agg_ty, field_idx)) {
                    res.ptr_taint.invariant_field = true;
                }
                is_header_field = isMultiArrayListEmptyFieldHeader(self.zcu, agg_ty, field_idx, agg_ty.structFieldCount(self.zcu));
            }
        }

        if (!base_val.origins.isEmpty()) {
            var buf: [MAX_ORIGINS]PtrOrigin = undefined;
            const bases = base_val.origins.slice(&buf);
            var out: [MAX_ORIGINS]PtrOrigin = undefined;
            for (bases, 0..) |bo, i| {
                const bp = try bo.effectivePath(self.arena);
                out[i] = .{
                    .alloc_idx = bo.alloc_idx,
                    .is_partial = true,
                    .path = try appendPathElem(self.arena, bp, @intCast(field_idx)),
                    .mal_depths = if (is_header_field)
                        try appendDepth(self.arena, bo.mal_depths, @intCast(bp.len))
                    else
                        bo.mal_depths,
                };
            }
            res.origins = try OriginList.fromSlice(self.arena, out[0..bases.len]);
            if (is_header_field) res.ptr_taint.mal_bytes = true;
        }

        if (agg_ty_opt) |agg_ty| {
            const base_target = targetVal(base_val);
            if (is_header_field) {
                if (base_val.origins.isEmpty() and (base_target.mal_bytes_undef or base_val.is_untrusted_container)) {
                    res.ptr_taint.always_uninit = true;
                }
            } else {
                var proj = try projectVal(self.arena, base_target, @intCast(field_idx));
                var field_ty_opt: ?Type = null;
                if (!isPoisonOrNone(agg_ty)) {
                    const tag = agg_ty.zigTypeTag(self.zcu);
                    if (tag == .@"struct" or tag == .@"union") {
                        const fc = if (tag == .@"struct")
                            agg_ty.structFieldCount(self.zcu)
                        else if (self.zcu.typeToUnion(agg_ty)) |un_obj|
                            un_obj.field_types.len
                        else
                            0;
                        if (field_idx < fc) field_ty_opt = agg_ty.fieldType(field_idx, self.zcu);
                    }
                }
                if (base_val.is_untrusted_container) {
                    if (isOutSliceStructType(self.zcu, agg_ty) and field_idx < agg_ty.structFieldCount(self.zcu)) {
                        if (agg_ty.structFieldName(field_idx, self.zcu).unwrap()) |name_nts| {
                            if (std.mem.eql(u8, name_nts.toSlice(ip), "buf") and base_val.origins.isEmpty()) {
                                proj.ptr_taint.always_uninit = true;
                            }
                        }
                    } else if (field_ty_opt) |fty| {
                        if (typeMayContainUntrustedZestContainer(self.zcu, fty, 0)) {
                            proj.is_untrusted_container = true;
                        }
                    }
                }
                const is_nonempty_ba = if (field_ty_opt) |fty|
                    (!isPoisonOrNone(fty) and isBoundedArrayStructType(self.zcu, fty) and
                        proj.kind != .defined and !proj.mal_bytes_undef)
                else
                    false;
                if (base_val.origins.isEmpty() and (proj.kind == .undef or is_nonempty_ba)) {
                    res.ptr_taint.always_uninit = true;
                }
                if (!isTrivialDefined(proj)) {
                    res.deref = try allocVal(self.arena, proj);
                }
            }
        }
        try self.setInstVal(inst, res);
    }

    fn analyzeBody(
        self: *UninitChecker,
        body: []const Air.Inst.Index,
        state: *StateVec,
        report_errors: bool,
    ) Zcu.SemaError!ExitKind {
        const air = self.air;
        const tags = air.instructions.items(.tag);
        const datas = air.instructions.items(.data);
        const ip = &self.zcu.intern_pool;

        for (body) |inst| {
            const tag = tags[@backingInt(inst)];
            const data = datas[@backingInt(inst)];

            switch (tag) {
                .dbg_stmt => {
                    self.cur_dbg = .{
                        .line = data.dbg_stmt.line,
                        .column = data.dbg_stmt.column,
                    };
                },
                .dbg_var_ptr => {
                    const ptr_val = try self.getVal(data.pl_op.operand);
                    if (ptr_val.origins.count() == 1) {
                        const origin = ptr_val.origins.first.?;
                        if (!origin.is_partial and origin.alloc_idx < state.items.len) {
                            const nts: Air.NullTerminatedString = @enumFromInt(data.pl_op.payload);
                            state.items[origin.alloc_idx].var_name = nts.toSlice(air.*);
                        }
                    }
                },
                .alloc, .ret_ptr => {
                    const idx = self.alloc_indices.get(inst).?;
                    state.items[idx] = .{
                        .state = .init,
                        .is_zest = self.cur_is_zest,
                        .var_name = state.items[idx].var_name,
                        .undef_loc = null,
                    };
                    try self.setInstVal(inst, .{ .origins = OriginList.single(.{
                        .alloc_idx = idx,
                        .is_partial = false,
                    }) });
                },

                // Pointer derivations and wrapper passthroughs
                .bit_cast => {
                    var res = try self.getVal(data.ty_op.operand);
                    if (res.kind != .defined) {
                        res.kind = .undef;
                        res.fields = &.{};
                    }
                    res.deref = null;
                    try self.setInstVal(inst, res);
                },
                .ptr_cast => {
                    const op_val = try self.getVal(data.ty_op.operand);
                    const op_ty = air.typeOf(data.ty_op.operand, ip);
                    const dst_ty = air.typeOfIndex(inst, ip);
                    var res = op_val;
                    if (!isPoisonOrNone(op_ty) and !isPoisonOrNone(dst_ty) and
                        op_ty.zigTypeTag(self.zcu) == .pointer and dst_ty.zigTypeTag(self.zcu) == .pointer)
                    {
                        const op_size = op_ty.ptrSize(self.zcu);
                        const dst_size = dst_ty.ptrSize(self.zcu);
                        const src_arr = op_size == .one and op_ty.childType(self.zcu).zigTypeTag(self.zcu) == .array;
                        const dst_arr = dst_size == .one and dst_ty.childType(self.zcu).zigTypeTag(self.zcu) == .array;
                        if (self.isPtrToNonArray(op_ty) and (dst_arr or dst_size == .many or dst_size == .c)) {
                            res = try self.derivePtrVal(op_val, true, true, false);
                            if (!res.origins.isEmpty()) {
                                var obuf: [MAX_ORIGINS]PtrOrigin = undefined;
                                const origins = res.origins.slice(&obuf);
                                var out: [MAX_ORIGINS]PtrOrigin = undefined;
                                for (origins, 0..) |o, i| {
                                    out[i] = o;
                                    out[i].is_elem_view = true;
                                }
                                res.origins = try OriginList.fromSlice(self.arena, out[0..origins.len]);
                            } else {
                                const elem_v = targetVal(op_val);
                                if (!isTrivialDefined(elem_v)) {
                                    res.deref = try allocVal(self.arena, .{
                                        .fields = try self.arena.dupe(FieldVal, &.{.{ .index = null, .val = elem_v }}),
                                    });
                                }
                            }
                        } else if (src_arr and (dst_size == .many or dst_size == .c or
                            (dst_arr and dst_ty.childType(self.zcu).arrayLen(self.zcu) < op_ty.childType(self.zcu).arrayLen(self.zcu))))
                        {
                            res = try self.derivePtrVal(op_val, true, true, false);
                            if (op_val.origins.isEmpty()) {
                                const tv = targetVal(op_val);
                                if (dst_arr) {
                                    const d_arr_ty = dst_ty.childType(self.zcu);
                                    const sr = try self.sliceValRange(tv, d_arr_ty.childType(self.zcu), 0, d_arr_ty.arrayLen(self.zcu));
                                    res.deref = sr.deref;
                                    if (sr.ptr_taint.always_uninit) res.ptr_taint.always_uninit = true;
                                } else if (!isTrivialDefined(tv)) {
                                    res.deref = try allocVal(self.arena, tv);
                                }
                            }
                        } else if (src_arr and self.isPtrToNonArray(dst_ty)) {
                            res = try self.derivePtrVal(op_val, true, true, true);
                        }
                    }
                    try self.setInstVal(inst, res);
                },
                .addrspace_cast,
                .array_to_slice,
                .wrap_optional,
                .optional_payload,
                .unwrap_errunion_payload,
                .wrap_errunion_payload,
                => {
                    try self.setInstVal(inst, try self.getVal(data.ty_op.operand));
                },
                .optional_payload_ptr,
                .optional_payload_ptr_set,
                .unwrap_errunion_payload_ptr,
                .errunion_payload_ptr_set,
                .ptr_slice_ptr_ptr,
                .slice_ptr,
                => {
                    const op_val = try self.getVal(data.ty_op.operand);
                    var res = try self.derivePtrVal(op_val, tag != .slice_ptr, false, true);
                    if (tag == .slice_ptr and op_val.kind != .defined) res.kind = .undef;
                    try self.setInstVal(inst, res);
                },
                .ptr_slice_len_ptr => {
                    const op_val = try self.getVal(data.ty_op.operand);
                    try self.setInstVal(inst, try self.derivePtrVal(op_val, true, false, false));
                },
                .slice_len => {
                    try self.checkValueDefined(data.ty_op.operand, report_errors);
                },
                .unwrap_errunion_err_ptr => {
                    try self.checkValueDefined(data.ty_op.operand, report_errors);
                    try self.checkRead(state, data.ty_op.operand, report_errors);
                    try self.setInstVal(inst, try self.derivePtrVal(try self.getVal(data.ty_op.operand), true, false, true));
                },
                .struct_field_ptr_index_0,
                .struct_field_ptr_index_1,
                .struct_field_ptr_index_2,
                .struct_field_ptr_index_3,
                => {
                    const field_idx: usize = switch (tag) {
                        .struct_field_ptr_index_0 => 0,
                        .struct_field_ptr_index_1 => 1,
                        .struct_field_ptr_index_2 => 2,
                        .struct_field_ptr_index_3 => 3,
                        else => unreachable,
                    };
                    try self.handleStructFieldPtr(inst, data.ty_op.operand, field_idx);
                },
                .struct_field_ptr => {
                    const extra = air.extraData(Air.StructField, data.ty_pl.payload).data;
                    try self.handleStructFieldPtr(inst, extra.struct_operand, extra.field_index);
                },
                .ptr_elem_ptr => {
                    const bin = air.extraData(Air.Bin, data.ty_pl.payload).data;
                    try self.checkValueDefined(bin.lhs, report_errors);
                    try self.checkValueDefined(bin.rhs, report_errors);
                    const lhs_val = try self.getVal(bin.lhs);
                    const idx_const: ?u32 = if (bin.rhs.toInterned()) |idx_ip| blk: {
                        if (!ip.isUndef(idx_ip) and ip.indexToKey(idx_ip) == .int) {
                            const val = Value.fromInterned(idx_ip).getUnsignedInt(self.zcu) orelse break :blk null;
                            break :blk std.math.cast(u32, val);
                        }
                        break :blk null;
                    } else null;
                    var proj = try projectVal(self.arena, targetVal(lhs_val), idx_const);
                    const res_ty = air.typeOfIndex(inst, ip);
                    const elem_ty_opt: ?Type = if (!isPoisonOrNone(res_ty) and res_ty.zigTypeTag(self.zcu) == .pointer)
                        res_ty.childType(self.zcu)
                    else
                        null;
                    if (lhs_val.is_untrusted_container) {
                        if (elem_ty_opt) |ety| {
                            if (typeMayContainUntrustedZestContainer(self.zcu, ety, 0)) {
                                proj.is_untrusted_container = true;
                            }
                        }
                    }
                    var res: AbsVal = .{
                        .kind = if (lhs_val.kind != .defined) .undef else .defined,
                        .ptr_taint = lhs_val.ptr_taint,
                        .is_untrusted_container = proj.is_untrusted_container,
                    };
                    if (lhs_val.origins.isEmpty()) {
                        const is_nonempty_ba = if (elem_ty_opt) |ety|
                            (!isPoisonOrNone(ety) and isBoundedArrayStructType(self.zcu, ety) and
                                proj.kind != .defined and !proj.mal_bytes_undef)
                        else
                            false;
                        if (proj.kind == .undef or is_nonempty_ba) {
                            res.ptr_taint.always_uninit = true;
                        }
                    }
                    if (!isTrivialDefined(proj)) {
                        res.deref = try allocVal(self.arena, proj);
                    }
                    if (!lhs_val.origins.isEmpty()) {
                        var bbuf: [MAX_ORIGINS]PtrOrigin = undefined;
                        const bases = lhs_val.origins.slice(&bbuf);
                        var out: [MAX_ORIGINS]PtrOrigin = undefined;
                        for (bases, 0..) |bo, i| {
                            out[i] = .{
                                .alloc_idx = bo.alloc_idx,
                                .is_partial = true,
                                .path = if (bo.is_elem_view)
                                    bo.path
                                else
                                    try appendPathElem(self.arena, bo.path, if (!bo.has_untracked_offset) idx_const else null),
                                .mal_depths = bo.mal_depths,
                            };
                        }
                        res.origins = try OriginList.fromSlice(self.arena, out[0..bases.len]);
                    }
                    try self.setInstVal(inst, res);
                },
                .slice_elem_ptr => {
                    const bin = air.extraData(Air.Bin, data.ty_pl.payload).data;
                    try self.checkValueDefined(bin.lhs, report_errors);
                    try self.checkValueDefined(bin.rhs, report_errors);
                    const lhs_val = try self.getVal(bin.lhs);
                    var proj = try projectVal(self.arena, targetVal(lhs_val), null);
                    const res_ty = air.typeOfIndex(inst, ip);
                    const elem_ty_opt: ?Type = if (!isPoisonOrNone(res_ty) and res_ty.zigTypeTag(self.zcu) == .pointer)
                        res_ty.childType(self.zcu)
                    else
                        null;
                    if (lhs_val.is_untrusted_container) {
                        if (elem_ty_opt) |ety| {
                            if (typeMayContainUntrustedZestContainer(self.zcu, ety, 0)) {
                                proj.is_untrusted_container = true;
                            }
                        }
                    }
                    var res: AbsVal = .{
                        .kind = if (lhs_val.kind != .defined) .undef else .defined,
                        .ptr_taint = lhs_val.ptr_taint,
                        .is_untrusted_container = proj.is_untrusted_container,
                    };
                    if (lhs_val.origins.isEmpty()) {
                        const is_nonempty_ba = if (elem_ty_opt) |ety|
                            (!isPoisonOrNone(ety) and isBoundedArrayStructType(self.zcu, ety) and
                                proj.kind != .defined and !proj.mal_bytes_undef)
                        else
                            false;
                        if (proj.kind == .undef or is_nonempty_ba) {
                            res.ptr_taint.always_uninit = true;
                        }
                    }
                    if (!isTrivialDefined(proj)) {
                        res.deref = try allocVal(self.arena, proj);
                    }
                    if (!lhs_val.origins.isEmpty()) {
                        var bbuf: [MAX_ORIGINS]PtrOrigin = undefined;
                        const bases = lhs_val.origins.slice(&bbuf);
                        var out: [MAX_ORIGINS]PtrOrigin = undefined;
                        for (bases, 0..) |bo, i| {
                            out[i] = .{
                                .alloc_idx = bo.alloc_idx,
                                .is_partial = true,
                                .path = if (bo.is_elem_view) bo.path else try appendPathElem(self.arena, bo.path, null),
                                .mal_depths = bo.mal_depths,
                            };
                        }
                        res.origins = try OriginList.fromSlice(self.arena, out[0..bases.len]);
                    }
                    try self.setInstVal(inst, res);
                },
                .ptr_add, .ptr_sub, .slice => {
                    const bin = air.extraData(Air.Bin, data.ty_pl.payload).data;
                    try self.checkValueDefined(bin.lhs, report_errors);
                    try self.checkValueDefined(bin.rhs, report_errors);
                    const lhs_val = try self.getVal(bin.lhs);
                    var res = try self.derivePtrVal(lhs_val, true, true, true);
                    if (lhs_val.kind != .defined) {
                        res.kind = .undef;
                    } else {
                        const len_is_one: bool = tag == .slice and blk: {
                            if (bin.rhs.toInterned()) |len_ip| {
                                if (!ip.isUndef(len_ip) and ip.indexToKey(len_ip) == .int) {
                                    break :blk (Value.fromInterned(len_ip).getUnsignedInt(self.zcu) orelse 0) == 1;
                                }
                            }
                            break :blk false;
                        };
                        const lhs_from_elem_ptr = if (bin.lhs.toIndex()) |li|
                            (tags[@backingInt(li)] == .ptr_elem_ptr or tags[@backingInt(li)] == .slice_elem_ptr)
                        else
                            false;
                        if (!lhs_val.origins.isEmpty()) {
                            var bbuf: [MAX_ORIGINS]PtrOrigin = undefined;
                            const bases = lhs_val.origins.slice(&bbuf);
                            var out: [MAX_ORIGINS]PtrOrigin = undefined;
                            for (bases, 0..) |bo, i| {
                                if (lhs_from_elem_ptr and bo.path.len > 0) {
                                    out[i] = .{
                                        .alloc_idx = bo.alloc_idx,
                                        .is_partial = true,
                                        .path = if (len_is_one) bo.path else try replaceLastPathElem(self.arena, bo.path, null),
                                        .has_untracked_offset = true,
                                        .is_elem_view = true,
                                        .mal_depths = bo.mal_depths,
                                    };
                                } else if (self.isPtrToNonArray(air.typeOf(bin.lhs, ip))) {
                                    out[i] = .{
                                        .alloc_idx = bo.alloc_idx,
                                        .is_partial = true,
                                        .path = bo.path,
                                        .has_untracked_offset = true,
                                        .is_elem_view = true,
                                        .mal_depths = bo.mal_depths,
                                    };
                                } else {
                                    out[i] = .{
                                        .alloc_idx = bo.alloc_idx,
                                        .is_partial = true,
                                        .path = bo.path,
                                        .has_untracked_offset = true,
                                        .is_elem_view = bo.is_elem_view,
                                        .mal_depths = bo.mal_depths,
                                    };
                                }
                            }
                            res.origins = try OriginList.fromSlice(self.arena, out[0..bases.len]);
                        } else {
                            const tv = targetVal(lhs_val);
                            if (self.isPtrToNonArray(air.typeOf(bin.lhs, ip))) {
                                if (!isTrivialDefined(tv)) {
                                    const elem_idx: ?u32 = if (len_is_one) 0 else null;
                                    res.deref = try allocVal(self.arena, .{
                                        .fields = try self.arena.dupe(FieldVal, &.{.{ .index = elem_idx, .val = tv }}),
                                    });
                                }
                            } else if (!isTrivialDefined(tv)) {
                                res.deref = try allocVal(self.arena, tv);
                            }
                        }
                    }
                    try self.setInstVal(inst, res);
                },
                .select => {
                    try self.checkValueDefined(data.pl_op.operand, report_errors);
                    const bin = air.extraData(Air.Bin, data.pl_op.payload).data;
                    const res = try joinVal(self.arena, try self.getVal(bin.lhs), try self.getVal(bin.rhs));
                    try self.setInstVal(inst, res);
                },

                // Aggregate / composite constructors
                .aggregate_init => {
                    const agg_ty = data.ty_pl.ty;
                    const len = @as(usize, @intCast(agg_ty.arrayLen(self.zcu)));
                    const elems: []const Air.Inst.Ref = @ptrCast(air.extra.items[data.ty_pl.payload..][0..len]);
                    if (self.cur_is_zest and isOutSliceStructType(self.zcu, agg_ty)) {
                        if (structFieldIndexByName(self.zcu, agg_ty, "buf")) |buf_idx| {
                            if (buf_idx < elems.len) {
                                try self.checkValueDefined(elems[buf_idx], report_errors);
                                const pos_is_zero = if (structFieldIndexByName(self.zcu, agg_ty, "pos")) |pos_idx| blk: {
                                    if (pos_idx < elems.len) {
                                        if (elems[pos_idx].toInterned()) |pos_ip| {
                                            break :blk isIpZeroInt(self.zcu, pos_ip);
                                        }
                                    }
                                    break :blk false;
                                } else false;
                                if (!pos_is_zero) {
                                    try self.checkRead(state, elems[buf_idx], report_errors);
                                }
                            }
                        }
                    }
                    var any_undef = false;
                    var all_full_undef = len > 0;
                    var mal_bytes_undef = false;
                    var out_fields: std.ArrayList(FieldVal) = .empty;
                    const is_ba_agg = isBoundedArrayStructType(self.zcu, agg_ty);
                    for (elems, 0..) |elem, i| {
                        const ev = try self.getVal(elem);
                        if (ev.kind != .defined) {
                            if (ev.kind == .undef and isNonZestOpaqueCtxField(self.zcu, agg_ty, i)) {
                                all_full_undef = false;
                                continue;
                            }
                            if ((ev.kind == .undef or is_ba_agg) and isMultiArrayListEmptyElem(self.zcu, agg_ty, i, Air.Inst.Ref, elems)) {
                                mal_bytes_undef = true;
                                all_full_undef = false;
                                continue;
                            }
                            any_undef = true;
                        }
                        if (ev.kind != .undef) all_full_undef = false;
                        if (!isTrivialDefined(ev)) {
                            try out_fields.append(self.arena, .{ .index = @intCast(i), .val = ev });
                        }
                    }
                    if (all_full_undef and !mal_bytes_undef) {
                        var has_meta = false;
                        for (out_fields.items) |f| {
                            if (!isTrivialUndef(f.val)) {
                                has_meta = true;
                                break;
                            }
                        }
                        if (!has_meta) {
                            try self.setInstVal(inst, .{ .kind = .undef });
                            continue;
                        }
                    }
                    try self.setInstVal(inst, .{
                        .kind = if (all_full_undef) .undef else if (any_undef) .partial_undef else .defined,
                        .mal_bytes_undef = mal_bytes_undef,
                        .fields = out_fields.items,
                    });
                },
                .union_init => {
                    const ui = air.extraData(Air.UnionInit, data.ty_pl.payload).data;
                    const init_val = try self.getVal(ui.init);
                    if (!isTrivialDefined(init_val)) {
                        try self.setInstVal(inst, .{
                            .kind = if (init_val.kind != .defined) .partial_undef else .defined,
                            .fields = try self.arena.dupe(FieldVal, &.{.{ .index = ui.field_index, .val = init_val }}),
                        });
                    }
                },
                .splat => {
                    const op_val = try self.getVal(data.ty_op.operand);
                    if (isTrivialUndef(op_val)) {
                        try self.setInstVal(inst, .{ .kind = .undef });
                    } else if (!isTrivialDefined(op_val)) {
                        try self.setInstVal(inst, .{
                            .kind = op_val.kind,
                            .fields = try self.arena.dupe(FieldVal, &.{.{ .index = null, .val = op_val }}),
                        });
                    }
                },
                .agg_field_val => {
                    const sf = air.extraData(Air.StructField, data.ty_pl.payload).data;
                    const agg_ty = air.typeOf(sf.struct_operand, ip);
                    const base_val = try self.getVal(sf.struct_operand);
                    const is_header_field = !isPoisonOrNone(agg_ty) and
                        agg_ty.zigTypeTag(self.zcu) == .@"struct" and
                        !agg_ty.isTuple(self.zcu) and
                        isMultiArrayListEmptyFieldHeader(self.zcu, agg_ty, sf.field_index, agg_ty.structFieldCount(self.zcu));

                    if (is_header_field and (base_val.mal_bytes_undef or base_val.is_untrusted_container)) {
                        try self.setInstVal(inst, .{
                            .kind = .undef,
                            .ptr_taint = .{
                                .mal_bytes = true,
                                .always_uninit = base_val.is_untrusted_container,
                            },
                        });
                        continue;
                    }

                    var proj = try projectVal(self.arena, base_val, sf.field_index);
                    if (proj.kind == .undef and isNonZestOpaqueCtxField(self.zcu, agg_ty, sf.field_index)) {
                        proj.kind = .defined;
                    }
                    if (base_val.is_untrusted_container) {
                        if (isOutSliceStructType(self.zcu, agg_ty) and sf.field_index < agg_ty.structFieldCount(self.zcu)) {
                            if (agg_ty.structFieldName(sf.field_index, self.zcu).unwrap()) |name_nts| {
                                if (std.mem.eql(u8, name_nts.toSlice(ip), "buf")) {
                                    proj.ptr_taint.always_uninit = true;
                                }
                            }
                        } else if (typeMayContainUntrustedZestContainer(self.zcu, air.typeOfIndex(inst, ip), 0)) {
                            proj.is_untrusted_container = true;
                        }
                    }
                    try self.setInstVal(inst, proj);
                },
                .array_elem_val => {
                    try self.checkValueDefined(data.bin_op.rhs, report_errors);
                    const idx_const: ?u32 = if (data.bin_op.rhs.toInterned()) |idx_ip| blk: {
                        if (!ip.isUndef(idx_ip) and ip.indexToKey(idx_ip) == .int) {
                            const val = Value.fromInterned(idx_ip).getUnsignedInt(self.zcu) orelse break :blk null;
                            break :blk std.math.cast(u32, val);
                        }
                        break :blk null;
                    } else null;
                    const lhs_val = try self.getVal(data.bin_op.lhs);
                    var proj = try projectVal(self.arena, lhs_val, idx_const);
                    if (lhs_val.is_untrusted_container and
                        typeMayContainUntrustedZestContainer(self.zcu, air.typeOfIndex(inst, ip), 0))
                    {
                        proj.is_untrusted_container = true;
                    }
                    try self.setInstVal(inst, proj);
                },

                // Writes
                .store,
                .store_safe,
                .atomic_store_unordered,
                .atomic_store_monotonic,
                .atomic_store_release,
                .atomic_store_seq_cst,
                => {
                    try self.checkValueDefined(data.bin_op.lhs, report_errors);
                    const lhs_val = try self.getVal(data.bin_op.lhs);
                    var rhs_val = try self.getVal(data.bin_op.rhs);
                    if (rhs_val.is_untrusted_container) {
                        const rhs_ty = air.typeOf(data.bin_op.rhs, ip);
                        rhs_val = try joinVal(self.arena, rhs_val, try self.buildUntrustedTypeVal(rhs_ty, true, 0, 0));
                    }

                    // Allow first-time RLS field initialization on fresh local OutSlice/BoundedArray slots
                    // (including nested fields like `s.ba`), while rejecting post-init direct mutations of
                    // invariant container fields.
                    var rls_ba_undef_buf = false;
                    var is_rls_container_init = false;
                    if (self.cur_is_zest) {
                        if (data.bin_op.lhs.toIndex()) |lhs_inst| {
                            const lhs_tag = tags[@backingInt(lhs_inst)];
                            const field_info: ?struct { base: Air.Inst.Ref, idx: usize } = switch (lhs_tag) {
                                .struct_field_ptr_index_0 => .{ .base = datas[@backingInt(lhs_inst)].ty_op.operand, .idx = 0 },
                                .struct_field_ptr_index_1 => .{ .base = datas[@backingInt(lhs_inst)].ty_op.operand, .idx = 1 },
                                .struct_field_ptr_index_2 => .{ .base = datas[@backingInt(lhs_inst)].ty_op.operand, .idx = 2 },
                                .struct_field_ptr_index_3 => .{ .base = datas[@backingInt(lhs_inst)].ty_op.operand, .idx = 3 },
                                .struct_field_ptr => blk: {
                                    const sf_d = air.extraData(Air.StructField, datas[@backingInt(lhs_inst)].ty_pl.payload).data;
                                    break :blk .{ .base = sf_d.struct_operand, .idx = sf_d.field_index };
                                },
                                else => null,
                            };
                            if (field_info) |fi| {
                                const base_val = try self.getVal(fi.base);
                                if (base_val.origins.count() == 1) {
                                    const bo = base_val.origins.first.?;
                                    if (!bo.has_untracked_offset and !bo.is_elem_view and !pathHasWildcard(bo.path) and bo.alloc_idx < state.items.len) {
                                        const bslot = &state.items[bo.alloc_idx];
                                        const bty = air.typeOf(fi.base, ip);
                                        if (bslot.is_zest and !isPoisonOrNone(bty) and bty.zigTypeTag(self.zcu) == .pointer) {
                                            const agg_ty = bty.childType(self.zcu);
                                            const is_os = isOutSliceStructType(self.zcu, agg_ty);
                                            const is_ba = !is_os and isBoundedArrayStructType(self.zcu, agg_ty);
                                            if ((is_os or is_ba) and fi.idx < agg_ty.structFieldCount(self.zcu)) {
                                                var rls_blocked = false;
                                                var rls_idx: ?usize = null;
                                                for (bslot.rls_entries, 0..) |re, i| {
                                                    if (re.finalized and pathsOverlap(re.path, bo.path)) {
                                                        rls_blocked = true;
                                                        break;
                                                    }
                                                    if (pathEql(re.path, bo.path)) {
                                                        rls_idx = i;
                                                    }
                                                }
                                                var next_entry: RlsEntry = if (rls_idx) |ri| bslot.rls_entries[ri] else .{ .path = bo.path };
                                                const bit: u8 = @as(u8, 1) << @intCast(@min(fi.idx, 7));
                                                if (!rls_blocked and !next_entry.finalized and (next_entry.field_mask & bit) == 0) {
                                                    next_entry.field_mask |= bit;
                                                    is_rls_container_init = true;
                                                    const fname = (agg_ty.structFieldName(fi.idx, self.zcu).unwrap() orelse unreachable).toSlice(ip);
                                                    if (is_os) {
                                                        if (std.mem.eql(u8, fname, "buf")) {
                                                            try self.checkValueDefined(data.bin_op.rhs, report_errors);
                                                            var buf_uninit = rhs_val.ptr_taint.always_uninit or rhs_val.ptr_taint.mal_bytes;
                                                            if (!buf_uninit) {
                                                                var rbuf: [MAX_ORIGINS]PtrOrigin = undefined;
                                                                for (rhs_val.origins.slice(&rbuf)) |ro| {
                                                                    if (ro.alloc_idx < state.items.len and state.items[ro.alloc_idx].state != .init) {
                                                                        buf_uninit = true;
                                                                        break;
                                                                    }
                                                                }
                                                            }
                                                            if (buf_uninit) next_entry.uninit_buf = true;
                                                            if (next_entry.nonzero_len) {
                                                                try self.checkRead(state, data.bin_op.rhs, report_errors);
                                                            }
                                                        } else if (std.mem.eql(u8, fname, "pos")) {
                                                            const is_zero = if (data.bin_op.rhs.toInterned()) |rip| isIpZeroInt(self.zcu, rip) else false;
                                                            if (!is_zero) {
                                                                next_entry.nonzero_len = true;
                                                                if (next_entry.uninit_buf and report_errors) {
                                                                    return reportError(
                                                                        self.zcu,
                                                                        self.anal_unit,
                                                                        self.resolveLoc(self.currentLoc()),
                                                                        null,
                                                                        "zest.uninit.read: read of uninitialized buffer",
                                                                        .{},
                                                                    );
                                                                }
                                                            }
                                                        }
                                                    } else if (is_ba) {
                                                        if (std.mem.eql(u8, fname, "buffer")) {
                                                            if (rhs_val.kind != .defined) {
                                                                next_entry.uninit_buf = true;
                                                                if (next_entry.nonzero_len and report_errors) {
                                                                    return reportError(
                                                                        self.zcu,
                                                                        self.anal_unit,
                                                                        self.resolveLoc(self.currentLoc()),
                                                                        null,
                                                                        "zest.uninit.read: read of undefined value",
                                                                        .{},
                                                                    );
                                                                }
                                                                rls_ba_undef_buf = true;
                                                            }
                                                        } else if (std.mem.eql(u8, fname, "len")) {
                                                            const is_zero = if (data.bin_op.rhs.toInterned()) |rip| isIpZeroInt(self.zcu, rip) else false;
                                                            if (!is_zero) {
                                                                next_entry.nonzero_len = true;
                                                                if (next_entry.uninit_buf and report_errors) {
                                                                    return reportError(
                                                                        self.zcu,
                                                                        self.anal_unit,
                                                                        self.resolveLoc(self.currentLoc()),
                                                                        null,
                                                                        "zest.uninit.read: read of undefined value",
                                                                        .{},
                                                                    );
                                                                }
                                                            }
                                                        }
                                                    }
                                                    if (rls_idx) |ri| {
                                                        const duped = try self.arena.dupe(RlsEntry, bslot.rls_entries);
                                                        duped[ri] = next_entry;
                                                        bslot.rls_entries = duped;
                                                    } else {
                                                        const grown = try self.arena.alloc(RlsEntry, bslot.rls_entries.len + 1);
                                                        @memcpy(grown[0..bslot.rls_entries.len], bslot.rls_entries);
                                                        grown[bslot.rls_entries.len] = next_entry;
                                                        bslot.rls_entries = grown;
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                            if (!is_rls_container_init and report_errors and lhs_val.ptr_taint.invariant_field) {
                                return reportError(
                                    self.zcu,
                                    self.anal_unit,
                                    self.resolveLoc(self.currentLoc()),
                                    null,
                                    "zest.uninit.read: direct mutation of internal container field breaks initialized-prefix invariant",
                                    .{},
                                );
                            }
                        }
                    }

                    if (!lhs_val.origins.isEmpty()) {
                        var lbuf: [MAX_ORIGINS]PtrOrigin = undefined;
                        const lhs_origins = lhs_val.origins.slice(&lbuf);
                        const single_lhs = lhs_origins.len == 1;
                        for (lhs_origins) |origin| {
                            if (origin.alloc_idx >= state.items.len) continue;
                            const slot = &state.items[origin.alloc_idx];
                            const exact = single_lhs and !origin.has_untracked_offset and !pathHasWildcard(origin.path);
                            if (!origin.is_partial) {
                                try finalizeRlsMatchingPath(self.arena, slot, &.{});
                                if (!single_lhs) {
                                    if (rhs_val.kind == .defined) {
                                        if (slot.state == .uninit) slot.state = .maybe_init;
                                    } else {
                                        if (slot.state != .uninit) slot.state = .partial;
                                        slot.undef_loc = self.currentLoc();
                                    }
                                    slot.val = try joinVal(self.arena, slot.val, rhs_val);
                                } else {
                                    slot.state = switch (rhs_val.kind) {
                                        .defined => .init,
                                        .partial_undef => .partial,
                                        .undef => .uninit,
                                    };
                                    slot.undef_loc = if (rhs_val.kind == .defined) null else self.currentLoc();
                                    slot.val = rhs_val;
                                }
                            } else {
                                const eff_path = try origin.effectivePath(self.arena);
                                if (!is_rls_container_init) {
                                    try finalizeRlsMatchingPath(self.arena, slot, eff_path);
                                }
                                if (rls_ba_undef_buf) {
                                    const parent_path = if (eff_path.len > 0) eff_path[0 .. eff_path.len - 1] else &.{};
                                    slot.val = try setMalAtPath(self.arena, slot.val, parent_path, false);
                                } else {
                                    if (exact and lhs_val.ptr_taint.mal_bytes and rhs_val.kind == .defined) {
                                        if (data.bin_op.lhs.toIndex()) |lhs_inst| {
                                            if (tags[@backingInt(lhs_inst)] != .ptr_elem_ptr and tags[@backingInt(lhs_inst)] != .slice_elem_ptr) {
                                                const parent_path = if (eff_path.len > 0) eff_path[0 .. eff_path.len - 1] else &.{};
                                                slot.val = try clearMalUnderPath(self.arena, slot.val, parent_path);
                                            }
                                        }
                                    }
                                    slot.val = try writeValAtPath(self.arena, slot.val, eff_path, rhs_val, exact);
                                    if (rhs_val.kind == .defined) {
                                        if (slot.state == .uninit) {
                                            slot.state = .partial;
                                        } else if ((slot.state == .partial or slot.state == .maybe_init) and
                                            exact and slot.val.kind == .defined)
                                        {
                                            slot.state = .init;
                                            slot.undef_loc = null;
                                        }
                                    } else {
                                        if (slot.state != .uninit) slot.state = .partial;
                                        slot.undef_loc = self.currentLoc();
                                    }
                                }
                            }
                            if (slot.undef_loc == null and (rhs_val.mal_bytes_undef or hasAnyMalBytes(rhs_val))) {
                                slot.undef_loc = self.currentLoc();
                            }
                        }
                    }
                },
                .memset, .memset_safe => {
                    try self.checkValueDefined(data.bin_op.lhs, report_errors);
                    const lhs_val = try self.getVal(data.bin_op.lhs);
                    const rhs_val = try self.getVal(data.bin_op.rhs);
                    if (!lhs_val.origins.isEmpty()) {
                        var lbuf: [MAX_ORIGINS]PtrOrigin = undefined;
                        const origins = lhs_val.origins.slice(&lbuf);
                        const multi_origin = origins.len > 1;
                        for (origins) |origin| {
                            if (origin.alloc_idx >= state.items.len) continue;
                            const slot = &state.items[origin.alloc_idx];
                            const exact = !multi_origin and !origin.has_untracked_offset and !pathHasWildcard(origin.path);
                            if (!origin.is_partial) {
                                try finalizeRlsMatchingPath(self.arena, slot, &.{});
                                if (multi_origin) {
                                    if (rhs_val.kind == .defined) {
                                        if (slot.state == .uninit) slot.state = .maybe_init;
                                    } else {
                                        if (slot.state != .uninit) slot.state = .partial;
                                        slot.undef_loc = self.currentLoc();
                                    }
                                    slot.val = try joinVal(self.arena, slot.val, rhs_val);
                                } else {
                                    slot.state = switch (rhs_val.kind) {
                                        .defined => .init,
                                        .partial_undef => .partial,
                                        .undef => .uninit,
                                    };
                                    slot.undef_loc = if (rhs_val.kind == .defined) null else self.currentLoc();
                                    slot.val = rhs_val;
                                }
                            } else {
                                const eff_path = try origin.effectivePath(self.arena);
                                try finalizeRlsMatchingPath(self.arena, slot, eff_path);
                                slot.val = try writeValAtPath(self.arena, slot.val, eff_path, rhs_val, exact);
                                if (rhs_val.kind == .defined) {
                                    if (slot.state == .uninit) slot.state = .partial;
                                } else {
                                    if (slot.state != .uninit) slot.state = .partial;
                                    slot.undef_loc = self.currentLoc();
                                }
                            }
                        }
                    }
                },
                .memcpy, .memmove => {
                    try self.checkValueDefined(data.bin_op.lhs, report_errors);
                    try self.checkValueDefined(data.bin_op.rhs, report_errors);
                    try self.checkRead(state, data.bin_op.rhs, report_errors);
                    const dst_val = try self.getVal(data.bin_op.lhs);
                    if (!dst_val.origins.isEmpty()) {
                        const src_info = try self.resolveMemcpySrc(state, data.bin_op.rhs);
                        var dbuf: [MAX_ORIGINS]PtrOrigin = undefined;
                        const dst_origins = dst_val.origins.slice(&dbuf);
                        const single_dst = dst_origins.len == 1;
                        for (dst_origins) |dst_origin| {
                            if (dst_origin.alloc_idx >= state.items.len) continue;
                            const slot = &state.items[dst_origin.alloc_idx];
                            if (!dst_origin.is_partial) {
                                try finalizeRlsMatchingPath(self.arena, slot, &.{});
                                if (single_dst) {
                                    slot.state = switch (src_info.array_val.kind) {
                                        .defined => .init,
                                        .partial_undef => .partial,
                                        .undef => .uninit,
                                    };
                                    slot.undef_loc = if (src_info.array_val.kind == .defined) null else self.currentLoc();
                                    slot.val = src_info.array_val;
                                } else {
                                    if (src_info.array_val.kind == .defined) {
                                        if (slot.state == .uninit) slot.state = .maybe_init;
                                    } else {
                                        if (slot.state != .uninit) slot.state = .partial;
                                        slot.undef_loc = self.currentLoc();
                                    }
                                    slot.val = try joinVal(self.arena, slot.val, src_info.array_val);
                                }
                            } else {
                                const write_path = if (dst_origin.is_elem_view or !dst_origin.has_untracked_offset)
                                    dst_origin.path
                                else
                                    try dst_origin.effectivePath(self.arena);
                                try finalizeRlsMatchingPath(self.arena, slot, write_path);
                                const exact = single_dst and !dst_origin.is_elem_view and !dst_origin.has_untracked_offset and !pathHasWildcard(dst_origin.path);
                                const write_val = if (dst_origin.is_elem_view or dst_origin.has_untracked_offset) src_info.elem_val else src_info.array_val;
                                slot.val = try writeValAtPath(self.arena, slot.val, write_path, write_val, exact);
                                if (write_val.kind == .defined) {
                                    if (slot.state == .uninit) {
                                        slot.state = .partial;
                                    } else if ((slot.state == .partial or slot.state == .maybe_init) and exact and slot.val.kind == .defined) {
                                        slot.state = .init;
                                        slot.undef_loc = null;
                                    }
                                } else {
                                    if (slot.state != .uninit) slot.state = .partial;
                                    slot.undef_loc = self.currentLoc();
                                }
                            }
                            if (slot.undef_loc == null and (src_info.array_val.mal_bytes_undef or hasAnyMalBytes(src_info.array_val))) {
                                slot.undef_loc = self.currentLoc();
                            }
                        }
                    }
                },

                // Reads
                .load => {
                    try self.checkValueDefined(data.ty_op.operand, report_errors);
                    try self.checkRead(state, data.ty_op.operand, report_errors);
                    const ptr_val = try self.getVal(data.ty_op.operand);
                    var res: AbsVal = .{};
                    if (!ptr_val.origins.isEmpty()) {
                        var obuf: [MAX_ORIGINS]PtrOrigin = undefined;
                        for (ptr_val.origins.slice(&obuf)) |origin| {
                            if (origin.alloc_idx >= state.items.len) continue;
                            const eff_path = try origin.effectivePath(self.arena);
                            try finalizeRlsMatchingPath(self.arena, &state.items[origin.alloc_idx], eff_path);
                            const loaded = try projectPath(self.arena, state.items[origin.alloc_idx].val, eff_path);
                            res = try joinVal(self.arena, res, loaded);
                        }
                    } else if (ptr_val.deref) |d| {
                        res = d.*;
                    }
                    if (ptr_val.is_untrusted_container and
                        typeMayContainUntrustedZestContainer(self.zcu, air.typeOfIndex(inst, ip), 0))
                    {
                        res.is_untrusted_container = true;
                    }
                    try self.setInstVal(inst, res);
                },
                .ret_load => {
                    try self.checkValueDefined(data.un_op, report_errors);
                    try self.checkRead(state, data.un_op, report_errors);
                    return .terminated;
                },
                .atomic_load => {
                    try self.checkValueDefined(data.atomic_load.ptr, report_errors);
                    try self.checkRead(state, data.atomic_load.ptr, report_errors);
                    const ptr_val = try self.getVal(data.atomic_load.ptr);
                    var res: AbsVal = .{};
                    if (!ptr_val.origins.isEmpty()) {
                        var obuf: [MAX_ORIGINS]PtrOrigin = undefined;
                        for (ptr_val.origins.slice(&obuf)) |origin| {
                            if (origin.alloc_idx >= state.items.len) continue;
                            const eff_path = try origin.effectivePath(self.arena);
                            try finalizeRlsMatchingPath(self.arena, &state.items[origin.alloc_idx], eff_path);
                            const loaded = try projectPath(self.arena, state.items[origin.alloc_idx].val, eff_path);
                            res = try joinVal(self.arena, res, loaded);
                        }
                    } else if (ptr_val.deref) |d| {
                        res = d.*;
                    }
                    try self.setInstVal(inst, res);
                },
                .atomic_rmw => {
                    const rmw = air.extraData(Air.AtomicRmw, data.pl_op.payload).data;
                    try self.checkValueDefined(data.pl_op.operand, report_errors);
                    try self.checkRead(state, data.pl_op.operand, report_errors);
                    try self.checkValueDefined(rmw.operand, report_errors);
                },
                .cmpxchg_weak, .cmpxchg_strong => {
                    const cx = air.extraData(Air.Cmpxchg, data.ty_pl.payload).data;
                    try self.checkValueDefined(cx.ptr, report_errors);
                    try self.checkRead(state, cx.ptr, report_errors);
                    try self.checkValueDefined(cx.expected_value, report_errors);
                    try self.checkValueDefined(cx.new_value, report_errors);
                },
                .slice_elem_val, .ptr_elem_val => {
                    try self.checkValueDefined(data.bin_op.lhs, report_errors);
                    try self.checkRead(state, data.bin_op.lhs, report_errors);
                    try self.checkValueDefined(data.bin_op.rhs, report_errors);
                    const lhs_val = try self.getVal(data.bin_op.lhs);
                    var res: AbsVal = .{};
                    if (!lhs_val.origins.isEmpty()) {
                        var obuf: [MAX_ORIGINS]PtrOrigin = undefined;
                        for (lhs_val.origins.slice(&obuf)) |origin| {
                            if (origin.alloc_idx >= state.items.len) continue;
                            const eff_path = try origin.effectivePath(self.arena);
                            try finalizeRlsMatchingPath(self.arena, &state.items[origin.alloc_idx], eff_path);
                            const elem_path = if (origin.is_elem_view) eff_path else try appendPathElem(self.arena, eff_path, null);
                            const loaded = try projectPath(self.arena, state.items[origin.alloc_idx].val, elem_path);
                            res = try joinVal(self.arena, res, loaded);
                        }
                    } else {
                        res = try projectVal(self.arena, targetVal(lhs_val), null);
                    }
                    if (lhs_val.is_untrusted_container) {
                        const elem_ty = air.typeOfIndex(inst, ip);
                        if (typeMayContainUntrustedZestContainer(self.zcu, elem_ty, 0)) {
                            res = try joinVal(self.arena, res, try self.buildUntrustedTypeVal(elem_ty, true, 0, 0));
                            res.is_untrusted_container = true;
                        }
                    }
                    try self.setInstVal(inst, res);
                },
                .is_null_ptr, .is_non_null_ptr, .is_err_ptr, .is_non_err_ptr => {
                    try self.checkValueDefined(data.un_op, report_errors);
                    try self.checkRead(state, data.un_op, report_errors);
                },
                .call, .call_always_tail, .call_never_tail, .call_never_inline => {
                    const call = air.unwrapCall(inst);
                    const ret_ty = air.typeOfIndex(inst, ip);
                    const is_out_slice_init = isOutSliceInitCall(self.zcu, call.callee, call.args, ret_ty);
                    const is_do_not_opt = isStdMemDoNotOptimizeAway(self.zcu, call.callee);
                    const orig_nav = resolveOrigCalleeNav(self.zcu, call.callee);
                    const is_std_callee = if (orig_nav) |n| isStdModNav(self.zcu, n) else false;
                    const mal_call_kind = classifyMultiArrayListCall(self.zcu, call.callee);
                    for (call.args, 0..) |arg, arg_idx| {
                        try self.checkValueDefined(arg, report_errors);
                        const arg_ty = air.typeOf(arg, ip);
                        if (arg_ty.isPtrAtRuntime(self.zcu) or arg_ty.isSlice(self.zcu)) {
                            if (!(is_out_slice_init and arg_idx == 0)) {
                                try self.checkRead(state, arg, report_errors);
                            }
                            const arg_val = try self.getVal(arg);
                            {
                                var obuf: [MAX_ORIGINS]PtrOrigin = undefined;
                                for (arg_val.origins.slice(&obuf)) |ao| {
                                    if (ao.alloc_idx < state.items.len) {
                                        try finalizeRlsMatchingPath(self.arena, &state.items[ao.alloc_idx], ao.path);
                                    }
                                }
                            }
                            if (self.cur_is_zest and report_errors and !is_do_not_opt and
                                arg_ty.zigTypeTag(self.zcu) == .pointer and arg_ty.ptrIsMutable(self.zcu))
                            {
                                if (arg_val.ptr_taint.invariant_field) {
                                    return reportError(
                                        self.zcu,
                                        self.anal_unit,
                                        self.resolveLoc(self.currentLoc()),
                                        null,
                                        "zest.uninit.read: direct mutation of internal container field breaks initialized-prefix invariant",
                                        .{},
                                    );
                                }
                            }
                            if (!is_do_not_opt and
                                arg_ty.zigTypeTag(self.zcu) == .pointer and
                                arg_ty.ptrIsMutable(self.zcu) and
                                !arg_val.origins.isEmpty())
                            {
                                if (arg_ty.ptrSize(self.zcu) == .slice) {
                                    const elem_ty = arg_ty.childType(self.zcu);
                                    if (!is_std_callee and typeMayContainUntrustedZestContainer(self.zcu, elem_ty, 0)) {
                                        const untrusted_val = try self.buildUntrustedTypeVal(elem_ty, true, 0, 0);
                                        if (!isTrivialDefined(untrusted_val)) {
                                            var obuf: [MAX_ORIGINS]PtrOrigin = undefined;
                                            for (arg_val.origins.slice(&obuf)) |origin| {
                                                if (origin.alloc_idx >= state.items.len) continue;
                                                const eff_path = try origin.effectivePath(self.arena);
                                                const elem_path = if (origin.is_elem_view)
                                                    eff_path
                                                else
                                                    try appendPathElem(self.arena, eff_path, null);
                                                state.items[origin.alloc_idx].val = try writeValAtPath(
                                                    self.arena,
                                                    state.items[origin.alloc_idx].val,
                                                    elem_path,
                                                    untrusted_val,
                                                    false,
                                                );
                                                state.items[origin.alloc_idx].undef_loc = self.currentLoc();
                                            }
                                        }
                                    }
                                } else {
                                    const recv_ty = arg_ty.childType(self.zcu);
                                    if (isMultiArrayListStructType(self.zcu, recv_ty)) {
                                        switch (mal_call_kind) {
                                            .alloc_init => {
                                                if (arg_val.origins.count() == 1) {
                                                    const origin = arg_val.origins.first.?;
                                                    if (!origin.has_untracked_offset and !pathHasWildcard(origin.path) and origin.alloc_idx < state.items.len) {
                                                        state.items[origin.alloc_idx].val = try clearMalUnderPath(
                                                            self.arena,
                                                            state.items[origin.alloc_idx].val,
                                                            origin.path,
                                                        );
                                                    }
                                                }
                                            },
                                            .deinit_empty => {
                                                var obuf: [MAX_ORIGINS]PtrOrigin = undefined;
                                                const origins = arg_val.origins.slice(&obuf);
                                                const single = origins.len == 1;
                                                for (origins) |origin| {
                                                    if (origin.alloc_idx >= state.items.len) continue;
                                                    const exact = single and !origin.has_untracked_offset and !pathHasWildcard(origin.path);
                                                    const eff_path = try origin.effectivePath(self.arena);
                                                    state.items[origin.alloc_idx].val = try setMalAtPath(
                                                        self.arena,
                                                        state.items[origin.alloc_idx].val,
                                                        eff_path,
                                                        exact,
                                                    );
                                                    state.items[origin.alloc_idx].undef_loc = self.currentLoc();
                                                }
                                            },
                                            .other => {},
                                        }
                                    } else if (arg_idx == 0 and
                                        isBoundedArrayStructType(self.zcu, recv_ty) and
                                        isBoundedArrayShrinkCall(self.zcu, call.callee))
                                    {
                                        var obuf: [MAX_ORIGINS]PtrOrigin = undefined;
                                        const origins = arg_val.origins.slice(&obuf);
                                        const single = origins.len == 1;
                                        for (origins) |origin| {
                                            if (origin.alloc_idx >= state.items.len) continue;
                                            const exact = single and !origin.has_untracked_offset and !pathHasWildcard(origin.path);
                                            const eff_path = try origin.effectivePath(self.arena);
                                            state.items[origin.alloc_idx].val = try setMalAtPath(
                                                self.arena,
                                                state.items[origin.alloc_idx].val,
                                                eff_path,
                                                exact,
                                            );
                                            state.items[origin.alloc_idx].undef_loc = self.currentLoc();
                                        }
                                    } else if (!is_std_callee and typeMayContainUntrustedZestContainer(self.zcu, recv_ty, 0)) {
                                        const untrusted_val = try self.buildUntrustedTypeVal(recv_ty, true, 0, 0);
                                        if (!isTrivialDefined(untrusted_val)) {
                                            var obuf: [MAX_ORIGINS]PtrOrigin = undefined;
                                            const origins = arg_val.origins.slice(&obuf);
                                            for (origins) |origin| {
                                                if (origin.alloc_idx >= state.items.len) continue;
                                                const eff_path = try origin.effectivePath(self.arena);
                                                state.items[origin.alloc_idx].val = try writeValAtPath(
                                                    self.arena,
                                                    state.items[origin.alloc_idx].val,
                                                    eff_path,
                                                    untrusted_val,
                                                    false,
                                                );
                                                state.items[origin.alloc_idx].undef_loc = self.currentLoc();
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }

                    var ret_val = try self.buildUntrustedTypeVal(ret_ty, !is_out_slice_init, 0, 0);
                    if (is_out_slice_init) {
                        const buf_val = try self.getVal(call.args[0]);
                        if (!buf_val.origins.isEmpty() or buf_val.ptr_taint.mal_bytes or buf_val.ptr_taint.always_uninit) {
                            if (structFieldIndexByName(self.zcu, ret_ty, "buf")) |buf_idx| {
                                ret_val = try putField(self.arena, ret_val, @intCast(buf_idx), .{
                                    .origins = buf_val.origins,
                                    .ptr_taint = .{
                                        .mal_bytes = buf_val.ptr_taint.mal_bytes,
                                        .always_uninit = buf_val.ptr_taint.always_uninit,
                                    },
                                });
                            }
                        }
                    } else if (typeMayContainUntrustedZestContainer(self.zcu, ret_ty, 0)) {
                        ret_val.is_untrusted_container = true;
                    }
                    try self.setInstVal(inst, ret_val);
                },

                // Value consumers (reject direct undefined values)
                .add,
                .add_safe,
                .add_optimized,
                .add_wrap,
                .add_sat,
                .sub,
                .sub_safe,
                .sub_optimized,
                .sub_wrap,
                .sub_sat,
                .mul,
                .mul_safe,
                .mul_optimized,
                .mul_wrap,
                .mul_sat,
                .div_float,
                .div_float_optimized,
                .div_trunc,
                .div_trunc_optimized,
                .div_floor,
                .div_floor_optimized,
                .div_ceil,
                .div_ceil_optimized,
                .div_exact,
                .div_exact_optimized,
                .rem,
                .rem_optimized,
                .mod,
                .mod_optimized,
                .bit_and,
                .bit_or,
                .xor,
                .shr,
                .shr_exact,
                .shl,
                .shl_exact,
                .shl_sat,
                .min,
                .max,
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
                => {
                    try self.checkValueDefined(data.bin_op.lhs, report_errors);
                    try self.checkValueDefined(data.bin_op.rhs, report_errors);
                },
                .bit_cast_safe,
                .int_cast,
                .int_cast_safe,
                .trunc,
                .fptrunc,
                .fpext,
                .not,
                .abs,
                .clz,
                .ctz,
                .popcount,
                .byte_swap,
                .bit_reverse,
                .int_from_float,
                .int_from_float_optimized,
                .int_from_float_safe,
                .int_from_float_optimized_safe,
                .float_from_int,
                .error_cast,
                .unwrap_errunion_err,
                .wrap_errunion_err,
                .union_from_enum,
                .error_set_has_value,
                => {
                    try self.checkValueDefined(data.ty_op.operand, report_errors);
                },
                .array_to_vector => {
                    try self.setInstVal(inst, try self.getVal(data.ty_op.operand));
                },
                .get_union_tag => {
                    const op_val = try self.getVal(data.ty_op.operand);
                    if (report_errors and self.cur_is_zest and op_val.kind == .undef) {
                        return reportError(
                            self.zcu,
                            self.anal_unit,
                            self.resolveLoc(self.currentLoc()),
                            null,
                            "zest.uninit.read: read of undefined value",
                            .{},
                        );
                    }
                },
                .add_with_overflow,
                .sub_with_overflow,
                .mul_with_overflow,
                .shl_with_overflow,
                .cmp_vector,
                .cmp_vector_optimized,
                => {
                    const bin = air.extraData(Air.Bin, data.ty_pl.payload).data;
                    try self.checkValueDefined(bin.lhs, report_errors);
                    try self.checkValueDefined(bin.rhs, report_errors);
                },
                .mul_add => {
                    const bin = air.extraData(Air.Bin, data.pl_op.payload).data;
                    try self.checkValueDefined(data.pl_op.operand, report_errors);
                    try self.checkValueDefined(bin.lhs, report_errors);
                    try self.checkValueDefined(bin.rhs, report_errors);
                },
                .reduce, .reduce_optimized => {
                    try self.checkValueDefined(data.reduce.operand, report_errors);
                },
                .neg,
                .neg_optimized,
                .sqrt,
                .sin,
                .cos,
                .tan,
                .exp,
                .exp2,
                .log,
                .log2,
                .log10,
                .floor,
                .ceil,
                .round,
                .trunc_float,
                .is_null,
                .is_non_null,
                .is_err,
                .is_non_err,
                .is_named_enum_value,
                .tag_name,
                .error_name,
                => {
                    try self.checkValueDefined(data.un_op, report_errors);
                },

                // Control flow
                .block => {
                    const blk = air.unwrapBlock(inst);
                    try self.initBlockResult(inst);
                    _ = try self.analyzeBody(blk.body, state, report_errors);
                    if (!try self.applyBlockResult(inst, state)) {
                        return .terminated;
                    }
                },
                .dbg_inline_block => {
                    const dbg_blk = air.unwrapDbgBlock(inst);
                    const saved_nav = self.cur_nav;
                    const saved_dbg = self.cur_dbg;
                    const saved_is_zest = self.cur_is_zest;
                    const inline_nav = self.zcu.funcInfo(dbg_blk.func).owner_nav;
                    self.cur_nav = inline_nav;
                    self.cur_dbg = null;
                    self.cur_is_zest = self.zcu.fileByIndex(self.zcu.navFileScopeIndex(inline_nav)).isZest();
                    defer {
                        self.cur_nav = saved_nav;
                        self.cur_dbg = saved_dbg;
                        self.cur_is_zest = saved_is_zest;
                    }

                    try self.initBlockResult(inst);
                    const exit = try self.analyzeBody(dbg_blk.body, state, report_errors);
                    if (!try self.applyBlockResult(inst, state) and exit == .terminated) {
                        return .terminated;
                    }
                },
                .@"try", .try_cold => {
                    const tr = air.unwrapTry(inst);
                    try self.checkValueDefined(tr.error_union, report_errors);
                    try self.setInstVal(inst, try self.getVal(tr.error_union));
                    var err_state = try self.cloneState(state);
                    const saved_dbg = self.cur_dbg;
                    _ = try self.analyzeBody(tr.else_body, &err_state, report_errors);
                    self.cur_dbg = saved_dbg;
                },
                .try_ptr, .try_ptr_cold => {
                    const tp = air.unwrapTryPtr(inst);
                    try self.checkValueDefined(tp.error_union_ptr, report_errors);
                    try self.checkRead(state, tp.error_union_ptr, report_errors);
                    try self.setInstVal(inst, try self.derivePtrVal(try self.getVal(tp.error_union_ptr), true, false, true));
                    var err_state = try self.cloneState(state);
                    const saved_dbg = self.cur_dbg;
                    _ = try self.analyzeBody(tp.else_body, &err_state, report_errors);
                    self.cur_dbg = saved_dbg;
                },
                .cond_br => {
                    const cb = air.unwrapCondBr(inst);
                    try self.checkValueDefined(cb.condition, report_errors);
                    const saved_dbg = self.cur_dbg;
                    var then_state = try self.cloneState(state);
                    _ = try self.analyzeBody(cb.then_body, &then_state, report_errors);
                    self.cur_dbg = saved_dbg;
                    _ = try self.analyzeBody(cb.else_body, state, report_errors);
                    return .terminated;
                },
                .switch_br => {
                    const sw = air.unwrapSwitch(inst);
                    try self.checkValueDefined(sw.operand, report_errors);
                    const saved_dbg = self.cur_dbg;
                    var it = sw.iterateCases();
                    while (it.next()) |c| {
                        self.cur_dbg = saved_dbg;
                        var case_state = try self.cloneState(state);
                        _ = try self.analyzeBody(c.body, &case_state, report_errors);
                    }
                    const else_body = it.elseBody();
                    if (else_body.len > 0) {
                        self.cur_dbg = saved_dbg;
                        _ = try self.analyzeBody(else_body, state, report_errors);
                    }
                    return .terminated;
                },
                .loop => {
                    const blk = air.unwrapBlock(inst);
                    try self.analyzeLoop(inst, blk.body, state, report_errors);
                    return .terminated;
                },
                .loop_switch_br => {
                    const sw = air.unwrapSwitch(inst);
                    try self.checkValueDefined(sw.operand, report_errors);
                    var header_state = try self.cloneState(state);
                    const saved_joins = try self.saveBlockJoins();
                    const saved_dbg = self.cur_dbg;
                    var iter: usize = 0;
                    const max_iters: usize = 32;
                    while (iter < max_iters) : (iter += 1) {
                        try self.restoreBlockJoins(saved_joins, true);
                        try self.loop_repeats.put(self.arena, inst, null);
                        var it = sw.iterateCases();
                        while (it.next()) |c| {
                            self.cur_dbg = saved_dbg;
                            var case_state = try self.cloneState(&header_state);
                            _ = try self.analyzeBody(c.body, &case_state, false);
                        }
                        const else_body = it.elseBody();
                        if (else_body.len > 0) {
                            self.cur_dbg = saved_dbg;
                            var else_state = try self.cloneState(&header_state);
                            _ = try self.analyzeBody(else_body, &else_state, false);
                        }
                        const repeat_opt = self.loop_repeats.fetchRemove(inst).?.value;
                        if (repeat_opt) |repeat_state| {
                            if (!try joinInto(self.arena, &header_state, &repeat_state)) break;
                            if (iter + 1 == max_iters) {
                                try widenChanged(self.arena, &header_state, &repeat_state);
                            }
                        } else break;
                    }
                    try self.restoreBlockJoins(saved_joins, false);
                    try self.loop_repeats.put(self.arena, inst, null);
                    var it = sw.iterateCases();
                    while (it.next()) |c| {
                        self.cur_dbg = saved_dbg;
                        var case_state = try self.cloneState(&header_state);
                        _ = try self.analyzeBody(c.body, &case_state, report_errors);
                    }
                    const else_body = it.elseBody();
                    if (else_body.len > 0) {
                        self.cur_dbg = saved_dbg;
                        _ = try self.analyzeBody(else_body, &header_state, report_errors);
                    }
                    _ = self.loop_repeats.fetchRemove(inst);
                    return .terminated;
                },
                .br => {
                    try self.mergeBlockJoin(data.br.block_inst, state, data.br.operand);
                    return .terminated;
                },
                .repeat => {
                    try self.mergeLoopRepeat(data.repeat.loop_inst, state);
                    return .terminated;
                },
                .switch_dispatch => {
                    try self.checkValueDefined(data.br.operand, report_errors);
                    try self.mergeLoopRepeat(data.br.block_inst, state);
                    return .terminated;
                },
                .ret, .ret_safe => {
                    try self.checkValueDefined(data.un_op, report_errors);
                    return .terminated;
                },
                .unreach, .trap => {
                    return .terminated;
                },

                else => {},
            }
        }
        return .fallthrough;
    }
};

/// Runs Zest safety analysis passes on a single function's AIR.
pub fn checkFunc(
    pt: Zcu.PerThread,
    func_index: InternPool.Index,
    air: *const Air,
) Zcu.SemaError!void {
    const zcu = pt.zcu;
    const anal_unit = InternPool.AnalUnit.wrap(.{ .func = func_index });
    if (zcu.failed_analysis.contains(anal_unit)) return;
    const owner_nav = zcu.funcInfo(func_index).owner_nav;
    const tags = air.instructions.items(.tag);
    log.debug("checkFunc {f} ({d} air insts)", .{ zcu.fmtAnalUnit(anal_unit), tags.len });

    {
        var arena_impl: std.heap.ArenaAllocator = .init(zcu.gpa);
        defer arena_impl.deinit();

        var checker: UninitChecker = .{
            .arena = arena_impl.allocator(),
            .zcu = zcu,
            .air = air,
            .anal_unit = anal_unit,
            .cur_nav = owner_nav,
            .cur_is_zest = zcu.fileByIndex(zcu.navFileScopeIndex(owner_nav)).isZest(),
        };
        var state = try checker.prePopulateAllocs();
        _ = try checker.analyzeBody(air.getMainBody(), &state, true);
    }

    try ZestEscapeAlias.checkFunc(zcu, func_index, air, anal_unit);
    try ZestAffine.checkFunc(zcu, func_index, air, anal_unit);
    if (zcu.failed_analysis.contains(anal_unit)) return;
    try ZestRace.checkFunc(zcu, func_index, air, anal_unit);
}

pub const RenderJsonError = std.zig.ErrorBundle.RenderToStderrError || Io.Writer.Error;

/// Renders an `ErrorBundle` to stderr as JSON.
pub fn renderErrorBundleJson(eb: std.zig.ErrorBundle, io: Io) RenderJsonError!void {
    var buffer: [1024]u8 = undefined;
    const stderr = try io.lockStderr(&buffer, .no_color);
    defer io.unlockStderr();
    const w = &stderr.file_writer.interface;
    writeErrorBundleJson(eb, w) catch |err| switch (err) {
        error.WriteFailed => return stderr.file_writer.err orelse error.WriteFailed,
    };
    w.flush() catch |err| switch (err) {
        error.WriteFailed => return stderr.file_writer.err orelse error.WriteFailed,
    };
}

fn writeErrorBundleJson(eb: std.zig.ErrorBundle, w: *Io.Writer) Io.Writer.Error!void {
    var jw: std.json.Stringify = .{ .writer = w, .options = .{} };
    try jw.beginObject();
    try jw.objectField("diagnostics");
    try jw.beginArray();

    const msgs: []const std.zig.ErrorBundle.MessageIndex = if (eb.extra.len == 0) &.{} else eb.getMessages();
    for (msgs) |msg_idx| {
        const err_msg = eb.getErrorMessage(msg_idx);
        try jw.beginObject();
        try jw.objectField("severity");
        try jw.write("error");
        try jw.objectField("message");
        try jw.write(eb.nullTerminatedString(err_msg.msg));
        if (err_msg.count > 1) {
            try jw.objectField("count");
            try jw.write(err_msg.count);
        }
        try writeJsonLocation(eb, &jw, err_msg.src_loc);
        try jw.objectField("notes");
        try writeJsonNotes(eb, &jw, eb.getNotes(msg_idx));
        try jw.endObject();
    }

    try jw.endArray();
    if (eb.extra.len > 0) {
        const log_text = eb.getCompileLogOutput();
        if (log_text.len > 0) {
            try jw.objectField("compile_log");
            try jw.write(log_text);
        }
    }
    try jw.endObject();
    try w.writeByte('\n');
}

fn writeJsonNotes(
    eb: std.zig.ErrorBundle,
    jw: *std.json.Stringify,
    notes: []const std.zig.ErrorBundle.MessageIndex,
) Io.Writer.Error!void {
    try jw.beginArray();
    for (notes) |note_idx| {
        const note = eb.getErrorMessage(note_idx);
        try jw.beginObject();
        try jw.objectField("message");
        try jw.write(eb.nullTerminatedString(note.msg));
        if (note.count > 1) {
            try jw.objectField("count");
            try jw.write(note.count);
        }
        try writeJsonLocation(eb, jw, note.src_loc);
        const nested_notes = eb.getNotes(note_idx);
        if (nested_notes.len > 0) {
            try jw.objectField("notes");
            try writeJsonNotes(eb, jw, nested_notes);
        }
        try jw.endObject();
    }
    try jw.endArray();
}

fn writeJsonLocation(
    eb: std.zig.ErrorBundle,
    jw: *std.json.Stringify,
    src_loc: std.zig.ErrorBundle.SourceLocationIndex,
) Io.Writer.Error!void {
    if (src_loc != .none) {
        const src = eb.getSourceLocation(src_loc);
        try jw.objectField("file");
        try jw.write(eb.nullTerminatedString(src.src_path));
        try jw.objectField("line");
        try jw.write(@as(u64, src.line) + 1);
        try jw.objectField("column");
        try jw.write(@as(u64, src.column) + 1);
    } else {
        try jw.objectField("file");
        try jw.write(@as(?[]const u8, null));
        try jw.objectField("line");
        try jw.write(@as(?u64, null));
        try jw.objectField("column");
        try jw.write(@as(?u64, null));
    }
}
