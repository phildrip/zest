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
const ZestCommon = @import("zest_common.zig");
const ZestCore = @import("zest_core.zig");

const Note = ZestCommon.Note;
const reportError = ZestCommon.reportError;
const reportErrorWithNotes = ZestCommon.reportErrorWithNotes;

/// Returns `"in .zest files"` for `.zest` sources and `"in Core Zest"` when checking
/// `.zig` sources under `-fzest`, so diagnostics never misreport a `.zig` file as `.zest`.
fn zestContextPhrase(file: *const Zcu.File) []const u8 {
    return if (std.mem.endsWith(u8, file.path.sub_path, ".zest")) "in .zest files" else "in Core Zest";
}

// ---------------------------------------------------------------------------
// Pass 1: Sema-level raw unsafe checks (active for `.zest` files and `-fzest`)
// ---------------------------------------------------------------------------

pub fn checkPtrCastFlags(
    sema: *Sema,
    block: *Sema.Block,
    src: Zcu.LazySrcLoc,
    flags: Zir.Inst.FullPtrCastFlags,
) Zcu.CompileError!void {
    const file = block.getFileScope(sema.pt.zcu);
    if (!file.isZest()) return;
    const ctx = zestContextPhrase(file);
    if (flags.ptr_cast) {
        return sema.fail(block, src, "zest.raw.ptr_cast: @ptrCast is forbidden {s}", .{ctx});
    }
    if (flags.align_cast) {
        return sema.fail(block, src, "zest.raw.align_cast: @alignCast is forbidden {s}", .{ctx});
    }
    if (flags.const_cast) {
        return sema.fail(block, src, "zest.raw.const_cast: @constCast is forbidden {s}", .{ctx});
    }
    if (flags.volatile_cast) {
        return sema.fail(block, src, "zest.raw.volatile_cast: @volatileCast is forbidden {s}", .{ctx});
    }
    if (flags.addrspace_cast) {
        return sema.fail(block, src, "zest.raw.addrspace_cast: @addrSpaceCast is forbidden {s}", .{ctx});
    }
}

pub fn checkSetRuntimeSafetyFalse(
    sema: *Sema,
    block: *Sema.Block,
    src: Zcu.LazySrcLoc,
) Zcu.CompileError!void {
    const file = block.getFileScope(sema.pt.zcu);
    if (!file.isZest()) return;
    return sema.fail(
        block,
        src,
        "zest.raw.runtime_safety_off: @setRuntimeSafety(false) is forbidden {s}",
        .{zestContextPhrase(file)},
    );
}

pub fn checkFieldParentPtr(
    sema: *Sema,
    block: *Sema.Block,
    src: Zcu.LazySrcLoc,
) Zcu.CompileError!void {
    const file = block.getFileScope(sema.pt.zcu);
    if (!file.isZest()) return;
    return sema.fail(
        block,
        src,
        "zest.raw.field_parent_ptr: @fieldParentPtr is forbidden {s}",
        .{zestContextPhrase(file)},
    );
}

pub fn checkPtrFromInt(
    sema: *Sema,
    block: *Sema.Block,
    src: Zcu.LazySrcLoc,
) Zcu.CompileError!void {
    const file = block.getFileScope(sema.pt.zcu);
    if (!file.isZest()) return;
    return sema.fail(block, src, "zest.raw.ptr_from_int: @ptrFromInt is forbidden {s}", .{zestContextPhrase(file)});
}

pub fn checkIntFromPtr(
    sema: *Sema,
    block: *Sema.Block,
    src: Zcu.LazySrcLoc,
) Zcu.CompileError!void {
    const file = block.getFileScope(sema.pt.zcu);
    if (!file.isZest()) return;
    return sema.fail(block, src, "zest.raw.int_from_ptr: @intFromPtr is forbidden {s}", .{zestContextPhrase(file)});
}

pub fn checkInlineAsm(
    sema: *Sema,
    block: *Sema.Block,
    src: Zcu.LazySrcLoc,
) Zcu.CompileError!void {
    const file = block.getFileScope(sema.pt.zcu);
    if (!file.isZest()) return;
    return sema.fail(block, src, "zest.raw.inline_asm: inline assembly is forbidden {s}", .{zestContextPhrase(file)});
}

pub fn checkPtrSize(
    sema: *Sema,
    block: *Sema.Block,
    src: Zcu.LazySrcLoc,
    size: std.lang.Type.Pointer.Size,
) Zcu.CompileError!void {
    const file = block.getFileScope(sema.pt.zcu);
    if (!file.isZest()) return;
    const ctx = zestContextPhrase(file);
    switch (size) {
        .one, .slice => {},
        .many => return sema.fail(
            block,
            src,
            "zest.raw.many_ptr: unbounded many-item pointer '[*]T' is forbidden {s}; use a slice '[]T'",
            .{ctx},
        ),
        .c => return sema.fail(
            block,
            src,
            "zest.raw.c_ptr: C pointer '[*c]T' is forbidden {s}",
            .{ctx},
        ),
    }
}

pub fn checkExtern(
    sema: *Sema,
    block: *Sema.Block,
    src: Zcu.LazySrcLoc,
) Zcu.CompileError!void {
    const file = block.getFileScope(sema.pt.zcu);
    if (!file.isZest()) return;
    if (std.mem.endsWith(u8, file.path.sub_path, ".zest")) {
        return sema.fail(
            block,
            src,
            "zest.raw.extern_ffi: extern FFI declarations belong in .zig substrate modules, not .zest",
            .{},
        );
    }
    return sema.fail(
        block,
        src,
        "zest.raw.extern_ffi: extern FFI declarations are forbidden in Core Zest (isolate FFI in a non-Zest .zig substrate module)",
        .{},
    );
}

pub fn checkBareUnion(
    sema: *Sema,
    block: *Sema.Block,
    src: Zcu.LazySrcLoc,
) Zcu.CompileError!void {
    _ = sema;
    _ = block;
    _ = src;
    // Handled by ZestCore (allows packed unions of pure value types, forbids untagged bare unions).
}

pub fn checkPtrAllowZero(
    sema: *Sema,
    block: *Sema.Block,
    src: Zcu.LazySrcLoc,
    is_allowzero: bool,
) Zcu.CompileError!void {
    if (!is_allowzero) return;
    const file = block.getFileScope(sema.pt.zcu);
    if (!file.isZest()) return;
    return sema.fail(
        block,
        src,
        "zest.raw.ptr_cast: allowzero pointers are forbidden {s}",
        .{zestContextPhrase(file)},
    );
}

pub fn ipValContainsUndef(zcu: *const Zcu, idx: InternPool.Index, depth: u8) bool {
    if (depth >= 32) return false;
    const ip = &zcu.intern_pool;
    if (ip.isUndef(idx)) return true;
    return switch (ip.indexToKey(idx)) {
        .aggregate => |agg| switch (agg.storage) {
            .bytes => false,
            .repeated_elem => |elem| ipValContainsUndef(zcu, elem, depth + 1),
            .elems => |elems| blk: {
                for (elems) |elem| {
                    if (ipValContainsUndef(zcu, elem, depth + 1)) break :blk true;
                }
                break :blk false;
            },
        },
        .un => |un| un.tag != .none and ipValContainsUndef(zcu, un.val, depth + 1),
        .opt => |opt| opt.val != .none and ipValContainsUndef(zcu, opt.val, depth + 1),
        .error_union => |eu| switch (eu.val) {
            .payload => |p| ipValContainsUndef(zcu, p, depth + 1),
            .err_name => false,
        },
        else => false,
    };
}

/// Returns true if `ty` is or recursively contains a `.@"packed"` struct or union.
pub fn typeContainsPacked(zcu: *Zcu, ty: Type, depth: u8) bool {
    if (depth >= 16 or ZestCommon.isPoisonOrNone(ty)) return false;
    const ip = &zcu.intern_pool;
    return switch (ty.zigTypeTag(zcu)) {
        .@"struct" => blk: {
            if (ty.isTuple(zcu)) {
                for (ip.indexToKey(ty.toIntern()).tuple_type.types.get(ip)) |fty_ip| {
                    if (fty_ip != .none and typeContainsPacked(zcu, .fromInterned(fty_ip), depth + 1)) break :blk true;
                }
                break :blk false;
            }
            if (ip.indexToKey(ty.toIntern()) != .struct_type) break :blk false;
            const st = ip.loadStructType(ty.toIntern());
            if (st.layout == .@"packed") break :blk true;
            if (!st.want_layout) break :blk false;
            for (st.field_types.get(ip)) |fty_ip| {
                if (fty_ip != .none and typeContainsPacked(zcu, .fromInterned(fty_ip), depth + 1)) break :blk true;
            }
            break :blk false;
        },
        .@"union" => blk: {
            if (ip.indexToKey(ty.toIntern()) != .union_type) break :blk false;
            const un = ip.loadUnionType(ty.toIntern());
            if (un.layout == .@"packed") break :blk true;
            if (!un.want_layout) break :blk false;
            for (un.field_types.get(ip)) |fty_ip| {
                if (fty_ip != .none and typeContainsPacked(zcu, .fromInterned(fty_ip), depth + 1)) break :blk true;
            }
            break :blk false;
        },
        .array, .vector => typeContainsPacked(zcu, ty.childType(zcu), depth + 1),
        .optional => typeContainsPacked(zcu, ty.optionalChild(zcu), depth + 1),
        .error_union => typeContainsPacked(zcu, ty.errorUnionPayload(zcu), depth + 1),
        else => false,
    };
}

/// Returns true if `ty` can reach any `allowzero` pointer through pointers, optionals,
/// error unions, arrays, vectors, structs, tuples, or unions.
///
/// Why: `.zest` / `-fzest` code forbids `allowzero` pointers, including inside nested
/// fields or pointees. Previously this walked recursively with `depth < 32` and no visited
/// set, which exploded exponentially (`O(b^d)`) on cyclic mutually-recursive pointer graphs
/// such as `std.Build` / `std.Build.Step`.
///
/// How: Uses iterative `ZestCommon.TypeGraphWalker` DFS so every reachable compound/pointer
/// `InternPool.Index` is expanded at most once (`O(V + E)`), with a fast scalar pre-check
/// that avoids touching the walker on primitive types and skips scalar fields before push.
/// Propagates `Allocator.Error` on spill OOM rather than failing open so security checks
/// are never silently skipped under memory pressure.
pub fn typeContainsAllowZeroPtr(zcu: *Zcu, ty: Type) Allocator.Error!bool {
    if (!isTraversableType(zcu, ty)) return false;
    const ip = &zcu.intern_pool;
    const gpa = zcu.gpa;
    var walker: ZestCommon.TypeGraphWalker = .{};
    defer walker.deinit(gpa);
    try walker.push(gpa, ty.toIntern());

    while (walker.pop()) |cur_ip| {
        const cur: Type = .fromInterned(cur_ip);
        if (ZestCommon.isPoisonOrNone(cur)) continue;
        switch (cur.zigTypeTag(zcu)) {
            .pointer => {
                const pinfo = cur.ptrInfo(zcu);
                if (pinfo.flags.is_allowzero) return true;
                const child = cur.childType(zcu);
                if (!isTraversableType(zcu, child)) continue;
                try walker.push(gpa, child.toIntern());
            },
            .optional => {
                const child = cur.optionalChild(zcu);
                if (isTraversableType(zcu, child)) try walker.push(gpa, child.toIntern());
            },
            .error_union => {
                const payload = cur.errorUnionPayload(zcu);
                if (isTraversableType(zcu, payload)) try walker.push(gpa, payload.toIntern());
            },
            .array, .vector => {
                const child = cur.childType(zcu);
                if (isTraversableType(zcu, child)) try walker.push(gpa, child.toIntern());
            },
            .@"struct" => {
                if (cur.isTuple(zcu)) {
                    const tuple = ip.indexToKey(cur_ip).tuple_type;
                    for (tuple.types.get(ip)) |fty_ip| {
                        if (fty_ip == .none) continue;
                        if (isTraversableType(zcu, .fromInterned(fty_ip))) {
                            try walker.push(gpa, fty_ip);
                        }
                    }
                    continue;
                }
                if (ip.indexToKey(cur_ip) != .struct_type) continue;
                const st = ip.loadStructType(cur_ip);
                if (!st.want_layout) continue;
                for (st.field_types.get(ip)) |fty_ip| {
                    if (fty_ip == .none) continue;
                    if (isTraversableType(zcu, .fromInterned(fty_ip))) {
                        try walker.push(gpa, fty_ip);
                    }
                }
            },
            .@"union" => {
                if (ip.indexToKey(cur_ip) != .union_type) continue;
                const un = ip.loadUnionType(cur_ip);
                if (!un.want_layout) continue;
                for (un.field_types.get(ip)) |fty_ip| {
                    if (fty_ip == .none) continue;
                    if (isTraversableType(zcu, .fromInterned(fty_ip))) {
                        try walker.push(gpa, fty_ip);
                    }
                }
            },
            else => {},
        }
    }
    return false;
}

/// Returns true iff `ty` is a non-poison compound or pointer type that can contain nested
/// child types (pointers, optionals, error unions, arrays, vectors, structs, unions).
/// Used to keep leaf scalars (`u8`, `u32`, `bool`, `void`, `fn`, `opaque`, enums) out of
/// `TypeGraphWalker`'s inline stack buffer so small structs never spill to the heap.
fn isTraversableType(zcu: *const Zcu, ty: Type) bool {
    if (ZestCommon.isPoisonOrNone(ty)) return false;
    return switch (ty.zigTypeTag(zcu)) {
        .pointer, .optional, .error_union, .array, .vector, .@"struct", .@"union" => true,
        else => false,
    };
}

pub fn checkTypeAllowZero(
    sema: *Sema,
    block: *Sema.Block,
    src: Zcu.LazySrcLoc,
    ty: Type,
) Zcu.CompileError!void {
    const zcu = sema.pt.zcu;
    const file = block.getFileScope(zcu);
    if (!file.isZest()) return;
    if (try typeContainsAllowZeroPtr(zcu, ty)) {
        return sema.fail(
            block,
            src,
            "zest.raw.ptr_cast: allowzero pointers are forbidden {s}",
            .{zestContextPhrase(file)},
        );
    }
}

pub fn checkComptimeBitCast(
    sema: *Sema,
    block: *Sema.Block,
    src: Zcu.LazySrcLoc,
    operand_val: Value,
) Zcu.CompileError!void {
    const zcu = sema.pt.zcu;
    const owner_is_zest = switch (sema.owner.unwrap()) {
        .func => |f| zcu.fileByIndex(zcu.navFileScopeIndex(zcu.funcInfo(f).owner_nav)).isZest(),
        else => block.getFileScope(zcu).isZest(),
    };
    if (!owner_is_zest) return;
    if (ipValContainsUndef(zcu, operand_val.toIntern(), 0)) {
        return sema.fail(
            block,
            src,
            "zest.uninit.read: @bitCast of undefined or partially undefined value",
            .{},
        );
    }
}

const PodCheckResult = enum {
    ok,
    has_padding,
    non_pod,
};

fn classifyPackedPodType(
    sema: *Sema,
    call_src: Zcu.LazySrcLoc,
    ty: Type,
    depth: u8,
) Zcu.CompileError!PodCheckResult {
    if (depth >= 32) return .non_pod;
    if (ZestCommon.isPoisonOrNone(ty)) return .non_pod;
    const zcu = sema.pt.zcu;
    const ip = &zcu.intern_pool;
    switch (ty.zigTypeTag(zcu)) {
        .int => {
            if (ty.bitSize(zcu) == 0) return .has_padding;
            return .ok;
        },
        .float => {
            const bits = ty.bitSize(zcu);
            const abi_bits = ty.abiSize(zcu) * 8;
            if (bits == 0 or bits != abi_bits) return .has_padding;
            return .ok;
        },
        .@"struct" => {
            if (ty.isTuple(zcu)) return .non_pod;
            try sema.ensureLayoutResolved(ty, call_src, .init);
            if (ip.indexToKey(ty.toIntern()) != .struct_type) return .non_pod;
            const st = ip.loadStructType(ty.toIntern());
            if (!st.want_layout or st.layout != .@"packed") return .non_pod;
            const total_bits = ty.bitSize(zcu);
            if (total_bits == 0) return .has_padding;
            var sum_bits: u64 = 0;
            for (st.field_types.get(ip)) |fty_ip| {
                if (fty_ip == .none) return .non_pod;
                const fty: Type = .fromInterned(fty_ip);
                if (fty.comptimeOnly(zcu) or !fty.hasRuntimeBits(zcu)) continue;
                const fres = try classifyPackedPodType(sema, call_src, fty, depth + 1);
                if (fres != .ok) return fres;
                sum_bits += fty.bitSize(zcu);
            }
            if (sum_bits != total_bits) return .has_padding;
            return .ok;
        },
        else => return .non_pod,
    }
}

fn classifyZestPodType(
    sema: *Sema,
    call_src: Zcu.LazySrcLoc,
    ty: Type,
    depth: u8,
) Zcu.CompileError!PodCheckResult {
    if (depth >= 32) return .non_pod;
    if (ZestCommon.isPoisonOrNone(ty)) return .non_pod;
    const zcu = sema.pt.zcu;
    const ip = &zcu.intern_pool;
    switch (ty.zigTypeTag(zcu)) {
        .int => {
            const bits = ty.bitSize(zcu);
            const abi_bits = ty.abiSize(zcu) * 8;
            if (bits == 0 or bits % 8 != 0 or bits != abi_bits) return .has_padding;
            return .ok;
        },
        .float => {
            const bits = ty.bitSize(zcu);
            const abi_bits = ty.abiSize(zcu) * 8;
            if (bits == 0 or bits != abi_bits) return .has_padding;
            return .ok;
        },
        .array => {
            if (ty.sentinel(zcu) != null) return .non_pod;
            const elem_ty = ty.childType(zcu);
            const elem_res = try classifyZestPodType(sema, call_src, elem_ty, depth + 1);
            if (elem_res != .ok) return elem_res;
            const arr_len = ty.arrayLen(zcu);
            if (arr_len > 0 and elem_ty.hasRuntimeBits(zcu)) {
                if (ty.abiSize(zcu) != arr_len * elem_ty.abiSize(zcu)) return .has_padding;
            }
            return .ok;
        },
        .vector => {
            const elem_ty = ty.childType(zcu);
            const elem_res = try classifyZestPodType(sema, call_src, elem_ty, depth + 1);
            if (elem_res != .ok) return elem_res;
            const vlen = ty.vectorLen(zcu);
            if (ty.abiSize(zcu) * 8 != vlen * elem_ty.bitSize(zcu)) return .has_padding;
            return .ok;
        },
        .@"struct" => {
            if (ty.isTuple(zcu)) return .non_pod;
            try sema.ensureLayoutResolved(ty, call_src, .init);
            if (ip.indexToKey(ty.toIntern()) != .struct_type) return .non_pod;
            const st = ip.loadStructType(ty.toIntern());
            if (!st.want_layout) return .non_pod;
            if (st.layout == .@"packed") {
                const total_bits = ty.bitSize(zcu);
                const abi_bits = ty.abiSize(zcu) * 8;
                if (total_bits == 0 or total_bits != abi_bits) return .has_padding;
                return classifyPackedPodType(sema, call_src, ty, depth);
            }
            var sum_size: u64 = 0;
            var has_non_pod = false;
            var has_padding = false;
            for (st.field_types.get(ip)) |fty_ip| {
                if (fty_ip == .none) return .non_pod;
                const fty: Type = .fromInterned(fty_ip);
                if (fty.comptimeOnly(zcu) or !fty.hasRuntimeBits(zcu)) continue;
                switch (try classifyZestPodType(sema, call_src, fty, depth + 1)) {
                    .ok => {},
                    .has_padding => has_padding = true,
                    .non_pod => has_non_pod = true,
                }
                sum_size += fty.abiSize(zcu);
            }
            if (ty.abiSize(zcu) != sum_size or has_padding) return .has_padding;
            if (has_non_pod or st.layout != .@"extern") return .non_pod;
            return .ok;
        },
        .void => return .ok,
        else => return .non_pod,
    }
}

pub fn checkCallRaw(
    sema: *Sema,
    block: *Sema.Block,
    call_src: Zcu.LazySrcLoc,
    func_val: Value,
    arg0_ty: ?Type,
    ret_ty: Type,
) Zcu.CompileError!void {
    const zcu = sema.pt.zcu;
    if (!block.getFileScope(zcu).isZest()) return;
    const ip = &zcu.intern_pool;
    if (ip.indexToKey(func_val.toIntern()) != .func) return;
    const f = ip.indexToKey(func_val.toIntern()).func;
    const orig_nav = if (f.generic_owner != .none) ip.funcDeclInfo(f.generic_owner).owner_nav else f.owner_nav;
    if (!ZestCommon.isStdModNav(zcu, orig_nav)) return;
    const fqn = ip.getNav(orig_nav).fqn.toSlice(ip);

    const CheckTarget = struct {
        ty: Type,
        allow_padding_uninit_err: bool,
        fn_label: []const u8,
    };
    const target: CheckTarget = if (std.mem.eql(u8, fqn, "mem.bytesToValue"))
        .{ .ty = ret_ty, .allow_padding_uninit_err = false, .fn_label = "std.mem.bytesToValue" }
    else if (std.mem.eql(u8, fqn, "mem.bytesAsValue")) blk: {
        if (ZestCommon.isPoisonOrNone(ret_ty) or ret_ty.zigTypeTag(zcu) != .pointer) return;
        break :blk .{ .ty = ret_ty.childType(zcu), .allow_padding_uninit_err = false, .fn_label = "std.mem.bytesAsValue" };
    } else if (std.mem.eql(u8, fqn, "mem.bytesAsSlice")) blk: {
        if (ZestCommon.isPoisonOrNone(ret_ty) or ret_ty.zigTypeTag(zcu) != .pointer) return;
        break :blk .{ .ty = ret_ty.childType(zcu), .allow_padding_uninit_err = false, .fn_label = "std.mem.bytesAsSlice" };
    } else if (std.mem.eql(u8, fqn, "mem.asBytes")) blk: {
        const ptr_ty = arg0_ty orelse return;
        if (ZestCommon.isPoisonOrNone(ptr_ty) or ptr_ty.zigTypeTag(zcu) != .pointer) return;
        break :blk .{ .ty = ptr_ty.childType(zcu), .allow_padding_uninit_err = true, .fn_label = "std.mem.asBytes" };
    } else if (std.mem.eql(u8, fqn, "mem.sliceAsBytes")) blk: {
        const slice_ty = arg0_ty orelse return;
        if (ZestCommon.isPoisonOrNone(slice_ty) or slice_ty.zigTypeTag(zcu) != .pointer) return;
        break :blk .{ .ty = slice_ty.childType(zcu), .allow_padding_uninit_err = true, .fn_label = "std.mem.sliceAsBytes" };
    } else if (std.mem.eql(u8, fqn, "mem.toBytes")) blk: {
        const val_ty = arg0_ty orelse return;
        break :blk .{ .ty = val_ty, .allow_padding_uninit_err = true, .fn_label = "std.mem.toBytes" };
    } else if (std.mem.eql(u8, fqn, "mem.zeroes"))
        .{ .ty = ret_ty, .allow_padding_uninit_err = false, .fn_label = "std.mem.zeroes" }
    else if (std.mem.eql(u8, fqn, "mem.zeroInit"))
        .{ .ty = ret_ty, .allow_padding_uninit_err = false, .fn_label = "std.mem.zeroInit" }
    else
        return;

    if (try typeContainsAllowZeroPtr(zcu, target.ty)) {
        return sema.fail(
            block,
            call_src,
            "zest.raw.ptr_cast: allowzero pointers are forbidden {s}",
            .{zestContextPhrase(block.getFileScope(zcu))},
        );
    }

    if (try ZestCommon.typeContainsGpuGlobalSlice(target.ty, zcu)) {
        return sema.fail(
            block,
            call_src,
            "zest.raw.ptr_cast: {s} cannot construct or inspect GPU GlobalSlice capabilities '{f}' {s}",
            .{ target.fn_label, target.ty.fmt(zcu), zestContextPhrase(block.getFileScope(zcu)) },
        );
    }

    switch (try classifyZestPodType(sema, call_src, target.ty, 0)) {
        .ok => {},
        .has_padding => {
            if (target.allow_padding_uninit_err) {
                return sema.fail(
                    block,
                    call_src,
                    "zest.uninit.read: {s} on type '{f}' with implicit padding bytes exposes uninitialized memory",
                    .{ target.fn_label, target.ty.fmt(zcu) },
                );
            }
            return sema.fail(
                block,
                call_src,
                "zest.raw.ptr_cast: {s} requires a POD type without padding; '{f}' has implicit padding",
                .{ target.fn_label, target.ty.fmt(zcu) },
            );
        },
        .non_pod => {
            return sema.fail(
                block,
                call_src,
                "zest.raw.ptr_cast: {s} requires a POD type without pointers, unions, optionals, bools, or enums; '{f}' is not POD",
                .{ target.fn_label, target.ty.fmt(zcu) },
            );
        },
    }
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

const DbgLoc = ZestCommon.DbgLoc;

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

const OriginList = struct {
    items: []const PtrOrigin = &.{},

    fn single(arena: Allocator, o: PtrOrigin) Allocator.Error!OriginList {
        const buf = try arena.alloc(PtrOrigin, 1);
        buf[0] = o;
        return .{ .items = buf };
    }

    fn isEmpty(self: OriginList) bool {
        return self.items.len == 0;
    }

    fn count(self: OriginList) usize {
        return self.items.len;
    }

    fn slice(self: OriginList) []const PtrOrigin {
        return self.items;
    }

    fn contains(self: OriginList, o: PtrOrigin) bool {
        for (self.items) |r| {
            if (originEql(r, o)) return true;
        }
        return false;
    }

    fn eql(a: OriginList, b: OriginList) bool {
        if (a.items.len != b.items.len) return false;
        for (a.items) |ai| {
            if (!b.contains(ai)) return false;
        }
        return true;
    }

    fn fromSlice(arena: Allocator, raw_items: []const PtrOrigin) Allocator.Error!OriginList {
        if (raw_items.len == 0) return .{};
        var dedup: std.ArrayList(PtrOrigin) = .empty;
        for (raw_items) |item| {
            var dup = false;
            for (dedup.items) |ex| {
                if (originEql(ex, item)) {
                    dup = true;
                    break;
                }
            }
            if (!dup) {
                try dedup.append(arena, item);
            }
        }
        return .{ .items = dedup.items };
    }

    fn join(arena: Allocator, a: OriginList, b: OriginList) Allocator.Error!OriginList {
        if (a.isEmpty()) return b;
        if (b.isEmpty()) return a;
        if (a.eql(b)) return a;
        var buf: std.ArrayList(PtrOrigin) = .empty;
        try buf.appendSlice(arena, a.items);
        for (b.items) |bo| {
            var dup = false;
            for (buf.items) |ex| {
                if (originEql(ex, bo)) {
                    dup = true;
                    break;
                }
            }
            if (!dup) {
                try buf.append(arena, bo);
            }
        }
        return .{ .items = buf.items };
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
    is_global_nav: bool = false,
    is_heap_alloc: bool = false,
    ty: ?Type = null,
    var_name: ?[:0]const u8,
    undef_loc: ?DbgLoc,
    const_int: ?u64 = null,
    /// If non-null, identifies the `std.Io.Reader.readSliceShort` call that most recently
    /// populated a prefix of this slot without a subsequent non-defined overwrite.
    /// Forms a height-2 flat lattice (`some(call_inst)` -> `null`) so loop joins always converge.
    short_read_call: ?Air.Inst.Index = null,
    /// If non-null, identifies the `std.Io.Reader.readSliceAll` / `readSliceEndian` call
    /// whose deferred success-branch promotion is still valid for this slot. Cleared on any
    /// non-defined write (`buf = undefined`) so a stale error union cannot resurrect `undefined`.
    ok_out_call: ?Air.Inst.Index = null,
    val: AbsVal = .{},
    rls_entries: []const RlsEntry = &.{},
};

/// Single-origin destination buffer written by a `std.Io.Reader.readSliceShort` call,
/// paired with the call instruction so `buf[0..n]` using the returned length `n` is
/// proven initialized iff `buf` has not been overwritten with undefined memory since.
const ShortReadBuf = struct {
    call_inst: Air.Inst.Index,
    origin: PtrOrigin,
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

const SavedRlsOrigin = struct {
    alloc_idx: u32,
    is_partial: bool,
    path: []const ?u32,
    pre_state: InitState,
    pre_val: AbsVal,
    pre_undef_loc: ?DbgLoc,
};

const PendingRlsTarget = struct {
    root: Air.Inst.Ref,
    path: []const ?u32,
    ty: Type,
    val: AbsVal,
    undef_loc: DbgLoc,
    saved_origins: []const SavedRlsOrigin = &.{},
};

const StateVec = struct {
    slots: std.ArrayList(AllocSlot) = .empty,
    pending_rls: []const PendingRlsTarget = &.{},
};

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

/// Structural equality for `AbsVal`, short-circuiting on pointer identity for both
/// shared `deref` DAG nodes and immutable `fields` slices so repeated loop-fixpoint
/// comparisons on memoized untrusted-container DAGs stay `O(1)` instead of `O(b^4)`.
fn valEql(a: AbsVal, b: AbsVal) bool {
    if (a.kind != b.kind) return false;
    if (a.mal_bytes_undef != b.mal_bytes_undef) return false;
    if (a.is_untrusted_container != b.is_untrusted_container) return false;
    if (a.ptr_taint != b.ptr_taint) return false;
    if (!a.origins.eql(b.origins)) return false;
    if ((a.deref == null) != (b.deref == null)) return false;
    if (a.deref) |ad| {
        const bd = b.deref.?;
        if (ad != bd and !valEql(ad.*, bd.*)) return false;
    }
    if (a.fields.len != b.fields.len) return false;
    if (a.fields.ptr != b.fields.ptr) {
        for (a.fields, b.fields) |af, bf| {
            if (af.index != bf.index or !valEql(af.val, bf.val)) return false;
        }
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

/// Lattice join of two immutable `AbsVal` trees.
///
/// Why/How: Short-circuits on pointer identity both at the node level (identical `fields`
/// slice and `deref` pointer with matching scalar metadata) and at `joined_deref`
/// (`ad == bd`). Paired with `UninitChecker.untrusted_ptr_memo`, joining shared `deref`
/// DAGs across multiple calls or loop fixpoint iterations stays `O(1)` rather than
/// unsharing into an `O(b^4)` tree.
fn joinVal(arena: Allocator, a: AbsVal, b: AbsVal) Allocator.Error!AbsVal {
    if (a.fields.len == b.fields.len and (a.fields.len == 0 or a.fields.ptr == b.fields.ptr) and
        a.deref == b.deref and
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

    const joined_deref: ?*const AbsVal = if (a.deref != null and b.deref != null) blk: {
        const ad = a.deref.?;
        const bd = b.deref.?;
        if (ad == bd) break :blk ad;
        break :blk try allocVal(arena, try joinVal(arena, ad.*, bd.*));
    } else if (a.deref) |ad|
        ad
    else
        b.deref;

    const origins_joined = try OriginList.join(arena, a.origins, b.origins);
    return .{
        .kind = joined_kind,
        .mal_bytes_undef = a.mal_bytes_undef or b.mal_bytes_undef,
        .is_untrusted_container = a.is_untrusted_container or b.is_untrusted_container,
        .origins = origins_joined,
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

fn unwrapOptErrType(zcu: *const Zcu, ty: Type) Type {
    var eff = ty;
    while (!ZestCommon.isPoisonOrNone(eff)) {
        switch (eff.zigTypeTag(zcu)) {
            .optional => eff = eff.optionalChild(zcu),
            .error_union => eff = eff.errorUnionPayload(zcu),
            else => break,
        }
    }
    return eff;
}

fn stepChildType(zcu: *const Zcu, ty_opt: ?Type, idx: ?u32) ?Type {
    const ty = ty_opt orelse return null;
    const eff = unwrapOptErrType(zcu, ty);
    if (ZestCommon.isPoisonOrNone(eff)) return null;
    const ip = &zcu.intern_pool;
    return switch (eff.zigTypeTag(zcu)) {
        .@"struct" => blk: {
            const fi = idx orelse break :blk null;
            if (eff.isTuple(zcu)) {
                const tts = ip.indexToKey(eff.toIntern()).tuple_type.types.get(ip);
                if (fi < tts.len and tts[fi] != .none) break :blk .fromInterned(tts[fi]);
                break :blk null;
            }
            if (ip.indexToKey(eff.toIntern()) != .struct_type) break :blk null;
            if (fi < eff.structFieldCount(zcu)) break :blk eff.fieldType(fi, zcu);
            break :blk null;
        },
        .@"union" => blk: {
            const fi = idx orelse break :blk null;
            if (zcu.typeToUnion(eff)) |un_obj| {
                if (fi < un_obj.field_types.len) break :blk eff.fieldType(fi, zcu);
            }
            break :blk null;
        },
        .array, .vector => eff.childType(zcu),
        else => null,
    };
}

fn normalizePromotedFields(arena: Allocator, v: AbsVal, new_base_kind: ValKind) Allocator.Error!AbsVal {
    var out = v;
    var next_fields: std.ArrayList(FieldVal) = .empty;
    for (v.fields) |f| {
        if (!isTrivialDefined(f.val)) try next_fields.append(arena, f);
    }
    out.fields = next_fields.items;
    out.kind = recomputeKindFromFields(new_base_kind, out.fields);
    return out;
}

fn maybePromoteAggregate(arena: Allocator, zcu: *Zcu, v: AbsVal, agg_ty_opt: ?Type, updated_child: AbsVal) Allocator.Error!AbsVal {
    if (v.kind != .undef or updated_child.kind == .undef) return v;
    const agg_ty = agg_ty_opt orelse return v;
    const eff = unwrapOptErrType(zcu, agg_ty);
    if (ZestCommon.isPoisonOrNone(eff)) return v;
    const ip = &zcu.intern_pool;
    switch (eff.zigTypeTag(zcu)) {
        .@"union" => {
            return normalizePromotedFields(arena, v, updated_child.kind);
        },
        .@"struct" => {
            const wild = findField(v, null);
            if (eff.isTuple(zcu)) {
                const tts = ip.indexToKey(eff.toIntern()).tuple_type.types.get(ip);
                for (tts, 0..) |fty_ip, i| {
                    if (fty_ip == .none) continue;
                    const fty: Type = .fromInterned(fty_ip);
                    if (fty.comptimeOnly(zcu) or !fty.hasRuntimeBits(zcu) or fty.classify(zcu) == .one_possible_value) continue;
                    const fv = findField(v, @intCast(i)) orelse wild orelse return v;
                    if (fv.kind == .undef) return v;
                }
                return normalizePromotedFields(arena, v, .defined);
            }
            if (ip.indexToKey(eff.toIntern()) != .struct_type) return v;
            const st = ip.loadStructType(eff.toIntern());
            if (!st.want_layout) return v;
            for (st.field_types.get(ip), 0..) |fty_ip, i| {
                if (fty_ip == .none) continue;
                const fty: Type = .fromInterned(fty_ip);
                if (fty.comptimeOnly(zcu) or !fty.hasRuntimeBits(zcu) or fty.classify(zcu) == .one_possible_value) continue;
                if (UninitChecker.isNonZestOpaqueCtxField(zcu, eff, i)) continue;
                const fv = findField(v, @intCast(i)) orelse wild orelse return v;
                if (fv.kind == .undef) return v;
            }
            return normalizePromotedFields(arena, v, .defined);
        },
        .array => {
            const alen = eff.arrayLen(zcu);
            if (alen > 64) return v;
            const wild = findField(v, null);
            for (0..@intCast(alen)) |i| {
                const fv = findField(v, @intCast(i)) orelse wild orelse return v;
                if (fv.kind == .undef) return v;
            }
            return normalizePromotedFields(arena, v, .defined);
        },
        else => return v,
    }
}

fn writeValAtPathTyped(
    arena: Allocator,
    zcu: *Zcu,
    root: AbsVal,
    cur_ty: ?Type,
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
        const child_ty = stepChildType(zcu, cur_ty, null);
        const wild_u = try writeValAtPathTyped(arena, zcu, wild_base, child_ty, rest, new_val, false);
        const wild_drop = if (root.kind == .undef) isTrivialUndef(wild_u) else isTrivialDefined(wild_u);
        const wild_u_opt: ?AbsVal = if (wild_drop) null else wild_u;

        var raw_fields: std.ArrayList(FieldVal) = .empty;
        if (wild_u_opt) |w| try raw_fields.append(arena, .{ .index = null, .val = w });
        for (root.fields) |f| {
            if (f.index == null) continue;
            const u = try writeValAtPathTyped(arena, zcu, f.val, child_ty, rest, new_val, false);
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
    const child_ty = stepChildType(zcu, cur_ty, idx);
    const updated = try writeValAtPathTyped(arena, zcu, existing, child_ty, rest, new_val, exact);
    const put_res = try putField(arena, root, idx, updated);
    return maybePromoteAggregate(arena, zcu, put_res, cur_ty, updated);
}

fn writeValAtPath(
    arena: Allocator,
    root: AbsVal,
    path: []const ?u32,
    new_val: AbsVal,
    exact: bool,
) Allocator.Error!AbsVal {
    return writeValAtPathTyped(arena, undefined, root, null, path, new_val, exact);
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
    pt: Zcu.PerThread,
    zcu: *Zcu,
    air: *const Air,
    anal_unit: InternPool.AnalUnit,
    cur_nav: InternPool.Nav.Index,
    cur_dbg: ?ZestCommon.DbgPos = null,
    cur_is_zest: bool,
    enclosing_is_zest: bool,
    /// True while validating pointer/slice call arguments in `.call` so
    /// `zest.uninit.read` attaches an actionable note explaining why the
    /// buffer must be zero-initialized or wrapped in `OutSlice`/`Writer.fixed`.
    in_call_arg_check: bool = false,
    alloc_indices: std.AutoHashMapUnmanaged(Air.Inst.Index, u32) = .empty,
    heap_alloc_slots: std.AutoHashMapUnmanaged(Air.Inst.Index, u32) = .empty,
    elem_ptr_slots: std.AutoHashMapUnmanaged(Air.Inst.Index, u32) = .empty,
    elem_ptr_bases: std.AutoHashMapUnmanaged(Air.Inst.Index, Air.Inst.Ref) = .empty,
    nav_slots: std.AutoHashMapUnmanaged(InternPool.Nav.Index, u32) = .empty,
    inst_vals: std.AutoHashMapUnmanaged(Air.Inst.Index, AbsVal) = .empty,
    block_joins: std.AutoHashMapUnmanaged(Air.Inst.Index, ?StateVec) = .empty,
    block_result_vals: std.AutoHashMapUnmanaged(Air.Inst.Index, AbsVal) = .empty,
    loop_repeats: std.AutoHashMapUnmanaged(Air.Inst.Index, ?StateVec) = .empty,
    loop_exit_promotions: std.AutoHashMapUnmanaged(Air.Inst.Index, u32) = .empty,
    /// Per-function canonical memo table for `buildUntrustedTypeValMemo` pointer derefs
    /// (allocated on `self.arena`, freed with `arena_impl.deinit()` in `checkFunc`).
    /// Only stores non-depth-truncated results so repeated calls return canonical
    /// `*const AbsVal` pointers that short-circuit in `valEql` and `joinVal`.
    untrusted_ptr_memo: std.AutoHashMapUnmanaged(UntrustedPtrMemoKey, ?*const AbsVal) = .empty,
    /// Maps an error-returning `std.Io.Reader.readSliceAll` / `readSliceEndian` call
    /// instruction to its destination slice `AbsVal`, which is promoted to `.defined`
    /// only on the non-error branch of `.@"try"` / `.cond_br`.
    ok_out_bufs: std.AutoHashMapUnmanaged(Air.Inst.Index, AbsVal) = .empty,
    /// Maps a `std.Io.Reader.readSliceShort` call instruction to its destination buffer,
    /// propagated onto the unwrapped `usize` length SSA instruction in `short_read_lens`.
    short_read_calls: std.AutoHashMapUnmanaged(Air.Inst.Index, ShortReadBuf) = .empty,
    short_read_lens: std.AutoHashMapUnmanaged(Air.Inst.Index, ShortReadBuf) = .empty,
    loop_modified: ?[]bool = null,
    loop_wrote_non_defined: ?[]bool = null,
    cur_inst: ?Air.Inst.Index = null,
    tracked_idx_slot: ?u32 = null,
    tracked_idx_store: ?Air.Inst.Index = null,
    tracked_idx_extra_write: bool = false,

    fn markSlotModified(self: *UninitChecker, slot_idx: u32, non_defined: bool) void {
        if (self.tracked_idx_slot) |tis| {
            if (slot_idx == tis and self.cur_inst != self.tracked_idx_store) {
                self.tracked_idx_extra_write = true;
            }
        }
        if (self.loop_modified) |lm| {
            if (slot_idx < lm.len) lm[slot_idx] = true;
        }
        if (non_defined) {
            if (self.loop_wrote_non_defined) |lw| {
                if (slot_idx < lw.len) lw[slot_idx] = true;
            }
        }
    }

    fn recordMutableNav(
        self: *UninitChecker,
        nav: InternPool.Nav.Index,
        visited_ip: *std.AutoHashMapUnmanaged(InternPool.Index, void),
        state: *StateVec,
        discovered: *std.ArrayList(InternPool.Nav.Index),
    ) Allocator.Error!void {
        const ip = &self.zcu.intern_pool;
        const nav_obj = ip.getNav(nav);
        var r = nav_obj.resolved orelse return;
        if (r.@"const" or r.is_extern_decl) {
            if (r.value == .none and !r.is_extern_decl and !isPoisonOrNone(.fromInterned(r.type)) and
                Type.fromInterned(r.type).zigTypeTag(self.zcu) != .@"fn" and
                !self.zcu.analysis_in_progress.contains(.wrap(.{ .nav_val = nav })))
            {
                const reason: Zcu.DependencyReason = .{
                    .src = self.zcu.navSrcLoc(self.cur_nav),
                    .type_layout_reason = undefined,
                };
                self.pt.ensureNavValUpToDate(nav, &reason) catch |err| switch (err) {
                    error.AnalysisFail => {},
                    error.OutOfMemory => return error.OutOfMemory,
                    error.Canceled => {},
                };
                r = ip.getNav(nav).resolved orelse return;
            }
            if (r.value != .none) {
                try self.collectNavsFromIp(r.value, visited_ip, state, discovered, 0);
            }
            return;
        }
        if (!self.zcu.fileByIndex(self.zcu.navFileScopeIndex(nav)).isZest()) return;
        if (!self.nav_slots.contains(nav)) {
            const slot_idx: u32 = @intCast(state.slots.items.len);
            try self.nav_slots.put(self.arena, nav, slot_idx);
            try state.slots.append(self.arena, .{
                .state = .init,
                .is_zest = true,
                .is_global_nav = true,
                .ty = .fromInterned(r.type),
                .var_name = nav_obj.name.toSlice(ip),
                .undef_loc = null,
            });
            try discovered.append(self.arena, nav);
        }
        if (r.value != .none) {
            try self.collectNavsFromIp(r.value, visited_ip, state, discovered, 0);
        }
    }

    fn collectNavsFromIp(
        self: *UninitChecker,
        idx: InternPool.Index,
        visited_ip: *std.AutoHashMapUnmanaged(InternPool.Index, void),
        state: *StateVec,
        discovered: *std.ArrayList(InternPool.Nav.Index),
        depth: u8,
    ) Allocator.Error!void {
        if (depth >= 32 or idx == .none) return;
        const ip = &self.zcu.intern_pool;
        if (ip.isUndef(idx)) return;
        if (visited_ip.contains(idx)) return;
        try visited_ip.put(self.arena, idx, {});
        switch (ip.indexToKey(idx)) {
            .ptr => |ptr| switch (ptr.base_addr) {
                .nav => |nav| try self.recordMutableNav(nav, visited_ip, state, discovered),
                .uav => |uav| try self.collectNavsFromIp(uav.val, visited_ip, state, discovered, depth + 1),
                .comptime_field => |val| try self.collectNavsFromIp(val, visited_ip, state, discovered, depth + 1),
                .field => |f| try self.collectNavsFromIp(f.base, visited_ip, state, discovered, depth + 1),
                .arr_elem => |e| try self.collectNavsFromIp(e.base, visited_ip, state, discovered, depth + 1),
                .opt_payload, .eu_payload => |base| try self.collectNavsFromIp(base, visited_ip, state, discovered, depth + 1),
                else => {},
            },
            .slice => |sl| try self.collectNavsFromIp(sl.ptr, visited_ip, state, discovered, depth + 1),
            .aggregate => |agg| switch (agg.storage) {
                .bytes => {},
                .repeated_elem => |elem| try self.collectNavsFromIp(elem, visited_ip, state, discovered, depth + 1),
                .elems => |elems| for (elems) |e| {
                    try self.collectNavsFromIp(e, visited_ip, state, discovered, depth + 1);
                },
            },
            .un => |un| if (un.val != .none) try self.collectNavsFromIp(un.val, visited_ip, state, discovered, depth + 1),
            .opt => |opt| if (opt.val != .none) try self.collectNavsFromIp(opt.val, visited_ip, state, discovered, depth + 1),
            .error_union => |eu| switch (eu.val) {
                .payload => |p| try self.collectNavsFromIp(p, visited_ip, state, discovered, depth + 1),
                .err_name => {},
            },
            else => {},
        }
    }

    fn collectNavsFromRef(
        self: *UninitChecker,
        ref: Air.Inst.Ref,
        visited_ip: *std.AutoHashMapUnmanaged(InternPool.Index, void),
        state: *StateVec,
        discovered: *std.ArrayList(InternPool.Nav.Index),
    ) Allocator.Error!void {
        if (ref.toInterned()) |ip_idx| {
            try self.collectNavsFromIp(ip_idx, visited_ip, state, discovered, 0);
        }
    }

    fn prePopulateBody(
        self: *UninitChecker,
        body: []const Air.Inst.Index,
        visited_ip: *std.AutoHashMapUnmanaged(InternPool.Index, void),
        state: *StateVec,
        discovered_navs: *std.ArrayList(InternPool.Nav.Index),
    ) Allocator.Error!void {
        const air = self.air;
        const tags = air.instructions.items(.tag);
        const datas = air.instructions.items(.data);
        const ip = &self.zcu.intern_pool;

        for (body) |inst| {
            const tag = tags[@backingInt(inst)];
            const data = datas[@backingInt(inst)];
            switch (tag) {
                .alloc, .ret_ptr => {
                    const slot_idx: u32 = @intCast(state.slots.items.len);
                    try self.alloc_indices.put(self.arena, inst, slot_idx);
                    const ptr_ty = air.typeOfIndex(inst, ip);
                    const child_ty: ?Type = if (!isPoisonOrNone(ptr_ty) and ptr_ty.zigTypeTag(self.zcu) == .pointer)
                        ptr_ty.childType(self.zcu)
                    else
                        null;
                    try state.slots.append(self.arena, .{
                        .state = .init,
                        .is_zest = (tag == .ret_ptr) and self.cur_is_zest,
                        .ty = child_ty,
                        .var_name = null,
                        .undef_loc = null,
                    });
                },
                .arg => if (self.cur_is_zest) {
                    const arg_ty = air.typeOfIndex(inst, ip);
                    if (typeMayContainUntrustedZestContainer(self.zcu, arg_ty)) {
                        try self.inst_vals.put(self.arena, inst, .{ .is_untrusted_container = true });
                    }
                },
                .runtime_nav_ptr => {
                    try self.recordMutableNav(data.ty_nav.nav, visited_ip, state, discovered_navs);
                },
                .ret,
                .ret_safe,
                .ret_load,
                .is_null,
                .is_non_null,
                .is_err,
                .is_non_err,
                .is_null_ptr,
                .is_non_null_ptr,
                .is_err_ptr,
                .is_non_err_ptr,
                .is_named_enum_value,
                .tag_name,
                .error_name,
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
                .cmp_lte_errors_len,
                .c_va_end,
                .set_err_return_trace,
                => try self.collectNavsFromRef(data.un_op, visited_ip, state, discovered_navs),
                .load,
                .bit_cast,
                .bit_cast_safe,
                .ptr_cast,
                .addrspace_cast,
                .array_to_slice,
                .array_to_vector,
                .wrap_optional,
                .optional_payload,
                .optional_payload_ptr,
                .optional_payload_ptr_set,
                .unwrap_errunion_payload,
                .unwrap_errunion_payload_ptr,
                .errunion_payload_ptr_set,
                .wrap_errunion_payload,
                .unwrap_errunion_err,
                .unwrap_errunion_err_ptr,
                .wrap_errunion_err,
                .ptr_slice_ptr_ptr,
                .ptr_slice_len_ptr,
                .slice_ptr,
                .slice_len,
                .struct_field_ptr_index_0,
                .struct_field_ptr_index_1,
                .struct_field_ptr_index_2,
                .struct_field_ptr_index_3,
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
                .error_from_int,
                .int_from_error,
                .ptr_from_int,
                .int_from_ptr,
                .union_from_enum,
                .error_set_has_value,
                .get_union_tag,
                .splat,
                .c_va_arg,
                .c_va_copy,
                => try self.collectNavsFromRef(data.ty_op.operand, visited_ip, state, discovered_navs),
                .store,
                .store_safe,
                .atomic_store_unordered,
                .atomic_store_monotonic,
                .atomic_store_release,
                .atomic_store_seq_cst,
                .memset,
                .memset_safe,
                .memcpy,
                .memmove,
                .set_union_tag,
                .slice_elem_val,
                .ptr_elem_val,
                .array_elem_val,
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
                    try self.collectNavsFromRef(data.bin_op.lhs, visited_ip, state, discovered_navs);
                    try self.collectNavsFromRef(data.bin_op.rhs, visited_ip, state, discovered_navs);
                },
                .br, .switch_dispatch => {
                    try self.collectNavsFromRef(data.br.operand, visited_ip, state, discovered_navs);
                },
                .atomic_load => {
                    try self.collectNavsFromRef(data.atomic_load.ptr, visited_ip, state, discovered_navs);
                },
                .prefetch => {
                    try self.collectNavsFromRef(data.prefetch.ptr, visited_ip, state, discovered_navs);
                },
                .reduce, .reduce_optimized => {
                    try self.collectNavsFromRef(data.reduce.operand, visited_ip, state, discovered_navs);
                },
                .dbg_var_ptr, .dbg_var_val, .dbg_arg_inline => {
                    try self.collectNavsFromRef(data.pl_op.operand, visited_ip, state, discovered_navs);
                },
                .struct_field_ptr, .agg_field_val => {
                    const sf = air.extraData(Air.StructField, data.ty_pl.payload).data;
                    try self.collectNavsFromRef(sf.struct_operand, visited_ip, state, discovered_navs);
                },
                .field_parent_ptr => {
                    const fp = air.extraData(Air.FieldParentPtr, data.ty_pl.payload).data;
                    try self.collectNavsFromRef(fp.field_ptr, visited_ip, state, discovered_navs);
                },
                .ptr_elem_ptr, .slice_elem_ptr => {
                    const slot_idx: u32 = @intCast(state.slots.items.len);
                    try self.elem_ptr_slots.put(self.arena, inst, slot_idx);
                    const ptr_ty = air.typeOfIndex(inst, ip);
                    const child_ty: ?Type = if (!isPoisonOrNone(ptr_ty) and ptr_ty.zigTypeTag(self.zcu) == .pointer)
                        ptr_ty.childType(self.zcu)
                    else
                        null;
                    try state.slots.append(self.arena, .{
                        .state = .uninit,
                        .is_zest = self.cur_is_zest,
                        .ty = child_ty,
                        .var_name = null,
                        .undef_loc = null,
                        .val = .{ .kind = .undef },
                    });
                    const bin = air.extraData(Air.Bin, data.ty_pl.payload).data;
                    try self.collectNavsFromRef(bin.lhs, visited_ip, state, discovered_navs);
                    try self.collectNavsFromRef(bin.rhs, visited_ip, state, discovered_navs);
                },
                .ptr_add,
                .ptr_sub,
                .slice,
                .add_with_overflow,
                .sub_with_overflow,
                .mul_with_overflow,
                .shl_with_overflow,
                => {
                    const bin = air.extraData(Air.Bin, data.ty_pl.payload).data;
                    try self.collectNavsFromRef(bin.lhs, visited_ip, state, discovered_navs);
                    try self.collectNavsFromRef(bin.rhs, visited_ip, state, discovered_navs);
                },
                .cmp_vector, .cmp_vector_optimized => {
                    const vc = air.extraData(Air.VectorCmp, data.ty_pl.payload).data;
                    try self.collectNavsFromRef(vc.lhs, visited_ip, state, discovered_navs);
                    try self.collectNavsFromRef(vc.rhs, visited_ip, state, discovered_navs);
                },
                .select, .mul_add => {
                    try self.collectNavsFromRef(data.pl_op.operand, visited_ip, state, discovered_navs);
                    const bin = air.extraData(Air.Bin, data.pl_op.payload).data;
                    try self.collectNavsFromRef(bin.lhs, visited_ip, state, discovered_navs);
                    try self.collectNavsFromRef(bin.rhs, visited_ip, state, discovered_navs);
                },
                .atomic_rmw => {
                    try self.collectNavsFromRef(data.pl_op.operand, visited_ip, state, discovered_navs);
                    const rmw = air.extraData(Air.AtomicRmw, data.pl_op.payload).data;
                    try self.collectNavsFromRef(rmw.operand, visited_ip, state, discovered_navs);
                },
                .cmpxchg_weak, .cmpxchg_strong => {
                    const cx = air.extraData(Air.Cmpxchg, data.ty_pl.payload).data;
                    try self.collectNavsFromRef(cx.ptr, visited_ip, state, discovered_navs);
                    try self.collectNavsFromRef(cx.expected_value, visited_ip, state, discovered_navs);
                    try self.collectNavsFromRef(cx.new_value, visited_ip, state, discovered_navs);
                },
                .aggregate_init => {
                    const len: usize = @intCast(data.ty_pl.ty.arrayLen(self.zcu));
                    const elems: []const Air.Inst.Ref = @ptrCast(air.extra.items[data.ty_pl.payload..][0..len]);
                    for (elems) |e| try self.collectNavsFromRef(e, visited_ip, state, discovered_navs);
                },
                .union_init => {
                    const ui = air.extraData(Air.UnionInit, data.ty_pl.payload).data;
                    try self.collectNavsFromRef(ui.init, visited_ip, state, discovered_navs);
                },
                .call, .call_always_tail, .call_never_tail, .call_never_inline => {
                    const call = air.unwrapCall(inst);
                    if (self.cur_is_zest and call.args.len >= 1 and ZestCommon.isMemAllocatorType(air.typeOf(call.args[0], ip), self.zcu)) {
                        if (resolveOrigCalleeNav(self.zcu, call.callee)) |n| {
                            if (isStdModNav(self.zcu, n)) {
                                const callee_name = ip.getNav(n).name.toSlice(ip);
                                if (std.mem.eql(u8, callee_name, "alloc") or
                                    std.mem.eql(u8, callee_name, "allocAdvancedWithRetAddr") or
                                    std.mem.eql(u8, callee_name, "alignedAlloc") or
                                    std.mem.eql(u8, callee_name, "rawAlloc") or
                                    std.mem.eql(u8, callee_name, "create") or
                                    std.mem.eql(u8, callee_name, "createAdvancedWithRetAddr") or
                                    std.mem.eql(u8, callee_name, "alignedCreate"))
                                {
                                    const slot_idx: u32 = @intCast(state.slots.items.len);
                                    try self.heap_alloc_slots.put(self.arena, inst, slot_idx);
                                    const ret_ty = unwrapOptErrType(self.zcu, air.typeOfIndex(inst, ip));
                                    const child_ty: ?Type = if (!isPoisonOrNone(ret_ty) and ret_ty.zigTypeTag(self.zcu) == .pointer)
                                        ret_ty.childType(self.zcu)
                                    else
                                        null;
                                    try state.slots.append(self.arena, .{
                                        .state = .uninit,
                                        .is_zest = self.cur_is_zest,
                                        .is_heap_alloc = true,
                                        .ty = child_ty,
                                        .var_name = null,
                                        .undef_loc = null,
                                        .val = .{ .kind = .undef },
                                    });
                                }
                            }
                        }
                    }
                    try self.collectNavsFromRef(call.callee, visited_ip, state, discovered_navs);
                    for (call.args) |a| try self.collectNavsFromRef(a, visited_ip, state, discovered_navs);
                },
                .block, .loop => {
                    const sub = air.unwrapBlock(inst);
                    try self.prePopulateBody(sub.body, visited_ip, state, discovered_navs);
                },
                .dbg_inline_block => {
                    const sub = air.unwrapDbgBlock(inst);
                    try self.prePopulateBody(sub.body, visited_ip, state, discovered_navs);
                },
                .@"try", .try_cold => {
                    const tr = air.unwrapTry(inst);
                    try self.collectNavsFromRef(tr.error_union, visited_ip, state, discovered_navs);
                    try self.prePopulateBody(tr.else_body, visited_ip, state, discovered_navs);
                },
                .try_ptr, .try_ptr_cold => {
                    const tp = air.unwrapTryPtr(inst);
                    try self.collectNavsFromRef(tp.error_union_ptr, visited_ip, state, discovered_navs);
                    try self.prePopulateBody(tp.else_body, visited_ip, state, discovered_navs);
                },
                .cond_br => {
                    const cb = air.unwrapCondBr(inst);
                    try self.collectNavsFromRef(cb.condition, visited_ip, state, discovered_navs);
                    try self.prePopulateBody(cb.then_body, visited_ip, state, discovered_navs);
                    try self.prePopulateBody(cb.else_body, visited_ip, state, discovered_navs);
                },
                .switch_br, .loop_switch_br => {
                    const sw = air.unwrapSwitch(inst);
                    try self.collectNavsFromRef(sw.operand, visited_ip, state, discovered_navs);
                    var it = sw.iterateCases();
                    while (it.next()) |c| {
                        try self.prePopulateBody(c.body, visited_ip, state, discovered_navs);
                    }
                    const else_body = it.elseBody();
                    if (else_body.len > 0) {
                        try self.prePopulateBody(else_body, visited_ip, state, discovered_navs);
                    }
                },
                .shuffle_one => {
                    const sh = air.unwrapShuffleOne(self.zcu, inst);
                    try self.collectNavsFromRef(sh.operand, visited_ip, state, discovered_navs);
                    for (sh.mask) |m| switch (m.unwrap()) {
                        .elem => {},
                        .value => |v| try self.collectNavsFromIp(v, visited_ip, state, discovered_navs, 0),
                    };
                },
                .shuffle_two => {
                    const sh = air.unwrapShuffleTwo(self.zcu, inst);
                    try self.collectNavsFromRef(sh.operand_a, visited_ip, state, discovered_navs);
                    try self.collectNavsFromRef(sh.operand_b, visited_ip, state, discovered_navs);
                },
                else => {},
            }
        }
    }

    fn prePopulateAllocs(self: *UninitChecker) Allocator.Error!StateVec {
        const ip = &self.zcu.intern_pool;
        var state: StateVec = .{};
        var visited_ip: std.AutoHashMapUnmanaged(InternPool.Index, void) = .empty;
        var discovered_navs: std.ArrayList(InternPool.Nav.Index) = .empty;

        try self.prePopulateBody(self.air.getMainBody(), &visited_ip, &state, &discovered_navs);

        for (discovered_navs.items) |nav| {
            const slot_idx = self.nav_slots.get(nav).?;
            var r = ip.getNav(nav).resolved.?;
            if (r.value == .none and !self.zcu.analysis_in_progress.contains(.wrap(.{ .nav_val = nav }))) {
                const reason: Zcu.DependencyReason = .{
                    .src = self.zcu.navSrcLoc(self.cur_nav),
                    .type_layout_reason = undefined,
                };
                self.pt.ensureNavValUpToDate(nav, &reason) catch |err| switch (err) {
                    error.AnalysisFail => {},
                    error.OutOfMemory => return error.OutOfMemory,
                    error.Canceled => {},
                };
                r = ip.getNav(nav).resolved.?;
            }
            const slot = &state.slots.items[slot_idx];
            if (r.value != .none) {
                const init_val = try self.fromIpVal(r.value, 0, 0);
                slot.val = init_val;
                slot.state = switch (init_val.kind) {
                    .defined => .init,
                    .partial_undef => .partial,
                    .undef => .uninit,
                };
                if (init_val.kind != .defined or init_val.mal_bytes_undef or hasAnyMalBytes(init_val)) {
                    slot.undef_loc = ZestCommon.makeDbgLoc(nav, null);
                }
            } else {
                slot.val = .{ .kind = .undef };
                slot.state = .uninit;
                slot.undef_loc = ZestCommon.makeDbgLoc(nav, null);
            }
        }

        return state;
    }

    fn currentLoc(self: *const UninitChecker) DbgLoc {
        return ZestCommon.makeDbgLoc(self.cur_nav, self.cur_dbg);
    }

    fn resolveLoc(self: *const UninitChecker, loc: DbgLoc) Zcu.LazySrcLoc {
        return ZestCommon.resolveLoc(self.zcu, loc);
    }

    fn curZestContextPhrase(self: *const UninitChecker) []const u8 {
        const file = self.zcu.fileByIndex(self.zcu.navFileScopeIndex(self.cur_nav));
        return zestContextPhrase(file);
    }

    /// Emits a `zest.uninit.read` error with the optional `undefined`-origin note and,
    /// when triggered by passing an uninitialized buffer to a call not proven write-only,
    /// an actionable note guiding the user to zero-initialize or use `OutSlice`/`Writer.fixed`.
    fn reportUninitRead(
        self: *const UninitChecker,
        undef_loc: ?DbgLoc,
        undef_note_msg: []const u8,
        comptime fmt: []const u8,
        args: anytype,
    ) Zcu.SemaError {
        const read_src = self.resolveLoc(self.currentLoc());
        var notes_buf: [2]Note = undefined;
        var n_notes: usize = 0;
        if (undef_loc) |ul| {
            notes_buf[n_notes] = .{
                .src_loc = self.resolveLoc(ul),
                .msg = undef_note_msg,
            };
            n_notes += 1;
        }
        if (self.in_call_arg_check) {
            notes_buf[n_notes] = .{
                .src_loc = read_src,
                .msg = "uninitialized buffer passed to call that is not proven write-only; zero-initialize (e.g. '= @splat(0)' or 'std.mem.zeroes') or use std.zest.OutSlice / std.Io.Writer.fixed",
            };
            n_notes += 1;
        }
        return reportErrorWithNotes(self.zcu, self.anal_unit, read_src, notes_buf[0..n_notes], fmt, args);
    }

    fn cloneState(self: *UninitChecker, src: *const StateVec) Allocator.Error!StateVec {
        var copy: StateVec = .{};
        try copy.slots.appendSlice(self.arena, src.slots.items);
        copy.pending_rls = if (src.pending_rls.len == 0) &.{} else try self.arena.dupe(PendingRlsTarget, src.pending_rls);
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
            .is_global_nav = a.is_global_nav or b.is_global_nav,
            .is_heap_alloc = a.is_heap_alloc or b.is_heap_alloc,
            .ty = a.ty orelse b.ty,
            .var_name = a.var_name orelse b.var_name,
            .undef_loc = a.undef_loc orelse b.undef_loc,
            .const_int = if (a.const_int == b.const_int) a.const_int else null,
            .short_read_call = if (a.short_read_call == b.short_read_call) a.short_read_call else null,
            .ok_out_call = if (a.ok_out_call == b.ok_out_call) a.ok_out_call else null,
            .val = try joinVal(arena, a.val, b.val),
            .rls_entries = try joinRlsEntries(arena, a.rls_entries, b.rls_entries),
        };
    }

    fn pendingRlsEql(a: []const PendingRlsTarget, b: []const PendingRlsTarget) bool {
        if (a.len != b.len) return false;
        for (a) |ap| {
            var found = false;
            for (b) |bp| {
                if (ap.root == bp.root and pathEql(ap.path, bp.path) and valEql(ap.val, bp.val)) {
                    found = true;
                    break;
                }
            }
            if (!found) return false;
        }
        return true;
    }

    fn joinPendingRls(
        arena: Allocator,
        a: []const PendingRlsTarget,
        b: []const PendingRlsTarget,
    ) Allocator.Error![]const PendingRlsTarget {
        if (a.len == 0) return b;
        if (b.len == 0) return a;
        var out: std.ArrayList(PendingRlsTarget) = .empty;
        for (a) |ap| {
            var merged = ap;
            for (b) |bp| {
                if (ap.root == bp.root and pathEql(ap.path, bp.path)) {
                    merged.val = try joinVal(arena, ap.val, bp.val);
                    if (merged.saved_origins.len < bp.saved_origins.len) {
                        merged.saved_origins = bp.saved_origins;
                    }
                    break;
                }
            }
            try out.append(arena, merged);
        }
        for (b) |bp| {
            var found = false;
            for (a) |ap| {
                if (ap.root == bp.root and pathEql(ap.path, bp.path)) {
                    found = true;
                    break;
                }
            }
            if (!found) try out.append(arena, bp);
        }
        return out.items;
    }

    fn joinInto(arena: Allocator, dst: *StateVec, src: *const StateVec) Allocator.Error!bool {
        var changed = false;
        const n = @min(dst.slots.items.len, src.slots.items.len);
        for (dst.slots.items[0..n], src.slots.items[0..n]) |*d, s| {
            const joined = try joinSlot(arena, d.*, s);
            if (joined.state != d.state or
                joined.const_int != d.const_int or
                joined.short_read_call != d.short_read_call or
                joined.ok_out_call != d.ok_out_call or
                !rlsEntriesEql(joined.rls_entries, d.rls_entries) or
                !valEql(joined.val, d.val))
            {
                changed = true;
            }
            d.* = joined;
        }
        const joined_rls = try joinPendingRls(arena, dst.pending_rls, src.pending_rls);
        if (!pendingRlsEql(joined_rls, dst.pending_rls)) {
            changed = true;
        }
        dst.pending_rls = joined_rls;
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

    const isPoisonOrNone = ZestCommon.isPoisonOrNone;
    const fqnMatchesPrefix = ZestCommon.fqnMatchesPrefix;
    const resolveOrigCalleeNav = ZestCommon.resolveOrigCalleeNav;
    const isStdModNav = ZestCommon.isStdModNav;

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

    fn isStdZestStructType(zcu: *Zcu, ty: Type, prefix: []const u8) bool {
        return ZestCommon.isStdZestStructType(ty, zcu, prefix, .{ .unwrap_opt_err = false, .require_layout = true });
    }

    fn isOutSliceStructType(zcu: *Zcu, ty: Type) bool {
        return ZestCommon.isOutSliceStructType(ty, zcu, .{ .unwrap_opt_err = false, .require_layout = true });
    }

    /// Returns true if `ty` is Zig 0.17's `std.Io.Writer` with a resolved layout.
    /// Modeled identically to `std.zest.OutSlice`: `buffer[0..end]` is initialized while
    /// `buffer[end..]` may remain `undefined`.
    fn isIoWriterStructType(zcu: *Zcu, ty: Type) bool {
        if (!ZestCommon.isIoWriterType(ty, zcu)) return false;
        const ip = &zcu.intern_pool;
        return ip.loadStructType(ty.toIntern()).want_layout;
    }

    /// Returns true if `ty` is Zig 0.17's `std.Io.Reader` with a resolved layout.
    fn isIoReaderStructType(zcu: *Zcu, ty: Type) bool {
        if (!ZestCommon.isIoReaderType(ty, zcu)) return false;
        const ip = &zcu.intern_pool;
        return ip.loadStructType(ty.toIntern()).want_layout;
    }

    fn isBoundedArrayStructType(zcu: *Zcu, ty: Type) bool {
        return ZestCommon.isBoundedArrayStructType(ty, zcu, .{ .unwrap_opt_err = false, .require_layout = true });
    }

    /// Returns true if `ty` can reach a `std.zest.OutSlice` struct through pointers,
    /// optionals, error unions, arrays, structs, tuples, or unions.
    ///
    /// Why/How: Uses iterative `ZestCommon.TypeGraphWalker` DFS instead of a depth-capped
    /// recursion so cyclic pointer graphs terminate in `O(V + E)`. Fails closed (`true`) on OOM.
    fn typeMayContainOutSlice(zcu: *Zcu, ty: Type) bool {
        if (!isTraversableType(zcu, ty)) return false;
        const ip = &zcu.intern_pool;
        const gpa = zcu.gpa;
        var walker: ZestCommon.TypeGraphWalker = .{};
        defer walker.deinit(gpa);
        walker.push(gpa, ty.toIntern()) catch return true;

        while (walker.pop()) |cur_ip| {
            const cur: Type = .fromInterned(cur_ip);
            if (isPoisonOrNone(cur)) continue;
            switch (cur.zigTypeTag(zcu)) {
                .pointer => {
                    const child = cur.childType(zcu);
                    if (isTraversableType(zcu, child)) walker.push(gpa, child.toIntern()) catch return true;
                },
                .optional => {
                    const child = cur.optionalChild(zcu);
                    if (isTraversableType(zcu, child)) walker.push(gpa, child.toIntern()) catch return true;
                },
                .error_union => {
                    const payload = cur.errorUnionPayload(zcu);
                    if (isTraversableType(zcu, payload)) walker.push(gpa, payload.toIntern()) catch return true;
                },
                .array => {
                    const child = cur.childType(zcu);
                    if (isTraversableType(zcu, child)) walker.push(gpa, child.toIntern()) catch return true;
                },
                .@"struct" => {
                    if (isOutSliceStructType(zcu, cur) or isIoWriterStructType(zcu, cur) or isIoReaderStructType(zcu, cur)) return true;
                    if (cur.isTuple(zcu)) {
                        for (ip.indexToKey(cur_ip).tuple_type.types.get(ip)) |fty_ip| {
                            if (fty_ip == .none) continue;
                            if (isTraversableType(zcu, .fromInterned(fty_ip))) {
                                walker.push(gpa, fty_ip) catch return true;
                            }
                        }
                        continue;
                    }
                    if (ip.indexToKey(cur_ip) != .struct_type) continue;
                    const st = ip.loadStructType(cur_ip);
                    if (!st.want_layout) continue;
                    for (st.field_types.get(ip)) |fty_ip| {
                        if (fty_ip == .none) continue;
                        if (isTraversableType(zcu, .fromInterned(fty_ip))) {
                            walker.push(gpa, fty_ip) catch return true;
                        }
                    }
                },
                .@"union" => {
                    if (ip.indexToKey(cur_ip) != .union_type) continue;
                    const un = ip.loadUnionType(cur_ip);
                    if (!un.want_layout) continue;
                    for (un.field_types.get(ip)) |fty_ip| {
                        if (fty_ip == .none) continue;
                        if (isTraversableType(zcu, .fromInterned(fty_ip))) {
                            walker.push(gpa, fty_ip) catch return true;
                        }
                    }
                },
                else => {},
            }
        }
        return false;
    }

    fn isStdMemSwapNav(zcu: *Zcu, nav: InternPool.Nav.Index) bool {
        if (!isStdModNav(zcu, nav)) return false;
        const ip = &zcu.intern_pool;
        const fqn = ip.getNav(nav).fqn.toSlice(ip);
        return std.mem.eql(u8, fqn, "mem.swap") or std.mem.endsWith(u8, fqn, ".mem.swap");
    }

    /// Returns true if `ty` can reach a `std.zest.BoundedArray` or `std.zest.OutSlice`
    /// struct through pointers, optionals, error unions, arrays, structs, tuples, or unions.
    ///
    /// Why/How: Uses iterative `ZestCommon.TypeGraphWalker` DFS instead of a depth-capped
    /// recursion so cyclic pointer graphs terminate in `O(V + E)`. Fails closed (`true`) on OOM.
    fn typeMayContainUntrustedZestContainer(zcu: *Zcu, ty: Type) bool {
        if (!isTraversableType(zcu, ty)) return false;
        const ip = &zcu.intern_pool;
        const gpa = zcu.gpa;
        var walker: ZestCommon.TypeGraphWalker = .{};
        defer walker.deinit(gpa);
        walker.push(gpa, ty.toIntern()) catch return true;

        while (walker.pop()) |cur_ip| {
            const cur: Type = .fromInterned(cur_ip);
            if (isPoisonOrNone(cur)) continue;
            switch (cur.zigTypeTag(zcu)) {
                .pointer => {
                    const child = cur.childType(zcu);
                    if (isTraversableType(zcu, child)) walker.push(gpa, child.toIntern()) catch return true;
                },
                .optional => {
                    const child = cur.optionalChild(zcu);
                    if (isTraversableType(zcu, child)) walker.push(gpa, child.toIntern()) catch return true;
                },
                .error_union => {
                    const payload = cur.errorUnionPayload(zcu);
                    if (isTraversableType(zcu, payload)) walker.push(gpa, payload.toIntern()) catch return true;
                },
                .array => {
                    const child = cur.childType(zcu);
                    if (isTraversableType(zcu, child)) walker.push(gpa, child.toIntern()) catch return true;
                },
                .@"struct" => {
                    if (isBoundedArrayStructType(zcu, cur) or isOutSliceStructType(zcu, cur) or isIoWriterStructType(zcu, cur) or isIoReaderStructType(zcu, cur)) return true;
                    if (cur.isTuple(zcu)) {
                        const tuple = ip.indexToKey(cur_ip).tuple_type;
                        for (tuple.types.get(ip)) |fty_ip| {
                            if (fty_ip == .none) continue;
                            if (isTraversableType(zcu, .fromInterned(fty_ip))) {
                                walker.push(gpa, fty_ip) catch return true;
                            }
                        }
                        continue;
                    }
                    if (ip.indexToKey(cur_ip) != .struct_type) continue;
                    const st = ip.loadStructType(cur_ip);
                    if (!st.want_layout) continue;
                    for (st.field_types.get(ip)) |fty_ip| {
                        if (fty_ip == .none) continue;
                        if (isTraversableType(zcu, .fromInterned(fty_ip))) {
                            walker.push(gpa, fty_ip) catch return true;
                        }
                    }
                },
                .@"union" => {
                    if (ip.indexToKey(cur_ip) != .union_type) continue;
                    const un = ip.loadUnionType(cur_ip);
                    if (!un.want_layout) continue;
                    for (un.field_types.get(ip)) |fty_ip| {
                        if (fty_ip == .none) continue;
                        if (isTraversableType(zcu, .fromInterned(fty_ip))) {
                            walker.push(gpa, fty_ip) catch return true;
                        }
                    }
                },
                else => {},
            }
        }
        return false;
    }

    const UntrustedPtrMemoKey = struct {
        ty: InternPool.Index,
        ptr_depth: u8,
        include_out_slice_buf: bool,
    };

    /// Synthesizes a conservative `AbsVal` modeling uninitialized buffers inside untrusted
    /// `BoundedArray` / `OutSlice` containers reachable from `ty`.
    ///
    /// Why/How: Memoizes pointer deref results in `self.untrusted_ptr_memo` keyed by
    /// `(child_ty, ptr_depth + 1, include_out_slice_buf)` across the entire function so
    /// cyclic structs with many self-pointers expand each `(type, ptr_depth)` once instead
    /// of `O(b^4)` times and return canonical `*const AbsVal` pointers that short-circuit
    /// in `valEql` / `joinVal`. Tracks `hit_depth_limit` so results truncated by
    /// `depth >= 64` are NEVER inserted into `untrusted_ptr_memo` (preventing cache
    /// poisoning for shallower siblings), while cache lookups remain valid at all depths.
    fn buildUntrustedTypeVal(
        self: *UninitChecker,
        ty: Type,
        include_out_slice_buf: bool,
        depth: u32,
        ptr_depth: u8,
    ) Allocator.Error!AbsVal {
        var hit_depth_limit = false;
        return self.buildUntrustedTypeValMemo(ty, include_out_slice_buf, depth, ptr_depth, &hit_depth_limit);
    }

    fn buildUntrustedTypeValMemo(
        self: *UninitChecker,
        ty: Type,
        include_out_slice_buf: bool,
        depth: u32,
        ptr_depth: u8,
        hit_depth_limit: *bool,
    ) Allocator.Error!AbsVal {
        if (depth >= 64) {
            hit_depth_limit.* = true;
            return .{};
        }
        if (isPoisonOrNone(ty)) return .{};
        const raw = ty.toIntern();
        const ip = &self.zcu.intern_pool;
        return switch (ty.zigTypeTag(self.zcu)) {
            .pointer => blk: {
                if (ptr_depth >= 4) break :blk .{};
                const child_ty = ty.childType(self.zcu);
                if (!typeMayContainUntrustedZestContainer(self.zcu, child_ty)) break :blk .{};
                const memo_key: UntrustedPtrMemoKey = .{
                    .ty = child_ty.toIntern(),
                    .ptr_depth = ptr_depth + 1,
                    .include_out_slice_buf = include_out_slice_buf,
                };
                if (self.untrusted_ptr_memo.get(memo_key)) |cached_deref| {
                    break :blk .{
                        .is_untrusted_container = true,
                        .deref = cached_deref,
                    };
                }
                var sub_hit_limit = false;
                const pv = try self.buildUntrustedTypeValMemo(child_ty, include_out_slice_buf, depth + 1, ptr_depth + 1, &sub_hit_limit);
                const deref_ptr: ?*const AbsVal = if (isTrivialDefined(pv)) null else try allocVal(self.arena, pv);
                if (sub_hit_limit) {
                    hit_depth_limit.* = true;
                } else {
                    try self.untrusted_ptr_memo.put(self.arena, memo_key, deref_ptr);
                }
                break :blk .{
                    .is_untrusted_container = true,
                    .deref = deref_ptr,
                };
            },
            .optional => self.buildUntrustedTypeValMemo(ty.optionalChild(self.zcu), include_out_slice_buf, depth + 1, ptr_depth, hit_depth_limit),
            .error_union => self.buildUntrustedTypeValMemo(ty.errorUnionPayload(self.zcu), include_out_slice_buf, depth + 1, ptr_depth, hit_depth_limit),
            .array => {
                const ev = try self.buildUntrustedTypeValMemo(ty.childType(self.zcu), include_out_slice_buf, depth + 1, ptr_depth, hit_depth_limit);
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
                if (include_out_slice_buf and (isIoWriterStructType(self.zcu, ty) or isIoReaderStructType(self.zcu, ty))) {
                    if (structFieldIndexByName(self.zcu, ty, "buffer")) |buf_idx| {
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
                        const fv = try self.buildUntrustedTypeValMemo(.fromInterned(fty_ip), include_out_slice_buf, depth + 1, ptr_depth, hit_depth_limit);
                        if (!isTrivialDefined(fv)) try out_fields.append(self.arena, .{ .index = @intCast(i), .val = fv });
                    }
                } else if (ip.indexToKey(raw) == .struct_type) {
                    const st = ip.loadStructType(raw);
                    if (st.want_layout) {
                        for (st.field_types.get(ip), 0..) |fty_ip, i| {
                            if (fty_ip == .none) continue;
                            const fv = try self.buildUntrustedTypeValMemo(.fromInterned(fty_ip), include_out_slice_buf, depth + 1, ptr_depth, hit_depth_limit);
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
                    const fv = try self.buildUntrustedTypeValMemo(.fromInterned(fty_ip), include_out_slice_buf, depth + 1, ptr_depth, hit_depth_limit);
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

    /// Returns true if `callee` is `std.zest.Channel(T).init(buffer: []T)`.
    /// Passing an uninitialized `&buf` does not read `buf`; `Channel` only writes
    /// queued items before reading them, while `buf` remains uninitialized for direct reads.
    fn isChannelInitCall(zcu: *Zcu, callee: Air.Inst.Ref, args: []const Air.Inst.Ref, ret_ty: Type) bool {
        if (args.len < 1) return false;
        const nav = resolveOrigCalleeNav(zcu, callee) orelse return false;
        if (!isStdModNav(zcu, nav)) return false;
        return navFqnHasStructPrefixAndSuffix(zcu, nav, "zest.Channel(", ").init") and
            ZestCommon.isStdZestChannel(ret_ty, zcu, .{ .unwrap_opt_err = false });
    }

    /// Returns true if `callee` is Zig 0.17's `std.Io.Writer.fixed(buffer: []u8) Writer`.
    /// Passing an uninitialized `&buf` does not read `buf`; `Writer` only writes up to `end`,
    /// while `buf` itself stays uninitialized for direct reads.
    fn isIoWriterFixedCall(zcu: *Zcu, callee: Air.Inst.Ref, args: []const Air.Inst.Ref, ret_ty: Type) bool {
        if (args.len < 1) return false;
        const nav = resolveOrigCalleeNav(zcu, callee) orelse return false;
        if (!isStdModNav(zcu, nav)) return false;
        const ip = &zcu.intern_pool;
        const fqn = ip.getNav(nav).fqn.toSlice(ip);
        const is_fixed = std.mem.eql(u8, fqn, "Io.Writer.fixed") or
            std.mem.endsWith(u8, fqn, ".Io.Writer.fixed");
        return is_fixed and isIoWriterStructType(zcu, ret_ty);
    }

    const IoReaderOutBufKind = enum { none, all, short };

    /// Classifies Zig 0.17 `std.Io.Reader` out-buffer sink methods:
    /// - `.all`: `readSliceAll` / `readSliceEndian` — never reads `args[1]`, and on non-error
    ///   return guarantees all bytes of `args[1]` are initialized.
    /// - `.short`: `readSliceShort` — never reads `args[1]`, and on non-error return `n`
    ///   guarantees only the prefix `args[1][0..n]` is initialized.
    fn classifyIoReaderOutBufCall(
        zcu: *Zcu,
        air: *const Air,
        nav_opt: ?InternPool.Nav.Index,
        is_std_callee: bool,
        args: []const Air.Inst.Ref,
    ) IoReaderOutBufKind {
        if (!is_std_callee or args.len < 2) return .none;
        const nav = nav_opt orelse return .none;
        const ip = &zcu.intern_pool;
        const recv_ty = unwrapOptErrType(zcu, air.typeOf(args[0], ip));
        if (isPoisonOrNone(recv_ty) or recv_ty.zigTypeTag(zcu) != .pointer) return .none;
        if (!ZestCommon.isIoReaderType(recv_ty.childType(zcu), zcu)) return .none;
        const buf_ty = unwrapOptErrType(zcu, air.typeOf(args[1], ip));
        if (isPoisonOrNone(buf_ty) or buf_ty.zigTypeTag(zcu) != .pointer) return .none;
        if (buf_ty.ptrSize(zcu) != .slice or !buf_ty.ptrIsMutable(zcu)) return .none;
        const fqn = ip.getNav(nav).fqn.toSlice(ip);
        if (std.mem.eql(u8, fqn, "Io.Reader.readSliceAll") or
            std.mem.endsWith(u8, fqn, ".Io.Reader.readSliceAll") or
            std.mem.eql(u8, fqn, "Io.Reader.readSliceEndian") or
            std.mem.endsWith(u8, fqn, ".Io.Reader.readSliceEndian"))
        {
            return .all;
        }
        if (std.mem.eql(u8, fqn, "Io.Reader.readSliceShort") or
            std.mem.endsWith(u8, fqn, ".Io.Reader.readSliceShort"))
        {
            return .short;
        }
        return .none;
    }

    fn isMutByteBufPtr(zcu: *Zcu, ty: Type) bool {
        if (isPoisonOrNone(ty) or ty.zigTypeTag(zcu) != .pointer) return false;
        if (!ty.ptrIsMutable(zcu)) return false;
        const child = ty.childType(zcu);
        if (isPoisonOrNone(child)) return false;
        return switch (child.zigTypeTag(zcu)) {
            .int => child.intInfo(zcu).bits == 8 and child.intInfo(zcu).signedness == .unsigned,
            .array => blk: {
                const elem = child.childType(zcu);
                break :blk !isPoisonOrNone(elem) and elem.zigTypeTag(zcu) == .int and
                    elem.intInfo(zcu).bits == 8 and elem.intInfo(zcu).signedness == .unsigned;
            },
            else => false,
        };
    }

    fn isStdCryptoOutBufferParam(
        zcu: *Zcu,
        nav_opt: ?InternPool.Nav.Index,
        is_std_callee: bool,
        arg_idx: usize,
        arg_ty: Type,
        num_args: usize,
    ) bool {
        if (!is_std_callee) return false;
        const nav = nav_opt orelse return false;
        if (!isMutByteBufPtr(zcu, arg_ty)) return false;
        const ip = &zcu.intern_pool;
        const fqn = ip.getNav(nav).fqn.toSlice(ip);
        if (!fqnMatchesPrefix(fqn, "crypto.")) return false;
        const cname = ip.getNav(nav).name.toSlice(ip);
        if (std.mem.eql(u8, cname, "hash") or std.mem.eql(u8, cname, "final")) {
            return arg_idx == 1;
        }
        if (std.mem.eql(u8, cname, "create")) {
            return arg_idx == 0;
        }
        if (std.mem.eql(u8, cname, "encrypt")) {
            if (num_args == 3) return arg_idx == 1;
            if (num_args >= 5) return arg_idx == 0 or arg_idx == 1;
            return false;
        }
        if (std.mem.eql(u8, cname, "decrypt")) {
            if (num_args == 3) return arg_idx == 1;
            if (num_args >= 5) return arg_idx == 0;
            return false;
        }
        return false;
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

    fn classifyMultiArrayListCall(zcu: *Zcu, callee: Air.Inst.Ref, args: []const Air.Inst.Ref) MalCallKind {
        const nav = resolveOrigCalleeNav(zcu, callee) orelse return .other;
        if (!isStdModNav(zcu, nav)) return .other;
        const p = "multi_array_list.MultiArrayList(";
        if (navFqnHasStructPrefixAndSuffix(zcu, nav, p, ").deinit") or
            navFqnHasStructPrefixAndSuffix(zcu, nav, p, ").clearAndFree") or
            navFqnHasStructPrefixAndSuffix(zcu, nav, p, ").toOwnedSlice"))
        {
            return .deinit_empty;
        }
        if (navFqnHasStructPrefixAndSuffix(zcu, nav, p, ").shrinkAndFree")) {
            if (args.len >= 3) {
                if (ZestCommon.getConstU64(zcu, args[2])) |n| {
                    if (n > 0) return .other;
                }
            }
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
            navFqnHasStructPrefixAndSuffix(zcu, nav, p, ").insertBounded"))
        {
            return .alloc_init;
        }
        if (navFqnHasStructPrefixAndSuffix(zcu, nav, p, ").resize") or
            navFqnHasStructPrefixAndSuffix(zcu, nav, p, ").ensureTotalCapacity") or
            navFqnHasStructPrefixAndSuffix(zcu, nav, p, ").ensureUnusedCapacity") or
            navFqnHasStructPrefixAndSuffix(zcu, nav, p, ").setCapacity"))
        {
            if (args.len >= 3) {
                if (ZestCommon.getConstU64(zcu, args[2])) |n| {
                    if (n > 0) return .alloc_init;
                }
            }
            return .other;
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
        if (isIoWriterStructType(zcu, agg_ty)) {
            return std.mem.eql(u8, fname, "buffer") or std.mem.eql(u8, fname, "end") or std.mem.eql(u8, fname, "vtable");
        }
        if (isIoReaderStructType(zcu, agg_ty)) {
            return std.mem.eql(u8, fname, "buffer") or std.mem.eql(u8, fname, "seek") or std.mem.eql(u8, fname, "end") or std.mem.eql(u8, fname, "vtable");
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
        const is_ba = if (target_ty) |tty|
            (!isPoisonOrNone(tty) and isBoundedArrayStructType(self.zcu, tty))
        else
            false;
        const target_uninit = if (is_ba)
            (target.kind != .defined and !target.mal_bytes_undef)
        else
            (target.kind != .defined);
        const always_uninit = always_uninit_override or target_uninit or target.ptr_taint.always_uninit;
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
                            if (ev.kind != .defined and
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
        var always_uninit = arr_val.kind != .defined;
        var any_partial = false;
        var out_fields: std.ArrayList(FieldVal) = .empty;
        for (arr_val.fields) |f| {
            if (f.index == null) {
                if (if (elem_is_ba) (f.val.kind != .defined and !f.val.mal_bytes_undef) else (f.val.kind != .defined)) {
                    always_uninit = true;
                }
                if (f.val.kind != .defined) any_partial = true;
                try out_fields.append(self.arena, f);
            } else if (f.index.? >= start_idx and f.index.? < start_idx +| vlen) {
                if (if (elem_is_ba) (f.val.kind != .defined and !f.val.mal_bytes_undef) else (f.val.kind != .defined)) {
                    always_uninit = true;
                }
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
                            const is_ba = isBoundedArrayStructType(self.zcu, cur_ty);
                            const always_uninit = if (is_ba)
                                (cur_val.kind != .defined and !cur_val.mal_bytes_undef)
                            else
                                (cur_val.kind != .defined);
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
                        const always_uninit = cur_val.kind != .defined;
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

    fn resolveNavPtrOrigin(
        self: *UninitChecker,
        slot_idx: u32,
        nav: InternPool.Nav.Index,
        ptr_ty: Type,
        byte_offset: u64,
        slice_len: ?u64,
    ) Allocator.Error!AbsVal {
        if (slice_len == 0) return .{};
        const ip = &self.zcu.intern_pool;
        const nav_obj = ip.getNav(nav);
        const start_ty_opt: ?Type = if (nav_obj.resolved) |r| .fromInterned(r.type) else null;
        const start_ty = start_ty_opt orelse {
            const is_p = byte_offset != 0 or slice_len != null;
            return .{ .origins = try OriginList.single(self.arena, .{
                .alloc_idx = slot_idx,
                .is_partial = is_p,
                .has_untracked_offset = is_p,
                .is_elem_view = slice_len != null,
            }) };
        };
        const is_slice_view = slice_len != null;
        const ptr_is_one = !isPoisonOrNone(ptr_ty) and ptr_ty.zigTypeTag(self.zcu) == .pointer and ptr_ty.ptrSize(self.zcu) == .one;
        const target_child_opt: ?Type = if (!isPoisonOrNone(ptr_ty) and ptr_ty.zigTypeTag(self.zcu) == .pointer)
            ptr_ty.childType(self.zcu)
        else
            null;

        var cur_ty = start_ty;
        var rem_off = byte_offset;
        var path: std.ArrayList(?u32) = .empty;
        var mal_depths: std.ArrayList(u32) = .empty;
        var mal_bytes = false;
        var untracked = false;
        var elem_view = false;

        var steps: usize = 0;
        while (steps < 64) : (steps += 1) {
            if (!is_slice_view and ptr_is_one and rem_off == 0 and target_child_opt != null and
                cur_ty.toIntern() == target_child_opt.?.toIntern())
            {
                break;
            }
            if (isPoisonOrNone(cur_ty)) {
                untracked = true;
                break;
            }
            switch (cur_ty.zigTypeTag(self.zcu)) {
                .array => {
                    const elem_ty = cur_ty.childType(self.zcu);
                    const arr_len = cur_ty.arrayLen(self.zcu);
                    const stride: u64 = if (rem_off > 0 and !elem_ty.comptimeOnly(self.zcu) and elem_ty.hasRuntimeBits(self.zcu))
                        elem_ty.abiSize(self.zcu)
                    else
                        0;
                    if (rem_off > 0 and stride == 0) {
                        untracked = true;
                        break;
                    }
                    const idx: u64 = if (rem_off > 0) rem_off / stride else 0;
                    if (idx >= arr_len) {
                        untracked = true;
                        break;
                    }
                    rem_off = if (rem_off > 0) rem_off % stride else 0;
                    const at_slice = is_slice_view and target_child_opt != null and elem_ty.toIntern() == target_child_opt.?.toIntern();
                    if (at_slice and rem_off == 0) {
                        if (slice_len == 1) {
                            try path.append(self.arena, std.math.cast(u32, idx));
                        } else {
                            try path.append(self.arena, null);
                            elem_view = true;
                        }
                        break;
                    }
                    if (!isPoisonOrNone(ptr_ty) and ptr_ty.zigTypeTag(self.zcu) == .pointer and !ptr_is_one and !is_slice_view and
                        target_child_opt != null and elem_ty.toIntern() == target_child_opt.?.toIntern() and rem_off == 0)
                    {
                        try path.append(self.arena, std.math.cast(u32, idx));
                        elem_view = true;
                        break;
                    }
                    try path.append(self.arena, std.math.cast(u32, idx));
                    cur_ty = elem_ty;
                },
                .@"struct" => {
                    if (cur_ty.containerLayout(self.zcu) == .@"packed" or
                        (!cur_ty.isTuple(self.zcu) and (ip.indexToKey(cur_ty.toIntern()) != .struct_type or !ip.loadStructType(cur_ty.toIntern()).want_layout)))
                    {
                        untracked = true;
                        break;
                    }
                    const n = cur_ty.structFieldCount(self.zcu);
                    var advanced = false;
                    for (0..n) |fi| {
                        const fty = cur_ty.fieldType(fi, self.zcu);
                        if (fty.comptimeOnly(self.zcu) or !fty.hasRuntimeBits(self.zcu)) continue;
                        const foff = cur_ty.structFieldOffset(fi, self.zcu);
                        const fsz = fty.abiSize(self.zcu);
                        if (fsz > 0 and rem_off >= foff and rem_off < foff + fsz) {
                            if (isMultiArrayListEmptyFieldHeader(self.zcu, cur_ty, fi, n)) {
                                try mal_depths.append(self.arena, @intCast(path.items.len));
                                mal_bytes = true;
                            }
                            try path.append(self.arena, @intCast(fi));
                            rem_off -= foff;
                            cur_ty = fty;
                            advanced = true;
                            break;
                        }
                    }
                    if (!advanced) {
                        untracked = true;
                        break;
                    }
                },
                else => {
                    if (rem_off != 0 or is_slice_view) {
                        if (is_slice_view and rem_off == 0 and target_child_opt != null and cur_ty.toIntern() == target_child_opt.?.toIntern()) {
                            if (slice_len != 1) elem_view = true;
                        } else {
                            untracked = true;
                        }
                    }
                    break;
                },
            }
        }
        const is_partial = path.items.len > 0 or untracked or elem_view;
        return .{
            .ptr_taint = .{ .mal_bytes = mal_bytes },
            .origins = try OriginList.single(self.arena, .{
                .alloc_idx = slot_idx,
                .is_partial = is_partial,
                .path = path.items,
                .has_untracked_offset = untracked,
                .is_elem_view = elem_view,
                .mal_depths = mal_depths.items,
            }),
        };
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
                        if (self.nav_slots.get(nav)) |slot_idx| {
                            break :blk self.resolveNavPtrOrigin(slot_idx, nav, ptr_ty, ptr.byte_offset, slice_len);
                        }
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
                        if (slice_len == 0) break :blk .{};
                        if (!base_val.origins.isEmpty()) {
                            break :blk self.derivePtrVal(base_val, true, ptr.byte_offset != 0 or slice_len != null, true);
                        }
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
                        if (!base_val.origins.isEmpty()) {
                            if (slice_len == 0) break :blk .{};
                            const bases = base_val.origins.slice();
                            const out = try self.arena.alloc(PtrOrigin, bases.len);
                            for (bases, 0..) |bo, i| {
                                const bp = try bo.effectivePath(self.arena);
                                out[i] = .{
                                    .alloc_idx = bo.alloc_idx,
                                    .is_partial = true,
                                    .path = try appendPathElem(self.arena, bp, @intCast(f.index)),
                                    .has_untracked_offset = ptr.byte_offset != 0 or slice_len != null,
                                    .is_elem_view = slice_len != null,
                                    .mal_depths = if (is_header_field)
                                        try appendDepth(self.arena, bo.mal_depths, @intCast(bp.len))
                                    else
                                        bo.mal_depths,
                                };
                            }
                            const fr = try OriginList.fromSlice(self.arena, out);
                            break :blk .{
                                .ptr_taint = .{
                                    .mal_bytes = is_header_field or base_val.ptr_taint.mal_bytes,
                                    .always_uninit = base_val.ptr_taint.always_uninit,
                                },
                                .origins = fr,
                            };
                        }
                        if (is_header_field and base_target.mal_bytes_undef and ptr.byte_offset == 0 and slice_len == null) {
                            break :blk .{ .ptr_taint = .{ .mal_bytes = true, .always_uninit = true } };
                        }
                        const proj = try projectVal(self.arena, base_target, @intCast(f.index));
                        const inherited_uninit = if (base_val.deref == null) base_val.ptr_taint.always_uninit else false;
                        if (field_ty_opt) |fty| {
                            if (ptr.byte_offset != 0 or slice_len != null or (ptr_ty.zigTypeTag(self.zcu) == .pointer and ptr_ty.ptrSize(self.zcu) == .one and ptr_ty.childType(self.zcu).toIntern() != fty.toIntern())) {
                                var stepped = try self.stepValAtByteOffset(proj, fty, ptr_ty, ptr.byte_offset, slice_len, null);
                                if (inherited_uninit) stepped.ptr_taint.always_uninit = true;
                                break :blk stepped;
                            }
                        }
                        break :blk self.makePtrToTarget(proj, field_ty_opt, inherited_uninit);
                    },
                    .arr_elem => |e| blk: {
                        const base_val = try self.fromIpPtr(e.base, null, depth + 1, ptr_depth);
                        const base_target = targetVal(base_val);
                        const base_ty = Value.fromInterned(e.base).typeOf(self.zcu);
                        if (!base_val.origins.isEmpty()) {
                            if (slice_len == 0) break :blk .{};
                            const is_elem_view = slice_len != null or self.isPtrToNonArray(base_ty);
                            const bases = base_val.origins.slice();
                            const out = try self.arena.alloc(PtrOrigin, bases.len);
                            for (bases, 0..) |bo, i| {
                                out[i] = .{
                                    .alloc_idx = bo.alloc_idx,
                                    .is_partial = true,
                                    .path = if (bo.is_elem_view or self.isPtrToNonArray(base_ty))
                                        bo.path
                                    else
                                        try appendPathElem(self.arena, bo.path, if (slice_len != null or bo.has_untracked_offset) null else std.math.cast(u32, e.index)),
                                    .has_untracked_offset = bo.has_untracked_offset or ptr.byte_offset != 0 or slice_len != null,
                                    .is_elem_view = bo.is_elem_view or is_elem_view,
                                    .mal_depths = bo.mal_depths,
                                };
                            }
                            const fr = try OriginList.fromSlice(self.arena, out);
                            break :blk .{
                                .ptr_taint = .{
                                    .mal_bytes = base_val.ptr_taint.mal_bytes,
                                    .always_uninit = base_val.ptr_taint.always_uninit,
                                },
                                .origins = fr,
                            };
                        }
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
                                .ptr_taint = .{ .always_uninit = (base_val.deref == null and base_val.ptr_taint.always_uninit) or base_target.kind != .defined },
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
                        const inherited_uninit = if (base_val.deref == null) base_val.ptr_taint.always_uninit else false;
                        if (view_len) |vlen| {
                            var slv = try self.sliceValRange(base_target, arr_elem_ty, e.index, vlen);
                            if (inherited_uninit) slv.ptr_taint.always_uninit = true;
                            break :blk slv;
                        }
                        const proj = try projectVal(self.arena, base_target, std.math.cast(u32, e.index));
                        if (ptr.byte_offset != 0 and arr_elem_ty != null) {
                            var stepped = try self.stepValAtByteOffset(proj, arr_elem_ty.?, ptr_ty, ptr.byte_offset, slice_len, null);
                            if (inherited_uninit) stepped.ptr_taint.always_uninit = true;
                            break :blk stepped;
                        }
                        break :blk self.makePtrToTarget(proj, arr_elem_ty, inherited_uninit);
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

    /// Key identifying a concrete pointer-origin projection inside a fixed `StateVec` for
    /// cycle-safe traversal in `valHasAlwaysUninit` and `checkValNestedReads`.
    ///
    /// Why: Keying only by `alloc_idx` would be unsound for partial paths (visiting field 0
    /// of a slot must not suppress visiting an uninitialized field 1 of the same slot), and
    /// omitting `ty` would be unsound across reinterpreted pointers (visiting a slot as `u8`
    /// must not suppress visiting it as a struct containing pointer fields).
    const OriginTargetKey = struct {
        alloc_idx: u32,
        path: []const ?u32,
        ty: InternPool.Index,
    };

    const OriginTargetContext = struct {
        pub fn hash(_: @This(), k: OriginTargetKey) u64 {
            var h = std.hash.Wyhash.init(0);
            h.update(std.mem.asBytes(&k.alloc_idx));
            h.update(std.mem.asBytes(&k.ty));
            const len: u64 = k.path.len;
            h.update(std.mem.asBytes(&len));
            for (k.path) |step| {
                const enc: u64 = if (step) |idx| (@as(u64, idx) << 1) | 1 else 0;
                h.update(std.mem.asBytes(&enc));
            }
            return h.final();
        }

        pub fn eql(_: @This(), a: OriginTargetKey, b: OriginTargetKey) bool {
            return a.alloc_idx == b.alloc_idx and a.ty == b.ty and pathEql(a.path, b.path);
        }
    };

    const DerefTargetKey = struct {
        deref: usize,
        ty: InternPool.Index,
    };

    /// Stack-first visited set for `UninitChecker` pointer traversals over potentially cyclic
    /// `AbsVal` / `StateVec` graphs.
    ///
    /// Why: Cyclic doubly-linked structures (`prev: ?*Node, next: ?*Node`) branch across
    /// multiple origins and pointer fields; without a visited set, a depth-16 traversal
    /// explodes exponentially (`O((m*f)^8)`) and hangs compilation.
    ///
    /// How: Both `valHasAlwaysUninit` and `checkValNestedReads` are monotone OR-searches
    /// executed iteratively without depth truncation over a fixed `state: *const StateVec`.
    /// Every expanded target `(alloc_idx, eff_path, child_ty)` or `(deref_ptr, child_ty)` is
    /// permanently marked (never unmarked on backtrack): if a target yields no error on its
    /// first full expansion, revisiting it can never yield an error, and eliminating depth
    /// cutoffs prevents depth-cutoff staleness. Small traversals stay in stack-resident
    /// arrays (zero heap allocations) and spill to hash maps on `gpa` only when exceeded.
    const PtrTargetVisited = struct {
        const origin_inline_cap = 16;
        const deref_inline_cap = 8;

        origin_inline: [origin_inline_cap]OriginTargetKey = undefined,
        origin_inline_len: u8 = 0,
        origin_spilled: std.HashMapUnmanaged(OriginTargetKey, void, OriginTargetContext, 80) = .empty,

        deref_inline: [deref_inline_cap]DerefTargetKey = undefined,
        deref_inline_len: u8 = 0,
        deref_spilled: std.AutoHashMapUnmanaged(DerefTargetKey, void) = .empty,

        fn deinit(self: *PtrTargetVisited, gpa: Allocator) void {
            self.origin_spilled.deinit(gpa);
            self.deref_spilled.deinit(gpa);
        }

        fn insertOrigin(self: *PtrTargetVisited, gpa: Allocator, key: OriginTargetKey) Allocator.Error!bool {
            if (self.origin_spilled.capacity() == 0) {
                for (self.origin_inline[0..self.origin_inline_len]) |existing| {
                    if (OriginTargetContext.eql(.{}, existing, key)) return false;
                }
                if (self.origin_inline_len < origin_inline_cap) {
                    self.origin_inline[self.origin_inline_len] = key;
                    self.origin_inline_len += 1;
                    return true;
                }
                try self.origin_spilled.ensureTotalCapacity(gpa, origin_inline_cap * 2);
                for (self.origin_inline[0..self.origin_inline_len]) |existing| {
                    self.origin_spilled.putAssumeCapacityNoClobber(existing, {});
                }
                self.origin_spilled.putAssumeCapacityNoClobber(key, {});
                return true;
            }
            const gop = try self.origin_spilled.getOrPut(gpa, key);
            return !gop.found_existing;
        }

        fn insertDeref(self: *PtrTargetVisited, gpa: Allocator, key: DerefTargetKey) Allocator.Error!bool {
            if (self.deref_spilled.capacity() == 0) {
                for (self.deref_inline[0..self.deref_inline_len]) |existing| {
                    if (existing.deref == key.deref and existing.ty == key.ty) return false;
                }
                if (self.deref_inline_len < deref_inline_cap) {
                    self.deref_inline[self.deref_inline_len] = key;
                    self.deref_inline_len += 1;
                    return true;
                }
                try self.deref_spilled.ensureTotalCapacity(gpa, deref_inline_cap * 2);
                for (self.deref_inline[0..self.deref_inline_len]) |existing| {
                    self.deref_spilled.putAssumeCapacityNoClobber(existing, {});
                }
                self.deref_spilled.putAssumeCapacityNoClobber(key, {});
                return true;
            }
            const gop = try self.deref_spilled.getOrPut(gpa, key);
            return !gop.found_existing;
        }
    };

    /// Returns true if `root_val` (typed as `root_ty_opt`) contains or can reach any
    /// always-uninitialized pointer/buffer target within `state`.
    ///
    /// Why/How: Fast-paths scalar values without allocating stack worklists. For pointer
    /// and aggregate values, runs an iterative worklist DFS with `PtrTargetVisited` so
    /// cyclic slot-origin graphs terminate in `O(V + E)` without depth-cutoff staleness,
    /// while still evaluating per-origin taint/partial-slot predicates on every edge.
    fn valHasAlwaysUninit(self: *UninitChecker, state: *const StateVec, root_val: AbsVal, root_ty_opt: ?Type) Allocator.Error!bool {
        const root_ty = root_ty_opt orelse return root_val.ptr_taint.always_uninit or root_val.ptr_taint.mal_bytes;
        if (isPoisonOrNone(root_ty)) return root_val.ptr_taint.always_uninit or root_val.ptr_taint.mal_bytes;
        const root_eff = unwrapOptErrType(self.zcu, root_ty);
        if (isPoisonOrNone(root_eff)) return root_val.ptr_taint.always_uninit or root_val.ptr_taint.mal_bytes;
        if (isOutSliceStructType(self.zcu, root_eff) or
            isIoWriterStructType(self.zcu, root_eff) or
            isIoReaderStructType(self.zcu, root_eff) or
            isBoundedArrayStructType(self.zcu, root_eff) or
            isMultiArrayListStructType(self.zcu, root_eff))
        {
            return false;
        }
        if (root_val.ptr_taint.always_uninit or root_val.ptr_taint.mal_bytes) return true;
        switch (root_eff.zigTypeTag(self.zcu)) {
            .pointer, .@"struct", .@"union", .array, .vector => {},
            else => return false,
        }
        return self.valHasAlwaysUninitWorklist(state, root_val, root_eff);
    }

    /// Stack-first LIFO work stack for iterative value traversals (`valHasAlwaysUninit`,
    /// `checkValNestedReads`), spilling to `std.ArrayList` backed by `gpa` only past `cap`.
    fn SmallWorkStack(comptime T: type, comptime cap: usize) type {
        return struct {
            inline_items: [cap]T = undefined,
            inline_len: usize = 0,
            spilled: std.ArrayList(T) = .empty,

            fn deinit(self: *@This(), gpa: Allocator) void {
                self.spilled.deinit(gpa);
            }

            fn push(self: *@This(), gpa: Allocator, item: T) Allocator.Error!void {
                if (self.spilled.capacity == 0) {
                    if (self.inline_len < cap) {
                        self.inline_items[self.inline_len] = item;
                        self.inline_len += 1;
                        return;
                    }
                    try self.spilled.ensureTotalCapacity(gpa, cap * 2);
                    self.spilled.appendSliceAssumeCapacity(self.inline_items[0..self.inline_len]);
                    self.inline_len = 0;
                    self.spilled.appendAssumeCapacity(item);
                    return;
                }
                try self.spilled.append(gpa, item);
            }

            fn pop(self: *@This()) ?T {
                if (self.spilled.capacity != 0) return self.spilled.pop();
                if (self.inline_len == 0) return null;
                self.inline_len -= 1;
                return self.inline_items[self.inline_len];
            }
        };
    }

    fn valHasAlwaysUninitWorklist(self: *UninitChecker, state: *const StateVec, root_val: AbsVal, root_eff: Type) Allocator.Error!bool {
        const WorkItem = struct {
            val: AbsVal,
            ty: ?Type,
        };
        const gpa = self.zcu.gpa;
        const ip = &self.zcu.intern_pool;

        var visited: PtrTargetVisited = .{};
        defer visited.deinit(gpa);

        var worklist: SmallWorkStack(WorkItem, 16) = .{};
        defer worklist.deinit(gpa);
        try worklist.push(gpa, .{ .val = root_val, .ty = root_eff });

        while (worklist.pop()) |item| {
            const val = item.val;
            const ty = item.ty orelse {
                if (val.ptr_taint.always_uninit or val.ptr_taint.mal_bytes) return true;
                continue;
            };
            if (isPoisonOrNone(ty)) {
                if (val.ptr_taint.always_uninit or val.ptr_taint.mal_bytes) return true;
                continue;
            }
            const eff = unwrapOptErrType(self.zcu, ty);
            if (isPoisonOrNone(eff)) {
                if (val.ptr_taint.always_uninit or val.ptr_taint.mal_bytes) return true;
                continue;
            }
            if (isOutSliceStructType(self.zcu, eff) or
                isIoWriterStructType(self.zcu, eff) or
                isIoReaderStructType(self.zcu, eff) or
                isBoundedArrayStructType(self.zcu, eff) or
                isMultiArrayListStructType(self.zcu, eff))
            {
                continue;
            }
            if (val.ptr_taint.always_uninit or val.ptr_taint.mal_bytes) return true;

            switch (eff.zigTypeTag(self.zcu)) {
                .pointer => {
                    const child_ty = eff.childType(self.zcu);
                    if (!val.origins.isEmpty()) {
                        for (val.origins.slice()) |origin| {
                            if (origin.alloc_idx >= state.slots.items.len) continue;
                            const slot = state.slots.items[origin.alloc_idx];
                            if (!slot.is_zest or slot.is_heap_alloc) continue;
                            const eff_path = try origin.effectivePath(self.arena);
                            if (val.ptr_taint.mal_bytes and origin.mal_depths.len > 0 and
                                hasMalBytesAtDepths(slot.val, eff_path, origin.mal_depths, 0))
                            {
                                return true;
                            }
                            if (slot.state != .init and !(origin.is_partial and !hasUndefAtPath(slot.val, eff_path))) {
                                return true;
                            }
                            if (!isPoisonOrNone(child_ty)) {
                                if (try visited.insertOrigin(gpa, .{
                                    .alloc_idx = origin.alloc_idx,
                                    .path = eff_path,
                                    .ty = child_ty.toIntern(),
                                })) {
                                    const target_v = try projectPath(self.arena, slot.val, eff_path);
                                    try worklist.push(gpa, .{ .val = target_v, .ty = child_ty });
                                }
                            }
                        }
                    } else if (val.deref) |d| {
                        if (!isPoisonOrNone(child_ty)) {
                            if (try visited.insertDeref(gpa, .{
                                .deref = @intFromPtr(d),
                                .ty = child_ty.toIntern(),
                            })) {
                                try worklist.push(gpa, .{ .val = d.*, .ty = child_ty });
                            }
                        }
                    }
                },
                .@"struct" => {
                    for (val.fields) |f| {
                        if (f.index) |fi| {
                            const fty: ?Type = if (eff.isTuple(self.zcu)) blk: {
                                const tts = ip.indexToKey(eff.toIntern()).tuple_type.types.get(ip);
                                break :blk if (fi < tts.len and tts[fi] != .none) .fromInterned(tts[fi]) else null;
                            } else if (ip.indexToKey(eff.toIntern()) == .struct_type and fi < eff.structFieldCount(self.zcu))
                                eff.fieldType(fi, self.zcu)
                            else
                                null;
                            try worklist.push(gpa, .{ .val = f.val, .ty = fty });
                        } else if (f.val.ptr_taint.always_uninit or f.val.ptr_taint.mal_bytes) {
                            return true;
                        }
                    }
                },
                .@"union" => {
                    for (val.fields) |f| {
                        if (f.index) |fi| {
                            const fty: ?Type = if (self.zcu.typeToUnion(eff)) |un_obj|
                                (if (fi < un_obj.field_types.len) eff.fieldType(fi, self.zcu) else null)
                            else
                                null;
                            try worklist.push(gpa, .{ .val = f.val, .ty = fty });
                        } else if (f.val.ptr_taint.always_uninit or f.val.ptr_taint.mal_bytes) {
                            return true;
                        }
                    }
                },
                .array, .vector => {
                    const elem_ty = eff.childType(self.zcu);
                    for (val.fields) |f| {
                        try worklist.push(gpa, .{ .val = f.val, .ty = elem_ty });
                    }
                },
                else => {},
            }
        }
        return false;
    }

    fn checkValReturnedDefined(self: *UninitChecker, state: *const StateVec, val: AbsVal, ret_ty: ?Type, report_errors: bool) Zcu.SemaError!void {
        if (!report_errors or !self.cur_is_zest) return;
        if (val.kind != .defined) {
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
        if (try self.valHasAlwaysUninit(state, val, ret_ty)) {
            return reportError(
                self.zcu,
                self.anal_unit,
                self.resolveLoc(self.currentLoc()),
                null,
                "zest.uninit.read: returning pointer or slice to uninitialized memory",
                .{},
            );
        }
    }

    const CanonicalPtrKey = struct {
        root: Air.Inst.Ref,
        path: []const ?u32,
    };

    fn canonicalPtrKey(self: *const UninitChecker, ref: Air.Inst.Ref) Allocator.Error!CanonicalPtrKey {
        const air = self.air;
        const tags = air.instructions.items(.tag);
        const datas = air.instructions.items(.data);
        const ip = &self.zcu.intern_pool;

        var rev_steps: std.ArrayList(?u32) = .empty;
        var cur = ref;
        var steps: usize = 0;
        while (steps < 64) : (steps += 1) {
            const inst = cur.toIndex() orelse break;
            const tag = tags[@backingInt(inst)];
            const data = datas[@backingInt(inst)];
            switch (tag) {
                .struct_field_ptr_index_0 => {
                    try rev_steps.append(self.arena, 0);
                    cur = data.ty_op.operand;
                },
                .struct_field_ptr_index_1 => {
                    try rev_steps.append(self.arena, 1);
                    cur = data.ty_op.operand;
                },
                .struct_field_ptr_index_2 => {
                    try rev_steps.append(self.arena, 2);
                    cur = data.ty_op.operand;
                },
                .struct_field_ptr_index_3 => {
                    try rev_steps.append(self.arena, 3);
                    cur = data.ty_op.operand;
                },
                .struct_field_ptr => {
                    const extra = air.extraData(Air.StructField, data.ty_pl.payload).data;
                    try rev_steps.append(self.arena, extra.field_index);
                    cur = extra.struct_operand;
                },
                .ptr_elem_ptr => {
                    const bin = air.extraData(Air.Bin, data.ty_pl.payload).data;
                    const idx_const: ?u32 = if (bin.rhs.toInterned()) |idx_ip| blk: {
                        if (!ip.isUndef(idx_ip) and ip.indexToKey(idx_ip) == .int) {
                            const val = Value.fromInterned(idx_ip).getUnsignedInt(self.zcu) orelse break :blk null;
                            break :blk std.math.cast(u32, val);
                        }
                        break :blk null;
                    } else null;
                    try rev_steps.append(self.arena, idx_const);
                    cur = bin.lhs;
                },
                .slice_elem_ptr => {
                    const bin = air.extraData(Air.Bin, data.ty_pl.payload).data;
                    try rev_steps.append(self.arena, null);
                    cur = bin.lhs;
                },
                .optional_payload_ptr,
                .optional_payload_ptr_set,
                .unwrap_errunion_payload_ptr,
                .errunion_payload_ptr_set,
                .ptr_cast,
                .addrspace_cast,
                => {
                    cur = data.ty_op.operand;
                },
                else => break,
            }
        }
        const path = try self.arena.alloc(?u32, rev_steps.items.len);
        for (rev_steps.items, 0..) |step, i| {
            path[rev_steps.items.len - 1 - i] = step;
        }
        return .{ .root = cur, .path = path };
    }

    fn startPendingRls(
        self: *UninitChecker,
        state: *StateVec,
        ptr_ref: Air.Inst.Ref,
        ptr_val: AbsVal,
        target_ty: Type,
    ) Allocator.Error!void {
        if (!self.cur_is_zest) return;
        const key = try self.canonicalPtrKey(ptr_ref);
        for (state.pending_rls) |p| {
            if (p.root == key.root and pathIsPrefix(p.path, key.path) and !pathEql(p.path, key.path)) {
                return;
            }
        }
        var saved: std.ArrayList(SavedRlsOrigin) = .empty;
        if (ptr_val.origins.count() > 1) {
            for (ptr_val.origins.slice()) |o| {
                if (o.alloc_idx >= state.slots.items.len) continue;
                const slot = state.slots.items[o.alloc_idx];
                const eff_path = try o.effectivePath(self.arena);
                try saved.append(self.arena, .{
                    .alloc_idx = o.alloc_idx,
                    .is_partial = o.is_partial,
                    .path = eff_path,
                    .pre_state = slot.state,
                    .pre_val = slot.val,
                    .pre_undef_loc = slot.undef_loc,
                });
            }
        }
        const new_entry: PendingRlsTarget = .{
            .root = key.root,
            .path = key.path,
            .ty = target_ty,
            .val = .{ .kind = .undef },
            .undef_loc = self.currentLoc(),
            .saved_origins = saved.items,
        };
        var out: std.ArrayList(PendingRlsTarget) = .empty;
        var replaced = false;
        for (state.pending_rls) |p| {
            if (p.root == key.root and pathEql(p.path, key.path)) {
                try out.append(self.arena, new_entry);
                replaced = true;
            } else {
                try out.append(self.arena, p);
            }
        }
        if (!replaced) try out.append(self.arena, new_entry);
        state.pending_rls = out.items;
    }

    fn updatePendingRls(
        self: *UninitChecker,
        state: *StateVec,
        dst_ref: Air.Inst.Ref,
        write_val: AbsVal,
    ) Allocator.Error!void {
        if (state.pending_rls.len == 0) return;
        const dst_key = try self.canonicalPtrKey(dst_ref);
        var next_pending: std.ArrayList(PendingRlsTarget) = .empty;
        for (state.pending_rls) |p| {
            if (p.root == dst_key.root and pathIsPrefix(p.path, dst_key.path)) {
                const rel_path = dst_key.path[p.path.len..];
                const exact = !pathHasWildcard(rel_path);
                var updated = p;
                updated.val = try writeValAtPathTyped(self.arena, self.zcu, p.val, p.ty, rel_path, write_val, exact);
                const complete = updated.val.kind == .defined and
                    !updated.val.mal_bytes_undef and
                    !(try self.valHasAlwaysUninit(state, updated.val, updated.ty));
                if (complete) {
                    for (updated.saved_origins) |so| {
                        if (so.alloc_idx >= state.slots.items.len) continue;
                        const slot = &state.slots.items[so.alloc_idx];
                        if (slot.state == .init) continue;
                        if (so.pre_state == .init) {
                            slot.state = .init;
                            slot.undef_loc = null;
                            slot.val = so.pre_val;
                        } else if (!so.is_partial) {
                            slot.val = try joinVal(self.arena, so.pre_val, updated.val);
                            slot.state = if (so.pre_state == .uninit) .maybe_init else so.pre_state;
                            slot.undef_loc = so.pre_undef_loc;
                        } else {
                            slot.val = try writeValAtPathTyped(self.arena, self.zcu, so.pre_val, slot.ty, so.path, updated.val, false);
                            slot.state = if (so.pre_state == .uninit) .partial else so.pre_state;
                            slot.undef_loc = so.pre_undef_loc;
                        }
                    }
                    continue;
                }
                try next_pending.append(self.arena, updated);
            } else {
                try next_pending.append(self.arena, p);
            }
        }
        state.pending_rls = next_pending.items;
    }

    fn checkRead(self: *UninitChecker, state: *const StateVec, ptr_ref: Air.Inst.Ref, report_errors: bool) Zcu.SemaError!void {
        if (!report_errors) return;
        if (ptr_ref.toIndex()) |ptr_inst| {
            if (self.elem_ptr_slots.get(ptr_inst)) |slot_idx| {
                if (slot_idx < state.slots.items.len) {
                    const slot = state.slots.items[slot_idx];
                    switch (slot.state) {
                        .init => {
                            const ptr_val = self.getVal(ptr_ref) catch AbsVal{};
                            if (!ptr_val.ptr_taint.mal_bytes and !ptr_val.ptr_taint.always_uninit and ptr_val.origins.count() == 1) {
                                const bo = ptr_val.origins.items[0];
                                if (bo.alloc_idx < state.slots.items.len) {
                                    const bslot = state.slots.items[bo.alloc_idx];
                                    if (bslot.state == .init or bslot.state == .partial) return;
                                }
                            }
                        },
                        .uninit, .partial => {
                            if (slot.var_name) |name| {
                                return self.reportUninitRead(
                                    slot.undef_loc,
                                    "initialized to 'undefined' here",
                                    "zest.uninit.read: read of uninitialized variable '{s}'",
                                    .{name},
                                );
                            }
                            return self.reportUninitRead(
                                slot.undef_loc,
                                "initialized to 'undefined' here",
                                "zest.uninit.read: read of uninitialized memory",
                                .{},
                            );
                        },
                        .maybe_init => {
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
        }
        const ptr_val = try self.getVal(ptr_ref);
        try self.checkReadVal(state, ptr_val, report_errors);
        if ((self.cur_is_zest or self.enclosing_is_zest) and state.pending_rls.len > 0 and ptr_val.origins.isEmpty()) {
            const read_key = try self.canonicalPtrKey(ptr_ref);
            for (state.pending_rls) |p| {
                if (p.root != read_key.root) continue;
                const is_uninit_pending = if (pathIsPrefix(p.path, read_key.path))
                    hasUndefAtPath(p.val, read_key.path[p.path.len..])
                else if (pathIsPrefix(read_key.path, p.path))
                    p.val.kind != .defined
                else
                    false;
                if (is_uninit_pending) {
                    return self.reportUninitRead(
                        p.undef_loc,
                        "payload set with uninitialized value here",
                        "zest.uninit.read: read of uninitialized memory",
                        .{},
                    );
                }
            }
        }
    }

    fn checkReadVal(self: *UninitChecker, state: *const StateVec, ptr_val: AbsVal, report_errors: bool) Zcu.SemaError!void {
        if (!report_errors) return;
        if ((self.cur_is_zest or self.enclosing_is_zest) and ptr_val.ptr_taint.always_uninit) {
            return self.reportUninitRead(
                null,
                "",
                "zest.uninit.read: read of uninitialized buffer",
                .{},
            );
        }
        if (ptr_val.origins.isEmpty()) return;
        for (ptr_val.origins.slice()) |origin| {
            if (origin.alloc_idx >= state.slots.items.len) continue;
            const slot = state.slots.items[origin.alloc_idx];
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
                    if (slot.var_name) |name| {
                        return self.reportUninitRead(
                            slot.undef_loc,
                            "initialized to 'undefined' here",
                            "zest.uninit.read: read of uninitialized variable '{s}'",
                            .{name},
                        );
                    }
                    return self.reportUninitRead(
                        slot.undef_loc,
                        "initialized to 'undefined' here",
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

    /// Checks all nested pointer values reachable from `root_val` (typed as `root_ty`)
    /// via `checkReadVal`, reporting the first uninitialized read error encountered.
    ///
    /// Why/How: Sibling of `valHasAlwaysUninit` that previously recursed up to `depth >= 16`
    /// without a visited set, causing exponential hangs on cyclic doubly-linked structures
    /// passed as call arguments. Uses an iterative LIFO worklist + `PtrTargetVisited` (keyed
    /// by `(alloc_idx, eff_path, child_ty)` and `(deref_ptr, child_ty)`), pushing children in
    /// reverse order so left-to-right DFS error order is preserved while breaking all cycles
    /// in `O(V + E)` with no depth-cutoff staleness.
    fn checkValNestedReads(
        self: *UninitChecker,
        state: *const StateVec,
        root_val: AbsVal,
        root_ty: Type,
        report_errors: bool,
    ) Zcu.SemaError!void {
        if (!report_errors or !self.cur_is_zest or isPoisonOrNone(root_ty)) return;
        const root_eff = unwrapOptErrType(self.zcu, root_ty);
        if (isPoisonOrNone(root_eff)) return;
        if (isOutSliceStructType(self.zcu, root_eff) or
            isIoWriterStructType(self.zcu, root_eff) or
            isIoReaderStructType(self.zcu, root_eff) or
            isBoundedArrayStructType(self.zcu, root_eff) or
            isMultiArrayListStructType(self.zcu, root_eff))
        {
            return;
        }
        switch (root_eff.zigTypeTag(self.zcu)) {
            .pointer, .@"struct", .@"union", .array, .vector => {},
            else => return,
        }
        try self.checkValNestedReadsWorklist(state, root_val, root_eff, report_errors);
    }

    fn checkValNestedReadsWorklist(
        self: *UninitChecker,
        state: *const StateVec,
        root_val: AbsVal,
        root_eff: Type,
        report_errors: bool,
    ) Zcu.SemaError!void {
        const WorkItem = struct {
            val: AbsVal,
            ty: Type,
        };
        const gpa = self.zcu.gpa;
        const ip = &self.zcu.intern_pool;

        var visited: PtrTargetVisited = .{};
        defer visited.deinit(gpa);

        var worklist: SmallWorkStack(WorkItem, 16) = .{};
        defer worklist.deinit(gpa);
        try worklist.push(gpa, .{ .val = root_val, .ty = root_eff });

        while (worklist.pop()) |item| {
            const val = item.val;
            const ty = item.ty;
            if (isPoisonOrNone(ty)) continue;
            const eff = unwrapOptErrType(self.zcu, ty);
            if (isPoisonOrNone(eff)) continue;
            if (isOutSliceStructType(self.zcu, eff) or
                isIoWriterStructType(self.zcu, eff) or
                isIoReaderStructType(self.zcu, eff) or
                isBoundedArrayStructType(self.zcu, eff) or
                isMultiArrayListStructType(self.zcu, eff))
            {
                continue;
            }
            switch (eff.zigTypeTag(self.zcu)) {
                .pointer => {
                    try self.checkReadVal(state, val, report_errors);
                    const child_ty = eff.childType(self.zcu);
                    if (!isPoisonOrNone(child_ty) and
                        ZestCommon.typeCanContainPtrOrSlice(child_ty, self.zcu, 0, .{ .unknown_fallback = true }))
                    {
                        if (!val.origins.isEmpty()) {
                            const origins = val.origins.slice();
                            var oi: usize = origins.len;
                            while (oi > 0) {
                                oi -= 1;
                                const origin = origins[oi];
                                if (origin.alloc_idx >= state.slots.items.len) continue;
                                const eff_path = try origin.effectivePath(self.arena);
                                if (try visited.insertOrigin(gpa, .{
                                    .alloc_idx = origin.alloc_idx,
                                    .path = eff_path,
                                    .ty = child_ty.toIntern(),
                                })) {
                                    const target_v = try projectPath(self.arena, state.slots.items[origin.alloc_idx].val, eff_path);
                                    try worklist.push(gpa, .{ .val = target_v, .ty = child_ty });
                                }
                            }
                        } else if (val.deref) |d| {
                            if (try visited.insertDeref(gpa, .{
                                .deref = @intFromPtr(d),
                                .ty = child_ty.toIntern(),
                            })) {
                                try worklist.push(gpa, .{ .val = d.*, .ty = child_ty });
                            }
                        }
                    }
                },
                .@"struct" => {
                    if (!ZestCommon.typeCanContainPtrOrSlice(eff, self.zcu, 0, .{ .unknown_fallback = true }) and
                        val.fields.len == 0)
                    {
                        continue;
                    }
                    if (eff.isTuple(self.zcu)) {
                        const tts = ip.indexToKey(eff.toIntern()).tuple_type.types.get(ip);
                        var i: usize = tts.len;
                        while (i > 0) {
                            i -= 1;
                            const fty_ip = tts[i];
                            if (fty_ip == .none) continue;
                            const fty: Type = .fromInterned(fty_ip);
                            if (fty.comptimeOnly(self.zcu) or !fty.hasRuntimeBits(self.zcu)) continue;
                            const fv = try projectVal(self.arena, val, @intCast(i));
                            try worklist.push(gpa, .{ .val = fv, .ty = fty });
                        }
                    } else if (ip.indexToKey(eff.toIntern()) == .struct_type) {
                        const st = ip.loadStructType(eff.toIntern());
                        if (!st.want_layout) continue;
                        const ftys = st.field_types.get(ip);
                        var i: usize = ftys.len;
                        while (i > 0) {
                            i -= 1;
                            const fty_ip = ftys[i];
                            if (fty_ip == .none) continue;
                            const fty: Type = .fromInterned(fty_ip);
                            if (fty.comptimeOnly(self.zcu) or !fty.hasRuntimeBits(self.zcu)) continue;
                            if (isNonZestOpaqueCtxField(self.zcu, eff, i)) continue;
                            const fv = try projectVal(self.arena, val, @intCast(i));
                            try worklist.push(gpa, .{ .val = fv, .ty = fty });
                        }
                    }
                },
                .@"union" => {
                    if (ip.indexToKey(eff.toIntern()) != .union_type) continue;
                    const un = ip.loadUnionType(eff.toIntern());
                    if (!un.want_layout) continue;
                    var fi_pos: usize = val.fields.len;
                    while (fi_pos > 0) {
                        fi_pos -= 1;
                        const f = val.fields[fi_pos];
                        if (f.index) |fi| {
                            if (fi < un.field_types.len) {
                                const fty = eff.fieldType(fi, self.zcu);
                                try worklist.push(gpa, .{ .val = f.val, .ty = fty });
                            }
                        } else {
                            const ftys = un.field_types.get(ip);
                            var ui: usize = ftys.len;
                            while (ui > 0) {
                                ui -= 1;
                                const fty_ip = ftys[ui];
                                if (fty_ip == .none) continue;
                                try worklist.push(gpa, .{ .val = f.val, .ty = .fromInterned(fty_ip) });
                            }
                        }
                    }
                },
                .array, .vector => {
                    const elem_ty = eff.childType(self.zcu);
                    if (!ZestCommon.typeCanContainPtrOrSlice(elem_ty, self.zcu, 0, .{ .unknown_fallback = true }) and
                        val.fields.len == 0)
                    {
                        continue;
                    }
                    var fi_pos: usize = val.fields.len;
                    while (fi_pos > 0) {
                        fi_pos -= 1;
                        try worklist.push(gpa, .{ .val = val.fields[fi_pos].val, .ty = elem_ty });
                    }
                },
                else => {},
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

        for (ref_val.origins.slice()) |so| {
            if (so.alloc_idx >= state.slots.items.len) continue;
            const slot = state.slots.items[so.alloc_idx];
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

    fn widenModified(
        arena: Allocator,
        zcu: *Zcu,
        header: *StateVec,
        repeat: *const StateVec,
        modified: []const bool,
        wrote_non_defined: []const bool,
        fallback_loc: DbgLoc,
    ) Allocator.Error!void {
        const n = @min(header.slots.items.len, repeat.slots.items.len);
        for (header.slots.items[0..n], repeat.slots.items[0..n], 0..) |*h, r, i| {
            const is_mod = (i < modified.len and modified[i]) or h.state != r.state or !valEql(h.val, r.val);
            if (!is_mod) continue;

            const non_def = (i < wrote_non_defined.len and wrote_non_defined[i]) or
                h.state != .init or r.state != .init or
                h.val.kind != .defined or r.val.kind != .defined or
                h.val.mal_bytes_undef or r.val.mal_bytes_undef or
                hasAnyMalBytes(h.val) or hasAnyMalBytes(r.val);
            const can_carry_ptr = if (h.ty) |ty|
                (ZestCommon.typeCanContainPtrOrSlice(ty, zcu, 0, .{ .unknown_fallback = true }) or
                    typeMayContainUntrustedZestContainer(zcu, ty))
            else
                true;
            if (!non_def and !can_carry_ptr) continue;

            if (!non_def) {
                const eff_ty = if (h.ty) |ty| unwrapOptErrType(zcu, ty) else null;
                if (eff_ty != null and !isPoisonOrNone(eff_ty.?) and eff_ty.?.zigTypeTag(zcu) == .pointer) {
                    h.val = .{
                        .kind = .defined,
                        .is_untrusted_container = h.val.is_untrusted_container or r.val.is_untrusted_container,
                        .ptr_taint = .{ .always_uninit = true },
                        .deref = try allocVal(arena, .{ .kind = .undef, .ptr_taint = .{ .always_uninit = true } }),
                    };
                } else {
                    h.val = .{
                        .kind = .defined,
                        .mal_bytes_undef = h.val.mal_bytes_undef or r.val.mal_bytes_undef,
                        .is_untrusted_container = true,
                        .ptr_taint = .{ .always_uninit = true, .mal_bytes = true },
                        .deref = try allocVal(arena, .{ .kind = .undef, .ptr_taint = .{ .always_uninit = true } }),
                        .fields = try arena.dupe(FieldVal, &.{.{
                            .index = null,
                            .val = .{
                                .kind = .defined,
                                .is_untrusted_container = true,
                                .ptr_taint = .{ .always_uninit = true, .mal_bytes = true },
                                .deref = try allocVal(arena, .{ .kind = .undef, .ptr_taint = .{ .always_uninit = true } }),
                            },
                        }}),
                    };
                }
                if (h.undef_loc == null) h.undef_loc = r.undef_loc orelse fallback_loc;
                continue;
            }

            if (h.state != r.state or h.state != .init) {
                h.state = .maybe_init;
            }
            h.const_int = null;
            const w_kind: ValKind = if (h.state == .maybe_init or h.val.kind == .undef or r.val.kind == .undef)
                .undef
            else
                .partial_undef;
            h.val = .{
                .kind = w_kind,
                .mal_bytes_undef = h.val.mal_bytes_undef or r.val.mal_bytes_undef,
                .is_untrusted_container = h.val.is_untrusted_container or r.val.is_untrusted_container,
                .ptr_taint = .{ .always_uninit = true },
                .fields = try arena.dupe(FieldVal, &.{.{
                    .index = null,
                    .val = .{ .kind = .undef, .ptr_taint = .{ .always_uninit = true } },
                }}),
            };
            if (h.undef_loc == null) h.undef_loc = r.undef_loc orelse fallback_loc;
        }
    }

    const FullArrayLoopCandidate = struct {
        base_slot: u32,
        elem_slot: u32,
        idx_slot: u32,
        idx_store_inst: Air.Inst.Index,
        normal_exit_br: Air.Inst.Index,
    };

    fn isDbgOrNop(tag: Air.Inst.Tag) bool {
        return switch (tag) {
            .dbg_stmt, .dbg_empty_stmt, .dbg_var_ptr, .dbg_var_val, .dbg_arg_inline => true,
            else => false,
        };
    }

    fn unwrapInternedUint(self: *const UninitChecker, ref: Air.Inst.Ref) ?u64 {
        const ip = &self.zcu.intern_pool;
        const ip_idx = ref.toInterned() orelse return null;
        if (ip.isUndef(ip_idx) or ip.indexToKey(ip_idx) != .int) return null;
        return Value.fromInterned(ip_idx).getUnsignedInt(self.zcu);
    }

    fn bodyHasBrToBlock(air: *const Air, body: []const Air.Inst.Index, target_block: Air.Inst.Index) bool {
        const tags = air.instructions.items(.tag);
        const datas = air.instructions.items(.data);
        for (body) |inst| {
            switch (tags[@backingInt(inst)]) {
                .br => {
                    if (datas[@backingInt(inst)].br.block_inst == target_block) return true;
                },
                .block, .loop => {
                    if (bodyHasBrToBlock(air, air.unwrapBlock(inst).body, target_block)) return true;
                },
                .dbg_inline_block => {
                    if (bodyHasBrToBlock(air, air.unwrapDbgBlock(inst).body, target_block)) return true;
                },
                .cond_br => {
                    const cb = air.unwrapCondBr(inst);
                    if (bodyHasBrToBlock(air, cb.then_body, target_block)) return true;
                    if (bodyHasBrToBlock(air, cb.else_body, target_block)) return true;
                },
                .switch_br, .loop_switch_br => {
                    const sw = air.unwrapSwitch(inst);
                    var it = sw.iterateCases();
                    while (it.next()) |c| {
                        if (bodyHasBrToBlock(air, c.body, target_block)) return true;
                    }
                    if (bodyHasBrToBlock(air, it.elseBody(), target_block)) return true;
                },
                .@"try", .try_cold => {
                    if (bodyHasBrToBlock(air, air.unwrapTry(inst).else_body, target_block)) return true;
                },
                .try_ptr, .try_ptr_cold => {
                    if (bodyHasBrToBlock(air, air.unwrapTryPtr(inst).else_body, target_block)) return true;
                },
                else => {},
            }
        }
        return false;
    }

    fn bodyHasOtherRepeat(
        air: *const Air,
        body: []const Air.Inst.Index,
        loop_inst: Air.Inst.Index,
        allowed_repeat: Air.Inst.Index,
    ) bool {
        const tags = air.instructions.items(.tag);
        const datas = air.instructions.items(.data);
        for (body) |inst| {
            switch (tags[@backingInt(inst)]) {
                .repeat => {
                    if (datas[@backingInt(inst)].repeat.loop_inst == loop_inst and inst != allowed_repeat) {
                        return true;
                    }
                },
                .block, .loop => {
                    if (bodyHasOtherRepeat(air, air.unwrapBlock(inst).body, loop_inst, allowed_repeat)) return true;
                },
                .dbg_inline_block => {
                    if (bodyHasOtherRepeat(air, air.unwrapDbgBlock(inst).body, loop_inst, allowed_repeat)) return true;
                },
                .cond_br => {
                    const cb = air.unwrapCondBr(inst);
                    if (bodyHasOtherRepeat(air, cb.then_body, loop_inst, allowed_repeat)) return true;
                    if (bodyHasOtherRepeat(air, cb.else_body, loop_inst, allowed_repeat)) return true;
                },
                .switch_br, .loop_switch_br => {
                    const sw = air.unwrapSwitch(inst);
                    var it = sw.iterateCases();
                    while (it.next()) |c| {
                        if (bodyHasOtherRepeat(air, c.body, loop_inst, allowed_repeat)) return true;
                    }
                    if (bodyHasOtherRepeat(air, it.elseBody(), loop_inst, allowed_repeat)) return true;
                },
                .@"try", .try_cold => {
                    if (bodyHasOtherRepeat(air, air.unwrapTry(inst).else_body, loop_inst, allowed_repeat)) return true;
                },
                .try_ptr, .try_ptr_cold => {
                    if (bodyHasOtherRepeat(air, air.unwrapTryPtr(inst).else_body, loop_inst, allowed_repeat)) return true;
                },
                else => {},
            }
        }
        return false;
    }

    fn matchFullArrayForLoop(
        self: *const UninitChecker,
        loop_inst: Air.Inst.Index,
        body: []const Air.Inst.Index,
        entry_state: *const StateVec,
    ) ?FullArrayLoopCandidate {
        const air = self.air;
        const tags = air.instructions.items(.tag);
        const datas = air.instructions.items(.data);

        // 1. Find `idx_load = load(_, idx_alloc)`, `iter_block = block(...)`,
        //    `add_inst = add(idx_load, 1)`, `store_inst = store(idx_alloc, add_inst)`,
        //    and `repeat_inst = repeat(loop_inst)` in `loop_inst`'s top-level body.
        var idx_load_opt: ?Air.Inst.Index = null;
        var idx_alloc_opt: ?Air.Inst.Index = null;
        var idx_slot: u32 = 0;
        var iter_block_idx: ?usize = null;

        for (body, 0..) |inst, bi| {
            const tag = tags[@backingInt(inst)];
            if (isDbgOrNop(tag)) continue;
            if (idx_load_opt == null and tag == .load) {
                const ptr_inst = datas[@backingInt(inst)].ty_op.operand.toIndex() orelse continue;
                const slot = self.alloc_indices.get(ptr_inst) orelse continue;
                if (slot >= entry_state.slots.items.len) continue;
                const s = entry_state.slots.items[slot];
                if (s.state == .init and s.const_int == 0) {
                    idx_load_opt = inst;
                    idx_alloc_opt = ptr_inst;
                    idx_slot = slot;
                }
                continue;
            }
            if (idx_load_opt != null and iter_block_idx == null and tag == .block) {
                iter_block_idx = bi;
                break;
            }
        }
        const idx_load = idx_load_opt orelse return null;
        const idx_alloc = idx_alloc_opt orelse return null;
        const ib_pos = iter_block_idx orelse return null;
        const iter_block_inst = body[ib_pos];

        // 2. Verify back-edge after `iter_block`: `add(idx_load, 1)`, `store(idx_alloc, add)`, `repeat(loop_inst)`.
        var add_inst_opt: ?Air.Inst.Index = null;
        var store_inst_opt: ?Air.Inst.Index = null;
        var repeat_inst_opt: ?Air.Inst.Index = null;

        for (body[ib_pos + 1 ..]) |inst| {
            const tag = tags[@backingInt(inst)];
            if (isDbgOrNop(tag)) continue;
            if (add_inst_opt == null) {
                if (tag == .add or tag == .add_safe or tag == .add_wrap or tag == .add_sat) {
                    const bin = datas[@backingInt(inst)].bin_op;
                    const inc_ok = (bin.lhs == idx_load.toRef() and self.unwrapInternedUint(bin.rhs) == 1) or
                        (bin.rhs == idx_load.toRef() and self.unwrapInternedUint(bin.lhs) == 1);
                    if (inc_ok) {
                        add_inst_opt = inst;
                        continue;
                    }
                }
                return null;
            }
            if (store_inst_opt == null) {
                if (tag == .store or tag == .store_safe) {
                    const bin = datas[@backingInt(inst)].bin_op;
                    if (bin.lhs == idx_alloc.toRef() and bin.rhs == add_inst_opt.?.toRef()) {
                        store_inst_opt = inst;
                        continue;
                    }
                }
                return null;
            }
            if (repeat_inst_opt == null) {
                if (tag == .repeat and datas[@backingInt(inst)].repeat.loop_inst == loop_inst) {
                    repeat_inst_opt = inst;
                    continue;
                }
                return null;
            }
            return null;
        }
        const store_inst = store_inst_opt orelse return null;
        const repeat_inst = repeat_inst_opt orelse return null;

        // 3. No other `repeat(loop_inst)` anywhere inside `body`.
        if (bodyHasOtherRepeat(air, body, loop_inst, repeat_inst)) return null;

        // 4. Inspect `iter_block`: must end in `cond_br` on `cmp_lt(idx, N)` or `cmp_gte(idx, N)`.
        const ib_body = air.unwrapBlock(iter_block_inst).body;
        if (ib_body.len == 0) return null;
        const cb_inst = ib_body[ib_body.len - 1];
        if (tags[@backingInt(cb_inst)] != .cond_br) return null;
        const cb = air.unwrapCondBr(cb_inst);
        const cond_inst = cb.condition.toIndex() orelse return null;
        const cond_tag = tags[@backingInt(cond_inst)];
        if (cond_tag != .cmp_lt and cond_tag != .cmp_gte) return null;
        const cmp_bin = datas[@backingInt(cond_inst)].bin_op;

        var lhs_ref = cmp_bin.lhs;
        if (lhs_ref.toIndex()) |lhs_i| {
            if (tags[@backingInt(lhs_i)] == .bit_cast) {
                lhs_ref = datas[@backingInt(lhs_i)].ty_op.operand;
            }
        }
        if (lhs_ref != idx_load.toRef()) return null;
        const bound_const_opt = self.unwrapInternedUint(cmp_bin.rhs);
        const bound_slice_ref: ?Air.Inst.Ref = if (bound_const_opt == null) blk: {
            var rhs_ref = cmp_bin.rhs;
            if (rhs_ref.toIndex()) |rhs_i| {
                if (tags[@backingInt(rhs_i)] == .bit_cast) {
                    rhs_ref = datas[@backingInt(rhs_i)].ty_op.operand;
                }
            }
            const rhs_inst = rhs_ref.toIndex() orelse break :blk null;
            if (tags[@backingInt(rhs_inst)] == .slice_len) {
                break :blk datas[@backingInt(rhs_inst)].ty_op.operand;
            }
            break :blk null;
        } else null;
        if (bound_const_opt == null and bound_slice_ref == null) return null;
        if (bound_const_opt) |bv| {
            if (bv == 0) return null;
        }

        const iter_body = if (cond_tag == .cmp_lt) cb.then_body else cb.else_body;
        const exit_body = if (cond_tag == .cmp_lt) cb.else_body else cb.then_body;

        // 5. Normal exit branch must consist solely of debug/nop + a single `br(exit_block)`.
        var normal_exit_br_opt: ?Air.Inst.Index = null;
        for (exit_body) |inst| {
            const tag = tags[@backingInt(inst)];
            if (isDbgOrNop(tag)) continue;
            if (normal_exit_br_opt == null and tag == .br) {
                normal_exit_br_opt = inst;
                continue;
            }
            return null;
        }
        const normal_exit_br = normal_exit_br_opt orelse return null;
        const exit_block = datas[@backingInt(normal_exit_br)].br.block_inst;

        // 6. No `break` path inside `iter_body` may jump to `exit_block`.
        if (bodyHasBrToBlock(air, iter_body, exit_block)) return null;

        // 7. Find top-level `ptr_elem_ptr(&arr, idx_load)` (for array bound == arr.len)
        //    or `slice_elem_ptr(s, idx_load)` (for slice bound == slice_len(s)) in `iter_body`.
        for (iter_body) |inst| {
            const tag = tags[@backingInt(inst)];
            if (tag == .ptr_elem_ptr) {
                const bound_val = bound_const_opt orelse continue;
                const bin = air.extraData(Air.Bin, datas[@backingInt(inst)].ty_pl.payload).data;
                if (bin.rhs != idx_load.toRef()) continue;
                const base_inst = bin.lhs.toIndex() orelse continue;
                const base_slot = self.alloc_indices.get(base_inst) orelse continue;
                if (base_slot >= entry_state.slots.items.len) continue;
                const bty = entry_state.slots.items[base_slot].ty orelse continue;
                if (bty.zigTypeTag(self.zcu) != .array) continue;
                if (bty.arrayLen(self.zcu) != bound_val) continue;
                const elem_slot = self.elem_ptr_slots.get(inst) orelse continue;
                return .{
                    .base_slot = base_slot,
                    .elem_slot = elem_slot,
                    .idx_slot = idx_slot,
                    .idx_store_inst = store_inst,
                    .normal_exit_br = normal_exit_br,
                };
            } else if (tag == .slice_elem_ptr) {
                const sref = bound_slice_ref orelse continue;
                const bin = air.extraData(Air.Bin, datas[@backingInt(inst)].ty_pl.payload).data;
                if (bin.rhs != idx_load.toRef() or bin.lhs != sref) continue;
                const s_inst = sref.toIndex() orelse continue;
                const sval = self.inst_vals.get(s_inst) orelse continue;
                if (sval.origins.count() != 1) continue;
                const bo = sval.origins.items[0];
                if (bo.is_partial or bo.has_untracked_offset) continue;
                if (bo.alloc_idx >= entry_state.slots.items.len) continue;
                const elem_slot = self.elem_ptr_slots.get(inst) orelse continue;
                return .{
                    .base_slot = bo.alloc_idx,
                    .elem_slot = elem_slot,
                    .idx_slot = idx_slot,
                    .idx_store_inst = store_inst,
                    .normal_exit_br = normal_exit_br,
                };
            }
        }
        return null;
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

        const full_arr_cand = self.matchFullArrayForLoop(loop_inst, body, entry_state);

        const prev_modified = self.loop_modified;
        const prev_non_def = self.loop_wrote_non_defined;
        const prev_tracked_idx_slot = self.tracked_idx_slot;
        const prev_tracked_idx_store = self.tracked_idx_store;
        const prev_tracked_idx_extra = self.tracked_idx_extra_write;

        const modified = try self.arena.alloc(bool, header_state.slots.items.len);
        const wrote_non_def = try self.arena.alloc(bool, header_state.slots.items.len);
        @memset(modified, false);
        @memset(wrote_non_def, false);
        self.loop_modified = modified;
        self.loop_wrote_non_defined = wrote_non_def;
        if (full_arr_cand) |cand| {
            self.tracked_idx_slot = cand.idx_slot;
            self.tracked_idx_store = cand.idx_store_inst;
            self.tracked_idx_extra_write = false;
        }
        defer {
            if (prev_modified) |pm| {
                const n = @min(pm.len, modified.len);
                for (modified[0..n], 0..) |m, i| {
                    if (m) pm[i] = true;
                }
            }
            if (prev_non_def) |pn| {
                const n = @min(pn.len, wrote_non_def.len);
                for (wrote_non_def[0..n], 0..) |m, i| {
                    if (m) pn[i] = true;
                }
            }
            self.loop_modified = prev_modified;
            self.loop_wrote_non_defined = prev_non_def;
            self.tracked_idx_slot = prev_tracked_idx_slot;
            self.tracked_idx_store = prev_tracked_idx_store;
            self.tracked_idx_extra_write = prev_tracked_idx_extra or
                (if (prev_tracked_idx_slot) |ptis| (ptis < modified.len and modified[ptis]) else false);
        }

        var converged_repeat: ?StateVec = null;
        var iter: usize = 0;
        const max_iters: usize = 64;
        while (iter < max_iters) : (iter += 1) {
            try self.restoreBlockJoins(saved_joins, true);
            self.cur_dbg = saved_dbg;
            try self.loop_repeats.put(self.arena, loop_inst, null);

            var iter_state = try self.cloneState(&header_state);
            _ = try self.analyzeBody(body, &iter_state, false);

            const repeat_opt = self.loop_repeats.fetchRemove(loop_inst).?.value;
            if (repeat_opt) |repeat_state| {
                if (!try joinInto(self.arena, &header_state, &repeat_state)) {
                    converged_repeat = repeat_state;
                    break;
                }
                if (iter + 1 == max_iters) {
                    try widenModified(self.arena, self.zcu, &header_state, &repeat_state, modified, wrote_non_def, self.currentLoc());
                }
            } else {
                break;
            }
        }

        var promoted_br: ?Air.Inst.Index = null;
        if (full_arr_cand) |cand| {
            if (converged_repeat) |rs| {
                if (!self.tracked_idx_extra_write and
                    cand.elem_slot < rs.slots.items.len and
                    rs.slots.items[cand.elem_slot].state == .init and
                    cand.base_slot < wrote_non_def.len and
                    !wrote_non_def[cand.base_slot])
                {
                    try self.loop_exit_promotions.put(self.arena, cand.normal_exit_br, cand.base_slot);
                    promoted_br = cand.normal_exit_br;
                }
            }
        }
        defer if (promoted_br) |pbr| {
            _ = self.loop_exit_promotions.remove(pbr);
        };

        try self.restoreBlockJoins(saved_joins, false);
        self.cur_dbg = saved_dbg;
        try self.loop_repeats.put(self.arena, loop_inst, null);
        var final_state = try self.cloneState(&header_state);
        _ = try self.analyzeBody(body, &final_state, report_errors);
        _ = self.loop_repeats.fetchRemove(loop_inst);
    }

    fn invalidateElemSlotsForBase(self: *UninitChecker, state: *StateVec, base_slot: u32) void {
        var ep_it = self.elem_ptr_slots.iterator();
        while (ep_it.next()) |entry| {
            const elem_inst = entry.key_ptr.*;
            const elem_slot = entry.value_ptr.*;
            if (elem_slot >= state.slots.items.len) continue;
            var matches = false;
            if (self.inst_vals.get(elem_inst)) |ev| {
                for (ev.origins.slice()) |origin| {
                    if (origin.alloc_idx == base_slot) {
                        matches = true;
                        break;
                    }
                }
            }
            if (!matches) {
                if (self.elem_ptr_bases.get(elem_inst)) |b_ref| {
                    if (b_ref.toIndex()) |b_inst| {
                        if (self.alloc_indices.get(b_inst)) |aslot| {
                            if (aslot == base_slot) matches = true;
                        }
                    }
                }
            }
            if (matches) {
                state.slots.items[elem_slot].state = .uninit;
                state.slots.items[elem_slot].val = .{ .kind = .undef };
                state.slots.items[elem_slot].undef_loc = self.currentLoc();
            }
        }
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
            const bases = base_val.origins.slice();
            const out = try self.arena.alloc(PtrOrigin, bases.len);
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
            res.origins = try OriginList.fromSlice(self.arena, out);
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
            .ptr_taint = .{
                .mal_bytes = base_val.ptr_taint.mal_bytes,
                .always_uninit = if (base_val.deref == null) base_val.ptr_taint.always_uninit else false,
                .invariant_field = base_val.ptr_taint.invariant_field,
            },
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
            const bases = base_val.origins.slice();
            const out = try self.arena.alloc(PtrOrigin, bases.len);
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
            res.origins = try OriginList.fromSlice(self.arena, out);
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
                    } else if ((isIoWriterStructType(self.zcu, agg_ty) or isIoReaderStructType(self.zcu, agg_ty)) and field_idx < agg_ty.structFieldCount(self.zcu)) {
                        if (agg_ty.structFieldName(field_idx, self.zcu).unwrap()) |name_nts| {
                            if (std.mem.eql(u8, name_nts.toSlice(ip), "buffer") and base_val.origins.isEmpty()) {
                                proj.ptr_taint.always_uninit = true;
                            }
                        }
                    } else if (field_ty_opt) |fty| {
                        if (typeMayContainUntrustedZestContainer(self.zcu, fty)) {
                            proj.is_untrusted_container = true;
                        }
                    }
                }
                const is_ba = if (field_ty_opt) |fty|
                    (!isPoisonOrNone(fty) and isBoundedArrayStructType(self.zcu, fty))
                else
                    false;
                const proj_uninit = if (is_ba)
                    (proj.kind != .defined and !proj.mal_bytes_undef)
                else
                    (proj.kind != .defined);
                if (base_val.origins.isEmpty() and proj_uninit) {
                    res.ptr_taint.always_uninit = true;
                }
                if (!isTrivialDefined(proj)) {
                    res.deref = try allocVal(self.arena, proj);
                }
            }
        }
        try self.setInstVal(inst, res);
    }

    fn isDeinitSelfReset(self: *const UninitChecker, lhs_ref: Air.Inst.Ref) bool {
        const ip = &self.zcu.intern_pool;
        if (!isStdModNav(self.zcu, self.cur_nav)) return false;
        const nav_name = ip.getNav(self.cur_nav).name.toSlice(ip);
        if (!std.mem.eql(u8, nav_name, "deinit")) return false;
        const inst = lhs_ref.toIndex() orelse return false;
        if (self.air.instructions.items(.tag)[@backingInt(inst)] != .arg) return false;
        const arg_data = self.air.instructions.items(.data)[@backingInt(inst)].arg;
        if (arg_data.zir_param_index != 0) return false;
        const ptr_ty = arg_data.ty;
        if (isPoisonOrNone(ptr_ty) or ptr_ty.zigTypeTag(self.zcu) != .pointer) return false;
        const child = ptr_ty.childType(self.zcu);
        return !isPoisonOrNone(child) and child.zigTypeTag(self.zcu) == .@"struct" and ZestCommon.isTypeInStdMod(child, self.zcu);
    }

    fn markTargetSlot(
        self: *UninitChecker,
        state: *StateVec,
        ptr_val: AbsVal,
        mark_val: AbsVal,
    ) Allocator.Error!void {
        if (ptr_val.origins.isEmpty()) return;
        const origins = ptr_val.origins.slice();
        const single = origins.len == 1;
        for (origins) |origin| {
            if (origin.alloc_idx >= state.slots.items.len) continue;
            self.markSlotModified(origin.alloc_idx, mark_val.kind != .defined);
            const slot = &state.slots.items[origin.alloc_idx];
            slot.const_int = null;
            if (mark_val.kind != .defined) {
                slot.short_read_call = null;
                slot.ok_out_call = null;
            }
            const exact = single and !origin.has_untracked_offset and !pathHasWildcard(origin.path);
            if (!origin.is_partial) {
                try finalizeRlsMatchingPath(self.arena, slot, &.{});
                if (!single) {
                    if (mark_val.kind == .defined) {
                        if (slot.state == .uninit) slot.state = .maybe_init;
                    } else {
                        if (slot.state != .uninit) slot.state = .partial;
                        slot.undef_loc = self.currentLoc();
                    }
                    slot.val = try joinVal(self.arena, slot.val, mark_val);
                } else {
                    slot.state = switch (mark_val.kind) {
                        .defined => .init,
                        .partial_undef => .partial,
                        .undef => .uninit,
                    };
                    slot.undef_loc = if (mark_val.kind == .defined) null else self.currentLoc();
                    slot.val = mark_val;
                }
            } else {
                const eff_path = try origin.effectivePath(self.arena);
                try finalizeRlsMatchingPath(self.arena, slot, eff_path);
                slot.val = try writeValAtPathTyped(self.arena, self.zcu, slot.val, slot.ty, eff_path, mark_val, exact);
                if (mark_val.kind == .defined) {
                    if (slot.state == .uninit) {
                        slot.state = .partial;
                    }
                    if ((slot.state == .partial or slot.state == .maybe_init) and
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
    }

    /// Records an error-union out-buffer destination in `ok_out_bufs` and stamps each
    /// target slot's `ok_out_call` token so a subsequent non-defined write (`buf = undefined`)
    /// invalidates the deferred promotion before `try` / `if` unpacks the error union.
    fn recordOkOutBuf(self: *UninitChecker, state: *StateVec, eu_inst: Air.Inst.Index, out_val: AbsVal) Allocator.Error!void {
        if (out_val.origins.isEmpty()) return;
        try self.ok_out_bufs.put(self.arena, eu_inst, out_val);
        for (out_val.origins.slice()) |o| {
            if (o.alloc_idx < state.slots.items.len) {
                state.slots.items[o.alloc_idx].ok_out_call = eu_inst;
            }
        }
    }

    /// Promotes the destination buffer of a `readSliceAll` / `readSliceEndian` call on its
    /// non-error branch, skipping any slot whose `ok_out_call` token was invalidated by an
    /// intervening non-defined write (`buf = undefined`) or diverging branch join.
    fn applyOkOutBuf(self: *UninitChecker, state: *StateVec, eu_inst: Air.Inst.Index) Allocator.Error!void {
        const out_val = self.ok_out_bufs.get(eu_inst) orelse return;
        if (out_val.origins.isEmpty()) return;
        const orig = out_val.origins.slice();
        for (orig) |o| {
            if (o.alloc_idx >= state.slots.items.len or state.slots.items[o.alloc_idx].ok_out_call != eu_inst) {
                return;
            }
        }
        try self.markTargetSlot(state, out_val, .{ .kind = .defined });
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

        const prev_inst = self.cur_inst;
        defer self.cur_inst = prev_inst;
        for (body) |inst| {
            self.cur_inst = inst;
            const tag = tags[@backingInt(inst)];
            const data = datas[@backingInt(inst)];

            switch (tag) {
                .dbg_stmt => {
                    self.cur_dbg = .{
                        .line = data.dbg_stmt.line,
                        .column = data.dbg_stmt.column,
                    };
                },
                .dbg_var_ptr, .dbg_var_val => {
                    const nts: Air.NullTerminatedString = @fromBackingInt(@intCast(data.pl_op.payload));
                    if (data.pl_op.operand.toIndex()) |op_inst| {
                        if (self.elem_ptr_slots.get(op_inst)) |slot_idx| {
                            if (slot_idx < state.slots.items.len) {
                                state.slots.items[slot_idx].var_name = nts.toSlice(air.*);
                            }
                        }
                    }
                    const ptr_val = try self.getVal(data.pl_op.operand);
                    if (ptr_val.origins.count() == 1) {
                        const origin = ptr_val.origins.items[0];
                        if (!origin.is_partial and origin.alloc_idx < state.slots.items.len) {
                            state.slots.items[origin.alloc_idx].var_name = nts.toSlice(air.*);
                        }
                    }
                },
                .arg => {
                    if (self.cur_is_zest and report_errors) {
                        const arg_ty = air.typeOfIndex(inst, ip);
                        if (try typeContainsAllowZeroPtr(self.zcu, arg_ty)) {
                            return reportError(
                                self.zcu,
                                self.anal_unit,
                                self.resolveLoc(self.currentLoc()),
                                null,
                                "zest.raw.ptr_cast: allowzero pointers are forbidden {s}",
                                .{self.curZestContextPhrase()},
                            );
                        }
                    }
                },
                .runtime_nav_ptr => {
                    if (self.nav_slots.get(data.ty_nav.nav)) |slot_idx| {
                        try self.setInstVal(inst, .{ .origins = try OriginList.single(self.arena, .{
                            .alloc_idx = slot_idx,
                            .is_partial = false,
                        }) });
                    }
                },
                .alloc, .ret_ptr => {
                    const idx = self.alloc_indices.get(inst).?;
                    if (self.cur_is_zest and report_errors) {
                        if (state.slots.items[idx].ty) |cty| {
                            if (try typeContainsAllowZeroPtr(self.zcu, cty)) {
                                return reportError(
                                    self.zcu,
                                    self.anal_unit,
                                    self.resolveLoc(self.currentLoc()),
                                    null,
                                    "zest.raw.ptr_cast: allowzero pointers are forbidden {s}",
                                    .{self.curZestContextPhrase()},
                                );
                            }
                        }
                    }
                    state.slots.items[idx] = .{
                        .state = .init,
                        .is_zest = self.cur_is_zest,
                        .ty = state.slots.items[idx].ty,
                        .var_name = state.slots.items[idx].var_name,
                        .undef_loc = null,
                    };
                    try self.setInstVal(inst, .{ .origins = try OriginList.single(self.arena, .{
                        .alloc_idx = idx,
                        .is_partial = false,
                    }) });
                },

                // Pointer derivations and wrapper passthroughs
                .bit_cast, .bit_cast_safe => {
                    try self.checkValueDefined(data.ty_op.operand, report_errors);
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
                                const origins = res.origins.slice();
                                const out = try self.arena.alloc(PtrOrigin, origins.len);
                                for (origins, 0..) |o, i| {
                                    out[i] = o;
                                    out[i].is_elem_view = true;
                                }
                                res.origins = try OriginList.fromSlice(self.arena, out);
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
                    if (tag == .unwrap_errunion_payload) {
                        if (data.ty_op.operand.toIndex()) |op_inst| {
                            if (self.short_read_calls.get(op_inst)) |srb| {
                                try self.short_read_lens.put(self.arena, inst, srb);
                            }
                        }
                    }
                },
                .optional_payload_ptr_set,
                .errunion_payload_ptr_set,
                => {
                    try self.checkValueDefined(data.ty_op.operand, report_errors);
                    const op_val = try self.getVal(data.ty_op.operand);
                    const dst_ty = air.typeOfIndex(inst, ip);
                    const payload_ty: ?Type = if (!isPoisonOrNone(dst_ty) and dst_ty.zigTypeTag(self.zcu) == .pointer)
                        dst_ty.childType(self.zcu)
                    else
                        null;
                    const is_opv = if (payload_ty) |pty|
                        (!pty.hasRuntimeBits(self.zcu) or pty.classify(self.zcu) == .one_possible_value)
                    else
                        false;
                    if (!is_opv and payload_ty != null and (op_val.origins.isEmpty() or op_val.origins.count() > 1)) {
                        try self.startPendingRls(state, data.ty_op.operand, op_val, payload_ty.?);
                    }
                    const mark_val: AbsVal = if (is_opv) .{} else .{ .kind = .undef };
                    try self.markTargetSlot(state, op_val, mark_val);
                    var res = try self.derivePtrVal(op_val, true, false, false);
                    if (op_val.origins.isEmpty() and !is_opv) {
                        res.deref = try allocVal(self.arena, .{ .kind = .undef });
                    }
                    try self.setInstVal(inst, res);
                },
                .set_union_tag => {
                    try self.checkValueDefined(data.bin_op.lhs, report_errors);
                    const lhs_val = try self.getVal(data.bin_op.lhs);
                    const ptr_ty = air.typeOf(data.bin_op.lhs, ip);
                    var is_opv = false;
                    var union_ty_opt: ?Type = null;
                    if (!isPoisonOrNone(ptr_ty) and ptr_ty.zigTypeTag(self.zcu) == .pointer) {
                        const union_ty = ptr_ty.childType(self.zcu);
                        if (!isPoisonOrNone(union_ty) and union_ty.zigTypeTag(self.zcu) == .@"union") {
                            union_ty_opt = union_ty;
                            if (data.bin_op.rhs.toInterned()) |tag_ip| {
                                if (!ip.isUndef(tag_ip)) {
                                    if (union_ty.unionFieldType(.fromInterned(tag_ip), self.zcu)) |fty| {
                                        is_opv = !fty.hasRuntimeBits(self.zcu) or fty.classify(self.zcu) == .one_possible_value;
                                    }
                                }
                            }
                        }
                    }
                    if (!is_opv and union_ty_opt != null and (lhs_val.origins.isEmpty() or lhs_val.origins.count() > 1)) {
                        try self.startPendingRls(state, data.bin_op.lhs, lhs_val, union_ty_opt.?);
                    }
                    const mark_val: AbsVal = if (is_opv) .{} else .{ .kind = .undef };
                    try self.markTargetSlot(state, lhs_val, mark_val);
                },
                .optional_payload_ptr,
                .unwrap_errunion_payload_ptr,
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
                    if (self.cur_is_zest and report_errors) {
                        if (try typeContainsAllowZeroPtr(self.zcu, air.typeOfIndex(inst, ip))) {
                            return reportError(
                                self.zcu,
                                self.anal_unit,
                                self.resolveLoc(self.currentLoc()),
                                null,
                                "zest.raw.ptr_cast: allowzero pointers are forbidden {s}",
                                .{self.curZestContextPhrase()},
                            );
                        }
                    }
                    try self.handleStructFieldPtr(inst, data.ty_op.operand, field_idx);
                },
                .struct_field_ptr => {
                    const extra = air.extraData(Air.StructField, data.ty_pl.payload).data;
                    if (self.cur_is_zest and report_errors) {
                        if (try typeContainsAllowZeroPtr(self.zcu, air.typeOfIndex(inst, ip))) {
                            return reportError(
                                self.zcu,
                                self.anal_unit,
                                self.resolveLoc(self.currentLoc()),
                                null,
                                "zest.raw.ptr_cast: allowzero pointers are forbidden {s}",
                                .{self.curZestContextPhrase()},
                            );
                        }
                    }
                    try self.handleStructFieldPtr(inst, extra.struct_operand, extra.field_index);
                },
                .ptr_elem_ptr => {
                    const bin = air.extraData(Air.Bin, data.ty_pl.payload).data;
                    try self.elem_ptr_bases.put(self.arena, inst, bin.lhs);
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
                    if (self.elem_ptr_slots.get(inst)) |slot_idx| {
                        if (slot_idx < state.slots.items.len) {
                            if (lhs_val.origins.count() == 1) {
                                const bo = lhs_val.origins.items[0];
                                if (bo.alloc_idx < state.slots.items.len) {
                                    const bslot = state.slots.items[bo.alloc_idx];
                                    if (bslot.state == .uninit) {
                                        state.slots.items[slot_idx].state = .uninit;
                                        state.slots.items[slot_idx].val = .{ .kind = .undef };
                                        state.slots.items[slot_idx].undef_loc = self.currentLoc();
                                    } else if (bslot.state == .partial) {
                                        const eff_path = bo.effectivePath(self.arena) catch &.{};
                                        const eff_idx: ?u32 = if (!bo.has_untracked_offset) idx_const else null;
                                        const check_path = appendPathElem(self.arena, eff_path, eff_idx) catch eff_path;
                                        if (hasUndefAtPath(bslot.val, check_path)) {
                                            state.slots.items[slot_idx].state = .uninit;
                                            state.slots.items[slot_idx].val = .{ .kind = .undef };
                                            state.slots.items[slot_idx].undef_loc = self.currentLoc();
                                        } else {
                                            state.slots.items[slot_idx].state = .init;
                                            state.slots.items[slot_idx].val = proj;
                                            state.slots.items[slot_idx].undef_loc = null;
                                        }
                                    } else if (bslot.state == .maybe_init) {
                                        state.slots.items[slot_idx].state = .maybe_init;
                                        state.slots.items[slot_idx].val = proj;
                                        state.slots.items[slot_idx].undef_loc = self.currentLoc();
                                    } else {
                                        state.slots.items[slot_idx].state = .init;
                                        state.slots.items[slot_idx].val = proj;
                                        state.slots.items[slot_idx].undef_loc = null;
                                    }
                                }
                            } else {
                                state.slots.items[slot_idx].state = .init;
                                state.slots.items[slot_idx].val = proj;
                                state.slots.items[slot_idx].undef_loc = null;
                            }
                        }
                    }
                    const res_ty = air.typeOfIndex(inst, ip);
                    const elem_ty_opt: ?Type = if (!isPoisonOrNone(res_ty) and res_ty.zigTypeTag(self.zcu) == .pointer)
                        res_ty.childType(self.zcu)
                    else
                        null;
                    if (lhs_val.is_untrusted_container) {
                        if (elem_ty_opt) |ety| {
                            if (typeMayContainUntrustedZestContainer(self.zcu, ety)) {
                                proj.is_untrusted_container = true;
                            }
                        }
                    }
                    var res: AbsVal = .{
                        .kind = if (lhs_val.kind != .defined) .undef else .defined,
                        .ptr_taint = .{
                            .mal_bytes = lhs_val.ptr_taint.mal_bytes,
                            .always_uninit = if (lhs_val.deref == null) lhs_val.ptr_taint.always_uninit else false,
                            .invariant_field = lhs_val.ptr_taint.invariant_field,
                        },
                        .is_untrusted_container = proj.is_untrusted_container,
                    };
                    if (lhs_val.origins.isEmpty()) {
                        const is_ba = if (elem_ty_opt) |ety|
                            (!isPoisonOrNone(ety) and isBoundedArrayStructType(self.zcu, ety))
                        else
                            false;
                        const proj_uninit = if (is_ba)
                            (proj.kind != .defined and !proj.mal_bytes_undef)
                        else
                            (proj.kind != .defined);
                        if (proj_uninit) {
                            res.ptr_taint.always_uninit = true;
                        }
                    }
                    if (!isTrivialDefined(proj)) {
                        res.deref = try allocVal(self.arena, proj);
                    }
                    if (!lhs_val.origins.isEmpty()) {
                        const bases = lhs_val.origins.slice();
                        const out = try self.arena.alloc(PtrOrigin, bases.len);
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
                        res.origins = try OriginList.fromSlice(self.arena, out);
                    }
                    try self.setInstVal(inst, res);
                },
                .slice_elem_ptr => {
                    const bin = air.extraData(Air.Bin, data.ty_pl.payload).data;
                    try self.elem_ptr_bases.put(self.arena, inst, bin.lhs);
                    try self.checkValueDefined(bin.lhs, report_errors);
                    try self.checkValueDefined(bin.rhs, report_errors);
                    const lhs_val = try self.getVal(bin.lhs);
                    const idx_const: ?u32 = if (self.unwrapInternedUint(bin.rhs)) |val|
                        std.math.cast(u32, val)
                    else
                        null;
                    var proj = try projectVal(self.arena, targetVal(lhs_val), idx_const);
                    if (self.elem_ptr_slots.get(inst)) |slot_idx| {
                        if (slot_idx < state.slots.items.len) {
                            if (lhs_val.origins.count() == 1) {
                                const bo = lhs_val.origins.items[0];
                                if (bo.alloc_idx < state.slots.items.len) {
                                    const bslot = state.slots.items[bo.alloc_idx];
                                    if (bslot.state == .uninit) {
                                        state.slots.items[slot_idx].state = .uninit;
                                        state.slots.items[slot_idx].val = .{ .kind = .undef };
                                        state.slots.items[slot_idx].undef_loc = self.currentLoc();
                                    } else if (bslot.state == .partial) {
                                        const eff_path = bo.effectivePath(self.arena) catch &.{};
                                        const eff_idx: ?u32 = if (!bo.has_untracked_offset) idx_const else null;
                                        const check_path = appendPathElem(self.arena, eff_path, eff_idx) catch eff_path;
                                        if (hasUndefAtPath(bslot.val, check_path)) {
                                            state.slots.items[slot_idx].state = .uninit;
                                            state.slots.items[slot_idx].val = .{ .kind = .undef };
                                            state.slots.items[slot_idx].undef_loc = self.currentLoc();
                                        } else {
                                            state.slots.items[slot_idx].state = .init;
                                            state.slots.items[slot_idx].val = proj;
                                            state.slots.items[slot_idx].undef_loc = null;
                                        }
                                    } else if (bslot.state == .maybe_init) {
                                        state.slots.items[slot_idx].state = .maybe_init;
                                        state.slots.items[slot_idx].val = proj;
                                        state.slots.items[slot_idx].undef_loc = self.currentLoc();
                                    } else {
                                        state.slots.items[slot_idx].state = .init;
                                        state.slots.items[slot_idx].val = proj;
                                        state.slots.items[slot_idx].undef_loc = null;
                                    }
                                }
                            } else {
                                state.slots.items[slot_idx].state = .init;
                                state.slots.items[slot_idx].val = proj;
                                state.slots.items[slot_idx].undef_loc = null;
                            }
                        }
                    }
                    const res_ty = air.typeOfIndex(inst, ip);
                    const elem_ty_opt: ?Type = if (!isPoisonOrNone(res_ty) and res_ty.zigTypeTag(self.zcu) == .pointer)
                        res_ty.childType(self.zcu)
                    else
                        null;
                    if (lhs_val.is_untrusted_container) {
                        if (elem_ty_opt) |ety| {
                            if (typeMayContainUntrustedZestContainer(self.zcu, ety)) {
                                proj.is_untrusted_container = true;
                            }
                        }
                    }
                    var res: AbsVal = .{
                        .kind = if (lhs_val.kind != .defined) .undef else .defined,
                        .ptr_taint = .{
                            .mal_bytes = lhs_val.ptr_taint.mal_bytes,
                            .always_uninit = if (lhs_val.deref == null) lhs_val.ptr_taint.always_uninit else false,
                            .invariant_field = lhs_val.ptr_taint.invariant_field,
                        },
                        .is_untrusted_container = proj.is_untrusted_container,
                    };
                    if (lhs_val.origins.isEmpty()) {
                        const is_ba = if (elem_ty_opt) |ety|
                            (!isPoisonOrNone(ety) and isBoundedArrayStructType(self.zcu, ety))
                        else
                            false;
                        const proj_uninit = if (is_ba)
                            (proj.kind != .defined and !proj.mal_bytes_undef)
                        else
                            (proj.kind != .defined);
                        if (proj_uninit) {
                            res.ptr_taint.always_uninit = true;
                        }
                    }
                    if (!isTrivialDefined(proj)) {
                        res.deref = try allocVal(self.arena, proj);
                    }
                    if (!lhs_val.origins.isEmpty()) {
                        const bases = lhs_val.origins.slice();
                        const out = try self.arena.alloc(PtrOrigin, bases.len);
                        for (bases, 0..) |bo, i| {
                            const eff_idx: ?u32 = if (!bo.has_untracked_offset) idx_const else null;
                            out[i] = .{
                                .alloc_idx = bo.alloc_idx,
                                .is_partial = true,
                                .path = if (bo.is_elem_view) bo.path else try appendPathElem(self.arena, bo.path, eff_idx),
                                .mal_depths = bo.mal_depths,
                            };
                        }
                        res.origins = try OriginList.fromSlice(self.arena, out);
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
                        // If this is `buf[0..n]` where `n` is the exact unwrapped byte count
                        // returned by `std.Io.Reader.readSliceShort(&buf)` and `buf` has not
                        // been invalidated since that call, the slice covers the initialized
                        // prefix `[0..n]` even though `buf[n..]` remains uninitialized.
                        // Requires a 1-byte element slice and wildcard-free origin path so
                        // neither wider-element slices (`[]u32`) nor dynamic array indices
                        // (`bufs[i]` vs `bufs[j]`) can bypass initialization tracking.
                        if (tag == .slice) {
                            const slice_ty = air.typeOfIndex(inst, ip);
                            const elem_is_byte = !isPoisonOrNone(slice_ty) and
                                slice_ty.zigTypeTag(self.zcu) == .pointer and
                                slice_ty.ptrSize(self.zcu) == .slice and blk_eb: {
                                    const elem_ty = slice_ty.childType(self.zcu);
                                    break :blk_eb !isPoisonOrNone(elem_ty) and
                                        elem_ty.zigTypeTag(self.zcu) == .int and
                                        elem_ty.intInfo(self.zcu).bits == 8;
                                };
                            if (elem_is_byte) {
                                if (bin.rhs.toIndex()) |len_inst| {
                                    if (self.short_read_lens.get(len_inst)) |srb| {
                                        // Unwrap zero-offset base pointer conversions (`ptr_add(_, 0)`,
                                        // `ptr_sub(_, 0)`, `ptr_cast`, `slice_ptr`, `array_to_slice`,
                                        // `ptr_elem_ptr(_, 0)`) to recover the exact offset-0 origin.
                                        var base_ref = bin.lhs;
                                        var walked_zero_elem = false;
                                        for (0..8) |_| {
                                            const bi = base_ref.toIndex() orelse break;
                                            const bidx = @backingInt(bi);
                                            switch (tags[bidx]) {
                                                .ptr_add, .ptr_sub => {
                                                    const pb = air.extraData(Air.Bin, datas[bidx].ty_pl.payload).data;
                                                    if ((ZestCommon.getConstU64(self.zcu, pb.rhs) orelse 1) != 0) break;
                                                    base_ref = pb.lhs;
                                                },
                                                .ptr_elem_ptr, .slice_elem_ptr => {
                                                    const pb = air.extraData(Air.Bin, datas[bidx].ty_pl.payload).data;
                                                    if ((ZestCommon.getConstU64(self.zcu, pb.rhs) orelse 1) != 0) break;
                                                    walked_zero_elem = true;
                                                    base_ref = pb.lhs;
                                                },
                                                .ptr_cast, .slice_ptr, .array_to_slice, .bit_cast, .bit_cast_safe => {
                                                    base_ref = datas[bidx].ty_op.operand;
                                                },
                                                else => break,
                                            }
                                        }
                                        const base_val = try self.getVal(base_ref);
                                        if (base_val.origins.count() == 1) {
                                            const bo = base_val.origins.items[0];
                                            const gen_ok = bo.alloc_idx == srb.origin.alloc_idx and
                                                bo.alloc_idx < state.slots.items.len and
                                                state.slots.items[bo.alloc_idx].short_read_call == srb.call_inst and
                                                !bo.has_untracked_offset and
                                                !pathHasWildcard(bo.path);
                                            const path_at_zero = if (gen_ok) blk_pz: {
                                                if (pathEql(bo.path, srb.origin.path)) break :blk_pz true;
                                                if (walked_zero_elem and bo.path.len == srb.origin.path.len + 1 and
                                                    pathEql(bo.path[0..srb.origin.path.len], srb.origin.path))
                                                {
                                                    if (bo.path[srb.origin.path.len]) |ei| {
                                                        break :blk_pz ei == 0;
                                                    }
                                                }
                                                break :blk_pz false;
                                            } else false;
                                            if (path_at_zero) {
                                                try self.setInstVal(inst, .{ .kind = .defined });
                                                continue;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        if (!lhs_val.origins.isEmpty()) {
                            const bases = lhs_val.origins.slice();
                            const out = try self.arena.alloc(PtrOrigin, bases.len);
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
                            res.origins = try OriginList.fromSlice(self.arena, out);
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
                .shuffle_one => {
                    const sh = air.unwrapShuffleOne(self.zcu, inst);
                    const op_val = try self.getVal(sh.operand);
                    var any_undef = false;
                    var all_full_undef = sh.mask.len > 0;
                    var out_fields: std.ArrayList(FieldVal) = .empty;
                    for (sh.mask, 0..) |m, i| {
                        const ev = switch (m.unwrap()) {
                            .elem => |idx| try projectVal(self.arena, op_val, idx),
                            .value => |ip_idx| try self.fromIpVal(ip_idx, 0, 0),
                        };
                        if (ev.kind != .defined) any_undef = true;
                        if (ev.kind != .undef) all_full_undef = false;
                        if (!isTrivialDefined(ev)) {
                            try out_fields.append(self.arena, .{ .index = @intCast(i), .val = ev });
                        }
                    }
                    if (all_full_undef) {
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
                        .fields = out_fields.items,
                    });
                },
                .shuffle_two => {
                    const sh = air.unwrapShuffleTwo(self.zcu, inst);
                    const a_val = try self.getVal(sh.operand_a);
                    const b_val = try self.getVal(sh.operand_b);
                    var any_undef = false;
                    var all_full_undef = sh.mask.len > 0;
                    var out_fields: std.ArrayList(FieldVal) = .empty;
                    for (sh.mask, 0..) |m, i| {
                        const ev: AbsVal = switch (m.unwrap()) {
                            .a_elem => |idx| try projectVal(self.arena, a_val, idx),
                            .b_elem => |idx| try projectVal(self.arena, b_val, idx),
                            .undef => .{ .kind = .undef },
                        };
                        if (ev.kind != .defined) any_undef = true;
                        if (ev.kind != .undef) all_full_undef = false;
                        if (!isTrivialDefined(ev)) {
                            try out_fields.append(self.arena, .{ .index = @intCast(i), .val = ev });
                        }
                    }
                    if (all_full_undef) {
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
                        .fields = out_fields.items,
                    });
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
                    for (elems, 0..) |elem, i| {
                        const ev = try self.getVal(elem);
                        if (ev.kind != .defined) {
                            if (ev.kind == .undef and isNonZestOpaqueCtxField(self.zcu, agg_ty, i)) {
                                all_full_undef = false;
                                continue;
                            }
                            if (isMultiArrayListEmptyElem(self.zcu, agg_ty, i, Air.Inst.Ref, elems)) {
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
                    if (self.cur_is_zest and report_errors) {
                        if (try typeContainsAllowZeroPtr(self.zcu, air.typeOfIndex(inst, ip))) {
                            return reportError(
                                self.zcu,
                                self.anal_unit,
                                self.resolveLoc(self.currentLoc()),
                                null,
                                "zest.raw.ptr_cast: allowzero pointers are forbidden {s}",
                                .{self.curZestContextPhrase()},
                            );
                        }
                    }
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
                        } else if ((isIoWriterStructType(self.zcu, agg_ty) or isIoReaderStructType(self.zcu, agg_ty)) and sf.field_index < agg_ty.structFieldCount(self.zcu)) {
                            if (agg_ty.structFieldName(sf.field_index, self.zcu).unwrap()) |name_nts| {
                                if (std.mem.eql(u8, name_nts.toSlice(ip), "buffer")) {
                                    proj.ptr_taint.always_uninit = true;
                                }
                            }
                        } else if (typeMayContainUntrustedZestContainer(self.zcu, air.typeOfIndex(inst, ip))) {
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
                        typeMayContainUntrustedZestContainer(self.zcu, air.typeOfIndex(inst, ip)))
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
                    const rhs_ty = air.typeOf(data.bin_op.rhs, ip);
                    var rhs_val = try self.getVal(data.bin_op.rhs);
                    if (rhs_val.is_untrusted_container) {
                        rhs_val = try joinVal(self.arena, rhs_val, try self.buildUntrustedTypeVal(rhs_ty, true, 0, 0));
                    }

                    if (data.bin_op.lhs.toIndex()) |lhs_inst| {
                        if (self.elem_ptr_slots.get(lhs_inst)) |slot_idx| {
                            if (slot_idx < state.slots.items.len) {
                                state.slots.items[slot_idx].state = switch (rhs_val.kind) {
                                    .defined => .init,
                                    .partial_undef => .partial,
                                    .undef => .uninit,
                                };
                                state.slots.items[slot_idx].val = rhs_val;
                                state.slots.items[slot_idx].undef_loc = if (rhs_val.kind == .defined) null else self.currentLoc();
                            }
                        }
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
                                    const bo = base_val.origins.items[0];
                                    if (!bo.has_untracked_offset and !bo.is_elem_view and !pathHasWildcard(bo.path) and bo.alloc_idx < state.slots.items.len) {
                                        const bslot = &state.slots.items[bo.alloc_idx];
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
                                                                for (rhs_val.origins.slice()) |ro| {
                                                                    if (ro.alloc_idx < state.slots.items.len and state.slots.items[ro.alloc_idx].state != .init) {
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
                        const lhs_origins = lhs_val.origins.slice();
                        const single_lhs = lhs_origins.len == 1;
                        const rhs_has_always_uninit = if (self.cur_is_zest and report_errors and !is_rls_container_init)
                            try self.valHasAlwaysUninit(state, rhs_val, rhs_ty)
                        else
                            false;
                        const rhs_non_def = rhs_val.kind != .defined or rhs_val.mal_bytes_undef or hasAnyMalBytes(rhs_val) or rhs_has_always_uninit;
                        for (lhs_origins) |origin| {
                            if (origin.alloc_idx >= state.slots.items.len) continue;
                            self.markSlotModified(origin.alloc_idx, rhs_non_def);
                            const slot = &state.slots.items[origin.alloc_idx];
                            if (rhs_val.kind != .defined) {
                                slot.short_read_call = null;
                                slot.ok_out_call = null;
                            }
                            if (self.cur_is_zest and report_errors and slot.is_global_nav and !is_rls_container_init and
                                (rhs_val.kind != .defined or rhs_has_always_uninit))
                            {
                                return reportError(
                                    self.zcu,
                                    self.anal_unit,
                                    self.resolveLoc(self.currentLoc()),
                                    null,
                                    "zest.uninit.read: storing undefined value into global variable",
                                    .{},
                                );
                            }
                            const exact = single_lhs and !origin.has_untracked_offset and !pathHasWildcard(origin.path);
                            if (!origin.is_partial) {
                                try finalizeRlsMatchingPath(self.arena, slot, &.{});
                                if (!single_lhs) {
                                    slot.const_int = null;
                                    if (rhs_val.kind == .defined) {
                                        if (slot.state == .uninit) slot.state = .maybe_init;
                                    } else {
                                        if (slot.state != .uninit) slot.state = .partial;
                                        slot.undef_loc = self.currentLoc();
                                        self.invalidateElemSlotsForBase(state, origin.alloc_idx);
                                    }
                                    slot.val = try joinVal(self.arena, slot.val, rhs_val);
                                } else {
                                    slot.state = switch (rhs_val.kind) {
                                        .defined => .init,
                                        .partial_undef => .partial,
                                        .undef => .uninit,
                                    };
                                    slot.undef_loc = if (rhs_val.kind == .defined) null else self.currentLoc();
                                    slot.const_int = self.unwrapInternedUint(data.bin_op.rhs);
                                    slot.val = rhs_val;
                                    if (rhs_val.kind != .defined) {
                                        self.invalidateElemSlotsForBase(state, origin.alloc_idx);
                                    }
                                }
                            } else {
                                slot.const_int = null;
                                const eff_path = try origin.effectivePath(self.arena);
                                if (!is_rls_container_init) {
                                    try finalizeRlsMatchingPath(self.arena, slot, eff_path);
                                }
                                if (rls_ba_undef_buf) {
                                    const parent_path = if (eff_path.len > 0) eff_path[0 .. eff_path.len - 1] else &.{};
                                    slot.val = try setMalAtPath(self.arena, slot.val, parent_path, false);
                                } else {
                                    const is_elem_ptr = if (data.bin_op.lhs.toIndex()) |lhs_inst|
                                        (tags[@backingInt(lhs_inst)] == .ptr_elem_ptr or tags[@backingInt(lhs_inst)] == .slice_elem_ptr)
                                    else
                                        origin.is_elem_view;
                                    if (exact and lhs_val.ptr_taint.mal_bytes and rhs_val.kind == .defined and !is_elem_ptr) {
                                        const parent_path = if (eff_path.len > 0) eff_path[0 .. eff_path.len - 1] else &.{};
                                        slot.val = try clearMalUnderPath(self.arena, slot.val, parent_path);
                                    }
                                    slot.val = try writeValAtPathTyped(self.arena, self.zcu, slot.val, slot.ty, eff_path, rhs_val, exact);
                                    if (rhs_val.kind == .defined) {
                                        if (slot.state == .uninit) {
                                            slot.state = .partial;
                                        }
                                        if ((slot.state == .partial or slot.state == .maybe_init) and
                                            exact and slot.val.kind == .defined)
                                        {
                                            slot.state = .init;
                                            slot.undef_loc = null;
                                        }
                                    } else {
                                        if (slot.state != .uninit) slot.state = .partial;
                                        slot.undef_loc = self.currentLoc();
                                        self.invalidateElemSlotsForBase(state, origin.alloc_idx);
                                    }
                                }
                            }
                            if (slot.undef_loc == null and (rhs_val.mal_bytes_undef or hasAnyMalBytes(rhs_val))) {
                                slot.undef_loc = self.currentLoc();
                            }
                        }
                        try self.updatePendingRls(state, data.bin_op.lhs, rhs_val);
                    } else {
                        if (self.cur_is_zest and report_errors) {
                            const is_deinit_undef = rhs_val.kind == .undef and
                                rhs_val.fields.len == 0 and
                                !rhs_val.ptr_taint.always_uninit and
                                self.isDeinitSelfReset(data.bin_op.lhs);
                            if (!is_deinit_undef and (rhs_val.kind != .defined or try self.valHasAlwaysUninit(state, rhs_val, rhs_ty))) {
                                return reportError(
                                    self.zcu,
                                    self.anal_unit,
                                    self.resolveLoc(self.currentLoc()),
                                    null,
                                    "zest.uninit.read: storing undefined value through pointer or slice",
                                    .{},
                                );
                            }
                        }
                        try self.updatePendingRls(state, data.bin_op.lhs, rhs_val);
                    }
                },
                .memset, .memset_safe => {
                    try self.checkValueDefined(data.bin_op.lhs, report_errors);
                    const lhs_val = try self.getVal(data.bin_op.lhs);
                    const rhs_val = try self.getVal(data.bin_op.rhs);
                    const rhs_ty = air.typeOf(data.bin_op.rhs, ip);
                    if (!lhs_val.origins.isEmpty()) {
                        const origins = lhs_val.origins.slice();
                        const multi_origin = origins.len > 1;
                        const rhs_has_always_uninit = if (self.cur_is_zest and report_errors)
                            try self.valHasAlwaysUninit(state, rhs_val, rhs_ty)
                        else
                            false;
                        const rhs_non_def = rhs_val.kind != .defined or rhs_val.mal_bytes_undef or hasAnyMalBytes(rhs_val) or rhs_has_always_uninit;
                        for (origins) |origin| {
                            if (origin.alloc_idx >= state.slots.items.len) continue;
                            self.markSlotModified(origin.alloc_idx, rhs_non_def);
                            const slot = &state.slots.items[origin.alloc_idx];
                            if (rhs_val.kind != .defined) {
                                slot.short_read_call = null;
                                slot.ok_out_call = null;
                            }
                            if (self.cur_is_zest and report_errors and slot.is_global_nav and
                                (rhs_val.kind != .defined or rhs_has_always_uninit))
                            {
                                return reportError(
                                    self.zcu,
                                    self.anal_unit,
                                    self.resolveLoc(self.currentLoc()),
                                    null,
                                    "zest.uninit.read: storing undefined value into global variable",
                                    .{},
                                );
                            }
                            const exact = !multi_origin and !origin.has_untracked_offset and !pathHasWildcard(origin.path);
                            slot.const_int = null;
                            if (!origin.is_partial) {
                                try finalizeRlsMatchingPath(self.arena, slot, &.{});
                                if (multi_origin) {
                                    if (rhs_val.kind == .defined) {
                                        if (slot.state == .uninit) slot.state = .maybe_init;
                                    } else {
                                        if (slot.state != .uninit) slot.state = .partial;
                                        slot.undef_loc = self.currentLoc();
                                        self.invalidateElemSlotsForBase(state, origin.alloc_idx);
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
                                    if (rhs_val.kind != .defined) {
                                        self.invalidateElemSlotsForBase(state, origin.alloc_idx);
                                    }
                                }
                            } else {
                                const eff_path = try origin.effectivePath(self.arena);
                                try finalizeRlsMatchingPath(self.arena, slot, eff_path);
                                const is_elem_ptr = if (data.bin_op.lhs.toIndex()) |lhs_inst|
                                    (tags[@backingInt(lhs_inst)] == .ptr_elem_ptr or tags[@backingInt(lhs_inst)] == .slice_elem_ptr)
                                else
                                    origin.is_elem_view;
                                if (exact and lhs_val.ptr_taint.mal_bytes and rhs_val.kind == .defined and !is_elem_ptr) {
                                    const parent_path = if (eff_path.len > 0) eff_path[0 .. eff_path.len - 1] else &.{};
                                    slot.val = try clearMalUnderPath(self.arena, slot.val, parent_path);
                                }
                                slot.val = try writeValAtPathTyped(self.arena, self.zcu, slot.val, slot.ty, eff_path, rhs_val, exact);
                                if (rhs_val.kind == .defined) {
                                    if (slot.state == .uninit) slot.state = .partial;
                                    if ((slot.state == .partial or slot.state == .maybe_init) and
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
                        try self.updatePendingRls(state, data.bin_op.lhs, rhs_val);
                    } else {
                        if (self.cur_is_zest and report_errors and
                            (rhs_val.kind != .defined or try self.valHasAlwaysUninit(state, rhs_val, rhs_ty)))
                        {
                            return reportError(
                                self.zcu,
                                self.anal_unit,
                                self.resolveLoc(self.currentLoc()),
                                null,
                                "zest.uninit.read: writing undefined value through pointer or slice",
                                .{},
                            );
                        }
                        try self.updatePendingRls(state, data.bin_op.lhs, rhs_val);
                    }
                },
                .memcpy, .memmove => {
                    try self.checkValueDefined(data.bin_op.lhs, report_errors);
                    try self.checkValueDefined(data.bin_op.rhs, report_errors);
                    try self.checkRead(state, data.bin_op.rhs, report_errors);
                    const dst_val = try self.getVal(data.bin_op.lhs);
                    const src_info = try self.resolveMemcpySrc(state, data.bin_op.rhs);
                    if (!dst_val.origins.isEmpty()) {
                        const dst_origins = dst_val.origins.slice();
                        const single_dst = dst_origins.len == 1;
                        const src_non_def = src_info.array_val.kind != .defined or src_info.array_val.mal_bytes_undef or hasAnyMalBytes(src_info.array_val);
                        for (dst_origins) |dst_origin| {
                            if (dst_origin.alloc_idx >= state.slots.items.len) continue;
                            self.markSlotModified(dst_origin.alloc_idx, src_non_def);
                            const slot = &state.slots.items[dst_origin.alloc_idx];
                            if (self.cur_is_zest and report_errors and slot.is_global_nav and src_info.array_val.kind != .defined) {
                                return reportError(
                                    self.zcu,
                                    self.anal_unit,
                                    self.resolveLoc(self.currentLoc()),
                                    null,
                                    "zest.uninit.read: storing undefined value into global variable",
                                    .{},
                                );
                            }
                            slot.const_int = null;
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
                                        self.invalidateElemSlotsForBase(state, dst_origin.alloc_idx);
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
                                if (exact and dst_val.ptr_taint.mal_bytes and write_val.kind == .defined) {
                                    const is_elem_ptr = if (data.bin_op.lhs.toIndex()) |lhs_inst|
                                        (tags[@backingInt(lhs_inst)] == .ptr_elem_ptr or tags[@backingInt(lhs_inst)] == .slice_elem_ptr)
                                    else
                                        dst_origin.is_elem_view;
                                    if (!is_elem_ptr) {
                                        const parent_path = if (write_path.len > 0) write_path[0 .. write_path.len - 1] else &.{};
                                        slot.val = try clearMalUnderPath(self.arena, slot.val, parent_path);
                                    }
                                }
                                slot.val = try writeValAtPathTyped(self.arena, self.zcu, slot.val, slot.ty, write_path, write_val, exact);
                                if (write_val.kind == .defined) {
                                    if (slot.state == .uninit) {
                                        slot.state = .partial;
                                    }
                                    if ((slot.state == .partial or slot.state == .maybe_init) and exact and slot.val.kind == .defined) {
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
                    try self.updatePendingRls(state, data.bin_op.lhs, src_info.array_val);
                },

                // Reads
                .load => {
                    try self.checkValueDefined(data.ty_op.operand, report_errors);
                    try self.checkRead(state, data.ty_op.operand, report_errors);
                    if (self.cur_is_zest and report_errors) {
                        if (try typeContainsAllowZeroPtr(self.zcu, air.typeOfIndex(inst, ip))) {
                            return reportError(
                                self.zcu,
                                self.anal_unit,
                                self.resolveLoc(self.currentLoc()),
                                null,
                                "zest.raw.ptr_cast: allowzero pointers are forbidden {s}",
                                .{self.curZestContextPhrase()},
                            );
                        }
                    }
                    const ptr_val = try self.getVal(data.ty_op.operand);
                    var res: AbsVal = .{};
                    var loaded_from_elem = false;
                    if (data.ty_op.operand.toIndex()) |ptr_inst| {
                        if (self.elem_ptr_slots.get(ptr_inst)) |slot_idx| {
                            if (slot_idx < state.slots.items.len and state.slots.items[slot_idx].state == .init) {
                                if (ptr_val.origins.count() == 1) {
                                    const bo = ptr_val.origins.items[0];
                                    if (bo.alloc_idx < state.slots.items.len) {
                                        const bslot = state.slots.items[bo.alloc_idx];
                                        if (bslot.state == .init or bslot.state == .partial) {
                                            const eff_path = try bo.effectivePath(self.arena);
                                            try finalizeRlsMatchingPath(self.arena, &state.slots.items[bo.alloc_idx], eff_path);
                                            const loaded = try projectPath(self.arena, state.slots.items[bo.alloc_idx].val, eff_path);
                                            res = state.slots.items[slot_idx].val;
                                            if (bslot.state == .init) {
                                                res = try joinVal(self.arena, res, loaded);
                                            } else {
                                                res.origins = try OriginList.join(self.arena, res.origins, loaded.origins);
                                                res.ptr_taint = .{
                                                    .mal_bytes = res.ptr_taint.mal_bytes or loaded.ptr_taint.mal_bytes,
                                                    .always_uninit = res.ptr_taint.always_uninit or loaded.ptr_taint.always_uninit,
                                                    .invariant_field = res.ptr_taint.invariant_field or loaded.ptr_taint.invariant_field,
                                                };
                                                res.mal_bytes_undef = res.mal_bytes_undef or loaded.mal_bytes_undef;
                                                res.is_untrusted_container = res.is_untrusted_container or loaded.is_untrusted_container;
                                            }
                                            loaded_from_elem = true;
                                        }
                                    }
                                }
                            }
                        }
                    }
                    if (!loaded_from_elem) {
                        if (!ptr_val.origins.isEmpty()) {
                            for (ptr_val.origins.slice()) |origin| {
                                if (origin.alloc_idx >= state.slots.items.len) continue;
                                const eff_path = try origin.effectivePath(self.arena);
                                try finalizeRlsMatchingPath(self.arena, &state.slots.items[origin.alloc_idx], eff_path);
                                const loaded = try projectPath(self.arena, state.slots.items[origin.alloc_idx].val, eff_path);
                                res = try joinVal(self.arena, res, loaded);
                            }
                        } else if (ptr_val.deref) |d| {
                            res = d.*;
                        }
                    }
                    if (ptr_val.is_untrusted_container and
                        typeMayContainUntrustedZestContainer(self.zcu, air.typeOfIndex(inst, ip)))
                    {
                        res.is_untrusted_container = true;
                    }
                    try self.setInstVal(inst, res);
                },
                .ret_load => {
                    try self.checkValueDefined(data.un_op, report_errors);
                    try self.checkRead(state, data.un_op, report_errors);
                    const ptr_val = try self.getVal(data.un_op);
                    const ptr_ty = air.typeOf(data.un_op, ip);
                    const ret_ty: ?Type = if (!isPoisonOrNone(ptr_ty) and ptr_ty.zigTypeTag(self.zcu) == .pointer)
                        ptr_ty.childType(self.zcu)
                    else
                        null;
                    var res: AbsVal = .{};
                    if (!ptr_val.origins.isEmpty()) {
                        for (ptr_val.origins.slice()) |origin| {
                            if (origin.alloc_idx >= state.slots.items.len) continue;
                            const eff_path = try origin.effectivePath(self.arena);
                            try finalizeRlsMatchingPath(self.arena, &state.slots.items[origin.alloc_idx], eff_path);
                            const loaded = try projectPath(self.arena, state.slots.items[origin.alloc_idx].val, eff_path);
                            res = try joinVal(self.arena, res, loaded);
                        }
                    } else if (ptr_val.deref) |d| {
                        res = d.*;
                    }
                    try self.checkValReturnedDefined(state, res, ret_ty, report_errors);
                    return .terminated;
                },
                .atomic_load => {
                    try self.checkValueDefined(data.atomic_load.ptr, report_errors);
                    try self.checkRead(state, data.atomic_load.ptr, report_errors);
                    if (self.cur_is_zest and report_errors) {
                        if (try typeContainsAllowZeroPtr(self.zcu, air.typeOfIndex(inst, ip))) {
                            return reportError(
                                self.zcu,
                                self.anal_unit,
                                self.resolveLoc(self.currentLoc()),
                                null,
                                "zest.raw.ptr_cast: allowzero pointers are forbidden {s}",
                                .{self.curZestContextPhrase()},
                            );
                        }
                    }
                    const ptr_val = try self.getVal(data.atomic_load.ptr);
                    var res: AbsVal = .{};
                    if (!ptr_val.origins.isEmpty()) {
                        for (ptr_val.origins.slice()) |origin| {
                            if (origin.alloc_idx >= state.slots.items.len) continue;
                            const eff_path = try origin.effectivePath(self.arena);
                            try finalizeRlsMatchingPath(self.arena, &state.slots.items[origin.alloc_idx], eff_path);
                            const loaded = try projectPath(self.arena, state.slots.items[origin.alloc_idx].val, eff_path);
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
                        for (lhs_val.origins.slice()) |origin| {
                            if (origin.alloc_idx >= state.slots.items.len) continue;
                            const eff_path = try origin.effectivePath(self.arena);
                            try finalizeRlsMatchingPath(self.arena, &state.slots.items[origin.alloc_idx], eff_path);
                            const elem_path = if (origin.is_elem_view) eff_path else try appendPathElem(self.arena, eff_path, null);
                            const loaded = try projectPath(self.arena, state.slots.items[origin.alloc_idx].val, elem_path);
                            res = try joinVal(self.arena, res, loaded);
                        }
                    } else {
                        res = try projectVal(self.arena, targetVal(lhs_val), null);
                    }
                    if (lhs_val.is_untrusted_container) {
                        const elem_ty = air.typeOfIndex(inst, ip);
                        if (typeMayContainUntrustedZestContainer(self.zcu, elem_ty)) {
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
                    if (self.cur_is_zest and report_errors and try typeContainsAllowZeroPtr(self.zcu, ret_ty)) {
                        return reportError(
                            self.zcu,
                            self.anal_unit,
                            self.resolveLoc(self.currentLoc()),
                            null,
                            "zest.raw.ptr_cast: allowzero pointers are forbidden {s}",
                            .{self.curZestContextPhrase()},
                        );
                    }
                    const is_out_slice_init = isOutSliceInitCall(self.zcu, call.callee, call.args, ret_ty);
                    const is_io_writer_fixed = isIoWriterFixedCall(self.zcu, call.callee, call.args, ret_ty);
                    const is_channel_init = isChannelInitCall(self.zcu, call.callee, call.args, ret_ty);
                    const is_do_not_opt = isStdMemDoNotOptimizeAway(self.zcu, call.callee);
                    const orig_nav = resolveOrigCalleeNav(self.zcu, call.callee);
                    const is_std_callee = if (orig_nav) |n| isStdModNav(self.zcu, n) else false;
                    const io_reader_out_kind = classifyIoReaderOutBufCall(self.zcu, air, orig_nav, is_std_callee, call.args);
                    if (self.cur_is_zest and report_errors and orig_nav != null and isStdMemSwapNav(self.zcu, orig_nav.?) and call.args.len >= 2) {
                        const a0_ty = air.typeOf(call.args[0], ip);
                        if (!isPoisonOrNone(a0_ty) and a0_ty.zigTypeTag(self.zcu) == .pointer and
                            typeMayContainOutSlice(self.zcu, a0_ty.childType(self.zcu)))
                        {
                            return reportError(
                                self.zcu,
                                self.anal_unit,
                                self.resolveLoc(self.currentLoc()),
                                null,
                                "zest.uninit.read: std.mem.swap on OutSlice breaks initialized-prefix invariant",
                                .{},
                            );
                        }
                    }
                    const is_alloc_mem_mgmt = blk: {
                        if (!is_std_callee or call.args.len < 2) break :blk false;
                        if (!ZestCommon.isMemAllocatorType(air.typeOf(call.args[0], ip), self.zcu)) break :blk false;
                        const n = orig_nav orelse break :blk false;
                        const cname = ip.getNav(n).name.toSlice(ip);
                        break :blk std.mem.eql(u8, cname, "free") or
                            std.mem.eql(u8, cname, "destroy") or
                            std.mem.eql(u8, cname, "resize") or
                            std.mem.eql(u8, cname, "remap") or
                            std.mem.eql(u8, cname, "realloc") or
                            std.mem.eql(u8, cname, "rawFree") or
                            std.mem.eql(u8, cname, "rawRemap") or
                            std.mem.eql(u8, cname, "rawResize");
                    };
                    const mal_call_kind = classifyMultiArrayListCall(self.zcu, call.callee, call.args);
                    for (call.args, 0..) |arg, arg_idx| {
                        try self.checkValueDefined(arg, report_errors);
                        const arg_ty = air.typeOf(arg, ip);
                        if (self.cur_is_zest and report_errors and try typeContainsAllowZeroPtr(self.zcu, arg_ty)) {
                            return reportError(
                                self.zcu,
                                self.anal_unit,
                                self.resolveLoc(self.currentLoc()),
                                null,
                                "zest.raw.ptr_cast: allowzero pointers are forbidden {s}",
                                .{self.curZestContextPhrase()},
                            );
                        }
                        const arg_val = try self.getVal(arg);
                        const skip_heap_partial_read = blk: {
                            if (arg_val.origins.isEmpty()) break :blk false;
                            for (arg_val.origins.slice()) |ao| {
                                if (ao.alloc_idx >= state.slots.items.len) break :blk false;
                                const s = state.slots.items[ao.alloc_idx];
                                if (!s.is_heap_alloc or s.state != .partial) break :blk false;
                            }
                            break :blk true;
                        };
                        const is_crypto_out_buf = isStdCryptoOutBufferParam(self.zcu, orig_nav, is_std_callee, arg_idx, arg_ty, call.args.len);
                        const is_io_reader_out_buf = io_reader_out_kind != .none and arg_idx == 1;
                        const skip_out_buf_read = (is_out_slice_init and arg_idx == 0) or
                            (is_io_writer_fixed and arg_idx == 0) or
                            (is_channel_init and arg_idx == 0) or
                            (is_alloc_mem_mgmt and arg_idx >= 1) or
                            skip_heap_partial_read or
                            is_crypto_out_buf or
                            is_io_reader_out_buf;
                        {
                            const prev_in_call_arg = self.in_call_arg_check;
                            self.in_call_arg_check = true;
                            defer self.in_call_arg_check = prev_in_call_arg;
                            if (!is_do_not_opt and !skip_out_buf_read) {
                                try self.checkValNestedReads(state, arg_val, arg_ty, report_errors);
                            }
                            if (arg_ty.isPtrAtRuntime(self.zcu) or arg_ty.isSlice(self.zcu)) {
                                if (!skip_out_buf_read) {
                                    try self.checkRead(state, arg, report_errors);
                                }
                            }
                        }
                        if (arg_ty.isPtrAtRuntime(self.zcu) or arg_ty.isSlice(self.zcu)) {
                            if (is_crypto_out_buf) {
                                try self.markTargetSlot(state, arg_val, .{ .kind = .defined });
                            } else if (is_io_reader_out_buf) {
                                switch (io_reader_out_kind) {
                                    .all => {
                                        // Unwrap full-slice `@ptrCast` (`slice(ptr_cast(slice_ptr(base)), mul(slice_len(base), k))`)
                                        // emitted by `std.Io.Reader.readSliceEndian` / `std.mem.sliceAsBytes` so the
                                        // underlying whole buffer is marked `.init` on the non-error path.
                                        var out_val = arg_val;
                                        if (arg.toIndex()) |ai| {
                                            if (tags[@backingInt(ai)] == .slice) {
                                                const sb = air.extraData(Air.Bin, datas[@backingInt(ai)].ty_pl.payload).data;
                                                var ptr_cur = sb.lhs;
                                                for (0..4) |_| {
                                                    const pi = ptr_cur.toIndex() orelse break;
                                                    const pidx = @backingInt(pi);
                                                    switch (tags[pidx]) {
                                                        .ptr_cast, .bit_cast, .bit_cast_safe => ptr_cur = datas[pidx].ty_op.operand,
                                                        .slice_ptr => {
                                                            const base_slice = datas[pidx].ty_op.operand;
                                                            // Confirm slice byte length equals `base_slice.len * @sizeOf(Elem)`
                                                            // (never a subslice or smaller factor of `base_slice`).
                                                            const len_matches = blk_lm: {
                                                                const base_ty = unwrapOptErrType(self.zcu, air.typeOf(base_slice, ip));
                                                                if (isPoisonOrNone(base_ty) or base_ty.zigTypeTag(self.zcu) != .pointer) break :blk_lm false;
                                                                const base_elem = base_ty.childType(self.zcu);
                                                                if (isPoisonOrNone(base_elem) or base_elem.zigTypeTag(self.zcu) == .@"opaque" or !base_elem.hasRuntimeBits(self.zcu)) break :blk_lm false;
                                                                const elem_bytes = base_elem.abiSize(self.zcu);
                                                                const li = sb.rhs.toIndex() orelse break :blk_lm false;
                                                                const lidx = @backingInt(li);
                                                                switch (tags[lidx]) {
                                                                    .slice_len => break :blk_lm elem_bytes == 1 and datas[lidx].ty_op.operand == base_slice,
                                                                    .mul, .mul_safe, .mul_optimized => {
                                                                        const ml = datas[lidx].bin_op.lhs;
                                                                        const mr = datas[lidx].bin_op.rhs;
                                                                        if (ml.toIndex()) |mli| {
                                                                            if (tags[@backingInt(mli)] == .slice_len and
                                                                                datas[@backingInt(mli)].ty_op.operand == base_slice and
                                                                                (ZestCommon.getConstU64(self.zcu, mr) orelse 0) == elem_bytes)
                                                                            {
                                                                                break :blk_lm true;
                                                                            }
                                                                        }
                                                                        if (mr.toIndex()) |mri| {
                                                                            if (tags[@backingInt(mri)] == .slice_len and
                                                                                datas[@backingInt(mri)].ty_op.operand == base_slice and
                                                                                (ZestCommon.getConstU64(self.zcu, ml) orelse 0) == elem_bytes)
                                                                            {
                                                                                break :blk_lm true;
                                                                            }
                                                                        }
                                                                        break :blk_lm false;
                                                                    },
                                                                    else => break :blk_lm false,
                                                                }
                                                            };
                                                            if (len_matches) {
                                                                out_val = try self.getVal(base_slice);
                                                            }
                                                            break;
                                                        },
                                                        else => break,
                                                    }
                                                }
                                            }
                                        }
                                        try self.recordOkOutBuf(state, inst, out_val);
                                    },
                                    .short => {
                                        if (arg_val.origins.count() == 1) {
                                            const so = arg_val.origins.items[0];
                                            if (!so.has_untracked_offset and !pathHasWildcard(so.path) and so.alloc_idx < state.slots.items.len) {
                                                state.slots.items[so.alloc_idx].short_read_call = inst;
                                                try self.short_read_calls.put(self.arena, inst, .{
                                                    .call_inst = inst,
                                                    .origin = so,
                                                });
                                            }
                                        }
                                    },
                                    .none => unreachable,
                                }
                            }
                            for (arg_val.origins.slice()) |ao| {
                                if (ao.alloc_idx < state.slots.items.len) {
                                    try finalizeRlsMatchingPath(self.arena, &state.slots.items[ao.alloc_idx], ao.path);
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
                                    if (!is_std_callee and typeMayContainUntrustedZestContainer(self.zcu, elem_ty)) {
                                        const untrusted_val = try self.buildUntrustedTypeVal(elem_ty, true, 0, 0);
                                        if (!isTrivialDefined(untrusted_val)) {
                                            for (arg_val.origins.slice()) |origin| {
                                                if (origin.alloc_idx >= state.slots.items.len) continue;
                                                self.markSlotModified(origin.alloc_idx, true);
                                                const eff_path = try origin.effectivePath(self.arena);
                                                const elem_path = if (origin.is_elem_view)
                                                    eff_path
                                                else
                                                    try appendPathElem(self.arena, eff_path, null);
                                                const slot = &state.slots.items[origin.alloc_idx];
                                                slot.val = try writeValAtPathTyped(
                                                    self.arena,
                                                    self.zcu,
                                                    slot.val,
                                                    slot.ty,
                                                    elem_path,
                                                    untrusted_val,
                                                    false,
                                                );
                                                slot.undef_loc = self.currentLoc();
                                            }
                                        }
                                    }
                                } else {
                                    const recv_ty = arg_ty.childType(self.zcu);
                                    if (isMultiArrayListStructType(self.zcu, recv_ty)) {
                                        switch (mal_call_kind) {
                                            .alloc_init => {
                                                if (arg_val.origins.count() == 1) {
                                                    const origin = arg_val.origins.items[0];
                                                    if (!origin.has_untracked_offset and !pathHasWildcard(origin.path) and origin.alloc_idx < state.slots.items.len) {
                                                        self.markSlotModified(origin.alloc_idx, false);
                                                        state.slots.items[origin.alloc_idx].val = try clearMalUnderPath(
                                                            self.arena,
                                                            state.slots.items[origin.alloc_idx].val,
                                                            origin.path,
                                                        );
                                                    }
                                                }
                                            },
                                            .deinit_empty => {
                                                const origins = arg_val.origins.slice();
                                                const single = origins.len == 1;
                                                for (origins) |origin| {
                                                    if (origin.alloc_idx >= state.slots.items.len) continue;
                                                    self.markSlotModified(origin.alloc_idx, true);
                                                    const exact = single and !origin.has_untracked_offset and !pathHasWildcard(origin.path);
                                                    const eff_path = try origin.effectivePath(self.arena);
                                                    state.slots.items[origin.alloc_idx].val = try setMalAtPath(
                                                        self.arena,
                                                        state.slots.items[origin.alloc_idx].val,
                                                        eff_path,
                                                        exact,
                                                    );
                                                    state.slots.items[origin.alloc_idx].undef_loc = self.currentLoc();
                                                }
                                            },
                                            .other => {},
                                        }
                                    } else if (arg_idx == 0 and
                                        isBoundedArrayStructType(self.zcu, recv_ty) and
                                        isBoundedArrayShrinkCall(self.zcu, call.callee))
                                    {
                                        const origins = arg_val.origins.slice();
                                        const single = origins.len == 1;
                                        for (origins) |origin| {
                                            if (origin.alloc_idx >= state.slots.items.len) continue;
                                            self.markSlotModified(origin.alloc_idx, true);
                                            const exact = single and !origin.has_untracked_offset and !pathHasWildcard(origin.path);
                                            const eff_path = try origin.effectivePath(self.arena);
                                            state.slots.items[origin.alloc_idx].val = try setMalAtPath(
                                                self.arena,
                                                state.slots.items[origin.alloc_idx].val,
                                                eff_path,
                                                exact,
                                            );
                                            state.slots.items[origin.alloc_idx].undef_loc = self.currentLoc();
                                        }
                                    } else if (!is_std_callee and arg_idx == 0 and orig_nav != null and
                                        std.mem.eql(u8, ip.getNav(orig_nav.?).name.toSlice(ip), "deinit") and
                                        !ZestCommon.isTypeInStdMod(recv_ty, self.zcu))
                                    {
                                        try self.markTargetSlot(state, arg_val, .{ .kind = .undef });
                                    } else if (!is_std_callee and typeMayContainUntrustedZestContainer(self.zcu, recv_ty)) {
                                        const untrusted_val = try self.buildUntrustedTypeVal(recv_ty, true, 0, 0);
                                        if (!isTrivialDefined(untrusted_val)) {
                                            for (arg_val.origins.slice()) |origin| {
                                                if (origin.alloc_idx >= state.slots.items.len) continue;
                                                self.markSlotModified(origin.alloc_idx, true);
                                                const eff_path = try origin.effectivePath(self.arena);
                                                const slot = &state.slots.items[origin.alloc_idx];
                                                slot.val = try writeValAtPathTyped(
                                                    self.arena,
                                                    self.zcu,
                                                    slot.val,
                                                    slot.ty,
                                                    eff_path,
                                                    untrusted_val,
                                                    false,
                                                );
                                                slot.undef_loc = self.currentLoc();
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }

                    var ret_val = try self.buildUntrustedTypeVal(ret_ty, !(is_out_slice_init or is_io_writer_fixed), 0, 0);
                    if (is_out_slice_init or is_io_writer_fixed) {
                        const buf_val = try self.getVal(call.args[0]);
                        const buf_field_name = if (is_out_slice_init) "buf" else "buffer";
                        if (!buf_val.origins.isEmpty() or buf_val.ptr_taint.mal_bytes or buf_val.ptr_taint.always_uninit) {
                            if (structFieldIndexByName(self.zcu, ret_ty, buf_field_name)) |buf_idx| {
                                ret_val = try putField(self.arena, ret_val, @intCast(buf_idx), .{
                                    .origins = buf_val.origins,
                                    .ptr_taint = .{
                                        .mal_bytes = buf_val.ptr_taint.mal_bytes,
                                        .always_uninit = buf_val.ptr_taint.always_uninit,
                                    },
                                });
                            }
                        }
                    } else if (typeMayContainUntrustedZestContainer(self.zcu, ret_ty)) {
                        ret_val.is_untrusted_container = true;
                    }
                    if (self.heap_alloc_slots.get(inst)) |slot_idx| {
                        if (slot_idx < state.slots.items.len) {
                            state.slots.items[slot_idx].state = .uninit;
                            state.slots.items[slot_idx].val = .{ .kind = .undef };
                            state.slots.items[slot_idx].undef_loc = self.currentLoc();
                            state.slots.items[slot_idx].const_int = null;
                            ret_val.kind = .defined;
                            ret_val.origins = try OriginList.single(self.arena, .{ .alloc_idx = slot_idx, .is_partial = false });
                        }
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
                    // Zig lowers `buf[0..n]` to `sub(n, @.zero_usize)` before `.slice`;
                    // preserve the `readSliceShort` length provenance across `- 0`.
                    if ((tag == .sub or tag == .sub_safe or tag == .sub_optimized) and
                        (ZestCommon.getConstU64(self.zcu, data.bin_op.rhs) orelse 1) == 0)
                    {
                        if (data.bin_op.lhs.toIndex()) |lhs_inst| {
                            if (self.short_read_lens.get(lhs_inst)) |srb| {
                                try self.short_read_lens.put(self.arena, inst, srb);
                            }
                        }
                    }
                },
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
                => {
                    const bin = air.extraData(Air.Bin, data.ty_pl.payload).data;
                    try self.checkValueDefined(bin.lhs, report_errors);
                    try self.checkValueDefined(bin.rhs, report_errors);
                },
                .cmp_vector,
                .cmp_vector_optimized,
                => {
                    const vc = air.extraData(Air.VectorCmp, data.ty_pl.payload).data;
                    try self.checkValueDefined(vc.lhs, report_errors);
                    try self.checkValueDefined(vc.rhs, report_errors);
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
                    const orig_inline_nav = ZestCommon.resolveFuncOrigNav(self.zcu, dbg_blk.func);
                    if (saved_is_zest and report_errors and isStdMemSwapNav(self.zcu, orig_inline_nav)) {
                        for (dbg_blk.body) |binst| {
                            if (tags[@backingInt(binst)] != .dbg_arg_inline) continue;
                            const arg_ref = datas[@backingInt(binst)].pl_op.operand;
                            const a0_ty = air.typeOf(arg_ref, ip);
                            if (!isPoisonOrNone(a0_ty) and a0_ty.zigTypeTag(self.zcu) == .pointer and
                                typeMayContainOutSlice(self.zcu, a0_ty.childType(self.zcu)))
                            {
                                return reportError(
                                    self.zcu,
                                    self.anal_unit,
                                    self.resolveLoc(self.currentLoc()),
                                    null,
                                    "zest.uninit.read: std.mem.swap on OutSlice breaks initialized-prefix invariant",
                                    .{},
                                );
                            }
                            break;
                        }
                    }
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
                    if (saved_is_zest and !isStdModNav(self.zcu, orig_inline_nav) and
                        std.mem.eql(u8, ip.getNav(orig_inline_nav).name.toSlice(ip), "deinit"))
                    {
                        for (dbg_blk.body) |binst| {
                            if (tags[@backingInt(binst)] != .dbg_arg_inline) continue;
                            const arg_ref = datas[@backingInt(binst)].pl_op.operand;
                            const arg_ty = air.typeOf(arg_ref, ip);
                            if (!isPoisonOrNone(arg_ty) and arg_ty.zigTypeTag(self.zcu) == .pointer and arg_ty.ptrIsMutable(self.zcu)) {
                                const recv_ty = arg_ty.childType(self.zcu);
                                if (!ZestCommon.isTypeInStdMod(recv_ty, self.zcu)) {
                                    const arg_val = try self.getVal(arg_ref);
                                    try self.markTargetSlot(state, arg_val, .{ .kind = .undef });
                                }
                            }
                            break;
                        }
                    }
                    if (!try self.applyBlockResult(inst, state) and exit == .terminated) {
                        return .terminated;
                    }
                    // `std.Io.Reader.readSliceEndian` is `inline fn` returning `Error!void`:
                    // its internal `try readSliceAll(...)` joins the error and success branches
                    // at `dbg_inline_block` exit (producing `.maybe_init`), so register the
                    // full destination slice (`buffer`, 2nd `dbg_arg_inline`) in `ok_out_bufs`
                    // so the caller's non-error path promotes it to `.init` while the error path
                    // still rejects uninitialized reads.
                    if (isStdModNav(self.zcu, orig_inline_nav)) {
                        const inline_fqn = ip.getNav(orig_inline_nav).fqn.toSlice(ip);
                        if (std.mem.eql(u8, inline_fqn, "Io.Reader.readSliceEndian") or
                            std.mem.endsWith(u8, inline_fqn, ".Io.Reader.readSliceEndian"))
                        {
                            var arg_count: usize = 0;
                            for (dbg_blk.body) |binst| {
                                if (tags[@backingInt(binst)] != .dbg_arg_inline) continue;
                                if (arg_count == 1) {
                                    const buf_ref = datas[@backingInt(binst)].pl_op.operand;
                                    const buf_ty = unwrapOptErrType(self.zcu, air.typeOf(buf_ref, ip));
                                    if (!isPoisonOrNone(buf_ty) and buf_ty.zigTypeTag(self.zcu) == .pointer and
                                        buf_ty.ptrSize(self.zcu) == .slice and buf_ty.ptrIsMutable(self.zcu))
                                    {
                                        try self.recordOkOutBuf(state, inst, try self.getVal(buf_ref));
                                    }
                                    break;
                                }
                                arg_count += 1;
                            }
                        }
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
                    if (tr.error_union.toIndex()) |eu_inst| {
                        try self.applyOkOutBuf(state, eu_inst);
                        if (self.short_read_calls.get(eu_inst)) |srb| {
                            try self.short_read_lens.put(self.arena, inst, srb);
                        }
                    }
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
                    if (cb.condition.toIndex()) |cond_inst| {
                        const cond_tag = tags[@backingInt(cond_inst)];
                        if (cond_tag == .is_err or cond_tag == .is_non_err) {
                            if (datas[@backingInt(cond_inst)].un_op.toIndex()) |eu_inst| {
                                if (cond_tag == .is_err) {
                                    try self.applyOkOutBuf(state, eu_inst);
                                } else {
                                    try self.applyOkOutBuf(&then_state, eu_inst);
                                }
                            }
                        }
                    }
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

                    const prev_modified = self.loop_modified;
                    const prev_non_def = self.loop_wrote_non_defined;
                    const modified = try self.arena.alloc(bool, header_state.slots.items.len);
                    const wrote_non_def = try self.arena.alloc(bool, header_state.slots.items.len);
                    @memset(modified, false);
                    @memset(wrote_non_def, false);
                    self.loop_modified = modified;
                    self.loop_wrote_non_defined = wrote_non_def;
                    defer {
                        if (prev_modified) |pm| {
                            const n = @min(pm.len, modified.len);
                            for (modified[0..n], 0..) |m, i| {
                                if (m) pm[i] = true;
                            }
                        }
                        if (prev_non_def) |pn| {
                            const n = @min(pn.len, wrote_non_def.len);
                            for (wrote_non_def[0..n], 0..) |m, i| {
                                if (m) pn[i] = true;
                            }
                        }
                        self.loop_modified = prev_modified;
                        self.loop_wrote_non_defined = prev_non_def;
                    }

                    var iter: usize = 0;
                    const max_iters: usize = 64;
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
                                try widenModified(self.arena, self.zcu, &header_state, &repeat_state, modified, wrote_non_def, self.currentLoc());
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
                    if (self.loop_exit_promotions.get(inst)) |base_slot| {
                        if (base_slot < state.slots.items.len) {
                            var promoted = try self.cloneState(state);
                            promoted.slots.items[base_slot].state = .init;
                            promoted.slots.items[base_slot].val = .{ .kind = .defined };
                            promoted.slots.items[base_slot].undef_loc = null;
                            promoted.slots.items[base_slot].const_int = null;
                            try self.mergeBlockJoin(data.br.block_inst, &promoted, data.br.operand);
                            return .terminated;
                        }
                    }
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
                    const ret_val = try self.getVal(data.un_op);
                    const ret_ty = air.typeOf(data.un_op, ip);
                    try self.checkValReturnedDefined(state, ret_val, ret_ty, report_errors);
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
    const owner_file = zcu.fileByIndex(zcu.navFileScopeIndex(owner_nav));
    const is_zest = owner_file.isZest();
    const tags = air.instructions.items(.tag);
    log.debug("checkFunc {f} ({d} air insts)", .{ zcu.fmtAnalUnit(anal_unit), tags.len });

    {
        var arena_impl: std.heap.ArenaAllocator = .init(zcu.gpa);
        defer arena_impl.deinit();

        var checker: UninitChecker = .{
            .arena = arena_impl.allocator(),
            .pt = pt,
            .zcu = zcu,
            .air = air,
            .anal_unit = anal_unit,
            .cur_nav = owner_nav,
            .cur_is_zest = is_zest,
            .enclosing_is_zest = is_zest,
        };
        var state = try checker.prePopulateAllocs();
        _ = try checker.analyzeBody(air.getMainBody(), &state, true);
    }

    if (zcu.failed_analysis.contains(anal_unit)) return;

    if (is_zest) {
        try ZestCore.checkFunc(pt, func_index, air);
    }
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
