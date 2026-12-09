//! Algebraic identities, constant folding, and constant switch/aggregate evaluation for ZestOpt.

const std = @import("std");
const assert = std.debug.assert;
const Allocator = std.mem.Allocator;

const Air = @import("../Air.zig");
const InternPool = @import("../InternPool.zig");
const Type = @import("../Type.zig");
const Value = @import("../Value.zig");
const Zcu = @import("../Zcu.zig");

const DataflowCtx = @import("dataflow.zig");

pub const FoldedBranch = union(enum) {
    cond_then,
    cond_else,
    switch_case: u32,
    switch_else,
    /// Constant-error `try` / `try_cold`: always enters `else_body` and truncates the fallthrough tail.
    try_else,
};

pub fn isWeakExternPtr(ip: *const InternPool, idx: InternPool.Index) bool {
    return switch (ip.indexToKey(idx)) {
        .ptr => |p| switch (p.base_addr) {
            .nav => |nav_idx| if (ip.getNav(nav_idx).getExtern(ip)) |ext| ext.linkage == .weak else false,
            else => false,
        },
        else => false,
    };
}

/// Returns true iff `ptr_ty` is a non-packed, non-vector-indexed pointer.
/// Pointers with `packed_offset.host_size != 0`, `packed_offset.bit_offset != 0`, or
/// `flags.vector_index != .none` encode an address or lane adjustment in the pointer
/// type itself rather than in a separate address-computation instruction, so they must
/// never be aliased to byte offset 0 of their base pointer.
pub fn isPlainPtr(zcu: *const Zcu, ptr_ty: Type) bool {
    if (ptr_ty.zigTypeTag(zcu) != .pointer) return false;
    const info = ptr_ty.ptrInfo(zcu);
    return info.packed_offset.host_size == 0 and
        info.packed_offset.bit_offset == 0 and
        info.flags.vector_index == .none;
}

pub fn isConcreteIntKey(ip: *const InternPool, idx: InternPool.Index) bool {
    return ip.indexToKey(idx) == .int;
}

pub fn isConcreteComparableIntOrEnum(ip: *const InternPool, idx: InternPool.Index) bool {
    if (idx == .undef or idx == .unreachable_value or ip.isUndef(idx)) return false;
    return switch (ip.indexToKey(idx)) {
        .int => true,
        .enum_tag => |et| isConcreteIntKey(ip, et.int),
        else => false,
    };
}

pub fn tryMatchConstSwitch(opt: *const DataflowCtx, sw: Air.UnwrappedSwitch) Allocator.Error!?FoldedBranch {
    const zcu = opt.pt.zcu;
    const ip = &zcu.intern_pool;
    const op_ip = sw.operand.toInterned() orelse return null;
    if (op_ip == .undef or op_ip == .unreachable_value or ip.isUndef(op_ip)) return null;

    const op_key = ip.indexToKey(op_ip);
    const is_bool = op_ip == .bool_true or op_ip == .bool_false;
    const is_err = op_key == .err;
    const is_exact_only = is_bool or is_err;
    if (!is_exact_only and !isConcreteComparableIntOrEnum(ip, op_ip)) return null;

    const op_val = Value.fromInterned(op_ip);
    var it = sw.iterateCases();
    while (it.next()) |case| {
        for (case.items) |item_ref| {
            const item_ip = item_ref.toInterned() orelse return null;
            if (is_bool) {
                if (item_ip == op_ip) return .{ .switch_case = case.idx };
            } else if (is_err) {
                // Compare interned error names rather than InternPool indices so error values
                // from distinct error-set types (e.g. `anyerror` vs `error{A,B}`) match properly.
                const item_key = ip.indexToKey(item_ip);
                if (item_key != .err) return null;
                if (item_key.err.name == op_key.err.name) return .{ .switch_case = case.idx };
            } else {
                if (!isConcreteComparableIntOrEnum(ip, item_ip)) return null;
                if (op_val.order(Value.fromInterned(item_ip), zcu) == .eq) {
                    return .{ .switch_case = case.idx };
                }
            }
        }
        for (case.ranges) |range| {
            if (is_exact_only) return null;
            const lo_ip = range[0].toInterned() orelse return null;
            const hi_ip = range[1].toInterned() orelse return null;
            if (!isConcreteComparableIntOrEnum(ip, lo_ip) or !isConcreteComparableIntOrEnum(ip, hi_ip)) return null;
            const lo_val = Value.fromInterned(lo_ip);
            const hi_val = Value.fromInterned(hi_ip);
            if (op_val.order(lo_val, zcu) != .lt and op_val.order(hi_val, zcu) != .gt) {
                return .{ .switch_case = case.idx };
            }
        }
    }
    if (it.elseBody().len > 0) return .switch_else;
    return null;
}

pub fn getConstU128(zcu: *const Zcu, ref: Air.Inst.Ref) ?u128 {
    const ip = &zcu.intern_pool;
    const ip_idx = ref.toInterned() orelse return null;
    if (!isConcreteIntKey(ip, ip_idx)) return null;
    var space: Value.BigIntSpace = undefined;
    return Value.fromInterned(ip_idx).toBigInt(&space, zcu).toInt(u128) catch null;
}

pub fn getConstU64(zcu: *const Zcu, ref: Air.Inst.Ref) ?u64 {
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

pub fn isConstInt(opt: *const DataflowCtx, ref: Air.Inst.Ref, expected: u64) bool {
    const v = getConstU64(opt.pt.zcu, ref) orelse return false;
    return v == expected;
}

pub fn isZeroInt(opt: *const DataflowCtx, ref: Air.Inst.Ref) bool {
    return isConstInt(opt, ref, 0);
}

pub fn isOneInt(opt: *const DataflowCtx, ref: Air.Inst.Ref) bool {
    return isConstInt(opt, ref, 1);
}

pub fn foldIntBitOp(pt: Zcu.PerThread, gpa: Allocator, tag: Air.Inst.Tag, val: Value, ty: Type) Allocator.Error!Value {
    const zcu = pt.zcu;
    const info = ty.intInfo(zcu);
    var val_space: Value.BigIntSpace = undefined;
    const val_bigint = val.toBigInt(&val_space, zcu);
    const limbs = try gpa.alloc(
        std.math.big.Limb,
        std.math.big.int.calcTwosCompLimbCount(info.bits),
    );
    defer gpa.free(limbs);
    var result_bigint: std.math.big.int.Mutable = .{ .limbs = limbs, .positive = undefined, .len = undefined };
    switch (tag) {
        .bit_reverse => result_bigint.bitReverse(val_bigint, info.signedness, info.bits),
        .byte_swap => result_bigint.byteSwap(val_bigint, info.signedness, @divExact(info.bits, 8)),
        else => unreachable,
    }
    return pt.intValue_big(ty, result_bigint.toConst());
}

pub fn tryFoldAlgebraic(opt: *const DataflowCtx, inst: Air.Inst.Index) Allocator.Error!?Air.Inst.Ref {
    const zcu = opt.pt.zcu;
    const ip = &zcu.intern_pool;
    const tag = opt.air.instructions.items(.tag)[@backingInt(inst)];
    const data = opt.air.instructions.items(.data)[@backingInt(inst)];

    switch (tag) {
        .splat => {
            // Sema always folds `@splat` of a comptime-known scalar into a constant aggregate,
            // so x86_64 codegen does not expect a constant immediate operand on `.splat`.
            // When inlining + block flattening exposes a constant operand, fold `.splat` to
            // a constant aggregate as well.
            const ty_op = data.ty_op;
            if (ty_op.operand.toInterned()) |scalar_ip| {
                const dest_ty = ty_op.ty;
                const scalar_val = Value.fromInterned(scalar_ip);
                switch (dest_ty.zigTypeTag(zcu)) {
                    .vector => {
                        return Air.Inst.Ref.fromValue(try opt.pt.aggregateSplatValue(dest_ty, scalar_val));
                    },
                    .array => {
                        const len = dest_ty.arrayLen(zcu);
                        if (len == 0) {
                            return Air.Inst.Ref.fromValue(try opt.pt.aggregateValue(dest_ty, &.{}));
                        }
                        if (dest_ty.sentinel(zcu)) |sentinel| {
                            if (sentinel.toIntern() != scalar_ip) {
                                const elems = try opt.gpa.alloc(InternPool.Index, @intCast(len + 1));
                                defer opt.gpa.free(elems);
                                @memset(elems[0..@intCast(len)], scalar_ip);
                                elems[@intCast(len)] = sentinel.toIntern();
                                return Air.Inst.Ref.fromValue(try opt.pt.aggregateValue(dest_ty, elems));
                            }
                        }
                        return Air.Inst.Ref.fromValue(try opt.pt.aggregateSplatValue(dest_ty, scalar_val));
                    },
                    else => {},
                }
            }
        },
        .clz, .ctz, .popcount => {
            const ty_op = data.ty_op;
            if (ty_op.operand.toInterned()) |op_ip| {
                const op_val = Value.fromInterned(op_ip);
                const op_ty = opt.air.typeOf(ty_op.operand, ip);
                const res_ty = ty_op.ty;
                if (op_val.isUndef(zcu)) return try opt.pt.undefRef(res_ty);
                switch (op_ty.zigTypeTag(zcu)) {
                    .int => {
                        const count: u64 = switch (tag) {
                            .clz => op_val.clz(op_ty, zcu),
                            .ctz => op_val.ctz(op_ty, zcu),
                            .popcount => op_val.popCount(op_ty, zcu),
                            else => unreachable,
                        };
                        return try opt.pt.intRef(res_ty, count);
                    },
                    .vector => {
                        const vec_len = op_ty.vectorLen(zcu);
                        const scalar_ty = op_ty.scalarType(zcu);
                        const res_scalar_ty = res_ty.scalarType(zcu);
                        const elems = try opt.gpa.alloc(InternPool.Index, vec_len);
                        defer opt.gpa.free(elems);
                        for (elems, 0..) |*elem, i| {
                            const elem_val = try op_val.elemValue(opt.pt, i);
                            if (elem_val.isUndef(zcu)) {
                                elem.* = (try opt.pt.undefValue(res_scalar_ty)).toIntern();
                            } else {
                                const count: u64 = switch (tag) {
                                    .clz => elem_val.clz(scalar_ty, zcu),
                                    .ctz => elem_val.ctz(scalar_ty, zcu),
                                    .popcount => elem_val.popCount(scalar_ty, zcu),
                                    else => unreachable,
                                };
                                elem.* = (try opt.pt.intValue(res_scalar_ty, count)).toIntern();
                            }
                        }
                        return Air.Inst.Ref.fromValue(try opt.pt.aggregateValue(res_ty, elems));
                    },
                    else => {},
                }
            }
        },
        .bit_reverse, .byte_swap => {
            const ty_op = data.ty_op;
            if (ty_op.operand.toInterned()) |op_ip| {
                const op_val = Value.fromInterned(op_ip);
                const res_ty = ty_op.ty;
                if (op_val.isUndef(zcu)) return try opt.pt.undefRef(res_ty);
                switch (res_ty.zigTypeTag(zcu)) {
                    .int => {
                        return Air.Inst.Ref.fromValue(try foldIntBitOp(opt.pt, opt.gpa, tag, op_val, res_ty));
                    },
                    .vector => {
                        const vec_len = res_ty.vectorLen(zcu);
                        const elem_ty = res_ty.childType(zcu);
                        const elems = try opt.gpa.alloc(InternPool.Index, vec_len);
                        defer opt.gpa.free(elems);
                        for (elems, 0..) |*elem, i| {
                            const elem_val = try op_val.elemValue(opt.pt, i);
                            elem.* = if (elem_val.isUndef(zcu))
                                elem_val.toIntern()
                            else
                                (try foldIntBitOp(opt.pt, opt.gpa, tag, elem_val, elem_ty)).toIntern();
                        }
                        return Air.Inst.Ref.fromValue(try opt.pt.aggregateValue(res_ty, elems));
                    },
                    else => {},
                }
            }
        },
        .add, .add_optimized, .add_wrap, .add_sat, .bit_or, .xor => {
            const bin = data.bin_op;
            const lhs_ty = opt.air.typeOf(bin.lhs, ip);
            const zig_tag = lhs_ty.zigTypeTag(zcu);
            if (zig_tag == .int) {
                if (isZeroInt(opt, bin.rhs)) return bin.lhs;
                if (isZeroInt(opt, bin.lhs)) return bin.rhs;
                if (bin.lhs == bin.rhs) {
                    if (tag == .bit_or) return bin.lhs;
                }
                const info = lhs_ty.intInfo(zcu);
                if (info.signedness == .unsigned and info.bits <= 64) {
                    const mask: u64 = if (info.bits == 64) std.math.maxInt(u64) else (@as(u64, 1) << @intCast(info.bits)) - 1;
                    if (getConstU64(zcu, bin.lhs)) |a| {
                        if (getConstU64(zcu, bin.rhs)) |b| {
                            switch (tag) {
                                .bit_or => return try opt.pt.intRef(lhs_ty, (a | b) & mask),
                                .xor => return try opt.pt.intRef(lhs_ty, (a ^ b) & mask),
                                .add_wrap => return try opt.pt.intRef(lhs_ty, (a +% b) & mask),
                                .add => {
                                    const sum = @addWithOverflow(a, b);
                                    if (sum[1] == 0 and sum[0] <= mask) return try opt.pt.intRef(lhs_ty, sum[0]);
                                },
                                else => {},
                            }
                        }
                    }
                    // Associative constant folding (LLVM InstCombine):
                    //   (x op C1) op C2 -> x op (C1 op C2) for `xor`, `bit_or`, `add_wrap`.
                    if (tag == .xor or tag == .bit_or or tag == .add_wrap) {
                        const rhs_c = getConstU64(zcu, bin.rhs);
                        const lhs_c = if (rhs_c == null) getConstU64(zcu, bin.lhs) else null;
                        if (rhs_c orelse lhs_c) |c2| {
                            const other = if (rhs_c != null) bin.lhs else bin.rhs;
                            if (other.toIndexAllowNone()) |oidx| {
                                if (opt.air.instructions.items(.tag)[@backingInt(oidx)] == tag) {
                                    const obin = opt.air.instructions.items(.data)[@backingInt(oidx)].bin_op;
                                    const olhs = opt.resolve(obin.lhs);
                                    const orhs = opt.resolve(obin.rhs);
                                    const ic_rhs = getConstU64(zcu, orhs);
                                    const ic_lhs = if (ic_rhs == null) getConstU64(zcu, olhs) else null;
                                    if (ic_rhs orelse ic_lhs) |c1| {
                                        const base_x = if (ic_rhs != null) olhs else orhs;
                                        if (opt.air.typeOf(base_x, ip).toIntern() == lhs_ty.toIntern()) {
                                            const combined: u64 = switch (tag) {
                                                .xor => (c1 ^ c2) & mask,
                                                .bit_or => (c1 | c2) & mask,
                                                .add_wrap => (c1 +% c2) & mask,
                                                else => unreachable,
                                            };
                                            if (combined == 0) return base_x;
                                            if (tag == .bit_or and combined == mask) return try opt.pt.intRef(lhs_ty, mask);
                                            const new_c = try opt.pt.intRef(lhs_ty, combined);
                                            opt.air.instructions.items(.data)[@backingInt(inst)] = .{
                                                .bin_op = .{ .lhs = base_x, .rhs = new_c },
                                            };
                                            return null;
                                        }
                                    }
                                }
                            }
                        }
                    }
                    // Bit-repack identity (LLVM InstCombine):
                    //   shl(shr(x, K), K) | lo(x, K) -> x
                    // where `lo(x, K)` is `int_cast(uW, trunc(uK, x))` or `bit_and(x, (1<<K)-1)`.
                    if (tag == .bit_or and info.bits >= 8) {
                        if (matchBitRepackIdentity(opt, zcu, ip, lhs_ty, info.bits, bin.lhs, bin.rhs) orelse
                            matchBitRepackIdentity(opt, zcu, ip, lhs_ty, info.bits, bin.rhs, bin.lhs)) |orig_x|
                        {
                            return orig_x;
                        }
                    }
                }
            } else if (zig_tag == .bool) {
                if (tag == .bit_or) {
                    if (bin.lhs == .bool_true or bin.rhs == .bool_true) return .bool_true;
                    if (bin.lhs == .bool_false) return bin.rhs;
                    if (bin.rhs == .bool_false) return bin.lhs;
                    if (bin.lhs == bin.rhs) return bin.lhs;
                } else if (tag == .xor) {
                    if (bin.lhs == .bool_false) return bin.rhs;
                    if (bin.rhs == .bool_false) return bin.lhs;
                    if (bin.lhs == bin.rhs) return .bool_false;
                }
            }
        },
        .sub, .sub_optimized, .sub_wrap, .sub_sat => {
            const bin = data.bin_op;
            const lhs_ty = opt.air.typeOf(bin.lhs, ip);
            if (lhs_ty.zigTypeTag(zcu) == .int) {
                if (isZeroInt(opt, bin.rhs)) return bin.lhs;
                const info = lhs_ty.intInfo(zcu);
                if (info.signedness == .unsigned and info.bits <= 64) {
                    if (getConstU64(zcu, bin.lhs)) |a| {
                        if (getConstU64(zcu, bin.rhs)) |b| {
                            const mask: u64 = if (info.bits == 64) std.math.maxInt(u64) else (@as(u64, 1) << @intCast(info.bits)) - 1;
                            if (tag == .sub_wrap) {
                                return try opt.pt.intRef(lhs_ty, (a -% b) & mask);
                            } else if ((tag == .sub or tag == .sub_optimized) and a >= b) {
                                return try opt.pt.intRef(lhs_ty, a - b);
                            }
                        }
                    }
                }
            }
        },
        .mul, .mul_optimized, .mul_wrap, .mul_sat => {
            const bin = data.bin_op;
            const lhs_ty = opt.air.typeOf(bin.lhs, ip);
            if (lhs_ty.zigTypeTag(zcu) == .int) {
                if (isOneInt(opt, bin.rhs)) return bin.lhs;
                if (isOneInt(opt, bin.lhs)) return bin.rhs;
                if (isZeroInt(opt, bin.rhs)) return bin.rhs;
                if (isZeroInt(opt, bin.lhs)) return bin.lhs;

                const info = lhs_ty.intInfo(zcu);
                if (tag == .mul_wrap and info.signedness == .unsigned and info.bits == 128) {
                    if (getConstU128(zcu, bin.lhs)) |a| {
                        if (getConstU128(zcu, bin.rhs)) |b| {
                            return try opt.pt.intRef(lhs_ty, a *% b);
                        }
                    }
                }

                // Strength-reduce `mul` / `mul_wrap` by a power of 2 to `shl` in-place.
                if (tag == .mul or tag == .mul_optimized or tag == .mul_wrap) {
                    const bits = lhs_ty.intInfo(zcu).bits;
                    if (bits == 8 or bits == 16 or bits == 32 or bits == 64) {
                        const rhs_c = getConstU64(zcu, bin.rhs);
                        const lhs_c = if (rhs_c == null) getConstU64(zcu, bin.lhs) else null;
                        const pow2_val = rhs_c orelse lhs_c;
                        const other_op = if (rhs_c != null) bin.lhs else bin.rhs;
                        if (pow2_val) |v| {
                            if (v >= 2 and (v & (v - 1)) == 0) {
                                const shift_amt: u64 = @ctz(v);
                                if (shift_amt < bits) {
                                    const shift_ty = try opt.pt.intType(.unsigned, std.math.log2_int(u16, bits));
                                    const shift_ref = try opt.pt.intRef(shift_ty, shift_amt);
                                    opt.air.instructions.items(.tag)[@backingInt(inst)] = .shl;
                                    opt.air.instructions.items(.data)[@backingInt(inst)] = .{
                                        .bin_op = .{ .lhs = other_op, .rhs = shift_ref },
                                    };
                                    return null;
                                }
                            }
                        }
                    }
                }
            }
        },
        .bit_and => {
            const bin = data.bin_op;
            const lhs_ty = opt.air.typeOf(bin.lhs, ip);
            const zig_tag = lhs_ty.zigTypeTag(zcu);
            if (zig_tag == .int) {
                if (isZeroInt(opt, bin.rhs)) return bin.rhs;
                if (isZeroInt(opt, bin.lhs)) return bin.lhs;
                if (bin.lhs == bin.rhs) return bin.lhs;
                const info = lhs_ty.intInfo(zcu);
                if (info.signedness == .unsigned and info.bits <= 64) {
                    const lhs_c = getConstU64(zcu, bin.lhs);
                    const rhs_c = getConstU64(zcu, bin.rhs);
                    if (lhs_c != null and rhs_c != null) {
                        return try opt.pt.intRef(lhs_ty, lhs_c.? & rhs_c.?);
                    }
                    // Fold redundant `bit_and` when mask covers all possible non-zero bits:
                    //   - `x & all_ones` -> `x`
                    //   - `(x >> k) & mask` -> `x >> k` when `mask` keeps all `N - k` low bits
                    const mask_c = rhs_c orelse lhs_c;
                    const other_op = if (rhs_c != null) bin.lhs else bin.rhs;
                    if (mask_c) |mask| {
                        const all_ones: u64 = if (info.bits == 64)
                            std.math.maxInt(u64)
                        else
                            (@as(u64, 1) << @intCast(info.bits)) - 1;
                        if ((mask & all_ones) == all_ones) return other_op;
                        if (other_op.toIndexAllowNone()) |op_idx| {
                            const op_tag = opt.air.instructions.items(.tag)[@backingInt(op_idx)];
                            if (op_tag == .shr or op_tag == .shr_exact) {
                                const shr_bin = opt.air.instructions.items(.data)[@backingInt(op_idx)].bin_op;
                                if (getConstU64(zcu, shr_bin.rhs)) |k| {
                                    if (k < info.bits) {
                                        const rem_bits: u16 = info.bits - @as(u16, @intCast(k));
                                        const max_possible: u64 = if (rem_bits == 64)
                                            std.math.maxInt(u64)
                                        else
                                            (@as(u64, 1) << @intCast(rem_bits)) - 1;
                                        if ((mask & max_possible) == max_possible) return other_op;
                                    }
                                }
                            } else if (op_tag == .bit_and) {
                                // Associative constant fold: `(x & C1) & C2 -> x & (C1 & C2)`.
                                const obin = opt.air.instructions.items(.data)[@backingInt(op_idx)].bin_op;
                                const olhs = opt.resolve(obin.lhs);
                                const orhs = opt.resolve(obin.rhs);
                                const ic_rhs = getConstU64(zcu, orhs);
                                const ic_lhs = if (ic_rhs == null) getConstU64(zcu, olhs) else null;
                                if (ic_rhs orelse ic_lhs) |c1| {
                                    const base_x = if (ic_rhs != null) olhs else orhs;
                                    if (opt.air.typeOf(base_x, ip).toIntern() == lhs_ty.toIntern()) {
                                        const combined = (c1 & mask) & all_ones;
                                        if (combined == 0) return try opt.pt.intRef(lhs_ty, 0);
                                        const new_c = try opt.pt.intRef(lhs_ty, combined);
                                        opt.air.instructions.items(.data)[@backingInt(inst)] = .{
                                            .bin_op = .{ .lhs = base_x, .rhs = new_c },
                                        };
                                        return null;
                                    }
                                }
                            } else if (op_tag == .bit_or) {
                                // Demanded-bits identity (LLVM InstCombine):
                                // `(a | C1) & C2 -> C2` when `(C1 & C2) == C2` (all masked bits forced to 1).
                                const obin = opt.air.instructions.items(.data)[@backingInt(op_idx)].bin_op;
                                const olhs = opt.resolve(obin.lhs);
                                const orhs = opt.resolve(obin.rhs);
                                const ic_rhs = getConstU64(zcu, orhs);
                                const ic_lhs = if (ic_rhs == null) getConstU64(zcu, olhs) else null;
                                if (ic_rhs orelse ic_lhs) |c1| {
                                    const masked = mask & all_ones;
                                    if ((c1 & masked) == masked) {
                                        return try opt.pt.intRef(lhs_ty, masked);
                                    }
                                }
                            }
                        }
                    }
                }
            } else if (zig_tag == .bool) {
                if (bin.lhs == .bool_false or bin.rhs == .bool_false) return .bool_false;
                if (bin.lhs == .bool_true) return bin.rhs;
                if (bin.rhs == .bool_true) return bin.lhs;
                if (bin.lhs == bin.rhs) return bin.lhs;
            }
        },
        .rem, .rem_optimized, .mod, .mod_optimized => {
            const bin = data.bin_op;
            const lhs_ty = opt.air.typeOf(bin.lhs, ip);
            if (lhs_ty.zigTypeTag(zcu) == .int) {
                const info = lhs_ty.intInfo(zcu);
                if (info.signedness == .unsigned and info.bits <= 64) {
                    if (getConstU64(zcu, bin.rhs)) |v| {
                        if (v == 1) {
                            return try opt.pt.intRef(lhs_ty, 0);
                        } else if (v >= 2 and (v & (v - 1)) == 0) {
                            if (getConstU64(zcu, bin.lhs)) |a| {
                                return try opt.pt.intRef(lhs_ty, a & (v - 1));
                            }
                            const mask_ref = try opt.pt.intRef(lhs_ty, v - 1);
                            opt.air.instructions.items(.tag)[@backingInt(inst)] = .bit_and;
                            opt.air.instructions.items(.data)[@backingInt(inst)] = .{
                                .bin_op = .{ .lhs = bin.lhs, .rhs = mask_ref },
                            };
                            return null;
                        }
                    }
                }
            }
        },
        .div_trunc, .div_trunc_optimized, .div_floor, .div_floor_optimized, .div_exact, .div_exact_optimized => {
            const bin = data.bin_op;
            const lhs_ty = opt.air.typeOf(bin.lhs, ip);
            if (lhs_ty.zigTypeTag(zcu) == .int) {
                const info = lhs_ty.intInfo(zcu);
                if (info.signedness == .unsigned and (info.bits == 8 or info.bits == 16 or info.bits == 32 or info.bits == 64)) {
                    if (getConstU64(zcu, bin.rhs)) |v| {
                        if (v == 1) {
                            return bin.lhs;
                        } else if (v >= 2 and (v & (v - 1)) == 0) {
                            const shift_amt: u64 = @ctz(v);
                            if (shift_amt < info.bits) {
                                if (getConstU64(zcu, bin.lhs)) |a| {
                                    return try opt.pt.intRef(lhs_ty, a >> @intCast(shift_amt));
                                }
                                const shift_ty = try opt.pt.intType(.unsigned, std.math.log2_int(u16, info.bits));
                                const shift_ref = try opt.pt.intRef(shift_ty, shift_amt);
                                opt.air.instructions.items(.tag)[@backingInt(inst)] = switch (tag) {
                                    .div_exact, .div_exact_optimized => .shr_exact,
                                    else => .shr,
                                };
                                opt.air.instructions.items(.data)[@backingInt(inst)] = .{
                                    .bin_op = .{ .lhs = bin.lhs, .rhs = shift_ref },
                                };
                                return null;
                            }
                        }
                    }
                }
            }
        },
        .not => {
            const ty_op = data.ty_op;
            if (ty_op.ty.toIntern() == .bool_type) {
                if (ty_op.operand == .bool_true) return .bool_false;
                if (ty_op.operand == .bool_false) return .bool_true;
                if (ty_op.operand.toIndexAllowNone()) |op_idx| {
                    const op_tag = opt.air.instructions.items(.tag)[@backingInt(op_idx)];
                    if (op_tag == .not) {
                        const inner = opt.air.instructions.items(.data)[@backingInt(op_idx)].ty_op;
                        if (inner.ty.toIntern() == .bool_type) {
                            return opt.resolve(inner.operand);
                        }
                    } else {
                        const inv_tag: ?Air.Inst.Tag = switch (op_tag) {
                            .cmp_eq => .cmp_neq,
                            .cmp_neq => .cmp_eq,
                            .cmp_lt => .cmp_gte,
                            .cmp_lte => .cmp_gt,
                            .cmp_gt => .cmp_lte,
                            .cmp_gte => .cmp_lt,
                            else => null,
                        };
                        if (inv_tag) |new_tag| {
                            const cmp_bin = opt.air.instructions.items(.data)[@backingInt(op_idx)].bin_op;
                            const cmp_lhs = opt.resolve(cmp_bin.lhs);
                            const cmp_rhs = opt.resolve(cmp_bin.rhs);
                            const cmp_ty = opt.air.typeOf(cmp_lhs, ip);
                            switch (cmp_ty.zigTypeTag(zcu)) {
                                .int, .bool, .@"enum", .error_set, .pointer => {
                                    opt.air.instructions.items(.tag)[@backingInt(inst)] = new_tag;
                                    opt.air.instructions.items(.data)[@backingInt(inst)] = .{
                                        .bin_op = .{ .lhs = cmp_lhs, .rhs = cmp_rhs },
                                    };
                                    return null;
                                },
                                else => {},
                            }
                        }
                    }
                }
            }
        },
        .cmp_eq,
        .cmp_eq_optimized,
        .cmp_neq,
        .cmp_neq_optimized,
        .cmp_lt,
        .cmp_lt_optimized,
        .cmp_lte,
        .cmp_lte_optimized,
        .cmp_gt,
        .cmp_gt_optimized,
        .cmp_gte,
        .cmp_gte_optimized,
        => {
            const bin = data.bin_op;
            const op_ty = opt.air.typeOf(bin.lhs, ip);
            const zig_tag = op_ty.zigTypeTag(zcu);
            const cmp_op: std.math.CompareOperator = switch (tag) {
                .cmp_eq, .cmp_eq_optimized => .eq,
                .cmp_neq, .cmp_neq_optimized => .neq,
                .cmp_lt, .cmp_lt_optimized => .lt,
                .cmp_lte, .cmp_lte_optimized => .lte,
                .cmp_gt, .cmp_gt_optimized => .gt,
                .cmp_gte, .cmp_gte_optimized => .gte,
                else => unreachable,
            };
            if (bin.lhs == bin.rhs) {
                if (zig_tag == .int or zig_tag == .bool or zig_tag == .@"enum" or zig_tag == .error_set) {
                    const res = switch (cmp_op) {
                        .eq, .lte, .gte => true,
                        .neq, .lt, .gt => false,
                    };
                    return if (res) .bool_true else .bool_false;
                }
            }
            if (bin.lhs.toInterned()) |lhs_ip| {
                if (bin.rhs.toInterned()) |rhs_ip| {
                    if (zig_tag == .bool) {
                        if ((lhs_ip == .bool_true or lhs_ip == .bool_false) and
                            (rhs_ip == .bool_true or rhs_ip == .bool_false))
                        {
                            const res = switch (cmp_op) {
                                .eq => lhs_ip == rhs_ip,
                                .neq => lhs_ip != rhs_ip,
                                else => return null,
                            };
                            return if (res) .bool_true else .bool_false;
                        }
                    } else if (zig_tag == .error_set) {
                        const lhs_key = ip.indexToKey(lhs_ip);
                        const rhs_key = ip.indexToKey(rhs_ip);
                        if (lhs_key == .err and rhs_key == .err) {
                            // Compare error names rather than InternPool indices: two error values
                            // with different error-set types (e.g. `error{A,B}` vs `error{A}`) have
                            // distinct InternPool indices even when they denote the same error.
                            const same_err = lhs_key.err.name == rhs_key.err.name;
                            const res = switch (cmp_op) {
                                .eq => same_err,
                                .neq => !same_err,
                                else => return null,
                            };
                            return if (res) .bool_true else .bool_false;
                        }
                    } else if (zig_tag == .int or zig_tag == .@"enum") {
                        if (isConcreteComparableIntOrEnum(ip, lhs_ip) and isConcreteComparableIntOrEnum(ip, rhs_ip)) {
                            const ord = Value.fromInterned(lhs_ip).order(Value.fromInterned(rhs_ip), zcu);
                            return if (ord.compare(cmp_op)) .bool_true else .bool_false;
                        }
                    }
                }
            }
            // Fold same-width same-signedness `int_cast` (e.g. `Sema.cmpNumeric` coercing
            // `usize` -> `u64` or `isize` -> `i64`) out of integer comparisons so x86_64
            // doesn't emit a bogus `mov %r12, %rax; cmp $N, %rax` in every `usize` loop header.
            if (zig_tag == .int) {
                const dst_info = op_ty.intInfo(zcu);
                if (dst_info.bits <= 64) {
                    const lhs_cast: ?struct { ref: Air.Inst.Ref, ty: Type } = blk: {
                        const lidx = bin.lhs.toIndexAllowNone() orelse break :blk null;
                        const ltag = opt.air.instructions.items(.tag)[@backingInt(lidx)];
                        if (ltag != .int_cast and ltag != .int_cast_safe and ltag != .bit_cast) break :blk null;
                        const inner = opt.resolve(opt.air.instructions.items(.data)[@backingInt(lidx)].ty_op.operand);
                        const inner_ty = opt.air.typeOf(inner, ip);
                        if (inner_ty.zigTypeTag(zcu) != .int or inner_ty.toIntern() == op_ty.toIntern()) break :blk null;
                        const inner_info = inner_ty.intInfo(zcu);
                        if (inner_info.bits == dst_info.bits and inner_info.signedness == dst_info.signedness) {
                            break :blk .{ .ref = inner, .ty = inner_ty };
                        }
                        break :blk null;
                    };
                    const rhs_cast: ?struct { ref: Air.Inst.Ref, ty: Type } = blk: {
                        const ridx = bin.rhs.toIndexAllowNone() orelse break :blk null;
                        const rtag = opt.air.instructions.items(.tag)[@backingInt(ridx)];
                        if (rtag != .int_cast and rtag != .int_cast_safe and rtag != .bit_cast) break :blk null;
                        const inner = opt.resolve(opt.air.instructions.items(.data)[@backingInt(ridx)].ty_op.operand);
                        const inner_ty = opt.air.typeOf(inner, ip);
                        if (inner_ty.zigTypeTag(zcu) != .int or inner_ty.toIntern() == op_ty.toIntern()) break :blk null;
                        const inner_info = inner_ty.intInfo(zcu);
                        if (inner_info.bits == dst_info.bits and inner_info.signedness == dst_info.signedness) {
                            break :blk .{ .ref = inner, .ty = inner_ty };
                        }
                        break :blk null;
                    };
                    if (lhs_cast != null and rhs_cast != null and lhs_cast.?.ty.toIntern() == rhs_cast.?.ty.toIntern()) {
                        opt.air.instructions.items(.data)[@backingInt(inst)] = .{
                            .bin_op = .{ .lhs = lhs_cast.?.ref, .rhs = rhs_cast.?.ref },
                        };
                        return null;
                    } else if (lhs_cast) |lc| {
                        if (bin.rhs.toInterned()) |rhs_ip| {
                            if (isConcreteComparableIntOrEnum(ip, rhs_ip)) {
                                const new_rhs: Air.Inst.Ref = if (dst_info.signedness == .unsigned)
                                    try opt.pt.intRef(lc.ty, Value.fromInterned(rhs_ip).toUnsignedInt(zcu))
                                else
                                    .fromValue(try opt.pt.intValue(lc.ty, Value.fromInterned(rhs_ip).toSignedInt(zcu)));
                                opt.air.instructions.items(.data)[@backingInt(inst)] = .{
                                    .bin_op = .{ .lhs = lc.ref, .rhs = new_rhs },
                                };
                                return null;
                            }
                        }
                    } else if (rhs_cast) |rc| {
                        if (bin.lhs.toInterned()) |lhs_ip| {
                            if (isConcreteComparableIntOrEnum(ip, lhs_ip)) {
                                const new_lhs: Air.Inst.Ref = if (dst_info.signedness == .unsigned)
                                    try opt.pt.intRef(rc.ty, Value.fromInterned(lhs_ip).toUnsignedInt(zcu))
                                else
                                    .fromValue(try opt.pt.intValue(rc.ty, Value.fromInterned(lhs_ip).toSignedInt(zcu)));
                                opt.air.instructions.items(.data)[@backingInt(inst)] = .{
                                    .bin_op = .{ .lhs = new_lhs, .rhs = rc.ref },
                                };
                                return null;
                            }
                        }
                    }
                }
            }
            // Fold unsigned high-bit / shift-zero tests (e.g. packed-struct `u1` MSB field):
            //   `shr(x: uN, k) == 0`                 -> `x < (1 << k)`
            //   `shr(x: uN, k) != 0`                 -> `x >= (1 << k)`
            //   `shr(x: uN, N-1) == 1`               -> `x >= (1 << (N-1))`
            //   `shr(x: uN, N-1) != 1`               -> `x < (1 << (N-1))`
            // Also handles lossless `trunc(uM, shr(x: uN, k))` where `k + M >= N`.
            if (zig_tag == .int and (cmp_op == .eq or cmp_op == .neq)) {
                const rhs_c = getConstU64(zcu, bin.rhs);
                const lhs_c = if (rhs_c == null) getConstU64(zcu, bin.lhs) else null;
                const const_val = rhs_c orelse lhs_c;
                const other_ref = if (rhs_c != null) bin.lhs else bin.rhs;
                if (const_val) |c| {
                    if (c <= 1) {
                        if (other_ref.toIndexAllowNone()) |op_idx| {
                            var shr_idx_opt: ?Air.Inst.Index = op_idx;
                            var trunc_bits: ?u16 = null;
                            if (opt.air.instructions.items(.tag)[@backingInt(op_idx)] == .trunc) {
                                const t_op = opt.air.instructions.items(.data)[@backingInt(op_idx)].ty_op;
                                if (t_op.ty.zigTypeTag(zcu) == .int and t_op.ty.intInfo(zcu).signedness == .unsigned) {
                                    trunc_bits = t_op.ty.intInfo(zcu).bits;
                                    shr_idx_opt = opt.resolve(t_op.operand).toIndexAllowNone();
                                } else {
                                    shr_idx_opt = null;
                                }
                            }
                            if (shr_idx_opt) |shr_idx| {
                                const shr_tag = opt.air.instructions.items(.tag)[@backingInt(shr_idx)];
                                if (shr_tag == .shr or shr_tag == .shr_exact) {
                                    const shr_bin = opt.air.instructions.items(.data)[@backingInt(shr_idx)].bin_op;
                                    const src_ref = opt.resolve(shr_bin.lhs);
                                    const src_ty = opt.air.typeOf(src_ref, ip);
                                    if (src_ty.zigTypeTag(zcu) == .int) {
                                        const src_info = src_ty.intInfo(zcu);
                                        if (src_info.signedness == .unsigned and
                                            (src_info.bits == 8 or src_info.bits == 16 or src_info.bits == 32 or src_info.bits == 64))
                                        {
                                            if (getConstU64(zcu, shr_bin.rhs)) |k| {
                                                const lossless = if (trunc_bits) |tb| (k + tb >= src_info.bits) else true;
                                                if (lossless and k >= 1 and k < src_info.bits) {
                                                    const new_tag: ?Air.Inst.Tag = if (c == 0)
                                                        (if (cmp_op == .eq) .cmp_lt else .cmp_gte)
                                                    else if (c == 1 and k == src_info.bits - 1)
                                                        (if (cmp_op == .eq) .cmp_gte else .cmp_lt)
                                                    else
                                                        null;
                                                    if (new_tag) |nt| {
                                                        const threshold: u64 = @as(u64, 1) << @intCast(k);
                                                        const thresh_ref = try opt.pt.intRef(src_ty, threshold);
                                                        opt.air.instructions.items(.tag)[@backingInt(inst)] = nt;
                                                        opt.air.instructions.items(.data)[@backingInt(inst)] = .{
                                                            .bin_op = .{ .lhs = src_ref, .rhs = thresh_ref },
                                                        };
                                                        return null;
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
            }
        },
        .is_null, .is_non_null => {
            const operand = data.un_op;
            const want_null = (tag == .is_null);
            if (operand.toInterned()) |op_ip| {
                if (op_ip != .undef and op_ip != .unreachable_value and !ip.isUndef(op_ip)) {
                    const is_null_val: ?bool = if (op_ip == .null_value)
                        true
                    else switch (ip.indexToKey(op_ip)) {
                        .opt => |o| if (o.val == .none)
                            true
                        else if (isWeakExternPtr(ip, o.val))
                            null
                        else
                            false,
                        else => null,
                    };
                    if (is_null_val) |n| {
                        const res = if (want_null) n else !n;
                        return if (res) .bool_true else .bool_false;
                    }
                }
            } else if (operand.toIndexAllowNone()) |op_idx| {
                if (opt.air.instructions.items(.tag)[@backingInt(op_idx)] == .wrap_optional) {
                    return if (want_null) .bool_false else .bool_true;
                }
            }
        },
        .is_err, .is_non_err => {
            const operand = data.un_op;
            const want_err = (tag == .is_err);
            if (operand.toInterned()) |op_ip| {
                if (op_ip != .undef and op_ip != .unreachable_value and !ip.isUndef(op_ip)) {
                    switch (ip.indexToKey(op_ip)) {
                        .error_union => |eu| {
                            const is_err_val = (eu.val == .err_name);
                            const res = if (want_err) is_err_val else !is_err_val;
                            return if (res) .bool_true else .bool_false;
                        },
                        else => {},
                    }
                }
            } else if (operand.toIndexAllowNone()) |op_idx| {
                switch (opt.air.instructions.items(.tag)[@backingInt(op_idx)]) {
                    .wrap_errunion_payload => return if (want_err) .bool_false else .bool_true,
                    .wrap_errunion_err => return if (want_err) .bool_true else .bool_false,
                    else => {},
                }
            }
        },
        .unwrap_errunion_payload => {
            const ty_op = data.ty_op;
            if (ty_op.operand.toInterned()) |op_ip| {
                if (op_ip != .undef and op_ip != .unreachable_value and !ip.isUndef(op_ip)) {
                    switch (ip.indexToKey(op_ip)) {
                        .error_union => |eu| switch (eu.val) {
                            .payload => |payload_ip| {
                                const res = Air.internedToRef(payload_ip);
                                if (opt.air.typeOf(res, ip).toIntern() == ty_op.ty.toIntern()) return res;
                            },
                            .err_name => {},
                        },
                        else => {},
                    }
                }
            } else if (ty_op.operand.toIndexAllowNone()) |op_idx| {
                if (opt.air.instructions.items(.tag)[@backingInt(op_idx)] == .wrap_errunion_payload) {
                    const res = opt.air.instructions.items(.data)[@backingInt(op_idx)].ty_op.operand;
                    if (opt.air.typeOf(res, ip).toIntern() == ty_op.ty.toIntern()) return res;
                }
            }
        },
        .unwrap_errunion_err => {
            const ty_op = data.ty_op;
            if (ty_op.operand.toInterned()) |op_ip| {
                if (op_ip != .undef and op_ip != .unreachable_value and !ip.isUndef(op_ip)) {
                    switch (ip.indexToKey(op_ip)) {
                        .error_union => |eu| switch (eu.val) {
                            .err_name => |err_name| {
                                // Only fold when the destination type is a concrete/resolved error set
                                // matching the operand's error set (never `.adhoc_inferred_error_set_type`),
                                // guaranteeing `err_name` is a valid member of `ty_op.ty`.
                                if (ty_op.ty.toIntern() != .adhoc_inferred_error_set_type and
                                    ty_op.ty.zigTypeTag(zcu) == .error_set and
                                    ty_op.ty.toIntern() == opt.air.typeOf(ty_op.operand, ip).errorUnionSet(zcu).toIntern())
                                {
                                    const err_ip = try opt.pt.intern(.{ .err = .{
                                        .ty = ty_op.ty.toIntern(),
                                        .name = err_name,
                                    } });
                                    return Air.internedToRef(err_ip);
                                }
                            },
                            .payload => {},
                        },
                        else => {},
                    }
                }
            } else if (ty_op.operand.toIndexAllowNone()) |op_idx| {
                if (opt.air.instructions.items(.tag)[@backingInt(op_idx)] == .wrap_errunion_err) {
                    const res = opt.air.instructions.items(.data)[@backingInt(op_idx)].ty_op.operand;
                    if (opt.air.typeOf(res, ip).toIntern() == ty_op.ty.toIntern()) return res;
                }
            }
        },
        .error_cast => {
            const ty_op = data.ty_op;
            // Same-type error_cast is a no-op for both error sets and error unions.
            if (opt.air.typeOf(ty_op.operand, ip).toIntern() == ty_op.ty.toIntern()) {
                return ty_op.operand;
            }
            // Fold constant error-set casts only when `errorSetHasField` confirms
            // membership, preserving ReleaseSafe panics on invalid `@errorCast`.
            // Guard against `.adhoc_inferred_error_set_type` (emitted inside `inline fn`
            // bodies with `!T` return type), which `Type.errorSetHasField` does not handle.
            if (ty_op.ty.toIntern() != .adhoc_inferred_error_set_type and
                ty_op.ty.zigTypeTag(zcu) == .error_set)
            {
                if (ty_op.operand.toInterned()) |op_ip| {
                    if (op_ip != .undef and op_ip != .unreachable_value and !ip.isUndef(op_ip)) {
                        switch (ip.indexToKey(op_ip)) {
                            .err => |e| if (ty_op.ty.errorSetHasField(e.name, zcu)) {
                                const err_ip = try opt.pt.intern(.{ .err = .{
                                    .ty = ty_op.ty.toIntern(),
                                    .name = e.name,
                                } });
                                return Air.internedToRef(err_ip);
                            },
                            else => {},
                        }
                    }
                }
            }
        },
        .shl, .shl_exact, .shl_sat, .shr, .shr_exact => {
            const bin = data.bin_op;
            const lhs_ty = opt.air.typeOf(bin.lhs, ip);
            if (lhs_ty.zigTypeTag(zcu) == .int) {
                if (isZeroInt(opt, bin.rhs)) return bin.lhs;
                const info = lhs_ty.intInfo(zcu);
                if (info.signedness == .unsigned and info.bits <= 64) {
                    if (getConstU64(zcu, bin.lhs)) |a| {
                        if (getConstU64(zcu, bin.rhs)) |b| {
                            if (b < info.bits) {
                                const shift: u6 = @intCast(b);
                                const mask: u64 = if (info.bits == 64) std.math.maxInt(u64) else (@as(u64, 1) << @intCast(info.bits)) - 1;
                                switch (tag) {
                                    .shl, .shl_exact => return try opt.pt.intRef(lhs_ty, (a << shift) & mask),
                                    .shr, .shr_exact => return try opt.pt.intRef(lhs_ty, a >> shift),
                                    else => {},
                                }
                            }
                        }
                    }
                    // Strip redundant `int_cast(uW, trunc(uM, x))` inside `shl(..., S)` when `S + M >= W`
                    // (e.g. `(@as(u64, @as(u32, @truncate(x))) << 32) -> (x << 32)`).
                    if (tag == .shl) {
                        if (getConstU64(zcu, bin.rhs)) |s| {
                            if (s > 0 and s < info.bits) {
                                if (bin.lhs.toIndexAllowNone()) |lidx| {
                                    if (opt.air.instructions.items(.tag)[@backingInt(lidx)] == .int_cast) {
                                        const ic_op = opt.resolve(opt.air.instructions.items(.data)[@backingInt(lidx)].ty_op.operand);
                                        const ic_src_ty = opt.air.typeOf(ic_op, ip);
                                        if (ic_src_ty.zigTypeTag(zcu) == .int) {
                                            const ic_src_info = ic_src_ty.intInfo(zcu);
                                            if (ic_src_info.signedness == .unsigned and ic_src_info.bits < info.bits and
                                                s + ic_src_info.bits >= info.bits)
                                            {
                                                if (ic_op.toIndexAllowNone()) |tidx| {
                                                    if (opt.air.instructions.items(.tag)[@backingInt(tidx)] == .trunc) {
                                                        const orig_x = opt.resolve(opt.air.instructions.items(.data)[@backingInt(tidx)].ty_op.operand);
                                                        if (opt.air.typeOf(orig_x, ip).toIntern() == lhs_ty.toIntern()) {
                                                            opt.air.instructions.items(.data)[@backingInt(inst)] = .{
                                                                .bin_op = .{ .lhs = orig_x, .rhs = bin.rhs },
                                                            };
                                                            return null;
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
                } else if (info.signedness == .unsigned and info.bits == 128) {
                    if (getConstU128(zcu, bin.lhs)) |a| {
                        if (getConstU64(zcu, bin.rhs)) |b| {
                            if (b < 128) {
                                const shift: u7 = @intCast(b);
                                switch (tag) {
                                    .shl, .shl_exact => return try opt.pt.intRef(lhs_ty, a << shift),
                                    .shr, .shr_exact => return try opt.pt.intRef(lhs_ty, a >> shift),
                                    else => {},
                                }
                            }
                        }
                    }
                }
            }
        },
        .bit_cast => {
            const ty_op = data.ty_op;
            const src_ty = opt.air.typeOf(ty_op.operand, ip);
            if (src_ty.toIntern() == ty_op.ty.toIntern()) {
                return ty_op.operand;
            }
            // Collapse round-trip `bit_cast(T, bit_cast(U, x)) -> x` (LLVM `InstCombineCasts:visitBitCast`).
            // e.g. `std.mem.readInt(u32, ...)` after sub-word forwarding:
            //   `bit_cast(u32, bit_cast([4]u8, trunc(u32, k))) -> trunc(u32, k)`.
            if (ty_op.operand.toIndexAllowNone()) |inner_idx| {
                if (opt.air.instructions.items(.tag)[@backingInt(inner_idx)] == .bit_cast) {
                    const inner_op = opt.resolve(opt.air.instructions.items(.data)[@backingInt(inner_idx)].ty_op.operand);
                    if (opt.air.typeOf(inner_op, ip).toIntern() == ty_op.ty.toIntern()) {
                        return inner_op;
                    }
                }
            }
            // Sema lowers 1-element `@splat` to `bit_cast(@Vector(1, T), scalar)` and always
            // folds constant operands during analysis, so x86_64 codegen does not expect a
            // constant scalar immediate on `bit_cast(@Vector(1, T), imm)`. Fold both directions
            // between `T` and `@Vector(1, T)` when inlining exposes a constant operand.
            if (ty_op.operand.toInterned()) |op_ip| {
                const op_val = Value.fromInterned(op_ip);
                if (ty_op.ty.zigTypeTag(zcu) == .vector and
                    ty_op.ty.vectorLen(zcu) == 1 and
                    ty_op.ty.childType(zcu).toIntern() == src_ty.toIntern())
                {
                    return Air.Inst.Ref.fromValue(try opt.pt.aggregateSplatValue(ty_op.ty, op_val));
                }
                if (src_ty.zigTypeTag(zcu) == .vector and
                    src_ty.vectorLen(zcu) == 1 and
                    src_ty.childType(zcu).toIntern() == ty_op.ty.toIntern())
                {
                    if (op_val.isUndef(zcu)) return try opt.pt.undefRef(ty_op.ty);
                    return Air.Inst.Ref.fromValue(try op_val.elemValue(opt.pt, 0));
                }
            }
            if (ty_op.ty.zigTypeTag(zcu) == .int and src_ty.zigTypeTag(zcu) == .int) {
                const dst_info = ty_op.ty.intInfo(zcu);
                const src_info = src_ty.intInfo(zcu);
                if (dst_info.bits == src_info.bits and
                    dst_info.signedness == .unsigned and
                    src_info.signedness == .unsigned and
                    dst_info.bits <= 64)
                {
                    if (getConstU64(zcu, ty_op.operand)) |val| {
                        return try opt.pt.intRef(ty_op.ty, val);
                    }
                }
            }
        },
        .int_cast => {
            const ty_op = data.ty_op;
            const src_ty = opt.air.typeOf(ty_op.operand, ip);
            if (ty_op.ty.toIntern() == src_ty.toIntern()) {
                return ty_op.operand;
            }
            if (ty_op.ty.zigTypeTag(zcu) == .int and src_ty.zigTypeTag(zcu) == .int) {
                const dst_info = ty_op.ty.intInfo(zcu);
                const src_info = src_ty.intInfo(zcu);
                if (dst_info.signedness == .unsigned and src_info.signedness == .unsigned and
                    src_info.bits <= 64 and dst_info.bits >= src_info.bits)
                {
                    if (getConstU64(zcu, ty_op.operand)) |val| {
                        return try opt.pt.intRef(ty_op.ty, val);
                    }
                    // Strip redundant `int_cast(uW, trunc(uM, shr(x, K)))` -> `shr(x, K)`
                    // whenever `x` is unsigned `uW` and `K + M >= W` (top K bits of `shr(x, K)` are already 0).
                    if (dst_info.bits <= 64 and src_info.bits < dst_info.bits) {
                        if (ty_op.operand.toIndexAllowNone()) |tidx| {
                            if (opt.air.instructions.items(.tag)[@backingInt(tidx)] == .trunc) {
                                const shr_ref = opt.resolve(opt.air.instructions.items(.data)[@backingInt(tidx)].ty_op.operand);
                                if (opt.air.typeOf(shr_ref, ip).toIntern() == ty_op.ty.toIntern()) {
                                    if (shr_ref.toIndexAllowNone()) |sidx| {
                                        const stag = opt.air.instructions.items(.tag)[@backingInt(sidx)];
                                        if (stag == .shr or stag == .shr_exact) {
                                            const sbin = opt.air.instructions.items(.data)[@backingInt(sidx)].bin_op;
                                            if (getConstU64(zcu, opt.resolve(sbin.rhs))) |k| {
                                                if (k < dst_info.bits and k + src_info.bits >= dst_info.bits) {
                                                    return shr_ref;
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
        },
        .trunc => {
            const ty_op = data.ty_op;
            const src_ty = opt.air.typeOf(ty_op.operand, ip);
            if (ty_op.ty.zigTypeTag(zcu) == .int and src_ty.zigTypeTag(zcu) == .int) {
                const dst_info = ty_op.ty.intInfo(zcu);
                const src_info = src_ty.intInfo(zcu);
                if (dst_info.signedness == .unsigned and src_info.signedness == .unsigned and
                    dst_info.bits <= 64 and src_info.bits <= 128)
                {
                    if (getConstU128(zcu, ty_op.operand)) |val| {
                        const mask: u64 = if (dst_info.bits == 64) std.math.maxInt(u64) else (@as(u64, 1) << @intCast(dst_info.bits)) - 1;
                        return try opt.pt.intRef(ty_op.ty, @as(u64, @truncate(val)) & mask);
                    }
                }
            }
        },
        .slice_ptr => {
            const ty_op = data.ty_op;
            if (tryGetSlicePtr(opt, ty_op.operand, ty_op.ty)) |ptr_ref| {
                return ptr_ref;
            }
        },
        .slice_len => {
            const ty_op = data.ty_op;
            if (try tryGetSliceLen(opt, ty_op.operand)) |len_ref| {
                return len_ref;
            }
        },
        .agg_field_val => {
            const ty_pl = data.ty_pl;
            const extra = opt.air.extraData(Air.StructField, ty_pl.payload).data;
            const field_idx = extra.field_index;
            const op = extra.struct_operand;
            const op_ty = opt.air.typeOf(op, ip);
            if (op_ty.zigTypeTag(zcu) == .@"struct" and
                field_idx < op_ty.structFieldCount(zcu) and
                op_ty.structFieldIsComptime(field_idx, zcu))
            {
                // Comptime fields have zero runtime storage and `structFieldOffset == 0`
                // even when their type has runtime bits; fold directly to their comptime value.
                if (try op_ty.structFieldValueComptime(opt.pt, field_idx)) |cval| {
                    if (cval.typeOf(zcu).toIntern() == ty_pl.ty.toIntern()) {
                        return Air.internedToRef(cval.toIntern());
                    }
                }
            }
            if (op.toIndexAllowNone()) |op_idx| {
                if (opt.air.instructions.items(.tag)[@backingInt(op_idx)] == .aggregate_init) {
                    const init_ty_pl = opt.air.instructions.items(.data)[@backingInt(op_idx)].ty_pl;
                    const len: usize = @intCast(init_ty_pl.ty.arrayLenIp(ip));
                    if (field_idx < len) {
                        const elems: []const Air.Inst.Ref = @ptrCast(opt.air.extra.items[init_ty_pl.payload..][0..len]);
                        const elem_ref = opt.resolve(elems[field_idx]);
                        if (elem_ref != .none and opt.air.typeOf(elem_ref, ip).toIntern() == ty_pl.ty.toIntern()) {
                            return elem_ref;
                        }
                    }
                }
            } else if (op.toInterned()) |val_ip| {
                if (val_ip != .undef and val_ip != .unreachable_value and !ip.isUndef(val_ip)) {
                    const key = ip.indexToKey(val_ip);
                    if (key == .aggregate) {
                        switch (key.aggregate.storage) {
                            .elems => |elems| {
                                if (field_idx < elems.len) {
                                    const elem_ref = Air.internedToRef(elems[field_idx]);
                                    if (opt.air.typeOf(elem_ref, ip).toIntern() == ty_pl.ty.toIntern()) {
                                        return elem_ref;
                                    }
                                }
                            },
                            .repeated_elem => |elem_ip| {
                                const elem_ref = Air.internedToRef(elem_ip);
                                if (opt.air.typeOf(elem_ref, ip).toIntern() == ty_pl.ty.toIntern()) {
                                    return elem_ref;
                                }
                            },
                            .bytes => {},
                        }
                    }
                }
            }
        },
        .array_elem_val => {
            const bin = data.bin_op;
            if (getConstU64(zcu, bin.rhs)) |elem_idx| {
                const res_ty = opt.air.typeOfIndex(inst, ip);
                if (try tryFoldConstArrayElem(opt, bin.lhs, elem_idx, res_ty)) |folded| {
                    return folded;
                }
            }
        },
        .ptr_elem_val => {
            const bin = data.bin_op;
            if (getConstU64(zcu, bin.rhs)) |elem_idx| {
                if (resolveConstPtrAggregate(zcu, opt.air, bin.lhs)) |agg_ip| {
                    const res_ty = opt.air.typeOfIndex(inst, ip);
                    if (try tryFoldInternedAggregateElem(opt, agg_ip, elem_idx, res_ty)) |folded| {
                        return folded;
                    }
                }
            }
        },
        .load => {
            const ty_op = data.ty_op;
            if (ty_op.operand.toIndexAllowNone()) |op_idx| {
                if (opt.air.instructions.items(.tag)[@backingInt(op_idx)] == .ptr_elem_ptr) {
                    const extra = opt.air.extraData(Air.Bin, opt.air.instructions.items(.data)[@backingInt(op_idx)].ty_pl.payload).data;
                    const lhs = opt.resolve(extra.lhs);
                    const rhs = opt.resolve(extra.rhs);
                    if (getConstU64(zcu, rhs)) |elem_idx| {
                        if (resolveConstPtrAggregate(zcu, opt.air, lhs)) |agg_ip| {
                            if (try tryFoldInternedAggregateElem(opt, agg_ip, elem_idx, ty_op.ty)) |folded| {
                                return folded;
                            }
                        }
                    }
                }
            }
        },
        .ptr_add, .ptr_sub => {
            const ty_pl = data.ty_pl;
            const extra = opt.air.extraData(Air.Bin, ty_pl.payload).data;
            if (isZeroInt(opt, extra.rhs) and
                opt.air.typeOf(extra.lhs, ip).toIntern() == ty_pl.ty.toIntern())
            {
                return extra.lhs;
            }
        },
        else => {},
    }
    return null;
}

pub fn tryFoldInternedAggregateElem(
    opt: *const DataflowCtx,
    val_ip: InternPool.Index,
    elem_idx: u64,
    res_ty: Type,
) Allocator.Error!?Air.Inst.Ref {
    const zcu = opt.pt.zcu;
    const ip = &zcu.intern_pool;
    if (val_ip == .undef or val_ip == .unreachable_value or ip.isUndef(val_ip)) return null;
    const key = ip.indexToKey(val_ip);
    if (key != .aggregate) return null;
    const agg_ty = Type.fromInterned(key.aggregate.ty);
    switch (key.aggregate.storage) {
        .elems => |elems| {
            if (elem_idx < elems.len) {
                const elem_ref = Air.internedToRef(elems[@intCast(elem_idx)]);
                if (opt.air.typeOf(elem_ref, ip).toIntern() == res_ty.toIntern()) {
                    return elem_ref;
                }
            }
        },
        .repeated_elem => |elem_ip| {
            const max_len: u64 = switch (agg_ty.zigTypeTag(zcu)) {
                .array => agg_ty.arrayLen(zcu),
                .vector => agg_ty.vectorLen(zcu),
                else => return null,
            };
            if (elem_idx < max_len) {
                const elem_ref = Air.internedToRef(elem_ip);
                if (opt.air.typeOf(elem_ref, ip).toIntern() == res_ty.toIntern()) {
                    return elem_ref;
                }
            }
        },
        .bytes => |bytes| {
            const max_len: u64 = switch (agg_ty.zigTypeTag(zcu)) {
                .array => agg_ty.arrayLenIncludingSentinel(zcu),
                .vector => agg_ty.vectorLen(zcu),
                else => return null,
            };
            if (elem_idx < max_len and
                res_ty.zigTypeTag(zcu) == .int and
                res_ty.intInfo(zcu).signedness == .unsigned and
                res_ty.intInfo(zcu).bits == 8)
            {
                return try opt.pt.intRef(res_ty, bytes.at(@intCast(elem_idx), ip));
            }
        },
    }
    return null;
}

pub fn tryFoldConstArrayElem(
    opt: *const DataflowCtx,
    arr_ref: Air.Inst.Ref,
    elem_idx: u64,
    res_ty: Type,
) Allocator.Error!?Air.Inst.Ref {
    const ip = &opt.pt.zcu.intern_pool;
    if (arr_ref.toIndexAllowNone()) |op_idx| {
        if (opt.air.instructions.items(.tag)[@backingInt(op_idx)] == .aggregate_init) {
            const init_ty_pl = opt.air.instructions.items(.data)[@backingInt(op_idx)].ty_pl;
            const len: u64 = init_ty_pl.ty.arrayLenIp(ip);
            if (elem_idx < len) {
                const elems: []const Air.Inst.Ref = @ptrCast(opt.air.extra.items[init_ty_pl.payload..][0..@intCast(len)]);
                const elem_ref = opt.resolve(elems[@intCast(elem_idx)]);
                if (elem_ref != .none and opt.air.typeOf(elem_ref, ip).toIntern() == res_ty.toIntern()) {
                    return elem_ref;
                }
            }
        }
    } else if (arr_ref.toInterned()) |val_ip| {
        return tryFoldInternedAggregateElem(opt, val_ip, elem_idx, res_ty);
    }
    return null;
}

pub fn resolveConstPtrAggregate(zcu: *const Zcu, air: *const Air, ptr_ref: Air.Inst.Ref) ?InternPool.Index {
    const ip = &zcu.intern_pool;
    var cur = ptr_ref;
    var depth: u32 = 0;
    while (depth < 8) : (depth += 1) {
        if (cur.toIndexAllowNone()) |idx| {
            const tag = air.instructions.items(.tag)[@backingInt(idx)];
            if (tag == .ptr_cast) {
                const ty_op = air.instructions.items(.data)[@backingInt(idx)].ty_op;
                // Only strip plain (non-packed, non-vector-indexed) const pointer casts;
                // packed/vector-indexed casts encode a bit offset or SIMD lane index in the type.
                if (isPlainPtr(zcu, ty_op.ty) and
                    isPlainPtr(zcu, air.typeOf(ty_op.operand, ip)) and
                    ty_op.ty.isConstPtr(zcu) and
                    !ty_op.ty.isVolatilePtr(zcu))
                {
                    cur = ty_op.operand;
                    continue;
                }
            }
            return null;
        }
        const ptr_ip = cur.toInterned() orelse return null;
        const ptr_ty = air.typeOf(cur, ip);
        if (!isPlainPtr(zcu, ptr_ty) or !ptr_ty.isConstPtr(zcu) or ptr_ty.isVolatilePtr(zcu)) {
            return null;
        }
        return resolveConstPtrIp(ip, ptr_ip, 0);
    }
    return null;
}

pub fn resolveConstPtrIp(ip: *const InternPool, ptr_ip: InternPool.Index, depth: u32) ?InternPool.Index {
    if (depth >= 8) return null;
    if (ptr_ip == .undef or ptr_ip == .unreachable_value or ip.isUndef(ptr_ip)) return null;
    switch (ip.indexToKey(ptr_ip)) {
        .ptr => |p| {
            if (p.byte_offset != 0) return null;
            switch (p.base_addr) {
                .uav => |uav| return uav.val,
                .field => |f| {
                    const parent_val = resolveConstPtrIp(ip, f.base, depth + 1) orelse return null;
                    const parent_key = ip.indexToKey(parent_val);
                    if (parent_key == .aggregate) {
                        switch (parent_key.aggregate.storage) {
                            .elems => |elems| {
                                if (f.index < elems.len) return elems[@intCast(f.index)];
                            },
                            .repeated_elem => |elem_ip| return elem_ip,
                            .bytes => {},
                        }
                    }
                    return null;
                },
                else => return null,
            }
        },
        else => return null,
    }
}

pub fn tryGetSlicePtr(opt: *const DataflowCtx, slice_ref: Air.Inst.Ref, expected_ty: Type) ?Air.Inst.Ref {
    const zcu = opt.pt.zcu;
    const ip = &zcu.intern_pool;
    var cur = slice_ref;
    var steps: u32 = 0;
    while (steps < 4) : (steps += 1) {
        cur = opt.resolve(cur);
        if (cur.toInterned()) |op_ip| {
            if (op_ip != .undef and op_ip != .unreachable_value and !ip.isUndef(op_ip)) {
                if (ip.indexToKey(op_ip) == .slice) {
                    const ptr_ref = Air.internedToRef(ip.indexToKey(op_ip).slice.ptr);
                    if (opt.air.typeOf(ptr_ref, ip).toIntern() == expected_ty.toIntern()) {
                        return ptr_ref;
                    }
                }
            }
            return null;
        }
        const op_idx = cur.toIndexAllowNone() orelse return null;
        const op_tag = opt.air.instructions.items(.tag)[@backingInt(op_idx)];
        if (op_tag == .slice) {
            const extra = opt.air.extraData(Air.Bin, opt.air.instructions.items(.data)[@backingInt(op_idx)].ty_pl.payload).data;
            const ptr_ref = opt.resolve(extra.lhs);
            if (opt.air.typeOf(ptr_ref, ip).toIntern() == expected_ty.toIntern()) {
                return ptr_ref;
            }
            return null;
        } else if (op_tag == .ptr_cast or op_tag == .bit_cast) {
            const cast_op = opt.air.instructions.items(.data)[@backingInt(op_idx)].ty_op;
            const dst_ty = cast_op.ty;
            const src_ty = opt.air.typeOf(cast_op.operand, ip);
            if (dst_ty.zigTypeTag(zcu) == .pointer and dst_ty.ptrSize(zcu) == .slice and
                src_ty.zigTypeTag(zcu) == .pointer and src_ty.ptrSize(zcu) == .slice and
                dst_ty.childType(zcu).toIntern() == src_ty.childType(zcu).toIntern())
            {
                cur = cast_op.operand;
                continue;
            }
            return null;
        } else {
            return null;
        }
    }
    return null;
}

pub fn tryGetSliceLen(opt: *const DataflowCtx, slice_ref: Air.Inst.Ref) Allocator.Error!?Air.Inst.Ref {
    const zcu = opt.pt.zcu;
    const ip = &zcu.intern_pool;
    var cur = slice_ref;
    var steps: u32 = 0;
    while (steps < 4) : (steps += 1) {
        cur = opt.resolve(cur);
        if (cur.toInterned()) |op_ip| {
            if (op_ip != .undef and op_ip != .unreachable_value and !ip.isUndef(op_ip)) {
                if (ip.indexToKey(op_ip) == .slice) {
                    const len_ref = Air.internedToRef(ip.indexToKey(op_ip).slice.len);
                    if (opt.air.typeOf(len_ref, ip).toIntern() == .usize_type) {
                        return len_ref;
                    }
                }
            }
            return null;
        }
        const op_idx = cur.toIndexAllowNone() orelse return null;
        const op_tag = opt.air.instructions.items(.tag)[@backingInt(op_idx)];
        if (op_tag == .slice) {
            const extra = opt.air.extraData(Air.Bin, opt.air.instructions.items(.data)[@backingInt(op_idx)].ty_pl.payload).data;
            const len_ref = opt.resolve(extra.rhs);
            if (opt.air.typeOf(len_ref, ip).toIntern() == .usize_type) {
                return len_ref;
            }
            return null;
        } else if (op_tag == .array_to_slice) {
            const arr_ptr_ref = opt.resolve(opt.air.instructions.items(.data)[@backingInt(op_idx)].ty_op.operand);
            const arr_ptr_ty = opt.air.typeOf(arr_ptr_ref, ip);
            if (arr_ptr_ty.zigTypeTag(zcu) == .pointer and arr_ptr_ty.ptrSize(zcu) == .one) {
                const arr_ty = arr_ptr_ty.childType(zcu);
                if (arr_ty.zigTypeTag(zcu) == .array) {
                    return try opt.pt.intRef(Type.usize, arr_ty.arrayLen(zcu));
                }
            }
            return null;
        } else if (op_tag == .ptr_cast or op_tag == .bit_cast) {
            const cast_op = opt.air.instructions.items(.data)[@backingInt(op_idx)].ty_op;
            const dst_ty = cast_op.ty;
            const src_ty = opt.air.typeOf(cast_op.operand, ip);
            if (dst_ty.zigTypeTag(zcu) == .pointer and dst_ty.ptrSize(zcu) == .slice and
                src_ty.zigTypeTag(zcu) == .pointer and src_ty.ptrSize(zcu) == .slice and
                dst_ty.childType(zcu).toIntern() == src_ty.childType(zcu).toIntern())
            {
                cur = cast_op.operand;
                continue;
            }
            return null;
        } else {
            return null;
        }
    }
    return null;
}

/// Matches the LLVM `InstCombine` bit-repack identity:
///   `hi_side = shl(shr(x, K), K)` (or `shl(int_cast(trunc(shr(x, K))), K)`)
///   `lo_side = int_cast(uW, trunc(uK, x))` or `bit_and(x, (1 << K) - 1)`
/// returning `x` when `0 < K < W` and `typeOf(x) == ty`.
fn matchBitRepackIdentity(
    opt: *const DataflowCtx,
    zcu: *const Zcu,
    ip: *const InternPool,
    ty: Type,
    bits: u16,
    hi_side: Air.Inst.Ref,
    lo_side: Air.Inst.Ref,
) ?Air.Inst.Ref {
    const hi_idx = hi_side.toIndexAllowNone() orelse return null;
    const hi_tag = opt.air.instructions.items(.tag)[@backingInt(hi_idx)];
    if (hi_tag != .shl and hi_tag != .shl_exact) return null;
    const shl_bin = opt.air.instructions.items(.data)[@backingInt(hi_idx)].bin_op;
    const k = getConstU64(zcu, opt.resolve(shl_bin.rhs)) orelse return null;
    if (k == 0 or k >= bits) return null;

    // Unwrap optional `int_cast(uW, trunc(uM, shr(x, K)))` with `K + M >= W` on `shl_bin.lhs`.
    var shr_ref = opt.resolve(shl_bin.lhs);
    if (shr_ref.toIndexAllowNone()) |ic_idx| {
        if (opt.air.instructions.items(.tag)[@backingInt(ic_idx)] == .int_cast) {
            const ic_op = opt.resolve(opt.air.instructions.items(.data)[@backingInt(ic_idx)].ty_op.operand);
            const ic_src_ty = opt.air.typeOf(ic_op, ip);
            if (ic_src_ty.zigTypeTag(zcu) == .int) {
                const ic_info = ic_src_ty.intInfo(zcu);
                if (ic_info.signedness == .unsigned and k + ic_info.bits >= bits) {
                    if (ic_op.toIndexAllowNone()) |tidx| {
                        if (opt.air.instructions.items(.tag)[@backingInt(tidx)] == .trunc) {
                            shr_ref = opt.resolve(opt.air.instructions.items(.data)[@backingInt(tidx)].ty_op.operand);
                        }
                    }
                }
            }
        }
    }

    const shr_idx = shr_ref.toIndexAllowNone() orelse return null;
    const shr_tag = opt.air.instructions.items(.tag)[@backingInt(shr_idx)];
    if (shr_tag != .shr and shr_tag != .shr_exact) return null;
    const shr_bin = opt.air.instructions.items(.data)[@backingInt(shr_idx)].bin_op;
    const k2 = getConstU64(zcu, opt.resolve(shr_bin.rhs)) orelse return null;
    if (k2 != k) return null;

    const orig_x = opt.resolve(shr_bin.lhs);
    if (opt.air.typeOf(orig_x, ip).toIntern() != ty.toIntern()) return null;

    // Verify `lo_side` extracts the exact bottom `k` bits of `orig_x` (with upper bits zero).
    const lo_idx = lo_side.toIndexAllowNone() orelse return null;
    const lo_tag = opt.air.instructions.items(.tag)[@backingInt(lo_idx)];
    if (lo_tag == .int_cast) {
        const ic_op = opt.resolve(opt.air.instructions.items(.data)[@backingInt(lo_idx)].ty_op.operand);
        const ic_src_ty = opt.air.typeOf(ic_op, ip);
        if (ic_src_ty.zigTypeTag(zcu) != .int) return null;
        const ic_info = ic_src_ty.intInfo(zcu);
        if (ic_info.signedness != .unsigned or ic_info.bits != k) return null;
        const tidx = ic_op.toIndexAllowNone() orelse return null;
        if (opt.air.instructions.items(.tag)[@backingInt(tidx)] != .trunc) return null;
        const trunc_op = opt.resolve(opt.air.instructions.items(.data)[@backingInt(tidx)].ty_op.operand);
        if (trunc_op == orig_x) return orig_x;
    } else if (lo_tag == .bit_and) {
        const and_bin = opt.air.instructions.items(.data)[@backingInt(lo_idx)].bin_op;
        const al = opt.resolve(and_bin.lhs);
        const ar = opt.resolve(and_bin.rhs);
        const expected_mask: u64 = (@as(u64, 1) << @intCast(k)) - 1;
        if (al == orig_x) {
            if (getConstU64(zcu, ar)) |m| if (m == expected_mask) return orig_x;
        } else if (ar == orig_x) {
            if (getConstU64(zcu, al)) |m| if (m == expected_mask) return orig_x;
        }
    }
    return null;
}
