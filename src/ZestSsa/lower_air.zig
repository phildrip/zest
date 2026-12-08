//! Target-independent lowering from Zig AIR (post-legalize) to ZestSSA IR.
//!
//! M2 scope:
//! - Scalar integer (1/8/16/32/64/128-bit), float (f32/f64), pointer, and optional-pointer values
//! - Slices lowered directly to scalar `(ptr, len)` SSA pairs (zero 16B slice STLF copies)
//! - Structured AIR control flow (`block`, `loop`, `br`, `repeat`, `cond_br`, `switch_br`,
//!   `dbg_inline_block`, `ret`, `ret_safe`, `ret_load`, `trap`, `unreach`) -> flat CFG + block params
//! - Local `.alloc` -> typed `StackSlot`, `.load`/`.store`/`.store_safe`, `struct_field_ptr*`,
//!   `ptr_add`/`ptr_sub`/`ptr_elem_ptr`/`ptr_elem_val`/`slice_*`/`ptr_slice_*`/`array_to_slice`
//! - Direct calls with scalar/slice arguments and void/scalar returns
//!
//! Any unsupported AIR tag or type returns `error.Unsupported` cleanly so the caller can
//! fall back per-function to the existing backend with zero side effects.

const std = @import("std");
const assert = std.debug.assert;
const Allocator = std.mem.Allocator;

const Air = @import("../Air.zig");
const InternPool = @import("../InternPool.zig");
const Type = @import("../Type.zig");
const Value = @import("../Value.zig");
const Zcu = @import("../Zcu.zig");

const ir = @import("ir.zig");
const Func = ir.Func;
const InstId = ir.InstId;
const BlockId = ir.BlockId;
const SlotId = ir.SlotId;
const ScalarType = ir.ScalarType;
const TargetConfig = ir.TargetConfig;
const ICmpCond = ir.ICmpCond;
const FCmpCond = ir.FCmpCond;
const MemFlags = ir.MemFlags;

pub const LowerError = error{
    Unsupported,
} || Allocator.Error;

const LoweredVal = union(enum) {
    none,
    void,
    scalar: InstId,
    slice: struct { ptr: InstId, len: InstId },
};

const BlockTarget = struct {
    cont_bb: BlockId,
    result_kind: ResultKind,
    result_val: LoweredVal,
    has_incoming: bool = false,
};

const ResultKind = enum {
    void,
    scalar,
    slice,
};

const LowerCtx = struct {
    gpa: Allocator,
    zcu: *Zcu,
    ip: *const InternPool,
    air: *const Air,
    func: *Func,
    target: TargetConfig,

    /// Lowered value for each `Air.Inst.Index`.
    vals: []LoweredVal,
    /// Active AIR `.block`/`.dbg_inline_block` -> continuation `BlockId` + block-param result.
    blocks: std.AutoHashMapUnmanaged(Air.Inst.Index, BlockTarget) = .empty,
    /// Active AIR `.loop` -> loop header `BlockId`.
    loops: std.AutoHashMapUnmanaged(Air.Inst.Index, BlockId) = .empty,

    cur_bb: BlockId,
    terminated: bool = false,

    fn deinit(self: *LowerCtx) void {
        self.gpa.free(self.vals);
        self.blocks.deinit(self.gpa);
        self.loops.deinit(self.gpa);
    }

    fn ptrIntTy(self: *const LowerCtx) ScalarType {
        return self.target.ptrIntType();
    }

    fn isSupportedScalarPtr(self: *const LowerCtx, ty: Type) bool {
        const zcu = self.zcu;
        if (ty.zigTypeTag(zcu) != .pointer) return false;
        const info = ty.ptrInfo(zcu);
        return info.flags.size != .slice and
            info.packed_offset.host_size == 0 and
            info.flags.vector_index == .none and
            info.flags.address_space == .generic;
    }

    fn isSliceType(self: *const LowerCtx, ty: Type) bool {
        const zcu = self.zcu;
        if (ty.zigTypeTag(zcu) != .pointer) return false;
        const info = ty.ptrInfo(zcu);
        return info.flags.size == .slice and
            info.packed_offset.host_size == 0 and
            info.flags.vector_index == .none and
            info.flags.address_space == .generic;
    }

    fn isSupportedPtrLikeOptional(self: *const LowerCtx, ty: Type) bool {
        const zcu = self.zcu;
        if (!ty.isPtrLikeOptional(zcu)) return false;
        return self.isSupportedScalarPtr(ty.optionalChild(zcu));
    }

    fn mapScalarType(self: *const LowerCtx, ty: Type) ?ScalarType {
        const zcu = self.zcu;
        if (!ty.hasRuntimeBits(zcu)) return .void;
        return switch (ty.zigTypeTag(zcu)) {
            .bool => .i1,
            .int => blk: {
                const info = ty.intInfo(zcu);
                break :blk switch (info.bits) {
                    // Signed 1-bit `i1` is stored sign-extended (0x00 / 0xff) unlike `bool`/`u1`.
                    1 => if (info.signedness == .unsigned) .i1 else null,
                    8 => .i8,
                    16 => .i16,
                    32 => .i32,
                    64 => .i64,
                    128 => .i128,
                    else => null,
                };
            },
            .@"enum" => self.mapScalarType(Type.fromInterned(zcu.intern_pool.loadEnumType(ty.toIntern()).int_tag_type)),
            .float => switch (ty.floatBits(zcu.getTarget())) {
                32 => .f32,
                64 => .f64,
                else => null,
            },
            .pointer => if (self.isSupportedScalarPtr(ty)) .ptr else null,
            .optional => if (self.isSupportedPtrLikeOptional(ty)) .ptr else null,
            else => null,
        };
    }

    fn isSignedIntType(self: *const LowerCtx, ty: Type) bool {
        const zcu = self.zcu;
        return switch (ty.zigTypeTag(zcu)) {
            .int => ty.intInfo(zcu).signedness == .signed,
            .@"enum" => Type.fromInterned(zcu.intern_pool.loadEnumType(ty.toIntern()).int_tag_type).intInfo(zcu).signedness == .signed,
            else => false,
        };
    }

    fn intConstBits(self: *const LowerCtx, val: Value, ty: Type, sty: ScalarType) LowerError!u64 {
        const zcu = self.zcu;
        const bits_width = sty.bitSize(self.target);
        if (bits_width > 64) return error.Unsupported;
        const int_val = if (self.ip.indexToKey(val.toIntern()) == .enum_tag)
            val.backingInt(zcu)
        else
            val;
        const raw: u64 = if (self.isSignedIntType(ty))
            @bitCast(int_val.toSignedInt(zcu))
        else
            int_val.toUnsignedInt(zcu);
        const mask: u64 = if (bits_width == 64)
            std.math.maxInt(u64)
        else
            (@as(u64, 1) << @intCast(bits_width)) - 1;
        return raw & mask;
    }

    fn memFlagsForPtr(self: *const LowerCtx, ptr_ty: Type) LowerError!MemFlags {
        const zcu = self.zcu;
        if (!self.isSupportedScalarPtr(ptr_ty) and !self.isSliceType(ptr_ty)) return error.Unsupported;
        const align_bytes: u64 = ptr_ty.ptrAlignment(zcu).toByteUnits() orelse 1;
        if (align_bytes == 0 or align_bytes > 32768 or !std.math.isPowerOfTwo(align_bytes)) {
            return error.Unsupported;
        }
        var flags = MemFlags.fromAlign(@intCast(align_bytes));
        flags.is_volatile = ptr_ty.isVolatilePtr(zcu);
        return flags;
    }

    fn sliceLenMemFlags(self: *const LowerCtx, base_flags: MemFlags) MemFlags {
        var flags = MemFlags.fromAlign(@intCast(@min(base_flags.alignment(), self.target.ptrBytes())));
        flags.is_volatile = base_flags.is_volatile;
        flags.is_atomic = base_flags.is_atomic;
        return flags;
    }

    fn emitSafetyPoison(self: *LowerCtx, sty: ScalarType) LowerError!InstId {
        return switch (sty) {
            .i8 => self.func.addIconst(self.gpa, self.cur_bb, .i8, 0xaa),
            .i16 => self.func.addIconst(self.gpa, self.cur_bb, .i16, 0xaaaa),
            .i32 => self.func.addIconst(self.gpa, self.cur_bb, .i32, 0xaaaa_aaaa),
            .i64 => self.func.addIconst(self.gpa, self.cur_bb, .i64, 0xaaaa_aaaa_aaaa_aaaa),
            .f32 => self.func.addFconst(self.gpa, self.cur_bb, .f32, 0xaaaa_aaaa),
            .f64 => self.func.addFconst(self.gpa, self.cur_bb, .f64, 0xaaaa_aaaa_aaaa_aaaa),
            .ptr => blk: {
                const bits: u64 = if (self.target.ptr_bits == 32) 0xaaaa_aaaa else 0xaaaa_aaaa_aaaa_aaaa;
                const c = try self.func.addIconst(self.gpa, self.cur_bb, self.ptrIntTy(), bits);
                break :blk self.func.appendInst(self.gpa, self.cur_bb, .int_to_ptr, .ptr, .{ .un = .{ .a = c } });
            },
            else => error.Unsupported,
        };
    }

    fn resolveSafeVal(self: *LowerCtx, is_safe: bool, id: InstId) LowerError!InstId {
        if (!is_safe) return id;
        const inst = self.func.instConst(id);
        if (inst.op == .undef) return self.emitSafetyPoison(inst.ty);
        return id;
    }

    fn lowerRef(self: *LowerCtx, ref: Air.Inst.Ref) LowerError!LoweredVal {
        if (ref.toIndexAllowNone()) |idx| {
            const v = self.vals[@backingInt(idx)];
            if (v == .none) return error.Unsupported;
            return v;
        }
        const ip_idx = ref.toInterned() orelse return error.Unsupported;
        return self.lowerInternedConst(ip_idx);
    }

    fn lowerScalarRef(self: *LowerCtx, ref: Air.Inst.Ref) LowerError!InstId {
        return switch (try self.lowerRef(ref)) {
            .scalar => |id| id,
            else => error.Unsupported,
        };
    }

    fn lowerInternedConst(self: *LowerCtx, val_ip: InternPool.Index) LowerError!LoweredVal {
        const zcu = self.zcu;
        const ip = self.ip;
        const val = Value.fromInterned(val_ip);
        const ty = val.typeOf(zcu);

        if (!ty.hasRuntimeBits(zcu)) return .void;

        if (self.isSliceType(ty)) {
            if (val.isUndef(zcu)) {
                const p = try self.func.appendInst(self.gpa, self.cur_bb, .undef, .ptr, .{ .none = {} });
                const l = try self.func.appendInst(self.gpa, self.cur_bb, .undef, self.ptrIntTy(), .{ .none = {} });
                return .{ .slice = .{ .ptr = p, .len = l } };
            }
            if (ip.indexToKey(val_ip) == .slice) {
                const s = ip.indexToKey(val_ip).slice;
                const pv = try self.lowerInternedConst(s.ptr);
                const lv = try self.lowerInternedConst(s.len);
                if (pv == .scalar and lv == .scalar) {
                    return .{ .slice = .{ .ptr = pv.scalar, .len = lv.scalar } };
                }
            }
            return error.Unsupported;
        }

        const sty = self.mapScalarType(ty) orelse return error.Unsupported;
        if (sty == .void) return .void;

        if (val.isUndef(zcu)) {
            const id = try self.func.appendInst(self.gpa, self.cur_bb, .undef, sty, .{ .none = {} });
            return .{ .scalar = id };
        }

        switch (ty.zigTypeTag(zcu)) {
            .bool => {
                const b: u64 = if (val.toBool()) 1 else 0;
                const id = try self.func.addIconst(self.gpa, self.cur_bb, .i1, b);
                return .{ .scalar = id };
            },
            .int, .@"enum" => {
                const bits = try self.intConstBits(val, ty, sty);
                const id = try self.func.addIconst(self.gpa, self.cur_bb, sty, bits);
                return .{ .scalar = id };
            },
            .float => {
                const fbits: u64 = switch (sty) {
                    .f32 => @as(u32, @bitCast(val.toFloat(f32, zcu))),
                    .f64 => @bitCast(val.toFloat(f64, zcu)),
                    else => return error.Unsupported,
                };
                const id = try self.func.addFconst(self.gpa, self.cur_bb, sty, fbits);
                return .{ .scalar = id };
            },
            .optional => {
                // Pointer-like optional: null is 0, payload is the pointer value.
                if (val.isNull(zcu)) {
                    const zero = try self.func.addIconst(self.gpa, self.cur_bb, self.ptrIntTy(), 0);
                    const p = try self.func.appendInst(self.gpa, self.cur_bb, .int_to_ptr, .ptr, .{ .un = .{ .a = zero } });
                    return .{ .scalar = p };
                }
                if (ip.indexToKey(val_ip) == .opt) {
                    const payload = ip.indexToKey(val_ip).opt.val;
                    return self.lowerInternedConst(payload);
                }
                return error.Unsupported;
            },
            .pointer => {
                return self.lowerConstPtr(val_ip);
            },
            else => return error.Unsupported,
        }
    }

    fn lowerConstPtr(self: *LowerCtx, ptr_ip: InternPool.Index) LowerError!LoweredVal {
        const ip = self.ip;
        const key = ip.indexToKey(ptr_ip);
        if (key != .ptr) return error.Unsupported;
        const p = key.ptr;
        if (!self.isSupportedScalarPtr(.fromInterned(p.ty))) return error.Unsupported;
        if (p.base_addr == .int) {
            if (self.target.ptr_bits == 32 and p.byte_offset > std.math.maxInt(u32)) return error.Unsupported;
            const c = try self.func.addIconst(self.gpa, self.cur_bb, self.ptrIntTy(), p.byte_offset);
            const ptr_id = try self.func.appendInst(self.gpa, self.cur_bb, .int_to_ptr, .ptr, .{ .un = .{ .a = c } });
            return .{ .scalar = ptr_id };
        }
        const base_id: InstId = switch (p.base_addr) {
            .int => unreachable,
            .nav => |nav| blk: {
                if (ip.getNav(nav).resolved) |res| {
                    if (res.@"threadlocal") return error.Unsupported;
                }
                break :blk try self.func.appendInst(self.gpa, self.cur_bb, .sym_addr, .ptr, .{
                    .sym = .{ .kind = .nav, .id = @backingInt(nav) },
                });
            },
            // UAVs carry `orig_ty` needed for alignment/codegen; deferred to M4/M7 symbol table.
            else => return error.Unsupported,
        };
        return .{ .scalar = try self.emitPtrAddConst(base_id, p.byte_offset) };
    }

    fn emitPtrAddConst(self: *LowerCtx, base: InstId, byte_off: u64) LowerError!InstId {
        if (byte_off == 0) return base;
        if (self.target.ptr_bits == 32 and byte_off > std.math.maxInt(u32)) return error.Unsupported;
        const off_c = try self.func.addIconst(self.gpa, self.cur_bb, self.ptrIntTy(), byte_off);
        return self.func.appendInst(self.gpa, self.cur_bb, .ptr_add, .ptr, .{
            .bin = .{ .a = base, .b = off_c },
        });
    }

    fn emitPtrSubConst(self: *LowerCtx, base: InstId, byte_off: u64) LowerError!InstId {
        if (byte_off == 0) return base;
        const neg_off: u64 = 0 -% byte_off;
        if (self.target.ptr_bits == 32) {
            if (byte_off > std.math.maxInt(u32)) return error.Unsupported;
            const off_c = try self.func.addIconst(self.gpa, self.cur_bb, .i32, @as(u32, @truncate(neg_off)));
            return self.func.appendInst(self.gpa, self.cur_bb, .ptr_add, .ptr, .{
                .bin = .{ .a = base, .b = off_c },
            });
        }
        const off_c = try self.func.addIconst(self.gpa, self.cur_bb, .i64, neg_off);
        return self.func.appendInst(self.gpa, self.cur_bb, .ptr_add, .ptr, .{
            .bin = .{ .a = base, .b = off_c },
        });
    }

    fn emitScaledIndex(self: *LowerCtx, idx_id: InstId, elem_size: u64) LowerError!InstId {
        const pit = self.ptrIntTy();
        const idx_ty = self.func.instConst(idx_id).ty;
        const widened = if (idx_ty == pit)
            idx_id
        else if (idx_ty.isInt() and idx_ty.bitSize(self.target) < pit.bitSize(self.target))
            try self.func.appendInst(self.gpa, self.cur_bb, .zext, pit, .{ .un = .{ .a = idx_id } })
        else
            return error.Unsupported;

        if (elem_size == 1) return widened;
        if (self.target.ptr_bits == 32 and elem_size > std.math.maxInt(u32)) return error.Unsupported;
        const scale_c = try self.func.addIconst(self.gpa, self.cur_bb, pit, elem_size);
        return self.func.appendInst(self.gpa, self.cur_bb, .mul, pit, .{
            .bin = .{ .a = widened, .b = scale_c },
        });
    }

    fn lowerBody(self: *LowerCtx, body: []const Air.Inst.Index) LowerError!void {
        const zcu = self.zcu;
        const ip = self.ip;
        const tags = self.air.instructions.items(.tag);
        const datas = self.air.instructions.items(.data);

        for (body) |inst| {
            if (self.terminated) break;
            const bi = @backingInt(inst);
            const tag = tags[bi];

            switch (tag) {
                .dbg_stmt, .dbg_empty_stmt, .dbg_var_val, .dbg_var_ptr, .dbg_arg_inline => {
                    self.vals[bi] = .void;
                },
                .arg => {
                    const arg_ty = datas[bi].arg.ty;
                    if (!arg_ty.hasRuntimeBits(zcu)) {
                        self.vals[bi] = .void;
                    } else if (self.isSliceType(arg_ty)) {
                        const p = try self.func.addBlockParam(self.gpa, self.cur_bb, .ptr);
                        const l = try self.func.addBlockParam(self.gpa, self.cur_bb, self.ptrIntTy());
                        self.vals[bi] = .{ .slice = .{ .ptr = p, .len = l } };
                    } else {
                        const sty = self.mapScalarType(arg_ty) orelse return error.Unsupported;
                        const p = try self.func.addBlockParam(self.gpa, self.cur_bb, sty);
                        self.vals[bi] = .{ .scalar = p };
                    }
                },
                .alloc => {
                    const ptr_ty = datas[bi].ty;
                    if (!self.isSupportedScalarPtr(ptr_ty)) return error.Unsupported;
                    const child_ty = ptr_ty.childType(zcu);
                    const align_bytes = ptr_ty.ptrAlignment(zcu).toByteUnits() orelse 1;
                    if (align_bytes == 0 or align_bytes > 32768 or !std.math.isPowerOfTwo(align_bytes)) {
                        return error.Unsupported;
                    }
                    if (!child_ty.hasRuntimeBits(zcu)) {
                        // Non-null pointer aligned to any power-of-two <= 32768 (0xaaaa_0000 % 65536 == 0).
                        const aligned_sentinel: u64 = 0xaaaa_0000;
                        assert(aligned_sentinel % align_bytes == 0);
                        const c = try self.func.addIconst(self.gpa, self.cur_bb, self.ptrIntTy(), aligned_sentinel);
                        const p = try self.func.appendInst(self.gpa, self.cur_bb, .int_to_ptr, .ptr, .{ .un = .{ .a = c } });
                        self.vals[bi] = .{ .scalar = p };
                    } else {
                        const size = child_ty.abiSize(zcu);
                        if (size > std.math.maxInt(u32)) return error.Unsupported;
                        const slot = try self.func.addSlot(self.gpa, .{
                            .size = @intCast(size),
                            .alignment = @intCast(align_bytes),
                        });
                        const addr = try self.func.appendInst(self.gpa, self.cur_bb, .stack_addr, .ptr, .{
                            .slot_off = .{ .slot = slot, .off = 0 },
                        });
                        self.vals[bi] = .{ .scalar = addr };
                    }
                },
                .load => {
                    const ty_op = datas[bi].ty_op;
                    const val_ty = ty_op.ty;
                    const ptr_ty = self.air.typeOf(ty_op.operand, ip);
                    if (!self.isSupportedScalarPtr(ptr_ty)) return error.Unsupported;
                    if (!val_ty.hasRuntimeBits(zcu)) {
                        self.vals[bi] = .void;
                        continue;
                    }
                    const flags = try self.memFlagsForPtr(ptr_ty);
                    const ptr_id = try self.lowerScalarRef(ty_op.operand);
                    if (self.isSliceType(val_ty)) {
                        const p = try self.func.appendInst(self.gpa, self.cur_bb, .load, .ptr, .{
                            .load = .{ .ptr = ptr_id, .off = 0, .flags = flags },
                        });
                        const l = try self.func.appendInst(self.gpa, self.cur_bb, .load, self.ptrIntTy(), .{
                            .load = .{ .ptr = ptr_id, .off = @intCast(self.target.ptrBytes()), .flags = self.sliceLenMemFlags(flags) },
                        });
                        self.vals[bi] = .{ .slice = .{ .ptr = p, .len = l } };
                    } else {
                        const sty = self.mapScalarType(val_ty) orelse return error.Unsupported;
                        const ld = try self.func.appendInst(self.gpa, self.cur_bb, .load, sty, .{
                            .load = .{ .ptr = ptr_id, .off = 0, .flags = flags },
                        });
                        self.vals[bi] = .{ .scalar = ld };
                    }
                },
                .store, .store_safe => {
                    const bin = datas[bi].bin_op;
                    const ptr_ty = self.air.typeOf(bin.lhs, ip);
                    const val_ty = self.air.typeOf(bin.rhs, ip);
                    if (!self.isSupportedScalarPtr(ptr_ty)) return error.Unsupported;
                    if (!val_ty.hasRuntimeBits(zcu)) {
                        self.vals[bi] = .void;
                        continue;
                    }
                    const is_safe = tag == .store_safe;
                    const flags = try self.memFlagsForPtr(ptr_ty);
                    const ptr_id = try self.lowerScalarRef(bin.lhs);
                    const rhs = try self.lowerRef(bin.rhs);
                    switch (rhs) {
                        .scalar => |raw_val| {
                            const val_id = try self.resolveSafeVal(is_safe, raw_val);
                            _ = try self.func.appendInst(self.gpa, self.cur_bb, .store, .void, .{
                                .store = .{ .ptr = ptr_id, .val = val_id, .off = 0, .flags = flags },
                            });
                        },
                        .slice => |sl| {
                            const p_val = try self.resolveSafeVal(is_safe, sl.ptr);
                            const l_val = try self.resolveSafeVal(is_safe, sl.len);
                            _ = try self.func.appendInst(self.gpa, self.cur_bb, .store, .void, .{
                                .store = .{ .ptr = ptr_id, .val = p_val, .off = 0, .flags = flags },
                            });
                            _ = try self.func.appendInst(self.gpa, self.cur_bb, .store, .void, .{
                                .store = .{ .ptr = ptr_id, .val = l_val, .off = @intCast(self.target.ptrBytes()), .flags = self.sliceLenMemFlags(flags) },
                            });
                        },
                        else => return error.Unsupported,
                    }
                    self.vals[bi] = .void;
                },
                .add, .add_wrap, .add_optimized, .sub, .sub_wrap, .sub_optimized, .mul, .mul_wrap, .mul_optimized => {
                    const bin = datas[bi].bin_op;
                    const ty = self.air.typeOf(bin.lhs, ip);
                    const sty = self.mapScalarType(ty) orelse return error.Unsupported;
                    const a = try self.lowerScalarRef(bin.lhs);
                    const b = try self.lowerScalarRef(bin.rhs);
                    const op: ir.Opcode = if (sty.isFloat()) switch (tag) {
                        .add, .add_wrap, .add_optimized => .fadd,
                        .sub, .sub_wrap, .sub_optimized => .fsub,
                        .mul, .mul_wrap, .mul_optimized => .fmul,
                        else => unreachable,
                    } else if (sty.isInt()) switch (tag) {
                        .add, .add_wrap, .add_optimized => .add,
                        .sub, .sub_wrap, .sub_optimized => .sub,
                        .mul, .mul_wrap, .mul_optimized => .mul,
                        else => unreachable,
                    } else return error.Unsupported;
                    const id = try self.func.appendInst(self.gpa, self.cur_bb, op, sty, .{ .bin = .{ .a = a, .b = b } });
                    self.vals[bi] = .{ .scalar = id };
                },
                .div_float, .div_float_optimized => {
                    const bin = datas[bi].bin_op;
                    const ty = self.air.typeOf(bin.lhs, ip);
                    const sty = self.mapScalarType(ty) orelse return error.Unsupported;
                    if (!sty.isFloat()) return error.Unsupported;
                    const a = try self.lowerScalarRef(bin.lhs);
                    const b = try self.lowerScalarRef(bin.rhs);
                    const id = try self.func.appendInst(self.gpa, self.cur_bb, .fdiv, sty, .{ .bin = .{ .a = a, .b = b } });
                    self.vals[bi] = .{ .scalar = id };
                },
                .div_trunc, .div_trunc_optimized, .div_exact, .div_exact_optimized, .rem, .rem_optimized => {
                    const bin = datas[bi].bin_op;
                    const ty = self.air.typeOf(bin.lhs, ip);
                    const sty = self.mapScalarType(ty) orelse return error.Unsupported;
                    const a = try self.lowerScalarRef(bin.lhs);
                    const b = try self.lowerScalarRef(bin.rhs);
                    const op: ir.Opcode = if (sty.isFloat()) switch (tag) {
                        // Float `@divTrunc` truncates toward zero (requires `ftrunc`); only exact float div is plain `fdiv`.
                        .div_exact, .div_exact_optimized => .fdiv,
                        else => return error.Unsupported,
                    } else if (sty.isInt()) switch (tag) {
                        .div_trunc, .div_trunc_optimized, .div_exact, .div_exact_optimized => if (self.isSignedIntType(ty)) .div_s else .div_u,
                        .rem, .rem_optimized => if (self.isSignedIntType(ty)) .rem_s else .rem_u,
                        else => unreachable,
                    } else return error.Unsupported;
                    const id = try self.func.appendInst(self.gpa, self.cur_bb, op, sty, .{ .bin = .{ .a = a, .b = b } });
                    self.vals[bi] = .{ .scalar = id };
                },
                .bit_and, .bit_or, .xor => {
                    const bin = datas[bi].bin_op;
                    const ty = self.air.typeOf(bin.lhs, ip);
                    const sty = self.mapScalarType(ty) orelse return error.Unsupported;
                    if (!sty.isInt()) return error.Unsupported;
                    const a = try self.lowerScalarRef(bin.lhs);
                    const b = try self.lowerScalarRef(bin.rhs);
                    const op: ir.Opcode = switch (tag) {
                        .bit_and => .bit_and,
                        .bit_or => .bit_or,
                        .xor => .bit_xor,
                        else => unreachable,
                    };
                    const id = try self.func.appendInst(self.gpa, self.cur_bb, op, sty, .{ .bin = .{ .a = a, .b = b } });
                    self.vals[bi] = .{ .scalar = id };
                },
                .shl, .shl_exact, .shr, .shr_exact => {
                    const bin = datas[bi].bin_op;
                    const lhs_ty = self.air.typeOf(bin.lhs, ip);
                    const sty = self.mapScalarType(lhs_ty) orelse return error.Unsupported;
                    if (!sty.isInt()) return error.Unsupported;
                    const a = try self.lowerScalarRef(bin.lhs);
                    // AIR shift amount has log2-bit integer type (e.g. u6 for u64); widen/convert to `sty`.
                    const raw_b = try self.lowerShiftAmount(bin.rhs, sty);
                    const op: ir.Opcode = switch (tag) {
                        .shl, .shl_exact => .shl,
                        .shr, .shr_exact => if (self.isSignedIntType(lhs_ty)) .shr_s else .shr_u,
                        else => unreachable,
                    };
                    const id = try self.func.appendInst(self.gpa, self.cur_bb, op, sty, .{ .bin = .{ .a = a, .b = raw_b } });
                    self.vals[bi] = .{ .scalar = id };
                },
                .not => {
                    const ty_op = datas[bi].ty_op;
                    const sty = self.mapScalarType(ty_op.ty) orelse return error.Unsupported;
                    if (!sty.isInt()) return error.Unsupported;
                    const a = try self.lowerScalarRef(ty_op.operand);
                    const id = try self.func.appendInst(self.gpa, self.cur_bb, .bit_not, sty, .{ .un = .{ .a = a } });
                    self.vals[bi] = .{ .scalar = id };
                },
                .neg, .neg_optimized => {
                    const un_op = datas[bi].un_op;
                    const ty = self.air.typeOf(un_op, ip);
                    const sty = self.mapScalarType(ty) orelse return error.Unsupported;
                    const a = try self.lowerScalarRef(un_op);
                    const op: ir.Opcode = if (sty.isFloat()) .fneg else if (sty.isInt()) .neg else return error.Unsupported;
                    const id = try self.func.appendInst(self.gpa, self.cur_bb, op, sty, .{ .un = .{ .a = a } });
                    self.vals[bi] = .{ .scalar = id };
                },
                .abs => {
                    const ty_op = datas[bi].ty_op;
                    const sty = self.mapScalarType(ty_op.ty) orelse return error.Unsupported;
                    if (!sty.isFloat()) return error.Unsupported;
                    const a = try self.lowerScalarRef(ty_op.operand);
                    const id = try self.func.appendInst(self.gpa, self.cur_bb, .fabs, sty, .{ .un = .{ .a = a } });
                    self.vals[bi] = .{ .scalar = id };
                },
                .sqrt => {
                    const un_op = datas[bi].un_op;
                    const ty = self.air.typeOf(un_op, ip);
                    const sty = self.mapScalarType(ty) orelse return error.Unsupported;
                    if (!sty.isFloat()) return error.Unsupported;
                    const a = try self.lowerScalarRef(un_op);
                    const id = try self.func.appendInst(self.gpa, self.cur_bb, .fsqrt, sty, .{ .un = .{ .a = a } });
                    self.vals[bi] = .{ .scalar = id };
                },
                .min, .max => {
                    const bin = datas[bi].bin_op;
                    const ty = self.air.typeOf(bin.lhs, ip);
                    const sty = self.mapScalarType(ty) orelse return error.Unsupported;
                    const a = try self.lowerScalarRef(bin.lhs);
                    const b = try self.lowerScalarRef(bin.rhs);
                    if (sty.isFloat()) {
                        const op: ir.Opcode = if (tag == .min) .fmin else .fmax;
                        const id = try self.func.appendInst(self.gpa, self.cur_bb, op, sty, .{ .bin = .{ .a = a, .b = b } });
                        self.vals[bi] = .{ .scalar = id };
                    } else if (sty.isInt()) {
                        const signed = self.isSignedIntType(ty);
                        const cond: ICmpCond = if (tag == .min)
                            (if (signed) .slt else .ult)
                        else
                            (if (signed) .sgt else .ugt);
                        const cmp_id = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{
                            .icmp = .{ .cond = cond, .a = a, .b = b },
                        });
                        const sel_id = try self.func.appendInst(self.gpa, self.cur_bb, .select, sty, .{
                            .select = .{ .cond = cmp_id, .t = a, .f = b },
                        });
                        self.vals[bi] = .{ .scalar = sel_id };
                    } else return error.Unsupported;
                },
                .clz, .ctz, .popcount => {
                    const ty_op = datas[bi].ty_op;
                    const src_ty = self.air.typeOf(ty_op.operand, ip);
                    const src_sty = self.mapScalarType(src_ty) orelse return error.Unsupported;
                    const dst_sty = self.mapScalarType(ty_op.ty) orelse return error.Unsupported;
                    if (!src_sty.isInt() or !dst_sty.isInt()) return error.Unsupported;
                    const a = try self.lowerScalarRef(ty_op.operand);
                    const op: ir.Opcode = switch (tag) {
                        .clz => .clz,
                        .ctz => .ctz,
                        .popcount => .popcnt,
                        else => unreachable,
                    };
                    const raw = try self.func.appendInst(self.gpa, self.cur_bb, op, src_sty, .{ .un = .{ .a = a } });
                    const res = if (dst_sty == src_sty)
                        raw
                    else if (dst_sty.bitSize(self.target) < src_sty.bitSize(self.target))
                        try self.func.appendInst(self.gpa, self.cur_bb, .trunc, dst_sty, .{ .un = .{ .a = raw } })
                    else
                        try self.func.appendInst(self.gpa, self.cur_bb, .zext, dst_sty, .{ .un = .{ .a = raw } });
                    self.vals[bi] = .{ .scalar = res };
                },
                .byte_swap => {
                    const un_op = datas[bi].un_op;
                    const ty = self.air.typeOf(un_op, ip);
                    const sty = self.mapScalarType(ty) orelse return error.Unsupported;
                    if (!sty.isInt()) return error.Unsupported;
                    const a = try self.lowerScalarRef(un_op);
                    const id = try self.func.appendInst(self.gpa, self.cur_bb, .bswap, sty, .{ .un = .{ .a = a } });
                    self.vals[bi] = .{ .scalar = id };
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
                    const bin = datas[bi].bin_op;
                    const lhs_ty = self.air.typeOf(bin.lhs, ip);
                    const sty = self.mapScalarType(lhs_ty) orelse return error.Unsupported;
                    const a = try self.lowerScalarRef(bin.lhs);
                    const b = try self.lowerScalarRef(bin.rhs);
                    if (sty.isFloat()) {
                        const fcond: FCmpCond = switch (tag) {
                            .cmp_eq, .cmp_eq_optimized => .oeq,
                            .cmp_neq, .cmp_neq_optimized => .une,
                            .cmp_lt, .cmp_lt_optimized => .olt,
                            .cmp_lte, .cmp_lte_optimized => .ole,
                            .cmp_gt, .cmp_gt_optimized => .ogt,
                            .cmp_gte, .cmp_gte_optimized => .oge,
                            else => unreachable,
                        };
                        const id = try self.func.appendInst(self.gpa, self.cur_bb, .fcmp, .i1, .{
                            .fcmp = .{ .cond = fcond, .a = a, .b = b },
                        });
                        self.vals[bi] = .{ .scalar = id };
                    } else if (sty.isInt() or sty == .ptr) {
                        const signed = self.isSignedIntType(lhs_ty);
                        const icond: ICmpCond = switch (tag) {
                            .cmp_eq, .cmp_eq_optimized => .eq,
                            .cmp_neq, .cmp_neq_optimized => .ne,
                            .cmp_lt, .cmp_lt_optimized => if (signed) .slt else .ult,
                            .cmp_lte, .cmp_lte_optimized => if (signed) .sle else .ule,
                            .cmp_gt, .cmp_gt_optimized => if (signed) .sgt else .ugt,
                            .cmp_gte, .cmp_gte_optimized => if (signed) .sge else .uge,
                            else => unreachable,
                        };
                        const id = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{
                            .icmp = .{ .cond = icond, .a = a, .b = b },
                        });
                        self.vals[bi] = .{ .scalar = id };
                    } else {
                        return error.Unsupported;
                    }
                },
                .is_null, .is_non_null => {
                    const un_op = datas[bi].un_op;
                    const op_ty = self.air.typeOf(un_op, ip);
                    if (!self.isSupportedPtrLikeOptional(op_ty)) return error.Unsupported;
                    const a = try self.lowerScalarRef(un_op);
                    const zero_int = try self.func.addIconst(self.gpa, self.cur_bb, self.ptrIntTy(), 0);
                    const zero_ptr = try self.func.appendInst(self.gpa, self.cur_bb, .int_to_ptr, .ptr, .{ .un = .{ .a = zero_int } });
                    const cond: ICmpCond = if (tag == .is_null) .eq else .ne;
                    const id = try self.func.appendInst(self.gpa, self.cur_bb, .icmp, .i1, .{
                        .icmp = .{ .cond = cond, .a = a, .b = zero_ptr },
                    });
                    self.vals[bi] = .{ .scalar = id };
                },
                .optional_payload, .wrap_optional => {
                    const ty_op = datas[bi].ty_op;
                    const op_ty = self.air.typeOf(ty_op.operand, ip);
                    const check_ty = if (tag == .optional_payload) op_ty else ty_op.ty;
                    if (!self.isSupportedPtrLikeOptional(check_ty)) return error.Unsupported;
                    self.vals[bi] = try self.lowerRef(ty_op.operand);
                },
                .int_cast, .trunc => {
                    const ty_op = datas[bi].ty_op;
                    const src_ty = self.air.typeOf(ty_op.operand, ip);
                    const dst_ty = ty_op.ty;
                    const src_sty = self.mapScalarType(src_ty) orelse return error.Unsupported;
                    const dst_sty = self.mapScalarType(dst_ty) orelse return error.Unsupported;
                    if (!src_sty.isInt() or !dst_sty.isInt()) return error.Unsupported;
                    const a = try self.lowerScalarRef(ty_op.operand);
                    const src_bits = src_sty.bitSize(self.target);
                    const dst_bits = dst_sty.bitSize(self.target);
                    if (src_bits == dst_bits) {
                        self.vals[bi] = .{ .scalar = a };
                    } else if (src_bits < dst_bits) {
                        const op: ir.Opcode = if (self.isSignedIntType(src_ty)) .sext else .zext;
                        const id = try self.func.appendInst(self.gpa, self.cur_bb, op, dst_sty, .{ .un = .{ .a = a } });
                        self.vals[bi] = .{ .scalar = id };
                    } else {
                        const id = try self.func.appendInst(self.gpa, self.cur_bb, .trunc, dst_sty, .{ .un = .{ .a = a } });
                        self.vals[bi] = .{ .scalar = id };
                    }
                },
                .bit_cast => {
                    const ty_op = datas[bi].ty_op;
                    const src_ty = self.air.typeOf(ty_op.operand, ip);
                    const dst_ty = ty_op.ty;
                    if (!dst_ty.hasRuntimeBits(zcu)) {
                        self.vals[bi] = .void;
                        continue;
                    }
                    const src_sty = self.mapScalarType(src_ty) orelse return error.Unsupported;
                    const dst_sty = self.mapScalarType(dst_ty) orelse return error.Unsupported;
                    const a = try self.lowerScalarRef(ty_op.operand);
                    if (src_sty == dst_sty) {
                        self.vals[bi] = .{ .scalar = a };
                    } else if (src_sty == .ptr and dst_sty.isInt()) {
                        const id = try self.func.appendInst(self.gpa, self.cur_bb, .ptr_to_int, dst_sty, .{ .un = .{ .a = a } });
                        self.vals[bi] = .{ .scalar = id };
                    } else if (src_sty.isInt() and dst_sty == .ptr) {
                        const id = try self.func.appendInst(self.gpa, self.cur_bb, .int_to_ptr, .ptr, .{ .un = .{ .a = a } });
                        self.vals[bi] = .{ .scalar = id };
                    } else if (src_sty != .ptr and dst_sty != .ptr and
                        src_sty.bitSize(self.target) == dst_sty.bitSize(self.target))
                    {
                        const id = try self.func.appendInst(self.gpa, self.cur_bb, .bitcast, dst_sty, .{ .un = .{ .a = a } });
                        self.vals[bi] = .{ .scalar = id };
                    } else {
                        return error.Unsupported;
                    }
                },
                .ptr_cast => {
                    const ty_op = datas[bi].ty_op;
                    const src_ty = self.air.typeOf(ty_op.operand, ip);
                    const dst_ty = ty_op.ty;
                    if (self.isSliceType(src_ty) and self.isSliceType(dst_ty)) {
                        self.vals[bi] = try self.lowerRef(ty_op.operand);
                    } else if (self.isSupportedScalarPtr(src_ty) and self.isSupportedScalarPtr(dst_ty)) {
                        const a = try self.lowerScalarRef(ty_op.operand);
                        self.vals[bi] = .{ .scalar = a };
                    } else {
                        return error.Unsupported;
                    }
                },
                .int_from_ptr => {
                    const un_op = datas[bi].un_op;
                    const src_ty = self.air.typeOf(un_op, ip);
                    if (!self.isSupportedScalarPtr(src_ty)) return error.Unsupported;
                    const a = try self.lowerScalarRef(un_op);
                    const id = try self.func.appendInst(self.gpa, self.cur_bb, .ptr_to_int, self.ptrIntTy(), .{ .un = .{ .a = a } });
                    self.vals[bi] = .{ .scalar = id };
                },
                .ptr_from_int => {
                    const ty_op = datas[bi].ty_op;
                    if (!self.isSupportedScalarPtr(ty_op.ty)) return error.Unsupported;
                    const a = try self.lowerScalarRef(ty_op.operand);
                    const id = try self.func.appendInst(self.gpa, self.cur_bb, .int_to_ptr, .ptr, .{ .un = .{ .a = a } });
                    self.vals[bi] = .{ .scalar = id };
                },
                .float_from_int => {
                    const ty_op = datas[bi].ty_op;
                    const src_ty = self.air.typeOf(ty_op.operand, ip);
                    const dst_sty = self.mapScalarType(ty_op.ty) orelse return error.Unsupported;
                    if (!dst_sty.isFloat()) return error.Unsupported;
                    const a = try self.lowerScalarRef(ty_op.operand);
                    const op: ir.Opcode = if (self.isSignedIntType(src_ty)) .int_to_float_s else .int_to_float_u;
                    const id = try self.func.appendInst(self.gpa, self.cur_bb, op, dst_sty, .{ .un = .{ .a = a } });
                    self.vals[bi] = .{ .scalar = id };
                },
                .int_from_float, .int_from_float_optimized => {
                    const ty_op = datas[bi].ty_op;
                    const dst_sty = self.mapScalarType(ty_op.ty) orelse return error.Unsupported;
                    if (!dst_sty.isInt()) return error.Unsupported;
                    const a = try self.lowerScalarRef(ty_op.operand);
                    const op: ir.Opcode = if (self.isSignedIntType(ty_op.ty)) .float_to_int_s else .float_to_int_u;
                    const id = try self.func.appendInst(self.gpa, self.cur_bb, op, dst_sty, .{ .un = .{ .a = a } });
                    self.vals[bi] = .{ .scalar = id };
                },
                .fpext, .fptrunc => {
                    const ty_op = datas[bi].ty_op;
                    const dst_sty = self.mapScalarType(ty_op.ty) orelse return error.Unsupported;
                    if (!dst_sty.isFloat()) return error.Unsupported;
                    const a = try self.lowerScalarRef(ty_op.operand);
                    if (self.func.instConst(a).ty == dst_sty) {
                        self.vals[bi] = .{ .scalar = a };
                    } else {
                        const id = try self.func.appendInst(self.gpa, self.cur_bb, .float_cast, dst_sty, .{ .un = .{ .a = a } });
                        self.vals[bi] = .{ .scalar = id };
                    }
                },
                .struct_field_ptr_index_0,
                .struct_field_ptr_index_1,
                .struct_field_ptr_index_2,
                .struct_field_ptr_index_3,
                .struct_field_ptr,
                => {
                    const base_ref: Air.Inst.Ref, const field_idx: u32 = switch (tag) {
                        .struct_field_ptr_index_0 => .{ datas[bi].ty_op.operand, 0 },
                        .struct_field_ptr_index_1 => .{ datas[bi].ty_op.operand, 1 },
                        .struct_field_ptr_index_2 => .{ datas[bi].ty_op.operand, 2 },
                        .struct_field_ptr_index_3 => .{ datas[bi].ty_op.operand, 3 },
                        .struct_field_ptr => blk: {
                            const sf = self.air.extraData(Air.StructField, datas[bi].ty_pl.payload).data;
                            break :blk .{ sf.struct_operand, sf.field_index };
                        },
                        else => unreachable,
                    };
                    const base_ptr_ty = self.air.typeOf(base_ref, ip);
                    const res_ptr_ty = self.air.typeOfIndex(inst, ip);
                    if (!self.isSupportedScalarPtr(base_ptr_ty) or !self.isSupportedScalarPtr(res_ptr_ty)) {
                        return error.Unsupported;
                    }
                    const agg_ty = base_ptr_ty.childType(zcu);
                    if (agg_ty.zigTypeTag(zcu) != .@"struct" or agg_ty.containerLayout(zcu) == .@"packed") {
                        return error.Unsupported;
                    }
                    const off = agg_ty.structFieldOffset(field_idx, zcu);
                    const base_id = try self.lowerScalarRef(base_ref);
                    const res_id = try self.emitPtrAddConst(base_id, off);
                    self.vals[bi] = .{ .scalar = res_id };
                },
                .ptr_add, .ptr_sub => {
                    const ty_pl = datas[bi].ty_pl;
                    if (!self.isSupportedScalarPtr(ty_pl.ty)) return error.Unsupported;
                    const extra = self.air.extraData(Air.Bin, ty_pl.payload).data;
                    if (!self.isSupportedScalarPtr(self.air.typeOf(extra.lhs, ip))) return error.Unsupported;
                    const elem_size = ty_pl.ty.childType(zcu).abiSize(zcu);
                    const base_id = try self.lowerScalarRef(extra.lhs);
                    if (elem_size == 0) {
                        self.vals[bi] = .{ .scalar = base_id };
                        continue;
                    }
                    if (extra.rhs.toInterned()) |rhs_ip| {
                        const rhs_val = Value.fromInterned(rhs_ip);
                        if (!rhs_val.isUndef(zcu)) {
                            const n_elems = rhs_val.toUnsignedInt(zcu);
                            const byte_off = std.math.mul(u64, n_elems, elem_size) catch return error.Unsupported;
                            const res = if (tag == .ptr_add)
                                try self.emitPtrAddConst(base_id, byte_off)
                            else
                                try self.emitPtrSubConst(base_id, byte_off);
                            self.vals[bi] = .{ .scalar = res };
                            continue;
                        }
                    }
                    const idx_id = try self.lowerScalarRef(extra.rhs);
                    const scaled = try self.emitScaledIndex(idx_id, elem_size);
                    const offset_id = if (tag == .ptr_add)
                        scaled
                    else
                        try self.func.appendInst(self.gpa, self.cur_bb, .neg, self.ptrIntTy(), .{ .un = .{ .a = scaled } });
                    const res = try self.func.appendInst(self.gpa, self.cur_bb, .ptr_add, .ptr, .{
                        .bin = .{ .a = base_id, .b = offset_id },
                    });
                    self.vals[bi] = .{ .scalar = res };
                },
                .ptr_elem_ptr, .slice_elem_ptr => {
                    const ty_pl = datas[bi].ty_pl;
                    if (!self.isSupportedScalarPtr(ty_pl.ty)) return error.Unsupported;
                    const extra = self.air.extraData(Air.Bin, ty_pl.payload).data;
                    const base_ty = self.air.typeOf(extra.lhs, ip);
                    if (tag == .ptr_elem_ptr and !self.isSupportedScalarPtr(base_ty)) return error.Unsupported;
                    if (tag == .slice_elem_ptr and !self.isSliceType(base_ty)) return error.Unsupported;
                    const elem_size = ty_pl.ty.childType(zcu).abiSize(zcu);
                    const base_id: InstId = if (tag == .ptr_elem_ptr)
                        try self.lowerScalarRef(extra.lhs)
                    else switch (try self.lowerRef(extra.lhs)) {
                        .slice => |sl| sl.ptr,
                        else => return error.Unsupported,
                    };
                    if (elem_size == 0) {
                        self.vals[bi] = .{ .scalar = base_id };
                        continue;
                    }
                    const idx_id = try self.lowerScalarRef(extra.rhs);
                    const scaled = try self.emitScaledIndex(idx_id, elem_size);
                    const res = try self.func.appendInst(self.gpa, self.cur_bb, .ptr_add, .ptr, .{
                        .bin = .{ .a = base_id, .b = scaled },
                    });
                    self.vals[bi] = .{ .scalar = res };
                },
                .ptr_elem_val, .slice_elem_val => {
                    const bin = datas[bi].bin_op;
                    const base_ty = self.air.typeOf(bin.lhs, ip);
                    if (tag == .ptr_elem_val and !self.isSupportedScalarPtr(base_ty)) return error.Unsupported;
                    if (tag == .slice_elem_val and !self.isSliceType(base_ty)) return error.Unsupported;
                    const elem_ty = base_ty.childType(zcu);
                    if (!elem_ty.hasRuntimeBits(zcu)) {
                        self.vals[bi] = .void;
                        continue;
                    }
                    const elem_sty = self.mapScalarType(elem_ty) orelse return error.Unsupported;
                    const base_flags = try self.memFlagsForPtr(base_ty);
                    const elem_size = elem_ty.abiSize(zcu);
                    const stride_align: u64 = if (elem_size > 0) @as(u64, 1) << @intCast(@ctz(elem_size)) else 1;
                    var flags = MemFlags.fromAlign(@intCast(@min(base_flags.alignment(), stride_align)));
                    flags.is_volatile = base_flags.is_volatile;
                    const base_id: InstId = if (tag == .ptr_elem_val)
                        try self.lowerScalarRef(bin.lhs)
                    else switch (try self.lowerRef(bin.lhs)) {
                        .slice => |sl| sl.ptr,
                        else => return error.Unsupported,
                    };
                    const idx_id = try self.lowerScalarRef(bin.rhs);
                    const scaled = try self.emitScaledIndex(idx_id, elem_size);
                    const elem_ptr = try self.func.appendInst(self.gpa, self.cur_bb, .ptr_add, .ptr, .{
                        .bin = .{ .a = base_id, .b = scaled },
                    });
                    const ld = try self.func.appendInst(self.gpa, self.cur_bb, .load, elem_sty, .{
                        .load = .{ .ptr = elem_ptr, .off = 0, .flags = flags },
                    });
                    self.vals[bi] = .{ .scalar = ld };
                },
                .slice => {
                    if (!self.isSliceType(datas[bi].ty_pl.ty)) return error.Unsupported;
                    const extra = self.air.extraData(Air.Bin, datas[bi].ty_pl.payload).data;
                    const ptr_id = try self.lowerScalarRef(extra.lhs);
                    const len_id = try self.lowerScalarRef(extra.rhs);
                    self.vals[bi] = .{ .slice = .{ .ptr = ptr_id, .len = len_id } };
                },
                .slice_ptr => {
                    const sl = try self.lowerRef(datas[bi].ty_op.operand);
                    if (sl != .slice) return error.Unsupported;
                    self.vals[bi] = .{ .scalar = sl.slice.ptr };
                },
                .slice_len => {
                    const sl = try self.lowerRef(datas[bi].ty_op.operand);
                    if (sl != .slice) return error.Unsupported;
                    self.vals[bi] = .{ .scalar = sl.slice.len };
                },
                .ptr_slice_ptr_ptr => {
                    const ptr_ty = self.air.typeOf(datas[bi].ty_op.operand, ip);
                    if (!self.isSupportedScalarPtr(ptr_ty)) return error.Unsupported;
                    const ptr_id = try self.lowerScalarRef(datas[bi].ty_op.operand);
                    self.vals[bi] = .{ .scalar = ptr_id };
                },
                .ptr_slice_len_ptr => {
                    const ptr_ty = self.air.typeOf(datas[bi].ty_op.operand, ip);
                    if (!self.isSupportedScalarPtr(ptr_ty)) return error.Unsupported;
                    const ptr_id = try self.lowerScalarRef(datas[bi].ty_op.operand);
                    const res = try self.emitPtrAddConst(ptr_id, self.target.ptrBytes());
                    self.vals[bi] = .{ .scalar = res };
                },
                .array_to_slice => {
                    const ty_op = datas[bi].ty_op;
                    const arr_ptr_ty = self.air.typeOf(ty_op.operand, ip);
                    if (!self.isSupportedScalarPtr(arr_ptr_ty) or !self.isSliceType(ty_op.ty)) return error.Unsupported;
                    const arr_ty = arr_ptr_ty.childType(zcu);
                    if (arr_ty.zigTypeTag(zcu) != .array) return error.Unsupported;
                    const arr_len = arr_ty.arrayLen(zcu);
                    if (self.target.ptr_bits == 32 and arr_len > std.math.maxInt(u32)) return error.Unsupported;
                    const ptr_id = try self.lowerScalarRef(ty_op.operand);
                    const len_id = try self.func.addIconst(self.gpa, self.cur_bb, self.ptrIntTy(), arr_len);
                    self.vals[bi] = .{ .slice = .{ .ptr = ptr_id, .len = len_id } };
                },
                .block, .dbg_inline_block => {
                    const blk_ty = self.air.typeOfIndex(inst, ip);
                    const child_body = if (tag == .block)
                        self.air.unwrapBlock(inst).body
                    else
                        self.air.unwrapDbgBlock(inst).body;

                    const cont_bb = try self.func.addBlock(self.gpa);
                    const res_kind: ResultKind, const res_val: LoweredVal = if (!blk_ty.hasRuntimeBits(zcu))
                        .{ .void, .void }
                    else if (self.isSliceType(blk_ty)) blk: {
                        const p = try self.func.addBlockParam(self.gpa, cont_bb, .ptr);
                        const l = try self.func.addBlockParam(self.gpa, cont_bb, self.ptrIntTy());
                        break :blk .{ .slice, .{ .slice = .{ .ptr = p, .len = l } } };
                    } else blk: {
                        const sty = self.mapScalarType(blk_ty) orelse return error.Unsupported;
                        const p = try self.func.addBlockParam(self.gpa, cont_bb, sty);
                        break :blk .{ .scalar, .{ .scalar = p } };
                    };

                    try self.blocks.put(self.gpa, inst, .{
                        .cont_bb = cont_bb,
                        .result_kind = res_kind,
                        .result_val = res_val,
                    });
                    try self.lowerBody(child_body);
                    const bt = self.blocks.get(inst).?;
                    _ = self.blocks.remove(inst);

                    self.vals[bi] = bt.result_val;
                    self.cur_bb = cont_bb;
                    if (!bt.has_incoming) {
                        // Dead continuation (all paths exited via return/outer br/trap/unreach).
                        _ = try self.func.appendInst(self.gpa, cont_bb, .unreach, .void, .{ .none = {} });
                        self.terminated = true;
                    } else {
                        self.terminated = false;
                    }
                },
                .br => {
                    const br = datas[bi].br;
                    const bt = self.blocks.getPtr(br.block_inst) orelse return error.Unsupported;
                    bt.has_incoming = true;
                    switch (bt.result_kind) {
                        .void => {
                            _ = try self.func.addJmp(self.gpa, self.cur_bb, bt.cont_bb, &.{});
                        },
                        .scalar => {
                            const v = try self.lowerScalarRef(br.operand);
                            _ = try self.func.addJmp(self.gpa, self.cur_bb, bt.cont_bb, &.{v});
                        },
                        .slice => {
                            const v = try self.lowerRef(br.operand);
                            if (v != .slice) return error.Unsupported;
                            _ = try self.func.addJmp(self.gpa, self.cur_bb, bt.cont_bb, &.{ v.slice.ptr, v.slice.len });
                        },
                    }
                    self.terminated = true;
                },
                .loop => {
                    const child_body = self.air.unwrapBlock(inst).body;
                    const hdr_bb = try self.func.addBlock(self.gpa);
                    _ = try self.func.addJmp(self.gpa, self.cur_bb, hdr_bb, &.{});
                    try self.loops.put(self.gpa, inst, hdr_bb);
                    self.cur_bb = hdr_bb;
                    self.terminated = false;
                    try self.lowerBody(child_body);
                    _ = self.loops.remove(inst);
                    if (!self.terminated) return error.Unsupported;
                    self.terminated = true;
                },
                .repeat => {
                    const hdr_bb = self.loops.get(datas[bi].repeat.loop_inst) orelse return error.Unsupported;
                    _ = try self.func.addJmp(self.gpa, self.cur_bb, hdr_bb, &.{});
                    self.terminated = true;
                },
                .cond_br => {
                    const cb = self.air.unwrapCondBr(inst);
                    const cond_id = try self.lowerScalarRef(cb.condition);
                    const then_bb = try self.func.addBlock(self.gpa);
                    const else_bb = try self.func.addBlock(self.gpa);
                    _ = try self.func.addBrIf(self.gpa, self.cur_bb, cond_id, then_bb, &.{}, else_bb, &.{});

                    self.cur_bb = then_bb;
                    self.terminated = false;
                    try self.lowerBody(cb.then_body);
                    if (!self.terminated) return error.Unsupported;

                    self.cur_bb = else_bb;
                    self.terminated = false;
                    try self.lowerBody(cb.else_body);
                    if (!self.terminated) return error.Unsupported;

                    self.terminated = true;
                },
                .switch_br => {
                    try self.lowerSwitchBr(inst);
                },
                .call, .call_never_tail, .call_never_inline => {
                    try self.lowerCall(inst);
                },
                .ret, .ret_safe => {
                    const op = datas[bi].un_op;
                    const ret_ty = self.air.typeOf(op, ip);
                    const is_safe = tag == .ret_safe;
                    if (!ret_ty.hasRuntimeBits(zcu)) {
                        _ = try self.func.addRet(self.gpa, self.cur_bb, &.{});
                    } else if (self.isSliceType(ret_ty)) {
                        const v = try self.lowerRef(op);
                        if (v != .slice) return error.Unsupported;
                        const p_val = try self.resolveSafeVal(is_safe, v.slice.ptr);
                        const l_val = try self.resolveSafeVal(is_safe, v.slice.len);
                        _ = try self.func.addRet(self.gpa, self.cur_bb, &.{ p_val, l_val });
                    } else {
                        const raw = try self.lowerScalarRef(op);
                        const v = try self.resolveSafeVal(is_safe, raw);
                        _ = try self.func.addRet(self.gpa, self.cur_bb, &.{v});
                    }
                    self.terminated = true;
                },
                .ret_load => {
                    const ptr_ref = datas[bi].un_op;
                    const ptr_ty = self.air.typeOf(ptr_ref, ip);
                    if (!self.isSupportedScalarPtr(ptr_ty)) return error.Unsupported;
                    const ret_ty = ptr_ty.childType(zcu);
                    if (!ret_ty.hasRuntimeBits(zcu)) {
                        _ = try self.func.addRet(self.gpa, self.cur_bb, &.{});
                    } else {
                        const flags = try self.memFlagsForPtr(ptr_ty);
                        const ptr_id = try self.lowerScalarRef(ptr_ref);
                        if (self.isSliceType(ret_ty)) {
                            const p = try self.func.appendInst(self.gpa, self.cur_bb, .load, .ptr, .{
                                .load = .{ .ptr = ptr_id, .off = 0, .flags = flags },
                            });
                            const l = try self.func.appendInst(self.gpa, self.cur_bb, .load, self.ptrIntTy(), .{
                                .load = .{ .ptr = ptr_id, .off = @intCast(self.target.ptrBytes()), .flags = self.sliceLenMemFlags(flags) },
                            });
                            _ = try self.func.addRet(self.gpa, self.cur_bb, &.{ p, l });
                        } else {
                            const sty = self.mapScalarType(ret_ty) orelse return error.Unsupported;
                            const v = try self.func.appendInst(self.gpa, self.cur_bb, .load, sty, .{
                                .load = .{ .ptr = ptr_id, .off = 0, .flags = flags },
                            });
                            _ = try self.func.addRet(self.gpa, self.cur_bb, &.{v});
                        }
                    }
                    self.terminated = true;
                },
                .trap => {
                    _ = try self.func.appendInst(self.gpa, self.cur_bb, .trap, .void, .{ .none = {} });
                    self.terminated = true;
                },
                .unreach => {
                    _ = try self.func.appendInst(self.gpa, self.cur_bb, .unreach, .void, .{ .none = {} });
                    self.terminated = true;
                },
                else => return error.Unsupported,
            }
        }
    }

    fn lowerShiftAmount(self: *LowerCtx, rhs_ref: Air.Inst.Ref, target_sty: ScalarType) LowerError!InstId {
        const zcu = self.zcu;
        const ip = self.ip;
        const rhs_ty = self.air.typeOf(rhs_ref, ip);
        if (rhs_ref.toInterned()) |rhs_ip| {
            const val = Value.fromInterned(rhs_ip);
            if (val.isUndef(zcu)) {
                return self.func.appendInst(self.gpa, self.cur_bb, .undef, target_sty, .{ .none = {} });
            }
            const shift_u64 = val.toUnsignedInt(zcu);
            const bits = target_sty.bitSize(self.target);
            const mask: u64 = if (bits >= 64) std.math.maxInt(u64) else (@as(u64, 1) << @intCast(bits)) - 1;
            return self.func.addIconst(self.gpa, self.cur_bb, target_sty, shift_u64 & mask);
        }
        const rhs_sty = self.mapScalarType(rhs_ty) orelse return error.Unsupported;
        const raw = try self.lowerScalarRef(rhs_ref);
        if (rhs_sty == target_sty) return raw;
        if (rhs_sty.bitSize(self.target) < target_sty.bitSize(self.target)) {
            return self.func.appendInst(self.gpa, self.cur_bb, .zext, target_sty, .{ .un = .{ .a = raw } });
        }
        return self.func.appendInst(self.gpa, self.cur_bb, .trunc, target_sty, .{ .un = .{ .a = raw } });
    }

    fn lowerSwitchBr(self: *LowerCtx, inst: Air.Inst.Index) LowerError!void {
        const ip = self.ip;
        const sw = self.air.unwrapSwitch(inst);
        const op_ty = self.air.typeOf(sw.operand, ip);
        const sty = self.mapScalarType(op_ty) orelse return error.Unsupported;
        if (!sty.isInt() or sty.bitSize(self.target) > 64) return error.Unsupported;
        const disc_id = try self.lowerScalarRef(sw.operand);

        const default_bb = try self.func.addBlock(self.gpa);
        var case_inputs: std.ArrayListUnmanaged(Func.SwitchCaseInput) = .empty;
        defer case_inputs.deinit(self.gpa);

        const CaseBody = struct { bb: BlockId, body: []const Air.Inst.Index };
        var case_bodies: std.ArrayListUnmanaged(CaseBody) = .empty;
        defer case_bodies.deinit(self.gpa);

        const signed = self.isSignedIntType(op_ty);

        var it = sw.iterateCases();
        while (it.next()) |case| {
            const case_bb = try self.func.addBlock(self.gpa);
            try case_bodies.append(self.gpa, .{ .bb = case_bb, .body = case.body });
            for (case.items) |item_ref| {
                const item_ip = item_ref.toInterned() orelse return error.Unsupported;
                const v = Value.fromInterned(item_ip);
                const u = try self.intConstBits(v, op_ty, sty);
                try case_inputs.append(self.gpa, .{ .lo = u, .hi = u, .target = case_bb });
            }
            for (case.ranges) |r| {
                // Signed ranges can wrap across 0 when bit-masked; fall back on signed ranges in M2.
                if (signed) return error.Unsupported;
                const lo_ip = r[0].toInterned() orelse return error.Unsupported;
                const hi_ip = r[1].toInterned() orelse return error.Unsupported;
                const lo = try self.intConstBits(Value.fromInterned(lo_ip), op_ty, sty);
                const hi = try self.intConstBits(Value.fromInterned(hi_ip), op_ty, sty);
                if (lo > hi) return error.Unsupported;
                try case_inputs.append(self.gpa, .{ .lo = lo, .hi = hi, .target = case_bb });
            }
        }
        const else_body = it.elseBody();

        _ = try self.func.addBrTable(self.gpa, self.cur_bb, disc_id, default_bb, &.{}, case_inputs.items);

        for (case_bodies.items) |cb| {
            self.cur_bb = cb.bb;
            self.terminated = false;
            try self.lowerBody(cb.body);
            if (!self.terminated) return error.Unsupported;
        }

        self.cur_bb = default_bb;
        self.terminated = false;
        if (else_body.len > 0) {
            try self.lowerBody(else_body);
            if (!self.terminated) return error.Unsupported;
        } else {
            _ = try self.func.appendInst(self.gpa, default_bb, .unreach, .void, .{ .none = {} });
        }
        self.terminated = true;
    }

    fn lowerCall(self: *LowerCtx, inst: Air.Inst.Index) LowerError!void {
        const zcu = self.zcu;
        const ip = self.ip;
        const unwrapped = self.air.unwrapCall(inst);
        const callee_ty = self.air.typeOf(unwrapped.callee, ip);
        const fn_ty = if (callee_ty.zigTypeTag(zcu) == .pointer) blk: {
            if (!self.isSupportedScalarPtr(callee_ty)) return error.Unsupported;
            break :blk callee_ty.childType(zcu);
        } else callee_ty;
        const fn_info = zcu.typeToFunc(fn_ty) orelse return error.Unsupported;
        if (fn_info.is_var_args or fn_info.cc != .auto) return error.Unsupported;
        const ret_ty: Type = .fromInterned(fn_info.return_type);
        const ret_sty: ScalarType = if (!ret_ty.hasRuntimeBits(zcu))
            .void
        else
            self.mapScalarType(ret_ty) orelse return error.Unsupported;

        var lowered_args: std.ArrayListUnmanaged(InstId) = .empty;
        defer lowered_args.deinit(self.gpa);

        const direct_nav: ?InternPool.Nav.Index = if (unwrapped.callee.toInterned()) |c_ip| switch (ip.indexToKey(c_ip)) {
            .func => |f| f.owner_nav,
            .@"extern" => |e| e.owner_nav,
            .ptr => |p| if (p.byte_offset == 0 and p.base_addr == .nav) p.base_addr.nav else null,
            else => null,
        } else null;

        if (direct_nav == null) {
            const callee_ptr = try self.lowerScalarRef(unwrapped.callee);
            try lowered_args.append(self.gpa, callee_ptr);
        }

        for (unwrapped.args) |arg_ref| {
            const arg_ty = self.air.typeOf(arg_ref, ip);
            if (!arg_ty.hasRuntimeBits(zcu)) continue;
            // Defer slice/aggregate call args until ABI struct passing is modeled (M4/M7).
            if (self.isSliceType(arg_ty)) return error.Unsupported;
            switch (try self.lowerRef(arg_ref)) {
                .void => {},
                .scalar => |id| try lowered_args.append(self.gpa, id),
                .slice, .none => return error.Unsupported,
            }
        }

        const cc_u8: u8 = @intCast(@backingInt(fn_info.cc));
        const id = if (direct_nav) |nav|
            try self.func.addCall(self.gpa, self.cur_bb, ret_sty, .nav, @backingInt(nav), cc_u8, lowered_args.items)
        else blk: {
            const range = try self.func.addInstList(self.gpa, lowered_args.items);
            break :blk try self.func.appendInst(self.gpa, self.cur_bb, .call_indirect, ret_sty, .{
                .call = .{ .sym_kind = .nav, .sym_id = 0, .args = range, .cc = cc_u8 },
            });
        };

        self.vals[@backingInt(inst)] = if (ret_sty == .void) .void else .{ .scalar = id };
        if (ret_ty.isNoReturn(zcu)) {
            _ = try self.func.appendInst(self.gpa, self.cur_bb, .unreach, .void, .{ .none = {} });
            self.terminated = true;
        }
    }
};

pub fn lowerAirToSsa(
    gpa: Allocator,
    zcu: *Zcu,
    func_index: InternPool.Index,
    air: *const Air,
    target: TargetConfig,
) LowerError!Func {
    const ip = &zcu.intern_pool;
    const func_info = zcu.funcInfo(func_index);
    const fn_ty: Type = .fromInterned(func_info.ty);
    const fn_info = zcu.typeToFunc(fn_ty) orelse return error.Unsupported;
    if (fn_info.is_var_args or fn_info.cc != .auto) return error.Unsupported;

    const fqn = ip.getNav(func_info.owner_nav).fqn.toSlice(ip);
    var out = Func.init(fqn, target);
    errdefer out.deinit(gpa);

    const ret_ty: Type = .fromInterned(fn_info.return_type);
    if (ret_ty.hasRuntimeBits(zcu)) {
        const dummy_ctx: LowerCtx = .{
            .gpa = gpa,
            .zcu = zcu,
            .ip = ip,
            .air = air,
            .func = &out,
            .target = target,
            .vals = &.{},
            .cur_bb = .none,
        };
        if (dummy_ctx.isSliceType(ret_ty)) {
            try out.addRetType(gpa, .ptr);
            try out.addRetType(gpa, target.ptrIntType());
        } else {
            const ret_sty = dummy_ctx.mapScalarType(ret_ty) orelse return error.Unsupported;
            if (ret_sty != .void) try out.addRetType(gpa, ret_sty);
        }
    }

    const entry_bb = try out.addBlock(gpa);
    const vals = try gpa.alloc(LoweredVal, air.instructions.len);
    @memset(vals, .none);

    var ctx: LowerCtx = .{
        .gpa = gpa,
        .zcu = zcu,
        .ip = ip,
        .air = air,
        .func = &out,
        .target = target,
        .vals = vals,
        .cur_bb = entry_bb,
    };
    defer ctx.deinit();

    try ctx.lowerBody(air.getMainBody());
    if (!ctx.terminated) return error.Unsupported;

    return out;
}
